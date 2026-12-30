"""Numerical tests of the Loom kernels, independent of checkpoint and server."""

import os
import unittest

import numpy as np

from d3loom.gpu import GPU


@unittest.skipUnless(os.getenv("D3_TEST_GPU") == "1", "set D3_TEST_GPU=1 on gfx1151")
class Kernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpu = GPU()

    def setUp(self):
        self.rng = np.random.default_rng(395)

    @classmethod
    def tearDownClass(cls):
        cls.gpu.close()

    def random(self, *shape):
        return self.rng.standard_normal(shape, dtype=np.float32)

    def test_q8(self):
        g = self.gpu
        x = self.random(64, 2048)
        packed = np.empty((64, 64), dtype=[("d", "<f2"), ("q", "i1", 32)])
        packed["d"] = self.rng.uniform(0.0001, 0.01, (64, 64))
        packed["q"] = self.rng.integers(-127, 128, (64, 64, 32))
        decoded = (packed["d"].astype("f")[:, :, None] * packed["q"]).reshape(64, 2048)
        weight, src = g.upload(packed), g.upload(x)
        out = g.alloc(x.nbytes)
        g.run("embed", (3,), 3, g.upload(np.array([0, 63, 3], "i")), weight, out)
        np.testing.assert_array_equal(g.floats(out, (3, 2048)), decoded[[0, 63, 3]])
        g.run("project_codes", (2, 17), 2, 17, src, weight, out)
        np.testing.assert_allclose(g.floats(out, (2, 17)), x[:2] @ decoded[:17].T, atol=3e-5)
        scales, x16 = g.alloc(64 * 8), g.alloc(x.nbytes // 2)
        g.run("v_row_scale_f16", (64,), 64, 2048, src, scales, x16)
        g.run("g_gemm_q8_0_store", (1, 1), 64, 2048, 64, x16, scales, weight, out)
        expected = x.astype("e").astype("f") @ decoded.astype("e").astype("f").T
        # RDNA3 WMMA and CPU BLAS accumulate 2048 products differently.
        # Bound both normwise error and the worst individual result.
        got = g.floats(out, (64, 64))
        self.assertLess(np.linalg.norm(got - expected) / np.linalg.norm(expected), 2e-5)
        self.assertLess(np.max(np.abs(got - expected)), 1e-3)
        # The dense integer dot product lives on a 1/128 grid. Check that
        # every term is accounted for, also bounding sub-grid roundoff.
        packed["d"] = 1 / 128
        integers = self.rng.integers(-2, 3, x.shape).astype("f")
        g.upload(packed, weight)
        g.upload(integers, src)
        g.run("v_row_scale_f16", (64,), 64, 2048, src, scales, x16)
        g.run("g_gemm_q8_0_store", (1, 1), 64, 2048, 64, x16, scales, weight, out)
        exact = integers @ (packed["q"].astype("f").reshape(64, 2048).T / 128)
        dense = g.floats(out, (64, 64))
        np.testing.assert_array_equal(np.rint(dense * 128), exact * 128)
        np.testing.assert_allclose(dense, exact, rtol=0, atol=2e-5)
        # A one-hot input isolates each unpacked weight. Allow one FP32 ULP
        # for WMMA arithmetic and require exact recovery of each i8 code.
        # Exercise every quantization block and all 32 offsets.
        columns = np.arange(64) * 32 + np.arange(64) % 32
        selectors = np.zeros_like(x)
        selectors[np.arange(64), columns] = 1
        g.upload(selectors, src)
        g.run("v_row_scale_f16", (64,), 64, 2048, src, scales, x16)
        g.run("g_gemm_q8_0_store", (1, 1), 64, 2048, 64, x16, scales, weight, out)
        oracle = packed["q"].reshape(64, 2048)[:, columns].T
        actual = g.floats(out, (64, 64))
        np.testing.assert_array_equal(np.rint(actual * 128), oracle)
        np.testing.assert_array_max_ulp(actual, oracle.astype("f") / 128, maxulp=1)

    def test_noncausal(self):
        g = self.gpu
        n = 9
        q, k, v, gate = [self.random(n, h, 256) for h in (8, 2, 2, 8)]
        y = g.alloc(q.nbytes)
        g.run("d3_full_attention", (n, 8), n, *map(g.upload, (q, k, v, gate)), y)
        score = np.einsum("thd,shd->hts", q, k.repeat(4, axis=1)) / 16
        prob = np.exp(score - score.max(axis=2, keepdims=True))
        prob /= prob.sum(axis=2, keepdims=True)
        expected = np.einsum("hts,shd->thd", prob, v.repeat(4, axis=1)) / (1 + np.exp(-gate))
        np.testing.assert_allclose(g.floats(y, q.shape), expected, atol=2e-5)

    def test_rope(self):
        g = self.gpu
        pos = np.array([[1, 1, 1], [50, 52, 57], [8191, 8191, 8191]], dtype="i")
        x = self.random(3, 8, 2, 256)
        w = self.random(256)
        q, gate = g.alloc(x.nbytes // 2), g.alloc(x.nbytes // 2)
        g.run("rope_query", (3, 8), 3, g.upload(x), g.upload(w), g.upload(pos), q, gate)
        np.testing.assert_array_equal(g.floats(gate, (3, 8, 256)), x[:, :, 1])
        expected = x[:, :, 0] / np.sqrt((x[:, :, 0] ** 2).mean(-1, keepdims=True) + 1e-6) * w
        j = np.arange(32)
        phase = pos[:, None, j % 3] * 1e7 ** (-j / 32.0)
        z = (expected[:, :, :32] + 1j * expected[:, :, 32:64]) * np.exp(1j * phase)
        expected[:, :, :32], expected[:, :, 32:64] = z.real, z.imag
        np.testing.assert_allclose(g.floats(q, expected.shape), expected, atol=0.003)

    def test_delta_net(self):
        g = self.gpu
        n = 11
        x = self.random(n, 6144)
        w = self.random(6144, 4) / 2
        alpha, beta = self.random(n, 16), self.random(n, 16)
        a, bias = -np.abs(self.random(16)), self.random(16)
        conv, inv, y = g.alloc(x.nbytes), g.alloc(n * 32 * 4), g.alloc(n * 2048 * 4)
        g.run("conv", (n, 24), n, g.upload(x), g.upload(w), conv)
        padded = np.pad(x, ((3, 0), (0, 0)))
        c = sum(padded[i : i + n] * w[:, i] for i in range(4))
        c = c / (1 + np.exp(-c))
        np.testing.assert_allclose(g.floats(conv, c.shape), c, atol=2e-6)
        g.run("g_gdn_qk_norm", (n,), n, conv, inv)
        g.run(
            "g_gdn_recurrence_pf", (16, 8), n, conv, inv, *map(g.upload, (alpha, beta, a, bias)), y
        )
        q, k, v = c.reshape(n, 3, 16, 128).transpose(1, 0, 2, 3)

        def norm(u):
            return u / np.sqrt(np.sum(u * u, axis=2, keepdims=True) + 1e-6)

        q, k = norm(q) / np.sqrt(128), norm(k)
        s = np.zeros((16, 128, 128), dtype="f")
        expected = []
        for t in range(n):
            s *= np.exp(a * np.logaddexp(alpha[t] + bias, 0))[:, None, None]
            delta = (v[t] - np.einsum("hij,hj->hi", s, k[t])) / (1 + np.exp(-beta[t, :, None]))
            s += delta[:, :, None] * k[t, :, None, :]
            expected.append(np.einsum("hij,hj->hi", s, q[t]))
        np.testing.assert_allclose(g.floats(y, (n, 16, 128)), expected, atol=1e-5)
