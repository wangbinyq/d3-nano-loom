"""One-shot Qwen3.5 hybrid forwards with D3's last-position readout."""

import json

import numpy as np

from . import assets, gguf
from .gpu import GPU

MAX_TOKENS = 8192
MAX_PATCHES = 6400  # 1,638,400 pixels / 16**2
ROW = 2048 * 4
Q8_ROW = 64 * 34


def tiled(n):
    return (n + 63) // 64 * 64


class Model:
    """Shared scratch requires serialized calls. No previous prompt state survives."""

    def __init__(self, root):
        assets.acquire(root)
        self.config = json.loads((root / "decision_config.json").read_text())
        self.gpu = g = GPU()
        self.text = gguf.load(g, root / assets.GGUF, self.config["token_ids"])
        self.vision = gguf.load(g, root / assets.VISION)
        self.ids = g.alloc(MAX_TOKENS * 4)
        self.pos = g.alloc(MAX_TOKENS * 12)
        self.logits = g.alloc(255 * 4)
        self.rgb = g.alloc(MAX_PATCHES * 16 * 16 * 3)
        self.pixels = g.alloc(MAX_PATCHES * 16 * 16 * 3 * 4)
        self.x16 = g.alloc(MAX_TOKENS * 6144 * 2, clear=True)
        self.scales = g.alloc(MAX_TOKENS * 2 * 4, clear=True)
        # Matrix tiles round up to 64. Dead rows are never read by attention,
        # the recurrence, residuals, the merger or the readout.
        self.h = g.alloc(MAX_TOKENS * ROW)
        self.norm = g.alloc(MAX_TOKENS * ROW)
        self.a = g.alloc(MAX_TOKENS * 6144 * 4)
        self.b = g.alloc(MAX_TOKENS * 6144 * 4)
        self.c = g.alloc(MAX_TOKENS * ROW)
        self.d = g.alloc(MAX_TOKENS * ROW)
        self.e = g.alloc(MAX_TOKENS * ROW)
        self.inv = g.alloc(MAX_TOKENS * 32 * 4)
        self.alpha = g.alloc(MAX_TOKENS * 16 * 4)
        self.beta = g.alloc(MAX_TOKENS * 16 * 4)

    def pack(self, rows, k, x):
        self.gpu.run("v_row_scale_f16", (rows,), rows, k, x, self.scales, self.x16)

    def matmul(self, rows, k, n, weight, out, vision=False):
        m = tiled(rows)
        if vision:
            name = f"v_gemm_f16_store_{k}x{n}"
            grid = (m // 64, n // 64)
        else:
            name = "g_gemm_q8_0_store"
            grid = (n // 64, m // 64)
        self.gpu.run(name, grid, m, k, n, self.x16, self.scales, weight, out)

    def add(self, rows, width, x, delta):
        size = rows * width
        self.gpu.run("v_ew_add", (size // 256,), size, x, delta, x)

    def image(self, pixels, destination):
        """Project RGB8 to merged text-space features directly on the GPU."""
        g, w = self.gpu, self.vision
        height, width, channels = pixels.shape
        gh, gw = height // 16, width // 16
        t = gh * gw
        if (
            height % 32
            or width % 32
            or channels != 3
            or pixels.dtype != np.uint8
            or not 1 <= t <= MAX_PATCHES
            or max(height, width) > 16384
        ):
            raise ValueError("invalid image tensor")
        h, x, q, o, f = self.c, self.norm, self.a, self.d, self.b
        g.upload(pixels, self.rgb)
        g.run("v_pixels_0p5_0p5_0p5", (pixels.size // 256,), pixels.size, self.rgb, self.pixels)
        g.run(
            "v_patch_16_1024_f16_block2_dual_bias",
            (t,),
            t,
            gw,
            width,
            self.pixels,
            w["v.patch_embd.weight"],
            w["v.patch_embd.weight.1"],
            w["v.patch_embd.bias"],
            h,
        )
        g.run("v_pos_interp_1024_48_block2_ac", (t,), t, gw, gh, w["v.position_embd.weight"], h)

        def ln(key):
            g.run("v_norm_ln_1024", (t,), t, h, w[key + ".weight"], w[key + ".bias"], x)

        def linear(rows, k, n, key, src, dst, activation="none"):
            self.pack(rows, k, src)
            self.matmul(rows, k, n, w[key + ".weight"], dst, vision=True)
            g.run(f"v_bias_{activation}_{n}", (rows, n // 256), rows, dst, w[key + ".bias"], dst)

        for i in range(24):
            p = f"v.blk.{i}."
            ln(p + "ln1")
            linear(t, 1024, 3072, p + "attn_qkv", x, q)
            for offset in (0, 1024):
                g.run(f"v_rope_qwen_vision_64x16_s3072_o{offset}_block2", (t,), t, gw, q)
            g.run(
                "v_attn_64x16_s3072_0_1024_2048_full_wmma32",
                (tiled(t) // 64, 16),
                t,
                gw,
                q,
                q,
                q,
                o,
            )
            linear(t, 1024, 1024, p + "attn_out", o, x)
            self.add(t, 1024, h, x)
            ln(p + "ln2")
            linear(t, 1024, 4096, p + "ffn_up", x, f, "gelu_tanh")
            linear(t, 4096, 1024, p + "ffn_down", f, x)
            self.add(t, 1024, h, x)
        ln("v.post_ln")
        # The patch kernel emits adjacent 2x2 groups, so this reshape is free.
        linear(t // 4, 4096, 4096, "mm.0", x, f, "gelu_tanh")
        linear(t // 4, 4096, 2048, "mm.2", f, o)
        g.copy(destination, o, t // 4 * ROW)

    def recurrent(self, n, p):
        g, w = self.gpu, self.text
        # Fused GGUF tensors store full consecutive sets of output rows.
        qkvz = w[p + "attn_qkv_gate.weight"]
        ba = w[p + "ssm_beta_alpha.weight"]
        self.matmul(n, 2048, 6144, qkvz, self.a)
        self.matmul(n, 2048, 2048, qkvz + 6144 * Q8_ROW, self.c)
        g.run("project_codes", (n, 16), n, 16, self.norm, ba, self.beta)
        g.run("project_codes", (n, 16), n, 16, self.norm, ba + 16 * Q8_ROW, self.alpha)
        g.run("conv", (n, 24), n, self.a, w[p + "ssm_conv1d.weight"], self.b)
        g.run("g_gdn_qk_norm", (n,), n, self.b, self.inv)
        g.run(
            "g_gdn_recurrence_pf",
            (16, 8),
            n,
            self.b,
            self.inv,
            self.alpha,
            self.beta,
            w[p + "ssm_a"],
            w[p + "ssm_dt.bias"],
            self.d,
        )
        g.run("g_gdn_norm_gate", (n, 2), n, self.d, w[p + "ssm_norm.weight"], self.c, self.e)
        return w[p + "ssm_out.weight"]

    def attention(self, n, p):
        g, w = self.gpu, self.text
        self.matmul(n, 2048, 4096, w[p + "attn_q.weight"], self.a)
        self.matmul(n, 2048, 512, w[p + "attn_k.weight"], self.b)
        self.matmul(n, 2048, 512, w[p + "attn_v.weight"], self.d)
        g.run(
            "rope_query",
            (n, 8),
            n,
            self.a,
            w[p + "attn_q_norm.weight"],
            self.pos,
            self.c,
            self.norm,
        )
        g.run("rope_key", (n, 2), n, self.b, w[p + "attn_k_norm.weight"], self.pos, self.a)
        g.run("d3_full_attention", (n, 8), n, self.c, self.a, self.d, self.norm, self.e)
        return w[p + "attn_output.weight"]

    def forward(self, ids, positions, images, count):
        g, w = self.gpu, self.text
        n = len(ids)
        if not 1 <= n <= MAX_TOKENS or not 1 <= count <= 255:
            raise ValueError("invalid token or option count")
        if (
            positions.shape != (n, 3)
            or positions.dtype != np.int32
            or min(ids) < 0
            or max(ids) >= 248320
        ):
            raise ValueError("invalid input tensors")
        g.upload(np.asarray(ids, np.int32), self.ids)
        g.upload(positions, self.pos)
        g.run("embed", (n,), n, self.ids, w["token_embd.weight"], self.h)
        for offset, pixels in images:
            if offset < 0 or offset + pixels.shape[0] * pixels.shape[1] // 1024 > n:
                raise ValueError("bad image span")
            self.image(pixels, self.h + offset * ROW)

        for i in range(24):
            p = f"blk.{i}."
            g.run("rms", (n,), n, self.h, w[p + "attn_norm.weight"], self.norm)
            self.pack(n, 2048, self.norm)
            proj = self.attention(n, p) if i % 4 == 3 else self.recurrent(n, p)
            self.pack(n, 2048, self.e)
            self.matmul(n, 2048, 2048, proj, self.c)
            self.add(n, 2048, self.h, self.c)
            g.run("rms", (n,), n, self.h, w[p + "post_attention_norm.weight"], self.norm)
            self.pack(n, 2048, self.norm)
            self.matmul(n, 2048, 6144, w[p + "ffn_gate.weight"], self.a)
            self.matmul(n, 2048, 6144, w[p + "ffn_up.weight"], self.b)
            g.run("swiglu", (n, 24), n, self.a, self.b)
            self.pack(n, 6144, self.b)
            self.matmul(n, 6144, 2048, w[p + "ffn_down.weight"], self.c)
            self.add(n, 2048, self.h, self.c)

        last = self.h + (n - 1) * ROW
        g.run("rms", (1,), 1, last, w["output_norm.weight"], self.norm)
        g.run("project_codes", (1, count), 1, count, self.norm, w["readout"], self.logits)
        logits = g.floats(self.logits, count).astype(np.float64)
        if not np.isfinite(logits).all():
            raise ArithmeticError("non-finite readout")
        return logits
