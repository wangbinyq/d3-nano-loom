import json
import os
import unittest
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from bench.cases import choice, corpus, image, invalid, length_case, noul, score
from d3loom.protocol import Service, answer, pixels, prompt, question, resize
from d3loom.server import unique


class Profile(unittest.TestCase):
    def test_options(self):
        self.assertEqual(
            question({"type": "choice", "criteria": {"z": "文", "a": None}}),
            (["z", "a"], ["z: 文", "a"]),
        )
        self.assertEqual(question(noul("q"))[1], ["No / false", "Yes / true"])
        self.assertEqual(question(score("q", "poor", {"rank": 2}))[1], ["poor", '{"rank": 2}'])
        self.assertEqual(len(question(choice("q", *map(str, range(255))))[0]), 255)

    def test_scores_and_ties(self):
        result = answer(score("", "bad", "okay", "good"), ["0", "1", "2"], np.log([0.1, 0.2, 0.7]))
        self.assertAlmostEqual(result["score"], 1.6)
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1)
        self.assertEqual(answer(choice("", "B", "A"), ["B", "A"], np.zeros(2))["choice"], "B")
        self.assertEqual(answer(noul(""), ["false", "true"], np.zeros(2))["noul"], 0.5)

    def test_invalid_before_inference(self):
        stub = Service.__new__(Service)
        for key, value in invalid().items():
            if key in ("choice256", "score11", "bad_noul", "empty_choice", "score1", "bad_type"):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    question(value["questions"]["q"])
            else:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    stub.decide(value)
        for value in [
            dict(corpus()["en"], videos=["x"]),
            dict(corpus()["en"], image="x"),
            dict(corpus()["en"], state=[{"type": "image_url", "image_url": "x"}]),
        ]:
            with self.assertRaises(ValueError):
                stub.decide(value)
        with self.assertRaises(ValueError):
            json.loads(r'{"name":1,"\u006eame":2}', object_pairs_hook=unique)

    def test_image_size_and_decoding(self):
        self.assertEqual(resize(128, 128), (256, 256))
        self.assertEqual(resize(2560, 2560), (1280, 1280))
        self.assertEqual(resize(301, 267), (288, 256))
        for fmt in ("PNG", "JPEG", "WEBP"):
            rgb = pixels(image("red", fmt=fmt))
            self.assertEqual(rgb.shape, (256, 256, 3))
            self.assertGreater(rgb[0, 0, 0], 230)
        with self.assertRaises(ValueError):
            pixels("https://example.invalid/test.png")


@unittest.skipUnless(os.getenv("D3_MODELS"), "set D3_MODELS for tokenizer contract tests")
class Inputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ["D3_MODELS"])
        cls.tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        cls.cfg = json.loads((root / "decision_config.json").read_text())

    def encode(self, item):
        return prompt(
            self.tok,
            self.cfg["codes"],
            item["state"],
            next(iter(item["questions"].values())),
            list(map(pixels, item.get("images", []))),
        )[1]

    def test_limit_and_codes(self):
        self.assertEqual(len(self.encode(length_case(8095))[0]), 8192)
        with self.assertRaisesRegex(ValueError, "8193"):
            self.encode(length_case(8096))
        ids = [self.tok.encode(s, add_special_tokens=False).ids for s in self.cfg["codes"]]
        self.assertEqual(ids, [[t] for t in self.cfg["token_ids"]])
        self.assertEqual(self.cfg["codes"][-1], "JT")

    def test_text(self):
        item = corpus()["object2"]
        ids, pos, spans, count = self.encode(item)
        self.assertEqual((len(ids), count, spans), (116, 2, []))
        self.assertTrue(np.all(pos == np.arange(116)[:, None]))
        decoded = self.tok.decode(ids, skip_special_tokens=False)
        self.assertIn(
            'State:\n{"ticket": {"note": "发票重复扣款", "status": "open"}, "n": 2}', decoded
        )
        self.assertIn("Options:\nA: support: 技术支持\nB: payment: 账单", decoded)
        self.assertTrue(decoded.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))

    def test_mrope(self):
        ids, pos, spans, _ = self.encode(corpus()["left"])
        self.assertEqual(len(ids), 189)
        s = spans[0][0]
        self.assertEqual(ids[s - 1 : s + 97], [248053] + [248056] * 96 + [248054])
        self.assertEqual(pos[s + 95].tolist(), [s, s + 7, s + 11])
        self.assertEqual(pos[s + 96].tolist(), [s + 12] * 3)
        ids, pos, spans, _ = self.encode(corpus()["two_images"])
        self.assertEqual(len(spans), 2)
        self.assertEqual(pos[-1].tolist(), [len(ids) - 1 - 2 * (64 - 8)] * 3)
