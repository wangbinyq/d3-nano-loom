"""Exercise the actual loopback service, without installing or calling llama.cpp."""

import os
import unittest
from pathlib import Path
from types import SimpleNamespace

from bench.cases import corpus, image, invalid, length_case
from bench.run import as_json, fetch, server


@unittest.skipUnless(
    os.getenv("D3_TEST_GPU") == "1" and os.getenv("D3_MODELS"),
    "set D3_TEST_GPU=1 and D3_MODELS for end-to-end tests",
)
class Loopback(unittest.TestCase):
    def test_systemone(self):
        cases = corpus()
        args = SimpleNamespace(models=Path(os.environ["D3_MODELS"]))
        stats = {}
        with server("loom", args, stats) as port:

            def post(data):
                code, response, _ = fetch(port, as_json(data))
                self.assertEqual(code, 200, response)
                self.assertEqual(response["usage"]["output_tokens"], 0)
                return response["answers"]

            def color(key):
                return post(cases[key])["color"]

            red, blank, blue = map(color, ("red", "no_image", "blue"))
            self.assertEqual((red["choice"], blue["choice"]), ("red", "blue"))
            self.assertGreater(red["probabilities"]["red"] - blank["probabilities"]["red"], 0.5)
            self.assertGreater(blue["probabilities"]["blue"] - blank["probabilities"]["blue"], 0.4)
            for key in ("left", "right"):
                self.assertEqual(post(cases[key])["side"]["choice"], key)
            self.assertEqual(post(cases["two_images"])["last"]["choice"], "blue")
            for fmt in ("JPEG", "WEBP"):
                payload = dict(cases["no_image"], files=[image("red", size=(160, 160), fmt=fmt)])
                self.assertEqual(post(payload)["color"]["choice"], "red")
            self.assertEqual(post(cases["zh"])["route"]["choice"], "出行")
            self.assertEqual(post(cases["object2"])["route"]["choice"], "payment")
            mixed = post(cases["mixed3"])
            self.assertEqual(list(mixed), ["route", "lost", "timing"])
            self.assertLess(mixed["lost"]["noul"], 0.5)
            self.assertGreater(mixed["timing"]["score"], 1)
            self.assertEqual(red, color("red"))
            for name, item in {
                **invalid(),
                "over": length_case(8096),
                "videos": dict(cases["en"], videos=["invalid"]),
            }.items():
                self.assertEqual(fetch(port, as_json(item))[0], 400, name)
            for raw in [b"{", b'{"state":NaN}', b'{"state":1,"state":2}']:
                self.assertEqual(fetch(port, raw)[0], 400)
            self.assertEqual(blue, color("blue"))
        self.assertGreater(stats["gpu"]["launches"], 0)
