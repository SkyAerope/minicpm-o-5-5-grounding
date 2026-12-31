import json
import unittest
from pathlib import Path

from ablate import region, score_point


class TestAblation(unittest.TestCase):
    def test_inverse(self):
        rect = (51, 92, 152, 293)
        target = (101, 192, 151, 292)
        self.assertEqual(score_point("[500,500]", rect, target), ([101, 192], True))
        self.assertEqual(score_point("[1000,1000]", rect, target), ([151, 292], True))
        self.assertEqual(score_point("[0,0]", rect, target), ([51, 92], False))
        for s in ["[10,20,30,40]", "[false,0]", "[-1,0]", "[1001,0]"]:
            self.assertEqual(score_point(s, rect, target), (None, False))

    def test_cases(self):
        for line in Path("outputs/direct.jsonl").read_bytes().splitlines()[120:]:
            r = json.loads(line)
            x, y, u, v = region(r)
            w, h = r["img_size"]
            a, b, c, d = r["bbox"]
            self.assertTrue(0 <= x <= a < c <= u <= w and 0 <= y <= b < d <= v <= h)
            p = r["res"]["text"]
            self.assertEqual(
                score_point(p["raw"], (0, 0, w, h), r["bbox"]), (p["xy"], p["hit"])
            )
