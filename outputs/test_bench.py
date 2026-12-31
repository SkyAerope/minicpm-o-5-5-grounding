import unittest

from bench import score


class TestCoordinates(unittest.TestCase):
    def test_bounds(self):
        sample = {"img_size": [101, 201], "bbox": [90, 190, 100, 200]}
        for raw, mode in [
            ("[1000,1000]", "norm"),
            ("[90,190]", "pixel"),
            ("[900,900,1000,1000]", "box"),
        ]:
            self.assertTrue(score(raw, mode, sample)[1])
        for raw in [
            "[-1,80]",
            "[101,200]",
            "[true,200]",
            "[20.0,30]",
            "click [95,191]",
            "[1,2,3]",
        ]:
            self.assertEqual(score(raw, "pixel", sample), (None, False))
        self.assertEqual(score("[1001,1000]", "norm", sample), (None, False))
        self.assertEqual(score("[800,800,0,0]", "box", sample), (None, False))
        self.assertEqual(score("[500,500]", "norm", sample), ([50, 100], False))


class TestPairedMetrics(unittest.TestCase):
    def test_discordant(self):
        from report import stats

        def prediction(hit):
            return {"hit": hit, "xy": [1, 1] if hit else None, "sec": 1}

        rows = [
            {
                "res": {"text": prediction(a), "voice": prediction(b)},
                "bbox": [0, 0, 2, 2],
            }
            for a, b in [
                (True, True),
                (True, False),
                (True, False),
                (False, True),
                (False, False),
            ]
        ]
        result = stats(rows)
        self.assertEqual(result["text_only"], 2)
        self.assertEqual(result["other_only"], 1)
        self.assertAlmostEqual(result["loss"], 0.2)
        self.assertAlmostEqual(result["degradation"], 2 / 3)
        self.assertEqual(result["drift_n"], 1)
        self.assertEqual(result["mcnemar"], 1)
