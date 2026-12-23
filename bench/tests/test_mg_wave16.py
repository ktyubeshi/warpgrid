import unittest

from tools.mg_wave16 import VARIANTS, summarize


class TestWave16(unittest.TestCase):
    @staticmethod
    def fixture():
        rows = []
        for variant in VARIANTS:
            split = {"multi": 1, "fp32_1": 1, "fp32_2": 2, "fp32_8": 8, "sg8_8": 8}.get(variant, 4)
            for part in ("q", "k", "v", "gate"):
                for i in range(4):
                    rows.append(["error", variant, part, i, 16, 1, 0.5, 0.25, 4])
            for i in range(24):
                rows.append(["time", variant, i, (i+1)*(2 if variant == "fp32" else 1), split])
        return rows

    def test_aggregate_and_pair(self):
        summary = summarize(self.fixture())
        self.assertEqual(summary["sg8"]["relative_l2"], 0.25)
        self.assertEqual(summary["sg8"]["elements"], 256)
        self.assertEqual(summary["fp32"]["paired_ratio"], 2)
        self.assertEqual(summary["multi"]["splits"], 1)

    def test_incomplete_or_duplicate(self):
        rows = self.fixture()
        for bad in (rows[1:], rows[:-1], rows+[rows[0]], rows+[rows[-1]]):
            with self.assertRaises(ValueError):
                summarize(bad)

    def test_bad_metrics(self):
        for row, col, value in ((0, 5, 17), (0, 7, -1), (0, 8, 3), (0, 6, float("inf")),
                                (-1, 3, float("nan")), (-1, 4, 4), (-1, 2, 24)):
            rows = self.fixture()
            rows[row][col] = value
            with self.subTest(row=row, col=col), self.assertRaises(ValueError):
                summarize(rows)
