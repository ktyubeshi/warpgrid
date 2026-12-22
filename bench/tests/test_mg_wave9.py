import unittest

from tools.mg_wave9 import check_rounds, check_tile, prompt


class TestWave9(unittest.TestCase):
    def test_widths_and_hardware_counters(self):
        rows = [{"source": "w8_suffix", "verify_m": w} for w in (16, 32, 64, 64)]
        rows.append({"source": "df2_chained", "verify_m": 8})
        diag = dict(w8_suffix_rounds=4, light_target_verify_calls=4,
                    w8_df2_rounds=1, light_df2_chained_calls=1)
        self.assertEqual(check_rounds(rows, diag), {16: 1, 32: 1, 64: 2})
        for key in diag:
            for bad in (None, True, 0):
                with self.assertRaises(ValueError):
                    check_rounds(rows, {**diag, key: bad})
        for row in (dict(source="w8_suffix", verify_m=15), dict(source="df2_fallback")):
            with self.assertRaises(ValueError):
                check_rounds([row] + rows[1:], diag)

    def test_copy_suffix_is_fixed_across_lengths(self):
        for case in ("2k", "8k", "32k"):
            self.assertTrue(prompt(case).endswith(prompt("copy")))

    def test_tile_dispatch(self):
        self.assertEqual(check_tile("off", {}, {}), 0)
        for variant in ("group", "small", "wide"):
            flags = {"w10_tile": variant}
            self.assertEqual(check_tile(variant, flags, {"w10_calls": 208}), 208)
            for count in (0, True, -1, None):
                with self.assertRaises(ValueError):
                    check_tile(variant, flags, {"w10_calls": count})
            with self.assertRaises(ValueError):
                check_tile(variant, {}, {"w10_calls": 208})
            with self.assertRaises(ValueError):
                check_tile("off", {}, {"w10_calls": 208})
