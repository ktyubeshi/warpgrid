import unittest

from tools.mg_wave9 import check_rounds, prompt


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
