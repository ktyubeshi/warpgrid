import unittest

from tools.mg_wave14 import audit


class TestRoutes(unittest.TestCase):
    def setUp(self):
        self.rounds = [dict(round_idx=i, verify_m=8, verify_k=7, source="df2_chained",
                            emitted=2, committed_inputs=2, accepted=1) for i in range(2)]
        self.diag = dict(light_target_verify_calls=0, light_df2_chained_calls=2,
                         w8_suffix_rounds=0, w8_df2_rounds=2, w8_prompt_unavailable=1,
                         w8_lookup_ns=12)
        self.trial = dict(emitted=4, spec_rounds=2, request_total_ms=123)

    def check(self, expected, widths=None):
        return audit(self.rounds, self.diag, self.trial, "adaptive", expected, widths)

    def test_silent_fallback(self):
        self.assertEqual(self.check("df2")["reason"], "prompt_unavailable")
        with self.assertRaises(ValueError):
            self.check("suffix")

    def test_sequence(self):
        for row, m in zip(self.rounds, (16, 32)):
            row.update(verify_m=m, verify_k=m-1, source="w8_suffix")
        self.diag.update(light_target_verify_calls=2, light_df2_chained_calls=0,
                         w8_suffix_rounds=2, w8_df2_rounds=0)
        self.check("suffix", [16, 32])
        with self.assertRaises(ValueError):
            self.check("suffix", [32, 16])
        self.diag["light_target_verify_calls"] = 0
        with self.assertRaises(ValueError):
            self.check("suffix")

    def test_duplicate_and_bad_counts(self):
        for key, value in (("round_idx", 0), ("round_idx", True), ("emitted", -1),
                           ("accepted", 8), ("verify_m", 9)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit([self.rounds[0], dict(self.rounds[1], **{key: value})],
                      self.diag, self.trial, "adaptive", "df2")
