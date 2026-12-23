"""Synthetic teacher histories only. No model or Metal execution."""
import copy
import unittest

from tools.mg_wave17_history import digest, history


class TestVerifiedHistory(unittest.TestCase):
    def setUp(self):
        prompt, plain, actual = [101, 102], [11, 12, 13, 14, 15, 16, 17], [11, 12, 13, 14, 91, 16, 17]
        self.plain = dict(prompt_ids=prompt, gen_ids=plain, prompt_sha256=digest(prompt), output_sha256=digest(plain))
        self.trial = dict(variant="off", chunk=2048, slots=1, cached_tokens=0, prompt_tokens=len(prompt),
                          prompt_sha256=digest(prompt), output_sha256=digest(actual),
                          spec_rounds=3, emitted=6, request_total_ms=1)
        self.rows = [dict(type="tree_truth", ids=actual),
                     dict(type="diag", light_target_verify_calls=0, light_df2_chained_calls=3,
                          w8_prompt_unavailable=0, w8_lookup_ns=0)]
        for i, drafts in enumerate(([12, 76, 77], [14, 15], [16])):
            self.rows.append(dict(type="spec_round", round_idx=i, source="df2_chained",
                                  verify_m=len(drafts)+1, verify_k=len(drafts), committed_inputs=2,
                                  emitted=2, accepted=1, stop_reason="none"))
            self.rows.append(dict(type="tree_shadow", round_idx=i, pos=2+2*i, offset=1+2*i,
                                  remaining=6-2*i, anchor=actual[2*i], drafts=drafts))

    def test_uses_real_rejected_suffixes(self):
        header, prefix, calls = history(self.plain, self.trial, self.rows)
        self.assertEqual(header, ("WG17H1", 2, 4, 3, 1, 1, 91))
        self.assertEqual(prefix, [101, 102, 11, 12, 13, 14, 15])
        self.assertEqual(calls, [(2, 4, 2, 11, 12, 76, 77), (4, 3, 2, 13, 14, 15)])

    def test_rejects_impossible_acceptance_and_incomplete_histories(self):
        for index, change in [(2, dict(accepted=0)), (2, dict(source="w8_suffix")),
                              (3, dict(drafts=[12, 13, 77])), (3, dict(drafts=[92, 76, 77])),
                              (3, dict(pos=1)), (3, dict(anchor=13)), (3, dict(offset=2)),
                              (3, dict(remaining=5)), (5, dict(drafts=[14, 91]))]:
            rows = copy.deepcopy(self.rows)
            rows[index].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                history(self.plain, self.trial, rows)
        with self.assertRaises(ValueError):
            history(self.plain, self.trial, self.rows[:-1])
        with self.assertRaises(ValueError):
            history(self.plain, dict(self.trial, output_sha256="bad"), self.rows)
