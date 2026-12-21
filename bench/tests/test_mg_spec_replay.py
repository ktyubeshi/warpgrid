import json
import os
import tempfile
import unittest

from tools import mg_spec_replay as sr


class TestMgSpecReplay(unittest.TestCase):
    def _build_synthetic_trace(self, tmpdir, output_ids, prompt_ids, rounds):
        ts_dir = os.path.join(tmpdir, "token_streams")
        os.makedirs(ts_dir, exist_ok=True)
        with open(os.path.join(ts_dir, "r0.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "schema_version": "e22.v1",
                    "request_id": "r0",
                    "case_id": "syn",
                    "prompt_ids": prompt_ids,
                    "output_ids": output_ids,
                },
                f,
            )
        with open(os.path.join(tmpdir, "rounds.jsonl"), "w", encoding="utf-8") as f:
            for r in rounds:
                f.write(json.dumps(r) + "\n")

    def test_chunked_append_equivalence(self):
        seq = [1, 2, 3, 4, 8, 9, 10, 11, 1, 2, 3, 4, 8, 9, 99, 1, 2, 3]
        idx_all = sr.DynamicEngramIndex(orders=(4, 8), max_k=4, ring_capacity=64)
        idx_all.build_from_prompt(seq)

        idx_chk = sr.DynamicEngramIndex(orders=(4, 8), max_k=4, ring_capacity=64)
        idx_chk.build_from_prompt(seq[:5])
        for t in seq[5:]:
            idx_chk.append_token(t)

        a = idx_all.lookup_top3(4, 4, 3)
        b = idx_chk.lookup_top3(4, 4, 3)
        # Origin depends on prompt_len (18 vs 5); all other fields must match identically.
        strip_origin = lambda ps: [{k: v for k, v in p.__dict__.items() if k != "origin"} for p in ps]
        self.assertEqual(strip_origin(a), strip_origin(b))
        self.assertEqual([p.origin for p in a], ["prompt", "prompt"])
        self.assertEqual([p.origin for p in b], ["generated", "boundary"])

    def test_future_mutation_invariance_and_determinism(self):
        prompt = [1, 2, 3, 4, 8, 9, 10, 11, 1, 2, 3]
        out_a = [4, 8, 9, 10, 11, 20, 21, 22]
        out_b = [4, 8, 9, 99, 77, 66, 55, 44]  # mutated strictly after offset 2

        def mk_rounds(out):
            return [
                {
                    "request_id": "r0",
                    "round_id": 0,
                    "pos": len(prompt),
                    "requested_k": 4,
                    "anchor_id": out[0],
                    "draft_ids": [out[1], out[2], 0, 0],
                    "accepted_prefix": 2,
                    "committed_kv": 3,
                    "chained_ns": 45000000,
                    "commit_host_ns": 100000,
                    "lookup_ns": 50000,
                }
            ]

        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            self._build_synthetic_trace(d1, out_a, prompt, mk_rounds(out_a))
            self._build_synthetic_trace(d2, out_b, prompt, mk_rounds(out_b))
            r1 = sr.replay_trace_dir(d1, orders_primary=(4, 8, 16, 32), max_k=4, check_cpp_shadow=False)
            r2 = sr.replay_trace_dir(d2, orders_primary=(4, 8, 16, 32), max_k=4, check_cpp_shadow=False)
            r1b = sr.replay_trace_dir(d1, orders_primary=(4, 8, 16, 32), max_k=4, check_cpp_shadow=False)
            self.assertEqual(r1["overall"], r1b["overall"])
            # Candidate hit and positions 0..1 conditional acceptance must be identical despite future mutation at index 3.
            s1 = r1["overall"]["e24_4_8_16_32_top1_cd"]
            s2 = r2["overall"]["e24_4_8_16_32_top1_cd"]
            self.assertEqual(s1["hits"], s2["hits"])
            self.assertEqual(s1["mean_cand_len_on_hit"], s2["mean_cand_len_on_hit"])
            self.assertEqual(s1["cond_accept_by_pos"][0], s2["cond_accept_by_pos"][0])
            self.assertEqual(s1["cond_accept_by_pos"][1], s2["cond_accept_by_pos"][1])
            self.assertEqual(s1["cond_accept_by_pos"][2]["matched"], 1)
            self.assertEqual(s2["cond_accept_by_pos"][2]["matched"], 0)

    def test_right_censored_conditional_acceptance(self):
        prompt = [1, 2, 3, 4, 8, 9, 10, 11, 1, 2, 3]
        out = [4, 8, 9]  # only 2 tokens available after anchor -> pos 2,3 right-censored
        rounds = [
            {
                "request_id": "r0",
                "round_id": 0,
                "pos": len(prompt),
                "requested_k": 4,
                "anchor_id": 4,
                "draft_ids": [8, 9, 0, 0],
                "accepted_prefix": 2,
                "committed_kv": 3,
                "chained_ns": 45000000,
                "commit_host_ns": 0,
                "lookup_ns": 0,
            }
        ]
        with tempfile.TemporaryDirectory() as d:
            self._build_synthetic_trace(d, out, prompt, rounds)
            r = sr.replay_trace_dir(d, max_k=4, check_cpp_shadow=False)
            ca = r["overall"]["e24_4_8_16_32_top1_cd"]["cond_accept_by_pos"]
            self.assertEqual(ca[0]["eligible"], 1)
            self.assertEqual(ca[0]["matched"], 1)
            self.assertEqual(ca[1]["eligible"], 1)
            self.assertEqual(ca[1]["matched"], 1)
            self.assertEqual(ca[2]["eligible"], 0)
            self.assertIsNone(ca[2]["rate"])
            self.assertEqual(ca[3]["eligible"], 0)

    def test_cpp_shadow_schema_roundtrip(self):
        prompt = [1, 2, 3, 4, 8, 9, 10, 11, 1, 2, 3]
        out = [4, 8, 9, 10, 11]
        p_ng = sr.ngram_lookup_full(prompt, 4, 4, 2, 4, 1, len(prompt))
        p_ng4 = sr.ngram_lookup_full(prompt, 4, 4, 4, 4, 4, len(prompt))
        p_pr = sr.ngram_lookup_prompt_only(prompt, len(prompt), 4, 4, 2, 4, 1)
        idx = sr.DynamicEngramIndex(orders=(4, 8, 16, 32), max_k=4)
        idx.build_from_prompt(prompt)
        eng = idx.lookup_top3(4, 4, 3)

        rounds_ok = [
            {
                "request_id": "r0",
                "round_id": 0,
                "pos": len(prompt),
                "requested_k": 4,
                "anchor_id": 4,
                "draft_ids": [8, 9, 10, 11],
                "accepted_prefix": 4,
                "committed_kv": 5,
                "chained_ns": 45000000,
                "commit_host_ns": 0,
                "lookup_ns": 0,
                "shadow": {
                    "ngram_full": p_ng.__dict__,
                    "ngram_4x4": p_ng4.__dict__,
                    "prompt_only": p_pr.__dict__,
                    "engram_top3": [p.__dict__ for p in eng],
                },
            }
        ]
        with tempfile.TemporaryDirectory() as d:
            self._build_synthetic_trace(d, out, prompt, rounds_ok)
            res = sr.replay_trace_dir(d, max_k=4, check_cpp_shadow=True)
            self.assertEqual(res["cpp_shadow_crosscheck"]["checked_rounds"], 1)
            self.assertEqual(res["cpp_shadow_crosscheck"]["mismatches"], 0)

        rounds_bad = [dict(rounds_ok[0], shadow=dict(rounds_ok[0]["shadow"], ngram_full={"hit": False}))]
        with tempfile.TemporaryDirectory() as d:
            self._build_synthetic_trace(d, out, prompt, rounds_bad)
            res = sr.replay_trace_dir(d, max_k=4, check_cpp_shadow=True)
            self.assertEqual(res["cpp_shadow_crosscheck"]["mismatches"], 1)


if __name__ == "__main__":
    unittest.main()
