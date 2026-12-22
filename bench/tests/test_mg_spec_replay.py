import json
import os
import tempfile
import unittest

from tools import mg_spec_replay as sr


def _has_helper() -> bool:
    return os.path.isfile(sr.default_helper_path())


def _require_helper(tc: unittest.TestCase) -> None:
    if not _has_helper():
        if os.environ.get("WARPGRID_ALLOW_MISSING_HELPER") == "1":
            tc.skipTest("WARPGRID_ALLOW_MISSING_HELPER=1 and tools/mg_lookup_replay missing")
        tc.fail("tools/mg_lookup_replay is missing; build `make tools/mg_lookup_replay` (do not silently skip in CI)")


class TestMgSpecReplay(unittest.TestCase):
    def _build_synthetic_trace(self, tmpdir, output_ids, prompt_ids, rounds, case_id="syn"):
        ts_dir = os.path.join(tmpdir, "token_streams")
        os.makedirs(ts_dir, exist_ok=True)
        with open(os.path.join(ts_dir, "r0.json"), "w", encoding="utf-8") as f:
            json.dump({
                "schema_version": "e22.v1",
                "request_id": "r0",
                "case_id": case_id,
                "prompt_ids": prompt_ids,
                "output_ids": output_ids,
            }, f)
        with open(os.path.join(tmpdir, "rounds.jsonl"), "w", encoding="utf-8") as f:
            for r in rounds:
                f.write(json.dumps(r) + "\n")

    def test_unbounded_python_chunked_append_equivalence(self):
        seq = [1, 2, 3, 4, 8, 9, 10, 11, 1, 2, 3, 4, 8, 9, 99, 1, 2, 3]
        idx_all = sr.DynamicEngramIndex(orders=(4, 8), max_k=4, ring_capacity=64)
        idx_all.build_from_prompt(seq)
        idx_chk = sr.DynamicEngramIndex(orders=(4, 8), max_k=4, ring_capacity=64)
        idx_chk.build_from_prompt(seq[:5])
        for t in seq[5:]:
            idx_chk.append_token(t)
        a = idx_all.lookup_top3(4, 4, 3)
        b = idx_chk.lookup_top3(4, 4, 3)
        strip_origin = lambda ps: [{k: v for k, v in p.__dict__.items() if k != "origin"} for p in ps]
        self.assertEqual(strip_origin(a), strip_origin(b))

    def test_missing_helper_fails_without_opt_in(self):
        with tempfile.TemporaryDirectory() as d:
            self._build_synthetic_trace(d, [4, 8], [1, 2, 3], [])
            with self.assertRaises(FileNotFoundError):
                sr.replay_trace_dir(d, helper_bin="/nonexistent/mg_lookup_replay", check_cpp_shadow=False)

    def test_finite_cpp_eviction_differs_from_unbounded_python(self):
        _require_helper(self)
        # §3.1 N=32768 case: finite 8 MiB evicts heavily -> miss, unbounded Python hits 32!
        prompt = list(range(32768)) + list(range(31))
        out = [31, 32, 33, 34, 35, 36, 37, 38]
        rounds = [{
            "request_id": "r0", "round_id": 0, "pos": len(prompt), "requested_k": 7,
            "anchor_id": 31, "draft_ids": [32, 33, 34, 35, 36, 37, 38],
            "accepted_prefix": 7, "committed_kv": 8, "chained_ns": 45000000, "commit_host_ns": 0, "lookup_ns": 0,
        }]
        with tempfile.TemporaryDirectory() as d:
            self._build_synthetic_trace(d, out, prompt, rounds)
            r_cpp = sr.replay_trace_dir(d, max_k=7, max_index_bytes=8 * 1024 * 1024, ring_capacity=65536, check_cpp_shadow=False)
            r_py = sr.replay_trace_dir(d, max_k=7, unbounded_python_only=True, check_cpp_shadow=False)
            self.assertEqual(r_cpp["reference_mode"], "finite_cpp_engram")
            self.assertEqual(r_py["reference_mode"], "unbounded_python_reference")
            self.assertEqual(r_cpp["engram_runtime"]["evictions_before_first_round"], 98370)
            self.assertGreaterEqual(r_cpp["engram_runtime"]["total_evictions"], 98370)
            self.assertEqual(r_cpp["overall"]["e24_primary_top1_nocd"]["hits"], 0)
            self.assertEqual(r_py["overall"]["e24_primary_top1_nocd"]["hits"], 1)

    def test_shadow_verified_even_with_evictions_and_fails_on_zero_or_mismatch(self):
        _require_helper(self)
        prompt = list(range(4096)) + list(range(31))
        out = [31, 32, 33, 34, 35, 36, 37, 38]
        p_ng = sr.ngram_lookup_full(prompt, 31, 7, 2, 4, 1, len(prompt))
        p_ng4 = sr.ngram_lookup_full(prompt, 31, 7, 4, 4, 4, len(prompt))
        p_pr = sr.ngram_lookup_prompt_only(prompt, len(prompt), 31, 7, 2, 4, 1)
        # Obtain exact finite C++ proposal for shadow check (evictions=649 > 0!)
        with tempfile.TemporaryDirectory() as d:
            base_r = {
                "request_id": "r0", "round_id": 0, "pos": len(prompt), "requested_k": 7,
                "anchor_id": 31, "draft_ids": [32, 33, 34, 35, 36, 37, 38],
                "accepted_prefix": 7, "committed_kv": 8, "chained_ns": None, "verify_only_ns": 40000000,
                "draft_ns": 5000000, "commit_host_ns": 1000000, "lookup_ns": 0,
            }
            # First run without shadow to get exact finite hit record
            self._build_synthetic_trace(d, out, prompt, [base_r])
            r_no_sh = sr.replay_trace_dir(d, max_k=7, check_cpp_shadow=True)
            self.assertEqual(r_no_sh["cpp_shadow_crosscheck"]["status"], "failed")  # 0 checked -> failed
            self.assertEqual(r_no_sh["engram_runtime"]["evictions_before_first_round"], 649)
            self.assertGreaterEqual(r_no_sh["engram_runtime"]["total_evictions"], 649)

            # Fallback cost must include draft_ns (5 + 40 + 1 = 46ms)
            self.assertAlmostEqual(r_no_sh["overall"]["e24_primary_top1_nocd"]["offline_estimate_uncond_on_hit"]["df2_est_tok_s"],
                                   1000.0 * 8.0 / 46.0, places=3)

            # Bad shadow mismatch must fail
            bad_r = dict(base_r, shadow={"ngram_full": p_ng.__dict__, "ngram_4x4": p_ng4.__dict__,
                                         "prompt_only": p_pr.__dict__, "engram_top3": []})
            self._build_synthetic_trace(d, out, prompt, [bad_r])
            r_bad = sr.replay_trace_dir(d, max_k=7, check_cpp_shadow=True)
            self.assertEqual(r_bad["cpp_shadow_crosscheck"]["status"], "failed")
            self.assertEqual(r_bad["cpp_shadow_crosscheck"]["mismatches"], 1)

            # Positive shadow parity check EVEN WITH evictions == 649 > 0
            good_eng = {
                "hit": True, "source": "dynamic_engram", "matched_n": 32,
                "key_start": 0, "cont_pos": 32, "avail": len(prompt) - 32, "len": 7,
                "support": 1, "last_seen_pos": 32, "origin": "prompt", "cooldown_active": False,
                "tokens": [32, 33, 34, 35, 36, 37, 38],
            }
            good_r = dict(base_r, shadow={"ngram_full": p_ng.__dict__, "ngram_4x4": p_ng4.__dict__,
                                          "prompt_only": p_pr.__dict__, "engram_top3": [good_eng]})
            self._build_synthetic_trace(d, out, prompt, [good_r])
            r_ok = sr.replay_trace_dir(d, max_k=7, check_cpp_shadow=True)
            self.assertEqual(r_ok["cpp_shadow_crosscheck"]["status"], "verified")
            self.assertEqual(r_ok["cpp_shadow_crosscheck"]["checked_rounds"], 1)
            self.assertEqual(r_ok["cpp_shadow_crosscheck"]["mismatches"], 0)
            self.assertEqual(r_ok["engram_runtime"]["evictions_before_first_round"], 649)
            self.assertGreaterEqual(r_ok["engram_runtime"]["total_evictions"], 649)

    def test_unmeasured_cost_and_group_split(self):
        st = sr.StrategyStats("s", False, 7)
        for g in ("g0", "g1", "g2", "g3"):
            st.add_round(g, 500, sr.Proposal(hit=True, source="dynamic_engram", matched_n=8, len=5, support=2,
                                             origin="prompt", tokens=[1, 2, 3, 4, 5]),
                         [1, 2, 3, 4, 5], 2, 46.0, 0.1, None, False)
        self.assertEqual(st.unmeasured_hits, 4)
        ev = sr.eval_group_split_thresholds(st.records)
        self.assertEqual(ev["status"], "evaluated")
        self.assertEqual(ev["num_groups"], 4)

    def test_wave7_3group_split_and_stratified_int_keys(self):
        st3 = sr.StrategyStats("s3", False, 7)
        for g in ("g0", "g1", "g2"):
            st3.add_round(g, 500, sr.Proposal(hit=True, source="dynamic_engram", matched_n=8, len=5, support=2,
                                              origin="prompt", tokens=[1, 2, 3, 4, 5]),
                          [1, 2, 3, 4, 5], 2, 46.0, 0.1, None, False)
        ev3 = sr.eval_group_split_thresholds(st3.records)
        self.assertEqual(ev3["status"], "evaluated")
        self.assertEqual(ev3["train"]["rounds"], 1)
        self.assertEqual(ev3["val"]["rounds"], 1)
        self.assertEqual(ev3["test"]["rounds"], 1)

        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "cost.json")
            with open(p, "w", encoding="utf-8") as f:
                json.dump({"stratified": {"default|default|<1k": {"2": 25, "4": 30}}}, f)
            tbl = sr.parse_cost_table(p)
            self.assertEqual(sr.lookup_verify_ms(tbl, 1, quant="int4", layout="row_major", kv_len=100), (25.0, True))
            self.assertEqual(sr.lookup_verify_ms(tbl, 2, quant="int4", layout="row_major", kv_len=100), (27.5, False))

    def test_wave7_tail_truncation_lookup_sep_and_incomplete_shadow(self):
        _require_helper(self)
        prompt = list(range(1, 12)) + [1, 2, 3]
        drafts = list(range(5, 12))
        rr = {
            "request_id": "r0", "round_id": 0, "pos": len(prompt), "anchor_id": 4, "requested_k": 7,
            "draft_ids": drafts, "accepted_prefix": 7, "committed_kv": 8, "rem_out": 1,
            "emitted_new": 1, "verify_k": 7, "verify_out_ids": drafts + [12],
            "chained_ns": 10_000_000, "commit_host_ns": 0,
            "lookup_ns": 1_000_000, "ngram_full_ns": 300_000, "ngram_4x4_ns": 300_000,
            "prompt_only_ns": 300_000, "engram_lookup_ns": 100_000, "index_update_ns": 40_000,
        }
        with tempfile.TemporaryDirectory() as d:
            self._build_synthetic_trace(d, [4, 5], prompt, [rr])
            res = sr.replay_trace_dir(d, check_cpp_shadow=False, cost_table={8: 10.0})
            en = res["overall"]["e24_primary_top1_nocd"]
            self.assertEqual(en["censored_hits"], 1)
            self.assertAlmostEqual(en["mean_lookup_ms"], 0.1, places=6)
            self.assertAlmostEqual(res["overall"]["e23b_ngram_full_uncond"]["mean_lookup_ms"], 0.3, places=6)
            gain = en["offline_estimate_uncond_on_hit"]["est_gain_vs_df2"]
            # Update overhead (0.04ms) applies identically to both or only Engram (10ms vs 10.14ms <= 0).
            self.assertLessEqual(gain, 0.0)

        # Incomplete shadow (1 of 2 rounds missing shadow) must NOT be verified
        no_hit = {"ngram_full": {"hit": False}, "ngram_4x4": {"hit": False}, "prompt_only": {"hit": False}, "engram_top3": []}
        a = {"request_id": "r0", "round_id": 0, "pos": 3, "anchor_id": 4, "requested_k": 7, "draft_ids": [90],
             "accepted_prefix": 0, "committed_kv": 1, "rem_out": 2, "emitted_new": 1, "verify_k": 1,
             "verify_out_ids": [5, 91], "chained_ns": 10_000_000, "commit_host_ns": 0, "lookup_ns": 0, "shadow": no_hit}
        b = {"request_id": "r0", "round_id": 1, "pos": 4, "anchor_id": 5, "requested_k": 7, "draft_ids": [92],
             "accepted_prefix": 0, "committed_kv": 1, "rem_out": 1, "emitted_new": 1, "verify_k": 1,
             "verify_out_ids": [6, 93], "chained_ns": 10_000_000, "commit_host_ns": 0, "lookup_ns": 0}
        with tempfile.TemporaryDirectory() as d:
            self._build_synthetic_trace(d, [4, 5, 6], [1, 2, 3], [a, b])
            res_inc = sr.replay_trace_dir(d, check_cpp_shadow=True)
            self.assertEqual(res_inc["cpp_shadow_crosscheck"]["status"], "incomplete")

        # Output vs accepted draft mismatch must raise ValueError
        bad = {"request_id": "r0", "round_id": 0, "pos": 3, "anchor_id": 4, "requested_k": 7, "draft_ids": [90, 91],
               "accepted_prefix": 2, "committed_kv": 3, "rem_out": 2, "emitted_new": 2, "verify_k": 2,
               "verify_out_ids": [90, 91, 92], "chained_ns": 10_000_000, "commit_host_ns": 0, "lookup_ns": 0, "shadow": no_hit}
        with tempfile.TemporaryDirectory() as d:
            self._build_synthetic_trace(d, [4, 5, 6], [1, 2, 3], [bad])
            with self.assertRaises(ValueError):
                sr.replay_trace_dir(d, check_cpp_shadow=True)

    def test_wave8_empty_partial_shadow_multi_manifest_and_unmeasured_lookup(self):
        _require_helper(self)
        # P1-2: {"shadow": {}} and partial shadow MUST NOT verify.
        base_r = {
            "request_id": "r0", "round_id": 0, "pos": 3, "anchor_id": 4, "requested_k": 7,
            "draft_ids": [90], "accepted_prefix": 0, "committed_kv": 1, "rem_out": 1,
            "emitted_new": 1, "verify_k": 1, "verify_out_ids": [5, 91],
            "chained_ns": 10_000_000, "commit_host_ns": 0, "lookup_ns": 0,
        }
        for sh_obj in ({}, {"ngram_full": {"hit": False}}):
            with self.subTest(shadow=sh_obj):
                with tempfile.TemporaryDirectory() as d:
                    self._build_synthetic_trace(d, [4, 5], [1, 2, 3], [dict(base_r, shadow=sh_obj)])
                    res = sr.replay_trace_dir(d, check_cpp_shadow=True)
                    self.assertNotEqual(res["cpp_shadow_crosscheck"]["status"], "verified")

        # P2-3: Per-run manifest_*.json resolves distinct quant formats per request.
        prompt = list(range(1, 12)) + [1, 2, 3]
        drafts = list(range(5, 12))
        with tempfile.TemporaryDirectory() as d:
            ts_dir = os.path.join(d, "token_streams")
            os.makedirs(ts_dir, exist_ok=True)
            with open(os.path.join(d, "manifest_run_i4.json"), "w", encoding="utf-8") as f:
                json.dump({"run_id": "run_i4", "quant_format": "int4", "flags": {"prepack_eff": "off"}}, f)
            with open(os.path.join(d, "manifest_run_fp4.json"), "w", encoding="utf-8") as f:
                json.dump({"run_id": "run_fp4", "quant_format": "nvfp4", "flags": {"prepack_eff": "off"}}, f)
            for rid, run_id in (("r_i4", "run_i4"), ("r_fp4", "run_fp4")):
                with open(os.path.join(ts_dir, f"{rid}.json"), "w", encoding="utf-8") as f:
                    json.dump({"schema_version": "e22.v1", "request_id": rid, "run_id": run_id,
                               "case_id": rid, "prompt_ids": prompt, "output_ids": [4] + drafts + [12]}, f)
            with open(os.path.join(d, "rounds.jsonl"), "w", encoding="utf-8") as f:
                for rid, run_id in (("r_i4", "run_i4"), ("r_fp4", "run_fp4")):
                    f.write(json.dumps({
                        "request_id": rid, "run_id": run_id, "round_id": 0, "pos": len(prompt),
                        "anchor_id": 4, "requested_k": 7, "draft_ids": drafts, "accepted_prefix": 7,
                        "committed_kv": 8, "rem_out": 9, "emitted_new": 8, "verify_k": 7,
                        "verify_out_ids": drafts + [12], "chained_ns": 20_000_000, "commit_host_ns": 0,
                        "lookup_ns": 100_000, "ngram_full_ns": 25_000, "ngram_4x4_ns": 25_000,
                        "prompt_only_ns": 25_000, "engram_lookup_ns": 25_000, "index_update_ns": 0,
                    }) + "\n")
            ct = {"stratified": {"int4|row_major|<1k": {8: 10.0}, "nvfp4|row_major|<1k": {8: 30.0}}}
            res_m = sr.replay_trace_dir(d, check_cpp_shadow=False, cost_table=ct)
            # int4 round uses 10.025ms, nvfp4 round uses 30.025ms => total 40.05ms for 16 emitted toks.
            en = res_m["overall"]["e24_primary_top1_nocd"]
            self.assertEqual(en["hits"], 2)
            self.assertEqual(en["unmeasured_hits"], 0)
            self.assertAlmostEqual(en["offline_estimate_uncond_on_hit"]["est_tok_s"],
                                   16000.0 / 40.05, places=3)

        # P2-4: Missing per-method *_ns with lookup_ns=0 must NOT be treated as measured.
        with tempfile.TemporaryDirectory() as d:
            rr = {
                "request_id": "r0", "round_id": 0, "pos": len(prompt), "anchor_id": 4, "requested_k": 7,
                "draft_ids": drafts, "accepted_prefix": 7, "committed_kv": 8, "rem_out": 8,
                "emitted_new": 8, "verify_k": 7, "verify_out_ids": drafts + [12],
                "chained_ns": 20_000_000, "commit_host_ns": 0, "lookup_ns": 0,
            }
            self._build_synthetic_trace(d, [4] + drafts, prompt, [rr])
            res_u = sr.replay_trace_dir(d, check_cpp_shadow=False, cost_table={8: 10.0})
            en_u = res_u["overall"]["e24_primary_top1_nocd"]
            self.assertNotEqual(en_u["lookup_timing_status"], "measured")
            est = en_u["offline_estimate_uncond_on_hit"]
            self.assertTrue(est["unmeasured_lookup_cost"])
            self.assertIsNone(est["est_tok_s"])
            self.assertIsNone(est["est_gain_vs_df2"])
            self.assertEqual(sr.eval_group_split_thresholds(
                [("g0", True, 8, 5, 2, "prompt", 500, 20.0, 8, 10.0, 6, 0.0, False)]
            )["status"], "unmeasured_lookup_overhead")

    def test_wave8_e42_hardening_b_e_f(self):
        _require_helper(self)
        # 42b: empty shadow -> failed, hit=false with non-empty tokens -> failed,
        # duplicate/out-of-order round_id -> failed, masked subset -> partial.
        base_r = {
            "request_id": "r0", "round_id": 0, "pos": 3, "anchor_id": 4, "requested_k": 7,
            "draft_ids": [90], "accepted_prefix": 0, "committed_kv": 1, "rem_out": 2,
            "emitted_new": 1, "verify_k": 1, "verify_out_ids": [5, 91],
            "chained_ns": 10_000_000, "commit_host_ns": 0, "lookup_ns": 0,
        }
        with tempfile.TemporaryDirectory() as d:
            self._build_synthetic_trace(d, [4, 5], [1, 2, 3], [dict(base_r, shadow={})])
            self.assertEqual(sr.replay_trace_dir(d, check_cpp_shadow=True)["cpp_shadow_crosscheck"]["status"], "failed")
        with tempfile.TemporaryDirectory() as d:
            bad_hit = {"ngram_full": {"hit": False, "tokens": [1]}, "ngram_4x4": {"hit": False},
                       "prompt_only": {"hit": False}, "engram_top3": []}
            self._build_synthetic_trace(d, [4, 5], [1, 2, 3], [dict(base_r, shadow=bad_hit)])
            self.assertEqual(sr.replay_trace_dir(d, check_cpp_shadow=True)["cpp_shadow_crosscheck"]["status"], "failed")
        with tempfile.TemporaryDirectory() as d:
            r1 = dict(base_r, round_id=0, shadow={"ngram_full": {"hit": False}})
            self._build_synthetic_trace(d, [4, 5], [1, 2, 3], [r1])
            with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"quant_format": "int4", "flags": {"prepack_eff": "off", "shadow_methods": ["ngram_full"]}}, f)
            res_sub = sr.replay_trace_dir(d, check_cpp_shadow=True)
            self.assertEqual(res_sub["cpp_shadow_crosscheck"]["status"], "partial")
            self.assertEqual(res_sub["cpp_shadow_crosscheck"]["per_method_counts"]["ngram_full"]["checked"], 1)
        with tempfile.TemporaryDirectory() as d:
            r0 = dict(base_r, round_id=1, pos=3, anchor_id=4)
            r1 = dict(base_r, round_id=0, pos=4, anchor_id=5)
            self._build_synthetic_trace(d, [4, 5, 6], [1, 2, 3], [r0, r1])
            self.assertEqual(sr.replay_trace_dir(d, check_cpp_shadow=False)["structural_errors"][0].split(":")[0],
                             "out_of_order_round_id")

        # 42e: Composite (run_id, request_id), reverse-order determinism, ambiguous legacy manifest.json.
        prompt = list(range(1, 12)) + [1, 2, 3]
        drafts = list(range(5, 12))
        for order in ((("run_a", "int4", 10.0), ("run_b", "nvfp4", 30.0)),
                      (("run_b", "nvfp4", 30.0), ("run_a", "int4", 10.0))):
            with tempfile.TemporaryDirectory() as d:
                ts_dir = os.path.join(d, "token_streams")
                os.makedirs(ts_dir, exist_ok=True)
                with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as f:
                    json.dump({"quant_format": "int4", "flags": {"prepack_eff": "off"}}, f)
                for rid, qfmt, _ms in order:
                    with open(os.path.join(d, f"manifest_{rid}.json"), "w", encoding="utf-8") as f:
                        json.dump({"run_id": rid, "quant_format": qfmt, "flags": {"prepack_eff": "off"}}, f)
                    with open(os.path.join(ts_dir, f"{rid}_same.json"), "w", encoding="utf-8") as f:
                        json.dump({"schema_version": "e22.v1", "run_id": rid, "request_id": "same_req",
                                   "case_id": rid, "prompt_ids": prompt, "output_ids": [4] + drafts + [12]}, f)
                with open(os.path.join(d, "rounds.jsonl"), "w", encoding="utf-8") as f:
                    for rid, _q, _ms in order:
                        f.write(json.dumps({
                            "run_id": rid, "request_id": "same_req", "round_id": 0, "pos": len(prompt),
                            "anchor_id": 4, "requested_k": 7, "draft_ids": drafts, "accepted_prefix": 7,
                            "committed_kv": 8, "rem_out": 8, "emitted_new": 8, "verify_k": 7,
                            "verify_out_ids": drafts + [12], "chained_ns": 20_000_000, "commit_host_ns": 0,
                            "lookup_ns": 0, "ngram_full_ns": 0, "ngram_4x4_ns": 0, "prompt_only_ns": 0,
                            "engram_lookup_ns": 0, "index_update_ns": 0,
                        }) + "\n")
                ct = {"stratified": {"int4|row_major|<1k": {8: 10.0}, "nvfp4|row_major|<1k": {8: 30.0}}}
                res_o = sr.replay_trace_dir(d, check_cpp_shadow=False, cost_table=ct)
                self.assertEqual(res_o["requests"], 2)
                en = res_o["overall"]["e24_primary_top1_nocd"]
                self.assertEqual(en["lookup_timing_status"], "measured")
                self.assertAlmostEqual(en["offline_estimate_uncond_on_hit"]["est_tok_s"], 16000.0 / 40.0, places=3)

        # 42e: Corrupt manifest & ambiguous legacy manifest across two runs lacking per-run manifests.
        with tempfile.TemporaryDirectory() as d:
            ts_dir = os.path.join(d, "token_streams")
            os.makedirs(ts_dir, exist_ok=True)
            with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"quant_format": "int4", "flags": {"prepack_eff": "off"}}, f)
            with open(os.path.join(d, "manifest_bad.json"), "w", encoding="utf-8") as f:
                f.write("{not valid json")
            for rid in ("ra", "rb"):
                with open(os.path.join(ts_dir, f"{rid}.json"), "w", encoding="utf-8") as f:
                    json.dump({"schema_version": "e22.v1", "run_id": rid, "request_id": "r0",
                               "case_id": rid, "prompt_ids": prompt, "output_ids": [4] + drafts + [12]}, f)
            with open(os.path.join(d, "rounds.jsonl"), "w", encoding="utf-8") as f:
                for rid in ("ra", "rb"):
                    f.write(json.dumps({
                        "run_id": rid, "request_id": "r0", "round_id": 0, "pos": len(prompt),
                        "anchor_id": 4, "requested_k": 7, "draft_ids": drafts, "accepted_prefix": 7,
                        "committed_kv": 8, "rem_out": 8, "emitted_new": 8, "verify_k": 7,
                        "verify_out_ids": drafts + [12], "chained_ns": 20_000_000, "commit_host_ns": 0,
                        "lookup_ns": 0, "engram_lookup_ns": 0, "index_update_ns": 0,
                    }) + "\n")
            res_amb = sr.replay_trace_dir(d, check_cpp_shadow=False, cost_table={8: 10.0})
            self.assertTrue(any("corrupt_manifest" in e for e in res_amb["structural_errors"]))
            self.assertIsNone(res_amb["overall"]["e24_primary_top1_nocd"]["offline_estimate_uncond_on_hit"]["est_gain_vs_df2"])

        # 42f: Missing index_update_ns must NOT be treated as 0; interpolated verify marks "estimated".
        with tempfile.TemporaryDirectory() as d:
            rr = {
                "request_id": "r0", "round_id": 0, "pos": len(prompt), "anchor_id": 4, "requested_k": 7,
                "draft_ids": drafts, "accepted_prefix": 7, "committed_kv": 8, "rem_out": 8,
                "emitted_new": 8, "verify_k": 7, "verify_out_ids": drafts + [12],
                "chained_ns": 20_000_000, "commit_host_ns": 0, "lookup_ns": 1000, "engram_lookup_ns": 1000,
            }
            self._build_synthetic_trace(d, [4] + drafts + [12], prompt, [rr])
            res_mu = sr.replay_trace_dir(d, check_cpp_shadow=False, cost_table={7: 9.0, 9: 11.0})
            en_mu = res_mu["overall"]["e24_primary_top1_nocd"]
            self.assertEqual(en_mu["lookup_timing_status"], "unmeasured_missing_update_ns")
            self.assertEqual(en_mu["verify_cost_status"], "estimated")
            self.assertIsNone(en_mu["offline_estimate_uncond_on_hit"]["est_gain_vs_df2"])

    def test_wave8_e43_suffix_replay(self):
        _require_helper(self)
        prompt = [1, 2, 3, 4, 10, 11, 12, 13, 14, 1, 2, 3]
        out = [4, 10, 11, 12, 13, 14, 15]
        rr = {
            "request_id": "r0", "round_id": 0, "pos": len(prompt), "anchor_id": 4, "requested_k": 7,
            "draft_ids": [10, 11, 12, 13, 14, 15, 16], "accepted_prefix": 5, "committed_kv": 6,
            "rem_out": 6, "emitted_new": 6, "verify_k": 7,
            "verify_out_ids": [10, 11, 12, 13, 14, 15, 99, 100],
            "chained_ns": 20_000_000, "commit_host_ns": 0, "lookup_ns": 0,
        }
        with tempfile.TemporaryDirectory() as d:
            self._build_synthetic_trace(d, out, prompt, [rr])
            res = sr.replay_trace_dir(d, check_cpp_shadow=False, cost_table={6: 12.0, 8: 15.0})
            sf = res["overall"]["e43_suffix_drafter"]
            self.assertEqual(sf["hits"], 1)
            self.assertEqual(sf["mean_lcp_on_hit"], 5.0)
            self.assertEqual(sf["lookup_timing_status"], "measured")


if __name__ == "__main__":
    unittest.main()
