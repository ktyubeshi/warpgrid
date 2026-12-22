import unittest

from tools import mg_wave4_bench as wb


def _make_pair(
    cid="c1",
    pid=0,
    a_dec=100.0,
    b_dec=80.0,
    a_sha="aaa",
    b_sha="aaa",
    a_emit=255,
    b_emit=255,
    a_stop="length",
    b_stop="length",
    b_lookup_req="off",
    b_lookup_eff="off",
    b_counter=10,
    a_counter=0,
    b_prepack_req="off",
    b_prepack_eff="off",
    b_fallback="none",
    dup_b_startup=False,
    quant="int4",
):
    ia = {"case_id": cid, "pair_id": pid, "tag": "A", "inv_id": f"r_{cid}_{pid}_A"}
    ib = {"case_id": cid, "pair_id": pid, "tag": "B", "inv_id": f"r_{cid}_{pid}_B"}
    sa = {
        "type": "startup", "run_id": ia["inv_id"], "model_revision": "m1", "assistant_revision": "a1",
        "fallback_reason": "none",
        "flags": {
            "quant_format": quant, "opt_profile": "m3_ultra", "draft_k": 7, "max_seq_len": 8192, "max_slots": 1,
            "lookup_req": "off", "lookup_eff": "off", "prepack_req": "off", "prepack_eff": "off",
            "prepack_fallback_reason": "none",
        },
    }
    sb = {
        "type": "startup", "run_id": ib["inv_id"], "model_revision": "m1", "assistant_revision": "a1",
        "fallback_reason": "none",
        "flags": {
            "quant_format": quant, "opt_profile": "m3_ultra", "draft_k": 7, "max_seq_len": 8192, "max_slots": 1,
            "lookup_req": b_lookup_req, "lookup_eff": b_lookup_eff,
            "prepack_req": b_prepack_req, "prepack_eff": b_prepack_eff,
            "prepack_fallback_reason": "none",
        },
    }
    ta = {
        "type": "trial", "run_id": ia["inv_id"], "prompt_sha256": "p1", "prompt_tokens": 100,
        "output_sha256": a_sha, "decode_ms": a_dec, "ttft_ms": 10.0, "request_total_ms": a_dec + 10.0,
        "emitted": a_emit, "stop_reason": a_stop, "fallback_reason": "none", "spec_rounds": 50, "mean_accepted": 2.0,
    }
    tb = {
        "type": "trial", "run_id": ib["inv_id"], "prompt_sha256": "p1", "prompt_tokens": 100,
        "output_sha256": b_sha, "decode_ms": b_dec, "ttft_ms": 10.0, "request_total_ms": b_dec + 10.0,
        "emitted": b_emit, "stop_reason": b_stop, "fallback_reason": b_fallback, "spec_rounds": 50, "mean_accepted": 2.0,
    }
    da = {"type": "diag", "run_id": ia["inv_id"], "light_prepack_gate_up_calls": a_counter}
    db = {"type": "diag", "run_id": ib["inv_id"], "light_prepack_gate_up_calls": b_counter}
    rows = [sa, ta, da, sb, tb, db]
    if dup_b_startup:
        rows.append(dict(sb))
    return [ia, ib], rows


class TestMgWave5Bench(unittest.TestCase):
    def test_w8_missing_conflicting_and_negative_controls(self):
        flags = {"w8_route_req": "cost", "w8_route_eff": "cost"}
        diag = {"w8_suffix_rounds": 0, "w8_engram_rounds": 0, "w8_df2_rounds": 2}
        check = wb._auto_flag_counter_checks
        self.assertEqual(check(flags, flags, diag, diag), [])
        for bad in ({}, dict(diag, w8_engram_rounds=1), dict(diag, w8_df2_rounds=0)):
            self.assertTrue(check(flags, flags, bad, diag))
        self.assertTrue(check(flags, dict(flags, w8_route_eff="off"), diag, diag))


    def test_wave9_adaptive_dispatch(self):
        flags = {"w8_route_req": "adaptive", "w8_route_eff": "adaptive"}
        diag = {"w8_suffix_rounds": 1, "w8_engram_rounds": 0, "w8_df2_rounds": 2}
        check = wb._auto_flag_counter_checks
        self.assertEqual(check(flags, flags, diag, diag), [])
        self.assertTrue(check(flags, flags, dict(diag, w8_engram_rounds=1), diag))
        self.assertTrue(check(flags, dict(flags, w8_route_eff="cost"), diag, diag))

    def test_positive_speedup_vs_time_reduction_and_balanced_schedule(self):
        invs, rows = _make_pair(a_dec=100.0, b_dec=80.0, b_prepack_req="sg8_32x64", b_prepack_eff="sg8_32x64", b_counter=52)
        summary, verdicts = wb.evaluate_ab_run(
            mode="off",
            cases_meta=[{"case_id": "c1", "bench_tokens": 256}],
            invocations=invs,
            rows=rows,
            bootstrap_iters=200,
            require_candidate_counters=["light_prepack_gate_up_calls"],
            forbid_baseline_counters=["light_prepack_gate_up_calls"],
            expected_baseline_lookup="off",
            expected_candidate_lookup="off",
            expected_baseline_prepack="off",
            expected_candidate_prepack="sg8_32x64",
        )
        self.assertTrue(summary["eligible"], verdicts)
        self.assertAlmostEqual(summary["official_speedup"], 0.25, places=9)
        self.assertAlmostEqual(summary["official_time_reduction"], 0.20, places=9)

        sched = wb.build_balanced_schedule(20, 422, "off:c1")
        self.assertEqual(sched.count(("A", "B")), 10)
        self.assertEqual(sched.count(("B", "A")), 10)
        self.assertEqual(sched, wb.build_balanced_schedule(20, 422, "off:c1"))

    def test_negative_controls_all_rejected(self):
        cases = [{"case_id": "c1", "bench_tokens": 256}]
        bad_specs = [
            ("halved_time_bad_sha", dict(a_dec=100.0, b_dec=50.0, a_sha="aaa", b_sha="bbb"), {}),
            ("short_eos", dict(a_emit=12, b_emit=12, a_stop="eos", b_stop="eos"), {}),
            ("same_sha_diff_emitted", dict(a_sha="aaa", b_sha="aaa", a_emit=255, b_emit=254), {}),
            ("dynamic_downgraded_shadow", dict(b_lookup_req="dynamic", b_lookup_eff="shadow"), {"expected_candidate_lookup": "dynamic"}),
            ("duplicate_run_id", dict(dup_b_startup=True), {}),
            ("target_pso_zero", dict(b_counter=0), {"require_candidate_counters": ["light_prepack_gate_up_calls"]}),
            ("nan_decode_time", dict(b_dec=float("nan")), {}),
            ("nonpositive_decode_time", dict(b_dec=0.0), {}),
        ]
        for name, pkw, ekw in bad_specs:
            with self.subTest(name=name):
                invs, rows = _make_pair(**pkw)
                summary, verdicts = wb.evaluate_ab_run(
                    mode="off", cases_meta=cases, invocations=invs, rows=rows, bootstrap_iters=100, **ekw
                )
                self.assertFalse(summary["eligible"], f"{name} unexpectedly eligible")
                self.assertIsNone(summary["official_speedup"], f"{name} leaked official_speedup")
                self.assertTrue(len(verdicts[0]["reasons"]) > 0)

    def test_env_isolation_and_conflict_rejection(self):
        env, conflicts = wb.build_isolated_env({}, {"WARPGRID_MG_LOOKUP": "off"}, {"WARPGRID_MG_PREPACK": "sg8_32x64"})
        self.assertEqual(env["WARPGRID_MG_LOOKUP"], "off")
        self.assertEqual(env["WARPGRID_MG_PREPACK"], "sg8_32x64")
        with self.assertRaises(ValueError):
            wb.build_isolated_env({"WARPGRID_MG_PREPACK": "off"}, {}, {"WARPGRID_MG_PREPACK": "sg8_32x64"})

    def test_quant_formats_not_pooled_together(self):
        i1, r1 = _make_pair(cid="c_i4", quant="int4", a_dec=100.0, b_dec=80.0)
        i2, r2 = _make_pair(cid="c_fp4", quant="nvfp4", a_dec=100.0, b_dec=90.0)
        summary, _ = wb.evaluate_ab_run(
            mode="off",
            cases_meta=[{"case_id": "c_i4", "bench_tokens": 256}, {"case_id": "c_fp4", "bench_tokens": 256}],
            invocations=i1 + i2,
            rows=r1 + r2,
            bootstrap_iters=100,
        )
        self.assertTrue(summary["eligible"])
        self.assertIsNone(summary["official_speedup"])
        self.assertAlmostEqual(summary["pooled_by_quant"]["int4"]["decode"]["point"], 0.25, places=6)
        self.assertAlmostEqual(summary["pooled_by_quant"]["nvfp4"]["decode"]["point"], 100.0 / 90.0 - 1.0, places=6)

    def test_wave7_auto_flag_counter_and_fingerprint_checks(self):
        # A1: toggled qkvg_fused_reduce with zero counter must be rejected even with no explicit CLI guard.
        invs, rows = _make_pair(quant="nvfp4", b_counter=0)
        for j, val in ((0, "off"), (3, "on")):
            rows[j]["flags"].update(qkvg_fused_reduce=val, verify_v2="on")
            rows[j + 2].update({"light_qkvg_fused_reduce_calls": 0})
        summary, verdicts = wb.evaluate_ab_run(
            mode="off", cases_meta=[{"case_id": "c1", "bench_tokens": 256}],
            invocations=invs, rows=rows, bootstrap_iters=100,
        )
        self.assertFalse(summary["eligible"])
        self.assertTrue(any("auto_required_counter_zero" in r for r in verdicts[0]["reasons"]))

        # A4: differing model_fingerprint shards must be rejected.
        invs2, rows2 = _make_pair(quant="int4", b_counter=52)
        rows2[0]["model_fingerprint"] = {"config_sha256": "c" * 64, "shards": [{"name": "a.safetensors", "bytes": 100, "head_sha256": "1" * 64}]}
        rows2[3]["model_fingerprint"] = {"config_sha256": "c" * 64, "shards": [{"name": "a.safetensors", "bytes": 100, "head_sha256": "2" * 64}]}
        s2, v2 = wb.evaluate_ab_run(
            mode="off", cases_meta=[{"case_id": "c1", "bench_tokens": 256}],
            invocations=invs2, rows=rows2, bootstrap_iters=100,
        )
        self.assertFalse(s2["eligible"])
        self.assertTrue(any("model_fingerprint" in r for r in v2[0]["reasons"]))

    def test_wave8_p3_nvfp4_v2_v3_and_fast_argmax_counter_checks(self):
        cases = [{"case_id": "c1", "bench_tokens": 256}]
        z_nv = {"light_nvfp4_fast_alu_decode_calls": 0, "light_nvfp4_alu_v2_decode_calls": 0,
                "light_nvfp4_alu_v3_decode_calls": 0}
        v1_nv = {"light_nvfp4_fast_alu_decode_calls": 52, "light_nvfp4_alu_v2_decode_calls": 0,
                 "light_nvfp4_alu_v3_decode_calls": 0}
        specs = [
            ("v2_zero_with_common_nonzero", "nvfp4", "off", "v2", z_nv,
             {"light_nvfp4_fast_alu_decode_calls": 52, "light_nvfp4_alu_v2_decode_calls": 0}),
            ("v3_zero_with_common_nonzero", "nvfp4", "off", "v3", z_nv,
             {"light_nvfp4_fast_alu_decode_calls": 52, "light_nvfp4_alu_v2_decode_calls": 0, "light_nvfp4_alu_v3_decode_calls": 0}),
            ("v3_from_v1_zero", "nvfp4", "v1", "v3", v1_nv,
             {"light_nvfp4_fast_alu_decode_calls": 52, "light_nvfp4_alu_v2_decode_calls": 0, "light_nvfp4_alu_v3_decode_calls": 0}),
            ("fast_argmax_zero", "int4", "off", "on", {},
             {"light_fast_argmax_decode_calls": 0}),
        ]
        for name, quant, va, vb, da_extra, db_extra in specs:
            with self.subTest(name=name):
                invs, rows = _make_pair(quant=quant, b_counter=52)
                key = "fast_argmax" if name == "fast_argmax_zero" else "nvfp4_fast_alu"
                rows[0]["flags"][key] = va
                rows[3]["flags"][key] = vb
                rows[2].update(da_extra)
                rows[5].update(db_extra)
                summary, verdicts = wb.evaluate_ab_run(
                    mode="off", cases_meta=cases, invocations=invs, rows=rows, bootstrap_iters=100,
                )
                self.assertFalse(summary["eligible"], f"{name} unexpectedly eligible")
                self.assertTrue(any("auto_required_counter_zero" in r for r in verdicts[0]["reasons"]),
                                f"{name} reasons={verdicts[0]['reasons']}")

    def test_wave8_e42g_nvfp4_alu_symmetric_validation(self):
        off, on = ({"nvfp4_fast_alu": v} for v in ("off", "v2"))
        a = dict(light_nvfp4_fast_alu_decode_calls=0, light_nvfp4_alu_v2_decode_calls=0)
        b = dict(light_nvfp4_fast_alu_decode_calls=10, light_nvfp4_alu_v2_decode_calls=0)
        for result in (wb._auto_flag_counter_checks(off, on, a, b),
                       wb._auto_flag_counter_checks(on, off, b, a)):
            self.assertTrue(any("light_nvfp4_alu_v2_decode_calls" in x for x in result), result)
        b["light_nvfp4_alu_v2_decode_calls"] = 10
        self.assertEqual(wb._auto_flag_counter_checks(off, on, a, b), [])
        self.assertEqual(wb._auto_flag_counter_checks(on, off, b, a), [])
        # Reject v2 > common, missing counter, negative, NaN, bool, prefill-only
        self.assertTrue(wb._auto_flag_counter_checks(off, on, a,
                        dict(light_nvfp4_fast_alu_decode_calls=5, light_nvfp4_alu_v2_decode_calls=6)))
        self.assertTrue(wb._auto_flag_counter_checks(off, on, {}, b))
        self.assertTrue(wb._auto_flag_counter_checks(off, on, a,
                        dict(light_nvfp4_fast_alu_decode_calls=5, light_nvfp4_alu_v2_decode_calls=-1)))
        self.assertTrue(wb._auto_flag_counter_checks(off, on, a,
                        dict(light_nvfp4_fast_alu_decode_calls=5, light_nvfp4_alu_v2_decode_calls=float("nan"))))
        self.assertTrue(wb._auto_flag_counter_checks(off, on, a,
                        dict(light_nvfp4_fast_alu_decode_calls=True, light_nvfp4_alu_v2_decode_calls=1)))
        self.assertTrue(wb._auto_flag_counter_checks(off, on, a,
                        dict(light_nvfp4_fast_alu_calls=10, light_nvfp4_fast_alu_decode_calls=0,
                             light_nvfp4_alu_v2_calls=10, light_nvfp4_alu_v2_decode_calls=0)))


if __name__ == "__main__":
    unittest.main()
