"""CPU-only generated manifests for independent timing and probe evidence."""
import json
from pathlib import Path
import tempfile
import unittest

from tools import mg_wave17 as wave
from tools import mg_wave17_compare as compare
from tools import mg_wave17_server as server


def data(folder, probe, pairs, concurrency, *, ttft=104, gain=1.05, cases=("copy",)):
    folder.mkdir()
    flags = {}
    for name, number in zip(("C", "D"), (1, 3)):
        flags[name] = dict(binary=str(number+int(probe))*64, context=4096, chunk=2048, assistant="f"*64,
                           temperature=0, reasoning_effort="low", host_os="Darwin",
                           env={"WARPGRID_MG_SPEC_POLICY": "fixed"})
    schedule = list(server.plan(list(flags), cases, pairs, 0 if probe else 2))
    manifest = dict(variants=flags, schedule=schedule, tokens=9, concurrency=concurrency, model_id="d"*64,
                    quant_format="int4", cache="cold", runner_sha256="e"*64, process_mode="fresh",
                    input_sha256={case: wave.case_tag(case)*4 for case in cases})
    rows = []
    for i, run in enumerate(schedule):
        variant = run["variant"]
        decode = 160 if variant == "C" or probe else 160/gain
        for lane in range(concurrency):
            rows.append(dict(run, run_id=i, lane=lane, req=lane+1, concurrency=concurrency,
                             flags=dict(flags[variant], id_probe=probe), model_id="d"*64, quant_format="int4",
                             requested_k=7, configured_k=7, policy="fixed", steps=1, drafted=7, accepted=7,
                             committed=8, widths={"7": 1}, verify_rows={"8": 1}, temperature=0, ok=True,
                             planned_widths={"7": 1}, draft_widths={"7": 1}, shorten_reasons={}, first_verify_rows=8,
                             cache="cold", cached_tokens=0, prompt_tokens=100, max_tokens=9, completion_tokens=9,
                             finish_reason="length", content_sha256="c"*64, visible=True,
                             prompt_sha256="a"*64 if probe else None, output_sha256="b"*64 if probe else None,
                             total_ms=300, ttft_ms=100 if variant == "C" else ttft,
                             decode_ms=decode, server_total_ms=40+decode, server_ttft_ms=40,
                             batch_ms=300+concurrency-1, start_offset_ms=lane))
    return manifest, rows


class Linked(unittest.TestCase):
    def setup_runs(self, pairs=10, concurrency=4, *, cases=("copy",), **options):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.timing, self.probe = (Path(tmp.name) / kind for kind in ("normal", "probe"))
        self.nm, self.nr = data(self.timing, False, pairs, concurrency, cases=cases, **options)
        self.pm, self.pr = data(self.probe, True, 1, concurrency, cases=cases)
        links = {k: dict(normal_sha256=v["binary"], probe_sha256=self.pm["variants"][k]["binary"],
                         revision="9"*40, objects_sha256="8"*64, source_sha256="7"*64, common_build="test",
                         probe_define="WARPGRID_MG_SERVER_PARITY") for k, v in self.nm["variants"].items()}
        self.links = dict(schema="mg-wave17-links-v1", variants=links)

    def analyze(self):
        for folder, man, rows in ((self.timing, self.nm, self.nr), (self.probe, self.pm, self.pr)):
            (folder / "manifest.json").write_text(json.dumps(man))
            (folder / "trials.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        self.cases = compare.analyze(self.timing, self.probe, self.links, "C", draws=1000)["cases"]
        return self.cases[wave.case_tag("copy")]["comparisons"]["D"]

    def test_process_units_and_no_borrowed_ids(self):
        self.setup_runs()
        result = self.analyze()
        self.assertIsNone(result["normal_id_parity"])
        self.assertEqual(result["normal_missing"]["prompt_sha256"], 40)
        self.assertTrue(result["probe_id_parity"])
        self.assertEqual((result["timing_process_pairs"], result["probe_pairs"]), (10, 1))
        self.assertTrue(result["p95_gate"])  # 40 pooled observations but only ten per lane
        self.assertIsNone(result["lane_p95_gate"])
        self.assertIn("fewer_than_thirty_ttft_pairs_per_lane", result["reasons"])
        self.assertFalse(result["passes_case_gate"])
        self.assertAlmostEqual(result["decode_gain_pct"], 5)
        self.assertAlmostEqual(result["bootstrap95_pct"][0], 5)
        ordinary = wave.analyze(self.nr, "C", draws=1000)["cases"][wave.case_tag("copy")]
        self.assertIsNone(ordinary["comparisons"]["D"]["decode_gain_pct"])

    def test_no_p95_with_ten_solo_requests(self):
        self.setup_runs(concurrency=1)
        r = self.analyze()
        self.assertIsNone(r["p95_gate"])
        self.assertTrue(r["decode_gate"])
        self.assertFalse(r["passes_case_gate"])
        self.setup_runs(pairs=8)
        r = self.analyze()
        self.assertIsNone(r["decode_gate"])
        self.assertTrue(r["p95_gate"])

    def test_lane_boundary_excludes_warmups_and_probes(self):
        for pairs in (29, 30):
            self.setup_runs(pairs=pairs, concurrency=2, ttft=105)
            for r in self.nr + self.pr:
                if r["variant"] == "D" and (r["phase"] == "warmup" or r["flags"]["id_probe"]):
                    r["ttft_ms"] = 225
            result = self.analyze()
            self.assertTrue(result["p95_gate"])
            self.assertEqual(result["passes_case_gate"], pairs == 30)
            self.assertIs(result["lane_p95_gate"], True if pairs == 30 else None)
            for lane in result["lane_p95"]:
                self.assertEqual(lane["process_pairs"], pairs)
                self.assertEqual(lane["candidate_ms"], 105 if pairs == 30 else None)
        self.setup_runs(pairs=30, concurrency=1, ttft=105)
        solo = self.analyze()
        self.assertNotIn("lane_p95", solo)
        self.assertTrue(solo["passes_case_gate"])

    def test_lane_regression_hidden_by_pool_is_local_to_case(self):
        for concurrency in (2, 4):
            self.setup_runs(pairs=30, concurrency=concurrency, cases=("copy", "ja"))
            # Two slow responses hit rank 29/30 in lane 1 but leave the pooled p95 unchanged.
            for r in self.nr:
                if (r["variant"] == "D" and r["case_id"] == "copy" and r["phase"] == "measure"
                        and r["lane"] == 1 and r["pair_id"] < 2):
                    r["ttft_ms"] = 107
            result = self.analyze()
            self.assertTrue(result["decode_gate"] and result["p95_gate"])
            self.assertAlmostEqual(result["p95_ttft_change_pct"], 4)
            self.assertFalse(result["lane_p95_gate"])
            self.assertFalse(result["passes_case_gate"])
            lanes = result["lane_p95"]
            self.assertEqual([r["lane"] for r in lanes if not r["gate"]], [1])
            self.assertEqual((lanes[1]["baseline_ms"], lanes[1]["candidate_ms"]), (100, 107))
            self.assertAlmostEqual(lanes[1]["change_pct"], 7)
            self.assertTrue(self.cases[wave.case_tag("ja")]["comparisons"]["D"]["passes_case_gate"])
            links = self.timing.parent / "links.json"
            links.write_text(json.dumps(self.links))
            self.assertEqual(compare.main(["--links", str(links), "--baseline", "C", "--draws", "100",
                                           "--normal", str(self.timing), "--probe", str(self.probe),
                                           "--out", str(links.with_name("out.json")), "--require-gates"]), 1)

    def test_lane_success_does_not_override_pooled_failure(self):
        self.setup_runs(pairs=30, concurrency=2, ttft=100)
        for r in self.nr:
            if r["lane"] == 1 and r["pair_id"] < (3 if r["variant"] == "C" else 4):
                r["ttft_ms"] = 180
        result = self.analyze()
        self.assertTrue(result["lane_p95_gate"])
        self.assertFalse(result["p95_gate"])
        self.assertFalse(result["passes_case_gate"])

    def test_lane_evidence_must_be_complete_and_paired(self):
        for change in ("missing", "duplicate", "order", "pair", "time", "probe"):
            self.setup_runs(pairs=30, concurrency=2)
            if change == "missing":
                self.nr[-2].pop("lane")
            elif change == "duplicate":
                self.nr[-1]["lane"] = 0
            elif change == "order":
                self.nr[-2:] = self.nr[-2:][::-1]
            elif change == "pair":
                for r in self.nr[-2:]:
                    r["pair_id"] += 1
            elif change == "time":
                self.nr[-1]["ttft_ms"] = None
            else:
                self.pr.pop()
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.analyze()

    def test_thresholds(self):
        self.setup_runs(ttft=105.01)
        self.assertFalse(self.analyze()["p95_gate"])
        self.setup_runs(ttft=105, gain=1.025)
        self.assertFalse(self.analyze()["decode_gate"])
        self.setup_runs()
        for r in self.nr:
            if r["variant"] == "D" and r["pair_id"] < 4:
                r.update(decode_ms=200, server_total_ms=240)
        result = self.analyze()
        self.assertGreater(result["decode_gain_pct"], 3)
        self.assertLess(result["bootstrap95_pct"][0], 0)
        self.assertFalse(result["passes_case_gate"])

    def test_invalid_server_evidence_including_warmups(self):
        for change in (dict(steps=0, accepted=0, committed=0, drafted=0, widths={}, verify_rows={},
                            planned_widths={}, draft_widths={}, first_verify_rows=None),
                       dict(accepted=4, committed=1), dict(first_verify_rows=7), dict(planned_widths=None),
                       dict(batch_ms=None), dict(server_total_ms=300), dict(server_ttft_ms=None),
                       dict(server_total_ms=450, server_ttft_ms=290), dict(start_offset_ms=None),
                       dict(finish_reason="error")):
            self.setup_runs()
            self.nr[0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.analyze()
        self.setup_runs()
        for r in self.nr:
            r.update(start_offset_ms=400*r["lane"], batch_ms=1500)
        with self.assertRaisesRegex(ValueError, "serialized"):
            self.analyze()

    def test_touching_intervals_have_no_overlap(self):
        with self.assertRaisesRegex(ValueError, "serialized"):
            compare.check_batch([dict(start_offset_ms=start, total_ms=1, batch_ms=2)
                                 for start in (0, 1)])

    def test_order_and_phase_must_match_driver(self):
        for which in ("late_warmups", "clustered"):
            self.setup_runs()
            def key(run):
                warm = run["phase"] == "warmup"
                if which == "late_warmups":
                    return warm, run["pair_id"], run["order"]
                order = run["order"] if warm else ((run["pair_id"] < 5) == (run["variant"] == "D"))
                return not warm, run["pair_id"], order
            self.nm["schedule"].sort(key=key)
            self.nr.sort(key=key)
            for i, run in enumerate(self.nm["schedule"]):
                run["order"] = i % 2
            for i, r in enumerate(self.nr):
                r.update(order=(i//4) % 2, run_id=i//4)
            with self.subTest(case=which), self.assertRaisesRegex(ValueError, "process schedule"):
                self.analyze()

    def test_snapshot_block_and_unknown_counters(self):
        self.setup_runs(pairs=30)
        for m, rows in ((self.nm, self.nr), (self.pm, self.pr)):
            m["cache"] = "warm"
            for r in rows:
                r.update(cache="warm", cached_tokens=64, req=r["lane"]+5, warm_parity=True)
        self.assertTrue(self.analyze()["passes_case_gate"])
        for r in self.nr + self.pr:
            r["cached_tokens"] = 1
        with self.assertRaisesRegex(ValueError, "warm request"):
            self.analyze()
        self.setup_runs()
        for m, rows in ((self.nm, self.nr), (self.pm, self.pr)):
            for cfg in m["variants"].values():
                cfg["env"]["WARPGRID_MG_SPEC_POLICY"] = "elastic"
            for r in rows:
                r.update(policy="elastic", steps=None, drafted=None, accepted=None, committed=None)
        cell, = wave.analyze(self.pr, "C")["cases"].values()
        self.assertFalse(cell["variants"]["C"]["width_verified"])
        with self.assertRaisesRegex(ValueError, "missing width"):
            self.analyze()

    def test_reject_unlinked_or_mixed_inputs(self):
        for problem in ("digest", "binary", "body", "lane", "cache", "runner", "error", "policy", "repeated"):
            self.setup_runs()
            if problem == "digest":
                self.pr[0]["prompt_sha256"] = None
            elif problem == "binary":
                self.links["variants"]["C"]["normal_sha256"] = "e"*64
            elif problem == "body":
                self.pm["input_sha256"]["copy"] = "1"*64
            elif problem == "lane":
                self.nr.pop()
            elif problem == "cache":
                self.nr[0]["cached_tokens"] = 1
            elif problem == "runner":
                self.nm["runner_sha256"] = "d"*64
            elif problem == "error":
                (self.timing / "errors.jsonl").write_text("unmeasured pair")
            elif problem == "policy":
                self.pm["variants"]["C"]["env"]["WARPGRID_MG_SPEC_POLICY"] = "elastic"
            else:
                self.nr[0]["req"] = 33
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                self.analyze()

    def test_negative_matches_remain_visible(self):
        self.setup_runs()
        self.pr[0]["output_sha256"] = "1"*64
        bad = self.analyze()
        self.assertFalse(bad["probe_id_parity"])
        self.assertIsNone(bad["decode_gain_pct"])
        self.setup_runs()
        for r in self.nr:
            r["content_sha256"] = "0"*64
        bad = self.analyze()
        self.assertIn("normal_probe_signature_mismatch", bad["reasons"])
        self.assertFalse(bad["passes_case_gate"])

    def test_wrong_build_and_mixed_geometry(self):
        self.setup_runs()
        self.links["variants"]["D"]["objects_sha256"] = ""
        with self.assertRaisesRegex(ValueError, "build attestation"):
            self.analyze()
        self.setup_runs()
        for manifest in (self.nm, self.pm):
            manifest["variants"]["D"]["context"] = 8192
        for r in self.nr + self.pr:
            if r["variant"] == "D":
                r["flags"]["context"] = 8192
        bad = self.analyze()
        self.assertIn("different_execution_controls", bad["reasons"])
        self.assertIsNone(bad["decode_gain_pct"])

    def test_w8_must_be_observed_in_timed_requests(self):
        self.setup_runs(concurrency=1)
        for folder, manifest in ((self.timing, self.nm), (self.probe, self.pm)):
            manifest["variants"]["D"]["env"]["WARPGRID_MG_W8_ROUTE"] = "suffix"
            (folder / "rounds.jsonl").write_text(json.dumps(dict(run_id=0, req=1, source="history")))
        with self.assertRaisesRegex(ValueError, "not exercised"):
            self.analyze()
        for folder, manifest in ((self.timing, self.nm), (self.probe, self.pm)):
            history = [dict(run_id=i, req=1, source="history") for i, r in enumerate(manifest["schedule"])
                       if r["variant"] == "D" and r["phase"] == "measure"]
            (folder / "rounds.jsonl").write_text("\n".join(map(json.dumps, history)))
        self.assertAlmostEqual(self.analyze()["decode_gain_pct"], 5)
