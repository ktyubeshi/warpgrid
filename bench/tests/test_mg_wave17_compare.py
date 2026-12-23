"""CPU-only generated manifests for independent timing and probe evidence."""
import json
from pathlib import Path
import tempfile
import unittest

from tools import mg_wave17 as wave
from tools import mg_wave17_compare as compare
from tools import mg_wave17_server as server


def data(folder, probe, pairs, concurrency, *, ttft=104, gain=1.05):
    folder.mkdir()
    flags = {}
    for name, number in zip(("C", "D"), (1, 3)):
        flags[name] = dict(binary=str(number+int(probe))*64, context=4096, chunk=2048, assistant="f"*64,
                           temperature=0, reasoning_effort="low", host_os="Darwin",
                           env={"WARPGRID_MG_SPEC_POLICY": "fixed"})
    schedule = list(server.plan(list(flags), ["copy"], pairs, 0 if probe else 2))
    manifest = dict(variants=flags, schedule=schedule, tokens=9, concurrency=concurrency, model_id="d"*64,
                    quant_format="int4", cache="cold", runner_sha256="e"*64, process_mode="fresh",
                    input_sha256={"copy": "9"*64})
    rows = []
    for i, run in enumerate(schedule):
        variant = run["variant"]
        for lane in range(concurrency):
            rows.append(dict(run, run_id=i, lane=lane, req=lane+1, concurrency=concurrency,
                             flags=dict(flags[variant], id_probe=probe), model_id="d"*64, quant_format="int4",
                             requested_k=7, configured_k=7, policy="fixed", steps=2, drafted=14, accepted=6,
                             committed=8, widths={"7": 2}, verify_rows={"8": 2}, temperature=0, ok=True,
                             cache="cold", cached_tokens=0, prompt_tokens=100, max_tokens=9, completion_tokens=9,
                             finish_reason="length", content_sha256="c"*64, visible=True,
                             prompt_sha256="a"*64 if probe else None, output_sha256="b"*64 if probe else None,
                             total_ms=300, ttft_ms=100 if variant == "C" else ttft,
                             decode_ms=160 if variant == "C" or probe else 160/gain))
    return manifest, rows


class Linked(unittest.TestCase):
    def setup_runs(self, pairs=10, concurrency=4, **options):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.timing, self.probe = (Path(tmp.name) / kind for kind in ("normal", "probe"))
        self.nm, self.nr = data(self.timing, False, pairs, concurrency, **options)
        self.pm, self.pr = data(self.probe, True, 1, concurrency)
        links = {k: dict(normal_sha256=v["binary"], probe_sha256=self.pm["variants"][k]["binary"],
                         revision="9"*40, objects_sha256="8"*64, source_sha256="7"*64, common_build="test",
                         probe_define="WARPGRID_MG_SERVER_PARITY") for k, v in self.nm["variants"].items()}
        self.links = dict(schema="mg-wave17-links-v1", variants=links)

    def analyze(self):
        for folder, man, rows in ((self.timing, self.nm, self.nr), (self.probe, self.pm, self.pr)):
            (folder / "manifest.json").write_text(json.dumps(man))
            (folder / "trials.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        result = compare.analyze(self.timing, self.probe, self.links, "C", draws=1000)
        return result["cases"][wave.case_tag("copy")]["comparisons"]["D"]

    def test_process_units_and_no_borrowed_ids(self):
        self.setup_runs()
        result = self.analyze()
        self.assertIsNone(result["normal_id_parity"])
        self.assertEqual(result["normal_missing"]["prompt_sha256"], 40)
        self.assertTrue(result["probe_id_parity"])
        self.assertEqual((result["timing_process_pairs"], result["probe_pairs"]), (10, 1))
        self.assertTrue(result["passes_case_gate"])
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

    def test_thresholds(self):
        self.setup_runs(ttft=105.01)
        self.assertFalse(self.analyze()["p95_gate"])
        self.setup_runs(ttft=105, gain=1.025)
        self.assertFalse(self.analyze()["decode_gate"])
        self.setup_runs()
        for r in self.nr:
            if r["variant"] == "D" and r["pair_id"] < 4:
                r["decode_ms"] = 200
        result = self.analyze()
        self.assertGreater(result["decode_gain_pct"], 3)
        self.assertLess(result["bootstrap95_pct"][0], 0)
        self.assertFalse(result["passes_case_gate"])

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
