"""CPU-only resident block checks. No model, server, or access to published runs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools import mg_wave17_resident as report


bench, srv = report.bench, report.srv


def fixture(blocks=2, samples=2, probe=False):
    configs = {}
    for name in ("c", "i"):
        env = {srv.PREFIX + k: v for k, v in dict(WIDTH_TRACE="1", OPT_PROFILE="m3_ultra",
                                                 PREFIX_SNAPS="auto", SPEC_POLICY="fixed").items()}
        configs[name] = dict(policy="fixed", requested_k=7, legacy=False, env=env,
                             binary_sha256=srv.digest(name + ("probe" if probe else "normal")))
    m = dict(host_os="test", model_id="a"*64, assistant_id="b"*64, quant_format="int4", context=4096,
             chunk=2048, cache="warm", temperature=0, reasoning_effort="low", tokens=8, concurrency=1,
             miss_strategy=None, case="edit_cpp", prompt_text_sha256=srv.digest(bench.prompt("edit_cpp")),
             configs=configs, blocks=blocks, samples_per_block=samples, warmup=1,
             schedule=list(bench.schedule(list(configs), blocks)), runner_sha256="d"*64, allow_cache_change=False)
    rows = []
    for run in m["schedule"]:
        for i in range(samples+2):
            rows.append(dict(**run, stage="prime" if not i else "warmup" if i == 1 else "resident",
                             req=i+1, thermal=None, policy="fixed", requested_k=7, configured_k=7, prompt_tokens=128,
                             cached_tokens=64 if i else 0, completion_tokens=8, finish_reason="length",
                             content_sha256="a"*64, prompt_sha256="b"*64 if probe else None,
                             output_sha256="c"*64 if probe else None, ok=True, cache_ok=True, visible=True,
                             response_matches_prime=True, id_matches_prime=True if probe else None,
                             ttft_ms=20 if run["variant"]=="c" else 16, server_ttft_ms=10,
                             server_total_ms=80, total_ms=100, decode_ms=70, batch_ms=100,
                             start_offset_ms=0, lane=0, runtime_profile=dict(kv_total_mib=2048, prefix_snapshots=16),
                             steps=1, drafted=7, accepted=6, committed=7, widths={"7":1}, verify_rows={"8":1},
                             planned_widths={"7":1}, draft_widths={"7":1}, first_verify_rows=8,
                             sources={"chained":1}, shorten_reasons={}))
    return m, rows


class TestResident(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def save(self, m, rows, name="normal"):
        folder = self.root/name
        folder.mkdir(exist_ok=True)
        (folder/"manifest.json").write_text(json.dumps(m))
        (folder/"resident.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        return folder

    def test_pairs_are_processes(self):
        m, rows = fixture(10, 3)
        self.assertEqual([s["variant"] for s in m["schedule"]], list("ciic"*5))
        for r in rows:
            if r["variant"] == "i" and r["block"] == 0:
                r["ttft_ms"] = 90
        out = report.analyze(self.save(m,rows), "c", draws=300)
        self.assertEqual((out["pairs"], out["p95_ready"], out["ten_pairs"]), (10, True, True))
        self.assertIsNone(out["timed_ids_match"])
        self.assertEqual(out["variants"]["i"]["decode_tps"], 100)
        self.assertEqual(out["variants"]["i"]["planned_widths"], {"7":30})
        self.assertEqual(out["variants"]["i"]["latency_ms"]["ttft_ms"]["p95"], 90)
        diff = out["comparisons"]["i"]
        self.assertEqual(diff["ttft_ms"]["ci95"], report.wave.bootstrap([350]+[100*(.8-1)]*9, 300, 17))
        self.assertAlmostEqual(diff["ttft_ms"]["median_change_pct"], -20)
        self.assertEqual(diff["server_ttft_ms"]["median_change_pct"], 0)
        self.assertEqual(diff["ttft_ms"]["p95_change_pct"], 350)

    def test_p95_needs_30_and_ci_needs_pairs(self):
        for n in (29, 30):
            m, rows = fixture(1, n, True)
            for r in rows:
                r.update(ttft_ms=r["req"] - 2 if r["stage"] == "resident" else 99,
                         server_ttft_ms=.5, server_total_ms=70.5)
            out = report.analyze(self.save(m,rows), "c")
            self.assertTrue(out["timed_ids_match"])
            self.assertEqual(out["variants"]["i"]["latency_ms"]["ttft_ms"]["p95"], 29 if n == 30 else None)
            self.assertIsNone(out["comparisons"]["i"]["ttft_ms"]["ci95"])

    def test_bad_samples_even_during_prime_and_warmup(self):
        for i, change in enumerate((
                dict(content_sha256="f"*64), dict(output_sha256="e"*64), dict(cached_tokens=0),
                dict(planned_widths={"6":1}), dict(configured_k=6), dict(sources={}), dict(ttft_ms=0),
                dict(cache_ok=False), dict(server_total_ms=999), dict(id_matches_prime=None),
                dict(order=9), dict(stage="prime"), dict(req=9), dict(visible=False), dict(shorten_reasons={"x":1}),
                dict(server_ttft_ms=1500, server_total_ms=1570),
                dict(first_verify_rows=7), dict(runtime_profile=dict(kv_total_mib=100, prefix_snapshots=0)))):
            m, rows = fixture(probe=True)
            rows[i % len(rows)].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.analyze(self.save(m, rows), "c")

    def test_wrong_order_duplicate_and_missing(self):
        m, rows = fixture()
        for records in (rows[:-1], rows+[rows[0]], rows[:4]+rows[8:12]+rows[4:8]+rows[12:]):
            with self.assertRaises(ValueError):
                report.analyze(self.save(m, records), "c")
        m["schedule"][0]["variant"] = "i"
        with self.assertRaises(ValueError):
            report.analyze(self.save(m, rows), "c")

    def test_different_policies_explicit_only(self):
        m, rows = fixture()
        m["configs"]["i"]["env"].update(WARPGRID_MG_PREFIX_SNAPS="off", WARPGRID_MG_INPLACE_REUSE="exact")
        for r in rows:
            if r["variant"] == "i":
                r.update(cached_tokens=0 if r["stage"] == "prime" else 128,
                         runtime_profile=dict(kv_total_mib=512, prefix_snapshots=0))
        with self.assertRaises(ValueError):
            report.analyze(self.save(m, rows), "c", allow_cache_change=True)
        m["allow_cache_change"] = True
        with self.assertRaises(ValueError):
            report.analyze(self.save(m, rows), "c")
        result = report.analyze(self.save(m, rows), "c", allow_cache_change=True)
        self.assertEqual(result["comparisons"]["i"]["kv_change_mib"], -1536)
        self.assertEqual(result["comparisons"]["i"]["cached_change_tokens"], 64)
        self.assertEqual(result["variants"]["i"]["recomputed"], 0)
        rows[7]["cached_tokens"] = 127
        with self.assertRaises(ValueError):
            report.analyze(self.save(m, rows), "c", allow_cache_change=True)

    def test_reject_partial_miss_and_short_snapshot(self):
        m, rows = fixture()
        for r in rows:
            r["prompt_tokens"] = 250
        with self.assertRaises(ValueError):
            report.analyze(self.save(m, rows), "c")
        m.update(cache="miss", miss_strategy="aligned")
        for cfg in m["configs"].values():
            cfg["env"].update(WARPGRID_MG_PREFIX_SNAPS="off", WARPGRID_MG_INPLACE_REUSE="aligned")
        for r in rows:
            r.update(cached_tokens=0, runtime_profile=dict(kv_total_mib=300, prefix_snapshots=0))
        result = report.analyze(self.save(m, rows), "c")
        self.assertEqual(result["variants"]["i"]["recomputed"], 250)
        rows[-1]["cached_tokens"] = 64
        with self.assertRaises(ValueError):
            report.analyze(self.save(m, rows), "c")

    def test_separate_probe_not_imputed(self):
        m, rows = fixture()
        normal = self.save(m, rows)
        pm, prows = fixture(1, 1, True)
        probe = self.save(pm, prows, "probe")
        out = report.analyze(normal, "c", probe=probe)
        self.assertIsNone(out["timed_ids_match"])
        self.assertTrue(out["separate_probe"]["ids_match"])
        self.assertFalse(out["separate_probe"]["linked"])
        links = self.root/"links.json"
        data = dict(schema="mg-wave17-links-v1", variants={})
        for name in m["configs"]:
            data["variants"][name] = dict(revision="0"*40, common_build="test", source_sha256="a"*64,
                                           objects_sha256="b"*64, probe_define="WARPGRID_MG_SERVER_PARITY",
                                           normal_sha256=m["configs"][name]["binary_sha256"],
                                           probe_sha256=pm["configs"][name]["binary_sha256"])
        data["variants"]["unused"] = dict(data["variants"]["c"])
        links.write_text(json.dumps(data))
        linked = report.analyze(normal, "c", probe=probe, links=links)
        self.assertTrue(linked["separate_probe"]["linked"])
        original = pm["configs"]["i"]["binary_sha256"]
        pm["configs"]["i"]["binary_sha256"] = m["configs"]["c"]["binary_sha256"]
        with self.assertRaisesRegex(ValueError, "both roles"):
            report.analyze(normal, "c", probe=self.save(pm, prows, "probe"))
        pm["configs"]["i"]["binary_sha256"] = original
        self.save(pm, prows, "probe")
        data["variants"]["i"]["normal_sha256"] = "c"*64
        links.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            report.analyze(normal, "c", probe=probe, links=links)
        data["variants"]["i"]["normal_sha256"] = m["configs"]["i"]["binary_sha256"]
        links.write_text(json.dumps(data))
        for cfg in (m, pm):
            del cfg["runner_sha256"], cfg["schedule"]
        with self.assertRaisesRegex(ValueError, "shared-build"):
            report.analyze(self.save(m, rows), "c", probe=self.save(pm, prows, "probe"), links=links)
        for r in prows:
            r["content_sha256"] = "f"*64
        with self.assertRaises(ValueError):
            report.analyze(normal, "c", probe=self.save(pm, prows, "probe"))

    def test_plain_legacy_manifest_and_same_width_default(self):
        m, rows = fixture(1, 1)
        for k in ("schedule", "allow_cache_change", "runner_sha256"):
            del m[k]
        for r in rows:
            del r["runtime_profile"]
        for name in ("i", "c"):
            cfg = m["configs"][name]
            cfg.update(policy="plain", requested_k=None)
            del cfg["env"][srv.PREFIX+"SPEC_POLICY"]
            for r in rows:
                if r["variant"] == name:
                    r.update(policy="plain", requested_k=None, configured_k=0, first_verify_rows=None,
                             **{k: {} for k in report.HISTS}, **{k: 0 for k in report.wave.COUNTERS})
            if name == "i":
                with self.assertRaises(ValueError):
                    report.analyze(self.save(m, rows), "c")
                report.analyze(self.save(m, rows), "c", allow_width_change=True)
        m.update(tokens=1, assistant_id=None)
        for r in rows:
            r.update(completion_tokens=1, decode_ms=0, server_total_ms=10)
        result = report.analyze(self.save(m, rows), "c")
        self.assertIsNone(result["variants"]["i"]["decode_tps"])
        self.assertNotIn("decode_tps", result["comparisons"]["i"])
        self.assertNotIn("kv_change_mib", result["comparisons"]["i"])


if __name__ == "__main__":
    unittest.main()
