"""CPU-only synthetic checks for the Wave 17 per-request analyzer."""
import json
from pathlib import Path
import tempfile
import unittest

from tools import mg_wave17 as wave


def sample(variant="C", pair=0, **changes):
    row = dict(case_id="private workload", variant=variant, pair_id=pair, flags={"build": "private identifier"},
               model_id="private model", quant_format="int4", policy="fixed", requested_k=7, configured_k=7,
               widths={"7": 2}, verify_rows={"8": 2}, steps=2, drafted=14, accepted=6, committed=8,
               cache="cold", cached_tokens=0, prompt_tokens=1000, completion_tokens=9, max_tokens=9,
               finish_reason="length", ok=True, prompt_sha256="a"*64, output_sha256="b"*64,
               content_sha256="c"*64, total_ms=240, decode_ms=160, ttft_ms=100)
    row.update(changes)
    return row


def plain(**changes):
    return sample("plain", policy="plain", requested_k=None, configured_k=0, widths={}, verify_rows={},
                  steps=0, drafted=0, accepted=0, committed=0, **changes)


def cell(rows, baseline=None, **options):
    report = wave.analyze(rows, baseline, **options)
    return report["cases"][wave.case_tag("private workload")]


class TestWave17(unittest.TestCase):
    def test_elapsed_after_first_is_distinct_from_visible_ttft(self):
        stats = cell([sample(prefill_ms=50)])["variants"]["C"]
        self.assertEqual(stats["median"]["decode_tps"], 50)
        self.assertEqual(stats["median"]["prefill_tps"], 20000)
        self.assertEqual(stats["median"]["ttft_ms"], 100)
        self.assertFalse(stats["p95_ready"])

    def test_weighted_acceptance_and_scalar_tail(self):
        # Accepted proposals can exceed the emitted prefix at a length cap.
        rows = [sample(), sample(pair=1, widths={"7": 1}, verify_rows={"8": 1}, steps=1, drafted=7,
                                 accepted=7, committed=7)]
        s = cell(rows)["variants"]["C"]
        self.assertAlmostEqual(s["acceptance_rate"], 13/21)
        self.assertEqual(s["committed_per_round"], 5)
        self.assertEqual(s["scalar_output_tokens"], 1)
        self.assertEqual(s["verify_rows"], {"8": 3})

    def test_zero_denominators_are_unavailable(self):
        row = plain(completion_tokens=1, max_tokens=1, decode_ms=0, ttft_ms=None, prefill_ms=0)
        s = cell([row])["variants"]["plain"]
        self.assertIsNone(s["acceptance_rate"])
        self.assertIsNone(s["committed_per_round"])
        self.assertIsNone(s["p95_ttft_ms"])
        self.assertIsNone(s["median"]["decode_tps"])
        self.assertIsNone(s["median"]["prefill_tps"])
        short = cell([sample(decode_ms=0), sample("D")], "C")
        self.assertIn("missing_decode_rate", short["comparisons"]["D"]["reasons"])

    def test_unobserved_B_cap_and_A_elastic(self):
        b = sample("B", requested_k=15, policy="unverified", widths=None, verify_rows=None, committed=None)
        a = sample("A", policy="elastic", configured_k=None, requested_k=None, widths=None,
                   verify_rows=None, steps=None, drafted=None, accepted=None, committed=None)
        report = cell([sample(), a, b], "C", allow_width_change=True)
        self.assertEqual(report["variants"]["B"]["configured_k"], 7)
        self.assertEqual(report["variants"]["B"]["requested_k"], 15)
        for key in ("A", "B"):
            stats = report["variants"][key]
            self.assertIsNone(stats["max_actual_k"])
            self.assertFalse(stats["width_verified"])
            self.assertIsNone(stats["committed_per_round"])
            self.assertIn("unverified_width", report["comparisons"][key]["reasons"])
            self.assertIsNone(report["comparisons"][key]["decode_gain_pct"])

    def test_real_width_and_shortened_tail(self):
        shortened = sample(requested_k=15, configured_k=15, widths={"15": 1, "1": 1},
                           verify_rows={"16": 1, "2": 1}, planned_widths={"15": 2}, drafted=16)
        with self.assertRaisesRegex(ValueError, "fixed width"):
            wave.analyze([shortened])
        report = cell([dict(shortened, shorten_reasons={"tail": 1})])
        self.assertEqual(report["variants"]["C"]["max_actual_k"], 15)
        self.assertTrue(report["variants"]["C"]["width_verified"])
        for policy in ("adaptive", "elastic"):
            stats = cell([dict(shortened, policy=policy)])["variants"]["C"]
            self.assertTrue(stats["width_verified"])
            self.assertEqual(stats["planned_widths"], {"15": 2})
        only_short = sample(requested_k=15, configured_k=15, shorten_reasons={"context": 2})
        self.assertFalse(cell([only_short])["variants"]["C"]["width_verified"])

    def test_reject_missing_malformed_and_mixed_data(self):
        for key in wave.REQUIRED:
            row = sample()
            del row[key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "missing"):
                wave.analyze([row])
        invalid = [dict(accepted=True), dict(committed=9), dict(committed=1), dict(accepted=15),
                   dict(widths=None), dict(widths={"7": 1}), dict(widths={"07": 2}), dict(drafted=13),
                   dict(widths={"8": 2}), dict(verify_rows={"7": 2}), dict(verify_rows={"9": 1, "7": 1}),
                   dict(planned_widths={"3": 2}), dict(configured_k=None), dict(configured_k=16), dict(flags={}),
                   dict(ttft_ms=-1), dict(decode_ms=241), dict(total_ms=float("nan")), dict(prefill_ms=float("inf")),
                   dict(prompt_sha256="wrong"), dict(cached_tokens=1), dict(completion_tokens=8), dict(pair_id=-1)]
        for update in invalid:
            with self.subTest(update=update), self.assertRaises(ValueError):
                wave.analyze([sample(**update)])
        for change in (dict(flags={"other": 1}), dict(cache="warm"), dict(model_id="different"),
                       dict(quant_format="nvfp4"), dict(prompt_sha256="e"*64), dict(requested_k=15),
                       dict(policy="adaptive"), dict(requested_k=15, configured_k=15, shorten_reasons={"tail": 2})):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "mixed"):
                wave.analyze([sample(), sample(pair=1, **change)])
        with self.assertRaises(ValueError):
            wave.analyze([dict(plain(), drafted=1)])
        with self.assertRaises(ValueError):
            wave.analyze([])

    def test_explicit_width_comparisons(self):
        c15 = sample("C15", requested_k=15, configured_k=15, widths={"15": 2}, verify_rows={"16": 2},
                     drafted=30, decode_ms=128)
        report = cell([sample(), c15], "C")
        self.assertIn("different_width_or_policy", report["comparisons"]["C15"]["reasons"])
        report = cell([sample(), c15], "C", allow_width_change=True)
        self.assertAlmostEqual(report["comparisons"]["C15"]["decode_gain_pct"], 25)
        report = cell([plain(), c15], "plain")
        self.assertAlmostEqual(report["comparisons"]["C15"]["decode_gain_pct"], 25)

    def test_hash_mismatch_and_text_only_are_not_id_parity(self):
        text = sample("B", prompt_sha256=None, output_sha256=None)
        different = sample("D", output_sha256="f"*64)
        comparisons = cell([sample(), text, different], "C")["comparisons"]
        self.assertIsNone(comparisons["B"]["id_parity"])
        self.assertTrue(comparisons["B"]["content_parity"])
        self.assertIsNone(comparisons["B"]["output_parity"])
        self.assertEqual(comparisons["B"]["mismatches"]["content_sha256"], 0)
        self.assertEqual(comparisons["B"]["missing"]["content_sha256"], 0)
        self.assertFalse(comparisons["D"]["id_parity"])
        self.assertEqual(comparisons["D"]["mismatches"]["output_sha256"], 1)
        for report in comparisons.values():
            self.assertIsNone(report["decode_gain_pct"])
            self.assertIsNone(report["bootstrap95_pct"])

    def test_hold_back_ratios_for_failures_or_unpaired_requests(self):
        for update in (dict(ok=False), dict(finish_reason="stop"), dict(prompt_sha256="f"*64),
                       dict(cache="warm"), dict(model_id="another"), dict(seed=2)):
            with self.subTest(update=update):
                s = cell([sample(), sample("D", **update)], "C")
                self.assertTrue(s["comparisons"]["D"]["reasons"])
                self.assertIsNone(s["comparisons"]["D"]["decode_gain_pct"])
        for rows in ([sample(), sample("D", pair=1)], [sample(), sample()], [sample(concurrency=2)]):
            with self.assertRaises(ValueError):
                cell(rows, "C")

    def test_paired_bootstrap_and_p95_threshold(self):
        rows = []
        for i in range(30):
            rows.extend([sample("D", i, decode_ms=128, ttft_ms=i+1), sample("C", i, ttft_ms=i+1)])
        rows.extend([sample("C", i, phase="warmup", ttft_ms=200) for i in (0, 1)])
        s = cell(rows, "C", draws=200)
        self.assertEqual(s["variants"]["C"]["warmup_requests"], 2)
        self.assertEqual(s["variants"]["C"]["p95_ttft_ms"], 29)
        result = s["comparisons"]["D"]
        self.assertTrue(result["p95_ready"])
        self.assertAlmostEqual(result["decode_gain_pct"], 25)
        self.assertEqual(result["bootstrap95_pct"], [25, 25])
        self.assertEqual(result["p95_ttft_change_pct"], 0)
        self.assertEqual(wave.bootstrap([1, 2, 3, 4], 700, 3), wave.bootstrap([1, 2, 3, 4], 700, 3))
        self.assertIsNone(wave.bootstrap([1]))

    def test_concurrent_pairs_and_wall_time(self):
        rows = [sample(name, i, concurrency=2, lane=lane, batch_ms=300, decode_ms=decode)
                for i in range(3) for lane in (0, 1)
                for name, decode in (("C", 160), ("D", 80 if lane else 160))]
        s = cell(rows, "C", draws=100)
        self.assertEqual(s["variants"]["C"]["batch_output_tps"], 60)
        self.assertEqual(s["comparisons"]["D"]["pairs"], 3)
        self.assertEqual(s["comparisons"]["D"]["bootstrap95_pct"], [50, 50])
        rows[0]["batch_ms"] = 400
        with self.assertRaisesRegex(ValueError, "mixed batch"):
            wave.analyze(rows)

    def test_verify_cap_uses_verified_candidates_for_acceptance(self):
        row = sample(policy="adaptive", draft_widths={"7": 2}, widths={"2": 1, "5": 1},
                     verify_rows={"3": 1, "6": 1}, drafted=7)
        stats = cell([row])["variants"]["C"]
        self.assertEqual(stats["acceptance_rate"], 6/7)
        self.assertEqual(stats["draft_widths"], {"7": 2})
        with self.assertRaisesRegex(ValueError, "verified more than proposed"):
            wave.analyze([dict(row, draft_widths={"4": 2})])

    def test_unstable_greedy_and_partial_instrumentation(self):
        rows = [sample(name, i, output_sha256=str(i)*64) for name in ("C", "D") for i in (0, 1)]
        stats = cell(rows, "C")["comparisons"]["D"]
        self.assertTrue(stats["id_parity"])
        self.assertIn("unstable_greedy", stats["reasons"])
        with self.assertRaisesRegex(ValueError, "availability"):
            cell([sample(policy="elastic"), sample(pair=1, policy="elastic", verify_rows=None)])

    def test_order_pooled_serial_rate_and_one_token_ttft(self):
        rows = [sample(name, i, order=(v+i) % 2, decode_ms=80+80*i, thermal="recorded")
                for v, name in enumerate(("C", "D")) for i in range(2)]
        result = cell(rows, "C", draws=100)
        self.assertAlmostEqual(result["variants"]["C"]["serial_decode_tps"], 16000/240)
        self.assertEqual(result["variants"]["C"]["thermal_observations"], 2)
        for key in ("baseline_first_pairs", "candidate_first_pairs"):
            self.assertEqual(result["comparisons"]["D"][key], 1)
        one = plain(completion_tokens=1, max_tokens=1, decode_ms=0)
        pair = cell([one, dict(one, variant="D", ttft_ms=110)], "plain")["comparisons"]["D"]
        self.assertAlmostEqual(pair["p95_ttft_change_pct"], 10)
        self.assertIsNone(pair["decode_gain_pct"])

    def test_cli_omits_sensitive_inputs_and_refuses_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "raw.jsonl"
            output = Path(folder) / "summary.json"
            source.write_text(json.dumps(sample(notes="private prompt")) + "\n")
            self.assertEqual(wave.main([str(source), "--out", str(output)]), 0)
            text = output.read_text()
            self.assertNotIn("private", text)
            self.assertNotIn("a"*64, text)
            self.assertIn(wave.case_tag("private workload"), json.loads(text)["cases"])
            for invalid in ('{"variant": "A", "variant": "B"}', '{"v": NaN}', '{}\n\n'):
                source.write_text(invalid)
                with self.assertRaises(ValueError):
                    list(wave.records([source]))
