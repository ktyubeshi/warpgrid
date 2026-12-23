from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import mg_parity_screen as screen


# A real child process with the Metal benchmark's wire format, no model or GPU.
FAKE = """
import hashlib, json, os, struct, sys
from pathlib import Path

def arg(key, default=None):
    return sys.argv[sys.argv.index(key) + 1] if key in sys.argv else default

def digest(ids):
    return hashlib.sha256(struct.pack(f'<{len(ids)}i', *ids)).hexdigest()

def write(**row):
    print(json.dumps(row), file=log)

name = arg('--bench-variant')
if name == 'crash':
    sys.exit(5)
env = {k: v for k, v in os.environ.items() if k.startswith('WARPGRID_')}
assert 'WARPGRID_PARENT' not in env
assert Path(arg('--prompt-file')).read_text()
assert '--bench' in sys.argv and arg('--max-slots') == '1'
k = int(arg('--draft-k', 0))
assert bool(k) == bool(arg('--dflash2'))
rid, case, pair = arg('--bench-run-id'), arg('--bench-case-id'), int(arg('--bench-pair-id'))
route = env["WARPGRID_MG_W8_ROUTE"]
suffix = (route == "narrow" and case == "copy") or (route == "edit" and case == "edit_cpp")
flags = dict(draft_k=k, dflash2_loaded=bool(k), env=env, quant_format='int4',
             opt_profile_req='m3_ultra', opt_profile='m3_ultra', trace_diag=False,
             max_slots=1, max_chunk=int(arg('--max-chunk')), max_seq_len=int(arg('--max-seq-len')),
             w8_route_req=route, w8_route_eff=route, w8_max_w=3 if route in ('narrow', 'edit') else 8,
             lookup_req='off', lookup_eff='off',
             attn_split_kv=env.get('WARPGRID_MG_ATTN_SPLIT_KV', 'auto'))
folder = Path(arg('--bench-dump-tokens-dir'))
folder.mkdir()
log = open(arg('--bench-jsonl'), 'w')
write(type='startup', flags=flags, run_id=rid, variant=name, fallback_reason='none',
      binary_sha256=hashlib.sha256(Path(sys.argv[0]).read_bytes()).hexdigest(),
      model_fingerprint={'config': 1}, tokenizer_revision='tok',
      assistant_fingerprint={'config': 2} if k else None)
for i in range(int(arg('--bench-repeats'))):
    prompt, gen = [8, 9], [10, 11, 12]
    if name == 'k7':
        gen[-1] += 1
    if name == 'badprompt':
        prompt[-1] += 1
    uid = f'{rid}:{case}:p{pair}:{name}:t{i}'
    meta = dict(case_id=case, pair_id=pair, variant=name, trial_idx=i, run_id=rid)
    hashes = dict(trial_uid=uid, prompt_sha256=digest(prompt), output_sha256=digest(gen))
    d = 12 if name == 'plain' else 6
    write(**meta, **hashes, type='trial', phase='gen', slots=1, chunk=flags['max_chunk'],
          cached_tokens=0, fallback_reason='none', prompt_tokens=len(prompt), emitted=2,
          first_token=gen[0], stop_reason='length', spec_rounds=int(bool(k)),
          request_total_ms=d+2, decode_ms=d, ttft_ms=2)
    write(**meta, trial_uid=uid, type='diag', light_df2_chained_calls=int(bool(k) and not suffix),
          light_target_verify_calls=int(suffix), light_qkvg_sg8_calls=52 if k == 7 else 0,
          w8_suffix_rounds=int(suffix), w8_df2_rounds=int(route != 'off' and not suffix),
          w8_suffix_accepted=int(suffix),
          w8_prompt_unavailable=0, w8_lookup_ns=0)
    if k:
        write(**meta, type='spec_round', round_idx=0, draft_k=k, verify_m=k+1, verify_k=k,
              emitted=2, committed_inputs=2, accepted=1, source='w8_suffix' if suffix else 'df2_chained')
    if name == 'corrupt' and i == 0:
        gen[-1] += 1
    path = folder / (f'{rid}_{case}_p{pair}_{name}_t{i}.json')
    path.write_text(json.dumps(dict(**hashes, prompt_ids=prompt, gen_ids=gen)))
"""


class TestParityScreen(unittest.TestCase):
    def test_balanced_order_and_pairing(self):
        for n in range(2, 8):
            names = list(range(n))
            pairs = n if n % 2 == 0 else 2 * n
            plan = list(screen.schedule(["a", "b"], names, pairs))
            self.assertEqual(len({r["run_id"] for r in plan}), pairs * n * 2)
            for case in ("a", "b"):
                orders = [[r["variant"] for r in plan if r["case"] == case and r["pair"] == p]
                          for p in range(pairs)]
                for order in orders:
                    self.assertCountEqual(order, names)
                for column in zip(*orders):
                    self.assertCountEqual(column, names * (pairs // n))
                adjacent = Counter((a, b) for order in orders for a, b in zip(order, order[1:]))
                self.assertEqual(len(adjacent), n * (n - 1))
                self.assertEqual(set(adjacent.values()), {pairs // n})

    def test_validation_inputs_are_distinct(self):
        prompts = [screen.prompt(k) for k in screen.SCREEN] + list(screen.VALIDATION.values())
        self.assertEqual(len(prompts), len(set(prompts)))
        self.assertTrue(set(screen.SCREEN).isdisjoint(screen.VALIDATION))

    def test_shorter_sequence_stop_and_unstable_oracle(self):
        plain = dict(variant="plain", pair=0, trial=0, prompt_ids=[1], gen_ids=[4, 6], stop_reason="length")
        short = dict(plain, variant="short", gen_ids=[4], stop_reason="eos")
        stop = dict(plain, variant="stop", stop_reason="eos")
        screen.compare([plain.copy(), short, stop])
        self.assertEqual(short["first_divergence"], dict(index=1, plain=6, candidate=None))
        self.assertFalse(stop["matches"])
        self.assertIsNone(stop["first_divergence"])
        rows = [plain, dict(plain, pair=1, gen_ids=[4, 7]), dict(plain, variant="candidate")]
        screen.compare(rows)
        self.assertTrue(all("changed" in r["error"] for r in rows))

    def test_median_per_process_before_paired_ratios(self):
        rows = []
        for name, samples in (("plain", [4, 4, 20, 20]), ("k2", [2, 2, 4, 4])):
            for i, t in enumerate(samples):
                rows.append(dict(variant=name, pair=i // 2, trial=i % 2, prompt_ids=[8], gen_ids=[2, 3],
                                 stop_reason="length", request_total_ms=t+2, decode_ms=t,
                                 ttft_ms=2, decode_tok_s=1000/t))
        result = screen.summarize(rows, ("plain", "k2"), 2, None)
        self.assertEqual(result["k2"]["speedup"]["plain"]["decode_ms"], 3.5)
        self.assertEqual(result["k2"]["speedup_by_pair"]["plain"]["decode_ms"], [2, 5])

    def test_known_and_new_differences_are_separate(self):
        rows = []
        for variant, gen in (("plain", [2, 3, 4]), ("c7", [2, 8, 4]),
                             ("d7", [2, 8, 4]), ("changed", [2, 8, 5]), ("restored", [2, 3, 4])):
            rows.append(dict(variant=variant, pair=0, trial=0, prompt_ids=[1], gen_ids=gen, stop_reason="length",
                             request_total_ms=4, ttft_ms=2, decode_ms=2, decode_tok_s=1000))
        stats = screen.summarize(rows, [r["variant"] for r in rows], 1, "c7",
                                 {k: "c7" for k in ("d7", "changed", "restored")})
        self.assertEqual(stats["d7"]["width_control"]["matches"], 1)
        self.assertEqual(stats["d7"]["matches"], 0)
        self.assertEqual(stats["changed"]["width_control"]["first_difference_1based"], 3)
        self.assertEqual(stats["changed"]["first_divergence"]["index"], 1)
        self.assertEqual(stats["restored"]["matches"], 1)
        self.assertTrue(all(not item["speedup"] for item in stats.values()))
        self.assertTrue(all("gen_ids" not in row for row in rows))

    def test_missing_control_and_interval_threshold(self):
        def measured(name, p, t):
            return dict(variant=name, pair=p, trial=0, prompt_ids=[5], gen_ids=[1, 2],
                        stop_reason="length", request_total_ms=t+1, ttft_ms=1, decode_ms=t, decode_tok_s=1000/t)
        for n in (9, 10):
            rows = [measured(name, p, t) for p in range(n) for name, t in (("plain", 2), ("x", 1))]
            stats = screen.summarize(rows, ["plain", "x"], n, None)
            self.assertEqual("speedup_ci95" in stats["x"], n == 10)
            if n == 10:
                self.assertEqual(stats["x"]["speedup_ci95"]["plain"]["decode_ms"], [2.0, 2.0])
        rows = [measured("plain", 0, 2), measured("x", 0, 1), dict(variant="c", pair=0, trial=0, error="bad")]
        stats = screen.summarize(rows, ["plain", "x", "c"], 1, None, {"x": "c"})
        self.assertEqual(stats["x"]["width_control"]["missing"], 1)
        self.assertFalse(stats["x"]["speedup"])

    def test_control_uses_only_its_own_width(self):
        _, _, stats, rows = self.run_screen("--assistant", "$TMP", "--cases", "copy",
                                             "--variants", "k7", "alt:7", "k2", "--control", "k7")
        prompts = stats["prompts"]["copy"]
        self.assertNotIn("width_control", prompts["k2"])
        self.assertEqual(prompts["alt"]["width_control"]["matches"], 0)
        self.assertEqual(prompts["alt"]["width_control"]["first_difference_1based"], 3)
        r = next(r for r in rows if r["variant"] == "alt")
        self.assertEqual(r["actual_k"], {"7": 1})
        self.assertEqual(r["verify_rows"], {"8": 1})
        self.assertEqual(r["sources"], {"df2_chained": 1})

    def run_screen(self, *extra):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for name in ("base", "alt"):
            path = root / name
            path.write_text(f"#!{sys.executable}\n# {name}\n" + FAKE)
            path.chmod(0o700)
        out = root / "out"
        args = ["--binary", str(root / "base"), "--model", str(root), "--out", str(out),
                "--tokens", "3", "--pairs", "1", "--repeat", "2", "--warmup", "0"]
        with patch.object(screen, "check_gpu_exclusive"), patch.dict(os.environ, WARPGRID_PARENT="1"), \
                redirect_stdout(StringIO()):
            status = screen.main(args + [s.replace("$TMP", str(root)) for s in extra])
        return status, json.loads((out / "manifest.json").read_text()), \
            json.loads((out / "summary.json").read_text()), \
            [json.loads(line) for line in (out / "trials.jsonl").read_text().splitlines()]

    def test_plain_candidate_no_assistant(self):
        status, manifest, summary, rows = self.run_screen(
            "--cases", "ja", "--variants", "alt:0", "--binary-for", "alt=$TMP/alt",
            "--env", "alt:WARPGRID_MG_ATTN_SPLIT_KV=decode", "--expect", "alt:attn_split_kv=decode")
        self.assertEqual(status, 0)
        variants = manifest["variants"]
        self.assertNotEqual(variants["alt"]["sha256"], variants["plain"]["sha256"])
        self.assertNotIn("WARPGRID_MG_ATTN_SPLIT_KV", variants["plain"]["env"])
        self.assertTrue(all(r["matches"] for r in rows))
        self.assertEqual(summary["prompts"]["ja"]["alt"]["speedup"]["plain"]["decode_ms"], 2)

    def test_df2_divergence_preserved_across_suites(self):
        status, _, summary, rows = self.run_screen(
            "--assistant", "$TMP", "--cases", "story", "ja_sql", "--variants", "k7", "k2_decode",
            "--require", "k7:light_qkvg_sg8_calls", "--forbid", "k2_decode:light_qkvg_sg8_calls")
        self.assertEqual(status, 1)
        self.assertEqual(len(rows), 12)
        self.assertEqual(set(summary["suites"]), {"screen", "validation"})
        for suite in summary["suites"].values():
            self.assertEqual(suite["k7"]["geomean_speedup"], {})
            self.assertEqual(suite["k2_decode"]["geomean_speedup"]["plain"]["decode_ms"], 2)
        for r in rows:
            if r["variant"] == "k7":
                self.assertEqual(r["first_divergence"], dict(index=2, plain=12, candidate=13))
                self.assertNotIn("gen_ids", r)

    def test_narrow_suffix_and_negative_control(self):
        status, manifest, summary, rows = self.run_screen(
            "--assistant", "$TMP", "--cases", "copy", "story", "--variants", "k2_narrow", "custom:2",
            "--env", "custom:W8_ROUTE=narrow", "--env", "custom:ATTN_SPLIT_KV=decode",
            "--env", "custom:W8_MAX_W=64")
        self.assertEqual(status, 0)
        self.assertNotIn("WARPGRID_MG_W8_MAX_W", manifest["variants"]["k2_narrow"]["env"])
        self.assertEqual(manifest["variants"]["custom"]["flags"]["w8_max_w"], "3")
        self.assertEqual(summary["suites"]["screen"]["k2_narrow"]["complete_prompts"], 2)
        for r in rows:
            if r["variant"] == "k2_narrow":
                self.assertEqual(r["counters"]["w8_suffix_rounds"], int(r["case"] == "copy"))

    def test_edit_preset_and_named_variant(self):
        status, manifest, summary, rows = self.run_screen(
            "--assistant", "$TMP", "--cases", "edit_cpp", "story_clock", "--variants", "k2_edit", "custom:2",
            "--env", "custom:W8_ROUTE=edit", "--env", "custom:ATTN_SPLIT_KV=decode",
            "--env", "custom:W8_MAX_W=64")
        self.assertEqual(status, 0)
        self.assertNotIn("WARPGRID_MG_W8_MAX_W", manifest["variants"]["k2_edit"]["env"])
        for name in ("k2_edit", "custom"):
            v = manifest["variants"][name]
            self.assertEqual(v["env"]["WARPGRID_MG_W8_ROUTE"], "edit")
            self.assertEqual(v["env"]["WARPGRID_MG_ATTN_SPLIT_KV"], "decode")
            self.assertEqual(v["flags"]["w8_max_w"], "3")
            self.assertEqual(summary["suites"]["validation"][name]["complete_prompts"], 2)
            for r in rows:
                if r["variant"] == name:
                    self.assertEqual(r["counters"]["w8_suffix_rounds"], int(r["case"] == "edit_cpp"))

    def test_edit_requires_k2_decode_and_valid_cap(self):
        for k, split, cap in ((7, "decode", "8"), (2, "auto", "8"), (2, "decode", "3")):
            args = SimpleNamespace(binary=Path(sys.executable), variants=[f"custom:{k}"], binary_for=[],
                                   env=["custom:W8_ROUTE=edit", f"custom:ATTN_SPLIT_KV={split}",
                                        f"custom:W8_MAX_W={cap}"], expect=[], require=[], forbid=[])
            with self.subTest(k=k, split=split, cap=cap), self.assertRaisesRegex(ValueError, "edit requires"):
                screen.variants(args)

    def test_narrow_rejects_wrong_width_source_or_counter(self):
        row = dict(draft_k=2, verify_k=2, verify_m=3, round_idx=0, source="w8_suffix",
                   accepted=1, emitted=2, committed_inputs=2)
        trial = dict(spec_rounds=1, emitted=2)
        diag = dict(w8_suffix_rounds=1, w8_suffix_accepted=1, w8_df2_rounds=0, light_target_verify_calls=1,
                    light_df2_chained_calls=0)
        screen.audit_narrow([row], diag, trial)
        for key, value in (("verify_m", 4), ("verify_k", 1), ("source", "df2_fallback"),
                           ("emitted", 3), ("accepted", False), ("round_idx", 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                screen.audit_narrow([dict(row, **{key: value})], diag, trial)
        for key in diag:
            with self.subTest(key=key), self.assertRaises(ValueError):
                screen.audit_narrow([row], dict(diag, **{key: 2}), trial)

    def test_fixed_15_and_quantization_guard(self):
        status, _, _, rows = self.run_screen(
            "--assistant", "$TMP", "--cases", "copy", "--variants", "full:15")
        self.assertEqual(status, 0)
        self.assertEqual({r["verified"] for r in rows}, {0, 15})
        status, _, _, rows = self.run_screen(
            "--quant-format", "nvfp4", "--cases", "copy", "--variants", "control:0")
        self.assertEqual(status, 2)
        self.assertTrue(all("format" in r["error"] for r in rows))

    def test_shortening_requires_planned_width_and_exhausted_budget(self):
        full = dict(planned_k=2, draft_k=2, verify_k=2, verify_m=3, round_idx=0,
                    source="w8_suffix", accepted=2, emitted=3, committed_inputs=3)
        short = dict(full, draft_k=1, verify_k=1, verify_m=2, source="df2_chained",
                     round_idx=1, accepted=0, emitted=1, committed_inputs=1)
        diag = dict(w8_suffix_rounds=1, w8_suffix_accepted=2, w8_df2_rounds=1,
                    light_target_verify_calls=1, light_df2_chained_calls=1)
        trial = dict(spec_rounds=2, emitted=5, scalar_fallbacks=1)
        screen.audit_narrow([full, short], diag, trial, tokens=6)
        for bad in (dict(short, planned_k=1), dict(short, source="w8_suffix"),
                    dict(short, accepted=2), dict(short, verify_m=3),
                    {k: v for k, v in short.items() if k != "planned_k"}):
            with self.assertRaises(ValueError):
                screen.audit_narrow([full, bad], diag, trial, tokens=6)
        for budget in (5, 7):
            with self.assertRaises(ValueError):
                screen.audit_narrow([full, short], diag, trial, tokens=budget)
        for scalar in (0, 2, True):
            with self.assertRaises(ValueError):
                screen.audit_narrow([full, short], diag, dict(trial, scalar_fallbacks=scalar), tokens=6)

    def test_invalid_process_hash_prompt_counter_and_later_success(self):
        status, _, summary, rows = self.run_screen(
            "--assistant", "$TMP", "--cases", "story", "--variants", "crash:0", "corrupt:2",
            "badprompt:0", "badcounter:2", "k2", "--require", "badcounter:light_qkvg_sg8_calls")
        self.assertEqual(status, 2)
        self.assertEqual(len(rows), 12)
        s = summary["prompts"]["story"]
        self.assertEqual(s["crash"]["errors"], 2)
        self.assertEqual(s["corrupt"]["errors"], 1)
        self.assertFalse(s["corrupt"]["speedup"])
        self.assertEqual(s["badprompt"]["errors"], 2)
        self.assertEqual(s["badcounter"]["errors"], 2)
        self.assertEqual(s["k2"]["matches"], 2)
