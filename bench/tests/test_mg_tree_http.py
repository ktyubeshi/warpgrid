"""Synthetic SSE, telemetry and log fixtures. Never launch a binary or make a request."""
from contextlib import contextmanager, nullcontext, redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from tools import mg_tree_http as h


def encode(body):
    ids = []
    for msg in body["messages"][::2]:
        text = msg["content"]
        values = re.search(r"must now be x (.) (\d+)", text)
        n = 3089 if not ids else 57
        ids.extend([7]*(n-1) + [int(values[2]) if values else 99])
    return tuple(ids)


def event(delta, finish=None, **rest):
    return b"data: " + json.dumps(dict(choices=[dict(index=0, delta=delta, finish_reason=finish)],
                                        **rest)).encode()+b"\n\n"


def wire(body):
    text = body["messages"][-1]["content"]
    value = re.search(r"must now be x (.) (\d+)", text)
    if value:
        return h.edits.Fix(value[1], int(value[2])).answer
    if "response_format" in body:
        return '{"status":"ok","count":3}'
    return "blue"


class Transport:
    """Use a 3089 to 3146 append, full replay, one-token revision and branch return."""
    @contextmanager
    def launch(self, args, cfg):
        self.cfg, self.history, self.live = cfg, [], False
        self.ids, self.end, self.high, self.errors = (), 0, 0, 0
        self.skipped = 0
        self.totals = dict.fromkeys(h.srv.SPEC, 0)
        self.probe = args.probe
        mode = cfg["mode"]
        self.logs = [
            "[mg-width] source=df2 requested=7 configured=7 selected=7 block=16 scratch_rows=16 limit=none",
            "[warpgrid] MuseGlimmer DFlash2 loaded: draft_k=7",
            f"[mg-tree-startup] requested={mode} effective={mode} nodes=7 depth=7 capacity=16 "
            + ("reason=off scratch_bytes=0" if mode == "off" else "reason=ok scratch_bytes=2048"),
            *[f"[mg-startup] {k}=1 requested=1" for k in h.TILES]]
        if h.srv.PREFIX+"TREE_GPU_WALK" in cfg["env"]:
            self.logs.append("[mg-tree-gpu-walk] requested=1 enabled=1 reason=ok")
        if cfg["fine"]:
            self.logs.append("[mg-startup] fine_append=1 requested=1")
        self.logs.append("[mg-startup] inplace_reuse=exact+tiled requested=exact+tiled")
        if args.probe:
            self.logs.append("[mg-startup] w8_route=off draft_k=7 int4_three_row=off quant_format=int4")
        if cfg["env"].get(h.PREFILL_MERGE) == "1":
            self.logs.append("[mg-tree-prefill-config] requested=1 enabled=1")
        if cfg["env"].get(h.PROMPT_ONLY) == "1":
            self.logs.append("[mg-tree-prompt-only] requested=1 eligible=1")
        yield Mock(poll=lambda: None), 0, self.logs

    def reject(self, port, timeout, body):
        self.errors += 1
        return 400, b'{"error":{"param":"response_format"}}'

    def status(self, port):
        return dict(runtime_profile=dict(available=True, gpu_name="M3 Ultra", weight_format="INT4", model_load_s=2,
                                          prefix_snapshots=0, ssd_cache_enabled=False),
                    slots=[dict(slot_id=0, active=self.live, generated=4)], recent_requests=self.history,
                    requests=dict(total=len(self.history)+self.errors, active=int(self.live), pending=0,
                                  error=self.errors, cancelled=sum(t["cancelled"] for t in self.history)),
                    speculative=dict(self.totals))

    def shutdown(self, _):
        self.live = False
        self.ids, self.end, self.high = (), 0, 0
        self.skipped = 0

    def post(self, port, timeout, body):
        ids = encode(body)
        n, req, budget = len(ids), len(self.history)+1, body["max_tokens"]
        cancel = self.live = budget == 384
        schema, sample = "response_format" in body, body["temperature"] > 0
        finish = "cancelled" if cancel else "length" if budget == 8 else "stop"
        g = 8 if budget == 8 else 4
        fine = self.cfg["fine"] and len(self.ids) < n and self.ids
        hit = 0 if not self.ids else n if self.ids == ids else len(self.ids)//8*8 if fine else len(self.ids)//128*128
        usage = dict(completion_tokens=g, prompt_tokens=n, total_tokens=n+g, prompt_tokens_details={"cached_tokens": hit})
        self.history.insert(0, dict(req_id=f"req-{req}", prompt_tokens=n, cached_tokens=hit, completion_tokens=g,
                                    cancelled=cancel, finish_reason=finish, error="", ttft_ms=5, total_ms=10))
        mode = self.cfg["mode"]
        tree = mode != "off" and budget >= 9 and not sample and not schema
        k, accepted = min(budget-2, 7), g-2
        if not schema:
            for key, inc in (("steps", 1), ("drafted", k), ("accepted", accepted)):
                self.totals[key] += inc
        if self.probe:
            src = "tree_"+mode if tree else "sampled" if sample else "chained"
            reason = "off" if mode == "off" else "sampling" if sample else "ok" if tree else "tail"
            self.logs.append(f"[mg-cache] req={req} slot=0 committed={self.end} hwm={self.high} hit={hit} "
                             f"lcp={h.cache.common(ids, self.ids)} ds_start={0 if self.end else -1} "
                             f"ds_end={self.end-self.skipped} "
                             + ("source=inplace reason=ok" if hit else "source=none reason=cold"))
            pre = 1
            for pos in range(hit, n, 2048) if hit < n else [n]:
                size = min(n-pos, 2048)
                if pos > hit and size:
                    pre += 2
                    if tree and self.cfg["env"].get(h.PREFILL_MERGE) == "1":
                        self.logs.append(f"[mg-tree-prefill-merge] req={req} pos={pos} rows={size} final=1")
                        pre -= 1
                if 0 < size < 385 and pos % 2048:
                    if fine:
                        self.logs.append(f"[mg-fine-append] previous={len(self.ids)} pos={pos} rows={size}")
                    suffix = f"pos={pos} rows={size} cold={n-2048}"
                    self.logs += ["[mg-short-final] "+suffix+" need=last_greedy", "[mg-short-final-df2] "+suffix]
                self.logs.append(f"[mg-prefill] req={req} slot=0 pos={pos} rows={size} prompt={n} hit={hit} "
                                 "cut=0 checkpoint=0 encoder=0")
            walked = self.cfg["walk"] and tree
            deferred = int(walked and cancel)
            if walked:
                self.logs.append(f"[mg-tree-walk-round] seq={2*req} pos={n} gpu=1 deferred={int(cancel)} count={g-1}")
            terminal = walked and not cancel and self.cfg["env"].get(h.PROMPT_ONLY) == "1"
            self.skipped = g-1 if terminal else 0
            if terminal:
                self.logs.append(f"[mg-prompt-terminal] req={req} prompt={n} start=0 end={n} count={g-1} stop=1")
            decode = (2 if tree and not cancel else 3) - deferred - int(terminal)
            digest = h.srv.digest(ids)
            self.logs += [f"[mg-logits] req={req} count=256 sha256={digest} finite=1 argmax=42",
                          f"[mg-ids] req={req} prompt_count={n} prompt_sha256={h.cache.Turn(body, ids).digest} "
                          f"count={g} sha256={digest}", f"[mg-id-range] req={req} count={g} vocab=256 invalid=0",
                          f"[mg-dispatch] req={req} light_df2_chained_calls={int(src == 'chained' and not schema)*(1+cancel)} "
                          "light_int4_three_row_down_calls=0 light_int4_three_row_o_calls=0 "
                          f"tree_cpu_calls={int(src=='tree_cpu')} tree_gpu_calls={int(src=='tree_gpu')} tree_split_calls=0 "
                          f"wait_count={decode+pre} prefill_wait_count={pre} decode_wait_count={decode} "
                          f"tree_device_walks={int(walked)} "
                          f"tree_deferred_commits={deferred} tree_scalar_merges=0"]
            if not schema:
                end = "eos" if finish == "stop" else "none" if cancel else "length"
                self.logs.append(f"[mg-round] req={req} slot=0 i=0 pos={n} remaining={budget-1} planned=7 "
                                 f"actual={k} verified={k} rows={k+1} accepted={accepted} committed={g-1} "
                                 f"source={src} tree_reason={reason} end={end} limit={'budget' if k<7 else 'none'}"
                                 + (" tree_depth=4 tree_branches=1" if tree else ""))
            if cancel:
                self.logs.append(f"[mg-round] req={req} slot=0 i=1 pos={n+3} remaining={budget-4} planned=7 "
                                 "actual=7 verified=7 rows=8 accepted=0 committed=0 source=cancel end=none limit=cancel")
        self.ids, self.end = ids, n+g-1
        self.high = max(self.high, self.end if tree else n+k+1)
        fragments = ["a", "b", "c", "d"] if cancel else [wire(body)]
        payload = b"".join(event({"content": text}) for text in fragments)
        return Mock(), self, BytesIO(payload + event({}, finish, usage=usage) + b"data: [DONE]\n\n")


def layout(args):
    return 256, h.cache.Geometry(2048, 10240, 2048, 10240, 2048, tiled=True, exact=True,
                                 short_tiles=True, append_tiles=True, partial_tiles=True, fine_append=args.fine_append)


class TestHttp(unittest.TestCase):
    def exercise(self, root, probe=True, transport=None, append_only=False, warmup=0, variants=h.DEFAULT_MODES,
                 edits_only=False, timing_binary=None, prompt_only=False, prefill_merge=False):
        out = root/("audit" if probe else "timed")
        transport = transport or Transport()
        # Synthetic binary and source identities. Allow explicit drift after probing.
        sha = h.srv.sha
        args = SimpleNamespace(probe=probe, reference=root/"audit", edits_only=edits_only,
                               binary=root/("tools/mg_server_probe" if probe else "warpgrid"), timing_binary=timing_binary,
                               append_only=append_only, warmup_pairs=warmup, prompt_only=prompt_only, prefill_merge=prefill_merge,
                               model=root, assistant=root, variants=variants, fine=("off", "on"), revision="mock",
                               tokens=128, steps=2, lines=192, seed=1760, pairs=1 if probe else 2, out=out,
                               source_root=root, context=32768, max_seq_len=32768, timeout=1)
        with (patch.dict(h.os.environ, {}, clear=True), patch.object(h.cache, "tokenizer", return_value=nullcontext(encode)),
              patch.object(h.srv, "fingerprint", return_value="stub"),
              patch.object(h.srv, "sha", side_effect=lambda f: sha(f) if f.is_file() else f.name),
              patch.object(h.long, "layout", side_effect=layout), patch.object(h.bench, "state", return_value={}),
              patch.object(h.rel, "launch", transport.launch), patch.object(h.rel, "post", transport.post),
              patch.object(h.api, "request", transport.reject), patch.object(h.srv, "status", transport.status),
              redirect_stdout(StringIO())):
            self.assertEqual(h.run(args), 0)
        data = (out/"runs.jsonl").read_text()
        for raw in ("adjust_offset", "messages", "interrupt_", '"argmax": 42'):
            self.assertNotIn(raw, data)
        return json.loads((out/"summary.json").read_text()), list(map(json.loads, data.splitlines()))

    def test_probe_then_timing(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe, runs = self.exercise(root)
            self.assertTrue(probe["recovery"] and probe["passed"])
            self.assertEqual(len(runs), 6)
            t = next(t for t in runs if t["variant"] == "tree7-cpu-on")
            self.assertTrue(t["rows"][1]["fine_used"])
            self.assertEqual(t["rows"][2]["recomputed"], 0)
            self.assertTrue(t["rows"][-2]["discarded"])
            self.assertEqual(t["rows"][-1]["cold"]["ids_match"], True)
            self.assertEqual(t["fallback"]["tail"]["dispatch"], {"chained": 1})
            self.assertEqual(t["fallback"]["schema"]["tree_rounds"], 0)
            result, samples = self.exercise(root, probe=False)
            self.assertEqual(len(samples), 12)
            stats = result["variants"]["tree7-gpu-on"]
            self.assertEqual(stats["all"]["http_ms"]["n"], 10)
            self.assertEqual(stats["warm"]["visible_ms"]["n"], 8)
            self.assertEqual(stats["vs_chain7"]["http_ms_speed"]["pairs"], 2)
            self.assertIsNone(stats["vs_chain7"]["http_ms_speed"]["ci95"])

    def test_append_only_warmups(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            evidence, groups = self.exercise(root, append_only=True)
            self.assertFalse(evidence["recovery"])
            self.assertTrue(all(len(t["rows"]) == 2 and not t["fallback"] for t in groups))
            stats, samples = self.exercise(root, probe=False, append_only=True, warmup=2)
            self.assertEqual(sum(t["warmup"] for t in samples), 12)
            self.assertEqual(len(samples), 24)
            for engine in h.DEFAULT_MODES:
                result = stats["variants"][engine+"-on"]
                self.assertEqual(result["all"]["http_ms"]["n"], 4)
                self.assertEqual(result["append"]["baseline"], engine+"-off")
                self.assertEqual(result["append"]["follow_visible_ms"]["time_ratio"]["pairs"], 2)

    def test_append_statistics_use_process_medians(self):
        def session(first, *values):
            return [dict(request_sha256=str(i), visible_ms=v, http_ms=v+10)
                    for i, v in enumerate([first, *values])]
        left = [session(10, 10, 10, 40), session(10, 80, 80, 80)]
        right = [session(12, 5, 5, 80), session(12, 20, 20, 20)]
        out = h.append_report(left, right, 1760)
        t = out["follow_visible_ms"]
        self.assertEqual((t["base"], t["candidate"]), (45, 12.5))
        self.assertAlmostEqual(t["time_ratio"]["geomean"], (0.5*0.25)**0.5)
        self.assertEqual(out["total_http_ms"]["base"], 200)
        self.assertEqual(out["first_visible_ms"]["candidate"], 12)
        self.assertIsNone(out["first_visible_ms"]["time_ratio"]["ci95"])
        right[0][1]["request_sha256"] = "different"
        with self.assertRaisesRegex(h.rel.Failure, "different_edits"):
            h.append_report(left, right, 1760)

    def test_warmup_must_match_reference(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe, _ = self.exercise(root, append_only=True)
            probe["expected"]["chain7-on"][0]["cached"] = 1
            (root/"audit"/"summary.json").write_text(json.dumps(probe))
            with self.assertRaisesRegex(h.rel.Failure, "warmup_mismatch"):
                self.exercise(root, probe=False, append_only=True, warmup=2)

    def test_odd_warmup_preserves_counterbalance(self):
        names, args = list(h.DEFAULT_MODES), SimpleNamespace(warmup_pairs=1, pairs=2, seed=1760)
        tasks = list(h.schedule(names, args))
        self.assertEqual(len({t["run_id"] for t in tasks}), 9)
        args.warmup_pairs = 0
        self.assertEqual(tasks[3:], list(h.schedule(names, args)))
        order = [t["variant"] for t in tasks[3:]]
        self.assertEqual(order[:3], order[3:][::-1])

    def test_append_and_recovery_are_distinct_sequences(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.exercise(root)
            with self.assertRaisesRegex(h.rel.Failure, "unverified_configuration"):
                self.exercise(root, probe=False, append_only=True)

    def test_direct_requires_both_physical_panels(self):
        cfg = h.configuration("sha", "chain7", True, True, direct=True)
        for width in (32, 64):
            self.assertEqual(cfg["env"][h.srv.PREFIX+f"DIRECT{width}_APPEND"], "1")
        args, transport = SimpleNamespace(probe=True), Transport()
        with transport.launch(args, cfg):
            with self.assertRaisesRegex(h.rel.Failure, "prefill_startup"):
                h.evidence(transport.logs, cfg, True, 1)
            transport.logs[-2:-2] = [f"[mg-startup] direct{w}_append=1 requested=1" for w in (32, 64)]
            h.evidence(transport.logs, cfg, True, 1)
        rows = [dict(fine_used=True, direct_append_panel=0), dict(fine_used=False, direct_append_panel=32)]
        with self.assertRaisesRegex(h.rel.Failure, "direct_not_observed"):
            h.validate_probe(args, cfg, dict(rows=rows), [], [])
        rows.append(dict(fine_used=False, direct_append_panel=64))
        h.validate_probe(args, cfg, dict(rows=rows), [], [])

    def test_single_walk_probe_and_pairs(self):
        modes = ("chain7", "tree7-gpu", "tree7-single")
        self.assertNotIn("tree7-single", h.DEFAULT_MODES)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "requires_tree7-gpu"):
                self.exercise(root, variants=("chain7", "tree7-single"))
            probe, runs = self.exercise(root, variants=modes)
            self.assertTrue(probe["passed"] and probe["recovery"])
            name = "tree7-single-on"
            single = next(t for t in runs if t["variant"] == name)
            self.assertEqual(single["rows"][-2]["walk_evidence"][0]["deferred"], 1)
            self.assertEqual(single["rows"][-1]["walk_evidence"][0]["deferred"], 0)
            self.assertEqual(single["rows"][-1]["cached"], 0)
            self.assertEqual(single["fallback"]["tail"]["walk_evidence"], [])
            single["rows"][0]["round_sha256"] = "different"
            bad = h.probe_report({r["variant"]: [r] for r in runs}, 5)
            self.assertIn([name, "edit01", "same_gpu_rounds"], bad["issues"])
            timed, _ = self.exercise(root, probe=False, variants=modes)
            for key in ("vs_gpu", "warm_vs_gpu"):
                self.assertEqual(timed["variants"][name][key]["visible_ms_speed"]["pairs"], 2)

    def test_prompt_only_probe_and_timing(self):
        modes = ("chain7", "tree7-gpu", "tree7-single")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "prompt_only_requires"):
                self.exercise(root, prompt_only=True)
            probe, runs = self.exercise(root, variants=modes, prompt_only=True)
            self.assertTrue(probe["prompt_only"] and probe["recovery"])
            with self.assertRaisesRegex(ValueError, "unverified_configuration"):
                self.exercise(root, probe=False, variants=modes)
            timed, samples = self.exercise(root, probe=False, variants=modes, prompt_only=True)
            self.assertTrue(timed["passed"] and timed["prompt_only"])
            for path in ("audit", "timed"):
                cfg = json.loads((root/path/"manifest.json").read_text())["variants"]
                for name, variant in cfg.items():
                    self.assertEqual(variant["env"].get(h.PROMPT_ONLY), "1" if "single" in name else None)
            self.assertFalse(any("terminal" in r for t in samples for r in t["rows"]))
        runs = {r["variant"]: [r] for r in runs}
        name = "tree7-single-on"
        rows = runs[name][0]["rows"]
        self.assertEqual(["terminal" in r for r in rows], [True]*5+[False, True])
        self.assertTrue(all("terminal" not in r for r in runs[name][0]["fallback"].values()))
        self.assertEqual(rows[1]["cache"]["ds_end"], rows[0]["terminal"]["end"])
        self.assertEqual(rows[-1]["cached"], 0)
        with patch.dict(rows[0]["counters"], decode_wait_count=2):
            self.assertIn([name, "edit01", "saved_gpu_waits"], h.probe_report(runs, 5, True, True)["issues"])
        with patch.dict(rows[-2]["cache"], hwm=9999):
            self.assertIn([name, "cancel", "terminal_cache"], h.probe_report(runs, 5, True, True)["issues"])
        for r in rows[:5]:
            r.pop("terminal")
        with self.assertRaisesRegex(ValueError, "no_prompt_terminal"):
            h.probe_report(runs, 5, True, True)  # resume alone cannot certify a timed workload

    def test_both_binaries_require_prompt_setting(self):
        marker = "[mg-tree-prompt-only] requested=1 eligible=1"
        for probe in (True, False):
            cfg = h.configuration("probe" if probe else "timed", "tree7-single", False, probe, prompt_only=True)
            with Transport().launch(SimpleNamespace(probe=probe), cfg) as (_, _, lines):
                h.evidence(lines, cfg, probe, 0)
                for replacement in ([], [marker]*2, [marker[:-1]+"0"], [marker+" eligible=1"]):
                    bad = [s for s in lines if s != marker]+replacement
                    with self.subTest(probe=probe, bad=replacement), self.assertRaisesRegex(ValueError, "prompt_startup"):
                        h.evidence(bad, cfg, probe, 0)
                with self.assertRaisesRegex(ValueError, "unexpected_prompt_startup"):
                    h.evidence(lines, dict(cfg, env={}), probe, 0)

    def test_old_ordinary_binary_ignores_prompt_setting(self):
        class Old(Transport):
            @contextmanager
            def launch(self, args, cfg):
                env = cfg["env"].copy()
                env.pop(h.PROMPT_ONLY, None)
                with super().launch(args, dict(cfg, env=env)) as outcome:
                    yield outcome

        modes = ("tree7-single", "tree7-gpu", "chain7")
        with TemporaryDirectory() as tmp:
            self.exercise(Path(tmp), variants=modes, prompt_only=True)
            with self.assertRaisesRegex(ValueError, "missing_prompt_startup"):
                self.exercise(Path(tmp), probe=False, variants=modes, prompt_only=True, transport=Old())

    def test_prefill_merges(self):
        opts = dict(variants=("chain7", "tree7-gpu", "tree7-single"), prefill_merge=True, prompt_only=True)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            proof, runs = self.exercise(root, **opts)
            self.assertTrue(proof["prefill_merge"])
            t = next(s for s in runs if s["variant"] == "tree7-single-on")
            self.assertEqual([r["prefill_merges"] for r in t["rows"]], [1, 0, 0, 0, 0, 0, 1])
            self.assertTrue(all(not f["prefill_merges"] for f in t["fallback"].values()))
            with self.assertRaisesRegex(h.rel.Failure, "unverified_configuration"):
                self.exercise(root, probe=False, **dict(opts, prefill_merge=False))
            self.exercise(root, probe=False, **opts)

    def test_prefill_merge_ring_and_alignment(self):
        case = SimpleNamespace(name="edit01", budget=64)
        for n, hit, parts, expected in (
                (12288, 0, [2048]*6, [4096, 6144, 8192, 10240]),
                (12289, 0, [2048]*6+[1], [4096, 6144, 8192, 10240, 12288]),
                (5376, 2048, [2048, 1280], [4096]),
                (5376, 3072, [1024, 1280], []),
                (4096, 4096, [], [])):
            with self.subTest(n=n, hit=hit):
                row = dict(req=2, prompt_count=n, cached=hit, prefill_rows=parts)
                merges = [dict(req=2, pos=p, rows=min(2048, n-p), final=int(p+2048 >= n)) for p in expected]
                h.audit_merges(row, dict(merge=merges), case, 10240)
                self.assertEqual(row["prefill_merges"], len(expected))
                with self.assertRaisesRegex(ValueError, "wrong_prefill_merges"):
                    h.audit_merges(row, dict(merge=merges+[{}]), case, 10240)

    def test_prefill_merge_rejects_unverified_waits(self):
        class Fault(Transport):
            def post(self, *args):
                result = super().post(*args)
                if h.PREFILL_MERGE in self.cfg["env"]:
                    self.logs[:] = [s.replace(before, after) if s.startswith(tag) else s for s in self.logs]
                return result
        marker = "[mg-tree-prefill-merge] req=1"
        for tag, before, after in (
            ("[mg-tree-prefill-config]", "enabled=1", "enabled=0"),
            (marker, "req=1", "req=2"), (marker, "rows=1041", "rows=1042"),
            (marker, "pos=2048", "pos=4096"), (marker, "final=1", "final=0"),
            (marker, "final=1", "final=1 final=1"), (marker, marker, "[absent]")):
            with self.subTest(after=after), TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                self.exercise(Path(tmp), variants=("chain7", "tree7-gpu", "tree7-single"),
                              prefill_merge=True, transport=Fault())

    def test_bad_terminal_evidence(self):
        class Fault(Transport):
            def post(self, *args):
                result = super().post(*args)
                if h.PROMPT_ONLY in self.cfg["env"]:
                    self.logs[:] = [s.replace(before, after) if s.startswith(tag) else s for s in self.logs]
                return result
        terminal = "[mg-prompt-terminal] req=1"
        for tag, before, after in (
                (terminal, "req=1", "req=2"), (terminal, "prompt=3089", "prompt=3088"),
                (terminal, "start=0", "start=1"), (terminal, "end=3089", "end=3090"),
                (terminal, "count=3", "count=4"), (terminal, "stop=1", "stop=0"),
                (terminal, terminal, "[missing]"), (terminal, "stop=1", "stop=1 stop=1"),
                ("[mg-cache] req=2", "ds_end=3089", "ds_end=3092"),
                ("[mg-cache] req=2", "hwm=3092", "hwm=3089"),
                ("[mg-dispatch] req=1", "decode_wait_count=1", "decode_wait_count=2")):
            with self.subTest(before=before), TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                self.exercise(Path(tmp), variants=("tree7-single", "tree7-gpu", "chain7"),
                              prompt_only=True, transport=Fault())

    def test_prompt_marker_scope_and_order(self):
        cfg = h.configuration("probe", "tree7-single", False, True, prompt_only=True)
        fake = Transport()
        with fake.launch(SimpleNamespace(probe=True), cfg):
            fake.post(0, 1, dict(messages=[dict(content="example")], max_tokens=128, temperature=0))
            lines = list(fake.logs)
        marker = next(line for line in lines if line.startswith("[mg-prompt-terminal]"))
        i = lines.index(marker)
        h.evidence(lines, cfg, True, 1)
        for at in (0, i-1, i, len(lines)-1):
            mixed = lines[:i]+lines[i+1:]
            mixed.insert(at, marker)
            if at == i:
                mixed.insert(i, marker)
            with self.subTest(at=at), self.assertRaises(ValueError):
                h.evidence(mixed, cfg, True, 1)
        with self.assertRaisesRegex(ValueError, "unexpected_prompt_terminal"):
            no_setting = [s for s in lines if not s.startswith("[mg-tree-prompt-only]")]
            h.evidence(no_setting, h.configuration("probe", "tree7-single", False, True), True, 1)
        cfg = h.configuration("timed", "tree7-single", False, False, prompt_only=True)
        with fake.launch(SimpleNamespace(probe=False), cfg), self.assertRaisesRegex(
                ValueError, "unexpected_prompt_terminal"):
            h.evidence(fake.logs+[marker], cfg, False, 1)

    def test_terminal_old_interval_or_new_window(self):
        geo = layout(SimpleNamespace(fine_append=True))[1]
        for hit, lo, hi, prompt, expected in (
            (3072, 0, 3100, 6144, 0),       # retained even with a long suffix
            (3072, 1025, 3100, 6144, 3072), # missing one old row, rebuild at hit
            (3072, 1025, 3100, 5119, None), # one short of a new window
            (3072, 1025, 3100, 16384, 6147),
            (0, -1, 0, 16384, 6147),
        ):
            event = dict(req=2, prompt=prompt, start=0, end=prompt, count=3, stop=1)
            row = dict(req=2, cached=hit, cache=dict(ds_start=lo, ds_end=hi), spec_steps=1, generated=4,
                       prompt_count=prompt, finish="stop", counters=dict(tree_deferred_commits=0, tree_scalar_merges=0),
                       walk_evidence=[dict(deferred=0, pos=prompt, count=3)])
            log = dict(terminal=[event], round=[dict(source="tree_gpu", end="eos")])
            for start in (0, 1, 1025, 3071, 3072, 6146, 6147):
                with self.subTest(hit=hit, lo=lo, prompt=prompt, start=start), patch.dict(event, start=start):
                    if start == expected:
                        h.audit_terminal(row, log, geo)
                    else:
                        with self.assertRaisesRegex(ValueError, "wrong_terminal_retention"):
                            h.audit_terminal(row, log, geo)

    def test_terminal_length_retention_and_fallback(self):
        geo = layout(SimpleNamespace(fine_append=True))[1]
        event = dict(req=2, prompt=12285, start=2056, end=12288, count=8, stop=0)
        row = dict(req=2, cached=12200, cache=dict(ds_start=2048, ds_end=12200), spec_steps=2, generated=12,
                   prompt_count=12285, finish="length", counters=dict(tree_deferred_commits=1, tree_scalar_merges=0),
                   walk_evidence=[dict(deferred=1), dict(deferred=0, pos=12288, count=8)])
        log = dict(terminal=[event], round=[dict(source="tree_gpu", end=end) for end in ("none", "length")])
        h.audit_terminal(row, log, geo)
        for start in (2055, 10241):
            with patch.dict(event, start=start), self.assertRaisesRegex(ValueError, "wrong_terminal_retention"):
                h.audit_terminal(row, log, geo)
        for source, end in (("tree_gpu", "none"), ("chained", "length"), ("cancel", "none")):
            with patch.dict(log["round"][-1], source=source, end=end):
                with self.assertRaisesRegex(ValueError, "unexpected_prompt_terminal"):
                    h.audit_terminal(row, log, geo)
                h.audit_terminal(row, dict(log, terminal=[]), geo)

    def test_probe_pins_normal_build_and_evidence(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(h.rel.Failure, "identical_probe_and_timing_binary"):
                self.exercise(Path(tmp), timing_binary=Path(tmp)/"tools/mg_server_probe")
        for leaf in ("warpgrid", "src/models/muse_glimmer/metal/tree_walk.metal",
                     "src/models/qwen4/metal/kernels.metal", "audit/runs.jsonl"):
            with self.subTest(leaf=leaf), TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.exercise(root)
                changed = root/leaf
                changed.parent.mkdir(parents=True, exist_ok=True)
                changed.write_text("different")
                with self.assertRaisesRegex(h.rel.Failure, "unverified_configuration"):
                    self.exercise(root, probe=False)

    def test_reduced_probe_is_not_recovery(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            result, _ = self.exercise(root, edits_only=True)
            self.assertFalse(result["recovery"])
            with self.assertRaisesRegex(h.rel.Failure, "unverified_configuration"):
                self.exercise(root, probe=False)

    def test_recovery_and_unsupported_parity(self):
        with TemporaryDirectory() as tmp:
            _, rows = self.exercise(Path(tmp), variants=("chain7", "tree7-gpu", "tree7-single"))
        runs = {r["variant"]: [r] for r in rows}
        single = runs["tree7-single-off"][0]
        def report():
            return h.probe_report(runs, 5, True)
        cancel, resume = single["rows"][-2:]
        cancel["ids_sha256"] = "f"*64
        self.assertFalse(report()["passed"])
        cancel["generated"] += 1  # the peer disconnected at another boundary
        self.assertTrue(report()["passed"])
        for field in ("sha256", "argmax"):
            with patch.dict(cancel["logits"], {field: "a"*64}):
                self.assertFalse(report()["passed"])
        with patch.dict(resume, cached=1):
            self.assertFalse(report()["passed"])
        for fallback in single["fallback"].values():
            with patch.dict(fallback, ids_sha256="f"*64):
                self.assertFalse(report()["passed"])
        single["fallback"].pop("tail")
        with self.assertRaisesRegex(h.rel.Failure, "incomplete_probe"):
            report()

    def test_fallback_needs_verifier_evidence(self):
        row = dict(prompt_count=10, generated=4, finish="stop",
                   spec={key: 0 for key in h.srv.SPEC})
        for name, budget in (("sample", 128), ("tail", 8)):
            case = SimpleNamespace(name=name, budget=budget)
            with self.subTest(case=name), self.assertRaisesRegex(h.rel.Failure, "missing_fallback_round"):
                h.rounds(row, case, {"round": []}, "gpu", 16384)

    def test_all_routes_reject_cancelled_slot_reuse(self):
        class Stale(Transport):
            def shutdown(self, status):
                super().shutdown(status)
                if self.cfg["walk"] == walk:
                    self.high = 1
        for walk in (False, True):
            with self.subTest(walk=walk), TemporaryDirectory() as tmp, self.assertRaisesRegex(
                    ValueError, "retained_cancelled_slot"):
                self.exercise(Path(tmp), variants=("chain7", "tree7-gpu", "tree7-single"), transport=Stale())

    def test_wait_count_accounting(self):
        event = dict(source="tree_gpu")
        log = {"round": [event]}
        counts = dict(tree_gpu_calls=1, tree_device_walks=1, tree_deferred_commits=1,
                      tree_scalar_merges=1, wait_count=4, prefill_wait_count=2, decode_wait_count=2)
        row = dict(committed=8, generated=10, finish="length", counters=counts,
                   walk_evidence=[dict(deferred=1)])
        h.audit_waits(row, log, True)
        for key, value in (("wait_count", 0), ("tree_device_walks", 0),
                           ("tree_deferred_commits", 0), ("tree_scalar_merges", 0)):
            with self.subTest(key=key), patch.dict(counts, {key: value}), self.assertRaises(ValueError):
                h.audit_waits(row, log, True)
        with patch.dict(counts, prefill_wait_count=3, decode_wait_count=1), self.assertRaises(ValueError):
            h.audit_waits(row, log, True)
        row.update(finish="cancelled", generated=9)
        counts["tree_scalar_merges"] = 0
        h.audit_waits(row, log, True)

    def test_wait_difference_requires_eager_control(self):
        with TemporaryDirectory() as tmp:
            _, rows = self.exercise(Path(tmp), variants=("chain7", "tree7-gpu", "tree7-single"))
        runs = {r["variant"]: [r] for r in rows}
        single = runs["tree7-single-on"][0]
        with patch.dict(single["rows"][0]["counters"], wait_count=7, prefill_wait_count=4):
            issues = h.probe_report(runs, 5)["issues"]
            self.assertIn(["tree7-single-on", "edit01", "prefill_waits"], issues)
        with patch.dict(single["rows"][0]["counters"], wait_count=7, decode_wait_count=6):
            issues = h.probe_report(runs, 5)["issues"]
            self.assertIn(["tree7-single-on", "edit01", "saved_gpu_waits"], issues)
        with patch.dict(single["fallback"]["tail"]["counters"], wait_count=7, decode_wait_count=6):
            issues = h.probe_report(runs, 5)["issues"]
            self.assertIn(["tree7-single-on", "tail", "fallback_waits"], issues)

    def test_walk_cancel_after_success(self):
        tree = dict(source="tree_gpu", pos=100, committed=4, end="none")
        event = dict(pos=100, count=4, deferred=1)
        log = dict(round=[tree, dict(source="cancel", pos=104)], walk=[event, dict(event, pos=104)])
        row = dict(counters=dict(tree_gpu_calls=2), discarded=True)
        h.audit_walk(row, log)
        with self.assertRaisesRegex(ValueError, "missing_walk"):
            h.audit_walk(row, dict(log, walk=[event]))
        with self.assertRaisesRegex(ValueError, "wrong_discarded_walk"):
            h.audit_walk(row, dict(log, walk=[event, event]))

    def test_walk_false_evidence(self):
        class Fault(Transport):
            def post(self, *args):
                result = super().post(*args)
                if self.cfg["walk"]:
                    self.logs[:] = [s.replace(before, after) if s.startswith("[mg-tree-walk-round]") else s
                                    for s in self.logs]
                return result
        for before, after in (("gpu=1", "gpu=0"), ("seq=4", "seq=2"), ("pos=", "pos=4"),
                              ("deferred=0", "deferred=1"), ("deferred=1", "deferred=0"),
                              ("count=3", "count=4"), ("[mg-tree-walk-round]", "[unrecognized]")):
            with self.subTest(before=before), TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                self.exercise(Path(tmp), variants=("tree7-single", "tree7-gpu", "chain7"), transport=Fault())

    def test_reference_and_logits_are_binding(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe, rows = self.exercise(root)
            runs = {t["variant"]: [t] for t in rows}
            runs["tree7-cpu-on"][0]["rows"][0]["cold"]["logits_match"] = False
            report = h.probe_report(runs, 5)
            self.assertFalse(report["passed"])
            self.assertIn(["tree7-cpu-on", "edit01", "logits_match"], report["issues"])
            probe["expected"]["chain7-off"][0]["content_sha256"] = "0"*64
            (root/"audit"/"summary.json").write_text(json.dumps(probe))
            with self.assertRaisesRegex(ValueError, "probe_wire_mismatch"):
                self.exercise(root, probe=False)

    def test_visible_clock_ignores_reasoning_and_keepalive(self):
        case = h.Case("tail", h.cache.Turn(dict(max_tokens=8), (3,)))
        usage = dict(prompt_tokens=1, completion_tokens=8, total_tokens=9, prompt_tokens_details={"cached_tokens": 0})
        raw = (event(dict(reasoning="hidden")) + b":ping\n" + event(dict(content="left"))
               + event(dict(content="right")) + event({}, "length", usage=usage) + b"data: [DONE]\n\n")
        with (patch.object(h.rel, "post", return_value=(Mock(), None, BytesIO(raw))),
              patch.object(h.time, "perf_counter", side_effect=range(20))):
            row = h.stream(0, 20, case)
        self.assertEqual(row["events"], 2)
        self.assertEqual(row["gaps_ms"], [2000])
        self.assertEqual((row["visible_ms"], row["http_ms"]), (4000, 10000))

    def test_forged_counter_or_stale_trace(self):
        for key in ("chained", "tree", "capacity", "cancel", "fine", "stale", "reuse"):
            class Fault(Transport):
                def post(self, *args):
                    result = super().post(*args)
                    for i, line in enumerate(self.logs):
                        if key == "capacity":
                            self.logs[i] = line.replace("capacity=16", "capacity=4")
                        if key == "chained" and line.startswith("[mg-dispatch]"):
                            self.logs[i] = line.replace("light_df2_chained_calls=0", "light_df2_chained_calls=1")
                        if key == "tree" and line.startswith("[mg-dispatch]"):
                            self.logs[i] = line.replace("tree_gpu_calls=1", "tree_gpu_calls=0")
                        if key == "cancel" and "source=cancel" in line:
                            self.logs[i] = line.replace("committed=0", "committed=1")
                        if key == "fine" and line.startswith("[mg-fine-append]"):
                            self.logs[i] = "[unrecognized]"
                        if key == "stale" and line.startswith("[mg-id-range]"):
                            self.logs[i] = line.replace("invalid=0", "invalid=1")
                        if key == "reuse" and line.startswith("[mg-cache] req=2 "):
                            self.logs[i] = line.replace("ds_start=0", "ds_start=9999")
                    return result
            with self.subTest(key=key), TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                self.exercise(Path(tmp), transport=Fault())

    def test_stream_rejects_bad_terminal_and_wrong_answer(self):
        case = h.Case("edit", h.cache.Turn(dict(max_tokens=128), (1,)), h.edits.Fix("+", 123))
        usage = dict(prompt_tokens=1, completion_tokens=4, total_tokens=5, prompt_tokens_details={"cached_tokens": 0})
        last, done = event({}, "stop", usage=usage), b"data: [DONE]\n\n"
        good = event(dict(content=case.fix.answer))
        for payload in (good+last, good+last+done+done, good+last+last+done,
                        event(dict(content="wrong"))+last+done, event(dict(reasoning="a", reasoning_content="b"))):
            with self.assertRaises(ValueError), patch.object(h.rel, "post", return_value=(Mock(), None, BytesIO(payload))):
                h.stream(0, 1, case)

    def test_cluster_resampling_and_nearest_rank(self):
        pair = [dict(http_ms=i, visible_ms=i/2) for i in range(1, 21)]
        result = h.paired([pair]*10, [pair]*10, 1)
        self.assertEqual(result["http_ms_speed"]["ci95"], [1., 1.])
        self.assertEqual(result["visible_ms_speed"]["pairs"], 10)
        self.assertIsNone(result["within_p95_limit"])
        self.assertTrue(h.paired([pair]*30, [pair]*30, 1)["within_p95_limit"])
        self.assertEqual(h.quantiles(range(1, 21)), {"n": 20, "p50": 10.5, "p95": 19})


if __name__ == "__main__":
    unittest.main()
