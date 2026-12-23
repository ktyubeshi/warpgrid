"""Wire-format and numerical regression tests. All process and host probes are mocked."""
from contextlib import nullcontext, redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import mg_tree_bench as bench


def eight_round():
    events = ["[mg-df2-eight-dispatch] gate"]*5
    for i in range(52):
        events += ["[mg-eight-dispatch] qkvg", "[mg-eight-dispatch] o",
                   "[mg-eight-norm] reduce=4", "[mg-eight-norm] preload",
                   "[mg-eight-dispatch] gate", "[mg-eight-dispatch] down"]
        if i < 51:
            events += ["[mg-eight-norm] reduce=8", "[mg-eight-norm] preload"]
    return events


def fixture(cmd, env, mutate=None):
    """Synthesize chain, split and forked requests without calling the replay oracle."""
    arg = lambda k: cmd[cmd.index(k)+1]
    name = arg("--bench-variant")
    old = name.startswith("previous-")
    mode = env.get(bench.PREFIX+"TREE_MODE", "off")
    size = int(env.get(bench.PREFIX+"TREE_NODES", 7))
    trace = env.get(bench.PREFIX+"TREE_TRACE") == "1"
    walk = env.get(bench.PREFIX+"TREE_GPU_WALK") == "1"
    k = int(arg("--draft-k")) if "--draft-k" in cmd else 0
    budget = int(arg("--bench-tokens"))
    chunk = int(arg("--max-chunk"))
    cap = int(arg("--max-seq-len"))
    pair, case, rid = int(arg("--bench-pair-id")), arg("--bench-case-id"), arg("--bench-run-id")
    meta = dict(pair_id=pair, case_id=case, run_id=rid, variant=name)
    flags = dict(env={k: v for k, v in env.items() if k.startswith("WARPGRID_")},
                 opt_profile_req="m3_ultra", opt_profile="m3_ultra", prefix_snaps="off",
                 gpu_df2_verify="chained", draft_k_requested=k or None,
                 prepack_eff="off", lookup_eff="off", lookup_req="off", max_slots=1, max_chunk=chunk,
                 quant_format="int4", trace_diag="--bench-trace-diag" in cmd,
                 draft_k=k, dflash2_loaded=bool(k), max_seq_len=cap,
                 w8_route_req="off", w8_route_eff="off")
    if not old:
        flags.update(tree_req=mode, tree_eff=mode, tree_nodes=size, tree_trace=trace,
                     tree_reason="off" if mode == "off" else "ok", target_verify_capacity=16,
                     tree_scratch_bytes=0 if mode == "off" else 2048)
    if walk:
        flags["tree_gpu_walk"] = True
    assistant = "a" if k else None
    rows = [dict(type="startup", flags=flags, run_id=rid, variant=name, binary_sha256=bench.sha(Path(cmd[0])),
                 fallback_reason="none", model_fingerprint="m", tokenizer_revision="t", model_revision="r",
                 assistant_fingerprint=assistant, assistant_revision=assistant, resident_bf16_bytes=0,
                 peak_bytes=4096, gpu="Apple M3 Ultra", metal_std="metal4.0", git_sha="abc", dirty=False, load_ms=5)]
    folder = Path(arg("--bench-dump-tokens-dir"))
    folder.mkdir()
    for i in range(int(arg("--bench-repeats"))):
        prompt, gen = [9, 8, 7], ([42, 101, 999]+list(range(200, 230)))[:budget]
        uid = f"{rid}:{case}:p{pair}:{name}:t{i}"
        hashes = dict(trial_uid=uid, prompt_sha256=bench.digest(prompt), output_sha256=bench.digest(gen))
        dump = dict(**hashes, prompt_ids=prompt, gen_ids=gen)
        trial_rows, sources, offset = [], [], 1
        while k and budget-offset >= 2:
            j, rem = len(sources), budget-offset
            D = min(k, rem-1)
            actual = mode != "off" and D == 7
            source = bench.SOURCES[mode] if actual else "df2_chained"
            n = 1 if mode == "split" and actual else 2 if actual else D+1
            m = size+1 if actual else D+1
            r = dict(type="spec_round", trial_idx=i, **meta, round_idx=j, source=source,
                     planned_k=min(k, cap-len(prompt)-offset), draft_k=D, verify_m=m, verify_k=m-1,
                     accepted=n-1, emitted=n, committed_inputs=n, wall_ms=1,
                     stop_reason="length" if n == rem else "none")
            if not old:
                r["tree_reason"] = "ok" if actual else "off" if mode == "off" else "tail"
            if actual:
                split = mode == "split"
                r.update(tree_nodes=size, tree_depth=7 if split else 1, tree_branches=0 if split else 1,
                         tree_nonfirst=0 if split else 1,
                         kv_rows=n, accepted_edges=n-1, path_count=n)
                if trace:
                    levels = [dict(ids=list(range(100+16*d, 116+16*d)), scores=[[0.]*16]*(16 if d else 1))
                              for d in range(7)]
                    nodes = [dict(token=gen[offset-1], parent=-1, depth=0, rank=-1, mask=1)]
                    for z in range(1, m):
                        depth, parent, rank = (z, z-1, 0) if split else (1, 0, z-1)
                        nodes.append(dict(token=levels[depth-1]["ids"][rank], parent=parent,
                                          depth=depth, rank=rank, mask=nodes[parent]["mask"] | (1 << z)))
                    output = gen[offset:offset+n]
                    targets = [output[0]]+[999]*(m-1)
                    trial_rows.append(dict(type="tree_trace", trial_idx=i, round_idx=j, levels=levels,
                                           pos=len(prompt)+offset-1, stops=[100] if split else [1000], nodes=nodes,
                                           target=targets, path=[0] if split else [0, 2], output=output,
                                           timings_ms={"walk": 0, "verify": .8}, extra="ignored"))
            trial_rows.append(r)
            sources.append(source)
            offset += n
        duration = (12 if not k else 8 if mode == "off" else 4)*(1+i) if budget > 1 else 0
        trial = dict(type="trial", **meta, trial_idx=i, **hashes, phase="gen", first_token=gen[0],
                     slots=1, chunk=chunk, cached_tokens=0, fallback_reason="none", spec_rounds=len(sources),
                     prompt_tokens=len(prompt), emitted=budget-1, stop_reason="length", tail_flush_ms=.1,
                     ttft_ms=3, request_total_ms=duration+3.1, decode_ms=duration,
                     scalar_fallbacks=int(bool(k) and offset < budget))
        diag = dict(type="diag", **meta, trial_idx=i, trial_uid=uid, light_target_verify_calls=0,
                    light_df2_chained_calls=sources.count("df2_chained"), w8_df2_rounds=0, w8_suffix_rounds=0,
                    w8_lookup_ns=0, w8_prompt_unavailable=0)
        if not old:
            trial["warmup_ms"] = float(arg("--bench-warmup"))
            for route in ("split", "cpu", "gpu"):
                diag["tree_"+route+"_calls"] = sources.count(bench.SOURCES[route])
            trees = sources.count("tree_gpu")
            deferred = trees if walk else 0  # fixture ends with a chained tail
            diag.update(tree_device_walks=deferred, tree_deferred_commits=deferred,
                        tree_scalar_merges=0, wait_count=1+len(sources)+trees-deferred+trial["scalar_fallbacks"])
            for row in trial_rows:
                if walk and row["type"] == "tree_trace":
                    row.update(gpu_walk=True, assistant_deferred=True)
        if mutate:
            mutate(mode, flags, trial, diag, trial_rows, dump)
        (folder / (uid.replace(":", "_")+".json")).write_text(json.dumps(dump))
        rows += [trial, diag] + trial_rows
    Path(arg("--bench-jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
    return sum(r["type"] == "spec_round" and r["verify_m"] == 8 for r in rows)


class TreeBench(unittest.TestCase):
    def run_mock(self, extra=(), mutate=None, code=0):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"target"
            args = ["--binary", sys.executable, "--model", tmp, "--assistant", tmp, "--out", str(out),
                    "--cases", "copy", "--pairs", "1", "--tokens", "10", *extra]
            def mock(cmd, **kwargs):
                env = kwargs["env"]
                self.assertNotIn("WARPGRID_MG_W14_TREE", env)
                self.assertNotIn("MTL_SHADER_VALIDATION", env)
                self.assertNotIn("WARPGRID_TEST", env)
                self.assertEqual("--dflash2" in cmd, "--draft-k" in cmd)
                name = cmd[cmd.index("--bench-variant")+1]
                traced = ("--pair-eight-row" in extra and "--trace" in extra
                          and "--draft-k" in cmd and not name.startswith("previous-"))
                self.assertEqual(cmd.count("--bench-trace-diag"), int(traced))
                if bench.PREFIX+"EIGHT_ROW" in env:
                    kwargs["stderr"].write("[mg-eight-row] requested=1 enabled=1 reason=ok\n")
                if bench.PREFIX+"TREE_GPU_WALK" in env:
                    kwargs["stderr"].write("[mg-tree-gpu-walk] requested=1 enabled=1 reason=ok\n")
                rounds = fixture(cmd, env, mutate)
                if traced and bench.PREFIX+"EIGHT_ROW" in env:
                    kwargs["stderr"].write(("\n".join(eight_round())+"\n")*rounds)
            with (patch.dict("os.environ", WARPGRID_MG_W14_TREE="shadow", MTL_SHADER_VALIDATION="1", WARPGRID_TEST="1"),
                  patch.object(bench, "exclusive", nullcontext), patch.object(bench, "check_idle"),
                  patch.object(bench, "state", return_value={}), patch.object(bench, "local", return_value="mock"),
                  patch.object(bench.platform, "platform", return_value="mock host"),
                  patch.object(bench.subprocess, "run", side_effect=mock),
                  redirect_stdout(StringIO()), redirect_stderr(StringIO())):
                self.assertEqual(bench.main(args), code)
            self.assertEqual(out.stat().st_mode & 0o777, 0o700)
            public = (out/"trials.jsonl").read_text()
            for key in ("gen_ids", "prompt_ids", '"nodes"', '"target"', '"_gen"', '"levels"'):
                self.assertNotIn(key, public)
            return json.loads((out/"summary.json").read_text())

    def test_exact_prefix_geometry(self):
        def encode(body):
            self.assertEqual(body["reasoning_effort"], "low")
            message, = body["messages"]
            self.assertEqual(message["role"], "user")
            text = message["content"]
            self.assertTrue(text.endswith(bench.prompt("copy")))
            n = text.count("static const int item_")
            size = 720 + 12*n + max(0, n-100) + text.count(" blue")
            return (7,)*size

        args = SimpleNamespace(cases=list(bench.PREFIX_CASES), tokens=128,
                               max_seq_len=32768+127, check_prompts=False)
        with patch.object(bench, "tokenizer", side_effect=lambda _: nullcontext(encode)):
            text, plan = bench.prepare(args)
            self.assertEqual(plan["prefix-8k"]["prompt_tokens"], 8192)
            self.assertEqual(plan["prefix-32k"]["prompt_sha256"], bench.digest([7]*32768))
            self.assertNotEqual(text["prefix-8k"], text["prefix-32k"])
            args.max_seq_len -= 1
            with self.assertRaisesRegex(ValueError, "exceeds context"):
                bench.prepare(args)
        args.cases = ["8k", "32k"]
        self.assertEqual(bench.prepare(args), ({k: bench.prompt(k) for k in args.cases}, {}))

    def test_walk_pairs_and_timing(self):
        self.assertNotIn("tree7-single", self.run_mock()["aggregate"])
        for single, eager in bench.WALK_CONTROLS.items():
            opts = ["--variants", "plain", "chain7", single]
            with self.assertRaises(SystemExit):
                self.run_mock(opts)
            def resize(mode, flags, trial, *unused):
                if trial["variant"] == single:
                    trial["decode_ms"] = (2, 12)[trial["trial_idx"]]
                    trial["request_total_ms"] = trial["decode_ms"] + 3.1
            result = self.run_mock([*opts, eager, "--repeat", "2", "--pairs", "2"], resize)
            paired = result["aggregate"][single]["vs_gpu"]
            self.assertEqual(paired["control"], eager)
            case = paired["cases"]["copy"]
            self.assertEqual((case["eager_waits"], case["single_waits"], case["tree_deferred_commits"]),
                             (16, 12, 4))
            self.assertEqual(paired["decode_speed"]["pairs"], 2)
            self.assertAlmostEqual(paired["decode_speed"]["geomean"], (1/2+1/12)/(1/4+1/8))
            self.assertAlmostEqual(paired["decode_with_flush_speed"]["geomean"], 6.1/7.1)
            self.assertAlmostEqual(paired["request_speed"]["geomean"], 9.1/10.1)
            replay = self.run_mock([*opts, eager, "--trace"])["aggregate"][single]["vs_gpu"]
            self.assertNotIn("decode_speed", replay)

    def test_walk_terminal_and_scalar(self):
        for stop in ("none", "eos", "length"):
            staged = int(stop == "none")
            diag = dict(wait_count=3, tree_device_walks=1, tree_deferred_commits=staged,
                        tree_scalar_merges=staged)
            rounds = [dict(source="tree_gpu", stop=stop)]
            bench.walk_counts(True, diag, rounds, [], staged)
            with self.assertRaises(ValueError):
                bench.walk_counts(True, dict(diag, tree_deferred_commits=1-staged), rounds, [], staged)

    def test_walk_disagreement(self):
        opts = ["--variants", "plain", "chain7", "tree7-gpu", "tree7-single", "--trace"]
        def changed_dump(f, t, d, r, g):
            g["gen_ids"][-1] += 1
            t["output_sha256"] = g["output_sha256"] = bench.digest(g["gen_ids"])
        for index, edit in enumerate([
            lambda f,t,d,r,g: f.update(tree_gpu_walk=False), lambda f,t,d,r,g: d.update(tree_device_walks=0),
            lambda f,t,d,r,g: d.update(wait_count=d["wait_count"]+1), lambda f,t,d,r,g: d.update(tree_scalar_merges=1),
            lambda f,t,d,r,g: d.update(tree_deferred_commits=0, wait_count=d["wait_count"]+1),
            lambda f,t,d,r,g: r[0].update(assistant_deferred=False), lambda f,t,d,r,g: r[0].update(gpu_walk=False),
            lambda f,t,d,r,g: r[0]["target"].__setitem__(-1, 9), changed_dump]):
            def corrupt(mode, *args):
                if args[1]["variant"] == "tree7-single":
                    edit(*args)
            with self.subTest(index=index), self.assertRaises(SystemExit):
                self.run_mock(opts, corrupt)
        good = "[mg-tree-gpu-walk] requested=1 enabled=1 reason=ok"
        for evidence in ([], [good, good], [good.replace("enabled=1", "enabled=0")]):
            with self.assertRaises(ValueError):
                bench.check_walk_startup(evidence, True)

    def test_shared_prompt_drift(self):
        # Even identical output across every binary cannot hide a template change.
        with patch.object(bench, "tokenizer", return_value=nullcontext(lambda _: (9, 8, 7))):
            self.run_mock(["--check-prompts"])
        with (patch.object(bench, "tokenizer", return_value=nullcontext(lambda _: (9, 7, 8))),
              self.assertRaises(SystemExit)):
            self.run_mock(["--check-prompts"])

    def test_default_off_and_like_for_like_speed(self):
        def rescale(mode, flags, t, *unused):
            env = flags["env"]
            self.assertEqual(any(k.startswith(bench.PREFIX+"TREE_") for k in env), mode != "off")
            if t["variant"].startswith("previous-"):
                t["decode_ms"] *= 0.5 if flags["draft_k"] else 2
                t["ttft_ms"] *= 1.5 if not t["trial_idx"] else 10
                t["request_total_ms"] = t["decode_ms"]+t["ttft_ms"]+t["tail_flush_ms"]

        opts = ["--baseline-binary", sys.executable, "--default-off", "--repeat", "2"]
        result = self.run_mock([*opts, "--warmup", "0"], rescale)
        ratios = result["off_vs_previous"]
        self.assertFalse(ratios["distinct_binaries"])
        self.assertEqual(ratios["plain"]["decode_speed"]["geomean"], 2)
        self.assertEqual(ratios["chain7"]["decode_speed"]["geomean"], .5)
        self.assertEqual(ratios["plain"]["first_ttft_speed"]["geomean"], 1.5)
        self.assertEqual(result["aggregate"]["tree7-cpu"]["speed_vs_chain7"]["geomean"], 2)
        self.assertIsNone(self.run_mock(opts, rescale)["off_vs_previous"]["plain"]["first_ttft_speed"])

    def test_canonical_gqa_scope(self):
        key = bench.PREFIX+"CANONICAL_GQA"
        opts = ["--default-off", "--baseline-binary", sys.executable]
        seen = set()

        def inspect(mode, flags, t, *unused):
            name = t["variant"]
            seen.add(name)
            enabled = name in ("chain7", "chain7-split", "tree7-cpu", "tree7-gpu")
            self.assertEqual(flags["env"].get(key), "1" if enabled else None)
            if not name.startswith("previous-"):
                flags["canonical_gqa"] = enabled

        with patch.dict("os.environ", {key: "1"}):
            result = self.run_mock([*opts, "--canonical-gqa"], inspect)
            self.assertEqual(seen, set(list(bench.MODES)[:5]) | {"previous-plain", "previous-chain7"})
            self.assertTrue(result["canonical_gqa"] and result["candidate_consistent"])
            self.assertIn("canonical_vs_previous", result)
            self.assertNotIn("off_vs_previous", result)
            self.run_mock([*opts, "--trace", "--canonical-gqa"], inspect)
            # A pre-option binary omits the key. Inherited flags must be stripped.
            self.run_mock(opts, lambda mode, f, *_: self.assertNotIn(key, f["env"]))
            self.run_mock(opts, lambda mode, f, *_: f.update(canonical_gqa=False))

    def test_canonical_gqa_effective_boolean(self):
        for variant, wrong in (("chain7", None), ("chain7", False), ("chain7-split", 1),
                               ("tree7-cpu", "true"), ("tree7-gpu", False), ("plain", 0), ("plain", None),
                               ("previous-plain", True), ("previous-chain7", True)):
            def corrupt(mode, f, t, *unused):
                name = t["variant"]
                f["canonical_gqa"] = bool(f["draft_k"]) and not name.startswith("previous-")
                if name == variant:
                    if wrong is None:
                        del f["canonical_gqa"]
                    else:
                        f["canonical_gqa"] = wrong
            with self.subTest(variant=variant, wrong=wrong), self.assertRaises(SystemExit):
                self.run_mock(["--canonical-gqa", "--baseline-binary", sys.executable], corrupt)
        with self.assertRaises(SystemExit):
            self.run_mock(mutate=lambda mode, f, *_: f.update(canonical_gqa=True))

    def test_canonical_gqa_rejects_n15_before_launch(self):
        for name in ("tree15-cpu", "tree15-gpu"):
            with self.subTest(name=name), self.assertRaises(SystemExit):
                self.run_mock(["--canonical-gqa", "--variants", "plain", "chain7", name],
                              lambda *_: self.fail("unexpected launch"))

    def test_eight_row_scope(self):
        key = bench.PREFIX+"EIGHT_ROW"
        drafts = {"chain7", "chain7-split", "tree7-cpu", "tree7-gpu", "tree7-single"}
        opts = ["--baseline-binary", sys.executable, "--default-off", "--variants", "plain", *sorted(drafts)]
        seen = set()

        def inspect(mode, flags, t, *unused):
            name = t["variant"]
            seen.add(name)
            self.assertEqual(flags["env"].get(key), "1" if name in drafts else None)
            if name in drafts:
                self.assertEqual(flags["draft_k"], 7)
                flags["eight_row"] = True

        with patch.dict("os.environ", {key: "1"}):
            result = self.run_mock([*opts, "--eight-row"], inspect)
            self.assertEqual(seen, drafts | {"plain", "previous-plain", "previous-chain7"})
            self.assertTrue(result["eight_row"] and result["candidate_consistent"])
            self.assertIn("eight_row_vs_previous", result)
            self.assertNotIn("off_vs_previous", result)
            # Older startup records omit the field, even on current draft routes.
            off = self.run_mock(opts, lambda mode, f, *_: self.assertNotIn(key, f["env"]))
            self.assertNotIn("eight_row", off)
            self.assertIn("off_vs_previous", off)

    def test_eight_row_and_canonical(self):
        def inspect(mode, flags, t, *unused):
            env = flags["env"]
            current = not t["variant"].startswith("previous-")
            enabled = current and bool(flags["draft_k"])
            for key in ("CANONICAL_GQA", "EIGHT_ROW"):
                self.assertEqual(env.get(bench.PREFIX+key), "1" if enabled else None)
            if current:
                flags["canonical_gqa"] = enabled
            if enabled:
                flags["eight_row"] = True

        opts = ["--eight-row", "--canonical-gqa", "--baseline-binary", sys.executable]
        result = self.run_mock(opts, inspect)
        self.assertTrue(result["canonical_gqa"] and result["eight_row"])
        self.assertIn("canonical_eight_row_vs_previous", result)
        diag = self.run_mock([*opts, "--trace"], inspect)
        self.assertTrue(diag["candidate_consistent"])
        self.assertFalse(any(k.endswith("_vs_previous") for k in diag))

    def test_eight_row_effective_boolean(self):
        with self.assertRaises(SystemExit):
            self.run_mock(["--eight-row"])  # missing startup field
        for key, wrong in (("eight_row", False), ("eight_row", 1), ("eight_row", "true"),
                           ("eight_row", None), ("quant_format", "nvfp4"), ("draft_k", 3)):
            def corrupt(mode, flags, t, *unused):
                if flags["draft_k"]:
                    flags["eight_row"] = True
                if t["variant"] == "tree7-gpu":
                    flags[key] = wrong
            with self.subTest(key=key, wrong=wrong), self.assertRaises(SystemExit):
                self.run_mock(["--eight-row"], corrupt)

    def test_eight_row_unrequested(self):
        for name in ("plain", "chain7", "previous-chain7"):
            def leak(mode, flags, trial, *unused):
                if trial["variant"] == name:
                    flags["eight_row"] = True
            with self.subTest(name=name), self.assertRaises(SystemExit):
                self.run_mock(["--baseline-binary", sys.executable], leak)

    def test_eight_row_provenance(self):
        # A command with a valid JSON declaration still needs exactly one
        # success marker. Unpaired --trace does not authorize dispatch logging.
        launch = bench.launch
        def enable(mode, flags, t, *unused):
            if bench.PREFIX+"EIGHT_ROW" in flags["env"]:
                flags["eight_row"] = True
        target = "chain7"
        def change(args, cfg, run, folder):
            info = launch(args, cfg, run, folder)
            if run["variant"] == target:
                log = folder/"run.log"
                log.write_text(edit(log.read_text()))
            return info
        for edit in (lambda s: "", lambda s: s+s, lambda s: s.replace("enabled=1", "enabled=0"),
                     lambda s: s+"[mg-eight-dispatch] down\n",
                     lambda s: s+"[mg-df2-eight-dispatch] gate\n"):
            with patch.object(bench, "launch", change), self.assertRaises(SystemExit):
                self.run_mock(["--eight-row", "--trace"], enable)
        target = "off-chain7"
        edit = lambda s: s+"[mg-eight-row] requested=1 enabled=1 reason=ok\n"
        with patch.object(bench, "launch", change), self.assertRaises(SystemExit):
            self.run_mock(["--eight-row", "--pair-eight-row"], enable)

    def test_eight_row_rejects_n15_before_launch(self):
        for name in ("tree15-cpu", "tree15-gpu", "tree15-single"):
            others = ["tree15-gpu"] if name == "tree15-single" else []
            with self.subTest(name=name), self.assertRaises(SystemExit):
                self.run_mock(["--eight-row", "--variants", "plain", "chain7", *others, name],
                              lambda *_: self.fail("unexpected launch"))

    def test_eight_row_pairs(self):
        drafts = {"chain7", "chain7-split", "tree7-cpu", "tree7-gpu", "tree7-single"}
        opts = ["--eight-row", "--pair-eight-row", "--canonical-gqa", "--default-off",
                "--baseline-binary", sys.executable, "--variants", "plain", *sorted(drafts)]
        envs = {}

        def inspect(mode, f, t, *unused):
            name = t["variant"]
            envs[name] = f["env"]
            if not name.startswith("previous-"):
                f["canonical_gqa"] = bool(f["draft_k"])
            if name in drafts:
                f["eight_row"] = True
            if name == "off-tree7-single":
                t["decode_ms"], t["tail_flush_ms"] = [(6, .6), (10, 1.4)][t["trial_idx"]]
                t["request_total_ms"] = t["decode_ms"] + t["tail_flush_ms"] + 3

        result = self.run_mock([*opts, "--repeat", "2", "--pairs", "2"], inspect)
        self.assertTrue(result["pair_eight_row"] and result["candidate_consistent"])
        self.assertIn("canonical_eight_row_vs_previous", result)
        self.assertEqual(set(envs), drafts | {"off-"+n for n in drafts}
                         | {"plain", "previous-plain", "previous-chain7"})
        for name in drafts:
            ctrl = "off-"+name
            self.assertEqual(envs[name], {**envs[ctrl], bench.PREFIX+"EIGHT_ROW": "1"})
            self.assertNotIn(bench.PREFIX+"EIGHT_ROW", envs[ctrl])
            self.assertEqual(envs[ctrl][bench.PREFIX+"CANONICAL_GQA"], "1")
            item = result["aggregate"][name]["vs_eight_row_off"]
            self.assertEqual(item["control"], ctrl)
            self.assertEqual(item["request_speed"]["pairs"], 2)
        item = result["aggregate"]["tree7-single"]["vs_eight_row_off"]
        case = item["cases"]["copy"]
        self.assertEqual((case["m8_rounds"], case["m8_rows"], case["off_waits"], case["on_waits"]),
                         (4, 32, 12, 12))
        self.assertAlmostEqual(item["decode_with_flush_speed"]["geomean"], 9/6.1)
        self.assertAlmostEqual(item["request_speed"]["geomean"], 12/9.1)
        diag = self.run_mock([*opts, "--trace"], inspect)
        case = diag["aggregate"]["chain7-split"]["vs_eight_row_off"]
        self.assertNotIn("request_speed", case)
        self.assertNotIn("decode_with_flush_speed", case["cases"]["copy"])
        self.assertEqual(case["cases"]["copy"]["m8_rows"], 16)

    def test_eight_row_pair_rejections(self):
        with self.assertRaises(SystemExit):
            self.run_mock(["--pair-eight-row"], lambda *_: self.fail("unexpected launch"))
        opts = ["--pair-eight-row", "--eight-row"]

        def changed_ids(t, d, rows, dump):
            dump["gen_ids"][-1] += 1
            t["output_sha256"] = dump["output_sha256"] = bench.digest(dump["gen_ids"])

        def changed_sibling(t, d, rows, dump):
            rows[0]["target"][-1] += 1  # unused by the selected path

        for name, extra, edit in (
                ("off-chain7", [], changed_ids),
                ("off-chain7", [], lambda t, *_: t.update(stop_reason="eos")),
                ("off-tree7-cpu", [], lambda t, d, r, g: r[0].update(tree_nonfirst=0)),
                ("off-chain7-split", ["--trace"], changed_sibling),
                ("off-tree7-gpu", [], lambda t, d, *_: d.update(wait_count=d["wait_count"]+1)),
                ("off-chain7", ["--tokens", "8", "--variants", "plain", "chain7"], lambda *_: None)):
            def change(mode, flags, trial, *rest):
                if bench.PREFIX+"EIGHT_ROW" in flags["env"]:
                    flags["eight_row"] = True
                if trial["variant"] == name:
                    edit(trial, *rest)
            with self.subTest(name=name, edit=edit), self.assertRaises(SystemExit):
                self.run_mock([*opts, *extra], change)

        # A matching drift on both sides still changes the measured work.
        def drift(mode, f, t, d, *_):
            if bench.PREFIX+"EIGHT_ROW" in f["env"]:
                f["eight_row"] = True
            d["wait_count"] += t["trial_idx"]
        with self.assertRaises(SystemExit):
            self.run_mock([*opts, "--repeat", "2"], drift)

    def test_eight_row_dispatch_trace(self):
        opts = ["--eight-row", "--variants", "plain", "chain7", "--repeat", "2"]
        with self.assertRaises(SystemExit):
            self.run_mock([*opts, "--trace"])
        opts.append("--pair-eight-row")

        def enable(mode, flags, t, *unused):
            if t["variant"] == "chain7":
                flags["eight_row"] = True
        diag = self.run_mock([*opts, "--trace"], enable)
        self.assertEqual(diag["aggregate"]["chain7"]["vs_eight_row_off"]["cases"]["copy"]["m8_rounds"], 2)
        for args, name, wrong in (([*opts, "--trace"], "chain7", False),
                                  ([*opts, "--trace"], "off-chain7", 1), (opts, "chain7", True)):
            def corrupt(mode, flags, t, *unused):
                enable(mode, flags, t)
                if t["variant"] == name:
                    flags["trace_diag"] = wrong
            with self.subTest(name=name, wrong=wrong), self.assertRaises(SystemExit):
                self.run_mock(args, corrupt)

    def test_eight_row_dispatch_order(self):
        cfg = dict(env={bench.PREFIX+"EIGHT_ROW": "1"}, trace_diag=True)
        trials = [dict(rounds=[dict(rows=8), dict(rows=3)])]*2
        startup = "[mg-eight-row] requested=1 enabled=1 reason=ok"
        seq = eight_round()
        log = [startup] + seq*2
        self.assertEqual(bench.audit_dispatch(log, cfg, True, trials), 838)
        reordered = log.copy()
        reordered[6], reordered[7] = reordered[7], reordered[6]
        for bad in (log[1:], log[:-1], log+[seq[0]], [startup]+log, reordered,
                    [startup.replace("enabled=1", "enabled=0")]+seq*2,
                    log+["[mg-head-eight] target"], log+["MTLDebugCommandBuffer Error"]):
            with self.assertRaises(ValueError):
                bench.audit_dispatch(bad, cfg, True, trials)
        for control, extra in ((dict(cfg, env={}), seq), (dict(cfg, trace_diag=False), log),
                               (dict(env={}), ["[mg-tree-walk-round] seq=1"])):
            with self.assertRaises(ValueError):
                bench.audit_dispatch(extra, control, True, trials)

    def test_off_speed_rejects_changed_work(self):
        def drift(mode, f, t, d, r, dump):
            if t["variant"] == "previous-chain7":
                dump["gen_ids"][1] += 1
                t["output_sha256"] = dump["output_sha256"] = bench.digest(dump["gen_ids"])
        opts = ["--baseline-binary", sys.executable, "--warmup", "0"]
        result = self.run_mock(opts, drift, code=2)
        rates = result["off_vs_previous"]
        self.assertEqual(rates["chain7"], dict(first_ttft_speed=None, decode_speed=None))
        self.assertEqual(rates["plain"]["decode_speed"]["geomean"], 1)
        self.assertNotIn("off_vs_previous", self.run_mock([*opts, "--trace"]))

    def test_existing_shadow_consumer_accepts_additive_fields(self):
        # W14 remains a separate chain-only trace with its original IDs,
        # Top16 tensor and types, even when the binary has tree controls.
        meta = dict(trial_idx=0, run_id="old")
        truth = [42, 100, 888]
        levels = [dict(ids=list(range(100+16*d, 116+16*d)), scores=[[0.]*16]*(16 if d else 1))
                  for d in range(7)]
        rows = [
            dict(type="startup", run_id="old", variant="off", flags=dict(w8_route_eff="off", tree_eff="shadow")),
            dict(type="trial", **meta, case_id="copy", spec_rounds=1, emitted=2, request_total_ms=1,
                 output_sha256=bench.digest(truth), stop_reason="eos", warmup_ms=0, prompt_tokens=64),
            dict(type="diag", **meta, light_df2_chained_calls=1, light_target_verify_calls=0, tree_cpu_calls=0,
                 w8_prompt_unavailable=0, w8_lookup_ns=0),
            dict(type="spec_round", **meta, round_idx=0, source="df2_chained", verify_k=7, verify_m=8,
                 emitted=2, committed_inputs=2, accepted=1, tree_reason="off"),
            dict(type="tree_truth", trial_idx=0, ids=truth),
            dict(type="tree_shadow", trial_idx=0, round_idx=0, anchor=42, offset=1, pos=64, remaining=8,
                 levels=levels, stop_ids=[888], drafts=list(range(100, 212, 16))),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"shadow.jsonl"
            path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            replay, = bench.oracle.replay(path, [7])
            self.assertEqual((replay["chain"], replay["path"]), (2, [0, 1]))

    def test_balanced_and_clustered(self):
        plan = list(bench.schedule(list(bench.MODES)[:5], ["ja", "copy"], 6, 1760))
        self.assertEqual(len({p["run_id"] for p in plan}), 60)
        for case in ("ja", "copy"):
            for i in range(0, 6, 2):
                a, b = [[r["variant"] for r in plan if r["case_id"] == case and r["pair_id"] == j]
                        for j in (i, i+1)]
                self.assertEqual(a, b[::-1])
        self.assertEqual(bench.speed([[2.]*10, [.5]*10], 1)["ci95"], [1., 1.])
        self.assertIsNone(bench.speed([[2.]*9], 2)["ci95"])

    def test_end_to_end_measured(self):
        s = self.run_mock(["--repeat", "2", "--baseline-binary", sys.executable, "--warmup", "0"])
        self.assertTrue(s["candidate_consistent"] and s["plain_exact"])
        self.assertEqual(s["aggregate"]["tree7-cpu"]["speed_vs_chain7"],
                         dict(geomean=2., inputs=1, pairs=1, ci95=None))
        c = s["cases"]["copy"]
        self.assertEqual(c["chain7"]["scalar"], 2)
        self.assertEqual(c["previous-chain7"]["off_regression"]["mismatches"], 0)
        self.assertEqual(c["tree7-cpu"]["dispatches"], {"tree_cpu": 2, "df2_chained": 2})
        self.assertEqual(c["tree7-cpu"]["decode_tok_s"], 1500)

    def test_live_wide_and_split_stop(self):
        s = self.run_mock(["--trace", "--variants", *bench.MODES, "--max-seq-len", "12"])
        self.assertTrue(s["candidate_consistent"])
        self.assertEqual(s["cases"]["copy"]["tree15-gpu"]["noncontiguous"], 1)
        self.assertIsNone(s["aggregate"]["tree15-gpu"]["speed_vs_chain7"])
        self.assertEqual(s["cases"]["copy"]["chain7-split"]["branched"], 0)
        self.assertEqual(s["cases"]["copy"]["tree7-gpu"]["diagnostic_stage_ms"]["verify"]["median"], .8)

    def test_lost_or_forged_evidence(self):
        edits = [
            lambda f,t,d,r,g: f.update(tree_eff="off"), lambda f,t,d,r,g: f.update(tree_scratch_bytes=0),
            lambda f,t,d,r,g: t.update(emitted=5), lambda f,t,d,r,g: t.update(warmup_ms=-1),
            lambda f,t,d,r,g: d.update(tree_cpu_calls=0), lambda f,t,d,r,g: g["gen_ids"].append(10),
            lambda f,t,d,r,g: r.pop(0), lambda f,t,d,r,g: r.append(r[0]),
            lambda f,t,d,r,g: r[0]["nodes"][2].update(mask=7), lambda f,t,d,r,g: r[0].update(path=[0,1]),
            lambda f,t,d,r,g: r[0]["levels"][0]["ids"].__setitem__(1,100),
            lambda f,t,d,r,g: r[0]["target"].__setitem__(2,9),
            lambda f,t,d,r,g: r[0].update(pos=0), lambda f,t,d,r,g: r[0].update(stops=[101]),
            lambda f,t,d,r,g: r[1].update(kv_rows=8), lambda f,t,d,r,g: r[1].update(accepted_edges=2),
            lambda f,t,d,r,g: r[1].update(tree_branches=0), lambda f,t,d,r,g: r[1].update(verify_m=7),
            lambda f,t,d,r,g: r[-1].update(tree_reason="ok"), lambda f,t,d,r,g: r[1].update(source="df2_chained"),
            lambda f,t,d,r,g: r[-1].update(stop_reason="none"), lambda f,t,d,r,g: f.update(int4_three_row="down"),
            lambda f,t,d,r,g: r[1].update(accepted_edges=True), lambda f,t,d,r,g: f.update(draft_k_requested=15),
            lambda f,t,d,r,g: r[1].update(wall_ms=t["decode_ms"] + 1),
        ]
        for index, edit in enumerate(edits):
            def corrupt(mode, *args):
                if mode == "cpu":
                    edit(*args)
            with self.subTest(index=index), self.assertRaises(SystemExit):
                self.run_mock(["--trace", "--variants", "plain", "chain7", "tree7-cpu"], corrupt)

    def test_prefix_agreement_not_just_final_output(self):
        def change(mode, f, t, d, rows, dump):
            if mode == "gpu":
                rows[0]["target"][-1] += 1  # unconsumed sibling
        s = self.run_mock(["--trace"], change, code=2)
        self.assertTrue(s["plain_exact"])
        self.assertFalse(s["candidate_consistent"])
        self.assertEqual(s["cases"]["copy"]["tree7-gpu"]["trace_differences"], 1)

    def test_eos_on_predicted_edge(self):
        def eos(mode, f, t, d, rows, dump):
            # Root predicts token 101, itself an available child. Commit
            # only root on EOS. Neither child nor its prediction is durable.
            dump["gen_ids"] = [42, 101]
            dump["output_sha256"] = bench.digest(dump["gen_ids"])
            t.update(output_sha256=dump["output_sha256"], emitted=1, stop_reason="eos", scalar_fallbacks=0)
            if not f["draft_k"]:
                return
            t["spec_rounds"] = 1
            if mode != "off":
                del rows[2:]
                rows[0].update(stops=[101], path=[0], output=[101])
                rows[1].update(kv_rows=1, accepted_edges=0, path_count=1)
                d["light_df2_chained_calls"] = 0
                d["tree_"+mode+"_calls"] = 1
            rows[-1].update(emitted=1, committed_inputs=1, stop_reason="eos", accepted=1 if mode == "off" else 0)
        s = self.run_mock(["--trace"], eos)
        self.assertTrue(s["candidate_consistent"] and s["plain_exact"])
        self.assertEqual(s["cases"]["copy"]["tree7-cpu"]["emitted_per_actual_round"], 1)

    def test_chain_difference_is_separate(self):
        def preexisting(mode, f, t, d, rows, dump):
            if t["variant"] == "plain":
                dump["gen_ids"][1] += 1
                t["output_sha256"] = dump["output_sha256"] = bench.digest(dump["gen_ids"])
        s = self.run_mock(mutate=preexisting)
        self.assertTrue(s["candidate_consistent"])
        self.assertFalse(s["plain_exact"])
        self.assertEqual(s["cases"]["copy"]["tree7-gpu"]["vs_plain"]["first"]["index"], 1)
        self.run_mock(["--strict"], preexisting, code=2)

    def test_first_token_eos_and_missing_route(self):
        def early(mode, f, t, d, rows, dump):
            if t["trial_idx"] == 0:
                rows.clear()
                dump["gen_ids"] = [42]
                dump["output_sha256"] = bench.digest([42])
                t.update(output_sha256=dump["output_sha256"], emitted=0, stop_reason="eos",
                         spec_rounds=0, scalar_fallbacks=0, decode_ms=0)
                d.update(light_df2_chained_calls=0, tree_cpu_calls=0, tree_split_calls=0, tree_gpu_calls=0)
        s = self.run_mock(["--repeat", "2"], early, code=2)
        self.assertEqual(s["cases"]["copy"]["tree7-cpu"]["excluded_first_only"], 1)
        self.assertIsNone(s["aggregate"]["tree7-cpu"]["speed_vs_chain7"])
        with self.assertRaises(SystemExit):
            self.run_mock(mutate=early)


if __name__ == "__main__":
    unittest.main()
