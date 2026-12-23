"""CPU-only protocol tests. All process output and build products are synthetic."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tools import mg_g4_bench as g


def digest(tag):
    return hashlib.sha256(str(tag).encode()).hexdigest()


def trace(op=None, layers=(0, 25, 51), pair=None):
    names = {
        "down": ("mg_nvfp4_gemv_t1", "mg_huff_raw_fp32", "mg_int4_g4_down"),
        "gate": ("mg_nvfp4_gate_up_swiglu_t1", "mg_g4_gate_raw_fp32", "mg_int4_g4_gate_up"),
    }
    rows = [dict(type="device", gpu="Apple M3 Ultra", lut_bytes=4096)]
    for key in (names if op is None else [op]):
        raw, tap, packed = names[key]
        for variant, audit, name in [("A", False, raw), ("A", True, tap), ("G4", True, packed),
                                      ("G4", False, packed)]:
            if pair is None or not audit:
                rows.append(dict(type="pso", op=key, variant=variant, audit=audit, name=name,
                                 width=32, max_threads=512, tg_bytes=0))
    if op is None:
        return rows + [dict(type="synthetic", down=120, gate=120, exact=True)]
    n, k, size = (6656, 19968, 66453504) if op == "down" else (19968, 6656, 132907008)
    for i in layers:
        rows.append(dict(type="input", layer=i, n=n, k=k, raw=size, affine=size // 32,
                         g4=448 * (size // 512) + 16, x_sha256=digest(("x", i)),
                         raw_sha256=digest((op, i)), affine_sha256=digest(("affine", i)),
                         g4_sha256=digest(("g4", i))))
    rows.append(dict(type="load", layers=len(layers), setup_us=1.0))
    if pair is None:
        for i in layers:
            rows.append(dict(type="checked", layer=i, words=size // 4, fp32=n if op == "down" else 4 * n,
                             bf16=n, exact=True, fp32_sha256=digest(("fp", i)), bf16_sha256=digest(("bf", i))))
        return rows
    repeat = {1: 16, 3: 6, 52: 1}[len(layers)]
    dispatches = repeat * len(layers)
    order = ["A", "G4"] if pair % 2 == 0 else ["G4", "A"]
    for phase in ["first"] + ["warm"] * 5 + ["sample"]:
        for variant in order:
            per = 100 if variant == "A" else {"first": 120, "warm": 140, "sample": 80}[phase]
            rows.append(dict(type="run", phase=phase, variant=variant, pair=pair, repeat=repeat,
                             dispatches=dispatches, waits=1, gpu_us=per * dispatches,
                             submit_us=20, wall_us=per * dispatches + 20))
        order.reverse()
    return rows + [dict(type="timed_oracle", layer=i, bf16_sha256=digest(("bf", i))) for i in layers]


class Protocol(unittest.TestCase):
    def setUp(self):
        self.synth = g.synthetic(trace())
        self.layers = [0, 25, 51]
        self.ref = g.audit(trace("down"), "down", self.layers, self.synth)

    def measure(self, pair):
        return g.measurement(trace("down", pair=pair), "down", self.layers, pair, self.ref)

    def reject(self, parse, rows, changes):
        for i, fields in changes:
            with self.subTest(row=i, fields=fields), self.assertRaises(ValueError):
                edited = list(rows)
                edited[i] = dict(edited[i], **fields)
                parse(edited)
        for edited in (rows[:-1], rows + [None], rows[:2] + rows[3:]):
            with self.assertRaises(ValueError):
                parse(edited)

    def test_synthetic(self):
        self.reject(g.synthetic, trace(), [
            (0, dict(gpu="other")), (0, dict(lut_bytes=2048)), (1, dict(name="mg_huff_raw_fp32")),
            (2, dict(audit=1)), (3, dict(max_threads=64)), (4, dict(width=16)), (5, dict(op="down")),
            (6, dict(tg_bytes=1)), (7, dict(variant="A")), (-1, dict(exact=False)), (-1, dict(gate=119)),
        ])

    def test_shapes(self):
        for layers in ([25], self.layers, list(range(52))):
            for op in ("down", "gate"):
                ref = g.audit(trace(op, layers), op, layers, self.synth)
                t = g.measurement(trace(op, layers, 1), op, layers, 1, ref)
                self.assertEqual(len(ref["checked"]), len(layers))
                self.assertEqual(list(t["sample"]), ["G4", "A"])

    def test_audit(self):
        data = trace("gate")
        tiles = data[5]["raw"] // 512
        self.reject(lambda r: g.audit(r, "gate", self.layers, self.synth), data, [
            (2, dict(max_threads=256)), (5, dict(raw=66453504)), (5, dict(affine=1)),
            (5, dict(g4=420 * tiles)), (5, dict(g4=548 * tiles + 32)), (5, dict(g4=data[5]["g4"] - 1)),
            (6, dict(layer=0)), (6, dict(x_sha256=data[5]["x_sha256"])), (7, dict(raw_sha256="0" * 64)),
            (8, dict(setup_us=0)), (9, dict(fp32=19968)), (10, dict(words=1)), (-1, dict(exact=False)),
            (-1, dict(fp32_sha256=data[-1]["bf16_sha256"])), (-1, dict(bf16_sha256="bad")),
        ])

    def test_timed(self):
        data = trace("down", pair=0)
        self.reject(lambda r: g.measurement(r, "down", self.layers, 0, self.ref), data, [
            (2, dict(max_threads=256)), (3, dict(x_sha256=digest("new"))),
            (4, dict(g4_sha256=digest("new"))), (5, dict(affine_sha256=digest("new"))),
            (7, dict(phase="sample")), (8, dict(pair=False)), (9, dict(variant="A")),
            (10, dict(repeat=1)), (12, dict(dispatches=6)), (14, dict(waits=2)),
            (16, dict(gpu_us=float("nan"))), (17, dict(submit_us=1e6)), (19, dict(variant="G4")),
            (7, dict(gpu_us=1e9)), (18, dict(gpu_us=data[18]["wall_us"] + 1.01)),
            (20, dict(wall_us=0)), (-2, dict(layer=51)), (-1, dict(bf16_sha256=digest("other"))),
        ])

    def test_gpu_clock_rounding(self):
        data = trace("down", pair=0)
        data[19]["gpu_us"] = data[19]["wall_us"] + 1.0
        g.measurement(data, "down", self.layers, 0, self.ref)

    @mock.patch.object(g.bench, "DRAWS", 25)
    def test_paired_statistics(self):
        trials = [self.measure(i) for i in range(10)]
        one = g.summarize(trials[:1], self.layers)
        self.assertTrue(one["exploratory"])
        self.assertIsNone(one["progress_to_model"])
        self.assertIsNone(one["sample"]["gpu_us"]["p95_time_ratio"])
        self.assertIsNone(one["first"]["wall_us"]["time_ratio_upper95"])
        both = g.summarize(trials, self.layers)
        self.assertEqual((both["ab"], both["ba"]), (5, 5))
        self.assertTrue(both["progress_to_model"])
        self.assertEqual(both["first"]["gpu_us"]["g4_median"], 120)
        self.assertEqual(both["sample"]["gpu_us"]["g4_median"], 80)
        self.assertAlmostEqual(both["sample"]["gpu_us"]["raw_over_g4"][0], 1.25)
        self.assertAlmostEqual(both["sample"]["gpu_us"]["time_ratio_upper95"], .8)
        for rows in (trials[:8], trials + [trials[0]], trials[:-1] + trials[:1]):
            with self.assertRaises(ValueError):
                g.summarize(rows, self.layers)
        with self.assertRaises(ValueError):
            g.summarize(trials, [25])
        ref = g.audit(trace("down", [25]), "down", [25], self.synth)
        single = [g.measurement(trace("down", [25], i), "down", [25], i, ref) for i in range(10)]
        self.assertIsNone(g.summarize(single, [25])["progress_to_model"])
        for trial in trials:
            trial["sample"]["G4"]["wall_us"] *= 2
        self.assertFalse(g.summarize(trials, self.layers)["progress_to_model"])


class Runner(unittest.TestCase):
    def test_options(self):
        common = ["--out", "unused"]
        self.assertEqual(g.options(common).pairs, 0)
        with_model = common + ["--model", "mock"]
        self.assertEqual(g.options(with_model).pairs, 10)
        for args in ([*common, "--op", "gate"], [*common, "--check-only"],
                     [*with_model, "--check-only", "--pairs", "1"],
                     *([*with_model, "--pairs", n] for n in ("0", "2", "9", "11", "4294967296"))):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                g.options(args)

    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.tmp = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.model = self.tmp / "model"
        self.model.mkdir()
        self.calls = []
        stack.enter_context(mock.patch.object(g.bench, "ROOT", self.tmp / "src"))
        stack.enter_context(mock.patch.object(g.bench, "exclusive", contextlib.nullcontext))
        stack.enter_context(mock.patch.object(g.bench, "launch", self.launch))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        for path in g.files().values():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture")

    def launch(self, out, label, command, validation):
        self.calls.append((label, validation))
        with (out / "processes.jsonl").open("a") as f:
            print(json.dumps(label), file=f)
        mode, *rest = command[3:]
        if mode == "synth":
            return trace()
        model, op, group, *pair = rest
        self.assertEqual(model, self.model)
        return trace(op, g.bench.SETS[group], *pair)

    def test_workflow(self):
        out = self.tmp / "run"
        args = ["--out", str(out), "--model", str(self.model), "--pairs", "1"]
        g.main(args)
        self.assertEqual(self.calls[:3], [("synth-" + v, v) for v in ("off", "api", "shader")])
        self.assertEqual(self.calls[3:], [(v, "off") for v in
                                         ("check-down", "check-gate", "time-down-000", "time-gate-000")])
        report = json.loads((out / "report.json").read_text())
        self.assertEqual(report["processes_sha256"], g.bench.sha(out / "processes.jsonl"))
        self.assertFalse(report["promotion_eligible"])
        with self.assertRaises(FileExistsError):
            g.main(args)
        for path in (g.bench.ROOT / "out", self.model / "out"):
            with self.assertRaises(ValueError):
                g.main(["--out", str(path), "--model", str(self.model)])

    def test_no_timing(self):
        synth = self.tmp / "synth"
        g.main(["--out", str(synth)])
        self.assertEqual(len(self.calls), 3)
        out = self.tmp / "audit"
        g.main(["--out", str(out), "--model", str(self.model), "--op", "gate", "--layers", "all", "--check-only"])
        self.assertEqual(self.calls[-1], ("check-gate", "off"))
        report = json.loads((out / "report.json").read_text())
        self.assertNotIn("timing", report)
        self.assertEqual(len(report["audit"]["gate"]["checked"]), 52)

    def test_changed_build(self):
        def replace(*args):
            g.files()["tests/mg_g4_mlp"].write_bytes(b"changed")
            return self.launch(*args)

        out = self.tmp / "changed"
        with mock.patch.object(g.bench, "launch", replace), self.assertRaisesRegex(ValueError, "changed"):
            g.main(["--out", str(out)])
        self.assertTrue((out / "failure.json").exists())
        self.assertFalse((out / "report.json").exists())


if __name__ == "__main__":
    unittest.main()
