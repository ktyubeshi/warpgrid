#!/usr/bin/env python3
"""Opt-in M3 Ultra INT4 G4 projection experiment.

    make mg-g4-bench
    python3 -B tools/mg_g4_bench.py --out /tmp/g4-synth
    python3 -B tools/mg_g4_bench.py --out /tmp/g4-check --model MODEL --layers all --check-only
    python3 -B tools/mg_g4_bench.py --out /tmp/g4-time --model MODEL --layers three --pairs 10

All runs require the ordinary, API-validated and shader-validated synthetic
checks. With a model, each operation gets an independent full audit of the
selected layers. Timed launches check BF16 after each arm. Only the audit
compares every INT4 word and FP32 output. Keep the new output directory
private. It records local paths, hashes, process logs and system telemetry.

One fresh process contributes one paired sample for a single operation.
The first batch and the five warm pairs are excluded from the screen.
Only rotating layers with balanced order can qualify for further study.
Intervals apply to one comparison at a time. Confirm selections separately.
"""

import argparse
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys

if __package__:
    from . import mg_bandwidth_bench as bench
else:
    import mg_bandwidth_bench as bench

require = bench.require
OPS = {
    "down": ("mg_nvfp4_gemv_t1", "mg_huff_raw_fp32", "mg_int4_g4_down"),
    "gate": ("mg_nvfp4_gate_up_swiglu_t1", "mg_g4_gate_raw_fp32", "mg_int4_g4_gate_up"),
}
PHASES = ("first", "warm", "warm", "warm", "warm", "warm", "sample")
REPEATS = {1: 16, 3: 6, 52: 1}


class Trace:
    """Check the complete ordered producer stream, including every warm pair."""

    def __init__(self, rows, ops, timed=False):
        self.rows = iter(rows)
        self.take("device", gpu="Apple M3 Ultra", lut_bytes=4096)
        self.psos = {}
        for op in ops:
            raw, tap, g4 = OPS[op]
            psos = []
            spec = [("A", False, raw), ("G4", False, g4)]
            if not timed:
                spec[1:1] = [("A", True, tap), ("G4", True, g4)]
            for variant, audit, name in spec:
                p = self.take("pso", op=op, variant=variant, audit=audit, name=name, width=32, tg_bytes=0)
                require(bench.natural(p.get("max_threads")) and p["max_threads"] >= 128, "unsupported PSO")
                psos.append(p)
            self.psos[op] = psos

    def take(self, kind, **fields):
        row = next(self.rows, None)
        require(type(row) is dict, f"missing {kind}")
        bench.check(row, type=kind, **fields)
        return row

    def end(self):
        require(not any(True for _ in self.rows), "trailing records")

    def inputs(self, op, layers):
        n, k, factor = (6656, 19968, 1) if op == "down" else (19968, 6656, 2)
        raw = n * k * factor // 2
        tiles = raw // 512
        lo = ((420 * tiles + 15) // 16 + 1) * 16  # Includes the readable 16-byte guard.
        inputs = []
        for i in layers:
            row = self.take("input", layer=i, n=n, k=k, raw=raw, affine=raw // 32)
            size = row.get("g4")
            require(bench.natural(size) and size % 16 == 0 and lo <= size <= lo + 128 * tiles, "G4 length")
            for field in ("raw_sha256", "x_sha256", "affine_sha256", "g4_sha256"):
                require(bench.digest(row.get(field)), f"invalid {field}")
            inputs.append(row)
        require(len({r["x_sha256"] for r in inputs}) == len(layers), "duplicate activation")
        setup = self.take("load", layers=len(layers)).get("setup_us")
        require(bench.positive(setup), "invalid setup time")
        return inputs, setup


def synthetic(rows):
    t = Trace(rows, OPS)
    counts = t.take("synthetic", down=120, gate=120, exact=True)
    t.end()
    return {"coverage": counts, "psos": t.psos}


def audit(rows, op, layers, synth):
    t = Trace(rows, [op])
    require(t.psos[op] == synth["psos"][op], "PSOs differ from ordinary synthetic check")
    inputs, setup = t.inputs(op, layers)
    checked = []
    for r in inputs:
        n = r["n"]
        out = t.take("checked", layer=r["layer"], words=r["raw"] // 4,
                     fp32=n * (4 if op == "gate" else 1), bf16=n, exact=True)
        fp, bf = out.get("fp32_sha256"), out.get("bf16_sha256")
        require(bench.digest(fp) and bench.digest(bf) and fp != bf, "invalid oracle digests")
        checked.append(out)
    t.end()
    return dict(inputs=inputs, setup_us=setup, psos=t.psos[op], checked=checked)


def measurement(rows, op, layers, pair, ref):
    t = Trace(rows, [op], timed=True)
    require(t.psos[op] == [p for p in ref["psos"] if not p["audit"]], "timed PSOs changed")
    inputs, setup = t.inputs(op, layers)
    require(inputs == ref["inputs"], "timed inputs changed")
    repeat = REPEATS[len(layers)]
    result = dict(pair=pair, setup_us=setup)
    for step, phase in enumerate(PHASES):
        # The first batch and the sample have the same order. The five
        # warm pairs alternate, starting in the opposite order.
        order = ("A", "G4") if (pair + step) % 2 == 0 else ("G4", "A")
        arms = {}
        for v in order:
            r = t.take("run", phase=phase, pair=pair, variant=v, repeat=repeat,
                       dispatches=repeat * len(layers), waits=1)
            bench.check_command_timing(r)
            arms[v] = r
        if phase != "warm":
            result[phase] = arms
    for oracle in ref["checked"]:
        t.take("timed_oracle", layer=oracle["layer"], bf16_sha256=oracle["bf16_sha256"])
    t.end()
    return result


def clocks(trials, phase):
    result = {}
    for key in bench.TIMES:
        a, g = ([t[phase][v][key] / t[phase][v]["dispatches"] for t in trials] for v in ("A", "G4"))
        ratios = [x / y for x, y in zip(a, g)]
        point, low, high, lower, upper = bench.ci(ratios)
        result[key] = dict(
            raw_median=statistics.median(a), g4_median=statistics.median(g),
            raw_over_g4=[point, low, high], g4_over_raw=[1 / point, 1 / high if high else None,
                                                         1 / low if low else None],
            speedup_lower95=lower, speedup_upper95=upper,
            median_time_ratio=statistics.median(1 / r for r in ratios),
            raw_p95=bench.p95(a) if len(a) > 1 else None, g4_p95=bench.p95(g) if len(g) > 1 else None,
            time_ratio_lower95=1 / upper if upper else None, time_ratio_upper95=1 / lower if lower else None,
            p95_time_ratio=bench.p95(g) / bench.p95(a) if len(a) > 1 else None,
        )
    return result


def summarize(trials, layers):
    """One independent pair per process. Only the post-warmup sample can pass the screen."""
    n = len(trials)
    require(n == 1 or n >= 10 and n % 2 == 0, "invalid pair count")
    repeat = REPEATS[len(layers)]
    for i, t in enumerate(trials):
        require(t["pair"] == i, "missing or repeated process")
        for phase in ("first", "sample"):
            require(list(t[phase]) == (["A", "G4"] if i % 2 == 0 else ["G4", "A"]), "wrong order")
            for v, row in t[phase].items():
                bench.check(row, phase=phase, pair=i, variant=v, repeat=repeat,
                            dispatches=repeat * len(layers), waits=1)
    sample = clocks(trials, "sample")
    screen = None
    if n >= 10 and len(layers) > 1:
        screen = all(sample[k]["time_ratio_upper95"] < 1 for k in ("gpu_us", "wall_us"))
    return dict(pairs=n, ab=(n + 1) // 2, ba=n // 2, exploratory=n == 1, p95_exploratory=n < 30,
                dispatches_per_arm=repeat * len(layers), waits_per_arm=1,
                setup_us=[t["setup_us"] for t in trials], first=clocks(trials, "first"),
                sample=sample, progress_to_model=screen)


def files():
    # Include the application library's sources and the generated FP32 tap.
    paths = [
        "Makefile", "tools/mg_g4_bench.py", "tools/mg_bandwidth_bench.py",
        "src/json.hpp", "src/safetensors.hpp", "src/models/muse_glimmer/weight_codec.hpp",
        "src/metal/kernels.metallib", "src/metal/deepseek_v41_kernels.metal", "src/metal/exl3_kernels.metal",
    ]
    paths += [f"src/models/{model}/metal/kernels.metal" for model in ("inkling", "qwen4", "nemochonk")]
    paths += ["src/models/muse_glimmer/metal/" + f for f in (
        "kernels.metal", "tree_ops.metal", "tree_plan.metal", "tree_walk.metal", "int4_m3n2x8.metal", "int4_heads.h"
    )]
    paths += ["tests/" + f for f in (
        "mg_g4.hpp", "mg_g4_mlp", "mg_g4_mlp.mm", "mg_g4_mlp.metal", "mg_g4_mlp.metallib",
        "mg_huff_oracle.py", "mg_huff_oracle.inc", "mg_huff_input.hpp", "test_mg_g4", "test_mg_g4.cpp"
    )]
    return {name: bench.ROOT / name for name in paths}


def options(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="local INT4 directory, omit for synthetic checks only")
    parser.add_argument("--op", choices=(*OPS, "both"), help="default both")
    parser.add_argument("--layers", choices=bench.SETS, help="default three (0, 25, 51)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pairs", type=int, help="10 by default, even >=10 or one exploratory pair")
    group.add_argument("--check-only", action="store_true", help="audit selected real weights without timing")
    args = parser.parse_args(argv)
    if args.model is None and (args.op or args.layers or args.pairs is not None or args.check_only):
        parser.error("real-weight options require --model")
    if args.pairs is not None and args.pairs != 1 and not (10 <= args.pairs < 2**32 and args.pairs % 2 == 0):
        parser.error("--pairs must be one or an even count >=10 within uint32")
    args.pairs = (args.pairs or 10) if args.model and not args.check_only else 0
    args.layers = (args.layers or "three") if args.model else None
    args.ops = list(OPS) if args.op in (None, "both") else [args.op]
    return args


def exercise(args, out, model):
    paths = files()

    def stamps():
        return [(s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) for s in (p.stat() for p in paths.values())]

    def hashes():
        return {name: bench.sha(path) for name, path in paths.items()}

    frozen = stamps()
    pins = hashes()
    layers = bench.SETS[args.layers] if model else []
    mode = "time" if args.pairs else "check" if model else "synth"
    manifest = dict(mode=mode, ops=args.ops, layers=layers, pairs=args.pairs, build_target="make mg-g4-bench",
                    warm_pairs_per_process=5 if args.pairs else 0, activation_seed_base=1760,
                    source_sha256=pins, platform=platform.platform(), python=sys.version,
                    env_allowlist=sorted(bench.MASK), bootstrap_seed=1760, bootstrap_draws=bench.DRAWS)
    bench.save(out / "manifest.json", manifest)

    def run(label, *arguments, validation="off"):
        require(stamps() == frozen, "source or build changed")
        command = [paths["tests/mg_g4_mlp"], paths["src/metal/kernels.metallib"],
                   paths["tests/mg_g4_mlp.metallib"], *arguments]
        return bench.launch(out, label, command, validation)

    synth = {v: synthetic(run("synth-" + v, "synth", validation=v)) for v in ("off", "api", "shader")}
    result = dict(mode=mode, synthetic=synth, correctness_passed=True, coverage_passed=True,
                  quality_passed=None, performance_passed=None, promotion_eligible=False,
                  scope="M=1 INT4 projections only. No inference or end-to-end measurements.")
    if model:
        result["audit"] = {}
        for op in args.ops:
            rows = run("check-" + op, "check", model, op, args.layers)
            result["audit"][op] = audit(rows, op, layers, synth["off"])
    if args.pairs:
        samples = {op: [] for op in args.ops}
        for i in range(args.pairs):
            for op in args.ops:
                rows = run(f"time-{op}-{i:03d}", "time", model, op, args.layers, i)
                samples[op].append(measurement(rows, op, layers, i, result["audit"][op]))
        result.update(
            timing={op: summarize(samples[op], layers) for op in args.ops},
            unit="Microseconds per dispatch averaged over one command buffer. First and sample are separate.",
            ratio="Raw/G4 geometric mean and paired two-sided 95% interval. One-sided bounds use G4/raw.",
            p95="G4/raw ratio of nearest-rank p95 batch averages. Exploratory below 30 pairs.",
            screen="Rotating layers and >=10 balanced pairs. Sample G4/raw upper95 <1 on GPU and wall.",
        )
    require(stamps() == frozen and hashes() == pins, "source or build changed")
    result["processes_sha256"] = bench.sha(out / "processes.jsonl")
    result["manifest_sha256"] = bench.sha(out / "manifest.json")
    return result


def main(argv=None):
    args = options(argv)
    model = args.model.expanduser().resolve(strict=True) if args.model else None
    require(model is None or model.is_dir(), "model directory required")
    out = bench.external(args.out, model)
    old = os.umask(0o077)
    try:
        with bench.exclusive():
            out.mkdir(mode=0o700, parents=True)
            try:
                bench.private(out, True)
                result = exercise(args, out, model)
                pending = out / "report.tmp"
                bench.save(pending, result)
                pending.rename(out / "report.json")
            except BaseException as exc:
                bench.save(out / "failure.json", dict(error=str(exc), promotion_eligible=False))
                raise
        print(out / "report.json")
    finally:
        os.umask(old)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ArithmeticError, KeyError, TypeError, subprocess.SubprocessError) as e:
        sys.exit(f"Benchmark failed: {e}")
