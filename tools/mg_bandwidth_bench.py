#!/usr/bin/env python3
"""Private-output, opt-in M3 Ultra Down microbenchmark. No production flags.

    make mg-bandwidth-bench
    python3 tools/mg_bandwidth_bench.py synth --out /tmp/down-synth
    python3 tools/mg_bandwidth_bench.py check --model MODEL --layers 25 --out /tmp/down-check
    python3 tools/mg_bandwidth_bench.py time --model MODEL --layers three --pairs 10 --out /tmp/down-time

Use --codec d5 for the eight BitSplit variants in place of the Huffman sweep.
Use --codec d5-bytes for D5-3 and D5-9 through D5-15. In time mode, matched
reports repack/direct time for the 8-, 16- and 32-value byte-field pairs.
Ratios above one favor direct consumption. Each process contributes once.
Each real run includes synth. Time also runs the full real-weight check first.
One fresh process contributes one measured pair for every variant. Raw JSONL,
commands, input hashes and bootstrap estimates go to a new private directory outside
the checkout. Derived weights are automatically removed unless --cache points
to a private persistent directory. Never publish that directory.

Read report.json and the per-process logs together. The GPU and host clock
figures are microseconds per dispatch, including amortized command overhead
for the wall clock. Each process measures all comparisons to fresh raw A
controls after two warm pairs. No outliers are removed. raw_over_variant
contains the paired geometric speedup and two-sided 95% interval. The separate
one-sided upper bound on D/A time must be below one on both clocks on a
rotation of three or 52 layers to justify further study. Layer 25 tests cache
reuse. Choose and confirm candidates independently after this sweep.
Intervals are per comparison, with no adjustment for searching variants.
The 3% integrated improvement and non-target latency limits require separate
application data. p95 here is a descriptive ratio of batch-time percentiles.
Time runs compare BF16 outputs to their raw A and C checksums to the audit.
FP32 bit identity and complete byte recovery are tested in the audit alone.
"""

import argparse
import collections
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import stat
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
SETS = {"25": [25], "three": [0, 25, 51], "all": list(range(52))}
MASK = {"PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "DEVELOPER_DIR", "SDKROOT"}
RAW = 6656 * 19968 // 2
SCALE = 6656 * 19968 // 64
TIMES = ("gpu_us", "wall_us", "submit_us")
SYNTH = [k for k in (512, 4096, 6656, 19968) for _ in range(19)]
DRAWS = 10000


def variants():
    # Match the C++ enumeration, including B's default lookahead for AB/BA.
    yield "A", (64, 10, False, False)
    yield "B-direct", (64, 10, False, False)
    yield "B-tg", (64, 10, True, False)
    for unit in (64, 256):
        for bits in (8, 10, 7):
            for stage in ("direct", "tg"):
                for where in ("constant", "local"):
                    for kind in "CD" if unit == 64 and bits != 7 else "C":
                        name = f"{kind}{unit}-{bits}-{stage}-{where}"
                        yield name, (unit, bits, stage == "tg", where == "local")


SPECS = dict(variants())
D5 = {"A": SPECS["A"], **{f"D5-{r}": (64, r, False, False) for r in range(1, 9)}}
D5_BYTES = {"A": SPECS["A"], **{f"D5-{r}": (64, r, False, False) for r in (3, *range(9, 16))}}
CODECS = {"huffman": SPECS, "d5": D5, "d5-bytes": D5_BYTES}
ORDER_SPECS = {**SPECS, **D5, **D5_BYTES}
D5_SYNTH = [k for k in (512, 4096, 6656, 19968) for _ in range(27)] + [512, 512]
LAYERS = tuple(SPECS)


def require(value, why):
    if not value:
        raise ValueError(why)


def stream_sha(f):
    h = hashlib.sha256()
    for data in iter(lambda: f.read(8 << 20), b""):
        h.update(data)
    return h.hexdigest()


def sha(path):
    with Path(path).open("rb") as f:
        return stream_sha(f)


def digest(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) and value != "0" * 64


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate JSON key")
    return obj


def rows(path):
    with path.open() as f:
        return [json.loads(line, object_pairs_hook=unique) for line in f]


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def check_command_timing(r, *, allow_zero=False):
    # Match checked_gpu_us in mg_huff_input.hpp, in microseconds per buffer.
    gpu, wall, submit = (r.get(k) for k in TIMES)
    require(
        positive(submit) and positive(wall) and submit <= wall
        and (positive(gpu) or (allow_zero and type(gpu) in (int, float) and gpu == 0))
        and gpu <= wall + 1.0,
        "invalid command timing",
    )


def natural(value):
    return type(value) is int and value >= 0


def check(row, **expected):
    for k, v in expected.items():
        require(k in row and type(row[k]) is type(v) and row[k] == v, f"invalid {k}, expected {v}")


def specs_for(d5):
    # Retain the boolean selector for callers replaying earlier logs.
    if isinstance(d5, bool):
        return D5 if d5 else SPECS
    return CODECS[d5]


class Trace:
    """Consume the exact producer protocol, including every warmup and audit."""

    def __init__(self, data, d5=False):
        self.specs = specs_for(d5)
        self.d5 = self.specs is not SPECS
        self.stream = collections.deque(data)
        self.device = d = self.take(
            "device", name="Apple M3 Ultra", tg_threads=128, m=1, fc1=True, fc2=True, fc3=True, fc6=True
        )
        require(natural(d["tg_max"]) and d["tg_max"] >= 18432, "insufficient threadgroup memory")
        self.psos = {}

    def take(self, kind, **fields):
        r = self.stream.popleft() if self.stream else None
        require(type(r) is dict, f"missing {kind}")
        check(r, type=kind, **fields)
        return r

    def done(self, mode):
        self.take("done", mode=mode)
        require(not self.stream, "trailing records")

    def input(self, layer, n, k):
        size = n * k // 2
        tiles = size // 512
        if self.d5:
            i = self.take("input", layer=layer, n=n, k=k, raw=size, scale_offset=n * k // 64, tiles=tiles)
            for field in ("x_sha256", "input_sha256", "affine_sha256", "payload_sha256"):
                require(digest(i[field]), f"invalid {field}")
            length, raw, short, wide, peak = (i[k] for k in ("d5", "raw_tiles", "short", "wide", "max_b"))
            require(all(map(natural, (length, raw, short, wide, peak))), "invalid D5 coverage")
            require(raw + short + wide == tiles and peak <= 32 and (peak > 10) == bool(wide), "D5 lanes")
            require(raw != tiles or peak == 0, "D5 peak in raw tile")
            # 8-byte directory entries, 16-byte alignment and one final 16-byte guard.
            headers = ((tiles + 1) // 2 + 1) * 16
            lower = headers + 512 * raw + 384 * short + 400 * wide
            require(length % 16 == 0 and lower <= length <= headers + size, "D5 length")
            return i
        base = (12 * tiles + 15) // 16 * 16
        i = self.take("input", layer=layer, n=n, k=k, raw=size, scale_offset=n * k // 64, indexed=base + size)
        require(digest(i["x_sha256"]), "invalid activation digest")
        for key in ("h64", "h256"):
            value = i[key]
            require(
                natural(value) and value % 16 == 0 and base + 400 * tiles <= value <= base + size,
                f"invalid {key} buffer length",
            )
        return i

    def pipeline(self, v, audit):
        key = v + ("-audit" if audit else "")
        if key in self.psos:
            return
        kernel = {
            "A": "mg_huff_raw_fp32" if audit else "mg_nvfp4_gemv_t1",
            "B": "mg_huff_t1",
            "C": "mg_huff_expand",
            "D": "mg_bitsplit_down" if self.d5 else "mg_huff_t1",
        }[v[0]]
        unit, bits, tg, local = self.specs[v]
        scratch = (64 * unit if tg else 0) + ((1 << bits) * (1 if bits == 7 else 2) if local else 0)
        p = self.take("pipeline", variant=key, pso=kernel, width=32, tg_bytes=scratch)
        require(
            natural(p["max_threads"]) and p["max_threads"] >= 128 and scratch <= self.device["tg_max"],
            f"unsupported pipeline {key}",
        )
        if self.d5 and v != "A":
            check(p, route=bits)
        self.psos[key] = p

    def dispatch(self, v, pair, count, repeat=1, audit=False, synth=False):
        checksum = v.startswith("C") and not audit
        r = self.take(
            "audit" if audit else "run",
            pair=pair,
            variant=v,
            waits=1,
            repeat=repeat,
            dispatches=count * repeat,
            bit_exact=None if checksum else True,
        )
        require(natural(r["checksum"]) and (checksum or not r["checksum"]), "unexpected checksum")
        check_command_timing(r, allow_zero=synth)
        return r


def check_image(r, v, inp, synth):
    unit, bits, _, _ = SPECS[v]
    size = inp["raw"]
    streams = 2 * size // unit
    check(r, words=size // 4, streams=streams)
    raw, steps, peak, total = (r[k] for k in ("raw", "steps", "used_steps_max", "group_max_sum"))
    require(all(natural(x) for x in (raw, steps, peak, total)) and raw <= streams, "invalid stream totals")
    active = streams - raw
    if active:
        outputs = {7: 1, 8: 2, 10: 3}[bits]
        lo = (unit + outputs - 1) // outputs
        require(
            lo <= peak <= unit
            and peak + (active - 1) * lo <= steps <= peak * active
            and peak <= total <= min(steps, peak * ((streams + 31) // 32))
            and steps <= 32 * total,
            "inconsistent lookup counts",
        )
    else:
        require(synth and steps == peak == total == 0, "missing compressed stream coverage")
    # Per-stream floors, then at most 15 pad bytes per tile.
    payload = inp[f"h{unit}"] - (inp["indexed"] - size)
    require(
        raw * (unit // 2) + active * (25 if unit == 64 else 98) <= payload <= size - active + 15 * (size // 512),
        "inconsistent payload and raw count",
    )
    if synth:
        pat = inp["layer"] % 19
        if pat < 16:
            require(
                not raw
                and payload == size // 512 * 400
                and steps == peak * streams
                and peak == lo
                and total == peak * ((streams + 31) // 32),
                "constant fixture mismatch",
            )
        elif pat == 16:
            require(raw == streams, "all-raw fixture mismatch")
        elif pat == 18 and unit == 64:
            require(0 < raw < streams, "mixed fixture mismatch")


def audited(t, inputs, synth):
    pair = "synth" if synth else "check"
    counts, checksums, raw = {}, {}, {}
    for v, (unit, bits, _, _) in t.specs.items():
        expand = v.startswith("C")
        if not expand:
            t.pipeline(v, False)
            t.dispatch(v, pair, len(inputs), synth=synth)
        t.pipeline(v, True)
        if expand:
            facts = []
            for layer, inp in inputs.items():
                r = t.take("image", variant=v, layer=layer)
                check_image(r, v, inp, synth)
                require(raw.setdefault((unit, layer), r["raw"]) == r["raw"], "raw counts drifted")
                facts.append(
                    {k: r[k] for k in ("layer", "streams", "raw", "steps", "used_steps_max", "group_max_sum")}
                )
            require(counts.setdefault(f"{unit}-{bits}", facts) == facts, "placement changed lookup counts")
        t.dispatch(v, pair, len(inputs), audit=True, synth=synth)
        if expand:
            t.pipeline(v, False)
            guard = t.dispatch(v, "checksum", len(inputs), synth=synth)["checksum"]
            limit = sum((x["streams"] + 31) // 32 for x in facts) * 0xFFFFFFFF
            require(
                guard <= limit and checksums.setdefault(str(unit), guard) == guard,
                "inconsistent expansion checksum",
            )
            if synth and layer % 19 < 16:
                require(guard == 0, "constant-pattern checksum mismatch")
            else:
                require(guard > 0, "empty expansion checksum")
    if t.d5:
        return counts, checksums
    # Both widths sum the same words, but wrap in different 32-lane groups.
    require((checksums["64"] - checksums["256"]) % (1 << 32) == 0, "width checksum mismatch")
    return counts, checksums


def synthetic(data, d5=False):
    t = Trace(data, d5)
    activations = set()
    cases = D5_SYNTH if t.d5 else SYNTH
    for layer, k in enumerate(cases):
        inp = t.input(layer, 2, k)
        if t.d5:
            pat = layer % 27
            if layer >= 108:
                check(inp, max_b=layer - 98, raw_tiles=0, short=int(layer == 108), wide=int(layer == 109))
            elif pat < 16 or pat == 19:
                check(inp, short=k // 512, max_b=0)
            elif pat in (20, 23):
                check(inp, raw_tiles=k // 512)
            elif pat in (21, 22):
                check(inp, max_b=32, wide=k // 512)
            elif pat == 24:
                tiles = k // 512
                check(inp, raw_tiles=(tiles + 1) // 2, short=tiles // 2, wide=0, max_b=0)
        activations.add(inp["x_sha256"])
        audited(t, {layer: inp}, True)
    t.done("synth")
    require(len(activations) == len(cases), "duplicate synthetic input")
    return {"inputs": len(cases), "pipelines": len(t.psos), "device": t.device}


def real(data, layers, d5=False):
    require(layers in SETS.values(), "unsupported rotation")
    t = Trace(data, d5)
    inputs = {i: t.input(i, 6656, 19968) for i in layers}
    require(len(set(r["x_sha256"] for r in inputs.values())) == len(layers), "repeated activation")
    load = t.take("load", layers=len(layers))["restore_us"]
    require(positive(load), "invalid restore time")
    return t, inputs, load


def evidence(data, layers, d5=False):
    t, inputs, load = real(data, layers, d5)
    counts, checksums = audited(t, inputs, False)
    oracle = {}
    for layer in layers:
        r = t.take("oracle", layer=layer, rows=6656)
        require(
            digest(r["sha256"]) and digest(r["fp32_sha256"]) and r["sha256"] != r["fp32_sha256"],
            "invalid BF16 or FP32 oracle digest",
        )
        oracle[layer] = r
    t.done("check")
    return {
        "inputs": inputs,
        "device": t.device,
        "oracle": oracle,
        "steps": counts,
        "restore_us": load,
        "pipelines": {v: t.psos[v] for v in t.specs},
        "audit_pipelines": {v: t.psos[v + "-audit"] for v in t.specs},
        "checksums": checksums,
    }


def order(v, pair, phase):
    _, bits, tg, local = ORDER_SPECS[v]
    reverse = (pair + phase + bits + tg + local + ord(v[0])) % 2
    return (v, "A") if reverse else ("A", v)


def matched_blocks(t, pairs, pair, count, repeat):
    """Check all six blocks. Keep four ABBA means per side in units of one dispatch."""
    for block in range(6):
        for j in range(3):
            g = (j + block + pair) % 3
            direct = 9 + 2 * g
            first = (pair + g + block) % 2
            label = f"repack:{block}:{g}"
            quad = [
                t.dispatch(f"D5-{direct + z}", label, count, repeat)
                for z in (first, 1 - first, 1 - first, first)
            ]
            if block >= 2:
                # The outside commands belong to the first arm. Store direct first.
                means = {
                    clock: [(quad[k][clock] + quad[3 - k][clock]) / (2 * count * repeat) for k in (first, 1 - first)]
                    for clock in ("gpu_us", "wall_us")
                }
                pairs[f"D5-{direct}"].setdefault("matched", []).append(means)


def measurements(data, ref, layers, pair, d5=False):
    """Exactly two warm pairs and one sample per comparison, in a fresh process."""
    require(natural(pair), "bad process index")
    t, inputs, load = real(data, layers, d5)
    for v in t.specs:
        t.pipeline(v, False)
    require(
        inputs == ref["inputs"] and t.psos == ref["pipelines"] and t.device == ref["device"],
        "inputs or PSOs drifted",
    )
    repeat = {1: 16, 3: 6, 52: 1}[len(layers)]
    t.dispatch("A", "init", len(layers))
    pairs = {}
    for phase, prefix in enumerate(("warm2", "warm1", "sample")):
        todo = set(t.specs) - {"A"}
        while todo:
            require(t.stream and type(t.stream[0]) is dict, "missing pair")
            label = t.stream[0].get("pair")
            require(isinstance(label, str) and label.startswith(prefix + ":"), "wrong phase")
            v = label[len(prefix) + 1 :]
            require(v in todo, "unknown or duplicate comparison")
            todo.remove(v)
            arms = order(v, pair, phase)
            records = {a: t.dispatch(a, label, len(layers), repeat) for a in arms}
            if v.startswith("C"):
                require(records[v]["checksum"] == ref["checksums"][str(SPECS[v][0])], "timed checksum differs")
            if prefix == "sample":
                pairs[v] = {"pair": pair, "first": arms[0], "raw": records["A"], "candidate": records[v]}
    if t.specs is D5_BYTES:
        matched_blocks(t, pairs, pair, len(layers), repeat)
    for layer in layers:
        t.take("timed_oracle", layer=layer, rows=6656, sha256=ref["oracle"][layer]["sha256"])
    t.done("time")
    return pairs, load


def quantile(xs, p):
    """Linear interpolation on sorted logarithms."""
    j = (len(xs) - 1) * p
    i = int(j)
    return xs[i] + (j - i) * (xs[min(i + 1, len(xs) - 1)] - xs[i])


def ci(ratios):
    """Geometric mean, paired percentile bootstrap and one-sided 95% bounds."""
    require(ratios and all(positive(x) for x in ratios), "invalid timing ratio")
    logs = list(map(math.log, ratios))
    n = len(logs)
    value = math.exp(math.fsum(logs) / n)
    if n < 2:
        return [value, None, None, None, None]
    rng = random.Random(1760)
    samples = sorted(math.fsum(rng.choices(logs, k=n)) / n for _ in range(DRAWS))
    return [value] + [math.exp(quantile(samples, p)) for p in (0.025, 0.975, 0.05, 0.95)]


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def summarize_matched(pairs):
    """Bootstrap paired process medians, never the individual blocks or commands."""
    out = {}
    for g in range(3):
        trials = [p[f"D5-{9 + 2 * g}"] for p in pairs]
        require(
            trials and all(t["pair"] == i and len(t["matched"]) == 4 for i, t in enumerate(trials)),
            "duplicate process or missing matched blocks",
        )
        group = out[str(8 << g)] = {}
        for clock in ("gpu_us", "wall_us"):
            both = [
                [statistics.median(block[clock][k] for block in t["matched"]) for k in (0, 1)]
                for t in trials
            ]
            direct, repack = zip(*both)
            ratios = [y / x for x, y in both]
            group[clock] = dict(
                direct_us=statistics.median(direct),
                repack_us=statistics.median(repack),
                repack_over_direct=ci(ratios)[:3],
                processes=both,
                direct_faster=sum(x > 1 for x in ratios),
            )
    return out


def summarize(pairs, d5=False):
    """Each process contributes exactly one paired sample per variant."""
    n = len(pairs)
    candidates = tuple(specs_for(d5))[1:]
    require(n and all(set(p) == set(candidates) for p in pairs), "missing process or variant")
    shapes = {
        (t[side]["repeat"], t[side]["dispatches"])
        for p in pairs
        for t in p.values()
        for side in ("raw", "candidate")
    }
    require(len(shapes) == 1 and shapes <= {(16, 16), (6, 18), (1, 52)}, "mixed or invalid rotation")
    repeat, dispatches = shapes.pop()
    rotating = dispatches > repeat
    out = {}
    for v in candidates:
        trials = [p[v] for p in pairs]
        require(
            all(t["pair"] == i and t["first"] == order(v, i, 2)[0] for i, t in enumerate(trials)),
            "duplicate process or wrong AB/BA order",
        )
        ab = sum(r["first"] == "A" for r in trials)
        balanced = n >= 10 and ab * 2 == n
        result = {
            "ab": ab,
            "ba": n - ab,
            "pairs": n,
            "balanced_confirmation": balanced,
            "p95_exploratory": n < 30,
            "layers_per_rotation": dispatches // repeat,
            "waits_per_arm": 1,
            "dispatches_per_arm": dispatches,
        }
        for k in TIMES:
            raw, candidate = (
                [r[side][k] / r[side]["dispatches"] for r in trials] for side in ("raw", "candidate")
            )
            ratios = [a / b for a, b in zip(raw, candidate)]
            point, low, high, lo1, hi1 = ci(ratios)
            result[k] = {
                "raw_median": statistics.median(raw),
                "variant_median": statistics.median(candidate),
                "raw_over_variant": [point, low, high],
                "speedup_lower95": lo1,
                "speedup_upper95": hi1,
                "variant_over_raw": [1 / point, 1 / high if high else None, 1 / low if low else None],
                "median_time_ratio": statistics.median(1 / x for x in ratios),
                "time_ratio_lower95": 1 / hi1 if hi1 else None,
                "time_ratio_upper95": 1 / lo1 if lo1 else None,
                "raw_p95": p95(raw),
                "variant_p95": p95(candidate),
                "p95_time_ratio": p95(candidate) / p95(raw),
            }
        # B isolates layout cost. C only expands. Only D performs a compressed
        # projection. This screen never authorizes shipping or a default change.
        result["progress_to_model"] = None
        if rotating and balanced and v.startswith("D"):
            result["progress_to_model"] = all(result[k]["time_ratio_upper95"] < 1 for k in ("gpu_us", "wall_us"))
        out[v] = result
    return out


def external(path, model=None):
    """Resolve aliases before creating any outputs, including intermediate dirs."""
    p = path.expanduser()
    require(not p.is_symlink(), "symlink at destination")
    p = p.resolve()
    require(
        ROOT not in (p, *p.parents) and not any((a / ".git").exists() for a in (p, *p.parents)),
        "choose an external path outside source checkouts",
    )
    if model is not None:
        require(model not in (p, *p.parents) and p not in model.parents, "separate weights and outputs")
    return p


def private(path, directory):
    s = path.lstat()
    valid = stat.S_ISDIR(s.st_mode) if directory else stat.S_ISREG(s.st_mode) and s.st_nlink == 1
    require(
        valid and s.st_uid == os.getuid() and s.st_mode & 0o077 == 0,
        "cache must be private, owned, and free of links",
    )
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def cache_record(path, layer, unit, packed=None):
    stamp = private(path, False)
    streams = 2 * RAW // unit
    # The C++ loader verifies these hashes again against the actual Down
    # tensors and does a full CPU round trip on every restore.
    with path.open("rb") as f:
        line = f.readline(512)
        fields = line.decode("ascii").split()
        require(
            len(fields) == 12
            and fields[:7] == ["WG-down-int4", "1", "1", str(layer), "6656", "19968", str(unit)],
            "wrong cache format",
        )
        raw, size = map(int, fields[7:9])
        start = (RAW // 512 * 12 + 15) // 16 * 16
        require(
            fields[7:9] == [str(raw), str(size)]
            and 0 <= raw <= streams
            and start + 400 * (RAW // 512) <= size <= start + RAW
            and size % 16 == 0
            and stamp[2] == len(line) + size,
            "bad cache size or raw count",
        )
        require(
            line == (" ".join(fields) + "\n").encode()
            and all(map(digest, fields[9:]))
            and stream_sha(f) == fields[11],
            "corrupt cache header or payload",
        )
    record = dict(
        layer=layer,
        unit=unit,
        layout=1,
        codebook=1,
        raw_bytes=RAW + SCALE,
        encoded_bytes=size + SCALE,
        streams=streams,
        raw_streams=raw,
        input_sha256=fields[9],
        affine_sha256=fields[10],
        payload_sha256=fields[11],
    )
    if packed is not None:
        require(len(packed) == 1 and type(packed[0]) is dict, "missing or duplicate pack output")
        check(packed[0], **record, bit_exact=True)
        for k in ("encode_us", "verify_us", "total_us"):
            require(positive(packed[0][k]), f"invalid pack {k}")
            record[k] = packed[0][k]
    record.update(reused=packed is None, bpw=8 * (size + SCALE) / (2 * RAW), raw_fraction=raw / streams)
    return stamp, record


def prepare(model, cache, layers, launch):
    records, stamps = [], {}
    for layer in layers:
        for unit in (64, 256):
            path = cache / f"down-{layer}-h{unit}.wgh"
            packed = None
            if not path.exists():
                require(not path.is_symlink(), "dangling cache link")
                packed = launch(path.stem, [TESTS / "mg_huff_pack", model, cache, layer, unit], gpu=False)
            stamps[path], r = cache_record(path, layer, unit, packed)
            if unit == 256:
                require(
                    all(r[k] == records[-1][k] for k in ("input_sha256", "affine_sha256")),
                    "source weights or scales differ across stream widths",
                )
            records.append(r)
    return records, stamps


def bind(records, ref, layers):
    require(len(records) == 2 * len(layers), "incomplete weight coverage")
    for i, layer in enumerate(layers):
        for j, unit in enumerate((64, 256)):
            entry = records[2 * i + j]
            check(
                entry,
                layer=layer,
                unit=unit,
                raw_streams=ref["steps"][f"{unit}-7"][i]["raw"],
                encoded_bytes=ref["inputs"][layer][f"h{unit}"] + SCALE,
            )


def sources():
    """Pin build inputs, generated FP32 tap, both libraries and executables."""
    metal = ROOT / "src/models/muse_glimmer/metal"
    paths = [
        Path(__file__).resolve(),
        ROOT / "Makefile",
        ROOT / "src/models/muse_glimmer/weight_codec.hpp",
        ROOT / "src/safetensors.hpp",
        ROOT / "src/json.hpp",
        ROOT / "src/metal/kernels.metallib",
        ROOT / "src/metal/deepseek_v41_kernels.metal",
        ROOT / "src/metal/exl3_kernels.metal",
    ]
    paths += [ROOT / f"src/models/{model}/metal/kernels.metal" for model in ("inkling", "qwen4", "nemochonk")]
    paths += [
        metal / p
        for p in (
            "kernels.metal",
            "tree_ops.metal",
            "tree_plan.metal",
            "tree_walk.metal",
            "int4_m3n2x8.metal",
            "int4_heads.h",
        )
    ]
    paths += [
        TESTS / ("mg_huff_" + p)
        for p in (
            "down",
            "down.metallib",
            "down.mm",
            "down.metal",
            "pack",
            "pack.cpp",
            "input.hpp",
            "oracle.py",
            "oracle.inc",
        )
    ]
    paths += [TESTS / name for name in (
        "mg_bitsplit.hpp", "mg_bitsplit_lut.hpp", "mg_bitsplit_down.metal", "mg_bitsplit_down.metallib"
    )]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def telemetry():
    def read(*args):
        try:
            return subprocess.check_output(args, text=True, timeout=4, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    thermal = read(
        "/usr/bin/osascript",
        "-l",
        "JavaScript",
        "-e",
        'ObjC.import("Foundation"); $.NSProcessInfo.processInfo.thermalState',
    )
    return {
        "loadavg": os.getloadavg(),
        "swap": read("/usr/sbin/sysctl", "-n", "vm.swapusage"),
        "pressure": read("/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"),
        "thermal_state": thermal if thermal in ("0", "1", "2", "3") else None,
    }


@contextlib.contextmanager
def exclusive():
    # Share the server benchmark's advisory lock, including across --out paths.
    path = Path(tempfile.gettempdir()) / f"warpgrid-mg-{os.getuid()}.lock"
    with os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def check_idle():
    commands = subprocess.check_output(["/bin/ps", "-ax", "-o", "comm="], text=True)
    for command in commands.splitlines():
        name = Path(command.strip()).name
        require(
            name
            not in (
                "warpgrid",
                "mg_server_probe",
                "mg_projection",
                "test_metal_kernels",
                "mg_huff_down",
                "mg_huff_pack",
                "mg_g4_mlp",
            )
            and not name.startswith("warpgrid_"),
            "another WarpGrid process is running",
        )


VALIDATION = {"off": {}, "api": {"MTL_DEBUG_LAYER": "1"}, "shader": {"MTL_SHADER_VALIDATION": "1"}}


def validate_stderr(text, mode):
    detected = {k for k, s in (("api", "API"), ("shader", "GPU")) if f"Metal {s} Validation Enabled" in text}
    require(detected == (set() if mode == "off" else {mode}), "unexpected Metal validation setting")
    require(
        not re.search(r"\b(error|fail|failure|failed|fault)\b|commandbuffererror|out.of.bounds", text, re.I),
        "Metal diagnostics reported a failure",
    )


def launch(out, label, command, validation, gpu=True):
    if gpu:
        check_idle()
    env = {k: os.environ[k] for k in MASK if k in os.environ}
    env.update(VALIDATION[validation])
    cmd = list(map(str, command))
    print(f"Running {label}", file=sys.stderr, flush=True)
    log, err = out / (label + ".jsonl"), out / (label + ".stderr")
    record = dict(label=label, command=cmd, cwd=str(ROOT), env=env, before=telemetry() if gpu else None)
    with log.open("xb") as f, err.open("xb") as e:
        record["start_ns"] = time.time_ns()
        start = time.monotonic_ns()
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=e, env=env, stdin=subprocess.DEVNULL)
        record["process_ns"] = time.monotonic_ns() - start
    record.update(
        after=telemetry() if gpu else None, exit=p.returncode, stdout_sha256=sha(log), stderr_sha256=sha(err)
    )
    with (out / "processes.jsonl").open("a") as f:
        print(json.dumps(record, sort_keys=True), file=f)
    require(p.returncode == 0, f"{label} failed, see {err.name}")
    validate_stderr(err.read_text(errors="replace"), validation)
    return rows(log)


def options(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("synth", "check", "time"):
        p = modes.add_parser(name)
        p.add_argument("--codec", choices=CODECS, default="huffman")
        p.add_argument("--out", required=True, type=Path, help="new private directory outside the repository")
        if name != "synth":
            p.add_argument("--model", type=Path, required=True, help="local INT4 safetensors directory")
            p.add_argument("--layers", choices=SETS, default="25", help="25, three (0/25/51), or all 52")
            p.add_argument("--cache", type=Path, help="preserve derived weights in a separate 0700 directory")
        if name == "time":
            p.add_argument("--pairs", type=int, default=10, help="fresh processes, use even counts >=10")
        else:
            p.add_argument("--validation", choices=VALIDATION, default="off")
    args = parser.parse_args(argv)
    if args.mode == "time" and not 1 <= args.pairs < (1 << 32):
        parser.error("invalid number of pairs")
    if args.codec != "huffman" and getattr(args, "cache", None):
        parser.error("D5 verifies original weights in memory, omit --cache")
    return args


def exercise(args, out, model, cache, hashes):
    layers = SETS[args.layers] if model else []
    count = getattr(args, "pairs", 0)
    validation = getattr(args, "validation", "off")
    d5 = args.codec != "huffman"
    lib = "mg_bitsplit_down.metallib" if d5 else "mg_huff_down.metallib"
    command = [TESTS / "mg_huff_down"]
    if d5:
        command.append("--" + args.codec)
    command.extend([ROOT / "src/metal/kernels.metallib", TESTS / lib])
    files = [ROOT / p for p in hashes]

    def stamp():
        return [(s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) for s in (p.stat() for p in files)]

    stamps = stamp()
    save(
        out / "manifest.json",
        dict(
            mode=args.mode,
            codec=args.codec,
            layers=layers,
            seed=1760,
            validation=validation,
            pairs=count,
            warm_pairs_per_process=2 if count else 0,
            source_sha256=hashes,
            build_target="make mg-bandwidth-bench",
            platform=platform.platform(),
            python=sys.version,
            env_allowlist=sorted(MASK),
            explicit_cache=bool(getattr(args, "cache", None)),
        ),
    )

    def run(label, cmd, gpu=True):
        require(stamp() == stamps, "source or binary changed")
        return launch(out, label, cmd, validation if gpu else "off", gpu)

    result = dict(
        mode=args.mode,
        codec=args.codec,
        correctness_passed=True,
        coverage_passed=True,
        quality_passed=None,
        performance_passed=None,
        promotion_eligible=False,
        scope="Metal M=1 INT4 Down microbenchmark only. No model or HTTP measurements.",
    )
    result["synth"] = synthetic(run("synth", command + ["synth"]), args.codec)
    if model:
        records, frozen = ([], {}) if d5 else prepare(model, cache, layers, run)

        def real_run(mode, pair):
            require(all(private(path, False) == s for path, s in frozen.items()), "cache changed")
            label = f"time-{pair:03d}" if mode == "time" else "check"
            return run(label, command + [mode, model, "-" if d5 else cache, args.layers, pair])

        ref = evidence(real_run("check", 0), layers, args.codec)
        if d5:
            records = list(ref["inputs"].values())
        else:
            bind(records, ref, layers)
        save(out / "weights.json", records)
        require(ref["device"] == result["synth"]["device"], "device changed")
        result["check"] = ref
        if count:
            samples, restores = [], []
            for i in range(count):
                pairs, restore = measurements(real_run("time", i), ref, layers, i, args.codec)
                samples.append(pairs)
                restores.append(restore)
            result.update(
                restore_us=restores,
                variants=summarize(samples, args.codec),
                bootstrap_draws=DRAWS,
                ratio="raw/candidate. Geometric mean and two-sided paired 95% interval.",
                p95="candidate p95 / raw p95. Nearest rank over process batch averages.",
                screen="D only on rotating layers. Balanced >=10 pairs. One-sided upper95 D/A <1 for GPU and wall.",
            )
            if args.codec == "d5-bytes":
                result["matched"] = summarize_matched(samples)
        require(all(private(path, False) == s for path, s in frozen.items()), "cache changed")
    require(stamp() == stamps and sources() == hashes, "source or binary changed")
    return result


def main(argv=None):
    args = options(argv)
    model = args.model.expanduser().resolve(strict=True) if hasattr(args, "model") else None
    require(model is None or model.is_dir(), "model directory required")
    out = external(args.out, model)
    keep = external(args.cache, model) if getattr(args, "cache", None) else None
    if keep:
        require(keep not in (out, *out.parents) and out not in keep.parents, "choose distinct cache and output")
    old = os.umask(0o077)
    try:
        with exclusive(), contextlib.ExitStack() as stack:
            out.mkdir(mode=0o700, parents=True)
            try:
                cache = keep
                if model and cache is None and args.codec == "huffman":
                    cache = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=out, prefix="weights-")))
                if cache:
                    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
                    private(cache, True)
                result = exercise(args, out, model, cache, sources())
                stack.close()  # Remove temporary weights before publishing success.
                result["processes_sha256"] = sha(out / "processes.jsonl")
                result["manifest_sha256"] = sha(out / "manifest.json")
                if model:
                    result["weights_sha256"] = sha(out / "weights.json")
                save(out / "report.json", result)
            except BaseException as exc:
                save(out / "failure.json", {"error": str(exc), "promotion_eligible": False})
                raise
        print(out / "report.json")
    finally:
        os.umask(old)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as e:
        sys.exit(f"Benchmark failed: {e}")
