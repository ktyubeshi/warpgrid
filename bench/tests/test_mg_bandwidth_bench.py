"""CPU-only tests for the opt-in Metal Down driver."""

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import mg_bandwidth_bench as b


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def device():
    return dict(
        type="device",
        name="Apple M3 Ultra",
        m=1,
        tg_max=32768,
        tg_threads=128,
        fc1=True,
        fc2=True,
        fc3=True,
        fc6=True,
    )


def inputs(layer, n, k, d5=False):
    size = n * k // 2
    tiles = size // 512
    base = (12 * tiles + 15) // 16 * 16
    row = dict(
        type="input",
        n=n,
        k=k,
        layer=layer,
        raw=size,
        scale_offset=n * k // 64,
        x_sha256=digest(f"x{layer}"),
        indexed=base + size,
    )
    if d5:
        del row["indexed"]
        pat = layer % 27 if n == 2 else 17
        raw = tiles if pat in (16, 20, 23) else (tiles + 1) // 2 if pat == 24 else 0
        peak = layer - 98 if layer >= 108 else 32 if pat in (21, 22) else 0
        wide = tiles if peak > 10 else 0
        return dict(
            row,
            input_sha256=digest(f"w{layer}"),
            affine_sha256=digest(f"s{layer}"),
            payload_sha256=digest(f"p{layer}"),
            d5=((tiles + 1) // 2 + 1) * 16 + raw * 512 + (tiles - raw) * 416,
            raw_tiles=raw, short=tiles - raw - wide, wide=wide, tiles=tiles, max_b=peak,
        )
    for unit in (64, 256):
        pat = layer % 19 if n == 2 else 17
        stride = 512 if pat == 16 else 464 if pat == 18 and unit == 64 else 400
        row[f"h{unit}"] = base + tiles * stride
    return row


def fixture_variants(d5):
    if d5 == "d5-bytes":
        return ("A", "D5-3", "D5-9", "D5-10", "D5-11", "D5-12", "D5-13", "D5-14", "D5-15")
    return tuple(b.D5) if d5 else b.LAYERS


def pipeline(v, audit=False):
    d5 = v.startswith("D5-")
    unit, bits, tg, local = (64, int(v[3:]), False, False) if d5 else b.SPECS[v]
    kernel = {
        "A": "mg_huff_raw_fp32" if audit else "mg_nvfp4_gemv_t1",
        "B": "mg_huff_t1",
        "C": "mg_huff_expand",
        "D": "mg_bitsplit_down" if d5 else "mg_huff_t1",
    }[v[0]]
    scratch = (unit * 64 if tg else 0) + ({7: 128, 8: 512, 10: 2048}[bits] if local else 0)
    return dict(
        type="pipeline",
        variant=v + ("-audit" if audit else ""),
        pso=kernel,
        width=32,
        tg_bytes=scratch,
        max_threads=1024,
        **({"route": bits} if d5 else {}),
    )


def run(v, label, count, repeat=1, audit=False, constant=False):
    checksum = v.startswith("C") and not audit
    gpu = 100 if v == "A" else 90
    return dict(
        type="audit" if audit else "run",
        pair=label,
        variant=v,
        waits=1,
        repeat=repeat,
        dispatches=repeat * count,
        checksum=int(checksum and not constant),
        bit_exact=None if checksum else True,
        submit_us=10,
        gpu_us=gpu,
        wall_us=gpu + 10,
    )


def image(v, row):
    unit, bits, _, _ = b.SPECS[v]
    streams = row["raw"] * 2 // unit
    pat = row["layer"] % 19 if row["n"] == 2 else 17
    raw = streams if pat == 16 else streams // 2 if pat == 18 and unit == 64 else 0
    outputs = {7: 1, 8: 2, 10: 3}[bits]
    peak = (unit + outputs - 1) // outputs if raw != streams else 0
    return dict(
        type="image",
        layer=row["layer"],
        variant=v,
        streams=streams,
        raw=raw,
        steps=peak * (streams - raw),
        used_steps_max=peak,
        group_max_sum=peak * ((streams + 31) // 32),
        words=row["raw"] // 4,
    )


def audit(data, rows, mode, first=True, constant=False, d5=False):
    for v in fixture_variants(d5):
        if not v.startswith("C"):
            if first:
                data.append(pipeline(v))
            data.append(run(v, mode, len(rows)))
        if first:
            data.append(pipeline(v, True))
        if v.startswith("C"):
            data.extend(image(v, r) for r in rows)
        data.append(run(v, mode, len(rows), audit=True))
        if v.startswith("C"):
            if first:
                data.append(pipeline(v))
            data.append(run(v, "checksum", len(rows), constant=constant))


def synth(d5=False):
    data = [device()]
    for i, k in enumerate(b.D5_SYNTH if d5 else b.SYNTH):
        row = inputs(i, 2, k, d5)
        data.append(row)
        audit(data, [row], "synth", first=i == 0, constant=i % 19 < 16, d5=d5)
    return data + [dict(type="done", mode="synth")]


def real(layers, pair=None, d5=False):
    variants = fixture_variants(d5)
    rows = [inputs(i, 6656, 19968, d5) for i in layers]
    n = len(rows)
    d = [device(), *rows, dict(type="load", layers=n, restore_us=1000)]
    if pair is None:
        audit(d, rows, "check", d5=d5)
        for i in layers:
            d.append(
                dict(
                    type="oracle", layer=i, rows=6656, sha256=digest(f"bf16-{i}"), fp32_sha256=digest(f"fp32-{i}")
                )
            )
        return d + [dict(type="done", mode="check")]
    d.extend(pipeline(v) for v in variants)
    d.append(run("A", "init", n))
    repeat = {1: 16, 3: 6, 52: 1}[n]
    for phase, step in enumerate(("warm2", "warm1", "sample")):
        for v in reversed(variants[1:]):
            for arm in b.order(v, pair, phase):
                d.append(run(arm, step + ":" + v, n, repeat))
    if d5 == "d5-bytes":
        # Deliberately skew blocks and positions to distinguish medians from means.
        for block, delay in enumerate((999, 998, 0, 2, 10, 100)):
            for slot in range(3):
                g = (pair + block + slot) % 3
                arms = ((9, 10), (11, 12), (13, 14))[g]
                if (pair + block + g) % 2:
                    arms = arms[::-1]
                for j, route in enumerate(arms + arms[::-1]):
                    r = run(f"D5-{route}", f"repack:{block}:{g}", n, repeat)
                    us = 10 * route + 10 * pair + delay + 2 * j + (20 if route == 11 else 0)
                    d.append(dict(r, gpu_us=n * repeat * us, wall_us=n * repeat * (us + 23)))
    d.extend(dict(type="timed_oracle", layer=i, rows=6656, sha256=digest(f"bf16-{i}")) for i in layers)
    return d + [dict(type="done", mode="time")]


def changed(data, kind, name=None, **updates):
    i = next(i for i, r in enumerate(data) if r["type"] == kind and (name is None or r.get("variant") == name))
    return data[:i] + [dict(data[i], **updates)] + data[i + 1 :]


class BitsplitTest(unittest.TestCase):
    def test_d5_audit_and_cases(self):
        d = synth(True)
        self.assertEqual(b.synthetic(d, True)["inputs"], 110)
        for bad in (
            changed(d, "input", d5=392),
            changed(d, "input", short=0),
            changed(d, "input", max_b=1),
            changed(d, "input", payload_sha256="0" * 64),
            changed(d, "pipeline", "D5-3", pso="mg_huff_t1"),
            changed(d, "pipeline", "D5-2", route=3),
            changed(d, "pipeline", "D5-6-audit", route=5),
            [dict(r, short=3, raw_tiles=5) if r.get("layer") == 51 else r for r in d],
            changed(d, "audit", "D5-4", bit_exact=False),
            [r for r in d if r.get("variant") != "D5-7"],
            [dict(r, max_b=12) if r.get("layer") == 109 else r for r in d],
        ):
            with self.assertRaises(ValueError):
                b.synthetic(bad, True)

    @mock.patch.object(b, "DRAWS", 25)
    def test_d5_time_and_hashes(self):
        layers = b.SETS["three"]
        audit_log = real(layers, d5=True)
        ref = b.evidence(audit_log, layers, True)
        self.assertEqual(len(ref["audit_pipelines"]), 9)
        d = real(layers, 0, True)
        for bad in (
            changed(d, "input", input_sha256=digest("other")),
            changed(d, "input", affine_sha256=digest("other")),
            changed(d, "input", payload_sha256=digest("other")),
            changed(d, "input", raw_tiles=1),
            changed(d, "pipeline", "D5-7", width=64),
            changed(d, "run", "D5-2", waits=2),
            changed(d, "timed_oracle", sha256=digest("other")),
            [r for r in d if r.get("pair") != "warm2:D5-6"],
        ):
            with self.assertRaises(ValueError):
                b.measurements(bad, ref, layers, 0, True)
        trials = [b.measurements(real(layers, i, True), ref, layers, i, True)[0] for i in range(10)]
        summary = b.summarize(trials, True)
        self.assertEqual(len(summary), 8)
        for row in summary.values():
            self.assertEqual((row["ab"], row["ba"]), (5, 5))
            self.assertIs(row["progress_to_model"], True)
        with self.assertRaises(ValueError):
            b.summarize(trials)
        with self.assertRaises(ValueError):
            b.evidence(audit_log, layers)

    def test_no_d5_cache(self):
        for codec in ("d5", "d5-bytes"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                b.options(["check", "--codec", codec, "--model", "model", "--cache", "cache", "--out", "out"])

    def test_byte_protocol(self):
        codec = "d5-bytes"
        layers = b.SETS["three"]
        ref = b.evidence(real(layers, d5=codec), layers, codec)
        self.assertEqual(tuple(ref["pipelines"]), fixture_variants(codec))
        for v in fixture_variants(codec)[1:]:
            self.assertEqual(b.order(v, 0, 2)[0], v if int(v[3:]) % 2 else "A")
        with self.assertRaises(ValueError):
            b.synthetic(synth(True), codec)
        with self.assertRaises(ValueError):
            b.evidence(changed(real(layers, d5=codec), "pipeline", "D5-15-audit", route=8), layers, codec)
        d = real(layers, 0, codec)
        pos = next(i for i, r in enumerate(d) if r.get("pair") == "repack:0:0")
        for bad in (
            changed(d, "pipeline", "D5-13", route=12),
            d[:pos] + d[pos + 72:],
            d[:pos] + d[pos + 4:pos + 8] + d[pos:pos + 4] + d[pos + 8:],
            d[:pos] + [d[pos]] + d[pos:],
            d[:pos] + [d[pos + 1], d[pos]] + d[pos + 2:],
            changed(d, "timed_oracle", sha256=digest("wrong")),
        ):
            with self.assertRaises(ValueError):
                b.measurements(bad, ref, layers, 0, codec)
        for i in (pos, pos + 71):
            for mut in (
                dict(pair="repack:0:1"), dict(waits=2), dict(repeat=1), dict(dispatches=6),
                dict(bit_exact=False), dict(gpu_us=0), dict(wall_us=float("inf")),
            ):
                with self.assertRaises(ValueError):
                    b.measurements(d[:i] + [dict(d[i], **mut)] + d[i + 1:], ref, layers, 0, codec)

    @mock.patch.object(b, "DRAWS", 25)
    def test_byte_matched(self):
        codec = "d5-bytes"
        for layers in b.SETS.values():
            ref = b.evidence(real(layers, d5=codec), layers, codec)
            trials = [b.measurements(real(layers, i, codec), ref, layers, i, codec)[0] for i in range(3)]
            groups = b.summarize_matched(trials)
            self.assertEqual(list(groups), ["8", "16", "32"])
            for size, a, c in (("8", 99, 109), ("16", 139, 129), ("32", 139, 149)):
                for key, offset in (("gpu_us", 0), ("wall_us", 23)):
                    row = groups[size][key]
                    expected = [[a + offset + i, c + offset + i] for i in (0, 10, 20)]
                    self.assertEqual(row["processes"], expected)
                    self.assertEqual([row["direct_us"], row["repack_us"]], expected[1])
                    self.assertEqual(row["direct_faster"], 3 if a < c else 0)
                    self.assertEqual(row["repack_over_direct"], b.ci([y / x for x, y in expected])[:3])
            single = b.summarize_matched(trials[:1])["8"]["gpu_us"]
            self.assertEqual(single["repack_over_direct"][1:], [None, None])
            with self.assertRaises(ValueError):
                b.summarize_matched(trials + trials[:1])


class TraceTest(unittest.TestCase):
    def test_timing_bounds(self):
        r = run("A", "sample", 1)
        b.check_command_timing(dict(r, gpu_us=111))
        b.check_command_timing(dict(r, gpu_us=0), allow_zero=True)
        for v in (111.01, 1e9, float("inf"), -1, True, None):
            with self.subTest(gpu_us=v), self.assertRaises(ValueError):
                b.check_command_timing(dict(r, gpu_us=v), allow_zero=True)
        with self.assertRaises(ValueError):
            b.check_command_timing(dict(r, gpu_us=0))

    def test_synth(self):
        data = synth()
        self.assertEqual(b.synthetic(data)["inputs"], 76)
        self.assertEqual(len(b.SPECS), 35)
        self.assertEqual(sum(v.startswith("D") for v in b.SPECS), 8)
        for bad in (
            changed(data, "run", "C64-8-direct-constant", checksum=1),
            changed(data, "image", raw=2),
            changed(data, "input", k=1024),
            data[:-1],
            data + [data[-1]],
        ):
            with self.assertRaises(ValueError):
                b.synthetic(bad)

    def test_oracle_and_coverage(self):
        d = real([25])
        r = b.evidence(d, [25])
        self.assertEqual((len(r["pipelines"]), len(r["audit_pipelines"])), (35, 35))
        self.assertEqual(r["oracle"][25]["fp32_sha256"], digest("fp32-25"))
        for bad in (
            changed(d, "device", fc1=1),
            changed(d, "input", h256=100),
            changed(d, "input", indexed=b.RAW),
            changed(d, "pipeline", "A-audit", pso="mg_huff_t1"),
            changed(d, "pipeline", "C256-10-tg-local-audit", tg_bytes=18431),
            changed(d, "pipeline", "B-direct", width=16),
            changed(d, "image", words=10),
            changed(d, "audit", "D64-8-direct-local", bit_exact=False),
            changed(d, "image", "C64-7-tg-local", steps=123),
            changed(d, "image", group_max_sum=1),
            changed(d, "run", "C64-8-direct-constant", checksum=2),
            changed(d, "oracle", fp32_sha256="0" * 64),
            changed(d, "oracle", rows=6655),
            [r for r in d if r.get("variant") != "A-audit"],
            d[:-2] + d[-1:],
        ):
            with self.assertRaises(ValueError):
                b.evidence(bad, [25])

    def test_time(self):
        layers = [0, 25, 51]
        ref = b.evidence(real(layers), layers)
        d = real(layers, 0)
        trial, load = b.measurements(d, ref, layers, 0)
        self.assertEqual((len(trial), load), (34, 1000))
        self.assertEqual(trial["D64-8-direct-constant"]["raw"]["dispatches"], 18)
        self.assertEqual(trial["B-tg"]["first"], "B-tg")
        self.assertEqual(trial["B-direct"]["first"], "A")
        for bad in (
            changed(d, "input", x_sha256=digest("other")),
            changed(d, "pipeline", max_threads=128),
            changed(d, "run", "C64-10-tg-local", checksum=0),
            changed(d, "run", "A", waits=2),
            changed(d, "run", "B-direct", repeat=1),
            changed(d, "run", "B-direct", dispatches=6),
            changed(d, "run", "A", submit_us=999),
            changed(d, "run", "A", gpu_us=1e9),
            changed(d, "run", "B-tg", gpu_us=float("nan")),
            changed(d, "timed_oracle", sha256=digest("another-reference")),
            changed(d, "timed_oracle", rows=6655),
            [r for r in d if r["type"] != "timed_oracle"],
            d[:-3] + d[-1:],
            d[:-5] + d[-3:] + d[-3:],
            d[:-3] + [d[-2], d[-3], d[-1]],
            d[:-6] + d[-4:],
            d[:-8] + d[-6:] + d[-6:],
            d[:-6] + [d[-5], d[-6]] + d[-4:],
        ):
            with self.assertRaises(ValueError):
                b.measurements(bad, ref, layers, 0)
        with self.assertRaises(ValueError):
            b.measurements(d, ref, layers, 1)

    @mock.patch.object(b, "DRAWS", 25)
    def test_process_pairs(self):
        def load(layers):
            ref = b.evidence(real(layers), layers)
            return [b.measurements(real(layers, i), ref, layers, i)[0] for i in range(10)]

        trials = load(b.SETS["three"])
        key = "D64-10-direct-constant"
        r = b.summarize(trials)
        single = load([25])
        self.assertIsNone(b.summarize(single)[key]["progress_to_model"])
        with self.assertRaises(ValueError):
            b.summarize(single[:5] + trials[5:])
        self.assertTrue(r[key]["progress_to_model"])
        self.assertIsNone(r["B-direct"]["progress_to_model"])
        self.assertEqual((r[key]["ab"], r[key]["ba"]), (5, 5))
        self.assertAlmostEqual(r[key]["gpu_us"]["raw_median"], 100 / 18)
        self.assertAlmostEqual(r[key]["gpu_us"]["time_ratio_upper95"], 0.9)
        self.assertAlmostEqual(r[key]["gpu_us"]["variant_over_raw"][0], 0.9)
        self.assertIsNone(b.summarize(trials[:1])[key]["gpu_us"]["speedup_lower95"])
        self.assertIsNone(b.summarize(trials[:9])[key]["progress_to_model"])
        for t in trials:
            t[key]["candidate"].update(gpu_us=200, wall_us=220)
        slow = b.summarize(trials)[key]
        self.assertFalse(slow["progress_to_model"])
        self.assertEqual(slow["wall_us"]["p95_time_ratio"], 2)
        with self.assertRaises(ValueError):
            b.summarize(trials[:8] + trials[:2])

    def test_bootstrap(self):
        point, low, high, one_low, one_high = b.ci([0.8, 1, 1.25, 1, 1])
        self.assertAlmostEqual(point, 1)
        self.assertLess(low, one_low)
        self.assertLess(one_low, 1)
        self.assertGreater(high, one_high)
        self.assertGreater(one_high, 1)
        self.assertEqual(b.p95(list(range(1, 21))), 19)


class DriverTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # The CLI resolves ROOT and --model before checking any destinations.
        # macOS may put TMPDIR under /var, a symlink to /private/var.
        self.dir = Path(tmp.name).resolve(strict=True)
        self.model = self.dir / "model"
        self.model.mkdir()
        self.src = self.dir / "repo"
        self.src.mkdir()

    @mock.patch.object(b, "RAW", 512)
    @mock.patch.object(b, "SCALE", 16)
    def test_cache(self):
        cache = self.dir / "private"
        cache.mkdir(mode=0o700)

        def pack(label, args, gpu):
            self.assertFalse(gpu)
            _, _, folder, layer, unit = args
            payload = bytes(416)
            fp = hashlib.sha256(payload).hexdigest()
            header = f"WG-down-int4 1 1 {layer} 6656 19968 {unit} 0 416 {digest('w')} {digest('a')} {fp}\n"
            path = folder / (label + ".wgh")
            path.write_bytes(header.encode() + payload)
            path.chmod(0o600)
            return [
                dict(
                    layer=layer,
                    unit=unit,
                    raw_bytes=528,
                    encoded_bytes=432,
                    layout=1,
                    codebook=1,
                    raw_streams=0,
                    streams=1024 // unit,
                    encode_us=7,
                    verify_us=1,
                    total_us=10,
                    input_sha256=digest("w"),
                    affine_sha256=digest("a"),
                    payload_sha256=fp,
                    bit_exact=True,
                )
            ]

        records, stamps = b.prepare(self.model, cache, [25], pack)
        self.assertEqual((len(stamps), records[0]["reused"]), (2, False))
        self.assertTrue(b.prepare(self.model, cache, [25], None)[0][1]["reused"])
        path = cache / "down-25-h64.wgh"
        with self.assertRaises(ValueError):
            b.cache_record(path, 25, 256)
        path.chmod(0o644)
        with self.assertRaises(ValueError):
            b.cache_record(path, 25, 64)
        path.chmod(0o600)
        path.write_bytes(path.read_bytes()[:-1] + b"x")
        with self.assertRaises(ValueError):
            b.cache_record(path, 25, 64)
        path.unlink()
        path.symlink_to(cache / "down-25-h256.wgh")
        with self.assertRaises(ValueError):
            b.private(path, False)

    def test_paths_and_options(self):
        with mock.patch.object(b, "ROOT", self.src):
            (self.dir / "alias").symlink_to(self.src)
            (self.dir / "model-alias").symlink_to(self.model)
            for p in (
                self.src / "tmp",
                self.dir / "alias" / "cache",
                self.model / "out",
                self.dir / "model-alias" / "cache",
                self.model,
            ):
                with self.subTest(path=p), self.assertRaises(ValueError):
                    b.external(p, self.model)
        with contextlib.redirect_stderr(io.StringIO()):
            for extra in (["--validation", "api"], ["--pairs", "0"]):
                with self.assertRaises(SystemExit):
                    b.options(["time", "--model", "m", "--out", "o"] + extra)
        with self.assertRaises(ValueError):
            b.unique([("k", 1), ("k", 2)])

    def test_process(self):
        def launch(cmd, **kw):
            self.assertEqual(kw["env"], {"PATH": "test", "MTL_DEBUG_LAYER": "1"})
            kw["stdout"].write(b'{"synthetic":1}\n')
            kw["stderr"].write(b"Metal API Validation Enabled\n")
            return mock.Mock(returncode=0)

        with (
            mock.patch.dict(
                b.os.environ, {"PATH": "test", "MTL_SHADER_VALIDATION": "1", "WARPGRID_MG_EXTRA": "1"}, clear=True
            ),
            mock.patch.object(b, "telemetry", return_value={}),
            mock.patch.object(b, "check_idle"),
            mock.patch.object(b.subprocess, "run", side_effect=launch),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(b.launch(self.dir, "synth", ["fake"], "api"), [{"synthetic": 1}])
        (log,) = b.rows(self.dir / "processes.jsonl")
        self.assertEqual(log["stdout_sha256"], b.sha(self.dir / "synth.jsonl"))
        b.validate_stderr("Metal GPU Validation Enabled", "shader")
        for text, mode in (
            ("", "api"),
            ("Metal API Validation Enabled", "off"),
            ("Metal GPU Validation Enabled\nshader error", "shader"),
        ):
            with self.assertRaises(ValueError):
                b.validate_stderr(text, mode)

    @mock.patch.object(b, "exclusive", contextlib.nullcontext)
    @mock.patch.object(b, "sources", return_value={})
    @mock.patch.object(b, "DRAWS", 20)
    def test_d5_cli(self, _sources):
        for codec in ("d5", "d5-bytes"):
            labels = []

            def fake_launch(out, label, cmd, validation, gpu):
                labels.append(label)
                self.assertEqual(cmd[:2], [b.TESTS / "mg_huff_down", "--" + codec])
                self.assertEqual(
                    cmd[2:4], [b.ROOT / "src/metal/kernels.metallib", b.TESTS / "mg_bitsplit_down.metallib"]
                )
                (out / "processes.jsonl").touch()
                if label == "synth":
                    return synth(codec)
                self.assertEqual(cmd[-3], "-")
                return real([25], None if label == "check" else cmd[-1], codec)

            out = self.dir / codec
            with (
                mock.patch.object(b, "ROOT", self.src),
                mock.patch.object(b, "launch", fake_launch),
                mock.patch.object(b, "prepare", side_effect=AssertionError("unexpected cache")),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                b.main(["time", "--codec", codec, "--model", str(self.model), "--pairs", "2", "--out", str(out)])
            self.assertEqual(labels, ["synth", "check", "time-000", "time-001"])
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(set(report["variants"]), set(fixture_variants(codec)[1:]))
            self.assertEqual("matched" in report, codec == "d5-bytes")

    @mock.patch.object(b, "exclusive", contextlib.nullcontext)
    @mock.patch.object(b, "sources", return_value={})
    @mock.patch.object(b, "DRAWS", 20)
    def test_cli_and_cleanup(self, _sources):
        labels = []

        def fake_prepare(model, cache, layers, launch):
            self.assertTrue(cache.is_dir())
            (cache / "stub.wgh").write_bytes(b"private")
            return [
                dict(layer=25, unit=u, raw_streams=0, encoded_bytes=inputs(25, 6656, 19968)[f"h{u}"] + b.SCALE)
                for u in (64, 256)
            ], {}

        def fake_launch(out, label, cmd, validation, gpu):
            labels.append(label)
            self.assertEqual(validation, "off")
            with (out / "processes.jsonl").open("a") as f:
                print(json.dumps(dict(label=label)), file=f)
            if label == "synth":
                return synth()
            if label == "check":
                return real([25])
            return real([25], cmd[-1])

        with (
            mock.patch.object(b, "ROOT", self.src),
            mock.patch.object(b, "prepare", fake_prepare),
            mock.patch.object(b, "launch", fake_launch),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            args = ["time", "--model", str(self.model), "--pairs", "2", "--out"]
            out = self.dir / "results"
            b.main(args + [str(out)])
            self.assertEqual(labels, ["synth", "check", "time-000", "time-001"])
            report = json.loads((out / "report.json").read_text())
            self.assertTrue(report["correctness_passed"] and report["coverage_passed"])
            self.assertFalse(report["promotion_eligible"])
            self.assertIsNone(report["quality_passed"])
            self.assertIsNone(report["performance_passed"])
            self.assertFalse(list(out.rglob("*.wgh")))
            with self.assertRaises(FileExistsError):
                b.main(args + [str(out)])
            with mock.patch.object(b, "bind", side_effect=ValueError("cache drift")):
                out = self.dir / "failed"
                with self.assertRaises(ValueError):
                    b.main(args + [str(out)])
                self.assertEqual(labels[-1], "check")
                self.assertTrue((out / "failure.json").exists())
                self.assertFalse((out / "report.json").exists())
                self.assertFalse(list(out.rglob("*.wgh")))


if __name__ == "__main__":
    unittest.main()
