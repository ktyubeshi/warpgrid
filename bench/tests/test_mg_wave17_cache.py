"""CPU-only checks for the Wave 17 partial-prefix driver, no model or server."""
from contextlib import contextmanager, redirect_stderr
import hashlib
import io
import json
import os
import queue
import struct
from types import SimpleNamespace
import unittest
from unittest import mock

from tools import mg_wave17_cache as cache


def encode(body):
    # Stand-in for the exact template, including a three-token chat trailer.
    ids = [11] * 140
    for message in body["messages"]:
        if "reasoning_content" in message:
            ids += [3, 4, 5, 6, 7]
        ids += [1, 2 if message["role"] == "user" else 4, 5]
        ids += [100 + sum(map(ord, word)) for word in message["content"].split()]
        ids += [6]
    return tuple(ids + [1, 4])


def trial(name):
    return cache.plan(name, encode, 10240, 16)


def diagnostic(old, turn, hit, **changes):
    count = len(old.ids) if old else 0
    c = dict(slot=0, committed=count, hwm=count, lcp=cache.common(old.ids, turn.ids) if old else 0,
             hit=hit, ds_start=max(0, count-10240) if old else -1, ds_end=count,
             source="inplace" if hit else "none", reason="ok" if hit else "cold")
    c.update(changes)
    return dict(slot=0, cached=hit, cache=c, generated=1, spec_steps=0)


GEO = cache.Geometry(2048, 10240, 2048, 10240)
TILED = cache.Geometry(2048, 10240, 2048, 10240, 2048, tiled=True)


class Cases(unittest.TestCase):
    def test_inputs(self):
        for name in cache.CASES:
            with self.subTest(name=name):
                seed, *rest = trial(name)
                self.assertEqual(seed.body["max_tokens"], 64 if name == "hwm" else 1)
                self.assertEqual(rest[-1].body["max_tokens"], 16)
                self.assertEqual(len(seed.digest), 64)
        for name, rewind, delta in (("rewind1", 1, 0), ("delete1", 4, 1),
                                    ("delete8191", 8191, 8188), ("delete8192", 8192, 8189),
                                    ("delete8193", 8193, 8190)):
            seed, turn = trial(name)
            self.assertEqual(len(seed.ids) - cache.common(seed.ids, turn.ids), rewind)
            if delta:
                self.assertEqual(len(seed.ids)-len(turn.ids), delta)
        self.assertEqual(len(trial("wrap-before")[0].ids), 10239)
        self.assertEqual(len(trial("wrap-after")[0].ids), 10241)

    def test_selection(self):
        args = cache.options(["--model", ".", "--plan", "--cases", "repeat,delete8192",
                              "--cold-cases", "delete8192"])
        self.assertEqual(args.cold_cases, ("delete8192",))
        with self.assertRaises(ValueError):
            cache.selection("middle", args.cases)
        with self.assertRaises(ValueError):
            cache.selection("repeat,repeat", args.cases)
        self.assertEqual(args.inplace_reuse, "aligned")
        smoke = cache.options(["--model", ".", "--plan", "--smoke"])
        self.assertEqual(smoke.cold_cases, ())
        self.assertEqual(smoke.inplace_reuse, "lcp")


class Oracle(unittest.TestCase):
    def test_whole_prompt_replay(self):
        seed, first, again = cache.plan("repeat", encode, 10240, 16, repeat_length=610, repeat_count=2)
        self.assertEqual(len(seed.ids), 610)
        self.assertEqual(first.ids, again.ids)
        geo = cache.Geometry(2048, 10240, 2048, 10240, 2048, exact=True)
        prior = dict(diagnostic(None, seed, 0), logits={"sha256": "a"*64})
        row = dict(diagnostic(seed, first, 610), prompt_count=610, req=2, logits=prior["logits"])
        part = dict(req=2, slot=0, pos=610, rows=0, prompt=610, hit=610, cut=0,
                    checkpoint=0, encoder=0)
        cache.verify_prefill(row, [part], 2048, 0, exact=True)
        cache.verify(row, first, (seed, prior), geo)
        self.assertEqual(row["selected_rewind"], 0)
        self.assertEqual(row["prefill_rows"], [])
        with self.assertRaises(ValueError):
            cache.verify(row, first, (seed, prior), GEO)
        for bad in (dict(row, logits={"sha256": "b"*64}), dict(row, prefill_rows=[1]),
                    dict(row, cache=dict(row["cache"], ds_end=609)),
                    dict(row, cache=dict(row["cache"], ds_start=1))):
            with self.assertRaises(ValueError):
                cache.verify(bad, first, (seed, prior), geo)
        altered = cache.Turn(first.body, first.ids[:-1] + (99,))
        with self.assertRaises(ValueError):
            cache.verify(row, altered, (seed, prior), geo)
        for parts in ([], [part, part], [dict(part, rows=1)], [dict(part, pos=609)]):
            with self.assertRaises(ValueError):
                cache.verify_prefill(row, parts, 2048, 0, exact=True)

    def test_exact_options(self):
        base = ["--model", ".", "--binary", "./probe", "--out", "unused", "--inplace-reuse", "exact"]
        args = cache.options(base + ["--cases", "repeat", "--repeat-count", "2", "--repeat-length", "610"])
        self.assertEqual((args.repeat_count, args.repeat_length), (2, 610))
        for bad in (["--repeat-count", "0"], ["--repeat-length", "-2"], ["--prefill-cut", "4"],
                    ["--split-cold"], ["--cases", "rewind1", "--repeat-count", "2"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cache.options(base + bad)

    def test_exact_replay_then_tile_edit(self):
        base = ["--model", ".", "--binary", "./probe", "--out", "unused", "--inplace-reuse", "exact+tiled"]
        self.assertEqual(cache.options(base).inplace_reuse, "exact+tiled")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cache.options(base + ["--split-cold"])
        geo = cache.Geometry(2048, 10240, 2048, 10240, 2048, tiled=True, exact=True)
        seed, turn = trial("wrap-after")
        prior = dict(diagnostic(None, seed, 0), logits={"sha256": "a"*64})
        repeat = dict(diagnostic(seed, seed, len(seed.ids)), logits=prior["logits"], prefill_rows=[])
        cache.verify(repeat, seed, (seed, prior), geo)
        self.assertEqual(repeat["tile_rows_reused"], 0)
        edit = dict(diagnostic(seed, turn, 9728), logits={"sha256": "b"*64})
        cache.verify(edit, turn, (seed, repeat), geo)
        self.assertEqual(edit["tile_rows_reused"], 1536)
        stale = dict(diagnostic(turn, turn, len(turn.ids)), logits=prior["logits"], prefill_rows=[])
        with self.assertRaisesRegex(ValueError, "same prompt logits"):
            cache.verify(stale, turn, (turn, edit), geo)
        cache.verify(dict(stale, logits=edit["logits"]), turn, (turn, edit), geo)

    def test_aligned_reuse_excludes_partial_and_generated_rows(self):
        seed, turn = trial("wrap-after")
        geo = cache.Geometry(GEO.window, GEO.ring, GEO.df2_window, GEO.df2_ring, 2048)
        previous = (seed, diagnostic(None, seed, 0))
        row = diagnostic(seed, turn, 8192)
        cache.verify(row, turn, previous, geo)
        self.assertEqual(row["selected_rewind"], len(seed.ids) - 8192)
        with self.assertRaisesRegex(ValueError, "prefill chunk"):
            cache.verify(diagnostic(seed, turn, 10236), turn, previous, geo)
        seed, turn = trial("rewind1")
        longer = cache.Turn(turn.body, seed.ids + turn.ids[-2:])
        with self.assertRaisesRegex(ValueError, "prefill chunk"):
            cache.verify(diagnostic(seed, longer, len(seed.ids)), longer,
                         (seed, diagnostic(None, seed, 0)), geo)

    def test_tiled_partition_and_retention(self):
        def check(name, hit, slots=1, **changes):
            seed, turn, *_ = trial(name)
            row = dict(diagnostic(seed, turn, hit, **changes), slots=slots)
            cache.verify(row, turn, (seed, diagnostic(None, seed, 0)), TILED)
            return row["tile_rows_reused"]

        for name, hit in (("wrap-after", 9728), ("wrap-before", 9728), ("end-edit", 11776),
                          ("repeat", 11776), ("return", 11776), ("strip-thought", 11776)):
            self.assertEqual(check(name, hit), 1536)
        # If the narrow suffix needs missing assistant rows, aligned replay
        # of the whole window remains a safe option.
        with self.assertRaisesRegex(ValueError, "DF2 retention"):
            check("wrap-after", 9728, ds_start=7681)
        self.assertEqual(check("wrap-after", 8192, ds_start=7681), 0)
        with self.assertRaisesRegex(ValueError, "prefill chunk"):
            check("wrap-after", 9728, slots=2)
        for name, hit in (("wrap-after", 9856), ("wrap-before", 9727), ("wrap-after", 9600),
                          ("rewind1", 11776), ("delete1", 11776)):
            with self.assertRaisesRegex(ValueError, "prefill tile"):
                check(name, hit)

    def validate(self, name, hit, **kwargs):
        seed, turn = trial(name)
        row = diagnostic(seed, turn, hit, **kwargs)
        cache.verify(row, turn, (seed, diagnostic(None, seed, 0)), GEO)
        return row

    def test_boundary(self):
        self.assertEqual(self.validate("delete8192", 4096)["physical_rewind"], 8192)
        self.assertEqual(self.validate("delete8191", 4097)["retained_from"], 2048)
        self.assertEqual(self.validate("repeat", 12287)["physical_rewind"], 1)
        self.validate("delete8193", 0, reason="swa")
        self.validate("delete8192", 0, reason="df2")
        with self.assertRaisesRegex(ValueError, "SWA"):
            self.validate("delete8193", 4095)
        with self.assertRaisesRegex(ValueError, "exceeds tokenized LCP"):
            self.validate("delete8192", 4097)
        with self.assertRaisesRegex(ValueError, "exceeds tokenized LCP"):
            self.validate("repeat", 12288)
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            self.validate("repeat", 12287, lcp=12287)

    def test_df2_interval(self):
        for bad in (dict(ds_start=-1), dict(ds_start=2049), dict(ds_start=2047),
                    dict(ds_end=4095), dict(ds_end=12289)):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "DF2"):
                self.validate("delete8192", 4096, **bad)
        seed, turn = trial("middle")
        # A long suffix rebuilds a complete DF2 window from scratch.
        self.validate("middle", cache.common(seed.ids, turn.ids), ds_start=-1, ds_end=0)

    def test_rewind_cannot_lower_high_water(self):
        seed, second, third = trial("hwm")
        old = dict(diagnostic(None, seed, 0), generated=64, spec_steps=7)
        row = diagnostic(seed, second, 10240, committed=12351, hwm=12353, ds_start=2111, ds_end=12351)
        cache.verify(row, second, (seed, old), GEO)
        hit = cache.common(second.ids, third.ids)
        self.assertLess(len(second.ids)-hit, 8192)
        with self.assertRaisesRegex(ValueError, "high water"):
            cache.verify(diagnostic(second, third, hit), third, (second, row), GEO)
        with self.assertRaisesRegex(ValueError, "SWA"):
            cache.verify(diagnostic(second, third, hit, hwm=12353), third, (second, row), GEO)
        safe = diagnostic(second, third, 0, reason="swa", hwm=12353)
        cache.verify(safe, third, (second, row), GEO)
        self.assertEqual(safe["physical_rewind"], 8258)
        with self.assertRaisesRegex(ValueError, "DF2"):
            cache.verify(diagnostic(second, second, len(second.ids)-1, hwm=12353),
                         second, (second, row), GEO)

    def test_smoke_cannot_certify_partial_hit(self):
        seed, turn = trial("delete8192")
        with self.assertRaisesRegex(ValueError, "uncertified"):
            cache.verify(dict(cached=4096), turn, (seed, dict(generated=1)), GEO)
        row = dict(cached=0)
        cache.verify(row, turn, (seed, dict(generated=1)), GEO)
        self.assertIsNone(row["physical_rewind"])



class Probe(unittest.TestCase):
    def test_http_connection_and_close(self):
        # Cover the actual transport wrapper as well as the fake sessions.
        with mock.patch.object(cache, "HTTPConnection") as constructor:
            conn = constructor.return_value
            response = io.BytesIO(b'{"requests":{"total":0}}')
            response.status = 200
            conn.getresponse.return_value = response
            self.assertEqual(cache.http(4321, 3)["requests"]["total"], 0)
            constructor.assert_called_once_with("127.0.0.1", 4321, timeout=3)
            conn.request.assert_called_once_with("GET", "/status")
            conn.close.assert_called_once()
            response.status = 503
            with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
                cache.http(4321, 3, {"model": "test"})
            self.assertEqual(conn.request.call_args.args[:2], ("POST", "/v1/chat/completions"))
            self.assertEqual(conn.close.call_count, 2)

    def test_reject_bad_or_duplicate_event(self):
        for invalid in ("[mg-ids] req=1 sha256=garbage", "[mg-cache] req=1",
                        "[mg-logits] req=2 count=100 foo=unwanted",
                        "[mg-cache] req=1 req=1"):
            with self.assertRaises(ValueError):
                cache.read_event(invalid)
        events = queue.Queue()
        events.put(("ids", dict(req=1)))
        events.put(("ids", dict(req=1)))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            cache.diagnostics(events, 1, False)

    def exercise(self, *, wrong_input=False, nan=False, mismatch=False, cold=True, smoke=False,
                 split=False, numeric=False, cut=None, wrong_shape=False, miss=False, strict=False,
                 tiled=False):
        name = "wrap-after" if tiled else "delete8191" if split else "delete8192"
        args = SimpleNamespace(timeout=1, smoke=smoke, dflash2=None, strict_logits=strict,
                               split_cold=split, numeric_logits=numeric, prefill_cut=cut, max_chunk=2048,
                               inplace_reuse="tiled" if tiled else "lcp", cold_cases=(name,) if cold else ())
        turns = trial(name)
        sessions = []
        output = []

        @contextmanager
        def server(opts, slots):
            self.assertEqual(slots, 1)
            with cache.private_logits(opts.numeric_logits) as fd:
                sessions.append(SimpleNamespace(events=queue.Queue(), number=0, fd=fd,
                                                cut=getattr(opts, "probe_cut", 0)))
                yield len(sessions), sessions[-1].events, fd
                if fd is not None:
                    self.assertEqual(os.listdir(fd), [])

        def http(port, timeout, body=None):
            session = sessions[port-1]
            if body is None:
                return session.state
            session.number += 1
            i = session.number
            turn = turns[i-1] if port == 1 else turns[1]
            self.assertEqual(body, turn.body)
            n = len(turn.ids)
            expected_hit = 9728 if tiled else 4097 if split else 4096
            hit = expected_hit if i == 2 and not smoke and not miss else 0
            status = dict(req_id=f"req-{i}", ttft_ms=5.1, total_ms=6.7, cancelled=False,
                          error="", finish_reason="length", completion_tokens=1,
                          prompt_tokens=n, cached_tokens=hit)
            session.state = dict(requests=dict(total=i), recent_requests=[status],
                                 speculative=dict(steps=0))
            lines = ["[warpgrid] unrelated sensitive text"]
            if not smoke:
                c = diagnostic(turns[0] if i == 2 else None, turn, hit)["cache"]
                fields = " ".join(f"{k}={v}" for k, v in c.items())
                prompt_hash = "a"*64 if wrong_input else turn.digest
                if split or numeric or tiled:
                    pos = hit
                    while pos < n:
                        size = min(args.max_chunk, (session.cut if pos < session.cut else n) - pos)
                        if tiled and pos == 9728 and not wrong_shape:
                            size = 512
                        observed = size + int(wrong_shape and port == 3)
                        lines.append(f"[mg-prefill] req={i} slot=0 pos={pos} rows={observed} prompt={n} "
                                     f"hit={hit} cut={session.cut} checkpoint=0 encoder=0")
                        pos += size
                logits_hash = ("c" if port == 2 else "d")*64
                if numeric:
                    raw = struct.pack("=17f", 4, 3 if port == 2 else 2, *([0] * 15))
                    private_file(session.fd, i, raw)
                    logits_hash = hashlib.sha256(raw).hexdigest()
                ids_hash = ("e" if port == 2 and mismatch else "f")*64
                lines += [f"[mg-cache] req={i} {fields}",
                          f"[mg-logits] req={i} count=17 sha256={logits_hash} finite={int(not nan)} argmax=0",
                          f"[mg-ids] req={i} prompt_count={n} prompt_sha256={prompt_hash} count=1 sha256={ids_hash}"]
            lines.append(f"[warpgrid] req slot=0 prompt={n} cached={hit} gen=1 ttft=5.1ms")
            cache.collect(io.BytesIO("\n".join(lines).encode()), session.events)
            return dict(usage=dict(prompt_tokens=n, completion_tokens=1,
                                   prompt_tokens_details=dict(cached_tokens=hit)),
                        choices=[dict(message=dict(content="sensitive text"), finish_reason="length")])

        with mock.patch.object(cache, "server", server), mock.patch.object(cache, "http", http):
            failures = cache.run_case(args, name, turns, TILED if tiled else GEO, output.append)
        self.assertEqual(len(sessions), (3 if split and not miss else 2) if cold else 1)
        self.assertNotIn("sensitive", json.dumps(output))
        self.assertNotIn("const int answer", json.dumps(output))
        return failures, output

    def test_tiled_proof_with_and_without_cut(self):
        failures, rows = self.exercise(tiled=True)
        self.assertFalse(failures)
        self.assertEqual(rows[1]["prefill_rows"], [512, 1])
        self.assertEqual(rows[1]["tile_rows_reused"], 1536)
        self.assertEqual(rows[2]["prefill_rows"], [2048] * 5 + [1])
        failures, rows = self.exercise(tiled=True, split=True, cut=9728)
        self.assertFalse(failures)
        self.assertEqual(rows[-1]["prefill_rows"], [2048] * 4 + [1536, 512, 1])
        self.assertTrue(rows[-1]["suffix_verified"])
        with self.assertRaisesRegex(ValueError, "prefill partition"):
            self.exercise(tiled=True, wrong_shape=True)

    def test_split_and_numeric(self):
        failures, rows = self.exercise(split=True, numeric=True, cut=4097)
        self.assertEqual(failures, 0)
        seed, warm, cold, split = rows
        self.assertEqual([r["stage"] for r in rows], ["seed", "warm", "cold", "split"])
        self.assertEqual(cold["prefill_rows"], [2048, 2048, 4])
        self.assertEqual(split["prefill_rows"], [2048, 2048, 1, 3])
        self.assertTrue(split["suffix_verified"])
        self.assertFalse(split["same_partition_as_cold"])
        self.assertEqual(split["cached"], 0)
        self.assertEqual(warm["cached"], split["prefill_cut"])
        self.assertEqual(split["prompt_sha256"], warm["prompt_sha256"])
        self.assertEqual(cold["logits"]["top1_top2_gap"], 1)
        self.assertEqual(split["logits"]["top1_top2_gap"], 2)
        self.assertEqual(cold["max_abs"], 1)
        self.assertEqual(cold["relative_l2"], 0.2)
        self.assertEqual(split["warm_vs_split"]["max_abs"], 0)
        self.assertTrue(split["warm_vs_split"]["logits_match"])
        self.assertTrue(split["split_vs_cold"]["ids_match"])
        self.assertFalse(split["split_vs_cold"]["logits_match"])
        self.assertEqual(split["split_vs_cold"]["relative_l2"], 0.2)
        self.assertGreater(self.exercise(split=True, strict=True)[0], 0)
        self.assertGreater(self.exercise(split=True, mismatch=True)[0], 0)
        self.assertNotIn("max_abs", self.exercise(split=True)[1][-1]["warm_vs_split"])
        self.assertEqual(self.exercise(numeric=True)[1][-1]["max_abs"], 1)

    def test_unverified_partition_fails(self):
        with self.assertRaisesRegex(ValueError, "partition"):
            self.exercise(split=True, wrong_shape=True)
        with self.assertRaisesRegex(ValueError, "observed"):
            self.exercise(split=True, cut=4096)
        self.assertEqual(self.exercise(split=True, miss=True)[1][-1]["split_skipped"], "no_cache_hit")

    def test_cold_parity_and_logits_are_independent(self):
        failures, rows = self.exercise()
        self.assertEqual(failures, 0)
        self.assertEqual([r["stage"] for r in rows], ["seed", "warm", "cold"])
        self.assertEqual(rows[1]["physical_rewind"], 8192)
        self.assertEqual(rows[1]["recomputed"], 3)
        self.assertTrue(rows[2]["ids_match"])
        self.assertFalse(rows[2]["logits_match"])
        self.assertTrue(rows[2]["argmax_match"])
        self.assertEqual(self.exercise(mismatch=True)[0], 1)

    def test_smoke_and_split(self):
        _, rows = self.exercise(smoke=True, cold=False)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[-1]["source"], "unprobed")
        self.assertEqual(len(self.exercise(cold=False)[1]), 2)

    def test_reject_invalid_probe(self):
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            self.exercise(wrong_input=True)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.exercise(nan=True)


def private_file(directory, req, raw):
    fd = os.open(f"{req}.f32", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=directory)
    with os.fdopen(fd, "wb") as f:
        f.write(raw)


class CacheProof(unittest.TestCase):
    def test_options(self):
        base = ["--model", ".", "--binary", "probe", "--out", "fresh"]
        self.assertTrue(cache.options(base + ["--prefill-cut", "3"]).split_cold)
        self.assertFalse(cache.options(base).numeric_logits)
        self.assertEqual(cache.options(base + ["--inplace-reuse", "tiled"]).inplace_reuse, "tiled")
        for extra in (["--smoke", "--numeric-logits"], ["--split-cold", "--plan"],
                      ["--smoke", "--inplace-reuse", "tiled"],
                      ["--prefill-cut", "0"], ["--numeric-logits", "--cold-cases", "none"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cache.options(base + extra)

    def test_partition_checks_and_aligned_cut(self):
        row = dict(prompt_count=9, req=1, slot=0, cached=0)
        parts = [dict(req=1, slot=0, pos=p, rows=min(4, 9-p), prompt=9, hit=0, cut=8,
                      checkpoint=0, encoder=0) for p in (0, 4, 8)]
        cache.verify_prefill(row, parts, 4, 8)
        self.assertEqual(row["prefill_rows"], [4, 4, 1])
        for bad in ([], parts[1:], list(reversed(parts)), parts + parts[-1:]):
            with self.assertRaises(ValueError):
                cache.verify_prefill(row, bad, 4, 8)
        for field in parts[0]:
            with self.assertRaises(ValueError):
                cache.verify_prefill(row, [dict(parts[0], **{field: parts[0][field]+1}), *parts[1:]], 4, 8)
        a = dict(row, generated=2, finish="length", content_sha256="a", reasoning_content_sha256="b",
                 prompt_sha256="d")
        warm = dict(a, cached=8, prefill_rows=[1], prefill_cut=0)
        cold = dict(a, prefill_cut=0)
        self.assertTrue(cache.split_comparison(warm, cold, a)["same_partition_as_cold"])
        with self.assertRaisesRegex(ValueError, "suffix"):
            cache.split_comparison(dict(warm, prefill_rows=[2]), cold, a)

    def test_private_vector_checks(self):
        self.assertIsNone(cache.errors([1], [0])["relative_l2"])
        with self.assertRaises(ValueError):
            cache.errors([1], [2, 1])
        with cache.private_logits(False) as fd:
            self.assertIsNone(fd)
        with cache.private_logits(True) as fd:
            raw = struct.pack("=2f", 1, 1)
            for data, argmax, count, digest in ((raw, 1, 2, None), (raw, 0, 3, None),
                    (raw, 0, 2, "0"*64), (struct.pack("=2f", 1, float("nan")), 0, 2, None)):
                private_file(fd, 1, data)
                row = dict(req=1, logits=dict(argmax=argmax, count=count,
                                              sha256=digest or hashlib.sha256(data).hexdigest()))
                with self.assertRaises(ValueError):
                    cache.read_logits((None, None, fd), row)
                self.assertFalse(os.listdir(fd))
            private_file(fd, 1, raw)
            row = dict(req=1, logits=dict(count=2, sha256=hashlib.sha256(raw).hexdigest(), argmax=0))
            cache.read_logits((None, None, fd), row)
            self.assertEqual(row["logits"]["top1_top2_gap"], 0)
            self.assertFalse(os.listdir(fd))


if __name__ == "__main__":
    unittest.main()
