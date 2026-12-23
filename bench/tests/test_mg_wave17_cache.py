"""CPU-only checks for the Wave 17 partial-prefix driver, no model or server."""
from contextlib import contextmanager
import io
import json
import queue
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
        self.assertEqual(cache.options(["--model", ".", "--plan", "--smoke"]).cold_cases, ())


class Oracle(unittest.TestCase):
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

    def exercise(self, *, wrong_input=False, nan=False, mismatch=False, cold=True, smoke=False):
        args = SimpleNamespace(timeout=1, smoke=smoke, dflash2=None, strict_logits=False,
                               cold_cases=("delete8192",) if cold else ())
        turns = trial("delete8192")
        sessions = []
        output = []

        @contextmanager
        def server(_, slots):
            self.assertEqual(slots, 1)
            sessions.append(SimpleNamespace(events=queue.Queue(), number=0))
            yield len(sessions), sessions[-1].events

        def http(port, timeout, body=None):
            session = sessions[port-1]
            if body is None:
                return session.state
            session.number += 1
            i = session.number
            turn = turns[i-1] if port == 1 else turns[1]
            self.assertEqual(body, turn.body)
            n = len(turn.ids)
            hit = 4096 if i == 2 and not smoke else 0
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
                logits_hash = ("c" if port == 2 else "d")*64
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
            failures = cache.run_case(args, "delete8192", turns, GEO, output.append)
        self.assertEqual(len(sessions), 2 if cold else 1)
        self.assertNotIn("sensitive", json.dumps(output))
        self.assertNotIn("const int answer", json.dumps(output))
        return failures, output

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


if __name__ == "__main__":
    unittest.main()
