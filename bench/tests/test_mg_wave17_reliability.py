"""CPU-only loopback tests with real stream disconnects and a fake server process."""
from contextlib import nullcontext, redirect_stdout
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import shlex
import signal
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch


def serve():
    """Exercise the driver's real process and HTTP lifecycle without loading weights."""
    def arg(name):
        return sys.argv[sys.argv.index("--" + name) + 1]
    def log(line):
        print(line, file=sys.stderr, flush=True)
    def digest(text):
        return hashlib.sha256(text.encode()).hexdigest()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    assert arg("host") == "127.0.0.1"
    k = int(arg("draft-k")) if "--draft-k" in sys.argv else 0
    slots = int(arg("max-slots"))
    fault = os.environ.get("RELIABILITY_FAULT")
    elastic = os.environ.get("WARPGRID_MG_SPEC_POLICY") == "elastic"
    if k:
        log(f"[warpgrid] MuseGlimmer DFlash2 loaded: draft_k={k}")
    log(f"[mg-width] requested={k or 'omitted'} selected={k} configured={k} limit=none "
        f"block=16 scratch_rows=16 source={'df2' if k else 'plain'}")
    if elastic:
        log(f"[mg-elastic-startup] configured={k} slots={slots}")
    log("SECRET_SENTINEL")
    live, recent = {}, []
    mutex, resumed = threading.Lock(), threading.Event()
    counts = dict(steps=0, drafted=0, accepted=0)
    seq, victim = 0, False

    class HTTP(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            assert self.path == "/status"
            with mutex:
                cancelled = sum(r["cancelled"] for r in recent)
                if len(live) == slots and cancelled:
                    resumed.set()
                requests = dict(cancelled=cancelled, error=0, active=len(live), pending=0, total=len(recent))
                active = [dict(slot_id=s, generated=live.get(s, 0), active=s in live) for s in range(slots)]
                data = json.dumps(dict(slots=active, backend="metal", max_slots=slots, requests=requests,
                                       dflash2_enabled=bool(k), max_seq_len=int(arg("max-seq-len")),
                                       recent_requests=recent, speculative=counts)).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            nonlocal seq, victim
            assert self.path == "/v1/chat/completions"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text, budget = body["messages"][0]["content"], body["max_tokens"]
            mode = "quartz_" in text
            with mutex:
                seq += 1
                n = seq
                victim |= mode
                slot = next(i for i in range(slots) if i not in live)
                live[slot] = 2
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()

            def emit(delta, end=None, **kwargs):
                choice = dict(index=0, delta=delta, finish_reason=end)
                self.wfile.write(b"data: " + json.dumps(dict(choices=[choice], **kwargs)).encode() + b"\n\n")
            cancelled = False
            if mode:
                try:
                    for g in range(1, budget+1):
                        with mutex:
                            live[slot] = g
                        emit(dict(content="quartz_"))
                        time.sleep(.003)
                except (BrokenPipeError, ConnectionResetError):
                    cancelled = True
                end = "cancelled" if cancelled else "length"
                output = "truncated"
            else:
                if victim:
                    assert resumed.wait(3)
                else:
                    time.sleep(.085)
                if "tools" in body:
                    name = "Melbourne" if "Melbourne" in text else "Oslo"
                    output = json.dumps({"location": name})
                    func = dict(name="get_weather", arguments=output)
                    call = dict(index=0, type="function", id=f"call-{n}", function=func)
                    emit(dict(tool_calls=[call]))
                    end, g = "tool_calls", 24
                elif "Pick one" in text:
                    choice = "blue" if body.get("seed", 0) % 2 else "red"
                    output = json.dumps({"color": choice})
                    emit(dict(content=output))
                    end, g = "stop", 7
                else:
                    output = text.split("BEGIN\n")[1].split("\n")[0]
                    emit(dict(content=output))
                    end, g = "length", budget
                emit({}, end, usage=dict(prompt_tokens=128, completion_tokens=g, total_tokens=128+g,
                                         prompt_tokens_details=dict(cached_tokens=0)))
                self.wfile.write(b"data: [DONE]\n\n")
            with mutex:
                old = int(fault == "stale" and victim and n == slots + 1)
                log(f"[mg-cache] req={n} slot={slot} committed={old} hwm=0 lcp=0 hit=0 ds_start=-1 "
                    "ds_end=0 source=none reason=cold")
                log(f"[mg-logits] req={n} count=100 sha256={digest(text)} finite=1 argmax=4")
                if k:
                    width = min(k, 2)
                    source = "sampled" if "seed" in body else ("batch" if n > 1 else "df2")
                    if fault == "unsampled":
                        source = "df2"
                    extra = f" elastic_b=1 elastic_mode=solo_adaptive elastic_k={width}" if elastic else ""
                    for i in range(1 + int(cancelled)):
                        src, limit = ("cancel", "cancel") if i else (source, "batch")
                        committed = 1 if fault == "bad_discard" else 1-i
                        log(f"[mg-round] req={n} slot={slot} i={i} pos={128+i} remaining={budget-1-i} "
                            f"planned={width} actual={width} verified={width} rows={width+1} accepted=0 "
                            f"committed={committed} source={src} limit={limit} end=none{extra}")
                    counts["steps"] += 1
                    counts["drafted"] += width
                if fault == "swapped" and victim and n == slots + 1:
                    output = "SECRET_SENTINEL"
                log(f"[mg-ids] req={n} prompt_count=128 prompt_sha256={digest(text)} count={g} sha256={digest(output)}")
                if fault != "legacy":
                    bad = int(fault == "invalid")
                    log(f"[mg-id-range] req={n} count={g} vocab=100 invalid={bad}")
                recent.append(dict(req_id=f"req-{n}", prompt_tokens=128, completion_tokens=g, finish_reason=end,
                                   cancelled=cancelled, error="", cached_tokens=0, ttft_ms=1, total_ms=100))
                del live[slot]

    ThreadingHTTPServer((arg("host"), int(arg("port"))), HTTP).serve_forever()


if __name__ == "__main__" and "--host" in sys.argv:
    serve()
    raise SystemExit


from tools import mg_wave17_reliability as driver


class TestReliability(unittest.TestCase):
    def exercise(self, *args, fault="", rc=0):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary, output = root / "standin", root / "results"
            binary.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -B "
                              f"{shlex.quote(str(Path(__file__).resolve()))} \"$@\"\n")
            binary.chmod(0o700)
            (root / "config.json").write_text("{}")
            cmd = ["--binary", str(binary), "--model", directory, "--out", str(output), "--timeout", "4", *args]
            cmd = [directory if x == "DRAFT" else x for x in cmd]
            trace = io.StringIO()
            with patch.object(driver.srv, "check_idle"), patch.object(driver.srv, "exclusive", nullcontext), \
                    patch.dict(os.environ, RELIABILITY_FAULT=fault), redirect_stdout(trace):
                code = driver.main(cmd)
            self.assertEqual(code, rc, trace.getvalue())
            self.assertEqual(list(output.iterdir()), [output / "reliability.json"])
            raw = (output / "reliability.json").read_text()
            for secret in ("SECRET_SENTINEL", "quartz", "Melbourne", "get_weather", "call-1", "const int", directory):
                self.assertNotIn(secret, raw + trace.getvalue())
            return json.loads(raw)

    def test_streams_reuse_and_seed_replay(self):
        report = self.exercise("--assistant", "DRAFT", "--k", "15", "--require-id-range", "--seeds", "2", "3")
        groups = {g["group"]: g for g in report["groups"]}
        mixed = groups["disconnect-reuse"]
        self.assertTrue(report["passed"] and report["id_range_checked"])
        self.assertEqual((mixed["active_before_cancel"], mixed["active_after_reuse"]), (2, 2))
        self.assertEqual(mixed["discarded_width"], 2)
        self.assertEqual([r["slot"] for r in mixed["rows"]], [0, 1, 0])
        self.assertEqual(groups["tool-pair"]["active_together"], 2)
        self.assertEqual(report["sampling"]["choice_counts"], [1, 1, 0, 0])
        self.assertEqual(report["sampling"]["replay_differences"], [])

    def test_optional_range_plain(self):
        report = self.exercise("--slots", "1", fault="legacy")
        self.assertFalse(report["id_range_checked"] or report["overlapping_requests"])
        self.assertIsNone(report["groups"][-1]["rows"][0]["invalid_ids"])

    def test_negative_traces_gate_sampler(self):
        for fault, error in (("legacy", "incomplete_id_range"), ("invalid", "id_range"),
                             ("stale", "stale_cache"), ("swapped", "reference_mismatch")):
            with self.subTest(fault=fault):
                report = self.exercise("--slots", "1", "--require-id-range", "--seeds", "1", "2", fault=fault, rc=1)
                self.assertEqual(report["groups"][-1]["error"], error)
                self.assertEqual(report["sampling"]["status"], "blocked")
                self.assertFalse(report["passed"])


    def test_discard_is_not_a_commit(self):
        report = self.exercise("--assistant", "DRAFT", "--k", "3", "--slots", "1", fault="bad_discard", rc=1)
        self.assertEqual(report["groups"][-1]["error"], "bad_discard")

    def test_seeded_requires_observed_sampling(self):
        report = self.exercise("--assistant", "DRAFT", "--k", "7", "--slots", "1", "--seeds", "1", "2",
                               fault="unsampled", rc=1)
        self.assertTrue(report["greedy_passed"])
        self.assertEqual(report["groups"][-1]["error"], "unobserved_sampled_route")
        self.assertEqual(report["sampling"]["observed"], 0)
        self.assertEqual(report["sampling"]["status"], "failed")

    @staticmethod
    def stream(deltas, finish="tool_calls", **kwargs):
        def frame(delta, stop=None, **extra):
            choice = dict(index=0, delta=delta, finish_reason=stop)
            return b"data: " + json.dumps(dict(choices=[choice], **extra)).encode() + b"\n\n"
        usage = dict(prompt_tokens=4, completion_tokens=3, total_tokens=7, prompt_tokens_details=dict(cached_tokens=0))
        return b"".join(frame(d) for d in deltas) + frame({}, finish, usage=usage, **kwargs) + b"data: [DONE]\n\n"

    def test_tool_fragments_and_misrouting(self):
        start = dict(tool_calls=[dict(index=0, id="call01", type="function",
                                      function=dict(name="get_weather", arguments='{"location":"'))])
        end = dict(tool_calls=[dict(index=0, function=dict(arguments='Oslo"}'))])
        raw = self.stream([start, end])
        self.assertIsNotNone(driver.inspect("Oslo", raw)["tool_sha256"])
        with self.assertRaisesRegex(driver.Failure, "tool_arguments"):
            driver.inspect("Melbourne", raw)
        with self.assertRaisesRegex(driver.Failure, "foreign_tool_content"):
            driver.inspect("Oslo", self.stream([dict(content="cobalt_"), start, end]))
        with self.assertRaises(ValueError):
            driver.inspect("Oslo", self.stream([start, start, end]))
        with self.assertRaises(ValueError):
            driver.inspect("Oslo", raw + b"data: [DONE]\n\n")

    def test_text_requires_own_content_and_valid_frames(self):
        own = dict(content="cobalt_0")
        for parts in ([dict(reasoning="cobalt_0")], [own, dict(content="linen_4")], [dict(content="quartz_")]):
            with self.assertRaises(driver.Failure):
                driver.inspect("cobalt", self.stream(parts, "length"))
        for raw in (self.stream([own], "length", error="SECRET_SENTINEL"),
                    self.stream([dict(own, reasoning="a", reasoning_content="b")], "length"),
                    self.stream([own], "length").replace(b'"total_tokens": 7', b'"total_tokens": 9')):
            with self.assertRaises(driver.Failure):
                driver.consume("cobalt", io.BytesIO(), None, io.BytesIO(raw))

    def test_format_not_just_json_syntax(self):
        bad = ('{"color":"other"}', '{"color":"red","color":"red"}', '{"color":"red","extra":1}', '[]')
        for text in bad:
            row = driver.inspect("sample", self.stream([dict(content=text)], "stop"))
            self.assertFalse(row["format_ok"])
            self.assertIsNone(row["choice"])

    def test_status_and_greedy_identity(self):
        ref = {k: "a" for k in driver.SIGNATURE}
        for key in driver.SIGNATURE:
            self.assertEqual(driver.differences(ref, dict(ref, **{key: "b"})), [key])
        request = dict(req_id="req-1", error="", finish_reason="cancelled", completion_tokens=10,
                       cancelled=True, prompt_tokens=24, cached_tokens=0, ttft_ms=1, total_ms=5)
        for change in (dict(completion_tokens=64), dict(cancelled=False), dict(error="secret"),
                       dict(cached_tokens=1), dict(ttft_ms=float("nan"))):
            with self.assertRaises(driver.Failure):
                driver.statuses([dict(finish_reason="cancelled")], [("quartz", dict(max_tokens=64))],
                                dict(recent_requests=[dict(request, **change)]), 128)

    @unittest.skipUnless("elastic" in driver.srv.POLICIES, "requires Elastic tree")
    def test_four_slots_elastic(self):
        report = self.exercise("--slots", "4", "--policy", "elastic", "--assistant", "DRAFT", "--k", "15")
        self.assertEqual(report["policy"], "elastic")
        self.assertEqual(report["groups"][-2]["active_after_reuse"], 4)


if __name__ == "__main__":
    unittest.main()
