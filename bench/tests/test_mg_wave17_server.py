"""Exercise the actual client and process lifecycle with a CPU-only local stand-in."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import mg_wave17 as report
from tools import mg_wave17_server as server


class TestWave17Server(unittest.TestCase):
    def test_thermal_status_on_quiet_and_throttled_hosts(self):
        with patch.object(server.platform, "system", return_value="Darwin"), \
             patch.object(server.subprocess, "check_output") as read:
            read.return_value = "CPU_Speed_Limit = 75"
            self.assertEqual(server.thermal(), {"CPU_Speed_Limit": "75"})
            read.assert_called_once()
            for quiet in ("Note: No thermal warning level has been recorded", FileNotFoundError()):
                read.side_effect = [quiet, "0\n"]
                self.assertEqual(server.thermal(), {"thermal_state": "0"})
                self.assertEqual(read.call_args.args[0][:3], ["/usr/bin/osascript", "-l", "JavaScript"])
            for missing in (OSError(), "undefined", "4", "-1", "0\nExtra"):
                read.side_effect = ["", missing]
                self.assertIsNone(server.thermal())
        with patch.object(server.platform, "system", return_value="Linux"), \
             patch.object(server.subprocess, "check_output") as read:
            self.assertIsNone(server.thermal())
            read.assert_not_called()

    def test_cases_and_alternating_order(self):
        lengths = [len(server.synthetic(c)) for c in ("copy", "2k", "4k", "8k", "16k", "23k", "32k")]
        self.assertEqual(sorted(set(lengths)), lengths)
        self.assertEqual(len({server.synthetic(k) for k in ("short", "copy", "ja", "story")}), 4)
        runs = list(server.plan(["a", "b", "c"], ["short"], 6, 2))
        self.assertEqual(sum(r["phase"] == "warmup" for r in runs), 6)
        measured = [r for r in runs if r["phase"] == "measure"]
        orders = [[r["variant"] for r in measured if r["pair_id"] == p] for p in range(6)]
        for p in (0, 2, 4):
            self.assertEqual(orders[p], orders[p+1][::-1])
        for place in zip(*orders):
            self.assertCountEqual(place, list("abc")*2)

    def test_stream_timing_and_channel_boundaries(self):
        def parse(parts, done=True):
            events = [dict(choices=[dict(delta=d, finish_reason=None)]) for d in parts]
            events.append(dict(choices=[dict(delta={}, finish_reason="stop")],
                               usage=dict(prompt_tokens=8, completion_tokens=2, total_tokens=10,
                                          prompt_tokens_details=dict(cached_tokens=0))))
            data = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
            if done:
                data += b"data: [DONE]\n"
            return server.read_stream(io.BytesIO(), io.BytesIO(data), time.perf_counter())[0]
        thought = parse([dict(reasoning="abc")])
        self.assertFalse(thought["visible"])
        self.assertIsNone(thought["ttft_ms"])
        full = parse([dict(reasoning="a"), dict(content="bc")])
        split = parse([dict(reasoning_content="a"), dict(content="b"), dict(content="c")])
        self.assertEqual(full["content_sha256"], split["content_sha256"])
        self.assertNotEqual(full["content_sha256"], thought["content_sha256"])
        self.assertTrue(parse([dict(tool_calls=[dict(index=0)])])["visible"])
        with self.assertRaises(ValueError):
            parse([dict(content="x")], done=False)

    def test_width_trace_and_tail(self):
        cfg = dict(policy="fixed", legacy=False, requested_k=15)
        args = SimpleNamespace(tokens=19, context=128, concurrency=1, require_token_ids=False)
        start = ["[warpgrid] MuseGlimmer DFlash2 loaded: 5 layers, draft_k=15",
                 "[mg-width] requested=15 selected=15 configured=15 limit=none block=16 scratch_rows=16 source=df2"]
        valid = start + [
            "[mg-round] req=1 slot=0 i=0 pos=80 remaining=18 planned=15 actual=15 verified=15 rows=16 "
            "accepted=15 committed=16 source=chained limit=none end=none",
            "[mg-round] req=1 slot=0 i=1 pos=96 remaining=2 planned=15 actual=1 verified=1 rows=2 "
            "accepted=1 committed=2 source=chained limit=budget end=length"]
        delta = dict(steps=2, drafted=16, accepted=16)
        def run(lines):
            row = dict(req=1, prompt_tokens=80, completion_tokens=19, finish_reason="length")
            server.join([row], delta, cfg, server.parse_lines(lines, cfg), args)
            return row
        row = run(valid)
        self.assertEqual(row["first_verify_rows"], 16)
        self.assertEqual(row["shorten_reasons"], {"budget": 1})
        self.assertEqual(row["committed"], 18)
        for field, bad in (("rows=2", "rows=1"), ("req=1", "req=2"), ("limit=budget", "limit=none"),
                           ("limit=budget", "limit=adaptive"), ("end=length", "end=eos"),
                           ("i=1", "i=2"), ("pos=96", "pos=95"), ("accepted=1", "accepted=0")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                run(valid[:-1] + [valid[-1].replace(field, bad)])
        for invalid in (valid[:-1], valid[1:], valid + valid, [valid[0], valid[1].replace("configured=15", "configured=7")]):
            with self.assertRaises(ValueError):
                run(invalid)
        args.require_token_ids = True
        with self.assertRaisesRegex(ValueError, "missing ID"):
            run(valid)

    def run_cli(self, *extra, expected=0):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "config.json").write_text("{}")
        (root / "input.txt").write_text("Private prompt must never appear in a log")
        for name in ("probe", "legacy", "missing"):
            path = root / name
            path.write_text(f"#!{sys.executable}\n" + FAKE)
            path.chmod(0o700)
        args = ["--binary", str(root / "probe"), "--model", str(root), "--assistant", str(root),
                "--out", str(root / "output"), "--tokens", "17", "--timeout", "5"]
        stream = io.StringIO()
        with patch.object(server, "check_idle"), patch.object(server, "thermal", return_value=None), \
                patch.object(server, "exclusive", tempfile.TemporaryDirectory), redirect_stdout(stream):
            status = server.main(args + [s.replace("$TMP", str(root)) for s in extra])
        self.assertEqual(status, expected, stream.getvalue())
        out = root / "output"
        for item in out.iterdir():
            self.assertNotIn("Private prompt", item.read_text())
            self.assertNotIn("secret_raw_ids", item.read_text())
        return out, list(report.records([out / "trials.jsonl"]))

    def test_cold_probe_legacy_cap_and_scalar(self):
        out, rows = self.run_cli("--variants", "C:15", "plain:plain", "B:15:unverified",
                                 "--binary-for", "B=$TMP/legacy", "--prompt-file", "$TMP/input.txt",
                                 "--require-token-ids")
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["first_verify_rows"], 16)
        self.assertEqual(rows[1]["steps"], 0)
        self.assertEqual(rows[2]["configured_k"], 7)
        self.assertIsNone(rows[2]["widths"])
        self.assertIsNone(rows[2]["output_sha256"])
        self.assertEqual(len((out / "rounds.jsonl").read_text().splitlines()), 1)
        summary, = report.analyze(rows, "plain")["cases"].values()
        self.assertTrue(summary["comparisons"]["C"]["id_parity"])
        self.assertIn("unverified_width", summary["comparisons"]["B"]["reasons"])

    def test_warm_multilane(self):
        for n in (2, 4):
            with self.subTest(n=n):
                _, rows = self.run_cli("--variants", "C:7", "--cache", "warm", "--concurrency", str(n),
                                       "--warmup", "1", "--cases", "copy")
                self.assertEqual(len(rows), n*2)
                self.assertEqual([r["req"] for r in rows], list(range(n+1, 2*n+1))*2)
                self.assertTrue(all(r["warm_parity"] and r["cached_tokens"] == 64 for r in rows))
                cell, = report.analyze(rows)["cases"].values()
                self.assertEqual(cell["variants"]["C"]["warmup_requests"], n)
                self.assertGreater(cell["variants"]["C"]["batch_output_tps"], 0)

    def test_broken_probe_and_next_variant(self):
        out, rows = self.run_cli("--variants", "bad:7", "good:15", "--require-token-ids",
                                 "--binary-for", "bad=$TMP/missing", expected=2)
        self.assertEqual([r["variant"] for r in rows], ["good"])
        self.assertIn("missing ID", (out / "errors.jsonl").read_text())


FAKE = r"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json, os, signal, sys, threading, time
def arg(k):
    return sys.argv[sys.argv.index(k)+1]
legacy = Path(sys.argv[0]).name == 'legacy'
probe = Path(sys.argv[0]).name == 'probe'
df2 = '--dflash2' in sys.argv
slots = int(arg('--max-slots'))
assert arg('--host') == '127.0.0.1' and os.environ['WARPGRID_MG_WIDTH_TRACE'] == '1'
k = min(int(arg('--draft-k')), 7 if legacy else 15) if df2 else 0
if df2:
    print(f'[warpgrid] MuseGlimmer DFlash2 loaded: 5 layers, draft_k={k}', file=sys.stderr)
if not legacy:
    requested = arg('--draft-k') if df2 else 'omitted'
    print(f'[mg-width] requested={requested} selected={k} configured={k} limit=none block=16 scratch_rows=16 '
          f'source={"df2" if df2 else "plain"}', file=sys.stderr)
requests = dict(total=0, active=0, pending=0, error=0, cancelled=0)
spec = dict(steps=0, drafted=0, accepted=0)
recent = []
status = dict(max_slots=slots, max_seq_len=int(arg('--max-seq-len')), dflash2_enabled=df2, backend='metal',
              recent_requests=recent, speculative=spec, requests=requests, slots=[dict(active=False)])
lock = threading.Lock()
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        with lock:
            self.wfile.write(json.dumps(status).encode())
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert body['stream'] and body['temperature'] == 0 and body['max_tokens'] == 17
        print('secret_raw_ids 175 201', body['messages'][0]['content'][:32], file=sys.stderr)
        with lock:
            requests['total'] += 1
            requests['active'] += 1
            req = requests['total']
        self.send_response(200)
        self.send_header('Content-Type','text/event-stream')
        self.end_headers()
        time.sleep(0.045)
        cached = 64 if req > slots else 0
        with lock:
            if k:
                for i in range(16//(k+1)):
                    pos=128+i*(k+1)
                    rem=144-pos
                    if not legacy:
                        print(f'[mg-round] req={req} slot={(req-1)%slots} i={i} pos={pos} remaining={rem} planned={k} '
                              f'actual={k} verified={k} rows={k+1} accepted={k} committed={k+1} source=chained '
                              f'limit=none end={"length" if rem==k+1 else "none"}', file=sys.stderr)
                    spec['steps'] += 1
                    spec['accepted'] += k
                    spec['drafted'] += k
            if probe:
                print(f'[mg-ids] req={req} prompt_count=128 prompt_sha256={"a"*64} count=17 sha256={"b"*64}',
                      file=sys.stderr)
            recent.insert(0, dict(req_id=f'req-{req}', finish_reason='length', prompt_tokens=128, completion_tokens=17,
                                  cached_tokens=cached, error='', cancelled=False, ttft_ms=2, total_ms=20))
            requests['active'] -= 1
        data = dict(choices=[dict(delta=dict(content='response'),finish_reason=None)])
        end = dict(choices=[dict(delta={},finish_reason='length')],
                   usage=dict(prompt_tokens=128,completion_tokens=17,total_tokens=145,
                              prompt_tokens_details=dict(cached_tokens=cached)))
        self.wfile.write(('data: '+json.dumps(data)+'\n\ndata: '+json.dumps(end)+'\n\ndata: [DONE]\n\n').encode())
signal.signal(signal.SIGTERM,lambda *_: sys.exit(0))
with ThreadingHTTPServer(('127.0.0.1',int(arg('--port'))),Handler) as app:
    app.serve_forever()
"""
