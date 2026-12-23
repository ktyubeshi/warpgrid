"""CPU-only checks for the sustained Elastic workload and diagnostic joins."""
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import mg_wave17_elastic as wave
from tools import mg_wave17_server as server


class TestElastic(unittest.TestCase):
    def test_opt_in(self):
        args = SimpleNamespace(variants=["x:15:elastic", "fixed:15"], binary=Path(sys.executable),
                               binary_for=[], env=[])
        cfg = server.variants(args)
        self.assertEqual(cfg["fixed"]["env"]["WARPGRID_MG_SPEC_POLICY"], "fixed")
        self.assertEqual(cfg["x"]["env"]["WARPGRID_MG_SPEC_POLICY"], "elastic")
        lines = ["[warpgrid] MuseGlimmer DFlash2 loaded: draft_k=15",
                 "[mg-width] requested=15 selected=15 configured=15 limit=none block=16 scratch_rows=16 source=df2",
                 "[mg-elastic-startup] configured=15 slots=4",
                 "[mg-round] req=1 slot=0 i=0 pos=70 remaining=10 planned=2 actual=2 verified=2 rows=3 "
                 "accepted=0 committed=1 source=batch limit=adaptive end=none "
                 "elastic_mode=batch_elastic elastic_k=2 elastic_b=4"]
        result = server.parse_lines(lines, cfg["x"])
        self.assertEqual(result[1][1][0]["elastic_batch"], 4)
        for invalid in (lines[:2] + lines[3:], lines + lines[2:3],
                        lines[:-1] + [lines[-1].replace("planned=2", "planned=3")],
                        lines[:-1] + [lines[-1].replace("elastic_k=2", "elastic_k=1")],
                        lines[:-1] + [lines[-1].replace("batch_elastic", "solo_adaptive")]):
            with self.assertRaises(ValueError):
                server.parse_lines(invalid, cfg["x"])
        with self.assertRaises(ValueError):
            server.parse_lines(lines, cfg["fixed"])

    def test_no_false_parity(self):
        row = dict(visible=True, content_sha256="a", finish_reason="length", prompt_tokens=3,
                   completion_tokens=4, prompt_sha256=None, output_sha256=None)
        self.assertIsNone(wave.parity(row, row, False)["ids_equal"])
        self.assertFalse(wave.parity(row, row, True)["ok"])
        self.assertFalse(wave.parity(row, dict(row, visible=False), False)["ok"])
        self.assertFalse(wave.parity(row, dict(row, output_sha256="b"), False)["ok"])
        row.update(prompt_sha256="c", output_sha256="b")
        self.assertTrue(wave.parity(row, row, True)["ok"])
        for key in ("content_sha256", "prompt_sha256", "output_sha256"):
            self.assertFalse(wave.parity(row, dict(row, **{key: "x"}), True)["ok"])

    def test_sustained_loopback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text("{}")
            binary = root / "probe"
            binary.write_text(f"#!{sys.executable}\n" + FAKE)
            binary.chmod(0o700)
            args = ["--binary", str(binary), "--model", tmp, "--draft", tmp, "--out", str(root / "local"),
                    "--tokens", "21", "10", "5", "5", "--require-ids", "--timeout", "8", "--poll-ms", "1"]
            stream = io.StringIO()
            with patch.object(server, "check_idle"), patch.object(server, "exclusive", tempfile.TemporaryDirectory), \
                    redirect_stdout(stream):
                code = wave.main(args)
            raw = (root / "local/wave.json").read_text()
            self.assertEqual(code, 0, stream.getvalue())
            self.assertNotIn("amber", raw)
            self.assertNotIn("PRIVATE", raw)
            data = json.loads(raw)
            self.assertTrue(data["ok"])
            self.assertEqual(len(data["isolated"]), 4)
            self.assertEqual([p["batch"] for p in data["phases"]], [1, 2, 4, 1])
            self.assertTrue(all(item["ids_equal"] for item in data["parity"]))
            for name in ("rounds", "release"):
                data[name] = {int(k): v for k, v in data[name].items()}
            for field, value in (("prefill_rows", 999), ("resumes", 0), ("fallbacks", 60), ("slot", 3)):
                bad = copy.deepcopy(data)
                bad["release"][1][field] = value
                with self.assertRaises(ValueError):
                    wave.validate_wave(bad, SimpleNamespace(min_rounds=2))
            for field in ("elastic_k", "elastic_rounds", "generated", "pos", "slot_id", "elastic_batch"):
                bad = copy.deepcopy(data)
                bad["samples"][0]["slots"][0][field] += 1
                with self.assertRaises(ValueError):
                    wave.validate_wave(bad, SimpleNamespace(min_rounds=2))


# Advance the fake decoder by exactly one round per status poll. This checks
# the actual concurrent HTTP client without assuming timing on a shared host.
FAKE = r'''
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib, json, os, signal, sys, threading
def arg(k): return int(sys.argv[sys.argv.index(k)+1])
maximum=arg('--max-slots')
assert os.environ['WARPGRID_MG_SPEC_POLICY']=='elastic'
print('[warpgrid] MuseGlimmer DFlash2 loaded: draft_k=15',file=sys.stderr)
print('[mg-width] requested=15 selected=15 configured=15 limit=none block=16 scratch_rows=16 source=df2',file=sys.stderr)
print(f'[mg-elastic-startup] configured=15 slots={maximum}',file=sys.stderr)
lock, live, recent = threading.Lock(), {}, []
spec = dict(steps=0, drafted=0, accepted=0)
def tick():
    b=len(live)
    if not b: return
    p=7 if b==1 else 3 if b==2 else 2
    k=min(p,min(r['n']-r['generated']-1 for r in live.values()))
    for req,r in list(live.items()):
        rem=r['n']-r['generated']
        slot=req-1
        if r['elastic_batch']>1 and b==1: r['resumes']+=1
        if k:
            mode='solo_adaptive' if b==1 else 'batch_elastic'
            limit='budget' if k<p else 'adaptive'
            print(f'[mg-round] req={req} slot={slot} i={r["elastic_rounds"]} pos={r["pos"]} remaining={rem} '
                  f'planned={p} actual={k} verified={k} rows={k+1} accepted=0 committed=1 source=batch '
                  f'limit={limit} end=none elastic_mode={mode} elastic_k={k} elastic_b={b}',file=sys.stderr)
            spec['steps']+=1
            spec['drafted']+=k
            r['elastic_rounds']+=1
        else:
            r['elastic_fallbacks']+=1
            mode='scalar_fallback'
        r.update(elastic_k=k,elastic_batch=b,elastic_mode=mode,pos=r['pos']+1,generated=r['generated']+1)
        if rem==1:
            print(f'[mg-elastic] req={req} slot={slot} rounds={r["elastic_rounds"]} fallbacks={r["elastic_fallbacks"]} '
                  f'tails=1 resumes={r["resumes"]} solo_k=7 prefill_rows=128 ema_accept=0.25',file=sys.stderr)
            print(f'[mg-ids] req={req} prompt_count=128 prompt_sha256={r["digest"]} count={r["n"]} sha256={r["digest"]}',
                  file=sys.stderr)
            recent.append(dict(req_id=f'req-{req}', finish_reason='length', prompt_tokens=128, completion_tokens=r['n'],
                               cached_tokens=0, error='',cancelled=False, ttft_ms=1, total_ms=5))
            del live[req]
            r['event'].set()
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def do_GET(self):
        with lock:
            tick()
            slots=[{k:v for k,v in r.items() if k not in ('event','digest')} for r in live.values()]
            data=dict(backend='metal',max_seq_len=arg('--max-seq-len'),max_slots=maximum,dflash2_enabled=True,
                      requests=dict(total=len(live)+len(recent),error=0,cancelled=0,active=len(live),pending=0),
                      speculative=spec,recent_requests=recent,slots=slots)
            self.send_response(200); self.end_headers()
            self.wfile.write(json.dumps(data).encode())
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        n=body['max_tokens']
        h=hashlib.sha256(body['messages'][0]['content'].encode()).hexdigest()
        event=threading.Event()
        with lock:
            req=len(live)+len(recent)+1
            live[req]=dict(active=True,elastic_req=req,slot_id=req-1,elastic_rounds=0,elastic_fallbacks=0,
                           elastic_mode='off',elastic_k=0,elastic_batch=0,pos=128,generated=1,n=n,
                           digest=h,event=event,resumes=0,recent_text='PRIVATE')
            if maximum==1:
                while live: tick()
        self.send_response(200); self.send_header('Content-Type','text/event-stream'); self.end_headers()
        assert event.wait(7)
        first=dict(choices=[dict(delta=dict(content='PRIVATE'+h),finish_reason=None)])
        end=dict(choices=[dict(delta={},finish_reason='length')],usage=dict(prompt_tokens=128,completion_tokens=n,
                 total_tokens=128+n,prompt_tokens_details=dict(cached_tokens=0)))
        self.wfile.write(('data: '+json.dumps(first)+'\n\ndata: '+json.dumps(end)+'\n\ndata: [DONE]\n\n').encode())
signal.signal(signal.SIGTERM,lambda *_: sys.exit(0))
with ThreadingHTTPServer(('127.0.0.1',arg('--port')),Handler) as srv:
    srv.serve_forever()
'''
