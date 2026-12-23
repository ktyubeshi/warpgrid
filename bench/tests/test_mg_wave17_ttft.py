"""CPU stand-in for repeated requests to one resident process."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import mg_wave17_resident as report, mg_wave17_ttft as bench


class Resident(unittest.TestCase):
    def test_whole_prompt_and_partitioned_hits(self):
        def ok(mode, hit, snaps="off"):
            return bench.srv.valid_warm_hit(dict(prompt_tokens=12288, cached_tokens=hit), {
                "WARPGRID_MG_PREFIX_SNAPS": snaps,
                "WARPGRID_MG_INPLACE_REUSE": mode}, 2048)
        self.assertTrue(ok("exact", 12288))
        self.assertTrue(ok("exact+tiled", 12288))
        self.assertFalse(ok("exact+tiled", 11776))
        self.assertTrue(ok("exact", 12288, "0"))
        self.assertTrue(ok(None, 64, "auto"))
        self.assertFalse(ok(None, 1, "auto"))
        self.assertFalse(ok("exact", 64, "auto"))
        self.assertTrue(ok("tiled", 11776))
        self.assertTrue(ok("tiled", 10240))
        self.assertFalse(ok("tiled", 11648))
        self.assertFalse(ok("tiled", 8192))
        self.assertTrue(ok("aligned", 10240))
        self.assertTrue(ok(None, 10240))
        self.assertFalse(ok(None, 12287))
        self.assertFalse(ok("aligned", 8192))
        self.assertFalse(ok("typo", 12287))
        self.assertTrue(ok("lcp", 12287))
        self.assertFalse(ok("exact", 12287))
        self.assertFalse(ok("exact", 12288, "auto"))
        self.assertFalse(ok("aligned", 11776))
        self.assertFalse(ok("tiled", 12160))
        self.assertFalse(ok("lcp", 12288))

    def run_cli(self, *extra, code=0, samples=3, name="probe", variants=("x:15",)):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text("{}")
            binary = root / name
            binary.write_text(f"#!{sys.executable}\n" + FAKE)
            binary.chmod(0o700)
            out = root / "samples"
            args = ["--model", tmp, "--assistant", tmp, "--binary", str(binary), "--tokens", "17",
                    "--samples", str(samples), "--out", str(out), "--variants", *variants, *extra]
            output = io.StringIO()
            with patch.object(bench.srv, "check_idle"), patch.object(bench.srv, "thermal", return_value=None), \
                    patch.object(bench.srv, "exclusive", tempfile.TemporaryDirectory), redirect_stdout(output):
                result = bench.main(args)
            self.assertEqual(result, code, output.getvalue())
            raw = (out / "resident.jsonl").read_text()
            self.assertNotIn("PRIVATE", raw)
            self.assertNotIn("sensor_", raw)
            rows = [json.loads(s) for s in raw.splitlines()]
            self.assertTrue(all("pair_id" not in r for r in rows))
            if len(variants) == 2 and code == 0:
                result = report.analyze(out, "a", allow_cache_change="--allow-cache-change" in extra, draws=100)
                self.assertEqual(result["pairs"], len(rows) // (2 * (samples+3)))
            return json.loads((out / "summary.json").read_text()), rows

    def test_thirty_requests_one_process(self):
        result, rows = self.run_cli("--require-token-ids", samples=30)
        self.assertEqual(len(rows), 33)
        self.assertEqual([r["req"] for r in rows], list(range(1, 34)))
        stats = result["variants"]["x"]
        self.assertTrue(result["same_ids"])
        self.assertEqual(rows[-1]["runtime_profile"]["prefix_snapshots"], 16)
        self.assertTrue(stats["width_verified"])
        self.assertTrue(stats["p95_has_30_requests"])
        self.assertEqual((stats["requests"], stats["process_blocks"]), (30, 1))
        ttfts = sorted(r["ttft_ms"] for r in rows if r["stage"] == "resident")
        self.assertEqual(stats["p95_ms"], ttfts[28])

    def test_evictions_never_count(self):
        result, rows = self.run_cli("--cache", "miss", "--miss-strategy", "evict", "--require-token-ids")
        self.assertEqual([r["req"] for r in rows], [1, 3, 5, 7, 9, 11])
        self.assertEqual(result["variants"]["x"]["cache_counts"], {"0": 3})
        self.assertFalse(result["variants"]["x"]["p95_has_30_requests"])
        self.assertIsNone(result["variants"]["x"]["p95_ms"])

    def test_alignment_and_partial_hit(self):
        flags = ("--cache", "miss")
        result, rows = self.run_cli(*flags)
        self.assertEqual([r["req"] for r in rows], list(range(1, 7)))
        self.assertEqual(result["variants"]["x"]["cache_counts"], {"0": 3})
        bad, _ = self.run_cli(*flags, code=1, name="partial")
        self.assertIsNone(bad["variants"]["x"]["p95_ms"])
        self.assertFalse(bad["complete"])

    def test_auto_to_exact_explicit(self):
        flags = ("--env", "b:INPLACE_REUSE=exact", "--case", "edit_js")
        variants = ("a:15", "b:15")
        rejected, _ = self.run_cli(*flags, variants=variants, code=1)
        self.assertFalse(rejected["same_cached_tokens"])
        ok, rows = self.run_cli(*flags, "--allow-cache-change", "--require-token-ids", variants=variants)
        self.assertTrue(ok["same_ids"])
        self.assertEqual([r["cached_tokens"] for r in rows if r["stage"] == "resident"], [64]*3 + [128]*3)

    def test_balanced_blocks_and_history(self):
        result, rows = self.run_cli("--blocks", "2", "--case", "edit_cpp", name="regular", variants=("a:15", "b:15"))
        self.assertIsNone(result["same_ids"])
        self.assertEqual([r["variant"] for r in rows if r["stage"] == "prime"], ["a", "b", "b", "a"])
        bad, _ = self.run_cli("--env", "x:W8_ROUTE=suffix", name="regular", code=1)
        self.assertFalse(bad["variants"]["x"]["history_observed"])


FAKE = r'''
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json, os, signal, sys
def arg(k): return int(sys.argv[sys.argv.index(k)+1])
assert arg('--max-slots')==1 and arg('--draft-k')==15
print('[warpgrid] MuseGlimmer DFlash2 loaded: draft_k=15',file=sys.stderr)
print('[mg-width] requested=15 selected=15 configured=15 limit=none block=16 scratch_rows=16 source=df2',file=sys.stderr)
spec=dict(steps=0,drafted=0,accepted=0)
recent=[]
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def do_GET(self):
        mode=os.environ.get('WARPGRID_MG_PREFIX_SNAPS')
        profile=dict(available=True,kv_total_mib=2048,prefix_snapshots={'auto':16,'off':0,'1':1}[mode])
        data=dict(runtime_profile=profile,backend='metal',max_seq_len=arg('--max-seq-len'),max_slots=1,dflash2_enabled=True,
                  requests=dict(total=len(recent),error=0,cancelled=0,active=0,pending=0),
                  speculative=spec,recent_requests=recent[:2],slots=[dict(active=False)])
        self.send_response(200); self.end_headers()
        self.wfile.write(json.dumps(data).encode())
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        req=len(recent)+1
        evict=not body['stream']
        n=body['max_tokens']
        assert n==(1 if evict else 17)
        prefix=os.environ.get('WARPGRID_MG_PREFIX_SNAPS')
        aligned=os.environ.get('WARPGRID_MG_INPLACE_REUSE')=='aligned'
        mode=Path(sys.argv[0]).name
        if evict:
            assert prefix=='1' and body['messages'][0]['role']=='system' and req%2==0
        else:
            assert prefix in ('off','auto') or req%2==1
            print(f'[mg-round] req={req} slot=0 i=0 pos=128 remaining=16 planned=15 actual=15 verified=15 rows=16 '
                  'accepted=15 committed=16 source=chained limit=none end=length',file=sys.stderr)
            spec['steps']+=1; spec['drafted']+=15; spec['accepted']+=15
        if mode=='probe':
            print(f'[mg-ids] req={req} prompt_count=128 prompt_sha256={"a"*64} count={n} sha256={"b"*64}',file=sys.stderr)
        hit=0 if req==1 or (aligned and mode!='partial') or prefix=='1' else (64 if prefix=='auto' else 127)
        if req > 1 and os.environ.get("WARPGRID_MG_INPLACE_REUSE") == "exact":
            assert prefix == "off"
            hit = 128
        recent.insert(0,dict(req_id=f'req-{req}',finish_reason='length',prompt_tokens=128,completion_tokens=n,
                             cached_tokens=hit,error='',cancelled=False,ttft_ms=0.01,total_ms=0.02))
        usage=dict(prompt_tokens=128,completion_tokens=n,total_tokens=128+n,prompt_tokens_details=dict(cached_tokens=hit))
        self.send_response(200)
        if evict:
            self.end_headers(); self.wfile.write(json.dumps(dict(usage=usage)).encode()); return
        self.send_header('Content-Type','text/event-stream'); self.end_headers()
        first=dict(choices=[dict(delta=dict(content='PRIVATE'),finish_reason=None)])
        end=dict(choices=[dict(delta={},finish_reason='length')],usage=usage)
        self.wfile.write(('data: '+json.dumps(first)+'\n\ndata: '+json.dumps(end)+'\n\ndata: [DONE]\n\n').encode())
signal.signal(signal.SIGTERM,lambda *_: sys.exit(0))
with ThreadingHTTPServer(('127.0.0.1',arg('--port')),Handler) as srv:
    srv.serve_forever()
'''
