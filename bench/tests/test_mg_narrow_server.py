import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from tools import mg_narrow_server as server


def frame(delta, reason=None):
    event = dict(choices=[dict(delta=delta, finish_reason=reason)])
    if reason:
        event["usage"] = dict(prompt_tokens=128, completion_tokens=4, total_tokens=132,
                              prompt_tokens_details=dict(cached_tokens=64))
    return b"data: " + json.dumps(event).encode() + b"\n\n"


class TestNarrowServer(unittest.TestCase):
    def test_split_channels_and_reasoning_only(self):
        def read(*deltas):
            stream = b"".join(frame(d) for d in deltas) + frame({}, "length") + b"data: [DONE]\n"
            return server.parse_response(io.BytesIO(stream), True, False, time.perf_counter())

        a = read(dict(reasoning="abc"), dict(content="def"))
        b = read(dict(reasoning_content="ab"), dict(reasoning="c"), dict(content="def"))
        c = read(dict(reasoning="abcdef"))
        self.assertEqual(a["reasoning_sha"], b["reasoning_sha"])
        self.assertEqual(a["content_sha"], b["content_sha"])
        self.assertNotEqual(a["reasoning_sha"], c["reasoning_sha"])
        self.assertFalse(c["visible"])
        self.assertIsNone(c["first_content_ms"])
        self.assertIsNotNone(c["first_delta_ms"])

    def test_reject_missing_finish_done_and_duplicate(self):
        data = frame(dict(content="abc"))
        finish = frame({}, "stop")
        done = b"data: [DONE]\n"
        for stream in (data + done, data + finish, data + finish * 2 + done, finish + done):
            with self.subTest(stream=stream), self.assertRaises(ValueError):
                server.parse_response(io.BytesIO(stream), True, False, time.perf_counter())

    def test_id_digest(self):
        line = "[mg-parity] req=1 consumed=4 ids_sha256=" + "ab"*32 + "\n"
        self.assertEqual(server.id_digests(line), {"req-1": (4, "ab"*32)})
        ids = "[mg-ids] req=1 prompt_count=18 prompt_sha256=" + "cd"*32 + " count=4 sha256=" + "ab"*32
        self.assertEqual(server.id_digests(ids), server.id_digests(line))
        for bad in (line + ids, ids[:-1], ids.replace("prompt_count=18", "prompt_count=0")):
            with self.assertRaises(ValueError):
                server.id_digests(bad)
        for bad in (line + line, line[:-4], line.replace("consumed=4", "consumed=0")):
            with self.assertRaises(ValueError):
                server.id_digests(bad)
        row = dict.fromkeys(server.SIGNATURE, "same")
        self.assertNotEqual(server.signature(dict(row, ids_sha256="a")), server.signature(dict(row, ids_sha256="b")))

    def test_route_identity_and_counts(self):
        line = ("[warpgrid] req=1 w8_route=narrow w8_suffix_rounds=1 w8_suffix_accepted=2 "
                "w8_df2_rounds=2 w8_df2_accepted=1 w8_prompt_unavailable=1\n")
        counters = server.route_counters(line)
        row = dict(variant="k2_narrow", req_id="req-1", case="cold", steps=3, accepted=3)
        server.check_route(row, counters)
        for key, value in (("req_id", "req-2"), ("steps", 2), ("accepted", 2),
                           ("case", "story"), ("variant", "k2_decode")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                server.check_route(dict(row, **{key: value}), counters)
        with self.assertRaises(ValueError):
            server.route_counters(line * 2)
        with self.assertRaises(ValueError):
            server.check_route(dict(row, variant="k2_edit"), counters)

    def test_startup_identity_and_effective_kernel(self):
        header = ("[warpgrid] MuseGlimmer Metal pipelines: opt_profile=m3_ultra(req=m3_ultra) int4_fast=on "
                  "attn_split_kv=decode gpu_df2_verify=chained attn_t1_gqa=off resident_bf16=off "
                  "int4_subnorm=on linear_multi_m_max=3 trace=0\n"
                  "[warpgrid] INT4 three-row projections requested=linear effective=linear\n"
                  "[mg-startup] w8_route=edit w8_max_w=3 draft_k=2 int4_three_row=linear quant_format=int4\n")
        config = server.settings("k2_edit", "linear")
        self.assertEqual(server.startup(header, "k2_edit", config)["int4_three_row"], "linear")
        for key in ("w8_route=edit", "w8_max_w=3", "draft_k=2", "quant_format=int4", "int4_three_row=linear",
                    "attn_split_kv=decode", "gpu_df2_verify=chained", "effective=linear", "trace=0"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                server.startup(header.replace(key, key.split("=")[0] + "=off"), "k2_edit", config)
        with self.assertRaises(ValueError):
            server.startup(header + header, "k2_edit", config)

    def test_dispatch_requires_observed_chain_target_and_both_projections(self):
        row = dict(req_id="req-1", steps=3, drafted=6, case="edit_cpp", route=dict(w8_suffix_rounds=2))
        line = ("[mg-dispatch] req=1 light_df2_chained_calls=1 light_target_verify_calls=2 "
                "light_int4_three_row_down_calls=156 light_int4_three_row_o_calls=156 light_lm_calls=3\n")
        calls = server.dispatch_counters(line)
        server.check_dispatch(row, calls, "linear")
        self.assertEqual(row["skipped_draft_rounds"], 2)
        self.assertEqual(row["dispatch"]["light_lm_calls"], 3)
        shortened = server.dispatch_counters(line.replace("156", "104"))
        server.check_dispatch(dict(row, drafted=5), shortened, "linear")
        for count in (4, 6, 7):
            with self.assertRaises(ValueError):
                server.check_dispatch(dict(row, drafted=count), shortened, "linear")
        for key in server.DISPATCH:
            changed = dict(calls["req-1"], **{key: 0})
            with self.subTest(key=key), self.assertRaises(ValueError):
                server.check_dispatch(row, {"req-1": changed}, "linear")
        with self.assertRaises(ValueError):
            server.check_dispatch(row, {}, "linear")
        for invalid in (line * 2, line.replace("req=1", "req=1 req=1"), line.replace("calls=2", "calls=-1"),
                        line.replace("light_df2_chained_calls", "other")):
            with self.assertRaises(ValueError):
                server.dispatch_counters(invalid)

    def test_cancel_needs_server_acknowledgement(self):
        row = dict(case="cancel", variant="plain", disconnected=True)
        after = dict(recent_requests=[dict(error="", cancelled=False)], requests=dict(cancelled=0))
        with self.assertRaises(ValueError):
            server.telemetry(row, after, after)

    def test_edit_cases_use_cli_prompts(self):
        for name in ("edit_cpp", "edit_js"):
            self.assertEqual(server.payload(name, 128)["messages"][0]["content"], server.VALIDATION[name])

    def test_edit_kernel_comparisons_with_and_without_probe(self):
        for mode, baseline, probe in (("linear", None, False), ("down", None, False), ("linear", "off", True)):
            with self.subTest(mode=mode, baseline=baseline, probe=probe), tempfile.TemporaryDirectory() as tmp:
                binary = Path(tmp) / "server"
                fake = FAKE.replace("probe = False", f"probe = {probe}")
                binary.write_text(f"#!{sys.executable}\n" + fake)
                binary.chmod(0o700)
                out = Path(tmp) / "output"
                args = ["--binary", str(binary), "--out", str(out), "--model", tmp, "--assistant", tmp,
                        "--port", "0", "--timeout", "10", "--route", "edit", "--three-row", mode]
                if baseline:
                    args += ["--baseline-three-row", baseline]
                if probe:
                    args += ["--require-token-ids"]
                log = io.StringIO()
                with patch.object(server, "check_gpu_exclusive"), redirect_stdout(log):
                    self.assertEqual(server.main(args), 0, log.getvalue())
                manifest = json.loads((out / "manifest.json").read_text())
                self.assertEqual(len(manifest["cases"]), len(server.CASES) + 2)
                self.assertEqual(manifest["cases"][-4:], ["eos", "sample", "cancel", "recovery"])
                summary = json.loads((out / "summary.json").read_text())
                for case in server.EDIT_CASES:
                    self.assertEqual(summary[case]["k2_edit"]["skipped_draft_rounds"], 1)
                    self.assertIn("k2_decode", summary[case]["k2_edit"]["speedup"])
                expected = {"plain": "off", "k2_decode": baseline or mode, "k2_edit": mode}
                for row in map(json.loads, (out / "trials.jsonl").read_text().splitlines()):
                    self.assertEqual(row["int4_three_row"], expected[row["variant"]])
                    self.assertEqual("ids_sha256" in row, probe and row["case"] != "cancel")
                    self.assertEqual(row["dispatch"]["light_qkvg_calls"], 17)
                    if row["case"] == "sample":
                        self.assertEqual(row["skipped_draft_rounds"], 0)
                        self.assertNotIn("route", row)
                for path in out.rglob("*"):
                    if path.is_file():
                        self.assertNotIn("raw_ids=", path.read_text())
                        self.assertNotIn("Rewrite this C++", path.read_text())

    def test_full_loopback_protocol_and_negative_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "server"
            binary.write_text(f"#!{sys.executable}\n" + FAKE)
            binary.chmod(0o700)
            out = Path(tmp) / "output"
            args = ["--binary", str(binary), "--out", str(out), "--model", tmp, "--assistant", tmp,
                    "--pairs", "2", "--port", "0", "--timeout", "10"]
            log = io.StringIO()
            with patch.object(server, "check_gpu_exclusive"), redirect_stdout(log):
                self.assertEqual(server.main(args), 0, log.getvalue())
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(len(manifest["schedule"]), 6)
            rows = [json.loads(s) for s in (out / "trials.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 6 * len(server.CASES))
            for row in rows:
                if row["case"] == "cancel":
                    self.assertTrue(row["disconnected"])
                elif row["case"] == "sample":
                    self.assertNotIn("route", row)
                else:
                    self.assertTrue(row["matches"])
            original = json.loads((out / "summary.json").read_text())
            self.assertIn("k2_decode", original["repeat"]["k2_narrow"]["speedup"])
            # Reuse the raw requests to isolate different reasons to suppress ratios.
            for row in rows:
                if row["case"] == "ja":
                    row.update(visible=False, content_sha=server.digest(""))
                if row["variant"] == "k2_narrow":
                    if row["case"] == "repeat":
                        row.update(cached_tokens=0)
                    if row["case"] == "story":
                        row.update(reasoning_sha=server.digest("different"))
            result = server.summarize(rows)
            self.assertEqual(result["ja"]["plain"]["reasoning_only"], 2)
            self.assertEqual(result["ja"]["k2_narrow"]["matches"], 0)
            self.assertEqual(result["story"]["k2_narrow"]["matches"], 0)
            for case in ("repeat", "story", "ja"):
                self.assertFalse(result[case]["k2_narrow"]["speedup"])


# CPU-only stand-in, launched and terminated by the same path as a real local server.
FAKE = r"""
from http.server import BaseHTTPRequestHandler, HTTPServer
import hashlib, json, os, signal, sys
def arg(key):
    return sys.argv[sys.argv.index(key)+1]
df2 = '--dflash2' in sys.argv
route = os.environ['WARPGRID_MG_W8_ROUTE']
mode = os.environ.get('WARPGRID_MG_INT4_THREE_ROW', 'off')
probe = False
assert os.environ['WARPGRID_MG_SERVER_DIAG'] == '1'
assert arg('--host') == '127.0.0.1' and arg('--max-slots') == '1'
assert not df2 or arg('--draft-k') == '2'
split = os.environ.get('WARPGRID_MG_ATTN_SPLIT_KV', 'auto')
print(f'[warpgrid] MuseGlimmer Metal pipelines: opt_profile=m3_ultra(req=m3_ultra) int4_fast=on '
      f'attn_split_kv={split} gpu_df2_verify=chained attn_t1_gqa=off resident_bf16=off '
      'int4_subnorm=on linear_multi_m_max=3 trace=0', file=sys.stderr)
if mode != 'off':
    print(f'[warpgrid] INT4 three-row projections requested={mode} effective={mode}', file=sys.stderr)
print(f'[mg-startup] w8_route={route} w8_max_w={8 if route == "off" else 3} draft_k={2 if df2 else 0} '
      f'int4_three_row={mode} quant_format=int4 extra=ignored', file=sys.stderr)
requests = dict(total=0, active=0, pending=0, cancelled=0)
spec = dict(steps=0, accepted=0, drafted=0)
status = dict(backend='metal', max_slots=1, max_seq_len=65536, dflash2_enabled=df2,
              requests=requests, speculative=spec, slots=[dict(active=False)])

class Handler(BaseHTTPRequestHandler):
    def reply(self, data, kind='application/json'):
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.end_headers()
        self.wfile.write(data.encode())

    def do_GET(self):
        self.reply(json.dumps(dict(status='ok') if self.path == '/health' else status))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        requests['total'] += 1
        i = requests['total']
        cancel = body['max_tokens'] == 512
        eos = body['max_tokens'] == 768
        coding = body['messages'][0]['content'].startswith(('Rewrite this C++ file', 'Change only the /api/v1/'))
        cached = 64 if i in (2, 3) or requests['cancelled'] else 0
        text = '476' if eos else 'answer'
        n = 32 if eos or cancel else body['max_tokens']
        reason = 'cancelled' if cancel else 'stop' if eos else 'length'
        requests['cancelled'] += int(cancel)
        if df2:
            spec['steps'] += 2
            spec['accepted'] += 2
            spec['drafted'] += 4
        s = 0
        greedy = body['temperature'] == 0
        if route != 'off' and greedy:
            s = int(i <= 5 or (route == 'edit' and coding) or bool(requests['cancelled']))
            print(f'[warpgrid] req={i} w8_route={route} w8_suffix_rounds={s} w8_suffix_accepted={s} '
                  f'w8_df2_rounds={2-s} w8_df2_accepted={2-s} w8_prompt_unavailable=0', file=sys.stderr)
        print(f'[mg-dispatch] req={i} light_df2_chained_calls={2 * int(df2 and greedy) - s} '
              f'light_target_verify_calls={s} light_int4_three_row_o_calls={104 if mode == "linear" else 0} '
              f'light_int4_three_row_down_calls={104 if mode != "off" else 0} '
              'light_qkvg_calls=17 more=ignored', file=sys.stderr)
        if probe:
            sha = hashlib.sha256((text+str(n)).encode()).hexdigest()
            print(f'[mg-parity] req={i} consumed={n} ids_sha256={sha}', file=sys.stderr)
        print("raw_ids=[90123,90124]", body['messages'][0]['content'][:80], file=sys.stderr)
        status['recent_requests'] = [dict(req_id=f'req-{i}', cancelled=cancel, error='',
            prompt_tokens=128, completion_tokens=n, finish_reason=reason, cached_tokens=cached,
            ttft_ms=2, total_ms=10, decode_tps=100)]
        usage = dict(prompt_tokens=128, completion_tokens=n, total_tokens=128+n,
                     prompt_tokens_details=dict(cached_tokens=cached))
        final = dict(choices=[dict(delta={}, finish_reason=reason)], usage=usage)
        if body['stream']:
            def frame(delta):
                return 'data: ' + json.dumps(dict(choices=[dict(delta=delta, finish_reason=None)])) + '\n\n'
            data = ': keepalive\n\n' + frame(dict(reasoning='test'))
            data += frame(dict(content=text)) * (24 if cancel else 1)
            if not cancel:
                data += 'data: ' + json.dumps(final) + '\n\ndata: [DONE]\n\n'
            self.reply(data, 'text/event-stream')
        else:
            final['choices'][0]['message'] = dict(content=text, reasoning='test', reasoning_content='test')
            self.reply(json.dumps(final))

signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
with HTTPServer((arg('--host'), int(arg('--port'))), Handler) as app:
    app.serve_forever()
"""
