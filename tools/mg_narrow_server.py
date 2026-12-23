"""Compare fresh loopback Muse Glimmer Metal servers using plain, aligned k=2 and Narrow."""
import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import socket
from statistics import median
import subprocess
import time

if __package__:
    from .mg_parity_screen import schedule
    from .mg_wave9 import check_gpu_exclusive, prompt
    from .mg_wave11 import digest, source
    from .mg_wave14 import count, require
else:
    from mg_parity_screen import schedule
    from mg_wave9 import check_gpu_exclusive, prompt
    from mg_wave11 import digest, source
    from mg_wave14 import count, require


HOST = "127.0.0.1"
VARIANTS = ("plain", "k2_decode", "k2_narrow")
CASES = ("cold", "repeat", "nonstream", "edit", "json", "ja", "story", "eos",
         "sample", "cancel", "recovery")
CONTROLS = ("sample", "cancel")
SAME_COPY = ("cold", "repeat", "nonstream", "recovery")
SIGNATURE = ("prompt_sha", "prompt_tokens", "completion_tokens", "finish_reason",
             "content_sha", "reasoning_sha", "warning")
ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, http.client.HTTPException)


def payload(case, tokens):
    if case == "eos":
        text, tokens = source(40, 0), 768
    elif case == "cancel":
        text, tokens = prompt("copy"), 512
    elif case == "sample":
        text, tokens = prompt("edit"), 64
    else:
        text = prompt("copy" if case in SAME_COPY else case)
    return dict(model="Muse-Glimmer-1.5", messages=[dict(role="user", content=text)],
                stream=case != "nonstream", temperature=0.35 if case == "sample" else 0,
                max_tokens=tokens, reasoning_effort="low")


def reasoning_text(message):
    value = message.get("reasoning") or message.get("reasoning_content") or ""
    if "reasoning" in message and "reasoning_content" in message:
        require(message["reasoning"] == message["reasoning_content"], "inconsistent reasoning aliases")
    return value


def parse_response(response, stream, cancel, start):
    """Hash each UTF-8 channel once, independently of transport chunk boundaries."""
    content, reasoning = [], []
    first = visible = final = None
    if stream:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            piece = line[5:].strip()
            if piece == b"[DONE]":
                break
            event = json.loads(piece)
            require(final is None and "error" not in event, "error or data after finish")
            choice, = event["choices"]
            delta = choice["delta"]
            require(not delta.get("tool_calls"), "unexpected tool call")
            c = delta.get("content") or ""
            r = reasoning_text(delta)
            if c or r:
                now = (time.perf_counter() - start) * 1000
                if first is None:
                    first = now
                if c and visible is None:
                    visible = now
                content.append(c)
                reasoning.append(r)
                if cancel and len(content) == 24:
                    return dict(disconnected=True, first_delta_ms=first, first_content_ms=visible)
            if choice.get("finish_reason") is not None:
                final = event
        else:
            raise ValueError("truncated stream without [DONE]")
        require(not cancel and final is not None, "missing finish or cancellation")
    else:
        final = json.loads(response.read())
        choice, = final["choices"]
        msg = choice["message"]
        require(not msg.get("tool_calls"), "unexpected tool call")
        content.append(msg["content"])
        reasoning.append(reasoning_text(msg))
    elapsed = (time.perf_counter() - start) * 1000
    require("warpgrid_loop" not in final and "error" not in final, "server error or loop stop")
    reason = final["choices"][0]["finish_reason"]
    require(reason in ("stop", "length"), "unexpected finish")
    usage = final["usage"]
    cached = count(usage["prompt_tokens_details"], "cached_tokens")
    inputs, generated = count(usage, "prompt_tokens"), count(usage, "completion_tokens")
    require(0 <= cached < inputs and cached % 64 == 0 and generated > 0
            and inputs + generated == count(usage, "total_tokens"), "invalid usage")
    body, thought = "".join(content), "".join(reasoning)
    require(body or thought, "empty response")
    return dict(content_sha=digest(body), reasoning_sha=digest(thought), visible=bool(body.strip()),
                warning=final.get("warpgrid_warning", {}).get("code"), finish_reason=reason,
                prompt_tokens=inputs, completion_tokens=generated, cached_tokens=cached,
                first_delta_ms=first, first_content_ms=visible, client_ms=elapsed)


def request(args, case):
    body = payload(case, args.tokens)
    conn = http.client.HTTPConnection(HOST, args.port, timeout=args.timeout)
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            require(response.status == 200, f"HTTP {response.status}")
            result = parse_response(response, body["stream"], case == "cancel", start)
    finally:
        conn.close()
    if case != "cancel":
        n = result["completion_tokens"]
        require(n <= body["max_tokens"] and (result["finish_reason"] != "length"
                                             or n == body["max_tokens"]), "token limit")
    return dict(result, prompt_sha=digest(body["messages"][0]["content"]))


def get(port, path):
    conn = http.client.HTTPConnection(HOST, port, timeout=5)
    try:
        conn.request("GET", path)
        with conn.getresponse() as response:
            require(response.status == 200, f"{path} HTTP {response.status}")
            return json.loads(response.read())
    finally:
        conn.close()


def ready(proc, args, variant):
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        require(proc.poll() is None, f"server exited with {proc.returncode}")
        try:
            require(get(args.port, "/health")["status"] == "ok", "unhealthy server")
        except ConnectionRefusedError:
            time.sleep(0.15)
            continue
        status = get(args.port, "/status")
        require(status["backend"] == "metal" and status["max_slots"] == 1
                and status["max_seq_len"] == 65536 and status["requests"]["total"] == 0
                and status["dflash2_enabled"] is (variant != "plain"), "unexpected server")
        return status
    raise TimeoutError("server startup timed out")


def completed(port, before):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        current = get(port, "/status")
        requests = current["requests"]
        if (requests["total"] > before["requests"]["total"] and not requests["active"]
                and not requests["pending"] and not any(s["active"] for s in current["slots"])):
            require(requests["total"] == before["requests"]["total"] + 1, "concurrent requests")
            return current
        time.sleep(0.05)
    raise TimeoutError("no completed request or slot still active")


def telemetry(row, before, after):
    recent = after["recent_requests"][0]
    cancel = row["case"] == "cancel"
    require(not recent["error"] and recent["cancelled"] is cancel
            and after["requests"]["cancelled"] - before["requests"]["cancelled"] == int(cancel),
            "unexpected cancellation or request error")
    if cancel:
        require(row["disconnected"] and recent["finish_reason"] == "cancelled", "cancel not observed")
        row.update({k: recent[k] for k in ("finish_reason", "prompt_tokens", "cached_tokens", "completion_tokens")})
    else:
        for key in ("finish_reason", "prompt_tokens", "cached_tokens", "completion_tokens"):
            require(row[key] == recent[key], f"inconsistent {key}")
    require(0 < recent["ttft_ms"] <= recent["total_ms"] and math.isfinite(recent["total_ms"])
            and 0 < recent["decode_tps"] < math.inf, "invalid server timing")
    row.update(req_id=recent["req_id"], cancelled=cancel, server_ttft_ms=recent["ttft_ms"],
               server_ms=recent["total_ms"], decode_tps=recent["decode_tps"])
    for key in ("steps", "drafted", "accepted"):
        row[key] = count(after["speculative"], key) - count(before["speculative"], key)
    require(0 <= row["accepted"] <= row["drafted"] == 2 * row["steps"], "bad speculative counters")
    if row["case"] != "sample":
        require((row["steps"] > 0) == (row["variant"] != "plain"), "wrong speculative path")


def id_digests(log):
    result = {}
    for line in log.splitlines():
        if not line.startswith("[mg-parity] "):
            continue
        match = re.fullmatch(r"\[mg-parity\] req=(\d+) consumed=(\d+) ids_sha256=([0-9a-f]{64})", line)
        require(match, "malformed token digest")
        req, n, digest = match.groups()
        req_id = "req-" + req
        require(req_id not in result and int(n) > 0, "duplicate or empty token digest")
        result[req_id] = (int(n), digest)
    return result


def route_counters(log):
    result = {}
    for line in log.splitlines():
        if " w8_route=narrow " not in line:
            continue
        fields = dict(re.findall(r"(\w+)=(\S+)", line))
        req_id = "req-" + fields["req"]
        require(req_id not in result, f"duplicate route log {req_id}")
        result[req_id] = {k: int(v) for k, v in fields.items() if k.startswith("w8_") and k != "w8_route"}
    return result


def check_route(row, counters):
    expected = row["variant"] == "k2_narrow" and row["case"] != "sample"
    require((row["req_id"] in counters) == expected, "missing or unexpected Narrow dispatch log")
    if not expected:
        return
    r = counters[row["req_id"]]
    row["route"] = r
    suffix = count(r, "w8_suffix_rounds")
    require(suffix + count(r, "w8_df2_rounds") == row["steps"]
            and count(r, "w8_suffix_accepted") + count(r, "w8_df2_accepted") == row["accepted"],
            "Narrow log disagrees with /status")
    require(r["w8_suffix_accepted"] <= 2 * suffix and r["w8_df2_accepted"] <= 2 * r["w8_df2_rounds"],
            "impossible accepted draft count")
    if row["case"] in (*SAME_COPY, "edit", "json"):
        require(suffix > 0, "expected a suffix dispatch")
    elif row["case"] in ("ja", "story"):
        require(suffix == 0, "unexpected suffix dispatch")


def signature(row):
    return tuple(row[k] for k in SIGNATURE) + (row.get("ids_sha256"),)


def validate(row, cold, counters):
    case = row["case"]
    check_route(row, counters)
    if case == "cold":
        require(row["cached_tokens"] == 0, "first request was cached")
    elif case in SAME_COPY:
        require(row["cached_tokens"] > 0, "expected cache reuse")
        require("error" not in cold and signature(cold) == signature(row), "copy response changed")
    elif case == "eos":
        require(row["finish_reason"] == "stop" and row["content_sha"] == digest(str((40*7//10)*17)),
                "expected exact integer and EOS")


def settings(name):
    env = dict(WARPGRID_MG_OPT_PROFILE="m3_ultra", WARPGRID_MG_W8_ROUTE="off")
    if name != "plain":
        env["WARPGRID_MG_ATTN_SPLIT_KV"] = "decode"
    if name == "k2_narrow":
        env["WARPGRID_MG_W8_ROUTE"] = "narrow"
    return env


def run_server(args, run):
    name = run["variant"]
    folder = args.out / run["run_id"]
    folder.mkdir()
    path = folder / "run.log"
    rows = [dict(run, case=case) for case in CASES]
    cmd = [args.binary, "--model", args.model, "--host", HOST, "--port", str(args.port),
           "--max-slots", "1", "--max-seq-len", "65536", "--max-chunk", "2048"]
    if name != "plain":
        cmd += ["--dflash2", args.assistant, "--draft-k", "2"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("WARPGRID_")}
    env.update(settings(name))
    try:
        with path.open("x") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=log, env=env)
            try:
                before = ready(proc, args, name)
                for row in rows:
                    try:
                        row.update(request(args, row["case"]))
                    except ERRORS as exc:
                        row["error"] = str(exc)
                    after = completed(args.port, before)
                    if "error" not in row:
                        try:
                            telemetry(row, before, after)
                        except ERRORS as exc:
                            row["error"] = str(exc)
                    before = after
                    print(" ", row["case"], row.get("error") or row.get("client_ms", "disconnected"),
                          flush=True)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise TimeoutError("server failed to drain")
        require(proc.returncode == 0, f"server exited with {proc.returncode}")
        text = path.read_text(errors="replace")
        split = "auto" if name == "plain" else "decode"
        require("opt_profile=m3_ultra(req=m3_ultra)" in text and "int4_fast=on" in text
                and f"attn_split_kv={split} " in text and "history route disabled" not in text,
                "unexpected startup profile or disabled route")
        counters = route_counters(text)
        digests = id_digests(text)
        for row in rows:
            if "error" not in row:
                try:
                    if (args.require_token_ids or digests) and row["case"] != "cancel":
                        require(row["req_id"] in digests, "missing server token digest")
                        consumed, row["ids_sha256"] = digests[row["req_id"]]
                        require(consumed == row["completion_tokens"], "server token count mismatch")
                    validate(row, rows[0], counters)
                except ERRORS as exc:
                    row["error"] = str(exc)
    except ERRORS as exc:
        for row in rows:
            row.setdefault("error", str(exc))
    for row in rows:
        if "error" in row:
            print(" ", row["case"], row["error"], flush=True)
    return rows


def summarize(rows):
    """Separate reasoning-only continuations, transport controls, and exact visible answers."""
    result = {}
    for case in CASES:
        group = {name: [r for r in rows if r["case"] == case and r["variant"] == name]
                 for name in VARIANTS}
        refs = group["plain"]
        unstable = case not in CONTROLS and len({signature(r) for r in refs if "error" not in r}) > 1
        result[case] = {}
        for name, trials in group.items():
            for row, ref in zip(trials, refs):
                if case in CONTROLS or "error" in row:
                    continue
                if unstable or "error" in ref:
                    row["error"] = "unstable or missing plain reference"
                    continue
                row["differences"] = [k for k in (*SIGNATURE, "ids_sha256") if row.get(k) != ref.get(k)]
                row["matches"] = not row["differences"] and row["visible"]
                row["reasoning_only"] = not row["visible"]
            valid = [r for r in trials if "error" not in r]
            stats = dict(trials=len(trials), errors=len(trials) - len(valid))
            result[case][name] = stats
            if case not in CONTROLS:
                stats.update(matches=sum(r["matches"] for r in valid),
                             reasoning_only=sum(r["reasoning_only"] for r in valid),
                             cached_tokens=[r["cached_tokens"] for r in valid], speedup={})
                keys = ("client_ms", "first_delta_ms", "first_content_ms", "server_ttft_ms",
                        "server_ms", "decode_tps")
                stats["median"] = {k: median(r[k] for r in valid) for k in keys
                                   if valid and all(r[k] is not None for r in valid)}
                for base in VARIANTS[:VARIANTS.index(name)]:
                    paired = list(zip(group[base], trials))
                    if all(a.get("matches") and b.get("matches")
                           and a["cached_tokens"] == b["cached_tokens"] for a, b in paired):
                        stats["speedup"][base] = median(a["client_ms"] / b["client_ms"] for a, b in paired)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "model", "assistant", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--require-token-ids", action="store_true", help="require tools/mg_server_probe ID hashes")
    parser.add_argument("--pairs", type=int, default=1, help="fresh starts per variant")
    parser.add_argument("--tokens", type=int, default=128, help="greedy generation limit")
    parser.add_argument("--port", type=int, default=18761, help="loopback only, 0 chooses a free port")
    parser.add_argument("--timeout", type=int, default=180, help="startup and HTTP timeout in seconds")
    args = parser.parse_args(argv)
    args.binary = args.binary.resolve()
    if not (0 <= args.port <= 65535 and args.tokens >= 2 and min(args.pairs, args.timeout) > 0):
        parser.error("invalid port, token limit, timeout or pair count")
    if not (args.binary.is_file() and os.access(args.binary, os.X_OK)
            and args.model.is_dir() and args.assistant.is_dir()):
        parser.error("need an executable and local model and assistant directories")
    try:
        check_gpu_exclusive()
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((HOST, args.port))
            args.port = sock.getsockname()[1]
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    except (RuntimeError, OSError) as exc:
        parser.error(str(exc))
    plan = list(schedule(["server"], VARIANTS, args.pairs))
    sha = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    manifest = dict(options=vars(args), binary_sha256=sha, cases=CASES, schedule=plan,
                    variants={k: settings(k) for k in VARIANTS})
    (args.out / "manifest.json").write_text(json.dumps(manifest, default=str, indent=2))
    rows = []
    for i, run in enumerate(plan, 1):
        print(f"[{i}/{len(plan)}] pair={run['pair']} {run['variant']}", flush=True)
        require(hashlib.sha256(args.binary.read_bytes()).hexdigest() == sha, "binary changed")
        batch = run_server(args, run)
        raw = args.out / run["run_id"] / "requests.jsonl"
        raw.write_text("".join(json.dumps(r) + "\n" for r in batch))
        rows.extend(batch)
    summary = summarize(rows)
    with (args.out / "trials.jsonl").open("x") as log:
        for r in rows:
            print(json.dumps(r), file=log)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    for case, stats in summary.items():
        if case not in CONTROLS:
            print(case, " ".join(f"{k}={s['matches']}/{s['trials']}" for k, s in stats.items()))
    if any("error" in r for r in rows):
        return 2
    return int(any(r.get("matches") is False for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
