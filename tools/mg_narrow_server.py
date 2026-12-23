"""Compare fresh loopback Muse Glimmer Metal servers using plain, aligned k=2 and Narrow or Edit."""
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
import threading
import time

if __package__:
    from .mg_parity_screen import VALIDATION, schedule
    from .mg_wave9 import check_gpu_exclusive, prompt
    from .mg_wave11 import digest, source
    from .mg_wave14 import count, require
else:
    from mg_parity_screen import VALIDATION, schedule
    from mg_wave9 import check_gpu_exclusive, prompt
    from mg_wave11 import digest, source
    from mg_wave14 import count, require


HOST = "127.0.0.1"
VARIANTS = ("plain", "k2_decode", "k2_narrow")
ROUTES = {"k2_narrow": "narrow", "k2_edit": "edit"}
THREE_ROW = ("off", "linear", "down")
EDIT_CASES = ("edit_cpp", "edit_js")
CASES = ("cold", "repeat", "nonstream", "edit", "json", "ja", "story", "eos",
         "sample", "cancel", "recovery")
CONTROLS = ("sample", "cancel")
SAME_COPY = ("cold", "repeat", "nonstream", "recovery")
SIGNATURE = ("prompt_sha", "prompt_tokens", "completion_tokens", "finish_reason",
             "content_sha", "reasoning_sha", "warning")
ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, http.client.HTTPException)
DISPATCH = ("light_df2_chained_calls", "light_target_verify_calls",
            "light_int4_three_row_down_calls", "light_int4_three_row_o_calls")


def payload(case, tokens):
    if case == "eos":
        text, tokens = source(40, 0), 768
    elif case == "cancel":
        text, tokens = prompt("copy"), 512
    elif case == "sample":
        text, tokens = prompt("edit"), 64
    elif case in EDIT_CASES:
        text = VALIDATION[case]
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
    # At K=2, exactly one final round can be shortened to one proposal.
    # A scalar last token contributes neither a proposal nor a step.
    require(0 <= row["accepted"] <= row["drafted"] and
            0 <= 2 * row["steps"] - row["drafted"] <= 1, "bad speculative counters")
    require((row["steps"] > 0) == (row["variant"] != "plain"), "wrong speculative path")


def fields(line):
    """Read key=value diagnostics. Ignore extra fields, reject duplicate keys."""
    pairs = re.findall(r"(?:^|\s)(\w+)=(\S+)", line)
    require(len(pairs) == len(dict(pairs)), "duplicate diagnostic field")
    return dict(pairs)


def startup(log, name, config):
    lines = log.splitlines()
    require("history route disabled" not in log, "history route disabled")
    pipeline, = [fields(line.partition(" optional=")[0]) for line in lines
                 if line.startswith("[warpgrid] MuseGlimmer Metal pipelines:")]
    actual, = [fields(line) for line in lines if line.startswith("[mg-startup] ")]
    route = config["WARPGRID_MG_W8_ROUTE"]
    mode = config.get("WARPGRID_MG_INT4_THREE_ROW", "off")
    expected = dict(quant_format="int4", draft_k="0" if name == "plain" else "2",
                    w8_route=route, w8_max_w="8" if route == "off" else "3", int4_three_row=mode)
    profile = dict(opt_profile="m3_ultra(req=m3_ultra)", attn_split_kv="auto" if name == "plain" else "decode",
                   gpu_df2_verify="chained", attn_t1_gqa="off", resident_bf16="off", int4_fast="on",
                   int4_subnorm="on", linear_multi_m_max="3", trace="0")
    for observed, wanted in ((actual, expected), (pipeline, profile)):
        for key, value in wanted.items():
            require(observed.get(key) == value, f"missing or incorrect startup {key}")
    psos = [fields(line) for line in lines if line.startswith("[warpgrid] INT4 three-row projections ")]
    require(len(psos) == int(mode != "off") and all(p.get("requested") == p.get("effective") == mode
                                                   for p in psos), "three-row projection fallback")
    return {**expected, **profile}


def req_key(values):
    require(re.fullmatch(r"[1-9]\d*", values.get("req", "")), "missing or invalid diagnostic request")
    return "req-" + values["req"]


def dispatch_counters(log):
    result = {}
    for line in log.splitlines():
        if not line.startswith("[mg-dispatch] "):
            continue
        values = fields(line)
        key = req_key(values)
        require(key not in result, "duplicate dispatch log")
        calls = {k: v for k, v in values.items() if re.fullmatch(r"light_\w+_calls", k)}
        require(set(DISPATCH) <= calls.keys() and all(v.isdecimal() for v in calls.values()),
                "missing or invalid dispatch counter")
        result[key] = {k: int(v) for k, v in calls.items()}
    return result


def id_digests(log):
    result = {}
    for line in log.splitlines():
        if line.startswith("[mg-ids] "):
            match = re.fullmatch(r"\[mg-ids\] req=(\d+) prompt_count=[1-9]\d* prompt_sha256=[0-9a-f]{64} "
                                 r"count=(\d+) sha256=([0-9a-f]{64})", line)
        elif line.startswith("[mg-parity] "):
            match = re.fullmatch(r"\[mg-parity\] req=(\d+) consumed=(\d+) ids_sha256=([0-9a-f]{64})", line)
        else:
            continue
        require(match, "malformed token digest")
        req, n, digest = match.groups()
        req_id = "req-" + req
        require(req_id not in result and int(n) > 0, "duplicate or empty token digest")
        result[req_id] = (int(n), digest)
    return result


def route_counters(log):
    result = {}
    for line in log.splitlines():
        if " w8_route=" not in line or not line.startswith(("[warpgrid] req=", "req=")):
            continue
        values = fields(line)
        req_id = req_key(values)
        require(req_id not in result, f"duplicate route log {req_id}")
        keys = ("w8_suffix_rounds", "w8_suffix_accepted", "w8_df2_rounds", "w8_df2_accepted",
                "w8_prompt_unavailable")
        require(values.get("w8_route") in ROUTES.values() and all(values.get(k, "").isdecimal() for k in keys),
                "missing or invalid route counters")
        result[req_id] = dict(w8_route=values["w8_route"], **{k: int(values[k]) for k in keys})
    return result


def check_route(row, counters):
    name = ROUTES.get(row["variant"])
    expected = name is not None and row["case"] != "sample"
    require((row["req_id"] in counters) == expected, "missing or unexpected history dispatch log")
    if not expected:
        return
    r = counters[row["req_id"]]
    require(r["w8_route"] == name, "incorrect history route")
    row["route"] = {k: v for k, v in r.items() if k != "w8_route"}
    suffix = count(r, "w8_suffix_rounds")
    require(suffix + count(r, "w8_df2_rounds") == row["steps"]
            and count(r, "w8_suffix_accepted") + count(r, "w8_df2_accepted") == row["accepted"],
            "history log disagrees with /status")
    require(r["w8_suffix_accepted"] <= 2 * suffix and r["w8_df2_accepted"] <= 2 * r["w8_df2_rounds"],
            "impossible accepted draft count")
    if row["case"] in (*SAME_COPY, "edit", "json") or (name == "edit" and row["case"] in EDIT_CASES):
        require(suffix > 0, "expected a suffix dispatch")
    elif row["case"] in ("ja", "story"):
        require(suffix == 0, "unexpected suffix dispatch")


def check_dispatch(row, dispatch, mode):
    require(row["req_id"] in dispatch, "missing request dispatch")
    calls = row["dispatch"] = dispatch[row["req_id"]]
    suffix = row.get("route", {}).get("w8_suffix_rounds", 0)
    # Sampled requests run all-logit verification, with no greedy chain or bypass.
    greedy = 0 if row["case"] == "sample" else row["steps"]
    require(count(calls, "light_target_verify_calls") == suffix
            and count(calls, "light_df2_chained_calls") == greedy - suffix,
            "observed verification disagrees with history or speculative steps")
    # Muse Glimmer 1.5 INT4 has one down and one O projection per layer.
    full_steps = row["drafted"] - row["steps"]
    require(0 <= row["steps"] - full_steps <= 1 and 0 <= suffix <= full_steps, "bad full-width round count")
    total = 52 * full_steps
    require(count(calls, "light_int4_three_row_down_calls") == (total if mode != "off" else 0)
            and count(calls, "light_int4_three_row_o_calls") == (total if mode == "linear" else 0),
            "unexpected three-row projection calls")
    row["skipped_draft_rounds"] = suffix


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


def settings(name, three_row="off", baseline_three_row=None):
    env = dict(WARPGRID_MG_OPT_PROFILE="m3_ultra", WARPGRID_MG_W8_ROUTE=ROUTES.get(name, "off"),
               WARPGRID_MG_SERVER_DIAG="1")
    if name != "plain":
        env["WARPGRID_MG_ATTN_SPLIT_KV"] = "decode"
        mode = baseline_three_row if name == "k2_decode" and baseline_three_row else three_row
        if mode != "off":
            env["WARPGRID_MG_INT4_THREE_ROW"] = mode
    return env


def save_log(path, header, dispatch, counters, digests):
    """Persist only parsed settings, counters and optional hashes, never raw process output."""
    with path.open("x") as log:
        def write(prefix, values):
            print(prefix, *(f"{k}={v}" for k, v in values.items()), file=log)

        write("[mg-startup]", header)
        for prefix, records in (("[mg-dispatch]", dispatch), ("[warpgrid]", counters)):
            for key, values in records.items():
                write(f"{prefix} req={key[4:]}", values)
        for key, (n, sha) in digests.items():
            print(f"[mg-parity] req={key[4:]} consumed={n} ids_sha256={sha}", file=log)


def run_server(args, run, cases=CASES):
    name = run["variant"]
    folder = args.out / run["run_id"]
    folder.mkdir()
    path = folder / "run.log"
    rows = [dict(run, case=case) for case in cases]
    cmd = [args.binary, "--model", args.model, "--host", HOST, "--port", str(args.port),
           "--max-slots", "1", "--max-seq-len", "65536", "--max-chunk", "2048"]
    if name != "plain":
        cmd += ["--dflash2", args.assistant, "--draft-k", "2"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("WARPGRID_")}
    config = settings(name, args.three_row, args.baseline_three_row)
    env.update(config)
    try:
        with subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env,
                              text=True, errors="replace") as proc:
            lines = []
            reader = threading.Thread(target=lines.extend, args=(proc.stderr,))
            reader.start()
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
                finally:
                    reader.join()
        require(proc.returncode == 0, f"server exited with {proc.returncode}")
        text = "".join(lines)
        header = startup(text, name, config)
        dispatch = dispatch_counters(text)
        counters = route_counters(text)
        digests = id_digests(text)
        save_log(path, header, dispatch, counters, digests)
        ids = {r["req_id"] for r in rows if "req_id" in r}
        if all("error" not in r for r in rows):
            require(len(ids) == len(rows) and (dispatch.keys() | counters.keys() | digests.keys()) <= ids,
                    "duplicate or orphan request")
        for row in rows:
            if "error" not in row:
                try:
                    row.update(w8_route=header["w8_route"], int4_three_row=header["int4_three_row"])
                    if (args.require_token_ids or digests) and row["case"] != "cancel":
                        require(row["req_id"] in digests, "missing server token digest")
                        consumed, row["ids_sha256"] = digests[row["req_id"]]
                        require(consumed == row["completion_tokens"], "server token count mismatch")
                    validate(row, rows[0], counters)
                    check_dispatch(row, dispatch, header["int4_three_row"])
                except ERRORS as exc:
                    row["error"] = str(exc)
    except ERRORS as exc:
        for row in rows:
            row.setdefault("error", str(exc))
    for row in rows:
        if "error" in row:
            print(" ", row["case"], row["error"], flush=True)
    return rows


def summarize(rows, variants=VARIANTS, cases=CASES):
    """Separate reasoning-only continuations, transport controls, and exact visible answers."""
    result = {}
    for case in cases:
        group = {name: [r for r in rows if r["case"] == case and r["variant"] == name]
                 for name in variants}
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
            if valid and all("skipped_draft_rounds" in r for r in valid):
                stats["skipped_draft_rounds"] = sum(r["skipped_draft_rounds"] for r in valid)
                stats["steps"] = sum(r["steps"] for r in valid)
                stats["dispatch"] = {k: sum(r["dispatch"][k] for r in valid) for k in DISPATCH}
            result[case][name] = stats
            if case not in CONTROLS:
                stats.update(matches=sum(r["matches"] for r in valid),
                             reasoning_only=sum(r["reasoning_only"] for r in valid),
                             cached_tokens=[r["cached_tokens"] for r in valid], speedup={})
                keys = ("client_ms", "first_delta_ms", "first_content_ms", "server_ttft_ms",
                        "server_ms", "decode_tps")
                stats["median"] = {k: median(r[k] for r in valid) for k in keys
                                   if valid and all(r[k] is not None for r in valid)}
                for base in variants[:variants.index(name)]:
                    paired = list(zip(group[base], trials))
                    if paired and len(group[base]) == len(trials) and all(
                           a["pair"] == b["pair"] and a.get("matches") and b.get("matches")
                           and a["cached_tokens"] == b["cached_tokens"] for a, b in paired):
                        stats["speedup"][base] = median(a["client_ms"] / b["client_ms"] for a, b in paired)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "model", "assistant", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--route", choices=tuple(ROUTES.values()), default="narrow",
                        help="candidate prompt route, default narrow")
    parser.add_argument("--three-row", choices=THREE_ROW, default="off",
                        help="projection mode for both aligned k=2 servers, default off. Plain stays unchanged.")
    parser.add_argument("--baseline-three-row", choices=THREE_ROW,
                        help="override only k2_decode, e.g. off for a combined route and kernel change")
    parser.add_argument("--include-edits", action="store_true",
                        help="include C++ and JavaScript edit prompts (automatic with --route edit)")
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
    variants = ("plain", "k2_decode", "k2_" + args.route)
    cases = CASES
    if args.include_edits or args.route == "edit":
        cases = (*CASES[:-4], *EDIT_CASES, *CASES[-4:])
    plan = list(schedule(["server"], variants, args.pairs))
    sha = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    manifest = dict(options=vars(args), binary_sha256=sha, cases=cases, schedule=plan,
                    variants={k: settings(k, args.three_row, args.baseline_three_row) for k in variants})
    (args.out / "manifest.json").write_text(json.dumps(manifest, default=str, indent=2))
    rows = []
    for i, run in enumerate(plan, 1):
        print(f"[{i}/{len(plan)}] pair={run['pair']} {run['variant']}", flush=True)
        require(hashlib.sha256(args.binary.read_bytes()).hexdigest() == sha, "binary changed")
        batch = run_server(args, run, cases)
        raw = args.out / run["run_id"] / "requests.jsonl"
        raw.write_text("".join(json.dumps(r) + "\n" for r in batch))
        rows.extend(batch)
    summary = summarize(rows, variants, cases)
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
