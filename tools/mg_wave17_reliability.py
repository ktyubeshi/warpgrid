"""Loopback-only Muse Metal cancellation, recovery and stream isolation checks.

    python3 tools/mg_wave17_reliability.py --binary ./tools/mg_server_probe \\
      --model MODEL --assistant DF2 --k 15 --slots 2 --out NEW_DIR \\
      --require-id-range --seeds 17 29 41

Uses distinct synthetic inputs, greedy isolated references, and private
in-memory stream parsing. One fresh process per group. Output contains
hashes and diagnostic counters only. No tools are executed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import http.client
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import threading
import time

if __package__:
    from . import mg_wave17_api as api, mg_wave17_cache as cache, mg_wave17_server as srv
else:
    import mg_wave17_api as api, mg_wave17_cache as cache, mg_wave17_server as srv


MARKERS = ("quartz", "cobalt", "linen", "ember")
CITIES = ("Melbourne", "Oslo")
COLORS = ("red", "blue", "gold", "green")
SAMPLE = dict(temperature=0.7, top_p=0.95, top_k=40, min_p=0.0)
SIGNATURE = ("prompt_tokens", "prompt_sha256", "completion_tokens", "output_sha256",
             "finish_reason", "content_sha256", "reasoning_sha256", "tool_sha256")
MODEL = "Muse-Glimmer-1.5"


class Failure(ValueError):
    """Only constant diagnostic codes may leave the process."""


def check(condition, code):
    if not condition:
        raise Failure(code)


def payload(kind, tokens, seed=None):
    if kind in CITIES:
        body = api.fixture("required", MODEL, True)
        msg = body["messages"][0]
        msg["content"] = msg["content"].replace(CITIES[0], kind)
        return body
    if kind == "sample":
        text = ('Pick one of red, blue, gold, green. Return a single JSON object with one key "color" '
                'holding the chosen word in lower case. No other text and no Markdown.')
        tokens = 48
    else:
        text = ("Copy the entire source below verbatim. No explanation or Markdown.\nBEGIN\n"
                + "".join(f"const int {kind}_{i:03d} = {31*i+9};\n" for i in range(16+tokens//9))
                + "END\nExact copy:\n")
    return dict(model=MODEL, messages=[dict(role="user", content=text)], max_tokens=tokens,
                stream=True, chat_template_kwargs={"enable_thinking": False},
                **(dict(SAMPLE, seed=seed) if seed is not None else dict(temperature=0)))


def inspect(kind, raw):
    msg, finish, usage, duplicate = api.parse_response(raw, True)
    text, thought, calls = msg["content"], msg["reasoning"], msg["tool_calls"]
    n, g, cached = usage["prompt_tokens"], usage["completion_tokens"], usage["prompt_tokens_details"]["cached_tokens"]
    check(all(type(x) is int for x in (n, g, cached, usage["total_tokens"])) and n > 0 and g > 0
          and n + g == usage["total_tokens"],
          "usage")
    check("<atem:" not in text and "\ufffd" not in text + thought, "invalid_response_text")
    row = dict(kind=kind, prompt_tokens=n, completion_tokens=g, cached_tokens=cached, finish_reason=finish,
               content_sha256=srv.digest(text), reasoning_sha256=srv.digest(thought), tool_sha256=None)
    if kind in CITIES:
        check(finish == "tool_calls" and len(calls) == 1 and not duplicate, "tool_finish")
        check(not any(k + "_" in text + thought for k in MARKERS) and
              not any(k in text + thought for k in CITIES if k != kind), "foreign_tool_content")
        call = calls[0]
        function = call["function"]
        check(call["type"] == "function" and isinstance(call["id"], str) and call["id"].strip()
              and function["name"] == "get_weather", "tool_identity")
        args = api.load_json(function["arguments"])
        check(args == {"location": kind}, "tool_arguments")
        # The server generates transport-level call IDs independently.
        row["tool_sha256"] = srv.digest([function["name"], args])
    else:
        check(not calls and text.strip() and not thought.strip(), "missing_or_misrouted_text")
        if kind == "sample":
            check(finish in ("stop", "length"), "sample_finish")
            try:
                value = api.load_json(text)
            except ValueError:
                value = None
            ok = isinstance(value, dict) and set(value) == {"color"} and value["color"] in COLORS
            row.update(format_ok=ok, choice=COLORS.index(value["color"]) if ok else None)
        else:
            check(finish == "length" and kind + "_" in text and
                  not any(other+"_" in text for other in MARKERS if other != kind), "wrong_text_lane")
    return row


def post(port, timeout, body):
    conn = http.client.HTTPConnection(srv.HOST, port, timeout=timeout)
    response = None
    try:
        conn.connect()
        wire = conn.sock
        conn.request("POST", "/v1/chat/completions", api.encoded(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        check(response.status == 200 and response.getheader("Content-Type", "").startswith("text/event-stream"),
              "stream_status")
        return conn, wire, response
    except BaseException:
        if response is not None:
            response.close()
        conn.close()
        raise


def consume(kind, conn, wire, response):
    try:
        raw = response.read(4 << 20)
        check(len(raw) < (4 << 20), "oversize_response")
        usage = 0
        for line in raw.splitlines():
            if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                frame = api.load_json(line[5:].strip())
                check("error" not in frame and "warpgrid_loop" not in frame, "server_error")
                usage += frame.get("usage") is not None
                if frame["choices"]:
                    d = api.single_choice(frame)["delta"]
                    if "reasoning" in d and "reasoning_content" in d:
                        check(d["reasoning"] == d["reasoning_content"], "conflicting_thought_channels")
            else:
                check(not line or line.startswith((b":", b"data:")), "unexpected_sse_line")
        check(usage == 1, "missing_or_duplicate_usage")
        return inspect(kind, raw)
    finally:
        response.close()
        conn.close()


def active(state):
    return {s["slot_id"]: s for s in state["slots"] if s["active"]}


def wait(proc, port, timeout, condition, code):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        check(proc.poll() is None, "server_exited")
        state = srv.status(port)
        check(not state["requests"]["error"], "server_error_counter")
        if condition(state):
            return state
        time.sleep(.015)
    raise Failure(code)


def overlap(proc, port, args, expected, jobs):
    def live(state):
        slots = active(state)
        if len(slots) == expected and all(s["generated"] >= 2 for s in slots.values()):
            return True
        check(not any(f.done() for f in jobs), "no_decode_overlap")
        return False
    return active(wait(proc, port, args.timeout, live, "decode_overlap_timeout"))


def interrupted(proc, port, args, pool, cases, evidence):
    """First establish exactly one live decoder, then fill every other slot."""
    victim, peers, recovery = cases[0], cases[1:-1], cases[-1]
    conn, wire, response = post(port, args.timeout, victim[1])
    observed, jobs = [], []
    deadline = time.monotonic() + args.timeout
    try:
        def next_text():
            while time.monotonic() < deadline:
                line = response.readline(65537)
                check(line and len(line) <= 65536, "victim_truncated")
                if not line.startswith(b"data:"):
                    check(not line.strip() or line.startswith(b":"), "unexpected_sse_line")
                    continue
                data = line[5:].strip()
                check(data != b"[DONE]", "victim_ended")
                frame = api.load_json(data)
                check("error" not in frame and "warpgrid_loop" not in frame, "server_error")
                choice = api.single_choice(frame)
                delta = choice["delta"]
                check(not choice.get("finish_reason") and not delta.get("tool_calls"), "victim_finished")
                if delta.get("content"):
                    observed.append(delta["content"])
                    return
            raise Failure("victim_timeout")

        next_text()
        first = wait(proc, port, args.timeout, lambda s: len(active(s)) == 1, "victim_not_active")
        slot, = active(first)
        for kind, body in peers:
            jobs.append(pool.submit(consume, kind, *post(port, args.timeout, body)))
        while len(observed) < args.cancel_after:
            next_text()
        live = overlap(proc, port, args, args.slots, jobs)
        g = live[slot]["generated"]
        partial = "".join(observed)
        check(victim[0]+"_" in partial and not any(k+"_" in partial for k in MARKERS[1:])
              and 2 <= g < victim[1]["max_tokens"] - 1, "victim_not_decoding")
        evidence.update(victim_slot=slot, victim_generated=g, streamed_deltas=len(observed),
                        active_before_cancel=len(live))
        # Close the actual SSE connection, including the response's buffered
        # socket reference, while the worker still has output to produce.
        wire.shutdown(socket.SHUT_RDWR)
    finally:
        response.close()
        conn.close()

    def released(state):
        check(not any(f.done() for f in jobs), "peer_finished_before_reuse")
        return (state["requests"]["cancelled"] == 1 and slot not in active(state)
                and len(active(state)) == args.slots - 1)
    wait(proc, port, args.timeout, released, "cancel_not_observed")
    jobs.append(pool.submit(consume, recovery[0], *post(port, args.timeout, recovery[1])))
    resumed = overlap(proc, port, args, args.slots, jobs)
    check(slot in resumed, "victim_slot_not_reused")
    evidence["active_after_reuse"] = len(resumed)
    return [dict(kind=victim[0], finish_reason="cancelled")] + [f.result(timeout=args.timeout) for f in jobs]


@contextmanager
def launch(args, cfg):
    # C and D expose different launcher helpers. Reuse the common loopback,
    # process lock, status, startup-width and request diagnostic validators.
    srv.check_idle()
    with socket.socket() as sock:
        sock.bind((srv.HOST, 0))
        port = sock.getsockname()[1]
    binary = args.binary
    check(srv.sha(binary) == cfg["binary_sha256"], "binary_changed")
    command = [binary, "--host", srv.HOST, "--port", str(port), "--model", args.model,
               "--max-slots", str(args.slots), "--max-seq-len", str(args.context), "--max-chunk", str(args.chunk)]
    if args.assistant:
        command.extend(["--dflash2", args.assistant, "--draft-k", str(args.k)])
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OTEL_", "WARPGRID_"))}
    env.update(cfg["env"])
    root = binary.parent.parent if binary.parent.name == "tools" else binary.parent
    lines = []
    with subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                          stdin=subprocess.DEVNULL, text=True, errors="replace") as proc:
        def drain():
            for line in proc.stderr:
                if line.startswith(("[mg-", "[warpgrid] MuseGlimmer DFlash2 loaded:")):
                    lines.append(line)
        reader = threading.Thread(target=drain)
        reader.start()
        try:
            state = srv.idle_status(proc, args, port, 0)
            check(state["backend"] == "metal" and state["max_slots"] == args.slots
                  and state["max_seq_len"] == args.context and state["dflash2_enabled"] == bool(args.assistant),
                  "startup_geometry")
            yield proc, port, lines
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
            finally:
                reader.join()
    check(proc.returncode == 0, "shutdown_failure")


def statuses(rows, cases, state, context):
    entries = {x["req_id"]: x for x in state["recent_requests"]}
    check(len(entries) == len(state["recent_requests"]) == len(rows) == len(cases), "request_count")
    for i, (row, (_, body)) in enumerate(zip(rows, cases), 1):
        e = entries[f"req-{i}"]
        cancelled = row["finish_reason"] == "cancelled"
        check(e["cancelled"] is cancelled and not e["error"] and e["finish_reason"] == row["finish_reason"],
              "wrong_terminal_status")
        for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
            check(type(e[key]) is int and (cancelled or row[key] == e[key]), "usage_disagreement")
            row[key] = e[key]
        p, g, m = row["prompt_tokens"], row["completion_tokens"], body["max_tokens"]
        check(p > 0 and p + m <= context and row["cached_tokens"] == 0 and 0 < g <= m
              and (2 <= g < m if cancelled else row["finish_reason"] != "length" or g == m), "request_limits")
        check(0 < e["ttft_ms"] <= e["total_ms"] and math.isfinite(e["total_ms"]), "request_latency")
        row.update(req=i, request_sha256=srv.digest(body), max_tokens=m)


def diagnostics(lines, cfg, rows, cases, state, args, evidence):
    """Join only numeric request IDs. A discarded verification has no committed tokens."""
    filtered, meta, discarded = [], {"logits": {}, "cache": {}, "range": {}}, None
    for line in lines:
        if line.startswith(("[mg-cache]", "[mg-logits]")):
            key, fields = cache.read_event(line)
        elif line.startswith("[mg-id-range]"):
            key = "range"
            pairs = line.split()[1:]
            fields = {k: int(v) for k, v in (p.split("=") for p in pairs)}
            check(len(fields) == len(pairs) and set(fields) == {"req", "count", "vocab", "invalid"}, "range_fields")
        else:
            if line.startswith("[mg-round]"):
                items = line.split()[1:]
                rd = dict(p.split("=") for p in items)
                check(len(rd) == len(items) and not (discarded and int(rd["req"]) == 1), "round_after_cancel")
                if rd["source"] == "cancel":
                    check(rd["req"] == "1" and "victim_slot" in evidence and rd["end"] == "none"
                          and rd["limit"] == "cancel" and rd["accepted"] == rd["committed"] == "0",
                          "bad_discard")
                    discarded = rd
                    continue
            filtered.append(line)
            continue
        n = fields["req"]
        check(n not in meta[key], "duplicate_probe")
        meta[key][n] = fields
    cap, by_req, ids = srv.parse_lines(filtered, cfg)
    expected = set(range(1, len(rows)+1))
    check(cap == (cfg["requested_k"] or 0) and set(by_req) <= expected, "unexpected_verification")
    check(expected == set(ids) == set(meta["logits"]) == set(meta["cache"]), "incomplete_probe")
    if meta["range"] or args.require_id_range:
        check(set(meta["range"]) == expected, "incomplete_id_range")
    for row, (_, body) in zip(rows, cases):
        n = row["req"]
        logit, old, rng = meta["logits"][n], meta["cache"][n], meta["range"].get(n)
        trace, tokens = by_req.get(n, []), ids[n]
        slot, g = old["slot"], row["completion_tokens"]
        check(0 <= slot < args.slots and all(r["slot"] == slot for r in trace), "wrong_slot")
        check(old["source"] == "none" and old["reason"] == "cold" and old["ds_start"] == -1
              and all(old[k] == 0 for k in ("committed", "hwm", "lcp", "hit", "ds_end")), "stale_cache")
        check(logit["count"] > 1 and logit["finite"] == 1 and 0 <= logit["argmax"] < logit["count"],
              "invalid_first_logits")
        check(int(tokens["count"]) == g and int(tokens["prompt_count"]) == row["prompt_tokens"], "ids_count")
        row.update(slot=slot, prompt_sha256=tokens["prompt_sha256"], output_sha256=tokens["sha256"],
                   invalid_ids=None if rng is None else rng["invalid"], configured_k=cap)
        if rng:
            check(rng["count"] == g and rng["vocab"] == logit["count"] and rng["invalid"] == 0, "id_range")
        # The worker can commit ahead of HTTP disconnect detection. Use the
        # request's actual budget for that check and keep the consumed ID count.
        cancelled = row["finish_reason"] == "cancelled"
        target = dict(row)
        if cancelled:
            target.update(completion_tokens=body["max_tokens"], finish_reason="length")
            check(all(r["end"] == "none" for r in trace), "cancel_too_late")
        geometry = argparse.Namespace(tokens=body["max_tokens"], concurrency=args.slots, context=args.context)
        srv.observed(target, trace, cap, geometry)
        if cancelled and discarded:
            # Discarded dispatches are excluded from all speculative counters.
            fields = ("i", "pos", "remaining", "planned", "actual", "verified", "rows", "slot")
            rd = {k: int(discarded[k]) for k in fields}
            start = row["prompt_tokens"]
            earliest = trace[-1]["pos"] + trace[-1]["committed"] if trace else start
            check(rd["slot"] == slot and rd["i"] == len(trace) and rd["pos"] >= earliest
                  and rd["remaining"] == start + geometry.tokens - 1 - rd["pos"]
                  and 0 < rd["verified"] <= rd["actual"] <= cap and 0 < rd["planned"] <= cap
                  and rd["rows"] == rd["verified"] + 1 <= rd["remaining"], "cancel_geometry")
            if cfg["policy"] == "elastic":
                b = int(discarded["elastic_b"])
                check(1 <= b <= args.slots and int(discarded["elastic_k"]) == rd["verified"]
                      and discarded["elastic_mode"] == ("solo_adaptive" if b == 1 else "batch_elastic")
                      and rd["verified"] <= rd["planned"] <= (15 if b == 1 else 3 if b == 2 else 2),
                      "cancel_elastic")
            evidence["discarded_width"] = rd["verified"]
        check(bool(trace) == bool(cap) and all(r["source"] not in ("history", "ngram") for r in trace),
              "unobserved_route")
        if cap and "seed" in body:
            check(any(r["source"] == "sampled" for r in trace), "unobserved_sampled_route")
        row.update({k: target[k] for k in (*srv.SPEC, "committed", "widths")})
        row["batch_steps"] = sum(r["source"] == "batch" for r in trace)
    check(all(sum(row[k] for row in rows) == state["speculative"][k] for k in srv.SPEC), "spec_totals")
    check(len({r["prompt_sha256"] for r in rows}) == len(rows), "duplicate_prompt")
    check(len({r["slot"] for r in rows[:args.slots]}) == min(len(rows), args.slots), "aliased_slots")
    if "victim_slot" in evidence:
        check(rows[0]["slot"] == evidence["victim_slot"] == rows[-1]["slot"], "wrong_recovery_slot")


def batch(args, cfg, cases, record, cancel=False):
    with ThreadPoolExecutor(args.slots) as pool, launch(args, cfg) as (proc, port, lines):
        if cancel:
            rows = interrupted(proc, port, args, pool, cases, record)
        else:
            # Numeric IDs are assigned before the server sends the SSE headers.
            jobs = [pool.submit(consume, k, *post(port, args.timeout, body)) for k, body in cases]
            if len(jobs) > 1:
                record["active_together"] = len(overlap(proc, port, args, len(jobs), jobs))
            rows = [j.result(timeout=args.timeout) for j in jobs]

        def finished(st):
            r = st["requests"]
            check(r["total"] <= len(cases) and r["cancelled"] <= int(cancel), "extra_request_or_cancel")
            return r["total"] == len(cases) and not r["active"] and not r["pending"] and not active(st)
        state = wait(proc, port, args.timeout, finished, "release_timeout")
        check(state["requests"]["cancelled"] == int(cancel), "cancel_count")
    statuses(rows, cases, state, args.context)
    record["rows"] = rows
    diagnostics(lines, cfg, rows, cases, state, args, record)
    return rows


def differences(reference, row):
    return [k for k in SIGNATURE if reference[k] != row[k]]


def reason(exc):
    return str(exc) if type(exc) is Failure else type(exc).__name__


def run(args, cfg, report):
    def group(name, cases, cancel=False, refs=None):
        record = dict(group=name, passed=False)
        report["groups"].append(record)
        print(f"starting {name} ({len(cases)} requests)", flush=True)
        try:
            rows = batch(args, cfg, cases, record, cancel)
            if refs is not None:
                for row in rows[int(cancel):]:
                    ref = refs.get(row["kind"])
                    row["differences"] = differences(ref, row) if ref else ["missing_reference"]
                check(all(not row["differences"] for row in rows[int(cancel):]), "reference_mismatch")
            record["passed"] = True
            return rows
        except Exception as exc:
            record["error"] = reason(exc)
            return []
        finally:
            print(name, record.get("error", "ok"), flush=True)
            write_report(args, report)

    def case(kind, seed=None):
        return kind, payload(kind, args.tokens, seed)
    peers = MARKERS[1:args.slots]
    cities = CITIES[:args.slots]
    refs = {}
    for i, kind in enumerate(peers + cities):
        for row in group(f"reference-{i}", [case(kind)]):
            refs[kind] = row
    victim = MARKERS[0], payload(MARKERS[0], 2*args.tokens)
    group("disconnect-reuse", [victim, *map(case, peers), case(CITIES[0])], True, refs)
    if args.slots > 1:
        group("tool-pair", list(map(case, cities)), refs=refs)
    report["greedy_passed"] = all(r["passed"] for r in report["groups"])
    summary = report["sampling"]
    if not args.seeds or not report["greedy_passed"]:
        return report["greedy_passed"]

    greedy = group("sample-greedy", [case("sample")])
    if not greedy or not greedy[0]["format_ok"] or greedy[0]["finish_reason"] != "stop":
        summary.update(status="greedy_failed")
        return False
    samples = []
    for seed in args.seeds:
        samples.extend(group(f"sample-{seed}", [case("sample", seed)]))
    # Replay the first seed in a fresh process, outside the distribution denominator.
    replay = group("sample-replay", [case("sample", args.seeds[0])])
    complete = len(samples) == len(args.seeds)
    diff = differences(samples[0], replay[0]) if complete and replay else ["missing_sample"]
    stable = all(s["prompt_sha256"] == greedy[0]["prompt_sha256"] for s in samples)
    stops = sum(s["finish_reason"] == "stop" for s in samples)
    formats = sum(s["format_ok"] for s in samples)
    counts = [sum(s["choice"] == i for s in samples) for i in range(len(COLORS))]
    ok = complete and not diff and stable and stops == formats == len(samples)
    summary.update(status="passed" if ok else "failed", observed=len(samples), stop_count=stops,
                   format_count=formats, choice_counts=counts, replay_differences=diff, stable_prompt=stable)
    return ok


def write_report(args, report):
    tmp = args.out / ".pending"
    # Anonymize the fixed fixture labels too. Never include arbitrary exceptions,
    # source paths, raw prompts, response fragments, tool IDs, or server stderr.
    safe = dict(report)
    names = MARKERS + CITIES + ("sample",)
    safe["groups"] = [dict(g, rows=[dict(r, kind=names.index(r["kind"])) for r in g.get("rows", [])])
                      for g in report["groups"]]
    tmp.write_text(json.dumps(safe, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.out / "reliability.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("binary", "model", "assistant", "out"):
        parser.add_argument("--"+key, type=Path, required=key != "assistant")
    parser.add_argument("--policy", choices=("fixed", "elastic"), default="fixed")
    parser.add_argument("--k", type=int, choices=range(1, 16))
    parser.add_argument("--slots", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--tokens", type=int, default=256, help="text peer budget, doubled for interrupted stream")
    parser.add_argument("--cancel-after", type=int, default=16, help="nonempty text fragments")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--require-id-range", action="store_true", help="require optional mg-id-range probe")
    parser.add_argument("--seeds", nargs="+", type=int, help="optional distinct uint32 seeds after greedy success")
    args = parser.parse_args(argv)
    if (bool(args.assistant) != bool(args.k) or (not args.assistant and args.policy != "fixed")
            or args.policy not in srv.POLICIES):
        parser.error("use --assistant with --k and a policy supported by this tree, or omit both for plain")
    if (not 2 <= args.cancel_after < args.tokens or not 1 <= args.chunk <= args.context
            or args.context <= max(2*args.tokens, 256) or not 0 < args.timeout < math.inf):
        parser.error("invalid timing or token budgets")
    if args.seeds and (not all(0 <= s < 2**32 for s in args.seeds) or len(set(args.seeds)) != len(args.seeds)
                       or len(args.seeds) < 2):
        parser.error("supply two or more distinct uint32 seeds")
    report = dict(version=1, passed=False, groups=[], slots=args.slots, context=args.context, chunk=args.chunk,
                  cancel_after=args.cancel_after, peer_tokens=args.tokens, require_id_range=args.require_id_range,
                  overlapping_requests=args.slots > 1,
                  sampling=dict(status="blocked" if args.seeds else "disabled", seeds=args.seeds, settings=SAMPLE))
    try:
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        with srv.exclusive():
            args.model = args.model.resolve()
            args.binary = args.binary.resolve()
            if args.assistant:
                args.assistant = args.assistant.resolve()
            spec = f"test:{args.k}:{args.policy}" if args.assistant else "test:plain"
            settings = argparse.Namespace(variants=[spec], binary=args.binary, binary_for=[],
                                          env=["test:PREFIX_SNAPS=off"])
            cfg = srv.variants(settings)["test"]
            print("fingerprinting inputs", flush=True)
            report.update(model_sha256=srv.fingerprint(args.model), runner_sha256=srv.sha(Path(__file__)),
                          assistant_sha256=srv.fingerprint(args.assistant) if args.assistant else None,
                          **{k: cfg[k] for k in ("env", "binary_sha256", "policy", "requested_k")})
            report["passed"] = run(args, cfg, report)
            observed = [r.get("invalid_ids") for g in report["groups"] for r in g.get("rows", [])]
            checked = all(g.get("rows") for g in report["groups"]) and bool(observed) and None not in observed
            report.update(id_range_checked=checked, invalid_ids_total=sum(observed) if checked else None)
            write_report(args, report)
    except Exception as exc:
        print("setup or reporting failed", reason(exc), flush=True)
        return 2
    print("passed" if report["passed"] else "failed", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
