"""Verify one-slot INT4 tree editing sessions, then time identical local SSE requests.

First use --probe with tools/mg_server_probe. Then use --reference <probe output>
with the ordinary server. Build both before probing. The probe pins the sibling
warpgrid binary (override with --timing-binary) and replays each edit on a
new server. Each timing pair uses an independent process for every condition.
Pair tree7-single with tree7-gpu to compare the device walk on identical edits.
Use --prompt-only in both runs to omit the last assistant projection on
tree7-single. Add --prefill-merge in both runs to fold assistant writes into
the next prompt chunk on that route. Only the probe can count actual waits.
The CLI audit separately checks the number of command buffer waits.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import socket
from statistics import median
import subprocess
import sys
import time
from types import SimpleNamespace

if __package__:
    from . import mg_tree_bench as bench, mg_wave17_api as api, mg_wave17_cache as cache
    from . import mg_wave17_edits as edits, mg_wave17_long as long
    from . import mg_wave17_reliability as rel, mg_wave17_server as srv
else:
    import mg_tree_bench as bench, mg_wave17_api as api, mg_wave17_cache as cache
    import mg_wave17_edits as edits, mg_wave17_long as long
    import mg_wave17_reliability as rel, mg_wave17_server as srv

check = rel.check
MODES = {"chain7": "off", "tree7-cpu": "cpu", "tree7-gpu": "gpu"}
DEFAULT_MODES = tuple(MODES)
MODES["tree7-single"] = "gpu"
# A timed run has access to these observations, excluding raw IDs and logits.
WIRE = ("request_sha256", "prompt_sha256", "prompt_count", "generated", "finish",
        "content_sha256", "reasoning_content_sha256", "cached", "spec")
TILES = ("short_tiled_prefill", "append_tiled_prefill", "partial_tiled_prefill")
PROMPT_ONLY = srv.PREFIX+"TREE_PROMPT_ONLY"
PREFILL_MERGE = srv.PREFIX+"TREE_PREFILL_MERGE"


@dataclass(frozen=True)
class Case:
    name: str
    turn: cache.Turn
    fix: edits.Fix = None

    @property
    def budget(self):
        return self.turn.body["max_tokens"]


def cases(args, encode):
    """Teacher-force the canonical edits so every process sees the same history."""
    main = []

    def visit(i, turn, fix, _):
        main.append(Case(f"edit{i:02d}", turn, fix))
        return fix.answer

    edits.exchange(args, encode, visit)
    if args.append_only:
        return main, [], []
    prior = main[-1]
    tail, fix = prior.turn, prior.fix
    replacement = edits.Fix(fix.op, 100 + (fix.value-99) % 900)
    messages = tail.body["messages"]
    revised = dict(tail.body, messages=messages[:-1] + [cache.user(
        messages[-1]["content"].replace(f"x {fix.op} {fix.value}", f"x {fix.op} {replacement.value}"))])
    main.extend([Case("repeat", tail, fix), Case("revise", cache.Turn(revised, encode(revised)), replacement),
                 Case("return", tail, fix)])
    check(main[-2].turn.ids != tail.ids, "identical_revision")
    extra, fallback = [], []
    if args.probe and not args.edits_only:
        interrupt = rel.payload("interrupt", 384)
        interrupt["messages"] = messages + [dict(role="assistant", content=fix.answer)] + interrupt["messages"]
        extra = [Case("cancel", cache.Turn(interrupt, encode(interrupt))), Case("resume", tail, fix)]
        for name, body in [("sample", rel.payload("sample", 48, args.seed)),
                           ("schema", api.fixture("schema", rel.MODEL, True)),
                           ("tail", dict(tail.body, max_tokens=8))]:
            fallback.append(Case(name, cache.Turn(body, encode(body))))
    check(all(0 < len(c.turn.ids) <= args.context-c.budget for c in main+extra+fallback), "context")
    return main, extra, fallback


def configuration(binary_sha, engine, fine, probe, direct=False, prompt_only=False, prefill_merge=False):
    env = dict(PREFIX_SNAPS="off", OPT_PROFILE="m3_ultra", SPEC_POLICY="fixed", W8_ROUTE="off",
               PREPACK="off", INPLACE_REUSE="exact+tiled", TREE_MODE=MODES[engine], TREE_NODES="7")
    env.update({k.upper(): "1" for k in TILES})
    if engine == "tree7-single":
        env["TREE_GPU_WALK"] = "1"
    if prompt_only:
        check(engine == "tree7-single", "prompt_only_requires_tree7-single")
        env["TREE_PROMPT_ONLY"] = "1"
    if prefill_merge:
        check(engine == "tree7-single", "prefill_merge_requires_tree7-single")
        env["TREE_PREFILL_MERGE"] = "1"
    if fine:
        env["FINE_APPEND"] = "1"
    if direct:
        env.update(DIRECT32_APPEND="1", DIRECT64_APPEND="1")
    if probe:
        env.update(WIDTH_TRACE="1", PROBE_PREFILL_TRACE="1", TRACE_DISPATCH="1", SERVER_DIAG="1")
    return dict(binary_sha256=binary_sha, mode=MODES[engine], walk=engine == "tree7-single",
                fine=fine, direct=direct,
                env={srv.PREFIX+k: v for k, v in env.items()})


def stream(port, timeout, case):
    started = time.perf_counter()
    conn, wire, response = rel.post(port, timeout, case.turn.body)
    raw, visible, first, usage = bytearray(), [], None, 0
    try:
        while True:
            line = response.readline(65537)
            elapsed = 1000*(time.perf_counter()-started)
            check(0 < elapsed <= 1000*timeout and line and len(line) <= 65536
                  and len(raw)+len(line) <= 4 << 20, "broken_stream")
            raw.extend(line)
            if not line.startswith(b"data:"):
                check(not line.strip() or line.startswith(b":"), "invalid_sse_line")
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                # Time through DONE. Still check for a duplicate frame or a late delta.
                check(not response.read(65537).strip(), "late_sse")
                break
            frame = api.load_json(data)
            check("error" not in frame and "warpgrid_loop" not in frame, "stream_error")
            usage += frame.get("usage") is not None
            if frame.get("choices"):
                choice = api.single_choice(frame)
                delta = choice["delta"]
                check(not delta.get("tool_calls") and ("reasoning" not in delta or "reasoning_content" not in delta
                      or delta["reasoning"] == delta["reasoning_content"]), "channel_conflict")
                if delta.get("content"):
                    check(isinstance(delta["content"], str), "nontext_delta")
                    visible.append(elapsed)
                    if first is None and delta["content"].strip():
                        first = elapsed
                if case.name == "cancel" and len(visible) >= 4:
                    active = rel.active(srv.status(port))
                    check(set(active) == {0} and not choice.get("finish_reason")
                          and 2 <= active[0]["generated"] < case.budget-8, "cancel_not_live")
                    wire.shutdown(socket.SHUT_RDWR)
                    return dict(finish="cancelled", at_generation=active[0]["generated"], events=len(visible))
    finally:
        response.close()
        conn.close()
    check(case.name != "cancel" and usage == 1, "cancel_missed_or_usage")
    msg, finish, stats, duplicate = api.parse_response(bytes(raw), True)
    p, g = stats["prompt_tokens"], stats["completion_tokens"]
    hit = stats["prompt_tokens_details"]["cached_tokens"]
    text, thought = msg["content"], msg["reasoning"]
    check(all(type(n) is int for n in (p, g, hit, stats["total_tokens"])) and p+g == stats["total_tokens"]
          and finish in ("length", "stop") and "\ufffd" not in text+thought and "<atem:" not in text,
          "bad_response")
    row = dict(finish=finish, prompt_count=p, generated=g, cached=hit, events=len(visible),
               visible_ms=first, http_ms=elapsed,
               gaps_ms=[b-a for a, b in zip(visible, visible[1:])],
               content_sha256=hashlib.sha256(text.encode()).hexdigest(),
               reasoning_content_sha256=hashlib.sha256(thought.encode()).hexdigest())
    if case.fix:
        row.update(case.fix.score(text))
        check(row["code_correct"] and row["one_line"] and first is not None and finish == "stop" and not duplicate,
              "incorrect_edit")
    elif case.name == "schema":
        checks, _ = api.inspect_message("schema", msg, finish, duplicate)
        check(all(checks.values()), "invalid_schema_response")
    elif case.name == "sample":
        check(text.strip() and not thought.strip(), "invalid_sample_response")
        try:
            choice = api.load_json(text)
        except ValueError:
            choice = None
        row["sample_format_ok"] = (isinstance(choice, dict) and set(choice) == {"color"}
                                   and choice["color"] in rel.COLORS)
    return row


def settle(proc, port, timeout, number, cancellations, rejected=0):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        check(proc.poll() is None, "server_exited")
        state = srv.status(port)
        q = state["requests"]
        check(q["total"] <= number+rejected and q["error"] <= rejected
              and q["cancelled"] <= cancellations, "extra_request_or_error")
        if q["total"] == number+rejected and not q["active"] and not q["pending"] and not rel.active(state):
            check(q["cancelled"] == cancellations and q["error"] == rejected, "wrong_terminal_counts")
            return state
        time.sleep(.015)
    raise rel.Failure("settle_timeout")


def status_row(row, state, case, number, before):
    recent = state["recent_requests"][0]
    cancelled = case.name == "cancel"
    check(recent["req_id"] == f"req-{number}" and recent["cancelled"] is cancelled
          and not recent["error"] and recent["finish_reason"] == row["finish"], "wrong_request_terminal")
    for dst, key in (("prompt_count", "prompt_tokens"), ("cached", "cached_tokens"), ("generated", "completion_tokens")):
        check(type(recent[key]) is int and row.setdefault(dst, recent[key]) == recent[key], "status_usage")
    p, g = row["prompt_count"], row["generated"]
    check(0 <= row["cached"] <= p == len(case.turn.ids) and 0 < g <= case.budget
          and (2 <= g < case.budget if cancelled else row["finish"] != "length" or g == case.budget),
          "invalid_request_length")
    check(0 < recent["ttft_ms"] <= recent["total_ms"] and math.isfinite(recent["total_ms"]), "engine_clock")
    spec = {k: state["speculative"][k]-before[k] for k in srv.SPEC}
    check(all(type(v) is int and v >= 0 for v in spec.values()), "bad_spec_counters")
    row.update(req=number, case=case.name, slot=0, prompt_sha256=case.turn.digest, spec=spec,
               recomputed=p-row["cached"], request_sha256=srv.digest(case.turn.body),
               ttft_ms=recent["ttft_ms"], engine_ms=recent["total_ms"], spec_steps=spec["steps"])
    if number == 1:
        check(not row["cached"], "nonempty_cold")


def fields(line):
    parts = line.split()[1:]
    data = dict(s.split("=", 1) for s in parts)
    check(len(data) == len(parts), "duplicate_log_key")
    return data


def evidence(lines, cfg, probe, size):
    bench.check_walk_startup(lines, cfg.get("walk", False))
    startup = [fields(s) for s in lines if s.startswith("[mg-tree-startup]")]
    check(len(startup) == 1, "tree_startup_count")
    header = startup[0]
    mode, live = cfg["mode"], cfg["mode"] != "off"
    check(header["requested"] == header["effective"] == mode and header["nodes"] == header["depth"] == "7"
          and header["reason"] == ("ok" if live else "off") and int(header["capacity"]) >= 8
          and (int(header["scratch_bytes"]) > 0 if live else header["scratch_bytes"] == "0"), "tree_startup")
    expected = [f"[mg-startup] {k}=1 requested=1" for k in TILES]
    if cfg["fine"]:
        expected.append("[mg-startup] fine_append=1 requested=1")
    if cfg["direct"]:
        expected.extend(f"[mg-startup] direct{k}_append=1 requested=1" for k in (32, 64))
    expected.append("[mg-startup] inplace_reuse=exact+tiled requested=exact+tiled")
    startup = [s.strip() for s in lines if s.startswith("[mg-startup]")]
    w8 = [s for s in startup if s.startswith("[mg-startup] w8_route=")]
    if probe:
        settings = fields(only(w8))
        check(settings["w8_route"] == settings["int4_three_row"] == "off"
              and settings["draft_k"] == "7" and settings["quant_format"] == "int4", "diagnostic_profile")
    check(not w8 or probe, "unexpected_diagnostics")
    check([s for s in startup if s not in w8] == expected, "prefill_startup")
    cap, _, _ = srv.parse_lines([s for s in lines if not s.startswith(("[mg-round]", "[mg-ids]"))],
                                dict(requested_k=7, legacy=False, policy="fixed"))
    check(cap == 7, "startup_width")
    grouped = [defaultdict(list) for _ in range(size)]
    active = sequence = 0
    prompt_only = cfg.get("walk") and cfg["env"].get(PROMPT_ONLY) == "1"
    merge = cfg.get("walk") and cfg["env"].get(PREFILL_MERGE) == "1"
    seen_prompt = seen_merge = False
    for s in lines:
        if s.startswith("[mg-tree-prefill-config"):
            check(merge and not active and not seen_merge
                  and s.strip() == "[mg-tree-prefill-config] requested=1 enabled=1", "unexpected_merge_startup")
            seen_merge = True
            continue
        if s.startswith("[mg-tree-prefill-merge"):
            check(probe and seen_merge and active and not grouped[active-1]["dispatch"]
                  and not grouped[active-1]["walk"] and not grouped[active-1]["logits"], "unbound_merge")
            data = fields(s)
            check(s.split()[0] == "[mg-tree-prefill-merge]" and set(data) == {"req", "pos", "rows", "final"}
                  and all(v.isascii() and v.isdigit() for v in data.values()), "bad_merge")
            event = {k: int(v) for k, v in data.items()}
            previous = grouped[active-1]["prefill"]
            check(previous and event["req"] == active and previous[-1]["rows"] == 2048
                  and previous[-1]["pos"] + 2048 == event["pos"], "wrong_merge_order")
            grouped[active-1]["merge"].append(event)
            continue
        if s.startswith("[mg-tree-prompt-only"):
            check(prompt_only and not active and not seen_prompt
                  and s.strip() == "[mg-tree-prompt-only] requested=1 eligible=1", "unexpected_prompt_startup")
            seen_prompt = True
            continue
        if s.startswith("[mg-prompt-terminal]"):
            check(probe and prompt_only and active
                  and grouped[active-1]["walk"] and not grouped[active-1]["dispatch"]
                  and not grouped[active-1]["terminal"], "unexpected_prompt_terminal")
            data = fields(s)
            check(s.split()[0] == "[mg-prompt-terminal]"
                  and set(data) == {"req", "prompt", "start", "end", "count", "stop"}
                  and all(v.isascii() and v.isdigit() for v in data.values()), "bad_prompt_terminal")
            event = {k: int(v) for k, v in data.items()}
            check(event["req"] == active, "unbound_prompt_terminal")
            grouped[active-1]["terminal"].append(event)
            continue
        if s.startswith("[mg-tree-walk-round]"):
            check(probe and cfg.get("walk") and active and not grouped[active-1]["dispatch"]
                  and not grouped[active-1]["terminal"], "unbound_walk")
            event = {k: int(v) for k, v in fields(s).items()}
            check(sequence < event["seq"] <= 0xffffffff and event["gpu"] == 1
                  and 1 <= event["count"] <= 8 and event["deferred"] in (0, 1), "bad_walk")
            sequence = event["seq"]
            grouped[active-1]["walk"].append(event)
            continue
        if s.startswith(("[mg-short-", "[mg-fine-append]", "[mg-direct-append]")):
            check(probe and active, "unbound_tile")
            grouped[active-1]["tiles"].append(s.strip().encode())
        elif s.startswith(("[mg-round]", "[mg-id-range]", "[mg-dispatch]", "[mg-cache]", "[mg-ids]",
                           "[mg-logits]", "[mg-prefill]")):
            check(probe, "probe_evidence_in_timing")
            if s.startswith(("[mg-round]", "[mg-id-range]", "[mg-dispatch]")):
                kind = s.split()[0][4:-1]
                item = {k: v if k in ("source", "limit", "end", "tree_reason") else int(v)
                        for k, v in fields(s).items()}
            else:
                kind, item = cache.read_event(s)
            i = int(item["req"])
            check(1 <= i <= size, "orphan_diagnostic")
            if kind == "cache":
                check(i == active+1, "cache_admission_order")
                if (prompt_only or merge) and active:
                    check(grouped[active-1]["dispatch"], "overlapping_prompt_requests")
                active = i
            if (prompt_only or merge) and kind == "dispatch":
                check(i == active, "unbound_prompt_release")
            grouped[i-1][kind].append(item)
    check(not merge or seen_merge, "missing_merge_startup")
    check(not prompt_only or seen_prompt, "missing_prompt_startup")
    return grouped, int(header["scratch_bytes"])


def rounds(row, case, log, mode, context):
    items = list(log["round"])
    cancelled = case.name == "cancel"
    discarded = items.pop() if items and items[-1]["source"] == "cancel" else None
    p, g, budget = row["prompt_count"], row["generated"], case.budget
    special = case.name in ("sample", "schema")
    check(not discarded or cancelled, "unexpected_discard")
    target = dict(prompt_tokens=p, completion_tokens=budget if cancelled else g,
                  finish_reason="length" if cancelled else row["finish"])
    srv.observed(target, items, 7, SimpleNamespace(tokens=budget, concurrency=1, context=context))
    consumed, branched, live = 0, 0, 0
    for r in items:
        k = min(7, r["remaining"]-1)
        tree = not special and k == 7 and mode != "off"
        check(r["slot"] == 0 and r["planned"] == 7 and r["verified"] == r["actual"] == k
              and r["pos"] == p+consumed and (not cancelled or r["end"] == "none"), "unexplained_round")
        check(r["end"] in ("none", "eos", "length") and r["limit"] == ("none" if k == 7 else "budget"),
              "round_finish_or_limit")
        if tree:
            depth, branches = r["tree_depth"], r["tree_branches"]
            check(r["source"] == "tree_"+mode and r["tree_reason"] == "ok" and 1 <= depth <= 7
                  and 0 <= branches <= 3 and (branches or depth == 7)
                  and r["committed"] == r["accepted"]+1 <= depth+1, "wrong_tree_route_or_commit")
            branched += branches > 0
            live += 1
        else:
            allowed = ("off",) if mode == "off" else ("sampling",) if special else ("budget", "tail")
            check(r["source"] == ("sampled" if special else "chained")
                  and r["tree_reason"] in allowed, "wrong_fallback")
        consumed += r["committed"]
    if discarded:
        r = discarded
        check(r["slot"] == 0 and r["i"] == len(items) and r["pos"] == p+consumed
              and r["remaining"] == budget-1-consumed and r["rows"] == 8 <= r["remaining"]
              and r["actual"] == r["planned"] == r["verified"] == 7 and r["limit"] == "cancel"
              and r["accepted"] == r["committed"] == 0 and r["end"] == "none", "bad_discard")
    if cancelled:
        check(items and g <= consumed+1 < budget, "cancel_after_terminal")
    elif case.name != "schema":
        if case.name in ("sample", "tail"):
            check(items, "missing_fallback_round")
        check(consumed == g-1 or consumed == g-2 == budget-2, "missing_verification")
        check(g == 1 or (items and (items[-1]["end"] != "none") == (consumed == g-1)), "missing_finish")
    else:
        check(not items, "constrained_verification")
    check({k: target[k] for k in srv.SPEC} == row["spec"], "counter_mismatch")
    counts = Counter(r["source"] for r in items)
    dispatch = only(log["dispatch"])
    check(dispatch["light_df2_chained_calls"] == counts["chained"]+int(bool(discarded) and mode == "off"),
          "chained_dispatch_mismatch")
    check(dispatch["tree_split_calls"] == 0 and dispatch["light_int4_three_row_down_calls"] == 0
          and dispatch["light_int4_three_row_o_calls"] == 0, "unexpected_split_or_narrow")
    for route in ("tree_cpu", "tree_gpu"):
        # A verifier returning successfully just before a disconnect counts
        # as an engine call but can be discarded before request publication.
        extra = int(bool(discarded) and route == "tree_"+mode)
        check(counts[route] <= dispatch[route+"_calls"] <= counts[route]+extra, "tree_dispatch_mismatch")
    row.update(tree_rounds=live, branched=branched, discarded=bool(discarded),
               dispatch=dict(counts), counters=dispatch,
               reasons=dict(Counter(r["tree_reason"] for r in items)), committed=consumed)
    # Candidate scratch is private to each tree. Only adopted rows contribute
    # to its durable HWM. Chained verification can write every tentative row.
    return [dict(r, rows=r["committed"]) if r["source"].startswith("tree_") else r for r in items]


def audit_walk(row, log):
    trees = [r for r in log["round"] if r["source"] == "tree_gpu"]
    seen = log["walk"]
    # rounds() has independently bounded the dispatch counter. A successful
    # call may be discarded by the worker just after a disconnect.
    check(len(seen) == row["counters"]["tree_gpu_calls"], "missing_walk")
    for r, event in zip(trees, seen):
        check((event["pos"], event["count"]) == (r["pos"], r["committed"])
              and event["deferred"] == int(r["end"] == "none"), "wrong_walk_commit")
    if len(seen) > len(trees):
        check(row["discarded"] and seen[-1]["pos"] == log["round"][-1]["pos"], "wrong_discarded_walk")
    row["walk_evidence"] = seen


def audit_terminal(row, log, geo):
    """Only a completed tree walk can omit projection. A chain or scalar tail cannot."""
    rounds = log["round"]
    if (row["finish"] == "cancelled" or not rounds or rounds[-1]["source"] != "tree_gpu"
            or rounds[-1]["end"] == "none"):
        check(not log["terminal"], "unexpected_prompt_terminal")
        return
    event = only(log["terminal"])
    seen, counts = row["walk_evidence"], row["counters"]
    check(seen and len(seen) == len(rounds) == row["spec_steps"] and not seen[-1]["deferred"]
          and counts["tree_deferred_commits"] == len(seen)-1 and not counts["tree_scalar_merges"],
          "wrong_terminal_walk")
    committed = row["prompt_count"] + row["generated"] - 1
    check(event["req"] == row["req"] and row["prompt_count"] == event["prompt"] <= event["end"]
          and (event["end"], event["count"]) == (seen[-1]["pos"], seen[-1]["count"])
          and event["end"] + event["count"] == committed
          and (row["finish"], rounds[-1]["end"], event["stop"]) in (("stop", "eos", 1), ("length", "length", 0)),
          "wrong_terminal_boundary")
    # Admission may allow a whole new window, but the server first checks the old
    # interval at (hit, hit). Rebuild only when that interval cannot be reused.
    hit, window, cap = row["cached"], geo.df2_window, geo.df2_ring
    check(0 < window <= cap-8, "wrong_terminal_retention")
    start = 0
    if hit:
        lo, hi = row["cache"]["ds_start"], row["cache"]["ds_end"]
        if 0 <= lo <= max(0, hit-window) and hi >= hit and (hi <= cap or hi-hit <= cap-window):
            start = max(lo, hi-cap)
        else:
            check(event["prompt"]-hit >= window, "wrong_terminal_retention")
            start = hit
    # Any skipped prefill panels end at or below prompt-cap, so the full
    # logical commit's eviction floor also covers a gap before the first write.
    check(event["start"] == max(start, committed-cap) <= max(0, event["end"]-window),
          "wrong_terminal_retention")
    row["terminal"] = event


def previous_writes(row, prior, writes):
    event = prior.get("terminal")
    if not event:
        return long.verify_previous_writes(row, prior, writes)
    c = row["cache"]
    check(prior["req"]+1 == row["req"] and len(writes) == prior["spec_steps"], "missing_terminal_writes")
    high = prior["cache"]["hwm"] if prior["cached"] else 0
    high = max([high] + [r["pos"]+r["rows"] for r in writes])
    check(c["committed"] == event["end"]+event["count"] and c["hwm"] >= max(high, c["committed"]),
          "lost_terminal_writes")
    check((c["ds_start"], c["ds_end"]) == (event["start"], event["end"])
          and row["cached"] <= event["prompt"] <= c["ds_end"] < c["committed"], "unsafe_terminal_reuse")


def audit_merges(row, log, case, ring):
    # This runner fixes K7, one prompt-bounded slot and an aligned 2,048-row
    # partition. A full chunk queues projection only if it intersects the
    # retained assistant suffix. Its successor can be a short final chunk.
    expected = []
    n, p, prev = row["prompt_count"], row["cached"], 0
    for size in row["prefill_rows"]:
        if (case.name not in ("schema", "sample") and case.budget >= 9 and prev == 2048
                and p % 2048 == 0 and p > n-ring):
            expected.append(dict(req=row["req"], pos=p, rows=size, final=int(p+size == n)))
        p += size
        prev = size
    check(log["merge"] == expected, "wrong_prefill_merges")
    row["prefill_merges"] = len(expected)


def audit_waits(row, log, walk):
    counts = row["counters"]
    waits, walks, deferred, scalar = (counts[k] for k in
        ("wait_count", "tree_device_walks", "tree_deferred_commits", "tree_scalar_merges"))
    seen = row.get("walk_evidence", [])
    prefill, decode = counts["prefill_wait_count"], counts["decode_wait_count"]
    check(prefill >= 0 and decode >= 0 and prefill+decode == waits < 2**63, "inconsistent_wait_total")
    check(walks == len(seen) == (counts["tree_gpu_calls"] if walk else 0)
          and deferred == sum(e["deferred"] for e in seen)
          and 0 <= scalar <= min(1, deferred)
          and (decode == walks if "terminal" in row else 2*counts["tree_gpu_calls"]-deferred+scalar <= decode),
          "inconsistent_gpu_waits")
    # An in-flight round can be discarded on disconnect. Compare actual
    # boundaries only when the worker had to finish this request.
    if row["finish"] != "cancelled":
        tail = row["generated"]-1-row["committed"]
        from_tree = bool(log["round"]) and log["round"][-1]["source"] == "tree_gpu"
        check(scalar == int(walk and tail == 1 and from_tree), "wrong_scalar_merge")


def audit(args, cfg, batch, rows, groups, lines):
    vocab, geo = long.layout(SimpleNamespace(model=args.model, dflash2=args.assistant, max_seq_len=args.context,
        max_chunk=2048, inplace_reuse="exact+tiled", short_tiles=True, append_tiles=True, partial_tiles=True,
        fine_append=cfg["fine"], direct32_append=cfg["direct"], direct64_append=cfg["direct"]))
    tiles = long.ShortTiles(True, True, partial=True, fine=cfg["fine"],
                            direct32=cfg["direct"], direct64=cfg["direct"])
    for line in lines:
        if line.startswith("[mg-startup]"):
            tiles.observe(line.strip().encode())
    prev, writes = None, []
    for case, row, log in zip(batch, rows, groups):
        ids, rng, logits, c = (only(log[k]) for k in ("ids", "id-range", "logits", "cache"))
        n, g, hit = row["prompt_count"], row["generated"], row["cached"]
        check(ids["prompt_count"] == n and ids["prompt_sha256"] == case.turn.digest
              and ids["count"] == rng["count"] == g and rng["invalid"] == 0
              and logits["count"] == rng["vocab"] == vocab and logits["finite"] == 1
              and 0 <= logits["argmax"] < vocab and c["hwm"] <= args.context, "bad_probe_identity")
        # Keep the argmax comparable without saving a generated token.
        row.update(ids_sha256=ids["sha256"], logits=dict(logits, argmax=srv.digest(logits["argmax"])), cache=c)
        cache.verify_prefill(row, log["prefill"], 2048, 0, tiled=True, exact=True)
        if prev and prev[1]["finish"] == "cancelled":
            check(not (c["committed"] or c["hwm"]), "retained_cancelled_slot")
            prev = None
        if not prev:
            check(not hit and c["reason"] == "cold" and (c["ds_start"], c["ds_end"]) == (-1, 0),
                  "contaminated_slot")
        cache.verify(row, case.turn, prev, geo, allow_reply_prefix=True)
        if prev:
            previous_writes(row, prev[1], writes)
            if case.name == "repeat":
                check(hit == n, "no_exact_replay")
            if case.name.startswith("edit"):
                check(hit == geo.append_hit(len(prev[0].ids), n), "wrong_append_plan")
        tiles.events = list(log["tiles"])
        tiles.check(row)
        row["fine_used"] = any(t.startswith(b"[mg-fine-append]") for t in log["tiles"])
        writes = rounds(row, case, log, cfg["mode"], args.context)
        if cfg.get("walk"):
            audit_walk(row, log)
            if cfg["env"].get(PREFILL_MERGE) == "1":
                audit_merges(row, log, case, geo.df2_ring)
            if cfg["env"].get(PROMPT_ONLY) == "1":
                audit_terminal(row, log, geo)
        if cfg["mode"] == "gpu" and "tree7-single" in args.variants:
            row["round_sha256"] = srv.digest(log["round"])
            audit_waits(row, log, cfg.get("walk", False))
        prev = case.turn, row


def only(items):
    check(len(items) == 1, "missing_or_duplicate_probe")
    return items[0]


def session(args, cfg, batch, malformed=False):
    rows, cancellations = [], 0
    with rel.launch(args, cfg) as (proc, port, lines):
        state = srv.status(port)
        profile = state["runtime_profile"]
        check(profile["available"] and "M3 Ultra" in profile["gpu_name"] and not profile["prefix_snapshots"]
              and not profile["ssd_cache_enabled"] and profile["weight_format"] == "INT4", "server_profile")
        if malformed:
            # A rejected request increments the total and error counters but
            # must never reach the scheduler, take a request ID or write KV.
            bad = dict(batch[0].turn.body, response_format={"type": "invalid"})
            status, data = api.request(port, args.timeout, bad)
            check(status == 400 and api.load_json(data)["error"]["param"] == "response_format",
                  "malformed_request_accepted")
            state = settle(proc, port, args.timeout, 0, 0, 1)
            check(not state["recent_requests"] and not any(state["speculative"][k] for k in srv.SPEC),
                  "malformed_request_scheduled")
        for i, case in enumerate(batch, 1):
            before = state["speculative"]
            row = stream(port, args.timeout, case)
            cancellations += int(case.name == "cancel")
            state = settle(proc, port, args.timeout, i, cancellations, int(malformed))
            status_row(row, state, case, i, before)
            rows.append(row)
    groups, scratch = evidence(lines, cfg, args.probe, len(batch))
    if args.probe:
        audit(args, cfg, batch, rows, groups, lines)
    return dict(load_s=profile["model_load_s"], scratch_bytes=scratch, rows=rows)


def signature(row):
    return {k: row[k] for k in WIRE}


def validate_probe(args, cfg, table, batch, fallback):
    check(any(t["fine_used"] for t in table["rows"]) == cfg["fine"], "fine_not_observed")
    if cfg["direct"]:
        check({r.get("direct_append_panel") for r in table["rows"]} >= {32, 64}, "direct_not_observed")
    check(cfg["mode"] == "off" or any(t["branched"] for t in table["rows"] if t["case"] != "cancel"),
          "no_branched_tree")
    for case, row in zip(batch, table["rows"]):
        if case.name != "cancel":
            print("cold", case.name, flush=True)
            cold, = session(args, cfg, [case])["rows"]
            row["cold"] = cache.compare(row, cold)
            row["cold"]["spec_match"] = cold["spec"] == row["spec"]
    table["fallback"] = {}
    for case in fallback:
        print("fallback", case.name, flush=True)
        reply, = session(args, cfg, [case], malformed=case.name == "schema")["rows"]
        check(not reply["tree_rounds"], "unsupported_tree")
        table["fallback"][case.name] = reply


def quantiles(values):
    values = sorted(values)
    return dict(n=len(values), p50=median(values) if values else None,
                p95=values[math.ceil(.95*len(values))-1] if values else None)


def metrics(rows):
    out = {k: quantiles(t[k] for t in rows) for k in ("visible_ms", "http_ms", "ttft_ms")}
    out.update(content_gap_ms=quantiles(x for t in rows for x in t["gaps_ms"]),
               generated=sum(t["generated"] for t in rows), recomputed=sum(t["recomputed"] for t in rows))
    return out


def paired(base, subject, seed):
    # One log ratio per *process pair*. Different turns share KV and load
    # conditions, so resampling individual requests would narrow the interval.
    check(len(base) == len(subject) and base, "missing_pair")
    out = {}
    for k in ("visible_ms", "http_ms"):
        ratios = []
        for left, right in zip(base, subject):
            check(len(left) == len(right) and left, "different_sequence")
            ratios.append(math.exp(math.fsum(math.log(a[k]/b[k]) for a, b in zip(left, right))/len(left)))
        out[k+"_speed"] = bench.speed([ratios], seed)
    p95 = lambda runs: quantiles(t["http_ms"] for group in runs for t in group)["p95"]
    out["http_p95_ratio"] = p95(subject)/p95(base)
    # A pooled percentile is descriptive. Repeated turns share one process.
    out["within_p95_limit"] = out["http_p95_ratio"] <= 1.05 if len(base) >= 30 else None
    return out


def probe_report(runs, count, recovery=None, prompt_only=False, prefill_merge=False):
    base = runs["chain7-off"][0]
    controls, expected, problems, cancelled = base["rows"], {}, [], {}
    if recovery is None:
        recovery = len(controls) > count
    for name, batch in runs.items():
        trial, = batch
        rows = trial["rows"]
        check(len(rows) == count + 2*recovery
              and [r["case"] for r in rows[count:]] == (["cancel", "resume"] if recovery else [])
              and set(trial["fallback"]) == ({"sample", "schema", "tail"} if recovery else set()),
              "incomplete_probe")
        gpu = runs["tree7-gpu-"+name.rsplit("-", 1)[1]][0] if name.startswith("tree7-single-") else None
        if gpu and prefill_merge:
            check(any(r["prefill_merges"] for r in rows[:count]), "no_prefill_merges")
        if gpu and prompt_only:
            check(any("terminal" in r for r in rows[:count]), "no_prompt_terminal")
        for case, row in trial["fallback"].items():
            control = base["fallback"][case]
            if (row["tree_rounds"] or signature(row) != signature(control)
                    or not all(cache.compare_outputs(row, control).values())):
                problems.append([name, case, "fallback_mismatch"])
            if gpu and row["round_sha256"] != gpu["fallback"][case]["round_sha256"]:
                problems.append([name, case, "fallback_rounds"])
            if gpu and any(row["counters"][k] != gpu["fallback"][case]["counters"][k]
                           for k in ("prefill_wait_count", "decode_wait_count")):
                problems.append([name, case, "fallback_waits"])
        expected[name] = [signature(row) for row in rows[:count]]
        for i, (row, control) in enumerate(zip(rows, controls)):
            if gpu and prompt_only:
                # Admission precedes cancellation. Only the previous projected end can differ.
                eager_cache = gpu["rows"][i]["cache"]
                skipped = rows[i-1].get("terminal", {}).get("count", 0) if i else 0
                if row["cache"] != dict(eager_cache, ds_end=eager_cache["ds_end"]-skipped):
                    problems.append([name, row["case"], "terminal_cache"])
            if row["case"] == "cancel":
                # Disconnects can land at different boundaries. Compare IDs only
                # within the same consumed length, never discarded or unseen rounds.
                if (row["finish"] != "cancelled" or row["request_sha256"] != control["request_sha256"]
                        or any(row["logits"][k] != control["logits"][k] for k in ("sha256", "argmax"))
                        or cancelled.setdefault(row["generated"], row["ids_sha256"]) != row["ids_sha256"]):
                    problems.append([name, "cancel", "cancel_mismatch"])
                continue
            checks = dict(**row["cold"])
            checks.update({"control_"+k: v for k, v in cache.compare_outputs(row, control).items()})
            if row["case"] == "resume":
                before = rows[count-1]
                checks["clean_resume"] = (not row["cached"] and row["request_sha256"] == before["request_sha256"]
                                          and all(cache.compare_outputs(row, before).values()))
            if gpu:
                eager = gpu["rows"][row["req"]-1]
                checks["same_gpu_rounds"] = row["round_sha256"] == eager["round_sha256"]
                checks["same_gpu_wire"] = signature(row) == signature(eager)
                counts = row["counters"]
                old = eager["counters"]
                joined = row["prefill_merges"] if prefill_merge else 0
                checks["prefill_waits"] = old["prefill_wait_count"] - counts["prefill_wait_count"] == joined
                saved = counts["tree_deferred_commits"] + int(prompt_only and "terminal" in row)
                checks["saved_gpu_waits"] = old["decode_wait_count"] - counts["decode_wait_count"] == saved
            if row["req"] <= count:
                reference = runs["chain7-"+name.rsplit("-", 1)[1]][0]["rows"][row["req"]-1]
                checks["same_cache_control"] = row["cached"] == reference["cached"]
            for k, v in checks.items():
                if v is not True:
                    problems.append([name, row["case"], k])
    return dict(passed=not problems, issues=problems, expected=expected)


def append_report(base, subject, seed):
    """One independent observation per process. No overlapping repeat or branch requests."""
    check(len(base) == len(subject) and base, "missing_pair")
    for a, b in zip(base, subject):
        check(len(a) == len(b) >= 2 and all(x["request_sha256"] == y["request_sha256"]
                                            for x, y in zip(a, b)), "different_edits")
    result = {}
    for name, measure in (
        ("first_visible_ms", lambda rows: rows[0]["visible_ms"]),
        ("follow_visible_ms", lambda rows: median(row["visible_ms"] for row in rows[1:])),
        ("follow_http_ms", lambda rows: median(row["http_ms"] for row in rows[1:])),
        ("total_http_ms", lambda rows: math.fsum(row["http_ms"] for row in rows)),
    ):
        left, right = [measure(t) for t in base], [measure(t) for t in subject]
        check(all(math.isfinite(v) and v > 0 for v in left + right), "bad_append_time")
        result[name] = dict(base=median(left), candidate=median(right),
                            time_ratio=bench.speed([[b/a for a, b in zip(left, right)]], seed))
    return result


def timing_report(runs, probe, args):
    rows = {k: [t["rows"] for t in group] for k, group in runs.items()}
    result = {}
    for name, batches in rows.items():
        check(len(batches) == args.pairs, "missing_process")
        for batch in batches:
            check([signature(t) for t in batch] == probe[name], "probe_wire_mismatch")
        flat = [t for b in batches for t in b]
        by_case = {t["case"]: metrics([x for x in flat if x["case"] == t["case"]]) for t in batches[0]}
        engine, fine = name.rsplit("-", 1)
        result[name] = dict(all=metrics(flat), by_case=by_case, warm=metrics([x for b in batches for x in b[1:]]),
                            vs_chain7=paired(rows["chain7-"+fine], batches, args.seed),
                            warm_vs_chain7=paired([b[1:] for b in rows["chain7-"+fine]],
                                                  [b[1:] for b in batches], args.seed),
                            vs_fine_off=paired(rows[engine+"-off"], batches, args.seed))
        if engine == "tree7-single":
            base = "tree7-gpu-"+fine
            check(probe[name] == probe[base], "different_gpu_reference")
            result[name].update(vs_gpu=paired(rows[base], batches, args.seed),
                                warm_vs_gpu=paired([b[1:] for b in rows[base]],
                                                   [b[1:] for b in batches], args.seed))
        if args.append_only and fine != "off":
            baseline = engine + ("-on" if fine == "direct" else "-off")
            result[name]["append"] = dict(baseline=baseline, **append_report(rows[baseline], batches, args.seed))
    return dict(passed=True, variants=result)


def schedule(names, args):
    # Keep the paired order of measured runs independent of warmup count.
    for task in bench.schedule(names, ["edit"], args.warmup_pairs, args.seed + 1):
        yield dict(task, warmup=True, run_id="w"+task["run_id"][1:])
    for task in bench.schedule(names, ["edit"], args.pairs, args.seed):
        yield dict(task, warmup=False)


def run(args):
    prefill_merge = getattr(args, "prefill_merge", False)
    check(not prefill_merge or "tree7-single" in args.variants, "prefill_merge_requires_tree7-single")
    prompt_only = getattr(args, "prompt_only", False)
    check(not prompt_only or "tree7-single" in args.variants, "prompt_only_requires_tree7-single")
    check("tree7-single" not in args.variants or "tree7-gpu" in args.variants, "tree7-single_requires_tree7-gpu")
    check(not any(k.startswith(("MTL_", "METAL_")) for k in os.environ), "inherited_metal_settings")
    binary_sha = srv.sha(args.binary)
    # A revision label alone cannot bind the second executable. Pin it before
    # probing. This checks file identity, not that the build used these sources.
    ordinary = None if args.edits_only else binary_sha
    if args.probe and not args.edits_only:
        folder = args.binary.parent
        default = (folder.parent if folder.name == "tools" else folder)/"warpgrid"
        ordinary = srv.sha(getattr(args, "timing_binary", None) or default)
        check(ordinary != binary_sha, "identical_probe_and_timing_binary")
    with cache.tokenizer(args) as encode:
        main, extra, fallback = cases(args, encode)
    variants = {name+"-"+fine: configuration(binary_sha, name, fine != "off", args.probe, fine == "direct",
                                             prompt_only and name == "tree7-single",
                                             prefill_merge and name == "tree7-single")
                for name in args.variants for fine in args.fine}
    files = ("src/main.cpp", "src/server.hpp", "src/models/muse_glimmer/metal/model.mm",
             "src/models/muse_glimmer/metal/kernels.metal", "src/models/muse_glimmer/width_trace.hpp", "Makefile")
    files += tuple(str(p.relative_to(args.source_root))
                   for p in (args.source_root/"src/models/muse_glimmer").glob("*.hpp"))
    files += ("src/tokenizer.hpp", "src/models/muse_glimmer/metal/model.hpp",
              "tools/mg_wave17_edits.py", "tools/mg_wave17_cache.py", "tools/mg_wave17_long.py")
    # The benchmark helper checks device selection and supplies paired statistics.
    files += ("tools/mg_tree_bench.py", "tools/mg_wave17_reliability.py", "tools/mg_wave17_server.py",
              "tools/mg_wave17_api.py", "src/models/inkling/metal/kernels.metal",
              "src/models/qwen4/metal/kernels.metal")
    files += tuple("src/models/muse_glimmer/metal/"+f for f in
                   ("tree_ops.metal", "tree_plan.metal", "tree_walk.metal", "int4_m3n2x8.metal", "int4_heads.h"))
    source = srv.digest({f: srv.sha(args.source_root/f) for f in files})
    identity = dict(source=source, timing_binary_sha256=ordinary, append_only=args.append_only,
                    model=srv.fingerprint(args.model), assistant=srv.fingerprint(args.assistant),
                    context=args.context, seed=args.seed, runner=srv.sha(Path(__file__)),
                    inputs=[(c.name, srv.digest(c.turn.body), c.turn.digest) for c in main])
    if prefill_merge:
        identity["prefill_merge"] = True
    if prompt_only:
        identity["prompt_only"] = True
    manifest = dict(identity=srv.digest(identity), **identity, probe=args.probe, variants=variants,
                    recovery=bool(extra),
                    warmup_pairs=args.warmup_pairs, pairs=args.pairs, revision=args.revision)
    if not args.probe:
        ref = api.load_json((args.reference/"summary.json").read_bytes())
        check(ref["passed"] is True and ref["probe"] is True and ref["identity"] == manifest["identity"]
              and ref.get("prompt_only", False) is prompt_only
              and ref.get("prefill_merge", False) is prefill_merge
              and ref["revision"] == args.revision and set(variants) <= set(ref["expected"])
              and ref["append_only"] is args.append_only and ref["recovery"] is (not args.append_only)
              and ref["binary_sha256"] != binary_sha and ref["runs_sha256"] == srv.sha(args.reference/"runs.jsonl"),
              "unverified_configuration")
        manifest["probe_sha256"] = srv.sha(args.reference/"summary.json")
    args.out.mkdir(mode=0o700, parents=True)
    bench.save(args.out/"manifest.json", manifest)
    runs = defaultdict(list)
    with (args.out/"runs.jsonl").open("x") as fp:
        for task in schedule(list(variants), args):
            name = task["variant"]
            cfg = variants[name]
            print(task["run_id"], name, flush=True)
            before = bench.state()
            table = session(args, cfg, main+extra)
            table.update(before=before, after=bench.state())
            if args.probe:
                validate_probe(args, cfg, table, main+extra, fallback)
            if task["warmup"]:
                check([signature(t) for t in table["rows"]] == ref["expected"][name], "warmup_mismatch")
            else:
                runs[name].append(table)
            print(json.dumps(dict(**task, **table), allow_nan=False), file=fp, flush=True)
    report = (probe_report(runs, len(main), bool(extra), prompt_only, prefill_merge) if args.probe
              else timing_report(runs, ref["expected"], args))
    if prefill_merge:
        report["prefill_merge"] = True
    if prompt_only:
        report["prompt_only"] = True
    if args.probe:
        report["runs_sha256"] = srv.sha(args.out/"runs.jsonl")
    # Recovery in a timing report refers to the matched probe. Only the
    # manifest records whether this particular run requested cancellation.
    report.update(identity=manifest["identity"], revision=args.revision, probe=args.probe,
                  append_only=args.append_only, pairs=args.pairs, warmup_pairs=args.warmup_pairs,
                  recovery=bool(extra) if args.probe else ref["recovery"], binary_sha256=binary_sha)
    bench.save(args.out/"summary.json", report)
    return 0 if report["passed"] else 2


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "model", "assistant", "out"):
        p.add_argument("--"+key, required=True, type=Path)
    phase = p.add_mutually_exclusive_group(required=True)
    phase.add_argument("--probe", action="store_true")
    phase.add_argument("--reference", type=Path, help="successful probe output for this build and sequence")
    p.add_argument("--revision", required=True, help="same source/build identifier for probe and ordinary binaries")
    p.add_argument("--timing-binary", type=Path, help="ordinary binary to pin during --probe (default: warpgrid)")
    p.add_argument("--edits-only", action="store_true", help="reduced probe only, cannot certify timings")
    p.add_argument("--append-only", action="store_true",
                   help="just the growing edit sequence, no resend, revision or recovery tests")
    p.add_argument("--variants", choices=MODES, nargs="+", default=list(DEFAULT_MODES),
                   help="include tree7-gpu when testing tree7-single")
    p.add_argument("--prefill-merge", action="store_true",
                   help="join consecutive prompt chunks on tree7-single only, requires probe evidence")
    p.add_argument("--prompt-only", action="store_true",
                   help="skip terminal assistant projection on tree7-single only, requires probe evidence")
    p.add_argument("--fine", choices=("off", "on", "direct"), nargs="+", default=["off", "on"],
                   help="direct adds both 32- and 64-row options to on, requires seeing both panels")
    p.add_argument("--pairs", type=int)
    p.add_argument("--warmup-pairs", type=int, default=0,
                   help="additional pairs of ordinary servers to validate and omit from timings")
    for key, value in (("steps", 3), ("lines", 192), ("seed", 1760), ("tokens", 128), ("timeout", 180)):
        p.add_argument("--"+key, type=int, default=value)
    p.add_argument("--cxx", default="c++")
    args = p.parse_args(argv)
    if args.pairs is None:
        args.pairs = 1 if args.probe else 10
    if args.timing_binary and (not args.probe or args.edits_only):
        p.error("--timing-binary requires a timing-eligible probe")
    if args.warmup_pairs < 0 or (args.probe and args.warmup_pairs):
        p.error("warmup pairs are for ordinary servers only and must be nonnegative")
    if args.append_only and args.edits_only:
        p.error("--append-only already omits recovery tests")
    if "direct" in args.fine and ("on" not in args.fine or not args.append_only):
        p.error("use --append-only --fine off on direct with enough edits for both panels")
    if (not args.revision.strip() or args.pairs <= 0 or (args.probe and args.pairs != 1)
            or (args.edits_only and not args.probe)
            or not 2 <= args.steps <= 32 or not 1 <= args.lines <= 1024 or not 9 <= args.tokens <= 2048
            or args.timeout <= 0 or "chain7" not in args.variants or "off" not in args.fine
            or len(set(args.variants)) != len(args.variants) or len(set(args.fine)) != len(args.fine)):
        p.error("include chain7 and Fine off, one probe pair, 2..32 steps, 9..2048 tokens")
    args.slots, args.k, args.chunk, args.context = 1, 7, 2048, 32768
    args.max_seq_len, args.source_root = args.context, Path(__file__).resolve().parents[1]
    for key in ("binary", "model", "assistant"):
        setattr(args, key, getattr(args, key).resolve())
    try:
        with srv.exclusive():
            return run(args)
    except rel.Failure as e:
        p.error(str(e))
    except (ValueError, KeyError, OSError, RuntimeError, TypeError, IndexError, ArithmeticError,
            subprocess.SubprocessError) as e:
        # Downstream parser and process errors may carry request text or paths.
        where = e.__traceback__
        while where.tb_next:
            where = where.tb_next
        code = where.tb_frame.f_code
        p.error(f"{type(e).__name__} in {Path(code.co_filename).name} {code.co_name} line {where.tb_lineno}")


if __name__ == "__main__":
    sys.exit(main())
