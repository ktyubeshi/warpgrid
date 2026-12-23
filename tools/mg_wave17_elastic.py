"""Exercise Muse Metal Elastic with one request alive across 1 -> 2 -> 4 -> 1.

    python3 tools/mg_wave17_elastic.py --binary ./tools/mg_server_probe \\
        --model MODEL --draft DF2 --out PRIVATE_DIR --require-ids

This is a diagnostic workload. It polls /status and compares four distinct
greedy SSE responses with their own fresh, isolated runs. Use mg_wave17_server
for performance measurements. No prompt, model output or raw IDs are saved.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import subprocess
from pathlib import Path
import time

if __package__:
    from . import mg_wave17_server as srv
else:
    import mg_wave17_server as srv

require = srv.require
SLOTS = ("slot_id", "pos", "generated", "elastic_req", "elastic_mode", "elastic_k",
         "elastic_batch", "elastic_rounds", "elastic_fallbacks")
PHASES = (1, 2, 4, 1)


def prompt(lane, tokens):
    name = ("amber", "cedar", "indigo", "silver")[lane]
    lines = "".join(f"const int {name}_{i:03d} = {i*31+lane+1};\n" for i in range(16 + tokens // 9))
    return f"Copy the entire {name} source verbatim. No Markdown or explanation.\nBEGIN\n{lines}END\nExact copy:\n"


def lane_args(args, lane, concurrency=4):
    return argparse.Namespace(**{**vars(args), "tokens": args.tokens[lane], "concurrency": concurrency})


def phase_ready(slots, batch, start, minimum):
    """Require motion from every lane in the active phase, allowing staggered publishes."""
    if set(slots) != set(range(1, batch + 1)) or any(
            s["elastic_batch"] != batch or not s["elastic_k"] for s in slots.values()):
        return False
    for req, s in slots.items():
        start.setdefault(req, s["elastic_rounds"])
    return all(s["elastic_rounds"] - start[req] + 1 >= minimum for req, s in slots.items())


def wave(args, cfg, report):
    jobs, last, previous, seen = {}, {}, {}, {}
    starts, phases, polls = [], [], []
    report.update(phases=phases, samples=polls)
    with ThreadPoolExecutor(4) as pool, srv.launch(args, cfg) as (proc, port, before, lines):
        def send(lane):
            a = lane_args(args, lane)
            job, start = srv.start_stream(pool, a, port, prompt(lane, a.tokens))
            req = lane + 1
            starts.append(start)
            jobs[req], last[req] = job, start
            print(f"started lane {req}  tokens={a.tokens}", flush=True)

        send(0)
        while True:
            st = srv.status(port)
            now = time.perf_counter()
            slots = {s["elastic_req"]: {k: s[k] for k in SLOTS} for s in st["slots"] if s["active"]}
            require(len(slots) == sum(s["active"] for s in st["slots"]) and slots.keys() <= jobs.keys(),
                    "unexpected or duplicated request")
            polls.append(dict(ms=1000 * (now - starts[0]), slots=list(slots.values())))
            for req, job in list(jobs.items()):
                if job.done():
                    job.result()
                    continue
                require(now - last[req] <= args.stall, f"lane {req} stalled")
                require(now - starts[req-1] < args.timeout, f"lane {req} timed out")
                if req in slots and slots[req]["generated"] > previous.get(req, 0):
                    previous[req], last[req] = slots[req]["generated"], now
            if len(phases) < len(PHASES):
                b = PHASES[len(phases)]
                if phase_ready(slots, b, seen, args.min_rounds):
                    phases.append(dict(batch=b, ms=polls[-1]["ms"], leader_round=slots[1]["elastic_rounds"]))
                    seen.clear()
                    print(f"observed batch {b}  leader round={phases[-1]['leader_round']}", flush=True)
                    if len(phases) == 1:
                        send(1)
                    elif len(phases) == 2:
                        send(2)
                        send(3)
            if jobs[1].done() and len(phases) < 4:
                raise ValueError("leader finished before all phases were observed")
            if all(j.done() for j in jobs.values()):
                break
            time.sleep(args.poll_ms / 1000)

        rows = [job.result()[0] for job in jobs.values()]
        after = srv.idle_status(proc, args, port, 4)
    report["rows"] = rows
    recent = {r["req_id"]: r for r in after["recent_requests"]}
    cap, rounds, ids = srv.parse_lines(lines, cfg)
    require(set(rounds) == {1, 2, 3, 4} and (not ids or set(ids) == set(rounds)), "missing or extra lanes")
    for lane, row in enumerate(rows):
        req = lane + 1
        row.update(req=req, lane=lane)
        entry = recent[f"req-{req}"]
        require(not entry["cancelled"] and not entry["error"] and row["visible"] and
                all(entry[k] == row[k] for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "finish_reason")),
                "missing visible output or inconsistent request telemetry")
        require(row["prompt_tokens"] + args.tokens[lane] <= args.context, "insufficient context")
    delta = {k: after["speculative"][k] - before["speculative"][k] for k in srv.SPEC}
    srv.join(rows, delta, cfg, (cap, rounds, ids), args)
    report["rounds"] = rounds
    report["release"] = release_stats(lines)
    validate_wave(report, args)
    return rows


def release_stats(lines):
    stats = {}
    for line in lines:
        if line.startswith("[mg-elastic] "):
            fields = dict(p.split("=", 1) for p in line.split()[1:])
            req = int(fields["req"])
            require(req not in stats, "duplicate release")
            stats[req] = {k: int(fields[k]) for k in
                          ("slot", "rounds", "fallbacks", "tails", "resumes", "solo_k", "prefill_rows")}
    return stats


def validate_wave(report, args):
    rounds, releases = report["rounds"], report["release"]
    require(set(releases) == set(rounds) == {1, 2, 3, 4}, "incomplete Elastic releases")
    require([p["batch"] for p in report["phases"]] == list(PHASES), "missing wave phase")
    require(releases[1]["resumes"] >= 1, "leader did not resume")
    require(len({s["slot"] for s in releases.values()}) == 4, "duplicate physical slot")
    prefix = {}
    for req, row in enumerate(report["rows"], 1):
        stats, group = releases[req], rounds[req]
        require(stats["rounds"] == len(group) and stats["slot"] == group[0]["slot"], "wrong release")
        require(stats["prefill_rows"] + row["cached_tokens"] == row["prompt_tokens"], "repeated or missing prefill")
        require(0 <= stats["tails"] <= stats["fallbacks"] and
                1 + row["committed"] + stats["fallbacks"] == row["completion_tokens"], "incorrect fallback count")
        prefix[req] = [1]
        for rd in group:
            prefix[req].append(prefix[req][-1] + rd["committed"])
        require(any(rd["elastic_batch"] == 4 for rd in group), "lane missed batch of four")
    leader = rounds[1]
    require(leader[0]["planned"] == min(7, report["rows"][0]["configured_k"]), "wrong initial width")
    for phase in report["phases"]:
        n = phase["leader_round"]
        require(n >= args.min_rounds and n <= len(leader) and
                all(rd["elastic_batch"] == phase["batch"] for rd in leader[n-args.min_rounds:n]),
                "insufficient verified rounds in wave phase")
    prev = {}
    for poll in report["samples"]:
        for s in poll["slots"]:
            req, n, g, f = (s[k] for k in ("elastic_req", "elastic_rounds", "generated", "elastic_fallbacks"))
            stats, row = releases[req], report["rows"][req-1]
            require(s["slot_id"] == stats["slot"] and 0 <= n <= stats["rounds"] and 0 <= f <= stats["fallbacks"],
                    "slot changed or counters out of bounds")
            require(all(s[k] >= old for k, old in prev.get(req, {}).items()), "request counters went backwards")
            prev[req] = {k: s[k] for k in ("pos", "generated", "elastic_rounds", "elastic_fallbacks")}
            require(g > 0 or (n == 0 and f == 0), "stale slot counters")
            if g > 0:
                require(g == prefix[req][n] + f and s["pos"] == row["prompt_tokens"] + g - 1,
                        "generated count or KV position disagrees")
            if s["elastic_k"]:
                require(n > 0 and g > 0, "stale slot width")
                rd = rounds[req][n-1]
                require(s["elastic_k"] == rd["verified"] and s["elastic_mode"] == rd["elastic_mode"]
                        and s["elastic_batch"] == rd["elastic_batch"], "status width disagrees with verification")
            else:
                require((f and s["elastic_mode"] == "scalar_fallback") or
                        (not n and not f and s["elastic_mode"] == "off"), "wrong scalar status")
    require(set(prev) == set(rounds), "missing slot observations")


def parity(a, b, require_ids):
    content = all(a[k] == b[k] for k in ("content_sha256", "finish_reason", "prompt_tokens", "completion_tokens"))
    keys = ("prompt_sha256", "output_sha256")
    ids = None if all(item[k] is None for item in (a, b) for k in keys) else all(
        a[k] is not None and a[k] == b[k] for k in keys)
    return dict(content_equal=content, ids_equal=ids, ok=bool(a["visible"] and b["visible"] and content
                and (ids is True or (ids is None and not require_ids))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("binary", "model", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--draft", "--assistant", dest="assistant", type=Path, required=True)
    parser.add_argument("--require-ids", "--require-token-ids", dest="require_token_ids", action="store_true")
    parser.add_argument("--tokens", nargs=4, type=int, default=[512, 128, 64, 64])
    for key, default in (("context", 4096), ("chunk", 2048), ("timeout", 240), ("stall", 30),
                         ("min-rounds", 2), ("poll-ms", 20), ("k", 15)):
        parser.add_argument("--" + key, type=int, default=default, help=f"default {default}")
    args = parser.parse_args(argv)
    if (min(args.tokens + [args.k, args.chunk, args.poll_ms, args.min_rounds, args.timeout, args.stall]) <= 0
            or args.k > 15 or not args.context > args.tokens[0] > args.tokens[1] > max(args.tokens[2:])):
        parser.error("expected positive settings, 1 <= K <= 15, context > leader > second > last two lengths")
    args.concurrency, args.cache = 4, "cold"
    args.model, args.assistant = args.model.resolve(), args.assistant.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(ok=False, tokens=args.tokens, context=args.context, chunk=args.chunk, requested_k=args.k,
                  poll_ms=args.poll_ms, min_rounds=args.min_rounds, stall_s=args.stall,
                  require_token_ids=args.require_token_ids, isolated=[], parity=[])
    try:
        with srv.exclusive():
            srv.check_idle()
            binary = args.binary.resolve()
            env = {srv.PREFIX + "OPT_PROFILE": "m3_ultra", srv.PREFIX + "SPEC_POLICY": "elastic",
                   srv.PREFIX + "WIDTH_TRACE": "1"}
            cfg = dict(binary=binary, binary_sha256=srv.sha(binary), env=env, policy="elastic",
                       legacy=False, requested_k=args.k)
            report.update(binary_sha256=cfg["binary_sha256"], env=env, model_id=srv.fingerprint(args.model),
                          assistant_id=srv.fingerprint(args.assistant))
            rows = wave(args, cfg, report)
            for lane, row in enumerate(rows):
                print(f"isolated replay {lane+1}/4", flush=True)
                a = lane_args(args, lane, concurrency=1)
                ref, _ = srv.measure(a, cfg, prompt(lane, a.tokens))
                report["isolated"].append(ref[0])
                report["parity"].append(parity(row, ref[0], args.require_token_ids))
            report["ok"] = len({r["content_sha256"] for r in rows}) == 4 and all(p["ok"] for p in report["parity"])
            print(json.dumps(dict(ok=report["ok"], parity=report["parity"])))
            return int(not report["ok"])
    except (OSError, ValueError, KeyError, IndexError, http.client.HTTPException, subprocess.SubprocessError) as exc:
        report["error"] = type(exc).__name__
        if type(exc) is ValueError:
            report["reason"] = str(exc)
        print(f"wave failed ({type(exc).__name__}): {exc}")
        return 2
    finally:
        (args.out / "wave.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
