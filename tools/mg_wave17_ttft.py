"""Single-slot resident HTTP TTFT samples for Muse Glimmer Metal.

    python3 tools/mg_wave17_ttft.py --binary ./warpgrid --model MODEL --assistant DF2 \\
      --variants f15:15 e15:15:elastic --cache warm --case copy --tokens 64 \\
      --samples 30 --warmup 2 --blocks 1 --out RESULTS

One process per variant per block, one prime, discarded in-process warmups,
then repeated requests. --cache miss uses one snapshot and a separate
one-token control between observations. For Wave 26, --miss-strategy aligned
uses in-place chunk-aligned reuse with a prompt at most one chunk long.
Each latency is measured to the first visible SSE content or tool delta.
Resident requests share a process and are never independent bootstrap pairs.
"""
import argparse
from collections import Counter
import http.client
import json
from pathlib import Path
import platform
from statistics import median
import subprocess

if __package__:
    from . import mg_wave17_server as srv
    from .mg_wave17 import percentile, require
else:
    import mg_wave17_server as srv
    from mg_wave17 import percentile, require


PARITY = ("prompt_tokens", "completion_tokens", "finish_reason", "content_sha256")
IDS = ("prompt_sha256", "output_sha256")


def evict(args, proc, port, before):
    """Replace the sole snapshot using a distinct first block. Never time this control."""
    body = dict(model="Muse-Glimmer-1.5", temperature=0, stream=False, reasoning_effort="low", max_tokens=1,
                messages=[dict(role="system", content="This is a cache eviction control. Reply with OK."),
                          dict(role="user", content="OK")])
    conn = http.client.HTTPConnection(srv.HOST, port, timeout=args.timeout)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        with conn.getresponse() as reply:
            require(reply.status == 200, "eviction request failed")
            usage = json.loads(reply.read())["usage"]
    finally:
        conn.close()
    req = before["requests"]["total"] + 1
    state = srv.idle_status(proc, args, port, req)
    status = state["recent_requests"][0]
    require(status["req_id"] == f"req-{req}" and status["completion_tokens"] == usage["completion_tokens"] == 1
            and 64 < status["prompt_tokens"] == usage["prompt_tokens"]
            and status["cached_tokens"] == usage["prompt_tokens_details"]["cached_tokens"] == 0
            and all(state["speculative"][k] == before["speculative"][k] for k in srv.SPEC),
            "invalid eviction control")
    return state


def resident(args, cfg, text):
    batches = []
    with srv.launch(args, cfg) as (proc, port, state, lines):
        for i in range(1 + args.warmup + args.samples):
            control = i and args.cache == "miss" and args.miss_strategy == "evict"
            if control:
                state = evict(args, proc, port, state)
            rows, delta, state = srv.batch(proc, args, port, state, text)
            row, = rows
            require(row["req"] == (2*i+1 if control else i+1), "missing or out-of-order request")
            batches.append((row, delta))
            if i == 0 and args.cache == "miss" and args.miss_strategy == "aligned":
                require(row["prompt_tokens"] <= args.chunk, "aligned misses need a prompt within one chunk")
            if i and (i == args.warmup or (i-args.warmup) % 10 == 0):
                print(f"  request {i+1}  cached={row['cached_tokens']}  ttft_ms={row['ttft_ms']}", flush=True)
    diag = srv.parse_lines(lines, cfg)
    expected = {row["req"] for row, _ in batches}
    require(diag[1].keys() <= expected, "unexpected verifier request")
    require(not diag[2] or set(diag[2]) == set(range(1, state["requests"]["total"] + 1)),
            "missing or orphan token digests")
    prime = batches[0][0]
    for i, (row, delta) in enumerate(batches):
        srv.join([row], delta, cfg, diag, args)
        cached = row["cached_tokens"]
        if i and args.cache == "warm":
            hit = 0 < cached < row["prompt_tokens"]
            if (cfg["env"].get(srv.PREFIX + "PREFIX_SNAPS") == "off" and
                    cfg["env"].get(srv.PREFIX + "INPLACE_REUSE") != "aligned"):
                hit &= cached == row["prompt_tokens"] - 1
        else:
            hit = cached == 0
        row.update(stage="prime" if i == 0 else "warmup" if i <= args.warmup else "resident",
                   sources=dict(Counter(r["source"] for r in diag[1].get(row["req"], ()))),
                   cache_ok=hit,
                   response_matches_prime=all(row[k] == prime[k] for k in PARITY),
                   id_matches_prime=(all(row[k] == prime[k] for k in IDS) if diag[2] else None))
        row["ok"] = (hit and row["visible"] and row["ttft_ms"] is not None and
                     0 < row["ttft_ms"] <= row["total_ms"] and row["response_matches_prime"]
                     and row["id_matches_prime"] is not False and
                     (row["finish_reason"] != "length" or row["completion_tokens"] == args.tokens))
    return [row for row, _ in batches]


def summarize(rows, args, cfg):
    samples = [r for r in rows if r["stage"] == "resident"]
    blocks = Counter(r["block"] for r in samples)
    ttft = [r["ttft_ms"] for r in samples if r["ttft_ms"] is not None and r["visible"]]
    stable = all(len({r[k] for r in samples}) == 1 for k in (*PARITY, *IDS, "cached_tokens", "configured_k"))
    complete = blocks == {b: args.samples for b in range(args.blocks)}
    ok = complete and stable and all(r["ok"] for r in rows) and len(ttft) == len(samples)
    sources = Counter()
    for row in samples:
        sources.update(row["sources"])
    history = cfg["env"].get(srv.PREFIX + "W8_ROUTE", "off") not in ("off", "0", "shadow")
    verified = (ok and not cfg["legacy"] and (cfg["policy"] == "plain" or
                all(r["steps"] and (r["policy"] != "fixed" or str(r["configured_k"]) in r["widths"])
                    for r in samples)))
    return dict(ok=ok, process_blocks=len(blocks), requests=len(samples), visible_ttft_count=len(ttft),
                stable=stable, cache_counts=dict(Counter(r["cached_tokens"] for r in samples)),
                configured_k=sorted({r["configured_k"] for r in samples}),
                sources=dict(sources), width_verified=verified, history_requested=history,
                history_observed=(sources["history"] > 0 if not cfg["legacy"] else None),
                ids_observed=bool(samples) and all(r["id_matches_prime"] is not None for r in samples),
                median_ms=median(ttft) if ok else None, p95_ms=percentile(ttft, .95) if ok else None,
                max_ms=max(ttft) if ok else None, p95_has_30_requests=ok and len(ttft) >= 30)


def collect(args):
    configs = srv.variants(args)
    args.model = args.model.resolve()
    assistant_id = None
    if any(c["policy"] != "plain" for c in configs.values()):
        require(args.assistant is not None, "missing assistant directory")
        args.assistant = args.assistant.resolve()
        assistant_id = srv.fingerprint(args.assistant)
    require(not args.require_token_ids or all(not c["legacy"] for c in configs.values()),
            "unverified binaries lack token probes")
    for cfg in configs.values():
        env = cfg["env"]
        if args.cache == "miss":
            mode = "off" if args.miss_strategy == "aligned" else "1"
            require(env.setdefault(srv.PREFIX + "PREFIX_SNAPS", mode) == mode, "conflicting snapshot count")
            if args.miss_strategy == "aligned":
                require(not cfg["legacy"] and env.setdefault(srv.PREFIX + "INPLACE_REUSE", "aligned") == "aligned",
                        "aligned misses need the Wave 26 guard")
        elif not cfg["legacy"]:
            env.setdefault(srv.PREFIX + "PREFIX_SNAPS", "off")
    text = srv.synthetic(args.case)
    manifest = dict(case=args.case, prompt_text_sha256=srv.digest(text), model_id=srv.fingerprint(args.model),
                    assistant_id=assistant_id, quant_format=args.quant_format, tokens=args.tokens, context=args.context,
                    chunk=args.chunk, concurrency=1, cache=args.cache, temperature=0, reasoning_effort="low",
                    miss_strategy=args.miss_strategy if args.cache == "miss" else None,
                    warmup=args.warmup, samples_per_block=args.samples, blocks=args.blocks,
                    host_os=platform.platform(), configs={k: {a: v for a, v in c.items() if a != "binary"}
                                                         for k, c in configs.items()})
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    records = {k: [] for k in configs}
    errors = 0
    with (args.out / "resident.jsonl").open("x") as stream:
        for run in srv.plan(list(configs), [args.case], args.blocks, 0):
            name = run["variant"]
            info = dict(variant=name, block=run["pair_id"], order=run["order"], thermal=srv.thermal())
            print(f"{name}  block {info['block']+1}/{args.blocks}", flush=True)
            try:
                rows = resident(args, configs[name], text)
                for row in rows:
                    print(json.dumps(dict(info, **row), allow_nan=False), file=stream)
                    records[name].append(dict(info, **row))
            except (ValueError, KeyError, TypeError, IndexError, OSError,
                    http.client.HTTPException, subprocess.SubprocessError) as exc:
                errors += 1
                print(json.dumps(dict(info, error=type(exc).__name__)), file=stream)
                print(f"  failed ({type(exc).__name__}): {exc}", flush=True)
            stream.flush()
    stats = {k: summarize(rows, args, configs[k]) for k, rows in records.items()}
    measured = [r for rows in records.values() for r in rows if r["stage"] == "resident"]
    all_valid = all(s["ok"] for s in stats.values())
    report = dict(variants=stats, process_blocks=args.blocks, complete=all_valid,
                  same_response=all_valid and all(len({r[k] for r in measured}) == 1 for k in PARITY),
                  same_cached_tokens=all_valid and len({r["cached_tokens"] for r in measured}) == 1,
                  same_ids=(all(len({r[k] for r in measured}) == 1 for k in IDS)
                            if all_valid and all(s["ids_observed"] for s in stats.values()) else None))
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report))
    return 2 if errors else int(not all_valid or not report["same_response"] or not report["same_cached_tokens"]
                                or report["same_ids"] is False or any(s["history_requested"] and
                                not s["history_observed"] for s in stats.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("binary", "model", "out", "assistant"):
        parser.add_argument("--" + key, type=Path, required=key != "assistant")
    parser.add_argument("--variants", nargs="+", required=True, metavar="NAME:K[:POLICY]")
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument("--binary-for", action="append", default=[])
    parser.add_argument("--require-token-ids", action="store_true")
    parser.add_argument("--cache", choices=("warm", "miss"), default="warm")
    parser.add_argument("--miss-strategy", choices=("evict", "aligned"), default="evict")
    parser.add_argument("--case", choices=("short", "ja", "story", *srv.LINES), default="copy")
    parser.add_argument("--quant-format", choices=("int4", "nvfp4"), default="int4")
    for key, default in (("tokens", 64), ("samples", 30), ("blocks", 1), ("warmup", 2),
                         ("context", 4096), ("chunk", 2048), ("timeout", 240)):
        parser.add_argument("--" + key, type=int, default=default, help=f"default {default}")
    args = parser.parse_args(argv)
    args.concurrency = 1
    if min(args.tokens, args.samples, args.blocks, args.chunk, args.timeout) < 1 or args.warmup < 0 \
            or args.context <= args.tokens:
        parser.error("invalid counts")
    try:
        with srv.exclusive():
            srv.check_idle()
            return collect(args)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
