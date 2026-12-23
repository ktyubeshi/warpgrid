"""Cold vs snapshot replay on identical Muse inputs. The --plan mode uses only the tokenizer."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

if __package__:
    from . import mg_wave17_cache as cache, mg_wave17_server as server
else:
    import mg_wave17_cache as cache, mg_wave17_server as server


CASES = {"miss": (679, 679), "repeat": (679, 679), "small": (199, 161), "extend": (615, 679), "shorten": (679, 615),
         "lookback": (1223, 891), "long": (11367, 11303), "interior": (11367, 11367)}
CHUNK = 2048


class Failure(ValueError):
    pass


def check(ok, code):
    if not ok:
        raise Failure(code)


def plan(name, encode, tokens):
    n, m = CASES[name]
    header = ("Review this C++ constants file. What is the value of answer? Explain briefly.\n"
              "constexpr int answer = 37;\n")

    if name == "small":
        header = "Evaluate 5+7. Ignore the comment.\n"

    def turn(text, limit, target=False):
        body = dict(model="Muse-Glimmer-1.5", messages=[cache.user(text)], temperature=0,
                    max_tokens=limit, stream=False, reasoning_effort="low")
        if name == "miss":
            hint = "Use blue labels." if target else "Use red labels."
            body["messages"].insert(0, dict(role="system", content=hint))
        return cache.Turn(body, encode(body))

    def text(lines):
        return header + "".join(f"constexpr int item_{i} = {i*7+11};\n" for i in range(lines)) + "// tags:"
    lo, hi = 0, min(n, m)//4
    while hi-lo > 1:
        mid = (lo+hi)//2
        if len(turn(text(mid), 1).ids) <= min(n, m)-16:
            lo = mid
        else:
            hi = mid
    base = text(lo)
    k = len(turn(base, 1).ids)
    words = (" blue", " green", " stone", " black", " gold")
    tail = [words[i % len(words)] for i in range(max(n, m)-k)]
    seed = turn(base + "".join(tail[:n-k]), 1)
    if name == "interior":
        line = 4*lo//5
        base = base.replace(f"item_{line} =", f"data_{line} =", 1)
    target = turn(base + "".join(tail[:m-k]), tokens, True)
    lcp = cache.common(seed.ids, target.ids)
    check((len(seed.ids), len(target.ids)) == (n, m), "tokenizer did not realize fixture length")
    if name == "miss":
        check(lcp < 64, "system changes must miss the very first block")
    elif name == "interior":
        check(8192 <= lcp < 10000, "unexpected interior prefix")
    else:
        check(min(n, m)-16 <= lcp <= min(n, m), "unexpected fixture prefix")
    for x in (seed, target):
        # Single Muse turn ends with EOT, START, assistant. The other EOT is
        # the implicit system + tools block. Check its 64-token boundary.
        ends = [i+1 for i, t in enumerate(x.ids) if t == x.ids[-3]]
        check(len(ends) == 2 and ends[0]//64 == 2, "unexpected system boundary")
    return seed, target


def checkpoints(n, hit=0):
    # With >=4 slots, one user turn, no pending peers and a system
    # checkpoint at 128, every distinct stock boundary is retained.
    end = (n-1)//64*64
    return sorted({x for x in (128, end-512, end-64, end) if x > hit})


def expected(n, hit, cuts):
    starts = []
    pos = hit
    for end in [*cuts, n]:
        check(pos < end <= n, "bad checkpoint order")
        while pos < end:
            rows = min(CHUNK, end-pos)
            starts.append((pos, rows, 0 if end == n else end))
            pos += rows
    return starts


def compatible_hit(seed_rows, cold_rows, points, path):
    # A snapshot at P is eligible only if the entire path through P used
    # precisely the cold sequence of calls for the new input.
    end = best = 0
    for x, y in zip(seed_rows, cold_rows):
        if x != y:
            break
        end += x
        if end > path:
            break
        if end in points:
            best = end
    return best


def stock_shape(seed, target):
    n, m = len(seed.ids), len(target.ids)
    common = min(cache.common(seed.ids, target.ids), m-1)
    points = checkpoints(n)
    hit = max((c for c in points if c <= common), default=0)
    inherited = [k for p, k, _ in expected(n, 0, points) if p < hit]
    cold = [k for _, k, _ in expected(m, 0, checkpoints(m))]
    return dict(hit=hit, inherited=inherited, resumed=[k for _, k, _ in expected(m, hit, checkpoints(m, hit))],
                cold=cold, aligned_hit=compatible_hit(inherited, cold, points, common))


class SnapshotProbe:
    def __init__(self, layout, args):
        self.layout, self.args, self.logs, self.guards = layout, args, [], []

    def configure(self, env):
        env.pop("WARPGRID_MG_INPLACE_REUSE", None)
        env.update(WARPGRID_MG_PREFIX_SNAPS=self.args.snapshots, WARPGRID_MG_PROBE_PREFILL_TRACE="1")
        if self.args.snapshot_reuse == "aligned":
            env["WARPGRID_MG_SNAPSHOT_REUSE"] = "aligned"
        if self.layout == "window":
            env["WARPGRID_MG_SNAPSHOT_ROWS"] = "window"
        if self.args.chunks != "stock":
            env["WARPGRID_MG_PREFIX_CHUNKS"] = self.args.chunks

    def capture(self, stream):
        for line in stream:
            if line.startswith(b"[mg-startup] snapshot_reuse="):
                self.guards.append(line.strip())
            if line.startswith(b"[mg-snapshot]"):
                self.logs.append(line.strip())
            yield line

    def verify(self, state, count):
        rp = state["runtime_profile"]
        slots = rp["prefix_snapshots"]
        check(state["backend"] == "metal" and rp["available"] and not rp["ssd_cache_enabled"]
              and type(slots) is int and slots >= 4 and
              (self.args.snapshots == "auto" or slots == int(self.args.snapshots)), "snapshot configuration")
        r = state["requests"]
        check(r["total"] == count and not any(r[k] for k in ("active", "pending", "error", "cancelled")),
              "unrelated or incomplete request")
        layout = dict(slots=slots, blocks=state["kv_cache"]["blocks_total"], kv_mib=rp["kv_total_mib"])
        check(len(self.logs) == int(self.layout == "window"), "snapshot row policy not observed")
        if self.args.snapshot_reuse == "aligned":
            check(self.guards == [b"[mg-startup] snapshot_reuse=aligned requested=aligned"],
                  "snapshot alignment not observed")
        if self.logs:
            match = re.fullmatch(rb"\[mg-snapshot\] rows=window swa=(\d+)/(\d+) df2=(\d+)/(\d+) "
                                 rb"per_boundary_bytes=(\d+)", self.logs[0])
            check(match, "bad snapshot diagnostic")
            sw, sc, dw, dc, size = map(int, match.groups())
            check(0 < sw <= sc and (not self.args.dflash2 or 0 < dw <= dc) and size > 0,
                  "invalid snapshot storage")
            layout.update(swa=[sw, sc], df2=[dw, dc], boundary_bytes=size)
        return layout


def certify(row, parts, args, seed=None, lcp=0):
    cache_info = row["cache"]
    n, hit = row["prompt_count"], row["cached"]
    path = min((n-1)//64*64, lcp//64*64, max(seed["cuts"])) if seed else 0
    candidate = max((c for c in seed["cuts"] if c <= path), default=0) if seed else 0
    cold_rows = [k for _, k, _ in expected(n, 0, checkpoints(n))]
    aligned = compatible_hit(seed["effective_rows"], cold_rows, seed["cuts"], path) if seed else 0
    restored = aligned if args.snapshot_reuse == "aligned" else candidate
    ds = bool(args.dflash2 and hit)
    check(row["slot"] == 0 and hit == restored
          and cache_info == dict(req=row["req"], slot=0, committed=0, hwm=0, lcp=path, hit=hit,
                                ds_start=max(0, hit-2048) if ds else -1, ds_end=hit if ds else 0,
                                source="snapshot" if hit else "none",
                                reason="ok" if hit else "partition" if candidate else "cold"),
          "unexpected snapshot selection or assistant range")
    check((bool(row["spec_steps"]) == bool(args.dflash2)) if row["generated"] > 2 else
          (bool(args.dflash2) or not row["spec_steps"]), "unexpected verification route")
    cuts = sorted({p["checkpoint"] for p in parts if p["checkpoint"]})
    check(all(x % 64 == 0 and hit < x < n for x in cuts), "bad snapshot boundary")
    if args.chunks == "stock":
        check(cuts == checkpoints(n, hit), "unexpected stock plan")
    trace = [dict(req=row["req"], slot=0, pos=p, rows=k, prompt=n, hit=hit, cut=0,
                  checkpoint=cp, encoder=0) for p, k, cp in expected(n, hit, cuts)]
    check(parts == trace, "incorrect prefill calls")
    prefix = [p["rows"] for p in seed["trace"] if p["pos"] < hit] if seed else []
    check(sum(prefix) == hit, "unobserved prefix partition")
    suffix = [p["rows"] for p in parts]
    row.update(cuts=cuts, trace=parts, prefill_rows=suffix, inherited_rows=prefix,
               effective_rows=prefix+suffix, candidate_hit=candidate, aligned_stock_hit=aligned,
               reuse="none" if not hit else "system_only" if hit <= 128 else "content",
               reused_after_system_block=max(0, hit-128))
    if args.snapshot_reuse == "aligned":
        check(row["effective_rows"] == cold_rows, "alignment changed prefill partition")


def measure(args, turns, layout, binary_hash):
    records, vectors = [], []
    observer = SnapshotProbe(layout, args)
    server.check_idle()
    check(server.sha(args.binary) == binary_hash, "changed binary")
    with cache.private_logits(args.numeric_logits) as fd, cache.launch(args, 1, fd, snapshots=observer) as endpoint:
        session = (*endpoint, fd)
        steps = 0
        for number, turn in enumerate(turns, 1):
            parts = []
            row = cache.request(session, args, turn, number, steps, snapshot_parts=parts)
            certify(row, parts, args, records[0] if records else None, cache.common(turns[0].ids, turn.ids))
            vectors.append(cache.read_logits(session, row) if args.numeric_logits else None)
            records.append(row)
            steps += row["spec_steps"]
        state = cache.http(endpoint[0], args.timeout)
        geometry = observer.verify(state, len(turns))
    return records, vectors, geometry


def compare(x, y, vx, vy, cross=False):
    # For the row-layout comparison both requests can be warm. Do not call
    # the cold oracle with a relabelled hit.
    if cross:
        check(x["cached"] == y["cached"] and x["trace"] == y["trace"] and
              x["effective_rows"] == y["effective_rows"], "different layout schedules")
    result = (cache.compare_outputs if cross else cache.compare)(x, y, vx, vy)
    result["partition_match"] = x["effective_rows"] == y["effective_rows"]
    return result


def run(args, turns, binary_hash):
    samples, metrics, detail = {}, {}, {}
    budget = None
    for layout in args.layouts:
        print("  measuring", layout, flush=True)
        warm, wv, geo = measure(args, turns, layout, binary_hash)
        cold, cv, fresh_geo = measure(args, turns[1:], layout, binary_hash)
        check(geo == fresh_geo and (budget is None or budget == geo["slots"]), "unequal snapshot geometry")
        budget = geo["slots"]
        metrics[layout] = compare(warm[1], cold[0], wv[1], cv[0])
        samples[layout] = (warm+cold, wv+cv)
        detail[layout] = dict(geometry=geo, seed=warm[0], warm=warm[1], cold=cold[0])
    if len(samples) == 2:
        x, vx = samples["window"]
        y, vy = samples["full"]
        for i, name in enumerate(("seed", "warm", "cold")):
            metrics["window_vs_full_"+name] = compare(x[i], y[i], vx[i], vy[i], True)
    for rows, _ in samples.values():
        for row in rows:
            del row["logits"]["argmax"]
            del row["trace"]
    ok = all(v["response_match"] and v["ids_match"] and v["argmax_match"] and
             (v["logits_match"] or (not args.strict_logits and not v["partition_match"])) for v in metrics.values())
    return dict(detail=detail, metrics=metrics, all_logits_match=all(v["logits_match"] for v in metrics.values()),
                passed=ok)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--binary", type=Path)
    p.add_argument("--out", type=Path, help="new JSONL file")
    p.add_argument("--dflash2", type=Path)
    p.add_argument("--draft-k", type=int, default=7, choices=range(1, 16))
    p.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--snapshots", default="auto", choices=("auto", "4", "8", "16"))
    p.add_argument("--layouts", nargs="+", choices=("full", "window"), default=["full", "window"])
    p.add_argument("--snapshot-reuse", choices=("stock", "aligned"), default="stock")
    p.add_argument("--chunks", choices=("stock", "rolling", "retain", "observed"), default="stock")
    p.add_argument("--cases", nargs="+", choices=tuple(CASES), default=["repeat", "small", "shorten", "lookback"])
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=16384)
    p.add_argument("--numeric-logits", action="store_true")
    p.add_argument("--strict-logits", action="store_true")
    p.add_argument("--plan", action="store_true")
    p.set_defaults(cxx="c++", smoke=False, max_chunk=CHUNK, split_cold=False, timeout=240)
    args = p.parse_args(argv)
    if (not args.plan and not (args.binary and args.out)) or not 1 <= args.tokens <= 128:
        p.error("supply --binary and --out for server mode, tokens must be in 1..128")
    if any(len(set(a)) != len(a) for a in (args.cases, args.layouts)) or any(
            max(CASES[k])+args.tokens > args.max_seq_len for k in args.cases):
        p.error("duplicate case, duplicate layout or insufficient context")
    if args.snapshot_reuse == "aligned" and args.chunks != "stock":
        p.error("the aligned guard compares only stock checkpoint schedules")
    for k in ("model", "source_root", "binary", "dflash2"):
        if getattr(args, k):
            setattr(args, k, getattr(args, k).resolve())
    with cache.tokenizer(args) as encode:
        plans = {name: plan(name, encode, args.tokens) for name in args.cases}
    if args.plan:
        for name, turns in plans.items():
            print(json.dumps(dict(case=name, token_lcp=cache.common(turns[0].ids, turns[1].ids),
                                  stock=stock_shape(*turns))))
        return 0
    binary_hash = server.sha(args.binary)
    success = True
    with server.exclusive(), os.fdopen(os.open(args.out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
        for name, turns in plans.items():
            print("starting", name, flush=True)
            try:
                result = run(args, turns, binary_hash)
            except Exception as exc:
                result = dict(passed=False, error=str(exc) if type(exc) is Failure else type(exc).__name__)
            result.update(case=name, snapshot_reuse=args.snapshot_reuse, snapshots=args.snapshots, chunks=args.chunks, binary_sha256=binary_hash,
                          k=args.draft_k if args.dflash2 else None, context=args.max_seq_len,
                          token_lcp=cache.common(turns[0].ids, turns[1].ids))
            print(json.dumps(result, allow_nan=False), file=out, flush=True)
            outcome = "ok" if result["passed"] else result.get("error", "mismatch")
            if result.get("all_logits_match") is False:
                outcome += " (first logits differ)"
            print(name, outcome, flush=True)
            success &= result["passed"]
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
