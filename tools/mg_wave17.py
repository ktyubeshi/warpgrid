"""Audit local Wave 17 per-request JSONL and print only aggregate measurements.

    python3 tools/mg_wave17.py runs/*.jsonl --baseline C15 --out summary.json

One JSON object per HTTP request. Each of these keys is required.

* case_id identifies one prompt/workload and cache condition. Only case_tag(case_id)
  appears in reports. variant is a public label (e.g. C15). pair_id is a
  nonnegative integer shared across variants. Distinct concurrent requests use
  lane=0..concurrency-1 within the same pair. Default concurrency is one.
* flags is a stable, nonempty object with build, binary, environment, geometry,
  sampler and other per-variant settings. model_id identifies weights and
  tokenizer. quant_format is int4 or nvfp4. Keep all raw data outside Git.
* policy is plain, fixed, adaptive, elastic or unverified. requested_k can be
  null if omitted. configured_k is the post-cap value (0 on plain). widths and
  verify_rows are independent sparse histograms, e.g. {"7":12} and {"8":12}.
  Never infer verify_rows from the request or aggregate draft count. Explicit
  null means unavailable for unverified or adaptive/elastic observations.
  Fixed runs shortened by context, tail etc. also need shorten_reasons, e.g.
  {"tail":1}. Optional planned_widths and draft_widths record planned and
  proposed widths before any later verification cap.
* steps, drafted, accepted and committed describe speculative rounds only.
  drafted counts candidates actually verified, accepted excludes anchor and
  bonus. committed counts emitted output including bonus after clipping.
  Scalar fallback output is separate. For plain use zeroes and empty histograms.
  For uninstrumented builds explicitly use null for unavailable counters.
* cache is cold or warm (intended reuse, including a possible miss). Include
  cached_tokens, prompt_tokens, completion_tokens, max_tokens, finish_reason
  and ok (false for correctness failures). prompt_sha256 and output_sha256
  hash the token sequences. content_sha256 hashes the HTTP response channels.
  Use explicit null when unavailable. Text agreement cannot prove ID parity.
* total_ms measures HTTP latency, ttft_ms measures send to first visible text
  or tool delta (null when absent). decode_ms measures time after the first
  consumed output token, including reasoning. Never subtract visible TTFT
  from total_ms for decode speed. Use null if the decode clock is unavailable.

Optional phase is measure (default) or warmup. Put order, thermal and seed
outside flags. Use a numeric order within each pair to audit alternation.
Optional peak_bytes, prefill_ms, draft_ms, verify_ms, commit_ms
and batch_ms are aggregated when present. batch_ms is the same wall duration
from first send to last completion on every lane in the batch. Additional
metadata stays local. Use one case_id per cache state, workload and length.
Use --allow-width-change to explicitly compare fixed widths or adaptive policies.
An explicit plain baseline also permits comparisons with speculative candidates.
Percentile intervals resample pairs of completed trials. A positive decode
gain means faster and a positive latency change means slower. The p95 uses
nearest rank. Counts below 30 requests per condition are descriptive only.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import median


COUNTERS = ("steps", "drafted", "accepted", "committed")
HASHES = ("prompt_sha256", "output_sha256", "content_sha256")
TIMES = ("total_ms", "ttft_ms", "decode_ms")
OPTIONAL = ("prefill_ms", "draft_ms", "verify_ms", "commit_ms", "batch_ms", "peak_bytes")
CONFIG = ("flags", "model_id", "quant_format", "policy", "requested_k", "configured_k",
          "cache", "max_tokens", "concurrency")
REQUIRED = (*CONFIG[:-1], "case_id", "variant", "pair_id", "widths", "verify_rows",
            "cached_tokens", "prompt_tokens", "completion_tokens", "finish_reason", "ok",
            *HASHES, *COUNTERS, *TIMES)


def require(test, reason):
    if not test:
        raise ValueError(reason)


def case_tag(case_id):
    return hashlib.sha256(case_id.encode("utf-8")).hexdigest()[:16]


def integer(value, minimum=0):
    return type(value) is int and minimum <= value < 2**63


def valid_warm_hit(row, env, chunk):
    """Check a primed identical prompt against the requested cache policy."""
    prompt, hit = row["prompt_tokens"], row["cached_tokens"]
    if not integer(prompt, 1) or not integer(hit, 1) or not integer(chunk, 1):
        return False
    mode = env.get("WARPGRID_MG_INPLACE_REUSE")
    if env.get("WARPGRID_MG_PREFIX_SNAPS") not in ("off", "0"):
        return mode is None and hit < prompt and hit % 64 == 0
    if mode in ("exact", "exact+tiled"):
        return hit == prompt
    base = (prompt - 1) // chunk * chunk
    if mode in (None, "aligned"):
        return hit == base
    if mode == "tiled":
        # Identical prompts use the last eligible 128-row tile. Retention
        # checks can fall back to the aligned base (mg_checked_prefill_hit).
        extra = max(0, prompt - base - 385) // 128 * 128
        return hit == base or (chunk == 2048 and prompt >= chunk and hit == base + extra)
    return mode == "lcp" and hit == prompt - 1


def ratio(top, bottom):
    if top is None or not bottom:
        return None
    value = top / bottom
    require(math.isfinite(value), "non-finite ratio")
    return value


def histogram(data, key, lo, hi):
    require(isinstance(data, dict), f"invalid {key}")
    result = {}
    for width, n in data.items():
        require(isinstance(width, str) and re.fullmatch(r"[1-9][0-9]?", width)
                and lo <= int(width) <= hi and integer(n), f"invalid {key} bucket")
        if n:
            result[int(width)] = n
    return result


def check_width(r):
    policy, cap = r["policy"], r["configured_k"]
    require(policy in ("plain", "fixed", "elastic", "adaptive", "unverified"), "invalid policy")
    require(r["requested_k"] is None or integer(r["requested_k"]), "invalid requested_k")
    unknown = policy in ("elastic", "adaptive", "unverified")
    require((unknown and cap is None) or (integer(cap) and cap <= 15 and (cap == 0) == (policy == "plain")),
            "invalid configured_k")
    if cap and r["requested_k"]:
        require(cap <= r["requested_k"], "configured width exceeds requested limit")
    for key in COUNTERS:
        require(integer(r[key]) or (unknown and r[key] is None), f"invalid {key}")
    steps, drafted, accepted, committed = (r[key] for key in COUNTERS)
    if policy == "plain":
        require(r["requested_k"] in (None, 0) and not any(r[k] for k in COUNTERS), "plain has speculation")
    for key, lo, hi in (("widths", 1, cap), ("verify_rows", 2, (cap or 15) + 1),
                        ("planned_widths", 1, cap), ("draft_widths", 1, cap)):
        if r.get(key) is None:
            require(unknown or key in ("planned_widths", "draft_widths"), f"missing {key}")
            continue
        r[key] = hist = histogram(r[key], key, lo, hi or 15)
        require(steps is None or sum(hist.values()) == steps, f"{key} step mismatch")
        total = sum((k - int(key == "verify_rows")) * n for k, n in hist.items())
        if drafted is not None:
            require(total >= drafted if key in ("planned_widths", "draft_widths") else total == drafted,
                    f"{key} drafted mismatch")
    widths, rows = r["widths"], r["verify_rows"]
    if widths is not None and r.get("draft_widths") is not None:
        for k in widths:
            require(sum(n for w, n in r["draft_widths"].items() if w >= k)
                    >= sum(n for w, n in widths.items() if w >= k), "verified more than proposed")
    if widths is not None and rows is not None:
        require({k + 1: n for k, n in widths.items()} == rows, "wrong verify rows including anchor")
    if policy == "fixed":
        reasons = r.get("shorten_reasons", {})
        require(isinstance(reasons, dict) and all(k and integer(n) for k, n in reasons.items())
                and sum(reasons.values()) == steps - widths.get(cap, 0), "unexplained fixed width change")
    if steps is not None and drafted is not None:
        require(steps <= drafted <= steps * (cap or 15), "impossible draft count")
    if drafted is not None and accepted is not None:
        require(accepted <= drafted, "accepted exceeds drafted")
    if committed is not None:
        require(committed <= max(0, r["completion_tokens"] - 1), "too many committed outputs")
        if steps is not None:
            require(steps <= committed and (accepted is None or committed <= steps + accepted),
                    "impossible committed count")


def validate(row):
    require(isinstance(row, dict), "expected JSON object")
    for key in REQUIRED:
        require(key in row, f"missing {key}")
    r = dict(phase="measure", concurrency=1, lane=0)
    r.update(row)
    require(isinstance(r["variant"], str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]{0,63}", r["variant"]),
            "invalid variant label")
    for key in ("case_id", "model_id", "finish_reason"):
        require(isinstance(r[key], str) and r[key].strip(), f"invalid {key}")
    require(isinstance(r["flags"], dict) and r["flags"], "missing configuration flags")
    r["flags"] = json.dumps(r["flags"], sort_keys=True, allow_nan=False)
    require(r["phase"] in ("measure", "warmup") and type(r["ok"]) is bool, "invalid phase or ok")
    require(isinstance(r["quant_format"], str) and r["quant_format"].lower() in ("int4", "nvfp4"),
            "invalid quantization")
    r["quant_format"] = r["quant_format"].lower()
    for key in ("pair_id", "lane", "cached_tokens", "completion_tokens"):
        require(integer(r[key]), f"invalid {key}")
    for key in ("prompt_tokens", "max_tokens", "concurrency"):
        require(integer(r[key], 1), f"invalid {key}")
    require(r["lane"] < r["concurrency"], "invalid lane")
    require(r["cache"] in ("cold", "warm") and r["cached_tokens"] <= r["prompt_tokens"]
            and (r["cache"] == "warm" or r["cached_tokens"] == 0), "inconsistent cache")
    n = r["completion_tokens"]
    require(n <= r["max_tokens"] and (not r["ok"] or (n > 0 and
            (r["finish_reason"] != "length" or n == r["max_tokens"]))), "invalid output length")
    for key in HASHES:
        require(r[key] is None or (isinstance(r[key], str) and re.fullmatch("[a-f0-9]{64}", r[key])),
                f"invalid {key}")
    for key in (*TIMES, *OPTIONAL, "temperature"):
        value = r.get(key)
        if value is None and key != "total_ms":
            continue
        require(type(value) in (int, float) and math.isfinite(value) and value >= 0, f"invalid {key}")
    require(r["total_ms"] > 0 and all((r[k] or 0) <= r["total_ms"] for k in ("decode_ms", "ttft_ms")),
            "invalid timing range")
    if r.get("batch_ms") is not None:
        require(r["batch_ms"] >= r["total_ms"], "batch shorter than request")
    check_width(r)
    r["decode_tps"] = ratio(1000 * (n - 1), r["decode_ms"]) if n > 1 else None
    r["prefill_tps"] = ratio(1000 * (r["prompt_tokens"] - r["cached_tokens"]), r.get("prefill_ms"))
    return r


def percentile(values, q):
    """Nearest-rank percentile of all observations."""
    return sorted(values)[max(0, math.ceil(len(values) * q) - 1)]


def bootstrap(gains, draws=10000, seed=17):
    """Resample complete independent pairs, never individual requests or tokens."""
    if len(gains) < 2:
        return None
    rng = random.Random(seed)
    samples = [median(rng.choices(gains, k=len(gains))) for _ in range(draws)]
    return [percentile(samples, q) for q in (0.025, 0.975)]


def merged(rows, key):
    if any(r.get(key) is None for r in rows):
        return None
    counts = Counter()
    for r in rows:
        counts.update(r[key])
    return {str(k): n for k, n in sorted(counts.items())}


def cells(records):
    """A measurement cell has one stable configuration and complete pair/lane keys."""
    result = defaultdict(dict)
    for line_no, raw in enumerate(records, 1):
        try:
            r = validate(raw)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"sample {line_no}: {exc}") from exc
        variants = result[r["case_id"]]
        cell = variants.setdefault(r["variant"], dict(warmup={}, measure={}))
        bucket = cell[r["phase"]]
        key = r["pair_id"], r["lane"]
        require(key not in bucket, "duplicate request in pair")
        bucket[key] = r
    require(result, "no samples")
    for variants in result.values():
        for cell in variants.values():
            rows = cell["measure"]
            require(rows, "no measured requests")
            first = next(iter(rows.values()))
            for key in (*CONFIG, "temperature"):
                require(all(r.get(key) == first.get(key) for r in rows.values()), f"mixed {key} in cell")
            for key in ("widths", "verify_rows", *COUNTERS):
                require(all((r[key] is None) == (first[key] is None) for r in rows.values()),
                        f"mixed availability of {key}")
            for lane in {r["lane"] for r in rows.values()}:
                requests = [r for r in rows.values() if r["lane"] == lane]
                for key in ("prompt_tokens", "prompt_sha256"):
                    require(len({r[key] for r in requests}) == 1, f"mixed {key} in lane")
            for batch in batches(rows).values():
                require(len(batch) == first["concurrency"], "missing lane")
                require(len({r.get("batch_ms") for r in batch}) == 1, "mixed batch duration")
    return result


def batches(records):
    result = defaultdict(list)
    for (pair, lane), row in sorted(records.items()):
        result[pair].append(row)
    return result


def summarize(cell):
    rows = list(cell["measure"].values())
    first = rows[0]
    groups = batches(cell["measure"])
    failed = sum(not r["ok"] for r in rows)
    result = {key: first[key] for key in ("policy", "configured_k", "requested_k", "cache",
                                          "quant_format", "concurrency", "max_tokens")}
    result.update(requests=len(rows), pairs=len(groups), failures=failed,
                  warmup_requests=len(cell["warmup"]),
                  thermal_observations=sum(r.get("thermal") is not None for r in rows),
                  id_observations=sum(r["output_sha256"] is not None for r in rows),
                  content_observations=sum(r["content_sha256"] is not None for r in rows),
                  http_ttft_observations=sum(r["ttft_ms"] is not None for r in rows))
    for key in ("widths", "verify_rows", "planned_widths", "draft_widths"):
        result[key] = merged(rows, key)
    observed = result["widths"]
    result["max_actual_k"] = max(map(int, observed), default=None) if observed is not None else None
    result["width_verified"] = first["policy"] == "plain" or (
        first["policy"] != "unverified" and first["configured_k"] is not None
        and all(r["widths"] and r["verify_rows"] and all(r[k] is not None for k in COUNTERS) and
                (r["policy"] != "fixed" or r["configured_k"] in r["widths"]) for r in rows))
    # Equal prompt and generation settings should be repeatable under greedy
    # decoding. Do not let coincidentally equal pairs hide a moving reference.
    result["unstable_greedy"] = not first.get("temperature") and any(
        len({(r["output_sha256"], r["content_sha256"], r["completion_tokens"], r["finish_reason"])
             for r in rows if r["lane"] == lane}) > 1 for lane in {r["lane"] for r in rows})

    def total(key):
        return None if any(r[key] is None for r in rows) else sum(r[key] for r in rows)

    for key in (*COUNTERS, "cached_tokens", "prompt_tokens", "completion_tokens"):
        result[key] = total(key)
    result["acceptance_rate"] = ratio(result["accepted"], result["drafted"])
    committed = result["committed"]
    result["committed_per_round"] = ratio(committed, result["steps"])
    result["scalar_output_tokens"] = (sum(max(0, r["completion_tokens"] - 1) for r in rows) - committed
                                      if committed is not None else None)
    result["median"] = {}
    for key in (*TIMES, "decode_tps", "prefill_tps", "cached_tokens", *OPTIONAL):
        values = [r.get(key) for r in rows]
        result["median"][key] = None if failed or None in values else median(values)
    # A serial rate uses total elapsed decode time rather than an unweighted
    # mean of short and long request speeds.
    result["serial_decode_tps"] = None
    if first["concurrency"] == 1 and result["median"]["decode_tps"] is not None:
        result["serial_decode_tps"] = ratio(1000 * (result["completion_tokens"] - len(rows)), total("decode_ms"))
    ttft = [r["ttft_ms"] for r in rows]
    result["p95_ttft_ms"] = None if failed or None in ttft else percentile(ttft, 0.95)
    result["p95_ready"] = result["p95_ttft_ms"] is not None and len(ttft) >= 30
    result["max_ttft_ms"] = None if result["p95_ttft_ms"] is None else max(ttft)
    result["peak_bytes"] = None if result["median"]["peak_bytes"] is None else max(r["peak_bytes"] for r in rows)
    # Concurrent lanes overlap. Sum each batch wall clock only once.
    result["batch_output_tps"] = None
    if result["median"]["batch_ms"] is not None:
        result["batch_output_tps"] = ratio(1000 * result["completion_tokens"],
                                           sum(batch[0]["batch_ms"] for batch in groups.values()))
    return result


def compare(base, candidate, reference_stats, stats, allow_width_change, draws, seed):
    left, right = base["measure"], candidate["measure"]
    require(left.keys() == right.keys(), "unpaired requests")
    pairs = [(left[k], right[k]) for k in sorted(left)]
    a, b = pairs[0]
    result = dict(pairs=stats["pairs"], requests=len(pairs), mismatches={}, missing={},
                  decode_gain_pct=None, bootstrap95_pct=None, p95_ttft_change_pct=None, p95_ready=False)
    order = defaultdict(set)
    for x, y in pairs:
        l, r = x.get("order"), y.get("order")
        order[x["pair_id"]].add(l < r if integer(l) and integer(r) and l != r else None)
    result["baseline_first_pairs"] = sum(x == {True} for x in order.values())
    result["candidate_first_pairs"] = sum(x == {False} for x in order.values())
    for key in (*HASHES, "completion_tokens", "finish_reason", "prompt_tokens", "cached_tokens"):
        observed = [(x[key], y[key]) for x, y in pairs if x[key] is not None and y[key] is not None]
        result["mismatches"][key] = sum(x != y for x, y in observed)
        result["missing"][key] = len(pairs) - len(observed)
    reasons = []
    if any(not x["ok"] or not y["ok"] for x, y in pairs):
        reasons.append("failed_request")
    if reference_stats["unstable_greedy"] or stats["unstable_greedy"]:
        reasons.append("unstable_greedy")
    for key in ("model_id", "quant_format", "max_tokens", "cache", "concurrency", "seed", "temperature"):
        if any(x.get(key) != y.get(key) for x, y in pairs):
            reasons.append("different_" + key)
    if not reference_stats["width_verified"] or not stats["width_verified"]:
        reasons.append("unverified_width")
    same_policy = (a["policy"], a["configured_k"]) == (b["policy"], b["configured_k"])
    result["same_policy_and_cap"] = same_policy
    if not same_policy and not allow_width_change and a["policy"] != "plain":
        reasons.append("different_width_or_policy")
    if any(result["mismatches"].values()):
        reasons.append("different_inputs_or_outputs")
    ids = ("prompt_sha256", "output_sha256")
    for key in HASHES:
        result[key.removesuffix("_sha256") + "_parity"] = (False if result["mismatches"][key]
                                                           else None if result["missing"][key] else True)
    result["id_parity"] = (False if any(result["mismatches"][k] for k in ids)
                           else None if any(result["missing"][k] for k in ids) else True)
    if result["id_parity"] is None:
        reasons.append("missing_id_hashes")
    result["reasons"] = reasons
    if reasons:
        return result
    p95, new_p95 = reference_stats["p95_ttft_ms"], stats["p95_ttft_ms"]
    if p95 and new_p95 is not None:
        result["p95_ttft_change_pct"] = 100 * (new_p95 / p95 - 1)
    result["p95_ready"] = reference_stats["p95_ready"] and stats["p95_ready"] and bool(p95)
    if any(not x["decode_tps"] or not y["decode_tps"] for x, y in pairs):
        reasons.append("missing_decode_rate")
        return result
    # Each independent experiment contributes one improvement to the bootstrap.
    # Simultaneous lanes remain paired and have equal weight within that trial.
    by_pair = defaultdict(list)
    for x, y in pairs:
        by_pair[x["pair_id"]].append(100 * (y["decode_tps"] / x["decode_tps"] - 1))
    gains = [median(values) for values in by_pair.values()]
    result["decode_gain_pct"] = median(gains)
    result["bootstrap95_pct"] = bootstrap(gains, draws, seed)
    return result


def analyze(records, baseline=None, *, allow_width_change=False, draws=10000, seed=17):
    require(integer(draws, 1), "invalid bootstrap count")
    result = dict(baseline=baseline, allow_width_change=allow_width_change, draws=draws, seed=seed, cases={})
    for case_id, variants in cells(records).items():
        stats = {name: summarize(cell) for name, cell in variants.items()}
        comparisons = {}
        if baseline is not None:
            require(baseline in variants, "missing baseline in case")
            for name, cell in variants.items():
                if name != baseline:
                    comparisons[name] = compare(variants[baseline], cell, stats[baseline], stats[name],
                                                allow_width_change, draws, seed)
        result["cases"][case_tag(case_id)] = dict(variants=stats, comparisons=comparisons)
    return result


def unique_fields(fields):
    require(len(fields) == len(dict(fields)), "duplicate JSON key")
    return dict(fields)


def records(paths):
    for path in paths:
        with path.open(encoding="utf-8") as source:
            for number, line in enumerate(source, 1):
                try:
                    yield json.loads(line, object_pairs_hook=unique_fields,
                                     parse_constant=lambda _: require(False, "non-finite JSON"))
                except ValueError as exc:
                    raise ValueError(f"invalid JSON on line {number}: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, help="new summary JSON file, default stdout")
    parser.add_argument("--baseline", help="public variant name for paired comparisons")
    parser.add_argument("--allow-width-change", action="store_true", help="compare different K or policies explicitly")
    parser.add_argument("--draws", type=int, default=10000, help="bootstrap replicates")
    parser.add_argument("--seed", type=int, default=17, help="bootstrap seed")
    args = parser.parse_args(argv)
    try:
        report = analyze(records(args.files), args.baseline, allow_width_change=args.allow_width_change,
                         draws=args.draws, seed=args.seed)
        output = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
        if args.out:
            with args.out.open("x", encoding="utf-8") as dest:
                print(output, file=dest)
        else:
            print(output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
