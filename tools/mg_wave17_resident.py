"""Audit single-slot resident TTFT output and compare paired process blocks.

    python3 tools/mg_wave17_resident.py RESULTS --baseline c --out report.json

TTFT measures first SSE content or tool delta. server_ttft_ms measures the
engine's first token, which can be hidden reasoning. total_ms ends at DONE.
Positive percent change means a larger value (slower time, faster tok/s).
Resample process-block pairs, never individual repeated requests.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median

if __package__:
    from . import mg_wave17 as wave, mg_wave17_compare as proof, mg_wave17_ttft as bench
else:
    import mg_wave17 as wave, mg_wave17_compare as proof, mg_wave17_ttft as bench


require, integer, srv = wave.require, wave.integer, bench.srv
TIMES = ("ttft_ms", "server_ttft_ms", "total_ms", "server_total_ms")
HISTS = ("planned_widths", "draft_widths", "widths", "verify_rows", "sources", "shorten_reasons")
CONTROL = ("case", "prompt_text_sha256", "model_id", "assistant_id", "quant_format", "tokens",
           "context", "chunk", "concurrency", "cache", "temperature", "reasoning_effort", "miss_strategy", "host_os")
SOURCES = {"df2", "batch", "history", "ngram", "chained", "sampled"}
CACHE = ("PREFIX_SNAPS", "INPLACE_REUSE", "SNAPSHOT_ROWS", "SNAPSHOT_REUSE", "PREFIX_CHUNKS")
REASONS = {"adaptive", "history", "budget", "context", "batch", "verify", "proposal"}


def once(values, label):
    first = values[0]
    require(all(x == first for x in values), "unstable " + label)
    return first


def schedule(m):
    names = list(m["configs"])
    if "schedule" in m:
        order = list(bench.schedule(names, m["blocks"]))
        require(m["schedule"] == order and proof.is_sha(m.get("runner_sha256")), "invalid declared schedule")
        return order
    # Older files rotate the starting variant after each reversed pair.
    return [dict(variant=r["variant"], block=r["pair_id"], order=r["order"])
            for r in srv.plan(names, [m["case"]], m["blocks"], 0)]


def configuration(cfg, manifest):
    env = cfg["env"]
    require(cfg["legacy"] is False and proof.is_sha(cfg["binary_sha256"])
            and env[srv.PREFIX+"WIDTH_TRACE"] == "1" and env[srv.PREFIX+"OPT_PROFILE"] == "m3_ultra",
            "unverified binary or runtime")
    policy = cfg["policy"]
    requested = env.get(srv.PREFIX+"SPEC_POLICY")
    require((policy == "plain" and requested is None) or
            (policy in ("fixed", "elastic") and requested == policy) or
            (policy == "adaptive" and requested in ("draft_only", "vcap_only", "both")), "policy mismatch")
    snapshots = env[srv.PREFIX+"PREFIX_SNAPS"]
    mode = env.get(srv.PREFIX+"INPLACE_REUSE")
    require(snapshots in ("off", "auto") or (snapshots.isdecimal() and 1 <= int(snapshots) <= 64),
            "invalid checkpoint policy")
    require(mode is None or (snapshots == "off" and mode in ("lcp", "aligned", "tiled", "exact")),
            "inactive or unknown in-place policy")
    require(env.get(srv.PREFIX+"SNAPSHOT_ROWS", "full") in ("full", "window"),
            "invalid snapshot storage")
    if manifest["cache"] == "miss":
        evict = manifest["miss_strategy"] == "evict"
        require((evict and snapshots == "1") or (not evict and mode == "aligned"), "invalid miss configuration")


def checked(row, cfg, m, prime):
    require(all(integer(row[k]) for k in ("block", "order", "req")) and row["lane"] == 0
            and row["policy"] == cfg["policy"] and row["requested_k"] == cfg["requested_k"]
            and all(row[k] is True for k in ("ok", "visible", "response_matches_prime", "cache_ok")),
            "failed, invisible, or mislabeled request")
    warm = not prime and m["cache"] == "warm"
    r = wave.validate(dict(row, case_id=m["case"], max_tokens=m["tokens"], model_id=m["model_id"],
                           quant_format=m["quant_format"], cache="warm" if warm else "cold", flags=cfg,
                           pair_id=row["block"], temperature=0))
    n, g, hit = r["prompt_tokens"], r["completion_tokens"], r["cached_tokens"]
    require(n + m["tokens"] <= m["context"] and r["finish_reason"] in ("length", "stop", "tool_calls")
            and r["content_sha256"] and (n <= m["chunk"] or m["miss_strategy"] != "aligned"),
            "invalid length, content or stop")
    if warm:
        require(wave.valid_warm_hit(row, cfg["env"], m["chunk"]), "invalid warm hit")
    snapshots = cfg["env"][srv.PREFIX+"PREFIX_SNAPS"]
    if snapshots != "off":
        require(hit % 64 == 0, "partial snapshot block")
    memory = r.get("runtime_profile")
    if memory is not None:
        require(set(memory) == {"prefix_snapshots", "kv_total_mib"}, "unexpected memory report")
        count, mib = memory["prefix_snapshots"], memory["kv_total_mib"]
        require(integer(count) and type(mib) in (float, int) and math.isfinite(mib) and mib > 0
                and (count > 0 if snapshots == "auto" else count == (0 if snapshots == "off" else int(snapshots))),
                "missing or different effective snapshot allocation")
        if warm and count >= 4:
            require(hit == (n-1)//64*64, "missed longest primed snapshot")
    ids = r["output_sha256"] is not None
    require(ids == (r["prompt_sha256"] is not None) and r["id_matches_prime"] is (True if ids else None),
            "partial or inconsistent token evidence")
    require(all(type(r[k]) in (int, float) and math.isfinite(r[k]) and r[k] > 0 for k in TIMES)
            and math.isclose(r["server_total_ms"] - r["server_ttft_ms"], r["decode_ms"], abs_tol=1e-6)
            and (g == 1 or r["decode_ms"] > 0) and r["batch_ms"] == r["total_ms"] and r["start_offset_ms"] == 0,
            "inconsistent client or engine timings")
    cap, steps = r["configured_k"], r["steps"]
    require(integer(cap) and all(integer(r[k]) for k in wave.COUNTERS)
            and all(isinstance(r[k], dict) for k in HISTS), "missing width diagnostics")
    for key, allowed, count in (("sources", SOURCES, steps),
                                ("shorten_reasons", REASONS, steps-r["widths"].get(cap, 0))):
        hist = r[key]
        require(hist.keys() <= allowed and all(integer(x, 1) for x in hist.values())
                and sum(hist.values()) == count, "invalid " + key)
    if cap:
        require(steps and integer(r["first_verify_rows"], 2) and r["first_verify_rows"] in r["verify_rows"]
                and steps+r["accepted"]-r["committed"] in (0, int(r["finish_reason"] != "length"))
                and (not r["requested_k"] or cap == r["requested_k"]), "unobserved or clamped verifier")
        if r["policy"] == "fixed":
            require(all(cap in r[k] for k in HISTS[:3]) and "adaptive" not in r["shorten_reasons"],
                    "fixed width not planned, proposed and verified")
    else:
        require(r["first_verify_rows"] is None, "plain has verifier evidence")
    return r


def load(folder):
    m = proof.read_json(folder / "manifest.json")
    require(all(integer(m[k], 1) for k in ("samples_per_block", "blocks", "tokens", "context", "chunk"))
            and integer(m["warmup"]) and integer(m["concurrency"]) and m["concurrency"] == 1
            and integer(m["temperature"]) and m["temperature"] == 0 and m["host_os"]
            and m["reasoning_effort"] == "low" and m["prompt_text_sha256"] == srv.digest(bench.prompt(m["case"]))
            and proof.is_sha(m["model_id"]) and m["quant_format"] in ("int4", "nvfp4"), "invalid manifest")
    require((m["cache"] == "warm" and m["miss_strategy"] is None) or
            (m["cache"] == "miss" and m["miss_strategy"] in ("evict", "aligned")), "invalid cache mode")
    configs = m["configs"]
    require(len(configs) >= 2 and (proof.is_sha(m["assistant_id"]) if any(
            c["policy"] != "plain" for c in configs.values()) else m["assistant_id"] is None), "invalid model pair")
    for cfg in configs.values():
        configuration(cfg, m)
    groups = {k: [] for k in configs}
    raw = list(wave.records([folder / "resident.jsonl"]))
    size = 1 + m["warmup"] + m["samples_per_block"]
    require(len(raw) == len(configs)*m["blocks"]*size, "missing or excess records")
    signatures, evidence = [], []
    for process, run in enumerate(schedule(m)):
        name = run["variant"]
        cfg = configs[name]
        rows = []
        for i, row in enumerate(raw[process*size:(process+1)*size]):
            stage = "prime" if i == 0 else "warmup" if i <= m["warmup"] else "resident"
            require("error" not in row and all(row[k] == run[k] for k in ("variant", "block", "order"))
                    and row["stage"] == stage and row["req"] == i*(2 if m["miss_strategy"] == "evict" else 1)+1,
                    "wrong process schedule, stage or request")
            r = checked(row, cfg, m, i == 0)
            signatures.append(tuple(r[k] for k in bench.PARITY))
            evidence.append(tuple(r[k] for k in bench.IDS))
            rows.append(r)
        once([r["thermal"] for r in rows], "process thermal observation")
        once([r.get("runtime_profile") for r in rows], "process memory")
        once([r["configured_k"] for r in rows], "process width")
        once([r["cached_tokens"] for r in rows[1:]], "primed cache length")
        measured = rows[1+m["warmup"]:]
        history = cfg["env"].get(srv.PREFIX+"W8_ROUTE", "off") not in ("off", "0", "shadow")
        require(history == any(r["sources"].get("history") for r in measured), "wrong measured history route")
        groups[name].append(measured)
    for blocks in groups.values():
        for key in ("configured_k", "cached_tokens", "runtime_profile"):
            once([b[0].get(key) for b in blocks], key)
    once([blocks[0][0].get("runtime_profile") is not None for blocks in groups.values()], "memory coverage")
    return m, groups, once(signatures, "response or stopping"), once(evidence, "token evidence")


def block_value(block, metric):
    if metric == "decode_tps":
        return 1000*sum(r["completion_tokens"]-1 for r in block) / sum(r["decode_ms"] for r in block)
    return median(r[metric] for r in block)


def stats(blocks):
    rows = [r for b in blocks for r in b]
    first = rows[0]
    decode = first["completion_tokens"] > 1
    metrics = TIMES + (("decode_ms",) if decode else ())
    times = {}
    for k in metrics:
        values = [r[k] for r in rows]
        times[k] = dict(median=median(values), p95=wave.percentile(values, .95) if len(rows) >= 30 else None,
                        maximum=max(values))
    counters = {k: sum(r[k] for r in rows) for k in wave.COUNTERS}
    return dict(requests=len(rows), process_blocks=len(blocks), policy=first["policy"],
                requested_k=first["requested_k"], configured_k=first["configured_k"],
                cached_tokens=first["cached_tokens"], prompt_tokens=first["prompt_tokens"],
                recomputed=first["prompt_tokens"]-first["cached_tokens"],
                completion_tokens=first["completion_tokens"], finish=first["finish_reason"],
                memory=first.get("runtime_profile"), ids_observed=first["output_sha256"] is not None,
                thermal_blocks=sum(b[0]["thermal"] is not None for b in blocks),
                latency_ms=times, decode_tps=block_value(rows, "decode_tps") if decode else None,
                acceptance=wave.ratio(counters["accepted"], counters["drafted"]), **counters,
                **{k: wave.merged(rows, k) for k in HISTS})


def paired(left, right, sa, sb, draws, seed):
    metrics = list(sa["latency_ms"])
    if sa["decode_tps"] is not None:
        metrics.append("decode_tps")
    result = {}
    for key in metrics:
        changes = [100*(block_value(y, key)/block_value(x, key)-1) for x, y in zip(left, right, strict=True)]
        result[key] = dict(median_change_pct=median(changes), ci95=wave.bootstrap(changes, draws, seed))
        if key != "decode_tps":
            x, y = [stats["latency_ms"][key]["p95"] for stats in (sa, sb)]
            result[key]["p95_change_pct"] = 100*(y/x-1) if x is not None and y is not None else None
    if sa["memory"]:
        result["kv_change_mib"] = sb["memory"]["kv_total_mib"] - sa["memory"]["kv_total_mib"]
    result["cached_change_tokens"] = sb["cached_tokens"] - sa["cached_tokens"]
    return result


def verify_probe(run, probe, links):
    m, groups, response, ids = run
    pm, pg, presponse, pids = probe
    require(not ids[0] and pids[0] and not ids[1] and pids[1], "need separate uninstrumented and ID runs")
    require(list(groups) == list(pg) and response == presponse and all(m[k] == pm[k] for k in CONTROL)
            and m.get("runner_sha256") == pm.get("runner_sha256"), "probe control or response mismatch")
    if links is not None:
        require(links["schema"] == "mg-wave17-links-v1" and set(links["variants"]) == set(groups),
                "invalid shared-build links")
    for name in groups:
        def link_flags(cfg):
            data = dict(cfg)
            data["binary"] = data.pop("binary_sha256")
            return data
        a, b = (link_flags(p["configs"][name]) for p in (m, pm))
        require(a["binary"] != b["binary"] and dict(a, binary=b["binary"]) == b,
                "different probe settings or identical binaries")
        if links is not None:
            proof.check_link(links["variants"][name], a, b)
        x, y = groups[name][0][0], pg[name][0][0]
        require(all(x.get(k) == y.get(k) for k in ("cached_tokens", "configured_k", "runtime_profile")),
                "different observed probe state")
    return dict(ids_match=True, same_response=True, linked=links is not None,
                requests_per_variant=pm["samples_per_block"]*pm["blocks"])


def analyze(folder, baseline, *, probe=None, links=None, allow_cache_change=False, allow_width_change=False,
            draws=10000, seed=17):
    require(integer(draws, 1) and (not links or probe), "invalid draws or missing probe")
    run = load(folder)
    m, groups, signature, ids = run
    require(baseline in groups, "missing baseline")
    if allow_cache_change:
        require(m["cache"] == "warm" and m.get("allow_cache_change", True) is True,
                "different cache lengths require an explicit warm cache comparison")
    variants = {name: stats(blocks) for name, blocks in groups.items()}
    hits = {}
    for name, stats_for_variant in variants.items():
        cfg = m["configs"][name]
        cache_env = {k: cfg["env"].get(srv.PREFIX+k) for k in CACHE}
        stats_for_variant.update(cache_env=cache_env, binary_sha256=cfg["binary_sha256"])
        policy = tuple(cache_env.values()) if allow_cache_change else ()
        hit = stats_for_variant["cached_tokens"]
        require(hits.setdefault(policy, hit) == hit, "inconsistent cross-variant cache lengths")
    if not allow_width_change:
        once([(s["requested_k"], s["configured_k"], s["policy"]) for s in variants.values()],
             "cross-variant width or policy")
    evidence = verify_probe(run, load(probe), proof.read_json(links) if links else None) if probe else None
    if evidence:
        evidence.update(manifest_sha256=proof.sha(probe/"manifest.json"), records_sha256=proof.sha(probe/"resident.jsonl"))
    linked = evidence is not None and evidence["linked"]
    comparisons = {name: paired(groups[baseline], blocks, variants[baseline], variants[name], draws, seed)
                   for name, blocks in groups.items() if name != baseline}
    p95_ready = m["samples_per_block"]*m["blocks"] >= 30
    return dict(baseline=baseline, controls={k: m[k] for k in CONTROL}, variants=variants, comparisons=comparisons,
                manifest_sha256=proof.sha(folder/"manifest.json"), records_sha256=proof.sha(folder/"resident.jsonl"),
                pairs=m["blocks"], samples_per_block=m["samples_per_block"], warmup=m["warmup"],
                same_response=True, timed_ids_match=True if ids[0] else None,
                timed_run="with_ids" if ids[0] else "without_ids", separate_probe=evidence,
                linked_probe_sha256=proof.sha(links) if linked else None,
                p95_ready=p95_ready, balanced_order=m["blocks"] % 2 == 0,
                ten_pairs=m["blocks"] >= 10, allow_cache_change=allow_cache_change,
                allow_width_change=allow_width_change, draws=draws, seed=seed,
                estimator="median paired block percentage change (positive means larger)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--baseline", required=True)
    p.add_argument("--probe", type=Path)
    p.add_argument("--links", type=Path, help="shared-build attestation from mg_wave17_compare.py --link")
    p.add_argument("--allow-cache-change", action="store_true")
    p.add_argument("--allow-width-change", action="store_true")
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--out", type=Path, required=True)
    args = vars(p.parse_args(argv))
    out = args.pop("out")
    try:
        report = analyze(**args)
        with out.open("x") as f:
            print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False), file=f)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        p.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
