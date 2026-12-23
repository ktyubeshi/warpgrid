"""Compare fresh-process timings with independent probe evidence.

Create an explicit build attestation immediately after a paired build.

    python3 tools/mg_wave17_compare.py --link C=BUILD_C --link D=BUILD_D \\
      --attest-build 'make warpgrid tools/mg_server_probe, default Metal flags' --out links.json

Then pass two output directories from the same mg_wave17_server.py driver.

    python3 tools/mg_wave17_compare.py --normal TIMINGS --probe VALIDATION \\
      --links links.json --baseline C --out report.json

A probe records IDs for its own requests only. No token digests are assigned
to ordinary requests. The generic mg_wave17.py analyzer also accepts partial
legacy evidence. This gate requires the server driver's ordered samples,
clocks, verification counters and complete width histograms.

p95_gate is the pooled visible TTFT check. For concurrent requests the
confirmation gate also requires each HTTP issue-order lane to have 30 fresh
process pairs and no more than 5% p95 regression within the same case.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess

if __package__:
    from . import mg_wave17 as wave, mg_wave17_server as server
else:
    import mg_wave17 as wave
    import mg_wave17_server as server

require = wave.require
OBJECTS = [f"src/models/{name}/metal/model.o" for name in ("inkling", "qwen4", "muse_glimmer", "nemochonk")]
OBJECTS.append("src/metal/deepseek_v41_metal.o")
IDS = ("prompt_sha256", "output_sha256")
RESULT = ("content_sha256", "prompt_tokens", "cached_tokens", "completion_tokens", "finish_reason")
CONTROLS = ("model_id", "quant_format", "concurrency", "tokens", "cache", "runner_sha256", "input_sha256")


def is_sha(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(root, paths):
    pairs = sorted((name, sha(root / name)) for name in paths)
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()


def build(root, recipe):
    """Fingerprint a declared common build. This cannot infer flags from binaries."""
    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args], text=True).strip()
    paths = git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "Makefile", "src")
    paths = [name for name in paths.split("\0") if name]
    require(set(("Makefile", "src/main.cpp", "src/server.hpp")) <= set(paths), "incomplete source tree")
    normal, probe = root / "warpgrid", root / "tools/mg_server_probe"
    newest = max((root / name).stat().st_mtime_ns for name in OBJECTS + ["src/main.cpp", "src/server.hpp"])
    require(newest <= min(normal.stat().st_mtime_ns, probe.stat().st_mtime_ns), "stale binaries or objects")
    return dict(revision=git("rev-parse", "HEAD"), source_sha256=fingerprint(root, paths),
                objects_sha256=fingerprint(root, OBJECTS), common_build=recipe,
                probe_define="WARPGRID_MG_SERVER_PARITY", normal_sha256=sha(normal), probe_sha256=sha(probe))


def links(entries, recipe):
    require(recipe and recipe.strip(), "attest the shared build recipe and flags with --attest-build")
    trees, result = {}, {}
    for text in entries:
        name, sep, path = text.partition("=")
        require(sep and path and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,63}", name) and name not in result,
                "invalid or duplicate build alias")
        root = Path(path).resolve()
        if root not in trees:
            trees[root] = build(root, recipe)
        result[name] = trees[root]
    return dict(schema="mg-wave17-links-v1", variants=result)


def read_json(path):
    return json.loads(path.read_text(), object_pairs_hook=wave.unique_fields,
                      parse_constant=lambda _: require(False, "nonfinite manifest value"))


def check_driver_row(r):
    """Check normalized server evidence, including priming and warmup requests."""
    times = ("ttft_ms", "server_ttft_ms", "total_ms", "server_total_ms", "batch_ms")
    require(all(type(r.get(k)) in (int, float) and math.isfinite(r[k]) and r[k] > 0 for k in times)
            and r["server_total_ms"] <= r["total_ms"] + .001
            and r["server_ttft_ms"] <= r["ttft_ms"] + .001
            and r["decode_ms"] is not None
            and math.isclose(r["server_total_ms"] - r["server_ttft_ms"], r["decode_ms"], abs_tol=1e-6)
            and (r["completion_tokens"] == 1 or r["decode_ms"] > 0), "inconsistent client or engine timings")
    cap, steps = r["configured_k"], r["steps"]
    widths = ("planned_widths", "draft_widths", "widths")
    require(wave.integer(cap) and all(wave.integer(r[k]) for k in wave.COUNTERS)
            and all(isinstance(r.get(k), dict) for k in (*widths, "verify_rows", "shorten_reasons"))
            and "first_verify_rows" in r, "missing width diagnostics")
    reasons = r["shorten_reasons"]
    require(reasons.keys() <= {"adaptive", "history", "budget", "context", "batch", "verify", "proposal"}
            and all(wave.integer(x, 1) for x in reasons.values())
            and sum(reasons.values()) == steps-r["widths"].get(cap, 0), "invalid shorten_reasons")
    if cap:
        require(steps and wave.integer(r["first_verify_rows"], 2) and r["first_verify_rows"] in r["verify_rows"]
                and steps+r["accepted"]-r["committed"] in (0, int(r["finish_reason"] != "length"))
                and (not r["requested_k"] or cap == r["requested_k"]), "unobserved or clamped verifier")
        if r["policy"] == "fixed":
            require(all(cap in r[k] for k in widths) and "adaptive" not in reasons,
                    "fixed width not planned, proposed and verified")
    else:
        require(r["first_verify_rows"] is None, "plain has verifier evidence")


def check_batch(rows):
    starts = [r.get("start_offset_ms") for r in rows]
    require(all(type(t) in (int, float) and math.isfinite(t) for t in starts)
            and starts[0] == 0 and sorted(starts) == starts, "invalid lane start offsets")
    ends = [t + r["total_ms"] for t, r in zip(starts, rows)]
    require(min(ends) > starts[-1] and all(math.isclose(r["batch_ms"], max(ends), abs_tol=1e-6)
                                            for r in rows), "serialized requests or invalid batch time")


def load(folder, probe):
    manifest = read_json(folder / "manifest.json")
    require(manifest.get("process_mode") == "fresh" and is_sha(manifest.get("runner_sha256"))
            and is_sha(manifest["model_id"]), "missing fresh-process or runner evidence")
    require(not (folder / "errors.jsonl").exists(), "run contains driver errors")
    schedule = manifest["schedule"]
    phases = Counter(r["phase"] for r in schedule)
    size = len(manifest["variants"]) * len(manifest["input_sha256"])
    require(size and schedule == list(server.plan(list(manifest["variants"]), manifest["input_sha256"],
                                                   phases["measure"] // size, phases["warmup"] // size)),
            "unbalanced process schedule or misplaced warmups")
    lanes = manifest["concurrency"]
    rows = list(wave.records([folder / "trials.jsonl"]))
    cells = wave.cells(rows)
    require(set(cells) == set(manifest["input_sha256"]) and all(map(is_sha, manifest["input_sha256"].values())),
            "missing prompt digests")
    require(len(rows) == len(schedule) * lanes, "missing scheduled request")
    history = Counter()
    if any(v["env"].get("WARPGRID_MG_W8_ROUTE", "off") not in ("off", "0", "shadow")
           for v in manifest["variants"].values()):
        for event in wave.records([folder / "rounds.jsonl"]):
            if event["source"] == "history":
                history[event["run_id"], event["req"]] += 1
    for index, row in enumerate(rows):
        i = row["run_id"]
        require(wave.integer(i) and (i, row.get("lane")) == divmod(index, lanes), "unscheduled process/lane")
        require(all(row[k] == schedule[i][k] for k in ("case_id", "phase", "pair_id", "variant", "order")),
                "process order or schedule mismatch")
        checked = cells[row["case_id"]][row["variant"]][row["phase"]][row["pair_id"], row["lane"]]
        check_driver_row(checked)
        flags = manifest["variants"][row["variant"]]
        require(row["finish_reason"] in ("length", "stop", "tool_calls")
                and row["prompt_tokens"] + row["max_tokens"] <= flags["context"], "invalid stop or context")
        first_req = 1 if row["cache"] == "cold" else row["concurrency"] + 1
        require(row["req"] == first_req + row["lane"], "request sequence is not a fresh-process trial")
        if (flags["env"].get("WARPGRID_MG_W8_ROUTE", "off") not in ("off", "0", "shadow")
                and row["phase"] == "measure"):
            require(row["concurrency"] == 1 and 0 < history[i, row["req"]] <= row["steps"],
                    "requested W8 route was not exercised")
        policy = flags["env"].get("WARPGRID_MG_SPEC_POLICY")
        require(policy in {"plain": (None,), "fixed": ("fixed",), "elastic": ("elastic",),
                           "adaptive": ("both", "draft_only", "vcap_only")}.get(row["policy"], ()),
                "unverified or conflicting configured policy")
        require(flags["assistant"] is None if row["policy"] == "plain" else is_sha(flags["assistant"]),
                "missing or unexpected assistant fingerprint")
        require(row["flags"] == dict(flags, id_probe=probe) and row["max_tokens"] == manifest["tokens"] and
                all(row[k] == manifest[k] for k in ("cache", "model_id", "concurrency", "quant_format")),
                "sample disagrees with run manifest")
        require(row["temperature"] == flags["temperature"] == 0 and row["policy"] != "unverified",
                "need verified greedy samples")
        require(all((row[k] is not None) == probe for k in IDS) and is_sha(row["content_sha256"]),
                "wrong source for ID evidence or missing response hash")
        require(row["visible"] is True and row["ok"] and
                (row["cache"] == "cold" or
                 (row["warm_parity"] is True and wave.valid_warm_hit(row, flags["env"], flags["chunk"]))),
                "failed, invisible, or invalid warm request")
    for start in range(0, len(rows), lanes):
        check_batch(rows[start:start+lanes])
    return manifest, cells


def check_link(link, normal, probe):
    require(re.fullmatch("[0-9a-f]{40,64}", link["revision"]) and link["common_build"].strip() and
            is_sha(link["source_sha256"]) and is_sha(link["objects_sha256"]) and
            link["probe_define"] == "WARPGRID_MG_SERVER_PARITY", "incomplete shared build attestation")
    require(normal["binary"] != probe["binary"] and all(
        is_sha(row["binary"]) and link[k] == row["binary"] for row, k in
        ((normal, "normal_sha256"), (probe, "probe_sha256"))), "unlinked normal or probe binary")
    require(dict(normal, binary=probe["binary"]) == probe, "probe runtime flags differ")


def stable(cell, fields):
    """One deterministic signature per lane, including all recorded warmups."""
    signatures = {}
    for bucket in (cell["measure"], cell["warmup"]):
        for (_, lane), row in bucket.items():
            sig = tuple(row.get(k) for k in fields)
            require(sig == signatures.setdefault(lane, sig), "unstable request or output within a lane")
    return signatures


def lane_p95(left, right, concurrency):
    """Use only paired normal measurements for this case and HTTP lane."""
    # wave.cells requires a complete set of unique lanes in every batch.
    # wave.compare checks identical (pair_id, lane) keys on both sides.
    result = []
    for lane in range(concurrency):
        keys = [key for key in left if key[1] == lane]
        stats = dict(lane=lane, process_pairs=len(keys), baseline_ms=None,
                     candidate_ms=None, change_pct=None, gate=None)
        if len(keys) >= 30:
            old, new = (wave.percentile([rows[k]["ttft_ms"] for k in keys], .95)
                        for rows in (left, right))
            stats.update(baseline_ms=old, candidate_ms=new, change_pct=100 * (new / old - 1),
                         gate=new <= 1.05 * old)
        result.append(stats)
    return result


def compare_case(normal, probe, baseline, flags, allow_width_change, draws, seed):
    summary = {name: wave.summarize(c) for name, c in normal.items()}
    ids = {name: wave.summarize(c) for name, c in probe.items()}
    errors = {}
    for name in normal:
        fields = (*wave.CONFIG[1:], "temperature", "seed", *RESULT)
        reasons = []
        try:
            if stable(normal[name], fields) != stable(probe[name], fields):
                reasons.append("normal_probe_signature_mismatch")
            stable(probe[name], IDS)
            stable(normal[name], ("flags",))
            stable(probe[name], ("flags",))
        except ValueError:
            reasons.append("unstable_request_or_output")
        errors[name] = reasons
    comparisons = {}
    for name in normal:
        if name == baseline:
            continue
        a, b = normal[baseline], normal[name]
        raw = wave.compare(a, b, summary[baseline], summary[name], allow_width_change, draws, seed)
        proof = wave.compare(probe[baseline], probe[name], ids[baseline], ids[name], allow_width_change, draws, seed)
        reasons = errors[baseline] + errors[name]
        reasons.extend("normal_" + x for x in raw["reasons"] if x != "missing_id_hashes")
        reasons.extend("probe_" + x for x in proof["reasons"])
        require(raw["id_parity"] is None, "timing requests unexpectedly carry IDs")
        if proof["id_parity"] is not True:
            reasons.append("probe_id_parity_unconfirmed")
        controls = ["context", "chunk", "reasoning_effort", "host_os"]
        if summary[baseline]["policy"] != "plain" and summary[name]["policy"] != "plain":
            controls.append("assistant")
        if any(flags[baseline][k] != flags[name][k] for k in controls):
            reasons.append("different_execution_controls")
        result = dict(normal_id_parity=None, normal_missing=raw["missing"], probe_id_parity=proof["id_parity"],
                      probe_mismatches=proof["mismatches"], normal_mismatches=raw["mismatches"],
                      probe_pairs=proof["pairs"], timing_process_pairs=raw["pairs"], requests=raw["requests"],
                      baseline_first_pairs=raw["baseline_first_pairs"], candidate_first_pairs=raw["candidate_first_pairs"],
                      reasons=sorted(set(reasons)), decode_gain_pct=None, bootstrap95_pct=None,
                      p95_ttft_change_pct=None, p95_gate=None, decode_gate=None, passes_case_gate=False)
        concurrency = summary[baseline]["concurrency"]
        if concurrency > 1:
            result.update(lane_p95=None, lane_p95_gate=None)
        comparisons[name] = result
        if reasons:
            continue
        left, right = wave.batches(a["measure"]), wave.batches(b["measure"])
        if any(not r["decode_tps"] for group in (a, b) for r in group["measure"].values()):
            result["reasons"].append("missing_decode_rate")
            continue
        gains = [median(100 * (y["decode_tps"] / x["decode_tps"] - 1)
                        for x, y in zip(left[i], right[i])) for i in sorted(left)]
        interval = wave.bootstrap(gains, draws, seed)
        gain = median(gains)
        result.update(decode_gain_pct=gain, bootstrap95_pct=interval)
        first, second = raw["baseline_first_pairs"], raw["candidate_first_pairs"]
        if first + second != len(gains) or abs(first - second) > 1:
            result["reasons"].append("unbalanced_order")
        if min(summary[k]["warmup_requests"] // summary[k]["concurrency"] for k in (baseline, name)) < 2:
            result["reasons"].append("fewer_than_two_warmups")
        if len(gains) < 10:
            result["reasons"].append("fewer_than_ten_process_pairs")
        else:
            result["decode_gate"] = gain >= 3 and interval[0] > 0
        if summary[baseline]["p95_ready"] and summary[name]["p95_ready"]:
            old, new = (summary[k]["p95_ttft_ms"] for k in (baseline, name))
            result.update(p95_ttft_change_pct=100 * (new / old - 1), p95_gate=new <= 1.05 * old)
        else:
            result["reasons"].append("fewer_than_thirty_ttft_observations")
        if concurrency > 1:
            lanes = lane_p95(a["measure"], b["measure"], concurrency)
            result["lane_p95"] = lanes
            if any(r["gate"] is None for r in lanes):
                result["reasons"].append("fewer_than_thirty_ttft_pairs_per_lane")
            else:
                result["lane_p95_gate"] = all(r["gate"] for r in lanes)
        result["passes_case_gate"] = bool(not result["reasons"] and result["decode_gate"]
                                          and result["p95_gate"] and (concurrency == 1 or result["lane_p95_gate"]))
    return dict(normal=summary, probe=ids, comparisons=comparisons)


def analyze(normal, probe, attest, baseline, allow_width_change=False, draws=10000, seed=17):
    require(wave.integer(draws, 1), "invalid bootstrap count")
    nm, nc = load(normal, False)
    pm, pc = load(probe, True)
    require(all(nm[k] == pm[k] for k in CONTROLS), "different prompts, model, cache, runner or concurrency")
    names = nm["variants"]
    require(attest["schema"] == "mg-wave17-links-v1" and set(names) == set(pm["variants"]) and
            set(names) <= set(attest["variants"]) and baseline in names and len(names) > 1, "missing variant")
    require({v["binary"] for v in names.values()}.isdisjoint(v["binary"] for v in pm["variants"].values()),
            "a binary cannot serve both roles")
    for name in names:
        check_link(attest["variants"][name], names[name], pm["variants"][name])
    cases = {wave.case_tag(key): compare_case(nc[key], pc[key], baseline, names, allow_width_change, draws, seed)
             for key in nc}
    return dict(baseline=baseline, allow_width_change=allow_width_change, draws=draws, seed=seed,
                normal_ids_observed=False, evidence="separate_probe", cases=cases)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--link", action="append", default=[], metavar="NAME=BUILD_DIR")
    parser.add_argument("--attest-build", help="declare same source, compiler flags and linked Metal objects")
    parser.add_argument("--baseline")
    parser.add_argument("--allow-width-change", action="store_true")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--require-gates", action="store_true", help="exit 1 if any case gate is false")
    for key in ("normal", "probe", "links", "out"):
        parser.add_argument("--" + key, type=Path, required=key == "out")
    args = parser.parse_args(argv)
    try:
        if args.link:
            require(not any((args.normal, args.probe, args.links, args.baseline, args.require_gates)), "do not mix link and analysis modes")
            result = links(args.link, args.attest_build)
        else:
            require(all((args.normal, args.probe, args.links, args.baseline)), "missing comparison input")
            result = analyze(args.normal, args.probe, read_json(args.links), args.baseline,
                             args.allow_width_change, args.draws, args.seed)
            result["links_sha256"] = sha(args.links)
        with args.out.open("x") as out:
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=out)
        if args.require_gates:
            return int(any(not entry["passes_case_gate"] for case in result["cases"].values()
                           for entry in case["comparisons"].values()))
        return 0
    except (AttributeError, KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
