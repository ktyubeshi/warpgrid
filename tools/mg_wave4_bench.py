#!/usr/bin/env python3
"""Paired A/B benchmark driver for WarpGrid Muse-Glimmer Wave 4 (§7.1)."""

from __future__ import annotations

import argparse
import json
import os
import random
import socket
import statistics
import subprocess
import sys
from typing import Dict, List, Optional, Tuple


def check_gpu_exclusive(port: int = 18080) -> None:
    res = subprocess.run(["pgrep", "-fl", "warpgrid"], capture_output=True, text=True)
    lines = [ln for ln in res.stdout.splitlines() if ln.strip() and "mg_wave4_bench" not in ln and "grep" not in ln]
    if lines:
        raise RuntimeError(f"GPU not exclusive; running warpgrid processes:\n" + "\n".join(lines))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.2)
        if s.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} is already in use")


def run_single(
    binary: str,
    case: dict,
    variant: str,
    pair_id: int,
    warmup: int,
    jsonl_path: str,
    extra_env: Dict[str, str],
) -> Tuple[dict, Optional[dict]]:
    env = os.environ.copy()
    env.pop("WARPGRID_MG_TRACE_DISPATCH", None)
    for k, v in case.get("env", {}).items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)
    for k, v in extra_env.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)

    cmd = [binary]
    cmd.extend(case["args"])
    draft_k = case.get("draft_k", 7)
    if "--draft-k" not in cmd and draft_k is not None:
        cmd.extend(["--draft-k", str(draft_k)])
    cmd.extend([
        "--bench",
        "--bench-tokens", str(case.get("bench_tokens", 256)),
        "--bench-warmup", str(warmup),
        "--bench-repeats", "1",
        "--bench-pair-id", str(pair_id),
        "--bench-case-id", case["case_id"],
        "--bench-variant", variant,
        "--bench-jsonl", jsonl_path,
    ])
    if "prompt_file" in case:
        with open(case["prompt_file"], "r", encoding="utf-8") as pf:
            cmd.extend(["--prompt", pf.read()])
    elif "prompt" in case:
        cmd.extend(["--prompt", case["prompt"]])

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )
    # Read last matching trial + startup for this variant/pair_id
    trial = None
    startup = None
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("type") == "startup" and obj.get("variant") == variant:
                startup = obj
            elif (
                obj.get("type") == "trial"
                and obj.get("variant") == variant
                and obj.get("case_id") == case["case_id"]
                and obj.get("pair_id") == pair_id
            ):
                trial = obj
    if trial is None:
        raise RuntimeError(f"Missing trial JSONL row for {variant} {case['case_id']} pair={pair_id}")
    return trial, startup


def stratified_bootstrap_ratio_ci(
    pairs_by_case: Dict[str, List[Tuple[float, float]]],
    iters: int = 10000,
    seed: int = 422,
) -> Dict[str, float]:
    """Compute speedup = sum(T_base) / sum(T_cand) - 1 with 95% stratified paired bootstrap CI."""
    rng = random.Random(seed)
    base_sum = sum(a for ps in pairs_by_case.values() for a, _ in ps)
    cand_sum = sum(b for ps in pairs_by_case.values() for _, b in ps)
    point = (base_sum / cand_sum - 1.0) if cand_sum > 0 else 0.0
    if not pairs_by_case:
        return {"point": point, "ci95_low": point, "ci95_high": point}
    samples: List[float] = []
    case_lists = list(pairs_by_case.values())
    for _ in range(iters):
        sa = 0.0
        sb = 0.0
        for ps in case_lists:
            n = len(ps)
            for _j in range(n):
                a, b = ps[rng.randrange(n)]
                sa += a
                sb += b
        samples.append((sa / sb - 1.0) if sb > 0 else 0.0)
    samples.sort()
    lo = samples[int(0.025 * len(samples))]
    hi = samples[min(len(samples) - 1, int(0.975 * len(samples)))]
    return {"point": point, "ci95_low": lo, "ci95_high": hi}


def mode_env(mode: str, trace_dir: Optional[str]) -> Dict[str, str]:
    if mode == "off":
        return {"WARPGRID_MG_LOOKUP": "off", "WARPGRID_MG_LOOKUP_TRACE": "off", "WARPGRID_MG_LOOKUP_TRACE_DIR": ""}
    if mode == "shadow":
        env = {"WARPGRID_MG_LOOKUP": "shadow", "WARPGRID_MG_LOOKUP_TRACE": "summary"}
        if trace_dir:
            env["WARPGRID_MG_LOOKUP_TRACE_DIR"] = trace_dir
        return env
    if mode in ("prompt", "dynamic", "hybrid"):
        env = {"WARPGRID_MG_LOOKUP": mode, "WARPGRID_MG_LOOKUP_TRACE": "summary"}
        if trace_dir:
            env["WARPGRID_MG_LOOKUP_TRACE_DIR"] = trace_dir
        return env
    raise ValueError(f"Unknown mode: {mode}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Paired A/B benchmark driver for WarpGrid Wave 4")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--modes", default="off,shadow")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--pairs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=422)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-gpu-check", action="store_true")
    args = ap.parse_args()

    if not args.skip_gpu_check:
        check_gpu_exclusive(18080)

    os.makedirs(args.out, exist_ok=True)
    with open(args.cases, "r", encoding="utf-8") as f:
        cases = json.load(f)
    if isinstance(cases, dict):
        cases = cases["cases"]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    rng = random.Random(args.seed)

    results_by_mode: Dict[str, dict] = {}
    for mode in modes:
        jsonl_path = os.path.join(args.out, f"ab_{mode}.jsonl")
        if os.path.exists(jsonl_path):
            os.remove(jsonl_path)
        trace_dir = os.path.join(args.out, f"trace_{mode}") if mode != "off" else None
        pairs_by_case: Dict[str, List[Tuple[float, float]]] = {}
        case_summaries: Dict[str, dict] = {}

        for case in cases:
            cid = case["case_id"]
            c_pairs: List[Tuple[float, float]] = []
            sha_ok = 0
            a_toks, b_toks, a_ms, b_ms = [], [], [], []
            a_rnds, b_rnds = [], []
            for pid in range(args.pairs):
                # Balanced AB / BA interleaving
                order = [("A", args.baseline, {}), ("B", args.candidate, mode_env(mode, trace_dir))]
                if (pid % 2 == 1) ^ bool(rng.getrandbits(1)):
                    order.reverse()
                rows: Dict[str, dict] = {}
                for tag, bin_p, env_p in order:
                    tr, _ = run_single(bin_p, case, f"{tag}_{mode}", pid, args.warmup, jsonl_path, env_p)
                    rows[tag] = tr
                ta = float(rows["A"]["decode_ms"])
                tb = float(rows["B"]["decode_ms"])
                c_pairs.append((ta, tb))
                a_ms.append(ta)
                b_ms.append(tb)
                a_toks.append(int(rows["A"]["emitted"]))
                b_toks.append(int(rows["B"]["emitted"]))
                a_rnds.append(int(rows["A"].get("spec_rounds", 0)))
                b_rnds.append(int(rows["B"].get("spec_rounds", 0)))
                if rows["A"]["output_sha256"] == rows["B"]["output_sha256"]:
                    sha_ok += 1
            pairs_by_case[cid] = c_pairs
            ci = stratified_bootstrap_ratio_ci({cid: c_pairs}, iters=10000, seed=args.seed)
            case_summaries[cid] = {
                "pairs": args.pairs,
                "sha_match": f"{sha_ok}/{args.pairs}",
                "base_median_decode_ms": statistics.median(a_ms),
                "cand_median_decode_ms": statistics.median(b_ms),
                "base_tok_s": sum(a_toks) / (sum(a_ms) / 1000.0),
                "cand_tok_s": sum(b_toks) / (sum(b_ms) / 1000.0),
                "base_ms_per_rnd": (sum(a_ms) / sum(a_rnds)) if sum(a_rnds) else None,
                "cand_ms_per_rnd": (sum(b_ms) / sum(b_rnds)) if sum(b_rnds) else None,
                "speedup": ci["point"],
                "ci95_low": ci["ci95_low"],
                "ci95_high": ci["ci95_high"],
            }
        pooled = stratified_bootstrap_ratio_ci(pairs_by_case, iters=10000, seed=args.seed)
        results_by_mode[mode] = {"pooled": pooled, "by_case": case_summaries}

    out_json = os.path.join(args.out, "summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"modes": results_by_mode, "seed": args.seed, "pairs": args.pairs, "warmup": args.warmup}, f, indent=2)
    print(f"Wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
