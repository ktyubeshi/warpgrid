"""Serial, deterministic Wave 9 and 10 screens. Use a fresh output directory for each run."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import subprocess
if __package__:
    from .mg_w8_layout import check_gpu_exclusive, copy_prompt
else:
    from mg_w8_layout import check_gpu_exclusive, copy_prompt


TILES = ("group", "small", "wide")
PREFILL = ("direct", "sg4", "flat", *TILES)


def check_tile(variant, flags, diag):
    expected = variant if variant in TILES else "off"
    calls = diag.get("w10_calls", 0)
    if (flags.get("w10_tile", "off") != expected or type(calls) is not int
            or calls < 0 or (calls > 0) != (expected != "off")):
        raise ValueError(f"{variant} unexpected Wave 10 tile or dispatch count {calls}")
    return calls


def check_rounds(rounds, diag):
    widths = collections.Counter()
    chained = 0
    for row in rounds:
        if row["source"] == "w8_suffix":
            if row["verify_m"] not in (4, 8, 16, 32, 64):
                raise ValueError("invalid suffix width")
            widths[row["verify_m"]] += 1
        elif row["source"] == "df2_chained":
            chained += 1
        else:
            raise ValueError(f"unexpected source: {row['source']}")
    suffix = sum(widths.values())
    for name, expected in (("w8_suffix_rounds", suffix), ("light_target_verify_calls", suffix),
                           ("w8_df2_rounds", chained), ("light_df2_chained_calls", chained)):
        if type(diag.get(name)) is not int or diag[name] != expected:
            raise ValueError(f"{name} disagrees with observed rounds")
    return widths


def prompt(case):
    if case == "json":
        return copy_prompt()
    if case == "story":
        return "Write an original English story about a violin maker investigating a radio signal."
    if case == "ja":
        return "Rustの所有権と借用を、初心者向けに具体的なコード例を交えて説明してください。"
    if case == "edit":
        return ("Reproduce the entire Python source verbatim except rename sensor_009 to main_sensor. "
                "Return only the source.\n\n" + "".join(
                    f"sensor_{i:03d} = read_value({i}, retry=3)\n" for i in range(48)) + "\nOutput:\n")
    count = {"copy": 0, "2k": 140, "8k": 610, "32k": 2400}[case]
    return ("".join(f"static const int item_{i:04d} = {i*17};\n" for i in range(count))
            + "\nCopy only the source between BEGIN and END verbatim. No Markdown.\nBEGIN\n"
            + "".join(f"const int sensor_{i:03d} = {i*31+7};\n" for i in range(48))
            + "END\nExact copy:\n")


def run(args, case, variant, pair):
    name = f"{case}_{variant}_{pair}"
    path = args.out / (name + ".jsonl")
    env = {k: v for k, v in os.environ.items() if not k.startswith("WARPGRID_")}
    env.update(WARPGRID_MG_OPT_PROFILE="m3_ultra", WARPGRID_MG_W8_MAX_W="64")
    cmd = [str(args.binary.resolve()), "--model", str(args.model), "--bench",
           "--max-chunk", str(args.chunk), "--max-slots", "1", "--max-seq-len", "65536",
           "--bench-run-id", name, "--bench-case-id", case, "--bench-variant", variant,
           "--bench-pair-id", str(pair), "--bench-jsonl", str(path), "--bench-repeats",
           str(args.repeat), "--bench-warmup", str(args.warmup)]
    if variant in TILES:
        env["WARPGRID_MG_W10_TILE"] = variant
    elif variant in PREFILL:
        env["WARPGRID_MG_W9_PREFILL"] = variant
    elif variant != "plain":
        env["WARPGRID_MG_W8_ROUTE"] = variant
    if case.isdigit():
        cmd += ["--bench-prefill", case]
    else:
        source = args.out / (case + ".txt")
        source.write_text(prompt(case))
        cmd += ["--prompt-file", str(source), "--bench-tokens", str(args.tokens)]
        if variant != "plain":
            cmd += ["--dflash2", str(args.assistant), "--draft-k", "7"]
    with (args.out / (name + ".log")).open("x") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=log, check=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    startup, = [r for r in rows if r["type"] == "startup"]
    flags = startup["flags"]
    trials = [r for r in rows if r["type"] == "trial"]
    if len(trials) != args.repeat:
        raise ValueError("incomplete trials")
    if variant in PREFILL and variant not in TILES and flags.get("w9_prefill") != variant:
        raise ValueError(f"{variant} prefill unavailable")
    if not case.isdigit() and variant not in (*PREFILL, "plain") and flags.get("w8_route_eff") != variant:
        raise ValueError("route unavailable")
    for t in trials:
        diag, = [r for r in rows if r["type"] == "diag" and r["trial_idx"] == t["trial_idx"]]
        tile_calls = check_tile(variant, flags, diag)
        direct = diag.get("w9_direct_calls", 0)
        if (variant == "direct") != (direct > 0):
            raise ValueError(f"{name} unexpected direct dispatch count {direct}")
        sg4 = diag.get("w9_sg4_calls", 0)
        if (variant == "sg4") != (sg4 > 0):
            raise ValueError(f"{name} unexpected SG4 dispatch count {sg4}")
        flat = diag.get("w9_flat_calls", 0)
        if (variant == "flat") != (flat > 0):
            raise ValueError(f"{name} unexpected flat dispatch count {flat}")
        rounds = [r for r in rows if r["type"] == "spec_round" and r["trial_idx"] == t["trial_idx"]]
        hist = {}
        if variant in ("adaptive", "cost", "suffix") and not case.isdigit():
            hist = check_rounds(rounds, diag)
            if len(rounds) != t["spec_rounds"] or (t["emitted"] and not rounds):
                raise ValueError("missing speculative rounds")
        yield dict(tile_calls=tile_calls, flat=flat, sg4=sg4, direct=direct, case=case, variant=variant, pair=pair, trial=t["trial_idx"], sha=t["output_sha256"],
                   prompt=t["prompt_sha256"], length=t["prompt_tokens"], emitted=t.get("emitted"),
                   stop=t.get("stop_reason"), ms=t.get("request_total_ms", t["wall_ms"]),
                   ttft=t.get("ttft_ms"), decode=t.get("decode_ms"), widths=hist, rounds=len(rounds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "model", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--assistant", type=Path)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--variants", nargs="+", required=True, choices=("plain", "off", "cost", "suffix", "adaptive", *PREFILL))
    for key, default in (("chunk", 2048), ("tokens", 256), ("repeat", 1), ("pairs", 1), ("warmup", 0)):
        parser.add_argument("--" + key, type=int, default=default)
    args = parser.parse_args()
    if min(args.pairs, args.repeat, args.tokens, args.chunk) < 1 or args.warmup < 0:
        parser.error("invalid run count, chunk or token limit")
    if any(not c.isdigit() for c in args.cases) and set(args.variants) != {"plain"} and not args.assistant:
        parser.error("generation with DF2 requires --assistant")
    if any(not c.isdigit() and c not in {"copy", "edit", "json", "story", "ja", "2k", "8k", "32k"}
           for c in args.cases):
        parser.error("unknown input case")
    if any(c.isdigit() for c in args.cases) and set(args.variants) - {"off", *PREFILL}:
        parser.error("synthetic prefill requires off or a prefill variant")
    if len(set(args.cases)) != len(args.cases) or len(set(args.variants)) != len(args.variants):
        parser.error("duplicate case or variant")
    check_gpu_exclusive()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "manifest.json").write_text(json.dumps(dict(vars(args),
        sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest()), default=str, indent=2))
    with (args.out / "summary.jsonl").open("x") as f:
        for case in args.cases:
            ref = None
            for pair in range(args.pairs):
                for variant in args.variants[::1 if pair % 2 == 0 else -1]:
                    for row in run(args, case, variant, pair):
                        sig = tuple(row[k] for k in ("prompt", "sha", "emitted", "stop"))
                        if ref is None:
                            ref = sig
                        row["matches"] = sig == ref
                        print(json.dumps(row), file=f, flush=True)
                        print(case, variant, row["length"], row["matches"], row["ms"], dict(row["widths"]), flush=True)
                        if not row["matches"]:
                            raise ValueError("output mismatch, inspect saved trials")


if __name__ == "__main__":
    main()
