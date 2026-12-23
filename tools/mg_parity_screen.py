"""Serial, single-slot Muse Glimmer INT4 or NVFP4 greedy parity and timing screen on Metal."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess

if __package__:
    from .mg_wave17 import bootstrap
    from .mg_wave17_server import thermal
    from .mg_wave9 import check_gpu_exclusive, prompt
    from .mg_wave14 import audit, count, read, require
    from .mg_wave15_input import digest
else:
    from mg_wave17 import bootstrap
    from mg_wave17_server import thermal
    from mg_wave9 import check_gpu_exclusive, prompt
    from mg_wave14 import audit, count, read, require
    from mg_wave15_input import digest


SCREEN = ("copy", "edit", "json", "ja", "story")
VALIDATION = {
    "edit_cpp": ("Rewrite this C++ file, changing only the type of the return values from "
                 "int to long. Return only the entire revised source.\n\n" +
                 "".join(f"int offset_{i:02d}(int x) {{ return x * {i+1} - {i*3}; }}\n"
                         for i in range(32))),
    "edit_js": ("Change only the /api/v1/ prefix to /api/v2/ in these routes. "
                "Return the complete updated JavaScript.\n\n" +
                "".join(f"router.get('/api/v1/report/{i}', handlers.load{i});\n"
                        for i in range(46))),
    "ja_sql": "SQLの内部結合と左外部結合の違いを、書店の小さなデータベースを例に、表とクエリで説明してください。",
    "ja_ferry": "霧の朝、最終便の連絡船で古い鍵を拾った郵便配達員の短編小説を日本語で書いてください。",
    "story_clock": "Write a dialogue between a town clock and a crow about the missing hour of spring.",
    "story_cave": "Write a cave explorer's field journal. Start on day four, when the echoes start lying.",
}
NARROW_PRESETS = {"k2_narrow": "narrow", "k2_edit": "edit"}
PRESETS = {"k2": 2, "k7": 7, "k2_decode": 2, "k7_decode": 7, **dict.fromkeys(NARROW_PRESETS, 2)}
PREFIX = "WARPGRID_MG_"
TIMES = ("request_total_ms", "decode_ms", "ttft_ms")
BAD_DATA = (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError, OSError)


@dataclass
class Variant:
    k: int
    binary: Path
    env: dict = field(default_factory=dict)
    flags: dict = field(default_factory=dict)
    counters: dict = field(default_factory=dict)
    sha256: str = ""


def variants(args):
    result = {"plain": Variant(0, args.binary)}
    for spec in args.variants:
        name, _, k = spec.partition(":")
        require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,47}", name)
                and name not in result, f"invalid or duplicate variant {name}")
        if spec in PRESETS:
            result[name] = Variant(PRESETS[spec], args.binary)
            if spec.endswith("_decode") or spec in NARROW_PRESETS:
                result[name].env[PREFIX + "ATTN_SPLIT_KV"] = "decode"
            if spec in NARROW_PRESETS:
                result[name].env[PREFIX + "W8_ROUTE"] = NARROW_PRESETS[spec]
        else:
            require(name not in PRESETS and re.fullmatch("[0-9]|1[0-5]", k), f"expected NAME:K for {spec}")
            result[name] = Variant(int(k), args.binary)

    def candidate(name):
        require(name in result and name != "plain", f"unknown candidate {name}")
        return result[name]

    binaries = set()
    for spec in args.binary_for:
        name, _, path = spec.partition("=")
        require(path and name not in binaries, f"expected unique NAME=PATH for {spec}")
        candidate(name).binary = Path(path)
        binaries.add(name)
    for option in ("env", "expect", "require", "forbid"):
        for spec in getattr(args, option):
            name, _, tail = spec.partition(":")
            key, sep, value = tail.partition("=")
            v = candidate(name)
            if option == "env":
                if key.startswith(PREFIX):
                    key = key[len(PREFIX):]
                require(re.fullmatch("[A-Z][A-Z0-9_]*", key) and not key.startswith("WARPGRID_")
                        and value and PREFIX + key not in v.env, f"bad or duplicate override {spec}")
                v.env[PREFIX + key] = value
            elif option == "expect":
                require(key and value and key not in v.flags, f"bad or duplicate expectation {spec}")
                v.flags[key] = value
            else:
                require(key and not sep and key not in v.counters, f"bad or duplicate counter {spec}")
                v.counters[key] = option == "require"
    for v in result.values():
        v.env.setdefault(PREFIX + "OPT_PROFILE", "m3_ultra")
        v.env.setdefault(PREFIX + "W8_ROUTE", "off")
        route = v.env[PREFIX + "W8_ROUTE"]
        if route in NARROW_PRESETS.values():
            require(v.k == 2 and v.env.get(PREFIX + "W8_MAX_W", "8") in ("8", "16", "32", "64")
                    and v.env.get(PREFIX + "ATTN_SPLIT_KV") == "decode",
                    f"{route} requires k=2, a valid W8 cap and ATTN_SPLIT_KV=decode")
            require(v.flags.setdefault("w8_max_w", "3") == "3", f"{route} always verifies three rows")
        v.binary = v.binary.resolve()
        require(v.binary.is_file() and os.access(v.binary, os.X_OK), f"not executable: {v.binary}")
        v.sha256 = hashlib.sha256(v.binary.read_bytes()).hexdigest()
    return result


def schedule(cases, names, pairs):
    """Williams order. Even designs visit reverse orders on consecutive pairs."""
    n = len(names)
    base = [((i + 1) // 2 if i % 2 else -i // 2) for i in range(n)]
    serial = 0
    for pair in range(pairs):
        for offset, case in enumerate(cases):
            step = pair if n % 2 else pair // 2
            reverse = (pair // n if n % 2 else pair) % 2
            for i in base[::-1 if reverse else 1]:
                name = names[(i + offset + step) % n]
                yield dict(run_id=f"r{serial:05d}", case=case, variant=name, pair=pair)
                serial += 1


def check_startup(st, v, run, args, fingerprints):
    f = st["flags"]
    require(st["run_id"] == run["run_id"] and st["variant"] == run["variant"], "wrong startup")
    require(st["binary_sha256"] == v.sha256, "binary changed")
    require(st["fallback_reason"] == "none" and f["trace_diag"] is False, "fallback or trace")
    require(f["env"] == v.env and f["quant_format"] == args.quant_format, "wrong environment or format")
    require(count(f, "max_slots") == 1 and count(f, "max_chunk") == args.chunk
            and count(f, "max_seq_len") == 65536, "wrong geometry")
    require(count(f, "draft_k") == v.k and f["dflash2_loaded"] is bool(v.k), "wrong DF2 mode")
    require(f["lookup_req"] == f["lookup_eff"] == "off", "unexpected lookup")
    require(f["w8_route_req"] == f["w8_route_eff"] == v.env[PREFIX + "W8_ROUTE"], "wrong W8 route")
    require(f["opt_profile_req"] == f["opt_profile"] == v.env[PREFIX + "OPT_PROFILE"], "wrong profile")
    for key in ("attn_split_kv", "linear_multi_m_max", "sg8_verify", "w8_max_w"):
        if key == "w8_max_w" and f["w8_route_eff"] in NARROW_PRESETS.values():
            continue
        expected = v.env.get(PREFIX + key.upper())
        if expected is not None:
            require(str(f[key]) == expected, f"ineffective {key}")
    for key, expected in v.flags.items():
        require(str(f[key]) == expected, f"expected {key}={expected}, got {f[key]}")
    for key in ("model_fingerprint", "tokenizer_revision", "assistant_fingerprint"):
        if key == "assistant_fingerprint" and not v.k:
            require(st[key] is None, "unexpected assistant")
        else:
            require(st[key] and fingerprints.setdefault(key, st[key]) == st[key], f"different {key}")


def audit_budget(rounds, trial, k, tokens):
    """Check fixed K at each input position, including the last scalar token."""
    bounded = "scalar_fallbacks" in trial
    scalar = count(trial, "scalar_fallbacks") if bounded else 0
    remaining = tokens - 1  # prefill returns the first token
    for row in rounds:
        require(("planned_k" in row) == bounded, "incomplete width evidence")
        if bounded:
            require(count(row, "planned_k") == k, "wrong planned K")
        expected = min(k, remaining - 1) if bounded else k
        require(count(row, "draft_k") == expected > 0, "wrong DF2 width")
        if row["source"] == "df2_chained":
            require(count(row, "verify_k") == expected, "wrong verify width")
        if bounded:
            require(count(row, "verify_m") <= remaining, "verify exceeds output budget")
        remaining -= count(row, "emitted")
    require(scalar == 0 or (scalar == 1 and remaining == 1), "unexpected scalar fallback")
    require(tokens - 1 - remaining + scalar == count(trial, "emitted"), "incomplete speculative output")
    return scalar


def audit_narrow(rounds, diag, trial, route="narrow", *, tokens=None):
    """Wave 14's suffix validator deliberately accepts only widths 4 through 64."""
    require(len(rounds) == count(trial, "spec_rounds") > 0, f"missing {route} rounds")
    total = audit_budget(rounds, trial, 2, tokens) if tokens is not None else 0
    suffix = accepted = 0
    for i, r in enumerate(rounds):
        require(count(r, "round_idx") == i and r["source"] in ("df2_chained", "w8_suffix"),
                f"unexpected {route} round")
        k = count(r, "draft_k")
        require((k == 2 or (k == 1 and tokens is not None and r["source"] == "df2_chained"))
                and count(r, "verify_k") == k and count(r, "verify_m") == k + 1,
                f"wrong {route} width")
        emitted = count(r, "emitted")
        require(0 < emitted <= count(r, "accepted") + 1 <= k + 1 and emitted == count(r, "committed_inputs"),
                f"{route} commit")
        total += emitted
        if r["source"] == "w8_suffix":
            suffix += 1
            accepted += r["accepted"]
    require(total == count(trial, "emitted"), f"incomplete {route} output")
    require(suffix == count(diag, "w8_suffix_rounds") == count(diag, "light_target_verify_calls")
            and accepted == count(diag, "w8_suffix_accepted")
            and len(rounds) - suffix == count(diag, "w8_df2_rounds") == count(diag, "light_df2_chained_calls"),
            f"{route} dispatch counts")


def check_trial(trial, diag, rounds, dump, v, uid, args):
    require(trial["trial_uid"] == diag["trial_uid"] == dump["trial_uid"] == uid, "wrong trial UID")
    require(trial["phase"] == "gen" and count(trial, "slots") == 1 and count(trial, "chunk") == args.chunk
            and count(trial, "cached_tokens") == 0 and trial["fallback_reason"] == "none",
            "unexpected trial settings or fallback")
    ids, gen = dump["prompt_ids"], dump["gen_ids"]
    require(isinstance(ids, list) and digest(ids) == dump["prompt_sha256"] == trial["prompt_sha256"]
            and len(ids) == count(trial, "prompt_tokens"), "invalid prompt dump")
    emitted = count(trial, "emitted")
    require(isinstance(gen, list) and digest(gen) == dump["output_sha256"] == trial["output_sha256"]
            and gen[0] == count(trial, "first_token") and len(gen) == emitted + 1, "invalid output dump")
    require(0 < emitted < args.tokens and (trial["stop_reason"] == "eos" or
            (trial["stop_reason"] == "length" and len(gen) == args.tokens)), "invalid output length/stop")
    for key in TIMES:
        ms = trial[key]
        require(type(ms) in (int, float) and math.isfinite(ms) and ms > 0, f"bad {key}")
    # JSONL emits six significant digits. Request time also includes index construction and flush.
    require(trial["request_total_ms"] * 1.00002 >= trial["ttft_ms"] + trial["decode_ms"],
            "request time cannot cover prefill and decode")
    route = v.env[PREFIX + "W8_ROUTE"]
    if route == "off":
        require(count(diag, "w8_suffix_rounds") == count(diag, "w8_df2_rounds") == 0,
                "unexpected history dispatch")
    if route in NARROW_PRESETS.values():
        audit_narrow(rounds, diag, trial, route, tokens=args.tokens)
    elif v.k:
        scalar = audit_budget(rounds, trial, v.k, args.tokens)
        audit(rounds, diag, dict(trial, emitted=emitted-scalar), route,
              "df2" if route == "off" else "either", max_chain_rows=v.k+1)
        for r in rounds:
            require(r["emitted"] <= r["accepted"] + 1, "too many emitted tokens")
    else:
        require(not rounds and count(trial, "spec_rounds") == count(diag, "light_df2_chained_calls")
                == count(diag, "light_target_verify_calls") == 0, "speculation in plain run")
    counters = {k: count(diag, k) for k in ("light_df2_chained_calls", "light_target_verify_calls",
                                           "light_qkvg_sg8_calls", "w8_suffix_rounds", "w8_df2_rounds",
                                           "w8_suffix_accepted", "w8_lookup_ns", *v.counters)}
    for key, active in v.counters.items():
        require((counters[key] > 0) == active, f"unexpected {key}={counters[key]}")
    info = {k: trial[k] for k in (*TIMES, "emitted", "stop_reason", "prompt_tokens", "prompt_sha256",
                                  "output_sha256", "spec_rounds")}
    return dict(info, counters=counters, decode_tok_s=1000 * emitted / trial["decode_ms"],
                actual_k=dict(Counter(r["verify_k"] for r in rounds)),
                verify_rows=dict(Counter(r["verify_m"] for r in rounds)),
                sources=dict(Counter(r["source"] for r in rounds)),
                verified=sum(r["verify_k"] for r in rounds), accepted=sum(r["accepted"] for r in rounds),
                scalar_fallbacks=trial.get("scalar_fallbacks", 0),
                prompt_ids=ids, gen_ids=gen)


def observe(args, run, v, fingerprints):
    name, case, pair, rid = (run[k] for k in ("variant", "case", "pair", "run_id"))
    folder = args.out / rid
    folder.mkdir()
    path = folder / "bench.jsonl"
    cmd = [v.binary, "--model", args.model, "--bench", "--max-slots", "1", "--max-seq-len", "65536",
           "--max-chunk", str(args.chunk), "--prompt-file", args.out / (case + ".txt"),
           "--bench-run-id", rid, "--bench-case-id", case, "--bench-variant", name,
           "--bench-pair-id", str(pair), "--bench-tokens", str(args.tokens),
           "--bench-warmup", str(args.warmup), "--bench-repeats", str(args.repeat),
           "--bench-jsonl", path, "--bench-dump-tokens-dir", folder / "tokens"]
    if v.k:
        cmd += ["--dflash2", args.assistant, "--draft-k", str(v.k)]
    env = {k: val for k, val in os.environ.items() if not k.startswith("WARPGRID_")}
    env.update(v.env)
    results = [dict(run, trial=i) for i in range(args.repeat)]
    try:
        with (folder / "run.log").open("x") as log:
            subprocess.run(cmd, check=True, env=env, stdout=log, stderr=log, timeout=args.timeout)
        st, trials, rows = read(path)
        check_startup(st, v, run, args, fingerprints)
        require([t["trial_idx"] for t in trials] == list(range(args.repeat)), "missing or unordered trials")
        require(all(r["type"] in ("startup", "trial", "diag", "spec_round") for r in rows),
                "unexpected trace rows")
    except BAD_DATA + (subprocess.SubprocessError,) as exc:
        return [dict(row, error=str(exc)) for row in results]
    for i, trial in enumerate(trials):
        try:
            group = [r for r in rows if r.get("trial_idx") == i]
            require(all(r["case_id"] == case and r["variant"] == name
                        and count(r, "pair_id") == pair for r in group), "wrong trial identity")
            diag, = [r for r in group if r["type"] == "diag"]
            rounds = [r for r in group if r["type"] == "spec_round"]
            uid = f"{rid}:{case}:p{pair}:{name}:t{i}"
            dump = json.loads((folder / "tokens" / (uid.replace(":", "_") + ".json")).read_text())
            results[i].update(check_trial(trial, diag, rounds, dump, v, uid, args))
        except BAD_DATA as exc:
            results[i]["error"] = str(exc)
    return results


def compare(rows, references=None):
    """Compare raw token sequences within a prompt, including the initial token."""
    controls = {(r["pair"], r["trial"]): r for r in rows if r["variant"] == "plain" and "error" not in r}
    first = next(iter(controls.values()), None)
    unstable = any(any(r[k] != first[k] for k in ("prompt_ids", "gen_ids", "stop_reason"))
                   for r in controls.values())
    for r in rows:
        ref = controls.get((r["pair"], r["trial"]))
        if "error" not in r:
            if unstable:
                r["error"] = "plain output or prompt changed across repetitions"
            elif ref is None:
                r["error"] = "missing paired plain reference"
            elif r["prompt_ids"] != ref["prompt_ids"]:
                r["error"] = "different prompt IDs"
            else:
                zipped = itertools.zip_longest(ref["gen_ids"], r["gen_ids"])
                diff = next((dict(index=i, plain=a, candidate=b)
                             for i, (a, b) in enumerate(zipped) if a != b), None)
                r["first_divergence"] = diff
                r["matches"] = diff is None and ref["stop_reason"] == r["stop_reason"]
    # The plain oracle stays authoritative. A fixed-width control separately
    # identifies a new difference even if plain and that control already differ.
    if references:
        index = {(r["variant"], r["pair"], r["trial"]): r for r in rows if "error" not in r}
        for r in rows:
            name = references.get(r["variant"])
            if not name or "error" in r:
                continue
            ref = index.get((name, r["pair"], r["trial"]))
            r["width_control"] = name
            r["matches_control"] = None
            if ref is None:
                continue
            changed = next((i for i, (a, b) in enumerate(
                itertools.zip_longest(ref["gen_ids"], r["gen_ids"]), 1) if a != b), None)
            r["first_control_difference_1based"] = changed
            r["matches_control"] = changed is None and r["stop_reason"] == ref["stop_reason"]
    for r in rows:
        r.pop("gen_ids", None)
        r.pop("prompt_ids", None)


def summarize(rows, names, pairs, baseline, references=None):
    compare(rows, references)
    by_name = {name: [r for r in rows if r["variant"] == name] for name in names}
    summary = {}
    paired = {}
    for name, trials in by_name.items():
        valid = [r for r in trials if "error" not in r]
        mismatch = [r for r in valid if not r["matches"]]
        summary[name] = dict(trials=len(trials), errors=len(trials) - len(valid),
                             matches=len(valid) - len(mismatch), mismatches=len(mismatch),
                             first_divergence=mismatch[0]["first_divergence"] if mismatch else None,
                             median={k: median(r[k] for r in valid) for k in (*TIMES, "decode_tok_s")}
                             if valid else None, speedup={}, speedup_by_pair={})
        if references and name in references:
            checked = [r for r in valid if r.get("matches_control") is not None]
            summary[name]["width_control"] = dict(
                reference=references[name], checked=len(checked),
                matches=sum(r["matches_control"] for r in checked),
                missing=len(trials)-len(checked),
                first_difference_1based=next((r["first_control_difference_1based"] for r in checked
                                              if not r["matches_control"]), None))
        if (len(valid) == len(trials) and not mismatch
                and all(r.get("matches_control", True) is True for r in valid)):
            paired[name] = {k: [median(r[k] for r in trials if r["pair"] == p)
                                for p in range(pairs)] for k in TIMES}
    for name, measurements in paired.items():
        for base in dict.fromkeys(("plain", baseline)):
            if base in paired and base != name:
                ratios = {k: [a / b for a, b in zip(paired[base][k], values)]
                          for k, values in measurements.items()}
                summary[name]["speedup_by_pair"][base] = ratios
                summary[name]["speedup"][base] = {k: median(values) for k, values in ratios.items()}
                if pairs >= 10:
                    summary[name].setdefault("speedup_ci95", {})[base] = {
                        k: bootstrap(values) for k, values in ratios.items()}
    return summary


def aggregate(prompts, names):
    result = {}
    for name in names:
        cases = [p[name] for p in prompts]
        complete = sum(c["trials"] == c["matches"] for c in cases)
        speedup = {}
        for base in cases[0]["speedup"]:
            if all(base in c["speedup"] for c in cases):
                speedup[base] = {k: math.exp(sum(math.log(c["speedup"][base][k]) for c in cases)
                                             / len(cases)) for k in TIMES}
        result[name] = dict(prompts=len(cases), complete_prompts=complete, geomean_speedup=speedup)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "model", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--assistant", type=Path, help="required for DF2 variants")
    parser.add_argument("--quant-format", choices=("int4", "nvfp4"), default="int4")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--suite", choices=("screen", "validation", "all"), default="all")
    selection.add_argument("--cases", nargs="+", choices=(*SCREEN, *VALIDATION, "2k", "8k", "32k"))
    parser.add_argument("--variants", nargs="+", default=["k2", "k7", "k2_decode"],
                        help=f"{' '.join(PRESETS)} or NAME:K (0-15). Plain is always added.")
    parser.add_argument("--baseline", help="also report speedups over this variant (default k2_decode if present)")
    parser.add_argument("--control", action="append", default=[], metavar="NAME",
                        help="also compare IDs against this variant at its configured K (once per K)")
    for flag, form in (("binary-for", "NAME=PATH"), ("env", "NAME:KEY=VALUE"),
                       ("expect", "NAME:FLAG=VALUE"), ("require", "NAME:POSITIVE_COUNTER"),
                       ("forbid", "NAME:ZERO_COUNTER")):
        parser.add_argument("--" + flag, action="append", default=[], metavar=form)
    for key, default in (("chunk", 2048), ("tokens", 128), ("pairs", 3), ("repeat", 1), ("warmup", 1)):
        parser.add_argument("--" + key, type=int, default=default, help=f"default {default}")
    parser.add_argument("--timeout", type=int, help="seconds per process")
    args = parser.parse_args(argv)
    if (min(args.chunk, args.pairs, args.repeat, args.tokens - 1) < 1 or args.warmup < 0
            or (args.timeout is not None and args.timeout < 1)):
        parser.error("invalid counts, token limit or timeout")
    args.cases = args.cases or {"all": [*SCREEN, *VALIDATION], "screen": SCREEN,
                               "validation": list(VALIDATION)}[args.suite]
    if len(args.cases) != len(set(args.cases)):
        parser.error("duplicate case")
    try:
        configs = variants(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if not args.model.is_dir() or (any(v.k for v in configs.values()) and
                                   not (args.assistant and args.assistant.is_dir())):
        parser.error("supply a model directory and, for DF2, an assistant directory")
    if args.baseline and args.baseline not in configs:
        parser.error("baseline must be a scheduled variant")
    by_k = {}
    for name in args.control:
        if name not in configs or configs[name].k in by_k:
            parser.error("controls must be scheduled and unique by configured K")
        by_k[configs[name].k] = name
    references = {name: by_k[v.k] for name, v in configs.items()
                  if v.k in by_k and by_k[v.k] != name and name != "plain"}
    if not args.baseline and "k2_decode" in configs:
        args.baseline = "k2_decode"
    try:
        check_gpu_exclusive()
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    except (RuntimeError, OSError) as exc:
        parser.error(str(exc))
    groups = {}
    for case in args.cases:
        source = VALIDATION[case] if case in VALIDATION else prompt(case)
        (args.out / (case + ".txt")).write_text(source, encoding="utf-8")
        suite = "screen" if case in SCREEN else "validation" if case in VALIDATION else "long"
        groups.setdefault(suite, []).append(case)
    plan = list(schedule(args.cases, list(configs), args.pairs))
    manifest = dict(options=vars(args), variants={k: asdict(v) for k, v in configs.items()},
                    suites=groups, schedule=plan)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    rows = {case: [] for case in args.cases}
    fingerprints = {}
    for idx, run in enumerate(plan, 1):
        print(f"[{idx}/{len(plan)}] {run['case']} pair={run['pair']} {run['variant']}", flush=True)
        state = thermal()
        records = observe(args, run, configs[run["variant"]], fingerprints)
        for r in records:
            r["thermal"] = state
        rows[run["case"]].extend(records)
        for r in records:
            print(f"  trial={r['trial']}", r.get("error") or f"decode={r['decode_ms']} ms", flush=True)
    prompts = {c: summarize(rs, configs, args.pairs, args.baseline, references) for c, rs in rows.items()}
    with (args.out / "trials.jsonl").open("x") as log:
        for rs in rows.values():
            for r in rs:
                print(json.dumps(r, allow_nan=False), file=log)
    suites = {s: aggregate([prompts[c] for c in cases], configs) for s, cases in groups.items()}
    summary = dict(prompts=prompts, suites=suites, interpretation=(
        "Synthetic prompts. Speedup is baseline/candidate time, paired by process after taking the "
        "median of in-process repeats. Only complete, matching prompts qualify. Suite geometric means "
        "require every prompt. Small samples cannot establish general parity or throughput."))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    for c, by_name in prompts.items():
        for name, stats in by_name.items():
            ratio = stats["speedup"].get("plain", {}).get("decode_ms")
            print(c, name, f"match={stats['matches']}/{stats['trials']} errors={stats['errors']}",
                  f"decode={ratio:.3f}x" if ratio else "", stats["first_divergence"] or "")
    if any("error" in r for rs in rows.values() for r in rs):
        return 2
    return int(any(not r["matches"] for rs in rows.values() for r in rs))


if __name__ == "__main__":
    raise SystemExit(main())
