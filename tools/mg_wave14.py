"""Audit measured Wave 14 generation trials against an explicit reference JSONL."""
import argparse
import json
import math
from pathlib import Path

if __package__:
    from .mg_wave9 import check_rounds
else:
    from mg_wave9 import check_rounds


def require(condition, message):
    if not condition:
        raise ValueError(message)


def count(row, key):
    n = row.get(key)
    require(type(n) is int and n >= 0, f"bad {key}")
    return n


def audit(rounds, diag, trial, route, expected, widths=None, *, max_chain_rows=8):
    require(len(rounds) == count(trial, "spec_rounds") > 0, "missing speculative rounds")
    require(2 <= max_chain_rows <= 16, "bad chain limit")
    seen = []
    total = 0
    for i, row in enumerate(rounds):
        require(count(row, "round_idx") == i, "round order")
        m = count(row, "verify_m")
        require(m == count(row, "verify_k") + 1, "width")
        emitted = count(row, "emitted")
        require(0 < emitted <= m and emitted == count(row, "committed_inputs")
                and count(row, "accepted") < m, "commit")
        total += emitted
        if row["source"] == "w8_suffix":
            seen.append(m)
        else:
            require(row["source"] == "df2_chained" and 2 <= m <= max_chain_rows, "unexpected chain")
    require(total == count(trial, "emitted"), "total emitted")
    if route == "off":
        require(not seen and count(diag, "light_target_verify_calls") == 0
                and count(diag, "light_df2_chained_calls") == len(rounds), "off dispatch")
    else:
        check_rounds(rounds, diag)
    require(expected in ("suffix", "df2", "either"), "expectation")
    require(expected == "either" or bool(seen) == (expected == "suffix"), "unexpected route")
    require(widths is None or seen == widths, "suffix order")
    ms = trial["request_total_ms"]
    require(type(ms) in (int, float) and math.isfinite(ms) and ms > 0, "bad time")
    unavailable = count(diag, "w8_prompt_unavailable")
    reason = ("selected" if seen else "disabled" if route == "off" else
              "prompt_unavailable" if unavailable else "no_suffix_selected")
    return dict(expected=expected, observed="suffix" if seen else "df2", widths=seen,
                reason=reason, unavailable=unavailable, ms=ms, lookup_ns=count(diag, "w8_lookup_ns"))


def read(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    startup, = [r for r in rows if r["type"] == "startup"]
    trials = [r for r in rows if r["type"] == "trial"]
    ids = [count(t, "trial_idx") for t in trials]
    require(ids and len(ids) == len(set(ids)), "empty or duplicate trials")
    for r in rows:
        if r["type"] in ("trial", "diag", "spec_round"):
            require(r["run_id"] == startup["run_id"] and count(r, "trial_idx") in ids,
                    "orphan trial")
    return startup, trials, rows


def compare(path, reference, variant, expected, widths=None):
    startup, trials, rows = read(path)
    ref, controls, ref_rows = read(reference)
    require(ref["variant"] == "off" and ref["flags"]["w8_route_eff"] == "off"
            and startup["variant"] == variant, "variant")
    for key in ("model_fingerprint", "assistant_fingerprint", "binary_sha256"):
        require(ref[key] == startup[key], f"different {key}")
    flags = startup["flags"]
    require(flags["w8_route_req"] == flags["w8_route_eff"] == variant,
            "unsupported route: " + flags["w8_route_reason"])
    by_id = {t["trial_idx"]: t for t in controls}
    require(set(by_id) == {t["trial_idx"] for t in trials}, "trial IDs differ")
    for trial in trials:
        idx = trial["trial_idx"]
        control = by_id[idx]
        ref_group = [r for r in ref_rows if r.get("trial_idx") == idx]
        ref_diag, = [r for r in ref_group if r["type"] == "diag"]
        audit([r for r in ref_group if r["type"] == "spec_round"], ref_diag, control, "off", "df2")
        require(control["spec_rounds"] > 0 and control["variant"] == "off"
                and trial["variant"] == variant, "reference must use DF2")
        for key in ("case_id", "prompt_sha256", "prompt_tokens", "chunk", "slots",
                    "output_sha256", "emitted", "stop_reason"):
            require(trial[key] == control[key], f"reference mismatch: {key}")
        group = [r for r in rows if r.get("trial_idx") == idx]
        diag, = [r for r in group if r["type"] == "diag"]
        rounds = [r for r in group if r["type"] == "spec_round"]
        yield dict(trial=idx, variant=variant, reference=ref["run_id"],
                   **audit(rounds, diag, trial, variant, expected, widths))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--variant", required=True, choices=["adaptive", "cost", "suffix", "off"])
    parser.add_argument("--expected", required=True, choices=["suffix", "df2", "either"])
    parser.add_argument("--widths", nargs="+", type=int)
    for result in compare(**vars(parser.parse_args())):
        print(json.dumps(result))
