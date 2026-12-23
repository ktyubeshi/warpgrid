"""Build a private target-only history control from a plain dump and a Wave 14 trace."""
import argparse
import json
import os
from pathlib import Path
import sys

if __package__:
    from .mg_wave14 import audit, count, read, require
    from .mg_wave15_input import digest, prepare
else:
    from mg_wave14 import audit, count, read, require
    from mg_wave15_input import digest, prepare


def history(plain, trial, rows):
    # Reuse Wave 15's digest, first-divergence and selected anchor checks.
    (prompt, start, m, selected), _ = prepare(plain, trial, rows)
    require(trial["variant"] == "off" and trial["chunk"] == 2048 and trial["slots"] == 1
            and trial["cached_tokens"] == 0 and prompt <= 2048 and start + m <= 65536, "unsupported trial")
    truth, = (r["ids"] for r in rows if r["type"] == "tree_truth")
    diag, = (r for r in rows if r["type"] == "diag")
    rounds = [r for r in rows if r["type"] == "spec_round"]
    shadow = [r for r in rows if r["type"] == "tree_shadow"]
    audit(rounds, diag, trial, "off", "df2")
    require(len(rounds) == len(shadow) and len(truth) == trial["emitted"] + 1, "incomplete trace")
    offset, calls = 1, []
    for i, (r, s) in enumerate(zip(rounds, shadow)):
        pos = prompt + offset - 1
        n, c = r["verify_m"], r["committed_inputs"]
        drafts = s["drafts"]
        require(count(s, "round_idx") == i and count(s, "pos") == pos and count(s, "offset") == offset
                and count(s, "remaining") == len(truth)-offset and pos+n <= 65536, "round geometry")
        require(count(s, "anchor") == truth[offset-1] and isinstance(drafts, list)
                and len(drafts) == n-1 and c == r["accepted"]+1 and r["stop_reason"] == "none", "round inputs")
        digest(drafts)
        require(drafts[:c-1] == truth[offset:offset+c-1] and
                (c == n or drafts[c-1] != truth[offset+c-1]), "inconsistent accept or rejection")
        calls.append((pos, n, c, s["anchor"], *drafts))
        if pos == start:
            require(n == m and selected < c, "selected row not committed")
            break
        require(pos < start, "skipped selected start")
        offset += c
    require(calls[-1][0] == start, "no selected round")
    target = start+selected+1
    prefix = (plain["prompt_ids"] + plain["gen_ids"])[:target+1]
    header = ("WG17H1", prompt, start, m, selected, len(calls)-1, truth[target-prompt])
    return header, prefix, calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plain", type=Path)
    parser.add_argument("shadow", type=Path)
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="new private file outside the checkout")
    args = parser.parse_args()
    _, trials, rows = read(args.shadow)
    trial, = (t for t in trials if t["trial_idx"] == args.trial)
    data = json.loads(args.plain.read_text())
    header, prefix, calls = history(data, trial, [r for r in rows if r.get("trial_idx") == args.trial])
    require(not args.out.resolve().is_relative_to(Path(__file__).resolve().parents[1]), "private file required")
    with os.fdopen(os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        print(*header, file=f)
        print(*prefix, file=f)
        for call in calls:
            print(*call, file=f)
    _, prompt, start, m, selected, n, _ = header
    print(json.dumps(dict(generated_1=start+selected+2-prompt, prior_rounds=n, prior_committed=start-prompt,
                          prior_discarded=sum(c[1]-c[2] for c in calls[:-1]), m=m, selected=selected)))


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, IndexError, TypeError, ValueError) as exc:
        sys.exit("Invalid history input or output (" + type(exc).__name__ + ")")
