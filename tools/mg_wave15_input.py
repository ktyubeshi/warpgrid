"""Prepare a single anchor from a plain token dump and a Wave 14 shadow trace."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

if __package__:
    from .mg_wave14 import read, require
else:
    from mg_wave14 import read, require


def digest(ids):
    require(ids and all(type(t) is int and 0 <= t < 2**31 for t in ids), "invalid token IDs")
    return hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()


def prepare(plain, trial, rows):
    prompt, generated = plain["prompt_ids"], plain["gen_ids"]
    require(digest(prompt) == plain["prompt_sha256"] == trial["prompt_sha256"]
            and len(prompt) == trial["prompt_tokens"], "different prompt")
    require(digest(generated) == plain["output_sha256"], "corrupt plain dump")
    truth, = [r["ids"] for r in rows if r["type"] == "tree_truth"]
    require(digest(truth) == trial["output_sha256"], "corrupt shadow truth")
    index = next((i for i, (a, b) in enumerate(zip(generated, truth)) if a != b), None)
    require(index is not None and index > 0, "no differing token with a shared anchor")
    offset = 1
    for i, actual in enumerate(r for r in rows if r["type"] == "spec_round"):
        require(actual["round_idx"] == i and actual["emitted"] > 0, "round order")
        if index < offset + actual["emitted"]:
            break
        offset += actual["emitted"]
    else:
        raise ValueError("no round covers divergence")
    spec, = [r for r in rows if r["type"] == "tree_shadow" and r["round_idx"] == i]
    pos = len(prompt)+offset-1
    require(spec["pos"] == pos and spec["offset"] == offset and
            spec["anchor"] == generated[offset-1], "incorrect prefix")
    drafts = spec["drafts"]
    row = index-offset
    require(row <= len(drafts) and len(drafts) == actual["verify_k"]
            and drafts[:row] == generated[offset:index], "different accepted path")
    require(1 <= len(drafts) <= 7, "unsupported width")
    require(all(type(t) is int and 0 <= t < 2**31 for t in drafts), "invalid draft")
    return (len(prompt), pos, 1+len(drafts), row), prompt + generated[:offset] + drafts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plain", type=Path)
    parser.add_argument("shadow", type=Path)
    parser.add_argument("--trial", type=int, default=0)
    args = parser.parse_args()
    _, trials, rows = read(args.shadow)
    trial, = [t for t in trials if t["trial_idx"] == args.trial]
    group = [r for r in rows if r.get("trial_idx") == args.trial]
    header, tokens = prepare(json.loads(args.plain.read_text()), trial, group)
    print(*header)
    print(*tokens)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError) as exc:
        sys.exit(f"Cannot isolate the first differing anchor: {exc}")
