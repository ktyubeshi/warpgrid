"""Validate the collected rows and export JSONL plus an aligned BF16 matrix."""

import argparse
import base64
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

if __package__:
    from .mg_colab import DRAFT, FILES, TARGET, matches
    from .mg_inputs import prompts
else:
    from mg_colab import DRAFT, FILES, TARGET, matches
    from mg_inputs import prompts


def require(condition, message):
    if not condition:
        raise ValueError(message)


def export(src, dest, tokenizer):
    require(
        hashlib.sha256(tokenizer.read_bytes()).hexdigest() == FILES["tokenizer.json"],
        "wrong tokenizer",
    )
    tok = Tokenizer.from_file(str(tokenizer))
    expected = {r["id"]: r for r in prompts()}
    seen = set()
    features = []
    groups = defaultdict(list)
    ordered = []
    dest.mkdir(parents=True, exist_ok=True)
    with gzip.open(
        dest / "traces.jsonl.gz", "wt", encoding="utf8", compresslevel=5
    ) as output:
        for part in sorted(src.glob("trace-*.jsonl.gz")):
            with gzip.open(part, "rt", encoding="utf8") as f:
                for line in f:
                    r = json.loads(line)
                    key = r["id"]
                    require(key not in seen, key)
                    seen.add(key)
                    if key == "control":
                        require(r["target"][:2] == [13796, 26], "control mismatch")
                        continue
                    require(expected[key].items() <= r.items(), key)
                    require(
                        r["input_ids"]
                        == [200000]
                        + tok.encode(r["prompt"], add_special_tokens=False).ids,
                        key,
                    )
                    n = len(r["target"])
                    require(
                        n == len(r["target_logp5"])
                        and r["target"] == [x[0] for x in r["target_top5"]],
                        key,
                    )
                    require(
                        r["text"] == tok.decode(r["target"], skip_special_tokens=False),
                        key,
                    )
                    require(
                        [b["start"] for b in r["blocks"]] == list(range(0, n - 1, 16)),
                        key,
                    )
                    for b in r["blocks"]:
                        i = b["start"]
                        gold = r["target"][i + 1 : i + 16]
                        require(
                            b["anchor"] == r["target"][i]
                            and b["matches"] == matches(b["draft"], gold),
                            key,
                        )
                        require(
                            len(gold) == len(b["gold_rank"]) == len(b["gold_logp"]), key
                        )
                        require(
                            b["draft"] == [x[0] for x in b["top5"]]
                            and len(b["draft"]) == len(b["logp5"]) == 15,
                            key,
                        )
                        raw = base64.b64decode(b.pop("context_bf16"), validate=True)
                        h = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
                        require(len(h) == 6656 and bool(h.isfinite().all()), key)
                        require(
                            torch.allclose(
                                h.float().view(128, 52).mean(1),
                                torch.tensor(b["feature"]),
                                atol=0.000006,
                            ),
                            key,
                        )
                        b["feature_row"] = len(features)
                        features.append(h)
                    groups[r["domain"], r["split"]].append(r)
                    ordered.append(r)
                    output.write(
                        json.dumps(
                            r,
                            ensure_ascii=False,
                            separators=(",", ":"),
                            allow_nan=False,
                        )
                        + "\n"
                    )
    require(seen == set(expected) | {"control"}, "missing records")
    save_file({"context": torch.stack(features)}, str(dest / "context.safetensors"))
    with (dest / "summary.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "domain",
                "split",
                "prompts",
                "generated_tokens",
                "blocks",
                "positions",
                "mean_matches",
                "first_match",
                "top1_all",
                "mean_gold_nll",
            ]
        )
        for (domain, split), rows in sorted(groups.items()):
            blocks = [b for r in rows for b in r["blocks"]]
            positions = [v for b in blocks for v in b["gold_logp"]]
            hits = sum(
                a == g
                for r in rows
                for b in r["blocks"]
                for a, g in zip(
                    b["draft"],
                    r["target"][b["start"] + 1 : b["start"] + 16],
                    strict=False,
                )
            )
            writer.writerow(
                [
                    domain,
                    split,
                    len(rows),
                    sum(len(r["target"]) for r in rows),
                    len(blocks),
                    len(positions),
                    mean(b["matches"] for b in blocks),
                    mean(b["matches"] > 0 for b in blocks),
                    hits / len(positions),
                    -mean(positions),
                ]
            )
    write_index(dest, ordered)
    print(TARGET, DRAFT, len(seen) - 1, len(features))


def write_index(dest, rows):
    counts = Counter((r["domain"], r["text"]) for r in rows)
    with (dest / "index.csv").open("w", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "id",
                "domain",
                "language",
                "group",
                "variant",
                "split",
                "prompt_tokens",
                "target_tokens",
                "eos",
                "todo",
                "repeated_output",
                "blocks",
                "matches0",
                "matches16",
                "feature_row0",
                "feature_row16",
            ]
        )
        for row in rows:
            by_start = {b["start"]: b for b in row["blocks"]}
            w.writerow(
                [
                    row["id"],
                    row["domain"],
                    row.get("language", ""),
                    row["group"],
                    row["variant"],
                    row["split"],
                    len(row["input_ids"]),
                    len(row["target"]),
                    row["target"][-1] in (200001, 200008),
                    "todo" in row["text"].lower(),
                    counts[row["domain"], row["text"]] > 1,
                    len(by_start),
                    *[
                        by_start.get(i, {}).get(k)
                        for k in ("matches", "feature_row")
                        for i in (0, 16)
                    ],
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("src", "dest", "tokenizer"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    export(args.src, args.dest, args.tokenizer)
