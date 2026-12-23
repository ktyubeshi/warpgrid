"""Create private Wave 15 replay inputs from a verified plain token dump."""
import argparse
import json
import os
from pathlib import Path
import sys

if __package__:
    from .mg_wave15_input import digest, require
else:
    from mg_wave15_input import digest, require


def prepare(plain, widths, *, wave15=None, at_input=None, generated=None):
    prompt = plain["prompt_ids"]
    output = plain["gen_ids"]
    require(isinstance(prompt, list) and isinstance(output, list), "invalid ID lists")
    require(digest(prompt) == plain["prompt_sha256"], "prompt hash mismatch")
    require(digest(output) == plain["output_sha256"], "plain generation hash mismatch")
    require(sum(x is not None for x in (wave15, at_input, generated)) == 1, "choose one position")
    require(widths and all(type(w) is int and w in (*range(1, 9), 16) for w in widths)
            and len(set(widths)) == len(widths), "unsupported or repeated width")
    history = prompt + output
    p = len(prompt)
    desired = 0
    if wave15 is not None:
        fields = wave15.split()
        require(len(fields) >= 4 and all(x.isascii() and x.isdigit() for x in fields),
                "invalid Wave 15 input")
        count, start, m, desired = map(int, fields[:4])
        require(count == p and p <= start and 1 <= m <= 16 and 0 <= desired < m
                and len(fields) == 4+start+m, "invalid Wave 15 header")
        tokens = list(map(int, fields[4:]))
        digest(tokens)
        at_input = start + desired
        require(tokens[:at_input+1] == history[:at_input+1], "different history before selected output")
    elif generated is not None:
        require(type(generated) is int and generated >= 2, "generation index starts at 2 after the anchor")
        at_input = p + generated - 2
    require(type(at_input) is int and p <= at_input < len(history)-1,
            "selected prediction outside plain generation")
    result = {}
    for m in widths:
        # Retain the original row when there is room. Near the end, move
        # the anchor earlier so every row has a known next token.
        pos = min(at_input - min(desired, m-1), len(history)-1-m)
        row = at_input-pos
        require(pos >= p and 0 <= row < m and pos+m <= 65536, "insufficient history for requested width")
        result[m] = ((p, pos, m, row), history[:pos+m])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plain", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wave15-row", type=Path)
    source.add_argument("--at-input", type=int, help="zero-based absolute input position")
    source.add_argument("--generated", type=int, help="one-based generated output number")
    parser.add_argument("--widths", type=int, nargs="+", default=[3, 4, 8, 16])
    parser.add_argument("--out", type=Path, required=True, help="new private directory outside the checkout")
    args = parser.parse_args()
    plain = json.loads(args.plain.read_text())
    windows = prepare(plain, args.widths, wave15=args.wave15_row.read_text() if args.wave15_row else None,
                      at_input=args.at_input, generated=args.generated)
    require(not args.out.resolve().is_relative_to(Path(__file__).resolve().parents[1]),
            "choose a private directory outside the source tree")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for m, (header, tokens) in windows.items():
        p, pos, _, row = header
        name = f"m{m}.row"
        with os.fdopen(os.open(args.out / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
            print(*header, file=out)
            print(*tokens, file=out)
        print(json.dumps(dict(file=name, width=m, selected=row, start=pos, input_pos=pos+row,
                              prediction_pos=pos+row+1, generated_1=pos+row+2-p,
                              prefix_sha256=digest(tokens[:pos+row+1]), input_sha256=digest(tokens))))


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, TypeError, ValueError) as exc:
        sys.exit(f"Cannot build private replay inputs: {exc}")
