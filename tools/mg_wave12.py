"""Mixed-position, single-file edit workload for the loopback SSE server."""
import argparse
import json
from pathlib import Path

if __package__:
    from .mg_wave11 import source_at, stream, validate_at
else:
    from mg_wave11 import source_at, stream, validate_at


def cases(lines, rounds):
    original = ("cold", lines // 2, 0)
    yield original
    yield "repeat", *original[1:]
    for n in range(1, rounds + 1):
        for name, percent in (("early", 15), ("middle", 55), ("late", 82)):
            yield f"{name}_{n}", lines * percent // 100, n
    yield "return", *original[1:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18761)
    parser.add_argument("--lines", type=int, default=390)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.lines < 10 or args.rounds < 1:
        parser.error("need at least 10 lines and one round")
    ref = [json.loads(s) for s in args.reference.read_text().splitlines()] if args.reference else None
    if ref is not None and len(ref) != args.rounds * 3 + 3:
        raise ValueError("incomplete reference")
    with args.out.open("x") as log:
        for i, (name, target, edit) in enumerate(cases(args.lines, args.rounds)):
            row = dict(case=name, target=target, edit=edit,
                       **stream(args.port, source_at(args.lines, target, edit)))
            print(json.dumps(row), file=log, flush=True)
            print(name, row["tokens"], row["cached"], row["ttft"], row["total"], row["output_sha"][:8], flush=True)
            validate_at(row, target, edit, ref[i] if ref is not None else None)


if __name__ == "__main__":
    main()
