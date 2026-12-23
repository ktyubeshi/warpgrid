"""Mixed-position, single-file edit workload for the loopback SSE server."""
import argparse
import json
from pathlib import Path

if __package__:
    from .mg_wave11 import source_revision, stream, validate_at
else:
    from mg_wave11 import source_revision, stream, validate_at


def cases(lines, rounds):
    original = ("cold", lines // 2, 0)
    yield original
    yield "repeat", *original[1:]
    for n in range(1, rounds + 1):
        for name, percent in (("early", 15), ("middle", 55), ("late", 82)):
            yield f"{name}_{n}", lines * percent // 100, n
    yield "return", *original[1:]


def revisions(lines, rounds, cumulative=False, retry_first=False):
    first = []
    edits = {}
    for name, target, edit in cases(lines, rounds):
        if not cumulative or name == "return":
            edits.clear()
        if edit:
            edits[target] = edit
        request = name, target, edit, source_revision(lines, target, edits)
        if retry_first and edit == 1:
            first.append(("retry_" + name, *request[1:]))
        yield request
    yield from first


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cumulative", action="store_true",
                        help="carry all previous edits into each request until returning to the original")
    parser.add_argument("--retry-first", action="store_true",
                        help="revisit the first three revisions after restoring the original")
    parser.add_argument("--port", type=int, default=18761)
    parser.add_argument("--lines", type=int, default=390)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.lines < 10 or args.rounds < 1:
        parser.error("need at least 10 lines and one round")
    ref = [json.loads(s) for s in args.reference.read_text().splitlines()] if args.reference else None
    if ref is not None and len(ref) != args.rounds * 3 + 3 + 3 * args.retry_first:
        raise ValueError("incomplete reference")
    with args.out.open("x") as log:
        plan = revisions(args.lines, args.rounds, args.cumulative, args.retry_first)
        for i, (name, target, edit, prompt) in enumerate(plan):
            row = dict(case=name, target=target, edit=edit,
                       **stream(args.port, prompt))
            print(json.dumps(row), file=log, flush=True)
            print(name, row["tokens"], row["cached"], row["ttft"], row["total"], row["output_sha"][:8], flush=True)
            validate_at(row, target, edit, ref[i] if ref is not None else None)


if __name__ == "__main__":
    main()
