"""Stream deterministic, synthetic Top16 cases from the independent W14 oracle.

Run after building tests/test_mg_tree_plan. Nothing is recorded on disk.
Only the supplied synthetic fixtures, never a live trace, are accepted.
"""
import argparse
import json
import math
from pathlib import Path
import random
import subprocess

if __package__:
    from .mg_tree_replay import validate, chain, tree, walk
else:
    from mg_tree_replay import validate, chain, tree, walk

ROOT = Path(__file__).resolve().parents[1]


def check_supplied(path):
    cases = json.loads(path.read_text(encoding="utf-8"))
    if [c["name"] for c in cases] != ["fork7", "tie7", "stop7", "fork15"]:
        raise ValueError("missing synthetic fixture")
    for case in cases:
        levels, stops = case["levels"], set(case["stop_ids"])
        validate(levels)
        nodes = tree(case["anchor"], levels, stops, case["k"])
        if chain(levels) != case["chain"] or len(nodes) != len(case["nodes"]) or len(case["checks"]) != 4:
            raise ValueError("fixture chain, node count or check count")
        for n, expected in zip(nodes,case["nodes"]):
            if (any(getattr(n,k) != expected[k] for k in ("token","parent","depth","ancestors")) or
                    not math.isclose(n.cost, expected["cost"], rel_tol=1e-12, abs_tol=1e-12)):
                raise ValueError("fixture topology or cost")
        for q in case["checks"]:
            path_rows = walk(nodes, q["truth"], stops, q["remaining"])
            if (path_rows != q["path"] or q["truth"][:len(path_rows)] != q["output"] or
                    [nodes[i].token for i in path_rows] != [case["anchor"]] + q["output"][:-1]):
                raise ValueError("fixture walk or shifted inputs")


def generate(rng, i):
    anchor, budget = 42, (7 if i%2 == 0 else 15)
    levels = []
    for depth in range(7):
        # Independent permutations. Tokens can repeat across depths and
        # all ranks at one depth are shared by every conditional parent.
        ids = rng.sample(range(128),16)
        rows = []
        for _ in range(16 if depth else 1):
            if i % 97 == 0:
                row = [0]*16  # Exact ties with an unsorted ID list.
            else:
                shift = rng.choice((-16384,0,16384)) if i % 13 == 0 else 0
                # Exactly representable FP32 scalars, including after the
                # common row offset. No initial JSON-to-FP32 quantisation gap.
                row = [shift + (rng.getrandbits(12)-2048)/512 for _ in range(16)]
                if i % 23 == 0:
                    a,b = rng.sample(range(16),2)
                    row[a] = row[b] = shift + 5
            rows.append(row)
        levels.append(dict(ids=ids,scores=rows))
    validate(levels)
    candidates = sorted({x for level in levels for x in level["ids"] if x != anchor})
    stops = set(rng.sample(candidates,i%9))
    sequence = chain(levels)
    nodes = tree(anchor,levels,stops,budget)
    # Exercise a real (often noncontiguous) edge sequence, an independent
    # chain with a random output limit, and a guaranteed root miss.
    row = rng.randrange(1,len(nodes))
    path = []
    while row:
        path.append(nodes[row].token)
        row = nodes[row].parent
    checks = []
    for truth,remaining in ((path[::-1]+[999],9), (sequence+[999],1+i%9), ([999],8)):
        taken = walk(nodes,truth,stops,remaining)
        checks.append(dict(truth=truth,remaining=remaining,path=taken,output=truth[:len(taken)]))
    return dict(name=f"random-{i}",anchor=anchor,k=budget,levels=levels,stop_ids=sorted(stops),
                chain=sequence,nodes=[n._asdict() for n in nodes],checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary",type=Path,default=ROOT/"tests/test_mg_tree_plan")
    parser.add_argument("--count",type=int,default=10000)
    parser.add_argument("--seed",type=int,default=1760)
    args = parser.parse_args()
    if args.count < 2:
        parser.error("at least two cases are required to cover N7 and N15")
    check_supplied(ROOT/"tests/fixtures/tree_vectors.json")
    print("checked 4 fixtures and 16 walks against W14", flush=True)
    rng = random.Random(args.seed)
    with subprocess.Popen([str(args.binary.resolve()),"--oracle"],stdin=subprocess.PIPE,text=True) as proc:
        try:
            for i in range(args.count):
                row = generate(rng,i)
                proc.stdin.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
            proc.stdin.close()
        except BrokenPipeError:
            raise SystemExit(f"planner disagreed with W14, seed={args.seed} near case {i}")
        if proc.wait() != 0:
            raise SystemExit(f"oracle comparison failed, seed={args.seed}")
    print(f"verified {args.count} random trees and {3*args.count} walks, seed={args.seed}")


if __name__ == "__main__":
    main()
