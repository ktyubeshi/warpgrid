"""Offline DF2 Top16 oracle. Each counterfactual starts at its own recorded prefix."""
import argparse
import hashlib
import heapq
import struct
import json
import math
from pathlib import Path
from typing import NamedTuple

if __package__:
    from .mg_wave14 import audit, read, require
else:
    from mg_wave14 import audit, read, require


class Node(NamedTuple):
    token: int
    parent: int
    depth: int
    ancestors: int
    cost: float


def validate(levels, width=16):
    require(0 < len(levels) <= 15, "depth")
    for d, level in enumerate(levels):
        ids, scores = level["ids"], level["scores"]
        require(len(ids) == len(set(ids)) == width and
                all(type(t) is int and t >= 0 for t in ids), "invalid Top16")
        require(len(scores) == (width if d else 1), "parent count")
        for row in scores:
            require(len(row) == width and all(type(v) in (int, float) and math.isfinite(v)
                                               for v in row), "invalid score")


def chain(levels):
    parent = 0
    result = []
    for level in levels:
        scores = level["scores"][parent]
        # Like the selector, retain the first maximum in Top16 order.
        parent = max(range(len(scores)), key=scores.__getitem__)
        result.append(level["ids"][parent])
    return result


def tree(anchor, levels, stops, k):
    require(type(k) is int and 0 <= k <= 63, "invalid node budget")
    require(type(anchor) is int and anchor >= 0, "invalid anchor")
    nodes = [Node(anchor, -1, 0, 1, 0.)]
    edges = []

    def expand(index, slot):
        node = nodes[index]
        if node.depth == len(levels) or node.token in stops:
            return
        level = levels[node.depth]
        scores = level["scores"][slot]
        best = max(scores)
        norm = math.log(math.fsum(math.exp(s - best) for s in scores))
        for j, token in enumerate(level["ids"]):
            cost = node.cost + norm + (best - scores[j])
            heapq.heappush(edges, (cost, node.depth+1, index, token, j))

    expand(0, 0)
    while edges and len(nodes) <= k:
        cost, depth, parent, token, slot = heapq.heappop(edges)
        mask = nodes[parent].ancestors | (1 << len(nodes))
        nodes.append(Node(token, parent, depth, mask, cost))
        expand(len(nodes)-1, slot)
    return nodes


def walk(nodes, truth, stops, remaining):
    children = {(n.parent, n.token): i for i, n in enumerate(nodes) if i}
    path = []
    index = 0
    for token in truth[:remaining]:
        path.append(index)
        index = children.get((index, token))
        if token in stops or index is None or len(path) == remaining:
            return path
    raise ValueError("truncated truth")


def replay(path, budgets):
    startup, trials, rows = read(path)
    require(startup["variant"] == startup["flags"]["w8_route_eff"] == "off", "DF2 control")
    for trial in trials:
        group = [r for r in rows if r.get("trial_idx") == trial["trial_idx"]]
        truth, = [r["ids"] for r in group if r["type"] == "tree_truth"]
        diag, = [r for r in group if r["type"] == "diag"]
        rounds = [r for r in group if r["type"] == "spec_round"]
        traces = [r for r in group if r["type"] == "tree_shadow"]
        audit(rounds, diag, trial, "off", "df2")
        require(len(traces) == len(rounds) and len(truth) == trial["emitted"]+1, "trace length")
        require(all(type(t) is int and 0 <= t < 2**31 for t in truth), "invalid truth")
        packed = struct.pack(f"<{len(truth)}i", *truth)
        require(hashlib.sha256(packed).hexdigest() == trial["output_sha256"], "truth hash")
        offset = 1
        for i, (trace, actual) in enumerate(zip(traces, rounds)):
            levels, anchor = trace["levels"], trace["anchor"]
            validate(levels)
            require(trace["offset"] == offset and trace["round_idx"] == i
                    and trace["pos"] == trial["prompt_tokens"]+offset-1
                    and anchor == truth[offset-1], "prefix mismatch")
            drafts = chain(levels)
            require(drafts == trace["drafts"] and len(drafts) == actual["verify_k"],
                    f"selector divergence at round {i}")
            future = truth[offset:offset+len(levels)+1]
            stops = set(trace["stop_ids"])
            if trial["stop_reason"] == "eos":
                stops.add(truth[-1])
            remaining = trace["remaining"]
            require(remaining == traces[0]["remaining"] - offset + 1
                    and remaining >= len(truth)-offset, "remaining")
            matched = 0
            for token, proposal in zip(future, drafts):
                if token != proposal or token in stops:
                    break
                matched += 1
            n = min(matched+1, remaining)
            require(n == actual["emitted"], f"chain length at round {i}")
            for k in budgets:
                nodes = tree(anchor, levels, stops, k)
                taken = walk(nodes, future, stops, remaining)
                yield dict(case=trial["case_id"], trial=trial["trial_idx"], round=i, k=k,
                           rows=len(nodes), depth=max(x.depth for x in nodes),
                           fanout=max(sum(x.parent == j for x in nodes) for j in range(len(nodes))),
                           path=taken, chain=n, tree=len(taken), offset=offset)
            offset += n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--budgets", nargs="+", type=int, default=[7, 15, 31])
    args = parser.parse_args()
    for file in args.paths:
        for result in replay(file, args.budgets):
            print(json.dumps(result))
