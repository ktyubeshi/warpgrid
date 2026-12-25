"""Run DFlash2 identity checks and shared-candidate domain search on Metal."""
import argparse
import itertools
import json
import math
import random
import statistics
from pathlib import Path

if __package__:
    from . import mg_wave17_server as server
else:
    import mg_wave17_server as server

require = server.require
ONE = (1.0,) * 10
KEY = "WARPGRID_MG_DF2_GAINS"
ORDER = [f"{branch}{i}" for i in range(5) for branch in ("alpha", "beta")]


def validate(data):
    require(isinstance(data, dict) and len(data) >= 2 and not {"original", "pooled"} & data.keys(),
            "need at least two domains, original and pooled are reserved")
    seen = set()
    for splits in data.values():
        require(isinstance(splits, dict) and set(splits) == {"train", "test"}, "expected train/test")
        for prompts in splits.values():
            require(isinstance(prompts, list) and len(prompts) >= 2, "need >=2 prompts per split")
            for text in prompts:
                require(isinstance(text, str) and text.strip() and text.strip() not in seen,
                        "blank or duplicate prompt")
                seen.add(text.strip())


def collect(args, config, prompts, gains):
    # Each candidate owns a fresh process. Neither KV nor prefix snapshots cross candidates.
    cfg = dict(config, env=config["env"].copy())
    if gains is not None:
        cfg["env"][KEY] = ",".join(format(g, ".6f") for g in gains)
    pending = []
    with server.launch(args, cfg) as (proc, port, status, lines):
        for text in prompts:
            rows, delta, status = server.batch(proc, args, port, status, text)
            pending.append((rows, delta))
    markers = [s.strip() for s in lines if s.startswith("[mg-df2-gains]")]
    expected = [] if gains is None else [
        f"[mg-df2-gains] values={cfg['env'][KEY]} fused={args.fusion}"]
    require(markers == expected, "gain acknowledgement or fusion setting mismatch")
    diagnostics = server.parse_lines(lines, cfg)
    cap, rounds, ids = diagnostics
    require(cap == args.k and set(ids) == set(rounds) == set(range(1, len(pending)+1)),
            "missing or unexpected probe requests")
    result = []
    for rows, delta in pending:
        server.join(rows, delta, cfg, diagnostics, args)
        row, = rows
        trace = rounds[row["req"]]
        require(trace and all(t["source"] in ("df2", "chained", "sampled") for t in trace),
                "no draft steps or mixed proposal sources")
        result.append(dict(prompt=row["prompt_sha256"], output=row["output_sha256"],
                           count=row["completion_tokens"], finish=row["finish_reason"],
                           cached=row["cached_tokens"], trace=trace, steps=row["steps"],
                           accepted=row["accepted"], drafted=row["drafted"],
                           score=row["accepted"]/row["steps"], decode_ms=row["decode_ms"]))
    return result


def compare(a, b, identity=False):
    require(len(a) == len(b) > 0, "incomplete comparison")
    for i, (x, y) in enumerate(zip(a, b)):
        for field in ("prompt", "output", "count", "finish"):
            require(x[field] == y[field], f"prompt {i}: {field} mismatch")
        if identity:
            require(x["trace"] == y["trace"], f"prompt {i}: WidthTrace mismatch")


def rms_pp(x, y):
    return 100 * math.sqrt(statistics.mean((a-b)**2 for a,b in zip(x,y)))


def winners(train):
    # The first inserted candidate wins ties. ONE is always first.
    means = {x: {d: statistics.mean(v) for d,v in scores.items()} for x,scores in train.items()}
    result = {d: max(train, key=lambda x: means[x][d]) for d in train[ONE]}
    result["pooled"] = max(train, key=lambda x: statistics.mean(means[x].values()))
    return result


def search(evaluate, step, rounds, children, rng):
    train = {}
    def add(x):
        key = tuple(round(max(.9, min(1.1, v)), 6) for v in x)
        if key not in train:
            train[key] = evaluate(key, "train")
    add(ONE)
    for i in range(10):
        for sign in (-1, 1):
            x = list(ONE)
            x[i] += sign * step
            add(x)
    for stage in range(rounds):
        for center in sorted(set(winners(train).values())):
            for _ in range(children):
                add([g + rng.gauss(0, step / (2+stage)) for g in center])
    selected = dict(original=ONE, **winners(train))
    test = {x: evaluate(x, "test") for x in dict.fromkeys(selected.values())}
    return train, selected, test


def summarize(train, selected, test, rng):
    domains = train[ONE].keys()
    means = {e: {d: statistics.mean(test[x][d]) for d in domains} for e,x in selected.items()}
    pairs = [dict(domains=[a,b], rms_pp=rms_pp(selected[a], selected[b]),
                  delta_pp=[100*(x-y) for x,y in zip(selected[a], selected[b])])
             for a,b in itertools.combinations(domains, 2)]
    details = {}
    for d in domains:
        n = len(train[ONE][d])
        def resample():
            indices = rng.choices(range(n), k=n)
            return max(train, key=lambda x: sum(train[x][d][i] for i in indices))
        details[d] = dict(within_rms_pp=statistics.mean(rms_pp(resample(), resample()) for _ in range(250)))
        for ref in ("pooled", "original"):
            delta = [x-y for x,y in zip(test[selected[d]][d], test[selected[ref]][d])]
            boot = sorted(statistics.mean(rng.choices(delta, k=len(delta))) for _ in range(1000))
            details[d][ref] = dict(delta=statistics.mean(delta), ci95=[boot[25], boot[974]])
    return dict(order=ORDER, candidates=len(train), gains=selected, heldout=means, pairs=pairs, domain=details)


def run(args):
    data = json.loads(args.data.read_text(encoding="utf-8"))
    validate(data)
    args.out.mkdir(parents=True, exist_ok=False)
    args.concurrency, args.require_token_ids = 1, True
    args.variants = [f"probe:{args.k}:fixed"]
    args.env = [f"probe:DF2_FUSION={args.fusion}"]
    args.binary_for = []
    cfg = server.variants(args)["probe"]
    reference = cfg
    if args.reference:
        args.binary_for = [f"probe={args.reference.resolve()}"]
        reference = server.variants(args)["probe"]
    args.model, args.assistant = args.model.resolve(), args.assistant.resolve()
    meta = dict(model=server.fingerprint(args.model), assistant=server.fingerprint(args.assistant),
                binary=cfg["binary_sha256"], reference=reference["binary_sha256"],
                prompts=server.sha(args.data), env=cfg["env"],
                settings={k: vars(args)[k] for k in ("k","tokens","context","chunk","rounds","children","step","seed")})
    def save(name, obj):
        (args.out / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    save("settings.json", meta)
    baselines = {}

    def evaluate(x, split):
        keys = [(d,i) for d in data for i in range(len(data[d][split]))]
        prompts = [data[d][split][i] for d,i in keys]
        print(split, x, flush=True)
        records = collect(args, cfg, prompts, x)
        if x == ONE:
            if split == "train":
                original = collect(args, reference, prompts, None)
                compare(original, records, identity=True)
                save("parity.json", dict(passed=True, prompts=len(keys), reference=meta["reference"],
                                         binary=meta["binary"], traces=server.digest([r["trace"] for r in original])))
            baselines[split] = records
        else:
            compare(baselines[split], records)
        scores = {d: [] for d in data}
        with (args.out / "observations.jsonl").open("a", encoding="utf-8") as out:
            for (d,i), row in zip(keys, records):
                scores[d].append(row["score"])
                out.write(json.dumps(dict(domain=d, index=i, split=split, gains=x, **row))+"\n")
        return scores

    if args.parity_only:
        evaluate(ONE, "train")
    else:
        rng = random.Random(args.seed)
        results = search(evaluate, args.step, args.rounds, args.children, rng)
        save("report.json", summarize(*results, rng))
    print(args.out, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, default=Path("tools/mg_server_probe"))
    p.add_argument("--reference", type=Path, help="unmodified mg_server_probe for identity check")
    for key in ("model", "assistant", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1]/"bench/mg_df2_domains.json")
    p.add_argument("--parity-only", action="store_true")
    p.add_argument("--fusion", type=int, choices=(0,1), default=1)
    p.add_argument("--k", type=int, choices=range(1,16), default=7)
    p.add_argument("--step", type=float, default=.04)
    for key, default in (("tokens",128), ("context",4096), ("chunk",2048), ("timeout",240),
                         ("rounds",2), ("children",4), ("seed",42)):
        p.add_argument("--"+key, type=int, default=default)
    args = p.parse_args(argv)
    require(0.000001 <= args.step <= .1 and args.rounds >= 0 and args.children > 0 and
            3 <= args.tokens < args.context and args.chunk > 0 and args.timeout > 0, "invalid settings")
    with server.exclusive():
        run(args)


if __name__ == "__main__":
    main()
