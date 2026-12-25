"""Search against fixed greedy DFlash2 tapes using one resident Metal worker."""
import argparse
import json
import os
from pathlib import Path
import random
import select
import subprocess
import time

if __package__:
    from . import mg_df2_gains as study
else:
    import mg_df2_gains as study

server = study.server
require = study.require


def exchange(proc, timeout, command=None):
    if command is not None:
        proc.stdin.write(json.dumps(command, ensure_ascii=False) + "\n")
        proc.stdin.flush()
    if not select.select([proc.stdout], [], [], timeout)[0]:
        raise TimeoutError("Metal replay worker timed out")
    line = proc.stdout.readline()
    require(line, "Metal worker exited before replying, see stderr")
    return json.loads(line)


def score(trace, sample, k, budget):
    prompt, length = sample["prompt_tokens"], sample["tokens"]
    require(prompt > 0 and 2 <= length <= budget and trace, "invalid capture or empty trace")
    i = accepted = proposed = 0
    for pos, width, matches in trace:
        require(i < length-1 and pos == prompt+i and width == min(k, budget-i-2)
                and 0 < width and 0 <= matches <= min(width, length-i-1),
                "invalid replay position, width or matches")
        accepted += matches
        proposed += width
        i += min(matches+1, length-i-1)
    require(i == length-1 or (length == budget and i == length-2), "incomplete replay")
    return dict(steps=len(trace), accepted=accepted, drafted=proposed, score=accepted/len(trace))


def drive(args, data, proc):
    ready = exchange(proc, args.timeout)
    require(ready["ready"] and ready["fusion"] == args.fusion, "wrong replay fusion setting")
    current = None
    samples = []
    parity = {}

    def evaluate(x, split):
        nonlocal current
        keys = [(d, i) for d in data for i in range(len(data[d][split]))]
        if current != split:
            require(x == study.ONE, "expected unit gains first")
            if current is not None:
                require(exchange(proc, args.timeout, {"clear": True})["cleared"], "failed to clear tapes")
            current = split
            samples.clear()
            for d, i in keys:
                print("capture", split, d, i, flush=True)
                request = dict(messages=[dict(role="user", content=data[d][split][i])],
                               reasoning_effort="low", temperature=0, max_tokens=args.tokens)
                samples.append(exchange(proc, args.timeout, request))
        print("replay", split, x, flush=True)
        started = time.monotonic()
        reply = exchange(proc, args.timeout, {"gains": ",".join(f"{v:.6f}" for v in x)})
        elapsed = time.monotonic() - started
        require(reply["identity"] is (x == study.ONE) and len(reply["rows"]) == len(keys),
                "identity or sample count mismatch")
        scores = {d: [] for d in data}
        with (args.out / "observations.jsonl").open("a", encoding="utf-8") as out:
            for (d, i), sample, trace in zip(keys, samples, reply["rows"]):
                row = score(trace, sample, args.k, args.tokens)
                scores[d].append(row["score"])
                out.write(json.dumps(dict(domain=d, index=i, split=split, gains=x, trace=trace,
                                          **sample, **row))+"\n")
        if x == study.ONE:
            parity[split] = dict(passed=True, prompts=len(samples), cache_bytes=samples[-1]["cache_bytes"],
                                 replay_seconds=elapsed, ring_capacity=ready["cap"])
            (args.out/"parity.json").write_text(json.dumps(parity, indent=2)+"\n")
        return scores

    if args.parity_only:
        evaluate(study.ONE, "train")
        return None
    rng = random.Random(args.seed)
    result = study.search(evaluate, args.step, args.rounds, args.children, rng)
    return dict(mode="fixed_greedy_replay", **study.summarize(*result, rng))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    p.add_argument("--binary", type=Path, default=root/"tools/mg_df2_replay")
    p.add_argument("--data", type=Path, default=root/"bench/mg_df2_domains.json")
    for path in ("model", "assistant", "out"):
        p.add_argument("--"+path, type=Path, required=True)
    p.add_argument("--parity-only", action="store_true")
    p.add_argument("--fusion", type=int, choices=(0, 1), default=1)
    p.add_argument("--step", type=float, default=.04)
    for name, default in (("k", 7), ("tokens", 128), ("context", 4096), ("chunk", 2048),
                          ("cache-mib", 2048), ("timeout", 600), ("rounds", 2),
                          ("children", 4), ("seed", 42)):
        p.add_argument("--"+name, type=int, default=default)
    args = p.parse_args(argv)
    require(1 <= args.k <= 15 and 3 <= args.tokens < args.context <= 1048576 and
            args.k < args.chunk <= args.context and 0 < args.cache_mib <= 1048576 and
            args.timeout > 0 and 1e-6 <= args.step <= .1 and args.rounds >= 0 and args.children > 0,
            "invalid replay settings")
    data = json.loads(args.data.read_text(encoding="utf-8"))
    study.validate(data)
    with server.exclusive():
        server.check_idle()
        args.out.mkdir(parents=True, exist_ok=False)
        config = dict(WARPGRID_MG_OPT_PROFILE="m3_ultra", WARPGRID_MG_DF2_FUSION=str(args.fusion))
        meta = dict(mode="fixed_greedy_replay", model=server.fingerprint(args.model),
                    assistant=server.fingerprint(args.assistant), binary=server.sha(args.binary),
                    data=server.sha(args.data), env=config,
                    settings={k:v for k,v in vars(args).items() if not isinstance(v, Path)})
        (args.out/"settings.json").write_text(json.dumps(meta, indent=2)+"\n")
        env = {k:v for k,v in os.environ.items() if not k.startswith("WARPGRID_")}
        cmd = [args.binary.resolve(), args.model.resolve(), args.assistant.resolve(),
               *map(str, (args.k, args.tokens, args.context, args.chunk, args.cache_mib))]
        with subprocess.Popen(cmd, env={**env, **config}, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, encoding="utf-8", cwd=root) as proc:
            try:
                report = drive(args, data, proc)
                proc.stdin.close()
                require(proc.wait(timeout=60) == 0, "replay worker failed")
            finally:
                if proc.poll() is None:
                    proc.kill()
        if report:
            (args.out/"report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n",
                                               encoding="utf-8")
        print(args.out)


if __name__ == "__main__":
    main()
