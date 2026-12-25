"""Replay causal Muse INT4 contexts with shared and routed residual gains."""

import argparse
import gzip
import hashlib
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

if __package__:
    from .mg_colab import BF, DRAFT, FILES, TARGET
    from .mg_collect import Batch
else:
    from mg_colab import BF, DRAFT, FILES, TARGET
    from mg_collect import Batch

NAMES = ("code", "en", "ja")
ONE = (1.0,) * 10


def read_rows(path):
    rows = []
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            if "blocks" in r:
                r["old"] = [b["draft"] for b in r["blocks"]]
            for i, old in enumerate(r["old"]):
                offset = 16 * i
                prefix = r["input_ids"] + r["target"][:offset]
                rows.append(
                    {
                        "id": r["id"],
                        "group": r["group"],
                        "split": r["split"],
                        "domain": r["domain"],
                        "start": offset,
                        "prefix": prefix,
                        "old": old,
                        "anchor": r["target"][offset],
                        "gold": r["target"][offset + 1 : offset + 16],
                    }
                )
    return rows


class Engine(Batch):
    def linear(self, x, name):
        if name in self.cache and self.legacy:
            return F.linear(x.half(), self.cache[name]).to(BF)
        return super().linear(x, name)

    def convert(self, rows):
        self.cache.clear()
        self.packed.clear()
        torch.cuda.empty_cache()
        for key in self.w:
            if key.endswith(".weight_packed") and key.startswith(
                ("layers.", "lm_head.")
            ):
                name = key.removesuffix(".weight_packed")
                n, m = self.w[key].shape
                w = torch.empty(
                    (n, 2 * m),
                    device="cuda",
                    dtype=torch.float16 if self.legacy else BF,
                )
                for i in range(0, n, 4096):
                    w[i : i + 4096] = self.matrix(name, slice(i, i + 4096))
                self.cache[name] = w
        tokens = sorted({r["anchor"] for r in rows} | {201818})
        self.mapping = torch.zeros(202048, device="cuda", dtype=torch.long)
        self.mapping[tokens] = torch.arange(len(tokens), device="cuda")
        self.table = self.embed(tokens)

    def embeddings(self, ids):
        if hasattr(self, "table"):
            return self.table[self.mapping[ids]]
        return super().embeddings(ids)


def capture(model, rows, bs):
    width = max(len(r["prefix"]) for r in rows)
    left = torch.tensor([width - len(r["prefix"]) for r in rows], device="cuda")
    ids = torch.tensor(
        [[200018] * (width - len(r["prefix"])) + r["prefix"] for r in rows],
        device="cuda",
    )
    contexts = []
    start = time.monotonic()
    for i in range(0, len(rows), bs):
        # Each prefill layer overwrites the full scratch KV before reading it.
        n = len(ids[i : i + bs])
        kv = torch.empty((1, 2, n, 2, width, 128), device="cuda", dtype=BF).expand(
            52, -1, -1, -1, -1, -1
        )
        _, ctx = model.step(ids[i : i + bs], kv, 0, left[i : i + bs])
        contexts.append(ctx.cpu())
        if i % (bs * 4) == 0:
            print(
                "capture", i, len(rows), round(time.monotonic() - start, 2), flush=True
            )
    return torch.cat(contexts), left


def router(x, labels, train, dev):
    """Standardized ridge classifier, fold normalization into affine scores."""
    best = None
    for size in (128, 6656):
        z = x.reshape(len(x), size, -1).mean(-1)
        m = z[train].mean(0)
        sd = z[train].std(0).clamp_min(1e-5)
        a = (z[train] - m) / sd
        y = F.one_hot(labels[train], 3).float()
        kernel = a @ a.T if size > len(a) else a.T @ a
        for lam in (0.01, 0.1, 1.0, 10.0):
            system = kernel + torch.eye(len(kernel)) * lam * size
            w = (
                a.T @ torch.linalg.solve(system, y)
                if size > len(a)
                else torch.linalg.solve(system, a.T @ y)
            ) / sd[:, None]
            bias = y.mean(0) - m @ w
            pred = (z @ w + bias).argmax(1)
            score = float((pred[dev] == labels[dev]).float().mean())
            if best is None or score > best[0]:
                best = (
                    score,
                    pred,
                    {
                        "size": size,
                        "lam": lam,
                        "weight": w.tolist(),
                        "bias": bias.tolist(),
                        "dev_accuracy": score,
                    },
                )
    return best[1:]


def mutate(trials, rng):
    ranked = sorted(trials, key=trials.get, reverse=True)
    for _ in range(100):
        p = rng.choice(ranked[:4])
        q = rng.choice(ranked[:10])
        scale = rng.choice([0.01, 0.025, 0.045])
        v = tuple(
            round(
                max(
                    0.9,
                    min(1.1, (a if rng.random() < 0.7 else b) + rng.gauss(0, scale)),
                ),
                5,
            )
            for a, b in zip(p, q, strict=True)
        )
        if v not in trials:
            return v
    raise ValueError("candidate collision")


def initial():
    return [ONE] + [
        ONE[:i] + (v,) + ONE[i + 1 :] for i in range(10) for v in (0.96, 1.04)
    ]


def fitness(result):
    return (float(result.float().mean()), float((result > 0).float().mean()))


def run(model, rows, ctx, left, args):
    labels = torch.tensor([NAMES.index(r["domain"]) for r in rows])
    train, dev, test = [
        torch.tensor([i for i, r in enumerate(rows) if r["split"] == s])
        for s in ("train", "dev", "test")
    ]
    predicted, affine = router(ctx[:, -1].float(), labels, train, dev)
    print("router", affine["size"], affine["dev_accuracy"], flush=True)
    anchor = torch.tensor([r["anchor"] for r in rows], device="cuda")
    gold = torch.tensor(
        [r["gold"] + [-1] * (15 - len(r["gold"])) for r in rows], device="cuda"
    )
    ctx = ctx.cuda()

    def replay(idx, vec=None):
        scores = []
        proposed = []
        for k in range(0, len(idx), args.batch):
            ix = idx[k : k + args.batch].cuda()
            gains = None if vec is None else vec[k : k + args.batch].cuda()
            h = model.block(ctx[ix], anchor[ix], left[ix], gains)
            if not torch.isfinite(h).all():
                raise ValueError("nonfinite hidden state")
            ids = model.linear(h, "lm_head").argmax(-1)
            scores.append((ids == gold[ix]).int().cumprod(1).sum(1))
            proposed.append(ids)
        return torch.cat(scores).cpu(), torch.cat(proposed).cpu()

    rng = random.Random(args.seed)
    subset = torch.tensor(
        [
            i
            for d in range(3)
            for i in rng.sample(train[labels[train] == d].tolist(), args.samples)
        ]
    )
    trials = [{} for _ in range(4)]
    start = time.monotonic()

    def register(vectors, shared):
        table = torch.tensor(vectors)
        result, _ = replay(subset, table[labels[subset]])
        for d in range(3):
            trials[d][vectors[d]] = fitness(result[labels[subset] == d])
        if shared:
            trials[3][vectors[0]] = fitness(result)

    for i, v in enumerate(initial()):
        register([v] * 3, True)
        if i % 5 == 0:
            print("axis", i, round(time.monotonic() - start, 1), flush=True)
    for i in range(args.rounds):
        v = mutate(trials[3], rng)
        register([v] * 3, True)
        register([mutate(t, rng) for t in trials[:3]], False)
        if i % 4 == 0:
            print("round", i, round(time.monotonic() - start, 1), flush=True)
    # Use full training folds for a second ranking before dev selection.
    finalists = [
        [ONE] + [v for v in sorted(t, key=t.get, reverse=True) if v != ONE][:6]
        for t in trials
    ]

    def evaluate(vs, idx):
        return replay(idx, torch.tensor(vs)[labels[idx]])[0]

    ranked = [{} for _ in range(4)]
    for i in range(7):
        v = finalists[3][i]
        whole = evaluate([v] * 3, train)
        separate = evaluate([t[i] for t in finalists[:3]], train) if i else whole
        ranked[3][v] = fitness(whole)
        for d in range(3):
            mask = labels[train] == d
            ranked[d][v] = fitness(whole[mask])
            ranked[d][finalists[d][i]] = fitness(separate[mask])
        print("full train", i, round(time.monotonic() - start, 1), flush=True)
    shortlist = [
        [ONE] + [v for v in sorted(t, key=t.get, reverse=True) if v != ONE][:3]
        for t in ranked
    ]
    validation = [{} for _ in range(4)]
    for i in range(4):
        v = shortlist[3][i]
        whole = evaluate([v] * 3, dev)
        separate = evaluate([t[i] for t in shortlist[:3]], dev) if i else whole
        validation[3][v] = fitness(whole)
        for d in range(3):
            mask = labels[dev] == d
            validation[d][v] = fitness(whole[mask])
            validation[d][shortlist[d][i]] = fitness(separate[mask])
    choices = [max(t, key=t.get) for t in validation]
    print("selected", choices, flush=True)
    # Freeze all four gain vectors before scoring the held-out topics.
    base, ids = replay(test)
    base2, ids2 = replay(test, torch.ones(len(test), 10))
    if not torch.equal(ids, ids2):
        raise ValueError("unit vector changed predictions")
    shared = evaluate([choices[3]] * 3, test)
    experts = torch.stack([evaluate([v] * 3, test) for v in choices[:3]], 1)
    labelled = evaluate(choices[:3], test)
    routed = replay(test, torch.tensor(choices[:3])[predicted[test]])[0]
    if not torch.equal(routed, experts[torch.arange(len(test)), predicted[test]]):
        raise ValueError("routed scores inconsistent")
    old = torch.tensor([rows[i]["old"] for i in test])
    records = []
    for j, i in enumerate(test.tolist()):
        rec = {k: rows[i][k] for k in ("id", "start", "domain", "group")}
        rec.update(
            route=NAMES[predicted[i]],
            base=base[j].item(),
            shared=shared[j].item(),
            labelled=labelled[j].item(),
            routed=routed[j].item(),
            experts=experts[j].tolist(),
            length=len(rows[i]["gold"]),
            identity_draft=ids[j].tolist(),
        )
        records.append(rec)

    def dump(tables):
        return {
            name: [
                {"gains": list(v), "score": score[0], "first": score[1]}
                for v, score in t.items()
            ]
            for name, t in zip((*NAMES, "shared"), tables, strict=True)
        }

    result = {
        "target": TARGET,
        "draft": DRAFT,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "settings": vars(args),
        "choices": dict(zip((*NAMES, "shared"), choices, strict=True)),
        "router": affine,
        "test_router_accuracy": float((predicted[test] == labels[test]).float().mean()),
        "test": records,
        "old_agreement": float((old == ids).float().mean()),
        "identity_ok": torch.equal(base, base2),
        "search": dump(trials),
        "train": dump(ranked),
        "dev": dump(validation),
    }
    Path("moe-result.json").write_text(json.dumps(result, allow_nan=False))
    print("test", *[fitness(r) for r in [base, shared, labelled, routed]], flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data.gz")
    p.add_argument("--cache", default="/content/muse-int4")
    p.add_argument("--context-cache")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--prefill", type=int, default=96)
    p.add_argument("--samples", type=int, default=192)
    p.add_argument("--rounds", type=int, default=32)
    p.add_argument("--seed", type=int, default=37)
    args = p.parse_args()
    torch.set_num_threads(2)
    rows = read_rows(args.data)
    model = Engine([Path(args.cache) / f for f in FILES])
    cache = Path(args.context_cache) if args.context_cache else None
    signature = hashlib.sha256(
        Path(args.data).read_bytes()
        + str(
            (
                TARGET,
                DRAFT,
                args.prefill,
                torch.__version__,
                torch.cuda.get_device_name(),
            )
        ).encode()
    ).hexdigest()
    if cache and cache.exists():
        saved = torch.load(cache, map_location="cpu", weights_only=True)
        if saved["signature"] != signature:
            raise ValueError("incompatible context cache")
        ctx, left = saved["ctx"], saved["left"].cuda()
        model.packed = {}
        model.legacy = torch.cuda.get_device_capability()[0] < 8
        for k in model.w:
            if k.startswith("layers.") and k.endswith((".weight", ".base_kernel")):
                model.w[k] = model.w[k].cuda()
    else:
        model.prepare()
        ctx, left = capture(model, rows, args.prefill)
        if cache:
            tmp = cache.with_suffix(".part")
            torch.save({"signature": signature, "ctx": ctx, "left": left.cpu()}, tmp)
            tmp.replace(cache)
    model.convert(rows)
    print("ready", tuple(ctx.shape), flush=True)
    run(model, rows, ctx, left, args)


if __name__ == "__main__":
    main()
