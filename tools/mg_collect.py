"""Batched greedy Muse trace collection on CUDA GPUs."""

import argparse
import base64
import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

if __package__:
    from .mg_colab import BF, DRAFT, FILES, LM, TARGET, Probe, fetch, matches, rms
    from .mg_inputs import prompts
else:
    from mg_colab import BF, DRAFT, FILES, LM, TARGET, Probe, fetch, matches, rms
    from mg_inputs import prompts


def rotate_batch(x, positions, theta, scale):
    x = rms(x, scale)
    if not theta:
        return x.to(BF)
    a, b = x.chunk(2, -1)
    freq = theta ** (-torch.arange(64, device=x.device).float() / 64)
    angle = positions[:, None, :, None] * freq
    c, s = angle.cos(), angle.sin()
    return torch.cat((a * c - b * s, b * c + a * s), -1).to(BF)


def attend(q, k, v, mask):
    if q.is_cuda and torch.cuda.get_device_capability()[0] < 8:
        q, k, v = q.float(), k.float(), v.float()
    return (
        F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        .transpose(1, 2)
        .flatten(2)
        .to(BF)
    )


def heads(x):
    return x.unflatten(-1, (-1, 128)).transpose(1, 2)


class Batch(Probe):
    def linear(self, x, name):
        if name in self.cache:
            return F.linear(x, self.cache[name])
        if __package__:
            from .mg_unpack import expand
        else:
            from mg_unpack import expand
        packed, offset, scale = self.packed[name]

        def run(start, end):
            weight = expand(*(v[start:end].cuda() for v in (packed, offset, scale)))
            if self.legacy:
                return F.linear(x.half(), weight.half()).to(BF)
            return F.linear(x, weight)

        if name == "lm_head":
            return torch.cat(
                [run(i, i + 16384) for i in range(0, len(packed), 16384)], -1
            )
        return run(0, len(packed))

    def prepare(self):
        self.packed = {}
        self.legacy = torch.cuda.get_device_capability()[0] < 8
        free = torch.cuda.mem_get_info()[0] / 2**30
        for key in sorted(self.w, key=lambda k: not k.startswith("lm_head")):
            if key.endswith(".weight_packed"):
                name = key.removesuffix(".weight_packed")
                if free < 70:
                    tensors = tuple(
                        self.w[name + ".weight_" + part]
                        for part in ("packed", "offset", "scale")
                    )
                    if (
                        name.startswith(LM + "layers.") or name == "lm_head"
                    ) and torch.cuda.memory_allocated() / 2**30 < free - 4.8:
                        tensors = tuple(x.cuda() for x in tensors)
                    self.packed[name] = tensors
                    continue
                n, m = self.w[key].shape
                dst = torch.empty((n, 2 * m), device="cuda", dtype=BF)
                for i in range(0, n, 4096):
                    dst[i : i + 4096] = self.matrix(name, slice(i, i + 4096))
                self.cache[name] = dst
            elif key.endswith((".weight", ".base_kernel")):
                self.w[key] = self.w[key].cuda()
        print("weights GiB", torch.cuda.memory_allocated() / 2**30, flush=True)

    def embeddings(self, ids):
        if LM + "embed_tokens" in self.cache:
            return rms(F.embedding(ids, self.cache[LM + "embed_tokens"])).to(BF)
        return self.embed(ids.flatten().cpu()).view(*ids.shape, -1)

    def step(self, ids, kv, start, left):
        _b, t = ids.shape
        x = self.embeddings(ids)
        end = start + t
        cols = torch.arange(end, device=ids.device)
        pos = cols[start:][None, :] - left[:, None]
        mask = (cols[None, :] >= left[:, None])[:, None, None, :]
        if t > 1:
            mask = mask & (cols[None, :] <= cols[start:, None])
        taps = []
        for i in range(52):
            p = LM + f"layers.{i}."
            a = p + "self_attn."
            theta = 500000 if i % 4 != 3 else 0
            y = rms(x, 1 + self.weight(p + "input_layernorm")).to(BF)
            q = rotate_batch(heads(self.linear(y, a + "q_proj")), pos, theta, 3.87)
            k = rotate_batch(heads(self.linear(y, a + "k_proj")), pos, theta, 1.0)
            v = heads(self.linear(y, a + "v_proj"))
            kc, vc = kv[i].unbind(0)
            kc[:, :, start:end].copy_(k)
            vc[:, :, start:end].copy_(v)
            h = attend(q, kc[:, :, :end], vc[:, :, :end], mask)
            gate = self.linear(y, a + "gate_proj").float().sigmoid()
            h = self.linear((gate * h).to(BF), a + "o_proj")
            x = (x + rms(h, 1 + self.weight(p + "post_attention_layernorm"), 1e-8)).to(
                BF
            )
            y = rms(x, 1 + self.weight(p + "pre_feedforward_layernorm")).to(BF)
            x = (
                x
                + rms(
                    self.mlp(y, p),
                    1 + self.weight(p + "post_feedforward_layernorm"),
                    1e-8,
                )
            ).to(BF)
            if i in (1, 13, 25, 37, 49):
                taps.append(x)
        h = rms(x[:, -1], self.weight(LM + "norm")).to(BF)
        logits = self.linear(h, "lm_head").float()
        ctx = rms(
            self.linear(torch.cat(taps, -1), "fc"), self.weight("hidden_norm")
        ).to(BF)
        return logits, ctx

    def block(self, ctx, anchor, left, gains=None):
        b, t, _ = ctx.shape
        ids = anchor[:, None].expand(-1, 16).clone()
        ids[:, 1:] = 201818
        x = self.embeddings(ids)
        pos = torch.arange(t + 16, device=ctx.device)[None, :] - left[:, None]
        mask = (pos >= 0)[:, None, None, :]
        for j in range(10):
            p = f"layers.{j // 2}."
            attn = j % 2 == 0
            prefix = p + ("attention_conv." if attn else "mlp_conv.")
            y = rms(
                x,
                self.weight(
                    p + ("input_layernorm" if attn else "post_attention_layernorm")
                ),
            ).to(BF)
            dyn = F.linear(
                y.float(), self.w[prefix + "kernel_projection.weight"].float()
            ).to(BF)
            base = self.w[prefix + "base_kernel"].float().reshape(4, -1)
            kernels = base + dyn.float().view(b, 16, 4, -1).repeat_interleave(16, -1)

            def conv(z, idx, kernels=kernels):
                prev = F.pad(z[:, :-1], (0, 0, 1, 0))
                return (z * kernels[:, :, idx] + prev * kernels[:, :, idx + 1]).to(BF)

            z = conv(y, 0)
            if attn:
                a = p + "self_attn."
                kv = torch.cat((ctx, z), 1)
                q = rotate_batch(
                    heads(self.linear(z, a + "q_proj")),
                    pos[:, t:],
                    500000,
                    self.weight(a + "q_norm"),
                )
                k = rotate_batch(
                    heads(self.linear(kv, a + "k_proj")),
                    pos,
                    500000,
                    self.weight(a + "k_norm"),
                )
                v = heads(self.linear(kv, a + "v_proj"))
                z = self.linear(attend(q, k, v, mask), a + "o_proj")
            else:
                z = self.mlp(z, p)
            residual = conv(z, 2).float()
            if gains is not None:
                residual = residual * gains[..., j, None, None]
            x = (x.float() + residual).to(BF)
        return rms(x[:, 1:], self.weight("norm")).to(BF)


def stats(logits, gold=None, first=None):
    if first is None:
        first = logits.argmax(-1, keepdim=True)
    rest = logits.scatter(-1, first, -torch.inf).topk(4, dim=-1).indices
    ids = torch.cat((first, rest), -1)
    vals = logits.gather(-1, ids)
    norm = logits.logsumexp(-1, keepdim=True)
    logp = vals - norm
    if gold is not None:
        ref = logits.gather(-1, gold[..., None])
        rank = (logits > ref).sum(-1, keepdim=True) + 1
        logp = torch.cat((logp, ref - norm, rank.float()), -1)
    return ids, logp


def trim(ids):
    return next((i + 1 for i, x in enumerate(ids) if x in (200001, 200008)), len(ids))


def rounded(values):
    return [round(x, 5) for x in values]


def collect(model, tok, rows, steps, check=False):
    src = [
        [200000] + tok.encode(r["prompt"], add_special_tokens=False).ids for r in rows
    ]
    b = len(src)
    width = max(map(len, src))
    left = torch.tensor([width - len(x) for x in src], device="cuda")
    ids = torch.tensor([[200018] * (width - len(x)) + x for x in src], device="cuda")
    kv = torch.empty((52, 2, b, 2, width + steps, 128), device="cuda", dtype=BF)
    ts = []
    contexts = []
    for i in range(steps):
        logits, ctx = model.step(ids, kv, 0 if i == 0 else width + i - 1, left)
        ids = logits.argmax(-1, keepdim=True)
        contexts.append(ctx)
        if check and i % 4 == 0:
            print("step", i, flush=True)
        ts.append(
            stats(20 * torch.tanh(logits * (0.19611613513818404 / 20)), first=ids)
        )
    del kv
    target_ids = torch.stack([item[0] for item in ts], 1)
    target_lp = torch.stack([item[1] for item in ts], 1)
    # Use pre-softcap greedy IDs even when the softcap creates ties.
    ctx = torch.cat(contexts, 1)
    traces = []
    for i in range(0, steps, 16):
        prefix = ctx[:, : width + i]
        out = model.block(prefix, target_ids[:, i, 0], left)
        values = []
        for j in range(0, b, 4):
            logits = model.linear(out[j : j + 4], "lm_head").float()
            values.append(stats(logits, target_ids[j : j + 4, i + 1 : i + 16, 0]))
        top = torch.cat([v[0] for v in values])
        score = torch.cat([v[1] for v in values])
        if check and i == 0:
            anchor, taps = model.target(src[0])
            expected, _ = model.target(src[0] + [anchor])
            context = rms(model.linear(taps, "fc"), model.weight("hidden_norm")).to(BF)
            ref = model.draft(context, anchor, [1.0] * 10).argmax(-1)
            print(
                "reference",
                anchor,
                expected,
                "batch",
                target_ids[0, :2, 0].tolist(),
                "draft agreement",
                int((ref == top[0, :, 0]).sum()),
                flush=True,
            )
            if anchor != target_ids[0, 0, 0] or expected != target_ids[0, 1, 0]:
                raise ValueError("first two target tokens disagree")
        # Pre-anchor representation, compact enough to export for routing.
        feature = prefix[:, -1].float().view(b, 128, 52).mean(-1)
        traces.append((top.tolist(), score.tolist(), feature.tolist()))
    for j, row in enumerate(rows):
        target = target_ids[j, :, 0].tolist()
        n = trim(target)
        target = target[:n]
        blocks = []
        for idx, (top, score, feature) in enumerate(traces):
            start = 16 * idx
            gold = target[start + 1 : start + 16]
            if not gold:
                break
            draft = [x[0] for x in top[j]]
            blocks.append(
                {
                    "start": start,
                    "anchor": target[start],
                    "feature": rounded(feature[j]),
                    "context_bf16": base64.b64encode(
                        ctx[j, width + start - 1]
                        .cpu()
                        .view(torch.uint8)
                        .numpy()
                        .tobytes()
                    ).decode("ascii"),
                    "draft": draft,
                    "draft_text": tok.decode(draft, skip_special_tokens=False),
                    "top5": top[j],
                    "logp5": [rounded(x[:5]) for x in score[j]],
                    "gold_logp": rounded([x[5] for x in score[j][: len(gold)]]),
                    "gold_rank": [int(x[6]) for x in score[j][: len(gold)]],
                    "matches": matches(draft, gold),
                }
            )
        yield dict(
            **row,
            input_ids=src[j],
            target=target,
            text=tok.decode(target, skip_special_tokens=False),
            target_top5=target_ids[j, :n].tolist(),
            target_logp5=[rounded(x) for x in target_lp[j, :n].tolist()],
            blocks=blocks,
        )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--limit", type=int, default=2304)
    args = parser.parse_args()
    if args.steps % 16 or not 16 <= args.steps <= 512 or args.batch <= 0:
        parser.error(
            "steps must be a multiple of 16 in [16,512], batch must be positive"
        )
    start = time.monotonic()
    print(torch.cuda.get_device_name(), torch.__version__, TARGET, DRAFT, flush=True)
    with ThreadPoolExecutor(5) as pool:
        paths = list(pool.map(fetch, FILES))
    tok = Tokenizer.from_file(str(paths[1]))
    model = Batch(paths)
    model.prepare()
    data = prompts()[: args.limit]
    # Include a fixed control in the first batch.
    data.insert(
        0,
        {
            "domain": "control",
            "split": "control",
            "id": "control",
            "prompt": "The capital of France is",
        },
    )
    for i in range(0, len(data), args.batch):
        dest = Path(f"trace-{i:04}.jsonl.gz")
        with gzip.open(
            dest.with_suffix(".tmp"), "wt", encoding="utf-8", compresslevel=3
        ) as f:
            for row in collect(
                model, tok, data[i : i + args.batch], args.steps, i == 0
            ):
                f.write(
                    json.dumps(
                        row, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                    )
                    + "\n"
                )
        dest.with_suffix(".tmp").replace(dest)
        print(
            dest,
            round(time.monotonic() - start, 2),
            torch.cuda.max_memory_allocated() / 2**30,
            flush=True,
        )


if __name__ == "__main__":
    main()
