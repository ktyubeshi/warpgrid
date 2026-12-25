"""Short-context, text-only Muse INT4 reference probe for Colab."""

import argparse
import hashlib
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

REPO = "meta-models/Muse-Glimmer-1.5-30B-INT4"
TARGET = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"
DRAFT = "1966a87abdb368b106ae19d1382667ecf6d0b928"
FILES = {
    "model.safetensors": "65247c973f2469b9766c89d3792a57f58977aef0231b0509dab86810ba5d962e",
    "tokenizer.json": "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
    "model-00001-of-00004.safetensors": "86f1da0b23f94cb766313474d805bf10638b0e6fe5506bc3a3562404023b84c5",
    "model-00002-of-00004.safetensors": "2c2ada974242d0d6b67197770fcbe385422a58d6cd1aaa1277f98f2827b3d926",
    "model-00003-of-00004.safetensors": "f2e095e0014e501e72918e99f9c3dbd87198326778285f4b4df0ee9c051a0b03",
}
LM = "model.language_model."
BF = torch.bfloat16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def fetch(name):
    repo, rev = (
        (REPO + "-assistant", DRAFT) if name == "model.safetensors" else (REPO, TARGET)
    )
    path = Path(os.environ.get("MUSE_CACHE", "/content/muse-int4")) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == FILES[name]:
                return path
    digest = hashlib.sha256()
    with requests.get(
        f"https://huggingface.co/{repo}/resolve/{rev}/{name}",
        stream=True,
        timeout=(15, 60),
    ) as response:
        if response.status_code != 200:
            raise RuntimeError(f"{name}: HTTP {response.status_code}")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                for chunk in response.iter_content(4 << 20):
                    digest.update(chunk)
                    f.write(chunk)
                f.close()
                if digest.hexdigest() != FILES[name]:
                    raise ValueError(f"checksum mismatch: {name}")
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    print("verified", name, flush=True)
    return path


def project(x, weight):
    if x.is_cuda and torch.cuda.get_device_capability()[0] < 8:
        return F.linear(x.float(), weight.float()).to(BF)
    return F.linear(x, weight)


def unpack(p, offset, scale):
    q = torch.stack((p & 15, p >> 4), -1).reshape(len(p), -1, 256)
    return (
        ((q.float() + offset.float().unsqueeze(-1)) * scale.float().unsqueeze(-1))
        .flatten(1)
        .to(BF)
    )


def rms(x, weight=1.0, eps=1e-5):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight


def heads(x):
    return x.view(len(x), -1, 128).transpose(0, 1)


def rotate(x, start, theta):
    if not theta:
        return x.to(BF)
    freq = theta ** (-torch.arange(64, device=x.device).float() / 64)
    angle = torch.arange(start, start + x.size(1), device=x.device)[:, None] * freq
    a, b = x.chunk(2, -1)
    c, s = angle.cos(), angle.sin()
    return torch.cat((a * c - b * s, b * c + a * s), -1).to(BF)


class Probe:
    def __init__(self, paths):
        self.w = {}
        self.cache = {}
        for path in paths:
            if path.suffix == ".safetensors":
                with safe_open(str(path), framework="pt", device="cpu") as f:
                    self.w.update({k: f.get_tensor(k) for k in f.keys()})  # noqa: SIM118

    def weight(self, name):
        return self.w[name + ".weight"].to(DEVICE).float()

    def matrix(self, name, rows):
        return unpack(
            *(
                self.w[name + ".weight_" + suffix][rows].to(DEVICE)
                for suffix in ("packed", "offset", "scale")
            )
        )

    def linear(self, x, name):
        if name in self.cache:
            return project(x, self.cache[name])
        n = len(self.w[name + ".weight_packed"])
        return torch.cat(
            [
                project(x, self.matrix(name, slice(i, i + 4096)))
                for i in range(0, n, 4096)
            ],
            -1,
        )

    def embed(self, ids):
        return rms(self.matrix(LM + "embed_tokens", ids)).to(BF)

    def mlp(self, x, p):
        gate = self.linear(x, p + "mlp.gate_proj")
        up = self.linear(x, p + "mlp.up_proj")
        return self.linear((F.silu(gate.float()) * up).to(BF), p + "mlp.down_proj")

    def attention(self, x, p, theta, ctx=None):
        a = p + "self_attn."
        kv = x if ctx is None else torch.cat((ctx, x))
        q = heads(self.linear(x, a + "q_proj"))
        k = heads(self.linear(kv, a + "k_proj"))
        v = heads(self.linear(kv, a + "v_proj"))
        q = rotate(
            rms(q, 3.87 if ctx is None else self.weight(a + "q_norm")),
            len(kv) - len(x),
            theta,
        )
        k = rotate(rms(k, 1.0 if ctx is None else self.weight(a + "k_norm")), 0, theta)
        repeat = q.size(0) // k.size(0)
        out = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(repeat, 0),
            v.repeat_interleave(repeat, 0),
            is_causal=ctx is None,
        )
        out = out.transpose(0, 1).reshape(len(x), -1)
        if ctx is None:
            out = (out.float() * self.linear(x, a + "gate_proj").float().sigmoid()).to(
                BF
            )
        return self.linear(out, a + "o_proj")

    def target(self, ids):
        x = self.embed(ids)
        taps = []
        for i in range(52):
            p = LM + f"layers.{i}."

            def norm(y, name, eps=1e-5, p=p):
                return rms(y, 1 + self.weight(p + name + "_layernorm"), eps)

            y = self.attention(norm(x, "input").to(BF), p, 500000 if i % 4 != 3 else 0)
            x = (x + norm(y, "post_attention", 1e-8)).to(BF)
            y = self.mlp(norm(x, "pre_feedforward").to(BF), p)
            x = (x + norm(y, "post_feedforward", 1e-8)).to(BF)
            if i in (1, 13, 25, 37, 49):
                taps.append(x)
        final = rms(x[-1:], self.weight(LM + "norm")).to(BF)
        logits = self.linear(final, "lm_head")
        if not logits.isfinite().all():
            raise ValueError("nonfinite target")
        return logits.argmax(-1).item(), torch.cat(taps, -1)

    def draft(self, ctx, anchor, gains):
        x = self.embed([anchor] + [201818] * 15)
        for j, gain in enumerate(gains):
            p = f"layers.{j // 2}."
            attn = j % 2 == 0
            prefix = p + ("attention_conv." if attn else "mlp_conv.")
            y = rms(
                x,
                self.weight(
                    p + ("input_layernorm" if attn else "post_attention_layernorm")
                ),
            ).to(BF)
            dyn = project(y, self.w[prefix + "kernel_projection.weight"].to(DEVICE))
            base = self.w[prefix + "base_kernel"].to(DEVICE).float().reshape(4, -1)
            kernels = base + dyn.float().reshape(len(x), 4, -1).repeat_interleave(
                16, -1
            )

            def conv(z, index, kernels=kernels):
                prev = F.pad(z[:-1], (0, 0, 1, 0))
                return (z * kernels[:, index] + prev * kernels[:, index + 1]).to(BF)

            z = conv(y, 0)
            z = self.attention(z, p, 500000, ctx) if attn else self.mlp(z, p)
            x = (x.float() + gain * conv(z, 2).float()).to(BF)
        return self.linear(rms(x[1:], self.weight("norm")).to(BF), "lm_head").float()


def matches(proposals, gold):
    for i, (proposed, expected) in enumerate(zip(proposals, gold, strict=False)):
        if proposed != expected:
            return i
    return min(len(proposals), len(gold))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-k", type=int, choices=range(1, 16), default=1)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--prompt", action="append")
    parser.add_argument("--gains", default="1.02," + ",".join(["1"] * 9))
    args = parser.parse_args()
    gains = list(map(float, args.gains.split(",")))
    if len(gains) != 10 or not all(0.9 <= g <= 1.1 for g in gains):
        parser.error("expected ten gains in [0.9,1.1]")
    start = time.monotonic()
    gpu = torch.cuda.get_device_name() if DEVICE == "cuda" else "CPU"
    print(torch.__version__, gpu, flush=True)
    with ThreadPoolExecutor(5) as pool:
        paths = list(pool.map(fetch, FILES))
    tokenizer = Tokenizer.from_file(str(paths[1]))
    model = Probe(paths)
    # Cache the full text model on large accelerators, otherwise only replay weights.
    free = torch.cuda.mem_get_info()[0] / 2**30 if DEVICE == "cuda" else 0
    if free > 11:
        for key in model.w:
            if key.startswith("layers.") and key.endswith((".weight", ".base_kernel")):
                model.w[key] = model.w[key].to(DEVICE)
            if not key.endswith(".weight_packed"):
                continue
            if not key.startswith(("layers.", "lm_head.")) and (
                free < 70 or "embed_tokens" in key
            ):
                continue
            name = key.removesuffix(".weight_packed")
            n, half = model.w[key].shape
            matrix = torch.empty((n, half * 2), dtype=BF, device=DEVICE)
            for i in range(0, n, 4096):
                matrix[i : i + 4096] = model.matrix(name, slice(i, i + 4096))
            model.cache[name] = matrix
    for index, prompt in enumerate(args.prompt or ["The capital of France is"]):
        ids = [200000] + tokenizer.encode(prompt, add_special_tokens=False).ids
        if len(ids) > 512:
            parser.error("short prompts only")
        evaluate(model, args, tokenizer, ids, prompt, index, gains, gpu, start)


def evaluate(model, args, tokenizer, ids, prompt, index, candidate, gpu, start):
    capture_start = time.monotonic()
    anchor, taps = model.target(ids)
    print("anchor", anchor, flush=True)
    if anchor in (200001, 200008):
        raise ValueError("prompt immediately generated EOS")
    gold = []
    for _ in range(args.verify_k):
        token, _taps = model.target(ids + [anchor] + gold)
        gold.append(token)
        if token in (200001, 200008):
            break
    expected = gold[0]
    ctx = rms(model.linear(taps, "fc"), model.weight("hidden_norm")).to(BF)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    capture_seconds = time.monotonic() - capture_start
    base = model.draft(ctx, anchor, [1.0] * 10)
    if not base.isfinite().all():
        raise ValueError("nonfinite baseline")
    base_ids = base.argmax(-1).tolist()
    candidates = [candidate]
    if args.sweep:
        candidates = [
            [1.0] * i + [v] + [1.0] * (9 - i) for i in range(10) for v in (0.96, 1.04)
        ]
    for gains in candidates:
        trial_start = time.monotonic()
        trial = model.draft(ctx, anchor, gains)
        if not trial.isfinite().all():
            raise ValueError("nonfinite trial")
        trial_ids = trial.argmax(-1).tolist()
        trial_seconds = time.monotonic() - trial_start
        print(
            json.dumps(
                {
                    "target": TARGET,
                    "assistant": DRAFT,
                    "prompt": prompt,
                    "index": index,
                    "gpu": gpu,
                    "torch": torch.__version__,
                    "anchor": anchor,
                    "expected": expected,
                    "text": tokenizer.decode([anchor, expected]),
                    "gains": gains,
                    "WARPGRID_MG_DF2_GAINS": ",".join(f"{g:.6f}" for g in gains),
                    "baseline": base_ids,
                    "gold": gold,
                    "baseline_matches": matches(base_ids, gold),
                    "trial_matches": matches(trial_ids, gold),
                    "trial": trial_ids,
                    "baseline_logp": base[0].log_softmax(0)[expected].item(),
                    "trial_logp": trial[0].log_softmax(0)[expected].item(),
                    "max_delta": (trial - base).abs().max().item(),
                    "capture_seconds": capture_seconds,
                    "trial_seconds": trial_seconds,
                    "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "elapsed": time.monotonic() - start,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
