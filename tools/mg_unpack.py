"""Transient BF16 weights for Muse fractional Q4 on smaller CUDA devices."""

import torch
import triton
import triton.language as tl


@triton.jit
def _unpack(packed, offset, scale, out, n: tl.constexpr):
    col = tl.program_id(0) * n + tl.arange(0, n)
    p = tl.load(packed + col // 2).to(tl.int32)
    q = (p >> ((col % 2) * 4)) & 15
    z = tl.load(offset + col // 256).to(tl.float32)
    s = tl.load(scale + col // 256).to(tl.float32)
    tl.store(out + col, (q.to(tl.float32) + z) * s)


def expand(packed, offset, scale):
    n, m = packed.shape
    size = n * 2 * m
    if size % 1024:
        raise ValueError("Q4 rows must fill whole tiles")
    out = torch.empty((n, 2 * m), device=packed.device, dtype=torch.bfloat16)
    _unpack[(size // 1024,)](packed, offset, scale, out, 1024)
    return out
