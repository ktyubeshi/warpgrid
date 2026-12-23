# Wave 17 — O projection on the M3 Ultra

After the [Wave 16](muse_glimmer_wave16.md) FP32 QKVG experiment, the
first attention output matched single-token decode on two selected rows.
The residual still differed. This experiment isolates the O projection by
holding its input constant, then changes only O in a full verification pass.

## Results

On the M3 Ultra, with INT4 weights and eight inputs, retaining FP32 weights
through the O matrix product reduced the number of different BF16 values.
The result still depends on accumulation and reduction order. Each entry
below covers 53,248 outputs of layer zero. GPU times are medians of 28
blocks of 16 calls with hot weights, including split reduction.

| Linear O path | Japanese µs | Changed | Story µs | Changed |
|---|---:|---:|---:|---:|
| Eight single rows | 101.88 | 0 | 100.62 | 0 |
| Multi-M | 95.86 | 0 | 96.03 | 0 |
| SG8, 4 splits | 41.25 | 14,942 | 41.30 | 16,406 |
| FP32, 4 splits | 49.39 | 19 | 49.41 | 26 |
| FP32, 8 splits | 49.50 | 16 | 49.57 | 28 |

With the same serial input history as Wave 16 and 8 splits for both
verification runs, the selected rows gave these layer-zero mismatch counts.

| Prompt | Wide FP32 operations | Post-attention | MLP input | SwiGLU | Final logits relative L2 |
|---|---|---:|---:|---:|---:|
| Japanese | QKVG | 1,162 | 1,252 | 12,669 | 0.001832 |
| Japanese | QKVG and O | 0 | 0 | 8,797 | 0.002037 |
| Story | QKVG | 697 | 701 | 11,778 | 0.001982 |
| Story | QKVG and O | 0 | 0 | 10,830 | 0.002053 |

The O change eliminated the residual difference on these two rows. Both
runs still had one difference in Q, zero after attention and the same
top token as the reference. The final relative error increased slightly
with FP32 O. Keep the stock application paths. This experiment does not
establish token parity across a request.

The independent linear replay also captured layers 25 and 51. The table
sums mismatches across all three layers, both prompts and all eight rows
against one-row GEMV. Q and gate here are isolated linear products on
the corresponding captured input, excluding their fused operations.

| Projection | Outputs | SG8 auto | FP32 auto | Multi-M |
|---|---:|---:|---:|---:|
| O | 319,488 | 118,810 | 172 | 0 |
| MLP down | 319,488 | 118,807 | 269 | 0 |
| Q | 196,608 | 62,455 | 100 | 0 |
| MLP gate | 958,464 | 242,589 | 487 | 0 |

## Reproduce

Starting from `5c4e3c9`, use the INT4 target and assistant and the two
k=7 inputs described in [Wave 15](muse_glimmer_wave15.md). Keep the local
token dumps out of Git. Run the following for each input in a fresh
directory on a quiet GPU.

```bash
make -j8 tools/mg_projection tools/mg_wave15 tools/mg_wave16_FP32.metallib
export WARPGRID_MG_OPT_PROFILE=m3_ultra WARPGRID_MG_ATTN_SPLIT_KV=decode
out=$(mktemp -d)
lib=tools/mg_projection_fp32.metallib
for layer in 0 25 51; do
  samples=0
  if [ "$layer" = 0 ]; then samples=28; fi
  tools/mg_projection "$MODEL" "$lib" "$layer" "$samples" < "$ROW" \
    > "$out/$layer.csv" 2> "$out/$layer.log"
done
MTL_SHADER_VALIDATION=1 tools/mg_projection "$MODEL" "$lib" 0 0 < "$ROW"
WARPGRID_MG_SG8_VERIFY=8 tools/mg_wave15 "$MODEL" "$DRAFT" \
  tools/mg_wave16_FP32.metallib < "$ROW" > "$out/q.csv"
WARPGRID_MG_SG8_VERIFY=8 tools/mg_wave15 "$MODEL" "$DRAFT" \
  tools/mg_wave16_FP32.metallib "$lib" < "$ROW" > "$out/qo.csv"
```

The projection tool prefills once and teacher-forces all subsequent tokens
one by one, including rejected drafts. It copies each activation before
the next operation overwrites it. It checks the full output against NaN
sentinels, checks a trailing guard and verifies the SG8 dispatch count.
The selected row is zero-based. Two warm-up blocks precede the measured
blocks. The log records `gpu_us,layer,op,m,variant,index,microseconds`.
Use the median of the last field grouped by layer, op, m and variant.
A sample count of zero runs only correctness checks. The library is
compiled separately with `MG_W17_FP32`. Neither standalone tool links
against the application's model object.
