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

## Upstream controls and full-model replay

The follow-up [upstream integration report](muse_glimmer_wave17_upstream.md)
tracks separate A/B/C builds, optional D experiments, rollback, model
identities, effective DF2 widths, KV memory and API tests. This checkout
also contains later local work. Keep its results separate from the C
fixes and the isolated D candidates.

The second replay tool, `mg_wave17_o`, freezes the actual attention
output and residual in each selected layer. It runs identical rows
through the O pipelines and separately evaluates full-model logits.
The per-layer comparisons have a common input. Substituting one layer's
output after another would answer a different question.

In both B and C, reproduce the original Wave 16 diagnostic with the same
private Wave 15 input. Use each build's own libraries.

```sh
make -j8 warpgrid tools/mg_wave15 tools/mg_wave16
export WARPGRID_MG_OPT_PROFILE=m3_ultra WARPGRID_MG_W8_ROUTE=off
out=$(mktemp -d)
tools/mg_wave16 "$MODEL" tools/mg_wave16_RESIDUAL.metallib \
  tools/mg_wave16_FP32.metallib < "$ROW" > "$out/residual.csv"
python3 -B tools/mg_wave16.py "$out/residual.csv"
```

All eight QKVG configurations on the two selected inputs reproduced the
same split counts and errors in B and C. In this checkout, use an
externally stored greedy dump (`PLAIN`), a matching verified Wave 15
input (`ROW`) and the recorded Wave 14 off-route trace (`SHADOW`).
The builders verify the input hashes and the selected position. Keep
both generated files and the output CSVs private.

```sh
make -j8 tools/mg_wave17_o
tools/mg_wave17_o --self-test
python3 -B tools/mg_wave17_rows.py "$PLAIN" --wave15-row "$ROW" \
  --widths 1 3 4 8 16 --out "$out/rows"
for m in 3 4 8 16; do
  tools/mg_wave17_o "$MODEL" tools/mg_projection_fp32.metallib all 3 \
    < "$out/rows/m$m.row" > "$out/o-$m.csv"
done
tools/mg_wave17_o "$MODEL" tools/mg_projection_fp32.metallib all 3 \
  --full-fp32-o < "$out/rows/m8.row" > "$out/o-8-fp32.csv"
python3 -B tools/mg_wave17_history.py "$PLAIN" "$SHADOW" --out "$out/replay.history"
tools/mg_wave17_o --history-check < "$out/replay.history"
tools/mg_wave17_o --history "$MODEL" < "$out/replay.history" > "$out/history.csv"
```

The absolute input indices are 197 (Japanese) and 176 (Story), both
zero-based. They predict generated tokens 35 and 23 respectively, counted
from one. The following INT4 observations use scalar history. The O,
residual and norm columns count differing BF16 elements out of 6656 in
layer 0. The final column uses logits from the full model at that row.

| Input | Rows | O / splits | O | Residual | Norm | Relative L2 | Top-1 flip |
|---|---:|---|---:|---:|---:|---:|---|
| Japanese | 3 | Multi-M / 1 | 0 | 0 | 0 | 0 | no |
| Japanese | 4 or 8 | SG8 / 4 | 1903 | 1162 | 1252 | 0.002080 | yes |
| Japanese | 16 | SG16 / 3 | 1904 | 1161 | 1251 | 0.002051 | yes |
| Story | 3 | Multi-M / 1 | 0 | 0 | 0 | 0 | no |
| Story | 4 or 8 | SG8 / 4 | 1564 | 697 | 701 | 0.002023 | no |
| Story | 16 | SG16 / 3 | 1564 | 697 | 701 | 0.001947 | no |

With eight rows, Multi-M matched all 52 frozen residuals on both inputs.
The alternate FP32 path matched 38/52 on Japanese and 35/52 on Story.
The production SG8 matched 0/52 on each. At layer 0 the isolated Japanese
GPU medians from three samples were 59.0 µs (SG8), 66.2 µs (alternate
FP32) and 114.7 µs (Multi-M). The production reduction already accumulates
in FP32. Weight expansion and grouping also matter. Replacing O alone with
the FP32 diagnostic did not restore the Japanese decision. The controls
do not establish end-to-end equivalence.

The history mode replays each prior block with its original proposed
and discarded rows. Compare serial history, serial writes including rejected
rows and the original batched verification history. A materialized logit
margin is informative only when its argmax agrees with the actual greedy
selection. The tool replays the target without loading the assistant.

## Three divergent positions

The signed margin is the score for the plain token minus the score for
the alternative in the original trace. Positive values favor plain
decode. Generation positions are one-based. The two middle columns
change only the current call or only the earlier calls.

| Case | Position | All scalar | Current wide | History wide | Both wide |
|---|---:|---:|---:|---:|---:|
| Japanese K=7 | 35 | +0.02069 | −0.00761 | +0.01108 | −0.00951 |
| Story K=7 | 23 | +0.04111 | +0.02995 | −0.00682 | −0.00920 |
| Story K=2 | 111 | +0.02065 | −0.05555 | −0.05938 | −0.05666 |

The Japanese choice changes in the current call. On Story K=7 the
earlier calls alone change the choice. Replacing only the current
O projection cannot repair that history. In a control, performing
scalar writes for rejected rows before overwriting them matched the
scalar result without those writes on all 202,048 logits in each case.

With `WARPGRID_MG_ATTN_SPLIT_KV=decode`, the K=2 case agreed with scalar
execution across the three comparisons. K=7 still diverged. Adding
`WARPGRID_MG_LINEAR_MULTI_M_MAX=8` at K=7 restored bitwise agreement
on all 202,048 logits at both selected positions across the comparisons.
These results are conditional on the recorded history. For a wider
K=2 comparison including all rows, see [Wave 31](muse_glimmer_wave31.md).
Independent free generation and server timings are still required to
qualify any configuration.

## Attribution in free generation

Use `--control` once per configured width to identify **new** changes
relative to a matching control while retaining the plain reference.
Each trial keeps the actual proposal and verify-row histograms. Only
complete plain-matching runs qualify for speedups. The optional
`speedup_ci95` interval uses 10000 bootstrap samples of at least ten
process pairs. A repeated generation inside the same process contributes
to its median, never to the independent pair count. In the chained DF2
route the reported verification wall time also covers drafting. A zero
draft field cannot establish a zero-cost draft.

```sh
python3 -B tools/mg_parity_screen.py --binary "$C/warpgrid" \
  --model "$MODEL" --assistant "$DRAFT" --quant-format int4 \
  --cases ja story copy --variants b7:7 c7:7 c15:15 d7:7 d15:15 \
  --binary-for b7="$B/warpgrid" --binary-for d7="$D/warpgrid" \
  --binary-for d15="$D/warpgrid" --control c7 --control c15 \
  --tokens 128 --pairs 1 --warmup 0 --out "$out/screen"
```

The directory variables B, C and D in this command refer to the three
separate build roots. Compare the corresponding regular servers for
time to first visible content. A CLI prefill timer does not measure
network, reasoning or parser delay.
