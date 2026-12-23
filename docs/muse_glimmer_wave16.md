# Wave 16 — Rounding in INT4 SG8 projections

Wave 15 isolated a width-dependent difference in the first Q projection.
This experiment measures whether restoring the precision of dequantized
weights brings the fast verification path closer to single-token decode.
The default application keeps its original BF16 tile and one matrix product.

## Method

Use the Japanese and story **k=7** rows from the [Wave 15 procedure](muse_glimmer_wave15.md).
The first layer's input is a function of the embedding and initial RMS
normalization alone. The probe computes them on the GPU for the anchor and
all seven drafts. Every output element of Q, K, V and gate is compared with
a separate one-row GEMV on the same token. The reference and candidate use
the same packed INT4 weights, scale and offset. Counts include rejected
drafts. These microbenchmarks say nothing about how many drafts are accepted.

* SG8 converts each dequantized weight to BF16 before multiplication.
* Residual stores a second BF16 tile for the difference between the
  dequantized weight and its BF16 rounding. It accumulates two matrix
  products separately in FP32 and adds them before split reduction.
* FP32 widens the BF16 activation exactly and retains FP32 weights in the
  shared tile. The matrix accumulation order still differs from GEMV.
* Multi-M uses the existing multi-row vector kernels as an accuracy control.

The standalone libraries use distinct entry points. The runner checks
the SG8 and fused reduction counters. An untimed correctness pass and
eight warm-up calls precede 24 measured blocks per variant. A block
contains 32 repeated hot-weight dispatches in one command buffer.
The reported GPU time per projection includes the fused split reduction,
excluding setup, readback, embedding and normalization. Each variant
occupies every position three times. Do not use shader validation timings.

## Run

On a Mac with the Metal compiler, start with a clean environment and a
local INT4 target. Keep token data in a private directory outside Git.

```bash
make -j8 warpgrid tools/mg_wave15 tools/mg_wave16
export WARPGRID_MG_OPT_PROFILE=m3_ultra
out=$(mktemp -d)
tools/mg_wave16 "$MODEL" tools/mg_wave16_RESIDUAL.metallib \
  tools/mg_wave16_FP32.metallib < "$ROW" > "$out/metrics.csv"
python3 tools/mg_wave16.py "$out/metrics.csv"
WARPGRID_MG_SG8_VERIFY=8 tools/mg_wave15 "$MODEL" "$DRAFT" \
  < "$ROW" > "$out/base.csv"
WARPGRID_MG_SG8_VERIFY=8 tools/mg_wave15 "$MODEL" "$DRAFT" \
  tools/mg_wave16_FP32.metallib < "$ROW" > "$out/fp32.csv"
bash tools/mg_wave16_cli.sh "$out/cli"
```

ROW names the Wave 15 input file. The two layer probes rebuild history
one token at a time. The optional library is installed only for the wide
pass. All 52 target QKVG dispatches must use SG8. The separate Metal 4
CLI build links the FP32 shader under the ordinary QKVG name and retains
the common kernels. Use it only for this INT4 diagnostic. Compare
`./warpgrid` and `"$out/cli/warpgrid-fp32"` with identical flags,
including --draft-k 7, --bench-tokens 128, --max-slots 1, --max-chunk 2048,
--max-seq-len 65536, --bench-dump-tokens-dir and --bench-jsonl. Use
distinct output paths. Test both with WARPGRID_MG_SG8_VERIFY unset and with
WARPGRID_MG_SG8_VERIFY=8. The latter affects other SG8 operations too,
so make comparisons within each setting. Check token IDs against plain
greedy and inspect light_qkvg_sg8_calls before interpreting timings.

## Results on M3 Ultra

INT4, D=6656, 8 rows, 69,632 BF16 output elements per case. Entries
are median GPU microseconds and unequal element counts.

| Variant | Japanese µs | Unequal | Story µs | Unequal |
|---|---:|---:|---:|---:|
| SG8, auto (4) | 79.97 | 13,837 | 80.12 | 17,838 |
| BF16 residual, 4 | 128.97 | 64 | 129.41 | 93 |
| FP32, 1 | 128.33 | 30 | 128.54 | 41 |
| FP32, 2 | 123.80 | 27 | 123.62 | 38 |
| FP32, 4 | 100.63 | 19 | 100.77 | 21 |
| FP32, 8 | 95.07 | 15 | 94.89 | 16 |
| SG8, 8 | 80.29 | 13,834 | 80.05 | 17,838 |
| Multi-M | 210.25 | 0 | 210.22 | 0 |

The best FP32 variant cut the Japanese anchor Q mismatches from 1119
to 1 out of 4096. On a fixed single-token history, the 52-layer Japanese
argmax at position 197 returned to 1169 from 16568. The relative L2
error in logits fell from 0.00194239 to 0.00183150. Already at layer 0
the attention output matched while the post-attention residual differed
in 1162 elements. Other projections still use their original arithmetic.

The full 128-token DF2 runs compare against the saved plain IDs from
Wave 15 with identical prompt IDs. Both binaries used k=7. Values are
the first differing generated token (one-based) and decode milliseconds
for 127 tokens after the initial token. Each condition ran once.

| Input | SG8 splits | Stock | FP32 QKVG |
|---|---|---|---|
| Japanese | auto | 35 / 2737 | 38 / 2769 |
| Story | auto | 23 / 2729 | 111 / 2764 |
| Japanese | 8 | 38 / 2706 | 38 / 2748 |
| Story | 8 | 111 / 2702 | 23 / 2700 |

**Decision.** Keep both experiments offline. The 8-split FP32 projection
cost about 19% more GPU time than stock auto and did not achieve exact
projection parity. No complete sequence matched and the split override
reversed the story result. These two inputs cannot establish a throughput
improvement or a rate of agreement. Next isolate the output projection
after attention using identical saved activations and check its timing
and numerical contribution separately.
