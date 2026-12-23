# Fixed-history O projection and residual replay

This standalone diagnostic complements [Wave 15](muse_glimmer_wave15.md),
[Wave 16](muse_glimmer_wave16.md) and [the original O benchmark](muse_glimmer_wave17.md).
Their CLIs and output formats stay unchanged. The new target compiles its
own copy of the model with capture hooks. It uses the existing Metal
kernels and the same INT4 group-256 packed weights, scales and offsets in
all comparisons. No assistant model is needed.

## Prepare a private window

Use a verified plain benchmark JSON containing prompt and generated IDs
with their SHA-256 digests. `ROW` is an existing private Wave 15 anchor
and `MODEL` is the INT4 target. Start in a clean environment.

```bash
make -j8 tools/mg_wave17_o
tools/mg_wave17_o --self-test
python3 -B -m unittest discover -s bench/tests -p test_mg_wave17_rows.py
out=$(mktemp -d)
python3 tools/mg_wave17_rows.py "$PLAIN" --wave15-row "$ROW" \
  --widths 1 3 4 8 16 --out "$out/rows" > "$out/windows.jsonl"
```

The script checks the original prefix through the selected input. It
replaces any following drafts with plain IDs, continuing on the same
history even after an argmax flip. It keeps the selected row when possible
and moves the window earlier near the end of the dump. Each row must have
a known next token in the plain dump. Input files are private, written once
outside the source tree. The metadata records positions and hashes only.

Use `--at-input 197` or `--generated 35` instead of `--wave15-row` for
the Japanese 164-token prompt. Absolute input 197 predicts absolute
output 198, generated token 35. For the 155-token Story prompt, input 176
predicts token 23. These alternatives request row zero. The Wave 15
anchor recovers the original row, including row one for the Story K=7
example. Feed the original unmodified `ROW` directly to reproduce older
draft-containing histories. Those rows after the selected input need not
match the new plain windows.

## Replay

```bash
export WARPGRID_MG_OPT_PROFILE=m3_ultra WARPGRID_MG_W8_ROUTE=off
unset WARPGRID_MG_ATTN_SPLIT_KV WARPGRID_MG_LINEAR_MULTI_M_MAX WARPGRID_MG_SG8_VERIFY
lib=tools/mg_projection_fp32.metallib
for m in 1 3 4 8 16; do
  tools/mg_wave17_o "$MODEL" "$lib" 0 3 < "$out/rows/m$m.row" > "$out/m$m.csv"
done
tools/mg_wave17_o "$MODEL" "$lib" all 1 < "$out/rows/m8.row" > "$out/layers.csv"
WARPGRID_MG_ATTN_SPLIT_KV=decode tools/mg_wave17_o "$MODEL" "$lib" 0,25,51 3 \
  --full-fp32-o < "$out/rows/m8.row" > "$out/decode8.csv"
```

Use layer zero first, then `all` to locate where discrepancies grow and
a comma list for targeted reruns. The sample count defaults to three.
Each branch rebuilds the same prefill and serial prefix before replaying
the window. The one-row baseline runs M sequential all-logit commands.
The wide branch runs one all-logit command. The selected token and all
other rows use teacher forcing. Keep separate free-generation dumps for
exact ID comparisons and for identifying regressions between builds.

The tool requires the stock M3 Ultra INT4 profile, SG8 auto, Multi-M
limit three, V2 threshold nine, no prepack and a materialized BF16 O.
The optional three-row projections are identified by their bound PSO.
The tool checks actual PSOs, dispatch counts and split counts.

| Rows | Stock O | Extra isolated O controls |
|---|---|---|
| 1 | T1 GEMV | serial consistency |
| 2–3 | Multi-M or enabled three-row O | serial consistency |
| 4–8 | SG8 | Multi-M, one split, FP32 tile |
| 16 | V2 SG16 | fused reduction when available |

The 3/4/8/16 widths correspond to K=2/3/7/15. Use the decode-aligned
attention experiment only at M=2–8. M=16 rejects decode alignment and
requires actual SG16 O and LM pipelines. It never indexes a 16-row
Multi-M table or applies the SG8 FP32 control.

## Reading the CSV

* `full_t1` is the serial reference. `full_stock` uses ordinary width
  dispatch. Optional `--full-fp32-o` runs one more full branch at M=4–8,
  switching only O at every layer, then restoring the stock PSO before
  the MLP. Its logits are compared with both full references.
* Full branches record attention and incoming residual, O, the updated
  BF16 residual (`post_attention`) and the following centered RMS output
  (`mlp_input`). `attention` and `kv_splits` identify the actual attention
  plan for that row, including split-boundary subspans. `o_pso`,
  `o_splits`, `o_calls` and `lm_pso` refer to the test branch.
* Each isolated trial reuses the serial attention output and residual
  captured once per layer. `serial` must exactly reproduce all three
  serial stages. `stock` uses the real wide O dispatcher. Other trials
  include comparisons to both the serial and isolated stock references.
  A matching attention and residual input in the full branches should
  make the isolated stock and full stock comparisons agree.
* `separate_norm` separates post-normalization with residual add from
  the next RMS kernel. Compare it with `separate_add_bf16`, which first
  materializes the normalized O branch in BF16, then adds the residual.
  It uses only the residual write from the existing DF2 add kernel and
  recomputes the centered next norm from that BF16 sum. The discarded
  DF2 norm adds work. These controls also use the standalone RMS
  reduction implementation. `fused_reduce` fuses split reduction into
  the normalizing epilogue. That kernel has no materialized O, so those
  rows contain only the residual and next norm.
* `sg8_fp32` keeps the dequantized weight in FP32 through the tile.
  Both SG8 variants already accumulate in FP32. `sg8_one_split` changes
  only the split count. `multi` changes only the isolated O dispatch.
* `changed` counts unequal bits per element, including signed zero.
  `first_changed` marks the earliest differing row for that stage and
  comparison. `l2_error` is the relative L2 error with absolute L2 for
  a zero reference. Nonfinite values invalidate the metrics and cause
  a failing exit, as does a serial replay mismatch.
* Logits use layer -1. Top-two values are scores. Equal maxima choose the
  lowest index. `first_flip` marks the earliest argmax difference in this
  window for each comparison. Zero-based `input_pos` predicts zero-based
  `prediction_pos`. `generated_1` counts from the first generated token.
  A matching window does not establish lossless generation.
* Full `gpu_us` covers the window including capture copies, summed over
  serial commands where applicable. Isolated timings give the median
  command time after one correctness pass, including residual reset,
  projection, split reduction and epilogue. Readback is separate.
  Timings repeat across rows and stages. Do not sum them or compare
  them to uninstrumented end-to-end throughput.
