# Short INT4 prefill on M3 Ultra

This opt-in experiment changes the threadgroup grid for the target Gate,
Up with SwiGLU and Down projections. The two new entry points reuse the
existing Metal 4 BF16 matrix multiplication templates. INT4 expansion,
BF16 rounding of Gate, the FP32 Up epilogue and the order of K inputs stay
the same. The backend may choose different instructions for a different
tile shape. Verify output equivalence separately for each deployment.

| `WARPGRID_MG_MLP_PANELS` | Eligible rows per chunk | Dispatch |
|---|---|---|
| unset or `off` | none | Original adaptive schedule |
| `narrow` | 512, 768, 1024 | Three 128×32 grids with four SIMD groups each |
| `joined` | 449–511, 577–639 | Original 128×64 Gate and Up, 128×32 Down, one grid per projection including the remainder |
| `auto` | union of the two schedules | Select by chunk width |

For a 610-row chunk, the normal path projects four full 128-row tiles
then the last 98 rows in another launch per projection. The joined path
uses five tiles in one launch. Down has 208 independent column tiles per
row tile instead of 104. These projections keep separate commands and
the same dequantization scratch buffer.

The route requires a physical M3 Ultra, the `m3_ultra` profile, one slot,
Metal 4 adaptive prefill, 52 layers and packed INT4 MLP weights with
hidden size 6656 and intermediate size 19968. Active prepacking, resident
BF16 weights, Wave 9 or Wave 10 overrides and unavailable PSOs keep the
normal path. Unsupported settings and shapes fall back. The 2048-row
path, target attention, LM head, DF2 context and draft kernels stay on
their normal routes. Long prompts can have an eligible final chunk.

## Verification

```bash
make -j8 warpgrid tests/test_host tests/test_metal_kernels
tests/test_host --filter muse_glimmer_mlp_panels
tests/test_metal_kernels muse_glimmer_metal_e18_int4_w4a16
MTL_SHADER_VALIDATION=1 tests/test_metal_kernels muse_glimmer_metal_mlp_panels
```

The Metal test uses the production K dimensions with a reduced number of
output channels. It compares all BF16 bits and checks guarded outputs and
nonfinite values. Run timed comparisons separately in a clean environment.

```bash
out=$(mktemp -d)
export WARPGRID_MG_OPT_PROFILE=m3_ultra WARPGRID_MG_W8_ROUTE=off
for m in 512 610 768 1024 2048; do
  i=0
  for mode in off auto auto off; do
    i=$((i+1))
    WARPGRID_MG_MLP_PANELS="$mode" ./warpgrid --model "$MODEL" \
      --max-slots 1 --max-seq-len 65536 --max-chunk 2048 \
      --bench --bench-prefill "$m" --bench-warmup 1 --bench-repeats 2 \
      --bench-variant "$mode" --bench-jsonl "$out/$m-$i-$mode.jsonl"
  done
done
```

Inspect `startup.flags.mlp_panels` for the effective selector.
The `diag` fields `mlp_panel_gate_calls`, `mlp_panel_up_calls` and
`mlp_panel_down_calls` count actual dispatches without enabling tracing.
Each should be 52 for a single eligible full prefill, zero for off and
2048. `mlp_panel_joined_calls` counts the subset that merged a remainder
and should be 156 for the 610-row auto trial. Check prompt and output
hashes, token counts, and stop reason between arms. Synthetic prefill
checks a single prediction. Also compare complete greedy token sequences
for a real prompt with and without the matching assistant.

To restore the default, unset `WARPGRID_MG_MLP_PANELS` or set it to
`off` before starting the process. Confirm all four counters are zero.
