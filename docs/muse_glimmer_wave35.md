# Wave 35 — One SIMD group for INT4 verification projections

The original three-row kernel handles partial tiles. For a three-row
target verification the new entry point computes two output columns
per 32-thread group with three fixed input offsets. It uses the same
packed weights, `project_pair<true>` arithmetic and BF16 stores as the
existing kernel. The two production shapes have N=6656 and K=4096
(attention output) or K=19968 (MLP down).

Set `WARPGRID_MG_INT4_THREE_ROW_1SG=down`, `o` or `both` to change a
subset of the projections already enabled by `WARPGRID_MG_INT4_THREE_ROW`.
Unset it or use `off` to restore the 128-thread groups. The selector
also requires the actual M3 Ultra GPU, its INT4 profile with subnormal
unpack, an available pipeline and a single slot. It only affects
three-row AllGreedy and AllLogits target calls. QKVG, LM, the draft,
ordinary prefill and batch decode retain their existing routes.

## Evidence and limits

An isolated trial used 16 independent layers, two repetitions per
layer and 24 timing samples in 12 reversed-order pairs. Across all
methods 175,718,400 BF16 results matched the one-row oracle.

| Projection | Original median (µs) | One group median (µs) | Median paired saving (µs) | Faster pairs |
|---|---:|---:|---:|---:|
| Down | 134.604 | 113.714 | 20.926 | 12/12 |
| Attention output | 32.643 | 29.637 | 2.987 | 12/12 |

The sum of paired savings times 52 estimates 1.24 ms per full
three-row verification. It excludes dispatch overhead, attention,
the draft and all calls at other widths. Measure complete requests
separately before considering a change of default.

## Reproduction

Use the same INT4 snapshots and private output directory as in
[Wave 31](muse_glimmer_wave31.md). Run validation separately from timing.

```sh
make -j8 warpgrid tools/mg_wave17_o tests/test_host tests/test_mg_metal_commands tests/test_metal_kernels
tests/test_host --filter muse_glimmer_three_row_1sg
tests/test_mg_metal_commands
MTL_SHADER_VALIDATION=1 tests/test_metal_kernels muse_glimmer_metal_three_row_1sg
MTL_SHADER_VALIDATION=1 tests/test_metal_kernels muse_glimmer_metal_wave24_three_row_heads
MTL_SHADER_VALIDATION=1 tests/test_metal_kernels muse_glimmer_metal_e18_int4_w4a16
export WARPGRID_MG_OPT_PROFILE=m3_ultra WARPGRID_MG_ATTN_SPLIT_KV=decode
export WARPGRID_MG_INT4_THREE_ROW=linear WARPGRID_MG_INT4_THREE_ROW_HEADS=both WARPGRID_MG_W8_ROUTE=off
for mode in off down o both; do
    WARPGRID_MG_INT4_THREE_ROW_1SG=$mode tools/mg_wave17_o --three-span "$MODEL" 126,254 --committed > "$out/sg-$mode.csv" || exit 1
done
```

Repeat the Wave 31 spans and history with `both`. The `one_sg_o` and
`one_sg_down` CSV columns must show 52 for selected operations on each
three-row verification call and zero elsewhere. Read each call once.
The CLI startup flag `int4_three_row_1sg` reports the effective subset.
`light_int4_three_row_1sg_down_calls` and `light_int4_three_row_1sg_o_calls`
are subsets of the existing projection counts. They must be positive
on measured K=2 cases where the selected route is expected to run.
