# Wave 29 — Metal MLP grids for short INT4 prefills

Use `WARPGRID_MG_MLP_PANELS` to control the three target MLP projections.
The experiment requires the M3 Ultra profile on an actual M3 Ultra,
Metal 4, one slot and the INT4 52-layer model with hidden width 6656
and intermediate width 19968. The shape check is per matrix. It never
changes the assistant, attention, output head or 2048-row route. If
the selected pipeline is unavailable the existing encoder remains valid.

| Value | Rows in the actual prefill call | Behavior |
|---|---|---|
| off or unset | any | Previous launch geometry |
| narrow | 512, 768, 1024 | 128 × 32 for Gate, Up + SwiGLU and Down |
| joined | 449–511 or 577–639 | Include the partial 128-row tile in the same dispatch. Gate and Up keep 64 columns. Down uses 32. |
| auto | union of these shapes | Select by actual rows. All other calls stay on the old path. |

Verify the individual Gate, Up and Down dispatch counters. A 610-token
request with automatic snapshots can split into smaller calls and
therefore exercise a different kernel from a single 610-row prefill.
Keep snapshot policy, number of slots and warm state fixed between
measurements. Combining panels with the Wave 27 tile experiment falls
back to full-chunk reuse.

```sh
make -j8 warpgrid tests/test_host tests/test_metal_kernels
tests/test_host --filter muse_glimmer_mlp_panels
MTL_SHADER_VALIDATION=1 tests/test_metal_kernels muse_glimmer_metal_mlp_panels
MTL_DEBUG_LAYER=1 tests/test_metal_kernels muse_glimmer_metal_mlp_panels
```

An exploratory streaming-weight screen timed one layer with three INT4
expansions and the three MLP operations. Each row below has eight pairs
in four order-balanced blocks. These widths were selected on the same
data and need independent confirmation. All 801289216 BF16 values
checked across the 27 non-control cases matched, with no non-finite
outputs. Host setup and readback are excluded from the GPU times.

| Rows | Grid | Stock median ms | Trial median ms | Paired median throughput gain |
|---:|---|---:|---:|---:|
| 464 | joined | 19.403 | 18.023 | 7.57% |
| 512 | narrow | 18.882 | 17.732 | 6.46% |
| 610 | joined | 24.241 | 21.648 | 11.83% |
| 768 | narrow | 27.150 | 25.090 | 8.23% |
| 1024 | narrow | 35.752 | 32.695 | 9.24% |

An earlier 2048-row control showed under 0.1% improvement from narrowing
Down alone. The microbenchmark cannot predict visible server latency.
