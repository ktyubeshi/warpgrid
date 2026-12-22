# Wave 10 — Metal prefill on M3 Ultra

These experiments leave default dispatch unchanged. Use a single GPU job
at a time. The measurements below use an INT4 Muse-Glimmer-1.5-30B target
and matching INT4 assistant. Set MODEL and DRAFT to their local directories.

## Stage profiling

Run the first command without WARPGRID_MG_PROFILE_DEQUANT for the normal
profile, then repeat with the variable set. Use the single-run CLI without
JSONL, warmup or repeats. Those options select a different benchmark path.

```sh
export WARPGRID_MG_OPT_PROFILE=m3_ultra
./warpgrid --model "$MODEL" --bench --bench-prefill 8192 --max-seq-len 65536 --max-chunk 2048 --max-slots 1 --profile
WARPGRID_MG_PROFILE_DEQUANT=1 ./warpgrid --model "$MODEL" --bench --bench-prefill 8192 --max-seq-len 65536 --max-chunk 2048 --max-slots 1 --profile
```

The extra line reports GPU command buffer time for expansion into temporary
BF16 weights on the adaptive path. It is included in the reported QKVG,
output projection, Gate/Up and Down times. Subtract it once from their
sum to estimate time in the remaining projection kernels, including fused
epilogues. With 52 layers, four chunks and kv_proj, the first three chunks
stop at the last layer's KV projection. The remaining 205 full layer
executions use five expansions each, for 1025 timed segments.
Resident weights and fused direct paths do not use that scratch expansion.
Splitting a command buffer introduces extra waits and can change GPU timing.
Use unprofiled runs for latency comparisons.

## Tile screens

WARPGRID_MG_W10_TILE affects full 128-row blocks in adaptive BF16 linear
and SwiGLU kernels. QKVG, partial row tails and decode keep existing kernels.
Both optional pipelines must load. A Wave 9 prefill override takes priority.
Unset the variable to restore normal dispatch. The startup field w10_tile
identifies the selected experiment and w10_calls counts actual dispatches.

| Mode | Tile | SIMD groups | Grid |
|---|---|---|---|
| off | 128×64 | 8 | Existing |
| group | 128×64 | 8 | Adjacent row tiles share a weight tile |
| small | 64×64 | 4 | Two row tiles per original block |
| wide | 128×128 | 8 | Requires columns divisible by 128 |

```sh
make -j8 warpgrid tests/test_host tests/test_metal_kernels
./tests/test_host
MTL_SHADER_VALIDATION=1 ./tests/test_metal_kernels muse_glimmer_wave8_e44_route_metal
./tests/test_metal_kernels
python3 -m unittest discover -s bench/tests
python3 tools/mg_wave9.py --binary ./warpgrid --model "$MODEL" --out tiles \
  --cases 2048 --variants off group small wide --repeat 2
python3 tools/mg_wave9.py --binary ./warpgrid --model "$MODEL" --assistant "$DRAFT" \
  --out long --cases 8k --variants off small --tokens 64
python3 tools/mg_wave9.py --binary ./warpgrid --model "$MODEL" --assistant "$DRAFT" \
  --out parity --cases copy --variants plain off group small wide --tokens 128
```

Use fresh output directories. For a tile variant the runner rejects zero
dispatches. Synthetic prefill compares the first token only. Generation
checks the complete output hash, count and stop reason. The small Metal
fixture checks exact logits across 384, 385, 511 and 512 rows.
