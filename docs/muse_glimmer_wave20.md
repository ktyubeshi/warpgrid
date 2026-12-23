# Wave 20 — Three-row INT4 output projections

The optional three-row Metal pipeline uses two output channels per SIMD
group and eight per threadgroup. It reuses the activation vector and
preserves the one-row unpack, dot grouping and reduction order. Only
the M3 Ultra INT4 profile with subnormal ALU and Multi-M through at
least three rows is eligible. The tested model has D=6,656 and I=19,968.

Set `WARPGRID_MG_INT4_THREE_ROW=down` for the target MLP down projection,
or `linear` for both down and the target attention output projection.
Other shapes, the assistant, and a missing or incompatible pipeline use
the existing paths. The Metal CLI builds this kernel into the application
library. Runtime source-only builds leave the option disabled. Unset the
variable or set it to `off` to restore the original dispatch.

## Verification and timing

```sh
make -j8 warpgrid tools/mg_exact_check tools/mg_projection tools/mg_exact_wide.metallib
MTL_SHADER_VALIDATION=1 tools/mg_exact_check tools/mg_exact_int4.metallib
export WARPGRID_MG_OPT_PROFILE=m3_ultra WARPGRID_MG_ATTN_SPLIT_KV=decode
tools/mg_projection "$MODEL" tools/mg_projection_fp32.metallib 0 16 \
  tools/mg_exact_wide.metallib < "$ROW" > "$OUT.csv" 2> "$OUT.log"
```

Use a three-row Wave 17 teacher-forced record. The wide library adds
offline controls for the fused gate, QKVG and LM head. Only the selected
linear pipeline ships in the application. The six linear kernels agreed
with single-row GEMV for all 104,220 BF16 values across 99 synthetic
shapes with shader validation enabled. Layer-zero GPU medians, in µs,
on the Japanese INT4 input were 170.7 to 134.2 for down and 39.0 to
28.6 for O. These measurements exclude other layer operations.

```sh
out=$(mktemp -d)
python3 tools/mg_parity_screen.py --binary ./warpgrid --model "$MODEL" \
  --assistant "$DRAFT" --out "$out/screen" --cases edit_cpp edit_js ja \
  --tokens 256 --pairs 1 --repeat 1 --warmup 0 --variants k2_decode linear:2 \
  --env linear:ATTN_SPLIT_KV=decode --env linear:INT4_THREE_ROW=linear \
  --expect linear:int4_three_row=linear --require linear:light_int4_three_row_down_calls \
  --require linear:light_int4_three_row_o_calls
```

All three greedy ID sequences matched plain generation with both
settings. The first screen reduced decode time by 5.7%, 6.1% and 5.8%
respectively with both projections enabled. The initial single sample
per input does not support a default change. Dispatch counts in the
trial record exclude the time spent loading the model.
