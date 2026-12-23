# Wave 24 — Three-row target QKVG and logits

Wave 20's linear measurements covered the target O and MLP down
projections. Its temporary multi-row QKVG and LM trials selected row
tiles of two or four for M=4 through 8. This experiment enables the
existing `int4_heads.h` three-row specializations for one three-row
target verification call, typically k=2. No assistant path changes.

## Selection

The Wave 20 selector `WARPGRID_MG_INT4_THREE_ROW=off|down|linear`
continues to control O and down independently. Set
`WARPGRID_MG_INT4_THREE_ROW_HEADS` to `qkvg`, `lm` or `both`.
Unset, `0`, `off` and unrecognized values keep the existing heads.
The effective pipeline set is `int4_three_row_heads` in startup flags.
Actual benchmark dispatch counts are `light_int4_three_row_qkvg_calls`
and `light_int4_three_row_lm_calls`.

The same M3 Ultra INT4 profile, subnormal unpack, D=6656, I=19968,
and Multi-M limit of at least three as Wave 20 are required. QKVG uses
32 query heads and 2 KV heads at width 128. The LM head requires INT4
weights. Each requested pipeline can fall back independently. Source-only
builds and unsupported devices retain the existing paths. Three-row
prefill tails with last-token output, KV-only work, batch decode, draft
logits and other target widths keep the existing dispatch.

The app and standalone trials compile the same `project_pair_tile<3>`
code. Each 128-thread group computes eight output channels and uses the
single-token INT4 unpack, sequential 16-weight accumulations and SIMD
reduction order. Each Q/K/V/G matrix starts a new group. QKVG writes
BF16 outputs. LM stores FP32 after applying the same output multiplier
and optional softcap as single-row LM. The fast argmax policy is
unchanged.

## Verification

```sh
make -j8 warpgrid tests/test_host tests/test_metal_kernels
tests/test_host --filter muse_glimmer_wave24_three_row_heads
MTL_SHADER_VALIDATION=1 tests/test_metal_kernels muse_glimmer_metal_wave24_three_row_heads
MTL_SHADER_VALIDATION=1 tests/test_metal_kernels muse_glimmer_metal_e18_int4_w4a16
```

The direct Metal test requires an embedded precompiled library. It
compares the QKVG and LM results bit for bit against individual T1
dispatches at FC1/2/3/6 enabled. It checks finiteness, canaries, both
softcap modes, the full QKVG dimensions, the 202048-wide vocabulary
at reduced K, odd columns and partial tiles. E18 checks fallback on a
small INT4 model. Confirm positive counters and output IDs on real
weights before measuring.

```bash
out=$(mktemp -d)
args=()
for name in base qkvg lm both; do
    mode=$name
    if [[ $name == base ]]; then mode=off; fi
    args+=(--env "$name:ATTN_SPLIT_KV=decode" --env "$name:INT4_THREE_ROW=linear")
    args+=(--env "$name:INT4_THREE_ROW_HEADS=$mode" --expect "$name:int4_three_row_heads=$mode")
    args+=(--expect "$name:int4_three_row=linear")
    for op in qkvg lm; do
        flag=--forbid
        if [[ $mode == both || $mode == "$op" ]]; then flag=--require; fi
        args+=("$flag" "$name:light_int4_three_row_${op}_calls")
    done
done
python3 tools/mg_parity_screen.py --binary ./warpgrid --model "$MODEL" \
  --assistant "$DRAFT" --out "$out/screen" --cases edit_cpp edit_js ja \
  --tokens 256 --pairs 3 --repeat 1 --warmup 1 --baseline base \
  --variants base:2 qkvg:2 lm:2 both:2 "${args[@]}"
```

Disable shader validation and tracing for timing. Compare each operation
to the same Wave 20 linear baseline and inspect exact IDs, acceptance,
decode times and counter deltas. No default selection changes.
