# Muse Glimmer Wave 9 on Metal

Wave 9 experiments are disabled by default. Run one benchmark at a time.
The generation screen uses one greedy request, M3 Ultra profile, INT4
target and assistant, DFlash-2 k=7, max sequence length 65536 and chunk 2048.
Set `MODEL` and `DRAFT` to local model directories.

## Adaptive history routing (E50 and E51)

```sh
export WARPGRID_MG_OPT_PROFILE=m3_ultra
export WARPGRID_MG_LOOKUP=off
export WARPGRID_MG_W8_ROUTE=adaptive
export WARPGRID_MG_W8_MAX_W=64
./warpgrid --model "$MODEL" --dflash2 "$DRAFT" --draft-k 7 --max-slots 1 \
  --max-seq-len 65536 --bench --bench-tokens 256 --bench-warmup 1 \
  --bench-jsonl adaptive.jsonl --prompt-file copy.txt
```

The benchmark and single-slot server call the same controller. This mode
requires the existing INT4 calibration checks (chained verification, k=7,
M3 Ultra profile, ordinary weight layout). Unsupported configurations
disable the controller. The older `cost` mode retains its 2048-token cutoff.
The new mode uses prompt matches at any valid position in the request.
There is no cross-request history sharing.

An initial match needs 16 identical preceding tokens including the anchor.
A confirmed continuation can use a shorter match. Verification starts at
16 rows or 8 when limited. A full hit doubles the next width up to 64
when the cursor remains valid. If observed time per committed token
exceeds a running DF2 estimate by over 5%, a full hit halves the width.
A partial hit reduces the continuation limit to 8. A hit retaining at
most one quarter of the rows forces two DF2 rounds. New matches restart
at 16. The estimate is an exponential moving average with weight 0.2 on
each new DF2 sample. The server and CLI timers cover slightly different
host work, so their width sequences need not be identical.

The cap defaults to 8 when the environment variable is unset. The model
also limits it to the scratch and SWA capacity. When less than eight rows
are available, the controller returns to the existing DF2 path. Only
confirmed KV inputs update history. Output reproducibility should be
checked independently on each workload.

## Prefill experiments (E52)

Set `WARPGRID_MG_W9_PREFILL` to one of the following values. Use the
corresponding diagnostic counter to check actual dispatch. The startup
flag records the requested experiment. An unavailable pipeline may fall
back to the existing path.

| Value | Change | Counter |
|---|---|---|
| off | Existing dispatch | All three zero |
| direct | Fused INT4 MPP64 instead of temporary BF16 expansion for 385–2048 rows without resident weights | w9_direct_calls |
| sg4 | Four SIMD groups instead of eight for complete 128×64 BF16 tiles, with the existing tail path | w9_sg4_calls |
| flat | INT4 scale address from the global 16-weight block number for linear and Gate/Up expansion | w9_flat_calls |

Flat indexing requires complete 256-weight groups in each row. Sixteen
blocks share a scale/offset pair, so block b uses pair b >> 4. The
specialization preserves the existing unpack arithmetic and BF16 casts.
QKVG keeps its original combined expansion.

## Reproduction

```sh
make -j8 warpgrid tools/mg_lookup_replay tests/test_host tests/test_metal_kernels
./tests/test_host
./tests/test_metal_kernels
MTL_SHADER_VALIDATION=1 ./tests/test_metal_kernels muse_glimmer_wave8_e44_route_metal
python3 -m unittest discover -s bench/tests

python3 tools/mg_wave9.py --binary ./warpgrid --model "$MODEL" --assistant "$DRAFT" \
  --out wave9-pairs --cases 2k --variants cost adaptive --warmup 1 --pairs 4
python3 tools/mg_wave9.py --binary ./warpgrid --model "$MODEL" --assistant "$DRAFT" \
  --out wave9-long --cases 8k 32k --variants cost adaptive
python3 tools/mg_wave9.py --binary ./warpgrid --model "$MODEL" --assistant "$DRAFT" \
  --out wave9-short --cases json edit copy --variants cost adaptive
python3 tools/mg_wave9.py --binary ./warpgrid --model "$MODEL" --assistant "$DRAFT" \
  --out wave9-negative --cases story ja --variants cost adaptive --tokens 128
python3 tools/mg_wave9.py --binary ./warpgrid --model "$MODEL" \
  --out wave9-prefill --cases 512 2048 --variants off direct sg4 flat --repeat 2
python3 tools/mg_wave9.py --binary ./warpgrid --model "$MODEL" --assistant "$DRAFT" \
  --out wave9-verify --cases copy --variants plain off adaptive direct sg4 flat --tokens 128
```

Each invocation needs a new output directory. The runner clears inherited
WarpGrid flags, generates prompts, alternates variant order between pairs,
and compares the prompt and output hashes, token counts and stop reason.
Numeric cases check only the first token after synthetic prefill. Use the
generation cases to check complete sequences. The long inputs share a fixed
copy task after varying amounts of source code. Case names are approximate
lengths. Use the recorded prompt token count. Negative controls can
legitimately bypass DF2 zero times. Verify nonzero width counts for a
positive copy test before drawing performance conclusions.

For normal use set both `WARPGRID_MG_W8_ROUTE=off` and
`WARPGRID_MG_W9_PREFILL=off`. No profile changes are required.
