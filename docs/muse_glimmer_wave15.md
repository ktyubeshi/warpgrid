# Wave 15 — Width-dependent greedy output

Wave 14 found different Japanese greedy continuations at generated index
34. Wave 15 separates projection precision from attention partitioning.
All indices below start at zero. The default execution policy stays unchanged.

## Using the experiment

Set `WARPGRID_MG_ATTN_SPLIT_KV=decode` to apply the single-token split
schedule to short single-slot Metal blocks of 2 through 8 rows. The schedule
uses the number of visible KV tokens, capped at the sliding window. The
split counts are 1 below 128 tokens, 8 below 256, 16 below 1024, 32 below
4096 and 64 thereafter. The normal scratch limits and PSO checks still apply.
At a boundary the encoder groups contiguous queries with the same count,
offsets Q, gate and output, and keeps absolute positions for the KV ring.
These short blocks use the legacy decode attention kernels even when a
GQA prefill kernel is available. This also affects short prefill tails.
Use the default T1 GQA setting and a single slot to reproduce this test.
Long-context latency and other devices are untested.

The switch addresses only attention. For the INT4 target at k=2 the
existing width-3 path uses Multi-M. For a width-8 diagnostic, also set
`WARPGRID_MG_LINEAR_MULTI_M_MAX=8`. That knob affects multiple projection
families and can substantially slow inference. Unset both variables to
restore the defaults. Keep the Wave 8 history route off during diagnosis.

## Reproducing the layer comparison

Build the standalone tool on macOS. Its snapshot calls compile out of
the normal application. Keep the dumps local. They contain token IDs.

```bash
make -j8 warpgrid tools/mg_wave15
out=$(mktemp -d)
python3 -c 'from tools.mg_wave9 import prompt; print(prompt("ja"), end="")' > "$out/prompt"
export WARPGRID_MG_OPT_PROFILE=m3_ultra WARPGRID_MG_W8_ROUTE=off
for variant in plain off; do
  set --
  if [ "$variant" = off ]; then
    set -- --dflash2 "$DRAFT" --draft-k 7
  fi
  mode=off
  if [ "$variant" = off ]; then mode=shadow; fi
  WARPGRID_MG_W14_TREE=$mode ./warpgrid --model "$MODEL" --bench \
    --max-slots 1 --max-seq-len 65536 --max-chunk 2048 --bench-tokens 128 \
    --prompt-file "$out/prompt" --bench-run-id "$variant" --bench-case-id ja \
    --bench-variant "$variant" --bench-jsonl "$out/$variant.jsonl" \
    --bench-dump-tokens-dir "$out/$variant" "$@"
done
python3 tools/mg_wave15_input.py "$out/plain/"*.json "$out/off.jsonl" > "$out/row"
tools/mg_wave15 "$MODEL" "$DRAFT" < "$out/row" > "$out/default.csv"
WARPGRID_MG_LINEAR_MULTI_M_MAX=8 WARPGRID_MG_ATTN_SPLIT_KV=decode \
  tools/mg_wave15 "$MODEL" "$DRAFT" < "$out/row" > "$out/aligned.csv"
```

For the attention example replace ja with story and use --draft-k 2.
The input helper verifies the prompt, generated ID hashes and accepted
prefix. It requires a mismatch with a shared anchor. The probe rebuilds
the history up to the round with single-token calls on both passes. It
compares the divergent row with its single-token equivalent, including
preceding accepted draft inputs. A difference accumulated in earlier
rounds may disappear under this control. The probe requests full logits.
Its timings include extra Metal copies and CPU work.

The CSV reports the count of unequal values, maximum absolute error,
relative L2 and both argmax indices. The CPU control uses the first
layer's packed INT4 tensors, identical activations and double accumulation.
Each cpu_mismatches record on stderr gives projection name, size and counts
of mismatches for full weights vs single and wide, then BF16-rounded
weights vs single and wide. This isolates the weight rounding step.
The control need not reproduce GPU reduction order exactly.

## M3 Ultra findings

On macOS 26.6.1, Xcode 26.6 and Metal 4, using Muse Glimmer 1.5 INT4
with the matching assistant, one slot, m3_ultra profile and chunk 2048:

* Japanese, k=7, position 197. Embedding and initial norm agree. Layer 0
  Q, K, V and gate differ in 1119, 57, 76 and 799 elements respectively.
  The CPU control using BF16 weights matches all 8704 wide outputs. With
  full precision dequantization the control matches 8703 single outputs.
  The maximum absolute logit error is 0.17753, relative L2 is 0.00208021,
  and the winning token changes from 1169 to 16568. Multi-M through width
  8 removes every observed difference here.
* Story, k=2, position 264. The first difference is one value in layer
  13 attention. At layer 25 the difference persists into the residual.
  The reference uses 16 KV splits while three rows use 8. The regular
  wide result favors 19484 over 38408. With decode splits all captured
  values and 202048 logits agree with single-token execution at this
  position. Forcing a constant split count on both sides can change
  the single-token reference itself.
* Story, k=7, generated index 22. Rebuilding the preceding history with
  single-token calls gives the same winner for row 1 despite different
  logits. This control does not reproduce all earlier cache differences.
* At k=2, decode splits matched all 128 token IDs for each of copy, edit,
  JSON, Japanese and story. Ordinary k=2 differed on story at index 110.
  The end-to-end runs used the Wave 14 plain-token dumps or a plain
  rerun with the same baseline binary. One smoke trial per input is
  insufficient to change defaults. No general bit-exactness guarantee
  follows from this sample.

The boundary checks use the last row of a three-row span across 128,
256 and 1024 visible tokens. The host also checks 2048 and 4096,
including sliding-window saturation. Run the Metal fixture with
`MTL_SHADER_VALIDATION=1 tests/test_metal_kernels muse_glimmer_metal_e7_split_kv_unification`.
Clear benchmark profile overrides before running the complete test suite.

The combined decode-splits and Multi-M width-8 experiment also matched
all five inputs at k=7. Decode took 12.09 seconds for Japanese and 11.14
seconds for story, compared with 2.68 and 2.50 seconds at aligned k=2.
These are 127-token decode times excluding prefill. Keep width-8 Multi-M
as a diagnostic. Measure the cost of correcting SG8 dequantization error
on a single projection before attempting a full model change.
