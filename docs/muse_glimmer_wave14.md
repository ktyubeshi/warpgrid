# Wave 14 — DF2 verification limits and offline tree replay

Based on Wave 13 (f5e1b52). The December 23 proposal calls this work
Wave 10. This repository already uses Wave 10 for prefill experiments.

## Changes and scope

* E53a checks the final history width before dispatch. A thinking-budget
  crossing or failed block reservation discards the history decision.
  The original DF2 path retains its narrow logits/bias checks. Partial
  reservations release only newly appended blocks. Logical block accounting
  and the Metal model's contiguous storage are separate. No KV corruption
  was demonstrated. Linear scratch is preallocated.
* E53b ranks usable prompt occurrences for Cost and Adaptive. A generated
  match cannot suppress them. Compatibility lookup keeps its old ordering.
  The unavailable counter combines cooldown, calibration and missing or
  short prompt spans. A sampled request clears the previous greedy state.
* E54 checks measured rounds against the requested route, hardware counters
  and a named DF2 control. Use one run per JSONL. The reference must use
  the same model, assistant and binary. Copy, edit and JSON require a suffix
  dispatch in the smoke test. Japanese and story are negative controls.
* E55 uses the method described in the supplied proposal and its
  [Liquid AI reference](https://www.liquid.ai/blog/lfm3-dflash2).
  Candidate scoring uses WarpGrid's existing DF2 buffers and selector math.
  Tree construction and replay are independent implementations. No code,
  weights or tables from Liquid4All or lfm3-metal were imported. Permission
  for direct reuse remains unverified. The existing Strata-derived suffix
  file retains its attribution, MIT license and third-party notice.
* E56 is diagnostic only. WARPGRID_MG_W14_TREE defaults to off. The
  generation benchmark accepts shadow with JSONL and DF2. It records token
  IDs and scores, so use synthetic prompts in a private directory. This
  changes timing. Keep these traces out of performance measurements and Git.

## Reproduction

Use a fresh directory, a local INT4 target and its matching assistant.
Run GPU tests and benchmarks serially.

```bash
make -j8 warpgrid tests/test_host tests/test_metal_kernels tools/mg_lookup_replay
tests/test_host
tests/test_metal_kernels
MTL_SHADER_VALIDATION=1 tests/test_metal_kernels muse_glimmer_wave8_e44_route_metal
python3 -m unittest discover -s bench/tests
out=$(mktemp -d)
python3 tools/mg_wave9.py --binary ./warpgrid --model "$MODEL" --assistant "$DRAFT" \
  --out "$out/control" --cases copy edit json ja story --variants off adaptive \
  --tokens 128 --warmup 1 --pairs 1
for c in copy edit json ja story; do
  expect=suffix
  case "$c" in ja|story) expect=df2 ;; esac
  python3 tools/mg_wave14.py "$out/control/${c}_adaptive_0.jsonl" \
    --reference "$out/control/${c}_off_0.jsonl" --variant adaptive --expected "$expect"
  WARPGRID_MG_OPT_PROFILE=m3_ultra WARPGRID_MG_W14_TREE=shadow WARPGRID_MG_W8_ROUTE=off \
    ./warpgrid --model "$MODEL" --dflash2 "$DRAFT" --draft-k 7 --max-slots 1 \
    --max-seq-len 65536 --max-chunk 2048 --bench --bench-tokens 128 \
    --prompt-file "$out/control/$c.txt" --bench-case-id "$c" --bench-variant off \
    --bench-run-id "shadow_$c" --bench-jsonl "$out/$c.jsonl"
done
python3 tools/mg_tree_replay.py "$out"/*.jsonl > "$out/replay.ndjson"
```

For B6 start a fresh loopback server with the same model arguments,
WARPGRID_MG_OPT_PROFILE=m3_ultra, WARPGRID_MG_W8_ROUTE=adaptive,
WARPGRID_MG_W8_MAX_W=64, --host 127.0.0.1 and --port 18761.
Run `python3 tools/mg_wave14_server.py` and check the server log for
`finish=cancelled`. This tests streamed text and cache reuse. It cannot
inspect the contents of every slot buffer.

## Interpretation

The oracle validates the output hash, reconstructs the selected chain
including Top16 tie order and checks the recorded number of emitted tokens.
It orders siblings using parent-conditioned Top16 log-softmax scores.
These truncated scores cannot be used as sampling probabilities.
Each walk starts at a recorded chain prefix. A longer walk can overlap the
next recorded one. Summing the lengths estimates the relative time budget
per round, without predicting actual wall time or sibling logits.

GPU tree verification, branch-local KV and tap gather, and production
tree dispatch remain unimplemented. A linear forward over siblings would
mix their state. Resolve the plain versus DF2 mismatch before judging a
new verifier. Leave the default configuration unchanged.

## M3 Ultra smoke results, 2026-12-23

macOS 26.6.1, Xcode 26.6, Metal 4, INT4, m3_ultra, k=7, one slot,
chunk 2048, context 65536, limit 128. All five Adaptive outputs matched
DF2. With one input per case there is no estimate of population variance.

| Case | Chain rounds | Chain emissions | K=7 | K=15 | K=31 |
|---|---:|---:|---:|---:|---:|
| Copy | 21 | 127 | 122 | 127 | 132 |
| Edit | 20 | 127 | 132 | 137 | 138 |
| JSON | 16 | 127 | 127 | 127 | 127 |
| Japanese | 63 | 127 | 135 | 147 | 155 |
| Story | 63 | 127 | 156 | 169 | 179 |

All 183 shadow rounds reproduced the selector and emitted length. These
are sums over the same starting positions. The Japanese row uses DF2's
own continuation. It cannot establish equivalence to single-token decode.

On the Japanese prompt, both before and after this change, plain greedy
decode produced token 1169 at zero-based index 34 and DF2 produced 16568.
At a 48-token limit k=1 and 2 matched plain, k=3 through 7 diverged there.
Disabling SG8 at k=7 moved the first mismatch to index 37. Disabling
Verify V2 or fast argmax alone left the original discrepancy in place.

A local diagnostic forced full logits for position 197 after the same
single-row history. The one-row result favored 1169 by 0.02069, while
row zero of an eight-row verify favored 16568 by 0.00761. Maximum absolute
logit difference was 0.17753 and relative L2 was 0.002080. This isolates a
width-sensitive ranking change without attributing it to one kernel.
Next, compare intermediate layer outputs at that position with the same KV
prefix, starting at the first layer where one-row and eight-row results
differ. No Tree throughput, confidence interval or memory gain is claimed.
