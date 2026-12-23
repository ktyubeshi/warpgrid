# Wave 41 — Reuse the last full panel before a small INT4 correction

The [Wave 39](muse_glimmer_wave39.md) opt-in originally kept at least
128 rows to reprocess when the last call of a long prompt was only
partially full. If the tail itself is 17 through 127 rows, it can use
the same projection kernel as that final panel in a cold prefill.
This change applies to the existing partial mode only. It adds no flags.

For example, after a 3,072-token prompt, a 57-token append ends at
3,129. The original last call would start at 2,048 and process 1,081
rows. Wave 39 kept 2,944 rows and calculated 185. Wave 41 keeps 3,072
and calculates just 57. Both cases preserve the final 64-row kernel
with 57 live queries. If the same prompt grew by 16 tokens the planner
would still leave 144 to process.

## Checks

- The planner, model scope and independent Python check use a 17-row
  floor for an eligible partial final call. The target and assistant
  can use small verification kernels through 16 rows. A 1–16 row tail
  therefore needs another full panel. The cold call must still have
  513–2,047 rows and start at or after 2,048. A complete destination
  uses the Wave 37 rule. NVFP4 keeps its own 512-row minimum.
- With no complete panels left to dispatch, 17–32 rows select the
  32-row projection, 33–64 the 64-row projection and 65–127 the
  128-row projection. Each has just one group along the row axis.
  Skipping multiples of 128 keeps DevQ64 query groups aligned.
- The CPU tests cover the transition at 16/17 and every tail length.
  The mock encoder observes the projection grid with small-row
  competitors present, both final readouts and deferred draft commits.
  The HTTP checker verifies both dispatch markers, cache hits, IDs,
  logits, response channels and stop reasons.

Reproduce the [short code workload](muse_glimmer_wave39.md) first.
Use [the continued session](muse_glimmer_session.md) to repeat the
same kind of edits after a conversation has grown. To return to Wave
38 behavior, unset `WARPGRID_MG_PARTIAL_TILED_PREFILL`. A control at
the previous 128-row minimum uses the saved Wave 39 build.

## Device checks before integration

On the M3 Ultra, nine independent model cases covered 17, 32, 33,
57, 64, 65 and 127 rows. The 33 and 57-row shapes were repeated
at starts of 10,240 and 8,192 respectively. A real preceding K=7
round wrote both accepted and speculative state before resumption.
On every case the retained prefix, resulting target and assistant
KV, layer taps, all 202,048 first logits and next generation round
matched fresh execution. This included five GPU greedy and four
logit readouts. These counters include checks of overlapping regions.
Across the nine cases the probe checked 1,170,872,832 BF16 words
and 1,818,432 FP32 logits.

## End-to-end diagnostic on M3 Ultra

The `c459605` build passed 431 Python tests, 441 host checks, the mock
command test and 103 Metal tests. Four GGUF checks lacked their external
fixtures. Four kernel tests passed with debug and shader validation in
separate runs.

Each 32-turn short session preserved prompts, generated IDs, first-score
vectors, both response channels and stop reasons. Every response contained
the expected function. Each final prompt also matched its own fresh
execution. Medians below omit the first request. Totals include it.

| Build | Prefill rows | Repeated rows | Median to text (s) | Median to finish (s) | Total HTTP (s) |
|---|---:|---:|---:|---:|---:|
| Wave 36 | 37,008 | 32,152 | 3.265 | 3.356 | 99.724 |
| Wave 38 | 15,376 | 10,520 | 1.558 | 1.644 | 54.463 |
| Wave 39 | 10,000 | 5,144 | 1.055 | 1.102 | 43.123 |
| Wave 41 | 8,336 | 3,480 | 0.849 | 0.929 | 38.602 |

Thirteen requests retained an extra 128 rows each, with a median saving
of 349 ms to visible output on those changed requests.

After growing a separate session to 16,384 tokens, Wave 39 and Wave 41
matched on all eleven history requests and all 32 new edits. The first
file request added 566 tokens. Each later turn added 57. The next table
covers just those 31 subsequent turns, or 1,767 new prompt tokens.

| Build | Prefill rows | Repeated rows | Median to text (s) | Median to finish (s) | Total HTTP (s) |
|---|---:|---:|---:|---:|---:|
| Wave 39 | 5,882 | 4,115 | 1.220 | 1.314 | 41.033 |
| Wave 41 | 4,090 | 2,323 | 1.037 | 1.132 | 35.830 |

Each build used one diagnostic session. These observations are a check
of dispatch and response equality. They do not provide a latency
distribution across independent process pairs.

## A different edit sequence

The mixed workload uses a synthetic C++ parcel-pricing project, 96
historical test records and instructions in English and Japanese. It
reuses the actual visible replies, repeats one request and goes back to
an earlier point to change a decision. Nine appends add 41–102 tokens
apiece. The checker restricts the accepted C++ tokens and checks the
number of output lines. It never runs the model's code.

```sh
make -j8 tools/mg_server_probe
python3 -B -m unittest discover -s bench/tests -p test_mg_wave17_mixed.py
python3 -B tools/mg_wave17_mixed.py --model "$MODEL" --dflash2 "$DRAFT" \
  --draft-k 7 --inplace-reuse exact --out "$out/mixed-exact.jsonl"
python3 -B tools/mg_wave17_mixed.py --model "$MODEL" --dflash2 "$DRAFT" \
  --draft-k 7 --inplace-reuse exact+tiled --short-tiles --partial-tiles \
  --append-tiles --out "$out/mixed-tiled.jsonl"
python3 -B tools/mg_wave17_mixed.py --compare "$out/mixed-exact.jsonl" \
  "$out/mixed-tiled.jsonl" --out "$out/mixed-check.jsonl"
```

Use new output paths and a single idle GPU. With the INT4 model and
assistant at `c459605`, both diagnostic sessions produced the requested
code and line counts for all twelve steps. All IDs, first-score digests,
response channels and stops matched, including a fresh final request.
Summed prefill rows fell from 14,470 to 5,382. For the nine appends,
median time to visible text fell from 3.394 s to 1.296 s. The branch
change kept the same 1,140-row recomputation. These are single sessions,
with exact first. The checked-in driver reproduces the original twelve
request and tokenized-prompt hashes and hit positions in planning mode.
