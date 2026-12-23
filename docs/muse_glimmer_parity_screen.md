# Muse Glimmer single-slot parity screen

Use `tools/mg_parity_screen.py` to compare Metal INT4 generation with
plain greedy decoding. It runs the local CLI serially, with one slot,
context 65536, chunk 2048 and the `m3_ultra` profile by default. Use a
quiet GPU with shader validation disabled. Set `MODEL` and `DRAFT` to the
local target and matching DFlash-2 assistant directories. Keep each run
in a fresh private directory outside Git. Logs and token dumps include IDs.

## Two-prompt smoke test

The original Japanese and story prompts reproduce the Wave 14–16 inputs.
The script always adds a plain run without the assistant. The two stock
DF2 widths can diverge from plain. Exit 1 reports a token or stop mismatch
after all runs. Exit 2 indicates an invocation or data validation error.

```sh
out=$(mktemp -d)
python3 tools/mg_parity_screen.py --binary ./warpgrid --model "$MODEL" --assistant "$DRAFT" \
  --out "$out/smoke" --cases ja story --variants k2 k7 k2_decode \
  --require k7:light_qkvg_sg8_calls --tokens 128 --pairs 1 --warmup 0
```

## Paired runs

Use `--suite screen` for the original five prompts. Freeze the candidate
before running `--suite validation` on six distinct inputs covering C++ and
JavaScript edits, Japanese writing and explanation, and creative English.
The default `--suite all` reports the two groups separately. The optional
`--cases 2k 8k 32k` inputs reuse the Wave 9 copy task and vary its context.
Inspect the actual token counts.

```sh
for suite in screen validation; do
  python3 tools/mg_parity_screen.py --binary ./warpgrid --model "$MODEL" --assistant "$DRAFT" \
    --out "$out/$suite" --suite "$suite" --variants k2_decode k2_narrow \
    --tokens 128 --warmup 1 --pairs 6 --repeat 2
done
```

`k2_decode` and `k7_decode` set `WARPGRID_MG_ATTN_SPLIT_KV=decode`.
`k2_narrow` also sets `WARPGRID_MG_W8_ROUTE=narrow` and checks the
effective three-row width on each chain and suffix round. Leave
`WARPGRID_MG_W8_MAX_W` unset. The parser accepts 8, 16, 32 and 64, and
Narrow fixes its own width. For a positive dispatch test use
`--cases copy edit json --variants k2_decode k2_narrow --require k2_narrow:w8_suffix_rounds`.
For negative controls use `--cases ja story` with
`--forbid k2_narrow:w8_suffix_rounds`. These assertions apply to every
measured trial, including those in separate processes.

For another binary or experiment, name the candidate and specify its
draft length from 0 through 7. Zero runs plain generation. For example,
to compare the aligned k=2 control with a second build, use the following
options in place of the variants above.

```sh
--variants k2_decode test:2 plain_test:0 \
--binary-for test="$OTHER" --binary-for plain_test="$OTHER" \
--env test:ATTN_SPLIT_KV=decode --expect test:attn_split_kv=decode
```

The runner clears inherited `WARPGRID_*` variables. Each `--env` takes
one candidate-specific assignment with an optional `WARPGRID_MG_` prefix.
It checks the startup environment, requested and effective routes, fixed
DF2 widths and light dispatch counters. For additional knobs, use
`--expect NAME:FLAG=VALUE` for an effective startup flag and
`--require NAME:COUNTER` or `--forbid NAME:COUNTER` for a positive or
zero diagnostic count. An environment echo alone cannot prove dispatch.
Some counters include prefill. The screen expects ordinary chained DF2
or suffix verification with the older lookup route off.

## Reading the output

* `manifest.json` gives the cases, order, binary hashes, flags and options.
  Each process writes its log, benchmark JSONL and token dumps under
  its run ID. The runner checks binary hashes and consistency of the CLI's
  model and assistant fingerprints. The latter cover shard headers and
  sizes, so use the same local files throughout.
* `trials.jsonl` records timings, dispatch counts and any failures.
  The runner verifies both token-array hashes, compares prompt IDs and
  generated IDs directly, and checks the stop reason. The first divergence
  uses a zero-based generated index including the prefill prediction.
  A missing token is null. A stop-only mismatch has no differing ID.
  If the plain oracle changes between trials the prompt is ineligible.
* `summary.json` reports per-prompt medians and paired speedups.
  `request_total_ms` includes index work and the final flush. `ttft_ms`
  includes prefill and the first token. `decode_ms` covers the remaining
  `emitted` tokens. All three exclude process startup, model loading and
  writing the dumps. Timings for divergent runs are diagnostic.
* `--pairs` restarts each variant once per prompt per pair. The Williams
  schedule balances position and adjacent variants over N pairs for even
  N, or 2N for odd N, counting plain in N. `--warmup` and `--repeat` are
  per process. Repeats share a loaded model. For each pair the ratio is
  the baseline median time divided by the candidate median time. Values
  over 1 favor the candidate. Inspect `speedup_by_pair` before interpreting
  the median. The default references are plain and, when present,
  `k2_decode`. Use `--baseline` to choose the second reference.
* Ratios require exact agreement on every measured trial of that prompt.
  The suite geometric mean gives each prompt equal weight and requires
  complete coverage. A small synthetic screen cannot establish general
  token equivalence or a population throughput gain.

## Loopback service checks

```sh
python3 tools/mg_narrow_server.py --binary ./warpgrid --model "$MODEL" --assistant "$DRAFT" \
  --out "$out/server" --pairs 1 --port 0 --tokens 128
```

The service runner starts and drains its own servers on 127.0.0.1. Port
zero selects an available port. Each pair starts a fresh plain, aligned
k=2 and Narrow server. Six pairs balance startup order. A single pair
is a smoke test.

Each server receives the same sequence. An initial streamed copy must
miss the cache. A repeat, a non-streamed copy and a final recovery copy
must hit it and reproduce the original response. The edit and JSON
cases must dispatch suffix rounds on Narrow, while Japanese and story
must use DF2 alone. A short integer answer checks natural EOS at a
768-token limit. A 64-token sampled edit exercises the history reset.
The client disconnects from a 512-token copy after 24 nonempty deltas
and checks for a recorded cancellation and an idle slot before recovery.
The sampled and interrupted requests are controls outside timing ratios.

The script checks the final SSE usage event and completion marker,
hashes the visible and reasoning channels separately, and compares the
two hashes, token counts, warning code and finish reason with plain.
The API does not expose raw token IDs. Use the CLI screen for that check.
Exit 1 includes reasoning-only responses, even if their hashes agree.
Exit 2 covers execution, cache and dispatch errors. Each Narrow request's
route counts in the server log must agree with the changes in the
`/status` speculative counters.

Inspect `trials.jsonl` and each run's `requests.jsonl` and `run.log`.
Client timing starts before the HTTP request. The first nonempty SSE
delta can precede the first visible content. Total latency ends at
`[DONE]` or the complete non-streamed response. Server TTFT and decode
rates come from `/status`. The summary gives median paired client
latency ratios only for visible matches with equal cache counts in
every pair. Keep cold, warm, non-streaming and recovery results separate.

### Check token IDs on the server

The diagnostic build collects each request's consumed IDs before the
server splits reasoning, content and special tokens. It includes consumed
EOS. It writes a count and a SHA-256 digest of the native int32 stream
to local stderr. The normal server omits the collection and the digest.
Use only on a private loopback server with synthetic input.

```sh
make -j8 tools/mg_server_probe
python3 tools/mg_narrow_server.py --binary tools/mg_server_probe \
  --model "$MODEL" --assistant "$DRAFT" --port 0 --out "$out/probe" \
  --tokens 128 --pairs 1 --require-token-ids
```

The checker matches digests by request ID after the server exits, checks
the count against completion tokens, and compares the greedy responses
including prefill, EOS and recovery. An interrupted stream may consume
a different number of IDs on each run. Cancellation and sampling remain
controls. Use the normal build separately for latency comparisons.
