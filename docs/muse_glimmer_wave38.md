# Wave 38 — Reuse complete prompt tiles while growing an editing conversation

The normal aligned path reuses completed non-final chunks. In an editing
session the previous last chunk becomes part of the next prompt. It can
be costly to read it again, especially if a reply and a follow-up added
only a few hundred tokens. The [16K session](muse_glimmer_session.md)
recomputed 9,088 shared rows in seven appends.

## Opt-in policy

This path requires a text-only M3 Ultra INT4 server with one slot, a
2048-token chunk and the Wave 37 capability checks. Set
`WARPGRID_MG_PREFIX_SNAPS=off`, `WARPGRID_MG_INPLACE_REUSE=exact+tiled`
and `WARPGRID_MG_APPEND_TILED_PREFILL=1`. The application logs the actual
selection. `WARPGRID_MG_SHORT_TILED_PREFILL=1` additionally allows the
[short suffix](muse_glimmer_wave37.md) for a complete destination chunk.
Unset the append option to restore the Wave 36/37 policy. The default
snapshot policy, default server depth and unsupported models stay unchanged.

- A strict extension must cover the entire preceding certified prompt in
  the tokenized prefix. Generated or rejected rows can never increase
  the reuse boundary. A cancellation, failure or incomplete call cannot
  publish a new endpoint.
- A complete final 2048-row chunk can become a non-final chunk. A first
  partial chunk stays ineligible because it can use a different attention
  route. For later partial chunks require at least 512 previous rows. Skip
  whole 128-row panels only. Compute at least 385 rows of the new chunk
  unless the short suffix has its own checked route.
- The server verifies both the target sliding window and the draft cache.
  If the shorter suffix would need unavailable draft rows, it retries the
  original whole-chunk boundary. Subsequent calls start at their original
  cold boundaries. Reusing a full previous prompt on append still requires
  a forward for the new input and invalidates the previous greedy answer.

## Check and reproduce

```sh
make -j8 warpgrid tools/mg_server_probe tests/test_host
tests/test_host --filter muse_glimmer_tiled_prefill
tests/test_host --filter muse_glimmer_metal_greedy_replay_worker
python3 -B -m unittest bench.tests.test_mg_wave17_session
python3 -B tools/mg_wave17_session.py --model "$MODEL" --dflash2 "$DRAFT" \
  --length 16384 --max-seq-len 32768 --out "$out/aligned-tiles.jsonl"
python3 -B tools/mg_wave17_session.py --model "$MODEL" --dflash2 "$DRAFT" \
  --length 16384 --max-seq-len 32768 --short-tiles --append-tiles --out "$out/append.jsonl"
```

For every turn compare the whole prompt hash, generated ID digest, first
logit digest, both response channels, length and stop reason with the
control. Also check the final fresh replay in each run. An echo of the
same prompt is an independent test of the greedy replay path. Keep the
timing of that operation separate from a conversation append.

## M3 Ultra results

The standalone model checks passed 12 strict extensions with the
INT4 K=7 assistant and three without it. They included extending
4,096 tokens by one, preserving a completed last call that becomes
a KV-only call, a change of partition at 12,288 and a short suffix
before a further partial call. The checked caches, first logits,
predicted IDs and subsequent round matched a fresh run at each shape.

A one-slot diagnostic session at `6c5209d` used 11 requests to
grow to 16,384 tokens. Wave 38 with both short and append options
recomputed 21,376 tokens across those requests, versus 30,592 with
Wave 36. The seven appends reread 256 shared tokens, down from
9,088. The one remaining overlap was the previous 256-row final
call. All 11 prompt and output digests, the initial logits and
stop reasons agreed across the two builds. Each final prompt was
also checked in a new process. The KV allocation was 1,006 MiB in
both cases. The repeat did no prefill. Correcting a value three
turns earlier still required 4,608 rows in both builds.

The regular test target on this build passed 414 Python tests, 440
host tests and 103 Metal tests, plus the mock Metal submissions.
Four host fixtures that refer to unavailable third-party GGUF files
skipped their internal checks.

### End-to-end timing in ordinary server builds

Two opposite-order process groups used the same 16K session. All 66
responses agreed on prompt, visible and reasoning digests, output count
and stop. The timed servers emitted width counters but no token ID or
logit probe. The server launch and prompt preparation are excluded below.
Times are medians across the two groups in seconds. The first column
sums HTTP completion times for 11 requests. The others measure time
to first visible text. All three ran fixed K=7 with snapshots off,
one slot and the same 1,006 MiB KV allocation.

| Build | 11 requests | Add 512 | Late correction | Repeat |
|---|---:|---:|---:|---:|
| C `4fe3b94` | 84.408 | 4.273 | 5.423 | 5.408 |
| Wave 36 `32845e1` | 74.430 | 4.276 | 2.223 | 0.805 |
| Wave 38 `6c5209d` | 55.858 | 1.645 | 1.308 | 0.805 |

This is a pilot. Two pairs cannot establish tail latency or qualify
a change to the default policy.
