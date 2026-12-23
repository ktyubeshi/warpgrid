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
