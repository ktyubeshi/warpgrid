# Wave 27 — Resume an edited prompt inside a large INT4 chunk

[Wave 26](muse_glimmer_wave26.md) only accepts whole completed prefill
chunks. An edit near the end can leave almost 2048 rows to process.
The optional `WARPGRID_MG_INPLACE_REUSE=tiled` path tries to skip
complete 128-row matrix tiles within the same original call. It still
requires all the ordinary target and assistant retention checks.

## Eligibility and fallback

At model load, check the actual M3 Ultra GPU, the Metal 4 library, the
M3 Ultra profile, one slot, no snapshots, a 2048-row chunk and window,
and the 52-layer INT4 30B geometry. Check every layer for adaptive
BF16 prefill, the KV-only writer and unsplit DevQ64 attention at both
ends of the eligible range. If DF2 is loaded, check its projection,
taps, window, layers and row capacity as well. Profiling, the n-gram
route, other prefill tilings and the Wave 29 panel experiment disable
this path. Read the effective selection from the startup log.

Start with the full-chunk boundary B. Both source and destination
must have a matching kind of call after B. If either is the final call,
the two lengths must agree. Keep a suffix of at least 385 rows, where
the large-row linear dispatch is still active. Skip complete 128-row
tiles only, and stop the first resumed call at the **original** next
boundary. Preserve the original partition thereafter. A physical
retention failure retries B if valid. Otherwise the request starts at
zero. A tile match cannot turn generated tokens into prefill input.

On the 10241-token edit with a common prefix of 10236, the proposed
resume position is 9728. This leaves 512 rows followed by a single row.
Compare against ordinary fresh prefill and a separate controlled cut.
The fresh prefill result is the correctness reference. The explicit cut
is only a diagnostic for the change in dispatch.

```sh
make -j8 tests/test_host tools/mg_server_probe
tests/test_host --filter muse_glimmer_metal
out=$(mktemp -d)
python3 -B tools/mg_wave17_cache.py --binary tools/mg_server_probe \
  --model "$MODEL" --dflash2 "$DRAFT" --draft-k 15 --inplace-reuse tiled \
  --cases wrap-after --prefill-cut 9728 --strict-logits --numeric-logits \
  --out "$out/tiled.jsonl"
```

Use `--inplace-reuse aligned` and omit the cut for a conservative
control. Repeat with no assistant. Check the observed call sizes as well
as generated IDs, first-logit differences and the physical watermarks.
Changing the matmul shape is experimental even when both dispatches
select the same pipeline.
