# Wave 37 — Recompute just the final 128, 256 or 384 rows of a full prefill

This optional path handles small edits near an existing chunk boundary.
Use the physical M3 Ultra, one slot, Metal 4, the INT4 target and its
matching INT4 assistant or the target alone. Set
`WARPGRID_MG_PREFIX_SNAPS=off`, `WARPGRID_MG_INPLACE_REUSE=exact+tiled`
and `WARPGRID_MG_SHORT_TILED_PREFILL=1`. The tile-only selector works
without exact replay. Unset the last variable to restore the 385-row
minimum and the ordinary dispatch. All startup guards must pass.
The startup log reports the effective choice when requested.

The server starts with the already verified whole-chunk boundary. In
the original and edited prompts, the affected prefill call must be a
complete 2048-row call of the same type (final or KV-only). It can leave
a suffix consisting of one to three complete 128-row panels. Retention
of the sliding cache and the assistant interval is checked at that
boundary. If it fails, the server rechecks the whole-chunk boundary.

A scoped forward keeps the cold projection and attention choices but
uses the actual row count and absolute position for all buffer accesses.
A deferred assistant commit carries its own flag across the lifetime of
the scope. The next regular short prefill uses the ordinary small-row
kernels. The option does not add a KV buffer, a new shader or a new
pipeline. The override rejects the wrong slot, shape or second forward.

## Validation

```sh
make -j8 warpgrid tools/mg_server_probe tests/test_host tests/test_mg_metal_commands
tests/test_host --filter muse_glimmer_tiled_prefill
tests/test_host --filter muse_glimmer_metal_greedy_replay_worker
tests/test_mg_metal_commands
python3 -B -m unittest bench.tests.test_mg_wave17_cache bench.tests.test_mg_wave17_long
for n in 4096 8192 16384; do
  python3 -B tools/mg_wave17_long.py --model "$MODEL" --dflash2 "$DRAFT" \
    --length "$n" --max-seq-len 32768 --inplace-reuse exact+tiled --short-tiles \
    --out "$out/short-$n.jsonl" || exit 1
  python3 -B tools/mg_wave17_long.py --model "$MODEL" --dflash2 "$DRAFT" \
    --length "$n" --max-seq-len 32768 --inplace-reuse exact+tiled --short-tiles \
    --edited-first --out "$out/short-$n-reverse.jsonl" || exit 1
done
```

Run the same probes without `--short-tiles` in another output directory.
Each process issues an initial request, a repeat, one late edit and a
repeat of the edit. Check the first request against the opposite order's
edited result, including the first logits and the generated ID digest.
For these prompts a successful short edit has 128 new rows and a
corresponding target and assistant trace. The control has 512 new rows.
Trace-enabled probes establish which path ran. Use normal binaries and
no dispatch trace for timing.
