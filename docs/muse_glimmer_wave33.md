# Wave 33 — Split long prefills by layer

Longer prefixes increase the cost of attention even when the next
chunk has the same number of rows. `WARPGRID_MG_PREFILL_LAYERS_PER_COMMAND`
limits the number of complete layers in a Metal submission. The goal is
to bound work per command. Total prefill time can increase due to extra
submissions and waits.

The accepted limits are 4, 8 and 16. Unset the variable to restore a
single submission. This option requires a 52-layer target, one slot,
an M3 Ultra GPU and its matching optimization profile. It applies to
unprofiled last-output and KV-only calls with at least 16 rows. The
token partition, attention masks, accumulation order and KV offsets
are unchanged. Verification and one-row decoding keep their regular
dispatch. A pending DF2 commit runs in the first group. The host hook
runs once in the last group. A failed group stops the forward pass.

## Checks

Use a fresh private directory for `out`, the INT4 target and the
matching INT4 assistant. The diagnostic enables the command trace
and checks every layer interval against the observed prefill rows,
including the tail group and the replay that needs no prefill.

```sh
make -j8 tools/mg_server_probe tests/test_mg_metal_commands
tests/test_mg_metal_commands
python3 -B -m unittest bench.tests.test_mg_wave17_long
python3 -B tools/mg_wave17_long.py --model "$MODEL" --dflash2 "$DRAFT" --draft-k 7 \
  --length 4096 --max-seq-len 4224 --max-chunk 2048 --tokens 128 --seed 1729 \
  --layers-per-command 4 --out "$out/groups4.jsonl"
python3 -B tools/mg_wave17_long.py --model "$MODEL" --dflash2 "$DRAFT" --draft-k 7 \
  --length 16256 --max-seq-len 16384 --max-chunk 512 --tokens 128 --seed 1760 \
  --layers-per-command 8 --out "$out/groups8.jsonl"
python3 -B tools/mg_wave17_long.py --model "$MODEL" \
  --length 4096 --max-seq-len 4224 --max-chunk 2048 --tokens 128 --seed 1729 \
  --layers-per-command 16 --out "$out/groups16.jsonl"
```

| Input | Chunk | Draft | Layer limit | Cold commands | Longest cold GPU command (ms) | Edit commands |
|---:|---:|---|---:|---:|---:|---:|
| 4096 | 2048 | K=7 | 4 | 26 | 335.031 | 13 |
| 16256 | 512 | K=7 | 8 | 224 | 212.072 | 7 |
| 4096 | 2048 | Plain | 16 | 8 | 1308.973 | 4 |

For each DF2 configuration, cold, replay and edit matched the unsplit
control for generated IDs and first logits. The 4,096-row plain run
matched the 4,096-row DF2 run. Each exact replay had zero prefill
commands. These are single instrumented trials. The different chunk
sizes and draft modes preclude an end-to-end speed comparison.
