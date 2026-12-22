# Wave 12 — Prefix snapshots for repeated edits

Use `WARPGRID_MG_PREFIX_CHUNKS=adaptive` for the Metal Muse Glimmer
server with one slot and text requests. The setting is read at worker
startup. Restart with `1` for [Wave 11](muse_glimmer_wave11.md) or
unset it for the original policy. Snapshot capacity is unchanged.

## How it works

The radix lookup already examines all matching complete 64-token blocks.
The deepest match can extend beyond the last usable snapshot. Only
`hit_tokens` and its pinned snapshot can restore the local attention and
draft state. The new `matched_tokens` field describes a possible future
checkpoint. The server still recomputes every token between these positions.

With at least eight snapshot slots, a common prefix of at least 512 tokens
and at least 512 tokens from the match to the last planned checkpoint,
the adaptive planner saves the recomputed state at the match boundary.
If that snapshot was already restored it skips the duplicate save. It
retains the exact-repeat tail and planned turn and system boundaries,
omitting the other tail and chunk snapshots on this path. Other requests
use the Wave 11 policy. Images, multiple slots and the in-place cache
bypass this experiment.

The first edit can add a prefill split. The benefit depends on subsequent
requests revisiting the same region. Dropping intermediate snapshots can
hurt a new edit in an already changed revision or a short follow-up.
Eviction still depends on the existing cache policy.

## Serial reproduction

Use matching local INT4 model directories in MODEL and DRAFT. Start a
fresh server for each run. Run one client from another terminal.

```sh
make -j8 warpgrid tests/test_host tests/test_metal_kernels
./tests/test_host
./tests/test_metal_kernels
python3 -m unittest discover -s bench/tests

PREFIX=1
WARPGRID_MG_OPT_PROFILE=m3_ultra WARPGRID_MG_PREFIX_CHUNKS="$PREFIX" \
  ./warpgrid --model "$MODEL" --dflash2 "$DRAFT" --draft-k 7 \
  --max-slots 1 --max-chunk 2048 --max-seq-len 65536 --host 127.0.0.1 --port 18761
```

Run the first command with PREFIX=1. Stop the server, change PREFIX to
adaptive, restart it and run the second command. Output paths must be new.

```sh
python3 tools/mg_wave12.py --out wave11.jsonl
python3 tools/mg_wave12.py --out wave12.jsonl --reference wave11.jsonl
```

For a smaller pool, set `WARPGRID_MG_PREFIX_SNAPS=8` on both servers,
use fresh files and add `--lines 250 --rounds 2` to both client commands.
Check the snapshot count in the server log.

The default sequence uses a 390-line synthetic C++ file, a cold request,
an exact repeat, three rounds of edits at 15%, 55% and 82% of the file,
and a return to the original. Each edit changes one integer relative to
the original and requests its value. Edits do not accumulate. The script
checks the expected integer and compares input and visible output hashes,
generated counts and finish reasons with the reference. It does not check
internal token IDs. TTFT is client time in milliseconds to the first visible
SSE content. Report cold, repeat and return separately from edits.
