# Wave 13 — Prefix reuse across cumulative edits

Set `WARPGRID_MG_PREFIX_CHUNKS=rolling` when starting a single-slot
Muse Glimmer Metal server. The default remains unchanged. Restart with
`adaptive` for [Wave 12](muse_glimmer_wave12.md), `1` for Wave 11 or
unset the variable for the original policy.

## When it helps

Suppose an edit changes the top of a file, then another edit changes
the middle of that revised file. The earlier match boundary describes
the text before the first change. Restoring it requires recomputing the
first change and the lines between the two edits.

Rolling keeps the Wave 12 plan and can save one additional snapshot
after the first change. A later request that shares the revised text
can restore this newer state. A match still requires identical token
blocks and a valid snapshot. No extra capacity is allocated.

The extra save applies only to text requests that qualify for Wave 12
edit planning. It requires a chunk of at least 512 tokens aligned to
the 64-token KV block size. The next planned checkpoint must be at
least 1024 tokens past the match. The distance from the match is the
minimum of half this gap, the chunk size and 1024 tokens, rounded down
to whole blocks. The split leaves at least 512 tokens on both sides.
Skip the extra save when it would put this request's planned snapshot
count above half the pool.

An extra split and snapshot copy can increase the current request's
latency. Repeated changes to exactly the same line cannot use the
additional state after that line. Earlier snapshots can still be evicted.
On M3 Ultra with the INT4 pair and only eight snapshots, returning to the
original 3102-token prompt after six cumulative edits restored 512 tokens
with rolling versus 3072 with adaptive. Prefer adaptive for a small pool
if returning to old versions is common. Check the startup snapshot count
and include returns in any latency comparison.

## Reproduce on M3 Ultra

Use the matching INT4 target and assistant directories for MODEL and
DRAFT. Run one server and client at a time. Use a fresh server and a
new JSONL path for each measurement.

```sh
make -j8 warpgrid tests/test_host tests/test_metal_kernels
./tests/test_host
./tests/test_metal_kernels
python3 -m unittest discover -s bench/tests

PREFIX=adaptive
WARPGRID_MG_OPT_PROFILE=m3_ultra WARPGRID_MG_PREFIX_CHUNKS="$PREFIX" \
  ./warpgrid --model "$MODEL" --dflash2 "$DRAFT" --draft-k 7 \
  --max-slots 1 --max-chunk 2048 --max-seq-len 65536 --host 127.0.0.1 --port 18761
```

In a second terminal, run the first command with the adaptive server.
Restart the server with PREFIX=rolling before running the second command.

```sh
python3 tools/mg_wave12.py --cumulative --out adaptive.jsonl
python3 tools/mg_wave12.py --cumulative --out rolling.jsonl --reference adaptive.jsonl
```

For the smaller case, add `--lines 250 --rounds 2` to both commands
and set `WARPGRID_MG_PREFIX_SNAPS=8` on both servers. Check the actual
snapshot count in each startup log.

The default cumulative workload changes one integer at 15%, 55% and
82% of a 390-line C++ file in each of three rounds. Earlier edits
remain in the file until the final return to the original. The last
question asks for the most recently edited integer. Omitting
`--cumulative` reproduces Wave 12's independent changes. TTFT measures
client time to the first visible SSE content. Compare the nine edit
requests separately from startup, exact repeat and return. Validation
checks the expected integer, input and visible output digests, token
counts and finish reason. It does not compare internal token IDs.
