# Wave 11 — Reusing long code prefixes in the Metal server

When a user edits one line in the middle of a file, the longest shared
prefix may end before all of the usual tail snapshots. With
`WARPGRID_MG_PREFIX_CHUNKS=1`, the single-slot Muse Glimmer server can
also restore a snapshot from an earlier prefill chunk. This requires the
existing radix cache and a text-only request. It does not affect CLI
inference, multi-slot serving or the in-place cache.

The planner starts at the restored position and walks the gaps between
the existing checkpoints. It considers only complete chunk boundaries
strictly inside each gap, so it adds no prefill splits. The chunk size
must be a multiple of the 64-token KV block size. The planner preserves
all existing positions and adds up to six, sampling across the file
when necessary. It adds positions only within half the configured slot
budget after accounting for the existing plan. This limit applies per
request. It does not pin earlier snapshots or prevent eviction.

No additional snapshot capacity is allocated. Each extra save can incur
GPU copies and assistant context work. A late edit can benefit even if
the previous response was long. Edits before the first new checkpoint
cannot benefit. An identical request can already use the tail snapshot.
Unset the flag and restart the server to restore the original policy.

## Reproduction

Build with `make -j8 warpgrid tests/test_host tests/test_metal_kernels`.
Set MODEL and DRAFT to matching INT4 target and assistant directories.
Start a fresh server for each run, changing PREFIX from 0 to 1 for the
second run. Use one server and one client at a time.

```sh
PREFIX=0
WARPGRID_MG_OPT_PROFILE=m3_ultra WARPGRID_MG_PREFIX_CHUNKS="$PREFIX" \
  ./warpgrid --host 127.0.0.1 --port 18761 --model "$MODEL" \
  --dflash2 "$DRAFT" --draft-k 7 --max-slots 1 --max-chunk 2048 --max-seq-len 65536
```

Check the startup line for the snapshot count. The M3 Ultra test used
16 snapshots. From another terminal run the first command against the
baseline and the second against the fresh enabled server.

```sh
python3 tools/mg_wave11.py --out off.jsonl
python3 tools/mg_wave11.py --out on.jsonl --reference off.jsonl
```

Use fresh output paths. To exercise eviction pressure, add
`--lines 390 --edits 5` to both commands. The default uses 610 lines
and two edits. The script sends a cold request, an exact repeat, distinct
edits at 70% of the file, and a return to the original version. It checks
the requested integer on every response and the input and visible output
digests, generated count and finish reason against the reference. It
rejects an initial cache hit. Compare the cached token counts on edit
requests to confirm that the new checkpoints were used.

The JSONL field ttft measures milliseconds from the HTTP request to the
first nonempty SSE content delta. It includes generation before visible
content. The server log reports first-token time, which can be earlier.
The total field runs through the SSE completion marker. Timing excludes
model load. No response text or private source files are saved by the
benchmark. The comparison does not check internal token IDs.
