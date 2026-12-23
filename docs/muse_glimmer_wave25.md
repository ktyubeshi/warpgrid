# Wave 25 — Smaller forward-only Metal snapshots

The live Muse Glimmer SWA and DFlash-2 KV rings must survive speculative
writes and bounded in-place rewinds. A radix-tree checkpoint has different
semantics. Its only valid restore position is its saved token count.
At that position the next query needs at most one attention window.
The experimental `WARPGRID_MG_SNAPSHOT_ROWS=window` stores just this
history in each boundary snapshot. `full` or an unset variable keeps
the previous full-ring format.

## Scope and invariants

* Live slot capacity, strides, attention addressing, block tables,
  rewind limits, and the full-attention pool are unchanged. The flag
  does nothing when snapshots are off.
* For an end position P and a positive window W smaller than physical
  capacity C, save positions [max(0,P-W), P). Split at a physical wrap,
  pack in chronological order and invert the same mapping on restore.
  A snapshot can contain fewer than W initialized rows. Unused rows are
  never copied back. Missing or unbounded windows keep the full layout.
* Use row-major BF16 K and V separately, with the target or assistant's
  own KV head count. Check the full live stride and the exact snapshot
  lengths before encoding any blit. The DF2 flag must be valid when
  required. Pending commits must complete before the boundary is used.
* Each model load constructs its own snapshot buffers. No compact
  snapshot is written to disk. Older snapshot contents are not imported.
  The allocation budget and the actual allocator use the same layout.

The 30B text model used here has 39 sliding layers with 2 KV heads.
The assistant has 5 layers with 8 KV heads. Both have head dimension 128.
Together each logical row consumes (39 × 2 + 5 × 8) × 128 × 2 × 2 bytes.
At the 2048-token window and 10240-token capacity that is 118 MiB instead
of 590 MiB per snapshot, or 7.375 GiB less for 16. This is an allocation
calculation. Process RSS, full-attention pages and the number of snapshots
selected by the automatic budget must be measured separately.

## Reproduction

```sh
make -j8 warpgrid tests/test_host tests/test_metal_kernels tools/mg_server_probe
tests/test_host --filter muse_glimmer_snapshot_ring_window
MTL_SHADER_VALIDATION=1 tests/test_metal_kernels muse_glimmer_metal_prefix_snapshot_roundtrip
MTL_DEBUG_LAYER=1 tests/test_metal_kernels muse_glimmer_metal_prefix_snapshot_roundtrip
WARPGRID_MG_OPT_PROFILE=m3_ultra WARPGRID_MG_PREFIX_SNAPS=16 \
  WARPGRID_MG_SNAPSHOT_ROWS=window ./warpgrid --model "$MODEL" --dflash2 "$DRAFT" \
  --draft-k 7 --max-slots 1 --max-chunk 2048 --max-seq-len 65536 --host 127.0.0.1
```

Repeat with `full`. Compare the same server profile, tokenized input,
snapshot count, checkpoint plan, generated token hashes and slot count.
The line tagged `mg-snapshot` reports the selected capacities and allocated
bytes per boundary. Dispatch tracing reports the actual transfer volume,
including full-attention pages. Disable tracing for latency runs. Do not
compare different checkpoint schedules as if they tested only this flag.
