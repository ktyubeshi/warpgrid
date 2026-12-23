# Wave 42 — Reuse prefills with all 260 INT4 projections resident

The Metal loader already supports keeping BF16 copies of the target's
linear projections. The opt-in tiled cache used to reject every model
with resident weights. It now checks the actual buffer inventory when
the operator requests both features. This is an optional memory trade
on the M3 Ultra. The default still expands weights on demand.

## Eligibility and cost

Use the [single-slot INT4 configuration](muse_glimmer_m3_ultra.md) with
`WARPGRID_MG_PREPACK=off` and `WARPGRID_MG_RESIDENT_BF16=all_linear`.
Use the original command boundaries, the standard attention plan,
plain generation or fixed K=7. Keep the original chunk, snapshot,
retention, high-water and full-prompt checks. An unrelated optional
path cannot turn a rejected prompt into a cache hit.

The additional buffers occupy 50,327,453,696 bytes (46.87 GiB) before
allocator overhead. At each of 52 layers the combined QKVG matrix
contains 8,704 rows, the output projection takes 4,096 inputs, and
the three feed-forward projections have dimensions 6,656 by 19,968
or the transpose. There are two bytes per entry. This count excludes
the original INT4 weights, draft, caches, scratch and process overhead.

The admission check requires a successful all-linear load with all
260 expansions and exact byte accounting. Each buffer must be private,
on the right device, have the expected length, and be distinct from the
others and the checked scratch buffers. A partial inventory, FFN-only
mode, failed load or downgrade cannot activate this combination. Metal
validation of the kernels and checks on a loaded model complement this
structural check. Buffer metadata alone cannot prove equal values.

The same BF16 projection code executes for a given panel. With resident
weights it reads a persistent expansion instead of temporary storage.
Separate K and V operations in the final KV-only layer and DFlash2
projections still use their normal path. The decode weights remain packed.

## Reproduce the functional check

Build the diagnostic binary. Set `MODEL` and `DRAFT` to the matching
INT4 snapshots. Run both modes sequentially in a fresh output directory.

```sh
make -j8 tools/mg_server_probe
for choice in resident-control resident-tiles
do
  python3 tools/mg_wave17_edits.py \
    --model "$MODEL" --dflash2 "$DRAFT" --draft-k 7 \
    --max-seq-len 32768 --max-chunk 2048 --tokens 128 \
    --lines 192 --steps 32 --seed 1760 --inplace-reuse exact+tiled \
    --short-tiles --append-tiles --partial-tiles \
    --"$choice" --out "$choice.jsonl" || exit 1
done
```

The control disables prepack and residency. The candidate requires the
loader's complete inventory diagnostic and the requested reuse mode.
Check the actual cached and recomputed counts, output ID digests, first
logit digests, code checks and stop reasons for every step. The last
request also runs in an independent process. For the continued editing
case use `--grow-to 16384 --lines 32` and fresh output names.
Use a standard server for timings, including a separate startup clock.

To unload these buffers restart with `WARPGRID_MG_RESIDENT_BF16=off`.
The existing on-demand path remains available with tiled reuse.

## Numerical checks

A private Metal 4 diagnostic on the 80-core M3 Ultra compared on-demand
and resident weights in separate loads. It covered 49 cases, 42 with the
INT4 K=7 assistant and 7 with the target alone. Both cold runs and
replays after generation matched. The checks covered retained target
and assistant state, the next output and the next generation round.
The readbacks accounted for 10,096,626,688 BF16 entries and
9,900,352 first-token FP32 scores across cases.

One strict append compared all 260 resident matrices with new expansions
using the same kernels. The other 15 runs sampled 15 matrices on layers
0, 26 and 51. These are checks of storage and reuse on these weights.
A separate HTTP run exercises actual server admission. The instrumented
loads ran in fixed order with additional waits, so they cannot determine
a speedup or a break-even point.
