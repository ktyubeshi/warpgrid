# Experimental in-place reuse of 128-row prefill tiles

Set `WARPGRID_MG_PREFIX_SNAPS=off` and `WARPGRID_MG_INPLACE_REUSE=tiled`
on the Muse Glimmer Metal server to try this policy. The default remains
unchanged. The server prints the effective in-place policy on stderr for a
tiled request. Snapshot caching uses its own policy.

## Eligibility

The experimental route requires one slot, 2048-row chunks, text prompts,
the `m3_ultra` profile on an Apple M3 Ultra, Metal 4, the 52-layer INT4
target with 32 query and two KV heads, and a 2048-row sliding window.
The model checks for adaptive BF16 prefill projections, the KV-only path
and unsplit DevQ64 attention on every layer. It excludes stage profiling,
n-gram speculation, resident weights and the experimental Wave 9 and 10
GEMM paths. DFlash 2 also requires the 2048-row window, sufficient tap
storage and INT4 context projections. Other in-place configurations fall
back to `aligned`. Generated rows are never reused in either policy.

## Boundaries

The server starts with previously completed non-final chunks. It can skip
additional 128-row tiles in the next chunk only when both prompts use that
chunk as non-final, or both use it as final with identical length. The call
must end at or beyond absolute position 2048. At least 385 rows must remain
in that call so the projections stay on the large-row BF16 MPP path.
The trailing projection panel keeps its size. DevQ64 groups four tokens
per query tile for this geometry, so the absolute query groups and their
key bounds also stay fixed. DFlash 2 uses the same large-row projections
for context FC, K and V. Its small fused projections cover at most 16 rows.

The existing target high-water and assistant interval checks apply to
the proposed hit. If the retained assistant interval is too short, the
server checks the aligned hit before giving up on reuse. The first replay
stops at the original chunk boundary. Every later call retains its cold
start and length. For example, `wrap-after` should replay `[512, 1]`.
A single 513-row call would change the final-token route.

These checks preserve dispatch geometry. They cannot establish bitwise
equality on their own. Tensor dimensions and local offsets change within
the first replayed call. Compare first logits, generated IDs and responses
against independent cold executions before drawing a performance conclusion.
A matching argmax alone is insufficient.

## Verification

Use matching INT4 target and assistant directories in `MODEL` and `DRAFT`.
The following commands assume a Darwin build with the Metal 4 toolchain.
The output files must be fresh. The driver launches isolated loopback
servers with snapshots off and enables the partition trace for tiled runs.

```sh
make -j8 tests/test_host tools/mg_server_probe
./tests/test_host --filter muse_glimmer_tiled_prefill_reuse
python3 -B -m unittest discover -s bench/tests -p test_mg_wave17_cache.py
cases=wrap-after,wrap-before,end-edit,repeat,return
for mode in aligned tiled
do
  python3 tools/mg_wave17_cache.py --model "$MODEL" --binary tools/mg_server_probe \
    --inplace-reuse "$mode" --cases "$cases" --numeric-logits --strict-logits \
    --out "plain-$mode.jsonl"
  python3 tools/mg_wave17_cache.py --model "$MODEL" --binary tools/mg_server_probe \
    --dflash2 "$DRAFT" --draft-k 15 --inplace-reuse "$mode" --cases "$cases" \
    --numeric-logits --strict-logits --out "df2-$mode.jsonl"
done
```

A passing comparison can still indicate a conservative fallback. Check that
every warm row in this selection has `tile_rows_reused=1536` in tiled mode.

| Case | Aligned hit | Expected tiled hit | Tiled replay rows |
| --- | ---: | ---: | --- |
| wrap-after | 8192 | 9728 | 512, 1 |
| wrap-before | 8192 | 9728 | 511 |
| end-edit, repeat, both return turns | 10240 | 11776 | 512 |

Run `--cases wrap-after --prefill-cut 9728` with `--inplace-reuse tiled`
for a third fresh execution split at the required warm hit. The split must
reproduce the warm suffix. The uncut cold execution remains the reference.
Further controls include `rewind1,delete1` for changed final chunks,
`delete8191,delete8192,delete8193,hwm` for retained intervals and `switch`
for two-slot fallback. Compare `ttft_ms` on warm rows only after parity
and actual tile reuse are established.
