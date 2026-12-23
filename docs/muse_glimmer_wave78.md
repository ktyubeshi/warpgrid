# Wave 78 — Align eight-row attention to absolute positions

This optional diagnostic addresses the [8K difference](muse_glimmer_wave60.md#a-reproducible-difference-at-8192-tokens).
It changes the arithmetic of **both** K7 and the tree. Leave
`WARPGRID_MG_CANONICAL_GQA` unset to preserve the usual partitioning.
It does not enable speculative decoding or the tree on its own.

## When to use it

Use a single-slot M3 Ultra INT4 run with the matching assistant, K7,
compiled Metal 4 kernels and default attention settings. The opt-in is
`WARPGRID_MG_CANONICAL_GQA=1`. Look for `canonical_gqa` in the benchmark's
startup flags. The four optional pipelines need to load successfully.
The flag indicates availability. Only full eight-row verification calls
that select grouped attention use them. The first prompt, one-row decode,
short final rounds and wider verification keep their existing paths.

For a controlled test, set MODEL and DRAFT to local INT4 snapshots and OUT
to a new private directory. The runner sets the option for each current
draft arm, including the chain. Plain and any previous binaries stay
unmodified. It rejects the wider 15-node experiment with this option.

~~~sh
umask 077
make -j8 warpgrid
make test-mg-absolute-gqa
python3 -B tools/mg_tree_bench.py --binary ./warpgrid \
    --model "$MODEL" --assistant "$DRAFT" --out "$OUT/aligned" \
    --canonical-gqa --trace --check-prompts --strict --cases prefix-8k \
    --variants plain chain7 chain7-split tree7-cpu tree7-gpu \
    --tokens 128 --seed 1760 --max-seq-len 65536 --pairs 1 --warmup 0
~~~

For rollback, unset the variable, restart with an empty slot and omit
`--canonical-gqa`. Leave out `--trace` when measuring speed. Preserve
separate runs for the original K7 and the aligned chain. The trace only
audits tree construction and the chosen path. The single-row and
same-width references can differ even when the tree is disabled.

## Why the same query can use different arithmetic

Grouped attention handles two or four queries at a time on this model.
Two schedules that generate the same tokens can start the next round
at different positions. With a sliding window, shifting the start of
the query group moves the first key used to partition the partial sums.
Masking still preserves the causal key set, but rounding can change
the next token.

For a group width B, give query q the group starting at
`q - q % B`, independent of the current anchor. Compute split bounds
over a complete group, then load only the valid part. The first group
in a chain can be short and the last one can end before the full
boundary. Only the dispatch grid expands. Writes and reduction scratch
still use eight physical rows. A tree uses one workgroup per node,
aligning by logical depth. Unused keys and values are zero filled.
No access to sibling data is needed.

The synthetic test offsets the anchor through all eight possible
positions and compares every common output row and the partial
reductions. It includes a wrapped ring, empty splits, partial groups,
unused memory filled with NaNs, a last valid query and four cases
with analytic expectations.

## Measured limits

The original 8,192-token failure disappeared on the M3 Ultra test input.
All five routes produced the same 128 IDs, with 20 verification rounds
on K7 and 18 on each tree. Two of those 18 tree rounds used a
non-contiguous path. Disabling alignment in the same build reproduced
the original difference at generation index 21. In a separate
instrumented replay, aligned K7 and the GPU tree agreed on all 202,048
scores and target KV history at absolute positions 8,208 and 8,212.
The assistant history can still differ with commit width. Comparing
the aligned chain with the original chain also showed different
scores, even where the winning token matched.

The existing planner still chooses a kernel and split count for a
whole call. Groups that cross a kernel or split-count threshold, or
a change of verification width, can therefore follow different paths.
One 32,768-token check matched all 128 IDs on plain, K7 and GPU tree.
These observations do not establish equivalence on other inputs or a
general performance improvement.

A separate boundary check used 376, 488, 1,000, 2,024, 4,072 and 12,264
input tokens, with 80 generated IDs per run. The aligned GPU tree and
aligned K7 agreed on five of the six inputs. On the 488-token input
they first differed at generated index 22 (zero-based). Even aligned
K7 differed from plain greedy on three of the six inputs. These cases
were run without the device walk. Keep the option off when comparing
changes to the GPU walk itself.
