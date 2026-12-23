# Muse Glimmer DF2 tree planning

This component takes the corrected, conditional Top16 scores from **one** DF2 round. It constructs verification rows and selects a greedy acceptance path. It owns no model, cache or command queue. The caller supplies already allocated storage. Building the tree performs no heap allocation.

## Contract

Use the C++20 header `models/muse_glimmer/tree_plan.hpp` in namespace `ink`. The matching MSL declarations and builder are in `models/muse_glimmer/metal/tree_plan.metal`. Include those declarations before any Metal consumer. Compile a single copy into the Muse library. If the runtime source fallback is concatenated, place the fragment before the consumer there too. Guard any source-file include with `#ifndef WARPGRID_MG_TREE_PLAN_METAL` so a concatenated source does not try to resolve a disk path. Keep `WARPGRID_MG_TREE_TEST_WALK` undefined in the application.

| Item | Value |
|---|---|
| Draft depth D | 7 |
| Nonroot budget N | 7 or 15 |
| Verification rows M | N + 1, including the input anchor |
| Maximum emitted tokens | min(remaining, D + 1) |
| Input IDs | 112 signed 32-bit integers, 448 bytes |
| Input scores | 1,552 FP32 values, 6,208 bytes |
| TreePlanParams | 52 bytes, at most 8 explicit stop IDs |
| TreeNode | 24 bytes |
| TreePlan | 920 bytes, 32 node slots plus status and diagnostic costs |
| TreeDecision | 268 bytes |

All wire fields are 32 bits, aligned to four bytes. The first 16 scores belong to the root. For zero-based level d ≥ 1, parent rank r and candidate rank t, the score index is `16 + 256*(d-1) + 16*r + t`. Its token is `ids[16*d+t]`. A previous node's **source_rank** selects the conditional row. All nodes of a given depth use the same 16 IDs. Stop IDs must be in vocabulary. Omit disabled EOS sentinels such as −1.

```cpp
ink::TreePlanParams p{last_tok, vocab_size, budget, 7, stop_count, {}};
// Populate exactly stop_count valid entries before passing p.
ink::TreePlan plan{};
ink::TreeDecision decision{};
if (!ink::mg_tree_build(plan, p, ids, scores)) return false;
// Verify plan.rows rows in scratch. Read target IDs only after verification completes.
if (!ink::mg_tree_walk(decision, plan, p, target_ids, remaining)) return false;
```

C++ builders require exact-size ID and score spans. The walk requires a positive output budget and one valid target argmax per active verification row. `mg_tree_validate(plan,p)` checks shape, parent order, depth, costs, rank consistency, ancestor masks, stop rules and duplicate children. `mg_tree_validate_sources(plan,p,ids,scores)` also checks token membership and the rank mapping. Neither function recomputes search priority. Call them on injected or externally generated plans before encoding verification. The root has parent and rank −1, depth zero and mask one. Positions use start plus depth. Masks include the row itself.

Both planners select edges by increasing (cost, depth, parent row, token ID, source rank). Each expanded parent contributes at most 16 edges. A fixed queue of 15 × 16 slots covers all insertions even before subtracting consumed edges. Scores use a per-parent max subtraction before log-sum-exp. The CPU and Metal FP32 variants use the same four pairings for the exponential sum. The diagnostic `mg_tree_build_reference` uses double inputs and returns separate double costs. Preserve the original fixture precision there. Library exp/log rounding can change close rankings. Compare the selected rows and path exactly and report the first different edge. Reinject a fixed plan to distinguish a ranking change from a verifier change.

For the split C7 control, `mg_tree_build_chain` requires N=7 and retains the first maximum in Top16 order. It fills all seven proposals even after a predicted stop. Pass `true` as the trailing chain argument to validation and walk **only** for this control. The validator requires a linear parent sequence. A target stop still terminates the walk immediately.

## Device dispatch

Use one 32-thread SIMD group, one threadgroup in the grid, and one nonoverlapping buffer slice per binding. Validate slice lengths **before encoding**. Metal pointer arguments do not convey their available allocation length. Check the pipeline's execution width and threadgroup limit. Keep each buffer alive until all consumers have completed.

| mg_tree_build binding | Input or output |
|---|---|
| 0 | device const int* ids |
| 1 | device const float* scores |
| 2 | device TreePlan& out |
| 3 | constant TreePlanParams& params |

Order score production, build, then verification with separate dispatches and appropriate buffer barriers. There is no CPU readback between these stages. `mg_tree_ready(plan, expected_rows)` is a cheap publication guard for the trusted device builder. Consumers must also bound each row and check slot, request generation and round ownership. A zeroed plan is invalid. Require valid == 1, error == 0 and rows == M. A failed build clears every row and cost. Invalidate reusable status before submission and discard results of failed or cancelled commands.

Malformed parameters, stopped anchors, out-of-range or duplicate level IDs, and nonfinite scores anywhere, including unselected parents, reject the round. A finite extreme score pair may overflow subtraction or accumulated cost during expansion. This returns `kMgTreeCostOverflow`. Ordinary exponential underflow to zero is valid because the maximum contributes one. The error field contains an `MgTreeError` code. Every failed walk clears count, path and output. No failed or empty result authorizes a persistent KV or tap write.

The decision's path contains consumed input rows, starting at row zero. Its output contains the respective predictions, including any stop. The last prediction has no corresponding committed input yet. For the synthetic fork7 path [0, 2, 4, 6], gather inputs [42, 101, 117, 133] and emit [101, 117, 133, 999]. Use decision.count for path length and committed writes. A first-token miss still consumes the root. Publish slot state only after successful gather, context commit and completion checks.

## Reproduction

On macOS, run `make test-mg-tree` for the CPU fixture suite and, when
the command-line Metal compiler is available, the standalone device
suite. The regular `make test` target includes both checks under the
same conditions. Use `make tests/test_mg_tree_plan` and run that binary
directly on a build host without a GPU.

Run from the source root. These tests require only synthetic fixtures. The small `muse_glimmer_tree_plan` case runs through the existing host harness. The standalone checks below use the supplied compact `tests/fixtures/tree_vectors.json` without regenerating expected objects from the new planner.

```sh
mkdir -p build/tree
c++ -std=c++20 -O2 -fno-fast-math -Isrc tests/test_mg_tree_plan.cpp -o build/tree/cpu
build/tree/cpu
python3 -B tools/mg_tree_plan_oracle.py --binary build/tree/cpu --seed 1760 --count 10000
```

The CPU comparison streams 5,000 N7 and 5,000 N15 random trees with three independent walk checks each. Exact ties, unsorted candidate IDs, row offsets and stops are included. The C++ negative suite exercises malformed sizes, unused bad scores, overflow, rank and mask corruption, cycles, all eight stop positions and limits 1 through 9. An intentional one-ULP test has a score gap of 2⁻²⁴. Adding the FP32 normalizer rounds away this gap and changes the first edge. The test requires this difference and checks both fixed paths, separately from the exact randomized comparisons.

On a compatible Mac, the optional diagnostic walk reads the device-built plan in the same command buffer. It also accepts an injected fixed plan. This smoke suite covers the four fixtures, all 16 walk queries, canaries with nonzero offsets, malformed inputs, the C7 stop control, near-tie replay and 64 additional CPU/device comparisons. It does not load model weights.

```sh
clang++ -std=c++20 -O2 -fno-fast-math -fobjc-arc -Isrc tests/test_mg_tree_metal.mm \
    -framework Metal -framework Foundation -o build/tree/metal
for std in 3.1 4.0; do
    xcrun -sdk macosx metal -std=metal"$std" -O2 -fno-fast-math \
        -DWARPGRID_MG_TREE_TEST_WALK=1 -c src/models/muse_glimmer/metal/tree_plan.metal \
        -o build/tree/plan.air &&
    xcrun -sdk macosx metallib build/tree/plan.air -o build/tree/plan.metallib &&
    build/tree/metal build/tree/plan.metallib || exit 1
done
```

Passing planner tests alone says nothing about live target logits, sibling isolation, retained KV and taps, cancellation, end-to-end latency or throughput. Those require independent model-level checks.
