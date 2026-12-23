#ifndef WARPGRID_MG_TREE_PLAN_METAL
#define WARPGRID_MG_TREE_PLAN_METAL

#include <metal_stdlib>
using namespace metal;

// Wire ABI mirrored by tree_plan.hpp. All storage is private to one round.
constant uint kMgTreeWidth = 16u;
constant uint kMgTreeDraftDepth = 7u;
constant uint kMgTreeIdCount = 112u;
constant uint kMgTreeScoreCount = 1552u;
constant uint kMgTreeMaxRows = 32u;
constant uint kMgTreeMaxStops = 8u;
constant uint kMgTreeMaxBudget = 15u;
constant uint kMgTreeBuildThreads = 32u;

enum MgTreeError : uint {
    kMgTreeOk = 0, kMgTreeBadParams = 1, kMgTreeBadSize = 2, kMgTreeBadId = 3,
    kMgTreeDuplicateId = 4, kMgTreeNonfinite = 5, kMgTreeCostOverflow = 6,
    kMgTreeExhausted = 7, kMgTreeBadPlan = 8, kMgTreeBadTarget = 9,
    kMgTreeBadLaunch = 10, kMgTreeStopAnchor = 11,
};

struct TreePlanParams {
    int anchor;
    uint vocab_size, budget, draft_depth, stop_count;
    int stop_ids[kMgTreeMaxStops];
};

struct TreeNode {
    int token, parent, depth, source_rank;
    uint ancestors_lo, ancestors_hi;
};

struct TreePlan {
    uint rows, max_depth, budget, draft_depth;
    TreeNode node[kMgTreeMaxRows];
    uint valid, error;
    float cost[kMgTreeMaxRows];
};

struct TreeDecision {
    uint count;
    uint path[kMgTreeMaxRows];
    int output[kMgTreeMaxRows];
    uint valid, error;
};

static_assert(sizeof(TreePlanParams) == 52 && alignof(TreePlanParams) == 4 &&
              __builtin_offsetof(TreePlanParams, stop_ids) == 20, "tree params ABI");
static_assert(sizeof(TreeNode) == 24 && alignof(TreeNode) == 4 &&
              __builtin_offsetof(TreeNode, ancestors_lo) == 16, "tree node ABI");
static_assert(sizeof(TreePlan) == 920 && alignof(TreePlan) == 4 &&
              __builtin_offsetof(TreePlan, node) == 16 && __builtin_offsetof(TreePlan, valid) == 784 &&
              __builtin_offsetof(TreePlan, cost) == 792, "tree plan ABI");
static_assert(sizeof(TreeDecision) == 268 && alignof(TreeDecision) == 4 &&
              __builtin_offsetof(TreeDecision, output) == 132 &&
              __builtin_offsetof(TreeDecision, valid) == 260, "tree decision ABI");

inline bool mg_tree_finite(float value) {
    return (as_type<uint>(value) & 0x7f800000u) != 0x7f800000u;
}

inline bool mg_tree_stop(int token, constant TreePlanParams& p) {
    for (uint i = 0; i < p.stop_count; ++i)
        if (p.stop_ids[i] == token) return true;
    return false;
}

inline uint mg_tree_params_error(constant TreePlanParams& p, bool chain) {
    if (p.draft_depth != kMgTreeDraftDepth || (p.budget != 7u && (chain || p.budget != 15u)) ||
        p.vocab_size < kMgTreeWidth || p.vocab_size > 0x7fffffffu || p.stop_count > kMgTreeMaxStops)
        return kMgTreeBadParams;
    if (uint(p.anchor) >= p.vocab_size) return kMgTreeBadId;
    for (uint i = 0; i < p.stop_count; ++i)
        if (uint(p.stop_ids[i]) >= p.vocab_size) return kMgTreeBadId;
    return mg_tree_stop(p.anchor, p) ? kMgTreeStopAnchor : kMgTreeOk;
}

// Fast publication guard for a plan written by this builder. Injected plans
// must first pass full structural validation on CPU or a separate dispatch.
inline bool mg_tree_ready(device const TreePlan& plan, uint expected_rows) {
    return (expected_rows == 8u || expected_rows == 16u) &&
           plan.valid == 1u && plan.error == 0u && plan.rows == expected_rows &&
           plan.budget == expected_rows - 1u && plan.draft_depth == kMgTreeDraftDepth &&
           plan.max_depth > 0u && plan.max_depth <= kMgTreeDraftDepth;
}

// Host binds exactly one uint-aligned slice for each input. IDs and scores
// require at least 112 and 1552 elements, respectively. One SIMD group owns
// the entire queue. Never index an output using an unchecked budget or rank.
kernel void mg_tree_build(device const int* ids [[buffer(0)]],
                          device const float* scores [[buffer(1)]],
                          device TreePlan& out [[buffer(2)]],
                          constant TreePlanParams& p [[buffer(3)]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint local_id [[thread_index_in_threadgroup]],
                          uint simd_width [[threads_per_simdgroup]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint3 grid [[threadgroups_per_grid]],
                          uint3 shape [[threads_per_threadgroup]]) {
    if (any(group != uint3(0u))) return;
    if (simd_width != kMgTreeBuildThreads || any(grid != uint3(1u)) ||
        any(shape != uint3(kMgTreeBuildThreads, 1u, 1u))) {
        if (!local_id) {
            out = TreePlan{};
            out.error = kMgTreeBadLaunch;
        }
        return;
    }

    uint error = mg_tree_params_error(p, false);
    if (!error) {
        bool invalid_id = false, duplicate = false, bad_score = false;
        for (uint i = lane; i < kMgTreeIdCount; i += kMgTreeBuildThreads) {
            const int id = ids[i];
            invalid_id |= uint(id) >= p.vocab_size;
            for (uint j = i & ~15u; j < i; ++j) duplicate |= ids[j] == id;
        }
        for (uint i = lane; i < kMgTreeScoreCount; i += kMgTreeBuildThreads)
            bad_score |= !mg_tree_finite(scores[i]);
        if (simd_any(invalid_id)) error = kMgTreeBadId;
        else if (simd_any(duplicate)) error = kMgTreeDuplicateId;
        else if (simd_any(bad_score)) error = kMgTreeNonfinite;
    }

    // At most 15 expansions of 16 edges. Slot 16*p+r belongs to parent p
    // and rank r. Nonnegative FP32 costs compare in IEEE unsigned bit order.
    // The all-ones sentinel denotes a consumed or unexpanded edge.
    threadgroup uint edges[kMgTreeMaxBudget*kMgTreeWidth];
    threadgroup uint masks[kMgTreeMaxBudget];
    threadgroup uint depths[kMgTreeMaxBudget];
    const uint none = 0xffffffffu;
    const uint rank = lane & 15u;
    TreeNode current = {p.anchor, -1, 0, -1, 1u, 0u};
    TreeNode mine = lane ? TreeNode{} : current;
    float current_cost = 0.0f, my_cost = 0.0f;
    uint deepest = 0u;
    for (uint index = 1u; !error && index <= p.budget; ++index) {
        const uint parent = index - 1u;
        uint pushed = none;
        if (uint(current.depth) < kMgTreeDraftDepth && !mg_tree_stop(current.token, p)) {
            const uint offset = current.depth == 0 ? 0u :
                16u * (1u + (uint(current.depth) - 1u) * 16u + uint(current.source_rank));
            const float score = scores[offset + rank];
            const float gap = simd_max(score) - score;
            float sum = precise::exp(-gap);
            sum += simd_shuffle_xor(sum, 8u);
            sum += simd_shuffle_xor(sum, 4u);
            sum += simd_shuffle_xor(sum, 2u);
            sum += simd_shuffle_xor(sum, 1u);
            const float cost = (current_cost + precise::log(sum)) + gap;
            if (simd_any(!mg_tree_finite(gap) || !mg_tree_finite(cost) || cost < 0.0f)) {
                error = kMgTreeCostOverflow;
                break;
            }
            pushed = cost == 0.0f ? 0u : as_type<uint>(cost);
        }
        if (lane < kMgTreeWidth) edges[parent*16u + lane] = pushed;
        if (!lane) {
            masks[parent] = current.ancestors_lo;
            depths[parent] = uint(current.depth) + 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // One lane owns at most one rank of any given parent. It can first
        // resolve (cost, depth, parent) locally and postpone reading token IDs
        // until the globally winning parent is known.
        uint cheapest = none, key = none;
        for (uint slot = lane; slot < index*16u; slot += kMgTreeBuildThreads) {
            const uint value = edges[slot], owner = slot / 16u;
            const uint order = (depths[owner] << 5u) | owner;
            if (value < cheapest || (value == cheapest && order < key)) {
                cheapest = value;
                key = order;
            }
        }
        const uint best = simd_min(cheapest);
        const uint order = simd_min(cheapest == best ? key : none);
        if (best == none) {
            error = kMgTreeExhausted;
            break;
        }
        const uint owner = order & 31u, depth = order >> 5u;
        if (owner >= index || depth == 0u || depth > p.draft_depth) {
            error = kMgTreeBadPlan;
            break;
        }
        const bool tied = cheapest == best && key == order;
        const uint token = tied ? uint(ids[(depth - 1u)*16u + rank]) : none;
        const uint winner = simd_min(token);
        const uint chosen_rank = simd_min(token == winner ? rank : none);
        if (winner >= p.vocab_size || chosen_rank >= 16u) {
            error = kMgTreeBadPlan;
            break;
        }
        const uint chosen = owner*16u + chosen_rank;
        if (lane == (chosen & 31u)) edges[chosen] = none;
        current = TreeNode{int(winner), int(owner), int(depth), int(chosen_rank),
                           masks[owner] | (1u << index), 0u};
        current_cost = as_type<float>(best);
        deepest = max(deepest, depth);
        if (index == lane) {
            mine = current;
            my_cost = current_cost;
        }
    }

    out.node[lane] = error ? TreeNode{} : mine;
    out.cost[lane] = error ? 0.0f : my_cost;
    if (!lane) {
        out.rows = error ? 0u : p.budget + 1u;
        out.budget = error ? 0u : p.budget;
        out.draft_depth = error ? 0u : p.draft_depth;
        out.max_depth = error ? 0u : deepest;
        out.error = error;
        out.valid = error ? 0u : 1u;
    }
}

// Diagnostic-only validation shared by the standalone walk and the optional
// conditional gather. The ordinary builder is independent of both.
#if defined(WARPGRID_MG_TREE_TEST_WALK) || (__METAL_VERSION__ >= 400 && defined(MG_TREE_KERNELS))
inline bool mg_tree_validate_device(device const TreePlan& plan, constant TreePlanParams& p, bool chain) {
    if (mg_tree_params_error(p, chain) || !mg_tree_ready(plan, p.budget + 1u)) return false;
    const TreeNode root = plan.node[0];
    if (root.token != p.anchor || root.parent != -1 || root.depth != 0 || root.source_rank != -1 ||
        root.ancestors_lo != 1u || root.ancestors_hi || plan.cost[0] != 0.0f) return false;
    uint deepest = 0u;
    for (uint i = 1u; i < plan.rows; ++i) {
        const TreeNode node = plan.node[i];
        if (uint(node.token) >= p.vocab_size || uint(node.parent) >= i ||
            uint(node.source_rank) >= kMgTreeWidth || uint(node.depth) > p.draft_depth ||
            node.ancestors_hi || !mg_tree_finite(plan.cost[i]) || plan.cost[i] < plan.cost[i-1])
            return false;
        const TreeNode parent = plan.node[node.parent];
        if (node.depth != parent.depth + 1 ||
            node.ancestors_lo != (parent.ancestors_lo | (1u << i)) ||
            (chain ? uint(node.parent) != i-1u : mg_tree_stop(parent.token, p))) return false;
        for (uint j = 1u; j < i; ++j) {
            const TreeNode prior = plan.node[j];
            if (node.depth != prior.depth) continue;
            if ((node.token == prior.token) != (node.source_rank == prior.source_rank) ||
                (node.parent == prior.parent && node.token == prior.token)) return false;
        }
        deepest = max(deepest, uint(node.depth));
    }
    return deepest == plan.max_depth;
}

// Caller has validated the complete plan and zeroed the decision.
inline void mg_tree_walk_validated(device const TreePlan& plan,
                                   device const int* target_ids,
                                   device TreeDecision& out,
                                   constant TreePlanParams& p, uint remaining) {
    if (!remaining) {
        out.error = kMgTreeBadSize;
        return;
    }
    for (uint i = 0u; i < plan.rows; ++i) {
        if (uint(target_ids[i]) >= p.vocab_size) {
            out.error = kMgTreeBadTarget;
            return;
        }
    }
    uint current = 0u, count = 0u;
    for (;;) {
        const int token = target_ids[current];
        out.path[count] = current;
        out.output[count++] = token;
        if (mg_tree_stop(token, p) || count == remaining) break;
        uint child = current + 1u;
        while (child < plan.rows && (plan.node[child].parent != int(current) ||
                                     plan.node[child].token != token)) ++child;
        if (child == plan.rows) break;
        current = child;
    }
    out.count = count;
    out.valid = 1u;
}

#ifdef WARPGRID_MG_TREE_TEST_WALK
// flags.x is remaining and flags.y is the C7 split control.
kernel void mg_tree_walk(device const TreePlan& plan [[buffer(0)]],
                         device const int* target_ids [[buffer(1)]],
                         device TreeDecision& out [[buffer(2)]],
                         constant TreePlanParams& p [[buffer(3)]],
                         constant uint2& flags [[buffer(4)]],
                         uint3 gid [[thread_position_in_grid]]) {
    if (any(gid != uint3(0u))) return;
    out = TreeDecision{};
    if (flags.y > 1u || !mg_tree_validate_device(plan, p, flags.y == 1u)) {
        out.error = kMgTreeBadPlan;
        return;
    }
    mg_tree_walk_validated(plan, target_ids, out, p, flags.x);
}
#endif

#if __METAL_VERSION__ >= 400 && defined(MG_TREE_KERNELS)
#include "tree_walk.metal"
#endif
#endif

#endif
