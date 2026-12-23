#pragma once

// Portable DF2 Top16 planner. Keep the wire declarations and checks in
// metal/tree_plan.metal in sync. The storage belongs to a single round.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>

namespace ink {

inline constexpr uint32_t kMgTreeWidth = 16;
inline constexpr uint32_t kMgTreeDraftDepth = 7;
inline constexpr uint32_t kMgTreeIdCount = kMgTreeWidth * kMgTreeDraftDepth;
inline constexpr uint32_t kMgTreeScoreCount =
    kMgTreeWidth + (kMgTreeDraftDepth - 1) * kMgTreeWidth * kMgTreeWidth;
inline constexpr uint32_t kMgTreeMaxRows = 32;
inline constexpr uint32_t kMgTreeMaxStops = 8;
inline constexpr uint32_t kMgTreeMaxBudget = 15;
inline constexpr uint32_t kMgTreeBuildThreads = 32;

enum MgTreeError : uint32_t {
    kMgTreeOk = 0, kMgTreeBadParams = 1, kMgTreeBadSize = 2, kMgTreeBadId = 3,
    kMgTreeDuplicateId = 4, kMgTreeNonfinite = 5, kMgTreeCostOverflow = 6,
    kMgTreeExhausted = 7, kMgTreeBadPlan = 8, kMgTreeBadTarget = 9,
    kMgTreeBadLaunch = 10, kMgTreeStopAnchor = 11,
};

struct TreePlanParams {
    int32_t anchor;
    uint32_t vocab_size, budget, draft_depth, stop_count;
    int32_t stop_ids[kMgTreeMaxStops];
};

struct TreeNode {
    int32_t token, parent, depth, source_rank;
    uint32_t ancestors_lo, ancestors_hi;
};

struct TreePlan {
    uint32_t rows, max_depth, budget, draft_depth;
    TreeNode node[kMgTreeMaxRows];
    uint32_t valid, error;
    float cost[kMgTreeMaxRows];
};

struct TreeDecision {
    uint32_t count;
    uint32_t path[kMgTreeMaxRows];
    int32_t output[kMgTreeMaxRows];
    uint32_t valid, error;
};

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(kMgTreeIdCount == 112 && kMgTreeScoreCount == 1552);
static_assert(kMgTreeMaxBudget + 1 <= kMgTreeMaxRows && kMgTreeMaxRows <= 32);
static_assert(std::is_standard_layout_v<TreePlanParams> && std::is_trivially_copyable_v<TreePlanParams>);
static_assert(std::is_standard_layout_v<TreeNode> && std::is_trivially_copyable_v<TreeNode>);
static_assert(std::is_standard_layout_v<TreePlan> && std::is_trivially_copyable_v<TreePlan>);
static_assert(std::is_standard_layout_v<TreeDecision> && std::is_trivially_copyable_v<TreeDecision>);
static_assert(sizeof(TreePlanParams) == 52 && alignof(TreePlanParams) == 4 &&
              offsetof(TreePlanParams, vocab_size) == 4 && offsetof(TreePlanParams, budget) == 8 &&
              offsetof(TreePlanParams, draft_depth) == 12 && offsetof(TreePlanParams, stop_count) == 16 &&
              offsetof(TreePlanParams, stop_ids) == 20);
static_assert(sizeof(TreeNode) == 24 && alignof(TreeNode) == 4 &&
              offsetof(TreeNode, parent) == 4 && offsetof(TreeNode, depth) == 8 &&
              offsetof(TreeNode, source_rank) == 12 && offsetof(TreeNode, ancestors_lo) == 16 &&
              offsetof(TreeNode, ancestors_hi) == 20);
static_assert(sizeof(TreePlan) == 920 && alignof(TreePlan) == 4 &&
              offsetof(TreePlan, max_depth) == 4 && offsetof(TreePlan, budget) == 8 &&
              offsetof(TreePlan, draft_depth) == 12 && offsetof(TreePlan, node) == 16 &&
              offsetof(TreePlan, valid) == 784 && offsetof(TreePlan, error) == 788 &&
              offsetof(TreePlan, cost) == 792);
static_assert(sizeof(TreeDecision) == 268 && alignof(TreeDecision) == 4 &&
              offsetof(TreeDecision, path) == 4 && offsetof(TreeDecision, output) == 132 &&
              offsetof(TreeDecision, valid) == 260 && offsetof(TreeDecision, error) == 264);

namespace mg_tree_detail {

inline bool token_ok(int32_t id, const TreePlanParams& p) {
    return id >= 0 && uint32_t(id) < p.vocab_size;
}

inline bool stopped(int32_t id, const TreePlanParams& p) {
    for (uint32_t i = 0; i < p.stop_count; ++i)
        if (p.stop_ids[i] == id) return true;
    return false;
}

inline uint32_t parameters(const TreePlanParams& p, bool chain) {
    if (p.draft_depth != kMgTreeDraftDepth || (p.budget != 7 && (chain || p.budget != 15)) ||
        p.vocab_size < kMgTreeWidth || p.vocab_size > uint32_t(INT32_MAX) ||
        p.stop_count > kMgTreeMaxStops) return kMgTreeBadParams;
    if (!token_ok(p.anchor, p)) return kMgTreeBadId;
    for (uint32_t i = 0; i < p.stop_count; ++i)
        if (!token_ok(p.stop_ids[i], p)) return kMgTreeBadId;
    return stopped(p.anchor, p) ? kMgTreeStopAnchor : kMgTreeOk;
}

inline bool finite(float x) {
    return (std::bit_cast<uint32_t>(x) & 0x7f800000u) != 0x7f800000u;
}
inline bool finite(double x) {
    return (std::bit_cast<uint64_t>(x) & 0x7ff0000000000000ull) != 0x7ff0000000000000ull;
}

template<class Real>
inline uint32_t inputs(const TreePlanParams& p, std::span<const int32_t> ids,
                       std::span<const Real> scores, bool chain) {
    if (const auto error = parameters(p, chain)) return error;
    if (ids.size() != kMgTreeIdCount || scores.size() != kMgTreeScoreCount) return kMgTreeBadSize;
    for (int32_t id : ids)
        if (!token_ok(id, p)) return kMgTreeBadId;
    for (uint32_t i = 0; i < ids.size(); ++i)
        for (uint32_t j = i / kMgTreeWidth * kMgTreeWidth; j < i; ++j)
            if (ids[i] == ids[j]) return kMgTreeDuplicateId;
    // Even an unvisited parent row must be valid selector output.
    for (Real value : scores)
        if (!finite(value)) return kMgTreeNonfinite;
    return kMgTreeOk;
}

// Parent depth d selects level d. The parent's rank within its own level
// selects one conditional row. At depth zero there is only the root row.
inline uint32_t offset(const TreeNode& parent) {
    if (!parent.depth) return 0;
    return kMgTreeWidth * (1 + (uint32_t(parent.depth) - 1) * kMgTreeWidth +
                           uint32_t(parent.source_rank));
}

template<class Real>
inline uint32_t first_max(const Real* scores) {
    uint32_t best = 0;
    for (uint32_t j = 1; j < kMgTreeWidth; ++j)
        if (scores[j] > scores[best]) best = j;
    return best;
}

// Same four pairings as the two 16-lane Metal reductions.
inline float sum_terms(float* terms) {
    for (uint32_t stride = 8; stride; stride /= 2)
        for (uint32_t j = 0; j < stride; ++j) terms[j] += terms[j + stride];
    return terms[0];
}

// The offline oracle sums exponentials with math.fsum. Retain roundoff
// in a short nonoverlapping expansion, then round the leading sum once.
inline double sum_terms(double* terms) {
    double parts[kMgTreeWidth];
    uint32_t count = 0;
    for (uint32_t i = 0; i < kMgTreeWidth; ++i) {
        double carry = terms[i];
        uint32_t kept = 0;
        for (uint32_t j = 0; j < count; ++j) {
            double other = parts[j];
            if (std::abs(other) > std::abs(carry)) std::swap(other, carry);
            const double total = carry + other;
            const double residue = other - (total - carry);
            if (residue != 0) parts[kept++] = residue;
            carry = total;
        }
        parts[kept++] = carry;
        count = kept;
    }
    double result = parts[--count];
    while (count) {
        const double part = parts[--count];
        const double total = result + part;
        const double residue = part - (total - result);
        result = total;
        if (residue == 0) continue;
        // A lower component can resolve an exact halfway case.
        if (count && std::signbit(residue) == std::signbit(parts[count-1])) {
            const double adjustment = 2 * residue;
            if ((result + adjustment) - result == adjustment) result += adjustment;
        }
        break;
    }
    return result;
}

template<class Real>
struct Edge {
    Real cost;
    uint32_t depth, parent;
    int32_t token;
    uint32_t rank;
    bool operator>(const Edge& b) const {
        if (cost != b.cost) return cost > b.cost;
        if (depth != b.depth) return depth > b.depth;
        if (parent != b.parent) return parent > b.parent;
        if (token != b.token) return token > b.token;
        return rank > b.rank;
    }
};

template<class Real, bool Chain>
inline bool build(TreePlan& out, const TreePlanParams& p, std::span<const int32_t> ids,
                  std::span<const Real> scores, Real* precise_costs) {
    auto reject = [&](uint32_t error) {
        out = {};
        out.error = error;
        return false;
    };
    if (const auto error = inputs(p, ids, scores, Chain)) return reject(error);

    // Only the first N parents can be expanded before the Nth pop.
    // There are at most 16*N inserted edges, including consumed edges.
    std::array<Edge<Real>, Chain ? 1 : kMgTreeMaxBudget*kMgTreeWidth> queue;
    auto later = [](const Edge<Real>& a, const Edge<Real>& b) { return a > b; };
    uint32_t size = 0;
    out = {};
    out.budget = p.budget;
    out.draft_depth = p.draft_depth;
    out.node[0] = {p.anchor, -1, 0, -1, 1u, 0u};
    Real selected_cost = 0;
    if (precise_costs) precise_costs[0] = 0;

    for (uint32_t index = 1; index <= p.budget; ++index) {
        const auto& parent = out.node[index-1];
        if (uint32_t(parent.depth) < p.draft_depth && (Chain || !stopped(parent.token, p))) {
            const Real* row = scores.data() + offset(parent);
            const uint32_t first = first_max(row);
            const Real best = row[first];
            Real terms[kMgTreeWidth];
            for (uint32_t rank = 0; rank < kMgTreeWidth; ++rank) {
                const Real gap = best - row[rank];
                if (!finite(gap)) return reject(kMgTreeCostOverflow);
                terms[rank] = std::exp(-gap);
            }
            const Real base = selected_cost + std::log(sum_terms(terms));
            for (uint32_t rank = 0; rank < kMgTreeWidth; ++rank) {
                const Real cost = base + (best - row[rank]);
                if (!finite(cost) || cost > std::numeric_limits<float>::max())
                    return reject(kMgTreeCostOverflow);
                if constexpr (Chain) {
                    // The C7 split control follows W14's first maximum even
                    // after a predicted stop. The walk still stops normally.
                    if (rank != first) continue;
                }
                if (size == queue.size()) return reject(kMgTreeExhausted);
                const int32_t token = ids[uint32_t(parent.depth) * kMgTreeWidth + rank];
                queue[size++] = {cost, uint32_t(parent.depth) + 1, index - 1, token, rank};
                if constexpr (!Chain) std::push_heap(queue.begin(), queue.begin() + size, later);
            }
        }
        if (!size) return reject(kMgTreeExhausted);
        if constexpr (!Chain) std::pop_heap(queue.begin(), queue.begin() + size, later);
        const auto chosen = queue[--size];
        selected_cost = chosen.cost;
        out.node[index] = {chosen.token, int32_t(chosen.parent), int32_t(chosen.depth),
                           int32_t(chosen.rank), out.node[chosen.parent].ancestors_lo | (1u << index), 0u};
        out.max_depth = std::max(out.max_depth, chosen.depth);
        out.cost[index] = float(selected_cost);
        if (precise_costs) precise_costs[index] = selected_cost;
    }
    out.rows = p.budget + 1;
    out.valid = 1;
    return true;
}

} // namespace mg_tree_detail

// All builders require non-overlapping buffers. An invalid plan always has
// zero rows. Test valid as well as error, since zeroed storage is not a plan.
inline bool mg_tree_build(TreePlan& out, const TreePlanParams& p, std::span<const int32_t> ids,
                          std::span<const float> scores) {
    return mg_tree_detail::build<float, false>(out, p, ids, scores, nullptr);
}

inline bool mg_tree_build_chain(TreePlan& out, const TreePlanParams& p, std::span<const int32_t> ids,
                                std::span<const float> scores) {
    return mg_tree_detail::build<float, true>(out, p, ids, scores, nullptr);
}

// Preserve the JSON fixture precision until after search. For a live trace
// promote float inputs to double; do not regenerate the selector scores.
inline bool mg_tree_build_reference(TreePlan& out, const TreePlanParams& p,
                                    std::span<const int32_t> ids, std::span<const double> scores,
                                    std::span<double> costs) {
    if (costs.size() <= p.budget) {
        out = {};
        out.error = kMgTreeBadSize;
        return false;
    }
    return mg_tree_detail::build<double, false>(out, p, ids, scores, costs.data());
}

inline bool mg_tree_validate(const TreePlan& plan, const TreePlanParams& p, bool chain = false) {
    using namespace mg_tree_detail;
    if (parameters(p, chain) || plan.valid != 1 || plan.error || plan.rows != p.budget + 1 ||
        plan.budget != p.budget || plan.draft_depth != p.draft_depth ||
        plan.max_depth > p.draft_depth) return false;
    const auto& root = plan.node[0];
    if (root.token != p.anchor || root.parent != -1 || root.depth != 0 || root.source_rank != -1 ||
        root.ancestors_lo != 1u || root.ancestors_hi || plan.cost[0] != 0) return false;
    uint32_t deepest = 0;
    for (uint32_t i = 1; i < plan.rows; ++i) {
        const auto& node = plan.node[i];
        if (!token_ok(node.token, p) || uint32_t(node.parent) >= i ||
            uint32_t(node.source_rank) >= kMgTreeWidth || uint32_t(node.depth) > p.draft_depth ||
            node.ancestors_hi || !mg_tree_detail::finite(plan.cost[i]) ||
            plan.cost[i] < plan.cost[i-1]) return false;
        const auto& parent = plan.node[node.parent];
        if (node.depth != parent.depth + 1 ||
            node.ancestors_lo != (parent.ancestors_lo | (1u << i)) ||
            (chain ? uint32_t(node.parent) != i-1 : stopped(parent.token, p))) return false;
        for (uint32_t j = 1; j < i; ++j) {
            const auto& prior = plan.node[j];
            if (node.depth != prior.depth) continue;
            // Each level owns one rank-to-ID map shared across parents.
            if ((node.token == prior.token) != (node.source_rank == prior.source_rank) ||
                (node.parent == prior.parent && node.token == prior.token)) return false;
        }
        deepest = std::max(deepest, uint32_t(node.depth));
    }
    return deepest == plan.max_depth;
}

// Stronger rank provenance check for readback, injected plans and C7 split.
// A structurally valid tree can be intentionally injected without requiring
// that the planner under test independently reproduce its ranking.
inline bool mg_tree_validate_sources(const TreePlan& plan, const TreePlanParams& p,
                                     std::span<const int32_t> ids, std::span<const float> scores,
                                     bool chain = false) {
    using namespace mg_tree_detail;
    if (!mg_tree_validate(plan, p, chain) || inputs(p, ids, scores, chain)) return false;
    for (uint32_t i = 1; i < plan.rows; ++i) {
        const auto& node = plan.node[i];
        if (ids[uint32_t(node.depth - 1) * kMgTreeWidth + uint32_t(node.source_rank)] != node.token)
            return false;
        if (chain && first_max(scores.data() + offset(plan.node[i-1])) != uint32_t(node.source_rank))
            return false;
    }
    return true;
}

// Target IDs are indexed by verification row, not acceptance order.
// An EOS prediction consumes its predicting input row, never the EOS child.
inline bool mg_tree_walk(TreeDecision& out, const TreePlan& plan, const TreePlanParams& p,
                         std::span<const int32_t> target_ids, uint32_t remaining, bool chain = false) {
    out = {};
    if (!mg_tree_validate(plan, p, chain)) {
        out.error = kMgTreeBadPlan;
        return false;
    }
    if (!remaining || target_ids.size() < plan.rows) {
        out.error = kMgTreeBadSize;
        return false;
    }
    for (uint32_t i = 0; i < plan.rows; ++i) {
        if (!mg_tree_detail::token_ok(target_ids[i], p)) {
            out.error = kMgTreeBadTarget;
            return false;
        }
    }
    uint32_t current = 0;
    for (;;) {
        const auto token = target_ids[current];
        out.path[out.count] = current;
        out.output[out.count++] = token;
        if (mg_tree_detail::stopped(token, p) || out.count == remaining) break;
        uint32_t child = current + 1;
        while (child < plan.rows && (plan.node[child].parent != int32_t(current) ||
                                     plan.node[child].token != token)) ++child;
        if (child == plan.rows) break;
        current = child;
    }
    out.valid = 1;
    return true;
}

} // namespace ink
