#pragma once

// Shared test-only reader. Expectations come from mg_tree_replay.py,
// independently of both planners. Only the synthetic fixtures are persisted.
#include "json.hpp"
#include "models/muse_glimmer/tree_plan.hpp"
#include <array>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace mg_tree_test {
using namespace ink;

inline void expect(bool condition, const char* label) {
    if (!condition) throw std::runtime_error(label);
}

inline int32_t number(const json::Value& value) {
    int32_t n = value.as_int(INT32_MIN);
    expect(value.is_number() && n >= 0 && double(n) == value.num, "expected nonnegative integer");
    return n;
}

struct Inputs {
    TreePlanParams params{};
    std::array<int32_t, kMgTreeIdCount> ids{};
    std::array<float, kMgTreeScoreCount> scores{};
};

struct Walk {
    uint32_t remaining = 0;
    std::array<int32_t, kMgTreeMaxRows> targets{};
    TreeDecision expected{};
};

struct Fixture {
    std::string name;
    Inputs input{};
    std::array<double, kMgTreeScoreCount> scores{};
    std::array<double, kMgTreeMaxRows> costs{};
    std::array<int32_t, kMgTreeDraftDepth> chain{};
    TreePlan expected{};
    std::vector<Walk> checks;
};

inline Fixture parse(const json::Value& value) {
    Fixture f;
    f.name = value["name"].as_str();
    expect(!f.name.empty(), "missing case name");
    auto& p = f.input.params;
    p = {number(value["anchor"]), 202048u, uint32_t(number(value["k"])), kMgTreeDraftDepth, 0u, {}};
    expect(p.budget == 7 || p.budget == 15, "node budget");
    expect(value["stop_ids"].is_array() && value["stop_ids"].arr.size() <= kMgTreeMaxStops, "stop list");
    for (const auto& v : value["stop_ids"].arr) p.stop_ids[p.stop_count++] = number(v);
    size_t n = 0, m = 0;
    const auto& levels = value["levels"].arr;
    expect(levels.size() == kMgTreeDraftDepth, "draft depth");
    for (size_t d = 0; d < levels.size(); ++d) {
        const auto& level = levels[d];
        expect(level["ids"].arr.size() == kMgTreeWidth, "Top16 ID width");
        for (const auto& id : level["ids"].arr) f.input.ids[n++] = number(id);
        expect(level["scores"].arr.size() == (d ? kMgTreeWidth : 1u), "score row count");
        for (const auto& row : level["scores"].arr) {
            expect(row.arr.size() == kMgTreeWidth, "score width");
            for (const auto& v : row.arr) {
                expect(v.is_number() && std::isfinite(v.num), "nonfinite fixture score");
                f.scores[m] = v.num;
                f.input.scores[m++] = float(v.num);
            }
        }
    }
    expect(n == kMgTreeIdCount && m == kMgTreeScoreCount, "score layout");
    expect(value["chain"].arr.size() == kMgTreeDraftDepth, "chain length");
    for (size_t i = 0; i < f.chain.size(); ++i) f.chain[i] = number(value["chain"].arr[i]);

    const auto& nodes = value["nodes"].arr;
    expect(nodes.size() == p.budget + 1, "gold row count");
    auto& gold = f.expected;
    gold.rows = uint32_t(nodes.size());
    gold.budget = p.budget;
    gold.draft_depth = p.draft_depth;
    gold.valid = 1;
    for (uint32_t i = 0; i < gold.rows; ++i) {
        const auto& row = nodes[i];
        int token = number(row["token"]), depth = number(row["depth"]), rank = -1;
        expect(uint32_t(depth) <= p.draft_depth, "gold depth");
        if (i) {
            expect(depth > 0, "invalid nonroot depth");
            const auto& ids = levels[depth - 1]["ids"].arr;
            for (size_t j = 0; j < ids.size(); ++j)
                if (number(ids[j]) == token) rank = int(j);
            expect(rank != -1, "missing gold rank");
        }
        gold.max_depth = std::max(gold.max_depth, uint32_t(depth));
        gold.node[i] = {token, row["parent"].as_int(-2), depth, rank, uint32_t(number(row["ancestors"])), 0u};
        expect(row["cost"].is_number() && std::isfinite(row["cost"].num), "gold cost");
        f.costs[i] = row["cost"].num;
        gold.cost[i] = float(f.costs[i]);
    }
    for (const auto& q : value["checks"].arr) {
        auto& w = f.checks.emplace_back();
        w.remaining = uint32_t(number(q["remaining"]));
        const auto& truth = q["truth"].arr;
        const auto& path = q["path"].arr;
        const auto& output = q["output"].arr;
        expect(!path.empty() && path.size() <= kMgTreeDraftDepth+1 && path.size() <= w.remaining &&
               output.size() == path.size() && truth.size() >= path.size(), "gold path size");
        // The target predicts the next truth token at the input's depth.
        // No expected path is used to populate the by-row argmax array.
        for (uint32_t i = 0; i < gold.rows; ++i) {
            const auto d = size_t(gold.node[i].depth);
            w.targets[i] = d < truth.size() ? number(truth[d]) : 0;
        }
        w.expected.count = uint32_t(path.size());
        w.expected.valid = 1;
        for (uint32_t i = 0; i < w.expected.count; ++i) {
            w.expected.path[i] = uint32_t(number(path[i]));
            w.expected.output[i] = number(output[i]);
            expect(w.expected.output[i] == number(truth[i]), "gold output prefix");
        }
    }
    expect(!f.checks.empty(), "no gold walks");
    return f;
}

inline std::vector<Fixture> fixtures(const char* path) {
    std::ifstream file(path);
    expect(bool(file), "cannot open tree_vectors.json");
    auto json_data = json::parse(std::string(std::istreambuf_iterator<char>(file), {}));
    expect(json_data.arr.size() == 4, "expected four fixtures");
    std::vector<Fixture> result;
    const char* names[] = {"fork7","tie7","stop7","fork15"};
    for (const auto& v : json_data.arr) {
        auto f = parse(v);
        expect(f.name == names[result.size()] && f.checks.size() == 4, "wrong fixture or walk count");
        result.push_back(std::move(f));
    }
    return result;
}

struct Errors {
    double absolute = 0, relative = 0;
    void update(double actual, double expected, double tolerance) {
        const double diff = std::abs(actual - expected);
        expect(std::isfinite(actual) && diff <= tolerance * std::max(1.0, std::abs(expected)), "cost mismatch");
        absolute = std::max(absolute, diff);
        if (expected != 0) relative = std::max(relative, diff / std::abs(expected));
    }
};

inline bool same_node(const TreeNode& a, const TreeNode& b) {
    return a.token == b.token && a.parent == b.parent && a.depth == b.depth &&
           a.source_rank == b.source_rank && a.ancestors_lo == b.ancestors_lo && a.ancestors_hi == b.ancestors_hi;
}

inline void check_plan(const Fixture& f, const TreePlan& plan, Errors& errors, const double* costs = nullptr) {
    const auto& expected = f.expected;
    expect(plan.rows == expected.rows && plan.max_depth == expected.max_depth &&
           plan.budget == expected.budget && plan.draft_depth == expected.draft_depth &&
           plan.valid == 1 && !plan.error, "wrong plan metadata");
    for (uint32_t i = 0; i < plan.rows; ++i) {
        const auto& a = plan.node[i];
        const auto& b = expected.node[i];
        const double cost = costs ? costs[i] : double(plan.cost[i]);
        if (!same_node(a,b)) {
            std::fprintf(stderr, "%s first mismatch row=%u actual=(parent=%d,rank=%d,token=%d,cost=%.17g) "
                         "expected=(parent=%d,rank=%d,token=%d,cost=%.17g) gap=%.17g\n",
                         f.name.c_str(), i, a.parent, a.source_rank, a.token, cost, b.parent,
                         b.source_rank, b.token, f.costs[i], cost - f.costs[i]);
            throw std::runtime_error("different selected edge");
        }
        errors.update(cost, f.costs[i], costs ? 1e-12 : 5e-6);
    }
    expect(mg_tree_validate_sources(plan, f.input.params, f.input.ids, f.input.scores), "bad rank provenance");
}

inline void check_walk(const TreePlan& plan, const TreeDecision& got, const TreeDecision& expected) {
    expect(got.valid == 1 && !got.error && got.count == expected.count, "walk metadata");
    for (uint32_t j = 0; j < got.count; ++j) {
        const auto row = got.path[j];
        expect(row < plan.rows && row == expected.path[j] && got.output[j] == expected.output[j], "path/output");
        expect(plan.node[row].depth == int(j), "commit position");
        if (j) expect(plan.node[row].token == got.output[j-1] &&
                      plan.node[row].parent == int(got.path[j-1]), "shifted input");
    }
}

} // namespace mg_tree_test
