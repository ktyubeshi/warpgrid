// Portable CPU tests. Optional --oracle consumes synthetic JSONL only.
#include "mg_tree_cases.hpp"
#include <cstring>
#include <iostream>

namespace {
using namespace mg_tree_test;

struct Suite {
    Errors fp32, fp64;
    unsigned n7 = 0, n15 = 0, walks = 0;
    void check(const Fixture& f) {
        const auto& in = f.input;
        const auto& p = in.params;
        TreePlan ref{}, live{}, control{};
        std::array<double,kMgTreeMaxRows> costs{};
        expect(mg_tree_build_reference(ref,p,in.ids,f.scores,costs), "double build rejected");
        check_plan(f,ref,fp64,costs.data());
        expect(mg_tree_build(live,p,in.ids,in.scores), "float build rejected");
        check_plan(f,live,fp32);
        for (const auto& w : f.checks) {
            for (const auto* plan : {&ref,&live}) {
                TreeDecision decision{};
                expect(mg_tree_walk(decision,*plan,p,w.targets,w.remaining), "walk rejected");
                check_walk(*plan,decision,w.expected);
            }
            ++walks;
        }
        auto c = p;
        c.budget = 7;
        expect(mg_tree_build_chain(control,c,in.ids,in.scores) &&
               mg_tree_validate_sources(control,c,in.ids,in.scores,true), "chain invalid");
        for (unsigned i = 0; i < f.chain.size(); ++i)
            expect(control.node[i+1].token == f.chain[i], "chain token/rank mismatch");
        if (p.budget == 7) ++n7;
        else ++n15;
    }
    void report() const {
        std::printf("N7=%u N15=%u walks=%u FP64(max_abs=%.10g max_rel=%.10g) "
                    "FP32(max_abs=%.10g max_rel=%.10g)\n",
                    n7,n15,walks,fp64.absolute,fp64.relative,fp32.absolute,fp32.relative);
    }
};

void expect_failure(const TreePlan& out, uint32_t code) {
    TreePlan empty{};
    empty.error = code;
    expect(!std::memcmp(&out,&empty,sizeof(out)), "failure must clear every output row");
}

void bad_inputs(const Inputs& original) {
    auto check = [&](auto mutate, uint32_t reason) {
        auto in = original;
        mutate(in);
        TreePlan out;
        std::memset(&out,0xa5,sizeof(out));
        expect(!mg_tree_build(out,in.params,in.ids,in.scores), "accepted malformed levels");
        expect_failure(out,reason);
        expect(!mg_tree_build_chain(out,in.params,in.ids,in.scores), "chain accepted malformed levels");
        expect_failure(out,reason);
    };
    for (uint32_t n : {0u,1u,6u,8u,14u,16u,31u,32u,UINT32_MAX})
        check([=](Inputs& in){ in.params.budget = n; },kMgTreeBadParams);
    for (uint32_t d : {0u,1u,6u,8u,15u,UINT32_MAX})
        check([=](Inputs& in){ in.params.draft_depth = d; },kMgTreeBadParams);
    check([](Inputs& in){ in.params.vocab_size = 15; },kMgTreeBadParams);
    check([](Inputs& in){ in.params.vocab_size = UINT32_MAX; },kMgTreeBadParams);
    check([](Inputs& in){ in.params.anchor = -1; },kMgTreeBadId);
    check([](Inputs& in){ in.params.anchor = int(in.params.vocab_size); },kMgTreeBadId);
    check([](Inputs& in){ in.params.stop_count = kMgTreeMaxStops+1; },kMgTreeBadParams);
    check([](Inputs& in){ in.params.stop_count = 1; in.params.stop_ids[0] = -1; },kMgTreeBadId);
    check([](Inputs& in){ in.params.stop_count = 1; in.params.stop_ids[0] = in.params.anchor; },kMgTreeStopAnchor);
    check([](Inputs& in){ in.ids.back() = -1; },kMgTreeBadId);
    check([](Inputs& in){ in.ids[0] = int(in.params.vocab_size); },kMgTreeBadId);
    check([](Inputs& in){ in.ids[0] = in.ids[15]; },kMgTreeDuplicateId);
    check([](Inputs& in){ in.ids.back() = in.ids[96]; },kMgTreeDuplicateId);
    for (float score : {NAN, INFINITY, -INFINITY}) {
        check([=](Inputs& in){ in.scores.front() = score; },kMgTreeNonfinite);
        check([=](Inputs& in){ in.scores.back() = score; },kMgTreeNonfinite);
    }
    check([](Inputs& in){
        in.scores[0] = std::numeric_limits<float>::max();
        in.scores[15] = -in.scores[0];
    },kMgTreeCostOverflow);
    const auto& p = original.params;
    TreePlan out{};
    expect(!mg_tree_build(out,p,std::span(original.ids).first(111),original.scores), "short ID span");
    expect_failure(out,kMgTreeBadSize);
    expect(!mg_tree_build(out,p,original.ids,std::span(original.scores).first(1551)), "short score span");
    expect_failure(out,kMgTreeBadSize);
    std::array<float,kMgTreeScoreCount+1> extra{};
    expect(!mg_tree_build(out,p,original.ids,extra), "surplus scores");
    std::array<double,kMgTreeScoreCount> scores{};
    std::array<double,7> costs{};
    expect(!mg_tree_build_reference(out,p,original.ids,scores,costs), "short cost span");
    expect_failure(out,kMgTreeBadSize);
    auto c = p;
    c.budget = 15;
    expect(!mg_tree_build_chain(out,c,original.ids,original.scores), "chain has seven edges");
    expect_failure(out,kMgTreeBadParams);
}

void corruptions(const Fixture& f) {
    const auto& p = f.input.params;
    const auto& gold = f.expected;
    const auto& targets = f.checks[0].targets;
    TreeDecision result{};
    auto check = [&](auto mutate) {
        TreePlan bad = gold;
        mutate(bad);
        expect(!mg_tree_validate(bad,p), "accepted malformed plan");
        std::memset(&result,0xa5,sizeof(result));
        expect(!mg_tree_walk(result,bad,p,targets,8), "walk accepted malformed plan");
        TreeDecision empty{};
        empty.error = kMgTreeBadPlan;
        expect(!std::memcmp(&empty,&result,sizeof(empty)), "stale decision");
    };
    check([](TreePlan& x){ x.valid = 0; });
    check([](TreePlan& x){ x.valid = 2; });
    check([](TreePlan& x){ x.error = 1; });
    check([](TreePlan& x){ x.rows = 0; });
    check([](TreePlan& x){ x.rows = UINT32_MAX; });
    check([](TreePlan& x){ --x.budget; });
    check([](TreePlan& x){ --x.draft_depth; });
    check([](TreePlan& x){ --x.max_depth; });
    check([](TreePlan& x){ x.node[0].token = 0; });
    check([](TreePlan& x){ x.node[0].parent = 1; });
    check([](TreePlan& x){ x.node[0].source_rank = 0; });
    check([](TreePlan& x){ x.node[0].ancestors_lo = 0; });
    check([](TreePlan& x){ x.node[1].parent = -1; });
    check([](TreePlan& x){ x.node[1].parent = 1; });
    check([](TreePlan& x){ x.node[1].parent = 2; x.node[2].parent = 1; });
    check([](TreePlan& x){ x.node[1].depth = INT32_MAX; });
    check([](TreePlan& x){ x.node[1].depth = -1; });
    check([](TreePlan& x){ x.node[1].source_rank = 16; });
    check([](TreePlan& x){ x.node[2].ancestors_hi = 1; });
    check([](TreePlan& x){ x.node[2].ancestors_lo ^= 2u; });
    check([](TreePlan& x){ x.node[1].token = -1; });
    check([](TreePlan& x){ x.node[2].token = x.node[1].token; x.node[2].source_rank = x.node[1].source_rank; });
    check([](TreePlan& x){ x.cost[1] = -1; });
    check([](TreePlan& x){ x.cost[x.rows-1] = NAN; });
    auto altered = f.input;
    std::swap(altered.ids[0],altered.ids[1]);
    expect(!mg_tree_validate_sources(gold,p,altered.ids,altered.scores), "rank provenance");
    expect(!mg_tree_walk(result,gold,p,targets,0) && result.error == kMgTreeBadSize, "empty budget");
    expect(!mg_tree_walk(result,gold,p,std::span(targets).first(7),2), "insufficient verify scratch");
    auto invalid = targets;
    invalid[7] = -1;
    expect(!mg_tree_walk(result,gold,p,invalid,1) && result.error == kMgTreeBadTarget, "unused bad target");
    invalid[7] = 0;
    invalid[0] = int32_t(p.vocab_size);
    expect(!mg_tree_walk(result,gold,p,invalid,1) && !result.count && !result.valid, "target out of vocabulary");
}

void stop_and_limit(Inputs in) {
    auto& p = in.params;
    in.scores.fill(-1000.0f);
    for (size_t i = 0; i < in.scores.size(); i += kMgTreeWidth) in.scores[i] = 0;
    TreePlan tree{}, c7{};
    expect(mg_tree_build(tree,p,in.ids,in.scores) && tree.max_depth == 7, "tree must degenerate to chain");
    std::array<int32_t,8> prediction{};
    for (uint32_t i = 0; i < tree.rows; ++i)
        prediction[i] = i == 7 ? 999 : tree.node[i+1].token;
    for (int stop = -1; stop < 8; ++stop) {
        p.stop_count = stop < 0 ? 0 : 1;
        if (stop >= 0) p.stop_ids[0] = prediction[stop];
        expect(mg_tree_build_chain(c7,p,in.ids,in.scores) && !std::memcmp(&tree,&c7,sizeof(tree)),
               "predicted stop truncated C7 input");
        expect(mg_tree_validate(c7,p) == (stop < 0 || stop >= 6), "ordinary stop-child restriction");
        for (uint32_t limit = 1; limit <= 9; ++limit) {
            TreeDecision d{};
            expect(mg_tree_walk(d,c7,p,prediction,limit,true), "chain walk");
            expect(d.count == std::min(limit,stop < 0 ? 8u : uint32_t(stop+1)), "EOS count or budget");
            for (uint32_t i = 0; i < d.count; ++i)
                expect(d.path[i] == i && d.output[i] == prediction[i], "EOS offset");
        }
    }
    // Force distinct parents to predict the same token at the same depth.
    p.stop_count = 0;
    in.scores[1] = 0;
    expect(mg_tree_build(tree,p,in.ids,in.scores) && mg_tree_validate_sources(tree,p,in.ids,in.scores),
           "cross-parent tree");
    expect(tree.node[1].parent == 0 && tree.node[2].parent == 0 &&
           tree.node[3].parent == 1 && tree.node[4].parent == 2 &&
           tree.node[3].token == tree.node[4].token && tree.node[3].ancestors_lo != tree.node[4].ancestors_lo,
           "depth/parent tie break or accidental token merge");
}

void near_tie(Inputs in) {
    const auto& p = in.params;
    TreePlan live{}, ref{}, control{};
    std::swap(in.ids[0],in.ids[1]);
    expect(mg_tree_build(live,p,in.ids,in.scores) && mg_tree_build_chain(control,p,in.ids,in.scores),
           "ties rejected");
    expect(live.node[1].source_rank == 1 && control.node[1].source_rank == 0,
           "tree token order and chain first-rank order must differ");
    std::swap(in.ids[0],in.ids[1]);
    expect(!mg_tree_validate_sources(control,p,in.ids,in.scores,true), "stale rank on chain");
    std::swap(in.ids[0],in.ids[1]);
    in.scores.fill(0.5f);
    in.scores[0] = 1.0f;
    in.scores[1] = std::nextafter(1.0f,0.0f);
    std::array<double,kMgTreeScoreCount> scores{};
    std::copy(in.scores.begin(),in.scores.end(),scores.begin());
    std::array<double,kMgTreeMaxRows> costs{};
    expect(mg_tree_build(live,p,in.ids,in.scores) && mg_tree_build_reference(ref,p,in.ids,scores,costs),
           "close scores rejected");
    // A one-ULP selector gap rounds away after adding the FP32 normalizer.
    expect(ref.node[1].token == 101 && live.node[1].token == 100 && live.cost[1] == live.cost[2] &&
           costs[2] > costs[1], "near-tie topology must be reported as a real difference");
    std::printf("intentional near tie: first row=1 double_rank=0 float_rank=1 "
                "double_gap=%.17g float_gap=0\n", costs[2]-costs[1]);
    // Reuse exactly the injected reference tree to isolate walk correctness.
    std::array<int32_t,8> targets{101,999};
    TreeDecision d{};
    expect(mg_tree_walk(d,ref,p,targets,8) && d.count == 2 && d.path[1] == 1, "fixed reference walk");
    expect(mg_tree_walk(d,live,p,targets,8) && d.count == 2 && d.path[1] == 2, "near-tie live walk");
}

} // namespace

int main(int argc, char** argv) {
    try {
        Suite suite;
        if (argc == 2 && !std::strcmp(argv[1],"--oracle")) {
            std::string line;
            while (std::getline(std::cin,line)) suite.check(mg_tree_test::parse(json::parse(line)));
            expect(suite.n7 && suite.n15 && std::cin.eof(), "missing oracle cases");
        } else {
            expect(argc <= 2, "usage: test_mg_tree_plan [tree_vectors.json|--oracle]");
            auto cases = fixtures(argc == 2 ? argv[1] : "tests/fixtures/tree_vectors.json");
            for (const auto& f : cases) suite.check(f);
            bad_inputs(cases[0].input);
            corruptions(cases[0]);
            stop_and_limit(cases[0].input);
            near_tie(cases[1].input);
            std::puts("malformed levels, plans, stop positions, budgets, ties and replay paths passed");
        }
        suite.report();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr,"tree CPU test failed: %s\n",error.what());
        return 1;
    }
}
