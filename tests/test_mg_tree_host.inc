#include "models/muse_glimmer/config.hpp"
#include "models/muse_glimmer/tree_round.hpp"
#include "models/muse_glimmer/tree_plan.hpp"

// A small deterministic host check for the default host-test target. Each
// candidate's rank predicts itself, so the two best branches interleave.
namespace mg_tree_host_test {

inline void run() {
    using namespace ink;
    const auto off = mg_parse_tree_config(nullptr, nullptr, nullptr, nullptr);
    EXPECT_TRUE(!off.active() && !off.explicit_mode && !off.scratch_bytes && !off.trace);
    EXPECT_TRUE(mg_parse_tree_config("cpu","7","0",nullptr).requested == MgTreeMode::Cpu);
    EXPECT_TRUE(mg_parse_tree_config("gpu","15","1","off").trace);
    EXPECT_TRUE(mg_parse_tree_config("shadow","7","0","shadow").requested == MgTreeMode::Shadow);
    const auto rejects = [](const char* mode, const char* nodes, const char* trace, const char* w14) {
        try { (void)mg_parse_tree_config(mode, nodes, trace, w14); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    EXPECT_TRUE(rejects("CPU","7","0",nullptr));
    EXPECT_TRUE(rejects("cpu","31","0",nullptr));
    EXPECT_TRUE(rejects("split","15","0",nullptr));
    EXPECT_TRUE(rejects("gpu","7","yes",nullptr));
    EXPECT_TRUE(rejects("cpu","7","1","shadow"));
    // The prefill capability test checks long contexts. A tree must also
    // be able to start at position 1, before DevQ is selected for M=16.
    {
        MgAttnPlanInput in{};
        in.Hq = 32; in.Hkv = 2; in.HD = 128;
        in.kv_cap = 131072;
        in.metal4_lib = in.has_qk_gqa = in.has_gqa_devq64 = in.has_gqa_reduce = true;
        in.q_gqa_cap_tokens = 2048;
        in.scratch_records_per_head = mg_attn_scratch_records_per_head();
        in.T = 16;
        for (uint32_t start : {1u,1007u,1008u,32751u,32752u,131064u}) {
            in.start_pos = start;
            in.has_gqa_sram32 = false;
            const auto missing = muse_glimmer_resolve_attention_plan(in);
            EXPECT_TRUE(missing.kernel == (start < 1008 ? MgAttnKernel::LegacyPrefill : MgAttnKernel::GqaDevq64));
            in.has_gqa_sram32 = true;
            const auto plan = muse_glimmer_resolve_attention_plan(in);
            EXPECT_TRUE(plan.kernel == (start < 1008 ? MgAttnKernel::GqaSram32 : MgAttnKernel::GqaDevq64));
            EXPECT_TRUE(plan.splits_actual * in.T <= in.scratch_records_per_head);
            if (start >= 1008) EXPECT_EQ(plan.splits_actual, start < 32752 ? 16u : 32u);
        }
        in.start_pos = 1;
        in.T = 8;
        in.has_gqa_sram32 = false;
        EXPECT_TRUE(muse_glimmer_resolve_attention_plan(in).kernel == MgAttnKernel::LegacyDecode);
    }
    for (int rows : {8, 16}) {
        for (int remaining = 1; remaining <= 9; ++remaining)
            EXPECT_EQ(mg_tree_fits(42, 1024, 127, 135, 7, remaining, 0, rows, rows, 16+rows), remaining >= 8);
        EXPECT_TRUE(!mg_tree_fits(42, 1024, 128, 135, 7, 8, 0, rows, rows, 16+rows));
        EXPECT_TRUE(!mg_tree_fits(42, 1024, 127, 135, 7, 8, 1, rows, rows, 16+rows));
        EXPECT_TRUE(!mg_tree_fits(42, 1024, 127, 135, 6, 8, 0, rows, rows, 16+rows));
        EXPECT_TRUE(!mg_tree_fits(42, 1024, 127, 135, 7, 8, 0, rows, rows-1, 16+rows));
        EXPECT_TRUE(!mg_tree_fits(42, 1024, 127, 135, 7, 8, 0, rows, rows, 15+rows));
    }
    EXPECT_TRUE(!mg_tree_fits(-1, 1024, 127, 135, 7, 8, 0, 8, 16, 32));
    EXPECT_TRUE(!mg_tree_fits(1024, 1024, 127, 135, 7, 8, 0, 8, 16, 32));
    EXPECT_TRUE(!mg_tree_fits(0, 1024, -1, 135, 7, 8, 0, 8, 16, 32));
    EXPECT_TRUE(!mg_tree_fits(0, 1024, 127, 135, 7, 8, 0, 9, 16, 32));
    std::array<int32_t,kMgTreeIdCount> ids{};
    std::array<float,kMgTreeScoreCount> scores{};
    for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = int32_t(100+i);
    scores.fill(-100.0f);
    scores[0] = scores[1] = 0;
    for (uint32_t row = 1; row < 97; ++row) scores[16*row + (row-1)%16] = 0;
    for (uint32_t n : {7u,15u}) {
        const TreePlanParams p{42,1024,n,7,0,{}};
        TreePlan plan{};
        EXPECT_TRUE(mg_tree_build(plan,p,ids,scores));
        EXPECT_TRUE(mg_tree_validate_sources(plan,p,ids,scores));
        EXPECT_EQ(plan.rows,n+1);
        EXPECT_EQ(plan.max_depth,n == 7 ? 4u : 7u);
        std::array<int32_t,16> target{};
        target.fill(999);
        target[0] = 101;
        target[2] = 117;
        target[4] = 133;
        TreeDecision d{};
        EXPECT_TRUE(mg_tree_walk(d,plan,p,target,8));
        EXPECT_EQ(d.count,4u);
        const int32_t consumed[] = {42,101,117,133};
        for (uint32_t i = 0; i < 4; ++i) {
            EXPECT_EQ(d.path[i],2*i);
            EXPECT_EQ(plan.node[2*i].token,consumed[i]);
            EXPECT_EQ(d.output[i],target[2*i]);
        }
        EXPECT_TRUE(mg_tree_walk(d,plan,p,target,2));
        EXPECT_EQ(d.count,2u);
        EXPECT_EQ(d.output[1],117);
        plan.node[4].ancestors_lo |= 1u << 3;
        EXPECT_TRUE(!mg_tree_walk(d,plan,p,target,8));
        EXPECT_EQ(d.count,0u);
        EXPECT_EQ(d.valid,0u);
        scores.back() = std::numeric_limits<float>::quiet_NaN();
        EXPECT_TRUE(!mg_tree_build(plan,p,ids,scores));
        EXPECT_EQ(plan.rows,0u);
        EXPECT_EQ(plan.valid,0u);
        scores.back() = 0.0f;
    }
}

} // namespace mg_tree_host_test
