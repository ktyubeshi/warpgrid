// Standalone, synthetic Metal test. Compile tree_plan.metal with
// WARPGRID_MG_TREE_TEST_WALK=1 so the same command buffer can build and walk.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "mg_tree_cases.hpp"
#include <cstring>
#include <random>

namespace {
using namespace mg_tree_test;

constexpr NSUInteger pad = 256;
constexpr unsigned char poison = 0xa5;

struct Result {
    TreePlan plan;
    TreeDecision decision;
};

struct Runner {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> build, walk;
    id<MTLBuffer> ids, scores, plan, targets, decision;
    unsigned calls = 0;

    explicit Runner(const char* path) {
        device = MTLCreateSystemDefaultDevice();
        expect(device != nil,"no Metal device");
        queue = [device newCommandQueue];
        expect(queue != nil,"no Metal queue");
        NSError* error = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        id<MTLLibrary> lib = [device newLibraryWithURL:url error:&error];
        if (!lib) throw std::runtime_error(error.localizedDescription.UTF8String);
        auto pipeline = [&](NSString* name) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            expect(fn != nil,"missing PSO, compile with WARPGRID_MG_TREE_TEST_WALK=1");
            NSError* failure = nil;
            auto pso = [device newComputePipelineStateWithFunction:fn error:&failure];
            if (!pso) throw std::runtime_error(failure.localizedDescription.UTF8String);
            return pso;
        };
        build = pipeline(@"mg_tree_build");
        walk = pipeline(@"mg_tree_walk");
        expect(build.threadExecutionWidth == 32 && build.maxTotalThreadsPerThreadgroup >= 32,
               "requires one 32-thread SIMD group");
        auto allocate = [&](size_t bytes) {
            id<MTLBuffer> buffer = [device newBufferWithLength:bytes + 2*pad options:MTLResourceStorageModeShared];
            expect(buffer != nil,"Metal allocation failure");
            return buffer;
        };
        ids = allocate(kMgTreeIdCount * sizeof(int32_t));
        scores = allocate(kMgTreeScoreCount * sizeof(float));
        plan = allocate(sizeof(TreePlan));
        targets = allocate(kMgTreeMaxRows * sizeof(int32_t));
        decision = allocate(sizeof(TreeDecision));
        std::printf("device=%s build_threads=%zu threadgroup_bytes=%zu\n",
                    device.name.UTF8String, size_t(build.threadExecutionWidth),
                    size_t(build.staticThreadgroupMemoryLength));
    }

    static unsigned char* payload(id<MTLBuffer> buffer) {
        return static_cast<unsigned char*>(buffer.contents) + pad;
    }

    static void guards(id<MTLBuffer> buffer) {
        auto* bytes = static_cast<unsigned char*>(buffer.contents);
        for (size_t i = 0; i < pad; ++i)
            expect(bytes[i] == poison && bytes[buffer.length-pad+i] == poison,"buffer guard modified");
    }

    Result dispatch(const Inputs& in, const Walk& test, const TreePlan* fixed = nullptr,
                    bool chain = false, NSUInteger threads = 32, NSUInteger groups = 1) {
        @autoreleasepool {
            for (id<MTLBuffer> b in @[ids,scores,plan,targets,decision])
                std::memset(b.contents,poison,b.length);
            std::memcpy(payload(ids),in.ids.data(),sizeof(in.ids));
            std::memcpy(payload(scores),in.scores.data(),sizeof(in.scores));
            std::memcpy(payload(targets),test.targets.data(),sizeof(test.targets));
            if (fixed) std::memcpy(payload(plan),fixed,sizeof(*fixed));
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            expect(cb && enc,"command creation");
            if (!fixed) {
                [enc setComputePipelineState:build];
                [enc setBuffer:ids offset:pad atIndex:0];
                [enc setBuffer:scores offset:pad atIndex:1];
                [enc setBuffer:plan offset:pad atIndex:2];
                [enc setBytes:&in.params length:sizeof(in.params) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(groups,1,1)
                    threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            // The walk reads the generated plan without an intervening CPU sync.
            const uint32_t flags[2] = {test.remaining, uint32_t(chain)};
            [enc setComputePipelineState:walk];
            [enc setBuffer:plan offset:pad atIndex:0];
            [enc setBuffer:targets offset:pad atIndex:1];
            [enc setBuffer:decision offset:pad atIndex:2];
            [enc setBytes:&in.params length:sizeof(in.params) atIndex:3];
            [enc setBytes:flags length:sizeof(flags) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            expect(cb.status == MTLCommandBufferStatusCompleted,"Metal command failed");
            for (id<MTLBuffer> b in @[ids,scores,plan,targets,decision]) guards(b);
            expect(!std::memcmp(payload(ids),in.ids.data(),sizeof(in.ids)) &&
                   !std::memcmp(payload(scores),in.scores.data(),sizeof(in.scores)) &&
                   !std::memcmp(payload(targets),test.targets.data(),sizeof(test.targets)),
                   "input write");
            Result result{};
            std::memcpy(&result.plan,payload(plan),sizeof(result.plan));
            std::memcpy(&result.decision,payload(decision),sizeof(result.decision));
            if (fixed) expect(!std::memcmp(&result.plan,fixed,sizeof(result.plan)),"walk modified plan");
            ++calls;
            return result;
        }
    }
};

void invalid_walk(const TreeDecision& result, uint32_t error) {
    TreeDecision expected{};
    expected.error = error;
    expect(!std::memcmp(&result,&expected,sizeof(result)),"unsafe decision on failure");
}

void failures(Runner& runner, const Fixture& f) {
    const auto& w = f.checks[1];
    auto bad = [&](auto mutate, uint32_t error, NSUInteger threads = 32, NSUInteger groups = 1) {
        Inputs in = f.input;
        mutate(in);
        TreePlan empty{};
        empty.error = error;
        const auto result = runner.dispatch(in,w,nullptr,false,threads,groups);
        expect(!std::memcmp(&empty,&result.plan,sizeof(empty)),"unsafe device plan on failure");
        invalid_walk(result.decision,kMgTreeBadPlan);
    };
    bad([](Inputs&){},kMgTreeBadLaunch,16);
    bad([](Inputs&){},kMgTreeBadLaunch,32,2);
    bad([](Inputs& x){x.params.budget=UINT32_MAX;},kMgTreeBadParams);
    bad([](Inputs& x){x.params.draft_depth=6;},kMgTreeBadParams);
    bad([](Inputs& x){x.params.stop_count=9;},kMgTreeBadParams);
    bad([](Inputs& x){x.params.anchor=-1;},kMgTreeBadId);
    bad([](Inputs& x){x.params.stop_count=1; x.params.stop_ids[0]=x.params.anchor;},kMgTreeStopAnchor);
    bad([](Inputs& x){x.ids[0]=-1;},kMgTreeBadId);
    bad([](Inputs& x){x.ids.back()=int(x.params.vocab_size);},kMgTreeBadId);
    bad([](Inputs& x){x.ids.back()=x.ids[96];},kMgTreeDuplicateId);
    bad([](Inputs& x){x.scores.front()=NAN;},kMgTreeNonfinite);
    bad([](Inputs& x){x.scores.back()=-INFINITY;},kMgTreeNonfinite);
    bad([](Inputs& x){x.scores[1]=INFINITY;},kMgTreeNonfinite);
    bad([](Inputs& x){x.scores[0]=std::numeric_limits<float>::max();x.scores[1]=-x.scores[0];},
        kMgTreeCostOverflow);

    auto corrupt = [&](auto mutate) {
        auto plan = f.expected;
        mutate(plan);
        invalid_walk(runner.dispatch(f.input,w,&plan).decision,kMgTreeBadPlan);
    };
    corrupt([](TreePlan& x){x.valid=0;});
    corrupt([](TreePlan& x){x.rows=UINT32_MAX;});
    corrupt([](TreePlan& x){x.node[1].ancestors_lo=6;});
    corrupt([](TreePlan& x){x.node[2].parent=3; x.node[3].parent=2;});
    corrupt([](TreePlan& x){x.node[4].source_rank=-1;});
    corrupt([](TreePlan& x){x.node[2].token=x.node[1].token;});
    corrupt([](TreePlan& x){x.cost[1]=NAN;});
    auto test = w;
    test.remaining = 0;
    invalid_walk(runner.dispatch(f.input,test).decision,kMgTreeBadSize);
    test = w;
    test.targets[7] = -1;
    invalid_walk(runner.dispatch(f.input,test).decision,kMgTreeBadTarget);
}

void controls(Runner& runner, const Fixture& ties) {
    Inputs in = ties.input;
    auto test = ties.checks[0];
    std::swap(in.ids[0],in.ids[1]);
    auto result = runner.dispatch(in,test);
    expect(result.plan.valid && result.plan.node[1].source_rank == 1, "token-ID tie order");
    in.scores.fill(0.5f);
    in.scores[0] = 1.0f;
    in.scores[1] = std::nextafter(1.0f,0.0f);
    std::array<double,kMgTreeScoreCount> scores{};
    std::copy(in.scores.begin(),in.scores.end(),scores.begin());
    std::array<double,kMgTreeMaxRows> costs{};
    TreePlan reference{};
    expect(mg_tree_build_reference(reference,in.params,in.ids,scores,costs), "double control");
    test.targets[0] = 101;
    test.targets[1] = test.targets[2] = 999;
    result = runner.dispatch(in,test);
    auto fixed = runner.dispatch(in,test,&reference);
    expect(result.plan.valid && result.plan.node[1].source_rank == 1 && result.decision.valid &&
           result.decision.count == 2 && result.decision.path[1] == 2 &&
           fixed.decision.valid && fixed.decision.count == 2 && fixed.decision.path[1] == 1,
           "near-tie fixed topology control");
    std::printf("intentional near tie: first row=1 double_rank=0 device_rank=1 "
                "double_gap=%.17g device_gap=%.17g\n",costs[2]-costs[1],
                double(result.plan.cost[2])-result.plan.cost[1]);

    in = ties.input;
    in.params.stop_count = 1;
    in.params.stop_ids[0] = in.ids[0];
    TreePlan chain{};
    expect(mg_tree_build_chain(chain,in.params,in.ids,in.scores), "C7 split");
    test.targets[0] = in.ids[0];
    auto stopped = runner.dispatch(in,test,&chain,true);
    expect(stopped.decision.valid && stopped.decision.count == 1 &&
           stopped.decision.output[0] == in.ids[0],"predicted stop suppression");
    invalid_walk(runner.dispatch(in,test,&chain,false).decision,kMgTreeBadPlan);
}

// Additional CPU-versus-Metal stress, independent of the archived fixtures.
void stress(Runner& runner, const Inputs& sample, Errors& errors) {
    std::mt19937 rng(1760);
    for (uint32_t trial = 0; trial < 64; ++trial) {
        Fixture f;
        f.name = "device-" + std::to_string(trial);
        auto& in = f.input;
        in = sample;
        in.params.budget = trial % 2 ? 15 : 7;
        for (uint32_t i = 0; i < kMgTreeIdCount; i += kMgTreeWidth)
            std::shuffle(in.ids.begin()+i,in.ids.begin()+i+kMgTreeWidth,rng);
        for (auto& score : in.scores) score = (int(rng()%4096)-2048) / 512.0f;
        if (trial % 5 == 0) {
            in.params.stop_count = 2;
            in.params.stop_ids[0] = in.ids[3];
            in.params.stop_ids[1] = in.ids[7];
        }
        auto& host = f.expected;
        expect(mg_tree_build(host,in.params,in.ids,in.scores),"host stress build");
        for (uint32_t i = 0; i < host.rows; ++i) f.costs[i] = host.cost[i];
        Walk test;
        test.targets.fill(999);
        test.remaining = 1 + trial%9;
        for (uint32_t i = 1; i < host.rows; ++i) test.targets[host.node[i].parent] = host.node[i].token;
        expect(mg_tree_walk(test.expected,host,in.params,test.targets,test.remaining),"host stress walk");
        const auto result = runner.dispatch(in,test);
        check_plan(f,result.plan,errors);
        check_walk(result.plan,result.decision,test.expected);
    }
}
} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            expect(argc == 2 || argc == 3,"usage: test_mg_tree_metal tree.metallib [tree_vectors.json]");
            auto cases = fixtures(argc == 3 ? argv[2] : "tests/fixtures/tree_vectors.json");
            Runner runner(argv[1]);
            Errors fixture_cost, stress_cost;
            for (const auto& f : cases) {
                for (const auto& test : f.checks) {
                    const auto result = runner.dispatch(f.input,test);
                    check_plan(f,result.plan,fixture_cost);
                    check_walk(result.plan,result.decision,test.expected);
                }
            }
            failures(runner,cases[0]);
            controls(runner,cases[1]);
            stress(runner,cases[0].input,stress_cost);
            std::printf("passed %u commands, 4 fixtures, 16 walks, rejection and injected controls, "
                        "64 stress cases. W14 costs max_abs=%.10g max_rel=%.10g, "
                        "CPU FP32 costs max_abs=%.10g max_rel=%.10g\n",
                        runner.calls,fixture_cost.absolute,fixture_cost.relative,
                        stress_cost.absolute,stress_cost.relative);
            return 0;
        } catch (const std::exception& error) {
            std::fprintf(stderr,"tree Metal test failed: %s\n",error.what());
            return 1;
        }
    }
}
