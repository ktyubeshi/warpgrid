// Darwin CPU-only submission tests. From the root of a clean checkout:
//
// clang++ -std=c++20 -fobjc-arc -DWARPGRID_METAL -Itests/mg_mock -Isrc \
//   tests/test_mg_metal_commands.mm -framework Foundation -framework Metal \
//   -o /tmp/test_mg_metal_commands && /tmp/test_mg_metal_commands
//
// Compile this translation unit alone. It includes the production implementation
// for MgTestAccess. No generated shader header, device, or weights are required.
#define WARPGRID_MG_FAKE_COMMANDS 1
#include "models/muse_glimmer/metal/model.mm"
#ifndef WARPGRID_MG_MOCK_SOURCE_INCLUDED
#error "Place -Itests/mg_mock before -Isrc and omit WARPGRID_METAL_PRECOMPILED"
#endif
#include "http_server_common.hpp"
#include <cstdio>
#include <cstdlib>
#include <string_view>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "test_mg_metal_commands.mm:%d failed %s\n", __LINE__, #expr); \
    std::abort(); \
} } while (false)

// The same object stands in for the queue, command buffer, encoder and tiny
// host-visible buffers. Dispatches never execute. A failed command must throw
// before the caller can copy anything from these fake output buffers.
@interface MgFakeSubmission : NSObject {
    int32_t words[16];
}
@property BOOL noBuffer;
@property BOOL noEncoder;
@property BOOL reportError;
@property MTLCommandBufferStatus status;
@property int commits;
@property int waits;
@property NSUInteger groupsX;
@property NSUInteger threadsX;
@property (nonatomic, weak) id<MTLComputePipelineState> lastPipeline;
@end

@implementation MgFakeSubmission
- (id<MTLCommandBuffer>)commandBuffer { return self.noBuffer ? nil : (id<MTLCommandBuffer>)self; }
- (id<MTLComputeCommandEncoder>)computeCommandEncoder {
    return self.noEncoder ? nil : (id<MTLComputeCommandEncoder>)self;
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoder {
    return self.noEncoder ? nil : (id<MTLBlitCommandEncoder>)self;
}
- (NSError*)error { return self.reportError ? [NSError errorWithDomain:@"mock" code:1 userInfo:nil] : nil; }
- (double)GPUStartTime { return 0; }
- (double)GPUEndTime { return 0; }
- (void)commit { self.commits++; }
- (void)waitUntilCompleted { self.waits++; }
- (void)endEncoding {}
- (void*)contents { return words; }
- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipeline { self.lastPipeline = pipeline; }
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)off atIndex:(NSUInteger)i {}
- (void)setBytes:(const void*)data length:(NSUInteger)len atIndex:(NSUInteger)i {}
- (void)dispatchThreadgroups:(MTLSize)groups threadsPerThreadgroup:(MTLSize)threads {
    self.groupsX = groups.width;
    self.threadsX = threads.width;
}
- (void)dispatchThreads:(MTLSize)groups threadsPerThreadgroup:(MTLSize)threads {}
@end

namespace {
using ink::MgTestAccess;
using ink::MuseGlimmerModel;
enum class Fault { None, Buffer, Encoder, Failed, Incomplete, Error };
enum class Route { Eager, Flush, Forward, Verify, Draft, Chained, Save, Restore, Reset };

void configure(MuseGlimmerModel& model, MgFakeSubmission* cmd, bool fused) {
    auto* p = MgTestAccess::impl(model);
    model.max_slots = 1;
    model.cfg.num_hidden_layers = 0;
    model.cfg.hidden_size = 128;
    model.cfg.vocab_size = 128;
    model.cfg.num_attention_heads = 1;
    model.cfg.num_key_value_heads = 1;
    model.num_snapshots = 1;
    p->snapshots.resize(1);
    p->slot_block_table.resize(1);
    p->slot_saved_blocks = {0};
    p->slot_prefilled_pos = {0};
    p->slot_ngram_hist.resize(1);
    p->slot_ngram_gate.resize(1);
    p->slot_ngram_pre_verify_len.resize(1);
    p->layers.resize(1);  // Initial normalization accesses layer 0 even with no transformer blocks.
    p->queue = (id<MTLCommandQueue>)cmd;
    p->df2_loaded = true;
    p->df2_aux_stride = 16;
    p->df2_precommitted_len = {0};
    p->df2_fusion_enabled = fused;
    p->df2_hidden = 128;
    p->df2_target_layer_ids = {1};
    p->df2_num_layers = 0;
    p->df2_fc.N = p->df2_fc.K = 128;
    p->df2_sel_rank = 16;
    p->df2_tok_ids = p->d_tokens = p->b_aux_taps = (id<MTLBuffer>)cmd;
    p->df2_sel_drafts = p->d_out_ids = (id<MTLBuffer>)cmd;
    p->p_df2_select_top16 = p->p_df2_k_rope_store_ring_kv = (id<MTLComputePipelineState>)cmd;
    p->gpu_df2_verify_mode = ink::MgGpuDf2VerifyMode::Chained;
}

void check_three_row_dispatch() {
    MuseGlimmerModel model;
    auto* p = MgTestAccess::impl(model);
    using Caller = std::remove_pointer_t<decltype(p)>::LinearCaller;
    MgFakeSubmission* cmd = [MgFakeSubmission new];
    auto& bank = p->int4_psos;
    bank.p_gemvm[2] = bank.p_gemvm[3] = (id<MTLComputePipelineState>)[NSObject new];
    bank.p_three_row = (id<MTLComputePipelineState>)[NSObject new];
    bank.p_three_row_1sg = (id<MTLComputePipelineState>)[NSObject new];
    bank.three_row_o = true;
    ink::MetalNvfp4Weight w;
    w.N = 6656;
    w.is_int4 = true;
    auto run = [&](Caller caller, unsigned k, unsigned rows, bool verify,
                   id<MTLComputePipelineState> expected, unsigned cols, unsigned threads) {
        w.K = k;
        p->encode_linear((id<MTLComputeCommandEncoder>)cmd, rows, nil, w, nil, caller,
                         nil, nullptr, nullptr, verify);
        CHECK(cmd.lastPipeline == expected && cmd.threadsX == threads && cmd.groupsX == w.N / cols);
    };
    bank.three_row_1sg = ink::kMgThreeDown1Sg;
    run(Caller::TargetMlpDn, 19968, 3, true, bank.p_three_row_1sg, 2, 32);
    run(Caller::TargetOProj, 4096, 3, true, bank.p_three_row, 8, 128);
    bank.three_row_1sg = ink::kMgThreeO1Sg;
    run(Caller::TargetOProj, 4096, 3, true, bank.p_three_row_1sg, 2, 32);
    run(Caller::TargetMlpDn, 19968, 3, true, bank.p_three_row, 8, 128);
    run(Caller::TargetOProj, 4096, 3, false, bank.p_three_row, 8, 128);
    run(Caller::TargetOProj, 4096, 2, true, bank.p_gemvm[2], 4, 128);
    run(Caller::TargetOProj, 6656, 3, true, bank.p_gemvm[3], 4, 128);
    run(Caller::Df2Draft, 4096, 3, true, bank.p_gemvm[3], 4, 128);
    run(Caller::BatchDecode, 4096, 3, true, bank.p_gemvm[3], 4, 128);
    CHECK(p->light_int4_three_row_1sg_down_calls == 1 && p->light_int4_three_row_1sg_o_calls == 1);
    CHECK(p->light_int4_three_row_down_calls == 2 && p->light_int4_three_row_o_calls == 3);
}

void check_dispatch_lengths() {
    constexpr int N = 1 << 20;
    const ink::MuseGlimmerConfig cfg;
    auto blocks = [&](int seq, int chunk, int slots) {
        return ink::mg_checked_blocks_per_seq(cfg, seq, chunk, slots);
    };
    auto overflow = [](auto run) {
        try { run(); } catch (const std::overflow_error&) { return true; }
        return false;
    };
    CHECK(blocks(N, 2048, 8) == 16384);
    CHECK(blocks(INT32_MAX, 2048, 1) == 33554432);
    CHECK(blocks(128, N, 1) == 2);  // only 128 rows reachable
    const int m = int((UINT32_MAX - 3u) / cfg.intermediate_size);
    CHECK(blocks(N, m, 1) == 16384);
    CHECK(overflow([&]{ blocks(N, m + 1, 1); }));
    CHECK(overflow([&]{ blocks(INT32_MAX, 2048, 64); }));
    CHECK(overflow([&]{ blocks(64, 2048, 1 + int((UINT32_MAX - 3u) / cfg.vocab_size)); }));
    const int taps = int(UINT32_MAX / cfg.hidden_size);
    CHECK(ink::mg_checked_aux_stride(taps, cfg.hidden_size) == taps);
    CHECK(overflow([&]{ ink::mg_checked_aux_stride(taps + 1, cfg.hidden_size); }));
    CHECK(overflow([&]{ ink::mg_checked_aux_stride(SIZE_MAX, 1); }));
}

void set_fault(MgFakeSubmission* cmd, Fault fault) {
    cmd.noBuffer = fault == Fault::Buffer;
    cmd.noEncoder = fault == Fault::Encoder;
    cmd.status = fault == Fault::Failed ? MTLCommandBufferStatusError
               : fault == Fault::Incomplete ? MTLCommandBufferStatusScheduled
               : MTLCommandBufferStatusCompleted;
    cmd.reportError = fault == Fault::Error;  // Completed status with a non-nil error.
}

void exercise(Route route, Fault fault) {
    MgFakeSubmission* cmd = [MgFakeSubmission new];
    set_fault(cmd, fault);
    MuseGlimmerModel model;
    configure(model, cmd, route != Route::Eager);
    int32_t anchor = 123, draft = -19, verify[2] = {-29, -29};
    bool rejected = false;
    try {
        if (route != Route::Reset) {
            model.commit_dspark_context(1, 0);
            if (route != Route::Eager)
                CHECK(model.has_pending_dspark_commit() && cmd.commits == 0 && cmd.waits == 0);
        }
        switch (route) {
            case Route::Eager: break;
            case Route::Flush: model.flush_pending_dspark_commit(); break;
            case Route::Forward: (void)model.forward_and_greedy(&anchor, 1, 1); break;
            case Route::Verify: model.forward_verify_greedy(&anchor, 1, 1, verify); break;
            case Route::Draft: model.draft_tokens(anchor, 1, 1, &draft); break;
            case Route::Chained: CHECK(model.draft_and_verify_greedy_round(anchor, 1, 1, &draft, verify, 0)); break;
            case Route::Save: (void)model.save_boundary_snapshot(0, 0, true); break;
            case Route::Restore: (void)model.restore_boundary_snapshot(0, 0, 256, true); break;
            case Route::Reset:
                MgTestAccess::impl(model)->layers.clear();
                model.reset_cache();
                break;
        }
    } catch (const std::runtime_error& e) {
        const char* expected = route == Route::Reset ? "Metal cache reset" :
            fault == Fault::Buffer ? "command buffer unavailable" :
            fault == Fault::Encoder ? "compute encoder unavailable" : "failed (";
        CHECK(std::string_view(e.what()).find(expected) != std::string_view::npos);
        rejected = true;
    }
    CHECK(rejected == (fault != Fault::None));
    const bool submitted = fault != Fault::Buffer && fault != Fault::Encoder;
    CHECK(cmd.commits == int(submitted) && cmd.waits == cmd.commits);
    if (rejected) CHECK(draft == -19 && verify[0] == -29 && verify[1] == -29);
    if (submitted) CHECK(!model.has_pending_dspark_commit());
    if (!rejected) {
        model.flush_pending_dspark_commit();
        CHECK(cmd.commits == 1 && cmd.waits == 1);
    }
    // Failed encoder acquisition can leave an unsubmitted descriptor.
    // Test destructor failure separately with a fresh model below.
    set_fault(cmd, Fault::None);
}

void check_prefill_commands() {
    for (int span : {0, 4, 8, 16}) {
        MuseGlimmerModel model;
        auto* cmd = [MgFakeSubmission new];
        configure(model, cmd, true);
        set_fault(cmd, Fault::None);
        auto* p = MgTestAccess::impl(model);
        const int count = span ? (52 + span - 1) / span : 1;
        int next = 0, hooks = 0;
        model.commit_dspark_context(1, 0);
        CHECK(model.has_pending_dspark_commit());
        model.set_inflight_hook([&]{
            CHECK(next == 52 && cmd.commits == count && cmd.waits == count - 1);
            ++hooks;
        });
        p->submit_forward_layers(52, span, 2048, 1046528,
            [&](id<MTLComputeCommandEncoder> enc, int first, int end) {
                CHECK(enc && !model.has_pending_dspark_commit() && hooks == 0);
                CHECK(first == next && end == (span ? std::min(52, first + span) : 52));
                CHECK(cmd.commits == cmd.waits);
                next = end;
            });
        CHECK(next == 52 && hooks == 1 && !p->inflight_hook);
        CHECK(cmd.commits == count && cmd.waits == count && p->wait_count == uint64_t(count));
    }
    for (int fail : {1, 4, 7}) {
        MuseGlimmerModel model;
        auto* cmd = [MgFakeSubmission new];
        configure(model, cmd, true);
        set_fault(cmd, Fault::None);
        auto* p = MgTestAccess::impl(model);
        int encodes = 0, hooks = 0;
        model.set_inflight_hook([&]{ ++hooks; });
        bool threw = false;
        try {
            p->submit_forward_layers(52, 8, 2048, 131072,
                [&](id<MTLComputeCommandEncoder>, int, int) {
                    if (++encodes == fail) set_fault(cmd, Fault::Failed);
                });
        } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw && encodes == fail && cmd.commits == fail && cmd.waits == fail);
        CHECK(!p->inflight_hook && hooks == (fail == 7));
    }
}

void check_context_bounds() {
    constexpr int N = 1 << 20;
    MgFakeSubmission* cmd = [MgFakeSubmission new];
    set_fault(cmd, Fault::None);
    MuseGlimmerModel m;
    configure(m, cmd, true);
    m.max_seq_len = N;
    m.max_slots = 2;
    m.spec_ngram = true;
    auto* p = MgTestAccess::impl(m);
    p->slot_prefilled_pos[0] = 99;
    p->slot_saved_blocks[0] = 1;
    p->slot_ngram_hist[0] = {31};
    p->kv_only_prefill_mode = 1;
    m.commit_dspark_context(1, 98);
    int32_t ids[32]{42}, slots[] = {0,1}, pos[] = {0,N}, out[32]{-9};
    std::vector<float> logits{-7.0f};
    std::mt19937 rng(42);
    std::mt19937* rngs[] = {&rng, &rng};
    float params[] = {1,1};
    ink::SpecVerifyResult sampled[2]{};
    sampled[0].next_token = -9;
    auto reject = [&](auto run) {
        bool threw = false;
        try { run(); } catch (const std::out_of_range&) { threw = true; }
        CHECK(threw && !cmd.commits && !cmd.waits && m.has_pending_dspark_commit());
        CHECK(p->slot_saved_blocks[0] == 1 && p->slot_prefilled_pos[0] == 99);
        CHECK(p->slot_ngram_hist[0].size() == 1 && p->slot_ngram_hist[0][0] == 31);
        CHECK(p->slot_ngram_pre_verify_len[0] == 0 && static_cast<int32_t*>(cmd.contents)[0] == 0);
        CHECK(logits.size() == 1 && logits[0] == -7.0f && out[0] == -9 && sampled[0].next_token == -9);
        CHECK(rng == std::mt19937(42));
    };
    reject([&]{ m.forward_and_greedy(ids, N + 1, 0); });
    reject([&]{ m.forward_kv_only(ids, INT32_MAX, 1); });
    reject([&]{ m.forward_logits(ids, 2, N - 1, logits); });
    reject([&]{ m.forward_logits(ids, 1, INT32_MIN, logits); });
    reject([&]{ m.forward_verify_greedy(ids, 3, N - 2, out); });
    reject([&]{ m.forward_verify_sampled(ids, 17, 0, 1, 1, rng); });
    reject([&]{ m.forward_batch_decode_logits(ids, slots, pos, 2, logits); });
    reject([&]{ m.forward_batch_decode_greedy(ids, slots, pos, 2, out); });
    reject([&]{ m.forward_batch_decode_sampled(ids, slots, pos, 2, params, params, rngs, nullptr, out); });
    reject([&]{ m.forward_batch_decode_greedy(ids, slots, pos, INT32_MAX, out); });
    pos[1] = N - 2;
    reject([&]{ m.draft_tokens_batch(ids, pos, slots, 2, 2, out); });
    reject([&]{ m.forward_batch_verify_greedy(ids, slots, pos, 2, 3, out); });
    reject([&]{ m.forward_batch_verify_sampled(ids, slots, pos, 2, 3, params, params, rngs, nullptr, sampled); });
    pos[1] = 0;
    reject([&]{ m.forward_batch_verify_greedy(ids, slots, pos, 2, 9, out); }); // 18 taps > 16
    slots[1] = 2;
    reject([&]{ m.forward_batch_verify_greedy(ids, slots, pos, 2, 2, out); });
    m.spec_ngram = false;
    m.max_slots = 1;
    CHECK(!m.draft_and_verify_greedy_round(42, N - 2, 2, ids, out));
    CHECK(m.try_draft_tokens(42, N - 1, 7, ids, 0) == 0);
    CHECK(!cmd.commits && out[0] == -9 && ids[0] == 42);

    // A partial accept leaves only three physical rows. Clip k=7 to 2,
    // guard both output buffers, then fall back to scalar for the last row.
    int32_t drafts[] = {-1,-1,-1,-1}, verify[] = {-1,-1,-1,-1,-1};
    const int k = ink::mg_round_candidates(7, 3, 3);
    CHECK(k == 2 && m.draft_and_verify_greedy_round(42, N - 3, k, drafts + 1, verify + 1));
    CHECK(drafts[0] == -1 && drafts[2] != -1 && drafts[3] == -1);
    CHECK(verify[0] == -1 && verify[3] != -1 && verify[4] == -1);
    const auto e = ink::mg_draft_commit(drafts + 1, 1, verify[2], 3, [](int32_t){ return false; });
    CHECK(e.emitted == 2 && ink::mg_round_candidates(7, 3 - e.emitted, 3 - e.emitted) == 0);
    const int before = cmd.commits;
    (void)m.forward_and_greedy(ids, 1, N - 1);
    CHECK(cmd.commits == before + 1 && p->slot_prefilled_pos[0] == N);
    CHECK(m.try_draft_tokens(42, N - 3, INT32_MAX, drafts + 1, 0) == 2 && drafts[3] == -1);

    // Per-sequence scratch is shared, so B*L may exceed the logits row count.
    m.max_slots = 2;
    slots[1] = 1;
    pos[0] = pos[1] = N - 16;
    p->df2_aux_stride = 32;
    m.forward_batch_verify_greedy(ids, slots, pos, 2, 16, out);
    CHECK(cmd.commits == before + 4);
}

class TestWorker final : public ink::HttpServerBase {
    void handle_chat(ink::socket_t, const json::Value&) override {}
    void log_listening() const override {}
public:
    TestWorker() : HttpServerBase("mock", 0, "", "", false, "", "mock", 1, 4096, true) {}

    void exercise_failure(bool deferred) {
        MgFakeSubmission* cmd = [MgFakeSubmission new];
        set_fault(cmd, Fault::Failed);
        MuseGlimmerModel model;
        configure(model, cmd, deferred);
        bool pending_at_release = false, fatal = false;
        run_worker_with_boundary([&] {
            model.commit_dspark_context(1, 0);
            // Simulate releasing a successful request with a pending cache-only
            // write, then consuming that write at the start of the next turn.
            pending_at_release = model.has_pending_dspark_commit() && cmd.waits == 0;
            int32_t anchor = 123;
            (void)model.forward_and_greedy(&anchor, 1, 1);
            CHECK(false);
        }, [&](const std::string& reason) {
            CHECK(reason.find("Metal DF2 commit failed") != std::string::npos);
            fatal = true;
        });
        CHECK(pending_at_release == deferred && fatal && !is_healthy());
        CHECK(cmd.waits == 1 && cmd.commits == 1);

        // Exercise the actual admission guard through a local socket pair.
        std::mutex mu;
        std::condition_variable cv;
        std::atomic<bool> stop = false;
        std::deque<int> pending;
        int pair[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
        CHECK(!enqueue_request_or_reject(mu, cv, pending, stop, pair[0], false, 42));
        CHECK(pending.empty());
        close(pair[0]);
        std::string response;
        char buf[1024];
        for (;;) {
            const ssize_t n = recv(pair[1], buf, sizeof(buf), 0);
            if (n < 0 && errno == EINTR) continue;
            CHECK(n >= 0);
            if (n == 0) break;
            response.append(buf, size_t(n));
        }
        close(pair[1]);
        CHECK(response.find(" 503 ") != std::string::npos);
        CHECK(response.find("worker_unhealthy") != std::string::npos);
    }
};
} // namespace

int main() {
    @autoreleasepool {
        check_context_bounds();
        check_prefill_commands();
        {
            MuseGlimmerModel model;
            auto* impl = MgTestAccess::impl(model);
            ink::RuntimeProfile profile;
            for (auto label : {"INT4", "MIXED", "NVFP4"}) {
                impl->has_int4_weights = std::string_view(label) != "NVFP4";
                impl->has_nvfp4_weights = std::string_view(label) != "INT4";
                model.fill_runtime_profile(profile);
                CHECK(profile.weight_format == label);
                CHECK(profile.kv_format == "BF16");
            }
        }
        check_dispatch_lengths();
        check_three_row_dispatch();
        for (Route route : {Route::Eager, Route::Flush, Route::Forward, Route::Verify, Route::Draft,
                            Route::Chained, Route::Save, Route::Restore, Route::Reset}) {
            for (Fault fault : {Fault::Buffer, Fault::Encoder, Fault::Failed, Fault::Incomplete, Fault::Error})
                exercise(route, fault);
        }
        for (Route route : {Route::Eager, Route::Flush, Route::Verify, Route::Draft, Route::Chained})
            exercise(route, Fault::None);

        std::fprintf(stderr, "[test] Expect a cleanup warning and two fatal worker diagnostics\n");
        MgFakeSubmission* cmd = [MgFakeSubmission new];
        set_fault(cmd, Fault::Failed);
        {
            MuseGlimmerModel model;
            configure(model, cmd, true);
            model.commit_dspark_context(1, 0);
            CHECK(model.has_pending_dspark_commit() && cmd.waits == 0);
        }
        CHECK(cmd.commits == 1 && cmd.waits == 1);
        TestWorker().exercise_failure(false);
        TestWorker().exercise_failure(true);
    }
    std::puts("Muse Glimmer mock Metal submissions passed");
}
