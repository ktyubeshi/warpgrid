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
- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipeline {}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)off atIndex:(NSUInteger)i {}
- (void)setBytes:(const void*)data length:(NSUInteger)len atIndex:(NSUInteger)i {}
- (void)dispatchThreadgroups:(MTLSize)groups threadsPerThreadgroup:(MTLSize)threads {}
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
