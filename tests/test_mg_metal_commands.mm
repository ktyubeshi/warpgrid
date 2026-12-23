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
#include "models/muse_glimmer/tiled_config.hpp"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string_view>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d failed %s\n", __FILE__, __LINE__, #expr); \
    std::abort(); \
} } while (false)

// The same object stands in for the queue, command buffer, encoder and tiny
// host-visible buffers. Dispatches never execute. A failed command must throw
// before the caller can copy anything from these fake output buffers.
@interface MgFakeResidentBuffer : NSObject
@property NSUInteger length;
@property MTLStorageMode storageMode;
@property (nonatomic, strong) id<MTLDevice> device;
@end
@implementation MgFakeResidentBuffer
@end

@interface MgFakeSubmission : NSObject {
    int32_t words[2048];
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
@property (nonatomic, weak) id<MTLComputePipelineState> watched;
@property NSUInteger watchedGroupsY;
@property BOOL watchSingleY;
@property NSUInteger watchedThreads;
@property NSUInteger maxThreads;
@end

@implementation MgFakeSubmission
- (NSUInteger)length { return 1ull << 30; }
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return self.maxThreads ? self.maxThreads : 1024; }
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
    if (self.watched && self.lastPipeline == self.watched) {
        if (self.watchSingleY) CHECK(groups.height == 1);
        self.watchedGroupsY += groups.height;
        self.watchedThreads = threads.width;
    }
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

void configure_tiled_int4(MuseGlimmerModel& model, MgFakeSubmission* cmd) {
    model.cfg = ink::MuseGlimmerConfig{};
    model.cfg.vocab_size = 128;
    model.num_snapshots = 0;
    model.max_batch_tokens = 2048;
    model.max_seq_len = 16384;
    auto* p = MgTestAccess::impl(model);
    p->gpu_name = "Apple M3 Ultra";
    p->opt_profile_effective = ink::MgOptProfile::M3Ultra;
    p->int4_psos_ready = p->metal4_lib = true;
    p->prefill_gemm_mode = p->attn_split_kv_mode = p->gqa_attn_mode = -1;
    p->kv_only_prefill_mode = 3;
    auto b = (id<MTLBuffer>)cmd;
    auto s = (id<MTLComputePipelineState>)cmd;
    p->p_k_kv_write = p->p_qk_gqa = p->p_attn_gqa_devq64 = p->p_attn_gqa_reduce = s;
    p->p_bf16_gemm128_sg8 = p->p_bf16_gemm64_sg8 = p->p_bf16_gemm32_sg4 = s;
    p->p_bf16_qkvg128_sg8 = p->p_bf16_qkvg64_sg8 = p->p_bf16_qkvg32_sg4 = s;
    p->p_bf16_swiglu_ep128_sg8 = p->p_bf16_swiglu_ep64_sg8 = p->p_bf16_swiglu_ep32_sg4 = s;
    auto& bank = p->int4_psos;
    bank.p_qkvg32 = bank.p_qkvg64 = bank.p_gate_up32 = bank.p_gate_up64 = s;
    bank.p_gemm32 = bank.p_gemm64 = bank.p_dequant_bf16 = bank.p_dequant_qkvg = s;
    p->d_attn_part_ml = p->d_attn_part_o = p->d_q_gqa = p->d_logits_f32 = p->d_w_deq = b;
    p->d_w_deq_cap = b.length;
    auto weight = [&](auto& w, uint32_t n, uint32_t k) {
        w.is_int4 = true; w.fp4 = w.sc = b; w.N = n; w.K = k;
    };
    p->layers.resize(52);
    for (size_t i=0;i<52;++i) {
        auto& l=p->layers[i];
        l.is_sliding = i%4!=3;
        l.kv_cap = l.is_sliding ? model.cfg.sliding_kv_cap_for(model.max_seq_len,2048) : model.max_seq_len;
        l.slot_stride = l.kv_cap*256u;
        l.k_cache = l.v_cache = b;
        weight(l.q_proj,4096,6656); weight(l.k_proj,256,6656); weight(l.v_proj,256,6656);
        weight(l.gate_proj,4096,6656); weight(l.o_proj,6656,4096);
        weight(l.mlp_gate_proj,19968,6656); weight(l.mlp_up_proj,19968,6656);
        weight(l.mlp_down_proj,6656,19968);
    }
    p->df2_hidden = 6656; p->df2_head_dim = 128; p->df2_kv_heads = 8;
    p->df2_window = p->df2_aux_stride = 2048; p->df2_kv_cap = 8192;
    p->df2_num_layers = 1; p->df2_layers.resize(1);
    p->df2_k_cache = p->df2_v_cache = {b};
    p->p_df2_concat_taps = p->p_df2_rmsnorm = s;
    weight(p->df2_fc,6656,6656);
    weight(p->df2_layers[0].k_proj,1024,6656); weight(p->df2_layers[0].v_proj,1024,6656);
}

// Use the actual model's capability methods, backed by the fake PSOs above.
ink::MgTiledConfig coding_tiles(MuseGlimmerModel& model, bool native = false) {
    auto env = [=](std::string_view key) -> const char* {
        if (key == "WARPGRID_MG_INPLACE_REUSE") return "exact+tiled";
        if (key == "WARPGRID_MG_NVFP4_TILED_PREFILL" && native) return "1";
        if (key == "WARPGRID_MG_SHORT_TILED_PREFILL" || key == "WARPGRID_MG_APPEND_TILED_PREFILL" ||
            key == "WARPGRID_MG_PARTIAL_TILED_PREFILL" || key == "WARPGRID_MG_FINE_APPEND") return "1";
        return nullptr;
    };
    return ink::mg_resolve_tiled_config(model, true, !model.num_snapshots, 8192, env);
}

// The original 2048-row projection and split choices must survive even if
// only 128, 256 or 384 rows are sent to this fake Metal command encoder.
void check_short_tiled_prefill() {
    MgFakeSubmission* cmd = [MgFakeSubmission new];
    set_fault(cmd, Fault::None);
    MuseGlimmerModel model;
    configure(model,cmd,true);
    configure_tiled_int4(model,cmd);
    auto* p = MgTestAccess::impl(model);
    auto s = (id<MTLComputePipelineState>)cmd;
    auto& bank = p->int4_psos;
    const auto supported = [&] { return model.supports_short_tiled_prefill_reuse(); };
    CHECK(supported());
    auto deny = [&](auto& field, auto bad) {
        auto good=field;
        field=bad;
        CHECK(!supported());
        field=good;
    };
    deny(model.max_slots,2); deny(model.max_batch_tokens,1024); deny(model.num_snapshots,1);
    deny(model.profile_stages,true); deny(model.spec_ngram,true);
    deny(p->layers[3].q_proj.N,2048u); deny(p->df2_layers[0].v_proj.is_int4,false);
    deny(p->df2_fc.K,128u); deny(p->attn_split_kv_mode,4);
    deny(p->p_bf16_gemm128_sg8,nil); deny(p->p_attn_gqa_devq64,nil);
    deny(p->int4_psos.p_dequant_qkvg,nil); deny(p->int4_psos.p_dequant_bf16,nil);
    // No Metal allocation. Verify that the five immutable BF16 buffers
    // in every layer form a complete, device-local, unaliased inventory.
    {
        auto dev = p->dev;
        const int old_k = model.draft_k;
        p->dev = (id<MTLDevice>)cmd;
        model.draft_k = 7;
        const auto check_fine = [&](bool enabled) {
            const auto c = coding_tiles(model);
            const auto& o = c.effective.options;
            CHECK(c.effective.exact && c.effective.tiled && !c.effective.nvfp4 && c.requested.options.fine_append);
            CHECK(o.short_tiles && o.append_tiles && o.partial_tiles && o.fine_append == enabled);
            CHECK(enabled ? !c.first_fallback() :
                  c.first_fallback() && std::string_view(c.first_fallback()) == "fine_append_unsupported");
        };
        check_fine(true);
        for (int layers : {4, 8, 16}) {
            p->prefill_layers_per_command = layers;
            check_fine(false);
        }
        p->prefill_layers_per_command = 0;
        p->p_bf16_gemm64_sg8 = nil;
        CHECK(!coding_tiles(model).effective.tiled);
        MgFakeSubmission* narrow = [MgFakeSubmission new];
        narrow.maxThreads = 128;
        p->p_bf16_gemm64_sg8 = (id<MTLComputePipelineState>)narrow;
        const auto limited = coding_tiles(model).effective.options;
        CHECK(limited.short_tiles && limited.append_tiles && !limited.partial_tiles && !limited.fine_append);
        p->p_bf16_gemm64_sg8 = s;
        model.max_slots = 2;
        const auto multi = coding_tiles(model).effective;
        CHECK(!multi.tiled && multi.exact);
        model.max_slots = 1;
        model.num_snapshots = 1;
        const auto snap = coding_tiles(model);
        CHECK(!snap.align_prefill && !snap.effective.exact && !snap.effective.tiled);
        model.num_snapshots = 0;
        p->resident_bf16_mode = ink::MgResidentBf16Mode::AllLinear;
        CHECK(!supported());
        CHECK(!coding_tiles(model).effective.tiled);  // requested but unavailable
        p->resident_bf16_effective = ink::MgResidentBf16Mode::AllLinear;
        p->resident_bf16_active = true;
        auto fake = [&](NSUInteger bytes) {
            MgFakeResidentBuffer* f = [MgFakeResidentBuffer new];
            f.length = bytes;
            f.storageMode = MTLStorageModePrivate;
            f.device = p->dev;
            p->resident_bf16_bytes += bytes;
            ++p->load_dequant_calls;
            return (id<MTLBuffer>)f;
        };
        for (auto& l : p->layers) {
            l.qkvg_bf16 = fake(115867648);
            l.o_proj_bf16 = fake(54525952);
            l.mlp_gate_bf16 = fake(265814016);
            l.mlp_up_bf16 = fake(265814016);
            l.mlp_down_bf16 = fake(265814016);
        }
        CHECK(p->resident_bf16_bytes == 50327453696ull && supported());
        check_fine(false);
        CHECK(!model.supports_direct_tiled_append(32) && !model.supports_direct_tiled_append(64));
        deny(p->resident_bf16_mode, ink::MgResidentBf16Mode::Off);
        deny(p->resident_bf16_mode, ink::MgResidentBf16Mode::Ffn);
        deny(p->resident_bf16_effective, ink::MgResidentBf16Mode::Ffn);
        deny(p->resident_bf16_active, false);
        deny(p->load_dequant_calls, 259u);
        deny(p->resident_bf16_bytes, p->resident_bf16_bytes-1);
        deny(p->prepack_eff, ink::MgPrepackMode::GateUpPair);
        deny(p->prefill_layers_per_command, 4);
        deny(p->int4_psos.p_dequant_flat, s);
        deny(model.draft_k, 3);
        deny(model.draft_k, 15);
        deny(p->layers[2].mlp_gate_bf16, p->layers[51].mlp_down_bf16);
        deny(p->d_w_deq, p->layers[5].o_proj_bf16);
        for (auto& l : p->layers) {
            deny(l.qkvg_bf16, nil);
            deny(l.o_proj_bf16, nil);
            deny(l.mlp_gate_bf16, nil);
            deny(l.mlp_up_bf16, nil);
            deny(l.mlp_down_bf16, nil);
        }
        auto* f = (MgFakeResidentBuffer*)p->layers[51].mlp_down_bf16;
        --f.length; CHECK(!supported()); ++f.length;
        f.storageMode = MTLStorageModeShared; CHECK(!supported());
        f.storageMode = MTLStorageModePrivate;
        f.device = nil; CHECK(!supported()); f.device = p->dev;
        CHECK(supported());
        for (auto& l : p->layers) {
            l.qkvg_bf16 = l.o_proj_bf16 = nil;
            l.mlp_gate_bf16 = l.mlp_up_bf16 = l.mlp_down_bf16 = nil;
        }
        p->dev = dev;
        model.draft_k = old_k;
        p->resident_bf16_mode = p->resident_bf16_effective = ink::MgResidentBf16Mode::Off;
        p->resident_bf16_active = false;
        p->load_dequant_calls = p->resident_bf16_bytes = 0;
        CHECK(supported());
    }
    auto reject = [&](auto fn) {
        bool caught = false;
        try { fn(); } catch (const std::logic_error&) { caught=true; }
        CHECK(caught);
    };
    for (auto [base,pos,rows,slot] : std::vector<std::array<int,4>>{
            {-2048,-128,128,0},{1,1921,128,0},{0,1920,128,1},{0,1920,127,0},
            {0,2048,0,0},{0,1536,512,0},{0,1919,128,0},{16384,18304,128,0}}) {
        reject([&]{ (void)model.short_tiled_prefill_scope(base,pos,rows,slot); });
    }
    std::array<int32_t,2048> ids{};
    auto reset = [&] { p->reset_trace(); p->trace_dispatch=true; p->trace_printed=true; };
    for (int rows:{128,256,384}) {
        const int pos=8192-rows;
        for (int mode:{0,1,2}) {
            reset();
            p->df2_fusion_enabled = (mode!=2);
            {
                MuseGlimmerModel::ShortTiledPrefillScope guard;
                guard=model.short_tiled_prefill_scope(6144,pos,rows,0);
                auto hold=std::move(guard);
                reject([&]{ (void)model.short_tiled_prefill_scope(6144,pos,rows,0); });
                reject([&]{ model.forward_kv_only(ids.data(),rows-1,pos); });
                reject([&]{ model.commit_dspark_context(rows,pos); });
                if (!mode) model.forward_kv_only(ids.data(),rows,pos);
                else if (mode==1) (void)model.forward_and_greedy(ids.data(),rows,pos);
                else {
                    std::vector<float> logits;
                    model.forward_logits(ids.data(),rows,pos,logits);
                    CHECK(logits.size()==128);
                }
                const uint64_t layers=mode ? 52:51;
                CHECK(p->qkvg_deq_sg8_calls==layers && p->gate_up_deq_sg8_calls==layers);
                CHECK(!p->attn_gqa_splitkv_calls && p->attn_gqa_devq64_calls==layers);
                CHECK(p->dequant_ffn_calls==3*layers && p->dequant_other_calls==layers+(mode?0:2));
                CHECK(p->last_layer_kv_proj_chunks==uint64_t(!mode));
                reject([&]{ model.forward_kv_only(ids.data(),rows,pos); });
                reject([&]{ model.commit_dspark_context(rows-1,pos); });
                model.commit_dspark_context(rows,pos);
                CHECK(model.has_pending_dspark_commit()==(mode!=2));
                reject([&]{ model.commit_dspark_context(rows,pos); });
            }
            CHECK(!p->short_tile.rows);
            model.flush_pending_dspark_commit();
            CHECK(!model.has_pending_dspark_commit() && p->dequant_other_calls==uint64_t(mode ? 55:56));
        }
        reset();
        // An ordinary short prefill is deliberately left on its native plan.
        model.forward_kv_only(ids.data(),rows,pos);
        CHECK(p->qkvg_mpp32_calls+p->qkvg_mpp64_calls==51);
        CHECK(!p->qkvg_deq_sg8_calls && !p->gate_up_deq_sg8_calls);
        if (rows<=256) CHECK(p->attn_gqa_splitkv_calls==51);
    }
    set_fault(cmd,Fault::Failed);
    bool threw=false;
    try {
        auto guard=model.short_tiled_prefill_scope(0,1920,128,0);
        model.forward_kv_only(ids.data(),128,1920);
    } catch (const std::runtime_error&) { threw=true; }
    CHECK(threw && !p->short_tile.rows && !model.has_pending_dspark_commit());
    set_fault(cmd,Fault::None);
    p->df2_loaded=false;
    CHECK(supported());

    // Partial final calls have an explicit endpoint and never accept KV-only.
    CHECK(model.supports_short_final_tiled_prefill_reuse());
    auto watch=(id<MTLComputePipelineState>)[MgFakeSubmission new];
    cmd.watched=watch;
    p->p_bf16_qkvg32_sg4=watch;
    ((MgFakeSubmission*)watch).maxThreads=64;
    CHECK(supported() && !model.supports_short_final_tiled_prefill_reuse());
    ((MgFakeSubmission*)watch).maxThreads=1024;
    CHECK(model.supports_short_final_tiled_prefill_reuse());
    for (auto [base,pos,rows,slot,end] : std::vector<std::array<int,5>>{
            {0,1024,152,0,1176},{2049,3072,152,0,3224},{2048,3073,152,0,3225},
            {2048,3072,152,1,3224},{2048,3072,152,0,3223},{2048,3072,152,0,3225},
            {2048,3072,0,0,3072},{2048,3072,385,0,3457},{2048,2432,128,0,2560},
            {2048,3968,128,0,4096},{2048,3968,129,0,4097},{16384,17408,128,0,17536},
            {2048,INT32_MAX,128,0,INT32_MIN}}) {
        reject([&]{ (void)model.short_final_tiled_prefill_scope(base,pos,rows,slot,end); });
    }
    for (int n=1; n<=16; ++n)
        reject([&]{ (void)model.short_final_tiled_prefill_scope(2048,3072,n,0,3072+n); });
    reject([&]{ (void)model.short_tiled_prefill_scope(2048,3072,152,0); });

    // Keep the small-M competitors available at the lower boundary.
    p->df2_fused_linear_enabled=true;
    p->verify_v2_min_m=4;
    bank.p_qkvg_v2_sg16=bank.p_gate_up_v2_sg16=bank.p_linear_v2_sg16=s;

    // Count actual y groups for all adaptive QKVG, GEMM and SwiGLU panels.
    // An assistant adds FC and two context projections to the 52*5 calls.
    auto run_final=[&](int base,int skip,int rows,bool logits,bool df2,int previous=0) {
        const int pos=base+skip, end=pos+rows;
        p->df2_loaded=df2;
        p->df2_fusion_enabled=!logits;
        reset();
        const int rem=rows%128;
        const int panel=!rem || rem>64 ? 128 : rem>32 ? 64 : 32;
        p->p_bf16_gemm32_sg4=p->p_bf16_qkvg32_sg4=p->p_bf16_swiglu_ep32_sg4=panel==32?watch:s;
        p->p_bf16_gemm64_sg8=p->p_bf16_qkvg64_sg8=p->p_bf16_swiglu_ep64_sg8=panel==64?watch:s;
        p->p_bf16_gemm128_sg8=p->p_bf16_qkvg128_sg8=p->p_bf16_swiglu_ep128_sg8=panel==128?watch:s;
        cmd.watchedGroupsY=cmd.watchedThreads=0;
        cmd.watchSingleY=rows<128;
        {
            auto hold=previous ? model.fine_tiled_append_scope(base,base+previous,pos,rows,0,end)
                               : model.short_final_tiled_prefill_scope(base,pos,rows,0,end);
            reject([&]{ (void)model.short_tiled_prefill_scope(0,1920,128,0); });
            reject([&]{ model.forward_kv_only(ids.data(),rows,pos); });
            CHECK(p->short_tile.cold_rows==unsigned(end-base));
            if (logits) {
                std::vector<float> out;
                model.forward_logits(ids.data(),rows,pos,out);
                CHECK(out.size()==128);
            } else (void)model.forward_and_greedy(ids.data(),rows,pos);
            CHECK(p->qkvg_deq_sg8_calls==52 && p->gate_up_deq_sg8_calls==52);
            CHECK(p->attn_gqa_devq64_calls==52 && !p->attn_gqa_splitkv_calls);
            CHECK(!p->last_layer_kv_stop_chunks && p->target_lm_head_calls==1);
            if (df2) {
                model.commit_dspark_context(rows,pos);
                CHECK(model.has_pending_dspark_commit()==!logits);
                if (!logits) CHECK(p->pending_df2_commit.cold_rows==unsigned(end-base));
            }
        }
        CHECK(!p->short_tile.rows && !p->short_tile.cold_rows);
        model.flush_pending_dspark_commit();
        const unsigned calls=df2?263:260;
        const unsigned groups=(panel==128 ? rows/128 : 0)+(rem!=0);
        CHECK(cmd.watchedGroupsY==calls*groups);
        CHECK(cmd.watchedThreads==(panel==32?128:256));
        CHECK(p->dequant_ffn_calls==156 && p->dequant_other_calls==(df2?55u:52u));
        reset();
        (void)model.forward_and_greedy(ids.data(),rows,pos);
        CHECK(!p->qkvg_deq_sg8_calls && !p->gate_up_deq_sg8_calls);
        CHECK(p->qkvg_mpp32_calls+p->qkvg_mpp64_calls==52);
        if (rows<=256) CHECK(p->attn_gqa_splitkv_calls==52);
    };
    for (int rows:{17,32,33,57,64,65,116,127,128,129,144,152,160,161,192,193,255,256,257,288,289,320,321,383,384}) {
        run_final(2048,1024,rows,false,true);
        run_final(2048,1024,rows,true,true);
    }
    model.draft_k=7;
    // Same-length edits retain the 2048-row cold plan through a deferred
    // DF2 commit, but cannot run through the stock KV-only scope.
    {
        const auto old_df2=model.df2;
        const int cap=p->df2_kv_cap;
        model.df2.loaded=p->df2_loaded=p->df2_fusion_enabled=true;
        p->df2_kv_cap=ink::MuseGlimmerConfig::dflash2_kv_cap_for(2048);
        p->p_bf16_gemm128_sg8=p->p_bf16_qkvg128_sg8=p->p_bf16_swiglu_ep128_sg8=s;
        p->p_bf16_gemm64_sg8=p->p_bf16_qkvg64_sg8=p->p_bf16_swiglu_ep64_sg8=watch;
        CHECK(model.supports_fine_tiled_edit());
        const int saved_trunc=model.inplace_max_trunc_;
        model.inplace_max_trunc_=8192;
        CHECK(model.supports_branch_tiles());
        CHECK(model.branch_tile_hit(2048,3370,3188,3132)==3072);
        CHECK(model.branch_tile_hit(2048,4096,3188,3132)==0);
        model.inplace_max_trunc_=8191;
        CHECK(!model.supports_branch_tiles());
        model.inplace_max_trunc_=8192;
        auto fail=[&](auto& field,auto bad) {
            auto saved=field;
            field=bad;
            CHECK(!model.supports_fine_tiled_edit() && !model.supports_branch_tiles());
            reject([&]{ (void)model.fine_tiled_edit_scope(2048,4096,4073,4056,40,0,4096); });
            field=saved;
        };
        fail(model.df2.loaded,false);
        fail(p->df2_loaded,false);
        fail(p->df2_fusion_enabled,false);
        fail(p->df2_block,7);
        fail(p->df2_kv_cap,8192);
        fail(p->p_df2_k_rope_store_ring_kv,nil);
        fail(p->gpu_df2_verify_mode,ink::MgGpuDf2VerifyMode::Auto);
        fail(p->p_bf16_gemm64_sg8,nil);
        fail(p->p_bf16_qkvg64_sg8,nil);
        fail(p->p_bf16_swiglu_ep64_sg8,nil);
        fail(p->resident_bf16_mode,ink::MgResidentBf16Mode::AllLinear);
        fail(model.draft_k,2);
        fail(model.max_slots,2);
        fail(p->prefill_layers_per_command,4);
        fail(p->gqa_balanced_split_enabled,true);
        for (auto [base,previous,lcp,pos,rows,slot,end] : std::vector<std::array<int,7>>{
                {0,2048,2025,2008,40,0,2048},{2048,4073,4073,4056,40,0,4096},
                {2048,4096,4073,4056,40,1,4096},{2048,4096,4096,4056,40,0,4096},
                {2048,4096,4031,4032,64,0,4096},{2048,4096,4073,4048,48,0,4096},
                {2048,4096,4073,4056,40,0,4097},{16384,18432,18409,18392,40,0,18432}}) {
            reject([&]{ (void)model.fine_tiled_edit_scope(base,previous,lcp,pos,rows,slot,end); });
        }
        cmd.watchSingleY=true;
        for (int d:{1,23,39,40,41,48,49,55,56,57,64}) {
            const int end=10240, rows=d<=40?40:d<=48?48:d<=56?56:64, pos=end-rows;
            reset();
            cmd.watchedGroupsY=cmd.watchedThreads=0;
            reject([&]{ (void)model.short_tiled_prefill_scope(8192,pos,rows,0); });
            {
                auto hold=model.fine_tiled_edit_scope(8192,end,end-d,pos,rows,0,end);
                CHECK(p->short_tile.fine_edit && p->short_tile.cold_rows==2048);
                reject([&]{ model.forward_kv_only(ids.data(),rows,pos); });
                reject([&]{ (void)model.forward_and_greedy(ids.data(),rows-1,pos); });
                reject([&]{ (void)model.short_tiled_prefill_scope(8192,10112,128,0); });
                (void)model.forward_and_greedy(ids.data(),rows,pos);
                CHECK(p->attn_gqa_devq64_calls==52 && !p->attn_gqa_splitkv_calls);
                CHECK(p->qkvg_deq_sg8_calls==52 && p->gate_up_deq_sg8_calls==52);
                CHECK(!p->last_layer_kv_stop_chunks && p->target_lm_head_calls==1);
                reject([&]{ model.commit_dspark_context(rows-1,pos); });
                model.commit_dspark_context(rows,pos);
                CHECK(model.has_pending_dspark_commit() && p->pending_df2_commit.cold_rows==2048);
            }
            CHECK(!p->short_tile.rows && !p->short_tile.fine_edit);
            model.flush_pending_dspark_commit();
            CHECK(cmd.watchedGroupsY==263 && cmd.watchedThreads==256);
            reset();
            (void)model.forward_and_greedy(ids.data(),rows,pos);
            CHECK(p->qkvg_mpp32_calls==52 && p->attn_gqa_splitkv_calls==52);
        }
        set_fault(cmd,Fault::Failed);
        bool failed=false;
        try {
            auto hold=model.fine_tiled_edit_scope(2048,4096,4073,4056,40,0,4096);
            (void)model.forward_and_greedy(ids.data(),40,4056);
        } catch (const std::runtime_error&) { failed=true; }
        CHECK(failed && !p->short_tile.rows && !p->short_tile.fine_edit && !model.has_pending_dspark_commit());
        set_fault(cmd,Fault::None);
        cmd.watchSingleY=false;
        model.inplace_max_trunc_=saved_trunc;
        model.df2=old_df2;
        p->df2_kv_cap=cap;
    }
    // Legacy QK and attention are independent of the later-chunk DevQ64 guard.
    {
        using Impl = std::remove_pointer_t<decltype(p)>;
        using Caller = Impl::LinearCaller;
        using Path = Impl::LinearPath;
        auto enabled=[&](int a) { return model.supports_first_tiled_append(a); };
        p->df2_loaded=true;
        p->p_qk=p->p_attn_p=s;
        CHECK(enabled(32) && enabled(128) && !enabled(0) && !enabled(64));
        auto fail=[&](auto& field,auto bad) {
            auto good=field;
            field=bad;
            CHECK(!enabled(32) && !enabled(128));
            reject([&]{ (void)model.first_tiled_append_scope(0,900,896,61,0,957,128); });
            field=good;
        };
        fail(p->p_qk,nil); fail(p->p_attn_p,nil);
        auto small=(id<MTLComputePipelineState>)[MgFakeSubmission new];
        ((MgFakeSubmission*)small).maxThreads=31;
        fail(p->p_qk,small);
        ((MgFakeSubmission*)small).maxThreads=255;
        fail(p->p_attn_p,small);
        fail(model.max_slots,2); fail(model.draft_k,3); fail(p->attn_split_kv_mode,4);
        fail(p->gqa_attn_mode,1); fail(p->metal4_lib,false); fail(p->gqa_balanced_split_enabled,true);
        fail(p->prepack_eff,ink::MgPrepackMode::GateUpPair); fail(p->prefill_layers_per_command,4);
        fail(p->resident_bf16_mode,ink::MgResidentBf16Mode::AllLinear);
        fail(p->resident_bf16_effective,ink::MgResidentBf16Mode::AllLinear);
        fail(p->resident_bf16_active,true); fail(p->resident_bf16_bytes,1u); fail(p->load_dequant_calls,1u);
        fail(p->layers.back().kv_cap,0u); fail(p->layers.front().mlp_down_proj.is_int4,false);
        fail(p->df2_layers.front().k_proj.is_int4,false); fail(p->p_bf16_qkvg32_sg4,nil);
        for (auto [base,prev,pos,rows,slot,end,align] : std::vector<std::array<int,7>>{
                {2048,2948,2944,61,0,3005,128},{0,384,384,57,0,441,128},
                {0,900,896,61,1,957,128},{0,900,896,60,0,957,128},
                {0,960,896,121,0,1017,32},{0,960,960,57,0,1017,128},
                {0,960,960,57,0,1017,64},{0,512,512,32,0,544,32},
                {0,512,512,129,0,641,128},{0,1991,1920,128,0,2048,128},
                {0,1992,1984,65,0,2049,32},{0,INT32_MIN,INT32_MIN,1,0,INT32_MAX,32}}) {
            reject([&]{ (void)model.first_tiled_append_scope(base,prev,pos,rows,slot,end,align); });
        }
        auto legacy=(id<MTLComputePipelineState>)[MgFakeSubmission new];
        p->p_attn_p=legacy; cmd.watched=legacy; cmd.watchSingleY=false;
        auto run_first=[&](int old,int end,int align,bool logits,bool df2) {
            const int pos=old/align*align,rows=end-pos;
            p->df2_loaded=df2;
            p->df2_fusion_enabled=!logits;
            for (const auto& l:p->layers) for (int n:{old,end}) {
                auto plan=p->make_attn_plan(l,model.cfg,n,0,32,2,128,-1);
                CHECK(ink::mg_first_append_attention(plan,n));
                CHECK(!ink::mg_first_append_attention(plan,n==old?end:old));
                plan.fallback_reason=ink::MgAttnFallback::GqaDisabled;
                CHECK(!ink::mg_first_append_attention(plan,n));
            }
            reset();
            cmd.watchedGroupsY=cmd.watchedThreads=0;
            {
                auto scope=model.first_tiled_append_scope(0,old,pos,rows,0,end,align);
                CHECK(p->short_tile.first_append && p->short_tile.cold_rows==unsigned(end));
                reject([&]{ (void)model.first_tiled_append_scope(0,old,pos,rows,0,end,align); });
                reject([&]{ model.forward_kv_only(ids.data(),rows,pos); });
                reject([&]{ (void)model.forward_and_greedy(ids.data(),rows-1,pos); });
                if (logits) {
                    std::vector<float> scores;
                    model.forward_logits(ids.data(),rows,pos,scores);
                    CHECK(scores.size()==128);
                } else (void)model.forward_and_greedy(ids.data(),rows,pos);
                CHECK(!p->attn_gqa_devq64_calls && p->attn_prefill_legacy_calls==52);
                CHECK(p->attn_splits_act_min==1 && p->attn_splits_act_max==1);
                CHECK(p->attn_fallback_counts[size_t(ink::MgAttnFallback::BelowKvThreshold)]==52);
                CHECK(p->qkvg_deq_sg8_calls==52 && p->gate_up_deq_sg8_calls==52);
                CHECK(!p->last_layer_kv_stop_chunks && p->target_lm_head_calls==1);
                if (df2) {
                    reject([&]{ model.commit_dspark_context(rows-1,pos); });
                    model.commit_dspark_context(rows,pos);
                    CHECK(model.has_pending_dspark_commit()==!logits);
                    if (!logits) CHECK(p->pending_df2_commit.cold_rows==unsigned(end));
                }
            }
            CHECK(!p->short_tile.rows && !p->short_tile.first_append);
            model.flush_pending_dspark_commit();
            CHECK(!model.has_pending_dspark_commit() && p->dequant_calls==(df2?263u:260u));
            CHECK(p->linear_caller_path[size_t(Caller::Df2Ctx)][size_t(Path::DeqBf16Sg8Adapt)]==(df2?3u:0u));
            CHECK(cmd.watchedGroupsY==52u*((rows+31)/32) && cmd.watchedThreads==256);
            reset();
            (void)model.forward_and_greedy(ids.data(),rows,pos);
            CHECK(p->qkvg_mpp32_calls==52 && !p->qkvg_deq_sg8_calls && !p->attn_prefill_legacy_calls);
            CHECK(p->attn_splits_act_min==4 && p->attn_gqa_splitkv_calls==52);
        };
        run_first(385,418,128,false,true);
        run_first(512,569,128,false,true);
        run_first(900,957,128,true,true);
        run_first(1536,1593,128,true,false);
        run_first(960,1017,32,false,true);
        run_first(511,639,128,false,true);
        run_first(511,639,32,true,false);
        run_first(1990,2047,32,true,true);
        set_fault(cmd,Fault::Failed);
        bool failed=false;
        try {
            auto hold=model.first_tiled_append_scope(0,512,512,57,0,569,32);
            (void)model.forward_and_greedy(ids.data(),57,512);
        } catch (const std::runtime_error&) { failed=true; }
        CHECK(failed && !p->short_tile.rows && !p->short_tile.first_append && !model.has_pending_dspark_commit());
        set_fault(cmd,Fault::None);
        p->p_qk=p->p_attn_p=nil;
        cmd.watched=watch;
    }

    // Direct INT4 requires its own explicit scope and cold split plan.
    {
        using Impl = std::remove_pointer_t<decltype(p)>;
        using Caller = Impl::LinearCaller;
        using Path = Impl::LinearPath;
        auto active = [&](int panel) { return model.supports_direct_tiled_append(panel); };
        p->df2_loaded=true;
        CHECK(active(32) && active(64) && !active(0) && !active(128));
        auto fail=[&](auto& field,auto bad,bool thirty_two,bool sixty_four) {
            auto good=field;
            field=bad;
            CHECK(active(32)==thirty_two && active(64)==sixty_four);
            if (!thirty_two) reject([&]{ (void)model.direct_tiled_append_scope(2048,2219,2208,68,0,2276,32); });
            if (!sixty_four) reject([&]{ (void)model.direct_tiled_append_scope(2048,2352,2304,105,0,2409,64); });
            field=good;
        };
        fail(model.draft_k,3,false,false);
        fail(p->prefill_layers_per_command,4,false,false);
        fail(p->gqa_balanced_split_enabled,true,false,false);
        fail(p->gqa_attn_mode,1,false,false);
        fail(p->prepack_eff,ink::MgPrepackMode::GateUpPair,false,false);
        fail(p->resident_bf16_mode,ink::MgResidentBf16Mode::AllLinear,false,false);
        fail(p->int4_psos.p_dequant_flat,s,false,false);
        fail(bank.p_qkvg32,nil,false,true);
        fail(bank.p_gate_up32,nil,false,true);
        fail(bank.p_gemm32,nil,false,true);
        fail(bank.p_qkvg64,nil,true,false);
        fail(bank.p_gate_up64,nil,true,false);
        fail(bank.p_gemm64,nil,true,false);
        fail(p->p_attn_gqa_reduce,nil,false,true);
        fail(p->d_attn_part_ml,nil,false,true);
        fail(p->d_attn_part_o,nil,false,true);
        MgFakeResidentBuffer* scratch=[MgFakeResidentBuffer new];
        scratch.length=1023*32*128*4;
        fail(p->d_attn_part_o,(id<MTLBuffer>)scratch,false,true);
        auto small=(id<MTLComputePipelineState>)[MgFakeSubmission new];
        ((MgFakeSubmission*)small).maxThreads=127;
        fail(bank.p_gemm32,small,false,true);
        ((MgFakeSubmission*)small).maxThreads=255;
        fail(bank.p_gemm64,small,true,false);
        for (auto [base,prev,pos,rows,slot,end,panel] : std::vector<std::array<int,7>>{
                {0,171,160,68,0,228,32},{2048,2219,2208,68,1,2276,32},
                {2048,2219,2208,68,0,2276,64},{2048,2219,2208,68,0,2276,0},
                {2048,2219,2208,67,0,2276,32},{2048,2219,2208,64,0,2272,32},
                {2048,2176,2144,89,0,2233,32},{2048,2295,2272,80,0,2352,32},
                {2048,2305,2304,32,0,2336,64},{2048,2409,2368,98,0,2466,64},
                {2048,3146,3144,59,0,3203,32},{2048,2219,2208,68,0,2276,128},
                {16384,16555,16544,68,0,16612,32},{INT32_MIN,INT32_MAX,0,1,0,INT32_MAX,32}}) {
            reject([&]{ (void)model.direct_tiled_append_scope(base,prev,pos,rows,slot,end,panel); });
        }
        auto run_direct=[&](int base,int old,int end,int skip,int panel,bool logits,bool df2) {
            const int pos=base+skip, rows=end-skip;
            const bool narrow=panel==32;
            const auto path=narrow?Path::Mpp32:Path::Mpp64;
            auto count=[&](Caller caller) { return p->linear_caller_path[size_t(caller)][size_t(path)]; };
            p->df2_loaded=df2;
            p->df2_fusion_enabled=!logits;
            bank.p_qkvg32=bank.p_gate_up32=bank.p_gemm32=narrow?watch:s;
            bank.p_qkvg64=bank.p_gate_up64=bank.p_gemm64=narrow?s:watch;
            cmd.watchedGroupsY=cmd.watchedThreads=0;
            cmd.watchSingleY=false;
            reset();
            {
                auto scope=model.direct_tiled_append_scope(base,base+old,pos,rows,0,base+end,panel);
                CHECK(p->short_tile.direct_panel==panel && p->short_tile.cold_rows==unsigned(end));
                reject([&]{ model.forward_kv_only(ids.data(),rows,pos); });
                reject([&]{ (void)model.fine_tiled_append_scope(base,base+old,pos,rows,0,base+end); });
                reject([&]{ (void)model.forward_and_greedy(ids.data(),rows-1,pos); });
                if (logits) {
                    std::vector<float> scores;
                    model.forward_logits(ids.data(),rows,pos,scores);
                    CHECK(scores.size()==128);
                } else (void)model.forward_and_greedy(ids.data(),rows,pos);
                CHECK(p->attn_gqa_devq64_calls==52 && p->attn_gqa_splitkv_calls==(narrow?52u:0u));
                CHECK(p->attn_splits_act_min==(narrow?4u:1u) && p->attn_splits_act_min==p->attn_splits_act_max);
                CHECK(p->qkvg_mpp32_calls==(narrow?52u:0u) && p->gate_up_mpp32_calls==p->qkvg_mpp32_calls);
                CHECK(p->qkvg_mpp64_calls==(narrow?0u:52u) && p->gate_up_mpp64_calls==p->qkvg_mpp64_calls);
                CHECK(count(Caller::TargetOProj)==52 && count(Caller::TargetMlpDn)==52);
                CHECK(!p->last_layer_kv_stop_chunks && p->target_lm_head_calls==1);
                if (df2) {
                    reject([&]{ model.commit_dspark_context(rows-1,pos); });
                    model.commit_dspark_context(rows,pos);
                    CHECK(model.has_pending_dspark_commit()==!logits);
                    if (!logits) CHECK(p->pending_df2_commit.cold_rows==unsigned(end));
                }
            }
            CHECK(!p->short_tile.rows && !p->short_tile.direct_panel);
            model.flush_pending_dspark_commit();
            CHECK(!model.has_pending_dspark_commit() && !p->dequant_calls);
            CHECK(count(Caller::Df2Ctx)==(df2?3u:0u));
            CHECK(!p->linear_caller_path[size_t(Caller::TargetMlpDn)][size_t(Path::Mpp32SplitK)]);
            CHECK(!p->linear_caller_path[size_t(Caller::Df2Ctx)][size_t(Path::Mpp32SplitK)]);
            CHECK(cmd.watchedGroupsY==(df2?211u:208u)*((rows+panel-1)/panel));
            CHECK(cmd.watchedThreads==(narrow?128u:256u));
            reset();
            // Same physical shape outside scope must retain the ordinary plan.
            (void)model.forward_and_greedy(ids.data(),rows,pos);
            CHECK(p->qkvg_mpp32_calls==52 && p->gate_up_mpp32_calls==52 && !p->qkvg_mpp64_calls);
            CHECK(p->attn_splits_act_min>4 && p->attn_gqa_splitkv_calls==52);
        };
        run_direct(2048,133,190,96,32,false,true);
        run_direct(2048,190,247,160,32,true,true);
        run_direct(10240,171,228,160,32,false,true);
        run_direct(2048,129,193,128,32,true,false);
        run_direct(2048,129,256,128,32,false,true);
        run_direct(2048,257,289,256,64,true,false);
        run_direct(10240,304,361,256,64,false,true);
        run_direct(2048,320,384,320,64,true,true);
        run_direct(2048,257,384,256,64,false,true);
        p->df2_loaded=true;
        set_fault(cmd,Fault::Failed);
        bool failed=false;
        try {
            auto hold=model.direct_tiled_append_scope(2048,2219,2208,68,0,2276,32);
            (void)model.forward_and_greedy(ids.data(),68,2208);
        } catch (const std::runtime_error&) { failed=true; }
        CHECK(failed && !p->short_tile.rows && !p->short_tile.direct_panel && !model.has_pending_dspark_commit());
        set_fault(cmd,Fault::None);
        bank.p_qkvg32=bank.p_gate_up32=bank.p_gemm32=s;
        bank.p_qkvg64=bank.p_gate_up64=bank.p_gemm64=s;
    }
    run_final(2048,512,17,false,false);     // 529-row cold, 17-row panel
    run_final(14336,1920,127,true,false);   // 2047-row cold, 127-row panel
    model.draft_k=7;
    CHECK(model.supports_fine_tiled_append());
    p->gqa_balanced_split_enabled=true;
    CHECK(!model.supports_fine_tiled_append());
    p->gqa_balanced_split_enabled=false;
    for (int n : {33,57,59,64,65,127,128}) {
        run_final(2048,1096,n,false,true,1098);
        run_final(10240,1096,n,true,true,1098);
    }
    run_final(2048,384,33,true,false,385);
    reject([&]{ (void)model.fine_tiled_append_scope(2048,3146,3145,58,0,3203); });
    reject([&]{ (void)model.fine_tiled_append_scope(2048,3146,3144,59,1,3203); });
    reject([&]{ (void)model.fine_tiled_append_scope(2048,3146,3144,60,0,3203); });
    reject([&]{ (void)model.fine_tiled_append_scope(2048,3146,3144,32,0,3176); });
    p->df2_loaded=true;
    model.draft_k=15;
    CHECK(!model.supports_fine_tiled_append());
    reject([&]{ (void)model.fine_tiled_append_scope(2048,3146,3144,59,0,3203); });
    model.draft_k=7;
    run_final(2048,384,129,false,false);    // 513-row cold lower bound
    run_final(14336,1792,255,true,false);   // 2047-row cold upper bound
    set_fault(cmd,Fault::Failed);
    threw=false;
    try {
        auto hold=model.short_final_tiled_prefill_scope(2048,3072,152,0,3224);
        (void)model.forward_and_greedy(ids.data(),152,3072);
    } catch (const std::runtime_error&) { threw=true; }
    CHECK(threw && !p->short_tile.cold_rows && !model.has_pending_dspark_commit());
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

void check_final_prefill_commands() {
    const auto run = [](int rows, int pos, int limit, bool stop, bool grouped, bool fail = false) {
        MuseGlimmerModel model;
        auto* cmd = [MgFakeSubmission new];
        configure(model, cmd, true);
        set_fault(cmd, fail ? Fault::Failed : Fault::None);
        configure_tiled_int4(model, cmd);
        auto* p = MgTestAccess::impl(model);
        p->slot_prefilled_pos[0] = pos;
        std::vector<int32_t> tokens(rows, 42);
        std::atomic<bool> cancelled{stop};
        int32_t first = -9;
        bool ok = false, threw = false;
        try {
            ok = model.forward_and_greedy_checked(tokens.data(), rows, pos, 0, first, limit, &cancelled);
        } catch (const std::runtime_error&) { threw = true; }
        const bool complete = !(fail || (grouped && stop));
        CHECK(threw == fail && ok == complete);
        CHECK(first == (complete ? 42 : -9));
        CHECK(p->slot_prefilled_pos[0] == pos + (complete ? rows : 0));
        CHECK(!model.has_pending_dspark_commit());
        CHECK(cmd.commits == (grouped && complete ? (52 + limit - 1) / limit : 1));
        CHECK(cmd.waits == cmd.commits);
        set_fault(cmd, Fault::None);
    };
    for (int span : {4, 8, 16}) {
        run(385, 2048, span, false, true);
        run(1280, 4096, span, true, true);
        run(2048, 0, span, false, true);
    }
    run(1280, 4096, 4, true, true, true);
    run(384, 2048, 4, true, false);
    run(1280, 4097, 4, true, false);
    run(1280, 4096, 0, true, false);
    run(1280, 4096, 5, true, false);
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
    for (int stop : {1, 4, 6, 7, 8}) {
        MuseGlimmerModel model;
        auto* cmd = [MgFakeSubmission new];
        configure(model, cmd, true);
        set_fault(cmd, Fault::None);
        auto* p = MgTestAccess::impl(model);
        std::atomic<bool> cancelled{false};
        int encodes = 0;
        const bool complete = p->submit_forward_layers(52, 8, 2048, 131072,
            [&](id<MTLComputeCommandEncoder>, int, int) {
                if (++encodes == stop) cancelled.store(true, std::memory_order_relaxed);
            }, &cancelled);
        CHECK(complete == (stop >= 7));
        CHECK(encodes == std::min(stop, 7) && cmd.commits == encodes && cmd.waits == encodes);
        CHECK(!model.has_pending_dspark_commit());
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

void check_native_nvfp4_tiles() {
    using ink::mg_nvfp4_tiled_hit;
    CHECK(mg_nvfp4_tiled_hit(4092,2048,4096,4096)==3584);
    CHECK(mg_nvfp4_tiled_hit(4092,2048,4097,4608)==3584);
    CHECK(mg_nvfp4_tiled_hit(1536,0,2048,2048)==1536);
    CHECK(mg_nvfp4_tiled_hit(2175,2048,4096,4096)==2048);
    CHECK(mg_nvfp4_tiled_hit(2176,2048,4096,4096)==2176);
    CHECK(mg_nvfp4_tiled_hit(4096,2048,4096,4097)==2048);  // No promotion
    CHECK(mg_nvfp4_tiled_hit(4130,2048,4096,4200)==2048);  // Generated overlap
    CHECK(mg_nvfp4_tiled_hit(4092,2048,4096,4097)==2048);  // Final to KV-only
    CHECK(mg_nvfp4_tiled_hit(4092,2048,4097,4096)==2048);  // KV-only to final
    CHECK(mg_nvfp4_tiled_hit(3068,2048,3072,3072)==2048);  // Partial
    CHECK(mg_nvfp4_tiled_hit(3072,2048,3072,3224)==2048);
    CHECK(mg_nvfp4_tiled_hit(4092,2048,0,4096)==2048);
    CHECK(ink::mg_checked_prefill_hit(3584,true,[](int p) { return p==2048; })==2048);
    CHECK(ink::mg_checked_prefill_hit(3584,true,[](int) { return false; })==0);
    for (int raw=2048;raw<4096;++raw) {
        int hit=mg_nvfp4_tiled_hit(raw,2048,4096,4096);
        CHECK(hit<=raw && hit%128==0 && 4096-hit>=512);
        CHECK(ink::mg_tiled_complete_step(2048,hit,hit,4096-hit,4096));
    }

    // Two target layers exercise both attention kinds. Eligibility depends on
    // each loaded projection and ring, independent of a checkpoint layer count.
    MgFakeSubmission* cmd=[MgFakeSubmission new];
    set_fault(cmd,Fault::None);
    MuseGlimmerModel model;
    configure(model,cmd,true);
    model.cfg=ink::MuseGlimmerConfig{};
    model.cfg.num_hidden_layers=2;
    model.cfg.vocab_size=128;
    model.num_snapshots=0;
    model.max_seq_len=16384;
    model.max_batch_tokens=2048;
    model.draft_k=7;
    model.df2.loaded=true;
    auto* p=MgTestAccess::impl(model);
    p->gpu_name="Apple M3 Ultra";
    p->opt_profile_effective=ink::MgOptProfile::M3Ultra;
    p->metal4_lib=p->has_nvfp4_weights=p->nvfp4_fast_alu_enabled=p->nvfp4_alu_v3_enabled=true;
    p->kv_only_prefill_mode=3;
    auto b=(id<MTLBuffer>)cmd;
    auto s=(id<MTLComputePipelineState>)cmd;
    p->p_k_kv_write=p->p_qk_gqa=p->p_attn_gqa_devq64=p->p_attn_gqa_reduce=s;
    p->p_bf16_gemm128_sg8=p->p_bf16_gemm64_sg8=p->p_bf16_gemm32_sg4=s;
    p->p_bf16_qkvg128_sg8=p->p_bf16_qkvg64_sg8=p->p_bf16_qkvg32_sg4=s;
    p->p_bf16_swiglu_ep128_sg8=p->p_bf16_swiglu_ep64_sg8=p->p_bf16_swiglu_ep32_sg4=s;
    p->p_dequant_qkvg=p->p_dequant_bf16=p->p_df2_concat_taps=p->p_df2_rmsnorm=s;
    p->d_q_gqa=p->d_logits_f32=p->d_w_deq=b;
    p->d_w_deq_cap=b.length;
    auto packed=[&](auto& w,uint32_t n,uint32_t k) {
        w.fp4=w.sc=b; w.N=n; w.K=k;
    };
    p->layers.resize(2);
    for (int i=0;i<2;++i) {
        auto& l=p->layers[i];
        l.is_sliding=i==0;
        l.kv_cap=i?16384:10240;
        l.slot_stride=l.kv_cap*256u;
        l.k_cache=l.v_cache=b;
        packed(l.q_proj,4096,6656); packed(l.k_proj,256,6656); packed(l.v_proj,256,6656);
        packed(l.gate_proj,4096,6656); packed(l.o_proj,6656,4096);
        packed(l.mlp_gate_proj,19968,6656); packed(l.mlp_up_proj,19968,6656);
        packed(l.mlp_down_proj,6656,19968);
    }
    p->df2_hidden=6656; p->df2_head_dim=128; p->df2_kv_heads=8;
    p->df2_window=p->df2_aux_stride=2048; p->df2_kv_cap=10240;
    p->df2_num_layers=1; p->df2_layers.resize(1);
    p->df2_k_cache=p->df2_v_cache={b};
    p->df2_ctx_cat=p->df2_ctx_norm=p->df2_ctx_fc=p->df2_ctx_k=p->df2_ctx_v=b;
    packed(p->df2_fc,6656,6656);
    packed(p->df2_layers[0].k_proj,1024,6656);
    packed(p->df2_layers[0].v_proj,1024,6656);
    auto supported=[&] {return model.supports_native_nvfp4_tiled_prefill_reuse();};
    CHECK(!coding_tiles(model).effective.tiled);
    const auto native = coding_tiles(model, true).effective;
    CHECK(native.tiled && native.nvfp4 && !native.options.short_tiles && !native.options.append_tiles &&
          !native.options.partial_tiles && !native.options.fine_append);
    CHECK(supported() && !model.supports_tiled_prefill_reuse() &&
          !model.supports_short_tiled_prefill_reuse());
    auto deny=[&](auto& field,auto bad) {
        auto good=field;
        field=bad;
        CHECK(!supported());
        field=good;
    };
    deny(model.max_slots,2); deny(model.max_batch_tokens,1024); deny(model.num_snapshots,1);
    deny(model.profile_stages,true); deny(model.spec_ngram,true); deny(model.draft_k,15);
    deny(p->has_int4_weights,true); deny(p->nvfp4_alu_v3_enabled,false);
    deny(p->p_dequant_qkvg,nil); deny(p->p_dequant_bf16,nil); deny(p->p_attn_gqa_devq64,nil);
    deny(p->d_q_gqa,nil); deny(p->attn_split_kv_mode,4); deny(p->w9_direct,true);
    deny(p->layers[0].q_proj.gscale,INFINITY); deny(p->layers[1].o_proj.sc,nil);
    deny(p->layers[1].k_proj.is_int4,true); deny(p->layers[0].slot_stride,0u);
    deny(p->df2_loaded,false); deny(p->df2_layers[0].k_proj.is_int4,true);
    deny(p->df2_target_layer_ids[0],3); deny(p->df2_fc.K,128u); deny(p->df2_ctx_cat,nil);
    CHECK(supported());

    std::array<int32_t,2048> ids{};
    for (int rows:{512,640,1024,1920,2048}) for (bool last:{false,true}) {
        const int pos=4096-rows;
        p->reset_trace(); p->trace_dispatch=p->trace_printed=true;
        if (last) (void)model.forward_and_greedy(ids.data(),rows,pos);
        else model.forward_kv_only(ids.data(),rows,pos);
        model.commit_dspark_context(rows,pos);
        model.flush_pending_dspark_commit();
        const unsigned layers=last?2:1;
        CHECK(p->qkvg_deq_sg8_calls==layers && p->gate_up_deq_sg8_calls==layers);
        CHECK(p->attn_gqa_devq64_calls==layers && !p->attn_gqa_splitkv_calls);
        CHECK(p->last_layer_kv_proj_chunks==unsigned(!last));
        CHECK(p->dequant_ffn_calls==3*layers && p->dequant_other_calls==(last?5u:6u));
        CHECK(!p->short_tile.rows && !model.has_pending_dspark_commit());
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

#include "test_mg_tree_commands.inc"

// A self-consistent safetensors file can still be too short for the model.
static void check_target_norm_width() {
    const std::string header = R"({"model.norm.weight":{"dtype":"BF16","shape":[7],"data_offsets":[0,14]}})";
    const uint64_t length = header.size();
    std::string data(reinterpret_cast<const char*>(&length), sizeof(length));
    data += header;
    data.append(14, '\0');
    auto path = (std::filesystem::temp_directory_path() / "mg-norm-XXXXXX").string();
    const int fd = mkstemp(path.data());
    CHECK(fd >= 0);
    CHECK(write(fd, data.data(), data.size()) == ssize_t(data.size()));
    CHECK(close(fd) == 0);
    TreeMock t;
    try { t.model.st.open(path); }
    catch (...) { unlink(path.c_str()); throw; }
    CHECK(unlink(path.c_str()) == 0);
    auto load = [&](uint32_t d) { return t.p->load_bf16(t.model.st, "model.norm.weight", d); };
    // The 16-byte minimum allocation would mask the missing eighth element.
    tree_throws([&]{ load(8); }, "Short BF16 tensor model.norm.weight");
    CHECK(!t.cmd->allocations && !t.p->weight_bytes_total);
    CHECK(load(7) && load(6));  // exact width and padded storage
}

int main() {
    @autoreleasepool {
        check_target_norm_width();
        check_mg_tree_commands();
        check_native_nvfp4_tiles();
        check_context_bounds();
        check_prefill_commands();
        check_final_prefill_commands();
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
        check_short_tiled_prefill();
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
