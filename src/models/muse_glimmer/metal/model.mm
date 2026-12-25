#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include "models/muse_glimmer/metal/model.hpp"
#include "models/muse_glimmer/df2_shape.hpp"
#include "models/muse_glimmer/df2_gains.hpp"
#include "models/muse_glimmer/eight_row.hpp"
#include "models/muse_glimmer/tiled_reuse.hpp"
#include "models/muse_glimmer/weight_pack.hpp"
#include "models/muse_glimmer/w8_route.hpp"
#ifdef WARPGRID_METAL_PRECOMPILED
#include "metal/kernels_metallib_embed.hpp"
#else
#include "metal/kernels_source_embed.hpp"
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_set>

#include "models/muse_glimmer/tree_plan.hpp"
#include <utility>

namespace ink {

namespace {

std::mutex g_test_m31_mu;
std::string g_test_m31_src_path;
id<MTLLibrary> g_test_m31_cached_lib = nil;
id<MTLDevice> g_test_m31_cached_dev = nil;
std::mutex g_test_res_bf16_mu;
uint64_t g_test_res_bf16_budget_bytes = 0u;
std::mutex g_test_prepack_mu;
uint64_t g_test_prepack_budget_bytes = 0u;

// A nil encoder silently drops every dispatch, even if the empty buffer completes.
inline id<MTLComputeCommandEncoder> mg_checked_compute(id<MTLCommandBuffer> cb, const char* op) {
    if (!cb) throw std::runtime_error(std::string(op) + " command buffer unavailable");
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) throw std::runtime_error(std::string(op) + " compute encoder unavailable");
    return enc;
}

// Only call after the existing wait. Never read results from a failed submission.
inline void mg_require_completed(id<MTLCommandBuffer> cb, const char* op) {
    if (cb && cb.status == MTLCommandBufferStatusCompleted && cb.error == nil) return;
    const char* detail = cb.error.localizedDescription.UTF8String;
    throw std::runtime_error(std::string(op) + " failed (" + (detail ? detail : "not completed") + ")");
}

inline float mg_bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct GemvParams { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; };
struct Q4ElemParams { uint32_t n; };
struct Q4Df2ConcatParams { uint32_t T; uint32_t D; uint32_t stack_stride; uint32_t n_taps; };
struct Q4Df2RingKvParams { uint32_t T; uint32_t start_pos; uint32_t cap; uint32_t kv_dim; };
struct MgDf2AddParams { uint32_t n; float gain; };
struct MgDf2AddRmsParams { uint32_t T, D; float eps, gain; };
struct Df2RmsParams { uint32_t T; uint32_t D; float eps; };
struct Df2QkRopeParams { uint32_t start_pos; uint32_t T; uint32_t n_heads; uint32_t head_dim; float rope_theta; float eps; };
struct Df2ConvParams { uint32_t T; uint32_t D; uint32_t group_size; uint32_t half_idx; };
struct MgDf2KRopeRingParams {
    uint32_t anchor_pos;
    uint32_t T;
    uint32_t Hkv;
    uint32_t head_dim;
    uint32_t cap;
    float rope_theta;
    float eps;
};
struct MgBf16V2LinearParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t num_splits;
    uint32_t split_stride;
};
struct MgDf2ReduceConv0Params {
    uint32_t B;
    uint32_t D;
    uint32_t group_size;
    uint32_t nG;
    uint32_t num_splits;
    uint32_t split_stride;
};
struct MgDf2ConvAddRmsParams {
    uint32_t T;
    uint32_t D;
    uint32_t group_size;
    float eps;
    uint32_t norm_row_offset;
    uint32_t sum_rounded_bf16;
    float gain;
};
static_assert(sizeof(MgDf2ConvAddRmsParams) == 28 && sizeof(MgDf2AddRmsParams) == 16 &&
              sizeof(MgDf2AddParams) == 8);
struct Df2DraftAttnParams {
    uint32_t anchor_pos; uint32_t B; uint32_t cap; uint32_t is_local;
    uint32_t window_size; uint32_t n_heads; uint32_t n_kv_heads; uint32_t head_dim;
};
struct Df2TopKSplitParams { uint32_t M; uint32_t V; uint32_t num_splits; };

struct MgEmbedParams {
    uint32_t T;
    uint32_t D;
    uint32_t vocab_size;
    float gscale;
    float eps;
};

struct MgRmsNormParams {
    uint32_t rows;
    uint32_t D;
    float eps;
    uint32_t centered;
    uint32_t has_weight;
};

struct MgPostNormResParams {
    uint32_t rows;
    uint32_t D;
    float post_eps;
    float next_eps;
    uint32_t next_centered;
};

struct MgNvfp4GemvParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    float gscale;
};

struct MgSplitKPostNormParams {
    uint32_t rows;
    uint32_t D;
    uint32_t num_splits;
    uint32_t split_stride;
    float post_eps;
    float next_eps;
    uint32_t next_centered;
    uint32_t do_pre_norm;
    uint32_t has_tap;
    uint32_t pad0;
};

struct MgNvfp4QkvgParams {
    uint32_t M;
    uint32_t K;
    uint32_t Nq;
    uint32_t Nk;
    uint32_t Nv;
    uint32_t Ng;
    float gsq;
    float gsk;
    float gsv;
    float gsg;
};

struct MgNvfp4GateUpParams {
    uint32_t M;
    uint32_t inter;
    uint32_t K;
    float gsg;
    float gsu;
};

struct MgBf16GemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t m_offset;
};

struct MgBf16QkvgParams {
    uint32_t M;
    uint32_t K;
    uint32_t Nq;
    uint32_t Nk;
    uint32_t Nv;
    uint32_t Ng;
    uint32_t m_offset;
    uint32_t pad0;
    float gsq;
    float gsk;
    float gsv;
    float gsg;
};

struct MgSwigluParams {
    uint32_t n;
};

struct MgQkRopeParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t slot_id;
    uint64_t slot_stride;
    float rope_theta;
    float eps;
    float qk_scale;
};

struct MgAttnParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t sliding_window;
    uint32_t slot_id;
    uint64_t slot_stride;
};

struct MgAttnSplitKvParams {
    uint64_t slot_stride;
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t sliding_window;
    uint32_t slot_id;
    uint32_t num_splits;
    uint32_t pad0;
};
static_assert(sizeof(MgAttnSplitKvParams) == 48, "MgAttnSplitKvParams layout");

struct MgAttnGqaParams {
    uint64_t slot_stride;
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t sliding_window;
    uint32_t slot_id;
    uint32_t num_splits;
    uint32_t t_padded;
    uint32_t balanced_split;
    uint32_t pad0;
};
static_assert(sizeof(MgAttnGqaParams) == 56, "MgAttnGqaParams layout");

struct MgDf2AttnGqaParams {
    uint32_t anchor_pos;
    uint32_t B;
    uint32_t cap;
    uint32_t window_size;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t num_splits;
    uint32_t balanced_split;
};
static_assert(sizeof(MgDf2AttnGqaParams) == 36, "MgDf2AttnGqaParams layout");

struct MgDf2SelectParams {
    uint32_t nd;
    uint32_t sel_rank;
    uint32_t vocab_size;
    int32_t anchor_tok;
    uint32_t write_verify_tokens;
};
static_assert(sizeof(MgDf2SelectParams) == 20, "MgDf2SelectParams layout");

struct MgSg8LinearParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    float gscale;
    uint32_t num_splits;
    uint32_t split_stride;
};
static_assert(sizeof(MgSg8LinearParams) == 24, "MgSg8LinearParams layout");

struct MgSg8QkvgParams {
    uint32_t M;
    uint32_t K;
    uint32_t Nq;
    uint32_t Nk;
    uint32_t Nv;
    uint32_t Ng;
    float gsq;
    float gsk;
    float gsv;
    float gsg;
    uint32_t num_splits;
    uint32_t pad0;
    uint32_t sq;
    uint32_t sk;
    uint32_t sv;
    uint32_t sg;
    uint32_t off_q;
    uint32_t off_k;
    uint32_t off_v;
    uint32_t off_g;
};
static_assert(sizeof(MgSg8QkvgParams) == 80, "MgSg8QkvgParams layout");

struct MgSplitKReduceParams {
    uint32_t n;
    uint32_t split_stride;
    uint32_t num_splits;
    uint32_t base_offset;
};
static_assert(sizeof(MgSplitKReduceParams) == 16, "MgSplitKReduceParams layout");

struct MgGateUpV2Params {
    uint32_t M;
    uint32_t inter;
    uint32_t K;
    float gsg;
    float gsu;
    uint32_t num_splits;
    uint32_t split_half;
    uint32_t split_stride;
};
static_assert(sizeof(MgGateUpV2Params) == 32, "MgGateUpV2Params layout");

struct Df2QkRopeFusedParams {
    uint32_t anchor_pos;
    uint32_t B;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t head_dim;
    float rope_theta;
    float eps;
};
static_assert(sizeof(Df2QkRopeFusedParams) == 28, "Df2QkRopeFusedParams layout");

struct MgLmHeadParams {
    uint32_t M;
    uint32_t V;
    uint32_t K;
    float gscale;
    float out_mult;
    float softcap;
};

struct MgArgmaxParams {
    uint32_t B;
    uint32_t V;
};

struct MgArgmaxSplitParams {
    uint32_t B;
    uint32_t V;
    uint32_t num_splits;
    uint32_t pad0;
};

struct MetalNvfp4Weight {
    id<MTLBuffer> fp4 = nil;
    id<MTLBuffer> sc = nil;
    uint32_t N = 0;
    uint32_t K = 0;
    float gscale = 1.0f;
    bool is_int4 = false;
    id<MTLBuffer> fp4_packed = nil;
    MgPrepackMode prepack_layout = MgPrepackMode::Off;
};

struct MetalLayerWeights {
    bool is_sliding = true;
    float rope_theta = 500000.0f;
    uint32_t kv_cap = 2048;
    uint64_t slot_stride = 0;

    id<MTLBuffer> input_layernorm = nil;
    id<MTLBuffer> post_attention_layernorm = nil;
    id<MTLBuffer> pre_feedforward_layernorm = nil;
    id<MTLBuffer> post_feedforward_layernorm = nil;

    MetalNvfp4Weight q_proj;
    MetalNvfp4Weight k_proj;
    MetalNvfp4Weight v_proj;
    MetalNvfp4Weight gate_proj;
    MetalNvfp4Weight o_proj;

    MetalNvfp4Weight mlp_gate_proj;
    MetalNvfp4Weight mlp_up_proj;
    MetalNvfp4Weight mlp_down_proj;
    id<MTLBuffer> gate_up_pair_packed = nil;
    MgPrepackMode gate_up_pair_layout = MgPrepackMode::Off;
    id<MTLBuffer> mlp_gate_bf16 = nil;
    id<MTLBuffer> mlp_up_bf16 = nil;
    id<MTLBuffer> mlp_down_bf16 = nil;
    id<MTLBuffer> qkvg_bf16 = nil;
    id<MTLBuffer> o_proj_bf16 = nil;

    bool ffn_bf16_ready() const {
        return mlp_gate_bf16 != nil && mlp_up_bf16 != nil && mlp_down_bf16 != nil;
    }
    bool attn_bf16_ready() const {
        return qkvg_bf16 != nil && o_proj_bf16 != nil;
    }
    bool all_linear_bf16_ready() const {
        return ffn_bf16_ready() && attn_bf16_ready();
    }

    id<MTLBuffer> k_cache = nil;
    id<MTLBuffer> v_cache = nil;
};

struct MetalDf2Layer {
    id<MTLBuffer> input_ln = nil;
    id<MTLBuffer> post_ln = nil;
    id<MTLBuffer> q_norm = nil;
    id<MTLBuffer> k_norm = nil;
    id<MTLBuffer> attn_conv_base = nil;
    id<MTLBuffer> attn_conv_proj = nil;
    id<MTLBuffer> mlp_conv_base = nil;
    id<MTLBuffer> mlp_conv_proj = nil;
    MetalNvfp4Weight q_proj;
    MetalNvfp4Weight k_proj;
    MetalNvfp4Weight v_proj;
    MetalNvfp4Weight o_proj;
    MetalNvfp4Weight gate_proj;
    MetalNvfp4Weight up_proj;
    MetalNvfp4Weight down_proj;
    id<MTLBuffer> gate_up_pair_packed = nil;
    MgPrepackMode gate_up_pair_layout = MgPrepackMode::Off;
};

}

struct MuseGlimmerModel::Impl {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;

    id<MTLComputePipelineState> p_embed = nil;
    id<MTLComputePipelineState> p_rms = nil;
    id<MTLComputePipelineState> p_post_res = nil;
    id<MTLComputePipelineState> p_post_pre = nil;
    id<MTLComputePipelineState> p_gemv1 = nil;
    id<MTLComputePipelineState> p_gemvm[9] = {};
    id<MTLComputePipelineState> p_qkvg1 = nil;
    id<MTLComputePipelineState> p_qkvgm[9] = {};
    id<MTLComputePipelineState> p_gu1 = nil;
    id<MTLComputePipelineState> p_gum[9] = {};
    id<MTLComputePipelineState> p_dequant_bf16 = nil;
    id<MTLComputePipelineState> p_dequant_qkvg = nil;
    id<MTLComputePipelineState> p_bf16_gemm128 = nil;
    id<MTLComputePipelineState> p_bf16_gemm128_sg8 = nil;
    id<MTLComputePipelineState> p_bf16_gemm128_sg4 = nil;
    id<MTLComputePipelineState> p_bf16_gemm64_sg8 = nil;
    id<MTLComputePipelineState> p_bf16_gemm32_sg4 = nil;
    id<MTLComputePipelineState> p_bf16_qkvg128_sg8 = nil;
    id<MTLComputePipelineState> p_bf16_qkvg128_sg4 = nil;
    id<MTLComputePipelineState> p_bf16_qkvg64_sg8 = nil;
    id<MTLComputePipelineState> p_bf16_qkvg32_sg4 = nil;
    id<MTLComputePipelineState> p_bf16_swiglu_ep128_sg8 = nil;
    id<MTLComputePipelineState> p_bf16_swiglu_ep128_sg4 = nil;
    id<MTLComputePipelineState> p_bf16_swiglu_ep64_sg8 = nil;
    id<MTLComputePipelineState> p_bf16_swiglu_ep32_sg4 = nil;
    id<MTLComputePipelineState> p_gemm = nil;
    id<MTLComputePipelineState> p_gemm16 = nil;
    id<MTLComputePipelineState> p_gemm16_splitk = nil;
    id<MTLComputePipelineState> p_gemm32_splitk4 = nil;
    id<MTLComputePipelineState> p_splitk4_reduce = nil;
    id<MTLComputePipelineState> p_qkvg16 = nil;
    id<MTLComputePipelineState> p_qkvg32 = nil;
    id<MTLComputePipelineState> p_qkvg64 = nil;
    id<MTLComputePipelineState> p_gate_up16 = nil;
    id<MTLComputePipelineState> p_gate_up32 = nil;
    id<MTLComputePipelineState> p_gate_up64 = nil;
    id<MTLComputePipelineState> p_gemm64 = nil;
    id<MTLComputePipelineState> p_linear_sg8 = nil;
    id<MTLComputePipelineState> p_gate_up_sg8 = nil;
    id<MTLComputePipelineState> p_gate_up_sg8_2p = nil;
    id<MTLComputePipelineState> p_gate_up_sg8_k128 = nil;
    id<MTLComputePipelineState> p_gate_up_sg8_dbuf = nil;
    id<MTLComputePipelineState> p_gate_up_sg8_sglocal = nil;
    id<MTLComputePipelineState> p_gate_up_sg8_8sg = nil;
    id<MTLComputePipelineState> p_qkvg_sg8 = nil;
    id<MTLComputePipelineState> p_lm_sg8 = nil;
    id<MTLComputePipelineState> p_lm_bn64_sg8 = nil;
    id<MTLComputePipelineState> p_splitk_reduce = nil;
    id<MTLComputePipelineState> p_splitk_post_pre = nil;
    id<MTLComputePipelineState> p_linear_v2_sg8 = nil;
    id<MTLComputePipelineState> p_linear_v2_sg16 = nil;
    id<MTLComputePipelineState> p_qkvg_v2_sg8 = nil;
    id<MTLComputePipelineState> p_qkvg_v2_sg16 = nil;
    id<MTLComputePipelineState> p_qkvg_splitk_reduce = nil;
    id<MTLComputePipelineState> p_gate_up_v2_sg8 = nil;
    id<MTLComputePipelineState> p_gate_up_v2_sg16 = nil;
    id<MTLComputePipelineState> p_gate_up_splitk_reduce = nil;
    id<MTLComputePipelineState> p_lm_v2_sg8 = nil;
    id<MTLComputePipelineState> p_lm_v2_sg16 = nil;
    id<MTLComputePipelineState> p_lm_sg8_argmax = nil;
    id<MTLComputePipelineState> p_lm_v2_sg8_argmax = nil;
    struct Int4PsoBank {
        id<MTLComputePipelineState> p_down8 = nil, p_o8 = nil, p_qkvg8 = nil, p_gate8 = nil;
        id<MTLComputePipelineState> p_reduce4_m8 = nil, p_reduce8_m8 = nil, p_preload_m8 = nil;
        bool df2_gate8_ready = false;
        id<MTLComputePipelineState> p_three_row = nil;
        id<MTLComputePipelineState> p_three_row_1sg = nil;
        int three_row_1sg = 0;
        id<MTLComputePipelineState> p_three_qkvg = nil;
        id<MTLComputePipelineState> p_three_lm = nil;
        bool three_row_o = false;
        id<MTLComputePipelineState> p_embed = nil;
        id<MTLComputePipelineState> p_gemv1 = nil;
        id<MTLComputePipelineState> p_gemvm[9] = {};
        id<MTLComputePipelineState> p_qkvg1 = nil;
        id<MTLComputePipelineState> p_qkvgm[9] = {};
        id<MTLComputePipelineState> p_gu1 = nil;
        id<MTLComputePipelineState> p_gum[9] = {};
        id<MTLComputePipelineState> p_lm1 = nil;
        id<MTLComputePipelineState> p_lmm[9] = {};
        id<MTLComputePipelineState> p_dequant_flat = nil;
        id<MTLComputePipelineState> p_dequant_bf16 = nil;
        id<MTLComputePipelineState> p_dequant_qkvg = nil;
        id<MTLComputePipelineState> p_gemm = nil;
        id<MTLComputePipelineState> p_gemm16 = nil;
        id<MTLComputePipelineState> p_gemm16_splitk = nil;
        id<MTLComputePipelineState> p_gemm32 = nil;
        id<MTLComputePipelineState> p_gemm32_splitk4 = nil;
        id<MTLComputePipelineState> p_gemm64 = nil;
        id<MTLComputePipelineState> p_qkvg16 = nil;
        id<MTLComputePipelineState> p_qkvg32 = nil;
        id<MTLComputePipelineState> p_qkvg64 = nil;
        id<MTLComputePipelineState> p_gate_up16 = nil;
        id<MTLComputePipelineState> p_gate_up32 = nil;
        id<MTLComputePipelineState> p_gate_up64 = nil;
        id<MTLComputePipelineState> p_linear_sg8 = nil;
        id<MTLComputePipelineState> p_gate_up_sg8 = nil;
        id<MTLComputePipelineState> p_gate_up_sg8_2p = nil;
        id<MTLComputePipelineState> p_gate_up_sg8_k128 = nil;
        id<MTLComputePipelineState> p_gate_up_sg8_dbuf = nil;
        id<MTLComputePipelineState> p_gate_up_sg8_sglocal = nil;
        id<MTLComputePipelineState> p_gate_up_sg8_8sg = nil;
        id<MTLComputePipelineState> p_qkvg_sg8 = nil;
        id<MTLComputePipelineState> p_lm_sg8 = nil;
        id<MTLComputePipelineState> p_lm_bn64_sg8 = nil;
        id<MTLComputePipelineState> p_lm_mpp32 = nil;
        id<MTLComputePipelineState> p_linear_v2_sg8 = nil;
        id<MTLComputePipelineState> p_linear_v2_sg16 = nil;
        id<MTLComputePipelineState> p_qkvg_v2_sg8 = nil;
        id<MTLComputePipelineState> p_qkvg_v2_sg16 = nil;
        id<MTLComputePipelineState> p_gate_up_v2_sg8 = nil;
        id<MTLComputePipelineState> p_gate_up_v2_sg16 = nil;
        id<MTLComputePipelineState> p_lm_v2_sg8 = nil;
        id<MTLComputePipelineState> p_lm_v2_sg16 = nil;
        id<MTLComputePipelineState> p_lm_sg8_argmax = nil;
        id<MTLComputePipelineState> p_lm_v2_sg8_argmax = nil;
    } int4_psos;
    struct PrepackPsoBank {
        id<MTLComputePipelineState> p_linear_sg8 = nil;
        id<MTLComputePipelineState> p_linear_v2_sg8 = nil;
        id<MTLComputePipelineState> p_qkvg_sg8 = nil;
        id<MTLComputePipelineState> p_qkvg_v2_sg8 = nil;
        id<MTLComputePipelineState> p_gate_up_sg8_2p = nil;
        id<MTLComputePipelineState> p_gate_up_v2_sg8 = nil;
    };
    PrepackPsoBank prepack_psos;
    PrepackPsoBank int4_prepack_psos;
    bool int4_psos_ready = false;
    bool has_int4_weights = false;
    bool has_nvfp4_weights = false;
    id<MTLComputePipelineState> p_gemm32 = nil;
    id<MTLComputePipelineState> p_copy_bf16 = nil;
    id<MTLComputePipelineState> p_swiglu = nil;
    id<MTLComputePipelineState> p_qk = nil;
    id<MTLComputePipelineState> p_k_kv_write = nil;
    id<MTLComputePipelineState> p_qk_b = nil;
    id<MTLComputePipelineState> p_qk_gqa = nil;
    id<MTLComputePipelineState> p_attn_d = nil;
    id<MTLComputePipelineState> p_attn_d_splitkv = nil;
    id<MTLComputePipelineState> p_attn_d_reduce = nil;
    id<MTLComputePipelineState> p_attn_t1_gqa16 = nil;
    id<MTLComputePipelineState> p_attn_gqa_sram32 = nil;
    id<MTLComputePipelineState> p_attn_gqa_devq64 = nil;
    id<MTLComputePipelineState> p_attn_gqa_direct = nil;
    id<MTLComputePipelineState> p_attn_gqa_reduce = nil;
    // Optional M=8 verification experiment. Never replace the normal
    // pipelines used by the prefill planner, profile gates or short tiles.
    struct CanonicalGqa {
        id<MTLComputePipelineState> sram = nil, devq = nil;
        id<MTLComputePipelineState> tree_sram = nil, tree_devq = nil;
    };
    std::unique_ptr<CanonicalGqa> canonical_gqa;
    id<MTLComputePipelineState> p_attn_b = nil;
    id<MTLComputePipelineState> p_attn_p = nil;
    id<MTLComputePipelineState> p_lm1 = nil;
    id<MTLComputePipelineState> p_lmm[9] = {};
    id<MTLComputePipelineState> p_lm_mpp32 = nil;
    id<MTLComputePipelineState> p_argmax = nil;
    id<MTLComputePipelineState> p_argmax_split = nil;
    id<MTLComputePipelineState> p_argmax_pairs = nil;
    id<MTLBuffer> d_argmax_vals = nil;
    id<MTLBuffer> d_argmax_idxs = nil;
    size_t d_argmax_cap_elems = 0;

    id<MTLComputePipelineState> p_bf16_gemv = nil;
    id<MTLComputePipelineState> p_bf16_gemm32 = nil;
    id<MTLComputePipelineState> p_bf16_add_inplace = nil;
    id<MTLComputePipelineState> p_df2_concat_taps = nil;
    id<MTLComputePipelineState> p_df2_store_ring_kv = nil;
    id<MTLComputePipelineState> p_df2_rmsnorm = nil;
    id<MTLComputePipelineState> p_df2_add_rmsnorm = nil;
    id<MTLComputePipelineState> p_df2_qk_rope = nil;
    id<MTLComputePipelineState> p_df2_qk_rope_fused = nil;
    id<MTLComputePipelineState> p_df2_k_rope_store_ring_kv = nil;
    id<MTLComputePipelineState> p_bf16_linear_v2_sg8 = nil;
    id<MTLComputePipelineState> p_bf16_linear_v2_sg16 = nil;
    id<MTLComputePipelineState> p_df2_splitk_reduce_conv0 = nil;
    id<MTLComputePipelineState> p_df2_conv1_add_rmsnorm = nil;
    id<MTLComputePipelineState> p_df2_conv = nil;
    id<MTLComputePipelineState> p_df2_attn = nil;
    id<MTLComputePipelineState> p_df2_attn_gqa = nil;
    id<MTLComputePipelineState> p_df2_attn_f32_gqa = nil;
    id<MTLComputePipelineState> p_df2_attn_gqa_reduce = nil;
    id<MTLComputePipelineState> p_df2_topk16_split = nil;
    id<MTLComputePipelineState> p_df2_topk16_merge = nil;
    id<MTLComputePipelineState> p_df2_select_top16 = nil;

    MetalNvfp4Weight embed_tokens;
    MetalNvfp4Weight lm_head;
    id<MTLBuffer> final_norm = nil;
    std::vector<MetalLayerWeights> layers;

    id<MTLBuffer> d_tokens = nil;
    id<MTLBuffer> d_out_ids = nil;
    id<MTLBuffer> d_w_deq = nil;
    size_t d_w_deq_cap = 0;
    id<MTLBuffer> d_splitk_buf = nil;
    size_t d_splitk_cap = 0;
    id<MTLBuffer> d_attn_part_ml = nil;
    id<MTLBuffer> d_attn_part_o = nil;
    id<MTLBuffer> d_slots = nil;
    id<MTLBuffer> d_positions = nil;
    id<MTLBuffer> d_hidden = nil;
    id<MTLBuffer> d_norm = nil;
    id<MTLBuffer> d_q = nil;
    id<MTLBuffer> d_q_gqa = nil;
    id<MTLBuffer> d_k = nil;
    id<MTLBuffer> d_v = nil;
    id<MTLBuffer> d_gate = nil;
    id<MTLBuffer> d_attn_out = nil;
    id<MTLBuffer> d_sub_out = nil;
    id<MTLBuffer> d_mlp_gate = nil;
    id<MTLBuffer> d_mlp_up = nil;
    id<MTLBuffer> d_mlp_act = nil;
    id<MTLBuffer> d_logits_f32 = nil;

    std::vector<std::vector<int32_t>> slot_ngram_hist;
    std::vector<NgramGateState> slot_ngram_gate;
    std::vector<size_t> slot_ngram_pre_verify_len;

    bool df2_loaded = false;
    MgDf2Gains df2_gains;
    int df2_num_layers = 5;
    int df2_hidden = 6656;
    int df2_heads = 32;
    int df2_kv_heads = 8;
    int df2_head_dim = 128;
    int df2_inter = 19968;
    int df2_block = 16;
    int df2_window = 2048;
    int df2_kv_cap = 2048;
    int df2_group_size = 16;
    int df2_sel_rank = 256;
    int32_t df2_mask_id = 201818;
    float df2_rope_theta = 500000.0f;
    float df2_eps = 1e-5f;
    int df2_aux_stride = 0;
    std::vector<int> df2_target_layer_ids = {1, 13, 25, 37, 49};
    std::vector<int> df2_precommitted_len;
    std::vector<float> df2_sel_pv;

    MetalNvfp4Weight df2_fc;
    id<MTLBuffer> df2_hidden_norm = nil;
    id<MTLBuffer> df2_final_norm = nil;
    id<MTLBuffer> df2_sel_hproj = nil;
    id<MTLBuffer> df2_sel_pred_cb = nil;
    id<MTLBuffer> df2_sel_succ_cb = nil;
    std::vector<MetalDf2Layer> df2_layers;
    std::vector<id<MTLBuffer>> df2_k_cache;
    std::vector<id<MTLBuffer>> df2_v_cache;
    id<MTLBuffer> b_aux_taps = nil;
    id<MTLBuffer> df2_ctx_cat = nil;
    id<MTLBuffer> df2_ctx_fc = nil;
    id<MTLBuffer> df2_ctx_norm = nil;
    id<MTLBuffer> df2_ctx_k = nil;
    id<MTLBuffer> df2_ctx_v = nil;
    id<MTLBuffer> df2_tok_ids = nil;
    id<MTLBuffer> df2_res = nil;
    id<MTLBuffer> df2_x = nil;
    id<MTLBuffer> df2_xc = nil;
    id<MTLBuffer> df2_dyn = nil;
    id<MTLBuffer> df2_q = nil;
    id<MTLBuffer> df2_k = nil;
    id<MTLBuffer> df2_v = nil;
    id<MTLBuffer> df2_attn_out = nil;
    id<MTLBuffer> df2_attn_part_ml = nil;
    id<MTLBuffer> df2_attn_part_o = nil;
    uint32_t df2_attn_part_max_splits = 0u;
    id<MTLBuffer> df2_proj_out = nil;
    id<MTLBuffer> df2_mlp_g = nil;
    id<MTLBuffer> df2_mlp_u = nil;
    id<MTLBuffer> df2_logits_f32 = nil;
    id<MTLBuffer> df2_h_sel = nil;
    id<MTLBuffer> df2_part_v = nil;
    id<MTLBuffer> df2_part_i = nil;
    id<MTLBuffer> df2_top_v = nil;
    id<MTLBuffer> df2_top_i = nil;
    id<MTLBuffer> df2_sel_drafts = nil;
    id<MTLBuffer> df2_sel_pre_conf = nil;

    struct StageProfile {
        double dequant_ms = 0.0;
        uint64_t dequant_segments = 0;
        double embed_ms = 0.0;
        double norm_ms = 0.0;
        double qkvg_ms = 0.0;
        double attn_ms = 0.0;
        double oproj_ms = 0.0;
        double mlp_gu_ms = 0.0;
        double mlp_dn_ms = 0.0;
        double lm_head_ms = 0.0;
        int steps = 0;
    } prof;

    std::string gpu_name;
    double vram_total_mib = 0.0;
    double model_load_s = 0.0;
    float logit_softcap = 20.0f;
    size_t kv_bytes_total = 0;
    size_t weight_bytes_total = 0;

    struct OptionalPsoStatus {
        std::string name;
        bool ok = false;
        std::string reason;
    };
    std::vector<OptionalPsoStatus> optional_pso_status;

    enum class LinearCaller : uint8_t {
        TargetOProj = 0,
        TargetMlpDn = 1,
        Df2Draft = 2,
        Df2Ctx = 3,
        BatchDecode = 4,
        Other = 5,
        Count = 6
    };
    enum class LinearPath : uint8_t {
        Gemv1 = 0,
        MultiM = 1,
        Mpp16 = 2,
        Mpp16SplitK = 3,
        Mpp32 = 4,
        DeqBf16Mpp128 = 5,
        Mpp128 = 6,
        Sg8 = 7,
        Sg8SplitK = 8,
        Mpp32SplitK = 9,
        Mpp64 = 10,
        DeqBf16Sg8Adapt = 11,
        V2Sg8 = 12,
        V2Sg8SplitK = 13,
        V2Sg16 = 14,
        V2Sg16SplitK = 15,
        Count = 16
    };
    static constexpr size_t kMBucketCount = 17u;
    static constexpr uint32_t kMaxAttnDecodeT = kMgMaxAttnDecodeT;
    static constexpr uint32_t kMaxAttnSplits = kMgMaxAttnSplits;
    static constexpr uint32_t kPrefillMpp32Min = 17u;
    static constexpr uint32_t kPrefillMpp32SplitkMax = 64u;
    static constexpr uint32_t kPrefillMpp32Max = 256u;
    static constexpr uint32_t kPrefillMpp64Max = 384u;
    static constexpr uint32_t kPrefillDeqMin = 385u;
    static constexpr int kMaxPrefixSnapshots = 64;
    static constexpr int kAutoPrefixSnapshots = 16;
    bool metal4_lib = false;
    id<MTLComputePipelineState> test_saved_e5_pso[9] = {};
    id<MTLComputePipelineState> test_saved_e6_pso[4] = {};
    uint32_t linear_multi_m_max = 3u;
    int attn_split_kv_mode = -1;
    int gqa_attn_mode = -1;
    int gqa_balanced_split_mode = -1;
    bool gqa_balanced_split_enabled = false;
    int attn_t1_gqa_mode = -1;
    bool attn_t1_gqa_enabled = false;
    int df2_attn_gqa_mode = -1;
    int df2_attn_gqa_kind = 0;
    bool df2_attn_gqa_enabled = false;
    int df2_fused_linear_mode = -1;
    bool df2_fused_linear_enabled = false;
    int sg8_mode = -1;
    MgGateUpSg8Mode gate_up_sg8_mode = MgGateUpSg8Mode::Auto;
    int prefill_gemm_mode = -1;
    bool w9_flat = false;
    uint64_t w9_flat_calls = 0;
    std::string w10_tile = "off";
    uint64_t w10_calls = 0;
    MgMlpPanels mlp_panels = MgMlpPanels::Off;
    id<MTLComputePipelineState> panel_gemm = nil, panel_up = nil;
    uint64_t mlp_panel_gate_calls = 0, mlp_panel_up_calls = 0;
    uint64_t mlp_panel_down_calls = 0, mlp_panel_joined_calls = 0;
    uint64_t mlp_panel_tail_calls = 0;
    id<MTLComputePipelineState> w10_gemm = nil;
    id<MTLComputePipelineState> w10_up = nil;
    bool w9_sg4 = false;
    uint64_t w9_sg4_calls = 0;
    bool w9_direct = false;
    uint64_t w9_direct_calls = 0;
    int prefix_snaps_mode = -1;
    bool snapshot_window = false;
    MgSnapshotRing swa_snapshot;
    MgSnapshotRing df2_snapshot;
    MgResidentBf16Mode resident_bf16_mode = MgResidentBf16Mode::Off;
    MgResidentBf16Mode resident_bf16_effective = MgResidentBf16Mode::Off;
    bool resident_bf16_active = false;
    uint64_t resident_bf16_bytes = 0u;
    uint32_t load_dequant_calls = 0u;
    std::string resident_bf16_reason = "off";
    MgPrepackMode prepack_req = MgPrepackMode::Off;
    MgPrepackMode prepack_eff = MgPrepackMode::Off;
    MgPrepackScope prepack_scope = MgPrepackScope::AllGateUp;
    size_t prepack_max_mib = 16384u;
    std::string prepack_fallback_reason = "none";
    uint64_t prepack_bytes = 0u;
    double prepack_ms = 0.0;
    int prefix_blit_coalesce_mode = -1;
    bool prefix_blit_coalesce_enabled = false;
    int kv_only_prefill_mode = -1;
    int prefill_layers_per_command = 0;
    bool prefill_command_trace = false;
    int int4_fast_mode = -1;
    bool int4_fast_enabled = false;
    int verify_v2_mode = -1;
    uint32_t verify_v2_min_m = 0u;
    bool verify_v2_enabled = false;
    int df2_fusion_mode = -1;
    bool df2_fusion_enabled = false;
    int packed_unpack_mode = -1;
    bool packed_unpack_enabled = false;
    bool lm_head_bn64_enabled = false;
    int qkvg_fused_reduce_mode = -1;
    bool qkvg_fused_reduce_enabled = false;
    int splitk_norm_fusion_mode = -1;
    bool splitk_norm_fusion_enabled = false;
    int tap_norm_fusion_mode = -1;
    bool tap_norm_fusion_enabled = false;
    int nvfp4_fast_alu_mode = -1;
    bool nvfp4_fast_alu_enabled = false;
    bool nvfp4_alu_v2_enabled = false;
    bool nvfp4_alu_v3_enabled = false;
    int int4_subnorm_alu_mode = -1;
    bool int4_subnorm_alu_enabled = false;
    int norm_2bar_mode = -1;
    bool norm_2bar_enabled = false;
    int fast_argmax_mode = -1;
    bool fast_argmax_enabled = false;
    MgExecProfilePlan prof_plan;
    std::function<void()> inflight_hook;
    static constexpr size_t kPsoTelSlots = 512u;
    std::array<uintptr_t, kPsoTelSlots> pso_tel_keys = {};
    std::array<uint16_t, kPsoTelSlots> pso_tel_bits = {};
    bool in_decode_phase = false;
    struct DeferredSplitK {
        bool deferred = false;
        bool preload_m8 = false;  // Materialized by the matching fixed reduction.
        uint32_t num_splits = 1u;
        uint32_t split_stride = 0u;
    };
    struct TreeReceipt {
        TreeDecision walk;
        uint32_t sequence, pos, rows, remaining;
    };
    static_assert(sizeof(TreeReceipt) == 284 && alignof(TreeReceipt) == 4 &&
                  offsetof(TreeReceipt, sequence) == 268);

    // Allocated once, only for a supported, explicitly requested single-slot run.
    struct TreeBuffers {
        id<MTLComputePipelineState> score = nil, build = nil, prepare = nil, qk = nil;
        id<MTLComputePipelineState> decode = nil, split = nil, sram = nil, devq = nil;
        id<MTLComputePipelineState> gather = nil, gather_taps = nil;
        id<MTLComputePipelineState> device_walk = nil, device_kv = nil, device_taps = nil;
        id<MTLBuffer> receipt = nil;
        id<MTLBuffer> k = nil, v = nil, scores = nil, plan = nil, paths = nil, ready = nil;
        TreePlanParams params{};
        uint32_t rows = 0, sequence = 0;
        bool busy = false;
        std::string trace_json;
        size_t layer_bytes() const { return size_t(rows) * 256 * sizeof(uint16_t); }
    };
    std::unique_ptr<TreeBuffers> tree;

    // In-flight hooks may run arbitrary CPU code. While a Tree-enabled
    // model lends its scratch to any route, reject reentry before changing
    // cache state, replacing buffers or exposing pending readbacks.
    void require_tree_idle() const {
        if (tree && tree->busy)
            throw std::logic_error("inconsistent Tree DF2 round state (reentrant model access)");
    }
    struct TreeScratchScope {
        TreeBuffers* owner;
        explicit TreeScratchScope(Impl& p) : owner(p.tree.get()) {
            p.require_tree_idle();
            if (owner) owner->busy = true;
        }
        TreeScratchScope(const TreeScratchScope&) = delete;
        TreeScratchScope& operator=(const TreeScratchScope&) = delete;
        ~TreeScratchScope() { if (owner) owner->busy = false; }
    };

    struct ShortTile {
        int pos = 0, rows = 0;
        uint32_t cold_rows = 0;
        bool forwarded = false, committed = false;
        int direct_panel = 0;
        bool first_append = false;
        bool fine_edit = false;
        void validate(int start, int count, int slot, bool kv_only = false) const {
            if (rows && (slot || pos != start || count != rows || forwarded ||
                         (kv_only && (fine_edit || cold_rows != kMgReuseChunk))))
                throw std::logic_error("mismatched MuseGlimmer short tile");
        }
    } short_tile;
    struct PendingDf2Commit {
        bool valid = false;
        int count = 0;
        int start_pos = 0;
        int slot_id = 0;
        int aux_tok_offset = 0;
        uint32_t cold_rows = 0;  // Descriptor can outlive the public RAII scope.
        bool from_tree = false;
    } pending_df2_commit;
    MgOptProfile opt_profile_req = MgOptProfile::Auto;
    MgOptProfile opt_profile_effective = MgOptProfile::Legacy;
    bool prefers_fixed_spec_k = false;
    MgGpuDf2VerifyMode gpu_df2_verify_mode = MgGpuDf2VerifyMode::Auto;
    bool trace_dispatch = false;
    bool trace_printed = false;
    std::vector<int> full_layer_ids;
    std::vector<int> swa_layer_ids;
    std::vector<id<MTLBuffer>> kv_pool_k;
    std::vector<id<MTLBuffer>> kv_pool_v;
    struct BoundarySnapshot {
        int pos = 0;
        bool valid = false;
        bool df2_valid = false;
        std::vector<id<MTLBuffer>> swa_k;
        std::vector<id<MTLBuffer>> swa_v;
        std::vector<id<MTLBuffer>> df2_k;
        std::vector<id<MTLBuffer>> df2_v;
    };
    std::vector<BoundarySnapshot> snapshots;

    void blit_snapshot_pair(id<MTLBlitCommandEncoder> blit, const MgSnapshotRing& ring,
                            size_t row_bytes, int slot, int pos, bool save,
                            id<MTLBuffer> live_k, id<MTLBuffer> live_v,
                            id<MTLBuffer> saved_k, id<MTLBuffer> saved_v) {
        for (const auto& span : ring.spans((uint32_t)pos)) {
            if (span.count == 0) continue;
            const size_t live = ((size_t)slot * ring.capacity + span.live_row) * row_bytes;
            const size_t saved = (size_t)span.saved_row * row_bytes;
            const size_t bytes = (size_t)span.count * row_bytes;
            const size_t src = save ? live : saved;
            const size_t dst = save ? saved : live;
            [blit copyFromBuffer:(save ? live_k : saved_k) sourceOffset:src
                        toBuffer:(save ? saved_k : live_k) destinationOffset:dst size:bytes];
            [blit copyFromBuffer:(save ? live_v : saved_v) sourceOffset:src
                        toBuffer:(save ? saved_v : live_v) destinationOffset:dst size:bytes];
            blit_calls += 2u;
            blit_bytes += 2u * bytes;
        }
    }

    std::vector<std::vector<int32_t>> slot_block_table;
    std::vector<int> slot_prefilled_pos;
    std::vector<int> slot_saved_blocks;
    uint64_t snapshot_save_calls = 0;
    uint64_t snapshot_restore_calls = 0;
    double snapshot_save_ms = 0.0;
    double snapshot_restore_ms = 0.0;
    uint64_t linear_path_m[(size_t)LinearPath::Count][kMBucketCount] = {};
    uint64_t linear_caller_path[(size_t)LinearCaller::Count][(size_t)LinearPath::Count] = {};
    uint64_t linear_caller_m8[(size_t)LinearCaller::Count][(size_t)LinearPath::Count] = {};
    uint64_t qkvg_sg8_calls = 0;
    uint64_t gate_up_sg8_calls = 0;
    uint64_t gate_up_sg8_variant_calls[7] = {};
    uint64_t lm_head_sg8_calls = 0;
    uint64_t lm_head_bn64_sg8_calls = 0;
    uint64_t qkvg_v2_sg8_calls = 0;
    uint64_t qkvg_v2_sg16_calls = 0;
    uint64_t gate_up_v2_sg8_calls = 0;
    uint64_t gate_up_v2_sg16_calls = 0;
    uint64_t lm_head_v2_sg8_calls = 0;
    uint64_t lm_head_v2_sg16_calls = 0;
    uint64_t df2_qkv_v2_calls = 0;
    uint64_t df2_gate_up_v2_calls = 0;
    uint64_t df2_qk_rope_fused_calls = 0;
    uint64_t df2_pipelined_commits_calls = 0;
    uint64_t df2_bf16_v2_calls = 0;
    uint64_t df2_fused_conv_calls = 0;
    uint64_t df2_fused_k_ring_calls = 0;
    uint64_t qkvg_mpp32_calls = 0;
    uint64_t qkvg_mpp64_calls = 0;
    uint64_t qkvg_deq_sg8_calls = 0;
    uint64_t gate_up_mpp32_calls = 0;
    uint64_t gate_up_mpp64_calls = 0;
    uint64_t gate_up_deq_sg8_calls = 0;
    uint64_t attn_decode_legacy_calls = 0;
    uint64_t attn_decode_splitkv_calls = 0;
    uint64_t attn_t1_gqa_calls = 0;
    uint32_t attn_decode_splits_min = 0;
    uint32_t attn_decode_splits_max = 0;
    uint64_t attn_gqa_sram32_calls = 0;
    uint64_t attn_gqa_devq64_calls = 0;
    uint64_t attn_gqa_splitkv_calls = 0;
    uint64_t gqa_balanced_split_calls = 0;
    uint32_t attn_gqa_splits_min = 0;
    uint32_t attn_gqa_splits_max = 0;
    uint64_t attn_prefill_legacy_calls = 0;
    uint32_t attn_splits_req_min = 0;
    uint32_t attn_splits_req_max = 0;
    uint32_t attn_splits_act_min = 0;
    uint32_t attn_splits_act_max = 0;
    uint64_t attn_fallback_counts[(size_t)MgAttnFallback::Count] = {};
    uint64_t dequant_calls = 0;
    uint64_t dequant_ffn_calls = 0;
    uint64_t dequant_qkvg_calls = 0;
    uint64_t dequant_other_calls = 0;
    uint64_t target_lm_head_calls = 0;
    uint64_t kv_only_chunks = 0;
    uint64_t last_layer_kv_stop_chunks = 0;
    uint64_t last_layer_kv_proj_chunks = 0;
    uint64_t blit_calls = 0;
    uint64_t blit_bytes = 0;
    uint64_t wait_count = 0;
    uint64_t df2_gpu_selector_calls = 0;
    uint64_t df2_chained_round_calls = 0;
    uint64_t df2_attn_gqa_calls = 0;
    uint64_t df2_attn_legacy_calls = 0;
    uint64_t light_gate_up_sg8_calls = 0;
    uint64_t light_gate_up_v2_calls = 0;
    uint64_t light_linear_sg8_calls = 0;
    uint64_t light_int4_three_row_o_calls = 0;
    uint64_t light_int4_three_row_down_calls = 0;
    uint64_t light_int4_three_row_1sg_o_calls = 0;
    uint64_t light_int4_three_row_1sg_down_calls = 0;
    uint64_t light_int4_three_row_qkvg_calls = 0;
    uint64_t light_int4_three_row_lm_calls = 0;
    uint64_t light_linear_v2_calls = 0;
    uint64_t light_qkvg_sg8_calls = 0;
    uint64_t light_qkvg_v2_calls = 0;
    uint64_t light_prepack_gate_up_calls = 0;
    uint64_t light_prepack_linear_calls = 0;
    uint64_t light_prepack_qkvg_calls = 0;
    uint64_t light_prepack_weight_bytes = 0;
    uint64_t light_df2_chained_calls = 0;
    uint64_t tree_split_calls = 0, tree_cpu_calls = 0, tree_gpu_calls = 0;
    uint64_t tree_device_walks = 0, tree_deferred_commits = 0, tree_scalar_merges = 0;
    uint64_t light_target_verify_calls = 0;
    uint64_t light_qkvg_fused_reduce_calls = 0;
    uint64_t light_qkvg_fused_reduce_decode_calls = 0;
    uint64_t light_splitk_norm_fused_calls = 0;
    uint64_t light_splitk_norm_fused_decode_calls = 0;
    uint64_t light_post_norm_tap_fused_calls = 0;
    uint64_t light_post_norm_tap_fused_decode_calls = 0;
    uint64_t light_tap_copy_calls = 0;
    uint64_t light_nvfp4_fast_alu_calls = 0;
    uint64_t light_nvfp4_fast_alu_prefill_calls = 0;
    uint64_t light_nvfp4_fast_alu_decode_calls = 0;
    uint64_t light_nvfp4_fast_alu_df2_calls = 0;
    uint64_t light_nvfp4_fast_alu_target_decode_calls = 0;
    uint64_t light_nvfp4_alu_v2_calls = 0;
    uint64_t light_nvfp4_alu_v2_decode_calls = 0;
    uint64_t light_nvfp4_alu_v3_calls = 0;
    uint64_t light_nvfp4_alu_v3_decode_calls = 0;
    uint64_t light_int4_subnorm_alu_calls = 0;
    uint64_t light_int4_subnorm_alu_decode_calls = 0;
    uint64_t light_norm_2bar_calls = 0;
    uint64_t light_norm_2bar_decode_calls = 0;
    uint64_t light_fast_argmax_calls = 0;
    uint64_t light_fast_argmax_decode_calls = 0;
    double gpu_cb_ms = 0.0;
    bool saved_trace_dispatch = false;
    bool bench_trial_active = false;
    std::string pso_summary_str;
    std::string last_fallback_reason = "none";
    size_t d_attn_part_ml_bytes = 0;
    size_t d_attn_part_o_bytes = 0;
    size_t d_q_gqa_bytes = 0;
    uint64_t verify_calls = 0;
    uint64_t verify_L_hist[kMgW8MaxVerifyWidth + 1] = {};
    double verify_wall_ms = 0.0;

    static size_t m_bucket(uint32_t M) {
        if (M >= 1u && M <= 9u) return (size_t)(M - 1u);
        if (M <= 16u) return 9u;
        if (M <= 32u) return 10u;
        if (M <= 64u) return 11u;
        if (M <= 95u) return 12u;
        if (M <= 255u) return 13u;
        if (M == 256u) return 14u;
        if (M <= 384u) return 15u;
        return 16u;
    }

    void reset_trace() {
        trace_printed = false;
        std::memset(linear_path_m, 0, sizeof(linear_path_m));
        std::memset(linear_caller_path, 0, sizeof(linear_caller_path));
        std::memset(linear_caller_m8, 0, sizeof(linear_caller_m8));
        qkvg_sg8_calls = 0;
        gate_up_sg8_calls = 0;
        std::memset(gate_up_sg8_variant_calls, 0, sizeof(gate_up_sg8_variant_calls));
        lm_head_sg8_calls = 0;
        lm_head_bn64_sg8_calls = 0;
        qkvg_v2_sg8_calls = 0;
        qkvg_v2_sg16_calls = 0;
        gate_up_v2_sg8_calls = 0;
        gate_up_v2_sg16_calls = 0;
        lm_head_v2_sg8_calls = 0;
        lm_head_v2_sg16_calls = 0;
        df2_qkv_v2_calls = 0;
        df2_gate_up_v2_calls = 0;
        df2_qk_rope_fused_calls = 0;
        df2_pipelined_commits_calls = 0;
        df2_bf16_v2_calls = 0;
        df2_fused_conv_calls = 0;
        df2_fused_k_ring_calls = 0;
        qkvg_mpp32_calls = 0;
        qkvg_mpp64_calls = 0;
        qkvg_deq_sg8_calls = 0;
        gate_up_mpp32_calls = 0;
        gate_up_mpp64_calls = 0;
        gate_up_deq_sg8_calls = 0;
        attn_decode_legacy_calls = 0;
        attn_decode_splitkv_calls = 0;
        attn_t1_gqa_calls = 0;
        attn_decode_splits_min = 0;
        attn_decode_splits_max = 0;
        attn_gqa_sram32_calls = 0;
        attn_gqa_devq64_calls = 0;
        attn_gqa_splitkv_calls = 0;
        gqa_balanced_split_calls = 0;
        attn_gqa_splits_min = 0;
        attn_gqa_splits_max = 0;
        attn_prefill_legacy_calls = 0;
        attn_splits_req_min = 0;
        attn_splits_req_max = 0;
        attn_splits_act_min = 0;
        attn_splits_act_max = 0;
        std::memset(attn_fallback_counts, 0, sizeof(attn_fallback_counts));
        dequant_calls = 0;
        dequant_ffn_calls = 0;
        dequant_qkvg_calls = 0;
        dequant_other_calls = 0;
        target_lm_head_calls = 0;
        kv_only_chunks = 0;
        last_layer_kv_stop_chunks = 0;
        last_layer_kv_proj_chunks = 0;
        blit_calls = 0;
        blit_bytes = 0;
        wait_count = 0;
        df2_gpu_selector_calls = 0;
        df2_chained_round_calls = 0;
        df2_attn_gqa_calls = 0;
        df2_attn_legacy_calls = 0;
        light_gate_up_sg8_calls = 0;
        light_gate_up_v2_calls = 0;
        light_linear_sg8_calls = 0;
        light_int4_three_row_o_calls = 0;
        light_int4_three_row_down_calls = 0;
        light_int4_three_row_1sg_o_calls = 0;
        light_int4_three_row_1sg_down_calls = 0;
        light_int4_three_row_qkvg_calls = 0;
        light_int4_three_row_lm_calls = 0;
        light_linear_v2_calls = 0;
        light_qkvg_sg8_calls = 0;
        light_qkvg_v2_calls = 0;
        light_prepack_gate_up_calls = 0;
        light_prepack_linear_calls = 0;
        light_prepack_qkvg_calls = 0;
        light_prepack_weight_bytes = 0;
        light_df2_chained_calls = 0;
        tree_split_calls = tree_cpu_calls = tree_gpu_calls = 0;
        tree_device_walks = tree_deferred_commits = tree_scalar_merges = 0;
        light_target_verify_calls = 0;
        w9_direct_calls = 0;
        w10_calls = 0;
        mlp_panel_gate_calls = mlp_panel_up_calls = 0;
        mlp_panel_down_calls = mlp_panel_joined_calls = mlp_panel_tail_calls = 0;
        w9_sg4_calls = 0;
        w9_flat_calls = 0;
        light_qkvg_fused_reduce_calls = 0;
        light_qkvg_fused_reduce_decode_calls = 0;
        light_splitk_norm_fused_calls = 0;
        light_splitk_norm_fused_decode_calls = 0;
        light_post_norm_tap_fused_calls = 0;
        light_post_norm_tap_fused_decode_calls = 0;
        light_tap_copy_calls = 0;
        light_nvfp4_fast_alu_calls = 0;
        light_nvfp4_fast_alu_prefill_calls = 0;
        light_nvfp4_fast_alu_decode_calls = 0;
        light_nvfp4_fast_alu_df2_calls = 0;
        light_nvfp4_fast_alu_target_decode_calls = 0;
        light_nvfp4_alu_v2_calls = 0;
        light_nvfp4_alu_v2_decode_calls = 0;
        light_nvfp4_alu_v3_calls = 0;
        light_nvfp4_alu_v3_decode_calls = 0;
        light_int4_subnorm_alu_calls = 0;
        light_int4_subnorm_alu_decode_calls = 0;
        light_norm_2bar_calls = 0;
        light_norm_2bar_decode_calls = 0;
        light_fast_argmax_calls = 0;
        light_fast_argmax_decode_calls = 0;
        in_decode_phase = false;
        gpu_cb_ms = 0.0;
        verify_calls = 0;
        std::memset(verify_L_hist, 0, sizeof(verify_L_hist));
        verify_wall_ms = 0.0;
        snapshot_save_calls = 0;
        snapshot_restore_calls = 0;
        snapshot_save_ms = 0.0;
        snapshot_restore_ms = 0.0;
    }

    int nvfp4_fast_alu_eff_mode() const {
        if (!nvfp4_fast_alu_enabled) return 0;
        if (nvfp4_alu_v2_enabled) return 2;
        if (nvfp4_alu_v3_enabled) return 3;
        return 1;
    }

    MgFcSpec current_fc_spec(bool is_int4, uint32_t weight_layout = 0u,
                             bool has_fc0 = false, uint32_t fc0_m = 0u,
                             bool lm_head_argmax_only = false) const {
        MgExecProfilePlan live = prof_plan;
        live.int4_fast_enabled = int4_fast_enabled;
        live.packed_unpack_enabled = packed_unpack_enabled;
        live.nvfp4_fast_alu_enabled = nvfp4_fast_alu_enabled;
        live.nvfp4_alu_v2_enabled = nvfp4_alu_v2_enabled;
        live.nvfp4_alu_v3_enabled = nvfp4_alu_v3_enabled;
        live.int4_subnorm_alu_enabled = int4_subnorm_alu_enabled;
        live.norm_2bar_enabled = norm_2bar_enabled;
        live.fast_argmax_enabled = fast_argmax_enabled;
        return mg_resolve_fc_spec(live, is_int4, weight_layout, has_fc0, fc0_m, lm_head_argmax_only);
    }

    void clear_pso_telemetry() {
        pso_tel_keys.fill(0u);
        pso_tel_bits.fill(0u);
    }

    void register_pso_telemetry(id<MTLComputePipelineState> pso, uint16_t bits) {
        if (pso == nil || bits == 0u) return;
        const uintptr_t k = reinterpret_cast<uintptr_t>((__bridge const void*)pso);
        const size_t idx = ((k >> 4u) ^ (k >> 13u)) & (kPsoTelSlots - 1u);
        for (size_t probe = 0; probe < kPsoTelSlots; ++probe) {
            const size_t slot = (idx + probe) & (kPsoTelSlots - 1u);
            if (pso_tel_keys[slot] == 0u || pso_tel_keys[slot] == k) {
                pso_tel_keys[slot] = k;
                pso_tel_bits[slot] = bits;
                return;
            }
        }
        throw std::runtime_error("PSO telemetry table full (>512 specialized PSOs)");
    }

    uint16_t lookup_pso_telemetry(id<MTLComputePipelineState> pso) const {
        if (pso == nil) return 0u;
        const uintptr_t k = reinterpret_cast<uintptr_t>((__bridge const void*)pso);
        const size_t idx = ((k >> 4u) ^ (k >> 13u)) & (kPsoTelSlots - 1u);
        for (size_t probe = 0; probe < kPsoTelSlots; ++probe) {
            const size_t slot = (idx + probe) & (kPsoTelSlots - 1u);
            if (pso_tel_keys[slot] == 0u) return 0u;
            if (pso_tel_keys[slot] == k) return pso_tel_bits[slot];
        }
        return 0u;
    }

    void record_pso_dispatch(id<MTLComputePipelineState> pso, LinearCaller caller = LinearCaller::Other) {
        const uint16_t bits = lookup_pso_telemetry(pso);
        if (bits == 0u) return;
        if (bits & kMgTelNvfp4FastAlu) {
            light_nvfp4_fast_alu_calls++;
            if (bits & kMgTelNvfp4AluV2) light_nvfp4_alu_v2_calls++;
            if (bits & kMgTelNvfp4AluV3) light_nvfp4_alu_v3_calls++;
            if (!in_decode_phase) {
                light_nvfp4_fast_alu_prefill_calls++;
            } else {
                light_nvfp4_fast_alu_decode_calls++;
                if (bits & kMgTelNvfp4AluV2) light_nvfp4_alu_v2_decode_calls++;
                if (bits & kMgTelNvfp4AluV3) light_nvfp4_alu_v3_decode_calls++;
                if (caller == LinearCaller::Df2Draft || caller == LinearCaller::Df2Ctx) {
                    light_nvfp4_fast_alu_df2_calls++;
                } else {
                    light_nvfp4_fast_alu_target_decode_calls++;
                }
            }
        }
        if (bits & kMgTelInt4SubnormAlu) {
            light_int4_subnorm_alu_calls++;
            if (in_decode_phase) light_int4_subnorm_alu_decode_calls++;
        }
        if (bits & kMgTelNorm2Bar) {
            light_norm_2bar_calls++;
            if (in_decode_phase) light_norm_2bar_decode_calls++;
        }
        if (bits & kMgTelFastArgmax) {
            light_fast_argmax_calls++;
            if (in_decode_phase) light_fast_argmax_decode_calls++;
        }
    }

    void record_linear_trace(LinearCaller caller, LinearPath path, uint32_t M) {
        const size_t ci = (size_t)caller;
        const size_t pi = (size_t)path;
        linear_path_m[pi][m_bucket(M)]++;
        linear_caller_path[ci][pi]++;
        if (M == 8u) linear_caller_m8[ci][pi]++;
    }

    void print_dispatch_trace() {
        if (!trace_dispatch || trace_printed) return;
        uint64_t total_linear = 0;
        for (size_t p = 0; p < (size_t)LinearPath::Count; ++p) {
            for (size_t b = 0; b < kMBucketCount; ++b) total_linear += linear_path_m[p][b];
        }
        if (total_linear == 0 && verify_calls == 0 && (snapshot_save_calls + snapshot_restore_calls) == 0) return;
        trace_printed = true;
        static const char* kPathNames[(size_t)LinearPath::Count] = {
            "Gemv1", "MultiM", "Mpp16", "Mpp16SplitK", "Mpp32", "DeqBf16Mpp128", "Mpp128",
            "Sg8", "Sg8SplitK", "Mpp32SplitK", "Mpp64", "DeqBf16Sg8Adapt",
            "V2Sg8", "V2Sg8SplitK", "V2Sg16", "V2Sg16SplitK"
        };
        static const char* kCallerNames[(size_t)LinearCaller::Count] = {
            "target_oproj", "target_mlp_dn", "df2_draft", "df2_ctx", "batch_decode", "other"
        };
        const bool e5_buckets = (prefill_gemm_mode != 0 && metal4_lib);
        static const char* kE5BucketNames[15] = {
            "M=1", "M=2", "M=3", "M=4", "M=5", "M=6", "M=7", "M=8", "M=9",
            "M=10-16", "M=17-32", "M=33-64", "M=65-256", "M=257-384", "M>=385"
        };
        static const char* kLegacyBucketNames[14] = {
            "M=1", "M=2", "M=3", "M=4", "M=5", "M=6", "M=7", "M=8", "M=9",
            "M=10-16", "M=17-32", "M=33-95", "M=96-255", "M>=256"
        };
        fprintf(stderr, "[mg-trace] linear_multi_m_max=%u verify_calls=%llu verify_avg_ms=%.3f",
                linear_multi_m_max, (unsigned long long)verify_calls,
                verify_calls > 0 ? verify_wall_ms / (double)verify_calls : 0.0);
        for (size_t l = 0; l < std::size(verify_L_hist); ++l) {
            if (verify_L_hist[l] > 0) {
                fprintf(stderr, " L=%zu:%llu", l, (unsigned long long)verify_L_hist[l]);
            }
        }
        fprintf(stderr, "\n");
        for (size_t p = 0; p < (size_t)LinearPath::Count; ++p) {
            uint64_t display_counts[15] = {};
            const size_t n_disp = e5_buckets ? 15u : 14u;
            for (size_t b = 0; b <= 10u; ++b) display_counts[b] = linear_path_m[p][b];
            if (e5_buckets) {
                display_counts[11] = linear_path_m[p][11];
                display_counts[12] = linear_path_m[p][12] + linear_path_m[p][13] + linear_path_m[p][14];
                display_counts[13] = linear_path_m[p][15];
                display_counts[14] = linear_path_m[p][16];
            } else {
                display_counts[11] = linear_path_m[p][11] + linear_path_m[p][12];
                display_counts[12] = linear_path_m[p][13];
                display_counts[13] = linear_path_m[p][14] + linear_path_m[p][15] + linear_path_m[p][16];
            }
            bool any = false;
            for (size_t b = 0; b < n_disp; ++b) {
                if (display_counts[b] > 0) { any = true; break; }
            }
            if (!any) continue;
            fprintf(stderr, "[mg-trace] path=%s", kPathNames[p]);
            const char* const* names = e5_buckets ? kE5BucketNames : kLegacyBucketNames;
            for (size_t b = 0; b < n_disp; ++b) {
                if (display_counts[b] > 0) {
                    fprintf(stderr, " %s:%llu", names[b], (unsigned long long)display_counts[b]);
                }
            }
            fprintf(stderr, "\n");
        }
        for (size_t c = 0; c < (size_t)LinearCaller::Count; ++c) {
            bool any = false;
            for (size_t p = 0; p < (size_t)LinearPath::Count; ++p) {
                if (linear_caller_path[c][p] > 0) { any = true; break; }
            }
            if (!any) continue;
            fprintf(stderr, "[mg-trace] caller=%s", kCallerNames[c]);
            for (size_t p = 0; p < (size_t)LinearPath::Count; ++p) {
                if (linear_caller_path[c][p] > 0) {
                    fprintf(stderr, " %s:%llu", kPathNames[p], (unsigned long long)linear_caller_path[c][p]);
                    if (linear_caller_m8[c][p] > 0) {
                        fprintf(stderr, "(M8:%llu)", (unsigned long long)linear_caller_m8[c][p]);
                    }
                }
            }
            fprintf(stderr, "\n");
        }
        if (attn_decode_legacy_calls > 0 || attn_decode_splitkv_calls > 0 || attn_t1_gqa_calls > 0) {
            fprintf(stderr, "[mg-trace] attn_decode: legacy=%llu splitkv=%llu t1_gqa16=%llu splits_range=[%u..%u]\n",
                    (unsigned long long)attn_decode_legacy_calls,
                    (unsigned long long)attn_decode_splitkv_calls,
                    (unsigned long long)attn_t1_gqa_calls,
                    attn_decode_splits_min, attn_decode_splits_max);
        }
        if (attn_gqa_sram32_calls > 0 || attn_gqa_devq64_calls > 0) {
            fprintf(stderr, "[mg-trace] attn_gqa: sram32=%llu devq64=%llu splitkv=%llu balanced=%llu splits_range=[%u..%u]\n",
                    (unsigned long long)attn_gqa_sram32_calls,
                    (unsigned long long)attn_gqa_devq64_calls,
                    (unsigned long long)attn_gqa_splitkv_calls,
                    (unsigned long long)gqa_balanced_split_calls,
                    attn_gqa_splits_min, attn_gqa_splits_max);
        }
        if (df2_attn_gqa_calls > 0 || df2_attn_legacy_calls > 0) {
            fprintf(stderr, "[mg-trace] df2_attn: gqa=%llu legacy=%llu\n",
                    (unsigned long long)df2_attn_gqa_calls,
                    (unsigned long long)df2_attn_legacy_calls);
        }
        if (df2_pipelined_commits_calls > 0 || df2_bf16_v2_calls > 0 ||
            df2_fused_conv_calls > 0 || df2_fused_k_ring_calls > 0) {
            fprintf(stderr,
                    "[mg-trace] df2_fusion: pipelined_commits=%llu bf16_v2=%llu fused_conv=%llu fused_k_ring=%llu\n",
                    (unsigned long long)df2_pipelined_commits_calls,
                    (unsigned long long)df2_bf16_v2_calls,
                    (unsigned long long)df2_fused_conv_calls,
                    (unsigned long long)df2_fused_k_ring_calls);
        }
        if (attn_prefill_legacy_calls > 0 || dequant_calls > 0 || blit_calls > 0 ||
            target_lm_head_calls > 0 || kv_only_chunks > 0 ||
            last_layer_kv_stop_chunks > 0 || last_layer_kv_proj_chunks > 0) {
            fprintf(stderr,
                    "[mg-trace] e7_diag: attn_prefill_legacy=%llu splits_req=[%u..%u] splits_act=[%u..%u] "
                    "dequant=%llu(ffn=%llu,qkvg=%llu,other=%llu) lm_head=%llu kv_only_chunks=%llu "
                    "last_kv_stop=%llu last_kv_proj=%llu blit_calls=%llu blit_bytes=%llu\n",
                    (unsigned long long)attn_prefill_legacy_calls,
                    attn_splits_req_min, attn_splits_req_max,
                    attn_splits_act_min, attn_splits_act_max,
                    (unsigned long long)dequant_calls,
                    (unsigned long long)dequant_ffn_calls,
                    (unsigned long long)dequant_qkvg_calls,
                    (unsigned long long)dequant_other_calls,
                    (unsigned long long)target_lm_head_calls,
                    (unsigned long long)kv_only_chunks,
                    (unsigned long long)last_layer_kv_stop_chunks,
                    (unsigned long long)last_layer_kv_proj_chunks,
                    (unsigned long long)blit_calls,
                    (unsigned long long)blit_bytes);
        }
        if (qkvg_sg8_calls > 0 || gate_up_sg8_calls > 0 || lm_head_sg8_calls > 0 || lm_head_bn64_sg8_calls > 0) {
            fprintf(stderr,
                    "[mg-trace] sg8_fused: qkvg=%llu gate_up=%llu(1p=%llu,2p=%llu,k128=%llu,dbuf=%llu,sglocal=%llu,8sg=%llu) lm_head=%llu bn64=%llu\n",
                    (unsigned long long)qkvg_sg8_calls,
                    (unsigned long long)gate_up_sg8_calls,
                    (unsigned long long)gate_up_sg8_variant_calls[1],
                    (unsigned long long)gate_up_sg8_variant_calls[2],
                    (unsigned long long)gate_up_sg8_variant_calls[3],
                    (unsigned long long)gate_up_sg8_variant_calls[4],
                    (unsigned long long)gate_up_sg8_variant_calls[5],
                    (unsigned long long)gate_up_sg8_variant_calls[6],
                    (unsigned long long)lm_head_sg8_calls,
                    (unsigned long long)lm_head_bn64_sg8_calls);
        }
        if (qkvg_mpp32_calls > 0 || qkvg_mpp64_calls > 0 || qkvg_deq_sg8_calls > 0 ||
            gate_up_mpp32_calls > 0 || gate_up_mpp64_calls > 0 || gate_up_deq_sg8_calls > 0) {
            fprintf(stderr,
                    "[mg-trace] prefill_fused: qkvg_mpp32=%llu qkvg_mpp64=%llu qkvg_deq_sg8=%llu "
                    "gate_up_mpp32=%llu gate_up_mpp64=%llu gate_up_deq_sg8=%llu\n",
                    (unsigned long long)qkvg_mpp32_calls,
                    (unsigned long long)qkvg_mpp64_calls,
                    (unsigned long long)qkvg_deq_sg8_calls,
                    (unsigned long long)gate_up_mpp32_calls,
                    (unsigned long long)gate_up_mpp64_calls,
                    (unsigned long long)gate_up_deq_sg8_calls);
        }
        if (snapshot_save_calls > 0 || snapshot_restore_calls > 0) {
            fprintf(stderr,
                    "[mg-trace] prefix_snapshots saves=%llu restores=%llu save_ms=%.3f restore_ms=%.3f "
                    "blit_coalesce=%s blit_calls=%llu blit_bytes=%llu\n",
                    (unsigned long long)snapshot_save_calls,
                    (unsigned long long)snapshot_restore_calls,
                    snapshot_save_ms,
                    snapshot_restore_ms,
                    prefix_blit_coalesce_enabled ? "on" : "off",
                    (unsigned long long)blit_calls,
                    (unsigned long long)blit_bytes);
        }
    }

    id<MTLComputePipelineState> compile_specialized_pso(const char* name, const MgFcSpec& spec,
                                                        bool optional_ok, bool record_opt_status) {
        if (!lib) {
            if (record_opt_status) optional_pso_status.push_back({name, false, "no_library"});
            if (optional_ok) return nil;
            throw std::runtime_error(std::string("No Metal library for kernel: ") + name);
        }
        NSString* ns = [NSString stringWithUTF8String:name];
        id<MTLFunction> fn = [lib newFunctionWithName:ns];
        if (!fn) {
            if (record_opt_status) optional_pso_status.push_back({name, false, "missing_function"});
            if (optional_ok) return nil;
            throw std::runtime_error(std::string("Missing Metal kernel: ") + name);
        }
        NSError* err = nil;
        uint16_t tel_bits = 0u;
        if (fn.functionConstantsDictionary != nil && fn.functionConstantsDictionary.count > 0) {
            MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
            bool need_spec = false;
            for (MTLFunctionConstant* c in fn.functionConstantsDictionary.allValues) {
                switch (c.index) {
                    case 0:
                        if (spec.has_fc0) {
                            uint32_t v = spec.fc0_m;
                            [cv setConstantValue:&v type:MTLDataTypeUInt atIndex:0];
                            need_spec = true;
                        }
                        break;
                    case 1: {
                        bool v = spec.fc1_is_int4;
                        [cv setConstantValue:&v type:MTLDataTypeBool atIndex:1];
                        need_spec = true;
                        break;
                    }
                    case 2: {
                        bool v = spec.fc2_int4_fast;
                        [cv setConstantValue:&v type:MTLDataTypeBool atIndex:2];
                        need_spec = true;
                        break;
                    }
                    case 3: {
                        bool v = spec.fc3_int4_magic;
                        [cv setConstantValue:&v type:MTLDataTypeBool atIndex:3];
                        need_spec = true;
                        break;
                    }
                    case 4: {
                        uint32_t v = spec.fc4_weight_layout;
                        [cv setConstantValue:&v type:MTLDataTypeUInt atIndex:4];
                        need_spec = true;
                        break;
                    }
                    case 5: {
                        bool v = spec.fc5_nvfp4_fast_alu;
                        [cv setConstantValue:&v type:MTLDataTypeBool atIndex:5];
                        need_spec = true;
                        if (v) tel_bits |= kMgTelNvfp4FastAlu;
                        break;
                    }
                    case 6: {
                        bool v = spec.fc6_int4_subnorm_alu;
                        [cv setConstantValue:&v type:MTLDataTypeBool atIndex:6];
                        need_spec = true;
                        if (v) tel_bits |= kMgTelInt4SubnormAlu;
                        break;
                    }
                    case 7: {
                        bool v = spec.fc7_nvfp4_alu_v2;
                        [cv setConstantValue:&v type:MTLDataTypeBool atIndex:7];
                        need_spec = true;
                        if (v) tel_bits |= kMgTelNvfp4AluV2;
                        break;
                    }
                    case 8: {
                        bool v = spec.fc8_norm_2bar;
                        [cv setConstantValue:&v type:MTLDataTypeBool atIndex:8];
                        need_spec = true;
                        if (v) tel_bits |= kMgTelNorm2Bar;
                        break;
                    }
                    case 9: {
                        bool v = spec.fc9_nvfp4_alu_v3;
                        [cv setConstantValue:&v type:MTLDataTypeBool atIndex:9];
                        need_spec = true;
                        if (v) tel_bits |= kMgTelNvfp4AluV3;
                        break;
                    }
                    case 10: {
                        bool v = spec.fc10_lm_head_argmax_only;
                        [cv setConstantValue:&v type:MTLDataTypeBool atIndex:10];
                        need_spec = true;
                        if (v) tel_bits |= kMgTelFastArgmax;
                        break;
                    }
                    default:
                        break;
                }
            }
            if (need_spec) {
                fn = [lib newFunctionWithName:ns constantValues:cv error:&err];
                if (!fn) {
                    if (record_opt_status) {
                        optional_pso_status.push_back({name, false,
                                                       err ? err.localizedDescription.UTF8String : "specialize_error"});
                    }
                    if (optional_ok) return nil;
                    throw std::runtime_error(std::string("Metal specialized function failed for ") + name + ": " +
                                             (err ? err.localizedDescription.UTF8String : "unknown"));
                }
            }
        }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            if (record_opt_status) {
                optional_pso_status.push_back({name, false,
                                               err ? err.localizedDescription.UTF8String : "pso_error"});
            }
            if (optional_ok) return nil;
            throw std::runtime_error(std::string("Metal PSO failed for ") + name + ": " +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }
        if (record_opt_status) optional_pso_status.push_back({name, true, "ok"});
        register_pso_telemetry(pso, tel_bits);
        return pso;
    }

    id<MTLComputePipelineState> make_pso(const char* name) {
        return compile_specialized_pso(name, current_fc_spec(false), false, false);
    }

    id<MTLComputePipelineState> make_pso_optional(const char* name, bool lm_head_argmax_only = false) {
        return compile_specialized_pso(name, current_fc_spec(false, 0u, false, 0u, lm_head_argmax_only), true, true);
    }

    id<MTLComputePipelineState> make_pso_u32(const char* name, uint32_t c0) {
        return compile_specialized_pso(name, current_fc_spec(false, 0u, true, c0), false, false);
    }

    id<MTLComputePipelineState> make_pso_fc1(const char* name, bool is_int4, bool optional_ok = false,
                                             bool lm_head_argmax_only = false) {
        if (!is_int4) return optional_ok ? make_pso_optional(name, lm_head_argmax_only)
                                         : compile_specialized_pso(name, current_fc_spec(false, 0u, false, 0u, lm_head_argmax_only), false, false);
        return compile_specialized_pso(name, current_fc_spec(true, 0u, false, 0u, lm_head_argmax_only), optional_ok, false);
    }

    id<MTLComputePipelineState> make_pso_prepack(const char* name, bool is_int4, uint32_t layout_u32,
                                                 bool optional_ok = true) {
        return compile_specialized_pso(name, current_fc_spec(is_int4, layout_u32), optional_ok, false);
    }

    PrepackPsoBank build_prepack_pso_bank(bool is_int4, MgPrepackMode mode) {
        PrepackPsoBank b;
        const uint32_t lu = (uint32_t)mode;
        if (lu == 0u || lu > 3u) return b;
        b.p_gate_up_sg8_2p = make_pso_prepack("mg_nvfp4_gate_up_swiglu_sg8_2p", is_int4, lu, true);
        b.p_gate_up_v2_sg8 = make_pso_prepack("mg_nvfp4_gate_up_v2_sg8", is_int4, lu, true);
        if (mode != MgPrepackMode::GateUpPair) {
            b.p_linear_sg8 = make_pso_prepack("mg_nvfp4_linear_sg8", is_int4, lu, true);
            b.p_linear_v2_sg8 = make_pso_prepack("mg_nvfp4_linear_v2_sg8", is_int4, lu, true);
            b.p_qkvg_sg8 = make_pso_prepack("mg_nvfp4_qkvg_sg8", is_int4, lu, true);
            b.p_qkvg_v2_sg8 = make_pso_prepack("mg_nvfp4_qkvg_v2_sg8", is_int4, lu, true);
        }
        return b;
    }

    void clear_all_prepack_buffers() {
        auto clr_w = [](MetalNvfp4Weight& w) {
            w.fp4_packed = nil;
            w.prepack_layout = MgPrepackMode::Off;
        };
        for (auto& lw : layers) {
            clr_w(lw.q_proj); clr_w(lw.k_proj); clr_w(lw.v_proj); clr_w(lw.gate_proj); clr_w(lw.o_proj);
            clr_w(lw.mlp_gate_proj); clr_w(lw.mlp_up_proj); clr_w(lw.mlp_down_proj);
            lw.gate_up_pair_packed = nil;
            lw.gate_up_pair_layout = MgPrepackMode::Off;
        }
        for (auto& dlw : df2_layers) {
            clr_w(dlw.q_proj); clr_w(dlw.k_proj); clr_w(dlw.v_proj); clr_w(dlw.o_proj);
            clr_w(dlw.gate_proj); clr_w(dlw.up_proj); clr_w(dlw.down_proj);
            dlw.gate_up_pair_packed = nil;
            dlw.gate_up_pair_layout = MgPrepackMode::Off;
        }
        prepack_psos = {};
        int4_prepack_psos = {};
        prepack_bytes = 0u;
    }

    void resolve_gate_up_prepack_bind(const MetalNvfp4Weight& wg, const MetalNvfp4Weight& wu,
                                      id<MTLBuffer> pair_packed, MgPrepackMode pair_layout,
                                      bool use_v2,
                                      id<MTLComputePipelineState> __strong& out_pso,
                                      id<MTLBuffer> __strong& out_wg_fp4,
                                      id<MTLBuffer> __strong& out_wu_fp4,
                                      bool& out_is_packed,
                                      uint64_t& out_packed_bytes) const {
        out_is_packed = false;
        out_packed_bytes = 0u;
        out_wg_fp4 = wg.fp4;
        out_wu_fp4 = wu.fp4;
        if (prepack_eff == MgPrepackMode::Off || wg.is_int4 != wu.is_int4) return;
        const bool i4 = wg.is_int4;
        const PrepackPsoBank& bank = i4 ? int4_prepack_psos : prepack_psos;
        id<MTLComputePipelineState> pk_pso = use_v2 ? bank.p_gate_up_v2_sg8 : bank.p_gate_up_sg8_2p;
        if (pk_pso == nil) return;
        if (prepack_eff == MgPrepackMode::GateUpPair) {
            if (pair_layout == MgPrepackMode::GateUpPair && pair_packed != nil) {
                out_pso = pk_pso;
                out_wg_fp4 = pair_packed;
                out_wu_fp4 = pair_packed;
                out_is_packed = true;
                out_packed_bytes = (uint64_t)pair_packed.length;
            }
        } else if ((prepack_eff == MgPrepackMode::Sg8_32x64 || prepack_eff == MgPrepackMode::Sg8_32x64_Sc) &&
                   wg.prepack_layout == prepack_eff && wu.prepack_layout == prepack_eff &&
                   wg.fp4_packed != nil && wu.fp4_packed != nil) {
            out_pso = pk_pso;
            out_wg_fp4 = wg.fp4_packed;
            out_wu_fp4 = wu.fp4_packed;
            out_is_packed = true;
            out_packed_bytes = (uint64_t)wg.fp4_packed.length + (uint64_t)wu.fp4_packed.length;
        }
    }

    void apply_prepack_at_load() {
        prepack_eff = MgPrepackMode::Off;
        prepack_bytes = 0u;
        prepack_ms = 0.0;
        if (prepack_req == MgPrepackMode::Off) {
            prepack_fallback_reason = "disabled";
            return;
        }
        const MgPrepackMode want = resolve_mg_prepack_mode(prepack_req);
        if (want == MgPrepackMode::Off) {
            prepack_fallback_reason = "auto_off_unpromoted";
            return;
        }
        if (want == MgPrepackMode::Sg8_32x64_Sc && !has_int4_weights) {
            prepack_fallback_reason = "sc_coloc_int4_only";
            return;
        }

        struct PackJob {
            bool is_pair = false;
            MetalNvfp4Weight* w0 = nullptr;
            MetalNvfp4Weight* w1 = nullptr;
            id<MTLBuffer> __strong* pair_dst = nullptr;
            MgPrepackMode* pair_layout = nullptr;
            size_t need_bytes = 0u;
        };
        std::vector<PackJob> jobs;
        const bool all_sg8 = (prepack_scope == MgPrepackScope::AllSg8);
        const bool layer0_only = (prepack_scope == MgPrepackScope::Layer0GateUp);
        const bool is_pair = (want == MgPrepackMode::GateUpPair);

        auto add_single = [&](MetalNvfp4Weight& w) {
            if (is_pair || !w.fp4 || !w.sc) return;
            size_t nb = 0u;
            if (!mg_prepack_compute_bytes(want, w.N, w.K, w.is_int4, nb)) return;
            jobs.push_back(PackJob{false, &w, nullptr, nullptr, nullptr, nb});
        };
        auto add_pair = [&](MetalNvfp4Weight& wg, MetalNvfp4Weight& wu,
                            id<MTLBuffer> __strong& pbuf, MgPrepackMode& play) {
            if (!wg.fp4 || !wu.fp4 || !wg.sc || !wu.sc ||
                wg.N != wu.N || wg.K != wu.K || wg.is_int4 != wu.is_int4) return;
            if (is_pair) {
                size_t nb = 0u;
                if (!mg_prepack_compute_bytes(want, wg.N, wg.K, wg.is_int4, nb)) return;
                jobs.push_back(PackJob{true, &wg, &wu, &pbuf, &play, nb});
            } else {
                add_single(wg);
                add_single(wu);
            }
        };

        for (size_t li = 0; li < layers.size(); ++li) {
            if (layer0_only && li > 0) break;
            auto& lw = layers[li];
            add_pair(lw.mlp_gate_proj, lw.mlp_up_proj, lw.gate_up_pair_packed, lw.gate_up_pair_layout);
            if (all_sg8 && !is_pair) {
                add_single(lw.q_proj); add_single(lw.k_proj); add_single(lw.v_proj);
                add_single(lw.gate_proj); add_single(lw.o_proj); add_single(lw.mlp_down_proj);
            }
        }
        if (!layer0_only && df2_loaded) {
            for (auto& dlw : df2_layers) {
                add_pair(dlw.gate_proj, dlw.up_proj, dlw.gate_up_pair_packed, dlw.gate_up_pair_layout);
                if (all_sg8 && !is_pair) {
                    add_single(dlw.q_proj); add_single(dlw.k_proj); add_single(dlw.v_proj);
                    add_single(dlw.o_proj); add_single(dlw.down_proj);
                }
            }
        }

        if (jobs.empty()) {
            prepack_fallback_reason = "no_eligible_weights";
            return;
        }
        size_t total_need = 0u;
        for (const auto& j : jobs) {
            if (total_need > std::numeric_limits<size_t>::max() - j.need_bytes) {
                prepack_fallback_reason = "size_overflow";
                return;
            }
            total_need += j.need_bytes;
        }
        uint64_t override_budget = 0u;
        {
            std::lock_guard<std::mutex> lk(g_test_prepack_mu);
            override_budget = g_test_prepack_budget_bytes;
        }
        const uint64_t rec_ws = dev ? (uint64_t)[dev recommendedMaxWorkingSetSize] : 0u;
        const uint64_t cur_alloc = dev ? (uint64_t)[dev currentAllocatedSize] : 0u;
        const uint64_t reserve = 2ULL << 30;
        const uint64_t dev_budget = (rec_ws > cur_alloc + reserve) ? (rec_ws - cur_alloc - reserve) : 0u;
        const uint64_t cap_bytes = (override_budget > 0u)
            ? override_budget
            : std::min<uint64_t>((uint64_t)prepack_max_mib * 1024ULL * 1024ULL, dev_budget);
        if ((uint64_t)total_need > cap_bytes) {
            prepack_fallback_reason = "budget_exceeded";
            fprintf(stderr,
                    "[warpgrid] Warning: WARPGRID_MG_PREPACK=%s needs %.1f MiB > budget %.1f MiB; falling back to off\n",
                    mg_prepack_mode_name(want), (double)total_need / (1024.0 * 1024.0),
                    (double)cap_bytes / (1024.0 * 1024.0));
            return;
        }

        const auto tp0 = std::chrono::steady_clock::now();
        bool need_i4 = false, need_nv = false;
        for (const auto& j : jobs) {
            if (j.w0->is_int4) need_i4 = true; else need_nv = true;
        }
        if (need_nv) prepack_psos = build_prepack_pso_bank(false, want);
        if (need_i4) int4_prepack_psos = build_prepack_pso_bank(true, want);
        const bool any_pso = (need_nv && prepack_psos.p_gate_up_sg8_2p != nil) ||
                             (need_i4 && int4_prepack_psos.p_gate_up_sg8_2p != nil);
        if (!any_pso) {
            clear_all_prepack_buffers();
            prepack_fallback_reason = "missing_prepack_pso";
            return;
        }

        // Allocate shared buffers on the main thread (same MTLResourceStorageModeShared as w.fp4).
        std::vector<id<MTLBuffer>> bufs(jobs.size(), nil);
        for (size_t i = 0; i < jobs.size(); ++i) {
            bufs[i] = [dev newBufferWithLength:std::max<size_t>(16u, jobs[i].need_bytes)
                                       options:MTLResourceStorageModeShared];
            if (!bufs[i]) {
                bufs.clear();
                clear_all_prepack_buffers();
                prepack_fallback_reason = "allocation_failed";
                return;
            }
        }

        std::atomic<size_t> next_idx{0u};
        std::atomic<bool> failed{false};
        const size_t n_threads = std::min<size_t>(8u, jobs.size());
        std::vector<std::thread> pool;
        pool.reserve(n_threads);
        for (size_t ti = 0; ti < n_threads; ++ti) {
            pool.emplace_back([&]() {
                while (true) {
                    const size_t i = next_idx.fetch_add(1u, std::memory_order_relaxed);
                    if (i >= jobs.size()) break;
                    const PackJob& j = jobs[i];
                    uint8_t* dst = static_cast<uint8_t*>(bufs[i].contents);
                    bool ok = false;
                    if (j.is_pair) {
                        ok = mg_pack_gate_up_pair(
                            static_cast<const uint8_t*>(j.w0->fp4.contents),
                            static_cast<const uint8_t*>(j.w1->fp4.contents),
                            (size_t)j.w0->fp4.length,
                            dst, j.need_bytes, j.w0->N, j.w0->K, j.w0->is_int4);
                    } else if (want == MgPrepackMode::Sg8_32x64) {
                        ok = mg_pack_sg8_32x64(
                            static_cast<const uint8_t*>(j.w0->fp4.contents),
                            (size_t)j.w0->fp4.length,
                            dst, j.need_bytes, j.w0->N, j.w0->K, j.w0->is_int4);
                    } else if (want == MgPrepackMode::Sg8_32x64_Sc) {
                        ok = mg_pack_sg8_32x64_sc_int4(
                            static_cast<const uint8_t*>(j.w0->fp4.contents),
                            (size_t)j.w0->fp4.length,
                            static_cast<const uint8_t*>(j.w0->sc.contents),
                            (size_t)j.w0->sc.length,
                            dst, j.need_bytes, j.w0->N, j.w0->K);
                    }
                    if (!ok) {
                        failed.store(true, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
        if (failed.load()) {
            bufs.clear();
            clear_all_prepack_buffers();
            prepack_fallback_reason = "pack_failed";
            return;
        }
        for (size_t i = 0; i < jobs.size(); ++i) {
            const PackJob& j = jobs[i];
            if (j.is_pair) {
                *j.pair_dst = bufs[i];
                *j.pair_layout = want;
            } else {
                j.w0->fp4_packed = bufs[i];
                j.w0->prepack_layout = want;
            }
        }
        prepack_eff = want;
        prepack_bytes = (uint64_t)total_need;
        prepack_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        prepack_fallback_reason = (all_sg8 && is_pair) ? "active_pair_gate_up_only" : "active";
        fprintf(stderr,
                "[warpgrid] MuseGlimmer SG8 prepack %s (%s): %zu buffers, %.1f MiB, %.1f ms\n",
                mg_prepack_mode_name(prepack_eff), mg_prepack_scope_name(prepack_scope),
                jobs.size(), (double)prepack_bytes / (1024.0 * 1024.0), prepack_ms);
    }

    id<MTLComputePipelineState> make_pso_u32_fc1(const char* name, uint32_t c0, bool is_int4) {
        return compile_specialized_pso(name, current_fc_spec(is_int4, 0u, true, c0), false, false);
    }

    void ensure_int4_psos() {
        if (int4_psos_ready) return;
        int4_psos.p_embed = make_pso_fc1("mg_embed_norm_nvfp4", true);
        int4_psos.p_gemv1 = make_pso_fc1("mg_nvfp4_gemv_t1", true);
        int4_psos.p_qkvg1 = make_pso_fc1("mg_nvfp4_gemv_qkvg_t1", true);
        int4_psos.p_gu1 = make_pso_fc1("mg_nvfp4_gate_up_swiglu_t1", true);
        int4_psos.p_lm1 = make_pso_fc1("mg_nvfp4_lm_head_softcap_t1", true);
        for (uint32_t m = 2u; m <= 8u; ++m) {
            int4_psos.p_gemvm[m] = make_pso_u32_fc1("mg_nvfp4_gemv_multi_m", m, true);
            int4_psos.p_qkvgm[m] = make_pso_u32_fc1("mg_nvfp4_gemv_qkvg_multi_m", m, true);
            int4_psos.p_gum[m] = make_pso_u32_fc1("mg_nvfp4_gate_up_swiglu_multi_m", m, true);
            int4_psos.p_lmm[m] = make_pso_u32_fc1("mg_nvfp4_lm_head_softcap_multi_m", m, true);
        }
        if (w9_flat) int4_psos.p_dequant_flat = make_pso_fc1("mg_dequant_int4_flat", true, true);
        int4_psos.p_dequant_bf16 = make_pso_fc1("mg_dequant_nvfp4_bf16", true, true);
        int4_psos.p_gemm = make_pso_fc1("mg_nvfp4_gemm_mpp", true);
        int4_psos.p_gemm16 = make_pso_fc1("mg_nvfp4_gemm_mpp16", true, true);
        int4_psos.p_gemm16_splitk = make_pso_fc1("mg_nvfp4_gemm_mpp16_splitk", true, true);
        int4_psos.p_qkvg16 = make_pso_fc1("mg_nvfp4_qkvg_mpp16", true, true);
        int4_psos.p_gate_up16 = make_pso_fc1("mg_nvfp4_gate_up_swiglu_mpp16", true, true);
        int4_psos.p_gemm32 = make_pso_fc1("mg_nvfp4_gemm_mpp32", true);
        int4_psos.p_lm_mpp32 = make_pso_fc1("mg_nvfp4_lm_head_mpp32", true);
        if (sg8_mode != 0) {
            int4_psos.p_linear_sg8 = make_pso_fc1("mg_nvfp4_linear_sg8", true, true);
            int4_psos.p_gate_up_sg8 = make_pso_fc1("mg_nvfp4_gate_up_swiglu_sg8", true, true);
            int4_psos.p_gate_up_sg8_2p = make_pso_fc1("mg_nvfp4_gate_up_swiglu_sg8_2p", true, true);
            int4_psos.p_gate_up_sg8_k128 = make_pso_fc1("mg_nvfp4_gate_up_swiglu_sg8_k128", true, true);
            int4_psos.p_gate_up_sg8_dbuf = make_pso_fc1("mg_nvfp4_gate_up_swiglu_sg8_dbuf", true, true);
            int4_psos.p_gate_up_sg8_sglocal = make_pso_fc1("mg_nvfp4_gate_up_swiglu_sg8_sglocal", true, true);
            int4_psos.p_gate_up_sg8_8sg = make_pso_fc1("mg_nvfp4_gate_up_swiglu_sg8_8sg", true, true);
            int4_psos.p_qkvg_sg8 = make_pso_fc1("mg_nvfp4_qkvg_sg8", true, true);
            int4_psos.p_lm_sg8 = make_pso_fc1("mg_nvfp4_lm_head_sg8", true, true);
            int4_psos.p_lm_bn64_sg8 = make_pso_fc1("mg_nvfp4_lm_head_bn64_sg8", true, true);
            int4_psos.p_lm_sg8_argmax = make_pso_fc1("mg_nvfp4_lm_head_sg8_argmax", true, true, true);
        }
        if (verify_v2_enabled || df2_fused_linear_enabled) {
            int4_psos.p_linear_v2_sg8 = make_pso_fc1("mg_nvfp4_linear_v2_sg8", true, true);
            int4_psos.p_linear_v2_sg16 = make_pso_fc1("mg_nvfp4_linear_v2_sg16", true, true);
            int4_psos.p_qkvg_v2_sg8 = make_pso_fc1("mg_nvfp4_qkvg_v2_sg8", true, true);
            int4_psos.p_qkvg_v2_sg16 = make_pso_fc1("mg_nvfp4_qkvg_v2_sg16", true, true);
            int4_psos.p_gate_up_v2_sg8 = make_pso_fc1("mg_nvfp4_gate_up_v2_sg8", true, true);
            int4_psos.p_gate_up_v2_sg16 = make_pso_fc1("mg_nvfp4_gate_up_v2_sg16", true, true);
        }
        if (verify_v2_enabled) {
            int4_psos.p_lm_v2_sg8 = make_pso_fc1("mg_nvfp4_lm_head_v2_sg8", true, true);
            int4_psos.p_lm_v2_sg16 = make_pso_fc1("mg_nvfp4_lm_head_v2_sg16", true, true);
            int4_psos.p_lm_v2_sg8_argmax = make_pso_fc1("mg_nvfp4_lm_head_v2_sg8_argmax", true, true, true);
        }
        if (prefill_gemm_mode != 0) {
            int4_psos.p_qkvg32 = make_pso_fc1("mg_nvfp4_qkvg_mpp32", true, true);
            int4_psos.p_gate_up32 = make_pso_fc1("mg_nvfp4_gate_up_swiglu_mpp32", true, true);
            int4_psos.p_gemm32_splitk4 = make_pso_fc1("mg_nvfp4_gemm_mpp32_splitk4", true, true);
            int4_psos.p_qkvg64 = make_pso_fc1("mg_nvfp4_qkvg_mpp64", true, true);
            int4_psos.p_gate_up64 = make_pso_fc1("mg_nvfp4_gate_up_swiglu_mpp64", true, true);
            int4_psos.p_gemm64 = make_pso_fc1("mg_nvfp4_gemm_mpp64", true, true);
            int4_psos.p_dequant_qkvg = make_pso_fc1("mg_dequant_qkvg_nvfp4_bf16", true, true);
        }
        int4_psos_ready = true;
    }

    const char* quant_format_name() const {
        if (has_int4_weights && has_nvfp4_weights) return "mixed";
        if (has_int4_weights) return "int4";
        return "nvfp4";
    }

    id<MTLBuffer> alloc_shared(size_t bytes) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(16, bytes)
                                           options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("Metal shared buffer allocation failed (" + std::to_string(bytes) + " B)");
        return b;
    }

    id<MTLBuffer> alloc_private(size_t bytes) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(16, bytes)
                                           options:MTLResourceStorageModePrivate];
        if (!b) throw std::runtime_error("Metal private buffer allocation failed (" + std::to_string(bytes) + " B)");
        return b;
    }

    id<MTLBuffer> load_bf16(SafetensorsFile& st, const std::string& name, uint32_t min_elements = 0) {
        const auto& info = st.info(name);
        if (info.dtype != "BF16") {
            throw std::runtime_error("Expected BF16 tensor for " + name + ", got " + info.dtype);
        }
        // Target RMSNorm reads D BF16 weights. Check the tensor before
        // Metal allocation rounds up a short buffer. End padding is valid.
        if (info.nbytes < size_t(min_elements) * sizeof(uint16_t)) {
            throw std::runtime_error("Short BF16 tensor " + name + ": expected at least " +
                                     std::to_string(min_elements) + " elements, got " +
                                     std::to_string(info.nbytes / sizeof(uint16_t)));
        }
        id<MTLBuffer> buf = alloc_shared(info.nbytes);
        st.read_into(name, buf.contents, info.nbytes);
        weight_bytes_total += info.nbytes;
        return buf;
    }

    MetalNvfp4Weight load_nvfp4(SafetensorsFile& st, const std::string& prefix, uint32_t N, uint32_t K) {
        const std::string wp_name = prefix + ".weight_packed";
        if (st.has(wp_name)) {
            const std::string sc_name = prefix + ".weight_scale";
            const std::string of_name = prefix + ".weight_offset";
            if (!st.has(sc_name) || !st.has(of_name)) {
                throw std::runtime_error("Missing INT4 tensor components for " + prefix);
            }
            if ((K % 256u) != 0u) {
                throw std::runtime_error("INT4 group_size=256 requires K % 256 == 0 for " + prefix);
            }
            const auto& wi = st.info(wp_name);
            const auto& sci = st.info(sc_name);
            const auto& ofi = st.info(of_name);
            if (wi.dtype != "U8") {
                throw std::runtime_error("Expected U8 INT4 weight_packed for " + wp_name + ", got " + wi.dtype);
            }
            if (sci.dtype != "F16" || ofi.dtype != "F16") {
                throw std::runtime_error("Expected F16 scale/offset for INT4 " + prefix + ", got " +
                                         sci.dtype + "/" + ofi.dtype);
            }
            const size_t exp_w = (size_t)N * (size_t)(K / 2u);
            const size_t n_grp = (size_t)N * (size_t)(K / 256u);
            const size_t exp_s = n_grp * sizeof(uint16_t);
            if (wi.nbytes != exp_w || sci.nbytes != exp_s || ofi.nbytes != exp_s) {
                throw std::runtime_error("Unexpected INT4 byte size for " + prefix);
            }
            MetalNvfp4Weight w;
            w.N = N;
            w.K = K;
            w.gscale = 1.0f;
            w.is_int4 = true;
            w.fp4 = alloc_shared(wi.nbytes);
            st.read_into(wp_name, w.fp4.contents, wi.nbytes);
            std::vector<uint16_t> tmp_sc(n_grp);
            std::vector<uint16_t> tmp_off(n_grp);
            st.read_into(sc_name, tmp_sc.data(), exp_s);
            st.read_into(of_name, tmp_off.data(), exp_s);
            w.sc = alloc_shared(n_grp * sizeof(uint32_t));
            uint32_t* dst = reinterpret_cast<uint32_t*>(w.sc.contents);
            for (size_t i = 0; i < n_grp; ++i) {
                dst[i] = (uint32_t)tmp_sc[i] | ((uint32_t)tmp_off[i] << 16u);
            }
            weight_bytes_total += wi.nbytes + sci.nbytes + ofi.nbytes;
            has_int4_weights = true;
            ensure_int4_psos();
            return w;
        }
        const std::string w_name = prefix + ".weight";
        const std::string sc_name = prefix + ".weight_scale";
        const std::string gs_name = prefix + ".weight_scale_2";
        if (!st.has(w_name) || !st.has(sc_name) || !st.has(gs_name)) {
            throw std::runtime_error("Missing NVFP4 tensor components for " + prefix);
        }
        const auto& wi = st.info(w_name);
        const auto& sci = st.info(sc_name);
        const auto& gsi = st.info(gs_name);
        if (wi.dtype != "U8") {
            throw std::runtime_error("Expected U8 NVFP4 weight for " + w_name + ", got " + wi.dtype);
        }
        MetalNvfp4Weight w;
        w.N = N;
        w.K = K;
        w.fp4 = alloc_shared(wi.nbytes);
        st.read_into(w_name, w.fp4.contents, wi.nbytes);
        w.sc = alloc_shared(sci.nbytes);
        st.read_into(sc_name, w.sc.contents, sci.nbytes);

        if (gsi.dtype == "F32") {
            st.read_into(gs_name, &w.gscale, sizeof(float));
        } else if (gsi.dtype == "BF16") {
            uint16_t u16 = 0;
            st.read_into(gs_name, &u16, sizeof(uint16_t));
            uint32_t bits = (uint32_t)u16 << 16;
            std::memcpy(&w.gscale, &bits, sizeof(float));
        } else {
            throw std::runtime_error("Unsupported weight_scale_2 dtype " + gsi.dtype + " for " + gs_name);
        }
        weight_bytes_total += wi.nbytes + sci.nbytes;
        has_nvfp4_weights = true;
        return w;
    }

    // Calibrated on M3 Ultra (Apple9, 80 GPU cores; E-M3-Probe / E3-M3 microbenchmarks).
    // M5 hardware is unverified; set WARPGRID_MG_SG8_VERIFY=0 (or off) to restore MPP16/MPP32.
    uint32_t choose_sg8_splits(uint32_t tg_n, uint32_t K) const {
        const uint32_t k_tiles = (K + 63u) >> 6u;
        if (k_tiles <= 1u) return 1u;
        if (sg8_mode >= 1) {
            return std::min<uint32_t>((uint32_t)sg8_mode, std::min<uint32_t>(8u, k_tiles));
        }
        uint32_t want = 1u;
        if (tg_n >= 512u) {
            want = 1u;
        } else if (tg_n >= 128u) {
            want = (K >= 16384u) ? 8u : 4u;
        } else {
            want = 8u;
        }
        const uint32_t max_auto = std::max(1u, k_tiles / 4u);
        return std::min(want, max_auto);
    }

    bool try_encode_qkvg_v2(id<MTLComputeCommandEncoder> enc, uint32_t M,
                            id<MTLBuffer> x_buf,
                            const MetalNvfp4Weight& wq, const MetalNvfp4Weight& wk,
                            const MetalNvfp4Weight& wv, const MetalNvfp4Weight& wg,
                            id<MTLBuffer> yq, id<MTLBuffer> yk,
                            id<MTLBuffer> yv, id<MTLBuffer> yg,
                            uint32_t D, bool is_df2) {
        const uint32_t Nq = wq.N, Nk = wk.N, Nv = wv.N, Ng = wg.N;
        const uint32_t eff_min_m = (is_df2 && df2_fused_linear_enabled) ? 4u : verify_v2_min_m;
        if (eff_min_m == 0u || M < eff_min_m || M > 16u || D == 0u || (D & 15u) != 0u ||
            (Nq + Nk + Nv + Ng) == 0u) {
            return false;
        }
        bool have_fmt = false;
        bool i4 = false;
        bool same_fmt = true;
        auto chk_fmt = [&](const MetalNvfp4Weight& w) {
            if (w.N == 0u) return;
            if (!have_fmt) { i4 = w.is_int4; have_fmt = true; }
            else if (w.is_int4 != i4) { same_fmt = false; }
        };
        chk_fmt(wq); chk_fmt(wk); chk_fmt(wv); chk_fmt(wg);
        if (!have_fmt || !same_fmt || (i4 && (D & 255u) != 0u)) return false;

        const bool is_sg16 = (M > 8u);
        auto chk_pk = [&](const MetalNvfp4Weight& w) -> bool {
            return w.N == 0u || (w.prepack_layout == prepack_eff && w.fp4_packed != nil);
        };
        id<MTLComputePipelineState> pk_pso = i4 ? int4_prepack_psos.p_qkvg_v2_sg8 : prepack_psos.p_qkvg_v2_sg8;
        const bool use_pk = !is_sg16 &&
                            (prepack_eff == MgPrepackMode::Sg8_32x64 ||
                             prepack_eff == MgPrepackMode::Sg8_32x64_Sc) &&
                            pk_pso != nil && chk_pk(wq) && chk_pk(wk) && chk_pk(wv) && chk_pk(wg);
        id<MTLComputePipelineState> pso = is_sg16
            ? (i4 ? int4_psos.p_qkvg_v2_sg16 : p_qkvg_v2_sg16)
            : (use_pk ? pk_pso : (i4 ? int4_psos.p_qkvg_v2_sg8 : p_qkvg_v2_sg8));
        if (pso == nil) return false;
        const uint32_t tq = (Nq + 31u) / 32u;
        const uint32_t tk = (Nk + 31u) / 32u;
        const uint32_t tv = (Nv + 31u) / 32u;
        const uint32_t tg = (Ng + 31u) / 32u;
        const uint32_t tg_total = tq + tk + tv + tg;
        uint32_t splits = mg_select_v2_linear_tg_splits(M, tg_total, D);
        if (splits > 1u && p_qkvg_splitk_reduce == nil) splits = 1u;
        const uint32_t stq = (M * Nq + 3u) & ~3u;
        const uint32_t stk = (M * Nk + 3u) & ~3u;
        const uint32_t stv = (M * Nv + 3u) & ~3u;
        const uint32_t stg = (M * Ng + 3u) & ~3u;
        const uint32_t off_q = 0u;
        const uint32_t off_k = splits * stq;
        const uint32_t off_v = off_k + splits * stk;
        const uint32_t off_g = off_v + splits * stv;
        if (splits > 1u) ensure_splitk_floats((size_t)off_g + (size_t)splits * (size_t)stg);
        light_qkvg_v2_calls++;
        record_pso_dispatch(pso, is_df2 ? LinearCaller::Df2Draft : LinearCaller::Other);
        id<MTLBuffer> fq = use_pk ? wq.fp4_packed : wq.fp4;
        id<MTLBuffer> fk = use_pk ? wk.fp4_packed : wk.fp4;
        id<MTLBuffer> fv = use_pk ? wv.fp4_packed : wv.fp4;
        id<MTLBuffer> fg = use_pk ? wg.fp4_packed : wg.fp4;
        if (use_pk) {
            light_prepack_qkvg_calls++;
            light_prepack_weight_bytes += (Nq > 0u ? (uint64_t)fq.length : 0u) +
                                          (Nk > 0u ? (uint64_t)fk.length : 0u) +
                                          (Nv > 0u ? (uint64_t)fv.length : 0u) +
                                          (Ng > 0u ? (uint64_t)fg.length : 0u);
        }
        if (trace_dispatch) {
            if (is_df2) df2_qkv_v2_calls++;
            else if (is_sg16) qkvg_v2_sg16_calls++;
            else qkvg_v2_sg8_calls++;
        }
        id<MTLBuffer> def_fp4 = (Nk > 0u) ? fk : (Nq > 0u ? fq : (Nv > 0u ? fv : fg));
        id<MTLBuffer> def_sc  = (Nk > 0u) ? wk.sc  : (Nq > 0u ? wq.sc  : (Nv > 0u ? wv.sc  : wg.sc));
        id<MTLBuffer> def_y   = (Nk > 0u) ? yk     : (Nq > 0u ? yq     : (Nv > 0u ? yv     : yg));
        MgSg8QkvgParams qp{
            M, D, Nq, Nk, Nv, Ng,
            wq.gscale, wk.gscale, wv.gscale, wg.gscale,
            splits, 0u, stq, stk, stv, stg, off_q, off_k, off_v, off_g
        };
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:(Nq > 0u ? fq : def_fp4) offset:0 atIndex:1];
        [enc setBuffer:(Nq > 0u ? wq.sc  : def_sc)  offset:0 atIndex:2];
        [enc setBuffer:(Nk > 0u ? fk : def_fp4) offset:0 atIndex:3];
        [enc setBuffer:(Nk > 0u ? wk.sc  : def_sc)  offset:0 atIndex:4];
        [enc setBuffer:(Nv > 0u ? fv : def_fp4) offset:0 atIndex:5];
        [enc setBuffer:(Nv > 0u ? wv.sc  : def_sc)  offset:0 atIndex:6];
        [enc setBuffer:(Ng > 0u ? fg : def_fp4) offset:0 atIndex:7];
        [enc setBuffer:(Ng > 0u ? wg.sc  : def_sc)  offset:0 atIndex:8];
        [enc setBuffer:(Nq > 0u ? yq : def_y) offset:0 atIndex:9];
        [enc setBuffer:(Nk > 0u ? yk : def_y) offset:0 atIndex:10];
        [enc setBuffer:(Nv > 0u ? yv : def_y) offset:0 atIndex:11];
        [enc setBuffer:(Ng > 0u ? yg : def_y) offset:0 atIndex:12];
        [enc setBuffer:(splits > 1u ? d_splitk_buf : def_y) offset:0 atIndex:13];
        [enc setBytes:&qp length:sizeof(qp) atIndex:14];
        [enc dispatchThreadgroups:MTLSizeMake(tg_total, 1, splits)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (splits > 1u) {
            const uint32_t total_n4 = ((M * Nq + 3u) >> 2u) + ((M * Nk + 3u) >> 2u) +
                                      ((M * Nv + 3u) >> 2u) + ((M * Ng + 3u) >> 2u);
            [enc setComputePipelineState:p_qkvg_splitk_reduce];
            [enc setBuffer:d_splitk_buf offset:0 atIndex:0];
            [enc setBuffer:(Nq > 0u ? yq : def_y) offset:0 atIndex:1];
            [enc setBuffer:(Nk > 0u ? yk : def_y) offset:0 atIndex:2];
            [enc setBuffer:(Nv > 0u ? yv : def_y) offset:0 atIndex:3];
            [enc setBuffer:(Ng > 0u ? yg : def_y) offset:0 atIndex:4];
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((total_n4 + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        return true;
    }

    bool try_encode_df2_qkv_or_kv(id<MTLComputeCommandEncoder> enc, uint32_t M,
                                  id<MTLBuffer> x_buf,
                                  const MetalNvfp4Weight& wq, const MetalNvfp4Weight& wk,
                                  const MetalNvfp4Weight& wv,
                                  id<MTLBuffer> yq, id<MTLBuffer> yk, id<MTLBuffer> yv,
                                  uint32_t D) {
        if (!df2_fused_linear_enabled && verify_v2_min_m == 0u) return false;
        const uint32_t df2_min_m = df2_fused_linear_enabled ? 1u : ((verify_v2_min_m > 4u) ? verify_v2_min_m : 1u);
        if (M < df2_min_m || M > 16u || D == 0u || (D & 15u) != 0u) return false;
        MetalNvfp4Weight w_none{nil, nil, 0u, D, 1.0f, false};
        if (M >= 4u) {
            return try_encode_qkvg_v2(enc, M, x_buf, wq, wk, wv, w_none, yq, yk, yv, nil, D, true);
        }
        bool have_fmt = false, i4 = false, same_fmt = true;
        auto chk_fmt = [&](const MetalNvfp4Weight& w) {
            if (w.N == 0u) return;
            if (!have_fmt) { i4 = w.is_int4; have_fmt = true; }
            else if (w.is_int4 != i4) { same_fmt = false; }
        };
        chk_fmt(wq); chk_fmt(wk); chk_fmt(wv);
        if (!have_fmt || !same_fmt || (i4 && (D & 255u) != 0u)) return false;
        id<MTLComputePipelineState> pso = (M == 1u)
            ? (i4 ? int4_psos.p_qkvg1 : p_qkvg1)
            : (i4 ? int4_psos.p_qkvgm[M] : p_qkvgm[M]);
        if (pso == nil) return false;
        const uint32_t Nq = wq.N, Nk = wk.N, Nv = wv.N;
        id<MTLBuffer> def_fp4 = (Nk > 0u) ? wk.fp4 : (Nq > 0u ? wq.fp4 : wv.fp4);
        id<MTLBuffer> def_sc  = (Nk > 0u) ? wk.sc  : (Nq > 0u ? wq.sc  : wv.sc);
        id<MTLBuffer> def_y   = (Nk > 0u) ? yk     : (Nq > 0u ? yq     : yv);
        MgNvfp4QkvgParams qp{M, D, Nq, Nk, Nv, 0u, wq.gscale, wk.gscale, wv.gscale, 1.0f};
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:(Nq > 0u ? wq.fp4 : def_fp4) offset:0 atIndex:1];
        [enc setBuffer:(Nq > 0u ? wq.sc  : def_sc)  offset:0 atIndex:2];
        [enc setBuffer:(Nq > 0u ? yq     : def_y)   offset:0 atIndex:3];
        [enc setBuffer:(Nk > 0u ? wk.fp4 : def_fp4) offset:0 atIndex:4];
        [enc setBuffer:(Nk > 0u ? wk.sc  : def_sc)  offset:0 atIndex:5];
        [enc setBuffer:(Nk > 0u ? yk     : def_y)   offset:0 atIndex:6];
        [enc setBuffer:(Nv > 0u ? wv.fp4 : def_fp4) offset:0 atIndex:7];
        [enc setBuffer:(Nv > 0u ? wv.sc  : def_sc)  offset:0 atIndex:8];
        [enc setBuffer:(Nv > 0u ? yv     : def_y)   offset:0 atIndex:9];
        [enc setBuffer:def_fp4 offset:0 atIndex:10];
        [enc setBuffer:def_sc  offset:0 atIndex:11];
        [enc setBuffer:def_y   offset:0 atIndex:12];
        [enc setBytes:&qp length:sizeof(qp) atIndex:13];
        uint32_t total_N = Nq + Nk + Nv;
        uint32_t tg_x = (M == 1u) ? ((total_N + 7u) / 8u) : ((total_N + 3u) / 4u);
        [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        record_pso_dispatch(pso, LinearCaller::Df2Draft);
        if (trace_dispatch) df2_qkv_v2_calls++;
        return true;
    }

    bool try_encode_gate_up_v2(id<MTLComputeCommandEncoder> enc, uint32_t M,
                               id<MTLBuffer> x_buf,
                               const MetalNvfp4Weight& wg, const MetalNvfp4Weight& wu,
                               id<MTLBuffer> y_buf, uint32_t I, uint32_t D, bool is_df2,
                               id<MTLBuffer> pair_packed = nil,
                               MgPrepackMode pair_layout = MgPrepackMode::Off) {
        const uint32_t eff_min_m = (is_df2 && df2_fused_linear_enabled) ? 4u : verify_v2_min_m;
        if (eff_min_m == 0u || M < eff_min_m || M > 16u || I == 0u || D == 0u || (D & 15u) != 0u) {
            return false;
        }
        if (wg.is_int4 != wu.is_int4) return false;
        const bool i4 = wg.is_int4;
        if (i4 && (D & 255u) != 0u) return false;
        const bool is_sg16 = (M > 8u);
        id<MTLComputePipelineState> pso = is_sg16
            ? (i4 ? int4_psos.p_gate_up_v2_sg16 : p_gate_up_v2_sg16)
            : (i4 ? int4_psos.p_gate_up_v2_sg8 : p_gate_up_v2_sg8);
        id<MTLBuffer> bind_wg_fp4 = wg.fp4;
        id<MTLBuffer> bind_wu_fp4 = wu.fp4;
        bool use_pk = false;
        uint64_t pk_bytes = 0u;
        if (!is_sg16) {
            resolve_gate_up_prepack_bind(wg, wu, pair_packed, pair_layout, true,
                                         pso, bind_wg_fp4, bind_wu_fp4, use_pk, pk_bytes);
        }
        if (pso == nil) return false;
        const uint32_t tg_n = (I + 31u) / 32u;
        uint32_t splits = mg_select_v2_gate_up_splits(M, I, D);
        if (splits > 1u && p_gate_up_splitk_reduce == nil) splits = 1u;
        const uint32_t half_st = (M * I + 3u) & ~3u;
        const uint32_t split_stride = 2u * half_st;
        if (splits > 1u) ensure_splitk_floats((size_t)splits * (size_t)split_stride);
        light_gate_up_v2_calls++;
        record_pso_dispatch(pso, is_df2 ? LinearCaller::Df2Draft : LinearCaller::Other);
        if (use_pk) {
            light_prepack_gate_up_calls++;
            light_prepack_weight_bytes += pk_bytes;
        }
        if (trace_dispatch) {
            if (is_df2) df2_gate_up_v2_calls++;
            else if (is_sg16) gate_up_v2_sg16_calls++;
            else gate_up_v2_sg8_calls++;
        }
        MgGateUpV2Params gup{M, I, D, wg.gscale, wu.gscale, splits, half_st, split_stride};
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:bind_wg_fp4 offset:0 atIndex:1];
        [enc setBuffer:wg.sc offset:0 atIndex:2];
        [enc setBuffer:bind_wu_fp4 offset:0 atIndex:3];
        [enc setBuffer:wu.sc offset:0 atIndex:4];
        [enc setBuffer:y_buf offset:0 atIndex:5];
        [enc setBuffer:(splits > 1u ? d_splitk_buf : y_buf) offset:0 atIndex:6];
        [enc setBytes:&gup length:sizeof(gup) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(tg_n, 1, splits)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (splits > 1u) {
            uint32_t n4 = (M * I + 3u) / 4u;
            [enc setComputePipelineState:p_gate_up_splitk_reduce];
            [enc setBuffer:d_splitk_buf offset:0 atIndex:0];
            [enc setBuffer:y_buf offset:0 atIndex:1];
            [enc setBytes:&gup length:sizeof(gup) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        return true;
    }

    bool try_encode_df2_gate_up(id<MTLComputeCommandEncoder> enc, uint32_t B,
                                id<MTLBuffer> x_buf,
                                const MetalNvfp4Weight& wg, const MetalNvfp4Weight& wu,
                                id<MTLBuffer> y_buf, uint32_t I, uint32_t D,
                                id<MTLBuffer> pair_packed = nil,
                                MgPrepackMode pair_layout = MgPrepackMode::Off, bool draft8 = false) {
        if (!df2_fused_linear_enabled && verify_v2_min_m == 0u) return false;
        const uint32_t df2_min_b = df2_fused_linear_enabled ? 1u : ((verify_v2_min_m > 4u) ? verify_v2_min_m : 1u);
        if (B < df2_min_b || B > 16u || I == 0u || D == 0u || (D & 15u) != 0u) return false;
        if (wg.is_int4 != wu.is_int4) return false;
        const bool i4 = wg.is_int4;
        if (i4 && (D & 255u) != 0u) return false;
        if (B <= 3u) {
            id<MTLComputePipelineState> pso = (B == 1u)
                ? (i4 ? int4_psos.p_gu1 : p_gu1)
                : (i4 ? int4_psos.p_gum[B] : p_gum[B]);
            if (pso == nil) return false;
            MgNvfp4GateUpParams gup{B, I, D, wg.gscale, wu.gscale};
            [enc setComputePipelineState:pso];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:wg.fp4 offset:0 atIndex:1];
            [enc setBuffer:wg.sc offset:0 atIndex:2];
            [enc setBuffer:wu.fp4 offset:0 atIndex:3];
            [enc setBuffer:wu.sc offset:0 atIndex:4];
            [enc setBuffer:y_buf offset:0 atIndex:5];
            [enc setBytes:&gup length:sizeof(gup) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((I + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            record_pso_dispatch(pso, LinearCaller::Df2Draft);
            if (trace_dispatch) df2_gate_up_v2_calls++;
            return true;
        }
        if (B <= 8u) {
            const MgGateUpSg8Mode sg8_var = resolve_gate_up_sg8_variant(i4);
            id<MTLComputePipelineState> pso = (sg8_var != MgGateUpSg8Mode::Off)
                ? gate_up_sg8_pso_for(sg8_var, i4) : nil;
            if (pso != nil) {
                id<MTLBuffer> bind_wg_fp4 = wg.fp4;
                id<MTLBuffer> bind_wu_fp4 = wu.fp4;
                bool use_pk = false;
                uint64_t pk_bytes = 0u;
                if (sg8_var == MgGateUpSg8Mode::TwoPlane) {
                    resolve_gate_up_prepack_bind(wg, wu, pair_packed, pair_layout, false,
                                                 pso, bind_wg_fp4, bind_wu_fp4, use_pk, pk_bytes);
                }
                const bool fixed = draft8 && int4_psos.df2_gate8_ready && int4_psos.p_gate8 &&
                    i4 && B == 8u && D == 6656u && I == 19968u && !use_pk &&
                    sg8_var == MgGateUpSg8Mode::TwoPlane && pso == int4_psos.p_gate_up_sg8_2p &&
                    x_buf == df2_xc && y_buf == df2_mlp_g;
                if (fixed) pso = int4_psos.p_gate8;
                MgNvfp4GateUpParams gup{B, I, D, wg.gscale, wu.gscale};
                [enc setComputePipelineState:pso];
                [enc setBuffer:x_buf offset:0 atIndex:0];
                [enc setBuffer:bind_wg_fp4 offset:0 atIndex:1];
                [enc setBuffer:wg.sc offset:0 atIndex:2];
                [enc setBuffer:bind_wu_fp4 offset:0 atIndex:3];
                [enc setBuffer:wu.sc offset:0 atIndex:4];
                [enc setBuffer:y_buf offset:0 atIndex:5];
                [enc setBytes:&gup length:sizeof(gup) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake((sg8_var == MgGateUpSg8Mode::EightSg) ? 256 : 128, 1, 1)];
                light_gate_up_sg8_calls++;
                record_pso_dispatch(pso, LinearCaller::Df2Draft);
                if (use_pk) {
                    light_prepack_gate_up_calls++;
                    light_prepack_weight_bytes += pk_bytes;
                }
                if (trace_dispatch) {
                    if (fixed) fprintf(stderr, "[mg-df2-eight-dispatch] gate\n");
                    df2_gate_up_v2_calls++;
                    gate_up_sg8_variant_calls[(size_t)sg8_var]++;
                }
                return true;
            }
        }
        return try_encode_gate_up_v2(enc, B, x_buf, wg, wu, y_buf, I, D, true, pair_packed, pair_layout);
    }

    void ensure_splitk_floats(size_t n_floats) {
        const size_t need = n_floats * sizeof(float);
        if (need > d_splitk_cap) {
            d_splitk_buf = alloc_private(need);
            d_splitk_cap = need;
        }
    }

    void ensure_w_deq_bytes(size_t need) {
        if (need > d_w_deq_cap) {
            d_w_deq = alloc_private(need);
            d_w_deq_cap = need;
        }
    }

    bool has_e5_bf16_gemm(bool i4 = false) const {
        id<MTLComputePipelineState> dq = i4 ? int4_psos.p_dequant_bf16 : p_dequant_bf16;
        return dq != nil && p_bf16_gemm128_sg8 != nil &&
               p_bf16_gemm64_sg8 != nil && p_bf16_gemm32_sg4 != nil;
    }

    bool has_e5_bf16_qkvg(bool i4 = false) const {
        id<MTLComputePipelineState> dq = i4 ? int4_psos.p_dequant_qkvg : p_dequant_qkvg;
        return dq != nil && p_bf16_qkvg128_sg8 != nil &&
               p_bf16_qkvg64_sg8 != nil && p_bf16_qkvg32_sg4 != nil;
    }

    bool has_e5_bf16_swiglu_ep(bool i4 = false) const {
        return has_e5_bf16_gemm(i4) && p_bf16_swiglu_ep128_sg8 != nil &&
               p_bf16_swiglu_ep64_sg8 != nil && p_bf16_swiglu_ep32_sg4 != nil;
    }

    bool has_e6_devq_psos() const {
        return p_qk_gqa != nil && p_attn_gqa_devq64 != nil;
    }

    // Only the complete all_linear inventory has the same BF16 inputs as a
    // cold prefill in this route. A requested downgrade or a missing buffer
    // must never silently mix projected and dynamically unpacked panels.
    bool tiled_weights_ready(int k) const {
        if (resident_bf16_mode == MgResidentBf16Mode::Off)
            return !resident_bf16_active && resident_bf16_effective == MgResidentBf16Mode::Off &&
                   !resident_bf16_bytes && !load_dequant_calls;
        if (resident_bf16_mode != MgResidentBf16Mode::AllLinear ||
            resident_bf16_effective != MgResidentBf16Mode::AllLinear || !resident_bf16_active ||
            !dev || layers.size() != 52 || load_dequant_calls != 5 * layers.size() ||
            prepack_eff != MgPrepackMode::Off || int4_psos.p_dequant_flat ||
            prefill_layers_per_command || (df2_loaded && k != 7)) return false;
        constexpr size_t d = 6656, inner = 19968, q = 4096, kv = 256;
        constexpr size_t qkvg_bytes = 2 * d * (2 * q + 2 * kv);
        constexpr size_t out_bytes = 2 * q * d, ffn_bytes = 2 * inner * d;
        if (resident_bf16_bytes != layers.size() * (qkvg_bytes + out_bytes + 3 * ffn_bytes))
            return false;
        std::unordered_set<const void*> seen;
        seen.reserve(load_dequant_calls);
        const auto valid = [&](id<MTLBuffer> b, size_t bytes) {
            return b && b.length == bytes && b.device == dev && b.storageMode == MTLStorageModePrivate &&
                   b != d_w_deq && b != d_norm && b != d_hidden && b != d_q && b != d_k &&
                   b != d_v && b != d_gate && b != d_sub_out && b != d_mlp_gate && b != d_mlp_up &&
                   b != d_mlp_act && b != d_attn_out && seen.insert((__bridge const void*)b).second;
        };
        for (const auto& l : layers) {
            if (!valid(l.qkvg_bf16, qkvg_bytes) || !valid(l.o_proj_bf16, out_bytes) ||
                !valid(l.mlp_gate_bf16, ffn_bytes) || !valid(l.mlp_up_bf16, ffn_bytes) ||
                !valid(l.mlp_down_bf16, ffn_bytes)) return false;
        }
        return true;
    }

    void configure_mlp_panels(const MuseGlimmerConfig& cfg, int slots) {
        const auto parsed = parse_mg_mlp_panels(std::getenv("WARPGRID_MG_MLP_PANELS"));
        if (!parsed.valid) {
            fprintf(stderr, "[warpgrid] Invalid WARPGRID_MG_MLP_PANELS, using off\n");
            return;
        }
        const auto requested = MgMlpPanels(parsed.mode);
        if (requested == MgMlpPanels::Off) return;
        const auto eligible = [](const MetalLayerWeights& layer) {
            const auto packed = [](const MetalNvfp4Weight& w, uint32_t n, uint32_t k) {
                return w.is_int4 && w.N == n && w.K == k && w.fp4 && w.sc &&
                       w.fp4.length >= size_t(n) * k / 2 && w.sc.length >= size_t(n) * k / 64;
            };
            return packed(layer.mlp_gate_proj, 19968, 6656) && packed(layer.mlp_up_proj, 19968, 6656) &&
                   packed(layer.mlp_down_proj, 6656, 19968);
        };
        if (mg_mlp_panels_supported(cfg, opt_profile_effective, mg_is_m3_ultra_gpu_name(gpu_name.c_str()),
                                    metal4_lib, slots) &&
            prefill_gemm_mode != 0 && prepack_eff == MgPrepackMode::Off && !resident_bf16_active &&
            !w9_direct && !w9_sg4 && !w9_flat && w10_tile == "off" && has_e5_bf16_swiglu_ep(true) &&
            layers.size() == 52 && std::all_of(layers.begin(), layers.end(), eligible)) {
            auto load = [&](const char* name) -> id<MTLComputePipelineState> {
                auto p = make_pso_optional(name);
                if (!p || p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 128) return nil;
                return p;
            };
            panel_gemm = load("mg_bf16_gemm_mpp128x32_sg4");
            panel_up = load("mg_bf16_gemm_swiglu_epilogue_mpp128x32_sg4");
            if (panel_gemm && panel_up) mlp_panels = requested;
        }
        fprintf(stderr, "[warpgrid] MuseGlimmer MLP panels requested=%s effective=%s\n",
                mg_mlp_panels_name(requested), mg_mlp_panels_name(mlp_panels));
    }

    bool encode_mlp_panel(id<MTLComputeCommandEncoder> enc, MgMlpPanelOp op, bool int4,
                          uint32_t m, uint32_t n, uint32_t k, id<MTLBuffer> x,
                          id<MTLBuffer> w, id<MTLBuffer> y, id<MTLBuffer> gate = nil) {
        const auto grid = mg_mlp_panel_grid(mlp_panels, op, int4, m, n, k);
        if (!grid.x) return false;
        const bool up = op == MgMlpPanelOp::Up;
        auto pso = grid.threads == 128 ? (up ? panel_up : panel_gemm)
                                      : (up ? p_bf16_swiglu_ep128_sg8 : p_bf16_gemm128_sg8);
        if (!pso || (up && !gate)) return false;
        id<MTLComputePipelineState> tail = nil;
        if (grid.tail_rows) {
            tail = grid.tail_rows <= 32u ? (up ? p_bf16_swiglu_ep32_sg4 : p_bf16_gemm32_sg4)
                                         : (up ? p_bf16_swiglu_ep64_sg8 : p_bf16_gemm64_sg8);
            if (!tail) return false;  // Fall back before encoding either grid.
        }
        auto launch = [&](id<MTLComputePipelineState> pipeline, uint32_t offset,
                          uint32_t gx, uint32_t gy, uint32_t threads) {
            MgBf16GemmParams gp{m, n, k, offset};
            [enc setComputePipelineState:pipeline];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:w offset:0 atIndex:1];
            if (up) [enc setBuffer:gate offset:0 atIndex:2];
            [enc setBuffer:y offset:0 atIndex:(up ? 3 : 2)];
            [enc setBytes:&gp length:sizeof(gp) atIndex:(up ? 4 : 3)];
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        };
        launch(pso, 0u, grid.x, grid.y, grid.threads);
        if (tail) {
            launch(tail, m - grid.tail_rows, n / 64u, 1u, grid.tail_rows <= 32u ? 128u : 256u);
            ++mlp_panel_tail_calls;
        }
        if (op == MgMlpPanelOp::Gate) ++mlp_panel_gate_calls;
        else if (up) ++mlp_panel_up_calls;
        else ++mlp_panel_down_calls;
        if (grid.joined) ++mlp_panel_joined_calls;
        return true;
    }

    // Keep partial 128-row blocks on the original tail kernels. Grouped
    // grids visit adjacent row tiles sharing a weight tile along grid.x.
    bool w10_grid(uint32_t rows, uint32_t cols, MTLSize& grid, NSUInteger& threads) {
        if (!w10_gemm || !w10_up || (cols % 64u)) return false;
        if (w10_tile == "small") {
            grid = MTLSizeMake(cols / 64u, rows * 2u, 1);
            threads = 128;
        } else if (w10_tile == "wide") {
            if (cols % 128u) return false;
            grid = MTLSizeMake(cols / 128u, rows, 1);
        } else {
            const uint32_t group = (rows % 4u == 0) ? 4u : (rows % 2u == 0) ? 2u : rows;
            grid = MTLSizeMake(group, cols / 64u, rows / group);
        }
        ++w10_calls;
        return true;
    }

    void encode_bf16_gemm_adaptive(id<MTLComputeCommandEncoder> enc,
                                   id<MTLBuffer> A, id<MTLBuffer> W_bf16, id<MTLBuffer> C,
                                   uint32_t M, uint32_t N, uint32_t K) {
        const uint32_t tgx = (N + 63u) / 64u;
        uint32_t m_done = 0u;
        if (M >= 128u) {
            const uint32_t n128 = M / 128u;
            MgBf16GemmParams gp{M, N, K, 0u};
            const bool sg4 = w9_sg4 && p_bf16_gemm128_sg4 != nil;
            if (sg4) ++w9_sg4_calls;
            MTLSize grid = MTLSizeMake(tgx, n128, 1);
            NSUInteger threads = sg4 ? 128 : 256;
            const bool custom = w10_grid(n128, N, grid, threads);
            [enc setComputePipelineState:(custom ? w10_gemm : sg4 ? p_bf16_gemm128_sg4 : p_bf16_gemm128_sg8)];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:W_bf16 offset:0 atIndex:1];
            [enc setBuffer:C offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:grid
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            m_done = n128 * 128u;
        }
        if (m_done < M) {
            const uint32_t rem = M - m_done;
            id<MTLComputePipelineState> pso = (rem <= 32u) ? p_bf16_gemm32_sg4
                                            : (rem <= 64u) ? p_bf16_gemm64_sg8
                                                           : p_bf16_gemm128_sg8;
            const NSUInteger tpg = (rem <= 32u) ? 128u : 256u;
            MgBf16GemmParams gp{M, N, K, m_done};
            [enc setComputePipelineState:pso];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:W_bf16 offset:0 atIndex:1];
            [enc setBuffer:C offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(tgx, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
        }
    }

    void encode_bf16_qkvg_adaptive(id<MTLComputeCommandEncoder> enc,
                                   uint32_t M, uint32_t Qdim, uint32_t KVdim, uint32_t D,
                                   const MetalLayerWeights& lw, id<MTLBuffer> w_qkvg_buf) {
        const uint32_t tgx = (Qdim + 63u) / 64u + (KVdim + 63u) / 64u +
                             (KVdim + 63u) / 64u + (Qdim + 63u) / 64u;
        uint32_t m_done = 0u;
        if (M >= 128u) {
            const uint32_t n128 = M / 128u;
            MgBf16QkvgParams qp{
                M, D, Qdim, KVdim, KVdim, Qdim, 0u, 0u,
                lw.q_proj.gscale, lw.k_proj.gscale, lw.v_proj.gscale, lw.gate_proj.gscale
            };
            const bool sg4 = w9_sg4 && p_bf16_qkvg128_sg4 != nil;
            if (sg4) ++w9_sg4_calls;
            [enc setComputePipelineState:(sg4 ? p_bf16_qkvg128_sg4 : p_bf16_qkvg128_sg8)];
            [enc setBuffer:d_norm offset:0 atIndex:0];
            [enc setBuffer:w_qkvg_buf offset:0 atIndex:1];
            [enc setBuffer:d_q offset:0 atIndex:2];
            [enc setBuffer:d_k offset:0 atIndex:3];
            [enc setBuffer:d_v offset:0 atIndex:4];
            [enc setBuffer:d_gate offset:0 atIndex:5];
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(tgx, n128, 1)
                threadsPerThreadgroup:MTLSizeMake(sg4 ? 128 : 256, 1, 1)];
            m_done = n128 * 128u;
        }
        if (m_done < M) {
            const uint32_t rem = M - m_done;
            id<MTLComputePipelineState> pso = (rem <= 32u) ? p_bf16_qkvg32_sg4
                                            : (rem <= 64u) ? p_bf16_qkvg64_sg8
                                                           : p_bf16_qkvg128_sg8;
            const NSUInteger tpg = (rem <= 32u) ? 128u : 256u;
            MgBf16QkvgParams qp{
                M, D, Qdim, KVdim, KVdim, Qdim, m_done, 0u,
                lw.q_proj.gscale, lw.k_proj.gscale, lw.v_proj.gscale, lw.gate_proj.gscale
            };
            [enc setComputePipelineState:pso];
            [enc setBuffer:d_norm offset:0 atIndex:0];
            [enc setBuffer:w_qkvg_buf offset:0 atIndex:1];
            [enc setBuffer:d_q offset:0 atIndex:2];
            [enc setBuffer:d_k offset:0 atIndex:3];
            [enc setBuffer:d_v offset:0 atIndex:4];
            [enc setBuffer:d_gate offset:0 atIndex:5];
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(tgx, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
        }
    }

    void encode_bf16_swiglu_ep_adaptive(id<MTLComputeCommandEncoder> enc,
                                        id<MTLBuffer> A, id<MTLBuffer> W_up,
                                        id<MTLBuffer> gate, id<MTLBuffer> Y,
                                        uint32_t M, uint32_t I, uint32_t D) {
        const uint32_t tgx = (I + 63u) / 64u;
        uint32_t m_done = 0u;
        if (M >= 128u) {
            const uint32_t n128 = M / 128u;
            MgBf16GemmParams gp{M, I, D, 0u};
            const bool sg4 = w9_sg4 && p_bf16_swiglu_ep128_sg4 != nil;
            if (sg4) ++w9_sg4_calls;
            MTLSize grid = MTLSizeMake(tgx, n128, 1);
            NSUInteger threads = sg4 ? 128 : 256;
            const bool custom = w10_grid(n128, I, grid, threads);
            [enc setComputePipelineState:(custom ? w10_up : sg4 ? p_bf16_swiglu_ep128_sg4 : p_bf16_swiglu_ep128_sg8)];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:W_up offset:0 atIndex:1];
            [enc setBuffer:gate offset:0 atIndex:2];
            [enc setBuffer:Y offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:grid
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            m_done = n128 * 128u;
        }
        if (m_done < M) {
            const uint32_t rem = M - m_done;
            id<MTLComputePipelineState> pso = (rem <= 32u) ? p_bf16_swiglu_ep32_sg4
                                            : (rem <= 64u) ? p_bf16_swiglu_ep64_sg8
                                                           : p_bf16_swiglu_ep128_sg8;
            const NSUInteger tpg = (rem <= 32u) ? 128u : 256u;
            MgBf16GemmParams gp{M, I, D, m_done};
            [enc setComputePipelineState:pso];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:W_up offset:0 atIndex:1];
            [enc setBuffer:gate offset:0 atIndex:2];
            [enc setBuffer:Y offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
        }
    }

    // Diagnostic only. Preserve the inclusive stage totals while separately
    // measuring expansion into the shared BF16 scratch buffer.
    struct TimedStage {
        Impl& model;
        double& total;
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nil;

        id<MTLComputeCommandEncoder> begin() {
            cb = [model.queue commandBuffer];
            enc = mg_checked_compute(cb, "Metal profile");
            return enc;
        }
        void finish(bool dequant = false) {
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            model.record_cb_completed(cb);
            mg_require_completed(cb, "Metal profile command");
            if (cb.GPUEndTime > cb.GPUStartTime) {
                const double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                total += ms;
                if (dequant) {
                    model.prof.dequant_ms += ms;
                    ++model.prof.dequant_segments;
                }
            }
        }
        id<MTLComputeCommandEncoder> split(bool dequant) {
            finish(dequant);
            return begin();
        }
    };

    void encode_linear(id<MTLComputeCommandEncoder> enc, uint32_t M,
                       id<MTLBuffer> A, const MetalNvfp4Weight& W, id<MTLBuffer> C,
                       LinearCaller caller = LinearCaller::Other,
                       id<MTLBuffer> resident_bf16 = nil,
                       DeferredSplitK* defer_out = nullptr,
                       TimedStage* timer = nullptr, bool verify_rows = false, uint32_t cold_rows = 0,
                       bool allow_m8_norm = false) {
        const uint32_t plan_rows = cold_rows ? cold_rows : M;
        if (defer_out) *defer_out = {};
        const bool i4 = W.is_int4;
        const bool k_ok_q = !i4 || ((W.K & 255u) == 0u);
        id<MTLComputePipelineState> l_gemv1 = i4 ? int4_psos.p_gemv1 : p_gemv1;
        id<MTLComputePipelineState> l_gemvm = i4 ? int4_psos.p_gemvm[M <= 8u ? M : 0u] : p_gemvm[M <= 8u ? M : 0u];
        id<MTLComputePipelineState> l_linear_sg8 = i4 ? int4_psos.p_linear_sg8 : p_linear_sg8;
        id<MTLComputePipelineState> l_gemm32_splitk4 = i4 ? int4_psos.p_gemm32_splitk4 : p_gemm32_splitk4;
        id<MTLComputePipelineState> l_gemm32 = i4 ? int4_psos.p_gemm32 : p_gemm32;
        id<MTLComputePipelineState> l_gemm64 = i4 ? int4_psos.p_gemm64 : p_gemm64;
        id<MTLComputePipelineState> l_dequant_bf16 = i4 ? int4_psos.p_dequant_bf16 : p_dequant_bf16;
        id<MTLComputePipelineState> l_gemm16_splitk = i4 ? int4_psos.p_gemm16_splitk : p_gemm16_splitk;
        id<MTLComputePipelineState> l_gemm16 = i4 ? int4_psos.p_gemm16 : p_gemm16;
        id<MTLComputePipelineState> l_gemm = i4 ? int4_psos.p_gemm : p_gemm;
        MgNvfp4GemvParams gp{M, W.N, W.K, W.gscale};
        if (M == 1u) {
            record_pso_dispatch(l_gemv1, caller);
            if (trace_dispatch) record_linear_trace(caller, LinearPath::Gemv1, M);
#ifdef WARPGRID_MG_O_REPLAY
            if (caller == LinearCaller::TargetOProj) mg_o_dispatch(l_gemv1, 1u);
#endif
            [enc setComputePipelineState:l_gemv1];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:W.fp4 offset:0 atIndex:1];
            [enc setBuffer:W.sc offset:0 atIndex:2];
            [enc setBuffer:C offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((W.N + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M >= 2u && M <= linear_multi_m_max && M <= 8u && l_gemvm != nil) {
            // Two output channels per SIMD group. Preserve the original conditional
            // path for assistant projections, other weights and all other widths.
            uint32_t n_per_group = 4, threads = 128;
            if (M == 3 && i4 && int4_psos.p_three_row && W.N == 6656u) {
                const bool down = caller == LinearCaller::TargetMlpDn && W.K == 19968u;
                const bool out = int4_psos.three_row_o && caller == LinearCaller::TargetOProj && W.K == 4096u;
                if (down || out) {
                    l_gemvm = int4_psos.p_three_row;
                    n_per_group = 8;
                    if (verify_rows && (int4_psos.three_row_1sg & (down ? kMgThreeDown1Sg : kMgThreeO1Sg))) {
                        l_gemvm = int4_psos.p_three_row_1sg;
                        n_per_group = 2;
                        threads = 32;
                        if (down) ++light_int4_three_row_1sg_down_calls;
                        else ++light_int4_three_row_1sg_o_calls;
                    }
                    if (down) ++light_int4_three_row_down_calls;
                    else ++light_int4_three_row_o_calls;
                }
            }
            record_pso_dispatch(l_gemvm, caller);
            if (trace_dispatch) record_linear_trace(caller, LinearPath::MultiM, M);
#ifdef WARPGRID_MG_O_REPLAY
            if (caller == LinearCaller::TargetOProj) mg_o_dispatch(l_gemvm, 1u);
#endif
            [enc setComputePipelineState:l_gemvm];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:W.fp4 offset:0 atIndex:1];
            [enc setBuffer:W.sc offset:0 atIndex:2];
            [enc setBuffer:C offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((W.N + n_per_group - 1) / n_per_group, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        } else if (((verify_v2_min_m > 0u && M >= verify_v2_min_m) ||
                    (df2_fused_linear_enabled && caller == LinearCaller::Df2Draft && M >= 4u)) &&
                   M <= 16u && W.N > 0u && W.K > 0u &&
                   (W.K & 15u) == 0u && k_ok_q &&
                   ((M > 8u ? (i4 ? int4_psos.p_linear_v2_sg16 : p_linear_v2_sg16)
                            : (i4 ? int4_psos.p_linear_v2_sg8 : p_linear_v2_sg8)) != nil)) {
            const bool is_sg16 = (M > 8u);
            id<MTLComputePipelineState> pk_pso = i4 ? int4_prepack_psos.p_linear_v2_sg8 : prepack_psos.p_linear_v2_sg8;
            const bool use_pk = !is_sg16 &&
                                (prepack_eff == MgPrepackMode::Sg8_32x64 ||
                                 prepack_eff == MgPrepackMode::Sg8_32x64_Sc) &&
                                W.prepack_layout == prepack_eff && W.fp4_packed != nil && pk_pso != nil;
            id<MTLComputePipelineState> pso = is_sg16
                ? (i4 ? int4_psos.p_linear_v2_sg16 : p_linear_v2_sg16)
                : (use_pk ? pk_pso : (i4 ? int4_psos.p_linear_v2_sg8 : p_linear_v2_sg8));
            record_pso_dispatch(pso, caller);
            const uint32_t tg_n = (W.N + 31u) / 32u;
            uint32_t splits = mg_select_v2_linear_tg_splits(M, tg_n, W.K);
            const bool can_defer = (defer_out != nullptr && splitk_norm_fusion_enabled &&
                                    p_splitk_post_pre != nil && W.N > 0u &&
                                    (W.N & 3u) == 0u && W.N <= 8192u);
            if (splits > 1u && p_splitk_reduce == nil && !can_defer) splits = 1u;
            const uint32_t st = (M * W.N + 3u) & ~3u;
            if (splits > 1u) ensure_splitk_floats((size_t)splits * (size_t)st);
            light_linear_v2_calls++;
            id<MTLBuffer> w_buf = use_pk ? W.fp4_packed : W.fp4;
            if (use_pk) {
                light_prepack_linear_calls++;
                light_prepack_weight_bytes += (uint64_t)w_buf.length;
            }
            if (trace_dispatch) {
                LinearPath lp = is_sg16
                    ? (splits > 1u ? LinearPath::V2Sg16SplitK : LinearPath::V2Sg16)
                    : (splits > 1u ? LinearPath::V2Sg8SplitK : LinearPath::V2Sg8);
                record_linear_trace(caller, lp, M);
            }
            MgSg8LinearParams sp{M, W.N, W.K, W.gscale, splits, st};
#ifdef WARPGRID_MG_O_REPLAY
            if (caller == LinearCaller::TargetOProj) mg_o_dispatch(pso, splits);
#endif
            [enc setComputePipelineState:pso];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:w_buf offset:0 atIndex:1];
            [enc setBuffer:W.sc offset:0 atIndex:2];
            [enc setBuffer:C offset:0 atIndex:3];
            [enc setBuffer:(splits > 1u ? d_splitk_buf : C) offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(tg_n, 1, splits)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (splits > 1u) {
                if (can_defer && (st & 3u) == 0u) {
                    defer_out->deferred = true;
                    defer_out->num_splits = splits;
                    defer_out->split_stride = st;
                } else {
                    MgSplitKReduceParams rp{M * W.N, st, splits, 0u};
                    uint32_t n4 = (M * W.N + 3u) / 4u;
                    [enc setComputePipelineState:p_splitk_reduce];
                    [enc setBuffer:d_splitk_buf offset:0 atIndex:0];
                    [enc setBuffer:C offset:0 atIndex:1];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        } else if (sg8_mode != 0 && M >= 4u && M <= 8u && W.N > 0u && W.K > 0u &&
                   (W.K & 15u) == 0u && k_ok_q && l_linear_sg8 != nil) {
            const uint32_t tg_n = (W.N + 31u) / 32u;
            uint32_t splits = choose_sg8_splits(tg_n, W.K);
            const bool can_defer = (defer_out != nullptr && splitk_norm_fusion_enabled &&
                                    p_splitk_post_pre != nil && W.N > 0u &&
                                    (W.N & 3u) == 0u && W.N <= 8192u);
            if (splits > 1u && p_splitk_reduce == nil && !can_defer) splits = 1u;
            const uint32_t st = (M * W.N + 3u) & ~3u;
            if (splits > 1u) ensure_splitk_floats((size_t)splits * (size_t)st);
            light_linear_sg8_calls++;
            id<MTLComputePipelineState> pk_pso = i4 ? int4_prepack_psos.p_linear_sg8 : prepack_psos.p_linear_sg8;
            const bool use_pk = (prepack_eff == MgPrepackMode::Sg8_32x64 ||
                                 prepack_eff == MgPrepackMode::Sg8_32x64_Sc) &&
                                W.prepack_layout == prepack_eff && W.fp4_packed != nil && pk_pso != nil;
            bool fixed_m8 = false;
            if (i4 && mg_eight_row_verify(verify_rows, M, cold_rows, use_pk) && W.N == 6656u) {
                if (caller == LinearCaller::TargetMlpDn && W.K == 19968u && splits == 8u && int4_psos.p_down8) {
                    l_linear_sg8 = int4_psos.p_down8;
                    fixed_m8 = true;
                    if (trace_dispatch) fprintf(stderr, "[mg-eight-dispatch] down\n");
                }
                if (caller == LinearCaller::TargetOProj && W.K == 4096u && splits == 4u && int4_psos.p_o8) {
                    l_linear_sg8 = int4_psos.p_o8;
                    fixed_m8 = true;
                    if (trace_dispatch) fprintf(stderr, "[mg-eight-dispatch] o\n");
                }
            }
            record_pso_dispatch((use_pk ? pk_pso : l_linear_sg8), caller);
            id<MTLBuffer> w_buf = use_pk ? W.fp4_packed : W.fp4;
            if (use_pk) {
                light_prepack_linear_calls++;
                light_prepack_weight_bytes += (uint64_t)w_buf.length;
            }
            if (trace_dispatch) {
                record_linear_trace(caller, splits > 1u ? LinearPath::Sg8SplitK : LinearPath::Sg8, M);
            }
            MgSg8LinearParams sp{M, W.N, W.K, W.gscale, splits, st};
#ifdef WARPGRID_MG_O_REPLAY
            if (caller == LinearCaller::TargetOProj) mg_o_dispatch((use_pk ? pk_pso : l_linear_sg8), splits);
#endif
            [enc setComputePipelineState:(use_pk ? pk_pso : l_linear_sg8)];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:w_buf offset:0 atIndex:1];
            [enc setBuffer:W.sc offset:0 atIndex:2];
            [enc setBuffer:C offset:0 atIndex:3];
            [enc setBuffer:(splits > 1u ? d_splitk_buf : C) offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(tg_n, 1, splits)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (splits > 1u) {
                if (can_defer && (st & 3u) == 0u) {
                    defer_out->deferred = true;
                    defer_out->num_splits = splits;
                    defer_out->split_stride = st;
                } else if (allow_m8_norm && fixed_m8 && defer_out && C == d_sub_out && st == 53248u) {
                    [enc setComputePipelineState:(splits == 4u ? int4_psos.p_reduce4_m8 : int4_psos.p_reduce8_m8)];
                    [enc setBuffer:d_splitk_buf offset:0 atIndex:0];
                    [enc setBuffer:C offset:0 atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(104, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    defer_out->preload_m8 = true;
                    if (trace_dispatch) fprintf(stderr, "[mg-eight-norm] reduce=%u\n", splits);
                } else {
                    MgSplitKReduceParams rp{M * W.N, st, splits, 0u};
                    uint32_t n4 = (M * W.N + 3u) / 4u;
                    [enc setComputePipelineState:p_splitk_reduce];
                    [enc setBuffer:d_splitk_buf offset:0 atIndex:0];
                    [enc setBuffer:C offset:0 atIndex:1];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        } else if (prefill_gemm_mode != 0 && metal4_lib && plan_rows >= kPrefillMpp32Min && plan_rows <= kPrefillMpp32Max &&
                   W.N > 0u && W.K > 0u && (W.K & 63u) == 0u && k_ok_q && l_gemm32 != nil) {
            if (M <= kPrefillMpp32SplitkMax && W.K >= 16384u && W.N <= 8192u &&
                (((size_t)M * (size_t)W.N) & 3u) == 0u &&
                l_gemm32_splitk4 != nil && p_splitk4_reduce != nil) {
                record_pso_dispatch(l_gemm32_splitk4, caller);
                if (trace_dispatch) record_linear_trace(caller, LinearPath::Mpp32SplitK, M);
                ensure_splitk_floats(4u * (size_t)M * (size_t)W.N);
                [enc setComputePipelineState:l_gemm32_splitk4];
                [enc setBuffer:A offset:0 atIndex:0];
                [enc setBuffer:W.fp4 offset:0 atIndex:1];
                [enc setBuffer:W.sc offset:0 atIndex:2];
                [enc setBuffer:d_splitk_buf offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((W.N + 63u) / 64u, (M + 31u) / 32u, 4u)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                MgSwigluParams rp{M * W.N};
                uint32_t n4 = (M * W.N + 3u) / 4u;
                [enc setComputePipelineState:p_splitk4_reduce];
                [enc setBuffer:d_splitk_buf offset:0 atIndex:0];
                [enc setBuffer:C offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                record_pso_dispatch(l_gemm32, caller);
                if (trace_dispatch) record_linear_trace(caller, LinearPath::Mpp32, M);
                [enc setComputePipelineState:l_gemm32];
                [enc setBuffer:A offset:0 atIndex:0];
                [enc setBuffer:W.fp4 offset:0 atIndex:1];
                [enc setBuffer:W.sc offset:0 atIndex:2];
                [enc setBuffer:C offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((W.N + 63u) / 64u, (M + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else if (prefill_gemm_mode != 0 && metal4_lib && plan_rows > kPrefillMpp32Max &&
                   (plan_rows <= kPrefillMpp64Max || (w9_direct && i4 && M <= 2048u && !resident_bf16_active)) &&
                   W.N > 0u && W.K > 0u && (W.K & 63u) == 0u && k_ok_q && l_gemm64 != nil) {
            if (M > kPrefillMpp64Max) ++w9_direct_calls;
            record_pso_dispatch(l_gemm64, caller);
            if (trace_dispatch) record_linear_trace(caller, LinearPath::Mpp64, M);
            [enc setComputePipelineState:l_gemm64];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:W.fp4 offset:0 atIndex:1];
            [enc setBuffer:W.sc offset:0 atIndex:2];
            [enc setBuffer:C offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((W.N + 63u) / 64u, (M + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (prefill_gemm_mode != 0 && metal4_lib && plan_rows >= kPrefillDeqMin &&
                   W.N > 0u && W.K > 0u && (W.K & 15u) == 0u && k_ok_q && has_e5_bf16_gemm(i4)) {
            const size_t need_bytes = (size_t)W.N * (size_t)W.K * 2u;
            if (resident_bf16_active &&
                (caller == LinearCaller::TargetMlpDn || caller == LinearCaller::TargetOProj) &&
                resident_bf16 != nil && resident_bf16.length >= need_bytes) {
                if (trace_dispatch) record_linear_trace(caller, LinearPath::DeqBf16Sg8Adapt, M);
                encode_bf16_gemm_adaptive(enc, A, resident_bf16, C, M, W.N, W.K);
            } else {
                if (trace_dispatch) {
                    record_linear_trace(caller, LinearPath::DeqBf16Sg8Adapt, M);
                    dequant_calls++;
                    if (caller == LinearCaller::TargetMlpDn) dequant_ffn_calls++;
                    else dequant_other_calls++;
                }
                if (i4 && (W.K & 255u) == 0u && int4_psos.p_dequant_flat != nil) {
                    l_dequant_bf16 = int4_psos.p_dequant_flat;
                    w9_flat_calls += 1u;
                }
                record_pso_dispatch(l_dequant_bf16, caller);
                ensure_w_deq_bytes(need_bytes);
                const uint64_t nblks = (uint64_t)W.N * (uint64_t)(W.K >> 4u);
                [enc setComputePipelineState:l_dequant_bf16];
                [enc setBuffer:W.fp4 offset:0 atIndex:0];
                [enc setBuffer:W.sc offset:0 atIndex:1];
                [enc setBuffer:d_w_deq offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((nblks + 255ull) / 256ull), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (timer) enc = timer->split(true);
                if (caller != LinearCaller::TargetMlpDn || mlp_panels == MgMlpPanels::Off ||
                    !encode_mlp_panel(enc, MgMlpPanelOp::Down, i4, M, W.N, W.K, A, d_w_deq, C))
                    encode_bf16_gemm_adaptive(enc, A, d_w_deq, C, M, W.N, W.K);
            }
        } else if (M <= 32u && l_gemm16 != nil) {
            if (W.K >= 16384u && W.N <= 8192u && l_gemm16_splitk != nil && p_splitk4_reduce != nil) {
                record_pso_dispatch(l_gemm16_splitk, caller);
                if (trace_dispatch) record_linear_trace(caller, LinearPath::Mpp16SplitK, M);
                const size_t need = 4u * (size_t)M * (size_t)W.N * sizeof(float);
                if (need > d_splitk_cap) {
                    d_splitk_buf = alloc_private(need);
                    d_splitk_cap = need;
                }
                [enc setComputePipelineState:l_gemm16_splitk];
                [enc setBuffer:A offset:0 atIndex:0];
                [enc setBuffer:W.fp4 offset:0 atIndex:1];
                [enc setBuffer:W.sc offset:0 atIndex:2];
                [enc setBuffer:d_splitk_buf offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((W.N + 31u) / 32u, (M + 15u) / 16u, 4u)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                MgSwigluParams rp{M * W.N};
                uint32_t n4 = (M * W.N + 3u) / 4u;
                [enc setComputePipelineState:p_splitk4_reduce];
                [enc setBuffer:d_splitk_buf offset:0 atIndex:0];
                [enc setBuffer:C offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                record_pso_dispatch(l_gemm16, caller);
                if (trace_dispatch) record_linear_trace(caller, LinearPath::Mpp16, M);
                [enc setComputePipelineState:l_gemm16];
                [enc setBuffer:A offset:0 atIndex:0];
                [enc setBuffer:W.fp4 offset:0 atIndex:1];
                [enc setBuffer:W.sc offset:0 atIndex:2];
                [enc setBuffer:C offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((W.N + 31u) / 32u, (M + 15u) / 16u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else if (M < 96u) {
            record_pso_dispatch(l_gemm32, caller);
            if (trace_dispatch) record_linear_trace(caller, LinearPath::Mpp32, M);
            [enc setComputePipelineState:l_gemm32];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:W.fp4 offset:0 atIndex:1];
            [enc setBuffer:W.sc offset:0 atIndex:2];
            [enc setBuffer:C offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((W.N + 63u) / 64u, (M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M >= 256u && l_dequant_bf16 != nil && p_bf16_gemm128 != nil) {
            record_pso_dispatch(l_dequant_bf16, caller);
            if (trace_dispatch) {
                record_linear_trace(caller, LinearPath::DeqBf16Mpp128, M);
                dequant_calls++;
                if (caller == LinearCaller::TargetMlpDn) dequant_ffn_calls++;
                else dequant_other_calls++;
            }
            const size_t need = (size_t)W.N * (size_t)W.K * 2u;
            if (need > d_w_deq_cap) {
                d_w_deq = alloc_private(need);
                d_w_deq_cap = need;
            }
            const uint32_t nblks = W.N * (W.K >> 4u);
            [enc setComputePipelineState:l_dequant_bf16];
            [enc setBuffer:W.fp4 offset:0 atIndex:0];
            [enc setBuffer:W.sc offset:0 atIndex:1];
            [enc setBuffer:d_w_deq offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((nblks + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_bf16_gemm128];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:d_w_deq offset:0 atIndex:1];
            [enc setBuffer:C offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((W.N + 63u) / 64u, (M + 127u) / 128u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            record_pso_dispatch(l_gemm, caller);
            if (trace_dispatch) record_linear_trace(caller, LinearPath::Mpp128, M);
            [enc setComputePipelineState:l_gemm];
            [enc setBuffer:A offset:0 atIndex:0];
            [enc setBuffer:W.fp4 offset:0 atIndex:1];
            [enc setBuffer:W.sc offset:0 atIndex:2];
            [enc setBuffer:C offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((W.N + 63u) / 64u, (M + 127u) / 128u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_qkvg(id<MTLComputeCommandEncoder> enc, uint32_t M,
                     const MetalLayerWeights& lw, uint32_t Qdim, uint32_t KVdim, uint32_t D,
                     TimedStage* timer = nullptr, bool verify_rows = false, uint32_t cold_rows = 0) {
        const uint32_t plan_rows = cold_rows ? cold_rows : M;
        const bool i4 = lw.q_proj.is_int4;
        const bool same_fmt = (lw.k_proj.is_int4 == i4 && lw.v_proj.is_int4 == i4 && lw.gate_proj.is_int4 == i4);
        const bool k_ok_q = same_fmt && (!i4 || ((D & 255u) == 0u));
        if (!k_ok_q) {
            encode_linear(enc, M, d_norm, lw.q_proj, d_q);
            encode_linear(enc, M, d_norm, lw.k_proj, d_k);
            encode_linear(enc, M, d_norm, lw.v_proj, d_v);
            encode_linear(enc, M, d_norm, lw.gate_proj, d_gate);
            return;
        }
        id<MTLComputePipelineState> l_qkvg1 = i4 ? int4_psos.p_qkvg1 : p_qkvg1;
        id<MTLComputePipelineState> l_qkvgm = i4 ? int4_psos.p_qkvgm[M <= 8u ? M : 0u] : p_qkvgm[M <= 8u ? M : 0u];
        id<MTLComputePipelineState> l_qkvg_sg8 = i4 ? int4_psos.p_qkvg_sg8 : p_qkvg_sg8;
        id<MTLComputePipelineState> l_qkvg32 = i4 ? int4_psos.p_qkvg32 : p_qkvg32;
        id<MTLComputePipelineState> l_qkvg64 = i4 ? int4_psos.p_qkvg64 : p_qkvg64;
        id<MTLComputePipelineState> l_dequant_qkvg = i4 ? int4_psos.p_dequant_qkvg : p_dequant_qkvg;
        id<MTLComputePipelineState> l_qkvg16 = i4 ? int4_psos.p_qkvg16 : p_qkvg16;
        const uint32_t multi_m_lim = std::clamp<uint32_t>(linear_multi_m_max, 3u, 8u);
        if (M <= multi_m_lim) {
            const uint32_t groups = verify_rows && i4 && int4_psos.p_three_qkvg
                ? mg_three_row_qkvg_groups(M, D, Qdim, KVdim) : 0u;
            if (groups) {
                l_qkvgm = int4_psos.p_three_qkvg;
                ++light_int4_three_row_qkvg_calls;
            }
            record_pso_dispatch((M == 1u ? l_qkvg1 : l_qkvgm), LinearCaller::Other);
            MgNvfp4QkvgParams qp{
                M, D, Qdim, KVdim, KVdim, Qdim,
                lw.q_proj.gscale, lw.k_proj.gscale, lw.v_proj.gscale, lw.gate_proj.gscale
            };
            uint32_t total_N = Qdim + KVdim + KVdim + Qdim;
            [enc setComputePipelineState:(M == 1u ? l_qkvg1 : l_qkvgm)];
            [enc setBuffer:d_norm offset:0 atIndex:0];
            [enc setBuffer:lw.q_proj.fp4 offset:0 atIndex:1];
            [enc setBuffer:lw.q_proj.sc offset:0 atIndex:2];
            [enc setBuffer:d_q offset:0 atIndex:3];
            [enc setBuffer:lw.k_proj.fp4 offset:0 atIndex:4];
            [enc setBuffer:lw.k_proj.sc offset:0 atIndex:5];
            [enc setBuffer:d_k offset:0 atIndex:6];
            [enc setBuffer:lw.v_proj.fp4 offset:0 atIndex:7];
            [enc setBuffer:lw.v_proj.sc offset:0 atIndex:8];
            [enc setBuffer:d_v offset:0 atIndex:9];
            [enc setBuffer:lw.gate_proj.fp4 offset:0 atIndex:10];
            [enc setBuffer:lw.gate_proj.sc offset:0 atIndex:11];
            [enc setBuffer:d_gate offset:0 atIndex:12];
            [enc setBytes:&qp length:sizeof(qp) atIndex:13];
            const uint32_t tg_x = groups ? groups : (M == 1u) ? ((total_N + 7u) / 8u) : ((total_N + 3u) / 4u);
            [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (try_encode_qkvg_v2(enc, M, d_norm, lw.q_proj, lw.k_proj, lw.v_proj, lw.gate_proj,
                                      d_q, d_k, d_v, d_gate, D, false)) {
            return;
        } else if (sg8_mode != 0 && M <= 8u && D > 0u && (D & 15u) == 0u &&
                   (Qdim + KVdim) > 0u && l_qkvg_sg8 != nil) {
            const uint32_t tq = (Qdim + 31u) / 32u;
            const uint32_t tk = (KVdim + 31u) / 32u;
            const uint32_t tg_total = tq + tk + tk + tq;
            uint32_t splits = choose_sg8_splits(tg_total, D);
            if (splits > 1u && p_splitk_reduce == nil &&
                !(qkvg_fused_reduce_enabled && p_qkvg_splitk_reduce != nil)) {
                splits = 1u;
            }
            const uint32_t stq = (M * Qdim + 3u) & ~3u;
            const uint32_t stk = (M * KVdim + 3u) & ~3u;
            const uint32_t off_q = 0u;
            const uint32_t off_k = splits * stq;
            const uint32_t off_v = off_k + splits * stk;
            const uint32_t off_g = off_v + splits * stk;
            if (splits > 1u) ensure_splitk_floats((size_t)off_g + (size_t)splits * (size_t)stq);
            light_qkvg_sg8_calls++;
            id<MTLComputePipelineState> pk_pso = i4 ? int4_prepack_psos.p_qkvg_sg8 : prepack_psos.p_qkvg_sg8;
            const bool use_pk = (prepack_eff == MgPrepackMode::Sg8_32x64 ||
                                 prepack_eff == MgPrepackMode::Sg8_32x64_Sc) &&
                                pk_pso != nil &&
                                lw.q_proj.prepack_layout == prepack_eff && lw.q_proj.fp4_packed != nil &&
                                lw.k_proj.prepack_layout == prepack_eff && lw.k_proj.fp4_packed != nil &&
                                lw.v_proj.prepack_layout == prepack_eff && lw.v_proj.fp4_packed != nil &&
                                lw.gate_proj.prepack_layout == prepack_eff && lw.gate_proj.fp4_packed != nil;
            if (i4 && mg_eight_row_verify(verify_rows, M, cold_rows, use_pk) && D == 6656u &&
                Qdim == 4096u && KVdim == 256u && splits == 4u && int4_psos.p_qkvg8) {
                l_qkvg_sg8 = int4_psos.p_qkvg8;
                if (trace_dispatch) fprintf(stderr, "[mg-eight-dispatch] qkvg\n");
            }
            record_pso_dispatch((use_pk ? pk_pso : l_qkvg_sg8), LinearCaller::Other);
            id<MTLBuffer> fq = use_pk ? lw.q_proj.fp4_packed : lw.q_proj.fp4;
            id<MTLBuffer> fk = use_pk ? lw.k_proj.fp4_packed : lw.k_proj.fp4;
            id<MTLBuffer> fv = use_pk ? lw.v_proj.fp4_packed : lw.v_proj.fp4;
            id<MTLBuffer> fg = use_pk ? lw.gate_proj.fp4_packed : lw.gate_proj.fp4;
            if (use_pk) {
                light_prepack_qkvg_calls++;
                light_prepack_weight_bytes += (uint64_t)fq.length + (uint64_t)fk.length +
                                              (uint64_t)fv.length + (uint64_t)fg.length;
            }
            if (trace_dispatch) qkvg_sg8_calls++;
            MgSg8QkvgParams qp{
                M, D, Qdim, KVdim, KVdim, Qdim,
                lw.q_proj.gscale, lw.k_proj.gscale, lw.v_proj.gscale, lw.gate_proj.gscale,
                splits, 0u, stq, stk, stk, stq, off_q, off_k, off_v, off_g
            };
            [enc setComputePipelineState:(use_pk ? pk_pso : l_qkvg_sg8)];
            [enc setBuffer:d_norm offset:0 atIndex:0];
            [enc setBuffer:fq offset:0 atIndex:1];
            [enc setBuffer:lw.q_proj.sc offset:0 atIndex:2];
            [enc setBuffer:fk offset:0 atIndex:3];
            [enc setBuffer:lw.k_proj.sc offset:0 atIndex:4];
            [enc setBuffer:fv offset:0 atIndex:5];
            [enc setBuffer:lw.v_proj.sc offset:0 atIndex:6];
            [enc setBuffer:fg offset:0 atIndex:7];
            [enc setBuffer:lw.gate_proj.sc offset:0 atIndex:8];
            [enc setBuffer:d_q offset:0 atIndex:9];
            [enc setBuffer:d_k offset:0 atIndex:10];
            [enc setBuffer:d_v offset:0 atIndex:11];
            [enc setBuffer:d_gate offset:0 atIndex:12];
            [enc setBuffer:(splits > 1u ? d_splitk_buf : d_q) offset:0 atIndex:13];
            [enc setBytes:&qp length:sizeof(qp) atIndex:14];
            [enc dispatchThreadgroups:MTLSizeMake(tg_total, 1, splits)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (splits > 1u) {
                if (qkvg_fused_reduce_enabled && p_qkvg_splitk_reduce != nil) {
                    const uint32_t nq4 = (M * Qdim + 3u) >> 2u;
                    const uint32_t nk4 = (M * KVdim + 3u) >> 2u;
                    const uint32_t total_n4 = nq4 + nk4 + nk4 + nq4;
                    [enc setComputePipelineState:p_qkvg_splitk_reduce];
                    [enc setBuffer:d_splitk_buf offset:0 atIndex:0];
                    [enc setBuffer:d_q offset:0 atIndex:1];
                    [enc setBuffer:d_k offset:0 atIndex:2];
                    [enc setBuffer:d_v offset:0 atIndex:3];
                    [enc setBuffer:d_gate offset:0 atIndex:4];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((total_n4 + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    light_qkvg_fused_reduce_calls++;
                    if (in_decode_phase) light_qkvg_fused_reduce_decode_calls++;
                } else {
                    auto encode_red = [&](id<MTLBuffer> dst, uint32_t n_elems, uint32_t stride, uint32_t base_off) {
                        MgSplitKReduceParams rp{n_elems, stride, splits, base_off};
                        uint32_t n4 = (n_elems + 3u) / 4u;
                        [enc setComputePipelineState:p_splitk_reduce];
                        [enc setBuffer:d_splitk_buf offset:0 atIndex:0];
                        [enc setBuffer:dst offset:0 atIndex:1];
                        [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    };
                    encode_red(d_q, M * Qdim, stq, off_q);
                    encode_red(d_k, M * KVdim, stk, off_k);
                    encode_red(d_v, M * KVdim, stk, off_v);
                    encode_red(d_gate, M * Qdim, stq, off_g);
                }
            }
        } else if (prefill_gemm_mode != 0 && metal4_lib && plan_rows >= kPrefillMpp32Min && plan_rows <= kPrefillMpp32Max &&
                   D > 0u && Qdim > 0u && KVdim > 0u && (D & 63u) == 0u && l_qkvg32 != nil) {
            record_pso_dispatch(l_qkvg32, LinearCaller::Other);
            if (trace_dispatch) qkvg_mpp32_calls++;
            MgNvfp4QkvgParams qp{
                M, D, Qdim, KVdim, KVdim, Qdim,
                lw.q_proj.gscale, lw.k_proj.gscale, lw.v_proj.gscale, lw.gate_proj.gscale
            };
            uint32_t tgx = (Qdim + 63u) / 64u + (KVdim + 63u) / 64u +
                           (KVdim + 63u) / 64u + (Qdim + 63u) / 64u;
            [enc setComputePipelineState:l_qkvg32];
            [enc setBuffer:d_norm offset:0 atIndex:0];
            [enc setBuffer:lw.q_proj.fp4 offset:0 atIndex:1];
            [enc setBuffer:lw.q_proj.sc offset:0 atIndex:2];
            [enc setBuffer:lw.k_proj.fp4 offset:0 atIndex:3];
            [enc setBuffer:lw.k_proj.sc offset:0 atIndex:4];
            [enc setBuffer:lw.v_proj.fp4 offset:0 atIndex:5];
            [enc setBuffer:lw.v_proj.sc offset:0 atIndex:6];
            [enc setBuffer:lw.gate_proj.fp4 offset:0 atIndex:7];
            [enc setBuffer:lw.gate_proj.sc offset:0 atIndex:8];
            [enc setBuffer:d_q offset:0 atIndex:9];
            [enc setBuffer:d_k offset:0 atIndex:10];
            [enc setBuffer:d_v offset:0 atIndex:11];
            [enc setBuffer:d_gate offset:0 atIndex:12];
            [enc setBytes:&qp length:sizeof(qp) atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(tgx, (M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (prefill_gemm_mode != 0 && metal4_lib && plan_rows > kPrefillMpp32Max &&
                   (plan_rows <= kPrefillMpp64Max || (w9_direct && i4 && M <= 2048u && !resident_bf16_active)) &&
                   D > 0u && Qdim > 0u && KVdim > 0u && (D & 63u) == 0u && l_qkvg64 != nil) {
            if (M > kPrefillMpp64Max) ++w9_direct_calls;
            record_pso_dispatch(l_qkvg64, LinearCaller::Other);
            if (trace_dispatch) qkvg_mpp64_calls++;
            MgNvfp4QkvgParams qp{
                M, D, Qdim, KVdim, KVdim, Qdim,
                lw.q_proj.gscale, lw.k_proj.gscale, lw.v_proj.gscale, lw.gate_proj.gscale
            };
            uint32_t tgx = (Qdim + 63u) / 64u + (KVdim + 63u) / 64u +
                           (KVdim + 63u) / 64u + (Qdim + 63u) / 64u;
            [enc setComputePipelineState:l_qkvg64];
            [enc setBuffer:d_norm offset:0 atIndex:0];
            [enc setBuffer:lw.q_proj.fp4 offset:0 atIndex:1];
            [enc setBuffer:lw.q_proj.sc offset:0 atIndex:2];
            [enc setBuffer:lw.k_proj.fp4 offset:0 atIndex:3];
            [enc setBuffer:lw.k_proj.sc offset:0 atIndex:4];
            [enc setBuffer:lw.v_proj.fp4 offset:0 atIndex:5];
            [enc setBuffer:lw.v_proj.sc offset:0 atIndex:6];
            [enc setBuffer:lw.gate_proj.fp4 offset:0 atIndex:7];
            [enc setBuffer:lw.gate_proj.sc offset:0 atIndex:8];
            [enc setBuffer:d_q offset:0 atIndex:9];
            [enc setBuffer:d_k offset:0 atIndex:10];
            [enc setBuffer:d_v offset:0 atIndex:11];
            [enc setBuffer:d_gate offset:0 atIndex:12];
            [enc setBytes:&qp length:sizeof(qp) atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(tgx, (M + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (prefill_gemm_mode != 0 && metal4_lib && plan_rows >= kPrefillDeqMin &&
                   D > 0u && Qdim > 0u && KVdim > 0u && (D & 15u) == 0u && has_e5_bf16_qkvg(i4)) {
            const uint64_t total_n = (uint64_t)Qdim + (uint64_t)KVdim + (uint64_t)KVdim + (uint64_t)Qdim;
            const size_t qkvg_bytes = (size_t)(total_n * (uint64_t)D * 2ull);
            if (resident_bf16_active && lw.qkvg_bf16 != nil && lw.qkvg_bf16.length >= qkvg_bytes) {
                if (trace_dispatch) qkvg_deq_sg8_calls++;
                encode_bf16_qkvg_adaptive(enc, M, Qdim, KVdim, D, lw, lw.qkvg_bf16);
            } else {
                if (trace_dispatch) {
                    qkvg_deq_sg8_calls++;
                    dequant_calls++;
                    dequant_qkvg_calls++;
                }
                record_pso_dispatch(l_dequant_qkvg, LinearCaller::Other);
                ensure_w_deq_bytes(qkvg_bytes);
                const uint64_t nblks = total_n * (uint64_t)(D >> 4u);
                MgBf16QkvgParams qp{
                    M, D, Qdim, KVdim, KVdim, Qdim, 0u, 0u,
                    lw.q_proj.gscale, lw.k_proj.gscale, lw.v_proj.gscale, lw.gate_proj.gscale
                };
                [enc setComputePipelineState:l_dequant_qkvg];
                [enc setBuffer:lw.q_proj.fp4 offset:0 atIndex:0];
                [enc setBuffer:lw.q_proj.sc offset:0 atIndex:1];
                [enc setBuffer:lw.k_proj.fp4 offset:0 atIndex:2];
                [enc setBuffer:lw.k_proj.sc offset:0 atIndex:3];
                [enc setBuffer:lw.v_proj.fp4 offset:0 atIndex:4];
                [enc setBuffer:lw.v_proj.sc offset:0 atIndex:5];
                [enc setBuffer:lw.gate_proj.fp4 offset:0 atIndex:6];
                [enc setBuffer:lw.gate_proj.sc offset:0 atIndex:7];
                [enc setBuffer:d_w_deq offset:0 atIndex:8];
                [enc setBytes:&qp length:sizeof(qp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((nblks + 255ull) / 256ull), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (timer) enc = timer->split(true);
                encode_bf16_qkvg_adaptive(enc, M, Qdim, KVdim, D, lw, d_w_deq);
            }
        } else if (M <= 32u && l_qkvg16 != nil) {
            record_pso_dispatch(l_qkvg16, LinearCaller::Other);
            MgNvfp4QkvgParams qp{
                M, D, Qdim, KVdim, KVdim, Qdim,
                lw.q_proj.gscale, lw.k_proj.gscale, lw.v_proj.gscale, lw.gate_proj.gscale
            };
            uint32_t total_N = Qdim + KVdim + KVdim + Qdim;
            [enc setComputePipelineState:l_qkvg16];
            [enc setBuffer:d_norm offset:0 atIndex:0];
            [enc setBuffer:lw.q_proj.fp4 offset:0 atIndex:1];
            [enc setBuffer:lw.q_proj.sc offset:0 atIndex:2];
            [enc setBuffer:lw.k_proj.fp4 offset:0 atIndex:3];
            [enc setBuffer:lw.k_proj.sc offset:0 atIndex:4];
            [enc setBuffer:lw.v_proj.fp4 offset:0 atIndex:5];
            [enc setBuffer:lw.v_proj.sc offset:0 atIndex:6];
            [enc setBuffer:lw.gate_proj.fp4 offset:0 atIndex:7];
            [enc setBuffer:lw.gate_proj.sc offset:0 atIndex:8];
            [enc setBuffer:d_q offset:0 atIndex:9];
            [enc setBuffer:d_k offset:0 atIndex:10];
            [enc setBuffer:d_v offset:0 atIndex:11];
            [enc setBuffer:d_gate offset:0 atIndex:12];
            [enc setBytes:&qp length:sizeof(qp) atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake((total_N + 31u) / 32u, (M + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            encode_linear(enc, M, d_norm, lw.q_proj, d_q);
            encode_linear(enc, M, d_norm, lw.k_proj, d_k);
            encode_linear(enc, M, d_norm, lw.v_proj, d_v);
            encode_linear(enc, M, d_norm, lw.gate_proj, d_gate);
        }
    }

    id<MTLComputePipelineState> gate_up_sg8_pso_for(MgGateUpSg8Mode m, bool is_int4 = false) const {
        if (is_int4) {
            switch (m) {
                case MgGateUpSg8Mode::OnePlane: return int4_psos.p_gate_up_sg8;
                case MgGateUpSg8Mode::TwoPlane: return int4_psos.p_gate_up_sg8_2p;
                case MgGateUpSg8Mode::K128: return int4_psos.p_gate_up_sg8_k128;
                case MgGateUpSg8Mode::Dbuf: return int4_psos.p_gate_up_sg8_dbuf;
                case MgGateUpSg8Mode::SgLocal: return int4_psos.p_gate_up_sg8_sglocal;
                case MgGateUpSg8Mode::EightSg: return int4_psos.p_gate_up_sg8_8sg;
                default: return nil;
            }
        }
        switch (m) {
            case MgGateUpSg8Mode::OnePlane: return p_gate_up_sg8;
            case MgGateUpSg8Mode::TwoPlane: return p_gate_up_sg8_2p;
            case MgGateUpSg8Mode::K128: return p_gate_up_sg8_k128;
            case MgGateUpSg8Mode::Dbuf: return p_gate_up_sg8_dbuf;
            case MgGateUpSg8Mode::SgLocal: return p_gate_up_sg8_sglocal;
            case MgGateUpSg8Mode::EightSg: return p_gate_up_sg8_8sg;
            default: return nil;
        }
    }

    MgGateUpSg8Mode resolve_gate_up_sg8_variant(bool is_int4 = false) const {
        if (sg8_mode == 0 || gate_up_sg8_mode == MgGateUpSg8Mode::Off) {
            return MgGateUpSg8Mode::Off;
        }
        MgGateUpSg8Mode want = (gate_up_sg8_mode == MgGateUpSg8Mode::Auto)
            ? MgGateUpSg8Mode::OnePlane
            : gate_up_sg8_mode;
        if (gate_up_sg8_pso_for(want, is_int4) != nil) return want;
        id<MTLComputePipelineState> fallback = is_int4 ? int4_psos.p_gate_up_sg8 : p_gate_up_sg8;
        if (fallback != nil) return MgGateUpSg8Mode::OnePlane;
        return MgGateUpSg8Mode::Off;
    }

    void encode_gate_up(id<MTLComputeCommandEncoder> enc, uint32_t M,
                        const MetalLayerWeights& lw, uint32_t I, uint32_t D,
                        TimedStage* timer = nullptr, uint32_t cold_rows = 0, bool verify_rows = false) {
        const uint32_t plan_rows = cold_rows ? cold_rows : M;
        const bool i4 = lw.mlp_gate_proj.is_int4;
        const bool k_ok_q = (lw.mlp_up_proj.is_int4 == i4) && (!i4 || ((D & 255u) == 0u));
        if (!k_ok_q) {
            encode_linear(enc, M, d_norm, lw.mlp_gate_proj, d_mlp_gate);
            encode_linear(enc, M, d_norm, lw.mlp_up_proj, d_mlp_up);
            MgSwigluParams sp{M * I};
            [enc setComputePipelineState:p_swiglu];
            [enc setBuffer:d_mlp_gate offset:0 atIndex:0];
            [enc setBuffer:d_mlp_up offset:0 atIndex:1];
            [enc setBuffer:d_mlp_act offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            uint32_t n4 = (M * I + 3u) / 4u;
            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        id<MTLComputePipelineState> l_gu1 = i4 ? int4_psos.p_gu1 : p_gu1;
        id<MTLComputePipelineState> l_gum = i4 ? int4_psos.p_gum[M <= 8u ? M : 0u] : p_gum[M <= 8u ? M : 0u];
        id<MTLComputePipelineState> l_gate_up32 = i4 ? int4_psos.p_gate_up32 : p_gate_up32;
        id<MTLComputePipelineState> l_gate_up64 = i4 ? int4_psos.p_gate_up64 : p_gate_up64;
        id<MTLComputePipelineState> l_dequant_bf16 = i4 ? int4_psos.p_dequant_bf16 : p_dequant_bf16;
        id<MTLComputePipelineState> l_gate_up16 = i4 ? int4_psos.p_gate_up16 : p_gate_up16;
        const uint32_t multi_m_lim = std::clamp<uint32_t>(linear_multi_m_max, 3u, 8u);
        if (M <= multi_m_lim) {
            record_pso_dispatch((M == 1u ? l_gu1 : l_gum), LinearCaller::Other);
            MgNvfp4GateUpParams gup{M, I, D, lw.mlp_gate_proj.gscale, lw.mlp_up_proj.gscale};
            [enc setComputePipelineState:(M == 1u ? l_gu1 : l_gum)];
            [enc setBuffer:d_norm offset:0 atIndex:0];
            [enc setBuffer:lw.mlp_gate_proj.fp4 offset:0 atIndex:1];
            [enc setBuffer:lw.mlp_gate_proj.sc offset:0 atIndex:2];
            [enc setBuffer:lw.mlp_up_proj.fp4 offset:0 atIndex:3];
            [enc setBuffer:lw.mlp_up_proj.sc offset:0 atIndex:4];
            [enc setBuffer:d_mlp_act offset:0 atIndex:5];
            [enc setBytes:&gup length:sizeof(gup) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((I + 3u) / 4u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (const MgGateUpSg8Mode sg8_var = resolve_gate_up_sg8_variant(i4);
                   sg8_var != MgGateUpSg8Mode::Off && M <= 8u && I > 0u && D > 0u && (D & 15u) == 0u) {
            id<MTLComputePipelineState> pso = gate_up_sg8_pso_for(sg8_var, i4);
            id<MTLBuffer> bind_wg_fp4 = lw.mlp_gate_proj.fp4;
            id<MTLBuffer> bind_wu_fp4 = lw.mlp_up_proj.fp4;
            bool use_pk = false;
            uint64_t pk_bytes = 0u;
            if (sg8_var == MgGateUpSg8Mode::TwoPlane) {
                resolve_gate_up_prepack_bind(lw.mlp_gate_proj, lw.mlp_up_proj,
                                             lw.gate_up_pair_packed, lw.gate_up_pair_layout, false,
                                             pso, bind_wg_fp4, bind_wu_fp4, use_pk, pk_bytes);
            }
            if (i4 && mg_eight_row_verify(verify_rows, M, cold_rows, use_pk) &&
                sg8_var == MgGateUpSg8Mode::TwoPlane && I == 19968u && D == 6656u && int4_psos.p_gate8) {
                pso = int4_psos.p_gate8;
                if (trace_dispatch) fprintf(stderr, "[mg-eight-dispatch] gate\n");
            }
            light_gate_up_sg8_calls++;
            record_pso_dispatch(pso, LinearCaller::Other);
            if (use_pk) {
                light_prepack_gate_up_calls++;
                light_prepack_weight_bytes += pk_bytes;
            }
            if (trace_dispatch) {
                gate_up_sg8_calls++;
                gate_up_sg8_variant_calls[(size_t)sg8_var]++;
            }
            MgNvfp4GateUpParams gup{M, I, D, lw.mlp_gate_proj.gscale, lw.mlp_up_proj.gscale};
            [enc setComputePipelineState:pso];
            [enc setBuffer:d_norm offset:0 atIndex:0];
            [enc setBuffer:bind_wg_fp4 offset:0 atIndex:1];
            [enc setBuffer:lw.mlp_gate_proj.sc offset:0 atIndex:2];
            [enc setBuffer:bind_wu_fp4 offset:0 atIndex:3];
            [enc setBuffer:lw.mlp_up_proj.sc offset:0 atIndex:4];
            [enc setBuffer:d_mlp_act offset:0 atIndex:5];
            [enc setBytes:&gup length:sizeof(gup) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake((sg8_var == MgGateUpSg8Mode::EightSg) ? 256 : 128, 1, 1)];
        } else if (M >= 9u && M <= 16u &&
                   try_encode_gate_up_v2(enc, M, d_norm, lw.mlp_gate_proj, lw.mlp_up_proj,
                                         d_mlp_act, I, D, false,
                                         lw.gate_up_pair_packed, lw.gate_up_pair_layout)) {
            return;
        } else if (prefill_gemm_mode != 0 && metal4_lib && plan_rows >= kPrefillMpp32Min && plan_rows <= kPrefillMpp32Max &&
                   I > 0u && D > 0u && (D & 63u) == 0u && l_gate_up32 != nil) {
            record_pso_dispatch(l_gate_up32, LinearCaller::Other);
            if (trace_dispatch) gate_up_mpp32_calls++;
            MgNvfp4GateUpParams gup{M, I, D, lw.mlp_gate_proj.gscale, lw.mlp_up_proj.gscale};
            [enc setComputePipelineState:l_gate_up32];
            [enc setBuffer:d_norm offset:0 atIndex:0];
            [enc setBuffer:lw.mlp_gate_proj.fp4 offset:0 atIndex:1];
            [enc setBuffer:lw.mlp_gate_proj.sc offset:0 atIndex:2];
            [enc setBuffer:lw.mlp_up_proj.fp4 offset:0 atIndex:3];
            [enc setBuffer:lw.mlp_up_proj.sc offset:0 atIndex:4];
            [enc setBuffer:d_mlp_act offset:0 atIndex:5];
            [enc setBytes:&gup length:sizeof(gup) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((I + 63u) / 64u, (M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (prefill_gemm_mode != 0 && metal4_lib && plan_rows > kPrefillMpp32Max &&
                   (plan_rows <= kPrefillMpp64Max || (w9_direct && i4 && M <= 2048u && !resident_bf16_active)) &&
                   I > 0u && D > 0u && (D & 63u) == 0u && l_gate_up64 != nil) {
            if (M > kPrefillMpp64Max) ++w9_direct_calls;
            record_pso_dispatch(l_gate_up64, LinearCaller::Other);
            if (trace_dispatch) gate_up_mpp64_calls++;
            MgNvfp4GateUpParams gup{M, I, D, lw.mlp_gate_proj.gscale, lw.mlp_up_proj.gscale};
            [enc setComputePipelineState:l_gate_up64];
            [enc setBuffer:d_norm offset:0 atIndex:0];
            [enc setBuffer:lw.mlp_gate_proj.fp4 offset:0 atIndex:1];
            [enc setBuffer:lw.mlp_gate_proj.sc offset:0 atIndex:2];
            [enc setBuffer:lw.mlp_up_proj.fp4 offset:0 atIndex:3];
            [enc setBuffer:lw.mlp_up_proj.sc offset:0 atIndex:4];
            [enc setBuffer:d_mlp_act offset:0 atIndex:5];
            [enc setBytes:&gup length:sizeof(gup) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((I + 63u) / 64u, (M + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (prefill_gemm_mode != 0 && metal4_lib && plan_rows >= kPrefillDeqMin &&
                   I > 0u && D > 0u && (D & 15u) == 0u && has_e5_bf16_swiglu_ep(i4)) {
            const size_t need_bytes = (size_t)I * (size_t)D * 2u;
            if (resident_bf16_active && lw.ffn_bf16_ready() &&
                lw.mlp_gate_bf16.length >= need_bytes && lw.mlp_up_bf16.length >= need_bytes) {
                if (trace_dispatch) gate_up_deq_sg8_calls++;
                encode_bf16_gemm_adaptive(enc, d_norm, lw.mlp_gate_bf16, d_mlp_gate, M, I, D);
                encode_bf16_swiglu_ep_adaptive(enc, d_norm, lw.mlp_up_bf16, d_mlp_gate, d_mlp_act, M, I, D);
            } else {
                if (trace_dispatch) {
                    gate_up_deq_sg8_calls++;
                    dequant_calls += 2u;
                    dequant_ffn_calls += 2u;
                }
                if (i4 && (D & 255u) == 0u && int4_psos.p_dequant_flat != nil) {
                    l_dequant_bf16 = int4_psos.p_dequant_flat;
                    w9_flat_calls += 2u;
                }
                record_pso_dispatch(l_dequant_bf16, LinearCaller::Other);
                record_pso_dispatch(l_dequant_bf16, LinearCaller::Other);
                ensure_w_deq_bytes(need_bytes);
                const uint64_t nblks = (uint64_t)I * (uint64_t)(D >> 4u);
                MgNvfp4GemvParams gp_g{M, I, D, lw.mlp_gate_proj.gscale};
                [enc setComputePipelineState:l_dequant_bf16];
                [enc setBuffer:lw.mlp_gate_proj.fp4 offset:0 atIndex:0];
                [enc setBuffer:lw.mlp_gate_proj.sc offset:0 atIndex:1];
                [enc setBuffer:d_w_deq offset:0 atIndex:2];
                [enc setBytes:&gp_g length:sizeof(gp_g) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((nblks + 255ull) / 256ull), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (timer) enc = timer->split(true);
                if (mlp_panels == MgMlpPanels::Off ||
                    !encode_mlp_panel(enc, MgMlpPanelOp::Gate, i4, M, I, D, d_norm, d_w_deq, d_mlp_gate))
                    encode_bf16_gemm_adaptive(enc, d_norm, d_w_deq, d_mlp_gate, M, I, D);

                if (timer) enc = timer->split(false); // Gate GEMM precedes Up expansion.
                MgNvfp4GemvParams gp_u{M, I, D, lw.mlp_up_proj.gscale};
                [enc setComputePipelineState:l_dequant_bf16];
                [enc setBuffer:lw.mlp_up_proj.fp4 offset:0 atIndex:0];
                [enc setBuffer:lw.mlp_up_proj.sc offset:0 atIndex:1];
                [enc setBuffer:d_w_deq offset:0 atIndex:2];
                [enc setBytes:&gp_u length:sizeof(gp_u) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((nblks + 255ull) / 256ull), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (timer) enc = timer->split(true);
                if (mlp_panels == MgMlpPanels::Off ||
                    !encode_mlp_panel(enc, MgMlpPanelOp::Up, i4, M, I, D, d_norm, d_w_deq, d_mlp_act, d_mlp_gate))
                    encode_bf16_swiglu_ep_adaptive(enc, d_norm, d_w_deq, d_mlp_gate, d_mlp_act, M, I, D);
            }
        } else if (M <= 32u && l_gate_up16 != nil) {
            record_pso_dispatch(l_gate_up16, LinearCaller::Other);
            MgNvfp4GateUpParams gup{M, I, D, lw.mlp_gate_proj.gscale, lw.mlp_up_proj.gscale};
            [enc setComputePipelineState:l_gate_up16];
            [enc setBuffer:d_norm offset:0 atIndex:0];
            [enc setBuffer:lw.mlp_gate_proj.fp4 offset:0 atIndex:1];
            [enc setBuffer:lw.mlp_gate_proj.sc offset:0 atIndex:2];
            [enc setBuffer:lw.mlp_up_proj.fp4 offset:0 atIndex:3];
            [enc setBuffer:lw.mlp_up_proj.sc offset:0 atIndex:4];
            [enc setBuffer:d_mlp_act offset:0 atIndex:5];
            [enc setBytes:&gup length:sizeof(gup) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, (M + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            encode_linear(enc, M, d_norm, lw.mlp_gate_proj, d_mlp_gate);
            encode_linear(enc, M, d_norm, lw.mlp_up_proj, d_mlp_up);
            MgSwigluParams sp{M * I};
            [enc setComputePipelineState:p_swiglu];
            [enc setBuffer:d_mlp_gate offset:0 atIndex:0];
            [enc setBuffer:d_mlp_up offset:0 atIndex:1];
            [enc setBuffer:d_mlp_act offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            uint32_t n4 = (M * I + 3u) / 4u;
            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_bf16_linear(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> X,
                            id<MTLBuffer> W, id<MTLBuffer> Y, uint32_t M, uint32_t N, uint32_t K) {
        GemvParams gp{M, N, K, 0u};
        if (M >= 2u && p_bf16_gemm32 != nil) {
            [enc setComputePipelineState:p_bf16_gemm32];
            [enc setBuffer:X offset:0 atIndex:0];
            [enc setBuffer:W offset:0 atIndex:1];
            [enc setBuffer:Y offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_bf16_gemv];
            [enc setBuffer:X offset:0 atIndex:0];
            [enc setBuffer:W offset:0 atIndex:1];
            [enc setBuffer:Y offset:0 atIndex:2];
            [enc setBuffer:Y offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_lm_head_buf(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_buf, id<MTLBuffer> logits_buf,
                            uint32_t n_logits, const MuseGlimmerConfig& cfg,
                            float out_mult_override = -1.0f, float softcap_override = -1.0f,
                            bool verify_rows = false) {
        const uint32_t V = (uint32_t)cfg.vocab_size;
        const uint32_t D = (uint32_t)cfg.hidden_size;
        const bool i4 = lm_head.is_int4;
        const bool k_ok_q = !i4 || ((D & 255u) == 0u);
        const float om = (out_mult_override >= 0.0f) ? out_mult_override : cfg.output_multiplier;
        const float sc = (softcap_override >= 0.0f) ? softcap_override : logit_softcap;
        id<MTLComputePipelineState> l_lm_sg8 = i4 ? int4_psos.p_lm_sg8 : p_lm_sg8;
        id<MTLComputePipelineState> l_lm_bn64_sg8 = i4 ? int4_psos.p_lm_bn64_sg8 : p_lm_bn64_sg8;
        id<MTLComputePipelineState> l_lm_mpp32 = i4 ? int4_psos.p_lm_mpp32 : p_lm_mpp32;
        id<MTLComputePipelineState> l_lm1 = i4 ? int4_psos.p_lm1 : p_lm1;
        const uint32_t multi_m_lim = std::clamp<uint32_t>(linear_multi_m_max, 3u, 8u);
        if (lm_head_bn64_enabled && n_logits > multi_m_lim && n_logits >= 4u && n_logits <= 8u && V > 0u && D > 0u &&
            (D & 15u) == 0u && k_ok_q && l_lm_bn64_sg8 != nil) {
            record_pso_dispatch(l_lm_bn64_sg8, LinearCaller::Other);
            if (trace_dispatch) lm_head_bn64_sg8_calls++;
            MgLmHeadParams lp{n_logits, V, D, lm_head.gscale, om, sc};
#ifdef WARPGRID_MG_O_REPLAY
            mg_o_lm(l_lm_bn64_sg8);
#endif
            [enc setComputePipelineState:l_lm_bn64_sg8];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:lm_head.fp4 offset:0 atIndex:1];
            [enc setBuffer:lm_head.sc offset:0 atIndex:2];
            [enc setBuffer:logits_buf offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((V + 63u) / 64u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        if (verify_v2_min_m > 0u && n_logits > multi_m_lim && n_logits >= verify_v2_min_m && n_logits <= 16u && V > 0u && D > 0u &&
            (D & 15u) == 0u && k_ok_q) {
            const bool is_sg16 = (n_logits > 8u);
            id<MTLComputePipelineState> pso = is_sg16
                ? (i4 ? int4_psos.p_lm_v2_sg16 : p_lm_v2_sg16)
                : (i4 ? int4_psos.p_lm_v2_sg8 : p_lm_v2_sg8);
            if (pso != nil) {
                record_pso_dispatch(pso, LinearCaller::Other);
                if (trace_dispatch) {
                    if (is_sg16) lm_head_v2_sg16_calls++;
                    else lm_head_v2_sg8_calls++;
                }
                MgLmHeadParams lp{n_logits, V, D, lm_head.gscale, om, sc};
#ifdef WARPGRID_MG_O_REPLAY
                mg_o_lm(pso);
#endif
                [enc setComputePipelineState:pso];
                [enc setBuffer:x_buf offset:0 atIndex:0];
                [enc setBuffer:lm_head.fp4 offset:0 atIndex:1];
                [enc setBuffer:lm_head.sc offset:0 atIndex:2];
                [enc setBuffer:logits_buf offset:0 atIndex:3];
                [enc setBytes:&lp length:sizeof(lp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((V + 31u) / 32u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
        }
        if (sg8_mode != 0 && n_logits > multi_m_lim && n_logits >= 4u && n_logits <= 8u && V > 0u && D > 0u &&
            (D & 15u) == 0u && k_ok_q && l_lm_sg8 != nil) {
            record_pso_dispatch(l_lm_sg8, LinearCaller::Other);
            if (trace_dispatch) lm_head_sg8_calls++;
            MgLmHeadParams lp{n_logits, V, D, lm_head.gscale, om, sc};
#ifdef WARPGRID_MG_O_REPLAY
            mg_o_lm(l_lm_sg8);
#endif
            [enc setComputePipelineState:l_lm_sg8];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:lm_head.fp4 offset:0 atIndex:1];
            [enc setBuffer:lm_head.sc offset:0 atIndex:2];
            [enc setBuffer:logits_buf offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((V + 31u) / 32u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (n_logits > multi_m_lim && n_logits >= 4u) {
            record_pso_dispatch(l_lm_mpp32, LinearCaller::Other);
            MgLmHeadParams lp{n_logits, V, D, lm_head.gscale, om, sc};
#ifdef WARPGRID_MG_O_REPLAY
            mg_o_lm(l_lm_mpp32);
#endif
            [enc setComputePipelineState:l_lm_mpp32];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:lm_head.fp4 offset:0 atIndex:1];
            [enc setBuffer:lm_head.sc offset:0 atIndex:2];
            [enc setBuffer:logits_buf offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((V + 63u) / 64u, (n_logits + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        uint32_t off = 0u;
        while (off < n_logits) {
            uint32_t bm = std::min<uint32_t>(8u, n_logits - off);
            id<MTLComputePipelineState> lm_pso = (bm == 1u ? l_lm1 : (i4 ? int4_psos.p_lmm[bm] : p_lmm[bm]));
            // Only use full single-slot target verification, never a draft or tail of a larger call.
            const uint32_t groups = i4 && int4_psos.p_three_lm
                ? mg_three_row_lm_groups(n_logits, D, V, verify_rows) : 0u;
            if (groups) {
                lm_pso = int4_psos.p_three_lm;
                ++light_int4_three_row_lm_calls;
            }
            MgLmHeadParams lp{bm, V, D, lm_head.gscale, om, sc};
#ifdef WARPGRID_MG_O_REPLAY
            mg_o_lm(lm_pso);
#endif
            [enc setComputePipelineState:lm_pso];
            [enc setBuffer:x_buf offset:(size_t)off * (size_t)D * 2u atIndex:0];
            [enc setBuffer:lm_head.fp4 offset:0 atIndex:1];
            [enc setBuffer:lm_head.sc offset:0 atIndex:2];
            [enc setBuffer:logits_buf offset:(size_t)off * (size_t)V * sizeof(float) atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            const uint32_t tg_x = groups ? groups : (bm == 1u) ? ((V + 15u) / 16u) : ((V + 3u) / 4u);
            [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            record_pso_dispatch(lm_pso, LinearCaller::Other);
            off += bm;
        }
    }

    void encode_lm_head(id<MTLComputeCommandEncoder> enc, uint32_t n_logits,
                        const MuseGlimmerConfig& cfg, bool verify_rows = true) {
        if (trace_dispatch) target_lm_head_calls++;
        encode_lm_head_buf(enc, d_norm, d_logits_f32, n_logits, cfg, -1.0f, -1.0f, verify_rows);
    }

    void encode_argmax(id<MTLComputeCommandEncoder> enc, uint32_t B, uint32_t V) {
        MgArgmaxParams ap{B, V};
        [enc setComputePipelineState:p_argmax];
        [enc setBuffer:d_logits_f32 offset:0 atIndex:0];
        [enc setBuffer:d_out_ids offset:0 atIndex:1];
        [enc setBytes:&ap length:sizeof(ap) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_lm_head_and_argmax(id<MTLComputeCommandEncoder> enc, uint32_t n_logits,
                                   const MuseGlimmerConfig& cfg) {
        const uint32_t V = (uint32_t)cfg.vocab_size;
        const uint32_t D = (uint32_t)cfg.hidden_size;
        if (fast_argmax_enabled && p_argmax_pairs != nil && d_argmax_vals != nil && d_argmax_idxs != nil) {
            const bool i4 = lm_head.is_int4;
            const bool k_ok_q = !i4 || ((D & 255u) == 0u);
            const uint32_t multi_m_lim = std::clamp<uint32_t>(linear_multi_m_max, 3u, 8u);
            const uint32_t num_tiles = (V + 31u) / 32u;
            if (!lm_head_bn64_enabled && n_logits > multi_m_lim && n_logits >= 4u && n_logits <= 8u &&
                V > 0u && D > 0u && (D & 15u) == 0u && k_ok_q &&
                (size_t)n_logits * (size_t)num_tiles <= d_argmax_cap_elems) {
                id<MTLComputePipelineState> fused_pso = nil;
                bool is_v2 = false;
                if (verify_v2_min_m > 0u && n_logits >= verify_v2_min_m) {
                    fused_pso = i4 ? int4_psos.p_lm_v2_sg8_argmax : p_lm_v2_sg8_argmax;
                    is_v2 = (fused_pso != nil);
                }
                if (fused_pso == nil && sg8_mode != 0) {
                    fused_pso = i4 ? int4_psos.p_lm_sg8_argmax : p_lm_sg8_argmax;
                }
                if (fused_pso != nil) {
                    if (trace_dispatch) {
                        target_lm_head_calls++;
                        if (is_v2) lm_head_v2_sg8_calls++;
                        else lm_head_sg8_calls++;
                    }
                    record_pso_dispatch(fused_pso, LinearCaller::Other);
                    MgLmHeadParams lp{n_logits, V, D, lm_head.gscale, cfg.output_multiplier, logit_softcap};
                    [enc setComputePipelineState:fused_pso];
                    [enc setBuffer:d_norm offset:0 atIndex:0];
                    [enc setBuffer:lm_head.fp4 offset:0 atIndex:1];
                    [enc setBuffer:lm_head.sc offset:0 atIndex:2];
                    [enc setBuffer:d_argmax_vals offset:0 atIndex:3];
                    [enc setBuffer:d_argmax_idxs offset:0 atIndex:4];
                    [enc setBytes:&lp length:sizeof(lp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    MgArgmaxSplitParams ap{n_logits, V, num_tiles, 0u};
                    [enc setComputePipelineState:p_argmax_pairs];
                    [enc setBuffer:d_argmax_vals offset:0 atIndex:0];
                    [enc setBuffer:d_argmax_idxs offset:0 atIndex:1];
                    [enc setBuffer:d_out_ids offset:0 atIndex:2];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(n_logits, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    return;
                }
            }
            const uint32_t splits = 64u;
            if (p_argmax_split != nil && V >= splits &&
                (size_t)n_logits * (size_t)splits <= d_argmax_cap_elems) {
                encode_lm_head(enc, n_logits, cfg);
                MgArgmaxSplitParams ap{n_logits, V, splits, 0u};
                [enc setComputePipelineState:p_argmax_split];
                [enc setBuffer:d_logits_f32 offset:0 atIndex:0];
                [enc setBuffer:d_argmax_vals offset:0 atIndex:1];
                [enc setBuffer:d_argmax_idxs offset:0 atIndex:2];
                [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(splits, n_logits, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_argmax_pairs];
                [enc setBuffer:d_argmax_vals offset:0 atIndex:0];
                [enc setBuffer:d_argmax_idxs offset:0 atIndex:1];
                [enc setBuffer:d_out_ids offset:0 atIndex:2];
                [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_logits, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                light_fast_argmax_calls++;
                if (in_decode_phase) light_fast_argmax_decode_calls++;
                return;
            }
        }
        encode_lm_head(enc, n_logits, cfg);
        encode_argmax(enc, n_logits, V);
    }

    size_t attn_scratch_records_per_head(uint32_t Hq) const {
        if (Hq == 0u || d_attn_part_ml == nil || d_attn_part_o == nil) return 0u;
        const size_t ml_rec = d_attn_part_ml.length / (sizeof(float) * 2u * (size_t)Hq);
        const size_t o_rec = d_attn_part_o.length / (128u * sizeof(float) * (size_t)Hq);
        return std::min(ml_rec, o_rec);
    }

    void configure_eight_row(const char* flag, const MuseGlimmerConfig& cfg, int slots, int k) {
        if (!mg_eight_row_requested(flag)) return;
#ifdef WARPGRID_MG_O_REPLAY
        fprintf(stderr, "[mg-eight-row] requested=1 enabled=0 reason=replay\n");
        return;
#endif
        const MgEightRowSupport support{
            gpu_name.c_str(), opt_profile_effective, slots, sg8_mode, linear_multi_m_max, verify_v2_min_m,
            metal4_lib, has_int4_weights && !has_nvfp4_weights, current_fc_spec(true).fc6_int4_subnorm_alu,
            prepack_eff == MgPrepackMode::Off, resident_bf16_effective == MgResidentBf16Mode::Off
        };
        if (k != 7 || !df2_loaded || !mg_eight_row_supported(cfg, support) ||
            gpu_df2_verify_mode != MgGpuDf2VerifyMode::Chained || !p_df2_select_top16 ||
            df2_sel_rank < 1 || df2_sel_rank > 512 || !df2_fused_linear_enabled ||
            !norm_2bar_enabled || !current_fc_spec(false).fc8_norm_2bar ||
            splitk_norm_fusion_enabled || tap_norm_fusion_enabled ||
            layers.size() != 52 || !int4_psos.p_linear_sg8 || !int4_psos.p_qkvg_sg8 || !p_splitk_reduce ||
            resolve_gate_up_sg8_variant(true) != MgGateUpSg8Mode::TwoPlane || !int4_psos.p_gate_up_sg8_2p) {
            fprintf(stderr, "[mg-eight-row] requested=1 enabled=0 reason=route\n");
            return;
        }
        // These kernels load one uint2 of weights and one half2 scale/offset
        // at a time. The row-major loader supplies separate, zero-offset buffers.
        const auto dense = [](const MetalNvfp4Weight& w, uint32_t n, uint32_t k) {
            return w.prepack_layout == MgPrepackMode::Off &&
                   mg_eight_row_weight(w.is_int4, w.N, w.K, w.fp4.length, w.sc.length, n, k);
        };
        for (const auto& l : layers) {
            if (!dense(l.q_proj, 4096, 6656) || !dense(l.k_proj, 256, 6656) ||
                !dense(l.v_proj, 256, 6656) || !dense(l.gate_proj, 4096, 6656) ||
                !dense(l.o_proj, 6656, 4096) || !dense(l.mlp_down_proj, 6656, 19968) ||
                !dense(l.mlp_gate_proj, 19968, 6656) || !dense(l.mlp_up_proj, 19968, 6656)) {
                fprintf(stderr, "[mg-eight-row] requested=1 enabled=0 reason=layout\n");
                return;
            }
        }
        // Publish the bundle only after checking the complete set. Telemetry
        // keys refer to pipelines retained by the bank.
        auto load = [&](const char* name) -> id<MTLComputePipelineState> {
            auto ps = make_pso_optional(name);
            return ps && ps.threadExecutionWidth == 32 && ps.maxTotalThreadsPerThreadgroup >= 128
                       ? ps : nil;
        };
        auto qkvg = load("mg_int4_qkvg_m8");
        auto out = load("mg_int4_o_m8");
        auto down = load("mg_int4_down_m8");
        auto gate = load("mg_int4_gate_up_m8");
        auto r4 = load("mg_splitk_reduce4_m8");
        auto r8 = load("mg_splitk_reduce8_m8");
        auto post = load("mg_post_norm_preload_m8");
        if (!qkvg || !out || !down || !gate || !r4 || !r8 || !post ||
            post.maxTotalThreadsPerThreadgroup < 256) {
            fprintf(stderr, "[mg-eight-row] requested=1 enabled=0 reason=pipeline\n");
            return;
        }
        // Assistant weights are independent of the target. Check every layer
        // after load and prepacking, before publishing any of the seven PSOs.
        const bool draft_ready =
            df2_hidden == 6656 && df2_inter == 19968 && df2_group_size == 16 && df2_block >= 8 &&
            df2_num_layers > 0 && df2_layers.size() == size_t(df2_num_layers) &&
            df2_xc.length >= 8u * 6656u * 2u && df2_mlp_g.length >= 8u * 19968u * 2u &&
            std::all_of(df2_layers.begin(), df2_layers.end(), [&](const auto& l) {
                return !l.gate_up_pair_packed && l.gate_up_pair_layout == MgPrepackMode::Off &&
                       !l.gate_proj.fp4_packed && !l.up_proj.fp4_packed &&
                       dense(l.gate_proj, 19968, 6656) && dense(l.up_proj, 19968, 6656);
            });
        if (!draft_ready) {
            fprintf(stderr, "[mg-eight-row] requested=1 enabled=0 reason=assistant\n");
            return;
        }
        int4_psos.p_qkvg8 = qkvg;
        int4_psos.p_o8 = out;
        int4_psos.p_down8 = down;
        int4_psos.p_gate8 = gate;
        int4_psos.p_reduce4_m8 = r4;
        int4_psos.p_reduce8_m8 = r8;
        int4_psos.p_preload_m8 = post;
        int4_psos.df2_gate8_ready = true;
        register_pso_telemetry(qkvg, kMgTelInt4SubnormAlu);
        register_pso_telemetry(out, kMgTelInt4SubnormAlu);
        register_pso_telemetry(down, kMgTelInt4SubnormAlu);
        register_pso_telemetry(gate, kMgTelInt4SubnormAlu);
        register_pso_telemetry(post, kMgTelNorm2Bar);
        fprintf(stderr, "[mg-eight-row] requested=1 enabled=1 reason=ok\n");
    }

    void configure_canonical_gqa(const char* flag, const MuseGlimmerConfig& cfg, int slots, int k) {
        canonical_gqa.reset();
        if (!flag || std::strcmp(flag, "1")) return;
        if (slots != 1 || k != 7 || !df2_loaded || !metal4_lib || !has_int4_weights || has_nvfp4_weights ||
            opt_profile_effective != MgOptProfile::M3Ultra || !mg_is_m3_ultra_gpu_name(gpu_name.c_str()) ||
            cfg.num_attention_heads != 32 || cfg.num_key_value_heads != 2 || cfg.head_dim != 128 ||
            cfg.sliding_window != 2048 || cfg.hidden_size != 6656 || cfg.num_hidden_layers != 52 ||
            gqa_attn_mode != -1 || attn_split_kv_mode != -1 || gqa_balanced_split_enabled ||
            !p_attn_gqa_sram32 || !has_e6_devq_psos() || !d_q_gqa) {
            fprintf(stderr, "[mg-canonical-gqa] requested=1 enabled=0 reason=route\n");
            return;
        }
        auto load = [&](const char* name) -> id<MTLComputePipelineState> {
            auto ps = make_pso_optional(name);
            return ps && ps.threadExecutionWidth == 32 && ps.maxTotalThreadsPerThreadgroup >= 256 ? ps : nil;
        };
        auto x = std::make_unique<CanonicalGqa>();
        x->sram = load("mg_abs_gqa_sram_32x64");
        x->devq = load("mg_abs_gqa_devq_64x64");
        x->tree_sram = load("mg_abs_tree_gqa_sram_32x64");
        x->tree_devq = load("mg_abs_tree_gqa_devq_64x64");
        if (!x->sram || !x->devq || !x->tree_sram || !x->tree_devq) {
            fprintf(stderr, "[mg-canonical-gqa] requested=1 enabled=0 reason=pipeline\n");
            return;
        }
        canonical_gqa = std::move(x);
        fprintf(stderr, "[mg-canonical-gqa] requested=1 enabled=1 rows=8\n");
    }

    // Only the Q grid gains a group. All results, including split scratch,
    // are indexed by the eight physical input rows. Keep the original planner.
    void check_canonical_gqa(const MetalLayerWeights& w, const MgAttnPlan& plan,
                             uint32_t start, uint32_t window, uint32_t groups, bool branched) const {
        const auto sp = plan.splits_actual;
        const uint32_t first = window && start >= window ? start - window + 1u : 0u;
        if (uint64_t(start) + 8 - first > w.kv_cap || !sp || sp > kMgMaxAttnSplits ||
            (sp > 1 && (!plan.uses_reduce || !p_attn_gqa_reduce ||
                        size_t(8) * sp > attn_scratch_records_per_head(32))))
            throw std::logic_error("invalid canonical M=8 attention bounds");
        const auto& ids = w.is_sliding ? swa_layer_ids : full_layer_ids;
        if (trace_dispatch && !ids.empty() && &w == &layers[size_t(ids.front())])
            fprintf(stderr, "[mg-canonical-gqa] tree=%d pos=%u rows=8 window=%u kernel=%s groups=%u "
                            "splits=%u balanced=%d\n", int(branched), start, window,
                    mg_attn_kernel_name(plan.kernel), groups, sp, int(gqa_balanced_split_enabled));
    }

    MgAttnPlan make_attn_plan(const MetalLayerWeights& lw, const MuseGlimmerConfig& cfg,
                              uint32_t T, uint32_t start_pos,
                              uint32_t Hq, uint32_t Hkv, uint32_t HD,
                              int gqa_mode_override) const {
        MgAttnPlanInput in;
        in.is_sliding = lw.is_sliding;
        in.T = T;
        in.start_pos = start_pos;
        in.sliding_window = (uint32_t)cfg.sliding_window;
        in.Hq = Hq;
        in.Hkv = Hkv;
        in.HD = HD;
        in.kv_cap = lw.kv_cap;
        in.metal4_lib = metal4_lib;
        in.gqa_mode = gqa_mode_override;
        in.split_kv_mode = attn_split_kv_mode;
        in.has_decode_splitkv = (p_attn_d_splitkv != nil);
        in.has_decode_reduce = (p_attn_d_reduce != nil);
        in.has_qk_gqa = (p_qk_gqa != nil);
        in.has_gqa_sram32 = (p_attn_gqa_sram32 != nil);
        in.has_gqa_devq64 = (p_attn_gqa_devq64 != nil);
        in.has_gqa_reduce = (p_attn_gqa_reduce != nil);
        in.q_gqa_cap_tokens = (d_q_gqa != nil && Hq > 0u) ? (d_q_gqa.length / ((size_t)Hq * 128u * 2u)) : 0u;
        in.scratch_records_per_head = attn_scratch_records_per_head(Hq);
        return muse_glimmer_resolve_attention_plan(in);
    }

    void record_attn_plan_trace(const MgAttnPlan& plan) {
        if (!trace_dispatch) return;
        if (attn_splits_req_min == 0u || plan.splits_requested < attn_splits_req_min) {
            attn_splits_req_min = plan.splits_requested;
        }
        if (plan.splits_requested > attn_splits_req_max) attn_splits_req_max = plan.splits_requested;
        if (attn_splits_act_min == 0u || plan.splits_actual < attn_splits_act_min) {
            attn_splits_act_min = plan.splits_actual;
        }
        if (plan.splits_actual > attn_splits_act_max) attn_splits_act_max = plan.splits_actual;
        const size_t fi = (size_t)plan.fallback_reason;
        if (fi < (size_t)MgAttnFallback::Count) attn_fallback_counts[fi]++;
        if (plan.kernel == MgAttnKernel::GqaSram32 || plan.kernel == MgAttnKernel::GqaDevq64) {
            if (plan.kernel == MgAttnKernel::GqaDevq64) attn_gqa_devq64_calls++;
            else attn_gqa_sram32_calls++;
            if (plan.splits_actual > 1u) attn_gqa_splitkv_calls++;
            if (attn_gqa_splits_min == 0u || plan.splits_actual < attn_gqa_splits_min) {
                attn_gqa_splits_min = plan.splits_actual;
            }
            if (plan.splits_actual > attn_gqa_splits_max) attn_gqa_splits_max = plan.splits_actual;
        } else if (plan.kernel == MgAttnKernel::LegacyPrefill) {
            attn_prefill_legacy_calls++;
        } else if (plan.splits_actual > 1u) {
            attn_decode_splitkv_calls++;
            if (attn_decode_splits_min == 0u || plan.splits_actual < attn_decode_splits_min) {
                attn_decode_splits_min = plan.splits_actual;
            }
            if (plan.splits_actual > attn_decode_splits_max) attn_decode_splits_max = plan.splits_actual;
        } else {
            attn_decode_legacy_calls++;
        }
    }

    void encode_decode_attn(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights& lw,
                            const MuseGlimmerConfig& cfg, uint32_t T, uint32_t start_pos,
                            uint32_t slot_id, uint32_t Hq, uint32_t Hkv, uint32_t HD,
                            const MgAttnPlan* precomputed_plan = nullptr, size_t row_offset = 0) {
        const uint32_t sw = lw.is_sliding ? (uint32_t)cfg.sliding_window : 0u;
        if (attn_t1_gqa_enabled && row_offset == 0 && T == 1u && Hq == 32u && Hkv == 2u && HD == 128u &&
            attn_split_kv_mode != 0 && p_attn_t1_gqa16 != nil && p_attn_d_reduce != nil) {
            const uint32_t eff_kv = (sw > 0u && start_pos >= sw) ? sw : (start_pos + 1u);
            const uint32_t max_rec = (uint32_t)attn_scratch_records_per_head(Hq);
            const uint32_t sp_t1 = (attn_split_kv_mode > 1)
                ? std::min<uint32_t>((uint32_t)attn_split_kv_mode, max_rec)
                : resolve_mg_attn_t1_gqa_splits(eff_kv, max_rec);
            if (sp_t1 >= 2u) {
                if (trace_dispatch) {
                    attn_t1_gqa_calls++;
                    if (attn_decode_splits_min == 0u || sp_t1 < attn_decode_splits_min) attn_decode_splits_min = sp_t1;
                    if (sp_t1 > attn_decode_splits_max) attn_decode_splits_max = sp_t1;
                    if (attn_splits_req_min == 0u || sp_t1 < attn_splits_req_min) attn_splits_req_min = sp_t1;
                    if (sp_t1 > attn_splits_req_max) attn_splits_req_max = sp_t1;
                    if (attn_splits_act_min == 0u || sp_t1 < attn_splits_act_min) attn_splits_act_min = sp_t1;
                    if (sp_t1 > attn_splits_act_max) attn_splits_act_max = sp_t1;
                }
                MgAttnSplitKvParams spkp{
                    lw.slot_stride, T, start_pos, Hq, Hkv, HD, lw.kv_cap, sw, slot_id, sp_t1, 0u
                };
                const uint32_t hg = (Hq + 3u) / 4u;
                [enc setComputePipelineState:p_attn_t1_gqa16];
                [enc setBuffer:d_q offset:0 atIndex:0];
                [enc setBuffer:lw.k_cache offset:0 atIndex:1];
                [enc setBuffer:lw.v_cache offset:0 atIndex:2];
                [enc setBuffer:d_attn_part_ml offset:0 atIndex:3];
                [enc setBuffer:d_attn_part_o offset:0 atIndex:4];
                [enc setBytes:&spkp length:sizeof(spkp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, 1, sp_t1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:p_attn_d_reduce];
                [enc setBuffer:d_attn_part_ml offset:0 atIndex:0];
                [enc setBuffer:d_attn_part_o offset:0 atIndex:1];
                [enc setBuffer:d_gate offset:0 atIndex:2];
                [enc setBuffer:d_attn_out offset:0 atIndex:3];
                [enc setBytes:&spkp length:sizeof(spkp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(hg, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
        }
        const MgAttnPlan plan = precomputed_plan
            ? *precomputed_plan
            : make_attn_plan(lw, cfg, T, start_pos, Hq, Hkv, HD, 0);
        const uint32_t splits = plan.splits_actual;
#ifdef WARPGRID_MG_O_REPLAY
        mg_o_attention(T, mg_attn_kernel_name(plan.kernel), plan.splits_actual);
#endif
        record_attn_plan_trace(plan);
        if (splits > 1u && plan.uses_reduce) {
            MgAttnSplitKvParams spkp{
                lw.slot_stride, T, start_pos, Hq, Hkv, HD, lw.kv_cap, sw, slot_id, splits, 0u
            };
            const uint32_t hg = (Hq + 3u) / 4u;
            [enc setComputePipelineState:p_attn_d_splitkv];
            [enc setBuffer:d_q offset:row_offset atIndex:0];
            [enc setBuffer:lw.k_cache offset:0 atIndex:1];
            [enc setBuffer:lw.v_cache offset:0 atIndex:2];
            [enc setBuffer:d_attn_part_ml offset:0 atIndex:3];
            [enc setBuffer:d_attn_part_o offset:0 atIndex:4];
            [enc setBytes:&spkp length:sizeof(spkp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(hg, T, splits)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:p_attn_d_reduce];
            [enc setBuffer:d_attn_part_ml offset:0 atIndex:0];
            [enc setBuffer:d_attn_part_o offset:0 atIndex:1];
            [enc setBuffer:d_gate offset:row_offset atIndex:2];
            [enc setBuffer:d_attn_out offset:row_offset atIndex:3];
            [enc setBytes:&spkp length:sizeof(spkp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(hg, T, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            MgAttnParams attnp{T, start_pos, Hq, Hkv, HD, lw.kv_cap, sw, slot_id, lw.slot_stride};
            [enc setComputePipelineState:p_attn_d];
            [enc setBuffer:d_q offset:row_offset atIndex:0];
            [enc setBuffer:d_gate offset:row_offset atIndex:1];
            [enc setBuffer:lw.k_cache offset:0 atIndex:2];
            [enc setBuffer:lw.v_cache offset:0 atIndex:3];
            [enc setBuffer:d_attn_out offset:row_offset atIndex:4];
            [enc setBytes:&attnp length:sizeof(attnp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, T, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_single_slot_attn(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights& lw,
                                 const MuseGlimmerConfig& cfg, uint32_t T, uint32_t start_pos,
                                 uint32_t slot_id, uint32_t Hq, uint32_t Hkv, uint32_t HD, uint32_t cold_rows = 0,
                                 bool verify = false) {
        const uint32_t sw = lw.is_sliding ? (uint32_t)cfg.sliding_window : 0u;
        // Resolve the cold split and kernel choice. QK, the grouped Q stride,
        // the absolute position and all data writes still cover only T rows.
        const uint32_t original = cold_rows ? cold_rows : T;
        const auto plan = make_attn_plan(lw, cfg, original, start_pos - (original - T),
                                         Hq, Hkv, HD, gqa_attn_mode);
        if (cold_rows) {
            if (short_tile.first_append) {
                if (short_tile.direct_panel || slot_id || cold_rows != short_tile.cold_rows ||
                    start_pos != uint32_t(short_tile.pos) || T != uint32_t(short_tile.rows) ||
                    T > cold_rows || start_pos != cold_rows - T || !mg_first_append_attention(plan, cold_rows))
                    throw std::logic_error("invalid MuseGlimmer first attention dispatch");
            } else if (short_tile.direct_panel) {
                if (cold_rows != short_tile.cold_rows || start_pos != uint32_t(short_tile.pos) ||
                    T != uint32_t(short_tile.rows) || !mg_direct_append_attention(plan, short_tile.direct_panel))
                    throw std::logic_error("invalid MuseGlimmer direct attention dispatch");
            } else if (!mg_tiled_attention(plan)) {
                throw std::logic_error("short tile requires unsplit DevQ64");
            }
        }
        const uint32_t sp = plan.splits_actual;
        const uint32_t G = (Hkv > 0u && Hq >= Hkv && (Hq % Hkv) == 0u) ? (Hq / Hkv) : 1u;

        MgQkRopeParams qkp{
            T, start_pos, Hq, Hkv, HD, lw.kv_cap, slot_id, lw.slot_stride,
            lw.rope_theta, cfg.rms_norm_eps, cfg.qk_scale_factor
        };

        if (plan.kernel == MgAttnKernel::GqaSram32 || plan.kernel == MgAttnKernel::GqaDevq64) {
            const bool use_devq = (plan.kernel == MgAttnKernel::GqaDevq64);
            if (use_devq) {
                [enc setComputePipelineState:p_qk_gqa];
                [enc setBuffer:d_q offset:0 atIndex:0];
                [enc setBuffer:d_k offset:0 atIndex:1];
                [enc setBuffer:d_v offset:0 atIndex:2];
                [enc setBuffer:d_q_gqa offset:0 atIndex:3];
                [enc setBuffer:lw.k_cache offset:0 atIndex:4];
                [enc setBuffer:lw.v_cache offset:0 atIndex:5];
                [enc setBytes:&qkp length:sizeof(qkp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [enc setComputePipelineState:p_qk];
                [enc setBuffer:d_q offset:0 atIndex:0];
                [enc setBuffer:d_k offset:0 atIndex:1];
                [enc setBuffer:d_v offset:0 atIndex:2];
                [enc setBuffer:lw.k_cache offset:0 atIndex:3];
                [enc setBuffer:lw.v_cache offset:0 atIndex:4];
                [enc setBytes:&qkp length:sizeof(qkp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
#ifdef WARPGRID_MG_O_REPLAY
            mg_o_attention(T, mg_attn_kernel_name(plan.kernel), plan.splits_actual);
#endif
            record_attn_plan_trace(plan);
            const uint32_t mt = use_devq ? 64u : 32u;
            const uint32_t bt = mt / G;
            if (trace_dispatch && sp > 1u && gqa_balanced_split_enabled) {
                gqa_balanced_split_calls++;
            }
            MgAttnGqaParams gp{
                lw.slot_stride, T, start_pos, Hq, Hkv, HD, lw.kv_cap, sw, slot_id, sp, T,
                gqa_balanced_split_enabled ? 1u : 0u, 0u
            };
            id<MTLBuffer> part_ml_b = (sp > 1u) ? d_attn_part_ml : d_q;
            id<MTLBuffer> part_o_b = (sp > 1u) ? d_attn_part_o : d_q;
            // Keep the cold attention decision. Only substitute the KV
            // operand layout on unsplit, non-ring full-attention layers.
            auto attention = use_devq ? p_attn_gqa_devq64 : p_attn_gqa_sram32;
            uint32_t groups = (T + bt - 1u) / bt;
            if (canonical_gqa && verify && T == 8 && !cold_rows && !slot_id && G == 16) {
                groups = (start_pos % bt + T + bt - 1u) / bt;
                check_canonical_gqa(lw, plan, start_pos, sw, groups, false);
                attention = use_devq ? canonical_gqa->devq : canonical_gqa->sram;
            }
            if (p_attn_gqa_direct && !lw.is_sliding && !slot_id &&
                mg_tiled_attention(plan) && plan.fallback_reason == MgAttnFallback::None &&
                T >= 17u && T <= kMgReuseChunk && start_pos <= lw.kv_cap && T <= lw.kv_cap - start_pos &&
                Hq == 32 && Hkv == 2 && HD == 128) {
                attention = p_attn_gqa_direct;
                if (trace_dispatch)
                    fprintf(stderr, "[mg-direct-kv] pos=%u rows=%u original=%u\n", start_pos, T, original);
            }
            [enc setComputePipelineState:attention];
            [enc setBuffer:(use_devq ? d_q_gqa : d_q) offset:0 atIndex:0];
            [enc setBuffer:d_gate offset:0 atIndex:1];
            [enc setBuffer:lw.k_cache offset:0 atIndex:2];
            [enc setBuffer:lw.v_cache offset:0 atIndex:3];
            [enc setBuffer:d_attn_out offset:0 atIndex:4];
            [enc setBuffer:part_ml_b offset:0 atIndex:5];
            [enc setBuffer:part_o_b offset:0 atIndex:6];
            [enc setBytes:&gp length:sizeof(gp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(Hkv, groups, sp)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (sp > 1u && plan.uses_reduce) {
                [enc setComputePipelineState:p_attn_gqa_reduce];
                [enc setBuffer:d_attn_part_ml offset:0 atIndex:0];
                [enc setBuffer:d_attn_part_o offset:0 atIndex:1];
                [enc setBuffer:d_gate offset:0 atIndex:2];
                [enc setBuffer:d_attn_out offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((Hq + 3u) / 4u, T, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }

        [enc setComputePipelineState:p_qk];
        [enc setBuffer:d_q offset:0 atIndex:0];
        [enc setBuffer:d_k offset:0 atIndex:1];
        [enc setBuffer:d_v offset:0 atIndex:2];
        [enc setBuffer:lw.k_cache offset:0 atIndex:3];
        [enc setBuffer:lw.v_cache offset:0 atIndex:4];
        [enc setBytes:&qkp length:sizeof(qkp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        if (plan.kernel == MgAttnKernel::LegacyPrefill) {
#ifdef WARPGRID_MG_O_REPLAY
            mg_o_attention(T, mg_attn_kernel_name(plan.kernel), plan.splits_actual);
#endif
            record_attn_plan_trace(plan);
            MgAttnParams attnp{
                T, start_pos, Hq, Hkv, HD, lw.kv_cap, sw, slot_id, lw.slot_stride
            };
            [enc setComputePipelineState:p_attn_p];
            [enc setBuffer:d_q offset:0 atIndex:0];
            [enc setBuffer:d_gate offset:0 atIndex:1];
            [enc setBuffer:lw.k_cache offset:0 atIndex:2];
            [enc setBuffer:lw.v_cache offset:0 atIndex:3];
            [enc setBuffer:d_attn_out offset:0 atIndex:4];
            [enc setBytes:&attnp length:sizeof(attnp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, (T + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (attn_split_kv_mode == kMgDecodeSplits && T > 1u && T <= 8u) {
            // Q/K rotation and KV writes already used the full block. Only
            // Q, gate and output are row-relative. Scratch is reused serially.
            for (uint32_t row = 0; row < T;) {
                const uint32_t n = mg_decode_span(start_pos + row, T - row, sw);
                const auto sub = n == T ? plan :
                    make_attn_plan(lw, cfg, n, start_pos + row, Hq, Hkv, HD, 0);
                encode_decode_attn(enc, lw, cfg, n, start_pos + row, slot_id, Hq, Hkv, HD,
                                   &sub, size_t(row) * Hq * HD * sizeof(uint16_t));
                row += n;
            }
        } else {
            encode_decode_attn(enc, lw, cfg, T, start_pos, slot_id, Hq, Hkv, HD, &plan);
        }
    }

    void record_cb_completed(id<MTLCommandBuffer> cb) {
        wait_count++;
        if (cb != nil && cb.GPUEndTime > cb.GPUStartTime) {
            gpu_cb_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        }
    }

    void reset_optional_resources() {
        flush_pending_df2_commit();
        clear_pso_telemetry();
        p_argmax_split = nil;
        p_argmax_pairs = nil;
        d_argmax_vals = nil;
        d_argmax_idxs = nil;
        d_argmax_cap_elems = 0;
        p_lm_sg8_argmax = nil;
        p_lm_v2_sg8_argmax = nil;
        p_dequant_bf16 = nil;
        p_dequant_qkvg = nil;
        p_bf16_gemm128 = nil;
        p_bf16_gemm128_sg8 = nil;
        w10_gemm = w10_up = nil;
        mlp_panels = MgMlpPanels::Off;
        panel_gemm = panel_up = nil;
        w10_tile = "off";
        p_bf16_gemm128_sg4 = nil;
        p_bf16_gemm64_sg8 = nil;
        p_bf16_gemm32_sg4 = nil;
        p_bf16_qkvg128_sg8 = nil;
        p_bf16_qkvg128_sg4 = nil;
        p_bf16_qkvg64_sg8 = nil;
        p_bf16_qkvg32_sg4 = nil;
        p_bf16_swiglu_ep128_sg8 = nil;
        p_bf16_swiglu_ep128_sg4 = nil;
        p_bf16_swiglu_ep64_sg8 = nil;
        p_bf16_swiglu_ep32_sg4 = nil;
        p_gemm16 = nil;
        p_gemm16_splitk = nil;
        p_gemm32_splitk4 = nil;
        p_splitk4_reduce = nil;
        p_qkvg16 = nil;
        p_qkvg32 = nil;
        p_qkvg64 = nil;
        p_gate_up16 = nil;
        p_gate_up32 = nil;
        p_gate_up64 = nil;
        p_gemm64 = nil;
        p_linear_sg8 = nil;
        p_gate_up_sg8 = nil;
        p_gate_up_sg8_2p = nil;
        p_gate_up_sg8_k128 = nil;
        p_gate_up_sg8_dbuf = nil;
        p_gate_up_sg8_sglocal = nil;
        p_gate_up_sg8_8sg = nil;
        p_qkvg_sg8 = nil;
        p_lm_sg8 = nil;
        p_lm_bn64_sg8 = nil;
        p_splitk_reduce = nil;
        p_splitk_post_pre = nil;
        p_linear_v2_sg8 = nil;
        p_linear_v2_sg16 = nil;
        p_qkvg_v2_sg8 = nil;
        p_qkvg_v2_sg16 = nil;
        p_qkvg_splitk_reduce = nil;
        p_gate_up_v2_sg8 = nil;
        p_gate_up_v2_sg16 = nil;
        p_gate_up_splitk_reduce = nil;
        p_lm_v2_sg8 = nil;
        p_lm_v2_sg16 = nil;
        p_df2_qk_rope_fused = nil;
        p_df2_k_rope_store_ring_kv = nil;
        p_df2_attn_f32_gqa = nil;
        p_bf16_linear_v2_sg8 = nil;
        p_bf16_linear_v2_sg16 = nil;
        p_df2_splitk_reduce_conv0 = nil;
        p_df2_conv1_add_rmsnorm = nil;
        p_qk_gqa = nil;
        p_k_kv_write = nil;
        p_attn_d_splitkv = nil;
        p_attn_d_reduce = nil;
        p_attn_t1_gqa16 = nil;
        p_attn_gqa_sram32 = nil;
        p_attn_gqa_devq64 = nil;
        p_attn_gqa_direct = nil;
        p_attn_gqa_reduce = nil;
        canonical_gqa.reset();
        tree.reset();
        p_df2_select_top16 = nil;
        int4_psos = {};
        clear_all_prepack_buffers();
        prepack_eff = MgPrepackMode::Off;
        prepack_fallback_reason = "none";
        prepack_ms = 0.0;
        int4_psos_ready = false;
        has_int4_weights = false;
        has_nvfp4_weights = false;
        opt_profile_effective = MgOptProfile::Legacy;
        prefers_fixed_spec_k = false;
        df2_attn_gqa_kind = 0;
        df2_attn_gqa_enabled = false;
        df2_fused_linear_enabled = false;
        verify_v2_min_m = 0u;
        verify_v2_enabled = false;
        df2_fusion_enabled = false;
        packed_unpack_enabled = false;
        lm_head_bn64_enabled = false;
        pending_df2_commit = {};
        for (auto& s : test_saved_e5_pso) s = nil;
        for (auto& s : test_saved_e6_pso) s = nil;
        d_attn_part_ml = nil;
        d_attn_part_o = nil;
        d_attn_part_ml_bytes = 0;
        d_attn_part_o_bytes = 0;
        d_q_gqa = nil;
        d_q_gqa_bytes = 0;
        d_w_deq = nil;
        d_w_deq_cap = 0;
        d_splitk_buf = nil;
        d_splitk_cap = 0;
        layers.clear();
        df2_layers.clear();
        df2_k_cache.clear();
        df2_v_cache.clear();
        kv_pool_k.clear();
        kv_pool_v.clear();
        snapshots.clear();
        df2_loaded = false;
        resident_bf16_effective = MgResidentBf16Mode::Off;
        resident_bf16_active = false;
        resident_bf16_bytes = 0u;
        load_dequant_calls = 0u;
        resident_bf16_reason = "off";
        pso_summary_str.clear();
        last_fallback_reason = "none";
        metal4_lib = false;
    }

    std::string build_attn_fallback_summary() const {
        std::string s;
        for (size_t i = 1u; i < (size_t)MgAttnFallback::Count; ++i) {
            if (attn_fallback_counts[i] == 0u) continue;
            if (!s.empty()) s += ',';
            s += mg_attn_fallback_name((MgAttnFallback)i);
            s += ':';
            s += std::to_string(attn_fallback_counts[i]);
        }
        return s.empty() ? std::string("none") : s;
    }

    void fill_diagnostics(BenchDiagnostics& d) const {
        d.load_ms = model_load_s * 1e3;
        d.current_allocated_bytes = dev ? (uint64_t)[dev currentAllocatedSize] : 0u;
        d.recommended_ws_bytes = dev ? (uint64_t)[dev recommendedMaxWorkingSetSize] : 0u;
        d.weight_bytes = (uint64_t)weight_bytes_total;
        d.kv_bytes = (uint64_t)kv_bytes_total;
        d.resident_bf16_bytes = resident_bf16_bytes;
        d.metal4_lib = metal4_lib;
        d.linear_multi_m_max = linear_multi_m_max;
        d.int4_three_row = int4_psos.p_three_row ? (int4_psos.three_row_o ? "linear" : "down") : "off";
        d.int4_three_row_1sg = mg_int4_three_row_1sg_name(int4_psos.three_row_1sg);
        d.int4_three_row_heads = mg_int4_three_row_heads_name(int4_psos.p_three_qkvg != nil,
                                                               int4_psos.p_three_lm != nil);
        d.attn_split_kv = (attn_split_kv_mode == kMgDecodeSplits) ? "decode"
                        : (attn_split_kv_mode == -1) ? "auto"
                        : (attn_split_kv_mode == 0) ? "off"
                        : std::to_string(attn_split_kv_mode);
        d.gqa_attn = (gqa_attn_mode == -1) ? "auto"
                   : (gqa_attn_mode == 0) ? "off"
                   : "on";
        d.gqa_balanced_split = gqa_balanced_split_enabled ? "on" : "off";
        d.attn_t1_gqa = attn_t1_gqa_enabled ? "on" : "off";
        d.df2_attn_gqa = mg_df2_attn_gqa_mode_name(df2_attn_gqa_kind);
        d.sg8_verify = (sg8_mode == -1) ? "auto"
                     : (sg8_mode == 0) ? "off"
                     : std::to_string(sg8_mode);
        d.gate_up_sg8 = mg_gate_up_sg8_mode_name(resolve_gate_up_sg8_variant(has_int4_weights));
        d.prefill_gemm = (prefill_gemm_mode == -1) ? "auto"
                       : (prefill_gemm_mode == 0) ? "off"
                       : "on";
        d.prefix_snaps = (prefix_snaps_mode == -1) ? "auto"
                       : (prefix_snaps_mode == 0) ? "off"
                       : std::to_string(prefix_snaps_mode);
        d.snapshot_rows = snapshot_window ? "window" : "full";
        d.prefix_blit_coalesce = prefix_blit_coalesce_enabled ? "on" : "off";
        d.kv_only_prefill = mg_kv_only_prefill_mode_name(kv_only_prefill_mode <= 0 ? 0 : kv_only_prefill_mode);
        d.resident_bf16 = mg_resident_bf16_mode_name(resident_bf16_effective);
        d.quant_format = quant_format_name();
        d.int4_fast = int4_fast_enabled ? "on" : "off";
        d.verify_v2 = mg_verify_v2_mode_name(verify_v2_min_m);
        d.df2_fusion = df2_fusion_enabled ? "on" : "off";
        d.packed_unpack = mg_packed_unpack_mode_name(packed_unpack_enabled, lm_head_bn64_enabled);
        d.opt_profile_req = mg_opt_profile_name(opt_profile_req);
        d.opt_profile = mg_opt_profile_name(opt_profile_effective);
        d.eight_row = int4_psos.p_down8 != nil;
        d.canonical_gqa = bool(canonical_gqa);
        d.gpu_df2_verify = mg_gpu_df2_verify_mode_name(gpu_df2_verify_mode);
        d.prepack_req = mg_prepack_mode_name(prepack_req);
        d.prepack_eff = mg_prepack_mode_name(prepack_eff);
        d.prepack_scope = mg_prepack_scope_name(prepack_scope);
        d.prepack_fallback_reason = prepack_fallback_reason;
        d.qkvg_fused_reduce = qkvg_fused_reduce_enabled ? "on" : "off";
        d.splitk_norm_fusion = splitk_norm_fusion_enabled ? "on" : "off";
        d.tap_norm_fusion = tap_norm_fusion_enabled ? "on" : "off";
        d.nvfp4_fast_alu = mg_nvfp4_fast_alu_mode_name(nvfp4_fast_alu_eff_mode());
        d.int4_subnorm_alu = int4_subnorm_alu_enabled ? "on" : "off";
        d.norm_2bar = norm_2bar_enabled ? "on" : "off";
        d.fast_argmax = fast_argmax_enabled ? "on" : "off";
        d.prepack_bytes = prepack_bytes;
        d.prepack_ms = prepack_ms;
        d.pso_summary = pso_summary_str;
        d.fallback_reason = last_fallback_reason;
        d.dequant_calls = dequant_calls;
        d.dequant_ffn_calls = dequant_ffn_calls;
        d.dequant_qkvg_calls = dequant_qkvg_calls;
        d.dequant_other_calls = dequant_other_calls;
        d.blit_calls = blit_calls;
        d.blit_bytes = blit_bytes;
        d.wait_count = wait_count;
        d.df2_gpu_selector_calls = df2_gpu_selector_calls;
        d.df2_chained_round_calls = df2_chained_round_calls;
        d.df2_attn_gqa_calls = df2_attn_gqa_calls;
        d.df2_attn_legacy_calls = df2_attn_legacy_calls;
        d.df2_pipelined_commits = df2_pipelined_commits_calls;
        d.df2_bf16_v2_calls = df2_bf16_v2_calls;
        d.df2_fused_conv_calls = df2_fused_conv_calls;
        d.df2_fused_k_ring_calls = df2_fused_k_ring_calls;
        d.lm_head_bn64_sg8_calls = lm_head_bn64_sg8_calls;
        d.light_gate_up_sg8_calls = light_gate_up_sg8_calls;
        d.light_gate_up_v2_calls = light_gate_up_v2_calls;
        d.light_linear_sg8_calls = light_linear_sg8_calls;
        d.light_int4_three_row_o_calls = light_int4_three_row_o_calls;
        d.light_int4_three_row_down_calls = light_int4_three_row_down_calls;
        d.light_int4_three_row_1sg_o_calls = light_int4_three_row_1sg_o_calls;
        d.light_int4_three_row_1sg_down_calls = light_int4_three_row_1sg_down_calls;
        d.light_int4_three_row_qkvg_calls = light_int4_three_row_qkvg_calls;
        d.light_int4_three_row_lm_calls = light_int4_three_row_lm_calls;
        d.light_linear_v2_calls = light_linear_v2_calls;
        d.light_qkvg_sg8_calls = light_qkvg_sg8_calls;
        d.light_qkvg_v2_calls = light_qkvg_v2_calls;
        d.light_prepack_gate_up_calls = light_prepack_gate_up_calls;
        d.light_prepack_linear_calls = light_prepack_linear_calls;
        d.light_prepack_qkvg_calls = light_prepack_qkvg_calls;
        d.light_prepack_weight_bytes = light_prepack_weight_bytes;
        d.light_df2_chained_calls = light_df2_chained_calls;
        d.tree_split_calls = tree_split_calls;
        d.tree_cpu_calls = tree_cpu_calls;
        d.tree_gpu_calls = tree_gpu_calls;
        d.tree_device_walks = tree_device_walks;
        d.tree_deferred_commits = tree_deferred_commits;
        d.tree_scalar_merges = tree_scalar_merges;
        d.light_target_verify_calls = light_target_verify_calls;
        d.w9_flat = w9_flat;
        d.w9_flat_calls = w9_flat_calls;
        d.w10_tile = w10_tile;
        d.w10_calls = w10_calls;
        d.mlp_panels = mg_mlp_panels_name(mlp_panels);
        d.mlp_panel_gate_calls = mlp_panel_gate_calls;
        d.mlp_panel_up_calls = mlp_panel_up_calls;
        d.mlp_panel_down_calls = mlp_panel_down_calls;
        d.mlp_panel_joined_calls = mlp_panel_joined_calls;
        d.mlp_panel_tail_calls = mlp_panel_tail_calls;
        d.w9_sg4 = w9_sg4;
        d.w9_sg4_calls = w9_sg4_calls;
        d.w9_direct = w9_direct;
        d.w9_direct_calls = w9_direct_calls;
        d.light_qkvg_fused_reduce_calls = light_qkvg_fused_reduce_calls;
        d.light_qkvg_fused_reduce_decode_calls = light_qkvg_fused_reduce_decode_calls;
        d.light_splitk_norm_fused_calls = light_splitk_norm_fused_calls;
        d.light_splitk_norm_fused_decode_calls = light_splitk_norm_fused_decode_calls;
        d.light_post_norm_tap_fused_calls = light_post_norm_tap_fused_calls;
        d.light_post_norm_tap_fused_decode_calls = light_post_norm_tap_fused_decode_calls;
        d.light_tap_copy_calls = light_tap_copy_calls;
        d.light_nvfp4_fast_alu_calls = light_nvfp4_fast_alu_calls;
        d.light_nvfp4_fast_alu_prefill_calls = light_nvfp4_fast_alu_prefill_calls;
        d.light_nvfp4_fast_alu_decode_calls = light_nvfp4_fast_alu_decode_calls;
        d.light_nvfp4_fast_alu_df2_calls = light_nvfp4_fast_alu_df2_calls;
        d.light_nvfp4_fast_alu_target_decode_calls = light_nvfp4_fast_alu_target_decode_calls;
        d.light_nvfp4_alu_v2_calls = light_nvfp4_alu_v2_calls;
        d.light_nvfp4_alu_v2_decode_calls = light_nvfp4_alu_v2_decode_calls;
        d.light_nvfp4_alu_v3_calls = light_nvfp4_alu_v3_calls;
        d.light_nvfp4_alu_v3_decode_calls = light_nvfp4_alu_v3_decode_calls;
        d.light_int4_subnorm_alu_calls = light_int4_subnorm_alu_calls;
        d.light_int4_subnorm_alu_decode_calls = light_int4_subnorm_alu_decode_calls;
        d.light_norm_2bar_calls = light_norm_2bar_calls;
        d.light_norm_2bar_decode_calls = light_norm_2bar_decode_calls;
        d.light_fast_argmax_calls = light_fast_argmax_calls;
        d.light_fast_argmax_decode_calls = light_fast_argmax_decode_calls;
        d.gpu_cb_ms = gpu_cb_ms;
        d.attn_gqa_sram32 = attn_gqa_sram32_calls;
        d.attn_gqa_devq64 = attn_gqa_devq64_calls;
        d.attn_gqa_splitkv = attn_gqa_splitkv_calls;
        d.gqa_balanced_split_calls = gqa_balanced_split_calls;
        d.attn_decode_legacy = attn_decode_legacy_calls;
        d.attn_decode_splitkv = attn_decode_splitkv_calls;
        d.attn_t1_gqa_calls = attn_t1_gqa_calls;
        d.attn_prefill_legacy = attn_prefill_legacy_calls;
        d.target_lm_head_calls = target_lm_head_calls;
        d.kv_only_chunks = kv_only_chunks;
        d.last_layer_kv_stop_chunks = last_layer_kv_stop_chunks;
        d.last_layer_kv_proj_chunks = last_layer_kv_proj_chunks;
        d.splits_req_min = attn_splits_req_min;
        d.splits_req_max = attn_splits_req_max;
        d.splits_act_min = attn_splits_act_min;
        d.splits_act_max = attn_splits_act_max;
        d.attn_fallback_summary = build_attn_fallback_summary();
    }

    bool final_layer_tapped_by_df2(const MuseGlimmerConfig& cfg) const {
        if (!df2_loaded || b_aux_taps == nil) return false;
        const int last_l = cfg.num_hidden_layers - 1;
        for (int id : df2_target_layer_ids) {
            if (id - 1 == last_l) return true;
        }
        return false;
    }

    void encode_last_layer_kv_stop(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights& lw,
                                   const MuseGlimmerConfig& cfg, uint32_t T, uint32_t start_pos,
                                   uint32_t slot_id, uint32_t Hq, uint32_t Hkv, uint32_t HD,
                                   uint32_t Qdim, uint32_t KVdim, uint32_t D, uint32_t cold_rows = 0) {
        MgQkRopeParams qkp{
            T, start_pos, Hq, Hkv, HD, lw.kv_cap, slot_id, lw.slot_stride,
            lw.rope_theta, cfg.rms_norm_eps, cfg.qk_scale_factor
        };
        const bool use_kv_proj = (kv_only_prefill_mode >= 3 && p_k_kv_write != nil &&
                                  (Qdim & 63u) == 0u && (KVdim & 63u) == 0u);
        if (use_kv_proj) {
            encode_linear(enc, T, d_norm, lw.k_proj, d_k, LinearCaller::Other, nil, nullptr, nullptr, false, cold_rows);
            encode_linear(enc, T, d_norm, lw.v_proj, d_v, LinearCaller::Other, nil, nullptr, nullptr, false, cold_rows);
            [enc setComputePipelineState:p_k_kv_write];
            [enc setBuffer:d_k offset:0 atIndex:0];
            [enc setBuffer:d_v offset:0 atIndex:1];
            [enc setBuffer:lw.k_cache offset:0 atIndex:2];
            [enc setBuffer:lw.v_cache offset:0 atIndex:3];
            [enc setBytes:&qkp length:sizeof(qkp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Hkv, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            if (trace_dispatch) {
                last_layer_kv_stop_chunks++;
                last_layer_kv_proj_chunks++;
            }
        } else {
            encode_qkvg(enc, T, lw, Qdim, KVdim, D, nullptr, false, cold_rows);
            [enc setComputePipelineState:p_qk];
            [enc setBuffer:d_q offset:0 atIndex:0];
            [enc setBuffer:d_k offset:0 atIndex:1];
            [enc setBuffer:d_v offset:0 atIndex:2];
            [enc setBuffer:lw.k_cache offset:0 atIndex:3];
            [enc setBuffer:lw.v_cache offset:0 atIndex:4];
            [enc setBytes:&qkp length:sizeof(qkp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            if (trace_dispatch) {
                last_layer_kv_stop_chunks++;
            }
        }
    }


    void encode_df2_attn(id<MTLComputeCommandEncoder> enc, uint32_t anchor_pos, uint32_t B,
                         size_t layer_idx, size_t slot_kv_off) {
        const uint32_t Hq = (uint32_t)df2_heads;
        const uint32_t Hkv = (uint32_t)df2_kv_heads;
        const uint32_t HD = (uint32_t)df2_head_dim;
        const uint32_t G = (Hkv > 0u && Hq >= Hkv && (Hq % Hkv) == 0u) ? (Hq / Hkv) : 0u;
        const bool can_f32_gqa = (df2_attn_gqa_kind == 2) && p_df2_attn_f32_gqa != nil &&
                                 HD == 128u && G > 0u && B > 0u && df2_kv_cap > 0;
        if (can_f32_gqa) {
            uint32_t sp = resolve_mg_df2_attn_f32_splits(anchor_pos, B, (uint32_t)df2_window);
            if (p_df2_attn_gqa_reduce == nil || df2_attn_part_ml == nil || df2_attn_part_o == nil ||
                df2_attn_part_max_splits == 0u) {
                sp = 1u;
            } else if (sp > df2_attn_part_max_splits) {
                sp = df2_attn_part_max_splits;
            }
            if (trace_dispatch) df2_attn_gqa_calls++;
            MgDf2AttnGqaParams gp{
                anchor_pos, B, (uint32_t)df2_kv_cap, (uint32_t)df2_window,
                Hq, Hkv, HD, sp, 1u
            };
            id<MTLBuffer> part_ml_b = (sp > 1u) ? df2_attn_part_ml : df2_q;
            id<MTLBuffer> part_o_b = (sp > 1u) ? df2_attn_part_o : df2_q;
            [enc setComputePipelineState:p_df2_attn_f32_gqa];
            [enc setBuffer:df2_q offset:0 atIndex:0];
            [enc setBuffer:df2_k offset:0 atIndex:1];
            [enc setBuffer:df2_v offset:0 atIndex:2];
            [enc setBuffer:df2_k_cache[layer_idx] offset:slot_kv_off atIndex:3];
            [enc setBuffer:df2_v_cache[layer_idx] offset:slot_kv_off atIndex:4];
            [enc setBuffer:df2_attn_out offset:0 atIndex:5];
            [enc setBuffer:part_ml_b offset:0 atIndex:6];
            [enc setBuffer:part_o_b offset:0 atIndex:7];
            [enc setBytes:&gp length:sizeof(gp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((Hq + 3u) / 4u, B, sp)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (sp > 1u) {
                [enc setComputePipelineState:p_df2_attn_gqa_reduce];
                [enc setBuffer:df2_attn_part_ml offset:0 atIndex:0];
                [enc setBuffer:df2_attn_part_o offset:0 atIndex:1];
                [enc setBuffer:df2_attn_out offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((Hq + 3u) / 4u, B, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        const bool can_gqa = (df2_attn_gqa_kind == 1) && df2_attn_gqa_enabled && metal4_lib && p_df2_attn_gqa != nil &&
                             HD == 128u && G > 0u && G <= 32u && (32u % G) == 0u &&
                             B > 0u && df2_kv_cap > 0;
        if (can_gqa) {
            uint32_t sp = resolve_mg_df2_attn_gqa_splits(anchor_pos, B, (uint32_t)df2_window);
            if (p_df2_attn_gqa_reduce == nil || df2_attn_part_ml == nil || df2_attn_part_o == nil ||
                df2_attn_part_max_splits == 0u) {
                sp = 1u;
            } else if (sp > df2_attn_part_max_splits) {
                sp = df2_attn_part_max_splits;
            }
            if (trace_dispatch) df2_attn_gqa_calls++;
            const uint32_t B_t = 32u / G;
            MgDf2AttnGqaParams gp{
                anchor_pos, B, (uint32_t)df2_kv_cap, (uint32_t)df2_window,
                Hq, Hkv, HD, sp, 1u
            };
            id<MTLBuffer> part_ml_b = (sp > 1u) ? df2_attn_part_ml : df2_q;
            id<MTLBuffer> part_o_b = (sp > 1u) ? df2_attn_part_o : df2_q;
            [enc setComputePipelineState:p_df2_attn_gqa];
            [enc setBuffer:df2_q offset:0 atIndex:0];
            [enc setBuffer:df2_k offset:0 atIndex:1];
            [enc setBuffer:df2_v offset:0 atIndex:2];
            [enc setBuffer:df2_k_cache[layer_idx] offset:slot_kv_off atIndex:3];
            [enc setBuffer:df2_v_cache[layer_idx] offset:slot_kv_off atIndex:4];
            [enc setBuffer:df2_attn_out offset:0 atIndex:5];
            [enc setBuffer:part_ml_b offset:0 atIndex:6];
            [enc setBuffer:part_o_b offset:0 atIndex:7];
            [enc setBytes:&gp length:sizeof(gp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(Hkv, (B + B_t - 1u) / B_t, sp)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (sp > 1u) {
                [enc setComputePipelineState:p_df2_attn_gqa_reduce];
                [enc setBuffer:df2_attn_part_ml offset:0 atIndex:0];
                [enc setBuffer:df2_attn_part_o offset:0 atIndex:1];
                [enc setBuffer:df2_attn_out offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((Hq + 3u) / 4u, B, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        if (trace_dispatch) df2_attn_legacy_calls++;
        Df2DraftAttnParams dap{anchor_pos, B, (uint32_t)df2_kv_cap, 1u,
                               (uint32_t)df2_window, Hq, Hkv, HD};
        [enc setComputePipelineState:p_df2_attn];
        [enc setBuffer:df2_q offset:0 atIndex:0];
        [enc setBuffer:df2_k offset:0 atIndex:1];
        [enc setBuffer:df2_v offset:0 atIndex:2];
        [enc setBuffer:df2_k_cache[layer_idx] offset:slot_kv_off atIndex:3];
        [enc setBuffer:df2_v_cache[layer_idx] offset:slot_kv_off atIndex:4];
        [enc setBuffer:df2_attn_out offset:0 atIndex:5];
        [enc setBytes:&dap length:sizeof(dap) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    bool can_use_df2_bf16_v2(uint32_t M, uint32_t N, uint32_t K) const {
        if (!df2_fusion_enabled || M == 0u || M > 16u || N == 0u || K == 0u || (K & 15u) != 0u) return false;
        if (M <= 8u) return p_bf16_linear_v2_sg8 != nil;
        return p_bf16_linear_v2_sg16 != nil;
    }

    bool encode_bf16_v2_linear(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> X,
                               id<MTLBuffer> W, id<MTLBuffer> Y, uint32_t M, uint32_t N, uint32_t K,
                               bool allow_defer_reduce, uint32_t& out_splits,
                               id<MTLBuffer> __strong& out_partial) {
        if (!can_use_df2_bf16_v2(M, N, K)) return false;
        id<MTLComputePipelineState> pso = (M <= 8u) ? p_bf16_linear_v2_sg8 : p_bf16_linear_v2_sg16;
        uint32_t sp = mg_select_v2_linear_splits(M, N, K);
        if (!allow_defer_reduce && sp > 1u && p_splitk_reduce == nil) sp = 1u;
        const uint32_t split_stride = M * N;
        if (sp > 1u) ensure_splitk_floats((size_t)sp * (size_t)split_stride);
        MgBf16V2LinearParams lp{M, N, K, sp, split_stride};
        [enc setComputePipelineState:pso];
        [enc setBuffer:X offset:0 atIndex:0];
        [enc setBuffer:W offset:0 atIndex:1];
        [enc setBuffer:Y offset:0 atIndex:2];
        [enc setBuffer:(sp > 1u ? d_splitk_buf : Y) offset:0 atIndex:3];
        [enc setBytes:&lp length:sizeof(lp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, 1u, sp)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        if (trace_dispatch) df2_bf16_v2_calls++;
        out_splits = sp;
        out_partial = (sp > 1u) ? d_splitk_buf : nil;
        if (!allow_defer_reduce && sp > 1u) {
            MgSplitKReduceParams rp{M * N, split_stride, sp, 0u};
            [enc setComputePipelineState:p_splitk_reduce];
            [enc setBuffer:d_splitk_buf offset:0 atIndex:0];
            [enc setBuffer:Y offset:0 atIndex:1];
            [enc setBytes:&rp length:sizeof(rp) atIndex:2];
            uint32_t n4 = (M * N + 3u) / 4u;
            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        return true;
    }

    void encode_df2_conv_proj_and_conv0(id<MTLComputeCommandEncoder> enc,
                                        id<MTLBuffer> x_in, id<MTLBuffer> conv_proj_w,
                                        id<MTLBuffer> conv_base0, id<MTLBuffer> dyn_bf,
                                        id<MTLBuffer> xc_out, uint32_t B, uint32_t D,
                                        uint32_t group_size, uint32_t dyn_dim) {
        const bool can_fuse = df2_fusion_enabled && p_df2_splitk_reduce_conv0 != nil &&
                              group_size > 0u && (D % group_size) == 0u &&
                              dyn_dim == 4u * (D / group_size);
        uint32_t sp = 1u;
        id<MTLBuffer> partial = nil;
        if (can_fuse && encode_bf16_v2_linear(enc, x_in, conv_proj_w, dyn_bf, B, dyn_dim, D,
                                              true, sp, partial)) {
            const uint32_t nG = D / group_size;
            MgDf2ReduceConv0Params rcp{B, D, group_size, nG, sp, B * dyn_dim};
            [enc setComputePipelineState:p_df2_splitk_reduce_conv0];
            [enc setBuffer:(sp > 1u ? partial : x_in) offset:0 atIndex:0];
            [enc setBuffer:dyn_bf offset:0 atIndex:1];
            [enc setBuffer:x_in offset:0 atIndex:2];
            [enc setBuffer:conv_base0 offset:0 atIndex:3];
            [enc setBuffer:xc_out offset:0 atIndex:4];
            [enc setBytes:&rcp length:sizeof(rcp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((B * nG + 15u) / 16u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            if (trace_dispatch) df2_fused_conv_calls++;
            return;
        }
        encode_bf16_linear(enc, x_in, conv_proj_w, dyn_bf, B, dyn_dim, D);
        Df2ConvParams cv0{B, D, group_size, 0u};
        [enc setComputePipelineState:p_df2_conv];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:conv_base0 offset:0 atIndex:1];
        [enc setBuffer:dyn_bf offset:0 atIndex:2];
        [enc setBuffer:xc_out offset:0 atIndex:3];
        [enc setBytes:&cv0 length:sizeof(cv0) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_df2_commit_context(id<MTLComputeCommandEncoder> enc, const PendingDf2Commit& pc) {
        if (!df2_loaded || !b_aux_taps || pc.count <= 0)
            throw std::runtime_error("Metal DF2 commit missing taps or rows");
        const uint32_t T = (uint32_t)pc.count;
        if (pc.cold_rows && trace_dispatch) {
            if (pc.cold_rows == kMgReuseChunk)
                fprintf(stderr, "[mg-short-tile-df2] pos=%d rows=%u\n", pc.start_pos, T);
            else
                fprintf(stderr, "[mg-short-final-df2] pos=%d rows=%u cold=%u\n", pc.start_pos, T, pc.cold_rows);
        }
        const uint32_t D = (uint32_t)df2_hidden;
        const uint32_t n_taps = (uint32_t)df2_target_layer_ids.size();
        const uint32_t kv_dim = (uint32_t)(df2_kv_heads * df2_head_dim);
        const uint32_t stack_stride = uint32_t(df2_aux_stride) * D;
        const size_t aux_byte_off = (size_t)pc.aux_tok_offset * (size_t)D * 2u;
        const size_t slot_kv_off = (size_t)pc.slot_id * (size_t)df2_kv_cap * (size_t)kv_dim * 2u;

        Q4Df2ConcatParams cp{T, D, stack_stride, n_taps};
        [enc setComputePipelineState:p_df2_concat_taps];
        [enc setBuffer:b_aux_taps offset:aux_byte_off atIndex:0];
        [enc setBuffer:df2_ctx_cat offset:0 atIndex:1];
        [enc setBytes:&cp length:sizeof(cp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n_taps * D, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_linear(enc, T, df2_ctx_cat, df2_fc, df2_ctx_fc, LinearCaller::Df2Ctx, nil, nullptr, nullptr, false, pc.cold_rows);

        Df2RmsParams rp{T, D, df2_eps};
        [enc setComputePipelineState:p_df2_rmsnorm];
        [enc setBuffer:df2_ctx_fc offset:0 atIndex:0];
        [enc setBuffer:df2_hidden_norm offset:0 atIndex:1];
        [enc setBuffer:df2_ctx_norm offset:0 atIndex:2];
        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const bool use_fused_k_ring = df2_fusion_enabled && p_df2_k_rope_store_ring_kv != nil &&
                                      df2_kv_cap > 0 && df2_head_dim > 0 && (df2_head_dim / 2) <= 1024;
        for (int l = 0; l < df2_num_layers; ++l) {
            const auto& dlw = df2_layers[(size_t)l];
            MetalNvfp4Weight w_none{nil, nil, 0u, D, 1.0f, false};
            if (!try_encode_df2_qkv_or_kv(enc, T, df2_ctx_norm,
                                          w_none, dlw.k_proj, dlw.v_proj,
                                          nil, df2_ctx_k, df2_ctx_v, D)) {
                encode_linear(enc, T, df2_ctx_norm, dlw.k_proj, df2_ctx_k, LinearCaller::Df2Ctx, nil, nullptr, nullptr, false, pc.cold_rows);
                encode_linear(enc, T, df2_ctx_norm, dlw.v_proj, df2_ctx_v, LinearCaller::Df2Ctx, nil, nullptr, nullptr, false, pc.cold_rows);
            }

            if (use_fused_k_ring) {
                MgDf2KRopeRingParams krp{(uint32_t)pc.start_pos, T, (uint32_t)df2_kv_heads,
                                         (uint32_t)df2_head_dim, (uint32_t)df2_kv_cap,
                                         df2_rope_theta, df2_eps};
                [enc setComputePipelineState:p_df2_k_rope_store_ring_kv];
                [enc setBuffer:df2_ctx_k offset:0 atIndex:0];
                [enc setBuffer:df2_ctx_v offset:0 atIndex:1];
                [enc setBuffer:df2_k_cache[(size_t)l] offset:slot_kv_off atIndex:2];
                [enc setBuffer:df2_v_cache[(size_t)l] offset:slot_kv_off atIndex:3];
                [enc setBuffer:dlw.k_norm offset:0 atIndex:4];
                [enc setBytes:&krp length:sizeof(krp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)df2_kv_heads, T, 1)
                    threadsPerThreadgroup:MTLSizeMake(std::max<uint32_t>(32u, (uint32_t)(df2_head_dim / 2)), 1, 1)];
                if (trace_dispatch) df2_fused_k_ring_calls++;
            } else {
                Df2QkRopeParams qrp{(uint32_t)pc.start_pos, T, (uint32_t)df2_kv_heads,
                                    (uint32_t)df2_head_dim, df2_rope_theta, df2_eps};
                [enc setComputePipelineState:p_df2_qk_rope];
                [enc setBuffer:df2_ctx_k offset:0 atIndex:0];
                [enc setBuffer:dlw.k_norm offset:0 atIndex:1];
                [enc setBytes:&qrp length:sizeof(qrp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)df2_kv_heads, T, 1)
                    threadsPerThreadgroup:MTLSizeMake((uint32_t)(df2_head_dim / 2), 1, 1)];

                Q4Df2RingKvParams rkp{T, (uint32_t)pc.start_pos, (uint32_t)df2_kv_cap, kv_dim};
                uint32_t n_kv = T * kv_dim;
                [enc setComputePipelineState:p_df2_store_ring_kv];
                [enc setBuffer:df2_ctx_k offset:0 atIndex:0];
                [enc setBuffer:df2_ctx_v offset:0 atIndex:1];
                [enc setBuffer:df2_k_cache[(size_t)l] offset:slot_kv_off atIndex:2];
                [enc setBuffer:df2_v_cache[(size_t)l] offset:slot_kv_off atIndex:3];
                [enc setBytes:&rkp length:sizeof(rkp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((n_kv + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
    }

    // A failed command is fatal to the worker. Do not retry a descriptor
    // after a fused forward may already have overwritten its source taps.
    void encode_pending_df2_commit(id<MTLComputeCommandEncoder> enc) {
        if (!pending_df2_commit.valid) return;
        const auto pc = pending_df2_commit;
        pending_df2_commit.valid = false;
        encode_df2_commit_context(enc, pc);
        if (trace_dispatch) df2_pipelined_commits_calls++;
    }

    void submit_df2_commit(const PendingDf2Commit& pc) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = mg_checked_compute(cb, "Metal DF2 commit");
            encode_df2_commit_context(enc, pc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            record_cb_completed(cb);
            mg_require_completed(cb, "Metal DF2 commit");
        }
    }

    void flush_pending_df2_commit() {
        if (!pending_df2_commit.valid) return;
        const auto pc = pending_df2_commit;
        pending_df2_commit.valid = false;
        submit_df2_commit(pc);
    }

    int encode_df2_draft_to_topk(id<MTLComputeCommandEncoder> enc, const MuseGlimmerConfig& cfg,
                                 int32_t anchor_tok, int anchor_pos, int num_draft, int slot_id,
                                 bool verify8 = false) {
        const uint32_t B = (uint32_t)std::min(num_draft + 1, df2_block);
        const int nd = (int)B - 1;
        const uint32_t D = (uint32_t)df2_hidden;
        const uint32_t I = (uint32_t)df2_inter;
        const uint32_t kv_dim = (uint32_t)(df2_kv_heads * df2_head_dim);
        const uint32_t dyn_dim = 4u * (D / (uint32_t)df2_group_size);
        const size_t slot_kv_off = (size_t)slot_id * (size_t)df2_kv_cap * (size_t)kv_dim * 2u;

        int32_t* tids = reinterpret_cast<int32_t*>(df2_tok_ids.contents);
        tids[0] = anchor_tok;
        for (uint32_t i = 1u; i < B; ++i) tids[i] = df2_mask_id;

        MgEmbedParams ep{B, D, (uint32_t)cfg.vocab_size, embed_tokens.gscale, -1.0f};
        [enc setComputePipelineState:(embed_tokens.is_int4 ? int4_psos.p_embed : p_embed)];
        [enc setBuffer:df2_tok_ids offset:0 atIndex:0];
        [enc setBuffer:embed_tokens.fp4 offset:0 atIndex:1];
        [enc setBuffer:embed_tokens.sc offset:0 atIndex:2];
        [enc setBuffer:df2_res offset:0 atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const bool use_conv_fuse = df2_fusion_enabled && p_df2_conv1_add_rmsnorm != nil &&
                                   df2_num_layers > 0 && df2_group_size > 0 &&
                                   (D % (uint32_t)df2_group_size) == 0u && nd > 0;
        Df2RmsParams erp{B, D, df2_eps};
        if (use_conv_fuse) {
            [enc setComputePipelineState:p_df2_rmsnorm];
            [enc setBuffer:df2_res offset:0 atIndex:0];
            [enc setBuffer:df2_layers[0].input_ln offset:0 atIndex:1];
            [enc setBuffer:df2_x offset:0 atIndex:2];
            [enc setBytes:&erp length:sizeof(erp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        for (int i = 0; i < df2_num_layers; ++i) {
            const auto& dlw = df2_layers[(size_t)i];
            if (!use_conv_fuse) {
                [enc setComputePipelineState:p_df2_rmsnorm];
                [enc setBuffer:df2_res offset:0 atIndex:0];
                [enc setBuffer:dlw.input_ln offset:0 atIndex:1];
                [enc setBuffer:df2_x offset:0 atIndex:2];
                [enc setBytes:&erp length:sizeof(erp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            encode_df2_conv_proj_and_conv0(enc, df2_x, dlw.attn_conv_proj, dlw.attn_conv_base,
                                           df2_dyn, df2_xc, B, D, (uint32_t)df2_group_size, dyn_dim);

            if (!try_encode_df2_qkv_or_kv(enc, B, df2_xc, dlw.q_proj, dlw.k_proj, dlw.v_proj,
                                          df2_q, df2_k, df2_v, D)) {
                encode_linear(enc, B, df2_xc, dlw.q_proj, df2_q, LinearCaller::Df2Draft);
                encode_linear(enc, B, df2_xc, dlw.k_proj, df2_k, LinearCaller::Df2Draft);
                encode_linear(enc, B, df2_xc, dlw.v_proj, df2_v, LinearCaller::Df2Draft);
            }

            if (((verify_v2_min_m > 0u && B >= verify_v2_min_m) ||
                 (df2_fused_linear_enabled && B >= 1u)) && p_df2_qk_rope_fused != nil) {
                Df2QkRopeFusedParams qrp{(uint32_t)anchor_pos, B, (uint32_t)df2_heads,
                                         (uint32_t)df2_kv_heads, (uint32_t)df2_head_dim,
                                         df2_rope_theta, df2_eps};
                [enc setComputePipelineState:p_df2_qk_rope_fused];
                [enc setBuffer:df2_q offset:0 atIndex:0];
                [enc setBuffer:df2_k offset:0 atIndex:1];
                [enc setBuffer:dlw.q_norm offset:0 atIndex:2];
                [enc setBuffer:dlw.k_norm offset:0 atIndex:3];
                [enc setBytes:&qrp length:sizeof(qrp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)(df2_heads + df2_kv_heads), B, 1)
                    threadsPerThreadgroup:MTLSizeMake(std::max<uint32_t>(32u, (uint32_t)(df2_head_dim / 2)), 1, 1)];
                if (trace_dispatch) df2_qk_rope_fused_calls++;
            } else {
                Df2QkRopeParams qrp_q{(uint32_t)anchor_pos, B, (uint32_t)df2_heads,
                                      (uint32_t)df2_head_dim, df2_rope_theta, df2_eps};
                [enc setComputePipelineState:p_df2_qk_rope];
                [enc setBuffer:df2_q offset:0 atIndex:0];
                [enc setBuffer:dlw.q_norm offset:0 atIndex:1];
                [enc setBytes:&qrp_q length:sizeof(qrp_q) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)df2_heads, B, 1)
                    threadsPerThreadgroup:MTLSizeMake((uint32_t)(df2_head_dim / 2), 1, 1)];

                Df2QkRopeParams qrp_k{(uint32_t)anchor_pos, B, (uint32_t)df2_kv_heads,
                                      (uint32_t)df2_head_dim, df2_rope_theta, df2_eps};
                [enc setComputePipelineState:p_df2_qk_rope];
                [enc setBuffer:df2_k offset:0 atIndex:0];
                [enc setBuffer:dlw.k_norm offset:0 atIndex:1];
                [enc setBytes:&qrp_k length:sizeof(qrp_k) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((uint32_t)df2_kv_heads, B, 1)
                    threadsPerThreadgroup:MTLSizeMake((uint32_t)(df2_head_dim / 2), 1, 1)];
            }

            encode_df2_attn(enc, (uint32_t)anchor_pos, B, (size_t)i, slot_kv_off);

            encode_linear(enc, B, df2_attn_out, dlw.o_proj, df2_proj_out, LinearCaller::Df2Draft);

            if (use_conv_fuse) {
                MgDf2ConvAddRmsParams carp{B, D, (uint32_t)df2_group_size, df2_eps, 0u, 0u, df2_gains.attention(i)};
                [enc setComputePipelineState:p_df2_conv1_add_rmsnorm];
                [enc setBuffer:df2_proj_out offset:0 atIndex:0];
                [enc setBuffer:dlw.attn_conv_base offset:(size_t)2u * (size_t)D * 2u atIndex:1];
                [enc setBuffer:df2_dyn offset:0 atIndex:2];
                [enc setBuffer:df2_res offset:0 atIndex:3];
                [enc setBuffer:dlw.post_ln offset:0 atIndex:4];
                [enc setBuffer:df2_x offset:0 atIndex:5];
                [enc setBytes:&carp length:sizeof(carp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (trace_dispatch) df2_fused_conv_calls++;
            } else {
                Df2ConvParams cv1{B, D, (uint32_t)df2_group_size, 1u};
                [enc setComputePipelineState:p_df2_conv];
                [enc setBuffer:df2_proj_out offset:0 atIndex:0];
                [enc setBuffer:dlw.attn_conv_base offset:(size_t)2u * (size_t)D * 2u atIndex:1];
                [enc setBuffer:df2_dyn offset:0 atIndex:2];
                [enc setBuffer:df2_xc offset:0 atIndex:3];
                [enc setBytes:&cv1 length:sizeof(cv1) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                MgDf2AddRmsParams add_rms{B, D, df2_eps, df2_gains.attention(i)};
                [enc setComputePipelineState:p_df2_add_rmsnorm];
                [enc setBuffer:df2_xc offset:0 atIndex:0];
                [enc setBuffer:df2_res offset:0 atIndex:1];
                [enc setBuffer:dlw.post_ln offset:0 atIndex:2];
                [enc setBuffer:df2_x offset:0 atIndex:3];
                [enc setBytes:&add_rms length:sizeof(add_rms) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            encode_df2_conv_proj_and_conv0(enc, df2_x, dlw.mlp_conv_proj, dlw.mlp_conv_base,
                                           df2_dyn, df2_xc, B, D, (uint32_t)df2_group_size, dyn_dim);

            if (!try_encode_df2_gate_up(enc, B, df2_xc, dlw.gate_proj, dlw.up_proj, df2_mlp_g, I, D,
                                        dlw.gate_up_pair_packed, dlw.gate_up_pair_layout,
                                        verify8 && num_draft == 7 && slot_id == 0 && (!tree || tree->rows == 8))) {
                encode_linear(enc, B, df2_xc, dlw.gate_proj, df2_mlp_g, LinearCaller::Df2Draft);
                encode_linear(enc, B, df2_xc, dlw.up_proj, df2_mlp_u, LinearCaller::Df2Draft);
                {
                    MgSwigluParams sp{B * I};
                    uint32_t n4 = (B * I + 3u) / 4u;
                    [enc setComputePipelineState:p_swiglu];
                    [enc setBuffer:df2_mlp_g offset:0 atIndex:0];
                    [enc setBuffer:df2_mlp_u offset:0 atIndex:1];
                    [enc setBuffer:df2_mlp_g offset:0 atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            encode_linear(enc, B, df2_mlp_g, dlw.down_proj, df2_proj_out, LinearCaller::Df2Draft);

            if (use_conv_fuse) {
                const bool is_last = (i + 1 == df2_num_layers);
                MgDf2ConvAddRmsParams carp{B, D, (uint32_t)df2_group_size, df2_eps,
                                           is_last ? 1u : 0u, 1u, df2_gains.mlp(i)};
                id<MTLBuffer> next_ln = is_last ? df2_final_norm : df2_layers[(size_t)(i + 1)].input_ln;
                [enc setComputePipelineState:p_df2_conv1_add_rmsnorm];
                [enc setBuffer:df2_proj_out offset:0 atIndex:0];
                [enc setBuffer:dlw.mlp_conv_base offset:(size_t)2u * (size_t)D * 2u atIndex:1];
                [enc setBuffer:df2_dyn offset:0 atIndex:2];
                [enc setBuffer:df2_res offset:0 atIndex:3];
                [enc setBuffer:next_ln offset:0 atIndex:4];
                [enc setBuffer:df2_x offset:0 atIndex:5];
                [enc setBytes:&carp length:sizeof(carp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (trace_dispatch) df2_fused_conv_calls++;
            } else {
                Df2ConvParams cv1{B, D, (uint32_t)df2_group_size, 1u};
                [enc setComputePipelineState:p_df2_conv];
                [enc setBuffer:df2_proj_out offset:0 atIndex:0];
                [enc setBuffer:dlw.mlp_conv_base offset:(size_t)2u * (size_t)D * 2u atIndex:1];
                [enc setBuffer:df2_dyn offset:0 atIndex:2];
                [enc setBuffer:df2_xc offset:0 atIndex:3];
                [enc setBytes:&cv1 length:sizeof(cv1) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                MgDf2AddParams ap{B * D, df2_gains.mlp(i)};
                [enc setComputePipelineState:p_bf16_add_inplace];
                [enc setBuffer:df2_res offset:0 atIndex:0];
                [enc setBuffer:df2_xc offset:0 atIndex:1];
                [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((B * D + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        if (!use_conv_fuse) {
            Df2RmsParams nrp{(uint32_t)nd, D, df2_eps};
            [enc setComputePipelineState:p_df2_rmsnorm];
            [enc setBuffer:df2_res offset:(size_t)D * 2u atIndex:0];
            [enc setBuffer:df2_final_norm offset:0 atIndex:1];
            [enc setBuffer:df2_x offset:0 atIndex:2];
            [enc setBytes:&nrp length:sizeof(nrp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)nd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        encode_lm_head_buf(enc, df2_x, df2_logits_f32, (uint32_t)nd, cfg, 1.0f, 0.0f);
        {
            uint32_t sel_sp = 1u;
            id<MTLBuffer> sel_part = nil;
            if (!encode_bf16_v2_linear(enc, df2_x, df2_sel_hproj, df2_h_sel,
                                       (uint32_t)nd, (uint32_t)df2_sel_rank, D,
                                       false, sel_sp, sel_part)) {
                encode_bf16_linear(enc, df2_x, df2_sel_hproj, df2_h_sel,
                                   (uint32_t)nd, (uint32_t)df2_sel_rank, D);
            }
        }

        Df2TopKSplitParams tksp{(uint32_t)nd, (uint32_t)cfg.vocab_size, 32u};
        [enc setComputePipelineState:p_df2_topk16_split];
        [enc setBuffer:df2_logits_f32 offset:0 atIndex:0];
        [enc setBuffer:df2_part_v offset:0 atIndex:1];
        [enc setBuffer:df2_part_i offset:0 atIndex:2];
        [enc setBytes:&tksp length:sizeof(tksp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(32u, (uint32_t)nd, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_df2_topk16_merge];
        [enc setBuffer:df2_part_v offset:0 atIndex:0];
        [enc setBuffer:df2_part_i offset:0 atIndex:1];
        [enc setBuffer:df2_top_v offset:0 atIndex:2];
        [enc setBuffer:df2_top_i offset:0 atIndex:3];
        [enc setBytes:&tksp length:sizeof(tksp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)nd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return nd;
    }

    struct TapWriteResult {
        bool wrote_tap = false;
        uint32_t row_offset = 0u;
        uint32_t row_count = 0u;
        size_t tap_off = 0u;
    };

    TapWriteResult encode_post_norm_epilogue(id<MTLComputeCommandEncoder> enc, const MuseGlimmerConfig& cfg,
                                             uint32_t T, uint32_t D, const DeferredSplitK& def,
                                             id<MTLBuffer> post_w, bool do_pre_norm,
                                             uint32_t next_centered, id<MTLBuffer> next_w,
                                             bool has_single_tap, size_t tap_off) {
        const bool can_fuse_tap = (has_single_tap && (tap_norm_fusion_enabled || splitk_norm_fusion_enabled) &&
                                   p_splitk_post_pre != nil && D > 0u &&
                                   (D & 3u) == 0u && D <= 8192u && (tap_off & 7u) == 0u);
        if (def.deferred || can_fuse_tap || def.preload_m8) {
            auto post = def.preload_m8 ? int4_psos.p_preload_m8 : p_splitk_post_pre;
            MgSplitKPostNormParams spnp{
                T, D, def.deferred ? def.num_splits : 1u, def.split_stride,
                cfg.post_norm_eps, cfg.rms_norm_eps, next_centered,
                do_pre_norm ? 1u : 0u, can_fuse_tap ? 1u : 0u, 0u
            };
            [enc setComputePipelineState:post];
            [enc setBuffer:((def.deferred && d_splitk_buf != nil) ? d_splitk_buf : d_sub_out) offset:0 atIndex:0];
            [enc setBuffer:d_sub_out offset:0 atIndex:1];
            [enc setBuffer:post_w offset:0 atIndex:2];
            [enc setBuffer:d_hidden offset:0 atIndex:3];
            [enc setBuffer:(do_pre_norm ? next_w : post_w) offset:0 atIndex:4];
            [enc setBuffer:d_norm offset:0 atIndex:5];
            [enc setBuffer:(can_fuse_tap ? b_aux_taps : d_hidden)
                    offset:(can_fuse_tap ? tap_off : 0u)
                   atIndex:6];
            [enc setBytes:&spnp length:sizeof(spnp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            record_pso_dispatch(post);
            if (def.preload_m8 && trace_dispatch) fprintf(stderr, "[mg-eight-norm] preload\n");
            if (def.deferred) {
                light_splitk_norm_fused_calls++;
                if (in_decode_phase) light_splitk_norm_fused_decode_calls++;
            }
            if (can_fuse_tap) {
                light_post_norm_tap_fused_calls++;
                if (in_decode_phase) light_post_norm_tap_fused_decode_calls++;
                return TapWriteResult{true, 0u, T, tap_off};
            }
            return TapWriteResult{};
        }
        MgPostNormResParams pnp{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, next_centered};
        if (do_pre_norm) {
            [enc setComputePipelineState:p_post_pre];
            [enc setBuffer:d_sub_out offset:0 atIndex:0];
            [enc setBuffer:post_w offset:0 atIndex:1];
            [enc setBuffer:d_hidden offset:0 atIndex:2];
            [enc setBuffer:next_w offset:0 atIndex:3];
            [enc setBuffer:d_norm offset:0 atIndex:4];
            [enc setBytes:&pnp length:sizeof(pnp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            record_pso_dispatch(p_post_pre);
        } else {
            [enc setComputePipelineState:p_post_res];
            [enc setBuffer:d_sub_out offset:0 atIndex:0];
            [enc setBuffer:post_w offset:0 atIndex:1];
            [enc setBuffer:d_hidden offset:0 atIndex:2];
            [enc setBytes:&pnp length:sizeof(pnp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            record_pso_dispatch(p_post_res);
        }
        return TapWriteResult{};
    }

    // Keep the unmodified projection and reduction choices for this width.
    // The live target ring is read-only until a validated path is committed.
    void encode_tree_attention(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights& w,
                               const MuseGlimmerConfig& cfg, uint32_t pos, size_t layer) {
        auto& x = *tree;
        const uint32_t rows = x.rows, window = w.is_sliding ? cfg.sliding_window : 0;
        const auto plan = make_attn_plan(w, cfg, rows, pos, 32, 2, 128, gqa_attn_mode);
        const bool devq = plan.kernel == MgAttnKernel::GqaDevq64;
        const bool gqa = devq || plan.kernel == MgAttnKernel::GqaSram32;
        const uint32_t splits = plan.splits_actual, grouped = devq;
        if ((!gqa && plan.kernel != MgAttnKernel::LegacyDecode) || !splits ||
            (splits > 1 && (!plan.uses_reduce || size_t(rows) * splits > attn_scratch_records_per_head(32))))
            throw std::logic_error("unsupported tree attention partition");
        record_attn_plan_trace(plan);
        const size_t off = layer * x.layer_bytes();
        MgQkRopeParams qk{rows, pos, 32, 2, 128, w.kv_cap, 0, w.slot_stride,
                          w.rope_theta, cfg.rms_norm_eps, cfg.qk_scale_factor};
        [enc setComputePipelineState:x.qk];
        [enc setBuffer:d_q offset:0 atIndex:0];
        [enc setBuffer:d_k offset:0 atIndex:1];
        [enc setBuffer:d_v offset:0 atIndex:2];
        [enc setBuffer:x.k offset:off atIndex:3];
        [enc setBuffer:x.v offset:off atIndex:4];
        [enc setBytes:&qk length:sizeof(qk) atIndex:5];
        [enc setBuffer:x.paths offset:0 atIndex:6];
        [enc setBuffer:d_q_gqa offset:0 atIndex:7];
        [enc setBytes:&grouped length:sizeof(grouped) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(34, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        const auto bind_path = [&](int first) {
            [enc setBuffer:x.paths offset:0 atIndex:first];
            [enc setBuffer:x.k offset:off atIndex:first+1];
            [enc setBuffer:x.v offset:off atIndex:first+2];
        };
        const auto reduce = [&](id<MTLComputePipelineState> pipeline, const auto& params) {
            [enc setComputePipelineState:pipeline];
            [enc setBuffer:d_attn_part_ml offset:0 atIndex:0];
            [enc setBuffer:d_attn_part_o offset:0 atIndex:1];
            [enc setBuffer:d_gate offset:0 atIndex:2];
            [enc setBuffer:d_attn_out offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(8, rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };
        if (gqa) {
            MgAttnGqaParams a{w.slot_stride, rows, pos, 32, 2, 128, w.kv_cap, window,
                              0, splits, rows, gqa_balanced_split_enabled ? 1u : 0u, 0};
            auto attention = devq ? x.devq : x.sram;
            const bool absolute = canonical_gqa && rows == 8;
            if (absolute) {
                check_canonical_gqa(w, plan, pos, window, rows, true);
                attention = devq ? canonical_gqa->tree_devq : canonical_gqa->tree_sram;
            }
            [enc setComputePipelineState:attention];
            [enc setBuffer:(devq ? d_q_gqa : d_q) offset:0 atIndex:0];
            [enc setBuffer:d_gate offset:0 atIndex:1];
            [enc setBuffer:w.k_cache offset:0 atIndex:2];
            [enc setBuffer:w.v_cache offset:0 atIndex:3];
            [enc setBuffer:d_attn_out offset:0 atIndex:4];
            [enc setBuffer:(absolute && splits == 1 ? d_q : d_attn_part_ml) offset:0 atIndex:5];
            [enc setBuffer:(absolute && splits == 1 ? d_q : d_attn_part_o) offset:0 atIndex:6];
            [enc setBytes:&a length:sizeof(a) atIndex:7];
            bind_path(8);
            [enc dispatchThreadgroups:MTLSizeMake(2, rows, splits) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (splits > 1) reduce(p_attn_gqa_reduce, a);
        } else if (splits > 1) {
            MgAttnSplitKvParams a{w.slot_stride, rows, pos, 32, 2, 128, w.kv_cap, window, 0, splits, 0};
            [enc setComputePipelineState:x.split];
            [enc setBuffer:d_q offset:0 atIndex:0];
            [enc setBuffer:w.k_cache offset:0 atIndex:1];
            [enc setBuffer:w.v_cache offset:0 atIndex:2];
            [enc setBuffer:d_attn_part_ml offset:0 atIndex:3];
            [enc setBuffer:d_attn_part_o offset:0 atIndex:4];
            [enc setBytes:&a length:sizeof(a) atIndex:5];
            bind_path(6);
            [enc dispatchThreadgroups:MTLSizeMake(8, rows, splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            reduce(p_attn_d_reduce, a);
        } else {
            MgAttnParams a{rows, pos, 32, 2, 128, w.kv_cap, window, 0, w.slot_stride};
            [enc setComputePipelineState:x.decode];
            [enc setBuffer:d_q offset:0 atIndex:0];
            [enc setBuffer:d_gate offset:0 atIndex:1];
            [enc setBuffer:w.k_cache offset:0 atIndex:2];
            [enc setBuffer:w.v_cache offset:0 atIndex:3];
            [enc setBuffer:d_attn_out offset:0 atIndex:4];
            [enc setBytes:&a length:sizeof(a) atIndex:5];
            bind_path(6);
            [enc dispatchThreadgroups:MTLSizeMake(32, rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    // Device gather writes durable KV before the CPU sees the selected path.
    // Check the fixed layout, allocation extents and disjointness at setup.
    bool tree_walk_storage(const TreeBuffers& x, const MuseGlimmerConfig& cfg) const {
        if (layers.size() != 52 || (x.rows != 8 && x.rows != 16) || cfg.hidden_size != 6656 ||
            df2_hidden != cfg.hidden_size || df2_target_layer_ids.empty() ||
            df2_aux_stride < int(16 + x.rows)) return false;
        std::unordered_set<const void*> seen;
        const auto unique = [&](id<MTLBuffer> b, size_t bytes) {
            return b && b.device == dev && b.length >= bytes &&
                   seen.insert((__bridge const void*)b).second;
        };
        if (!unique(x.k, layers.size() * x.layer_bytes()) || !unique(x.v, layers.size() * x.layer_bytes()) ||
            !unique(x.plan, sizeof(TreePlan)) || !unique(x.ready, x.rows * 4) ||
            !unique(x.paths, x.rows * 8) || !unique(x.scores, kMgTreeScoreCount * 4) ||
            !unique(df2_top_i, kMgTreeIdCount * 4) || !unique(d_tokens, x.rows * 4) ||
            !unique(d_out_ids, x.rows * 4) || !unique(x.receipt, sizeof(TreeReceipt)) ||
            !unique(b_aux_taps, df2_target_layer_ids.size() * df2_aux_stride * df2_hidden * 2) ||
            x.receipt.storageMode != MTLStorageModeShared || !x.receipt.contents ||
            d_out_ids.storageMode != MTLStorageModeShared || !d_out_ids.contents) return false;
        for (const auto& layer : layers) {
            const size_t bytes = size_t(layer.kv_cap) * 256 * sizeof(uint16_t);
            if (layer.kv_cap < 8 || !unique(layer.k_cache, bytes) || !unique(layer.v_cache, bytes))
                return false;
        }
        return true;
    }

    // All three kernels run after verification in the same serial encoder.
    // They may write only the selected rows. No host count is needed yet.
    void encode_tree_walk(id<MTLComputeCommandEncoder> enc, uint32_t pos, uint32_t remaining) {
        const auto& x = *tree;
        const uint32_t ctl[]{x.sequence, pos, x.rows, remaining};
        std::memset(x.receipt.contents, 0, sizeof(TreeReceipt));
        // The ready stamps attest to the input rows only. Poison the outputs
        // before submitting so that a missed LM row cannot reuse a prior ID.
        std::memset(d_out_ids.contents, 0xff, x.rows * sizeof(int32_t));
        [enc setComputePipelineState:x.device_walk];
        [enc setBuffer:x.plan offset:0 atIndex:0];
        [enc setBuffer:df2_top_i offset:0 atIndex:1];
        [enc setBuffer:x.scores offset:0 atIndex:2];
        [enc setBuffer:d_out_ids offset:0 atIndex:3];
        [enc setBuffer:x.ready offset:0 atIndex:4];
        [enc setBuffer:d_tokens offset:0 atIndex:5];
        [enc setBuffer:x.paths offset:0 atIndex:6];
        [enc setBuffer:x.receipt offset:0 atIndex:7];
        [enc setBytes:&x.params length:sizeof(x.params) atIndex:8];
        [enc setBytes:ctl length:sizeof(ctl) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:x.device_kv];
        [enc setBuffer:x.receipt offset:0 atIndex:4];
        [enc setBytes:ctl length:sizeof(ctl) atIndex:5];
        for (size_t l = 0; l < layers.size(); ++l) {
            const auto& w = layers[l];
            const uint32_t capacity = w.kv_cap;
            [enc setBuffer:x.k offset:l * x.layer_bytes() atIndex:0];
            [enc setBuffer:x.v offset:l * x.layer_bytes() atIndex:1];
            [enc setBuffer:w.k_cache offset:0 atIndex:2];
            [enc setBuffer:w.v_cache offset:0 atIndex:3];
            [enc setBytes:&capacity length:sizeof(capacity) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 8, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        const uint32_t shape[]{uint32_t(df2_aux_stride), uint32_t(df2_hidden / 4)};
        [enc setComputePipelineState:x.device_taps];
        [enc setBuffer:b_aux_taps offset:0 atIndex:0];
        [enc setBuffer:x.receipt offset:0 atIndex:1];
        [enc setBytes:ctl length:sizeof(ctl) atIndex:2];
        [enc setBytes:shape length:sizeof(shape) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((shape[1]+127)/128, 8, df2_target_layer_ids.size())
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_tree_gather(id<MTLComputeCommandEncoder> enc, const TreeDecision& walk,
                            const MuseGlimmerConfig& cfg, uint32_t pos) {
        const auto& x = *tree;
        struct Params { uint32_t count, capacity, pos, rows, path[8]; };
        static_assert(sizeof(Params) == 48 && offsetof(Params, path) == 16);
        Params g{walk.count, 0, pos, x.rows, {}};
        if (!walk.valid || !walk.count || walk.count > 8)
            throw std::logic_error("invalid tree path count");
        for (uint32_t j = 0; j < walk.count; ++j) {
            if (walk.path[j] >= x.rows) throw std::logic_error("invalid tree path index");
            g.path[j] = walk.path[j];
        }
        [enc setComputePipelineState:x.gather];
        for (size_t l = 0; l < layers.size(); ++l) {
            const auto& w = layers[l];
            g.capacity = w.kv_cap;
            const size_t off = l * x.layer_bytes();
            [enc setBuffer:x.k offset:off atIndex:0];
            [enc setBuffer:x.v offset:off atIndex:1];
            [enc setBuffer:w.k_cache offset:0 atIndex:2];
            [enc setBuffer:w.v_cache offset:0 atIndex:3];
            [enc setBytes:&g length:sizeof(g) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, g.count, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        uint32_t shape[]{uint32_t(df2_aux_stride), uint32_t(cfg.hidden_size / 4)};
        [enc setComputePipelineState:x.gather_taps];
        [enc setBuffer:b_aux_taps offset:0 atIndex:0];
        [enc setBytes:&g length:sizeof(g) atIndex:1];
        [enc setBytes:shape length:sizeof(shape) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((shape[1]+127)/128, g.count, df2_target_layer_ids.size())
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        // The ordinary DFlash2 encoder consumes these compact taps exactly
        // once, in the same ordered command as the target cache gather.
        encode_df2_commit_context(enc, PendingDf2Commit{true, int(g.count), int(pos), 0, 0, 0});
    }

    void encode_tree_rows(id<MTLComputeCommandEncoder> enc, const MuseGlimmerConfig& cfg,
                          int pos, bool logits, bool allow_m8_norm = false) {
        auto& x = *tree;
        if (!x.sequence || pos < 0 || (x.rows != 8 && x.rows != 16) || size_t(df2_aux_stride) < x.rows + 16)
            throw std::logic_error("invalid tree scratch state");
        const uint32_t data[]{x.rows, uint32_t(cfg.vocab_size), x.sequence, uint32_t(x.params.anchor)};
        [enc setComputePipelineState:x.prepare];
        [enc setBuffer:x.plan offset:0 atIndex:0];
        [enc setBuffer:d_tokens offset:0 atIndex:1];
        [enc setBuffer:x.paths offset:0 atIndex:2];
        [enc setBuffer:x.ready offset:0 atIndex:3];
        [enc setBytes:data length:sizeof(data) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        encode_forward_single_slot_enc(enc, cfg, x.rows, uint32_t(pos), 0,
            logits ? MgOutputNeed::AllLogits : MgOutputNeed::AllGreedy, 16, 0, -1, 0, true, allow_m8_norm);
    }

    void encode_forward_single_slot_enc(id<MTLComputeCommandEncoder> enc,
                                        const MuseGlimmerConfig& cfg, uint32_t T, uint32_t start_pos,
                                        uint32_t slot_id, MgOutputNeed need,
                                        uint32_t aux_row_offset = 0u,
                                        int first_layer = 0, int layer_end = -1, uint32_t cold_rows = 0,
                                        bool tree_verify = false, bool allow_m8_norm = false) {
        if (tree_verify && (!tree || T != tree->rows || slot_id || aux_row_offset != 16 || cold_rows ||
            first_layer || layer_end != -1 ||
            (need != MgOutputNeed::AllGreedy && need != MgOutputNeed::AllLogits)))
            throw std::logic_error("invalid tree verification scope");
        if (layer_end < 0) layer_end = cfg.num_hidden_layers;
        // Only explicit, complete, hook-free Tree or chained greedy verification.
        // The Tree caller has already moved its hook out of inflight_hook.
        const bool norm8 = allow_m8_norm && int4_psos.p_preload_m8 && int4_psos.p_reduce4_m8 &&
                           int4_psos.p_reduce8_m8 && norm_2bar_enabled && !splitk_norm_fusion_enabled &&
                           !tap_norm_fusion_enabled && need == MgOutputNeed::AllGreedy && T == 8u &&
                           cfg.hidden_size == 6656 && slot_id == 0u && !cold_rows && !first_layer &&
                           layer_end == cfg.num_hidden_layers && aux_row_offset == (tree_verify ? 16u : 0u);
        const bool all_logits = (need == MgOutputNeed::AllLogits || need == MgOutputNeed::AllGreedy);
        // Keep other widths unchanged. At M=8 use one scope for all four
        // projections and the eligible epilogues, including the final Down.
        const bool project_verify = all_logits && (T != 8u || norm8);
        const bool want_output = (need != MgOutputNeed::KvOnly);
        const bool do_argmax = (need == MgOutputNeed::LastGreedy || need == MgOutputNeed::AllGreedy);
        const uint32_t D = (uint32_t)cfg.hidden_size;
        const uint32_t I = (uint32_t)cfg.intermediate_size;
        const uint32_t Hq = (uint32_t)cfg.num_attention_heads;
        const uint32_t Hkv = (uint32_t)cfg.num_key_value_heads;
        const uint32_t HD = (uint32_t)cfg.head_dim;
        const uint32_t Qdim = Hq * HD;
        const uint32_t KVdim = Hkv * HD;
        const uint32_t V = (uint32_t)cfg.vocab_size;

        if (first_layer == 0) {
            MgEmbedParams ep{T, D, V, embed_tokens.gscale, cfg.rms_norm_eps};
            [enc setComputePipelineState:(embed_tokens.is_int4 ? int4_psos.p_embed : p_embed)];
            [enc setBuffer:d_tokens offset:0 atIndex:0];
            [enc setBuffer:embed_tokens.fp4 offset:0 atIndex:1];
            [enc setBuffer:embed_tokens.sc offset:0 atIndex:2];
            [enc setBuffer:d_hidden offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

#ifdef WARPGRID_MG_PARITY_PROBE
            parity_capture(enc, -1, "embedding", d_hidden, D);
#endif
            MgRmsNormParams rp0{T, D, cfg.rms_norm_eps, 1u, 1u};
            [enc setComputePipelineState:p_rms];
            [enc setBuffer:d_hidden offset:0 atIndex:0];
            [enc setBuffer:layers[0].input_layernorm offset:0 atIndex:1];
            [enc setBuffer:d_norm offset:0 atIndex:2];
            [enc setBytes:&rp0 length:sizeof(rp0) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        for (int l = first_layer; l < layer_end; ++l) {
            const auto& lw = layers[(size_t)l];
            if (l + 1 == cfg.num_hidden_layers && !want_output &&
                kv_only_prefill_mode >= 2 && !final_layer_tapped_by_df2(cfg)) {
                encode_last_layer_kv_stop(enc, lw, cfg, T, start_pos, slot_id, Hq, Hkv, HD, Qdim, KVdim, D, cold_rows);
                break;
            }
#ifdef WARPGRID_MG_PARITY_PROBE
            parity_capture(enc, l, "norm", d_norm, D);
#endif
            encode_qkvg(enc, T, lw, Qdim, KVdim, D, nullptr, project_verify, cold_rows);
#ifdef WARPGRID_MG_PARITY_PROBE
            parity_capture(enc, l, "q", d_q, Qdim);
            parity_capture(enc, l, "k", d_k, KVdim);
            parity_capture(enc, l, "v", d_v, KVdim);
            parity_capture(enc, l, "gate", d_gate, Qdim);
#endif
            if (tree_verify) encode_tree_attention(enc, lw, cfg, start_pos, size_t(l));
            else encode_single_slot_attn(enc, lw, cfg, T, start_pos, slot_id, Hq, Hkv, HD, cold_rows, all_logits);
#ifdef WARPGRID_MG_PARITY_PROBE
            parity_capture(enc, l, "attention", d_attn_out, Qdim);
#ifdef WARPGRID_MG_O_REPLAY
            parity_capture(enc, l, "residual_in", d_hidden, D);
#endif
#endif
            DeferredSplitK def_o;
            encode_linear(enc, T, d_attn_out, lw.o_proj, d_sub_out, LinearCaller::TargetOProj, lw.o_proj_bf16, &def_o, nullptr, project_verify, cold_rows, norm8);
#ifdef WARPGRID_MG_O_REPLAY
            if (def_o.deferred) throw std::runtime_error("O observation requires materialized BF16");
            parity_capture(enc, l, "o", d_sub_out, D);
#endif
            encode_post_norm_epilogue(enc, cfg, T, D, def_o,
                                      lw.post_attention_layernorm, true, 1u,
                                      lw.pre_feedforward_layernorm, false, 0u);

#ifdef WARPGRID_MG_PARITY_PROBE
            parity_capture(enc, l, "post_attention", d_hidden, D);
            parity_capture(enc, l, "mlp_input", d_norm, D);
#endif
            encode_gate_up(enc, T, lw, I, D, nullptr, cold_rows, project_verify);
#ifdef WARPGRID_MG_PARITY_PROBE
            parity_capture(enc, l, "swiglu", d_mlp_act, I);
#endif
            DeferredSplitK def_d;
            encode_linear(enc, T, d_mlp_act, lw.mlp_down_proj, d_sub_out,
                          LinearCaller::TargetMlpDn, lw.mlp_down_bf16, &def_d, nullptr, project_verify, cold_rows,
                          norm8 && l + 1 < cfg.num_hidden_layers);

            int tap_matches = 0;
            size_t single_tap_off = 0u;
            if (df2_loaded && b_aux_taps != nil) {
                for (size_t ti = 0; ti < df2_target_layer_ids.size(); ++ti) {
                    if (df2_target_layer_ids[ti] - 1 == l) {
                        tap_matches++;
                        single_tap_off = (ti * (size_t)df2_aux_stride + (size_t)aux_row_offset) * (size_t)D * 2u;
                    }
                }
            }
            const bool try_single_tap = (tap_matches == 1);
            TapWriteResult tap_res;

            if (l + 1 < cfg.num_hidden_layers) {
                tap_res = encode_post_norm_epilogue(enc, cfg, T, D, def_d,
                                                    lw.post_feedforward_layernorm, true, 1u,
                                                    layers[(size_t)(l + 1)].input_layernorm,
                                                    try_single_tap, single_tap_off);
            } else if (all_logits) {
                tap_res = encode_post_norm_epilogue(enc, cfg, T, D, def_d,
                                                    lw.post_feedforward_layernorm, true, 0u,
                                                    final_norm, try_single_tap, single_tap_off);
            } else {
                tap_res = encode_post_norm_epilogue(enc, cfg, T, D, def_d,
                                                    lw.post_feedforward_layernorm, false, 0u,
                                                    final_norm, try_single_tap, single_tap_off);

                if (want_output) {
                    MgRmsNormParams rpf{1u, D, cfg.rms_norm_eps, 0u, 1u};
                    [enc setComputePipelineState:p_rms];
                    [enc setBuffer:d_hidden offset:(size_t)(T - 1u) * (size_t)D * 2u atIndex:0];
                    [enc setBuffer:final_norm offset:0 atIndex:1];
                    [enc setBuffer:d_norm offset:0 atIndex:2];
                    [enc setBytes:&rpf length:sizeof(rpf) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

#ifdef WARPGRID_MG_PARITY_PROBE
            parity_capture(enc, l, "output", d_hidden, D);
#endif
            if (df2_loaded && b_aux_taps != nil) {
                for (size_t ti = 0; ti < df2_target_layer_ids.size(); ++ti) {
                    if (df2_target_layer_ids[ti] - 1 == l) {
                        size_t tap_off = (ti * (size_t)df2_aux_stride + (size_t)aux_row_offset) * (size_t)D * 2u;
                        if (tap_res.wrote_tap && tap_res.tap_off == tap_off &&
                            tap_res.row_offset == 0u && tap_res.row_count == T) {
                            continue;
                        }
                        MgSwigluParams cp{T * D};
                        uint32_t n4 = (T * D + 3u) / 4u;
                        [enc setComputePipelineState:p_copy_bf16];
                        [enc setBuffer:d_hidden offset:0 atIndex:0];
                        [enc setBuffer:b_aux_taps offset:tap_off atIndex:1];
                        [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        light_tap_copy_calls++;
                    }
                }
            }
        }

        if (want_output && layer_end == cfg.num_hidden_layers) {
            const uint32_t n_logits = all_logits ? T : 1u;
            if (do_argmax) {
                encode_lm_head_and_argmax(enc, n_logits, cfg);
            } else {
                encode_lm_head(enc, n_logits, cfg);
            }
        }
    }

    // Preserve the original token partition, row order and whole layers. All
    // inter-layer state lives in persistent buffers. Stop at the first failed
    // command so its outputs cannot feed a subsequent group.
    template<class Encode>
    bool submit_forward_layers(int layers, int limit, uint32_t T, uint32_t start_pos, Encode encode,
                               const std::atomic<bool>* cancelled = nullptr) {
        TreeScratchScope scratch(*this);
        auto hook = std::move(inflight_hook);
        inflight_hook = nullptr;
        int first = 0;
        do {
            const int end = limit > 0 ? first + std::min(layers - first, limit) : layers;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = mg_checked_compute(cb, "Metal forward");
                if (!first) encode_pending_df2_commit(enc);
                encode(enc, first, end);
                [enc endEncoding];
                [cb commit];
                std::exception_ptr hook_ep;
                if (end == layers && hook) {
                    try {
                        hook();
                    } catch (...) {
                        hook_ep = std::current_exception();
                    }
                }
                [cb waitUntilCompleted];
                record_cb_completed(cb);
                mg_require_completed(cb, "Metal forward");
                if (hook_ep) std::rethrow_exception(hook_ep);
                if (limit && prefill_command_trace) {
                    const double ms = std::max(0., cb.GPUEndTime - cb.GPUStartTime) * 1000.;
                    fprintf(stderr, "[mg-prefill-cb] pos=%u rows=%u first=%d end=%d gpu_ms=%.3f\n",
                            start_pos, T, first, end, ms);
                }
            }
            // Only stop between completed, successful submissions. No
            // partially written layer can be published as a prompt hit.
            if (cancelled && trace_dispatch)
                fprintf(stderr, "[mg-prefill-group] pos=%u rows=%u first=%d end=%d\n",
                        start_pos, T, first, end);
            if (end < layers && cancelled && cancelled->load(std::memory_order_relaxed)) {
                if (trace_dispatch)
                    fprintf(stderr, "[mg-prefill-cancel] pos=%u rows=%u end=%d layers=%d\n",
                            start_pos, T, end, layers);
                return false;
            }
            first = end;
        } while (first < layers);
        return true;
    }

    bool run_forward_single_slot(const MuseGlimmerConfig& cfg, uint32_t T, uint32_t start_pos,
                                 uint32_t slot_id, MgOutputNeed need, bool do_prof,
                                 uint32_t aux_row_offset = 0u, int cancel_layers = 0,
                                 const std::atomic<bool>* cancelled = nullptr) {
        const bool all_logits = (need == MgOutputNeed::AllLogits || need == MgOutputNeed::AllGreedy);
        const bool want_output = (need != MgOutputNeed::KvOnly);
        const bool do_argmax = (need == MgOutputNeed::LastGreedy || need == MgOutputNeed::AllGreedy);
        if (trace_dispatch && !want_output) kv_only_chunks++;
        const uint32_t D = (uint32_t)cfg.hidden_size;
        const uint32_t I = (uint32_t)cfg.intermediate_size;
        const uint32_t Hq = (uint32_t)cfg.num_attention_heads;
        const uint32_t Hkv = (uint32_t)cfg.num_key_value_heads;
        const uint32_t HD = (uint32_t)cfg.head_dim;
        const uint32_t Qdim = Hq * HD;
        const uint32_t KVdim = Hkv * HD;
        const uint32_t V = (uint32_t)cfg.vocab_size;

        const uint32_t cold_rows = short_tile.cold_rows;
        if (cold_rows) {
            short_tile.validate(int(start_pos), int(T), int(slot_id), !want_output);
            if (all_logits || do_prof || aux_row_offset)
                throw std::logic_error("invalid MuseGlimmer short tile route");
        }
        if (!do_prof) {
            const int limit = cancel_layers ? cancel_layers :
                              !all_logits && T >= 16 ? prefill_layers_per_command : 0;
            if (!submit_forward_layers(cfg.num_hidden_layers, limit, T, start_pos,
                [&](id<MTLComputeCommandEncoder> enc, int first, int end) {
                    encode_forward_single_slot_enc(enc, cfg, T, start_pos, slot_id, need, aux_row_offset,
                                                   first, end, cold_rows);
                }, cancelled)) return false;
            if (cold_rows) {
                short_tile.forwarded = true;
                if (trace_dispatch) {
                    if (cold_rows == kMgReuseChunk)
                        fprintf(stderr, "[mg-short-tile] pos=%u rows=%u need=%s\n",
                                start_pos, T, mg_output_need_name(need));
                    else
                        fprintf(stderr, "[mg-short-final] pos=%u rows=%u cold=%u need=%s\n",
                                start_pos, T, cold_rows, mg_output_need_name(need));
                }
            }
            return true;
        }
        flush_pending_df2_commit();

        // Stage profiling does not encode a complete greedy verification.
        const bool project_verify = all_logits && T != 8u;
        auto run_stage = [&](double& acc, auto&& fn) {
            @autoreleasepool {
                TimedStage stage{*this, acc};
                fn(stage.begin(), &stage);
                stage.finish();
            }
        };
        auto run_timed = [&](double& acc, auto&& fn) {
            run_stage(acc, [&](id<MTLComputeCommandEncoder> enc, TimedStage*) { fn(enc); });
        };
        const char* detail = std::getenv("WARPGRID_MG_PROFILE_DEQUANT");
        const bool split_dequant = detail && std::strcmp(detail, "1") == 0;

        run_timed(prof.embed_ms, [&](id<MTLComputeCommandEncoder> enc) {
            MgEmbedParams ep{T, D, V, embed_tokens.gscale, cfg.rms_norm_eps};
            [enc setComputePipelineState:(embed_tokens.is_int4 ? int4_psos.p_embed : p_embed)];
            [enc setBuffer:d_tokens offset:0 atIndex:0];
            [enc setBuffer:embed_tokens.fp4 offset:0 atIndex:1];
            [enc setBuffer:embed_tokens.sc offset:0 atIndex:2];
            [enc setBuffer:d_hidden offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        run_timed(prof.norm_ms, [&](id<MTLComputeCommandEncoder> enc) {
            MgRmsNormParams rp0{T, D, cfg.rms_norm_eps, 1u, 1u};
            [enc setComputePipelineState:p_rms];
            [enc setBuffer:d_hidden offset:0 atIndex:0];
            [enc setBuffer:layers[0].input_layernorm offset:0 atIndex:1];
            [enc setBuffer:d_norm offset:0 atIndex:2];
            [enc setBytes:&rp0 length:sizeof(rp0) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[(size_t)l];
            if (l + 1 == cfg.num_hidden_layers && !want_output &&
                kv_only_prefill_mode >= 2 && !final_layer_tapped_by_df2(cfg)) {
                run_timed(prof.qkvg_ms, [&](id<MTLComputeCommandEncoder> enc) {
                    encode_last_layer_kv_stop(enc, lw, cfg, T, start_pos, slot_id, Hq, Hkv, HD, Qdim, KVdim, D);
                });
                break;
            }
            run_stage(prof.qkvg_ms, [&](id<MTLComputeCommandEncoder> enc, TimedStage* stage) {
                encode_qkvg(enc, T, lw, Qdim, KVdim, D,
                             split_dequant ? stage : nullptr, project_verify);
            });
            run_timed(prof.attn_ms, [&](id<MTLComputeCommandEncoder> enc) {
                encode_single_slot_attn(enc, lw, cfg, T, start_pos, slot_id, Hq, Hkv, HD, 0, all_logits);
            });
            run_stage(prof.oproj_ms, [&](id<MTLComputeCommandEncoder> enc, TimedStage* stage) {
                encode_linear(enc, T, d_attn_out, lw.o_proj, d_sub_out, LinearCaller::TargetOProj, lw.o_proj_bf16, nullptr,
                              split_dequant ? stage : nullptr, project_verify);
            });
            run_timed(prof.norm_ms, [&](id<MTLComputeCommandEncoder> enc) {
                MgPostNormResParams pnp1{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 1u};
                [enc setComputePipelineState:p_post_pre];
                [enc setBuffer:d_sub_out offset:0 atIndex:0];
                [enc setBuffer:lw.post_attention_layernorm offset:0 atIndex:1];
                [enc setBuffer:d_hidden offset:0 atIndex:2];
                [enc setBuffer:lw.pre_feedforward_layernorm offset:0 atIndex:3];
                [enc setBuffer:d_norm offset:0 atIndex:4];
                [enc setBytes:&pnp1 length:sizeof(pnp1) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
            run_stage(prof.mlp_gu_ms, [&](id<MTLComputeCommandEncoder> enc, TimedStage* stage) {
                encode_gate_up(enc, T, lw, I, D,
                              split_dequant ? stage : nullptr, 0u, project_verify);
            });
            run_stage(prof.mlp_dn_ms, [&](id<MTLComputeCommandEncoder> enc, TimedStage* stage) {
                encode_linear(enc, T, d_mlp_act, lw.mlp_down_proj, d_sub_out,
                              LinearCaller::TargetMlpDn, lw.mlp_down_bf16, nullptr,
                              split_dequant ? stage : nullptr, project_verify);
            });
            run_timed(prof.norm_ms, [&](id<MTLComputeCommandEncoder> enc) {
                if (l + 1 < cfg.num_hidden_layers) {
                    MgPostNormResParams pnp2{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 1u};
                    [enc setComputePipelineState:p_post_pre];
                    [enc setBuffer:d_sub_out offset:0 atIndex:0];
                    [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                    [enc setBuffer:d_hidden offset:0 atIndex:2];
                    [enc setBuffer:layers[(size_t)(l + 1)].input_layernorm offset:0 atIndex:3];
                    [enc setBuffer:d_norm offset:0 atIndex:4];
                    [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (all_logits) {
                    MgPostNormResParams pnp2{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 0u};
                    [enc setComputePipelineState:p_post_pre];
                    [enc setBuffer:d_sub_out offset:0 atIndex:0];
                    [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                    [enc setBuffer:d_hidden offset:0 atIndex:2];
                    [enc setBuffer:final_norm offset:0 atIndex:3];
                    [enc setBuffer:d_norm offset:0 atIndex:4];
                    [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    MgPostNormResParams pnp2{T, D, cfg.post_norm_eps, cfg.rms_norm_eps, 0u};
                    [enc setComputePipelineState:p_post_res];
                    [enc setBuffer:d_sub_out offset:0 atIndex:0];
                    [enc setBuffer:lw.post_feedforward_layernorm offset:0 atIndex:1];
                    [enc setBuffer:d_hidden offset:0 atIndex:2];
                    [enc setBytes:&pnp2 length:sizeof(pnp2) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    if (want_output) {
                        MgRmsNormParams rpf{1u, D, cfg.rms_norm_eps, 0u, 1u};
                        [enc setComputePipelineState:p_rms];
                        [enc setBuffer:d_hidden offset:(size_t)(T - 1u) * (size_t)D * 2u atIndex:0];
                        [enc setBuffer:final_norm offset:0 atIndex:1];
                        [enc setBuffer:d_norm offset:0 atIndex:2];
                        [enc setBytes:&rpf length:sizeof(rpf) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                if (df2_loaded && b_aux_taps != nil) {
                    for (size_t ti = 0; ti < df2_target_layer_ids.size(); ++ti) {
                        if (df2_target_layer_ids[ti] - 1 == l) {
                            MgSwigluParams cp{T * D};
                            uint32_t n4 = (T * D + 3u) / 4u;
                            size_t tap_off = (ti * (size_t)df2_aux_stride + (size_t)aux_row_offset) * (size_t)D * 2u;
                            [enc setComputePipelineState:p_copy_bf16];
                            [enc setBuffer:d_hidden offset:0 atIndex:0];
                            [enc setBuffer:b_aux_taps offset:tap_off atIndex:1];
                            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    }
                }
            });
        }

        if (want_output) {
            const uint32_t n_logits = all_logits ? T : 1u;
            run_timed(prof.lm_head_ms, [&](id<MTLComputeCommandEncoder> enc) {
                encode_lm_head(enc, n_logits, cfg);
                if (do_argmax) encode_argmax(enc, n_logits, V);
            });
        }
        ++prof.steps;
        return true;
    }

    void run_forward_batch_decode(const MuseGlimmerConfig& cfg, uint32_t B, bool do_argmax) {
        const uint32_t D = (uint32_t)cfg.hidden_size;
        const uint32_t I = (uint32_t)cfg.intermediate_size;
        const uint32_t Hq = (uint32_t)cfg.num_attention_heads;
        const uint32_t Hkv = (uint32_t)cfg.num_key_value_heads;
        const uint32_t HD = (uint32_t)cfg.head_dim;
        const uint32_t Qdim = Hq * HD;
        const uint32_t KVdim = Hkv * HD;
        const uint32_t V = (uint32_t)cfg.vocab_size;

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = mg_checked_compute(cb, "Metal batch decode");

            MgEmbedParams ep{B, D, V, embed_tokens.gscale, cfg.rms_norm_eps};
            [enc setComputePipelineState:(embed_tokens.is_int4 ? int4_psos.p_embed : p_embed)];
            [enc setBuffer:d_tokens offset:0 atIndex:0];
            [enc setBuffer:embed_tokens.fp4 offset:0 atIndex:1];
            [enc setBuffer:embed_tokens.sc offset:0 atIndex:2];
            [enc setBuffer:d_hidden offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            MgRmsNormParams rp0{B, D, cfg.rms_norm_eps, 1u, 1u};
            [enc setComputePipelineState:p_rms];
            [enc setBuffer:d_hidden offset:0 atIndex:0];
            [enc setBuffer:layers[0].input_layernorm offset:0 atIndex:1];
            [enc setBuffer:d_norm offset:0 atIndex:2];
            [enc setBytes:&rp0 length:sizeof(rp0) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (int l = 0; l < cfg.num_hidden_layers; ++l) {
                const auto& lw = layers[(size_t)l];
                encode_qkvg(enc, B, lw, Qdim, KVdim, D);

                MgQkRopeParams qkp{
                    B, 0u, Hq, Hkv, HD, lw.kv_cap, 0u, lw.slot_stride,
                    lw.rope_theta, cfg.rms_norm_eps, cfg.qk_scale_factor
                };
                [enc setComputePipelineState:p_qk_b];
                [enc setBuffer:d_q offset:0 atIndex:0];
                [enc setBuffer:d_k offset:0 atIndex:1];
                [enc setBuffer:d_v offset:0 atIndex:2];
                [enc setBuffer:lw.k_cache offset:0 atIndex:3];
                [enc setBuffer:lw.v_cache offset:0 atIndex:4];
                [enc setBuffer:d_slots offset:0 atIndex:5];
                [enc setBuffer:d_positions offset:0 atIndex:6];
                [enc setBytes:&qkp length:sizeof(qkp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                MgAttnParams attnp{
                    B, 0u, Hq, Hkv, HD, lw.kv_cap,
                    lw.is_sliding ? (uint32_t)cfg.sliding_window : 0u,
                    0u, lw.slot_stride
                };
                [enc setComputePipelineState:p_attn_b];
                [enc setBuffer:d_q offset:0 atIndex:0];
                [enc setBuffer:d_gate offset:0 atIndex:1];
                [enc setBuffer:lw.k_cache offset:0 atIndex:2];
                [enc setBuffer:lw.v_cache offset:0 atIndex:3];
                [enc setBuffer:d_attn_out offset:0 atIndex:4];
                [enc setBuffer:d_slots offset:0 atIndex:5];
                [enc setBuffer:d_positions offset:0 atIndex:6];
                [enc setBytes:&attnp length:sizeof(attnp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                DeferredSplitK def_o;
                encode_linear(enc, B, d_attn_out, lw.o_proj, d_sub_out, LinearCaller::BatchDecode, nil, &def_o);
                encode_post_norm_epilogue(enc, cfg, B, D, def_o,
                                          lw.post_attention_layernorm, true, 1u,
                                          lw.pre_feedforward_layernorm, false, 0u);

                encode_gate_up(enc, B, lw, I, D);
                DeferredSplitK def_d;
                encode_linear(enc, B, d_mlp_act, lw.mlp_down_proj, d_sub_out, LinearCaller::BatchDecode, nil, &def_d);

                int tap_matches = 0;
                size_t single_tap_off = 0u;
                if (df2_loaded && b_aux_taps != nil) {
                    for (size_t ti = 0; ti < df2_target_layer_ids.size(); ++ti) {
                        if (df2_target_layer_ids[ti] - 1 == l) {
                            tap_matches++;
                            single_tap_off = ti * (size_t)df2_aux_stride * (size_t)D * 2u;
                        }
                    }
                }
                const bool try_single_tap = (tap_matches == 1);
                TapWriteResult tap_res;

                if (l + 1 < cfg.num_hidden_layers) {
                    tap_res = encode_post_norm_epilogue(enc, cfg, B, D, def_d,
                                                        lw.post_feedforward_layernorm, true, 1u,
                                                        layers[(size_t)(l + 1)].input_layernorm,
                                                        try_single_tap, single_tap_off);
                } else {
                    tap_res = encode_post_norm_epilogue(enc, cfg, B, D, def_d,
                                                        lw.post_feedforward_layernorm, true, 0u,
                                                        final_norm, try_single_tap, single_tap_off);
                }

                if (df2_loaded && b_aux_taps != nil) {
                    for (size_t ti = 0; ti < df2_target_layer_ids.size(); ++ti) {
                        if (df2_target_layer_ids[ti] - 1 == l) {
                            size_t tap_off = ti * (size_t)df2_aux_stride * (size_t)D * 2u;
                            if (tap_res.wrote_tap && tap_res.tap_off == tap_off &&
                                tap_res.row_offset == 0u && tap_res.row_count == B) {
                                continue;
                            }
                            MgSwigluParams cp{B * D};
                            uint32_t n4 = (B * D + 3u) / 4u;
                            [enc setComputePipelineState:p_copy_bf16];
                            [enc setBuffer:d_hidden offset:0 atIndex:0];
                            [enc setBuffer:b_aux_taps offset:tap_off atIndex:1];
                            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            light_tap_copy_calls++;
                        }
                    }
                }
            }

            encode_lm_head(enc, B, cfg, false);
            if (do_argmax) encode_argmax(enc, B, V);

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            record_cb_completed(cb);
            mg_require_completed(cb, "Metal batch decode");
        }
    }
};

MuseGlimmerModel::MuseGlimmerModel() : impl_(std::make_unique<Impl>()) {}
MuseGlimmerModel::~MuseGlimmerModel() {
    if (impl_) {
        // A final deferred cache write has no consumer after teardown.
        // Preserve best-effort trace accounting without throwing from destruction.
        try {
            impl_->flush_pending_df2_commit();
        } catch (const std::exception& e) {
            fprintf(stderr, "[warpgrid] DF2 cleanup failed (%s)\n", e.what());
        } catch (...) {
            fprintf(stderr, "[warpgrid] DF2 cleanup failed\n");
        }
        impl_->print_dispatch_trace();
    }
}

// Called after the positive model geometry checks. The context can be much
// larger than a dispatch. SwiGLU and split reductions round M*N up using
// 32-bit (M*N+3)/4, while KV block indices are signed.
static int mg_checked_blocks_per_seq(const MuseGlimmerConfig& cfg, int seq, int chunk, int slots) {
    const int blocks = (seq - 1) / kKvBlockSize + 1;
    if (slots > INT32_MAX / blocks)
        throw std::overflow_error("MuseGlimmer context and slots exceed KV block capacity");
    const uint64_t qdim = uint64_t(cfg.num_attention_heads) * cfg.head_dim;
    const uint64_t width = std::max({qdim, uint64_t(cfg.hidden_size), uint64_t(cfg.intermediate_size)});
    const int rows = std::max(slots, std::min(seq, std::max(chunk, kMgDraftRows)));
    if (qdim > INT32_MAX || uint64_t(rows) > (UINT32_MAX - 3u) / width ||
        uint64_t(slots) > (UINT32_MAX - 3u) / uint64_t(cfg.vocab_size))
        throw std::overflow_error("MuseGlimmer Metal row capacity exceeded, reduce --max-chunk or --max-slots");
    return blocks;
}

// qwen4_df2_concat_taps_kernel takes the stride in elements, not bytes.
static int mg_checked_aux_stride(size_t rows, uint32_t hidden) {
    if (rows > INT32_MAX || rows > UINT32_MAX / hidden)
        throw std::overflow_error("MuseGlimmer DF2 tap stride exceeds Metal indexing capacity");
    return int(rows);
}

void MuseGlimmerModel::load(const std::string& model_dir, int max_seq, int max_chunk, int n_slots) {
    impl_->require_tree_idle();
    tree_config_ = {};
    auto t0 = std::chrono::steady_clock::now();
    impl_->optional_pso_status.clear();
    impl_->reset_trace();
    impl_->reset_optional_resources();
    df2.loaded = false;
    impl_->linear_multi_m_max = 3u;
    if (const char* ev = std::getenv("WARPGRID_MG_LINEAR_MULTI_M_MAX"); ev && ev[0] != '\0') {
        errno = 0;
        char* end = nullptr;
        const bool bad_prefix = (std::isspace((unsigned char)ev[0]) != 0);
        long v = bad_prefix ? 0L : std::strtol(ev, &end, 10);
        if (bad_prefix || end == ev || *end != '\0' || errno != 0) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_LINEAR_MULTI_M_MAX='%s'; keeping default 3\n",
                    ev);
        } else if (v < 1L) {
            fprintf(stderr,
                    "[warpgrid] Warning: WARPGRID_MG_LINEAR_MULTI_M_MAX=%ld < 1; clamping to 1\n", v);
            impl_->linear_multi_m_max = 1u;
        } else if (v > 8L) {
            fprintf(stderr,
                    "[warpgrid] Warning: WARPGRID_MG_LINEAR_MULTI_M_MAX=%ld > 8; clamping to 8\n", v);
            impl_->linear_multi_m_max = 8u;
        } else {
            impl_->linear_multi_m_max = (uint32_t)v;
        }
    }
    {
        const char* aev = std::getenv("WARPGRID_MG_ATTN_SPLIT_KV");
        const auto parsed = muse_glimmer_parse_attn_split_kv_env(aev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_ATTN_SPLIT_KV='%s'; keeping default auto\n",
                    aev);
        } else if (parsed.clamped) {
            fprintf(stderr,
                    "[warpgrid] Warning: WARPGRID_MG_ATTN_SPLIT_KV=%s > %u; clamping to %u\n",
                    aev, Impl::kMaxAttnSplits, Impl::kMaxAttnSplits);
        }
        impl_->attn_split_kv_mode = parsed.mode;
    }
    impl_->sg8_mode = -1;
    if (const char* sev = std::getenv("WARPGRID_MG_SG8_VERIFY"); sev && sev[0] != '\0') {
        if (std::strcmp(sev, "auto") == 0) {
            impl_->sg8_mode = -1;
        } else if (std::strcmp(sev, "off") == 0) {
            impl_->sg8_mode = 0;
        } else {
            errno = 0;
            char* end = nullptr;
            const bool bad_prefix = (std::isspace((unsigned char)sev[0]) != 0);
            long v = bad_prefix ? -1L : std::strtol(sev, &end, 10);
            if (bad_prefix || end == sev || *end != '\0' || errno != 0 || v < 0L) {
                fprintf(stderr,
                        "[warpgrid] Warning: invalid WARPGRID_MG_SG8_VERIFY='%s'; keeping default auto\n",
                        sev);
            } else if (v == 0L) {
                impl_->sg8_mode = 0;
            } else if (v > 8L) {
                fprintf(stderr,
                        "[warpgrid] Warning: WARPGRID_MG_SG8_VERIFY=%ld > 8; clamping to 8\n",
                        v);
                impl_->sg8_mode = 8;
            } else {
                impl_->sg8_mode = (int)v;
            }
        }
    }
    const char* w9_prefill = std::getenv("WARPGRID_MG_W9_PREFILL");
    impl_->w9_flat = w9_prefill && std::strcmp(w9_prefill, "flat") == 0;
    impl_->w9_sg4 = w9_prefill && std::strcmp(w9_prefill, "sg4") == 0;
    impl_->w9_direct = w9_prefill && std::strcmp(w9_prefill, "direct") == 0;
    impl_->prefill_gemm_mode = -1;
    if (const char* pgev = std::getenv("WARPGRID_MG_PREFILL_GEMM"); pgev && pgev[0] != '\0') {
        if (std::strcmp(pgev, "auto") == 0) {
            impl_->prefill_gemm_mode = -1;
        } else if (std::strcmp(pgev, "0") == 0 || std::strcmp(pgev, "off") == 0 ||
                   std::strcmp(pgev, "false") == 0) {
            impl_->prefill_gemm_mode = 0;
        } else if (std::strcmp(pgev, "1") == 0 || std::strcmp(pgev, "on") == 0 ||
                   std::strcmp(pgev, "true") == 0) {
            impl_->prefill_gemm_mode = 1;
        } else {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_PREFILL_GEMM='%s'; keeping default auto\n",
                    pgev);
            impl_->prefill_gemm_mode = -1;
        }
    }
    {
        const char* gaev = std::getenv("WARPGRID_MG_GQA_ATTN");
        const auto parsed = muse_glimmer_parse_gqa_attn_env(gaev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_GQA_ATTN='%s'; keeping default auto\n",
                    gaev);
        }
        impl_->gqa_attn_mode = parsed.mode;
    }
    {
        const char* bsev = std::getenv("WARPGRID_MG_GQA_BALANCED_SPLIT");
        const auto parsed = parse_mg_gqa_balanced_split_env(bsev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_GQA_BALANCED_SPLIT='%s'; keeping default auto\n",
                    bsev);
        }
        impl_->gqa_balanced_split_mode = parsed.mode;
        impl_->gqa_balanced_split_enabled = resolve_mg_gqa_balanced_split_enabled(parsed.mode);
    }
    {
        const char* t1ev = std::getenv("WARPGRID_MG_ATTN_T1_GQA");
        const auto parsed = parse_mg_attn_t1_gqa_env(t1ev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_ATTN_T1_GQA='%s'; keeping default auto\n",
                    t1ev);
        }
        impl_->attn_t1_gqa_mode = parsed.mode;
        impl_->attn_t1_gqa_enabled = resolve_mg_attn_t1_gqa_enabled(parsed.mode);
    }
    {
        const char* daev = std::getenv("WARPGRID_MG_DF2_ATTN_GQA");
        const auto parsed = parse_mg_df2_attn_gqa_env(daev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_DF2_ATTN_GQA='%s'; keeping default auto\n",
                    daev);
        }
        impl_->df2_attn_gqa_mode = parsed.mode;
        impl_->df2_attn_gqa_kind = resolve_mg_df2_attn_gqa_kind(parsed.mode);
        impl_->df2_attn_gqa_enabled = (impl_->df2_attn_gqa_kind > 0);
    }
    {
        const char* pbev = std::getenv("WARPGRID_MG_PREFIX_BLIT_COALESCE");
        const auto parsed = parse_mg_prefix_blit_coalesce_env(pbev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_PREFIX_BLIT_COALESCE='%s'; keeping default auto\n",
                    pbev);
        }
        impl_->prefix_blit_coalesce_mode = parsed.mode;
        impl_->prefix_blit_coalesce_enabled = resolve_mg_prefix_blit_coalesce_enabled(parsed.mode);
    }
    const char* snap_rows = std::getenv("WARPGRID_MG_SNAPSHOT_ROWS");
    impl_->snapshot_window = snap_rows && std::strcmp(snap_rows, "window") == 0;
    if (!impl_->snapshot_window && snap_rows && *snap_rows && std::strcmp(snap_rows, "full") != 0)
        fprintf(stderr, "[warpgrid] Invalid WARPGRID_MG_SNAPSHOT_ROWS. Using full.\n");
    impl_->prefix_snaps_mode = -1;
    if (const char* pev = std::getenv("WARPGRID_MG_PREFIX_SNAPS"); pev && pev[0] != '\0') {
        if (std::strcmp(pev, "auto") == 0) {
            impl_->prefix_snaps_mode = -1;
        } else if (std::strcmp(pev, "off") == 0) {
            impl_->prefix_snaps_mode = 0;
        } else {
            errno = 0;
            char* end = nullptr;
            const bool bad_prefix = (std::isspace((unsigned char)pev[0]) != 0);
            long v = bad_prefix ? -1L : std::strtol(pev, &end, 10);
            if (bad_prefix || end == pev || *end != '\0' || errno != 0 || v < 0L) {
                fprintf(stderr,
                        "[warpgrid] Warning: invalid WARPGRID_MG_PREFIX_SNAPS='%s'; keeping default auto\n",
                        pev);
            } else if (v == 0L) {
                impl_->prefix_snaps_mode = 0;
            } else if (v > (long)Impl::kMaxPrefixSnapshots) {
                fprintf(stderr,
                        "[warpgrid] Warning: WARPGRID_MG_PREFIX_SNAPS=%ld > %d; clamping to %d\n",
                        v, Impl::kMaxPrefixSnapshots, Impl::kMaxPrefixSnapshots);
                impl_->prefix_snaps_mode = Impl::kMaxPrefixSnapshots;
            } else {
                impl_->prefix_snaps_mode = (int)v;
            }
        }
    }
    if (const char* tev = std::getenv("WARPGRID_MG_TRACE_DISPATCH")) {
        impl_->trace_dispatch = (std::strcmp(tev, "1") == 0);
    } else {
        impl_->trace_dispatch = false;
    }
    {
        const char* rbev = std::getenv("WARPGRID_MG_RESIDENT_BF16");
        const auto parsed = muse_glimmer_parse_resident_bf16_env(rbev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_RESIDENT_BF16='%s'; keeping default off\n",
                    rbev);
        }
        impl_->resident_bf16_mode = (MgResidentBf16Mode)parsed.mode;
    }
    {
        const char* guev = std::getenv("WARPGRID_MG_GATE_UP_SG8_MODE");
        const auto parsed = muse_glimmer_parse_gate_up_sg8_mode_env(guev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_GATE_UP_SG8_MODE='%s'; keeping default auto\n",
                    guev);
        }
        impl_->gate_up_sg8_mode = (MgGateUpSg8Mode)parsed.mode;
    }
    {
        const char* kvev = std::getenv("WARPGRID_MG_KV_ONLY_PREFILL");
        const auto parsed = muse_glimmer_parse_kv_only_prefill_env(kvev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_KV_ONLY_PREFILL='%s'; keeping default auto\n",
                    kvev);
        }
        impl_->kv_only_prefill_mode = parsed.mode;
    }
    {
        const char* gv = std::getenv("WARPGRID_MG_GPU_DF2_VERIFY");
        const auto parsed = muse_glimmer_parse_gpu_df2_verify_env(gv);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_GPU_DF2_VERIFY='%s'; keeping default auto\n",
                    gv);
        }
        impl_->gpu_df2_verify_mode = (MgGpuDf2VerifyMode)parsed.mode;
    }
    {
        const char* i4ev = std::getenv("WARPGRID_MG_INT4_FAST");
        const auto parsed = parse_mg_int4_fast_env(i4ev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_INT4_FAST='%s'; keeping default auto\n",
                    i4ev);
        }
        impl_->int4_fast_mode = parsed.mode;
        impl_->int4_fast_enabled = resolve_mg_int4_fast_enabled(parsed.mode);
    }
    {
        const char* v2ev = std::getenv("WARPGRID_MG_VERIFY_V2");
        const auto parsed = parse_mg_verify_v2_env(v2ev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_VERIFY_V2='%s'; keeping default auto\n",
                    v2ev);
        }
        impl_->verify_v2_mode = parsed.mode;
        impl_->verify_v2_min_m = resolve_mg_verify_v2_min_m(parsed.mode);
        impl_->verify_v2_enabled = (impl_->verify_v2_min_m > 0u);
    }
    {
        const char* dfev = std::getenv("WARPGRID_MG_DF2_FUSION");
        const auto parsed = parse_mg_df2_fusion_env(dfev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_DF2_FUSION='%s'; keeping default auto\n",
                    dfev);
        }
        impl_->df2_fusion_mode = parsed.mode;
        impl_->df2_fusion_enabled = resolve_mg_df2_fusion_enabled(parsed.mode);
    }
    {
        const char* dfev = std::getenv("WARPGRID_MG_DF2_FUSED_LINEAR");
        const auto parsed = parse_mg_df2_fused_linear_env(dfev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_DF2_FUSED_LINEAR='%s'; keeping default auto\n",
                    dfev);
        }
        impl_->df2_fused_linear_mode = parsed.mode;
        impl_->df2_fused_linear_enabled = resolve_mg_df2_fused_linear_enabled(parsed.mode);
    }
    {
        const char* puev = std::getenv("WARPGRID_MG_PACKED_UNPACK");
        const auto parsed = parse_mg_packed_unpack_env(puev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_PACKED_UNPACK='%s'; keeping default auto\n",
                    puev);
        }
        impl_->packed_unpack_mode = parsed.mode;
        impl_->packed_unpack_enabled = resolve_mg_packed_unpack_enabled(parsed.mode);
        impl_->lm_head_bn64_enabled = resolve_mg_lm_bn64_enabled(parsed.mode);
    }
    {
        const char* qrev = std::getenv("WARPGRID_MG_QKVG_FUSED_REDUCE");
        const auto parsed = parse_mg_qkvg_fused_reduce_env(qrev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_QKVG_FUSED_REDUCE='%s'; keeping default auto\n",
                    qrev);
        }
        impl_->qkvg_fused_reduce_mode = parsed.mode;
    }
    {
        const char* snev = std::getenv("WARPGRID_MG_SPLITK_NORM_FUSION");
        const auto parsed = parse_mg_splitk_norm_fusion_env(snev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_SPLITK_NORM_FUSION='%s'; keeping default auto\n",
                    snev);
        }
        impl_->splitk_norm_fusion_mode = parsed.mode;
    }
    {
        const char* faev = std::getenv("WARPGRID_MG_NVFP4_FAST_ALU");
        const auto parsed = parse_mg_nvfp4_fast_alu_env(faev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_NVFP4_FAST_ALU='%s'; keeping default auto\n",
                    faev);
        }
        impl_->nvfp4_fast_alu_mode = parsed.mode;
    }
    {
        const char* isev = std::getenv("WARPGRID_MG_INT4_SUBNORM_ALU");
        const auto parsed = parse_mg_int4_subnorm_alu_env(isev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_INT4_SUBNORM_ALU='%s'; keeping default auto\n",
                    isev);
        }
        impl_->int4_subnorm_alu_mode = parsed.mode;
    }
    {
        const char* tnev = std::getenv("WARPGRID_MG_TAP_NORM_FUSION");
        const auto parsed = parse_mg_tap_norm_fusion_env(tnev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_TAP_NORM_FUSION='%s'; keeping default auto\n",
                    tnev);
        }
        impl_->tap_norm_fusion_mode = parsed.mode;
    }
    {
        const char* n2ev = std::getenv("WARPGRID_MG_NORM_2BAR");
        const auto parsed = parse_mg_norm_2bar_env(n2ev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_NORM_2BAR='%s'; keeping default auto\n",
                    n2ev);
        }
        impl_->norm_2bar_mode = parsed.mode;
    }
    {
        const char* amev = std::getenv("WARPGRID_MG_FAST_ARGMAX");
        const auto parsed = parse_mg_fast_argmax_env(amev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_FAST_ARGMAX='%s'; keeping default auto\n",
                    amev);
        }
        impl_->fast_argmax_mode = parsed.mode;
    }
    {
        const char* opev = std::getenv("WARPGRID_MG_OPT_PROFILE");
        const auto parsed = parse_mg_opt_profile_env(opev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_OPT_PROFILE='%s'; keeping default auto\n",
                    opev);
        }
        impl_->opt_profile_req = (MgOptProfile)parsed.mode;
    }
    {
        const char* ppev = std::getenv("WARPGRID_MG_PREPACK");
        const auto parsed = parse_mg_prepack_env(ppev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_PREPACK='%s'; keeping default off\n",
                    ppev);
        }
        impl_->prepack_req = parsed.mode;
    }
    {
        const char* psev = std::getenv("WARPGRID_MG_PREPACK_SCOPE");
        const auto parsed = parse_mg_prepack_scope_env(psev);
        if (!parsed.valid) {
            fprintf(stderr,
                    "[warpgrid] Warning: invalid WARPGRID_MG_PREPACK_SCOPE='%s'; keeping default all_gate_up\n",
                    psev);
        }
        impl_->prepack_scope = parsed.scope;
    }
    impl_->prepack_max_mib = parse_mg_prepack_max_mib_env(std::getenv("WARPGRID_MG_PREPACK_MAX_MIB"), 16384u);
    cfg = MuseGlimmerConfig::load(model_dir + "/config.json");
    impl_->logit_softcap = cfg.final_logit_softcapping;
    cfg.final_logit_softcapping = 0.0f;
    max_seq_len = std::min(max_seq, cfg.max_position_embeddings);
    if (cfg.hidden_size <= 0 || cfg.intermediate_size <= 0 || cfg.num_hidden_layers <= 0 ||
        cfg.vocab_size <= 0 || cfg.num_attention_heads <= 0 || cfg.num_key_value_heads <= 0 ||
        cfg.num_attention_heads < cfg.num_key_value_heads ||
        (cfg.num_attention_heads % cfg.num_key_value_heads) != 0 ||
        cfg.head_dim <= 0 || max_seq_len <= 0) {
        throw std::runtime_error("Invalid MuseGlimmer model geometry or max_seq_len");
    }
    // No active prefill can exceed the context. Apply the same bound to
    // the scratch allocations as to the dispatch geometry below.
    max_batch_tokens = std::clamp(max_chunk, 1, max_seq_len);
    max_slots = std::max(1, n_slots);
    num_snapshots = 0;
    const int blocks_per_seq = mg_checked_blocks_per_seq(cfg, max_seq_len, max_batch_tokens, max_slots);
    num_kv_blocks = blocks_per_seq * max_slots;

    // Inspect assistant metadata before device setup or loading either set
    // of tensor values. Keep the checked catalog for the later reads.
    const char* gain_env = std::getenv("WARPGRID_MG_DF2_GAINS");
    if (gain_env && dflash2_dir.empty())
        throw std::runtime_error("WARPGRID_MG_DF2_GAINS requires --dflash2");
    std::unique_ptr<SafetensorsFile> assistant;
    if (!dflash2_dir.empty()) {
        std::ifstream cf(dflash2_dir + "/config.json");
        if (!cf) throw std::runtime_error("Cannot open DFlash2 config.json: " + dflash2_dir + "/config.json");
        std::stringstream ss;
        ss << cf.rdbuf();
        const auto jc = json::parse(ss.str());
        auto shape = mg_df2_shape(jc, cfg, max_slots);
        assistant = std::make_unique<SafetensorsFile>();
        assistant->open(dflash2_dir);
        mg_check_df2_weights(*assistant, shape, cfg.vocab_size);

        impl_->df2_gains = MgDf2Gains::parse(gain_env, shape.layers);
        impl_->df2_num_layers = shape.layers;
        impl_->df2_hidden = shape.hidden;
        impl_->df2_heads = shape.heads;
        impl_->df2_kv_heads = shape.kv_heads;
        impl_->df2_head_dim = shape.head_dim;
        impl_->df2_inter = shape.intermediate;
        impl_->df2_eps = (float)jc["rms_norm_eps"].as_double(1e-5);
        impl_->df2_window = shape.window;
        impl_->df2_kv_cap = shape.kv_cap;
        const auto& rope = jc["rope_parameters"].is_object() ? jc["rope_parameters"] : jc;
        impl_->df2_rope_theta = (float)rope["rope_theta"].as_double(500000.0);
        // Keep the declared width for diagnostics and the bounded width for dispatch.
        df2.block_size = shape.block_size;
        impl_->df2_block = std::min(df2.block_size, kMgDraftRows);
        impl_->df2_mask_id = shape.mask_id;
        impl_->df2_group_size = shape.group_size;
        impl_->df2_sel_rank = shape.rank;
        impl_->df2_target_layer_ids = std::move(shape.taps);
    }

    impl_->dev = MTLCreateSystemDefaultDevice();
    if (!impl_->dev) throw std::runtime_error("No Metal device available");
    impl_->queue = [impl_->dev newCommandQueue];
    impl_->gpu_name = impl_->dev.name.UTF8String;
    impl_->vram_total_mib = (double)[impl_->dev recommendedMaxWorkingSetSize] / (1024.0 * 1024.0);

    NSError* err = nil;
    impl_->lib = nil;
    std::string m31_override_path;
    {
        std::lock_guard<std::mutex> lk(g_test_m31_mu);
        m31_override_path = g_test_m31_src_path;
        if (!m31_override_path.empty() && g_test_m31_cached_dev == impl_->dev &&
            g_test_m31_cached_lib != nil) {
            impl_->lib = g_test_m31_cached_lib;
        }
    }
    if (!m31_override_path.empty()) {
        if (!impl_->lib) {
            std::ifstream sf(m31_override_path);
            if (!sf) {
                throw std::runtime_error("Metal 3.1 test override source not found: " + m31_override_path);
            }
            std::stringstream ss;
            ss << sf.rdbuf();
            const std::string src_str = ss.str();
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = MTLLanguageVersion3_1;
            NSString* src = [[NSString alloc] initWithBytes:src_str.data()
                                                     length:src_str.size()
                                                   encoding:NSUTF8StringEncoding];
            impl_->lib = [impl_->dev newLibraryWithSource:src options:opts error:&err];
            if (!impl_->lib) {
                throw std::runtime_error(std::string("Metal 3.1 test override compile failed: ") +
                                         (err ? err.localizedDescription.UTF8String : "unknown"));
            }
            std::lock_guard<std::mutex> lk(g_test_m31_mu);
            if (g_test_m31_src_path == m31_override_path) {
                g_test_m31_cached_dev = impl_->dev;
                g_test_m31_cached_lib = impl_->lib;
            }
        }
    } else {
#ifdef WARPGRID_METAL_PRECOMPILED
        dispatch_data_t data = dispatch_data_create(
            kMetalLibBytes, kMetalLibLen, dispatch_get_main_queue(), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        impl_->lib = [impl_->dev newLibraryWithData:data error:&err];
#else
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_1;
        NSString* src = [[NSString alloc] initWithBytes:kMetalSourceBytes
                                                 length:kMetalSourceLen
                                               encoding:NSUTF8StringEncoding];
        impl_->lib = [impl_->dev newLibraryWithSource:src options:opts error:&err];
#endif
    }
    if (!impl_->lib) {
        throw std::runtime_error(std::string("Metal library load failed: ") +
                                 (err ? err.localizedDescription.UTF8String : "unknown"));
    }
    impl_->metal4_lib = ([impl_->lib newFunctionWithName:@"mg_dequant_nvfp4_bf16"] != nil);

    st.open(model_dir);
    const bool detected_is_int4 =
        st.has("model.language_model.embed_tokens.weight_packed") ||
        st.has("model.embed_tokens.weight_packed") ||
        st.has("lm_head.weight_packed");
    {
        MgExecProfileInput prof_in;
        prof_in.profile_req = impl_->opt_profile_req;
        prof_in.is_m3_ultra = mg_is_m3_ultra_gpu_name(impl_->gpu_name.c_str());
        prof_in.metal4_lib = impl_->metal4_lib;
        prof_in.is_int4 = detected_is_int4;
        prof_in.num_layers = (uint32_t)cfg.num_hidden_layers;
        prof_in.D = (uint32_t)cfg.hidden_size;
        prof_in.I = (uint32_t)cfg.intermediate_size;
        prof_in.Hq = (uint32_t)cfg.num_attention_heads;
        prof_in.Hkv = (uint32_t)cfg.num_key_value_heads;
        prof_in.HD = (uint32_t)cfg.head_dim;
        prof_in.gqa_balanced_split_mode = impl_->gqa_balanced_split_mode;
        prof_in.attn_t1_gqa_mode = impl_->attn_t1_gqa_mode;
        prof_in.df2_attn_gqa_mode = impl_->df2_attn_gqa_mode;
        prof_in.prefix_blit_coalesce_mode = impl_->prefix_blit_coalesce_mode;
        prof_in.kv_only_prefill_mode = impl_->kv_only_prefill_mode;
        prof_in.gate_up_sg8_mode = impl_->gate_up_sg8_mode;
        prof_in.gpu_df2_verify_mode = impl_->gpu_df2_verify_mode;
        prof_in.int4_fast_mode = impl_->int4_fast_mode;
        prof_in.verify_v2_mode = impl_->verify_v2_mode;
        prof_in.df2_fusion_mode = impl_->df2_fusion_mode;
        prof_in.df2_fused_linear_mode = impl_->df2_fused_linear_mode;
        prof_in.packed_unpack_mode = impl_->packed_unpack_mode;
        prof_in.qkvg_fused_reduce_mode = impl_->qkvg_fused_reduce_mode;
        prof_in.splitk_norm_fusion_mode = impl_->splitk_norm_fusion_mode;
        prof_in.nvfp4_fast_alu_mode = impl_->nvfp4_fast_alu_mode;
        prof_in.int4_subnorm_alu_mode = impl_->int4_subnorm_alu_mode;
        prof_in.tap_norm_fusion_mode = impl_->tap_norm_fusion_mode;
        prof_in.norm_2bar_mode = impl_->norm_2bar_mode;
        prof_in.fast_argmax_mode = impl_->fast_argmax_mode;
        const auto prof_plan = muse_glimmer_resolve_exec_profile(prof_in);
        impl_->prof_plan = prof_plan;
        impl_->opt_profile_effective = prof_plan.profile_effective;
        impl_->prefill_layers_per_command = 0;
        impl_->prefill_command_trace = false;
        if (const char* layers = std::getenv("WARPGRID_MG_PREFILL_LAYERS_PER_COMMAND")) {
            const int limit = !std::strcmp(layers, "4") ? 4 : !std::strcmp(layers, "8") ? 8 :
                              !std::strcmp(layers, "16") ? 16 : 0;
            if (limit && max_slots == 1 && cfg.num_hidden_layers == 52 &&
                impl_->opt_profile_effective == MgOptProfile::M3Ultra &&
                mg_is_m3_ultra_gpu_name(impl_->gpu_name.c_str())) {
                impl_->prefill_layers_per_command = limit;
                const char* trace = std::getenv("WARPGRID_MG_PREFILL_COMMAND_TRACE");
                impl_->prefill_command_trace = trace && !std::strcmp(trace, "1");
            }
            fprintf(stderr, "[mg-startup] prefill_layers_per_command=%d\n", impl_->prefill_layers_per_command);
        }
        impl_->prefers_fixed_spec_k = prof_plan.prefers_fixed_spec_k;
        impl_->gqa_balanced_split_enabled = prof_plan.gqa_balanced_split_enabled;
        impl_->attn_t1_gqa_enabled = prof_plan.attn_t1_gqa_enabled;
        impl_->df2_attn_gqa_kind = prof_plan.df2_attn_gqa_kind;
        impl_->df2_attn_gqa_enabled = prof_plan.df2_attn_gqa_enabled;
        impl_->prefix_blit_coalesce_enabled = prof_plan.prefix_blit_coalesce_enabled;
        impl_->kv_only_prefill_mode = prof_plan.kv_only_prefill_mode;
        impl_->gate_up_sg8_mode = prof_plan.gate_up_sg8_mode;
        impl_->gpu_df2_verify_mode = prof_plan.gpu_df2_verify_mode;
        impl_->int4_fast_enabled = prof_plan.int4_fast_enabled;
        impl_->verify_v2_min_m = prof_plan.verify_v2_min_m;
        impl_->verify_v2_enabled = (prof_plan.verify_v2_min_m > 0u);
        impl_->df2_fusion_enabled = prof_plan.df2_fusion_enabled;
        impl_->df2_fused_linear_enabled = prof_plan.df2_fused_linear_enabled;
        impl_->packed_unpack_enabled = prof_plan.packed_unpack_enabled;
        impl_->lm_head_bn64_enabled = prof_plan.lm_head_bn64_enabled;
        impl_->qkvg_fused_reduce_enabled = prof_plan.qkvg_fused_reduce_enabled;
        impl_->splitk_norm_fusion_enabled = prof_plan.splitk_norm_fusion_enabled;
        impl_->nvfp4_fast_alu_enabled = prof_plan.nvfp4_fast_alu_enabled;
        impl_->nvfp4_alu_v2_enabled = prof_plan.nvfp4_alu_v2_enabled;
        impl_->nvfp4_alu_v3_enabled = prof_plan.nvfp4_alu_v3_enabled;
        impl_->int4_subnorm_alu_enabled = prof_plan.int4_subnorm_alu_enabled;
        impl_->tap_norm_fusion_enabled = prof_plan.tap_norm_fusion_enabled;
        impl_->norm_2bar_enabled = prof_plan.norm_2bar_enabled;
        impl_->fast_argmax_enabled = prof_plan.fast_argmax_enabled;
        if (std::strcmp(prof_plan.fallback_reason, "none") != 0) {
            impl_->last_fallback_reason = prof_plan.fallback_reason;
            fprintf(stderr,
                    "[warpgrid] Warning: WARPGRID_MG_OPT_PROFILE=%s fell back to legacy (%s)\n",
                    mg_opt_profile_name(impl_->opt_profile_req),
                    prof_plan.fallback_reason);
        }
    }

    const bool three_row_ok = mg_int4_three_row_supported(cfg, detected_is_int4, impl_->opt_profile_effective,
                                                            impl_->int4_subnorm_alu_enabled, impl_->linear_multi_m_max);
    auto make_three_row = [&](const char* name, uint32_t threads = 128) -> id<MTLComputePipelineState> {
        auto pso = impl_->make_pso_optional(name);
        if (!pso || pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < threads) return nil;
        impl_->register_pso_telemetry(pso, kMgTelInt4SubnormAlu);
        return pso;
    };
    if (const char* env = std::getenv("WARPGRID_MG_INT4_THREE_ROW"); env && *env && std::strcmp(env, "off")) {
        const bool linear = !std::strcmp(env, "linear");
        if ((linear || !std::strcmp(env, "down")) && three_row_ok) {
            impl_->int4_psos.p_three_row = make_three_row("mg_exact_int4_m3n2x8");
            impl_->int4_psos.three_row_o = linear && impl_->int4_psos.p_three_row != nil;
        }
        fprintf(stderr, "[warpgrid] INT4 three-row projections requested=%s effective=%s\n",
                env, impl_->int4_psos.p_three_row ? env : "off");
    }
    if (const char* env = std::getenv("WARPGRID_MG_INT4_THREE_ROW_1SG"); env && *env) {
        auto& bank = impl_->int4_psos;
        const auto requested = parse_mg_int4_three_row_1sg(env);
        const int mask = mg_three_row_1sg_mask(requested.mode, bank.p_three_row != nil, bank.three_row_o,
                                                mg_is_m3_ultra_gpu_name(impl_->gpu_name.c_str()), max_slots);
        if (mask) bank.p_three_row_1sg = make_three_row("mg_exact_int4_m3n2_1sg", 32);
        bank.three_row_1sg = bank.p_three_row_1sg ? mask : 0;
        fprintf(stderr, "[warpgrid] INT4 three-row 1SG requested=%s effective=%s\n", env,
                mg_int4_three_row_1sg_name(bank.three_row_1sg));
    }
    if (const char* env = std::getenv("WARPGRID_MG_INT4_THREE_ROW_HEADS"); env && *env) {
        const auto requested = parse_mg_int4_three_row_heads(env);
        auto& bank = impl_->int4_psos;
        if (three_row_ok && (requested.mode & kMgThreeQkvg) && cfg.num_attention_heads == 32 &&
            cfg.num_key_value_heads == 2 && cfg.head_dim == 128)
            bank.p_three_qkvg = make_three_row("mg_exact_int4_qkvg_m3n2x8");
        if (three_row_ok && (requested.mode & kMgThreeLm) && st.has("lm_head.weight_packed"))
            bank.p_three_lm = make_three_row("mg_exact_int4_lm_m3n2x8");
        fprintf(stderr, "[warpgrid] INT4 three-row heads requested=%s effective=%s\n", env,
                mg_int4_three_row_heads_name(bank.p_three_qkvg != nil, bank.p_three_lm != nil));
    }
    impl_->p_embed = impl_->make_pso("mg_embed_norm_nvfp4");
    impl_->p_rms = impl_->make_pso("mg_rmsnorm");
    impl_->p_post_res = impl_->make_pso("mg_centered_rmsnorm_residual_add");
    impl_->p_post_pre = impl_->make_pso("mg_post_norm_res_pre_norm");
    impl_->p_gemv1 = impl_->make_pso("mg_nvfp4_gemv_t1");
    impl_->p_qkvg1 = impl_->make_pso("mg_nvfp4_gemv_qkvg_t1");
    impl_->p_gu1 = impl_->make_pso("mg_nvfp4_gate_up_swiglu_t1");
    impl_->p_lm1 = impl_->make_pso("mg_nvfp4_lm_head_softcap_t1");
    for (uint32_t m = 2u; m <= 8u; ++m) {
        impl_->p_gemvm[m] = impl_->make_pso_u32("mg_nvfp4_gemv_multi_m", m);
        impl_->p_qkvgm[m] = impl_->make_pso_u32("mg_nvfp4_gemv_qkvg_multi_m", m);
        impl_->p_gum[m] = impl_->make_pso_u32("mg_nvfp4_gate_up_swiglu_multi_m", m);
        impl_->p_lmm[m] = impl_->make_pso_u32("mg_nvfp4_lm_head_softcap_multi_m", m);
    }
    impl_->p_dequant_bf16 = impl_->make_pso_optional("mg_dequant_nvfp4_bf16");
    impl_->p_bf16_gemm128 = impl_->make_pso_optional("mg_bf16_gemm_mpp128x64");
    impl_->p_gemm = impl_->make_pso("mg_nvfp4_gemm_mpp");
    impl_->p_gemm16 = impl_->make_pso_optional("mg_nvfp4_gemm_mpp16");
    impl_->p_gemm16_splitk = impl_->make_pso_optional("mg_nvfp4_gemm_mpp16_splitk");
    impl_->p_splitk4_reduce = impl_->make_pso_optional("mg_splitk4_reduce_bf16");
    impl_->p_qkvg16 = impl_->make_pso_optional("mg_nvfp4_qkvg_mpp16");
    impl_->p_gate_up16 = impl_->make_pso_optional("mg_nvfp4_gate_up_swiglu_mpp16");
    impl_->p_gemm32 = impl_->make_pso("mg_nvfp4_gemm_mpp32");
    impl_->p_copy_bf16 = impl_->make_pso("mg_copy_bf16");
    impl_->p_swiglu = impl_->make_pso("mg_swiglu");
    impl_->p_qk = impl_->make_pso("mg_qk_norm_rope_kv_write");
    impl_->p_k_kv_write = impl_->make_pso_optional("mg_k_norm_rope_kv_write");
    impl_->p_qk_b = impl_->make_pso("mg_qk_norm_rope_kv_write_batch");
    impl_->p_attn_d = impl_->make_pso("mg_attn_gated_decode");
    if (impl_->attn_split_kv_mode != 0) {
        impl_->p_attn_d_splitkv = impl_->make_pso_optional("mg_attn_gated_decode_splitkv");
        impl_->p_attn_d_reduce = impl_->make_pso_optional("mg_attn_gated_decode_reduce");
        if (impl_->attn_t1_gqa_mode != 0) {
            impl_->p_attn_t1_gqa16 = impl_->make_pso_optional("mg_attn_t1_gqa16_splitkv");
        }
    }
    if (impl_->gqa_attn_mode != 0) {
        impl_->p_qk_gqa = impl_->make_pso_optional("mg_qk_norm_rope_kv_write_gqa");
        impl_->p_attn_gqa_sram32 = impl_->make_pso_optional("mg_attn_gqa_sram_32x64");
        impl_->p_attn_gqa_devq64 = impl_->make_pso_optional("mg_attn_gqa_devq_64x64");
        if (impl_->attn_split_kv_mode != 0) {
            impl_->p_attn_gqa_reduce = impl_->make_pso_optional("mg_attn_gqa_splitkv_reduce");
        }
    }
    if (impl_->sg8_mode != 0 || impl_->verify_v2_enabled || impl_->df2_fusion_enabled || impl_->df2_fused_linear_enabled) {
        impl_->p_splitk_reduce = impl_->make_pso_optional("mg_splitk_reduce_bf16");
        impl_->p_qkvg_splitk_reduce = impl_->make_pso_optional("mg_qkvg_splitk_reduce_bf16");
    }
    impl_->p_splitk_post_pre = impl_->make_pso_optional("mg_splitk_post_norm_res_pre_norm");
    if (impl_->sg8_mode != 0) {
        impl_->p_linear_sg8 = impl_->make_pso_optional("mg_nvfp4_linear_sg8");
        impl_->p_gate_up_sg8 = impl_->make_pso_optional("mg_nvfp4_gate_up_swiglu_sg8");
        impl_->p_gate_up_sg8_2p = impl_->make_pso_optional("mg_nvfp4_gate_up_swiglu_sg8_2p");
        impl_->p_gate_up_sg8_k128 = impl_->make_pso_optional("mg_nvfp4_gate_up_swiglu_sg8_k128");
        impl_->p_gate_up_sg8_dbuf = impl_->make_pso_optional("mg_nvfp4_gate_up_swiglu_sg8_dbuf");
        impl_->p_gate_up_sg8_sglocal = impl_->make_pso_optional("mg_nvfp4_gate_up_swiglu_sg8_sglocal");
        impl_->p_gate_up_sg8_8sg = impl_->make_pso_optional("mg_nvfp4_gate_up_swiglu_sg8_8sg");
        impl_->p_qkvg_sg8 = impl_->make_pso_optional("mg_nvfp4_qkvg_sg8");
        impl_->p_lm_sg8 = impl_->make_pso_optional("mg_nvfp4_lm_head_sg8");
        impl_->p_lm_bn64_sg8 = impl_->make_pso_optional("mg_nvfp4_lm_head_bn64_sg8");
        impl_->p_lm_sg8_argmax = impl_->make_pso_optional("mg_nvfp4_lm_head_sg8_argmax", true);
    }
    if (impl_->verify_v2_enabled || impl_->df2_fused_linear_enabled) {
        impl_->p_linear_v2_sg8 = impl_->make_pso_optional("mg_nvfp4_linear_v2_sg8");
        impl_->p_linear_v2_sg16 = impl_->make_pso_optional("mg_nvfp4_linear_v2_sg16");
        impl_->p_qkvg_v2_sg8 = impl_->make_pso_optional("mg_nvfp4_qkvg_v2_sg8");
        impl_->p_qkvg_v2_sg16 = impl_->make_pso_optional("mg_nvfp4_qkvg_v2_sg16");
        impl_->p_gate_up_v2_sg8 = impl_->make_pso_optional("mg_nvfp4_gate_up_v2_sg8");
        impl_->p_gate_up_v2_sg16 = impl_->make_pso_optional("mg_nvfp4_gate_up_v2_sg16");
        impl_->p_gate_up_splitk_reduce = impl_->make_pso_optional("mg_gate_up_splitk_reduce_swiglu");
        impl_->p_lm_v2_sg8 = impl_->make_pso_optional("mg_nvfp4_lm_head_v2_sg8");
        impl_->p_lm_v2_sg16 = impl_->make_pso_optional("mg_nvfp4_lm_head_v2_sg16");
        impl_->p_lm_v2_sg8_argmax = impl_->make_pso_optional("mg_nvfp4_lm_head_v2_sg8_argmax", true);
    }
    if (impl_->prefill_gemm_mode != 0) {
        impl_->p_qkvg32 = impl_->make_pso_optional("mg_nvfp4_qkvg_mpp32");
        impl_->p_gate_up32 = impl_->make_pso_optional("mg_nvfp4_gate_up_swiglu_mpp32");
        impl_->p_gemm32_splitk4 = impl_->make_pso_optional("mg_nvfp4_gemm_mpp32_splitk4");
        impl_->p_qkvg64 = impl_->make_pso_optional("mg_nvfp4_qkvg_mpp64");
        impl_->p_gate_up64 = impl_->make_pso_optional("mg_nvfp4_gate_up_swiglu_mpp64");
        impl_->p_gemm64 = impl_->make_pso_optional("mg_nvfp4_gemm_mpp64");
        impl_->p_dequant_qkvg = impl_->make_pso_optional("mg_dequant_qkvg_nvfp4_bf16");
        const char* tile = std::getenv("WARPGRID_MG_W10_TILE");
        if (tile && !impl_->w9_direct && !impl_->w9_sg4 && !impl_->w9_flat) {
            const std::string mode(tile);
            const char* suffix = mode == "small" ? "64x64_sg4" :
                                 mode == "wide" ? "128x128_sg8" :
                                 mode == "group" ? "128x64_grouped" : nullptr;
            if (suffix) {
                impl_->w10_tile = mode;
                impl_->w10_gemm = impl_->make_pso_optional((std::string("mg_bf16_gemm_mpp") + suffix).c_str());
                impl_->w10_up = impl_->make_pso_optional((std::string("mg_bf16_gemm_swiglu_epilogue_mpp") + suffix).c_str());
            }
        }
        impl_->p_bf16_gemm128_sg8 = impl_->make_pso_optional("mg_bf16_gemm_mpp128x64_sg8");
        if (impl_->w9_sg4) impl_->p_bf16_gemm128_sg4 = impl_->make_pso_optional("mg_bf16_gemm_mpp128x64_sg4");
        impl_->p_bf16_gemm64_sg8 = impl_->make_pso_optional("mg_bf16_gemm_mpp64x64_sg8");
        impl_->p_bf16_gemm32_sg4 = impl_->make_pso_optional("mg_bf16_gemm_mpp32x64_sg4");
        impl_->p_bf16_qkvg128_sg8 = impl_->make_pso_optional("mg_bf16_qkvg_mpp128x64_sg8");
        if (impl_->w9_sg4) impl_->p_bf16_qkvg128_sg4 = impl_->make_pso_optional("mg_bf16_qkvg_mpp128x64_sg4");
        impl_->p_bf16_qkvg64_sg8 = impl_->make_pso_optional("mg_bf16_qkvg_mpp64x64_sg8");
        impl_->p_bf16_qkvg32_sg4 = impl_->make_pso_optional("mg_bf16_qkvg_mpp32x64_sg4");
        impl_->p_bf16_swiglu_ep128_sg8 = impl_->make_pso_optional("mg_bf16_gemm_swiglu_epilogue_mpp128x64_sg8");
        if (impl_->w9_sg4) impl_->p_bf16_swiglu_ep128_sg4 = impl_->make_pso_optional("mg_bf16_gemm_swiglu_epilogue_mpp128x64_sg4");
        impl_->p_bf16_swiglu_ep64_sg8 = impl_->make_pso_optional("mg_bf16_gemm_swiglu_epilogue_mpp64x64_sg8");
        impl_->p_bf16_swiglu_ep32_sg4 = impl_->make_pso_optional("mg_bf16_gemm_swiglu_epilogue_mpp32x64_sg4");
    }
    impl_->p_attn_b = impl_->make_pso("mg_attn_gated_batch");
    impl_->p_attn_p = impl_->make_pso("mg_attn_gated_prefill");
    impl_->p_lm_mpp32 = impl_->make_pso("mg_nvfp4_lm_head_mpp32");
    impl_->p_argmax = impl_->make_pso("mg_argmax_f32");
    impl_->p_argmax_split = impl_->make_pso_optional("mg_argmax_split_f32");
    impl_->p_argmax_pairs = impl_->make_pso_optional("mg_argmax_pairs_f32");

    {
#ifdef WARPGRID_METAL_PRECOMPILED
        const int precompiled = 1;
#else
        const int precompiled = 0;
#endif
        std::string opt_summary;
        for (size_t i = 0; i < impl_->optional_pso_status.size(); ++i) {
            const auto& st_opt = impl_->optional_pso_status[i];
            if (i > 0) opt_summary += ' ';
            opt_summary += st_opt.name;
            opt_summary += '=';
            if (st_opt.ok) {
                opt_summary += "ok";
            } else {
                opt_summary += "FAIL(";
                opt_summary += st_opt.reason;
                opt_summary += ')';
            }
        }
        std::string splitkv_str = (impl_->attn_split_kv_mode == kMgDecodeSplits) ? "decode"
                                : (impl_->attn_split_kv_mode == -1) ? "auto"
                                : (impl_->attn_split_kv_mode == 0) ? "off"
                                : std::to_string(impl_->attn_split_kv_mode);
        std::string sg8_str = (impl_->sg8_mode == -1) ? "auto"
                            : (impl_->sg8_mode == 0) ? "off"
                            : std::to_string(impl_->sg8_mode);
        std::string pgemm_str = (impl_->prefill_gemm_mode == -1) ? "auto"
                              : (impl_->prefill_gemm_mode == 0) ? "off"
                              : "on";
        std::string gqa_str = (impl_->gqa_attn_mode == -1) ? "auto"
                            : (impl_->gqa_attn_mode == 0) ? "off"
                            : "on";
        std::string psnaps_str = (impl_->prefix_snaps_mode == -1) ? "auto"
                               : (impl_->prefix_snaps_mode == 0) ? "off"
                               : std::to_string(impl_->prefix_snaps_mode);
        std::string rbf16_str = mg_resident_bf16_mode_name(impl_->resident_bf16_mode);
        const auto gu_eff = impl_->resolve_gate_up_sg8_variant();
        id<MTLComputePipelineState> gu_pso = impl_->gate_up_sg8_pso_for(gu_eff);
        const size_t gu_tg_mem = (gu_pso != nil) ? (size_t)[gu_pso staticThreadgroupMemoryLength] : 0u;
        const size_t gu_max_thr = (gu_pso != nil) ? (size_t)[gu_pso maxTotalThreadsPerThreadgroup] : 0u;
        const char* kvonly_str = mg_kv_only_prefill_mode_name(impl_->kv_only_prefill_mode <= 0 ? 0 : impl_->kv_only_prefill_mode);
        impl_->pso_summary_str = opt_summary;
        fprintf(stderr,
                "[warpgrid] MuseGlimmer Metal pipelines: precompiled=%d opt_profile=%s(req=%s) linear_multi_m_max=%u attn_split_kv=%s gqa_attn=%s gqa_balanced_split=%s attn_t1_gqa=%s df2_attn_gqa=%s sg8_verify=%s gate_up_sg8=%s(req=%s,tg_mem=%zu,max_thr=%zu) prefill_gemm=%s kv_only_prefill=%s prefix_blit_coalesce=%s gpu_df2_verify=%s resident_bf16=%s int4_fast=%s verify_v2=%s df2_fusion=%s packed_unpack=%s qkvg_fused_red=%s splitk_norm=%s tap_norm=%s nvfp4_fast_alu=%s int4_subnorm=%s norm_2bar=%s fast_argmax=%s trace=%d prefix_snaps=%s optional=[%s]\n",
                precompiled,
                mg_opt_profile_name(impl_->opt_profile_effective),
                mg_opt_profile_name(impl_->opt_profile_req),
                impl_->linear_multi_m_max, splitkv_str.c_str(), gqa_str.c_str(),
                impl_->gqa_balanced_split_enabled ? "on" : "off",
                impl_->attn_t1_gqa_enabled ? "on" : "off",
                impl_->df2_attn_gqa_enabled ? mg_df2_attn_gqa_mode_name(impl_->df2_attn_gqa_kind) : "off",
                sg8_str.c_str(),
                mg_gate_up_sg8_mode_name(gu_eff), mg_gate_up_sg8_mode_name(impl_->gate_up_sg8_mode),
                gu_tg_mem, gu_max_thr, pgemm_str.c_str(), kvonly_str,
                impl_->prefix_blit_coalesce_enabled ? "on" : "off",
                mg_gpu_df2_verify_mode_name(impl_->gpu_df2_verify_mode),
                rbf16_str.c_str(),
                impl_->int4_fast_enabled ? "on" : "off",
                mg_verify_v2_mode_name(impl_->verify_v2_min_m),
                impl_->df2_fusion_enabled ? "on" : "off",
                mg_packed_unpack_mode_name(impl_->packed_unpack_enabled, impl_->lm_head_bn64_enabled),
                impl_->qkvg_fused_reduce_enabled ? "on" : "off",
                impl_->splitk_norm_fusion_enabled ? "on" : "off",
                impl_->tap_norm_fusion_enabled ? "on" : "off",
                mg_nvfp4_fast_alu_mode_name(impl_->nvfp4_fast_alu_eff_mode()),
                impl_->int4_subnorm_alu_enabled ? "on" : "off",
                impl_->norm_2bar_enabled ? "on" : "off",
                impl_->fast_argmax_enabled ? "on" : "off",
                impl_->trace_dispatch ? 1 : 0, psnaps_str.c_str(), opt_summary.c_str());
    }

    const std::string lm_prefix = (st.has("model.language_model.embed_tokens.weight") ||
                                   st.has("model.language_model.embed_tokens.weight_packed"))
                                      ? "model.language_model"
                                      : "model";

    const uint32_t D = (uint32_t)cfg.hidden_size;
    const uint32_t I = (uint32_t)cfg.intermediate_size;
    const uint32_t Qdim = (uint32_t)(cfg.num_attention_heads * cfg.head_dim);
    const uint32_t KVdim = (uint32_t)(cfg.num_key_value_heads * cfg.head_dim);

    impl_->weight_bytes_total = 0;
    impl_->embed_tokens = impl_->load_nvfp4(st, lm_prefix + ".embed_tokens", (uint32_t)cfg.vocab_size, D);
    impl_->lm_head = impl_->load_nvfp4(st, "lm_head", (uint32_t)cfg.vocab_size, D);
    impl_->final_norm = impl_->load_bf16(st, lm_prefix + ".norm.weight", D);

    const int sliding_kv_cap = cfg.sliding_kv_cap_for(max_seq_len, max_batch_tokens);
    inplace_max_trunc_ = cfg.inplace_max_truncate_for(max_seq_len, max_batch_tokens);
    impl_->swa_snapshot = MgSnapshotRing::layout(sliding_kv_cap, cfg.sliding_window, impl_->snapshot_window);
    impl_->df2_snapshot = {};
    impl_->layers.resize((size_t)cfg.num_hidden_layers);
    impl_->full_layer_ids.clear();
    impl_->swa_layer_ids.clear();
    impl_->kv_bytes_total = 0;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = impl_->layers[(size_t)l];
        lw.is_sliding = cfg.is_sliding(l);
        if (lw.is_sliding) impl_->swa_layer_ids.push_back(l);
        else impl_->full_layer_ids.push_back(l);
        lw.rope_theta = cfg.rope_theta_for_layer(l);
        lw.kv_cap = lw.is_sliding ? (uint32_t)sliding_kv_cap : (uint32_t)max_seq_len;
        lw.slot_stride = (uint64_t)lw.kv_cap * (uint64_t)KVdim;

        const std::string lp = lm_prefix + ".layers." + std::to_string(l);
        lw.input_layernorm = impl_->load_bf16(st, lp + ".input_layernorm.weight", D);
        lw.post_attention_layernorm = impl_->load_bf16(st, lp + ".post_attention_layernorm.weight", D);
        lw.pre_feedforward_layernorm = impl_->load_bf16(st, lp + ".pre_feedforward_layernorm.weight", D);
        lw.post_feedforward_layernorm = impl_->load_bf16(st, lp + ".post_feedforward_layernorm.weight", D);

        lw.q_proj = impl_->load_nvfp4(st, lp + ".self_attn.q_proj", Qdim, D);
        lw.k_proj = impl_->load_nvfp4(st, lp + ".self_attn.k_proj", KVdim, D);
        lw.v_proj = impl_->load_nvfp4(st, lp + ".self_attn.v_proj", KVdim, D);
        lw.gate_proj = impl_->load_nvfp4(st, lp + ".self_attn.gate_proj", Qdim, D);
        lw.o_proj = impl_->load_nvfp4(st, lp + ".self_attn.o_proj", D, Qdim);

        lw.mlp_gate_proj = impl_->load_nvfp4(st, lp + ".mlp.gate_proj", I, D);
        lw.mlp_up_proj = impl_->load_nvfp4(st, lp + ".mlp.up_proj", I, D);
        lw.mlp_down_proj = impl_->load_nvfp4(st, lp + ".mlp.down_proj", D, I);

        const size_t kv_bytes = (size_t)max_slots * (size_t)lw.slot_stride * 2u;
        lw.k_cache = impl_->alloc_private(kv_bytes);
        lw.v_cache = impl_->alloc_private(kv_bytes);
        impl_->kv_bytes_total += kv_bytes * 2u;
    }

    const size_t max_T = (size_t)std::max(max_batch_tokens, std::max(max_slots, 16));
    // Single-slot target width is independent of assistant block size. Keep
    // the existing SWA padding and scratch limits when max_chunk is small.
    target_verify_capacity = 16;
    const auto route = parse_mg_w8_route_env(std::getenv("WARPGRID_MG_W8_ROUTE"));
    const auto width = parse_mg_w8_max_w_env(std::getenv("WARPGRID_MG_W8_MAX_W"));
    if (max_slots == 1 && route.mode != MgW8RouteMode::Off && !mg_w8_is_narrow(route.mode) && width.valid) {
        for (int w : {32, 64}) {
            if (w <= width.max_w && w <= max_batch_tokens && w <= max_seq_len)
                target_verify_capacity = w;
        }
    }
    const size_t max_L = (size_t)std::max(max_slots, target_verify_capacity);
    if (cfg.vocab_size <= 0 || (size_t)cfg.vocab_size > SIZE_MAX / sizeof(float) / max_L)
        throw std::overflow_error("invalid target logits capacity");
    impl_->d_tokens = impl_->alloc_shared(max_T * sizeof(int32_t));
    impl_->d_out_ids = impl_->alloc_shared(max_L * sizeof(int32_t));
    impl_->d_slots = impl_->alloc_shared((size_t)max_slots * sizeof(int32_t));
    impl_->d_positions = impl_->alloc_shared((size_t)max_slots * sizeof(int32_t));

    impl_->d_hidden = impl_->alloc_private(max_T * (size_t)D * 2u);
    impl_->d_norm = impl_->alloc_private(max_T * (size_t)D * 2u);
    impl_->d_q = impl_->alloc_private(max_T * (size_t)Qdim * 2u);
    impl_->d_k = impl_->alloc_private(max_T * (size_t)KVdim * 2u);
    impl_->d_v = impl_->alloc_private(max_T * (size_t)KVdim * 2u);
    impl_->d_gate = impl_->alloc_private(max_T * (size_t)Qdim * 2u);
    impl_->d_attn_out = impl_->alloc_private(max_T * (size_t)Qdim * 2u);
    impl_->d_sub_out = impl_->alloc_private(max_T * (size_t)D * 2u);
    impl_->d_mlp_gate = impl_->alloc_private(max_T * (size_t)I * 2u);
    impl_->d_mlp_up = impl_->alloc_private(max_T * (size_t)I * 2u);
    impl_->d_mlp_act = impl_->alloc_private(max_T * (size_t)I * 2u);
    impl_->d_logits_f32 = impl_->alloc_shared(max_L * (size_t)cfg.vocab_size * sizeof(float));
    {
        const size_t tiles_v = ((size_t)cfg.vocab_size + 31u) / 32u;
        const size_t per_row = std::max<size_t>(16384u, tiles_v);
        impl_->d_argmax_cap_elems = std::max<size_t>(16u, max_L) * per_row;
        impl_->d_argmax_vals = impl_->alloc_private(impl_->d_argmax_cap_elems * sizeof(float));
        impl_->d_argmax_idxs = impl_->alloc_private(impl_->d_argmax_cap_elems * sizeof(int32_t));
    }
    if (impl_->attn_split_kv_mode != 0 &&
        ((impl_->p_attn_d_splitkv != nil && impl_->p_attn_d_reduce != nil) ||
         (impl_->gqa_attn_mode != 0 && impl_->metal4_lib &&
          impl_->p_attn_gqa_reduce != nil &&
          (impl_->p_attn_gqa_sram32 != nil || impl_->has_e6_devq_psos()))) &&
        cfg.head_dim == 128 && cfg.num_attention_heads > 0) {
        const size_t n_ml = mg_attn_scratch_records_per_head(Impl::kMaxAttnDecodeT, Impl::kMaxAttnSplits) *
                            (size_t)cfg.num_attention_heads;
        impl_->d_attn_part_ml_bytes = n_ml * sizeof(float) * 2u;
        impl_->d_attn_part_o_bytes = n_ml * 128u * sizeof(float);
        impl_->d_attn_part_ml = impl_->alloc_private(impl_->d_attn_part_ml_bytes);
        impl_->d_attn_part_o = impl_->alloc_private(impl_->d_attn_part_o_bytes);
    }
    if (impl_->gqa_attn_mode != 0 && impl_->metal4_lib && impl_->has_e6_devq_psos()) {
        impl_->d_q_gqa_bytes = (max_T + 128u) * (size_t)Qdim * 2u;
        impl_->d_q_gqa = impl_->alloc_private(impl_->d_q_gqa_bytes);
    }

    // The direct MPP views require dense, slot-zero [position,2,128]
    // storage. Check the immutable buffer layout once, after allocation.
    if (const char* opt = std::getenv("WARPGRID_MG_DIRECT_KV"); opt && !std::strcmp(opt, "1")) {
        auto& m = *impl_;
        const size_t q_bytes = max_T * 32u * 128u * 2u;
        if (detected_is_int4 && m.metal4_lib && m.has_e6_devq_psos() &&
            m.opt_profile_effective == MgOptProfile::M3Ultra && mg_is_m3_ultra_gpu_name(m.gpu_name.c_str()) &&
            m.gqa_attn_mode == -1 && m.attn_split_kv_mode == -1 &&
            max_slots == 1 && max_batch_tokens == kMgReuseChunk && max_seq_len >= kMgReuseChunk &&
            max_seq_len <= (1 << 20) && cfg.num_hidden_layers == 52 && cfg.num_attention_heads == 32 &&
            cfg.num_key_value_heads == 2 && cfg.head_dim == 128 && m.full_layer_ids.size() == 13 &&
            m.d_q_gqa.length >= q_bytes && m.d_gate.length >= q_bytes && m.d_attn_out.length >= q_bytes &&
            std::all_of(m.full_layer_ids.begin(), m.full_layer_ids.end(), [&](int l) {
                const auto& w = m.layers[l];
                return !w.is_sliding && w.kv_cap == uint32_t(max_seq_len) &&
                       w.slot_stride == uint64_t(max_seq_len) * 256u &&
                       w.k_cache.length == w.slot_stride * 2 && w.v_cache.length == w.slot_stride * 2;
            })) {
            auto ps = m.make_pso_optional("mg_attn_gqa_direct_64x64");
            if (ps && ps.threadExecutionWidth == 32 && ps.maxTotalThreadsPerThreadgroup >= 256)
                m.p_attn_gqa_direct = ps;
        }
        fprintf(stderr, "[mg-startup] direct_kv=%d requested=1\n", int(m.p_attn_gqa_direct != nil));
    }

    impl_->slot_ngram_hist.assign((size_t)max_slots, {});
    impl_->slot_ngram_gate.assign((size_t)max_slots, {});
    impl_->slot_ngram_pre_verify_len.assign((size_t)max_slots, 0);
    impl_->df2_precommitted_len.assign((size_t)max_slots, 0);
    impl_->slot_block_table.assign((size_t)max_slots, {});
    impl_->slot_prefilled_pos.assign((size_t)max_slots, 0);
    impl_->slot_saved_blocks.assign((size_t)max_slots, 0);
    impl_->kv_pool_k.clear();
    impl_->kv_pool_v.clear();
    impl_->snapshots.clear();

    if (assistant) {
        impl_->df2_snapshot = MgSnapshotRing::layout(impl_->df2_kv_cap, impl_->df2_window, impl_->snapshot_window);
        impl_->p_bf16_gemv = impl_->make_pso("bf16_gemv_kernel");
        // The embedded Metal 3.1 source has no tiled BF16 GEMM. Its GEMV
        // accepts all M rows via the Y dimension of the dispatch grid.
        impl_->p_bf16_gemm32 = impl_->metal4_lib
            ? impl_->make_pso("bf16_gemm_tiled32x64_kernel") : nil;
        impl_->p_bf16_add_inplace = impl_->make_pso("mg_df2_add_inplace");
        impl_->p_df2_concat_taps = impl_->make_pso("qwen4_df2_concat_taps_kernel");
        impl_->p_df2_store_ring_kv = impl_->make_pso("qwen4_df2_store_ring_kv_kernel");
        impl_->p_df2_rmsnorm = impl_->make_pso("rmsnorm_kernel");
        impl_->p_df2_add_rmsnorm = impl_->make_pso("mg_df2_add_rmsnorm");
        impl_->p_df2_qk_rope = impl_->make_pso("qk_norm_rope_kernel");
        if (impl_->verify_v2_enabled || impl_->df2_fused_linear_enabled) {
            impl_->p_df2_qk_rope_fused = impl_->make_pso_optional("mg_df2_qk_rope_fused");
        }
        if (impl_->df2_fusion_enabled) {
            impl_->p_df2_k_rope_store_ring_kv = impl_->make_pso_optional("mg_df2_k_rope_store_ring_kv");
            impl_->p_bf16_linear_v2_sg8 = impl_->make_pso_optional("mg_bf16_linear_v2_sg8");
            impl_->p_bf16_linear_v2_sg16 = impl_->make_pso_optional("mg_bf16_linear_v2_sg16");
            impl_->p_df2_splitk_reduce_conv0 = impl_->make_pso_optional("mg_df2_splitk_reduce_and_conv0");
            impl_->p_df2_conv1_add_rmsnorm = impl_->make_pso_optional("mg_df2_conv1_add_rmsnorm");
        }
        if (gain_env) {
            fprintf(stderr, "[mg-df2-gains] values=%s fused=%d\n", gain_env,
                    int(impl_->df2_fusion_enabled && impl_->p_df2_conv1_add_rmsnorm != nil));
        }
        impl_->p_df2_conv = impl_->make_pso("dflash2_grouped_dyn_conv_kernel");
        impl_->p_df2_attn = impl_->make_pso("dflash2_block_attn_kernel");
        if (impl_->df2_attn_gqa_mode != 0) {
            impl_->p_df2_attn_gqa = impl_->make_pso_optional("mg_df2_block_attn_gqa_32x64");
            impl_->p_df2_attn_f32_gqa = impl_->make_pso_optional("mg_df2_block_attn_f32_gqa");
            impl_->p_df2_attn_gqa_reduce = impl_->make_pso_optional("mg_df2_block_attn_splitkv_reduce");
        }
        impl_->p_df2_topk16_split = impl_->make_pso("dflash2_topk16_split_kernel");
        impl_->p_df2_topk16_merge = impl_->make_pso("dflash2_topk16_merge_kernel");
        impl_->p_df2_select_top16 = impl_->make_pso_optional("mg_df2_select_top16_greedy");

        auto& df2_st = *assistant;
        const uint32_t dD = (uint32_t)impl_->df2_hidden;
        const uint32_t dI = (uint32_t)impl_->df2_inter;
        const uint32_t dQ = (uint32_t)(impl_->df2_heads * impl_->df2_head_dim);
        const uint32_t dKV = (uint32_t)(impl_->df2_kv_heads * impl_->df2_head_dim);
        const uint32_t n_taps = (uint32_t)impl_->df2_target_layer_ids.size();

        impl_->df2_fc = impl_->load_nvfp4(df2_st, "fc", dD, n_taps * dD);
        impl_->df2_hidden_norm = impl_->load_bf16(df2_st, "hidden_norm.weight");
        impl_->df2_final_norm = impl_->load_bf16(df2_st, "norm.weight");
        impl_->df2_sel_hproj = impl_->load_bf16(df2_st, "candidate_selector.hidden_projection.weight");
        impl_->df2_sel_pred_cb = impl_->load_bf16(df2_st, "candidate_selector.predecessor_codebook");
        impl_->df2_sel_succ_cb = impl_->load_bf16(df2_st, "candidate_selector.successor_codebook");

        impl_->df2_layers.resize((size_t)impl_->df2_num_layers);
        impl_->df2_k_cache.resize((size_t)impl_->df2_num_layers);
        impl_->df2_v_cache.resize((size_t)impl_->df2_num_layers);
        for (int l = 0; l < impl_->df2_num_layers; ++l) {
            auto& dl = impl_->df2_layers[(size_t)l];
            const std::string lp = "layers." + std::to_string(l);
            dl.input_ln = impl_->load_bf16(df2_st, lp + ".input_layernorm.weight");
            dl.post_ln = impl_->load_bf16(df2_st, lp + ".post_attention_layernorm.weight");
            dl.q_norm = impl_->load_bf16(df2_st, lp + ".self_attn.q_norm.weight");
            dl.k_norm = impl_->load_bf16(df2_st, lp + ".self_attn.k_norm.weight");
            dl.attn_conv_base = impl_->load_bf16(df2_st, lp + ".attention_conv.base_kernel");
            dl.attn_conv_proj = impl_->load_bf16(df2_st, lp + ".attention_conv.kernel_projection.weight");
            dl.mlp_conv_base = impl_->load_bf16(df2_st, lp + ".mlp_conv.base_kernel");
            dl.mlp_conv_proj = impl_->load_bf16(df2_st, lp + ".mlp_conv.kernel_projection.weight");
            dl.q_proj = impl_->load_nvfp4(df2_st, lp + ".self_attn.q_proj", dQ, dD);
            dl.k_proj = impl_->load_nvfp4(df2_st, lp + ".self_attn.k_proj", dKV, dD);
            dl.v_proj = impl_->load_nvfp4(df2_st, lp + ".self_attn.v_proj", dKV, dD);
            dl.o_proj = impl_->load_nvfp4(df2_st, lp + ".self_attn.o_proj", dD, dQ);
            dl.gate_proj = impl_->load_nvfp4(df2_st, lp + ".mlp.gate_proj", dI, dD);
            dl.up_proj = impl_->load_nvfp4(df2_st, lp + ".mlp.up_proj", dI, dD);
            dl.down_proj = impl_->load_nvfp4(df2_st, lp + ".mlp.down_proj", dD, dI);

            const size_t dkv_bytes = (size_t)max_slots * (size_t)impl_->df2_kv_cap * (size_t)dKV * 2u;
            impl_->df2_k_cache[(size_t)l] = impl_->alloc_private(dkv_bytes);
            impl_->df2_v_cache[(size_t)l] = impl_->alloc_private(dkv_bytes);
            impl_->kv_bytes_total += dkv_bytes * 2u;
        }

        const size_t aux_T = std::max(max_T, (size_t)max_slots * (size_t)std::max(impl_->df2_block, 16));
        impl_->df2_aux_stride = mg_checked_aux_stride(aux_T, dD);
        impl_->b_aux_taps = impl_->alloc_private((size_t)n_taps * aux_T * (size_t)dD * 2u);
        impl_->df2_ctx_cat = impl_->alloc_private(max_T * (size_t)n_taps * (size_t)dD * 2u);
        impl_->df2_ctx_fc = impl_->alloc_private(max_T * (size_t)dD * 2u);
        impl_->df2_ctx_norm = impl_->alloc_private(max_T * (size_t)dD * 2u);
        impl_->df2_ctx_k = impl_->alloc_private(max_T * (size_t)dKV * 2u);
        impl_->df2_ctx_v = impl_->alloc_private(max_T * (size_t)dKV * 2u);

        const size_t max_B = (size_t)std::max(impl_->df2_block, 16);
        const uint32_t dyn_dim = 4u * (dD / (uint32_t)impl_->df2_group_size);
        impl_->df2_tok_ids = impl_->alloc_shared(max_B * sizeof(int32_t));
        impl_->df2_res = impl_->alloc_private(max_B * (size_t)dD * 2u);
        impl_->df2_x = impl_->alloc_private(max_B * (size_t)dD * 2u);
        impl_->df2_xc = impl_->alloc_private(max_B * (size_t)dD * 2u);
        impl_->df2_dyn = impl_->alloc_private(max_B * (size_t)dyn_dim * 2u);
        impl_->df2_q = impl_->alloc_private(max_B * (size_t)dQ * 2u);
        impl_->df2_k = impl_->alloc_private(max_B * (size_t)dKV * 2u);
        impl_->df2_v = impl_->alloc_private(max_B * (size_t)dKV * 2u);
        impl_->df2_attn_out = impl_->alloc_private(max_B * (size_t)dQ * 2u);
        if ((impl_->p_df2_attn_gqa != nil || impl_->p_df2_attn_f32_gqa != nil) &&
            impl_->p_df2_attn_gqa_reduce != nil) {
            impl_->df2_attn_part_max_splits = 16u;
            const size_t n_pm = max_B * (size_t)impl_->df2_heads * (size_t)impl_->df2_attn_part_max_splits;
            impl_->df2_attn_part_ml = impl_->alloc_private(n_pm * sizeof(float) * 2u);
            impl_->df2_attn_part_o = impl_->alloc_private(n_pm * (size_t)impl_->df2_head_dim * sizeof(float));
        }
        impl_->df2_proj_out = impl_->alloc_private(max_B * (size_t)dD * 2u);
        impl_->df2_mlp_g = impl_->alloc_private(max_B * (size_t)dI * 2u);
        impl_->df2_mlp_u = impl_->alloc_private(max_B * (size_t)dI * 2u);
        impl_->df2_logits_f32 = impl_->alloc_private(max_B * (size_t)cfg.vocab_size * sizeof(float));
        impl_->df2_h_sel = impl_->alloc_shared(max_B * (size_t)impl_->df2_sel_rank * 2u);
        impl_->df2_part_v = impl_->alloc_private(max_B * 32u * 16u * sizeof(float));
        impl_->df2_part_i = impl_->alloc_private(max_B * 32u * 16u * sizeof(int32_t));
        impl_->df2_top_v = impl_->alloc_shared(max_B * 16u * sizeof(float));
        impl_->df2_top_i = impl_->alloc_shared(max_B * 16u * sizeof(int32_t));
        impl_->df2_sel_drafts = impl_->alloc_shared(max_B * sizeof(int32_t));
        impl_->df2_sel_pre_conf = impl_->alloc_shared(max_B * sizeof(float));

        assistant.reset();
        impl_->df2_loaded = true;
        df2.loaded = true;
        df2.window = impl_->df2_window;
        draft_k = mg_draft_width(draft_k, true, false, true, kMgDraftRows, df2.block_size,
                                 std::min(target_verify_capacity, impl_->df2_aux_stride)).configured;
        fprintf(stderr,
                "[warpgrid] MuseGlimmer DFlash2 loaded: %d layers, block=%d, mask=%d, taps=%u, window=%d, draft_k=%d\n",
                impl_->df2_num_layers, df2.block_size, impl_->df2_mask_id, n_taps, impl_->df2_window, draft_k);
    }

    if (impl_->prefill_gemm_mode != 0 && impl_->metal4_lib &&
        (uint32_t)max_batch_tokens >= Impl::kPrefillDeqMin &&
        impl_->has_e5_bf16_gemm()) {
        size_t max_deq = 0u;
        const size_t qkvg_n = (size_t)Qdim + (size_t)KVdim + (size_t)KVdim + (size_t)Qdim;
        max_deq = std::max(max_deq, qkvg_n * (size_t)D * 2u);
        max_deq = std::max(max_deq, (size_t)I * (size_t)D * 2u);
        max_deq = std::max(max_deq, (size_t)D * (size_t)Qdim * 2u);
        if (impl_->df2_loaded) {
            max_deq = std::max(max_deq, (size_t)impl_->df2_fc.N * (size_t)impl_->df2_fc.K * 2u);
        }
        if (max_deq > 0u) {
            impl_->ensure_w_deq_bytes(max_deq);
        }
    }

    impl_->apply_prepack_at_load();

    // E8a/E8b: Load-time resident BF16 weights (opt-in via WARPGRID_MG_RESIDENT_BF16=ffn|all_linear; default off).
    if (impl_->resident_bf16_mode != MgResidentBf16Mode::Off) {
        const bool req_all = (impl_->resident_bf16_mode == MgResidentBf16Mode::AllLinear);
        const bool pgemm_ok = (impl_->prefill_gemm_mode != 0);
        const bool pso_ffn_ok = (impl_->metal4_lib && impl_->has_e5_bf16_swiglu_ep(impl_->has_int4_weights));
        const bool pso_attn_ok = (impl_->has_e5_bf16_qkvg(impl_->has_int4_weights) &&
                                  impl_->has_e5_bf16_gemm(impl_->has_int4_weights));
        const bool align_ok = (D > 0u && I > 0u && (D & 15u) == 0u && (I & 15u) == 0u);
        const bool attn_align_ok = (Qdim > 0u && KVdim > 0u && (Qdim & 15u) == 0u && (KVdim & 15u) == 0u);
        bool all_qkvg_same_fmt = true;
        for (const auto& lw : impl_->layers) {
            const bool f0 = lw.q_proj.is_int4;
            if (lw.k_proj.is_int4 != f0 || lw.v_proj.is_int4 != f0 || lw.gate_proj.is_int4 != f0) {
                all_qkvg_same_fmt = false;
                break;
            }
        }
        if (!pgemm_ok) {
            impl_->resident_bf16_reason = "prefill_gemm_off";
            impl_->last_fallback_reason = "prefill_gemm_off";
            fprintf(stderr, "[warpgrid] Warning: WARPGRID_MG_RESIDENT_BF16 disabled (prefill_gemm_off); using on-the-fly dequant\n");
        } else if (!pso_ffn_ok) {
            impl_->resident_bf16_reason = "missing_metal4_or_e5_pso";
            impl_->last_fallback_reason = "missing_metal4_or_e5_pso";
            fprintf(stderr, "[warpgrid] Warning: WARPGRID_MG_RESIDENT_BF16 disabled (missing_metal4_or_e5_pso); using on-the-fly dequant\n");
        } else if (!align_ok) {
            impl_->resident_bf16_reason = "unaligned_ffn_geometry";
            impl_->last_fallback_reason = "unaligned_ffn_geometry";
            fprintf(stderr, "[warpgrid] Warning: WARPGRID_MG_RESIDENT_BF16 disabled (unaligned_ffn_geometry); using on-the-fly dequant\n");
        } else {
            uint64_t override_budget = 0u;
            {
                std::lock_guard<std::mutex> lk(g_test_res_bf16_mu);
                override_budget = g_test_res_bf16_budget_bytes;
            }
            const uint64_t rec_ws = (uint64_t)[impl_->dev recommendedMaxWorkingSetSize];
            const uint64_t budget_limit = (override_budget > 0u) ? override_budget : rec_ws;
            const uint64_t safety_reserve = (override_budget > 0u && override_budget < (2ULL << 30))
                ? 0u : (2ULL << 30);
            uint64_t cur_alloc = (uint64_t)[impl_->dev currentAllocatedSize];
            if (cur_alloc == 0u) {
                cur_alloc = (uint64_t)impl_->weight_bytes_total + (uint64_t)impl_->kv_bytes_total;
            }
            const uint64_t unalloc_ws = (uint64_t)8ull * 16ull * (uint64_t)I * 4ull;
            uint64_t explicit_prefix_min = 0u;
            if (impl_->prefix_snaps_mode > 0) {
                const uint64_t swa_snap_bytes = impl_->swa_layer_ids.size() * 2ull *
                    impl_->swa_snapshot.stored * (uint64_t)KVdim * 2ull;
                const uint64_t df2_snap_bytes = impl_->df2_loaded
                    ? (uint64_t)impl_->df2_num_layers * 2ull *
                      (uint64_t)impl_->df2_snapshot.stored * (uint64_t)(impl_->df2_kv_heads * impl_->df2_head_dim) * 2ull
                    : 0u;
                const uint64_t min_blocks = num_kv_blocks;
                const uint64_t one_block_bytes = (uint64_t)impl_->full_layer_ids.size() * 2ull *
                                                 (uint64_t)kKvBlockSize * (uint64_t)KVdim * 2ull;
                explicit_prefix_min = (uint64_t)impl_->prefix_snaps_mode * (swa_snap_bytes + df2_snap_bytes) +
                                      min_blocks * one_block_bytes;
            }
            bool want_attn_bf16 = req_all && pso_attn_ok && attn_align_ok && all_qkvg_same_fmt;
            bool downgraded_to_ffn = (req_all && !want_attn_bf16);
            MgResidentBf16BudgetInput bin;
            bin.num_layers = (uint32_t)cfg.num_hidden_layers;
            bin.D = D;
            bin.I = I;
            bin.current_allocated_bytes = cur_alloc;
            bin.unallocated_workspace_bytes = unalloc_ws;
            bin.budget_limit_bytes = budget_limit;
            bin.max_buffer_length = (uint64_t)[impl_->dev maxBufferLength];
            bin.safety_reserve_bytes = safety_reserve;
            bin.prefix_snaps_mode = impl_->prefix_snaps_mode;
            bin.explicit_prefix_min_bytes = explicit_prefix_min;
            bin.include_attn_linear = want_attn_bf16;
            bin.Qdim = Qdim;
            bin.KVdim = KVdim;
            auto bplan = muse_glimmer_plan_resident_bf16_budget(bin);
            if (!bplan.allowed && want_attn_bf16) {
                fprintf(stderr,
                        "[warpgrid] Warning: WARPGRID_MG_RESIDENT_BF16=all_linear exceeded budget (%s; need=%.2f GiB, limit=%.2f GiB); falling back to ffn\n",
                        bplan.reason,
                        (double)bplan.total_bf16_bytes / (1024.0 * 1024.0 * 1024.0),
                        (double)budget_limit / (1024.0 * 1024.0 * 1024.0));
                want_attn_bf16 = false;
                downgraded_to_ffn = true;
                bin.include_attn_linear = false;
                bplan = muse_glimmer_plan_resident_bf16_budget(bin);
            }
            if (!bplan.allowed) {
                impl_->resident_bf16_reason = bplan.reason;
                impl_->last_fallback_reason = bplan.reason;
                fprintf(stderr,
                        "[warpgrid] Warning: WARPGRID_MG_RESIDENT_BF16 disabled (%s; need=%.2f GiB, used=%.2f GiB, limit=%.2f GiB); using on-the-fly dequant\n",
                        bplan.reason,
                        (double)bplan.total_bf16_bytes / (1024.0 * 1024.0 * 1024.0),
                        (double)cur_alloc / (1024.0 * 1024.0 * 1024.0),
                        (double)budget_limit / (1024.0 * 1024.0 * 1024.0));
            } else {
                if (bplan.prefix_conflict_warning) {
                    fprintf(stderr,
                            "[warpgrid] Warning: WARPGRID_MG_RESIDENT_BF16=%s (%.2f GiB) plus explicit WARPGRID_MG_PREFIX_SNAPS=%d may exceed recommendedWorkingSetSize (%.2f GiB)\n",
                            want_attn_bf16 ? "all_linear" : "ffn",
                            (double)bplan.total_bf16_bytes / (1024.0 * 1024.0 * 1024.0),
                            impl_->prefix_snaps_mode,
                            (double)budget_limit / (1024.0 * 1024.0 * 1024.0));
                }
                const size_t ffn_bytes = (size_t)bplan.one_mat_bytes;
                const uint64_t ffn_nblks = (uint64_t)I * (uint64_t)(D >> 4u);
                const NSUInteger ffn_tgs = (NSUInteger)((ffn_nblks + 255ull) / 256ull);
                const size_t o_bytes = (size_t)bplan.o_proj_mat_bytes;
                const uint64_t o_nblks = (uint64_t)D * (uint64_t)(Qdim >> 4u);
                const NSUInteger o_tgs = (NSUInteger)((o_nblks + 255ull) / 256ull);
                const uint64_t qkvg_rows = 2ull * (uint64_t)Qdim + 2ull * (uint64_t)KVdim;
                const size_t qkvg_bytes = (size_t)bplan.qkvg_mat_bytes;
                const uint64_t qkvg_nblks = qkvg_rows * (uint64_t)(D >> 4u);
                const NSUInteger qkvg_tgs = (NSUInteger)((qkvg_nblks + 255ull) / 256ull);
                bool ok = true;
                std::string fail_reason;
                auto clear_all_bf16 = [&]() {
                    for (auto& lw : impl_->layers) {
                        lw.mlp_gate_bf16 = nil;
                        lw.mlp_up_bf16 = nil;
                        lw.mlp_down_bf16 = nil;
                        lw.qkvg_bf16 = nil;
                        lw.o_proj_bf16 = nil;
                    }
                };
                for (int l0 = 0; l0 < cfg.num_hidden_layers && ok; l0 += 4) {
                    const int l1 = std::min(cfg.num_hidden_layers, l0 + 4);
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                        if (!cb || !enc) {
                            ok = false;
                            fail_reason = "dequant_command_buffer_failed";
                            break;
                        }
                        auto enc_mat = [&](const MetalNvfp4Weight& w, id<MTLBuffer> __strong& dst,
                                           size_t nb, NSUInteger tgs_m) -> bool {
                            dst = [impl_->dev newBufferWithLength:nb options:MTLResourceStorageModePrivate];
                            if (!dst) {
                                fail_reason = "allocation_failed";
                                return false;
                            }
                            MgNvfp4GemvParams gp{1u, w.N, w.K, w.gscale};
                            [enc setComputePipelineState:(w.is_int4 ? impl_->int4_psos.p_dequant_bf16 : impl_->p_dequant_bf16)];
                            [enc setBuffer:w.fp4 offset:0 atIndex:0];
                            [enc setBuffer:w.sc offset:0 atIndex:1];
                            [enc setBuffer:dst offset:0 atIndex:2];
                            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(tgs_m, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            return true;
                        };
                        auto enc_qkvg_res = [&](MetalLayerWeights& lw) -> bool {
                            lw.qkvg_bf16 = [impl_->dev newBufferWithLength:qkvg_bytes options:MTLResourceStorageModePrivate];
                            if (!lw.qkvg_bf16) {
                                fail_reason = "allocation_failed";
                                return false;
                            }
                            id<MTLComputePipelineState> dq_qkvg = lw.q_proj.is_int4
                                ? impl_->int4_psos.p_dequant_qkvg : impl_->p_dequant_qkvg;
                            if (!dq_qkvg) {
                                fail_reason = "missing_dequant_qkvg_pso";
                                return false;
                            }
                            MgBf16QkvgParams qp{
                                1u, D, Qdim, KVdim, KVdim, Qdim, 0u, 0u,
                                lw.q_proj.gscale, lw.k_proj.gscale, lw.v_proj.gscale, lw.gate_proj.gscale
                            };
                            [enc setComputePipelineState:dq_qkvg];
                            [enc setBuffer:lw.q_proj.fp4 offset:0 atIndex:0];
                            [enc setBuffer:lw.q_proj.sc offset:0 atIndex:1];
                            [enc setBuffer:lw.k_proj.fp4 offset:0 atIndex:2];
                            [enc setBuffer:lw.k_proj.sc offset:0 atIndex:3];
                            [enc setBuffer:lw.v_proj.fp4 offset:0 atIndex:4];
                            [enc setBuffer:lw.v_proj.sc offset:0 atIndex:5];
                            [enc setBuffer:lw.gate_proj.fp4 offset:0 atIndex:6];
                            [enc setBuffer:lw.gate_proj.sc offset:0 atIndex:7];
                            [enc setBuffer:lw.qkvg_bf16 offset:0 atIndex:8];
                            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
                            [enc dispatchThreadgroups:MTLSizeMake(qkvg_tgs, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            return true;
                        };
                        for (int l = l0; l < l1 && ok; ++l) {
                            auto& lw = impl_->layers[(size_t)l];
                            if (!enc_mat(lw.mlp_gate_proj, lw.mlp_gate_bf16, ffn_bytes, ffn_tgs) ||
                                !enc_mat(lw.mlp_up_proj, lw.mlp_up_bf16, ffn_bytes, ffn_tgs) ||
                                !enc_mat(lw.mlp_down_proj, lw.mlp_down_bf16, ffn_bytes, ffn_tgs)) {
                                ok = false;
                            } else if (want_attn_bf16 &&
                                       (!enc_qkvg_res(lw) ||
                                        !enc_mat(lw.o_proj, lw.o_proj_bf16, o_bytes, o_tgs))) {
                                ok = false;
                            }
                        }
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (ok && (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil)) {
                            ok = false;
                            fail_reason = cb.error
                                ? std::string("dequant_cb_error:") + cb.error.localizedDescription.UTF8String
                                : "dequant_cb_failed";
                        }
                    }
                }
                if (ok) {
                    impl_->resident_bf16_active = true;
                    impl_->resident_bf16_effective = want_attn_bf16
                        ? MgResidentBf16Mode::AllLinear : MgResidentBf16Mode::Ffn;
                    impl_->resident_bf16_bytes = bplan.total_bf16_bytes;
                    impl_->load_dequant_calls = (want_attn_bf16 ? 5u : 3u) * (uint32_t)cfg.num_hidden_layers;
                    if (want_attn_bf16) {
                        impl_->resident_bf16_reason = "active_all_linear";
                    } else if (downgraded_to_ffn) {
                        impl_->resident_bf16_reason = "all_linear_to_ffn_budget";
                        impl_->last_fallback_reason = impl_->resident_bf16_reason;
                    } else {
                        impl_->resident_bf16_reason = "active_ffn";
                    }
                    fprintf(stderr,
                            "[warpgrid] MuseGlimmer resident BF16 %s active: %u matrices (%.2f GiB), load_dequant_calls=%u\n",
                            mg_resident_bf16_mode_name(impl_->resident_bf16_effective),
                            impl_->load_dequant_calls,
                            (double)impl_->resident_bf16_bytes / (1024.0 * 1024.0 * 1024.0),
                            impl_->load_dequant_calls);
                } else {
                    clear_all_bf16();
                    impl_->resident_bf16_effective = MgResidentBf16Mode::Off;
                    impl_->resident_bf16_active = false;
                    impl_->resident_bf16_bytes = 0u;
                    impl_->load_dequant_calls = 0u;
                    impl_->resident_bf16_reason = fail_reason.empty() ? "allocation_failed" : fail_reason;
                    impl_->last_fallback_reason = impl_->resident_bf16_reason;
                    fprintf(stderr,
                            "[warpgrid] Warning: WARPGRID_MG_RESIDENT_BF16 allocation/dequant failed (%s); released partial buffers and falling back to on-the-fly dequant\n",
                            impl_->resident_bf16_reason.c_str());
                }
            }
        }
    }

    {
        const int min_blocks = num_kv_blocks;
        num_snapshots = 0;
        if (impl_->prefix_snaps_mode != 0) {
            const size_t swa_slice_bytes = (size_t)impl_->swa_snapshot.stored * KVdim * 2u;
            const size_t swa_snap_bytes = impl_->swa_layer_ids.size() * 2u * swa_slice_bytes;
            const size_t df2_kv_slice_bytes = impl_->df2_loaded
                ? (size_t)impl_->df2_snapshot.stored * (size_t)(impl_->df2_kv_heads * impl_->df2_head_dim) * 2u
                : 0u;
            const size_t df2_snap_bytes = impl_->df2_loaded
                ? (size_t)impl_->df2_num_layers * 2u * df2_kv_slice_bytes
                : 0u;
            const size_t one_snap_bytes = swa_snap_bytes + df2_snap_bytes;
            const size_t blk_kv_bytes = (size_t)kKvBlockSize * (size_t)KVdim * 2u;
            const size_t one_block_bytes = impl_->full_layer_ids.size() * 2u * blk_kv_bytes;

            const size_t rec_ws = (size_t)[impl_->dev recommendedMaxWorkingSetSize];
            const size_t est_base = impl_->weight_bytes_total + impl_->kv_bytes_total +
                                    (size_t)impl_->resident_bf16_bytes + (size_t)impl_->prepack_bytes;
            const size_t cur_alloc = (size_t)[impl_->dev currentAllocatedSize];
            const size_t base_used = std::max(cur_alloc, est_base);
            const size_t safety_reserve = 2ULL << 30;
            const size_t free_ws = (rec_ws > base_used + safety_reserve)
                ? (rec_ws - base_used - safety_reserve) : 0u;

            int req_snaps = 0;
            int chosen_blocks = min_blocks;
            const int desired_blocks = int(std::min<int64_t>(INT32_MAX,
                std::max<int64_t>(int64_t(max_slots) + 4, 8) * blocks_per_seq));
            if (impl_->prefix_snaps_mode < 0) {
                if (enable_prefix_snapshots) {
                    const size_t prefix_budget = free_ws / 2u;
                    const size_t min_pool_bytes = (size_t)min_blocks * one_block_bytes;
                    if (prefix_budget >= min_pool_bytes + one_snap_bytes) {
                        const size_t snap_budget = (prefix_budget - min_pool_bytes) / 2u;
                        req_snaps = (one_snap_bytes > 0)
                            ? (int)std::min<size_t>((size_t)Impl::kAutoPrefixSnapshots,
                                                    std::max<size_t>(1u, snap_budget / one_snap_bytes))
                            : Impl::kAutoPrefixSnapshots;
                        if ((size_t)req_snaps * one_snap_bytes + min_pool_bytes > prefix_budget) {
                            req_snaps = (one_snap_bytes > 0)
                                ? (int)((prefix_budget - min_pool_bytes) / one_snap_bytes) : 0;
                        }
                        if (req_snaps > 0) {
                            const size_t rem_pool = std::min<size_t>(
                                12ULL << 30, prefix_budget - (size_t)req_snaps * one_snap_bytes);
                            const int cap_blocks = (one_block_bytes > 0)
                                ? (int)(rem_pool / one_block_bytes) : desired_blocks;
                            chosen_blocks = std::max(min_blocks, std::min(desired_blocks, cap_blocks));
                        }
                    }
                }
            } else {
                req_snaps = impl_->prefix_snaps_mode;
                const size_t snap_total = (size_t)req_snaps * one_snap_bytes;
                const size_t rem_ws = (free_ws > snap_total)
                    ? std::min<size_t>(12ULL << 30, (free_ws - snap_total) / 2u) : 0u;
                const int cap_blocks = (one_block_bytes > 0 && rem_ws > 0)
                    ? (int)(rem_ws / one_block_bytes) : min_blocks;
                chosen_blocks = std::max(min_blocks, std::min(desired_blocks, cap_blocks));
            }

            if (req_snaps > 0) {
                const size_t prev_kv_bytes = impl_->kv_bytes_total;
                try {
                    num_snapshots = req_snaps;
                    num_kv_blocks = chosen_blocks;
                    size_t prefix_bytes = 0;
                    const size_t n_full = impl_->full_layer_ids.size();
                    impl_->kv_pool_k.resize(n_full);
                    impl_->kv_pool_v.resize(n_full);
                    const size_t pool_layer_bytes = (size_t)num_kv_blocks * blk_kv_bytes;
                    for (size_t fi = 0; fi < n_full; ++fi) {
                        impl_->kv_pool_k[fi] = impl_->alloc_private(pool_layer_bytes);
                        impl_->kv_pool_v[fi] = impl_->alloc_private(pool_layer_bytes);
                        prefix_bytes += pool_layer_bytes * 2u;
                    }
                    const size_t n_swa = impl_->swa_layer_ids.size();
                    impl_->snapshots.resize((size_t)num_snapshots);
                    for (int s = 0; s < num_snapshots; ++s) {
                        auto& sn = impl_->snapshots[(size_t)s];
                        sn.pos = 0;
                        sn.valid = false;
                        sn.df2_valid = false;
                        sn.swa_k.resize(n_swa);
                        sn.swa_v.resize(n_swa);
                        for (size_t si = 0; si < n_swa; ++si) {
                            sn.swa_k[si] = impl_->alloc_private(swa_slice_bytes);
                            sn.swa_v[si] = impl_->alloc_private(swa_slice_bytes);
                            prefix_bytes += swa_slice_bytes * 2u;
                        }
                        if (impl_->df2_loaded) {
                            sn.df2_k.resize((size_t)impl_->df2_num_layers);
                            sn.df2_v.resize((size_t)impl_->df2_num_layers);
                            for (int l = 0; l < impl_->df2_num_layers; ++l) {
                                sn.df2_k[(size_t)l] = impl_->alloc_private(df2_kv_slice_bytes);
                                sn.df2_v[(size_t)l] = impl_->alloc_private(df2_kv_slice_bytes);
                                prefix_bytes += df2_kv_slice_bytes * 2u;
                            }
                        }
                    }
                    impl_->kv_bytes_total += prefix_bytes;
                    if (impl_->snapshot_window) {
                        fprintf(stderr, "[mg-snapshot] rows=window swa=%u/%u df2=%u/%u per_boundary_bytes=%zu\n",
                                impl_->swa_snapshot.stored, impl_->swa_snapshot.capacity,
                                impl_->df2_snapshot.stored, impl_->df2_snapshot.capacity, one_snap_bytes);
                    }
                    fprintf(stderr,
                            "[warpgrid] MuseGlimmer RadixPrefixCache: snapshots=%d, kv_blocks=%d (%zu tok, %.2f GiB)\n",
                            num_snapshots, num_kv_blocks, size_t(num_kv_blocks) * kKvBlockSize,
                            (double)prefix_bytes / (1024.0 * 1024.0 * 1024.0));
                } catch (const std::exception& e) {
                    if (impl_->prefix_snaps_mode < 0) {
                        impl_->kv_pool_k.clear();
                        impl_->kv_pool_v.clear();
                        impl_->snapshots.clear();
                        impl_->kv_bytes_total = prev_kv_bytes;
                        num_snapshots = 0;
                        num_kv_blocks = min_blocks;
                        fprintf(stderr,
                                "[warpgrid] Warning: MuseGlimmer RadixPrefixCache auto-allocation failed (%s); falling back to prefix_snaps=off\n",
                                e.what());
                    } else {
                        throw;
                    }
                }
            }
        }
    }

    impl_->configure_eight_row(std::getenv("WARPGRID_MG_EIGHT_ROW"), cfg, max_slots, draft_k);
    impl_->configure_mlp_panels(cfg, max_slots);
    impl_->configure_canonical_gqa(std::getenv("WARPGRID_MG_CANONICAL_GQA"), cfg, max_slots, draft_k);
    impl_->wait_count = 0;
    impl_->gpu_cb_ms = 0.0;
    impl_->model_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr,
            "[warpgrid] MuseGlimmer Metal %s loaded on %s: %d layers (%d sliding/%d full), D=%u, I=%u, "
            "weights=%.2f GiB, KV=%.2f GiB (%d slots, max_seq=%d), resident_bf16=%.2f GiB, load=%.2fs\n",
            impl_->metal4_lib ? "4.0" : "3.1",
            impl_->gpu_name.c_str(), cfg.num_hidden_layers, cfg.num_sliding_layers(), cfg.num_full_layers(),
            D, I, (double)impl_->weight_bytes_total / (1024.0 * 1024.0 * 1024.0),
            (double)impl_->kv_bytes_total / (1024.0 * 1024.0 * 1024.0),
            max_slots, max_seq_len,
            (double)impl_->resident_bf16_bytes / (1024.0 * 1024.0 * 1024.0),
            impl_->model_load_s);
}

size_t MuseGlimmerModel::kv_bytes_allocated() const {
    return impl_->kv_bytes_total;
}

bool MuseGlimmerModel::prefers_fixed_spec_k() const {
    return impl_->prefers_fixed_spec_k;
}

void MuseGlimmerModel::fill_runtime_profile(RuntimeProfile& p) const {
    p.kv_format = "BF16";
    p.kv_compression_ratio = 1.0;
    p.kv_bytes_per_token = (double)cfg.num_full_layers() * (double)cfg.num_key_value_heads *
                           (double)cfg.head_dim * 2.0 * 2.0;
    p.kv_total_mib = (double)impl_->kv_bytes_total / (1024.0 * 1024.0);
    // Keep the status label consistent with the benchmark's loaded weights.
    p.weight_format = impl_->quant_format_name();
    for (char& c : p.weight_format) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    p.model_load_s = impl_->model_load_s;
    p.gpu_name = impl_->gpu_name;
    p.vram_total_mib = impl_->vram_total_mib;
    p.unified_memory = true;
    p.prefix_snapshots = num_snapshots;
}

void MuseGlimmerModel::begin_bench_trial(bool count_dispatches) {
    impl_->require_tree_idle();
    impl_->saved_trace_dispatch = impl_->trace_dispatch;
    impl_->bench_trial_active = true;
    impl_->reset_trace();
    impl_->trace_dispatch = count_dispatches;
    impl_->trace_printed = true;
}

void MuseGlimmerModel::mark_bench_decode_start() {
    impl_->require_tree_idle();
    impl_->in_decode_phase = true;
}

void MuseGlimmerModel::flush_pending_dspark_commit() {
    impl_->require_tree_idle();
    impl_->flush_pending_df2_commit();
}

MuseGlimmerModel::BenchDiagnostics MuseGlimmerModel::end_bench_trial() {
    impl_->require_tree_idle();
    impl_->flush_pending_df2_commit();
    BenchDiagnostics d;
    impl_->fill_diagnostics(d);
    if (impl_->bench_trial_active) {
        impl_->trace_dispatch = impl_->saved_trace_dispatch;
        impl_->bench_trial_active = false;
    }
    return d;
}

const float* MuseGlimmerModel::last_prefill_logits() const {
    impl_->require_tree_idle();
    return static_cast<const float*>(impl_->d_logits_f32.contents);
}

MuseGlimmerModel::BenchDiagnostics MuseGlimmerModel::startup_diagnostics() const {
    BenchDiagnostics d;
    impl_->fill_diagnostics(d);
    return d;
}

void MuseGlimmerModel::reset_cache(int slot_id) {
    impl_->require_tree_idle();
    if (slot_id < 0 || slot_id >= max_slots) return;
    impl_->flush_pending_df2_commit();
    impl_->slot_ngram_hist[(size_t)slot_id].clear();
    impl_->slot_ngram_gate[(size_t)slot_id] = NgramGateState{};
    impl_->slot_ngram_pre_verify_len[(size_t)slot_id] = 0;
    impl_->df2_precommitted_len[(size_t)slot_id] = 0;
    if ((size_t)slot_id < impl_->slot_prefilled_pos.size()) {
        impl_->slot_prefilled_pos[(size_t)slot_id] = 0;
        impl_->slot_saved_blocks[(size_t)slot_id] = 0;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        if (!cb || !bl) throw std::runtime_error("Metal cache reset blit unavailable");
        for (const auto& lw : impl_->layers) {
            const size_t slot_bytes = (size_t)lw.slot_stride * 2u;
            const size_t off = (size_t)slot_id * slot_bytes;
            [bl fillBuffer:lw.k_cache range:NSMakeRange(off, slot_bytes) value:0];
            [bl fillBuffer:lw.v_cache range:NSMakeRange(off, slot_bytes) value:0];
            impl_->blit_calls += 2u;
            impl_->blit_bytes += (uint64_t)slot_bytes * 2u;
        }
        if (impl_->df2_loaded) {
            const size_t dkv_bytes = (size_t)impl_->df2_kv_cap * (size_t)(impl_->df2_kv_heads * impl_->df2_head_dim) * 2u;
            const size_t doff = (size_t)slot_id * dkv_bytes;
            for (int l = 0; l < impl_->df2_num_layers; ++l) {
                [bl fillBuffer:impl_->df2_k_cache[(size_t)l] range:NSMakeRange(doff, dkv_bytes) value:0];
                [bl fillBuffer:impl_->df2_v_cache[(size_t)l] range:NSMakeRange(doff, dkv_bytes) value:0];
                impl_->blit_calls += 2u;
                impl_->blit_bytes += (uint64_t)dkv_bytes * 2u;
            }
        }
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        impl_->record_cb_completed(cb);
        mg_require_completed(cb, "Metal cache reset");
    }
}

bool MuseGlimmerModel::supports_native_nvfp4_tiled_prefill_reuse() const {
    // This signal never enables the INT4 short scopes or final-to-KV promotion.
    static_assert(Impl::kPrefillDeqMin <= kMgNvfp4ReuseMinRows &&
                  Impl::kPrefillMpp64Max < kMgNvfp4ReuseMinRows);
    const auto& p = *impl_;
    if (max_slots != 1 || num_snapshots || max_seq_len < kMgReuseChunk ||
        max_batch_tokens != kMgReuseChunk || profile_stages || spec_ngram ||
        !p.has_nvfp4_weights || p.has_int4_weights || !p.metal4_lib ||
        !mg_is_m3_ultra_gpu_name(p.gpu_name.c_str()) || p.opt_profile_effective != MgOptProfile::M3Ultra ||
        !p.nvfp4_fast_alu_enabled || !p.nvfp4_alu_v3_enabled || p.nvfp4_alu_v2_enabled ||
        p.prefill_gemm_mode == 0 || p.gqa_attn_mode != -1 || p.attn_split_kv_mode != -1 ||
        p.kv_only_prefill_mode != 3 || p.resident_bf16_active || p.w9_direct || p.w9_sg4 ||
        p.w9_flat || p.w10_tile != "off" || p.mlp_panels != MgMlpPanels::Off) return false;

    constexpr uint32_t d = 6656, inter = 19968, q = 4096, kv = 256;
    if (cfg.hidden_size != d || cfg.intermediate_size != inter || cfg.num_attention_heads != 32 ||
        cfg.num_key_value_heads != 2 || cfg.head_dim != 128 || cfg.sliding_window != kMgReuseChunk ||
        cfg.sliding_window_size != kMgReuseChunk || cfg.num_hidden_layers <= 0 ||
        p.layers.size() != size_t(cfg.num_hidden_layers)) return false;
    const auto ready = [](id<MTLComputePipelineState> ps, NSUInteger threads) {
        return ps && ps.threadExecutionWidth == 32 && ps.maxTotalThreadsPerThreadgroup >= threads;
    };
    if (!p.has_e5_bf16_qkvg(false) || !p.has_e5_bf16_swiglu_ep(false) ||
        !ready(p.p_qk_gqa, 32) || !ready(p.p_k_kv_write, 32) || !ready(p.p_attn_gqa_devq64, 256) ||
        !ready(p.p_bf16_gemm128_sg8, 256) || !ready(p.p_bf16_qkvg128_sg8, 256) ||
        !ready(p.p_bf16_swiglu_ep128_sg8, 256) || !ready(p.p_dequant_bf16, 256) ||
        !ready(p.p_dequant_qkvg, 256)) return false;
    const auto packed = [](const MetalNvfp4Weight& w, uint32_t n, uint32_t k) {
        // One E4M3 scale per 16 E2M1 values, plus the projection-wide scale.
        return !w.is_int4 && w.N == n && w.K == k && n && k && !(k & 15u) &&
               w.fp4.length >= size_t(n)*k/2 && w.sc.length >= size_t(n)*k/16 &&
               std::isfinite(w.gscale);
    };
    const auto sw_cap = uint32_t(cfg.sliding_kv_cap_for(max_seq_len, max_batch_tokens));
    for (const auto& l : p.layers) {
        const auto stride = uint64_t(l.kv_cap)*kv;
        if (l.kv_cap != (l.is_sliding ? sw_cap : uint32_t(max_seq_len)) || l.slot_stride != stride ||
            l.k_cache.length < stride*2 || l.v_cache.length < stride*2 ||
            !packed(l.q_proj,q,d) || !packed(l.k_proj,kv,d) || !packed(l.v_proj,kv,d) ||
            !packed(l.gate_proj,q,d) || !packed(l.o_proj,d,q) ||
            !packed(l.mlp_gate_proj,inter,d) || !packed(l.mlp_up_proj,inter,d) ||
            !packed(l.mlp_down_proj,d,inter)) return false;
        // Check real PSOs and grouped-Q capacity for both attention types.
        for (int rows : {kMgNvfp4ReuseMinRows, kMgReuseChunk}) {
            const auto plan = p.make_attn_plan(l, cfg, rows, kMgReuseChunk - rows,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, p.gqa_attn_mode);
            if (!mg_tiled_attention(plan)) return false;
        }
    }

    const auto taps = p.df2_target_layer_ids.size();
    if (draft_k != 7 || !df2.loaded || df2.window != kMgReuseChunk || !p.df2_loaded || p.df2_block <= draft_k ||
        p.gpu_df2_verify_mode != MgGpuDf2VerifyMode::Chained || !p.df2_fusion_enabled ||
        p.df2_window != kMgReuseChunk || p.df2_kv_cap < p.df2_window || p.df2_aux_stride < kMgReuseChunk ||
        p.df2_hidden != d || p.df2_head_dim != 128 || p.df2_kv_heads < 1 || p.df2_kv_heads > 32 ||
        !taps || taps > p.layers.size() || taps > UINT32_MAX/d || !packed(p.df2_fc,d,uint32_t(taps)*d) ||
        p.b_aux_taps.length < taps * size_t(p.df2_aux_stride) * d * 2 ||
        p.df2_ctx_cat.length < taps * size_t(kMgReuseChunk) * d * 2 ||
        p.df2_ctx_fc.length < size_t(kMgReuseChunk)*d*2 || p.df2_ctx_norm.length < size_t(kMgReuseChunk)*d*2 ||
        !ready(p.p_df2_concat_taps, 256) || !ready(p.p_df2_rmsnorm, 256) ||
        !ready(p.p_df2_k_rope_store_ring_kv, 64) || p.df2_num_layers <= 0 ||
        p.df2_layers.size() != size_t(p.df2_num_layers) || p.df2_k_cache.size() != p.df2_layers.size() ||
        p.df2_v_cache.size() != p.df2_layers.size()) return false;
    for (int id : p.df2_target_layer_ids) if (id < 1 || id > cfg.num_hidden_layers) return false;
    const uint32_t dk = uint32_t(p.df2_kv_heads)*128u;
    const auto ring = size_t(p.df2_kv_cap)*dk*2;
    if (p.df2_ctx_k.length < size_t(kMgReuseChunk)*dk*2 || p.df2_ctx_v.length < size_t(kMgReuseChunk)*dk*2)
        return false;
    for (size_t i=0; i<p.df2_layers.size(); ++i) {
        const auto& l = p.df2_layers[i];
        if (!packed(l.k_proj,dk,d) || !packed(l.v_proj,dk,d) ||
            p.df2_k_cache[i].length < ring || p.df2_v_cache[i].length < ring) return false;
    }
    return true;
}

bool MuseGlimmerModel::supports_tiled_prefill_reuse() const {
    static_assert(Impl::kPrefillDeqMin == kMgReuseMinRows &&
                  Impl::kPrefillMpp64Max + 1 == kMgReuseMinRows);
    const auto& p = *impl_;
    MgTiledReuseRoute route;
    route.profile = p.opt_profile_effective;
    route.m3_ultra = mg_is_m3_ultra_gpu_name(p.gpu_name.c_str());
    route.metal4 = p.metal4_lib;
    route.adaptive_bf16 = p.prefill_gemm_mode != 0 && p.has_e5_bf16_qkvg(true) &&
                          p.has_e5_bf16_swiglu_ep(true) && p.p_k_kv_write != nil;
    route.stock_prefill = !profile_stages && !spec_ngram && p.tiled_weights_ready(draft_k) &&
                          p.kv_only_prefill_mode == 3 && p.attn_split_kv_mode == -1 &&
                          !p.w9_direct && !p.w9_sg4 && !p.w9_flat && p.w10_tile == "off" &&
                          p.mlp_panels == MgMlpPanels::Off;
    const auto adaptive_int4 = [](const MetalNvfp4Weight& w) {
        return w.is_int4 && w.N && w.K && (w.K & 255u) == 0u;
    };
    route.target_int4 = p.int4_psos_ready && p.layers.size() == 52;
    route.unsplit_devq64 = true;
    for (const auto& layer : p.layers) {
        route.target_int4 &= adaptive_int4(layer.q_proj) && adaptive_int4(layer.k_proj) &&
            adaptive_int4(layer.v_proj) && adaptive_int4(layer.gate_proj) && adaptive_int4(layer.o_proj) &&
            adaptive_int4(layer.mlp_gate_proj) && adaptive_int4(layer.mlp_up_proj) && adaptive_int4(layer.mlp_down_proj);
        // Check actual PSOs, scratch and geometry at both ends of the route.
        // For T > 256 only the effective context threshold (2048) matters.
        for (int rows : {kMgReuseMinRows, kMgReuseChunk}) {
            const auto plan = p.make_attn_plan(layer, cfg, rows, kMgReuseChunk - rows,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, p.gqa_attn_mode);
            route.unsplit_devq64 &= mg_tiled_attention(plan);
        }
    }
    route.has_df2 = p.df2_loaded;
    if (route.has_df2) {
        // Context projection uses the same large-row GEMM. Draft-only fusion
        // is restricted to at most 16 rows and cannot intercept these commits.
        route.df2_same_tiles = p.df2_window == kMgReuseChunk && p.df2_aux_stride >= kMgReuseChunk &&
            p.df2_kv_cap >= kMgReuseChunk && p.b_aux_taps != nil && adaptive_int4(p.df2_fc) &&
            !p.df2_layers.empty() && p.df2_layers.size() == (size_t)p.df2_num_layers;
        for (const auto& layer : p.df2_layers)
            route.df2_same_tiles &= adaptive_int4(layer.k_proj) && adaptive_int4(layer.v_proj);
    }
    return mg_tiled_reuse_supported(cfg, route, max_batch_tokens, max_slots, num_snapshots);
}

bool MuseGlimmerModel::supports_short_tiled_prefill_reuse() const {
    if (!supports_tiled_prefill_reuse() || max_seq_len < kMgReuseChunk) return false;
    const auto& p = *impl_;
    // All physical rows are whole 128-row tiles. The projected weight formats,
    // dimensions, and original attention route must agree with a cold call.
    const auto ready = [](id<MTLComputePipelineState> ps, NSUInteger threads) {
        return ps && ps.threadExecutionWidth == 32 && ps.maxTotalThreadsPerThreadgroup >= threads;
    };
    if (!ready(p.p_qk_gqa, 32) || !ready(p.p_k_kv_write, 32) || !ready(p.p_attn_gqa_devq64, 256) ||
        !ready(p.p_bf16_gemm128_sg8, 256) || !ready(p.p_bf16_swiglu_ep128_sg8, 256) ||
        !ready(p.p_bf16_qkvg128_sg8, 256) || !ready(p.int4_psos.p_dequant_bf16, 256) ||
        !ready(p.int4_psos.p_dequant_qkvg, 256) ||
        (p.int4_psos.p_dequant_flat && !ready(p.int4_psos.p_dequant_flat, 256))) return false;
    const auto packed = [](const MetalNvfp4Weight& w, uint32_t n, uint32_t k) {
        return w.is_int4 && w.N == n && w.K == k && n && k && !(k & 255u) &&
               w.fp4.length >= size_t(n)*k/2 && w.sc.length >= size_t(n)*k/64;
    };
    constexpr uint32_t d = 6656, i = 19968, q = 4096, kv = 256;
    const auto sw_cap = uint32_t(cfg.sliding_kv_cap_for(max_seq_len, max_batch_tokens));
    for (const auto& l : p.layers) {
        const auto stride = uint64_t(l.kv_cap)*kv;
        if (l.kv_cap != (l.is_sliding ? sw_cap : uint32_t(max_seq_len)) || l.slot_stride != stride ||
            l.k_cache.length < stride*2 || l.v_cache.length < stride*2 ||
            !packed(l.q_proj,q,d) || !packed(l.k_proj,kv,d) || !packed(l.v_proj,kv,d) ||
            !packed(l.gate_proj,q,d) || !packed(l.o_proj,d,q) ||
            !packed(l.mlp_gate_proj,i,d) || !packed(l.mlp_up_proj,i,d) ||
            !packed(l.mlp_down_proj,d,i)) return false;
    }
    if (!p.df2_loaded) return true;
    const auto taps = p.df2_target_layer_ids.size();
    if (!taps || taps > p.layers.size() || p.df2_hidden != d || p.df2_head_dim != 128 ||
        p.df2_kv_heads <= 0 || p.df2_kv_heads > 32 || !packed(p.df2_fc,d,uint32_t(taps)*d) ||
        !p.p_df2_concat_taps || !p.p_df2_rmsnorm ||
        p.b_aux_taps.length < taps * size_t(p.df2_aux_stride) * d * 2) return false;
    const uint32_t dk = uint32_t(p.df2_kv_heads)*128u;
    for (int id : p.df2_target_layer_ids) if (id < 1 || id > int(p.layers.size())) return false;
    for (const auto& l : p.df2_layers)
        if (!packed(l.k_proj,dk,d) || !packed(l.v_proj,dk,d)) return false;
    return true;
}

bool MuseGlimmerModel::supports_fine_tiled_append() const {
    const auto& p = *impl_;
    return p.resident_bf16_mode == MgResidentBf16Mode::Off &&
           p.prepack_eff == MgPrepackMode::Off && !p.prefill_layers_per_command &&
           !p.int4_psos.p_dequant_flat && p.gqa_attn_mode == -1 && !p.gqa_balanced_split_enabled &&
           (!p.df2_loaded || draft_k == 7) && supports_short_final_tiled_prefill_reuse();
}

MuseGlimmerModel::ShortTiledPrefillScope
MuseGlimmerModel::fine_tiled_append_scope(int base, int previous, int pos, int rows, int slot, int prompt_end) {
    impl_->require_tree_idle();
    if (impl_->short_tile.rows) throw std::logic_error("nested MuseGlimmer short tile");
    if (slot || prompt_end > max_seq_len ||
        !mg_fine_append_resume(base, previous, pos, pos, rows, prompt_end))
        throw std::invalid_argument("invalid MuseGlimmer fine append");
    if (!supports_fine_tiled_append())
        throw std::logic_error("unsupported MuseGlimmer fine append");
    if (impl_->trace_dispatch)
        fprintf(stderr, "[mg-fine-append] previous=%d pos=%d rows=%d\n", previous, pos, rows);
    impl_->short_tile = {pos, rows, uint32_t(prompt_end - base)};
    return ShortTiledPrefillScope(this);
}

bool MuseGlimmerModel::supports_branch_tiles() const {
    // Use the same dynamic INT4, fixed geometry and chained K7 checks without
    // enabling fine edits. Both physical rings must have their full slack.
    const auto& p = *impl_;
    return supports_fine_tiled_edit() && p.resident_bf16_effective == MgResidentBf16Mode::Off &&
           !p.resident_bf16_active && !p.resident_bf16_bytes && !p.load_dequant_calls &&
           inplace_prefix_max_truncate() == MuseGlimmerConfig::kDefaultSwaSlack &&
           cfg.sliding_kv_cap_for(max_seq_len, max_batch_tokens) == p.df2_kv_cap;
}

int MuseGlimmerModel::branch_tile_hit(int base, int previous, int end, int matched) const {
    const int hit = mg_branch_tile_hit(base, previous, end, matched, max_seq_len);
    if (!hit) return 0;
    // Check both original cold plans before accepting any truncation.
    const auto& p = *impl_;
    for (const auto& l : p.layers) {
        for (int count : {previous - base, end - base}) {
            const auto plan = p.make_attn_plan(l, cfg, count, base, cfg.num_attention_heads,
                                               cfg.num_key_value_heads, cfg.head_dim, p.gqa_attn_mode);
            if (!mg_tiled_attention(plan)) return 0;
        }
    }
    return hit;
}

bool MuseGlimmerModel::supports_fine_tiled_edit() const {
    const auto& p = *impl_;
    return max_seq_len >= 2 * kMgReuseChunk && draft_k == 7 && df2.loaded && p.df2_loaded &&
           df2.window == kMgReuseChunk && p.df2_block > draft_k && p.df2_fusion_enabled &&
           p.df2_kv_cap == MuseGlimmerConfig::dflash2_kv_cap_for(kMgReuseChunk) &&
           p.p_df2_k_rope_store_ring_kv && p.gpu_df2_verify_mode == MgGpuDf2VerifyMode::Chained &&
           supports_fine_tiled_append();
}

MuseGlimmerModel::ShortTiledPrefillScope
MuseGlimmerModel::fine_tiled_edit_scope(int base, int previous, int lcp, int pos, int rows,
                                       int slot, int prompt_end) {
    impl_->require_tree_idle();
    if (impl_->short_tile.rows) throw std::logic_error("nested MuseGlimmer short tile");
    if (slot || prompt_end > max_seq_len ||
        !mg_fine_edit_resume(base, previous, lcp, pos, pos, rows, prompt_end))
        throw std::invalid_argument("invalid MuseGlimmer fine edit");
    if (!supports_fine_tiled_edit())
        throw std::logic_error("unsupported MuseGlimmer fine edit");
    if (impl_->trace_dispatch)
        fprintf(stderr, "[mg-fine-edit] base=%d end=%d lcp=%d pos=%d rows=%d\n",
                base, prompt_end, lcp, pos, rows);
    impl_->short_tile = {pos, rows, kMgReuseChunk};
    impl_->short_tile.fine_edit = true;
    return ShortTiledPrefillScope(this);
}

bool MuseGlimmerModel::supports_first_tiled_append(int alignment) const {
    const auto& p = *impl_;
    // Keep legacy first prompts independent of any resident append support.
    if ((alignment != 128 && alignment != 32) || p.resident_bf16_mode != MgResidentBf16Mode::Off ||
        p.resident_bf16_effective != MgResidentBf16Mode::Off || p.resident_bf16_active ||
        p.resident_bf16_bytes || p.load_dequant_calls || !supports_fine_tiled_append()) return false;
    const auto ready = [](id<MTLComputePipelineState> ps, NSUInteger threads) {
        return ps && ps.threadExecutionWidth == 32 && ps.maxTotalThreadsPerThreadgroup >= threads;
    };
    // The later-chunk capability checks the common adaptive INT4 and DF2
    // prerequisites. First prompts also need the plain QK and legacy PSOs.
    if (!ready(p.p_qk, 32) || !ready(p.p_attn_p, 256)) return false;
    for (const auto& l : p.layers)
        for (int count : {kMgReuseMinRows, kMgReuseChunk - 1})
            if (!mg_first_append_attention(p.make_attn_plan(l, cfg, count, 0, cfg.num_attention_heads,
                    cfg.num_key_value_heads, cfg.head_dim, p.gqa_attn_mode), count)) return false;
    return true;
}

MuseGlimmerModel::ShortTiledPrefillScope
MuseGlimmerModel::first_tiled_append_scope(int base, int previous, int pos, int rows, int slot,
                                          int prompt_end, int alignment) {
    impl_->require_tree_idle();
    auto& p = *impl_;
    if (p.short_tile.rows) throw std::logic_error("nested MuseGlimmer short tile");
    if (slot || prompt_end > max_seq_len ||
        !mg_first_append_resume(base, previous, pos, pos, rows, prompt_end, alignment))
        throw std::invalid_argument("invalid MuseGlimmer first append");
    if (!supports_first_tiled_append(alignment))
        throw std::logic_error("unsupported MuseGlimmer first append");
    for (const auto& l : p.layers) {
        for (int count : {previous, prompt_end}) {
            const auto plan = p.make_attn_plan(l, cfg, count, 0, cfg.num_attention_heads,
                                               cfg.num_key_value_heads, cfg.head_dim, p.gqa_attn_mode);
            if (!mg_first_append_attention(plan, count))
                throw std::logic_error("mismatched MuseGlimmer first attention plan");
        }
    }
    if (p.trace_dispatch)
        fprintf(stderr, "[mg-first-append] align=%d previous=%d pos=%d rows=%d cold=%d\n",
                alignment, previous, pos, rows, prompt_end);
    p.short_tile = {pos, rows, uint32_t(prompt_end)};
    p.short_tile.first_append = true;
    return ShortTiledPrefillScope(this);
}

bool MuseGlimmerModel::supports_direct_tiled_append(int panel) const {
    static_assert(Impl::kPrefillMpp32Max == 256 && Impl::kPrefillMpp64Max == 384 &&
                  Impl::kPrefillMpp32SplitkMax == 64);
    // Reuse the stock model, quantization, KV and DF2 checks. This capability
    // does not depend on whether fine BF16 append is enabled in the server.
    if ((panel != 32 && panel != 64) || !supports_fine_tiled_append()) return false;
    const auto& p = *impl_;
    const auto& bank = p.int4_psos;
    const auto ready = [](id<MTLComputePipelineState> ps, NSUInteger threads) {
        return ps && ps.threadExecutionWidth == 32 && ps.maxTotalThreadsPerThreadgroup >= threads;
    };
    if (panel == 32)
        return ready(bank.p_qkvg32, 128) && ready(bank.p_gate_up32, 128) && ready(bank.p_gemm32, 128) &&
               ready(p.p_attn_gqa_reduce, 128) && p.attn_scratch_records_per_head(32) >= 4u * 256u;
    return ready(bank.p_qkvg64, 256) && ready(bank.p_gate_up64, 256) && ready(bank.p_gemm64, 256);
}

MuseGlimmerModel::ShortTiledPrefillScope
MuseGlimmerModel::direct_tiled_append_scope(int base, int previous, int pos, int rows, int slot,
                                           int prompt_end, int panel) {
    impl_->require_tree_idle();
    auto& p = *impl_;
    if (p.short_tile.rows) throw std::logic_error("nested MuseGlimmer short tile");
    if (slot || prompt_end > max_seq_len || (panel != 32 && panel != 64) ||
        mg_direct_append_resume(base, previous, pos, pos, rows, prompt_end, panel == 32, panel == 64) != panel)
        throw std::invalid_argument("invalid MuseGlimmer direct append");
    if (!supports_direct_tiled_append(panel))
        throw std::logic_error("unsupported MuseGlimmer direct append");
    // Check the actual loaded PSOs, query capacity and split scratch for
    // each of the two complete calls before encoding the first resumed row.
    for (const auto& l : p.layers) {
        for (int count : {previous - base, prompt_end - base}) {
            const auto plan = p.make_attn_plan(l, cfg, count, base, cfg.num_attention_heads,
                                               cfg.num_key_value_heads, cfg.head_dim, p.gqa_attn_mode);
            if (!mg_direct_append_attention(plan, panel))
                throw std::logic_error("mismatched MuseGlimmer direct attention plan");
        }
    }
    if (p.trace_dispatch)
        fprintf(stderr, "[mg-direct-append] panel=%d previous=%d pos=%d rows=%d splits=%d\n",
                panel, previous, pos, rows, panel == 32 ? 4 : 1);
    p.short_tile = {pos, rows, uint32_t(prompt_end - base)};
    p.short_tile.direct_panel = panel;
    return ShortTiledPrefillScope(this);
}

bool MuseGlimmerModel::supports_short_final_tiled_prefill_reuse() const {
    if (max_seq_len < kMgReuseChunk + kMgReuseMinRows + kMgReuseTile ||
        !supports_short_tiled_prefill_reuse()) return false;
    const auto& p = *impl_;
    // The existing full-chunk scope needs only 128-row PSOs. A reused final
    // call can also end with a separate 32- or 64-row projection panel.
    const auto ready = [](id<MTLComputePipelineState> ps, NSUInteger threads) {
        return ps && ps.threadExecutionWidth == 32 && ps.maxTotalThreadsPerThreadgroup >= threads;
    };
    return ready(p.p_bf16_gemm32_sg4, 128) && ready(p.p_bf16_gemm64_sg8, 256) &&
           ready(p.p_bf16_qkvg32_sg4, 128) && ready(p.p_bf16_qkvg64_sg8, 256) &&
           ready(p.p_bf16_swiglu_ep32_sg4, 128) && ready(p.p_bf16_swiglu_ep64_sg8, 256);
}

void MuseGlimmerModel::ShortTiledPrefillScope::release() noexcept {
    if (model_) model_->impl_->short_tile = {};
    model_ = nullptr;
}
MuseGlimmerModel::ShortTiledPrefillScope::~ShortTiledPrefillScope() noexcept { release(); }
MuseGlimmerModel::ShortTiledPrefillScope::ShortTiledPrefillScope(ShortTiledPrefillScope&& from) noexcept
    : model_(from.model_) { from.model_ = nullptr; }
MuseGlimmerModel::ShortTiledPrefillScope&
MuseGlimmerModel::ShortTiledPrefillScope::operator=(ShortTiledPrefillScope&& from) noexcept {
    if (this != &from) {
        release();
        model_ = from.model_;
        from.model_ = nullptr;
    }
    return *this;
}

MuseGlimmerModel::ShortTiledPrefillScope
MuseGlimmerModel::short_tiled_prefill_scope(int base, int pos, int rows, int slot) {
    impl_->require_tree_idle();
    if (impl_->short_tile.rows) throw std::logic_error("nested MuseGlimmer short tile");
    if (slot || base < 0 || base % kMgReuseChunk || max_seq_len < kMgReuseChunk ||
        base > max_seq_len - kMgReuseChunk || rows <= 0 || rows >= kMgReuseMinRows ||
        rows % kMgReuseTile || pos != base + kMgReuseChunk - rows)
        throw std::invalid_argument("invalid MuseGlimmer short tile");
    if (!supports_short_tiled_prefill_reuse())
        throw std::logic_error("unsupported MuseGlimmer short tile");
    impl_->short_tile = {pos,rows,kMgReuseChunk};
    return ShortTiledPrefillScope(this);
}

MuseGlimmerModel::ShortTiledPrefillScope
MuseGlimmerModel::short_final_tiled_prefill_scope(int base, int pos, int rows, int slot, int prompt_end) {
    impl_->require_tree_idle();
    if (impl_->short_tile.rows) throw std::logic_error("nested MuseGlimmer short tile");
    static_assert(Impl::kPrefillMpp32Min == kMgReuseMinPartialRows);
    // A later chunk starts at or beyond the DevQ64 threshold. Skipping
    // complete tiles keeps both the MPP tail and the last query group.
    if (slot || base < kMgReuseChunk || base % kMgReuseChunk ||
        pos <= base || pos % kMgReuseTile || rows < kMgReuseMinPartialRows || rows >= kMgReuseMinRows ||
        prompt_end <= pos || prompt_end > max_seq_len || prompt_end - pos != rows ||
        prompt_end - base < kMgReuseMinRows + kMgReuseTile || prompt_end - base >= kMgReuseChunk)
        throw std::invalid_argument("invalid MuseGlimmer short final tile");
    if (!supports_short_final_tiled_prefill_reuse())
        throw std::logic_error("unsupported MuseGlimmer short final tile");
    impl_->short_tile = {pos,rows,uint32_t(prompt_end - base)};
    return ShortTiledPrefillScope(this);
}

int MuseGlimmerModel::dspark_kv_cap() const {
    return impl_->df2_loaded ? impl_->df2_kv_cap : 0;
}

void MuseGlimmerModel::set_inflight_hook(std::function<void()> fn) {
    impl_->require_tree_idle();
    impl_->inflight_hook = std::move(fn);
}

void MuseGlimmerModel::set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) {
    impl_->require_tree_idle();
    if (slot_id < 0 || slot_id >= max_slots) return;
    if ((size_t)slot_id >= impl_->slot_block_table.size()) return;
    if (blocks && num_blocks > 0) {
        impl_->slot_block_table[(size_t)slot_id].assign(blocks, blocks + num_blocks);
    } else {
        impl_->slot_block_table[(size_t)slot_id].clear();
    }
}

bool MuseGlimmerModel::save_boundary_snapshot(int slot_id, int snap_id, bool include_df2) {
    impl_->require_tree_idle();
    if (num_snapshots <= 0 || (!impl_->full_layer_ids.empty() && impl_->kv_pool_k.empty())) return false;
    if (slot_id < 0 || slot_id >= max_slots || snap_id < 0 || snap_id >= num_snapshots) return false;
    if ((size_t)snap_id >= impl_->snapshots.size() || (size_t)slot_id >= impl_->slot_block_table.size()) return false;
    impl_->flush_pending_df2_commit();

    auto& sn = impl_->snapshots[(size_t)snap_id];
    sn.valid = false;
    sn.df2_valid = false;
    sn.pos = 0;

    const auto& blk_tbl = impl_->slot_block_table[(size_t)slot_id];
    const int prefilled = impl_->slot_prefilled_pos[(size_t)slot_id];
    if (prefilled <= 0 || (prefilled % kKvBlockSize) != 0) return false;
    const int n_blocks = prefilled / kKvBlockSize;
    if (!impl_->full_layer_ids.empty() && (int)blk_tbl.size() < n_blocks) return false;

    const size_t KVdim = (size_t)(cfg.num_key_value_heads * cfg.head_dim);
    const size_t blk_kv_bytes = (size_t)kKvBlockSize * KVdim * 2u;
    const size_t n_full = impl_->full_layer_ids.size();
    const size_t n_swa = impl_->swa_layer_ids.size();
    if (sn.swa_k.size() != n_swa || sn.swa_v.size() != n_swa) return false;
    const int start_blk = std::max(0, impl_->slot_saved_blocks[(size_t)slot_id]);

    if (n_full > 0) {
        for (int b = start_blk; b < n_blocks; ++b) {
            const int32_t phys = blk_tbl[(size_t)b];
            if (phys < 0 || phys >= num_kv_blocks) return false;
            for (size_t fi = 0; fi < n_full; ++fi) {
                const auto& lw = impl_->layers[(size_t)impl_->full_layer_ids[fi]];
                const size_t slot_bytes = (size_t)lw.slot_stride * 2u;
                const size_t slot_off = (size_t)slot_id * slot_bytes;
                const size_t blk_off = (size_t)b * blk_kv_bytes;
                const size_t pool_off = (size_t)phys * blk_kv_bytes;
                if (blk_off + blk_kv_bytes > slot_bytes ||
                    slot_off + blk_off + blk_kv_bytes > lw.k_cache.length ||
                    slot_off + blk_off + blk_kv_bytes > lw.v_cache.length ||
                    pool_off + blk_kv_bytes > impl_->kv_pool_k[fi].length ||
                    pool_off + blk_kv_bytes > impl_->kv_pool_v[fi].length) {
                    return false;
                }
            }
        }
    }
    for (size_t si = 0; si < n_swa; ++si) {
        const auto& lw = impl_->layers[(size_t)impl_->swa_layer_ids[si]];
        const size_t swa_bytes = (size_t)lw.slot_stride * 2u;
        const size_t slot_off = (size_t)slot_id * swa_bytes;
        const size_t saved_bytes = (size_t)impl_->swa_snapshot.stored * KVdim * 2u;
        if (!saved_bytes || lw.kv_cap != impl_->swa_snapshot.capacity ||
            lw.slot_stride != (uint64_t)lw.kv_cap * KVdim ||
            slot_off + swa_bytes > lw.k_cache.length || slot_off + swa_bytes > lw.v_cache.length ||
            saved_bytes != sn.swa_k[si].length || saved_bytes != sn.swa_v[si].length) {
            return false;
        }
    }
    const bool has_df2 = impl_->df2_loaded && include_df2;
    if (has_df2 && (sn.df2_k.size() != (size_t)impl_->df2_num_layers ||
                    sn.df2_v.size() != (size_t)impl_->df2_num_layers)) return false;
    const size_t df2_kv_bytes = has_df2
        ? (size_t)impl_->df2_kv_cap * (size_t)(impl_->df2_kv_heads * impl_->df2_head_dim) * 2u
        : 0u;
    const size_t df2_slot_off = (size_t)slot_id * df2_kv_bytes;
    const size_t df2_row_bytes = (size_t)impl_->df2_kv_heads * impl_->df2_head_dim * 2u;
    const size_t df2_saved_bytes = impl_->df2_snapshot.stored * df2_row_bytes;
    if (has_df2) {
        for (int l = 0; l < impl_->df2_num_layers; ++l) {
            if (df2_slot_off + df2_kv_bytes > impl_->df2_k_cache[(size_t)l].length ||
                df2_slot_off + df2_kv_bytes > impl_->df2_v_cache[(size_t)l].length ||
                !df2_saved_bytes || impl_->df2_snapshot.capacity != (uint32_t)impl_->df2_kv_cap ||
                df2_saved_bytes != sn.df2_k[(size_t)l].length ||
                df2_saved_bytes != sn.df2_v[(size_t)l].length) {
                return false;
            }
        }
    }

    std::vector<MgBlitBlockRun> save_runs;
    if (impl_->prefix_blit_coalesce_enabled && n_full > 0 && start_blk < n_blocks) {
        save_runs = mg_coalesce_kv_block_runs(blk_tbl.data(), start_blk, n_blocks);
        for (const auto& run : save_runs) {
            if (run.count <= 0 || run.logical_start < 0 || run.phys_start < 0) return false;
            const size_t run_bytes = (size_t)run.count * blk_kv_bytes;
            const size_t blk_off = (size_t)run.logical_start * blk_kv_bytes;
            const size_t pool_off = (size_t)run.phys_start * blk_kv_bytes;
            for (size_t fi = 0; fi < n_full; ++fi) {
                const auto& lw = impl_->layers[(size_t)impl_->full_layer_ids[fi]];
                const size_t slot_bytes = (size_t)lw.slot_stride * 2u;
                const size_t slot_off = (size_t)slot_id * slot_bytes;
                if (blk_off + run_bytes > slot_bytes ||
                    slot_off + blk_off + run_bytes > lw.k_cache.length ||
                    slot_off + blk_off + run_bytes > lw.v_cache.length ||
                    pool_off + run_bytes > impl_->kv_pool_k[fi].length ||
                    pool_off + run_bytes > impl_->kv_pool_v[fi].length) {
                    return false;
                }
            }
        }
    }

    const auto t_save_start = std::chrono::steady_clock::now();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        if (!cb) {
            throw std::runtime_error("MuseGlimmer save_boundary_snapshot: failed to create Metal command buffer");
        }
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) {
            throw std::runtime_error("MuseGlimmer save_boundary_snapshot: failed to create Metal blit encoder");
        }
        if (n_full > 0) {
            if (impl_->prefix_blit_coalesce_enabled) {
                for (size_t fi = 0; fi < n_full; ++fi) {
                    const auto& lw = impl_->layers[(size_t)impl_->full_layer_ids[fi]];
                    const size_t slot_off = (size_t)slot_id * (size_t)lw.slot_stride * 2u;
                    for (const auto& run : save_runs) {
                        const size_t run_bytes = (size_t)run.count * blk_kv_bytes;
                        const size_t blk_off = (size_t)run.logical_start * blk_kv_bytes;
                        const size_t pool_off = (size_t)run.phys_start * blk_kv_bytes;
                        [blit copyFromBuffer:lw.k_cache sourceOffset:slot_off + blk_off
                                    toBuffer:impl_->kv_pool_k[fi] destinationOffset:pool_off
                                        size:run_bytes];
                        [blit copyFromBuffer:lw.v_cache sourceOffset:slot_off + blk_off
                                    toBuffer:impl_->kv_pool_v[fi] destinationOffset:pool_off
                                        size:run_bytes];
                        impl_->blit_calls += 2u;
                        impl_->blit_bytes += (uint64_t)run_bytes * 2u;
                    }
                }
            } else {
                for (int b = start_blk; b < n_blocks; ++b) {
                    const int32_t phys = blk_tbl[(size_t)b];
                    const size_t blk_off = (size_t)b * blk_kv_bytes;
                    const size_t pool_off = (size_t)phys * blk_kv_bytes;
                    for (size_t fi = 0; fi < n_full; ++fi) {
                        const auto& lw = impl_->layers[(size_t)impl_->full_layer_ids[fi]];
                        const size_t slot_off = (size_t)slot_id * (size_t)lw.slot_stride * 2u;
                        [blit copyFromBuffer:lw.k_cache sourceOffset:slot_off + blk_off
                                    toBuffer:impl_->kv_pool_k[fi] destinationOffset:pool_off
                                        size:blk_kv_bytes];
                        [blit copyFromBuffer:lw.v_cache sourceOffset:slot_off + blk_off
                                    toBuffer:impl_->kv_pool_v[fi] destinationOffset:pool_off
                                        size:blk_kv_bytes];
                        impl_->blit_calls += 2u;
                        impl_->blit_bytes += (uint64_t)blk_kv_bytes * 2u;
                    }
                }
            }
        }
        for (size_t si = 0; si < n_swa; ++si) {
            const auto& lw = impl_->layers[(size_t)impl_->swa_layer_ids[si]];
            impl_->blit_snapshot_pair(blit, impl_->swa_snapshot, KVdim * 2u, slot_id, prefilled, true,
                                      lw.k_cache, lw.v_cache, sn.swa_k[si], sn.swa_v[si]);
        }
        if (has_df2) {
            for (size_t l = 0; l < (size_t)impl_->df2_num_layers; ++l) {
                impl_->blit_snapshot_pair(blit, impl_->df2_snapshot, df2_row_bytes, slot_id, prefilled, true,
                                          impl_->df2_k_cache[l], impl_->df2_v_cache[l], sn.df2_k[l], sn.df2_v[l]);
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        impl_->record_cb_completed(cb);
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            throw std::runtime_error(std::string("MuseGlimmer save_boundary_snapshot blit failed: ") +
                                     (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
        }
    }
    const auto t_save_end = std::chrono::steady_clock::now();
    impl_->snapshot_save_ms += std::chrono::duration<double, std::milli>(t_save_end - t_save_start).count();
    impl_->slot_saved_blocks[(size_t)slot_id] = n_blocks;
    sn.pos = n_blocks * kKvBlockSize;
    sn.df2_valid = has_df2;
    sn.valid = true;
    if (impl_->trace_dispatch) impl_->snapshot_save_calls++;
    return true;
}

bool MuseGlimmerModel::restore_boundary_snapshot(int slot_id, int snap_id, int expected_pos, bool require_df2) {
    impl_->require_tree_idle();
    if (num_snapshots <= 0 || (!impl_->full_layer_ids.empty() && impl_->kv_pool_k.empty())) return false;
    if (slot_id < 0 || slot_id >= max_slots || snap_id < 0 || snap_id >= num_snapshots) return false;
    if ((size_t)snap_id >= impl_->snapshots.size() || (size_t)slot_id >= impl_->slot_block_table.size()) return false;
    impl_->flush_pending_df2_commit();

    const auto& sn = impl_->snapshots[(size_t)snap_id];
    if (!sn.valid || sn.pos <= 0 || sn.pos > max_seq_len || (sn.pos % kKvBlockSize) != 0 ||
        (expected_pos > 0 && sn.pos != expected_pos) || (require_df2 && !sn.df2_valid)) return false;
    const auto& blk_tbl = impl_->slot_block_table[(size_t)slot_id];
    const int n_blocks = sn.pos / kKvBlockSize;
    if (n_blocks <= 0 || (!impl_->full_layer_ids.empty() && n_blocks > (int)blk_tbl.size())) return false;

    const size_t KVdim = (size_t)(cfg.num_key_value_heads * cfg.head_dim);
    const size_t blk_kv_bytes = (size_t)kKvBlockSize * KVdim * 2u;
    const size_t n_full = impl_->full_layer_ids.size();
    const size_t n_swa = impl_->swa_layer_ids.size();
    if (sn.swa_k.size() != n_swa || sn.swa_v.size() != n_swa) return false;

    if (n_full > 0) {
        for (int b = 0; b < n_blocks; ++b) {
            const int32_t phys = blk_tbl[(size_t)b];
            if (phys < 0 || phys >= num_kv_blocks) return false;
            for (size_t fi = 0; fi < n_full; ++fi) {
                const auto& lw = impl_->layers[(size_t)impl_->full_layer_ids[fi]];
                const size_t slot_bytes = (size_t)lw.slot_stride * 2u;
                const size_t slot_off = (size_t)slot_id * slot_bytes;
                const size_t blk_off = (size_t)b * blk_kv_bytes;
                const size_t pool_off = (size_t)phys * blk_kv_bytes;
                if (blk_off + blk_kv_bytes > slot_bytes ||
                    slot_off + blk_off + blk_kv_bytes > lw.k_cache.length ||
                    slot_off + blk_off + blk_kv_bytes > lw.v_cache.length ||
                    pool_off + blk_kv_bytes > impl_->kv_pool_k[fi].length ||
                    pool_off + blk_kv_bytes > impl_->kv_pool_v[fi].length) {
                    return false;
                }
            }
        }
    }
    for (size_t si = 0; si < n_swa; ++si) {
        const auto& lw = impl_->layers[(size_t)impl_->swa_layer_ids[si]];
        const size_t swa_bytes = (size_t)lw.slot_stride * 2u;
        const size_t slot_off = (size_t)slot_id * swa_bytes;
        const size_t saved_bytes = (size_t)impl_->swa_snapshot.stored * KVdim * 2u;
        if (!saved_bytes || lw.kv_cap != impl_->swa_snapshot.capacity ||
            lw.slot_stride != (uint64_t)lw.kv_cap * KVdim ||
            slot_off + swa_bytes > lw.k_cache.length || slot_off + swa_bytes > lw.v_cache.length ||
            saved_bytes != sn.swa_k[si].length || saved_bytes != sn.swa_v[si].length) {
            return false;
        }
    }
    const bool restore_df2 = impl_->df2_loaded && sn.df2_valid;
    if (restore_df2 && (sn.df2_k.size() != (size_t)impl_->df2_num_layers ||
                        sn.df2_v.size() != (size_t)impl_->df2_num_layers)) return false;
    const size_t df2_kv_bytes = restore_df2
        ? (size_t)impl_->df2_kv_cap * (size_t)(impl_->df2_kv_heads * impl_->df2_head_dim) * 2u
        : 0u;
    const size_t df2_slot_off = (size_t)slot_id * df2_kv_bytes;
    const size_t df2_row_bytes = (size_t)impl_->df2_kv_heads * impl_->df2_head_dim * 2u;
    const size_t df2_saved_bytes = impl_->df2_snapshot.stored * df2_row_bytes;
    if (restore_df2) {
        for (int l = 0; l < impl_->df2_num_layers; ++l) {
            if (df2_slot_off + df2_kv_bytes > impl_->df2_k_cache[(size_t)l].length ||
                df2_slot_off + df2_kv_bytes > impl_->df2_v_cache[(size_t)l].length ||
                !df2_saved_bytes || impl_->df2_snapshot.capacity != (uint32_t)impl_->df2_kv_cap ||
                df2_saved_bytes != sn.df2_k[(size_t)l].length ||
                df2_saved_bytes != sn.df2_v[(size_t)l].length) {
                return false;
            }
        }
    }

    std::vector<MgBlitBlockRun> restore_runs;
    if (impl_->prefix_blit_coalesce_enabled && n_full > 0) {
        restore_runs = mg_coalesce_kv_block_runs(blk_tbl.data(), 0, n_blocks);
        for (const auto& run : restore_runs) {
            if (run.count <= 0 || run.logical_start < 0 || run.phys_start < 0) return false;
            const size_t run_bytes = (size_t)run.count * blk_kv_bytes;
            const size_t blk_off = (size_t)run.logical_start * blk_kv_bytes;
            const size_t pool_off = (size_t)run.phys_start * blk_kv_bytes;
            for (size_t fi = 0; fi < n_full; ++fi) {
                const auto& lw = impl_->layers[(size_t)impl_->full_layer_ids[fi]];
                const size_t slot_bytes = (size_t)lw.slot_stride * 2u;
                const size_t slot_off = (size_t)slot_id * slot_bytes;
                if (blk_off + run_bytes > slot_bytes ||
                    slot_off + blk_off + run_bytes > lw.k_cache.length ||
                    slot_off + blk_off + run_bytes > lw.v_cache.length ||
                    pool_off + run_bytes > impl_->kv_pool_k[fi].length ||
                    pool_off + run_bytes > impl_->kv_pool_v[fi].length) {
                    return false;
                }
            }
        }
    }

    const auto t_res_start = std::chrono::steady_clock::now();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        if (!cb) return false;
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) return false;
        if (n_full > 0) {
            if (impl_->prefix_blit_coalesce_enabled) {
                for (size_t fi = 0; fi < n_full; ++fi) {
                    const auto& lw = impl_->layers[(size_t)impl_->full_layer_ids[fi]];
                    const size_t slot_off = (size_t)slot_id * (size_t)lw.slot_stride * 2u;
                    for (const auto& run : restore_runs) {
                        const size_t run_bytes = (size_t)run.count * blk_kv_bytes;
                        const size_t blk_off = (size_t)run.logical_start * blk_kv_bytes;
                        const size_t pool_off = (size_t)run.phys_start * blk_kv_bytes;
                        [blit copyFromBuffer:impl_->kv_pool_k[fi] sourceOffset:pool_off
                                    toBuffer:lw.k_cache destinationOffset:slot_off + blk_off
                                        size:run_bytes];
                        [blit copyFromBuffer:impl_->kv_pool_v[fi] sourceOffset:pool_off
                                    toBuffer:lw.v_cache destinationOffset:slot_off + blk_off
                                        size:run_bytes];
                        impl_->blit_calls += 2u;
                        impl_->blit_bytes += (uint64_t)run_bytes * 2u;
                    }
                }
            } else {
                for (int b = 0; b < n_blocks; ++b) {
                    const int32_t phys = blk_tbl[(size_t)b];
                    const size_t blk_off = (size_t)b * blk_kv_bytes;
                    const size_t pool_off = (size_t)phys * blk_kv_bytes;
                    for (size_t fi = 0; fi < n_full; ++fi) {
                        const auto& lw = impl_->layers[(size_t)impl_->full_layer_ids[fi]];
                        const size_t slot_off = (size_t)slot_id * (size_t)lw.slot_stride * 2u;
                        [blit copyFromBuffer:impl_->kv_pool_k[fi] sourceOffset:pool_off
                                    toBuffer:lw.k_cache destinationOffset:slot_off + blk_off
                                        size:blk_kv_bytes];
                        [blit copyFromBuffer:impl_->kv_pool_v[fi] sourceOffset:pool_off
                                    toBuffer:lw.v_cache destinationOffset:slot_off + blk_off
                                        size:blk_kv_bytes];
                        impl_->blit_calls += 2u;
                        impl_->blit_bytes += (uint64_t)blk_kv_bytes * 2u;
                    }
                }
            }
        }
        for (size_t si = 0; si < n_swa; ++si) {
            const auto& lw = impl_->layers[(size_t)impl_->swa_layer_ids[si]];
            impl_->blit_snapshot_pair(blit, impl_->swa_snapshot, KVdim * 2u, slot_id, sn.pos, false,
                                      lw.k_cache, lw.v_cache, sn.swa_k[si], sn.swa_v[si]);
        }
        if (restore_df2) {
            for (size_t l = 0; l < (size_t)impl_->df2_num_layers; ++l) {
                impl_->blit_snapshot_pair(blit, impl_->df2_snapshot, df2_row_bytes, slot_id, sn.pos, false,
                                          impl_->df2_k_cache[l], impl_->df2_v_cache[l], sn.df2_k[l], sn.df2_v[l]);
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        impl_->record_cb_completed(cb);
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            return false;
        }
    }
    const auto t_res_end = std::chrono::steady_clock::now();
    impl_->snapshot_restore_ms += std::chrono::duration<double, std::milli>(t_res_end - t_res_start).count();

    impl_->slot_ngram_hist[(size_t)slot_id].clear();
    impl_->slot_ngram_gate[(size_t)slot_id] = NgramGateState{};
    impl_->slot_ngram_pre_verify_len[(size_t)slot_id] = 0;
    impl_->df2_precommitted_len[(size_t)slot_id] = 0;
    impl_->slot_prefilled_pos[(size_t)slot_id] = sn.pos;
    impl_->slot_saved_blocks[(size_t)slot_id] = n_blocks;
    if (impl_->trace_dispatch) impl_->snapshot_restore_calls++;
    return true;
}

// Check the entire input span before resetting history, flushing a deferred
// DF2 commit, copying tokens, or sending even the first chunk to Metal.
static void mg_check_target_span(const MuseGlimmerModel& m, int slot, int pos, int rows) {
    if (slot < 0 || slot >= m.max_slots || pos < 0 || rows < 1 ||
        rows > m.max_seq_len || pos > m.max_seq_len - rows)
        throw std::out_of_range("MuseGlimmer target slot " + std::to_string(slot) +
            ", position " + std::to_string(pos) + ", rows " + std::to_string(rows) +
            " outside " + std::to_string(m.max_slots) + " slots and context " + std::to_string(m.max_seq_len));
}

// Batch verification reuses the logits/ID scratch one sequence at a time.
// Only the DF2 taps retain all B * L rows. Decode is the L=1 case.
static void mg_check_target_batch(const MuseGlimmerModel& m, int B, int L,
                                  const int32_t* slots, const int32_t* positions,
                                  bool df2, int aux_stride) {
    if (B < 1 || B > m.max_slots || L < 1 || L > std::max(m.target_verify_capacity, m.max_slots) ||
        (df2 && B > aux_stride / L) || !slots || !positions)
        throw std::out_of_range("MuseGlimmer target batch exceeds slot, row or DF2 tap capacity");
    for (int b = 0; b < B; ++b) mg_check_target_span(m, slots[b], positions[b], L);
}

// The HTTP worker normally enters a new public forward for each chunk.
// Continue only inside one request, like the inner loop of a CLI prefill.
// No new persistent state or command buffer is needed.
bool MuseGlimmerModel::try_continue_tree_prefill(const int32_t* tokens, int rows, int pos, int slot,
                                                 int cached, int32_t* first) {
    auto& p = *impl_;
    p.require_tree_idle();
    const auto& pc = p.pending_df2_commit;
    if (!tree_config_.gpu_walk || !p.tree || !pc.valid || pc.from_tree || slot || pc.slot_id ||
        max_slots != 1 || num_snapshots || max_batch_tokens != kMgReuseChunk || draft_k != 7 ||
        !p.df2_loaded || !p.df2_fusion_enabled || !p.p_df2_k_rope_store_ring_kv ||
        p.kv_only_prefill_mode != 3 || spec_ngram || profile_stages || p.inflight_hook ||
        p.prefill_layers_per_command || p.resident_bf16_mode != MgResidentBf16Mode::Off ||
        p.short_tile.rows || pc.cold_rows || pc.aux_tok_offset || pc.count != kMgReuseChunk ||
        pos < kMgReuseChunk || pos % kMgReuseChunk || pc.start_pos != pos - kMgReuseChunk ||
        cached < 0 || cached > pc.start_pos || p.slot_prefilled_pos.at(0) != pos ||
        p.df2_precommitted_len.at(0) || rows < 1 || rows > kMgReuseChunk ||
        (!first && rows != kMgReuseChunk)) return false;

    mg_check_target_span(*this, slot, pos, rows);
    if (!tokens) throw std::invalid_argument("MuseGlimmer missing input tokens");
    if (!p.d_tokens.contents || p.d_tokens.length < size_t(rows) * sizeof(int32_t))
        throw std::logic_error("invalid Tree prefill token storage");
    // Same non-rewinding, single-chunk state transition as the checked
    // forwards. Layer zero consumes the old taps before any target writes.
    std::memcpy(p.d_tokens.contents, tokens, size_t(rows) * sizeof(int32_t));
    const auto need = first ? MgOutputNeed::LastGreedy : MgOutputNeed::KvOnly;
    try {
        if (!p.run_forward_single_slot(cfg, uint32_t(rows), uint32_t(pos), 0, need, false) ||
            p.pending_df2_commit.valid)
            throw std::logic_error("incomplete Tree prefill continuation");
    } catch (...) {
        // Even a command allocation failure is fatal to this worker. Do
        // not retry the old projection on a new command during teardown.
        p.pending_df2_commit = {};
        throw;
    }
    p.slot_prefilled_pos[0] = pos + rows;
    if (first) *first = static_cast<const int32_t*>(p.d_out_ids.contents)[0];
    return true;
}

void MuseGlimmerModel::forward_kv_only(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    (void)forward_kv_only_checked(h_tokens, T, start_pos, slot_id, 0, nullptr);
}

bool MuseGlimmerModel::forward_kv_only_checked(const int32_t* h_tokens, int T, int start_pos, int slot_id,
                                               int cancel_layers, const std::atomic<bool>* cancelled) {
    impl_->require_tree_idle();
    impl_->short_tile.validate(start_pos, T, slot_id, true);
    if (cancel_layers && (!cancelled || (cancel_layers != 4 && cancel_layers != 8 && cancel_layers != 16) ||
        slot_id || T != kMgReuseChunk || start_pos % kMgReuseChunk || impl_->short_tile.rows ||
        profile_stages || impl_->inflight_hook || impl_->kv_only_prefill_mode < 1 ||
        impl_->resident_bf16_mode != MgResidentBf16Mode::Off ||
        !supports_short_tiled_prefill_reuse()))
        cancel_layers = 0;
    if (T == 0) return true;
    mg_check_target_span(*this, slot_id, start_pos, T);
    if (!h_tokens) throw std::invalid_argument("MuseGlimmer missing input tokens");
    if (impl_->kv_only_prefill_mode < 1) {
        (void)forward_and_greedy(h_tokens, T, start_pos, slot_id);
        return true;
    }
    if (slot_id >= 0 && slot_id < max_slots) {
        if (start_pos == 0) {
            impl_->slot_prefilled_pos[(size_t)slot_id] = 0;
            impl_->slot_saved_blocks[(size_t)slot_id] = 0;
        } else if (start_pos < impl_->slot_prefilled_pos[(size_t)slot_id]) {
            impl_->slot_saved_blocks[(size_t)slot_id] =
                std::min(impl_->slot_saved_blocks[(size_t)slot_id], start_pos / kKvBlockSize);
        }
    }
    if (spec_ngram && slot_id >= 0 && slot_id < max_slots) {
        if (start_pos == 0) {
            impl_->slot_ngram_hist[(size_t)slot_id].clear();
            impl_->slot_ngram_gate[(size_t)slot_id] = NgramGateState{};
        }
        auto& hist = impl_->slot_ngram_hist[(size_t)slot_id];
        hist.insert(hist.end(), h_tokens, h_tokens + T);
    }
    if (impl_->df2_loaded && slot_id >= 0 && slot_id < max_slots) {
        impl_->flush_pending_df2_commit();
        impl_->df2_precommitted_len[(size_t)slot_id] = 0;
    }
    int pos = start_pos;
    int offset = 0;
    while (offset < T) {
        const int n = std::min(max_batch_tokens, T - offset);
        const bool is_last = (offset + n >= T);
        std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)n * sizeof(int32_t));
        if (!impl_->run_forward_single_slot(cfg, (uint32_t)n, (uint32_t)pos, (uint32_t)slot_id,
                                            MgOutputNeed::KvOnly, profile_stages, 0, cancel_layers,
                                            cancel_layers ? cancelled : nullptr))
            return false;
        if (impl_->df2_loaded && !is_last && slot_id >= 0 && slot_id < max_slots) {
            commit_dspark_context(n, pos, slot_id, 0);
            impl_->df2_precommitted_len[(size_t)slot_id] += n;
        }
        pos += n;
        offset += n;
    }
    if (slot_id >= 0 && slot_id < max_slots) {
        impl_->slot_prefilled_pos[(size_t)slot_id] = pos;
    }
    return true;
}

int32_t MuseGlimmerModel::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    int32_t first = 0;
    (void)forward_and_greedy_checked(h_tokens, T, start_pos, slot_id, first, 0, nullptr);
    return first;
}

bool MuseGlimmerModel::forward_and_greedy_checked(const int32_t* h_tokens, int T, int start_pos, int slot_id,
                                                  int32_t& first, int cancel_layers,
                                                  const std::atomic<bool>* cancelled) {
    impl_->require_tree_idle();
    impl_->short_tile.validate(start_pos, T, slot_id);
    if (T == 0) { first = 0; return true; }
    // Only whole, aligned final calls using ordinary prefill projections.
    // A reused tail, a forced panel or an inner multi-chunk loop stays untouched.
    if (cancel_layers && (!cancelled || (cancel_layers != 4 && cancel_layers != 8 && cancel_layers != 16) ||
        slot_id || T < kMgReuseMinRows || T > kMgReuseChunk || start_pos % kMgReuseChunk ||
        impl_->short_tile.rows || profile_stages || impl_->inflight_hook || impl_->prefill_layers_per_command ||
        impl_->resident_bf16_mode != MgResidentBf16Mode::Off || !supports_short_tiled_prefill_reuse()))
        cancel_layers = 0;
    mg_check_target_span(*this, slot_id, start_pos, T);
    if (!h_tokens) throw std::invalid_argument("MuseGlimmer missing input tokens");
    if (slot_id >= 0 && slot_id < max_slots) {
        if (start_pos == 0) {
            impl_->slot_prefilled_pos[(size_t)slot_id] = 0;
            impl_->slot_saved_blocks[(size_t)slot_id] = 0;
        } else if (start_pos < impl_->slot_prefilled_pos[(size_t)slot_id]) {
            impl_->slot_saved_blocks[(size_t)slot_id] =
                std::min(impl_->slot_saved_blocks[(size_t)slot_id], start_pos / kKvBlockSize);
        }
    }
    if (spec_ngram && slot_id >= 0 && slot_id < max_slots) {
        if (start_pos == 0) {
            impl_->slot_ngram_hist[(size_t)slot_id].clear();
            impl_->slot_ngram_gate[(size_t)slot_id] = NgramGateState{};
        }
        auto& hist = impl_->slot_ngram_hist[(size_t)slot_id];
        hist.insert(hist.end(), h_tokens, h_tokens + T);
    }
    if (impl_->df2_loaded && slot_id >= 0 && slot_id < max_slots) {
        // Exactly one output left: this continuation skips the draft.
        // submit_forward_layers already consumes the descriptor ahead of
        // layer zero, before the scalar forward can reuse the tap storage.
        const auto& pc = impl_->pending_df2_commit;
        if (T == 1 && pc.valid && pc.from_tree && !slot_id && !pc.slot_id &&
            start_pos == pc.start_pos + pc.count && !profile_stages &&
            !impl_->short_tile.rows && !impl_->inflight_hook && !cancelled)
            ++impl_->tree_scalar_merges;
        else
            impl_->flush_pending_df2_commit();
        impl_->df2_precommitted_len[(size_t)slot_id] = 0;
    }
    int pos = start_pos;
    int offset = 0;
    while (offset < T) {
        const int n = std::min(max_batch_tokens, T - offset);
        const bool is_last = (offset + n >= T);
        std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)n * sizeof(int32_t));
        const MgOutputNeed need = (!is_last && impl_->kv_only_prefill_mode >= 1)
            ? MgOutputNeed::KvOnly : MgOutputNeed::LastGreedy;
        if (!impl_->run_forward_single_slot(cfg, (uint32_t)n, (uint32_t)pos, (uint32_t)slot_id,
                                            need, profile_stages, 0u, cancel_layers,
                                            cancel_layers ? cancelled : nullptr))
            return false;
        if (impl_->df2_loaded && !is_last && slot_id >= 0 && slot_id < max_slots) {
            commit_dspark_context(n, pos, slot_id, 0);
            impl_->df2_precommitted_len[(size_t)slot_id] += n;
        }
        pos += n;
        offset += n;
    }
    if (slot_id >= 0 && slot_id < max_slots) {
        impl_->slot_prefilled_pos[(size_t)slot_id] = pos;
    }
    first = reinterpret_cast<const int32_t*>(impl_->d_out_ids.contents)[0];
    return true;
}

void MuseGlimmerModel::forward_logits(
    const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    impl_->require_tree_idle();
    impl_->short_tile.validate(start_pos, T, slot_id);
    if (T == 0) return;
    mg_check_target_span(*this, slot_id, start_pos, T);
    if (!h_tokens) throw std::invalid_argument("MuseGlimmer missing input tokens");
    if (slot_id >= 0 && slot_id < max_slots) {
        if (start_pos == 0) {
            impl_->slot_prefilled_pos[(size_t)slot_id] = 0;
            impl_->slot_saved_blocks[(size_t)slot_id] = 0;
        } else if (start_pos < impl_->slot_prefilled_pos[(size_t)slot_id]) {
            impl_->slot_saved_blocks[(size_t)slot_id] =
                std::min(impl_->slot_saved_blocks[(size_t)slot_id], start_pos / kKvBlockSize);
        }
    }
    if (spec_ngram && slot_id >= 0 && slot_id < max_slots) {
        if (start_pos == 0) {
            impl_->slot_ngram_hist[(size_t)slot_id].clear();
            impl_->slot_ngram_gate[(size_t)slot_id] = NgramGateState{};
        }
        auto& hist = impl_->slot_ngram_hist[(size_t)slot_id];
        hist.insert(hist.end(), h_tokens, h_tokens + T);
    }
    if (impl_->df2_loaded && slot_id >= 0 && slot_id < max_slots) {
        impl_->flush_pending_df2_commit();
        impl_->df2_precommitted_len[(size_t)slot_id] = 0;
    }
    int pos = start_pos;
    int offset = 0;
    while (offset < T) {
        const int n = std::min(max_batch_tokens, T - offset);
        const bool is_last = (offset + n >= T);
        std::memcpy(impl_->d_tokens.contents, h_tokens + offset, (size_t)n * sizeof(int32_t));
        const MgOutputNeed need = (!is_last && impl_->kv_only_prefill_mode >= 1)
            ? MgOutputNeed::KvOnly : MgOutputNeed::LastLogits;
        impl_->run_forward_single_slot(cfg, (uint32_t)n, (uint32_t)pos, (uint32_t)slot_id,
                                       need, profile_stages);
        if (impl_->df2_loaded && !is_last && slot_id >= 0 && slot_id < max_slots) {
            commit_dspark_context(n, pos, slot_id, 0);
            impl_->df2_precommitted_len[(size_t)slot_id] += n;
        }
        pos += n;
        offset += n;
    }
    if (slot_id >= 0 && slot_id < max_slots) {
        impl_->slot_prefilled_pos[(size_t)slot_id] = pos;
    }
    h_logits.resize((size_t)cfg.vocab_size);
    std::memcpy(h_logits.data(), impl_->d_logits_f32.contents, (size_t)cfg.vocab_size * sizeof(float));
}

void MuseGlimmerModel::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens) {
    impl_->require_tree_idle();
    if (B == 0) return;
    mg_check_target_batch(*this, B, 1, h_slots, h_positions, impl_->df2_loaded, impl_->df2_aux_stride);
    if (!h_tokens || !h_out_tokens) throw std::invalid_argument("MuseGlimmer missing decode buffers");
    if (B == 1) {
        h_out_tokens[0] = forward_and_greedy(h_tokens, 1, h_positions[0], h_slots[0]);
        return;
    }
    if (spec_ngram) {
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            if (sid >= 0 && sid < max_slots) {
                if (h_positions[b] == 0) {
                    impl_->slot_ngram_hist[(size_t)sid].clear();
                    impl_->slot_ngram_gate[(size_t)sid] = NgramGateState{};
                }
                impl_->slot_ngram_hist[(size_t)sid].push_back(h_tokens[b]);
            }
        }
    }
    std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)B * sizeof(int32_t));
    std::memcpy(impl_->d_slots.contents, h_slots, (size_t)B * sizeof(int32_t));
    std::memcpy(impl_->d_positions.contents, h_positions, (size_t)B * sizeof(int32_t));
    impl_->flush_pending_df2_commit();
    impl_->run_forward_batch_decode(cfg, (uint32_t)B, true);
    std::memcpy(h_out_tokens, impl_->d_out_ids.contents, (size_t)B * sizeof(int32_t));
}

void MuseGlimmerModel::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, std::vector<float>& h_logits_flat) {
    impl_->require_tree_idle();
    if (B == 0) return;
    mg_check_target_batch(*this, B, 1, h_slots, h_positions, impl_->df2_loaded, impl_->df2_aux_stride);
    if (!h_tokens) throw std::invalid_argument("MuseGlimmer missing decode buffers");
    if (B == 1) {
        forward_logits(h_tokens, 1, h_positions[0], h_logits_flat, h_slots[0]);
        return;
    }
    if (spec_ngram) {
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            if (sid >= 0 && sid < max_slots) {
                if (h_positions[b] == 0) {
                    impl_->slot_ngram_hist[(size_t)sid].clear();
                    impl_->slot_ngram_gate[(size_t)sid] = NgramGateState{};
                }
                impl_->slot_ngram_hist[(size_t)sid].push_back(h_tokens[b]);
            }
        }
    }
    std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)B * sizeof(int32_t));
    std::memcpy(impl_->d_slots.contents, h_slots, (size_t)B * sizeof(int32_t));
    std::memcpy(impl_->d_positions.contents, h_positions, (size_t)B * sizeof(int32_t));
    impl_->flush_pending_df2_commit();
    impl_->run_forward_batch_decode(cfg, (uint32_t)B, false);
    h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
    std::memcpy(h_logits_flat.data(), impl_->d_logits_f32.contents, h_logits_flat.size() * sizeof(float));
}

void MuseGlimmerModel::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
    const int* top_ks, const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    impl_->require_tree_idle();
    if (B == 0) return;
    std::vector<float> logits_flat;
    forward_batch_decode_logits(h_tokens, h_slots, h_positions, B, logits_flat);
    std::vector<std::pair<int32_t, float>> dry_pens;
    for (int b = 0; b < B; ++b) {
        const float* row = logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size;
        float tb = 0.0f;
        int32_t btok = -1;
        if (think_trackers && think_trackers[b]) {
            tb = think_trackers[b]->end_message_bias();
            if (tb > 0.0f) btok = think_trackers[b]->end_message_id;
        }
        const std::vector<std::pair<int32_t, float>>* dp = nullptr;
        if (dry_trackers && dry_trackers[b] && dry_trackers[b]->is_armed()) {
            dry_trackers[b]->compute_penalties(nullptr, 0, dry_pens);
            if (!dry_pens.empty()) dp = &dry_pens;
        }
        h_out_tokens[b] = sample_token(
            row, cfg.vocab_size, temps[b], top_ps[b], *rngs[b],
            0.0f, btok, tb, top_ks ? top_ks[b] : 0, min_ps ? min_ps[b] : 0.0f, dp);
    }
}

void MuseGlimmerModel::commit_dspark_context(int count, int start_pos, int slot_id, int aux_tok_offset) {
    impl_->require_tree_idle();
    auto& tile = impl_->short_tile;
    if (tile.rows && (!tile.forwarded || tile.committed || aux_tok_offset || slot_id ||
                      count != tile.rows || start_pos != tile.pos))
        throw std::logic_error("mismatched MuseGlimmer short DF2 commit");
    if (!impl_->df2_loaded || count <= 0) return;
    if (!impl_->b_aux_taps) throw std::runtime_error("Metal DF2 commit taps unavailable");
    if (slot_id < 0 || slot_id >= max_slots) return;
    int& pre = impl_->df2_precommitted_len[(size_t)slot_id];
    if (pre > 0 && aux_tok_offset == 0 && count > pre) {
        start_pos += pre;
        count -= pre;
        pre = 0;
    }
    if (aux_tok_offset < 0 || aux_tok_offset >= impl_->df2_aux_stride) return;
    count = std::min(count, impl_->df2_aux_stride - aux_tok_offset);
    if (count > impl_->df2_kv_cap) {
        int skip = count - impl_->df2_kv_cap;
        aux_tok_offset += skip;
        start_pos += skip;
        count = impl_->df2_kv_cap;
    }
    if (count <= 0) return;
    if (impl_->pending_df2_commit.valid) {
        impl_->flush_pending_df2_commit();
    }
    if (tile.rows && (count != tile.rows || start_pos != tile.pos || aux_tok_offset))
        throw std::logic_error("truncated MuseGlimmer short DF2 commit");
    Impl::PendingDf2Commit pc{true, count, start_pos, slot_id, aux_tok_offset, tile.cold_rows};
    if (tile.rows) tile.committed = true;
    if (impl_->df2_fusion_enabled && impl_->p_df2_k_rope_store_ring_kv != nil) {
        impl_->pending_df2_commit = pc;
        return;
    }
    impl_->submit_df2_commit(pc);
}

void MuseGlimmerModel::commit_dspark_context_batch(
    const int32_t* counts, const int32_t* start_pos,
    const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) {
    impl_->require_tree_idle();
    for (int b = 0; b < B; ++b) {
        commit_dspark_context(counts[b], start_pos[b], slot_ids[b], aux_tok_offsets ? aux_tok_offsets[b] : 0);
    }
}

bool MuseGlimmerModel::has_pending_dspark_commit() const {
    return impl_ && impl_->pending_df2_commit.valid;
}

bool MuseGlimmerModel::spec_seed_history(int slot_id, const int32_t* toks, int n, bool reset) {
    impl_->require_tree_idle();
    if (impl_->df2_loaded || slot_id < 0 || slot_id >= max_slots) return false;
    auto& h = impl_->slot_ngram_hist[(size_t)slot_id];
    if (reset) {
        h.clear();
        impl_->slot_ngram_gate[(size_t)slot_id] = NgramGateState{};
    }
    if (toks && n > 0) {
        h.insert(h.end(), toks, toks + n);
    }
    return !impl_->df2_loaded && spec_ngram && draft_k > 0;
}

int MuseGlimmerModel::try_draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id) {
    impl_->require_tree_idle();
    if (impl_->df2_loaded) {
        if (!h_out_drafts || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
        if (anchor_pos < 0 || anchor_pos >= max_seq_len) return 0;
        const int nd = std::min({num_draft, impl_->df2_block - 1, max_seq_len - anchor_pos - 1});
        if (nd < 1) return 0;
        draft_tokens(anchor_tok, anchor_pos, nd, h_out_drafts, slot_id);
        return nd;
    }
    if (!spec_ngram || !h_out_drafts || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots ||
        anchor_pos < 0 || anchor_pos >= max_seq_len - 1) return 0;
    const int capped = std::min({num_draft, 7, max_seq_len - anchor_pos - 1});
    auto& ng = impl_->slot_ngram_gate[(size_t)slot_id];
    const int budget = std::min(ngram_gate_budget(ng, anchor_tok, capped, -1, -1), 7);
    if (budget <= 0) return 0;
    const auto& hist = impl_->slot_ngram_hist[(size_t)slot_id];
    const int avail = ngram_lookup(hist, anchor_tok, budget, capped, h_out_drafts);
    ng.last_drafted = avail;
    return avail;
}

void MuseGlimmerModel::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    impl_->require_tree_idle();
    if (!impl_->df2_loaded) {
        (void)try_draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id);
        return;
    }
    if (!h_out_drafts || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return;
    num_draft = std::min(num_draft, impl_->df2_block - 1);
    mg_check_target_span(*this, slot_id, anchor_pos, num_draft + 1);
    @autoreleasepool {
        const uint32_t B = (uint32_t)(num_draft + 1);
        const int nd = (int)B - 1;
        const uint32_t D = (uint32_t)impl_->df2_hidden;
        const uint32_t I = (uint32_t)impl_->df2_inter;
        const uint32_t kv_dim = (uint32_t)(impl_->df2_kv_heads * impl_->df2_head_dim);
        const uint32_t dyn_dim = 4u * (D / (uint32_t)impl_->df2_group_size);
        const size_t slot_kv_off = (size_t)slot_id * (size_t)impl_->df2_kv_cap * (size_t)kv_dim * 2u;

        int32_t* tids = reinterpret_cast<int32_t*>(impl_->df2_tok_ids.contents);
        tids[0] = anchor_tok;
        for (uint32_t i = 1u; i < B; ++i) tids[i] = impl_->df2_mask_id;

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = mg_checked_compute(cb, "Metal DF2 draft");
        impl_->encode_pending_df2_commit(enc);

        if ((impl_->df2_fusion_enabled || (impl_->verify_v2_min_m > 0u && B >= impl_->verify_v2_min_m)) &&
            sel_params == nullptr) {
            (void)impl_->encode_df2_draft_to_topk(enc, cfg, anchor_tok, anchor_pos, num_draft, slot_id);
        } else {
            MgEmbedParams ep{B, D, (uint32_t)cfg.vocab_size, impl_->embed_tokens.gscale, -1.0f};
        [enc setComputePipelineState:(impl_->embed_tokens.is_int4 ? impl_->int4_psos.p_embed : impl_->p_embed)];
        [enc setBuffer:impl_->df2_tok_ids offset:0 atIndex:0];
        [enc setBuffer:impl_->embed_tokens.fp4 offset:0 atIndex:1];
        [enc setBuffer:impl_->embed_tokens.sc offset:0 atIndex:2];
        [enc setBuffer:impl_->df2_res offset:0 atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        Df2RmsParams erp{B, D, impl_->df2_eps};
        for (int i = 0; i < impl_->df2_num_layers; ++i) {
            const auto& dlw = impl_->df2_layers[(size_t)i];

            [enc setComputePipelineState:impl_->p_df2_rmsnorm];
            [enc setBuffer:impl_->df2_res offset:0 atIndex:0];
            [enc setBuffer:dlw.input_ln offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:2];
            [enc setBytes:&erp length:sizeof(erp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_bf16_linear(enc, impl_->df2_x, dlw.attn_conv_proj, impl_->df2_dyn, B, dyn_dim, D);
            Df2ConvParams cv0{B, D, (uint32_t)impl_->df2_group_size, 0u};
            [enc setComputePipelineState:impl_->p_df2_conv];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:0];
            [enc setBuffer:dlw.attn_conv_base offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv0 length:sizeof(cv0) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_linear(enc, B, impl_->df2_xc, dlw.q_proj, impl_->df2_q, Impl::LinearCaller::Df2Draft);
            impl_->encode_linear(enc, B, impl_->df2_xc, dlw.k_proj, impl_->df2_k, Impl::LinearCaller::Df2Draft);
            impl_->encode_linear(enc, B, impl_->df2_xc, dlw.v_proj, impl_->df2_v, Impl::LinearCaller::Df2Draft);

            Df2QkRopeParams qrp_q{(uint32_t)anchor_pos, B, (uint32_t)impl_->df2_heads,
                                  (uint32_t)impl_->df2_head_dim, impl_->df2_rope_theta, impl_->df2_eps};
            [enc setComputePipelineState:impl_->p_df2_qk_rope];
            [enc setBuffer:impl_->df2_q offset:0 atIndex:0];
            [enc setBuffer:dlw.q_norm offset:0 atIndex:1];
            [enc setBytes:&qrp_q length:sizeof(qrp_q) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)impl_->df2_heads, B, 1)
                threadsPerThreadgroup:MTLSizeMake((uint32_t)(impl_->df2_head_dim / 2), 1, 1)];

            Df2QkRopeParams qrp_k{(uint32_t)anchor_pos, B, (uint32_t)impl_->df2_kv_heads,
                                  (uint32_t)impl_->df2_head_dim, impl_->df2_rope_theta, impl_->df2_eps};
            [enc setComputePipelineState:impl_->p_df2_qk_rope];
            [enc setBuffer:impl_->df2_k offset:0 atIndex:0];
            [enc setBuffer:dlw.k_norm offset:0 atIndex:1];
            [enc setBytes:&qrp_k length:sizeof(qrp_k) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)impl_->df2_kv_heads, B, 1)
                threadsPerThreadgroup:MTLSizeMake((uint32_t)(impl_->df2_head_dim / 2), 1, 1)];

            impl_->encode_df2_attn(enc, (uint32_t)anchor_pos, B, (size_t)i, slot_kv_off);

            impl_->encode_linear(enc, B, impl_->df2_attn_out, dlw.o_proj, impl_->df2_proj_out, Impl::LinearCaller::Df2Draft);

            Df2ConvParams cv1{B, D, (uint32_t)impl_->df2_group_size, 1u};
            [enc setComputePipelineState:impl_->p_df2_conv];
            [enc setBuffer:impl_->df2_proj_out offset:0 atIndex:0];
            [enc setBuffer:dlw.attn_conv_base offset:(size_t)2u * (size_t)D * 2u atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv1 length:sizeof(cv1) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            MgDf2AddRmsParams add_rms{B, D, impl_->df2_eps, impl_->df2_gains.attention(i)};
            [enc setComputePipelineState:impl_->p_df2_add_rmsnorm];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:0];
            [enc setBuffer:impl_->df2_res offset:0 atIndex:1];
            [enc setBuffer:dlw.post_ln offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:3];
            [enc setBytes:&add_rms length:sizeof(add_rms) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_bf16_linear(enc, impl_->df2_x, dlw.mlp_conv_proj, impl_->df2_dyn, B, dyn_dim, D);
            [enc setComputePipelineState:impl_->p_df2_conv];
            [enc setBuffer:impl_->df2_x offset:0 atIndex:0];
            [enc setBuffer:dlw.mlp_conv_base offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv0 length:sizeof(cv0) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            impl_->encode_linear(enc, B, impl_->df2_xc, dlw.gate_proj, impl_->df2_mlp_g, Impl::LinearCaller::Df2Draft);
            impl_->encode_linear(enc, B, impl_->df2_xc, dlw.up_proj, impl_->df2_mlp_u, Impl::LinearCaller::Df2Draft);
            {
                MgSwigluParams sp{B * I};
                uint32_t n4 = (B * I + 3u) / 4u;
                [enc setComputePipelineState:impl_->p_swiglu];
                [enc setBuffer:impl_->df2_mlp_g offset:0 atIndex:0];
                [enc setBuffer:impl_->df2_mlp_u offset:0 atIndex:1];
                [enc setBuffer:impl_->df2_mlp_g offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            impl_->encode_linear(enc, B, impl_->df2_mlp_g, dlw.down_proj, impl_->df2_proj_out, Impl::LinearCaller::Df2Draft);

            [enc setComputePipelineState:impl_->p_df2_conv];
            [enc setBuffer:impl_->df2_proj_out offset:0 atIndex:0];
            [enc setBuffer:dlw.mlp_conv_base offset:(size_t)2u * (size_t)D * 2u atIndex:1];
            [enc setBuffer:impl_->df2_dyn offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:3];
            [enc setBytes:&cv1 length:sizeof(cv1) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            MgDf2AddParams ap{B * D, impl_->df2_gains.mlp(i)};
            [enc setComputePipelineState:impl_->p_bf16_add_inplace];
            [enc setBuffer:impl_->df2_res offset:0 atIndex:0];
            [enc setBuffer:impl_->df2_xc offset:0 atIndex:1];
            [enc setBytes:&ap length:sizeof(ap) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((B * D + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        Df2RmsParams nrp{(uint32_t)nd, D, impl_->df2_eps};
        [enc setComputePipelineState:impl_->p_df2_rmsnorm];
        [enc setBuffer:impl_->df2_res offset:(size_t)D * 2u atIndex:0];
        [enc setBuffer:impl_->df2_final_norm offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_x offset:0 atIndex:2];
        [enc setBytes:&nrp length:sizeof(nrp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)nd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        impl_->encode_lm_head_buf(enc, impl_->df2_x, impl_->df2_logits_f32, (uint32_t)nd, cfg, 1.0f, 0.0f);
        impl_->encode_bf16_linear(enc, impl_->df2_x, impl_->df2_sel_hproj, impl_->df2_h_sel,
                                  (uint32_t)nd, (uint32_t)impl_->df2_sel_rank, D);

        Df2TopKSplitParams tksp{(uint32_t)nd, (uint32_t)cfg.vocab_size, 32u};
        [enc setComputePipelineState:impl_->p_df2_topk16_split];
        [enc setBuffer:impl_->df2_logits_f32 offset:0 atIndex:0];
        [enc setBuffer:impl_->df2_part_v offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_part_i offset:0 atIndex:2];
        [enc setBytes:&tksp length:sizeof(tksp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(32u, (uint32_t)nd, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:impl_->p_df2_topk16_merge];
        [enc setBuffer:impl_->df2_part_v offset:0 atIndex:0];
        [enc setBuffer:impl_->df2_part_i offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_top_v offset:0 atIndex:2];
        [enc setBuffer:impl_->df2_top_i offset:0 atIndex:3];
        [enc setBytes:&tksp length:sizeof(tksp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)nd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        const bool use_gpu_sel = (sel_params == nullptr &&
                                  (impl_->gpu_df2_verify_mode == MgGpuDf2VerifyMode::Selector ||
                                   impl_->gpu_df2_verify_mode == MgGpuDf2VerifyMode::Chained) &&
                                  impl_->p_df2_select_top16 != nil &&
                                  impl_->df2_sel_rank > 0 && impl_->df2_sel_rank <= 512);
        if (use_gpu_sel) {
            MgDf2SelectParams sp{(uint32_t)nd, (uint32_t)impl_->df2_sel_rank,
                                 (uint32_t)cfg.vocab_size, anchor_tok, 0u};
            [enc setComputePipelineState:impl_->p_df2_select_top16];
            [enc setBuffer:impl_->df2_top_v offset:0 atIndex:0];
            [enc setBuffer:impl_->df2_top_i offset:0 atIndex:1];
            [enc setBuffer:impl_->df2_h_sel offset:0 atIndex:2];
            [enc setBuffer:impl_->df2_sel_pred_cb offset:0 atIndex:3];
            [enc setBuffer:impl_->df2_sel_succ_cb offset:0 atIndex:4];
            [enc setBuffer:impl_->df2_sel_drafts offset:0 atIndex:5];
            [enc setBuffer:impl_->df2_sel_drafts offset:0 atIndex:6];
            [enc setBuffer:impl_->df2_sel_pre_conf offset:0 atIndex:7];
            [enc setBytes:&sp length:sizeof(sp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (impl_->trace_dispatch) impl_->df2_gpu_selector_calls++;
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        impl_->record_cb_completed(cb);
        mg_require_completed(cb, "Metal DF2 draft");

        if (use_gpu_sel) {
            const int32_t* gd = reinterpret_cast<const int32_t*>(impl_->df2_sel_drafts.contents);
            const float* gc = reinterpret_cast<const float*>(impl_->df2_sel_pre_conf.contents);
            std::memcpy(h_out_drafts, gd, (size_t)nd * sizeof(int32_t));
            if (h_out_q) {
                for (int pos = 0; pos < nd; ++pos) {
                    h_out_q[pos].count = 1;
                    h_out_q[pos].ids[0] = gd[pos];
                    h_out_q[pos].probs[0] = 1.0f;
                    h_out_q[pos].pre_conf = gc[pos];
                }
            }
            return;
        }

        const float* top_v = reinterpret_cast<const float*>(impl_->df2_top_v.contents);
        const int32_t* top_i = reinterpret_cast<const int32_t*>(impl_->df2_top_i.contents);
        const uint16_t* h_sel = reinterpret_cast<const uint16_t*>(impl_->df2_h_sel.contents);
        const uint16_t* pred_cb = reinterpret_cast<const uint16_t*>(impl_->df2_sel_pred_cb.contents);
        const uint16_t* succ_cb = reinterpret_cast<const uint16_t*>(impl_->df2_sel_succ_cb.contents);

        (void)sel_params;
        const int sel_rank = impl_->df2_sel_rank;
        if (impl_->df2_sel_pv.size() < (size_t)sel_rank) impl_->df2_sel_pv.resize((size_t)sel_rank);
        float* pv = impl_->df2_sel_pv.data();
        int32_t pred = anchor_tok;
        for (int pos = 0; pos < nd; ++pos) {
            const uint16_t* pr = pred_cb + (size_t)pred * (size_t)sel_rank;
            const uint16_t* hr = h_sel + (size_t)pos * (size_t)sel_rank;
            for (int r = 0; r < sel_rank; ++r) {
                pv[r] = mg_bf16_bits_to_f32(pr[r]) * mg_bf16_bits_to_f32(hr[r]);
            }
            float scs[16];
            float best_s = -1e30f;
            int32_t best_tok = top_i[pos * 16];
            for (int k = 0; k < 16; ++k) {
                int32_t cid = top_i[pos * 16 + k];
                const uint16_t* sr = succ_cb + (size_t)cid * (size_t)sel_rank;
                float corr = 0.0f;
                for (int r = 0; r < sel_rank; ++r) corr += pv[r] * mg_bf16_bits_to_f32(sr[r]);
                float sc = top_v[pos * 16 + k] + corr;
                scs[k] = sc;
                if (sc > best_s) {
                    best_s = sc;
                    best_tok = cid;
                }
            }
            h_out_drafts[pos] = best_tok;
            if (h_out_q) {
                h_out_q[pos].count = 1;
                h_out_q[pos].ids[0] = best_tok;
                h_out_q[pos].probs[0] = 1.0f;
                h_out_q[pos].pre_conf = compute_topk_pre_conf(scs, 16, best_s);
            }
            pred = best_tok;
        }
    }
}

void MuseGlimmerModel::draft_tokens_batch(
    const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
    int B_seq, int num_draft, int32_t* h_out_drafts,
    const DFlash2SelectParams* h_sel_params, DraftTokenDist* h_out_q) {
    impl_->require_tree_idle();
    if (B_seq <= 0 || num_draft <= 0 || !h_out_drafts) return;
    if (B_seq > max_slots || !h_anchors || !h_pos || !h_slots)
        throw std::out_of_range("MuseGlimmer invalid draft batch");
    const int rows = impl_->df2_loaded ? std::min(num_draft, impl_->df2_block - 1) + 1 : 1;
    for (int b = 0; b < B_seq; ++b) mg_check_target_span(*this, h_slots[b], h_pos[b], rows);
    for (int b = 0; b < B_seq; ++b) {
        draft_tokens(h_anchors[b], h_pos[b], num_draft,
                     h_out_drafts + (size_t)b * (size_t)num_draft, h_slots[b],
                     h_sel_params ? &h_sel_params[b] : nullptr,
                     h_out_q ? (h_out_q + (size_t)b * (size_t)num_draft) : nullptr);
    }
}

std::string MuseGlimmerModel::df2_shadow_json(
    int32_t anchor, int nd, const int32_t* drafts,
    const std::function<bool(int32_t)>& stop) const {
#pragma clang fp contract(off)
    Impl::TreeScratchScope scratch(*impl_);
    if (!impl_->df2_loaded || !drafts || nd < 1 || nd >= impl_->df2_block ||
        nd > 15 || anchor < 0 || anchor >= cfg.vocab_size)
        throw std::runtime_error("invalid DF2 shadow round");
    const auto* ids = static_cast<const int32_t*>(impl_->df2_top_i.contents);
    const auto* logits = static_cast<const float*>(impl_->df2_top_v.contents);
    const auto* hidden = static_cast<const uint16_t*>(impl_->df2_h_sel.contents);
    const auto* pred = static_cast<const uint16_t*>(impl_->df2_sel_pred_cb.contents);
    const auto* succ = static_cast<const uint16_t*>(impl_->df2_sel_succ_cb.contents);
    const size_t rank = impl_->df2_sel_rank;
    std::ostringstream out;
    out.precision(9);
    out << ",\"anchor\":" << anchor << ",\"drafts\":[";
    for (int d = 0; d < nd; ++d) out << (d ? "," : "") << drafts[d];
    out << "],\"stop_ids\":[";
    bool first = true;
    for (int i = 0; i < nd * 16; ++i) {
        if (ids[i] < 0 || ids[i] >= cfg.vocab_size)
            throw std::runtime_error("invalid DF2 Top16 token");
        if (stop(ids[i])) {
            out << (first ? "" : ",") << ids[i];
            first = false;
        }
    }
    out << "],\"levels\":[";
    for (int d = 0; d < nd; ++d) {
        out << (d ? "," : "") << "{\"ids\":[";
        for (int j = 0; j < 16; ++j) out << (j ? "," : "") << ids[d * 16 + j];
        out << "],\"scores\":[";
        for (int p = 0; p < (d ? 16 : 1); ++p) {
            const int parent = d ? ids[(d - 1) * 16 + p] : anchor;
            out << (p ? "," : "") << "[";
            for (int j = 0; j < 16; ++j) {
                const int i = d * 16 + j;
                float corr = 0;
                for (size_t r = 0; r < rank; ++r) {
                    float v = mg_bf16_bits_to_f32(pred[parent * rank + r]) *
                              mg_bf16_bits_to_f32(hidden[d * rank + r]);
                    corr += v * mg_bf16_bits_to_f32(succ[ids[i] * rank + r]);
                }
                const float score = logits[i] + corr;
                if (!std::isfinite(score)) throw std::runtime_error("nonfinite DF2 score");
                out << (j ? "," : "") << score;
            }
            out << "]";
        }
        out << "]}";
    }
    return out.str() + "]";
}

void MuseGlimmerModel::configure_df2_tree(int32_t eos, int32_t eos_alt, bool can_collect_shadow) {
    impl_->require_tree_idle();
    auto& p = *impl_;
    if (p.tree) throw std::logic_error("Tree DF2 configured twice");
    const char* mode = std::getenv("WARPGRID_MG_TREE_MODE");
    auto c = mg_parse_tree_config(mode, std::getenv("WARPGRID_MG_TREE_NODES"),
                                   std::getenv("WARPGRID_MG_TREE_TRACE"), std::getenv("WARPGRID_MG_W14_TREE"));
    const int rows = c.nodes + 1;
    const auto policy = MgSpecPolicy(muse_glimmer_parse_spec_policy_env(std::getenv("WARPGRID_MG_SPEC_POLICY")).mode);
    const auto route = parse_mg_w8_route_env(std::getenv("WARPGRID_MG_W8_ROUTE"));
    const char* lookup = std::getenv("WARPGRID_MG_LOOKUP");
    if (c.trace && !can_collect_shadow)
        throw std::invalid_argument("TREE_TRACE requires a diagnostic --bench-jsonl run");
    if (c.requested == MgTreeMode::Shadow) {
        if (!can_collect_shadow || !p.df2_loaded)
            throw std::invalid_argument("TREE_MODE=shadow requires DF2 and --bench-jsonl");
        c.effective = c.requested;
        c.reason = "ok";
    } else if (c.requested == MgTreeMode::Off) {
        c.reason = "off";
    } else if (!p.df2_loaded || p.df2_block <= 7 || draft_k != 7 || !p.p_df2_select_top16 ||
               p.df2_sel_rank < 1 || p.df2_sel_rank > 512 ||
               p.gpu_df2_verify_mode != MgGpuDf2VerifyMode::Chained) {
        c.reason = "draft";
    } else if (spec_ngram || route.mode != MgW8RouteMode::Off ||
               (lookup && *lookup && std::strcmp(lookup, "off") != 0)) {
        c.reason = "route";
    } else if (policy != MgSpecPolicy::Fixed && !(policy == MgSpecPolicy::Auto && prefers_fixed_spec_k())) {
        c.reason = "policy";
    } else if (p.linear_multi_m_max != 3u || p.sg8_mode != -1 || p.verify_v2_min_m != 9u ||
               p.gate_up_sg8_mode != MgGateUpSg8Mode::TwoPlane) {
        // Keep the M3 Ultra INT4 profile's original M=8 and M=16 dispatch.
        c.reason = "projection";
    } else if (max_slots != 1 || num_snapshots || profile_stages || max_batch_tokens != 2048 ||
               !p.metal4_lib || !p.has_int4_weights || p.has_nvfp4_weights ||
               cfg.num_hidden_layers != 52 || cfg.vocab_size != 202048 ||
               !supports_fine_tiled_append()) {
        c.reason = "profile";
    } else if (rows == 16 && !p.p_attn_gqa_sram32) {
        // At M=16 the short-prefix planner needs the ordinary SRAM32 PSO.
        // Its fallback is legacy prefill, which cannot mask sibling nodes.
        c.reason = "attention";
    } else if (target_verify_capacity < rows || p.df2_aux_stride < 16 + rows ||
               p.d_out_ids.length < size_t(rows) * sizeof(int32_t) || p.df2_kv_cap < 8 ||
               p.df2_top_i.length < kMgTreeIdCount * 4 || p.df2_top_v.length < kMgTreeIdCount * 4) {
        c.reason = "capacity";
    } else {
        // Top IDs index both BF16 codebooks. load_bf16 checks the dtype
        // but a short tensor cannot be safely reused by the ordinary chain.
        const size_t row_bytes = size_t(p.df2_sel_rank) * sizeof(uint16_t);
        if (p.df2_sel_pred_cb.length < size_t(cfg.vocab_size) * row_bytes ||
            p.df2_sel_succ_cb.length < size_t(cfg.vocab_size) * row_bytes ||
            p.df2_sel_hproj.length < size_t(p.df2_hidden) * row_bytes ||
            p.df2_h_sel.length < 7u * row_bytes)
            throw std::invalid_argument("invalid Tree DF2 selector storage");
        auto buffers = std::make_unique<Impl::TreeBuffers>();
        auto& x = *buffers;
        x.rows = uint32_t(rows);
        x.params = {0, uint32_t(cfg.vocab_size), uint32_t(c.nodes), 7, 0, {}};
        for (int32_t stop : {eos, eos_alt}) {
            if (stop < 0 || (x.params.stop_count && stop == x.params.stop_ids[0])) continue;
            if (stop >= cfg.vocab_size) throw std::invalid_argument("invalid Tree DF2 stop token");
            x.params.stop_ids[x.params.stop_count++] = stop;
        }
        const auto load = [&](const char* name, NSUInteger threads) -> id<MTLComputePipelineState> {
            auto ps = p.make_pso_optional(name);
            return ps && ps.threadExecutionWidth == 32 && ps.maxTotalThreadsPerThreadgroup >= threads ? ps : nil;
        };
        x.score = load("mg_tree_scores", 256);
        x.build = load("mg_tree_build", kMgTreeBuildThreads);
        x.prepare = load("mg_tree_prepare", 32);
        x.qk = load("mg_tree_qk", 32);
        x.decode = load("mg_tree_decode", 128);
        x.split = load("mg_tree_decode_splitkv", 128);
        x.sram = load("mg_tree_gqa_sram_32x64", 256);
        x.devq = load("mg_tree_gqa_devq_64x64", 256);
        x.gather = load("mg_tree_gather_kv", 64);
        x.gather_taps = load("mg_tree_gather_taps", 128);
        if (!x.score || !x.build || !x.prepare || !x.qk || !x.decode || !x.split ||
            !x.sram || !x.devq || !x.gather || !x.gather_taps) {
            c.reason = "pipeline";
        } else {
            x.k = p.alloc_private(x.layer_bytes() * p.layers.size());
            x.v = p.alloc_private(x.layer_bytes() * p.layers.size());
            x.scores = p.alloc_shared(kMgTreeScoreCount * sizeof(float));
            x.plan = p.alloc_shared(sizeof(TreePlan));
            x.ready = p.alloc_shared(x.rows * sizeof(uint32_t));
            x.paths = p.alloc_private(x.rows * 2 * sizeof(uint32_t));
            c.scratch_bytes = x.k.length + x.v.length + x.scores.length +
                              x.plan.length + x.ready.length + x.paths.length;
            c.effective = c.requested;
            c.reason = "ok";
            p.tree = std::move(buffers);
        }
    }
    if (const char* option = std::getenv("WARPGRID_MG_TREE_GPU_WALK");
        option && std::strcmp(option, "1") == 0) {
        const char* reason = "route";
        if (c.effective == MgTreeMode::Gpu && p.tree && p.df2_fusion_enabled &&
            p.p_df2_k_rope_store_ring_kv && p.opt_profile_effective == MgOptProfile::M3Ultra &&
            mg_is_m3_ultra_gpu_name(p.gpu_name.c_str())) {
            auto& x = *p.tree;
            const auto compatible = [&](const char* name, NSUInteger threads) {
                auto ps = p.make_pso_optional(name);
                return ps && ps.threadExecutionWidth == 32 && ps.maxTotalThreadsPerThreadgroup >= threads
                       ? ps : nil;
            };
            x.device_walk = compatible("mg_tree_device_walk", 32);
            x.device_kv = compatible("mg_tree_selected_kv", 64);
            x.device_taps = compatible("mg_tree_selected_taps", 128);
            reason = "pipeline";
            if (x.device_walk && x.device_kv && x.device_taps) {
                x.receipt = p.alloc_shared(sizeof(Impl::TreeReceipt));
                if (p.tree_walk_storage(x, cfg)) {
                    c.gpu_walk = true;
                    c.scratch_bytes += x.receipt.length;
                    reason = "ok";
                } else {
                    x.receipt = nil;
                    reason = "storage";
                }
            }
        }
        fprintf(stderr, "[mg-tree-gpu-walk] requested=1 enabled=%d reason=%s\n", int(c.gpu_walk), reason);
    }
    tree_config_ = c;
    if (mode || c.trace)
        fprintf(stderr, "[mg-tree-startup] requested=%s effective=%s nodes=%d reason=%s scratch_bytes=%llu depth=7 capacity=%d\n",
                mg_tree_mode_name(c.requested), mg_tree_mode_name(c.effective), c.nodes, c.reason,
                (unsigned long long)c.scratch_bytes, target_verify_capacity);
}

void MuseGlimmerModel::discard_unsubmitted_tree_context(int slot) {
    impl_->require_tree_idle();
    auto& pc = impl_->pending_df2_commit;
    if (slot == 0 && pc.valid && pc.from_tree && pc.slot_id == slot)
        pc = {};
}

std::string MuseGlimmerModel::df2_tree_trace_json() const {
    impl_->require_tree_idle();
    return impl_->tree && tree_config_.trace ? impl_->tree->trace_json : std::string{};
}

bool MuseGlimmerModel::run_df2_tree_round(int32_t anchor, int pos, int k, int remaining, int slot,
                                          MgTreeRound& result, const std::atomic<bool>* cancelled,
                                          int reusable_prompt) {
    Impl::TreeScratchScope scratch(*impl_);
    result = {};
    auto& p = *impl_;
    if (!tree_config_.active() || !p.tree ||
        !mg_tree_fits(anchor, cfg.vocab_size, pos, max_seq_len, k, remaining, slot,
                      p.tree->rows, target_verify_capacity, p.df2_aux_stride)) return false;
    auto& x = *p.tree;
    if (p.short_tile.rows || p.df2_precommitted_len.at(0))
        throw std::logic_error("inconsistent Tree DF2 round state");
    // Claim this round's callback before anything that can cancel or fail.
    // An unsupported attempt returns above so an ordinary chain can use it.
    auto hook = std::exchange(p.inflight_hook, nullptr);
    x.trace_json.clear();
    const auto stop = [&]() {
        if (!cancelled || !cancelled->load(std::memory_order_relaxed)) return false;
        result.cancelled = true;
        return true;
    };
    if (stop()) return true;
    @autoreleasepool {
        using Clock = std::chrono::steady_clock;
        const auto mode = tree_config_.effective;
        const bool chain = mode == MgTreeMode::Split, gpu = mode == MgTreeMode::Gpu;
        // Hooks may inspect state while verification is in flight. Keep
        // their original publication point and cancellation behavior.
        const bool device_walk = gpu && tree_config_.gpu_walk && !hook;
        const bool trace = tree_config_.trace;
        auto stamp = trace ? Clock::now() : Clock::time_point{};
        const auto elapsed = [&]() {
            if (!trace) return 0.0;
            auto now = Clock::now();
            return std::chrono::duration<double, std::milli>(now - std::exchange(stamp, now)).count();
        };
        const auto finish = [&](id<MTLCommandBuffer> command, const char* label) {
            [command waitUntilCompleted];
            p.record_cb_completed(command);
            mg_require_completed(command, label);
        };
        if (++x.sequence == 0) {
            std::memset(x.ready.contents, 0, x.ready.length);
            ++x.sequence;
        }
        x.params.anchor = anchor;
        auto cb = [p.queue commandBuffer];
        auto enc = mg_checked_compute(cb, "Metal Tree DF2 draft");
        p.encode_pending_df2_commit(enc);
        const bool verify8 = !hook && x.rows == 8;
        const int nd = p.encode_df2_draft_to_topk(enc, cfg, anchor, pos, k, slot, verify8);
        if (nd != 7) throw std::logic_error("unexpected Tree DF2 draft width");
        MgDf2SelectParams sp{7, uint32_t(p.df2_sel_rank), uint32_t(cfg.vocab_size), anchor, 0};
        [enc setComputePipelineState:x.score];
        [enc setBuffer:p.df2_top_v offset:0 atIndex:0];
        [enc setBuffer:p.df2_top_i offset:0 atIndex:1];
        [enc setBuffer:p.df2_h_sel offset:0 atIndex:2];
        [enc setBuffer:p.df2_sel_pred_cb offset:0 atIndex:3];
        [enc setBuffer:p.df2_sel_succ_cb offset:0 atIndex:4];
        [enc setBuffer:x.scores offset:0 atIndex:5];
        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(kMgTreeScoreCount / 16, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        const std::span<const int32_t> ids(static_cast<const int32_t*>(p.df2_top_i.contents), kMgTreeIdCount);
        const std::span<const float> scores(static_cast<const float*>(x.scores.contents), kMgTreeScoreCount);
        TreePlan plan{};
        double submit = 0, wait = 0, search = 0;
        if (gpu) {
            [enc setComputePipelineState:x.build];
            [enc setBuffer:p.df2_top_i offset:0 atIndex:0];
            [enc setBuffer:x.scores offset:0 atIndex:1];
            [enc setBuffer:x.plan offset:0 atIndex:2];
            [enc setBytes:&x.params length:sizeof(x.params) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(kMgTreeBuildThreads, 1, 1)];
        } else {
            [enc endEncoding];
            [cb commit];
            submit = elapsed();
            finish(cb, "Metal Tree DF2 scores");
            wait = elapsed();
            if (stop()) return true;
            const bool valid = chain ? mg_tree_build_chain(plan, x.params, ids, scores)
                                     : mg_tree_build(plan, x.params, ids, scores);
            if (!valid) throw std::runtime_error("invalid Tree DF2 scores " + std::to_string(plan.error));
            std::memcpy(x.plan.contents, &plan, sizeof(plan));
            search = elapsed();
            cb = [p.queue commandBuffer];
            enc = mg_checked_compute(cb, "Metal Tree DF2 verify");
        }
        p.encode_tree_rows(enc, cfg, pos, false, verify8);
        if (device_walk) p.encode_tree_walk(enc, uint32_t(pos), uint32_t(remaining));
        [enc endEncoding];
        [cb commit];
        const double verify_submit = elapsed();
        // As with the chained path, do not publish results or leave a live
        // command behind if the user callback throws.
        std::exception_ptr error;
        if (hook) {
            try { hook(); } catch (...) { error = std::current_exception(); }
        }
        finish(cb, "Metal Tree DF2 verify");
        const double verify_wait = elapsed();
        if (error) std::rethrow_exception(error);
        if (stop()) return true;
        if (gpu) std::memcpy(&plan, x.plan.contents, sizeof(plan));
        const auto* ready = static_cast<const uint32_t*>(x.ready.contents);
        if (!std::all_of(ready, ready + x.rows, [&](uint32_t v) { return v == x.sequence; }) ||
            !mg_tree_validate_sources(plan, x.params, ids, scores, chain))
            throw std::runtime_error("invalid Tree DF2 plan " + std::to_string(plan.error));
        const std::span<const int32_t> target(static_cast<const int32_t*>(p.d_out_ids.contents), x.rows);
        TreeDecision walk{};
        if (!mg_tree_walk(walk, plan, x.params, target, uint32_t(remaining), chain))
            throw std::runtime_error("invalid Tree DF2 walk " + std::to_string(walk.error));
        if (device_walk) {
            Impl::TreeReceipt receipt;
            std::memcpy(&receipt, x.receipt.contents, sizeof(receipt));
            if (receipt.sequence != x.sequence || receipt.pos != uint32_t(pos) ||
                receipt.rows != x.rows || receipt.remaining != uint32_t(remaining) ||
                std::memcmp(&receipt.walk, &walk, sizeof(walk)) != 0)
                throw std::runtime_error("GPU Tree DF2 walk disagrees with host validation");
        }
        const double walk_ms = elapsed();
        if (stop()) return true;
        bool deferred = false, omit_terminal = false;
        if (device_walk) {
            // The target KV and selected taps are already durable. Use
            // the chain's existing deferred projection for the assistant
            // with exactly the accepted width. Terminal work is never deferred.
            if (p.pending_df2_commit.valid) throw std::logic_error("unconsumed DF2 context");
            const int n = int(walk.count);
            const Impl::PendingDf2Commit pc{true, n, pos, 0, 0, 0, true};
            const bool terminal = n == remaining || mg_tree_detail::stopped(walk.output[n-1], x.params);
            deferred = !terminal && n < max_seq_len - pos;
            // The server must guarantee that no future request can read
            // the suffix. A context limit alone is not an end-of-request.
            omit_terminal = terminal && cancelled && reusable_prompt > 0 && reusable_prompt <= pos;
            if (deferred) p.pending_df2_commit = pc;
            else if (!omit_terminal) p.submit_df2_commit(pc);
        } else {
            cb = [p.queue commandBuffer];
            enc = mg_checked_compute(cb, "Metal Tree DF2 gather");
            p.encode_tree_gather(enc, walk, cfg, uint32_t(pos));
            [enc endEncoding];
            [cb commit];
            finish(cb, "Metal Tree DF2 gather");
        }
        const double gather = elapsed();
        if (stop()) {
            if (deferred) p.pending_df2_commit = {};
            return true;
        }
        if (device_walk) ++p.tree_device_walks;
        if (deferred) ++p.tree_deferred_commits;
        if (tree_config_.gpu_walk && p.trace_dispatch)
            fprintf(stderr, "[mg-tree-walk-round] seq=%u pos=%d gpu=%d deferred=%d count=%u\n",
                    x.sequence, pos, int(device_walk), int(deferred), walk.count);

        if (chain) ++p.tree_split_calls;
        else if (gpu) ++p.tree_gpu_calls;
        else ++p.tree_cpu_calls;
        result.prompt_only_terminal = omit_terminal;
        result.rows = int(x.rows);
        result.count = int(walk.count);
        result.depth = int(plan.max_depth);
        result.source = chain ? "df2_split" : gpu ? "tree_gpu" : "tree_cpu";
        int children[kMgTreeMaxRows]{};
        for (uint32_t i = 1; i < x.rows; ++i)
            if (++children[plan.node[i].parent] == 2) ++result.branches;
        for (uint32_t i = 0; i < walk.count; ++i) {
            const auto& n = plan.node[walk.path[i]];
            result.input[i] = n.token;
            result.output[i] = walk.output[i];
            if (i && n.source_rank) ++result.nonfirst;
        }
        if (trace) {
            std::ostringstream os;
            os.precision(std::numeric_limits<float>::max_digits10);
            const auto array = [&](const auto* data, uint32_t n) {
                os << '[';
                for (uint32_t i = 0; i < n; ++i) os << (i ? "," : "") << data[i];
                os << ']';
            };
            os << ",\"pos\":" << pos << ",\"levels\":[";
            for (int l = 0; l < 7; ++l) {
                os << (l ? "," : "") << "{\"ids\":";
                array(ids.data() + 16 * l, 16);
                os << ",\"scores\":[";
                for (int j = 0; j < (l ? 16 : 1); ++j) {
                    if (j) os << ',';
                    array(scores.data() + (l ? 16 + (l - 1) * 256 + j * 16 : 0), 16);
                }
                os << "]}";
            }
            os << "],\"nodes\":[";
            for (uint32_t i = 0; i < x.rows; ++i) {
                const auto& node = plan.node[i];
                os << (i ? "," : "") << "{\"token\":" << node.token << ",\"parent\":" << node.parent
                   << ",\"depth\":" << node.depth << ",\"rank\":" << node.source_rank
                   << ",\"mask\":" << node.ancestors_lo << '}';
            }
            os << "],\"target\":";
            array(target.data(), x.rows);
            os << ",\"path\":";
            array(walk.path, walk.count);
            os << ",\"output\":";
            array(walk.output, walk.count);
            os << ",\"stops\":";
            array(x.params.stop_ids, x.params.stop_count);
            if (tree_config_.gpu_walk)
                os << ",\"gpu_walk\":" << (device_walk ? "true" : "false")
                   << ",\"assistant_deferred\":" << (deferred ? "true" : "false");
            os << ",\"timings_ms\":{\"draft_score_submit\":" << submit << ",\"draft_score_wait\":" << wait
               << ",\"cpu_search\":" << search << ",\"verify_submit\":" << verify_submit
               << ",\"verify_wait\":" << verify_wait << ",\"walk\":" << walk_ms << ",\"gather\":" << gather << "}";
            x.trace_json = os.str();
        }
    }
    return true;
}

bool MuseGlimmerModel::draft_and_verify_greedy_round(
    int32_t anchor_tok, int start_pos, int k,
    int32_t* h_out_drafts, int32_t* h_out_verify, int slot_id) {
    Impl::TreeScratchScope scratch(*impl_);
    if (impl_->gpu_df2_verify_mode != MgGpuDf2VerifyMode::Chained ||
        !impl_->df2_loaded || spec_ngram || profile_stages ||
        slot_id != 0 || k < 1 || k >= impl_->df2_block || start_pos < 0 ||
        k >= max_seq_len - start_pos || k >= target_verify_capacity || k >= impl_->df2_aux_stride ||
        (k + 1) > std::max(max_slots, 16) ||
        (k + 1) > std::max(max_batch_tokens, std::max(max_slots, 16)) ||
        impl_->df2_sel_rank <= 0 || impl_->df2_sel_rank > 512 ||
        impl_->p_df2_select_top16 == nil ||
        !h_out_drafts || !h_out_verify) {
        return false;
    }
    @autoreleasepool {
        auto vt0 = impl_->trace_dispatch ? std::chrono::steady_clock::now()
                                         : std::chrono::steady_clock::time_point{};
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = mg_checked_compute(cb, "Metal DF2 chained draft+verify");
        impl_->encode_pending_df2_commit(enc);

        const bool verify8 = k == 7 && !impl_->inflight_hook && (!impl_->tree || impl_->tree->rows == 8);
        const int nd = impl_->encode_df2_draft_to_topk(enc, cfg, anchor_tok, start_pos, k, slot_id, verify8);
        MgDf2SelectParams sp{(uint32_t)nd, (uint32_t)impl_->df2_sel_rank,
                             (uint32_t)cfg.vocab_size, anchor_tok, 1u};
        [enc setComputePipelineState:impl_->p_df2_select_top16];
        [enc setBuffer:impl_->df2_top_v offset:0 atIndex:0];
        [enc setBuffer:impl_->df2_top_i offset:0 atIndex:1];
        [enc setBuffer:impl_->df2_h_sel offset:0 atIndex:2];
        [enc setBuffer:impl_->df2_sel_pred_cb offset:0 atIndex:3];
        [enc setBuffer:impl_->df2_sel_succ_cb offset:0 atIndex:4];
        [enc setBuffer:impl_->df2_sel_drafts offset:0 atIndex:5];
        [enc setBuffer:impl_->d_tokens offset:0 atIndex:6];
        [enc setBuffer:impl_->df2_sel_pre_conf offset:0 atIndex:7];
        [enc setBytes:&sp length:sizeof(sp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Single-encoder serial dispatch guarantees d_tokens written above is visible to Target p_embed.
        impl_->encode_forward_single_slot_enc(enc, cfg, (uint32_t)(nd + 1), (uint32_t)start_pos,
                                              (uint32_t)slot_id, MgOutputNeed::AllGreedy, 0u,
                                              0, -1, 0u, false, verify8);

        [enc endEncoding];
        [cb commit];
        std::function<void()> hook = std::move(impl_->inflight_hook);
        impl_->inflight_hook = nullptr;
        std::exception_ptr hook_ep;
        if (hook) {
            try {
                hook();
            } catch (...) {
                hook_ep = std::current_exception();
            }
        }
        [cb waitUntilCompleted];
        impl_->record_cb_completed(cb);
        mg_require_completed(cb, "Metal DF2 chained draft+verify");
        if (hook_ep) std::rethrow_exception(hook_ep);
        std::memcpy(h_out_drafts, impl_->df2_sel_drafts.contents, (size_t)nd * sizeof(int32_t));
        std::memcpy(h_out_verify, impl_->d_out_ids.contents, (size_t)(nd + 1) * sizeof(int32_t));
        impl_->light_df2_chained_calls++;
        if (impl_->trace_dispatch) {
            impl_->df2_gpu_selector_calls++;
            impl_->df2_chained_round_calls++;
            impl_->verify_wall_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - vt0).count();
            impl_->verify_calls++;
            impl_->verify_L_hist[(size_t)std::clamp(nd + 1, 0, kMgW8MaxVerifyWidth)]++;
        }
    }
    return true;
}

void MuseGlimmerModel::forward_verify_greedy(
    const int32_t* h_tokens, int L, int start_pos, int32_t* h_out_tokens, int slot_id) {
    impl_->require_tree_idle();
    if (L == 0 || !h_tokens || !h_out_tokens) return;
    mg_check_target_batch(*this, 1, L, &slot_id, &start_pos, impl_->df2_loaded, impl_->df2_aux_stride);
    if (spec_ngram && slot_id >= 0 && slot_id < max_slots) {
        impl_->slot_ngram_pre_verify_len[(size_t)slot_id] = impl_->slot_ngram_hist[(size_t)slot_id].size();
        auto& h = impl_->slot_ngram_hist[(size_t)slot_id];
        h.insert(h.end(), h_tokens, h_tokens + L);
    }
    std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)L * sizeof(int32_t));
    impl_->light_target_verify_calls++;
    if (impl_->trace_dispatch) {
        auto vt0 = std::chrono::steady_clock::now();
        impl_->run_forward_single_slot(cfg, (uint32_t)L, (uint32_t)start_pos, (uint32_t)slot_id,
                                       MgOutputNeed::AllGreedy, profile_stages);
        impl_->verify_wall_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - vt0).count();
        impl_->verify_calls++;
        impl_->verify_L_hist[(size_t)std::clamp(L, 0, kMgW8MaxVerifyWidth)]++;
    } else {
        impl_->run_forward_single_slot(cfg, (uint32_t)L, (uint32_t)start_pos, (uint32_t)slot_id,
                                       MgOutputNeed::AllGreedy, profile_stages);
    }
    std::memcpy(h_out_tokens, impl_->d_out_ids.contents, (size_t)L * sizeof(int32_t));
}

void MuseGlimmerModel::forward_batch_verify_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, int32_t* h_out_tokens) {
    impl_->require_tree_idle();
    if (B == 0 || L == 0 || !h_tokens || !h_out_tokens) return;
    mg_check_target_batch(*this, B, L, h_slots, h_positions, impl_->df2_loaded, impl_->df2_aux_stride);
    for (int b = 0; b < B; ++b) {
        const int sid = h_slots[b];
        const int32_t* seq_toks = h_tokens + (size_t)b * (size_t)L;
        if (spec_ngram && sid >= 0 && sid < max_slots) {
            impl_->slot_ngram_pre_verify_len[(size_t)sid] = impl_->slot_ngram_hist[(size_t)sid].size();
            auto& h = impl_->slot_ngram_hist[(size_t)sid];
            h.insert(h.end(), seq_toks, seq_toks + L);
        }
        std::memcpy(impl_->d_tokens.contents, seq_toks, (size_t)L * sizeof(int32_t));
        impl_->run_forward_single_slot(cfg, (uint32_t)L, (uint32_t)h_positions[b], (uint32_t)sid,
                                       MgOutputNeed::AllGreedy, profile_stages, impl_->df2_loaded ? uint32_t(b) * uint32_t(L) : 0u);
        std::memcpy(h_out_tokens + (size_t)b * (size_t)L, impl_->d_out_ids.contents, (size_t)L * sizeof(int32_t));
    }
}

void MuseGlimmerModel::rollback_conv_states(int accepted_len, int slot_id) {
    impl_->require_tree_idle();
    if (!spec_ngram || slot_id < 0 || slot_id >= max_slots) return;
    const int committed = std::max(0, accepted_len);
    const size_t keep = impl_->slot_ngram_pre_verify_len[(size_t)slot_id] + (size_t)committed;
    auto& h = impl_->slot_ngram_hist[(size_t)slot_id];
    if (h.size() > keep) h.resize(keep);
    auto& ng = impl_->slot_ngram_gate[(size_t)slot_id];
    if (ng.last_drafted > 0) ngram_gate_record_commit(ng, committed);
}

void MuseGlimmerModel::rollback_conv_states_batch(const int32_t* h_accepted_lens,
                                                  const int32_t* h_slot_ids, int B) {
    impl_->require_tree_idle();
    for (int b = 0; b < B; ++b)
        rollback_conv_states(h_accepted_lens[b], h_slot_ids[b]);
}

SpecVerifyResult MuseGlimmerModel::forward_verify_sampled(
    const int32_t* h_tokens, int L, int start_pos,
    float temp, float top_p, std::mt19937& rng,
    const ThinkingBudgetTracker* think_tracker,
    int top_k,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists,
    float min_p,
    const DryRepetitionTracker* dry_tracker,
    int slot_id) {
    impl_->require_tree_idle();
    (void)draft_dists;
    SpecVerifyResult res{};
    if (L == 0 || !h_tokens) return res;
    mg_check_target_batch(*this, 1, L, &slot_id, &start_pos, impl_->df2_loaded, impl_->df2_aux_stride);
    if (spec_ngram && slot_id >= 0 && slot_id < max_slots) {
        impl_->slot_ngram_pre_verify_len[(size_t)slot_id] = impl_->slot_ngram_hist[(size_t)slot_id].size();
        auto& h = impl_->slot_ngram_hist[(size_t)slot_id];
        h.insert(h.end(), h_tokens, h_tokens + L);
    }
    std::memcpy(impl_->d_tokens.contents, h_tokens, (size_t)L * sizeof(int32_t));
    impl_->run_forward_single_slot(cfg, (uint32_t)L, (uint32_t)start_pos, (uint32_t)slot_id,
                                   MgOutputNeed::AllLogits, profile_stages);
    const float* logits_ptr = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);

    ThinkingBudgetTracker local_think = think_tracker ? *think_tracker : ThinkingBudgetTracker{};
    const bool use_think_bias = (local_think.budget > 0 && local_think.end_message_id >= 0);
    const bool use_dry = (dry_tracker && dry_tracker->enabled());
    std::vector<std::pair<int32_t, float>> dry_pens;

    auto sample_row = [&](int row_idx) -> int32_t {
        const float* row = logits_ptr + (size_t)row_idx * (size_t)cfg.vocab_size;
        const float tb = use_think_bias ? local_think.end_message_bias() : 0.0f;
        const int32_t btok = (tb > 0.0f) ? local_think.end_message_id : -1;
        const std::vector<std::pair<int32_t, float>>* dp = nullptr;
        if (use_dry) {
            dry_tracker->compute_penalties(h_tokens + 1, row_idx, dry_pens);
            if (!dry_pens.empty()) dp = &dry_pens;
        }
        return sample_token(row, cfg.vocab_size, temp, top_p, rng, 0.0f, btok, tb, top_k, min_p, dp);
    };

    int accepted = 0;
    for (int i = 0; i < L - 1; ++i) {
        const int32_t sampled = sample_row(i);
        if (sampled == h_tokens[i + 1]) {
            ++accepted;
            if (use_think_bias) local_think.on_token(h_tokens[i + 1]);
        } else {
            res.accepted = accepted;
            res.next_token = sampled;
            return res;
        }
    }
    res.accepted = L - 1;
    res.next_token = sample_row(L - 1);
    return res;
}

void MuseGlimmerModel::forward_batch_verify_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L,
    const float* temps, const float* top_ps,
    std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers,
    SpecVerifyResult* h_out_results,
    const int* top_ks,
    const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists,
    const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    impl_->require_tree_idle();
    (void)draft_dists;
    if (B == 0 || L == 0 || !h_tokens || !h_out_results) return;
    mg_check_target_batch(*this, B, L, h_slots, h_positions, impl_->df2_loaded, impl_->df2_aux_stride);
    for (int b = 0; b < B; ++b) {
        const int sid = h_slots[b];
        const int32_t* seq_toks = h_tokens + (size_t)b * (size_t)L;
        SpecVerifyResult res{};
        if (spec_ngram && sid >= 0 && sid < max_slots) {
            impl_->slot_ngram_pre_verify_len[(size_t)sid] = impl_->slot_ngram_hist[(size_t)sid].size();
            auto& h = impl_->slot_ngram_hist[(size_t)sid];
            h.insert(h.end(), seq_toks, seq_toks + L);
        }
        std::memcpy(impl_->d_tokens.contents, seq_toks, (size_t)L * sizeof(int32_t));
        impl_->run_forward_single_slot(cfg, (uint32_t)L, (uint32_t)h_positions[b], (uint32_t)sid,
                                       MgOutputNeed::AllLogits, profile_stages, impl_->df2_loaded ? uint32_t(b) * uint32_t(L) : 0u);
        const float* logits_ptr = reinterpret_cast<const float*>(impl_->d_logits_f32.contents);
        ThinkingBudgetTracker local_think = (think_trackers && think_trackers[b]) ? *think_trackers[b] : ThinkingBudgetTracker{};
        const bool use_think_bias = (local_think.budget > 0 && local_think.end_message_id >= 0);
        const DryRepetitionTracker* dry_t = dry_trackers ? dry_trackers[b] : nullptr;
        const bool use_dry = (dry_t && dry_t->enabled());
        std::vector<std::pair<int32_t, float>> dry_pens;
        const int tk = top_ks ? top_ks[b] : 0;
        const float mp = min_ps ? min_ps[b] : 0.0f;
        auto sample_row = [&](int row_idx) -> int32_t {
            const float* row = logits_ptr + (size_t)row_idx * (size_t)cfg.vocab_size;
            const float tb = use_think_bias ? local_think.end_message_bias() : 0.0f;
            const int32_t btok = (tb > 0.0f) ? local_think.end_message_id : -1;
            const std::vector<std::pair<int32_t, float>>* dp = nullptr;
            if (use_dry) {
                dry_t->compute_penalties(seq_toks + 1, row_idx, dry_pens);
                if (!dry_pens.empty()) dp = &dry_pens;
            }
            return sample_token(row, cfg.vocab_size, temps[b], top_ps[b], *rngs[b], 0.0f, btok, tb, tk, mp, dp);
        };
        int accepted = 0;
        bool mismatched = false;
        for (int i = 0; i < L - 1; ++i) {
            const int32_t sampled = sample_row(i);
            if (sampled == seq_toks[i + 1]) {
                ++accepted;
                if (use_think_bias) local_think.on_token(seq_toks[i + 1]);
            } else {
                res.accepted = accepted;
                res.next_token = sampled;
                mismatched = true;
                break;
            }
        }
        if (!mismatched) {
            res.accepted = L - 1;
            res.next_token = sample_row(L - 1);
        }
        h_out_results[b] = res;
    }
}

void MuseGlimmerModel::reset_profile() {
    impl_->require_tree_idle();
    impl_->prof = Impl::StageProfile{};
}

void MuseGlimmerModel::print_profile() {
    impl_->require_tree_idle();
    if (impl_->trace_dispatch) impl_->print_dispatch_trace();
    const auto& prof = impl_->prof;
    if (prof.steps <= 0) return;
    const double n = (double)prof.steps;
    const double tot = prof.embed_ms + prof.norm_ms + prof.qkvg_ms + prof.attn_ms +
                       prof.oproj_ms + prof.mlp_gu_ms + prof.mlp_dn_ms + prof.lm_head_ms;
    printf("[profile] MuseGlimmer Metal 4.0 (%d steps, avg %.2f ms/step):\n"
           "  embed=%.2f ms (%.1f%%)  norm=%.2f ms (%.1f%%)  qkvg=%.2f ms (%.1f%%)  attn=%.2f ms (%.1f%%)\n"
           "  oproj=%.2f ms (%.1f%%)  mlp_gu=%.2f ms (%.1f%%)  mlp_dn=%.2f ms (%.1f%%)  lm_head=%.2f ms (%.1f%%)\n",
           prof.steps, tot / n,
           prof.embed_ms / n, 100.0 * prof.embed_ms / std::max(tot, 1e-9),
           prof.norm_ms / n, 100.0 * prof.norm_ms / std::max(tot, 1e-9),
           prof.qkvg_ms / n, 100.0 * prof.qkvg_ms / std::max(tot, 1e-9),
           prof.attn_ms / n, 100.0 * prof.attn_ms / std::max(tot, 1e-9),
           prof.oproj_ms / n, 100.0 * prof.oproj_ms / std::max(tot, 1e-9),
           prof.mlp_gu_ms / n, 100.0 * prof.mlp_gu_ms / std::max(tot, 1e-9),
           prof.mlp_dn_ms / n, 100.0 * prof.mlp_dn_ms / std::max(tot, 1e-9),
           prof.lm_head_ms / n, 100.0 * prof.lm_head_ms / std::max(tot, 1e-9));
    if (prof.dequant_segments) {
        printf("  BF16 scratch expansion (included above): %.2f ms/step (%.1f%%), %llu timed segments total\n",
               prof.dequant_ms / n, 100.0 * prof.dequant_ms / std::max(tot, 1e-9),
               (unsigned long long)prof.dequant_segments);
    }
}

struct MgTestAccess {
    static auto* impl(MuseGlimmerModel& m) { return m.impl_.get(); }
    static const auto* impl(const MuseGlimmerModel& m) { return m.impl_.get(); }
};

namespace mg_test_internal {

struct DispatchSnapshot {
    bool metal4_lib = false;
    uint64_t linear_by_path[16] = {};
    uint64_t qkvg_mpp32 = 0;
    uint64_t qkvg_mpp64 = 0;
    uint64_t qkvg_deq_sg8 = 0;
    uint64_t gate_up_mpp32 = 0;
    uint64_t gate_up_mpp64 = 0;
    uint64_t gate_up_deq_sg8 = 0;
    uint64_t attn_gqa_sram32 = 0;
    uint64_t attn_gqa_devq64 = 0;
    uint64_t attn_gqa_splitkv = 0;
    uint32_t attn_gqa_splits_min = 0;
    uint32_t attn_gqa_splits_max = 0;
    uint64_t attn_decode_legacy = 0;
    uint64_t attn_decode_splitkv = 0;
};

void set_metal31_source_override(const char* path) {
    std::lock_guard<std::mutex> lk(g_test_m31_mu);
    std::string next = (path && path[0] != '\0') ? std::string(path) : std::string();
    if (next != g_test_m31_src_path || next.empty()) {
        g_test_m31_cached_lib = nil;
        g_test_m31_cached_dev = nil;
    }
    g_test_m31_src_path = std::move(next);
}

void begin_silent_trace(MuseGlimmerModel& m) {
    auto* impl = MgTestAccess::impl(m);
    impl->trace_dispatch = true;
    impl->reset_trace();
    impl->trace_printed = true;
}

DispatchSnapshot read_trace(const MuseGlimmerModel& m) {
    const auto* impl = MgTestAccess::impl(m);
    DispatchSnapshot snap;
    snap.metal4_lib = impl->metal4_lib;
    for (size_t p = 0; p < 16u; ++p) {
        uint64_t total = 0;
        for (size_t b = 0; b < 17u; ++b) {
            total += impl->linear_path_m[p][b];
        }
        snap.linear_by_path[p] = total;
    }
    snap.qkvg_mpp32 = impl->qkvg_mpp32_calls;
    snap.qkvg_mpp64 = impl->qkvg_mpp64_calls;
    snap.qkvg_deq_sg8 = impl->qkvg_deq_sg8_calls;
    snap.gate_up_mpp32 = impl->gate_up_mpp32_calls;
    snap.gate_up_mpp64 = impl->gate_up_mpp64_calls;
    snap.gate_up_deq_sg8 = impl->gate_up_deq_sg8_calls;
    snap.attn_gqa_sram32 = impl->attn_gqa_sram32_calls;
    snap.attn_gqa_devq64 = impl->attn_gqa_devq64_calls;
    snap.attn_gqa_splitkv = impl->attn_gqa_splitkv_calls;
    snap.attn_gqa_splits_min = impl->attn_gqa_splits_min;
    snap.attn_gqa_splits_max = impl->attn_gqa_splits_max;
    snap.attn_decode_legacy = impl->attn_decode_legacy_calls;
    snap.attn_decode_splitkv = impl->attn_decode_splitkv_calls;
    return snap;
}

void set_e6_pso_enabled(MuseGlimmerModel& m, uint32_t slot_idx, bool enabled) {
    auto* impl = MgTestAccess::impl(m);
    id<MTLComputePipelineState> __strong* slot = nullptr;
    switch (slot_idx) {
        case 0u: slot = &impl->p_qk_gqa; break;
        case 1u: slot = &impl->p_attn_gqa_sram32; break;
        case 2u: slot = &impl->p_attn_gqa_devq64; break;
        case 3u: slot = &impl->p_attn_gqa_reduce; break;
        default: return;
    }
    if (!enabled) {
        if (*slot != nil) {
            impl->test_saved_e6_pso[slot_idx] = *slot;
            *slot = nil;
        }
    } else {
        if (*slot == nil && impl->test_saved_e6_pso[slot_idx] != nil) {
            *slot = impl->test_saved_e6_pso[slot_idx];
            impl->test_saved_e6_pso[slot_idx] = nil;
        }
    }
}

void set_e5_pso_enabled(MuseGlimmerModel& m, uint32_t slot_idx, bool enabled) {
    auto* impl = MgTestAccess::impl(m);
    id<MTLComputePipelineState> __strong* slot = nullptr;
    switch (slot_idx) {
        case 0u: slot = &impl->p_gemm32_splitk4; break;
        case 1u: slot = &impl->p_qkvg32; break;
        case 2u: slot = &impl->p_gate_up32; break;
        case 3u: slot = &impl->p_gemm64; break;
        case 4u: slot = &impl->p_qkvg64; break;
        case 5u: slot = &impl->p_gate_up64; break;
        case 6u: slot = &impl->p_bf16_gemm64_sg8; break;
        case 7u: slot = &impl->p_bf16_qkvg64_sg8; break;
        case 8u: slot = &impl->p_bf16_swiglu_ep64_sg8; break;
        default: return;
    }
    if (!enabled) {
        if (*slot != nil) {
            impl->test_saved_e5_pso[slot_idx] = *slot;
            *slot = nil;
        }
    } else {
        if (*slot == nil && impl->test_saved_e5_pso[slot_idx] != nil) {
            *slot = impl->test_saved_e5_pso[slot_idx];
            impl->test_saved_e5_pso[slot_idx] = nil;
        }
    }
}

int run_linear_probe(MuseGlimmerModel& m, uint32_t M, uint32_t N, uint32_t K,
                     const uint16_t* h_x, const uint8_t* h_fp4, const uint8_t* h_sc,
                     float gscale, uint16_t* h_y, uint32_t guard_elems,
                     uint16_t canary, bool dry_run) {
    auto* impl = MgTestAccess::impl(m);
    begin_silent_trace(m);
    if (dry_run) {
        MetalNvfp4Weight w{nil, nil, N, K, gscale};
        impl->encode_linear(nil, M, nil, w, nil);
    } else {
        @autoreleasepool {
            const size_t x_bytes = (size_t)M * (size_t)K * 2u;
            const size_t fp4_bytes = (size_t)N * (size_t)(K / 2u);
            const size_t sc_bytes = (size_t)N * (size_t)(K / 16u);
            const size_t y_elems = (size_t)M * (size_t)N + (size_t)guard_elems;
            id<MTLBuffer> bA = impl->alloc_shared(x_bytes);
            id<MTLBuffer> bWf = impl->alloc_shared(fp4_bytes);
            id<MTLBuffer> bWs = impl->alloc_shared(sc_bytes);
            id<MTLBuffer> bC = impl->alloc_shared(y_elems * 2u);
            std::memcpy(bA.contents, h_x, x_bytes);
            std::memcpy(bWf.contents, h_fp4, fp4_bytes);
            std::memcpy(bWs.contents, h_sc, sc_bytes);
            std::fill_n((uint16_t*)bC.contents, y_elems, canary);
            MetalNvfp4Weight w{bWf, bWs, N, K, gscale};
            id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            impl->encode_linear(enc, M, bA, w, bC);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            impl->record_cb_completed(cb);
            if (cb.status != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error(std::string("Metal linear probe failed: ") +
                                         (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
            }
            std::memcpy(h_y, bC.contents, y_elems * 2u);
        }
    }
    DispatchSnapshot snap = read_trace(m);
    uint64_t total = 0;
    int picked = -1;
    for (int p = 0; p < 16; ++p) {
        total += snap.linear_by_path[p];
        if (snap.linear_by_path[p] == 1u) picked = p;
    }
    return (total == 1u) ? picked : -1;
}

struct E7TraceSnapshot {
    uint64_t attn_prefill_legacy = 0;
    uint32_t splits_req_min = 0;
    uint32_t splits_req_max = 0;
    uint32_t splits_act_min = 0;
    uint32_t splits_act_max = 0;
    uint64_t dequant_calls = 0;
    uint64_t dequant_ffn_calls = 0;
    uint64_t dequant_qkvg_calls = 0;
    uint64_t dequant_other_calls = 0;
    uint64_t target_lm_head_calls = 0;
    uint64_t kv_only_chunks = 0;
    uint64_t last_layer_kv_stop_chunks = 0;
    uint64_t last_layer_kv_proj_chunks = 0;
    uint64_t blit_calls = 0;
    uint64_t blit_bytes = 0;
    uint64_t wait_count = 0;
    uint64_t df2_gpu_selector_calls = 0;
    uint64_t df2_chained_round_calls = 0;
    uint64_t df2_attn_gqa_calls = 0;
    uint64_t df2_attn_legacy_calls = 0;
    uint64_t attn_t1_gqa_calls = 0;
    double gpu_cb_ms = 0.0;
    uint64_t attn_fallback_counts[16] = {};
    uint64_t gate_up_sg8_variant_calls[7] = {};
    uint64_t gqa_balanced_split_calls = 0;
    double snapshot_save_ms = 0.0;
    double snapshot_restore_ms = 0.0;
    uint64_t qkvg_v2_sg8 = 0;
    uint64_t qkvg_v2_sg16 = 0;
    uint64_t gate_up_v2_sg8 = 0;
    uint64_t gate_up_v2_sg16 = 0;
    uint64_t lm_head_v2_sg8 = 0;
    uint64_t lm_head_v2_sg16 = 0;
    uint64_t df2_qkv_v2 = 0;
    uint64_t df2_gate_up_v2 = 0;
    uint64_t df2_qk_rope_fused = 0;
    uint64_t df2_pipelined_commits = 0;
    uint64_t df2_bf16_v2_calls = 0;
    uint64_t df2_fused_conv_calls = 0;
    uint64_t df2_fused_k_ring_calls = 0;
    uint64_t lm_head_bn64_sg8 = 0;
};

struct GateUpPsoInfo {
    bool present = false;
    size_t static_tg_mem_bytes = 0;
    size_t max_threads_per_tg = 0;
};

struct RuntimeStateSnapshot {
    bool metal4_lib = false;
    bool has_decode_splitkv = false;
    bool has_decode_reduce = false;
    bool has_qk_gqa = false;
    bool has_gqa_sram32 = false;
    bool has_gqa_devq64 = false;
    bool has_gqa_reduce = false;
    size_t d_attn_part_ml_bytes = 0;
    size_t d_attn_part_o_bytes = 0;
    size_t d_q_gqa_bytes = 0;
    size_t d_w_deq_cap = 0;
    uint64_t current_allocated_bytes = 0;
    double load_ms = 0.0;
    int attn_split_kv_mode = -1;
    int gqa_attn_mode = -1;
    bool resident_bf16_active = false;
    uint64_t resident_bf16_bytes = 0u;
    uint32_t load_dequant_calls = 0u;
    char resident_bf16_reason[64] = {};
    int gate_up_sg8_mode = -1;
    int gate_up_sg8_resolved = 0;
    GateUpPsoInfo gate_up_pso[7] = {};
};

E7TraceSnapshot read_e7_trace(const MuseGlimmerModel& m) {
    const auto* impl = MgTestAccess::impl(m);
    E7TraceSnapshot s;
    s.attn_prefill_legacy = impl->attn_prefill_legacy_calls;
    s.splits_req_min = impl->attn_splits_req_min;
    s.splits_req_max = impl->attn_splits_req_max;
    s.splits_act_min = impl->attn_splits_act_min;
    s.splits_act_max = impl->attn_splits_act_max;
    s.dequant_calls = impl->dequant_calls;
    s.dequant_ffn_calls = impl->dequant_ffn_calls;
    s.dequant_qkvg_calls = impl->dequant_qkvg_calls;
    s.dequant_other_calls = impl->dequant_other_calls;
    s.target_lm_head_calls = impl->target_lm_head_calls;
    s.kv_only_chunks = impl->kv_only_chunks;
    s.last_layer_kv_stop_chunks = impl->last_layer_kv_stop_chunks;
    s.last_layer_kv_proj_chunks = impl->last_layer_kv_proj_chunks;
    s.blit_calls = impl->blit_calls;
    s.blit_bytes = impl->blit_bytes;
    s.wait_count = impl->wait_count;
    s.df2_gpu_selector_calls = impl->df2_gpu_selector_calls;
    s.df2_chained_round_calls = impl->df2_chained_round_calls;
    s.df2_attn_gqa_calls = impl->df2_attn_gqa_calls;
    s.df2_attn_legacy_calls = impl->df2_attn_legacy_calls;
    s.attn_t1_gqa_calls = impl->attn_t1_gqa_calls;
    s.gpu_cb_ms = impl->gpu_cb_ms;
    s.gqa_balanced_split_calls = impl->gqa_balanced_split_calls;
    s.snapshot_save_ms = impl->snapshot_save_ms;
    s.snapshot_restore_ms = impl->snapshot_restore_ms;
    s.qkvg_v2_sg8 = impl->qkvg_v2_sg8_calls;
    s.qkvg_v2_sg16 = impl->qkvg_v2_sg16_calls;
    s.gate_up_v2_sg8 = impl->gate_up_v2_sg8_calls;
    s.gate_up_v2_sg16 = impl->gate_up_v2_sg16_calls;
    s.lm_head_v2_sg8 = impl->lm_head_v2_sg8_calls;
    s.lm_head_v2_sg16 = impl->lm_head_v2_sg16_calls;
    s.df2_qkv_v2 = impl->df2_qkv_v2_calls;
    s.df2_gate_up_v2 = impl->df2_gate_up_v2_calls;
    s.df2_qk_rope_fused = impl->df2_qk_rope_fused_calls;
    s.df2_pipelined_commits = impl->df2_pipelined_commits_calls;
    s.df2_bf16_v2_calls = impl->df2_bf16_v2_calls;
    s.df2_fused_conv_calls = impl->df2_fused_conv_calls;
    s.df2_fused_k_ring_calls = impl->df2_fused_k_ring_calls;
    s.lm_head_bn64_sg8 = impl->lm_head_bn64_sg8_calls;
    const size_t n_copy = std::min<size_t>((size_t)MgAttnFallback::Count, 16u);
    for (size_t i = 0; i < n_copy; ++i) s.attn_fallback_counts[i] = impl->attn_fallback_counts[i];
    for (size_t i = 0; i < 7u; ++i) s.gate_up_sg8_variant_calls[i] = impl->gate_up_sg8_variant_calls[i];
    return s;
}

RuntimeStateSnapshot inspect_runtime_state(const MuseGlimmerModel& m) {
    const auto* impl = MgTestAccess::impl(m);
    RuntimeStateSnapshot s;
    s.metal4_lib = impl->metal4_lib;
    s.has_decode_splitkv = (impl->p_attn_d_splitkv != nil);
    s.has_decode_reduce = (impl->p_attn_d_reduce != nil);
    s.has_qk_gqa = (impl->p_qk_gqa != nil);
    s.has_gqa_sram32 = (impl->p_attn_gqa_sram32 != nil);
    s.has_gqa_devq64 = (impl->p_attn_gqa_devq64 != nil);
    s.has_gqa_reduce = (impl->p_attn_gqa_reduce != nil);
    s.d_attn_part_ml_bytes = impl->d_attn_part_ml_bytes;
    s.d_attn_part_o_bytes = impl->d_attn_part_o_bytes;
    s.d_q_gqa_bytes = impl->d_q_gqa_bytes;
    s.d_w_deq_cap = impl->d_w_deq_cap;
    s.current_allocated_bytes = impl->dev ? (uint64_t)[impl->dev currentAllocatedSize] : 0u;
    s.load_ms = impl->model_load_s * 1e3;
    s.attn_split_kv_mode = impl->attn_split_kv_mode;
    s.gqa_attn_mode = impl->gqa_attn_mode;
    s.resident_bf16_active = impl->resident_bf16_active;
    s.resident_bf16_bytes = impl->resident_bf16_bytes;
    s.load_dequant_calls = impl->load_dequant_calls;
    std::snprintf(s.resident_bf16_reason, sizeof(s.resident_bf16_reason), "%s", impl->resident_bf16_reason.c_str());
    s.gate_up_sg8_mode = (int)impl->gate_up_sg8_mode;
    s.gate_up_sg8_resolved = (int)impl->resolve_gate_up_sg8_variant();
    for (int i = 1; i <= 6; ++i) {
        id<MTLComputePipelineState> pso = impl->gate_up_sg8_pso_for((MgGateUpSg8Mode)i);
        if (pso != nil) {
            s.gate_up_pso[i].present = true;
            s.gate_up_pso[i].static_tg_mem_bytes = (size_t)[pso staticThreadgroupMemoryLength];
            s.gate_up_pso[i].max_threads_per_tg = (size_t)[pso maxTotalThreadsPerThreadgroup];
        }
    }
    return s;
}


void set_resident_bf16_test_budget_bytes(uint64_t bytes) {
    std::lock_guard<std::mutex> lk(g_test_res_bf16_mu);
    g_test_res_bf16_budget_bytes = bytes;
}

bool verify_resident_bf16_layer_bits(MuseGlimmerModel& m, int layer_idx, uint64_t& mismatch_count) {
    mismatch_count = 0u;
    auto* impl = MgTestAccess::impl(m);
    if (!impl->resident_bf16_active || layer_idx < 0 || layer_idx >= (int)impl->layers.size()) return false;
    const auto& lw = impl->layers[(size_t)layer_idx];
    if (!lw.ffn_bf16_ready() || impl->p_dequant_bf16 == nil) return false;
    auto check_one = [&](const MetalNvfp4Weight& w, id<MTLBuffer> res_buf) -> bool {
        if (!res_buf || w.N == 0u || w.K == 0u || (w.K & 15u) != 0u) return false;
        id<MTLComputePipelineState> dq_pso = w.is_int4 ? impl->int4_psos.p_dequant_bf16 : impl->p_dequant_bf16;
        if (dq_pso == nil) return false;
        const size_t n_elems = (size_t)w.N * (size_t)w.K;
        const size_t n_bytes = n_elems * 2u;
        if (res_buf.length < n_bytes) return false;
        @autoreleasepool {
            id<MTLBuffer> ref_buf = impl->alloc_shared(n_bytes);
            id<MTLBuffer> got_buf = impl->alloc_shared(n_bytes);
            id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            MgNvfp4GemvParams gp{1u, w.N, w.K, w.gscale};
            const uint64_t nblks = (uint64_t)w.N * (uint64_t)(w.K >> 4u);
            [enc setComputePipelineState:dq_pso];
            [enc setBuffer:w.fp4 offset:0 atIndex:0];
            [enc setBuffer:w.sc offset:0 atIndex:1];
            [enc setBuffer:ref_buf offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((nblks + 255ull) / 256ull), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:res_buf sourceOffset:0 toBuffer:got_buf destinationOffset:0 size:n_bytes];
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) return false;
            const uint16_t* r = (const uint16_t*)ref_buf.contents;
            const uint16_t* g = (const uint16_t*)got_buf.contents;
            for (size_t i = 0; i < n_elems; ++i) {
                if (r[i] != g[i]) ++mismatch_count;
            }
        }
        return true;
    };
    bool ok = check_one(lw.mlp_gate_proj, lw.mlp_gate_bf16) &&
              check_one(lw.mlp_up_proj, lw.mlp_up_bf16) &&
              check_one(lw.mlp_down_proj, lw.mlp_down_bf16);
    if (!ok) return false;
    if (lw.attn_bf16_ready() || impl->resident_bf16_effective == MgResidentBf16Mode::AllLinear) {
        if (!lw.attn_bf16_ready()) return false;
        if (!check_one(lw.o_proj, lw.o_proj_bf16)) return false;
        const uint32_t Qdim = lw.q_proj.N, KVdim = lw.k_proj.N, D = lw.q_proj.K;
        const uint64_t total_n = (uint64_t)Qdim + 2ull * (uint64_t)KVdim + (uint64_t)Qdim;
        const size_t n_elems = (size_t)(total_n * (uint64_t)D);
        const size_t n_bytes = n_elems * 2u;
        id<MTLComputePipelineState> dq_qkvg = lw.q_proj.is_int4
            ? impl->int4_psos.p_dequant_qkvg : impl->p_dequant_qkvg;
        if (!dq_qkvg || lw.qkvg_bf16.length < n_bytes) return false;
        @autoreleasepool {
            id<MTLBuffer> ref_buf = impl->alloc_shared(n_bytes);
            id<MTLBuffer> got_buf = impl->alloc_shared(n_bytes);
            id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            MgBf16QkvgParams qp{
                1u, D, Qdim, KVdim, KVdim, Qdim, 0u, 0u,
                lw.q_proj.gscale, lw.k_proj.gscale, lw.v_proj.gscale, lw.gate_proj.gscale
            };
            const uint64_t nblks = total_n * (uint64_t)(D >> 4u);
            [enc setComputePipelineState:dq_qkvg];
            [enc setBuffer:lw.q_proj.fp4 offset:0 atIndex:0];
            [enc setBuffer:lw.q_proj.sc offset:0 atIndex:1];
            [enc setBuffer:lw.k_proj.fp4 offset:0 atIndex:2];
            [enc setBuffer:lw.k_proj.sc offset:0 atIndex:3];
            [enc setBuffer:lw.v_proj.fp4 offset:0 atIndex:4];
            [enc setBuffer:lw.v_proj.sc offset:0 atIndex:5];
            [enc setBuffer:lw.gate_proj.fp4 offset:0 atIndex:6];
            [enc setBuffer:lw.gate_proj.sc offset:0 atIndex:7];
            [enc setBuffer:ref_buf offset:0 atIndex:8];
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((nblks + 255ull) / 256ull), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:lw.qkvg_bf16 sourceOffset:0 toBuffer:got_buf destinationOffset:0 size:n_bytes];
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) return false;
            const uint16_t* r = (const uint16_t*)ref_buf.contents;
            const uint16_t* g = (const uint16_t*)got_buf.contents;
            for (size_t i = 0; i < n_elems; ++i) {
                if (r[i] != g[i]) ++mismatch_count;
            }
        }
    }
    return true;
}



int run_gate_up_probe(MuseGlimmerModel& m, uint32_t M, uint32_t I, uint32_t D,
                      const uint16_t* h_x,
                      const uint8_t* h_g_fp4, const uint8_t* h_g_sc, float gsg,
                      const uint8_t* h_u_fp4, const uint8_t* h_u_sc, float gsu,
                      uint16_t* h_y, uint32_t guard_elems, uint16_t canary,
                      MgGateUpSg8Mode mode_override) {
    auto* impl = MgTestAccess::impl(m);
    const auto saved_mode = impl->gate_up_sg8_mode;
    id<MTLBuffer> saved_norm = impl->d_norm;
    id<MTLBuffer> saved_act = impl->d_mlp_act;
    id<MTLBuffer> saved_mg = impl->d_mlp_gate;
    id<MTLBuffer> saved_mu = impl->d_mlp_up;
    impl->gate_up_sg8_mode = mode_override;
    begin_silent_trace(m);
    int picked_var = -1;
    @autoreleasepool {
        const size_t x_bytes = (size_t)M * (size_t)D * 2u;
        const size_t fp4_bytes = (size_t)I * (size_t)(D / 2u);
        const size_t sc_bytes = (size_t)I * (size_t)(D / 16u);
        const size_t y_elems = (size_t)M * (size_t)I + (size_t)guard_elems;
        id<MTLBuffer> bX = impl->alloc_shared(x_bytes);
        id<MTLBuffer> bGf = impl->alloc_shared(fp4_bytes);
        id<MTLBuffer> bGs = impl->alloc_shared(sc_bytes);
        id<MTLBuffer> bUf = impl->alloc_shared(fp4_bytes);
        id<MTLBuffer> bUs = impl->alloc_shared(sc_bytes);
        id<MTLBuffer> bY = impl->alloc_shared(y_elems * 2u);
        id<MTLBuffer> bMg = impl->alloc_private((size_t)M * (size_t)I * 2u);
        id<MTLBuffer> bMu = impl->alloc_private((size_t)M * (size_t)I * 2u);
        std::memcpy(bX.contents, h_x, x_bytes);
        std::memcpy(bGf.contents, h_g_fp4, fp4_bytes);
        std::memcpy(bGs.contents, h_g_sc, sc_bytes);
        std::memcpy(bUf.contents, h_u_fp4, fp4_bytes);
        std::memcpy(bUs.contents, h_u_sc, sc_bytes);
        std::fill_n((uint16_t*)bY.contents, y_elems, canary);
        MetalLayerWeights lw;
        lw.mlp_gate_proj = MetalNvfp4Weight{bGf, bGs, I, D, gsg};
        lw.mlp_up_proj = MetalNvfp4Weight{bUf, bUs, I, D, gsu};
        impl->d_norm = bX;
        impl->d_mlp_act = bY;
        impl->d_mlp_gate = bMg;
        impl->d_mlp_up = bMu;
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        impl->encode_gate_up(enc, M, lw, I, D);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        impl->record_cb_completed(cb);
        impl->d_norm = saved_norm;
        impl->d_mlp_act = saved_act;
        impl->d_mlp_gate = saved_mg;
        impl->d_mlp_up = saved_mu;
        impl->gate_up_sg8_mode = saved_mode;
        if (cb.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error(std::string("Metal gate_up probe failed: ") +
                                     (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
        }
        std::memcpy(h_y, bY.contents, y_elems * 2u);
    }
    auto e7 = read_e7_trace(m);
    for (int i = 1; i <= 6; ++i) {
        if (e7.gate_up_sg8_variant_calls[i] == 1u) picked_var = i;
    }
    return picked_var;
}


void fill_attn_scratch_nan(MuseGlimmerModel& m) {
    auto* impl = MgTestAccess::impl(m);
    if (impl->d_attn_part_ml == nil && impl->d_attn_part_o == nil) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        if (impl->d_attn_part_ml != nil) {
            const size_t n = impl->d_attn_part_ml.length;
            id<MTLBuffer> tmp = impl->alloc_shared(n);
            std::fill_n((uint32_t*)tmp.contents, n / 4u, 0x7FC00000u);
            [bl copyFromBuffer:tmp sourceOffset:0 toBuffer:impl->d_attn_part_ml destinationOffset:0 size:n];
        }
        if (impl->d_attn_part_o != nil) {
            const size_t n = impl->d_attn_part_o.length;
            id<MTLBuffer> tmp = impl->alloc_shared(n);
            std::fill_n((uint32_t*)tmp.contents, n / 4u, 0x7FC00000u);
            [bl copyFromBuffer:tmp sourceOffset:0 toBuffer:impl->d_attn_part_o destinationOffset:0 size:n];
        }
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

void run_df2_select_probe(MuseGlimmerModel& m, uint32_t nd, uint32_t sel_rank, uint32_t vocab,
                          int32_t anchor_tok, const float* h_top_v, const int32_t* h_top_i,
                          const uint16_t* h_h_sel, const uint16_t* h_pred_cb, const uint16_t* h_succ_cb,
                          int32_t* h_out_drafts, int32_t* h_out_verify_toks, float* h_out_conf) {
    auto* impl = MgTestAccess::impl(m);
    id<MTLComputePipelineState> pso = impl->make_pso("mg_df2_select_top16_greedy");
    @autoreleasepool {
        id<MTLBuffer> bTv = impl->alloc_shared((size_t)nd * 16u * sizeof(float));
        id<MTLBuffer> bTi = impl->alloc_shared((size_t)nd * 16u * sizeof(int32_t));
        id<MTLBuffer> bHs = impl->alloc_shared((size_t)nd * sel_rank * 2u);
        id<MTLBuffer> bPr = impl->alloc_shared((size_t)vocab * sel_rank * 2u);
        id<MTLBuffer> bSu = impl->alloc_shared((size_t)vocab * sel_rank * 2u);
        id<MTLBuffer> bOd = impl->alloc_shared((size_t)nd * sizeof(int32_t));
        id<MTLBuffer> bOv = impl->alloc_shared((size_t)(nd + 1u) * sizeof(int32_t));
        id<MTLBuffer> bOc = impl->alloc_shared((size_t)nd * sizeof(float));
        std::memcpy(bTv.contents, h_top_v, (size_t)nd * 16u * sizeof(float));
        std::memcpy(bTi.contents, h_top_i, (size_t)nd * 16u * sizeof(int32_t));
        std::memcpy(bHs.contents, h_h_sel, (size_t)nd * sel_rank * 2u);
        std::memcpy(bPr.contents, h_pred_cb, (size_t)vocab * sel_rank * 2u);
        std::memcpy(bSu.contents, h_succ_cb, (size_t)vocab * sel_rank * 2u);
        MgDf2SelectParams sp{nd, sel_rank, vocab, anchor_tok, 1u};
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bTv offset:0 atIndex:0];
        [enc setBuffer:bTi offset:0 atIndex:1];
        [enc setBuffer:bHs offset:0 atIndex:2];
        [enc setBuffer:bPr offset:0 atIndex:3];
        [enc setBuffer:bSu offset:0 atIndex:4];
        [enc setBuffer:bOd offset:0 atIndex:5];
        [enc setBuffer:bOv offset:0 atIndex:6];
        [enc setBuffer:bOc offset:0 atIndex:7];
        [enc setBytes:&sp length:sizeof(sp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error("mg_df2_select_top16_greedy probe failed");
        }
        std::memcpy(h_out_drafts, bOd.contents, (size_t)nd * sizeof(int32_t));
        std::memcpy(h_out_verify_toks, bOv.contents, (size_t)(nd + 1u) * sizeof(int32_t));
        std::memcpy(h_out_conf, bOc.contents, (size_t)nd * sizeof(float));
    }
}

void run_df2_block_attn_probe(MuseGlimmerModel& m, uint32_t anchor_pos, uint32_t B, uint32_t cap,
                              uint32_t window_size, uint32_t Hq, uint32_t Hkv, uint32_t HD,
                              uint32_t num_splits, uint32_t balanced_split,
                              const uint16_t* h_q_blk, const uint16_t* h_k_blk, const uint16_t* h_v_blk,
                              const uint16_t* h_k_cache, const uint16_t* h_v_cache,
                              uint16_t* h_out, uint32_t guard_elems, uint16_t canary) {
    auto* impl = MgTestAccess::impl(m);
    id<MTLComputePipelineState> p_gqa = impl->make_pso("mg_df2_block_attn_gqa_32x64");
    id<MTLComputePipelineState> p_red = impl->make_pso("mg_df2_block_attn_splitkv_reduce");
    @autoreleasepool {
        const size_t q_elems = (size_t)B * (size_t)Hq * (size_t)HD;
        const size_t kb_elems = (size_t)B * (size_t)Hkv * (size_t)HD;
        const size_t kc_elems = (size_t)cap * (size_t)Hkv * (size_t)HD;
        const size_t o_elems = q_elems + (size_t)guard_elems;
        const size_t pm_elems = (size_t)B * (size_t)Hq * (size_t)num_splits;
        id<MTLBuffer> bQ = impl->alloc_shared(q_elems * 2u);
        id<MTLBuffer> bKb = impl->alloc_shared(kb_elems * 2u);
        id<MTLBuffer> bVb = impl->alloc_shared(kb_elems * 2u);
        id<MTLBuffer> bKc = impl->alloc_shared(kc_elems * 2u);
        id<MTLBuffer> bVc = impl->alloc_shared(kc_elems * 2u);
        id<MTLBuffer> bOut = impl->alloc_shared(o_elems * 2u);
        id<MTLBuffer> bPm = impl->alloc_shared(std::max<size_t>(pm_elems, 1u) * 8u);
        id<MTLBuffer> bPo = impl->alloc_shared(std::max<size_t>(pm_elems * HD, 1u) * 4u);
        std::memcpy(bQ.contents, h_q_blk, q_elems * 2u);
        std::memcpy(bKb.contents, h_k_blk, kb_elems * 2u);
        std::memcpy(bVb.contents, h_v_blk, kb_elems * 2u);
        std::memcpy(bKc.contents, h_k_cache, kc_elems * 2u);
        std::memcpy(bVc.contents, h_v_cache, kc_elems * 2u);
        std::fill_n((uint16_t*)bOut.contents, o_elems, canary);
        std::fill_n((uint32_t*)bPm.contents, bPm.length / 4u, 0x7FC00000u);
        std::fill_n((uint32_t*)bPo.contents, bPo.length / 4u, 0x7FC00000u);

        const uint32_t G = Hq / Hkv;
        const uint32_t B_t = 32u / G;
        MgDf2AttnGqaParams gp{anchor_pos, B, cap, window_size, Hq, Hkv, HD, num_splits, balanced_split};
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_gqa];
        [enc setBuffer:bQ offset:0 atIndex:0];
        [enc setBuffer:bKb offset:0 atIndex:1];
        [enc setBuffer:bVb offset:0 atIndex:2];
        [enc setBuffer:bKc offset:0 atIndex:3];
        [enc setBuffer:bVc offset:0 atIndex:4];
        [enc setBuffer:bOut offset:0 atIndex:5];
        [enc setBuffer:bPm offset:0 atIndex:6];
        [enc setBuffer:bPo offset:0 atIndex:7];
        [enc setBytes:&gp length:sizeof(gp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(Hkv, (B + B_t - 1u) / B_t, num_splits)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (num_splits > 1u) {
            [enc setComputePipelineState:p_red];
            [enc setBuffer:bPm offset:0 atIndex:0];
            [enc setBuffer:bPo offset:0 atIndex:1];
            [enc setBuffer:bOut offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((Hq + 3u) / 4u, B, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error(std::string("mg_df2_block_attn_gqa probe failed: ") +
                                     (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
        }
        std::memcpy(h_out, bOut.contents, o_elems * 2u);
    }
}

void run_attn_t1_gqa16_probe(MuseGlimmerModel& m, uint32_t start_pos, uint32_t kv_cap,
                             uint32_t sliding_window, uint32_t slot_id, uint32_t num_splits,
                             const uint16_t* h_q, const uint16_t* h_gate,
                             const uint16_t* h_k_cache, const uint16_t* h_v_cache,
                             uint16_t* h_out, uint32_t guard_elems, uint16_t canary) {
    auto* impl = MgTestAccess::impl(m);
    id<MTLComputePipelineState> p_t1 = impl->make_pso("mg_attn_t1_gqa16_splitkv");
    id<MTLComputePipelineState> p_red = impl->make_pso("mg_attn_gated_decode_reduce");
    const uint32_t Hq = 32u, Hkv = 2u, HD = 128u;
    const uint64_t slot_stride = (uint64_t)kv_cap * (uint64_t)Hkv * (uint64_t)HD;
    @autoreleasepool {
        const size_t q_elems = (size_t)Hq * (size_t)HD;
        const size_t kv_elems = (size_t)(slot_id + 1u) * (size_t)slot_stride;
        const size_t o_elems = q_elems + (size_t)guard_elems;
        const size_t pm_elems = (size_t)Hq * (size_t)num_splits;
        id<MTLBuffer> bQ = impl->alloc_shared(q_elems * 2u);
        id<MTLBuffer> bG = impl->alloc_shared(q_elems * 2u);
        id<MTLBuffer> bKc = impl->alloc_shared(kv_elems * 2u);
        id<MTLBuffer> bVc = impl->alloc_shared(kv_elems * 2u);
        id<MTLBuffer> bOut = impl->alloc_shared(o_elems * 2u);
        id<MTLBuffer> bPm = impl->alloc_shared(pm_elems * 8u);
        id<MTLBuffer> bPo = impl->alloc_shared(pm_elems * HD * 4u);
        std::memcpy(bQ.contents, h_q, q_elems * 2u);
        std::memcpy(bG.contents, h_gate, q_elems * 2u);
        std::memcpy(bKc.contents, h_k_cache, kv_elems * 2u);
        std::memcpy(bVc.contents, h_v_cache, kv_elems * 2u);
        std::fill_n((uint16_t*)bOut.contents, o_elems, canary);
        std::fill_n((uint32_t*)bPm.contents, bPm.length / 4u, 0x7FC00000u);
        std::fill_n((uint32_t*)bPo.contents, bPo.length / 4u, 0x7FC00000u);

        MgAttnSplitKvParams spkp{slot_stride, 1u, start_pos, Hq, Hkv, HD, kv_cap, sliding_window, slot_id, num_splits, 0u};
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_t1];
        [enc setBuffer:bQ offset:0 atIndex:0];
        [enc setBuffer:bKc offset:0 atIndex:1];
        [enc setBuffer:bVc offset:0 atIndex:2];
        [enc setBuffer:bPm offset:0 atIndex:3];
        [enc setBuffer:bPo offset:0 atIndex:4];
        [enc setBytes:&spkp length:sizeof(spkp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Hkv, 1, num_splits)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:p_red];
        [enc setBuffer:bPm offset:0 atIndex:0];
        [enc setBuffer:bPo offset:0 atIndex:1];
        [enc setBuffer:bG offset:0 atIndex:2];
        [enc setBuffer:bOut offset:0 atIndex:3];
        [enc setBytes:&spkp length:sizeof(spkp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((Hq + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error(std::string("mg_attn_t1_gqa16_splitkv probe failed: ") +
                                     (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
        }
        std::memcpy(h_out, bOut.contents, o_elems * 2u);
    }
}

void run_int4_dequant_probe(MuseGlimmerModel& m, uint32_t N, uint32_t K,
                            const uint8_t* h_packed, const uint32_t* h_sc_off_h2,
                            uint16_t* h_out_bf16) {
    auto* impl = MgTestAccess::impl(m);
    impl->ensure_int4_psos();
    @autoreleasepool {
        const size_t w_bytes = (size_t)N * (size_t)(K / 2u);
        const size_t s_bytes = (size_t)N * (size_t)(K / 256u) * sizeof(uint32_t);
        const size_t o_bytes = (size_t)N * (size_t)K * sizeof(uint16_t);
        id<MTLBuffer> bW = impl->alloc_shared(w_bytes);
        id<MTLBuffer> bS = impl->alloc_shared(s_bytes);
        id<MTLBuffer> bO = impl->alloc_shared(o_bytes);
        std::memcpy(bW.contents, h_packed, w_bytes);
        std::memcpy(bS.contents, h_sc_off_h2, s_bytes);
        MgNvfp4GemvParams gp{1u, N, K, 1.0f};
        const uint64_t nblks = (uint64_t)N * (uint64_t)(K >> 4u);
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:impl->int4_psos.p_dequant_bf16];
        [enc setBuffer:bW offset:0 atIndex:0];
        [enc setBuffer:bS offset:0 atIndex:1];
        [enc setBuffer:bO offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((nblks + 255ull) / 256ull), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error("INT4 dequant probe failed");
        }
        std::memcpy(h_out_bf16, bO.contents, o_bytes);
    }
}

int run_int4_linear_probe(MuseGlimmerModel& m, uint32_t M, uint32_t N, uint32_t K,
                          const uint16_t* h_x, const uint8_t* h_packed, const uint32_t* h_sc_off_h2,
                          uint16_t* h_y, uint32_t guard_elems, uint16_t canary) {
    auto* impl = MgTestAccess::impl(m);
    impl->ensure_int4_psos();
    begin_silent_trace(m);
    @autoreleasepool {
        const size_t x_bytes = (size_t)M * (size_t)K * 2u;
        const size_t w_bytes = (size_t)N * (size_t)(K / 2u);
        const size_t s_bytes = (size_t)N * (size_t)(K / 256u) * sizeof(uint32_t);
        const size_t y_elems = (size_t)M * (size_t)N + (size_t)guard_elems;
        id<MTLBuffer> bA = impl->alloc_shared(x_bytes);
        id<MTLBuffer> bW = impl->alloc_shared(w_bytes);
        id<MTLBuffer> bS = impl->alloc_shared(s_bytes);
        id<MTLBuffer> bC = impl->alloc_shared(y_elems * 2u);
        std::memcpy(bA.contents, h_x, x_bytes);
        std::memcpy(bW.contents, h_packed, w_bytes);
        std::memcpy(bS.contents, h_sc_off_h2, s_bytes);
        std::fill_n((uint16_t*)bC.contents, y_elems, canary);
        MetalNvfp4Weight w{bW, bS, N, K, 1.0f, true};
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        impl->encode_linear(enc, M, bA, w, bC);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error(std::string("INT4 linear probe failed: ") +
                                     (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
        }
        std::memcpy(h_y, bC.contents, y_elems * 2u);
    }
    DispatchSnapshot snap = read_trace(m);
    int picked = -1;
    uint64_t total = 0;
    for (int p = 0; p < 16; ++p) {
        total += snap.linear_by_path[p];
        if (snap.linear_by_path[p] == 1u) picked = p;
    }
    return (total == 1u) ? picked : -1;
}

void set_prepack_test_budget_bytes(uint64_t bytes) {
    std::lock_guard<std::mutex> lk(g_test_prepack_mu);
    g_test_prepack_budget_bytes = bytes;
}

struct PrepackStateSnapshot {
    int req = 0;
    int eff = 0;
    int scope = 0;
    uint64_t prepack_bytes = 0u;
    double prepack_ms = 0.0;
    uint64_t light_prepack_gate_up_calls = 0u;
    uint64_t light_prepack_linear_calls = 0u;
    uint64_t light_prepack_qkvg_calls = 0u;
    uint64_t light_prepack_weight_bytes = 0u;
    char fallback_reason[64] = {};
};

PrepackStateSnapshot inspect_prepack_state(const MuseGlimmerModel& m) {
    const auto* impl = MgTestAccess::impl(m);
    PrepackStateSnapshot s;
    s.req = (int)impl->prepack_req;
    s.eff = (int)impl->prepack_eff;
    s.scope = (int)impl->prepack_scope;
    s.prepack_bytes = impl->prepack_bytes;
    s.prepack_ms = impl->prepack_ms;
    s.light_prepack_gate_up_calls = impl->light_prepack_gate_up_calls;
    s.light_prepack_linear_calls = impl->light_prepack_linear_calls;
    s.light_prepack_qkvg_calls = impl->light_prepack_qkvg_calls;
    s.light_prepack_weight_bytes = impl->light_prepack_weight_bytes;
    std::snprintf(s.fallback_reason, sizeof(s.fallback_reason), "%s", impl->prepack_fallback_reason.c_str());
    return s;
}

void run_prepack_linear_probe(MuseGlimmerModel& m, uint32_t M, uint32_t N, uint32_t K,
                              bool is_int4, bool use_v2, int layout_mode, uint32_t splits,
                              const uint16_t* h_x, const uint8_t* h_fp4, const uint8_t* h_sc,
                              float gscale, uint16_t* h_y, uint32_t guard_elems, uint16_t canary) {
    auto* impl = MgTestAccess::impl(m);
    if (is_int4) impl->ensure_int4_psos();
    const char* kname = use_v2 ? "mg_nvfp4_linear_v2_sg8" : "mg_nvfp4_linear_sg8";
    id<MTLComputePipelineState> pso = (layout_mode == 0)
        ? (is_int4 ? (use_v2 ? impl->int4_psos.p_linear_v2_sg8 : impl->int4_psos.p_linear_sg8)
                   : (use_v2 ? impl->p_linear_v2_sg8 : impl->p_linear_sg8))
        : impl->make_pso_prepack(kname, is_int4, (uint32_t)layout_mode, false);
    if (pso == nil) throw std::runtime_error(std::string("Missing PSO for linear prepack probe: ") + kname);
    @autoreleasepool {
        const size_t x_bytes = (size_t)M * (size_t)K * 2u;
        const size_t w_bytes = (size_t)N * (size_t)(K >> 1u);
        const size_t s_bytes = is_int4 ? ((size_t)N * (size_t)(K >> 8u) * 4u) : ((size_t)N * (size_t)(K >> 4u));
        const size_t y_elems = (size_t)M * (size_t)N + (size_t)guard_elems;
        id<MTLBuffer> bX = impl->alloc_shared(x_bytes);
        id<MTLBuffer> bS = impl->alloc_shared(s_bytes);
        id<MTLBuffer> bY = impl->alloc_shared(y_elems * 2u);
        std::memcpy(bX.contents, h_x, x_bytes);
        std::memcpy(bS.contents, h_sc, s_bytes);
        std::fill_n((uint16_t*)bY.contents, y_elems, canary);
        id<MTLBuffer> bW = nil;
        if (layout_mode == 0) {
            bW = impl->alloc_shared(w_bytes);
            std::memcpy(bW.contents, h_fp4, w_bytes);
        } else {
            size_t pk_bytes = 0u;
            if (!mg_prepack_compute_bytes((MgPrepackMode)layout_mode, N, K, is_int4, pk_bytes)) {
                throw std::runtime_error("linear prepack shape unsupported");
            }
            bW = impl->alloc_shared(pk_bytes);
            bool ok = (layout_mode == 1)
                ? mg_pack_sg8_32x64(h_fp4, w_bytes, (uint8_t*)bW.contents, pk_bytes, N, K, is_int4)
                : mg_pack_sg8_32x64_sc_int4(h_fp4, w_bytes, h_sc, s_bytes, (uint8_t*)bW.contents, pk_bytes, N, K);
            if (!ok) throw std::runtime_error("linear prepack pack failed");
        }
        const uint32_t st = (M * N + 3u) & ~3u;
        id<MTLBuffer> bPart = (splits > 1u) ? impl->alloc_private((size_t)splits * (size_t)st * sizeof(float)) : bY;
        MgSg8LinearParams sp{M, N, K, gscale, splits, st};
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bW offset:0 atIndex:1];
        [enc setBuffer:bS offset:0 atIndex:2];
        [enc setBuffer:bY offset:0 atIndex:3];
        [enc setBuffer:bPart offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, 1, splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (splits > 1u) {
            MgSplitKReduceParams rp{M * N, st, splits, 0u};
            uint32_t n4 = (M * N + 3u) / 4u;
            [enc setComputePipelineState:impl->p_splitk_reduce];
            [enc setBuffer:bPart offset:0 atIndex:0];
            [enc setBuffer:bY offset:0 atIndex:1];
            [enc setBytes:&rp length:sizeof(rp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error("linear prepack probe GPU failed");
        }
        std::memcpy(h_y, bY.contents, y_elems * 2u);
    }
}

void run_prepack_qkvg_probe(MuseGlimmerModel& m, uint32_t M, uint32_t K,
                            uint32_t Nq, uint32_t Nk, uint32_t Nv, uint32_t Ng,
                            bool is_int4, bool use_v2, int layout_mode, uint32_t splits,
                            const uint16_t* h_x,
                            const uint8_t* h_q_fp4, const uint8_t* h_q_sc, float gsq,
                            const uint8_t* h_k_fp4, const uint8_t* h_k_sc, float gsk,
                            const uint8_t* h_v_fp4, const uint8_t* h_v_sc, float gsv,
                            const uint8_t* h_g_fp4, const uint8_t* h_g_sc, float gsg,
                            uint16_t* h_yq, uint16_t* h_yk, uint16_t* h_yv, uint16_t* h_yg) {
    auto* impl = MgTestAccess::impl(m);
    if (is_int4) impl->ensure_int4_psos();
    const char* kname = use_v2 ? "mg_nvfp4_qkvg_v2_sg8" : "mg_nvfp4_qkvg_sg8";
    id<MTLComputePipelineState> pso = (layout_mode == 0)
        ? (is_int4 ? (use_v2 ? impl->int4_psos.p_qkvg_v2_sg8 : impl->int4_psos.p_qkvg_sg8)
                   : (use_v2 ? impl->p_qkvg_v2_sg8 : impl->p_qkvg_sg8))
        : impl->make_pso_prepack(kname, is_int4, (uint32_t)layout_mode, false);
    if (pso == nil) throw std::runtime_error(std::string("Missing PSO for qkvg prepack probe: ") + kname);
    @autoreleasepool {
        auto mk_w = [&](uint32_t N, const uint8_t* wf, const uint8_t* ws) -> id<MTLBuffer> {
            const size_t w_bytes = (size_t)N * (size_t)(K >> 1u);
            const size_t s_bytes = is_int4 ? ((size_t)N * (size_t)(K >> 8u) * 4u) : ((size_t)N * (size_t)(K >> 4u));
            if (layout_mode == 0) {
                id<MTLBuffer> b = impl->alloc_shared(w_bytes);
                std::memcpy(b.contents, wf, w_bytes);
                return b;
            }
            size_t pk_bytes = 0u;
            if (!mg_prepack_compute_bytes((MgPrepackMode)layout_mode, N, K, is_int4, pk_bytes)) {
                throw std::runtime_error("qkvg prepack shape unsupported");
            }
            id<MTLBuffer> b = impl->alloc_shared(pk_bytes);
            bool ok = (layout_mode == 1)
                ? mg_pack_sg8_32x64(wf, w_bytes, (uint8_t*)b.contents, pk_bytes, N, K, is_int4)
                : mg_pack_sg8_32x64_sc_int4(wf, w_bytes, ws, s_bytes, (uint8_t*)b.contents, pk_bytes, N, K);
            if (!ok) throw std::runtime_error("qkvg prepack pack failed");
            return b;
        };
        auto mk_s = [&](uint32_t N, const uint8_t* ws) -> id<MTLBuffer> {
            const size_t s_bytes = is_int4 ? ((size_t)N * (size_t)(K >> 8u) * 4u) : ((size_t)N * (size_t)(K >> 4u));
            id<MTLBuffer> b = impl->alloc_shared(s_bytes);
            std::memcpy(b.contents, ws, s_bytes);
            return b;
        };
        const size_t x_bytes = (size_t)M * (size_t)K * 2u;
        id<MTLBuffer> bX = impl->alloc_shared(x_bytes);
        std::memcpy(bX.contents, h_x, x_bytes);
        id<MTLBuffer> bWq = mk_w(Nq, h_q_fp4, h_q_sc), bSq = mk_s(Nq, h_q_sc);
        id<MTLBuffer> bWk = mk_w(Nk, h_k_fp4, h_k_sc), bSk = mk_s(Nk, h_k_sc);
        id<MTLBuffer> bWv = mk_w(Nv, h_v_fp4, h_v_sc), bSv = mk_s(Nv, h_v_sc);
        id<MTLBuffer> bWg = mk_w(Ng, h_g_fp4, h_g_sc), bSg = mk_s(Ng, h_g_sc);
        id<MTLBuffer> bYq = impl->alloc_shared((size_t)M * Nq * 2u);
        id<MTLBuffer> bYk = impl->alloc_shared((size_t)M * Nk * 2u);
        id<MTLBuffer> bYv = impl->alloc_shared((size_t)M * Nv * 2u);
        id<MTLBuffer> bYg = impl->alloc_shared((size_t)M * Ng * 2u);
        const uint32_t stq = (M * Nq + 3u) & ~3u, stk = (M * Nk + 3u) & ~3u;
        const uint32_t stv = (M * Nv + 3u) & ~3u, stg = (M * Ng + 3u) & ~3u;
        const uint32_t off_q = 0u, off_k = splits * stq, off_v = off_k + splits * stk, off_g = off_v + splits * stv;
        const uint32_t tg_total = (Nq + 31u) / 32u + (Nk + 31u) / 32u + (Nv + 31u) / 32u + (Ng + 31u) / 32u;
        id<MTLBuffer> bPart = (splits > 1u)
            ? impl->alloc_private(((size_t)off_g + (size_t)splits * stg) * sizeof(float)) : bYq;
        MgSg8QkvgParams qp{M, K, Nq, Nk, Nv, Ng, gsq, gsk, gsv, gsg, splits, 0u, stq, stk, stv, stg, off_q, off_k, off_v, off_g};
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bWq offset:0 atIndex:1]; [enc setBuffer:bSq offset:0 atIndex:2];
        [enc setBuffer:bWk offset:0 atIndex:3]; [enc setBuffer:bSk offset:0 atIndex:4];
        [enc setBuffer:bWv offset:0 atIndex:5]; [enc setBuffer:bSv offset:0 atIndex:6];
        [enc setBuffer:bWg offset:0 atIndex:7]; [enc setBuffer:bSg offset:0 atIndex:8];
        [enc setBuffer:bYq offset:0 atIndex:9]; [enc setBuffer:bYk offset:0 atIndex:10];
        [enc setBuffer:bYv offset:0 atIndex:11]; [enc setBuffer:bYg offset:0 atIndex:12];
        [enc setBuffer:bPart offset:0 atIndex:13];
        [enc setBytes:&qp length:sizeof(qp) atIndex:14];
        [enc dispatchThreadgroups:MTLSizeMake(tg_total, 1, splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (splits > 1u) {
            auto enc_red = [&](id<MTLBuffer> dst, uint32_t ne, uint32_t st, uint32_t off) {
                MgSplitKReduceParams rp{ne, st, splits, off};
                uint32_t n4 = (ne + 3u) / 4u;
                [enc setComputePipelineState:impl->p_splitk_reduce];
                [enc setBuffer:bPart offset:0 atIndex:0];
                [enc setBuffer:dst offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };
            enc_red(bYq, M * Nq, stq, off_q);
            enc_red(bYk, M * Nk, stk, off_k);
            enc_red(bYv, M * Nv, stv, off_v);
            enc_red(bYg, M * Ng, stg, off_g);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error("qkvg prepack probe GPU failed");
        }
        std::memcpy(h_yq, bYq.contents, (size_t)M * Nq * 2u);
        std::memcpy(h_yk, bYk.contents, (size_t)M * Nk * 2u);
        std::memcpy(h_yv, bYv.contents, (size_t)M * Nv * 2u);
        std::memcpy(h_yg, bYg.contents, (size_t)M * Ng * 2u);
    }
}

void run_prepack_gate_up_probe(MuseGlimmerModel& m, uint32_t M, uint32_t I, uint32_t D,
                               bool is_int4, bool use_v2, int layout_mode, uint32_t splits,
                               const uint16_t* h_x,
                               const uint8_t* h_g_fp4, const uint8_t* h_g_sc, float gsg,
                               const uint8_t* h_u_fp4, const uint8_t* h_u_sc, float gsu,
                               uint16_t* h_y, uint32_t guard_elems, uint16_t canary) {
    auto* impl = MgTestAccess::impl(m);
    if (is_int4) impl->ensure_int4_psos();
    const char* kname = use_v2 ? "mg_nvfp4_gate_up_v2_sg8" : "mg_nvfp4_gate_up_swiglu_sg8_2p";
    id<MTLComputePipelineState> pso = (layout_mode == 0)
        ? (is_int4 ? (use_v2 ? impl->int4_psos.p_gate_up_v2_sg8 : impl->int4_psos.p_gate_up_sg8_2p)
                   : (use_v2 ? impl->p_gate_up_v2_sg8 : impl->p_gate_up_sg8_2p))
        : impl->make_pso_prepack(kname, is_int4, (uint32_t)layout_mode, false);
    if (pso == nil) throw std::runtime_error(std::string("Missing PSO for gate_up prepack probe: ") + kname);
    @autoreleasepool {
        const size_t x_bytes = (size_t)M * (size_t)D * 2u;
        const size_t w_bytes = (size_t)I * (size_t)(D >> 1u);
        const size_t s_bytes = is_int4 ? ((size_t)I * (size_t)(D >> 8u) * 4u) : ((size_t)I * (size_t)(D >> 4u));
        const size_t y_elems = (size_t)M * (size_t)I + (size_t)guard_elems;
        id<MTLBuffer> bX = impl->alloc_shared(x_bytes);
        id<MTLBuffer> bSg = impl->alloc_shared(s_bytes);
        id<MTLBuffer> bSu = impl->alloc_shared(s_bytes);
        id<MTLBuffer> bY = impl->alloc_shared(y_elems * 2u);
        std::memcpy(bX.contents, h_x, x_bytes);
        std::memcpy(bSg.contents, h_g_sc, s_bytes);
        std::memcpy(bSu.contents, h_u_sc, s_bytes);
        std::fill_n((uint16_t*)bY.contents, y_elems, canary);
        id<MTLBuffer> bWg = nil, bWu = nil;
        if (layout_mode == 0) {
            bWg = impl->alloc_shared(w_bytes);
            bWu = impl->alloc_shared(w_bytes);
            std::memcpy(bWg.contents, h_g_fp4, w_bytes);
            std::memcpy(bWu.contents, h_u_fp4, w_bytes);
        } else if (layout_mode == 2) {
            size_t pk_bytes = 0u;
            if (!mg_prepack_compute_bytes(MgPrepackMode::GateUpPair, I, D, is_int4, pk_bytes)) {
                throw std::runtime_error("gate_up pair shape unsupported");
            }
            bWg = impl->alloc_shared(pk_bytes);
            bWu = bWg;
            if (!mg_pack_gate_up_pair(h_g_fp4, h_u_fp4, w_bytes, (uint8_t*)bWg.contents, pk_bytes, I, D, is_int4)) {
                throw std::runtime_error("gate_up pair pack failed");
            }
        } else {
            size_t pk_bytes = 0u;
            if (!mg_prepack_compute_bytes((MgPrepackMode)layout_mode, I, D, is_int4, pk_bytes)) {
                throw std::runtime_error("gate_up prepack shape unsupported");
            }
            bWg = impl->alloc_shared(pk_bytes);
            bWu = impl->alloc_shared(pk_bytes);
            bool okg = (layout_mode == 1)
                ? mg_pack_sg8_32x64(h_g_fp4, w_bytes, (uint8_t*)bWg.contents, pk_bytes, I, D, is_int4)
                : mg_pack_sg8_32x64_sc_int4(h_g_fp4, w_bytes, h_g_sc, s_bytes, (uint8_t*)bWg.contents, pk_bytes, I, D);
            bool oku = (layout_mode == 1)
                ? mg_pack_sg8_32x64(h_u_fp4, w_bytes, (uint8_t*)bWu.contents, pk_bytes, I, D, is_int4)
                : mg_pack_sg8_32x64_sc_int4(h_u_fp4, w_bytes, h_u_sc, s_bytes, (uint8_t*)bWu.contents, pk_bytes, I, D);
            if (!okg || !oku) throw std::runtime_error("gate_up prepack pack failed");
        }
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bWg offset:0 atIndex:1];
        [enc setBuffer:bSg offset:0 atIndex:2];
        [enc setBuffer:bWu offset:0 atIndex:3];
        [enc setBuffer:bSu offset:0 atIndex:4];
        [enc setBuffer:bY offset:0 atIndex:5];
        if (!use_v2) {
            MgNvfp4GateUpParams gup{M, I, D, gsg, gsu};
            [enc setBytes:&gup length:sizeof(gup) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            const uint32_t half_st = (M * I + 3u) & ~3u;
            const uint32_t split_stride = 2u * half_st;
            id<MTLBuffer> bPart = (splits > 1u)
                ? impl->alloc_private((size_t)splits * (size_t)split_stride * sizeof(float)) : bY;
            MgGateUpV2Params gup{M, I, D, gsg, gsu, splits, half_st, split_stride};
            [enc setBuffer:bPart offset:0 atIndex:6];
            [enc setBytes:&gup length:sizeof(gup) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, 1, splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (splits > 1u) {
                uint32_t n4 = (M * I + 3u) / 4u;
                [enc setComputePipelineState:impl->p_gate_up_splitk_reduce];
                [enc setBuffer:bPart offset:0 atIndex:0];
                [enc setBuffer:bY offset:0 atIndex:1];
                [enc setBytes:&gup length:sizeof(gup) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error("gate_up prepack probe GPU failed");
        }
        std::memcpy(h_y, bY.contents, y_elems * 2u);
    }
}

void run_nvfp4_fast_alu_lut_probe(MuseGlimmerModel& m, bool fast_alu,
                                   uint32_t out_e2m1_bits[16], uint32_t out_e4m3_bits[256],
                                   bool alu_v2 = false, bool alu_v3 = false) {
    auto* impl = MgTestAccess::impl(m);
    @autoreleasepool {
        MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
        bool b5 = fast_alu;
        bool b7 = fast_alu && alu_v2;
        bool b9 = fast_alu && !alu_v2 && alu_v3;
        [cv setConstantValue:&b5 type:MTLDataTypeBool atIndex:5];
        [cv setConstantValue:&b7 type:MTLDataTypeBool atIndex:7];
        [cv setConstantValue:&b9 type:MTLDataTypeBool atIndex:9];
        NSError* err = nil;
        id<MTLFunction> fn = [impl->lib newFunctionWithName:@"mg_test_nvfp4_fast_alu_lut_parity"
                                             constantValues:cv
                                                      error:&err];
        if (!fn) throw std::runtime_error("Missing mg_test_nvfp4_fast_alu_lut_parity");
        id<MTLComputePipelineState> pso = [impl->dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) throw std::runtime_error("PSO failed for mg_test_nvfp4_fast_alu_lut_parity");
        id<MTLBuffer> bE2 = impl->alloc_shared(16u * sizeof(float));
        id<MTLBuffer> bE4 = impl->alloc_shared(256u * sizeof(float));
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bE2 offset:0 atIndex:0];
        [enc setBuffer:bE4 offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error("mg_test_nvfp4_fast_alu_lut_parity GPU failed");
        }
        std::memcpy(out_e2m1_bits, bE2.contents, 16u * sizeof(uint32_t));
        std::memcpy(out_e4m3_bits, bE4.contents, 256u * sizeof(uint32_t));
    }
}

bool read_df2_aux_taps_snapshot(const MuseGlimmerModel& m, std::vector<uint16_t>& out) {
    const auto* impl = MgTestAccess::impl(m);
    if (!impl->b_aux_taps) return false;
    const size_t nbytes = (size_t)impl->b_aux_taps.length;
    @autoreleasepool {
        id<MTLBuffer> tmp = [impl->dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
        if (!tmp) return false;
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:impl->b_aux_taps sourceOffset:0 toBuffer:tmp destinationOffset:0 size:nbytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
        out.resize(nbytes / 2u);
        std::memcpy(out.data(), tmp.contents, out.size() * 2u);
    }
    return true;
}

bool fill_df2_aux_taps_sentinel(MuseGlimmerModel& m, uint16_t bf16_val) {
    auto* impl = MgTestAccess::impl(m);
    if (!impl->b_aux_taps) return false;
    const size_t nbytes = (size_t)impl->b_aux_taps.length;
    std::vector<uint16_t> pat(nbytes / 2u, bf16_val);
    @autoreleasepool {
        id<MTLBuffer> tmp = [impl->dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
        if (!tmp) return false;
        std::memcpy(tmp.contents, pat.data(), nbytes);
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:tmp sourceOffset:0 toBuffer:impl->b_aux_taps destinationOffset:0 size:nbytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
    }
    return true;
}

void run_nvfp4_fast_alu_v2_lut_probe(MuseGlimmerModel& m,
                                     uint32_t out_e2m1_bits[16], uint32_t out_e4m3_bits[256]) {
    run_nvfp4_fast_alu_lut_probe(m, true, out_e2m1_bits, out_e4m3_bits, true, false);
}

void run_nvfp4_fast_alu_v3_lut_probe(MuseGlimmerModel& m,
                                     uint32_t out_e2m1_bits[16], uint32_t out_e4m3_bits[256]) {
    run_nvfp4_fast_alu_lut_probe(m, true, out_e2m1_bits, out_e4m3_bits, false, true);
}

uint32_t get_df2_aux_stride_test(const MuseGlimmerModel& m) {
    return (uint32_t)MgTestAccess::impl(m)->df2_aux_stride;
}

void run_post_norm_e41_direct_probe(
    MuseGlimmerModel& m, bool norm_2bar, bool splitk_kernel, uint32_t D, uint32_t tpg,
    const uint16_t* sub_in, const uint16_t* post_w_in, const uint16_t* res_in,
    const uint16_t* next_w_in, const float* partial_in, uint32_t num_splits,
    int iters, uint16_t* out_res, uint16_t* out_next_norm, uint16_t* out_tap,
    float post_eps, float next_eps, uint32_t next_centered, bool has_tap) {
    auto* impl = MgTestAccess::impl(m);
    @autoreleasepool {
        MgFcSpec spec;
        spec.fc8_norm_2bar = norm_2bar;
        id<MTLComputePipelineState> pso = impl->compile_specialized_pso(
            splitk_kernel ? "mg_splitk_post_norm_res_pre_norm" : "mg_post_norm_res_pre_norm",
            spec, false, true);
        if (!pso) throw std::runtime_error("run_post_norm_e41_direct_probe: missing PSO");
        const size_t nbytes = (size_t)D * 2u;
        const size_t tap_bytes = (size_t)(D + 16u) * 2u;
        id<MTLBuffer> b_sub = [impl->dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pw = [impl->dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_res = [impl->dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_nw = [impl->dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out = [impl->dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tap = [impl->dev newBufferWithLength:tap_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_part = nil;
        std::memcpy(b_pw.contents, post_w_in, nbytes);
        std::memcpy(b_nw.contents, next_w_in, nbytes);
        std::memcpy(b_sub.contents, sub_in, nbytes);
        if (splitk_kernel && partial_in && num_splits > 1u) {
            const size_t pbytes = (size_t)num_splits * (size_t)D * sizeof(float);
            b_part = [impl->dev newBufferWithLength:pbytes options:MTLResourceStorageModeShared];
            std::memcpy(b_part.contents, partial_in, pbytes);
        }
        std::vector<uint16_t> out_prev_r, out_prev_n;
        for (int it = 0; it < std::max(1, iters); ++it) {
            std::memcpy(b_res.contents, res_in, nbytes);
            std::memset(b_out.contents, 0, nbytes);
            if (out_tap) std::memset(b_tap.contents, 0x5A, tap_bytes);
            id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            if (splitk_kernel) {
                MgSplitKPostNormParams spnp{
                    1u, D, num_splits, D, post_eps, next_eps, next_centered, 1u, has_tap ? 1u : 0u, 0u
                };
                [enc setBuffer:(b_part ? b_part : b_sub) offset:0 atIndex:0];
                [enc setBuffer:b_sub offset:0 atIndex:1];
                [enc setBuffer:b_pw offset:0 atIndex:2];
                [enc setBuffer:b_res offset:0 atIndex:3];
                [enc setBuffer:b_nw offset:0 atIndex:4];
                [enc setBuffer:b_out offset:0 atIndex:5];
                [enc setBuffer:b_tap offset:0 atIndex:6];
                [enc setBytes:&spnp length:sizeof(spnp) atIndex:7];
            } else {
                MgPostNormResParams pnp{1u, D, post_eps, next_eps, next_centered};
                [enc setBuffer:b_sub offset:0 atIndex:0];
                [enc setBuffer:b_pw offset:0 atIndex:1];
                [enc setBuffer:b_res offset:0 atIndex:2];
                [enc setBuffer:b_nw offset:0 atIndex:3];
                [enc setBuffer:b_out offset:0 atIndex:4];
                [enc setBytes:&pnp length:sizeof(pnp) atIndex:5];
            }
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error("run_post_norm_e41_direct_probe CB failed");
            }
            std::vector<uint16_t> cr(D), cn(D);
            std::memcpy(cr.data(), b_res.contents, nbytes);
            std::memcpy(cn.data(), b_out.contents, nbytes);
            if (it == 0) {
                out_prev_r = cr;
                out_prev_n = cn;
            } else if (cr != out_prev_r || cn != out_prev_n) {
                throw std::runtime_error("run_post_norm_e41_direct_probe non-deterministic across iterations");
            }
        }
        std::memcpy(out_res, b_res.contents, nbytes);
        std::memcpy(out_next_norm, b_out.contents, nbytes);
        if (out_tap) std::memcpy(out_tap, b_tap.contents, tap_bytes);
    }
}

} // namespace mg_test_internal

void MuseGlimmerModel::run_prepack_microbench(const std::string& out_json_path) {
    impl_->require_tree_idle();
    auto* impl = impl_.get();
    if (impl->layers.empty()) {
        throw std::runtime_error("run_prepack_microbench called with no loaded layers");
    }
    const uint32_t n_layers = (uint32_t)impl->layers.size();
    const uint32_t D = (uint32_t)cfg.hidden_size;
    const uint32_t I = (uint32_t)cfg.intermediate_size;
    const uint32_t Qdim = (uint32_t)cfg.num_attention_heads * (uint32_t)cfg.head_dim;
    const uint32_t KVdim = (uint32_t)cfg.num_key_value_heads * (uint32_t)cfg.head_dim;
    const bool i4 = impl->layers[0].mlp_gate_proj.is_int4;
    if (i4) impl->ensure_int4_psos();

    auto median_of = [](std::vector<double>& v) -> double {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    auto pct_of = [](std::vector<double>& v, double q) -> double {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[std::min(v.size() - 1, (size_t)(q * v.size()))];
    };

    std::ofstream jf(out_json_path);
    if (!jf) throw std::runtime_error("Cannot open --bench-prepack-micro output: " + out_json_path);

    jf << "{\"schema_version\":\"w5.prepack_micro.v1\""
       << ",\"gpu\":\"" << impl->gpu_name << "\""
       << ",\"metal_std\":\"" << (impl->metal4_lib ? "metal4.0" : "metal3.1") << "\""
       << ",\"quant_format\":\"" << impl->quant_format_name() << "\""
       << ",\"opt_profile\":\"" << mg_opt_profile_name(impl->opt_profile_effective) << "\""
       << ",\"verify_v2\":\"" << mg_verify_v2_mode_name(impl->verify_v2_min_m) << "\""
       << ",\"gate_up_sg8\":\"" << mg_gate_up_sg8_mode_name(impl->resolve_gate_up_sg8_variant(i4)) << "\""
       << ",\"df2_loaded\":" << (impl->df2_loaded ? "true" : "false")
       << ",\"n_layers\":" << n_layers
       << ",\"D\":" << D << ",\"I\":" << I << ",\"Qdim\":" << Qdim << ",\"KVdim\":" << KVdim;

    // 1) PSO Diagnosis across M = 1,4,7,8,9 + DF2 B = 8
    jf << ",\"pso_diagnosis\":[";
    bool first_diag = true;
    auto emit_diag = [&](const char* op, uint32_t M, uint32_t N, uint32_t K,
                         const std::string& pso_name, uint32_t splits, double gpu_ms) {
        if (!first_diag) jf << ',';
        first_diag = false;
        jf << "{\"op\":\"" << op << "\",\"M\":" << M << ",\"N\":" << N << ",\"K\":" << K
           << ",\"active_pso\":\"" << pso_name << "\",\"splits\":" << splits
           << ",\"gpu_ms_median\":" << gpu_ms << "}";
    };
    const auto& lw0 = impl->layers[0];
    for (uint32_t M : {1u, 4u, 7u, 8u, 9u}) {
        // Target Gate/Up
        {
            std::string pname = "unknown";
            uint32_t sp = 1u;
            std::vector<double> gs;
            for (int r = 0; r < 7; ++r) {
                impl->reset_trace();
                impl->trace_dispatch = (r == 0);
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    impl->encode_gate_up(enc, M, lw0, I, D);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (r == 0) {
                        if (M <= impl->linear_multi_m_max) pname = (M == 1u) ? "gate_up_swiglu_t1" : "gate_up_swiglu_multi_m";
                        else if (impl->gate_up_sg8_calls > 0) pname = std::string("gate_up_sg8_") + mg_gate_up_sg8_mode_name(impl->resolve_gate_up_sg8_variant(i4));
                        else if (impl->gate_up_v2_sg16_calls > 0) { pname = "gate_up_v2_sg16"; sp = mg_select_v2_gate_up_splits(M, I, D); }
                        else if (impl->gate_up_v2_sg8_calls > 0) { pname = "gate_up_v2_sg8"; sp = mg_select_v2_gate_up_splits(M, I, D); }
                    } else if (r >= 2) {
                        gs.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
                    }
                }
            }
            impl->trace_dispatch = false;
            emit_diag("target_gate_up", M, I, D, pname, sp, median_of(gs));
        }
        // Target QKVG
        {
            std::string pname = "unknown";
            uint32_t sp = 1u;
            std::vector<double> gs;
            for (int r = 0; r < 7; ++r) {
                impl->reset_trace();
                impl->trace_dispatch = (r == 0);
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    impl->encode_qkvg(enc, M, lw0, Qdim, KVdim, D);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (r == 0) {
                        const uint32_t tgt = (Qdim + 31u) / 32u * 2u + (KVdim + 31u) / 32u * 2u;
                        if (M <= impl->linear_multi_m_max) pname = (M == 1u) ? "qkvg_t1" : "qkvg_multi_m";
                        else if (impl->qkvg_v2_sg16_calls > 0) { pname = "qkvg_v2_sg16"; sp = mg_select_v2_linear_tg_splits(M, tgt, D); }
                        else if (impl->qkvg_v2_sg8_calls > 0) { pname = "qkvg_v2_sg8"; sp = mg_select_v2_linear_tg_splits(M, tgt, D); }
                        else if (impl->qkvg_sg8_calls > 0) { pname = "qkvg_sg8"; sp = impl->choose_sg8_splits(tgt, D); }
                    } else if (r >= 2) {
                        gs.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
                    }
                }
            }
            impl->trace_dispatch = false;
            emit_diag("target_qkvg", M, Qdim * 2u + KVdim * 2u, D, pname, sp, median_of(gs));
        }
        // Target MLP Down
        {
            std::string pname = "unknown";
            uint32_t sp = 1u;
            std::vector<double> gs;
            for (int r = 0; r < 7; ++r) {
                impl->reset_trace();
                impl->trace_dispatch = (r == 0);
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    impl->encode_linear(enc, M, impl->d_mlp_act, lw0.mlp_down_proj, impl->d_sub_out,
                                        Impl::LinearCaller::TargetMlpDn);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (r == 0) {
                        const auto mb = Impl::m_bucket(M);
                        const uint32_t tgn = (D + 31u) / 32u;
                        for (size_t lp = 0; lp < (size_t)Impl::LinearPath::Count; ++lp) {
                            if (impl->linear_path_m[lp][mb] > 0) {
                                pname = "linear_path_" + std::to_string(lp);
                                if (lp == (size_t)Impl::LinearPath::V2Sg8SplitK || lp == (size_t)Impl::LinearPath::V2Sg16SplitK) {
                                    sp = mg_select_v2_linear_tg_splits(M, tgn, I);
                                } else if (lp == (size_t)Impl::LinearPath::Sg8SplitK) {
                                    sp = impl->choose_sg8_splits(tgn, I);
                                }
                                break;
                            }
                        }
                    } else if (r >= 2) {
                        gs.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
                    }
                }
            }
            impl->trace_dispatch = false;
            emit_diag("target_mlp_down", M, D, I, pname, sp, median_of(gs));
        }
    }
    if (impl->df2_loaded && !impl->df2_layers.empty()) {
        const auto& dlw0 = impl->df2_layers[0];
        const uint32_t dI = dlw0.gate_proj.N, dD = dlw0.gate_proj.K;
        for (uint32_t B : {4u, 7u, 8u}) {
            std::string pname = "unknown";
            std::vector<double> gs;
            for (int r = 0; r < 7; ++r) {
                impl->reset_trace();
                impl->trace_dispatch = (r == 0);
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    impl->try_encode_df2_gate_up(enc, B, impl->df2_xc, dlw0.gate_proj, dlw0.up_proj,
                                                 impl->df2_mlp_g, dI, dD,
                                                 dlw0.gate_up_pair_packed, dlw0.gate_up_pair_layout);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (r == 0) {
                        const auto sg8v = impl->resolve_gate_up_sg8_variant(dlw0.gate_proj.is_int4);
                        if (impl->gate_up_sg8_variant_calls[(size_t)sg8v] > 0) {
                            pname = std::string("df2_gate_up_sg8_") + mg_gate_up_sg8_mode_name(sg8v);
                        } else if (impl->df2_gate_up_v2_calls > 0) {
                            pname = "df2_gate_up_v2";
                        }
                    } else if (r >= 2) {
                        gs.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
                    }
                }
            }
            impl->trace_dispatch = false;
            emit_diag("df2_gate_up", B, dI, dD, pname, 1u, median_of(gs));
        }
    }
    jf << "]";

    // 2) Gate/Up real-weight microbench: 1-layer repeated (52x L0) vs 52-layer streaming (L0..L51)
    const size_t x_max_bytes = 8u * (size_t)D * 2u;
    id<MTLBuffer> bX = impl->alloc_shared(x_max_bytes);
    {
        uint16_t* xp = static_cast<uint16_t*>(bX.contents);
        uint32_t rng = 0x5A17C0DEu;
        for (size_t i = 0; i < 8u * (size_t)D; ++i) {
            rng = rng * 1664525u + 1013904223u;
            float f = ((float)((int32_t)(rng >> 16) - 32768)) / 65536.0f;
            uint32_t u; std::memcpy(&u, &f, 4);
            xp[i] = (uint16_t)(u >> 16);
        }
    }
    const size_t y_bytes = 8u * (size_t)I * 2u;
    id<MTLBuffer> bY = impl->alloc_shared(y_bytes);
    std::vector<uint16_t> ref_l0[3];
    std::vector<uint16_t> ref_last[3];
    std::vector<uint16_t> ref_v2_l0[3];
    std::vector<uint16_t> ref_v2_last[3];
    const uint32_t Ms[3] = {4u, 7u, 8u};
    const uint32_t max_v2_sp = mg_select_v2_gate_up_splits(8u, I, D);
    const uint32_t max_v2_st = 2u * ((8u * I + 3u) & ~3u);
    id<MTLBuffer> bSk = impl->alloc_private((size_t)std::max(1u, max_v2_sp) * (size_t)max_v2_st * sizeof(float));

    std::vector<MgPrepackMode> layouts = {MgPrepackMode::Off, MgPrepackMode::Sg8_32x64, MgPrepackMode::GateUpPair};
    if (i4) layouts.push_back(MgPrepackMode::Sg8_32x64_Sc);
    const uint64_t logical_w_bytes_52 = (uint64_t)n_layers * 2ull * (uint64_t)I * (uint64_t)(D >> 1u);
    const uint64_t logical_sc_bytes_52 = (uint64_t)n_layers * 2ull *
        (i4 ? ((uint64_t)I * (uint64_t)(D >> 8u) * 4ull) : ((uint64_t)I * (uint64_t)(D >> 4u)));
    const uint64_t logical_total_bytes_52 = logical_w_bytes_52 + logical_sc_bytes_52;

    jf << ",\"gate_up_microbench\":[";
    bool first_mb = true;
    for (MgPrepackMode lm : layouts) {
        const double tp0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
        std::vector<id<MTLBuffer>> tmp_g(n_layers, nil), tmp_u(n_layers, nil);
        uint64_t pack_bytes = 0u;
        double pack_ms = 0.0;
        if (lm != MgPrepackMode::Off) {
            size_t nb = 0u;
            if (!mg_prepack_compute_bytes(lm, I, D, i4, nb)) continue;
            const bool is_pair = (lm == MgPrepackMode::GateUpPair);
            for (uint32_t li = 0; li < n_layers; ++li) {
                tmp_g[li] = impl->alloc_shared(nb);
                if (!is_pair) tmp_u[li] = impl->alloc_shared(nb);
                pack_bytes += is_pair ? (uint64_t)nb : (uint64_t)nb * 2ull;
            }
            std::atomic<uint32_t> next_li{0u};
            std::atomic<bool> pack_ok{true};
            std::vector<std::thread> pool;
            const size_t nt = std::min<size_t>(8u, n_layers);
            for (size_t t = 0; t < nt; ++t) {
                pool.emplace_back([&]() {
                    while (true) {
                        uint32_t li = next_li.fetch_add(1u, std::memory_order_relaxed);
                        if (li >= n_layers) break;
                        const auto& lw = impl->layers[li];
                        const size_t wb = (size_t)lw.mlp_gate_proj.fp4.length;
                        const size_t sb = (size_t)lw.mlp_gate_proj.sc.length;
                        bool ok_li = false;
                        if (is_pair) {
                            ok_li = mg_pack_gate_up_pair((const uint8_t*)lw.mlp_gate_proj.fp4.contents,
                                                         (const uint8_t*)lw.mlp_up_proj.fp4.contents,
                                                         wb, (uint8_t*)tmp_g[li].contents, nb, I, D, i4);
                        } else if (lm == MgPrepackMode::Sg8_32x64) {
                            ok_li = mg_pack_sg8_32x64((const uint8_t*)lw.mlp_gate_proj.fp4.contents, wb,
                                                      (uint8_t*)tmp_g[li].contents, nb, I, D, i4) &&
                                    mg_pack_sg8_32x64((const uint8_t*)lw.mlp_up_proj.fp4.contents, wb,
                                                      (uint8_t*)tmp_u[li].contents, nb, I, D, i4);
                        } else {
                            ok_li = mg_pack_sg8_32x64_sc_int4((const uint8_t*)lw.mlp_gate_proj.fp4.contents, wb,
                                                              (const uint8_t*)lw.mlp_gate_proj.sc.contents, sb,
                                                              (uint8_t*)tmp_g[li].contents, nb, I, D) &&
                                    mg_pack_sg8_32x64_sc_int4((const uint8_t*)lw.mlp_up_proj.fp4.contents, wb,
                                                              (const uint8_t*)lw.mlp_up_proj.sc.contents, sb,
                                                              (uint8_t*)tmp_u[li].contents, nb, I, D);
                        }
                        if (!ok_li) pack_ok.store(false, std::memory_order_relaxed);
                    }
                });
            }
            for (auto& th : pool) th.join();
            if (!pack_ok.load()) {
                throw std::runtime_error("Prepack microbench mg_pack_* failed");
            }
            pack_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - tp0;
        }

        for (int use_v2 = 0; use_v2 < 2; ++use_v2) {
            const char* kname = use_v2 ? "mg_nvfp4_gate_up_v2_sg8" : "mg_nvfp4_gate_up_swiglu_sg8_2p";
            id<MTLComputePipelineState> pso = (lm == MgPrepackMode::Off)
                ? (i4 ? (use_v2 ? impl->int4_psos.p_gate_up_v2_sg8 : impl->int4_psos.p_gate_up_sg8_2p)
                      : (use_v2 ? impl->p_gate_up_v2_sg8 : impl->p_gate_up_sg8_2p))
                : impl->make_pso_prepack(kname, i4, (uint32_t)lm, true);
            if (!pso) continue;

            auto encode_one = [&](id<MTLComputeCommandEncoder> enc, uint32_t li, uint32_t M) {
                const auto& lw = impl->layers[li];
                id<MTLBuffer> wg_b = (lm == MgPrepackMode::Off) ? lw.mlp_gate_proj.fp4 : tmp_g[li];
                id<MTLBuffer> wu_b = (lm == MgPrepackMode::Off) ? lw.mlp_up_proj.fp4
                                   : ((lm == MgPrepackMode::GateUpPair) ? tmp_g[li] : tmp_u[li]);
                [enc setComputePipelineState:pso];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:wg_b offset:0 atIndex:1];
                [enc setBuffer:lw.mlp_gate_proj.sc offset:0 atIndex:2];
                [enc setBuffer:wu_b offset:0 atIndex:3];
                [enc setBuffer:lw.mlp_up_proj.sc offset:0 atIndex:4];
                [enc setBuffer:bY offset:0 atIndex:5];
                if (!use_v2) {
                    MgNvfp4GateUpParams gup{M, I, D, lw.mlp_gate_proj.gscale, lw.mlp_up_proj.gscale};
                    [enc setBytes:&gup length:sizeof(gup) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    uint32_t splits = mg_select_v2_gate_up_splits(M, I, D);
                    if (splits > 1u && impl->p_gate_up_splitk_reduce == nil) splits = 1u;
                    const uint32_t hs = (M * I + 3u) & ~3u;
                    const uint32_t ss = 2u * hs;
                    MgGateUpV2Params gup{M, I, D, lw.mlp_gate_proj.gscale, lw.mlp_up_proj.gscale, splits, hs, ss};
                    [enc setBuffer:(splits > 1u ? bSk : bY) offset:0 atIndex:6];
                    [enc setBytes:&gup length:sizeof(gup) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, 1, splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (splits > 1u) {
                        uint32_t n4 = (M * I + 3u) / 4u;
                        [enc setComputePipelineState:impl->p_gate_up_splitk_reduce];
                        [enc setBuffer:bSk offset:0 atIndex:0];
                        [enc setBuffer:bY offset:0 atIndex:1];
                        [enc setBytes:&gup length:sizeof(gup) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
            };

            for (int mi = 0; mi < 3; ++mi) {
                const uint32_t M = Ms[mi];
                const size_t out_n = (size_t)M * (size_t)I;
                uint64_t mm_l0 = 0u, mm_last = 0u;
                size_t cmp_l0 = 0u, cmp_last = 0u;
                bool have_l0 = false, have_last = false;
                // Correctness check vs row_major on L0 and L_last for all M in {4, 7, 8}
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_one(enc, 0u, M);
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
                        throw std::runtime_error("Prepack microbench Metal command buffer failed (L0 check)");
                    }
                    auto& ref = use_v2 ? ref_v2_l0[mi] : ref_l0[mi];
                    if (lm == MgPrepackMode::Off) {
                        ref.resize(out_n);
                        std::memcpy(ref.data(), bY.contents, out_n * 2u);
                        have_l0 = true;
                        cmp_l0 = out_n;
                    } else if (ref.size() == out_n) {
                        const uint16_t* got = static_cast<const uint16_t*>(bY.contents);
                        for (size_t k = 0; k < out_n; ++k) if (got[k] != ref[k]) ++mm_l0;
                        have_l0 = true;
                        cmp_l0 = out_n;
                    }
                }
                if (n_layers > 1u) {
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        encode_one(enc, n_layers - 1u, M);
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
                            throw std::runtime_error("Prepack microbench Metal command buffer failed (last-layer check)");
                        }
                        auto& ref = use_v2 ? ref_v2_last[mi] : ref_last[mi];
                        if (lm == MgPrepackMode::Off) {
                            ref.resize(out_n);
                            std::memcpy(ref.data(), bY.contents, out_n * 2u);
                            have_last = true;
                            cmp_last = out_n;
                        } else if (ref.size() == out_n) {
                            const uint16_t* got = static_cast<const uint16_t*>(bY.contents);
                            for (size_t k = 0; k < out_n; ++k) if (got[k] != ref[k]) ++mm_last;
                            have_last = true;
                            cmp_last = out_n;
                        }
                    }
                }

                for (int streaming = 0; streaming < 2; ++streaming) {
                    std::vector<double> gpu_ms_v, wall_ms_v;
                    for (int r = 0; r < 25; ++r) {
                        @autoreleasepool {
                            auto tw0 = std::chrono::steady_clock::now();
                            id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            for (uint32_t s = 0; s < n_layers; ++s) {
                                encode_one(enc, streaming ? s : 0u, M);
                            }
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
                                throw std::runtime_error("Prepack microbench Metal command buffer failed (timing)");
                            }
                            auto tw1 = std::chrono::steady_clock::now();
                            if (r >= 5) {
                                gpu_ms_v.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
                                wall_ms_v.push_back(std::chrono::duration<double, std::milli>(tw1 - tw0).count());
                            }
                        }
                    }
                    const double g_med = median_of(gpu_ms_v);
                    const double g_p95 = pct_of(gpu_ms_v, 0.95);
                    const double w_med = median_of(wall_ms_v);
                    const double eff_gb_s = (g_med > 0.0) ? ((double)logical_total_bytes_52 / (g_med * 1e6)) : 0.0;
                    if (!first_mb) jf << ',';
                    first_mb = false;
                    jf << "{\"pso\":\"" << (use_v2 ? "gate_up_v2_sg8" : "gate_up_sg8_2p") << "\""
                       << ",\"layout\":\"" << (lm == MgPrepackMode::Off ? "row_major" : mg_prepack_mode_name(lm)) << "\""
                       << ",\"mode\":\"" << (streaming ? "52layer_streaming" : "1layer_repeated_52x") << "\""
                       << ",\"M\":" << M
                       << ",\"dispatches\":" << n_layers
                       << ",\"gpu_ms_median\":" << g_med
                       << ",\"gpu_ms_p95\":" << g_p95
                       << ",\"wall_ms_median\":" << w_med
                       << ",\"logical_weight_bytes\":" << logical_total_bytes_52
                       << ",\"logical_effective_gb_s\":" << eff_gb_s
                       << ",\"logical_gb_s_note\":\"logical_bytes_div_gpu_time_not_dram_counter\""
                       << ",\"pack_bytes\":" << pack_bytes
                       << ",\"pack_ms\":" << pack_ms
                       << ",\"compared_l0\":" << cmp_l0
                       << ",\"compared_last\":" << cmp_last
                       << ",\"mismatched_l0\":" << (have_l0 ? std::to_string(mm_l0) : "null")
                       << ",\"mismatched_last\":" << (have_last ? std::to_string(mm_last) : "null") << "}";
                }
            }
        }
    }
    jf << "]";

    // 3) Wave 8 E42: LM-Head + Argmax microbenchmark (M in {1,4,7,8,9,16})
    const uint32_t V = (uint32_t)cfg.vocab_size;
    id<MTLBuffer> bX16 = impl->alloc_shared(16u * (size_t)D * 2u);
    {
        uint16_t* xp = static_cast<uint16_t*>(bX16.contents);
        uint32_t rng = 0x13572468u;
        for (size_t i = 0; i < 16u * (size_t)D; ++i) {
            rng = rng * 1664525u + 1013904223u;
            float f = ((float)((int32_t)(rng >> 16) - 32768)) / 65536.0f;
            uint32_t u; std::memcpy(&u, &f, 4);
            xp[i] = (uint16_t)(u >> 16);
        }
    }
    struct StratRec { std::string key; double gpu_ms; double wall_ms; };
    std::vector<StratRec> strat_recs;

    jf << ",\"lm_head_argmax_microbench\":[";
    bool first_lm = true;
    const bool lm_i4 = impl->lm_head.is_int4;
    for (uint32_t M : {1u, 4u, 7u, 8u, 9u, 16u}) {
        if ((size_t)M > std::max<size_t>(16u, (size_t)max_slots)) continue;
        std::vector<int32_t> ref_ids((size_t)M, -1);
        auto run_lm_variant = [&](const char* variant, int mode_kind) {
            id<MTLComputePipelineState> fp = nil;
            const uint32_t num_tiles = (V + 31u) / 32u;
            if (mode_kind == 2) {
                if (impl->p_argmax_split == nil || impl->p_argmax_pairs == nil || V < 64u ||
                    (size_t)M * 64u > impl->d_argmax_cap_elems) return;
            } else if (mode_kind == 3 || mode_kind == 4) {
                if (M < 4u || M > 8u || impl->p_argmax_pairs == nil) return;
                fp = (mode_kind == 3)
                    ? (lm_i4 ? impl->int4_psos.p_lm_sg8_argmax : impl->p_lm_sg8_argmax)
                    : (lm_i4 ? impl->int4_psos.p_lm_v2_sg8_argmax : impl->p_lm_v2_sg8_argmax);
                if (fp == nil || (size_t)M * (size_t)num_tiles > impl->d_argmax_cap_elems) return;
            }
            std::vector<double> gs, ws;
            bool parity_ok = true;
            for (int r = 0; r < 13; ++r) {
                @autoreleasepool {
                    auto tw0 = std::chrono::steady_clock::now();
                    id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    if (mode_kind == 0) {
                        impl->encode_lm_head_buf(enc, bX16, impl->d_logits_f32, M, cfg);
                    } else if (mode_kind == 1) {
                        impl->encode_lm_head_buf(enc, bX16, impl->d_logits_f32, M, cfg);
                        impl->encode_argmax(enc, M, V);
                    } else if (mode_kind == 2) {
                        const uint32_t splits = 64u;
                        impl->encode_lm_head_buf(enc, bX16, impl->d_logits_f32, M, cfg);
                        MgArgmaxSplitParams ap{M, V, splits, 0u};
                        [enc setComputePipelineState:impl->p_argmax_split];
                        [enc setBuffer:impl->d_logits_f32 offset:0 atIndex:0];
                        [enc setBuffer:impl->d_argmax_vals offset:0 atIndex:1];
                        [enc setBuffer:impl->d_argmax_idxs offset:0 atIndex:2];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(splits, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:impl->p_argmax_pairs];
                        [enc setBuffer:impl->d_argmax_vals offset:0 atIndex:0];
                        [enc setBuffer:impl->d_argmax_idxs offset:0 atIndex:1];
                        [enc setBuffer:impl->d_out_ids offset:0 atIndex:2];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (mode_kind == 3 || mode_kind == 4) {
                        MgLmHeadParams lp{M, V, D, impl->lm_head.gscale, cfg.output_multiplier, impl->logit_softcap};
                        [enc setComputePipelineState:fp];
                        [enc setBuffer:bX16 offset:0 atIndex:0];
                        [enc setBuffer:impl->lm_head.fp4 offset:0 atIndex:1];
                        [enc setBuffer:impl->lm_head.sc offset:0 atIndex:2];
                        [enc setBuffer:impl->d_argmax_vals offset:0 atIndex:3];
                        [enc setBuffer:impl->d_argmax_idxs offset:0 atIndex:4];
                        [enc setBytes:&lp length:sizeof(lp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        MgArgmaxSplitParams ap{M, V, num_tiles, 0u};
                        [enc setComputePipelineState:impl->p_argmax_pairs];
                        [enc setBuffer:impl->d_argmax_vals offset:0 atIndex:0];
                        [enc setBuffer:impl->d_argmax_idxs offset:0 atIndex:1];
                        [enc setBuffer:impl->d_out_ids offset:0 atIndex:2];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        throw std::runtime_error(std::string("LM-head argmax microbench failed: ") + variant);
                    }
                    auto tw1 = std::chrono::steady_clock::now();
                    if (r == 0 && mode_kind == 1) {
                        std::memcpy(ref_ids.data(), impl->d_out_ids.contents, (size_t)M * sizeof(int32_t));
                    } else if (r == 0 && mode_kind >= 2) {
                        const int32_t* got = static_cast<const int32_t*>(impl->d_out_ids.contents);
                        for (uint32_t i = 0; i < M; ++i) {
                            if (got[i] != ref_ids[i]) parity_ok = false;
                        }
                    }
                    if (r >= 3) {
                        gs.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
                        ws.push_back(std::chrono::duration<double, std::milli>(tw1 - tw0).count());
                    }
                }
            }
            const double gm = median_of(gs);
            const double wm = median_of(ws);
            if (!first_lm) jf << ',';
            first_lm = false;
            jf << "{\"M\":" << M << ",\"variant\":\"" << variant << "\""
               << ",\"gpu_ms_median\":" << gm << ",\"wall_ms_median\":" << wm
               << ",\"parity_ok\":" << (parity_ok ? "true" : "false") << "}";
            if (mode_kind >= 1 && (M == 1u || M == 4u || M == 7u || M == 8u)) {
                strat_recs.push_back({std::string("T_lm_") + variant + "_M" + std::to_string(M), gm, wm});
            }
        };
        run_lm_variant("lm_only", 0);
        run_lm_variant("legacy_argmax", 1);
        run_lm_variant("split64_argmax", 2);
        run_lm_variant("fused_sg8_argmax", 3);
        run_lm_variant("fused_v2_sg8_argmax", 4);
    }
    jf << "]";

    // 4) Wave 8 E42: T_verify(L) curve at start_pos in {256, 2048}
    const int vocab_i = std::max(2, cfg.vocab_size);
    const int max_kv_fill = std::min(2048, std::max(256, max_seq_len - 32));
    std::vector<int32_t> syn_toks((size_t)max_kv_fill);
    for (int i = 0; i < max_kv_fill; ++i) syn_toks[(size_t)i] = (1000 + i % 5000) % vocab_i;
    int filled_pos = 0;
    while (filled_pos < max_kv_fill) {
        int ch = std::min(std::max(1, max_batch_tokens), max_kv_fill - filled_pos);
        impl->flush_pending_df2_commit();
        std::memcpy(impl->d_tokens.contents, syn_toks.data() + filled_pos, (size_t)ch * sizeof(int32_t));
        impl->run_forward_single_slot(cfg, (uint32_t)ch, (uint32_t)filled_pos, 0u, MgOutputNeed::KvOnly, false, 0u);
        filled_pos += ch;
    }

    jf << ",\"verify_cost_curve\":[";
    bool first_vc = true;
    const std::vector<int> vc_positions = (max_kv_fill >= 2048) ? std::vector<int>{256, 2048} : std::vector<int>{256};
    std::vector<int32_t> vin16(16, 1000 % vocab_i), vout16(16, 0);
    std::vector<std::pair<std::string, std::vector<std::pair<int, double>>>> strat_bands;
    for (int sp : vc_positions) {
        if (sp + 16 >= max_seq_len) continue;
        std::string band = (sp < 1024) ? "<1k" : ((sp < 4096) ? "1k-4k" : ((sp < 12288) ? "4k-12k" : ">=12k"));
        std::vector<std::pair<int, double>> L_ms;
        for (int L : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16}) {
            if (L > std::max(max_slots, 16)) continue;
            for (int i = 0; i < L; ++i) vin16[(size_t)i] = (1234 + i * 7) % vocab_i;
            std::vector<double> gs, ws;
            for (int r = 0; r < 10; ++r) {
                impl->flush_pending_df2_commit();
                impl->gpu_cb_ms = 0.0;
                auto tw0 = std::chrono::steady_clock::now();
                forward_verify_greedy(vin16.data(), L, sp, vout16.data(), 0);
                auto tw1 = std::chrono::steady_clock::now();
                if (r >= 2) {
                    gs.push_back(impl->gpu_cb_ms);
                    ws.push_back(std::chrono::duration<double, std::milli>(tw1 - tw0).count());
                }
            }
            const double gm = median_of(gs);
            const double wm = median_of(ws);
            if (!first_vc) jf << ',';
            first_vc = false;
            jf << "{\"start_pos\":" << sp << ",\"L\":" << L
               << ",\"gpu_cb_ms_median\":" << gm
               << ",\"wall_ms_median\":" << wm
               << ",\"ms_per_tok\":" << (gm / (double)L) << "}";
            strat_recs.push_back({std::string("T_verify_L") + std::to_string(L) + "_pos" + std::to_string(sp), gm, wm});
            L_ms.push_back({L, wm});
        }
        if (!L_ms.empty()) strat_bands.push_back({band, std::move(L_ms)});
    }
    jf << "]";

    // 5) Wave 8 E42: DF2 round breakdown for k in {1,2,3,5,7}
    jf << ",\"df2_round_breakdown\":[";
    bool first_df = true;
    if (impl->df2_loaded && max_kv_fill >= 256 && impl->p_df2_select_top16 != nil) {
        commit_dspark_context(256, 0, 0, 0);
        std::vector<int32_t> dr_ids(16, 0), vo_ids(16, 0);
        for (int k : {1, 2, 3, 5, 7}) {
            if (k >= impl->df2_block || (k + 1) > std::max(max_slots, 16)) continue;
            std::vector<double> dgs, cgs, cws;
            for (int r = 0; r < 10; ++r) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    const int nd = impl->encode_df2_draft_to_topk(enc, cfg, syn_toks[255], 256, k, 0);
                    MgDf2SelectParams sp{(uint32_t)nd, (uint32_t)impl->df2_sel_rank,
                                         (uint32_t)cfg.vocab_size, syn_toks[255], 1u};
                    [enc setComputePipelineState:impl->p_df2_select_top16];
                    [enc setBuffer:impl->df2_top_v offset:0 atIndex:0];
                    [enc setBuffer:impl->df2_top_i offset:0 atIndex:1];
                    [enc setBuffer:impl->df2_h_sel offset:0 atIndex:2];
                    [enc setBuffer:impl->df2_sel_pred_cb offset:0 atIndex:3];
                    [enc setBuffer:impl->df2_sel_succ_cb offset:0 atIndex:4];
                    [enc setBuffer:impl->df2_sel_drafts offset:0 atIndex:5];
                    [enc setBuffer:impl->d_tokens offset:0 atIndex:6];
                    [enc setBuffer:impl->df2_sel_pre_conf offset:0 atIndex:7];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (r >= 2 && cb.GPUEndTime > cb.GPUStartTime) {
                        dgs.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
                    }
                }
            }
            if (impl->gpu_df2_verify_mode == MgGpuDf2VerifyMode::Chained) {
                for (int r = 0; r < 10; ++r) {
                    impl->gpu_cb_ms = 0.0;
                    auto tw0 = std::chrono::steady_clock::now();
                    bool ok_c = draft_and_verify_greedy_round(syn_toks[255], 256, k, dr_ids.data(), vo_ids.data(), 0);
                    auto tw1 = std::chrono::steady_clock::now();
                    if (ok_c && r >= 2) {
                        cgs.push_back(impl->gpu_cb_ms);
                        cws.push_back(std::chrono::duration<double, std::milli>(tw1 - tw0).count());
                    }
                }
            }
            const double dgm = median_of(dgs);
            const double cgm = median_of(cgs);
            const double cwm = median_of(cws);
            if (!first_df) jf << ',';
            first_df = false;
            jf << "{\"k\":" << k
               << ",\"df2_draft_gpu_ms_median\":" << dgm
               << ",\"chained_round_gpu_ms_median\":" << cgm
               << ",\"chained_round_wall_ms_median\":" << cwm << "}";
            strat_recs.push_back({std::string("T_df2_draft_k") + std::to_string(k), dgm, dgm});
            if (!cgs.empty()) {
                strat_recs.push_back({std::string("T_chained_k") + std::to_string(k), cgm, cwm});
            }
        }
    }
    jf << "]";

    jf << ",\"micro_summary\":{";
    for (size_t i = 0; i < strat_recs.size(); ++i) {
        if (i) jf << ',';
        jf << "\"" << strat_recs[i].key << "\":{\"gpu_ms\":" << strat_recs[i].gpu_ms
           << ",\"wall_ms\":" << strat_recs[i].wall_ms << "}";
    }
    jf << "}";

    const std::string qname = impl->quant_format_name();
    const std::string lname = (impl->prepack_eff == MgPrepackMode::Off)
        ? std::string("row_major")
        : std::string(mg_prepack_mode_name(impl->prepack_eff));
    jf << ",\"stratified\":{";
    bool first_st = true;
    auto emit_strat_entry = [&](const std::string& sk, const std::vector<std::pair<int, double>>& L_ms) {
        if (!first_st) jf << ',';
        first_st = false;
        jf << "\"" << sk << "\":{";
        for (size_t j = 0; j < L_ms.size(); ++j) {
            if (j) jf << ',';
            jf << "\"" << L_ms[j].first << "\":" << L_ms[j].second;
        }
        jf << "}";
    };
    for (const auto& [band, L_ms] : strat_bands) {
        emit_strat_entry(qname + "|" + lname + "|" + band, L_ms);
        emit_strat_entry(qname + "|default|" + band, L_ms);
    }
    if (!strat_bands.empty()) {
        emit_strat_entry(qname + "|default|default", strat_bands[0].second);
    }
    jf << "}}\n";
    jf.flush();
    fprintf(stderr, "[warpgrid] Prepack microbench written to %s\n", out_json_path.c_str());
}

}
