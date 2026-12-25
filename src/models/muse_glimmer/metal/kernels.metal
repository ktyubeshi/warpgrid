#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;
#define MG_INL inline __attribute__((always_inline))

constant float kMgE2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

constant bool kMgIsInt4_fc [[function_constant(1)]];
constant bool kMgIsInt4 = is_function_constant_defined(kMgIsInt4_fc) ? kMgIsInt4_fc : false;
constant bool kMgInt4Fast_fc [[function_constant(2)]];
constant bool kMgInt4Fast = is_function_constant_defined(kMgInt4Fast_fc) ? kMgInt4Fast_fc : false;
constant bool kMgInt4Magic_fc [[function_constant(3)]];
constant bool kMgInt4Magic = is_function_constant_defined(kMgInt4Magic_fc) ? kMgInt4Magic_fc : false;
constant uint kMgWeightLayout_fc [[function_constant(4)]];
constant uint kMgWeightLayout = is_function_constant_defined(kMgWeightLayout_fc) ? kMgWeightLayout_fc : 0u;
constant bool kMgNvfp4FastAlu_fc [[function_constant(5)]];
constant bool kMgNvfp4FastAlu = is_function_constant_defined(kMgNvfp4FastAlu_fc) ? kMgNvfp4FastAlu_fc : false;
constant bool kMgInt4SubnormAlu_fc [[function_constant(6)]];
constant bool kMgInt4SubnormAlu = is_function_constant_defined(kMgInt4SubnormAlu_fc) ? kMgInt4SubnormAlu_fc : false;
constant bool kMgNvfp4AluV2_fc [[function_constant(7)]];
constant bool kMgNvfp4AluV2 = is_function_constant_defined(kMgNvfp4AluV2_fc) ? kMgNvfp4AluV2_fc : false;
constant bool kMgNorm2Bar_fc [[function_constant(8)]];
constant bool kMgNorm2Bar = is_function_constant_defined(kMgNorm2Bar_fc) ? kMgNorm2Bar_fc : false;
constant bool kMgNvfp4AluV3_fc [[function_constant(9)]];
constant bool kMgNvfp4AluV3 = is_function_constant_defined(kMgNvfp4AluV3_fc) ? kMgNvfp4AluV3_fc : false;
constant bool kMgLmHeadArgmaxOnly_fc [[function_constant(10)]];
constant bool kMgLmHeadArgmaxOnly = is_function_constant_defined(kMgLmHeadArgmaxOnly_fc) ? kMgLmHeadArgmaxOnly_fc : false;

constant float kMgE4M3Lut[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, 0.0f
};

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

// Single-barrier threadgroup sum.
// SAFETY: Caller MUST NOT reuse `smem` across consecutive calls in the same kernel invocation
// without an intervening barrier (e.g. use distinct `smem1` and `smem2` for two-pass norms).
MG_INL float mg_tg_sum_1bar_noreuse(float v, threadgroup float* smem, uint sg_id, uint lane, uint n_sgs) {
    v = simd_sum(v);
    if (lane == 0u) smem[sg_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (lane < n_sgs) ? smem[lane] : 0.0f;
    return simd_sum(total);
}

// 3-barrier threadgroup sum safe for `smem` reuse across sequential reductions.
MG_INL float mg_tg_sum_3bar(float v, threadgroup float* smem, uint sg_id, uint lane, uint n_sgs) {
    v = simd_sum(v);
    if (lane == 0u) smem[sg_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (sg_id == 0u) {
        total = (lane < n_sgs) ? smem[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0u) smem[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

// Single-use wrapper: safe ONLY when `smem` is written once per threadgroup invocation.
MG_INL float mg_tg_sum_single(float v, threadgroup float* smem, uint sg_id, uint lane, uint n_sgs) {
    if (kMgNorm2Bar) {
        return mg_tg_sum_1bar_noreuse(v, smem, sg_id, lane, n_sgs);
    }
    return mg_tg_sum_3bar(v, smem, sg_id, lane, n_sgs);
}

MG_INL float mg_decode_e4m3_raw_half(uint b) {
    ushort h = ushort(int(short(ushort(b << 8u))) >> 1) & 0xBF80u;
    return ((b & 0x7Fu) == 0x7Fu) ? 0.0f : float(as_type<half>(h));
}

MG_INL float mg_decode_e4m3_u32_raw(uint b) {
    uint mag = b & 0x7Fu;
    uint u = (mag << 7u) | ((b & 0x80u) << 8u);
    return (mag == 0x7Fu) ? 0.0f : float(as_type<half>(ushort(u)));
}

MG_INL float mg_decode_e4m3(uint b) {
    if (!kMgNvfp4FastAlu) return kMgE4M3Lut[b & 0xFFu];
    if (kMgNvfp4AluV2) return mg_decode_e4m3_raw_half(b) * 256.0f;
    if (kMgNvfp4AluV3) return mg_decode_e4m3_u32_raw(b) * 256.0f;
    uint mag = b & 0x7Fu;
    ushort h = ushort((mag << 7u) | ((b & 0x80u) << 8u));
    return (mag == 0x7Fu) ? 0.0f : (float(as_type<half>(h)) * 256.0f);
}

MG_INL float2 mg_decode_e4m3_pair(ushort sp) {
    if (!kMgNvfp4FastAlu) {
        return float2(kMgE4M3Lut[sp & 0xFFu], kMgE4M3Lut[sp >> 8u]);
    }
    if (kMgNvfp4AluV2) {
        ushort2 h = ushort2(short2(short(sp << 8u), short(sp & 0xFF00u)) >> 1) & ushort2(0xBF80u);
        h = select(h, ushort2(0u), (h & ushort2(0x3F80u)) == ushort2(0x3F80u));
        return float2(as_type<half2>(h)) * 256.0f;
    }
    uint p2 = uint(sp & 0x00FFu) | (uint(sp & 0xFF00u) << 8u);
    uint mag2 = p2 & 0x007F007Fu;
    uint h2 = (mag2 << 7u) | ((p2 & 0x00800080u) << 8u);
    float2 v = float2(as_type<half2>(h2)) * 256.0f;
    if ((sp & 0x7Fu) == 0x7Fu) v.x = 0.0f;
    if (((sp >> 8u) & 0x7Fu) == 0x7Fu) v.y = 0.0f;
    return v;
}

MG_INL void mg_unpack16_e2m1_raw(uint w0, uint w1,
                                 thread float4& f0, thread float4& f1,
                                 thread float4& f2, thread float4& f3) {
    float2 a0 = float2(as_type<half2>(ushort2(as_type<short2>(w0 << 12u) >> 3) & ushort2(0x8E00u)));
    float2 a1 = float2(as_type<half2>(ushort2(as_type<short2>(w0 << 8u) >> 3) & ushort2(0x8E00u)));
    float2 a2 = float2(as_type<half2>(ushort2(as_type<short2>(w0 << 4u) >> 3) & ushort2(0x8E00u)));
    float2 a3 = float2(as_type<half2>(ushort2(as_type<short2>(w0) >> 3) & ushort2(0x8E00u)));
    float2 b0 = float2(as_type<half2>(ushort2(as_type<short2>(w1 << 12u) >> 3) & ushort2(0x8E00u)));
    float2 b1 = float2(as_type<half2>(ushort2(as_type<short2>(w1 << 8u) >> 3) & ushort2(0x8E00u)));
    float2 b2 = float2(as_type<half2>(ushort2(as_type<short2>(w1 << 4u) >> 3) & ushort2(0x8E00u)));
    float2 b3 = float2(as_type<half2>(ushort2(as_type<short2>(w1) >> 3) & ushort2(0x8E00u)));
    f0 = float4(a0.x, a1.x, a2.x, a3.x);
    f1 = float4(a0.y, a1.y, a2.y, a3.y);
    f2 = float4(b0.x, b1.x, b2.x, b3.x);
    f3 = float4(b0.y, b1.y, b2.y, b3.y);
}

MG_INL void mg_unpack16_e2m1_v3_raw(uint w0, uint w1,
                                    thread float4& f0, thread float4& f1,
                                    thread float4& f2, thread float4& f3) {
    float2 a0 = float2(as_type<half2>(((w0 << 9u) & 0x0E000E00u) | ((w0 << 12u) & 0x80008000u)));
    float2 a1 = float2(as_type<half2>(((w0 << 5u) & 0x0E000E00u) | ((w0 << 8u)  & 0x80008000u)));
    float2 a2 = float2(as_type<half2>(((w0 << 1u) & 0x0E000E00u) | ((w0 << 4u)  & 0x80008000u)));
    float2 a3 = float2(as_type<half2>(((w0 >> 3u) & 0x0E000E00u) | ( w0         & 0x80008000u)));
    float2 b0 = float2(as_type<half2>(((w1 << 9u) & 0x0E000E00u) | ((w1 << 12u) & 0x80008000u)));
    float2 b1 = float2(as_type<half2>(((w1 << 5u) & 0x0E000E00u) | ((w1 << 8u)  & 0x80008000u)));
    float2 b2 = float2(as_type<half2>(((w1 << 1u) & 0x0E000E00u) | ((w1 << 4u)  & 0x80008000u)));
    float2 b3 = float2(as_type<half2>(((w1 >> 3u) & 0x0E000E00u) | ( w1         & 0x80008000u)));
    f0 = float4(a0.x, a1.x, a2.x, a3.x);
    f1 = float4(a0.y, a1.y, a2.y, a3.y);
    f2 = float4(b0.x, b1.x, b2.x, b3.x);
    f3 = float4(b0.y, b1.y, b2.y, b3.y);
}

MG_INL void mg_unpack16_e2m1_prescaled(uint w0, uint w1, float s,
                                       thread float4& f0, thread float4& f1,
                                       thread float4& f2, thread float4& f3) {
    mg_unpack16_e2m1_raw(w0, w1, f0, f1, f2, f3);
    f0 *= s; f1 *= s; f2 *= s; f3 *= s;
}

MG_INL void mg_unpack16_e2m1_v3_prescaled(uint w0, uint w1, float s,
                                          thread float4& f0, thread float4& f1,
                                          thread float4& f2, thread float4& f3) {
    mg_unpack16_e2m1_v3_raw(w0, w1, f0, f1, f2, f3);
    f0 *= s; f1 *= s; f2 *= s; f3 *= s;
}

MG_INL void mg_unpack16_e2m1_fast(uint w0, uint w1, float scale_mul,
                                  thread float4& f0, thread float4& f1,
                                  thread float4& f2, thread float4& f3) {
    const float s = scale_mul * 16384.0f;
    if (kMgNvfp4AluV2) {
        mg_unpack16_e2m1_prescaled(w0, w1, s, f0, f1, f2, f3);
        return;
    }
    if (kMgNvfp4AluV3) {
        mg_unpack16_e2m1_v3_prescaled(w0, w1, s, f0, f1, f2, f3);
        return;
    }
    uint u0 = w0, u1 = w0 >> 4u, u2 = w0 >> 8u, u3 = w0 >> 12u;
    float2 a0 = float2(as_type<half2>(((u0 & 0x00070007u) << 9u) | ((u0 & 0x00080008u) << 12u)));
    float2 a1 = float2(as_type<half2>(((u1 & 0x00070007u) << 9u) | ((u1 & 0x00080008u) << 12u)));
    float2 a2 = float2(as_type<half2>(((u2 & 0x00070007u) << 9u) | ((u2 & 0x00080008u) << 12u)));
    float2 a3 = float2(as_type<half2>(((u3 & 0x00070007u) << 9u) | ((u3 & 0x00080008u) << 12u)));
    uint v0 = w1, v1 = w1 >> 4u, v2 = w1 >> 8u, v3 = w1 >> 12u;
    float2 b0 = float2(as_type<half2>(((v0 & 0x00070007u) << 9u) | ((v0 & 0x00080008u) << 12u)));
    float2 b1 = float2(as_type<half2>(((v1 & 0x00070007u) << 9u) | ((v1 & 0x00080008u) << 12u)));
    float2 b2 = float2(as_type<half2>(((v2 & 0x00070007u) << 9u) | ((v2 & 0x00080008u) << 12u)));
    float2 b3 = float2(as_type<half2>(((v3 & 0x00070007u) << 9u) | ((v3 & 0x00080008u) << 12u)));
    f0 = float4(a0.x, a1.x, a2.x, a3.x) * s;
    f1 = float4(a0.y, a1.y, a2.y, a3.y) * s;
    f2 = float4(b0.x, b1.x, b2.x, b3.x) * s;
    f3 = float4(b0.y, b1.y, b2.y, b3.y) * s;
}

MG_INL float mg_dot16(uint w0, uint w1, float4 x0, float4 x1, float4 x2, float4 x3) {
    if (kMgNvfp4FastAlu) {
        float4 f0, f1, f2, f3;
        if (kMgNvfp4AluV2) {
            // Caller pre-scales x0..x3 by 16384.0f (bit-exact on normal BF16 |x|<=2^113).
            mg_unpack16_e2m1_raw(w0, w1, f0, f1, f2, f3);
        } else {
            mg_unpack16_e2m1_fast(w0, w1, 1.0f, f0, f1, f2, f3);
        }
        return dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3);
    }
    float4 f0 = float4(kMgE2M1Lut[w0 & 0xFu],         kMgE2M1Lut[(w0 >> 4u) & 0xFu],
                       kMgE2M1Lut[(w0 >> 8u) & 0xFu],  kMgE2M1Lut[(w0 >> 12u) & 0xFu]);
    float4 f1 = float4(kMgE2M1Lut[(w0 >> 16u) & 0xFu], kMgE2M1Lut[(w0 >> 20u) & 0xFu],
                       kMgE2M1Lut[(w0 >> 24u) & 0xFu], kMgE2M1Lut[(w0 >> 28u) & 0xFu]);
    float4 f2 = float4(kMgE2M1Lut[w1 & 0xFu],         kMgE2M1Lut[(w1 >> 4u) & 0xFu],
                       kMgE2M1Lut[(w1 >> 8u) & 0xFu],  kMgE2M1Lut[(w1 >> 12u) & 0xFu]);
    float4 f3 = float4(kMgE2M1Lut[(w1 >> 16u) & 0xFu], kMgE2M1Lut[(w1 >> 20u) & 0xFu],
                       kMgE2M1Lut[(w1 >> 24u) & 0xFu], kMgE2M1Lut[(w1 >> 28u) & 0xFu]);
    return dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3);
}

MG_INL void mg_unpack16_scaled(uint w0, uint w1, float sc,
                               thread float4& f0, thread float4& f1,
                               thread float4& f2, thread float4& f3) {
    if (kMgNvfp4FastAlu) {
        mg_unpack16_e2m1_fast(w0, w1, sc, f0, f1, f2, f3);
        return;
    }
    f0 = float4(kMgE2M1Lut[w0 & 0xFu],         kMgE2M1Lut[(w0 >> 4u) & 0xFu],
                kMgE2M1Lut[(w0 >> 8u) & 0xFu],  kMgE2M1Lut[(w0 >> 12u) & 0xFu]) * sc;
    f1 = float4(kMgE2M1Lut[(w0 >> 16u) & 0xFu], kMgE2M1Lut[(w0 >> 20u) & 0xFu],
                kMgE2M1Lut[(w0 >> 24u) & 0xFu], kMgE2M1Lut[(w0 >> 28u) & 0xFu]) * sc;
    f2 = float4(kMgE2M1Lut[w1 & 0xFu],         kMgE2M1Lut[(w1 >> 4u) & 0xFu],
                kMgE2M1Lut[(w1 >> 8u) & 0xFu],  kMgE2M1Lut[(w1 >> 12u) & 0xFu]) * sc;
    f3 = float4(kMgE2M1Lut[(w1 >> 16u) & 0xFu], kMgE2M1Lut[(w1 >> 20u) & 0xFu],
                kMgE2M1Lut[(w1 >> 24u) & 0xFu], kMgE2M1Lut[(w1 >> 28u) & 0xFu]) * sc;
}

MG_INL void mg_read_sc_off_b16(device const uchar* w_sc, ulong row, uint K, uint g16, float gscale,
                               thread float& sc, thread float& off) {
    if (kMgIsInt4) {
        half2 so = reinterpret_cast<device const half2*>(w_sc)[row * ulong(K >> 8u) + ulong(g16 >> 4u)];
        sc = float(so.x);
        off = float(so.y);
    } else {
        sc = mg_decode_e4m3(w_sc[row * ulong(K >> 4u) + ulong(g16)]) * gscale;
        off = 0.0f;
    }
}

inline void mg_unpack16_int4_fma(uint w0, uint w1, float sc, float bias,
                                 thread float4& f0, thread float4& f1,
                                 thread float4& f2, thread float4& f3) {
    float4 vsc = float4(sc);
    float4 vb = float4(bias);
    f0 = fma(float4(float(w0 & 0xFu),          float((w0 >> 4u) & 0xFu),
                    float((w0 >> 8u) & 0xFu),  float((w0 >> 12u) & 0xFu)), vsc, vb);
    f1 = fma(float4(float((w0 >> 16u) & 0xFu), float((w0 >> 20u) & 0xFu),
                    float((w0 >> 24u) & 0xFu), float((w0 >> 28u) & 0xFu)), vsc, vb);
    f2 = fma(float4(float(w1 & 0xFu),          float((w1 >> 4u) & 0xFu),
                    float((w1 >> 8u) & 0xFu),  float((w1 >> 12u) & 0xFu)), vsc, vb);
    f3 = fma(float4(float((w1 >> 16u) & 0xFu), float((w1 >> 20u) & 0xFu),
                    float((w1 >> 24u) & 0xFu), float((w1 >> 28u) & 0xFu)), vsc, vb);
}

MG_INL void mg_unpack16_q_exact(uint w0, uint w1, float sc, float off,
                                thread float4& f0, thread float4& f1,
                                thread float4& f2, thread float4& f3) {
    if (kMgIsInt4) {
        f0 = (float4(float(w0 & 0xFu),          float((w0 >> 4u) & 0xFu),
                     float((w0 >> 8u) & 0xFu),  float((w0 >> 12u) & 0xFu)) + off) * sc;
        f1 = (float4(float((w0 >> 16u) & 0xFu), float((w0 >> 20u) & 0xFu),
                     float((w0 >> 24u) & 0xFu), float((w0 >> 28u) & 0xFu)) + off) * sc;
        f2 = (float4(float(w1 & 0xFu),          float((w1 >> 4u) & 0xFu),
                     float((w1 >> 8u) & 0xFu),  float((w1 >> 12u) & 0xFu)) + off) * sc;
        f3 = (float4(float((w1 >> 16u) & 0xFu), float((w1 >> 20u) & 0xFu),
                     float((w1 >> 24u) & 0xFu), float((w1 >> 28u) & 0xFu)) + off) * sc;
    } else {
        mg_unpack16_scaled(w0, w1, sc, f0, f1, f2, f3);
    }
}

MG_INL void mg_unpack16_int4_subnorm_fma(uint w0, uint w1, float sc24, float bias,
                                         thread float4& f0, thread float4& f1,
                                         thread float4& f2, thread float4& f3) {
    float2 a0 = float2(as_type<half2>(w0 & 0x000F000Fu));
    float2 a1 = float2(as_type<half2>((w0 >> 4u) & 0x000F000Fu));
    float2 a2 = float2(as_type<half2>((w0 >> 8u) & 0x000F000Fu));
    float2 a3 = float2(as_type<half2>((w0 >> 12u) & 0x000F000Fu));
    float2 b0 = float2(as_type<half2>(w1 & 0x000F000Fu));
    float2 b1 = float2(as_type<half2>((w1 >> 4u) & 0x000F000Fu));
    float2 b2 = float2(as_type<half2>((w1 >> 8u) & 0x000F000Fu));
    float2 b3 = float2(as_type<half2>((w1 >> 12u) & 0x000F000Fu));
    float4 vsc = float4(sc24);
    float4 vb = float4(bias);
    f0 = fma(float4(a0.x, a1.x, a2.x, a3.x), vsc, vb);
    f1 = fma(float4(a0.y, a1.y, a2.y, a3.y), vsc, vb);
    f2 = fma(float4(b0.x, b1.x, b2.x, b3.x), vsc, vb);
    f3 = fma(float4(b0.y, b1.y, b2.y, b3.y), vsc, vb);
}

MG_INL void mg_unpack16_int4_magic_fma(uint w0, uint w1, float sc, float bias,
                                       thread float4& f0, thread float4& f1,
                                       thread float4& f2, thread float4& f3) {
    const half2 kMagic = as_type<half2>(0x64006400u);
    float2 a0 = float2(as_type<half2>((w0 & 0x000F000Fu) | 0x64006400u) - kMagic);
    float2 a1 = float2(as_type<half2>(((w0 >> 4u) & 0x000F000Fu) | 0x64006400u) - kMagic);
    float2 a2 = float2(as_type<half2>(((w0 >> 8u) & 0x000F000Fu) | 0x64006400u) - kMagic);
    float2 a3 = float2(as_type<half2>(((w0 >> 12u) & 0x000F000Fu) | 0x64006400u) - kMagic);
    float2 b0 = float2(as_type<half2>((w1 & 0x000F000Fu) | 0x64006400u) - kMagic);
    float2 b1 = float2(as_type<half2>(((w1 >> 4u) & 0x000F000Fu) | 0x64006400u) - kMagic);
    float2 b2 = float2(as_type<half2>(((w1 >> 8u) & 0x000F000Fu) | 0x64006400u) - kMagic);
    float2 b3 = float2(as_type<half2>(((w1 >> 12u) & 0x000F000Fu) | 0x64006400u) - kMagic);
    float4 vsc = float4(sc);
    float4 vb = float4(bias);
    f0 = fma(float4(a0.x, a1.x, a2.x, a3.x), vsc, vb);
    f1 = fma(float4(a0.y, a1.y, a2.y, a3.y), vsc, vb);
    f2 = fma(float4(b0.x, b1.x, b2.x, b3.x), vsc, vb);
    f3 = fma(float4(b0.y, b1.y, b2.y, b3.y), vsc, vb);
}

MG_INL void mg_unpack16_q(uint w0, uint w1, float sc, float off,
                          thread float4& f0, thread float4& f1,
                          thread float4& f2, thread float4& f3) {
    if (kMgIsInt4 && kMgInt4Fast) {
        if (kMgInt4Magic && kMgInt4SubnormAlu) {
            mg_unpack16_int4_subnorm_fma(w0, w1, sc * 16777216.0f, off * sc, f0, f1, f2, f3);
        } else if (kMgInt4Magic) {
            mg_unpack16_int4_magic_fma(w0, w1, sc, off * sc, f0, f1, f2, f3);
        } else {
            mg_unpack16_int4_fma(w0, w1, sc, off * sc, f0, f1, f2, f3);
        }
    } else {
        mg_unpack16_q_exact(w0, w1, sc, off, f0, f1, f2, f3);
    }
}

MG_INL void mg_unpack16_int4_hoisted_q(uint w0, uint w1, float sc_c, float bias_c,
                                       thread float4& f0, thread float4& f1,
                                       thread float4& f2, thread float4& f3) {
    if (kMgInt4Magic && kMgInt4SubnormAlu) {
        mg_unpack16_int4_subnorm_fma(w0, w1, sc_c, bias_c, f0, f1, f2, f3);
    } else if (kMgInt4Magic) {
        mg_unpack16_int4_magic_fma(w0, w1, sc_c, bias_c, f0, f1, f2, f3);
    } else {
        mg_unpack16_int4_fma(w0, w1, sc_c, bias_c, f0, f1, f2, f3);
    }
}

MG_INL void mg_load_unpack16_hoisted(
    device const uchar* w_fp4, device const uchar* w_sc,
    ulong row, uint K, uint wk, float gscale, ulong w_stride,
    thread uint& cur_g256, thread float& sc_c, thread float& bias_c,
    thread float4& f0, thread float4& f1, thread float4& f2, thread float4& f3)
{
    uint g = wk >> 4u;
    uint2 bw = reinterpret_cast<device const uint2*>(w_fp4 + row * w_stride)[g];
    if (kMgIsInt4 && kMgInt4Fast) {
        uint g256 = wk >> 8u;
        if (g256 != cur_g256) {
            half2 so = reinterpret_cast<device const half2*>(w_sc)[row * ulong(K >> 8u) + ulong(g256)];
            float2 sof = float2(so);
            float sc_raw = sof.x;
            bias_c = sof.y * sc_raw;
            sc_c = (kMgInt4Magic && kMgInt4SubnormAlu) ? (sc_raw * 16777216.0f) : sc_raw;
            cur_g256 = g256;
        }
        mg_unpack16_int4_hoisted_q(bw.x, bw.y, sc_c, bias_c, f0, f1, f2, f3);
    } else if (!kMgIsInt4 && kMgNvfp4FastAlu && kMgNvfp4AluV2) {
        float s = mg_decode_e4m3_raw_half(w_sc[row * ulong(K >> 4u) + ulong(g)]) * (gscale * 4194304.0f);
        mg_unpack16_e2m1_prescaled(bw.x, bw.y, s, f0, f1, f2, f3);
    } else if (!kMgIsInt4 && kMgNvfp4FastAlu && kMgNvfp4AluV3) {
        float s = mg_decode_e4m3_u32_raw(w_sc[row * ulong(K >> 4u) + ulong(g)]) * (gscale * 4194304.0f);
        mg_unpack16_e2m1_v3_prescaled(bw.x, bw.y, s, f0, f1, f2, f3);
    } else {
        float sc = 0.0f, off = 0.0f;
        mg_read_sc_off_b16(w_sc, row, K, g, gscale, sc, off);
        mg_unpack16_q_exact(bw.x, bw.y, sc, off, f0, f1, f2, f3);
    }
}

// Wave 5 E29-E31: Layout-specialized loader exclusively for the 6 SG8 32x64 kernels.
// kMgWeightLayout: 0=row_major, 1=sg8_32x64, 2=gate_up_pair, 3=sg8_32x64_sc (INT4 only).
// Non-SG8 kernels continue calling mg_load_unpack16_hoisted unchanged.
MG_INL void mg_load_unpack16_sg8_layout(
    device const uchar* w_fp4, device const uchar* w_sc,
    uint n0, uint wr, uint K, uint wk, float gscale, ulong w_stride, uint plane,
    thread uint& cur_g256, thread float& sc_c, thread float& bias_c,
    thread float4& f0, thread float4& f1, thread float4& f2, thread float4& f3)
{
    const ulong row = ulong(n0 + wr);
    uint2 bw;
    ulong blk_base = 0ul;
    if (kMgWeightLayout == 1u) {
        const ulong tile_id = ulong(n0 >> 5u) * ulong(K >> 6u) + ulong(wk >> 6u);
        const ulong byte_off = tile_id * 1024ul + ulong(wr) * 32ul + ulong((wk >> 1u) & 31u);
        bw = reinterpret_cast<device const uint2*>(w_fp4 + byte_off)[0];
    } else if (kMgWeightLayout == 2u) {
        const ulong tile_id = ulong(n0 >> 5u) * ulong(K >> 6u) + ulong(wk >> 6u);
        const ulong byte_off = tile_id * 2048ul + ulong(plane) * 1024ul + ulong(wr) * 32ul + ulong((wk >> 1u) & 31u);
        bw = reinterpret_cast<device const uint2*>(w_fp4 + byte_off)[0];
    } else if (kMgWeightLayout == 3u && kMgIsInt4) {
        const ulong blk256_id = ulong(n0 >> 5u) * ulong(K >> 8u) + ulong(wk >> 8u);
        const uint sub_k = (wk >> 6u) & 3u;
        blk_base = blk256_id * 4224ul;
        const ulong byte_off = blk_base + ulong(sub_k) * 1024ul + ulong(wr) * 32ul + ulong((wk >> 1u) & 31u);
        bw = reinterpret_cast<device const uint2*>(w_fp4 + byte_off)[0];
    } else {
        const uint g = wk >> 4u;
        bw = reinterpret_cast<device const uint2*>(w_fp4 + row * w_stride)[g];
    }

    if (kMgIsInt4 && kMgInt4Fast) {
        const uint g256 = wk >> 8u;
        if (g256 != cur_g256) {
            half2 so;
            if (kMgWeightLayout == 3u) {
                so = reinterpret_cast<device const half2*>(w_fp4 + blk_base + 4096ul + ulong(wr) * 4ul)[0];
            } else {
                so = reinterpret_cast<device const half2*>(w_sc)[row * ulong(K >> 8u) + ulong(g256)];
            }
            float2 sof = float2(so);
            float sc_raw = sof.x;
            bias_c = sof.y * sc_raw;
            sc_c = (kMgInt4Magic && kMgInt4SubnormAlu) ? (sc_raw * 16777216.0f) : sc_raw;
            cur_g256 = g256;
        }
        mg_unpack16_int4_hoisted_q(bw.x, bw.y, sc_c, bias_c, f0, f1, f2, f3);
    } else if (!kMgIsInt4 && kMgNvfp4FastAlu && kMgNvfp4AluV2) {
        float s = mg_decode_e4m3_raw_half(w_sc[row * ulong(K >> 4u) + ulong(wk >> 4u)]) * (gscale * 4194304.0f);
        mg_unpack16_e2m1_prescaled(bw.x, bw.y, s, f0, f1, f2, f3);
    } else if (!kMgIsInt4 && kMgNvfp4FastAlu && kMgNvfp4AluV3) {
        float s = mg_decode_e4m3_u32_raw(w_sc[row * ulong(K >> 4u) + ulong(wk >> 4u)]) * (gscale * 4194304.0f);
        mg_unpack16_e2m1_v3_prescaled(bw.x, bw.y, s, f0, f1, f2, f3);
    } else {
        float sc = 0.0f, off = 0.0f;
        if (kMgWeightLayout == 3u && kMgIsInt4) {
            half2 so = reinterpret_cast<device const half2*>(w_fp4 + blk_base + 4096ul + ulong(wr) * 4ul)[0];
            sc = float(so.x);
            off = float(so.y);
        } else {
            mg_read_sc_off_b16(w_sc, row, K, wk >> 4u, gscale, sc, off);
        }
        mg_unpack16_q_exact(bw.x, bw.y, sc, off, f0, f1, f2, f3);
    }
}

MG_INL float mg_dot16_int4_hoisted_q(uint w0, uint w1, float sc_c, float bias_c,
                                     float4 x0, float4 x1, float4 x2, float4 x3) {
    float4 f0, f1, f2, f3;
    mg_unpack16_int4_hoisted_q(w0, w1, sc_c, bias_c, f0, f1, f2, f3);
    return dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3);
}

MG_INL float mg_dot16_q(uint w0, uint w1, float sc, float off,
                        float4 x0, float4 x1, float4 x2, float4 x3) {
    if (kMgIsInt4) {
        float4 f0, f1, f2, f3;
        mg_unpack16_q(w0, w1, sc, off, f0, f1, f2, f3);
        return dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3);
    }
    return mg_dot16(w0, w1, x0, x1, x2, x3) * sc;
}

kernel void mg_embed_norm_nvfp4(
    device const int32_t* tokens [[buffer(0)]],
    device const uchar* w_fp4    [[buffer(1)]],
    device const uchar* w_sc     [[buffer(2)]],
    device bfloat* out           [[buffer(3)]],
    constant MgEmbedParams& p    [[buffer(4)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint tpg                     [[threads_per_threadgroup]])
{
    if (tgid >= p.T) return;
    int32_t tok = tokens[tgid];
    if (tok < 0 || uint32_t(tok) >= p.vocab_size) tok = 0;

    device const uint2* row_fp4 = reinterpret_cast<device const uint2*>(
        w_fp4 + ulong(tok) * ulong(p.D >> 1u));
    device const uchar* row_sc = w_sc + ulong(tok) * ulong(p.D >> 4u);
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out + ulong(tgid) * ulong(p.D));

    uint n_blks = p.D >> 4u;
    float ss = 0.0f;
    for (uint b = tid; b < n_blks; b += tpg) {
        float sc = 0.0f, off = 0.0f;
        if (kMgIsInt4) {
            mg_read_sc_off_b16(w_sc, ulong(tok), p.D, b, p.gscale, sc, off);
        } else {
            sc = mg_decode_e4m3(row_sc[b]) * p.gscale;
        }
        uint2 bw = row_fp4[b];
        float4 f0, f1, f2, f3;
        mg_unpack16_q(bw.x, bw.y, sc, off, f0, f1, f2, f3);
        ss += dot(f0, f0) + dot(f1, f1) + dot(f2, f2) + dot(f3, f3);
        out4[b * 4u + 0u] = bfloat4(f0);
        out4[b * 4u + 1u] = bfloat4(f1);
        out4[b * 4u + 2u] = bfloat4(f2);
        out4[b * 4u + 3u] = bfloat4(f3);
    }
    if (p.eps < 0.0f) return;

    threadgroup float smem[32];
    float total_ss = mg_tg_sum_single(ss, smem, sg_id, lane, tpg >> 5u);
    float inv_rms = rsqrt(total_ss / float(p.D) + p.eps);
    uint n_vec = p.D >> 2u;
    for (uint i = tid; i < n_vec; i += tpg) {
        out4[i] = bfloat4(float4(out4[i]) * inv_rms);
    }
}

kernel void mg_rmsnorm(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w       [[buffer(1)]],
    device bfloat* out           [[buffer(2)]],
    constant MgRmsNormParams& p  [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint tpg                     [[threads_per_threadgroup]])
{
    if (tgid >= p.rows) return;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + ulong(tgid) * ulong(p.D));
    device bfloat4* o4 = reinterpret_cast<device bfloat4*>(out + ulong(tgid) * ulong(p.D));
    uint n4 = p.D >> 2u;

    float ss = 0.0f;
    for (uint i = tid; i < n4; i += tpg) {
        float4 xv = float4(x4[i]);
        ss += dot(xv, xv);
    }
    threadgroup float smem[32];
    float total_ss = mg_tg_sum_single(ss, smem, sg_id, lane, tpg >> 5u);
    float inv_rms = rsqrt(total_ss / float(p.D) + p.eps);

    if (p.has_weight != 0u) {
        device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(w);
        float bias = (p.centered != 0u) ? 1.0f : 0.0f;
        for (uint i = tid; i < n4; i += tpg) {
            float4 xv = float4(x4[i]);
            float4 wv = float4(w4[i]) + bias;
            o4[i] = bfloat4(xv * inv_rms * wv);
        }
    } else {
        for (uint i = tid; i < n4; i += tpg) {
            o4[i] = bfloat4(float4(x4[i]) * inv_rms);
        }
    }
}

kernel void mg_centered_rmsnorm_residual_add(
    device const bfloat* sub_out     [[buffer(0)]],
    device const bfloat* w           [[buffer(1)]],
    device bfloat* residual          [[buffer(2)]],
    constant MgPostNormResParams& p  [[buffer(3)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tpg                         [[threads_per_threadgroup]])
{
    if (tgid >= p.rows) return;
    device const bfloat4* s4 = reinterpret_cast<device const bfloat4*>(sub_out + ulong(tgid) * ulong(p.D));
    device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(w);
    device bfloat4* r4 = reinterpret_cast<device bfloat4*>(residual + ulong(tgid) * ulong(p.D));
    uint n4 = p.D >> 2u;

    float ss = 0.0f;
    for (uint i = tid; i < n4; i += tpg) {
        float4 sv = float4(s4[i]);
        ss += dot(sv, sv);
    }
    threadgroup float smem[32];
    float total_ss = mg_tg_sum_single(ss, smem, sg_id, lane, tpg >> 5u);
    float inv_rms = rsqrt(total_ss / float(p.D) + p.post_eps);

    for (uint i = tid; i < n4; i += tpg) {
        float4 sv = float4(s4[i]);
        float4 wv = float4(w4[i]) + 1.0f;
        float4 rv = float4(r4[i]);
        r4[i] = bfloat4(rv + sv * inv_rms * wv);
    }
}

kernel void mg_post_norm_res_pre_norm(
    device const bfloat* sub_out     [[buffer(0)]],
    device const bfloat* post_w      [[buffer(1)]],
    device bfloat* residual          [[buffer(2)]],
    device const bfloat* next_w      [[buffer(3)]],
    device bfloat* next_norm_out     [[buffer(4)]],
    constant MgPostNormResParams& p  [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tpg                         [[threads_per_threadgroup]])
{
    if (tgid >= p.rows) return;
    device const bfloat4* s4 = reinterpret_cast<device const bfloat4*>(sub_out + ulong(tgid) * ulong(p.D));
    device const bfloat4* pw4 = reinterpret_cast<device const bfloat4*>(post_w);
    device const bfloat4* nw4 = reinterpret_cast<device const bfloat4*>(next_w);
    device bfloat4* r4 = reinterpret_cast<device bfloat4*>(residual + ulong(tgid) * ulong(p.D));
    device bfloat4* n4_out = reinterpret_cast<device bfloat4*>(next_norm_out + ulong(tgid) * ulong(p.D));
    uint n4 = p.D >> 2u;

    if (kMgNorm2Bar && tpg == 256u && n4 <= 2048u) {
        bfloat4 reg_v[8];
        float ss1 = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint i = tid + k * 256u;
            if (i < n4) {
                bfloat4 sb = s4[i];
                reg_v[k] = sb;
                float4 sf = float4(sb);
                ss1 += dot(sf, sf);
            }
        }
        threadgroup float smem1[32];
        threadgroup float smem2[32];
        float total_ss1 = mg_tg_sum_1bar_noreuse(ss1, smem1, sg_id, lane, 8u);
        float inv_rms1 = rsqrt(total_ss1 / float(p.D) + p.post_eps);

        float ss2 = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint i = tid + k * 256u;
            if (i < n4) {
                float4 sv = float4(reg_v[k]);
                float4 pw = float4(pw4[i]) + 1.0f;
                float4 rv = float4(r4[i]);
                bfloat4 updated = bfloat4(rv + sv * inv_rms1 * pw);
                r4[i] = updated;
                reg_v[k] = updated;
                float4 uf = float4(updated);
                ss2 += dot(uf, uf);
            }
        }
        float total_ss2 = mg_tg_sum_1bar_noreuse(ss2, smem2, sg_id, lane, 8u);
        float inv_rms2 = rsqrt(total_ss2 / float(p.D) + p.next_eps);
        float bias = (p.next_centered != 0u) ? 1.0f : 0.0f;

        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint i = tid + k * 256u;
            if (i < n4) {
                float4 uf = float4(reg_v[k]);
                float4 nw = float4(nw4[i]) + bias;
                n4_out[i] = bfloat4(uf * inv_rms2 * nw);
            }
        }
        return;
    }

    float ss1 = 0.0f;
    for (uint i = tid; i < n4; i += tpg) {
        float4 sv = float4(s4[i]);
        ss1 += dot(sv, sv);
    }
    threadgroup float smem1[32];
    threadgroup float smem2[32];
    float total_ss1 = mg_tg_sum_single(ss1, smem1, sg_id, lane, tpg >> 5u);
    float inv_rms1 = rsqrt(total_ss1 / float(p.D) + p.post_eps);

    float ss2 = 0.0f;
    for (uint i = tid; i < n4; i += tpg) {
        float4 sv = float4(s4[i]);
        float4 pw = float4(pw4[i]) + 1.0f;
        float4 rv = float4(r4[i]);
        bfloat4 updated = bfloat4(rv + sv * inv_rms1 * pw);
        r4[i] = updated;
        float4 uf = float4(updated);
        ss2 += dot(uf, uf);
    }
    float total_ss2 = mg_tg_sum_single(ss2, smem2, sg_id, lane, tpg >> 5u);
    float inv_rms2 = rsqrt(total_ss2 / float(p.D) + p.next_eps);
    float bias = (p.next_centered != 0u) ? 1.0f : 0.0f;

    for (uint i = tid; i < n4; i += tpg) {
        float4 uf = float4(r4[i]);
        float4 nw = float4(nw4[i]) + bias;
        n4_out[i] = bfloat4(uf * inv_rms2 * nw);
    }
}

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

[[max_total_threads_per_threadgroup(256)]]
kernel void mg_splitk_post_norm_res_pre_norm(
    device const float* partial       [[buffer(0)]],
    device const bfloat* sub_out      [[buffer(1)]],
    device const bfloat* post_w       [[buffer(2)]],
    device bfloat* residual           [[buffer(3)]],
    device const bfloat* next_w       [[buffer(4)]],
    device bfloat* next_norm_out      [[buffer(5)]],
    device bfloat* tap_out            [[buffer(6)]],
    constant MgSplitKPostNormParams& p [[buffer(7)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    constexpr uint kTpg = 256u;
    constexpr uint kMaxVec = 8u;
    if (tgid >= p.rows) return;
    const uint n4 = p.D >> 2u;
    if (n4 > kTpg * kMaxVec) return;

    const ulong row_vec_off = ulong(tgid) * ulong(n4);
    const ulong stride4 = ulong(p.split_stride >> 2u);
    device const float4* partial4 = reinterpret_cast<device const float4*>(partial);
    device const bfloat4* s4 = reinterpret_cast<device const bfloat4*>(sub_out) + row_vec_off;
    device const bfloat4* pw4 = reinterpret_cast<device const bfloat4*>(post_w);
    device bfloat4* r4 = reinterpret_cast<device bfloat4*>(residual) + row_vec_off;
    device const bfloat4* nw4 = reinterpret_cast<device const bfloat4*>(next_w);
    device bfloat4* n4_out = reinterpret_cast<device bfloat4*>(next_norm_out) + row_vec_off;
    device bfloat4* tap4 = reinterpret_cast<device bfloat4*>(tap_out) + row_vec_off;

    bfloat4 reg_v[kMaxVec];
    float ss1 = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < kMaxVec; ++k) {
        uint i = tid + k * kTpg;
        if (i < n4) {
            bfloat4 sb;
            if (p.num_splits > 1u) {
                float4 sum = float4(0.0f);
                for (uint s = 0u; s < p.num_splits; ++s) {
                    sum += partial4[ulong(s) * stride4 + row_vec_off + ulong(i)];
                }
                // Round to bfloat4 first to stay bit-identical to mg_splitk_reduce_bf16.
                sb = bfloat4(sum);
            } else {
                sb = s4[i];
            }
            reg_v[k] = sb;
            float4 sf = float4(sb);
            ss1 += dot(sf, sf);
        }
    }

    threadgroup float smem[32];
    threadgroup float smem2[32];
    float total_ss1 = mg_tg_sum_single(ss1, smem, sg_id, lane, kTpg >> 5u);
    float inv_rms1 = rsqrt(total_ss1 / float(p.D) + p.post_eps);

    float ss2 = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < kMaxVec; ++k) {
        uint i = tid + k * kTpg;
        if (i < n4) {
            float4 sv = float4(reg_v[k]);
            float4 pw = float4(pw4[i]) + 1.0f;
            float4 rv = float4(r4[i]);
            bfloat4 updated = bfloat4(rv + sv * inv_rms1 * pw);
            r4[i] = updated;
            if (p.has_tap != 0u) tap4[i] = updated;
            reg_v[k] = updated;
            if (p.do_pre_norm != 0u) {
                float4 uf = float4(updated);
                ss2 += dot(uf, uf);
            }
        }
    }
    if (p.do_pre_norm == 0u) return;

    float total_ss2 = mg_tg_sum_single(ss2, smem2, sg_id, lane, kTpg >> 5u);
    float inv_rms2 = rsqrt(total_ss2 / float(p.D) + p.next_eps);
    float bias = (p.next_centered != 0u) ? 1.0f : 0.0f;

    #pragma unroll
    for (uint k = 0u; k < kMaxVec; ++k) {
        uint i = tid + k * kTpg;
        if (i < n4) {
            float4 uf = float4(reg_v[k]);
            float4 nw = float4(nw4[i]) + bias;
            n4_out[i] = bfloat4(uf * inv_rms2 * nw);
        }
    }
}

kernel void mg_test_nvfp4_fast_alu_lut_parity(
    device float* out_e2m1 [[buffer(0)]],
    device float* out_e4m3 [[buffer(1)]],
    uint gid               [[thread_position_in_grid]])
{
    if (gid == 0u) {
        float4 f0, f1, f2, f3;
        uint w0 = 0x76543210u;
        uint w1 = 0xFEDCBA98u;
        if (kMgNvfp4FastAlu) {
            mg_unpack16_e2m1_fast(w0, w1, 1.0f, f0, f1, f2, f3);
        } else {
            mg_unpack16_scaled(w0, w1, 1.0f, f0, f1, f2, f3);
        }
        reinterpret_cast<device float4*>(out_e2m1)[0] = f0;
        reinterpret_cast<device float4*>(out_e2m1)[1] = f1;
        reinterpret_cast<device float4*>(out_e2m1)[2] = f2;
        reinterpret_cast<device float4*>(out_e2m1)[3] = f3;
    }
    if (gid < 256u) {
        out_e4m3[gid] = mg_decode_e4m3(gid);
    }
}

kernel void mg_nvfp4_gemv_t1(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device bfloat* y                 [[buffer(3)]],
    constant MgNvfp4GemvParams& p    [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * 4u + sg_id) * 2u;
    uint row1 = row0 + 1u;
    if (row0 >= p.N) return;

    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    bool ok1 = row1 < p.N;

    device const uint4* w0 = reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0) * w_stride);
    device const ushort* s0 = reinterpret_cast<device const ushort*>(w_sc + ulong(row0) * sc_stride);
    device const uint4* w1 = ok1 ? reinterpret_cast<device const uint4*>(w_fp4 + ulong(row1) * w_stride) : w0;
    device const ushort* s1 = ok1 ? reinterpret_cast<device const ushort*>(w_sc + ulong(row1) * sc_stride) : s0;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);

    uint n_pairs = p.K >> 5u;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        uint xb = pr * 8u;
        uint4 q0 = w0[pr];
        uint4 q1 = ok1 ? w1[pr] : uint4(0u);
        if (kMgIsInt4) {
            half2 so0 = reinterpret_cast<device const half2*>(w_sc)[ulong(row0) * ulong(p.K >> 8u) + ulong(pr >> 3u)];
            half2 so1 = ok1 ? reinterpret_cast<device const half2*>(w_sc)[ulong(row1) * ulong(p.K >> 8u) + ulong(pr >> 3u)] : half2(0.0h);
            float2 sof0 = float2(so0), sof1 = float2(so1);
            float sc0 = sof0.x, off0 = sof0.y;
            float sc1 = sof1.x, off1 = sof1.y;
            float4 xv0 = float4(x4[xb + 0u]), xv1 = float4(x4[xb + 1u]), xv2 = float4(x4[xb + 2u]), xv3 = float4(x4[xb + 3u]);
            if (kMgInt4Fast) {
                float b0 = off0 * sc0, b1 = off1 * sc1;
                float s0c = (kMgInt4Magic && kMgInt4SubnormAlu) ? (sc0 * 16777216.0f) : sc0;
                float s1c = (kMgInt4Magic && kMgInt4SubnormAlu) ? (sc1 * 16777216.0f) : sc1;
                sum0 += mg_dot16_int4_hoisted_q(q0.x, q0.y, s0c, b0, xv0, xv1, xv2, xv3);
                if (ok1) sum1 += mg_dot16_int4_hoisted_q(q1.x, q1.y, s1c, b1, xv0, xv1, xv2, xv3);
                xv0 = float4(x4[xb + 4u]); xv1 = float4(x4[xb + 5u]); xv2 = float4(x4[xb + 6u]); xv3 = float4(x4[xb + 7u]);
                sum0 += mg_dot16_int4_hoisted_q(q0.z, q0.w, s0c, b0, xv0, xv1, xv2, xv3);
                if (ok1) sum1 += mg_dot16_int4_hoisted_q(q1.z, q1.w, s1c, b1, xv0, xv1, xv2, xv3);
            } else {
                sum0 += mg_dot16_q(q0.x, q0.y, sc0, off0, xv0, xv1, xv2, xv3);
                if (ok1) sum1 += mg_dot16_q(q1.x, q1.y, sc1, off1, xv0, xv1, xv2, xv3);
                xv0 = float4(x4[xb + 4u]); xv1 = float4(x4[xb + 5u]); xv2 = float4(x4[xb + 6u]); xv3 = float4(x4[xb + 7u]);
                sum0 += mg_dot16_q(q0.z, q0.w, sc0, off0, xv0, xv1, xv2, xv3);
                if (ok1) sum1 += mg_dot16_q(q1.z, q1.w, sc1, off1, xv0, xv1, xv2, xv3);
            }
        } else {
            ushort sc0 = s0[pr];
            ushort sc1 = ok1 ? s1[pr] : 0u;
            float2 dsc0 = mg_decode_e4m3_pair(sc0);
            float2 dsc1 = ok1 ? mg_decode_e4m3_pair(sc1) : float2(0.0f);
            float4 xv0 = float4(x4[xb + 0u]);
            float4 xv1 = float4(x4[xb + 1u]);
            float4 xv2 = float4(x4[xb + 2u]);
            float4 xv3 = float4(x4[xb + 3u]);
            if (kMgNvfp4FastAlu && kMgNvfp4AluV2) {
                xv0 *= 16384.0f; xv1 *= 16384.0f; xv2 *= 16384.0f; xv3 *= 16384.0f;
            }
            sum0 = fma(mg_dot16(q0.x, q0.y, xv0, xv1, xv2, xv3), dsc0.x, sum0);
            if (ok1) sum1 = fma(mg_dot16(q1.x, q1.y, xv0, xv1, xv2, xv3), dsc1.x, sum1);

            xv0 = float4(x4[xb + 4u]);
            xv1 = float4(x4[xb + 5u]);
            xv2 = float4(x4[xb + 6u]);
            xv3 = float4(x4[xb + 7u]);
            if (kMgNvfp4FastAlu && kMgNvfp4AluV2) {
                xv0 *= 16384.0f; xv1 *= 16384.0f; xv2 *= 16384.0f; xv3 *= 16384.0f;
            }
            sum0 = fma(mg_dot16(q0.z, q0.w, xv0, xv1, xv2, xv3), dsc0.y, sum0);
            if (ok1) sum1 = fma(mg_dot16(q1.z, q1.w, xv0, xv1, xv2, xv3), dsc1.y, sum1);
        }
    }

    sum0 = simd_sum(sum0) * p.gscale;
    if (lane == 0u) y[row0] = bfloat(sum0);
    if (ok1) {
        sum1 = simd_sum(sum1) * p.gscale;
        if (lane == 0u) y[row1] = bfloat(sum1);
    }
}

// The source fallback compiles several models in one translation unit.
// Both kernels specialize a uint at index 0, separately for each function.
// Declare the index once. Standalone libraries keep their original names.
#ifndef WARPGRID_METAL_UINT_FC0
constant uint kMgMultiM [[function_constant(0)]];
#define WARPGRID_METAL_UINT_FC0 kMgMultiM
#else
#define kMgMultiM WARPGRID_METAL_UINT_FC0
#endif

inline float4 mg_unpack4(uint w16, float sc) {
    if (kMgNvfp4FastAlu) {
        if (kMgNvfp4AluV2) {
            uint p02 = (w16 & 0x000Fu) | ((w16 & 0x0F00u) << 8u);
            uint p13 = ((w16 >> 4u) & 0x000Fu) | ((w16 & 0xF000u) << 4u);
            float2 a = float2(as_type<half2>(ushort2(as_type<short2>(p02 << 12u) >> 3) & ushort2(0x8E00u)));
            float2 b = float2(as_type<half2>(ushort2(as_type<short2>(p13 << 12u) >> 3) & ushort2(0x8E00u)));
            return float4(a.x, b.x, a.y, b.y) * (sc * 16384.0f);
        }
        uint p02 = (w16 & 0x000Fu) | ((w16 & 0x0F00u) << 8u);
        uint p13 = ((w16 >> 4u) & 0x000Fu) | ((w16 & 0xF000u) << 4u);
        float2 a = float2(as_type<half2>(((p02 & 0x00070007u) << 9u) | ((p02 & 0x00080008u) << 12u)));
        float2 b = float2(as_type<half2>(((p13 & 0x00070007u) << 9u) | ((p13 & 0x00080008u) << 12u)));
        return float4(a.x, b.x, a.y, b.y) * (sc * 16384.0f);
    }
    return float4(kMgE2M1Lut[w16 & 0xFu],         kMgE2M1Lut[(w16 >> 4u) & 0xFu],
                  kMgE2M1Lut[(w16 >> 8u) & 0xFu], kMgE2M1Lut[(w16 >> 12u) & 0xFu]) * sc;
}

inline void mg_dot16_multi_m_q(
    uint w0, uint w1, float sc, float off,
    device const bfloat* x, ulong K_u, ulong off_x,
    thread float& s0, thread float& s1, thread float& s2, thread float& s3,
    thread float& s4, thread float& s5, thread float& s6, thread float& s7);

MG_INL void mg_dot4_multi_m(
    uint w16, float sc,
    device const bfloat* x, ulong K_u, ulong oq,
    thread float& s0, thread float& s1, thread float& s2, thread float& s3,
    thread float& s4, thread float& s5, thread float& s6, thread float& s7)
{
    float4 fv = mg_unpack4(w16, sc);
    s0 += dot(fv, float4(*reinterpret_cast<device const bfloat4*>(x + oq)));
    if (kMgMultiM > 1u) s1 += dot(fv, float4(*reinterpret_cast<device const bfloat4*>(x + K_u + oq)));
    if (kMgMultiM > 2u) s2 += dot(fv, float4(*reinterpret_cast<device const bfloat4*>(x + 2u * K_u + oq)));
    if (kMgMultiM > 3u) s3 += dot(fv, float4(*reinterpret_cast<device const bfloat4*>(x + 3u * K_u + oq)));
    if (kMgMultiM > 4u) s4 += dot(fv, float4(*reinterpret_cast<device const bfloat4*>(x + 4u * K_u + oq)));
    if (kMgMultiM > 5u) s5 += dot(fv, float4(*reinterpret_cast<device const bfloat4*>(x + 5u * K_u + oq)));
    if (kMgMultiM > 6u) s6 += dot(fv, float4(*reinterpret_cast<device const bfloat4*>(x + 6u * K_u + oq)));
    if (kMgMultiM > 7u) s7 += dot(fv, float4(*reinterpret_cast<device const bfloat4*>(x + 7u * K_u + oq)));
}

MG_INL void mg_dot16_multi_m(
    uint w0, uint w1, float sc,
    device const bfloat* x, ulong K_u, ulong off,
    thread float& s0, thread float& s1, thread float& s2, thread float& s3,
    thread float& s4, thread float& s5, thread float& s6, thread float& s7)
{
    if (kMgNvfp4FastAlu && kMgNvfp4AluV2) {
        float4 f0, f1, f2, f3;
        mg_unpack16_e2m1_prescaled(w0, w1, sc * 16384.0f, f0, f1, f2, f3);
        device const bfloat* px = x + off;
        s0 += dot(f0, float4(*reinterpret_cast<device const bfloat4*>(px + 0u)));
        s0 += dot(f1, float4(*reinterpret_cast<device const bfloat4*>(px + 4u)));
        s0 += dot(f2, float4(*reinterpret_cast<device const bfloat4*>(px + 8u)));
        s0 += dot(f3, float4(*reinterpret_cast<device const bfloat4*>(px + 12u)));
        if (kMgMultiM > 1u) { px = x + K_u + off; s1 += dot(f0, float4(*reinterpret_cast<device const bfloat4*>(px + 0u))); s1 += dot(f1, float4(*reinterpret_cast<device const bfloat4*>(px + 4u))); s1 += dot(f2, float4(*reinterpret_cast<device const bfloat4*>(px + 8u))); s1 += dot(f3, float4(*reinterpret_cast<device const bfloat4*>(px + 12u))); }
        if (kMgMultiM > 2u) { px = x + 2u * K_u + off; s2 += dot(f0, float4(*reinterpret_cast<device const bfloat4*>(px + 0u))); s2 += dot(f1, float4(*reinterpret_cast<device const bfloat4*>(px + 4u))); s2 += dot(f2, float4(*reinterpret_cast<device const bfloat4*>(px + 8u))); s2 += dot(f3, float4(*reinterpret_cast<device const bfloat4*>(px + 12u))); }
        if (kMgMultiM > 3u) { px = x + 3u * K_u + off; s3 += dot(f0, float4(*reinterpret_cast<device const bfloat4*>(px + 0u))); s3 += dot(f1, float4(*reinterpret_cast<device const bfloat4*>(px + 4u))); s3 += dot(f2, float4(*reinterpret_cast<device const bfloat4*>(px + 8u))); s3 += dot(f3, float4(*reinterpret_cast<device const bfloat4*>(px + 12u))); }
        if (kMgMultiM > 4u) { px = x + 4u * K_u + off; s4 += dot(f0, float4(*reinterpret_cast<device const bfloat4*>(px + 0u))); s4 += dot(f1, float4(*reinterpret_cast<device const bfloat4*>(px + 4u))); s4 += dot(f2, float4(*reinterpret_cast<device const bfloat4*>(px + 8u))); s4 += dot(f3, float4(*reinterpret_cast<device const bfloat4*>(px + 12u))); }
        if (kMgMultiM > 5u) { px = x + 5u * K_u + off; s5 += dot(f0, float4(*reinterpret_cast<device const bfloat4*>(px + 0u))); s5 += dot(f1, float4(*reinterpret_cast<device const bfloat4*>(px + 4u))); s5 += dot(f2, float4(*reinterpret_cast<device const bfloat4*>(px + 8u))); s5 += dot(f3, float4(*reinterpret_cast<device const bfloat4*>(px + 12u))); }
        if (kMgMultiM > 6u) { px = x + 6u * K_u + off; s6 += dot(f0, float4(*reinterpret_cast<device const bfloat4*>(px + 0u))); s6 += dot(f1, float4(*reinterpret_cast<device const bfloat4*>(px + 4u))); s6 += dot(f2, float4(*reinterpret_cast<device const bfloat4*>(px + 8u))); s6 += dot(f3, float4(*reinterpret_cast<device const bfloat4*>(px + 12u))); }
        if (kMgMultiM > 7u) { px = x + 7u * K_u + off; s7 += dot(f0, float4(*reinterpret_cast<device const bfloat4*>(px + 0u))); s7 += dot(f1, float4(*reinterpret_cast<device const bfloat4*>(px + 4u))); s7 += dot(f2, float4(*reinterpret_cast<device const bfloat4*>(px + 8u))); s7 += dot(f3, float4(*reinterpret_cast<device const bfloat4*>(px + 12u))); }
        return;
    }
    mg_dot4_multi_m(w0 & 0xFFFFu, sc, x, K_u, off + 0u,  s0, s1, s2, s3, s4, s5, s6, s7);
    mg_dot4_multi_m(w0 >> 16u,    sc, x, K_u, off + 4u,  s0, s1, s2, s3, s4, s5, s6, s7);
    mg_dot4_multi_m(w1 & 0xFFFFu, sc, x, K_u, off + 8u,  s0, s1, s2, s3, s4, s5, s6, s7);
    mg_dot4_multi_m(w1 >> 16u,    sc, x, K_u, off + 12u, s0, s1, s2, s3, s4, s5, s6, s7);
}

MG_INL void mg_dot16_multi_m_q(
    uint w0, uint w1, float sc, float off,
    device const bfloat* x, ulong K_u, ulong off_x,
    thread float& s0, thread float& s1, thread float& s2, thread float& s3,
    thread float& s4, thread float& s5, thread float& s6, thread float& s7)
{
    if (kMgIsInt4) {
        float4 f0, f1, f2, f3;
        mg_unpack16_q(w0, w1, sc, off, f0, f1, f2, f3);
        device const bfloat* px = x + off_x;
        s0 += dot(f0, float4(*reinterpret_cast<device const bfloat4*>(px + 0u))) +
              dot(f1, float4(*reinterpret_cast<device const bfloat4*>(px + 4u))) +
              dot(f2, float4(*reinterpret_cast<device const bfloat4*>(px + 8u))) +
              dot(f3, float4(*reinterpret_cast<device const bfloat4*>(px + 12u)));
        if (kMgMultiM > 1u) { px = x + K_u + off_x; s1 += dot(f0, float4(*reinterpret_cast<device const bfloat4*>(px + 0u))) + dot(f1, float4(*reinterpret_cast<device const bfloat4*>(px + 4u))) + dot(f2, float4(*reinterpret_cast<device const bfloat4*>(px + 8u))) + dot(f3, float4(*reinterpret_cast<device const bfloat4*>(px + 12u))); }
        if (kMgMultiM > 2u) { px = x + 2u * K_u + off_x; s2 += dot(f0, float4(*reinterpret_cast<device const bfloat4*>(px + 0u))) + dot(f1, float4(*reinterpret_cast<device const bfloat4*>(px + 4u))) + dot(f2, float4(*reinterpret_cast<device const bfloat4*>(px + 8u))) + dot(f3, float4(*reinterpret_cast<device const bfloat4*>(px + 12u))); }
        if (kMgMultiM > 3u) { px = x + 3u * K_u + off_x; s3 += dot(f0, float4(*reinterpret_cast<device const bfloat4*>(px + 0u))) + dot(f1, float4(*reinterpret_cast<device const bfloat4*>(px + 4u))) + dot(f2, float4(*reinterpret_cast<device const bfloat4*>(px + 8u))) + dot(f3, float4(*reinterpret_cast<device const bfloat4*>(px + 12u))); }
        if (kMgMultiM > 4u) { px = x + 4u * K_u + off_x; s4 += dot(f0, float4(*reinterpret_cast<device const bfloat4*>(px + 0u))) + dot(f1, float4(*reinterpret_cast<device const bfloat4*>(px + 4u))) + dot(f2, float4(*reinterpret_cast<device const bfloat4*>(px + 8u))) + dot(f3, float4(*reinterpret_cast<device const bfloat4*>(px + 12u))); }
        if (kMgMultiM > 5u) { px = x + 5u * K_u + off_x; s5 += dot(f0, float4(*reinterpret_cast<device const bfloat4*>(px + 0u))) + dot(f1, float4(*reinterpret_cast<device const bfloat4*>(px + 4u))) + dot(f2, float4(*reinterpret_cast<device const bfloat4*>(px + 8u))) + dot(f3, float4(*reinterpret_cast<device const bfloat4*>(px + 12u))); }
        if (kMgMultiM > 6u) { px = x + 6u * K_u + off_x; s6 += dot(f0, float4(*reinterpret_cast<device const bfloat4*>(px + 0u))) + dot(f1, float4(*reinterpret_cast<device const bfloat4*>(px + 4u))) + dot(f2, float4(*reinterpret_cast<device const bfloat4*>(px + 8u))) + dot(f3, float4(*reinterpret_cast<device const bfloat4*>(px + 12u))); }
        if (kMgMultiM > 7u) { px = x + 7u * K_u + off_x; s7 += dot(f0, float4(*reinterpret_cast<device const bfloat4*>(px + 0u))) + dot(f1, float4(*reinterpret_cast<device const bfloat4*>(px + 4u))) + dot(f2, float4(*reinterpret_cast<device const bfloat4*>(px + 8u))) + dot(f3, float4(*reinterpret_cast<device const bfloat4*>(px + 12u))); }
    } else {
        mg_dot16_multi_m(w0, w1, sc, x, K_u, off_x, s0, s1, s2, s3, s4, s5, s6, s7);
    }
}

kernel void mg_nvfp4_gemv_multi_m(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device bfloat* y                 [[buffer(3)]],
    constant MgNvfp4GemvParams& p    [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + sg_id;
    if (row >= p.N) return;

    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    device const uint4* wr = reinterpret_cast<device const uint4*>(w_fp4 + ulong(row) * w_stride);
    device const ushort* sr = reinterpret_cast<device const ushort*>(w_sc + ulong(row) * sc_stride);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    uint n_pairs = p.K >> 5u;
    ulong K_u = ulong(p.K);
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        uint4 qw = wr[pr];
        ulong off0 = ulong(pr) * 32u;
        if (kMgIsInt4) {
            half2 so = reinterpret_cast<device const half2*>(w_sc)[ulong(row) * ulong(p.K >> 8u) + ulong(pr >> 3u)];
            float2 sof = float2(so);
            float sc = sof.x, off_q = sof.y;
            mg_dot16_multi_m_q(qw.x, qw.y, sc, off_q, x, K_u, off0, s0, s1, s2, s3, s4, s5, s6, s7);
            mg_dot16_multi_m_q(qw.z, qw.w, sc, off_q, x, K_u, off0 + 16u, s0, s1, s2, s3, s4, s5, s6, s7);
        } else {
            float2 dsp = mg_decode_e4m3_pair(sr[pr]);
            mg_dot16_multi_m(qw.x, qw.y, dsp.x, x, K_u, off0, s0, s1, s2, s3, s4, s5, s6, s7);
            mg_dot16_multi_m(qw.z, qw.w, dsp.y, x, K_u, off0 + 16u, s0, s1, s2, s3, s4, s5, s6, s7);
        }
    }

    ulong N_u = ulong(p.N);
    s0 = simd_sum(s0) * p.gscale; if (lane == 0u) y[row] = bfloat(s0);
    if (kMgMultiM > 1u) { s1 = simd_sum(s1) * p.gscale; if (lane == 0u) y[N_u + row] = bfloat(s1); }
    if (kMgMultiM > 2u) { s2 = simd_sum(s2) * p.gscale; if (lane == 0u) y[2u * N_u + row] = bfloat(s2); }
    if (kMgMultiM > 3u) { s3 = simd_sum(s3) * p.gscale; if (lane == 0u) y[3u * N_u + row] = bfloat(s3); }
    if (kMgMultiM > 4u) { s4 = simd_sum(s4) * p.gscale; if (lane == 0u) y[4u * N_u + row] = bfloat(s4); }
    if (kMgMultiM > 5u) { s5 = simd_sum(s5) * p.gscale; if (lane == 0u) y[5u * N_u + row] = bfloat(s5); }
    if (kMgMultiM > 6u) { s6 = simd_sum(s6) * p.gscale; if (lane == 0u) y[6u * N_u + row] = bfloat(s6); }
    if (kMgMultiM > 7u) { s7 = simd_sum(s7) * p.gscale; if (lane == 0u) y[7u * N_u + row] = bfloat(s7); }
}

kernel void mg_nvfp4_gemv_qkvg_t1(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wq_fp4       [[buffer(1)]],
    device const uchar* wq_sc        [[buffer(2)]],
    device bfloat* yq                [[buffer(3)]],
    device const uchar* wk_fp4       [[buffer(4)]],
    device const uchar* wk_sc        [[buffer(5)]],
    device bfloat* yk                [[buffer(6)]],
    device const uchar* wv_fp4       [[buffer(7)]],
    device const uchar* wv_sc        [[buffer(8)]],
    device bfloat* yv                [[buffer(9)]],
    device const uchar* wg_fp4       [[buffer(10)]],
    device const uchar* wg_sc        [[buffer(11)]],
    device bfloat* yg                [[buffer(12)]],
    constant MgNvfp4QkvgParams& p    [[buffer(13)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint total_N = p.Nq + p.Nk + p.Nv + p.Ng;
    uint gr0 = (tgid * 4u + sg_id) * 2u;
    uint gr1 = gr0 + 1u;
    if (gr0 >= total_N) return;

    device const uchar* wf0 = nullptr; device const uchar* ws0 = nullptr;
    device bfloat* yd0 = nullptr; float gs0 = 0.0f; uint lr0 = 0u;
    if (gr0 < p.Nq) {
        wf0 = wq_fp4; ws0 = wq_sc; yd0 = yq; gs0 = p.gsq; lr0 = gr0;
    } else if (gr0 < p.Nq + p.Nk) {
        wf0 = wk_fp4; ws0 = wk_sc; yd0 = yk; gs0 = p.gsk; lr0 = gr0 - p.Nq;
    } else if (gr0 < p.Nq + p.Nk + p.Nv) {
        wf0 = wv_fp4; ws0 = wv_sc; yd0 = yv; gs0 = p.gsv; lr0 = gr0 - p.Nq - p.Nk;
    } else {
        wf0 = wg_fp4; ws0 = wg_sc; yd0 = yg; gs0 = p.gsg; lr0 = gr0 - p.Nq - p.Nk - p.Nv;
    }

    bool ok1 = gr1 < total_N;
    device const uchar* wf1 = wf0; device const uchar* ws1 = ws0;
    device bfloat* yd1 = yd0; float gs1 = gs0; uint lr1 = lr0;
    if (ok1) {
        if (gr1 < p.Nq) {
            wf1 = wq_fp4; ws1 = wq_sc; yd1 = yq; gs1 = p.gsq; lr1 = gr1;
        } else if (gr1 < p.Nq + p.Nk) {
            wf1 = wk_fp4; ws1 = wk_sc; yd1 = yk; gs1 = p.gsk; lr1 = gr1 - p.Nq;
        } else if (gr1 < p.Nq + p.Nk + p.Nv) {
            wf1 = wv_fp4; ws1 = wv_sc; yd1 = yv; gs1 = p.gsv; lr1 = gr1 - p.Nq - p.Nk;
        } else {
            wf1 = wg_fp4; ws1 = wg_sc; yd1 = yg; gs1 = p.gsg; lr1 = gr1 - p.Nq - p.Nk - p.Nv;
        }
    }

    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    device const uint4* w0 = reinterpret_cast<device const uint4*>(wf0 + ulong(lr0) * w_stride);
    device const ushort* s0 = reinterpret_cast<device const ushort*>(ws0 + ulong(lr0) * sc_stride);
    device const uint4* w1 = reinterpret_cast<device const uint4*>(wf1 + ulong(lr1) * w_stride);
    device const ushort* s1 = reinterpret_cast<device const ushort*>(ws1 + ulong(lr1) * sc_stride);
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);

    uint n_pairs = p.K >> 5u;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        uint xb = pr * 8u;
        float4 xv0 = float4(x4[xb + 0u]);
        float4 xv1 = float4(x4[xb + 1u]);
        float4 xv2 = float4(x4[xb + 2u]);
        float4 xv3 = float4(x4[xb + 3u]);
        float4 xv4 = float4(x4[xb + 4u]);
        float4 xv5 = float4(x4[xb + 5u]);
        float4 xv6 = float4(x4[xb + 6u]);
        float4 xv7 = float4(x4[xb + 7u]);

        uint4 q0 = w0[pr];
        if (kMgIsInt4) {
            half2 so0 = reinterpret_cast<device const half2*>(ws0)[ulong(lr0) * ulong(p.K >> 8u) + ulong(pr >> 3u)];
            float2 sof0 = float2(so0);
            float sc0 = sof0.x, off0 = sof0.y;
            if (kMgInt4Fast) {
                float b0 = off0 * sc0;
                float s0c = (kMgInt4Magic && kMgInt4SubnormAlu) ? (sc0 * 16777216.0f) : sc0;
                sum0 += mg_dot16_int4_hoisted_q(q0.x, q0.y, s0c, b0, xv0, xv1, xv2, xv3);
                sum0 += mg_dot16_int4_hoisted_q(q0.z, q0.w, s0c, b0, xv4, xv5, xv6, xv7);
                if (ok1) {
                    uint4 q1 = w1[pr];
                    half2 so1 = reinterpret_cast<device const half2*>(ws1)[ulong(lr1) * ulong(p.K >> 8u) + ulong(pr >> 3u)];
                    float2 sof1 = float2(so1);
                    float sc1 = sof1.x, b1 = sof1.y * sc1;
                    float s1c = (kMgInt4Magic && kMgInt4SubnormAlu) ? (sc1 * 16777216.0f) : sc1;
                    sum1 += mg_dot16_int4_hoisted_q(q1.x, q1.y, s1c, b1, xv0, xv1, xv2, xv3);
                    sum1 += mg_dot16_int4_hoisted_q(q1.z, q1.w, s1c, b1, xv4, xv5, xv6, xv7);
                }
            } else {
                sum0 += mg_dot16_q(q0.x, q0.y, sc0, off0, xv0, xv1, xv2, xv3);
                sum0 += mg_dot16_q(q0.z, q0.w, sc0, off0, xv4, xv5, xv6, xv7);
                if (ok1) {
                    uint4 q1 = w1[pr];
                    half2 so1 = reinterpret_cast<device const half2*>(ws1)[ulong(lr1) * ulong(p.K >> 8u) + ulong(pr >> 3u)];
                    float sc1 = float(so1.x), off1 = float(so1.y);
                    sum1 += mg_dot16_q(q1.x, q1.y, sc1, off1, xv0, xv1, xv2, xv3);
                    sum1 += mg_dot16_q(q1.z, q1.w, sc1, off1, xv4, xv5, xv6, xv7);
                }
            }
        } else {
            if (kMgNvfp4FastAlu && kMgNvfp4AluV2) {
                xv0 *= 16384.0f; xv1 *= 16384.0f; xv2 *= 16384.0f; xv3 *= 16384.0f;
                xv4 *= 16384.0f; xv5 *= 16384.0f; xv6 *= 16384.0f; xv7 *= 16384.0f;
            }
            float2 dsc0 = mg_decode_e4m3_pair(s0[pr]);
            sum0 = fma(mg_dot16(q0.x, q0.y, xv0, xv1, xv2, xv3), dsc0.x, sum0);
            sum0 = fma(mg_dot16(q0.z, q0.w, xv4, xv5, xv6, xv7), dsc0.y, sum0);

            if (ok1) {
                uint4 q1 = w1[pr];
                float2 dsc1 = mg_decode_e4m3_pair(s1[pr]);
                sum1 = fma(mg_dot16(q1.x, q1.y, xv0, xv1, xv2, xv3), dsc1.x, sum1);
                sum1 = fma(mg_dot16(q1.z, q1.w, xv4, xv5, xv6, xv7), dsc1.y, sum1);
            }
        }
    }

    sum0 = simd_sum(sum0) * gs0;
    if (lane == 0u) yd0[lr0] = bfloat(sum0);
    if (ok1) {
        sum1 = simd_sum(sum1) * gs1;
        if (lane == 0u) yd1[lr1] = bfloat(sum1);
    }
}

kernel void mg_nvfp4_gemv_qkvg_multi_m(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wq_fp4       [[buffer(1)]],
    device const uchar* wq_sc        [[buffer(2)]],
    device bfloat* yq                [[buffer(3)]],
    device const uchar* wk_fp4       [[buffer(4)]],
    device const uchar* wk_sc        [[buffer(5)]],
    device bfloat* yk                [[buffer(6)]],
    device const uchar* wv_fp4       [[buffer(7)]],
    device const uchar* wv_sc        [[buffer(8)]],
    device bfloat* yv                [[buffer(9)]],
    device const uchar* wg_fp4       [[buffer(10)]],
    device const uchar* wg_sc        [[buffer(11)]],
    device bfloat* yg                [[buffer(12)]],
    constant MgNvfp4QkvgParams& p    [[buffer(13)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint total_N = p.Nq + p.Nk + p.Nv + p.Ng;
    uint gr = tgid * 4u + sg_id;
    if (gr >= total_N) return;

    device const uchar* wf; device const uchar* ws;
    device bfloat* yd; float gs; uint lr; uint lN;
    if (gr < p.Nq) {
        wf = wq_fp4; ws = wq_sc; yd = yq; gs = p.gsq; lr = gr; lN = p.Nq;
    } else if (gr < p.Nq + p.Nk) {
        wf = wk_fp4; ws = wk_sc; yd = yk; gs = p.gsk; lr = gr - p.Nq; lN = p.Nk;
    } else if (gr < p.Nq + p.Nk + p.Nv) {
        wf = wv_fp4; ws = wv_sc; yd = yv; gs = p.gsv; lr = gr - p.Nq - p.Nk; lN = p.Nv;
    } else {
        wf = wg_fp4; ws = wg_sc; yd = yg; gs = p.gsg; lr = gr - p.Nq - p.Nk - p.Nv; lN = p.Ng;
    }

    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    device const uint4* wr = reinterpret_cast<device const uint4*>(wf + ulong(lr) * w_stride);
    device const ushort* sr = reinterpret_cast<device const ushort*>(ws + ulong(lr) * sc_stride);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    uint n_pairs = p.K >> 5u;
    ulong K_u = ulong(p.K);
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        uint4 qw = wr[pr];
        ulong off0 = ulong(pr) * 32u;
        if (kMgIsInt4) {
            half2 so = reinterpret_cast<device const half2*>(ws)[ulong(lr) * ulong(p.K >> 8u) + ulong(pr >> 3u)];
            float sc = float(so.x), off_q = float(so.y);
            mg_dot16_multi_m_q(qw.x, qw.y, sc, off_q, x, K_u, off0, s0, s1, s2, s3, s4, s5, s6, s7);
            mg_dot16_multi_m_q(qw.z, qw.w, sc, off_q, x, K_u, off0 + 16u, s0, s1, s2, s3, s4, s5, s6, s7);
        } else {
            float2 dsp = mg_decode_e4m3_pair(sr[pr]);
            mg_dot16_multi_m(qw.x, qw.y, dsp.x, x, K_u, off0, s0, s1, s2, s3, s4, s5, s6, s7);
            mg_dot16_multi_m(qw.z, qw.w, dsp.y, x, K_u, off0 + 16u, s0, s1, s2, s3, s4, s5, s6, s7);
        }
    }

    ulong lN_u = ulong(lN);
    s0 = simd_sum(s0) * gs; if (lane == 0u) yd[lr] = bfloat(s0);
    if (kMgMultiM > 1u) { s1 = simd_sum(s1) * gs; if (lane == 0u) yd[lN_u + lr] = bfloat(s1); }
    if (kMgMultiM > 2u) { s2 = simd_sum(s2) * gs; if (lane == 0u) yd[2u * lN_u + lr] = bfloat(s2); }
    if (kMgMultiM > 3u) { s3 = simd_sum(s3) * gs; if (lane == 0u) yd[3u * lN_u + lr] = bfloat(s3); }
    if (kMgMultiM > 4u) { s4 = simd_sum(s4) * gs; if (lane == 0u) yd[4u * lN_u + lr] = bfloat(s4); }
    if (kMgMultiM > 5u) { s5 = simd_sum(s5) * gs; if (lane == 0u) yd[5u * lN_u + lr] = bfloat(s5); }
    if (kMgMultiM > 6u) { s6 = simd_sum(s6) * gs; if (lane == 0u) yd[6u * lN_u + lr] = bfloat(s6); }
    if (kMgMultiM > 7u) { s7 = simd_sum(s7) * gs; if (lane == 0u) yd[7u * lN_u + lr] = bfloat(s7); }
}

kernel void mg_nvfp4_gate_up_swiglu_t1(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wg_fp4       [[buffer(1)]],
    device const uchar* wg_sc        [[buffer(2)]],
    device const uchar* wu_fp4       [[buffer(3)]],
    device const uchar* wu_sc        [[buffer(4)]],
    device bfloat* out               [[buffer(5)]],
    constant MgNvfp4GateUpParams& p  [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + sg_id;
    if (row >= p.inter) return;

    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    device const uint4* wgr = reinterpret_cast<device const uint4*>(wg_fp4 + ulong(row) * w_stride);
    device const ushort* sgr = reinterpret_cast<device const ushort*>(wg_sc + ulong(row) * sc_stride);
    device const uint4* wur = reinterpret_cast<device const uint4*>(wu_fp4 + ulong(row) * w_stride);
    device const ushort* sur = reinterpret_cast<device const ushort*>(wu_sc + ulong(row) * sc_stride);
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);

    uint n_pairs = p.K >> 5u;
    float g_sum = 0.0f;
    float u_sum = 0.0f;
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        uint xb = pr * 8u;
        uint4 qg = wgr[pr];
        uint4 qu = wur[pr];
        if (kMgIsInt4) {
            ulong s_idx4 = ulong(row) * ulong(p.K >> 8u) + ulong(pr >> 3u);
            half2 sog = reinterpret_cast<device const half2*>(wg_sc)[s_idx4];
            half2 sou = reinterpret_cast<device const half2*>(wu_sc)[s_idx4];
            float2 sofg = float2(sog), sofu = float2(sou);
            float scg = sofg.x, offg = sofg.y;
            float scu = sofu.x, offu = sofu.y;
            float4 xv0 = float4(x4[xb + 0u]), xv1 = float4(x4[xb + 1u]), xv2 = float4(x4[xb + 2u]), xv3 = float4(x4[xb + 3u]);
            if (kMgInt4Fast) {
                float bg = offg * scg, bu = offu * scu;
                float scg_c = (kMgInt4Magic && kMgInt4SubnormAlu) ? (scg * 16777216.0f) : scg;
                float scu_c = (kMgInt4Magic && kMgInt4SubnormAlu) ? (scu * 16777216.0f) : scu;
                g_sum += mg_dot16_int4_hoisted_q(qg.x, qg.y, scg_c, bg, xv0, xv1, xv2, xv3);
                u_sum += mg_dot16_int4_hoisted_q(qu.x, qu.y, scu_c, bu, xv0, xv1, xv2, xv3);
                xv0 = float4(x4[xb + 4u]); xv1 = float4(x4[xb + 5u]); xv2 = float4(x4[xb + 6u]); xv3 = float4(x4[xb + 7u]);
                g_sum += mg_dot16_int4_hoisted_q(qg.z, qg.w, scg_c, bg, xv0, xv1, xv2, xv3);
                u_sum += mg_dot16_int4_hoisted_q(qu.z, qu.w, scu_c, bu, xv0, xv1, xv2, xv3);
            } else {
                g_sum += mg_dot16_q(qg.x, qg.y, scg, offg, xv0, xv1, xv2, xv3);
                u_sum += mg_dot16_q(qu.x, qu.y, scu, offu, xv0, xv1, xv2, xv3);
                xv0 = float4(x4[xb + 4u]); xv1 = float4(x4[xb + 5u]); xv2 = float4(x4[xb + 6u]); xv3 = float4(x4[xb + 7u]);
                g_sum += mg_dot16_q(qg.z, qg.w, scg, offg, xv0, xv1, xv2, xv3);
                u_sum += mg_dot16_q(qu.z, qu.w, scu, offu, xv0, xv1, xv2, xv3);
            }
        } else {
            float2 dsg = mg_decode_e4m3_pair(sgr[pr]);
            float2 dsu = mg_decode_e4m3_pair(sur[pr]);
            float4 xv0 = float4(x4[xb + 0u]);
            float4 xv1 = float4(x4[xb + 1u]);
            float4 xv2 = float4(x4[xb + 2u]);
            float4 xv3 = float4(x4[xb + 3u]);
            if (kMgNvfp4FastAlu && kMgNvfp4AluV2) {
                xv0 *= 16384.0f; xv1 *= 16384.0f; xv2 *= 16384.0f; xv3 *= 16384.0f;
            }
            g_sum = fma(mg_dot16(qg.x, qg.y, xv0, xv1, xv2, xv3), dsg.x, g_sum);
            u_sum = fma(mg_dot16(qu.x, qu.y, xv0, xv1, xv2, xv3), dsu.x, u_sum);

            xv0 = float4(x4[xb + 4u]);
            xv1 = float4(x4[xb + 5u]);
            xv2 = float4(x4[xb + 6u]);
            xv3 = float4(x4[xb + 7u]);
            if (kMgNvfp4FastAlu && kMgNvfp4AluV2) {
                xv0 *= 16384.0f; xv1 *= 16384.0f; xv2 *= 16384.0f; xv3 *= 16384.0f;
            }
            g_sum = fma(mg_dot16(qg.z, qg.w, xv0, xv1, xv2, xv3), dsg.y, g_sum);
            u_sum = fma(mg_dot16(qu.z, qu.w, xv0, xv1, xv2, xv3), dsu.y, u_sum);
        }
    }

    g_sum = simd_sum(g_sum) * p.gsg;
    u_sum = simd_sum(u_sum) * p.gsu;
    if (lane == 0u) {
        out[row] = bfloat((g_sum / (1.0f + exp(-g_sum))) * u_sum);
    }
}

kernel void mg_nvfp4_gate_up_swiglu_multi_m(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wg_fp4       [[buffer(1)]],
    device const uchar* wg_sc        [[buffer(2)]],
    device const uchar* wu_fp4       [[buffer(3)]],
    device const uchar* wu_sc        [[buffer(4)]],
    device bfloat* out               [[buffer(5)]],
    constant MgNvfp4GateUpParams& p  [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + sg_id;
    if (row >= p.inter) return;

    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    device const uint4* wgr = reinterpret_cast<device const uint4*>(wg_fp4 + ulong(row) * w_stride);
    device const ushort* sgr = reinterpret_cast<device const ushort*>(wg_sc + ulong(row) * sc_stride);
    device const uint4* wur = reinterpret_cast<device const uint4*>(wu_fp4 + ulong(row) * w_stride);
    device const ushort* sur = reinterpret_cast<device const ushort*>(wu_sc + ulong(row) * sc_stride);

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;

    uint n_pairs = p.K >> 5u;
    ulong K_u = ulong(p.K);
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        uint4 qg = wgr[pr];
        uint4 qu = wur[pr];
        ulong off0 = ulong(pr) * 32u;
        if (kMgIsInt4) {
            ulong s_idx4 = ulong(row) * ulong(p.K >> 8u) + ulong(pr >> 3u);
            half2 sog = reinterpret_cast<device const half2*>(wg_sc)[s_idx4];
            half2 sou = reinterpret_cast<device const half2*>(wu_sc)[s_idx4];
            float scg = float(sog.x), offg = float(sog.y);
            float scu = float(sou.x), offu = float(sou.y);
            mg_dot16_multi_m_q(qg.x, qg.y, scg, offg, x, K_u, off0, g0, g1, g2, g3, g4, g5, g6, g7);
            mg_dot16_multi_m_q(qu.x, qu.y, scu, offu, x, K_u, off0, u0, u1, u2, u3, u4, u5, u6, u7);
            mg_dot16_multi_m_q(qg.z, qg.w, scg, offg, x, K_u, off0 + 16u, g0, g1, g2, g3, g4, g5, g6, g7);
            mg_dot16_multi_m_q(qu.z, qu.w, scu, offu, x, K_u, off0 + 16u, u0, u1, u2, u3, u4, u5, u6, u7);
        } else {
            float2 dsg = mg_decode_e4m3_pair(sgr[pr]);
            float2 dsu = mg_decode_e4m3_pair(sur[pr]);
            mg_dot16_multi_m(qg.x, qg.y, dsg.x, x, K_u, off0, g0, g1, g2, g3, g4, g5, g6, g7);
            mg_dot16_multi_m(qu.x, qu.y, dsu.x, x, K_u, off0, u0, u1, u2, u3, u4, u5, u6, u7);
            mg_dot16_multi_m(qg.z, qg.w, dsg.y, x, K_u, off0 + 16u, g0, g1, g2, g3, g4, g5, g6, g7);
            mg_dot16_multi_m(qu.z, qu.w, dsu.y, x, K_u, off0 + 16u, u0, u1, u2, u3, u4, u5, u6, u7);
        }
    }

    ulong I_u = ulong(p.inter);
    g0 = simd_sum(g0) * p.gsg; u0 = simd_sum(u0) * p.gsu; if (lane == 0u) out[row] = bfloat((g0 / (1.0f + exp(-g0))) * u0);
    if (kMgMultiM > 1u) { g1 = simd_sum(g1) * p.gsg; u1 = simd_sum(u1) * p.gsu; if (lane == 0u) out[I_u + row] = bfloat((g1 / (1.0f + exp(-g1))) * u1); }
    if (kMgMultiM > 2u) { g2 = simd_sum(g2) * p.gsg; u2 = simd_sum(u2) * p.gsu; if (lane == 0u) out[2u * I_u + row] = bfloat((g2 / (1.0f + exp(-g2))) * u2); }
    if (kMgMultiM > 3u) { g3 = simd_sum(g3) * p.gsg; u3 = simd_sum(u3) * p.gsu; if (lane == 0u) out[3u * I_u + row] = bfloat((g3 / (1.0f + exp(-g3))) * u3); }
    if (kMgMultiM > 4u) { g4 = simd_sum(g4) * p.gsg; u4 = simd_sum(u4) * p.gsu; if (lane == 0u) out[4u * I_u + row] = bfloat((g4 / (1.0f + exp(-g4))) * u4); }
    if (kMgMultiM > 5u) { g5 = simd_sum(g5) * p.gsg; u5 = simd_sum(u5) * p.gsu; if (lane == 0u) out[5u * I_u + row] = bfloat((g5 / (1.0f + exp(-g5))) * u5); }
    if (kMgMultiM > 6u) { g6 = simd_sum(g6) * p.gsg; u6 = simd_sum(u6) * p.gsu; if (lane == 0u) out[6u * I_u + row] = bfloat((g6 / (1.0f + exp(-g6))) * u6); }
    if (kMgMultiM > 7u) { g7 = simd_sum(g7) * p.gsg; u7 = simd_sum(u7) * p.gsu; if (lane == 0u) out[7u * I_u + row] = bfloat((g7 / (1.0f + exp(-g7))) * u7); }
}

kernel void mg_copy_bf16(
    device const bfloat* src    [[buffer(0)]],
    device bfloat* dst          [[buffer(1)]],
    constant MgSwigluParams& p  [[buffer(2)]],
    uint gid                    [[thread_position_in_grid]])
{
    uint idx = gid * 4u;
    if (idx >= p.n) return;
    if (idx + 3u < p.n) {
        reinterpret_cast<device bfloat4*>(dst)[gid] = reinterpret_cast<device const bfloat4*>(src)[gid];
    } else {
        for (uint i = idx; i < p.n; ++i) dst[i] = src[i];
    }
}

struct MgDf2AddParams { uint n; float gain; };

kernel void mg_df2_add_inplace(
    device bfloat* dst        [[buffer(0)]],
    device const bfloat* src  [[buffer(1)]],
    constant MgDf2AddParams& p [[buffer(2)]],
    uint gid                  [[thread_position_in_grid]])
{
    if (gid < p.n)
        dst[gid] = bfloat(float(dst[gid]) + p.gain * float(src[gid]));
}

struct MgDf2RmsParams {
    // Gain scales the BF16 convolution result, never the residual.
    uint T;
    uint D;
    float eps;
    float gain;
};

kernel void mg_df2_add_rmsnorm(
    device const bfloat* x        [[buffer(0)]],
    device bfloat* res            [[buffer(1)]],
    device const bfloat* w        [[buffer(2)]],
    device bfloat* out            [[buffer(3)]],
    constant MgDf2RmsParams& p    [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint tpg                      [[threads_per_threadgroup]])
{
    if (tgid >= p.T) return;
    ulong off = ulong(tgid) * ulong(p.D);
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + off);
    device bfloat4* r4 = reinterpret_cast<device bfloat4*>(res + off);
    device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(w);
    device bfloat4* o4 = reinterpret_cast<device bfloat4*>(out + off);
    uint n4 = p.D >> 2u;
    float ss = 0.0f;
    for (uint i = tid; i < n4; i += tpg) {
        float4 v = float4(r4[i]) + p.gain * float4(x4[i]);
        r4[i] = bfloat4(v);
        ss += dot(v, v);
    }
    threadgroup float smem[32];
    float total_ss = mg_tg_sum_single(ss, smem, sg_id, lane, tpg >> 5u);
    float inv_rms = rsqrt(total_ss / float(p.D) + p.eps);
    for (uint i = tid; i < n4; i += tpg) {
        o4[i] = bfloat4(float4(r4[i]) * inv_rms * float4(w4[i]));
    }
}

kernel void mg_swiglu(
    device const bfloat* gate   [[buffer(0)]],
    device const bfloat* up     [[buffer(1)]],
    device bfloat* out          [[buffer(2)]],
    constant MgSwigluParams& p  [[buffer(3)]],
    uint gid                    [[thread_position_in_grid]])
{
    uint idx = gid * 4u;
    if (idx >= p.n) return;
    if (idx + 3u < p.n) {
        float4 g = float4(reinterpret_cast<device const bfloat4*>(gate)[gid]);
        float4 u = float4(reinterpret_cast<device const bfloat4*>(up)[gid]);
        float4 silu = g / (1.0f + exp(-g));
        reinterpret_cast<device bfloat4*>(out)[gid] = bfloat4(silu * u);
    } else {
        for (uint i = idx; i < p.n; ++i) {
            float g = float(gate[i]);
            float u = float(up[i]);
            out[i] = bfloat((g / (1.0f + exp(-g))) * u);
        }
    }
}

struct MgSg8LinearParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    float gscale;
    uint32_t num_splits;
    uint32_t split_stride;
};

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

struct MgSplitKReduceParams {
    uint32_t n;
    uint32_t split_stride;
    uint32_t num_splits;
    uint32_t base_offset;
};

// M3-native 8-row simdgroup_matrix<bfloat, 8, 8> NVFP4 kernels (Metal 3.1 & 4.0 portable)
#if defined(MG_W17_FP32)
kernel void mg_w17_linear_fp32(
#else
kernel void mg_nvfp4_linear_sg8(
#endif
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device bfloat* y_bf              [[buffer(3)]],
    device float* partial            [[buffer(4)]],
    constant MgSg8LinearParams& p    [[buffer(5)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 32u;
    uint s = tgid.z;
    if (n0 >= p.N || p.M == 0u || p.M > 8u || p.K == 0u || (p.K & 15u) != 0u ||
        p.num_splits == 0u || s >= p.num_splits) return;

    uint k_tiles = (p.K + 63u) >> 6u;
    uint t_per = (k_tiles + p.num_splits - 1u) / p.num_splits;
    uint k_start = uint(min(ulong(p.K), ulong(s) * ulong(t_per) * 64ul));
    uint k_end   = uint(min(ulong(p.K), ulong(s + 1u) * ulong(t_per) * 64ul));

    // The standalone projection diagnostic can isolate weight rounding.
#if defined(MG_W17_FP32)
    using Tile = float;
    using Tile4 = float4;
#else
    using Tile = bfloat;
    using Tile4 = bfloat4;
#endif
    threadgroup Tile smX[8 * 68];
    threadgroup Tile smW[32 * 68];
    threadgroup float smOut[4 * 64];
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr = tid >> 4u;
    uint xc = (tid & 15u) * 4u;
    uint wr = tid >> 2u;
    uint wc = (tid & 3u) * 16u;
    uint gn_load = n0 + wr;
    uint sg_c = sg_id * 8u;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256 = 0xFFFFFFFFu;
    float sc_c = 0.0f, bias_c = 0.0f;

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        uint xk = k0 + xc;
        threadgroup Tile4* dx = reinterpret_cast<threadgroup Tile4*>(smX + xr * 68u + xc);
        if (xr < p.M && xk < k_end) {
            dx[0] = Tile4(reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(p.K) + ulong(xk))[0]);
        } else {
            dx[0] = Tile4(Tile(0.0f));
        }
        uint wk = k0 + wc;
        threadgroup Tile4* dw = reinterpret_cast<threadgroup Tile4*>(smW + wr * 68u + wc);
        if (gn_load < p.N && wk < k_end) {
            float4 f0, f1, f2, f3;
            mg_load_unpack16_sg8_layout(w_fp4, w_sc, n0, wr, p.K, wk, p.gscale, w_stride, 0u,
                                        cur_g256, sc_c, bias_c, f0, f1, f2, f3);
            dw[0] = Tile4(f0); dw[1] = Tile4(f1); dw[2] = Tile4(f2); dw[3] = Tile4(f3);
        } else {
            dw[0] = Tile4(Tile(0.0f)); dw[1] = Tile4(Tile(0.0f)); dw[2] = Tile4(Tile(0.0f)); dw[3] = Tile4(Tile(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<Tile, 8, 8> ma, mb;
            simdgroup_load(ma, smX + kk, 68u);
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgOut = smOut + sg_id * 64u;
    simdgroup_store(acc, sgOut, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < p.N) {
        if (p.num_splits == 1u) {
            if (r0 < p.M) y_bf[ulong(r0) * ulong(p.N) + ulong(gn)] = bfloat(sgOut[r0 * 8u + c0]);
            if (r0 + 4u < p.M) y_bf[ulong(r0 + 4u) * ulong(p.N) + ulong(gn)] = bfloat(sgOut[(r0 + 4u) * 8u + c0]);
        } else {
            ulong s_off = ulong(s) * ulong(p.split_stride);
            if (r0 < p.M) partial[s_off + ulong(r0) * ulong(p.N) + ulong(gn)] = sgOut[r0 * 8u + c0];
            if (r0 + 4u < p.M) partial[s_off + ulong(r0 + 4u) * ulong(p.N) + ulong(gn)] = sgOut[(r0 + 4u) * 8u + c0];
        }
    }
}

kernel void mg_nvfp4_gate_up_swiglu_sg8(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wg_fp4       [[buffer(1)]],
    device const uchar* wg_sc        [[buffer(2)]],
    device const uchar* wu_fp4       [[buffer(3)]],
    device const uchar* wu_sc        [[buffer(4)]],
    device bfloat* y                 [[buffer(5)]],
    constant MgNvfp4GateUpParams& p  [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 32u;
    if (n0 >= p.inter || p.M == 0u || p.M > 8u || p.K == 0u || (p.K & 15u) != 0u) return;

    threadgroup bfloat smX[8 * 68];
    threadgroup bfloat smW[32 * 68];
    threadgroup float smOutG[4 * 64];
    threadgroup float smOutU[4 * 64];
    simdgroup_matrix<float, 8, 8> accG = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> accU = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr = tid >> 4u;
    uint xc = (tid & 15u) * 4u;
    uint wr = tid >> 2u;
    uint wc = (tid & 3u) * 16u;
    uint gn_load = n0 + wr;
    uint sg_c = sg_id * 8u;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256_g = 0xFFFFFFFFu, cur_g256_u = 0xFFFFFFFFu;
    float sc_g = 0.0f, bias_g = 0.0f, sc_u = 0.0f, bias_u = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint xk = k0 + xc;
        threadgroup bfloat4* dx = reinterpret_cast<threadgroup bfloat4*>(smX + xr * 68u + xc);
        if (xr < p.M && xk < p.K) {
            dx[0] = reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(p.K) + ulong(xk))[0];
        } else {
            dx[0] = bfloat4(0.0bf);
        }
        uint wk = k0 + wc;
        threadgroup bfloat4* dw = reinterpret_cast<threadgroup bfloat4*>(smW + wr * 68u + wc);
        if (gn_load < p.inter && wk < p.K) {
            float4 f0, f1, f2, f3;
            mg_load_unpack16_hoisted(wg_fp4, wg_sc, ulong(gn_load), p.K, wk, p.gsg, w_stride,
                                     cur_g256_g, sc_g, bias_g, f0, f1, f2, f3);
            dw[0] = bfloat4(f0); dw[1] = bfloat4(f1); dw[2] = bfloat4(f2); dw[3] = bfloat4(f3);
        } else {
            dw[0] = bfloat4(0.0bf); dw[1] = bfloat4(0.0bf); dw[2] = bfloat4(0.0bf); dw[3] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb;
            simdgroup_load(ma, smX + kk, 68u);
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(accG, ma, mb, accG);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gn_load < p.inter && wk < p.K) {
            float4 f0, f1, f2, f3;
            mg_load_unpack16_hoisted(wu_fp4, wu_sc, ulong(gn_load), p.K, wk, p.gsu, w_stride,
                                     cur_g256_u, sc_u, bias_u, f0, f1, f2, f3);
            dw[0] = bfloat4(f0); dw[1] = bfloat4(f1); dw[2] = bfloat4(f2); dw[3] = bfloat4(f3);
        } else {
            dw[0] = bfloat4(0.0bf); dw[1] = bfloat4(0.0bf); dw[2] = bfloat4(0.0bf); dw[3] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb;
            simdgroup_load(ma, smX + kk, 68u);
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(accU, ma, mb, accU);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgG = smOutG + sg_id * 64u;
    threadgroup float* sgU = smOutU + sg_id * 64u;
    simdgroup_store(accG, sgG, 8u);
    simdgroup_store(accU, sgU, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < p.inter) {
        if (r0 < p.M) {
            float gv = sgG[r0 * 8u + c0];
            float uv = sgU[r0 * 8u + c0];
            y[ulong(r0) * ulong(p.inter) + ulong(gn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
        }
        if (r0 + 4u < p.M) {
            float gv = sgG[(r0 + 4u) * 8u + c0];
            float uv = sgU[(r0 + 4u) * 8u + c0];
            y[ulong(r0 + 4u) * ulong(p.inter) + ulong(gn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
        }
    }
}

// E9a candidate 1: BK=64 2-plane (smWG + smWU, epilogue reuses smWG/smWU -> 9,792 B, 208 barriers for K=6656)
kernel void mg_nvfp4_gate_up_swiglu_sg8_2p(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wg_fp4       [[buffer(1)]],
    device const uchar* wg_sc        [[buffer(2)]],
    device const uchar* wu_fp4       [[buffer(3)]],
    device const uchar* wu_sc        [[buffer(4)]],
    device bfloat* y                 [[buffer(5)]],
    constant MgNvfp4GateUpParams& p  [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 32u;
    if (n0 >= p.inter || p.M == 0u || p.M > 8u || p.K == 0u || (p.K & 15u) != 0u) return;

    threadgroup bfloat smX[8 * 68];
    threadgroup bfloat smWG[32 * 68];
    threadgroup bfloat smWU[32 * 68];
    simdgroup_matrix<float, 8, 8> accG = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> accU = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr = tid >> 4u;
    uint xc = (tid & 15u) * 4u;
    uint wr = tid >> 2u;
    uint wc = (tid & 3u) * 16u;
    uint gn_load = n0 + wr;
    uint sg_c = sg_id * 8u;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256_g = 0xFFFFFFFFu, cur_g256_u = 0xFFFFFFFFu;
    float sc_g = 0.0f, bias_g = 0.0f, sc_u = 0.0f, bias_u = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint xk = k0 + xc;
        threadgroup bfloat4* dx = reinterpret_cast<threadgroup bfloat4*>(smX + xr * 68u + xc);
        if (xr < p.M && xk < p.K) {
            dx[0] = reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(p.K) + ulong(xk))[0];
        } else {
            dx[0] = bfloat4(0.0bf);
        }
        uint wk = k0 + wc;
        threadgroup bfloat4* dwg = reinterpret_cast<threadgroup bfloat4*>(smWG + wr * 68u + wc);
        threadgroup bfloat4* dwu = reinterpret_cast<threadgroup bfloat4*>(smWU + wr * 68u + wc);
        if (gn_load < p.inter && wk < p.K) {
            float4 fg0, fg1, fg2, fg3;
            mg_load_unpack16_sg8_layout(wg_fp4, wg_sc, n0, wr, p.K, wk, p.gsg, w_stride, 0u,
                                        cur_g256_g, sc_g, bias_g, fg0, fg1, fg2, fg3);
            dwg[0] = bfloat4(fg0); dwg[1] = bfloat4(fg1); dwg[2] = bfloat4(fg2); dwg[3] = bfloat4(fg3);

            float4 fu0, fu1, fu2, fu3;
            mg_load_unpack16_sg8_layout(wu_fp4, wu_sc, n0, wr, p.K, wk, p.gsu, w_stride, 1u,
                                        cur_g256_u, sc_u, bias_u, fu0, fu1, fu2, fu3);
            dwu[0] = bfloat4(fu0); dwu[1] = bfloat4(fu1); dwu[2] = bfloat4(fu2); dwu[3] = bfloat4(fu3);
        } else {
            dwg[0] = bfloat4(0.0bf); dwg[1] = bfloat4(0.0bf); dwg[2] = bfloat4(0.0bf); dwg[3] = bfloat4(0.0bf);
            dwu[0] = bfloat4(0.0bf); dwu[1] = bfloat4(0.0bf); dwu[2] = bfloat4(0.0bf); dwu[3] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mbg, mbu;
            simdgroup_load(ma, smX + kk, 68u);
            simdgroup_load(mbg, smWG + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(accG, ma, mbg, accG);
            simdgroup_load(mbu, smWU + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(accU, ma, mbu, accU);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgG = reinterpret_cast<threadgroup float*>(smWG) + sg_id * 64u;
    threadgroup float* sgU = reinterpret_cast<threadgroup float*>(smWU) + sg_id * 64u;
    simdgroup_store(accG, sgG, 8u);
    simdgroup_store(accU, sgU, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < p.inter) {
        if (r0 < p.M) {
            float gv = sgG[r0 * 8u + c0];
            float uv = sgU[r0 * 8u + c0];
            y[ulong(r0) * ulong(p.inter) + ulong(gn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
        }
        if (r0 + 4u < p.M) {
            float gv = sgG[(r0 + 4u) * 8u + c0];
            float uv = sgU[(r0 + 4u) * 8u + c0];
            y[ulong(r0 + 4u) * ulong(p.inter) + ulong(gn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
        }
    }
}

// E21: 256-thread (8 SG) BK=64 2-plane gate+up (9,792 B SRAM -> 24 SGs/core on M3 Ultra)
kernel void mg_nvfp4_gate_up_swiglu_sg8_8sg(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wg_fp4       [[buffer(1)]],
    device const uchar* wg_sc        [[buffer(2)]],
    device const uchar* wu_fp4       [[buffer(3)]],
    device const uchar* wu_sc        [[buffer(4)]],
    device bfloat* y                 [[buffer(5)]],
    constant MgNvfp4GateUpParams& p  [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 32u;
    if (n0 >= p.inter || p.M == 0u || p.M > 8u || p.K == 0u || (p.K & 15u) != 0u) return;

    threadgroup bfloat smX[8 * 68];
    alignas(16) threadgroup bfloat smWG[32 * 68];
    alignas(16) threadgroup bfloat smWU[32 * 68];
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool is_up = (sg_id >= 4u);
    const uint sg_local = is_up ? (sg_id - 4u) : sg_id;
    const uint sg_c = sg_local * 8u;
    const uint lt = (tid >= 128u) ? (tid - 128u) : tid;
    const uint xr = tid >> 4u;
    const uint xc = (tid & 15u) * 4u;
    const uint wr = lt >> 2u;
    const uint wc = (lt & 3u) * 16u;
    const uint gn_load = n0 + wr;
    const ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256 = 0xFFFFFFFFu;
    float sc_c = 0.0f, bias_c = 0.0f;

    device const uchar* w_fp4 = (tid >= 128u) ? wu_fp4 : wg_fp4;
    device const uchar* w_sc  = (tid >= 128u) ? wu_sc  : wg_sc;
    const float w_gs          = (tid >= 128u) ? p.gsu  : p.gsg;
    threadgroup bfloat* smW_dst = (tid >= 128u) ? smWU : smWG;
    threadgroup bfloat* smW_src = is_up ? smWU : smWG;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (tid < 128u) {
            uint xk = k0 + xc;
            threadgroup bfloat4* dx = reinterpret_cast<threadgroup bfloat4*>(smX + xr * 68u + xc);
            dx[0] = (xr < p.M && xk < p.K)
                ? reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(p.K) + ulong(xk))[0]
                : bfloat4(0.0bf);
        }
        uint wk = k0 + wc;
        threadgroup bfloat4* dw = reinterpret_cast<threadgroup bfloat4*>(smW_dst + wr * 68u + wc);
        if (gn_load < p.inter && wk < p.K) {
            float4 f0, f1, f2, f3;
            mg_load_unpack16_hoisted(w_fp4, w_sc, ulong(gn_load), p.K, wk, w_gs, w_stride,
                                     cur_g256, sc_c, bias_c, f0, f1, f2, f3);
            dw[0] = bfloat4(f0); dw[1] = bfloat4(f1); dw[2] = bfloat4(f2); dw[3] = bfloat4(f3);
        } else {
            dw[0] = bfloat4(0.0bf); dw[1] = bfloat4(0.0bf); dw[2] = bfloat4(0.0bf); dw[3] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb;
            simdgroup_load(ma, smX + kk, 68u);
            simdgroup_load(mb, smW_src + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgG = reinterpret_cast<threadgroup float*>(smWG) + sg_local * 64u;
    threadgroup float* sgU = reinterpret_cast<threadgroup float*>(smWU) + sg_local * 64u;
    simdgroup_store(acc, is_up ? sgU : sgG, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 128u) return;
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < p.inter) {
        if (r0 < p.M) {
            float gv = sgG[r0 * 8u + c0];
            float uv = sgU[r0 * 8u + c0];
            y[ulong(r0) * ulong(p.inter) + ulong(gn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
        }
        if (r0 + 4u < p.M) {
            float gv = sgG[(r0 + 4u) * 8u + c0];
            float uv = sgU[(r0 + 4u) * 8u + c0];
            y[ulong(r0 + 4u) * ulong(p.inter) + ulong(gn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
        }
    }
}

// E9a candidate 2: BK=128 1-plane (epilogue reuses smW -> 10,560 B, 208 barriers for K=6656)
kernel void mg_nvfp4_gate_up_swiglu_sg8_k128(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wg_fp4       [[buffer(1)]],
    device const uchar* wg_sc        [[buffer(2)]],
    device const uchar* wu_fp4       [[buffer(3)]],
    device const uchar* wu_sc        [[buffer(4)]],
    device bfloat* y                 [[buffer(5)]],
    constant MgNvfp4GateUpParams& p  [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 32u;
    if (n0 >= p.inter || p.M == 0u || p.M > 8u || p.K == 0u || (p.K & 15u) != 0u) return;

    threadgroup bfloat smX[8 * 132];
    threadgroup bfloat smW[32 * 132];
    simdgroup_matrix<float, 8, 8> accG = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> accU = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr = tid >> 4u;
    uint xc0 = (tid & 15u) * 4u;
    uint xc1 = xc0 + 64u;
    uint wr = tid >> 2u;
    uint wc0 = (tid & 3u) * 16u;
    uint wc1 = wc0 + 64u;
    uint gn_load = n0 + wr;
    uint sg_c = sg_id * 8u;
    ulong w_stride = ulong(p.K >> 1u);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        threadgroup bfloat4* dx0 = reinterpret_cast<threadgroup bfloat4*>(smX + xr * 132u + xc0);
        threadgroup bfloat4* dx1 = reinterpret_cast<threadgroup bfloat4*>(smX + xr * 132u + xc1);
        if (xr < p.M && (k0 + xc0) < p.K) {
            dx0[0] = reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(p.K) + ulong(k0 + xc0))[0];
        } else {
            dx0[0] = bfloat4(0.0bf);
        }
        if (xr < p.M && (k0 + xc1) < p.K) {
            dx1[0] = reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(p.K) + ulong(k0 + xc1))[0];
        } else {
            dx1[0] = bfloat4(0.0bf);
        }

        threadgroup bfloat4* dw0 = reinterpret_cast<threadgroup bfloat4*>(smW + wr * 132u + wc0);
        threadgroup bfloat4* dw1 = reinterpret_cast<threadgroup bfloat4*>(smW + wr * 132u + wc1);
        uint wk0 = k0 + wc0;
        uint wk1 = k0 + wc1;
        if (gn_load < p.inter && wk0 < p.K) {
            uint g = wk0 >> 4u;
            float sc = 0.0f, off = 0.0f;
            mg_read_sc_off_b16(wg_sc, ulong(gn_load), p.K, g, p.gsg, sc, off);
            uint2 bw = reinterpret_cast<device const uint2*>(wg_fp4 + ulong(gn_load) * w_stride)[g];
            float4 f0, f1, f2, f3;
            mg_unpack16_q(bw.x, bw.y, sc, off, f0, f1, f2, f3);
            dw0[0] = bfloat4(f0); dw0[1] = bfloat4(f1); dw0[2] = bfloat4(f2); dw0[3] = bfloat4(f3);
        } else {
            dw0[0] = bfloat4(0.0bf); dw0[1] = bfloat4(0.0bf); dw0[2] = bfloat4(0.0bf); dw0[3] = bfloat4(0.0bf);
        }
        if (gn_load < p.inter && wk1 < p.K) {
            uint g = wk1 >> 4u;
            float sc = 0.0f, off = 0.0f;
            mg_read_sc_off_b16(wg_sc, ulong(gn_load), p.K, g, p.gsg, sc, off);
            uint2 bw = reinterpret_cast<device const uint2*>(wg_fp4 + ulong(gn_load) * w_stride)[g];
            float4 f0, f1, f2, f3;
            mg_unpack16_q(bw.x, bw.y, sc, off, f0, f1, f2, f3);
            dw1[0] = bfloat4(f0); dw1[1] = bfloat4(f1); dw1[2] = bfloat4(f2); dw1[3] = bfloat4(f3);
        } else {
            dw1[0] = bfloat4(0.0bf); dw1[1] = bfloat4(0.0bf); dw1[2] = bfloat4(0.0bf); dw1[3] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb;
            simdgroup_load(ma, smX + kk, 132u);
            simdgroup_load(mb, smW + sg_c * 132u + kk, 132u, ulong2(0), true);
            simdgroup_multiply_accumulate(accG, ma, mb, accG);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gn_load < p.inter && wk0 < p.K) {
            uint g = wk0 >> 4u;
            float sc = 0.0f, off = 0.0f;
            mg_read_sc_off_b16(wu_sc, ulong(gn_load), p.K, g, p.gsu, sc, off);
            uint2 bw = reinterpret_cast<device const uint2*>(wu_fp4 + ulong(gn_load) * w_stride)[g];
            float4 f0, f1, f2, f3;
            mg_unpack16_q(bw.x, bw.y, sc, off, f0, f1, f2, f3);
            dw0[0] = bfloat4(f0); dw0[1] = bfloat4(f1); dw0[2] = bfloat4(f2); dw0[3] = bfloat4(f3);
        } else {
            dw0[0] = bfloat4(0.0bf); dw0[1] = bfloat4(0.0bf); dw0[2] = bfloat4(0.0bf); dw0[3] = bfloat4(0.0bf);
        }
        if (gn_load < p.inter && wk1 < p.K) {
            uint g = wk1 >> 4u;
            float sc = 0.0f, off = 0.0f;
            mg_read_sc_off_b16(wu_sc, ulong(gn_load), p.K, g, p.gsu, sc, off);
            uint2 bw = reinterpret_cast<device const uint2*>(wu_fp4 + ulong(gn_load) * w_stride)[g];
            float4 f0, f1, f2, f3;
            mg_unpack16_q(bw.x, bw.y, sc, off, f0, f1, f2, f3);
            dw1[0] = bfloat4(f0); dw1[1] = bfloat4(f1); dw1[2] = bfloat4(f2); dw1[3] = bfloat4(f3);
        } else {
            dw1[0] = bfloat4(0.0bf); dw1[1] = bfloat4(0.0bf); dw1[2] = bfloat4(0.0bf); dw1[3] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb;
            simdgroup_load(ma, smX + kk, 132u);
            simdgroup_load(mb, smW + sg_c * 132u + kk, 132u, ulong2(0), true);
            simdgroup_multiply_accumulate(accU, ma, mb, accU);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgG = reinterpret_cast<threadgroup float*>(smW) + sg_id * 64u;
    threadgroup float* sgU = reinterpret_cast<threadgroup float*>(smW) + 256u + sg_id * 64u;
    simdgroup_store(accG, sgG, 8u);
    simdgroup_store(accU, sgU, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < p.inter) {
        if (r0 < p.M) {
            float gv = sgG[r0 * 8u + c0];
            float uv = sgU[r0 * 8u + c0];
            y[ulong(r0) * ulong(p.inter) + ulong(gn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
        }
        if (r0 + 4u < p.M) {
            float gv = sgG[(r0 + 4u) * 8u + c0];
            float uv = sgU[(r0 + 4u) * 8u + c0];
            y[ulong(r0 + 4u) * ulong(p.inter) + ulong(gn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
        }
    }
}

// E9a candidate 3: BK=64 double-buffered (epilogue reuses smW[0] -> 10,880 B, 209 barriers for K=6656)
kernel void mg_nvfp4_gate_up_swiglu_sg8_dbuf(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wg_fp4       [[buffer(1)]],
    device const uchar* wg_sc        [[buffer(2)]],
    device const uchar* wu_fp4       [[buffer(3)]],
    device const uchar* wu_sc        [[buffer(4)]],
    device bfloat* y                 [[buffer(5)]],
    constant MgNvfp4GateUpParams& p  [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 32u;
    if (n0 >= p.inter || p.M == 0u || p.M > 8u || p.K == 0u || (p.K & 15u) != 0u) return;

    threadgroup bfloat smX[2][8 * 68];
    threadgroup bfloat smW[2][32 * 68];
    simdgroup_matrix<float, 8, 8> accG = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> accU = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr = tid >> 4u;
    uint xc = (tid & 15u) * 4u;
    uint wr = tid >> 2u;
    uint wc = (tid & 3u) * 16u;
    uint gn_load = n0 + wr;
    uint sg_c = sg_id * 8u;
    ulong w_stride = ulong(p.K >> 1u);

    uint num_kt = (p.K + 63u) >> 6u;
    uint num_stages = num_kt << 1u;

    // Prologue: load stage 0 (smX[0] and Gate into smW[0])
    {
        threadgroup bfloat4* dx = reinterpret_cast<threadgroup bfloat4*>(smX[0] + xr * 68u + xc);
        if (xr < p.M && xc < p.K) {
            dx[0] = reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(p.K) + ulong(xc))[0];
        } else {
            dx[0] = bfloat4(0.0bf);
        }
        threadgroup bfloat4* dw = reinterpret_cast<threadgroup bfloat4*>(smW[0] + wr * 68u + wc);
        if (gn_load < p.inter && wc < p.K) {
            uint g = wc >> 4u;
            float sc = 0.0f, off = 0.0f;
            mg_read_sc_off_b16(wg_sc, ulong(gn_load), p.K, g, p.gsg, sc, off);
            uint2 bw = reinterpret_cast<device const uint2*>(wg_fp4 + ulong(gn_load) * w_stride)[g];
            float4 f0, f1, f2, f3;
            mg_unpack16_q(bw.x, bw.y, sc, off, f0, f1, f2, f3);
            dw[0] = bfloat4(f0); dw[1] = bfloat4(f1); dw[2] = bfloat4(f2); dw[3] = bfloat4(f3);
        } else {
            dw[0] = bfloat4(0.0bf); dw[1] = bfloat4(0.0bf); dw[2] = bfloat4(0.0bf); dw[3] = bfloat4(0.0bf);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < num_stages; ++s) {
        uint cur_x = (s >> 1u) & 1u;
        uint cur_w = s & 1u;
        uint ns = s + 1u;
        bool has_next = (ns < num_stages);

        bfloat4 next_x = bfloat4(0.0bf);
        uint2 next_bw = uint2(0u);
        float next_sc = 0.0f;
        float next_off = 0.0f;
        bool next_w_ok = false;
        if (has_next) {
            uint nk0 = (ns >> 1u) * 64u;
            if ((ns & 1u) == 0u) {
                uint nxk = nk0 + xc;
                if (xr < p.M && nxk < p.K) {
                    next_x = reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(p.K) + ulong(nxk))[0];
                }
            }
            uint nwk = nk0 + wc;
            next_w_ok = (gn_load < p.inter && nwk < p.K);
            if (next_w_ok) {
                uint g = nwk >> 4u;
                device const uchar* w_fp4_n = (ns & 1u) ? wu_fp4 : wg_fp4;
                device const uchar* w_sc_n  = (ns & 1u) ? wu_sc  : wg_sc;
                float gs_n = (ns & 1u) ? p.gsu : p.gsg;
                mg_read_sc_off_b16(w_sc_n, ulong(gn_load), p.K, g, gs_n, next_sc, next_off);
                next_bw = reinterpret_cast<device const uint2*>(w_fp4_n + ulong(gn_load) * w_stride)[g];
            }
        }

        if ((s & 1u) == 0u) {
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_matrix<bfloat, 8, 8> ma, mb;
                simdgroup_load(ma, smX[cur_x] + kk, 68u);
                simdgroup_load(mb, smW[cur_w] + sg_c * 68u + kk, 68u, ulong2(0), true);
                simdgroup_multiply_accumulate(accG, ma, mb, accG);
            }
        } else {
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_matrix<bfloat, 8, 8> ma, mb;
                simdgroup_load(ma, smX[cur_x] + kk, 68u);
                simdgroup_load(mb, smW[cur_w] + sg_c * 68u + kk, 68u, ulong2(0), true);
                simdgroup_multiply_accumulate(accU, ma, mb, accU);
            }
        }

        if (has_next) {
            if ((ns & 1u) == 0u) {
                threadgroup bfloat4* dx = reinterpret_cast<threadgroup bfloat4*>(smX[(ns >> 1u) & 1u] + xr * 68u + xc);
                dx[0] = next_x;
            }
            threadgroup bfloat4* dw = reinterpret_cast<threadgroup bfloat4*>(smW[ns & 1u] + wr * 68u + wc);
            if (next_w_ok) {
                float4 f0, f1, f2, f3;
                mg_unpack16_q(next_bw.x, next_bw.y, next_sc, next_off, f0, f1, f2, f3);
                dw[0] = bfloat4(f0); dw[1] = bfloat4(f1); dw[2] = bfloat4(f2); dw[3] = bfloat4(f3);
            } else {
                dw[0] = bfloat4(0.0bf); dw[1] = bfloat4(0.0bf); dw[2] = bfloat4(0.0bf); dw[3] = bfloat4(0.0bf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sgG = reinterpret_cast<threadgroup float*>(smW[0]) + sg_id * 64u;
    threadgroup float* sgU = reinterpret_cast<threadgroup float*>(smW[0]) + 256u + sg_id * 64u;
    simdgroup_store(accG, sgG, 8u);
    simdgroup_store(accU, sgU, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < p.inter) {
        if (r0 < p.M) {
            float gv = sgG[r0 * 8u + c0];
            float uv = sgU[r0 * 8u + c0];
            y[ulong(r0) * ulong(p.inter) + ulong(gn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
        }
        if (r0 + 4u < p.M) {
            float gv = sgG[(r0 + 4u) * 8u + c0];
            float uv = sgU[(r0 + 4u) * 8u + c0];
            y[ulong(r0 + 4u) * ulong(p.inter) + ulong(gn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
        }
    }
}

// E9a candidate 4: BK=32 stride 40 SIMD-group-local 2-plane (7,680 B = 4 TGs/core, 0 threadgroup_barriers)
kernel void mg_nvfp4_gate_up_swiglu_sg8_sglocal(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wg_fp4       [[buffer(1)]],
    device const uchar* wg_sc        [[buffer(2)]],
    device const uchar* wu_fp4       [[buffer(3)]],
    device const uchar* wu_sc        [[buffer(4)]],
    device bfloat* y                 [[buffer(5)]],
    constant MgNvfp4GateUpParams& p  [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    (void)tid;
    uint n0 = tgid.x * 32u;
    if (n0 >= p.inter || p.M == 0u || p.M > 8u || p.K == 0u || (p.K & 15u) != 0u) return;

    threadgroup bfloat smX[4][8 * 40];
    threadgroup bfloat smWG[4][8 * 40];
    threadgroup bfloat smWU[4][8 * 40];
    simdgroup_matrix<float, 8, 8> accG = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> accU = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_c = sg_id * 8u;
    uint xr0 = lane >> 3u;
    uint xr1 = xr0 + 4u;
    uint xc = (lane & 7u) * 4u;

    bool is_up = (lane >= 16u);
    uint sub = lane & 15u;
    uint wr = sub >> 1u;
    uint wc = (sub & 1u) * 16u;
    uint gn_load = n0 + sg_c + wr;
    device const uchar* w_fp4 = is_up ? wu_fp4 : wg_fp4;
    device const uchar* w_sc  = is_up ? wu_sc  : wg_sc;
    float gs = is_up ? p.gsu : p.gsg;
    threadgroup bfloat* smW_dst = is_up ? smWU[sg_id] : smWG[sg_id];
    ulong w_stride = ulong(p.K >> 1u);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        uint xk = k0 + xc;
        threadgroup bfloat4* dx0 = reinterpret_cast<threadgroup bfloat4*>(smX[sg_id] + xr0 * 40u + xc);
        threadgroup bfloat4* dx1 = reinterpret_cast<threadgroup bfloat4*>(smX[sg_id] + xr1 * 40u + xc);
        if (xr0 < p.M && xk < p.K) {
            dx0[0] = reinterpret_cast<device const bfloat4*>(x + ulong(xr0) * ulong(p.K) + ulong(xk))[0];
        } else {
            dx0[0] = bfloat4(0.0bf);
        }
        if (xr1 < p.M && xk < p.K) {
            dx1[0] = reinterpret_cast<device const bfloat4*>(x + ulong(xr1) * ulong(p.K) + ulong(xk))[0];
        } else {
            dx1[0] = bfloat4(0.0bf);
        }

        uint wk = k0 + wc;
        threadgroup bfloat4* dw = reinterpret_cast<threadgroup bfloat4*>(smW_dst + wr * 40u + wc);
        if (gn_load < p.inter && wk < p.K) {
            uint g = wk >> 4u;
            float sc = 0.0f, off = 0.0f;
            mg_read_sc_off_b16(w_sc, ulong(gn_load), p.K, g, gs, sc, off);
            uint2 bw = reinterpret_cast<device const uint2*>(w_fp4 + ulong(gn_load) * w_stride)[g];
            float4 f0, f1, f2, f3;
            mg_unpack16_q(bw.x, bw.y, sc, off, f0, f1, f2, f3);
            dw[0] = bfloat4(f0); dw[1] = bfloat4(f1); dw[2] = bfloat4(f2); dw[3] = bfloat4(f3);
        } else {
            dw[0] = bfloat4(0.0bf); dw[1] = bfloat4(0.0bf); dw[2] = bfloat4(0.0bf); dw[3] = bfloat4(0.0bf);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mbg, mbu;
            simdgroup_load(ma, smX[sg_id] + kk, 40u);
            simdgroup_load(mbg, smWG[sg_id] + kk, 40u, ulong2(0), true);
            simdgroup_multiply_accumulate(accG, ma, mbg, accG);
            simdgroup_load(mbu, smWU[sg_id] + kk, 40u, ulong2(0), true);
            simdgroup_multiply_accumulate(accU, ma, mbu, accU);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgG = reinterpret_cast<threadgroup float*>(smWG[sg_id]);
    threadgroup float* sgU = reinterpret_cast<threadgroup float*>(smWU[sg_id]);
    simdgroup_store(accG, sgG, 8u);
    simdgroup_store(accU, sgU, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < p.inter) {
        if (r0 < p.M) {
            float gv = sgG[r0 * 8u + c0];
            float uv = sgU[r0 * 8u + c0];
            y[ulong(r0) * ulong(p.inter) + ulong(gn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
        }
        if (r0 + 4u < p.M) {
            float gv = sgG[(r0 + 4u) * 8u + c0];
            float uv = sgU[(r0 + 4u) * 8u + c0];
            y[ulong(r0 + 4u) * ulong(p.inter) + ulong(gn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
        }
    }
}

#if defined(MG_W16_RESIDUAL)
kernel void mg_w16_qkvg_residual(
#elif defined(MG_W16_FP32)
kernel void mg_w16_qkvg_fp32(
#else
kernel void mg_nvfp4_qkvg_sg8(
#endif
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wq_fp4       [[buffer(1)]],
    device const uchar* wq_sc        [[buffer(2)]],
    device const uchar* wk_fp4       [[buffer(3)]],
    device const uchar* wk_sc        [[buffer(4)]],
    device const uchar* wv_fp4       [[buffer(5)]],
    device const uchar* wv_sc        [[buffer(6)]],
    device const uchar* wg_fp4       [[buffer(7)]],
    device const uchar* wg_sc        [[buffer(8)]],
    device bfloat* yq                [[buffer(9)]],
    device bfloat* yk                [[buffer(10)]],
    device bfloat* yv                [[buffer(11)]],
    device bfloat* yg                [[buffer(12)]],
    device float* partial            [[buffer(13)]],
    constant MgSg8QkvgParams& p      [[buffer(14)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint s = tgid.z;
    if (p.M == 0u || p.M > 8u || p.K == 0u || (p.K & 15u) != 0u ||
        p.num_splits == 0u || s >= p.num_splits) return;

    uint tq = (p.Nq + 31u) >> 5u;
    uint tk = (p.Nk + 31u) >> 5u;
    uint tv = (p.Nv + 31u) >> 5u;
    uint tg = (p.Ng + 31u) >> 5u;
    uint tx = tgid.x;

    device const uchar* w_fp4;
    device const uchar* w_sc;
    device bfloat* y;
    uint n0, N, s_stride, base_off;
    float gscale;
    if (tx < tq) {
        w_fp4 = wq_fp4; w_sc = wq_sc; y = yq; n0 = tx * 32u; N = p.Nq; gscale = p.gsq;
        s_stride = p.sq; base_off = p.off_q;
    } else if (tx < tq + tk) {
        w_fp4 = wk_fp4; w_sc = wk_sc; y = yk; n0 = (tx - tq) * 32u; N = p.Nk; gscale = p.gsk;
        s_stride = p.sk; base_off = p.off_k;
    } else if (tx < tq + tk + tv) {
        w_fp4 = wv_fp4; w_sc = wv_sc; y = yv; n0 = (tx - tq - tk) * 32u; N = p.Nv; gscale = p.gsv;
        s_stride = p.sv; base_off = p.off_v;
    } else if (tx < tq + tk + tv + tg) {
        w_fp4 = wg_fp4; w_sc = wg_sc; y = yg; n0 = (tx - tq - tk - tv) * 32u; N = p.Ng; gscale = p.gsg;
        s_stride = p.sg; base_off = p.off_g;
    } else {
        return;
    }

    uint k_tiles = (p.K + 63u) >> 6u;
    uint t_per = (k_tiles + p.num_splits - 1u) / p.num_splits;
    uint k_start = uint(min(ulong(p.K), ulong(s) * ulong(t_per) * 64ul));
    uint k_end   = uint(min(ulong(p.K), ulong(s + 1u) * ulong(t_per) * 64ul));

    // Wave 16 builds separate diagnostic libraries. Normal builds retain
    // the original BF16 tile and single matrix product.
#if defined(MG_W16_FP32)
    using Tile = float;
    using Tile4 = float4;
#else
    using Tile = bfloat;
    using Tile4 = bfloat4;
#endif
    threadgroup Tile smX[8 * 68];
    threadgroup Tile smW[32 * 68];
#if defined(MG_W16_RESIDUAL)
    threadgroup bfloat smR[32 * 68];
    simdgroup_matrix<float, 8, 8> correction = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif
    threadgroup float smOut[4 * 64];
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr = tid >> 4u;
    uint xc = (tid & 15u) * 4u;
    uint wr = tid >> 2u;
    uint wc = (tid & 3u) * 16u;
    uint gn_load = n0 + wr;
    uint sg_c = sg_id * 8u;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256 = 0xFFFFFFFFu;
    float sc_c = 0.0f, bias_c = 0.0f;

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        uint xk = k0 + xc;
        threadgroup Tile4* dx = reinterpret_cast<threadgroup Tile4*>(smX + xr * 68u + xc);
        if (xr < p.M && xk < k_end) {
            dx[0] = Tile4(reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(p.K) + ulong(xk))[0]);
        } else {
            dx[0] = Tile4(Tile(0.0f));
        }
        uint wk = k0 + wc;
        threadgroup Tile4* dw = reinterpret_cast<threadgroup Tile4*>(smW + wr * 68u + wc);
#if defined(MG_W16_RESIDUAL)
        threadgroup bfloat4* dr = reinterpret_cast<threadgroup bfloat4*>(smR + wr * 68u + wc);
#endif
        if (gn_load < N && wk < k_end) {
            float4 f0, f1, f2, f3;
            mg_load_unpack16_sg8_layout(w_fp4, w_sc, n0, wr, p.K, wk, gscale, w_stride, 0u,
                                        cur_g256, sc_c, bias_c, f0, f1, f2, f3);
            Tile4 h0 = Tile4(f0), h1 = Tile4(f1), h2 = Tile4(f2), h3 = Tile4(f3);
            dw[0] = h0; dw[1] = h1; dw[2] = h2; dw[3] = h3;
#if defined(MG_W16_RESIDUAL)
            dr[0] = bfloat4(f0 - float4(h0)); dr[1] = bfloat4(f1 - float4(h1));
            dr[2] = bfloat4(f2 - float4(h2)); dr[3] = bfloat4(f3 - float4(h3));
#endif
        } else {
#if defined(MG_W16_RESIDUAL)
            dr[0] = dr[1] = dr[2] = dr[3] = bfloat4(0.0bf);
#endif
            dw[0] = Tile4(Tile(0.0f)); dw[1] = Tile4(Tile(0.0f)); dw[2] = Tile4(Tile(0.0f)); dw[3] = Tile4(Tile(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<Tile, 8, 8> ma, mb;
            simdgroup_load(ma, smX + kk, 68u);
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
#if defined(MG_W16_RESIDUAL)
            simdgroup_load(mb, smR + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(correction, ma, mb, correction);
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#if defined(MG_W16_RESIDUAL)
    acc.thread_elements()[0] += correction.thread_elements()[0];
    acc.thread_elements()[1] += correction.thread_elements()[1];
#endif
    threadgroup float* sgOut = smOut + sg_id * 64u;
    simdgroup_store(acc, sgOut, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < N) {
        if (p.num_splits == 1u) {
            if (r0 < p.M) y[ulong(r0) * ulong(N) + ulong(gn)] = bfloat(sgOut[r0 * 8u + c0]);
            if (r0 + 4u < p.M) y[ulong(r0 + 4u) * ulong(N) + ulong(gn)] = bfloat(sgOut[(r0 + 4u) * 8u + c0]);
        } else {
            ulong s_off = ulong(base_off) + ulong(s) * ulong(s_stride);
            if (r0 < p.M) partial[s_off + ulong(r0) * ulong(N) + ulong(gn)] = sgOut[r0 * 8u + c0];
            if (r0 + 4u < p.M) partial[s_off + ulong(r0 + 4u) * ulong(N) + ulong(gn)] = sgOut[(r0 + 4u) * 8u + c0];
        }
    }
}

kernel void mg_nvfp4_lm_head_sg8(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device float* logits_out         [[buffer(3)]],
    constant MgLmHeadParams& p       [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 32u;
    if (n0 >= p.V || p.M == 0u || p.M > 8u || p.K == 0u || (p.K & 15u) != 0u) return;

    threadgroup bfloat smX[8 * 68];
    threadgroup bfloat smW[32 * 68];
    threadgroup float smOut[4 * 64];
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr = tid >> 4u;
    uint xc = (tid & 15u) * 4u;
    uint wr = tid >> 2u;
    uint wc = (tid & 3u) * 16u;
    uint gn_load = n0 + wr;
    uint sg_c = sg_id * 8u;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256 = 0xFFFFFFFFu;
    float sc_c = 0.0f, bias_c = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint xk = k0 + xc;
        threadgroup bfloat4* dx = reinterpret_cast<threadgroup bfloat4*>(smX + xr * 68u + xc);
        if (xr < p.M && xk < p.K) {
            dx[0] = reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(p.K) + ulong(xk))[0];
        } else {
            dx[0] = bfloat4(0.0bf);
        }
        uint wk = k0 + wc;
        threadgroup bfloat4* dw = reinterpret_cast<threadgroup bfloat4*>(smW + wr * 68u + wc);
        if (gn_load < p.V && wk < p.K) {
            float4 f0, f1, f2, f3;
            mg_load_unpack16_hoisted(w_fp4, w_sc, ulong(gn_load), p.K, wk, p.gscale, w_stride,
                                     cur_g256, sc_c, bias_c, f0, f1, f2, f3);
            dw[0] = bfloat4(f0); dw[1] = bfloat4(f1); dw[2] = bfloat4(f2); dw[3] = bfloat4(f3);
        } else {
            dw[0] = bfloat4(0.0bf); dw[1] = bfloat4(0.0bf); dw[2] = bfloat4(0.0bf); dw[3] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb;
            simdgroup_load(ma, smX + kk, 68u);
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgOut = smOut + sg_id * 64u;
    simdgroup_store(acc, sgOut, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < p.V) {
        float inv_sc = (p.softcap > 0.0f) ? (p.out_mult / p.softcap) : p.out_mult;
        if (r0 < p.M) {
            float v = sgOut[r0 * 8u + c0];
            logits_out[ulong(r0) * ulong(p.V) + ulong(gn)] =
                (p.softcap > 0.0f) ? (p.softcap * tanh(v * inv_sc)) : (v * inv_sc);
        }
        if (r0 + 4u < p.M) {
            float v = sgOut[(r0 + 4u) * 8u + c0];
            logits_out[ulong(r0 + 4u) * ulong(p.V) + ulong(gn)] =
                (p.softcap > 0.0f) ? (p.softcap * tanh(v * inv_sc)) : (v * inv_sc);
        }
    }
}

// E21: BN=64 8-SG lm_head (9,792 B SRAM, halves smX loads vs BN=32)
kernel void mg_nvfp4_lm_head_bn64_sg8(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device float* logits_out         [[buffer(3)]],
    constant MgLmHeadParams& p       [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 64u;
    if (n0 >= p.V || p.M == 0u || p.M > 8u || p.K == 0u || (p.K & 15u) != 0u) return;

    threadgroup bfloat smX[8 * 68];
    alignas(16) threadgroup bfloat smW[64 * 68];
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr = tid >> 4u;
    uint xc = (tid & 15u) * 4u;
    uint wr = tid >> 2u;
    uint wc = (tid & 3u) * 16u;
    uint gn_load = n0 + wr;
    uint sg_c = sg_id * 8u;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256 = 0xFFFFFFFFu;
    float sc_c = 0.0f, bias_c = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (tid < 128u) {
            uint xk = k0 + xc;
            threadgroup bfloat4* dx = reinterpret_cast<threadgroup bfloat4*>(smX + xr * 68u + xc);
            dx[0] = (xr < p.M && xk < p.K)
                ? reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(p.K) + ulong(xk))[0]
                : bfloat4(0.0bf);
        }
        uint wk = k0 + wc;
        threadgroup bfloat4* dw = reinterpret_cast<threadgroup bfloat4*>(smW + wr * 68u + wc);
        if (gn_load < p.V && wk < p.K) {
            float4 f0, f1, f2, f3;
            mg_load_unpack16_hoisted(w_fp4, w_sc, ulong(gn_load), p.K, wk, p.gscale, w_stride,
                                     cur_g256, sc_c, bias_c, f0, f1, f2, f3);
            dw[0] = bfloat4(f0); dw[1] = bfloat4(f1); dw[2] = bfloat4(f2); dw[3] = bfloat4(f3);
        } else {
            dw[0] = bfloat4(0.0bf); dw[1] = bfloat4(0.0bf); dw[2] = bfloat4(0.0bf); dw[3] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb;
            simdgroup_load(ma, smX + kk, 68u);
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgOut = reinterpret_cast<threadgroup float*>(smW) + sg_id * 64u;
    simdgroup_store(acc, sgOut, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < p.V) {
        float inv_sc = (p.softcap > 0.0f) ? (p.out_mult / p.softcap) : p.out_mult;
        if (r0 < p.M) {
            float v = sgOut[r0 * 8u + c0];
            logits_out[ulong(r0) * ulong(p.V) + ulong(gn)] =
                (p.softcap > 0.0f) ? (p.softcap * tanh(v * inv_sc)) : (v * inv_sc);
        }
        if (r0 + 4u < p.M) {
            float v = sgOut[(r0 + 4u) * 8u + c0];
            logits_out[ulong(r0 + 4u) * ulong(p.V) + ulong(gn)] =
                (p.softcap > 0.0f) ? (p.softcap * tanh(v * inv_sc)) : (v * inv_sc);
        }
    }
}

kernel void mg_splitk_reduce_bf16(
    device const float* partial      [[buffer(0)]],
    device bfloat* y                 [[buffer(1)]],
    constant MgSplitKReduceParams& p [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]])
{
    uint idx = gid * 4u;
    if (idx >= p.n) return;
    ulong base = ulong(p.base_offset);
    ulong stride = ulong(p.split_stride);
    if (idx + 3u < p.n) {
        float4 sum = float4(0.0f);
        for (uint s = 0u; s < p.num_splits; ++s) {
            sum += reinterpret_cast<device const float4*>(partial + base + ulong(s) * stride + ulong(idx))[0];
        }
        reinterpret_cast<device bfloat4*>(y + idx)[0] = bfloat4(sum);
    } else {
        for (uint i = idx; i < p.n; ++i) {
            float sum = 0.0f;
            for (uint s = 0u; s < p.num_splits; ++s) {
                sum += partial[base + ulong(s) * stride + ulong(i)];
            }
            y[i] = bfloat(sum);
        }
    }
}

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

struct Df2QkRopeFusedParams {
    uint32_t anchor_pos;
    uint32_t B;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t head_dim;
    float rope_theta;
    float eps;
};

// E19 low-SRAM (5440 B / 6528 B) wave-aware verify & DFlash-2 kernels
// (Metal 3.1 & 4.0 portable; smOut aliases smW after the K-loop; supports NVFP4 + INT4 + hoisted FMA).
MG_INL void mg_v2_load_w32_k64(
    device const uchar* w_fp4,
    device const uchar* w_sc,
    uint N, uint K, float gscale,
    uint n0, uint k0, uint k_end,
    uint tid,
    thread uint& cur_g256, thread float& sc_c, thread float& bias_c,
    threadgroup bfloat* smW)
{
    uint wr = tid >> 2u;
    uint wc = (tid & 3u) * 16u;
    uint gn = n0 + wr;
    uint wk = k0 + wc;
    threadgroup bfloat4* dw = reinterpret_cast<threadgroup bfloat4*>(smW + wr * 68u + wc);
    if (gn < N && wk < k_end) {
        float4 f0, f1, f2, f3;
        mg_load_unpack16_hoisted(w_fp4, w_sc, ulong(gn), K, wk, gscale, ulong(K >> 1u),
                                 cur_g256, sc_c, bias_c, f0, f1, f2, f3);
        dw[0] = bfloat4(f0); dw[1] = bfloat4(f1); dw[2] = bfloat4(f2); dw[3] = bfloat4(f3);
    } else {
        dw[0] = bfloat4(0.0bf); dw[1] = bfloat4(0.0bf); dw[2] = bfloat4(0.0bf); dw[3] = bfloat4(0.0bf);
    }
}

MG_INL void mg_v2_load_w32_k64_sg8_layout(
    device const uchar* w_fp4,
    device const uchar* w_sc,
    uint N, uint K, float gscale,
    uint n0, uint k0, uint k_end,
    uint tid, uint plane,
    thread uint& cur_g256, thread float& sc_c, thread float& bias_c,
    threadgroup bfloat* smW)
{
    uint wr = tid >> 2u;
    uint wc = (tid & 3u) * 16u;
    uint gn = n0 + wr;
    uint wk = k0 + wc;
    threadgroup bfloat4* dw = reinterpret_cast<threadgroup bfloat4*>(smW + wr * 68u + wc);
    if (gn < N && wk < k_end) {
        float4 f0, f1, f2, f3;
        mg_load_unpack16_sg8_layout(w_fp4, w_sc, n0, wr, K, wk, gscale, ulong(K >> 1u), plane,
                                    cur_g256, sc_c, bias_c, f0, f1, f2, f3);
        dw[0] = bfloat4(f0); dw[1] = bfloat4(f1); dw[2] = bfloat4(f2); dw[3] = bfloat4(f3);
    } else {
        dw[0] = bfloat4(0.0bf); dw[1] = bfloat4(0.0bf); dw[2] = bfloat4(0.0bf); dw[3] = bfloat4(0.0bf);
    }
}

MG_INL void mg_v2_load_x16_k64(
    device const bfloat* x,
    uint M, uint K, uint k0, uint k_end,
    uint tid,
    threadgroup bfloat* smX)
{
    uint xr = tid >> 3u;
    uint xc = (tid & 7u) * 8u;
    uint xk = k0 + xc;
    threadgroup bfloat4* dx = reinterpret_cast<threadgroup bfloat4*>(smX + xr * 68u + xc);
    dx[0] = (xr < M && xk < k_end)
        ? reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(K) + ulong(xk))[0]
        : bfloat4(0.0bf);
    dx[1] = (xr < M && xk + 4u < k_end)
        ? reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(K) + ulong(xk + 4u))[0]
        : bfloat4(0.0bf);
}

kernel void mg_df2_qk_rope_fused(
    device bfloat* q                 [[buffer(0)]],
    device bfloat* k                 [[buffer(1)]],
    device const bfloat* q_norm      [[buffer(2)]],
    device const bfloat* k_norm      [[buffer(3)]],
    constant Df2QkRopeFusedParams& p [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint2 tpg2                       [[threads_per_threadgroup]])
{
    uint gh = tgid.x;
    uint t = tgid.y;
    if (gh >= p.Hq + p.Hkv || t >= p.B) return;
    bool is_q = (gh < p.Hq);
    uint h = is_q ? gh : (gh - p.Hq);
    uint n_heads = is_q ? p.Hq : p.Hkv;
    device bfloat* base = is_q ? q : k;
    device const bfloat* nw = is_q ? q_norm : k_norm;
    uint half_d = p.head_dim >> 1u;
    device bfloat* row = base + (ulong(t) * ulong(n_heads) + ulong(h)) * ulong(p.head_dim);
    float x1 = (tid < half_d) ? float(row[tid]) : 0.0f;
    float x2 = (tid < half_d) ? float(row[half_d + tid]) : 0.0f;

    threadgroup float smem[32];
    float sq = mg_tg_sum_single(x1 * x1 + x2 * x2, smem, sg_id, lane, (tpg2.x + 31u) >> 5u);
    if (tid >= half_d) return;
    float inv = rsqrt(sq / float(p.head_dim) + p.eps);
    x1 = float(bfloat(x1 * inv * float(nw[tid])));
    x2 = float(bfloat(x2 * inv * float(nw[half_d + tid])));

    float pos = float(p.anchor_pos + t);
    float inv_freq = pow(p.rope_theta, -2.0f * float(tid) / float(p.head_dim));
    float ang = pos * inv_freq;
    float c = cos(ang), s = sin(ang);
    row[tid] = bfloat(x1 * c - x2 * s);
    row[half_d + tid] = bfloat(x2 * c + x1 * s);
}

struct MgDf2KRopeRingParams {
    uint anchor_pos;
    uint T;
    uint Hkv;
    uint head_dim;
    uint cap;
    float rope_theta;
    float eps;
};

struct MgBf16V2LinearParams {
    uint M;
    uint N;
    uint K;
    uint num_splits;
    uint split_stride;
};

struct MgDf2ReduceConv0Params {
    uint B;
    uint D;
    uint group_size;
    uint nG;
    uint num_splits;
    uint split_stride;
};

struct MgDf2ConvAddRmsParams {
    uint T;
    uint D;
    uint group_size;
    float eps;
    uint norm_row_offset;
    uint sum_rounded_bf16;
    float gain;
};

kernel void mg_df2_k_rope_store_ring_kv(
    device const bfloat* k_in       [[buffer(0)]],
    device const bfloat* v_in       [[buffer(1)]],
    device bfloat* k_cache          [[buffer(2)]],
    device bfloat* v_cache          [[buffer(3)]],
    device const bfloat* k_norm     [[buffer(4)]],
    constant MgDf2KRopeRingParams& p [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint2 tpg2                      [[threads_per_threadgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hkv || t >= p.T || p.cap == 0u) return;
    uint half_d = p.head_dim >> 1u;
    ulong src_off = (ulong(t) * ulong(p.Hkv) + ulong(h)) * ulong(p.head_dim);
    uint ring_pos = (p.anchor_pos + t) % p.cap;
    ulong dst_off = (ulong(ring_pos) * ulong(p.Hkv) + ulong(h)) * ulong(p.head_dim);
    float x1 = (tid < half_d) ? float(k_in[src_off + ulong(tid)]) : 0.0f;
    float x2 = (tid < half_d) ? float(k_in[src_off + ulong(half_d + tid)]) : 0.0f;

    threadgroup float smem[32];
    float sq = mg_tg_sum_single(x1 * x1 + x2 * x2, smem, sg_id, lane, (tpg2.x + 31u) >> 5u);
    if (tid >= half_d) return;
    float inv = rsqrt(sq / float(p.head_dim) + p.eps);
    x1 = float(bfloat(x1 * inv * float(k_norm[tid])));
    x2 = float(bfloat(x2 * inv * float(k_norm[half_d + tid])));

    float pos = float(p.anchor_pos + t);
    float inv_freq = pow(p.rope_theta, -2.0f * float(tid) / float(p.head_dim));
    float ang = pos * inv_freq;
    float c = cos(ang), s = sin(ang);
    k_cache[dst_off + ulong(tid)] = bfloat(x1 * c - x2 * s);
    k_cache[dst_off + ulong(half_d + tid)] = bfloat(x2 * c + x1 * s);
    v_cache[dst_off + ulong(tid)] = v_in[src_off + ulong(tid)];
    v_cache[dst_off + ulong(half_d + tid)] = v_in[src_off + ulong(half_d + tid)];
}

inline void mg_v2_load_w32_k64_bf16(
    device const bfloat* w,
    uint N, uint K,
    uint n0, uint k0, uint k_end,
    uint tid,
    threadgroup bfloat* smW)
{
    uint wr = tid >> 2u;
    uint wc = (tid & 3u) * 16u;
    uint gn = n0 + wr;
    uint wk = k0 + wc;
    threadgroup bfloat4* dw = reinterpret_cast<threadgroup bfloat4*>(smW + wr * 68u + wc);
    if (gn < N && wk + 15u < k_end) {
        device const bfloat4* sw = reinterpret_cast<device const bfloat4*>(w + ulong(gn) * ulong(K) + ulong(wk));
        dw[0] = sw[0]; dw[1] = sw[1]; dw[2] = sw[2]; dw[3] = sw[3];
    } else if (gn < N && wk < k_end) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint c = wk + j * 4u;
            dw[j] = (c < k_end)
                ? reinterpret_cast<device const bfloat4*>(w + ulong(gn) * ulong(K) + ulong(c))[0]
                : bfloat4(0.0bf);
        }
    } else {
        dw[0] = bfloat4(0.0bf); dw[1] = bfloat4(0.0bf); dw[2] = bfloat4(0.0bf); dw[3] = bfloat4(0.0bf);
    }
}

kernel void mg_bf16_linear_v2_sg8(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* w           [[buffer(1)]],
    device bfloat* y_bf              [[buffer(2)]],
    device float* partial            [[buffer(3)]],
    constant MgBf16V2LinearParams& p [[buffer(4)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 32u;
    uint s = tgid.z;
    if (n0 >= p.N || p.M == 0u || p.M > 8u || p.K == 0u || (p.K & 15u) != 0u ||
        p.num_splits == 0u || s >= p.num_splits) return;

    uint k_tiles = (p.K + 63u) >> 6u;
    uint t_per = (k_tiles + p.num_splits - 1u) / p.num_splits;
    uint k_start = uint(min(ulong(p.K), ulong(s) * ulong(t_per) * 64ul));
    uint k_end   = uint(min(ulong(p.K), ulong(s + 1u) * ulong(t_per) * 64ul));

    threadgroup bfloat smX[8 * 68];
    alignas(16) threadgroup bfloat smW[32 * 68];
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr = tid >> 4u;
    uint xc = (tid & 15u) * 4u;
    uint sg_c = sg_id * 8u;

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        uint xk = k0 + xc;
        threadgroup bfloat4* dx = reinterpret_cast<threadgroup bfloat4*>(smX + xr * 68u + xc);
        dx[0] = (xr < p.M && xk < k_end)
            ? reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(p.K) + ulong(xk))[0]
            : bfloat4(0.0bf);
        mg_v2_load_w32_k64_bf16(w, p.N, p.K, n0, k0, k_end, tid, smW);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb;
            simdgroup_load(ma, smX + kk, 68u);
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgOut = reinterpret_cast<threadgroup float*>(smW) + sg_id * 64u;
    simdgroup_store(acc, sgOut, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < p.N) {
        if (p.num_splits == 1u) {
            if (r0 < p.M) y_bf[ulong(r0) * ulong(p.N) + ulong(gn)] = bfloat(sgOut[r0 * 8u + c0]);
            if (r0 + 4u < p.M) y_bf[ulong(r0 + 4u) * ulong(p.N) + ulong(gn)] = bfloat(sgOut[(r0 + 4u) * 8u + c0]);
        } else {
            ulong s_off = ulong(s) * ulong(p.split_stride);
            if (r0 < p.M) partial[s_off + ulong(r0) * ulong(p.N) + ulong(gn)] = sgOut[r0 * 8u + c0];
            if (r0 + 4u < p.M) partial[s_off + ulong(r0 + 4u) * ulong(p.N) + ulong(gn)] = sgOut[(r0 + 4u) * 8u + c0];
        }
    }
}

kernel void mg_bf16_linear_v2_sg16(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* w           [[buffer(1)]],
    device bfloat* y_bf              [[buffer(2)]],
    device float* partial            [[buffer(3)]],
    constant MgBf16V2LinearParams& p [[buffer(4)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 32u;
    uint s = tgid.z;
    if (n0 >= p.N || p.M == 0u || p.M > 16u || p.K == 0u || (p.K & 15u) != 0u ||
        p.num_splits == 0u || s >= p.num_splits) return;

    uint k_tiles = (p.K + 63u) >> 6u;
    uint t_per = (k_tiles + p.num_splits - 1u) / p.num_splits;
    uint k_start = uint(min(ulong(p.K), ulong(s) * ulong(t_per) * 64ul));
    uint k_end   = uint(min(ulong(p.K), ulong(s + 1u) * ulong(t_per) * 64ul));

    threadgroup bfloat smX[16 * 68];
    alignas(16) threadgroup bfloat smW[32 * 68];
    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint sg_c = sg_id * 8u;

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        mg_v2_load_x16_k64(x, p.M, p.K, k0, k_end, tid, smX);
        mg_v2_load_w32_k64_bf16(w, p.N, p.K, n0, k0, k_end, tid, smW);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma0, ma1, mb;
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_load(ma0, smX + kk, 68u);
            simdgroup_multiply_accumulate(acc0, ma0, mb, acc0);
            simdgroup_load(ma1, smX + 8u * 68u + kk, 68u);
            simdgroup_multiply_accumulate(acc1, ma1, mb, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgOut0 = reinterpret_cast<threadgroup float*>(smW) + sg_id * 64u;
    threadgroup float* sgOut1 = sgOut0 + 256u;
    simdgroup_store(acc0, sgOut0, 8u);
    simdgroup_store(acc1, sgOut1, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < p.N) {
        if (p.num_splits == 1u) {
            if (r0 < p.M) y_bf[ulong(r0) * ulong(p.N) + ulong(gn)] = bfloat(sgOut0[r0 * 8u + c0]);
            if (r0 + 4u < p.M) y_bf[ulong(r0 + 4u) * ulong(p.N) + ulong(gn)] = bfloat(sgOut0[(r0 + 4u) * 8u + c0]);
            if (r0 + 8u < p.M) y_bf[ulong(r0 + 8u) * ulong(p.N) + ulong(gn)] = bfloat(sgOut1[r0 * 8u + c0]);
            if (r0 + 12u < p.M) y_bf[ulong(r0 + 12u) * ulong(p.N) + ulong(gn)] = bfloat(sgOut1[(r0 + 4u) * 8u + c0]);
        } else {
            ulong s_off = ulong(s) * ulong(p.split_stride);
            if (r0 < p.M) partial[s_off + ulong(r0) * ulong(p.N) + ulong(gn)] = sgOut0[r0 * 8u + c0];
            if (r0 + 4u < p.M) partial[s_off + ulong(r0 + 4u) * ulong(p.N) + ulong(gn)] = sgOut0[(r0 + 4u) * 8u + c0];
            if (r0 + 8u < p.M) partial[s_off + ulong(r0 + 8u) * ulong(p.N) + ulong(gn)] = sgOut1[r0 * 8u + c0];
            if (r0 + 12u < p.M) partial[s_off + ulong(r0 + 12u) * ulong(p.N) + ulong(gn)] = sgOut1[(r0 + 4u) * 8u + c0];
        }
    }
}

kernel void mg_df2_splitk_reduce_and_conv0(
    device const float* partial      [[buffer(0)]],
    device bfloat* dyn_bf            [[buffer(1)]],
    device const bfloat* x           [[buffer(2)]],
    device const bfloat* base_k0     [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    constant MgDf2ReduceConv0Params& p [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint grp_idx = tgid * 16u + (tid >> 4u);
    uint lg = lane & 15u;
    uint base_lane = lane & 16u;
    bool valid = (p.nG > 0u && grp_idx < p.B * p.nG);
    uint t = valid ? (grp_idx / p.nG) : 0u;
    uint g = valid ? (grp_idx - t * p.nG) : 0u;
    ulong row_dyn = ulong(t) * ulong(4u * p.nG);

    float red = 0.0f;
    if (valid && lg < 4u) {
        ulong col = row_dyn + ulong(lg * p.nG + g);
        if (p.num_splits > 1u) {
            for (uint s = 0u; s < p.num_splits; ++s) {
                red += partial[ulong(s) * ulong(p.split_stride) + col];
            }
            if (lg >= 2u) dyn_bf[col] = bfloat(red);
        } else {
            red = float(dyn_bf[col]);
        }
    }
    float dyn_w0 = float(bfloat(simd_shuffle(red, base_lane + 0u)));
    float dyn_w1 = float(bfloat(simd_shuffle(red, base_lane + 1u)));
    if (!valid) return;

    ulong row_x = ulong(t) * ulong(p.D);
    for (uint j = lg; j < p.group_size; j += 16u) {
        uint d = g * p.group_size + j;
        if (d < p.D) {
            float w0 = float(base_k0[ulong(d)]) + dyn_w0;
            float w1 = float(base_k0[ulong(p.D) + ulong(d)]) + dyn_w1;
            float x0 = float(x[row_x + ulong(d)]);
            float x1 = (t > 0u) ? float(x[row_x - ulong(p.D) + ulong(d)]) : 0.0f;
            out[row_x + ulong(d)] = bfloat(fma(w0, x0, w1 * x1));
        }
    }
}

kernel void mg_df2_conv1_add_rmsnorm(
    device const bfloat* proj_out    [[buffer(0)]],
    device const bfloat* base_k1     [[buffer(1)]],
    device const bfloat* dyn_bf      [[buffer(2)]],
    device bfloat* res               [[buffer(3)]],
    device const bfloat* ln_w        [[buffer(4)]],
    device bfloat* norm_out          [[buffer(5)]],
    constant MgDf2ConvAddRmsParams& p [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tpg                         [[threads_per_threadgroup]])
{
    uint t = tgid;
    if (t >= p.T || p.group_size == 0u || p.D == 0u) return;
    uint nG = p.D / p.group_size;
    ulong row_dyn = ulong(t) * ulong(4u * nG) + ulong(2u * nG);
    ulong row_off = ulong(t) * ulong(p.D);
    float ss = 0.0f;
    for (uint d = tid; d < p.D; d += tpg) {
        uint g = d / p.group_size;
        float w0 = float(base_k1[ulong(d)]) + float(dyn_bf[row_dyn + ulong(g)]);
        float w1 = float(base_k1[ulong(p.D) + ulong(d)]) + float(dyn_bf[row_dyn + ulong(nG) + ulong(g)]);
        float x0 = float(proj_out[row_off + ulong(d)]);
        float x1 = (t > 0u) ? float(proj_out[row_off - ulong(p.D) + ulong(d)]) : 0.0f;
        bfloat c_bf = bfloat(fma(w0, x0, w1 * x1));
        float v = float(res[row_off + ulong(d)]) + p.gain * float(c_bf);
        bfloat v_bf = bfloat(v);
        res[row_off + ulong(d)] = v_bf;
        float sv = (p.sum_rounded_bf16 != 0u) ? float(v_bf) : v;
        ss += sv * sv;
    }
    threadgroup float smem[32];
    float total_ss = mg_tg_sum_single(ss, smem, sg_id, lane, tpg >> 5u);
    if (t < p.norm_row_offset) return;
    float inv_rms = rsqrt(total_ss / float(p.D) + p.eps);
    ulong out_off = ulong(t - p.norm_row_offset) * ulong(p.D);
    for (uint d = tid; d < p.D; d += tpg) {
        norm_out[out_off + ulong(d)] = bfloat(float(res[row_off + ulong(d)]) * inv_rms * float(ln_w[ulong(d)]));
    }
}

kernel void mg_nvfp4_linear_v2_sg8(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device bfloat* y_bf              [[buffer(3)]],
    device float* partial            [[buffer(4)]],
    constant MgSg8LinearParams& p    [[buffer(5)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 32u;
    uint s = tgid.z;
    if (n0 >= p.N || p.M == 0u || p.M > 8u || p.K == 0u || (p.K & 15u) != 0u ||
        p.num_splits == 0u || s >= p.num_splits) return;

    uint k_tiles = (p.K + 63u) >> 6u;
    uint t_per = (k_tiles + p.num_splits - 1u) / p.num_splits;
    uint k_start = uint(min(ulong(p.K), ulong(s) * ulong(t_per) * 64ul));
    uint k_end   = uint(min(ulong(p.K), ulong(s + 1u) * ulong(t_per) * 64ul));

    threadgroup bfloat smX[8 * 68];
    alignas(16) threadgroup bfloat smW[32 * 68];
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr = tid >> 4u;
    uint xc = (tid & 15u) * 4u;
    uint sg_c = sg_id * 8u;
    uint cur_g256 = 0xFFFFFFFFu;
    float sc_c = 0.0f, bias_c = 0.0f;

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        uint xk = k0 + xc;
        threadgroup bfloat4* dx = reinterpret_cast<threadgroup bfloat4*>(smX + xr * 68u + xc);
        dx[0] = (xr < p.M && xk < k_end)
            ? reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(p.K) + ulong(xk))[0]
            : bfloat4(0.0bf);
        mg_v2_load_w32_k64_sg8_layout(w_fp4, w_sc, p.N, p.K, p.gscale, n0, k0, k_end, tid, 0u, cur_g256, sc_c, bias_c, smW);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb;
            simdgroup_load(ma, smX + kk, 68u);
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgOut = reinterpret_cast<threadgroup float*>(smW) + sg_id * 64u;
    simdgroup_store(acc, sgOut, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < p.N) {
        if (p.num_splits == 1u) {
            if (r0 < p.M) y_bf[ulong(r0) * ulong(p.N) + ulong(gn)] = bfloat(sgOut[r0 * 8u + c0]);
            if (r0 + 4u < p.M) y_bf[ulong(r0 + 4u) * ulong(p.N) + ulong(gn)] = bfloat(sgOut[(r0 + 4u) * 8u + c0]);
        } else {
            ulong s_off = ulong(s) * ulong(p.split_stride);
            if (r0 < p.M) partial[s_off + ulong(r0) * ulong(p.N) + ulong(gn)] = sgOut[r0 * 8u + c0];
            if (r0 + 4u < p.M) partial[s_off + ulong(r0 + 4u) * ulong(p.N) + ulong(gn)] = sgOut[(r0 + 4u) * 8u + c0];
        }
    }
}

kernel void mg_nvfp4_linear_v2_sg16(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device bfloat* y_bf              [[buffer(3)]],
    device float* partial            [[buffer(4)]],
    constant MgSg8LinearParams& p    [[buffer(5)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 32u;
    uint s = tgid.z;
    if (n0 >= p.N || p.M == 0u || p.M > 16u || p.K == 0u || (p.K & 15u) != 0u ||
        p.num_splits == 0u || s >= p.num_splits) return;

    uint k_tiles = (p.K + 63u) >> 6u;
    uint t_per = (k_tiles + p.num_splits - 1u) / p.num_splits;
    uint k_start = uint(min(ulong(p.K), ulong(s) * ulong(t_per) * 64ul));
    uint k_end   = uint(min(ulong(p.K), ulong(s + 1u) * ulong(t_per) * 64ul));

    threadgroup bfloat smX[16 * 68];
    alignas(16) threadgroup bfloat smW[32 * 68];
    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint sg_c = sg_id * 8u;
    uint cur_g256 = 0xFFFFFFFFu;
    float sc_c = 0.0f, bias_c = 0.0f;

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        mg_v2_load_x16_k64(x, p.M, p.K, k0, k_end, tid, smX);
        mg_v2_load_w32_k64(w_fp4, w_sc, p.N, p.K, p.gscale, n0, k0, k_end, tid, cur_g256, sc_c, bias_c, smW);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma0, ma1, mb;
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_load(ma0, smX + kk, 68u);
            simdgroup_multiply_accumulate(acc0, ma0, mb, acc0);
            simdgroup_load(ma1, smX + 8u * 68u + kk, 68u);
            simdgroup_multiply_accumulate(acc1, ma1, mb, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgOut0 = reinterpret_cast<threadgroup float*>(smW) + sg_id * 64u;
    threadgroup float* sgOut1 = sgOut0 + 256u;
    simdgroup_store(acc0, sgOut0, 8u);
    simdgroup_store(acc1, sgOut1, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < p.N) {
        if (p.num_splits == 1u) {
            if (r0 < p.M) y_bf[ulong(r0) * ulong(p.N) + ulong(gn)] = bfloat(sgOut0[r0 * 8u + c0]);
            if (r0 + 4u < p.M) y_bf[ulong(r0 + 4u) * ulong(p.N) + ulong(gn)] = bfloat(sgOut0[(r0 + 4u) * 8u + c0]);
            if (r0 + 8u < p.M) y_bf[ulong(r0 + 8u) * ulong(p.N) + ulong(gn)] = bfloat(sgOut1[r0 * 8u + c0]);
            if (r0 + 12u < p.M) y_bf[ulong(r0 + 12u) * ulong(p.N) + ulong(gn)] = bfloat(sgOut1[(r0 + 4u) * 8u + c0]);
        } else {
            ulong s_off = ulong(s) * ulong(p.split_stride);
            if (r0 < p.M) partial[s_off + ulong(r0) * ulong(p.N) + ulong(gn)] = sgOut0[r0 * 8u + c0];
            if (r0 + 4u < p.M) partial[s_off + ulong(r0 + 4u) * ulong(p.N) + ulong(gn)] = sgOut0[(r0 + 4u) * 8u + c0];
            if (r0 + 8u < p.M) partial[s_off + ulong(r0 + 8u) * ulong(p.N) + ulong(gn)] = sgOut1[r0 * 8u + c0];
            if (r0 + 12u < p.M) partial[s_off + ulong(r0 + 12u) * ulong(p.N) + ulong(gn)] = sgOut1[(r0 + 4u) * 8u + c0];
        }
    }
}

kernel void mg_nvfp4_qkvg_v2_sg8(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wq_fp4       [[buffer(1)]],
    device const uchar* wq_sc        [[buffer(2)]],
    device const uchar* wk_fp4       [[buffer(3)]],
    device const uchar* wk_sc        [[buffer(4)]],
    device const uchar* wv_fp4       [[buffer(5)]],
    device const uchar* wv_sc        [[buffer(6)]],
    device const uchar* wg_fp4       [[buffer(7)]],
    device const uchar* wg_sc        [[buffer(8)]],
    device bfloat* yq                [[buffer(9)]],
    device bfloat* yk                [[buffer(10)]],
    device bfloat* yv                [[buffer(11)]],
    device bfloat* yg                [[buffer(12)]],
    device float* partial            [[buffer(13)]],
    constant MgSg8QkvgParams& p      [[buffer(14)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint s = tgid.z;
    if (p.M == 0u || p.M > 8u || p.K == 0u || (p.K & 15u) != 0u ||
        p.num_splits == 0u || s >= p.num_splits) return;

    uint tq = (p.Nq + 31u) >> 5u;
    uint tk = (p.Nk + 31u) >> 5u;
    uint tv = (p.Nv + 31u) >> 5u;
    uint tg = (p.Ng + 31u) >> 5u;
    uint tx = tgid.x;

    device const uchar* w_fp4;
    device const uchar* w_sc;
    device bfloat* y;
    uint n0, N, s_stride, base_off;
    float gscale;
    if (tx < tq) {
        w_fp4 = wq_fp4; w_sc = wq_sc; y = yq; n0 = tx * 32u; N = p.Nq; gscale = p.gsq;
        s_stride = p.sq; base_off = p.off_q;
    } else if (tx < tq + tk) {
        w_fp4 = wk_fp4; w_sc = wk_sc; y = yk; n0 = (tx - tq) * 32u; N = p.Nk; gscale = p.gsk;
        s_stride = p.sk; base_off = p.off_k;
    } else if (tx < tq + tk + tv) {
        w_fp4 = wv_fp4; w_sc = wv_sc; y = yv; n0 = (tx - tq - tk) * 32u; N = p.Nv; gscale = p.gsv;
        s_stride = p.sv; base_off = p.off_v;
    } else if (tx < tq + tk + tv + tg) {
        w_fp4 = wg_fp4; w_sc = wg_sc; y = yg; n0 = (tx - tq - tk - tv) * 32u; N = p.Ng; gscale = p.gsg;
        s_stride = p.sg; base_off = p.off_g;
    } else {
        return;
    }

    uint k_tiles = (p.K + 63u) >> 6u;
    uint t_per = (k_tiles + p.num_splits - 1u) / p.num_splits;
    uint k_start = uint(min(ulong(p.K), ulong(s) * ulong(t_per) * 64ul));
    uint k_end   = uint(min(ulong(p.K), ulong(s + 1u) * ulong(t_per) * 64ul));

    threadgroup bfloat smX[8 * 68];
    alignas(16) threadgroup bfloat smW[32 * 68];
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr = tid >> 4u;
    uint xc = (tid & 15u) * 4u;
    uint sg_c = sg_id * 8u;
    uint cur_g256 = 0xFFFFFFFFu;
    float sc_c = 0.0f, bias_c = 0.0f;

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        uint xk = k0 + xc;
        threadgroup bfloat4* dx = reinterpret_cast<threadgroup bfloat4*>(smX + xr * 68u + xc);
        dx[0] = (xr < p.M && xk < k_end)
            ? reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(p.K) + ulong(xk))[0]
            : bfloat4(0.0bf);
        mg_v2_load_w32_k64_sg8_layout(w_fp4, w_sc, N, p.K, gscale, n0, k0, k_end, tid, 0u, cur_g256, sc_c, bias_c, smW);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb;
            simdgroup_load(ma, smX + kk, 68u);
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgOut = reinterpret_cast<threadgroup float*>(smW) + sg_id * 64u;
    simdgroup_store(acc, sgOut, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < N) {
        if (p.num_splits == 1u) {
            if (r0 < p.M) y[ulong(r0) * ulong(N) + ulong(gn)] = bfloat(sgOut[r0 * 8u + c0]);
            if (r0 + 4u < p.M) y[ulong(r0 + 4u) * ulong(N) + ulong(gn)] = bfloat(sgOut[(r0 + 4u) * 8u + c0]);
        } else {
            ulong s_off = ulong(base_off) + ulong(s) * ulong(s_stride);
            if (r0 < p.M) partial[s_off + ulong(r0) * ulong(N) + ulong(gn)] = sgOut[r0 * 8u + c0];
            if (r0 + 4u < p.M) partial[s_off + ulong(r0 + 4u) * ulong(N) + ulong(gn)] = sgOut[(r0 + 4u) * 8u + c0];
        }
    }
}

kernel void mg_nvfp4_qkvg_v2_sg16(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wq_fp4       [[buffer(1)]],
    device const uchar* wq_sc        [[buffer(2)]],
    device const uchar* wk_fp4       [[buffer(3)]],
    device const uchar* wk_sc        [[buffer(4)]],
    device const uchar* wv_fp4       [[buffer(5)]],
    device const uchar* wv_sc        [[buffer(6)]],
    device const uchar* wg_fp4       [[buffer(7)]],
    device const uchar* wg_sc        [[buffer(8)]],
    device bfloat* yq                [[buffer(9)]],
    device bfloat* yk                [[buffer(10)]],
    device bfloat* yv                [[buffer(11)]],
    device bfloat* yg                [[buffer(12)]],
    device float* partial            [[buffer(13)]],
    constant MgSg8QkvgParams& p      [[buffer(14)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint s = tgid.z;
    if (p.M == 0u || p.M > 16u || p.K == 0u || (p.K & 15u) != 0u ||
        p.num_splits == 0u || s >= p.num_splits) return;

    uint tq = (p.Nq + 31u) >> 5u;
    uint tk = (p.Nk + 31u) >> 5u;
    uint tv = (p.Nv + 31u) >> 5u;
    uint tg = (p.Ng + 31u) >> 5u;
    uint tx = tgid.x;

    device const uchar* w_fp4;
    device const uchar* w_sc;
    device bfloat* y;
    uint n0, N, s_stride, base_off;
    float gscale;
    if (tx < tq) {
        w_fp4 = wq_fp4; w_sc = wq_sc; y = yq; n0 = tx * 32u; N = p.Nq; gscale = p.gsq;
        s_stride = p.sq; base_off = p.off_q;
    } else if (tx < tq + tk) {
        w_fp4 = wk_fp4; w_sc = wk_sc; y = yk; n0 = (tx - tq) * 32u; N = p.Nk; gscale = p.gsk;
        s_stride = p.sk; base_off = p.off_k;
    } else if (tx < tq + tk + tv) {
        w_fp4 = wv_fp4; w_sc = wv_sc; y = yv; n0 = (tx - tq - tk) * 32u; N = p.Nv; gscale = p.gsv;
        s_stride = p.sv; base_off = p.off_v;
    } else if (tx < tq + tk + tv + tg) {
        w_fp4 = wg_fp4; w_sc = wg_sc; y = yg; n0 = (tx - tq - tk - tv) * 32u; N = p.Ng; gscale = p.gsg;
        s_stride = p.sg; base_off = p.off_g;
    } else {
        return;
    }

    uint k_tiles = (p.K + 63u) >> 6u;
    uint t_per = (k_tiles + p.num_splits - 1u) / p.num_splits;
    uint k_start = uint(min(ulong(p.K), ulong(s) * ulong(t_per) * 64ul));
    uint k_end   = uint(min(ulong(p.K), ulong(s + 1u) * ulong(t_per) * 64ul));

    threadgroup bfloat smX[16 * 68];
    alignas(16) threadgroup bfloat smW[32 * 68];
    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint sg_c = sg_id * 8u;
    uint cur_g256 = 0xFFFFFFFFu;
    float sc_c = 0.0f, bias_c = 0.0f;

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        mg_v2_load_x16_k64(x, p.M, p.K, k0, k_end, tid, smX);
        mg_v2_load_w32_k64(w_fp4, w_sc, N, p.K, gscale, n0, k0, k_end, tid, cur_g256, sc_c, bias_c, smW);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma0, ma1, mb;
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_load(ma0, smX + kk, 68u);
            simdgroup_multiply_accumulate(acc0, ma0, mb, acc0);
            simdgroup_load(ma1, smX + 8u * 68u + kk, 68u);
            simdgroup_multiply_accumulate(acc1, ma1, mb, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgOut0 = reinterpret_cast<threadgroup float*>(smW) + sg_id * 64u;
    threadgroup float* sgOut1 = sgOut0 + 256u;
    simdgroup_store(acc0, sgOut0, 8u);
    simdgroup_store(acc1, sgOut1, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < N) {
        if (p.num_splits == 1u) {
            if (r0 < p.M) y[ulong(r0) * ulong(N) + ulong(gn)] = bfloat(sgOut0[r0 * 8u + c0]);
            if (r0 + 4u < p.M) y[ulong(r0 + 4u) * ulong(N) + ulong(gn)] = bfloat(sgOut0[(r0 + 4u) * 8u + c0]);
            if (r0 + 8u < p.M) y[ulong(r0 + 8u) * ulong(N) + ulong(gn)] = bfloat(sgOut1[r0 * 8u + c0]);
            if (r0 + 12u < p.M) y[ulong(r0 + 12u) * ulong(N) + ulong(gn)] = bfloat(sgOut1[(r0 + 4u) * 8u + c0]);
        } else {
            ulong s_off = ulong(base_off) + ulong(s) * ulong(s_stride);
            if (r0 < p.M) partial[s_off + ulong(r0) * ulong(N) + ulong(gn)] = sgOut0[r0 * 8u + c0];
            if (r0 + 4u < p.M) partial[s_off + ulong(r0 + 4u) * ulong(N) + ulong(gn)] = sgOut0[(r0 + 4u) * 8u + c0];
            if (r0 + 8u < p.M) partial[s_off + ulong(r0 + 8u) * ulong(N) + ulong(gn)] = sgOut1[r0 * 8u + c0];
            if (r0 + 12u < p.M) partial[s_off + ulong(r0 + 12u) * ulong(N) + ulong(gn)] = sgOut1[(r0 + 4u) * 8u + c0];
        }
    }
}

kernel void mg_qkvg_splitk_reduce_bf16(
    device const float* partial      [[buffer(0)]],
    device bfloat* yq                [[buffer(1)]],
    device bfloat* yk                [[buffer(2)]],
    device bfloat* yv                [[buffer(3)]],
    device bfloat* yg                [[buffer(4)]],
    constant MgSg8QkvgParams& p      [[buffer(5)]],
    uint gid                         [[thread_position_in_grid]])
{
    if (p.num_splits == 0u) return;
    uint nq = p.M * p.Nq;
    uint nk = p.M * p.Nk;
    uint nv = p.M * p.Nv;
    uint ng = p.M * p.Ng;
    uint nq4 = (nq + 3u) >> 2u;
    uint nk4 = (nk + 3u) >> 2u;
    uint nv4 = (nv + 3u) >> 2u;
    uint ng4 = (ng + 3u) >> 2u;

    device bfloat* dst;
    uint lid, n;
    ulong base, stride;
    if (gid < nq4) {
        lid = gid; n = nq; base = ulong(p.off_q); stride = ulong(p.sq); dst = yq;
    } else if (gid < nq4 + nk4) {
        lid = gid - nq4; n = nk; base = ulong(p.off_k); stride = ulong(p.sk); dst = yk;
    } else if (gid < nq4 + nk4 + nv4) {
        lid = gid - nq4 - nk4; n = nv; base = ulong(p.off_v); stride = ulong(p.sv); dst = yv;
    } else if (gid < nq4 + nk4 + nv4 + ng4) {
        lid = gid - nq4 - nk4 - nv4; n = ng; base = ulong(p.off_g); stride = ulong(p.sg); dst = yg;
    } else {
        return;
    }

    uint idx = lid * 4u;
    if (idx + 3u < n) {
        float4 sum = float4(0.0f);
        for (uint s = 0u; s < p.num_splits; ++s) {
            sum += reinterpret_cast<device const float4*>(partial + base + ulong(s) * stride + ulong(idx))[0];
        }
        reinterpret_cast<device bfloat4*>(dst + idx)[0] = bfloat4(sum);
    } else {
        for (uint i = idx; i < n; ++i) {
            float sum = 0.0f;
            for (uint s = 0u; s < p.num_splits; ++s) {
                sum += partial[base + ulong(s) * stride + ulong(i)];
            }
            dst[i] = bfloat(sum);
        }
    }
}

kernel void mg_nvfp4_gate_up_v2_sg8(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wg_fp4       [[buffer(1)]],
    device const uchar* wg_sc        [[buffer(2)]],
    device const uchar* wu_fp4       [[buffer(3)]],
    device const uchar* wu_sc        [[buffer(4)]],
    device bfloat* y                 [[buffer(5)]],
    device float* partial            [[buffer(6)]],
    constant MgGateUpV2Params& p     [[buffer(7)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 32u;
    uint s = tgid.z;
    if (n0 >= p.inter || p.M == 0u || p.M > 8u || p.K == 0u || (p.K & 15u) != 0u ||
        p.num_splits == 0u || s >= p.num_splits) return;

    uint k_tiles = (p.K + 63u) >> 6u;
    uint t_per = (k_tiles + p.num_splits - 1u) / p.num_splits;
    uint k_start = uint(min(ulong(p.K), ulong(s) * ulong(t_per) * 64ul));
    uint k_end   = uint(min(ulong(p.K), ulong(s + 1u) * ulong(t_per) * 64ul));

    threadgroup bfloat smX[8 * 68];
    alignas(16) threadgroup bfloat smW[32 * 68];
    simdgroup_matrix<float, 8, 8> accG = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> accU = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr = tid >> 4u;
    uint xc = (tid & 15u) * 4u;
    uint sg_c = sg_id * 8u;
    uint cur_g256_g = 0xFFFFFFFFu, cur_g256_u = 0xFFFFFFFFu;
    float sc_g = 0.0f, bias_g = 0.0f, sc_u = 0.0f, bias_u = 0.0f;

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        uint xk = k0 + xc;
        threadgroup bfloat4* dx = reinterpret_cast<threadgroup bfloat4*>(smX + xr * 68u + xc);
        dx[0] = (xr < p.M && xk < k_end)
            ? reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(p.K) + ulong(xk))[0]
            : bfloat4(0.0bf);
        mg_v2_load_w32_k64_sg8_layout(wg_fp4, wg_sc, p.inter, p.K, p.gsg, n0, k0, k_end, tid, 0u, cur_g256_g, sc_g, bias_g, smW);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb;
            simdgroup_load(ma, smX + kk, 68u);
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(accG, ma, mb, accG);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mg_v2_load_w32_k64_sg8_layout(wu_fp4, wu_sc, p.inter, p.K, p.gsu, n0, k0, k_end, tid, 1u, cur_g256_u, sc_u, bias_u, smW);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb;
            simdgroup_load(ma, smX + kk, 68u);
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(accU, ma, mb, accU);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgG = reinterpret_cast<threadgroup float*>(smW) + sg_id * 64u;
    threadgroup float* sgU = sgG + 256u;
    simdgroup_store(accG, sgG, 8u);
    simdgroup_store(accU, sgU, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < p.inter) {
        if (p.num_splits == 1u) {
            if (r0 < p.M) {
                float gv = sgG[r0 * 8u + c0], uv = sgU[r0 * 8u + c0];
                y[ulong(r0) * ulong(p.inter) + ulong(gn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
            }
            if (r0 + 4u < p.M) {
                float gv = sgG[(r0 + 4u) * 8u + c0], uv = sgU[(r0 + 4u) * 8u + c0];
                y[ulong(r0 + 4u) * ulong(p.inter) + ulong(gn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
            }
        } else {
            ulong s_off = ulong(s) * ulong(p.split_stride);
            ulong half_st = ulong(p.split_half);
            if (r0 < p.M) {
                ulong idx = ulong(r0) * ulong(p.inter) + ulong(gn);
                partial[s_off + idx] = sgG[r0 * 8u + c0];
                partial[s_off + half_st + idx] = sgU[r0 * 8u + c0];
            }
            if (r0 + 4u < p.M) {
                ulong idx = ulong(r0 + 4u) * ulong(p.inter) + ulong(gn);
                partial[s_off + idx] = sgG[(r0 + 4u) * 8u + c0];
                partial[s_off + half_st + idx] = sgU[(r0 + 4u) * 8u + c0];
            }
        }
    }
}

kernel void mg_nvfp4_gate_up_v2_sg16(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wg_fp4       [[buffer(1)]],
    device const uchar* wg_sc        [[buffer(2)]],
    device const uchar* wu_fp4       [[buffer(3)]],
    device const uchar* wu_sc        [[buffer(4)]],
    device bfloat* y                 [[buffer(5)]],
    device float* partial            [[buffer(6)]],
    constant MgGateUpV2Params& p     [[buffer(7)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 32u;
    uint s = tgid.z;
    if (n0 >= p.inter || p.M == 0u || p.M > 16u || p.K == 0u || (p.K & 15u) != 0u ||
        p.num_splits == 0u || s >= p.num_splits) return;

    uint k_tiles = (p.K + 63u) >> 6u;
    uint t_per = (k_tiles + p.num_splits - 1u) / p.num_splits;
    uint k_start = uint(min(ulong(p.K), ulong(s) * ulong(t_per) * 64ul));
    uint k_end   = uint(min(ulong(p.K), ulong(s + 1u) * ulong(t_per) * 64ul));

    threadgroup bfloat smX[16 * 68];
    alignas(16) threadgroup bfloat smW[32 * 68];
    simdgroup_matrix<float, 8, 8> accG0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> accG1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> accU0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> accU1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint sg_c = sg_id * 8u;
    uint cur_g256_g = 0xFFFFFFFFu, cur_g256_u = 0xFFFFFFFFu;
    float sc_g = 0.0f, bias_g = 0.0f, sc_u = 0.0f, bias_u = 0.0f;

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        mg_v2_load_x16_k64(x, p.M, p.K, k0, k_end, tid, smX);
        mg_v2_load_w32_k64(wg_fp4, wg_sc, p.inter, p.K, p.gsg, n0, k0, k_end, tid, cur_g256_g, sc_g, bias_g, smW);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma0, ma1, mb;
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_load(ma0, smX + kk, 68u);
            simdgroup_multiply_accumulate(accG0, ma0, mb, accG0);
            simdgroup_load(ma1, smX + 8u * 68u + kk, 68u);
            simdgroup_multiply_accumulate(accG1, ma1, mb, accG1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mg_v2_load_w32_k64(wu_fp4, wu_sc, p.inter, p.K, p.gsu, n0, k0, k_end, tid, cur_g256_u, sc_u, bias_u, smW);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma0, ma1, mb;
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_load(ma0, smX + kk, 68u);
            simdgroup_multiply_accumulate(accU0, ma0, mb, accU0);
            simdgroup_load(ma1, smX + 8u * 68u + kk, 68u);
            simdgroup_multiply_accumulate(accU1, ma1, mb, accU1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgG0 = reinterpret_cast<threadgroup float*>(smW) + sg_id * 64u;
    threadgroup float* sgU0 = sgG0 + 256u;
    threadgroup float* sgG1 = sgG0 + 512u;
    threadgroup float* sgU1 = sgG0 + 768u;
    simdgroup_store(accG0, sgG0, 8u);
    simdgroup_store(accU0, sgU0, 8u);
    simdgroup_store(accG1, sgG1, 8u);
    simdgroup_store(accU1, sgU1, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < p.inter) {
        if (p.num_splits == 1u) {
            if (r0 < p.M) {
                float gv = sgG0[r0 * 8u + c0], uv = sgU0[r0 * 8u + c0];
                y[ulong(r0) * ulong(p.inter) + ulong(gn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
            }
            if (r0 + 4u < p.M) {
                float gv = sgG0[(r0 + 4u) * 8u + c0], uv = sgU0[(r0 + 4u) * 8u + c0];
                y[ulong(r0 + 4u) * ulong(p.inter) + ulong(gn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
            }
            if (r0 + 8u < p.M) {
                float gv = sgG1[r0 * 8u + c0], uv = sgU1[r0 * 8u + c0];
                y[ulong(r0 + 8u) * ulong(p.inter) + ulong(gn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
            }
            if (r0 + 12u < p.M) {
                float gv = sgG1[(r0 + 4u) * 8u + c0], uv = sgU1[(r0 + 4u) * 8u + c0];
                y[ulong(r0 + 12u) * ulong(p.inter) + ulong(gn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
            }
        } else {
            ulong s_off = ulong(s) * ulong(p.split_stride);
            ulong half_st = ulong(p.split_half);
            if (r0 < p.M) {
                ulong idx = ulong(r0) * ulong(p.inter) + ulong(gn);
                partial[s_off + idx] = sgG0[r0 * 8u + c0];
                partial[s_off + half_st + idx] = sgU0[r0 * 8u + c0];
            }
            if (r0 + 4u < p.M) {
                ulong idx = ulong(r0 + 4u) * ulong(p.inter) + ulong(gn);
                partial[s_off + idx] = sgG0[(r0 + 4u) * 8u + c0];
                partial[s_off + half_st + idx] = sgU0[(r0 + 4u) * 8u + c0];
            }
            if (r0 + 8u < p.M) {
                ulong idx = ulong(r0 + 8u) * ulong(p.inter) + ulong(gn);
                partial[s_off + idx] = sgG1[r0 * 8u + c0];
                partial[s_off + half_st + idx] = sgU1[r0 * 8u + c0];
            }
            if (r0 + 12u < p.M) {
                ulong idx = ulong(r0 + 12u) * ulong(p.inter) + ulong(gn);
                partial[s_off + idx] = sgG1[(r0 + 4u) * 8u + c0];
                partial[s_off + half_st + idx] = sgU1[(r0 + 4u) * 8u + c0];
            }
        }
    }
}

kernel void mg_gate_up_splitk_reduce_swiglu(
    device const float* partial      [[buffer(0)]],
    device bfloat* y                 [[buffer(1)]],
    constant MgGateUpV2Params& p     [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]])
{
    uint n = p.M * p.inter;
    uint idx = gid * 4u;
    if (idx >= n || p.num_splits == 0u) return;
    ulong half_st = ulong(p.split_half);
    ulong stride = ulong(p.split_stride);
    if (idx + 3u < n) {
        float4 gs = float4(0.0f);
        float4 us = float4(0.0f);
        for (uint s = 0u; s < p.num_splits; ++s) {
            ulong base = ulong(s) * stride + ulong(idx);
            gs += reinterpret_cast<device const float4*>(partial + base)[0];
            us += reinterpret_cast<device const float4*>(partial + base + half_st)[0];
        }
        float4 out = (gs / (1.0f + exp(-gs))) * us;
        reinterpret_cast<device bfloat4*>(y + idx)[0] = bfloat4(out);
    } else {
        for (uint i = idx; i < n; ++i) {
            float gs = 0.0f;
            float us = 0.0f;
            for (uint s = 0u; s < p.num_splits; ++s) {
                ulong base = ulong(s) * stride + ulong(i);
                gs += partial[base];
                us += partial[base + half_st];
            }
            y[i] = bfloat((gs / (1.0f + exp(-gs))) * us);
        }
    }
}

kernel void mg_nvfp4_lm_head_v2_sg8(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device float* logits_out         [[buffer(3)]],
    constant MgLmHeadParams& p       [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 32u;
    if (n0 >= p.V || p.M == 0u || p.M > 8u || p.K == 0u || (p.K & 15u) != 0u) return;

    threadgroup bfloat smX[8 * 68];
    alignas(16) threadgroup bfloat smW[32 * 68];
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr = tid >> 4u;
    uint xc = (tid & 15u) * 4u;
    uint sg_c = sg_id * 8u;
    uint cur_g256 = 0xFFFFFFFFu;
    float sc_c = 0.0f, bias_c = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint xk = k0 + xc;
        threadgroup bfloat4* dx = reinterpret_cast<threadgroup bfloat4*>(smX + xr * 68u + xc);
        dx[0] = (xr < p.M && xk < p.K)
            ? reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(p.K) + ulong(xk))[0]
            : bfloat4(0.0bf);
        mg_v2_load_w32_k64(w_fp4, w_sc, p.V, p.K, p.gscale, n0, k0, p.K, tid, cur_g256, sc_c, bias_c, smW);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb;
            simdgroup_load(ma, smX + kk, 68u);
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgOut = reinterpret_cast<threadgroup float*>(smW) + sg_id * 64u;
    simdgroup_store(acc, sgOut, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < p.V) {
        float inv_sc = (p.softcap > 0.0f) ? (p.out_mult / p.softcap) : p.out_mult;
        if (r0 < p.M) {
            float v = sgOut[r0 * 8u + c0];
            logits_out[ulong(r0) * ulong(p.V) + ulong(gn)] =
                (p.softcap > 0.0f) ? (p.softcap * tanh(v * inv_sc)) : (v * inv_sc);
        }
        if (r0 + 4u < p.M) {
            float v = sgOut[(r0 + 4u) * 8u + c0];
            logits_out[ulong(r0 + 4u) * ulong(p.V) + ulong(gn)] =
                (p.softcap > 0.0f) ? (p.softcap * tanh(v * inv_sc)) : (v * inv_sc);
        }
    }
}

kernel void mg_nvfp4_lm_head_v2_sg16(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device float* logits_out         [[buffer(3)]],
    constant MgLmHeadParams& p       [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 32u;
    if (n0 >= p.V || p.M == 0u || p.M > 16u || p.K == 0u || (p.K & 15u) != 0u) return;

    threadgroup bfloat smX[16 * 68];
    alignas(16) threadgroup bfloat smW[32 * 68];
    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint sg_c = sg_id * 8u;
    uint cur_g256 = 0xFFFFFFFFu;
    float sc_c = 0.0f, bias_c = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        mg_v2_load_x16_k64(x, p.M, p.K, k0, p.K, tid, smX);
        mg_v2_load_w32_k64(w_fp4, w_sc, p.V, p.K, p.gscale, n0, k0, p.K, tid, cur_g256, sc_c, bias_c, smW);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma0, ma1, mb;
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_load(ma0, smX + kk, 68u);
            simdgroup_multiply_accumulate(acc0, ma0, mb, acc0);
            simdgroup_load(ma1, smX + 8u * 68u + kk, 68u);
            simdgroup_multiply_accumulate(acc1, ma1, mb, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgOut0 = reinterpret_cast<threadgroup float*>(smW) + sg_id * 64u;
    threadgroup float* sgOut1 = sgOut0 + 256u;
    simdgroup_store(acc0, sgOut0, 8u);
    simdgroup_store(acc1, sgOut1, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    if (gn < p.V) {
        float inv_sc = (p.softcap > 0.0f) ? (p.out_mult / p.softcap) : p.out_mult;
        if (r0 < p.M) {
            float v = sgOut0[r0 * 8u + c0];
            logits_out[ulong(r0) * ulong(p.V) + ulong(gn)] =
                (p.softcap > 0.0f) ? (p.softcap * tanh(v * inv_sc)) : (v * inv_sc);
        }
        if (r0 + 4u < p.M) {
            float v = sgOut0[(r0 + 4u) * 8u + c0];
            logits_out[ulong(r0 + 4u) * ulong(p.V) + ulong(gn)] =
                (p.softcap > 0.0f) ? (p.softcap * tanh(v * inv_sc)) : (v * inv_sc);
        }
        if (r0 + 8u < p.M) {
            float v = sgOut1[r0 * 8u + c0];
            logits_out[ulong(r0 + 8u) * ulong(p.V) + ulong(gn)] =
                (p.softcap > 0.0f) ? (p.softcap * tanh(v * inv_sc)) : (v * inv_sc);
        }
        if (r0 + 12u < p.M) {
            float v = sgOut1[(r0 + 4u) * 8u + c0];
            logits_out[ulong(r0 + 12u) * ulong(p.V) + ulong(gn)] =
                (p.softcap > 0.0f) ? (p.softcap * tanh(v * inv_sc)) : (v * inv_sc);
        }
    }
}

#if __METAL_VERSION__ >= 400
// Each INT4 row has K/256 complete groups, so the scale for a
// 16-element block is simply its global index divided by 16.
kernel void mg_dequant_int4_flat(
    device const uint2* weights   [[buffer(0)]],
    device const half2* scales    [[buffer(1)]],
    device bfloat4* out           [[buffer(2)]],
    constant MgNvfp4GemvParams& p [[buffer(3)]],
    uint gid                      [[thread_position_in_grid]])
{
    if (ulong(gid) >= ulong(p.N) * ulong(p.K >> 4u)) return;
    const float2 so = float2(scales[gid >> 4u]);
    const uint2 bw = weights[gid];
    float4 f0, f1, f2, f3;
    mg_unpack16_q_exact(bw.x, bw.y, so.x, so.y, f0, f1, f2, f3);
    const ulong base = ulong(gid) * 4u;
    out[base] = bfloat4(f0);
    out[base + 1] = bfloat4(f1);
    out[base + 2] = bfloat4(f2);
    out[base + 3] = bfloat4(f3);
}

kernel void mg_dequant_nvfp4_bf16(
    device const uchar* w_fp4        [[buffer(0)]],
    device const uchar* w_sc         [[buffer(1)]],
    device bfloat* out               [[buffer(2)]],
    constant MgNvfp4GemvParams& p    [[buffer(3)]],
    uint gid                         [[thread_position_in_grid]])
{
    ulong total_blks = ulong(p.N) * ulong(p.K >> 4u);
    if (ulong(gid) >= total_blks) return;
    float sc = 0.0f, off = 0.0f;
    if (kMgIsInt4) {
        ulong k_blks = ulong(p.K >> 4u);
        ulong row = ulong(gid) / k_blks;
        uint g16 = uint(ulong(gid) - row * k_blks);
        mg_read_sc_off_b16(w_sc, row, p.K, g16, p.gscale, sc, off);
    } else {
        sc = mg_decode_e4m3(w_sc[gid]) * p.gscale;
    }
    uint2 bw = reinterpret_cast<device const uint2*>(w_fp4)[gid];
    float4 f0, f1, f2, f3;
    mg_unpack16_q_exact(bw.x, bw.y, sc, off, f0, f1, f2, f3);
    device bfloat4* dst = reinterpret_cast<device bfloat4*>(out + ulong(gid) * 16u);
    dst[0] = bfloat4(f0);
    dst[1] = bfloat4(f1);
    dst[2] = bfloat4(f2);
    dst[3] = bfloat4(f3);
}

kernel void mg_bf16_gemm_mpp128x64(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* w           [[buffer(1)]],
    device bfloat* y                 [[buffer(2)]],
    constant MgNvfp4GemvParams& p    [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 128u;
    if (n0 >= p.N || m0 >= p.M) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(w), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.N)));
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        y, dextents<int32_t, 2>(int32_t(p.N), int32_t(p.M)));
    constexpr auto desc = matmul2d_descriptor(128, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int32_t(m0));
    auto mB = tB.slice(0, int32_t(n0));
    auto mC = tC.slice(int32_t(n0), int32_t(m0));
    op.run(mA, mB, mC);
}

kernel void mg_nvfp4_gemm_mpp(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device bfloat* y                 [[buffer(3)]],
    constant MgNvfp4GemvParams& p    [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 128u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat sB[64 * 64];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(
        sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
    }

    uint br = tid >> 2u;
    uint bc = (tid & 3u) * 16u;
    uint gn = n0 + br;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256 = 0xFFFFFFFFu;
    float sc_c = 0.0f, bias_c = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint b_gk = k0 + bc;
        threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + bc);
        if (gn < p.N && b_gk < p.K) {
            float4 f0, f1, f2, f3;
            mg_load_unpack16_hoisted(w_fp4, w_sc, ulong(gn), p.K, b_gk, p.gscale, w_stride,
                                     cur_g256, sc_c, bias_c, f0, f1, f2, f3);
            dst_b[0] = bfloat4(f0);
            dst_b[1] = bfloat4(f1);
            dst_b[2] = bfloat4(f2);
            dst_b[3] = bfloat4(f3);
        } else {
            dst_b[0] = bfloat4(0.0bf);
            dst_b[1] = bfloat4(0.0bf);
            dst_b[2] = bfloat4(0.0bf);
            dst_b[3] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < p.N) {
                y[ulong(gmm) * ulong(p.N) + ulong(gnn)] = bfloat(cOut[i]);
            }
        }
    }
}

kernel void mg_nvfp4_gemm_mpp16_splitk(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device float* partial            [[buffer(3)]],
    constant MgNvfp4GemvParams& p    [[buffer(4)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u;
    uint m0 = tgid.y * 16u;
    uint s = tgid.z;
    if (n0 >= p.N || m0 >= p.M || s >= 4u) return;

    uint k_tiles = (p.K + 127u) >> 7u;
    uint t_per = (k_tiles + 3u) >> 2u;
    uint k_start = (s * t_per) << 7u;
    uint k_end = min(p.K, ((s + 1u) * t_per) << 7u);

    threadgroup bfloat sB[32 * 128];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(
        sB, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
    }

    uint b_r0 = tid >> 3u;
    uint b_c = (tid & 7u) * 16u;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    float sc_c[2] = {0.0f, 0.0f}, bias_c[2] = {0.0f, 0.0f};

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        uint b_gk = k0 + b_c;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 16u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 128u + b_c);
            if (gn < p.N && b_gk < k_end) {
                float4 f0, f1, f2, f3;
                mg_load_unpack16_hoisted(w_fp4, w_sc, ulong(gn), p.K, b_gk, p.gscale, w_stride,
                                         cur_g256[p2], sc_c[p2], bias_c[p2], f0, f1, f2, f3);
                dst_b[0] = bfloat4(f0);
                dst_b[1] = bfloat4(f1);
                dst_b[2] = bfloat4(f2);
                dst_b[3] = bfloat4(f3);
            } else {
                dst_b[0] = bfloat4(0.0bf);
                dst_b[1] = bfloat4(0.0bf);
                dst_b[2] = bfloat4(0.0bf);
                dst_b[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ulong s_off = ulong(s) * ulong(p.M) * ulong(p.N);
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < p.N) {
                partial[s_off + ulong(gmm) * ulong(p.N) + ulong(gnn)] = cOut[i];
            }
        }
    }
}

kernel void mg_splitk4_reduce_bf16(
    device const float* partial      [[buffer(0)]],
    device bfloat* y                 [[buffer(1)]],
    constant MgSwigluParams& p       [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]])
{
    uint idx = gid * 4u;
    if (idx >= p.n) return;
    ulong stride = ulong(p.n);
    if (idx + 3u < p.n) {
        device const float4* p0 = reinterpret_cast<device const float4*>(partial + idx);
        device const float4* p1 = reinterpret_cast<device const float4*>(partial + stride + idx);
        device const float4* p2 = reinterpret_cast<device const float4*>(partial + 2u * stride + idx);
        device const float4* p3 = reinterpret_cast<device const float4*>(partial + 3u * stride + idx);
        reinterpret_cast<device bfloat4*>(y + idx)[0] = bfloat4(p0[0] + p1[0] + p2[0] + p3[0]);
    } else {
        for (uint i = idx; i < p.n; ++i) {
            float sum = partial[i] + partial[stride + i] + partial[2u * stride + i] + partial[3u * stride + i];
            y[i] = bfloat(sum);
        }
    }
}

kernel void mg_nvfp4_gemm_mpp16(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device bfloat* y                 [[buffer(3)]],
    constant MgNvfp4GemvParams& p    [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u;
    uint m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat sB[32 * 128];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(
        sB, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
    }

    uint b_r0 = tid >> 3u;
    uint b_c = (tid & 7u) * 16u;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    float sc_c[2] = {0.0f, 0.0f}, bias_c[2] = {0.0f, 0.0f};

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint b_gk = k0 + b_c;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 16u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 128u + b_c);
            if (gn < p.N && b_gk < p.K) {
                float4 f0, f1, f2, f3;
                mg_load_unpack16_hoisted(w_fp4, w_sc, ulong(gn), p.K, b_gk, p.gscale, w_stride,
                                         cur_g256[p2], sc_c[p2], bias_c[p2], f0, f1, f2, f3);
                dst_b[0] = bfloat4(f0);
                dst_b[1] = bfloat4(f1);
                dst_b[2] = bfloat4(f2);
                dst_b[3] = bfloat4(f3);
            } else {
                dst_b[0] = bfloat4(0.0bf);
                dst_b[1] = bfloat4(0.0bf);
                dst_b[2] = bfloat4(0.0bf);
                dst_b[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < p.N) {
                y[ulong(gmm) * ulong(p.N) + ulong(gnn)] = bfloat(cOut[i]);
            }
        }
    }
}

kernel void mg_nvfp4_qkvg_mpp16(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wq_fp4       [[buffer(1)]],
    device const uchar* wq_sc        [[buffer(2)]],
    device const uchar* wk_fp4       [[buffer(3)]],
    device const uchar* wk_sc        [[buffer(4)]],
    device const uchar* wv_fp4       [[buffer(5)]],
    device const uchar* wv_sc        [[buffer(6)]],
    device const uchar* wg_fp4       [[buffer(7)]],
    device const uchar* wg_sc        [[buffer(8)]],
    device bfloat* yq                [[buffer(9)]],
    device bfloat* yk                [[buffer(10)]],
    device bfloat* yv                [[buffer(11)]],
    device bfloat* yg                [[buffer(12)]],
    constant MgNvfp4QkvgParams& p    [[buffer(13)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    uint global_n0 = tgid.x * 32u;
    uint m0 = tgid.y * 16u;
    if (m0 >= p.M) return;

    device const uchar* w_fp4;
    device const uchar* w_sc;
    device bfloat* y;
    uint n0;
    uint N;
    float gscale;
    if (global_n0 < p.Nq) {
        w_fp4 = wq_fp4; w_sc = wq_sc; y = yq; n0 = global_n0; N = p.Nq; gscale = p.gsq;
    } else if (global_n0 < p.Nq + p.Nk) {
        w_fp4 = wk_fp4; w_sc = wk_sc; y = yk; n0 = global_n0 - p.Nq; N = p.Nk; gscale = p.gsk;
    } else if (global_n0 < p.Nq + p.Nk + p.Nv) {
        w_fp4 = wv_fp4; w_sc = wv_sc; y = yv; n0 = global_n0 - p.Nq - p.Nk; N = p.Nv; gscale = p.gsv;
    } else {
        uint off = p.Nq + p.Nk + p.Nv;
        if (global_n0 >= off + p.Ng) return;
        w_fp4 = wg_fp4; w_sc = wg_sc; y = yg; n0 = global_n0 - off; N = p.Ng; gscale = p.gsg;
    }

    threadgroup bfloat sB[32 * 128];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(
        sB, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
    }

    uint b_r0 = tid >> 3u;
    uint b_c = (tid & 7u) * 16u;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    float sc_c[2] = {0.0f, 0.0f}, bias_c[2] = {0.0f, 0.0f};

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint b_gk = k0 + b_c;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 16u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 128u + b_c);
            if (gn < N && b_gk < p.K) {
                float4 f0, f1, f2, f3;
                mg_load_unpack16_hoisted(w_fp4, w_sc, ulong(gn), p.K, b_gk, gscale, w_stride,
                                         cur_g256[p2], sc_c[p2], bias_c[p2], f0, f1, f2, f3);
                dst_b[0] = bfloat4(f0);
                dst_b[1] = bfloat4(f1);
                dst_b[2] = bfloat4(f2);
                dst_b[3] = bfloat4(f3);
            } else {
                dst_b[0] = bfloat4(0.0bf);
                dst_b[1] = bfloat4(0.0bf);
                dst_b[2] = bfloat4(0.0bf);
                dst_b[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < N) {
                y[ulong(gmm) * ulong(N) + ulong(gnn)] = bfloat(cOut[i]);
            }
        }
    }
}

kernel void mg_nvfp4_gate_up_swiglu_mpp16(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wg_fp4       [[buffer(1)]],
    device const uchar* wg_sc        [[buffer(2)]],
    device const uchar* wu_fp4       [[buffer(3)]],
    device const uchar* wu_sc        [[buffer(4)]],
    device bfloat* y                 [[buffer(5)]],
    constant MgNvfp4GateUpParams& p  [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u;
    uint m0 = tgid.y * 16u;
    if (n0 >= p.inter || m0 >= p.M) return;

    threadgroup bfloat sB[32 * 128];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(
        sB, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cGate = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    auto cUp   = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) {
            cGate[i] = 0.0f;
            cUp[i] = 0.0f;
        }
    }

    uint b_r0 = tid >> 3u;
    uint b_c = (tid & 7u) * 16u;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256_g[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    uint cur_g256_u[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    float sc_g[2] = {0.0f, 0.0f}, bias_g[2] = {0.0f, 0.0f};
    float sc_u[2] = {0.0f, 0.0f}, bias_u[2] = {0.0f, 0.0f};

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint b_gk = k0 + b_c;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 16u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 128u + b_c);
            if (gn < p.inter && b_gk < p.K) {
                float4 f0, f1, f2, f3;
                mg_load_unpack16_hoisted(wg_fp4, wg_sc, ulong(gn), p.K, b_gk, p.gsg, w_stride,
                                         cur_g256_g[p2], sc_g[p2], bias_g[p2], f0, f1, f2, f3);
                dst_b[0] = bfloat4(f0);
                dst_b[1] = bfloat4(f1);
                dst_b[2] = bfloat4(f2);
                dst_b[3] = bfloat4(f3);
            } else {
                dst_b[0] = bfloat4(0.0bf);
                dst_b[1] = bfloat4(0.0bf);
                dst_b[2] = bfloat4(0.0bf);
                dst_b[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cGate);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 16u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 128u + b_c);
            if (gn < p.inter && b_gk < p.K) {
                float4 f0, f1, f2, f3;
                mg_load_unpack16_hoisted(wu_fp4, wu_sc, ulong(gn), p.K, b_gk, p.gsu, w_stride,
                                         cur_g256_u[p2], sc_u[p2], bias_u[p2], f0, f1, f2, f3);
                dst_b[0] = bfloat4(f0);
                dst_b[1] = bfloat4(f1);
                dst_b[2] = bfloat4(f2);
                dst_b[3] = bfloat4(f3);
            } else {
                dst_b[0] = bfloat4(0.0bf);
                dst_b[1] = bfloat4(0.0bf);
                dst_b[2] = bfloat4(0.0bf);
                dst_b[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, cUp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) {
            auto idx = cGate.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < p.inter) {
                float gv = cGate[i];
                float uv = cUp[i];
                y[ulong(gmm) * ulong(p.inter) + ulong(gnn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
            }
        }
    }
}

kernel void mg_nvfp4_gemm_mpp32(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device bfloat* y                 [[buffer(3)]],
    constant MgNvfp4GemvParams& p    [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat sB[64 * 64];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(
        sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
    }

    uint b_r0 = tid >> 2u;
    uint b_c = (tid & 3u) * 16u;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    float sc_c[2] = {0.0f, 0.0f}, bias_c[2] = {0.0f, 0.0f};

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint b_gk = k0 + b_c;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 32u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + b_c);
            if (gn < p.N && b_gk < p.K) {
                float4 f0, f1, f2, f3;
                mg_load_unpack16_hoisted(w_fp4, w_sc, ulong(gn), p.K, b_gk, p.gscale, w_stride,
                                         cur_g256[p2], sc_c[p2], bias_c[p2], f0, f1, f2, f3);
                dst_b[0] = bfloat4(f0);
                dst_b[1] = bfloat4(f1);
                dst_b[2] = bfloat4(f2);
                dst_b[3] = bfloat4(f3);
            } else {
                dst_b[0] = bfloat4(0.0bf);
                dst_b[1] = bfloat4(0.0bf);
                dst_b[2] = bfloat4(0.0bf);
                dst_b[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < p.N) {
                y[ulong(gmm) * ulong(p.N) + ulong(gnn)] = bfloat(cOut[i]);
            }
        }
    }
}

// ===== E5-M3: Prefill Linear GEMM Optimization (M >= 17, Metal 4.0) =====
kernel void mg_dequant_qkvg_nvfp4_bf16(
    device const uchar* wq_fp4 [[buffer(0)]],
    device const uchar* wq_sc  [[buffer(1)]],
    device const uchar* wk_fp4 [[buffer(2)]],
    device const uchar* wk_sc  [[buffer(3)]],
    device const uchar* wv_fp4 [[buffer(4)]],
    device const uchar* wv_sc  [[buffer(5)]],
    device const uchar* wg_fp4 [[buffer(6)]],
    device const uchar* wg_sc  [[buffer(7)]],
    device bfloat* out         [[buffer(8)]],
    constant MgBf16QkvgParams& p [[buffer(9)]],
    uint gid                   [[thread_position_in_grid]])
{
    ulong k_blks = ulong(p.K >> 4u);
    ulong bq = ulong(p.Nq) * k_blks;
    ulong bk = ulong(p.Nk) * k_blks;
    ulong bv = ulong(p.Nv) * k_blks;
    ulong bg = ulong(p.Ng) * k_blks;
    ulong idx = ulong(gid);
    device const uchar* fp4;
    device const uchar* sc_buf;
    float gs;
    ulong local_blk;
    if (idx < bq) {
        fp4 = wq_fp4; sc_buf = wq_sc; gs = p.gsq; local_blk = idx;
    } else if (idx < bq + bk) {
        fp4 = wk_fp4; sc_buf = wk_sc; gs = p.gsk; local_blk = idx - bq;
    } else if (idx < bq + bk + bv) {
        fp4 = wv_fp4; sc_buf = wv_sc; gs = p.gsv; local_blk = idx - bq - bk;
    } else if (idx < bq + bk + bv + bg) {
        fp4 = wg_fp4; sc_buf = wg_sc; gs = p.gsg; local_blk = idx - bq - bk - bv;
    } else {
        return;
    }
    float sc = 0.0f, off = 0.0f;
    if (kMgIsInt4) {
        ulong row = local_blk / k_blks;
        uint g16 = uint(local_blk - row * k_blks);
        mg_read_sc_off_b16(sc_buf, row, p.K, g16, gs, sc, off);
    } else {
        sc = mg_decode_e4m3(sc_buf[local_blk]) * gs;
    }
    uint2 bw = reinterpret_cast<device const uint2*>(fp4)[local_blk];
    float4 f0, f1, f2, f3;
    mg_unpack16_q_exact(bw.x, bw.y, sc, off, f0, f1, f2, f3);
    device bfloat4* dst = reinterpret_cast<device bfloat4*>(out + idx * 16u);
    dst[0] = bfloat4(f0);
    dst[1] = bfloat4(f1);
    dst[2] = bfloat4(f2);
    dst[3] = bfloat4(f3);
}

template<int BM, int SG, int BN = 64>
inline void mg_impl_bf16_gemm_mpp(
    device const bfloat* x,
    device const bfloat* w,
    device bfloat* y,
    constant MgBf16GemmParams& p,
    uint2 tgid)
{
    uint n0 = tgid.x * uint(BN);
    uint m0 = p.m_offset + tgid.y * uint(BM);
    if (n0 >= p.N || m0 >= p.M) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(w), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.N)));
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        y, dextents<int32_t, 2>(int32_t(p.N), int32_t(p.M)));
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, int32_t(m0));
    auto mB = tB.slice(0, int32_t(n0));
    auto mC = tC.slice(int32_t(n0), int32_t(m0));
    op.run(mA, mB, mC);
}

kernel void mg_bf16_gemm_mpp128x64_sg8(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w       [[buffer(1)]],
    device bfloat* y             [[buffer(2)]],
    constant MgBf16GemmParams& p [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]])
{
    mg_impl_bf16_gemm_mpp<128, 8>(x, w, y, p, tgid);
}

kernel void mg_bf16_gemm_mpp64x64_sg4(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w       [[buffer(1)]],
    device bfloat* y             [[buffer(2)]],
    constant MgBf16GemmParams& p [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]])
{
    mg_impl_bf16_gemm_mpp<64, 4>(x, w, y, p, tgid);
}

kernel void mg_bf16_gemm_mpp128x128_sg8(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w       [[buffer(1)]],
    device bfloat* y             [[buffer(2)]],
    constant MgBf16GemmParams& p [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]])
{
    mg_impl_bf16_gemm_mpp<128, 8, 128>(x, w, y, p, tgid);
}

kernel void mg_bf16_gemm_mpp128x64_grouped(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w       [[buffer(1)]],
    device bfloat* y             [[buffer(2)]],
    constant MgBf16GemmParams& p [[buffer(3)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]])
{
    mg_impl_bf16_gemm_mpp<128, 8>(x, w, y, p, uint2(tgid.y, tgid.z * grid.x + tgid.x));
}

kernel void mg_bf16_gemm_mpp128x64_sg4(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w       [[buffer(1)]],
    device bfloat* y             [[buffer(2)]],
    constant MgBf16GemmParams& p [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]])
{
    mg_impl_bf16_gemm_mpp<128, 4>(x, w, y, p, tgid);
}

kernel void mg_bf16_gemm_mpp64x64_sg8(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w       [[buffer(1)]],
    device bfloat* y             [[buffer(2)]],
    constant MgBf16GemmParams& p [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]])
{
    mg_impl_bf16_gemm_mpp<64, 8>(x, w, y, p, tgid);
}

kernel void mg_bf16_gemm_mpp32x64_sg4(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w       [[buffer(1)]],
    device bfloat* y             [[buffer(2)]],
    constant MgBf16GemmParams& p [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]])
{
    mg_impl_bf16_gemm_mpp<32, 4>(x, w, y, p, tgid);
}

template<int BM, int SG>
inline void mg_impl_bf16_qkvg_mpp(
    device const bfloat* x,
    device const bfloat* w,
    device bfloat* yq,
    device bfloat* yk,
    device bfloat* yv,
    device bfloat* yg,
    constant MgBf16QkvgParams& p,
    uint2 tgid)
{
    uint m0 = p.m_offset + tgid.y * uint(BM);
    if (m0 >= p.M) return;
    uint tq = (p.Nq + 63u) >> 6u;
    uint tk = (p.Nk + 63u) >> 6u;
    uint tv = (p.Nv + 63u) >> 6u;
    uint tg = (p.Ng + 63u) >> 6u;
    uint tx = tgid.x;
    uint n0, N;
    ulong w_row_off;
    device bfloat* y;
    if (tx < tq) {
        n0 = tx * 64u; N = p.Nq; w_row_off = 0u; y = yq;
    } else if (tx < tq + tk) {
        n0 = (tx - tq) * 64u; N = p.Nk; w_row_off = ulong(p.Nq); y = yk;
    } else if (tx < tq + tk + tv) {
        n0 = (tx - tq - tk) * 64u; N = p.Nv; w_row_off = ulong(p.Nq) + ulong(p.Nk); y = yv;
    } else if (tx < tq + tk + tv + tg) {
        n0 = (tx - tq - tk - tv) * 64u; N = p.Ng; w_row_off = ulong(p.Nq) + ulong(p.Nk) + ulong(p.Nv); y = yg;
    } else {
        return;
    }
    if (n0 >= N) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(w + w_row_off * ulong(p.K)), dextents<int32_t, 2>(int32_t(p.K), int32_t(N)));
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        y, dextents<int32_t, 2>(int32_t(N), int32_t(p.M)));
    constexpr auto desc = matmul2d_descriptor(BM, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, int32_t(m0));
    auto mB = tB.slice(0, int32_t(n0));
    auto mC = tC.slice(int32_t(n0), int32_t(m0));
    op.run(mA, mB, mC);
}

kernel void mg_bf16_qkvg_mpp128x64_sg8(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w       [[buffer(1)]],
    device bfloat* yq            [[buffer(2)]],
    device bfloat* yk            [[buffer(3)]],
    device bfloat* yv            [[buffer(4)]],
    device bfloat* yg            [[buffer(5)]],
    constant MgBf16QkvgParams& p [[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]])
{
    mg_impl_bf16_qkvg_mpp<128, 8>(x, w, yq, yk, yv, yg, p, tgid);
}

kernel void mg_bf16_qkvg_mpp128x64_sg4(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w       [[buffer(1)]],
    device bfloat* yq            [[buffer(2)]],
    device bfloat* yk            [[buffer(3)]],
    device bfloat* yv            [[buffer(4)]],
    device bfloat* yg            [[buffer(5)]],
    constant MgBf16QkvgParams& p [[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]])
{
    mg_impl_bf16_qkvg_mpp<128, 4>(x, w, yq, yk, yv, yg, p, tgid);
}

kernel void mg_bf16_qkvg_mpp64x64_sg8(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w       [[buffer(1)]],
    device bfloat* yq            [[buffer(2)]],
    device bfloat* yk            [[buffer(3)]],
    device bfloat* yv            [[buffer(4)]],
    device bfloat* yg            [[buffer(5)]],
    constant MgBf16QkvgParams& p [[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]])
{
    mg_impl_bf16_qkvg_mpp<64, 8>(x, w, yq, yk, yv, yg, p, tgid);
}

kernel void mg_bf16_qkvg_mpp32x64_sg4(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w       [[buffer(1)]],
    device bfloat* yq            [[buffer(2)]],
    device bfloat* yk            [[buffer(3)]],
    device bfloat* yv            [[buffer(4)]],
    device bfloat* yg            [[buffer(5)]],
    constant MgBf16QkvgParams& p [[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]])
{
    mg_impl_bf16_qkvg_mpp<32, 4>(x, w, yq, yk, yv, yg, p, tgid);
}

template<int BM, int SG, int BN = 64>
inline void mg_impl_bf16_swiglu_epilogue_mpp(
    device const bfloat* x,
    device const bfloat* w_up,
    device const bfloat* gate,
    device bfloat* y,
    constant MgBf16GemmParams& p,
    uint2 tgid)
{
    uint n0 = tgid.x * uint(BN);
    uint m0 = p.m_offset + tgid.y * uint(BM);
    if (n0 >= p.N || m0 >= p.M) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(w_up), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.N)));
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, int32_t(m0));
    auto mB = tB.slice(0, int32_t(n0));
    auto cUp = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cUp);
    for (uint i = 0u; i < cUp.get_capacity(); ++i) {
        if (cUp.is_valid_element(i)) {
            auto idx = cUp.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < p.N) {
                ulong off = ulong(gmm) * ulong(p.N) + ulong(gnn);
                float gv = float(gate[off]);
                y[off] = bfloat((gv / (1.0f + exp(-gv))) * cUp[i]);
            }
        }
    }
}

kernel void mg_bf16_gemm_swiglu_epilogue_mpp128x64_sg8(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w_up    [[buffer(1)]],
    device const bfloat* gate    [[buffer(2)]],
    device bfloat* y             [[buffer(3)]],
    constant MgBf16GemmParams& p [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]])
{
    mg_impl_bf16_swiglu_epilogue_mpp<128, 8>(x, w_up, gate, y, p, tgid);
}

kernel void mg_bf16_gemm_swiglu_epilogue_mpp64x64_sg4(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w_up    [[buffer(1)]],
    device const bfloat* gate    [[buffer(2)]],
    device bfloat* y             [[buffer(3)]],
    constant MgBf16GemmParams& p [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]])
{
    mg_impl_bf16_swiglu_epilogue_mpp<64, 4>(x, w_up, gate, y, p, tgid);
}

kernel void mg_bf16_gemm_swiglu_epilogue_mpp128x128_sg8(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w_up    [[buffer(1)]],
    device const bfloat* gate    [[buffer(2)]],
    device bfloat* y             [[buffer(3)]],
    constant MgBf16GemmParams& p [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]])
{
    mg_impl_bf16_swiglu_epilogue_mpp<128, 8, 128>(x, w_up, gate, y, p, tgid);
}

kernel void mg_bf16_gemm_swiglu_epilogue_mpp128x64_grouped(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w_up    [[buffer(1)]],
    device const bfloat* gate    [[buffer(2)]],
    device bfloat* y             [[buffer(3)]],
    constant MgBf16GemmParams& p [[buffer(4)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]])
{
    mg_impl_bf16_swiglu_epilogue_mpp<128, 8>(x, w_up, gate, y, p, uint2(tgid.y, tgid.z * grid.x + tgid.x));
}

kernel void mg_bf16_gemm_swiglu_epilogue_mpp128x64_sg4(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w_up    [[buffer(1)]],
    device const bfloat* gate    [[buffer(2)]],
    device bfloat* y             [[buffer(3)]],
    constant MgBf16GemmParams& p [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]])
{
    mg_impl_bf16_swiglu_epilogue_mpp<128, 4>(x, w_up, gate, y, p, tgid);
}

kernel void mg_bf16_gemm_swiglu_epilogue_mpp64x64_sg8(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w_up    [[buffer(1)]],
    device const bfloat* gate    [[buffer(2)]],
    device bfloat* y             [[buffer(3)]],
    constant MgBf16GemmParams& p [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]])
{
    mg_impl_bf16_swiglu_epilogue_mpp<64, 8>(x, w_up, gate, y, p, tgid);
}

kernel void mg_bf16_gemm_swiglu_epilogue_mpp32x64_sg4(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w_up    [[buffer(1)]],
    device const bfloat* gate    [[buffer(2)]],
    device bfloat* y             [[buffer(3)]],
    constant MgBf16GemmParams& p [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]])
{
    mg_impl_bf16_swiglu_epilogue_mpp<32, 4>(x, w_up, gate, y, p, tgid);
}

kernel void mg_bf16_gemm_mpp128x32_sg4(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant MgBf16GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    mg_impl_bf16_gemm_mpp<128, 4, 32>(x, w, y, p, tgid);
}

kernel void mg_bf16_gemm_swiglu_epilogue_mpp128x32_sg4(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* gate [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant MgBf16GemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    mg_impl_bf16_swiglu_epilogue_mpp<128, 4, 32>(x, w, gate, y, p, tgid);
}

kernel void mg_nvfp4_qkvg_mpp32(
    device const bfloat* x        [[buffer(0)]],
    device const uchar* wq_fp4    [[buffer(1)]],
    device const uchar* wq_sc     [[buffer(2)]],
    device const uchar* wk_fp4    [[buffer(3)]],
    device const uchar* wk_sc     [[buffer(4)]],
    device const uchar* wv_fp4    [[buffer(5)]],
    device const uchar* wv_sc     [[buffer(6)]],
    device const uchar* wg_fp4    [[buffer(7)]],
    device const uchar* wg_sc     [[buffer(8)]],
    device bfloat* yq             [[buffer(9)]],
    device bfloat* yk             [[buffer(10)]],
    device bfloat* yv             [[buffer(11)]],
    device bfloat* yg             [[buffer(12)]],
    constant MgNvfp4QkvgParams& p [[buffer(13)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    uint m0 = tgid.y * 32u;
    if (m0 >= p.M) return;
    uint tq = (p.Nq + 63u) >> 6u;
    uint tk = (p.Nk + 63u) >> 6u;
    uint tv = (p.Nv + 63u) >> 6u;
    uint tg = (p.Ng + 63u) >> 6u;
    uint tx = tgid.x;
    device const uchar* w_fp4;
    device const uchar* w_sc;
    device bfloat* y;
    uint n0, N;
    float gscale;
    if (tx < tq) {
        w_fp4 = wq_fp4; w_sc = wq_sc; y = yq; n0 = tx * 64u; N = p.Nq; gscale = p.gsq;
    } else if (tx < tq + tk) {
        w_fp4 = wk_fp4; w_sc = wk_sc; y = yk; n0 = (tx - tq) * 64u; N = p.Nk; gscale = p.gsk;
    } else if (tx < tq + tk + tv) {
        w_fp4 = wv_fp4; w_sc = wv_sc; y = yv; n0 = (tx - tq - tk) * 64u; N = p.Nv; gscale = p.gsv;
    } else if (tx < tq + tk + tv + tg) {
        w_fp4 = wg_fp4; w_sc = wg_sc; y = yg; n0 = (tx - tq - tk - tv) * 64u; N = p.Ng; gscale = p.gsg;
    } else {
        return;
    }
    if (n0 >= N) return;

    threadgroup bfloat sB[64 * 64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(
        sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
    }

    uint b_r0 = tid >> 2u;
    uint b_c = (tid & 3u) * 16u;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    float sc_c[2] = {0.0f, 0.0f}, bias_c[2] = {0.0f, 0.0f};

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint b_gk = k0 + b_c;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 32u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + b_c);
            if (gn < N && b_gk < p.K) {
                float4 f0, f1, f2, f3;
                mg_load_unpack16_hoisted(w_fp4, w_sc, ulong(gn), p.K, b_gk, gscale, w_stride,
                                         cur_g256[p2], sc_c[p2], bias_c[p2], f0, f1, f2, f3);
                dst_b[0] = bfloat4(f0);
                dst_b[1] = bfloat4(f1);
                dst_b[2] = bfloat4(f2);
                dst_b[3] = bfloat4(f3);
            } else {
                dst_b[0] = bfloat4(0.0bf);
                dst_b[1] = bfloat4(0.0bf);
                dst_b[2] = bfloat4(0.0bf);
                dst_b[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < N) {
                y[ulong(gmm) * ulong(N) + ulong(gnn)] = bfloat(cOut[i]);
            }
        }
    }
}

kernel void mg_nvfp4_gate_up_swiglu_mpp32(
    device const bfloat* x          [[buffer(0)]],
    device const uchar* wg_fp4      [[buffer(1)]],
    device const uchar* wg_sc       [[buffer(2)]],
    device const uchar* wu_fp4      [[buffer(3)]],
    device const uchar* wu_sc       [[buffer(4)]],
    device bfloat* y                [[buffer(5)]],
    constant MgNvfp4GateUpParams& p [[buffer(6)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.inter || m0 >= p.M) return;

    threadgroup bfloat sB[64 * 64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(
        sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cGate = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    auto cUp   = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) {
            cGate[i] = 0.0f;
            cUp[i] = 0.0f;
        }
    }

    uint b_r0 = tid >> 2u;
    uint b_c = (tid & 3u) * 16u;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256_g[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    uint cur_g256_u[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    float sc_g[2] = {0.0f, 0.0f}, bias_g[2] = {0.0f, 0.0f};
    float sc_u[2] = {0.0f, 0.0f}, bias_u[2] = {0.0f, 0.0f};

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint b_gk = k0 + b_c;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 32u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + b_c);
            if (gn < p.inter && b_gk < p.K) {
                float4 f0, f1, f2, f3;
                mg_load_unpack16_hoisted(wg_fp4, wg_sc, ulong(gn), p.K, b_gk, p.gsg, w_stride,
                                         cur_g256_g[p2], sc_g[p2], bias_g[p2], f0, f1, f2, f3);
                dst_b[0] = bfloat4(f0);
                dst_b[1] = bfloat4(f1);
                dst_b[2] = bfloat4(f2);
                dst_b[3] = bfloat4(f3);
            } else {
                dst_b[0] = bfloat4(0.0bf);
                dst_b[1] = bfloat4(0.0bf);
                dst_b[2] = bfloat4(0.0bf);
                dst_b[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cGate);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 32u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + b_c);
            if (gn < p.inter && b_gk < p.K) {
                float4 f0, f1, f2, f3;
                mg_load_unpack16_hoisted(wu_fp4, wu_sc, ulong(gn), p.K, b_gk, p.gsu, w_stride,
                                         cur_g256_u[p2], sc_u[p2], bias_u[p2], f0, f1, f2, f3);
                dst_b[0] = bfloat4(f0);
                dst_b[1] = bfloat4(f1);
                dst_b[2] = bfloat4(f2);
                dst_b[3] = bfloat4(f3);
            } else {
                dst_b[0] = bfloat4(0.0bf);
                dst_b[1] = bfloat4(0.0bf);
                dst_b[2] = bfloat4(0.0bf);
                dst_b[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cUp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) {
            auto idx = cGate.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < p.inter) {
                float gv = cGate[i];
                y[ulong(gmm) * ulong(p.inter) + ulong(gnn)] = bfloat((gv / (1.0f + exp(-gv))) * cUp[i]);
            }
        }
    }
}

kernel void mg_nvfp4_gemm_mpp32_splitk4(
    device const bfloat* x        [[buffer(0)]],
    device const uchar* w_fp4     [[buffer(1)]],
    device const uchar* w_sc      [[buffer(2)]],
    device float* partial         [[buffer(3)]],
    constant MgNvfp4GemvParams& p [[buffer(4)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    uint s = tgid.z;
    if (n0 >= p.N || m0 >= p.M || s >= 4u) return;

    uint k_tiles = (p.K + 63u) >> 6u;
    uint t_per = (k_tiles + 3u) >> 2u;
    uint k_start = (s * t_per) << 6u;
    uint k_end = min(p.K, ((s + 1u) * t_per) << 6u);

    threadgroup bfloat sB[64 * 64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(
        sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
    }

    uint b_r0 = tid >> 2u;
    uint b_c = (tid & 3u) * 16u;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    float sc_c[2] = {0.0f, 0.0f}, bias_c[2] = {0.0f, 0.0f};

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        uint b_gk = k0 + b_c;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 32u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + b_c);
            if (gn < p.N && b_gk < k_end) {
                float4 f0, f1, f2, f3;
                mg_load_unpack16_hoisted(w_fp4, w_sc, ulong(gn), p.K, b_gk, p.gscale, w_stride,
                                         cur_g256[p2], sc_c[p2], bias_c[p2], f0, f1, f2, f3);
                dst_b[0] = bfloat4(f0);
                dst_b[1] = bfloat4(f1);
                dst_b[2] = bfloat4(f2);
                dst_b[3] = bfloat4(f3);
            } else {
                dst_b[0] = bfloat4(0.0bf);
                dst_b[1] = bfloat4(0.0bf);
                dst_b[2] = bfloat4(0.0bf);
                dst_b[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ulong s_off = ulong(s) * ulong(p.M) * ulong(p.N);
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < p.N) {
                partial[s_off + ulong(gmm) * ulong(p.N) + ulong(gnn)] = cOut[i];
            }
        }
    }
}

kernel void mg_nvfp4_qkvg_mpp64(
    device const bfloat* x        [[buffer(0)]],
    device const uchar* wq_fp4    [[buffer(1)]],
    device const uchar* wq_sc     [[buffer(2)]],
    device const uchar* wk_fp4    [[buffer(3)]],
    device const uchar* wk_sc     [[buffer(4)]],
    device const uchar* wv_fp4    [[buffer(5)]],
    device const uchar* wv_sc     [[buffer(6)]],
    device const uchar* wg_fp4    [[buffer(7)]],
    device const uchar* wg_sc     [[buffer(8)]],
    device bfloat* yq             [[buffer(9)]],
    device bfloat* yk             [[buffer(10)]],
    device bfloat* yv             [[buffer(11)]],
    device bfloat* yg             [[buffer(12)]],
    constant MgNvfp4QkvgParams& p [[buffer(13)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    uint m0 = tgid.y * 64u;
    if (m0 >= p.M) return;
    uint tq = (p.Nq + 63u) >> 6u;
    uint tk = (p.Nk + 63u) >> 6u;
    uint tv = (p.Nv + 63u) >> 6u;
    uint tg = (p.Ng + 63u) >> 6u;
    uint tx = tgid.x;
    device const uchar* w_fp4;
    device const uchar* w_sc;
    device bfloat* y;
    uint n0, N;
    float gscale;
    if (tx < tq) {
        w_fp4 = wq_fp4; w_sc = wq_sc; y = yq; n0 = tx * 64u; N = p.Nq; gscale = p.gsq;
    } else if (tx < tq + tk) {
        w_fp4 = wk_fp4; w_sc = wk_sc; y = yk; n0 = (tx - tq) * 64u; N = p.Nk; gscale = p.gsk;
    } else if (tx < tq + tk + tv) {
        w_fp4 = wv_fp4; w_sc = wv_sc; y = yv; n0 = (tx - tq - tk) * 64u; N = p.Nv; gscale = p.gsv;
    } else if (tx < tq + tk + tv + tg) {
        w_fp4 = wg_fp4; w_sc = wg_sc; y = yg; n0 = (tx - tq - tk - tv) * 64u; N = p.Ng; gscale = p.gsg;
    } else {
        return;
    }
    if (n0 >= N) return;

    threadgroup bfloat sB[64 * 64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(
        sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
    }

    uint br = tid >> 2u;
    uint bc = (tid & 3u) * 16u;
    uint gn = n0 + br;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256 = 0xFFFFFFFFu;
    float sc_c = 0.0f, bias_c = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint b_gk = k0 + bc;
        threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + bc);
        if (gn < N && b_gk < p.K) {
            float4 f0, f1, f2, f3;
            mg_load_unpack16_hoisted(w_fp4, w_sc, ulong(gn), p.K, b_gk, gscale, w_stride,
                                     cur_g256, sc_c, bias_c, f0, f1, f2, f3);
            dst_b[0] = bfloat4(f0);
            dst_b[1] = bfloat4(f1);
            dst_b[2] = bfloat4(f2);
            dst_b[3] = bfloat4(f3);
        } else {
            dst_b[0] = bfloat4(0.0bf);
            dst_b[1] = bfloat4(0.0bf);
            dst_b[2] = bfloat4(0.0bf);
            dst_b[3] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < N) {
                y[ulong(gmm) * ulong(N) + ulong(gnn)] = bfloat(cOut[i]);
            }
        }
    }
}

kernel void mg_nvfp4_gate_up_swiglu_mpp64(
    device const bfloat* x          [[buffer(0)]],
    device const uchar* wg_fp4      [[buffer(1)]],
    device const uchar* wg_sc       [[buffer(2)]],
    device const uchar* wu_fp4      [[buffer(3)]],
    device const uchar* wu_sc       [[buffer(4)]],
    device bfloat* y                [[buffer(5)]],
    constant MgNvfp4GateUpParams& p [[buffer(6)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 64u;
    if (n0 >= p.inter || m0 >= p.M) return;

    threadgroup bfloat sB[64 * 64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(
        sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cGate = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    auto cUp   = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) {
            cGate[i] = 0.0f;
            cUp[i] = 0.0f;
        }
    }

    uint br = tid >> 2u;
    uint bc = (tid & 3u) * 16u;
    uint gn = n0 + br;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256_g = 0xFFFFFFFFu, cur_g256_u = 0xFFFFFFFFu;
    float sc_g = 0.0f, bias_g = 0.0f, sc_u = 0.0f, bias_u = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint b_gk = k0 + bc;
        threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + bc);
        if (gn < p.inter && b_gk < p.K) {
            float4 f0, f1, f2, f3;
            mg_load_unpack16_hoisted(wg_fp4, wg_sc, ulong(gn), p.K, b_gk, p.gsg, w_stride,
                                     cur_g256_g, sc_g, bias_g, f0, f1, f2, f3);
            dst_b[0] = bfloat4(f0);
            dst_b[1] = bfloat4(f1);
            dst_b[2] = bfloat4(f2);
            dst_b[3] = bfloat4(f3);
        } else {
            dst_b[0] = bfloat4(0.0bf);
            dst_b[1] = bfloat4(0.0bf);
            dst_b[2] = bfloat4(0.0bf);
            dst_b[3] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cGate);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gn < p.inter && b_gk < p.K) {
            float4 f0, f1, f2, f3;
            mg_load_unpack16_hoisted(wu_fp4, wu_sc, ulong(gn), p.K, b_gk, p.gsu, w_stride,
                                     cur_g256_u, sc_u, bias_u, f0, f1, f2, f3);
            dst_b[0] = bfloat4(f0);
            dst_b[1] = bfloat4(f1);
            dst_b[2] = bfloat4(f2);
            dst_b[3] = bfloat4(f3);
        } else {
            dst_b[0] = bfloat4(0.0bf);
            dst_b[1] = bfloat4(0.0bf);
            dst_b[2] = bfloat4(0.0bf);
            dst_b[3] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cUp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) {
            auto idx = cGate.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < p.inter) {
                float gv = cGate[i];
                y[ulong(gmm) * ulong(p.inter) + ulong(gnn)] = bfloat((gv / (1.0f + exp(-gv))) * cUp[i]);
            }
        }
    }
}

kernel void mg_nvfp4_gemm_mpp64(
    device const bfloat* x        [[buffer(0)]],
    device const uchar* w_fp4     [[buffer(1)]],
    device const uchar* w_sc      [[buffer(2)]],
    device bfloat* y              [[buffer(3)]],
    constant MgNvfp4GemvParams& p [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 64u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat sB[64 * 64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(
        sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
    }

    uint br = tid >> 2u;
    uint bc = (tid & 3u) * 16u;
    uint gn = n0 + br;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256 = 0xFFFFFFFFu;
    float sc_c = 0.0f, bias_c = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint b_gk = k0 + bc;
        threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + bc);
        if (gn < p.N && b_gk < p.K) {
            float4 f0, f1, f2, f3;
            mg_load_unpack16_hoisted(w_fp4, w_sc, ulong(gn), p.K, b_gk, p.gscale, w_stride,
                                     cur_g256, sc_c, bias_c, f0, f1, f2, f3);
            dst_b[0] = bfloat4(f0);
            dst_b[1] = bfloat4(f1);
            dst_b[2] = bfloat4(f2);
            dst_b[3] = bfloat4(f3);
        } else {
            dst_b[0] = bfloat4(0.0bf);
            dst_b[1] = bfloat4(0.0bf);
            dst_b[2] = bfloat4(0.0bf);
            dst_b[3] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < p.N) {
                y[ulong(gmm) * ulong(p.N) + ulong(gnn)] = bfloat(cOut[i]);
            }
        }
    }
}
#else
kernel void mg_nvfp4_gemm_mpp(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device bfloat* y                 [[buffer(3)]],
    constant MgNvfp4GemvParams& p    [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 128u;
    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    uint n_pairs = p.K >> 5u;
    for (uint dn = sg_id; dn < 64u; dn += 8u) {
        uint gn = n0 + dn;
        if (gn >= p.N) continue;
        device const uint4* wr = reinterpret_cast<device const uint4*>(w_fp4 + ulong(gn) * w_stride);
        device const ushort* sr = reinterpret_cast<device const ushort*>(w_sc + ulong(gn) * sc_stride);
        for (uint dm = 0u; dm < 128u; ++dm) {
            uint gm = m0 + dm;
            if (gm >= p.M) continue;
            device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + ulong(gm) * ulong(p.K));
            float acc = 0.0f;
            for (uint pr = lane; pr < n_pairs; pr += 32u) {
                uint4 qw = wr[pr];
                uint xb = pr * 8u;
                if (kMgIsInt4) {
                    half2 so = reinterpret_cast<device const half2*>(w_sc)[ulong(gn) * ulong(p.K >> 8u) + ulong(pr >> 3u)];
                    float sc = float(so.x), off_q = float(so.y);
                    acc += mg_dot16_q(qw.x, qw.y, sc, off_q, float4(x4[xb]), float4(x4[xb+1]), float4(x4[xb+2]), float4(x4[xb+3]));
                    acc += mg_dot16_q(qw.z, qw.w, sc, off_q, float4(x4[xb+4]), float4(x4[xb+5]), float4(x4[xb+6]), float4(x4[xb+7]));
                } else {
                    float2 dsp = mg_decode_e4m3_pair(sr[pr]);
                    acc = fma(mg_dot16(qw.x, qw.y, float4(x4[xb]), float4(x4[xb+1]), float4(x4[xb+2]), float4(x4[xb+3])),
                              dsp.x, acc);
                    acc = fma(mg_dot16(qw.z, qw.w, float4(x4[xb+4]), float4(x4[xb+5]), float4(x4[xb+6]), float4(x4[xb+7])),
                              dsp.y, acc);
                }
            }
            acc = simd_sum(acc) * p.gscale;
            if (lane == 0u) y[ulong(gm) * ulong(p.N) + ulong(gn)] = bfloat(acc);
        }
    }
}

kernel void mg_nvfp4_gemm_mpp32(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device bfloat* y                 [[buffer(3)]],
    constant MgNvfp4GemvParams& p    [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    uint n_pairs = p.K >> 5u;
    for (uint dn = sg_id; dn < 64u; dn += 4u) {
        uint gn = n0 + dn;
        if (gn >= p.N) continue;
        device const uint4* wr = reinterpret_cast<device const uint4*>(w_fp4 + ulong(gn) * w_stride);
        device const ushort* sr = reinterpret_cast<device const ushort*>(w_sc + ulong(gn) * sc_stride);
        for (uint dm = 0u; dm < 32u; ++dm) {
            uint gm = m0 + dm;
            if (gm >= p.M) continue;
            device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + ulong(gm) * ulong(p.K));
            float acc = 0.0f;
            for (uint pr = lane; pr < n_pairs; pr += 32u) {
                uint4 qw = wr[pr];
                uint xb = pr * 8u;
                if (kMgIsInt4) {
                    half2 so = reinterpret_cast<device const half2*>(w_sc)[ulong(gn) * ulong(p.K >> 8u) + ulong(pr >> 3u)];
                    float sc = float(so.x), off_q = float(so.y);
                    acc += mg_dot16_q(qw.x, qw.y, sc, off_q, float4(x4[xb]), float4(x4[xb+1]), float4(x4[xb+2]), float4(x4[xb+3]));
                    acc += mg_dot16_q(qw.z, qw.w, sc, off_q, float4(x4[xb+4]), float4(x4[xb+5]), float4(x4[xb+6]), float4(x4[xb+7]));
                } else {
                    float2 dsp = mg_decode_e4m3_pair(sr[pr]);
                    acc = fma(mg_dot16(qw.x, qw.y, float4(x4[xb]), float4(x4[xb+1]), float4(x4[xb+2]), float4(x4[xb+3])),
                              dsp.x, acc);
                    acc = fma(mg_dot16(qw.z, qw.w, float4(x4[xb+4]), float4(x4[xb+5]), float4(x4[xb+6]), float4(x4[xb+7])),
                              dsp.y, acc);
                }
            }
            acc = simd_sum(acc) * p.gscale;
            if (lane == 0u) y[ulong(gm) * ulong(p.N) + ulong(gn)] = bfloat(acc);
        }
    }
}
#endif

inline void mg_head_qk_norm_rope_reg128(
    device const bfloat* src,
    device bfloat* dst,
    uint pos,
    float rope_theta,
    float eps,
    float scale_factor,
    uint lane)
{
    uint d0 = lane * 2u;
    uint d1 = d0 + 64u;
    float2 v0 = float2(reinterpret_cast<device const bfloat2*>(src + d0)[0]);
    float2 v1 = float2(reinterpret_cast<device const bfloat2*>(src + d1)[0]);
    float ss = simd_sum(dot(v0, v0) + dot(v1, v1));
    float inv_rms = rsqrt(ss / 128.0f + eps) * scale_factor;
    v0 *= inv_rms;
    v1 *= inv_rms;

    if (rope_theta > 0.0f) {
        float f0 = float(pos) / pow(rope_theta, float(2u * d0) / 128.0f);
        float c0 = cos(f0), s0 = sin(f0);
        float f1 = float(pos) / pow(rope_theta, float(2u * (d0 + 1u)) / 128.0f);
        float c1 = cos(f1), s1 = sin(f1);
        float2 r0 = float2(v0.x * c0 - v1.x * s0, v0.y * c1 - v1.y * s1);
        float2 r1 = float2(v1.x * c0 + v0.x * s0, v1.y * c1 + v0.y * s1);
        v0 = r0;
        v1 = r1;
    }

    reinterpret_cast<device bfloat2*>(dst + d0)[0] = bfloat2(v0);
    reinterpret_cast<device bfloat2*>(dst + d1)[0] = bfloat2(v1);
}

kernel void mg_qk_norm_rope_kv_write(
    device bfloat* q                 [[buffer(0)]],
    device const bfloat* k_in        [[buffer(1)]],
    device const bfloat* v_in        [[buffer(2)]],
    device bfloat* k_cache           [[buffer(3)]],
    device bfloat* v_cache           [[buffer(4)]],
    constant MgQkRopeParams& p       [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (t >= p.T) return;
    uint pos = p.start_pos + t;

    if (h < p.Hq) {
        device bfloat* qr = q + (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.HD);
        mg_head_qk_norm_rope_reg128(qr, qr, pos, p.rope_theta, p.eps, p.qk_scale, lane);
    } else if (h < p.Hq + p.Hkv) {
        uint kh = h - p.Hq;
        uint slot_pos = pos % p.kv_cap;
        ulong base_slot = ulong(p.slot_id) * p.slot_stride;
        device const bfloat* kr = k_in + (ulong(t) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
        device const bfloat* vr = v_in + (ulong(t) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
        device bfloat* kc = k_cache + base_slot + (ulong(slot_pos) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
        device bfloat* vc = v_cache + base_slot + (ulong(slot_pos) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
        reinterpret_cast<device bfloat4*>(vc)[lane] = reinterpret_cast<device const bfloat4*>(vr)[lane];
        mg_head_qk_norm_rope_reg128(kr, kc, pos, p.rope_theta, p.eps, 1.0f, lane);
    }
}

kernel void mg_k_norm_rope_kv_write(
    device const bfloat* k_in        [[buffer(0)]],
    device const bfloat* v_in        [[buffer(1)]],
    device bfloat* k_cache           [[buffer(2)]],
    device bfloat* v_cache           [[buffer(3)]],
    constant MgQkRopeParams& p       [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint kh = tgid.x;
    uint t = tgid.y;
    if (t >= p.T || kh >= p.Hkv) return;
    uint pos = p.start_pos + t;
    uint slot_pos = pos % p.kv_cap;
    ulong base_slot = ulong(p.slot_id) * p.slot_stride;
    device const bfloat* kr = k_in + (ulong(t) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
    device const bfloat* vr = v_in + (ulong(t) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
    device bfloat* kc = k_cache + base_slot + (ulong(slot_pos) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
    device bfloat* vc = v_cache + base_slot + (ulong(slot_pos) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
    reinterpret_cast<device bfloat4*>(vc)[lane] = reinterpret_cast<device const bfloat4*>(vr)[lane];
    mg_head_qk_norm_rope_reg128(kr, kc, pos, p.rope_theta, p.eps, 1.0f, lane);
}

kernel void mg_qk_norm_rope_kv_write_batch(
    device bfloat* q                 [[buffer(0)]],
    device const bfloat* k_in        [[buffer(1)]],
    device const bfloat* v_in        [[buffer(2)]],
    device bfloat* k_cache           [[buffer(3)]],
    device bfloat* v_cache           [[buffer(4)]],
    device const int32_t* d_slots    [[buffer(5)]],
    device const int32_t* d_pos      [[buffer(6)]],
    constant MgQkRopeParams& p       [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint b = tgid.y;
    if (b >= p.T) return;
    uint pos = uint(d_pos[b]);
    uint sid = uint(d_slots[b]);

    if (h < p.Hq) {
        device bfloat* qr = q + (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.HD);
        mg_head_qk_norm_rope_reg128(qr, qr, pos, p.rope_theta, p.eps, p.qk_scale, lane);
    } else if (h < p.Hq + p.Hkv) {
        uint kh = h - p.Hq;
        uint slot_pos = pos % p.kv_cap;
        ulong base_slot = ulong(sid) * p.slot_stride;
        device const bfloat* kr = k_in + (ulong(b) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
        device const bfloat* vr = v_in + (ulong(b) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
        device bfloat* kc = k_cache + base_slot + (ulong(slot_pos) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
        device bfloat* vc = v_cache + base_slot + (ulong(slot_pos) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
        reinterpret_cast<device bfloat4*>(vc)[lane] = reinterpret_cast<device const bfloat4*>(vr)[lane];
        mg_head_qk_norm_rope_reg128(kr, kc, pos, p.rope_theta, p.eps, 1.0f, lane);
    }
}

// A tree row has its own logical timeline. The prefix ends immediately
// before the anchor. Each subsequent position names one verified ancestor.
// x = depth, y = one four-bit scratch row per depth, including the anchor.
// The ordinary specialization has no tree arguments or extra memory reads.
struct MgTreeKV {
    device const uint2* paths;
    device const bfloat* keys;
    device const bfloat* values;
};

MG_INL uint mg_tree_row(uint2 path, uint depth) {
    return (path.y >> (4u * min(depth, path.x))) & 15u;
}

template <bool Tree = false>
inline void mg_attn_head_impl(
    device const bfloat* q_head,
    device const bfloat* gate_head,
    device const bfloat* k_cache,
    device const bfloat* v_cache,
    device bfloat* out_head,
    threadgroup float* sh_m,
    threadgroup float* sh_l,
    threadgroup float* sh_o,
    uint pos,
    uint kv_head,
    uint Hkv,
    uint HD,
    uint kv_cap,
    uint sliding_window,
    uint tid,
    uint sg_id,
    uint lane,
    uint tpg, MgTreeKV branch = {}, uint2 path = uint2(0))
{
    uint k_start = (sliding_window > 0u && pos >= sliding_window) ? (pos - sliding_window + 1u) : 0u;
    uint k_end = pos + 1u;
    float scale = rsqrt(float(HD));
    uint n_sgs = tpg >> 5u;

    float4 q_reg = float4(reinterpret_cast<device const bfloat4*>(q_head)[lane]);
    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float4 o_reg = float4(0.0f);

    for (uint k = k_start + sg_id; k < k_end; k += n_sgs) {
        uint slot_k = k % kv_cap;
        ulong off = (ulong(slot_k) * ulong(Hkv) + ulong(kv_head)) * ulong(HD);
        device const bfloat* keys = k_cache + off;
        device const bfloat* values = v_cache + off;
        if (Tree && k >= pos - path.x) {
            const uint row = mg_tree_row(path, k - (pos - path.x));
            const ulong idx = (ulong(row) * Hkv + kv_head) * HD;
            keys = branch.keys + idx;
            values = branch.values + idx;
        }
        float4 kv = float4(reinterpret_cast<device const bfloat4*>(keys)[lane]);
        float dot_v = simd_sum(dot(q_reg, kv)) * scale;
        float m_new = max(m_w, dot_v);
        float alpha = exp(m_w - m_new);
        float pv = exp(dot_v - m_new);
        l_w = l_w * alpha + pv;
        float4 vv = float4(reinterpret_cast<device const bfloat4*>(values)[lane]);
        o_reg = fma(float4(pv), vv, o_reg * alpha);
        m_w = m_new;
    }

    if (lane == 0u) {
        sh_m[sg_id] = m_w;
        sh_l[sg_id] = l_w;
    }
    reinterpret_cast<threadgroup float4*>(sh_o)[sg_id * 32u + lane] = o_reg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_all = -FLT_MAX;
        for (uint w = 0u; w < n_sgs; ++w) m_all = max(m_all, sh_m[w]);
        float l_all = 0.0f;
        float4 o_all = float4(0.0f);
        for (uint w = 0u; w < n_sgs; ++w) {
            if (sh_l[w] > 0.0f) {
                float fac = exp(sh_m[w] - m_all);
                l_all += sh_l[w] * fac;
                o_all = fma(float4(fac), reinterpret_cast<threadgroup float4*>(sh_o)[w * 32u + lane], o_all);
            }
        }
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float4 gv = float4(reinterpret_cast<device const bfloat4*>(gate_head)[lane]);
        float4 sig = 1.0f / (1.0f + exp(-gv));
        reinterpret_cast<device bfloat4*>(out_head)[lane] = bfloat4((o_all * inv_l) * sig);
    }
}

kernel void mg_attn_gated_decode(
    device const bfloat* q           [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    constant MgAttnParams& p         [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint2 tpg2                       [[threads_per_threadgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hq || t >= p.T) return;
    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float sh_o[4 * 128];
    uint pos = p.start_pos + t;
    uint kv_head = h / (p.Hq / p.Hkv);
    ulong q_off = (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.HD);
    ulong base_slot = ulong(p.slot_id) * p.slot_stride;
    mg_attn_head_impl(
        q + q_off, gate + q_off, k_cache + base_slot, v_cache + base_slot, out + q_off,
        sh_m, sh_l, sh_o,
        pos, kv_head, p.Hkv, p.HD, p.kv_cap, p.sliding_window, tid, sg_id, lane, tpg2.x);
}

#if __METAL_VERSION__ >= 400
kernel void mg_tree_decode(
    device const bfloat* q           [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    constant MgAttnParams& p         [[buffer(5)]],
    device const uint2* paths           [[buffer(6)]],
    device const bfloat* tree_k          [[buffer(7)]],
    device const bfloat* tree_v          [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint2 tpg2                       [[threads_per_threadgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hq || t >= p.T) return;
    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float sh_o[4 * 128];
    uint2 path = paths[t];
    uint pos = p.start_pos + path.x;
    uint kv_head = h / (p.Hq / p.Hkv);
    ulong q_off = (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.HD);
    ulong base_slot = ulong(p.slot_id) * p.slot_stride;
    mg_attn_head_impl<true>(
        q + q_off, gate + q_off, k_cache + base_slot, v_cache + base_slot, out + q_off,
        sh_m, sh_l, sh_o,
        pos, kv_head, p.Hkv, p.HD, p.kv_cap, p.sliding_window, tid, sg_id, lane, tpg2.x,
        {paths, tree_k, tree_v}, path);
}
#endif

template <bool Tree>
MG_INL void mg_attn_gated_decode_splitkv_impl(
    device const bfloat* q,
    device const bfloat* k_cache,
    device const bfloat* v_cache,
    device float2* part_ml,
    device float* part_o,
    constant MgAttnSplitKvParams& p,
    uint3 tgid,
    uint sg_id,
    uint lane,
    MgTreeKV branch)
{
    uint h = tgid.x * 4u + sg_id;
    uint t = tgid.y;
    uint sp = tgid.z;
    if (h >= p.Hq || t >= p.T || sp >= p.num_splits || p.HD != 128u) return;

    const uint2 path = Tree ? branch.paths[t] : uint2(t, 0u);
    uint pos = p.start_pos + path.x;
    uint k_start = (p.sliding_window > 0u && pos >= p.sliding_window) ? (pos - p.sliding_window + 1u) : 0u;
    uint k_end = pos + 1u;
    uint kv_len = k_end - k_start;
    uint chunk = (kv_len + p.num_splits - 1u) / p.num_splits;
    uint ks = k_start + sp * chunk;
    ulong part_idx = ((ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.num_splits)) + ulong(sp);
    if (ks >= k_end) {
        if (lane == 0u) part_ml[part_idx] = float2(-FLT_MAX, 0.0f);
        return;
    }
    uint ke = min(k_end, ks + chunk);

    uint kv_head = h / (p.Hq / p.Hkv);
    ulong q_off = (ulong(t) * ulong(p.Hq) + ulong(h)) * 128ul;
    ulong base_slot = ulong(p.slot_id) * p.slot_stride;
    float scale = rsqrt(128.0f);
    float4 q_reg = float4(reinterpret_cast<device const bfloat4*>(q + q_off)[lane]);
    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float4 o_reg = float4(0.0f);

    uint slot_k = ks % p.kv_cap;
    for (uint k = ks; k < ke; ++k) {
        ulong off = base_slot + (ulong(slot_k) * ulong(p.Hkv) + ulong(kv_head)) * 128ul;
        device const bfloat* keys = k_cache + off;
        device const bfloat* values = v_cache + off;
        if (Tree && k >= p.start_pos) {
            const uint row = mg_tree_row(path, k - (p.start_pos));
            const ulong idx = (ulong(row) * p.Hkv + kv_head) * 128ul;
            keys = branch.keys + idx;
            values = branch.values + idx;
        }
        float4 kv = float4(reinterpret_cast<device const bfloat4*>(keys)[lane]);
        float dot_v = simd_sum(dot(q_reg, kv)) * scale;
        float m_new = max(m_w, dot_v);
        float alpha = (l_w > 0.0f) ? exp(m_w - m_new) : 0.0f;
        float pv = exp(dot_v - m_new);
        l_w = l_w * alpha + pv;
        float4 vv = float4(reinterpret_cast<device const bfloat4*>(values)[lane]);
        o_reg = fma(float4(pv), vv, o_reg * alpha);
        m_w = m_new;
        if (++slot_k == p.kv_cap) slot_k = 0u;
    }
    if (lane == 0u) part_ml[part_idx] = float2(m_w, l_w);
    reinterpret_cast<device float4*>(part_o + part_idx * 128ul)[lane] = o_reg;
}

kernel void mg_attn_gated_decode_splitkv(
    device const bfloat* q           [[buffer(0)]],
    device const bfloat* k_cache     [[buffer(1)]],
    device const bfloat* v_cache     [[buffer(2)]],
    device float2* part_ml           [[buffer(3)]],
    device float* part_o             [[buffer(4)]],
    constant MgAttnSplitKvParams& p  [[buffer(5)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    mg_attn_gated_decode_splitkv_impl<false>(
        q, k_cache, v_cache, part_ml, part_o, p, tgid, sg_id, lane, {});
}

#if __METAL_VERSION__ >= 400
kernel void mg_tree_decode_splitkv(
    device const bfloat* q           [[buffer(0)]],
    device const bfloat* k_cache     [[buffer(1)]],
    device const bfloat* v_cache     [[buffer(2)]],
    device float2* part_ml           [[buffer(3)]],
    device float* part_o             [[buffer(4)]],
    constant MgAttnSplitKvParams& p  [[buffer(5)]],
    device const uint2* paths           [[buffer(6)]],
    device const bfloat* tree_k          [[buffer(7)]],
    device const bfloat* tree_v          [[buffer(8)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    mg_attn_gated_decode_splitkv_impl<true>(
        q, k_cache, v_cache, part_ml, part_o, p, tgid, sg_id, lane, {paths, tree_k, tree_v});
}
#endif

kernel void mg_attn_gated_decode_reduce(
    device const float2* part_ml     [[buffer(0)]],
    device const float* part_o       [[buffer(1)]],
    device const bfloat* gate        [[buffer(2)]],
    device bfloat* out               [[buffer(3)]],
    constant MgAttnSplitKvParams& p  [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint h = tgid.x * 4u + sg_id;
    uint t = tgid.y;
    if (h >= p.Hq || t >= p.T || p.HD != 128u) return;

    ulong base = (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.num_splits);
    float m_all = -FLT_MAX;
    float l_all = 0.0f;
    float4 o_all = float4(0.0f);
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float2 ml = part_ml[base + ulong(sp)];
        if (ml.y <= 0.0f) continue;
        float m_new = max(m_all, ml.x);
        float c1 = (l_all > 0.0f) ? exp(m_all - m_new) : 0.0f;
        float c2 = exp(ml.x - m_new);
        float4 po = reinterpret_cast<device const float4*>(part_o + (base + ulong(sp)) * 128ul)[lane];
        l_all = l_all * c1 + ml.y * c2;
        o_all = fma(float4(c2), po, o_all * c1);
        m_all = m_new;
    }
    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    ulong q_off = (ulong(t) * ulong(p.Hq) + ulong(h)) * 128ul;
    float4 gv = float4(reinterpret_cast<device const bfloat4*>(gate + q_off)[lane]);
    float4 sig = 1.0f / (1.0f + exp(-gv));
    reinterpret_cast<device bfloat4*>(out + q_off)[lane] = bfloat4((o_all * inv_l) * sig);
}

// ===== E10b: T=1 Dedicated GQA-16 KV-Sharing Split-KV Decode Attention =====
kernel void mg_attn_t1_gqa16_splitkv(
    device const bfloat* q           [[buffer(0)]],
    device const bfloat* k_cache     [[buffer(1)]],
    device const bfloat* v_cache     [[buffer(2)]],
    device float2* part_ml           [[buffer(3)]],
    device float* part_o             [[buffer(4)]],
    constant MgAttnSplitKvParams& p  [[buffer(5)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint kv_head = tgid.x;
    uint sp = tgid.z;
    if (kv_head >= p.Hkv || sp >= p.num_splits || p.num_splits == 0u ||
        p.T != 1u || p.HD != 128u || p.Hkv == 0u || p.kv_cap == 0u ||
        (p.Hq % p.Hkv) != 0u || (p.Hq / p.Hkv) != 16u) return;

    uint pos = p.start_pos;
    uint k_start = (p.sliding_window > 0u && pos >= p.sliding_window) ? (pos - p.sliding_window + 1u) : 0u;
    uint k_end = pos + 1u;
    uint kv_len = k_end - k_start;
    uint ks = k_start + uint((ulong(sp) * ulong(kv_len)) / ulong(p.num_splits));
    uint ke = k_start + uint((ulong(sp + 1u) * ulong(kv_len)) / ulong(p.num_splits));

    uint h_base = kv_head * 16u + sg_id * 4u;
    if (ks >= ke) {
        if (lane == 0u) {
            for (uint qi = 0u; qi < 4u; ++qi) {
                ulong pidx = ulong(h_base + qi) * ulong(p.num_splits) + ulong(sp);
                part_ml[pidx] = float2(-FLT_MAX, 0.0f);
            }
        }
        return;
    }

    float scale = rsqrt(128.0f);
    ulong base_slot = ulong(p.slot_id) * p.slot_stride;

    float4 q_reg[4];
    float m_w[4];
    float l_w[4];
    float4 o_reg[4];
    for (uint qi = 0u; qi < 4u; ++qi) {
        q_reg[qi] = float4(reinterpret_cast<device const bfloat4*>(q + ulong(h_base + qi) * 128ul)[lane]);
        m_w[qi] = -FLT_MAX;
        l_w[qi] = 0.0f;
        o_reg[qi] = float4(0.0f);
    }

    threadgroup bfloat sK[8 * 128];
    threadgroup bfloat sV[8 * 128];
    threadgroup bfloat4* sK4 = reinterpret_cast<threadgroup bfloat4*>(sK);
    threadgroup bfloat4* sV4 = reinterpret_cast<threadgroup bfloat4*>(sV);

    for (uint k0 = ks; k0 < ke; k0 += 8u) {
        uint n_kv = min(8u, ke - k0);
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint idx = tid + pass * 128u;
            uint r = idx >> 5u;
            uint c4 = idx & 31u;
            if (r < n_kv) {
                uint slot_k = (k0 + r) % p.kv_cap;
                ulong off = base_slot + (ulong(slot_k) * ulong(p.Hkv) + ulong(kv_head)) * 128ul;
                sK4[idx] = reinterpret_cast<device const bfloat4*>(k_cache + off)[c4];
                sV4[idx] = reinterpret_cast<device const bfloat4*>(v_cache + off)[c4];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0u; j < n_kv; ++j) {
            float4 kv = float4(sK4[j * 32u + lane]);
            float4 vv = float4(sV4[j * 32u + lane]);
            for (uint qi = 0u; qi < 4u; ++qi) {
                float dot_v = simd_sum(dot(q_reg[qi], kv)) * scale;
                float m_new = max(m_w[qi], dot_v);
                float alpha = (l_w[qi] > 0.0f) ? exp(m_w[qi] - m_new) : 0.0f;
                float pv = exp(dot_v - m_new);
                l_w[qi] = l_w[qi] * alpha + pv;
                o_reg[qi] = fma(float4(pv), vv, o_reg[qi] * alpha);
                m_w[qi] = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint qi = 0u; qi < 4u; ++qi) {
        ulong pidx = ulong(h_base + qi) * ulong(p.num_splits) + ulong(sp);
        if (lane == 0u) part_ml[pidx] = (l_w[qi] > 0.0f) ? float2(m_w[qi], l_w[qi]) : float2(-FLT_MAX, 0.0f);
        reinterpret_cast<device float4*>(part_o + pidx * 128ul)[lane] = o_reg[qi];
    }
}

kernel void mg_attn_gated_batch(
    device const bfloat* q           [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    device const int32_t* d_slots    [[buffer(5)]],
    device const int32_t* d_pos      [[buffer(6)]],
    constant MgAttnParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint2 tpg2                       [[threads_per_threadgroup]])
{
    uint h = tgid.x;
    uint b = tgid.y;
    if (h >= p.Hq || b >= p.T) return;
    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float sh_o[4 * 128];
    uint pos = uint(d_pos[b]);
    uint sid = uint(d_slots[b]);
    uint kv_head = h / (p.Hq / p.Hkv);
    ulong q_off = (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.HD);
    ulong base_slot = ulong(sid) * p.slot_stride;
    mg_attn_head_impl(
        q + q_off, gate + q_off, k_cache + base_slot, v_cache + base_slot, out + q_off,
        sh_m, sh_l, sh_o,
        pos, kv_head, p.Hkv, p.HD, p.kv_cap, p.sliding_window, tid, sg_id, lane, tpg2.x);
}

#if __METAL_VERSION__ >= 400
kernel void mg_attn_gated_prefill(
    device const bfloat* q           [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    constant MgAttnParams& p         [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    constexpr uint HD = 128u;
    uint h = tgid.x;
    uint q_base = tgid.y * 32u;
    if (h >= p.Hq || q_base >= p.T) return;
    uint nt = min(32u, p.T - q_base);
    uint kv_head = h / (p.Hq / p.Hkv);
    float scale2 = rsqrt(float(HD)) * 1.4426950408889634f;
    ulong base_slot = ulong(p.slot_id) * p.slot_stride;

    threadgroup bfloat sQ[32 * 128];
    threadgroup bfloat sKV[64 * 128];
    threadgroup bfloat sP[32 * 64];
    threadgroup float sM[32];
    threadgroup float sL[32];
    threadgroup float sAlpha[32];

    uint r_load = tid >> 3u;
    uint c_load = (tid & 7u) * 16u;
    if (r_load < nt) {
        ulong q_off = (ulong(q_base + r_load) * ulong(p.Hq) + ulong(h)) * ulong(HD) + ulong(c_load);
        device const bfloat4* qp4 = reinterpret_cast<device const bfloat4*>(q + q_off);
        threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(sQ + r_load * 128u + c_load);
        dst4[0] = bfloat4(float4(qp4[0]) * scale2);
        dst4[1] = bfloat4(float4(qp4[1]) * scale2);
        dst4[2] = bfloat4(float4(qp4[2]) * scale2);
        dst4[3] = bfloat4(float4(qp4[3]) * scale2);
    } else {
        threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(sQ + r_load * 128u + c_load);
        dst4[0] = bfloat4(0.0bf);
        dst4[1] = bfloat4(0.0bf);
        dst4[2] = bfloat4(0.0bf);
        dst4[3] = bfloat4(0.0bf);
    }
    if (tid < 32u) {
        sM[tid] = -FLT_MAX;
        sL[tid] = 0.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(sQ, extents<int32_t, 128, 32>());
    auto tK = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(sKV, extents<int32_t, 128, 64>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(sP, extents<int32_t, 64, 32>());
    auto tV = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(sKV, extents<int32_t, 128, 64>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;
    auto cS = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    uint min_pos = p.start_pos + q_base;
    uint max_pos = p.start_pos + q_base + nt - 1u;
    uint k_begin = (p.sliding_window > 0u && min_pos >= p.sliding_window) ? (min_pos - p.sliding_window + 1u) : 0u;
    uint k_limit = max_pos + 1u;
    uint q_row = tid >> 3u;
    uint sub_c = tid & 7u;
    uint j0 = sub_c * 8u;
    uint qp = p.start_pos + q_base + q_row;
    uint q_k_start = (p.sliding_window > 0u && qp >= p.sliding_window) ? (qp - p.sliding_window + 1u) : 0u;

    for (uint kp0 = k_begin; kp0 < k_limit; kp0 += 64u) {
        uint n_kv = min(64u, k_limit - kp0);
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint rr = r_load + p2 * 32u;
            threadgroup bfloat4* kv_dst4 = reinterpret_cast<threadgroup bfloat4*>(sKV + rr * 128u + c_load);
            if (rr < n_kv) {
                uint slot_k = (kp0 + rr) % p.kv_cap;
                ulong off = base_slot + (ulong(slot_k) * ulong(p.Hkv) + ulong(kv_head)) * ulong(HD) + ulong(c_load);
                device const bfloat4* kp4 = reinterpret_cast<device const bfloat4*>(k_cache + off);
                kv_dst4[0] = kp4[0];
                kv_dst4[1] = kp4[1];
                kv_dst4[2] = kp4[2];
                kv_dst4[3] = kp4[3];
            } else {
                kv_dst4[0] = bfloat4(0.0bf);
                kv_dst4[1] = bfloat4(0.0bf);
                kv_dst4[2] = bfloat4(0.0bf);
                kv_dst4[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, cS);
        threadgroup float* sS = reinterpret_cast<threadgroup float*>(sKV);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                sS[uint(idx[1]) * 64u + uint(idx[0])] = cS[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_row < nt) {
            float vals[8];
            float m_loc = -FLT_MAX;
            bool full_interior = (n_kv == 64u) && (kp0 >= q_k_start) && (kp0 + 63u <= qp);
            if (full_interior) {
                for (uint jj = 0u; jj < 8u; ++jj) {
                    float v = sS[q_row * 64u + j0 + jj];
                    vals[jj] = v;
                    m_loc = max(m_loc, v);
                }
            } else {
                for (uint jj = 0u; jj < 8u; ++jj) {
                    uint j = j0 + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp >= q_k_start && kp <= qp) {
                        float v = sS[q_row * 64u + j];
                        vals[jj] = v;
                        m_loc = max(m_loc, v);
                    } else {
                        vals[jj] = -FLT_MAX;
                    }
                }
            }
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 4u));
            float m_old = sM[q_row];
            float m_new = max(m_old, m_loc);
            float al = (m_old > -1e30f) ? exp2(m_old - m_new) : 0.0f;
            float l_loc = 0.0f;
            if (full_interior) {
                for (uint jj = 0u; jj < 8u; ++jj) {
                    float pr = exp2(vals[jj] - m_new);
                    l_loc += pr;
                    sP[q_row * 64u + j0 + jj] = bfloat(pr);
                }
            } else {
                for (uint jj = 0u; jj < 8u; ++jj) {
                    uint j = j0 + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp >= q_k_start && kp <= qp) {
                        float pr = exp2(vals[jj] - m_new);
                        l_loc += pr;
                        sP[q_row * 64u + j] = bfloat(pr);
                    } else {
                        sP[q_row * 64u + j] = bfloat(0.0bf);
                    }
                }
            }
            l_loc += simd_shuffle_xor(l_loc, 1u);
            l_loc += simd_shuffle_xor(l_loc, 2u);
            l_loc += simd_shuffle_xor(l_loc, 4u);
            if (sub_c == 0u) {
                sAlpha[q_row] = al;
                sM[q_row] = m_new;
                sL[q_row] = sL[q_row] * al + l_loc;
            }
        } else {
            for (uint jj = 0u; jj < 8u; ++jj) sP[q_row * 64u + j0 + jj] = bfloat(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint rr = r_load + p2 * 32u;
            threadgroup bfloat4* kv_dst4 = reinterpret_cast<threadgroup bfloat4*>(sKV + rr * 128u + c_load);
            if (rr < n_kv) {
                uint slot_k = (kp0 + rr) % p.kv_cap;
                ulong off = base_slot + (ulong(slot_k) * ulong(p.Hkv) + ulong(kv_head)) * ulong(HD) + ulong(c_load);
                device const bfloat4* vp4 = reinterpret_cast<device const bfloat4*>(v_cache + off);
                kv_dst4[0] = vp4[0];
                kv_dst4[1] = vp4[1];
                kv_dst4[2] = vp4[2];
                kv_dst4[3] = vp4[3];
            } else {
                kv_dst4[0] = bfloat4(0.0bf);
                kv_dst4[1] = bfloat4(0.0bf);
                kv_dst4[2] = bfloat4(0.0bf);
                kv_dst4[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sAlpha[uint(idx[1])];
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint d = uint(idx[0]);
            uint qr = uint(idx[1]);
            if (qr < nt && d < HD) {
                float inv_l = (sL[qr] > 0.0f) ? (1.0f / sL[qr]) : 0.0f;
                ulong off = (ulong(q_base + qr) * ulong(p.Hq) + ulong(h)) * ulong(HD) + ulong(d);
                float g = float(gate[off]);
                float sig = 1.0f / (1.0f + exp(-g));
                out[off] = bfloat((cO[i] * inv_l) * sig);
            }
        }
    }
}

// ===== E6-M3: GQA-Tiled & Split-KV Multi-Token Attention (Metal 4.0) =====
struct MgAttnGqaParams {
    ulong slot_stride;
    uint T;
    uint start_pos;
    uint Hq;
    uint Hkv;
    uint HD;
    uint kv_cap;
    uint sliding_window;
    uint slot_id;
    uint num_splits;
    uint t_padded;
    uint balanced_split;
    uint pad0;
};

static inline void mg_gqa_compute_kv_split_bounds(
    uint k_begin, uint k_limit, uint n_kv_tiles,
    uint sp, uint num_splits, uint bk, uint balanced_split,
    thread uint& ks, thread uint& ke)
{
    if (balanced_split != 0u) {
        uint t0 = uint((ulong(sp) * ulong(n_kv_tiles)) / ulong(num_splits));
        uint t1 = uint((ulong(sp + 1u) * ulong(n_kv_tiles)) / ulong(num_splits));
        ks = min(k_limit, k_begin + t0 * bk);
        ke = min(k_limit, k_begin + t1 * bk);
    } else {
        uint t_per = (n_kv_tiles + num_splits - 1u) / num_splits;
        ks = k_begin + sp * t_per * bk;
        ke = min(k_limit, ks + t_per * bk);
    }
}

kernel void mg_qk_norm_rope_kv_write_gqa(
    device const bfloat* q_in        [[buffer(0)]],
    device const bfloat* k_in        [[buffer(1)]],
    device const bfloat* v_in        [[buffer(2)]],
    device bfloat* q_gqa             [[buffer(3)]],
    device bfloat* k_cache           [[buffer(4)]],
    device bfloat* v_cache           [[buffer(5)]],
    constant MgQkRopeParams& p       [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (t >= p.T || p.Hkv == 0u || (p.Hq % p.Hkv) != 0u || p.HD != 128u || p.kv_cap == 0u) return;
    uint pos = p.start_pos + t;
    if (h < p.Hq) {
        uint G = p.Hq / p.Hkv;
        uint kv_h = h / G;
        uint gh = h - kv_h * G;
        device const bfloat* qsrc = q_in + (ulong(t) * ulong(p.Hq) + ulong(h)) * 128ul;
        device bfloat* qdst = q_gqa + ((ulong(kv_h) * ulong(p.T) + ulong(t)) * ulong(G) + ulong(gh)) * 128ul;
        mg_head_qk_norm_rope_reg128(qsrc, qdst, pos, p.rope_theta, p.eps, p.qk_scale, lane);
    } else if (h < p.Hq + p.Hkv) {
        uint kh = h - p.Hq;
        uint slot_pos = pos % p.kv_cap;
        ulong base_slot = ulong(p.slot_id) * p.slot_stride;
        device const bfloat* kr = k_in + (ulong(t) * ulong(p.Hkv) + ulong(kh)) * 128ul;
        device const bfloat* vr = v_in + (ulong(t) * ulong(p.Hkv) + ulong(kh)) * 128ul;
        device bfloat* kc = k_cache + base_slot + (ulong(slot_pos) * ulong(p.Hkv) + ulong(kh)) * 128ul;
        device bfloat* vc = v_cache + base_slot + (ulong(slot_pos) * ulong(p.Hkv) + ulong(kh)) * 128ul;
        reinterpret_cast<device bfloat4*>(vc)[lane] = reinterpret_cast<device const bfloat4*>(vr)[lane];
        mg_head_qk_norm_rope_reg128(kr, kc, pos, p.rope_theta, p.eps, 1.0f, lane);
    }
}

kernel void mg_attn_gqa_splitkv_reduce(
    device const float2* part_ml     [[buffer(0)]],
    device const float* part_o       [[buffer(1)]],
    device const bfloat* gate        [[buffer(2)]],
    device bfloat* out               [[buffer(3)]],
    constant MgAttnGqaParams& p      [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint h = tgid.x * 4u + sg_id;
    uint t = tgid.y;
    if (h >= p.Hq || t >= p.T || p.HD != 128u || p.num_splits == 0u) return;

    ulong base = (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.num_splits);
    float m_all = -FLT_MAX;
    float l_all = 0.0f;
    float4 o_all = float4(0.0f);
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float2 ml = part_ml[base + ulong(sp)];
        if (ml.y <= 0.0f) continue;
        float m_new = max(m_all, ml.x);
        float c1 = (l_all > 0.0f) ? exp2(m_all - m_new) : 0.0f;
        float c2 = exp2(ml.x - m_new);
        float4 po = reinterpret_cast<device const float4*>(part_o + (base + ulong(sp)) * 128ul)[lane];
        l_all = l_all * c1 + ml.y * c2;
        o_all = fma(float4(c2), po, o_all * c1);
        m_all = m_new;
    }
    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    ulong q_off = (ulong(t) * ulong(p.Hq) + ulong(h)) * 128ul;
    float4 gv = float4(reinterpret_cast<device const bfloat4*>(gate + q_off)[lane]);
    float4 sig = 1.0f / (1.0f + exp(-gv));
    reinterpret_cast<device bfloat4*>(out + q_off)[lane] = bfloat4((o_all * inv_l) * sig);
}

template <bool Tree, bool Absolute = false>
MG_INL void mg_attn_gqa_sram_32x64_impl(
    device const bfloat* q,
    device const bfloat* gate,
    device const bfloat* k_cache,
    device const bfloat* v_cache,
    device bfloat* out,
    device float2* part_ml,
    device float* part_o,
    constant MgAttnGqaParams& p,
    uint3 tgid,
    uint tid,
    threadgroup bfloat* sQ,
    threadgroup bfloat* sKV,
    threadgroup bfloat* sP,
    threadgroup float* sM,
    threadgroup float* sL,
    threadgroup float* sAlpha,
    MgTreeKV branch)
{
    constexpr uint HD = 128u;
    constexpr uint MT = 32u;
    constexpr uint BK = 64u;
    uint kv_head = tgid.x;
    uint sp = tgid.z;
    if (kv_head >= p.Hkv || sp >= p.num_splits || p.num_splits == 0u ||
        p.HD != HD || p.Hkv == 0u || p.kv_cap == 0u || (p.Hq % p.Hkv) != 0u) return;
    uint G = p.Hq / p.Hkv;
    if (G == 0u || G > MT || (MT % G) != 0u) return;
    uint B_t = MT / G;
    // One node per tree group. Its prefix split boundaries are those
    // of the equal-width chain at this depth, independent of row order.
    uint q_base = Tree ? tgid.y : tgid.y * B_t;
    // Compact the initial partial group. No negative, padded or duplicate Q rows.
    if (Absolute && !Tree && tgid.y != 0u) q_base -= p.start_pos % B_t;
    if (q_base >= p.T) return;
    uint nt = Tree ? 1u : min(B_t, p.T - q_base);
    if (Absolute && !Tree && tgid.y == 0u) nt = min(nt, B_t - p.start_pos % B_t);
    uint valid_rows = nt * G;

    const uint2 path = Tree ? branch.paths[q_base] : uint2(q_base, 0u);
    const uint tile = Tree ? path.x / B_t * B_t : q_base;
    uint min_pos = p.start_pos + tile;
    uint max_pos = min_pos + min(B_t, p.T - tile) - 1u;
    // Split over a full absolute tile even at either edge of an M=8 call.
    // Load only the live union of its queries. A tree group is one node, so
    // positions at/after the anchor can only name that node or an ancestor.
    const uint first_q = p.start_pos + path.x;
    if (Absolute) {
        min_pos = (first_q / B_t) * B_t;
        max_pos = min_pos + B_t - 1u;
    }
    const uint read_begin = (p.sliding_window && first_q >= p.sliding_window)
        ? first_q - p.sliding_window + 1u : 0u;
    const uint read_limit = first_q + nt;
    uint k_begin = (p.sliding_window > 0u && min_pos >= p.sliding_window) ? (min_pos - p.sliding_window + 1u) : 0u;
    uint k_limit = max_pos + 1u;
    uint n_kv_tiles = (k_limit - k_begin + BK - 1u) / BK;
    uint ks = 0u, ke = 0u;
    mg_gqa_compute_kv_split_bounds(k_begin, k_limit, n_kv_tiles, sp, p.num_splits, BK, p.balanced_split, ks, ke);

    if (ks >= ke) {
        if (p.num_splits > 1u) {
            if (tid < valid_rows) {
                uint dt = tid / G;
                uint gh = tid - dt * G;
                uint h = kv_head * G + gh;
                ulong pidx = (ulong(q_base + dt) * ulong(p.Hq) + ulong(h)) * ulong(p.num_splits) + ulong(sp);
                part_ml[pidx] = float2(-FLT_MAX, 0.0f);
            }
        } else {
            uint rr = tid >> 3u;
            uint cc = (tid & 7u) * 16u;
            if (rr < valid_rows) {
                uint dt = rr / G;
                uint gh = rr - dt * G;
                uint h = kv_head * G + gh;
                ulong off = (ulong(q_base + dt) * ulong(p.Hq) + ulong(h)) * 128ul + ulong(cc);
                device bfloat4* d4 = reinterpret_cast<device bfloat4*>(out + off);
                d4[0] = bfloat4(0.0bf); d4[1] = bfloat4(0.0bf); d4[2] = bfloat4(0.0bf); d4[3] = bfloat4(0.0bf);
            }
        }
        return;
    }

    float scale2 = rsqrt(float(HD)) * 1.4426950408889634f;
    ulong base_slot = ulong(p.slot_id) * p.slot_stride;


    uint r_load = tid >> 3u;
    uint c_load = (tid & 7u) * 16u;
    threadgroup bfloat4* q_dst4 = reinterpret_cast<threadgroup bfloat4*>(sQ + r_load * HD + c_load);
    if (r_load < valid_rows) {
        uint dt = r_load / G;
        uint gh = r_load - dt * G;
        uint h = kv_head * G + gh;
        ulong q_off = (ulong(q_base + dt) * ulong(p.Hq) + ulong(h)) * 128ul + ulong(c_load);
        device const bfloat4* qp4 = reinterpret_cast<device const bfloat4*>(q + q_off);
        q_dst4[0] = qp4[0]; q_dst4[1] = qp4[1]; q_dst4[2] = qp4[2]; q_dst4[3] = qp4[3];
    } else {
        q_dst4[0] = bfloat4(0.0bf); q_dst4[1] = bfloat4(0.0bf); q_dst4[2] = bfloat4(0.0bf); q_dst4[3] = bfloat4(0.0bf);
    }
    if (tid < MT) {
        sM[tid] = -FLT_MAX;
        sL[tid] = 0.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(sQ, extents<int32_t, 128, 32>());
    auto tK = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(sKV, extents<int32_t, 128, 64>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(sP, extents<int32_t, 64, 32>());
    auto tV = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(sKV, extents<int32_t, 128, 64>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;
    auto cS = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    uint q_row = tid >> 3u;
    uint sub_c = tid & 7u;
    uint j0 = sub_c * 8u;
    uint row_dt = q_row / G;
    uint qp = p.start_pos + path.x + row_dt;
    uint q_k_start = (p.sliding_window > 0u && qp >= p.sliding_window) ? (qp - p.sliding_window + 1u) : 0u;

    for (uint kp0 = ks; kp0 < ke; kp0 += BK) {
        uint n_kv = min(BK, ke - kp0);
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint rr = r_load + p2 * 32u;
            threadgroup bfloat4* kv_dst4 = reinterpret_cast<threadgroup bfloat4*>(sKV + rr * HD + c_load);
            if (rr < n_kv && (!Absolute || (kp0 + rr >= read_begin && kp0 + rr < read_limit))) {
                uint slot_k = (kp0 + rr) % p.kv_cap;
                ulong off = base_slot + (ulong(slot_k) * ulong(p.Hkv) + ulong(kv_head)) * 128ul + ulong(c_load);
                device const bfloat* src = k_cache + off;
                if (Tree && kp0 + rr >= p.start_pos) {
                    const uint row = mg_tree_row(path, kp0 + rr - p.start_pos);
                    src = branch.keys + (ulong(row) * p.Hkv + kv_head) * 128ul + c_load;
                }
                device const bfloat4* kp4 = reinterpret_cast<device const bfloat4*>(src);
                kv_dst4[0] = kp4[0]; kv_dst4[1] = kp4[1]; kv_dst4[2] = kp4[2]; kv_dst4[3] = kp4[3];
            } else {
                kv_dst4[0] = bfloat4(0.0bf); kv_dst4[1] = bfloat4(0.0bf); kv_dst4[2] = bfloat4(0.0bf); kv_dst4[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, cS);
        threadgroup float* sS = reinterpret_cast<threadgroup float*>(sKV);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                sS[uint(idx[1]) * BK + uint(idx[0])] = cS[i] * scale2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_row < valid_rows) {
            float vals[8];
            float m_loc = -FLT_MAX;
            bool full_interior = (n_kv == BK) && (kp0 >= q_k_start) && (kp0 + BK - 1u <= qp);
            if (full_interior) {
                for (uint jj = 0u; jj < 8u; ++jj) {
                    float v = sS[q_row * BK + j0 + jj];
                    vals[jj] = v;
                    m_loc = max(m_loc, v);
                }
            } else {
                for (uint jj = 0u; jj < 8u; ++jj) {
                    uint j = j0 + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp >= q_k_start && kp <= qp) {
                        float v = sS[q_row * BK + j];
                        vals[jj] = v;
                        m_loc = max(m_loc, v);
                    } else {
                        vals[jj] = -FLT_MAX;
                    }
                }
            }
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 4u));
            if (m_loc <= -1e30f) {
                for (uint jj = 0u; jj < 8u; ++jj) sP[q_row * BK + j0 + jj] = bfloat(0.0bf);
                if (sub_c == 0u) sAlpha[q_row] = 1.0f;
            } else {
                float m_old = sM[q_row];
                float m_new = max(m_old, m_loc);
                float al = (m_old > -1e30f) ? exp2(m_old - m_new) : 0.0f;
                float l_loc = 0.0f;
                if (full_interior) {
                    for (uint jj = 0u; jj < 8u; ++jj) {
                        float pr = exp2(vals[jj] - m_new);
                        l_loc += pr;
                        sP[q_row * BK + j0 + jj] = bfloat(pr);
                    }
                } else {
                    for (uint jj = 0u; jj < 8u; ++jj) {
                        uint j = j0 + jj;
                        uint kp = kp0 + j;
                        if (j < n_kv && kp >= q_k_start && kp <= qp) {
                            float pr = exp2(vals[jj] - m_new);
                            l_loc += pr;
                            sP[q_row * BK + j] = bfloat(pr);
                        } else {
                            sP[q_row * BK + j] = bfloat(0.0bf);
                        }
                    }
                }
                l_loc += simd_shuffle_xor(l_loc, 1u);
                l_loc += simd_shuffle_xor(l_loc, 2u);
                l_loc += simd_shuffle_xor(l_loc, 4u);
                if (sub_c == 0u) {
                    sAlpha[q_row] = al;
                    sM[q_row] = m_new;
                    sL[q_row] = sL[q_row] * al + l_loc;
                }
            }
        } else {
            for (uint jj = 0u; jj < 8u; ++jj) sP[q_row * BK + j0 + jj] = bfloat(0.0bf);
            if (sub_c == 0u) sAlpha[q_row] = 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint rr = r_load + p2 * 32u;
            threadgroup bfloat4* kv_dst4 = reinterpret_cast<threadgroup bfloat4*>(sKV + rr * HD + c_load);
            if (rr < n_kv && (!Absolute || (kp0 + rr >= read_begin && kp0 + rr < read_limit))) {
                uint slot_k = (kp0 + rr) % p.kv_cap;
                ulong off = base_slot + (ulong(slot_k) * ulong(p.Hkv) + ulong(kv_head)) * 128ul + ulong(c_load);
                device const bfloat* src = v_cache + off;
                if (Tree && kp0 + rr >= p.start_pos) {
                    const uint row = mg_tree_row(path, kp0 + rr - p.start_pos);
                    src = branch.values + (ulong(row) * p.Hkv + kv_head) * 128ul + c_load;
                }
                device const bfloat4* vp4 = reinterpret_cast<device const bfloat4*>(src);
                kv_dst4[0] = vp4[0]; kv_dst4[1] = vp4[1]; kv_dst4[2] = vp4[2]; kv_dst4[3] = vp4[3];
            } else {
                kv_dst4[0] = bfloat4(0.0bf); kv_dst4[1] = bfloat4(0.0bf); kv_dst4[2] = bfloat4(0.0bf); kv_dst4[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sAlpha[uint(idx[1])];
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.num_splits > 1u) {
        if (tid < valid_rows) {
            uint dt = tid / G;
            uint gh = tid - dt * G;
            uint h = kv_head * G + gh;
            ulong pidx = (ulong(q_base + dt) * ulong(p.Hq) + ulong(h)) * ulong(p.num_splits) + ulong(sp);
            part_ml[pidx] = (sL[tid] > 0.0f) ? float2(sM[tid], sL[tid]) : float2(-FLT_MAX, 0.0f);
        }
        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint d = uint(idx[0]);
                uint qr = uint(idx[1]);
                if (qr < valid_rows && d < HD) {
                    uint dt = qr / G;
                    uint gh = qr - dt * G;
                    uint h = kv_head * G + gh;
                    ulong pidx = (ulong(q_base + dt) * ulong(p.Hq) + ulong(h)) * ulong(p.num_splits) + ulong(sp);
                    part_o[pidx * 128ul + ulong(d)] = cO[i];
                }
            }
        }
    } else {
        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint d = uint(idx[0]);
                uint qr = uint(idx[1]);
                if (qr < valid_rows && d < HD) {
                    uint dt = qr / G;
                    uint gh = qr - dt * G;
                    uint h = kv_head * G + gh;
                    float inv_l = (sL[qr] > 0.0f) ? (1.0f / sL[qr]) : 0.0f;
                    ulong off = (ulong(q_base + dt) * ulong(p.Hq) + ulong(h)) * 128ul + ulong(d);
                    float g = float(gate[off]);
                    float sig = 1.0f / (1.0f + exp(-g));
                    out[off] = bfloat((cO[i] * inv_l) * sig);
                }
            }
        }
    }
}

kernel void mg_attn_gqa_sram_32x64(
    device const bfloat* q           [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    device float2* part_ml           [[buffer(5)]],
    device float* part_o             [[buffer(6)]],
    constant MgAttnGqaParams& p      [[buffer(7)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    constexpr uint MT = 32u, BK = 64u, HD = 128u;
    threadgroup bfloat sQ[MT * HD];
    threadgroup bfloat sKV[BK * HD];
    threadgroup bfloat sP[MT * BK];
    threadgroup float sM[MT];
    threadgroup float sL[MT];
    threadgroup float sAlpha[MT];
    mg_attn_gqa_sram_32x64_impl<false>(
        q, gate, k_cache, v_cache, out, part_ml, part_o, p, tgid, tid,
        sQ, sKV, sP, sM, sL, sAlpha, {});
}

#if __METAL_VERSION__ >= 400
kernel void mg_tree_gqa_sram_32x64(
    device const bfloat* q           [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    device float2* part_ml           [[buffer(5)]],
    device float* part_o             [[buffer(6)]],
    constant MgAttnGqaParams& p      [[buffer(7)]],
    device const uint2* paths           [[buffer(8)]],
    device const bfloat* tree_k          [[buffer(9)]],
    device const bfloat* tree_v          [[buffer(10)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    constexpr uint MT = 32u, BK = 64u, HD = 128u;
    threadgroup bfloat sQ[MT * HD];
    threadgroup bfloat sKV[BK * HD];
    threadgroup bfloat sP[MT * BK];
    threadgroup float sM[MT];
    threadgroup float sL[MT];
    threadgroup float sAlpha[MT];
    mg_attn_gqa_sram_32x64_impl<true>(
        q, gate, k_cache, v_cache, out, part_ml, part_o, p, tgid, tid,
        sQ, sKV, sP, sM, sL, sAlpha, {paths, tree_k, tree_v});
}

// Diagnostic variants use the same buffers and reducer as the ordinary kernels.
kernel void mg_abs_gqa_sram_32x64(
    device const bfloat* q           [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    device float2* part_ml           [[buffer(5)]],
    device float* part_o             [[buffer(6)]],
    constant MgAttnGqaParams& p      [[buffer(7)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    constexpr uint MT = 32u, BK = 64u, HD = 128u;
    threadgroup bfloat sQ[MT * HD];
    threadgroup bfloat sKV[BK * HD];
    threadgroup bfloat sP[MT * BK];
    threadgroup float sM[MT];
    threadgroup float sL[MT];
    threadgroup float sAlpha[MT];
    mg_attn_gqa_sram_32x64_impl<false, true>(
        q, gate, k_cache, v_cache, out, part_ml, part_o, p, tgid, tid,
        sQ, sKV, sP, sM, sL, sAlpha, {});
}

kernel void mg_abs_tree_gqa_sram_32x64(
    device const bfloat* q           [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    device float2* part_ml           [[buffer(5)]],
    device float* part_o             [[buffer(6)]],
    constant MgAttnGqaParams& p      [[buffer(7)]],
    device const uint2* paths           [[buffer(8)]],
    device const bfloat* tree_k          [[buffer(9)]],
    device const bfloat* tree_v          [[buffer(10)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    constexpr uint MT = 32u, BK = 64u, HD = 128u;
    threadgroup bfloat sQ[MT * HD];
    threadgroup bfloat sKV[BK * HD];
    threadgroup bfloat sP[MT * BK];
    threadgroup float sM[MT];
    threadgroup float sL[MT];
    threadgroup float sAlpha[MT];
    mg_attn_gqa_sram_32x64_impl<true, true>(
        q, gate, k_cache, v_cache, out, part_ml, part_o, p, tgid, tid,
        sQ, sKV, sP, sM, sL, sAlpha, {paths, tree_k, tree_v});
}
#endif

// Single-slot, unsplit full attention. K and V are dense [position,2,128].
// Cap each view at this query group's causal end to exclude stale cache rows.
kernel void mg_attn_gqa_direct_64x64(
    device const bfloat* q_gqa       [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    device float2* part_ml           [[buffer(5)]],
    device float* part_o             [[buffer(6)]],
    constant MgAttnGqaParams& p      [[buffer(7)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    constexpr uint HD = 128u;
    constexpr uint MT = 64u;
    constexpr uint BK = 64u;
    uint kv_head = tgid.x;
    if (p.num_splits != 1u || p.Hq != 32u || p.Hkv != 2u || p.HD != HD || p.sliding_window ||
        kv_head >= 2u || tgid.z != 0u || p.slot_id != 0u || p.start_pos > p.kv_cap ||
        p.T > p.kv_cap - p.start_pos || p.kv_cap > (1u<<20u)) return;
    constexpr uint G = 16u;
    constexpr uint B_t = MT / G;
    uint q_base = tgid.y * B_t;
    if (q_base >= p.T) return;
    uint nt = min(B_t, p.T - q_base);
    uint valid_rows = nt * G;

    uint ke = p.start_pos + q_base + nt;
    constexpr uint ks = 0;
    float scale2 = rsqrt(float(HD)) * 1.4426950408889634f;

    threadgroup float sS[BK * MT];
    threadgroup bfloat sP[MT * BK];
    threadgroup float sM[MT];
    threadgroup float sL[MT];
    threadgroup float sAlpha[MT];

    if (tid < MT) {
        sM[tid] = -FLT_MAX;
        sL[tid] = 0.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* q_base_ptr = const_cast<device bfloat*>(q_gqa + ulong(kv_head) * ulong(p.T) * ulong(G) * 128ul);
    auto tQ_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        q_base_ptr, dextents<int32_t, 2>(128, int32_t(p.T * G)));
    auto mQ = tQ_all.slice(0, int32_t(q_base * G));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(k_cache), dextents<int32_t, 2>(256, int32_t(ke)));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(sP, extents<int32_t, 64, 64>());
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(v_cache), dextents<int32_t, 2>(256, int32_t(ke)));

    constexpr auto descQK = matmul2d_descriptor(64, 64, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(64, 128, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;
    auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(tK), float>();
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    uint q_row = tid >> 2u;
    uint sub_c = tid & 3u;
    uint j0 = sub_c * 16u;
    uint row_dt = q_row / G;
    uint qp = p.start_pos + q_base + row_dt;
    constexpr uint q_k_start = 0;
    for (uint kp0 = ks; kp0 < ke; kp0 += BK) {
        uint n_kv = min(BK, ke - kp0);
        auto mK = tK.slice(int32_t(kv_head * 128u), int32_t(kp0));
        opQK.run(mQ, mK, cS);
        for (uint i = 0u; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                sS[uint(idx[1]) * BK + uint(idx[0])] = cS[i] * scale2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_row < valid_rows) {
            float vals[16];
            float m_loc = -FLT_MAX;
            bool full_interior = (n_kv == BK) && (kp0 >= q_k_start) && (kp0 + BK - 1u <= qp);
            if (full_interior) {
                for (uint jj = 0u; jj < 16u; ++jj) {
                    float v = sS[q_row * BK + j0 + jj];
                    vals[jj] = v;
                    m_loc = max(m_loc, v);
                }
            } else {
                for (uint jj = 0u; jj < 16u; ++jj) {
                    uint j = j0 + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp >= q_k_start && kp <= qp) {
                        float v = sS[q_row * BK + j];
                        vals[jj] = v;
                        m_loc = max(m_loc, v);
                    } else {
                        vals[jj] = -FLT_MAX;
                    }
                }
            }
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
            if (m_loc <= -1e30f) {
                for (uint jj = 0u; jj < 16u; ++jj) sP[q_row * BK + j0 + jj] = bfloat(0.0bf);
                if (sub_c == 0u) sAlpha[q_row] = 1.0f;
            } else {
                float m_old = sM[q_row];
                float m_new = max(m_old, m_loc);
                float al = (m_old > -1e30f) ? exp2(m_old - m_new) : 0.0f;
                float l_loc = 0.0f;
                if (full_interior) {
                    for (uint jj = 0u; jj < 16u; ++jj) {
                        float pr = exp2(vals[jj] - m_new);
                        l_loc += pr;
                        sP[q_row * BK + j0 + jj] = bfloat(pr);
                    }
                } else {
                    for (uint jj = 0u; jj < 16u; ++jj) {
                        uint j = j0 + jj;
                        uint kp = kp0 + j;
                        if (j < n_kv && kp >= q_k_start && kp <= qp) {
                            float pr = exp2(vals[jj] - m_new);
                            l_loc += pr;
                            sP[q_row * BK + j] = bfloat(pr);
                        } else {
                            sP[q_row * BK + j] = bfloat(0.0bf);
                        }
                    }
                }
                l_loc += simd_shuffle_xor(l_loc, 1u);
                l_loc += simd_shuffle_xor(l_loc, 2u);
                if (sub_c == 0u) {
                    sAlpha[q_row] = al;
                    sM[q_row] = m_new;
                    sL[q_row] = sL[q_row] * al + l_loc;
                }
            }
        } else {
            for (uint jj = 0u; jj < 16u; ++jj) sP[q_row * BK + j0 + jj] = bfloat(0.0bf);
            if (sub_c == 0u) sAlpha[q_row] = 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sAlpha[uint(idx[1])];
            }
        }
        auto mV = tV.slice(int32_t(kv_head * 128u), int32_t(kp0));
        opPV.run(tP, mV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    {
        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint d = uint(idx[0]);
                uint qr = uint(idx[1]);
                if (qr < valid_rows && d < HD) {
                    uint dt = qr / G;
                    uint gh = qr - dt * G;
                    uint h = kv_head * G + gh;
                    float inv_l = (sL[qr] > 0.0f) ? (1.0f / sL[qr]) : 0.0f;
                    ulong off = (ulong(q_base + dt) * ulong(p.Hq) + ulong(h)) * 128ul + ulong(d);
                    float g = float(gate[off]);
                    float sig = 1.0f / (1.0f + exp(-g));
                    out[off] = bfloat((cO[i] * inv_l) * sig);
                }
            }
        }
    }
}

template <bool Tree, bool Absolute = false>
MG_INL void mg_attn_gqa_devq_64x64_impl(
    device const bfloat* q_gqa,
    device const bfloat* gate,
    device const bfloat* k_cache,
    device const bfloat* v_cache,
    device bfloat* out,
    device float2* part_ml,
    device float* part_o,
    constant MgAttnGqaParams& p,
    uint3 tgid,
    uint tid,
    threadgroup bfloat* sKV,
    threadgroup bfloat* sP,
    threadgroup float* sM,
    threadgroup float* sL,
    threadgroup float* sAlpha,
    MgTreeKV branch)
{
    constexpr uint HD = 128u;
    constexpr uint MT = 64u;
    constexpr uint BK = 64u;
    uint kv_head = tgid.x;
    uint sp = tgid.z;
    if (kv_head >= p.Hkv || sp >= p.num_splits || p.num_splits == 0u ||
        p.HD != HD || p.Hkv == 0u || p.kv_cap == 0u || (p.Hq % p.Hkv) != 0u) return;
    uint G = p.Hq / p.Hkv;
    if (G == 0u || G > MT || (MT % G) != 0u) return;
    uint B_t = MT / G;
    // One node per tree group. Its prefix split boundaries are those
    // of the equal-width chain at this depth, independent of row order.
    uint q_base = Tree ? tgid.y : tgid.y * B_t;
    // Compact the initial partial group. No negative, padded or duplicate Q rows.
    if (Absolute && !Tree && tgid.y != 0u) q_base -= p.start_pos % B_t;
    if (q_base >= p.T) return;
    uint nt = Tree ? 1u : min(B_t, p.T - q_base);
    if (Absolute && !Tree && tgid.y == 0u) nt = min(nt, B_t - p.start_pos % B_t);
    uint valid_rows = nt * G;

    const uint2 path = Tree ? branch.paths[q_base] : uint2(q_base, 0u);
    const uint tile = Tree ? path.x / B_t * B_t : q_base;
    uint min_pos = p.start_pos + tile;
    uint max_pos = min_pos + min(B_t, p.T - tile) - 1u;
    // Split over a full absolute tile even at either edge of an M=8 call.
    // Load only the live union of its queries. A tree group is one node, so
    // positions at/after the anchor can only name that node or an ancestor.
    const uint first_q = p.start_pos + path.x;
    if (Absolute) {
        min_pos = (first_q / B_t) * B_t;
        max_pos = min_pos + B_t - 1u;
    }
    const uint read_begin = (p.sliding_window && first_q >= p.sliding_window)
        ? first_q - p.sliding_window + 1u : 0u;
    const uint read_limit = first_q + nt;
    uint k_begin = (p.sliding_window > 0u && min_pos >= p.sliding_window) ? (min_pos - p.sliding_window + 1u) : 0u;
    uint k_limit = max_pos + 1u;
    uint n_kv_tiles = (k_limit - k_begin + BK - 1u) / BK;
    uint ks = 0u, ke = 0u;
    mg_gqa_compute_kv_split_bounds(k_begin, k_limit, n_kv_tiles, sp, p.num_splits, BK, p.balanced_split, ks, ke);

    if (ks >= ke) {
        if (p.num_splits > 1u) {
            if (tid < valid_rows) {
                uint dt = tid / G;
                uint gh = tid - dt * G;
                uint h = kv_head * G + gh;
                ulong pidx = (ulong(q_base + dt) * ulong(p.Hq) + ulong(h)) * ulong(p.num_splits) + ulong(sp);
                part_ml[pidx] = float2(-FLT_MAX, 0.0f);
            }
        } else {
            uint r_load = tid >> 3u;
            uint c_load = (tid & 7u) * 16u;
            for (uint p2 = 0u; p2 < 2u; ++p2) {
                uint rr = r_load + p2 * 32u;
                if (rr < valid_rows) {
                    uint dt = rr / G;
                    uint gh = rr - dt * G;
                    uint h = kv_head * G + gh;
                    ulong off = (ulong(q_base + dt) * ulong(p.Hq) + ulong(h)) * 128ul + ulong(c_load);
                    device bfloat4* d4 = reinterpret_cast<device bfloat4*>(out + off);
                    d4[0] = bfloat4(0.0bf); d4[1] = bfloat4(0.0bf); d4[2] = bfloat4(0.0bf); d4[3] = bfloat4(0.0bf);
                }
            }
        }
        return;
    }

    float scale2 = rsqrt(float(HD)) * 1.4426950408889634f;
    ulong base_slot = ulong(p.slot_id) * p.slot_stride;


    if (tid < MT) {
        sM[tid] = -FLT_MAX;
        sL[tid] = 0.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* q_base_ptr = const_cast<device bfloat*>(q_gqa + ulong(kv_head) * ulong(p.T) * ulong(G) * 128ul);
    // Keep the physical head stride at T. Bound only this MPP view so a
    // compact group cannot read any query in a later group or another node.
    const uint q_limit = Absolute ? q_base + nt : p.T;
    auto tQ_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        q_base_ptr, dextents<int32_t, 2>(128, int32_t(q_limit * G)));
    auto mQ = tQ_all.slice(0, int32_t(q_base * G));
    auto tK = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(sKV, extents<int32_t, 128, 64>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(sP, extents<int32_t, 64, 64>());
    auto tV = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(sKV, extents<int32_t, 128, 64>());

    constexpr auto descQK = matmul2d_descriptor(64, 64, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(64, 128, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;
    auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(tK), float>();
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    uint r_load = tid >> 3u;
    uint c_load = (tid & 7u) * 16u;
    uint q_row = tid >> 2u;
    uint sub_c = tid & 3u;
    uint j0 = sub_c * 16u;
    uint row_dt = q_row / G;
    uint qp = p.start_pos + path.x + row_dt;
    uint q_k_start = (p.sliding_window > 0u && qp >= p.sliding_window) ? (qp - p.sliding_window + 1u) : 0u;

    for (uint kp0 = ks; kp0 < ke; kp0 += BK) {
        uint n_kv = min(BK, ke - kp0);
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint rr = r_load + p2 * 32u;
            threadgroup bfloat4* kv_dst4 = reinterpret_cast<threadgroup bfloat4*>(sKV + rr * HD + c_load);
            if (rr < n_kv && (!Absolute || (kp0 + rr >= read_begin && kp0 + rr < read_limit))) {
                uint slot_k = (kp0 + rr) % p.kv_cap;
                ulong off = base_slot + (ulong(slot_k) * ulong(p.Hkv) + ulong(kv_head)) * 128ul + ulong(c_load);
                device const bfloat* src = k_cache + off;
                if (Tree && kp0 + rr >= p.start_pos) {
                    const uint row = mg_tree_row(path, kp0 + rr - p.start_pos);
                    src = branch.keys + (ulong(row) * p.Hkv + kv_head) * 128ul + c_load;
                }
                device const bfloat4* kp4 = reinterpret_cast<device const bfloat4*>(src);
                kv_dst4[0] = kp4[0]; kv_dst4[1] = kp4[1]; kv_dst4[2] = kp4[2]; kv_dst4[3] = kp4[3];
            } else {
                kv_dst4[0] = bfloat4(0.0bf); kv_dst4[1] = bfloat4(0.0bf); kv_dst4[2] = bfloat4(0.0bf); kv_dst4[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(mQ, tK, cS);
        threadgroup float* sS = reinterpret_cast<threadgroup float*>(sKV);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                sS[uint(idx[1]) * BK + uint(idx[0])] = cS[i] * scale2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_row < valid_rows) {
            float vals[16];
            float m_loc = -FLT_MAX;
            bool full_interior = (n_kv == BK) && (kp0 >= q_k_start) && (kp0 + BK - 1u <= qp);
            if (full_interior) {
                for (uint jj = 0u; jj < 16u; ++jj) {
                    float v = sS[q_row * BK + j0 + jj];
                    vals[jj] = v;
                    m_loc = max(m_loc, v);
                }
            } else {
                for (uint jj = 0u; jj < 16u; ++jj) {
                    uint j = j0 + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp >= q_k_start && kp <= qp) {
                        float v = sS[q_row * BK + j];
                        vals[jj] = v;
                        m_loc = max(m_loc, v);
                    } else {
                        vals[jj] = -FLT_MAX;
                    }
                }
            }
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
            if (m_loc <= -1e30f) {
                for (uint jj = 0u; jj < 16u; ++jj) sP[q_row * BK + j0 + jj] = bfloat(0.0bf);
                if (sub_c == 0u) sAlpha[q_row] = 1.0f;
            } else {
                float m_old = sM[q_row];
                float m_new = max(m_old, m_loc);
                float al = (m_old > -1e30f) ? exp2(m_old - m_new) : 0.0f;
                float l_loc = 0.0f;
                if (full_interior) {
                    for (uint jj = 0u; jj < 16u; ++jj) {
                        float pr = exp2(vals[jj] - m_new);
                        l_loc += pr;
                        sP[q_row * BK + j0 + jj] = bfloat(pr);
                    }
                } else {
                    for (uint jj = 0u; jj < 16u; ++jj) {
                        uint j = j0 + jj;
                        uint kp = kp0 + j;
                        if (j < n_kv && kp >= q_k_start && kp <= qp) {
                            float pr = exp2(vals[jj] - m_new);
                            l_loc += pr;
                            sP[q_row * BK + j] = bfloat(pr);
                        } else {
                            sP[q_row * BK + j] = bfloat(0.0bf);
                        }
                    }
                }
                l_loc += simd_shuffle_xor(l_loc, 1u);
                l_loc += simd_shuffle_xor(l_loc, 2u);
                if (sub_c == 0u) {
                    sAlpha[q_row] = al;
                    sM[q_row] = m_new;
                    sL[q_row] = sL[q_row] * al + l_loc;
                }
            }
        } else {
            for (uint jj = 0u; jj < 16u; ++jj) sP[q_row * BK + j0 + jj] = bfloat(0.0bf);
            if (sub_c == 0u) sAlpha[q_row] = 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint rr = r_load + p2 * 32u;
            threadgroup bfloat4* kv_dst4 = reinterpret_cast<threadgroup bfloat4*>(sKV + rr * HD + c_load);
            if (rr < n_kv && (!Absolute || (kp0 + rr >= read_begin && kp0 + rr < read_limit))) {
                uint slot_k = (kp0 + rr) % p.kv_cap;
                ulong off = base_slot + (ulong(slot_k) * ulong(p.Hkv) + ulong(kv_head)) * 128ul + ulong(c_load);
                device const bfloat* src = v_cache + off;
                if (Tree && kp0 + rr >= p.start_pos) {
                    const uint row = mg_tree_row(path, kp0 + rr - p.start_pos);
                    src = branch.values + (ulong(row) * p.Hkv + kv_head) * 128ul + c_load;
                }
                device const bfloat4* vp4 = reinterpret_cast<device const bfloat4*>(src);
                kv_dst4[0] = vp4[0]; kv_dst4[1] = vp4[1]; kv_dst4[2] = vp4[2]; kv_dst4[3] = vp4[3];
            } else {
                kv_dst4[0] = bfloat4(0.0bf); kv_dst4[1] = bfloat4(0.0bf); kv_dst4[2] = bfloat4(0.0bf); kv_dst4[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sAlpha[uint(idx[1])];
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.num_splits > 1u) {
        if (tid < valid_rows) {
            uint dt = tid / G;
            uint gh = tid - dt * G;
            uint h = kv_head * G + gh;
            ulong pidx = (ulong(q_base + dt) * ulong(p.Hq) + ulong(h)) * ulong(p.num_splits) + ulong(sp);
            part_ml[pidx] = (sL[tid] > 0.0f) ? float2(sM[tid], sL[tid]) : float2(-FLT_MAX, 0.0f);
        }
        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint d = uint(idx[0]);
                uint qr = uint(idx[1]);
                if (qr < valid_rows && d < HD) {
                    uint dt = qr / G;
                    uint gh = qr - dt * G;
                    uint h = kv_head * G + gh;
                    ulong pidx = (ulong(q_base + dt) * ulong(p.Hq) + ulong(h)) * ulong(p.num_splits) + ulong(sp);
                    part_o[pidx * 128ul + ulong(d)] = cO[i];
                }
            }
        }
    } else {
        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint d = uint(idx[0]);
                uint qr = uint(idx[1]);
                if (qr < valid_rows && d < HD) {
                    uint dt = qr / G;
                    uint gh = qr - dt * G;
                    uint h = kv_head * G + gh;
                    float inv_l = (sL[qr] > 0.0f) ? (1.0f / sL[qr]) : 0.0f;
                    ulong off = (ulong(q_base + dt) * ulong(p.Hq) + ulong(h)) * 128ul + ulong(d);
                    float g = float(gate[off]);
                    float sig = 1.0f / (1.0f + exp(-g));
                    out[off] = bfloat((cO[i] * inv_l) * sig);
                }
            }
        }
    }
}

kernel void mg_attn_gqa_devq_64x64(
    device const bfloat* q_gqa       [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    device float2* part_ml           [[buffer(5)]],
    device float* part_o             [[buffer(6)]],
    constant MgAttnGqaParams& p      [[buffer(7)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    constexpr uint MT = 64u, BK = 64u, HD = 128u;
    threadgroup bfloat sKV[BK * HD];
    threadgroup bfloat sP[MT * BK];
    threadgroup float sM[MT];
    threadgroup float sL[MT];
    threadgroup float sAlpha[MT];
    mg_attn_gqa_devq_64x64_impl<false>(
        q_gqa, gate, k_cache, v_cache, out, part_ml, part_o, p, tgid, tid,
        sKV, sP, sM, sL, sAlpha, {});
}

#if __METAL_VERSION__ >= 400
kernel void mg_tree_gqa_devq_64x64(
    device const bfloat* q_gqa       [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    device float2* part_ml           [[buffer(5)]],
    device float* part_o             [[buffer(6)]],
    constant MgAttnGqaParams& p      [[buffer(7)]],
    device const uint2* paths           [[buffer(8)]],
    device const bfloat* tree_k          [[buffer(9)]],
    device const bfloat* tree_v          [[buffer(10)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    constexpr uint MT = 64u, BK = 64u, HD = 128u;
    threadgroup bfloat sKV[BK * HD];
    threadgroup bfloat sP[MT * BK];
    threadgroup float sM[MT];
    threadgroup float sL[MT];
    threadgroup float sAlpha[MT];
    mg_attn_gqa_devq_64x64_impl<true>(
        q_gqa, gate, k_cache, v_cache, out, part_ml, part_o, p, tgid, tid,
        sKV, sP, sM, sL, sAlpha, {paths, tree_k, tree_v});
}

// Diagnostic variants use the same buffers and reducer as the ordinary kernels.
kernel void mg_abs_gqa_devq_64x64(
    device const bfloat* q_gqa       [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    device float2* part_ml           [[buffer(5)]],
    device float* part_o             [[buffer(6)]],
    constant MgAttnGqaParams& p      [[buffer(7)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    constexpr uint MT = 64u, BK = 64u, HD = 128u;
    threadgroup bfloat sKV[BK * HD];
    threadgroup bfloat sP[MT * BK];
    threadgroup float sM[MT];
    threadgroup float sL[MT];
    threadgroup float sAlpha[MT];
    mg_attn_gqa_devq_64x64_impl<false, true>(
        q_gqa, gate, k_cache, v_cache, out, part_ml, part_o, p, tgid, tid,
        sKV, sP, sM, sL, sAlpha, {});
}

kernel void mg_abs_tree_gqa_devq_64x64(
    device const bfloat* q_gqa       [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    device float2* part_ml           [[buffer(5)]],
    device float* part_o             [[buffer(6)]],
    constant MgAttnGqaParams& p      [[buffer(7)]],
    device const uint2* paths           [[buffer(8)]],
    device const bfloat* tree_k          [[buffer(9)]],
    device const bfloat* tree_v          [[buffer(10)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    constexpr uint MT = 64u, BK = 64u, HD = 128u;
    threadgroup bfloat sKV[BK * HD];
    threadgroup bfloat sP[MT * BK];
    threadgroup float sM[MT];
    threadgroup float sL[MT];
    threadgroup float sAlpha[MT];
    mg_attn_gqa_devq_64x64_impl<true, true>(
        q_gqa, gate, k_cache, v_cache, out, part_ml, part_o, p, tgid, tid,
        sKV, sP, sM, sL, sAlpha, {paths, tree_k, tree_v});
}
#endif
#else
kernel void mg_attn_gated_prefill(
    device const bfloat* q           [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    constant MgAttnParams& p         [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint2 tpg2                       [[threads_per_threadgroup]])
{
    constexpr uint HD = 128u;
    constexpr uint BK = 16u;
    uint tpg = tpg2.x;
    uint n_sgs = tpg >> 5u;
    uint h = tgid.x;
    uint q_base = tgid.y * 32u;
    uint kv_head = h / (p.Hq / p.Hkv);
    float scale = rsqrt(float(HD));
    ulong base_slot = ulong(p.slot_id) * p.slot_stride;

    threadgroup bfloat sh_k[BK * HD];
    threadgroup bfloat sh_v[BK * HD];

    for (uint sub = 0u; sub < 32u; sub += n_sgs) {
        uint t = q_base + sub + sg_id;
        uint pos = p.start_pos + t;
        uint max_t = min(q_base + sub + n_sgs - 1u, p.T - 1u);
        uint max_pos = p.start_pos + max_t;
        uint min_pos = p.start_pos + q_base + sub;
        uint k_begin = (p.sliding_window > 0u && min_pos >= p.sliding_window) ? (min_pos - p.sliding_window + 1u) : 0u;
        uint k_limit = max_pos + 1u;
        uint my_k_start = (p.sliding_window > 0u && pos >= p.sliding_window) ? (pos - p.sliding_window + 1u) : 0u;

        float4 q_reg = float4(0.0f);
        float4 o_reg = float4(0.0f);
        if (t < p.T) {
            device const bfloat4* qr = reinterpret_cast<device const bfloat4*>(
                q + (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(HD));
            q_reg = float4(qr[lane]);
        }
        float m_w = -FLT_MAX;
        float l_w = 0.0f;
        for (uint kb = k_begin; kb < k_limit; kb += BK) {
            uint tile_len = min(BK, k_limit - kb);
            for (uint idx = tid; idx < tile_len * 32u; idx += tpg) {
                uint tk = idx >> 5u;
                uint vec = idx & 31u;
                uint slot_k = (kb + tk) % p.kv_cap;
                ulong base = base_slot + (ulong(slot_k) * ulong(p.Hkv) + ulong(kv_head)) * ulong(HD) + ulong(vec) * 4u;
                reinterpret_cast<threadgroup bfloat4*>(sh_k)[tk * 32u + vec] =
                    *reinterpret_cast<device const bfloat4*>(k_cache + base);
                reinterpret_cast<threadgroup bfloat4*>(sh_v)[tk * 32u + vec] =
                    *reinterpret_cast<device const bfloat4*>(v_cache + base);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t < p.T && kb <= pos) {
                uint tk_end = min(tile_len, pos - kb + 1u);
                uint tk_start = (kb < my_k_start) ? (my_k_start - kb) : 0u;
                for (uint tk = tk_start; tk < tk_end; ++tk) {
                    float4 kv = float4(reinterpret_cast<threadgroup bfloat4*>(sh_k)[tk * 32u + lane]);
                    float dot_v = simd_sum(dot(q_reg, kv)) * scale;
                    float m_new = max(m_w, dot_v);
                    float alpha = exp(m_w - m_new);
                    float pv = exp(dot_v - m_new);
                    l_w = l_w * alpha + pv;
                    float4 vv = float4(reinterpret_cast<threadgroup bfloat4*>(sh_v)[tk * 32u + lane]);
                    o_reg = fma(float4(pv), vv, o_reg * alpha);
                    m_w = m_new;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t < p.T) {
            ulong q_off = (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(HD);
            float4 gv = float4(reinterpret_cast<device const bfloat4*>(gate + q_off)[lane]);
            float4 sig = 1.0f / (1.0f + exp(-gv));
            float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
            reinterpret_cast<device bfloat4*>(out + q_off)[lane] = bfloat4((o_reg * inv_l) * sig);
        }
    }
}
#endif

kernel void mg_nvfp4_lm_head_softcap_t1(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device float* logits_out         [[buffer(3)]],
    constant MgLmHeadParams& p       [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * 4u + sg_id) * 4u;
    if (row0 >= p.V) return;

    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    bool ok1 = (row0 + 1u) < p.V;
    bool ok2 = (row0 + 2u) < p.V;
    bool ok3 = (row0 + 3u) < p.V;

    device const uint4* w0 = reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0) * w_stride);
    device const ushort* s0 = reinterpret_cast<device const ushort*>(w_sc + ulong(row0) * sc_stride);
    device const uint4* w1 = ok1 ? reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0 + 1u) * w_stride) : w0;
    device const ushort* s1 = ok1 ? reinterpret_cast<device const ushort*>(w_sc + ulong(row0 + 1u) * sc_stride) : s0;
    device const uint4* w2 = ok2 ? reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0 + 2u) * w_stride) : w0;
    device const ushort* s2 = ok2 ? reinterpret_cast<device const ushort*>(w_sc + ulong(row0 + 2u) * sc_stride) : s0;
    device const uint4* w3 = ok3 ? reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0 + 3u) * w_stride) : w0;
    device const ushort* s3 = ok3 ? reinterpret_cast<device const ushort*>(w_sc + ulong(row0 + 3u) * sc_stride) : s0;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);

    uint n_pairs = p.K >> 5u;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        uint xb = pr * 8u;
        float4 xv0 = float4(x4[xb + 0u]);
        float4 xv1 = float4(x4[xb + 1u]);
        float4 xv2 = float4(x4[xb + 2u]);
        float4 xv3 = float4(x4[xb + 3u]);
        float4 xv4 = float4(x4[xb + 4u]);
        float4 xv5 = float4(x4[xb + 5u]);
        float4 xv6 = float4(x4[xb + 6u]);
        float4 xv7 = float4(x4[xb + 7u]);

        uint4 q0 = w0[pr];
        if (kMgIsInt4) {
            half2 so0 = reinterpret_cast<device const half2*>(w_sc)[ulong(row0) * ulong(p.K >> 8u) + ulong(pr >> 3u)];
            float2 sof0 = float2(so0);
            float sc0 = sof0.x, off0 = sof0.y;
            if (kMgInt4Fast) {
                float b0 = off0 * sc0;
                float s0c = (kMgInt4Magic && kMgInt4SubnormAlu) ? (sc0 * 16777216.0f) : sc0;
                sum0 += mg_dot16_int4_hoisted_q(q0.x, q0.y, s0c, b0, xv0, xv1, xv2, xv3);
                sum0 += mg_dot16_int4_hoisted_q(q0.z, q0.w, s0c, b0, xv4, xv5, xv6, xv7);
                if (ok1) {
                    uint4 q1 = w1[pr];
                    half2 so1 = reinterpret_cast<device const half2*>(w_sc)[ulong(row0 + 1u) * ulong(p.K >> 8u) + ulong(pr >> 3u)];
                    float2 sof1 = float2(so1);
                    float sc1 = sof1.x, b1 = sof1.y * sc1;
                    float s1c = (kMgInt4Magic && kMgInt4SubnormAlu) ? (sc1 * 16777216.0f) : sc1;
                    sum1 += mg_dot16_int4_hoisted_q(q1.x, q1.y, s1c, b1, xv0, xv1, xv2, xv3);
                    sum1 += mg_dot16_int4_hoisted_q(q1.z, q1.w, s1c, b1, xv4, xv5, xv6, xv7);
                }
                if (ok2) {
                    uint4 q2 = w2[pr];
                    half2 so2 = reinterpret_cast<device const half2*>(w_sc)[ulong(row0 + 2u) * ulong(p.K >> 8u) + ulong(pr >> 3u)];
                    float2 sof2 = float2(so2);
                    float sc2 = sof2.x, b2 = sof2.y * sc2;
                    float s2c = (kMgInt4Magic && kMgInt4SubnormAlu) ? (sc2 * 16777216.0f) : sc2;
                    sum2 += mg_dot16_int4_hoisted_q(q2.x, q2.y, s2c, b2, xv0, xv1, xv2, xv3);
                    sum2 += mg_dot16_int4_hoisted_q(q2.z, q2.w, s2c, b2, xv4, xv5, xv6, xv7);
                }
                if (ok3) {
                    uint4 q3 = w3[pr];
                    half2 so3 = reinterpret_cast<device const half2*>(w_sc)[ulong(row0 + 3u) * ulong(p.K >> 8u) + ulong(pr >> 3u)];
                    float2 sof3 = float2(so3);
                    float sc3 = sof3.x, b3 = sof3.y * sc3;
                    float s3c = (kMgInt4Magic && kMgInt4SubnormAlu) ? (sc3 * 16777216.0f) : sc3;
                    sum3 += mg_dot16_int4_hoisted_q(q3.x, q3.y, s3c, b3, xv0, xv1, xv2, xv3);
                    sum3 += mg_dot16_int4_hoisted_q(q3.z, q3.w, s3c, b3, xv4, xv5, xv6, xv7);
                }
            } else {
                sum0 += mg_dot16_q(q0.x, q0.y, sc0, off0, xv0, xv1, xv2, xv3);
                sum0 += mg_dot16_q(q0.z, q0.w, sc0, off0, xv4, xv5, xv6, xv7);
                if (ok1) {
                    uint4 q1 = w1[pr];
                    half2 so1 = reinterpret_cast<device const half2*>(w_sc)[ulong(row0 + 1u) * ulong(p.K >> 8u) + ulong(pr >> 3u)];
                    float sc1 = float(so1.x), off1 = float(so1.y);
                    sum1 += mg_dot16_q(q1.x, q1.y, sc1, off1, xv0, xv1, xv2, xv3);
                    sum1 += mg_dot16_q(q1.z, q1.w, sc1, off1, xv4, xv5, xv6, xv7);
                }
                if (ok2) {
                    uint4 q2 = w2[pr];
                    half2 so2 = reinterpret_cast<device const half2*>(w_sc)[ulong(row0 + 2u) * ulong(p.K >> 8u) + ulong(pr >> 3u)];
                    float sc2 = float(so2.x), off2 = float(so2.y);
                    sum2 += mg_dot16_q(q2.x, q2.y, sc2, off2, xv0, xv1, xv2, xv3);
                    sum2 += mg_dot16_q(q2.z, q2.w, sc2, off2, xv4, xv5, xv6, xv7);
                }
                if (ok3) {
                    uint4 q3 = w3[pr];
                    half2 so3 = reinterpret_cast<device const half2*>(w_sc)[ulong(row0 + 3u) * ulong(p.K >> 8u) + ulong(pr >> 3u)];
                    float sc3 = float(so3.x), off3 = float(so3.y);
                    sum3 += mg_dot16_q(q3.x, q3.y, sc3, off3, xv0, xv1, xv2, xv3);
                    sum3 += mg_dot16_q(q3.z, q3.w, sc3, off3, xv4, xv5, xv6, xv7);
                }
            }
        } else {
            if (kMgNvfp4FastAlu && kMgNvfp4AluV2) {
                xv0 *= 16384.0f; xv1 *= 16384.0f; xv2 *= 16384.0f; xv3 *= 16384.0f;
                xv4 *= 16384.0f; xv5 *= 16384.0f; xv6 *= 16384.0f; xv7 *= 16384.0f;
            }
            float2 dsc0 = mg_decode_e4m3_pair(s0[pr]);
            sum0 = fma(mg_dot16(q0.x, q0.y, xv0, xv1, xv2, xv3), dsc0.x, sum0);
            sum0 = fma(mg_dot16(q0.z, q0.w, xv4, xv5, xv6, xv7), dsc0.y, sum0);

            if (ok1) {
                uint4 q1 = w1[pr]; float2 dsc1 = mg_decode_e4m3_pair(s1[pr]);
                sum1 = fma(mg_dot16(q1.x, q1.y, xv0, xv1, xv2, xv3), dsc1.x, sum1);
                sum1 = fma(mg_dot16(q1.z, q1.w, xv4, xv5, xv6, xv7), dsc1.y, sum1);
            }
            if (ok2) {
                uint4 q2 = w2[pr]; float2 dsc2 = mg_decode_e4m3_pair(s2[pr]);
                sum2 = fma(mg_dot16(q2.x, q2.y, xv0, xv1, xv2, xv3), dsc2.x, sum2);
                sum2 = fma(mg_dot16(q2.z, q2.w, xv4, xv5, xv6, xv7), dsc2.y, sum2);
            }
            if (ok3) {
                uint4 q3 = w3[pr]; float2 dsc3 = mg_decode_e4m3_pair(s3[pr]);
                sum3 = fma(mg_dot16(q3.x, q3.y, xv0, xv1, xv2, xv3), dsc3.x, sum3);
                sum3 = fma(mg_dot16(q3.z, q3.w, xv4, xv5, xv6, xv7), dsc3.y, sum3);
            }
        }
    }

    float inv_sc = (p.softcap > 0.0f) ? (p.out_mult / p.softcap) : p.out_mult;
    sum0 = simd_sum(sum0) * p.gscale;
    if (lane == 0u) {
        logits_out[row0] = (p.softcap > 0.0f) ? (p.softcap * tanh(sum0 * inv_sc)) : (sum0 * inv_sc);
    }
    if (ok1) {
        sum1 = simd_sum(sum1) * p.gscale;
        if (lane == 0u) {
            logits_out[row0 + 1u] = (p.softcap > 0.0f) ? (p.softcap * tanh(sum1 * inv_sc)) : (sum1 * inv_sc);
        }
    }
    if (ok2) {
        sum2 = simd_sum(sum2) * p.gscale;
        if (lane == 0u) {
            logits_out[row0 + 2u] = (p.softcap > 0.0f) ? (p.softcap * tanh(sum2 * inv_sc)) : (sum2 * inv_sc);
        }
    }
    if (ok3) {
        sum3 = simd_sum(sum3) * p.gscale;
        if (lane == 0u) {
            logits_out[row0 + 3u] = (p.softcap > 0.0f) ? (p.softcap * tanh(sum3 * inv_sc)) : (sum3 * inv_sc);
        }
    }
}

kernel void mg_nvfp4_lm_head_softcap_multi_m(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device float* logits_out         [[buffer(3)]],
    constant MgLmHeadParams& p       [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + sg_id;
    if (row >= p.V) return;

    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    device const uint4* wr = reinterpret_cast<device const uint4*>(w_fp4 + ulong(row) * w_stride);
    device const ushort* sr = reinterpret_cast<device const ushort*>(w_sc + ulong(row) * sc_stride);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    uint n_pairs = p.K >> 5u;
    ulong K_u = ulong(p.K);
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        uint4 qw = wr[pr];
        ulong off0 = ulong(pr) * 32u;
        if (kMgIsInt4) {
            half2 so = reinterpret_cast<device const half2*>(w_sc)[ulong(row) * ulong(p.K >> 8u) + ulong(pr >> 3u)];
            float2 sof = float2(so);
            float sc = sof.x, off_q = sof.y;
            mg_dot16_multi_m_q(qw.x, qw.y, sc, off_q, x, K_u, off0, s0, s1, s2, s3, s4, s5, s6, s7);
            mg_dot16_multi_m_q(qw.z, qw.w, sc, off_q, x, K_u, off0 + 16u, s0, s1, s2, s3, s4, s5, s6, s7);
        } else {
            float2 dsp = mg_decode_e4m3_pair(sr[pr]);
            mg_dot16_multi_m(qw.x, qw.y, dsp.x, x, K_u, off0, s0, s1, s2, s3, s4, s5, s6, s7);
            mg_dot16_multi_m(qw.z, qw.w, dsp.y, x, K_u, off0 + 16u, s0, s1, s2, s3, s4, s5, s6, s7);
        }
    }

    ulong V_u = ulong(p.V);
    float inv_sc = (p.softcap > 0.0f) ? (p.out_mult / p.softcap) : p.out_mult;
    s0 = simd_sum(s0) * p.gscale; if (lane == 0u) logits_out[row] = (p.softcap > 0.0f) ? (p.softcap * tanh(s0 * inv_sc)) : (s0 * inv_sc);
    if (kMgMultiM > 1u) { s1 = simd_sum(s1) * p.gscale; if (lane == 0u) logits_out[V_u + row] = (p.softcap > 0.0f) ? (p.softcap * tanh(s1 * inv_sc)) : (s1 * inv_sc); }
    if (kMgMultiM > 2u) { s2 = simd_sum(s2) * p.gscale; if (lane == 0u) logits_out[2u * V_u + row] = (p.softcap > 0.0f) ? (p.softcap * tanh(s2 * inv_sc)) : (s2 * inv_sc); }
    if (kMgMultiM > 3u) { s3 = simd_sum(s3) * p.gscale; if (lane == 0u) logits_out[3u * V_u + row] = (p.softcap > 0.0f) ? (p.softcap * tanh(s3 * inv_sc)) : (s3 * inv_sc); }
    if (kMgMultiM > 4u) { s4 = simd_sum(s4) * p.gscale; if (lane == 0u) logits_out[4u * V_u + row] = (p.softcap > 0.0f) ? (p.softcap * tanh(s4 * inv_sc)) : (s4 * inv_sc); }
    if (kMgMultiM > 5u) { s5 = simd_sum(s5) * p.gscale; if (lane == 0u) logits_out[5u * V_u + row] = (p.softcap > 0.0f) ? (p.softcap * tanh(s5 * inv_sc)) : (s5 * inv_sc); }
    if (kMgMultiM > 6u) { s6 = simd_sum(s6) * p.gscale; if (lane == 0u) logits_out[6u * V_u + row] = (p.softcap > 0.0f) ? (p.softcap * tanh(s6 * inv_sc)) : (s6 * inv_sc); }
    if (kMgMultiM > 7u) { s7 = simd_sum(s7) * p.gscale; if (lane == 0u) logits_out[7u * V_u + row] = (p.softcap > 0.0f) ? (p.softcap * tanh(s7 * inv_sc)) : (s7 * inv_sc); }
}

#if __METAL_VERSION__ >= 400
kernel void mg_nvfp4_lm_head_mpp32(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device float* logits_out         [[buffer(3)]],
    constant MgLmHeadParams& p       [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.V || m0 >= p.M) return;

    threadgroup bfloat sB[64 * 64];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(
        sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
    }

    uint b_r0 = tid >> 2u;
    uint b_c = (tid & 3u) * 16u;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    float sc_c[2] = {0.0f, 0.0f}, bias_c[2] = {0.0f, 0.0f};

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint b_gk = k0 + b_c;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 32u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + b_c);
            if (gn < p.V && b_gk < p.K) {
                float4 f0, f1, f2, f3;
                mg_load_unpack16_hoisted(w_fp4, w_sc, ulong(gn), p.K, b_gk, p.gscale, w_stride,
                                         cur_g256[p2], sc_c[p2], bias_c[p2], f0, f1, f2, f3);
                dst_b[0] = bfloat4(f0);
                dst_b[1] = bfloat4(f1);
                dst_b[2] = bfloat4(f2);
                dst_b[3] = bfloat4(f3);
            } else {
                dst_b[0] = bfloat4(0.0bf);
                dst_b[1] = bfloat4(0.0bf);
                dst_b[2] = bfloat4(0.0bf);
                dst_b[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_sc = (p.softcap > 0.0f) ? (p.out_mult / p.softcap) : p.out_mult;
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < p.V) {
                float val = cOut[i];
                logits_out[ulong(gmm) * ulong(p.V) + ulong(gnn)] =
                    (p.softcap > 0.0f) ? (p.softcap * tanh(val * inv_sc)) : (val * inv_sc);
            }
        }
    }
}
#else
kernel void mg_nvfp4_lm_head_mpp32(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device float* logits_out         [[buffer(3)]],
    constant MgLmHeadParams& p       [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    uint n_pairs = p.K >> 5u;
    float inv_sc = (p.softcap > 0.0f) ? (p.out_mult / p.softcap) : p.out_mult;
    for (uint dn = sg_id; dn < 64u; dn += 4u) {
        uint gn = n0 + dn;
        if (gn >= p.V) continue;
        device const uint4* wr = reinterpret_cast<device const uint4*>(w_fp4 + ulong(gn) * w_stride);
        device const ushort* sr = reinterpret_cast<device const ushort*>(w_sc + ulong(gn) * sc_stride);
        for (uint dm = 0u; dm < 32u; ++dm) {
            uint gm = m0 + dm;
            if (gm >= p.M) continue;
            device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + ulong(gm) * ulong(p.K));
            float acc = 0.0f;
            for (uint pr = lane; pr < n_pairs; pr += 32u) {
                uint4 qw = wr[pr];
                uint xb = pr * 8u;
                if (kMgIsInt4) {
                    half2 so = reinterpret_cast<device const half2*>(w_sc)[ulong(gn) * ulong(p.K >> 8u) + ulong(pr >> 3u)];
                    float sc = float(so.x), off_q = float(so.y);
                    acc += mg_dot16_q(qw.x, qw.y, sc, off_q, float4(x4[xb]), float4(x4[xb+1]), float4(x4[xb+2]), float4(x4[xb+3]));
                    acc += mg_dot16_q(qw.z, qw.w, sc, off_q, float4(x4[xb+4]), float4(x4[xb+5]), float4(x4[xb+6]), float4(x4[xb+7]));
                } else {
                    float2 dsp = mg_decode_e4m3_pair(sr[pr]);
                    acc = fma(mg_dot16(qw.x, qw.y, float4(x4[xb]), float4(x4[xb+1]), float4(x4[xb+2]), float4(x4[xb+3])),
                              dsp.x, acc);
                    acc = fma(mg_dot16(qw.z, qw.w, float4(x4[xb+4]), float4(x4[xb+5]), float4(x4[xb+6]), float4(x4[xb+7])),
                              dsp.y, acc);
                }
            }
            acc = simd_sum(acc) * p.gscale;
            if (lane == 0u) {
                logits_out[ulong(gm) * ulong(p.V) + ulong(gn)] =
                    (p.softcap > 0.0f) ? (p.softcap * tanh(acc * inv_sc)) : (acc * inv_sc);
            }
        }
    }
}
#endif

kernel void mg_argmax_f32(
    device const float* logits   [[buffer(0)]],
    device int32_t* out_ids      [[buffer(1)]],
    constant MgArgmaxParams& p   [[buffer(2)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tpg                     [[threads_per_threadgroup]])
{
    if (tgid >= p.B) return;
    device const float* row = logits + ulong(tgid) * ulong(p.V);
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (uint i = tid; i < p.V; i += tpg) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = int32_t(i);
        }
    }
    threadgroup float sm_v[256];
    threadgroup int32_t sm_i[256];
    sm_v[tid] = best_v;
    sm_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (sm_v[tid + s] > sm_v[tid] ||
                (sm_v[tid + s] == sm_v[tid] && sm_i[tid + s] < sm_i[tid])) {
                sm_v[tid] = sm_v[tid + s];
                sm_i[tid] = sm_i[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out_ids[tgid] = sm_i[0];
}

struct MgArgmaxSplitParams {
    uint32_t B;
    uint32_t V;
    uint32_t num_splits;
    uint32_t pad0;
};

// Wave 8 E43: 2-stage split argmax preserving exact strict '>' / lowest-index tie-break.
// Stage 1: grid (num_splits, B), tpg=256. Each split scans contiguous slice [s_lo, s_hi).
kernel void mg_argmax_split_f32(
    device const float* logits       [[buffer(0)]],
    device float* part_vals          [[buffer(1)]],
    device int32_t* part_idxs        [[buffer(2)]],
    constant MgArgmaxSplitParams& p  [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint2 tpg2                       [[threads_per_threadgroup]])
{
    uint tpg = tpg2.x;
    uint s = tgid.x;
    uint b = tgid.y;
    if (s >= p.num_splits || b >= p.B || p.V == 0u) return;
    uint chunk = (p.V + p.num_splits - 1u) / p.num_splits;
    uint lo = s * chunk;
    uint hi = min(lo + chunk, p.V);
    device const float* row = logits + ulong(b) * ulong(p.V);
    float best_v = -FLT_MAX;
    int32_t best_i = int32_t(lo < p.V ? lo : 0u);
    for (uint i = lo + tid; i < hi; i += tpg) {
        float v = row[i];
        if (v > best_v || (v == best_v && int32_t(i) < best_i)) {
            best_v = v;
            best_i = int32_t(i);
        }
    }
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_xor(best_v, off);
        int32_t oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    threadgroup float sm_v[8];
    threadgroup int32_t sm_i[8];
    uint n_sgs = tpg >> 5u;
    if (lane == 0u && sg_id < 8u) {
        sm_v[sg_id] = best_v;
        sm_i[sg_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < n_sgs) ? sm_v[lane] : -FLT_MAX;
        int32_t idx = (lane < n_sgs) ? sm_i[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (uint off = 4u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_xor(v, off);
            int32_t oi = simd_shuffle_xor(idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            ulong out_off = ulong(b) * ulong(p.num_splits) + ulong(s);
            part_vals[out_off] = v;
            part_idxs[out_off] = idx;
        }
    }
}

// Stage 2: grid (B, 1), tpg=256. Reduces (num_splits) (val, idx) pairs per row.
kernel void mg_argmax_pairs_f32(
    device const float* part_vals    [[buffer(0)]],
    device const int32_t* part_idxs  [[buffer(1)]],
    device int32_t* out_ids          [[buffer(2)]],
    constant MgArgmaxSplitParams& p  [[buffer(3)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tpg                         [[threads_per_threadgroup]])
{
    if (tgid >= p.B || p.num_splits == 0u) return;
    ulong base = ulong(tgid) * ulong(p.num_splits);
    float best_v = -FLT_MAX;
    int32_t best_i = 0x7FFFFFFF;
    for (uint s = tid; s < p.num_splits; s += tpg) {
        float v = part_vals[base + ulong(s)];
        int32_t idx = part_idxs[base + ulong(s)];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_xor(best_v, off);
        int32_t oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    threadgroup float sm_v[8];
    threadgroup int32_t sm_i[8];
    uint n_sgs = tpg >> 5u;
    if (lane == 0u && sg_id < 8u) {
        sm_v[sg_id] = best_v;
        sm_i[sg_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < n_sgs) ? sm_v[lane] : -FLT_MAX;
        int32_t idx = (lane < n_sgs) ? sm_i[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (uint off = 4u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_xor(v, off);
            int32_t oi = simd_shuffle_xor(idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            out_ids[tgid] = (best_i == 0x7FFFFFFF && idx == 0x7FFFFFFF) ? 0 : idx;
        }
    }
}

MG_INL void mg_lm_head_emit_tile_argmax(
    threadgroup const float* sgOut,
    threadgroup float* smTileV,
    threadgroup int32_t* smTileI,
    uint n0, uint sg_id, uint sg_c, uint lane,
    uint num_tiles, uint tile_x,
    constant MgLmHeadParams& p,
    device float* part_vals,
    device int32_t* part_idxs)
{
    uint r0 = lane >> 3u;
    uint c0 = lane & 7u;
    uint gn = n0 + sg_c + c0;
    float inv_sc = (p.softcap > 0.0f) ? (p.out_mult / p.softcap) : p.out_mult;
    // Note: tanh and positive softcap scaling are strictly monotonic; keep exact logits transform
    // so tie-break / -0.0 / NaN parity matches full logits + argmax exactly.
    #pragma unroll
    for (uint half_r = 0u; half_r < 2u; ++half_r) {
        uint rr = r0 + half_r * 4u;
        float v = -FLT_MAX;
        int32_t idx = 0x7FFFFFFF;
        if (gn < p.V && rr < p.M) {
            float raw = sgOut[rr * 8u + c0];
            v = (p.softcap > 0.0f) ? (p.softcap * tanh(raw * inv_sc)) : (raw * inv_sc);
            idx = int32_t(gn);
        }
        #pragma unroll
        for (uint off = 4u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_xor(v, off);
            int32_t oi = simd_shuffle_xor(idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (c0 == 0u && rr < p.M) {
            uint row_slot = rr * 4u + sg_id;
            smTileV[row_slot] = v;
            smTileI[row_slot] = idx;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && lane < p.M) {
        uint row_base = lane * 4u;
        float bv = smTileV[row_base];
        int32_t bi = smTileI[row_base];
        #pragma unroll
        for (uint s = 1u; s < 4u; ++s) {
            float cv = smTileV[row_base + s];
            int32_t ci = smTileI[row_base + s];
            if (cv > bv || (cv == bv && ci < bi)) {
                bv = cv;
                bi = ci;
            }
        }
        ulong out_off = ulong(lane) * ulong(num_tiles) + ulong(tile_x);
        part_vals[out_off] = bv;
        part_idxs[out_off] = bi;
    }
}

kernel void mg_nvfp4_lm_head_sg8_argmax(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device float* part_vals          [[buffer(3)]],
    device int32_t* part_idxs        [[buffer(4)]],
    constant MgLmHeadParams& p       [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    if (!kMgLmHeadArgmaxOnly) return;
    uint n0 = tgid.x * 32u;
    if (n0 >= p.V || p.M == 0u || p.M > 8u || p.K == 0u || (p.K & 15u) != 0u) return;

    threadgroup bfloat smX[8 * 68];
    threadgroup bfloat smW[32 * 68];
    threadgroup float smOut[4 * 64];
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr = tid >> 4u;
    uint xc = (tid & 15u) * 4u;
    uint wr = tid >> 2u;
    uint wc = (tid & 3u) * 16u;
    uint gn_load = n0 + wr;
    uint sg_c = sg_id * 8u;
    ulong w_stride = ulong(p.K >> 1u);
    uint cur_g256 = 0xFFFFFFFFu;
    float sc_c = 0.0f, bias_c = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint xk = k0 + xc;
        threadgroup bfloat4* dx = reinterpret_cast<threadgroup bfloat4*>(smX + xr * 68u + xc);
        if (xr < p.M && xk < p.K) {
            dx[0] = reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(p.K) + ulong(xk))[0];
        } else {
            dx[0] = bfloat4(0.0bf);
        }
        uint wk = k0 + wc;
        threadgroup bfloat4* dw = reinterpret_cast<threadgroup bfloat4*>(smW + wr * 68u + wc);
        if (gn_load < p.V && wk < p.K) {
            float4 f0, f1, f2, f3;
            mg_load_unpack16_hoisted(w_fp4, w_sc, ulong(gn_load), p.K, wk, p.gscale, w_stride,
                                     cur_g256, sc_c, bias_c, f0, f1, f2, f3);
            dw[0] = bfloat4(f0); dw[1] = bfloat4(f1); dw[2] = bfloat4(f2); dw[3] = bfloat4(f3);
        } else {
            dw[0] = bfloat4(0.0bf); dw[1] = bfloat4(0.0bf); dw[2] = bfloat4(0.0bf); dw[3] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb;
            simdgroup_load(ma, smX + kk, 68u);
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgOut = smOut + sg_id * 64u;
    simdgroup_store(acc, sgOut, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* smTileV = reinterpret_cast<threadgroup float*>(smW);
    threadgroup int32_t* smTileI = reinterpret_cast<threadgroup int32_t*>(smTileV + 32);
    uint num_tiles = (p.V + 31u) >> 5u;
    mg_lm_head_emit_tile_argmax(sgOut, smTileV, smTileI, n0, sg_id, sg_c, lane,
                                num_tiles, tgid.x, p, part_vals, part_idxs);
}

kernel void mg_nvfp4_lm_head_v2_sg8_argmax(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device float* part_vals          [[buffer(3)]],
    device int32_t* part_idxs        [[buffer(4)]],
    constant MgLmHeadParams& p       [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    if (!kMgLmHeadArgmaxOnly) return;
    uint n0 = tgid.x * 32u;
    if (n0 >= p.V || p.M == 0u || p.M > 8u || p.K == 0u || (p.K & 15u) != 0u) return;

    threadgroup bfloat smX[8 * 68];
    alignas(16) threadgroup bfloat smW[32 * 68];
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr = tid >> 4u;
    uint xc = (tid & 15u) * 4u;
    uint sg_c = sg_id * 8u;
    uint cur_g256 = 0xFFFFFFFFu;
    float sc_c = 0.0f, bias_c = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint xk = k0 + xc;
        threadgroup bfloat4* dx = reinterpret_cast<threadgroup bfloat4*>(smX + xr * 68u + xc);
        dx[0] = (xr < p.M && xk < p.K)
            ? reinterpret_cast<device const bfloat4*>(x + ulong(xr) * ulong(p.K) + ulong(xk))[0]
            : bfloat4(0.0bf);
        mg_v2_load_w32_k64(w_fp4, w_sc, p.V, p.K, p.gscale, n0, k0, p.K, tid, cur_g256, sc_c, bias_c, smW);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb;
            simdgroup_load(ma, smX + kk, 68u);
            simdgroup_load(mb, smW + sg_c * 68u + kk, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgOut = reinterpret_cast<threadgroup float*>(smW) + sg_id * 64u;
    simdgroup_store(acc, sgOut, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* smTileV = reinterpret_cast<threadgroup float*>(smX);
    threadgroup int32_t* smTileI = reinterpret_cast<threadgroup int32_t*>(smTileV + 32);
    uint num_tiles = (p.V + 31u) >> 5u;
    mg_lm_head_emit_tile_argmax(sgOut, smTileV, smTileI, n0, sg_id, sg_c, lane,
                                num_tiles, tgid.x, p, part_vals, part_idxs);
}

struct MgDf2SelectParams {
    uint nd;
    uint sel_rank;
    uint vocab_size;
    int32_t anchor_tok;
    uint write_verify_tokens;
};

// E14.1: 1-threadgroup greedy Top-16 DFlash-2 candidate selector.
// Sequential across pos=0..nd-1 (pred chaining), parallel across 16 candidates (each lane sums r=0..sel_rank-1
// in exact sequential order matching CPU reference). Strict '>' preserves first-wins tie-break.
kernel void mg_df2_select_top16_greedy(
    device const float* top_v        [[buffer(0)]],
    device const int32_t* top_i      [[buffer(1)]],
    device const bfloat* h_sel       [[buffer(2)]],
    device const bfloat* pred_cb     [[buffer(3)]],
    device const bfloat* succ_cb     [[buffer(4)]],
    device int32_t* out_drafts       [[buffer(5)]],
    device int32_t* out_verify_toks  [[buffer(6)]],
    device float* out_pre_conf       [[buffer(7)]],
    constant MgDf2SelectParams& p    [[buffer(8)]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    if (p.nd == 0u || p.sel_rank == 0u || p.sel_rank > 512u || p.vocab_size == 0u) return;

    threadgroup float sm_pv[512];
    threadgroup float sm_sc[16];
    threadgroup int32_t sm_id[16];
    threadgroup int32_t sm_pred;

    if (tid == 0u) {
        sm_pred = p.anchor_tok;
        if (p.write_verify_tokens != 0u) {
            out_verify_toks[0] = p.anchor_tok;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = 0u; pos < p.nd; ++pos) {
        int32_t pred = sm_pred;
        bool pred_ok = (pred >= 0 && uint(pred) < p.vocab_size);
        ulong p_base = pred_ok ? (ulong(uint(pred)) * ulong(p.sel_rank)) : 0ul;
        ulong h_base = ulong(pos) * ulong(p.sel_rank);
        for (uint r = tid; r < p.sel_rank; r += 256u) {
            float pr = pred_ok ? float(pred_cb[p_base + ulong(r)]) : 0.0f;
            float hr = float(h_sel[h_base + ulong(r)]);
            sm_pv[r] = pr * hr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16u) {
            int32_t cid = top_i[pos * 16u + tid];
            bool cid_ok = (cid >= 0 && uint(cid) < p.vocab_size);
            float corr = 0.0f;
            if (cid_ok) {
                ulong s_base = ulong(uint(cid)) * ulong(p.sel_rank);
                for (uint r = 0u; r < p.sel_rank; ++r) {
                    float prod = sm_pv[r] * float(succ_cb[s_base + ulong(r)]);
                    corr = corr + prod;
                }
            }
            sm_sc[tid] = top_v[pos * 16u + tid] + corr;
            sm_id[tid] = cid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float best_s = -1e30f;
            int32_t best_tok = sm_id[0];
            for (uint k = 0u; k < 16u; ++k) {
                float sc = sm_sc[k];
                if (sc > best_s) {
                    best_s = sc;
                    best_tok = sm_id[k];
                }
            }
            out_drafts[pos] = best_tok;
            if (p.write_verify_tokens != 0u) {
                out_verify_toks[1u + pos] = best_tok;
            }
            float sum = 0.0f;
            for (uint k = 0u; k < 16u; ++k) {
                float diff = sm_sc[k] - best_s;
                if (diff > 0.0f) diff = 0.0f;
                if (diff > -80.0f) sum += exp(diff);
            }
            float conf = 1.0f;
            if (sum > 0.0f) {
                float pc = 1.0f / sum;
                conf = (pc < 0.0f) ? 0.0f : ((pc > 1.0f) ? 1.0f : pc);
            }
            out_pre_conf[pos] = conf;
            sm_pred = best_tok;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ===== E17/E28: DFlash-2 Block Attention GQA + Split-KV =====
struct MgDf2AttnGqaParams {
    uint anchor_pos;
    uint B;
    uint cap;
    uint window_size;
    uint Hq;
    uint Hkv;
    uint HD;
    uint num_splits;
    uint balanced_split;
};

kernel void mg_df2_block_attn_splitkv_reduce(
    device const float2* part_ml     [[buffer(0)]],
    device const float* part_o       [[buffer(1)]],
    device bfloat* out               [[buffer(2)]],
    constant MgDf2AttnGqaParams& p   [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint h = tgid.x * 4u + sg_id;
    uint t = tgid.y;
    if (h >= p.Hq || t >= p.B || p.HD != 128u || p.num_splits == 0u) return;

    ulong base = (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.num_splits);
    float m_all = -FLT_MAX;
    float l_all = 0.0f;
    float4 o_all = float4(0.0f);
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float2 ml = part_ml[base + ulong(sp)];
        if (ml.y <= 0.0f) continue;
        float m_new = max(m_all, ml.x);
        float c1 = (l_all > 0.0f) ? exp2(m_all - m_new) : 0.0f;
        float c2 = exp2(ml.x - m_new);
        float4 po = reinterpret_cast<device const float4*>(part_o + (base + ulong(sp)) * 128ul)[lane];
        l_all = l_all * c1 + ml.y * c2;
        o_all = fma(float4(c2), po, o_all * c1);
        m_all = m_new;
    }
    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    ulong q_off = (ulong(t) * ulong(p.Hq) + ulong(h)) * 128ul;
    reinterpret_cast<device bfloat4*>(out + q_off)[lane] = bfloat4(o_all * inv_l);
}

// E28 Factor A: FP32-exact Split-KV GQA DF2 Block Attention (no BF16 sP truncation).
// Uses 4 simdgroups (128 threads) sharing coalesced bfloat4 loads of 16 (K, V) vectors in threadgroup SRAM.
kernel void mg_df2_block_attn_f32_gqa(
    device const bfloat* q_blk       [[buffer(0)]],
    device const bfloat* k_blk       [[buffer(1)]],
    device const bfloat* v_blk       [[buffer(2)]],
    device const bfloat* k_cache     [[buffer(3)]],
    device const bfloat* v_cache     [[buffer(4)]],
    device bfloat* out               [[buffer(5)]],
    device float2* part_ml           [[buffer(6)]],
    device float* part_o             [[buffer(7)]],
    constant MgDf2AttnGqaParams& p   [[buffer(8)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint h0 = tgid.x * 4u;
    uint h = h0 + sg_id;
    uint t = tgid.y;
    uint sp = tgid.z;
    if (t >= p.B || sp >= p.num_splits || p.num_splits == 0u ||
        p.HD != 128u || p.Hkv == 0u || p.cap == 0u || (p.Hq % p.Hkv) != 0u) return;

    uint G = p.Hq / p.Hkv;
    uint q_pos = p.anchor_pos + t;
    uint c_begin = (q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    if (c_begin > p.anchor_pos) c_begin = p.anchor_pos;
    uint k_limit = p.anchor_pos + p.B;
    uint n_total = (k_limit > c_begin) ? (k_limit - c_begin) : 0u;
    uint n_tiles = (n_total + 15u) >> 4u;
    uint t0 = uint((ulong(sp) * ulong(n_tiles)) / ulong(p.num_splits));
    uint t1 = uint((ulong(sp + 1u) * ulong(n_tiles)) / ulong(p.num_splits));
    uint ks = c_begin + t0 * 16u;
    uint ke = min(k_limit, c_begin + t1 * 16u);

    if (ks >= ke) {
        if (h < p.Hq) {
            if (p.num_splits > 1u) {
                if (lane == 0u) {
                    ulong pidx = (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.num_splits) + ulong(sp);
                    part_ml[pidx] = float2(-FLT_MAX, 0.0f);
                }
            } else {
                ulong q_off = (ulong(t) * ulong(p.Hq) + ulong(h)) * 128ul;
                reinterpret_cast<device bfloat4*>(out + q_off)[lane] = bfloat4(0.0bf);
            }
        }
        return;
    }

    float scale2 = rsqrt(128.0f) * 1.4426950408889634f;
    float4 qv = (h < p.Hq)
        ? float4(reinterpret_cast<device const bfloat4*>(q_blk + (ulong(t) * ulong(p.Hq) + ulong(h)) * 128ul)[lane])
        : float4(0.0f);
    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    float4 o_acc = float4(0.0f);

    if (G >= 4u && (G & 3u) == 0u && (h0 + 3u) < p.Hq) {
        uint kv_head = h0 / G;
        threadgroup bfloat sK[16 * 128];
        threadgroup bfloat sV[16 * 128];
        uint r_ld = tid >> 3u;
        uint c_ld = (tid & 7u) * 16u;
        for (uint kp0 = ks; kp0 < ke; kp0 += 16u) {
            uint n_step = min(16u, ke - kp0);
            if (r_ld < n_step) {
                uint kp = kp0 + r_ld;
                device const bfloat4* kp4;
                device const bfloat4* vp4;
                if (kp < p.anchor_pos) {
                    uint slot_k = kp % p.cap;
                    ulong off = (ulong(slot_k) * ulong(p.Hkv) + ulong(kv_head)) * 128ul + ulong(c_ld);
                    kp4 = reinterpret_cast<device const bfloat4*>(k_cache + off);
                    vp4 = reinterpret_cast<device const bfloat4*>(v_cache + off);
                } else {
                    uint jb = kp - p.anchor_pos;
                    ulong off = (ulong(jb) * ulong(p.Hkv) + ulong(kv_head)) * 128ul + ulong(c_ld);
                    kp4 = reinterpret_cast<device const bfloat4*>(k_blk + off);
                    vp4 = reinterpret_cast<device const bfloat4*>(v_blk + off);
                }
                threadgroup bfloat4* kd4 = reinterpret_cast<threadgroup bfloat4*>(sK + r_ld * 128u + c_ld);
                threadgroup bfloat4* vd4 = reinterpret_cast<threadgroup bfloat4*>(sV + r_ld * 128u + c_ld);
                kd4[0] = kp4[0]; kd4[1] = kp4[1]; kd4[2] = kp4[2]; kd4[3] = kp4[3];
                vd4[0] = vp4[0]; vd4[1] = vp4[1]; vd4[2] = vp4[2]; vd4[3] = vp4[3];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = 0u; j < n_step; ++j) {
                float4 kv = float4(reinterpret_cast<threadgroup const bfloat4*>(sK + j * 128u)[lane]);
                float score = simd_sum(dot(qv, kv)) * scale2;
                float m_new = max(m_val, score);
                float al = (l_val > 0.0f) ? exp2(m_val - m_new) : 0.0f;
                float pr = exp2(score - m_new);
                l_val = fma(l_val, al, pr);
                float4 vv = float4(reinterpret_cast<threadgroup const bfloat4*>(sV + j * 128u)[lane]);
                o_acc = fma(float4(pr), vv, o_acc * al);
                m_val = m_new;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (h < p.Hq) {
        uint kv_head = h / G;
        for (uint kp = ks; kp < ke; ++kp) {
            device const bfloat4* kp4;
            device const bfloat4* vp4;
            if (kp < p.anchor_pos) {
                uint slot_k = kp % p.cap;
                ulong off = (ulong(slot_k) * ulong(p.Hkv) + ulong(kv_head)) * 128ul;
                kp4 = reinterpret_cast<device const bfloat4*>(k_cache + off);
                vp4 = reinterpret_cast<device const bfloat4*>(v_cache + off);
            } else {
                uint jb = kp - p.anchor_pos;
                ulong off = (ulong(jb) * ulong(p.Hkv) + ulong(kv_head)) * 128ul;
                kp4 = reinterpret_cast<device const bfloat4*>(k_blk + off);
                vp4 = reinterpret_cast<device const bfloat4*>(v_blk + off);
            }
            float4 kv = float4(kp4[lane]);
            float score = simd_sum(dot(qv, kv)) * scale2;
            float m_new = max(m_val, score);
            float al = (l_val > 0.0f) ? exp2(m_val - m_new) : 0.0f;
            float pr = exp2(score - m_new);
            l_val = fma(l_val, al, pr);
            float4 vv = float4(vp4[lane]);
            o_acc = fma(float4(pr), vv, o_acc * al);
            m_val = m_new;
        }
    }

    if (h < p.Hq) {
        if (p.num_splits == 1u) {
            float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
            ulong q_off = (ulong(t) * ulong(p.Hq) + ulong(h)) * 128ul;
            reinterpret_cast<device bfloat4*>(out + q_off)[lane] = bfloat4(o_acc * inv_l);
        } else {
            ulong pidx = (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.num_splits) + ulong(sp);
            if (lane == 0u) {
                part_ml[pidx] = (l_val > 0.0f) ? float2(m_val, l_val) : float2(-FLT_MAX, 0.0f);
            }
            reinterpret_cast<device float4*>(part_o + pidx * 128ul)[lane] = o_acc;
        }
    }
}

#if __METAL_VERSION__ >= 400
kernel void mg_df2_block_attn_gqa_32x64(
    device const bfloat* q_blk       [[buffer(0)]],
    device const bfloat* k_blk       [[buffer(1)]],
    device const bfloat* v_blk       [[buffer(2)]],
    device const bfloat* k_cache     [[buffer(3)]],
    device const bfloat* v_cache     [[buffer(4)]],
    device bfloat* out               [[buffer(5)]],
    device float2* part_ml           [[buffer(6)]],
    device float* part_o             [[buffer(7)]],
    constant MgDf2AttnGqaParams& p   [[buffer(8)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    constexpr uint HD = 128u;
    constexpr uint MT = 32u;
    constexpr uint BK = 64u;
    uint kv_head = tgid.x;
    uint sp = tgid.z;
    if (kv_head >= p.Hkv || sp >= p.num_splits || p.num_splits == 0u ||
        p.HD != HD || p.Hkv == 0u || p.B == 0u || p.cap == 0u || (p.Hq % p.Hkv) != 0u) return;
    uint G = p.Hq / p.Hkv;
    if (G == 0u || G > MT || (MT % G) != 0u) return;
    uint B_t = MT / G;
    uint q_base = tgid.y * B_t;
    if (q_base >= p.B) return;
    uint nt = min(B_t, p.B - q_base);
    uint valid_rows = nt * G;

    uint min_q_pos = p.anchor_pos + q_base;
    uint c_begin = (min_q_pos + 1u > p.window_size) ? (min_q_pos + 1u - p.window_size) : 0u;
    if (c_begin > p.anchor_pos) c_begin = p.anchor_pos;
    uint k_limit = p.anchor_pos + p.B;
    uint n_kv_tiles = (k_limit > c_begin) ? ((k_limit - c_begin + BK - 1u) / BK) : 0u;
    uint ks = 0u, ke = 0u;
    mg_gqa_compute_kv_split_bounds(c_begin, k_limit, n_kv_tiles, sp, p.num_splits, BK, p.balanced_split, ks, ke);

    if (ks >= ke) {
        if (p.num_splits > 1u) {
            if (tid < valid_rows) {
                uint dt = tid / G;
                uint gh = tid - dt * G;
                uint h = kv_head * G + gh;
                ulong pidx = (ulong(q_base + dt) * ulong(p.Hq) + ulong(h)) * ulong(p.num_splits) + ulong(sp);
                part_ml[pidx] = float2(-FLT_MAX, 0.0f);
            }
        } else {
            uint rr = tid >> 3u;
            uint cc = (tid & 7u) * 16u;
            if (rr < valid_rows) {
                uint dt = rr / G;
                uint gh = rr - dt * G;
                uint h = kv_head * G + gh;
                ulong off = (ulong(q_base + dt) * ulong(p.Hq) + ulong(h)) * 128ul + ulong(cc);
                device bfloat4* d4 = reinterpret_cast<device bfloat4*>(out + off);
                d4[0] = bfloat4(0.0bf); d4[1] = bfloat4(0.0bf); d4[2] = bfloat4(0.0bf); d4[3] = bfloat4(0.0bf);
            }
        }
        return;
    }

    float scale2 = rsqrt(float(HD)) * 1.4426950408889634f;

    threadgroup bfloat sQ[MT * HD];
    threadgroup bfloat sKV[BK * HD];
    threadgroup bfloat sP[MT * BK];
    threadgroup float sM[MT];
    threadgroup float sL[MT];
    threadgroup float sAlpha[MT];

    uint r_load = tid >> 3u;
    uint c_load = (tid & 7u) * 16u;
    threadgroup bfloat4* q_dst4 = reinterpret_cast<threadgroup bfloat4*>(sQ + r_load * HD + c_load);
    if (r_load < valid_rows) {
        uint dt = r_load / G;
        uint gh = r_load - dt * G;
        uint h = kv_head * G + gh;
        ulong q_off = (ulong(q_base + dt) * ulong(p.Hq) + ulong(h)) * 128ul + ulong(c_load);
        device const bfloat4* qp4 = reinterpret_cast<device const bfloat4*>(q_blk + q_off);
        q_dst4[0] = qp4[0]; q_dst4[1] = qp4[1]; q_dst4[2] = qp4[2]; q_dst4[3] = qp4[3];
    } else {
        q_dst4[0] = bfloat4(0.0bf); q_dst4[1] = bfloat4(0.0bf); q_dst4[2] = bfloat4(0.0bf); q_dst4[3] = bfloat4(0.0bf);
    }
    if (tid < MT) {
        sM[tid] = -FLT_MAX;
        sL[tid] = 0.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(sQ, extents<int32_t, 128, 32>());
    auto tK = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(sKV, extents<int32_t, 128, 64>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(sP, extents<int32_t, 64, 32>());
    auto tV = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(sKV, extents<int32_t, 128, 64>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;
    auto cS = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    uint q_row = tid >> 3u;
    uint sub_c = tid & 7u;
    uint j0 = sub_c * 8u;
    uint row_dt = q_row / G;
    uint q_pos = p.anchor_pos + q_base + row_dt;
    uint q_k_start = (q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    if (q_k_start > p.anchor_pos) q_k_start = p.anchor_pos;

    for (uint kp0 = ks; kp0 < ke; kp0 += BK) {
        uint n_kv = min(BK, ke - kp0);
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint rr = r_load + p2 * 32u;
            threadgroup bfloat4* kv_dst4 = reinterpret_cast<threadgroup bfloat4*>(sKV + rr * HD + c_load);
            if (rr < n_kv) {
                uint kp = kp0 + rr;
                device const bfloat4* kp4;
                if (kp < p.anchor_pos) {
                    uint slot_k = kp % p.cap;
                    ulong off = (ulong(slot_k) * ulong(p.Hkv) + ulong(kv_head)) * 128ul + ulong(c_load);
                    kp4 = reinterpret_cast<device const bfloat4*>(k_cache + off);
                } else {
                    uint jb = kp - p.anchor_pos;
                    ulong off = (ulong(jb) * ulong(p.Hkv) + ulong(kv_head)) * 128ul + ulong(c_load);
                    kp4 = reinterpret_cast<device const bfloat4*>(k_blk + off);
                }
                kv_dst4[0] = kp4[0]; kv_dst4[1] = kp4[1]; kv_dst4[2] = kp4[2]; kv_dst4[3] = kp4[3];
            } else {
                kv_dst4[0] = bfloat4(0.0bf); kv_dst4[1] = bfloat4(0.0bf); kv_dst4[2] = bfloat4(0.0bf); kv_dst4[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, cS);
        threadgroup float* sS = reinterpret_cast<threadgroup float*>(sKV);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                sS[uint(idx[1]) * BK + uint(idx[0])] = cS[i] * scale2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_row < valid_rows) {
            float vals[8];
            float m_loc = -FLT_MAX;
            bool full_interior = (n_kv == BK) && (kp0 >= q_k_start);
            if (full_interior) {
                for (uint jj = 0u; jj < 8u; ++jj) {
                    float v = sS[q_row * BK + j0 + jj];
                    vals[jj] = v;
                    m_loc = max(m_loc, v);
                }
            } else {
                for (uint jj = 0u; jj < 8u; ++jj) {
                    uint j = j0 + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp >= q_k_start) {
                        float v = sS[q_row * BK + j];
                        vals[jj] = v;
                        m_loc = max(m_loc, v);
                    } else {
                        vals[jj] = -FLT_MAX;
                    }
                }
            }
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 4u));
            if (m_loc <= -1e30f) {
                for (uint jj = 0u; jj < 8u; ++jj) sP[q_row * BK + j0 + jj] = bfloat(0.0bf);
                if (sub_c == 0u) sAlpha[q_row] = 1.0f;
            } else {
                float m_old = sM[q_row];
                float m_new = max(m_old, m_loc);
                float al = (m_old > -1e30f) ? exp2(m_old - m_new) : 0.0f;
                float l_loc = 0.0f;
                if (full_interior) {
                    for (uint jj = 0u; jj < 8u; ++jj) {
                        float pr = exp2(vals[jj] - m_new);
                        l_loc += pr;
                        sP[q_row * BK + j0 + jj] = bfloat(pr);
                    }
                } else {
                    for (uint jj = 0u; jj < 8u; ++jj) {
                        uint j = j0 + jj;
                        uint kp = kp0 + j;
                        if (j < n_kv && kp >= q_k_start) {
                            float pr = exp2(vals[jj] - m_new);
                            l_loc += pr;
                            sP[q_row * BK + j] = bfloat(pr);
                        } else {
                            sP[q_row * BK + j] = bfloat(0.0bf);
                        }
                    }
                }
                l_loc += simd_shuffle_xor(l_loc, 1u);
                l_loc += simd_shuffle_xor(l_loc, 2u);
                l_loc += simd_shuffle_xor(l_loc, 4u);
                if (sub_c == 0u) {
                    sAlpha[q_row] = al;
                    sM[q_row] = m_new;
                    sL[q_row] = sL[q_row] * al + l_loc;
                }
            }
        } else {
            for (uint jj = 0u; jj < 8u; ++jj) sP[q_row * BK + j0 + jj] = bfloat(0.0bf);
            if (sub_c == 0u) sAlpha[q_row] = 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint rr = r_load + p2 * 32u;
            threadgroup bfloat4* kv_dst4 = reinterpret_cast<threadgroup bfloat4*>(sKV + rr * HD + c_load);
            if (rr < n_kv) {
                uint kp = kp0 + rr;
                device const bfloat4* vp4;
                if (kp < p.anchor_pos) {
                    uint slot_k = kp % p.cap;
                    ulong off = (ulong(slot_k) * ulong(p.Hkv) + ulong(kv_head)) * 128ul + ulong(c_load);
                    vp4 = reinterpret_cast<device const bfloat4*>(v_cache + off);
                } else {
                    uint jb = kp - p.anchor_pos;
                    ulong off = (ulong(jb) * ulong(p.Hkv) + ulong(kv_head)) * 128ul + ulong(c_load);
                    vp4 = reinterpret_cast<device const bfloat4*>(v_blk + off);
                }
                kv_dst4[0] = vp4[0]; kv_dst4[1] = vp4[1]; kv_dst4[2] = vp4[2]; kv_dst4[3] = vp4[3];
            } else {
                kv_dst4[0] = bfloat4(0.0bf); kv_dst4[1] = bfloat4(0.0bf); kv_dst4[2] = bfloat4(0.0bf); kv_dst4[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sAlpha[uint(idx[1])];
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.num_splits > 1u) {
        if (tid < valid_rows) {
            uint dt = tid / G;
            uint gh = tid - dt * G;
            uint h = kv_head * G + gh;
            ulong pidx = (ulong(q_base + dt) * ulong(p.Hq) + ulong(h)) * ulong(p.num_splits) + ulong(sp);
            part_ml[pidx] = (sL[tid] > 0.0f) ? float2(sM[tid], sL[tid]) : float2(-FLT_MAX, 0.0f);
        }
        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint d = uint(idx[0]);
                uint qr = uint(idx[1]);
                if (qr < valid_rows && d < HD) {
                    uint dt = qr / G;
                    uint gh = qr - dt * G;
                    uint h = kv_head * G + gh;
                    ulong pidx = (ulong(q_base + dt) * ulong(p.Hq) + ulong(h)) * ulong(p.num_splits) + ulong(sp);
                    part_o[pidx * 128ul + ulong(d)] = cO[i];
                }
            }
        }
    } else {
        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint d = uint(idx[0]);
                uint qr = uint(idx[1]);
                if (qr < valid_rows && d < HD) {
                    uint dt = qr / G;
                    uint gh = qr - dt * G;
                    uint h = kv_head * G + gh;
                    float inv_l = (sL[qr] > 0.0f) ? (1.0f / sL[qr]) : 0.0f;
                    ulong off = (ulong(q_base + dt) * ulong(p.Hq) + ulong(h)) * 128ul + ulong(d);
                    out[off] = bfloat(cO[i] * inv_l);
                }
            }
        }
    }
}
#endif

#if __METAL_VERSION__ >= 400 && defined(MG_TREE_KERNELS)
#include "tree_ops.metal"
#endif

#if __METAL_VERSION__ >= 400 && defined(MG_TREE_KERNELS)
#if __METAL_VERSION__ >= 400
// Eight-row O/Down only. D=6656, 13312 float4 vectors per split, offset zero.
// Keep the ordered FP32 fold, then materialize BF16 before normalization.
template<uint S>
MG_INL bfloat4 mg_splitk_fold_m8(device const float4* a, uint i) {
    float4 z[S];
    #pragma unroll
    for (uint s=0; s<S; ++s) z[s] = a[s*13312u+i];
    float4 sum = float4(0.0f);
    #pragma unroll
    for (uint s=0; s<S; ++s) sum += z[s];
    return bfloat4(sum);
}

kernel void mg_splitk_reduce4_m8(device const float4* a [[buffer(0)]],
                         device bfloat4* out [[buffer(1)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid < 13312u) out[gid] = mg_splitk_fold_m8<4u>(a,gid);
}

kernel void mg_splitk_reduce8_m8(device const float4* a [[buffer(0)]],
                         device bfloat4* out [[buffer(1)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid < 13312u) out[gid] = mg_splitk_fold_m8<8u>(a,gid);
}

// Same bindings as the existing materialized split-K epilogue. The caller
// enables both RMS passes and leaves tap copying to the ordinary loop.
[[max_total_threads_per_threadgroup(256)]]
kernel void mg_post_norm_preload_m8(
    device const float4* partial      [[buffer(0)]],
    device const bfloat4* sub_out     [[buffer(1)]],
    device const bfloat4* post_w      [[buffer(2)]],
    device bfloat4* residual          [[buffer(3)]],
    device const bfloat4* next_w      [[buffer(4)]],
    device bfloat4* next_norm_out     [[buffer(5)]],
    device bfloat4* tap_out           [[buffer(6)]],
    constant MgSplitKPostNormParams& p [[buffer(7)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    if (tgid >= 8u) return;
    constexpr bool preload = true;
    const uint base = tgid * 1664u;
    bfloat4 reg_v[7], reg_r[7], reg_w[7];
    float ss1 = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 7u; ++k) {
        const uint i = tid + k * 256u;
        if (i < 1664u) {
            bfloat4 sb = sub_out[base+i];
            reg_v[k] = sb;
            float4 sf = float4(sb);
            ss1 += dot(sf, sf);
            if (preload) {
                reg_r[k] = residual[base+i];
                reg_w[k] = post_w[i];
            }
        }
    }
    threadgroup float smem1[32];
    threadgroup float smem2[32];
    float total_ss1 = mg_tg_sum_1bar_noreuse(ss1, smem1, sg_id, lane, 8u);
    float inv_rms1 = rsqrt(total_ss1 / float(p.D) + p.post_eps);
    float ss2 = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 7u; ++k) {
        const uint i = tid + k * 256u;
        if (i < 1664u) {
            float4 sv = float4(reg_v[k]);
            float4 pw = (preload ? float4(reg_w[k]) : float4(post_w[i])) + 1.0f;
            float4 rv = (preload ? float4(reg_r[k]) : float4(residual[base+i]));
            bfloat4 updated = bfloat4(rv + sv * inv_rms1 * pw);
            residual[base+i] = updated;
            if (p.has_tap != 0u) tap_out[base+i] = updated;
            reg_v[k] = updated;
            if (p.do_pre_norm != 0u) {
                float4 uf = float4(updated);
                ss2 += dot(uf, uf);
            }
        }
    }
    if (p.do_pre_norm == 0u) return;
    float total_ss2 = mg_tg_sum_1bar_noreuse(ss2, smem2, sg_id, lane, 8u);
    float inv_rms2 = rsqrt(total_ss2 / float(p.D) + p.next_eps);
    float bias = (p.next_centered != 0u) ? 1.0f : 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 7u; ++k) {
        const uint i = tid + k * 256u;
        if (i < 1664u) {
            float4 uf = float4(reg_v[k]);
            float4 nw = float4(next_w[i]) + bias;
            next_norm_out[base+i] = bfloat4(uf * inv_rms2 * nw);
        }
    }
}

// Eight-row target verification. Each SIMD group owns eight adjacent columns.
// Tile and split boundaries are fixed, including the original FP32 partial order.
template<uint K, uint Splits>
MG_INL void mg_int4_project_m8(
    device const bfloat* x, device const uchar* packed, device const uchar* scales,
    device float* dst, threadgroup bfloat* scratch,
    uint n, uint n0, uint part, uint tid, uint sg)
{
    const uint begin = part * (K / Splits);
    const uint end = begin + K / Splits;
    const uint row = n0 + (tid >> 2u);
    const uint col = (tid & 3u) * 16u;
    const uint out = n0 + sg * 8u;
    const uint xr = tid >> 4u, xc = (tid & 15u) * 4u;
    device const half2* so = reinterpret_cast<device const half2*>(scales);
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float bias = 0.0f, sc24 = 0.0f;
    // Each SIMD group rewrites only its own W rows. X alternates between
    // two planes. The group-wide barrier of step k+1 completes all reads of
    // X[k] before any group can overwrite that plane in step k+2.
    for (uint k = begin; k < end; k += 64u) {
        // A split can begin within a group of 256 quantized inputs.
        if (k == begin || (k & 255u) == 0u) {
            float2 v = float2(so[row * (K >> 8u) + (k >> 8u)]);
            bias = v.y * v.x;
            sc24 = v.x * 16777216.0f;
        }
        const uint plane = (k >> 6u) & 1u;
        threadgroup bfloat* xt = scratch + plane * 8u * 72u;
        threadgroup bfloat* wt = scratch + 16u * 72u;
        auto dw = reinterpret_cast<threadgroup bfloat4*>(wt + (tid >> 2u) * 72u + col);
        *reinterpret_cast<threadgroup bfloat4*>(xt + xr * 72u + xc) =
            *reinterpret_cast<device const bfloat4*>(x + xr * K + k + xc);
        uint2 w = reinterpret_cast<device const uint2*>(packed)[row * (K / 16u) + (k + col) / 16u];
        float4 f0, f1, f2, f3;
        mg_unpack16_int4_subnorm_fma(w.x, w.y, sc24, bias, f0, f1, f2, f3);
        dw[0] = bfloat4(f0); dw[1] = bfloat4(f1); dw[2] = bfloat4(f2); dw[3] = bfloat4(f3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0; j < 64u; j += 8u) {
            simdgroup_matrix<bfloat, 8, 8> a, b;
            simdgroup_load(a, xt + j, 72u);
            simdgroup_load(b, wt + sg * 8u * 72u + j, 72u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, dst + out, n);
}

template<uint K, uint Splits>
MG_INL void mg_int4_linear_m8(
    device const bfloat* x, device const uchar* w, device const uchar* sc, device float* dst,
    constant MgSg8LinearParams& p, uint3 id, uint tid, uint sg, threadgroup bfloat* scratch)
{
    mg_int4_project_m8<K, Splits>(x, w, sc, dst + id.z * p.split_stride,
                                     scratch, 6656u, id.x * 32u, id.z, tid, sg);
}

kernel void mg_int4_down_m8(
    device const bfloat* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* sc [[buffer(2)]], device float* dst [[buffer(4)]],
    constant MgSg8LinearParams& p [[buffer(5)]], uint3 id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint tid = sg * 32u + lane;
    threadgroup bfloat4 storage[48 * 72 / 4];
    threadgroup bfloat* scratch = reinterpret_cast<threadgroup bfloat*>(storage);
    mg_int4_linear_m8<19968u, 8u>(x, w, sc, dst, p, id, tid, sg, scratch);
}

kernel void mg_int4_o_m8(
    device const bfloat* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* sc [[buffer(2)]], device float* dst [[buffer(4)]],
    constant MgSg8LinearParams& p [[buffer(5)]], uint3 id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint tid = sg * 32u + lane;
    threadgroup bfloat4 storage[48 * 72 / 4];
    threadgroup bfloat* scratch = reinterpret_cast<threadgroup bfloat*>(storage);
    mg_int4_linear_m8<4096u, 4u>(x, w, sc, dst, p, id, tid, sg, scratch);
}

kernel void mg_int4_qkvg_m8(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]], device const uchar* sq [[buffer(2)]],
    device const uchar* wk [[buffer(3)]], device const uchar* sk [[buffer(4)]],
    device const uchar* wv [[buffer(5)]], device const uchar* sv [[buffer(6)]],
    device const uchar* wg [[buffer(7)]], device const uchar* sgates [[buffer(8)]],
    device float* dst [[buffer(13)]], constant MgSg8QkvgParams& p [[buffer(14)]],
    uint3 id [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint tid = sg * 32u + lane;
    threadgroup bfloat4 storage[48 * 72 / 4];
    threadgroup bfloat* scratch = reinterpret_cast<threadgroup bfloat*>(storage);
    device const uchar *w, *sc;
    uint n, tile, base;
    if (id.x < 128u) {
        w = wq; sc = sq; n = 4096u; tile = id.x; base = p.off_q;
    } else if (id.x < 136u) {
        w = wk; sc = sk; n = 256u; tile = id.x - 128u; base = p.off_k;
    } else if (id.x < 144u) {
        w = wv; sc = sv; n = 256u; tile = id.x - 136u; base = p.off_v;
    } else {
        w = wg; sc = sgates; n = 4096u; tile = id.x - 144u; base = p.off_g;
    }
    mg_int4_project_m8<6656u, 4u>(x, w, sc, dst + base + id.z * 8u * n,
                                  scratch, n, tile * 32u, id.z, tid, sg);
}
#endif

// The same 8 x 32 two-plane tile as the ordinary SG8 Gate/Up. The four
// SIMD groups share X, and each one owns eight columns of both projections.
kernel void mg_int4_gate_up_m8(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wg [[buffer(1)]], device const uchar* sgates [[buffer(2)]],
    device const uchar* wu [[buffer(3)]], device const uchar* su [[buffer(4)]],
    device bfloat* y [[buffer(5)]], constant MgNvfp4GateUpParams& p [[buffer(6)]],
    uint3 id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint K = 6656u, N = 19968u, Pitch = 68u, Plane = 8u * Pitch;
    if (p.M != 8u || p.K != K || p.inter != N || id.x >= N / 32u || id.y || id.z) return;
    threadgroup bfloat4 storage[9u * Plane / 4u];
    threadgroup bfloat* sx = reinterpret_cast<threadgroup bfloat*>(storage);
    threadgroup bfloat* g = sx + (1u + sg) * Plane;
    threadgroup bfloat* u = g + 4u * Plane;
    const uint tid = sg * 32u + lane, xr = tid >> 4u, xc = (tid & 15u) * 4u;
    const uint first = id.x * 32u + sg * 8u, wr = lane >> 2u;
    const uint row = first + wr, seg = lane & 3u;
    auto dg = reinterpret_cast<threadgroup bfloat4*>(g + wr * Pitch + seg * 16u);
    auto du = reinterpret_cast<threadgroup bfloat4*>(u + wr * Pitch + seg * 16u);
    auto pg = reinterpret_cast<device const uint2*>(wg) + row * (K / 16u) + seg;
    auto pu = reinterpret_cast<device const uint2*>(wu) + row * (K / 16u) + seg;
    auto meta_g = reinterpret_cast<device const half2*>(sgates) + row * (K / 256u);
    auto meta_u = reinterpret_cast<device const half2*>(su) + row * (K / 256u);
    auto ag = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    auto au = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float sg24 = 0.0f, bg = 0.0f, su24 = 0.0f, bu = 0.0f;
    for (uint k = 0; k < K; k += 64u) {
        if ((k & 255u) == 0u) {
            float2 a = float2(meta_g[k >> 8u]), b = float2(meta_u[k >> 8u]);
            bg = a.y * a.x; sg24 = a.x * 16777216.0f;
            bu = b.y * b.x; su24 = b.x * 16777216.0f;
        }
        *reinterpret_cast<threadgroup bfloat4*>(sx + xr * Pitch + xc) =
            *reinterpret_cast<device const bfloat4*>(x + xr * K + k + xc);
        const uint2 gv = pg[k >> 4u], uv = pu[k >> 4u];
        float4 f0, f1, f2, f3;
        mg_unpack16_int4_subnorm_fma(gv.x, gv.y, sg24, bg, f0, f1, f2, f3);
        dg[0] = bfloat4(f0); dg[1] = bfloat4(f1); dg[2] = bfloat4(f2); dg[3] = bfloat4(f3);
        mg_unpack16_int4_subnorm_fma(uv.x, uv.y, su24, bu, f0, f1, f2, f3);
        du[0] = bfloat4(f0); du[1] = bfloat4(f1); du[2] = bfloat4(f2); du[3] = bfloat4(f3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0; j < 64u; j += 8u) {
            simdgroup_matrix<bfloat, 8, 8> a, b, c;
            simdgroup_load(a, sx + j, Pitch);
            simdgroup_load(b, g + j, Pitch, ulong2(0), true);
            simdgroup_multiply_accumulate(ag, a, b, ag);
            simdgroup_load(c, u + j, Pitch, ulong2(0), true);
            simdgroup_multiply_accumulate(au, a, c, au);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The last barrier ends all weight loads. Reuse this group's own
    // storage for two FP32 tiles and round only after applying SwiGLU.
    threadgroup float* fg = reinterpret_cast<threadgroup float*>(g);
    threadgroup float* fu = reinterpret_cast<threadgroup float*>(u);
    simdgroup_store(ag, fg, 8u);
    simdgroup_store(au, fu, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) {
        const uint pos = lane + 32u * i;
        const float gate = fg[pos], up = fu[pos];
        y[(pos >> 3u) * N + first + (pos & 7u)] = bfloat((gate / (1.0f + exp(-gate))) * up);
    }
}
#endif
