// Muse Glimmer three-row INT4 projection. Match the M3 Ultra subnormal unpack
// and one-row GEMV reduction order. Compile with -O2 -fno-fast-math.
// X and W are 16-byte aligned and K is a multiple of 256.
#include <metal_stdlib>
using namespace metal;

struct MgInt4GemvParams {
    uint M, N, K;
    float gscale;
};

// Each half2 holds nibbles i and i+4, multiplied by 2^-24 by the
// reinterpretation. Match the m3_ultra packed subnormal path in GEMV.
inline void mg_exact_unpack8(uint q, float scale24, float bias,
                             thread float4& lo, thread float4& hi) {
    const uint mask = 0x000f000fu;
    const float2 a = float2(as_type<half2>(q & mask));
    const float2 b = float2(as_type<half2>((q >> 4u) & mask));
    const float2 c = float2(as_type<half2>((q >> 8u) & mask));
    const float2 d = float2(as_type<half2>((q >> 12u) & mask));
    lo = fma(float4(a.x, b.x, c.x, d.x), float4(scale24), float4(bias));
    hi = fma(float4(a.y, b.y, c.y, d.y), float4(scale24), float4(bias));
}

template<uint Cols>
inline void mg_exact_store(device bfloat* y, constant MgInt4GemvParams& p,
                           uint m, uint n, uint lane, float2 sum) {
    const float a = simd_sum(sum.x) * p.gscale;
    const float b = Cols == 2 ? simd_sum(sum.y) * p.gscale : 0.0f;
    if (lane == 0u && m < p.M) {
        y[ulong(m) * p.N + n] = bfloat(a);
        if (Cols == 2 && n + 1u < p.N)
            y[ulong(m) * p.N + n + 1u] = bfloat(b);
    }
}

// The standalone linear controls use only the unpack and store helpers.
#ifndef MG_INT4_BASE_ONLY
namespace {
struct MgInt4Pair8 {
    float4 ga, gb, ua, ub;
};

inline MgInt4Pair8 unpack_pair(uint wg, uint wu, float2 sg, float2 su) {
    MgInt4Pair8 f;
    mg_exact_unpack8(wg, sg.x * 16777216.0f, sg.y * sg.x, f.ga, f.gb);
    mg_exact_unpack8(wu, su.x * 16777216.0f, su.y * su.x, f.ua, f.ub);
    return f;
}

// Each component tracks one output channel. Retain GEMV's left-to-right
// addition order across all four dot4 results for each channel.
template<bool First>
inline float2 dot8(uint4 x, thread const MgInt4Pair8& f, float2 partial) {
    const float4 a = float4(as_type<bfloat4>(x.xy));
    const float4 b = float4(as_type<bfloat4>(x.zw));
    const float2 va = float2(dot(f.ga, a), dot(f.ua, a));
    const float2 vb = float2(dot(f.gb, b), dot(f.ub, b));
    return First ? va + vb : (partial + va) + vb;
}

struct ThreeRows {
    float2 a, b, c;
};

template<bool Split>
inline __attribute__((always_inline)) ThreeRows pair16(
    device const uint4* x, uint2 offsets, uint2 wg, uint2 wu, float2 sg, float2 su);

template<>
inline __attribute__((always_inline)) ThreeRows pair16<true>(
    device const uint4* x, uint2 offsets, uint2 wg, uint2 wu, float2 sg, float2 su)
{
    // Keep eight decoded weights per channel live across all three rows.
    const auto lo = unpack_pair(wg.x, wu.x, sg, su);
    const float2 a = dot8<true>(x[0], lo, float2(0));
    const float2 b = dot8<true>(x[offsets.x], lo, float2(0));
    const float2 c = dot8<true>(x[offsets.y], lo, float2(0));
    const auto hi = unpack_pair(wg.y, wu.y, sg, su);
    return {dot8<false>(x[1], hi, a),
            dot8<false>(x[offsets.x + 1u], hi, b),
            dot8<false>(x[offsets.y + 1u], hi, c)};
}

// Project the same inputs against two independent weight rows. The offsets
// count uint4 vectors from the first activation row. Each lane handles 32
// K elements at a time and updates each accumulator twice per iteration.
template<bool Split>
inline __attribute__((always_inline)) ThreeRows project_pair(
    device const uint4* x8, uint2 offsets, uint blocks, uint lane,
    device const uint4* wg, device const half2* sg, uint ng,
    device const uint4* wu, device const half2* su, uint nu)
{
    const ulong base_g = ulong(ng) * blocks, base_u = ulong(nu) * blocks;
    ThreeRows sum = {};
    for (uint pr = lane; pr < blocks; pr += 32u) {
        const ulong bg = base_g + pr, bu = base_u + pr;
        const uint4 g = wg[bg], u = wu[bu];
        const float2 gs = float2(sg[bg >> 3u]), us = float2(su[bu >> 3u]);
        device const uint4* in = x8 + 4u*pr;
        const auto lo = pair16<Split>(in, offsets, g.xy, u.xy, gs, us);
        sum.a += lo.a;
        sum.b += lo.b;
        sum.c += lo.c;
        const auto hi = pair16<Split>(in + 2u, offsets, g.zw, u.zw, gs, us);
        sum.a += hi.a;
        sum.b += hi.b;
        sum.c += hi.c;
    }
    return sum;
}

// The two-row control uses full 16-weight segments. The three-row path
// decodes eight at a time. Both duplicate a valid row or column on a tail.
template<uint Rows>
inline __attribute__((always_inline)) ThreeRows project_pair_tile(
    device const bfloat* x, device const uint4* w, device const half2* sc,
    uint M, uint N, uint K, uint m, uint n, uint lane)
{
    static_assert(Rows == 2u || Rows == 3u, "Unsupported row tile");
    const uint stride = K >> 3u;
    const uint2 offsets(m + 1u < M ? stride : 0u,
                        Rows == 3u && m + 2u < M ? 2u*stride : 0u);
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x) + m*stride;
    return project_pair<Rows == 3u>(x8, offsets, K >> 5u, lane,
                                    w, sc, n, w, sc, min(n + 1u, N - 1u));
}
} // namespace

// The target down projection uses M=3, N=6656, K=19968. The standalone
// check also covers partial tiles. Use (ceil(N/8), ceil(M/3), 1) groups
// of 128 threads, with BF16 X and Y and row-major INT4 weights.
kernel void mg_exact_int4_m3n2x8(
    device const bfloat* x        [[buffer(0)]],
    device const uint4* w         [[buffer(1)]],
    device const half2* sc        [[buffer(2)]],
    device bfloat* y              [[buffer(3)]],
    constant MgInt4GemvParams& p  [[buffer(4)]],
    uint2 group                   [[threadgroup_position_in_grid]],
    uint simd                     [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    const uint n = (group.x * 4u + simd) * 2u;
    const uint m = group.y * 3u;
    if (n >= p.N || m >= p.M || (p.K & 255u)) return;
    const auto sum = project_pair_tile<3>(x, w, sc, p.M, p.N, p.K, m, n, lane);
    mg_exact_store<2>(y, p, m, n, lane, sum.a);
    mg_exact_store<2>(y, p, m + 1u, n, lane, sum.b);
    mg_exact_store<2>(y, p, m + 2u, n, lane, sum.c);
}

#if defined(MG_ORDERED_HEADS) && MG_ORDERED_HEADS
// Exact verification tile only. Each SIMD group owns one pair of output
// columns. No partial M tile, odd-column tail, or duplicated row loads.
kernel void mg_exact_int4_m3n2_1sg(
    device const bfloat* x        [[buffer(0)]],
    device const uint4* w         [[buffer(1)]],
    device const half2* sc        [[buffer(2)]],
    device bfloat* y              [[buffer(3)]],
    constant MgInt4GemvParams& p  [[buffer(4)]],
    uint group                    [[threadgroup_position_in_grid]],
    uint simd                     [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint threads                  [[threads_per_threadgroup]])
{
    const uint n = (group * (threads >> 5u) + simd) * 2u;
    const uint k = p.K;
    if (p.M != 3u || !k || (k & 255u) || (p.N & 1u) || n >= p.N) return;
    const uint stride = k >> 3u;
    const auto sum = project_pair<true>(reinterpret_cast<device const uint4*>(x),
        uint2(stride, stride*2u), k >> 5u, lane, w, sc, n, w, sc, n + 1u);
    mg_exact_store<2>(y, p, 0, n, lane, sum.a);
    mg_exact_store<2>(y, p, 1, n, lane, sum.b);
    mg_exact_store<2>(y, p, 2, n, lane, sum.c);
}

#include "int4_heads.h"
MG_INT4_QKVG(3, "mg_exact_int4_qkvg_m3n2x8");
MG_INT4_LM(3, "mg_exact_int4_lm_m3n2x8");
#endif
#endif // !MG_INT4_BASE_ONLY
