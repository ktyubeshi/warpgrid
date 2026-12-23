// Compile this source alone for the combined offline INT4 library.
// All entry points below use 128 threads and the stock GEMV buffer order.
#include "mg_exact_heads.metal"

namespace {
// Expand the rows statically so each weight pair feeds all of them.
// Split changes only the lifetime of decoded weights. Each result still
// accumulates the same left-associated sum of four dot4s per 16 K.
template<bool Split, uint... Row>
inline __attribute__((always_inline)) void wide_step(
    device const uint4* x, thread const uint* offset,
    uint2 g, uint2 u, float2 gs, float2 us,
    thread array<float2, sizeof...(Row)>& sum, integer_sequence<uint, Row...>)
{
    if (Split) {
        const auto lo = unpack_pair(g.x, u.x, gs, us);
        const float2 partial[] = { dot8<true>(x[offset[Row]], lo, float2(0))... };
        const auto hi = unpack_pair(g.y, u.y, gs, us);
        sum = { (sum[Row] + dot8<false>(x[offset[Row] + 1u], hi, partial[Row]))... };
    } else {
        const auto a = mg_exact_unpack16(g, gs);
        const auto b = mg_exact_unpack16(u, us);
        sum = { (sum[Row] + mg_exact_dot16<2>(x + offset[Row], a, b))... };
    }
}

template<bool Split, uint... Row>
inline __attribute__((always_inline)) array<float2, sizeof...(Row)> wide_pair(
    device const bfloat* x, uint M, uint K, uint m, uint lane,
    device const uint4* wg, device const half2* sg, uint ng,
    device const uint4* wu, device const half2* su, uint nu,
    integer_sequence<uint, Row...> rows)
{
    const uint stride = K >> 3u;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x) + m*stride;
    const uint offset[] = { (m + Row < M ? Row*stride : 0u)... };
    const uint blocks = K >> 5u;
    const ulong base_g = ulong(ng) * blocks, base_u = ulong(nu) * blocks;
    array<float2, sizeof...(Row)> sum = {};
    for (uint pr = lane; pr < blocks; pr += 32u) {
        const ulong bg = base_g + pr, bu = base_u + pr;
        const uint4 g = wg[bg], u = wu[bu];
        const float2 gs = float2(sg[bg >> 3u]), us = float2(su[bu >> 3u]);
        device const uint4* in = x8 + 4u*pr;
        wide_step<Split>(in, offset, g.xy, u.xy, gs, us, sum, rows);
        wide_step<Split>(in + 2u, offset, g.zw, u.zw, gs, us, sum, rows);
    }
    return sum;
}

template<>
inline __attribute__((always_inline)) array<float2, 4> project_channels<4>(
    device const bfloat* x, device const uint4* w, device const half2* sc,
    uint M, uint N, uint K, uint m, uint n, uint lane)
{
    return wide_pair<true>(x, M, K, m, lane, w, sc, n, w, sc, min(n + 1u, N - 1u),
                           make_integer_sequence<uint, 4>{});
}
} // namespace

// Gate + Up + SwiGLU. Dispatch (ceil(inter/4), ceil(M/Rows), 1).
template<uint Rows, bool Split>
kernel void mg_exact_wide_gate(
    device const bfloat* x          [[buffer(0)]],
    device const uint4* wg          [[buffer(1)]],
    device const half2* sg          [[buffer(2)]],
    device const uint4* wu          [[buffer(3)]],
    device const half2* su          [[buffer(4)]],
    device bfloat* out              [[buffer(5)]],
    constant MgNvfp4GateUpParams& p [[buffer(6)]],
    uint2 group                     [[threadgroup_position_in_grid]],
    uint simd                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    const uint n = group.x * 4u + simd;
    const uint m = group.y * Rows;
    if (n >= p.inter || m >= p.M || (p.K & 255u)) return;
    const uint dst = m*p.inter + n;
    // A short final tile can use two rows. In particular M=8 with
    // three-row tiles performs 3+3+2 rows of work.
    if (m + 2u >= p.M) {
        const auto tail = wide_pair<Split>(x, p.M, p.K, m, lane, wg, sg, n, wu, su, n,
                                          make_integer_sequence<uint, 2>{});
        swiglu(out, p, dst, lane, tail[0]);
        if (m + 1u < p.M) swiglu(out, p, dst + p.inter, lane, tail[1]);
        return;
    }
    const auto sum = wide_pair<Split>(x, p.M, p.K, m, lane, wg, sg, n, wu, su, n,
                                     make_integer_sequence<uint, Rows>{});
    swiglu(out, p, dst, lane, sum[0]);
    swiglu(out, p, dst + p.inter, lane, sum[1]);
    swiglu(out, p, dst + 2u*p.inter, lane, sum[2]);
    if (Rows == 4u && m + 3u < p.M)
        swiglu(out, p, dst + 3u*p.inter, lane, sum[Rows - 1u]);
}

#define MG_WIDE_GATE(rows, split, name)                                      \
    template [[host_name(name)]] kernel void mg_exact_wide_gate<rows, split>( \
        device const bfloat*, device const uint4*, device const half2*,       \
        device const uint4*, device const half2*, device bfloat*,             \
        constant MgNvfp4GateUpParams&, uint2, uint, uint)

MG_WIDE_GATE(4, true, "mg_exact_int4_gu_m4x8");
MG_WIDE_GATE(4, false, "mg_exact_int4_gu_m4x16");
MG_WIDE_GATE(3, true, "mg_exact_int4_gu_m3x8");

// Linear. Dispatch (ceil(N/8), ceil(M/4), 1).
kernel void mg_exact_int4_m4n2x8(
    device const bfloat* x        [[buffer(0)]],
    device const uint4* w         [[buffer(1)]],
    device const half2* sc        [[buffer(2)]],
    device bfloat* y              [[buffer(3)]],
    constant MgNvfp4GemvParams& p [[buffer(4)]],
    uint2 group                   [[threadgroup_position_in_grid]],
    uint simd                     [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    const uint m = group.y * 4u;
    const uint n = group.x * 8u + simd * 2u;
    if (m >= p.M || n >= p.N || (p.K & 255u)) return;
    const auto sum = project_channels<4>(x, w, sc, p.M, p.N, p.K, m, n, lane);
    mg_exact_store<2>(y, p, m, n, lane, sum[0]);
    mg_exact_store<2>(y, p, m + 1u, n, lane, sum[1]);
    mg_exact_store<2>(y, p, m + 2u, n, lane, sum[2]);
    mg_exact_store<2>(y, p, m + 3u, n, lane, sum[3]);
}

MG_INT4_QKVG(4, "mg_exact_int4_qkvg_m4n2x8");
MG_INT4_LM(4, "mg_exact_int4_lm_m4n2x8");
