// Shared QKVG and LM layouts. Include after project_pair_tile<Rows>.
// Each entry takes the stock buffer order and uses 128 threads per group.
#pragma once

struct MgInt4QkvgParams {
    uint M, K, Nq, Nk, Nv, Ng;
    float gsq, gsk, gsv, gsg;
};

struct MgInt4LmHeadParams {
    uint M, V, K;
    float gscale, out_mult, softcap;
};

namespace {
// Use fixed indices for all stores. A loop with a runtime tail check
// leaves a private array in AIR, even with an unroll pragma. Unused
// rows disappear at compile time. The tools specialize Rows=4.
template<uint Rows>
inline __attribute__((always_inline)) array<float2, 4> project_channels(
    device const bfloat* x, device const uint4* w, device const half2* sc,
    uint M, uint N, uint K, uint m, uint n, uint lane)
{
    const auto sum = project_pair_tile<Rows>(x, w, sc, M, N, K, m, n, lane);
    return {sum.a, sum.b, sum.c, float2(0)};
}

inline void store_projection(device bfloat* y, uint N, uint m, uint n,
                             uint lane, float gscale, float2 sum) {
    const float a = simd_sum(sum.x) * gscale;
    const float b = simd_sum(sum.y) * gscale;
    if (lane == 0u) {
        const ulong dst = ulong(m) * N + n;
        y[dst] = bfloat(a);
        if (n + 1u < N) y[dst + 1u] = bfloat(b);
    }
}

inline void store_logits(device float* logits, constant MgInt4LmHeadParams& p,
                         uint m, uint n, uint lane, float inv_sc, float2 sum) {
    // Match mg_nvfp4_lm_head_softcap_t1 through the final FP32 store.
    const float a = simd_sum(sum.x) * p.gscale;
    const float b = simd_sum(sum.y) * p.gscale;
    if (lane == 0u) {
        const ulong dst = ulong(m) * p.V + n;
        logits[dst] = p.softcap > 0.0f ? p.softcap * tanh(a * inv_sc) : a * inv_sc;
        if (n + 1u < p.V)
            logits[dst + 1u] = p.softcap > 0.0f ? p.softcap * tanh(b * inv_sc) : b * inv_sc;
    }
}
} // namespace

// Stock QKVG GEMV buffers. Use 128 threads and
// (ceil(Nq/8)+ceil(Nk/8)+ceil(Nv/8)+ceil(Ng/8), ceil(M/Rows), 1) groups.
// Each projection starts a new group, including after an odd-width tail.
template<uint Rows>
kernel void mg_exact_int4_qkvg(
    device const bfloat* x         [[buffer(0)]],
    device const uint4* wq         [[buffer(1)]],
    device const half2* sq         [[buffer(2)]],
    device bfloat* yq              [[buffer(3)]],
    device const uint4* wk         [[buffer(4)]],
    device const half2* sk         [[buffer(5)]],
    device bfloat* yk              [[buffer(6)]],
    device const uint4* wv         [[buffer(7)]],
    device const half2* sv         [[buffer(8)]],
    device bfloat* yv              [[buffer(9)]],
    device const uint4* wg         [[buffer(10)]],
    device const half2* sg         [[buffer(11)]],
    device bfloat* yg              [[buffer(12)]],
    constant MgInt4QkvgParams& p   [[buffer(13)]],
    uint2 group                    [[threadgroup_position_in_grid]],
    uint simd                      [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    const uint m = group.y * Rows;
    if (m >= p.M || (p.K & 255u)) return;
    const uint start_k = (p.Nq + 7u) >> 3u;
    const uint start_v = start_k + ((p.Nk + 7u) >> 3u);
    const uint start_g = start_v + ((p.Nv + 7u) >> 3u);
    device const uint4* w;
    device const half2* sc;
    device bfloat* y;
    uint N, tile;
    float scale;
    if (group.x < start_k) {
        w = wq; sc = sq; y = yq; N = p.Nq; scale = p.gsq; tile = group.x;
    } else if (group.x < start_v) {
        w = wk; sc = sk; y = yk; N = p.Nk; scale = p.gsk; tile = group.x - start_k;
    } else if (group.x < start_g) {
        w = wv; sc = sv; y = yv; N = p.Nv; scale = p.gsv; tile = group.x - start_v;
    } else {
        w = wg; sc = sg; y = yg; N = p.Ng; scale = p.gsg; tile = group.x - start_g;
    }
    const uint n = tile * 8u + simd * 2u;
    if (n >= N) return;

    const auto sum = project_channels<Rows>(x, w, sc, p.M, N, p.K, m, n, lane);
    store_projection(y, N, m, n, lane, scale, sum[0]);
    if (m + 1u < p.M) store_projection(y, N, m + 1u, n, lane, scale, sum[1]);
    if (Rows >= 3u && m + 2u < p.M) store_projection(y, N, m + 2u, n, lane, scale, sum[2]);
    if (Rows >= 4u && m + 3u < p.M) store_projection(y, N, m + 3u, n, lane, scale, sum[3]);
}

// Stock softcap GEMV buffers. Use 128 threads and
// (ceil(V/8), ceil(M/Rows), 1) groups. The output is FP32 logits[M,V].
template<uint Rows>
kernel void mg_exact_int4_lm(
    device const bfloat* x         [[buffer(0)]],
    device const uint4* w          [[buffer(1)]],
    device const half2* sc         [[buffer(2)]],
    device float* logits           [[buffer(3)]],
    constant MgInt4LmHeadParams& p [[buffer(4)]],
    uint2 group                    [[threadgroup_position_in_grid]],
    uint simd                      [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    const uint m = group.y * Rows;
    const uint n = group.x * 8u + simd * 2u;
    if (m >= p.M || n >= p.V || (p.K & 255u)) return;

    const auto sum = project_channels<Rows>(x, w, sc, p.M, p.V, p.K, m, n, lane);
    const float inv_sc = p.softcap > 0.0f ? p.out_mult / p.softcap : p.out_mult;
    store_logits(logits, p, m, n, lane, inv_sc, sum[0]);
    if (m + 1u < p.M) store_logits(logits, p, m + 1u, n, lane, inv_sc, sum[1]);
    if (Rows >= 3u && m + 2u < p.M) store_logits(logits, p, m + 2u, n, lane, inv_sc, sum[2]);
    if (Rows >= 4u && m + 3u < p.M) store_logits(logits, p, m + 3u, n, lane, inv_sc, sum[3]);
}

#define MG_INT4_QKVG(rows, name)                                           \
    template [[host_name(name)]] kernel void mg_exact_int4_qkvg<rows>(     \
        device const bfloat*,                                              \
        device const uint4*, device const half2*, device bfloat*,          \
        device const uint4*, device const half2*, device bfloat*,          \
        device const uint4*, device const half2*, device bfloat*,          \
        device const uint4*, device const half2*, device bfloat*,          \
        constant MgInt4QkvgParams&, uint2, uint, uint)

#define MG_INT4_LM(rows, name)                                             \
    template [[host_name(name)]] kernel void mg_exact_int4_lm<rows>(       \
        device const bfloat*, device const uint4*, device const half2*,    \
        device float*, constant MgInt4LmHeadParams&, uint2, uint, uint)
