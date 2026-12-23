// Standalone Muse Glimmer INT4 verification experiment. Compile with
// -O2 -fno-fast-math, matching the embedded one-token GEMV.
#include <metal_stdlib>
using namespace metal;

struct MgNvfp4GemvParams {
    uint M, N, K;
    float gscale;
};

struct MgExactWeights16 {
    float4 a, b, c, d;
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

inline MgExactWeights16 mg_exact_unpack16(uint2 q, float2 so) {
    const float scale24 = so.x * 16777216.0f;
    const float bias = so.y * so.x;
    MgExactWeights16 f;
    mg_exact_unpack8(q.x, scale24, bias, f.a, f.b);
    mg_exact_unpack8(q.y, scale24, bias, f.c, f.d);
    return f;
}

// Two aligned vector reads cover 16 BF16 activations. Widen once and
// reuse across both output channels in the two-column variants.
template<uint Cols>
inline float2 mg_exact_dot16(device const uint4* x8,
                             thread const MgExactWeights16& f,
                             thread const MgExactWeights16& g) {
    const uint4 ab = x8[0], cd = x8[1];
    const float4 a = float4(as_type<bfloat4>(ab.xy));
    const float4 b = float4(as_type<bfloat4>(ab.zw));
    const float4 c = float4(as_type<bfloat4>(cd.xy));
    const float4 d = float4(as_type<bfloat4>(cd.zw));
    float2 v;
    v.x = dot(f.a, a) + dot(f.b, b) + dot(f.c, c) + dot(f.d, d);
    v.y = Cols == 2 ? dot(g.a, a) + dot(g.b, b) + dot(g.c, c) + dot(g.d, d) : 0.0f;
    return v;
}

template<uint Cols>
inline void mg_exact_store(device bfloat* y, constant MgNvfp4GemvParams& p,
                           uint m, uint n, uint lane, float2 sum) {
    const float a = simd_sum(sum.x) * p.gscale;
    const float b = Cols == 2 ? simd_sum(sum.y) * p.gscale : 0.0f;
    if (lane == 0u && m < p.M) {
        y[ulong(m) * p.N + n] = bfloat(a);
        if (Cols == 2 && n + 1u < p.N)
            y[ulong(m) * p.N + n + 1u] = bfloat(b);
    }
}

// Expand the row indices at compile time to avoid dynamic indexing of
// private accumulators. The only loop left in the tile traverses K.
template<uint Cols, uint... Row>
inline __attribute__((always_inline)) void mg_exact_tile(
    device const uint4* x8, device const uint4* w, device const half2* sc,
    device bfloat* y, constant MgNvfp4GemvParams& p,
    uint m, uint n, uint lane, integer_sequence<uint, Row...>)
{
    // Clamp incomplete tiles on load, then mask stores. K is a multiple
    // of 256, so dividing a flattened block index by 8 locates its scale.
    const uint xb[] = { (min(m + Row, p.M - 1u) * (p.K >> 3u))... };
    const uint blocks = p.K >> 5u;
    const ulong w0 = ulong(n) * blocks;
    const ulong w1 = ulong(min(n + Cols - 1u, p.N - 1u)) * blocks;
    array<float2, sizeof...(Row)> sum = {};

    // Preserve the one-token mapping. A lane owns 32 consecutive K
    // elements, then the next 32 starting 1024 elements farther along.
    for (uint pr = lane; pr < blocks; pr += 32u) {
        const uint4 q0 = w[w0 + pr], q1 = w[w1 + pr];
        const float2 so0 = float2(sc[(w0 + pr) >> 3u]);
        const float2 so1 = float2(sc[(w1 + pr) >> 3u]);
        const auto lo0 = mg_exact_unpack16(q0.xy, so0);
        const auto lo1 = mg_exact_unpack16(q1.xy, so1);
        sum = { (sum[Row] + mg_exact_dot16<Cols>(x8 + xb[Row] + 4u*pr, lo0, lo1))... };
        const auto hi0 = mg_exact_unpack16(q0.zw, so0);
        const auto hi1 = mg_exact_unpack16(q1.zw, so1);
        sum = { (sum[Row] + mg_exact_dot16<Cols>(x8 + xb[Row] + 4u*pr + 2u, hi0, hi1))... };
    }

    // Expand in row order. MSL 3.1 has no fold expressions.
    int stores[] = { (mg_exact_store<Cols>(y, p, m + Row, n, lane, sum[Row]), 0)... };
    (void)stores;
}

// Each SIMD group computes Rows input rows by Cols output channels.
// Bind row-major BF16 X[M,K], packed INT4 W[N,K], FP16 pairs S[N,K/256],
// BF16 Y[M,N] and the 16-byte GEMV params. X and W need 16-byte alignment.
// Dispatch (ceil(N / (4*Cols)), ceil(M / Rows), 1) groups of 128 threads.
template<uint Rows, uint Cols>
kernel void mg_exact_int4(
    device const bfloat* x        [[buffer(0)]],
    device const uint4* w         [[buffer(1)]],
    device const half2* sc        [[buffer(2)]],
    device bfloat* y              [[buffer(3)]],
    constant MgNvfp4GemvParams& p [[buffer(4)]],
    uint2 group                   [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    const uint m0 = group.y * Rows;
    const uint n0 = (group.x * 4u + sg) * Cols;
    if (m0 >= p.M || n0 >= p.N || (p.K & 255u)) return;

    mg_exact_tile<Cols>(reinterpret_cast<device const uint4*>(x), w, sc, y, p,
                         m0, n0, lane, make_integer_sequence<uint, Rows>{});
}

#define MG_EXACT_KERNEL(R, C)                                                    \
    template [[host_name("mg_exact_int4_m" #R "n" #C)]]                          \
    kernel void mg_exact_int4<R, C>(device const bfloat*, device const uint4*,   \
        device const half2*, device bfloat*, constant MgNvfp4GemvParams&,       \
        uint2, uint, uint)

MG_EXACT_KERNEL(2, 2);
MG_EXACT_KERNEL(4, 1);
MG_EXACT_KERNEL(4, 2);
MG_EXACT_KERNEL(8, 1);
MG_EXACT_KERNEL(8, 2);
