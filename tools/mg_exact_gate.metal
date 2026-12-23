// Standalone short-block INT4 experiment. Build this library separately so its
// imported projection entry points stay out of the application library.
#define MG_EXACT_WITH_DOWN
#include "mg_exact_int4.metal"
#undef MG_EXACT_WITH_DOWN

MG_EXACT_KERNEL(3, 1);
MG_EXACT_KERNEL(3, 2);

struct MgNvfp4GateUpParams {
    uint M, inter, K;
    float gsg, gsu;
};

namespace {
template<>
inline __attribute__((always_inline)) ThreeRows pair16<false>(
    device const uint4* x, uint2 offsets, uint2 wg, uint2 wu, float2 sg, float2 su)
{
    // Control with identical vector loads and full 16-element segments.
    const auto g = mg_exact_unpack16(wg, sg);
    const auto u = mg_exact_unpack16(wu, su);
    return {mg_exact_dot16<2>(x, g, u),
            mg_exact_dot16<2>(x + offsets.x, g, u),
            mg_exact_dot16<2>(x + offsets.y, g, u)};
}

inline void swiglu(device bfloat* out, constant MgNvfp4GateUpParams& p,
                   uint index, uint lane, float2 sum) {
    const float gate = simd_sum(sum.x) * p.gsg;
    const float up = simd_sum(sum.y) * p.gsu;
    if (lane == 0u)
        out[index] = bfloat((gate / (1.0f + exp(-gate))) * up);
}
} // namespace

// Same buffer order as mg_nvfp4_gate_up_swiglu_multi_m. Use 128 threads
// and (ceil(inter/4), ceil(M/Rows), 1) groups. Rows=3 specializes M=3.
template<uint Rows, bool Split>
kernel void mg_exact_int4_gu(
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
    if (Rows == 3u && p.M != 3u) return;
    const uint stride = p.K >> 3u;
    const uint2 offsets = Rows == 3u ? uint2(stride, 2u*stride)
                                     : uint2(m + 1u < p.M ? stride : 0u, 0u);
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x) + m*stride;
    const auto sum = project_pair<Split>(x8, offsets, p.K >> 5u, lane, wg, sg, n, wu, su, n);
    const uint dst = m*p.inter + n;
    swiglu(out, p, dst, lane, sum.a);
    if (Rows == 3u || m + 1u < p.M)
        swiglu(out, p, dst + p.inter, lane, sum.b);
    if (Rows == 3u)
        swiglu(out, p, dst + 2u*p.inter, lane, sum.c);
}

#define MG_GATE_KERNEL(rows, split, name)                                    \
    template [[host_name(name)]] kernel void mg_exact_int4_gu<rows, split>(  \
        device const bfloat*, device const uint4*, device const half2*,      \
        device const uint4*, device const half2*, device bfloat*,            \
        constant MgNvfp4GateUpParams&, uint2, uint, uint)

MG_GATE_KERNEL(3, true, "mg_exact_int4_gu_m3");
MG_GATE_KERNEL(3, false, "mg_exact_int4_gu_m3x16");
MG_GATE_KERNEL(2, true, "mg_exact_int4_gu_m2");
MG_GATE_KERNEL(2, false, "mg_exact_int4_gu_m2x16");
