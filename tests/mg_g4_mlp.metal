// Test-only single-row INT4 projections. Use 128 threads (four SIMD32
// groups) and the same INT4 function constants as the raw kernels.
// The host verifies each G4 image, including its 16-byte readable guard,
// before binding it. Only the audit specialization writes extra buffers.
#include "models/muse_glimmer/metal/kernels.metal"
#include "mg_huff_oracle.inc"  // Raw Down with the pre-BF16 result exposed.

constant bool kG4Audit [[function_constant(29)]];

inline bool mg_g4_supported() {
    return kMgIsInt4 && kMgInt4Fast && kMgInt4Magic && kMgInt4SubnormAlu;
}

// Decode eight codes. Each occupancy bit selects one four-code group.
// The four 256-word tables expand zero, one or two exception masks into
// flips of bit 2. Bit 3 is already in transposed order.
inline uint mg_g4_word(uint2 low, uint signs, uint occ, uint extra, uint g,
                       constant const uint* lut) {
    const uint shift = 4u * popcount(occ & ((1u << (2u * g)) - 1u));
    const uint kind = (occ >> (2u * g)) & 3u;
    const uint high = 0x44444444u + (((signs >> g) & 0x11111111u) << 2u);
    const uint code = (low[g >> 1u] >> (2u * (g & 1u))) & 0x33333333u;
    return code | (high ^ lut[(kind << 8u) + ((extra >> shift) & 255u)]);
}

inline uint mg_g4_side(device const uint* image, uint offset, uint rank) {
    // An empty lane can start at the end of a stream. Both words are
    // readable there, and the LUT ignores all bits outside the masks.
    device const uint* p = image + offset + (rank >> 3u);
    const uint shift = 4u * (rank & 7u);
    return (p[0] >> shift) | ((p[1] << (31u - shift)) << 1u);
}

// A full pair interleaves two rows or two projections by lane. In a
// single final tile, lanes 0..15 and 16..31 hold the two separate halves.
template<bool Two>
inline void mg_g4_pair(device const uint* image, uint first, uint count, uint lane,
                       constant const uint* lut, thread uint4& q0, thread uint4& q1) {
    device const uint* p = image + 96u * first;
    device const uint* masks = image + 96u * count + 8u * first;
    device const uint* offsets = image + 104u * count + first;
    const uint da = offsets[0], db = Two ? offsets[1] : 0u;
    uint oa, ob, sa, sb;
    uint2 lo0, lo1;
    if (Two) {
        const uint occ = reinterpret_cast<device const ushort*>(masks)[lane];
        oa = occ & 255u;
        ob = occ >> 8u;
        const uint4 lo = reinterpret_cast<device const uint4*>(p)[lane];
        lo0 = lo.xy;
        lo1 = lo.zw;
        const uint2 signs = reinterpret_cast<device const uint2*>(p + 128u)[lane];
        sa = signs.x;
        sb = signs.y;
    } else {
        oa = reinterpret_cast<device const uchar*>(masks)[lane];
        ob = sb = 0u;
        lo0 = uint2(p[lane], p[32u + lane]);
        sa = p[64u + lane];
        lo1 = uint2(0);
    }
    // At most 256 occupied groups per tile. Both ranks fit in one scan.
    const uint pos = simd_prefix_exclusive_sum(popcount(oa) | (popcount(ob) << 16u));
    const uint a = mg_g4_side(image, da, pos & 65535u);
    const uint b = Two ? mg_g4_side(image, db, pos >> 16u) : 0u;
    #pragma unroll
    for (uint g = 0; g < 4; ++g) {
        q0[g] = mg_g4_word(lo0, sa, oa, a, g, lut);
        if (Two) q1[g] = mg_g4_word(lo1, sb, ob, b, g, lut);
    }
    if (!Two) q1 = simd_shuffle_xor(q0, 16u);
}

// Keep the raw kernel's two ordered 16-code additions per lane and row.
// The subnormal INT4 unpacker consumes half bit patterns scaled by 2^-24.
MG_INL void mg_g4_dot(device const bfloat4* x, uint4 q0, uint4 q1, float2 a, float2 b,
                      thread float& sum0, thread float& sum1) {
    const float bias0 = a.y * a.x, bias1 = b.y * b.x;
    const float sc0 = a.x * 16777216.0f, sc1 = b.x * 16777216.0f;
    float4 u = float4(x[0]), v = float4(x[1]), w = float4(x[2]), z = float4(x[3]);
    sum0 += mg_dot16_int4_hoisted_q(q0.x, q0.y, sc0, bias0, u, v, w, z);
    sum1 += mg_dot16_int4_hoisted_q(q1.x, q1.y, sc1, bias1, u, v, w, z);
    u = float4(x[4]); v = float4(x[5]); w = float4(x[6]); z = float4(x[7]);
    sum0 += mg_dot16_int4_hoisted_q(q0.z, q0.w, sc0, bias0, u, v, w, z);
    sum1 += mg_dot16_int4_hoisted_q(q1.z, q1.w, sc1, bias1, u, v, w, z);
}

kernel void mg_int4_g4_down(
    device const bfloat4* x       [[buffer(0)]],
    device const uint* image      [[buffer(1)]],
    device const half2* so         [[buffer(2)]],
    device bfloat* y              [[buffer(3)]],
    constant MgNvfp4GemvParams& p [[buffer(4)]],
    constant const uint* lut      [[buffer(5)]],
    device uint4* trace_q         [[buffer(7), function_constant(kG4Audit)]],
    device float* trace_y         [[buffer(8), function_constant(kG4Audit)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint pair = 4u * tgid + sg, row0 = 2u * pair, row1 = row0 + 1u;
    if (row1 >= p.N || p.M != 1u || !mg_g4_supported()) return;
    const uint tiles = p.K / 512u, count = (p.N / 2u) * tiles;
    float sum0 = 0, sum1 = 0;
    for (uint i = 0; i < tiles; i += 2u) {
        const uint first = pair * tiles + i;
        uint4 q0, q1;
        if (i + 1u < tiles) mg_g4_pair<true>(image, first, count, lane, lut, q0, q1);
        else mg_g4_pair<false>(image, first, count, lane, lut, q0, q1);
        // All lanes must participate in the scan and the final shuffle.
        if (i + lane / 16u < tiles) {
            const uint block = 16u * i + lane;
            if (kG4Audit) {
                trace_q[row0 * (p.K / 32u) + block] = q0;
                trace_q[row1 * (p.K / 32u) + block] = q1;
            }
            const float2 a = float2(so[row0 * (p.K / 256u) + block / 8u]);
            const float2 b = float2(so[row1 * (p.K / 256u) + block / 8u]);
            mg_g4_dot(x + 8u * block, q0, q1, a, b, sum0, sum1);
        }
    }
    sum0 = simd_sum(sum0) * p.gscale;
    sum1 = simd_sum(sum1) * p.gscale;
    if (lane == 0u) {
        y[row0] = bfloat(sum0);
        y[row1] = bfloat(sum1);
        if (kG4Audit) {
            trace_y[row0] = sum0;
            trace_y[row1] = sum1;
        }
    }
}

kernel void mg_int4_g4_gate_up(
    device const bfloat4* x         [[buffer(0)]],
    device const uint* image        [[buffer(1)]],
    device const half2* gate_so     [[buffer(2)]],
    constant const uint* lut        [[buffer(3)]],
    device const half2* up_so       [[buffer(4)]],
    device bfloat* y                [[buffer(5)]],
    constant MgNvfp4GateUpParams& p [[buffer(6)]],
    device float4* trace_y          [[buffer(7), function_constant(kG4Audit)]],
    device uint4* trace_q           [[buffer(8), function_constant(kG4Audit)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = 4u * tgid + sg;
    if (row >= p.inter || p.M != 1u || !mg_g4_supported()) return;
    const uint tiles = p.K / 512u, count = p.inter * tiles;
    float gate = 0, up = 0;
    for (uint i = 0; i < tiles; i += 2u) {
        const uint first = row * tiles + i;
        uint4 qg, qu;
        if (i + 1u < tiles) mg_g4_pair<true>(image, first, count, lane, lut, qg, qu);
        else mg_g4_pair<false>(image, first, count, lane, lut, qg, qu);
        if (i + lane / 16u < tiles) {
            const uint block = 16u * i + lane;
            if (kG4Audit) {
                // All Gate rows followed by all Up rows, in original order.
                trace_q[row * (p.K / 32u) + block] = qg;
                trace_q[(row + p.inter) * (p.K / 32u) + block] = qu;
            }
            const uint at = row * (p.K / 256u) + block / 8u;
            mg_g4_dot(x + 8u * block, qg, qu, float2(gate_so[at]), float2(up_so[at]), gate, up);
        }
    }
    gate = simd_sum(gate) * p.gsg;
    up = simd_sum(up) * p.gsu;
    if (lane == 0u) {
        const float silu = gate / (1.0f + exp(-gate));
        const float product = silu * up;
        y[row] = bfloat(product);
        if (kG4Audit) trace_y[row] = float4(gate, up, silu, product);
    }
}

// Independent audit of the raw INT4 path in mg_nvfp4_gate_up_swiglu_t1.
// The normal raw comparison dispatches the application kernel itself.
kernel void mg_g4_gate_raw_fp32(
    device const bfloat4* x         [[buffer(0)]],
    device const uint4* gate_q      [[buffer(1)]],
    device const half2* gate_so     [[buffer(2)]],
    device const uint4* up_q        [[buffer(3)]],
    device const half2* up_so       [[buffer(4)]],
    device bfloat* y                [[buffer(5)]],
    constant MgNvfp4GateUpParams& p [[buffer(6)]],
    device float4* trace_y          [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = 4u * tgid + sg;
    if (row >= p.inter || p.M != 1u || !mg_g4_supported()) return;
    float gate = 0, up = 0;
    for (uint block = lane; block < p.K / 32u; block += 32u) {
        const uint at = row * (p.K / 32u) + block;
        const uint4 qg = gate_q[at], qu = up_q[at];
        const uint index = row * (p.K / 256u) + block / 8u;
        const float2 g = float2(gate_so[index]), u = float2(up_so[index]);
        const float bg = g.y * g.x, bu = u.y * u.x;
        const float scg = g.x * 16777216.0f, scu = u.x * 16777216.0f;
        const uint xb = 8u * block;
        float4 a = float4(x[xb]), b = float4(x[xb + 1]), c = float4(x[xb + 2]), d = float4(x[xb + 3]);
        gate += mg_dot16_int4_hoisted_q(qg.x, qg.y, scg, bg, a, b, c, d);
        up += mg_dot16_int4_hoisted_q(qu.x, qu.y, scu, bu, a, b, c, d);
        a = float4(x[xb + 4]); b = float4(x[xb + 5]); c = float4(x[xb + 6]); d = float4(x[xb + 7]);
        gate += mg_dot16_int4_hoisted_q(qg.z, qg.w, scg, bg, a, b, c, d);
        up += mg_dot16_int4_hoisted_q(qu.z, qu.w, scu, bu, a, b, c, d);
    }
    gate = simd_sum(gate) * p.gsg;
    up = simd_sum(up) * p.gsu;
    if (lane == 0u) {
        const float silu = gate / (1.0f + exp(-gate));
        const float product = silu * up;
        trace_y[row] = float4(gate, up, silu, product);
        y[row] = bfloat(product);
    }
}
