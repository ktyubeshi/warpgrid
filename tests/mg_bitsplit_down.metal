// Test-only M=1 Down. The host specializes one pipeline per route and binds
// the verified Planes image from mg_bitsplit.hpp, including its 16-byte tail.
// Use the reference INT4 flags and -fno-fast-math for every comparison.
#include "models/muse_glimmer/metal/kernels.metal"
#include "mg_huff_oracle.inc"

constant uint bsRoute [[function_constant(24)]];
constant bool bsAudit [[function_constant(29)]];

// Routes 1..5 use the nibble patch table. Routes 6..8 use signed bytes.
// Both tables share the same dense index for groups of four symbols.
enum BsRoute : uint {
    bsExchangeVector = 1,
    bsExchangeWord   = 2,
    bsLateVector     = 3,
    bsLateWord       = 4,
    bsHoistBranch    = 5,
    bsDirectCode     = 6,
    bsCentered       = 7,
    bsHalfBits       = 8,
    bsByte8          = 9,
    bsRepack8        = 10,
    bsByte16         = 11,
    bsRepack16       = 12,
    bsByte32         = 13,
    bsRepack32       = 14,
    bsByteInteger    = 15
};

inline uint bs_align(uint lo, uint hi, uint shift) {
    // Split the left shift so neither operand ever shifts by 32.
    return (lo >> shift) | ((hi << (31u - shift)) << 1u);
}

// Both bit positions are relative to the end of the three tag planes.
// Even a zero-length field at tile end can read four words from that point.
// A following tile or the final guard provides them. The lookup masks below
// ensure that only the field's own bits contribute to a decoded symbol.
inline uint bs_read32(device const uint* base, uint bit) {
    device const uint* p = base + (bit >> 5);
    return bs_align(p[0], p[1], bit & 31u);
}

inline uint3 bs_read96(device const uint* base, uint bit) {
    device const uint* p = base + (bit >> 5);
    const uint s = bit & 31u;
    return uint3(bs_align(p[0], p[1], s), bs_align(p[1], p[2], s), bs_align(p[2], p[3], s));
}

// One SIMD group handles 2 x 512 symbols. Each lane owns 32 consecutive
// symbols and consumes up to 32 A bits and up to 96 B bits.
struct BsLane {
    uint lo, mid, hi, maskA, maskB, side, center;
    uint3 extra;
    bool raw, shortB;
};

inline BsLane bs_prepare(device const uint2* index, uint tile, uint lane) {
    const uint2 d = index[tile];
    device const uint* p = reinterpret_cast<device const uint*>(index) + d.x / 4u;
    BsLane s{};
    s.raw = (d.y & 65536u) != 0;
    if (s.raw) {
        // Reuse the four fields in the raw case to avoid a second uint4.
        const uint4 v = reinterpret_cast<device const uint4*>(p)[lane];
        s.lo = v.x; s.mid = v.y; s.hi = v.z; s.maskA = v.w;
        return s;
    }
    s.center = (d.y >> ((lane >> 3u) * 4u)) & 15u;
    const uint l = p[lane], m = p[lane + 32], h = p[lane + 64];
    // Tags 0..4 become 2,1,3,0,4. Tags 5..7 keep their original values.
    s.lo = l ^ (m & ~h);
    s.mid = (m & h) | ~(l | h);
    s.hi = h;
    s.maskA = h & (l ^ m);
    s.maskB = h & l & m;
    const uint nB = popcount(s.maskB);
    const uint off = simd_prefix_exclusive_sum(popcount(s.maskA) | (nB << 16u));
    s.side = bs_read32(p + 96, off & 65535u);
    const uint bit = (d.y >> 17u) + 3u * (off >> 16u);
    s.shortB = simd_all(nB <= 10u);
    if (s.shortB) s.extra = uint3(bs_read32(p + 96, bit), 0u, 0u);
    else s.extra = bs_read96(p + 96, bit);
    return s;
}

inline uint bs_extra(uint3 v, uint pos, bool shortB) {
    if (shortB) return v.x >> (pos & 31u);
    const uint x = pos < 32u ? v.x : pos < 64u ? v.y : v.z;
    const uint y = pos < 32u ? v.y : pos < 64u ? v.z : 0u;
    return bs_align(x, y, pos & 31u);
}

inline uint bs_index(uint ma, uint mb, uint a, uint b, constant const uint* lut) {
    const uint meta = lut[256u + ma + (mb << 4u)];
    const uint key = (a & ((meta >> 16u) & 15u)) | ((b & (meta >> 20u)) << popcount(ma));
    return (meta & 65535u) + key;
}

// One patch lookup per quartet. Keep the eight-symbol decoder independent
// of the lifetime of a streaming tile.
inline uint bs_decode8(uint lo, uint mid, uint hi, uint ma, uint mb, uint a, uint b,
                       uint center, constant const uint* lut) {
    const uint tag = lut[lo] + 2u * lut[mid] + 4u * lut[hi];
    const uint low = bs_index(ma & 15u, mb & 15u, a, b, lut);
    const uint high = bs_index(ma >> 4, mb >> 4, a >> popcount(ma & 15u),
                               b >> (3u * popcount(mb & 15u)), lut);
    constant const ushort* patches = reinterpret_cast<constant const ushort*>(lut + 512);
    const uint patch = uint(patches[low]) | (uint(patches[high]) << 16u);
    // Negative A needs +10 for tag 5 and +8 for tag 6. B patches never
    // set bit 3. No nibble carries into the next one.
    const uint delta = tag + patch + (((patch >> 2u) & (tag << 1u)) & 0x22222222u);
    return ((delta & 0x77777777u) + (center & 0x77777777u)) ^ ((delta ^ center) & 0x88888888u);
}

inline uint bs_packed(thread const BsLane& s, uint g, bool shortB, constant const uint* lut) {
    const uint shift = 8u * g, pre = (1u << shift) - 1u;
    const uint a = s.side >> popcount(s.maskA & pre);
    const uint b = bs_extra(s.extra, 3u * popcount(s.maskB & pre), shortB);
    const uint center = ((s.center + 14u) & 15u) * 0x11111111u;
    return bs_decode8((s.lo >> shift) & 255u, (s.mid >> shift) & 255u, (s.hi >> shift) & 255u,
                      (s.maskA >> shift) & 255u, (s.maskB >> shift) & 255u, a, b, center, lut);
}

inline uint bs_raw(thread const BsLane& s, uint g) {
    return g == 0 ? s.lo : g == 1 ? s.mid : g == 2 ? s.hi : s.maskA;
}

inline uint bs_word(thread const BsLane& s, uint g, constant const uint* lut) {
    return s.raw ? bs_raw(s, g) : bs_packed(s, g, s.shortB, lut);
}

template<bool ShortB>
inline uint4 bs_expand(uint l, uint m, uint h, uint ma, uint mb, uint side, uint3 extra,
                       uint center, constant const uint* lut) {
    const uint lo = l ^ (m & ~h), mid = (m & h) | ~(l | h);
    uint4 q;
    #pragma unroll
    for (uint g = 0; g < 4; ++g) {
        const uint shift = 8u * g, pre = (1u << shift) - 1u;
        const uint a = side >> popcount(ma & pre);
        const uint b = bs_extra(extra, 3u * popcount(mb & pre), ShortB);
        q[g] = bs_decode8((lo >> shift) & 255u, (mid >> shift) & 255u, (h >> shift) & 255u,
                         (ma >> shift) & 255u, (mb >> shift) & 255u, a, b, center, lut);
    }
    return q;
}

// Routes 1 and 3 need the complete vector. Return raw data immediately and
// expand the short and long streams directly, without passing a BsLane.
inline uint4 bs_vector(device const uint2* index, uint tile, uint lane, constant const uint* lut) {
    const uint2 d = index[tile];
    device const uint* p = reinterpret_cast<device const uint*>(index) + d.x / 4u;
    if (d.y & 65536u) return reinterpret_cast<device const uint4*>(p)[lane];
    const uint center = (((d.y >> ((lane >> 3u) * 4u)) + 14u) & 15u) * 0x11111111u;
    const uint l = p[lane], m = p[lane + 32], h = p[lane + 64];
    const uint ma = h & (l ^ m), mb = h & l & m, nB = popcount(mb);
    const uint off = simd_prefix_exclusive_sum(popcount(ma) | (nB << 16u));
    const uint side = bs_read32(p + 96, off & 65535u);
    const uint bit = (d.y >> 17u) + 3u * (off >> 16u);
    if (simd_all(nB <= 10u)) {
        const uint3 extra = uint3(bs_read32(p + 96, bit), 0u, 0u);
        return bs_expand<true>(l, m, h, ma, mb, side, extra, center, lut);
    }
    return bs_expand<false>(l, m, h, ma, mb, side, bs_read96(p + 96, bit), center, lut);
}

// Keep the reference order ((dot0 + dot1) + dot2) + dot3 across two
// 8-symbol words. The half bit patterns denote subnormals at scale 2^-24.
inline void bs_consume(uint q, float2 so, device const bfloat4* x, uint g,
                       thread float& partial, thread float& sum) {
    const float2 a = float2(as_type<half2>(q & 0x000f000fu));
    const float2 b = float2(as_type<half2>((q >> 4) & 0x000f000fu));
    const float2 c = float2(as_type<half2>((q >> 8) & 0x000f000fu));
    const float2 d = float2(as_type<half2>((q >> 12) & 0x000f000fu));
    const float4 sc = float4(so.x * 16777216.0f), bias = float4(so.x * so.y);
    const float4 u = fma(float4(a.x, b.x, c.x, d.x), sc, bias);
    const float4 v = fma(float4(a.y, b.y, c.y, d.y), sc, bias);
    const float first = dot(u, float4(x[0])), second = dot(v, float4(x[1]));
    if (g & 1u) sum += (partial + first) + second;
    else partial = first + second;
}

// Four signed corrections. For A, -128 means negate the base magnitude.
// For B the signed correction is the desired delta minus the base 5.
inline int4 bs_delta(thread const BsLane& s, uint pos, uint ma, uint mb,
                     uint side, uint far, constant const uint* lut) {
    const uint at = bs_index(ma, mb, side, far, lut);
    const int4 edge = int4(as_type<char4>(lut[512u + at]));
    const uint tags = lut[(s.lo >> pos) & 15u] | (lut[(s.mid >> pos) & 15u] << 1u)
                    | (lut[(s.hi >> pos) & 15u] << 2u);
    const int4 base = int4(as_type<uchar4>(tags)) - 2;
    return select(base + edge, -base, edge == -128);
}

// Routes 5..8 move the raw/short/long decision outside the word loop.
// Direct routes repack nibbles only when the audit specialization asks.
template<bool ShortB, bool Raw>
inline void bs_take(thread const BsLane& s, float2 so, device const bfloat4* x,
                    constant const uint* lut, device uint* trace, thread float& sum) {
    float partial = 0;
    const int center = int(s.center);
    const float step = so.x, bias = so.y * step;
    const float shifted = (float(center) + so.y) * step;
    #pragma unroll
    for (uint g = 0; g < 4; ++g) {
        if (Raw || bsRoute == bsHoistBranch) {
            const uint word = Raw ? bs_raw(s, g) : bs_packed(s, g, ShortB, lut);
            if (bsAudit) trace[g] = word;
            bs_consume(word, so, x + 2 * g, g, partial, sum);
        } else {
            const uint shift = 8u * g, pre = (1u << shift) - 1u;
            uint side = s.side >> popcount(s.maskA & pre);
            uint far = bs_extra(s.extra, 3u * popcount(s.maskB & pre), ShortB);
            uint debug = 0;
            float first = 0;
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                const uint pos = shift + 4u * j;
                const uint ma = (s.maskA >> pos) & 15u, mb = (s.maskB >> pos) & 15u;
                const int4 d = bs_delta(s, pos, ma, mb, side, far, lut);
                const int4 code = (d + center) & 15;
                float4 w;
                if (bsRoute == bsDirectCode) {
                    w = fma(float4(code), float4(step), float4(bias));
                } else if (bsRoute == bsCentered) {
                    // Recenter *after* wrapping to retain the original code.
                    w = fma(float4(code - center), float4(step), float4(shifted));
                } else {
                    const half4 bits = as_type<half4>(ushort4(code));
                    w = fma(float4(bits), float4(step * 16777216.0f), float4(bias));
                }
                if (bsAudit) {
                    const uint4 q = uint4(code);
                    debug |= (q.x | (q.y << 4u) | (q.z << 8u) | (q.w << 12u)) << (16u * j);
                }
                const float product = dot(w, float4(x[2u * g + j]));
                if (j == 0) first = product;
                else if (g & 1u) sum += (partial + first) + product;
                else partial = first + product;
                side >>= popcount(ma);
                far >>= 3u * popcount(mb);
            }
            if (bsAudit) trace[g] = debug;
        }
    }
}

// D5-9..15 share one decoder. Four byte fields hold four codes per word.
// The largest tag + correction + center fits in a byte before the mask.
inline uint2 bs_byte_codes(thread const BsLane& s, uint g, bool shortB, constant const uint* lut) {
    const uint shift = 8u * g, prefix = (1u << shift) - 1u;
    const uint side = s.side >> popcount(s.maskA & prefix);
    const uint far = bs_extra(s.extra, 3u * popcount(s.maskB & prefix), shortB);
    const uint a = (s.maskA >> shift) & 255u, b = (s.maskB >> shift) & 255u;
    const uint i = bs_index(a & 15u, b & 15u, side, far, lut);
    const uint j = bs_index(a >> 4u, b >> 4u, side >> popcount(a & 15u),
                            far >> (3u * popcount(b & 15u)), lut);
    // The 512-word header and 11^4 corrections occupy 15153 words.
    constant const uint2* plane = reinterpret_cast<constant const uint2*>(lut + 15154u);
    const uint2 tag = plane[(s.lo >> shift) & 255u] + 2u * plane[(s.mid >> shift) & 255u]
                    + 4u * plane[(s.hi >> shift) & 255u];
    const uint2 patch = uint2(lut[512u + i], lut[512u + j]);
    const uint2 adjust = ((patch >> 2u) & (tag << 1u)) & 0x02020202u;
    const uint center = ((s.center + 14u) & 15u) * 0x01010101u;
    return (tag + patch + adjust + center) & 0x0f0f0f0fu;
}

inline float4 bs_byte_weights(uint q, float step, float bias) {
    if (bsRoute == bsByteInteger)
        return fma(float4(as_type<uchar4>(q)), float4(step), float4(bias));
    const float2 ac = float2(as_type<half2>(q & 0x000f000fu));
    const float2 bd = float2(as_type<half2>((q >> 8u) & 0x000f000fu));
    return fma(float4(ac.x, bd.x, ac.y, bd.y), float4(step * 16777216.0f), float4(bias));
}

inline uint bs_nibbles(uint q) {
    return (q & 15u) | ((q >> 4u) & 240u) | ((q >> 8u) & 0xf00u) | ((q >> 12u) & 0xf000u);
}

// Function constants eliminate the unused paths, including trace writes.
// Match bs_consume's two FP32 dot products and its 16-code reduction.
inline void bs_consume_bytes(uint2 q, float2 so, device const bfloat4* x, uint g, device uint* trace,
                             thread float& partial, thread float& sum) {
    const bool repack = bsRoute == bsRepack8 || bsRoute == bsRepack16 || bsRoute == bsRepack32;
    if (repack || bsAudit) {
        const uint word = bs_nibbles(q.x) | (bs_nibbles(q.y) << 16u);
        if (bsAudit) trace[g] = word;
        if (repack) {
            bs_consume(word, so, x, g, partial, sum);
            return;
        }
    }
    const float bias = so.y * so.x;
    const float first = dot(bs_byte_weights(q.x, so.x, bias), float4(x[0]));
    const float second = dot(bs_byte_weights(q.y, so.x, bias), float4(x[1]));
    if (g & 1u) sum += (partial + first) + second;
    else partial = first + second;
}

// Decode 1, 2 or 4 eight-code groups before the first multiply.
template<bool ShortB, uint Groups>
inline void bs_byte_block(thread const BsLane& s, float2 so, device const bfloat4* x,
                          constant const uint* lut, device uint* trace, thread float& sum) {
    float partial = 0;
    #pragma unroll
    for (uint g = 0; g < 4; g += Groups) {
        uint2 codes[Groups];
        #pragma unroll
        for (uint i = 0; i < Groups; ++i) codes[i] = bs_byte_codes(s, g + i, ShortB, lut);
        #pragma unroll
        for (uint i = 0; i < Groups; ++i)
            bs_consume_bytes(codes[i], so, x + 2u * (g + i), g + i, trace, partial, sum);
    }
}

template<bool ShortB>
inline void bs_byte_row(thread const BsLane& s, float2 so, device const bfloat4* x,
                        constant const uint* lut, device uint* trace, thread float& sum) {
    if (bsRoute == bsByte32 || bsRoute == bsRepack32)
        bs_byte_block<ShortB, 4>(s, so, x, lut, trace, sum);
    else if (bsRoute == bsByte16 || bsRoute == bsRepack16)
        bs_byte_block<ShortB, 2>(s, so, x, lut, trace, sum);
    else
        bs_byte_block<ShortB, 1>(s, so, x, lut, trace, sum);
}

inline void bs_row(device const uint2* index, uint tile, uint lane, device const half2* so,
                   device const bfloat4* x, uint row, uint k, uint block, constant const uint* lut,
                   device uint4* trace, thread float& sum) {
    const float2 scale = float2(so[row * (k / 256u) + block / 8u]);
    device uint* out = nullptr;
    if (bsAudit) out = reinterpret_cast<device uint*>(trace) + 4u * (row * (k / 32u) + block);
    x += 8u * block;
    uint4 values;
    BsLane s;
    if (bsRoute == bsLateVector) values = bs_vector(index, tile, lane, lut);
    else s = bs_prepare(index, tile, lane);
    if (bsRoute == bsLateVector || bsRoute == bsLateWord) {
        float partial = 0;
        #pragma unroll
        for (uint g = 0; g < 4; ++g) {
            const uint q = bsRoute == bsLateVector ? values[g] : bs_word(s, g, lut);
            if (bsAudit) out[g] = q;
            bs_consume(q, scale, x + 2u * g, g, partial, sum);
        }
    } else if (s.raw) {
        bs_take<true, true>(s, scale, x, lut, out, sum);
    } else if (bsRoute >= bsByte8) {
        if (s.shortB) bs_byte_row<true>(s, scale, x, lut, out, sum);
        else bs_byte_row<false>(s, scale, x, lut, out, sum);
    } else if (s.shortB) {
        bs_take<true, false>(s, scale, x, lut, out, sum);
    } else {
        bs_take<false, false>(s, scale, x, lut, out, sum);
    }
}

// Four SIMD32 groups per threadgroup. Each SIMD group owns two output rows.
// total is the physical byte length for the benchmark's shared binding layout.
// The loader verifies all spans before upload. No per-word bounds test here.
kernel void mg_bitsplit_down(
    device const bfloat* x [[buffer(0)]],
    device const uint2* index [[buffer(1)]],
    device const half2* so [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant MgNvfp4GemvParams& p [[buffer(4)]],
    constant const uint* lut [[buffer(5)]],
    constant uint& total [[buffer(6)]],
    device uint4* trace_q [[buffer(7), function_constant(bsAudit)]],
    device float* trace_y [[buffer(8), function_constant(bsAudit)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)total;
    const uint pair = tgid * 4u + sg, row0 = pair * 2u, row1 = row0 + 1u;
    if (row1 >= p.N || bsRoute < bsExchangeVector || bsRoute > bsByteInteger) return;
    const uint tiles = p.K / 512u;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);
    float sum0 = 0, sum1 = 0;
    if (bsRoute == bsExchangeVector) {
        // Materialize both tiles, then exchange the two middle row halves.
        for (uint i = 0; i < tiles; i += 2u) {
            const uint t = pair * tiles + i;
            const uint4 left = bs_vector(index, t, lane, lut);
            uint4 right = uint4(0);
            if (i + 1u < tiles) right = bs_vector(index, t + 1u, lane, lut);
            const uint4 mine = lane < 16u ? left : right;
            const uint4 peer = simd_shuffle_xor(lane < 16u ? right : left, 16u);
            const uint4 q0 = lane < 16u ? mine : peer;
            const uint4 q1 = lane < 16u ? peer : mine;
            if (i + lane / 16u < tiles) {
                const uint block = i * 16u + lane, xb = 8u * block;
                if (bsAudit) {
                    trace_q[row0 * (p.K / 32u) + block] = q0;
                    trace_q[row1 * (p.K / 32u) + block] = q1;
                }
                const float2 a = float2(so[row0 * (p.K / 256u) + block / 8u]);
                const float2 b = float2(so[row1 * (p.K / 256u) + block / 8u]);
                const float b0 = a.y * a.x, b1 = b.y * b.x;
                const float sc0 = kMgInt4Magic && kMgInt4SubnormAlu ? a.x * 16777216.0f : a.x;
                const float sc1 = kMgInt4Magic && kMgInt4SubnormAlu ? b.x * 16777216.0f : b.x;
                float4 u = float4(x4[xb]), v = float4(x4[xb+1]);
                float4 w = float4(x4[xb+2]), z = float4(x4[xb+3]);
                sum0 += mg_dot16_int4_hoisted_q(q0.x, q0.y, sc0, b0, u, v, w, z);
                sum1 += mg_dot16_int4_hoisted_q(q1.x, q1.y, sc1, b1, u, v, w, z);
                u = float4(x4[xb+4]); v = float4(x4[xb+5]);
                w = float4(x4[xb+6]); z = float4(x4[xb+7]);
                sum0 += mg_dot16_int4_hoisted_q(q0.z, q0.w, sc0, b0, u, v, w, z);
                sum1 += mg_dot16_int4_hoisted_q(q1.z, q1.w, sc1, b1, u, v, w, z);
            }
        }
    } else if (bsRoute == bsExchangeWord) {
        // Exchange and consume eight symbols at a time. All lanes shuffle
        // even on the odd final tile where only half can use the result.
        for (uint i = 0; i < tiles; i += 2u) {
            const uint t = pair * tiles + i;
            const BsLane left = bs_prepare(index, t, lane);
            BsLane right{};
            if (i + 1u < tiles) right = bs_prepare(index, t + 1u, lane);
            const bool valid = i + lane / 16u < tiles;
            const uint block = i * 16u + lane;
            float2 s0 = float2(0), s1 = float2(0);
            if (valid) {
                s0 = float2(so[row0 * (p.K / 256u) + block / 8u]);
                s1 = float2(so[row1 * (p.K / 256u) + block / 8u]);
            }
            float partial0 = 0, partial1 = 0;
            #pragma unroll
            for (uint g = 0; g < 4; ++g) {
                const uint a = bs_word(left, g, lut);
                const uint b = i + 1u < tiles ? bs_word(right, g, lut) : 0u;
                const uint mine = lane < 16u ? a : b;
                const uint peer = simd_shuffle_xor(lane < 16u ? b : a, 16u);
                const uint q0 = lane < 16u ? mine : peer;
                const uint q1 = lane < 16u ? peer : mine;
                if (valid) {
                    if (bsAudit) {
                        auto dst = reinterpret_cast<device uint*>(trace_q);
                        dst[4u * (row0 * (p.K / 32u) + block) + g] = q0;
                        dst[4u * (row1 * (p.K / 32u) + block) + g] = q1;
                    }
                    bs_consume(q0, s0, x4 + 8u * block + 2u * g, g, partial0, sum0);
                    bs_consume(q1, s1, x4 + 8u * block + 2u * g, g, partial1, sum1);
                }
            }
        }
    } else {
        // Each half of the SIMD group owns one row. Exchange the FP32
        // partials just once to restore the original lane order for simd_sum.
        const uint row = row0 + lane / 16u;
        for (uint i = 0; i < tiles; i += 2u) {
            const uint t = pair * tiles + i, block = i * 16u + (lane & 15u);
            bs_row(index, t, lane, so, x4, row, p.K, block, lut, bsAudit ? trace_q : nullptr, sum0);
            if (i + 1u < tiles)
                bs_row(index, t + 1u, lane, so, x4, row, p.K, block + 16u, lut,
                       bsAudit ? trace_q : nullptr, sum1);
        }
        const float mine = lane < 16u ? sum0 : sum1;
        const float peer = simd_shuffle_xor(lane < 16u ? sum1 : sum0, 16u);
        sum0 = lane < 16u ? mine : peer;
        sum1 = lane < 16u ? peer : mine;
    }
    sum0 = simd_sum(sum0) * p.gscale;
    sum1 = simd_sum(sum1) * p.gscale;
    if (lane == 0u) {
        y[row0] = bfloat(sum0);
        y[row1] = bfloat(sum1);
        if (bsAudit) {
            trace_y[row0] = sum0;
            trace_y[row1] = sum1;
        }
    }
}
