// Test-only companion library. A is loaded from the normal WarpGrid metallib.
#include "models/muse_glimmer/metal/kernels.metal"
#include "mg_huff_oracle.inc"

constant uint huBits [[function_constant(24)]];
constant bool huStage [[function_constant(25)]];
constant bool huLocal [[function_constant(26)]];
constant bool huRaw [[function_constant(27)]];
constant uint huUnit [[function_constant(28)]];
constant bool huDump [[function_constant(29)]];

constant uchar huLengths[16] = {3,3,3,4,4,5,6,6,7,7,6,5,4,4,3,3};

struct HuStream {
    uint offset, size, center;
};

// Tightly packed three-word entries, never uint3 with a 16-byte stride.
// A SIMD group starts on a tile boundary for both supported unit sizes.
inline HuStream hu_stream(device const uint* table, uint tile, uint lane, uint unit) {
    uint streams = 1024u / unit, s = lane % streams;
    uint a = table[3u * tile + 1u], b = table[3u * tile + 2u];
    uint center = (a >> (4u * (s * unit / 256u))) & 15u;
    uint bit = s * (unit == 64u ? 3u : 5u);
    uint digits = bit >= 16u ? (b >> (bit - 16u)) : (((a >> 16) | (b << 16)) >> bit);
    uint size = unit / 2u - (digits & (unit == 64u ? 7u : 31u));
    uint scan = simd_prefix_exclusive_sum(size);
    uint offset = scan - simd_shuffle(scan, lane - s);
    return {offset, size, center};
}

inline uint hu_lut_bytes() { return !huLocal ? 0u : (1u << huBits) * (huBits == 7u ? 1u : 2u); }

inline void hu_init(constant const uchar* lut, threadgroup uchar* scratch, uint tid) {
    if (huLocal) {
        for (uint i = tid; i < hu_lut_bytes(); i += 128u) scratch[i] = lut[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Copy exactly the interval [offset, next). The last tile ends at p.total.
// All lanes participate even when the second tile of a pair is absent.
inline void hu_stage_tile(device const uint* dir, uint t, uint tiles, uint total,
                          threadgroup uchar* dst, uint lane) {
    const uint first = dir[t * 3u];
    const uint next = t + 1u < tiles ? dir[t * 3u + 3u] : total;
    if (16u * lane < next - first)
        reinterpret_cast<threadgroup uint4*>(dst)[lane] =
            reinterpret_cast<device const uint4*>(dir + first / 4u)[lane];
}

struct HuReader {
    // Top-aligned bit reservoir. The final partial symbol group can contain
    // zero-padded lookahead, but only consumed bits count towards position.
    uint head, left, pos, carry, extra, steps, used;
};

template <class Ptr>
inline uint hu_le(Ptr p, uint at) {
    return uint(p[at]) | (uint(p[at+1]) << 8) | (uint(p[at+2]) << 16) | (uint(p[at+3]) << 24);
}

template <class Ptr>
inline uint hu_word(thread HuReader& r, Ptr src, uint size, uint center, uint remaining,
                    constant const uchar* lut, threadgroup const uchar* local) {
    uint q = r.carry;
    uint n = r.extra;
    while (n < 8u) {
        if (r.left < huBits) {
            uint hi = r.pos < size ? src[r.pos] : 0u;
            uint lo = r.pos + 1u < size ? src[r.pos + 1u] : 0u;
            r.head |= ((hi << 8) | lo) << (16u - r.left);
            r.left += 16u;
            r.pos += 2u;
        }
        const uint i = r.head >> (32u - huBits);
        uint symbols, count, used;
        if (huBits == 7u) {
            const uint e = huLocal ? local[i] : lut[i];
            symbols = e & 15u;
            count = 1u;
            used = e >> 4;
        } else {
            const uint e = huLocal ? reinterpret_cast<threadgroup const ushort*>(local)[i]
                                   : reinterpret_cast<constant const ushort*>(lut)[i];
            if (huBits == 8u) {
                count = 1u + ((e >> 8) & 1u);
                symbols = e & (count == 1u ? 15u : 255u);
                used = e >> 9;
            } else {
                uint m = e >> 12;
                count = 1u + uint(m >= 4u) + uint(m >= 9u);
                used = m + 4u - 2u * (count - 1u);
                symbols = e & 4095u;
            }
            if (n + count > remaining) {
                count = remaining - n;
                used = huLengths[symbols & 15u];
                if (count == 2u) used += huLengths[(symbols >> 4) & 15u];
            }
        }
        r.head <<= used;
        r.left -= used;
        r.used += used;
        r.steps++;
        q |= symbols << (4u * n);
        n += count;
        // Preserve up to two nibbles for the next word. This shift is at
        // most 12, including the exact word boundary.
        r.carry = symbols >> (4u * (count - (n > 8u ? n - 8u : 0u)));
    }
    r.extra = n - 8u;
    // Parallel modulo-16 addition with each high bit handled independently.
    const uint c = center * 0x11111111u;
    return ((q & 0x77777777u) + (c & 0x77777777u)) ^ ((q ^ c) & 0x88888888u);
}

template <class Ptr>
inline uint4 hu_group(thread HuReader& r, Ptr ptr, HuStream h, uint unit, uint group,
                      constant const uchar* lut, threadgroup const uchar* local) {
    if (h.size == unit / 2u) {
        uint i = 16u * group;
        return uint4(hu_le(ptr, i), hu_le(ptr, i+4), hu_le(ptr, i+8), hu_le(ptr, i+12));
    }
    uint4 q;
    for (uint j = 0; j < 4; ++j)
        q[j] = hu_word(r, ptr, h.size, h.center, unit - 32u * group - 8u * j, lut, local);
    return q;
}

// C. Full raw word image plus bit counts in diagnostics. Timed runs retain
// a SIMD checksum so the compiler cannot erase reconstruction.
kernel void mg_huff_expand(device const uint* dir [[buffer(0)]],
                           constant const uchar* lut [[buffer(1)]],
                           device uint* out [[buffer(2)]],
                           device uint2* audit [[buffer(3)]],
                           constant uint4& p [[buffer(4)]],
                           threadgroup uchar* mem [[threadgroup(0)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint gid [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    hu_init(lut, mem, tid);
    const uint tiles = p.x, k = p.y, total = p.z;
    const uint streams = 1024u / huUnit, tile = gid / streams;
    const uint ntiles = 32u / streams;
    const uint first = (gid - lane) / streams;
    threadgroup uchar* base = mem + hu_lut_bytes() + (huStage ? sg * ntiles * 512u : 0u);
    if (huStage) {
        for (uint i = 0; i < ntiles && first + i < tiles; ++i)
            hu_stage_tile(dir, first + i, tiles, total, base + 512u * i, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    HuStream h = hu_stream(dir, min(tile, tiles - 1u), lane, huUnit);
    HuReader r = {};
    uint checksum = 0;
    if (tile < tiles) {
        const uint s = gid % streams;
        const uint row = (tile / (k / 512u)) * 2u + s / (streams / 2u);
        const uint pr = row * (k / 32u) + tile % (k / 512u) * 16u + s % (streams / 2u) * (huUnit / 32u);
        for (uint j = 0; j < huUnit / 32u; ++j) {
            uint4 q;
            if (huStage)
                q = hu_group(r, base + (tile - first) * 512u + h.offset, h, huUnit, j, lut, mem);
            else
                q = hu_group(r, reinterpret_cast<device const uchar*>(dir) + dir[3u * tile] + h.offset,
                             h, huUnit, j, lut, mem);
            if (huDump) reinterpret_cast<device uint4*>(out)[pr + j] = q;
            else checksum += (q.x ^ q.z) + (q.y ^ q.w);
        }
        if (huDump) audit[gid] = uint2(r.steps, r.used);
    }
    if (!huDump) {
        const uint v = simd_sum(checksum);
        if (lane == 0u && first < tiles) out[gid / 32u] = v;
    }
}

inline uint4 hu_row(uint4 front, uint4 back, uint src, uint lane) {
    // Selection belongs to the receiver. Both halves are live on the sender.
    uint4 even = simd_shuffle(front, src);
    uint4 odd = simd_shuffle(back, src);
    return (lane & 1u) ? odd : even;
}

// B and D. Each SIMD group owns the original pair of output rows. The
// 32 streams of two adjacent 512-column tiles supply one dot iteration.
kernel void mg_huff_t1(device const bfloat* x [[buffer(0)]],
                       device const uint* dir [[buffer(1)]],
                       device const half2* so [[buffer(2)]],
                       device bfloat* y [[buffer(3)]],
                       constant MgNvfp4GemvParams& p [[buffer(4)]],
                       constant const uchar* lut [[buffer(5)]],
                       constant uint& total [[buffer(6)]],
                       device uint4* trace_q [[buffer(7), function_constant(huDump)]],
                       device float* trace_y [[buffer(8), function_constant(huDump)]],
                       threadgroup uchar* mem [[threadgroup(0)]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint tgid [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    hu_init(lut, mem, tid);
    const uint pair = tgid * 4u + sg, row0 = pair * 2u, row1 = row0 + 1u;
    if (row1 >= p.N) return;  // Whole SIMD group. No TG barriers below.
    const uint tiles = p.K / 512u, count = p.N / 2u * tiles;
    threadgroup uchar* base = mem + hu_lut_bytes() + (huStage ? sg * 1024u : 0u);
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);
    float sum0 = 0, sum1 = 0;
    for (uint i = 0; i < tiles; i += 2u) {
        const uint first = pair * tiles + i, tile = first + lane / 16u;
        const bool valid = i + lane / 16u < tiles;
        if (huStage) {
            if (i) simdgroup_barrier(mem_flags::mem_threadgroup);
            hu_stage_tile(dir, first, count, total, base, lane);
            if (i + 1u < tiles) hu_stage_tile(dir, first+1u, count, total, base+512, lane);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint4 q0 = {}, q1 = {};
        if (huRaw) {
            if (valid) {
                const uint index = lane % 16u;
                if (huStage) {
                    threadgroup const uint4* src =
                        reinterpret_cast<threadgroup const uint4*>(base + (lane / 16u) * 512u);
                    q0 = src[index];
                    q1 = src[index + 16u];
                } else {
                    device const uint4* src = reinterpret_cast<device const uint4*>(dir + dir[3u * tile] / 4u);
                    q0 = src[index];
                    q1 = src[index + 16u];
                }
            }
        } else {
            HuStream h = hu_stream(dir, valid ? tile : first, lane, 64u);
            uint4 lo = {}, hi = {};
            if (valid) {
                HuReader r = {};
                if (huStage) {
                    threadgroup const uchar* ptr = base + (lane / 16u) * 512u + h.offset;
                    lo = hu_group(r, ptr, h, 64u, 0u, lut, mem);
                    hi = hu_group(r, ptr, h, 64u, 1u, lut, mem);
                } else {
                    device const uchar* ptr = reinterpret_cast<device const uchar*>(dir) + dir[3u * tile] + h.offset;
                    lo = hu_group(r, ptr, h, 64u, 0u, lut, mem);
                    hi = hu_group(r, ptr, h, 64u, 1u, lut, mem);
                }
            }
            const uint src = 16u * (lane / 16u) + (lane % 16u) / 2u;
            q0 = hu_row(lo, hi, src, lane);
            q1 = hu_row(lo, hi, src + 8u, lane);
        }
        if (valid) {
            const uint pr = i * 16u + lane, xb = 8u * pr;
            if (huDump) {
                trace_q[row0 * (p.K / 32u) + pr] = q0;
                trace_q[row1 * (p.K / 32u) + pr] = q1;
            }
            float2 a = float2(so[row0 * (p.K >> 8) + (pr >> 3)]);
            float2 b = float2(so[row1 * (p.K >> 8) + (pr >> 3)]);
            const float b0 = a.y * a.x, b1 = b.y * b.x;
            const float sc0 = (kMgInt4Magic && kMgInt4SubnormAlu) ? a.x * 16777216.0f : a.x;
            const float sc1 = (kMgInt4Magic && kMgInt4SubnormAlu) ? b.x * 16777216.0f : b.x;
            float4 u = float4(x4[xb]), v = float4(x4[xb+1]), w = float4(x4[xb+2]), z = float4(x4[xb+3]);
            sum0 += mg_dot16_int4_hoisted_q(q0.x, q0.y, sc0, b0, u, v, w, z);
            sum1 += mg_dot16_int4_hoisted_q(q1.x, q1.y, sc1, b1, u, v, w, z);
            u = float4(x4[xb+4]); v = float4(x4[xb+5]); w = float4(x4[xb+6]); z = float4(x4[xb+7]);
            sum0 += mg_dot16_int4_hoisted_q(q0.z, q0.w, sc0, b0, u, v, w, z);
            sum1 += mg_dot16_int4_hoisted_q(q1.z, q1.w, sc1, b1, u, v, w, z);
        }
    }
    sum0 = simd_sum(sum0) * p.gscale;
    sum1 = simd_sum(sum1) * p.gscale;
    if (lane == 0u) {
        y[row0] = bfloat(sum0);
        y[row1] = bfloat(sum1);
        if (huDump) {
            trace_y[row0] = sum0;
            trace_y[row1] = sum1;
        }
    }
}
