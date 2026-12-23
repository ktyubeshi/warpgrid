#pragma once

// Test-only G4 format for little-endian, row-major INT4 projections.
// A code stores its low two bits and bit 3. Bit 2 normally inverts bit 3.
// A four-bit exception mask flips bit 2 where needed in each group of
// four codes. An occupancy bit tells whether the mask is present.
//
// The caller checks the tensor types and lengths before scheduling work.
// Each input must provide n * (k / 2) readable bytes, low nibble first.
// Keep the inputs immutable. A worker owns a disjoint output region of
// max_bytes() bytes and packs and verifies one complete projection pair
// or one matrix. The caller joins all workers, propagates any failure,
// and publishes only verified results, including their readable guards.
// Keep each image unchanged until its last consumer finishes.

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace mg_g4 {
using std::size_t;
using std::uint8_t;
using std::uint32_t;

// The returned byte count includes this zero-filled tail. A consumer may
// read two consecutive 32-bit words even at an empty last stream.
inline constexpr size_t kGuardBytes = 16;

namespace detail {
using std::uint64_t;
static_assert(std::endian::native == std::endian::little);
constexpr size_t align16(size_t v) { return (v + 15) & ~size_t(15); }

struct Layout {
    size_t tiles, start, limit;
};

inline Layout layout(uint32_t n, uint32_t k, bool gate_up) {
    if (!n || (!gate_up && (n & 1u)) || !k || k % 512)
        throw std::invalid_argument("G4 shape");
    const uint64_t count = uint64_t(gate_up ? n : n / 2) * (k / 512);
    // For T tiles, the image starts with 384*T data bytes, then 32*T
    // occupancy bytes and T absolute uint32 word offsets. The exception
    // area starts on a 16-byte boundary. Each tile needs 0..128 bytes
    // rounded up to whole words. Empty streams can share an offset.
    // Keep byte offsets and the entire guarded allocation within uint32.
    if (count > (UINT32_MAX - kGuardBytes - 15) / 548u)
        throw std::length_error("G4 offset range");
    const size_t tiles = size_t(count);
    const size_t start = align16(420 * tiles);
    return {tiles, start, start + 128 * tiles + kGuardBytes};
}

inline bool overlaps(const uint8_t* a, size_t na, const uint8_t* b, size_t nb) {
    const auto x = reinterpret_cast<std::uintptr_t>(a);
    const auto y = reinterpret_cast<std::uintptr_t>(b);
    return x <= y ? y - x < na : x - y < nb;
}

template<class T> inline T load(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
inline void store(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }

// A nibble needs an exception when bits 2 and 3 agree (0..3 or 12..15).
// Gather the 16 one-bit predicates into four masks of four weights each.
inline uint32_t exceptions(uint64_t x) {
    x = ~(x ^ (x >> 1)) & 0x4444444444444444ull;
    x = ((x >> 2) | (x >> 5)) & 0x0303030303030303ull;
    x = (x | (x >> 6)) & 0x000f000f000f000full;
    x = (x | (x >> 12)) & 0x000000ff000000ffull;
    return uint32_t(x | (x >> 24)) & 65535u;
}

// A two-group entry removes empty nibbles and records the two occupancy
// bits and the number of payload bits. Join four entries per lane.
struct alignas(4) Entry { uint8_t data, mask, bits; };
inline constexpr auto pairs = [] {
    std::array<Entry, 256> t{};
    for (unsigned i = 0; i < 256; ++i) {
        unsigned a = (i & 15) != 0, b = i >= 16;
        t[i] = {uint8_t(a ? i : i >> 4), uint8_t(a + 2 * b), uint8_t(4 * (a + b))};
    }
    return t;
}();

// A tile holds 32 lanes of 32 codes. Two full tiles interleave their
// low words, sign words and occupancy bytes by lane. A single remaining
// tile uses two separate arrays for its low words. All exception streams
// follow tile order, then lane order.
template<bool Paired>
inline void tile(const uint8_t* first, const uint8_t* second, uint8_t* dst,
                 size_t tiles, size_t base, unsigned member, size_t& cursor) {
    uint8_t* planes = dst + 384 * base;
    uint8_t* mask = dst + 384 * tiles + 32 * base;
    store(dst + 416 * tiles + 4 * (base + member), uint32_t(cursor / 4));
    uint32_t carry = 0, bits = 0;
    for (unsigned half = 0; half < 2; ++half) {
        auto src = half ? second : first;
        for (unsigned j = 0; j < 16; ++j) {
            const unsigned lane = half * 16 + j;
            const unsigned z = Paired ? 2 * lane + member : lane;
            auto lo = planes + (Paired ? 8 : 4) * z;
            const auto x = load<uint64_t>(src + 16 * j);
            const auto y = load<uint64_t>(src + 16 * j + 8);
            auto low = [](uint64_t v) {
                return (uint32_t(v) & 0x33333333u) | (uint32_t(v >> 30) & 0xccccccccu);
            };
            store(lo, low(x));
            store(lo + (Paired ? 4 : 128), low(y));
            // Interleave sign bits from four consecutive uint32 words.
            const uint32_t sign = (uint32_t(x >> 3)  & 0x11111111u)
                                | (uint32_t(x >> 34) & 0x22222222u)
                                | (uint32_t(y >> 1)  & 0x44444444u)
                                | (uint32_t(y >> 32) & 0x88888888u);
            store(planes + (Paired ? 512 : 256) + 4 * z, sign);
            const auto a = exceptions(x), b = exceptions(y);
            const Entry s = pairs[a & 255], t = pairs[a >> 8];
            const Entry u = pairs[b & 255], v = pairs[b >> 8];
            mask[z] = uint8_t(s.mask | (t.mask << 2) | (u.mask << 4) | (v.mask << 6));
            const unsigned n = s.bits + t.bits;
            const uint32_t data = (s.data | (uint32_t(t.data) << s.bits))
                                | ((u.data | (uint32_t(v.data) << u.bits)) << n);
            // bits is in 0..28 before appending at most 32 bits. Use a
            // wide accumulator so the whole-word shift is always defined.
            const uint64_t stream = carry | (uint64_t(data) << bits);
            bits += n + u.bits + v.bits;
            // At most one complete word per lane. An incomplete store is
            // overwritten by the next lane/tile or the final zero guard.
            store(dst + cursor, uint32_t(stream));
            cursor += (bits >> 5) * 4;
            carry = uint32_t(stream >> (bits & 32));
            bits &= 31;
        }
    }
    if (bits) {
        store(dst + cursor, carry);
        cursor += 4;
    }
}

// Each occupancy mask names eight groups. Cache the nibble count
// and the three later shifts in a single 32-bit register.
inline constexpr auto ranks = [] {
    std::array<uint32_t, 256> a{};
    for (unsigned mask = 0; mask < 256; ++mask) {
        a[mask] = std::popcount(mask);
        for (unsigned w = 1; w < 4; ++w)
            a[mask] |= uint32_t(4 * std::popcount(mask & ((1u << (2 * w)) - 1u))) << (8 * w);
    }
    return a;
}();

// Independent decoder table. Consume up to two nonzero masks and place
// exceptions in bit 2 of each of the eight reconstructed INT4 codes.
// A set top bit signals an occupied group with an illegal zero payload.
inline constexpr auto corrections = [] {
    std::array<uint32_t, 1024> table{};
    for (unsigned i = 0; i < table.size(); ++i) {
        unsigned in = i & 255;
        for (unsigned g = 0; g < 2; ++g) {
            if (!(i & (256u << g))) continue;
            if (!(in & 15)) table[i] |= 0x80000000u;
            for (unsigned bit = 0; bit < 4; ++bit)
                table[i] |= ((in >> bit) & 1u) << (16 * g + 4 * bit + 2);
            in >>= 4;
        }
    }
    return table;
}();

inline void zeros(const uint8_t* p, size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i)
        if (p[i]) throw std::runtime_error("G4 nonzero padding or guard");
}
} // namespace detail

// With one input (two == nullptr), pair adjacent rows of a single
// projection. With two inputs, pair the same row of Gate and Up. In
// both cases n is the row count of each individual input.
inline size_t max_bytes(uint32_t n, uint32_t k, bool gate_up) {
    return detail::layout(n, k, gate_up).limit;
}

// Use pack and verify separately to time each step. The normal entry
// point is pack_checked. A packed result alone has not been validated.
// The CPU accepts unaligned byte buffers. The caller must satisfy the
// consumer's alignment rules when binding the image.
inline size_t pack(const uint8_t* one, const uint8_t* two, uint32_t n, uint32_t k,
                   uint8_t* dst, size_t cap) {
    using namespace detail;
    const auto f = layout(n, k, two != nullptr);
    const size_t stride = k / 2;
    const size_t bytes = size_t(n) * stride;
    if (!one || !dst || cap < f.limit || overlaps(one, bytes, dst, f.limit)
        || (two && overlaps(two, bytes, dst, f.limit)))
        throw std::invalid_argument("G4 source, destination or capacity");
    size_t cursor = f.start;
    std::memset(dst + 420 * f.tiles, 0, cursor - 420 * f.tiles);
    size_t tile_index = 0;
    for (size_t row = 0; row < n; row += two ? 1 : 2) {
        const auto a = one + row * stride;
        const auto b = two ? two + row * stride : a + stride;
        size_t col = 0;
        for (; col + 512 <= stride; col += 512, tile_index += 2) {
            tile<true>(a + col, a + col + 256, dst, f.tiles, tile_index, 0, cursor);
            tile<true>(b + col, b + col + 256, dst, f.tiles, tile_index, 1, cursor);
        }
        // A final 512-column tile contains 16 lanes from each row.
        if (col < stride)
            tile<false>(a + col, b + col, dst, f.tiles, tile_index++, 0, cursor);
    }
    const auto end = align16(cursor) + kGuardBytes;
    std::memset(dst + cursor, 0, end - cursor);
    return end;
}

// Decode every uint32, comparing directly with the two original row views.
// Derive input addresses from tile/lane coordinates, independent of pack().
// size is the exact return value of pack(), including its zero guard.
inline void verify(const uint8_t* one, const uint8_t* two, uint32_t n, uint32_t k,
                   const uint8_t* src, size_t size) {
    using namespace detail;
    const auto f = layout(n, k, two != nullptr);
    const size_t bytes = size_t(n) * (k / 2);
    if (!one || !src || size < f.start + kGuardBytes || size > f.limit || size % 16
        || overlaps(one, bytes, src, size) || (two && overlaps(two, bytes, src, size)))
        throw std::invalid_argument("G4 source or size");
    zeros(src, 420 * f.tiles, f.start);
    size_t cursor = f.start;
    const unsigned cols = k / 512;
    for (size_t t = 0; t < f.tiles; ++t) {
        if (load<uint32_t>(src + 416 * f.tiles + 4 * t) != cursor / 4)
            throw std::runtime_error("G4 side offset");
        const unsigned j = unsigned(t % cols);
        // A full pair consumes 1024 columns. Only the final tile can stand alone.
        const bool pair = (j | 1u) < cols;
        const size_t first = pair ? t - (j & 1u) : t;
        const auto data = src + 384 * first;
        const auto occ = src + 384 * f.tiles + 32 * first;
        unsigned used = 0;
        uint32_t mismatch = 0;
        for (unsigned lane = 0; lane < 32; ++lane) {
            const unsigned z = pair ? 2 * lane + (j & 1u) : lane;
            const unsigned which = pair ? (j & 1u) : lane / 16;
            const size_t row = two ? t / cols : 2 * (t / cols) + which;
            const size_t column = (j / 2) * 512 + 16 * (pair ? lane : lane % 16);
            const auto input = (two && which ? two : one) + row * (k / 2) + column;
            const auto low = data + (pair ? 8 : 4) * z;
            const auto sign = load<uint32_t>(data + (pair ? 512 : 256) + 4 * z);
            const unsigned mask = occ[z];
            if (cursor + used / 2 > size - kGuardBytes)
                throw std::runtime_error("G4 side overrun");
            // The 8-byte read can begin at the first guard byte. The
            // occupancy and rank tables select only live payload bits.
            const uint32_t side = uint32_t(load<uint64_t>(src + cursor + used / 2)
                                         >> (4 * (used & 1)));
            const auto rank = ranks[mask];
            used += rank & 255;
            for (unsigned w = 0; w < 4; ++w) {
                const auto v = load<uint32_t>(low + (pair ? 4 : 128) * (w / 2));
                const auto lo = (v >> (2 * (w & 1))) & 0x33333333u;
                const auto hi = 0x44444444u + (((sign >> w) & 0x11111111u) << 2);
                const unsigned kind = (mask >> (2 * w)) & 3u;
                const auto shift = w ? ((rank >> (8 * w)) & 255) : 0;
                const auto fix = corrections[kind * 256 + ((side >> shift) & 255u)];
                mismatch |= (lo | (hi ^ fix)) ^ load<uint32_t>(input + 4 * w);
                mismatch |= fix & 0x80000000u;
            }
        }
        cursor += 4 * ((used + 7) / 8);
        if (cursor > size - kGuardBytes)
            throw std::runtime_error("G4 truncated side stream");
        const unsigned tail = 4 * (used & 7);
        if (tail && (load<uint32_t>(src + cursor - 4) >> tail))
            throw std::runtime_error("G4 side padding");
        if (mismatch) throw std::runtime_error("G4 INT4 mismatch or empty exception");
    }
    if (align16(cursor) + kGuardBytes != size) throw std::runtime_error("G4 trailing data");
    zeros(src, cursor, size);
}

// No heap allocation on success. Only the returned prefix is valid.
// Discard the entire destination on any failure.
inline size_t pack_checked(const uint8_t* one, const uint8_t* two, uint32_t n, uint32_t k,
                           uint8_t* dst, size_t cap) {
    const size_t size = pack(one, two, n, k, dst, cap);
    verify(one, two, n, k, dst, size);
    return size;
}
} // namespace mg_g4
