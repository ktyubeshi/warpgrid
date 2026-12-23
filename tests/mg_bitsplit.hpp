#pragma once

// D5 Planes for the M=1 INT4 Down experiment. Input is row-major, low
// nibble first. Each tile contains two rows of 512 symbols, in row order.
// The 8-byte little-endian index entry stores an absolute byte offset and
// a descriptor: four 4-bit centers, a raw flag, an 11-bit A count, 4 zeros.
// Tiles start on 16-byte boundaries. Scale and offset data stay unchanged.
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace mg_bitsplit {

using std::size_t;
using std::uint8_t;
using std::uint32_t;

inline constexpr size_t kGuardBytes = 16;

struct Packed {
    std::vector<uint8_t> bytes;  // Includes the final readable guard.
    uint32_t rows = 0, k = 0, tiles = 0, raw = 0;  // raw counts whole tiles.
    size_t logical_size() const noexcept {
        return bytes.size() < kGuardBytes ? 0 : bytes.size() - kGuardBytes;
    }
};

namespace detail {

inline void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(what);
}

inline uint32_t tile_count(const uint8_t* src, size_t size, uint32_t rows, uint32_t k) {
    require(rows >= 2 && rows <= 6656 && rows % 2 == 0 &&
            k && k <= 19968 && k % 512 == 0, "invalid Down shape");
    // Even an all-raw matrix, its index and guard fit 32-bit GPU offsets.
    require(src && size == rows * k / 2, "invalid packed INT4 source");
    return uint32_t(size / 512);
}

inline size_t index_bytes(uint32_t tiles) { return ((tiles + 1) / 2) * 16; }

inline const uint8_t* group(const uint8_t* src, uint32_t k, uint32_t tile, unsigned g) {
    const size_t row = 2 * (tile / (k / 512)) + g / 2;
    const size_t col = 512 * (tile % (k / 512)) + 256 * (g % 2);
    return src + row * (k / 2) + col / 2;
}

inline uint32_t load(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline void store(uint8_t* p, uint32_t x) {
    for (unsigned i = 0; i < 4; ++i) p[i] = uint8_t(x >> (8 * i));
}

// One A bit or three B bits, least significant bit first.
inline void put(uint8_t* p, unsigned bit, unsigned value, unsigned width) {
    const unsigned shift = bit % 8;
    p[bit / 8] |= uint8_t(value << shift);
    if (shift + width > 8) p[bit / 8 + 1] |= uint8_t(value >> (8 - shift));
}

inline unsigned get(const uint8_t* p, unsigned bit, unsigned width) {
    const unsigned shift = bit % 8;
    unsigned v = p[bit / 8] >> shift;
    if (shift + width > 8) v |= unsigned(p[bit / 8 + 1]) << (8 - shift);
    return v & ((1u << width) - 1);
}

inline unsigned center(const uint8_t* p) {
    unsigned sum = 128;
    for (unsigned i = 0; i < 128; ++i) sum += (p[i] & 15) + (p[i] >> 4);
    return sum / 256;
}

// Ranks enumerate deltas 0, -1, +1, -2, +2, ..., +7, -8 modulo 16.
inline unsigned rank(unsigned q, unsigned c) {
    const unsigned d = (q - c) & 15;
    return d < 8 ? 2 * d : 31 - 2 * d;
}

inline unsigned tile_bytes(unsigned bits) { return 16 * ((bits + 127) / 128); }

// Three 1024-bit planes (low, middle, high) encode the tag. Ranks 0..4
// need no extra bits. Tags 5/6 consume one A bit and tag 7 consumes a B
// triple. All A bits precede the packed triples, with no byte gap.
inline void planes(uint8_t* p, const uint8_t* ranks, unsigned a_count) {
    unsigned a = 3072, b = a + a_count;
    for (unsigned i = 0; i < 1024; ++i) {
        const unsigned r = ranks[i];
        const unsigned tag = r < 5 ? r : r < 9 ? 5 + (r - 5) / 2 : 7;
        for (unsigned j = 0; j < 3; ++j)
            p[128 * j + i / 8] |= uint8_t(((tag >> j) & 1) << (i % 8));
        if (tag == 7) {
            put(p, b, r - 9, 3);
            b += 3;
        } else if (tag >= 5) {
            put(p, a++, (r - 5) & 1, 1);
        }
    }
}

inline void check_tile(const uint8_t* p, unsigned length, uint32_t desc,
                       const uint8_t* src, uint32_t k, uint32_t tile) {
    const bool raw = (desc >> 16) & 1;
    const unsigned count = desc >> 17;
    unsigned a_count = 0, b_count = 0;
    if (!raw) {
        // Validate both stream lengths before reading either stream.
        for (unsigned i = 0; i < 128; ++i) {
            const unsigned lo = p[i], mi = p[128 + i], hi = p[256 + i];
            a_count += std::popcount(hi & (lo ^ mi));
            b_count += std::popcount(hi & lo & mi);
        }
        const unsigned bits = 3072 + a_count + 3 * b_count;
        require(count == a_count && tile_bytes(bits) == length, "invalid D5 streams");
        for (unsigned i = bits; i < length * 8; ++i)
            require(!get(p, i, 1), "nonzero D5 padding");
    }

    unsigned a = 3072, b = a + count;
    for (unsigned g = 0; g < 4; ++g) {
        const auto* x = group(src, k, tile, g);
        const unsigned c = (desc >> (4 * g)) & 15;
        require(center(x) == c, "incorrect D5 center");
        if (raw) {
            require(!std::memcmp(x, p + 128 * g, 128), "raw INT4 mismatch");
            for (unsigned i = 0; i < 256; ++i) {
                const unsigned r = rank(x[i / 2] >> (4 * (i % 2)), c);
                a_count += r >= 5 && r < 9;
                b_count += r >= 9;
            }
            continue;
        }
        for (unsigned j = 0; j < 32; ++j) {
            const unsigned at = 32 * g + j;
            uint32_t word = 0;
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned tag = ((p[at] >> i) & 1) | (((p[128 + at] >> i) & 1) << 1) |
                                     (((p[256 + at] >> i) & 1) << 2);
                unsigned r = tag;
                if (tag == 7) {
                    r = 9 + get(p, b, 3);
                    require(r < 16, "reserved D5 triple");
                    b += 3;
                } else if (tag >= 5) {
                    r = 2 * tag - 5 + get(p, a++, 1);
                }
                const unsigned delta = (r >> 1) ^ (0u - (r & 1));
                word |= uint32_t((c + delta) & 15) << (4 * i);
            }
            require(word == load(x + 4 * j), "decoded INT4 mismatch");
        }
    }
    if (raw)
        require(count == a_count && a_count + 3 * b_count > 1024, "noncanonical raw tile");
    else
        require(a == 3072 + count && b == a + 3 * b_count, "D5 consumption mismatch");
}

inline void check_payload(const Packed& image, size_t length, const uint8_t* src, size_t size) {
    const auto tiles = tile_count(src, size, image.rows, image.k);
    size_t cursor = index_bytes(tiles);
    require(image.tiles == tiles && length >= cursor && length <= cursor + size &&
            length % 16 == 0 && length <= image.bytes.size(), "invalid D5 length");
    const auto* bytes = image.bytes.data();
    for (size_t i = 8 * tiles; i < cursor; ++i) require(!bytes[i], "nonzero index padding");
    uint32_t raw_tiles = 0;
    for (uint32_t t = 0; t < tiles; ++t) {
        const auto* entry = bytes + 8 * t;
        const uint32_t desc = load(entry + 4);
        const bool raw = (desc >> 16) & 1;
        const size_t end = t + 1 == tiles ? length : load(entry + 8);
        require(load(entry) == cursor && (desc >> 17) <= 1024, "invalid D5 index");
        require(end <= length && end % 16 == 0 && end >= cursor + (raw ? 512 : 384) &&
                end <= cursor + 512, "invalid D5 span");
        check_tile(bytes + cursor, unsigned(end - cursor), desc, src, image.k, t);
        raw_tiles += raw;
        cursor = end;
    }
    require(raw_tiles == image.raw, "wrong raw tile count");
}

} // namespace detail

// Call once when preparing the original packed INT4 matrix. Validation
// compares every word before any guard bytes are made available.
inline Packed encode(const uint8_t* src, size_t size, uint32_t rows, uint32_t k) {
    const auto tiles = detail::tile_count(src, size, rows, k);
    Packed image{{}, rows, k, tiles, 0};
    size_t cursor = detail::index_bytes(tiles);
    image.bytes.reserve(cursor + size + kGuardBytes);
    image.bytes.resize(cursor + size);
    for (uint32_t t = 0; t < tiles; ++t) {
        uint8_t ranks[1024];
        uint32_t centers = 0, a = 0, b = 0;
        for (unsigned g = 0; g < 4; ++g) {
            const auto* x = detail::group(src, k, t, g);
            const unsigned c = detail::center(x);
            centers |= uint32_t(c) << (4 * g);
            for (unsigned i = 0; i < 256; ++i) {
                const unsigned r = detail::rank(x[i / 2] >> (4 * (i % 2)), c);
                ranks[256 * g + i] = uint8_t(r);
                a += r >= 5 && r < 9;
                b += r >= 9;
            }
        }
        const unsigned bits = 3072 + a + 3 * b;
        const bool raw = bits > 4096;
        auto* entry = image.bytes.data() + 8 * t;
        detail::store(entry, uint32_t(cursor));
        detail::store(entry + 4, centers | (uint32_t(raw) << 16) | (a << 17));
        auto* p = image.bytes.data() + cursor;
        if (raw) {
            for (unsigned g = 0; g < 4; ++g)
                std::memcpy(p + 128 * g, detail::group(src, k, t, g), 128);
            cursor += 512;
            ++image.raw;
        } else {
            detail::planes(p, ranks, a);
            cursor += detail::tile_bytes(bits);
        }
    }
    image.bytes.resize(cursor);
    detail::check_payload(image, cursor, src, size);
    // A zero-width final field may still cause a four-word aligned read
    // beginning exactly at tile end. Earlier tiles overlap the next tile.
    image.bytes.resize(cursor + kGuardBytes, 0);
    return image;
}

// Optional diagnostic for tests. encode() already checked the full image.
inline void verify(const Packed& image, const uint8_t* src, size_t size) {
    const size_t n = image.logical_size();
    detail::check_payload(image, n, src, size);
    for (size_t i = n; i < image.bytes.size(); ++i)
        detail::require(!image.bytes[i], "nonzero D5 guard");
}

} // namespace mg_bitsplit
