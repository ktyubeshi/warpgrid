#pragma once

// Reversible INT4 weight layout for the 2-row, 512-column Huff64/Huff256
// experiment. Source bytes are row-major, low nibble first. The byte vector
// starts with 12 bytes per tile, then aligned payloads. Offsets are absolute
// within that vector. Metadata is kept separately, never written as a struct.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace mg_huff {

inline constexpr uint32_t kLayoutVersion = 1;
inline constexpr uint32_t kCodebookId = 1;

struct Packed {
    std::vector<uint8_t> bytes;
    uint64_t raw = 0;  // Number of streams stored as original nibbles.
    uint32_t rows = 0;
    uint32_t k = 0;
    uint32_t unit = 0;
    uint32_t version = kLayoutVersion;
    uint32_t codebook = kCodebookId;
};

namespace detail {

inline constexpr uint8_t lengths[16] = {3,3,3,4,4,5,6,6,7,7,6,5,4,4,3,3};

struct Pair {
    uint16_t code;
    uint8_t bits;
};

struct Tables {
    uint8_t first[128]{};
    uint16_t multi[1024]{};
    Pair pairs[16][256]{};

    constexpr Tables() {
        unsigned code[16]{};
        unsigned v = 0;
        for (unsigned n = 3; n <= 7; ++n) {
            for (unsigned s = 0; s < 16; ++s) {
                if (lengths[s] != n) continue;
                code[s] = v >> (7 - n);
                for (unsigned j = 0; j < (1u << (7 - n)); ++j) first[v++] = uint8_t(s);
            }
        }
        if (v != 128) throw "incomplete codebook";
        for (unsigned key = 0; key < 1024; ++key) {
            unsigned bits = 0, count = 0, symbols = 0;
            while (count < 3) {
                const unsigned s = first[((key << bits) & 1023) >> 3];
                if (bits + lengths[s] > 10) break;
                symbols |= s << (4 * count++);
                bits += lengths[s];
            }
            const unsigned m = bits + 2 * count - 6;
            if (m > 10) throw "invalid 10-bit lookup";
            multi[key] = uint16_t((m << 12) | symbols);
        }
        for (unsigned c = 0; c < 16; ++c) {
            for (unsigned x = 0; x < 256; ++x) {
                const unsigned a = (x - c) & 15, b = ((x >> 4) - c) & 15;
                pairs[c][x] = {uint16_t((code[a] << lengths[b]) | code[b]),
                               uint8_t(lengths[a] + lengths[b])};
            }
        }
    }
};

inline constexpr Tables tables{};

inline void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

inline uint64_t align16(uint64_t n) { return (n + 15) & ~uint64_t(15); }

struct Layout {
    size_t tiles, base, limit;
    unsigned width, raw_bytes, min_bytes;
};

inline Layout layout(const uint8_t* src, size_t size, uint32_t rows, uint32_t k, uint32_t unit) {
    require(rows >= 2 && rows <= 6656 && rows % 2 == 0 && k && k % 512 == 0, "invalid INT4 shape");
    require(unit == 64 || unit == 256, "unsupported Huffman unit");
    const uint64_t bytes = uint64_t(rows) * k / 2;
    const uint64_t tiles = bytes / 512;
    const uint64_t base = align16(12 * tiles);
    // Even the all-raw result must be addressable by the shader.
    require(base + bytes <= std::numeric_limits<uint32_t>::max() &&
            base + bytes <= std::numeric_limits<size_t>::max(), "INT4 tensor exceeds offset range");
    require(src && size == bytes, "invalid INT4 source span");
    return {size_t(tiles), size_t(base), size_t(base + bytes),
            unit == 64 ? 3u : 5u, unit / 2, unit == 64 ? 25u : 98u};
}

inline const uint8_t* group(const uint8_t* src, size_t t, unsigned j, uint32_t k) {
    // Order: both 256-symbol halves of row 0, then both halves of row 1.
    return src + (t / (k / 512)) * k + (t % (k / 512)) * 256
               + (j / 2) * size_t(k / 2) + (j % 2) * 128;
}

inline unsigned center(const uint8_t* p) {
    unsigned sum = 128;
    for (unsigned i = 0; i < 128; ++i) sum += (p[i] & 15) + (p[i] >> 4);
    return sum >> 8;
}

inline void store(uint8_t* p, uint64_t value, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i) p[i] = uint8_t(value >> (8 * i));
}

inline uint64_t load(const uint8_t* p, unsigned bytes) {
    uint64_t value = 0;
    for (unsigned i = 0; i < bytes; ++i) value |= uint64_t(p[i]) << (8 * i);
    return value;
}

// Four source bytes produce at most 56 bits. With the previous remainder
// this keeps the accumulator below 64 bits. Only the scratch area is
// over-written in whole words. Never read or write across a stored stream.
inline unsigned pack_stream(uint8_t* dst, const uint8_t* src, unsigned c, const Layout& l) {
    uint8_t tmp[128 + 8];
    uint64_t bits = 0;
    unsigned buffered = 0, pos = 0;
    const Pair* pairs = tables.pairs[c];
    for (unsigned i = 0; i < l.raw_bytes; i += 4) {
        for (unsigned j = 0; j < 4; ++j) {
            const Pair x = pairs[src[i+j]];
            bits = (bits << x.bits) | x.code;
            buffered += x.bits;
        }
        const uint64_t word = bits << (64 - buffered);
        for (unsigned j = 0; j < 8; ++j) tmp[pos+j] = uint8_t(word >> (56 - 8*j));
        pos += buffered / 8;
        buffered %= 8;
        if (pos >= l.raw_bytes) break;
    }
    if (buffered && pos < l.raw_bytes) tmp[pos++] = uint8_t(bits << (8-buffered));
    if (pos >= l.raw_bytes) {
        std::memcpy(dst, src, l.raw_bytes);
        return l.raw_bytes;
    }
    std::memcpy(dst, tmp, pos);
    const unsigned size = std::max(pos, l.min_bytes);
    std::memset(dst+pos, 0, size-pos);
    return size;
}

inline void zeroes(const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) require(p[i] == 0, "nonzero Huffman padding");
}

inline void check_stream(const uint8_t* p, unsigned size, const uint8_t* src,
                         unsigned c, const Layout& l) {
    if (size == l.raw_bytes) {
        require(std::memcmp(p, src, size) == 0, "raw INT4 mismatch");
        unsigned bits = 0;
        for (unsigned i = 0; i < size; ++i) bits += tables.pairs[c][src[i]].bits;
        require((bits+7)/8 >= size, "unnecessary raw stream");
        return;
    }

    // Zero-extend the last lookahead locally. With a 10-bit table a lookup
    // can cross two byte boundaries, even for the final single symbol.
    const unsigned symbols = 2*l.raw_bytes;
    unsigned bit = 0;
    for (unsigned i = 0; i < symbols; ) {
        const unsigned off = bit / 8;
        require(off < size, "truncated Huffman stream");
        const unsigned word = (unsigned(p[off]) << 16) |
            (off+1 < size ? unsigned(p[off+1]) << 8 : 0) |
            (off+2 < size ? unsigned(p[off+2]) : 0);
        const unsigned e = tables.multi[(word >> (14 - bit%8)) & 1023];
        const unsigned m = e >> 12;
        const unsigned count = 1 + unsigned(m >= 4) + unsigned(m >= 9);
        const unsigned take = std::min(count, symbols-i);
        if (take == count) {
            bit += m + 6 - 2 * count;
        } else {
            bit += lengths[e & 15];
            if (take == 2) bit += lengths[(e >> 4) & 15];
        }
        // Center even and odd nibbles separately to prevent carry between
        // symbols. Compare only the consumed nibbles to the source.
        const unsigned restored = (((e & 0xf0f) + c * 0x101) & 0xf0f) |
                                  (((e & 0x0f0) + c * 0x010) & 0x0f0);
        const unsigned j = i / 2;
        const unsigned original = src[j] | (j+1 < l.raw_bytes ? unsigned(src[j+1]) << 8 : 0);
        const unsigned mask = (1u << (4*take)) - 1;
        require(((restored ^ (original >> (4*(i%2)))) & mask) == 0, "decoded INT4 mismatch");
        i += take;
    }
    require(bit <= size*8 && std::max(l.min_bytes, (bit+7)/8) == size, "noncanonical stream length");
    if (bit%8) require((p[bit/8] & ((1u << (8-bit%8))-1)) == 0, "nonzero Huffman tail bits");
    const unsigned used = (bit+7)/8;
    zeroes(p+used, size-used);
}

} // namespace detail

inline Packed encode(const uint8_t* src, size_t size, uint32_t rows, uint32_t k, uint32_t unit) {
    const auto l = detail::layout(src, size, rows, k, unit);
    Packed out;
    out.rows = rows;
    out.k = k;
    out.unit = unit;
    out.bytes.resize(l.limit);
    size_t cursor = l.base;
    for (size_t t = 0; t < l.tiles; ++t) {
        uint8_t* d = out.bytes.data() + 12*t;
        detail::store(d, cursor, 4);
        uint64_t savings = 0;
        unsigned shift = 0;
        for (unsigned j = 0; j < 4; ++j) {
            const uint8_t* x = detail::group(src, t, j, k);
            const unsigned c = detail::center(x);
            d[4+j/2] |= uint8_t(c << (4*(j%2)));
            for (unsigned b = 0; b < 128; b += l.raw_bytes) {
                const unsigned n = detail::pack_stream(out.bytes.data()+cursor, x+b, c, l);
                out.raw += n == l.raw_bytes;
                savings |= uint64_t(l.raw_bytes-n) << shift;
                shift += l.width;
                cursor += n;
            }
        }
        detail::store(d+6, savings, 6);
        cursor = size_t(detail::align16(cursor));
    }
    out.bytes.resize(cursor);
    return out;
}

// Check a derived tensor against its original packed INT4 byte span. Offsets
// are compared to a running cursor before use, never trusted as pointers.
// The caller must also check external tensor identity and expected dimensions.
inline void verify(const Packed& p, const uint8_t* src, size_t size) {
    using detail::require;
    require(p.version == kLayoutVersion && p.codebook == kCodebookId, "unknown weight codec");
    const auto l = detail::layout(src, size, p.rows, p.k, p.unit);
    require(p.bytes.size() >= l.base && p.bytes.size() <= l.limit && p.bytes.size()%16 == 0,
            "invalid tensor length");
    const uint8_t* data = p.bytes.data();
    detail::zeroes(data+12*l.tiles, l.base-12*l.tiles);
    size_t cursor = l.base;
    uint64_t raw = 0;
    for (size_t t = 0; t < l.tiles; ++t) {
        const uint8_t* d = data + 12*t;
        require(detail::load(d, 4) == cursor, "invalid tile offset");
        uint64_t savings = detail::load(d+6, 6);
        for (unsigned j = 0; j < 4; ++j) {
            const uint8_t* x = detail::group(src, t, j, p.k);
            const unsigned c = (d[4+j/2] >> (4*(j%2))) & 15;
            require(c == detail::center(x), "incorrect INT4 center");
            for (unsigned b = 0; b < 128; b += l.raw_bytes) {
                const unsigned n = l.raw_bytes - unsigned(savings & ((1u << l.width)-1));
                savings >>= l.width;
                require(n >= l.min_bytes && n <= p.bytes.size()-cursor, "invalid stream span");
                detail::check_stream(data+cursor, n, x+b, c, l);
                raw += n == l.raw_bytes;
                cursor += n;
            }
        }
        require(savings == 0, "reserved directory bits");
        const size_t end = size_t(detail::align16(cursor));
        require(end <= p.bytes.size(), "missing tile padding");
        detail::zeroes(data+cursor, end-cursor);
        cursor = end;
    }
    require(cursor == p.bytes.size() && raw == p.raw, "incorrect final length or raw count");
}

// GPU byte layout. The 8-bit reference stores its speculative second
// symbol even when bit 8 says that only the first symbol is available.
inline std::vector<uint8_t> lut(unsigned bits) {
    detail::require(bits == 7 || bits == 8 || bits == 10, "unsupported Huffman lookahead");
    std::vector<uint8_t> out((1u << bits) * (bits == 7 ? 1 : 2));
    for (unsigned i = 0; i < (1u << bits); ++i) {
        const unsigned a = detail::tables.first[i >> (bits-7)];
        const unsigned n = detail::lengths[a];
        if (bits == 7) {
            out[i] = uint8_t(a | (n << 4));
        } else if (bits == 8) {
            const unsigned b = detail::tables.first[((i << n) & 255) >> 1];
            const unsigned total = n + detail::lengths[b];
            const unsigned e = a | (b << 4) | (total <= 8 ? 256 + (total << 9) : n << 9);
            detail::store(out.data()+2*i, e, 2);
        } else {
            detail::store(out.data()+2*i, detail::tables.multi[i], 2);
        }
    }
    return out;
}

} // namespace mg_huff
