#pragma once

// Lookup tables for the test-only D5 Down kernel. Each 4-symbol group
// chooses a disjoint pair of masks: A consumes one bit, B consumes three.
// Thus each symbol has 1 + 2 + 8 states and there are 11^4 dense records.
#include <bit>
#include <cstdint>
#include <vector>

namespace mg_bitsplit {
namespace detail {

inline std::vector<std::uint32_t> make_bitsplit_lut(bool direct) {
    using std::uint32_t;
    constexpr unsigned records = 11 * 11 * 11 * 11;
    const unsigned width = direct ? 8 : 4, lanes = 32 / width;
    std::vector<uint32_t> table(512 + (direct ? records : (records + 1) / 2));

    // Expand a tag plane to the low bits of four bytes or eight nibbles.
    for (unsigned key = 0; key < (1u << lanes); ++key)
        for (unsigned i = 0; i < lanes; ++i)
            table[key] |= uint32_t((key >> i) & 1) << (width * i);

    // Metadata packs a 16-bit record offset followed by A and B masks
    // of 4 and 12 bits. A occupies the low bits of the dense lookup key.
    uint32_t offset = 0;
    for (unsigned ma = 0; ma < 16; ++ma) {
        for (unsigned mb = 0; mb < 16; ++mb) {
            if (ma & mb) continue;
            const unsigned na = std::popcount(ma), nb = 3 * std::popcount(mb);
            const uint32_t am = (1u << na) - 1, bm = (1u << nb) - 1;
            table[256 + ma + 16 * mb] = offset | (am << 16) | (bm << 20);
            for (unsigned key = 0; key < (1u << (na + nb)); ++key) {
                unsigned a = key & am, b = key >> na;
                uint32_t patch = 0;
                for (unsigned i = 0; i < 4; ++i) {
                    uint32_t value = 0;
                    if ((ma >> i) & 1) {
                        // A zero bit selects the negative sign.
                        if (!(a & 1)) value = direct ? 0x80 : 8;
                        a >>= 1;
                    } else if ((mb >> i) & 1) {
                        // B deltas are -5,+5,-6,+6,-7,+7,-8. The base
                        // is +5. Slot 7 is reserved and rejected on load.
                        constexpr int delta[8] = {-5,5,-6,6,-7,7,-8,0};
                        const unsigned code = b & 7;
                        const auto correction = std::uint8_t(delta[code] - 5);
                        value = direct ? correction : (code == 7 ? 0 : correction & 15);
                        b >>= 3;
                    }
                    patch |= value << (width * i);
                }
                if (direct) table[512 + offset] = patch;
                else table[512 + offset / 2] |= patch << (16 * (offset & 1));
                ++offset;
            }
        }
    }
    return table;
}

} // namespace detail

// Routes 1..5 use 16-bit packed patches. Routes 6..8 use signed byte corrections.
inline std::vector<std::uint32_t> packed_lut() { return detail::make_bitsplit_lut(false); }
inline std::vector<std::uint32_t> direct_lut() { return detail::make_bitsplit_lut(true); }

// D5-9..15 keep the packed table's masks and corrections, widening each
// nibble to one byte. The final uint2 lookup expands an entire bit plane.
inline std::vector<std::uint32_t> byte_lut() {
    using std::uint32_t;
    constexpr unsigned records = 11 * 11 * 11 * 11;
    constexpr unsigned planes = 512 + records + 1; // one pad word to align uint2
    static_assert((planes + 512) * sizeof(uint32_t) <= 65536);
    const auto packed = packed_lut();
    std::vector<uint32_t> table(planes + 512);
    auto widen = [](uint32_t x) {
        return (x & 15u) | ((x & 0xf0u) << 4) | ((x & 0xf00u) << 8) | ((x & 0xf000u) << 12);
    };
    for (unsigned i = 0; i < 256; ++i) {
        table[256 + i] = packed[256 + i];
        table[planes + 2 * i] = widen(packed[i]);
        table[planes + 2 * i + 1] = widen(packed[i >> 4]);
    }
    for (unsigned i = 0; i < records; ++i)
        table[512 + i] = widen(packed[512 + i / 2] >> (16 * (i % 2)));
    return table;
}

} // namespace mg_bitsplit
