// c++ -std=c++20 -O2 tests/test_mg_bitsplit.cpp -o test_mg_bitsplit
#include "mg_bitsplit.hpp"
#include "mg_bitsplit_lut.hpp"
#include <algorithm>
#include <iostream>
#include <random>

namespace {
using namespace mg_bitsplit;
using Bytes = std::vector<uint8_t>;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class F> void reject(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("accepted an invalid image or shape");
}

Packed checked(const Bytes& src, uint32_t n = 2, uint32_t k = 512) {
    auto p = encode(src.data(), src.size(), n, k);
    check(p.rows == n && p.k == k && p.tiles == src.size() / 512, "bad dimensions");
    check(p.logical_size() % 16 == 0 && p.bytes.size() == p.logical_size() + 16, "bad length");
    check(std::all_of(p.bytes.end() - 16, p.bytes.end(), [](auto x) { return !x; }), "bad guard");
    verify(p, src.data(), src.size());
    return p;
}

void flip_every_bit(const Bytes& src, Packed p) {
    // Includes directory, unused bits, all payload words, and the last 16 bytes.
    for (auto& b : p.bytes) for (unsigned bit = 1; bit <= 128; bit *= 2) {
        b ^= uint8_t(bit);
        reject([&] { verify(p, src.data(), src.size()); });
        b ^= uint8_t(bit);
    }
}

void known_planes() {
    Bytes x(512, 0x88);
    x[0] = 0xb5; x[1] = 0xc4; x[2] = 0xd3; x[3] = 0xf1;
    const auto p = checked(x);
    // Delta pairs +/-3, +/-4, +/-5, +/-7. Tags 5,5,6,6,7,7,7,7.
    // A = [0,1,0,1], B = [0,1,4,5] with no gap between streams.
    Bytes expected(16 + 400 + 16);
    expected[0] = 16;
    expected[4] = expected[5] = 0x88;
    expected[6] = 8;
    expected[16] = 0xf3;
    expected[16 + 128] = 0xfc;
    expected[16 + 256] = 0xff;
    expected[16 + 384] = 0x8a;
    expected[16 + 385] = 0xb0;
    check(p.bytes == expected && !p.raw, "wrong Planes encoding");
    flip_every_bit(x, p);
    auto bad = p;
    bad.bytes[16 + 384] |= 0x70; // Reserved B=7
    reject([&] { verify(bad, x.data(), x.size()); });
    x.back() ^= 0x10;
    reject([&] { verify(p, x.data(), x.size()); });
}

void boundary() {
    for (unsigned c = 0; c < 16; ++c) {
        const auto p = checked(Bytes(512, uint8_t(17 * c)));
        check(p.logical_size() == 16 + 384 && p.raw == 0, "no-side-stream length");
        check(p.bytes[4] == 17 * c && p.bytes[5] == 17 * c, "wrong centers");
    }
    Bytes x(512);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = i % 128 < 32 ? 0x1f : i % 128 < 64 ? 0x5b : 0x88;
    // A = B = 256. Exactly 4096 bits stays coded. Single-nibble
    // changes on either side leave all four centers unchanged.
    const auto tie = checked(x);
    check(!tie.raw && tie.logical_size() == 528, "4096-bit tie");
    x[32] = 0x58;
    check(!checked(x).raw, "4095-bit tile");
    x[32] = 0x5b;
    x.back() = 0xb8;
    const auto raw = checked(x);
    check(raw.raw == 1 && raw.logical_size() == 528 && (raw.bytes[6] & 1), "4097-bit tile");
    check(std::equal(x.begin(), x.end(), raw.bytes.begin() + 16), "raw bytes changed");
    flip_every_bit(x, raw);
}

void mixed() {
    // Three columns of tiles per row pair. Row-major byte order differs
    // from tile order. Each compressed group has a distinct center.
    Bytes x(4 * 768);
    for (unsigned r = 0; r < 4; ++r) for (unsigned i = 0; i < 768; ++i) {
        const unsigned g = 2 * r + (i / 128) % 2;
        x[768 * r + i] = i / 256 == 1 ? (g % 2 ? 0xe2 : 0xf1) : uint8_t(17 * g);
    }
    const auto p = checked(x, 4, 1536);
    check(p.raw == 2 && p.tiles == 6, "mixed count");
    unsigned pos = 48;
    for (unsigned t = 0; t < 6; ++t) {
        const auto* h = p.bytes.data() + 8 * t;
        check(h[0] + 256u * h[1] == pos && !h[2] && !h[3], "tile offset");
        if (t % 3 == 1) {
            for (unsigned row = 0; row < 2; ++row) {
                const auto* src = x.data() + (2 * (t / 3) + row) * 768 + 256;
                check(!std::memcmp(src, p.bytes.data() + pos + row * 256, 256), "raw row order");
            }
            pos += 512;
        } else {
            check(h[4] == (t < 3 ? 0x10 : 0x54) && h[5] == (t < 3 ? 0x32 : 0x76), "group order");
            pos += 384;
        }
    }
    check(p.logical_size() == pos, "last tile end");
    for (int fault = 0; fault < 7; ++fault) {
        auto bad = p;
        switch (fault) {
            case 0: std::fill_n(bad.bytes.begin()+8, 4, 0xff); break;
            case 1: bad.bytes[8] -= 16; break;
            case 2: bad.bytes.resize(pos + 15); break;
            case 3: bad.bytes.resize(pos + 32); break;
            case 4: bad.tiles++; break;
            case 5: bad.raw--; break;
            case 6: bad.bytes.clear(); break;
        }
        reject([&] { verify(bad, x.data(), x.size()); });
    }
}

// Regression fixtures over the logical uint32 words, independent of host
// byte order. This test also covers unused positions and the reserved slots.
bool matches_table(const std::vector<uint32_t>& table, bool direct) {
    if (table.size() != (direct ? 15153u : 7833u)) return false;
    std::uint64_t sum = 14695981039346656037ull;
    for (const auto value : table) sum = (sum ^ value) * 1099511628211ull;
    return sum == (direct ? 0xbb11215d2face791ull : 0x86af2725d64f1c15ull);
}

void lookup_tables() {
    auto packed = packed_lut();
    auto direct = direct_lut();
    check(matches_table(packed, false) && matches_table(direct, true), "wrong table image");
    check(packed[5] == 0x101 && direct[5] == 0x10001, "plane expansion");
    check(std::equal(packed.begin() + 256, packed.begin() + 512, direct.begin() + 256),
          "different group indices");
    check(packed[273] == 0 && packed[496] == 0xfff009a1, "invalid or all-B metadata");
    auto patch = [&](unsigned i) {
        return (packed.at(512 + i / 2) >> (16 * (i % 2))) & 65535u;
    };
    const unsigned a = packed[257] & 65535u, b = packed[272] & 65535u;
    check(patch(a) == 8 && direct.at(512 + a) == 0x80, "negative A");
    check(patch(a + 1) == 0 && direct.at(513 + a) == 0, "positive A");
    for (unsigned i = 0; i < 7; ++i) {
        const int magnitude = 5 + int(i / 2);
        const int correction = ((i & 1) ? magnitude : -magnitude) - 5;
        check(patch(b + i) == (uint32_t(correction) & 15) &&
              direct.at(512 + b + i) == uint8_t(correction), "B correction");
    }
    check(!matches_table(direct, false) && !matches_table(packed, true), "swapped tables");
    packed[256] ^= 1;
    direct.at(512 + a) ^= 0x80;
    check(!matches_table(packed, false) && !matches_table(direct, true), "changed index or sign");
    packed[256] ^= 1;
    packed.pop_back();
    check(!matches_table(packed, false), "truncated table");
}

// Reconstruct every possible quartet for every center. Generate tag and
// side bits from q independently of the packer's transposed layout.
void byte_codes() {
    const auto t = byte_lut();
    check(t.size() == 15666, "byte lookup length");
    for (unsigned b = 0; b < 256; ++b) {
        uint32_t plane = 0;
        for (unsigned i = 0; i < 4; ++i) plane |= ((b >> i) & 1u) << (8 * i);
        check(t[15154 + 2 * b] == plane, "low byte plane");
        check(t[15154 + 2 * b + 1] == t[15154 + 2 * (b >> 4)], "high byte plane");
    }
    for (uint32_t c = 0; c < 16; ++c) {
        for (uint32_t word = 0; word < 65536; ++word) {
            uint32_t p[3]{}, a = 0, b = 0, side = 0, far = 0, na = 0, nb = 0, expected = 0;
            for (unsigned i = 0; i < 4; ++i) {
                const auto q = (word >> (4 * i)) & 15;
                const int delta = int((q + 8 - c) & 15) - 8;
                const unsigned rank = delta >= 0 ? 2 * delta : -2 * delta - 1;
                const unsigned tag = rank < 5 ? rank : rank < 9 ? 5 + (rank - 5) / 2 : 7;
                for (unsigned j = 0; j < 3; ++j) p[j] |= ((tag >> j) & 1) << i;
                if (tag == 5 || tag == 6) {
                    a |= 1u << i;
                    side |= uint32_t(delta > 0) << na++;
                } else if (tag == 7) {
                    b |= 1u << i;
                    far |= (rank - 9) << nb;
                    nb += 3;
                }
                expected |= q << (8 * i);
            }
            const auto meta = t[256 + a + 16 * b];
            check(side <= ((meta >> 16) & 15) && far <= (meta >> 20), "byte patch masks");
            const auto pos = (meta & 65535) + (side | (far << na));
            check(pos < 14641, "byte patch index");
            const auto lo = p[0] ^ (p[1] & ~p[2]), mid = ((p[1] & p[2]) | ~(p[0] | p[2])) & 15;
            const auto tag = t[15154 + 2 * lo] + 2 * t[15154 + 2 * mid] + 4 * t[15154 + 2 * p[2]];
            const auto patch = t[512 + pos];
            const auto adjust = ((patch >> 2) & (tag << 1)) & 0x02020202u;
            const auto q = (tag + patch + adjust + ((c + 14) & 15) * 0x01010101u) & 0x0f0f0f0fu;
            check(q == expected, "byte fields");
            check(((q & 15) | ((q >> 4) & 240) | ((q >> 8) & 0xf00) | ((q >> 12) & 0xf000)) == word,
                  "byte repack");
        }
    }
}

void shapes() {
    Bytes x(512);
    reject([&] { encode(nullptr, 512, 2, 512); });
    for (uint32_t n : {0u, 1u, 3u, 6658u, 0xffffffffu})
        reject([&] { encode(x.data(), x.size(), n, 512); });
    for (uint32_t k : {0u, 511u, 513u, 20480u, 0xffffffffu})
        reject([&] { encode(x.data(), x.size(), 2, k); });
    reject([&] { encode(x.data(), 511, 2, 512); });
    std::mt19937 gen(1760);
    x.resize(19968);
    for (auto& b : x) b = gen() % 4 ? 0x88 : uint8_t(gen());
    x[0] = 0xf0;
    x[127] = 0x0f;
    const auto p = checked(x, 2, 19968);
    check(p.bytes == checked(x, 2, 19968).bytes, "nondeterministic payload");
}
} // namespace

int main() {
    try {
        known_planes();
        boundary();
        mixed();
        lookup_tables();
        byte_codes();
        shapes();
        std::cout << "PASS INT4 Down bit-split codec\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
