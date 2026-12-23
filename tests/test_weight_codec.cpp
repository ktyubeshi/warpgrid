// Standalone C++17 tests. Optionally pass a reference lut10_le.bin.
#include "models/muse_glimmer/weight_codec.hpp"

#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <string>

namespace {
using Bytes = std::vector<uint8_t>;
using mg_huff::Packed;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<typename F>
void reject(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("accepted invalid input");
}

// Fixed independent bitstrings, with no shared table generation or packing.
const std::string codes[] = {
    "000", "001", "010", "1010", "1011", "11100", "111100", "111101",
    "1111110", "1111111", "111110", "11101", "1100", "1101", "011", "100"
};

unsigned symbol(unsigned key, unsigned width) {
    for (unsigned s = 0; s < 16; ++s) {
        unsigned v = 0;
        for (char bit : codes[s]) v = 2*v + (bit == '1');
        if (v == (key >> (width - codes[s].size()))) return s;
    }
    throw std::runtime_error("missing prefix");
}

void check_tables(const char* path) {
    for (unsigned width : {7u, 8u, 10u}) {
        const Bytes table = mg_huff::lut(width);
        const unsigned stride = width == 7 ? 1 : 2;
        check(table.size() == (stride << width), "incorrect lookup size");
        for (unsigned key = 0; key < (1u << width); ++key) {
            const auto next = [&](unsigned offset) {
                return symbol((key << offset) & ((1u << width) - 1), width);
            };
            unsigned expected = next(0);
            unsigned used = unsigned(codes[expected].size());
            if (width == 7) {
                expected |= used << 4;
            } else if (width == 8) {
                const unsigned b = next(used);
                const unsigned both = used + unsigned(codes[b].size());
                expected |= b << 4;
                expected |= both <= 8 ? 256 + 512*both : 512*used;
            } else {
                unsigned n = 1;
                while (n < 3) {
                    const unsigned s = next(used);
                    if (used + codes[s].size() > width) break;
                    expected |= s << (4*n++);
                    used += unsigned(codes[s].size());
                }
                // Metadata ranges for 1, 2 and 3 symbols are 0..3, 4..8 and 9..10.
                expected |= (used - (n == 1 ? 4 : n == 2 ? 2 : 0)) << 12;
            }
            const unsigned value = table[stride*key] + (stride == 1 ? 0 : 256*table[2*key+1]);
            check(value == expected, "incorrect lookup entry");
        }
        if (width == 10 && path) {
            std::ifstream file(path, std::ios::binary);
            check(bool(file), "cannot open reference lookup");
            const Bytes ref(std::istreambuf_iterator<char>(file), {});
            check(!file.bad() && ref == table, "reference lookup differs");
        }
    }
    for (unsigned bits : {0u, 6u, 9u, 11u, 32u}) reject([&] { mg_huff::lut(bits); });
}

// Direct per-symbol oracle for directory fields, payload, and every pad bit.
Packed roundtrip(const Bytes& input, unsigned k, unsigned unit) {
    const unsigned rows = unsigned(input.size() * 2 / k);
    Packed p = mg_huff::encode(input.data(), input.size(), rows, k, unit);
    check(p.rows == rows && p.k == k && p.unit == unit, "incorrect metadata");
    mg_huff::verify(p, input.data(), input.size());
    const unsigned tiles = unsigned(input.size() / 512);
    Bytes expected((12*tiles+15)/16*16);
    unsigned tile = 0, raw = 0;
    for (unsigned r = 0; r < rows; r += 2) {
        for (unsigned col = 0; col < k; col += 512) {
            const unsigned d = 12*tile++;
            for (unsigned b = 0; b < 4; ++b) expected[d+b] = uint8_t(expected.size() >> (8*b));
            uint64_t savings = 0;
            unsigned shift = 0;
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned start = ((r+j/2)*k + col + 256*(j%2))/2;
                auto nibble = [&](unsigned i) { return (input[start+i/2] >> (i%2*4)) & 15; };
                unsigned sum = 0;
                for (unsigned i = 0; i < 256; ++i) sum += nibble(i);
                const unsigned center = (sum+128)/256;
                expected[d+4+j/2] |= uint8_t(center << (4*(j%2)));
                for (unsigned b = 0; b < 256; b += unit) {
                    std::string bits;
                    for (unsigned i = 0; i < unit; ++i) bits += codes[(nibble(b+i)+16-center)%16];
                    if (bits.size() > 8*(unit/2-1)) {
                        ++raw;
                        const auto first = input.begin() + start + b/2;
                        expected.insert(expected.end(), first, first + unit/2);
                    } else {
                        const unsigned n = std::max(unit == 64 ? 25u : 98u, unsigned(bits.size()+7)/8);
                        bits.resize(n*8, '0');
                        for (unsigned i = 0; i < n; ++i) {
                            unsigned byte = 0;
                            for (unsigned l = 0; l < 8; ++l) byte = byte*2 + (bits[i*8+l] == '1');
                            expected.push_back(uint8_t(byte));
                        }
                        savings |= uint64_t(unit/2-n) << shift;
                    }
                    shift += unit == 64 ? 3 : 5;
                }
            }
            for (unsigned i = 0; i < 6; ++i) expected[d+6+i] = uint8_t(savings >> (8*i));
            while (expected.size()%16) expected.push_back(0);
        }
    }
    check(expected == p.bytes && raw == p.raw, "encoded tensor differs from bit oracle");
    return p;
}

void set_nibble(Bytes& x, unsigned pos, unsigned q) {
    const unsigned shift = (pos%2)*4;
    x.at(pos/2) = uint8_t((x.at(pos/2) & ~(15u << shift)) | (q << shift));
}

void check_streams(unsigned unit) {
    Bytes in(512, 0x88);
    // Each +/-3 symbol costs one extra bit, with center fixed at 8. Walk
    // every possible compressed length through the first raw fallback.
    for (unsigned extra = 0; extra <= unit-7; ++extra) {
        if (extra) set_nibble(in, extra-1, extra%2 ? 5 : 11);
        auto p = roundtrip(in, 512, unit);
        if (extra == unit-8) check((p.bytes[6] & (unit == 64 ? 7 : 31)) == 1, "last compressed byte");
        check(p.raw == unsigned(extra == unit-7), "incorrect fallback boundary");
    }

    for (unsigned i = 0; i < 16; ++i) {
        in.assign(512, 0x88);
        set_nibble(in, 0, i);
        set_nibble(in, 255, 15-i);
        roundtrip(in, 512, unit);
    }
    for (unsigned n : {127u, 128u, 129u}) {
        in.assign(512, 0x77);
        for (unsigned i = 0; i < n; ++i) set_nibble(in, i, 8);
        check((roundtrip(in, 512, unit).bytes[4] & 15) == 7 + (n >= 128), "center rounding");
    }
    check(roundtrip(Bytes(512, 0xf0), 512, unit).raw == 1024/unit, "all-raw alternating");
    in.assign(512, 0);
    std::fill_n(in.begin(), 128, 0xf0);
    std::fill_n(in.begin()+128, 128, 0xff);
    set_nibble(in, 1023, 8);
    auto p = roundtrip(in, 512, unit);
    check(p.raw == 256/unit, "mixed raw streams");
    // One tile covers raw bytes, compressed data, directory, tail bits
    // and zero padding. No single changed bit can preserve this source.
    for (auto& byte : p.bytes) {
        for (unsigned bit = 1; bit <= 128; bit <<= 1) {
            byte ^= uint8_t(bit);
            reject([&] { mg_huff::verify(p, in.data(), in.size()); });
            byte ^= uint8_t(bit);
        }
    }
}

void check_rejections(unsigned unit) {
    const Bytes in(1024, 0);
    auto p = roundtrip(in, 1024, unit);
    auto corrupt = [&](auto mutate) {
        auto bad = p;
        mutate(bad);
        reject([&] { mg_huff::verify(bad, in.data(), in.size()); });
    };
    corrupt([](Packed& b) { ++b.version; });
    corrupt([](Packed& b) { ++b.codebook; });
    corrupt([](Packed& b) { ++b.raw; });
    corrupt([](Packed& b) { b.unit = 128; });
    corrupt([](Packed& b) { b.rows += 2; });
    corrupt([](Packed& b) { b.k /= 2; });
    corrupt([](Packed& b) { b.bytes[12] += 16; });
    corrupt([](Packed& b) { b.bytes.resize(b.bytes.size()-16); });
    corrupt([](Packed& b) { b.bytes.resize(b.bytes.size()+16); });
    corrupt([](Packed& b) { b.bytes.clear(); });
    corrupt([](Packed& b) { b.bytes.pop_back(); });
    corrupt([](Packed& b) { std::fill_n(b.bytes.begin(), 4, 0xff); });
    if (unit == 256) {
        corrupt([](Packed& b) { b.bytes[6] |= 31; });
        corrupt([](Packed& b) { b.bytes[8] |= 16; });
    }
    Bytes changed = in;
    changed.back() = 1;
    reject([&] { mg_huff::verify(p, changed.data(), changed.size()); });
    reject([&] { mg_huff::verify(p, nullptr, in.size()); });
    // An all-raw encoding of zeroes decodes to the right original bytes,
    // but must be rejected because all streams could have been compressed.
    p.bytes.assign(32+1024, 0);
    p.bytes[0] = p.bytes[12] = 32;
    p.bytes[13] = 2;
    p.raw = 2048/unit;
    reject([&] { mg_huff::verify(p, in.data(), in.size()); });

    for (unsigned rows : {0u, 1u, 3u, 6658u})
        reject([&] { mg_huff::encode(in.data(), in.size(), rows, 1024, unit); });
    for (unsigned k : {0u, 256u, 513u, 0xfffffe00u})
        reject([&] { mg_huff::encode(in.data(), k, 2, k, unit); });
    reject([&] { mg_huff::encode(in.data(), in.size()-1, 2, 1024, unit); });
    reject([&] { mg_huff::encode(nullptr, in.size(), 2, 1024, unit); });
    reject([&] { mg_huff::encode(in.data(), in.size(), 2, 1024, 128); });
}
} // namespace

int main(int argc, char** argv) try {
    check(argc <= 2, "usage: test_weight_codec [lut10_le.bin]");
    check_tables(argc == 2 ? argv[1] : nullptr);
    std::mt19937 rng(1760);
    for (unsigned k : {512u, 6656u, 19968u, 4096u}) {
        Bytes src(k);
        for (unsigned n = 0; n < 18; ++n) {
            for (auto& x : src) {
                if (n < 16) x = uint8_t(17*n);
                else if (n == 16) x = uint8_t(rng());
                else {
                    const auto hi = 5 + rng()%6;
                    x = uint8_t(hi*16 + 5 + rng()%6);
                }
            }
            for (unsigned u : {64u, 256u}) roundtrip(src, k, u);
        }
    }
    for (unsigned u : {64u, 256u}) {
        check_streams(u);
        check_rejections(u);
        Bytes multi(3*1536);
        for (auto& x : multi) x = uint8_t(rng()%2 ? 0x88 : rng());
        roundtrip(multi, 1536, u);
    }
    std::cout << "PASS H64/H256, LUT7/8/10, 144 two-row cases, boundaries and corruption\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
}
