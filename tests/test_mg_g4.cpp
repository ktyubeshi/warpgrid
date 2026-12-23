// c++ -std=c++20 -O3 tests/test_mg_g4.cpp -o test_mg_g4
#include "mg_g4.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

namespace {
using Byte = std::uint8_t;
using Bytes = std::vector<Byte>;
using std::size_t;

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template<class Error, class F> void reject(F test) {
    try {
        test();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("accepted an invalid G4 image or input");
}

Bytes encode(const Bytes& rows, unsigned k) {
    const auto n = unsigned(rows.size() / (k / 2));
    Bytes dst(mg_g4::max_bytes(n, k, false), 0xa5);
    const auto used = mg_g4::pack_checked(rows.data(), nullptr, n, k, dst.data(), dst.size());
    require(used <= dst.size() && used % 16 == 0, "image size");
    require(std::all_of(dst.begin() + used, dst.end(), [](Byte x) { return x == 0xa5; }),
            "store outside returned image");
    dst.resize(used);
    return dst;
}

void fixtures() {
    // A single tile. Codes 0, C, D and F are the four exceptions, in
    // three occupied groups. Exercise both low planes and all sign bits.
    Bytes a(512, 0x44);
    a[0] = 0x50;
    a[1] = 0xc7;
    a[4] = 0x86;
    a[8] = 0xd5;
    a.back() = 0xf4;
    Bytes single(464);
    single[0] = 0x18;
    single[1] = 0x03;
    single[128] = 0x11;
    single[255] = 0xc0;
    single[256] = 0x60;
    single[257] = 0x10;
    single[383] = 0x80;
    single[384] = 0x11;
    single[415] = 0x80;
    single[416] = 108; // First exception word at byte 432.
    single[432] = 0x29;
    single[433] = 0x08;
    require(encode(a, 512) == single, "single tile fixture");

    // Three tiles. The first two interleave by lane. Their offsets
    // coincide because only the second tile contains an exception.
    Bytes b(1536, 0x44);
    b[0] = 0x45;
    b[768] = 0xca;
    b[512] = 0x84;
    b.back() = 0xf4;
    Bytes mixed(1296);
    mixed[0] = 1;
    mixed[8] = 2;
    mixed[516] = 0x11;
    mixed[768 + 255] = 0xc0;
    mixed[768 + 256] = 0x10;
    mixed[768 + 383] = 0x80;
    mixed[1152 + 1] = 1;
    mixed[1152 + 95] = 0x80;
    mixed[1248] = mixed[1252] = 0x3c;
    mixed[1256] = 0x3d;
    mixed[1249] = mixed[1253] = mixed[1257] = 1;
    mixed[1264] = 2;
    mixed[1268] = 8;
    require(encode(b, 1536) == mixed, "paired tiles and tail fixture");
    // Gate and Up are two independent views. Adjacent rows in one
    // projection must have the identical representation.
    Bytes dst(mg_g4::max_bytes(1, 1536, true), 0x55);
    const auto used = mg_g4::pack_checked(b.data(), b.data() + 768, 1, 1536, dst.data(), dst.size());
    require(used == mixed.size() && std::equal(mixed.begin(), mixed.end(), dst.begin()),
            "Gate and Up fixture");
    reject<std::runtime_error>([&] {
        mg_g4::verify(b.data() + 768, b.data(), 1, 1536, dst.data(), used);
    });
    mixed[1256] = 0x3c; // Illegally reuse the previous nonempty stream.
    reject<std::runtime_error>([&] {
        mg_g4::verify(b.data(), nullptr, 2, 1536, mixed.data(), mixed.size());
    });
}

// Independent scalar encoder. Address each nibble separately, then
// append only nonempty masks, padding to a word boundary after every tile.
Bytes reference(const Bytes& rows, unsigned k) {
    const size_t count = rows.size() / 512;
    Bytes image((420 * count + 15) / 16 * 16);
    for (size_t t = 0; t < count; ++t) {
        const size_t cols = k / 512, col = t % cols;
        const bool tail = (cols % 2) && col + 1 == cols;
        const auto first = tail ? t : t - col % 2;
        for (size_t j = 0; j < 4; ++j)
            image.at(416 * count + 4 * t + j) = Byte((image.size() / 4) >> (8 * j));
        unsigned used = 0;
        for (unsigned g = 0; g < 256; ++g) {
            const unsigned lane = g / 8;
            const size_t z = tail ? lane : 2 * lane + col % 2;
            unsigned mask = 0;
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned i = g * 4 + j, word = i / 8 % 4;
                const size_t row = (t / cols) * 2 + (tail ? i / 512 : col % 2);
                const size_t column = (col / 2) * 1024 + (tail ? i % 512 : i);
                const unsigned q = (rows.at((row * k + column) / 2) >> (4 * (i % 2))) & 15;
                const size_t low = 384 * first + (tail ? 4 * lane + 128 * (word / 2)
                                                       : 8 * z + 4 * (word / 2));
                const size_t sign = 384 * first + (tail ? 256 : 512) + 4 * z;
                image.at(low + i / 2 % 4) |= Byte((q & 3) << (4 * (i % 2) + 2 * (word % 2)));
                image.at(sign + i / 2 % 4) |= Byte((q >> 3) << (4 * (i % 2) + word));
                if (q < 4 || q >= 12) mask |= 1u << j;
            }
            if (mask) {
                image.at(384 * count + 32 * first + z) |= Byte(1u << (g % 8));
                if (used++ % 2) image.back() |= Byte(mask << 4);
                else image.push_back(Byte(mask));
            }
        }
        while (image.size() % 4) image.push_back(0);
    }
    image.resize((image.size() + 15) / 16 * 16 + 16);
    return image;
}

void check_layout(const Bytes& rows, unsigned k) {
    const auto expected = reference(rows, k);
    require(encode(rows, k) == expected, "single projection");
    const auto n = unsigned(rows.size() / k);
    const auto cap = mg_g4::max_bytes(n, k, true);
    require(cap == mg_g4::max_bytes(2 * n, k, false), "inconsistent capacity");

    // Offset both sources and the destination to exercise unaligned loads.
    Bytes gate(1), up(1), buf(cap + 2, 0xa5);
    for (unsigned i = 0; i < n; ++i) {
        const auto p = rows.begin() + i * k;
        gate.insert(gate.end(), p, p + k / 2);
        up.insert(up.end(), p + k / 2, p + k);
    }
    auto one = gate.data() + 1, two = up.data() + 1, dst = buf.data() + 1;
    const auto used = mg_g4::pack(one, two, n, k, dst, cap);
    mg_g4::verify(one, two, n, k, dst, used);
    require(used == expected.size() && std::equal(expected.begin(), expected.end(), dst),
            "Gate and Up layout");
    require(buf.front() == 0xa5 && buf.back() == 0xa5, "destination overrun");
    up.back() ^= 0x80;
    reject<std::runtime_error>([&] { mg_g4::verify(one, two, n, k, dst, used); });
}

void layouts() {
    // Every lane occupancy mask, including nonadjacent exception groups.
    Bytes patterns(4096, 0x78);
    for (unsigned mask = 0; mask < 256; ++mask)
        for (unsigned g = 0; g < 8; ++g)
            if (mask & (1u << g))
                patterns[16 * mask + 2 * g + g % 2] = (g & 2) ? 0xf8 : 0x73;
    check_layout(patterns, 4096);

    std::mt19937 rng(1760);
    for (unsigned k : {512, 1024, 1536, 2048, 2560, 6656, 19968}) {
        for (unsigned mode = 0; mode < 8; ++mode) {
            Bytes rows(3 * k);
            for (size_t i = 0; i < rows.size(); ++i) {
                if (mode == 0) rows[i] = 0x78;
                else if (mode == 1) rows[i] = 0xf0;
                else if (mode == 2) rows[i] = Byte(i);
                else if (mode == 3) rows[i] = Byte(rng());
                else rows[i] = rng() % mode ? 0x96 : Byte(rng());
            }
            check_layout(rows, k);
        }
    }
}

void boundaries() {
    using namespace mg_g4;
    static_assert(kGuardBytes == 16);
    reject<std::invalid_argument>([] { max_bytes(1, 512, false); });
    reject<std::invalid_argument>([] { max_bytes(0, 512, true); });
    reject<std::invalid_argument>([] { max_bytes(2, 0, false); });
    reject<std::invalid_argument>([] { max_bytes(2, 513, false); });
    reject<std::length_error>([] { max_bytes(UINT32_MAX, 0xfffffe00u, true); });
    // Check the uint32 offset limit without allocating large buffers.
    require(max_bytes(7837531, 512, true) == 4294967008u, "largest tile count");
    reject<std::length_error>([] { max_bytes(7837532, 512, true); });
    require(max_bytes(6656, 19968, false) == 71126032, "Down capacity");
    require(max_bytes(19968, 6656, true) == 142252048, "Gate and Up capacity");

    Bytes src(512, 0x44), buf(max_bytes(2, 512, false), 0x5a);
    auto a = src.data(), b = buf.data();
    const auto cap = buf.size();
    reject<std::invalid_argument>([&] { pack(nullptr, nullptr, 2, 512, b, cap); });
    reject<std::invalid_argument>([&] { pack(a, nullptr, 2, 512, nullptr, cap); });
    reject<std::invalid_argument>([&] { pack(a, nullptr, 2, 512, b, cap - 1); });
    reject<std::invalid_argument>([&] { pack(b, nullptr, 2, 512, b, cap); });
    reject<std::invalid_argument>([&] { pack(a, b + 1, 1, 512, b, cap); });
    require(std::all_of(buf.begin(), buf.end(), [](Byte x) { return x == 0x5a; }),
            "invalid input modified destination");
    const auto size = pack_checked(a, nullptr, 2, 512, b, cap);
    require(size == 432 + kGuardBytes, "empty last stream");
    require(std::all_of(b + 432, b + size, [](Byte x) { return !x; }), "guard contents");
    reject<std::invalid_argument>([&] { verify(a, nullptr, 2, 512, b, size - 1); });
    reject<std::invalid_argument>([&] { verify(a, nullptr, 2, 512, b, size - 16); });
    reject<std::invalid_argument>([&] { verify(a, nullptr, 2, 512, nullptr, size); });
    reject<std::invalid_argument>([&] { verify(b, nullptr, 2, 512, b, size); });
    reject<std::runtime_error>([&] { verify(a, nullptr, 2, 512, b, cap); });

    // Mark a group present with a zero mask. Decoded codes would match,
    // but this is not a canonical image. Supply valid length and padding.
    b[384] = 1;
    std::fill_n(b + size, 16, 0);
    reject<std::runtime_error>([&] { verify(a, nullptr, 2, 512, b, size + 16); });
}

void corruption() {
    for (unsigned n = 0; n <= 256; ++n) {
        Bytes src(512, 0x78);
        for (unsigned i = 0; i < n; ++i) src[2 * i] = 0x70;
        auto image = encode(src, 512);
        require(image.size() == 448 + 16 * ((n + 31) / 32), "exception alignment");
        if (n != 9 && n != 256) continue;

        // Verify with exactly the returned extent, including for truncated
        // images, so sanitizers can catch any reads beyond the guard.
        for (size_t len = 448; len < image.size(); len += 16) {
            Bytes truncated(image.begin(), image.begin() + len);
            reject<std::runtime_error>([&] {
                mg_g4::verify(src.data(), nullptr, 2, 512, truncated.data(), len);
            });
        }
        // Includes both planes, masks, offset, unused bits and the guard.
        for (auto& byte : image) {
            for (unsigned bit = 1; bit < 256; bit <<= 1) {
                byte ^= Byte(bit);
                reject<std::runtime_error>([&] {
                    mg_g4::verify(src.data(), nullptr, 2, 512, image.data(), image.size());
                });
                byte ^= Byte(bit);
            }
        }
    }
}
} // namespace

int main() {
    try {
        fixtures();
        layouts();
        boundaries();
        corruption();
        std::puts("PASS G4 INT4 packing and verification");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
