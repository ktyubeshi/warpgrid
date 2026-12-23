#pragma once

// Offline input for M=1 INT4 experiments. No production loader reads it.
#include "models/muse_glimmer/weight_codec.hpp"
#include "safetensors.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <chrono>
#include <cmath>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <unistd.h>
#include <string>

namespace mg_down {
using Bytes = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;
inline double us(Clock::time_point t) {
    return std::chrono::duration<double, std::micro>(Clock::now() - t).count();
}
inline void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
// GPU time is nested in the CPU's encode-through-completion interval.
// Allow one microsecond of clock rounding per command buffer. A tiny
// correctness-only dispatch can have equal timestamps.
inline double checked_gpu_us(double begin, double end, double submit, double wall,
                             bool allow_zero = false) {
    check(std::isfinite(begin) && std::isfinite(end) && begin >= 0 &&
          ((begin > 0 && end > begin) || (allow_zero && end == begin)),
          "missing or unordered GPU timestamps");
    const double gpu = (end - begin) * 1e6;
    check(std::isfinite(wall) && submit > 0 && submit <= wall && gpu <= wall + 1.0,
          "invalid command timing");
    return gpu;
}

inline unsigned number(const char* arg) {
    unsigned value = 0;
    const auto end = arg + std::strlen(arg);
    const auto parsed = std::from_chars(arg, end, value);
    check(parsed.ec == std::errc{} && parsed.ptr == end, "invalid unsigned integer");
    return value;
}
inline std::string sha(const void* bytes, size_t size) {
    check(size <= UINT32_MAX, "tensor too large");
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(bytes, CC_LONG(size), digest);
    std::string out;
    for (uint8_t b : digest) {
        constexpr char hex[] = "0123456789abcdef";
        out += hex[b >> 4];
        out += hex[b & 15];
    }
    return out;
}
inline std::string sha(const Bytes& v) { return sha(v.data(), v.size()); }

struct Input {
    uint32_t n, k;
    Bytes w;
    std::vector<uint32_t> so;
    explicit Input(uint32_t n, uint32_t k)
        : n(n), k(k), w(size_t(n) * k / 2), so(size_t(n) * k / 256) {}
    std::string scale_hash() const { return sha(so.data(), so.size() * sizeof(uint32_t)); }
    size_t raw_size() const { return w.size() + so.size() * sizeof(uint32_t); }

    enum class Projection { Down, Gate, Up };
    static Input load(const SafetensorsFile& model, unsigned layer, Projection proj = Projection::Down) {
        check(layer < 52, "layer out of range");
        const bool down = proj == Projection::Down;
        Input x(down ? 6656 : 19968, down ? 19968 : 6656);
        const char* key = down ? "down" : proj == Projection::Gate ? "gate" : "up";
        const auto prefix = "model.language_model.layers." + std::to_string(layer) + ".mlp." + key + "_proj.";
        auto read = [&](const char* key, const char* dtype, unsigned cols, void* dst, size_t n) {
            const auto& m = model.info(prefix + key);
            check(m.dtype == dtype && m.shape == std::vector<int64_t>{x.n, cols} && m.nbytes == n,
                  "unsupported INT4 tensor " + prefix + key);
            model.read_into(prefix + key, dst, n);
        };
        read("weight_packed", "U8", x.k / 2, x.w.data(), x.w.size());
        std::vector<uint16_t> s(x.so.size()), b(x.so.size());
        read("weight_scale", "F16", x.k / 256, s.data(), s.size() * 2);
        read("weight_offset", "F16", x.k / 256, b.data(), b.size() * 2);
        for (size_t i = 0; i < s.size(); ++i)
            x.so[i] = s[i] | (uint32_t(b[i]) << 16);
        return x;
    }

    Bytes indexed_raw() const {
        const size_t tiles = w.size() / 512;
        const size_t start = (tiles * 12 + 15) & ~size_t(15);
        check(w.size() + start <= UINT32_MAX, "indexed raw too large");
        Bytes data(start + w.size());
        for (size_t t = 0; t < tiles; ++t) {
            const uint32_t off = uint32_t(start + 512 * t);
            std::memcpy(data.data() + t * 12, &off, sizeof(off));
            const size_t i = t / (k / 512) * k + (t % (k / 512)) * 256;
            for (unsigned r = 0; r < 2; ++r)
                std::memcpy(data.data() + off + r * 256, w.data() + i + r * k / 2, 256);
        }
        return data;
    }
};

// The directory is private, never a model directory. The header also binds
// the original scale and offset bytes. Only packed.bytes is uploaded.
inline std::string filename(const std::string& dir, unsigned layer, unsigned unit) {
    return dir + "/down-" + std::to_string(layer) + "-h" + std::to_string(unit) + ".wgh";
}
inline std::string header(const Input& input, const mg_huff::Packed& p, unsigned layer) {
    std::ostringstream s;
    s << "WG-down-int4 " << p.version << ' ' << p.codebook << ' ' << layer << ' '
      << p.rows << ' ' << p.k << ' ' << p.unit << ' ' << p.raw << ' ' << p.bytes.size() << ' '
      << sha(input.w) << ' ' << input.scale_hash() << ' ' << sha(p.bytes) << '\n';
    return s.str();
}
inline void store(const std::string& path, const std::string& meta, const Bytes& data) {
    std::string tmp = path + ".XXXXXX";
    int fd = mkstemp(tmp.data());
    check(fd >= 0, "cannot create private cache file");
    FILE* f = fdopen(fd, "wb");
    if (!f) {
        close(fd);
        unlink(tmp.c_str());
        throw std::runtime_error("cannot open temporary file");
    }
    bool ok = fwrite(meta.data(), 1, meta.size(), f) == meta.size() &&
              fwrite(data.data(), 1, data.size(), f) == data.size();
    ok = fclose(f) == 0 && ok;
    // Publish only a complete blob. Never overwrite an existing file.
    ok = ok && link(tmp.c_str(), path.c_str()) == 0;
    unlink(tmp.c_str());
    check(ok, "cannot publish new cache file " + path);
}
inline mg_huff::Packed restore(const std::string& path, const Input& input, unsigned layer, unsigned unit) {
    std::ifstream in(path, std::ios::binary);
    char line[512];
    check(bool(in.getline(line, sizeof(line))) && in.gcount() > 0, "invalid cache header");
    const std::string meta(line, size_t(in.gcount() - 1));
    std::istringstream s(meta);
    mg_huff::Packed p;
    std::string magic;
    unsigned stored_layer;
    uint64_t size;
    check(bool(s >> magic >> p.version >> p.codebook >> stored_layer >> p.rows >> p.k >>
               p.unit >> p.raw >> size) &&
          magic == "WG-down-int4" && stored_layer == layer && p.unit == unit &&
          p.rows == input.n && p.k == input.k && p.version == mg_huff::kLayoutVersion &&
          p.codebook == mg_huff::kCodebookId && size <= input.w.size() + 12 * (input.w.size() / 512) + 15,
          "invalid layout, version or size");
    p.bytes.resize(size_t(size));
    check(bool(in.read(reinterpret_cast<char*>(p.bytes.data()), std::streamsize(size))) &&
          in.peek() == std::char_traits<char>::eof() && meta + '\n' == header(input, p, layer),
          "cache hash or length mismatch");
    mg_huff::verify(p, input.w.data(), input.w.size());
    return p;
}
} // namespace mg_down
