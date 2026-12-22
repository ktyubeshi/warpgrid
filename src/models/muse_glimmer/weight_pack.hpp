#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>

namespace ink {

// Pure C++20 weight prepacking descriptor and CPU reference routines for Muse-Glimmer SG8 (Wave 5 E29-E32).
// Zero Metal dependencies. Original row-major buffers remain untouched; packed buffers are derived copies.

enum class MgPrepackMode : int8_t {
    Auto = -1,
    Off = 0,
    Sg8_32x64 = 1,      // E29: [N/32][K/64][32][32 B] (1,024 B/tile)
    GateUpPair = 2,     // E30: [N/32][K/64][2 planes][32][32 B] (2,048 B/tile pair)
    Sg8_32x64_Sc = 3,   // E31: INT4 only: [N/32][K/256] super-block (4,096 B w + 128 B half2 scale/off = 4,224 B)
};

enum class MgPrepackScope : uint8_t {
    Layer0GateUp = 0,
    AllGateUp = 1,
    AllSg8 = 2,
};

inline const char* mg_prepack_mode_name(MgPrepackMode m) {
    switch (m) {
        case MgPrepackMode::Auto: return "auto";
        case MgPrepackMode::Off: return "off";
        case MgPrepackMode::Sg8_32x64: return "sg8_32x64";
        case MgPrepackMode::GateUpPair: return "gate_up_pair";
        case MgPrepackMode::Sg8_32x64_Sc: return "sg8_32x64_sc";
    }
    return "off";
}

inline const char* mg_prepack_scope_name(MgPrepackScope s) {
    switch (s) {
        case MgPrepackScope::Layer0GateUp: return "layer0_gate_up";
        case MgPrepackScope::AllGateUp: return "all_gate_up";
        case MgPrepackScope::AllSg8: return "all_sg8";
    }
    return "all_gate_up";
}

struct MgPrepackEnvParse {
    MgPrepackMode mode = MgPrepackMode::Off;
    bool explicit_set = false;
    bool valid = true;
};

struct MgPrepackScopeEnvParse {
    MgPrepackScope scope = MgPrepackScope::AllGateUp;
    bool valid = true;
};

inline std::string mg_wp_trim_lower(const char* raw) {
    if (!raw) return {};
    std::string_view sv(raw);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    return out;
}

inline MgPrepackEnvParse parse_mg_prepack_env(const char* raw) {
    MgPrepackEnvParse r;
    if (!raw) return r;
    std::string s = mg_wp_trim_lower(raw);
    if (s.empty()) return r;
    r.explicit_set = true;
    if (s == "auto") {
        r.mode = MgPrepackMode::Auto;
    } else if (s == "0" || s == "off" || s == "false") {
        r.mode = MgPrepackMode::Off;
    } else if (s == "1" || s == "sg8_32x64") {
        r.mode = MgPrepackMode::Sg8_32x64;
    } else if (s == "2" || s == "gate_up_pair") {
        r.mode = MgPrepackMode::GateUpPair;
    } else if (s == "3" || s == "sg8_32x64_sc") {
        r.mode = MgPrepackMode::Sg8_32x64_Sc;
    } else {
        r.mode = MgPrepackMode::Off;
        r.valid = false;
    }
    return r;
}

inline MgPrepackScopeEnvParse parse_mg_prepack_scope_env(const char* raw) {
    MgPrepackScopeEnvParse r;
    if (!raw) return r;
    std::string s = mg_wp_trim_lower(raw);
    if (s.empty()) return r;
    if (s == "layer0_gate_up" || s == "layer0") {
        r.scope = MgPrepackScope::Layer0GateUp;
    } else if (s == "all_gate_up" || s == "gate_up") {
        r.scope = MgPrepackScope::AllGateUp;
    } else if (s == "all_sg8" || s == "all") {
        r.scope = MgPrepackScope::AllSg8;
    } else {
        r.valid = false;
    }
    return r;
}

inline size_t parse_mg_prepack_max_mib_env(const char* raw, size_t def_mib = 16384u) {
    if (!raw || raw[0] == '\0') return def_mib;
    if (std::isspace(static_cast<unsigned char>(raw[0]))) return def_mib;
    errno = 0;
    char* endp = nullptr;
    unsigned long long v = std::strtoull(raw, &endp, 10);
    if (errno != 0 || endp == raw || *endp != '\0') return def_mib;
    return static_cast<size_t>(v);
}

// Auto resolves to Off until §7.3 confirmation passes.
inline MgPrepackMode resolve_mg_prepack_mode(MgPrepackMode req) {
    return (req == MgPrepackMode::Auto) ? MgPrepackMode::Off : req;
}

inline bool mg_checked_mul(size_t a, size_t b, size_t& out) {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

struct MgWeightPackDesc {
    MgPrepackMode layout = MgPrepackMode::Off;
    uint32_t layout_version = 1u;
    uint32_t N = 0u;
    uint32_t K = 0u;
    uint32_t tile_n = 32u;
    uint32_t tile_k = 64u;
    uint32_t group_size = 16u;
    bool is_int4 = false;
    size_t packed_bytes = 0u;
};

inline bool mg_prepack_shape_ok(MgPrepackMode mode, uint32_t N, uint32_t K, bool is_int4,
                                const char** reason = nullptr) {
    if (mode == MgPrepackMode::Off || mode == MgPrepackMode::Auto) {
        if (reason) *reason = "disabled";
        return false;
    }
    if (N == 0u || K == 0u) {
        if (reason) *reason = "zero_dim";
        return false;
    }
    if ((N & 31u) != 0u) {
        if (reason) *reason = "n_not_multiple_of_32";
        return false;
    }
    if ((K & 63u) != 0u) {
        if (reason) *reason = "k_not_multiple_of_64";
        return false;
    }
    if (is_int4 && (K & 255u) != 0u) {
        if (reason) *reason = "int4_k_not_multiple_of_256";
        return false;
    }
    if (mode == MgPrepackMode::Sg8_32x64_Sc && !is_int4) {
        if (reason) *reason = "sc_coloc_int4_only";
        return false;
    }
    if (reason) *reason = "ok";
    return true;
}

inline bool mg_prepack_compute_bytes(MgPrepackMode mode, uint32_t N, uint32_t K, bool is_int4,
                                     size_t& out_bytes, const char** reason = nullptr) {
    out_bytes = 0u;
    if (!mg_prepack_shape_ok(mode, N, K, is_int4, reason)) return false;
    const size_t n_tiles = static_cast<size_t>(N >> 5u);
    if (mode == MgPrepackMode::Sg8_32x64) {
        const size_t k_tiles = static_cast<size_t>(K >> 6u);
        size_t nt = 0u, bytes = 0u;
        if (!mg_checked_mul(n_tiles, k_tiles, nt) || !mg_checked_mul(nt, 1024u, bytes)) {
            if (reason) *reason = "size_overflow";
            return false;
        }
        out_bytes = bytes;
        return true;
    }
    if (mode == MgPrepackMode::GateUpPair) {
        const size_t k_tiles = static_cast<size_t>(K >> 6u);
        size_t nt = 0u, bytes = 0u;
        if (!mg_checked_mul(n_tiles, k_tiles, nt) || !mg_checked_mul(nt, 2048u, bytes)) {
            if (reason) *reason = "size_overflow";
            return false;
        }
        out_bytes = bytes;
        return true;
    }
    if (mode == MgPrepackMode::Sg8_32x64_Sc) {
        const size_t k_blks = static_cast<size_t>(K >> 8u);
        size_t nb = 0u, bytes = 0u;
        if (!mg_checked_mul(n_tiles, k_blks, nb) || !mg_checked_mul(nb, 4224u, bytes)) {
            if (reason) *reason = "size_overflow";
            return false;
        }
        out_bytes = bytes;
        return true;
    }
    if (reason) *reason = "unsupported_mode";
    return false;
}

// E29: tile_id = (n / 32) * (K / 64) + (b / 32)
//      dst_off = tile_id * 1024 + (n % 32) * 32 + (b % 32)
inline bool mg_prepack_e29_offset(uint32_t N, uint32_t K, uint32_t n, uint32_t b, size_t& dst_off) {
    const size_t row_bytes = static_cast<size_t>(K >> 1u);
    if (n >= N || b >= row_bytes || (N & 31u) != 0u || (K & 63u) != 0u) return false;
    const size_t k_tiles = static_cast<size_t>(K >> 6u);
    const size_t tile_id = static_cast<size_t>(n >> 5u) * k_tiles + static_cast<size_t>(b >> 5u);
    dst_off = tile_id * 1024u + static_cast<size_t>(n & 31u) * 32u + static_cast<size_t>(b & 31u);
    return true;
}

inline bool mg_pack_sg8_32x64(const uint8_t* src, size_t src_bytes,
                              uint8_t* dst, size_t dst_bytes,
                              uint32_t N, uint32_t K, bool is_int4,
                              MgWeightPackDesc* desc = nullptr) {
    size_t need = 0u;
    if (!src || !dst || !mg_prepack_compute_bytes(MgPrepackMode::Sg8_32x64, N, K, is_int4, need)) return false;
    const size_t row_bytes = static_cast<size_t>(K >> 1u);
    size_t expect_src = 0u;
    if (!mg_checked_mul(static_cast<size_t>(N), row_bytes, expect_src)) return false;
    if (src_bytes < expect_src || dst_bytes < need) return false;

    const size_t n_tiles = static_cast<size_t>(N >> 5u);
    const size_t k_tiles = static_cast<size_t>(K >> 6u);
    for (size_t nt = 0u; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 32u;
        for (size_t r = 0u; r < 32u; ++r) {
            const uint8_t* src_row = src + (n0 + r) * row_bytes;
            for (size_t kt = 0u; kt < k_tiles; ++kt) {
                const size_t tile_id = nt * k_tiles + kt;
                uint8_t* dst_line = dst + tile_id * 1024u + r * 32u;
                std::memcpy(dst_line, src_row + kt * 32u, 32u);
            }
        }
    }
    if (desc) {
        *desc = MgWeightPackDesc{MgPrepackMode::Sg8_32x64, 1u, N, K, 32u, 64u, is_int4 ? 256u : 16u, is_int4, need};
    }
    return true;
}

inline bool mg_unpack_sg8_32x64(const uint8_t* src, size_t src_bytes,
                                uint8_t* dst, size_t dst_bytes,
                                uint32_t N, uint32_t K, bool is_int4) {
    size_t need = 0u;
    if (!src || !dst || !mg_prepack_compute_bytes(MgPrepackMode::Sg8_32x64, N, K, is_int4, need)) return false;
    const size_t row_bytes = static_cast<size_t>(K >> 1u);
    size_t expect_dst = 0u;
    if (!mg_checked_mul(static_cast<size_t>(N), row_bytes, expect_dst)) return false;
    if (src_bytes < need || dst_bytes < expect_dst) return false;

    const size_t n_tiles = static_cast<size_t>(N >> 5u);
    const size_t k_tiles = static_cast<size_t>(K >> 6u);
    for (size_t nt = 0u; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 32u;
        for (size_t r = 0u; r < 32u; ++r) {
            uint8_t* dst_row = dst + (n0 + r) * row_bytes;
            for (size_t kt = 0u; kt < k_tiles; ++kt) {
                const size_t tile_id = nt * k_tiles + kt;
                const uint8_t* src_line = src + tile_id * 1024u + r * 32u;
                std::memcpy(dst_row + kt * 32u, src_line, 32u);
            }
        }
    }
    return true;
}

// E30: interleaved Gate (plane=0) & Up (plane=1), 2048 * tile_id + 1024 * plane + (n%32)*32 + (b%32)
inline bool mg_pack_gate_up_pair(const uint8_t* src_g, const uint8_t* src_u, size_t src_bytes_each,
                                 uint8_t* dst, size_t dst_bytes,
                                 uint32_t N, uint32_t K, bool is_int4,
                                 MgWeightPackDesc* desc = nullptr) {
    size_t need = 0u;
    if (!src_g || !src_u || !dst || !mg_prepack_compute_bytes(MgPrepackMode::GateUpPair, N, K, is_int4, need)) return false;
    const size_t row_bytes = static_cast<size_t>(K >> 1u);
    size_t expect_src = 0u;
    if (!mg_checked_mul(static_cast<size_t>(N), row_bytes, expect_src)) return false;
    if (src_bytes_each < expect_src || dst_bytes < need) return false;

    const size_t n_tiles = static_cast<size_t>(N >> 5u);
    const size_t k_tiles = static_cast<size_t>(K >> 6u);
    for (size_t nt = 0u; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 32u;
        for (size_t kt = 0u; kt < k_tiles; ++kt) {
            const size_t tile_id = nt * k_tiles + kt;
            uint8_t* dst_g = dst + tile_id * 2048u;
            uint8_t* dst_u = dst_g + 1024u;
            for (size_t r = 0u; r < 32u; ++r) {
                const size_t soff = (n0 + r) * row_bytes + kt * 32u;
                std::memcpy(dst_g + r * 32u, src_g + soff, 32u);
                std::memcpy(dst_u + r * 32u, src_u + soff, 32u);
            }
        }
    }
    if (desc) {
        *desc = MgWeightPackDesc{MgPrepackMode::GateUpPair, 1u, N, K, 32u, 64u, is_int4 ? 256u : 16u, is_int4, need};
    }
    return true;
}

inline bool mg_unpack_gate_up_pair(const uint8_t* src, size_t src_bytes,
                                   uint8_t* dst_g, uint8_t* dst_u, size_t dst_bytes_each,
                                   uint32_t N, uint32_t K, bool is_int4) {
    size_t need = 0u;
    if (!src || !dst_g || !dst_u || !mg_prepack_compute_bytes(MgPrepackMode::GateUpPair, N, K, is_int4, need)) return false;
    const size_t row_bytes = static_cast<size_t>(K >> 1u);
    size_t expect_dst = 0u;
    if (!mg_checked_mul(static_cast<size_t>(N), row_bytes, expect_dst)) return false;
    if (src_bytes < need || dst_bytes_each < expect_dst) return false;

    const size_t n_tiles = static_cast<size_t>(N >> 5u);
    const size_t k_tiles = static_cast<size_t>(K >> 6u);
    for (size_t nt = 0u; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 32u;
        for (size_t kt = 0u; kt < k_tiles; ++kt) {
            const size_t tile_id = nt * k_tiles + kt;
            const uint8_t* src_g = src + tile_id * 2048u;
            const uint8_t* src_u = src_g + 1024u;
            for (size_t r = 0u; r < 32u; ++r) {
                const size_t doff = (n0 + r) * row_bytes + kt * 32u;
                std::memcpy(dst_g + doff, src_g + r * 32u, 32u);
                std::memcpy(dst_u + doff, src_u + r * 32u, 32u);
            }
        }
    }
    return true;
}

// E31: INT4 4,224-byte super-block = 4 * (32x64 weight tiles = 1,024 B) + 32 * half2 scale/offset (128 B).
//      blk256_id = (n / 32) * (K / 256) + (b / 128)
//      sub_k = (b / 32) & 3
//      w_dst_off = blk256_id * 4224 + sub_k * 1024 + (n % 32) * 32 + (b % 32)
//      sc_dst_off = blk256_id * 4224 + 4096 + (n % 32) * 4
inline bool mg_pack_sg8_32x64_sc_int4(const uint8_t* src_w, size_t src_w_bytes,
                                      const uint8_t* src_sc, size_t src_sc_bytes,
                                      uint8_t* dst, size_t dst_bytes,
                                      uint32_t N, uint32_t K,
                                      MgWeightPackDesc* desc = nullptr) {
    size_t need = 0u;
    if (!src_w || !src_sc || !dst ||
        !mg_prepack_compute_bytes(MgPrepackMode::Sg8_32x64_Sc, N, K, true, need)) return false;
    const size_t row_bytes = static_cast<size_t>(K >> 1u);
    const size_t sc_row_bytes = static_cast<size_t>(K >> 8u) * 4u;
    size_t expect_w = 0u, expect_sc = 0u;
    if (!mg_checked_mul(static_cast<size_t>(N), row_bytes, expect_w) ||
        !mg_checked_mul(static_cast<size_t>(N), sc_row_bytes, expect_sc)) return false;
    if (src_w_bytes < expect_w || src_sc_bytes < expect_sc || dst_bytes < need) return false;

    const size_t n_tiles = static_cast<size_t>(N >> 5u);
    const size_t k_blks = static_cast<size_t>(K >> 8u);
    for (size_t nt = 0u; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 32u;
        for (size_t kb = 0u; kb < k_blks; ++kb) {
            uint8_t* blk = dst + (nt * k_blks + kb) * 4224u;
            for (size_t r = 0u; r < 32u; ++r) {
                const uint8_t* wr = src_w + (n0 + r) * row_bytes + kb * 128u;
                for (size_t sk = 0u; sk < 4u; ++sk) {
                    std::memcpy(blk + sk * 1024u + r * 32u, wr + sk * 32u, 32u);
                }
                const uint8_t* sr = src_sc + (n0 + r) * sc_row_bytes + kb * 4u;
                std::memcpy(blk + 4096u + r * 4u, sr, 4u);
            }
        }
    }
    if (desc) {
        *desc = MgWeightPackDesc{MgPrepackMode::Sg8_32x64_Sc, 1u, N, K, 32u, 64u, 256u, true, need};
    }
    return true;
}

inline bool mg_unpack_sg8_32x64_sc_int4(const uint8_t* src, size_t src_bytes,
                                        uint8_t* dst_w, size_t dst_w_bytes,
                                        uint8_t* dst_sc, size_t dst_sc_bytes,
                                        uint32_t N, uint32_t K) {
    size_t need = 0u;
    if (!src || !dst_w || !dst_sc ||
        !mg_prepack_compute_bytes(MgPrepackMode::Sg8_32x64_Sc, N, K, true, need)) return false;
    const size_t row_bytes = static_cast<size_t>(K >> 1u);
    const size_t sc_row_bytes = static_cast<size_t>(K >> 8u) * 4u;
    size_t expect_w = 0u, expect_sc = 0u;
    if (!mg_checked_mul(static_cast<size_t>(N), row_bytes, expect_w) ||
        !mg_checked_mul(static_cast<size_t>(N), sc_row_bytes, expect_sc)) return false;
    if (src_bytes < need || dst_w_bytes < expect_w || dst_sc_bytes < expect_sc) return false;

    const size_t n_tiles = static_cast<size_t>(N >> 5u);
    const size_t k_blks = static_cast<size_t>(K >> 8u);
    for (size_t nt = 0u; nt < n_tiles; ++nt) {
        const size_t n0 = nt * 32u;
        for (size_t kb = 0u; kb < k_blks; ++kb) {
            const uint8_t* blk = src + (nt * k_blks + kb) * 4224u;
            for (size_t r = 0u; r < 32u; ++r) {
                uint8_t* wr = dst_w + (n0 + r) * row_bytes + kb * 128u;
                for (size_t sk = 0u; sk < 4u; ++sk) {
                    std::memcpy(wr + sk * 32u, blk + sk * 1024u + r * 32u, 32u);
                }
                uint8_t* sr = dst_sc + (n0 + r) * sc_row_bytes + kb * 4u;
                std::memcpy(sr, blk + 4096u + r * 4u, 4u);
            }
        }
    }
    return true;
}

} // namespace ink
