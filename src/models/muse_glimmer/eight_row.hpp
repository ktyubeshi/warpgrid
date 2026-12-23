#pragma once

#include "models/muse_glimmer/config.hpp"
#include <cstdint>
#include <cstring>

namespace ink {

inline bool mg_eight_row_requested(const char* value) {
    return value && std::strcmp(value, "1") == 0;
}

// Supply resolved values after loading weights and settling the weight layout.
// The ordinary split-K path must already be the selected path for M=8.
struct MgEightRowSupport {
    const char* gpu_name = nullptr;
    MgOptProfile profile = MgOptProfile::Legacy;
    int slots = 0;
    int sg8_mode = 0;
    uint32_t linear_multi_m_max = 0;
    uint32_t verify_v2_min_m = 0;
    bool metal4 = false;
    bool int4_only = false;
    bool subnorm = false;  // resolved fc6_int4_subnorm_alu
    bool prepack_off = false;
    bool resident_off = false;
};

inline bool mg_eight_row_supported(const MuseGlimmerConfig& cfg, const MgEightRowSupport& s) {
    return s.gpu_name && std::strcmp(s.gpu_name, "Apple M3 Ultra") == 0 &&
           s.profile == MgOptProfile::M3Ultra && s.metal4 && s.slots == 1 &&
           s.int4_only && s.subnorm && s.prepack_off && s.resident_off &&
           s.sg8_mode == -1 && s.linear_multi_m_max == 3 && s.verify_v2_min_m == 9 &&
           cfg.num_hidden_layers == 52 && cfg.hidden_size == 6656 && cfg.intermediate_size == 19968 &&
           cfg.num_attention_heads == 32 && cfg.num_key_value_heads == 2 && cfg.head_dim == 128 &&
           cfg.vocab_size == 202048;
}

// Original zero-offset, dense buffers from load_nvfp4. One half2 (scale,
// offset) per 256 inputs. Check each projection against its own expected shape.
inline bool mg_eight_row_weight(bool int4, uint32_t n, uint32_t k,
                                uint64_t packed_bytes, uint64_t scale_bytes,
                                uint32_t expected_n, uint32_t expected_k) {
    return int4 && n == expected_n && k == expected_k &&
           n != 0 && (n & 31u) == 0 && k != 0 && (k & 255u) == 0 &&
           packed_bytes == uint64_t(n) * (k / 2u) &&
           scale_bytes == uint64_t(n) * (k / 256u) * 4u;
}

// Keep caller, actual dimensions, split count and PSO checks at the bind site.
inline bool mg_eight_row_verify(bool verify_rows, uint32_t m, uint32_t cold_rows, bool use_pk) {
    return verify_rows && m == 8 && cold_rows == 0 && !use_pk;
}

} // namespace ink
