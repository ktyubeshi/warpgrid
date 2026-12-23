#pragma once
#include "json.hpp"
#include "models/muse_glimmer/draft_width.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

struct MuseGlimmerConfig {
    int vocab_size = 202048;
    int unpadded_vocab_size = 202048;
    int hidden_size = 6656;
    int intermediate_size = 19968;
    int num_hidden_layers = 52;
    int num_attention_heads = 32;
    int num_key_value_heads = 2;
    int head_dim = 128;
    int sliding_window = 2048;
    int sliding_window_size = 2048;
    int max_position_embeddings = 1048576;
    int rel_extent = 0;

    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float qk_scale_factor = 3.87f;
    float output_multiplier = 0.19611613513818404f;
    float final_logit_softcapping = 20.0f;
    float rope_theta = 500000.0f;

    int bos_token_id = 200000;
    int eos_token_id = 200001;
    int eot_token_id = 200008;
    int pad_token_id = 200018;
    bool tie_word_embeddings = false;

    std::vector<bool> is_sliding_layer;
    std::vector<float> layer_rope_theta;

    bool is_sliding(int layer_idx) const {
        return layer_idx >= 0 && layer_idx < (int)is_sliding_layer.size() && is_sliding_layer[layer_idx];
    }

    float rope_theta_for_layer(int layer_idx) const {
        if (layer_idx >= 0 && layer_idx < (int)layer_rope_theta.size()) {
            return layer_rope_theta[layer_idx];
        }
        return is_sliding(layer_idx) ? rope_theta : 0.0f;
    }

    bool is_nope(int layer_idx) const {
        return rope_theta_for_layer(layer_idx) <= 0.0f;
    }

    int num_sliding_layers() const {
        int n = 0;
        for (bool b : is_sliding_layer) {
            if (b) ++n;
        }
        return n;
    }

    int num_full_layers() const {
        return num_hidden_layers - num_sliding_layers();
    }

    // CLI only. Prefill predicts the first output, so N outputs require
    // N-1 additional input rows. Compare before narrowing the prompt length.
    void check_bench_context(int max_seq, int prefill, size_t prompt, int outputs) const {
        const int limit = std::min(max_seq, max_position_embeddings);
        if (limit <= 0 || prefill < 0 || (!prefill && outputs < 1))
            throw std::invalid_argument("MuseGlimmer requires positive context and benchmark lengths");
        if (prefill) {
            if (prefill > limit)
                throw std::out_of_range("MuseGlimmer --bench-prefill " + std::to_string(prefill) +
                    " exceeds effective context " + std::to_string(limit));
            return;
        }
        if (!prompt || prompt > size_t(limit))
            throw std::out_of_range("MuseGlimmer prompt length " + std::to_string(prompt) +
                " outside effective context 1.." + std::to_string(limit));
        const int available = limit - int(prompt) + 1;
        if (outputs > available)
            throw std::out_of_range("MuseGlimmer --bench-tokens " + std::to_string(outputs) +
                " exceeds maximum " + std::to_string(available) + " for " + std::to_string(prompt) +
                " prompt tokens and effective context " + std::to_string(limit));
    }

    static constexpr int kDefaultSwaSlack = 8192;

    int sliding_kv_cap_for(int max_seq_len, int max_batch_tokens) const {
        const int slack = std::max(max_batch_tokens, kDefaultSwaSlack);
        return static_cast<int>(std::min<int64_t>(max_seq_len, static_cast<int64_t>(sliding_window) + slack));
    }

    int inplace_max_truncate_for(int max_seq_len, int max_batch_tokens) const {
        const int cap = sliding_kv_cap_for(max_seq_len, max_batch_tokens);
        return cap >= max_seq_len ? max_seq_len : std::max(0, cap - sliding_window);
    }

    static int dflash2_kv_cap_for(int df2_window) {
        if (df2_window > INT32_MAX - kDefaultSwaSlack)
            throw std::invalid_argument("DFlash2 sliding window exceeds ring capacity");
        return std::max(df2_window, 2048) + kDefaultSwaSlack;
    }

    static bool is_muse_glimmer_model_dir(const std::string& model_dir) {
        std::ifstream f(model_dir + "/config.json");
        if (!f) return false;
        std::stringstream ss;
        ss << f.rdbuf();
        try {
            auto root = json::parse(ss.str());
            if (root.contains("model_type") && root["model_type"].is_string()) {
                const std::string& mt = root["model_type"].as_str();
                if (mt == "muse_glimmer" || mt == "muse_glimmer_text") return true;
            }
            if (root.contains("text_config") && root["text_config"].is_object() &&
                root["text_config"].contains("model_type") && root["text_config"]["model_type"].is_string()) {
                const std::string& mt = root["text_config"]["model_type"].as_str();
                if (mt == "muse_glimmer" || mt == "muse_glimmer_text") return true;
            }
            if (root.contains("architectures") && root["architectures"].is_array()) {
                for (const auto& a : root["architectures"].arr) {
                    if (a.is_string() && a.as_str().find("MuseGlimmer") != std::string::npos) return true;
                }
            }
        } catch (...) {
        }
        return false;
    }

    static MuseGlimmerConfig parse(const json::Value& root) {
        const auto& tc = (root.contains("text_config") && root["text_config"].is_object())
                             ? root["text_config"]
                             : root;
        MuseGlimmerConfig c;
        c.vocab_size = tc["vocab_size"].as_int(c.vocab_size);
        c.unpadded_vocab_size = c.vocab_size;
        c.hidden_size = tc["hidden_size"].as_int(c.hidden_size);
        c.intermediate_size = tc["intermediate_size"].as_int(c.intermediate_size);
        c.num_hidden_layers = tc["num_hidden_layers"].as_int(c.num_hidden_layers);
        c.num_attention_heads = tc["num_attention_heads"].as_int(c.num_attention_heads);
        c.num_key_value_heads = tc["num_key_value_heads"].as_int(c.num_key_value_heads);
        c.head_dim = tc["head_dim"].as_int(c.hidden_size / std::max(1, c.num_attention_heads));
        c.sliding_window = tc["sliding_window"].as_int(c.sliding_window);
        c.sliding_window_size = c.sliding_window;
        c.max_position_embeddings = tc["max_position_embeddings"].as_int(c.max_position_embeddings);
        c.rms_norm_eps = (float)tc["rms_norm_eps"].as_double(c.rms_norm_eps);
        c.post_norm_eps = (float)tc["post_norm_eps"].as_double(c.post_norm_eps);
        c.qk_scale_factor = (float)tc["qk_scale_factor"].as_double(c.qk_scale_factor);
        c.output_multiplier = (float)tc["output_multiplier"].as_double(c.output_multiplier);
        c.final_logit_softcapping = (float)tc["final_logit_softcapping"].as_double(c.final_logit_softcapping);
        c.bos_token_id = tc["bos_token_id"].as_int(c.bos_token_id);
        c.eos_token_id = tc["eos_token_id"].as_int(c.eos_token_id);
        c.pad_token_id = tc["pad_token_id"].as_int(c.pad_token_id);
        if (tc.contains("tie_word_embeddings") && tc["tie_word_embeddings"].is_bool()) {
            c.tie_word_embeddings = tc["tie_word_embeddings"].as_bool(false);
        }
        if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
            c.rope_theta = (float)tc["rope_parameters"]["rope_theta"].as_double(c.rope_theta);
        } else if (tc.contains("rope_theta")) {
            c.rope_theta = (float)tc["rope_theta"].as_double(c.rope_theta);
        }

        c.is_sliding_layer.assign(c.num_hidden_layers, false);
        if (tc.contains("layer_types") && tc["layer_types"].is_array()) {
            const auto& arr = tc["layer_types"].arr;
            for (int i = 0; i < c.num_hidden_layers && i < (int)arr.size(); ++i) {
                c.is_sliding_layer[i] = (arr[i].as_str() == "sliding_attention");
            }
        } else {
            for (int i = 0; i < c.num_hidden_layers; ++i) {
                c.is_sliding_layer[i] = ((i % 4) != 3);
            }
        }

        c.layer_rope_theta.assign(c.num_hidden_layers, 0.0f);
        if (tc.contains("layer_rope_theta") && tc["layer_rope_theta"].is_array()) {
            const auto& arr = tc["layer_rope_theta"].arr;
            for (int i = 0; i < c.num_hidden_layers && i < (int)arr.size(); ++i) {
                c.layer_rope_theta[i] = (float)arr[i].as_double(0.0);
            }
        } else {
            for (int i = 0; i < c.num_hidden_layers; ++i) {
                c.layer_rope_theta[i] = c.is_sliding_layer[i] ? c.rope_theta : 0.0f;
            }
        }
        return c;
    }

    static MuseGlimmerConfig load(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("Cannot open MuseGlimmer config.json: " + path);
        std::stringstream ss;
        ss << f.rdbuf();
        return parse(json::parse(ss.str()));
    }
};

inline void muse_glimmer_rmsnorm_cpu(const float* x, const float* w, float* out, int dim, float eps) {
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) {
        double v = (double)x[i];
        ss += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt((float)(ss / (double)dim) + eps);
    if (w) {
        for (int i = 0; i < dim; ++i) out[i] = x[i] * inv_rms * w[i];
    } else {
        for (int i = 0; i < dim; ++i) out[i] = x[i] * inv_rms;
    }
}

inline void muse_glimmer_centered_rmsnorm_cpu(const float* x, const float* w, float* out, int dim, float eps) {
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) {
        double v = (double)x[i];
        ss += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt((float)(ss / (double)dim) + eps);
    for (int i = 0; i < dim; ++i) {
        out[i] = x[i] * inv_rms * (1.0f + w[i]);
    }
}

inline void muse_glimmer_normed_embedding_cpu(const float* raw_row, float* out, int dim, float eps) {
    muse_glimmer_rmsnorm_cpu(raw_row, nullptr, out, dim, eps);
}

inline void muse_glimmer_qk_norm_cpu(
    const float* q_in, const float* k_in, float* q_out, float* k_out,
    int n_q_heads, int n_kv_heads, int head_dim, float eps, float qk_scale_factor) {
    for (int h = 0; h < n_q_heads; ++h) {
        const float* src = q_in + h * head_dim;
        float* dst = q_out + h * head_dim;
        muse_glimmer_rmsnorm_cpu(src, nullptr, dst, head_dim, eps);
        for (int d = 0; d < head_dim; ++d) dst[d] *= qk_scale_factor;
    }
    for (int h = 0; h < n_kv_heads; ++h) {
        muse_glimmer_rmsnorm_cpu(k_in + h * head_dim, nullptr, k_out + h * head_dim, head_dim, eps);
    }
}

inline void muse_glimmer_attn_gate_cpu(const float* attn_out, const float* gate_in, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        const float sig = 1.0f / (1.0f + std::exp(-gate_in[i]));
        out[i] = attn_out[i] * sig;
    }
}

inline void muse_glimmer_logit_softcap_cpu(float* logits, int vocab, float output_multiplier, float softcap) {
    if (softcap > 0.0f) {
        const float scale = output_multiplier / softcap;
        for (int i = 0; i < vocab; ++i) {
            logits[i] = softcap * std::tanh(logits[i] * scale);
        }
    } else if (output_multiplier != 1.0f) {
        for (int i = 0; i < vocab; ++i) {
            logits[i] *= output_multiplier;
        }
    }
}

constexpr uint32_t kMgMaxAttnDecodeT = 16u;
constexpr uint32_t kMgMaxAttnSplits = 64u;

constexpr size_t mg_attn_scratch_records_per_head(
    uint32_t max_decode_t = kMgMaxAttnDecodeT,
    uint32_t max_splits = kMgMaxAttnSplits) {
    return (size_t)max_decode_t * (size_t)max_splits;
}

struct MgEnvParseResult {
    int mode = -1;
    bool valid = true;
    bool clamped = false;
};

// Opt-in for short target verification. Match the partition of each
// single-row decode, including rounds crossing a split-count boundary.
inline constexpr int kMgDecodeSplits = -2;

inline uint32_t mg_decode_splits(uint32_t length) {
    return length < 128u ? 1u : length < 256u ? 8u : length < 1024u ? 16u :
           length < 4096u ? 32u : 64u;
}

inline uint32_t mg_decode_span(uint32_t pos, uint32_t rows, uint32_t window) {
    auto splits = [window](uint32_t n) {
        return mg_decode_splits(window ? std::min(window, n) : n);
    };
    uint32_t n = 0;
    while (n < rows && splits(pos+n+1) == splits(pos+1)) ++n;
    return n;
}

inline MgEnvParseResult muse_glimmer_parse_attn_split_kv_env(const char* ev) {
    MgEnvParseResult r{-1, true, false};
    if (!ev || ev[0] == '\0') return r;
    if (std::strcmp(ev, "decode") == 0) return {kMgDecodeSplits, true, false};
    if (std::strcmp(ev, "auto") == 0) {
        r.mode = -1;
        return r;
    }
    if (std::strcmp(ev, "off") == 0) {
        r.mode = 0;
        return r;
    }
    errno = 0;
    char* end = nullptr;
    const bool bad_prefix = (std::isspace((unsigned char)ev[0]) != 0);
    const long v = bad_prefix ? -1L : std::strtol(ev, &end, 10);
    if (bad_prefix || end == ev || *end != '\0' || errno != 0 || v < 0L) {
        r.mode = -1;
        r.valid = false;
        return r;
    }
    if (v <= 1L) {
        r.mode = 0;
    } else if (v > (long)kMgMaxAttnSplits) {
        r.mode = (int)kMgMaxAttnSplits;
        r.clamped = true;
    } else {
        r.mode = (int)v;
    }
    return r;
}

inline MgEnvParseResult muse_glimmer_parse_gqa_attn_env(const char* ev) {
    MgEnvParseResult r{-1, true, false};
    if (!ev || ev[0] == '\0') return r;
    if (std::strcmp(ev, "auto") == 0) {
        r.mode = -1;
    } else if (std::strcmp(ev, "0") == 0 || std::strcmp(ev, "off") == 0 ||
               std::strcmp(ev, "false") == 0) {
        r.mode = 0;
    } else if (std::strcmp(ev, "1") == 0 || std::strcmp(ev, "on") == 0 ||
               std::strcmp(ev, "true") == 0) {
        r.mode = 1;
    } else {
        r.mode = -1;
        r.valid = false;
    }
    return r;
}

inline MgEnvParseResult parse_mg_gqa_balanced_split_env(const char* raw) {
    return muse_glimmer_parse_gqa_attn_env(raw);
}

inline bool resolve_mg_gqa_balanced_split_enabled(int mode) {
    return mode == 1;
}

inline void mg_gqa_split_tile_range(uint32_t sp, uint32_t num_splits, uint32_t n_kv_tiles,
                                    uint32_t& t0, uint32_t& t1) {
    if (num_splits == 0u || sp >= num_splits || n_kv_tiles == 0u) {
        t0 = 0u;
        t1 = 0u;
        return;
    }
    t0 = (uint32_t)(((uint64_t)sp * (uint64_t)n_kv_tiles) / (uint64_t)num_splits);
    t1 = (uint32_t)(((uint64_t)(sp + 1u) * (uint64_t)n_kv_tiles) / (uint64_t)num_splits);
}

inline MgEnvParseResult parse_mg_df2_attn_gqa_env(const char* raw) {
    MgEnvParseResult r{-1, true, false};
    if (!raw || raw[0] == '\0' || std::strcmp(raw, "auto") == 0) {
        r.mode = -1;
    } else if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "off") == 0 ||
               std::strcmp(raw, "false") == 0) {
        r.mode = 0;
    } else if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "on") == 0 ||
               std::strcmp(raw, "true") == 0 || std::strcmp(raw, "bf16") == 0) {
        r.mode = 1;
    } else if (std::strcmp(raw, "2") == 0 || std::strcmp(raw, "f32") == 0 ||
               std::strcmp(raw, "exact") == 0) {
        r.mode = 2;
    } else {
        r.mode = -1;
        r.valid = false;
    }
    return r;
}

inline int resolve_mg_df2_attn_gqa_kind(int mode) {
    return (mode == 2) ? 2 : ((mode == 1) ? 1 : 0);
}

inline bool resolve_mg_df2_attn_gqa_enabled(int mode) {
    return resolve_mg_df2_attn_gqa_kind(mode) > 0;
}

inline const char* mg_df2_attn_gqa_mode_name(int kind) {
    return (kind == 2) ? "f32" : ((kind == 1) ? "on" : "off");
}

inline uint32_t resolve_mg_df2_attn_gqa_splits(uint32_t anchor_pos, uint32_t B, uint32_t window_size) {
    uint32_t hist = (window_size > 0u && anchor_pos > window_size) ? window_size : anchor_pos;
    uint32_t n_eff = hist + B;
    uint32_t n_tiles = (n_eff + 63u) / 64u;
    if (n_tiles <= 1u) return 1u;
    uint32_t sp = (n_eff < 256u) ? 2u : (n_eff < 1024u) ? 4u : 8u;
    return (sp < n_tiles) ? sp : n_tiles;
}

inline uint32_t resolve_mg_df2_attn_f32_splits(uint32_t anchor_pos, uint32_t B, uint32_t window_size) {
    uint32_t hist = (window_size > 0u && anchor_pos > window_size) ? window_size : anchor_pos;
    uint32_t n_eff = hist + B;
    uint32_t n_tiles = (n_eff + 15u) / 16u;
    if (n_tiles <= 2u) return 1u;
    uint32_t sp = (n_eff < 128u) ? 2u : (n_eff < 512u) ? 4u : (n_eff < 1536u) ? 8u : 16u;
    return (sp < n_tiles) ? sp : n_tiles;
}

inline MgEnvParseResult parse_mg_attn_t1_gqa_env(const char* raw) {
    return muse_glimmer_parse_gqa_attn_env(raw);
}

inline bool resolve_mg_attn_t1_gqa_enabled(int mode) {
    return mode == 1;
}

inline uint32_t resolve_mg_attn_t1_gqa_splits(uint32_t eff_kv, uint32_t max_records_per_head) {
    if (eff_kv < 256u || max_records_per_head < 2u) return 0u;
    uint32_t sp = (eff_kv < 1024u) ? 16u : (eff_kv < 2048u) ? 32u : 64u;
    uint32_t max_by_kv = (eff_kv + 31u) / 32u;
    if (sp > max_by_kv) sp = max_by_kv;
    if (sp > max_records_per_head) sp = max_records_per_head;
    return (sp >= 2u) ? sp : 0u;
}

inline MgEnvParseResult parse_mg_prefix_blit_coalesce_env(const char* raw) {
    return muse_glimmer_parse_gqa_attn_env(raw);
}

inline bool resolve_mg_prefix_blit_coalesce_enabled(int mode) {
    return mode == 1;
}

// A boundary snapshot is resumed at exactly its saved position. It never
// serves an in-place rewind. Keep the larger live ring for prefill and
// rollback, and optionally pack only the forward-visible history on save.
struct MgSnapshotRing {
    uint32_t capacity = 0;
    uint32_t stored = 0;

    static MgSnapshotRing layout(uint32_t cap, int window, bool compact) {
        return {cap, compact && window > 0 ? std::min(cap, (uint32_t)window) : cap};
    }

    struct Span {
        uint32_t live_row = 0;
        uint32_t saved_row = 0;
        uint32_t count = 0;
    };

    std::array<Span, 2> spans(uint32_t pos) const {
        std::array<Span, 2> result{};
        if (!pos || !stored || stored > capacity) return result;
        if (stored == capacity) {
            result[0].count = capacity; // preserve the original full-ring representation
            return result;
        }
        const uint32_t count = std::min(pos, stored);
        const uint32_t begin = (pos - count) % capacity;
        const uint32_t first = std::min(count, capacity - begin);
        result[0] = {begin, 0, first};
        result[1] = {0, first, count - first};
        return result;
    }
};

struct MgBlitBlockRun {
    int logical_start = 0;
    int32_t phys_start = 0;
    int count = 0;
};

inline std::vector<MgBlitBlockRun> mg_coalesce_kv_block_runs(
    const int32_t* blk_tbl, int start_blk, int end_blk) {
    std::vector<MgBlitBlockRun> runs;
    if (!blk_tbl || start_blk < 0 || end_blk <= start_blk) return runs;
    MgBlitBlockRun cur{start_blk, blk_tbl[start_blk], 1};
    for (int b = start_blk + 1; b < end_blk; ++b) {
        const int32_t phys = blk_tbl[b];
        if (cur.phys_start >= 0 && phys >= 0 &&
            (int64_t)phys == (int64_t)cur.phys_start + (int64_t)cur.count) {
            cur.count += 1;
        } else {
            runs.push_back(cur);
            cur = MgBlitBlockRun{b, phys, 1};
        }
    }
    runs.push_back(cur);
    return runs;
}

enum class MgAttnKernel : uint8_t {
    LegacyDecode = 0,
    LegacyPrefill = 1,
    GqaSram32 = 2,
    GqaDevq64 = 3
};

enum class MgAttnFallback : uint8_t {
    None = 0,
    SplitDisabled = 1,
    GqaDisabled = 2,
    NonMetal4 = 3,
    SingleToken = 4,
    UnsupportedGeometry = 5,
    BelowKvThreshold = 6,
    MissingGqaPso = 7,
    MissingGqaReduceToSplitDecode = 8,
    MissingReducePsoUnsplit = 9,
    MissingScratchUnsplit = 10,
    ClampedByMaxSplits = 11,
    ClampedByKvTiles = 12,
    ClampedByScratch = 13,
    Count = 14
};

inline const char* mg_attn_kernel_name(MgAttnKernel k) {
    switch (k) {
        case MgAttnKernel::LegacyDecode: return "legacy_decode";
        case MgAttnKernel::LegacyPrefill: return "legacy_prefill";
        case MgAttnKernel::GqaSram32: return "gqa_sram32";
        case MgAttnKernel::GqaDevq64: return "gqa_devq64";
    }
    return "unknown";
}

inline const char* mg_attn_fallback_name(MgAttnFallback f) {
    switch (f) {
        case MgAttnFallback::None: return "none";
        case MgAttnFallback::SplitDisabled: return "split_disabled";
        case MgAttnFallback::GqaDisabled: return "gqa_disabled";
        case MgAttnFallback::NonMetal4: return "non_metal4";
        case MgAttnFallback::SingleToken: return "single_token";
        case MgAttnFallback::UnsupportedGeometry: return "unsupported_geometry";
        case MgAttnFallback::BelowKvThreshold: return "below_kv_threshold";
        case MgAttnFallback::MissingGqaPso: return "missing_gqa_pso";
        case MgAttnFallback::MissingGqaReduceToSplitDecode: return "missing_gqa_reduce_to_split_decode";
        case MgAttnFallback::MissingReducePsoUnsplit: return "missing_reduce_pso_unsplit";
        case MgAttnFallback::MissingScratchUnsplit: return "missing_scratch_unsplit";
        case MgAttnFallback::ClampedByMaxSplits: return "clamped_by_max_splits";
        case MgAttnFallback::ClampedByKvTiles: return "clamped_by_kv_tiles";
        case MgAttnFallback::ClampedByScratch: return "clamped_by_scratch";
        case MgAttnFallback::Count: break;
    }
    return "unknown";
}

struct MgAttnPlanInput {
    bool is_sliding = false;
    uint32_t T = 0u;
    uint32_t start_pos = 0u;
    uint32_t sliding_window = 0u;
    uint32_t Hq = 0u;
    uint32_t Hkv = 0u;
    uint32_t HD = 0u;
    uint32_t kv_cap = 0u;
    bool metal4_lib = false;
    int gqa_mode = -1;       // -1=auto, 0=off, 1=on
    int split_kv_mode = -1;  // -2=decode, -1=auto, 0=off (0/1/"off"), 2..64=explicit splits
    bool has_decode_splitkv = false;
    bool has_decode_reduce = false;
    bool has_qk_gqa = false;
    bool has_gqa_sram32 = false;
    bool has_gqa_devq64 = false;
    bool has_gqa_reduce = false;
    size_t q_gqa_cap_tokens = 0u;
    size_t scratch_records_per_head = 0u;
};

struct MgAttnPlan {
    MgAttnKernel kernel = MgAttnKernel::LegacyDecode;
    uint32_t eff_kv = 0u;
    uint32_t n_kv_tiles = 1u;
    uint32_t splits_requested = 1u;
    uint32_t splits_actual = 1u;
    bool uses_reduce = false;
    MgAttnFallback fallback_reason = MgAttnFallback::None;
};

inline MgAttnPlan muse_glimmer_resolve_attention_plan(const MgAttnPlanInput& in) {
    MgAttnPlan plan;
    const uint32_t sw = in.is_sliding ? in.sliding_window : 0u;
    const uint32_t max_pos = in.start_pos + (in.T > 0u ? in.T - 1u : 0u);
    const uint32_t eff_kv = (sw > 0u && max_pos >= sw) ? sw : (max_pos + 1u);
    const uint32_t k_begin = (sw > 0u && in.start_pos >= sw) ? (in.start_pos - sw + 1u) : 0u;
    const uint32_t k_span = (max_pos + 1u > k_begin) ? (max_pos + 1u - k_begin) : 1u;
    const uint32_t n_kv_tiles = (k_span + 63u) >> 6u;
    plan.eff_kv = eff_kv;
    plan.n_kv_tiles = std::max(1u, n_kv_tiles);

    const bool decode_splits = in.split_kv_mode == kMgDecodeSplits && in.T <= 8u;
    auto resolve_legacy = [&](MgAttnFallback initial_reason) {
        plan.fallback_reason = initial_reason;
        if (in.T >= kMgMaxAttnDecodeT && in.HD == 128u) {
            plan.kernel = MgAttnKernel::LegacyPrefill;
            plan.splits_requested = (in.split_kv_mode >= 2) ? (uint32_t)in.split_kv_mode : 1u;
            plan.splits_actual = 1u;
            plan.uses_reduce = false;
            if (in.split_kv_mode == 0 && plan.fallback_reason == MgAttnFallback::None) {
                plan.fallback_reason = MgAttnFallback::SplitDisabled;
            }
            return plan;
        }
        plan.kernel = MgAttnKernel::LegacyDecode;
        if (in.split_kv_mode == 0) {
            plan.splits_requested = 1u;
            plan.splits_actual = 1u;
            plan.uses_reduce = false;
            if (plan.fallback_reason == MgAttnFallback::None) {
                plan.fallback_reason = MgAttnFallback::SplitDisabled;
            }
            return plan;
        }
        uint32_t auto_dec_sp = 1u;
        if (eff_kv >= 128u) {
            if (in.T == 1u || decode_splits) {
                auto_dec_sp = mg_decode_splits(eff_kv);
            } else {
                auto_dec_sp = (eff_kv < 400u) ? 8u
                            : (eff_kv < 4096u) ? 16u
                            : (eff_kv < 16384u) ? 32u : 64u;
            }
        }
        const uint32_t want_sp = (in.split_kv_mode >= 2) ? (uint32_t)in.split_kv_mode : auto_dec_sp;
        plan.splits_requested = want_sp;
        if (want_sp <= 1u || in.T == 0u || in.T >= kMgMaxAttnDecodeT || in.Hq == 0u || in.HD != 128u) {
            plan.splits_actual = 1u;
            plan.uses_reduce = false;
            return plan;
        }
        if (!in.has_decode_splitkv || !in.has_decode_reduce) {
            plan.splits_actual = 1u;
            plan.uses_reduce = false;
            if (plan.fallback_reason == MgAttnFallback::None) {
                plan.fallback_reason = MgAttnFallback::MissingReducePsoUnsplit;
            }
            return plan;
        }
        if (in.scratch_records_per_head < (size_t)in.T * 2u) {
            plan.splits_actual = 1u;
            plan.uses_reduce = false;
            if (plan.fallback_reason == MgAttnFallback::None) {
                plan.fallback_reason = (in.scratch_records_per_head == 0u)
                    ? MgAttnFallback::MissingScratchUnsplit
                    : MgAttnFallback::ClampedByScratch;
            }
            return plan;
        }
        uint32_t sp = want_sp;
        if (sp > kMgMaxAttnSplits) {
            sp = kMgMaxAttnSplits;
            if (plan.fallback_reason == MgAttnFallback::None) {
                plan.fallback_reason = MgAttnFallback::ClampedByMaxSplits;
            }
        }
        const uint32_t max_sp_mem = (uint32_t)(in.scratch_records_per_head / (size_t)in.T);
        if (sp > max_sp_mem) {
            sp = max_sp_mem;
            if (plan.fallback_reason == MgAttnFallback::None) {
                plan.fallback_reason = MgAttnFallback::ClampedByScratch;
            }
        }
        plan.splits_actual = std::max(1u, sp);
        plan.uses_reduce = (plan.splits_actual > 1u);
        return plan;
    };

    MgAttnFallback gqa_skip_reason = MgAttnFallback::None;
    if (in.gqa_mode == 0 || (decode_splits && in.T > 1u)) {
        return resolve_legacy(MgAttnFallback::GqaDisabled);
    }
    if (!in.metal4_lib) {
        return resolve_legacy(MgAttnFallback::NonMetal4);
    }
    if (in.T < 2u) {
        return resolve_legacy(MgAttnFallback::SingleToken);
    }
    if (in.HD != 128u || in.Hkv == 0u || in.Hq < in.Hkv || (in.Hq % in.Hkv) != 0u || in.kv_cap == 0u) {
        return resolve_legacy(MgAttnFallback::UnsupportedGeometry);
    }

    const uint32_t G = in.Hq / in.Hkv;
    const bool sram32_geom = (G >= 2u && G <= 32u && (32u % G) == 0u);
    const bool devq64_geom = (G >= 2u && G <= 64u && (64u % G) == 0u);
    const bool can_sram32 = sram32_geom && in.has_gqa_sram32;
    const bool can_devq64 = devq64_geom && in.has_qk_gqa && in.has_gqa_devq64 &&
                            in.q_gqa_cap_tokens >= (size_t)in.T;
    if (!can_sram32 && !can_devq64) {
        return resolve_legacy((sram32_geom || devq64_geom)
                                  ? MgAttnFallback::MissingGqaPso
                                  : MgAttnFallback::UnsupportedGeometry);
    }

    bool has_cand = false;
    MgAttnKernel cand_kernel = MgAttnKernel::GqaSram32;
    uint32_t auto_want_sp = 1u;
    if (in.T <= 15u) {
        const uint32_t min_kv = (in.T < 6u) ? 1024u : 512u;
        if (eff_kv >= min_kv) {
            has_cand = true;
            if (eff_kv >= 12288u && in.T >= 6u && can_devq64) {
                cand_kernel = MgAttnKernel::GqaDevq64;
                auto_want_sp = 32u;
            } else if (can_sram32) {
                cand_kernel = MgAttnKernel::GqaSram32;
                auto_want_sp = (eff_kv < 1024u) ? 8u : ((eff_kv < 4096u || in.T > 4u) ? 16u : 32u);
            } else {
                cand_kernel = MgAttnKernel::GqaDevq64;
                auto_want_sp = (eff_kv < 1024u) ? 8u : ((eff_kv < 4096u || in.T > 4u) ? 16u : 32u);
            }
        } else {
            gqa_skip_reason = MgAttnFallback::BelowKvThreshold;
        }
    } else if (in.T <= 32u) {
        if (eff_kv >= 1024u && can_devq64) {
            has_cand = true;
            cand_kernel = MgAttnKernel::GqaDevq64;
            auto_want_sp = (eff_kv < 4096u || (in.T == 16u && eff_kv < 32768u)) ? 16u : 32u;
        } else if (can_sram32) {
            has_cand = true;
            cand_kernel = MgAttnKernel::GqaSram32;
            auto_want_sp = (eff_kv < 512u) ? 4u : 8u;
        } else {
            gqa_skip_reason = MgAttnFallback::BelowKvThreshold;
        }
    } else if (in.T <= 128u) {
        if (eff_kv >= 256u && can_devq64) {
            has_cand = true;
            cand_kernel = MgAttnKernel::GqaDevq64;
            auto_want_sp = (eff_kv < 2048u) ? 4u : 16u;
        } else {
            gqa_skip_reason = MgAttnFallback::BelowKvThreshold;
        }
    } else if (in.T <= 256u) {
        if (eff_kv >= 512u && can_devq64) {
            has_cand = true;
            cand_kernel = MgAttnKernel::GqaDevq64;
            auto_want_sp = 4u;
        } else {
            gqa_skip_reason = MgAttnFallback::BelowKvThreshold;
        }
    } else {
        if (eff_kv >= 2048u && can_devq64) {
            has_cand = true;
            cand_kernel = MgAttnKernel::GqaDevq64;
            auto_want_sp = 1u;
        } else {
            gqa_skip_reason = MgAttnFallback::BelowKvThreshold;
        }
    }

    if (!has_cand) {
        return resolve_legacy(gqa_skip_reason);
    }

    plan.kernel = cand_kernel;
    if (in.split_kv_mode == 0) {
        plan.splits_requested = 1u;
        plan.splits_actual = 1u;
        plan.uses_reduce = false;
        plan.fallback_reason = MgAttnFallback::SplitDisabled;
        return plan;
    }

    const uint32_t want_sp = (in.split_kv_mode >= 2) ? (uint32_t)in.split_kv_mode : auto_want_sp;
    plan.splits_requested = want_sp;
    if (want_sp <= 1u) {
        plan.splits_actual = 1u;
        plan.uses_reduce = false;
        return plan;
    }

    const uint32_t gqa_max_sp_mem = (in.T > 0u && in.scratch_records_per_head >= (size_t)in.T)
        ? (uint32_t)(in.scratch_records_per_head / (size_t)in.T)
        : 0u;
    if (!in.has_gqa_reduce || in.scratch_records_per_head == 0u) {
        if (in.T < kMgMaxAttnDecodeT && in.has_decode_splitkv && in.has_decode_reduce &&
            in.scratch_records_per_head >= (size_t)in.T * 2u) {
            return resolve_legacy(MgAttnFallback::MissingGqaReduceToSplitDecode);
        }
        plan.splits_actual = 1u;
        plan.uses_reduce = false;
        plan.fallback_reason = !in.has_gqa_reduce
            ? MgAttnFallback::MissingReducePsoUnsplit
            : MgAttnFallback::MissingScratchUnsplit;
        return plan;
    }
    if (gqa_max_sp_mem < 2u) {
        plan.splits_actual = 1u;
        plan.uses_reduce = false;
        plan.fallback_reason = MgAttnFallback::ClampedByScratch;
        return plan;
    }

    uint32_t sp = want_sp;
    if (sp > kMgMaxAttnSplits) {
        sp = kMgMaxAttnSplits;
        plan.fallback_reason = MgAttnFallback::ClampedByMaxSplits;
    }
    if (sp > plan.n_kv_tiles) {
        sp = plan.n_kv_tiles;
        plan.fallback_reason = MgAttnFallback::ClampedByKvTiles;
    }
    if (sp > gqa_max_sp_mem) {
        sp = gqa_max_sp_mem;
        plan.fallback_reason = MgAttnFallback::ClampedByScratch;
    }
    if (in.split_kv_mode < 0 && in.T <= 15u && sp < 2u) {
        return resolve_legacy(MgAttnFallback::BelowKvThreshold);
    }
    plan.splits_actual = std::max(1u, sp);
    plan.uses_reduce = (plan.splits_actual > 1u);
    return plan;
}

enum class MgResidentBf16Mode : uint8_t {
    Off = 0,
    Ffn = 1,
    AllLinear = 2
};

inline const char* mg_resident_bf16_mode_name(MgResidentBf16Mode m) {
    switch (m) {
        case MgResidentBf16Mode::Off: return "off";
        case MgResidentBf16Mode::Ffn: return "ffn";
        case MgResidentBf16Mode::AllLinear: return "all_linear";
    }
    return "off";
}

inline MgEnvParseResult muse_glimmer_parse_resident_bf16_env(const char* ev) {
    MgEnvParseResult r{(int)MgResidentBf16Mode::Off, true, false};
    if (!ev || ev[0] == '\0' || std::strcmp(ev, "off") == 0 ||
        std::strcmp(ev, "0") == 0 || std::strcmp(ev, "false") == 0) {
        r.mode = (int)MgResidentBf16Mode::Off;
        return r;
    }
    if (std::strcmp(ev, "ffn") == 0) {
        r.mode = (int)MgResidentBf16Mode::Ffn;
        return r;
    }
    if (std::strcmp(ev, "all_linear") == 0) {
        r.mode = (int)MgResidentBf16Mode::AllLinear;
        return r;
    }
    r.mode = (int)MgResidentBf16Mode::Off;
    r.valid = false;
    return r;
}

struct MgResidentBf16BudgetInput {
    uint32_t num_layers = 0u;
    uint32_t D = 0u;
    uint32_t I = 0u;
    uint64_t current_allocated_bytes = 0u;
    uint64_t unallocated_workspace_bytes = 0u;
    uint64_t budget_limit_bytes = 0u;
    uint64_t max_buffer_length = 0u;
    uint64_t safety_reserve_bytes = (2ULL << 30);
    int prefix_snaps_mode = -1;
    uint64_t explicit_prefix_min_bytes = 0u;
    bool include_attn_linear = false;
    uint32_t Qdim = 0u;
    uint32_t KVdim = 0u;
};

struct MgResidentBf16BudgetPlan {
    bool allowed = false;
    bool prefix_conflict_warning = false;
    uint64_t one_mat_bytes = 0u;
    uint64_t qkvg_mat_bytes = 0u;
    uint64_t o_proj_mat_bytes = 0u;
    uint64_t total_bf16_bytes = 0u;
    uint64_t projected_used_bytes = 0u;
    const char* reason = "ok";
};

inline MgResidentBf16BudgetPlan muse_glimmer_plan_resident_bf16_budget(
    const MgResidentBf16BudgetInput& in) {
    MgResidentBf16BudgetPlan p;
    if (in.num_layers == 0u || in.D == 0u || in.I == 0u) {
        p.reason = "invalid_geometry";
        return p;
    }
    if (in.include_attn_linear && (in.Qdim == 0u || in.KVdim == 0u)) {
        p.reason = "invalid_geometry";
        return p;
    }
    constexpr uint64_t kMaxU64 = ~uint64_t{0};
    auto add_checked = [&](uint64_t a, uint64_t b, uint64_t& out) {
        if (a > kMaxU64 - b) return false;
        out = a + b;
        return true;
    };
    auto mul_checked = [&](uint64_t a, uint64_t b, uint64_t& out) {
        if (a != 0u && b > kMaxU64 / a) return false;
        out = a * b;
        return true;
    };
    uint64_t mat_elems = 0u;
    if (!mul_checked((uint64_t)in.I, (uint64_t)in.D, mat_elems) ||
        !mul_checked(mat_elems, 2ull, p.one_mat_bytes)) {
        p.reason = "size_overflow";
        return p;
    }
    uint64_t max_single_buf = p.one_mat_bytes;
    uint64_t per_layer_bytes = 0u;
    if (!mul_checked(p.one_mat_bytes, 3ull, per_layer_bytes)) {
        p.reason = "size_overflow";
        return p;
    }
    if (in.include_attn_linear) {
        uint64_t q2 = 0u, kv2 = 0u, qkvg_rows = 0u, qkvg_elems = 0u, o_elems = 0u;
        if (!mul_checked((uint64_t)in.Qdim, 2ull, q2) ||
            !mul_checked((uint64_t)in.KVdim, 2ull, kv2) ||
            !add_checked(q2, kv2, qkvg_rows) ||
            !mul_checked(qkvg_rows, (uint64_t)in.D, qkvg_elems) ||
            !mul_checked(qkvg_elems, 2ull, p.qkvg_mat_bytes) ||
            !mul_checked((uint64_t)in.D, (uint64_t)in.Qdim, o_elems) ||
            !mul_checked(o_elems, 2ull, p.o_proj_mat_bytes)) {
            p.reason = "size_overflow";
            return p;
        }
        max_single_buf = std::max({max_single_buf, p.qkvg_mat_bytes, p.o_proj_mat_bytes});
        if (!add_checked(per_layer_bytes, p.qkvg_mat_bytes, per_layer_bytes) ||
            !add_checked(per_layer_bytes, p.o_proj_mat_bytes, per_layer_bytes)) {
            p.reason = "size_overflow";
            return p;
        }
    }
    if (in.max_buffer_length > 0u && max_single_buf > in.max_buffer_length) {
        p.reason = "exceeds_max_buffer_length";
        return p;
    }
    if (!mul_checked((uint64_t)in.num_layers, per_layer_bytes, p.total_bf16_bytes)) {
        p.reason = "size_overflow";
        return p;
    }
    uint64_t used = 0u;
    if (!add_checked(in.current_allocated_bytes, in.unallocated_workspace_bytes, used) ||
        !add_checked(used, in.safety_reserve_bytes, used) ||
        !add_checked(used, p.total_bf16_bytes, used)) {
        p.reason = "size_overflow";
        return p;
    }
    p.projected_used_bytes = used;
    if (in.budget_limit_bytes == 0u || used > in.budget_limit_bytes) {
        p.reason = "insufficient_working_set_budget";
        return p;
    }
    if (in.prefix_snaps_mode > 0 && in.explicit_prefix_min_bytes > 0u) {
        uint64_t with_prefix = 0u;
        if (!add_checked(used, in.explicit_prefix_min_bytes, with_prefix) ||
            with_prefix > in.budget_limit_bytes) {
            p.prefix_conflict_warning = true;
        }
    }
    p.allowed = true;
    p.reason = "ok";
    return p;
}


enum class MgGateUpSg8Mode : int8_t {
    Auto = -1,
    Off = 0,
    OnePlane = 1,
    TwoPlane = 2,
    K128 = 3,
    Dbuf = 4,
    SgLocal = 5,
    EightSg = 6
};

inline const char* mg_gate_up_sg8_mode_name(MgGateUpSg8Mode m) {
    switch (m) {
        case MgGateUpSg8Mode::Auto: return "auto";
        case MgGateUpSg8Mode::Off: return "off";
        case MgGateUpSg8Mode::OnePlane: return "1p";
        case MgGateUpSg8Mode::TwoPlane: return "2p";
        case MgGateUpSg8Mode::K128: return "k128";
        case MgGateUpSg8Mode::Dbuf: return "dbuf";
        case MgGateUpSg8Mode::SgLocal: return "sglocal";
        case MgGateUpSg8Mode::EightSg: return "8sg";
    }
    return "auto";
}

inline MgEnvParseResult muse_glimmer_parse_gate_up_sg8_mode_env(const char* ev) {
    MgEnvParseResult r{(int)MgGateUpSg8Mode::Auto, true, false};
    if (!ev || ev[0] == '\0' || std::strcmp(ev, "auto") == 0) {
        r.mode = (int)MgGateUpSg8Mode::Auto;
        return r;
    }
    if (std::strcmp(ev, "off") == 0 || std::strcmp(ev, "0") == 0 || std::strcmp(ev, "false") == 0) {
        r.mode = (int)MgGateUpSg8Mode::Off;
        return r;
    }
    if (std::strcmp(ev, "1p") == 0) {
        r.mode = (int)MgGateUpSg8Mode::OnePlane;
        return r;
    }
    if (std::strcmp(ev, "2p") == 0) {
        r.mode = (int)MgGateUpSg8Mode::TwoPlane;
        return r;
    }
    if (std::strcmp(ev, "k128") == 0) {
        r.mode = (int)MgGateUpSg8Mode::K128;
        return r;
    }
    if (std::strcmp(ev, "dbuf") == 0) {
        r.mode = (int)MgGateUpSg8Mode::Dbuf;
        return r;
    }
    if (std::strcmp(ev, "sglocal") == 0) {
        r.mode = (int)MgGateUpSg8Mode::SgLocal;
        return r;
    }
    if (std::strcmp(ev, "8sg") == 0) {
        r.mode = (int)MgGateUpSg8Mode::EightSg;
        return r;
    }
    r.mode = (int)MgGateUpSg8Mode::Auto;
    r.valid = false;
    return r;
}


enum class MgOutputNeed : uint8_t {
    KvOnly = 0,
    LastLogits = 1,
    LastGreedy = 2,
    AllLogits = 3,
    AllGreedy = 4
};

inline const char* mg_output_need_name(MgOutputNeed n) {
    switch (n) {
        case MgOutputNeed::KvOnly: return "kv_only";
        case MgOutputNeed::LastLogits: return "last_logits";
        case MgOutputNeed::LastGreedy: return "last_greedy";
        case MgOutputNeed::AllLogits: return "all_logits";
        case MgOutputNeed::AllGreedy: return "all_greedy";
    }
    return "unknown";
}

inline const char* mg_kv_only_prefill_mode_name(int mode) {
    switch (mode) {
        case 0: return "off";
        case 1: return "lm_head";
        case 2: return "kv_stop";
        case 3: return "kv_proj";
        default: return "auto";
    }
}

inline MgEnvParseResult muse_glimmer_parse_kv_only_prefill_env(const char* ev) {
    MgEnvParseResult r{-1, true, false};
    if (!ev || ev[0] == '\0' || std::strcmp(ev, "auto") == 0) {
        r.mode = -1;
        return r;
    }
    if (std::strcmp(ev, "0") == 0 || std::strcmp(ev, "off") == 0 || std::strcmp(ev, "false") == 0) {
        r.mode = 0;
        return r;
    }
    if (std::strcmp(ev, "1") == 0 || std::strcmp(ev, "lm_head") == 0 || std::strcmp(ev, "e12a") == 0) {
        r.mode = 1;
        return r;
    }
    if (std::strcmp(ev, "2") == 0 || std::strcmp(ev, "kv_stop") == 0 || std::strcmp(ev, "e12b1") == 0) {
        r.mode = 2;
        return r;
    }
    if (std::strcmp(ev, "3") == 0 || std::strcmp(ev, "kv_proj") == 0 ||
        std::strcmp(ev, "on") == 0 || std::strcmp(ev, "true") == 0 || std::strcmp(ev, "e12b2") == 0) {
        r.mode = 3;
        return r;
    }
    r.mode = -1;
    r.valid = false;
    return r;
}


enum class MgSpecPolicy : int8_t {
    Auto = -1,
    Fixed = 0,
    VcapOnly = 1,
    DraftOnly = 2,
    Both = 3
};

inline const char* mg_spec_policy_name(MgSpecPolicy p) {
    switch (p) {
        case MgSpecPolicy::Auto: return "auto";
        case MgSpecPolicy::Fixed: return "fixed";
        case MgSpecPolicy::VcapOnly: return "vcap_only";
        case MgSpecPolicy::DraftOnly: return "draft_only";
        case MgSpecPolicy::Both: return "both";
    }
    return "unknown";
}

inline MgEnvParseResult muse_glimmer_parse_spec_policy_env(const char* ev) {
    MgEnvParseResult r{(int)MgSpecPolicy::Auto, true, false};
    if (!ev || ev[0] == '\0' || std::strcmp(ev, "auto") == 0) {
        r.mode = (int)MgSpecPolicy::Auto;
        return r;
    }
    if (std::strcmp(ev, "fixed") == 0 || std::strcmp(ev, "off") == 0 || std::strcmp(ev, "0") == 0) {
        r.mode = (int)MgSpecPolicy::Fixed;
        return r;
    }
    if (std::strcmp(ev, "vcap_only") == 0 || std::strcmp(ev, "vcap") == 0) {
        r.mode = (int)MgSpecPolicy::VcapOnly;
        return r;
    }
    if (std::strcmp(ev, "draft_only") == 0 || std::strcmp(ev, "draft") == 0) {
        r.mode = (int)MgSpecPolicy::DraftOnly;
        return r;
    }
    if (std::strcmp(ev, "both") == 0 || std::strcmp(ev, "on") == 0 || std::strcmp(ev, "1") == 0) {
        r.mode = (int)MgSpecPolicy::Both;
        return r;
    }
    r.mode = (int)MgSpecPolicy::Auto;
    r.valid = false;
    return r;
}

// Empirically calibrated M3 Ultra SG8 staircase cost model (from e13_fixed_sweep.jsonl, 2026-12-21).
// Draft/Verify are separated because E13 distinguishes draft_k (before draft) from verify_k (after draft).
struct MgM3SpecCostModel {
    // Measured DF2 draft median time (ms) at short ctx (<512) for draft_k in [0..15]:
    // k=1: 9.70, k=3: 11.29, k=5: 10.71, k=7: 10.86, k=15: 17.34
    double draft_ms[16] = {
        0.0, 9.70, 10.50, 11.29, 11.00, 10.71, 10.78, 10.86,
        17.34, 17.34, 17.34, 17.34, 17.34, 17.34, 17.34, 17.34
    };
    // Measured Target verify median time (ms) at short ctx (<512) for M_verify = verify_k + 1 in [0..16]:
    // M=1(nonspec): 27.15, M=2(k=1): 36.37, M=4(k=3): 41.95, M=6(k=5): 42.39, M=8(k=7): 43.02, M=16(k=15): 73.62
    double verify_ms[17] = {
        0.0, 27.15, 36.37, 39.20, 41.95, 42.17, 42.39, 42.70,
        43.02, 73.62, 73.62, 73.62, 73.62, 73.62, 73.62, 73.62, 73.62
    };
    double commit_ms = 0.85;
    // Measured 0 -> ~2K slope: verify +1.28 ms / 2K tok (~6.4e-4 ms/tok), draft +4.55 ms / 2K tok (capped at DF2 window=2048).
    double attn_slope_ms_per_tok = 6.4e-4;
    double draft_ctx_slope_ms_per_tok = 2.27e-3;
    double draft_ctx_cap_tokens = 2048.0;

    double round_cost_ms(int draft_k, int verify_k, int kv_len) const {
        const int dk = std::clamp(draft_k, 1, 15);
        const int vm = std::clamp(verify_k + 1, 2, 16);
        const double kv_extra = (kv_len > 0) ? (double)kv_len * attn_slope_ms_per_tok : 0.0;
        const double d_extra = (kv_len > 0) ? std::min((double)kv_len, draft_ctx_cap_tokens) * draft_ctx_slope_ms_per_tok : 0.0;
        return draft_ms[dk] + d_extra + verify_ms[vm] + commit_ms + kv_extra;
    }

    double verify_only_cost_ms(int verify_k, int kv_len) const {
        const int vm = std::clamp(verify_k + 1, 2, 16);
        const double kv_extra = (kv_len > 0) ? (double)kv_len * attn_slope_ms_per_tok : 0.0;
        return verify_ms[vm] + commit_ms + kv_extra;
    }
};

inline int mg_m3_clamp_adaptive_k(int configured_k, int rem, int ctx_rem, int df2_block_size, int hard_max = 15) {
    int cap = std::min({configured_k, 7, hard_max});
    if (df2_block_size > 1) cap = std::min(cap, df2_block_size - 1);
    if (rem > 0) cap = std::min(cap, rem);
    if (ctx_rem > 0) cap = std::min(cap, ctx_rem);
    return std::max(0, cap);
}

// M3-calibrated verify_k selection (uses verify_only_cost_ms because draft has already run).
// Restricts candidates to [1..limit] and honors SG8 staircase (won't trim 7->5 when marginal cost ~0).
inline int mg_m3_select_verify_k(
    int draft_k,
    int rem,
    int ctx_rem,
    const float* confs,
    int kv_len,
    const MgM3SpecCostModel& model = MgM3SpecCostModel{}) {
    int limit = draft_k;
    if (rem > 0) limit = std::min(limit, rem);
    if (ctx_rem > 0) limit = std::min(limit, ctx_rem);
    if (limit <= 1 || !confs) return std::max(0, limit);

    double best_rate = -1.0;
    int best_k = limit;
    for (int k = 1; k <= limit; ++k) {
        double prod = 1.0;
        double e_toks = 1.0;
        for (int j = 0; j < k; ++j) {
            double p = (double)confs[j];
            if (p < 0.0) p = 0.0;
            if (p > 1.0) p = 1.0;
            prod *= p;
            e_toks += prod;
        }
        const double cost = std::max(1e-3, model.verify_only_cost_ms(k, kv_len));
        const double rate = e_toks / cost;
        // Prefer larger k on near-tie within 0.2% to avoid needlessly trimming SG8 plateau upside.
        if (rate > best_rate * 1.002) {
            best_rate = rate;
            best_k = k;
        } else if (k > best_k && rate >= best_rate * 0.998) {
            best_rate = std::max(best_rate, rate);
            best_k = k;
        }
    }
    return best_k;
}

// Adaptive draft_k controller for M3 Ultra SG8 staircase with hysteresis & safe bounds.
// Candidate set {3, 7} (or {1, 3, 7}) — avoids k=4..6 inside the flat SG8 plateau unless capped by configured_k/rem.
struct MgM3DraftLengthController {
    double ema_acc_ratio = 0.0;
    int samples = 0;
    int current_k = 7;
    int low_streak = 0;
    int high_streak = 0;
    int rounds_since_probe = 0;
    bool initialized = false;

    void reset(int configured_k = 7) {
        ema_acc_ratio = 0.0;
        samples = 0;
        current_k = std::clamp(configured_k, 1, 7);
        low_streak = 0;
        high_streak = 0;
        rounds_since_probe = 0;
        initialized = true;
    }

    int select_draft_k(int configured_k, int rem, int ctx_rem, int df2_block_size, int hard_max = 15) {
        const int cap = mg_m3_clamp_adaptive_k(configured_k, rem, ctx_rem, df2_block_size, hard_max);
        if (cap <= 1) return cap;
        if (!initialized) reset(cap);
        if (samples < 3) return cap;
        return std::clamp(current_k, 1, cap);
    }

    void observe(int draft_k, int verify_k, int accepted, int /*emitted*/, double /*round_ms*/,
                 int configured_k, const MgM3SpecCostModel& model = MgM3SpecCostModel{}, int kv_len = 0) {
        const int cap = std::clamp(configured_k, 1, 7);
        if (!initialized) reset(cap);
        const int vk = std::max(1, verify_k);
        const double ratio = std::clamp((double)accepted / (double)vk, 0.0, 1.0);
        const double alpha = (samples < 3) ? 0.5 : 0.3;
        ema_acc_ratio = (samples == 0) ? ratio : (alpha * ratio + (1.0 - alpha) * ema_acc_ratio);
        samples++;
        rounds_since_probe++;

        // Avoid stepping down from unobservable k: only compare step-down when we actually observed current_k.
        const int cand_low = std::min(3, cap);
        const int cand_tiny = 1;
        if (draft_k >= cap && samples >= 3) {
            // Estimate expected accepted tokens at k=cand_low vs k=cap from observed geometric-ish rate p = ema^(1/something)
            // Conservative hysteresis: step down only if sustained very low acceptance (< 0.15 per slot -> < 1.05 avg at k=7).
            const double avg_acc_cur = ema_acc_ratio * (double)vk;
            const double cost_full = model.round_cost_ms(cap, cap, kv_len);
            const double cost_low = model.round_cost_ms(cand_low, cand_low, kv_len);
            const double cost_tiny = model.round_cost_ms(cand_tiny, cand_tiny, kv_len);
            const double thr_low = (cost_low / cost_full) * (1.0 + avg_acc_cur) - 1.0;
            const bool low_beats_full = (cap > cand_low) && (avg_acc_cur < 1.1 && (1.0 + std::min(avg_acc_cur, (double)cand_low)) / cost_low > (1.0 + avg_acc_cur) / cost_full);
            const bool tiny_beats = (avg_acc_cur < 0.35 && (1.0 + std::min(avg_acc_cur, 1.0)) / cost_tiny > (1.0 + avg_acc_cur) / cost_full);
            (void)thr_low;
            if (tiny_beats || low_beats_full) {
                low_streak++;
                high_streak = 0;
                if (low_streak >= 3) {
                    current_k = tiny_beats ? cand_tiny : cand_low;
                    low_streak = 0;
                    rounds_since_probe = 0;
                }
            } else {
                low_streak = 0;
            }
        } else if (current_k < cap) {
            // Never permanently trap at short k: step back up on strong acceptance or periodic probe (every 8 rounds).
            if (accepted >= verify_k || ema_acc_ratio >= 0.65) {
                high_streak++;
                if (high_streak >= 2 || accepted >= verify_k) {
                    current_k = cap;
                    high_streak = 0;
                    low_streak = 0;
                    rounds_since_probe = 0;
                }
            } else if (rounds_since_probe >= 8) {
                current_k = cap;
                rounds_since_probe = 0;
                high_streak = 0;
            }
        }
        current_k = std::clamp(current_k, 1, cap);
    }
};


enum class MgGpuDf2VerifyMode : int8_t {
    Auto = -1,
    Off = 0,
    Selector = 1,
    Chained = 2
};

inline const char* mg_gpu_df2_verify_mode_name(MgGpuDf2VerifyMode m) {
    switch (m) {
        case MgGpuDf2VerifyMode::Auto: return "auto";
        case MgGpuDf2VerifyMode::Off: return "off";
        case MgGpuDf2VerifyMode::Selector: return "selector";
        case MgGpuDf2VerifyMode::Chained: return "chained";
    }
    return "off";
}

inline MgEnvParseResult muse_glimmer_parse_gpu_df2_verify_env(const char* ev) {
    MgEnvParseResult r{(int)MgGpuDf2VerifyMode::Auto, true, false};
    if (!ev || ev[0] == '\0' || std::strcmp(ev, "auto") == 0) {
        r.mode = (int)MgGpuDf2VerifyMode::Auto;
        return r;
    }
    if (std::strcmp(ev, "off") == 0 || std::strcmp(ev, "0") == 0 || std::strcmp(ev, "false") == 0) {
        r.mode = (int)MgGpuDf2VerifyMode::Off;
        return r;
    }
    if (std::strcmp(ev, "selector") == 0 || std::strcmp(ev, "1") == 0) {
        r.mode = (int)MgGpuDf2VerifyMode::Selector;
        return r;
    }
    if (std::strcmp(ev, "chained") == 0 || std::strcmp(ev, "on") == 0 || std::strcmp(ev, "2") == 0 ||
        std::strcmp(ev, "true") == 0) {
        r.mode = (int)MgGpuDf2VerifyMode::Chained;
        return r;
    }
    r.mode = (int)MgGpuDf2VerifyMode::Auto;
    r.valid = false;
    return r;
}

inline MgEnvParseResult parse_mg_int4_fast_env(const char* ev) {
    MgEnvParseResult r{-1, true, false};
    if (!ev || ev[0] == '\0' || std::strcmp(ev, "auto") == 0) {
        r.mode = -1;
        return r;
    }
    if (std::strcmp(ev, "0") == 0 || std::strcmp(ev, "off") == 0 || std::strcmp(ev, "false") == 0) {
        r.mode = 0;
        return r;
    }
    if (std::strcmp(ev, "1") == 0 || std::strcmp(ev, "on") == 0 || std::strcmp(ev, "true") == 0) {
        r.mode = 1;
        return r;
    }
    r.mode = -1;
    r.valid = false;
    return r;
}

inline bool resolve_mg_int4_fast_enabled(int mode) {
    // Standalone auto -> off per §10.3 (DF2 code median +1.83% < 3.0%); enabled in E16 m3_ultra profile.
    return (mode == 1);
}

inline MgEnvParseResult parse_mg_verify_v2_env(const char* ev) {
    MgEnvParseResult r{-1, true, false};
    if (!ev || ev[0] == '\0' || std::strcmp(ev, "auto") == 0) {
        r.mode = -1;
    } else if (std::strcmp(ev, "0") == 0 || std::strcmp(ev, "off") == 0 ||
               std::strcmp(ev, "false") == 0) {
        r.mode = 0;
    } else if (std::strcmp(ev, "1") == 0 || std::strcmp(ev, "on") == 0 ||
               std::strcmp(ev, "true") == 0) {
        r.mode = 1;
    } else if (std::strcmp(ev, "2") == 0 || std::strcmp(ev, "sg16") == 0) {
        r.mode = 2;
    } else {
        r.mode = -1;
        r.valid = false;
    }
    return r;
}

inline uint32_t resolve_mg_verify_v2_min_m(int mode) {
    if (mode == 1) return 4u;
    if (mode == 2) return 9u;
    return 0u;
}

inline bool resolve_mg_verify_v2_enabled(int mode) {
    // Auto initially resolves to off until E19 A/B measurement / E16 profile enables it.
    return resolve_mg_verify_v2_min_m(mode) > 0u;
}

inline const char* mg_verify_v2_mode_name(uint32_t min_m) {
    if (min_m == 0u) return "off";
    if (min_m == 9u) return "sg16";
    return "on";
}

inline MgEnvParseResult parse_mg_df2_fusion_env(const char* raw) {
    return muse_glimmer_parse_gqa_attn_env(raw);
}

inline bool resolve_mg_df2_fusion_enabled(int mode) {
    return mode == 1;
}

inline MgEnvParseResult parse_mg_df2_fused_linear_env(const char* raw) {
    return muse_glimmer_parse_gqa_attn_env(raw);
}

inline bool resolve_mg_df2_fused_linear_enabled(int mode) {
    return mode == 1;
}

inline MgEnvParseResult parse_mg_qkvg_fused_reduce_env(const char* raw) {
    return muse_glimmer_parse_gqa_attn_env(raw);
}

inline MgEnvParseResult parse_mg_splitk_norm_fusion_env(const char* raw) {
    return muse_glimmer_parse_gqa_attn_env(raw);
}

inline MgEnvParseResult parse_mg_nvfp4_fast_alu_env(const char* raw) {
    MgEnvParseResult r{-1, true, false};
    if (!raw || raw[0] == '\0' || std::strcmp(raw, "auto") == 0) {
        r.mode = -1;
    } else if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "off") == 0 ||
               std::strcmp(raw, "false") == 0) {
        r.mode = 0;
    } else if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "on") == 0 ||
               std::strcmp(raw, "true") == 0 || std::strcmp(raw, "v1") == 0) {
        r.mode = 1;
    } else if (std::strcmp(raw, "2") == 0 || std::strcmp(raw, "v2") == 0) {
        r.mode = 2;
    } else if (std::strcmp(raw, "3") == 0 || std::strcmp(raw, "v3") == 0) {
        r.mode = 3;
    } else {
        r.mode = -1;
        r.valid = false;
    }
    return r;
}

inline const char* mg_nvfp4_fast_alu_mode_name(int mode) {
    if (mode == 3) return "v3";
    if (mode == 2) return "v2";
    if (mode == 1) return "on";
    return "off";
}

inline MgEnvParseResult parse_mg_int4_subnorm_alu_env(const char* raw) {
    return muse_glimmer_parse_gqa_attn_env(raw);
}

inline MgEnvParseResult parse_mg_tap_norm_fusion_env(const char* raw) {
    return muse_glimmer_parse_gqa_attn_env(raw);
}

inline MgEnvParseResult parse_mg_norm_2bar_env(const char* raw) {
    return muse_glimmer_parse_gqa_attn_env(raw);
}

inline MgEnvParseResult parse_mg_fast_argmax_env(const char* raw) {
    return muse_glimmer_parse_gqa_attn_env(raw);
}

inline MgEnvParseResult parse_mg_packed_unpack_env(const char* raw) {
    MgEnvParseResult r{-1, true, false};
    if (!raw || raw[0] == '\0' || std::strcmp(raw, "auto") == 0) {
        r.mode = -1;
    } else if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "off") == 0 ||
               std::strcmp(raw, "false") == 0) {
        r.mode = 0;
    } else if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "on") == 0 ||
               std::strcmp(raw, "true") == 0 || std::strcmp(raw, "magic") == 0) {
        r.mode = 1;
    } else if (std::strcmp(raw, "2") == 0 || std::strcmp(raw, "bn64") == 0 ||
               std::strcmp(raw, "all") == 0) {
        r.mode = 2;
    } else {
        r.mode = -1;
        r.valid = false;
    }
    return r;
}

inline bool resolve_mg_packed_unpack_enabled(int mode) {
    return mode >= 1;
}

inline bool resolve_mg_lm_bn64_enabled(int mode) {
    return mode == 2;
}

inline const char* mg_packed_unpack_mode_name(bool magic_en, bool bn64_en) {
    return bn64_en ? "bn64" : (magic_en ? "on" : "off");
}

inline uint32_t mg_select_v2_linear_tg_splits(uint32_t M, uint32_t tg_n, uint32_t K) {
    const uint32_t k_tiles = (K + 63u) >> 6u;
    if (k_tiles < 4u || tg_n == 0u || tg_n >= 512u) return 1u;
    const bool is_sg16 = (M > 8u);
    const uint32_t max_auto = std::min<uint32_t>(8u, std::max(1u, k_tiles / 4u));
    uint32_t target_tgs = 320u;
    if (K >= 16384u) {
        target_tgs = is_sg16 ? 1664u : 1280u;
    } else if (K >= 6144u) {
        if (tg_n >= 240u) target_tgs = is_sg16 ? 1600u : 2176u;
        else if (tg_n >= 160u) target_tgs = 960u;
        else target_tgs = 320u;
    } else if (K >= 2048u) {
        target_tgs = 640u;
    } else {
        if (tg_n >= 160u) return 1u;
        target_tgs = 320u;
    }
    uint32_t sp = (target_tgs + (tg_n >> 1u)) / tg_n;
    return std::clamp(sp, 1u, max_auto);
}

inline uint32_t mg_select_v2_linear_splits(uint32_t M, uint32_t N, uint32_t K) {
    return mg_select_v2_linear_tg_splits(M, (N + 31u) >> 5u, K);
}

inline uint32_t mg_select_v2_qkvg_splits(uint32_t M, uint32_t total_N, uint32_t K) {
    return mg_select_v2_linear_tg_splits(M, (total_N + 31u) >> 5u, K);
}

inline uint32_t mg_select_v2_gate_up_splits(uint32_t M, uint32_t I, uint32_t K) {
    const uint32_t tg_n = (I + 31u) >> 5u;
    const uint32_t k_tiles = (K + 63u) >> 6u;
    if (k_tiles < 8u || K < 2048u || tg_n == 0u || M <= 8u) return 1u;
    const uint32_t max_auto = std::min<uint32_t>(4u, std::max(1u, k_tiles / 4u));
    return std::min<uint32_t>(2u, max_auto);
}

enum class MgOptProfile : int8_t {
    Auto = -1,
    Legacy = 0,
    M3Ultra = 1,
    M3UltraFast = 2
};

inline const char* mg_opt_profile_name(MgOptProfile p) {
    switch (p) {
        case MgOptProfile::Auto: return "auto";
        case MgOptProfile::Legacy: return "legacy";
        case MgOptProfile::M3Ultra: return "m3_ultra";
        case MgOptProfile::M3UltraFast: return "m3_ultra_fast";
    }
    return "legacy";
}

inline MgEnvParseResult parse_mg_opt_profile_env(const char* ev) {
    MgEnvParseResult r{(int)MgOptProfile::Auto, true, false};
    if (!ev || ev[0] == '\0' || std::strcmp(ev, "auto") == 0) {
        r.mode = (int)MgOptProfile::Auto;
    } else if (std::strcmp(ev, "0") == 0 || std::strcmp(ev, "off") == 0 ||
               std::strcmp(ev, "false") == 0 || std::strcmp(ev, "legacy") == 0) {
        r.mode = (int)MgOptProfile::Legacy;
    } else if (std::strcmp(ev, "1") == 0 || std::strcmp(ev, "on") == 0 ||
               std::strcmp(ev, "m3_ultra") == 0) {
        r.mode = (int)MgOptProfile::M3Ultra;
    } else if (std::strcmp(ev, "2") == 0 || std::strcmp(ev, "fast") == 0 ||
               std::strcmp(ev, "m3_ultra_fast") == 0) {
        r.mode = (int)MgOptProfile::M3UltraFast;
    } else {
        r.mode = (int)MgOptProfile::Auto;
        r.valid = false;
    }
    return r;
}

// Optional M3 Ultra target-MLP grids. Keep the normal adaptive BF16 path
// for every shape and width outside the paired short-prefill measurements.
enum class MgMlpPanels : uint8_t { Off, Narrow, Joined, Auto, Broad };
enum class MgMlpPanelOp : uint8_t { Gate, Up, Down };

inline MgEnvParseResult parse_mg_mlp_panels(const char* raw) {
    if (!raw || !*raw || !std::strcmp(raw, "off") || !std::strcmp(raw, "0"))
        return {int(MgMlpPanels::Off), true};
    if (!std::strcmp(raw, "narrow")) return {int(MgMlpPanels::Narrow), true};
    if (!std::strcmp(raw, "joined")) return {int(MgMlpPanels::Joined), true};
    if (!std::strcmp(raw, "auto")) return {int(MgMlpPanels::Auto), true};
    if (!std::strcmp(raw, "broad")) return {int(MgMlpPanels::Broad), true};
    return {int(MgMlpPanels::Off), false};
}

inline const char* mg_mlp_panels_name(MgMlpPanels mode) {
    switch (mode) {
        case MgMlpPanels::Narrow: return "narrow";
        case MgMlpPanels::Joined: return "joined";
        case MgMlpPanels::Auto: return "auto";
        case MgMlpPanels::Broad: return "broad";
        default: return "off";
    }
}

inline bool mg_mlp_panels_supported(const MuseGlimmerConfig& cfg, MgOptProfile profile,
                                    bool m3_ultra, bool metal4, int slots) {
    return profile == MgOptProfile::M3Ultra && m3_ultra && metal4 && slots == 1 &&
           cfg.num_hidden_layers == 52 && cfg.hidden_size == 6656 && cfg.intermediate_size == 19968;
}

struct MgMlpPanelGrid {
    uint32_t x = 0, y = 0, threads = 0;
    bool joined = false;
    uint32_t tail_rows = 0;  // A separate stock 32- or 64-row grid.
};

inline MgMlpPanelGrid mg_mlp_panel_grid(MgMlpPanels mode, MgMlpPanelOp op, bool int4,
                                        uint32_t m, uint32_t n, uint32_t k) {
    if (mode == MgMlpPanels::Off || !int4) return {};
    const bool down = op == MgMlpPanelOp::Down;
    if (!down && op != MgMlpPanelOp::Gate && op != MgMlpPanelOp::Up) return {};
    if (down ? (n != 6656 || k != 19968) : (n != 19968 || k != 6656)) return {};
    if (mode == MgMlpPanels::Broad) {
        if (m < 449u || m > 1152u) return {};
        const uint32_t rem = m % 128u;
        // Keep small tails separate. A padded 128-row grid loses at M=513 and 544.
        const bool join = rem > 64u;
        return {n / 32u, m / 128u + (join ? 1u : 0u), 128u, join, join ? 0u : rem};
    }
    // At 65..127 rows the stock remainder already uses a 128-row tile.
    // A single launch lets the last partial row tile share the full grid.
    const bool joined = (mode == MgMlpPanels::Joined || mode == MgMlpPanels::Auto) &&
                        m / 128 >= 3 && m / 128 <= 4 && m % 128 > 64;
    const bool narrow = (mode == MgMlpPanels::Narrow || mode == MgMlpPanels::Auto) &&
                        m >= 512 && m <= 1024 && m % 256 == 0;
    if (!joined && !narrow) return {};
    const bool use32 = narrow || down;
    return {n / (use32 ? 32u : 64u), (m + 127u) / 128u, use32 ? 128u : 256u, joined};
}

// Only refine projections that the existing three-row selector enabled.
enum MgThreeRow1Sg { kMgThreeDown1Sg = 1, kMgThreeO1Sg = 2 };

inline MgEnvParseResult parse_mg_int4_three_row_1sg(const char* raw) {
    if (!raw || !*raw || !std::strcmp(raw, "off") || !std::strcmp(raw, "0")) return {0, true};
    if (!std::strcmp(raw, "down")) return {kMgThreeDown1Sg, true};
    if (!std::strcmp(raw, "o")) return {kMgThreeO1Sg, true};
    if (!std::strcmp(raw, "both")) return {kMgThreeDown1Sg | kMgThreeO1Sg, true};
    return {0, false};
}

inline const char* mg_int4_three_row_1sg_name(int mask) {
    if (mask == (kMgThreeDown1Sg | kMgThreeO1Sg)) return "both";
    if (mask == kMgThreeDown1Sg) return "down";
    return mask == kMgThreeO1Sg ? "o" : "off";
}

inline int mg_three_row_1sg_mask(int requested, bool base, bool linear, bool m3_ultra, int slots) {
    if (!base || !m3_ultra || slots != 1) return 0;
    return requested & (kMgThreeDown1Sg | (linear ? kMgThreeO1Sg : 0));
}

// Independent of WARPGRID_MG_INT4_THREE_ROW, which still controls O and down.
enum MgThreeRowHead { kMgThreeQkvg = 1, kMgThreeLm = 2 };

inline MgEnvParseResult parse_mg_int4_three_row_heads(const char* raw) {
    if (!raw || !*raw || std::strcmp(raw, "off") == 0 || std::strcmp(raw, "0") == 0)
        return {0, true};
    if (std::strcmp(raw, "qkvg") == 0) return {kMgThreeQkvg, true};
    if (std::strcmp(raw, "lm") == 0) return {kMgThreeLm, true};
    if (std::strcmp(raw, "both") == 0) return {kMgThreeQkvg | kMgThreeLm, true};
    return {0, false};
}

inline const char* mg_int4_three_row_heads_name(bool qkvg, bool lm) {
    return qkvg ? (lm ? "both" : "qkvg") : (lm ? "lm" : "off");
}

inline bool mg_int4_three_row_supported(const MuseGlimmerConfig& cfg, bool int4, MgOptProfile profile,
                                         bool subnorm, uint32_t multi_m_limit) {
    return int4 && cfg.hidden_size == 6656 && cfg.intermediate_size == 19968 &&
           profile == MgOptProfile::M3Ultra && subnorm && multi_m_limit >= 3u;
}

inline uint32_t mg_three_row_qkvg_groups(uint32_t M, uint32_t D, uint32_t Q, uint32_t KV) {
    if (M != 3u || D != 6656u || Q != 4096u || KV != 256u) return 0u;
    return 2u * ((Q+7u)/8u + (KV+7u)/8u);
}

inline uint32_t mg_three_row_lm_groups(uint32_t M, uint32_t D, uint32_t V, bool target) {
    if (!target || M != 3u || D != 6656u || !V) return 0u;
    return 1u + (V-1u)/8u;
}

inline bool mg_is_m3_ultra_gpu_name(const char* gpu_name) {
    return gpu_name != nullptr && std::strstr(gpu_name, "M3 Ultra") != nullptr;
}

struct MgExecProfileInput {
    MgOptProfile profile_req = MgOptProfile::Auto;
    bool is_m3_ultra = false;
    bool metal4_lib = false;
    bool is_int4 = false;
    uint32_t num_layers = 0u;
    uint32_t D = 0u;
    uint32_t I = 0u;
    uint32_t Hq = 0u;
    uint32_t Hkv = 0u;
    uint32_t HD = 0u;
    int gqa_balanced_split_mode = -1;
    int attn_t1_gqa_mode = -1;
    int df2_attn_gqa_mode = -1;
    int prefix_blit_coalesce_mode = -1;
    int kv_only_prefill_mode = -1;
    MgGateUpSg8Mode gate_up_sg8_mode = MgGateUpSg8Mode::Auto;
    MgGpuDf2VerifyMode gpu_df2_verify_mode = MgGpuDf2VerifyMode::Auto;
    int int4_fast_mode = -1;
    int verify_v2_mode = -1;
    int df2_fusion_mode = -1;
    int df2_fused_linear_mode = -1;
    int packed_unpack_mode = -1;
    int qkvg_fused_reduce_mode = -1;
    int splitk_norm_fusion_mode = -1;
    int nvfp4_fast_alu_mode = -1;
    int int4_subnorm_alu_mode = -1;
    int tap_norm_fusion_mode = -1;
    int norm_2bar_mode = -1;
    int fast_argmax_mode = -1;
};

struct MgExecProfilePlan {
    MgOptProfile profile_effective = MgOptProfile::Legacy;
    const char* fallback_reason = "none";
    bool gqa_balanced_split_enabled = false;
    bool attn_t1_gqa_enabled = false;
    bool df2_attn_gqa_enabled = false;
    int df2_attn_gqa_kind = 0;
    bool prefix_blit_coalesce_enabled = false;
    int kv_only_prefill_mode = -1;
    MgGateUpSg8Mode gate_up_sg8_mode = MgGateUpSg8Mode::Auto;
    MgGpuDf2VerifyMode gpu_df2_verify_mode = MgGpuDf2VerifyMode::Off;
    bool int4_fast_enabled = false;
    uint32_t verify_v2_min_m = 0u;
    bool df2_fusion_enabled = false;
    bool df2_fused_linear_enabled = false;
    bool packed_unpack_enabled = false;
    bool lm_head_bn64_enabled = false;
    bool qkvg_fused_reduce_enabled = false;
    bool splitk_norm_fusion_enabled = false;
    bool nvfp4_fast_alu_enabled = false;
    bool nvfp4_alu_v2_enabled = false;
    bool nvfp4_alu_v3_enabled = false;
    bool int4_subnorm_alu_enabled = false;
    bool tap_norm_fusion_enabled = false;
    bool norm_2bar_enabled = false;
    bool fast_argmax_enabled = false;
    bool prefers_fixed_spec_k = false;
};

enum MgPsoTelemetryBit : uint16_t {
    kMgTelInt4SubnormAlu = 1u << 0,
    kMgTelNvfp4FastAlu   = 1u << 1,
    kMgTelNvfp4AluV2     = 1u << 2,
    kMgTelNvfp4AluV3     = 1u << 3,
    kMgTelNorm2Bar       = 1u << 4,
    kMgTelFastArgmax     = 1u << 5,
};

struct MgFcSpec {
    bool has_fc0 = false;
    uint32_t fc0_m = 0u;
    bool fc1_is_int4 = false;
    bool fc2_int4_fast = false;
    bool fc3_int4_magic = false;
    uint32_t fc4_weight_layout = 0u;
    bool fc5_nvfp4_fast_alu = false;
    bool fc6_int4_subnorm_alu = false;
    bool fc7_nvfp4_alu_v2 = false;
    bool fc8_norm_2bar = false;
    bool fc9_nvfp4_alu_v3 = false;
    bool fc10_lm_head_argmax_only = false;
    uint16_t expected_tel_bits = 0u;
};

inline MgFcSpec mg_resolve_fc_spec(const MgExecProfilePlan& plan, bool is_int4,
                                   uint32_t weight_layout = 0u,
                                   bool has_fixed_m = false, uint32_t fixed_m = 0u,
                                   bool lm_head_argmax_only = false) {
    MgFcSpec s;
    s.has_fc0 = has_fixed_m;
    s.fc0_m = fixed_m;
    s.fc1_is_int4 = is_int4;
    s.fc2_int4_fast = is_int4 && plan.int4_fast_enabled;
    s.fc3_int4_magic = s.fc2_int4_fast && plan.packed_unpack_enabled;
    s.fc4_weight_layout = weight_layout;
    s.fc5_nvfp4_fast_alu = !is_int4 && plan.nvfp4_fast_alu_enabled;
    s.fc6_int4_subnorm_alu = s.fc3_int4_magic && plan.int4_subnorm_alu_enabled;
    s.fc7_nvfp4_alu_v2 = s.fc5_nvfp4_fast_alu && plan.nvfp4_alu_v2_enabled;
    s.fc8_norm_2bar = plan.norm_2bar_enabled;
    s.fc9_nvfp4_alu_v3 = s.fc5_nvfp4_fast_alu && !s.fc7_nvfp4_alu_v2 && plan.nvfp4_alu_v3_enabled;
    s.fc10_lm_head_argmax_only = lm_head_argmax_only;
    if (s.fc6_int4_subnorm_alu) s.expected_tel_bits |= kMgTelInt4SubnormAlu;
    if (s.fc5_nvfp4_fast_alu) s.expected_tel_bits |= kMgTelNvfp4FastAlu;
    if (s.fc7_nvfp4_alu_v2) s.expected_tel_bits |= kMgTelNvfp4AluV2;
    if (s.fc9_nvfp4_alu_v3) s.expected_tel_bits |= kMgTelNvfp4AluV3;
    if (s.fc8_norm_2bar) s.expected_tel_bits |= kMgTelNorm2Bar;
    if (s.fc10_lm_head_argmax_only) s.expected_tel_bits |= kMgTelFastArgmax;
    return s;
}

inline MgExecProfilePlan muse_glimmer_resolve_exec_profile(const MgExecProfileInput& in) {
    MgExecProfilePlan p;
    const bool is_30b_geo = (in.num_layers == 52u && in.D == 6656u && in.I == 19968u &&
                             in.Hq == 32u && in.Hkv == 2u && in.HD == 128u);
    const bool align_ok = (in.D > 0u && (in.D & 15u) == 0u &&
                           in.I > 0u && (in.I & 15u) == 0u &&
                           (!in.is_int4 || ((in.D & 255u) == 0u && (in.I & 255u) == 0u)));

    if (in.profile_req == MgOptProfile::Legacy) {
        p.profile_effective = MgOptProfile::Legacy;
    } else if (!in.metal4_lib) {
        p.profile_effective = MgOptProfile::Legacy;
        if (in.profile_req != MgOptProfile::Auto) {
            p.fallback_reason = "profile_non_metal4";
        }
    } else if (in.profile_req == MgOptProfile::Auto) {
        p.profile_effective = (in.is_m3_ultra && is_30b_geo)
            ? MgOptProfile::M3Ultra
            : MgOptProfile::Legacy;
    } else {
        if (align_ok) {
            p.profile_effective = in.profile_req;
        } else {
            p.profile_effective = MgOptProfile::Legacy;
            p.fallback_reason = "profile_unaligned_geometry";
        }
    }

    if (p.profile_effective == MgOptProfile::M3Ultra ||
        p.profile_effective == MgOptProfile::M3UltraFast) {
        p.gate_up_sg8_mode = MgGateUpSg8Mode::TwoPlane;
        p.kv_only_prefill_mode = 3;
        p.prefix_blit_coalesce_enabled = true;
        p.gpu_df2_verify_mode = MgGpuDf2VerifyMode::Chained;
        p.int4_fast_enabled = in.is_int4;
        p.verify_v2_min_m = in.is_int4 ? 9u : 4u;
        p.df2_fusion_enabled = true;
        p.df2_fused_linear_enabled = true;
        p.packed_unpack_enabled = in.is_int4;
        p.lm_head_bn64_enabled = false;
        p.qkvg_fused_reduce_enabled = true;
        p.splitk_norm_fusion_enabled = false;
        p.nvfp4_fast_alu_enabled = !in.is_int4;
        p.nvfp4_alu_v2_enabled = false;
        p.nvfp4_alu_v3_enabled = !in.is_int4;
        p.int4_subnorm_alu_enabled = in.is_int4;
        p.tap_norm_fusion_enabled = false;
        p.norm_2bar_enabled = true;
        p.fast_argmax_enabled = true;
        p.gqa_balanced_split_enabled = false;
        p.df2_attn_gqa_kind = 2;
        p.df2_attn_gqa_enabled = true;
        p.attn_t1_gqa_enabled = false;
        p.prefers_fixed_spec_k = true;
        if (p.profile_effective == MgOptProfile::M3UltraFast) {
            p.verify_v2_min_m = 4u;
            p.gqa_balanced_split_enabled = true;
            p.df2_attn_gqa_kind = 2;
            p.df2_attn_gqa_enabled = true;
            p.attn_t1_gqa_enabled = true;
        }
    }

    if (in.gqa_balanced_split_mode != -1) {
        p.gqa_balanced_split_enabled = (in.gqa_balanced_split_mode == 1);
    }
    if (in.attn_t1_gqa_mode != -1) {
        p.attn_t1_gqa_enabled = (in.attn_t1_gqa_mode == 1);
    }
    if (in.df2_attn_gqa_mode != -1) {
        p.df2_attn_gqa_kind = resolve_mg_df2_attn_gqa_kind(in.df2_attn_gqa_mode);
        p.df2_attn_gqa_enabled = (p.df2_attn_gqa_kind > 0);
    }
    if (in.prefix_blit_coalesce_mode != -1) {
        p.prefix_blit_coalesce_enabled = (in.prefix_blit_coalesce_mode == 1);
    }
    if (in.kv_only_prefill_mode != -1) {
        p.kv_only_prefill_mode = in.kv_only_prefill_mode;
    }
    if (in.gate_up_sg8_mode != MgGateUpSg8Mode::Auto) {
        p.gate_up_sg8_mode = in.gate_up_sg8_mode;
    }
    if (in.gpu_df2_verify_mode != MgGpuDf2VerifyMode::Auto) {
        p.gpu_df2_verify_mode = in.gpu_df2_verify_mode;
    }
    if (in.int4_fast_mode != -1) {
        p.int4_fast_enabled = (in.int4_fast_mode == 1);
    }
    if (in.verify_v2_mode != -1) {
        p.verify_v2_min_m = resolve_mg_verify_v2_min_m(in.verify_v2_mode);
    }
    if (in.df2_fusion_mode != -1) {
        p.df2_fusion_enabled = (in.df2_fusion_mode == 1);
    }
    if (in.df2_fused_linear_mode != -1) {
        p.df2_fused_linear_enabled = (in.df2_fused_linear_mode == 1);
    }
    if (in.packed_unpack_mode != -1) {
        p.packed_unpack_enabled = resolve_mg_packed_unpack_enabled(in.packed_unpack_mode);
        p.lm_head_bn64_enabled = resolve_mg_lm_bn64_enabled(in.packed_unpack_mode);
    }
    if (in.qkvg_fused_reduce_mode != -1) {
        p.qkvg_fused_reduce_enabled = (in.qkvg_fused_reduce_mode == 1);
    }
    if (in.splitk_norm_fusion_mode != -1) {
        p.splitk_norm_fusion_enabled = (in.splitk_norm_fusion_mode == 1);
    }
    if (in.nvfp4_fast_alu_mode != -1) {
        p.nvfp4_fast_alu_enabled = (in.nvfp4_fast_alu_mode >= 1);
        p.nvfp4_alu_v2_enabled = (in.nvfp4_fast_alu_mode == 2);
        p.nvfp4_alu_v3_enabled = (in.nvfp4_fast_alu_mode == 3);
    }
    if (in.int4_subnorm_alu_mode != -1) {
        p.int4_subnorm_alu_enabled = (in.int4_subnorm_alu_mode == 1);
    }
    if (in.tap_norm_fusion_mode != -1) {
        p.tap_norm_fusion_enabled = (in.tap_norm_fusion_mode == 1);
    }
    if (in.norm_2bar_mode != -1) {
        p.norm_2bar_enabled = (in.norm_2bar_mode == 1);
    }
    if (in.fast_argmax_mode != -1) {
        p.fast_argmax_enabled = (in.fast_argmax_mode == 1);
    }
    // Single-source-of-truth prerequisite gating (Wave 8 P2-1 + §6):
    // effective flags MUST match Metal FC prerequisites.
    if (!p.int4_fast_enabled || !p.packed_unpack_enabled) {
        p.int4_subnorm_alu_enabled = false;
    }
    if (!p.nvfp4_fast_alu_enabled) {
        p.nvfp4_alu_v2_enabled = false;
        p.nvfp4_alu_v3_enabled = false;
    }
    if (p.nvfp4_alu_v2_enabled) {
        p.nvfp4_alu_v3_enabled = false;
    }
    return p;
}

}
