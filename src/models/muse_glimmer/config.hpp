#pragma once
#include "json.hpp"
#include <algorithm>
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

inline MgEnvParseResult muse_glimmer_parse_attn_split_kv_env(const char* ev) {
    MgEnvParseResult r{-1, true, false};
    if (!ev || ev[0] == '\0') return r;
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

inline MgEnvParseResult parse_mg_prefix_blit_coalesce_env(const char* raw) {
    return muse_glimmer_parse_gqa_attn_env(raw);
}

inline bool resolve_mg_prefix_blit_coalesce_enabled(int mode) {
    return mode == 1;
}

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
    int split_kv_mode = -1;  // -1=auto, 0=off (0/1/"off"), 2..64=explicit splits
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
            if (in.T == 1u) {
                auto_dec_sp = (eff_kv < 256u) ? 8u
                            : (eff_kv < 1024u) ? 16u
                            : (eff_kv < 4096u) ? 32u : 64u;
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
    if (in.gqa_mode == 0) {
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
    if (in.split_kv_mode == -1 && in.T <= 15u && sp < 2u) {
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
};

struct MgResidentBf16BudgetPlan {
    bool allowed = false;
    bool prefix_conflict_warning = false;
    uint64_t one_mat_bytes = 0u;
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
    constexpr uint64_t kMaxU64 = ~uint64_t{0};
    if ((uint64_t)in.I > kMaxU64 / (uint64_t)in.D) {
        p.reason = "size_overflow";
        return p;
    }
    const uint64_t mat_elems = (uint64_t)in.I * (uint64_t)in.D;
    if (mat_elems > kMaxU64 / 2ull) {
        p.reason = "size_overflow";
        return p;
    }
    p.one_mat_bytes = mat_elems * 2ull;
    if (in.max_buffer_length > 0u && p.one_mat_bytes > in.max_buffer_length) {
        p.reason = "exceeds_max_buffer_length";
        return p;
    }
    if ((uint64_t)in.num_layers > kMaxU64 / 3ull) {
        p.reason = "size_overflow";
        return p;
    }
    const uint64_t total_mats = (uint64_t)in.num_layers * 3ull;
    if (total_mats > kMaxU64 / p.one_mat_bytes) {
        p.reason = "size_overflow";
        return p;
    }
    p.total_bf16_bytes = total_mats * p.one_mat_bytes;

    auto add_checked = [&](uint64_t a, uint64_t b, uint64_t& out) {
        if (a > kMaxU64 - b) return false;
        out = a + b;
        return true;
    };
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
    SgLocal = 5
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

}
