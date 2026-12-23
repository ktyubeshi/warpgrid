#pragma once
// Wave 8 E44/E45/E46 unified CPU route selector (SuffixDrafter + Dynamic Engram + DF2).
// Pure C++20, zero Metal dependencies. Shared identically by CLI (src/main.cpp) and Server (src/server.hpp).

#include "models/muse_glimmer/spec_lookup.hpp"
#include "models/muse_glimmer/suffix_drafter.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace ink {

inline constexpr int kMgW8MaxVerifyWidth = 64;

enum class MgW8RouteMode : uint8_t {
    Off = 0,
    Shadow = 1,
    Suffix = 2,
    Hybrid = 3,
    Engram = 4,
    Cost = 5,
    Adaptive = 6,
    Narrow = 7,
    Edit = 8,
};

inline constexpr bool mg_w8_is_narrow(MgW8RouteMode mode) noexcept {
    return mode == MgW8RouteMode::Narrow || mode == MgW8RouteMode::Edit;
}

inline const char* mg_w8_route_mode_name(MgW8RouteMode m) {
    switch (m) {
        case MgW8RouteMode::Off: return "off";
        case MgW8RouteMode::Shadow: return "shadow";
        case MgW8RouteMode::Suffix: return "suffix";
        case MgW8RouteMode::Adaptive: return "adaptive";
        case MgW8RouteMode::Narrow: return "narrow";
        case MgW8RouteMode::Edit: return "edit";
        case MgW8RouteMode::Cost: return "cost";
        case MgW8RouteMode::Engram: return "engram";
        case MgW8RouteMode::Hybrid: return "hybrid";
    }
    return "off";
}

enum MgW8SourceBit : uint8_t {
    kMgW8SrcNone = 0,
    kMgW8SrcSuffix = 1,
    kMgW8SrcEngram = 2,
    kMgW8SrcDf2 = 4,
};

enum class MgW8PrimarySource : uint8_t {
    Df2 = 0,
    Suffix = 1,
    Engram = 2,
};

inline const char* mg_w8_primary_source_name(MgW8PrimarySource s) {
    switch (s) {
        case MgW8PrimarySource::Df2: return "df2";
        case MgW8PrimarySource::Suffix: return "suffix";
        case MgW8PrimarySource::Engram: return "engram";
    }
    return "df2";
}

struct MgW8EnvParse {
    MgW8RouteMode mode = MgW8RouteMode::Off;
    bool explicit_set = false;
    bool invalid = false;
};

inline MgW8EnvParse parse_mg_w8_route_env(const char* raw) {
    MgW8EnvParse r;
    if (!raw) return r;
    std::string s = mg_lookup_trim_lower(raw);
    if (s.empty()) return r;
    r.explicit_set = true;
    if (s == "0" || s == "off") r.mode = MgW8RouteMode::Off;
    else if (s == "shadow") r.mode = MgW8RouteMode::Shadow;
    else if (s == "suffix") r.mode = MgW8RouteMode::Suffix;
    else if (s == "adaptive") r.mode = MgW8RouteMode::Adaptive;
    else if (s == "narrow") r.mode = MgW8RouteMode::Narrow;
    else if (s == "edit") r.mode = MgW8RouteMode::Edit;
    else if (s == "cost") r.mode = MgW8RouteMode::Cost;
    else if (s == "engram") r.mode = MgW8RouteMode::Engram;
    else if (s == "hybrid") r.mode = MgW8RouteMode::Hybrid;
    else {
        r.mode = MgW8RouteMode::Off;
        r.invalid = true;
    }
    return r;
}

struct MgW8MaxWParse {
    int max_w = 8;
    bool explicit_set = false;
    bool valid = true;
};

inline MgW8MaxWParse parse_mg_w8_max_w_env(const char* raw, int default_max_w = 8) {
    MgW8MaxWParse r;
    r.max_w = default_max_w;
    if (!raw || raw[0] == '\0') return r;
    std::string s = mg_lookup_trim_lower(raw);
    if (s.empty()) return r;
    r.explicit_set = true;
    if (s == "8") r.max_w = 8;
    else if (s == "16") r.max_w = 16;
    else if (s == "32") r.max_w = 32;
    else if (s == "64") r.max_w = 64;
    else {
        r.valid = false;
        r.max_w = default_max_w;
    }
    return r;
}

struct MgW8RouteResolution {
    MgW8RouteMode effective = MgW8RouteMode::Off;
    int max_w = 8;
    std::string reason = "disabled";
};

inline MgW8RouteResolution resolve_mg_w8_route(
    const MgW8EnvParse& route_env,
    const MgW8MaxWParse& max_w_env,
    MgLookupMode existing_lookup_eff,
    bool is_greedy,
    bool df2_loaded,
    bool logits_override,
    int max_slots,
    int draft_k) {
    if (route_env.invalid) return {MgW8RouteMode::Off, max_w_env.max_w, "invalid_env"};
    if (!max_w_env.valid) return {MgW8RouteMode::Off, max_w_env.max_w, "invalid_max_w_env"};
    if (route_env.mode == MgW8RouteMode::Off) return {MgW8RouteMode::Off, max_w_env.max_w, "disabled"};
    if (existing_lookup_eff != MgLookupMode::Off) {
        return {MgW8RouteMode::Off, max_w_env.max_w, "lookup_flag_conflict"};
    }
    if (!is_greedy) return {MgW8RouteMode::Off, max_w_env.max_w, "non_greedy"};
    if (!df2_loaded) return {MgW8RouteMode::Off, max_w_env.max_w, "no_df2"};
    if (logits_override) return {MgW8RouteMode::Off, max_w_env.max_w, "logits_override"};
    if (max_slots != 1) return {MgW8RouteMode::Off, max_w_env.max_w, "multi_slot"};
    if (draft_k <= 0) return {MgW8RouteMode::Off, max_w_env.max_w, "draft_k_disabled"};
    if (mg_w8_is_narrow(route_env.mode)) {
        if (draft_k != 2) return {MgW8RouteMode::Off, max_w_env.max_w,
                                  route_env.mode == MgW8RouteMode::Edit ? "edit_requires_k2" : "narrow_requires_k2"};
        // MAX_W still has to parse. Both routes use one anchor and two drafts.
        return {route_env.mode, 3, "ok"};
    }
    return {route_env.mode, max_w_env.max_w, "ok"};
}

struct MgW8Candidate {
    uint8_t source_mask = kMgW8SrcNone;
    MgW8PrimarySource primary_source = MgW8PrimarySource::Df2;
    int stable_rank = 99;
    std::array<int32_t, kMgW8MaxVerifyWidth - 1> tokens{};
    int len = 0;                 // unpadded continuation tokens available after clamping
    int verify_w = 0;            // 3 for Narrow and Edit, otherwise W in {4, 8, 16, 32, 64}
    int match_len = 0;
    int support = 0;
    MgMatchOrigin origin = MgMatchOrigin::None;
    int tentative_cursor = -1;
    bool from_cursor = false;
    uint64_t history_epoch = 0;
    MgLookupProposal engram_prop{};
};

// Wave 14: history verification is greedy only. Rejected plans leave the
// caller's original DF2 path (including logits/bias handling) intact.
struct MgRoundPlan {
    enum class Source { Df2, History } source = Source::Df2;
    int physical_rows = 0, max_path_inputs = 0, max_emits = 0, logical_end = 0;
    size_t scratch_bytes = 0; // additional allocation beyond existing linear scratch
    bool needs_logits = false;
    const char* fallback_reason = nullptr;
    bool allowed() const { return source == Source::History; }
};

template<class Budget>
inline MgRoundPlan mg_history_plan(int pos, int seq, int remaining, int width,
                                   int capacity, int tap_stride, int swa_padding,
                                   int slots, Budget&& trigger, MgW8RouteMode mode = MgW8RouteMode::Off) {
    MgRoundPlan p;
    if (slots != 1) p.fallback_reason = "slots";
    else if ((mg_w8_is_narrow(mode) ? width != 3 : width < 4) ||
             width > kMgW8MaxVerifyWidth || width > capacity) p.fallback_reason = "capacity";
    else if (width > tap_stride) p.fallback_reason = "taps";
    else if (width > swa_padding) p.fallback_reason = "swa";
    else if (pos < 0 || seq < pos || width > seq - pos) p.fallback_reason = "context";
    else if (width > remaining) p.fallback_reason = "output";
    else if (trigger(width)) {
        p.needs_logits = true;
        p.fallback_reason = "budget";
    } else {
        p.source = MgRoundPlan::Source::History;
        p.physical_rows = p.max_path_inputs = p.max_emits = width;
        p.logical_end = pos + width;
    }
    return p;
}

struct MgW8RoundDecision {
    bool use_cpu_verify = false;
    int verify_w = 0;
    int verify_k = 0;
    MgW8Candidate cand{};
    bool prompt_unavailable = false;
    bool shadow_suffix_hit = false;
    int shadow_suffix_len = 0;
    int shadow_suffix_match_n = 0;
    bool shadow_engram_hit = false;
    int shadow_engram_len = 0;
    int shadow_engram_match_n = 0;
    int64_t lookup_ns = 0;
};

struct MgW8RouteStats {
    uint64_t total_rounds = 0;
    uint64_t prompt_unavailable = 0;
    uint64_t suffix_rounds = 0;
    uint64_t engram_rounds = 0;
    uint64_t df2_rounds = 0;
    uint64_t suffix_accepted = 0;
    uint64_t engram_accepted = 0;
    uint64_t df2_accepted = 0;
    uint64_t shadow_compared = 0, shadow_lcp = 0;
    uint64_t shadow_suffix_hits = 0;
    uint64_t shadow_engram_hits = 0;
    uint64_t lookup_ns_sum = 0;
    uint64_t update_ns_sum = 0;
    uint64_t verify_w_hist[kMgW8MaxVerifyWidth + 1] = {};
};

inline int mg_w8_select_bucket_width(int unpadded_cont_len, int max_w, int model_max_w, bool from_cursor, int matched_n) noexcept {
    const int cap_w = std::min({max_w, model_max_w, kMgW8MaxVerifyWidth});
    if (unpadded_cont_len >= 63 && cap_w >= 64 &&
        ((matched_n >= 4 && unpadded_cont_len >= 40) || ((from_cursor || matched_n >= 5) && unpadded_cont_len >= 28))) {
        return 64;
    }
    if (unpadded_cont_len >= 31 && cap_w >= 32 &&
        ((matched_n >= 4 && unpadded_cont_len >= 20) || ((from_cursor || matched_n >= 5) && unpadded_cont_len >= 14))) {
        return 32;
    }
    if (unpadded_cont_len >= 15 && cap_w >= 16) return 16;
    if (unpadded_cont_len >= 7 && cap_w >= 8) return 8;
    if (unpadded_cont_len >= 3 && cap_w >= 4) return 4;
    return 0;
}

// E46 pilot calibration, M3 Ultra INT4, k=7, short verbatim code copy.
// Rows are repeated timing observations, not independent prompt families.
// Measured wall time already includes exposed lookup, update and commit.
struct MgW8Cost {
    int samples;
    double emitted, ms;
    double rate() const { return samples >= 30 && ms > 0 ? emitted / ms : 0; }
};

template<class Diagnostics>
inline bool mg_w8_calibrated(const Diagnostics& d, int draft_k, MgW8RouteMode mode) {
    if (d.quant_format != "int4" || d.opt_profile != "m3_ultra" ||
        d.resident_bf16 != "off" || d.prepack_eff != "off" || d.gpu_df2_verify != "chained") return false;
    if (mg_w8_is_narrow(mode)) {
        return draft_k == 2 && d.linear_multi_m_max >= 3 && d.attn_split_kv == "decode" && d.attn_t1_gqa == "off";
    }
    return draft_k == 7 && (mode == MgW8RouteMode::Cost || mode == MgW8RouteMode::Adaptive);
}

inline const char* mg_w8_init_failure(MgW8RouteMode mode) {
    if (mode == MgW8RouteMode::Edit) return "edit_uncalibrated";
    if (mode == MgW8RouteMode::Narrow) return "narrow_uncalibrated";
    if (mode == MgW8RouteMode::Adaptive) return "adaptive_uncalibrated";
    return "w8_init_failed";
}

inline int mg_w8_cost_width(const MgW8Candidate& c, int64_t pos, bool calibrated) {
    if (!calibrated || pos > 2048 || c.primary_source != MgW8PrimarySource::Suffix ||
        c.origin != MgMatchOrigin::Prompt || (!c.from_cursor && c.match_len < 16)) return 0;
    const MgW8Cost df2{70, 7.286, 45.327};
    double best = df2.rate() * 1.03;
    int width = 0;
    for (auto [w, cost] : std::array<std::pair<int, MgW8Cost>, 3>{{
             {16, {42, 15.0, 59.499}}, {32, {35, 27.714, 114.995}}, {64, {44, 48.5, 187.823}}}}) {
        if (w <= c.verify_w && cost.rate() > best) {
            best = cost.rate();
            width = w;
        }
    }
    return width;
}

// Request-local feedback. Only a confirmed cursor may inherit a wide
// window. Rejected spans and new matches restart conservatively.
struct MgAdaptiveWidth {
    int next = 16;
    int cooldown = 0;
    double df2_ms_per_token = 0;

    int choose(const MgW8Candidate& c, bool calibrated) const {
        if (!calibrated || cooldown || c.primary_source != MgW8PrimarySource::Suffix ||
            c.origin != MgMatchOrigin::Prompt || (!c.from_cursor && c.match_len < 16)) return 0;
        const int cap = c.from_cursor ? next : 16;
        return c.verify_w >= 8 ? std::min(c.verify_w, cap) : 0;
    }

    void observe(int width, int accepted, int kept, double ms) {
        if (!width) {
            if (cooldown) --cooldown;
            next = 16;
            // Ignore truncated final rounds and unmeasured samples.
            if (ms > 0 && kept == accepted + 1) {
                double cost = ms / kept;
                df2_ms_per_token = df2_ms_per_token > 0 ? 0.8 * df2_ms_per_token + 0.2 * cost : cost;
            }
            return;
        }
        if (kept < width || accepted != width - 1) {
            next = 8;
            cooldown = kept <= width / 4 ? 2 : 0;
        } else if (ms > 0 && df2_ms_per_token > 0 && ms / width > df2_ms_per_token * 1.05) {
            next = std::max(8, width / 2);
        } else {
            next = std::min(kMgW8MaxVerifyWidth, width * 2);
        }
    }
};

class MgW8RouteController {
public:
    MgW8RouteController() = default;

    bool init(MgW8RouteMode mode, int max_w,
              const MgDynamicEngramConfig& engram_cfg = MgDynamicEngramConfig{},
              const MgSuffixConfig& suffix_cfg = MgSuffixConfig{}, bool calibrated = false) {
        calibrated_ = calibrated;
        mode_ = mode;
        max_w_ = mg_w8_is_narrow(mode) ? 3 : std::clamp(max_w, 4, kMgW8MaxVerifyWidth);
        stats_ = MgW8RouteStats{};
        adaptive_ = {};
        initialized_ = false;
        if (mode_ == MgW8RouteMode::Off) return true;
        if ((mode_ == MgW8RouteMode::Adaptive || mg_w8_is_narrow(mode_)) && !calibrated_) {
            mode_ = MgW8RouteMode::Off;
            return false;
        }
        MgSuffixConfig sc = suffix_cfg;
        sc.max_width = max_w_;
        sc.index_ngrams = mode_ != MgW8RouteMode::Edit;
        suffix_.configure(sc);
        if (mode_ == MgW8RouteMode::Shadow || mode_ == MgW8RouteMode::Hybrid || mode_ == MgW8RouteMode::Engram) {
            MgDynamicEngramConfig ec = engram_cfg;
            ec.max_k = std::min(std::max(1, max_w_ - 1), kMgLookupMaxCandidate);
            if (!engram_.init(ec)) {
                mode_ = MgW8RouteMode::Off;
                return false;
            }
        }
        initialized_ = true;
        return true;
    }

    bool active() const noexcept { return initialized_ && mode_ != MgW8RouteMode::Off; }
    MgW8RouteMode mode() const noexcept { return mode_; }
    int max_w() const noexcept { return max_w_; }
    uint64_t history_epoch() const noexcept { return suffix_.history_epoch(); }
    int64_t history_size() const noexcept { return static_cast<int64_t>(suffix_.history_size()); }
    const MgW8RouteStats& stats() const noexcept { return stats_; }
    const MgSuffixDrafter& suffix() const noexcept { return suffix_; }
    const MgDynamicEngramIndex& engram() const noexcept { return engram_; }

    void reset_prompt(const std::vector<int32_t>& prompt_ids) {
        stats_ = MgW8RouteStats{};
        adaptive_ = {};
        if (!active()) return;
        suffix_.reset(prompt_ids);
        if (uses_engram()) {
            engram_.build_from_prompt(prompt_ids.data(), static_cast<int>(prompt_ids.size()));
        }
    }

    void reset() {
        stats_ = MgW8RouteStats{};
        adaptive_ = {};
        if (!active()) return;
        suffix_.reset({});
        if (engram_.initialized()) engram_.reset();
    }

    template <typename StopPred>
    MgW8RoundDecision select_round(
        int32_t anchor_tok,
        int ctx_rem,
        int rem_out,
        int model_max_verify_w,
        StopPred&& is_stop,
        int pos = -1,
        int round_k = -1) const {
        MgW8RoundDecision dec;
        const bool narrow = mg_w8_is_narrow(mode_);
        if (narrow && (round_k != 2 || pos != history_size())) return dec;
        const int min_w = narrow ? 3 : 4;
        if (!active() || ctx_rem < min_w - 1 || rem_out < min_w || model_max_verify_w < min_w) return dec;
        const int eff_max_w = std::min({max_w_, model_max_verify_w, kMgW8MaxVerifyWidth});
        const int eff_max_d = std::min({eff_max_w - 1, ctx_rem, rem_out - 1});
        if (eff_max_d < min_w - 1) return dec;

        auto t0 = std::chrono::steady_clock::now();
        std::vector<MgW8Candidate> cands;
        cands.reserve(4);

        auto push_or_merge = [&](const MgW8Candidate& nc) {
            if (nc.len < min_w - 1 || nc.verify_w < min_w) return;
            const int cmp_n = nc.verify_w - 1;
            for (auto& ex : cands) {
                if (ex.verify_w == nc.verify_w &&
                    std::equal(ex.tokens.begin(), ex.tokens.begin() + cmp_n, nc.tokens.begin())) {
                    ex.source_mask |= nc.source_mask;
                    if (nc.from_cursor && !ex.from_cursor) {
                        ex.from_cursor = true;
                        ex.tentative_cursor = nc.tentative_cursor;
                        ex.primary_source = nc.primary_source;
                    }
                    ex.support = std::max(ex.support, nc.support);
                    ex.match_len = std::max(ex.match_len, nc.match_len);
                    return;
                }
            }
            cands.push_back(nc);
        };

        MgSuffixProposal sp;
        if (mode_ == MgW8RouteMode::Edit) {
            sp = suffix_.peek_edit_prompt(anchor_tok, is_stop);
            dec.prompt_unavailable = !sp.has_draft();
        } else if (narrow) {
            sp = suffix_.peek_prompt(anchor_tok, 2, 2, is_stop);
            // Require a full match even when a cursor points at this occurrence.
            if (sp.matched_n < 16) sp = {};
            dec.prompt_unavailable = !sp.has_draft();
        } else if (mode_ == MgW8RouteMode::Adaptive || mode_ == MgW8RouteMode::Cost) {
            const bool cost = mode_ == MgW8RouteMode::Cost;
            if (calibrated_ && (cost ? history_size() <= 2048 : !adaptive_.cooldown))
                sp = suffix_.peek_prompt(anchor_tok, eff_max_d, cost ? 15 : 7, is_stop);
            dec.prompt_unavailable = !sp.has_draft();
        } else if (mode_ != MgW8RouteMode::Engram) {
            sp = suffix_.peek_before_anchor(anchor_tok, eff_max_w);
        }
        if (sp.has_draft()) {
            dec.shadow_suffix_hit = true;
            dec.shadow_suffix_len = static_cast<int>(sp.draft_tokens.size());
            dec.shadow_suffix_match_n = sp.matched_n;
            MgW8Candidate c;
            c.source_mask = kMgW8SrcSuffix;
            c.primary_source = MgW8PrimarySource::Suffix;
            c.stable_rank = 0;
            c.len = clamp_mg_candidate(
                sp.draft_tokens.data(), static_cast<int>(sp.draft_tokens.size()),
                eff_max_d, ctx_rem, rem_out - 1, is_stop, c.tokens.data(), static_cast<int>(c.tokens.size()));
            c.match_len = sp.matched_n;
            c.support = std::max(1, sp.support);
            c.origin = sp.from_gen ? MgMatchOrigin::Generated : MgMatchOrigin::Prompt;
            c.tentative_cursor = sp.tentative_cursor;
            c.from_cursor = sp.from_cursor;
            c.history_epoch = sp.history_epoch;
            c.verify_w = narrow ? 3 : mg_w8_select_bucket_width(c.len, eff_max_w, model_max_verify_w, c.from_cursor, c.match_len);
            if (c.verify_w >= min_w) push_or_merge(c);
        }

        if (uses_engram()) {
            std::array<MgLookupProposal, kMgEngramMaxConts> eps{};
            const int eng_k = std::min(eff_max_d, kMgLookupMaxCandidate);
            const int ne = engram_.lookup_top3(anchor_tok, eng_k, eps.data(), kMgEngramMaxConts, /*skip_cooldown=*/true);
            if (ne > 0) {
                dec.shadow_engram_hit = true;
                dec.shadow_engram_len = eps[0].len;
                dec.shadow_engram_match_n = eps[0].matched_n;
            }
            if (mode_ == MgW8RouteMode::Hybrid || mode_ == MgW8RouteMode::Engram) {
                for (int i = 0; i < ne; ++i) {
                    const auto& ep = eps[static_cast<size_t>(i)];
                    if (!ep.hit || ep.len < 3) continue;
                    MgW8Candidate c;
                    c.source_mask = kMgW8SrcEngram;
                    c.primary_source = MgW8PrimarySource::Engram;
                    c.stable_rank = 1 + i;
                    c.len = clamp_mg_candidate(
                        ep.tokens.data(), ep.len,
                        eff_max_d, ctx_rem, rem_out - 1, is_stop, c.tokens.data(), static_cast<int>(c.tokens.size()));
                    c.match_len = ep.matched_n;
                    c.support = std::max(1, ep.support);
                    c.origin = ep.origin;
                    c.tentative_cursor = -1;
                    c.from_cursor = false;
                    c.history_epoch = suffix_.history_epoch();
                    c.engram_prop = ep;
                    c.verify_w = mg_w8_select_bucket_width(c.len, eff_max_w, model_max_verify_w, false, c.match_len);
                    if (c.verify_w >= 4) push_or_merge(c);
                }
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        dec.lookup_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();

        if (cands.empty()) return dec;
        if (mode_ == MgW8RouteMode::Shadow) {
            dec.cand = cands.front();
            return dec;
        }

        // Deterministic E44 rule-based tie-break: cursor continuation > match_len > support > stable ID.
        std::sort(cands.begin(), cands.end(), [](const MgW8Candidate& a, const MgW8Candidate& b) {
            if (a.from_cursor != b.from_cursor) return a.from_cursor > b.from_cursor;
            if (a.match_len != b.match_len) return a.match_len > b.match_len;
            if (a.support != b.support) return a.support > b.support;
            return a.stable_rank < b.stable_rank;
        });

        auto& best = cands[0];
        if (mode_ == MgW8RouteMode::Cost) {
            best.verify_w = mg_w8_cost_width(best, history_size(), calibrated_);
        }
        if (mode_ == MgW8RouteMode::Adaptive) {
            best.verify_w = adaptive_.choose(best, calibrated_);
        }
        if (best.verify_w < min_w) return dec;
        dec.use_cpu_verify = true;
        dec.verify_w = best.verify_w;
        dec.verify_k = best.verify_w - 1;
        dec.cand = best;
        return dec;
    }

    // Commit ONLY confirmed KV inputs `[anchor] + accepted_drafts[0..emitted_kv-2]` (count == emitted_kv).
    void commit_round(
        int32_t anchor_tok,
        const int32_t* draft_ids,
        int accepted_m,
        int emitted_kv,
        bool has_next_anchor,
        int32_t next_anchor,
        int64_t pos_after_commit,
        const MgW8RoundDecision& dec, double elapsed_ms = 0) {
        if (!active()) return;
        auto t0 = std::chrono::steady_clock::now();
        stats_.lookup_ns_sum += static_cast<uint64_t>(std::max<int64_t>(0, dec.lookup_ns));
        ++stats_.total_rounds;
        if (dec.prompt_unavailable) ++stats_.prompt_unavailable;
        if (mode_ == MgW8RouteMode::Adaptive && has_next_anchor)
            adaptive_.observe(dec.use_cpu_verify ? dec.verify_w : 0, accepted_m, emitted_kv, elapsed_ms);
        if (dec.shadow_suffix_hit) ++stats_.shadow_suffix_hits;
        if (dec.shadow_engram_hit) ++stats_.shadow_engram_hits;

        if (mode_ == MgW8RouteMode::Shadow && dec.cand.len > 0 && draft_ids) {
            // Only the accepted prefix and the target bonus are observable.
            int n = std::min(dec.cand.len, accepted_m + int(has_next_anchor));
            int lcp = 0;
            while (lcp < n && dec.cand.tokens[lcp] == (lcp < accepted_m ? draft_ids[lcp] : next_anchor)) ++lcp;
            stats_.shadow_compared += n;
            stats_.shadow_lcp += lcp;
        }
        const int kv_n = std::clamp(emitted_kv, 1, kMgW8MaxVerifyWidth);
        const int n_acc_inputs = std::max(0, std::min(accepted_m, kv_n - 1));
        std::array<int32_t, kMgW8MaxVerifyWidth> confirmed{};
        confirmed[0] = anchor_tok;
        for (int i = 0; i < n_acc_inputs && draft_ids; ++i) {
            confirmed[static_cast<size_t>(1 + i)] = draft_ids[i];
        }
        const int n_conf = 1 + n_acc_inputs;

        if (dec.use_cpu_verify && dec.cand.primary_source == MgW8PrimarySource::Suffix) {
            ++stats_.suffix_rounds;
            stats_.suffix_accepted += static_cast<uint64_t>(std::max(0, accepted_m));
            const int w_idx = std::clamp(dec.verify_w, 0, kMgW8MaxVerifyWidth);
            ++stats_.verify_w_hist[w_idx];
            const int next_cur = (accepted_m >= 1 && dec.cand.tentative_cursor >= 0 && has_next_anchor)
                ? (dec.cand.tentative_cursor + n_conf)
                : -1;
            suffix_.commit_warpgrid(n_conf, confirmed.data(), has_next_anchor, next_anchor, next_cur);
            suffix_.note_suffix_outcome(accepted_m);
        } else if (dec.use_cpu_verify && dec.cand.primary_source == MgW8PrimarySource::Engram) {
            ++stats_.engram_rounds;
            stats_.engram_accepted += static_cast<uint64_t>(std::max(0, accepted_m));
            const int w_idx = std::clamp(dec.verify_w, 0, kMgW8MaxVerifyWidth);
            ++stats_.verify_w_hist[w_idx];
            suffix_.commit_warpgrid(n_conf, confirmed.data(), false, 0, -1);
            suffix_.tick_dflash_round();
        } else {
            ++stats_.df2_rounds;
            stats_.df2_accepted += static_cast<uint64_t>(std::max(0, accepted_m));
            suffix_.commit_warpgrid(n_conf, confirmed.data(), false, 0, -1);
            suffix_.tick_dflash_round();
        }

        if (uses_engram()) {
            if (dec.use_cpu_verify && dec.cand.primary_source == MgW8PrimarySource::Engram) {
                engram_.record_outcome(dec.cand.engram_prop, accepted_m, pos_after_commit);
            }
            for (int i = 0; i < n_conf; ++i) {
                engram_.append_token(confirmed[static_cast<size_t>(i)]);
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        stats_.update_ns_sum += static_cast<uint64_t>(std::max<int64_t>(
            0, std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()));
    }

private:
    MgW8RouteMode mode_ = MgW8RouteMode::Off;
    int max_w_ = 8;
    bool initialized_ = false;
    bool uses_engram() const noexcept {
        return engram_.initialized() && (mode_ == MgW8RouteMode::Shadow ||
            mode_ == MgW8RouteMode::Hybrid || mode_ == MgW8RouteMode::Engram);
    }

    bool calibrated_ = false;
    MgAdaptiveWidth adaptive_;
    MgSuffixDrafter suffix_;
    MgDynamicEngramIndex engram_;
    MgW8RouteStats stats_;
};

} // namespace ink
