#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ink {

// Pure C++20 speculative lookup / dynamic Engram primitives for Muse-Glimmer (Wave 4 E22+).
// Zero Metal or backend dependencies. All hot-path methods avoid dynamic heap allocation.

inline constexpr int kMgLookupMaxCandidate = 16;
inline constexpr int kMgEngramMaxOccs = 10;
inline constexpr int kMgEngramMaxConts = 3;
inline constexpr int kMgEngramMaxOrders = 8;

enum class MgLookupMode : uint8_t {
    Off = 0,
    Shadow = 1,
    Prompt = 2,
    Dynamic = 3,
    Hybrid = 4,
};

inline const char* mg_lookup_mode_name(MgLookupMode m) {
    switch (m) {
        case MgLookupMode::Off: return "off";
        case MgLookupMode::Shadow: return "shadow";
        case MgLookupMode::Prompt: return "prompt";
        case MgLookupMode::Dynamic: return "dynamic";
        case MgLookupMode::Hybrid: return "hybrid";
    }
    return "off";
}

enum class MgLookupTraceMode : uint8_t {
    Off = 0,
    Summary = 1,
    Replay = 2,
};

inline const char* mg_lookup_trace_mode_name(MgLookupTraceMode m) {
    switch (m) {
        case MgLookupTraceMode::Off: return "off";
        case MgLookupTraceMode::Summary: return "summary";
        case MgLookupTraceMode::Replay: return "replay";
    }
    return "off";
}

enum class MgMatchOrigin : uint8_t {
    None = 0,
    Prompt = 1,
    Generated = 2,
    Boundary = 3,
};

inline const char* mg_match_origin_name(MgMatchOrigin o) {
    switch (o) {
        case MgMatchOrigin::None: return "none";
        case MgMatchOrigin::Prompt: return "prompt";
        case MgMatchOrigin::Generated: return "generated";
        case MgMatchOrigin::Boundary: return "boundary";
    }
    return "none";
}

inline std::string mg_lookup_trim_lower(const char* raw) {
    if (!raw) return {};
    std::string_view sv(raw);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    std::string out;
    out.reserve(sv.size());
    for (char ch : sv) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    return out;
}

struct MgLookupEnvParse {
    MgLookupMode mode = MgLookupMode::Off;
    bool explicit_set = false;
    bool invalid = false;
    std::string raw_value;
};

inline MgLookupEnvParse parse_mg_lookup_env(const char* raw) {
    MgLookupEnvParse r;
    if (!raw) return r;
    r.raw_value = raw;
    std::string s = mg_lookup_trim_lower(raw);
    if (s.empty()) return r;
    r.explicit_set = true;
    if (s == "0" || s == "off") {
        r.mode = MgLookupMode::Off;
    } else if (s == "1" || s == "shadow") {
        r.mode = MgLookupMode::Shadow;
    } else if (s == "prompt") {
        r.mode = MgLookupMode::Prompt;
    } else if (s == "dynamic") {
        r.mode = MgLookupMode::Dynamic;
    } else if (s == "hybrid") {
        r.mode = MgLookupMode::Hybrid;
    } else {
        r.mode = MgLookupMode::Off;
        r.invalid = true;
    }
    return r;
}

struct MgLookupTraceEnvParse {
    MgLookupTraceMode mode = MgLookupTraceMode::Off;
    bool explicit_set = false;
    bool invalid = false;
    std::string raw_value;
};

inline MgLookupTraceEnvParse parse_mg_lookup_trace_env(const char* raw) {
    MgLookupTraceEnvParse r;
    if (!raw) return r;
    r.raw_value = raw;
    std::string s = mg_lookup_trim_lower(raw);
    if (s.empty()) return r;
    r.explicit_set = true;
    if (s == "0" || s == "off") {
        r.mode = MgLookupTraceMode::Off;
    } else if (s == "summary") {
        r.mode = MgLookupTraceMode::Summary;
    } else if (s == "replay") {
        r.mode = MgLookupTraceMode::Replay;
    } else {
        r.mode = MgLookupTraceMode::Off;
        r.invalid = true;
    }
    return r;
}

struct MgLookupResolution {
    MgLookupMode effective = MgLookupMode::Off;
    std::string reason = "disabled";
};

// In E22 (observation & replay only), active lookup modes downgrade to Shadow.
inline MgLookupResolution resolve_mg_e22_lookup_mode(
    const MgLookupEnvParse& parsed,
    bool is_greedy,
    bool df2_loaded,
    bool spec_ngram,
    int max_slots,
    int draft_k) {
    if (parsed.invalid) return {MgLookupMode::Off, "invalid_env"};
    if (parsed.mode == MgLookupMode::Off) return {MgLookupMode::Off, "disabled"};
    if (!is_greedy) return {MgLookupMode::Off, "non_greedy"};
    if (!df2_loaded) return {MgLookupMode::Off, "no_df2"};
    if (spec_ngram) return {MgLookupMode::Off, "spec_ngram_conflict"};
    if (max_slots != 1) return {MgLookupMode::Off, "multi_slot"};
    if (draft_k <= 0) return {MgLookupMode::Off, "draft_k_disabled"};
    if (parsed.mode == MgLookupMode::Prompt ||
        parsed.mode == MgLookupMode::Dynamic ||
        parsed.mode == MgLookupMode::Hybrid) {
        return {MgLookupMode::Shadow, "e22_shadow_only"};
    }
    return {MgLookupMode::Shadow, "ok"};
}

// Wave 8 E44: active lookup resolution permitting Prompt/Dynamic/Hybrid DF2-bypass when preconditions hold.
inline MgLookupResolution resolve_mg_lookup_mode(
    const MgLookupEnvParse& parsed,
    bool is_greedy,
    bool df2_loaded,
    bool spec_ngram,
    int max_slots,
    int draft_k) {
    if (parsed.invalid) return {MgLookupMode::Off, "invalid_env"};
    if (parsed.mode == MgLookupMode::Off) return {MgLookupMode::Off, "disabled"};
    if (!is_greedy) return {MgLookupMode::Off, "non_greedy"};
    if (!df2_loaded) return {MgLookupMode::Off, "no_df2"};
    if (spec_ngram) return {MgLookupMode::Off, "spec_ngram_conflict"};
    if (max_slots != 1) return {MgLookupMode::Off, "multi_slot"};
    if (draft_k <= 0) return {MgLookupMode::Off, "draft_k_disabled"};
    return {parsed.mode, "ok"};
}

struct MgEngramGateConfig {
    int min_matched_n = 8;
    int min_support = 2;
    int min_cand_len = 4;
    bool prompt_only = false;
};

// Parse comma-separated WARPGRID_MG_ENGRAM_GATE overrides, e.g. "n=8,sup=2,len=4,prompt_only=0".
inline MgEngramGateConfig parse_mg_engram_gate_env(const char* raw) {
    MgEngramGateConfig cfg;
    if (!raw || raw[0] == '\0') return cfg;
    std::string_view sv(raw);
    while (!sv.empty()) {
        size_t comma = sv.find(',');
        std::string_view tok = (comma == std::string_view::npos) ? sv : sv.substr(0, comma);
        if (comma == std::string_view::npos) sv = {};
        else sv.remove_prefix(comma + 1);
        size_t eq = tok.find('=');
        if (eq == std::string_view::npos) continue;
        std::string_view k = tok.substr(0, eq);
        std::string_view v = tok.substr(eq + 1);
        std::string vs(v);
        char* endp = nullptr;
        long iv = std::strtol(vs.c_str(), &endp, 10);
        if (endp == vs.c_str()) continue;
        if (k == "n" || k == "min_n") cfg.min_matched_n = std::clamp<int>((int)iv, 2, 64);
        else if (k == "sup" || k == "min_sup") cfg.min_support = std::clamp<int>((int)iv, 1, 16);
        else if (k == "len" || k == "min_len") cfg.min_cand_len = std::clamp<int>((int)iv, 1, kMgLookupMaxCandidate);
        else if (k == "prompt_only") cfg.prompt_only = (iv != 0);
    }
    return cfg;
}

// Classify a match spanning [key_start, cont_end_exclusive) against [0, prompt_len).
inline MgMatchOrigin classify_mg_match_origin(int64_t key_start, int64_t cont_end_exclusive, int64_t prompt_len) {
    if (key_start < 0 || cont_end_exclusive <= key_start) return MgMatchOrigin::None;
    if (cont_end_exclusive <= prompt_len) return MgMatchOrigin::Prompt;
    if (key_start >= prompt_len) return MgMatchOrigin::Generated;
    return MgMatchOrigin::Boundary;
}

// Clamp a candidate slice to min(avail, max_k, ctx_rem, out_rem), stopping inclusively at the first stop token.
template <typename StopPred>
inline int clamp_mg_candidate(
    const int32_t* src,
    int avail,
    int max_k,
    int ctx_rem,
    int out_rem,
    StopPred&& is_stop,
    int32_t* dst = nullptr,
    int dst_cap = 0) {
    if (!src || avail <= 0 || max_k <= 0 || ctx_rem <= 0 || out_rem <= 0) return 0;
    int lim = std::min({avail, max_k, ctx_rem, out_rem});
    if (dst) lim = std::min(lim, std::max(0, dst_cap));
    int out_n = 0;
    for (int i = 0; i < lim; ++i) {
        const int32_t tok = src[i];
        if (dst) dst[i] = tok;
        ++out_n;
        if (is_stop(tok)) break;
    }
    return out_n;
}

inline int clamp_mg_candidate(
    const int32_t* src,
    int avail,
    int max_k,
    int ctx_rem,
    int out_rem,
    std::span<const int32_t> stop_ids,
    int32_t* dst = nullptr,
    int dst_cap = 0) {
    return clamp_mg_candidate(
        src, avail, max_k, ctx_rem, out_rem,
        [stop_ids](int32_t t) {
            for (int32_t s : stop_ids) {
                if (t == s) return true;
            }
            return false;
        },
        dst, dst_cap);
}

struct MgLookupProposal {
    bool hit = false;
    const char* source = "none";
    int matched_n = 0;
    int64_t key_start = -1;
    int64_t cont_pos = -1;
    int avail = 0;
    int len = 0;
    int support = 0;
    int64_t last_seen_pos = -1;
    int trials = 0;
    int total_accepted = 0;
    int full_rejects = 0;
    int key_trials = 0;
    int key_total_accepted = 0;
    int key_full_rejects = 0;
    bool cooldown_active = false;
    MgMatchOrigin origin = MgMatchOrigin::None;
    std::array<int32_t, kMgLookupMaxCandidate> tokens{};
};

// Matches ink::ngram_lookup semantics identically for (min_order=2, max_order=4, min_cont=1),
// except trailing padding is omitted (`len == avail`).
inline MgLookupProposal mg_lookup_ngram_full(
    std::span<const int32_t> hist,
    int32_t anchor_tok,
    int max_k,
    int min_order = 2,
    int max_order = 4,
    int min_cont = 1,
    int64_t prompt_len = 0) {
    MgLookupProposal p;
    if (max_k <= 0 || min_cont <= 0 || max_order < min_order) return p;
    const int eff_k = std::min(max_k, kMgLookupMaxCandidate);
    const int hlen = static_cast<int>(hist.size());
    if (hlen < 3) return p;
    for (int n = max_order; n >= min_order; --n) {
        if (hlen < n) continue;
        for (int start = hlen - n; start >= 0; --start) {
            if (start + n >= hlen) continue;
            if (hist[static_cast<size_t>(start + n - 1)] != anchor_tok) continue;
            bool ok = true;
            for (int m = 0; m < n - 1; ++m) {
                if (hist[static_cast<size_t>(start + m)] != hist[static_cast<size_t>(hlen - (n - 1) + m)]) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            const int avail = std::min(eff_k, hlen - (start + n));
            if (avail < min_cont) continue;
            p.hit = true;
            p.source = "ngram_full";
            p.matched_n = n;
            p.key_start = start;
            p.cont_pos = start + n;
            p.avail = hlen - (start + n);
            p.len = avail;
            p.support = 1;
            p.last_seen_pos = start + n;
            p.origin = classify_mg_match_origin(start, static_cast<int64_t>(start + n + avail), prompt_len);
            for (int j = 0; j < avail; ++j) {
                p.tokens[static_cast<size_t>(j)] = hist[static_cast<size_t>(start + n + j)];
            }
            return p;
        }
    }
    return p;
}

// Prompt-only lookup (E23-C): key is suffix(hist + [anchor_tok], n),
// while match positions and continuation tokens are strictly restricted to [0, min(prompt_len, hist.size())).
inline MgLookupProposal mg_lookup_prompt_only(
    std::span<const int32_t> hist,
    int64_t prompt_len,
    int32_t anchor_tok,
    int max_k,
    int min_order = 2,
    int max_order = 4,
    int min_cont = 1) {
    MgLookupProposal p;
    if (max_k <= 0 || min_cont <= 0 || max_order < min_order || prompt_len <= 0) return p;
    const int eff_k = std::min(max_k, kMgLookupMaxCandidate);
    const int hlen = static_cast<int>(hist.size());
    const int search_end = static_cast<int>(std::min<int64_t>(prompt_len, hlen));
    if (search_end < min_order + min_cont) return p;
    for (int n = max_order; n >= min_order; --n) {
        if (hlen < n - 1 || search_end < n + min_cont) continue;
        for (int start = search_end - n - min_cont; start >= 0; --start) {
            if (hist[static_cast<size_t>(start + n - 1)] != anchor_tok) continue;
            bool ok = true;
            for (int m = 0; m < n - 1; ++m) {
                if (hist[static_cast<size_t>(start + m)] != hist[static_cast<size_t>(hlen - (n - 1) + m)]) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            const int raw_avail = search_end - (start + n);
            const int avail = std::min(eff_k, raw_avail);
            if (avail < min_cont) continue;
            p.hit = true;
            p.source = "prompt_only";
            p.matched_n = n;
            p.key_start = start;
            p.cont_pos = start + n;
            p.avail = raw_avail;
            p.len = avail;
            p.support = 1;
            p.last_seen_pos = start + n;
            p.origin = MgMatchOrigin::Prompt;
            for (int j = 0; j < avail; ++j) {
                p.tokens[static_cast<size_t>(j)] = hist[static_cast<size_t>(start + n + j)];
            }
            return p;
        }
    }
    return p;
}

inline uint64_t mg_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t mg_hash_key_init(int key_len) {
    return mg_splitmix64(0x517cc1b727220a95ULL ^ static_cast<uint64_t>(key_len));
}

inline uint64_t mg_hash_key_step(uint64_t h, int32_t tok) {
    return mg_splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x9e3779b97f4a7c15ULL));
}

inline uint64_t mg_hash_cont_tokens(const int32_t* toks, int len) {
    uint64_t h = mg_splitmix64(0x243f6a8885a308d3ULL ^ static_cast<uint64_t>(len));
    for (int i = 0; i < len; ++i) {
        h = mg_splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(toks[i])) + 0x9e3779b97f4a7c15ULL));
    }
    return h;
}

struct MgDynamicEngramConfig {
    std::vector<int> orders = {4, 8, 16, 32};
    int max_k = 7;
    int ring_capacity = 65536;
    size_t max_index_bytes = 8u * 1024u * 1024u;
    int cooldown_strikes = 2;
    int cooldown_tokens = 16;
    int max_conts = kMgEngramMaxConts;
    int max_occs_per_key = kMgEngramMaxOccs;
    // Optional deterministic hash override for collision unit tests (when non-null).
    uint64_t (*hash_override)(const int32_t* toks, int n) = nullptr;
};

// Fixed-capacity, ring-backed, 4-way set-associative Dynamic Engram index (E24).
// - Lazy allocation via init(cfg): default-constructed instance allocates 0 bytes.
// - Zero dynamic allocations in reset(), build_from_prompt(), append_token(), lookup_top3(), record_outcome().
// - Stores up to 10 distinct occ_cont_pos per key, full token-by-token verification on every lookup/insert.
// - Returns up to 3 distinct continuations sorted deterministically: support desc -> last_seen_pos desc -> cont_pos desc.
// - Never merges a truncated tail continuation with a longer continuation.
class MgDynamicEngramIndex {
public:
    static constexpr size_t kBucketWays = 4;

    struct ContStat {
        uint64_t sig = 0;
        int32_t len = 0;
        int32_t trials = 0;
        int32_t total_accepted = 0;
        int32_t full_rejects = 0;
    };

    struct Entry {
        uint64_t key_hash = 0;
        uint64_t generation = 0;
        int64_t key_end_pos = -1;     // newest live occ_cont_pos; key tokens are [key_end_pos - key_len, key_end_pos)
        int64_t last_seen_pos = -1;
        int64_t cooldown_until_pos = 0;
        int64_t occ_pos[kMgEngramMaxOccs]{};
        ContStat cont_stats[kMgEngramMaxConts]{};
        int32_t trials = 0;
        int32_t total_accepted = 0;
        int32_t full_rejects = 0;
        int16_t key_len = 0;
        uint8_t occ_count = 0;
        uint8_t occ_head = 0;
        uint8_t consecutive_full_rejects = 0;
        uint8_t occupied = 0;
        uint8_t cont_stat_head = 0;
        uint8_t pad = 0;
    };

    MgDynamicEngramIndex() = default;

    bool initialized() const { return !entries_.empty() && !ring_.empty(); }
    int64_t end_pos() const { return end_pos_; }
    int64_t prompt_len() const { return prompt_len_; }
    uint64_t generation() const { return generation_; }
    uint64_t evictions() const { return evictions_; }
    int ring_capacity() const { return ring_cap_; }
    size_t bucket_count() const { return bucket_count_; }
    size_t entry_capacity() const { return entries_.size(); }
    size_t allocated_bytes() const {
        return ring_.capacity() * sizeof(int32_t) + entries_.capacity() * sizeof(Entry);
    }
    int min_valid_pos() const {
        return static_cast<int>(std::max<int64_t>(0, end_pos_ - static_cast<int64_t>(ring_cap_)));
    }
    const MgDynamicEngramConfig& config() const { return cfg_; }
    std::span<const int> orders_desc() const {
        return std::span<const int>(orders_desc_.data(), static_cast<size_t>(num_orders_));
    }

    bool init(const MgDynamicEngramConfig& cfg) {
        cfg_ = cfg;
        cfg_.max_k = std::clamp(cfg_.max_k, 1, kMgLookupMaxCandidate);
        cfg_.max_conts = std::clamp(cfg_.max_conts, 1, kMgEngramMaxConts);
        cfg_.max_occs_per_key = std::clamp(cfg_.max_occs_per_key, 1, kMgEngramMaxOccs);
        if (cfg_.cooldown_strikes < 1) cfg_.cooldown_strikes = 1;
        if (cfg_.cooldown_tokens < 0) cfg_.cooldown_tokens = 0;

        num_orders_ = 0;
        for (int n : cfg_.orders) {
            if (n < 1) continue;
            bool dup = false;
            for (int i = 0; i < num_orders_; ++i) {
                if (orders_desc_[static_cast<size_t>(i)] == n) { dup = true; break; }
            }
            if (!dup && num_orders_ < kMgEngramMaxOrders) {
                orders_desc_[static_cast<size_t>(num_orders_++)] = n;
            }
        }
        std::sort(orders_desc_.begin(), orders_desc_.begin() + num_orders_, std::greater<int>());
        if (num_orders_ == 0) {
            orders_desc_[0] = 4;
            num_orders_ = 1;
        }

        if (cfg_.ring_capacity < 4) cfg_.ring_capacity = 4;
        const size_t ring_bytes = static_cast<size_t>(cfg_.ring_capacity) * sizeof(int32_t);
        const size_t bucket_bytes = kBucketWays * sizeof(Entry);
        if (cfg_.max_index_bytes < ring_bytes + bucket_bytes) {
            ring_.clear();
            entries_.clear();
            ring_cap_ = 0;
            bucket_count_ = 0;
            bucket_mask_ = 0;
            return false;
        }
        const size_t max_buckets = (cfg_.max_index_bytes - ring_bytes) / bucket_bytes;
        size_t pow2 = 1;
        while ((pow2 << 1) <= max_buckets && pow2 < (size_t{1} << 30)) {
            pow2 <<= 1;
        }
        ring_cap_ = cfg_.ring_capacity;
        bucket_count_ = pow2;
        bucket_mask_ = pow2 - 1;
        ring_.assign(static_cast<size_t>(ring_cap_), 0);
        entries_.assign(bucket_count_ * kBucketWays, Entry{});
        generation_ = 1;
        end_pos_ = 0;
        prompt_len_ = 0;
        evictions_ = 0;
        return true;
    }

    void reset() {
        if (!initialized()) return;
        end_pos_ = 0;
        prompt_len_ = 0;
        evictions_ = 0;
        ++generation_;
        if (generation_ == 0) {
            generation_ = 1;
            for (auto& e : entries_) e = Entry{};
        }
    }

    void set_prompt_len(int64_t n) { prompt_len_ = std::max<int64_t>(0, n); }

    void build_from_prompt(const int32_t* toks, int n) {
        if (!initialized()) return;
        reset();
        if (!toks || n <= 0) return;
        prompt_len_ = n;
        for (int i = 0; i < n; ++i) append_token(toks[i]);
    }

    void append_token(int32_t tok) {
        if (!initialized()) return;
        const int64_t p = end_pos_;
        // Register keys [p - n, p) with continuation start position p BEFORE overwriting ring_[p % cap].
        // Require p - n >= (p + 1) - ring_cap_ so the full key remains intact in the ring after writing tok.
        const int64_t min_after_write = std::max<int64_t>(0, (p + 1) - static_cast<int64_t>(ring_cap_));
        for (int oi = 0; oi < num_orders_; ++oi) {
            const int n = orders_desc_[static_cast<size_t>(oi)];
            if (p < n) continue;
            const int64_t key_start = p - n;
            if (key_start < min_after_write) continue;
            const uint64_t kh = hash_ring_range(key_start, n);
            insert_occurrence(kh, key_start, n, p);
        }
        ring_[static_cast<size_t>(p % ring_cap_)] = tok;
        end_pos_ = p + 1;
    }

    // Lookup up to max_out (1..3) distinct continuations for the longest matching order.
    // Returns number of proposals written into out_proposals.
    int lookup_top3(
        int32_t anchor_tok,
        int max_k,
        MgLookupProposal* out_proposals,
        int max_out = kMgEngramMaxConts,
        bool skip_cooldown = false) const {
        if (!initialized() || !out_proposals || max_k <= 0 || max_out <= 0) return 0;
        const int eff_k = std::min({max_k, cfg_.max_k, kMgLookupMaxCandidate});
        const int eff_out = std::min(max_out, cfg_.max_conts);
        const int64_t min_valid = std::max<int64_t>(0, end_pos_ - static_cast<int64_t>(ring_cap_));

        for (int oi = 0; oi < num_orders_; ++oi) {
            const int n = orders_desc_[static_cast<size_t>(oi)];
            if (end_pos_ < n - 1) continue;
            const int64_t prefix_start = end_pos_ - (n - 1);
            if (prefix_start < min_valid) continue;

            const uint64_t kh = hash_query_key(prefix_start, n, anchor_tok);
            const Entry* e = find_entry(kh, prefix_start, n, anchor_tok, min_valid);
            if (!e) continue;
            const bool cooled = (end_pos_ < e->cooldown_until_pos);
            if (skip_cooldown && cooled) continue;

            struct Group {
                int64_t cont_pos = -1;
                int64_t last_seen_pos = -1;
                int raw_avail = 0;
                int len = 0;
                int support = 0;
                uint64_t sig = 0;
                std::array<int32_t, kMgLookupMaxCandidate> toks{};
            };
            std::array<Group, kMgEngramMaxOccs> groups{};
            int num_groups = 0;

            for (uint8_t idx = 0; idx < e->occ_count; ++idx) {
                const int64_t op = e->occ_pos[idx];
                if (op < 0 || op >= end_pos_) continue;
                if (op - n < min_valid) continue;
                const int raw_avail = static_cast<int>(end_pos_ - op);
                if (raw_avail <= 0) continue;
                const int len = std::min(eff_k, raw_avail);
                std::array<int32_t, kMgLookupMaxCandidate> cur{};
                for (int j = 0; j < len; ++j) {
                    cur[static_cast<size_t>(j)] = ring_[static_cast<size_t>((op + j) % ring_cap_)];
                }
                // Merge ONLY when effective candidate lengths and every token match identically.
                // Never merge a truncated tail with a longer continuation.
                int matched_g = -1;
                for (int gi = 0; gi < num_groups; ++gi) {
                    if (groups[static_cast<size_t>(gi)].len != len) continue;
                    bool same = true;
                    for (int j = 0; j < len; ++j) {
                        if (groups[static_cast<size_t>(gi)].toks[static_cast<size_t>(j)] != cur[static_cast<size_t>(j)]) {
                            same = false;
                            break;
                        }
                    }
                    if (same) { matched_g = gi; break; }
                }
                if (matched_g >= 0) {
                    auto& g = groups[static_cast<size_t>(matched_g)];
                    ++g.support;
                    if (op > g.last_seen_pos) {
                        g.last_seen_pos = op;
                        g.cont_pos = op;
                        g.raw_avail = raw_avail;
                    }
                } else if (num_groups < kMgEngramMaxOccs) {
                    auto& g = groups[static_cast<size_t>(num_groups++)];
                    g.cont_pos = op;
                    g.last_seen_pos = op;
                    g.raw_avail = raw_avail;
                    g.len = len;
                    g.support = 1;
                    g.toks = cur;
                    g.sig = mg_hash_cont_tokens(cur.data(), len);
                }
            }
            if (num_groups == 0) continue;

            std::sort(groups.begin(), groups.begin() + num_groups, [](const Group& a, const Group& b) {
                if (a.support != b.support) return a.support > b.support;
                if (a.last_seen_pos != b.last_seen_pos) return a.last_seen_pos > b.last_seen_pos;
                return a.cont_pos > b.cont_pos;
            });

            const int write_n = std::min(eff_out, num_groups);
            for (int i = 0; i < write_n; ++i) {
                const auto& g = groups[static_cast<size_t>(i)];
                MgLookupProposal p;
                p.hit = true;
                p.source = "dynamic_engram";
                p.matched_n = n;
                p.key_start = g.cont_pos - n;
                p.cont_pos = g.cont_pos;
                p.avail = g.raw_avail;
                p.len = g.len;
                p.support = g.support;
                p.last_seen_pos = g.last_seen_pos;
                p.key_trials = e->trials;
                p.key_total_accepted = e->total_accepted;
                p.key_full_rejects = e->full_rejects;
                p.cooldown_active = cooled;
                p.origin = classify_mg_match_origin(g.cont_pos - n, g.cont_pos + g.len, prompt_len_);
                p.tokens = g.toks;
                for (int si = 0; si < kMgEngramMaxConts; ++si) {
                    const auto& cs = e->cont_stats[si];
                    if (cs.len == g.len && cs.sig == g.sig && cs.trials > 0) {
                        p.trials = cs.trials;
                        p.total_accepted = cs.total_accepted;
                        p.full_rejects = cs.full_rejects;
                        break;
                    }
                }
                out_proposals[i] = p;
            }
            return write_n;
        }
        return 0;
    }

    // Record acceptance outcome ONLY for an actually executed dynamic_engram proposal.
    // Call after committing accepted tokens so post_commit_end_pos reflects the new history end.
    void record_outcome(const MgLookupProposal& executed_prop, int accepted_len, int64_t post_commit_end_pos) {
        if (!initialized() || !executed_prop.hit || executed_prop.matched_n <= 0) return;
        const int n = executed_prop.matched_n;
        const int64_t min_valid = std::max<int64_t>(0, end_pos_ - static_cast<int64_t>(ring_cap_));
        if (executed_prop.key_start < min_valid || executed_prop.key_start + n > end_pos_) return;
        const uint64_t kh = hash_ring_range(executed_prop.key_start, n);
        Entry* e = find_entry_mutable(kh, executed_prop.key_start, n, min_valid);
        if (!e) return;

        const int acc = std::max(0, accepted_len);
        ++e->trials;
        e->total_accepted += acc;
        if (acc == 0) {
            ++e->full_rejects;
            ++e->consecutive_full_rejects;
            if (e->consecutive_full_rejects >= cfg_.cooldown_strikes) {
                e->cooldown_until_pos = post_commit_end_pos + static_cast<int64_t>(cfg_.cooldown_tokens);
                e->consecutive_full_rejects = 0;
            }
        } else {
            e->consecutive_full_rejects = 0;
        }

        const uint64_t csig = mg_hash_cont_tokens(executed_prop.tokens.data(), executed_prop.len);
        int found = -1;
        int empty_slot = -1;
        for (int si = 0; si < kMgEngramMaxConts; ++si) {
            if (e->cont_stats[si].trials > 0 &&
                e->cont_stats[si].len == executed_prop.len &&
                e->cont_stats[si].sig == csig) {
                found = si;
                break;
            }
            if (empty_slot < 0 && e->cont_stats[si].trials == 0) empty_slot = si;
        }
        int target = found;
        if (target < 0) {
            if (empty_slot >= 0) {
                target = empty_slot;
            } else {
                target = e->cont_stat_head % kMgEngramMaxConts;
                e->cont_stat_head = static_cast<uint8_t>((e->cont_stat_head + 1) % kMgEngramMaxConts);
            }
            e->cont_stats[target] = ContStat{csig, static_cast<int32_t>(executed_prop.len), 0, 0, 0};
        }
        ++e->cont_stats[target].trials;
        e->cont_stats[target].total_accepted += acc;
        if (acc == 0) ++e->cont_stats[target].full_rejects;
    }

    int32_t token_at(int64_t abs_pos) const {
        return ring_[static_cast<size_t>(abs_pos % ring_cap_)];
    }

private:
    uint64_t hash_ring_range(int64_t start, int n) const {
        if (cfg_.hash_override) {
            std::array<int32_t, 64> tmp{};
            if (n <= static_cast<int>(tmp.size())) {
                for (int i = 0; i < n; ++i) tmp[static_cast<size_t>(i)] = ring_[static_cast<size_t>((start + i) % ring_cap_)];
                return cfg_.hash_override(tmp.data(), n);
            }
        }
        uint64_t h = mg_hash_key_init(n);
        for (int i = 0; i < n; ++i) {
            h = mg_hash_key_step(h, ring_[static_cast<size_t>((start + i) % ring_cap_)]);
        }
        return h;
    }

    uint64_t hash_query_key(int64_t prefix_start, int n, int32_t anchor_tok) const {
        if (cfg_.hash_override) {
            std::array<int32_t, 64> tmp{};
            if (n <= static_cast<int>(tmp.size())) {
                for (int i = 0; i < n - 1; ++i) {
                    tmp[static_cast<size_t>(i)] = ring_[static_cast<size_t>((prefix_start + i) % ring_cap_)];
                }
                tmp[static_cast<size_t>(n - 1)] = anchor_tok;
                return cfg_.hash_override(tmp.data(), n);
            }
        }
        uint64_t h = mg_hash_key_init(n);
        for (int i = 0; i < n - 1; ++i) {
            h = mg_hash_key_step(h, ring_[static_cast<size_t>((prefix_start + i) % ring_cap_)]);
        }
        h = mg_hash_key_step(h, anchor_tok);
        return h;
    }

    bool entry_matches_ring_key(const Entry& e, uint64_t kh, int64_t key_start, int n, int64_t min_valid) const {
        if (!e.occupied || e.generation != generation_) return false;
        if (e.key_hash != kh || e.key_len != n) return false;
        if (e.key_end_pos < n || e.key_end_pos - n < min_valid) return false;
        const int64_t ek_start = e.key_end_pos - n;
        for (int i = 0; i < n; ++i) {
            if (ring_[static_cast<size_t>((ek_start + i) % ring_cap_)] !=
                ring_[static_cast<size_t>((key_start + i) % ring_cap_)]) {
                return false;
            }
        }
        return true;
    }

    bool entry_matches_query_key(const Entry& e, uint64_t kh, int64_t prefix_start, int n,
                                 int32_t anchor_tok, int64_t min_valid) const {
        if (!e.occupied || e.generation != generation_) return false;
        if (e.key_hash != kh || e.key_len != n) return false;
        if (e.key_end_pos < n || e.key_end_pos - n < min_valid) return false;
        const int64_t ek_start = e.key_end_pos - n;
        for (int i = 0; i < n - 1; ++i) {
            if (ring_[static_cast<size_t>((ek_start + i) % ring_cap_)] !=
                ring_[static_cast<size_t>((prefix_start + i) % ring_cap_)]) {
                return false;
            }
        }
        return ring_[static_cast<size_t>((ek_start + n - 1) % ring_cap_)] == anchor_tok;
    }

    const Entry* find_entry(uint64_t kh, int64_t prefix_start, int n, int32_t anchor_tok, int64_t min_valid) const {
        const size_t base = static_cast<size_t>(kh & bucket_mask_) * kBucketWays;
        for (size_t w = 0; w < kBucketWays; ++w) {
            const Entry& e = entries_[base + w];
            if (entry_matches_query_key(e, kh, prefix_start, n, anchor_tok, min_valid)) return &e;
        }
        return nullptr;
    }

    Entry* find_entry_mutable(uint64_t kh, int64_t key_start, int n, int64_t min_valid) {
        const size_t base = static_cast<size_t>(kh & bucket_mask_) * kBucketWays;
        for (size_t w = 0; w < kBucketWays; ++w) {
            Entry& e = entries_[base + w];
            if (entry_matches_ring_key(e, kh, key_start, n, min_valid)) return &e;
        }
        return nullptr;
    }

    void insert_occurrence(uint64_t kh, int64_t key_start, int n, int64_t cont_pos) {
        const int64_t min_valid = std::max<int64_t>(0, (cont_pos + 1) - static_cast<int64_t>(ring_cap_));
        const size_t base = static_cast<size_t>(kh & bucket_mask_) * kBucketWays;
        Entry* empty_or_stale = nullptr;
        Entry* victim = &entries_[base];
        for (size_t w = 0; w < kBucketWays; ++w) {
            Entry& e = entries_[base + w];
            if (entry_matches_ring_key(e, kh, key_start, n, min_valid)) {
                // Deduplicate occ_cont_pos.
                for (uint8_t idx = 0; idx < e.occ_count; ++idx) {
                    if (e.occ_pos[idx] == cont_pos) return;
                }
                const uint8_t cap = static_cast<uint8_t>(cfg_.max_occs_per_key);
                if (e.occ_count < cap) {
                    e.occ_pos[e.occ_count++] = cont_pos;
                } else {
                    e.occ_pos[e.occ_head] = cont_pos;
                    e.occ_head = static_cast<uint8_t>((e.occ_head + 1) % cap);
                }
                e.key_end_pos = cont_pos;
                e.last_seen_pos = cont_pos;
                return;
            }
            const bool is_live = e.occupied && e.generation == generation_ &&
                                 e.key_end_pos >= e.key_len && (e.key_end_pos - e.key_len) >= min_valid;
            if (!is_live && !empty_or_stale) {
                empty_or_stale = &e;
            }
            if (victim->occupied && victim->generation == generation_) {
                if (e.last_seen_pos < victim->last_seen_pos ||
                    (e.last_seen_pos == victim->last_seen_pos && e.occ_count < victim->occ_count)) {
                    victim = &e;
                }
            }
        }
        Entry* slot = empty_or_stale ? empty_or_stale : victim;
        if (!empty_or_stale && slot->occupied && slot->generation == generation_) {
            ++evictions_;
        }
        *slot = Entry{};
        slot->key_hash = kh;
        slot->generation = generation_;
        slot->key_end_pos = cont_pos;
        slot->last_seen_pos = cont_pos;
        slot->key_len = static_cast<int16_t>(n);
        slot->occ_pos[0] = cont_pos;
        slot->occ_count = 1;
        slot->occ_head = 0;
        slot->occupied = 1;
    }

    MgDynamicEngramConfig cfg_;
    std::array<int, kMgEngramMaxOrders> orders_desc_{};
    int num_orders_ = 0;
    std::vector<int32_t> ring_;
    std::vector<Entry> entries_;
    int ring_cap_ = 0;
    size_t bucket_count_ = 0;
    size_t bucket_mask_ = 0;
    uint64_t generation_ = 1;
    int64_t end_pos_ = 0;
    int64_t prompt_len_ = 0;
    uint64_t evictions_ = 0;
};

} // namespace ink
