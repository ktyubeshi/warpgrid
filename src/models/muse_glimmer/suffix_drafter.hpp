#pragma once
// Portions adapted from Niko1221/Strata v0.2.38
// engine/src/glimmer/glimmer_suffix.hpp
// Upstream commit 91eb3c22e7e3986030e2304a5d6c77d7672c3494
// Upstream file SHA-256: 025ed28905873f3b50258f6fbe112098c20e05799af5be2ec44378b48caa974c
// Copyright (c) 2026 Niko1221 and the Strata contributors
// MIT License. See LICENSES/Strata-MIT.txt.
// Wave 14 adds policy-filtered prompt lookup for Cost/Adaptive.
// Modified for WarpGrid: anchor-before-history adapter, bounded key-bucket cap
// and eviction counters, snapshot/restore, optional hash-override hook for
// collision tests, and route telemetry. Upstream exp_race_* helpers are omitted.

#include "models/muse_glimmer/edit_prompt.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>

namespace ink {

struct MgSuffixConfig {
    bool upstream_compat = true;     // true => exact Strata v0.2.38 scan/score/cooldown rules
    size_t max_keys_per_table = 0;   // 0 => unbounded (upstream_compat); >0 => bounded LRU-ish FIFO eviction
    int max_width = 64;              // target verify width cap in {3, 4, 8, 16, 32, 64}
    int max_occ_4gram = 16;          // Strata kMaxOcc = 16
    int max_occ_3gram = 12;          // Strata Table B 3-gram cap = 12
    uint64_t (*hash4_override)(int32_t, int32_t, int32_t, int32_t) = nullptr;
    uint64_t (*hash3_override)(int32_t, int32_t, int32_t) = nullptr;
    bool index_ngrams = true;       // Edit scans raw history and needs no hash tables.
};

struct MgSuffixSnapshot {
    std::vector<int32_t> hist;
    int gen_start = 0;
    int cursor_pos = -1;
    bool cursor_locked = false;
    int miss_cooldown = 0;
    uint64_t history_epoch = 0;
};

// Pure read-only suffix lookup result following WarpGrid convention:
//   `draft_tokens` contains ONLY continuation tokens `d` (excluding current anchor `a`).
//   Verify input is `[a] + d`, width `W = 1 + len(d)`, `k = W - 1`.
struct MgSuffixProposal {
    bool hit = false;
    std::vector<int32_t> draft_tokens;
    int matched_n = 0;          // exact suffix length, possibly only the anchor on Edit
    int cont_len = 0;           // total unpadded continuation tokens available in history
    int cont_pos = -1;          // history index of draft_tokens[0]
    int key_start = -1;         // cont_pos - matched_n
    int tentative_cursor = -1;  // anchor index in history, or -1 to force a fresh lookup
    int recommended_w = 0;      // proposed verify width, including the anchor
    int support = 1;            // matching occurrence count scanned (1+)
    bool from_cursor = false;   // served from O(1) locked continuation cursor
    bool from_gen = false;      // matched in Table B (generated output)
    uint64_t history_epoch = 0;

    bool has_draft() const noexcept { return hit && !draft_tokens.empty(); }
    bool can_wide32() const noexcept {
        return (matched_n >= 4 && static_cast<int>(draft_tokens.size()) >= 20) ||
               ((from_cursor || matched_n >= 5) && static_cast<int>(draft_tokens.size()) >= 14);
    }
    bool can_wide64() const noexcept {
        return (matched_n >= 4 && static_cast<int>(draft_tokens.size()) >= 40) ||
               ((from_cursor || matched_n >= 5) && static_cast<int>(draft_tokens.size()) >= 28);
    }
};

// Standalone dual-table suffix drafter adapted from Strata v0.2.38.
// Zero Metal or spec_lookup.hpp dependencies.
class MgSuffixDrafter {
public:
    static constexpr int kMinMatch = 4;
    static constexpr int kMaxOcc = 16;
    static constexpr int kMaxOcc3 = 12;
    static constexpr int kMaxWidth = 64;
    static constexpr int kMaxDraft = kMaxWidth - 1;

    MgSuffixDrafter() = default;
    explicit MgSuffixDrafter(const MgSuffixConfig& cfg) : cfg_(cfg) {}

    void configure(const MgSuffixConfig& cfg) {
        cfg_ = cfg;
        cfg_.max_width = std::clamp(cfg_.max_width, 2, kMaxWidth);
        cfg_.max_occ_4gram = std::max(1, cfg_.max_occ_4gram);
        cfg_.max_occ_3gram = std::max(1, cfg_.max_occ_3gram);
    }
    const MgSuffixConfig& config() const noexcept { return cfg_; }

    // Strata convention: prompt tokens populate Table A.
    void reset(const std::vector<int32_t>& prompt) {
        hist_.clear();
        hist_.reserve(prompt.size() + 2048);
        prompt_index4_.clear();
        gen_index4_.clear();
        gen_index3_.clear();
        prompt_order4_.clear();
        gen_order4_.clear();
        gen_order3_.clear();
        gen_start_ = static_cast<int>(prompt.size());
        cursor_pos_ = -1;
        cursor_locked_ = false;
        miss_cooldown_ = 0;
        evictions_ = 0;
        ++history_epoch_;
        for (int32_t t : prompt) push_one(t, /*is_gen=*/false);
    }

    // Strata convention: prompt tokens (Table A) + first generated token (Table B).
    void reset(const std::vector<int32_t>& prompt, int32_t first_tok) {
        reset(prompt);
        push_one(first_tok, /*is_gen=*/true);
    }

    void reset_cursor() noexcept {
        cursor_pos_ = -1;
        cursor_locked_ = false;
    }

    void note_suffix_outcome(int accepted) noexcept {
        miss_cooldown_ = (accepted >= 1) ? 0 : 2;
    }

    void tick_dflash_round() noexcept {
        if (miss_cooldown_ > 0) --miss_cooldown_;
    }

    size_t history_size() const noexcept { return hist_.size(); }
    int gen_start() const noexcept { return gen_start_; }
    int cursor_pos() const noexcept { return cursor_pos_; }
    bool cursor_locked() const noexcept { return cursor_locked_; }
    int miss_cooldown() const noexcept { return miss_cooldown_; }
    uint64_t history_epoch() const noexcept { return history_epoch_; }
    uint64_t evictions() const noexcept { return evictions_; }
    size_t approx_index_bytes() const noexcept {
        size_t bytes = hist_.capacity() * sizeof(int32_t);
        auto map_bytes = [](const auto& m) {
            size_t b = 0;
            for (const auto& kv : m) b += 64 + kv.second.capacity() * sizeof(int);
            return b;
        };
        bytes += map_bytes(prompt_index4_) + map_bytes(gen_index4_) + map_bytes(gen_index3_);
        return bytes;
    }

    MgSuffixSnapshot snapshot() const {
        return MgSuffixSnapshot{hist_, gen_start_, cursor_pos_, cursor_locked_, miss_cooldown_, history_epoch_};
    }

    void restore_snapshot(const MgSuffixSnapshot& snap) {
        hist_.clear();
        prompt_index4_.clear();
        gen_index4_.clear();
        gen_index3_.clear();
        prompt_order4_.clear();
        gen_order4_.clear();
        gen_order3_.clear();
        gen_start_ = std::clamp(snap.gen_start, 0, static_cast<int>(snap.hist.size()));
        evictions_ = 0;
        for (size_t i = 0; i < snap.hist.size(); ++i) {
            push_one(snap.hist[i], static_cast<int>(i) >= gen_start_);
        }
        cursor_pos_ = snap.cursor_pos;
        cursor_locked_ = snap.cursor_locked &&
                         cursor_pos_ >= 0 &&
                         cursor_pos_ < static_cast<int>(hist_.size()) - 1;
        miss_cooldown_ = snap.miss_cooldown;
        history_epoch_ = snap.history_epoch + 1;
    }

    static int adaptive_width(int avail_total, int max_width) noexcept {
        const int lim = std::min(std::min(avail_total, max_width), kMaxWidth);
        if (lim >= 64) return 64;
        if (lim >= 32) return 32;
        if (lim >= 16) return 16;
        if (lim >= 8)  return 8;
        if (lim >= 4)  return 4;
        if (lim >= 2)  return 2;
        if (lim >= 1)  return 1;
        return 0;
    }

    // Read-only peek using hist_.back() as anchor (Strata convention).
    MgSuffixProposal peek(int max_width = kMaxWidth) const {
        MgSuffixProposal res;
        res.history_epoch = history_epoch_;
        const int eff_max_w = std::min(max_width, cfg_.max_width);
        const int n = static_cast<int>(hist_.size());
        if (n <= 0 || eff_max_w < 2) return res;

        int best_end = -1, best_len = 0, best_cont = 0;
        bool from_cur = false, from_gen = false;
        if (!find_best_match(hist_.data(), n, /*virtual_anchor=*/false, 0, eff_max_w,
                             best_end, best_len, best_cont, from_cur, from_gen)) {
            return res;
        }
        return build_result(best_end, best_len, best_cont, from_cur, from_gen, n, false, 0, eff_max_w);
    }

    // Read-only peek verifying caller anchor equals hist_.back() (Strata convention).
    MgSuffixProposal peek(int32_t anchor_tok, int max_width) const {
        if (hist_.empty() || hist_.back() != anchor_tok) return MgSuffixProposal{};
        return peek(max_width);
    }

    // WarpGrid adapter peek: `hist_` stores tokens STRICTLY BEFORE `anchor_tok`,
    // matching WarpGrid's causal history `H`. Never mutates state.
    MgSuffixProposal peek_before_anchor(int32_t anchor_tok, int max_width = kMaxWidth) const {
        MgSuffixProposal res;
        res.history_epoch = history_epoch_;
        const int eff_max_w = std::min(max_width, cfg_.max_width);
        const int hlen = static_cast<int>(hist_.size());
        if (hlen < 3 || eff_max_w < 2) return res;

        int best_end = -1, best_len = 0, best_cont = 0;
        bool from_cur = false, from_gen = false;
        if (!find_best_match(hist_.data(), hlen + 1, /*virtual_anchor=*/true, anchor_tok, eff_max_w,
                             best_end, best_len, best_cont, from_cur, from_gen)) {
            return res;
        }
        return build_result(best_end, best_len, best_cont, from_cur, from_gen, hlen + 1, true, anchor_tok, eff_max_w);
    }

    // Edit always realigns against the original prompt. A previous cursor
    // cannot bypass the edit veto or the tied-continuation checks.
    template<class Stop>
    MgSuffixProposal peek_edit_prompt(int32_t anchor, Stop&& stop) const {
        const std::span<const int32_t> history(hist_);
        const auto hit = mg_edit_prompt(history.first(gen_start_), history.subspan(gen_start_), anchor, stop);
        if (!hit.hit()) return {};
        MgSuffixProposal res;
        res.hit = true;
        res.matched_n = hit.exact_suffix;
        res.cont_pos = hit.next;
        res.key_start = hit.next - hit.exact_suffix;
        res.support = hit.support;
        res.history_epoch = history_epoch_;
        res.draft_tokens.assign(hit.drafts.begin(), hit.drafts.end());
        res.cont_len = 2;
        res.recommended_w = 3;
        return res;
    }

    // Cost/Adaptive cannot use generated candidates. Filter each occurrence
    // before ranking, including a locked cursor. Keep Strata lookup unchanged.
    template<class Stop>
    MgSuffixProposal peek_prompt(int32_t anchor, int cap, int min_draft, Stop&& stop) const {
        const int n = static_cast<int>(hist_.size());
        if (n < 3 || cap < min_draft) return {};
        int best = -1, length = 0, count = 0;
        auto consider = [&](int end, bool cursor) {
            if (end < 0 || end >= gen_start_ || hist_[end] != anchor) return false;
            int m = 1;
            while (m < 64 && end >= m && hist_[end - m] == hist_[n - m]) ++m;
            if (!cursor && m < 16) return false;
            const int avail = std::min({gen_start_ - end - 1, cap, kMaxDraft});
            int len = 0;
            while (len < avail) {
                ++len;
                if (stop(hist_[end + len])) break;
            }
            if (len < min_draft) return false;
            if (m > length || (m == length && len > count)) {
                best = end;
                length = m;
                count = len;
            }
            return true;
        };
        const bool locked = cursor_locked_ && consider(cursor_pos_, true);
        if (!locked) {
            const auto key = gram4_key(hist_[n-3], hist_[n-2], hist_[n-1], anchor);
            auto it = prompt_index4_.find(key);
            if (it != prompt_index4_.end())
                for (auto j = it->second.rbegin(); j != it->second.rend(); ++j) consider(*j, false);
        }
        if (best < 0) return {};
        return build_result(best, length, count, locked, false, n+1, true, anchor, cap+1);
    }

    // Commit newly confirmed tokens into Table B (generated output) and update cursor.
    // In Strata convention, `committed_ids` ends at the next anchor.
    // In WarpGrid adapter convention, `committed_ids` is `[anchor] + accepted_drafts`,
    // and cursor verification compares `hist_[next_cursor]` against `next_anchor` when provided.
    void commit(int n_committed, const int32_t* committed_ids, int next_cursor = -1) {
        if (committed_ids && n_committed > 0) {
            for (int i = 0; i < n_committed; ++i) push_one(committed_ids[i], /*is_gen=*/true);
            ++history_epoch_;
        }
        const int n = static_cast<int>(hist_.size());
        if (next_cursor >= 0 && next_cursor < n - 1 && hist_[static_cast<size_t>(next_cursor)] == hist_[static_cast<size_t>(n - 1)]) {
            cursor_pos_ = next_cursor;
            cursor_locked_ = true;
        } else {
            cursor_pos_ = -1;
            cursor_locked_ = false;
        }
    }

    // WarpGrid adapter commit: appends `[anchor] + accepted_drafts` (confirmed KV inputs)
    // WITHOUT duplicating `next_anchor` into `hist_`. Unlocks cursor if `next_cursor`
    // is out of bounds or does not match `next_anchor`.
    void commit_warpgrid(int n_committed, const int32_t* committed_ids,
                         bool has_next_anchor, int32_t next_anchor, int next_cursor = -1) {
        if (committed_ids && n_committed > 0) {
            for (int i = 0; i < n_committed; ++i) push_one(committed_ids[i], /*is_gen=*/true);
            ++history_epoch_;
        }
        const int hlen = static_cast<int>(hist_.size());
        if (has_next_anchor && next_cursor >= 0 && next_cursor < hlen &&
            hist_[static_cast<size_t>(next_cursor)] == next_anchor) {
            cursor_pos_ = next_cursor;
            cursor_locked_ = true;
        } else {
            cursor_pos_ = -1;
            cursor_locked_ = false;
        }
    }

private:
    int32_t tok_at(const int32_t* base, int n, bool virt, int32_t v_anchor, int idx) const noexcept {
        return (virt && idx == n - 1) ? v_anchor : base[idx];
    }

    MgSuffixProposal build_result(int best_end, int best_len, int best_cont,
                                  bool from_cur, bool from_gen, int n_virt, bool virt,
                                  int32_t v_anchor, int eff_max_w) const {
        MgSuffixProposal res;
        const int max_draft = std::min(std::max(0, eff_max_w - 1), kMaxDraft);
        const int dlen = std::min(best_cont, max_draft);
        if (dlen < 1) return res;
        res.hit = true;
        res.matched_n = best_len;
        res.cont_len = best_cont;
        res.cont_pos = best_end + 1;
        res.key_start = best_end - best_len + 1;
        res.tentative_cursor = best_end;
        res.from_cursor = from_cur;
        res.from_gen = from_gen;
        res.history_epoch = history_epoch_;
        res.draft_tokens.resize(static_cast<size_t>(dlen));
        for (int i = 0; i < dlen; ++i) {
            res.draft_tokens[static_cast<size_t>(i)] = tok_at(hist_.data(), n_virt, virt, v_anchor, best_end + 1 + i);
        }
        if (res.can_wide64() && eff_max_w >= 64) res.recommended_w = 64;
        else if (res.can_wide32() && eff_max_w >= 32) res.recommended_w = 32;
        else res.recommended_w = adaptive_width(1 + dlen, eff_max_w);
        return res;
    }

    void scan_occs(const std::vector<int>& occs, const int32_t* base, int n, bool virt, int32_t v_anchor,
                   int min_m, int min_cont, int cap_draft, bool is_gen_table,
                   int& best_end, int& best_len, int& best_cont, int& best_score, bool& best_from_gen) const {
        const int hlen = virt ? (n - 1) : n;
        for (int idx = static_cast<int>(occs.size()) - 1; idx >= 0; --idx) {
            const int end_p = occs[static_cast<size_t>(idx)];
            if (end_p < 0 || end_p >= n - 1 || end_p >= hlen) continue;
            const int avail_cont = (n - 1) - end_p;
            if (avail_cont < min_cont) continue;
            int mlen = 0;
            while (mlen < 64 && end_p - mlen >= 0 && n - 1 - mlen >= 0 &&
                   hist_[static_cast<size_t>(end_p - mlen)] == tok_at(base, n, virt, v_anchor, n - 1 - mlen)) {
                ++mlen;
            }
            if (mlen < min_m) continue;
            const int eff_d = std::min(avail_cont, cap_draft);
            const int score = mlen * 256 + (is_gen_table ? 128 : 0) + eff_d;
            if (score > best_score) {
                best_score = score;
                best_len = mlen;
                best_end = end_p;
                best_cont = avail_cont;
                best_from_gen = is_gen_table;
            }
        }
    }

    bool find_best_match(const int32_t* base, int n, bool virt, int32_t v_anchor, int max_width,
                         int& best_end, int& best_len, int& best_cont,
                         bool& from_cur, bool& from_gen) const {
        if (n < 4 || max_width < 2) return false;
        const int hlen = virt ? (n - 1) : n;
        const int32_t anchor_tok = tok_at(base, n, virt, v_anchor, n - 1);

        // 1) Locked O(1) cursor always bypasses cooldown.
        if (cursor_locked_ && cursor_pos_ >= 0 && cursor_pos_ < hlen && cursor_pos_ < n - 1 &&
            hist_[static_cast<size_t>(cursor_pos_)] == anchor_tok) {
            const int avail_cont = (n - 1) - cursor_pos_;
            if (avail_cont >= 1) {
                int mlen = 0;
                while (mlen < 64 && cursor_pos_ - mlen >= 0 && n - 1 - mlen >= 0 &&
                       hist_[static_cast<size_t>(cursor_pos_ - mlen)] == tok_at(base, n, virt, v_anchor, n - 1 - mlen)) {
                    ++mlen;
                }
                best_end = cursor_pos_;
                best_len = std::max(mlen, kMinMatch);
                best_cont = avail_cont;
                from_cur = true;
                from_gen = (cursor_pos_ >= gen_start_);
                return true;
            }
        }

        const int cap_draft = std::min(std::max(0, max_width - 1), kMaxDraft);
        int local_end = -1, local_len = 0, local_cont = 0, local_score = -1;
        bool local_gen = false;

        // 2) Dual-table 4-gram search: Table B (generated) before Table A (prompt).
        if (n >= kMinMatch + 1) {
            const uint64_t key4 = gram4_key(
                tok_at(base, n, virt, v_anchor, n - 4),
                tok_at(base, n, virt, v_anchor, n - 3),
                tok_at(base, n, virt, v_anchor, n - 2),
                anchor_tok);
            const auto it_g4 = gen_index4_.find(key4);
            if (it_g4 != gen_index4_.end()) {
                scan_occs(it_g4->second, base, n, virt, v_anchor, kMinMatch, kMinMatch, cap_draft, true,
                          local_end, local_len, local_cont, local_score, local_gen);
            }
            const auto it_p4 = prompt_index4_.find(key4);
            if (it_p4 != prompt_index4_.end()) {
                scan_occs(it_p4->second, base, n, virt, v_anchor, kMinMatch, kMinMatch, cap_draft, false,
                          local_end, local_len, local_cont, local_score, local_gen);
            }
        }

        // In WarpGrid adapter mode (virt=true), `hist_` holds `n - 1` tokens strictly before `v_anchor`,
        // so `gen_start_` is already relative to `hist_` and `n - gen_start_` counts generated + anchor.
        if (local_end < 0 && miss_cooldown_ == 0 && (n - gen_start_) >= 8 && n >= 4) {
            const uint64_t key3 = gram3_key(
                tok_at(base, n, virt, v_anchor, n - 3),
                tok_at(base, n, virt, v_anchor, n - 2),
                anchor_tok);
            const auto it_g3 = gen_index3_.find(key3);
            if (it_g3 != gen_index3_.end()) {
                scan_occs(it_g3->second, base, n, virt, v_anchor, 3, 7, cap_draft, true,
                          local_end, local_len, local_cont, local_score, local_gen);
            }
        }

        if (local_end < 0) return false;
        if (miss_cooldown_ > 0 && local_len < 5) return false;

        best_end = local_end;
        best_len = local_len;
        best_cont = local_cont;
        from_cur = false;
        from_gen = local_gen;
        return true;
    }

    uint64_t gram3_key(int32_t a, int32_t b, int32_t c) const noexcept {
        if (cfg_.hash3_override) return cfg_.hash3_override(a, b, c);
        uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b97f4a7c15ULL) ^
                     (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xbf58476d1ce4e5b9ULL);
        h = (h * 0x94d049bb133111ebULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(c));
        return h ^ (h >> 32);
    }

    uint64_t gram4_key(int32_t a, int32_t b, int32_t c, int32_t d) const noexcept {
        if (cfg_.hash4_override) return cfg_.hash4_override(a, b, c, d);
        uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b97f4a7c15ULL) ^
                     (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xbf58476d1ce4e5b9ULL);
        h = (h * 0x94d049bb133111ebULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(c));
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(d));
        return h ^ (h >> 32);
    }

    void insert_key(std::unordered_map<uint64_t, std::vector<int>>& table,
                    std::deque<uint64_t>& order, uint64_t key, int pos, int occ_cap) {
        auto it = table.find(key);
        if (it == table.end()) {
            if (!cfg_.upstream_compat && cfg_.max_keys_per_table > 0 &&
                table.size() >= cfg_.max_keys_per_table && !order.empty()) {
                const uint64_t old_k = order.front();
                order.pop_front();
                table.erase(old_k);
                ++evictions_;
            }
            if (!cfg_.upstream_compat && cfg_.max_keys_per_table > 0) order.push_back(key);
            table[key].push_back(pos);
            return;
        }
        auto& v = it->second;
        if (static_cast<int>(v.size()) >= occ_cap) {
            v.erase(v.begin());
            ++evictions_;
        }
        v.push_back(pos);
    }

    void push_one(int32_t t, bool is_gen) {
        const int pos = static_cast<int>(hist_.size());
        hist_.push_back(t);
        if (!cfg_.index_ngrams) return;
        if (pos >= 3) {
            const uint64_t key4 = gram4_key(hist_[static_cast<size_t>(pos - 3)],
                                            hist_[static_cast<size_t>(pos - 2)],
                                            hist_[static_cast<size_t>(pos - 1)],
                                            hist_[static_cast<size_t>(pos)]);
            if (is_gen) insert_key(gen_index4_, gen_order4_, key4, pos, cfg_.max_occ_4gram);
            else insert_key(prompt_index4_, prompt_order4_, key4, pos, cfg_.max_occ_4gram);
        }
        if (is_gen && pos >= 2 && pos >= gen_start_ + 2) {
            const uint64_t key3 = gram3_key(hist_[static_cast<size_t>(pos - 2)],
                                            hist_[static_cast<size_t>(pos - 1)],
                                            hist_[static_cast<size_t>(pos)]);
            insert_key(gen_index3_, gen_order3_, key3, pos, cfg_.max_occ_3gram);
        }
    }

    MgSuffixConfig cfg_{};
    std::vector<int32_t> hist_;
    std::unordered_map<uint64_t, std::vector<int>> prompt_index4_;
    std::unordered_map<uint64_t, std::vector<int>> gen_index4_;
    std::unordered_map<uint64_t, std::vector<int>> gen_index3_;
    std::deque<uint64_t> prompt_order4_;
    std::deque<uint64_t> gen_order4_;
    std::deque<uint64_t> gen_order3_;
    int gen_start_ = 0;
    int cursor_pos_ = -1;
    bool cursor_locked_ = false;
    int miss_cooldown_ = 0;
    uint64_t history_epoch_ = 0;
    uint64_t evictions_ = 0;
};

} // namespace ink
