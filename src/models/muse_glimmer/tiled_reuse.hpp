#pragma once
#include "models/muse_glimmer/config.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace ink {

// Large INT4 prefill uses complete 128-row BF16 MPP tiles and a separate
// trailing panel. Below 385 rows the projection dispatch changes. DevQ64
// groups four tokens per query tile at 32 query heads and two KV heads.
inline constexpr int kMgReuseChunk = 2048;
inline constexpr int kMgReuseTile = 128;
inline constexpr int kMgReuseMinRows = 385;
// The partial-final scope selects the original large prefill plan, but target
// and DF2 projections can still select small-row kernels through 16 rows.
inline constexpr int kMgReuseMinPartialRows = 17;

struct MgTiledReuseRoute {
    MgOptProfile profile = MgOptProfile::Legacy;
    bool m3_ultra = false;
    bool metal4 = false;
    bool target_int4 = false;
    bool adaptive_bf16 = false;
    bool stock_prefill = false;
    bool unsplit_devq64 = false;
    bool has_df2 = false;
    bool df2_same_tiles = false;
};

inline bool mg_tiled_attention(const MgAttnPlan& plan) {
    return plan.kernel == MgAttnKernel::GqaDevq64 && plan.splits_actual == 1 &&
           plan.splits_requested == 1 && !plan.uses_reduce;
}

// NVFP4 uses only the native adaptive route on complete 128-row tiles.
// Both calls are full-sized and have the same final or KV-only semantics.
inline constexpr int kMgNvfp4ReuseMinRows = 4 * kMgReuseTile;
inline int mg_nvfp4_tiled_hit(int candidate, int aligned, int previous_prompt, int prompt) {
    if (aligned < 0 || aligned % kMgReuseChunk || candidate <= aligned ||
        candidate >= previous_prompt || candidate >= prompt) return aligned;
    const int before = previous_prompt - aligned;
    const int after = prompt - aligned;
    if (before < kMgReuseChunk || after < kMgReuseChunk ||
        (before == kMgReuseChunk) != (after == kMgReuseChunk)) return aligned;
    const int skip = std::min(candidate - aligned, kMgReuseChunk - kMgNvfp4ReuseMinRows);
    return aligned + (skip / kMgReuseTile) * kMgReuseTile;
}

inline bool mg_tiled_reuse_supported(const MuseGlimmerConfig& cfg, const MgTiledReuseRoute& r,
                                      int chunk, int slots, int snapshots) {
    return chunk == kMgReuseChunk && slots == 1 && snapshots == 0 &&
           r.profile == MgOptProfile::M3Ultra && r.m3_ultra && r.metal4 &&
           r.target_int4 && r.adaptive_bf16 && r.stock_prefill && r.unsplit_devq64 &&
           (!r.has_df2 || r.df2_same_tiles) &&
           cfg.num_hidden_layers == 52 && cfg.hidden_size == 6656 && cfg.intermediate_size == 19968 &&
           cfg.num_attention_heads == 32 && cfg.num_key_value_heads == 2 && cfg.head_dim == 128 &&
           cfg.sliding_window == kMgReuseChunk && cfg.sliding_window_size == kMgReuseChunk;
}

struct MgTiledOptions {
    bool short_tiles = false;
    bool append_tiles = false;
    bool partial_tiles = false;
    bool fine_append = false;
    bool direct32_append = false;
    bool direct64_append = false;
    int first_append = 0;

    int minimum_rows(int base, int rows) const {
        if (!short_tiles) return kMgReuseMinRows;
        if (rows == kMgReuseChunk) return kMgReuseTile;
        return partial_tiles && base >= kMgReuseChunk && base % kMgReuseChunk == 0 &&
               rows >= kMgReuseMinRows + kMgReuseTile && rows < kMgReuseChunk
            ? kMgReuseMinPartialRows : kMgReuseMinRows;
    }
};

// A completed first prompt and its strict extension both use legacy
// prefill below 2048. The shader groups 32 queries. A 128-row boundary
// also preserves the cold adaptive projection panel origin and width.
inline int mg_first_append_hit(int base, int previous, int prompt, int alignment) {
    if (base != 0 || (alignment != 128 && alignment != 32) ||
        previous < kMgReuseMinRows || prompt <= previous || prompt >= kMgReuseChunk ||
        prompt - previous < 33 || prompt - previous > 128) return 0;
    return previous - previous % alignment;
}

inline bool mg_first_append_resume(int base, int previous, int hit, int pos, int rows,
                                   int prompt, int alignment) {
    return hit > 0 && pos == hit && prompt > pos && rows == prompt - pos &&
           mg_first_append_hit(base, previous, prompt, alignment) == pos;
}

inline bool mg_first_append_attention(const MgAttnPlan& plan, uint32_t rows) {
    return rows >= kMgReuseMinRows && rows < kMgReuseChunk &&
           plan.kernel == MgAttnKernel::LegacyPrefill && plan.eff_kv == rows &&
           plan.n_kv_tiles == (rows + 63u) / 64u && plan.fallback_reason == MgAttnFallback::BelowKvThreshold &&
           plan.splits_requested == 1 && plan.splits_actual == 1 && !plan.uses_reduce;
}

// Each direct INT4 mode requires both cold calls in the same projection
// and attention band. Exclude the 65..128 band where scratch clamps the
// number of splits differently for different cold lengths.
struct MgDirectAppendPlan {
    int hit = 0;
    int panel = 0;
};

inline MgDirectAppendPlan mg_direct_append_plan(int base, int previous, int prompt,
                                                bool allow32, bool allow64) {
    if (base < kMgReuseChunk || base % kMgReuseChunk || previous <= base ||
        prompt <= previous || prompt - base >= kMgReuseMinRows || prompt - previous < 8)
        return {};
    const int old = previous - base, end = prompt - base;
    if (allow32 && old >= 129 && end <= 256) {
        // Down and DF2 FC can split K at physical M <= 64.
        const int skip = std::min(old, end - 65) / 32 * 32;
        if (skip > 0 && end - skip <= 128) return {base + skip, 32};
    }
    if (allow64 && old >= 257) {
        const int skip = old / 64 * 64;
        if (end - skip >= 33 && end - skip <= 128) return {base + skip, 64};
    }
    return {};
}

inline int mg_direct_append_resume(int base, int previous, int hit, int pos, int rows, int prompt,
                                   bool allow32, bool allow64) {
    if (base < kMgReuseChunk || hit <= base || pos != hit || prompt <= pos || rows != prompt - pos)
        return 0;
    const auto plan = mg_direct_append_plan(base, previous, prompt, allow32, allow64);
    return plan.hit == hit ? plan.panel : 0;
}

inline bool mg_direct_append_attention(const MgAttnPlan& plan, int panel) {
    const uint32_t splits = panel == 32 ? 4u : 1u;
    return (panel == 32 || panel == 64) && plan.kernel == MgAttnKernel::GqaDevq64 &&
           plan.splits_requested == splits && plan.splits_actual == splits &&
           plan.uses_reduce == (splits > 1) && plan.fallback_reason == MgAttnFallback::None;
}

// Only the final block of two equally long completed prompts. The actual
// nonfinal endpoint is checked before the scheduler truncates the slot.
// Keep a single SG8 64-row panel and complete four-query DevQ64 groups.
inline int mg_fine_edit_hit(int base, int previous, int lcp, int end) {
    if (end < 2 * kMgReuseChunk || end % kMgReuseChunk || previous != end ||
        base != end - kMgReuseChunk || lcp < end - 64 || lcp >= end) return 0;
    return std::min(lcp, end - 33) / 8 * 8;
}

// The matching helper stops at the penultimate token even for an exact
// repeat. Require a real mismatch and a complete retained prompt.
inline int mg_fine_edit_candidate(int base, int previous, int raw,
                                  const std::vector<int64_t>& old, const std::vector<int64_t>& keys) {
    if (previous <= 0 || size_t(previous) != keys.size() || old.size() < keys.size()) return 0;
    const int hit = mg_fine_edit_hit(base, previous, raw, previous);
    return hit && old[raw] != keys[raw] ? hit : 0;
}

inline bool mg_fine_edit_resume(int base, int previous, int lcp, int hit, int pos, int rows, int end) {
    return hit > 0 && pos == hit && mg_fine_edit_hit(base, previous, lcp, end) == hit &&
           rows == end - pos;
}

// A strict append can reuse a prefix of the final BF16 panel. Its
// eight-row alignment also preserves the four-query DevQ64 groups.
// Both complete calls must select adaptive prefill. The new suffix
// must use the validated single SG8 panel (64 or 128 rows).
inline int mg_fine_append_hit(int base, int previous, int prompt) {
    if (base < kMgReuseChunk || base % kMgReuseChunk || previous <= base ||
        prompt <= previous || prompt - base >= kMgReuseChunk ||
        previous - base < kMgReuseMinRows || prompt - previous < 8) return 0;
    const int pos = previous - previous % 8;
    const int rows = prompt - pos;
    return rows >= 33 && rows <= 128 ? pos : 0;
}

inline bool mg_fine_append_resume(int base, int previous, int hit, int pos, int rows, int prompt) {
    return base >= kMgReuseChunk && pos > base && pos == hit && prompt > pos && rows == prompt - pos &&
           mg_fine_append_hit(base, previous, prompt) == hit;
}

// A strict conversation append can keep complete original 128-row panels
// from a completed final call. Never enter generated rows, the old tail
// panel, or the short-attention region of the first partial chunk.
inline int mg_append_prefill_hit(int aligned, int before, int after, MgTiledOptions options) {
    if (before < 4 * kMgReuseTile || before > kMgReuseChunk || after <= before ||
        (aligned == 0 && before < kMgReuseChunk)) return aligned;
    if (before == kMgReuseChunk) return aligned + before;
    const int rows = std::min(after, kMgReuseChunk);
    const int skip = std::min(before, rows - options.minimum_rows(aligned, rows));
    return aligned + skip / kMgReuseTile * kMgReuseTile;
}

// The ordinary tiled path requires identical original call boundaries.
// Appends additionally require a proven full prompt match and explicit opt-in.
inline int mg_tiled_prefill_hit(int candidate, int aligned, int previous_prompt, int prompt,
                                MgTiledOptions options = {}) {
    if (aligned < 0 || aligned % kMgReuseChunk || candidate <= aligned ||
        previous_prompt <= aligned || prompt <= aligned) return aligned;
    const int before = previous_prompt - aligned;
    const int after = prompt - aligned;
    if (options.append_tiles && candidate >= previous_prompt && after > before) {
        if (options.first_append && options.short_tiles && options.partial_tiles) {
            const int first = mg_first_append_hit(aligned, previous_prompt, prompt, options.first_append);
            if (first) return first;
        }
        if ((options.direct32_append || options.direct64_append) && options.short_tiles && options.partial_tiles) {
            const auto plan = mg_direct_append_plan(aligned, previous_prompt, prompt,
                                                    options.direct32_append, options.direct64_append);
            if (plan.hit) return plan.hit;
        }
        if (options.fine_append && options.short_tiles && options.partial_tiles) {
            const int fine = mg_fine_append_hit(aligned, previous_prompt, prompt);
            if (fine) return fine;
        }
        return mg_append_prefill_hit(aligned, before, after, options);
    }
    if ((before <= kMgReuseChunk || after <= kMgReuseChunk) && before != after) return aligned;
    const int rows = std::min(kMgReuseChunk, after);
    // Short first prompts may use legacy attention even above the MPP threshold.
    if (aligned + rows < kMgReuseChunk || rows < kMgReuseMinRows + kMgReuseTile) return aligned;
    const int floor = options.minimum_rows(aligned, rows);
    const int skip = std::min(candidate - aligned, rows - floor);
    return aligned + (skip / kMgReuseTile) * kMgReuseTile;
}

// A shorter replay can require old DF2 rows that the full aligned replay
// could rebuild. Recheck both watermarks before falling back to that replay.
template<typename Retained>
inline int mg_checked_prefill_hit(int proposed, bool tiled, Retained retained,
                                  int preceding_chunk_end = 0) {
    if (retained(proposed)) return proposed;
    if (tiled && proposed % kMgReuseChunk) {
        const int base = proposed - proposed % kMgReuseChunk;
        if (retained(base)) return base;
    } else if (tiled && preceding_chunk_end > 0 && proposed > preceding_chunk_end &&
               proposed - preceding_chunk_end == kMgReuseChunk && retained(preceding_chunk_end)) {
        // A whole final call may have been promoted. If the shorter suffix
        // needs DF2 rows we no longer have, retry the unpromoted boundary.
        return preceding_chunk_end;
    }
    return 0;
}

// Rejoin the cold partition at the very next boundary. Later calls must keep
// their original starts and sizes, including a one-row or other short tail.
inline int mg_tiled_prefill_limit(int pos) {
    return kMgReuseChunk - pos % kMgReuseChunk;
}

inline bool mg_short_tile_resume(int base, int hit, int pos, int rows, int prompt) {
    return base >= 0 && base % kMgReuseChunk == 0 && hit == pos && pos > base &&
           rows > 0 && rows < kMgReuseMinRows && rows % kMgReuseTile == 0 &&
           pos - base == kMgReuseChunk - rows && prompt >= pos && prompt - pos >= rows;
}

inline bool mg_short_final_resume(int base, int hit, int pos, int rows, int prompt) {
    return base >= kMgReuseChunk && base % kMgReuseChunk == 0 &&
           hit == pos && pos > base && pos % kMgReuseTile == 0 &&
           rows >= kMgReuseMinPartialRows && rows < kMgReuseMinRows &&
           prompt > pos && prompt - pos == rows &&
           prompt - base >= kMgReuseMinRows + kMgReuseTile && prompt - base < kMgReuseChunk;
}

// Only shorten a published partial final call at the same positive base.
// The capped key match cannot enter generated tokens because end < previous.
// Preserve whole adaptive panels and enough rows for the short-final scope.
inline constexpr int mg_branch_tile_hit(int base, int previous, int end, int matched, int capacity) {
    if (base < kMgReuseChunk || base % kMgReuseChunk || end <= base || end >= previous ||
        previous > capacity || previous - base >= kMgReuseChunk ||
        end - base < kMgReuseMinRows + kMgReuseTile || matched <= base || matched >= end)
        return 0;
    const int hit = std::min(matched, end - kMgReuseMinPartialRows) / kMgReuseTile * kMgReuseTile;
    return hit > base && end - hit < kMgReuseMinRows ? hit : 0;
}

inline bool mg_tiled_complete_step(int base, int hit, int pos, int rows, int prompt,
                                   MgTiledOptions options = {}) {
    if (base < 0 || base % kMgReuseChunk || pos < base || pos >= prompt ||
        pos - base >= kMgReuseChunk || pos % kMgReuseTile) return false;
    if (pos != base && (pos != hit || rows < kMgReuseMinRows))
        return options.short_tiles && (mg_short_tile_resume(base, hit, pos, rows, prompt) ||
               (options.partial_tiles && mg_short_final_resume(base, hit, pos, rows, prompt)));
    return rows == std::min(prompt - pos, mg_tiled_prefill_limit(pos));
}

} // namespace ink
