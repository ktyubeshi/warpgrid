#pragma once
#include "json.hpp"
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ink {

// All capacities include the anchor. The CLI and assistant settings count
// different things, so keep those units explicit until the final clamp.
inline constexpr int kMgDraftRows = 16;

inline int mg_assistant_block_size(const json::Value& config) {
    if (!config.contains("block_size")) return kMgDraftRows;
    const auto& value = config["block_size"];
    const int rows = value.as_int(-1);
    if (rows < 2 || value.as_double(-1) != rows)
        throw std::runtime_error("DFlash2 block_size must be an integer of at least 2 (including the anchor)");
    return rows;
}

struct MgDraftWidth {
    int selected;              // CLI value, auto selection, or mode default
    int configured;            // candidates, excluding anchor
    const char* limit;
};

inline MgDraftWidth mg_draft_width(int requested, bool df2, bool ngram, bool bench,
                                    int array_rows, int block_rows = kMgDraftRows,
                                    int scratch_rows = kMgDraftRows) {
    if (requested < 0) throw std::invalid_argument("Muse --draft-k must be non-negative");
    if (!df2 && !ngram) return {requested, 0, "disabled"};
    if (array_rows < 2 || scratch_rows < 2 || (df2 && block_rows < 2))
        throw std::invalid_argument("Muse draft capacity must include the anchor and a candidate");
    const int fallback = df2 ? (bench ? kMgDraftRows - 1 : 7) : 5;
    const int k = requested ? requested : fallback;  // preserve zero-as-default
    MgDraftWidth width{k, k, "none"};
    auto cap = [&](int bound, const char* reason) {
        if (bound < width.configured) {
            width.configured = bound;
            width.limit = reason;
        }
    };
    if (!df2) cap(7, "ngram");
    cap(array_rows - 1, "array");
    if (df2) cap(block_rows - 1, "block");
    cap(scratch_rows - 1, "scratch");
    return width;
}

inline int mg_round_candidates(int planned, int remaining, int available_rows) {
    // A single remaining output uses regular decode. No speculative result
    // can be committed after the last generated token or context position.
    if (planned < 1 || remaining < 2 || available_rows < 2) return 0;
    return std::min({planned, remaining - 1, available_rows - 1});
}

struct MgDraftCommit {
    int accepted;  // accepted proposals, including EOS if proposed
    int emitted;   // output count and committed input count
    bool stop;
};

template<class Stop>
inline MgDraftCommit mg_draft_commit(const int32_t* proposals, int accepted,
                                     int32_t next, int remaining, Stop is_stop) {
    if (remaining < 1) return {0, 0, false};
    const int matched = std::min(accepted, remaining);
    for (int i = 0; i < matched; ++i) {
        // EOS is consumed but never fed back as a new anchor.
        if (is_stop(proposals[i])) return {i + 1, i + 1, true};
    }
    return {matched, std::min(matched + 1, remaining), matched < remaining && is_stop(next)};
}

} // namespace ink
