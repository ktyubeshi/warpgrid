#pragma once
#include "prefix_cache.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace ink {

// A marked cache belongs to one worker for its entire lifetime. These keys
// are private to its in-memory radix tree. Never use this representation for
// multimodal cache keys, SSD data, in-place lookup or model input.
inline bool mg_snapshot_reuse_supported(int slots, int snapshots, int chunk, int forward_limit,
                                        bool vision, bool ssd, bool ragged, bool ngram) {
    return slots == 1 && snapshots > 0 && chunk >= kKvBlockSize && chunk % kKvBlockSize == 0 &&
           chunk == forward_limit && !vision && !ssd && !ragged && !ngram;
}

// Extra saves may only land where a full forward already ends. Keep the
// final assistant window before each original checkpoint intact. A new cut
// inside it could turn a partial assistant projection into a full one.
inline void mg_add_snapshot_boundaries(std::vector<int>& cuts, int chunk, int slots, int window) {
    const int budget = std::min(6, slots / 2 - (int)cuts.size());
    if (budget <= 0 || chunk < kKvBlockSize || chunk % kKvBlockSize || window < 0) return;
    auto count = [&](int span) { return std::max(0, span - std::max(window, 1)) / chunk; };
    int total = 0, start = 0;
    for (int end : cuts) {
        if (end <= start || end % kKvBlockSize) return;
        total += count(end - start);
        start = end;
    }
    const int wanted = std::min(total, budget);
    if (!wanted) return;
    // Sample evenly without a temporary vector proportional to the prompt.
    std::array<int, 6> extra{};
    int used = 0, previous = 0;
    start = 0;
    for (int end : cuts) {
        const int available = count(end - start);
        while (used < wanted) {
            const int ordinal = (int)((int64_t)(used + 1) * (total + 1) / (wanted + 1));
            if (ordinal > previous + available) break;
            extra[used++] = start + (ordinal - previous) * chunk;
        }
        previous += available;
        start = end;
    }
    cuts.insert(cuts.end(), extra.begin(), extra.begin() + used);
    std::sort(cuts.begin(), cuts.end());
}

// Context commits always use a suffix of a target forward. Its count
// therefore determines its start position and the auxiliary tap offset.
inline int mg_snapshot_commit_count(int pos, int n, int endpoint, int window) {
    return window > 0 ? n - std::clamp(endpoint - pos - window, 0, n) : 0;
}

// Mark the first two text keys of each non-final call with the target and
// assistant row counts. The lower halves retain every original token bit.
// Exact block comparison enforces the complete call lineage, also when
// publish_prefix would otherwise deduplicate incompatible full-attention KV.
// A checkpoint flag is unnecessary when both sets of calls are identical.
inline bool mg_mark_snapshot_calls(std::vector<int64_t>& keys, const std::vector<int32_t>& ids,
                                    const std::vector<int>& cuts, int chunk, int window) {
    if (keys.size() != ids.size() || keys.empty() || keys.size() > std::numeric_limits<int>::max() ||
        chunk < kKvBlockSize || chunk % kKvBlockSize || window < 0 ||
        !std::equal(keys.begin(), keys.end(), ids.begin()))
        return false;
    const int plen = (int)keys.size();
    int prev = 0;
    for (int end : cuts) {
        if (end <= prev || end >= plen || end % kKvBlockSize) return false;
        prev = end;
    }
    auto mark = [&](int pos, int rows) {
        keys[pos] = (int64_t(rows) << 32) | uint32_t(ids[pos]);
    };
    int pos = 0;
    for (size_t i = 0; i <= cuts.size(); ++i) {
        const int endpoint = i < cuts.size() ? cuts[i] : plen;
        while (pos < endpoint) {
            const int n = std::min(chunk, endpoint - pos);
            // No snapshot can include the final call, even for an exact
            // repeat. Leave the last row available for a fresh readout.
            if (n == plen - pos) return true;
            mark(pos, n);
            mark(pos + 1, mg_snapshot_commit_count(pos, n, endpoint, window));
            pos += n;
        }
    }
    return false;
}

inline bool mg_snapshot_call_matches(const std::vector<int64_t>& keys, int pos, int rows,
                                     int committed) {
    return pos >= 0 && rows >= kKvBlockSize && size_t(pos) + size_t(rows) < keys.size() &&
           uint32_t(uint64_t(keys[pos]) >> 32) == uint32_t(rows) &&
           uint32_t(uint64_t(keys[pos + 1]) >> 32) == uint32_t(committed);
}

} // namespace ink
