#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace ink {

struct MgEditHit {
    int next = -1;  // First draft index in the original prompt.
    int exact_suffix = 0;
    int mismatches = 0;
    int support = 0;
    std::array<int32_t, 2> drafts{};

    bool hit() const noexcept { return next >= 0; }
};

// Match 31 committed generated IDs followed by the current anchor at one
// fixed prompt offset. Recompute the offset every round to avoid cursor drift.
// A full scan includes occurrences evicted from capped n-gram buckets. It
// uses constant scratch and stops most comparisons at the anchor.
template<class Stop>
inline MgEditHit mg_edit_prompt(std::span<const int32_t> prompt,
                                std::span<const int32_t> committed_generated,
                                int32_t anchor, Stop&& stop) {
    constexpr int window = 32;
    constexpr int max_errors = 3;
    if (committed_generated.size() < window - 1 || prompt.size() < window + 2 ||
        prompt.size() > std::numeric_limits<int>::max() || stop(anchor)) return {};
    const auto recent = committed_generated.last(window - 1);
    MgEditHit best;
    int best_errors = max_errors;
    bool veto = false;
    for (std::size_t next = window; next <= prompt.size(); ++next) {
        if (prompt[next - 1] != anchor) continue;
        const auto src = prompt.subspan(next - window, window);
        int errors = 0, suffix = window;
        for (int j = window - 2; j >= 0; --j) {
            if (src[j] == recent[j]) continue;
            if (errors == 0) suffix = window - 1 - j;
            if (++errors > best_errors) break;
        }
        if (errors > best_errors) continue;
        if (errors < best_errors) {
            best_errors = errors;
            best = {};
            veto = false;
        }
        // A tied occurrence at the prompt boundary has no usable continuation.
        // Never skip a vetoed winner in favor of a weaker match elsewhere.
        if (prompt.size() - next < 2) {
            veto = true;
            continue;
        }
        const std::array<int32_t, 2> drafts{prompt[next], prompt[next + 1]};
        if (best.hit() && best.drafts != drafts) veto = true;
        if (errors) {
            // Never copy a source token that was edited in the aligned window,
            // even if the replacement was inconsistent across occurrences.
            for (int j = 0; j < window - 1; ++j) {
                if (src[j] != recent[j] && (src[j] == drafts[0] || src[j] == drafts[1])) veto = true;
            }
        }
        if (!best.hit()) best = {static_cast<int>(next), suffix, errors, 0, drafts};
        ++best.support;
    }
    if (!best.hit() || veto || stop(best.drafts[0]) || stop(best.drafts[1])) return {};
    return best;
}

}  // namespace ink
