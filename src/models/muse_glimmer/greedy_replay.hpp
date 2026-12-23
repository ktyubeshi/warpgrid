#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace ink {

// A slot already owns the token keys and KV. Remember just the first greedy
// result at its last *complete prompt*, never an arbitrary decode position.
// Raw logits are copied only by the diagnostic build for independent checks.
struct MgGreedyReplay {
    int prompt_end = 0;
    int32_t first = -1;
#ifdef WARPGRID_MG_SERVER_PARITY
    std::vector<float> logits;
#endif

    void invalidate() {
        prompt_end = 0;
        first = -1;
#ifdef WARPGRID_MG_SERVER_PARITY
        logits.clear();
#endif
    }

    void remember(int end, int32_t id, int vocab) {
        invalidate();
        if (end <= 0 || id < 0 || id >= vocab) return;
        first = id;
        prompt_end = end;
    }

    template<typename Request>
    static bool eligible(const Request& r) {
        return r.temperature == 0.0f && !r.grammar && r.images.empty() &&
               !r.prompt_ids.empty() && r.cache_keys.size() == r.prompt_ids.size();
    }

    // Called only on an idle slot, before any truncation. The caller must
    // separately check SWA and DF2 physical retention at the proposed end.
    bool matches(const std::vector<int64_t>& slot, const std::vector<int64_t>& prompt) const {
        return first >= 0 && prompt_end > 0 && size_t(prompt_end) == prompt.size() &&
               slot.size() >= prompt.size() && std::equal(prompt.begin(), prompt.end(), slot.begin());
    }
};

} // namespace ink
