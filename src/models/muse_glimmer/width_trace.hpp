#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace ink {

#ifdef WARPGRID_MG_SERVER_PARITY
// Include all consumed IDs, including EOS, before channel parsing. No ID
// values are emitted. This checks the model's vocabulary, not token text.
inline size_t mg_invalid_output_ids(const std::vector<int32_t>& ids, int vocab) {
    return (size_t)std::count_if(ids.begin(), ids.end(), [vocab](int32_t id) {
        return id < 0 || id >= vocab;
    });
}
#endif

// Single writer, one buffer per slot. No token IDs, extra command buffers,
// GPU counters or per-step I/O. Flush at release (or in bounded batches).
struct MgWidthTrace {
    struct Round {
        int pos, remaining, planned, actual, verified, rows, accepted, committed;
        const char* source;
        const char* limit;
        bool eos;
        int tree_depth = 0, tree_branches = 0;
        const char* tree_reason = nullptr;
    };
    std::vector<Round> pending;
    uint64_t id = 0;
    int index = 0;

    void append(uint64_t request, int slot, Round event) {
        id = request;
        pending.push_back(event);
        if (pending.size() == 1024) flush(slot, false);
    }
    void flush(int slot, bool released = true) {
        for (const auto& r : pending) {
            char extra[128]{};
            if (r.tree_depth)
                std::snprintf(extra, sizeof(extra), " tree_depth=%d tree_branches=%d tree_reason=ok",
                              r.tree_depth, r.tree_branches);
            else if (r.tree_reason)
                std::snprintf(extra, sizeof(extra), " tree_reason=%s", r.tree_reason);
            fprintf(stderr, "[mg-round] req=%llu slot=%d i=%d pos=%d remaining=%d planned=%d "
                    "actual=%d verified=%d rows=%d accepted=%d committed=%d source=%s limit=%s end=%s%s\n",
                    (unsigned long long)id, slot, index++, r.pos, r.remaining, r.planned, r.actual,
                    r.verified, r.rows, r.accepted, r.committed, r.source, r.limit,
                    r.eos ? "eos" : (r.committed == r.remaining ? "length" : "none"), extra);
        }
        pending.clear();
        if (released) index = 0;
    }
};

inline const char* mg_width_limit(int configured, int planned, int actual, int verified,
                                  int remaining, int available, bool history, bool batch) {
    if (history) return "history";
    if (verified < actual) return "verify";
    if (actual < planned && actual + 1 == available) return "context";
    if (actual < planned && actual + 1 == remaining) return "budget";
    if (actual < planned) return batch ? "batch" : "proposal";
    return planned < configured ? "adaptive" : "none";
}

} // namespace ink
