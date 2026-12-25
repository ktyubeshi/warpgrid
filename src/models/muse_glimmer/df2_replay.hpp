#pragma once

#include "models/muse_glimmer/draft_width.hpp"
#include <array>
#include <vector>

namespace ink::df2_replay {

using Block = std::array<int32_t, kMgDraftRows>;

struct Round {
    int pos, width, accepted;
    Block proposals;
    bool operator==(const Round&) const = default;
};

struct Tape {
    int prompt, budget, k;
    std::vector<int32_t> output; // includes first target token and terminal EOS, if any
    std::vector<Round> live;
};

inline void replay_require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Generate one greedy reference with the unmodified drafter. Commit only
// verified input rows, never the rejected suffix or the new bonus token.
template<class Draft, class Verify, class Commit, class Stop>
Tape capture(int prompt, int budget, int k, int32_t first,
             Draft draft, Verify verify, Commit commit, Stop stop) {
    replay_require(prompt > 0 && budget >= 3 && prompt <= INT32_MAX-budget &&
          k > 0 && k < kMgDraftRows, "invalid replay geometry");
    Tape t{prompt, budget, k, {first}, {}};
    while (int(t.output.size()) < budget && !stop(t.output.back())) {
        int remaining = budget - int(t.output.size());
        int pos = prompt + int(t.output.size()) - 1;
        int width = mg_round_candidates(k, remaining, remaining);
        Block in{}, target{};
        in[0] = t.output.back();
        Round r{pos, width, 0, {}};
        if (width) {
            draft(in[0], pos, width, r.proposals.data());
            std::copy_n(r.proposals.begin(), width, in.begin()+1);
        }
        verify(in.data(), width+1, pos, target.data());
        int matches = 0;
        while (matches < width && r.proposals[matches] == target[matches]) ++matches;
        auto extent = mg_draft_commit(r.proposals.data(), matches, target[matches], remaining, stop);
        r.accepted = extent.accepted;
        if (width) t.live.push_back(r);
        t.output.insert(t.output.end(), target.begin(), target.begin()+extent.emitted);
        commit(pos, width+1, extent.emitted);
    }
    replay_require(!t.live.empty(), "reference ended before first speculative round");
    return t;
}

// Only draft() is callable during replay. Use the original generation budget
// to choose the shape even when EOS occurs inside the block. An early EOS is
// observable only after verification. Scalar tails do not count as spec steps.
template<class Draft, class Stop>
std::vector<Round> replay(const Tape& t, Draft draft, Stop stop) {
    const int n = int(t.output.size());
    replay_require(n >= 2 && n <= t.budget && (n == t.budget || stop(t.output.back())),
          "truncated reference");
    std::vector<Round> rounds;
    for (int i = 0; i < n-1;) {
        const int remaining = t.budget - i - 1;
        const int width = mg_round_candidates(t.k, remaining, remaining);
        if (!width) break;
        Round r{t.prompt+i, width, 0, {}};
        draft(t.output[i], r.pos, width, r.proposals.data());
        while (r.accepted < width && i+1+r.accepted < n &&
               r.proposals[r.accepted] == t.output[i+1+r.accepted]) ++r.accepted;
        rounds.push_back(r);
        // At EOS the final match need not have a bonus.
        i += std::min(r.accepted+1, n-1-i);
    }
    replay_require(!rounds.empty(), "empty replay");
    return rounds;
}

} // namespace ink::df2_replay
