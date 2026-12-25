#include "models/muse_glimmer/df2_replay.hpp"
#include <cassert>

using namespace ink::df2_replay;

// Causal teacher: predicts consecutive integers until EOS. After even one
// wrong draft input the verifier suffix is unrelated to the teacher.
static Tape run(int k, int budget, int eos, int variant, int& calls) {
    int committed = 53;
    auto draft = [&](int32_t anchor, int pos, int width, int32_t* out) {
        assert(pos == committed && anchor == pos-52);
        for (int i = 0; i < width; ++i)
            out[i] = anchor+i+1 + ((pos+i)%5 == variant ? 1000 : 0);
    };
    auto verify = [&](const int32_t* in, int rows, int pos, int32_t* out) {
        ++calls;
        bool bad = false;
        for (int i = 0; i < rows; ++i) {
            bad |= in[i] != pos-52+i;
            out[i] = bad ? 7777 : in[i]+1;
        }
    };
    auto commit = [&](int pos, int rows, int n) {
        assert(pos == committed && n >= 1 && n <= rows);
        committed += n;
    };
    auto t = capture(53, budget, k, 1, draft, verify, commit, [=](int id){ return id == eos; });
    assert(int(t.output.size()) == std::min(eos, budget));
    assert(committed == 52 + int(t.output.size()));
    for (int i = 0; i < int(t.output.size()); ++i) assert(t.output[i] == i+1);
    return t;
}

int main() {
    int calls = 0;
    for (int k = 1; k <= 15; ++k) {
        for (int budget = 3; budget <= 30; ++budget) {
            for (int eos = 2; eos <= budget+1; ++eos) {
                auto tape = run(k, budget, eos, 1, calls);
                for (int variant : {1, 3, 9}) {
                    auto expected = run(k, budget, eos, variant, calls);
                    int before = calls;
                    auto steps = replay(tape, [=](int anchor, int pos, int width, int32_t* out) {
                        assert(anchor == pos-52);
                        for (int i = 0; i < width; ++i)
                            out[i] = anchor+i+1 + ((pos+i)%5 == variant ? 1000 : 0);
                    }, [=](int id){ return id == eos; });
                    assert(steps == expected.live && calls == before);
                }
            }
        }
    }
    auto t = run(7, 20, 50, 1, calls);
    t.output.pop_back();
    try {
        replay(t, [](auto...){}, [](int){ return false; });
        assert(false);
    } catch (const std::runtime_error&) {}
}
