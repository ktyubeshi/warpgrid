#include "models/muse_glimmer/df2_gains.hpp"
#include <cassert>

int main() {
    using ink::MgDf2Gains;
    auto defaults = MgDf2Gains::parse(nullptr, 6);
    for (int i = 0; i < 6; ++i)
        assert(defaults.attention(i) == 1.f && defaults.mlp(i) == 1.f);
    const char* csv = "0.9,0.91,0.92,0.93,0.94,1.06,1.07,1.08,1.09,1.1";
    auto g = MgDf2Gains::parse(csv, 5);
    for (int i = 0; i < 5; ++i) {
        assert(g.attention(i) == g.values[2*i]);
        assert(g.mlp(i) == g.values[2*i+1]);
        assert(g.attention(i) < g.mlp(i));
    }
    auto rejected = [](const char* text, int n = 5) {
        try { MgDf2Gains::parse(text, n); }
        catch (const std::runtime_error&) { return true; }
        return false;
    };
    assert(rejected(csv, 2));
    for (auto bad : {"", "1,1", "1,1,1,1,1,1,1,1,1,1,", "1,1,1,1,1,1,1,1,1,1,1",
                     "1,1,1,1,1,1,1,1,1,NaN", "1,1,1,1,1,1,1,1,1,0.89",
                     "1,1,1,1,1,1,1,1,1,1.11", "1,1,1,1,1,1,1,1,1,1x"})
        assert(rejected(bad));
}
