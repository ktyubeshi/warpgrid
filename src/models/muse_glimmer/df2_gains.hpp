#pragma once

#include <array>
#include <cmath>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

namespace ink {

// Fixed at model load in the server. The offline replay tool swaps gains between completed runs.
struct MgDf2Gains {
    std::array<float, 10> values{1,1,1,1,1,1,1,1,1,1};

    float attention(int layer) const { return layer < 5 ? values[2 * layer] : 1.f; }
    float mlp(int layer) const { return layer < 5 ? values[2 * layer + 1] : 1.f; }

    static MgDf2Gains parse(const char* raw, int layers) {
        MgDf2Gains result;
        if (!raw) return result;
        if (layers != 5)
            throw std::runtime_error("WARPGRID_MG_DF2_GAINS requires a five-layer DFlash2 assistant");
        std::istringstream input(raw);
        input.imbue(std::locale::classic());
        for (size_t i = 0; i < result.values.size(); ++i) {
            float& x = result.values[i];
            if (!(input >> x) || !std::isfinite(x) || x < 0.9f || x > 1.1f ||
                (i + 1 < result.values.size() && input.get() != ','))
                throw std::runtime_error("WARPGRID_MG_DF2_GAINS expects 10 comma-separated gains in [0.9,1.1]");
        }
        if (input.get() != std::char_traits<char>::eof())
            throw std::runtime_error("Trailing data in WARPGRID_MG_DF2_GAINS");
        return result;
    }
};

} // namespace ink
