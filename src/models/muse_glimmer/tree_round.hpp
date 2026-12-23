#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace ink {

// No model buffers or GPU resources are needed to parse a request.
enum class MgTreeMode { Off, Shadow, Split, Cpu, Gpu };
inline const char* mg_tree_mode_name(MgTreeMode m) {
    switch (m) {
    case MgTreeMode::Shadow: return "shadow";
    case MgTreeMode::Split: return "split";
    case MgTreeMode::Cpu: return "cpu";
    case MgTreeMode::Gpu: return "gpu";
    default: return "off";
    }
}

struct MgTreeConfig {
    MgTreeMode requested = MgTreeMode::Off, effective = MgTreeMode::Off;
    int nodes = 7;
    bool trace = false, explicit_mode = false;
    bool gpu_walk = false;
    const char* reason = "off";
    uint64_t scratch_bytes = 0;
    bool active() const {
        return effective == MgTreeMode::Split || effective == MgTreeMode::Cpu || effective == MgTreeMode::Gpu;
    }
};

inline MgTreeConfig mg_parse_tree_config(const char* mode, const char* nodes, const char* trace,
                                         const char* shadow) {
    const auto text = [](const char* p, const char* fallback) {
        return std::string_view(p && *p ? p : fallback);
    };
    MgTreeConfig config;
    config.explicit_mode = mode && *mode;
    auto m = text(mode, "off"), n = text(nodes, "7"), t = text(trace, "0");
    if (m == "cpu") config.requested = MgTreeMode::Cpu;
    else if (m == "gpu") config.requested = MgTreeMode::Gpu;
    else if (m == "split") config.requested = MgTreeMode::Split;
    else if (m == "shadow") config.requested = MgTreeMode::Shadow;
    else if (m != "off") throw std::invalid_argument("TREE_MODE expects off, shadow, split, cpu or gpu");
    if (n != "7" && n != "15") throw std::invalid_argument("TREE_NODES expects 7 or 15");
    config.nodes = n == "15" ? 15 : 7;
    if (config.requested == MgTreeMode::Split && config.nodes != 7)
        throw std::invalid_argument("TREE_MODE=split requires TREE_NODES=7");
    if (t != "0" && t != "1") throw std::invalid_argument("TREE_TRACE expects 0 or 1");
    config.trace = t == "1";
    if (config.requested != MgTreeMode::Off && config.requested != MgTreeMode::Shadow &&
        text(shadow, "off") != "off")
        throw std::invalid_argument("live Tree DF2 cannot collect a W14 shadow");
    return config;
}

// Eight INPUT positions at most. The last prediction is the next anchor.
// A wider scratch batch never changes this bound or the size of a KV reservation.
struct MgTreeRound {
    int rows = 0;
    int count = 0;
    int depth = 0;
    int branches = 0;
    int nonfirst = 0;
    std::array<int32_t, 8> input{}, output{};
    const char* source = "off";
    bool cancelled = false;
    // The target path was gathered. Only assistant rows before this
    // round's position may be used by a subsequent request.
    bool prompt_only_terminal = false;
    int accepted() const { return count ? count - 1 : 0; }
    int32_t next() const { return output.at(size_t(count - 1)); }
};

inline bool mg_tree_fits(int anchor, int vocab, int pos, int context, int k, int remaining, int slot,
                         int rows, int verify_capacity, int aux_stride) {
    return slot == 0 && k == 7 && remaining >= 8 && pos >= 1 && pos <= context && context - pos >= 8 &&
           anchor >= 0 && anchor < vocab && (rows == 8 || rows == 16) &&
           rows <= verify_capacity && aux_stride >= 16 + rows;
}
} // namespace ink
