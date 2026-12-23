// CPU-only. No weight files, Apple SDK or model instance required.
#include "models/muse_glimmer/df2_shape.hpp"
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ink::MgDf2Shape;
using ink::MuseGlimmerConfig;
using ink::mg_check_df2_weights;
using ink::mg_df2_shape;

struct Meta {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t nbytes;
};

struct Catalog {
    std::map<std::string, Meta> data;
    bool has(const std::string& key) const { return data.count(key) != 0; }
    const Meta& info(const std::string& key) const { return data.at(key); }

    void add(const std::string& key, std::string type, std::vector<int64_t> shape) {
        uint64_t bytes = type == "F32" ? 4 : (type == "BF16" || type == "F16" ? 2 : 1);
        for (auto dim : shape) bytes *= dim;
        data[key] = {type, shape, bytes};
    }

    void linear(const std::string& key, int n, int k, bool int4) {
        if (int4) {
            add(key + ".weight_packed", "U8", {n, k / 2});
            add(key + ".weight_scale", "F16", {n, k / 256});
            add(key + ".weight_offset", "F16", {n, k / 256});
        } else {
            add(key + ".weight", "U8", {n, k / 2});
            add(key + ".weight_scale", "U8", {n, k / 16});
            add(key + ".weight_scale_2", "F32", {1});
        }
    }
};

// Explicit dimensions avoid generating the fixtures from the production parser.
Catalog fixture(bool int4, int rank = 256) {
    Catalog st;
    st.linear("fc", 6656, 33280, int4);
    st.add("hidden_norm.weight", "BF16", {6656});
    st.add("norm.weight", "BF16", {6656});
    st.add("candidate_selector.hidden_projection.weight", "BF16", {rank, 6656});
    st.add("candidate_selector.predecessor_codebook", "BF16", {202048, rank});
    st.add("candidate_selector.successor_codebook", "BF16", {202048, rank});
    for (int i = 0; i < 5; ++i) {
        const auto p = "layers." + std::to_string(i) + ".";
        st.add(p + "input_layernorm.weight", "BF16", {6656});
        st.add(p + "post_attention_layernorm.weight", "BF16", {6656});
        st.add(p + "self_attn.q_norm.weight", "BF16", {128});
        st.add(p + "self_attn.k_norm.weight", "BF16", {128});
        st.add(p + "attention_conv.base_kernel", "BF16", {6656 * 4});
        st.add(p + "mlp_conv.base_kernel", "BF16", {6656, 4});
        st.add(p + "attention_conv.kernel_projection.weight", "BF16", {1664, 6656});
        st.add(p + "mlp_conv.kernel_projection.weight", "BF16", {1664, 6656});
        st.linear(p + "self_attn.q_proj", 4096, 6656, int4);
        st.linear(p + "self_attn.k_proj", 1024, 6656, int4);
        st.linear(p + "self_attn.v_proj", 1024, 6656, int4);
        st.linear(p + "self_attn.o_proj", 6656, 4096, int4);
        st.linear(p + "mlp.gate_proj", 19968, 6656, int4);
        st.linear(p + "mlp.up_proj", 19968, 6656, int4);
        st.linear(p + "mlp.down_proj", 6656, 19968, int4);
    }
    return st;
}

template<class F>
void reject(const std::string& expected, F run) {
    try {
        run();
    } catch (const std::exception& e) {
        const std::string msg = e.what();
        if (msg.find("DFlash2") != std::string::npos && msg.find(expected) != std::string::npos) return;
        throw std::runtime_error("wrong diagnostic for " + expected + ", got " + msg);
    }
    throw std::runtime_error("accepted invalid " + expected);
}

void test_config() {
    MuseGlimmerConfig target;
    auto read = [&](const std::string& config) { return mg_df2_shape(json::parse(config), target, 1); };
    const auto s = read(R"({"dflash_config":{"block_size":32,"selector_rank":640,"target_layer_ids":[1,1,2,3,52]}})");
    if (s.block_size != 32 || std::min(s.block_size, ink::kMgDraftRows) != 16 || s.taps[1] != 1)
        throw std::runtime_error("assistant dispatch defaults changed");
    mg_check_df2_weights(fixture(true, 640), s, target.vocab_size);
    const auto fresh = read("{}");
    if (fresh.block_size != 16 || fresh.rank != 256 || fresh.taps != std::vector<int>({1,13,25,37,49}))
        throw std::runtime_error("stale assistant defaults");

    reject("hidden_size", [&] { read(R"({"hidden_size":8192})"); });
    reject("head_dim", [&] { read(R"({"head_dim":32})"); });
    reject("num_attention_heads", [&] { read(R"({"num_attention_heads":31})"); });
    reject("num_attention_heads", [&] { read(R"({"num_attention_heads":16777216})"); });
    reject("num_key_value_heads", [&] { read(R"({"num_key_value_heads":0})"); });
    reject("intermediate_size", [&] { read(R"({"intermediate_size":2147483648})"); });
    reject("num_hidden_layers", [&] { read(R"({"num_hidden_layers":1.5})"); });
    reject("sliding window", [&] { read(R"({"sliding_window":2147483647})"); });
    reject("per-layer KV", [&] {
        const auto huge = json::parse(R"({"num_attention_heads":16777215,"num_key_value_heads":16777215,"sliding_window":2147475455})");
        mg_df2_shape(huge, target, 3);
    });
    reject("dflash_config", [&] { read(R"({"dflash_config":[]})"); });
    reject("block_size", [&] { read(R"({"dflash_config":{"block_size":1}})"); });
    reject("mask_token_id", [&] { read(R"({"dflash_config":{"mask_token_id":202048}})"); });
    reject("conv_group_size", [&] { read(R"({"dflash_config":{"conv_group_size":0}})"); });
    reject("conv_group_size", [&] { read(R"({"dflash_config":{"conv_group_size":15}})"); });
    reject("selector_rank", [&] { read(R"({"dflash_config":{"selector_rank":0}})"); });
    reject("selector_rank", [&] { read(R"({"dflash_config":{"selector_rank":"16"}})"); });
    for (const char* ids : {"[]", "[0]", "[53]", "[1.1]", "[null]", "true"}) {
        reject("target_layer_ids", [&] { read(std::string(R"({"dflash_config":{"target_layer_ids":)") + ids + "}}"); });
    }
    const auto old = fixture(true);
    for (const char* group : {"8", "32"}) {
        const auto changed = read(std::string(R"({"dflash_config":{"conv_group_size":)") + group + "}}");
        reject("attention_conv.kernel_projection", [&] { mg_check_df2_weights(old, changed, target.vocab_size); });
    }
    const auto taps = read(R"({"dflash_config":{"target_layer_ids":[1,13]}})");
    reject("fc.weight_packed", [&] { mg_check_df2_weights(old, taps, target.vocab_size); });
    reject("fc.weight expected NVFP4 row width", [&] {
        mg_check_df2_weights(fixture(false), taps, target.vocab_size);
    });
}

void test_metadata() {
    MuseGlimmerConfig target;
    const auto s = mg_df2_shape(json::parse("{}"), target, 1);
    auto check = [&](const Catalog& st) { mg_check_df2_weights(st, s, target.vocab_size); };
    for (const bool int4 : {false, true}) {
        const auto good = fixture(int4);
        check(good);
        // Every component, including the final layer, must be checked. A
        // zero-element tensor is legal safetensors metadata.
        for (const auto& entry : good.data) {
            auto bad = good;
            const auto& key = entry.first;
            bad.data.erase(key);
            // Removing packed storage selects the NVFP4 fallback by design.
            auto stem = key.substr(0, key.find(".weight_packed"));
            reject(stem, [&] { check(bad); });
            bad.add(key, entry.second.dtype, {0});
            reject(key, [&] { check(bad); });
        }
    }
    auto mixed = fixture(false);
    mixed.linear("layers.2.self_attn.k_proj", 1024, 6656, true);
    mixed.add("fc.weight_scale", "F8_E4M3", {6656, 2080});
    mixed.add("fc.weight_scale_2", "BF16", {});
    mixed.add("candidate_selector.predecessor_codebook", "BF16", {202112, 256});
    mixed.add("candidate_selector.hidden_projection.weight", "BF16", {6656 * 256});
    check(mixed);
    // A flat scale buffer and extra complete rows preserve the GPU stride.
    auto padded = mixed;
    padded.add("fc.weight_scale", "I8", {6656 * 2080});
    check(padded);
    padded.add("fc.weight_scale", "U8", {6657, 2080});
    check(padded);
    auto invalid = [&](std::string key, std::string dtype, std::vector<int64_t> shape) {
        auto bad = mixed;
        bad.add(key, dtype, shape);
        reject(key, [&] { check(bad); });
    };
    invalid("fc.weight_scale", "F16", {6656, 2080});
    invalid("fc.weight_scale", "U8", {6656, 2079});
    invalid("fc.weight_scale", "U8", {6656, 2081});
    invalid("fc.weight_scale", "F8_E4M3", {6656, 2081});
    invalid("layers.1.self_attn.k_proj.weight_scale", "I8", {1024, 417});
    invalid("fc.weight_scale_2", "BF16", {2});
    invalid("fc.weight_scale_2", "F16", {1});
    invalid("fc.weight", "U8", {6656, 16639});
    invalid("fc.weight", "U8", {6656, 16641});
    invalid("layers.2.self_attn.k_proj.weight_offset", "BF16", {1024, 26});
    invalid("layers.2.self_attn.k_proj.weight_scale", "F16", {1024, 27});
    invalid("layers.4.mlp_conv.base_kernel", "BF16", {6656 * 4 - 1});
    invalid("layers.0.self_attn.q_norm.weight", "BF16", {127});
    invalid("candidate_selector.predecessor_codebook", "BF16", {202047, 256});
    invalid("candidate_selector.successor_codebook", "BF16", {256, 202048});
    invalid("candidate_selector.hidden_projection.weight", "BF16", {6656, 256});
}

} // namespace

int main() {
    try {
        test_config();
        test_metadata();
        std::cout << "DFlash2 shape checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
