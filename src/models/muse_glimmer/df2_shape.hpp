#pragma once

#include "models/muse_glimmer/config.hpp"
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

// These are the assistant's dimensions, independent of the target's head
// count and MLP width. The two models share embeddings, logits and tap rows.
struct MgDf2Shape {
    int layers, hidden, heads, kv_heads, head_dim, intermediate;
    int window, kv_cap, block_size, mask_id, group_size, rank;
    std::vector<int> taps;
};

inline MgDf2Shape mg_df2_shape(const json::Value& config, const MuseGlimmerConfig& target, int slots) {
    const auto& dc = config["dflash_config"];
    if (!config.is_object() || (!dc.is_null() && !dc.is_object()))
        throw std::runtime_error("DFlash2 config.json and dflash_config must be objects");
    auto integer = [](const json::Value& v, const char* key, int fallback) {
        if (v.is_null()) return fallback;
        const int n = v.as_int(-1);
        if (!v.is_number() || n < 0 || v.as_double() != n)
            throw std::runtime_error(std::string("DFlash2 ") + key + " must be a nonnegative integer");
        return n;
    };
    MgDf2Shape s{};
    s.layers = integer(config["num_hidden_layers"], "num_hidden_layers", 5);
    s.hidden = integer(config["hidden_size"], "hidden_size", target.hidden_size);
    s.heads = integer(config["num_attention_heads"], "num_attention_heads", 32);
    s.kv_heads = integer(config["num_key_value_heads"], "num_key_value_heads", 8);
    s.head_dim = integer(config["head_dim"], "head_dim", 128);
    s.intermediate = integer(config["intermediate_size"], "intermediate_size", target.intermediate_size);
    s.window = integer(config["sliding_window"], "sliding_window", 2048);
    s.kv_cap = MuseGlimmerConfig::dflash2_kv_cap_for(s.window);
    s.block_size = mg_assistant_block_size(dc);
    s.mask_id = integer(dc["mask_token_id"], "mask_token_id", 201818);
    s.group_size = integer(dc["conv_group_size"], "conv_group_size", 16);
    s.rank = integer(dc["selector_rank"], "selector_rank", 256);

    if (s.hidden <= 0 || s.hidden != target.hidden_size)
        throw std::runtime_error("DFlash2 hidden_size " + std::to_string(s.hidden) +
                                 " must match target hidden_size " + std::to_string(target.hidden_size));
    if (!s.layers || !s.intermediate)
        throw std::runtime_error("DFlash2 num_hidden_layers and intermediate_size must be positive");
    // The fallback dflash2_block_attn_kernel reads four values per lane.
    if (s.head_dim != 128)
        throw std::runtime_error("DFlash2 head_dim must be 128, got " + std::to_string(s.head_dim));
    if (!s.heads || !s.kv_heads || s.heads % s.kv_heads || s.heads > INT32_MAX / s.head_dim)
        throw std::runtime_error("DFlash2 num_attention_heads must fit the projection width and be a "
                                 "positive multiple of num_key_value_heads");
    // One per-layer buffer contains all slots. The checked projection
    // width and ring capacity each fit int32, so this first product fits.
    const uint64_t slot_bytes = 2ull * s.kv_heads * s.head_dim * s.kv_cap;
    if (slots <= 0 || uint64_t(slots) > SIZE_MAX / slot_bytes)
        throw std::runtime_error("DFlash2 per-layer KV bytes exceed capacity for configured slots");
    if (!s.group_size || s.hidden % s.group_size || s.hidden / s.group_size > INT32_MAX / 4)
        throw std::runtime_error("DFlash2 conv_group_size " + std::to_string(s.group_size) +
                                 " must divide hidden_size " + std::to_string(s.hidden) +
                                 " with a representable projection width");
    if (!s.rank)
        throw std::runtime_error("DFlash2 selector_rank must be positive");
    if (s.mask_id >= target.vocab_size)
        throw std::runtime_error("DFlash2 mask_token_id " + std::to_string(s.mask_id) +
                                 " outside target vocabulary of " + std::to_string(target.vocab_size));

    const auto& ids = dc["target_layer_ids"];
    if (ids.is_null()) {
        s.taps = {1, 13, 25, 37, 49};
    } else {
        if (!ids.is_array() || ids.arr.empty())
            throw std::runtime_error("DFlash2 target_layer_ids must be a nonempty array");
        for (const auto& id : ids.arr) s.taps.push_back(integer(id, "target_layer_ids", 0));
    }
    if (s.taps.size() > std::size_t(INT32_MAX / s.hidden))
        throw std::runtime_error("DFlash2 target_layer_ids exceed the concatenated projection width");
    // Duplicate taps are supported. A missing layer would leave a stale row.
    for (int id : s.taps) {
        if (id < 1 || id > target.num_hidden_layers)
            throw std::runtime_error("DFlash2 target_layer_ids contains " + std::to_string(id) +
                                     ", expected 1.." + std::to_string(target.num_hidden_layers));
    }
    return s;
}

// SafetensorsFile has already checked shape products, byte ranges and shard
// bounds. Check what the kernels will read without reading any tensor values.
// Accept a metadata-only catalog here so tests need no Metal device or files.
template<class Catalog>
void mg_check_df2_weights(const Catalog& st, const MgDf2Shape& s, int vocab) {
    auto tensor = [&](const std::string& name) -> const auto& {
        if (!st.has(name)) throw std::runtime_error("DFlash2 missing tensor " + name);
        return st.info(name);
    };
    auto check = [&](const std::string& name, const char* type, uint64_t bytes, bool exact = true) {
        const auto& t = tensor(name);
        if (t.dtype != type || t.nbytes < bytes || (exact && t.nbytes != bytes))
            throw std::runtime_error("DFlash2 " + name + " expected " + type +
                                     (exact ? " " : " at least ") + std::to_string(bytes) +
                                     " bytes, got " + t.dtype + " " + std::to_string(t.nbytes) + " bytes");
    };
    auto matrix = [&](const std::string& name, uint64_t rows, int cols, bool allow_padding = false) {
        check(name, "BF16", rows * cols * 2, !allow_padding);
        const auto& shape = tensor(name).shape;
        // Flat storage is valid. In a declared matrix the row stride matters.
        if (shape.size() == 2 && shape[0] > 1 && shape[1] > 1 && shape[1] != cols)
            throw std::runtime_error("DFlash2 " + name + " expected row width " + std::to_string(cols) +
                                     ", got " + std::to_string(shape[1]));
    };
    auto linear = [&](const std::string& name, uint64_t n, uint64_t k) {
        // Match load_nvfp4's per-matrix format selection. Packed representations
        // need not use the same rank as the unpacked matrix.
        if (st.has(name + ".weight_packed")) {
            if (k % 256) throw std::runtime_error("DFlash2 " + name + " INT4 requires K divisible by 256");
            check(name + ".weight_packed", "U8", n * (k / 2));
            check(name + ".weight_scale", "F16", n * (k / 256) * 2);
            check(name + ".weight_offset", "F16", n * (k / 256) * 2);
        } else {
            if (k % 16) throw std::runtime_error("DFlash2 " + name + " NVFP4 requires K divisible by 16");
            // Both buffers are read with fixed row strides. Extra bytes at
            // the end are harmless, but padding each row shifts the next one.
            auto packed = [&](const std::string& key, const char* dtype, uint64_t width) {
                check(key, dtype, n * width, false);
                const auto& dims = tensor(key).shape;
                if (dims.size() == 2 && dims[0] == int64_t(n) && dims[1] != int64_t(width))
                    throw std::runtime_error("DFlash2 " + key + " expected NVFP4 row width " +
                                             std::to_string(width) + ", got " + std::to_string(dims[1]));
            };
            packed(name + ".weight", "U8", k / 2);
            const auto scale = name + ".weight_scale";
            const auto& dtype = tensor(scale).dtype;
            // The NVFP4 kernels consume raw E4M3 bytes, including byte containers.
            if (dtype != "U8" && dtype != "I8" && dtype != "F8_E4M3")
                throw std::runtime_error("DFlash2 " + scale + " expected E4M3 bytes, got " + dtype);
            packed(scale, dtype.c_str(), k / 16);
            const auto global = name + ".weight_scale_2";
            if (tensor(global).dtype == "BF16") check(global, "BF16", 2);
            else check(global, "F32", 4);
        }
    };

    const int d = s.hidden;
    const int q = s.heads * s.head_dim, kv = s.kv_heads * s.head_dim;
    linear("fc", d, s.taps.size() * d);
    check("hidden_norm.weight", "BF16", 2ull * d, false);
    check("norm.weight", "BF16", 2ull * d, false);
    matrix("candidate_selector.hidden_projection.weight", s.rank, d);
    matrix("candidate_selector.predecessor_codebook", vocab, s.rank, true);
    matrix("candidate_selector.successor_codebook", vocab, s.rank, true);
    for (int i = 0; i < s.layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        check(p + "input_layernorm.weight", "BF16", 2ull * d, false);
        check(p + "post_attention_layernorm.weight", "BF16", 2ull * d, false);
        check(p + "self_attn.q_norm.weight", "BF16", 2ull * s.head_dim, false);
        check(p + "self_attn.k_norm.weight", "BF16", 2ull * s.head_dim, false);
        for (const char* conv : {"attention_conv.", "mlp_conv."}) {
            // Two halves, each reading a pair of contiguous hidden-size vectors.
            check(p + conv + "base_kernel", "BF16", 8ull * d, false);
            matrix(p + conv + "kernel_projection.weight", 4 * (d / s.group_size), d);
        }
        linear(p + "self_attn.q_proj", q, d);
        linear(p + "self_attn.k_proj", kv, d);
        linear(p + "self_attn.v_proj", kv, d);
        linear(p + "self_attn.o_proj", d, q);
        linear(p + "mlp.gate_proj", s.intermediate, d);
        linear(p + "mlp.up_proj", s.intermediate, d);
        linear(p + "mlp.down_proj", d, s.intermediate);
    }
}

} // namespace ink
