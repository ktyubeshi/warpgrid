// Standalone diagnostic translation unit. Never link this with model.o.
#import <Metal/Metal.h>
#include <bit>
#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <functional>
#include <string_view>

struct Snapshot {
    int layer;
    std::string stage;
    id<MTLBuffer> data;
};

static std::vector<Snapshot>* capture;
static id<MTLComputePipelineState> copy_bf16;
static size_t capture_row;
static std::function<void(std::string_view)> projection_switch;

static void parity_capture(id<MTLComputeCommandEncoder> enc, int layer, const char* stage,
                           id<MTLBuffer> buffer, uint32_t count) {
    if (!capture) return;
    if (projection_switch) projection_switch(stage);
    const size_t bytes = count * sizeof(uint16_t);
    if (!count || count % 4 || buffer.length < bytes * (capture_row+1)) throw std::runtime_error("invalid row");
    id<MTLBuffer> dst = [buffer.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!dst) throw std::runtime_error("snapshot allocation");
    capture->push_back({layer, stage, dst});
    [enc setComputePipelineState:copy_bf16];
    [enc setBuffer:buffer offset:bytes * capture_row atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    [enc setBytes:&count length:sizeof(count) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((count + 1023) / 1024, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

#define WARPGRID_MG_PARITY_PROBE
#include "models/muse_glimmer/metal/model.mm"
#include "mg_wave16_pso.hpp"

static void compare(int layer, const std::string& stage, size_t n, auto ref, auto wide) {
    double norm = 0, err = 0, peak = 0;
    size_t changed = 0, top_a = 0, top_b = 0;
    for (size_t j = 0; j < n; ++j) {
        double a = ref(j), b = wide(j);
        if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("nonfinite row");
        changed += a != b;
        norm += a*a;
        err += (a-b)*(a-b);
        peak = std::max(peak, std::abs(a-b));
        if (a > ref(top_a)) top_a = j;
        if (b > wide(top_b)) top_b = j;
    }
    std::cout << layer << ',' << stage << ',' << n << ',' << changed << ',' << peak << ','
              << std::sqrt(err/std::max(norm, 1e-30)) << ',' << top_a << ',' << top_b << '\n';
}

// Hold activations, packed INT4 values and accumulation order fixed. Vary
// only whether the dequantized weight is rounded before the dot product.
static float rounded(float x) {
    uint32_t bits = std::bit_cast<uint32_t>(x);
    return ink::mg_bf16_bits_to_f32((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

static void explain(const auto& w, const Snapshot& norm, const Snapshot& a, const Snapshot& b) {
    if (!w.is_int4 || w.K % 256 || norm.data.length != 2ull*w.K ||
        a.data.length != 2ull*w.N || b.data.length != 2ull*w.N)
        throw std::runtime_error("expected group-256 INT4 projection");
    auto* x = static_cast<const uint16_t*>(norm.data.contents);
    auto* packed = static_cast<const uint8_t*>(w.fp4.contents);
    auto* groups = static_cast<const uint32_t*>(w.sc.contents);
    auto* ref = static_cast<const uint16_t*>(a.data.contents);
    auto* wide = static_cast<const uint16_t*>(b.data.contents);
    int full_ref = 0, full_wide = 0, bf_ref = 0, bf_wide = 0;
    for (uint32_t row = 0; row < w.N; ++row) {
        double full = 0, bf = 0;
        for (uint32_t j = 0; j < w.K; j += 256) {
            size_t offset = size_t(row)*w.K+j;
            uint32_t pair = groups[offset/256];
            float scale = std::bit_cast<_Float16>(uint16_t(pair));
            float bias = std::bit_cast<_Float16>(uint16_t(pair >> 16)) * scale;
            for (uint32_t k = 0; k < 256; ++k) {
                int q = (packed[(offset+k)/2] >> (4*(k&1))) & 15;
                float value = std::fma(float(q), scale, bias);
                double input = ink::mg_bf16_bits_to_f32(x[j+k]);
                full += input * value;
                bf += input * rounded(value);
            }
        }
        float left = ink::mg_bf16_bits_to_f32(ref[row]), right = ink::mg_bf16_bits_to_f32(wide[row]);
        full_ref += rounded(full) != left;
        full_wide += rounded(full) != right;
        bf_ref += rounded(bf) != left;
        bf_wide += rounded(bf) != right;
    }
    std::cerr << "cpu_mismatches," << a.stage << ',' << w.N << ',' << full_ref << ','
              << full_wide << ',' << bf_ref << ',' << bf_wide << '\n';
}

static void probe(const char* path, const char* assistant, const char* fp32, const char* linear) {
    ink::MuseGlimmerModel model;
    int prompt, pos, width, row;
    if (!(std::cin >> prompt >> pos >> width >> row) || row < 0 || row >= width || prompt < 1 || prompt > pos ||
        width < 2 || width > 8 || pos > 65536-width)
        throw std::runtime_error("expected prompt length, anchor position width 2..8 and row");
    model.draft_k = width - 1;
    model.dflash2_dir = assistant;
    model.load(path, 65536, 2048, 1);
    auto* impl = ink::MgTestAccess::impl(model);
    copy_bf16 = impl->p_copy_bf16;
    std::vector<int32_t> tokens(pos + width);
    for (auto& t : tokens)
        if (!(std::cin >> t) || t < 0 || t >= model.cfg.vocab_size)
            throw std::runtime_error("missing or invalid token");
    std::string extra;
    if (std::cin >> extra) throw std::runtime_error("extra tokens");
    std::vector<Snapshot> rows[2];
    std::vector<float> logits[2];
    for (int pass = 0; pass < 2; ++pass) {
        model.reset_cache();
        model.forward_and_greedy(tokens.data(), prompt, 0);
        const int start = pass ? pos : pos+row;
        capture_row = pass ? row : 0;
        for (int i = prompt; i < start; ++i) model.forward_and_greedy(&tokens[i], 1, i);
        int m = pass ? width : 1;
        std::memcpy(impl->d_tokens.contents, tokens.data()+start, m*sizeof(int32_t));
        if (pass && fp32) {
            if (width < 4 || impl->prepack_eff != ink::MgPrepackMode::Off ||
                !impl->layers[0].q_proj.is_int4 || !impl->int4_psos.p_qkvg_sg8)
                throw std::runtime_error("expected INT4 SG8 verification without prepacking");
            impl->int4_psos.p_qkvg_sg8 = mg_wave16_pso(impl, fp32, "mg_w16_qkvg_fp32");
        }
        const auto before = impl->light_qkvg_sg8_calls;
        const auto linear_before = impl->light_linear_sg8_calls;
        unsigned switched = 0;
        if (pass && linear) {
            if (!impl->int4_psos.p_linear_sg8 || !impl->layers[0].o_proj.is_int4)
                throw std::runtime_error("expected INT4 O projection");
            auto stock = impl->int4_psos.p_linear_sg8;
            auto wide = mg_wave16_pso(impl, linear, "mg_w17_linear_fp32");
            // Both O and down use the linear PSO. Swap it only between
            // the two capture points bracketing the O projection.
            projection_switch = [impl, stock, wide, &switched](std::string_view stage) {
                if (stage == "attention") {
                    impl->int4_psos.p_linear_sg8 = wide;
                    ++switched;
                } else if (stage == "post_attention") {
                    impl->int4_psos.p_linear_sg8 = stock;
                }
            };
        }
        capture = &rows[pass];
        impl->run_forward_single_slot(model.cfg, m, start, 0, ink::MgOutputNeed::AllLogits, false);
        capture = nullptr;
        projection_switch = {};
        if (pass && linear && (switched != unsigned(model.cfg.num_hidden_layers) ||
            impl->light_linear_sg8_calls - linear_before != 2ull * switched))
            throw std::runtime_error("FP32 O dispatch count mismatch");
        if (pass && fp32 && impl->light_qkvg_sg8_calls-before != size_t(model.cfg.num_hidden_layers))
            throw std::runtime_error("FP32 QKVG dispatch count mismatch");
        auto* data = static_cast<const float*>(impl->d_logits_f32.contents) + capture_row * model.cfg.vocab_size;
        logits[pass].assign(data, data+model.cfg.vocab_size);
    }
    if (rows[0].empty() || rows[0].size() != rows[1].size()) throw std::runtime_error("snapshot count");
    std::cout << "layer,stage,size,changed,max_abs,relative_l2,ref_top,wide_top\n";
    for (size_t i = 0; i < rows[0].size(); ++i) {
        auto& a = rows[0][i];
        auto& b = rows[1][i];
        if (a.stage != b.stage || a.layer != b.layer || a.data.length != b.data.length)
            throw std::runtime_error("snapshot shape");
        auto read = [](const Snapshot& s) {
            return [p = static_cast<const uint16_t*>(s.data.contents)](size_t j) {
                return ink::mg_bf16_bits_to_f32(p[j]);
            };
        };
        compare(a.layer, a.stage, a.data.length/2, read(a), read(b));
    }
    const auto& first = impl->layers[0];
    if (first.q_proj.is_int4) {
        const auto& norm = rows[0].at(1);
        if (norm.stage != "norm") throw std::runtime_error("missing initial norm");
        auto check = [&](const auto& w, size_t index) {
            explain(w, norm, rows[0].at(index), rows[1].at(index));
        };
        check(first.q_proj, 2);
        check(first.k_proj, 3);
        check(first.v_proj, 4);
        check(first.gate_proj, 5);
    }
    compare(model.cfg.num_hidden_layers, "logits", logits[0].size(),
            [&](size_t j){ return logits[0][j]; }, [&](size_t j){ return logits[1][j]; });
}

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            if (argc < 3 || argc > 5)
                throw std::runtime_error("usage: mg_wave15 MODEL ASSISTANT [FP32_QKVG [FP32_O]] < input");
            probe(argv[1], argv[2], argc >= 4 ? argv[3] : nullptr, argc >= 5 ? argv[4] : nullptr);
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n';
            return 1;
        }
    }
}
