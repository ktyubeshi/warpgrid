// Standalone teacher-forced INT4 projection replay. Never link model.o here.
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;

struct Input {
    const char* stage;
    uint32_t cols;
    Buffer data;
    int captured = 0;
};

static std::vector<Input> inputs;
static Pipeline copy_bf16;
static int target_layer, row = -1;

static void parity_capture(id<MTLComputeCommandEncoder> enc, int layer, const char* stage,
                           Buffer src, uint32_t cols) {
    if (layer != target_layer || row < 0) return;
    for (auto& x : inputs) {
        if (std::string_view(x.stage) != stage) continue;
        const size_t bytes = 2ull * cols;
        if (x.cols != cols || cols % 4 || x.captured != row || src.length < bytes ||
            x.data.length < (row + 1) * bytes) throw std::runtime_error("invalid activation capture");
        [enc setComputePipelineState:copy_bf16];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:x.data offset:row * bytes atIndex:1];
        [enc setBytes:&cols length:sizeof(cols) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((cols + 1023) / 1024, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++x.captured;
    }
}

#define WARPGRID_MG_PARITY_PROBE
#include "models/muse_glimmer/metal/model.mm"
#include "mg_wave16_pso.hpp"

enum class Method { Serial, Multi, SG8, Tile };
struct Variant {
    std::string name;
    Pipeline pso;
    Method method;
    uint32_t rows = 0, cols = 1;
    int splits = -1;
};

static std::vector<Variant> exact, gates;

static void load_exact(id<MTLDevice> dev, const char* path, int m) {
    NSError* error = nil;
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    auto lib = [dev newLibraryWithURL:url error:&error];
    if (!lib) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "missing metallib");
    auto add = [&](auto& list, std::string name, uint32_t rows, uint32_t cols = 1) {
        auto symbol = "mg_exact_int4_" + name;
        auto fn = [lib newFunctionWithName:[NSString stringWithUTF8String:symbol.c_str()]];
        if (!fn) throw std::runtime_error("missing " + symbol);
        NSError* failure = nil;
        auto pso = [dev newComputePipelineStateWithFunction:fn error:&failure];
        if (!pso || pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < 128)
            throw std::runtime_error(failure ? failure.localizedDescription.UTF8String : "invalid tile PSO");
        list.push_back({name, pso, Method::Tile, rows, cols});
    };
    for (uint32_t r : {2u, 4u, 8u})
        for (uint32_t c : {1u, 2u})
            if (r != 2 || c != 1)
                add(exact, "m" + std::to_string(r) + "n" + std::to_string(c), r, c);
    if ([lib.functionNames containsObject:@"mg_exact_int4_gu_m4x8"]) {
        add(exact, "m4n2x8", 4, 2);
        add(gates, "gu_m4x8", 4);
        add(gates, "gu_m4x16", 4);
        add(gates, "gu_m3x8", 3);
    }
    if ([lib.functionNames containsObject:@"mg_exact_int4_gu_m2"]) {
        add(exact, "m3n1", 3);
        add(exact, "m3n2", 3, 2);
        add(exact, "m3n2x8", 3, 2);
        add(gates, "gu_m2", 2);
        add(gates, "gu_m2x16", 2);
        if (m == 3) {
            add(gates, "gu_m3", 3);
            add(gates, "gu_m3x16", 3);
        }
    }
}

static void encode_gate(id<MTLComputeCommandEncoder> enc, const Variant& v, Buffer x, Buffer dst,
                        const ink::MetalNvfp4Weight& gate, const ink::MetalNvfp4Weight& up, uint32_t m) {
    const bool serial = v.method == Method::Serial;
    const uint32_t width = v.method == Method::SG8 ? 32 : 4;
    ink::MgNvfp4GateUpParams args{serial ? 1u : m, gate.N, gate.K, gate.gscale, up.gscale};
    [enc setComputePipelineState:v.pso];
    [enc setBuffer:gate.fp4 offset:0 atIndex:1];
    [enc setBuffer:gate.sc offset:0 atIndex:2];
    [enc setBuffer:up.fp4 offset:0 atIndex:3];
    [enc setBuffer:up.sc offset:0 atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:6];
    const auto grid = MTLSizeMake((gate.N+width-1)/width, v.rows ? (m+v.rows-1)/v.rows : 1, 1);
    for (uint32_t i = 0; i < (serial ? m : 1u); ++i) {
        [enc setBuffer:x offset:i * gate.K * 2ull atIndex:0];
        [enc setBuffer:dst offset:i * gate.N * 2ull atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static constexpr uint16_t marker = 0x7fc1;
static constexpr size_t guard = 128;

static void measure(auto* p, const char* op, const ink::MetalNvfp4Weight& w, const Input& x,
                    int m, int selected, Pipeline fp32, int samples, const ink::MetalNvfp4Weight* up = nullptr) {
    if (x.captured != m || x.cols != w.K || !w.is_int4 || w.K % 256 || !w.N ||
        !p->int4_psos.p_gemv1 || !p->int4_psos.p_gemvm[m] || !p->int4_psos.p_linear_sg8)
        throw std::runtime_error("expected INT4 verification weights");
    const auto stock = p->int4_psos.p_linear_sg8;
    std::vector<Variant> variants;
    if (up) {
        if (!up->is_int4 || up->N != w.N || up->K != w.K || !p->int4_psos.p_gu1 ||
            !p->int4_psos.p_gum[m] || (m >= 4 && !p->int4_psos.p_gate_up_sg8_2p))
            throw std::runtime_error("expected matching INT4 gate and up projections");
        variants = {{"serial", p->int4_psos.p_gu1, Method::Serial},
                    {"multi", p->int4_psos.p_gum[m], Method::Multi}};
        if (m >= 4) variants.push_back({"sg8", p->int4_psos.p_gate_up_sg8_2p, Method::SG8});
        variants.insert(variants.end(), gates.begin(), gates.end());
    } else {
        variants = {{"serial", p->int4_psos.p_gemv1, Method::Serial}, {"multi", stock, Method::Multi}};
        if (m >= 4) {
            variants.push_back({"sg8", stock, Method::SG8});
            variants.push_back({"fp32", fp32, Method::SG8});
            for (int s : {1, 2, 4, 8})
                if (s != p->choose_sg8_splits((w.N + 31u) / 32u, w.K))
                    variants.push_back({"fp32_" + std::to_string(s), fp32, Method::SG8, 0, 1, s});
        }
        variants.insert(variants.end(), exact.begin(), exact.end());
    }
    size_t n = size_t(m) * w.N;
    Buffer dst = p->alloc_shared((n + guard)*2);
    auto out = static_cast<uint16_t*>(dst.contents);
    std::vector<uint16_t> ref;
    auto run = [&](Variant& v, int repeats) {
        const bool linear_sg8 = !up && v.method == Method::SG8;
        p->int4_psos.p_linear_sg8 = linear_sg8 ? v.pso : stock;
        p->linear_multi_m_max = v.method == Method::Multi ? 8 : 3;
        p->sg8_mode = v.splits;
        auto before = p->light_linear_sg8_calls;
        auto cb = [p->queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        for (int r = 0; r < repeats; ++r) {
            if (up) {
                encode_gate(enc, v, x.data, dst, w, *up, m);
                continue;
            }
            if (v.method == Method::Multi || linear_sg8) {
                p->encode_linear(enc, m, x.data, w, dst);
                continue;
            }
            ink::MgNvfp4GemvParams gp{v.rows ? uint32_t(m) : 1u, w.N, w.K, w.gscale};
            [enc setComputePipelineState:v.pso];
            [enc setBuffer:w.fp4 offset:0 atIndex:1];
            [enc setBuffer:w.sc offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            if (v.rows) {
                [enc setBuffer:x.data offset:0 atIndex:0];
                [enc setBuffer:dst offset:0 atIndex:3];
                auto grid = MTLSizeMake((w.N + 4*v.cols - 1)/(4*v.cols), (m + v.rows - 1)/v.rows, 1);
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                continue;
            }
            for (int i = 0; i < m; ++i) {
                [enc setBuffer:x.data offset:i * w.K * 2ull atIndex:0];
                [enc setBuffer:dst offset:i * w.N * 2ull atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error(cb.error ? cb.error.localizedDescription.UTF8String : "GPU failure");
        if (p->light_linear_sg8_calls - before != (linear_sg8 ? repeats : 0u))
            throw std::runtime_error("unexpected SG8 dispatch count");
        if (!std::all_of(out+n, out+n+guard, [](uint16_t v){return v == marker;}))
            throw std::runtime_error("output overrun");
        return (cb.GPUEndTime - cb.GPUStartTime)*1e6 / repeats;
    };

    for (auto& v : variants) {
        std::fill_n(out, n+guard, marker);
        run(v, 1);
        if (v.method == Method::Serial) ref.assign(out, out+n);
        size_t changed = 0, selected_changed = 0;
        double norm = 0, err = 0, peak = 0;
        for (size_t i = 0; i < n; ++i) {
            double a = ink::mg_bf16_bits_to_f32(ref[i]), b = ink::mg_bf16_bits_to_f32(out[i]);
            if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("missing or nonfinite output");
            changed += ref[i] != out[i];
            selected_changed += i/w.N == size_t(selected) && ref[i] != out[i];
            norm += a*a;
            err += (a-b)*(a-b);
            peak = std::max(peak, std::abs(a-b));
        }
        const auto splits = up || v.method != Method::SG8 ? 1 : p->choose_sg8_splits((w.N+31u)/32u, w.K);
        std::cout << target_layer << ',' << op << ',' << m << ',' << w.N << ',' << w.K << ','
                  << v.name << ',' << splits << ',' << changed << ',' << selected_changed << ','
                  << peak << ',' << std::sqrt(err / std::max(norm, 1e-30)) << '\n';
        if ((v.rows || v.method == Method::Multi) && changed) throw std::runtime_error("mismatch in " + v.name);
    }
    if (samples) {
        for (int i = -2; i < samples; ++i) {
            for (int j = 0, k = int(variants.size()); j < k; ++j) @autoreleasepool {
                auto& v = variants[((i+2)/2 + (i%2 ? k-1-j : j)) % k];
                double us = run(v, 16);
                if (!(us > 0)) throw std::runtime_error("invalid timing");
                if (i >= 0) std::cerr << "gpu_us," << target_layer << ',' << op << ',' << m << ','
                                      << v.name << ',' << i << ',' << us << '\n';
            }
        }
    }
    p->int4_psos.p_linear_sg8 = stock;
    p->sg8_mode = -1;
    p->linear_multi_m_max = 3;
}

static void replay(const char* path, const char* lib, int samples, const char* tiles) {
    ink::MuseGlimmerModel model;
    int prompt, pos, m, selected;
    if (!(std::cin >> prompt >> pos >> m >> selected) || prompt < 1 || pos < prompt ||
        m < 2 || m > 8 || selected < 0 || selected >= m || pos > 65536-m || samples < 0 || samples > 1000)
        throw std::runtime_error("invalid replay header or sample count");
    model.load(path, 65536, 2048, 1);
    auto* p = ink::MgTestAccess::impl(model);
    if (target_layer < 0 || target_layer >= model.cfg.num_hidden_layers ||
        p->prepack_eff != ink::MgPrepackMode::Off || p->linear_multi_m_max != 3 ||
        p->sg8_mode != -1 || (p->verify_v2_min_m && p->verify_v2_min_m <= 8))
        throw std::runtime_error("requires a valid layer and stock m3_ultra dispatch");
    std::vector<int32_t> tokens(pos + m);
    for (auto& t : tokens)
        if (!(std::cin >> t) || t < 0 || t >= model.cfg.vocab_size)
            throw std::runtime_error("invalid token");
    std::string extra;
    if (std::cin >> extra) throw std::runtime_error("extra tokens");
    const auto& layer = p->layers[target_layer];
    copy_bf16 = p->p_copy_bf16;
    auto add = [&](const char* stage, uint32_t k) {
        inputs.push_back({stage, k, p->alloc_shared(2ull*m*k)});
    };
    add("attention", layer.o_proj.K);
    add("swiglu", layer.mlp_down_proj.K);
    add("norm", layer.q_proj.K);
    add("mlp_input", layer.mlp_gate_proj.K);
    model.reset_cache();
    model.forward_and_greedy(tokens.data(), prompt, 0);
    for (int i = prompt; i < pos+m; ++i) {
        if (i >= pos) row = i - pos;
        model.forward_and_greedy(&tokens[i], 1, i);
    }
    row = -1;
    if (tiles) load_exact(p->dev, tiles, m);
    auto fp32 = mg_wave16_pso(p, lib, "mg_w17_linear_fp32");
    std::cout << "layer,op,m,n,k,variant,splits,changed,selected_changed,max_abs,relative_l2\n";
    measure(p, "o", layer.o_proj, inputs[0], m, selected, fp32, samples);
    measure(p, "down", layer.mlp_down_proj, inputs[1], m, selected, fp32, samples);
    measure(p, "q", layer.q_proj, inputs[2], m, selected, fp32, samples);
    measure(p, "gate", layer.mlp_gate_proj, inputs[3], m, selected, fp32, samples);
    if (!gates.empty())
        measure(p, "swiglu", layer.mlp_gate_proj, inputs[3], m, selected, fp32, samples, &layer.mlp_up_proj);
}

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            if (argc < 5 || argc > 6)
                throw std::runtime_error("usage: mg_projection MODEL FP32.metallib LAYER SAMPLES [EXACT.metallib] < replay");
            target_layer = std::stoi(argv[3]);
            replay(argv[1], argv[2], std::stoi(argv[4]), argc == 6 ? argv[5] : nullptr);
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n';
            return 1;
        }
    }
}
