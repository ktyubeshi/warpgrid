// Offline layer-zero INT4 projection experiment. The application never
// loads either experimental metallib. Do not link this TU with model.o.
#include "models/muse_glimmer/metal/model.mm"
#include "mg_wave16_pso.hpp"
#include <iostream>
#include <iomanip>

namespace {
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Command = id<MTLCommandBuffer>;

void finish(Command cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted)
        throw std::runtime_error(cb.error ? cb.error.localizedDescription.UTF8String : "GPU failed");
}

// The first projection depends only on the token embedding and first RMS.
void prepare(auto* p, const ink::MuseGlimmerConfig& cfg, const int32_t* ids, uint32_t m) {
    std::memcpy(p->d_tokens.contents, ids, m*sizeof(int32_t));
    const uint32_t d = cfg.hidden_size;
    auto cb = [p->queue commandBuffer];
    auto enc = [cb computeCommandEncoder];
    const auto& embed = p->embed_tokens;
    ink::MgEmbedParams ep{m,d,(uint32_t)cfg.vocab_size,embed.gscale,cfg.rms_norm_eps};
    [enc setComputePipelineState:(embed.is_int4 ? p->int4_psos.p_embed : p->p_embed)];
    [enc setBuffer:p->d_tokens offset:0 atIndex:0];
    [enc setBuffer:embed.fp4 offset:0 atIndex:1];
    [enc setBuffer:embed.sc offset:0 atIndex:2];
    [enc setBuffer:p->d_hidden offset:0 atIndex:3];
    [enc setBytes:&ep length:sizeof(ep) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(m,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    ink::MgRmsNormParams rp{m,d,cfg.rms_norm_eps,1u,1u};
    [enc setComputePipelineState:p->p_rms];
    [enc setBuffer:p->d_hidden offset:0 atIndex:0];
    [enc setBuffer:p->layers[0].input_layernorm offset:0 atIndex:1];
    [enc setBuffer:p->d_norm offset:0 atIndex:2];
    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(m,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [enc endEncoding];
    finish(cb);
}

void run(const char* path, const char* residual, const char* fp32) {
    int prompt, pos, m, row;
    if (!(std::cin >> prompt >> pos >> m >> row) || prompt < 1 || pos < prompt ||
        m < 4 || m > 8 || row < 0 || row >= m || pos > 65536-m)
        throw std::runtime_error("expected Wave 15 input with width 4..8");
    ink::MuseGlimmerModel model;
    model.load(path, 4096, 2048, 1);
    auto* p = ink::MgTestAccess::impl(model);
    const auto& cfg = model.cfg;
    const auto& layer = p->layers[0];
    const uint32_t q = cfg.num_attention_heads*cfg.head_dim;
    const uint32_t k = cfg.num_key_value_heads*cfg.head_dim;
    if (!layer.q_proj.is_int4 || !p->int4_psos.p_qkvg_sg8 ||
        p->prepack_eff != ink::MgPrepackMode::Off || p->sg8_mode != -1 ||
        p->linear_multi_m_max != 3 || !p->qkvg_fused_reduce_enabled ||
        !p->p_qkvg_splitk_reduce || !p->int4_psos.p_qkvgm[m])
        throw std::runtime_error("requires INT4 and stock m3_ultra SG8 dispatch");
    int32_t ids[8];
    for (int i = 0; i < pos+m; ++i) {
        int32_t token;
        if (!(std::cin >> token) || token < 0 || token >= cfg.vocab_size)
            throw std::runtime_error("invalid token");
        if (i >= pos) ids[i-pos] = token;
    }
    std::string extra;
    if (std::cin >> extra) throw std::runtime_error("extra tokens");

    Pipeline baseline = p->int4_psos.p_qkvg_sg8;
    Pipeline corrected = mg_wave16_pso(p, residual, "mg_w16_qkvg_residual");
    Pipeline full = mg_wave16_pso(p, fp32, "mg_w16_qkvg_fp32");
    struct Variant {
        const char* name;
        Pipeline pso;
        int mode;
        bool multi = false;
    };
    const Variant variants[] = {
        {"sg8",baseline,-1}, {"residual",corrected,-1}, {"fp32",full,-1},
        {"multi",baseline,-1,true}, {"fp32_1",full,1}, {"fp32_2",full,2},
        {"fp32_8",full,8}, {"sg8_8",baseline,8}
    };
    const char* parts[] = {"q","k","v","gate"};
    const uint32_t dims[] = {q,k,k,q};
    const Buffer outputs[] = {p->d_q,p->d_k,p->d_v,p->d_gate};
    const size_t stride = size_t(m)*2*(q+k);
    Buffer ref = p->alloc_shared(stride*2), got = p->alloc_shared(stride*2);
    auto dispatch = [&](int n, int repeats) {
        auto cb = [p->queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        for (int r = 0; r < repeats; ++r)
            p->encode_qkvg(enc, n, layer, q, k, cfg.hidden_size);
        [enc endEncoding];
        finish(cb);
        return (cb.GPUEndTime-cb.GPUStartTime)*1e6/repeats;
    };
    auto copy = [&](Buffer dst, int start, int n) {
        auto cb = [p->queue commandBuffer];
        auto blit = [cb blitCommandEncoder];
        size_t base = 0;
        for (int i = 0; i < 4; ++i) {
            [blit copyFromBuffer:outputs[i] sourceOffset:0 toBuffer:dst
                destinationOffset:2*(base + start*dims[i]) size:2*n*dims[i]];
            base += m*dims[i];
        }
        [blit endEncoding];
        finish(cb);
    };
    for (int i = 0; i < m; ++i) {
        prepare(p, cfg, ids+i, 1);
        dispatch(1,1);
        copy(ref,i,1);
    }
    prepare(p, cfg, ids, m);
    auto select = [&](int v) {
        p->int4_psos.p_qkvg_sg8 = variants[v].pso;
        p->sg8_mode = variants[v].mode;
        p->linear_multi_m_max = variants[v].multi ? 8 : 3;
        return variants[v].multi ? 1u :
            p->choose_sg8_splits(2*((q+31)/32+(k+31)/32), cfg.hidden_size);
    };
    std::cout << std::setprecision(10);
    for (int v = 0; v < 8; ++v) {
        const auto splits = select(v);
        const auto before = p->light_qkvg_sg8_calls;
        const auto reduces = p->light_qkvg_fused_reduce_calls;
        dispatch(m,1);
        if (p->light_qkvg_sg8_calls-before != (!variants[v].multi) ||
            p->light_qkvg_fused_reduce_calls-reduces != (!variants[v].multi && splits > 1))
            throw std::runtime_error("unexpected projection dispatch");
        copy(got,0,m);
        size_t base = 0;
        for (int i = 0; i < 4; ++i) {
            for (int t = 0; t < m; ++t) {
                double err = 0, norm = 0, peak = 0;
                int changed = 0;
                for (uint32_t j = 0; j < dims[i]; ++j, ++base) {
                    double a = ink::mg_bf16_bits_to_f32(static_cast<const uint16_t*>(ref.contents)[base]);
                    double b = ink::mg_bf16_bits_to_f32(static_cast<const uint16_t*>(got.contents)[base]);
                    if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("nonfinite");
                    changed += a != b;
                    err += (a-b)*(a-b);
                    norm += a*a;
                    peak = std::max(peak,std::abs(a-b));
                }
                std::cout << "error," << variants[v].name << ',' << parts[i] << ',' << t << ','
                          << dims[i] << ',' << changed << ',' << peak << ',' << err << ',' << norm << '\n';
            }
        }
        dispatch(m,8);
    }
    // Balanced order, each variant occupies each position once per block.
    const int order[] = {0,1,7,2,6,3,5,4};
    for (int pair = 0; pair < 24; ++pair) {
        for (int x : order) {
            @autoreleasepool {
                int v = (x+pair)%8;
                const auto splits = select(v);
                double us = dispatch(m,32);
                if (!(us > 0) || !std::isfinite(us)) throw std::runtime_error("GPU clock unavailable");
                std::cout << "time," << variants[v].name << ',' << pair << ',' << us << ','
                          << splits << '\n';
            }
        }
    }
}
}

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            if (argc != 4) throw std::runtime_error("usage: mg_wave16 MODEL RESIDUAL_LIB FP32_LIB < row");
            run(argv[1],argv[2],argv[3]);
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n';
            return 1;
        }
    }
}
