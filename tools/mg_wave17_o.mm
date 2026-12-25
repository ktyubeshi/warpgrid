// Standalone teacher-forced O and residual diagnostic. Never link model.o here.
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Encoder = id<MTLComputeCommandEncoder>;

static void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

enum Stage : unsigned { Attn, Skip, O, Post, Norm, Count };
static constexpr const char* names[] = {"attention", "residual_in", "o", "post_attention", "mlp_input"};
struct Route {
    Pipeline pso = nil;
    unsigned splits = 0, calls = 0;
    void record(Pipeline pipe, unsigned n) {
        require(pipe && n && (!calls || (pso == pipe && splits == n)), "missing or inconsistent projection route");
        pso = pipe;
        splits = n;
        ++calls;
    }
};
struct Snapshot {
    Buffer data = nil;
    unsigned cols = 0, rows = 0;
    const uint16_t* row(unsigned i) const {
        require(i < rows, "missing row");
        return static_cast<const uint16_t*>(data.contents) + size_t(i) * cols;
    }
};
struct Attention { const char* kernel; unsigned splits; };
struct Layer {
    std::array<Snapshot, Count> stages;
    std::vector<Attention> attn;
    Route o;
};
struct Frame {
    std::vector<Layer> layers;
    std::vector<float> logits;
    Route lm;
    double gpu_us = 0;
};

// Track actual materialized logits and per-row attention in the small-width
// diagnostic without recording raw text, token IDs or activations.
struct ThreeTrace {
    Route lm;
    std::vector<Attention> attn;
};
static ThreeTrace* three_trace;

static Pipeline copy_bf16;
static Frame* frame;
static Layer* current_layer;
static Route* projection;
static unsigned offset_row, block_rows;
static std::function<void(std::string_view)> o_switch;
static Pipeline expected_o;
static unsigned observed;

static void copy(Encoder enc, Buffer src, Buffer dst, unsigned count, size_t offset = 0) {
    require(src && dst && copy_bf16 && count && count % 4 == 0 && src.length >= count * 2ull &&
            dst.length >= offset + count * 2ull, "invalid BF16 copy");
    [enc setComputePipelineState:copy_bf16];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst offset:offset atIndex:1];
    [enc setBytes:&count length:sizeof(count) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((count + 1023) / 1024, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void parity_capture(Encoder enc, int layer, const char* stage, Buffer src, unsigned cols) {
    if (!frame || layer < 0) return;
    Layer& l = frame->layers.at(layer);
    std::string_view name(stage);
    if (name == "norm") {
        current_layer = l.stages[O].data ? &l : nullptr;
        projection = current_layer ? &l.o : nullptr;
    }
    if (o_switch) o_switch(name);
    if (!current_layer) return;
    for (unsigned i = 0; i < Count; ++i) {
        if (name != names[i]) continue;
        auto& x = l.stages[i];
        require(x.cols == cols && x.rows == offset_row, "unexpected capture shape or order");
        copy(enc, src, x.data, block_rows * cols, offset_row * 2ull * cols);
        x.rows += block_rows;
        break;
    }
}

// Called next to the actual bindings, including after optional PSO substitution.
static void mg_o_dispatch(Pipeline pso, unsigned splits) {
    if (expected_o) {
        require(pso == expected_o, "O override inactive in full replay");
        ++observed;
    }
    if (projection) projection->record(pso, splits);
}
static void mg_o_lm(Pipeline pso) {
    if (frame) frame->lm.record(pso, 1);
    if (three_trace) three_trace->lm.record(pso, 1);
}
static void mg_o_attention(unsigned rows, const char* kernel, unsigned splits) {
    if (three_trace) three_trace->attn.insert(three_trace->attn.end(), rows, {kernel, splits});
    if (current_layer) current_layer->attn.insert(current_layer->attn.end(), rows, {kernel, splits});
}

#define WARPGRID_MG_PARITY_PROBE
#define WARPGRID_MG_O_REPLAY
#include "models/muse_glimmer/metal/model.mm"
#include "mg_wave16_pso.hpp"

using Model = ink::MuseGlimmerModel;
using Impl = std::remove_pointer_t<decltype(ink::MgTestAccess::impl(std::declval<Model&>()))>;
static Pipeline fp32, add_bf16;
static bool failed;

struct Input {
    unsigned prompt, pos, m, selected;
    std::vector<int32_t> tokens;
    std::vector<unsigned> layers;
};

static unsigned number(std::string_view s) {
    unsigned n = 0;
    auto [end, ec] = std::from_chars(s.data(), s.data()+s.size(), n);
    require(!s.empty() && ec == std::errc{} && end == s.data()+s.size(), "invalid integer argument");
    return n;
}

static void load_input(Input& in, Model& model, std::string_view layers) {
    const auto& cfg = model.cfg;
    require((std::cin >> in.prompt >> in.pos >> in.m >> in.selected) && in.prompt > 0 &&
            in.prompt <= in.pos && in.m >= 1 && (in.m <= 8 || in.m == 16) &&
            in.selected < in.m && in.pos <= 65536 - in.m, "invalid replay header");
    in.tokens.resize(in.pos + in.m);
    for (auto& t : in.tokens)
        require((std::cin >> t) && t >= 0 && t < cfg.vocab_size, "invalid replay token");
    std::string extra;
    require(!(std::cin >> extra), "unexpected extra input");
    unsigned count = cfg.num_hidden_layers;
    if (layers == "all") {
        for (unsigned i = 0; i < count; ++i) in.layers.push_back(i);
    } else {
        while (true) {
            auto comma = layers.find(',');
            auto l = number(layers.substr(0, comma));
            require(l < count && std::find(in.layers.begin(), in.layers.end(), l) == in.layers.end(),
                    "invalid or duplicate layer");
            in.layers.push_back(l);
            if (comma == std::string_view::npos) break;
            layers.remove_prefix(comma+1);
        }
    }
}

static void allocate(Impl* p, Layer& l, unsigned m, unsigned k, unsigned d, bool full) {
    for (unsigned i = full ? Attn : O; i < Count; ++i) {
        auto& x = l.stages[i];
        x.cols = i == Attn ? k : d;
        x.data = p->alloc_shared(2ull * m * x.cols);
        std::fill_n(static_cast<uint16_t*>(x.data.contents), m * x.cols, uint16_t(0x7fc1));
    }
}

static double submit(Impl* p, auto encode) {
    @autoreleasepool {
        auto cb = [p->queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        require(enc != nil, "cannot create command encoder");
        encode(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        require(cb.status == MTLCommandBufferStatusCompleted, "Metal command failed");
        const double us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
        require(us > 0 && std::isfinite(us), "invalid GPU time");
        return us;
    }
}

static const char* o_name(Impl* p, const Route& r, unsigned m) {
    auto& b = p->int4_psos;
    require(r.pso && r.calls, "unobserved O dispatch");
    if (r.pso == fp32) return "mg_w17_linear_fp32";
    if (r.pso == b.p_gemv1) return "mg_nvfp4_gemv_t1";
    if (r.pso == b.p_three_row) return "mg_exact_int4_m3n2x8";
    if (r.pso == b.p_three_row_1sg) return "mg_exact_int4_m3n2_1sg";
    if (m <= 8 && r.pso == b.p_gemvm[m]) return "mg_nvfp4_gemv_multi_m";
    if (r.pso == b.p_linear_sg8) return "mg_nvfp4_linear_sg8";
    if (r.pso == b.p_linear_v2_sg16) return "mg_nvfp4_linear_v2_sg16";
    throw std::runtime_error("unexpected O pipeline");
}

static const char* lm_name(Impl* p, const Route& r, unsigned m) {
    auto& b = p->int4_psos;
    require(r.pso && r.calls, "unobserved LM dispatch");
    if (r.pso == b.p_lm1) return "mg_nvfp4_lm_head_softcap_t1";
    if (r.pso == b.p_three_lm) return "mg_exact_int4_lm_m3n2x8";
    if (m <= 8 && r.pso == b.p_lmm[m]) return "mg_nvfp4_lm_head_softcap_multi_m";
    if (r.pso == b.p_lm_sg8) return "mg_nvfp4_lm_head_sg8";
    if (r.pso == b.p_lm_bn64_sg8) return "mg_nvfp4_lm_head_bn64_sg8";
    if (r.pso == b.p_lm_v2_sg16) return "mg_nvfp4_lm_head_v2_sg16";
    if (r.pso == b.p_lm_mpp32) return "mg_nvfp4_lm_head_mpp32";
    throw std::runtime_error("unexpected LM pipeline");
}

static Frame run_full(Model& model, Impl* p, const Input& in, unsigned block, bool fp32_o = false) {
    Frame out;
    unsigned v = model.cfg.vocab_size;
    out.layers.resize(model.cfg.num_hidden_layers);
    out.logits.resize(size_t(in.m) * v);
    for (auto l : in.layers) {
        const auto& w = p->layers[l].o_proj;
        allocate(p, out.layers[l], in.m, w.K, w.N, true);
    }
    model.reset_cache();
    model.forward_and_greedy(in.tokens.data(), in.prompt, 0);
    for (unsigned i = in.prompt; i < in.pos; ++i)
        model.forward_and_greedy(&in.tokens[i], 1, i);
    const auto stock = p->int4_psos.p_linear_sg8;
    if (fp32_o) {
        require(block >= 4 && block <= 8 && fp32 && stock && stock != fp32, "invalid FP32 override");
        expected_o = fp32;
        observed = 0;
        o_switch = [p, stock](std::string_view name) {
            if (name == "attention") p->int4_psos.p_linear_sg8 = fp32;
            if (name == "o") p->int4_psos.p_linear_sg8 = stock;
        };
    }
    frame = &out;
    block_rows = block;
    for (offset_row = 0; offset_row < in.m; offset_row += block) {
        std::memcpy(p->d_tokens.contents, &in.tokens[in.pos + offset_row], block * sizeof(int32_t));
        out.gpu_us += submit(p, [&](Encoder enc) {
            p->encode_forward_single_slot_enc(enc, model.cfg, block, in.pos + offset_row, 0,
                                              ink::MgOutputNeed::AllLogits);
        });
        std::memcpy(&out.logits[size_t(offset_row)*v], p->d_logits_f32.contents, size_t(block)*v*sizeof(float));
    }
    frame = nullptr;
    current_layer = nullptr;
    if (fp32_o) {
        expected_o = nil;
        o_switch = {};
        require(p->int4_psos.p_linear_sg8 == stock && observed == out.layers.size(),
                "incomplete O replacement or restoration");
    }
    projection = nullptr;
    require(out.lm.calls == in.m / block, "unexpected LM dispatch count");
    lm_name(p, out.lm, in.m);
    if (block == 16) require(out.lm.pso == p->int4_psos.p_lm_v2_sg16, "expected SG16 LM");
    for (auto l : in.layers) {
        auto& layer = out.layers[l];
        require(layer.o.calls == in.m / block && layer.attn.size() == in.m, "missing layer dispatch");
        o_name(p, layer.o, in.m);
        if (block == 16) require(layer.o.pso == p->int4_psos.p_linear_v2_sg16, "expected SG16 O");
        for (auto& x : layer.stages) require(x.rows == in.m, "incomplete activation capture");
    }
    return out;
}

enum class Method { Serial, Stock, Separate, RoundAdd, FuseReduce, Multi, OneSplit, FP32 };
struct Trial {
    Method method;
    const char* name;
    Layer outputs;
    std::vector<double> timings;
    bool deferred = false;
    Trial(Method m, const char* n) : method(m), name(n) {}
    double median() {
        std::sort(timings.begin(), timings.end());
        size_t i = timings.size() / 2;
        return (timings[i] + timings[(timings.size()-1)/2]) / 2;
    }
};

static void serial_o(Impl* p, Encoder enc, const ink::MetalNvfp4Weight& w, Buffer x, unsigned m) {
    auto pso = p->int4_psos.p_gemv1;
    ink::MgNvfp4GemvParams gp{1u, w.N, w.K, w.gscale};
    [enc setComputePipelineState:pso];
    [enc setBuffer:w.fp4 offset:0 atIndex:1];
    [enc setBuffer:w.sc offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
    for (unsigned r = 0; r < m; ++r) {
        mg_o_dispatch(pso, 1u);
        [enc setBuffer:x offset:r * 2ull * w.K atIndex:0];
        [enc setBuffer:p->d_sub_out offset:r * 2ull * w.N atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static void rms(Impl* p, Encoder enc, unsigned m, unsigned d, float eps, Buffer src, Buffer weight) {
    ink::MgRmsNormParams rp{m, d, eps, 1u, 1u};
    [enc setComputePipelineState:p->p_rms];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:weight offset:0 atIndex:1];
    [enc setBuffer:p->d_norm offset:0 atIndex:2];
    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void isolate(Model& model, Impl* p, const Input& in, unsigned l, const Layer& frozen,
                    Trial& trial, bool capture) {
    const auto& cfg = model.cfg;
    const auto& lw = p->layers[l];
    const auto& w = lw.o_proj;
    const unsigned m = in.m, d = w.N;
    const auto method = trial.method;
    const auto stock = p->int4_psos.p_linear_sg8;
    if (method == Method::FP32) p->int4_psos.p_linear_sg8 = fp32;
    if (method == Method::Multi) p->linear_multi_m_max = 8;
    if (method == Method::OneSplit) p->sg8_mode = 1;
    p->splitk_norm_fusion_enabled = method == Method::FuseReduce;

    Route dispatch;
    projection = &dispatch;
    Impl::DeferredSplitK def{};
    const double us = submit(p, [&](Encoder enc) {
        copy(enc, frozen.stages[Skip].data, p->d_hidden, m * d);
        auto x = frozen.stages[Attn].data;
        if (method == Method::Serial) serial_o(p, enc, w, x, m);
        else p->encode_linear(enc, m, x, w, p->d_sub_out, Impl::LinearCaller::TargetOProj,
                              lw.o_proj_bf16, &def, nullptr, true);
        if (method == Method::RoundAdd) {
            // Intentionally round the normalized branch to BF16 before the add.
            // Only consume the residual write from the existing add kernel.
            // Its uncentered norm is discarded. Recompute from the saved BF16.
            rms(p, enc, m, d, cfg.post_norm_eps, p->d_sub_out, lw.post_attention_layernorm);
            ink::MgDf2AddRmsParams rp{m, d, cfg.rms_norm_eps, 1.f};
            [enc setComputePipelineState:add_bf16];
            [enc setBuffer:p->d_norm offset:0 atIndex:0];
            [enc setBuffer:p->d_hidden offset:0 atIndex:1];
            [enc setBuffer:lw.pre_feedforward_layernorm offset:0 atIndex:2];
            [enc setBuffer:p->d_mlp_act offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            p->encode_post_norm_epilogue(enc, cfg, m, d, def, lw.post_attention_layernorm,
                                         method != Method::Separate, 1u, lw.pre_feedforward_layernorm,
                                         false, 0u);
        }
        if (method == Method::Separate || method == Method::RoundAdd)
            rms(p, enc, m, d, cfg.rms_norm_eps, p->d_hidden, lw.pre_feedforward_layernorm);
    });
    projection = nullptr;
    p->splitk_norm_fusion_enabled = false;
    p->int4_psos.p_linear_sg8 = stock;
    p->linear_multi_m_max = 3;
    p->sg8_mode = -1;
    require(dispatch.calls == (method == Method::Serial ? m : 1), "missing isolated dispatch");
    require(def.deferred == (method == Method::FuseReduce), "unexpected split reduction route");
    if (method == Method::FP32) require(dispatch.pso == fp32, "FP32 substitute inactive");
    if (method == Method::Multi) require(m <= 8 && dispatch.pso == p->int4_psos.p_gemvm[m], "Multi-M inactive");
    if (method == Method::OneSplit) require(dispatch.pso == stock && dispatch.splits == 1, "split override inactive");
    if (capture) {
        auto& out = trial.outputs;
        out.o = dispatch;
        trial.deferred = def.deferred;
        allocate(p, out, m, w.K, d, false);
        // Fused reduction does not materialize O. Never read stale d_sub_out.
        submit(p, [&](Encoder enc) {
            for (unsigned i = def.deferred ? Post : O; i < Count; ++i) {
                auto& s = out.stages[i];
                copy(enc, i == O ? p->d_sub_out : i == Post ? p->d_hidden : p->d_norm, s.data, m*d);
                s.rows = m;
            }
        });
    } else {
        const auto& r = trial.outputs.o;
        require(dispatch.pso == r.pso && dispatch.splits == r.splits, "dispatch changed between samples");
        trial.timings.push_back(us);
    }
}

static std::vector<Trial> run_trials(Model& model, Impl* p, const Input& in, unsigned l,
                                     const Layer& frozen, const Route& stock, unsigned samples) {
    std::vector<Trial> trials{
        {Method::Serial, "serial"}, {Method::Stock, "stock"},
        {Method::Separate, "separate_norm"}, {Method::RoundAdd, "separate_add_bf16"}
    };
    if (stock.splits > 1 && p->p_splitk_post_pre)
        trials.emplace_back(Method::FuseReduce, "fused_reduce");
    if (in.m >= 4 && in.m <= 8) {
        require(stock.pso == p->int4_psos.p_linear_sg8, "expected stock SG8");
        trials.emplace_back(Method::Multi, "multi");
        if (stock.splits > 1) trials.emplace_back(Method::OneSplit, "sg8_one_split");
        trials.emplace_back(Method::FP32, "sg8_fp32");
    }
    for (auto& t : trials) {
        isolate(model, p, in, l, frozen, t, true);
        const auto& r = t.outputs.o;
        if (t.method != Method::Serial && t.method != Method::Multi &&
            t.method != Method::OneSplit && t.method != Method::FP32)
            require(r.pso == stock.pso && r.splits == stock.splits, "isolated O differs from bound full pipeline");
        if (t.method == Method::FP32) require(r.splits == stock.splits, "FP32 split count changed");
    }
    for (unsigned i = 0; i < samples; ++i) {
        for (size_t j = 0, n = trials.size(); j < n; ++j) {
            size_t k = (i/2 + (i%2 ? n-1-j : j)) % n;
            isolate(model, p, in, l, frozen, trials[k], false);
        }
    }
    return trials;
}

struct Stats {
    unsigned changed = 0, bad_ref = 0, bad_test = 0;
    double peak = 0, l2 = 0, ref_l2 = 0;
    double error() const { return ref_l2 == 0 ? l2 : l2 / ref_l2; }
};

static float value(float x) { return x; }
static float value(uint16_t x) { return ink::mg_bf16_bits_to_f32(x); }

template<class T>
static Stats compare(const T* a, const T* b, unsigned count) {
    Stats s;
    for (unsigned i = 0; i < count; ++i) {
        double x = value(a[i]), y = value(b[i]);
        s.changed += std::memcmp(a+i, b+i, sizeof(T)) != 0;
        s.bad_ref += !std::isfinite(x);
        s.bad_test += !std::isfinite(y);
        if (!std::isfinite(x) || !std::isfinite(y)) continue;
        double d = x-y;
        s.peak = std::max(s.peak, std::abs(d));
        s.l2 += d*d;
        s.ref_l2 += x*x;
    }
    s.l2 = std::sqrt(s.l2);
    s.ref_l2 = std::sqrt(s.ref_l2);
    if (s.bad_ref || s.bad_test) s.l2 = s.ref_l2 = s.peak = NAN;
    return s;
}

struct Top {
    unsigned arg = 0;
    double first = -INFINITY, second = -INFINITY;
    double gap() const { return first-second; }
};

static Top top_two(const float* x, unsigned count) {
    Top t;
    for (unsigned i = 0; i < count; ++i) {
        if (x[i] > t.first) {
            t.second = t.first;
            t.first = x[i];
            t.arg = i;
        } else if (x[i] > t.second) {
            t.second = x[i];
        }
    }
    return t;
}

static void header() {
    std::cout << std::setprecision(10)
        << "m,start,selected,row,is_selected,input_pos,prediction_pos,generated_1,layer,stage,reference,variant,"
           "attention,kv_splits,o_pso,o_splits,o_calls,o_weight,o_accumulator,epilogue,lm_pso,"
           "elements,changed,first_changed,max_abs,abs_l2,ref_l2,l2_error,l2_mode,nonfinite_ref,nonfinite_test,"
           "gpu_us,samples,top1_ref,top2_ref,gap_ref,top1_test,top2_test,gap_test,flip,first_flip\n";
}

static void prefix(const Input& in, unsigned row, int l, const char* stage,
                   const char* reference, const char* variant) {
    const unsigned pos = in.pos + row;
    std::cout << in.m << ',' << in.pos << ',' << in.selected << ',' << row << ',' << (row == in.selected)
              << ',' << pos << ',' << pos+1 << ',' << pos+2-in.prompt << ',' << l << ',' << stage
              << ',' << reference << ',' << variant << ',';
}

static void emit(const Stats& s, unsigned n, bool& changed, double us, unsigned samples) {
    bool invalid = s.bad_ref || s.bad_test;
    failed |= invalid;
    std::cout << n << ',' << s.changed << ',' << (s.changed && !changed) << ',' << s.peak << ',' << s.l2
              << ',' << s.ref_l2 << ',' << s.error() << ','
              << (invalid ? "invalid" : s.ref_l2 == 0 ? "absolute" : "relative")
              << ',' << s.bad_ref << ',' << s.bad_test << ',' << us << ',' << samples;
    changed |= s.changed != 0;
}

static void logits(Impl* p, const Input& in, const Frame& ref, const Frame& test, unsigned v,
                   const char* reference, const char* variant) {
    bool changed = false, flipped = false;
    for (unsigned i = 0; i < in.m; ++i) {
        const float* x = &ref.logits[size_t(i)*v];
        const float* y = &test.logits[size_t(i)*v];
        auto s = compare(x, y, v);
        prefix(in, i, -1, "logits", reference, variant);
        std::cout << ",,,,,,,," << lm_name(p, test.lm, in.m) << ',';
        emit(s, v, changed, test.gpu_us, 1);
        if (s.bad_ref || s.bad_test) {
            std::cout << ",,,,,,,,\n";
            continue;
        }
        auto a = top_two(x, v), b = top_two(y, v);
        bool flip = a.arg != b.arg;
        std::cout << ',' << a.first << ',' << a.second << ',' << a.gap()
                  << ',' << b.first << ',' << b.second << ',' << b.gap()
                  << ',' << flip << ',' << (flip && !flipped) << '\n';
        flipped |= flip;
    }
}

static void stages(Impl* p, const Input& in, unsigned l, const Layer& ref, const Layer& test,
                   const char* reference, const char* variant, const char* epilogue, unsigned start,
                   double us, unsigned samples, const Frame* full = nullptr, bool exact = false) {
    const auto& bank = p->int4_psos;
    bool bf16 = test.o.pso == bank.p_linear_sg8 || test.o.pso == bank.p_linear_v2_sg16;
    for (unsigned i = start; i < Count; ++i) {
        bool changed = false;
        const auto& x = ref.stages[i];
        const auto& y = test.stages[i];
        require(x.cols == y.cols && x.rows == in.m && y.rows == in.m, "inconsistent replay dimensions");
        for (unsigned r = 0; r < in.m; ++r) {
            auto s = compare(x.row(r), y.row(r), x.cols);
            prefix(in, r, l, names[i], reference, variant);
            if (full) std::cout << test.attn.at(r).kernel << ',' << test.attn.at(r).splits;
            else std::cout << ',';
            std::cout << ',' << o_name(p, test.o, in.m) << ',' << test.o.splits << ',' << test.o.calls
                      << ',' << (bf16 ? "bf16" : "fp32") << ",fp32," << epilogue << ','
                      << (full ? lm_name(p, full->lm, in.m) : "") << ',';
            emit(s, x.cols, changed, us, samples);
            std::cout << ",,,,,,,,\n";
            if (exact && s.changed) failed = true;
        }
    }
}

static const char* epilogue(Method method) {
    switch (method) {
        case Method::Separate: return "post_res+rms";
        case Method::RoundAdd: return "rms+add_bf16+rms";
        case Method::FuseReduce: return "splitk_post_pre";
        default: return "post_pre";
    }
}

static void replay(const char* path, const char* lib, std::string_view layers, unsigned samples, bool full_fp32) {
    require(samples >= 1 && samples <= 1000, "samples must be 1..1000");
    Model model;
    model.load(path, 65536, 2048, 1);
    auto* p = ink::MgTestAccess::impl(model);
    Input in{};
    load_input(in, model, layers);
    require(!full_fp32 || (in.m >= 4 && in.m <= 8), "FP32 O is available only for SG8 M=4..8");
    const unsigned v = model.cfg.vocab_size;
    require(p->opt_profile_effective == ink::MgOptProfile::M3Ultra &&
            p->prepack_eff == ink::MgPrepackMode::Off && p->linear_multi_m_max == 3 &&
            p->sg8_mode == -1 && p->verify_v2_min_m == 9 && !p->attn_t1_gqa_enabled &&
            !p->splitk_norm_fusion_enabled && p->lm_head.is_int4 && v >= 2 &&
            p->d_logits_f32.length >= size_t(in.m)*v*sizeof(float),
            "requires stock INT4 m3_ultra profile with materialized logits and no prepack");
    require(in.m != 16 || p->attn_split_kv_mode != ink::kMgDecodeSplits,
            "decode-aligned replay is unsupported at M=16");
    for (auto l : in.layers) {
        const auto& w = p->layers[l].o_proj;
        require(w.is_int4 && w.K == 4096 && w.N == 6656 && w.fp4 && w.sc &&
                p->d_mlp_act.length >= 2ull * w.N * in.m, "expected packed INT4 O [6656,4096]");
    }
    if (in.m == 16) require(p->int4_psos.p_linear_v2_sg16 && p->int4_psos.p_lm_v2_sg16,
                            "required M=16 SG16 PSO unavailable");
    copy_bf16 = p->p_copy_bf16;
    add_bf16 = p->make_pso("mg_df2_add_rmsnorm");
    if (in.m >= 4 && in.m <= 8) fp32 = mg_wave16_pso(p, lib, "mg_w17_linear_fp32");

    auto serial = run_full(model, p, in, 1);
    auto wide = run_full(model, p, in, in.m);
    std::optional<Frame> alt;
    if (full_fp32) alt.emplace(run_full(model, p, in, in.m, true));
    header();
    logits(p, in, serial, wide, v, "full_t1", "full_stock");
    if (alt) {
        logits(p, in, serial, *alt, v, "full_t1", "full_fp32_o");
        logits(p, in, wide, *alt, v, "full_stock", "full_fp32_o");
    }
    for (auto l : in.layers) @autoreleasepool {
        auto& frozen = serial.layers[l];
        auto& observed = wide.layers[l];
        stages(p, in, l, frozen, frozen, "full_t1", "full_t1", "post_pre", Attn, serial.gpu_us, 1, &serial);
        stages(p, in, l, frozen, observed, "full_t1", "full_stock", "post_pre", Attn, wide.gpu_us, 1, &wide);
        if (alt) {
            auto& other = alt->layers[l];
            require(other.o.splits == observed.o.splits && other.o.pso == fp32, "invalid FP32 comparison");
            stages(p, in, l, frozen, other, "full_t1", "full_fp32_o", "post_pre", Attn, alt->gpu_us, 1, &*alt);
            stages(p, in, l, observed, other, "full_stock", "full_fp32_o", "post_pre", Attn, alt->gpu_us, 1, &*alt);
        }
        auto trials = run_trials(model, p, in, l, frozen, observed.o, samples);
        const auto& stock = trials.at(1).outputs;
        for (auto& t : trials) {
            unsigned first = t.deferred ? Post : O;
            stages(p, in, l, frozen, t.outputs, "full_t1", t.name, epilogue(t.method), first,
                   t.median(), samples, nullptr, t.method == Method::Serial);
            if (t.method != Method::Stock && t.method != Method::Serial)
                stages(p, in, l, stock, t.outputs, "stock", t.name, epilogue(t.method), first,
                       t.median(), samples);
        }
        std::cout.flush();
    }
    require(!failed, "nonfinite values or serial replay failed to reproduce captured tensors");
}

static void self_test() {
    const float a[] = {0, 0}, b[] = {-0.0f, 3}, c[] = {4, 3}, d[] = {NAN, INFINITY};
    auto z = compare(a, b, 2), f = compare(c, b, 2), bad = compare(c, d, 2);
    require(z.changed == 2 && z.ref_l2 == 0 && z.error() == 3 && z.peak == 3, "zero-reference L2");
    require(f.changed == 1 && f.error() == 0.8 && f.ref_l2 == 5, "relative L2");
    require(bad.bad_test == 2 && !bad.bad_ref && std::isnan(bad.error()), "nonfinite accounting");
    require(top_two(a, 2).arg == 0 && top_two(c, 2).gap() == 1 && top_two(b, 2).arg == 1, "top-two ranking");
    const uint16_t x[] = {0x3f80, 0x4000}, y[] = {0x4000, 0x4000};
    auto s = compare(x, y, 2);
    require(s.changed == 1 && s.peak == 1 && s.ref_l2 == std::sqrt(5.), "BF16 conversion");
    std::cout << "Wave 17 CPU metric checks passed\n";
}

// Target-only replay, including candidate rows that the next call will overwrite.
struct History {
    struct Call { unsigned pos, m, committed; std::array<int32_t, 8> ids{}; };
    unsigned prompt, pos, m, row, previous, discarded = 0;
    int32_t truth;
    std::vector<int32_t> plain;
    std::vector<Call> calls;
};

static History read_history(unsigned vocab) {
    History h{};
    std::string tag;
    auto token = [vocab](int32_t& id) {
        require((std::cin >> id) && id >= 0 && unsigned(id) < vocab, "invalid history token");
    };
    require((std::cin >> tag >> h.prompt >> h.pos >> h.m >> h.row >> h.previous) && tag == "WG17H1" &&
            0 < h.prompt && h.prompt <= 2048 && h.pos >= h.prompt && h.m >= 2 && h.m <= 8 &&
            h.pos <= 65536-h.m && h.row < h.m && h.previous <= h.pos-h.prompt, "invalid history header");
    token(h.truth);
    h.plain.resize(h.pos+h.row+2);
    for (auto& id : h.plain) token(id);
    require(h.truth != h.plain.back(), "expected differing predictions");
    unsigned cursor = h.prompt;
    h.calls.resize(h.previous+1);
    for (unsigned i = 0; i <= h.previous; ++i) {
        auto& c = h.calls[i];
        const bool last = i == h.previous;
        require((std::cin >> c.pos >> c.m >> c.committed) && c.pos == cursor && c.m >= 2 && c.m <= 8 &&
                c.committed > 0 && c.committed <= c.m && c.pos <= 65536-c.m &&
                (last ? c.pos == h.pos && c.m == h.m && c.committed > h.row : c.pos+c.committed <= h.pos),
                "invalid round geometry");
        for (unsigned j = 0; j < c.m; ++j) token(c.ids[j]);
        unsigned n = last ? h.row+1 : c.committed;
        for (unsigned j = 0; j < n; ++j)
            require(c.ids[j] == h.plain[c.pos+j], "changed prefix before selection");
        if (n < c.m) {
            int32_t next = last ? h.truth : h.plain[c.pos+n];
            require((next == c.ids[n]) == (n < c.committed), "inconsistent draft acceptance");
        }
        if (!last) h.discarded += c.m-c.committed;
        cursor += c.committed;
    }
    require(!(std::cin >> tag), "trailing history input");
    return h;
}

enum class Prior { Serial, Overwrite, Trace };
struct Prediction {
    int32_t token = -1;
    unsigned mismatches = 0, first = 0;
    const char* lm = nullptr;
    std::vector<float> logits;
};

// LastGreedy for plain generation, AllGreedy for actual verified blocks.
// Never feed a recomputed prediction back into the fixed history.
static Prediction follow(auto& model, const History& h, Prior prior, bool wide) {
    Prediction out;
    auto check = [&](int32_t id, unsigned absolute) {
        if (id != h.plain.at(absolute)) {
            if (!out.mismatches) out.first = absolute+1-h.prompt;
            ++out.mismatches;
        }
    };
    model.reset_cache();
    check(model.forward_and_greedy(h.plain.data(), h.prompt, 0), h.prompt);
    for (unsigned i = 0; i <= h.previous; ++i) {
        const bool last = i == h.previous;
        const auto& c = h.calls[i];
        const unsigned check_rows = last ? h.row : c.committed;
        std::array<int32_t, 8> ids{};
        if (last ? wide : prior == Prior::Trace) {
            model.forward_verify_greedy(c.ids.data(), c.m, c.pos, ids.data());
            if (!last && c.committed < c.m) model.rollback_conv_states(c.committed);
        } else {
            unsigned n = last ? h.row+1 : prior == Prior::Serial ? c.committed : c.m;
            for (unsigned j = 0; j < n; ++j)
                ids[j] = model.forward_and_greedy(&c.ids[j], 1, c.pos+j);
        }
        for (unsigned j = 0; j < check_rows; ++j) check(ids[j], c.pos+j+1);
        if (last) out.token = ids[h.row];
    }
    return out;
}

static int history_replay(const char* path) {
    Model model;
    model.load(path, 65536, 2048, 1);
    auto* p = ink::MgTestAccess::impl(model);
    const unsigned v = model.cfg.vocab_size;
    require(p->opt_profile_effective == ink::MgOptProfile::M3Ultra && p->prepack_eff == ink::MgPrepackMode::Off &&
            p->lm_head.is_int4 && !p->df2_loaded && v >= 2 && model.target_verify_capacity >= 8 &&
            p->d_logits_f32.length >= size_t(8)*v*sizeof(float), "requires target-only INT4 m3_ultra, no prepack");
    const auto h = read_history(v);
    auto run = [&](Prior prior, bool wide) {
        auto r = follow(model, h, prior, wide);
        require(r.token >= 0 && unsigned(r.token) < v, "invalid greedy result");
        // Fast argmax can bypass d_logits_f32. Project the retained final norm
        // separately at the SAME row count. Keep the actual greedy result above.
        const unsigned m = wide ? h.m : 1;
        Frame materialized;
        frame = &materialized;
        submit(p, [&](Encoder enc) { p->encode_lm_head(enc, m, model.cfg); });
        frame = nullptr;
        r.lm = lm_name(p, materialized.lm, m);
        const auto* x = static_cast<const float*>(p->d_logits_f32.contents) + (wide ? size_t(h.row)*v : 0);
        require(std::all_of(x, x+v, [](float f){ return std::isfinite(f); }), "nonfinite history logits");
        r.logits.assign(x, x+v);
        return r;
    };
    const auto a = run(Prior::Serial, false), b = run(Prior::Serial, true);
    const auto c = run(Prior::Overwrite, true);
    const auto d = run(Prior::Trace, false), e = run(Prior::Trace, true);
    const int32_t plain = h.plain.back();
    const bool matched = !(a.mismatches || b.mismatches || c.mismatches || d.mismatches || e.mismatches);
    const bool valid = matched && a.token == plain;
    std::cout << std::setprecision(10)
              << "generated_1,start,m,selected,prior_rounds,prior_committed,prior_discarded,fast_argmax,"
                 "split_kv_mode,multi_m,prefix_match,serial_match,reproduced,reference,variant,greedy_flip,logit_flip,"
                 "changed,max_abs,l2_error,l2_mode";
    for (auto side : {"ref", "test"})
        for (auto key : {"mismatches", "first_mismatch_1", "greedy_plain", "greedy_trace", "lm_pso",
                         "logits_agree_greedy", "gap", "plain_minus_trace"})
            std::cout << ',' << key << '_' << side;
    std::cout << '\n';
    auto pair = [&](const char* ref, const Prediction& r, const char* name, const Prediction& t) {
        auto s = compare(r.logits.data(), t.logits.data(), v);
        auto x = top_two(r.logits.data(), v), y = top_two(t.logits.data(), v);
        std::cout << h.pos+h.row+2-h.prompt << ',' << h.pos << ',' << h.m << ',' << h.row << ','
                  << h.previous << ',' << h.pos-h.prompt << ',' << h.discarded << ',' << p->fast_argmax_enabled
                  << ',' << p->attn_split_kv_mode << ',' << p->linear_multi_m_max << ',' << matched
                  << ',' << (a.token == plain) << ',' << (valid && e.token == h.truth) << ',' << ref << ',' << name << ',' << (r.token != t.token)
                  << ',' << (x.arg != y.arg) << ',' << s.changed << ',' << s.peak << ',' << s.error()
                  << ',' << (s.ref_l2 == 0 ? "absolute" : "relative");
        auto side = [&](const Prediction& q, Top z) {
            std::cout << ',' << q.mismatches << ',' << q.first << ',' << (q.token == plain)
                      << ',' << (q.token == h.truth) << ',' << q.lm << ',' << (z.arg == unsigned(q.token))
                      << ',' << z.gap() << ',' << (double(q.logits[plain])-q.logits[h.truth]);
        };
        side(r, x);
        side(t, y);
        std::cout << '\n';
    };
    pair("serial_t1", a, "serial_wide", b);
    pair("serial_wide", b, "overwrite_wide", c);
    pair("overwrite_wide", c, "trace_wide", e);
    pair("serial_t1", a, "trace_t1", d);
    pair("serial_wide", b, "trace_wide", e);
    pair("trace_t1", d, "trace_wide", e);
    pair("serial_t1", a, "trace_wide", e);
    return valid ? 0 : 2;
}

// A deterministic overwrite fixture. Only rows labelled committed form the
// next prefix. These inputs are teacher-forced, independent of predictions.
static History three_span(unsigned prompt, unsigned vocab) {
    require(prompt > 0 && prompt <= 65536 - 11 && vocab > 2, "invalid three-row span");
    auto token = [vocab](unsigned pos, bool discarded) {
        return int32_t(1u + (pos * 48271u + uint32_t(discarded)) % (vocab - 1));
    };
    History h{};
    h.prompt = prompt;
    for (unsigned pos = 0; pos < prompt; ++pos) h.plain.push_back(token(pos, false));
    unsigned pos = prompt;
    for (auto [m, keep] : {std::pair{3u,1u}, {3u,2u}, {3u,3u}, {2u,1u}, {1u,1u}, {3u,3u}}) {
        History::Call c{pos, m, keep};
        for (unsigned j = 0; j < m; ++j) c.ids[j] = token(pos+j, j >= keep);
        h.calls.push_back(c);
        pos += keep;
    }
    return h;
}

static void check_three_span() {
    for (unsigned start : {1u, 1022u, 2046u, 65536u-11}) {
        const auto h = three_span(start, 17);
        require(h.plain.size() == start && h.calls.size() == 6, "wrong span length");
        unsigned pos = start, count = 0;
        for (size_t i = 0; i < h.calls.size(); ++i) {
            const auto& c = h.calls[i];
            require(c.pos == pos && c.pos+c.m <= 65536 && c.committed >= 1 && c.committed <= c.m,
                    "invalid synthetic prefix");
            if (c.m > c.committed)
                require(c.ids[c.committed] != h.calls.at(i+1).ids[0], "discarded rows must be overwritten");
            pos += c.committed;
            count += c.m;
        }
        require(count == 15 && pos == start+11, "invalid three-row accounting");
    }
}

struct ThreeRow {
    std::vector<float> logits;
    std::vector<Attention> attn;
    unsigned arg;
    double gap;
    const char* lm;
    uint64_t qkvg, o, down, head, one_o, one_down;
};

// Both LastGreedy and AllGreedy at M <= 3 write all logits, even with fast
// argmax. Use those actual results rather than a second head projection.
static std::vector<ThreeRow> three_forward(Model& model, Impl* p, const int32_t* ids,
                                            unsigned rows, unsigned pos, bool verify) {
    require(rows && rows <= 3 && (verify || rows == 1), "not a small greedy call");
    const unsigned v = model.cfg.vocab_size;
    const auto cap = p->d_logits_f32.length / sizeof(float);
    float* logits = static_cast<float*>(p->d_logits_f32.contents);
    const size_t count = size_t(rows)*v;
    require(logits && count + 32 <= cap && !three_trace, "invalid logits storage");
    std::fill_n(logits, count + 32, NAN);
    const auto q = p->light_int4_three_row_qkvg_calls, o = p->light_int4_three_row_o_calls;
    const auto d = p->light_int4_three_row_down_calls, l = p->light_int4_three_row_lm_calls;
    const auto one_o = p->light_int4_three_row_1sg_o_calls, one_down = p->light_int4_three_row_1sg_down_calls;
    ThreeTrace trace;
    std::array<int32_t, 3> predicted{-1,-1,-1};
    three_trace = &trace;
    try {
        if (verify) model.forward_verify_greedy(ids, rows, pos, predicted.data());
        else predicted[0] = model.forward_and_greedy(ids, 1, pos);
    } catch (...) {
        three_trace = nullptr;
        throw;
    }
    three_trace = nullptr;
    require(trace.lm.calls == 1 && trace.attn.size() == rows*p->layers.size(), "incomplete dispatch trace");
    require(std::all_of(logits, logits+count, [](float x) { return std::isfinite(x); }),
            "missing or nonfinite actual logit");
    require(std::all_of(logits+count, logits+count+32, [](float x) { return std::isnan(x); }),
            "greedy output overrun");
    std::vector<ThreeRow> out(rows);
    for (unsigned j = 0; j < rows; ++j) {
        auto& r = out[j];
        const float* src = logits + size_t(v)*j;
        const auto top = top_two(src, v);
        require(predicted[j] >= 0 && top.arg == unsigned(predicted[j]), "greedy disagrees with actual logits");
        r.logits.assign(src, src+v);
        r.arg = top.arg;
        r.gap = top.gap();
        r.lm = lm_name(p, trace.lm, rows);
        for (size_t i = j; i < trace.attn.size(); i += rows) r.attn.push_back(trace.attn[i]);
        r.qkvg = p->light_int4_three_row_qkvg_calls - q;
        r.o = p->light_int4_three_row_o_calls - o;
        r.down = p->light_int4_three_row_down_calls - d;
        r.head = p->light_int4_three_row_lm_calls - l;
        r.one_o = p->light_int4_three_row_1sg_o_calls - one_o;
        r.one_down = p->light_int4_three_row_1sg_down_calls - one_down;
    }
    return out;
}

static bool three_compare(const History& h, bool synthetic, bool committed, auto& backend) {
    size_t total = 0;
    for (const auto& c : h.calls) {
        require(c.m >= 1 && c.m <= 3 && c.committed >= 1 && c.committed <= c.m,
                "three-row input contains wider calls");
        total += c.m;
    }
    require(total && total * uint64_t(backend.vocab()) * sizeof(float) <= (512ull << 20),
            "reference logits exceed 512 MiB, use a shorter history");
    std::vector<ThreeRow> ref;
    ref.reserve(total);
    bool exact = true;
    auto begin = [&]() {
        const auto token = backend.prefill(h);
        if (!synthetic) require(token == h.plain.at(h.prompt), "prefill did not match reference");
        return token;
    };
    const auto initial = begin();
    for (const auto& c : h.calls) {
        for (unsigned j = 0; j < c.m; ++j) {
            auto a = backend.forward(c.ids.data()+j, 1, c.pos+j, false);
            if (!synthetic && j < c.committed && c.pos+j+1 < h.plain.size())
                require(a[0].arg == unsigned(h.plain[c.pos+j+1]), "scalar history differs from reference");
            ref.push_back(std::move(a[0]));
        }
    }
    auto pass = [&](bool wide) {
        require(begin() == initial, "unstable prefill");
        size_t offset = 0;
        bool first = true;
        for (size_t i = 0; i < h.calls.size(); ++i) {
            const auto& c = h.calls[i];
            std::vector<ThreeRow> test;
            if (wide) {
                test = backend.forward(c.ids.data(), c.m, c.pos, true);
                if (c.committed < c.m) backend.rollback(c.committed);
            } else {
                for (unsigned j = 0; j < c.committed; ++j) {
                    auto a = backend.forward(c.ids.data()+j, 1, c.pos+j, false);
                    test.push_back(std::move(a[0]));
                }
            }
            for (unsigned j = 0; j < test.size(); ++j) {
                const auto& x = ref.at(offset+j);
                const auto& y = test[j];
                const auto stats = compare(x.logits.data(), y.logits.data(), backend.vocab());
                require(!stats.bad_ref && !stats.bad_test && x.attn.size() == y.attn.size(), "invalid row");
                int first_attn = -1;
                for (size_t li = 0; li < x.attn.size(); ++li) {
                    if (x.attn[li].splits != y.attn[li].splits ||
                        std::string_view(x.attn[li].kernel) != y.attn[li].kernel) {
                        first_attn = int(li);
                        break;
                    }
                }
                const size_t k = first_attn < 0 ? 0 : size_t(first_attn);
                std::cout << h.prompt << ',' << (wide ? "verify" : "committed_t1") << ',' << i << ','
                          << c.pos << ',' << c.m << ',' << j << ',' << c.pos+j << ',' << (j < c.committed)
                          << ',' << (stats.changed && first) << ',' << stats.changed << ',' << stats.peak
                          << ',' << stats.error() << ',' << (stats.ref_l2 ? "relative" : "absolute")
                          << ',' << (x.arg != y.arg) << ',' << x.gap << ',' << y.gap << ',' << first_attn
                          << ',' << x.attn.at(k).kernel << ',' << x.attn.at(k).splits
                          << ',' << y.attn.at(k).kernel << ',' << y.attn.at(k).splits << ',' << y.lm
                          << ',' << y.qkvg << ',' << y.o << ',' << y.down << ',' << y.head
                          << ',' << y.one_o << ',' << y.one_down << '\n';
                if (stats.changed) first = false;
                if (stats.changed || x.arg != y.arg) exact = false;
            }
            offset += c.m;
        }
    };
    pass(true);
    if (committed) pass(false);
    return exact;
}

static int three_replay(const char* path, const char* spans, bool committed) {
    Model model;
    model.load(path, 65536, 2048, 1);
    auto* p = ink::MgTestAccess::impl(model);
    require(p->opt_profile_effective == ink::MgOptProfile::M3Ultra && p->prepack_eff == ink::MgPrepackMode::Off &&
            !p->resident_bf16_bytes && p->lm_head.is_int4 && !p->df2_loaded &&
            !p->attn_t1_gqa_enabled && p->linear_multi_m_max >= 3 && !model.profile_stages &&
            model.cfg.vocab_size > 2 && model.target_verify_capacity >= 3,
            "requires stock target-only m3_ultra INT4, T1 GQA off, Multi-M >= 3");
    struct Backend {
        Model& model;
        Impl* p;
        unsigned vocab() const { return model.cfg.vocab_size; }
        int32_t prefill(const History& h) {
            model.reset_cache();
            return model.forward_and_greedy(h.plain.data(), h.prompt, 0);
        }
        auto forward(const int32_t* ids, unsigned rows, unsigned pos, bool verify) {
            return three_forward(model, p, ids, rows, pos, verify);
        }
        void rollback(unsigned keep) { model.rollback_conv_states(keep); }
    } backend{model, p};
    std::cout << std::setprecision(10)
              << "prompt,variant,round,start,m,row,input_pos,committed,first_changed,changed,max_abs,l2_error,l2_mode,"
                 "flip,gap_ref,gap_test,first_attn_layer,attn_ref,splits_ref,attn_test,splits_test,lm_pso,"
                 "three_qkvg,three_o,three_down,three_lm,one_sg_o,one_sg_down\n";
    if (!spans) return three_compare(read_history(backend.vocab()), false, committed, backend) ? 0 : 2;
    std::string_view list(spans);
    bool exact = true;
    for (;;) {
        const auto i = list.find(',');
        const unsigned start = number(list.substr(0, i));
        const auto h = three_span(start, backend.vocab());
        if (!three_compare(h, true, committed, backend)) exact = false;
        std::cout.flush();
        if (i == std::string_view::npos) break;
        list.remove_prefix(i+1);
    }
    return exact ? 0 : 2;
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            check_three_span();
            self_test();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--history-check") {
            auto h = read_history(INT32_MAX);
            std::cout << "history rounds=" << h.previous << " discarded=" << h.discarded
                      << " generated_1=" << h.pos+h.row+2-h.prompt << '\n';
            return 0;
        }
        if (argc == 3 && std::string_view(argv[1]) == "--history") {
            @autoreleasepool { return history_replay(argv[2]); }
        }
        if (argc >= 2 && (std::string_view(argv[1]) == "--three-span" ||
                          std::string_view(argv[1]) == "--three-rounds")) {
            const bool synthetic = std::string_view(argv[1]) == "--three-span";
            const bool committed = std::string_view(argv[argc-1]) == "--committed";
            require(argc == (synthetic ? 4 : 3) + int(committed),
                    "expected --three-rounds MODEL [--committed] or --three-span MODEL POS[,POS...] [--committed]");
            @autoreleasepool { return three_replay(argv[2], synthetic ? argv[3] : nullptr, committed); }
        }
        bool full_fp32 = argc > 1 && std::string_view(argv[argc-1]) == "--full-fp32-o";
        if (full_fp32) --argc;
        require(argc == 4 || argc == 5,
                "usage: mg_wave17_o MODEL FP32.metallib LAYER[,LAYER...]|all [SAMPLES] [--full-fp32-o] < replay");
        @autoreleasepool {
            replay(argv[1], argv[2], argv[3], argc == 5 ? number(argv[4]) : 3, full_fp32);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
