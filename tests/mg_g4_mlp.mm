// Offline M=1 INT4 experiment. Timing never runs the audit specialization.
// The application library supplies both production reference pipelines.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "mg_g4.hpp"
#include "mg_huff_input.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>

namespace {
using namespace mg_down;
using Buffer = id<MTLBuffer>;
using Encoder = id<MTLComputeCommandEncoder>;
using Library = id<MTLLibrary>;
using Pipeline = id<MTLComputePipelineState>;

void metal_check(bool ok, NSError* err, const char* site) {
    if (!ok) throw std::runtime_error(std::string(site) + ": " +
        (err ? err.localizedDescription.UTF8String : "not available"));
}

struct Device {
    id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [gpu newCommandQueue];
    Library app, lab;
    Buffer lut;
    Device(const char* production, const char* experiment) {
        check(gpu && queue && [gpu.name isEqualToString:@"Apple M3 Ultra"], "requires M3 Ultra");
        app = open(production);
        lab = open(experiment);
        // The two group occupancy bits select one of four byte-indexed tables.
        std::vector<uint32_t> t(1024);
        for (uint32_t b = 0; b < 256; ++b)
            for (uint32_t i = 0; i < 8; ++i) if (b & (1u << i)) {
                t[768 + b] |= 4u << (4u * i);
                if (i < 4) {
                    t[256 + b] |= 4u << (4u * i);
                    t[512 + b] |= 4u << (4u * i + 16u);
                }
            }
        lut = copy(t);
        std::cout << "{\"type\":\"device\",\"gpu\":\"" << gpu.name.UTF8String
                  << "\",\"lut_bytes\":" << lut.length << "}\n";
    }
    Library open(const char* path) const {
        NSError* err = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        auto lib = [gpu newLibraryWithURL:url error:&err];
        metal_check(lib != nil, err, "load library");
        return lib;
    }
    Buffer alloc(size_t n) const {
        auto b = [gpu newBufferWithLength:n options:MTLResourceStorageModeShared];
        check(b != nil, "allocation failed");
        return b;
    }
    template<class T> Buffer copy(const std::vector<T>& v) const {
        Buffer b = alloc(v.size() * sizeof(T));
        std::memcpy(b.contents, v.data(), b.length);
        return b;
    }
};

const char* arm(bool g4) { return g4 ? "G4" : "A"; }
struct Pipelines {
    bool gate;
    Pipeline pso[2][2] = {};
    Pipelines(const Device& dev, bool gate, bool audit) : gate(gate) {
        create(dev, false, false);
        if (audit) {
            create(dev, false, true);
            create(dev, true, true);
        }
        create(dev, true, false);
    }
    void create(const Device& dev, bool g4, bool audit) {
        Library lib = g4 || audit ? dev.lab : dev.app;
        NSString* name = g4 ? (gate ? @"mg_int4_g4_gate_up" : @"mg_int4_g4_down")
                       : audit ? (gate ? @"mg_g4_gate_raw_fp32" : @"mg_huff_raw_fp32")
                       : (gate ? @"mg_nvfp4_gate_up_swiglu_t1" : @"mg_nvfp4_gemv_t1");
        auto proto = [lib newFunctionWithName:name];
        check(proto != nil, "missing pipeline function");
        auto cv = [MTLFunctionConstantValues new];
        unsigned flags = 0;
        for (MTLFunctionConstant* c in proto.functionConstantsDictionary.allValues) {
            auto i = c.index;
            if (c.type == MTLDataTypeUInt && i == 4) {
                unsigned raw_layout = 0;
                [cv setConstantValue:&raw_layout type:c.type atIndex:i];
                continue;
            }
            check(c.type == MTLDataTypeBool, "unexpected constant type");
            bool enabled = i == 1 || i == 2 || i == 3 || i == 6;
            if (enabled || i == 29) flags |= 1u << i;
            bool value = enabled || (i == 29 && audit);
            [cv setConstantValue:&value type:c.type atIndex:i];
        }
        check(flags == (0x4eu | (g4 ? 1u << 29 : 0)), "missing INT4 or audit constant");
        NSError* err = nil;
        auto fn = [lib newFunctionWithName:name constantValues:cv error:&err];
        metal_check(fn != nil, err, "specialize");
        auto p = [dev.gpu newComputePipelineStateWithFunction:fn error:&err];
        metal_check(p != nil, err, "compile pipeline");
        check(p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= 128 &&
              p.staticThreadgroupMemoryLength == 0, "unsupported pipeline geometry");
        pso[g4][audit] = p;
        std::cout << "{\"type\":\"pso\",\"op\":\"" << (gate ? "gate" : "down")
                  << "\",\"variant\":\"" << arm(g4) << "\",\"audit\":" << audit
                  << ",\"name\":\"" << name.UTF8String << "\",\"width\":" << p.threadExecutionWidth
                  << ",\"max_threads\":" << p.maxTotalThreadsPerThreadgroup
                  << ",\"tg_bytes\":" << p.staticThreadgroupMemoryLength << "}\n";
    }
};

std::string joined_hash(Buffer a, Buffer b) {
    if (!b) return sha(a.contents, a.length);
    Bytes both(a.length + b.length);
    std::memcpy(both.data(), a.contents, a.length);
    std::memcpy(both.data() + a.length, b.contents, b.length);
    return sha(both);
}

struct Layer {
    unsigned index, n, k;
    bool gate;
    Buffer w, so, up = nil, up_so = nil, image, x, y;
    Buffer codes = nil, trace = nil;
    std::vector<uint16_t> expected;
    std::vector<uint32_t> fp32;

    Layer(const Device& dev, unsigned layer, const Input& one, const Input* two,
          bool audit, bool report) : index(layer), n(one.n), k(one.k), gate(two != nullptr) {
        check(!gate || (two->k == k && two->n == n), "unequal Gate and Up shapes");
        std::mt19937 gen(1760u + index);
        std::vector<uint16_t> act(k);
        for (auto& a : act) {
            auto sign = gen() & 0x8000u;
            a = uint16_t(sign | (0x3c00u + (gen() & 1023u)));
        }
        x = dev.copy(act);
        y = dev.alloc(2 * n);
        w = dev.copy(one.w);
        so = dev.copy(one.so);
        if (gate) {
            up = dev.copy(two->w);
            up_so = dev.copy(two->so);
        }
        Bytes packed(mg_g4::max_bytes(n, k, gate));
        packed.resize(mg_g4::pack_checked(one.w.data(), gate ? two->w.data() : nullptr,
                                           n, k, packed.data(), packed.size()));
        image = dev.copy(packed);
        const size_t raw = w.length * (gate ? 2 : 1);
        if (audit) {
            codes = dev.alloc(raw);
            trace = dev.alloc(n * (gate ? 16u : 4u));
        }
        if (report)
            std::cout << "{\"type\":\"input\",\"layer\":" << layer << ",\"n\":" << n << ",\"k\":" << k
                      << ",\"raw\":" << raw << ",\"affine\":" << so.length * (gate ? 2 : 1)
                      << ",\"g4\":" << packed.size() << ",\"x_sha256\":\"" << sha(x.contents,x.length)
                      << "\",\"raw_sha256\":\"" << joined_hash(w,up) << "\",\"affine_sha256\":\""
                      << joined_hash(so,up_so) << "\",\"g4_sha256\":\"" << sha(packed) << "\"}\n";
    }

    void encode(Encoder enc, Buffer lut, bool g4, bool audit) const {
        auto bind = [&](unsigned slot, Buffer b) { [enc setBuffer:b offset:0 atIndex:slot]; };
        bind(0,x);
        bind(1,g4 ? image : w);
        bind(2,so);
        if (gate) {
            struct { uint32_t m, n, k; float g, u; } p{1,n,k,1.f,1.f};
            bind(3,g4 ? lut : up);
            bind(4,up_so);
            bind(5,y);
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            if (audit) bind(7,trace);
            if (g4 && audit) bind(8,codes);
        } else {
            struct { uint32_t m, n, k; float g; } p{1,n,k,1.f};
            bind(3,y);
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            if (g4) bind(5,lut);
            if (audit) bind(g4 ? 8 : 5,trace);
            if (g4 && audit) bind(7,codes);
        }
        const unsigned rows = gate ? 4u : 8u;
        [enc dispatchThreadgroups:MTLSizeMake((n + rows - 1) / rows,1,1)
            threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }

    // Make a missed write observable, including zeros and all-ones words.
    void poison(bool g4, bool audit) const {
        std::fill_n(static_cast<uint16_t*>(y.contents), n, 0x7fc1);
        if (!audit) return;
        std::memset(trace.contents, 0xff, trace.length);
        if (g4) {
            auto dst = static_cast<uint8_t*>(codes.contents);
            for (Buffer b : {w,up}) if (b) {
                auto p = static_cast<const uint8_t*>(b.contents);
                for (size_t i = 0; i < b.length; ++i) dst[i] = ~p[i];
                dst += b.length;
            }
        }
    }

    void verify(bool g4, bool audit) {
        auto out = static_cast<const uint16_t*>(y.contents);
        if (expected.empty()) expected.assign(out, out + n);
        for (unsigned i = 0; i < n; ++i)
            if (out[i] != expected[i] || (out[i] & 0x7f80u) == 0x7f80u)
                throw std::runtime_error("BF16 mismatch at row " + std::to_string(i));
        if (!audit) return;
        auto t = static_cast<const uint32_t*>(trace.contents);
        if (!g4) fp32.assign(t, t + trace.length / 4);
        check(fp32.size() == trace.length / 4, "missing raw trace");
        for (size_t i = 0; i < fp32.size(); ++i)
            if (t[i] != fp32[i] || (t[i] & 0x7f800000u) == 0x7f800000u)
                throw std::runtime_error("FP32 mismatch at index " + std::to_string(i));
        if (g4) {
            auto q = static_cast<const uint8_t*>(codes.contents);
            check(!std::memcmp(q, w.contents, w.length) &&
                  (!gate || !std::memcmp(q + w.length, up.contents, up.length)),
                  "recovered INT4 codes differ");
        }
    }

    void receipt(bool audit) const {
        std::cout << "{\"type\":\"" << (audit ? "checked" : "timed_oracle") << "\",\"layer\":" << index;
        if (audit)
            std::cout << ",\"words\":" << codes.length / 4 << ",\"fp32\":" << fp32.size()
                      << ",\"bf16\":" << n << ",\"exact\":true,\"fp32_sha256\":\""
                      << sha(fp32.data(),fp32.size()*4) << "\"";
        std::cout << ",\"bf16_sha256\":\"" << sha(expected.data(),expected.size()*2) << "\"}\n";
    }
};

using Layers = std::vector<Layer>;

void run(const Device& dev, const Pipelines& ps, Layers& layers, bool g4, bool audit,
         unsigned repeat = 1, const char* phase = nullptr, unsigned pair = 0) {
    @autoreleasepool {
        for (auto& d : layers) d.poison(g4,audit);
        auto start = Clock::now();
        auto cb = [dev.queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        check(cb && enc, "command encoding failed");
        [enc setComputePipelineState:ps.pso[g4][audit]];
        for (unsigned i = 0; i < repeat; ++i)
            for (const auto& d : layers) d.encode(enc,dev.lut,g4,audit);
        [enc endEncoding];
        [cb commit];
        double submit = us(start);
        [cb waitUntilCompleted];
        double wall = us(start);
        metal_check(cb.status == MTLCommandBufferStatusCompleted, cb.error, arm(g4));
        for (auto& d : layers) d.verify(g4,audit);
        if (!phase) return;
        const double gpu = checked_gpu_us(cb.GPUStartTime, cb.GPUEndTime, submit, wall);
        std::cout << "{\"type\":\"run\",\"phase\":\"" << phase << "\",\"pair\":" << pair
                  << ",\"variant\":\"" << arm(g4) << "\",\"repeat\":" << repeat << ",\"dispatches\":"
                  << repeat * layers.size() << ",\"waits\":1,\"gpu_us\":" << gpu
                  << ",\"submit_us\":" << submit << ",\"wall_us\":" << wall << "}\n";
    }
}

void audit(const Device& dev, const Pipelines& ps, Layers& layers) {
    run(dev,ps,layers,false,false);
    run(dev,ps,layers,false,true);
    run(dev,ps,layers,true,true);
    run(dev,ps,layers,true,false);
}

Input synthetic(unsigned n, unsigned k, unsigned pattern, std::mt19937& gen) {
    Input inp(n,k);
    for (unsigned i = 0; i < inp.w.size(); ++i) {
        unsigned code = gen();
        if (pattern < 16) code = pattern * 17;
        else if (pattern == 16) code = i;
        else if (pattern == 17) code = (i & 1) ? 0xc3 : 0x78;
        else if (pattern == 18) code = (i & 15) == 15 ? 0xff : 0x87;
        else if (pattern == 19) code = (i & 255) == 0 ? 0 : 0x98;
        else if (pattern >= 20 && pattern < 28 && (gen() & 7) >= pattern - 20) code = 0x78;
        inp.w[i] = uint8_t(code);
    }
    for (auto& p : inp.so) p = ((0xc680u + (gen() & 511u)) << 16) | (0x1c00u + (gen() & 2047u));
    return inp;
}

void synth(const Device& dev) {
    Pipelines down(dev,false,true), gate(dev,true,true);
    std::mt19937 gen(1760);
    for (unsigned k : {512u,1024u,6656u,19968u}) {
        for (unsigned p = 0; p < 30; ++p) @autoreleasepool {
            // Include partial threadgroups, even/odd tile counts and a
            // single Gate row. MLP Up and Gate have separate affine data.
            Input d = synthetic(2u + 2u*(p%5), k, p, gen);
            Input g = synthetic(1u + p%6, k, p, gen);
            Input u = synthetic(g.n, k, (p+7)%30, gen);
            Layers a,b;
            a.emplace_back(dev,p,d,nullptr,true,false);
            b.emplace_back(dev,p,g,&u,true,false);
            audit(dev,down,a);
            audit(dev,gate,b);
        }
    }
    std::cout << "{\"type\":\"synthetic\",\"down\":120,\"gate\":120,\"exact\":true}\n";
}

void real(const Device& dev, const char* path, const std::string& op, const std::string& set,
          bool checking, unsigned pair) {
    check(op == "down" || op == "gate", "unsupported projection");
    check(set == "25" || set == "three" || set == "all", "unsupported layer set");
    const bool gate = op == "gate";
    Pipelines ps(dev,gate,checking);
    const auto start = Clock::now();
    SafetensorsFile model;
    model.open_dir(path);
    Layers layers;
    for (unsigned i = 0; i < 52; ++i) @autoreleasepool {
        if ((set == "25" && i != 25) || (set == "three" && i != 0 && i != 25 && i != 51)) continue;
        if (gate) {
            Input g = Input::load(model,i,Input::Projection::Gate);
            Input u = Input::load(model,i,Input::Projection::Up);
            layers.emplace_back(dev,i,g,&u,checking,true);
        } else {
            layers.emplace_back(dev,i,Input::load(model,i),nullptr,checking,true);
        }
    }
    std::cout << "{\"type\":\"load\",\"layers\":" << layers.size()
              << ",\"setup_us\":" << us(start) << "}\n";
    if (checking) audit(dev,ps,layers);
    else {
        const unsigned repeat = set == "25" ? 16 : set == "three" ? 6 : 1;
        const bool g4_first = pair & 1;
        auto compare = [&](const char* phase, bool first) {
            run(dev,ps,layers,first,false,repeat,phase,pair);
            run(dev,ps,layers,!first,false,repeat,phase,pair);
        };
        compare("first",g4_first);
        for (unsigned i = 0; i < 5; ++i) compare("warm",(i & 1) ? g4_first : !g4_first);
        compare("sample",g4_first);
    }
    for (const auto& d : layers) d.receipt(checking);
}
} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            const std::string mode = argc >= 4 ? argv[3] : "";
            check((mode == "synth" && argc == 4) || (mode == "check" && argc == 7) ||
                  (mode == "time" && argc == 8), "use tools/mg_g4_bench.py");
            std::cout << std::boolalpha << std::setprecision(12);
            Device dev(argv[1],argv[2]);
            if (mode == "synth") synth(dev);
            else real(dev,argv[4],argv[5],argv[6],mode == "check",argc == 8 ? number(argv[7]) : 0);
        } catch (const std::exception& e) {
            std::cerr << "G4 test failed: " << e.what() << '\n';
            return 1;
        }
    }
    return 0;
}
