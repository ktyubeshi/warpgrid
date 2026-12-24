// Opt-in Metal test, independent of the model's operator selection.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "mg_huff_input.hpp"
#include "mg_bitsplit.hpp"
#include "mg_bitsplit_lut.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>

namespace {
using namespace mg_down;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Library = id<MTLLibrary>;
using Encoder = id<MTLComputeCommandEncoder>;
struct Gemv { uint32_t m, n, k; float scale; };

struct Variant {
    char kind; // A raw, B indexed, C expand, D fused.
    unsigned unit = 64, bits = 10;
    bool tg = false, local = false;
    // D5 uses a route index in place of the Huffman lookahead width.
    unsigned route = 0;
    std::string label() const {
        if (route) return "D5-" + std::to_string(route);
        if (kind == 'A') return "A";
        const std::string loc = tg ? "-tg" : "-direct";
        if (kind == 'B') return "B" + loc;
        return std::string(1,kind) + std::to_string(unit) + "-" + std::to_string(bits) +
               loc + (local ? "-local" : "-constant");
    }
    unsigned scratch() const {
        return (local ? (1u << bits) * (bits == 7 ? 1 : 2) : 0) + (tg ? unit * 64 : 0);
    }
};

std::vector<Variant> variants(bool d5, bool bytes) {
    if (d5) {
        std::vector<Variant> v{{'A'}};
        // Keep D5-3 as the common packed-word control in both sweeps.
        if (bytes) v.push_back({'D',64,10,false,false,3});
        for (unsigned r = bytes ? 9 : 1; r <= (bytes ? 15u : 8u); ++r)
            v.push_back({'D',64,10,false,false,r});
        return v;
    }
    std::vector<Variant> v{{'A'}, {'B'}, {'B',64,10,true}};
    for (unsigned unit : {64u,256u})
        for (unsigned bits : {8u,10u,7u})
            for (bool tg : {false,true})
                for (bool local : {false,true}) {
                    v.push_back({'C',unit,bits,tg,local});
                    if (unit == 64 && bits != 7) v.push_back({'D',unit,bits,tg,local});
                }
    return v;
}

void metal_check(bool ok, NSError* err, const char* site) {
    if (!ok) throw std::runtime_error(std::string(site) + ": " +
        (err ? err.localizedDescription.UTF8String : "not available"));
}

struct Device {
    id<MTLDevice> gpu;
    id<MTLCommandQueue> queue;
    Library raw, lab;
    std::map<std::string, Pipeline> pipelines;
    std::map<unsigned, Buffer> tables;
    bool d5, byte_fields;
    Device(const char* app, const char* test, bool bitsplit, bool bytes)
        : d5(bitsplit), byte_fields(bytes) {
        gpu = MTLCreateSystemDefaultDevice();
        check(gpu && [gpu.name isEqualToString:@"Apple M3 Ultra"], "unsupported GPU, use production raw");
        queue = [gpu newCommandQueue];
        check(queue != nil, "cannot create command queue");
        raw = load(app);
        lab = load(test);
        if (d5) {
            tables[0] = copy(mg_bitsplit::packed_lut());
            tables[1] = copy(byte_fields ? mg_bitsplit::byte_lut() : mg_bitsplit::direct_lut());
        } else for (unsigned bits : {7u,8u,10u}) {
            auto data = mg_huff::lut(bits);
            tables[bits] = copy(data);
        }
        std::cout << "{\"type\":\"device\",\"name\":\"" << gpu.name.UTF8String
                  << "\",\"tg_max\":" << gpu.maxThreadgroupMemoryLength
                  << ",\"tg_threads\":128,\"m\":1,\"fc1\":true,\"fc2\":true,\"fc3\":true,\"fc6\":true}\n";
    }
    Library load(const char* path) {
        NSError* err = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        Library lib = [gpu newLibraryWithURL:url error:&err];
        metal_check(lib != nil, err, "load library");
        return lib;
    }
    Buffer alloc(size_t size) {
        auto buf = [gpu newBufferWithLength:size options:MTLResourceStorageModeShared];
        check(buf != nil, "cannot allocate shared test buffer");
        return buf;
    }
    template<typename T>
    Buffer copy(const std::vector<T>& src) {
        auto out = alloc(src.size() * sizeof(T));
        std::memcpy(out.contents, src.data(), out.length);
        return out;
    }
    Pipeline get(const Variant& v, bool dump) {
        const std::string key = v.label() + (dump ? "-audit" : "");
        auto it = pipelines.find(key);
        if (it != pipelines.end()) return it->second;
        auto lib = v.kind == 'A' && !dump ? raw : lab;
        NSString* name = v.kind == 'A' ? (dump ? @"mg_huff_raw_fp32" : @"mg_nvfp4_gemv_t1") :
                         v.route ? @"mg_bitsplit_down" : v.kind == 'C' ? @"mg_huff_expand" : @"mg_huff_t1";
        auto proto = [lib newFunctionWithName:name];
        check(proto != nil, "missing function " + key);
        MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
        bool hasRoute = false, hasAudit = false;
        for (MTLFunctionConstant* c in proto.functionConstantsDictionary.allValues) {
            unsigned index = unsigned(c.index);
            hasRoute |= index == 24 && c.type == MTLDataTypeUInt;
            hasAudit |= index == 29 && c.type == MTLDataTypeBool;
            if (c.type == MTLDataTypeUInt) {
                unsigned n = index == 24 ? (v.route ? v.route : v.bits) : index == 28 ? v.unit : 0u;
                [cv setConstantValue:&n type:c.type atIndex:index];
            } else {
                check(c.type == MTLDataTypeBool, "unexpected function constant");
                bool value = index == 1 || index == 2 || index == 3 || index == 6 ||
                    (index == 25 && v.tg) || (index == 26 && v.local) ||
                    (index == 27 && v.kind == 'B') || (index == 29 && dump);
                [cv setConstantValue:&value type:c.type atIndex:index];
            }
        }
        NSError* err = nil;
        check(!v.route || (hasRoute && hasAudit), "missing D5 specialization " + key);
        auto fn = [lib newFunctionWithName:name constantValues:cv error:&err];
        metal_check(fn != nil, err, key.c_str());
        auto pso = [gpu newComputePipelineStateWithFunction:fn error:&err];
        metal_check(pso != nil, err, key.c_str());
        const size_t bytes = pso.staticThreadgroupMemoryLength + v.scratch();
        check(pso.threadExecutionWidth == 32 && pso.maxTotalThreadsPerThreadgroup >= 128 &&
              gpu.maxThreadgroupMemoryLength >= bytes, "unsupported PSO, use production raw");
        std::cout << "{\"type\":\"pipeline\",\"variant\":\"" << key << "\",\"pso\":\""
                  << name.UTF8String << "\",\"width\":" << pso.threadExecutionWidth
                  << (v.route ? ",\"route\":" + std::to_string(v.route) : "")
                  << ",\"tg_bytes\":" << bytes << ",\"max_threads\":" << pso.maxTotalThreadsPerThreadgroup << "}\n";
        pipelines.emplace(key,pso);
        return pso;
    }
};

struct Data {
    Gemv shape;
    Buffer w, so, x, y, indexed, packed[2], out, counts;
    unsigned layer;
    uint32_t tiles;
    std::vector<uint16_t> expected;
    std::vector<uint32_t> fp32;
    // Independent CPU totals. count[0] is the true length in bits. The
    // remaining entries count greedy groups of 8 and 10 encoded bits.
    struct Stream { uint16_t bits, n8, n10; };
    std::vector<Stream> streams[2];
    std::vector<uint32_t> checksum[2];

    void build_reference(const Input& input, const mg_huff::Packed& p) {
        const unsigned u = p.unit, per = 1024u / u;
        auto& records = streams[u == 256];
        auto& sums = checksum[u == 256];
        sums.resize((tiles * per + 31u) / 32u);
        records.reserve(tiles * per);
        for (unsigned tile = 0; tile < tiles; ++tile) {
            const uint8_t* dir = p.bytes.data() + tile * 12u;
            const unsigned offset = tile / (shape.k / 512u) * shape.k + tile % (shape.k / 512u) * 256u;
            for (unsigned j = 0; j < per; ++j) {
                unsigned pos = j * (u / 2u);
                unsigned center = (dir[4u + pos / 256u] >> (pos / 128u % 2u * 4u)) & 15u;
                auto bytes = input.w.data() + offset + (pos / 256u) * (shape.k / 2u) + pos % 256u;
                unsigned bits = 0, n8 = 1, n10 = 1, a = 0, b = 0;
                for (unsigned i = 0; i < u; ++i) {
                    unsigned q = bytes[i/2u] >> ((i%2u) * 4u);
                    unsigned len = mg_huff::detail::lengths[(q - center) & 15u];
                    bits += len;
                    if (a + len > 8u) { ++n8; a = 0; }
                    if (b + len > 10u) { ++n10; b = 0; }
                    a += len;
                    b += len;
                }
                if ((bits+7u)/8u >= u/2u) records.push_back({0,0,0});
                else records.push_back({uint16_t(bits),uint16_t(n8),uint16_t(n10)});
                for (unsigned i = 0; i < u/2u; i += 16u) {
                    uint32_t q[4];
                    std::memcpy(q,bytes+i,sizeof(q));
                    sums[(tile*per+j)/32u] += (q[0] ^ q[2]) + (q[1] ^ q[3]);
                }
            }
        }
    }
    void verify_sums(const Variant& v) const {
        const auto& expected_sums = checksum[v.unit == 256];
        check(!expected_sums.empty() && std::memcmp(out.contents, expected_sums.data(),
              expected_sums.size() * sizeof(uint32_t)) == 0, "bad expansion checksum " + v.label());
    }
    Data(Device& dev, const Input& input, unsigned l, const std::string& cache, unsigned seed, bool audit)
        : shape{1,input.n,input.k,1.0f}, layer(l), tiles(input.n / 2u * (input.k / 512u)) {
        check(input.n && !(input.n & 1u) && input.k && !(input.k & 511u), "unsupported test shape");
        std::mt19937 gen(seed);
        std::vector<uint16_t> act(input.k);
        for (auto& a : act) {
            const auto sign = gen() & 0x8000u;
            a = uint16_t(sign | (0x3c00u + (gen() & 1023u)));
        }
        x = dev.copy(act);
        w = dev.copy(input.w);
        so = dev.copy(input.so);
        y = dev.alloc(input.n * 2);
        if (dev.d5) {
            auto p = mg_bitsplit::encode(input.w.data(), input.w.size(), input.n, input.k);
            unsigned shortTiles = 0, peak = 0;
            for (unsigned t = 0; t < p.tiles; ++t) {
                const auto entry = p.bytes.data() + t * 8u;
                if (mg_bitsplit::detail::load(entry + 4) & (1u << 16)) continue;
                const auto start = p.bytes.data() + mg_bitsplit::detail::load(entry);
                unsigned tilePeak = 0;
                for (unsigned j = 0; j < 32; ++j) {
                    auto q = start + 4u * j;
                    using mg_bitsplit::detail::load;
                    unsigned count = std::popcount(load(q) & load(q+128) & load(q+256));
                    tilePeak = std::max(tilePeak, count);
                }
                peak = std::max(peak, tilePeak);
                shortTiles += tilePeak <= 10;
            }
            // The payload has been verified against every source word. Vary
            // the contents of the readable tail between check and timing.
            auto digest = sha(p.bytes.data(),p.logical_size());
            if (audit) std::fill(p.bytes.begin()+p.logical_size(),p.bytes.end(),0xa5);
            packed[0] = dev.copy(p.bytes);
            if (audit) {
                out = dev.alloc(w.length);
                counts = dev.alloc(shape.n * 4u);
            }
            std::cout << "{\"type\":\"input\",\"layer\":" << l << ",\"n\":" << shape.n
                      << ",\"k\":" << shape.k << ",\"x_sha256\":\"" << sha(act.data(),act.size()*2)
                      << "\",\"raw\":" << w.length << ",\"scale_offset\":" << so.length
                      << ",\"d5\":" << packed[0].length << ",\"tiles\":" << p.tiles
                      << ",\"raw_tiles\":" << p.raw << ",\"short\":" << shortTiles
                      << ",\"wide\":" << p.tiles - p.raw - shortTiles << ",\"max_b\":" << peak
                      << ",\"input_sha256\":\"" << sha(input.w) << "\",\"affine_sha256\":\"" << input.scale_hash()
                      << "\",\"payload_sha256\":\"" << digest << "\"}\n";
            return;
        }
        indexed = dev.copy(input.indexed_raw());
        for (unsigned unit : {64u,256u}) {
            auto p = cache.empty() ? mg_huff::encode(input.w.data(),input.w.size(),input.n,input.k,unit)
                                   : restore(filename(cache,l,unit),input,l,unit);
            if (cache.empty()) mg_huff::verify(p,input.w.data(),input.w.size());
            if (audit) build_reference(input,p);
            packed[unit == 256] = dev.copy(p.bytes);
        }
        out = dev.alloc(audit ? w.length : ((tiles * 16u + 31u) / 32u) * 4u);
        counts = dev.alloc(audit ? tiles * 16u * 8u : 8u);
        std::cout << "{\"type\":\"input\",\"layer\":" << l << ",\"n\":" << shape.n
                  << ",\"k\":" << shape.k << ",\"x_sha256\":\"" << sha(act.data(),act.size()*2)
                  << "\",\"raw\":" << w.length << ",\"scale_offset\":" << so.length
                  << ",\"indexed\":" << indexed.length << ",\"h64\":" << packed[0].length
                  << ",\"h256\":" << packed[1].length << "}\n";
    }
    void encode(Encoder enc, const Variant& v, Buffer lut, bool dump) const {
        Buffer weights = v.kind == 'A' ? w : v.kind == 'B' ? indexed : packed[v.unit == 256];
        uint32_t size = uint32_t(weights.length);
        if (v.scratch()) [enc setThreadgroupMemoryLength:v.scratch() atIndex:0];
        unsigned groups;
        if (v.kind == 'C') {
            const uint32_t p[4]{tiles, shape.k, size, 0u};
            [enc setBuffer:weights offset:0 atIndex:0];
            [enc setBuffer:lut offset:0 atIndex:1];
            [enc setBuffer:out offset:0 atIndex:2];
            [enc setBuffer:counts offset:0 atIndex:3];
            [enc setBytes:p length:sizeof(p) atIndex:4];
            groups = (tiles * (1024u / v.unit) + 127u) / 128u;
        } else {
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:weights offset:0 atIndex:1];
            [enc setBuffer:so offset:0 atIndex:2];
            [enc setBuffer:y offset:0 atIndex:3];
            [enc setBytes:&shape length:sizeof(shape) atIndex:4];
            if (dump) {
                if (v.kind == 'A') [enc setBuffer:counts offset:0 atIndex:5];
                else {
                    [enc setBuffer:out offset:0 atIndex:7];
                    [enc setBuffer:counts offset:0 atIndex:8];
                }
            }
            if (v.kind != 'A') {
                [enc setBuffer:lut offset:0 atIndex:5];
                [enc setBytes:&size length:sizeof(size) atIndex:6];
            }
            groups = (shape.n + 7u) / 8u;
        }
        [enc dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    void poison(const Variant& v, bool dump) {
        if (v.kind == 'C' || dump) {
            if (dump) {
                auto src = static_cast<const uint8_t*>(w.contents);
                auto dst = static_cast<uint8_t*>(out.contents);
                for (size_t i = 0; i < w.length; ++i) dst[i] = ~src[i];
                std::memset(counts.contents,0xff,counts.length);
            } else std::memset(out.contents,0xff,out.length);
        }
        if (v.kind != 'C') {
            auto dst = static_cast<uint16_t*>(y.contents);
            std::fill_n(dst,shape.n,0x7fc1);
        }
    }
    void check_y(const Variant& v) {
        const auto result = static_cast<const uint16_t*>(y.contents);
        if (expected.empty()) {
            check(v.kind == 'A', "missing raw baseline");
            expected.assign(result,result + shape.n);
        }
        for (uint32_t i = 0; i < shape.n; ++i)
            if ((result[i] & 0x7f80u) == 0x7f80u || result[i] != expected[i])
                throw std::runtime_error(v.label() + " layer=" + std::to_string(layer) +
                    " row=" + std::to_string(i) + " BF16 got=" + std::to_string(result[i]) +
                    " expected=" + std::to_string(expected[i]));
    }
    void check_fp32(const Variant& v) {
        const auto y32 = static_cast<const uint32_t*>(counts.contents);
        if (v.kind == 'A') fp32.assign(y32,y32+shape.n);
        check(fp32.size() == shape.n, "missing raw FP32 oracle");
        for (uint32_t i = 0; i < shape.n; ++i)
            if ((y32[i] & 0x7f800000u) == 0x7f800000u || y32[i] != fp32[i])
                throw std::runtime_error(v.label() + " layer=" + std::to_string(layer) +
                     " row=" + std::to_string(i) + " FP32 got=" + std::to_string(y32[i]) +
                     " expected=" + std::to_string(fp32[i]));
        if (v.kind != 'A') compare_weights(v);
    }
    void compare_weights(const Variant& v) const {
        auto src = static_cast<const uint8_t*>(w.contents);
        auto dst = static_cast<const uint8_t*>(out.contents);
        if (std::memcmp(src,dst,w.length) != 0) {
            auto at = std::mismatch(src,src+w.length,dst).first - src;
            throw std::runtime_error(v.label() + " layer=" + std::to_string(layer) +
                " row=" + std::to_string(at / (shape.k/2)) + " byte=" + std::to_string(at));
        }
    }
    void check_image(const Variant& v) const {
        compare_weights(v);
        auto r = static_cast<const uint32_t*>(counts.contents);
        const unsigned n = tiles * (1024u / v.unit);
        uint64_t raw = 0, steps = 0, sum_max = 0;
        unsigned max_lane = 0, max_group = 0;
        for (unsigned i = 0; i < n; ++i) {
            unsigned nsteps = r[2u*i], used = r[2u*i+1u];
            if (!nsteps) ++raw;
            const auto& rec = streams[v.unit == 256][i];
            unsigned expect = v.bits == 10 ? rec.n10 : v.bits == 8 ? rec.n8 : rec.bits ? v.unit : 0u;
            if (nsteps != expect || used != rec.bits)
                throw std::runtime_error(v.label() + " stream " + std::to_string(i) + " lookup/bit mismatch");
            steps += nsteps;
            max_group = std::max(max_group,nsteps);
            if (i % 32u == 31u || i+1 == n) {
                sum_max += max_group;
                max_lane = std::max(max_lane,max_group);
                max_group = 0;
            }
        }
        std::cout << "{\"type\":\"image\",\"layer\":" << layer << ",\"variant\":\""
                  << v.label() << "\",\"streams\":" << n << ",\"raw\":" << raw
                  << ",\"steps\":" << steps << ",\"used_steps_max\":" << max_lane
                  << ",\"group_max_sum\":" << sum_max << ",\"words\":" << w.length/4 << "}\n";
    }
};

using Layers = std::vector<Data>;
void run(Device& dev, Layers& inputs, const Variant& v, unsigned repeat,
         const std::string& pair, bool dump = false) {
    @autoreleasepool {
        const auto pipeline = dev.get(v,dump);
        const auto table = dev.tables.at(dev.d5 ? unsigned(v.route >= 6) : v.bits);
        for (auto& d : inputs) d.poison(v,dump);
        const auto start = Clock::now();
        auto cb = [dev.queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        check(cb && enc, "no command encoder");
        [enc setComputePipelineState:pipeline];
        for (unsigned i = 0; i < repeat; ++i)
            for (const auto& d : inputs) d.encode(enc,v,table,dump);
        [enc endEncoding];
        [cb commit];
        double submit = us(start);
        [cb waitUntilCompleted];
        double wall = us(start);
        metal_check(cb.status == MTLCommandBufferStatusCompleted, cb.error, v.label().c_str());
        const double gpu = checked_gpu_us(cb.GPUStartTime, cb.GPUEndTime, submit, wall,
                                          inputs.front().shape.n == 2);
        uint64_t guard = 0;
        for (auto& d : inputs) {
            if (v.kind != 'C') {
                d.check_y(v);
                if (dump) d.check_fp32(v);
            } else if (dump) d.check_image(v);
            else {
                if (pair == "checksum") d.verify_sums(v);
                const uint32_t* a = static_cast<const uint32_t*>(d.out.contents);
                const size_t groups = (d.tiles * (1024u / v.unit) + 31u) / 32u;
                guard += std::accumulate(a,a+groups,uint64_t(0));
            }
        }
        std::cout << "{\"type\":\"" << (dump ? "audit" : "run") << "\",\"pair\":\"" << pair
                  << "\",\"variant\":\"" << v.label() << "\",\"waits\":1,\"repeat\":" << repeat
                  << ",\"dispatches\":" << repeat * inputs.size() << ",\"checksum\":" << guard
                  << ",\"wall_us\":" << wall << ",\"submit_us\":" << submit << ",\"gpu_us\":" << gpu
                  << ",\"bit_exact\":" << ((v.kind != 'C' || dump) ? "true" : "null") << "}\n";
    }
}

void synthetic(Device& dev) {
    std::mt19937 gen(1760);
    unsigned count = 0;
    for (unsigned k : {512u,4096u,6656u,19968u}) {
        for (unsigned pat = 0; pat < (dev.d5 ? 27u : 19u); ++pat) @autoreleasepool {
            Input in(2,k);
            for (size_t i = 0; i < in.w.size(); ++i) {
                if (pat < 16) in.w[i] = uint8_t(pat * 17u);
                else if (pat == 16 || (pat == 18 && (i / 32u) % 3u == 0)) in.w[i] = uint8_t(gen());
                else {
                    const auto high = 5u + gen() % 6u;
                    in.w[i] = uint8_t(16u * high + 5u + gen() % 6u);
                }
            }
            if (pat >= 19) {
                for (size_t i = 0; i < in.w.size(); ++i) {
                    size_t group = i % 128, tile = (i % (k / 2)) / 256;
                    switch (pat) {
                    case 19: in.w[i] = 0x5b; break;
                    case 20: in.w[i] = 0x2e; break;
                    case 21: in.w[i] = group < 16 ? 0x2e : 0x88; break;
                    case 22: in.w[i] = group < 42 ? 0x1f : 0x88; break;
                    case 23: in.w[i] = group < 43 ? 0x1f : 0x88; break;
                    case 24: in.w[i] = tile % 2 ? 0x08 : 0x1f; break;
                    case 25: in.w[i] = i % 2 ? 0x38 : 0xc8; break;
                    case 26: in.w[i] = i % 4 ? 0x8b : 0xe2; break;
                    }
                }
            }
            for (auto& a : in.so) a = (0xc800u << 16) | (0x3100u + (gen() & 511u));
            Layers inputs;
            inputs.emplace_back(dev,in,count,"",1760u+count,true);
            for (const auto& v : variants(dev.d5, dev.byte_fields)) {
                if (v.kind != 'C') run(dev,inputs,v,1,"synth");
                run(dev,inputs,v,1,"synth",true);
                if (v.kind == 'C') run(dev,inputs,v,1,"checksum");
            }
            ++count;
        }
    }
    if (!dev.d5) return;
    // Ten B symbols consume 30 bits. Eleven require a second source word.
    for (unsigned n : {10u,11u}) @autoreleasepool {
        Input in(2,512);
        for (size_t i = 0; i < in.w.size(); ++i) {
            const auto j = i % 128;
            in.w[i] = n == 10 ? (j % 16 < 5 ? 0x2e : 0x88) :
                       j < 5 ? 0x2e : j == 5 ? 0x28 : 0x88;
        }
        for (auto& a : in.so) a = (0xc800u << 16) | 0x3141u;
        Layers inputs;
        inputs.emplace_back(dev,in,count,"",1760u+count,true);
        for (const auto& v : variants(true, dev.byte_fields)) {
            run(dev,inputs,v,1,"synth");
            run(dev,inputs,v,1,"synth",true);
        }
        ++count;
    }
}

void real(Device& dev, char** args, bool audit) {
    SafetensorsFile model;
    model.open_dir(args[0]);
    const std::string set = args[2];
    unsigned pair = number(args[3]);
    unsigned repeat = set == "25" ? 16 : set == "three" ? 6 : 1;
    check(set == "25" || set == "three" || set == "all", "unsupported layer set");
    Layers inputs;
    const auto start = Clock::now();
    for (unsigned i = 0; i < 52; ++i) @autoreleasepool {
        if ((set == "25" && i != 25) || (set == "three" && i != 0 && i != 25 && i != 51)) continue;
        inputs.emplace_back(dev,Input::load(model,i),i,args[1],1760u+i,audit);
    }
    std::cout << "{\"type\":\"load\",\"layers\":" << inputs.size() << ",\"restore_us\":" << us(start) << "}\n";
    auto list = variants(dev.d5, dev.byte_fields);
    if (audit) {
        for (const auto& v : list) {
            if (v.kind != 'C') run(dev,inputs,v,1,"check");
            run(dev,inputs,v,1,"check",true);
            if (v.kind == 'C') run(dev,inputs,v,1,"checksum");
        }
        for (const auto& d : inputs)
            std::cout << "{\"type\":\"oracle\",\"layer\":" << d.layer << ",\"rows\":" << d.expected.size()
                      << ",\"fp32_sha256\":\"" << sha(d.fp32.data(),d.fp32.size()*4)
                      << "\",\"sha256\":\"" << sha(d.expected.data(),d.expected.size()*2) << "\"}\n";
        return;
    }
    const Variant base = list.front();
    list.erase(list.begin());
    // Load and specialize everything before time measurement. One process
    // contributes a single paired observation per variant, regardless of repeats.
    dev.get(base,false);
    for (const auto& v : list) dev.get(v,false);
    run(dev,inputs,base,1,"init");
    std::mt19937 rng(1760u+pair);
    for (int phase = -2; phase <= 0; ++phase) {
        std::shuffle(list.begin(),list.end(),rng);
        for (const auto& v : list) {
            unsigned parity = unsigned(pair + (phase+2) + (v.route ? v.route : v.bits) + v.tg + v.local + v.kind) & 1u;
            std::string id = (phase < 0 ? "warm" + std::to_string(-phase) : "sample") + (":" + v.label());
            for (auto z : {parity,1u-parity}) run(dev,inputs,z ? v : base,repeat,id);
        }
    }
    if (dev.byte_fields) {
        // Same byte fields, same table. Only the path from codes to the
        // dot products changes. Rotate the three group sizes across blocks.
        for (unsigned block = 0; block < 6; ++block) {
            for (unsigned j = 0; j < 3; ++j) {
                const unsigned g = (uint64_t(j) + block + pair) % 3;
                const unsigned first = (pair + g + block) & 1;
                const auto id = "repack:" + std::to_string(block) + ":" + std::to_string(g);
                for (auto z : {first, 1u - first, 1u - first, first}) {
                    Variant v{'D',64,10,false,false,9 + 2*g + z};
                    run(dev, inputs, v, repeat, id);
                }
            }
        }
    }
    // Bind this process's BF16 reference to the independent audit after timing.
    for (const auto& d : inputs)
        std::cout << "{\"type\":\"timed_oracle\",\"layer\":" << d.layer << ",\"rows\":" << d.expected.size()
                  << ",\"sha256\":\"" << sha(d.expected.data(),d.expected.size()*2) << "\"}\n";
}
} // namespace

int main(int argc,char** argv) {
    try {
        @autoreleasepool {
            std::cout << std::setprecision(12) << std::unitbuf;
            const bool bytes = argc > 1 && std::string(argv[1]) == "--d5-bytes";
            const bool d5 = bytes || (argc > 1 && std::string(argv[1]) == "--d5");
            if (d5) { ++argv; --argc; }
            check(argc == 4 || argc == 8,
                  "usage: mg_huff_down [--d5|--d5-bytes] APP.metallib LAB.metallib synth | check|time MODEL CACHE 25|three|all PAIR");
            const std::string mode = argv[3];
            Device dev(argv[1],argv[2],d5,bytes);
            if (mode == "synth" && argc == 4) synthetic(dev);
            else if ((mode == "check" || mode == "time") && argc == 8) real(dev,argv+4,mode=="check");
            else throw std::runtime_error("invalid mode or arguments");
            std::cout << "{\"type\":\"done\",\"mode\":\"" << mode << "\"}\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
