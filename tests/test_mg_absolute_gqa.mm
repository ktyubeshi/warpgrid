// Independent W78 synthetic test. Only the four opt-in GQA kernels and the
// common GQA reducer are dispatched. No model, tokenizer, or command runner.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr uint32_t T=8, HQ=32, HK=2, HD=128, G=HQ/HK, D=HQ*HD, KV=HK*HD;
constexpr NSUInteger pad=256;
constexpr uint16_t poison=0x7fc1, fence=0x7fcd;
struct Params {
    uint64_t stride;
    uint32_t rows, start, hq, hk, hd, cap, window, slot, splits, padded, balanced, spare;
};
static_assert(sizeof(Params)==56);
struct Path { uint32_t depth, packed; };
static_assert(sizeof(Path)==8);
struct Case {
    const char* label;
    uint32_t center, bt, window, splits, balanced;
    bool uniform=false, exact_cap=false;
};

uint16_t bf(float x) {
    uint32_t u=std::bit_cast<uint32_t>(x);
    return uint16_t((u+0x7fffu+((u>>16)&1u))>>16);
}
float fp(uint16_t x) { return std::bit_cast<float>(uint32_t(x)<<16); }
uint16_t signal(uint32_t pos, uint32_t column, uint32_t kind) {
    // Exactly representable BF16 values, identical at any physical index.
    uint32_t z=pos*0x9e3779b9u+column*0x85ebca6bu+kind*0xc2b2ae35u;
    z^=z>>16; z*=0x7feb352du; z^=z>>15; z*=0x846ca68bu; z^=z>>16;
    return bf(float(int(z>>24)-128)/64.f);
}

struct Buffer {
    id<MTLBuffer> mem;
    NSUInteger bytes;
    Buffer(id<MTLDevice> dev, NSUInteger n): bytes(n) {
        mem=[dev newBufferWithLength:n+2*pad options:MTLResourceStorageModeShared];
        if (!mem) throw std::runtime_error("buffer allocation");
        std::fill_n(static_cast<uint16_t*>(mem.contents),mem.length/2,fence);
        std::fill_n(data<uint16_t>(),bytes/2,poison);
    }
    template<class U> U* data() const {
        return reinterpret_cast<U*>(static_cast<unsigned char*>(mem.contents)+pad);
    }
    void bind(id<MTLComputeCommandEncoder> e, NSUInteger index) const {
        [e setBuffer:mem offset:pad atIndex:index];
    }
    void check() const {
        auto* p=static_cast<uint16_t*>(mem.contents);
        for (NSUInteger i=0;i<pad/2;++i)
            if (p[i]!=fence || p[(pad+bytes)/2+i]!=fence)
                throw std::runtime_error("buffer guard modified");
    }
};

// A negative leaf depth denotes an ordinary eight-row call. Depth 8 is a
// full tree chain. Depths 0..7 poison every node outside one accepted path.
struct Layout {
    bool tree;
    std::array<Path,T> paths{};
    std::array<bool,T> live{};
    explicit Layout(int depth): tree(depth>=0) {
        const int selected=depth<0 || depth==8 ? 7 : depth;
        constexpr int gaps[T]={0,0,0,1,1,2,3,5}; // final path 0 -> 2 -> 5 -> 7
        for (int row=1; row<int(T); ++row) {
            const int parent=selected==3 ? gaps[row] : (row>8-selected ? row-1 : 0);
            const auto prev=paths[parent];
            const auto d=prev.depth+1;
            paths[row]={d,prev.packed | (uint32_t(row)<<(4*d))};
        }
        const auto tip=paths[selected ? 7 : 0];
        if (int(tip.depth)!=selected) throw std::logic_error("bad test path");
        for (uint32_t d=0;d<=tip.depth;++d) live[(tip.packed>>(4*d))&15u]=true;
    }
};

// Count valid positions for this row/split using absolute coordinates, without
// consulting either the physical query group or the node's ordinal.
uint32_t mass(const Case& c, uint32_t pos, uint32_t split) {
    const auto base=pos-pos%c.bt;
    const auto low=[&](uint32_t x){ return c.window && x>=c.window ? x+1-c.window : 0u; };
    const uint32_t start=low(base), end=base+c.bt, blocks=(end-start+63)/64;
    auto boundary=[&](uint32_t s) {
        const auto block=c.balanced ? s*blocks/c.splits : s*((blocks+c.splits-1)/c.splits);
        return std::min(end,start+block*64);
    };
    auto a=std::max(low(pos),boundary(split)), b=std::min(pos+1,boundary(split+1));
    return b>a ? b-a : 0u;
}

struct Record {
    uint32_t anchor, row;
    int tree_depth;
    std::vector<uint16_t> out;
    std::vector<float> ml, partial;
};

struct Harness {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> sram, tree_sram, devq, tree_devq, reduce;
    std::map<uint32_t,Record> reference;
    uint64_t commands=0, matches=0, partial_rows=0, empty=0, analytic=0;
    uint64_t bf_diff=0, ml_diff=0, po_diff=0, poison_fail=0, analytic_fail=0;
    float max_delta=0;
    bool first=true;

    explicit Harness(const char* filename) {
        device=MTLCreateSystemDefaultDevice();
        if (!device || !(queue=[device newCommandQueue])) throw std::runtime_error("Metal unavailable");
        NSError* err=nil;
        NSURL* url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:filename]];
        auto lib=[device newLibraryWithURL:url error:&err];
        if (!lib) throw std::runtime_error(err ? err.localizedDescription.UTF8String : "metallib unavailable");
        auto load=[&](NSString* name) -> id<MTLComputePipelineState> {
            NSError* failure=nil;
            id<MTLFunction> fn=[lib newFunctionWithName:name];
            if (fn.functionConstantsDictionary.count)
                fn=[lib newFunctionWithName:name constantValues:[MTLFunctionConstantValues new] error:&failure];
            if (!fn) throw std::runtime_error(std::string("missing kernel ")+name.UTF8String);
            auto ps=[device newComputePipelineStateWithFunction:fn error:&failure];
            if (!ps) throw std::runtime_error(failure ? failure.localizedDescription.UTF8String : "pipeline");
            if (ps.threadExecutionWidth!=32 ||
                ps.maxTotalThreadsPerThreadgroup<([name hasSuffix:@"reduce"]?128u:256u))
                throw std::runtime_error("unsupported threadgroup size");
            return ps;
        };
        sram=load(@"mg_abs_gqa_sram_32x64");
        tree_sram=load(@"mg_abs_tree_gqa_sram_32x64");
        devq=load(@"mg_abs_gqa_devq_64x64");
        tree_devq=load(@"mg_abs_tree_gqa_devq_64x64");
        reduce=load(@"mg_attn_gqa_splitkv_reduce");
        std::printf("device=%s kernels=4 reducer=1\n", device.name.UTF8String);
    }

    void audit(const Case& c, int depth, uint32_t anchor, uint32_t row, uint32_t pos,
               const uint16_t* result, const float* ml, const float* partial) {
        const uint32_t n=HQ*c.splits;
        auto [it,added]=reference.try_emplace(pos);
        Record& r=it->second;
        if (added) {
            if (depth>=0) throw std::logic_error("missing ordinary-chain reference");
            r.anchor=anchor; r.row=row; r.tree_depth=depth;
            r.out.assign(result,result+D);
            if (c.splits>1) {
                r.ml.assign(ml,ml+2*n);
                r.partial.assign(partial,partial+n*HD);
            }
        } else ++matches;
        auto failure=[&](const char* type,uint32_t index,float lhs,float rhs) {
            if (!first) return;
            first=false;
            std::fprintf(stderr,"FIRST case=%s pos=%u ref_anchor=%u ref_row=%u anchor=%u row=%u "
                                "tree_depth=%d kind=%s idx=%u ref=%.9g got=%.9g\n",
                         c.label,pos,r.anchor,r.row,anchor,row,depth,type,index,double(lhs),double(rhs));
        };
        for (uint32_t i=0;i<D;++i) {
            const auto a=fp(r.out[i]), b=fp(result[i]);
            if (!std::isfinite(b)) { ++poison_fail; failure("nonfinite",i,a,b); }
            if (result[i]!=r.out[i]) {
                ++bf_diff; max_delta=std::max(max_delta,std::abs(a-b)); failure("out",i,a,b);
            }
            if (c.uniform) {
                // Q=gate=0, one marked value per 257 positions, 2048 live keys.
                // BF16 exactly represents count / 4096 after softmax and sigmoid.
                const uint32_t lo=pos+1-c.window, phase=(i/HD/G)*HD+i%HD;
                const uint32_t first_marked=lo+(phase+257-lo%257)%257;
                const auto count=1+(pos-first_marked)/257;
                const auto want=bf(float(count)/4096.f);
                ++analytic;
                if (result[i]!=want) { ++analytic_fail; failure("uniform",i,fp(want),b); }
            }
        }
        if (c.splits==1) return;
        ++partial_rows;
        for (uint32_t i=0;i<n;++i) {
            const auto count=mass(c,pos,i%c.splits);
            const float m=ml[i*2], l=ml[i*2+1];
            if (!count) {
                ++empty;
                if (m!=-FLT_MAX || l!=0.f) { ++poison_fail; failure("empty",i,0,l); }
                // Early-return splits intentionally leave poisoned partial O.
                continue;
            }
            if (!(std::isfinite(m) && std::isfinite(l) && l>0.f)) {
                ++poison_fail; failure("mass",i,float(count),l);
            }
            if (c.uniform && (m!=0.f || l!=float(count))) {
                ++analytic_fail; failure("uniform_mass",i,float(count),l);
            }
            for (uint32_t j=i*2;j<i*2+2;++j)
                if (std::bit_cast<uint32_t>(r.ml[j])!=std::bit_cast<uint32_t>(ml[j])) {
                    ++ml_diff; failure("part_ml",j,r.ml[j],ml[j]);
                }
            for (uint32_t j=i*HD;j<(i+1)*HD;++j) {
                if (!std::isfinite(partial[j])) { ++poison_fail; failure("nonfinite_part",j,0,partial[j]); }
                if (std::bit_cast<uint32_t>(r.partial[j])!=std::bit_cast<uint32_t>(partial[j])) {
                    ++po_diff; failure("part_o",j,r.partial[j],partial[j]);
                }
            }
        }
    }

    void issue(const Case& c, uint32_t start, int depth) {
        @autoreleasepool {
            Layout layout(depth);
            const bool tree=layout.tree, wide=c.bt==4;
            const uint32_t cap=c.window ? 10240 : (c.exact_cap ? start+T : c.center+T+8);
            const auto begin=c.window && start>=c.window ? start+1-c.window : 0u;
            const auto end=tree?start:start+T;
            if (end-begin>cap) throw std::logic_error("bad test capacity");
            const uint32_t n=T*HQ*c.splits;
            Buffer q(device,T*D*2), gate(device,T*D*2), out(device,T*D*2);
            Buffer k(device,cap*KV*2), v(device,cap*KV*2);
            Buffer tree_k(device,T*KV*2), tree_v(device,T*KV*2), paths(device,T*sizeof(Path));
            Buffer ml(device,8*n), partial(device,4*n*HD);
            auto fill_kv=[&](Buffer& keys, Buffer& values, uint32_t row, uint32_t pos) {
                auto* kp=keys.data<uint16_t>()+row*KV;
                auto* vp=values.data<uint16_t>()+row*KV;
                for (uint32_t i=0;i<KV;++i) {
                    kp[i]=signal(pos,i,2);
                    vp[i]=c.uniform ? bf(pos%257==i ? 1.f : 0.f) : signal(pos,i,3);
                }
            };
            // Everything outside the valid conventional union or tree prefix
            // remains NaN, including window-evicted keys and rounded tile tails.
            for (uint32_t pos=begin;pos<end;++pos) fill_kv(k,v,pos%cap,pos);
            std::memcpy(paths.data<Path>(),layout.paths.data(),T*sizeof(Path));
            for (uint32_t row=0;row<T;++row) {
                if (!layout.live[row]) continue;
                const uint32_t pos=start+layout.paths[row].depth;
                if (tree) fill_kv(tree_k,tree_v,row,pos);
                for (uint32_t i=0;i<D;++i) {
                    const auto idx=wide ? ((i/(HD*G))*T+row)*(HD*G)+i%(HD*G) : row*D+i;
                    q.data<uint16_t>()[idx]=c.uniform ? 0 : signal(pos,i,0);
                    gate.data<uint16_t>()[row*D+i]=c.uniform ? 0 : signal(pos,i,1);
                }
            }
            const Params p{uint64_t(cap)*KV,T,start,HQ,HK,HD,cap,c.window,0,c.splits,T,c.balanced,0};
            id<MTLCommandBuffer> cb=[queue commandBuffer];
            id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
            if (!cb || !e) throw std::runtime_error("command creation");
            auto kernel=wide ? (tree?tree_devq:devq) : (tree?tree_sram:sram);
            [e setComputePipelineState:kernel];
            q.bind(e,0); gate.bind(e,1); k.bind(e,2); v.bind(e,3); out.bind(e,4);
            ml.bind(e,5); partial.bind(e,6);
            [e setBytes:&p length:sizeof(p) atIndex:7];
            if (tree) { paths.bind(e,8); tree_k.bind(e,9); tree_v.bind(e,10); }
            const uint32_t groups=tree ? T : (start%c.bt + T+c.bt-1)/c.bt;
            [e dispatchThreadgroups:MTLSizeMake(HK,groups,c.splits)
                threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            if (c.splits>1) {
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [e setComputePipelineState:reduce];
                ml.bind(e,0); partial.bind(e,1); gate.bind(e,2); out.bind(e,3);
                [e setBytes:&p length:sizeof(p) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(HQ/4,T,1)
                    threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            }
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.status!=MTLCommandBufferStatusCompleted || cb.error)
                throw std::runtime_error(cb.error ? cb.error.localizedDescription.UTF8String : "command failed");
            ++commands;
            for (auto* b : {&q,&gate,&out,&k,&v,&tree_k,&tree_v,&paths,&ml,&partial}) b->check();
            for (uint32_t row=0;row<T;++row) {
                if (!layout.live[row]) continue;
                const uint32_t pos=start+layout.paths[row].depth;
                audit(c,depth,start,row,pos,out.data<uint16_t>()+row*D,
                      ml.data<float>()+row*HQ*c.splits*2,partial.data<float>()+row*HQ*c.splits*HD);
            }
        }
    }

    bool run(const Case& c) {
        reference.clear();
        first=true; max_delta=0;
        commands=matches=partial_rows=empty=analytic=0;
        bf_diff=ml_diff=po_diff=poison_fail=analytic_fail=0;
        for (int i=0;i<8;++i) {
            const auto start=c.center-uint32_t(i);
            issue(c,start,-1); // all eight real queries in the normal path
            issue(c,start,8);  // full eight-node chain in tree scratch
            issue(c,start,i);  // center appears at depth i despite unrelated siblings
        }
        const bool ok=!(bf_diff || ml_diff || po_diff || poison_fail || analytic_fail);
        auto count=[](uint64_t n){return static_cast<unsigned long long>(n);};
        std::printf("%s case=%s center=%u bt=%u window=%u splits=%u balanced=%u "
                    "commands=%llu shared_rows=%llu partial_rows=%llu empty=%llu analytic=%llu "
                    "out_diff=%llu max_abs=%.9g ml_diff=%llu po_diff=%llu bad=%llu analytic_bad=%llu\n",
                    ok?"PASS":"FAIL",c.label,c.center,c.bt,c.window,c.splits,c.balanced,
                    count(commands),count(matches),count(partial_rows),count(empty),count(analytic),
                    count(bf_diff),double(max_delta),count(ml_diff),count(po_diff),
                    count(poison_fail),count(analytic_fail));
        std::fflush(stdout);
        return ok;
    }
};

constexpr Case cases[]={
    {"sram8212_default",8212,2,2048,16,0}, {"devq8212_default",8212,4,2048,16,0},
    {"sram8208_default",8208,2,2048,16,0}, {"sram8212_full",8212,2,0,16,0},
    {"sram8212",8212,2,2048,16,1}, {"devq8212",8212,4,2048,16,1},
    {"sram_analytic",8212,2,2048,16,1,true}, {"devq_analytic",8212,4,2048,16,1,true},
    {"sram_wrap",10240,2,2048,16,0}, {"devq_wrap",10240,4,2048,16,0},
    {"sram_dense",8212,2,0,16,1}, {"devq_dense",12295,4,0,32,1},
    {"devq_last",16383,4,0,32,0,false,true},
    {"sram_unsplit",8212,2,2048,1,1}, {"devq_unsplit",8212,4,2048,1,1},
    {"sram_empty",2048,2,2048,64,0}, {"devq_empty",2048,4,2048,64,1},
    {"sram_33",10243,2,2048,33,1,true}, {"devq_3",10243,4,2048,3,1,true},
};
} // namespace

int main(int argc,char** argv) {
    if (argc<2 || argc>3) {
        std::fprintf(stderr,"usage: %s /path/to/kernels.metallib [case]\n",argv[0]);
        return 2;
    }
    @autoreleasepool {
        try {
            Harness h(argv[1]);
            int tested=0,failed=0;
            for (const auto& c : cases) {
                if (argc==3 && std::strcmp(argv[2],c.label)) continue;
                ++tested;
                if (!h.run(c)) ++failed;
            }
            if (!tested) throw std::runtime_error("unknown case");
            std::printf("tested=%d failed=%d\n",tested,failed);
            return failed ? 1 : 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr,"FAIL %s\n",e.what());
            return 2;
        }
    }
}
