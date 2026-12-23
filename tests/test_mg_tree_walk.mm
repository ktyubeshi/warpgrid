// Single-command GPU walk test. Synthetic inputs and 52 independent KV
// destination pairs. No model or tokenizer is opened.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "mg_tree_cases.hpp"
#include <cstring>

namespace {
using namespace mg_tree_test;
using Buffer = id<MTLBuffer>;
using Encoder = id<MTLComputeCommandEncoder>;
using Pipeline = id<MTLComputePipelineState>;
constexpr uint32_t layers=52, taps=5, width=6656, kv=256;
constexpr size_t pad=256;
struct Receipt {
    TreeDecision walk;
    uint32_t sequence, pos, rows, remaining;
};
static_assert(sizeof(Receipt)==284 && alignof(Receipt)==4 && offsetof(Receipt,sequence)==268);
struct Ctl { uint32_t sequence, pos, rows, remaining; };
struct Path { uint32_t depth, packed; };
static_assert(sizeof(Ctl)==16 && sizeof(Path)==8);

struct Guard {
    Buffer b;
    size_t bytes;
    Guard(id<MTLDevice> d, size_t bytes):bytes(bytes) {
        b=[d newBufferWithLength:bytes+2*pad options:MTLResourceStorageModeShared];
        expect(b && b.contents,"shared allocation");
        std::memset(b.contents,0xa5,b.length);
    }
    template<class U> U* data() const {
        return reinterpret_cast<U*>(static_cast<unsigned char*>(b.contents)+pad);
    }
    void put(const void* in) const { std::memcpy(data<unsigned char>(),in,bytes); }
    void bind(Encoder e,NSUInteger i,size_t off=0) const {
        expect(off<bytes && off%pad==0,"invalid buffer offset");
        [e setBuffer:b offset:pad+off atIndex:i];
    }
    void check() const {
        const auto p=static_cast<const unsigned char*>(b.contents);
        for (size_t i=0;i<pad;++i)
            expect(p[i]==0xa5 && p[i+pad+bytes]==0xa5,"guard modified");
    }
};

// Exercise every accepted length with a deterministic level-wise chain.
// This is a genuine best-first plan: only rank zero has cost below 100.
Fixture chain() {
    Fixture f{};
    auto& in=f.input;
    in.params={42,202048,7,7,2,{97,98}};
    for (uint32_t i=0;i<in.ids.size();++i) in.ids[i]=int32_t(100+i);
    for (uint32_t i=0;i<in.scores.size();++i) in.scores[i]=i%16 ? -100.f : 0.f;
    expect(mg_tree_build(f.expected,in.params,in.ids,in.scores) && f.expected.max_depth==7,
           "chain build");
    for (uint32_t n=1;n<=8;++n) {
        auto& w=f.checks.emplace_back();
        w.remaining=8;
        w.targets.fill(999);
        for (uint32_t j=1;j<n;++j) w.targets[j-1]=f.expected.node[j].token;
        w.targets[n-1]=n%2 ? 97 : 98;
        expect(mg_tree_walk(w.expected,f.expected,in.params,w.targets,w.remaining) &&
               w.expected.count==n,"chain walk");
    }
    return f;
}

enum class Fault {
    none, launch, stale, rank, mask, cost, negative, parent, depth, duplicate, token,
    path, source, target, score, id, zeroSequence, zeroRemaining, rows, overflow, stopAnchor,
    nextGeneration, otherPos, otherRows, otherLimit
};

struct Runner {
    id<MTLDevice> d;
    id<MTLCommandQueue> q;
    Pipeline build, prepare=nil, walk, copy, compact;
    unsigned calls=0, passed=0, denied=0, stale=0, built=0;
    explicit Runner(const char* path,bool requirePrepare) {
        d=MTLCreateSystemDefaultDevice();
        expect(d && (q=[d newCommandQueue]),"device unavailable");
        NSURL* url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        NSError* error=nil;
        auto lib=[d newLibraryWithURL:url error:&error];
        if (!lib) throw std::runtime_error(error.localizedDescription.UTF8String);
        auto pipeline=[&](NSString* name,NSUInteger n)->Pipeline {
            auto f=[lib newFunctionWithName:name];
            expect(f!=nil,"missing pipeline");
            NSError* err=nil;
            auto p=[d newComputePipelineStateWithFunction:f error:&err];
            expect(p && p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=n,
                   "pipeline unavailable");
            return p;
        };
        build=pipeline(@"mg_tree_build",32);
        walk=pipeline(@"mg_tree_device_walk",32);
        copy=pipeline(@"mg_tree_selected_kv",64);
        compact=pipeline(@"mg_tree_selected_taps",128);
        if ([lib newFunctionWithName:@"mg_tree_prepare"]) prepare=pipeline(@"mg_tree_prepare",32);
        expect(!requirePrepare || prepare!=nil,"need full Metal library");
    }

    void issue(const Fixture& f,const Walk& w,Fault fault,bool gpuBuild=false) {
        @autoreleasepool {
            Inputs in=f.input;
            auto plan=f.expected;
            auto targets=w.targets;
            const uint32_t n=plan.rows, stride=16+n+2;
            const size_t span=size_t(n)*kv*sizeof(uint16_t);
            expect((n==8 || n==16) && mg_tree_validate_sources(plan,in.params,in.ids,in.scores),
                   "invalid source fixture");
            TreeDecision truth{};
            expect(mg_tree_walk(truth,plan,in.params,targets,w.remaining) &&
                   !std::memcmp(&truth,&w.expected,sizeof(truth)),"fixture disagreement");
            Ctl ctl{++calls,9,n,w.remaining};
            std::array<uint32_t,16> ready{};
            std::array<int32_t,16> tokens{};
            std::array<Path,16> paths{};
            for(uint32_t i=0;i<n;++i) {
                const auto& v=plan.node[i];
                ready[i]=ctl.sequence;
                tokens[i]=v.token;
                paths[i]={uint32_t(v.depth),i ? paths[v.parent].packed | (i<<(4u*v.depth)) : 0u};
            }
            Ctl tag=ctl;
            uint32_t error=kMgTreeBadPlan;
            bool mismatch=false;
            switch(fault) {
                case Fault::none: error=0; break;
                case Fault::launch: error=kMgTreeBadLaunch; break;
                case Fault::stale: --ready[n-1]; break;
                case Fault::rank: plan.node[1].source_rank=16; break;
                case Fault::mask: plan.node[n-1].ancestors_lo^=1; break;
                case Fault::cost: plan.cost[n-1]=NAN; break;
                case Fault::negative: plan.cost[n-1]=-0.1f; break;
                case Fault::parent: plan.node[n-1].parent=int(n-1); break;
                case Fault::depth: plan.node[n-1].depth=8; break;
                case Fault::duplicate: in.ids.back()=in.ids[96]; error=kMgTreeDuplicateId; break;
                case Fault::token: tokens[n-1]^=1; break;
                case Fault::path: paths[n-1].packed^=1; break;
                case Fault::source: std::swap(in.ids[0],in.ids[1]); break;
                case Fault::target: targets[n-1]=-1; error=kMgTreeBadTarget; break;
                case Fault::score: in.scores.back()=-INFINITY; error=kMgTreeNonfinite; break;
                case Fault::id: in.ids.back()=int(in.params.vocab_size); error=kMgTreeBadId; break;
                case Fault::zeroSequence: ctl.sequence=0; error=kMgTreeBadSize; break;
                case Fault::zeroRemaining: ctl.remaining=0; error=kMgTreeBadSize; break;
                case Fault::rows: ctl.rows=n==8 ? 16 : 8; error=kMgTreeBadSize; break;
                case Fault::overflow: ctl.pos=0x7ffffff8u; error=kMgTreeBadSize; break;
                case Fault::stopAnchor:
                    in.params.stop_count=1; in.params.stop_ids[0]=in.params.anchor;
                    error=kMgTreeStopAnchor; break;
                case Fault::nextGeneration: ++tag.sequence; mismatch=true; break;
                case Fault::otherPos: ++tag.pos; mismatch=true; break;
                case Fault::otherRows: tag.rows=n==8 ? 16 : 8; mismatch=true; break;
                case Fault::otherLimit: ++tag.remaining; mismatch=true; break;
            }
            if (mismatch) error=0;
            else tag=ctl;
            const bool apply=!error && !mismatch;

            Guard bplan(d,sizeof(plan)), ids(d,sizeof(in.ids)), scores(d,sizeof(in.scores)),
                  out(d,sizeof(Receipt)), target(d,n*4), stamps(d,n*4), tok(d,n*4), pathsBuf(d,n*8),
                  k(d,layers*span), v(d,layers*span), tapsBuf(d,size_t(taps)*stride*width*2);
            ids.put(in.ids.data()); scores.put(in.scores.data()); target.put(targets.data());
            if (!gpuBuild) bplan.put(&plan);
            if (!(gpuBuild && prepare)) {
                stamps.put(ready.data()); tok.put(tokens.data()); pathsBuf.put(paths.data());
            }
            // Fresh private output starts invalid. No GPU data is inspected
            // between optional build, optional prepare, approval and gathers.
            std::memset(out.data<uint8_t>(),0,out.bytes);
            std::vector<Guard> liveK,liveV;
            // Every fourth layer is dense. Other layers deliberately wrap
            // between accepted rows 1 and 2 when the walk reaches depth 2.
            auto capacity=[](unsigned l)->uint32_t{return l%4==3 ? 24u : 11u;};
            for(uint32_t l=0;l<layers;++l) {
                const size_t bytes=size_t(capacity(l))*kv*2;
                liveK.emplace_back(d,bytes); liveV.emplace_back(d,bytes);
            }
            auto word=[](size_t i,unsigned seed) {
                return uint16_t((i*197u+seed*997u) ^ ((i>>8u)*173u));
            };
            for(size_t i=0;i<k.bytes/2;++i) {
                k.data<uint16_t>()[i]=word(i,1);
                v.data<uint16_t>()[i]=word(i,2);
            }
            for(size_t i=0;i<tapsBuf.bytes/2;++i) tapsBuf.data<uint16_t>()[i]=word(i,3);

            auto cb=[q commandBuffer];
            auto enc=[cb computeCommandEncoder];
            expect(cb && enc,"command setup");
            auto launch=[&](NSUInteger x,NSUInteger y,NSUInteger z,NSUInteger width) {
                [enc dispatchThreadgroups:MTLSizeMake(x,y,z)
                    threadsPerThreadgroup:MTLSizeMake(width,1,1)];
            };
            if (gpuBuild) {
                expect(fault==Fault::none,"fault requires fixed plan");
                [enc setComputePipelineState:build];
                ids.bind(enc,0); scores.bind(enc,1); bplan.bind(enc,2);
                [enc setBytes:&in.params length:sizeof(in.params) atIndex:3];
                launch(1,1,1,32);
                if (prepare) {
                    const uint32_t setup[]={n,in.params.vocab_size,ctl.sequence,uint32_t(in.params.anchor)};
                    [enc setComputePipelineState:prepare];
                    bplan.bind(enc,0); tok.bind(enc,1); pathsBuf.bind(enc,2); stamps.bind(enc,3);
                    [enc setBytes:setup length:sizeof(setup) atIndex:4];
                    launch(1,1,1,32);
                }
                ++built;
            }
            [enc setComputePipelineState:walk];
            bplan.bind(enc,0); ids.bind(enc,1); scores.bind(enc,2); target.bind(enc,3);
            stamps.bind(enc,4); tok.bind(enc,5); pathsBuf.bind(enc,6); out.bind(enc,7);
            [enc setBytes:&in.params length:sizeof(in.params) atIndex:8];
            [enc setBytes:&ctl length:sizeof(ctl) atIndex:9];
            launch(fault==Fault::launch ? 2 : 1,1,1,32);

            [enc setComputePipelineState:copy];
            out.bind(enc,4);
            [enc setBytes:&tag length:sizeof(tag) atIndex:5];
            for(uint32_t l=0;l<layers;++l) {
                const auto cap=capacity(l);
                k.bind(enc,0,l*span); v.bind(enc,1,l*span);
                liveK[l].bind(enc,2); liveV[l].bind(enc,3);
                [enc setBytes:&cap length:sizeof(cap) atIndex:6];
                launch(1,8,1,64);
            }
            const uint32_t shape[]={stride,width/4};
            [enc setComputePipelineState:compact];
            tapsBuf.bind(enc,0); out.bind(enc,1);
            [enc setBytes:&tag length:sizeof(tag) atIndex:2];
            [enc setBytes:shape length:sizeof(shape) atIndex:3];
            launch((shape[1]+127)/128,8,taps,128);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            expect(cb.status==MTLCommandBufferStatusCompleted && !cb.error,"GPU command failed");

            Receipt want{};
            if (error) {
                want.walk.error=error;
                ++denied;
            } else {
                auto& actual=*bplan.data<TreePlan>();
                TreeDecision cpu{};
                expect(mg_tree_validate_sources(actual,in.params,in.ids,in.scores) &&
                       mg_tree_walk(cpu,actual,in.params,targets,w.remaining) &&
                       !std::memcmp(&cpu,&truth,sizeof(cpu)),"independent host walk");
                want={cpu,ctl.sequence,ctl.pos,ctl.rows,ctl.remaining};
                if (mismatch) ++stale;
                else ++passed;
            }
            const auto& got=*out.data<Receipt>();
            if(std::memcmp(&want,&got,sizeof(want))) {
                std::fprintf(stderr,"case=%u fault=%d wanted=%u got=%u count=%u seq=%u\n",
                             ctl.sequence,int(fault),want.walk.error,got.walk.error,got.walk.count,got.sequence);
                throw std::runtime_error("wrong approval");
            }
            for (auto* b:{&bplan,&ids,&scores,&out,&target,&stamps,&tok,&pathsBuf,&k,&v,&tapsBuf}) b->check();
            for(size_t i=0;i<k.bytes/2;++i)
                expect(k.data<uint16_t>()[i]==word(i,1) && v.data<uint16_t>()[i]==word(i,2),"scratch write");
            for(uint32_t l=0;l<layers;++l) {
                const auto cap=capacity(l);
                liveK[l].check(); liveV[l].check();
                for(uint32_t slot=0;slot<cap;++slot) {
                    const uint32_t j=(slot+cap-ctl.pos%cap)%cap;
                    const bool commit=apply && j<truth.count;
                    const size_t src=(size_t(l)*n+(commit ? truth.path[j] : 0))*kv;
                    for(uint32_t col=0;col<kv;++col) {
                        const auto offset=slot*kv+col;
                        expect(liveK[l].data<uint16_t>()[offset]==(commit ? word(src+col,1) : 0xa5a5u) &&
                               liveV[l].data<uint16_t>()[offset]==(commit ? word(src+col,2) : 0xa5a5u),
                               "unexpected KV write or missing accepted row");
                    }
                }
            }
            for(uint32_t l=0;l<taps;++l) for(uint32_t i=0;i<stride;++i) {
                const size_t from=apply && i<truth.count ? 16+truth.path[i] : i;
                auto row=tapsBuf.data<uint16_t>()+(l*stride+i)*width;
                for(uint32_t col=0;col<width;++col)
                    expect(row[col]==word((l*stride+from)*width+col,3),"unexpected tap compaction");
            }
        }
    }
};
}

int main(int argc,char** argv) {
    @autoreleasepool {
        try {
            expect(argc==3 || (argc==4 && !std::strcmp(argv[3],"--require-prepare")),
                   "usage: test_mg_tree_walk kernels.metallib tree_vectors.json [--require-prepare]");
            Runner run(argv[1],argc==4);
            const auto fs=fixtures(argv[2]);
            for (const auto& f:fs)
                for (const auto& w:f.checks) run.issue(f,w,Fault::none,true);
            const auto straight=chain();
            for(const auto& w:straight.checks) run.issue(straight,w,Fault::none,true);
            for (size_t index:{0u,3u}) {
                const auto& f=fs.at(index);
                const auto& w=f.checks.at(1);
                expect(w.expected.count==4 && w.expected.path[1]==2,"need a non-contiguous path");
                run.issue(f,w,Fault::none);
                for (auto fault:{Fault::launch,Fault::stale,Fault::rank,Fault::mask,Fault::cost,
                    Fault::negative,Fault::parent,Fault::depth,Fault::duplicate,Fault::token,
                    Fault::path,Fault::source,Fault::target,Fault::score,Fault::id,Fault::zeroSequence,
                    Fault::zeroRemaining,Fault::rows,Fault::overflow,Fault::stopAnchor,
                    Fault::nextGeneration,Fault::otherPos,Fault::otherRows,Fault::otherLimit})
                    run.issue(f,w,fault);
            }
            expect(run.calls==74 && run.passed==26 && run.denied==40 &&
                   run.built==24 && run.stale==8,"coverage count");
            std::printf("PASS commands=%u waits=%u layers=%u ok=%u rejected=%u stale=%u build=%u prepare=%u\n",
                        run.calls,run.calls,layers,run.passed,run.denied,run.stale,run.built,
                        run.prepare ? run.built : 0u);
            return 0;
        } catch(const std::exception& e) {
            std::fprintf(stderr,"FAIL %s\n",e.what());
            return 1;
        }
    }
}
