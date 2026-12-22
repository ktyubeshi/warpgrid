// Standalone single-layer experiment. Build after make with
// clang++ -O3 -std=c++20 -Isrc -fobjc-arc -DWARPGRID_METAL -DWARPGRID_METAL_PRECOMPILED tools/mg_w8_ffn.mm -framework Metal -framework Foundation -framework Accelerate -o /tmp/w8-ffn
// Include the implementation to use the exact production encoders without
// exposing Metal internals in the public API. Do not link model.o again.
#include "models/muse_glimmer/metal/model.mm"
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <bit>
#include <cmath>
using namespace ink;
using Vec = std::vector<float>;
static Vec unpack(const MetalNvfp4Weight& w) {
    if (!w.is_int4 || w.K % 256 || !w.fp4.contents || !w.sc.contents)
        throw std::runtime_error("Expected shared INT4 weights");
    Vec v(size_t(w.N)*w.K);
    auto q = (const uint8_t*)w.fp4.contents;
    auto s = (const __fp16*)w.sc.contents;
    for (size_t i = 0; i < v.size(); ++i) {
        size_t g = 2*(i/256);
        v[i] = (((q[i/2] >> (4*(i%2))) & 15) + float(s[g+1])) * float(s[g]);
    }
    return v;
}
static void normalize(Vec& y, int D, const Vec& scale, float eps) {
    for (size_t j = 0; j < y.size(); j += D) {
        float sum = 0;
        for (int i = 0; i < D; ++i) sum += y[j+i]*y[j+i];
        float inv = 1/std::sqrt(sum/D + eps);
        for (int i = 0; i < D; ++i) y[j+i] *= inv*scale[i];
    }
}
static void errors(const Vec& y, const Vec& ref) {
    double mx=0, sum=0, norm=0;
    for (size_t i=0; i<y.size(); ++i) {
        double d = y[i]-ref[i];
        if (!std::isfinite(d)) throw std::runtime_error("nonfinite FFN");
        mx=std::max(mx,std::abs(d)); sum+=d*d; norm+=ref[i]*ref[i];
    }
    std::printf(",%.8g,%.8g",mx,std::sqrt(sum/std::max(norm,1e-30)));
}
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    @autoreleasepool {
        MuseGlimmerModel model;
        model.load(argv[1], 2048, 256, 1);
        auto p = MgTestAccess::impl(model);
        auto layer = p->layers.at(0);
        int D=model.cfg.hidden_size, I=model.cfg.intermediate_size;
        if (I!=19968 || D!=6656 || layer.gate_up_pair_packed || layer.mlp_down_proj.fp4_packed) return 3;
        Vec gate=unpack(layer.mlp_gate_proj), up=unpack(layer.mlp_up_proj), down=unpack(layer.mlp_down_proj);
        auto bf = [](uint16_t v){ return std::bit_cast<float>(uint32_t(v)<<16); };
        Vec scale(D);
        for (int i=0;i<D;++i) scale[i]=1.f+bf(((uint16_t*)layer.post_feedforward_layernorm.contents)[i]);
        p->d_norm=p->alloc_shared(64*D*2);
        p->d_sub_out=p->alloc_shared(64*D*2);
        Vec x(64*D);
        for (size_t i=0;i<x.size();++i) {
            uint16_t bits=std::bit_cast<uint32_t>(std::sin(float(i)*0.37f))>>16;
            ((uint16_t*)p->d_norm.contents)[i]=bits;
            x[i]=bf(bits);
        }
        std::puts("T,requested_pct,actual_pct,median_ms,logical_int4_GBs,max_fp32,rel_fp32,max_gpu,rel_gpu");
        for (int T : {1,8,16,32,64}) {
            Vec ref(T*D), gpu(T*D), y(T*D), g(T*I), u(T*I);
            auto cpu = [&](int n, Vec& out) {
                for (auto mat : {std::pair{&gate,&g},std::pair{&up,&u}})
                    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,T,n,D,1,x.data(),D,
                                mat.first->data()+size_t(I-n)*D,D,0,mat.second->data(),n);
                for (int i=0;i<T*n;++i) g[i]=g[i]*u[i]/(1+std::exp(-g[i]));
                cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,T,D,n,1,g.data(),n,
                            down.data()+I-n,I,0,out.data(),D);
            };
            cpu(I,ref);
            normalize(ref,D,scale,model.cfg.post_norm_eps);
            for (int share : {0,2,5,10,15}) {
                const int n = ((I*share+12800)/25600)*256, k=I-n;
                auto part=layer;
                part.mlp_gate_proj.N=part.mlp_up_proj.N=k;
                auto& w=part.mlp_down_proj;
                if (n) {
                    // Repack the leading columns once, outside measured rounds.
                    w.K=k;
                    for (int div : {2,64}) {
                        auto src=div==2?w.fp4:w.sc;
                        auto dst=p->alloc_shared(size_t(D)*k/div);
                        for (int j=0;j<D;++j)
                            memcpy((char*)dst.contents+size_t(j)*k/div,(char*)src.contents+size_t(j)*I/div,k/div);
                        if (div==2) w.fp4=dst; else w.sc=dst;
                    }
                }
                std::vector<double> times;
                for (int r=0;r<9;++r) @autoreleasepool {
                    auto start=std::chrono::steady_clock::now();
                    auto cb=[p->queue commandBuffer];
                    auto enc=[cb computeCommandEncoder];
                    p->encode_gate_up(enc,T,part,k,D);
                    using Impl=std::remove_pointer_t<decltype(p)>;
                    p->encode_linear(enc,T,p->d_mlp_act,w,p->d_sub_out,Impl::LinearCaller::TargetMlpDn);
                    [enc endEncoding];
                    [cb commit];
                    // x is immutable and ready before submission. CPU only reads
                    // the pre-expanded tail while Metal computes the prefix.
                    if (n) cpu(n,y);
                    [cb waitUntilCompleted];
                    if (cb.status!=MTLCommandBufferStatusCompleted) return 4;
                    auto out=(uint16_t*)p->d_sub_out.contents;
                    for (int i=0;i<T*D;++i) y[i]=bf(out[i])+(n?y[i]:0);
                    normalize(y,D,scale,model.cfg.post_norm_eps);
                    if (r>=2) times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
                }
                if (!n) gpu=y;
                std::sort(times.begin(),times.end());
                double ms=times[3];
                std::printf("%d,%d,%.3f,%.6f,%.3f",T,share,100.*n/I,ms,3.*D*I*(0.5+4./256)/1e6/ms);
                errors(y,ref); errors(y,gpu); std::puts(""); std::fflush(stdout);
            }
        }
    }
}
