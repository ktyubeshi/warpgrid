// Standalone Metal test using the embedded single-token INT4 kernel.
// This TU includes model.mm. Build it without model.o or model data.
#include "models/muse_glimmer/metal/model.mm"
#include <array>
#include <bit>
#include <random>

namespace {
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Params = ink::MgNvfp4GemvParams;
static_assert(sizeof(Params) == 16);

struct Kernel {
    const char* name;
    uint32_t rows, cols;
    Pipeline pso = nil;
};

constexpr size_t guard = 128; // BF16 words, also aligns each reference row.
constexpr uint16_t poison = 0x7fc5; // A BF16 NaN catches unwritten outputs.

Pipeline reference(auto* impl) {
    NSError* error = nil;
    auto data = dispatch_data_create(kMetalLibBytes, kMetalLibLen, dispatch_get_main_queue(),
                                     DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    impl->lib = [impl->dev newLibraryWithData:data error:&error];
    if (!impl->lib)
        throw std::runtime_error(error ? error.localizedDescription.UTF8String : "embedded library unavailable");

    // Request the stock profile explicitly, independently of shell overrides.
    ink::MgExecProfileInput in;
    in.profile_req = ink::MgOptProfile::M3Ultra;
    in.is_int4 = true;
    in.metal4_lib = true;
    in.D = 6656;
    in.I = 19968;
    const auto spec = ink::mg_resolve_fc_spec(ink::muse_glimmer_resolve_exec_profile(in), true);
    if (!spec.fc6_int4_subnorm_alu)
        throw std::runtime_error("expected M3 Ultra packed subnormal INT4");
    return impl->compile_specialized_pso("mg_nvfp4_gemv_t1", spec, false, false);
}

void fill(Params p, Buffer x, Buffer w, Buffer sc) {
    std::mt19937 rng(0x184u ^ (p.M << 24) ^ (p.N << 16) ^ p.K);
    auto* a = static_cast<uint16_t*>(x.contents);
    for (size_t i = 0; i < size_t(p.M) * p.K; ++i)
        a[i] = (rng() & 0x807fu) | ((119u + rng() % 12u) << 7);
    auto* q = static_cast<uint8_t*>(w.contents);
    for (size_t i = 0; i < size_t(p.N) * p.K / 2; ++i)
        q[i] = uint8_t(rng());
    auto* so = static_cast<__fp16*>(sc.contents);
    for (size_t i = 0; i < size_t(p.N) * p.K / 256; ++i) {
        so[2*i] = float(1 + rng() % 4096) / 65536.0f;
        so[2*i+1] = -float(rng() % 4096) / 256.0f;
    }
    if (p.M >= 3)
        std::fill_n(a + p.K, p.K, uint16_t(0x8000));
    if (p.M >= 2) {
        // A last-element impulse must produce gscale at (M-1,0).
        std::fill_n(a + (p.M-1)*p.K, p.K, uint16_t(0));
        a[p.M*p.K-1] = 0x3f80;
        q[p.K/2-1] |= 0xf0;
        so[p.K/128-2] = 0.125f;
        so[p.K/128-1] = -7.0f;
    }
}

template<size_t Variants>
void check(auto* impl, Pipeline oracle, const Kernel (&kernels)[Variants], Params p,
           size_t& compared, size_t& signed_zeros) {
    const size_t count = size_t(p.M) * p.N;
    auto x = impl->alloc_shared(size_t(p.M) * p.K * 2);
    auto w = impl->alloc_shared(size_t(p.N) * p.K / 2);
    auto sc = impl->alloc_shared(size_t(p.N) * p.K / 64);
    fill(p, x, w, sc);
    auto output = [&](size_t words) {
        auto b = impl->alloc_shared(words * 2);
        std::fill_n(static_cast<uint16_t*>(b.contents), words, poison);
        return b;
    };
    // Odd N can make row offsets unaligned. Each one-row GEMV gets its
    // own aligned output span with guards on both sides.
    const size_t stride = ((p.N + guard - 1) / guard + 2) * guard;
    auto ref = output(p.M * stride);
    std::array<Buffer, Variants> candidates;
    auto cb = [impl->queue commandBuffer];
    auto enc = [cb computeCommandEncoder];
    if (!enc) throw std::runtime_error("Metal encoder unavailable");
    auto dispatch = [&](Pipeline pipeline, Params params, size_t row, Buffer y,
                        size_t offset, uint32_t rows, uint32_t cols) {
        if (pipeline.threadExecutionWidth != 32 || pipeline.maxTotalThreadsPerThreadgroup < 128)
            throw std::runtime_error("expected 32 lanes and support for 128 threads");
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:x offset:row*p.K*2 atIndex:0];
        [enc setBuffer:w offset:0 atIndex:1];
        [enc setBuffer:sc offset:0 atIndex:2];
        [enc setBuffer:y offset:offset*2 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((p.N+4*cols-1)/(4*cols), (params.M+rows-1)/rows, 1)
            threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    };
    for (uint32_t m = 0; m < p.M; ++m)
        dispatch(oracle, {1,p.N,p.K,p.gscale}, m, ref, m*stride+guard, 1, 2);
    for (size_t i = 0; i < candidates.size(); ++i) {
        const auto& k = kernels[i];
        candidates[i] = output(count + 2*guard);
        dispatch(k.pso, p, 0, candidates[i], guard, k.rows, k.cols);
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted)
        throw std::runtime_error(cb.error ? cb.error.localizedDescription.UTF8String : "GPU failed");

    auto guarded = [](const char* name, const uint16_t* row, size_t len, size_t span) {
        for (size_t j = 0; j < span; ++j)
            if ((j < guard || j >= guard + len) && row[j] != poison)
                throw std::runtime_error(std::string(name) + " modified an output guard");
        return row + guard;
    };
    std::array<const uint16_t*, Variants> values;
    for (size_t i = 0; i < candidates.size(); ++i)
        values[i] = guarded(kernels[i].name, static_cast<const uint16_t*>(candidates[i].contents),
                            count, count + 2*guard);
    for (size_t m = 0; m < p.M; ++m) {
        const auto* a = guarded("gemv1", static_cast<const uint16_t*>(ref.contents) + m*stride, p.N, stride);
        if (p.M >= 2 && m == p.M-1 && a[0] != (std::bit_cast<uint32_t>(p.gscale) >> 16))
            throw std::runtime_error("gemv1 impulse check failed");
        for (size_t i = 0; i < candidates.size(); ++i) {
            const auto* b = values[i] + m*p.N;
            for (size_t n = 0; n < p.N; ++n) {
                bool zero_pair = ((a[n] | b[n]) & 0x7fff) == 0;
                if ((a[n] & 0x7f80) == 0x7f80 || (b[n] & 0x7f80) == 0x7f80 ||
                    (a[n] != b[n] && !zero_pair)) {
                    fprintf(stderr, "%s row=%zu column=%zu gemv1=%04x got=%04x\n",
                            kernels[i].name, m, n, unsigned(a[n]), unsigned(b[n]));
                    throw std::runtime_error("nonfinite or unequal BF16");
                }
                signed_zeros += a[n] != b[n];
                ++compared;
            }
        }
    }
}

void run(const char* path) {
    ink::MuseGlimmerModel model;
    auto* impl = ink::MgTestAccess::impl(model);
    impl->dev = MTLCreateSystemDefaultDevice();
    impl->queue = [impl->dev newCommandQueue];
    if (!impl->queue) throw std::runtime_error("Metal queue unavailable");
    const auto oracle = reference(impl);
    const auto three = impl->compile_specialized_pso("mg_exact_int4_m3n2x8", {}, false, false);
    NSError* error = nil;
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    impl->lib = [impl->dev newLibraryWithURL:url error:&error];
    if (!impl->lib)
        throw std::runtime_error(error ? error.localizedDescription.UTF8String : "candidate library unavailable");
    Kernel kernels[] = {
        {"mg_exact_int4_m3n2x8",3,2,three},
        {"mg_exact_int4_m2n2",2,2}, {"mg_exact_int4_m4n1",4,1}, {"mg_exact_int4_m4n2",4,2},
        {"mg_exact_int4_m8n1",8,1}, {"mg_exact_int4_m8n2",8,2}
    };
    for (auto& k : kernels)
        if (!k.pso) k.pso = impl->compile_specialized_pso(k.name, {}, false, false);
    // All K are valid INT4 multiples of 256. Cover 8, 16, 24 and 32 active
    // lanes in the final iteration, plus actual projection input widths.
    const uint32_t shapes[][2] = {
        {1,256}, {3,512}, {5,768}, {7,1024}, {8,1280}, {9,1536},
        {15,1792}, {17,4096}, {31,6656}, {33,19968}, {257,2048}
    };
    size_t compared = 0, signed_zeros = 0;
    for (uint32_t m = 1; m <= 9; ++m) {
        for (const auto& [n,k] : shapes) {
            @autoreleasepool {
                const float scale = m%3 == 0 ? -0.75f : (m%3 == 1 ? 1.0f : 1.125f);
                try {
                    check(impl, oracle, kernels, {m,n,k,scale}, compared, signed_zeros);
                } catch (...) {
                    fprintf(stderr, "M=%u N=%u K=%u\n", m, n, k);
                    throw;
                }
            }
        }
    }
    printf("PASS shapes=%zu kernels=%zu compared=%zu signed_zero_differences=%zu\n",
           9*std::size(shapes), std::size(kernels), compared, signed_zeros);
}
}

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            if (argc != 2) throw std::runtime_error("usage: mg_exact_check tools/mg_exact_int4.metallib");
            run(argv[1]);
        } catch (const std::exception& error) {
            fprintf(stderr, "%s\n", error.what());
            return 1;
        }
    }
}
