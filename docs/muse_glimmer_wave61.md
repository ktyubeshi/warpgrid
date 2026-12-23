# Wave 61 — Compile the combined Metal fallback library

On a Mac without the Metal command line compiler, the build embeds the
kernel sources as one translation unit. EXL3 and Muse Glimmer each
declared an unsigned function constant at index zero. Compiling the
combined text produced a duplicate-index error with both Metal 3.1 and
4.0, before the runtime could create either model's pipelines.

The first source now declares the constant. The second can use its usual
spelling through an alias. Each separately compiled source still declares
the original name. A function specialization receives its own value at
index zero. EXL3 can select its bit width while Muse Glimmer can select
its row count independently.

## Reproduce on a Mac

Use a fresh build directory for each configuration. Object files do not
track changes to command-line flags.

~~~sh
make -j 6 HAS_METAL_CLI=0 HAS_METAL4=0 tests/test_metal_kernels warpgrid
./tests/test_metal_kernels exl3_gemv_decode_and_gemm_prefill_parity
./tests/test_metal_kernels muse_glimmer_metal_multi_m_and_boundaries
~~~

Both tests passed with the runtime-compiled Metal 3.1 library on M3
Ultra. The Muse test probes five optional Metal 4 kernels that print
missing-kernel diagnostics under 3.1. It requires the Multi-M
specializations and checks their results. The combined-source syntax
check also passed with the Metal 4.0 compiler. These checks do not
establish performance or availability of Metal 4 pipelines in the
runtime fallback.
