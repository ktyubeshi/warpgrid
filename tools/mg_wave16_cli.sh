#!/bin/bash
# Link an isolated comparison binary against the FP32 QKVG shader.
# Run from the repository root after make. Never overwrite the normal binary.
set -euo pipefail
out=${1:?provide a new output directory outside the checkout}
mkdir "$out"
mkdir "$out/metal"
xcrun -sdk macosx metal -std=metal4.0 -O2 -fno-fast-math -DMG_W16_FP32 \
    -Dmg_w16_qkvg_fp32=mg_nvfp4_qkvg_sg8 -c src/models/muse_glimmer/metal/kernels.metal -o "$out/mg.air"
# The loader also creates common pipelines from the embedded library.
xcrun -sdk macosx metallib src/metal/{inkling,qwen4,exl3,deepseek_v41}_kernels.air \
    "$out/mg.air" src/metal/nemochonk_kernels.air -o "$out/mg.metallib"
xxd -i "$out/mg.metallib" | sed \
    -e 's/unsigned char .*=/static const unsigned char kMetalLibBytes[] =/' \
    -e 's/unsigned int .*=/static const unsigned int kMetalLibLen =/' >"$out/metal/kernels_metallib_embed.hpp"
clang++ -O3 -std=c++20 -I"$out" -Isrc -DWARPGRID_METAL -fobjc-arc -DWARPGRID_METAL_PRECOMPILED \
    -c src/models/muse_glimmer/metal/model.mm -o "$out/mg.o"
clang++ src/main.o src/models/{inkling,qwen4,nemochonk}/metal/model.o "$out/mg.o" \
    src/metal/deepseek_v41_metal.o -o "$out/warpgrid-fp32" \
    -framework Metal -framework MetalPerformanceShaders -framework Foundation -lpthread
