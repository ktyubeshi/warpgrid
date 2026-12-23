// Use a private directory outside the checkout for temporary weight files.
#include "mg_huff_input.hpp"
#include <iostream>

int main(int argc, char** argv) {
    using namespace mg_down;
    try {
        check(argc == 5, "usage: mg_huff_pack MODEL PRIVATE_DIR LAYER 64|256");
        const unsigned l = number(argv[3]), unit = number(argv[4]);
        check(unit == 64 || unit == 256, "invalid stream length");
        SafetensorsFile model;
        model.open_dir(argv[1]);
        auto input = Input::load(model, l);
        const auto start = Clock::now();
        auto p = mg_huff::encode(input.w.data(), input.w.size(), input.n, input.k, unit);
        const auto encoded = Clock::now();
        mg_huff::verify(p, input.w.data(), input.w.size());
        const double verified = us(encoded);
        const auto meta = header(input, p, l);
        store(filename(argv[2], l, unit), meta, p.bytes);
        std::cout << "{\"layer\":" << l << ",\"unit\":" << unit << ",\"raw_bytes\":" << input.raw_size()
                  << ",\"encoded_bytes\":" << p.bytes.size() + input.so.size() * sizeof(uint32_t)
                  << ",\"layout\":" << p.version << ",\"codebook\":" << p.codebook
                  << ",\"raw_streams\":" << p.raw << ",\"streams\":" << input.w.size() * 2 / unit
                  << ",\"encode_us\":" << std::chrono::duration<double, std::micro>(encoded - start).count()
                  << ",\"verify_us\":" << verified << ",\"total_us\":" << us(start)
                  << ",\"input_sha256\":\"" << sha(input.w) << "\",\"affine_sha256\":\"" << input.scale_hash()
                  << "\",\"payload_sha256\":\"" << sha(p.bytes) << "\",\"bit_exact\":true}\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
