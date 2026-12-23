#pragma once

// Only used in standalone Metal diagnostics. Specialize with the same
// function constants as the stock INT4 projection, then restore the library.
inline id<MTLComputePipelineState> mg_wave16_pso(auto* impl, const char* file, const char* function) {
    NSError* error = nil;
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:file]];
    auto library = [impl->dev newLibraryWithURL:url error:&error];
    if (!library)
        throw std::runtime_error(error ? error.localizedDescription.UTF8String : "library unavailable");
    auto saved = impl->lib;
    impl->lib = library;
    try {
        auto result = impl->make_pso_fc1(function, true);
        impl->lib = saved;
        return result;
    } catch (...) {
        impl->lib = saved;
        throw;
    }
}
