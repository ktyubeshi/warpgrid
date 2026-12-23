// Host-only test. clang++ -std=c++20 -Isrc tests/test_mg_cache_probe.cpp -o /tmp/cache_probe_test
#define WARPGRID_MG_SERVER_PARITY 1
#include "models/muse_glimmer/cache_probe.hpp"
#include <cassert>
#include <filesystem>
#include <string>

int main() {
    using ink::MgCacheProbe;
    static_assert(sizeof(float) == 4);
    for (const char* bad : {"", "0", " 4", "+4", "1.2", "31x", "-1", "4294967296"})
        assert(MgCacheProbe::positive(bad) == -1);
    assert(MgCacheProbe::positive(nullptr) == 0 && MgCacheProbe::positive("2048") == 2048);
    setenv("WARPGRID_MG_PROBE_PREFILL_CUT", "4097", 1);
    unsetenv("WARPGRID_MG_PROBE_LOGITS_FD");
    const MgCacheProbe off(false), probe(true);
    assert(off.cut == 0 && !off.trace && off.chunk(4096, 2048) == 2048);
    assert(probe.trace && probe.valid_cut(1, 0, 4100, true, false));
    assert(!probe.valid_cut(2, 0, 4100, true, false));
    assert(!probe.valid_cut(1, 4, 4100, true, false));
    assert(!probe.valid_cut(1, 0, 4097, true, false));
    assert(!probe.valid_cut(1, 0, 4100, false, false));
    assert(!probe.valid_cut(1, 0, 4100, true, true));
    assert(probe.chunk(0, 2048) == 2048 && probe.chunk(2048, 2048) == 2048);
    assert(probe.chunk(4096, 2048) == 1 && probe.chunk(4097, 2048) == 2048);
    const float values[] = {2.5f, 0.0f, -1.0f};
    assert(probe.write_logits(1, values, 3));

    auto path = (std::filesystem::temp_directory_path() / "mg-cache-probe.XXXXXX").string();
    assert(mkdtemp(path.data()));
    int dir = open(path.c_str(), O_DIRECTORY | O_RDONLY | O_NOFOLLOW);
    assert(dir >= 3);
    setenv("WARPGRID_MG_PROBE_LOGITS_FD", std::to_string(dir).c_str(), 1);
    const MgCacheProbe enabled(true);
    assert(enabled.write_logits(1, values, 3));
    assert(!enabled.write_logits(1, values + 1, 2)); // O_EXCL
    int fd = openat(dir, "1.f32", O_RDONLY | O_NOFOLLOW);
    struct stat st{};
    assert(fd >= 0 && fstat(fd, &st) == 0 && (st.st_mode & 0077) == 0);
    float got[3]{};
    assert(read(fd, got, sizeof(got)) == sizeof(got) && !memcmp(got, values, sizeof(got)));
    assert(close(fd) == 0);
    assert(symlinkat("1.f32", dir, "2.f32") == 0);
    assert(!enabled.write_logits(2, values, 3));
    assert(unlinkat(dir, "1.f32", 0) == 0 && unlinkat(dir, "2.f32", 0) == 0);
    assert(fchmod(dir, 0755) == 0);
    assert(!enabled.write_logits(3, values, 3));
    assert(close(dir) == 0 && rmdir(path.c_str()) == 0);
    std::puts("Muse cache probe CPU tests passed");
}
