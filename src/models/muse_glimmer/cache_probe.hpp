#pragma once

#ifdef WARPGRID_MG_SERVER_PARITY
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ink {

// Standalone Metal parity probe only. The cut is a dispatch boundary,
// never a prefix checkpoint or an instruction to skip prompt tokens.
struct MgCacheProbe {
    int cut = 0;
    int logits_fd = 0;
    bool trace = false;

    static int positive(const char* s) {
        if (!s) return 0;
        int value = 0;
        const auto end = s + std::strlen(s);
        const auto result = std::from_chars(s, end, value);
        return (result.ec == std::errc{} && result.ptr == end && value > 0) ? value : -1;
    }

    explicit MgCacheProbe(bool enabled) {
        if (!enabled) return;
        cut = positive(std::getenv("WARPGRID_MG_PROBE_PREFILL_CUT"));
        logits_fd = positive(std::getenv("WARPGRID_MG_PROBE_LOGITS_FD"));
        const char* trace_env = std::getenv("WARPGRID_MG_PROBE_PREFILL_TRACE");
        trace = cut || (trace_env && std::strcmp(trace_env, "1") == 0);
    }

    bool valid_cut(uint64_t req, int hit, int plen, bool inplace, bool has_cp) const {
        return !cut || (cut > 0 && cut < plen && req == 1 && hit == 0 && inplace && !has_cp);
    }

    int chunk(int pos, int limit) const {
        return pos < cut ? std::min(limit, cut - pos) : limit;
    }

    // The parent passes an open, owner-only temporary directory. Never
    // resolve a user path, replace a file or follow an existing symlink.
    bool write_logits(uint64_t req, const float* data, int count) const {
        if (!logits_fd) return true;
        struct stat st{};
        if (logits_fd < 3 || !data || count <= 0 || fstat(logits_fd, &st) != 0 ||
            !S_ISDIR(st.st_mode) || (st.st_mode & 0077) || st.st_uid != geteuid()) return false;
        char name[40];
        std::snprintf(name, sizeof(name), "%llu.f32", (unsigned long long)req);
        int fd = openat(logits_fd, name, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd < 0) return false;
        const char* p = reinterpret_cast<const char*>(data);
        size_t left = size_t(count) * sizeof(float);
        while (left) {
            const ssize_t n = write(fd, p, left);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            left -= size_t(n);
            p += n;
        }
        if (close(fd) == 0 && !left) return true;
        unlinkat(logits_fd, name, 0);
        return false;
    }
};

} // namespace ink
#endif
