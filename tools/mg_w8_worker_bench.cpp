// Standalone lower bound on offloading a single confirmed-anchor suffix search.
// clang++ -O3 -std=c++20 -Isrc -pthread tools/mg_w8_worker_bench.cpp -o /tmp/w8-worker
#include "models/muse_glimmer/suffix_drafter.hpp"
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <memory>
#include <mutex>
#include <thread>

namespace {
using Clock = std::chrono::steady_clock;
struct Key {
    int request, slot, epoch, length, anchor;
    bool operator==(const Key&) const = default;
};
struct Task {
    Key id;
    std::shared_ptr<const ink::MgSuffixDrafter> snapshot;
};
class Workers {
    std::mutex lock;
    std::condition_variable ready;
    std::vector<std::thread> threads;
    Task queued{}, result{};
    int length = 0;
    bool quit = false, busy = false;
public:
    explicit Workers(int n) {
        while (n--) threads.emplace_back([this] {
            for (;;) {
                std::unique_lock guard(lock);
                ready.wait(guard, [&]{ return quit || queued.snapshot; });
                if (quit) return;
                Task task = std::move(queued);
                guard.unlock();
                auto proposal = task.snapshot->peek_before_anchor(task.id.anchor, 64);
                guard.lock();
                result = std::move(task);
                length = int(proposal.draft_tokens.size());
                ready.notify_all();
            }
        });
    }
    ~Workers() {
        { std::lock_guard guard(lock); quit = true; }
        ready.notify_all();
        for (auto& thread : threads) thread.join();
    }
    bool submit(Task task) {
        std::lock_guard guard(lock);
        if (busy) return false;
        busy = true;
        queued = std::move(task);
        ready.notify_one();
        return true;
    }
    // Only the benchmark observer waits. Never called from the inference loop.
    int observe(Key current) {
        std::unique_lock guard(lock);
        if (!ready.wait_for(guard, std::chrono::seconds(2), [&]{ return bool(result.snapshot); })) return -2;
        int n = current == result.id ? length : -1;
        result = {};
        busy = false;
        return n;
    }
};
}
int main() {
    std::vector<int32_t> tokens(8191);
    for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = i % 257;
    auto index = std::make_shared<ink::MgSuffixDrafter>();
    index->reset(tokens);
    Task task{{1, 0, 1, int(tokens.size()), int(tokens.size() % 257)}, index};
    const int expected = int(index->peek_before_anchor(task.id.anchor, 64).draft_tokens.size());
    if (!expected) return 1;
    for (int n : {0, 1, 2, 4}) {
        Workers pool(n);
        if (n) {
            Key cancelled = task.id;
            ++cancelled.epoch;
            if (!pool.submit(task) || pool.submit(task) || pool.observe(cancelled) != -1) return 2;
        }
        std::vector<double> ns;
        for (int i = 0; i < 2100; ++i) {
            auto t = Clock::now();
            if (n) {
                if (!pool.submit(task) || pool.observe(task.id) != expected) return 3;
            } else if (int(index->peek_before_anchor(task.id.anchor, 64).draft_tokens.size()) != expected) return 4;
            if (i >= 100) ns.push_back(std::chrono::duration<double, std::nano>(Clock::now()-t).count());
        }
        std::sort(ns.begin(), ns.end());
        std::printf("workers=%d n=%zu p50_ns=%.0f p95_ns=%.0f p99_ns=%.0f\n", n, ns.size(), ns[1000], ns[1900], ns[1980]);
    }
}
