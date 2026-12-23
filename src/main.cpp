#if !defined(WARPGRID_NO_CUDA)
#include "models/inkling/cuda/model.hpp"
#if defined(WARPGRID_METAL)
#include "models/qwen4/metal/model.hpp"
#include "models/muse_glimmer/metal/model.hpp"
#include "models/muse_glimmer/spec_lookup.hpp"
#include "models/muse_glimmer/w8_route.hpp"
#include "models/nemochonk/metal/model.hpp"
#include "metal/deepseek_v41_metal.hpp"
#include "deepseek_server.hpp"
#elif defined(WARPGRID_ROCM)
#include "models/qwen4/rocm/model.hpp"
#include "models/muse_glimmer/rocm/model.hpp"
#include "models/nemochonk/rocm/model.hpp"
#include "rocm/deepseek_v41_rocm.hpp"
#include "deepseek_server.hpp"
#else
#include "models/qwen4/cuda/model.hpp"
#include "models/ergo/cuda/model.hpp"
#include "models/muse_glimmer/cuda/model.hpp"
#include "models/nemochonk/cuda/model.hpp"
#include "cuda/deepseek_v41_cuda.hpp"
#include "deepseek_server.hpp"
#endif
#endif
#include "cache_reclaim.hpp"
#include "auto_optimize.hpp"
#include "ds_cold_moe.hpp"
#include "lifecycle.hpp"
#include "generic_model.hpp"
#include "model_family.hpp"
#include "prefill_scout.hpp"
#include "server.hpp"
#include "storage_preflight.hpp"
#include "tokenizer.hpp"
#include "vulkan/vulkan_mobile_plan.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <fstream>
#include <memory>
#include <thread>
#if !defined(_WIN32)
#include <unistd.h>
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#if defined(__APPLE__)
#include <crt_externs.h>
#include <mach-o/dyld.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#endif

namespace {

static std::string wg_json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static std::string wg_sha256_bytes_hex(const void* data, size_t len) {
    static const uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    auto ror = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); };
    uint32_t h[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    const uint8_t* p = static_cast<const uint8_t*>(data);
    std::vector<uint8_t> msg(p, p + len);
    const uint64_t bit_len = (uint64_t)len * 8ull;
    msg.push_back(0x80u);
    while ((msg.size() % 64u) != 56u) msg.push_back(0u);
    for (int i = 7; i >= 0; --i) msg.push_back((uint8_t)((bit_len >> (i * 8)) & 0xffu));
    for (size_t off = 0; off < msg.size(); off += 64u) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            const size_t j = off + (size_t)i * 4u;
            w[i] = ((uint32_t)msg[j] << 24) | ((uint32_t)msg[j + 1] << 16) |
                   ((uint32_t)msg[j + 2] << 8) | (uint32_t)msg[j + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = ror(e, 6) ^ ror(e, 11) ^ ror(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = ror(a, 2) ^ ror(a, 13) ^ ror(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    char hex[65];
    for (int i = 0; i < 8; ++i) std::snprintf(hex + i * 8, 9, "%08x", h[i]);
    hex[64] = '\0';
    return std::string(hex);
}

static std::string wg_sha256_file_hex(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return wg_sha256_bytes_hex(data.data(), data.size());
}

static std::string wg_sha256_file_head_hex(const std::string& path, size_t max_bytes = 65536u) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    std::string buf(max_bytes, '\0');
    f.read(buf.data(), (std::streamsize)max_bytes);
    buf.resize((size_t)f.gcount());
    return wg_sha256_bytes_hex(buf.data(), buf.size());
}

static std::string wg_model_dir_fingerprint_json(const std::string& dir) {
    if (dir.empty()) return "null";
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return "null";
    auto opt_hash = [&](const std::string& name) -> std::string {
        fs::path p = fs::path(dir) / name;
        if (!fs::exists(p, ec) || !fs::is_regular_file(p, ec)) return "null";
        uintmax_t sz = fs::file_size(p, ec);
        std::string h = (!ec && sz <= (16u * 1024u * 1024u))
            ? wg_sha256_file_hex(p.string())
            : wg_sha256_file_head_hex(p.string(), 65536u);
        return h.empty() ? "null" : ("\"" + h + "\"");
    };
    struct ShardInfo { std::string name; uint64_t bytes; std::string head_sha; };
    std::vector<ShardInfo> shards;
    for (const auto& ent : fs::directory_iterator(dir, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        std::string fn = ent.path().filename().string();
        if (fn.size() >= 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0) {
            uintmax_t sz = fs::file_size(ent.path(), ec);
            shards.push_back({fn, ec ? 0u : (uint64_t)sz, wg_sha256_file_head_hex(ent.path().string(), 65536u)});
        }
    }
    std::sort(shards.begin(), shards.end(), [](const ShardInfo& a, const ShardInfo& b) { return a.name < b.name; });
    std::string out = "{\"config_sha256\":";
    out += opt_hash("config.json");
    out += ",\"tokenizer_sha256\":";
    out += opt_hash("tokenizer.json");
    out += ",\"index_sha256\":";
    out += opt_hash("model.safetensors.index.json");
    out += ",\"shards\":[";
    for (size_t i = 0; i < shards.size(); ++i) {
        if (i) out += ',';
        out += "{\"name\":\""; out += wg_json_escape(shards[i].name);
        out += "\",\"bytes\":"; out += std::to_string(shards[i].bytes);
        out += ",\"head_sha256\":\""; out += wg_json_escape(shards[i].head_sha);
        out += "\"}";
    }
    out += "]}";
    return out;
}

static std::string wg_macos_os_string() {
#if defined(__APPLE__)
    auto sysctl_str = [](const char* key) -> std::string {
        size_t sz = 0;
        if (sysctlbyname(key, nullptr, &sz, nullptr, 0) != 0 || sz == 0) return "";
        std::string s(sz, '\0');
        if (sysctlbyname(key, s.data(), &sz, nullptr, 0) != 0) return "";
        while (!s.empty() && s.back() == '\0') s.pop_back();
        return s;
    };
    const std::string pv = sysctl_str("kern.osproductversion");
    const std::string bv = sysctl_str("kern.osversion");
    if (!pv.empty() && !bv.empty()) return "macOS " + pv + " (" + bv + ")";
    if (!pv.empty()) return "macOS " + pv;
    return "macOS";
#else
    return "unknown";
#endif
}

static uint64_t wg_peak_rss_bytes() {
#if defined(__APPLE__)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
        return (uint64_t)ru.ru_maxrss;
    }
#endif
    return 0u;
}

static std::string wg_self_exe_sha256() {
#if defined(__APPLE__)
    uint32_t sz = 0;
    (void)_NSGetExecutablePath(nullptr, &sz);
    if (sz == 0) return "";
    std::string path(sz, '\0');
    if (_NSGetExecutablePath(path.data(), &sz) != 0) return "";
    path.resize(std::strlen(path.c_str()));
    return wg_sha256_file_hex(path);
#else
    return "";
#endif
}

static std::string wg_sanitize_id(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '_' || c == '-' || c == '.') out.push_back((char)c);
        else out.push_back('_');
    }
    return out.empty() ? "req" : out;
}

static void wg_write_int32_array_json(std::ostream& os, const int32_t* data, size_t n) {
    os << '[';
    for (size_t i = 0; i < n; ++i) {
        if (i) os << ',';
        os << data[i];
    }
    os << ']';
}

static std::string wg_warpgrid_env_json() {
    std::string out = "{";
    bool first = true;
#if defined(__APPLE__)
    char** envp = *_NSGetEnviron();
#elif !defined(_WIN32)
    extern char** environ;
    char** envp = environ;
#else
    char** envp = nullptr;
#endif
    for (char** ep = envp; ep && *ep; ++ep) {
        if (std::strncmp(*ep, "WARPGRID_", 9) != 0) continue;
        const char* eq = std::strchr(*ep, '=');
        if (!eq) continue;
        std::string k(*ep, (size_t)(eq - *ep));
        std::string v(eq + 1);
        if (!first) out += ',';
        first = false;
        out += '"'; out += wg_json_escape(k); out += "\":\""; out += wg_json_escape(v); out += '"';
    }
    out += '}';
    return out;
}

template <typename ModelT>
int effective_prefill_chunk(const ModelT& m) {
    int c = m.max_batch_tokens;
    if constexpr (requires(const ModelT& x) { x.prefill_mega_chunk_size(); }) {
        c = std::max(c, m.prefill_mega_chunk_size());
    }
    return c;
}

struct GenericRunOptions {
    std::string model_path;
    std::string served_name;
    std::string bind_host = "127.0.0.1";
    int port = 8888;
    int max_seq = 32768;
    int max_chunk = 512;
    int max_slots = 8;
    int cpu_threads = 0;
    int decode_threads = 0;
    bool cpu_pin = true;
    bool prewarm_mmap = false;
    bool kv_int4 = false;
    bool kv_q8 = false;
    bool bench_mode = false;
    bool profile_mode = false;
    int bench_tokens = 128;
    int bench_prefill = 0;
    std::string bench_prompt;
    std::string otlp_endpoint;
    std::string api_key;
    float default_temp = 0.0f, default_top_p = 0.0f, default_min_p = 0.0f;
    int default_top_k = 0;
    float default_dry_multiplier = 0.0f, default_dry_base = 0.0f;
    int default_dry_allowed_length = 0, default_dry_penalty_last_n = 0;
    int default_thinking_budget = 0;
    int default_reserve_answer_tokens = 0;
    bool verbose = false, loop_stop = true, dashboard = false;
    ink::LoopAction loop_action = ink::LoopAction::Stop;
    bool loop_nudge = false;
    int loop_tool_threshold = 3;
    std::string dashboard_cors_origin;
    bool use_vulkan = false;          // --vulkan: offload GGUF projections to a Vulkan device
    std::string vulkan_device;        // --vulkan-device <index|name substring>
    std::string vulkan_devices;       // --vulkan-devices <auto|all|0,1|nvidia,intel>
    bool tp_force = false;            // --tp-force: override anti-straggler guard
    bool vulkan_kv_fp16 = false;
    bool prewarm = true;
    int vk_prefill_min_t = 0;         // --vk-prefill-min-t <N>
    double vulkan_budget_gb = 0.0;    // --vram-budget <GB>
    double ram_budget_gb = 0.0;       // --ram-budget <GB>
    double kv_budget_gb = 0.0;
    int dspark_conf_mode = -1;        // --kv-budget-gb <GB>
    std::string ssd_cache_dir;        // --ssd-cache <dir>
    double ssd_cache_gb = 8.0;        // --ssd-cache-gb <GB>
    std::string draft_model_path;     // --draft-model <small.gguf>
    bool spec_ngram = false;          // --spec-ngram
    int draft_k = 0;                  // --draft-k <N>
    std::string plugin_path;
    std::string plugin_config;
    int cold_moe_pct = 0;
    int cold_moe_cache_mb = 64;
    std::string hot_experts_path;
    std::string export_expert_profile_path;
};

// GGUF / non-Inkling, non-Qwen4 checkpoints: portable multi-threaded CPU engine (GenericTransformerModel).
int run_generic_model(GenericRunOptions o, const ink::ModelFamilyInfo& fam) {
    ink::GenericTransformerModel model;
    model.kv_type = o.kv_int4 ? ink::KvCacheType::Q4 : (o.kv_q8 ? ink::KvCacheType::Q8 : ink::KvCacheType::F16);
    model.n_threads = o.cpu_threads;
    model.decode_threads = o.decode_threads;
    model.cpu_pin = o.cpu_pin;
    model.prewarm_mmap = o.prewarm_mmap;
    model.use_vulkan = o.use_vulkan;
    model.vulkan_device = o.vulkan_device;
    model.vulkan_devices = o.vulkan_devices;
    model.tp_force = o.tp_force;
    model.vulkan_kv_fp16 = o.vulkan_kv_fp16;
    if (!o.prewarm) model.prewarm_threads = 0;
    model.vk_prefill_min_t = o.vk_prefill_min_t;
    model.vulkan_budget_gb = o.vulkan_budget_gb;
    model.ram_budget_gb = o.ram_budget_gb;
    model.kv_budget_gb = o.kv_budget_gb;
    model.ssd_cache_dir = o.ssd_cache_dir;
    model.ssd_cache_gb = o.ssd_cache_gb;
    model.draft_model_path = o.draft_model_path;
    model.spec_ngram = o.spec_ngram;
    model.draft_k = o.draft_k;
    model.plugin_path = o.plugin_path;
    model.plugin_config = o.plugin_config;
    model.cold_moe_pct = o.cold_moe_pct;
    model.cold_moe_cache_mb = o.cold_moe_cache_mb;
    model.hot_experts_path = o.hot_experts_path;
    model.export_expert_profile_path = o.export_expert_profile_path;
    model.load(o.model_path, o.max_seq, o.max_chunk, o.max_slots);

    ink::Tokenizer tok;
    ink::configure_tokenizer_from_gguf(model.gguf, model.family_info, tok);
    if (o.served_name.empty() || o.served_name == "Inkling-2-Mini") o.served_name = model.cfg.name;
    fprintf(stderr, "[warpgrid] Generic engine: family=%s (detected from %s as %s), chat template=%d\n",
            ink::model_family_name(model.family_info.family),
            fam.source == ink::ModelSource::Gguf ? "GGUF" : "config.json", ink::model_family_name(fam.family),
            (int)tok.chat_template);

    if (o.bench_prefill > 0) {
        std::vector<int32_t> ptoks(o.bench_prefill);
        int vocab = std::max(2, model.cfg.n_vocab_tokens);
        for (int i = 0; i < o.bench_prefill; ++i) ptoks[i] = (1000 + i % 5000) % vocab;
        model.reset_cache();
        if (o.profile_mode) { model.reset_profile(); model.profile_stages = true; }
        auto t0 = std::chrono::steady_clock::now();
        int pos = 0;
        while (pos < o.bench_prefill) {
            int n = std::min(model.max_batch_tokens, o.bench_prefill - pos);
            model.forward_and_greedy(ptoks.data() + pos, n, pos);
            pos += n;
        }
        auto t1 = std::chrono::steady_clock::now();
        if (o.profile_mode) model.print_profile();
        if (!o.export_expert_profile_path.empty()) model.export_expert_profile(o.export_expert_profile_path);
        double s = std::chrono::duration<double>(t1 - t0).count();
        printf("Prefill %d tokens (chunk=%d): %.3f s -> %.1f tok/s, KV %.1f MB\n", o.bench_prefill,
               model.max_batch_tokens, s, o.bench_prefill / s, model.kv_bytes_allocated() / 1e6);
        return 0;
    }

    if (o.bench_mode) {
        json::Value req;
        req["reasoning_effort"] = json::Value{json::Value::String, false, 0, "low"};
        req["messages"].type = json::Value::Array;
        json::Value m;
        m["role"] = json::Value{json::Value::String, false, 0, "user"};
        m["content"] = json::Value{json::Value::String, false, 0, o.bench_prompt};
        req["messages"].arr.push_back(std::move(m));
        auto ids = tok.encode_chat(req);
        fprintf(stderr, "[bench-generic] Prompt tokens: %zu\n", ids.size());
        if ((int)ids.size() >= model.max_seq_len) throw std::runtime_error("prompt longer than --max-seq-len");

        model.reset_cache();
        if (o.profile_mode) { model.reset_profile(); model.profile_stages = true; }
        auto t0 = std::chrono::steady_clock::now();
        int32_t next_tok = 0;
        for (int p = 0; p < (int)ids.size();) {
            int n = std::min(model.max_batch_tokens, (int)ids.size() - p);
            next_tok = model.forward_and_greedy(ids.data() + p, n, p);
            if (model.draft_k > 0) model.commit_dspark_context(n, p, 0);
            p += n;
        }
        auto t1 = std::chrono::steady_clock::now();
        double prefill_s = std::chrono::duration<double>(t1 - t0).count();

        std::vector<int32_t> gen{next_tok};
        int pos = (int)ids.size();
        int spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
        auto td0 = std::chrono::steady_clock::now();
        if (model.draft_k > 0) {
            int32_t drafts[32], verify_in[33], verify_out[33];
            double draft_ms = 0.0, verify_ms = 0.0, commit_ms = 0.0;
            while ((int)gen.size() < o.bench_tokens && pos < model.max_seq_len) {
                if (tok.is_stop_token(next_tok)) break;
                int cur_k = std::min({model.draft_k, 32, o.bench_tokens - (int)gen.size(), model.max_seq_len - pos - 1});
                if (cur_k <= 0) {
                    next_tok = model.forward_and_greedy(&next_tok, 1, pos++);
                    gen.push_back(next_tok);
                    break;
                }
                auto ts0 = std::chrono::steady_clock::now();
                int n_draft = model.try_draft_tokens(next_tok, pos, cur_k, drafts, 0);
                auto ts1 = std::chrono::steady_clock::now();
                draft_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                if (n_draft <= 0) {
                    next_tok = model.forward_and_greedy(&next_tok, 1, pos++);
                    gen.push_back(next_tok);
                    continue;
                }
                verify_in[0] = next_tok;
                for (int j = 0; j < n_draft; ++j) verify_in[j + 1] = drafts[j];
                auto ts2 = std::chrono::steady_clock::now();
                model.forward_verify_greedy(verify_in, n_draft + 1, pos, verify_out, 0);
                auto ts3 = std::chrono::steady_clock::now();
                verify_ms += std::chrono::duration<double, std::milli>(ts3 - ts2).count();
                int acc = 0;
                for (int j = 0; j < n_draft; ++j) {
                    if (verify_out[j] == drafts[j]) ++acc;
                    else break;
                }
                int emitted = acc + 1;
                auto ts4 = std::chrono::steady_clock::now();
                model.commit_dspark_context(emitted, pos, 0);
                auto ts5 = std::chrono::steady_clock::now();
                commit_ms += std::chrono::duration<double, std::milli>(ts5 - ts4).count();
                spec_steps += 1;
                spec_drafted += n_draft;
                spec_accepted += acc;
                bool hit_eos = false;
                for (int j = 0; j < acc; ++j) {
                    gen.push_back(drafts[j]);
                    if (tok.is_stop_token(drafts[j])) { hit_eos = true; break; }
                }
                if (!hit_eos && (int)gen.size() < o.bench_tokens) {
                    next_tok = verify_out[acc];
                    gen.push_back(next_tok);
                    if (tok.is_stop_token(next_tok)) hit_eos = true;
                }
                pos += emitted;
                if (hit_eos) break;
            }
            if (o.profile_mode && spec_steps > 0) {
                fprintf(stderr, "[spec-profile] rounds=%d avg: draft=%.2f ms, verify=%.2f ms, commit=%.2f ms (total=%.2f ms/round)\n",
                        spec_steps, draft_ms / spec_steps, verify_ms / spec_steps, commit_ms / spec_steps,
                        (draft_ms + verify_ms + commit_ms) / spec_steps);
            }
        } else {
            for (int step = 1; step < o.bench_tokens && pos < model.max_seq_len; ++step) {
                if (tok.is_stop_token(next_tok)) break;
                next_tok = model.forward_and_greedy(&next_tok, 1, pos++);
                gen.push_back(next_tok);
            }
        }
        auto td1 = std::chrono::steady_clock::now();
        if (o.profile_mode) model.print_profile();
        if (!o.export_expert_profile_path.empty()) model.export_expert_profile(o.export_expert_profile_path);
        double dec_s = std::chrono::duration<double>(td1 - td0).count();
        int dec_n = (int)gen.size() - 1;
        printf("=== OUTPUT (%zu tokens) ===\n%s\n", gen.size(), tok.decode(gen, false).c_str());
        printf("=== METRICS ===\n");
        printf("Prefill: %zu tokens in %.3f s (%.1f tok/s)\n", ids.size(), prefill_s, ids.size() / prefill_s);
        if (dec_n > 0) {
            printf("Decode : %d tokens in %.3f s (%.2f tok/s, %.2f ms/tok)\n", dec_n, dec_s, dec_n / dec_s,
                   (dec_s * 1000.0) / dec_n);
        }
        if (spec_steps > 0) {
            printf("Spec   : %s k=%d, steps=%d, accept=%d/%d (%.1f%%), mean_a=%.2f tok/step\n",
                   model.has_draft_model() ? "draft-gguf" : "ngram-pld", model.draft_k,
                   spec_steps, spec_accepted, spec_drafted,
                   100.0 * spec_accepted / std::max(1, spec_drafted),
                   (double)(spec_accepted + spec_steps) / spec_steps);
        }
        printf("KV     : %s, %.1f MB allocated (%.1f KB/token)\n", ink::kv_cache_type_name(model.kv_type),
               model.kv_bytes_allocated() / 1e6, model.kv_bytes_per_token() / 1024.0);
        return 0;
    }

    {
        ink::OpenAIServer<ink::GenericTransformerModel> server(
            model, tok, o.served_name, o.port, o.otlp_endpoint, o.api_key,
            o.default_temp, o.default_top_p, o.verbose, o.loop_stop, o.default_thinking_budget,
            o.default_min_p, o.default_dry_multiplier, o.default_dry_base,
            o.default_dry_allowed_length, o.default_dry_penalty_last_n, o.dashboard,
            o.dashboard_cors_origin, o.loop_action, o.loop_nudge, o.loop_tool_threshold,
            o.default_top_k, o.default_reserve_answer_tokens);
        server.set_bind_host(o.bind_host);
        ink::SignalShutdownGuard sig_guard(server);
        server.run();
    }
    if (!o.export_expert_profile_path.empty()) model.export_expert_profile(o.export_expert_profile_path);
    return 0;
}


static std::vector<std::string> normalize_path_flags(std::vector<std::string> in) {
    auto abs_one = [](const std::string& p) {
        if (p.empty()) return p;
        if (p[0] == '/') return p;
        std::error_code ec;
        auto a = std::filesystem::absolute(p, ec);
        if (ec) return p;
        return a.lexically_normal().string();
    };
    auto is_path_flag = [](const std::string& f) {
        return f == "--draft-model" || f == "--draft-vocab-file" || f == "--dflash2" ||
               f == "--loop-sidecar" || f == "--dump-imatrix" || f == "--calib-file" || f == "--ssd-cache";
    };
    for (size_t i = 0; i < in.size(); ++i) {
        if (is_path_flag(in[i]) && i + 1 < in.size()) {
            std::string v = in[i + 1];
            if (in[i] == "--ssd-cache") {
                std::vector<std::string> parts;
                std::string cur;
                for (char c : v) {
                    if (c == ',') { parts.push_back(cur); cur.clear(); }
                    else cur.push_back(c);
                }
                parts.push_back(cur);
                std::string joined;
                for (size_t j = 0; j < parts.size(); ++j) {
                    if (j) joined += ",";
                    joined += abs_one(parts[j]);
                }
                in[i + 1] = joined;
            } else {
                in[i + 1] = abs_one(v);
            }
            ++i;
        }
    }
    return in;
}

// Resolve effective credentials: export an explicit --api-key to the child env (overriding
// stale env), otherwise fall back to the existing WARPGRID_API_KEY. Recomputes the flag from
// the effective state so start and restart never persist a stale flag.
static bool resolve_api_credentials(std::string& api_key) {
#if !defined(_WIN32)
    if (!api_key.empty()) ::setenv("WARPGRID_API_KEY", api_key.c_str(), 1);
#else
    if (!api_key.empty()) _putenv_s("WARPGRID_API_KEY", api_key.c_str());
#endif
    const char* env = std::getenv("WARPGRID_API_KEY");
    return env != nullptr && env[0] != '\0';
}

// Verify a live PID matches a recorded start identity. False when identity cannot be checked.
static bool identity_matches(int pid, long long start_epoch) {
    return pid > 0 && start_epoch > 0 && ink::pid_alive(pid) && ink::process_matches(pid, start_epoch);
}

static std::string self_exe_path() {
#if defined(__linux__)
    char buf[4096];
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) { buf[n] = '\0'; return std::string(buf); }
#elif defined(__APPLE__)
    char buf[4097];
    uint32_t size = sizeof(buf);
    if (_NSGetExecutablePath(buf, &size) == 0) return std::string(buf);
#elif defined(_WIN32)
    char buf[MAX_PATH];
    DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) return std::string(buf, n);
#endif
    return "warpgrid";
}

static int run_lifecycle(const std::string& cmd, int argc, char** argv) {
    std::string state_dir = ink::default_state_dir();
    std::string instance = "default";
    bool instance_explicit = false;
    bool show_all = false;
    std::string model_dir;
    std::string served_name;
    int port = 8888;
    std::vector<std::string> extra_argv;
    bool follow = false;
    int tail_n = 50;
    int start_timeout_ms = 30000;
    std::string api_key;
    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--state-dir" && i + 1 < argc) state_dir = argv[++i];
        else if (a == "--instance" && i + 1 < argc) { instance = argv[++i]; instance_explicit = true; }
        else if (a == "--all" || a == "-a") show_all = true;
        else if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--served-model-name" && i + 1 < argc) served_name = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if (a == "-f" || a == "--follow") follow = true;
        else if (a == "--tail" && i + 1 < argc) tail_n = std::stoi(argv[++i]);
        else if (a == "--start-timeout-ms" && i + 1 < argc) start_timeout_ms = std::stoi(argv[++i]);
        else if (a == "--help" || a == "-h") {
            fprintf(stderr, "Usage: %s <start|stop|status|restart|logs|list|ps> [--state-dir DIR] [--instance NAME] [--all] [--model DIR] [--port N] [--served-model-name NAME] [--start-timeout-ms MS] [--tail N] [-f]\n", "warpgrid");
            return 0;
        } else if (a == "--api-key") {
            if (i + 1 >= argc || argv[i + 1][0] == '\0') {
                fprintf(stderr, "Error: --api-key requires a non-empty value\n");
                return 1;
            }
            api_key = argv[++i];
        } else if (a == "--api-key-file") {
            if (i + 1 >= argc || argv[i + 1][0] == '\0') {
                fprintf(stderr, "Error: --api-key-file requires a file path (or '-' for stdin)\n");
                return 1;
            }
            std::string kf = argv[++i];
            if (kf == "-") {
                std::string key_err;
                if (!ink::read_api_key_from_file("-", api_key, key_err)) {
                    fprintf(stderr, "Error: %s\n", key_err.c_str());
                    return 1;
                }
            } else {
                extra_argv.push_back("--api-key-file");
                extra_argv.push_back(ink::make_absolute(kf));
            }
        }
        else extra_argv.push_back(a);
    }
    state_dir = ink::make_absolute(state_dir);
    model_dir = ink::make_absolute(model_dir);
    ink::LifecyclePaths paths(state_dir, instance);
    std::unique_ptr<ink::InstanceLock> instance_lock;
    if (cmd == "start" || cmd == "stop" || cmd == "restart") {
        ink::ensure_state_dir(state_dir);
        auto lk = std::make_unique<ink::InstanceLock>(state_dir, paths.instance);
        if (!lk->valid()) {
            fprintf(stderr, "Error: could not acquire lifecycle lock for instance %s\n", instance.c_str());
            return 1;
        }
        instance_lock = std::move(lk);
    }
    if (cmd == "start") {
        if (model_dir.empty()) {
            fprintf(stderr, "Error: start requires --model <snapshot_dir|model.gguf>\n");
            return 1;
        }
        int existing_pid = 0;
        long long existing_epoch = 0;
        std::vector<std::string> existing_argv; std::string existing_model;
        bool existing_state = ink::read_state(paths.state_file(), existing_argv, existing_model, nullptr, &existing_epoch);
        (void)existing_state;
        if (ink::read_pid_file(paths.pid_file(), existing_pid) && ink::pid_alive(existing_pid)) {
            if (identity_matches(existing_pid, existing_epoch)) {
                fprintf(stderr, "Error: warpgrid (%s) is already running (pid %d)\n", instance.c_str(), existing_pid);
                return 1;
            }
            // Stale pid file (dead daemon, reused pid, or missing/unverifiable identity).
            ink::remove_file_quiet(paths.pid_file());
            ink::remove_file_quiet(paths.state_file());
        }
        ink::ensure_state_dir(state_dir);
        std::vector<std::string> daemon_argv{"--model", model_dir};
        if (!served_name.empty()) { daemon_argv.push_back("--served-model-name"); daemon_argv.push_back(served_name); }
        daemon_argv.push_back("--port"); daemon_argv.push_back(std::to_string(port));
        extra_argv = normalize_path_flags(extra_argv);
        for (const auto& a : extra_argv) daemon_argv.push_back(a);
        bool has_api_key = resolve_api_credentials(api_key);
        long long start_epoch = (long long)std::time(nullptr);
        if (!ink::write_state(paths.state_file(), model_dir, daemon_argv, 0, start_epoch, has_api_key)) {
            fprintf(stderr, "Error: failed to write state file %s\n", paths.state_file().c_str());
            return 1;
        }
        long long launch_offset = ink::file_size(paths.log_file());
        int child_pid = 0;
        if (!ink::daemonize(paths.log_file(), child_pid)) {
            int pid = 0;
            bool ok = false;
            for (int i = 0; i < 100; ++i) {
                if (ink::read_pid_file(paths.pid_file(), pid) && ink::pid_alive(pid)) { ok = true; break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (ok) {
                long long real_epoch = ink::process_start_epoch(pid);
                if (real_epoch > 0) ink::write_state(paths.state_file(), model_dir, daemon_argv, 0, real_epoch, has_api_key);
            }
            if (ok && !ink::wait_for_log_line(paths.log_file(), "Listening on", start_timeout_ms, launch_offset, pid)) {
                fprintf(stderr, "Error: daemon started but did not bind port %d (see %s)\n", port, paths.log_file().c_str());
                if (ink::pid_alive(pid)) ink::terminate_pid(pid, false);
                ink::remove_file_quiet(paths.state_file());
                ink::remove_file_quiet(paths.pid_file());
                return 1;
            }
            if (!ok) {
                fprintf(stderr, "Error: daemon failed to start (see %s)\n", paths.log_file().c_str());
                ink::remove_file_quiet(paths.state_file());
                ink::remove_file_quiet(paths.pid_file());
                return 1;
            }
            printf("Started warpgrid (pid %d)\n", pid);
            return 0;
        }
#if defined(_WIN32)
        fprintf(stderr, "Error: daemon start is not supported on Windows; run warpgrid directly in foreground or via Start-Process\n");
        return 1;
#else
        ink::write_pid_file(paths.pid_file(), (int)getpid());
        instance_lock->close_child();
        instance_lock.reset();
        std::string exe = self_exe_path();
        std::vector<std::string> re_argv{exe};
        for (const auto& a : daemon_argv) re_argv.push_back(a);
        std::vector<char*> re_argv_ptrs;
        for (auto& a : re_argv) re_argv_ptrs.push_back(const_cast<char*>(a.c_str()));
        re_argv_ptrs.push_back(nullptr);
        execv(exe.c_str(), re_argv_ptrs.data());
        fprintf(stderr, "Error: failed to exec warpgrid\n");
        _exit(1);
#endif
    }
    if (cmd == "stop") {
        int pid = 0;
        if (!ink::read_pid_file(paths.pid_file(), pid) || !ink::pid_alive(pid)) {
            printf("warpgrid (%s) is not running\n", instance.c_str());
            ink::remove_file_quiet(paths.pid_file());
            return 0;
        }
        long long start_epoch = 0;
        std::vector<std::string> argv_state; std::string model_dir2;
        ink::read_state(paths.state_file(), argv_state, model_dir2, nullptr, &start_epoch);
        if (!identity_matches(pid, start_epoch)) {
            printf("warpgrid (%s) pid %d does not match recorded start time; refusing to kill\n", instance.c_str(), pid);
            ink::remove_file_quiet(paths.pid_file());
            return 1;
        }
        ink::terminate_pid(pid, false);
        for (int i = 0; i < 50; ++i) {
            if (!ink::pid_alive(pid)) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (ink::pid_alive(pid)) {
            ink::terminate_pid(pid, true);
            for (int i = 0; i < 20; ++i) {
                if (!ink::pid_alive(pid)) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
        ink::remove_file_quiet(paths.pid_file());
        printf("Stopped warpgrid (pid %d)\n", pid);
        return 0;
    }
    auto print_instance_list = [&]() -> int {
        auto names = ink::list_instances(state_dir);
        if (names.empty()) {
            printf("No warpgrid instances found in %s\n", state_dir.c_str());
            return (cmd == "status") ? 1 : 0;
        }
        int running_count = 0;
        printf("%-20s %-10s %-8s %-7s %s\n", "INSTANCE", "STATUS", "PID", "PORT", "MODEL");
        for (const auto& name : names) {
            auto info = ink::inspect_instance(state_dir, name);
            if (info.running) ++running_count;
            std::string pid_str = info.running ? std::to_string(info.pid) : "-";
            std::string port_str = info.port.empty() ? "-" : info.port;
            std::string model_str = info.model.empty() ? "-" : info.model;
            printf("%-20s %-10s %-8s %-7s %s\n",
                   info.name.c_str(),
                   info.running ? "running" : "stopped",
                   pid_str.c_str(),
                   port_str.c_str(),
                   model_str.c_str());
        }
        return (cmd == "status" && running_count == 0) ? 1 : 0;
    };

    if (cmd == "list" || cmd == "ps") {
        return print_instance_list();
    }
    if (cmd == "status") {
        if (show_all) {
            return print_instance_list();
        }
        auto info = ink::inspect_instance(state_dir, instance);
        if (!info.running) {
            if (!instance_explicit) {
                auto names = ink::list_instances(state_dir);
                if (!names.empty()) {
                    return print_instance_list();
                }
            }
            printf("warpgrid (%s) is not running\n", instance.c_str());
            return 1;
        }
        printf("warpgrid (%s) is running (pid %d)\n", instance.c_str(), info.pid);
        if (!info.port.empty()) printf("  port: %s\n", info.port.c_str());
        if (!info.model.empty()) printf("  model: %s\n", info.model.c_str());
        return 0;
    }
    if (cmd == "restart") {
        int pid = 0;
        long long start_epoch = 0;
        std::vector<std::string> argv_state; std::string model_dir2;
        bool has_api_key_saved = false;
        if (!ink::read_state(paths.state_file(), argv_state, model_dir2, nullptr, &start_epoch, &has_api_key_saved)) {
            fprintf(stderr, "Error: no state file found at %s (cannot restart)\n", paths.state_file().c_str());
            return 1;
        }
        // Recompute credentials from the effective environment (explicit --api-key wins);
        // never persist the stale flag from the original start.
        bool has_api_key = resolve_api_credentials(api_key);
        if (!has_api_key && has_api_key_saved) {
            fprintf(stderr, "Error: instance was started with --api-key, but WARPGRID_API_KEY is not set in this shell; restart would launch with no key\n");
            return 1;
        }
        if (ink::read_pid_file(paths.pid_file(), pid) && ink::pid_alive(pid)) {
            if (!identity_matches(pid, start_epoch)) {
                fprintf(stderr, "Error: pid %d does not match recorded start time; refusing to kill\n", pid);
                ink::remove_file_quiet(paths.pid_file());
                return 1;
            }
            ink::terminate_pid(pid, false);
            for (int i = 0; i < 50; ++i) {
                if (!ink::pid_alive(pid)) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (ink::pid_alive(pid)) ink::terminate_pid(pid, true);
            if (!ink::wait_for_confirmed_exit(pid, start_epoch, 5000)) {
                fprintf(stderr, "Error: pid %d did not exit after SIGKILL (see instance %s)\n", pid, instance.c_str());
                return 1;
            }
            ink::remove_file_quiet(paths.pid_file());
        }
        int restart_port = 8888;
        for (size_t i = 0; i < argv_state.size(); ++i) {
            if (argv_state[i] == "--port" && i + 1 < argv_state.size()) {
                restart_port = std::stoi(argv_state[i + 1]);
                break;
            }
        }
        std::vector<std::string> daemon_argv = normalize_path_flags(argv_state);
        for (size_t i = 0; i < daemon_argv.size(); ++i) {
            if (daemon_argv[i] == "--model" && i + 1 < daemon_argv.size()) {
                daemon_argv[i + 1] = ink::make_absolute(daemon_argv[i + 1]);
                ++i;
            }
        }
        long long start_epoch2 = (long long)std::time(nullptr);
        if (!ink::write_state(paths.state_file(), model_dir2, daemon_argv, 0, start_epoch2, has_api_key)) {
            fprintf(stderr, "Error: failed to write state file %s\n", paths.state_file().c_str());
            return 1;
        }
        long long launch_offset = ink::file_size(paths.log_file());
        int child_pid = 0;
        if (!ink::daemonize(paths.log_file(), child_pid)) {
            int pid2 = 0;
            bool ok = false;
            for (int i = 0; i < 100; ++i) {
                if (ink::read_pid_file(paths.pid_file(), pid2) && ink::pid_alive(pid2)) { ok = true; break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (ok) {
                long long real_epoch = ink::process_start_epoch(pid2);
                if (real_epoch > 0) ink::write_state(paths.state_file(), model_dir2, daemon_argv, 0, real_epoch, has_api_key);
            }
            if (ok && !ink::wait_for_log_line(paths.log_file(), "Listening on", start_timeout_ms, launch_offset, pid2)) {
                fprintf(stderr, "Error: daemon started but did not bind port %d (see %s)\n", restart_port, paths.log_file().c_str());
                if (ink::pid_alive(pid2)) ink::terminate_pid(pid2, false);
                ink::remove_file_quiet(paths.state_file());
                ink::remove_file_quiet(paths.pid_file());
                return 1;
            }
            if (!ok) {
                fprintf(stderr, "Error: daemon failed to start (see %s)\n", paths.log_file().c_str());
                ink::remove_file_quiet(paths.state_file());
                ink::remove_file_quiet(paths.pid_file());
                return 1;
            }
            printf("Restarted warpgrid (pid %d)\n", pid2);
            return 0;
        }
#if defined(_WIN32)
        fprintf(stderr, "Error: daemon restart is not supported on Windows; run warpgrid directly\n");
        return 1;
#else
        ink::write_pid_file(paths.pid_file(), (int)getpid());
        instance_lock->close_child();
        instance_lock.reset();
        std::string exe = self_exe_path();
        std::vector<std::string> re_argv{exe};
        for (const auto& a : daemon_argv) re_argv.push_back(a);
        std::vector<char*> re_argv_ptrs;
        for (auto& a : re_argv) re_argv_ptrs.push_back(const_cast<char*>(a.c_str()));
        re_argv_ptrs.push_back(nullptr);
        execv(exe.c_str(), re_argv_ptrs.data());
        fprintf(stderr, "Error: failed to exec warpgrid\n");
        _exit(1);
#endif
    }
    if (cmd == "logs") {
        if (!std::filesystem::exists(paths.log_file())) {
            fprintf(stderr, "No log file at %s\n", paths.log_file().c_str());
            return 1;
        }
        auto lines = ink::read_tail_lines(paths.log_file(), tail_n);
        for (const auto& l : lines) printf("%s\n", l.c_str());
        if (follow) {
            std::ifstream ff(paths.log_file(), std::ios::in | std::ios::binary | std::ios::ate);
            auto pos = ff.tellg();
            while (true) {
                ff.close();
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                ff.open(paths.log_file(), std::ios::in | std::ios::binary | std::ios::ate);
                auto new_pos = ff.tellg();
                if (new_pos > pos) {
                    ff.seekg(pos);
                    std::string new_line;
                    while (std::getline(ff, new_line)) {
                        printf("%s\n", new_line.c_str());
                        fflush(stdout);
                    }
                    pos = new_pos;
                }
            }
        }
        return 0;
    }
    fprintf(stderr, "Unknown lifecycle command: %s\n", cmd.c_str());
    return 1;
}

} // namespace

#if defined(WARPGRID_ROCM)
// Estimate the largest max_seq (multiple of 512) whose per-slot KV/state cost
// still fits the model's fixed VRAM appetite with a safety margin. Mirrors the
// slot allocation arithmetic in models/qwen4/rocm/model.hip load() (KV caches,
// linear conv/SSM state, PLE hist/conv) plus a fixed-weights estimate from the
// on-disk safetensors sizes. This is a default-only heuristic: an explicit
// --max-seq-len is never silently reduced (caller enforces that).
static int q4_vram_fit_max_seq(const std::string& model_dir, int requested, int max_slots,
                               int chunk, double vram_budget_gb, double hicache_ram_gb = -1.0) {
    using ink::Qwen4Config;
    Qwen4Config cfg;
    try {
        cfg = Qwen4Config::load(model_dir + "/config.json");
    } catch (...) {
        return requested;  // let the real loader produce the error
    }
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return requested;
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) return requested;

    // Resident-vs-streamed split from actual safetensors headers (data_offsets):
    // routed-expert tensors stream under WARPGRID_Q4_COLD_MOE, PLE n-gram shards
    // stream under WARPGRID_Q4_NVME_PLE; everything else counts as resident.
    size_t expert_disk = 0, ple_disk = 0, other_disk = 0;
    try {
        for (const auto& entry : std::filesystem::directory_iterator(model_dir)) {
            if (entry.path().extension() != ".safetensors") continue;
            std::ifstream sf(entry.path(), std::ios::binary);
            uint64_t hlen = 0;
            sf.read(reinterpret_cast<char*>(&hlen), 8);
            if (!sf || hlen == 0 || hlen > (64u << 20)) continue;
            std::string hbuf(hlen, '\0');
            sf.read(hbuf.data(), static_cast<std::streamsize>(hlen));
            size_t pos = 0;
            while ((pos = hbuf.find('"', pos)) != std::string::npos) {
                size_t end_k = hbuf.find('"', pos + 1);
                if (end_k == std::string::npos) break;
                std::string key = hbuf.substr(pos + 1, end_k - pos - 1);
                size_t colon = hbuf.find(':', end_k);
                size_t obj_end = hbuf.find('}', colon);
                if (colon == std::string::npos || obj_end == std::string::npos) { pos = end_k + 1; continue; }
                size_t bo = hbuf.find("\"data_offsets\":[", colon);
                if (bo != std::string::npos && bo < obj_end) {
                    size_t comma = hbuf.find(',', bo);
                    size_t br = hbuf.find(']', comma);
                    if (comma != std::string::npos && br != std::string::npos && br < obj_end) {
                        uint64_t b0 = std::strtoull(hbuf.substr(bo + 16, comma - bo - 16).c_str(), nullptr, 10);
                        uint64_t b1 = std::strtoull(hbuf.substr(comma + 1, br - comma - 1).c_str(), nullptr, 10);
                        uint64_t nbytes = b1 > b0 ? b1 - b0 : 0;
                        if (key.find("ngram_embedding") != std::string::npos) ple_disk += nbytes;
                        else if (key.find(".experts.") != std::string::npos) expert_disk += nbytes;
                        else {
                            other_disk += nbytes;
                            // Native NVFP4 dense .weight (dtype U8) is expanded into a resident
                            // BF16 copy (2*N*K = 4 * packed N*K/2 bytes) by load_linear_weight.
                            size_t dt_u8 = hbuf.find("\"dtype\":\"U8\"", colon);
                            if (dt_u8 != std::string::npos && dt_u8 < obj_end &&
                                key.size() >= 7 && key.compare(key.size() - 7, 7, ".weight") == 0) {
                                other_disk += 4u * nbytes;
                            }
                        }
                    }
                }
                pos = obj_end + 1;
            }
        }
    } catch (...) {
        return requested;
    }
    if (expert_disk + ple_disk + other_disk == 0) return requested;  // scan failed; loader will error
    // Without an opt-in env, the corresponding tensors load resident: PLE shards
    // go through load_to_gpu, routed experts through the per-layer gpu_alloc path.
    // qwen4-rocm auto-enables cold_moe and PLE staging unless explicitly
    // disabled, so the streamed pools are not resident by default.
    size_t resident_non_pool = other_disk;
    const char* cm_env = std::getenv("WARPGRID_Q4_COLD_MOE");
    const char* ple_env = std::getenv("WARPGRID_Q4_NVME_PLE");
    const bool cold_on = ink::Qwen4ColdExpertStageLayout::resolve_cold_moe_enabled(
        cm_env, ink::qwen4_rocm_supports_chunked_deltanet(), free_b);
    const bool ple_on = ink::Qwen4ColdExpertStageLayout::resolve_nvme_ple_enabled(ple_env, free_b);
    if (!cold_on) resident_non_pool += expert_disk;
    if (!ple_on) resident_non_pool += ple_disk;

    const ink::Qwen4RocmCacheOptions cache;
    const int req_pool_slots = ink::Qwen4ColdExpertStageLayout::parse_pool_slots_env(
        std::getenv("WARPGRID_Q4_COLD_POOL"));
    double pool_budget_gb = vram_budget_gb;
    const double env_pool_gb = ink::Qwen4ColdExpertStageLayout::parse_positive_gb_env(
        std::getenv("WARPGRID_Q4_COLD_POOL_GB"));
    if (env_pool_gb > 0.0) pool_budget_gb = env_pool_gb;
    const int total_experts = cfg.num_experts * cfg.num_hidden_layers;
    const size_t one_expert = (total_experts > 0) ? (expert_disk / static_cast<size_t>(total_experts)) : 0;

    // Margin: scratch/buffers/workspace/concurrency headroom.
    const size_t margin = 2ULL << 30;  // 2 GiB
    auto pool_bytes_for = [&](int seq, size_t post_pool_reserve) -> size_t {
        (void)seq;
        if (!cold_on || one_expert == 0) return 0;
        const size_t total_reserve = resident_non_pool + post_pool_reserve;
        const size_t max_pool_bytes = ink::Qwen4ColdExpertStageLayout::clamp_vram_budget_bytes(
            pool_budget_gb, free_b, total_reserve);
        const int pool_slots = ink::Qwen4ColdExpertStageLayout::plan_pool_slots(
            req_pool_slots, pool_budget_gb, one_expert, total_experts,
            4096, cfg.num_experts, max_pool_bytes);
        return static_cast<size_t>(pool_slots) * one_expert;
    };

    int est_integrated = 0;
    (void)hipDeviceGetAttribute(&est_integrated, hipDeviceAttributeIntegrated, dev);
    const double est_vram_gib = static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0);
    const double est_hc_ram = ink::resolve_hicache_ram_gb_from_env(hicache_ram_gb);
    int est_pc_env = (cache.prefix_gb <= 0.0) ? 0 : -1;
    if (const char* pc = std::getenv("WARPGRID_Q4_PREFIX_CACHE"); pc && cache.prefix_gb > 0.0) {
        est_pc_env = (std::atoi(pc) != 0) ? 1 : 0;
    }
    const bool host_hicache_planned = (est_integrated == 0) && (est_pc_env != 0) &&
        ((est_hc_ram > 0.0) || (est_hc_ram < 0.0 && est_vram_gib <= 16.5 && est_pc_env != 1));
    const double est_vram_prefix_gb = (cache.stream || host_hicache_planned) ? 0.0 : cache.prefix_gb;

    const size_t req_post_pool = ink::Qwen4ColdExpertStageLayout::estimate_post_pool_vram_reserve(
        cfg, requested, max_slots, chunk, cache.stream, est_vram_prefix_gb, margin);
    const size_t req_pool_bytes = pool_bytes_for(requested, req_post_pool);
    fprintf(stderr,
            "[warpgrid] VRAM fit: free=%.2f GiB resident=%.2f GiB margin=%.1f GiB slots=%d (of %d)\n",
            free_b / 1073741824.0, (resident_non_pool + req_pool_bytes) / 1073741824.0,
            margin / 1073741824.0, max_slots, requested);
    int best = 512;
    bool found = false;
    for (int seq = requested; seq >= 512; seq -= 512) {
        const size_t post_pool = ink::Qwen4ColdExpertStageLayout::estimate_post_pool_vram_reserve(
            cfg, seq, max_slots, chunk, cache.stream, est_vram_prefix_gb, margin);
        const size_t need = resident_non_pool + pool_bytes_for(seq, post_pool) + post_pool;
        if (need <= free_b) { best = seq; found = true; break; }
    }
    if (!found) {
        fprintf(stderr,
                "[warpgrid] VRAM fit: free=%.2f GiB <= resident %.2f GiB + prefix + margin; "
                "context cannot fit even at 512 (enable WARPGRID_Q4_COLD_MOE / "
                "WARPGRID_Q4_NVME_PLE to stream weights)\n",
                free_b / 1073741824.0, (resident_non_pool + req_pool_bytes) / 1073741824.0);
    }
    return best;
}
#endif

int main(int argc, char** argv) {
    if (argc >= 2) {
        std::string cmd = argv[1];
        if (cmd == "--version" || cmd == "-V") {
            printf("warpgrid %s\n", ink::warpgrid_version());
            return 0;
        }
        if (cmd == "start" || cmd == "stop" || cmd == "status" || cmd == "restart" || cmd == "logs" || cmd == "list" || cmd == "ps") {
            return run_lifecycle(cmd, argc - 2, argv + 2);
        }
    }
    std::string model_dir;
    std::string served_name = "Inkling-2-Mini";
    std::string bind_host = "127.0.0.1";
    int port = 8888;
    int max_seq = 32768;
    int max_chunk = 512;
    int max_slots = 8;
    bool max_chunk_explicit = false;
    bool max_slots_explicit = false;
    bool auto_optimize = false;
    bool auto_dry_run = false;
    uint64_t auto_explicit_flags = 0;
    [[maybe_unused]] bool max_seq_explicit = false;
    bool bench_mode = false;
    [[maybe_unused]] bool canary_mode = false;
    [[maybe_unused]] bool session_mode = false;
    bool profile_mode = false;
    bool no_gemv = false;
    bool no_graph = false;
    bool head_nvfp4 = false;
    [[maybe_unused]] bool head_screen = false;
    [[maybe_unused]] bool head_screen_offload = false;
    [[maybe_unused]] int head_screen_bits = 0;
    [[maybe_unused]] bool hybrid_cpu_miss = false;
    bool draft_nvfp4 = false;
    bool dense_nvfp4 = false;
    bool moe_nvfp4 = false;
    bool local_kv_fp8 = true;
    bool kv_int4 = false;
    bool kv_q8 = false;
    bool low_mem = false;
    bool disable_vision = false;
    bool hybrid_moe = false;
    bool no_hybrid_moe = false;
    double vram_budget_gb = 0.0;
    double ram_budget_gb = 0.0;
    bool use_vulkan = false;
    std::string vulkan_device;
    std::string vulkan_devices;
    int vk_prefill_min_t = 0;
    bool tp_force = false;
    bool vulkan_kv_fp16 = false;
    bool prewarm = true;
    int cpu_threads = 0;
    int decode_threads = 0;
    bool cpu_pin = true;
    bool prewarm_mmap = false;
    bool turbo_max = false;
    std::string plugin_path;
    std::string plugin_config;
    std::string cpu_isa = "auto";
    int cpu_moe_max_m = -1;
    std::string ssd_cache_dir;
    double ssd_cache_gb = 8.0;
    double hicache_ram_gb = -1.0;
    double kv_budget_gb = 0.0;
    int dspark_conf_mode = -1;
    int bench_tokens = 128;
    int bench_prefill = 0;
    std::string bench_jsonl_path;
    int bench_warmup = 0;
    int bench_warmup_tokens = 0;
    int bench_repeats = 1;
    std::string bench_run_id;
    std::string bench_variant;
    std::string bench_case_id;
    int bench_pair_id = -1;
    bool bench_trace_diag = false;
    std::string bench_dump_tokens_dir;
    std::string bench_prepack_micro_path;
    int draft_k = 0;
    std::string draft_model_path;
    bool spec_ngram = false;
    std::string draft_vocab_file;
    std::string dflash2_dir;
    std::string dspark_path;
    std::string engram_path;
    float router_top_p = 1.0f;
    int router_min_k = 0;
    bool served_name_explicit = false;
    std::string loop_sidecar_path;
    std::string loop_mode = "auto";
    std::string dump_imatrix_path;
    std::string calib_file;
    std::string otlp_endpoint;
    std::string api_key;
    float default_temp = ink::kDefaultTemperature;
    float default_top_p = ink::kDefaultTopP;
    int default_top_k = ink::kDefaultTopK;
    [[maybe_unused]] bool default_temp_explicit = false;
    [[maybe_unused]] bool default_top_p_explicit = false;
    [[maybe_unused]] bool default_top_k_explicit = false;
    float default_min_p = ink::kDefaultMinP;
    float default_dry_multiplier = ink::kDefaultDryMultiplier;
    float default_dry_base = ink::kDefaultDryBase;
    int default_dry_allowed_length = ink::kDefaultDryAllowedLength;
    int default_dry_penalty_last_n = ink::kDefaultDryPenaltyLastN;
    int default_thinking_budget = 0;
    int default_reserve_answer_tokens = 0;
    bool verbose = false;
    bool loop_stop = true;
    ink::LoopAction loop_action = ink::LoopAction::Stop;
    bool loop_nudge = false;
    int loop_tool_threshold = 3;
    bool dashboard = false;
    std::string dashboard_cors_origin;
    int moe_group_thresh = 64;
    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master = "127.0.0.1:29500";
    std::string rank_cache_dir;
    ink::DsColdMoeConfig ds_cold_moe;
    ink::CacheRetentionConfig cache_retention;
    std::string prefill_mode = "exact";
    [[maybe_unused]] std::string tc_dtype_str = "bf16";
    [[maybe_unused]] std::string kv_dtype_str = "bf16";
    [[maybe_unused]] std::string moe_tc_dtype_str = "fp16";
    [[maybe_unused]] int moe_tc_thresh = 8;
    if (const char* mt = std::getenv("WARPGRID_Q4_MOE_TC_THRESH")) {
        char* endp = nullptr;
        long v = std::strtol(mt, &endp, 10);
        if (mt[0] && endp && *endp == '\0' && v >= 1 && v <= 65536) {
            moe_tc_thresh = static_cast<int>(v);
        } else {
            fprintf(stderr, "[warpgrid] Warning: ignoring invalid WARPGRID_Q4_MOE_TC_THRESH='%s'\n", mt);
        }
    }
    std::string bench_prompt = "What is 17 * 19? Reply with just the number.";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--served-model-name" && i + 1 < argc) { served_name = argv[++i]; served_name_explicit = true; }
        else if (a == "--host") {
            if (i + 1 >= argc || std::strlen(argv[i + 1]) == 0) {
                fprintf(stderr, "Error: --host requires an IPv4 bind address (e.g. 127.0.0.1 or 0.0.0.0)\n");
                return 1;
            }
            bind_host = argv[++i];
            uint32_t parsed_addr = 0;
            std::string host_err;
            if (!ink::parse_bind_ipv4_address(bind_host, parsed_addr, host_err)) {
                fprintf(stderr, "Error: %s\n", host_err.c_str());
                return 1;
            }
        }
        else if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if ((a == "--max-seq-len" || a == "--max-seq") && i + 1 < argc) { max_seq = std::stoi(argv[++i]); max_seq_explicit = true; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::MaxSeqLen); }
        else if (a == "--max-chunk" && i + 1 < argc) { max_chunk = std::stoi(argv[++i]); max_chunk_explicit = true; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::MaxChunk); }
        else if (a == "--max-slots" && i + 1 < argc) { max_slots = std::stoi(argv[++i]); max_slots_explicit = true; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::MaxSlots); }
        else if (a == "--auto" || a == "--auto-optimize") auto_optimize = true;
        else if (a == "--auto-dry-run") { auto_dry_run = true; auto_optimize = true; }
        else if (a == "--bench") bench_mode = true;
        else if (a == "--canary") canary_mode = true;
        else if (a == "--session") session_mode = true;
        else if (a == "--profile") profile_mode = true;
        else if (a == "--bench-tokens" && i + 1 < argc) bench_tokens = std::stoi(argv[++i]);
        else if (a == "--bench-prefill" && i + 1 < argc) bench_prefill = std::stoi(argv[++i]);
        else if (a == "--bench-jsonl" && i + 1 < argc) bench_jsonl_path = argv[++i];
        else if (a == "--bench-warmup" && i + 1 < argc) bench_warmup = std::max(0, std::stoi(argv[++i]));
        else if (a == "--bench-warmup-tokens" && i + 1 < argc) bench_warmup_tokens = std::max(0, std::stoi(argv[++i]));
        else if (a == "--bench-repeats" && i + 1 < argc) bench_repeats = std::max(1, std::stoi(argv[++i]));
        else if (a == "--bench-run-id" && i + 1 < argc) bench_run_id = argv[++i];
        else if (a == "--bench-variant" && i + 1 < argc) bench_variant = argv[++i];
        else if (a == "--bench-case-id" && i + 1 < argc) bench_case_id = argv[++i];
        else if (a == "--bench-pair-id" && i + 1 < argc) bench_pair_id = std::stoi(argv[++i]);
        else if (a == "--bench-trace-diag") bench_trace_diag = true;
        else if (a == "--bench-dump-tokens-dir" && i + 1 < argc) bench_dump_tokens_dir = argv[++i];
        else if (a == "--bench-prepack-micro" && i + 1 < argc) bench_prepack_micro_path = argv[++i];
        else if (a == "--draft-k" && i + 1 < argc) { draft_k = std::stoi(argv[++i]); ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::DraftK); }
        else if (a == "--draft-model" && i + 1 < argc) draft_model_path = argv[++i];
        else if (a == "--spec-ngram") spec_ngram = true;
        else if (a == "--draft-vocab-file" && i + 1 < argc) draft_vocab_file = argv[++i];
        else if (a == "--dflash2" && i + 1 < argc) { dflash2_dir = argv[++i]; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::DFlash2); }
        else if (a == "--dspark" && i + 1 < argc) { dspark_path = argv[++i]; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::DSpark); }
        else if ((a == "--engram" || a == "--ple") && i + 1 < argc) { engram_path = argv[++i]; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::EngramPath); }
        else if (a == "--router-top-p") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --router-top-p requires a float in (0.0, 1.0]\n");
                return 1;
            }
            try { router_top_p = std::stof(argv[++i]); } catch (...) {
                fprintf(stderr, "Error: --router-top-p must be a valid float in (0.0, 1.0]\n");
                return 1;
            }
            if (!(router_top_p > 0.0f && router_top_p <= 1.0f)) {
                fprintf(stderr, "Error: --router-top-p must be in (0.0, 1.0]\n");
                return 1;
            }
            ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::RouterTopP);
        }
        else if (a == "--router-min-k") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --router-min-k requires a non-negative integer\n");
                return 1;
            }
            try { router_min_k = std::stoi(argv[++i]); } catch (...) {
                fprintf(stderr, "Error: --router-min-k must be a valid non-negative integer\n");
                return 1;
            }
            if (router_min_k < 0) {
                fprintf(stderr, "Error: --router-min-k must be >= 0\n");
                return 1;
            }
            ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::RouterMinK);
        }
        else if (a == "--loop-sidecar" && i + 1 < argc) loop_sidecar_path = argv[++i];
        else if (a == "--loop-mode" && i + 1 < argc) loop_mode = argv[++i];
        else if (a == "--dump-imatrix" && i + 1 < argc) dump_imatrix_path = argv[++i];
        else if (a == "--calib-file" && i + 1 < argc) calib_file = argv[++i];
        else if (a == "--otlp-endpoint" && i + 1 < argc) otlp_endpoint = argv[++i];
        else if (a == "--api-key") {
            if (i + 1 >= argc || std::strlen(argv[i + 1]) == 0) {
                fprintf(stderr, "Error: --api-key requires a non-empty value\n");
                return 1;
            }
            api_key = argv[++i];
        }
        else if (a == "--api-key-file") {
            if (i + 1 >= argc || std::strlen(argv[i + 1]) == 0) {
                fprintf(stderr, "Error: --api-key-file requires a file path (or '-' for stdin)\n");
                return 1;
            }
            std::string key_err;
            if (!ink::read_api_key_from_file(argv[++i], api_key, key_err)) {
                fprintf(stderr, "Error: %s\n", key_err.c_str());
                return 1;
            }
        }
        else if (a == "--default-temp" && i + 1 < argc) { default_temp = std::stof(argv[++i]); default_temp_explicit = true; }
        else if (a == "--default-top-p" && i + 1 < argc) { default_top_p = std::stof(argv[++i]); default_top_p_explicit = true; }
        else if (a == "--default-top-k" && i + 1 < argc) { default_top_k = std::max(0, std::stoi(argv[++i])); default_top_k_explicit = true; }
        else if (a == "--default-min-p" && i + 1 < argc) default_min_p = std::stof(argv[++i]);
        else if (a == "--dry-multiplier" && i + 1 < argc) default_dry_multiplier = std::stof(argv[++i]);
        else if (a == "--dry-base" && i + 1 < argc) default_dry_base = std::stof(argv[++i]);
        else if (a == "--dry-allowed-length" && i + 1 < argc) default_dry_allowed_length = std::stoi(argv[++i]);
        else if (a == "--dry-penalty-last-n" && i + 1 < argc) default_dry_penalty_last_n = std::stoi(argv[++i]);
        else if (a == "--default-thinking-budget" && i + 1 < argc) default_thinking_budget = std::stoi(argv[++i]);
        else if (a == "--reserve-answer-tokens" && i + 1 < argc) default_reserve_answer_tokens = std::max(0, std::stoi(argv[++i]));
        else if (a == "--verbose" || a == "-v") verbose = true;
        else if (a == "--no-loop-stop" || a == "--no-loop-guard") loop_stop = false;
        else if (a == "--loop-nudge") loop_nudge = true;
        else if (a == "--loop-tool-threshold" && i + 1 < argc) loop_tool_threshold = std::max(2, std::stoi(argv[++i]));
        else if (a == "--loop-action" && i + 1 < argc) {
            if (!ink::parse_loop_action(argv[++i], loop_action)) {
                fprintf(stderr, "Error: invalid --loop-action (expected: stop | compact-hint | context-error)\n");
                return 1;
            }
        }
        else if (a == "--dashboard") dashboard = true;
        else if (a == "--dashboard-cors-origin" && i + 1 < argc) dashboard_cors_origin = argv[++i];
        else if (a == "--moe-group-thresh" && i + 1 < argc) moe_group_thresh = std::stoi(argv[++i]);
        else if (a == "--tp-size" && i + 1 < argc) tp_size = std::stoi(argv[++i]);
        else if (a == "--tp-rank" && i + 1 < argc) tp_rank = std::stoi(argv[++i]);
        else if (a == "--tp-master" && i + 1 < argc) tp_master = argv[++i];
        else if (a == "--rank-cache" && i + 1 < argc) { rank_cache_dir = argv[++i]; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::RankCacheDir); }
        else if (a == "--cold-moe-pct" || a == "--cold-moe-cache-mb" || a == "--moe-nvme-dir" || a == "--hot-experts" || a == "--export-expert-profile") {
            std::string cm_err;
            if (ink::parse_ds_cold_moe_cli_flag(argc, argv, i, ds_cold_moe, cm_err) < 0) {
                fprintf(stderr, "Error: %s\n", cm_err.c_str());
                return 1;
            }
            if (a == "--cold-moe-pct") ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::ColdMoePct);
            else if (a == "--moe-nvme-dir") ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::MoeNvmeDir);
            else if (a == "--hot-experts") ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::HotExperts);
            else if (a == "--export-expert-profile") ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::ExportExpertProfile);
        }
        else if (a == "--rank-cache-max-gb" || a == "--moe-nvme-max-gb" || a == "--cache-keep-latest" || a == "--prune-caches") {
            std::string cr_err;
            if (ink::parse_cache_retention_cli_flag(argc, argv, i, cache_retention, cr_err) < 0) {
                fprintf(stderr, "Error: %s\n", cr_err.c_str());
                return 1;
            }
        }
        else if (a == "--prompt" && i + 1 < argc) bench_prompt = argv[++i];
        else if (a == "--prompt-file" && i + 1 < argc) {
            std::ifstream pf(argv[++i]);
            if (!pf) {
                fprintf(stderr, "Error: cannot open --prompt-file %s\n", argv[i]);
                return 1;
            }
            std::stringstream pss;
            pss << pf.rdbuf();
            bench_prompt = pss.str();
        }
        else if (a == "--no-gemv") no_gemv = true;
        else if (a == "--no-graph") no_graph = true;
        else if (a == "--kv-budget-gb" && i + 1 < argc) kv_budget_gb = std::stod(argv[++i]);
        else if (a == "--dspark-conf" && i + 1 < argc) {
            std::string v = argv[++i];
            if (v == "0" || v == "off" || v == "false") dspark_conf_mode = 0;
            else if (v == "1" || v == "on" || v == "true") dspark_conf_mode = 1;
            else dspark_conf_mode = -1;
        }
        else if (a == "--head-nvfp4") head_nvfp4 = true;
        else if (a == "--head-screen") head_screen = true;
        else if (a == "--head-screen-offload") { head_screen = true; head_screen_offload = true; }
        else if (a == "--head-screen-bits") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --head-screen-bits requires a value (6 or 8)\n");
                return 1;
            }
            const char* raw = argv[++i];
            if (std::strcmp(raw, "6") == 0) {
                head_screen_bits = 6;
            } else if (std::strcmp(raw, "8") == 0) {
                head_screen_bits = 8;
            } else {
                fprintf(stderr, "Error: invalid --head-screen-bits '%s' (expected: 6 or 8)\n", raw);
                return 1;
            }
        }
        else if (a == "--hybrid-cpu-miss") hybrid_cpu_miss = true;
        else if (a == "--draft-nvfp4") draft_nvfp4 = true;
        else if (a == "--dense-nvfp4") dense_nvfp4 = true;
        else if (a == "--moe-nvfp4") moe_nvfp4 = true;
        else if (a == "--local-kv-fp8") local_kv_fp8 = true;
        else if (a == "--no-local-kv-fp8") local_kv_fp8 = false;
        else if (a == "--kv-int4") { kv_int4 = true; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::KvInt4); }
        else if (a == "--kv-q8") { kv_q8 = true; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::KvQ8); }
        else if (a == "--low-mem") { low_mem = true; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::LowMem); }
        else if (a == "--no-vision") { disable_vision = true; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::DisableVision); }
        else if (a == "--hybrid") hybrid_moe = true;
        else if (a == "--no-hybrid") no_hybrid_moe = true;
        else if (a == "--vram-budget" && i + 1 < argc) vram_budget_gb = std::stod(argv[++i]);
        else if (a == "--vulkan") use_vulkan = true;
        else if (a == "--backend" && i + 1 < argc) {
            const auto bc = warpgrid::vulkan::parse_backend_choice(argv[++i]);
            if (bc == warpgrid::vulkan::BackendChoice::Vulkan) use_vulkan = true;
            else if (bc == warpgrid::vulkan::BackendChoice::Cpu) { use_vulkan = false; vulkan_device.clear(); vulkan_devices.clear(); }
            else if (bc == warpgrid::vulkan::BackendChoice::Invalid) {
                fprintf(stderr, "Error: unknown --backend '%s' (expected: vulkan, cpu, auto)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "--vulkan-device" && i + 1 < argc) { vulkan_device = argv[++i]; use_vulkan = true; }
        else if (a == "--vulkan-devices" && i + 1 < argc) { vulkan_devices = argv[++i]; use_vulkan = true; }
        else if (a == "--vk-prefill-min-t" && i + 1 < argc) vk_prefill_min_t = std::atoi(argv[++i]);
        else if (a == "--tp-force") tp_force = true;
        else if (a == "--vulkan-kv-fp16") { vulkan_kv_fp16 = true; use_vulkan = true; }
        else if (a == "--no-prewarm") prewarm = false;
        else if (a == "--ram-budget" && i + 1 < argc) ram_budget_gb = std::stod(argv[++i]);
        else if (a == "--cpu-threads" && i + 1 < argc) cpu_threads = std::stoi(argv[++i]);
        else if (a == "--decode-threads" && i + 1 < argc) decode_threads = std::stoi(argv[++i]);
        else if (a == "--cpu-pin") cpu_pin = true;
        else if (a == "--no-cpu-pin") cpu_pin = false;
        else if (a == "--prewarm-mmap") prewarm_mmap = true;
        else if (a == "--turbo-max") turbo_max = true;
        else if (a == "--plugin" && i + 1 < argc) plugin_path = argv[++i];
        else if (a == "--plugin-config" && i + 1 < argc) plugin_config = argv[++i];
        else if (a == "--cpu-isa" && i + 1 < argc) cpu_isa = argv[++i];
        else if (a == "--cpu-moe-max-m" && i + 1 < argc) cpu_moe_max_m = std::stoi(argv[++i]);
        else if (a == "--ssd-cache" && i + 1 < argc) { ssd_cache_dir = argv[++i]; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::SsdCacheDir); }
        else if (a == "--ssd-cache-gb" && i + 1 < argc) { ssd_cache_gb = std::stod(argv[++i]); ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::SsdCacheGb); }
        else if (a == "--hicache-ram-gb" && i + 1 < argc) {
            hicache_ram_gb = std::stod(argv[++i]);
            if (!std::isfinite(hicache_ram_gb) || hicache_ram_gb < 0.0) {
                fprintf(stderr, "Error: --hicache-ram-gb must be a finite number >= 0 (0 disables host RAM HiCache)\n");
                return 1;
            }
        }
        else if (a == "--prefill-mode" && i + 1 < argc) prefill_mode = argv[++i];
        else if (a == "--tc-dtype" && i + 1 < argc) tc_dtype_str = argv[++i];
        else if (a == "--kv-dtype") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --kv-dtype requires a value (bf16 or fp8)\n");
                return 1;
            }
            kv_dtype_str = argv[++i];
            if (kv_dtype_str != "bf16" && kv_dtype_str != "fp8") {
                fprintf(stderr, "Error: invalid --kv-dtype '%s' (expected: bf16 or fp8)\n", kv_dtype_str.c_str());
                return 1;
            }
        }
        else if (a == "--moe-tc-dtype" && i + 1 < argc) moe_tc_dtype_str = argv[++i];
        else if (a == "--moe-tc-thresh") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --moe-tc-thresh requires a positive integer\n");
                return 1;
            }
            const char* raw = argv[++i];
            char* endp = nullptr;
            long v = std::strtol(raw, &endp, 10);
            if (!raw[0] || !endp || *endp != '\0' || v < 1 || v > 65536) {
                fprintf(stderr, "Error: invalid --moe-tc-thresh '%s' (expected positive integer in [1, 65536])\n", raw);
                return 1;
            }
            moe_tc_thresh = static_cast<int>(v);
        }
        else if (a == "--help" || a == "-h") {
            fprintf(stderr,
                    "Usage: %s --model <snapshot_dir> [options]\n"
                    "  --auto, --auto-optimize Auto-detect hardware/model and select optimal safe serving switches\n"
                    "  --auto-dry-run         Print auto-resolved switches and equivalent CLI command, then exit 0\n"
                    "  --host <addr>          HTTP server bind address (default: 127.0.0.1; use 0.0.0.0 for LAN/containers)\n"
                    "  --port <N>             HTTP server port (default: 8888)\n"
                    "  --api-key <key>        Require Bearer / x-api-key authentication\n"
                    "  --api-key-file <path>  Read API key from file (or '-' for stdin) without exposing it in argv/env\n"
                    "  --max-seq-len <N>      Max context length (default: 32768)\n"
                    "  --max-chunk <N>        Prefill chunk size (default: 2048 for Qwen4, 512 otherwise)\n"
                    "  --max-slots <N>        Concurrent sequence slots (default: 4)\n"
                    "  --dflash2 <dir>        DFlash2 speculative drafter directory\n"
                    "  --dspark <path>        DeepSeek-V4.1 DSpark speculative drafter path\n"
                    "  --engram <path>        DeepSeek-V4.1 Engram sidecar GGUF path\n"
                    "  --router-top-p <F>     DeepSeek-V4.1/Ergo MoE router top-p expert pruning in (0.0, 1.0] (default: 1.0 = off)\n"
                    "  --router-min-k <N>     DeepSeek-V4.1/Ergo MoE router minimum active experts per token (default: 0)\n"
                    "  --loop-sidecar <path>  Qwen4 Adaptive-Loop sidecar (.safetensors or directory)\n"
                    "  --loop-mode <M>        Qwen4 loop mode: auto (default), t1, t2, t3\n"
                    "  --draft-k <N>          Speculative draft width (default: 5..7)\n"
                    "  --draft-nvfp4          Opt-in: quantize DFlash2 drafter + draft LM head to NVFP4 (keeps target lossless)\n"
                    "  --fast-fp8             Opt-in: quantize dense/HC/shared/LM-head + drafter to NVFP4 + FP8 KV\n"
                    "  --dry-multiplier <F>   Opt-in DRY repetition penalty (default: 0.0 = off; disabled at temp=0)\n"
                    "  --dry-allowed-length N Minimum repeated n-gram length before DRY triggers (default: 3; use 8 for prose)\n"
                    "  --tp-size <N> --tp-rank <R> --tp-master <host:port>  Tensor parallelism\n"
                    "  --rank-cache <dir>     Pre-sharded per-rank weight cache directory for fast TP cold starts\n"
                    "  --rank-cache-max-gb N  Optional disk quota in GiB for .wgrc rank caches (0 = unlimited)\n"
                    "  --cold-moe-pct <0..50> Offload N%% of DeepSeek EXL3 MoE experts per layer to local NVMe (default: 0 = off)\n"
                   "  --cold-moe-cache-mb <N|auto> Dynamic VRAM cache budget for DeepSeek cold experts (auto=default, 0=off, N=MiB)\n"
                    "  --moe-nvme-dir <dir>   Directory for DeepSeek cold-MoE NVMe backing files (default: --rank-cache or /tmp/wg-ds-moe-nvme)\n"
                    "  --moe-nvme-max-gb N    Optional disk quota in GiB for .wgcm cold-MoE partitions (0 = unlimited)\n"
                    "  --cache-keep-latest N  Retain at most N fingerprints per rank on replacement (default: 1)\n"
                    "  --prune-caches         Run eager startup cache GC across configured cache directories and log reclaimed GiB\n"
                    "  --hot-experts <file>   Optional expert routing frequency profile for cold-MoE hot/cold partitioning\n"
                    "  --export-expert-profile <file> Export online per-layer expert routing hit counters on shutdown\n"
                    "  --prefill-mode <M>     Prefill quality/speed preset: exact (default, 100%% lossless), fast (top-4 MoE prefill, exact tail+decode),\n"
                    "                         or turbo (fast + Prefill Scout: lossy chunk pruning; best for long prose/RAG, not dense code)\n"
                    "  --head-screen          Qwen4 CUDA certified lossless LM-head screen (keeps exact BF16 argmax parity)\n"
                    "  --head-screen-offload  Qwen4 CUDA certified LM-head screen with exact BF16 offloaded to Host RAM\n"
                    "  --head-screen-bits <B> Certified LM-head screen bitwidth: 6 (Q6_G64) or 8 (Q8); default auto (6 under --low-mem offload)\n"
                    "  --tc-dtype <D>         Qwen4 CUDA dense NVFP4 TC dtype: bf16 (default), fp16, tf32, or off (exact SIMT)\n"
                    "  --kv-dtype <D>         Qwen4 CUDA KV cache dtype: bf16 (default) or fp8 (dynamic per-head-token FP8 E4M3, -49.2%% KV VRAM)\n"
                    "  --moe-tc-dtype <D>     Qwen4 CUDA 3-tier Q3 MoE L2-hot TC dtype: fp16 (default), bf16, or off (exact SIMT)\n"
                    "  --moe-tc-thresh <N>    Qwen4 CUDA 3-tier Q3 MoE min tokens/expert for TC path (default: 8)\n"
                    "  --bench [--bench-tokens N] [--bench-prefill N] [--profile]\n"
                    "  --vulkan               GGUF engine: offload projections to a Vulkan GPU (make NO_CUDA=1 VULKAN=1)\n"
                    "  --backend <B>          Compute backend selection: vulkan, cpu, or auto\n"
                    "  --vulkan-device <D>    Vulkan device index or name/vendor substring (intel, rtx, amd, llvmpipe);\n"
                    "                         default: discrete > integrated GPU. --vram-budget <GB> caps the weights\n"
                    "  --vulkan-devices <S>   Multi-GPU heterogeneous Vulkan TP (auto, all, 0,1, amd,intel, nvidia,intel);\n"
                    "                         auto-probes BW/PCIe/ReBAR with anti-straggler guard (--tp-force overrides)\n"
                    "  --vulkan-kv-fp16       GGUF engine: keep the resident Vulkan KV in FP16 even when FP32 would fit\n"
                    "  --no-prewarm           GGUF engine: skip reading the model file into the page cache before loading\n"
                    "  --vk-prefill-min-t <N> Prefill minimum token threshold for Vulkan offload (0 = auto: 16 dGPU, 64 UMA iGPU)\n"
                    "  --ssd-cache <dir>      Persistent NVMe prefix cache directory (--ssd-cache-gb N sets quota)\n"
                    "  --hicache-ram-gb <GB>  SPEC-23 Tier-2 Host RAM HiCache budget across discrete-GPU backends (env: WARPGRID_HICACHE_RAM_GB; auto on <=16.5 GiB GPUs, bypassed on UMA, 0=off)\n"
                    "  --reserve-answer-tokens <N> Reserve N tokens inside the completion window for final content after reasoning\n"
                    "  --spec-ngram           Zero-VRAM prompt-lookup N-gram/suffix speculative decoding (GGUF, Qwen4 CUDA, and\n"
                    "                         Qwen4 Apple Metal, where --dflash2 wins if it loads). --draft-k sets the width\n"
                    "                         (default 5, max 7; 3 with concurrent requests). Not token-identical to a run without it\n"
                    "  --draft-model <gguf>   GGUF engine: lossless speculative decoding using a smaller GGUF draft model\n"
                    "  --cpu-isa <isa>        GGUF CPU ISA override: auto|scalar|avx2|vnni|avx512|sdot|i8mm|sve2|sme2|rvv\n"
                    "  --cpu-threads <N>      CPU worker threads for prefill (0 = topology-aware auto)\n"
                    "  --decode-threads <N>   Dedicated CPU worker threads for T=1 decode (0 = auto; capped for <=2.5 GiB models)\n"
                    "  --cpu-pin / --no-cpu-pin Pin CPU workers to P-cores & NUMA-interleaved topology (default: on)\n"
                    "  --prewarm-mmap         Opt-in OS page prefetch (MADV_WILLNEED / PrefetchVirtualMemory) at load\n"
                    "  --turbo-max            Windows Turbo Max mode: HIGH priority, disable EcoQoS throttling, 1ms timer\n"
                    "  --plugin <lib>         Load C99 Accelerator / NPU plugin (.so / .dll) via WarpGrid Plugin ABI v1\n"
                    "  --plugin-config <str>  Optional configuration string passed to --plugin init()\n"
                    "  --version, -V          Print warpgrid version and exit\n"
                    "\nDaemon lifecycle subcommands:\n"
                    "  %s start   --model <dir> [--instance NAME] [--port N] [--start-timeout-ms MS] [server options...]\n"
                    "  %s stop    [--instance NAME]\n"
                    "  %s restart [--instance NAME] [--api-key KEY] [--start-timeout-ms MS]\n"
                    "  %s status  [--instance NAME | --all]\n"
                    "  %s list    (or ps) List all instances in --state-dir\n"
                    "  %s logs    [--instance NAME] [--tail N] [-f]\n",
                    argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0]);
            return 0;
        }
        else if (a == "--fast-fp8") {
            head_nvfp4 = true;
            draft_nvfp4 = true;
            dense_nvfp4 = true;
            moe_nvfp4 = true;
            local_kv_fp8 = true;
        }
    }

#if !defined(WARPGRID_VULKAN)
    if (use_vulkan || !vulkan_devices.empty()) {
        fprintf(stderr, "Error: --vulkan / --vulkan-device / --vulkan-devices need the Vulkan backend, which this binary was built without.\n"
                        "       Rebuild with: make NO_CUDA=1 VULKAN=1\n");
        return 1;
    }
#endif

    if (!turbo_max) {
        if (const char* env_tm = std::getenv("WARPGRID_TURBO_MAX"); env_tm && env_tm[0] == '1') {
            turbo_max = true;
        }
    }
#ifdef _WIN32
    ink::win32::TurboMaxGuard win_turbo_guard;
    if (turbo_max) win_turbo_guard.enable(false);
#else
    (void)turbo_max;
#endif

    if (api_key.empty()) {
        if (const char* env_key = std::getenv("WARPGRID_API_KEY"); env_key && env_key[0] != '\0') {
            api_key = env_key;
        }
    }
    ink::PrefillModeSettings pm;
    if (!ink::resolve_prefill_mode(prefill_mode, pm)) {
        fprintf(stderr, "Error: invalid --prefill-mode '%s' (expected: exact, fast, or turbo)\n", prefill_mode.c_str());
        return 1;
    }
    // Fine-grained env-var-only overrides
    if (const char* ev = std::getenv("WARPGRID_PREFILL_TOPK"); ev && ev[0] != '\0') {
        pm.prefill_topk = std::atoi(ev);
    }
    if (const char* ev = std::getenv("WARPGRID_PREFILL_EXACT_TAIL"); ev && ev[0] != '\0') {
        pm.prefill_exact_tail = std::atoi(ev);
    }
    if (const char* ev = std::getenv("WARPGRID_PREFILL_SCOUT"); ev && ev[0] != '\0') {
        pm.scout.mode = ev;
    }
    if (const char* ev = std::getenv("WARPGRID_PREFILL_SCOUT_KEEP"); ev && ev[0] != '\0') {
        pm.scout.keep_ratio = static_cast<float>(std::atof(ev));
    }
    if (const char* ev = std::getenv("WARPGRID_PREFILL_SCOUT_MIN_TOKENS"); ev && ev[0] != '\0') {
        pm.scout.min_tokens = std::atoi(ev);
    }
    const int prefill_topk = pm.prefill_topk;
    const int prefill_exact_tail = pm.prefill_exact_tail;
    (void)prefill_topk;
    (void)prefill_exact_tail;
    const ink::PrefillScoutConfig scout_cfg = pm.scout;
    ink::PrefillScout prefill_scout(scout_cfg);

    try {
        ink::gguf::q8_isa_override() = ink::gguf::parse_cpu_isa(cpu_isa);
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }

    const bool ds_tp_worker_no_model = (tp_size > 1 && tp_rank > 0 && model_dir.empty());
    (void)ds_tp_worker_no_model;
    (void)served_name_explicit;
    (void)dspark_path;
    (void)engram_path;
    (void)router_top_p;
    (void)router_min_k;
    (void)rank_cache_dir;
    (void)ds_cold_moe;
    (void)cache_retention;
    if (cache_retention.prune_caches && model_dir.empty() &&
        (!rank_cache_dir.empty() || !ds_cold_moe.nvme_dir.empty())) {
        ink::CacheReclaimer reclaimer(cache_retention);
        std::string rc_key = ink::cache_reclaim_detail::canonical_dir_key(rank_cache_dir);
        std::string cm_key = ink::cache_reclaim_detail::canonical_dir_key(ds_cold_moe.nvme_dir);
        if (!rank_cache_dir.empty()) {
            auto r = reclaimer.startup_gc(rank_cache_dir, -1);
            ink::log_cache_reclaim_result("prune", rank_cache_dir, r);
        }
        if (!ds_cold_moe.nvme_dir.empty() && cm_key != rc_key) {
            auto r = reclaimer.startup_gc(ds_cold_moe.nvme_dir, -1);
            ink::log_cache_reclaim_result("prune", ds_cold_moe.nvme_dir, r);
        }
        return 0;
    }
#if !defined(WARPGRID_NO_CUDA) && !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
    if (!ds_tp_worker_no_model && model_dir.empty()) {
#else
    if (model_dir.empty()) {
#endif
        fprintf(stderr, "Usage: %s --model <snapshot_dir|model.gguf> [--port 8888] [--api-key <key>] [--max-seq-len 32768] [--bench]\n"
                        "       GGUF / Qwen2-3 / DeepSeek-R1-Distill / Llama: [--kv-q8 | --kv-int4] [--cpu-threads N] [--prompt TEXT]\n", argv[0]);
        fprintf(stderr, "       [--ssd-cache <dir>[,<dir2>,...]] [--ssd-cache-gb 16]\n"
                        "       --ssd-cache: persistent NVMe prefix cache dir; a comma-separated list (e.g.\n"
                        "       /mnt/nvme0/wg,/mnt/nvme1/wg) stripes large entries across all dirs with parallel I/O.\n"
                        "       --ssd-cache-gb is the total quota across all dirs.\n");
        return 1;
    }

    ink::storage::log_storage_preflight({model_dir, ssd_cache_dir});

    if (auto_optimize) {
        std::string probe_disk = !ds_cold_moe.nvme_dir.empty() ? ds_cold_moe.nvme_dir
                                 : (!rank_cache_dir.empty() ? rank_cache_dir : "/tmp");
        auto hw = ink::auto_opt::probe_hardware(probe_disk);
        auto mp = ink::auto_opt::probe_model(model_dir, ds_cold_moe.nvme_dir);

        ink::auto_opt::AutoConfig cur;
        cur.tp_size = tp_size;
        cur.tp_rank = tp_rank;
        cur.max_slots = max_slots;
        cur.max_seq_len = max_seq;
        cur.max_chunk = max_chunk;
        cur.cold_moe_pct = ds_cold_moe.cold_pct;
        cur.moe_nvme_dir = ds_cold_moe.nvme_dir;
        cur.hot_experts_path = ds_cold_moe.hot_experts_path;
        cur.export_expert_profile_path = ds_cold_moe.export_profile_path;
        cur.draft_k = draft_k;
        cur.dflash2_dir = dflash2_dir;
        cur.dspark_path = dspark_path;
        cur.router_top_p = router_top_p;
        cur.router_min_k = router_min_k;
        cur.ssd_cache_dir = ssd_cache_dir;
        cur.ssd_cache_gb = ssd_cache_gb;
        cur.rank_cache_dir = rank_cache_dir;
        cur.engram_path = engram_path;
        cur.low_mem = low_mem;
        cur.disable_vision = disable_vision;
        cur.kv_int4 = kv_int4;
        cur.kv_q8 = kv_q8;

        auto res = ink::auto_opt::resolve_policy(hw, mp, auto_explicit_flags, cur);
        if (res.config.max_slots != max_slots) max_slots_explicit = true;
        if (res.config.max_chunk != max_chunk) max_chunk_explicit = true;
        max_slots = res.config.max_slots;
        max_seq = res.config.max_seq_len;
        max_chunk = res.config.max_chunk;
        ds_cold_moe.cold_pct = res.config.cold_moe_pct;
        ds_cold_moe.nvme_dir = res.config.moe_nvme_dir;
        ds_cold_moe.hot_experts_path = res.config.hot_experts_path;
        ds_cold_moe.export_profile_path = res.config.export_expert_profile_path;
        draft_k = res.config.draft_k;
        dflash2_dir = res.config.dflash2_dir;
        dspark_path = res.config.dspark_path;
        router_top_p = res.config.router_top_p;
        router_min_k = res.config.router_min_k;
        ssd_cache_dir = res.config.ssd_cache_dir;
        ssd_cache_gb = res.config.ssd_cache_gb;
        rank_cache_dir = res.config.rank_cache_dir;
        engram_path = res.config.engram_path;
        low_mem = res.config.low_mem;
        disable_vision = res.config.disable_vision;
        kv_int4 = res.config.kv_int4;
        kv_q8 = res.config.kv_q8;

        std::string summary = ink::auto_opt::format_summary(hw, mp, res);
        if (auto_dry_run) {
            std::string eq_cli = ink::auto_opt::format_equivalent_cli(argv[0], model_dir, res.config);
            std::fprintf(stdout, "%s\nEquivalent CLI:\n  %s\n", summary.c_str(), eq_cli.c_str());
            return 0;
        }
        std::fprintf(stderr, "%s", summary.c_str());
    }

    try {
#if !defined(WARPGRID_NO_CUDA)
#if 1
        // Detect DeepSeek-V4.1 (EXL3 directory or GGUF with deepseek41 architecture, or TP worker without --model)
        enum class Ds41Kind { None, Exl3, Gguf };
        auto detect_ds41 = [&](const std::string& p) -> Ds41Kind {
            namespace fs = std::filesystem;
            std::error_code ec;
            if (p.empty()) return ds_tp_worker_no_model ? Ds41Kind::Gguf : Ds41Kind::None;
            if (!fs::exists(p, ec)) return Ds41Kind::None;
            auto is_ds41_gguf = [](const std::string& gp) -> bool {
                try {
                    ink::GgufFile gf;
                    gf.open(gp);
                    std::string arch = gf.get_str("general.architecture", "");
                    return arch == "deepseek41" || arch == "deepseek_v41";
                } catch (...) {
                    return false;
                }
            };
            if (fs::is_regular_file(p, ec)) {
                return is_ds41_gguf(p) ? Ds41Kind::Gguf : Ds41Kind::None;
            }
            if (fs::is_directory(p, ec)) {
                auto cfg_path = fs::path(p) / "config.json";
                if (fs::exists(cfg_path, ec)) {
                    std::ifstream cf(cfg_path);
                    if (cf) {
                        std::string text((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
                        try {
                            auto j = json::parse(text);
                            bool is_ds41 = false;
                            if (j.contains("model_type") && j["model_type"].as_str() == "deepseek_v41") is_ds41 = true;
                            if (j.contains("architectures") && j["architectures"].is_array()) {
                                for (const auto& a : j["architectures"].arr) {
                                    if (a.as_str() == "DeepseekV41ForCausalLM") is_ds41 = true;
                                }
                            }
                            bool is_exl3 = j.contains("quantization_config") &&
                                           j["quantization_config"].contains("quant_method") &&
                                           j["quantization_config"]["quant_method"].as_str() == "exl3";
                            if (is_ds41 && is_exl3) return Ds41Kind::Exl3;
                        } catch (...) {}
                    }
                    return Ds41Kind::None;
                }
                for (const auto& entry : fs::directory_iterator(p, ec)) {
                    if (entry.is_regular_file(ec)) {
                        std::string ep = entry.path().string();
                        if (ep.size() >= 5) {
                            std::string ext = ep.substr(ep.size() - 5);
                            std::transform(ext.begin(), ext.end(), ext.begin(),
                                           [](unsigned char c) { return (char)std::tolower(c); });
                            if (ext == ".gguf" && is_ds41_gguf(ep)) return Ds41Kind::Gguf;
                        }
                    }
                }
            }
            return Ds41Kind::None;
        };

        Ds41Kind ds_kind = detect_ds41(model_dir);
        if (ds_kind != Ds41Kind::None) {
            if (!served_name_explicit) served_name = "DeepSeek-V4.1-Flash";
            auto ds = std::make_unique<ink::DeepSeekV41Model>();
            ds->engram_path = engram_path;
            ds->dspark_path = dspark_path;
            ds->draft_k = (!dspark_path.empty() || (ds_kind == Ds41Kind::Exl3 && draft_k > 0))
                              ? (draft_k > 0 ? draft_k : 5)
                              : 0;
            ds->tp_size = tp_size;
            ds->tp_rank = tp_rank;
            ds->tp_master = tp_master;
            ds->rank_cache_dir = rank_cache_dir;
            ds->cold_moe = ds_cold_moe;
            ds->cache_retention = cache_retention;
            ds->router_top_p = router_top_p;
            ds->router_min_k = router_min_k;
            ds->disable_vision = disable_vision;
            ds->kv_budget_gb = kv_budget_gb;
            ds->dspark_conf_mode = dspark_conf_mode;
            int ds_chunk = max_chunk_explicit ? max_chunk : 2048;
            ds->load(model_dir, max_seq, ds_chunk, max_slots);
            if (tp_size > 1 && tp_rank > 0) {
                ds->run_tp_worker();
                return 0;
            }
            ink::Tokenizer tok;
            if (ds_kind == Ds41Kind::Exl3) {
                tok.load(model_dir + "/tokenizer.json");
                tok.configure_deepseek_format();
            } else {
                ds->load_tokenizer(tok);
            }

            if (bench_prefill > 0) {
                std::vector<int32_t> ptoks(bench_prefill);
                for (int i = 0; i < bench_prefill; ++i) ptoks[i] = 1000 + (i % 5000);
                ds->reset_cache();
                if (profile_mode) { ds->reset_profile(); ds->profile_stages = true; }
                auto t0 = std::chrono::steady_clock::now();
                int pos = 0;
                while (pos < bench_prefill) {
                    int n = std::min(ds->max_batch_tokens, bench_prefill - pos);
                    ds->forward_and_greedy(ptoks.data() + pos, n, pos);
                    pos += n;
                }
                auto t1 = std::chrono::steady_clock::now();
                if (profile_mode) { ds->print_profile(); ds->profile_stages = false; }
                double s = std::chrono::duration<double>(t1 - t0).count();
                printf("Prefill %d tokens (chunk=%d): %.3f s -> %.1f tok/s\n",
                       bench_prefill, ds->max_batch_tokens, s, bench_prefill / s);
                return 0;
            }

            if (bench_mode) {
                json::Value req;
                req["reasoning_effort"] = json::Value{json::Value::String, false, 0, "low"};
                req["messages"].type = json::Value::Array;
                json::Value m;
                m["role"] = json::Value{json::Value::String, false, 0, "user"};
                m["content"] = json::Value{json::Value::String, false, 0, bench_prompt};
                req["messages"].arr.push_back(std::move(m));

                std::string rendered = tok.render_chat_for_format(req);
                auto ids = tok.encode(rendered);
                fprintf(stderr, "[bench] Prompt tokens: %zu\n", ids.size());

                ds->reset_cache();
                auto t0 = std::chrono::steady_clock::now();
                int32_t next_tok = ds->forward_and_greedy(ids.data(), (int)ids.size(), 0);
                if (ds->draft_k > 0) ds->commit_dspark_context((int)ids.size(), 0);
                auto t1 = std::chrono::steady_clock::now();
                double prefill_s = std::chrono::duration<double>(t1 - t0).count();

                std::vector<int32_t> gen;
                gen.push_back(next_tok);
                int pos = (int)ids.size();

                int spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
                double total_draft_ms = 0.0, total_verify_ms = 0.0;
                auto td0 = std::chrono::steady_clock::now();
                if (profile_mode) { ds->reset_profile(); ds->profile_stages = true; }

                if (ds->draft_k > 0) {
                    int k = ds->draft_k;
                    int32_t drafts[8];
                    int32_t verify_in[8];
                    int32_t verify_out[8];
                    while ((int)gen.size() < bench_tokens) {
                        if (next_tok == tok.eos_id) break;
                        int cur_k = std::min(k, bench_tokens - (int)gen.size());
                        if (cur_k <= 0) break;

                        auto s0 = std::chrono::steady_clock::now();
                        cur_k = ds->draft_tokens_adaptive(next_tok, pos, cur_k, drafts, 0);
                        auto s1 = std::chrono::steady_clock::now();
                        verify_in[0] = next_tok;
                        for (int j = 0; j < cur_k; ++j) verify_in[j + 1] = drafts[j];

                        ds->forward_verify_greedy(verify_in, cur_k + 1, pos, verify_out);
                        auto s2 = std::chrono::steady_clock::now();
                        total_draft_ms += std::chrono::duration<double, std::milli>(s1 - s0).count();
                        total_verify_ms += std::chrono::duration<double, std::milli>(s2 - s1).count();

                        int acc = 0;
                        for (int j = 0; j < cur_k; ++j) {
                            if (verify_out[j] == drafts[j]) ++acc;
                            else break;
                        }
                        int emitted = acc + 1;
                        if (emitted < cur_k + 1) ds->rollback_conv_states(emitted);
                        ds->commit_dspark_context(emitted, pos);

                        spec_steps += 1;
                        spec_drafted += cur_k;
                        spec_accepted += acc;
                        ds->record_dspark_feedback(nullptr, cur_k, acc, 0);

                        bool hit_eos = false;
                        for (int j = 0; j < acc; ++j) {
                            gen.push_back(drafts[j]);
                            if (drafts[j] == tok.eos_id) { hit_eos = true; break; }
                        }
                        if (!hit_eos && (int)gen.size() < bench_tokens) {
                            next_tok = verify_out[acc];
                            gen.push_back(next_tok);
                            if (next_tok == tok.eos_id) hit_eos = true;
                        }
                        pos += emitted;
                        if (hit_eos) break;
                    }
                } else {
                    for (int step = 1; step < bench_tokens; ++step) {
                        if (next_tok == tok.eos_id) break;
                        next_tok = ds->forward_and_greedy(&next_tok, 1, pos++);
                        gen.push_back(next_tok);
                    }
                }
                auto td1 = std::chrono::steady_clock::now();
                if (profile_mode) { ds->print_profile(); ds->profile_stages = false; }
                double dec_s = std::chrono::duration<double>(td1 - td0).count();
                int dec_n = (int)gen.size() - 1;

                printf("=== OUTPUT (%zu tokens) ===\n%s\n", gen.size(), tok.decode(gen, false).c_str());
                printf("=== METRICS ===\n");
                printf("Prefill: %zu tokens in %.3f s (%.1f tok/s)\n", ids.size(), prefill_s, ids.size() / prefill_s);
                if (dec_n > 0) {
                    printf("Decode : %d tokens in %.3f s (%.2f tok/s, %.2f ms/tok)\n",
                           dec_n, dec_s, dec_n / dec_s, (dec_s * 1000.0) / dec_n);
                }
                if (spec_steps > 0) {
                    printf("DSpark : k=%d, steps=%d, accept=%d/%d (%.1f%%), mean_a=%.2f tok/step, step_ms=%.2f (draft=%.2f + verify=%.2f)\n",
                           ds->draft_k, spec_steps, spec_accepted, spec_drafted,
                           100.0 * spec_accepted / std::max(1, spec_drafted),
                           (double)(spec_accepted + spec_steps) / spec_steps,
                           (dec_s * 1000.0) / spec_steps,
                           total_draft_ms / spec_steps, total_verify_ms / spec_steps);
                }
                return 0;
            }

            ink::DeepSeekSsdSlotCache ds_ssd_cache;
            if (!ssd_cache_dir.empty() && ds->supports_slot_state_spill()) {
                ds_ssd_cache.init(ssd_cache_dir, ds->slot_state_fingerprint(), ssd_cache_gb);
                if (ds_ssd_cache.enabled()) {
                    fprintf(stderr, "[warpgrid-ssd] DeepSeek slot spill cache enabled: dir=%s quota=%.1f GiB fingerprint=%016llx entries=%zu\n",
                            ssd_cache_dir.c_str(), ssd_cache_gb,
                            (unsigned long long)ds_ssd_cache.model_fingerprint(),
                            ds_ssd_cache.entry_count());
                }
            }
            const float ds_default_temp = default_temp_explicit ? default_temp : 1.0f;
            ink::DeepSeekOpenAIServer server(*ds, tok, served_name, port, otlp_endpoint, api_key,
                                             dashboard, dashboard_cors_origin,
                                             ds_ssd_cache.enabled() ? &ds_ssd_cache : nullptr,
                                             ds_default_temp);
            server.set_bind_host(bind_host);
            ink::SignalShutdownGuard sig_guard(server);
            server.run();
            return 0;
        }
#endif
        if (ink::Qwen4Config::is_qwen4_model_dir(model_dir)) {
            if (served_name == "Inkling-2-Mini") served_name = "Qwen4-35B-A3B";
            ink::Tokenizer tok;
            std::string tok_path = model_dir + "/tokenizer.json";
            if (!std::filesystem::exists(tok_path) && std::filesystem::exists(model_dir + "/tokenizer-compat/tokenizer.json")) {
                tok_path = model_dir + "/tokenizer-compat/tokenizer.json";
            }
            tok.load(tok_path);
            tok.select_qwen4_chat_template();
            if (tok.chat_template == ink::Tokenizer::ChatTemplate::ChatML) {
                fprintf(stderr, "[warpgrid] tokenizer lacks Qwen4 control tokens; using ChatML template\n");
            }

            ink::Qwen4Model qmodel;
            qmodel.use_cuda_graph = !no_graph;
#if !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
            qmodel.user_no_graph = no_graph;
            qmodel.fast_fp8 = dense_nvfp4;
            qmodel.head_nvfp4 = head_nvfp4;
            qmodel.head_screen = head_screen;
            qmodel.head_screen_offload = head_screen_offload;
            qmodel.head_screen_bits = head_screen_bits;
            qmodel.hybrid_cpu_miss = hybrid_cpu_miss;
            qmodel.draft_nvfp4 = draft_nvfp4;
            qmodel.disable_vision = disable_vision;
            qmodel.low_mem = low_mem;
            qmodel.hybrid_moe = hybrid_moe;
            qmodel.no_hybrid_moe = no_hybrid_moe;
            qmodel.max_slots_explicit = max_slots_explicit;
            qmodel.max_chunk_explicit = max_chunk_explicit;
            qmodel.vram_budget_gb = vram_budget_gb;
            qmodel.ram_budget_gb = ram_budget_gb;
            qmodel.hicache_ram_gb = hicache_ram_gb;
            qmodel.ssd_cache_dir = ssd_cache_dir;
            qmodel.ssd_cache_gb = ssd_cache_gb;
            qmodel.cpu_threads = cpu_threads;
            if (tc_dtype_str == "bf16") {
                qmodel.tc_dtype = ink::Qwen4Model::TcDtype::BF16;
            } else if (tc_dtype_str == "fp16") {
                qmodel.tc_dtype = ink::Qwen4Model::TcDtype::FP16;
            } else if (tc_dtype_str == "tf32") {
                qmodel.tc_dtype = ink::Qwen4Model::TcDtype::TF32;
            } else if (tc_dtype_str == "off") {
                qmodel.tc_dtype = ink::Qwen4Model::TcDtype::OFF;
            } else {
                fprintf(stderr, "Error: invalid --tc-dtype '%s' (expected: bf16, fp16, tf32, or off)\n", tc_dtype_str.c_str());
                return 1;
            }
            if (kv_dtype_str == "fp8") {
                qmodel.kv_dtype = ink::Qwen4Model::KvDtype::FP8;
            } else {
                qmodel.kv_dtype = ink::Qwen4Model::KvDtype::BF16;
            }
            if (moe_tc_dtype_str == "fp16") {
                qmodel.moe_tc_dtype = ink::Qwen4MoeTierPool::MoeTcDtype::FP16;
            } else if (moe_tc_dtype_str == "bf16") {
                qmodel.moe_tc_dtype = ink::Qwen4MoeTierPool::MoeTcDtype::BF16;
            } else if (moe_tc_dtype_str == "off") {
                qmodel.moe_tc_dtype = ink::Qwen4MoeTierPool::MoeTcDtype::OFF;
            } else {
                fprintf(stderr, "Error: invalid --moe-tc-dtype '%s' (expected: fp16, bf16, or off)\n", moe_tc_dtype_str.c_str());
                return 1;
            }
            qmodel.moe_tc_thresh = moe_tc_thresh;
            qmodel.spec_ngram = spec_ngram;
            int q4_chunk = max_chunk_explicit ? max_chunk : 4096;
#elif defined(WARPGRID_METAL)
            if (kv_dtype_str == "fp8") {
                fprintf(stderr, "[warpgrid] warn: --kv-dtype fp8 is currently supported on Qwen4 CUDA only; using bf16\n");
            }
            qmodel.fast_fp8 = head_nvfp4 || dense_nvfp4;
            int q4_chunk = max_chunk_explicit ? max_chunk : 2048;
            qmodel.prefill_topk = std::max(0, prefill_topk);
            qmodel.prefill_exact_tail = std::max(0, prefill_exact_tail);
            qmodel.low_mem = low_mem;
            qmodel.disable_vision = disable_vision;
            qmodel.hybrid_moe = hybrid_moe;
            qmodel.no_hybrid_moe = no_hybrid_moe;
            qmodel.vram_budget_gb = vram_budget_gb;
            qmodel.hicache_ram_gb = hicache_ram_gb;
            qmodel.ssd_cache_dir = ssd_cache_dir;
            qmodel.ssd_cache_gb = ssd_cache_gb;
            qmodel.spec_ngram = spec_ngram;
            qmodel.set_think_tokens(tok.thinking_id, tok.thinking_end_id);
#else
            if (kv_dtype_str == "fp8") {
                qmodel.kv_dtype = ink::Qwen4Model::KvDtype::FP8;
            } else {
                qmodel.kv_dtype = ink::Qwen4Model::KvDtype::BF16;
            }
            qmodel.spec_ngram = spec_ngram;
            qmodel.fast_fp8 = head_nvfp4 || dense_nvfp4;
            qmodel.vram_budget_gb = vram_budget_gb;
            qmodel.ram_budget_gb = ram_budget_gb;
            qmodel.hicache_ram_gb = hicache_ram_gb;
            qmodel.ssd_cache_dir = ssd_cache_dir;
            qmodel.ssd_cache_gb = ssd_cache_gb;
            int q4_chunk = max_chunk_explicit ? max_chunk : 2048;
#endif
            if (const char* w = ink::qwen4_spec_ngram_warning(spec_ngram, ink::kQwen4SpecNgramBuildBackend)) fputs(w, stderr);
            qmodel.dflash2_dir = dflash2_dir;
            qmodel.loop_sidecar_path = loop_sidecar_path;
            qmodel.loop_mode = loop_mode;
            qmodel.draft_k = draft_k;
            qmodel.tp_size = tp_size;
            qmodel.tp_rank = tp_rank;
            qmodel.tp_master = tp_master;
#if defined(WARPGRID_ROCM)
            // VRAM-fit clamp for the default context size only: an explicit
            // --max-seq-len is never silently reduced (actionable error instead).
            if (!max_seq_explicit) {
                int fit = q4_vram_fit_max_seq(model_dir, max_seq, max_slots, q4_chunk, vram_budget_gb, hicache_ram_gb);
                if (fit > 0 && fit < max_seq) {
                    fprintf(stderr,
                            "[warpgrid] default --max-seq-len %d does not fit available VRAM; "
                            "clamped to %d (pass --max-seq-len explicitly to override)\n",
                            max_seq, fit);
                    max_seq = fit;
                }
            }
            if (bench_prefill > max_seq && !prefill_scout.enabled()) {
                fprintf(stderr, "Error: --bench-prefill %d exceeds --max-seq-len %d\n", bench_prefill, max_seq);
                return 1;
            }
#endif
            qmodel.load(model_dir, max_seq, q4_chunk, max_slots);

            if (tp_size > 1 && tp_rank > 0) {
                qmodel.run_tp_worker_loop();
                return 0;
            }

            if (!dump_imatrix_path.empty()) {
#if !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
                std::string ctext = bench_prompt;
                if (!calib_file.empty()) {
                    std::ifstream cf(calib_file);
                    if (!cf) throw std::runtime_error("Cannot open --calib-file: " + calib_file);
                    ctext.assign((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
                }
                auto cids = tok.encode(ctext);
                int max_t = std::min((int)cids.size(), qmodel.max_seq_len);
                if (max_t <= 0) {
                    throw std::runtime_error("--dump-imatrix calibration text encoded to 0 tokens");
                }
                fprintf(stderr, "[warpgrid-qwen4] SPEC-22 GPU imatrix calibration on %d tokens...\n", max_t);
                qmodel.reset_cache();
                qmodel.enable_imatrix_capture(true);
                auto t_im0 = std::chrono::steady_clock::now();
                int pos = 0;
                while (pos < max_t) {
                    int n = std::min(qmodel.max_batch_tokens, max_t - pos);
                    (void)qmodel.forward_and_greedy(cids.data() + pos, n, pos);
                    pos += n;
                }
                qmodel.enable_imatrix_capture(false);
                qmodel.save_imatrix(dump_imatrix_path);
                double im_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_im0).count();
                fprintf(stderr, "[warpgrid-qwen4] SPEC-22 imatrix capture completed in %.2f s (%.1f tok/s)\n",
                        im_s, max_t / std::max(1e-6, im_s));
                qmodel.shutdown_tp_workers();
                return 0;
#else
                throw std::runtime_error("--dump-imatrix for Qwen4 is currently supported on CUDA only");
#endif
            }

            if (bench_prefill > 0) {
                std::vector<int32_t> ptoks(bench_prefill);
                for (int i = 0; i < bench_prefill; ++i) ptoks[i] = 1000 + (i % 5000);
                int orig_bench_prefill = bench_prefill;
                if (prefill_scout.enabled()) {
                    auto sr = prefill_scout.prune(ptoks);
                    if (sr.applied) {
                        ptoks = std::move(sr.pruned_tokens);
                    }
                }
                int eff_prefill = (int)ptoks.size();
                qmodel.reset_cache();
                if (profile_mode) { qmodel.reset_profile(); qmodel.profile_stages = true; }
                auto t0 = std::chrono::steady_clock::now();
                const int step_chunk = effective_prefill_chunk(qmodel);
                int pos = 0;
                int32_t prefill_argmax = -1;
                while (pos < eff_prefill) {
                    int n = std::min(step_chunk, eff_prefill - pos);
#if defined(WARPGRID_METAL)
                    qmodel.set_prefill_tail_remaining(eff_prefill - (pos + n));
                    qmodel.set_next_forward_is_prefill(true);
#endif
                    prefill_argmax = qmodel.forward_and_greedy(ptoks.data() + pos, n, pos);
                    pos += n;
#if defined(WARPGRID_ROCM)
                    if (eff_prefill >= 32768 && (pos == eff_prefill || pos % 16384 == 0)) {
                        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        fprintf(stderr, "[prefill] %d/%d  %.2f s  %.1f tok/s  argmax=%d\n",
                                pos, eff_prefill, elapsed, pos / elapsed, prefill_argmax);
                    }
#endif
                }
                printf("[prefill-argmax] %d\n", prefill_argmax); // deterministic bit-exact signature
                auto t1 = std::chrono::steady_clock::now();
                if (profile_mode) { qmodel.print_profile(); qmodel.profile_stages = false; }
                double s = std::chrono::duration<double>(t1 - t0).count();
                if (eff_prefill != orig_bench_prefill) {
                    printf("Prefill %d -> %d tokens (scout=%.2fx, chunk=%d): %.3f s -> %.1f eff tok/s (%.1f raw tok/s)\n",
                           orig_bench_prefill, eff_prefill, (double)orig_bench_prefill / (double)eff_prefill,
                           step_chunk, s, orig_bench_prefill / s, eff_prefill / s);
                } else {
                    printf("Prefill %d tokens (chunk=%d): %.3f s -> %.1f tok/s\n",
                           bench_prefill, step_chunk, s, bench_prefill / s);
                }
                if (bench_mode && bench_tokens > 0 && pos < qmodel.max_seq_len) {
                    if (profile_mode) { qmodel.reset_profile(); qmodel.profile_stages = true; }
                    auto td0 = std::chrono::steady_clock::now();
                    int dec_done = 0;
                    int max_dec = std::min(bench_tokens, qmodel.max_seq_len - pos);
                    int32_t next_tok = prefill_argmax >= 0 ? prefill_argmax : 0;
                    for (int step = 0; step < max_dec; ++step) {
                        next_tok = qmodel.forward_and_greedy(&next_tok, 1, pos++);
                        ++dec_done;
                    }
                    auto td1 = std::chrono::steady_clock::now();
                    if (profile_mode) { qmodel.print_profile(); qmodel.profile_stages = false; }
                    double ds = std::chrono::duration<double>(td1 - td0).count();
                    printf("Decode %d tokens: %.3f s -> %.2f tok/s (%.2f ms/tok)\n",
                           dec_done, ds, dec_done / ds, (ds * 1000.0) / dec_done);
                }
                qmodel.print_loop_stats();
                qmodel.shutdown_tp_workers();
                return 0;
            }

            if (canary_mode) {
                // Deterministic reference runs on fixed IDs: compares greedy
                // continuation, whole vs chunked prefill, cold vs warm expert
                // cache, and first-token logits stability across repeated runs.
                json::Value req;
                req["reasoning_effort"] = json::Value{json::Value::String, false, 0, "low"};
                req["messages"].type = json::Value::Array;
                json::Value m;
                m["role"] = json::Value{json::Value::String, false, 0, "user"};
                m["content"] = json::Value{json::Value::String, false, 0, bench_prompt};
                req["messages"].arr.push_back(std::move(m));
                auto ids = tok.encode_chat(req);
                const int L = (int)ids.size();
                if (L <= 0) { fprintf(stderr, "[canary] FAIL: empty prompt ids\n"); return 1; }
                int fails = 0;
                auto check_eq = [&](const char* name, const std::vector<int32_t>& got,
                                    const std::vector<int32_t>& ref) {
                    if (got == ref) { printf("PASS canary %s\n", name); }
                    else {
                        fprintf(stderr, "FAIL canary %s: got size=%zu ref size=%zu\n", name, got.size(), ref.size());
                        for (size_t i = 0; i < std::min(got.size(), ref.size()); ++i) {
                            if (got[i] != ref[i]) { fprintf(stderr, "  first diff at %zu: got=%d ref=%d\n", i, got[i], ref[i]); break; }
                        }
                        ++fails;
                    }
                };
                auto gen_greedy = [&](const std::vector<int32_t>& in, int chunk, int ntok,
                                      std::vector<int32_t>& out) {
                    qmodel.reset_cache();
                    out.clear();
                    int pos = 0;
                    int32_t next_tok = 0;
                    while (pos < (int)in.size()) {
                        int n = std::min(chunk, (int)in.size() - pos);
                        next_tok = qmodel.forward_and_greedy(in.data() + pos, n, pos, 0);
                        pos += n;
                    }
                    out.push_back(next_tok);
                    int guard = 0;
                    while ((int)out.size() < ntok + 1 && guard++ < ntok) {
                        next_tok = qmodel.forward_and_greedy(&next_tok, 1, pos++, 0);
                        if (tok.is_stop_token(next_tok)) break;
                        out.push_back(next_tok);
                    }
                };

                std::vector<int32_t> ref_ids, chunked_ids, warm_ids;
                gen_greedy(ids, qmodel.max_batch_tokens, 32, ref_ids);
                gen_greedy(ids, 8, 32, chunked_ids);
                check_eq("prefill_whole_vs_chunked8", chunked_ids, ref_ids);

                gen_greedy(ids, qmodel.max_batch_tokens, 32, warm_ids);
                check_eq("greedy_determinism", warm_ids, ref_ids);

                {
                    qmodel.reset_cache();
                    std::vector<int32_t> out;
                    int pos = 0;
                    int32_t next_tok = qmodel.forward_and_greedy(ids.data(), (int)ids.size(), pos, 0);
                    pos += (int)ids.size();
                    out.push_back(next_tok);
                    int guard = 0;
                    while ((int)out.size() < 33 && guard++ < 32) {
                        next_tok = qmodel.forward_and_greedy(&next_tok, 1, pos++, 0);
                        if (tok.is_stop_token(next_tok)) break;
                        out.push_back(next_tok);
                    }
                    check_eq("cold_vs_warm_expert_cache", out, ref_ids);
                }

                {
                    std::vector<float> a_logits, b_logits;
                    qmodel.reset_cache();
                    qmodel.forward_logits(ids.data(), L, 0, a_logits, 0);
                    qmodel.reset_cache();
                    qmodel.forward_logits(ids.data(), L, 0, b_logits, 0);
                    int amax_a = 0, amax_b = 0;
                    float best_a = -1e30f, best_b = -1e30f;
                    for (size_t i = 0; i < a_logits.size(); ++i) {
                        if (a_logits[i] > best_a) { best_a = a_logits[i]; amax_a = (int)i; }
                        if (b_logits[i] > best_b) { best_b = b_logits[i]; amax_b = (int)i; }
                    }
                    double max_abs = 0.0, sum_abs = 0.0;
                    for (size_t i = 0; i < a_logits.size(); ++i) {
                        double d = std::fabs((double)a_logits[i] - b_logits[i]);
                        if (d > max_abs) max_abs = d;
                        sum_abs += d;
                    }
                    double mean_abs = sum_abs / (double)a_logits.size();
                    bool ok = (amax_a == amax_b) && mean_abs < 1e-3 && max_abs < 0.5;
                    if (ok) printf("PASS canary logits_stability (argmax=%d, mean=%.2e, max=%.2e)\n", amax_a, mean_abs, max_abs);
                    else {
                        fprintf(stderr, "FAIL canary logits_stability: argmax %d vs %d, mean=%.3e max=%.3e\n",
                                amax_a, amax_b, mean_abs, max_abs);
                        ++fails;
                    }
                }

                printf("=== CANARY %s (%d fails) ===\n", fails ? "FAIL" : "PASS", fails);
                qmodel.shutdown_tp_workers();
                return fails ? 1 : 0;
            }

            if (session_mode) {
                const char* sp = std::getenv("WARPGRID_Q4_SESSION_PROMPTS");
                const int nsess = sp ? std::atoi(sp) : 4;
                const char* st = std::getenv("WARPGRID_Q4_SESSION_TOKS");
                const int target_toks = st ? std::atoi(st) : 0;
                for (int s = 0; s < nsess; ++s) {
                    std::string prompt = (s % 2 == 0)
                        ? bench_prompt
                        : std::string("Explain in two sentences why the sky appears blue during the day, and what causes sunsets to be red.");
                    if (target_toks > 0) {
                        static const char* filler =
                            "The quarterly report describes revenue growth across regions, operational costs, "
                            "and the engineering roadmap for the next fiscal year. Market conditions remained "
                            "volatile but demand for the product exceeded expectations in all segments. "
                            "The team completed the migration to the new storage layer and reduced latency "
                            "by a significant margin. Customer satisfaction scores improved after the update. "
                            "Security audits passed without critical findings. The infrastructure scaled "
                            "horizontally to handle the increased load during peak traffic hours. "
                            "Documentation was refreshed and the on-call rotation was simplified. ";
                        std::string doc;
                        doc.reserve((size_t)target_toks * 5);
                        while ((int)doc.size() / 4 < target_toks) doc += filler;
                        prompt = doc;
                    }
                    json::Value req;
                    req["reasoning_effort"] = json::Value{json::Value::String, false, 0, "low"};
                    req["messages"].type = json::Value::Array;
                    json::Value m;
                    m["role"] = json::Value{json::Value::String, false, 0, "user"};
                    m["content"] = json::Value{json::Value::String, false, 0, prompt};
                    req["messages"].arr.push_back(std::move(m));
                    auto ids = tok.encode_chat(req);
                    qmodel.reset_cache();
                    auto t0 = std::chrono::steady_clock::now();
                    int32_t next_tok = 0;
                    {
                        int pos = 0;
                        const int chunk = std::max(1, effective_prefill_chunk(qmodel));
                        while (pos < (int)ids.size()) {
                            int n = std::min(chunk, (int)ids.size() - pos);
                            next_tok = qmodel.forward_and_greedy(ids.data() + pos, n, pos, 0);
                            pos += n;
                        }
                    }
                    auto t1 = std::chrono::steady_clock::now();
                    double prefill_s = std::chrono::duration<double>(t1 - t0).count();
                    std::vector<int32_t> gen{next_tok};
                    int pos = (int)ids.size();
                    auto td0 = std::chrono::steady_clock::now();
                    int guard = 0;
                    while ((int)gen.size() < 64 && guard++ < 64) {
                        if (tok.is_stop_token(next_tok)) break;
                        next_tok = qmodel.forward_and_greedy(&next_tok, 1, pos++, 0);
                        gen.push_back(next_tok);
                    }
                    auto td1 = std::chrono::steady_clock::now();
                    double dec_s = std::chrono::duration<double>(td1 - td0).count();
                    printf("SESSION req=%d prompt_toks=%zu prefill=%.3fs (%.1f tok/s) decode=%d/%.3fs (%.1f tok/s)\n",
                           s, ids.size(), prefill_s, ids.size() / std::max(1e-9, prefill_s),
                           (int)gen.size() - 1, dec_s, ((int)gen.size() - 1) / std::max(1e-9, dec_s));
                }
                qmodel.shutdown_tp_workers();
                return 0;
            }

            if (bench_mode) {
                json::Value req;
                req["reasoning_effort"] = json::Value{json::Value::String, false, 0, "low"};
                req["messages"].type = json::Value::Array;
                json::Value m;
                m["role"] = json::Value{json::Value::String, false, 0, "user"};
                m["content"] = json::Value{json::Value::String, false, 0, bench_prompt};
                req["messages"].arr.push_back(std::move(m));

                auto ids = tok.encode_chat(req);
                fprintf(stderr, "[bench-qwen4] Prompt tokens: %zu\n", ids.size());

                qmodel.reset_cache();
                auto t0 = std::chrono::steady_clock::now();
                int32_t next_tok = qmodel.forward_and_greedy(ids.data(), (int)ids.size(), 0);
                if (qmodel.draft_k > 0) qmodel.commit_dspark_context((int)ids.size(), 0);
                auto t1 = std::chrono::steady_clock::now();
                double prefill_s = std::chrono::duration<double>(t1 - t0).count();

                std::vector<int32_t> gen;
                gen.push_back(next_tok);
                int pos = (int)ids.size();

                int spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
#if defined(WARPGRID_METAL)
                int ngram_plain_steps = 0;
#endif
                double total_draft_ms = 0.0, total_verify_ms = 0.0;
                auto td0 = std::chrono::steady_clock::now();
                if (profile_mode) { qmodel.reset_profile(); qmodel.profile_stages = true; }
#if !defined(WARPGRID_METAL)
                if ((qmodel.df2.loaded || qmodel.spec_ngram) && qmodel.draft_k > 0) {
                    const bool is_ngram_only = !qmodel.df2.loaded;
#else
                if (qmodel.df2.loaded && qmodel.draft_k > 0) {
                    const bool is_ngram_only = false;
                    (void)is_ngram_only;
#endif
                    int k = std::min(qmodel.draft_k, 7);
                    int32_t drafts[8], verify_in[8], verify_out[8];
                    while ((int)gen.size() < bench_tokens) {
                        if (tok.is_stop_token(next_tok)) break;
                        int cur_k = std::min(k, bench_tokens - (int)gen.size());
                        if (cur_k <= 0) break;
                        auto s0 = std::chrono::steady_clock::now();
                        int n_draft = cur_k;
#if !defined(WARPGRID_METAL)
                        if (is_ngram_only) {
                            n_draft = qmodel.try_draft_tokens(next_tok, pos, cur_k, drafts, 0);
                        } else
#endif
                        {
                            qmodel.draft_tokens(next_tok, pos, cur_k, drafts, 0);
                        }
                        auto s1 = std::chrono::steady_clock::now();
                        total_draft_ms += std::chrono::duration<double, std::milli>(s1 - s0).count();
                        if (n_draft <= 0) {
                            next_tok = qmodel.forward_and_greedy(&next_tok, 1, pos++, 0);
                            qmodel.commit_dspark_context(1, pos - 1, 0);
                            gen.push_back(next_tok);
                            if (tok.is_stop_token(next_tok)) break;
                            continue;
                        }
                        verify_in[0] = next_tok;
                        for (int j = 0; j < n_draft; ++j) verify_in[j + 1] = drafts[j];
                        qmodel.forward_verify_greedy(verify_in, n_draft + 1, pos, verify_out, 0);
                        auto s2 = std::chrono::steady_clock::now();
                        total_verify_ms += std::chrono::duration<double, std::milli>(s2 - s1).count();
                        int acc = 0;
                        for (int j = 0; j < n_draft; ++j) {
                            if (verify_out[j] == drafts[j]) ++acc;
                            else break;
                        }
                        int emitted = acc + 1;
                        if (emitted < n_draft + 1) qmodel.rollback_conv_states(emitted, 0);
                        qmodel.commit_dspark_context(emitted, pos, 0);
                        spec_steps += 1; spec_drafted += n_draft; spec_accepted += acc;
                        bool hit_eos = false;
                        for (int j = 0; j < acc; ++j) {
                            gen.push_back(drafts[j]);
                            if (tok.is_stop_token(drafts[j])) { hit_eos = true; break; }
                        }
                        if (!hit_eos && (int)gen.size() < bench_tokens) {
                            next_tok = verify_out[acc];
                            gen.push_back(next_tok);
                            if (tok.is_stop_token(next_tok)) hit_eos = true;
                        }
                        pos += emitted;
                        if (hit_eos) break;
                    }
#if defined(WARPGRID_METAL)
                } else if (qmodel.ngram_drafter_active() && qmodel.draft_k > 0) {
                    int32_t drafts[8], verify_in[8], verify_out[8];
                    while ((int)gen.size() < bench_tokens && pos < qmodel.max_seq_len) {
                        if (tok.is_stop_token(next_tok)) break;
                        int cur_k = std::min({qmodel.draft_k, bench_tokens - (int)gen.size(), qmodel.max_seq_len - pos - 1});
                        int n_draft = cur_k > 0 ? qmodel.try_draft_tokens(next_tok, pos, cur_k, drafts, 0) : 0;
                        if (n_draft <= 0) {
                            next_tok = qmodel.forward_and_greedy(&next_tok, 1, pos++);
                            gen.push_back(next_tok);
                            ngram_plain_steps += 1;
                            continue;
                        }
                        verify_in[0] = next_tok;
                        for (int j = 0; j < n_draft; ++j) verify_in[j + 1] = drafts[j];
                        qmodel.forward_verify_greedy(verify_in, n_draft + 1, pos, verify_out, 0);
                        int acc = 0;
                        for (int j = 0; j < n_draft; ++j) {
                            if (verify_out[j] == drafts[j]) ++acc;
                            else break;
                        }
                        int emitted = acc + 1;
                        if (emitted < n_draft + 1) qmodel.rollback_conv_states(emitted, 0);
                        qmodel.commit_dspark_context(emitted, pos, 0);
                        spec_steps += 1; spec_drafted += n_draft; spec_accepted += acc;
                        bool hit_eos = false;
                        for (int j = 0; j < acc; ++j) {
                            gen.push_back(drafts[j]);
                            if (tok.is_stop_token(drafts[j])) { hit_eos = true; break; }
                        }
                        if (!hit_eos && (int)gen.size() < bench_tokens) {
                            next_tok = verify_out[acc];
                            gen.push_back(next_tok);
                            if (tok.is_stop_token(next_tok)) hit_eos = true;
                        }
                        pos += emitted;
                        if (hit_eos) break;
                    }
#endif
                } else {
                    for (int step = 1; step < bench_tokens; ++step) {
                        if (tok.is_stop_token(next_tok)) break;
                        next_tok = qmodel.forward_and_greedy(&next_tok, 1, pos++);
                        gen.push_back(next_tok);
                    }
                }
                auto td1 = std::chrono::steady_clock::now();
                if (profile_mode) { qmodel.print_profile(); qmodel.profile_stages = false; }
                double dec_s = std::chrono::duration<double>(td1 - td0).count();
                int dec_n = (int)gen.size() - 1;

                printf("=== OUTPUT (%zu tokens) ===\n%s\n", gen.size(), tok.decode(gen, false).c_str());
                printf("=== METRICS ===\n");
                printf("Prefill: %zu tokens in %.3f s (%.1f tok/s)\n", ids.size(), prefill_s, ids.size() / prefill_s);
                if (dec_n > 0) {
                    printf("Decode : %d tokens in %.3f s (%.2f tok/s, %.2f ms/tok)\n",
                           dec_n, dec_s, dec_n / dec_s, (dec_s * 1000.0) / dec_n);
                }
#if defined(WARPGRID_METAL)
                if (qmodel.ngram_drafter_active() && (spec_steps > 0 || ngram_plain_steps > 0)) {
                    const int steps = spec_steps + ngram_plain_steps;
                    printf("Spec   : ngram-pld k=%d, steps=%d (verify=%d, plain=%d), accept=%d/%d (%.1f%%), mean_a=%.2f tok/step\n",
                           qmodel.draft_k, steps, spec_steps, ngram_plain_steps, spec_accepted, spec_drafted,
                           100.0 * spec_accepted / std::max(1, spec_drafted),
                           (double)(spec_accepted + steps) / std::max(1, steps));
                } else
#endif
                if (spec_steps > 0) {
                    printf("%s: k=%d, steps=%d, accept=%d/%d (%.1f%%), mean_a=%.2f tok/step, step_ms=%.2f (draft=%.2f + verify=%.2f)\n",
                           qmodel.df2.loaded ? "DFlash2" : "NgramSpec",
                           qmodel.draft_k, spec_steps, spec_accepted, spec_drafted,
                           100.0 * spec_accepted / std::max(1, spec_drafted),
                           (double)(spec_accepted + spec_steps) / spec_steps,
                           (dec_s * 1000.0) / spec_steps,
                           total_draft_ms / spec_steps, total_verify_ms / spec_steps);
                }
#if !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
                qmodel.print_ngram_stats();
#endif
                qmodel.print_loop_stats();
                qmodel.shutdown_tp_workers();
                return 0;
            }

            // Official Qwen4-35B-A3B thinking-mode / agentic reference sampling defaults
            // (temp=1.0, top_p=0.95, top_k=20, min_p=0.0, DRY=0.0) unless overridden on the CLI.
            if (!default_temp_explicit) default_temp = 1.0f;
            if (!default_top_p_explicit) default_top_p = 0.95f;
            if (!default_top_k_explicit) default_top_k = 20;

            {
                ink::OpenAIServer<ink::Qwen4Model> server(
                    qmodel, tok, served_name, port, otlp_endpoint, api_key,
                    default_temp, default_top_p, verbose, loop_stop, default_thinking_budget,
                    default_min_p, default_dry_multiplier, default_dry_base,
                    default_dry_allowed_length, default_dry_penalty_last_n, dashboard,
                    dashboard_cors_origin, loop_action, loop_nudge, loop_tool_threshold,
                    default_top_k, default_reserve_answer_tokens);
                server.set_bind_host(bind_host);
                server.set_prefill_scout(scout_cfg);
                ink::SignalShutdownGuard sig_guard(server);
                server.run();
            }
            qmodel.shutdown_tp_workers();
            return 0;
        }
#if !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
        if (ink::ErgoConfig::is_ergo_model_dir(model_dir)) {
            if (served_name == "Inkling-2-Mini") served_name = "Amazon-Ergo";
            ink::Tokenizer tok;
            std::string tok_path = model_dir + "/tokenizer.json";
            tok.load(tok_path);
            tok.set_chat_template(ink::Tokenizer::ChatTemplate::Ergo);

            ink::ErgoModel emodel;
            emodel.tp_size = tp_size;
            emodel.tp_rank = tp_rank;
            emodel.tp_master = tp_master;
            emodel.router_top_p = router_top_p;
            emodel.router_min_k = router_min_k;
            emodel.hicache_ram_gb = hicache_ram_gb;
            emodel.ssd_cache_dir = ssd_cache_dir;
            emodel.ssd_cache_gb = ssd_cache_gb;
            if (!dflash2_dir.empty()) {
                emodel.dflash2_dir = dflash2_dir;
            } else if (!dspark_path.empty()) {
                emodel.dflash2_dir = dspark_path;
            } else if (const char* ev = std::getenv("WARPGRID_ERGO_DSPARK_DIR"); ev && ev[0] != '\0') {
                emodel.dflash2_dir = ev;
            }
            if (vram_budget_gb > 0.0) {
                emodel.vram_expert_budget_bytes = (size_t)(vram_budget_gb * 1024.0 * 1024.0 * 1024.0);
            }
            int ergo_chunk = max_chunk_explicit ? max_chunk : 4096;
            emodel.load(model_dir, max_seq, ergo_chunk, max_slots);
            if (tp_size > 1 && tp_rank > 0) {
                emodel.run_tp_worker_loop();
                return 0;
            }

            if (!default_temp_explicit) default_temp = 1.0f;
            if (!default_top_p_explicit) default_top_p = 0.99f;

            ink::OpenAIServer<ink::ErgoModel> server(
                emodel, tok, served_name, port, otlp_endpoint, api_key,
                default_temp, default_top_p, verbose, loop_stop, default_thinking_budget,
                default_min_p, default_dry_multiplier, default_dry_base,
                default_dry_allowed_length, default_dry_penalty_last_n, dashboard,
                dashboard_cors_origin, loop_action, loop_nudge, loop_tool_threshold,
                default_top_k, default_reserve_answer_tokens);
            server.set_bind_host(bind_host);
            server.set_prefill_scout(scout_cfg);
            ink::SignalShutdownGuard sig_guard(server);
            server.run();
            return 0;
        }
#endif
#if !defined(WARPGRID_ROCM)
        if (ink::NemoChonkConfig::is_nemochonk_model_dir(model_dir)) {
            if (served_name == "Inkling-2-Mini") served_name = "NemoChonk";
            ink::Tokenizer tok;
            std::string tok_path = model_dir + "/tekken.json";
            tok.load_tekken(tok_path);
            tok.set_chat_template(ink::Tokenizer::ChatTemplate::Mistral5);

            ink::NemoChonkModel nmodel;
            nmodel.tp_size = tp_size;
            nmodel.tp_rank = tp_rank;
            nmodel.tp_master = tp_master;
            nmodel.cold_moe_pct = ds_cold_moe.cold_pct;
            nmodel.moe_nvme_dir = ds_cold_moe.nvme_dir;
#if !defined(WARPGRID_ROCM)
            nmodel.rank_cache_dir = rank_cache_dir;
#endif
            nmodel.draft_k = draft_k;
            nmodel.fast_fp8 = dense_nvfp4 || head_nvfp4;
            nmodel.spec_ngram = spec_ngram;
            nmodel.use_cuda_graph = !no_graph;
#if defined(WARPGRID_METAL)
            int nc_chunk = max_chunk_explicit ? max_chunk : 1024;
#elif defined(WARPGRID_ROCM)
            int nc_chunk = max_chunk_explicit ? max_chunk : 2048;
#else
            int nc_chunk = max_chunk_explicit ? max_chunk : 512;
#endif
            int nc_slots = (bench_mode && !max_slots_explicit) ? 1 : max_slots;
            nmodel.load(model_dir, max_seq, nc_chunk, nc_slots);
            if (tp_size > 1 && tp_rank > 0) {
                nmodel.run_tp_worker_loop();
                return 0;
            }

            if (bench_mode) {
                std::string prompt = "<s>[INST]What is the capital of France?[/INST]";
                auto pids = tok.encode(prompt, true);
                nmodel.reset_cache(0);
                auto t0 = std::chrono::steady_clock::now();
                int32_t next_tok = nmodel.forward_and_greedy(pids.data(), (int)pids.size(), 0, 0);
                auto t1 = std::chrono::steady_clock::now();
                double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::vector<int32_t> gen;
                gen.push_back(next_tok);
                int pos = (int)pids.size();
                auto d0 = std::chrono::steady_clock::now();
                int total_spec_steps = 0;
                int total_spec_accepted = 0;
                if ((nmodel.mtp.loaded || nmodel.spec_ngram) && nmodel.draft_k > 0) {
                    int k = std::min(nmodel.draft_k, ink::NemoChonkModel::kMaxVerifyT - 1);
                    int32_t step_out[8];
                    while ((int)gen.size() < bench_tokens && pos < nmodel.max_seq_len) {
                        if (tok.is_stop_token(next_tok)) break;
                        int rem_ctx = nmodel.max_seq_len - pos;
                        int rem_out = bench_tokens - (int)gen.size();
                        int k_step = std::min(k, std::min(rem_ctx - 1, rem_out - 1));
                        int produced = 0;
                        if (k_step > 0) {
                            produced = nmodel.forward_spec_step_greedy(next_tok, pos, k_step, step_out, 0);
                            ++total_spec_steps;
                            total_spec_accepted += (produced - 1);
                        } else {
                            step_out[0] = nmodel.forward_and_greedy(&next_tok, 1, pos, 0);
                            produced = 1;
                        }
                        for (int i = 0; i < produced && (int)gen.size() < bench_tokens; ++i) {
                            next_tok = step_out[i];
                            gen.push_back(next_tok);
                            ++pos;
                            if (tok.is_stop_token(next_tok)) break;
                        }
                    }
                } else {
                    for (int step = 1; step < bench_tokens; ++step) {
                        if (tok.is_stop_token(next_tok)) break;
                        next_tok = nmodel.forward_and_greedy(&next_tok, 1, pos, 0);
                        gen.push_back(next_tok);
                        ++pos;
                    }
                }
                auto d1 = std::chrono::steady_clock::now();
                double dec_s = std::chrono::duration<double>(d1 - d0).count();
                int dec_n = (int)gen.size() > 1 ? (int)gen.size() - 1 : 0;
                double mean_acc = total_spec_steps > 0 ? (double)total_spec_accepted / total_spec_steps : 0.0;
                double nc_cold_hit = ink::nemochonk_cold_moe_hit_rate(nmodel.cold_hits, nmodel.cold_misses) * 100.0;
                fprintf(stderr, "[nemochonk bench] prefill=%zu tok in %.2f ms (%.1f tok/s), decode=%d tok in %.3f s (%.2f tok/s) [mtp=%s ngram=%d mean_a=%.2f fast_fp8=%d lm_fp8=%d cold_hit=%.1f%%]\n",
                        pids.size(), prefill_ms, prefill_ms > 0 ? pids.size() * 1000.0 / prefill_ms : 0.0,
                        dec_n, dec_s, dec_s > 0 ? dec_n / dec_s : 0.0,
                        (nmodel.mtp.loaded && nmodel.draft_k > 0) ? "on" : "off",
                        nmodel.spec_ngram ? 1 : 0, mean_acc, nmodel.fast_fp8 ? 1 : 0,
                        nmodel.lm_head.is_mxfp8() ? 1 : 0,
                        nc_cold_hit);
                fprintf(stderr, "[nemochonk bench] output: %s\n", tok.decode(gen, false).c_str());
                nmodel.shutdown_tp_workers();
                return 0;
            }

            if (!default_temp_explicit) default_temp = 0.0f;
            if (!default_top_p_explicit) default_top_p = 1.0f;

            {
                ink::OpenAIServer<ink::NemoChonkModel> server(
                    nmodel, tok, served_name, port, otlp_endpoint, api_key,
                    default_temp, default_top_p, verbose, loop_stop, default_thinking_budget,
                    default_min_p, default_dry_multiplier, default_dry_base,
                    default_dry_allowed_length, default_dry_penalty_last_n, dashboard,
                    dashboard_cors_origin, loop_action, loop_nudge, loop_tool_threshold,
                    default_top_k, default_reserve_answer_tokens);
                server.set_bind_host(bind_host);
                server.set_prefill_scout(scout_cfg);
                ink::SignalShutdownGuard sig_guard(server);
                server.run();
            }
            nmodel.shutdown_tp_workers();
            return 0;
        }
#endif
#if !defined(WARPGRID_METAL)
        if (ink::NemoChonkConfig::is_nemochonk_model_dir(model_dir)) {
            if (served_name == "Inkling-2-Mini") served_name = "NemoChonk";
            ink::Tokenizer tok;
            std::string tok_path = model_dir + "/tekken.json";
            tok.load_tekken(tok_path);
            tok.set_chat_template(ink::Tokenizer::ChatTemplate::Mistral5);

            ink::NemoChonkModel nmodel;
            nmodel.tp_size = tp_size;
            nmodel.tp_rank = tp_rank;
            nmodel.tp_master = tp_master;
            nmodel.cold_moe_pct = ds_cold_moe.cold_pct;
            nmodel.moe_nvme_dir = ds_cold_moe.nvme_dir;
            nmodel.draft_k = draft_k;
            nmodel.fast_fp8 = dense_nvfp4 || head_nvfp4;
            nmodel.spec_ngram = spec_ngram;
            nmodel.use_cuda_graph = !no_graph;
#ifdef WARPGRID_ROCM
            int nc_chunk = max_chunk_explicit ? max_chunk : 2048;
#else
            int nc_chunk = max_chunk_explicit ? max_chunk : 512;
#endif
            int nc_slots = (bench_mode && !max_slots_explicit) ? 1 : max_slots;
            nmodel.load(model_dir, max_seq, nc_chunk, nc_slots);
            if (tp_size > 1 && tp_rank > 0) {
                nmodel.run_tp_worker_loop();
                return 0;
            }

            if (bench_mode) {
                std::string prompt = "<s>[INST]What is the capital of France?[/INST]";
                auto pids = tok.encode(prompt, true);
                nmodel.reset_cache(0);
                auto t0 = std::chrono::steady_clock::now();
                int32_t next_tok = nmodel.forward_and_greedy(pids.data(), (int)pids.size(), 0, 0);
                auto t1 = std::chrono::steady_clock::now();
                double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::vector<int32_t> gen;
                gen.push_back(next_tok);
                int pos = (int)pids.size();
                auto d0 = std::chrono::steady_clock::now();
                int total_spec_steps = 0;
                int total_spec_accepted = 0;
                if ((nmodel.mtp.loaded || nmodel.spec_ngram) && nmodel.draft_k > 0) {
                    int k = std::min(nmodel.draft_k, ink::NemoChonkModel::kMaxVerifyT - 1);
                    int32_t step_out[8];
                    while ((int)gen.size() < bench_tokens && pos < nmodel.max_seq_len) {
                        if (tok.is_stop_token(next_tok)) break;
                        int rem_ctx = nmodel.max_seq_len - pos;
                        int rem_out = bench_tokens - (int)gen.size();
                        int k_step = std::min(k, std::min(rem_ctx - 1, rem_out - 1));
                        int produced = 0;
                        if (k_step > 0) {
                            produced = nmodel.forward_spec_step_greedy(next_tok, pos, k_step, step_out, 0);
                            ++total_spec_steps;
                            total_spec_accepted += (produced - 1);
                        } else {
                            step_out[0] = nmodel.forward_and_greedy(&next_tok, 1, pos, 0);
                            produced = 1;
                        }
                        for (int i = 0; i < produced && (int)gen.size() < bench_tokens; ++i) {
                            next_tok = step_out[i];
                            gen.push_back(next_tok);
                            ++pos;
                            if (tok.is_stop_token(next_tok)) break;
                        }
                    }
                } else {
                    for (int step = 1; step < bench_tokens; ++step) {
                        if (tok.is_stop_token(next_tok)) break;
                        next_tok = nmodel.forward_and_greedy(&next_tok, 1, pos, 0);
                        gen.push_back(next_tok);
                        ++pos;
                    }
                }
                auto d1 = std::chrono::steady_clock::now();
                double dec_s = std::chrono::duration<double>(d1 - d0).count();
                int dec_n = (int)gen.size() > 1 ? (int)gen.size() - 1 : 0;
                double mean_acc = total_spec_steps > 0 ? (double)total_spec_accepted / total_spec_steps : 0.0;
                fprintf(stderr, "[nemochonk bench] prefill=%zu tok in %.2f ms (%.1f tok/s), decode=%d tok in %.3f s (%.2f tok/s) [mtp=%s ngram=%d mean_a=%.2f fast_fp8=%d lm_fp8=%d cold_hit=%.1f%%]\n",
                        pids.size(), prefill_ms, prefill_ms > 0 ? pids.size() * 1000.0 / prefill_ms : 0.0,
                        dec_n, dec_s, dec_s > 0 ? dec_n / dec_s : 0.0,
                        (nmodel.mtp.loaded && nmodel.draft_k > 0) ? "on" : "off",
                        nmodel.spec_ngram ? 1 : 0, mean_acc, nmodel.fast_fp8 ? 1 : 0,
                        nmodel.lm_head.is_mxfp8() ? 1 : 0,
                        ink::nemochonk_cold_moe_hit_rate(nmodel.cold_hits, nmodel.cold_misses) * 100.0);
                fprintf(stderr, "[nemochonk bench] output: %s\n", tok.decode(gen, false).c_str());
                nmodel.shutdown_tp_workers();
                return 0;
            }

            if (!default_temp_explicit) default_temp = 0.0f;
            if (!default_top_p_explicit) default_top_p = 1.0f;

            {
                ink::OpenAIServer<ink::NemoChonkModel> server(
                    nmodel, tok, served_name, port, otlp_endpoint, api_key,
                    default_temp, default_top_p, verbose, loop_stop, default_thinking_budget,
                    default_min_p, default_dry_multiplier, default_dry_base,
                    default_dry_allowed_length, default_dry_penalty_last_n, dashboard,
                    dashboard_cors_origin, loop_action, loop_nudge, loop_tool_threshold,
                    default_top_k, default_reserve_answer_tokens);
                server.set_bind_host(bind_host);
                server.set_prefill_scout(scout_cfg);
                ink::SignalShutdownGuard sig_guard(server);
                server.run();
            }
            nmodel.shutdown_tp_workers();
            return 0;
        }
#endif
#if !defined(WARPGRID_METAL)
        if (ink::MuseGlimmerConfig::is_muse_glimmer_model_dir(model_dir)) {
            if (served_name == "Inkling-2-Mini") served_name = "Muse-Glimmer-1.5";
            ink::Tokenizer tok;
            tok.load(model_dir + "/tokenizer.json");
            tok.set_chat_template(ink::Tokenizer::ChatTemplate::MuseGlimmer);

            ink::MuseGlimmerModel mgmodel;
#if defined(WARPGRID_ROCM)
            mgmodel.use_hip_graph = !no_graph;
#else
            mgmodel.use_cuda_graph = !no_graph;
#endif
            mgmodel.dflash2_dir = dflash2_dir;
            mgmodel.spec_ngram = spec_ngram;
            mgmodel.draft_k = (draft_k > 0) ? draft_k : (!dflash2_dir.empty() ? 3 : (spec_ngram ? 5 : 0));
            int mg_chunk = max_chunk_explicit ? max_chunk : 2048;
            mgmodel.load(model_dir, max_seq, mg_chunk, max_slots);


            if (bench_prefill > 0) {
                std::vector<int32_t> ptoks(bench_prefill);
                const int vocab = std::max(2, mgmodel.cfg.vocab_size);
                for (int i = 0; i < bench_prefill; ++i) ptoks[i] = (1000 + i % 5000) % vocab;
                mgmodel.reset_cache(0);
                if (profile_mode) {
                    mgmodel.reset_profile();
                    mgmodel.profile_stages = true;
                }
                auto t0 = std::chrono::steady_clock::now();
                mgmodel.forward_and_greedy(ptoks.data(), bench_prefill, 0, 0);
                auto t1 = std::chrono::steady_clock::now();
                if (profile_mode) mgmodel.print_profile();
                double s = std::chrono::duration<double>(t1 - t0).count();
                printf("Prefill %d tokens (chunk=%d): %.3f s -> %.1f tok/s, KV %.1f MB\n",
                       bench_prefill, mgmodel.max_batch_tokens, s, bench_prefill / s,
                       mgmodel.kv_bytes_allocated() / 1e6);
                return 0;
            }

            if (bench_mode) {
                json::Value req;
                req.type = json::Value::Object;
                json::Value msgs;
                msgs.type = json::Value::Array;
                json::Value um;
                um.type = json::Value::Object;
                json::Value role_v;
                role_v.type = json::Value::String;
                role_v.str = "user";
                json::Value content_v;
                content_v.type = json::Value::String;
                content_v.str = bench_prompt.empty() ? "What is the capital of France?" : bench_prompt;
                um.obj["role"] = std::move(role_v);
                um.obj["content"] = std::move(content_v);
                msgs.arr.push_back(std::move(um));
                req.obj["messages"] = std::move(msgs);
                json::Value eff_v;
                eff_v.type = json::Value::String;
                eff_v.str = "low";
                req.obj["reasoning_effort"] = std::move(eff_v);
                auto prompt_ids = tok.encode_chat(req);
                mgmodel.reset_cache(0);
                auto tp0 = std::chrono::steady_clock::now();
                int32_t next_tok = 0;
                for (int p = 0; p < (int)prompt_ids.size();) {
                    const int n = std::min(mgmodel.max_batch_tokens, (int)prompt_ids.size() - p);
                    next_tok = mgmodel.forward_and_greedy(prompt_ids.data() + p, n, p, 0);
                    mgmodel.commit_dspark_context(n, p, 0);
                    p += n;
                }
                auto tp1 = std::chrono::steady_clock::now();
                int pos = (int)prompt_ids.size();
                std::vector<int32_t> gen_ids;
                gen_ids.push_back(next_tok);
                auto td0 = std::chrono::steady_clock::now();
                if (profile_mode) {
                    mgmodel.reset_profile();
                    mgmodel.profile_stages = true;
                }
                int gen_steps = 0;
                int spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
                if (mgmodel.draft_k > 0 && (!mgmodel.dflash2_dir.empty() || mgmodel.spec_ngram)) {
                    int32_t drafts[16], verify_in[16], verify_out[16];
                    while ((int)gen_ids.size() < bench_tokens && pos < mgmodel.max_seq_len) {
                        if (tok.is_stop_token(next_tok)) break;
                        const int cur_k = std::min({mgmodel.draft_k, bench_tokens - (int)gen_ids.size(), mgmodel.max_seq_len - pos - 1, 15});
                        if (cur_k <= 0) {
                            next_tok = mgmodel.forward_and_greedy(&next_tok, 1, pos, 0);
                            mgmodel.commit_dspark_context(1, pos, 0);
                            ++pos;
                            gen_ids.push_back(next_tok);
                            ++gen_steps;
                            break;
                        }
                        const int n_draft = mgmodel.try_draft_tokens(next_tok, pos, cur_k, drafts, 0);
                        if (n_draft <= 0) {
                            next_tok = mgmodel.forward_and_greedy(&next_tok, 1, pos, 0);
                            mgmodel.commit_dspark_context(1, pos, 0);
                            ++pos;
                            gen_ids.push_back(next_tok);
                            ++gen_steps;
                            continue;
                        }
                        verify_in[0] = next_tok;
                        for (int j = 0; j < n_draft; ++j) verify_in[j + 1] = drafts[j];
                        mgmodel.forward_verify_greedy(verify_in, n_draft + 1, pos, verify_out, 0);
                        int acc = 0;
                        for (int j = 0; j < n_draft; ++j) {
                            if (verify_out[j] == drafts[j]) ++acc;
                            else break;
                        }
                        const int emitted = acc + 1;
                        mgmodel.commit_dspark_context(emitted, pos, 0);
                        mgmodel.rollback_conv_states(emitted, 0);
                        spec_steps += 1;
                        spec_drafted += n_draft;
                        spec_accepted += acc;
                        bool hit_eos = false;
                        for (int j = 0; j < acc; ++j) {
                            gen_ids.push_back(drafts[j]);
                            ++gen_steps;
                            if (tok.is_stop_token(drafts[j])) { hit_eos = true; break; }
                        }
                        if (!hit_eos && (int)gen_ids.size() < bench_tokens) {
                            next_tok = verify_out[acc];
                            gen_ids.push_back(next_tok);
                            ++gen_steps;
                            if (tok.is_stop_token(next_tok)) hit_eos = true;
                        }
                        pos += emitted;
                        if (hit_eos) break;
                    }
                } else {
                    for (int step = 1; step < bench_tokens; ++step) {
                        if (tok.is_stop_token(next_tok)) break;
                        next_tok = mgmodel.forward_and_greedy(&next_tok, 1, pos++, 0);
                        gen_ids.push_back(next_tok);
                        ++gen_steps;
                    }
                }
                auto td1 = std::chrono::steady_clock::now();
                if (profile_mode) mgmodel.print_profile();
                double ps = std::chrono::duration<double>(tp1 - tp0).count();
                double ds = std::chrono::duration<double>(td1 - td0).count();
                std::string text;
                for (int32_t id : gen_ids) {
                    if (!tok.is_stop_token(id)) text += tok.decode_token(id, false);
                }
                printf("Prompt (%zu tok): %.1f ms (%.1f tok/s)\n", prompt_ids.size(), ps * 1e3, prompt_ids.size() / std::max(ps, 1e-9));
                if (spec_steps > 0) {
                    printf("Decode (%d tok): %.1f ms (%.1f tok/s, spec_steps=%d, mean_a=%.2f, accept=%.1f%%)\n",
                           gen_steps, ds * 1e3, gen_steps / std::max(ds, 1e-9),
                           spec_steps, (double)(spec_accepted + spec_steps) / (double)spec_steps,
                           spec_drafted > 0 ? 100.0 * (double)spec_accepted / (double)spec_drafted : 0.0);
                } else {
                    printf("Decode (%d tok): %.1f ms (%.1f tok/s)\n", gen_steps, ds * 1e3, gen_steps / std::max(ds, 1e-9));
                }
                printf("Output: %s\n", text.c_str());
                return 0;
            }

            if (!default_temp_explicit) default_temp = 1.0f;
            if (!default_top_p_explicit) default_top_p = 0.95f;
            if (!default_top_k_explicit) default_top_k = 64;

            ink::OpenAIServer<ink::MuseGlimmerModel> server(
                mgmodel, tok, served_name, port, otlp_endpoint, api_key,
                default_temp, default_top_p, verbose, loop_stop, default_thinking_budget,
                default_min_p, default_dry_multiplier, default_dry_base,
                default_dry_allowed_length, default_dry_penalty_last_n, dashboard,
                dashboard_cors_origin, loop_action, loop_nudge, loop_tool_threshold,
                default_top_k, default_reserve_answer_tokens);
            server.set_bind_host(bind_host);
            server.set_prefill_scout(scout_cfg);
            ink::SignalShutdownGuard sig_guard(server);
            server.run();
            return 0;
        }
#endif
        if (ink::MuseGlimmerConfig::is_muse_glimmer_model_dir(model_dir)) {
            if (served_name == "Inkling-2-Mini") served_name = "Muse-Glimmer-1.5";
            ink::Tokenizer tok;
            tok.load(model_dir + "/tokenizer.json");
            tok.set_chat_template(ink::Tokenizer::ChatTemplate::MuseGlimmer);

            ink::MuseGlimmerModel mgmodel;
#if defined(WARPGRID_ROCM)
            mgmodel.use_hip_graph = !no_graph;
#elif !defined(WARPGRID_METAL)
            mgmodel.use_cuda_graph = !no_graph;
#endif
            mgmodel.dflash2_dir = dflash2_dir;
            mgmodel.spec_ngram = spec_ngram;
#if defined(WARPGRID_METAL)
            static_assert(ink::kMaxDraftTokens == ink::kMgDraftRows);
            const bool mg_explicit_k = ink::auto_opt::has_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::DraftK);
            const auto mg_width_request = ink::mg_draft_width(draft_k, !dflash2_dir.empty(), spec_ngram,
                                                               bench_mode, ink::kMaxDraftTokens);
            mgmodel.draft_k = mg_width_request.configured;
#else
            const int default_mg_k = !dflash2_dir.empty() ? (bench_mode ? 15 : 7) : (spec_ngram ? 5 : 0);
            mgmodel.draft_k = (draft_k > 0) ? draft_k : default_mg_k;
            if (!bench_mode && bench_prefill == 0 && mgmodel.draft_k > 7) {
                mgmodel.draft_k = 7;
            }
#endif
#if defined(WARPGRID_METAL)
            int mg_chunk = max_chunk_explicit ? max_chunk : 2048;
            mgmodel.enable_prefix_snapshots = !(bench_mode || bench_prefill > 0);
#else
            int mg_chunk = max_chunk_explicit ? max_chunk : 1024;
#endif
            std::vector<int32_t> prompt_ids;
            if (bench_mode && bench_prefill <= 0) {
                json::Value req;
                req.type = json::Value::Object;
                json::Value msgs;
                msgs.type = json::Value::Array;
                json::Value um;
                um.type = json::Value::Object;
                json::Value role_v;
                role_v.type = json::Value::String;
                role_v.str = "user";
                json::Value content_v;
                content_v.type = json::Value::String;
                content_v.str = bench_prompt.empty() ? "What is the capital of France?" : bench_prompt;
                um.obj["role"] = std::move(role_v);
                um.obj["content"] = std::move(content_v);
                msgs.arr.push_back(std::move(um));
                req.obj["messages"] = std::move(msgs);
                json::Value eff_v;
                eff_v.type = json::Value::String;
                eff_v.str = "low";
                req.obj["reasoning_effort"] = std::move(eff_v);
                prompt_ids = tok.encode_chat(req);
            }
#if defined(WARPGRID_METAL)
            if ((bench_prefill || bench_mode) && bench_prepack_micro_path.empty()) {
                // Fail before allocating model or synthetic prefill buffers, even
                // when --max-seq-len exceeds the model's positional limit.
                ink::MuseGlimmerConfig::load(model_dir + "/config.json")
                    .check_bench_context(max_seq, bench_prefill, prompt_ids.size(), bench_tokens);
            }
#endif
            mgmodel.load(model_dir, max_seq, mg_chunk, max_slots);

#if defined(WARPGRID_METAL)
            mgmodel.configure_df2_tree(tok.eos_id, tok.eos_alt_id,
                                         bench_mode && !bench_prefill && !bench_jsonl_path.empty());
            const auto& tree_cfg = mgmodel.df2_tree_config();
            const auto mg_width = ink::mg_draft_width(draft_k, mgmodel.df2.loaded, spec_ngram, bench_mode,
                                                       ink::kMaxDraftTokens, mgmodel.df2.block_size,
                                                       mgmodel.target_verify_capacity);
            if (mg_width.configured != mgmodel.draft_k)
                throw std::runtime_error("Muse draft width inconsistent after model load");
            fprintf(stderr, "[mg-width] requested=%s selected=%d configured=%d limit=%s "
                    "block=%d scratch_rows=%d source=%s\n",
                    mg_explicit_k ? std::to_string(draft_k).c_str() : "omitted", mg_width.selected,
                    mg_width.configured, mg_width.limit, mgmodel.df2.loaded ? mgmodel.df2.block_size : 0,
                    mgmodel.target_verify_capacity, mgmodel.df2.loaded ? "df2" : spec_ngram ? "ngram" : "plain");
            if (!bench_prepack_micro_path.empty()) {
                mgmodel.run_prepack_microbench(bench_prepack_micro_path);
                return 0;
            }
            const bool use_jsonl_bench = (!bench_jsonl_path.empty() || bench_repeats > 1 ||
                                          bench_warmup > 0 || bench_warmup_tokens > 0 || bench_trace_diag);
            auto open_jsonl = [&]() -> std::ofstream {
                std::ofstream jf;
                if (!bench_jsonl_path.empty()) {
                    jf.open(bench_jsonl_path, std::ios::out | std::ios::app);
                    if (!jf) {
                        throw std::runtime_error("Cannot open --bench-jsonl for append: " + bench_jsonl_path);
                    }
                }
                return jf;
            };
            auto emit_startup_jsonl = [&](std::ofstream& jf, const std::string& run_id_s,
                                          const std::string& lreq = "off",
                                          const std::string& leff = "off",
                                          const std::string& lreason = "not_gen",
                                          const std::string& w8_req = "off",
                                          const std::string& w8_eff = "off",
                                          const std::string& w8_reason = "disabled",
                                          int w8_max_w = 8) {
                if (!jf.is_open()) return;
                const auto sd = mgmodel.startup_diagnostics();
                ink::RuntimeProfile rp;
                mgmodel.fill_runtime_profile(rp);
                const bool is_dirty = (std::strstr(WARPGRID_VERSION, "dirty") != nullptr);
                const std::string os_s = wg_macos_os_string();
                const std::string model_rev = wg_sha256_file_hex(model_dir + "/config.json");
                const std::string asst_rev = dflash2_dir.empty() ? "" : wg_sha256_file_hex(dflash2_dir + "/config.json");
                const std::string tok_rev = wg_sha256_file_hex(model_dir + "/tokenizer.json");
                const std::string bin_sha = wg_self_exe_sha256();
                const std::string model_fp = wg_model_dir_fingerprint_json(model_dir);
                const std::string asst_fp = dflash2_dir.empty() ? "null" : wg_model_dir_fingerprint_json(dflash2_dir);
                const uint64_t rss_bytes = wg_peak_rss_bytes();
                const uint64_t peak_bytes = std::max<uint64_t>(sd.current_allocated_bytes, rss_bytes);
                jf << "{\"type\":\"startup\""
                   << ",\"run_id\":\"" << wg_json_escape(run_id_s) << "\""
                   << ",\"trial_uid\":\"" << wg_json_escape(run_id_s + ":startup") << "\""
                   << ",\"variant\":" << (bench_variant.empty() ? "null" : ("\"" + wg_json_escape(bench_variant) + "\""))
                   << ",\"git_sha\":\"" << wg_json_escape(WARPGRID_VERSION) << "\""
                   << ",\"binary_sha256\":" << (bin_sha.empty() ? "null" : ("\"" + bin_sha + "\""))
                   << ",\"dirty\":" << (is_dirty ? "true" : "false")
                   << ",\"os\":\"" << wg_json_escape(os_s) << "\""
                   << ",\"gpu\":\"" << wg_json_escape(rp.gpu_name) << "\""
                   << ",\"metal_std\":\"" << (sd.metal4_lib ? "metal4.0" : "metal3.1") << "\""
                   << ",\"pso_status\":\"" << wg_json_escape(sd.pso_summary) << "\""
                   << ",\"model_revision\":" << (model_rev.empty() ? "null" : ("\"" + model_rev + "\""))
                   << ",\"assistant_revision\":" << (asst_rev.empty() ? "null" : ("\"" + asst_rev + "\""))
                   << ",\"tokenizer_revision\":" << (tok_rev.empty() ? "null" : ("\"" + tok_rev + "\""))
                   << ",\"model_fingerprint\":" << model_fp
                   << ",\"assistant_fingerprint\":" << asst_fp
                   << ",\"fallback_reason\":\"" << wg_json_escape(sd.fallback_reason) << "\""
                   << ",\"flags\":{\"linear_multi_m_max\":" << sd.linear_multi_m_max
                   << ",\"int4_three_row\":\"" << sd.int4_three_row << "\""
                   << ",\"int4_three_row_1sg\":\"" << sd.int4_three_row_1sg << "\""
                   << ",\"int4_three_row_heads\":\"" << sd.int4_three_row_heads << "\""
                   << ",\"attn_split_kv\":\"" << wg_json_escape(sd.attn_split_kv) << "\""
                   << ",\"gqa_attn\":\"" << wg_json_escape(sd.gqa_attn) << "\""
                   << ",\"gqa_balanced_split\":\"" << wg_json_escape(sd.gqa_balanced_split) << "\""
                   << ",\"attn_t1_gqa\":\"" << wg_json_escape(sd.attn_t1_gqa) << "\""
                   << ",\"df2_attn_gqa\":\"" << wg_json_escape(sd.df2_attn_gqa) << "\""
                   << ",\"sg8_verify\":\"" << wg_json_escape(sd.sg8_verify) << "\""
                   << ",\"gate_up_sg8\":\"" << wg_json_escape(sd.gate_up_sg8) << "\""
                   << ",\"w10_tile\":\"" << sd.w10_tile << "\""
                   << ",\"mlp_panels\":\"" << sd.mlp_panels << "\""
                   << ",\"w9_prefill\":\"" << (sd.w9_direct ? "direct" : sd.w9_sg4 ? "sg4" : sd.w9_flat ? "flat" : "off") << "\""
                   << ",\"prefill_gemm\":\"" << wg_json_escape(sd.prefill_gemm) << "\""
                   << ",\"prefix_snaps\":\"" << wg_json_escape(sd.prefix_snaps) << "\""
                   << ",\"snapshot_rows\":\"" << wg_json_escape(sd.snapshot_rows) << "\""
                   << ",\"prefix_blit_coalesce\":\"" << wg_json_escape(sd.prefix_blit_coalesce) << "\""
                   << ",\"kv_only_prefill\":\"" << wg_json_escape(sd.kv_only_prefill) << "\""
                   << ",\"resident_bf16\":\"" << wg_json_escape(sd.resident_bf16) << "\""
                   << ",\"quant_format\":\"" << wg_json_escape(sd.quant_format) << "\""
                   << ",\"int4_fast\":\"" << wg_json_escape(sd.int4_fast) << "\""
                   << ",\"verify_v2\":\"" << wg_json_escape(sd.verify_v2) << "\""
                   << ",\"df2_fusion\":\"" << wg_json_escape(sd.df2_fusion) << "\""
                   << ",\"packed_unpack\":\"" << wg_json_escape(sd.packed_unpack) << "\""
                   << ",\"opt_profile_req\":\"" << wg_json_escape(sd.opt_profile_req) << "\""
                   << ",\"opt_profile\":\"" << wg_json_escape(sd.opt_profile) << "\""
                   << ",\"gpu_df2_verify\":\"" << wg_json_escape(sd.gpu_df2_verify) << "\""
                   << ",\"tree_req\":\"" << ink::mg_tree_mode_name(tree_cfg.requested) << "\""
                   << ",\"tree_eff\":\"" << ink::mg_tree_mode_name(tree_cfg.effective) << "\""
                   << ",\"tree_reason\":\"" << tree_cfg.reason << "\""
                   << ",\"tree_nodes\":" << tree_cfg.nodes
                   << ",\"tree_trace\":" << (tree_cfg.trace ? "true" : "false")
                   << ",\"tree_gpu_walk\":" << (tree_cfg.gpu_walk ? "true" : "false")
                   << ",\"tree_scratch_bytes\":" << tree_cfg.scratch_bytes
                   << ",\"canonical_gqa\":" << (sd.canonical_gqa ? "true" : "false")
                   << (std::getenv("WARPGRID_MG_EIGHT_ROW")
                          ? (sd.eight_row ? ",\"eight_row\":true" : ",\"eight_row\":false") : "")
                   << ",\"target_verify_capacity\":" << mgmodel.target_verify_capacity
                   << ",\"lookup_req\":\"" << wg_json_escape(lreq) << "\""
                   << ",\"lookup_eff\":\"" << wg_json_escape(leff) << "\""
                   << ",\"lookup_reason\":\"" << wg_json_escape(lreason) << "\""
                   << ",\"w8_route_req\":\"" << wg_json_escape(w8_req) << "\""
                   << ",\"w8_route_eff\":\"" << wg_json_escape(w8_eff) << "\""
                   << ",\"w8_route_reason\":\"" << wg_json_escape(w8_reason) << "\""
                   << ",\"w8_max_w\":" << w8_max_w
                   << ",\"prepack_req\":\"" << wg_json_escape(sd.prepack_req) << "\""
                   << ",\"prepack_eff\":\"" << wg_json_escape(sd.prepack_eff) << "\""
                   << ",\"prepack_scope\":\"" << wg_json_escape(sd.prepack_scope) << "\""
                   << ",\"prepack_fallback_reason\":\"" << wg_json_escape(sd.prepack_fallback_reason) << "\""
                   << ",\"qkvg_fused_reduce\":\"" << wg_json_escape(sd.qkvg_fused_reduce) << "\""
                   << ",\"splitk_norm_fusion\":\"" << wg_json_escape(sd.splitk_norm_fusion) << "\""
                   << ",\"tap_norm_fusion\":\"" << wg_json_escape(sd.tap_norm_fusion) << "\""
                   << ",\"nvfp4_fast_alu\":\"" << wg_json_escape(sd.nvfp4_fast_alu) << "\""
                   << ",\"int4_subnorm_alu\":\"" << wg_json_escape(sd.int4_subnorm_alu) << "\""
                   << ",\"norm_2bar\":\"" << wg_json_escape(sd.norm_2bar) << "\""
                   << ",\"fast_argmax\":\"" << wg_json_escape(sd.fast_argmax) << "\""
                   << ",\"prepack_bytes\":" << sd.prepack_bytes
                   << ",\"prepack_ms\":" << sd.prepack_ms
                   << ",\"trace_diag\":" << (bench_trace_diag ? "true" : "false")
                   << ",\"max_seq_len\":" << mgmodel.max_seq_len
                   << ",\"max_chunk\":" << mgmodel.max_batch_tokens
                   << ",\"max_slots\":" << mgmodel.max_slots
                   << ",\"draft_k_requested\":" << (mg_explicit_k ? std::to_string(draft_k) : "null")
                   << ",\"draft_k_limit\":\"" << mg_width.limit << "\""
                   << ",\"draft_k\":" << mgmodel.draft_k
                   << ",\"dflash2_loaded\":" << (mgmodel.df2.loaded ? "true" : "false")
                   << ",\"env\":" << wg_warpgrid_env_json() << "}"
                   << ",\"load_ms\":" << sd.load_ms
                   << ",\"weight_bytes\":" << sd.weight_bytes
                   << ",\"kv_bytes\":" << sd.kv_bytes
                   << ",\"resident_bf16_bytes\":" << sd.resident_bf16_bytes
                   << ",\"current_allocated_bytes\":" << sd.current_allocated_bytes
                   << ",\"rss_max_bytes\":" << rss_bytes
                   << ",\"peak_bytes\":" << peak_bytes
                   << ",\"recommended_ws_bytes\":" << sd.recommended_ws_bytes
                   << "}\n";
                jf.flush();
            };
            auto emit_diag_jsonl = [&](std::ofstream& jf, const std::string& run_id_s, int pair_id_v,
                                       const std::string& case_id_s, int trial_idx,
                                       const ink::MuseGlimmerModel::BenchDiagnostics& d,
                                       int m_val, int kv_len_val,
                                       const ink::MgW8RouteStats* w8_st = nullptr) {
                if (!jf.is_open()) return;
                const char* dom_kernel = d.attn_gqa_devq64 > 0 ? "gqa_devq64"
                                       : d.attn_gqa_sram32 > 0 ? "gqa_sram32"
                                       : d.attn_decode_splitkv > 0 ? "legacy_decode_splitkv"
                                       : d.attn_prefill_legacy > 0 ? "legacy_prefill"
                                       : (d.attn_decode_legacy > 0 ? "legacy_decode" : "trace_off");
                const uint64_t rss_bytes = wg_peak_rss_bytes();
                const uint64_t peak_bytes = std::max<uint64_t>(d.current_allocated_bytes, rss_bytes);
                const std::string tuid = run_id_s + ":" + case_id_s + ":p" + std::to_string(pair_id_v) + ":" +
                                         (bench_variant.empty() ? "null" : bench_variant) + ":t" + std::to_string(trial_idx);
                jf << "{\"type\":\"diag\""
                   << ",\"run_id\":\"" << wg_json_escape(run_id_s) << "\""
                   << ",\"trial_uid\":\"" << wg_json_escape(tuid) << "\""
                   << ",\"pair_id\":" << pair_id_v
                   << ",\"variant\":" << (bench_variant.empty() ? "null" : ("\"" + wg_json_escape(bench_variant) + "\""))
                   << ",\"case_id\":\"" << wg_json_escape(case_id_s) << "\""
                   << ",\"trial_idx\":" << trial_idx
                   << ",\"layer_kind\":\"mixed_swa_full\""
                   << ",\"kernel\":\"" << dom_kernel << "\""
                   << ",\"M\":" << m_val
                   << ",\"T\":" << m_val
                   << ",\"kv_len\":" << kv_len_val
                   << ",\"splits_requested\":" << d.splits_req_max
                   << ",\"splits_actual\":" << d.splits_act_max
                   << ",\"dequant_calls\":" << d.dequant_calls
                   << ",\"dequant_ffn_calls\":" << d.dequant_ffn_calls
                   << ",\"dequant_qkvg_calls\":" << d.dequant_qkvg_calls
                   << ",\"dequant_other_calls\":" << d.dequant_other_calls
                   << ",\"target_lm_head_calls\":" << d.target_lm_head_calls
                   << ",\"kv_only_chunks\":" << d.kv_only_chunks
                   << ",\"last_layer_kv_stop_chunks\":" << d.last_layer_kv_stop_chunks
                   << ",\"last_layer_kv_proj_chunks\":" << d.last_layer_kv_proj_chunks
                   << ",\"blit_calls\":" << d.blit_calls
                   << ",\"blit_bytes\":" << d.blit_bytes
                   << ",\"wait_count\":" << d.wait_count
                   << ",\"df2_gpu_selector_calls\":" << d.df2_gpu_selector_calls
                   << ",\"df2_chained_round_calls\":" << d.df2_chained_round_calls
                   << ",\"df2_attn_gqa_calls\":" << d.df2_attn_gqa_calls
                   << ",\"df2_attn_legacy_calls\":" << d.df2_attn_legacy_calls
                   << ",\"gpu_cb_ms\":" << d.gpu_cb_ms
                   << ",\"attn_gqa_sram32\":" << d.attn_gqa_sram32
                   << ",\"attn_gqa_devq64\":" << d.attn_gqa_devq64
                   << ",\"attn_gqa_splitkv\":" << d.attn_gqa_splitkv
                   << ",\"gqa_balanced_split_calls\":" << d.gqa_balanced_split_calls
                   << ",\"attn_decode_legacy\":" << d.attn_decode_legacy
                   << ",\"attn_decode_splitkv\":" << d.attn_decode_splitkv
                   << ",\"attn_t1_gqa_calls\":" << d.attn_t1_gqa_calls
                   << ",\"attn_prefill_legacy\":" << d.attn_prefill_legacy
                   << ",\"splits_req_min\":" << d.splits_req_min
                   << ",\"splits_req_max\":" << d.splits_req_max
                   << ",\"splits_act_min\":" << d.splits_act_min
                   << ",\"splits_act_max\":" << d.splits_act_max
                   << ",\"light_gate_up_sg8_calls\":" << d.light_gate_up_sg8_calls
                   << ",\"light_gate_up_v2_calls\":" << d.light_gate_up_v2_calls
                   << ",\"light_linear_sg8_calls\":" << d.light_linear_sg8_calls
                   << ",\"light_int4_three_row_down_calls\":" << d.light_int4_three_row_down_calls
                   << ",\"light_int4_three_row_1sg_down_calls\":" << d.light_int4_three_row_1sg_down_calls
                   << ",\"light_int4_three_row_1sg_o_calls\":" << d.light_int4_three_row_1sg_o_calls
                   << ",\"light_int4_three_row_o_calls\":" << d.light_int4_three_row_o_calls
                   << ",\"light_int4_three_row_qkvg_calls\":" << d.light_int4_three_row_qkvg_calls
                   << ",\"light_int4_three_row_lm_calls\":" << d.light_int4_three_row_lm_calls
                   << ",\"light_linear_v2_calls\":" << d.light_linear_v2_calls
                   << ",\"light_qkvg_sg8_calls\":" << d.light_qkvg_sg8_calls
                   << ",\"light_qkvg_v2_calls\":" << d.light_qkvg_v2_calls
                   << ",\"light_prepack_gate_up_calls\":" << d.light_prepack_gate_up_calls
                   << ",\"light_prepack_linear_calls\":" << d.light_prepack_linear_calls
                   << ",\"light_prepack_qkvg_calls\":" << d.light_prepack_qkvg_calls
                   << ",\"light_prepack_weight_bytes\":" << d.light_prepack_weight_bytes
                   << ",\"light_df2_chained_calls\":" << d.light_df2_chained_calls
                   << ",\"tree_split_calls\":" << d.tree_split_calls
                   << ",\"tree_cpu_calls\":" << d.tree_cpu_calls
                   << ",\"tree_gpu_calls\":" << d.tree_gpu_calls
                   << ",\"tree_device_walks\":" << d.tree_device_walks
                   << ",\"tree_deferred_commits\":" << d.tree_deferred_commits
                   << ",\"tree_scalar_merges\":" << d.tree_scalar_merges
                   << ",\"w9_flat_calls\":" << d.w9_flat_calls
                   << ",\"w10_calls\":" << d.w10_calls
                   << ",\"mlp_panel_gate_calls\":" << d.mlp_panel_gate_calls
                   << ",\"mlp_panel_up_calls\":" << d.mlp_panel_up_calls
                   << ",\"mlp_panel_down_calls\":" << d.mlp_panel_down_calls
                   << ",\"mlp_panel_joined_calls\":" << d.mlp_panel_joined_calls
                   << ",\"mlp_panel_tail_calls\":" << d.mlp_panel_tail_calls
                   << ",\"w9_sg4_calls\":" << d.w9_sg4_calls
                   << ",\"w9_direct_calls\":" << d.w9_direct_calls
                   << ",\"light_target_verify_calls\":" << d.light_target_verify_calls
                   << ",\"light_qkvg_fused_reduce_calls\":" << d.light_qkvg_fused_reduce_calls
                   << ",\"light_qkvg_fused_reduce_decode_calls\":" << d.light_qkvg_fused_reduce_decode_calls
                   << ",\"light_splitk_norm_fused_calls\":" << d.light_splitk_norm_fused_calls
                   << ",\"light_splitk_norm_fused_decode_calls\":" << d.light_splitk_norm_fused_decode_calls
                   << ",\"light_post_norm_tap_fused_calls\":" << d.light_post_norm_tap_fused_calls
                   << ",\"light_post_norm_tap_fused_decode_calls\":" << d.light_post_norm_tap_fused_decode_calls
                   << ",\"light_tap_copy_calls\":" << d.light_tap_copy_calls
                   << ",\"light_nvfp4_fast_alu_calls\":" << d.light_nvfp4_fast_alu_calls
                   << ",\"light_nvfp4_fast_alu_prefill_calls\":" << d.light_nvfp4_fast_alu_prefill_calls
                   << ",\"light_nvfp4_fast_alu_decode_calls\":" << d.light_nvfp4_fast_alu_decode_calls
                   << ",\"light_nvfp4_fast_alu_df2_calls\":" << d.light_nvfp4_fast_alu_df2_calls
                   << ",\"light_nvfp4_fast_alu_target_decode_calls\":" << d.light_nvfp4_fast_alu_target_decode_calls
                   << ",\"light_nvfp4_alu_v2_calls\":" << d.light_nvfp4_alu_v2_calls
                   << ",\"light_nvfp4_alu_v2_decode_calls\":" << d.light_nvfp4_alu_v2_decode_calls
                   << ",\"light_nvfp4_alu_v3_calls\":" << d.light_nvfp4_alu_v3_calls
                   << ",\"light_nvfp4_alu_v3_decode_calls\":" << d.light_nvfp4_alu_v3_decode_calls
                   << ",\"light_int4_subnorm_alu_calls\":" << d.light_int4_subnorm_alu_calls
                   << ",\"light_int4_subnorm_alu_decode_calls\":" << d.light_int4_subnorm_alu_decode_calls
                   << ",\"light_norm_2bar_calls\":" << d.light_norm_2bar_calls
                   << ",\"light_norm_2bar_decode_calls\":" << d.light_norm_2bar_decode_calls
                   << ",\"light_fast_argmax_calls\":" << d.light_fast_argmax_calls
                   << ",\"light_fast_argmax_decode_calls\":" << d.light_fast_argmax_decode_calls
                   << ",\"w8_shadow_compared\":" << (w8_st ? w8_st->shadow_compared : 0ull)
                   << ",\"w8_shadow_lcp\":" << (w8_st ? w8_st->shadow_lcp : 0ull)
                   << ",\"w8_prompt_unavailable\":" << (w8_st ? w8_st->prompt_unavailable : 0ull)
                   << ",\"w8_suffix_rounds\":" << (w8_st ? w8_st->suffix_rounds : 0ull)
                   << ",\"w8_engram_rounds\":" << (w8_st ? w8_st->engram_rounds : 0ull)
                   << ",\"w8_df2_rounds\":" << (w8_st ? w8_st->df2_rounds : 0ull)
                   << ",\"w8_suffix_accepted\":" << (w8_st ? w8_st->suffix_accepted : 0ull)
                   << ",\"w8_engram_accepted\":" << (w8_st ? w8_st->engram_accepted : 0ull)
                   << ",\"w8_shadow_suffix_hits\":" << (w8_st ? w8_st->shadow_suffix_hits : 0ull)
                   << ",\"w8_shadow_engram_hits\":" << (w8_st ? w8_st->shadow_engram_hits : 0ull)
                   << ",\"w8_lookup_ns\":" << (w8_st ? w8_st->lookup_ns_sum : 0ull)
                   << ",\"w8_update_ns\":" << (w8_st ? w8_st->update_ns_sum : 0ull)
                   << ",\"fallback_reason\":\"" << wg_json_escape(d.attn_fallback_summary) << "\""
                   << ",\"current_allocated_bytes\":" << d.current_allocated_bytes
                   << ",\"rss_max_bytes\":" << rss_bytes
                   << ",\"peak_bytes\":" << peak_bytes
                   << "}\n";
                jf.flush();
            };
            const std::string eff_run_id = bench_run_id.empty() ? "mg-bench" : bench_run_id;
#endif

            if (bench_prefill > 0) {
                std::vector<int32_t> ptoks(bench_prefill);
                const int vocab = std::max(2, mgmodel.cfg.vocab_size);
                for (int i = 0; i < bench_prefill; ++i) ptoks[i] = (1000 + i % 5000) % vocab;
#if defined(WARPGRID_METAL)
                if (use_jsonl_bench) {
                    const std::string case_id_s = bench_case_id.empty()
                        ? ("prefill_" + std::to_string(bench_prefill))
                        : bench_case_id;
                    const std::string prompt_sha = wg_sha256_bytes_hex(
                        ptoks.data(), ptoks.size() * sizeof(int32_t));
                    std::ofstream jf = open_jsonl();
                    emit_startup_jsonl(jf, eff_run_id);
                    if (bench_warmup_tokens > 0) {
                        const int wn = std::min(bench_warmup_tokens, bench_prefill);
                        mgmodel.reset_cache(0);
                        (void)mgmodel.forward_and_greedy(ptoks.data(), wn, 0, 0);
                    }
                    for (int wi = 0; wi < bench_warmup; ++wi) {
                        mgmodel.reset_cache(0);
                        (void)mgmodel.forward_and_greedy(ptoks.data(), bench_prefill, 0, 0);
                    }
                    for (int ri = 0; ri < bench_repeats; ++ri) {
                        const int pid = (bench_pair_id >= 0) ? bench_pair_id : ri;
                        mgmodel.reset_cache(0);
                        mgmodel.begin_bench_trial(bench_trace_diag);
                        auto t0 = std::chrono::steady_clock::now();
                        int32_t out_tok = mgmodel.forward_and_greedy(ptoks.data(), bench_prefill, 0, 0);
                        auto t1 = std::chrono::steady_clock::now();
                        const auto diag = mgmodel.end_bench_trial();
                        const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                        const std::string out_sha = wg_sha256_bytes_hex(&out_tok, sizeof(out_tok));
                        if (jf.is_open()) {
                            const std::string tuid = eff_run_id + ":" + case_id_s + ":p" + std::to_string(pid) + ":" +
                                                     (bench_variant.empty() ? "null" : bench_variant) + ":t" + std::to_string(ri);
                            jf << "{\"type\":\"trial\""
                               << ",\"run_id\":\"" << wg_json_escape(eff_run_id) << "\""
                               << ",\"trial_uid\":\"" << wg_json_escape(tuid) << "\""
                               << ",\"pair_id\":" << pid
                               << ",\"variant\":" << (bench_variant.empty() ? "null" : ("\"" + wg_json_escape(bench_variant) + "\""))
                               << ",\"case_id\":\"" << wg_json_escape(case_id_s) << "\""
                               << ",\"trial_idx\":" << ri
                               << ",\"seed\":0"
                               << ",\"prompt_tokens\":" << bench_prefill
                               << ",\"prompt_sha256\":\"" << prompt_sha << "\""
                               << ",\"output_sha256\":\"" << out_sha << "\""
                               << ",\"first_token\":" << out_tok
                               << ",\"cached_tokens\":0"
                               << ",\"chunk\":" << mgmodel.max_batch_tokens
                               << ",\"slots\":" << mgmodel.max_slots
                               << ",\"phase\":\"prefill\""
                               << ",\"wall_ms\":" << wall_ms
                               << ",\"index_build_ms\":0"
                               << ",\"request_total_ms\":" << wall_ms
                               << ",\"ttft_ms\":" << wall_ms
                               << ",\"decode_ms\":null"
                               << ",\"emitted\":1"
                               << ",\"fallback_reason\":\"" << wg_json_escape(diag.fallback_reason) << "\""
                               << "}\n";
                            emit_diag_jsonl(jf, eff_run_id, pid, case_id_s, ri, diag,
                                            std::min(bench_prefill, mgmodel.max_batch_tokens), bench_prefill);
                        }
                        printf("Prefill %d tokens (chunk=%d, trial=%d/%d): %.3f s -> %.1f tok/s, KV %.1f MB, first_tok=%d\n",
                               bench_prefill, mgmodel.max_batch_tokens, ri + 1, bench_repeats,
                               wall_ms / 1e3, bench_prefill / std::max(wall_ms / 1e3, 1e-9),
                               mgmodel.kv_bytes_allocated() / 1e6, out_tok);
                    }
                    return 0;
                }
#endif
                mgmodel.reset_cache(0);
                if (profile_mode) {
                    mgmodel.reset_profile();
                    mgmodel.profile_stages = true;
                }
                auto t0 = std::chrono::steady_clock::now();
                mgmodel.forward_and_greedy(ptoks.data(), bench_prefill, 0, 0);
                auto t1 = std::chrono::steady_clock::now();
                if (profile_mode) mgmodel.print_profile();
                double s = std::chrono::duration<double>(t1 - t0).count();
                printf("Prefill %d tokens (chunk=%d): %.3f s -> %.1f tok/s, KV %.1f MB\n",
                       bench_prefill, mgmodel.max_batch_tokens, s, bench_prefill / s,
                       mgmodel.kv_bytes_allocated() / 1e6);
                return 0;
            }

            if (bench_mode) {
#if defined(WARPGRID_METAL)
                if (use_jsonl_bench) {
                    const std::string case_id_s = bench_case_id.empty()
                        ? (mgmodel.max_dspark_slots() > 0 && mgmodel.draft_k > 0
                               ? ("decode_df2_k" + std::to_string(mgmodel.effective_batch_draft_k(1, mgmodel.draft_k)))
                               : "decode_nonspec")
                        : bench_case_id;
                    const std::string prompt_sha = wg_sha256_bytes_hex(
                        prompt_ids.data(), prompt_ids.size() * sizeof(int32_t));
                    const auto lookup_env = ink::parse_mg_lookup_env(std::getenv("WARPGRID_MG_LOOKUP"));
                    const auto trace_env = ink::parse_mg_lookup_trace_env(std::getenv("WARPGRID_MG_LOOKUP_TRACE"));
                    const char* trace_dir_env = std::getenv("WARPGRID_MG_LOOKUP_TRACE_DIR");
                    const std::string trace_dir = trace_dir_env ? std::string(trace_dir_env) : std::string();
                    int diag_verify_only_k = 0;
                    if (const char* dvk_s = std::getenv("WARPGRID_MG_DIAG_VERIFY_ONLY_K")) {
                        char* endp = nullptr;
                        long v = std::strtol(dvk_s, &endp, 10);
                        if (endp != dvk_s && v >= 1 && v <= 15) diag_verify_only_k = (int)v;
                    }
                    const bool has_spec_loop = (mgmodel.max_dspark_slots() > 0 && mgmodel.draft_k > 0);
                    const int eff_cfg_k = has_spec_loop ? mgmodel.effective_batch_draft_k(1, mgmodel.draft_k) : 0;
                    const auto lookup_res = ink::resolve_mg_lookup_mode(
                        lookup_env, /*is_greedy=*/true, mgmodel.df2.loaded,
                        mgmodel.spec_ngram, mgmodel.max_slots, eff_cfg_k);
                    const auto w8_env = ink::parse_mg_w8_route_env(std::getenv("WARPGRID_MG_W8_ROUTE"));
                    const auto w8_mw_env = ink::parse_mg_w8_max_w_env(std::getenv("WARPGRID_MG_W8_MAX_W"), 8);
                    const auto w8_res = ink::resolve_mg_w8_route(
                        w8_env, w8_mw_env, lookup_res.effective, /*is_greedy=*/true,
                        mgmodel.df2.loaded, /*logits_override=*/false, mgmodel.max_slots, eff_cfg_k);
                    const auto engram_gate = ink::parse_mg_engram_gate_env(std::getenv("WARPGRID_MG_ENGRAM_GATE"));
                    bool shadow_active = (lookup_res.effective == ink::MgLookupMode::Shadow);
                    bool active_bypass_mode =
                        (lookup_res.effective == ink::MgLookupMode::Prompt ||
                         lookup_res.effective == ink::MgLookupMode::Dynamic ||
                         lookup_res.effective == ink::MgLookupMode::Hybrid);
                    std::string lookup_eff_str = ink::mg_lookup_mode_name(lookup_res.effective);
                    std::string lookup_reason_str = lookup_res.reason;
                    const auto trace_mode = trace_env.invalid ? ink::MgLookupTraceMode::Off : trace_env.mode;
                    const bool e22_enabled = (shadow_active || active_bypass_mode ||
                                              trace_mode != ink::MgLookupTraceMode::Off || diag_verify_only_k > 0);
                    std::ofstream jf = open_jsonl();

                    ink::MgDynamicEngramConfig engram_cfg;
                    engram_cfg.orders = {4, 8, 16, 32};
                    engram_cfg.max_k = std::clamp(eff_cfg_k > 0 ? eff_cfg_k : 7, 1, ink::kMgLookupMaxCandidate);
                    engram_cfg.ring_capacity = 65536;
                    if (const char* ers = std::getenv("WARPGRID_MG_ENGRAM_RING")) {
                        char* endp = nullptr;
                        long rv = std::strtol(ers, &endp, 10);
                        if (endp != ers && rv >= 16 && rv <= 1048576) engram_cfg.ring_capacity = (int)rv;
                    }
                    engram_cfg.max_index_bytes = 8u * 1024u * 1024u;
                    if (const char* ems = std::getenv("WARPGRID_MG_ENGRAM_MAX_MIB")) {
                        char* endp = nullptr;
                        long mv = std::strtol(ems, &endp, 10);
                        if (endp != ems && mv >= 1 && mv <= 2048) engram_cfg.max_index_bytes = (size_t)mv * 1024u * 1024u;
                    }
                    engram_cfg.cooldown_strikes = 2;
                    engram_cfg.cooldown_tokens = 16;
                    const std::string lookup_subset_s = []() {
                        const char* s = std::getenv("WARPGRID_MG_LOOKUP_SUBSET");
                        return (s && s[0]) ? std::string(s) : std::string("all");
                    }();
                    const bool do_ng_full = (lookup_subset_s == "all" || lookup_subset_s == "ngram_full");
                    const bool do_ng_4x4 = (lookup_subset_s == "all" || lookup_subset_s == "ngram_4x4");
                    const bool do_prompt_only = (lookup_subset_s == "all" || lookup_subset_s == "prompt_only");
                    const bool do_engram = (lookup_subset_s == "all" || lookup_subset_s == "engram");
                    const bool detail_timing = (trace_mode == ink::MgLookupTraceMode::Replay) ||
                        (std::getenv("WARPGRID_MG_LOOKUP_DETAIL_TIMING") &&
                         std::strcmp(std::getenv("WARPGRID_MG_LOOKUP_DETAIL_TIMING"), "1") == 0);
                    ink::MgDynamicEngramIndex engram_idx;
                    bool manifest_written = false;
                    std::string bin_sha_cached;
                    bool engram_init_failed = false;
                    const bool need_engram_idx = (shadow_active && do_engram) ||
                        (lookup_res.effective == ink::MgLookupMode::Dynamic ||
                         lookup_res.effective == ink::MgLookupMode::Hybrid);
                    if (e22_enabled && need_engram_idx) {
                        if (!engram_idx.init(engram_cfg)) {
                            engram_init_failed = true;
                            shadow_active = false;
                            active_bypass_mode = false;
                            lookup_eff_str = "off";
                            lookup_reason_str = "engram_init_failed";
                        }
                    }
                    ink::MgW8RouteController w8_route;
                    std::string w8_eff_str = ink::mg_w8_route_mode_name(w8_res.effective);
                    std::string w8_reason_str = w8_res.reason;
                    if (w8_res.effective != ink::MgW8RouteMode::Off) {
                        ink::MgSuffixConfig scfg;
                        scfg.upstream_compat = true;
                        scfg.max_width = w8_res.max_w;
                        if (!w8_route.init(w8_res.effective, w8_res.max_w, engram_cfg, scfg,
                                           ink::mg_w8_calibrated(mgmodel.startup_diagnostics(), eff_cfg_k,
                                                                 w8_res.effective))) {
                            w8_eff_str = "off";
                            w8_reason_str = ink::mg_w8_init_failure(w8_res.effective);
                        }
                    }
                    if (w8_env.mode == ink::MgW8RouteMode::Edit && !w8_route.active()) {
                        fprintf(stderr, "[warpgrid] WARPGRID_MG_W8_ROUTE=edit disabled (%s)\n", w8_reason_str.c_str());
                    }
                    emit_startup_jsonl(jf, eff_run_id,
                                       ink::mg_lookup_mode_name(lookup_env.mode),
                                       lookup_eff_str,
                                       lookup_reason_str,
                                       ink::mg_w8_route_mode_name(w8_env.mode),
                                       w8_eff_str,
                                       w8_reason_str,
                                       w8_res.max_w);
                    auto ensure_trace_manifest = [&]() {
                        if (manifest_written || trace_mode == ink::MgLookupTraceMode::Off || trace_dir.empty()) return;
                        std::error_code ec;
                        std::filesystem::create_directories(trace_dir, ec);
                        if (trace_mode == ink::MgLookupTraceMode::Replay) {
                            std::filesystem::create_directories(trace_dir + "/token_streams", ec);
                        }
                        if (bin_sha_cached.empty()) bin_sha_cached = wg_self_exe_sha256();
                        const auto sd = mgmodel.startup_diagnostics();
                        ink::RuntimeProfile rp;
                        mgmodel.fill_runtime_profile(rp);
                        const bool is_dirty = (std::strstr(WARPGRID_VERSION, "dirty") != nullptr);
                        const std::string model_rev = wg_sha256_file_hex(model_dir + "/config.json");
                        const std::string asst_rev = dflash2_dir.empty() ? "" : wg_sha256_file_hex(dflash2_dir + "/config.json");
                        const std::string tok_rev = wg_sha256_file_hex(model_dir + "/tokenizer.json");
                        const std::string model_id = std::filesystem::path(model_dir).filename().string();
                        const std::string asst_id = dflash2_dir.empty() ? "" : std::filesystem::path(dflash2_dir).filename().string();
                        const bool raw_prompt_ok = (std::getenv("WARPGRID_MG_MANIFEST_RAW_PROMPT") &&
                                                    std::strcmp(std::getenv("WARPGRID_MG_MANIFEST_RAW_PROMPT"), "1") == 0);
                        std::ostringstream m_ss;
                        m_ss << "{"
                             << "\"schema_version\":\"e22.v1\""
                             << ",\"run_id\":\"" << wg_json_escape(eff_run_id) << "\""
                             << ",\"variant\":" << (bench_variant.empty() ? "null" : ("\"" + wg_json_escape(bench_variant) + "\""))
                             << ",\"git_sha\":\"" << wg_json_escape(WARPGRID_VERSION) << "\""
                             << ",\"dirty\":" << (is_dirty ? "true" : "false")
                             << ",\"binary_sha\":\"" << wg_json_escape(bin_sha_cached) << "\""
                             << ",\"model_id\":\"" << wg_json_escape(model_id) << "\""
                             << ",\"model_revision\":" << (model_rev.empty() ? "null" : ("\"" + model_rev + "\""))
                             << ",\"assistant_id\":" << (asst_id.empty() ? "null" : ("\"" + wg_json_escape(asst_id) + "\""))
                             << ",\"assistant_revision\":" << (asst_rev.empty() ? "null" : ("\"" + asst_rev + "\""))
                             << ",\"tokenizer_revision\":" << (tok_rev.empty() ? "null" : ("\"" + tok_rev + "\""))
                             << ",\"prompt_tokens\":" << prompt_ids.size()
                             << ",\"prompt_sha256\":\"" << prompt_sha << "\""
                             << ",\"quant_format\":\"" << wg_json_escape(sd.quant_format) << "\""
                             << ",\"os\":\"" << wg_json_escape(wg_macos_os_string()) << "\""
                             << ",\"gpu\":\"" << wg_json_escape(rp.gpu_name) << "\""
                             << ",\"metal_std\":\"" << (sd.metal4_lib ? "metal4.0" : "metal3.1") << "\""
                             << ",\"opt_profile_req\":\"" << wg_json_escape(sd.opt_profile_req) << "\""
                             << ",\"opt_profile\":\"" << wg_json_escape(sd.opt_profile) << "\""
                             << ",\"seed\":0"
                             << ",\"warm_or_cold\":\"" << (bench_warmup > 0 ? "warm" : "cold") << "\""
                             << ",\"execution_order\":{\"warmup\":" << bench_warmup << ",\"repeats\":" << bench_repeats
                             << ",\"pair_id\":" << bench_pair_id << "}"
                             << ",\"flags\":{\"draft_k\":" << mgmodel.draft_k
                             << ",\"effective_k\":" << eff_cfg_k
                             << ",\"dflash2_loaded\":" << (mgmodel.df2.loaded ? "true" : "false")
                             << ",\"df2_fusion\":\"" << wg_json_escape(sd.df2_fusion) << "\""
                             << ",\"packed_unpack\":\"" << wg_json_escape(sd.packed_unpack) << "\""
                             << ",\"int4_fast\":\"" << wg_json_escape(sd.int4_fast) << "\""
                             << ",\"verify_v2\":\"" << wg_json_escape(sd.verify_v2) << "\""
                             << ",\"gpu_df2_verify\":\"" << wg_json_escape(sd.gpu_df2_verify) << "\""
                             << ",\"tree_req\":\"" << ink::mg_tree_mode_name(tree_cfg.requested) << "\""
                             << ",\"tree_eff\":\"" << ink::mg_tree_mode_name(tree_cfg.effective) << "\""
                             << ",\"tree_reason\":\"" << tree_cfg.reason << "\""
                             << ",\"tree_nodes\":" << tree_cfg.nodes
                             << ",\"tree_trace\":" << (tree_cfg.trace ? "true" : "false")
                             << ",\"tree_gpu_walk\":" << (tree_cfg.gpu_walk ? "true" : "false")
                             << ",\"tree_scratch_bytes\":" << tree_cfg.scratch_bytes
                             << ",\"canonical_gqa\":" << (sd.canonical_gqa ? "true" : "false")
                             << (std::getenv("WARPGRID_MG_EIGHT_ROW")
                                    ? (sd.eight_row ? ",\"eight_row\":true" : ",\"eight_row\":false") : "")
                             << ",\"target_verify_capacity\":" << mgmodel.target_verify_capacity
                             << ",\"lookup_req\":\"" << wg_json_escape(ink::mg_lookup_mode_name(lookup_env.mode)) << "\""
                             << ",\"lookup_eff\":\"" << wg_json_escape(lookup_eff_str) << "\""
                             << ",\"lookup_reason\":\"" << wg_json_escape(lookup_reason_str) << "\""
                             << ",\"lookup_trace\":\"" << wg_json_escape(ink::mg_lookup_trace_mode_name(trace_mode)) << "\""
                             << ",\"shadow_methods\":[";
                        {
                            bool first_sm = true;
                            auto add_sm = [&](bool en, const char* name) {
                                if (!en) return;
                                if (!first_sm) m_ss << ',';
                                first_sm = false;
                                m_ss << '"' << name << '"';
                            };
                            add_sm(do_ng_full, "ngram_full");
                            add_sm(do_ng_4x4, "ngram_4x4");
                            add_sm(do_prompt_only, "prompt_only");
                            add_sm(do_engram, "engram_top3");
                        }
                        m_ss << "]"
                             << ",\"prepack_eff\":\"" << wg_json_escape(sd.prepack_eff) << "\""
                             << ",\"diag_verify_only_k\":" << diag_verify_only_k
                             << ",\"env\":" << wg_warpgrid_env_json() << "}"
                             << ",\"command\":[";
                        for (int ai = 0; ai < argc; ++ai) {
                            if (ai) m_ss << ',';
                            if (!raw_prompt_ok && ai > 0 && std::strcmp(argv[ai - 1], "--prompt") == 0) {
                                m_ss << "\"<redacted>\"";
                            } else {
                                m_ss << '"' << wg_json_escape(argv[ai]) << '"';
                            }
                        }
                        m_ss << "]"
                             << ",\"engram_config\":{\"orders\":[4,8,16,32],\"max_k\":" << engram_cfg.max_k
                             << ",\"ring_capacity\":" << engram_cfg.ring_capacity
                             << ",\"max_index_bytes\":" << engram_cfg.max_index_bytes
                             << ",\"cooldown_strikes\":" << engram_cfg.cooldown_strikes
                             << ",\"cooldown_tokens\":" << engram_cfg.cooldown_tokens << "}"
                             << "}\n";
                        const std::string m_body = m_ss.str();
                        {
                            const std::string san = wg_sanitize_id(eff_run_id);
                            std::string m_run_path = trace_dir + "/manifest_" + san + ".json";
                            if (std::filesystem::exists(m_run_path, ec)) {
                                std::ifstream ex_in(m_run_path);
                                std::string ex_body((std::istreambuf_iterator<char>(ex_in)),
                                                    std::istreambuf_iterator<char>());
                                const std::string needle = "\"run_id\":\"" + wg_json_escape(eff_run_id) + "\"";
                                if (ex_body.find(needle) == std::string::npos) {
                                    const std::string h8 = wg_sha256_bytes_hex(eff_run_id.data(), eff_run_id.size()).substr(0, 8);
                                    m_run_path = trace_dir + "/manifest_" + san + "_" + h8 + ".json";
                                }
                            }
                            std::ofstream mf_run(m_run_path, std::ios::out | std::ios::trunc);
                            if (mf_run.is_open()) mf_run << m_body;
                        }
                        const std::string m_def = trace_dir + "/manifest.json";
                        if (!std::filesystem::exists(m_def, ec)) {
                            std::ofstream mf(m_def, std::ios::out | std::ios::trunc);
                            if (mf.is_open()) mf << m_body;
                        }
                        manifest_written = true;
                    };
                    auto emit_prop_json = [&](std::ostream& os, const ink::MgLookupProposal& p) {
                        os << "{\"hit\":" << (p.hit ? "true" : "false")
                           << ",\"source\":\"" << wg_json_escape(p.source) << "\""
                           << ",\"matched_n\":" << p.matched_n
                           << ",\"key_start\":" << p.key_start
                           << ",\"cont_pos\":" << p.cont_pos
                           << ",\"avail\":" << p.avail
                           << ",\"len\":" << p.len
                           << ",\"support\":" << p.support
                           << ",\"last_seen_pos\":" << p.last_seen_pos
                           << ",\"origin\":\"" << ink::mg_match_origin_name(p.origin) << "\""
                           << ",\"cooldown_active\":" << (p.cooldown_active ? "true" : "false")
                           << ",\"tokens\":";
                        wg_write_int32_array_json(os, p.tokens.data(), (size_t)std::max(0, p.len));
                        os << "}";
                    };
                    const char* tree_mode = std::getenv("WARPGRID_MG_W14_TREE");
                    const bool w14_shadow = tree_mode && std::string(tree_mode) == "shadow";
                    const bool tree_shadow = w14_shadow || tree_cfg.effective == ink::MgTreeMode::Shadow;
                    if (tree_mode && *tree_mode && !w14_shadow && std::string(tree_mode) != "off")
                        throw std::runtime_error("W14_TREE supports only off or shadow");
                    if (tree_shadow && (!jf.is_open() || !has_spec_loop))
                        throw std::runtime_error("DF2 shadow requires --bench-jsonl and speculation");
                    double warmup_ms = 0;
                    auto run_one_gen = [&](bool log_trial, int trial_idx, int pid) {
                        mgmodel.reset_cache(0);
                        mgmodel.spec_seed_history(0, nullptr, 0, true);
                        if (log_trial) mgmodel.begin_bench_trial(bench_trace_diag);
                        auto req_t0 = std::chrono::steady_clock::now();
                        auto tp0 = req_t0;
                        int32_t next_tok = mgmodel.forward_and_greedy(prompt_ids.data(), (int)prompt_ids.size(), 0, 0);
                        auto tp1 = std::chrono::steady_clock::now();
                        const int32_t first_gen_tok = next_tok;
                        int pos = (int)prompt_ids.size();
                        const int64_t prompt_len_i64 = (int64_t)prompt_ids.size();
                        std::vector<int32_t> gen_ids;
                        gen_ids.push_back(next_tok);

                        bool shadow_ok = shadow_active;
                        bool bypass_ok = active_bypass_mode;
                        int64_t index_build_ns = 0;
                        std::vector<int32_t> lookup_hist;
                        if (shadow_ok || bypass_ok) {
                            auto ti0 = std::chrono::steady_clock::now();
                            lookup_hist = prompt_ids;
                            if (need_engram_idx) engram_idx.build_from_prompt(prompt_ids.data(), (int)prompt_ids.size());
                            auto ti1 = std::chrono::steady_clock::now();
                            index_build_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(ti1 - ti0).count();
                        }
                        if (w8_route.active()) {
                            auto ti0 = std::chrono::steady_clock::now();
                            w8_route.reset_prompt(prompt_ids);
                            auto ti1 = std::chrono::steady_clock::now();
                            index_build_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(ti1 - ti0).count();
                        }
                        struct ShadowSummary {
                            int64_t rounds = 0;
                            int64_t ng_hits = 0, ng4_hits = 0, pr_hits = 0, eng1_hits = 0, eng3_hits = 0;
                            int64_t origin_prompt = 0, origin_gen = 0, origin_boundary = 0;
                            int64_t lookup_ns_sum = 0, lookup_ns_max = 0;
                            int64_t chained_rounds = 0, verify_only_rounds = 0, pending_commits = 0;
                            std::array<int64_t, 65> acc_hist{};
                            std::array<int64_t, 65> reject_hist{};
                        } ssum;
                        struct E22RoundRec {
                            int round_id = 0, pos = 0, kv_len = 0;
                            int requested_k = 0, drafted_k = 0, verify_k = 0;
                            int ctx_rem = 0, rem_out = 0;
                            const char* source = "df2_chained";
                            bool chained = false, pending_commit = false;
                            int accepted_prefix = 0, committed_kv = 0, emitted_new = 0;
                            int reject_index = -1; // -1 => null (full accept)
                            int32_t first_reject_target_id = -1;
                            int32_t anchor_id = -1;
                            std::array<int32_t, 64> draft_ids{};
                            std::array<int32_t, 64> verify_out_ids{};
                            bool has_shadow = false;
                            int matched_n = 0, support = 0;
                            int64_t lookup_ns = -1, route_ns = 0;
                            int64_t ngram_full_ns = -1, ngram_4x4_ns = -1, prompt_only_ns = -1;
                            int64_t engram_lookup_ns = -1, index_update_ns = -1, draft_ns = 0;
                            int64_t verify_only_ns = -1, chained_ns = -1;
                            int64_t commit_host_ns = 0, round_wall_ns = 0;
                            std::string stop_r = "none";
                            std::string fallback_r;
                            ink::MgLookupProposal p_ng, p_ng4, p_pr;
                            std::array<ink::MgLookupProposal, 3> p_eng{};
                            int n_eng = 0;
                        };
                        std::vector<E22RoundRec> e22_rounds;
                        const bool capture_e22_rounds = (e22_enabled && log_trial && trace_mode == ink::MgLookupTraceMode::Replay && !trace_dir.empty());

                        if (log_trial) mgmodel.mark_bench_decode_start();
                        auto td0 = std::chrono::steady_clock::now();
                        int gen_steps = 0;
                        int spec_rounds = 0;
                        int spec_accepted = 0;
                        int scalar_fallbacks = 0;
                        std::string stop_reason = "length";
                        std::string trial_fallback_note = engram_init_failed ? "engram_init_failed"
                            : (w8_env.mode != ink::MgW8RouteMode::Off && !w8_route.active() ? w8_reason_str : "");
                        struct RoundRec {
                            int planned_k, draft_k, verify_k, verify_m, accepted, committed, emitted;
                            double draft_ms, verify_ms, commit_ms, round_ms;
                            std::string stop_r;
                            const char* source;
                            int64_t lookup_ns;
                            int tree_depth, tree_branches, tree_nonfirst;
                        };
                        std::vector<RoundRec> rounds;
                        if (has_spec_loop) {
                            mgmodel.commit_dspark_context((int)prompt_ids.size(), 0, 0, 0);
                            const int cfg_k = eff_cfg_k;
                            const auto pol_parsed = ink::muse_glimmer_parse_spec_policy_env(std::getenv("WARPGRID_MG_SPEC_POLICY"));
                            const auto pol_raw = (ink::MgSpecPolicy)pol_parsed.mode;
                            const bool is_fixed = (pol_raw == ink::MgSpecPolicy::Fixed || pol_raw == ink::MgSpecPolicy::Auto);
                            const bool use_vcap = (pol_raw == ink::MgSpecPolicy::VcapOnly || pol_raw == ink::MgSpecPolicy::Both);
                            const bool use_dctrl = (pol_raw == ink::MgSpecPolicy::DraftOnly || pol_raw == ink::MgSpecPolicy::Both);
                            ink::MgM3SpecCostModel m3_cost;
                            ink::MgM3DraftLengthController dctrl;
                            dctrl.reset(std::min(cfg_k, 7));
                            const size_t w8_buf_cap = (size_t)std::max(cfg_k, w8_route.active() ? (w8_route.max_w() - 1) : 0);
                            std::vector<int32_t> drafts(w8_buf_cap);
                            std::vector<ink::DraftTokenDist> q_dists((size_t)cfg_k);
                            std::vector<float> confs((size_t)cfg_k);
                            std::vector<int32_t> vin(w8_buf_cap + 1u);
                            std::vector<int32_t> vout(w8_buf_cap + 1u);
                            while (gen_steps + 1 < bench_tokens) {
                                if (tok.is_stop_token(next_tok)) { stop_reason = "eos"; break; }
                                const int rem_out = std::max(1, bench_tokens - (gen_steps + 1));
                                const int ctx_rem = std::max(0, mgmodel.max_seq_len - pos - 1);
                                const int planned_dk = is_fixed
                                    ? std::min(cfg_k, std::max(0, ctx_rem))
                                    : (use_dctrl
                                           ? dctrl.select_draft_k(cfg_k, rem_out, ctx_rem, mgmodel.df2.block_size, ink::kMaxDraftTokens - 1)
                                           : ink::mg_m3_clamp_adaptive_k(cfg_k, rem_out, ctx_rem, mgmodel.df2.block_size, ink::kMaxDraftTokens - 1));
                                const int cur_dk = ink::mg_round_candidates(planned_dk, rem_out, mgmodel.max_seq_len - pos);
                                if (cur_dk <= 0) {
                                    if (pos >= mgmodel.max_seq_len) break;
                                    next_tok = mgmodel.forward_and_greedy(&next_tok, 1, pos, 0);
                                    mgmodel.commit_dspark_context(1, pos++, 0, 0);
                                    ++scalar_fallbacks;
                                    gen_ids.push_back(next_tok);
                                    ++gen_steps;
                                    if (tok.is_stop_token(next_tok)) stop_reason = "eos";
                                    continue;
                                }
                                const int32_t round_anchor = next_tok;
                                auto tr0 = std::chrono::steady_clock::now();

                                int64_t r_lookup_ns = -1;
                                int64_t r_ng_full_ns = -1, r_ng_4x4_ns = -1, r_pr_only_ns = -1;
                                int64_t r_eng_ns = -1, r_upd_ns = -1, r_draft_ns = 0;
                                bool r_has_shadow = false;
                                bool r_anchor_appended_inflight = false;
                                bool used_bypass = false;
                                bool used_engram_bypass = false;
                                ink::MgW8RoundDecision w8_dec{};
                                ink::MgLookupProposal active_prop;
                                bool had_pending = false;
                                ink::MgLookupProposal p_ng, p_ng4, p_pr;
                                std::array<ink::MgLookupProposal, 3> p_eng{};
                                int n_eng = 0;
                                std::string r_fallback;
                                auto run_shadow_lookups = [&]() {
                                    if (detail_timing) {
                                        auto t0 = std::chrono::steady_clock::now();
                                        if (do_ng_full) p_ng = ink::mg_lookup_ngram_full(lookup_hist, round_anchor, cur_dk, 2, 4, 1, prompt_len_i64);
                                        auto t1 = std::chrono::steady_clock::now();
                                        if (do_ng_4x4) p_ng4 = ink::mg_lookup_ngram_full(lookup_hist, round_anchor, cur_dk, 4, 4, 4, prompt_len_i64);
                                        auto t2 = std::chrono::steady_clock::now();
                                        if (do_prompt_only) p_pr = ink::mg_lookup_prompt_only(lookup_hist, prompt_len_i64, round_anchor, cur_dk, 2, 4, 1);
                                        auto t3 = std::chrono::steady_clock::now();
                                        if (do_engram) n_eng = engram_idx.lookup_top3(round_anchor, cur_dk, p_eng.data(), 3, false);
                                        auto t4 = std::chrono::steady_clock::now();
                                        if (do_ng_full) r_ng_full_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
                                        if (do_ng_4x4) r_ng_4x4_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count();
                                        if (do_prompt_only) r_pr_only_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2).count();
                                        if (do_engram) r_eng_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t4 - t3).count();
                                        r_lookup_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t4 - t0).count();
                                    } else {
                                        auto tl0 = std::chrono::steady_clock::now();
                                        if (do_ng_full) p_ng = ink::mg_lookup_ngram_full(lookup_hist, round_anchor, cur_dk, 2, 4, 1, prompt_len_i64);
                                        if (do_ng_4x4) p_ng4 = ink::mg_lookup_ngram_full(lookup_hist, round_anchor, cur_dk, 4, 4, 4, prompt_len_i64);
                                        if (do_prompt_only) p_pr = ink::mg_lookup_prompt_only(lookup_hist, prompt_len_i64, round_anchor, cur_dk, 2, 4, 1);
                                        if (do_engram) n_eng = engram_idx.lookup_top3(round_anchor, cur_dk, p_eng.data(), 3, false);
                                        auto tl1 = std::chrono::steady_clock::now();
                                        r_lookup_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(tl1 - tl0).count();
                                    }
                                    r_has_shadow = true;
                                };
                                bool defer_shadow_to_hook = false;
                                if (e22_enabled) {
                                    had_pending = mgmodel.has_pending_dspark_commit();
                                    if (shadow_ok) {
                                        if (lookup_hist.size() != (size_t)pos || (do_engram && engram_idx.end_pos() != (int64_t)pos)) {
                                            shadow_ok = false;
                                            r_fallback = "history_desync";
                                            trial_fallback_note = "history_desync";
                                        } else if (diag_verify_only_k == 0 && !use_vcap && mgmodel.df2.loaded &&
                                                   cur_dk >= 1 && cur_dk <= (int)drafts.size()) {
                                            defer_shadow_to_hook = true;
                                        } else {
                                            run_shadow_lookups();
                                        }
                                    } else if (bypass_ok && diag_verify_only_k == 0) {
                                        if (lookup_hist.size() != (size_t)pos ||
                                            (need_engram_idx && engram_idx.end_pos() != (int64_t)pos)) {
                                            bypass_ok = false;
                                            r_fallback = "history_desync";
                                            trial_fallback_note = "history_desync";
                                        } else {
                                            auto check_gate = [&](const ink::MgLookupProposal& cand) {
                                                return cand.hit &&
                                                       cand.matched_n >= engram_gate.min_matched_n &&
                                                       cand.support >= engram_gate.min_support &&
                                                       cand.len >= engram_gate.min_cand_len &&
                                                       (!engram_gate.prompt_only || cand.origin == ink::MgMatchOrigin::Prompt);
                                            };
                                            if (lookup_res.effective == ink::MgLookupMode::Prompt ||
                                                lookup_res.effective == ink::MgLookupMode::Hybrid) {
                                                auto pc = ink::mg_lookup_prompt_only(
                                                    lookup_hist, prompt_len_i64, round_anchor, cur_dk, 2, 16, 1);
                                                if (check_gate(pc)) {
                                                    active_prop = pc;
                                                    used_bypass = true;
                                                    used_engram_bypass = false;
                                                }
                                            }
                                            if (!used_bypass &&
                                                (lookup_res.effective == ink::MgLookupMode::Dynamic ||
                                                 lookup_res.effective == ink::MgLookupMode::Hybrid)) {
                                                ink::MgLookupProposal ec;
                                                int ne = engram_idx.lookup_top3(round_anchor, cur_dk, &ec, 1, /*skip_cooldown=*/true);
                                                if (ne > 0 && check_gate(ec)) {
                                                    active_prop = ec;
                                                    used_bypass = true;
                                                    used_engram_bypass = true;
                                                }
                                            }
                                        }
                                    }
                                }

                                int nd = 0;
                                int vk = 0;
                                double draft_ms = 0.0;
                                double verify_ms = 0.0;
                                int64_t r_chained_ns = -1;
                                int64_t r_verify_only_ns = -1;
                                bool did_chained = false;
                                ink::MgTreeRound tree;
                                const char* r_source = "df2_chained";
                                auto te0 = e22_enabled ? std::chrono::steady_clock::now() : tr0;

                                if (w8_route.active() && !used_bypass && diag_verify_only_k == 0) {
                                    const int model_max_vw = mgmodel.target_verify_capacity;
                                    w8_dec = w8_route.select_round(
                                        round_anchor, ctx_rem, rem_out, model_max_vw,
                                        [&](int32_t t) { return tok.is_stop_token(t); }, pos, cur_dk);
                                    const int rows = std::max(mgmodel.max_batch_tokens, 16);
                                    const auto plan = ink::mg_history_plan(pos, mgmodel.max_seq_len, rem_out,
                                        w8_dec.verify_w, std::min(model_max_vw, (int)vin.size()), rows, rows,
                                        mgmodel.max_slots, [](int){ return false; }, w8_route.mode()); // no thinking bias
                                    if (w8_dec.use_cpu_verify && (!plan.allowed() ||
                                        w8_dec.verify_k != plan.physical_rows - 1)) w8_dec = {};
                                    if (w8_dec.use_cpu_verify) {
                                        used_bypass = true;
                                        vk = w8_dec.verify_k;
                                        nd = vk;
                                        for (int i = 0; i < vk; ++i) drafts[(size_t)i] = w8_dec.cand.tokens[(size_t)i];
                                        vin[0] = round_anchor;
                                        for (int i = 0; i < vk; ++i) vin[(size_t)(i + 1)] = drafts[(size_t)i];
                                        auto tr_v0 = std::chrono::steady_clock::now();
                                        mgmodel.forward_verify_greedy(vin.data(), vk + 1, pos, vout.data(), 0);
                                        auto tr_v1 = std::chrono::steady_clock::now();
                                        verify_ms = std::chrono::duration<double, std::milli>(tr_v1 - tr_v0).count();
                                        r_verify_only_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(tr_v1 - tr_v0).count();
                                        r_source = (w8_dec.cand.primary_source == ink::MgW8PrimarySource::Suffix)
                                            ? "w8_suffix" : "w8_engram";
                                    }
                                }

                                if (used_bypass && !w8_dec.use_cpu_verify) {
                                    vk = std::min({active_prop.len, cur_dk, ctx_rem, (int)drafts.size()});
                                    if (vk > 0) {
                                        for (int i = 0; i < vk; ++i) drafts[(size_t)i] = active_prop.tokens[(size_t)i];
                                        nd = vk;
                                        vin[0] = round_anchor;
                                        for (int i = 0; i < vk; ++i) vin[(size_t)(i + 1)] = drafts[(size_t)i];
                                        auto tr_v0 = std::chrono::steady_clock::now();
                                        mgmodel.forward_verify_greedy(vin.data(), vk + 1, pos, vout.data(), 0);
                                        auto tr_v1 = std::chrono::steady_clock::now();
                                        verify_ms = std::chrono::duration<double, std::milli>(tr_v1 - tr_v0).count();
                                        r_verify_only_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(tr_v1 - tr_v0).count();
                                        r_source = used_engram_bypass ? "engram_bypass" : "prompt_bypass";
                                    } else {
                                        used_bypass = false;
                                    }
                                }
                                if (!used_bypass && diag_verify_only_k > 0 && mgmodel.df2.loaded) {
                                    const int dvk = std::min({diag_verify_only_k, cur_dk, (int)drafts.size(), ctx_rem});
                                    if (dvk > 0) {
                                        for (int i = 0; i < dvk; ++i) drafts[(size_t)i] = round_anchor;
                                        nd = dvk;
                                        vk = dvk;
                                        vin[0] = round_anchor;
                                        for (int i = 0; i < vk; ++i) vin[(size_t)(i + 1)] = drafts[(size_t)i];
                                        auto tr_v0 = std::chrono::steady_clock::now();
                                        mgmodel.forward_verify_greedy(vin.data(), vk + 1, pos, vout.data(), 0);
                                        auto tr_v1 = std::chrono::steady_clock::now();
                                        verify_ms = std::chrono::duration<double, std::milli>(tr_v1 - tr_v0).count();
                                        r_verify_only_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(tr_v1 - tr_v0).count();
                                        r_source = "verify_only_diag";
                                    }
                                } else if (!used_bypass) {
                                    if (!use_vcap && mgmodel.df2.loaded && cur_dk >= 1 && cur_dk <= (int)drafts.size()) {
                                        if (defer_shadow_to_hook) {
                                            mgmodel.set_inflight_hook([&]() { run_shadow_lookups(); });
                                        } else if (bypass_ok && need_engram_idx) {
                                            mgmodel.set_inflight_hook([&]() {
                                                engram_idx.append_token(round_anchor);
                                                r_anchor_appended_inflight = true;
                                            });
                                        }
                                        if (tree_cfg.active() && !e22_enabled && !w8_route.active() &&
                                            mgmodel.run_df2_tree_round(round_anchor, pos, cur_dk, rem_out, 0, tree)) {
                                            nd = cur_dk;
                                            vk = tree.rows - 1;
                                            did_chained = true;
                                            std::copy_n(tree.input.begin() + 1, tree.accepted(), drafts.begin());
                                            vout[size_t(tree.accepted())] = tree.next();
                                            r_source = tree.source;
                                            verify_ms = std::chrono::duration<double, std::milli>(
                                                std::chrono::steady_clock::now() - te0).count();
                                            if (tree_cfg.trace && log_trial)
                                                jf << "{\"type\":\"tree_trace\",\"trial_idx\":" << trial_idx
                                                   << ",\"round_idx\":" << rounds.size()
                                                   << mgmodel.df2_tree_trace_json() << "}\n";
                                        } else if (mgmodel.draft_and_verify_greedy_round(
                                                       round_anchor, pos, cur_dk, drafts.data(), vout.data(), 0)) {
                                            nd = cur_dk;
                                            vk = cur_dk;
                                            did_chained = true;
                                            auto tr_c = std::chrono::steady_clock::now();
                                            verify_ms = std::chrono::duration<double, std::milli>(tr_c - te0).count();
                                            if (e22_enabled) {
                                                r_chained_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(tr_c - te0).count();
                                            }
                                            if (tree_shadow && log_trial) {
                                                jf << "{\"type\":\"tree_shadow\",\"trial_idx\":" << trial_idx
                                                   << ",\"round_idx\":" << rounds.size() << ",\"pos\":" << pos
                                                   << ",\"offset\":" << gen_ids.size()
                                                   << ",\"remaining\":" << bench_tokens - (int)gen_ids.size()
                                                   << mgmodel.df2_shadow_json(round_anchor, nd, drafts.data(),
                                                        [&](int32_t id) { return tok.is_stop_token(id); })
                                                   << "}\n";
                                            }
                                            r_source = "df2_chained";
                                        } else {
                                            mgmodel.set_inflight_hook(nullptr);
                                            if (defer_shadow_to_hook) run_shadow_lookups();
                                        }
                                    }
                                    if (!did_chained) {
                                        r_source = "df2_fallback";
                                        if (mgmodel.df2.loaded && use_vcap) {
                                            mgmodel.draft_tokens(round_anchor, pos, cur_dk, drafts.data(), 0, nullptr, q_dists.data());
                                            nd = std::min(cur_dk, std::max(1, mgmodel.df2.block_size - 1));
                                        } else {
                                            nd = mgmodel.try_draft_tokens(round_anchor, pos, cur_dk, drafts.data(), 0);
                                        }
                                        auto tr_d1 = std::chrono::steady_clock::now();
                                        r_draft_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(tr_d1 - te0).count();
                                        draft_ms = (double)r_draft_ns / 1e6;
                                        if (nd <= 0) {
                                            ++scalar_fallbacks;
                                            next_tok = mgmodel.forward_and_greedy(&next_tok, 1, pos, 0);
                                            mgmodel.commit_dspark_context(1, pos, 0, 0);
                                            if (shadow_ok || bypass_ok) {
                                                lookup_hist.push_back(round_anchor);
                                                if (need_engram_idx && !r_anchor_appended_inflight) {
                                                    engram_idx.append_token(round_anchor);
                                                }
                                            }
                                            pos += 1;
                                            gen_ids.push_back(next_tok);
                                            ++gen_steps;
                                            continue;
                                        }
                                        vk = nd;
                                        if (mgmodel.df2.loaded && use_vcap && nd > 1) {
                                            for (int i = 0; i < nd; ++i) confs[(size_t)i] = q_dists[(size_t)i].pre_conf;
                                            vk = ink::mg_m3_select_verify_k(nd, rem_out, ctx_rem, confs.data(), pos, m3_cost);
                                        }
                                        vin[0] = round_anchor;
                                        for (int i = 0; i < vk; ++i) vin[(size_t)(i + 1)] = drafts[(size_t)i];
                                        auto tr_v0 = std::chrono::steady_clock::now();
                                        mgmodel.forward_verify_greedy(vin.data(), vk + 1, pos, vout.data(), 0);
                                        auto tr_v1 = std::chrono::steady_clock::now();
                                        verify_ms = std::chrono::duration<double, std::milli>(tr_v1 - tr_v0).count();
                                        if (e22_enabled) {
                                            r_verify_only_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(tr_v1 - tr_v0).count();
                                        }
                                    }
                                }
                                int acc = tree.accepted();
                                if (!tree.rows)
                                    while (acc < vk && vout[(size_t)acc] == drafts[(size_t)acc]) ++acc;
                                auto tr_c0 = std::chrono::steady_clock::now();
                                const auto extent = ink::mg_draft_commit(drafts.data(), acc, vout[(size_t)acc], rem_out,
                                    [&](int32_t id) { return tok.is_stop_token(id); });
                                acc = extent.accepted;
                                const int emitted_kv = extent.emitted;
                                if (!tree.rows) {
                                    mgmodel.rollback_conv_states(emitted_kv, 0);
                                    mgmodel.commit_dspark_context(emitted_kv, pos, 0, 0);
                                } else if (emitted_kv != tree.count) {
                                    throw std::logic_error("Tree DF2 commit length mismatch");
                                }
                                auto tr_c1 = std::chrono::steady_clock::now();
                                const double commit_ms = std::chrono::duration<double, std::milli>(tr_c1 - tr_c0).count();
                                const int64_t r_commit_ns = e22_enabled
                                    ? std::chrono::duration_cast<std::chrono::nanoseconds>(tr_c1 - tr_c0).count()
                                    : 0;
                                if (shadow_ok || bypass_ok) {
                                    // Append committed inputs ONLY: anchor + drafts[0..acc-1].
                                    // Never append rejected drafts or next round's anchor (vout[acc]).
                                    auto tu0 = detail_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                                    if (used_engram_bypass) {
                                        engram_idx.record_outcome(active_prop, acc, (int64_t)(pos + emitted_kv));
                                    }
                                    lookup_hist.push_back(round_anchor);
                                    if (need_engram_idx && !r_anchor_appended_inflight) {
                                        engram_idx.append_token(round_anchor);
                                    }
                                    for (int i = 0; i < emitted_kv - 1; ++i) {
                                        lookup_hist.push_back(drafts[(size_t)i]);
                                        if (need_engram_idx) engram_idx.append_token(drafts[(size_t)i]);
                                    }
                                    if (detail_timing) {
                                        auto tu1 = std::chrono::steady_clock::now();
                                        r_upd_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(tu1 - tu0).count();
                                    }
                                }
                                const int round_id_cur = spec_rounds;
                                ++spec_rounds;
                                spec_accepted += acc;
                                int kept = 0;
                                std::string rstop = "none";
                                for (int i = 0; i < acc && gen_steps + 1 < bench_tokens; ++i) {
                                    int32_t dt = drafts[(size_t)i];
                                    gen_ids.push_back(dt);
                                    ++gen_steps;
                                    ++kept;
                                    if (tok.is_stop_token(dt)) { next_tok = dt; rstop = "eos"; stop_reason = "eos"; break; }
                                }
                                bool broke_eos = tok.is_stop_token(next_tok);
                                if (!broke_eos) {
                                    next_tok = vout[(size_t)acc];
                                    if (gen_steps + 1 < bench_tokens) {
                                        gen_ids.push_back(next_tok);
                                        ++gen_steps;
                                        ++kept;
                                    }
                                    broke_eos = tok.is_stop_token(next_tok);
                                }
                                if (w8_route.active()) {
                                    const bool has_na = (!broke_eos && gen_steps + 1 < bench_tokens);
                                    w8_route.commit_round(round_anchor, drafts.data(), acc, emitted_kv,
                                                          has_na, next_tok, (int64_t)(pos + emitted_kv), w8_dec,
                                                          std::chrono::duration<double, std::milli>(tr_c1 - tr0).count());
                                }
                                auto tr1 = std::chrono::steady_clock::now();
                                const double round_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
                                if (use_dctrl) dctrl.observe(cur_dk, vk, acc, kept, round_ms, cfg_k, m3_cost, pos);
                                if (e22_enabled && log_trial) {
                                    ++ssum.rounds;
                                    if (p_ng.hit) {
                                        ++ssum.ng_hits;
                                        if (p_ng.origin == ink::MgMatchOrigin::Prompt) ++ssum.origin_prompt;
                                        else if (p_ng.origin == ink::MgMatchOrigin::Generated) ++ssum.origin_gen;
                                        else if (p_ng.origin == ink::MgMatchOrigin::Boundary) ++ssum.origin_boundary;
                                    }
                                    if (p_ng4.hit) ++ssum.ng4_hits;
                                    if (p_pr.hit) ++ssum.pr_hits;
                                    if (n_eng > 0) ++ssum.eng1_hits;
                                    if (n_eng > 0) ++ssum.eng3_hits;
                                    if (r_lookup_ns >= 0) {
                                        ssum.lookup_ns_sum += r_lookup_ns;
                                        ssum.lookup_ns_max = std::max(ssum.lookup_ns_max, r_lookup_ns);
                                    }
                                    if (did_chained) ++ssum.chained_rounds;
                                    else ++ssum.verify_only_rounds;
                                    if (had_pending) ++ssum.pending_commits;
                                    ssum.acc_hist[(size_t)std::clamp(acc, 0, 64)]++;
                                    if (acc < vk) ssum.reject_hist[(size_t)std::clamp(acc, 0, 64)]++;
                                    if (capture_e22_rounds) {
                                        E22RoundRec er;
                                        er.round_id = round_id_cur;
                                        er.pos = pos;
                                        er.kv_len = pos;
                                        er.requested_k = cur_dk;
                                        er.drafted_k = nd;
                                        er.verify_k = vk;
                                        er.ctx_rem = ctx_rem;
                                        er.rem_out = rem_out;
                                        er.source = r_source;
                                        er.chained = did_chained;
                                        er.pending_commit = had_pending;
                                        er.accepted_prefix = acc;
                                        er.committed_kv = emitted_kv;
                                        er.emitted_new = kept;
                                        er.reject_index = (acc < vk) ? acc : -1;
                                        er.first_reject_target_id = (acc < vk) ? vout[(size_t)acc] : -1;
                                        er.anchor_id = round_anchor;
                                        for (int i = 0; i < std::min(vk, 64); ++i) er.draft_ids[(size_t)i] = drafts[(size_t)i];
                                        for (int i = 0; i < std::min(vk + 1, 64); ++i) er.verify_out_ids[(size_t)i] = vout[(size_t)i];
                                        er.has_shadow = r_has_shadow;
                                        er.matched_n = w8_dec.use_cpu_verify ? w8_dec.cand.match_len : used_bypass ? active_prop.matched_n : 0;
                                        er.support = w8_dec.use_cpu_verify ? w8_dec.cand.support : used_bypass ? active_prop.support : 0;
                                        er.lookup_ns = r_lookup_ns;
                                        er.ngram_full_ns = r_ng_full_ns;
                                        er.ngram_4x4_ns = r_ng_4x4_ns;
                                        er.prompt_only_ns = r_pr_only_ns;
                                        er.engram_lookup_ns = r_eng_ns;
                                        er.index_update_ns = r_upd_ns;
                                        er.draft_ns = r_draft_ns;
                                        er.route_ns = 0;
                                        er.verify_only_ns = r_verify_only_ns;
                                        er.chained_ns = r_chained_ns;
                                        er.commit_host_ns = r_commit_ns;
                                        er.round_wall_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(tr1 - tr0).count();
                                        er.stop_r = rstop;
                                        er.fallback_r = r_fallback;
                                        er.p_ng = p_ng;
                                        er.p_ng4 = p_ng4;
                                        er.p_pr = p_pr;
                                        er.p_eng = p_eng;
                                        er.n_eng = n_eng;
                                        e22_rounds.push_back(std::move(er));
                                    }
                                }
                                pos += emitted_kv;
                                if (broke_eos) rstop = stop_reason = "eos";
                                else if (gen_steps + 1 >= bench_tokens) rstop = "length";
                                if (log_trial) rounds.push_back({planned_dk, cur_dk, vk, vk + 1, acc, emitted_kv, kept, draft_ms, verify_ms, commit_ms, round_ms, rstop, r_source, w8_dec.lookup_ns,
                                                                   tree.depth, tree.branches, tree.nonfirst});
                                if (broke_eos) break;
                            }
                        } else {
                            for (int step = 1; step < bench_tokens; ++step) {
                                if (tok.is_stop_token(next_tok)) { stop_reason = "eos"; break; }
                                next_tok = mgmodel.forward_and_greedy(&next_tok, 1, pos++, 0);
                                gen_ids.push_back(next_tok);
                                ++gen_steps;
                            }
                        }
                        auto td1 = std::chrono::steady_clock::now();
                        if (!log_trial) return;
                        if (tree_shadow) {
                            jf << "{\"type\":\"tree_truth\",\"trial_idx\":" << trial_idx << ",\"ids\":";
                            wg_write_int32_array_json(jf, gen_ids.data(), gen_ids.size());
                            jf << "}\n";
                        }
                        mgmodel.flush_pending_dspark_commit();
                        auto td_flush = std::chrono::steady_clock::now();
                        auto req_t1 = td_flush;
                        const auto diag = mgmodel.end_bench_trial();
                        // The plain loop checks the previous token only while budget remains.
                        // This also covers a one-token budget whose prefill prediction is EOS.
                        if (tok.is_stop_token(gen_ids.back())) stop_reason = "eos";
                        const int64_t p_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(tp1 - tp0).count();
                        const int64_t d_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(td1 - td0).count();
                        const int64_t flush_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(td_flush - td1).count();
                        const int64_t req_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(req_t1 - req_t0).count();
                        const double p_ms = (double)p_ns / 1e6;
                        const double d_ms = (double)d_ns / 1e6;
                        const double tail_flush_ms = (double)flush_ns / 1e6;
                        const double idx_ms = (double)index_build_ns / 1e6;
                        const double req_ms = (double)req_ns / 1e6;
                        const double w_ms = p_ms + d_ms;
                        const std::string eff_trial_fallback = (!diag.fallback_reason.empty() && diag.fallback_reason != "none")
                            ? diag.fallback_reason
                            : (trial_fallback_note.empty() ? std::string("none") : trial_fallback_note);
                        const std::string out_sha = wg_sha256_bytes_hex(
                            gen_ids.data(), gen_ids.size() * sizeof(int32_t));
                        const std::string tuid = eff_run_id + ":" + case_id_s + ":p" + std::to_string(pid) + ":" +
                                                 (bench_variant.empty() ? "null" : bench_variant) + ":t" + std::to_string(trial_idx);
                        if (!bench_dump_tokens_dir.empty()) {
                            std::error_code ec;
                            std::filesystem::create_directories(bench_dump_tokens_dir, ec);
                            const std::string fn = wg_sanitize_id(eff_run_id + "_" + case_id_s + "_p" + std::to_string(pid) + "_" + (bench_variant.empty() ? "null" : bench_variant) + "_t" + std::to_string(trial_idx)) + ".json";
                            std::ofstream tf(bench_dump_tokens_dir + "/" + fn, std::ios::out | std::ios::trunc);
                            if (tf.is_open()) {
                                tf << "{\"trial_uid\":\"" << wg_json_escape(tuid) << "\""
                                   << ",\"prompt_sha256\":\"" << prompt_sha << "\""
                                   << ",\"output_sha256\":\"" << out_sha << "\""
                                   << ",\"prompt_ids\":";
                                wg_write_int32_array_json(tf, prompt_ids.data(), prompt_ids.size());
                                tf << ",\"gen_ids\":";
                                wg_write_int32_array_json(tf, gen_ids.data(), gen_ids.size());
                                tf << "}\n";
                            }
                        }
                        if (jf.is_open()) {
                            jf << "{\"type\":\"trial\""
                               << ",\"run_id\":\"" << wg_json_escape(eff_run_id) << "\""
                               << ",\"trial_uid\":\"" << wg_json_escape(tuid) << "\""
                               << ",\"pair_id\":" << pid
                               << ",\"variant\":" << (bench_variant.empty() ? "null" : ("\"" + wg_json_escape(bench_variant) + "\""))
                               << ",\"case_id\":\"" << wg_json_escape(case_id_s) << "\""
                               << ",\"trial_idx\":" << trial_idx
                               << ",\"seed\":0"
                               << ",\"prompt_tokens\":" << prompt_ids.size()
                               << ",\"prompt_sha256\":\"" << prompt_sha << "\""
                               << ",\"output_sha256\":\"" << out_sha << "\""
                               << ",\"first_token\":" << first_gen_tok
                               << ",\"cached_tokens\":0"
                               << ",\"chunk\":" << mgmodel.max_batch_tokens
                               << ",\"slots\":" << mgmodel.max_slots
                               << ",\"phase\":\"gen\""
                               << ",\"wall_ms\":" << w_ms
                               << ",\"index_build_ms\":" << idx_ms
                               << ",\"warmup_ms\":" << warmup_ms
                               << ",\"request_total_ms\":" << req_ms
                               << ",\"ttft_ms\":" << p_ms
                               << ",\"decode_ms\":" << d_ms
                               << ",\"tail_flush_ms\":" << tail_flush_ms
                               << ",\"emitted\":" << gen_steps
                               << ",\"scalar_fallbacks\":" << scalar_fallbacks
                               << ",\"spec_rounds\":" << spec_rounds
                               << ",\"mean_accepted\":" << (spec_rounds > 0 ? (double)spec_accepted / (double)spec_rounds : 0.0)
                               << ",\"stop_reason\":\"" << stop_reason << "\""
                               << ",\"fallback_reason\":\"" << wg_json_escape(eff_trial_fallback) << "\""
                               << "}\n";
                            emit_diag_jsonl(jf, eff_run_id, pid, case_id_s, trial_idx, diag,
                                            has_spec_loop ? (eff_cfg_k + 1) : 1, pos,
                                            w8_route.active() ? &w8_route.stats() : nullptr);
                            size_t round_idx = 0;
                            for (const auto& rr : rounds) {
                                jf << "{\"type\":\"spec_round\""
                                   << ",\"round_idx\":" << round_idx++
                                   << ",\"run_id\":\"" << wg_json_escape(eff_run_id) << "\""
                                   << ",\"pair_id\":" << pid
                                   << ",\"variant\":" << (bench_variant.empty() ? "null" : ("\"" + wg_json_escape(bench_variant) + "\""))
                                   << ",\"case_id\":\"" << wg_json_escape(case_id_s) << "\""
                                   << ",\"trial_idx\":" << trial_idx
                                   << ",\"planned_k\":" << rr.planned_k
                                   << ",\"draft_k\":" << rr.draft_k
                                   << ",\"source\":\"" << rr.source << "\""
                                   << ",\"tree_reason\":\"" << (rr.tree_depth ? "ok" : tree_cfg.active()
                                       ? (rr.draft_k < 7 ? "tail" : "route") : tree_cfg.reason) << "\""
                                   << ",\"tree_nodes\":" << (rr.tree_depth ? tree_cfg.nodes : 0)
                                   << ",\"tree_depth\":" << rr.tree_depth
                                   << ",\"tree_branches\":" << rr.tree_branches
                                   << ",\"tree_nonfirst\":" << rr.tree_nonfirst
                                   << ",\"accepted_edges\":" << std::max(0, rr.committed - 1)
                                   << ",\"path_count\":" << rr.committed
                                   << ",\"kv_rows\":" << (rr.tree_depth ? rr.committed : rr.verify_m)
                                   << ",\"w8_lookup_ns\":" << rr.lookup_ns
                                   << ",\"verify_k\":" << rr.verify_k
                                   << ",\"verify_m\":" << rr.verify_m
                                   << ",\"accepted\":" << rr.accepted
                                   << ",\"committed_inputs\":" << rr.committed
                                   << ",\"emitted\":" << rr.emitted
                                   << ",\"draft_ms\":" << rr.draft_ms
                                   << ",\"verify_ms\":" << rr.verify_ms
                                   << ",\"commit_ms\":" << rr.commit_ms
                                   << ",\"wall_ms\":" << rr.round_ms
                                   << ",\"round_ms\":" << rr.round_ms
                                   << ",\"stop_reason\":\"" << rr.stop_r << "\""
                                   << "}\n";
                            }
                            jf.flush();
                        }
                        if (e22_enabled && trace_mode != ink::MgLookupTraceMode::Off && !trace_dir.empty()) {
                            ensure_trace_manifest();
                            const std::string req_id = wg_sanitize_id(eff_run_id + "_" + case_id_s + "_p" + std::to_string(pid) + "_t" + std::to_string(trial_idx));
                            const uint64_t rss_bytes = wg_peak_rss_bytes();
                            const uint64_t peak_bytes = std::max<uint64_t>(diag.current_allocated_bytes, rss_bytes);
                            std::ofstream rqf(trace_dir + "/requests.jsonl", std::ios::out | std::ios::app);
                            if (rqf.is_open()) {
                                rqf << "{\"schema_version\":\"e22.v1\""
                                    << ",\"run_id\":\"" << wg_json_escape(eff_run_id) << "\""
                                    << ",\"request_id\":\"" << wg_json_escape(req_id) << "\""
                                    << ",\"pair_id\":" << pid
                                    << ",\"trial_idx\":" << trial_idx
                                    << ",\"variant\":" << (bench_variant.empty() ? "null" : ("\"" + wg_json_escape(bench_variant) + "\""))
                                    << ",\"case_id\":\"" << wg_json_escape(case_id_s) << "\""
                                    << ",\"seed\":0"
                                    << ",\"warm\":" << (bench_warmup > 0 ? "true" : "false")
                                    << ",\"prompt_len\":" << prompt_ids.size()
                                    << ",\"max_tokens\":" << bench_tokens
                                    << ",\"emitted_new\":" << gen_steps
                                    << ",\"gen_ids_len\":" << gen_ids.size()
                                    << ",\"prompt_sha256\":\"" << prompt_sha << "\""
                                    << ",\"token_sha256\":\"" << out_sha << "\""
                                    << ",\"stop_reason\":\"" << stop_reason << "\""
                                    << ",\"ttft_ms\":" << p_ms
                                    << ",\"ttft_ns\":" << p_ns
                                    << ",\"decode_wall_ns\":" << d_ns
                                    << ",\"total_wall_ns\":" << (p_ns + index_build_ns + d_ns)
                                    << ",\"index_build_ns\":" << index_build_ns
                                    << ",\"index_allocated_bytes\":" << engram_idx.allocated_bytes()
                                    << ",\"index_evictions\":" << engram_idx.evictions()
                                    << ",\"current_allocated_bytes\":" << diag.current_allocated_bytes
                                    << ",\"rss_max_bytes\":" << rss_bytes
                                    << ",\"peak_bytes\":" << peak_bytes
                                    << ",\"spec_rounds\":" << spec_rounds
                                    << ",\"mean_accepted\":" << (spec_rounds > 0 ? (double)spec_accepted / (double)spec_rounds : 0.0)
                                    << ",\"fallback_reason\":\"" << wg_json_escape(trial_fallback_note.empty() ? diag.fallback_reason : trial_fallback_note) << "\""
                                    << ",\"lookup_req\":\"" << ink::mg_lookup_mode_name(lookup_env.mode) << "\""
                                    << ",\"lookup_eff\":\"" << ink::mg_lookup_mode_name(lookup_res.effective) << "\""
                                    << ",\"lookup_reason\":\"" << wg_json_escape(lookup_res.reason) << "\""
                                    << ",\"lookup_trace\":\"" << ink::mg_lookup_trace_mode_name(trace_mode) << "\""
                                    << ",\"diag_verify_only_k\":" << diag_verify_only_k
                                    << ",\"summary\":{\"rounds\":" << ssum.rounds
                                    << ",\"ng_hits\":" << ssum.ng_hits
                                    << ",\"ng4_hits\":" << ssum.ng4_hits
                                    << ",\"pr_hits\":" << ssum.pr_hits
                                    << ",\"eng1_hits\":" << ssum.eng1_hits
                                    << ",\"eng3_hits\":" << ssum.eng3_hits
                                    << ",\"origin_prompt\":" << ssum.origin_prompt
                                    << ",\"origin_gen\":" << ssum.origin_gen
                                    << ",\"origin_boundary\":" << ssum.origin_boundary
                                    << ",\"lookup_ns_sum\":" << ssum.lookup_ns_sum
                                    << ",\"lookup_ns_max\":" << ssum.lookup_ns_max
                                    << ",\"chained_rounds\":" << ssum.chained_rounds
                                    << ",\"verify_only_rounds\":" << ssum.verify_only_rounds
                                    << ",\"pending_commits\":" << ssum.pending_commits
                                    << ",\"acc_hist\":[";
                                for (size_t hi = 0; hi < ssum.acc_hist.size(); ++hi) {
                                    if (hi) rqf << ',';
                                    rqf << ssum.acc_hist[hi];
                                }
                                rqf << "],\"reject_hist\":[";
                                for (size_t hi = 0; hi < ssum.reject_hist.size(); ++hi) {
                                    if (hi) rqf << ',';
                                    rqf << ssum.reject_hist[hi];
                                }
                                rqf << "]}}\n";
                            }
                            if (trace_mode == ink::MgLookupTraceMode::Replay) {
                                std::ofstream tsf(trace_dir + "/token_streams/" + req_id + ".json", std::ios::out | std::ios::trunc);
                                if (tsf.is_open()) {
                                    tsf << "{\"schema_version\":\"e22.v1\""
                                        << ",\"run_id\":\"" << wg_json_escape(eff_run_id) << "\""
                                        << ",\"request_id\":\"" << wg_json_escape(req_id) << "\""
                                        << ",\"case_id\":\"" << wg_json_escape(case_id_s) << "\""
                                        << ",\"first_token\":" << (gen_ids.empty() ? -1 : gen_ids[0])
                                        << ",\"emitted_new\":" << gen_steps
                                        << ",\"stop_reason\":\"" << stop_reason << "\""
                                        << ",\"prompt_sha256\":\"" << prompt_sha << "\""
                                        << ",\"token_sha256\":\"" << out_sha << "\""
                                        << ",\"prompt_ids\":";
                                    wg_write_int32_array_json(tsf, prompt_ids.data(), prompt_ids.size());
                                    tsf << ",\"output_ids\":";
                                    wg_write_int32_array_json(tsf, gen_ids.data(), gen_ids.size());
                                    tsf << "}\n";
                                }
                                if (!e22_rounds.empty()) {
                                    std::ofstream rdf(trace_dir + "/rounds.jsonl", std::ios::out | std::ios::app);
                                    if (rdf.is_open()) {
                                        for (const auto& er : e22_rounds) {
                                            rdf << "{\"run_id\":\"" << wg_json_escape(eff_run_id) << "\""
                                                << ",\"request_id\":\"" << wg_json_escape(req_id) << "\""
                                                << ",\"case_id\":\"" << wg_json_escape(case_id_s) << "\""
                                                << ",\"round_id\":" << er.round_id
                                                << ",\"pos\":" << er.pos
                                                << ",\"kv_len\":" << er.kv_len
                                                << ",\"requested_k\":" << er.requested_k
                                                << ",\"drafted_k\":" << er.drafted_k
                                                << ",\"verify_k\":" << er.verify_k
                                                << ",\"ctx_rem\":" << er.ctx_rem
                                                << ",\"rem_out\":" << er.rem_out
                                                << ",\"source\":\"" << er.source << "\""
                                                << ",\"chained\":" << (er.chained ? "true" : "false")
                                                << ",\"matched_n\":" << er.matched_n
                                                << ",\"support\":" << er.support
                                                << ",\"candidate_len\":" << er.drafted_k
                                                << ",\"accepted_prefix\":" << er.accepted_prefix
                                                << ",\"committed_kv\":" << er.committed_kv
                                                << ",\"emitted_new\":" << er.emitted_new
                                                << ",\"reject_index\":";
                                            if (er.reject_index < 0) rdf << "null"; else rdf << er.reject_index;
                                            rdf << ",\"first_reject_target_id\":";
                                            if (er.reject_index < 0) rdf << "null"; else rdf << er.first_reject_target_id;
                                            rdf << ",\"stop_reason\":\"" << er.stop_r << "\""
                                                << ",\"anchor_id\":" << er.anchor_id
                                                << ",\"draft_ids\":";
                                            wg_write_int32_array_json(rdf, er.draft_ids.data(), (size_t)std::clamp(er.verify_k, 0, 64));
                                            rdf << ",\"verify_out_ids\":";
                                            wg_write_int32_array_json(rdf, er.verify_out_ids.data(), (size_t)std::clamp(er.verify_k + 1, 0, 64));
                                            auto emit_opt_ns = [&](const char* key, int64_t val) {
                                                rdf << ",\"" << key << "\":";
                                                if (val < 0) rdf << "null"; else rdf << val;
                                            };
                                            emit_opt_ns("lookup_ns", er.has_shadow ? er.lookup_ns : -1);
                                            emit_opt_ns("ngram_full_ns", er.ngram_full_ns);
                                            emit_opt_ns("ngram_4x4_ns", er.ngram_4x4_ns);
                                            emit_opt_ns("prompt_only_ns", er.prompt_only_ns);
                                            emit_opt_ns("engram_lookup_ns", er.engram_lookup_ns);
                                            emit_opt_ns("index_update_ns", er.index_update_ns);
                                            rdf << ",\"draft_ns\":" << er.draft_ns
                                                << ",\"route_ns\":" << er.route_ns;
                                            emit_opt_ns("verify_only_ns", er.verify_only_ns);
                                            emit_opt_ns("chained_ns", er.chained_ns);
                                            rdf << ",\"commit_host_ns\":" << er.commit_host_ns
                                                << ",\"round_wall_ns\":" << er.round_wall_ns
                                                << ",\"pending_commit\":" << (er.pending_commit ? "true" : "false")
                                                << ",\"fallback_reason\":\"" << wg_json_escape(er.fallback_r) << "\""
                                                << ",\"shadow\":";
                                            if (!er.has_shadow) {
                                                rdf << "null}\n";
                                            } else {
                                                rdf << "{\"ngram_full\":";
                                                if (do_ng_full) emit_prop_json(rdf, er.p_ng); else rdf << "null";
                                                rdf << ",\"ngram_4x4\":";
                                                if (do_ng_4x4) emit_prop_json(rdf, er.p_ng4); else rdf << "null";
                                                rdf << ",\"prompt_only\":";
                                                if (do_prompt_only) emit_prop_json(rdf, er.p_pr); else rdf << "null";
                                                rdf << ",\"engram_top3\":";
                                                if (do_engram) {
                                                    rdf << "[";
                                                    for (int ei = 0; ei < er.n_eng; ++ei) {
                                                        if (ei) rdf << ',';
                                                        emit_prop_json(rdf, er.p_eng[(size_t)ei]);
                                                    }
                                                    rdf << "]";
                                                } else {
                                                    rdf << "null";
                                                }
                                                rdf << "}}\n";
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        printf("Trial %d/%d Prompt (%zu tok): %.1f ms (%.1f tok/s) | Decode (%d tok): %.1f ms (%.1f tok/s%s)\n",
                               trial_idx + 1, bench_repeats, prompt_ids.size(), p_ms,
                               prompt_ids.size() / std::max(p_ms / 1e3, 1e-9),
                               gen_steps, d_ms, gen_steps / std::max(d_ms / 1e3, 1e-9),
                               spec_rounds > 0 ? ", spec" : "");
                    };
                    const auto warm0 = std::chrono::steady_clock::now();
                    if (bench_warmup_tokens > 0) {
                        const int wn = std::min(bench_warmup_tokens, (int)prompt_ids.size());
                        mgmodel.reset_cache(0);
                        (void)mgmodel.forward_and_greedy(prompt_ids.data(), wn, 0, 0);
                    }
                    for (int wi = 0; wi < bench_warmup; ++wi) run_one_gen(false, -1, -1);
                    if (bench_warmup || bench_warmup_tokens)
                        warmup_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - warm0).count();
                    for (int ri = 0; ri < bench_repeats; ++ri) {
                        run_one_gen(true, ri, (bench_pair_id >= 0) ? bench_pair_id : ri);
                    }
                    return 0;
                }
#endif
                mgmodel.reset_cache(0);
                auto tp0 = std::chrono::steady_clock::now();
                int32_t next_tok = mgmodel.forward_and_greedy(prompt_ids.data(), (int)prompt_ids.size(), 0, 0);
                auto tp1 = std::chrono::steady_clock::now();
                int pos = (int)prompt_ids.size();
                std::vector<int32_t> gen_ids;
                gen_ids.push_back(next_tok);
                auto td0 = std::chrono::steady_clock::now();
                if (profile_mode) {
                    mgmodel.reset_profile();
                    mgmodel.profile_stages = true;
                }
                int gen_steps = 0;
                int spec_rounds = 0;
                int spec_accepted = 0;
#if defined(WARPGRID_METAL) || defined(WARPGRID_ROCM)
                if (mgmodel.max_dspark_slots() > 0 && mgmodel.draft_k > 0) {
                    mgmodel.commit_dspark_context((int)prompt_ids.size(), 0, 0, 0);
                    const int max_k = mgmodel.effective_batch_draft_k(1, mgmodel.draft_k);
                    std::vector<int32_t> drafts((size_t)max_k);
                    std::vector<int32_t> vin((size_t)(max_k + 1));
                    std::vector<int32_t> vout((size_t)(max_k + 1));
                    while (gen_steps + 1 < bench_tokens) {
                        if (tok.is_stop_token(next_tok)) break;
                        if (pos >= mgmodel.max_seq_len) break;
                        const int remaining = bench_tokens - gen_steps - 1;
                        const int k = ink::mg_round_candidates(max_k, remaining, mgmodel.max_seq_len - pos);
                        int nd = 0;
                        bool did_chained = false;
#if defined(WARPGRID_METAL)
                        if (k > 0 && !profile_mode && mgmodel.df2.loaded) {
                            ink::MgTreeRound tree;
                            if (tree_cfg.active() && mgmodel.run_df2_tree_round(next_tok, pos, k, remaining, 0, tree)) {
                                gen_ids.insert(gen_ids.end(), tree.output.begin(), tree.output.begin() + tree.count);
                                ++spec_rounds;
                                spec_accepted += tree.accepted();
                                pos += tree.count;
                                gen_steps += tree.count;
                                next_tok = tree.next();
                                continue;
                            }
                            if (mgmodel.draft_and_verify_greedy_round(next_tok, pos, k, drafts.data(), vout.data(), 0)) {
                                nd = k;
                                did_chained = true;
                            }
                        }
#endif
                        if (!did_chained) {
                            if (k > 0) nd = mgmodel.try_draft_tokens(next_tok, pos, k, drafts.data(), 0);
                            if (nd <= 0) {
                                next_tok = mgmodel.forward_and_greedy(&next_tok, 1, pos, 0);
                                mgmodel.commit_dspark_context(1, pos, 0, 0);
                                pos += 1;
                                gen_ids.push_back(next_tok);
                                ++gen_steps;
                                continue;
                            }
                            vin[0] = next_tok;
                            for (int i = 0; i < nd; ++i) vin[(size_t)(i + 1)] = drafts[(size_t)i];
                            mgmodel.forward_verify_greedy(vin.data(), nd + 1, pos, vout.data(), 0);
                        }
                        int acc = 0;
                        while (acc < nd && vout[(size_t)acc] == drafts[(size_t)acc]) ++acc;
                        const auto extent = ink::mg_draft_commit(drafts.data(), acc, vout[(size_t)acc], remaining,
                            [&](int32_t id) { return tok.is_stop_token(id); });
                        acc = extent.accepted;
                        const int emitted = extent.emitted;
                        mgmodel.rollback_conv_states(emitted, 0);
                        mgmodel.commit_dspark_context(emitted, pos, 0, 0);
                        ++spec_rounds;
                        spec_accepted += acc;
                        for (int i = 0; i < acc && gen_steps + 1 < bench_tokens; ++i) {
                            int32_t dt = drafts[(size_t)i];
                            gen_ids.push_back(dt);
                            ++gen_steps;
                            if (tok.is_stop_token(dt)) { next_tok = dt; break; }
                        }
                        if (tok.is_stop_token(next_tok)) { pos += emitted; break; }
                        next_tok = vout[(size_t)acc];
                        if (gen_steps + 1 < bench_tokens) {
                            gen_ids.push_back(next_tok);
                            ++gen_steps;
                        }
                        pos += emitted;
                    }
                } else
#endif
                {
                    for (int step = 1; step < bench_tokens; ++step) {
                        if (tok.is_stop_token(next_tok)) break;
                        next_tok = mgmodel.forward_and_greedy(&next_tok, 1, pos++, 0);
                        gen_ids.push_back(next_tok);
                        ++gen_steps;
                    }
                }
                auto td1 = std::chrono::steady_clock::now();
                if (profile_mode) mgmodel.print_profile();
                double ps = std::chrono::duration<double>(tp1 - tp0).count();
                double ds = std::chrono::duration<double>(td1 - td0).count();
                std::string text;
                for (int32_t id : gen_ids) {
                    if (!tok.is_stop_token(id)) text += tok.decode_token(id, false);
                }
                printf("Prompt (%zu tok): %.1f ms (%.1f tok/s)\n", prompt_ids.size(), ps * 1e3, prompt_ids.size() / std::max(ps, 1e-9));
                if (spec_rounds > 0) {
                    printf("Decode (%d tok): %.1f ms (%.1f tok/s, spec rounds=%d, mean_accepted=%.2f)\n",
                           gen_steps, ds * 1e3, gen_steps / std::max(ds, 1e-9),
                           spec_rounds, (double)spec_accepted / (double)spec_rounds);
                } else {
                    printf("Decode (%d tok): %.1f ms (%.1f tok/s)\n", gen_steps, ds * 1e3, gen_steps / std::max(ds, 1e-9));
                }
                printf("Output: %s\n", text.c_str());
                return 0;
            }

            if (!default_temp_explicit) default_temp = 1.0f;
            if (!default_top_p_explicit) default_top_p = 0.95f;
            if (!default_top_k_explicit) default_top_k = 64;

            ink::OpenAIServer<ink::MuseGlimmerModel> server(
                mgmodel, tok, served_name, port, otlp_endpoint, api_key,
                default_temp, default_top_p, verbose, loop_stop, default_thinking_budget,
                default_min_p, default_dry_multiplier, default_dry_base,
                default_dry_allowed_length, default_dry_penalty_last_n, dashboard,
                dashboard_cors_origin, loop_action, loop_nudge, loop_tool_threshold,
                default_top_k, default_reserve_answer_tokens);
            server.set_bind_host(bind_host);
            server.set_prefill_scout(scout_cfg);
            ink::SignalShutdownGuard sig_guard(server);
            server.run();
            return 0;
        }
#endif // !WARPGRID_NO_CUDA
        {
            const ink::ModelFamilyInfo fam = ink::detect_model_family(model_dir);
            if (ink::routes_to_generic(fam)) {
                if (tp_size > 1) throw std::runtime_error("--tp-size > 1 is not supported by the generic CPU engine");
                GenericRunOptions o;
                o.model_path = model_dir;
                o.served_name = served_name;
                o.bind_host = bind_host;
                o.port = port;
                o.max_seq = max_seq;
                o.max_chunk = max_chunk;
                o.max_slots = max_slots;
                o.cpu_threads = cpu_threads;
                o.decode_threads = decode_threads;
                o.cpu_pin = cpu_pin;
                o.prewarm_mmap = prewarm_mmap;
                o.kv_int4 = kv_int4;
                o.kv_q8 = kv_q8;
                o.bench_mode = bench_mode;
                o.profile_mode = profile_mode;
                o.bench_tokens = bench_tokens;
                o.bench_prefill = bench_prefill;
                o.bench_prompt = bench_prompt;
                o.otlp_endpoint = otlp_endpoint;
                o.api_key = api_key;
                o.default_temp = default_temp;
                o.default_top_p = default_top_p;
                o.default_top_k = default_top_k;
                o.default_min_p = default_min_p;
                o.default_dry_multiplier = default_dry_multiplier;
                o.default_dry_base = default_dry_base;
                o.default_dry_allowed_length = default_dry_allowed_length;
                o.default_dry_penalty_last_n = default_dry_penalty_last_n;
                o.default_thinking_budget = default_thinking_budget;
                o.default_reserve_answer_tokens = default_reserve_answer_tokens;
                o.verbose = verbose;
                o.loop_stop = loop_stop;
                o.loop_action = loop_action;
                o.loop_nudge = loop_nudge;
                o.loop_tool_threshold = loop_tool_threshold;
                o.dashboard = dashboard;
                o.dashboard_cors_origin = dashboard_cors_origin;
                o.use_vulkan = use_vulkan;
                o.vulkan_device = vulkan_device;
                o.vulkan_devices = vulkan_devices;
                o.vk_prefill_min_t = vk_prefill_min_t;
                o.tp_force = tp_force;
                o.vulkan_kv_fp16 = vulkan_kv_fp16;
                o.prewarm = prewarm;
                o.vulkan_budget_gb = vram_budget_gb;
                o.ram_budget_gb = ram_budget_gb;
                o.kv_budget_gb = kv_budget_gb;
                o.ssd_cache_dir = ssd_cache_dir;
                o.ssd_cache_gb = ssd_cache_gb;
                o.draft_model_path = draft_model_path;
                o.spec_ngram = spec_ngram;
                o.draft_k = draft_k;
                o.plugin_path = plugin_path;
                o.plugin_config = plugin_config;
                o.cold_moe_pct = ds_cold_moe.cold_pct;
                o.cold_moe_cache_mb = ds_cold_moe.cache_mb >= 0 ? ds_cold_moe.cache_mb : 64;
                o.hot_experts_path = ds_cold_moe.hot_experts_path;
                o.export_expert_profile_path = ds_cold_moe.export_profile_path;
                return run_generic_model(std::move(o), fam);
            }
#if defined(WARPGRID_NO_CUDA)
            (void)served_name; (void)port; (void)max_chunk_explicit; (void)max_slots_explicit; (void)no_gemv;
            (void)no_graph; (void)head_nvfp4; (void)draft_nvfp4; (void)dense_nvfp4; (void)moe_nvfp4;
            (void)local_kv_fp8; (void)low_mem; (void)disable_vision; (void)hybrid_moe; (void)no_hybrid_moe;
            (void)vram_budget_gb; (void)ram_budget_gb; (void)hicache_ram_gb; (void)cpu_moe_max_m; (void)ssd_cache_dir; (void)ssd_cache_gb;
            (void)kv_budget_gb; (void)draft_vocab_file; (void)dflash2_dir; (void)dump_imatrix_path; (void)calib_file;
            (void)moe_group_thresh; (void)tp_rank; (void)tp_master; (void)draft_k; (void)tp_force; (void)vulkan_kv_fp16; (void)prewarm;
            (void)decode_threads; (void)prewarm_mmap; (void)plugin_path; (void)plugin_config;
            throw std::runtime_error(
                "'" + model_dir + "' is not a GGUF / generic-engine checkpoint (detected family: " +
                ink::model_family_name(fam.family) + (fam.note.empty() ? "" : ", " + fam.note) +
                "). This is the zero-NVIDIA build (make NO_CUDA=1), which only runs GGUF models on the CPU "
                "(Qwen2/2.5/3, DeepSeek-R1-Distill, Llama, SmolLM3, ...). Inkling-2 and Qwen4 safetensors "
                "checkpoints need the CUDA build (make), Metal (macOS) or ROCm (make ROCM=1); or pass a .gguf file.");
#endif
        }
#if !defined(WARPGRID_NO_CUDA)
        ink::Tokenizer tok;
        tok.load(model_dir + "/tokenizer.json");

        ink::Inkling2Model model;
        model.use_bf16_gemv = !no_gemv;
        model.use_cuda_graph = !no_graph;
        model.head_nvfp4 = head_nvfp4;
        model.draft_nvfp4 = draft_nvfp4;
        model.dense_nvfp4 = dense_nvfp4;
        model.moe_nvfp4 = moe_nvfp4;
        model.local_kv_fp8 = local_kv_fp8;
        model.kv_int4 = kv_int4;
#if defined(WARPGRID_ROCM)
        if (kv_int4) {
            fprintf(stderr, "[warpgrid] Note: --kv-int4 is not yet supported on ROCm; falling back to FP8 KV\n");
            model.kv_int4 = false;
        }
#endif
#if !defined(WARPGRID_ROCM)
        model.low_mem = low_mem;
        model.disable_vision = disable_vision;
        model.hybrid_moe = hybrid_moe;
        model.no_hybrid_moe = no_hybrid_moe;
        model.max_slots_explicit = max_slots_explicit;
        model.max_chunk_explicit = max_chunk_explicit;
        model.vram_budget_gb = vram_budget_gb;
        model.ssd_cache_dir = ssd_cache_dir;
        model.ssd_cache_gb = ssd_cache_gb;
#if !defined(WARPGRID_METAL)
        model.ram_budget_gb = ram_budget_gb;
        model.cpu_threads = cpu_threads;
        model.cpu_moe_max_m = cpu_moe_max_m;
#else
        (void)ram_budget_gb; (void)cpu_threads; (void)cpu_moe_max_m;
#endif
#else
        (void)low_mem; (void)disable_vision; (void)hybrid_moe; (void)no_hybrid_moe;
        (void)max_slots_explicit; (void)max_chunk_explicit;
        (void)vram_budget_gb; (void)ram_budget_gb; (void)cpu_threads; (void)cpu_moe_max_m;
        (void)ssd_cache_dir; (void)ssd_cache_gb;
#endif
        model.kv_budget_gb = kv_budget_gb;
        model.hicache_ram_gb = hicache_ram_gb;
        model.draft_k = (draft_k == 0 && !dflash2_dir.empty()) ? 7 : draft_k;
        model.draft_vocab_file = draft_vocab_file;
        model.dflash2_dir = dflash2_dir;
        model.moe_group_thresh = moe_group_thresh;
        model.tp_size = tp_size;
        model.tp_rank = tp_rank;
        model.tp_master = tp_master;
#if defined(WARPGRID_METAL) || defined(WARPGRID_ROCM)
        if (tp_size > 1) {
            throw std::runtime_error("--tp-size > 1 is only supported on the CUDA backend");
        }
#endif
#if defined(WARPGRID_METAL)
        model.prefill_topk = std::max(0, prefill_topk);
        model.prefill_exact_tail = std::max(0, prefill_exact_tail);
#endif
        model.load(model_dir, max_seq, max_chunk, max_slots);

        if (tp_size > 1 && tp_rank > 0) {
            model.run_tp_worker_loop();
            return 0;
        }

        if (!dump_imatrix_path.empty()) {
#ifdef WARPGRID_METAL
            std::string ctext = bench_prompt;
            if (!calib_file.empty()) {
                std::ifstream cf(calib_file);
                if (!cf) throw std::runtime_error("Cannot open calib file: " + calib_file);
                ctext.assign((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
            }
            auto cids = tok.encode(ctext);
            int max_t = std::min((int)cids.size(), model.max_seq_len);
            fprintf(stderr, "[imatrix] Calibrating on %d tokens...\n", max_t);
            model.reset_cache();
            model.enable_imatrix_capture(true);
            int pos = 0;
            while (pos < max_t) {
                int n = std::min(model.max_batch_tokens, max_t - pos);
                model.forward_and_greedy(cids.data() + pos, n, pos);
                pos += n;
            }
            model.enable_imatrix_capture(false);
            model.save_imatrix(dump_imatrix_path);
            return 0;
#else
            throw std::runtime_error("--dump-imatrix is only supported on the Metal backend");
#endif
        }

        if (bench_prefill > 0) {
            std::vector<int32_t> ptoks(bench_prefill);
            for (int i = 0; i < bench_prefill; ++i) ptoks[i] = 1000 + (i % 5000);
            int orig_bench_prefill = bench_prefill;
            if (prefill_scout.enabled()) {
                auto sr = prefill_scout.prune(ptoks);
                if (sr.applied) {
                    ptoks = std::move(sr.pruned_tokens);
                }
            }
            int eff_prefill = (int)ptoks.size();
            model.reset_cache();
            if (profile_mode) { model.reset_profile(); model.profile_stages = true; }
            auto t0 = std::chrono::steady_clock::now();
            int step_chunk = effective_prefill_chunk(model);
            int pos = 0;
            while (pos < eff_prefill) {
                int n = std::min(step_chunk, eff_prefill - pos);
#if defined(WARPGRID_METAL)
                model.set_prefill_tail_remaining(eff_prefill - (pos + n));
                model.set_next_forward_is_prefill(true);
#endif
                model.forward_and_greedy(ptoks.data() + pos, n, pos);
                pos += n;
            }
            auto t1 = std::chrono::steady_clock::now();
            if (profile_mode) { model.print_profile(); model.profile_stages = false; }
            double s = std::chrono::duration<double>(t1 - t0).count();
            if (eff_prefill != orig_bench_prefill) {
                printf("Prefill %d -> %d tokens (scout=%.2fx, chunk=%d): %.3f s -> %.1f eff tok/s (%.1f raw tok/s)\n",
                       orig_bench_prefill, eff_prefill, (double)orig_bench_prefill / (double)eff_prefill,
                       step_chunk, s, orig_bench_prefill / s, eff_prefill / s);
            } else {
                printf("Prefill %d tokens (chunk=%d): %.3f s -> %.1f tok/s\n",
                       bench_prefill, step_chunk, s, bench_prefill / s);
            }
#if !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
            if (model.tier_mgr.active()) {
                const auto& ts = model.tier_mgr.stats();
                double hp = ts.total_expert_calls ? (100.0 * (double)ts.vram_hits / (double)ts.total_expert_calls) : 0.0;
                printf("Hybrid : calls=%llu, vram_hits=%llu (%.1f%%), cpu=%llu, pcie=%llu, promo=%llu, ram_miss=%llu, decays=%llu, ghost=%llu, scan_rej=%llu, nvme_mb=%.1f (slots=%d, cpu_max_m=%d)\n",
                       (unsigned long long)ts.total_expert_calls, (unsigned long long)ts.vram_hits, hp,
                       (unsigned long long)ts.cpu_executions, (unsigned long long)ts.pcie_streams,
                       (unsigned long long)ts.vram_promotions, (unsigned long long)ts.ram_lru_misses,
                       (unsigned long long)ts.lfu_decays, (unsigned long long)ts.ghost_hits,
                       (unsigned long long)ts.scan_rejections,
                       (double)ts.nvme_bytes_read / (1024.0 * 1024.0),
                       model.tier_mgr.num_vram_slots(), model.tier_mgr.cpu_pcie_threshold());
            }
#endif
            model.shutdown_tp_workers();
            return 0;
        }

        if (bench_mode) {
            json::Value req;
            req["reasoning_effort"] = json::Value{json::Value::String, false, 0, "low"};
            req["messages"].type = json::Value::Array;
            json::Value m;
            m["role"] = json::Value{json::Value::String, false, 0, "user"};
            m["content"] = json::Value{json::Value::String, false, 0, bench_prompt};
            req["messages"].arr.push_back(std::move(m));

            auto ids = tok.encode_chat(req);
            fprintf(stderr, "[bench] Prompt tokens: %zu\n", ids.size());

            model.reset_cache();
            auto t0 = std::chrono::steady_clock::now();
            int step_chunk = effective_prefill_chunk(model);
            int32_t next_tok = 0;
            for (int p = 0; p < (int)ids.size(); ) {
                int n = std::min(step_chunk, (int)ids.size() - p);
#if defined(WARPGRID_METAL)
                model.set_next_forward_is_prefill(true);
#endif
                next_tok = model.forward_and_greedy(ids.data() + p, n, p);
                if (model.draft_k > 0) model.commit_dspark_context(n, p);
                p += n;
            }
            auto t1 = std::chrono::steady_clock::now();
            double prefill_s = std::chrono::duration<double>(t1 - t0).count();

            std::vector<int32_t> gen;
            gen.push_back(next_tok);
            int pos = (int)ids.size();

            int spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
            double total_draft_ms = 0.0, total_verify_ms = 0.0;
            auto td0 = std::chrono::steady_clock::now();
            if (profile_mode) { model.reset_profile(); model.profile_stages = true; }

            if (model.draft_k > 0) {
                int k = model.draft_k;
                int32_t drafts[8];
                int32_t verify_in[8];
                int32_t verify_out[8];
                while ((int)gen.size() < bench_tokens) {
                    if (next_tok == tok.eos_id) break;
                    int cur_k = std::min(k, bench_tokens - (int)gen.size());
                    if (cur_k <= 0) break;

                    auto s0 = std::chrono::steady_clock::now();
                    model.draft_tokens(next_tok, pos, cur_k, drafts, 0);
                    auto s1 = std::chrono::steady_clock::now();
                    verify_in[0] = next_tok;
                    for (int j = 0; j < cur_k; ++j) verify_in[j + 1] = drafts[j];

                    model.forward_verify_greedy(verify_in, cur_k + 1, pos, verify_out);
                    auto s2 = std::chrono::steady_clock::now();
                    total_draft_ms += std::chrono::duration<double, std::milli>(s1 - s0).count();
                    total_verify_ms += std::chrono::duration<double, std::milli>(s2 - s1).count();

                    int acc = 0;
                    for (int j = 0; j < cur_k; ++j) {
                        if (verify_out[j] == drafts[j]) {
                            ++acc;
                        } else {
                            break;
                        }
                    }
                    int emitted = acc + 1; // acc matching drafts + 1 bonus token verify_out[acc]
                    if (emitted < cur_k + 1) {
                        model.rollback_conv_states(emitted);
                    }
                    model.commit_dspark_context(emitted, pos);

                    spec_steps += 1;
                    spec_drafted += cur_k;
                    spec_accepted += acc;

                    bool hit_eos = false;
                    for (int j = 0; j < acc; ++j) {
                        gen.push_back(drafts[j]);
                        if (drafts[j] == tok.eos_id) { hit_eos = true; break; }
                    }
                    if (!hit_eos && (int)gen.size() < bench_tokens) {
                        next_tok = verify_out[acc];
                        gen.push_back(next_tok);
                        if (next_tok == tok.eos_id) hit_eos = true;
                    }
                    pos += emitted;
                    if (hit_eos) break;
                }
            } else {
                for (int step = 1; step < bench_tokens; ++step) {
                    if (next_tok == tok.eos_id) break;
                    next_tok = model.forward_and_greedy(&next_tok, 1, pos++);
                    gen.push_back(next_tok);
                }
            }
            auto td1 = std::chrono::steady_clock::now();
            if (profile_mode) { model.print_profile(); model.profile_stages = false; }
            double dec_s = std::chrono::duration<double>(td1 - td0).count();
            int dec_n = (int)gen.size() - 1;

            printf("=== OUTPUT (%zu tokens) ===\n%s\n", gen.size(), tok.decode(gen, false).c_str());
            printf("=== METRICS ===\n");
            printf("Prefill: %zu tokens in %.3f s (%.1f tok/s)\n", ids.size(), prefill_s, ids.size() / prefill_s);
            if (dec_n > 0) {
                printf("Decode : %d tokens in %.3f s (%.2f tok/s, %.2f ms/tok)\n",
                       dec_n, dec_s, dec_n / dec_s, (dec_s * 1000.0) / dec_n);
            }
            if (spec_steps > 0) {
                printf("DSpark : k=%d, steps=%d, accept=%d/%d (%.1f%%), mean_a=%.2f tok/step, step_ms=%.2f (draft=%.2f + verify=%.2f)\n",
                       model.draft_k, spec_steps, spec_accepted, spec_drafted,
                       100.0 * spec_accepted / std::max(1, spec_drafted),
                       (double)(spec_accepted + spec_steps) / spec_steps,
                       (dec_s * 1000.0) / spec_steps,
                       total_draft_ms / spec_steps, total_verify_ms / spec_steps);
            }
#if !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
            if (model.tier_mgr.active()) {
                const auto& ts = model.tier_mgr.stats();
                double hp = ts.total_expert_calls ? (100.0 * (double)ts.vram_hits / (double)ts.total_expert_calls) : 0.0;
                printf("Hybrid : calls=%llu, vram_hits=%llu (%.1f%%), cpu=%llu, pcie=%llu, promo=%llu, ram_miss=%llu, decays=%llu, ghost=%llu, scan_rej=%llu, nvme_mb=%.1f (slots=%d, cpu_max_m=%d)\n",
                       (unsigned long long)ts.total_expert_calls, (unsigned long long)ts.vram_hits, hp,
                       (unsigned long long)ts.cpu_executions, (unsigned long long)ts.pcie_streams,
                       (unsigned long long)ts.vram_promotions, (unsigned long long)ts.ram_lru_misses,
                       (unsigned long long)ts.lfu_decays, (unsigned long long)ts.ghost_hits,
                       (unsigned long long)ts.scan_rejections,
                       (double)ts.nvme_bytes_read / (1024.0 * 1024.0),
                       model.tier_mgr.num_vram_slots(), model.tier_mgr.cpu_pcie_threshold());
            }
#endif
            model.shutdown_tp_workers();
            return 0;
        }

        // Official Inkling-2-Mini reference sampling defaults (temp=1.0, top_p=1.0, top_k=0, min_p=0.0, DRY=0.0)
        // unless overridden on the CLI.
        if (!default_temp_explicit) default_temp = 1.0f;
        if (!default_top_p_explicit) default_top_p = 1.0f;

        {
            ink::OpenAIServer<ink::Inkling2Model> server(model, tok, served_name, port, otlp_endpoint, api_key,
                                     default_temp, default_top_p, verbose, loop_stop, default_thinking_budget,
                                     default_min_p, default_dry_multiplier, default_dry_base,
                                     default_dry_allowed_length, default_dry_penalty_last_n, dashboard,
                                     dashboard_cors_origin, loop_action, loop_nudge, loop_tool_threshold,
                                     default_top_k, default_reserve_answer_tokens);
            server.set_bind_host(bind_host);
            server.set_prefill_scout(scout_cfg);
            ink::SignalShutdownGuard sig_guard(server);
            server.run();
        }
        model.shutdown_tp_workers();
#endif // !WARPGRID_NO_CUDA
    } catch (const std::exception& e) {
        fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
    return 0;
}
