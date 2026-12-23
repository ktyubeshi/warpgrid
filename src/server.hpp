#pragma once
#include "http_server_common.hpp"
#include "json_schema_grammar.hpp"
#include "loop_guard.hpp"
#include "prefill_scout.hpp"
#include "prefix_cache.hpp"
#include "models/ergo/hicache.hpp"
#include "models/muse_glimmer/config.hpp"
#include "models/muse_glimmer/tiled_config.hpp"
#include "models/muse_glimmer/greedy_replay.hpp"
#include "models/muse_glimmer/snapshot_reuse.hpp"
#include "models/muse_glimmer/w8_route.hpp"
#ifdef WARPGRID_MG_SERVER_PARITY
#include "models/muse_glimmer/cache_probe.hpp"
#endif
#include "models/muse_glimmer/width_trace.hpp"
#include "models/muse_glimmer/tree_round.hpp"
#include "sampling.hpp"
#include "vision_preprocess.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifdef WARPGRID_MG_SERVER_PARITY
// Defined by main.cpp only for the standalone diagnostic server build.
namespace { static std::string wg_sha256_bytes_hex(const void*, size_t); }
#endif

namespace ink {

template <typename> struct member_fn_owner;
template <typename C, typename R, typename... A>
struct member_fn_owner<R (C::*)(A...)> { using type = C; };

// While a streamed Muse prompt is queued or being evaluated, a failed
// keepalive write lets the worker abandon the next prefill chunk. Never
// infer a disconnect from a peer that only closed its write side.
inline int mg_initial_keepalive_ms(int normal, bool stream, const char* opt) {
    return stream && opt && std::strcmp(opt, "1") == 0 ? std::min(normal, 250) : normal;
}

inline int mg_cancel_layers(bool stream, const char* keepalive, const char* layers) {
    if (!stream || !keepalive || std::strcmp(keepalive, "1") || !layers) return 0;
    return !std::strcmp(layers, "4") ? 4 : !std::strcmp(layers, "8") ? 8 :
           !std::strcmp(layers, "16") ? 16 : 0;
}

inline int mg_cancel_last(int layers, const char* opt) {
    return opt && !std::strcmp(opt, "1") ? layers : 0;
}

// A failed stream write can race a worker failure. Wait for the worker
// (or shutdown) before capturing its result for telemetry.
inline RequestErrorInfo cancel_disconnected_request(RequestChannel& req,
                                                    std::condition_variable& scheduler,
                                                    const std::atomic<bool>& stop_worker) {
    req.cancelled.store(true, std::memory_order_relaxed);
    scheduler.notify_one();
    req.wait_until_finished(stop_worker);
    return req.read_error();
}

inline bool can_resume_dspark_in_place(
    int slot_start, int slot_written, int cached_tokens, int plen, int df2_swa, int df2_cap) {
    if (cached_tokens == 0) return true;
    if (df2_swa > 0 && (plen - cached_tokens) >= df2_swa) return true;
    if (slot_start < 0 || slot_written < cached_tokens) return false;
    int need_start = (df2_swa > 0) ? std::max(0, cached_tokens - df2_swa) : 0;
    if (slot_start > need_start) return false;
    if (slot_written == cached_tokens) return true;
    if (df2_swa <= 0) return true;
    int eff_cap = std::max(df2_swa, df2_cap);
    return slot_written <= eff_cap || (slot_written - cached_tokens) <= (eff_cap - df2_swa);
}

// Reusing a partial prompt chunk changes the projection and attention shapes
// of the following prefill. Only previously completed non-final chunks have
// the same input partition as a fresh execution. Decode rows never qualify.
inline int mg_aligned_prefill_hit(int candidate, int prefilled, int chunk) {
    if (candidate <= 0 || prefilled <= 0 || chunk <= 0) return 0;
    const int reusable = std::min(candidate, prefilled);
    return reusable - reusable % chunk;
}

// The verifier writes every proposed row even when only its first input
// survives. Subsequent shorter turns cannot lower the physical high water.
inline bool can_resume_sliding_kv_in_place(int hit, int high_water, int max_truncate,
                                           int min_swa, int window) {
    if (hit <= 0 || (max_truncate > 0 && hit < high_water - max_truncate)) return false;
    const int needed = window > 0 ? std::max(0, hit - window) : 0;
    return needed >= min_swa;
}

// Checked Metal saves copy the full-attention blocks as well as the local
// rings. Neither a failed save nor an exhausted pool may publish stale pages.
template <typename M>
inline bool save_prefix_snapshot(M& model, RadixPrefixCache& cache, int slot, int32_t sid, bool include_df2) {
    if constexpr (requires { { model.save_boundary_snapshot(slot, sid, include_df2) } -> std::same_as<bool>; }) {
        if (sid < 0) return false;
        if (!model.save_boundary_snapshot(slot, sid, include_df2)) {
            cache.recycle_unused_snapshot(sid);
            return false;
        }
    } else if (sid >= 0) {
        model.save_boundary_snapshot(slot, sid);
    }
    return true;
}

// A rewind shortens the logical end, but cannot recover overwritten rows.
// A gap (e.g. skipped prefill taps) starts a new contiguous interval.
inline void record_dspark_commit(int& slot_start, int& slot_written, int begin, int end, int cap) {
    if (slot_start < 0 || slot_written != begin) slot_start = begin;
    if (cap > 0) slot_start = std::max(slot_start, end - cap);
    slot_written = end;
}

// Only aligned, prompt-bounded cache policies can use this. A full
// Tree path can advance the physical ring by at most eight input rows.
// Keep the conservative eviction bound even when we omit those writes.
inline bool mg_tree_prompt_covered(int prompt, int pos, int chunk_end, int start, int written,
                                   int window, int capacity) {
    return prompt > 0 && prompt <= pos && chunk_end >= 0 && chunk_end <= prompt &&
           window > 0 && capacity >= window && capacity - window >= 8 &&
           written == pos && start >= std::max(0, pos - capacity) &&
           start <= std::max(0, pos - window);
}

template <typename M>
inline int try_draft_tokens_compat(M& model, int32_t anchor, int pos, int k, int32_t* out_drafts, int slot_id) {
    if constexpr (requires { model.try_draft_tokens(anchor, pos, k, out_drafts, slot_id); }) {
        // If a subclass (e.g. a test double inheriting GenericTransformerModel) shadows draft_tokens()
        // without shadowing try_draft_tokens(), respect its draft_tokens() override.
        if constexpr (requires { &M::draft_tokens; &M::try_draft_tokens; }) {
            if constexpr (std::is_same_v<typename member_fn_owner<decltype(&M::draft_tokens)>::type,
                                         typename member_fn_owner<decltype(&M::try_draft_tokens)>::type>) {
                return model.try_draft_tokens(anchor, pos, k, out_drafts, slot_id);
            } else {
                model.draft_tokens(anchor, pos, k, out_drafts, slot_id);
                return k;
            }
        } else {
            return model.try_draft_tokens(anchor, pos, k, out_drafts, slot_id);
        }
    } else {
        model.draft_tokens(anchor, pos, k, out_drafts, slot_id);
        return k;
    }
}

inline int muse_glimmer_leading_system_message_count(const json::Value& req) noexcept {
    int eot_count = 1;  // Opening system + tools block always ends with <|eot|>
    if (!req.contains("messages") || !req["messages"].is_array() || req["messages"].arr.empty()) {
        return eot_count;
    }
    const auto& msgs = req["messages"].arr;
    size_t start = 0;
    if (msgs[0].is_object() && msgs[0].contains("role") && msgs[0]["role"].is_string()) {
        const std::string& r0 = msgs[0]["role"].str;
        if (r0 == "system" || r0 == "developer") start = 1;
    }
    for (size_t i = start; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        if (!m.is_object() || !m.contains("role") || !m["role"].is_string()) break;
        const std::string& role = m["role"].str;
        if (role != "system" && role != "developer") break;
        ++eot_count;  // render_muse_glimmer_segments emits <|eot|> for each additional sys/dev message
    }
    return eot_count;
}

template <typename ModelT>
class OpenAIServer : public HttpServerBase {
    ModelT& model_;
    Tokenizer& tok_;
    PrefillScout prefill_scout_;
    float default_temp_ = kDefaultTemperature;
    float default_top_p_ = kDefaultTopP;
    int default_top_k_ = kDefaultTopK;
    float default_min_p_ = kDefaultMinP;
    float default_dry_multiplier_ = kDefaultDryMultiplier;
    float default_dry_base_ = kDefaultDryBase;
    int default_dry_allowed_length_ = kDefaultDryAllowedLength;
    int default_dry_penalty_last_n_ = kDefaultDryPenaltyLastN;
    int default_thinking_budget_ = 0;
    int default_reserve_answer_tokens_ = 0;
    bool verbose_ = false;
    bool loop_stop_ = true;
    LoopAction loop_action_ = LoopAction::Stop;
    bool loop_nudge_ = false;
    int loop_tool_threshold_ = 3;
    std::vector<uint8_t> dry_breaker_table_;
    mutable std::once_flag json_vocab_once_;
    JsonSchemaVocabIndex json_vocab_index_;

    struct RequestState : public RequestChannel {
        uint64_t req_id = 0;
        int cancel_layers = 0;
        int cancel_last_layers = 0;
        std::vector<int32_t> prompt_ids;
        std::vector<int64_t> cache_keys;
        std::vector<PreprocessedImage> images;
        int max_tokens = 512;
        float temperature = kDefaultTemperature;
        float top_p = kDefaultTopP;
        int top_k = kDefaultTopK;
        float min_p = kDefaultMinP;
        uint32_t seed = 42;
        std::mt19937 rng{42};
        ThinkingBudgetTracker think_tracker;
        DryRepetitionTracker dry_tracker;
        std::unique_ptr<JsonSchemaMatcher> grammar;
        bool grammar_active() const { return grammar && grammar->is_active(); }
        bool grammar_constraining() const { return grammar && grammar->is_constraining(); }
        std::chrono::steady_clock::time_point t_start{};
        uint64_t start_unix_ns = 0;

        // Runtime state owned by GPU worker
        int slot_id = -1;
        std::atomic<int> assigned_slot{-1};
        int pos = 0;
        int cached_tokens = 0;
        int append_from = 0;  // Completed prompt at append or edit admission.
        int edit_lcp = 0;     // Proven first mismatch for a checked fine edit only.
        int branch_lcp = 0;   // Capped match for a shorter final call only.
        int32_t hit_snap_id = -1;
        bool in_place_hit = false;
        int matched_prefix = 0;
        int shared_checkpoint_pos = 0;
        int system_checkpoint_pos = 0;
#if defined(WARPGRID_METAL)
        bool snapshot_plan_ready = false;
#endif
#ifdef WARPGRID_MG_SERVER_PARITY
        bool snapshot_partition_miss = false;
#endif
        bool prefill_initialized = false;
        bool prefill_done = false;
        bool can_commit_ds = false;
        int cp_shared = 0;
        int decoder_suffix_origin = 0;
        std::vector<int> cp_positions;
        size_t cp_idx = 0;
        int generated = 0;
        int32_t last_tok = 0;
        bool dspark_ready = false;
        int dyn_k = 5;
        std::atomic<int> spec_steps{0};
        std::atomic<int> spec_drafted{0};
        std::atomic<int> spec_accepted{0};
        std::atomic<bool> used_dflash2{false};
    };

    std::mutex sched_mu_;
    std::condition_variable sched_cv_;
    std::deque<std::shared_ptr<RequestState>> pending_;
    std::atomic<bool> stop_worker_{false};
    std::thread worker_;

    void worker_loop() {
        std::vector<std::shared_ptr<RequestState>> active;
        std::shared_ptr<RequestState> admitting_req;
        run_worker_with_boundary([&]() {
        int max_slots = model_.max_slots;
        const bool use_inplace_cache = (model_.num_snapshots == 0);
        int inplace_max_trunc = 0;
        if constexpr (requires { model_.inplace_prefix_max_truncate(); }) {
            inplace_max_trunc = model_.inplace_prefix_max_truncate();
        }
        std::vector<bool> slot_used(max_slots, false);
        std::vector<bool> slot_dspark_valid(max_slots, false);
        std::vector<int> slot_dspark_start(max_slots, -1);
        std::vector<int> slot_dspark_written(max_slots, 0);
        std::vector<bool> snap_dspark_valid(std::max(0, model_.num_snapshots), false);
        std::vector<int> snap_dspark_pos(std::max(0, model_.num_snapshots), 0);
        std::vector<std::vector<int32_t>> slot_blocks(max_slots);
        std::vector<std::vector<int64_t>> slot_inplace_toks(max_slots);
        std::vector<int> slot_inplace_hwm(max_slots, 0);
        std::vector<int> slot_inplace_min_swa(max_slots, 0);
#if defined(WARPGRID_METAL)
        const bool mg_metal = tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer;
        auto tiles = mg_resolve_tiled_config(model_, mg_metal, use_inplace_cache, inplace_max_trunc, std::getenv);
        tiles.log_startup();
#else
        constexpr bool mg_metal = false;
        constexpr MgTiledConfig tiles{};
#endif
        const bool align_prefill = tiles.align_prefill, replay_enabled = tiles.effective.exact;
        const bool tiled_prefill = tiles.effective.tiled, nvfp4_tiles = tiles.effective.nvfp4;
        const bool fine_edit = tiles.effective.fine_edit;
        const bool& branch_tiles = tiles.effective.branch;  // Resolved after W8 initialization below.
        const auto& tile_options = tiles.effective.options;
        const bool short_tiles = tile_options.short_tiles, append_tiles = tile_options.append_tiles;
        const bool partial_tiles = tile_options.partial_tiles, fine_append = tile_options.fine_append;
        const bool direct32_append = tile_options.direct32_append, direct64_append = tile_options.direct64_append;
        const int first_append = tile_options.first_append;
        const bool direct_append = direct32_append || direct64_append;
        std::vector<int> slot_chunk_end(align_prefill ? max_slots : 0, 0);
        std::vector<int> slot_prompt_end(tiled_prefill ? max_slots : 0, 0);
        std::vector<MgGreedyReplay> greedy_replay(replay_enabled ? max_slots : 0);
        RadixPrefixCache prefix_cache;
        prefix_cache.init(model_.num_kv_blocks, model_.num_snapshots);

        const int df2_swa = model_.dspark_swa_window();
        int df2_cap = df2_swa;
        if constexpr (requires(const ModelT& m) { m.dspark_kv_cap(); }) {
            df2_cap = std::max(df2_cap, model_.dspark_kv_cap());
        }
        int inplace_df2 = 0;
        if constexpr (requires(const ModelT& m) { m.inplace_dflash2_retention(); }) {
            if (use_inplace_cache && model_.draft_k > 0 && df2_swa > 0)
                inplace_df2 = std::min(df2_cap, model_.inplace_dflash2_retention());
        }
        const int prefill_df2_rows = std::max(df2_swa, inplace_df2);
#if defined(WARPGRID_METAL)
        const char* snapshot_env = tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer
            ? std::getenv("WARPGRID_MG_SNAPSHOT_REUSE") : nullptr;
        const bool request_aligned_snapshots = snapshot_env && std::strcmp(snapshot_env, "aligned") == 0;
        const bool aligned_snapshots = [&] {
            if constexpr (requires(const ModelT& m) { m.supports_aligned_snapshots(); })
                return request_aligned_snapshots && model_.supports_aligned_snapshots();
            return false;
        }();
        if (request_aligned_snapshots)
            fprintf(stderr, "[mg-startup] snapshot_reuse=%s requested=aligned\n",
                    aligned_snapshots ? "aligned" : "stock");
#else
        constexpr bool aligned_snapshots = false;
#endif
        const int snapshot_df2_rows = aligned_snapshots && !model_.dflash2_dir.empty() && model_.draft_k > 0
            ? prefill_df2_rows : 0;
        auto note_dspark = [&](int sid, int begin, int end) {
            record_dspark_commit(slot_dspark_start[sid], slot_dspark_written[sid], begin, end, df2_cap);
            slot_dspark_valid[sid] = df2_swa <= 0 || slot_dspark_start[sid] <= std::max(0, end - df2_swa);
        };
        // Use the same watermarks for scheduling and admission. The target can
        // write all verification rows, while DF2 commits just the accepted input.
        auto partition_hit = [&](int sid, int raw, int plen, bool text) {
            if (!align_prefill) return raw;
            const int aligned = mg_aligned_prefill_hit(raw, slot_chunk_end[sid], model_.max_batch_tokens);
            if (nvfp4_tiles && text)
                return mg_nvfp4_tiled_hit(raw, aligned, slot_prompt_end[sid], plen);
            return tiled_prefill && text
                ? mg_tiled_prefill_hit(raw, aligned, slot_prompt_end[sid], plen, tile_options) : aligned;
        };
        auto inplace_hit_for = [&](int sid, const RequestState& r, int* edit_lcp = nullptr,
                                   int* branch_lcp = nullptr) {
            if (edit_lcp) *edit_lcp = 0;
            if (branch_lcp) *branch_lcp = 0;
            const auto& keys = r.cache_keys;
            auto retained = [&](int pos) {
                return can_resume_sliding_kv_in_place(pos, slot_inplace_hwm[sid], inplace_max_trunc,
                                                      slot_inplace_min_swa[sid], model_.cfg.sliding_window_size) &&
                       (inplace_df2 <= 0 || sid >= model_.max_dspark_slots() ||
                        can_resume_dspark_in_place(slot_dspark_valid[sid] ? slot_dspark_start[sid] : -1,
                                                    slot_dspark_written[sid], pos, (int)keys.size(), df2_swa, df2_cap));
            };
            if (replay_enabled && MgGreedyReplay::eligible(r) &&
                greedy_replay[sid].matches(slot_inplace_toks[sid], keys) && retained((int)keys.size()))
                return (int)keys.size();
            const int raw = match_inplace_slot_prefix_lcp(slot_inplace_toks[sid], keys, inplace_max_trunc);
            if (fine_edit && sid == 0 && MgGreedyReplay::eligible(r) &&
                greedy_replay[sid].prompt_end == slot_prompt_end[sid] &&
                inplace_df2 > 0 && sid < model_.max_dspark_slots() && slot_dspark_valid[sid] &&
                slot_dspark_written[sid] >= slot_prompt_end[sid]) {
                const int edit = mg_fine_edit_candidate(slot_chunk_end[sid], slot_prompt_end[sid], raw,
                                                        slot_inplace_toks[sid], keys);
                if (edit && retained(edit)) {
                    if (edit_lcp) *edit_lcp = raw;
                    return edit;
                }
            }
            if constexpr (requires { model_.branch_tile_hit(0, 0, 0, 0); }) {
                if (branch_tiles && sid == 0 && MgGreedyReplay::eligible(r) &&
                    greedy_replay[sid].prompt_end == slot_prompt_end[sid] &&
                    inplace_df2 > 0 && sid < model_.max_dspark_slots() && slot_dspark_valid[sid] &&
                    slot_dspark_written[sid] >= slot_prompt_end[sid] &&
                    slot_dspark_written[sid] <= (int)slot_inplace_toks[sid].size() &&
                    (int)slot_inplace_toks[sid].size() <= slot_inplace_hwm[sid] &&
                    slot_inplace_hwm[sid] <= model_.max_seq_len &&
                    slot_dspark_start[sid] >= std::max(0, slot_dspark_written[sid] - df2_cap)) {
                    const int proposed = model_.branch_tile_hit(slot_chunk_end[sid], slot_prompt_end[sid],
                                                                (int)keys.size(), raw);
                    if (proposed) {
                        const int hit = mg_checked_prefill_hit(proposed, true, retained);
                        if (branch_lcp && hit == proposed) *branch_lcp = raw;
                        return hit;
                    }
                }
            }
            const int hit = partition_hit(sid, raw, (int)keys.size(), r.images.empty());
            return mg_checked_prefill_hit(hit, tiled_prefill, retained,
                                          append_tiles ? slot_chunk_end[sid] : 0);
        };
        auto save_snapshot = [&](const std::shared_ptr<RequestState>& r, int32_t sid, int pos) {
            bool includes_df2 = true;
            if constexpr (requires(const ModelT& m) { m.snapshots_include_dspark(); }) {
                includes_df2 = model_.snapshots_include_dspark();
            }
            const bool df2_ok = includes_df2 && !model_.dflash2_dir.empty() && r->can_commit_ds &&
                                slot_dspark_valid[r->slot_id] && slot_dspark_written[r->slot_id] == pos;
            if (aligned_snapshots && (r->cache_keys.empty() || (snapshot_df2_rows && !df2_ok))) {
                prefix_cache.recycle_unused_snapshot(sid);
                return false;
            }
            if (!save_prefix_snapshot(model_, prefix_cache, r->slot_id, sid, df2_ok)) return false;
            if (sid >= 0) {
                snap_dspark_valid[sid] = df2_ok;
                snap_dspark_pos[sid] = df2_ok ? pos : 0;
            }
            return true;
        };

        metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                 prefix_cache.total_blocks());
        std::vector<float> logits;
        std::vector<float> verify_logits;
#if defined(WARPGRID_METAL)
        MgW8RouteController w8_route_s;
        uint64_t narrow_req_id = 0;
        // Cumulative counters are attributable to a single request only with
        // one slot. Sample waits at admission, after the first token and
        // at release. Existing decode counters start after the first token.
        // No sample submits work or waits for the GPU.
        const char* mg_diag_env = std::getenv("WARPGRID_MG_SERVER_DIAG");
        const bool mg_diag = max_slots == 1 && mg_diag_env && std::strcmp(mg_diag_env, "1") == 0 &&
                             tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer;
        struct DispatchCounts {
            uint64_t chained = 0, target = 0, down = 0, out = 0;
            uint64_t tree_cpu = 0, tree_gpu = 0, tree_split = 0;
            uint64_t waits = 0, walks = 0, deferred = 0, scalar = 0;
            bool tree_configured = false;
        } dispatch_start;
        auto read_dispatch = [&]() -> DispatchCounts {
            if constexpr (requires { model_.startup_diagnostics().int4_three_row; }) {
                const auto d = model_.startup_diagnostics();
                DispatchCounts counts{d.light_df2_chained_calls, d.light_target_verify_calls,
                                      d.light_int4_three_row_down_calls, d.light_int4_three_row_o_calls};
                if constexpr (requires { d.tree_cpu_calls; model_.df2_tree_config(); }) {
                    counts.tree_configured = model_.df2_tree_config().explicit_mode;
                    counts.tree_cpu = d.tree_cpu_calls;
                    counts.tree_gpu = d.tree_gpu_calls;
                    counts.tree_split = d.tree_split_calls;
                    counts.waits = d.wait_count;
                    counts.walks = d.tree_device_walks;
                    counts.deferred = d.tree_deferred_commits;
                    counts.scalar = d.tree_scalar_merges;
                }
                return counts;
            }
            return {};
        };
        uint64_t admission_waits = 0;
        uint64_t dispatch_req_id = 0;
        const char* trace_width_env = mg_metal ? std::getenv("WARPGRID_MG_WIDTH_TRACE") : nullptr;
        const bool trace_width = trace_width_env && std::strcmp(trace_width_env, "1") == 0;
#else
        constexpr bool trace_width = false;
#endif
#ifdef WARPGRID_MG_SERVER_PARITY
        const MgCacheProbe cache_probe(mg_metal);
#endif
        std::vector<MgWidthTrace> width_traces(trace_width ? max_slots : 0);

        auto ensure_blocks = [&](int sid, int end_pos) -> bool {
            int needed = (end_pos + kKvBlockSize - 1) / kKvBlockSize;
            if ((int)slot_blocks[sid].size() >= needed) return true;
            auto evict_idle_inplace_slot = [&]() -> bool {
                if (!use_inplace_cache) return false;
                int victim = -1;
                size_t victim_len = std::numeric_limits<size_t>::max();
                for (int s = 0; s < max_slots; ++s) {
                    if (s == sid || slot_used[s] || slot_blocks[s].empty()) continue;
                    if (slot_inplace_toks[s].size() < victim_len) {
                        victim_len = slot_inplace_toks[s].size();
                        victim = s;
                    }
                }
                if (victim < 0) return false;
                prefix_cache.release_slot_blocks(slot_blocks[victim]);
                slot_inplace_toks[victim].clear();
                slot_inplace_hwm[victim] = 0;
                if (align_prefill) slot_chunk_end[victim] = 0;
                if (tiled_prefill) slot_prompt_end[victim] = 0;
                if (replay_enabled) greedy_replay[victim].invalidate();
                slot_inplace_min_swa[victim] = 0;
                slot_dspark_valid[victim] = false;
                slot_dspark_start[victim] = -1;
                slot_dspark_written[victim] = 0;
                return true;
            };
            if (!reserve_slot_blocks(prefix_cache, slot_blocks[sid], needed, evict_idle_inplace_slot)) {
                metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                         prefix_cache.total_blocks());
                return false;
            }
            model_.set_slot_block_table(sid, slot_blocks[sid].data(), (int)slot_blocks[sid].size());
            metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                     prefix_cache.total_blocks());
            return true;
        };

        auto publish_slot = [&](const std::shared_ptr<RequestState>& r) {
            r->assigned_slot.store(r->slot_id, std::memory_order_release);
            SlotTelemetry st;
            st.slot_id = r->slot_id;
            st.req_id = r->req_id;
            st.active = true;
            st.pos = r->pos;
            st.cached_tokens = r->cached_tokens;
            st.generated = r->generated;
            st.dflash2_active = r->dspark_ready && !model_.dflash2_dir.empty();
            st.temperature = r->temperature;
            metrics_.update_slot(st);
            metrics_.update_cold_moe_metrics(collect_cold_moe_metrics(model_));
        };
        auto release_slot = [&](int sid, bool keep_inplace) {
#if defined(WARPGRID_METAL)
            if constexpr (requires { model_.discard_unsubmitted_tree_context(sid); }) {
                // No later request may observe this failed or cancelled slot.
                if (!keep_inplace && sid == 0) model_.discard_unsubmitted_tree_context(sid);
            }
            if (sid == 0 && dispatch_req_id) {
                const auto end = read_dispatch();
                char tree_counts[448]{};
                if (end.tree_configured)
                    std::snprintf(tree_counts, sizeof(tree_counts),
                        " tree_cpu_calls=%llu tree_gpu_calls=%llu tree_split_calls=%llu"
                        " wait_count=%llu prefill_wait_count=%llu decode_wait_count=%llu"
                        " tree_device_walks=%llu tree_deferred_commits=%llu tree_scalar_merges=%llu",
                        (unsigned long long)(end.tree_cpu - dispatch_start.tree_cpu),
                        (unsigned long long)(end.tree_gpu - dispatch_start.tree_gpu),
                        (unsigned long long)(end.tree_split - dispatch_start.tree_split),
                        (unsigned long long)(end.waits - admission_waits),
                        (unsigned long long)(dispatch_start.waits - admission_waits),
                        (unsigned long long)(end.waits - dispatch_start.waits),
                        (unsigned long long)(end.walks - dispatch_start.walks),
                        (unsigned long long)(end.deferred - dispatch_start.deferred),
                        (unsigned long long)(end.scalar - dispatch_start.scalar));
                fprintf(stderr, "[mg-dispatch] req=%llu light_df2_chained_calls=%llu "
                        "light_target_verify_calls=%llu light_int4_three_row_down_calls=%llu "
                        "light_int4_three_row_o_calls=%llu%s\n", (unsigned long long)dispatch_req_id,
                        (unsigned long long)(end.chained - dispatch_start.chained),
                        (unsigned long long)(end.target - dispatch_start.target),
                        (unsigned long long)(end.down - dispatch_start.down),
                        (unsigned long long)(end.out - dispatch_start.out), tree_counts);
                dispatch_req_id = 0;
            }
            // Include cancellation, but never attribute the last request's
            // counters to an admission that failed before prefill completed.
            if (sid == 0 && narrow_req_id != 0) {
                const auto& s = w8_route_s.stats();
                fprintf(stderr, "[warpgrid] req=%llu w8_route=%s w8_suffix_rounds=%llu "
                        "w8_suffix_accepted=%llu w8_df2_rounds=%llu w8_df2_accepted=%llu "
                        "w8_prompt_unavailable=%llu\n",
                        (unsigned long long)narrow_req_id, mg_w8_route_mode_name(w8_route_s.mode()),
                        (unsigned long long)s.suffix_rounds,
                        (unsigned long long)s.suffix_accepted, (unsigned long long)s.df2_rounds,
                        (unsigned long long)s.df2_accepted, (unsigned long long)s.prompt_unavailable);
                narrow_req_id = 0;
            }
#endif
            if (trace_width) width_traces[sid].flush(sid);
            if (!(use_inplace_cache && keep_inplace && !slot_inplace_toks[sid].empty())) {
                prefix_cache.release_slot_blocks(slot_blocks[sid]);
                slot_inplace_toks[sid].clear();
                slot_inplace_hwm[sid] = 0;
                if (align_prefill) slot_chunk_end[sid] = 0;
                if (tiled_prefill) slot_prompt_end[sid] = 0;
                if (replay_enabled) greedy_replay[sid].invalidate();
                slot_inplace_min_swa[sid] = 0;
                slot_dspark_valid[sid] = false;
                slot_dspark_start[sid] = -1;
                slot_dspark_written[sid] = 0;
            } else {
                slot_inplace_hwm[sid] = std::max(slot_inplace_hwm[sid], (int)slot_inplace_toks[sid].size());
            }
            slot_used[sid] = false;
            metrics_.clear_slot(sid);
            metrics_.update_cold_moe_metrics(collect_cold_moe_metrics(model_));
            metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                     prefix_cache.total_blocks());
        };

        auto finish_active_at = [&](size_t idx,
                                    const std::string& err = "",
                                    int status = 500,
                                    const char* type = "server_error",
                                    const char* code = "internal_error",
                                    bool keep_inplace = true) {
            auto& r = active[idx];
            if (r->hit_snap_id >= 0) {
                prefix_cache.release_snapshot_pin(r->hit_snap_id);
                r->hit_snap_id = -1;
            }
            int sid = r->slot_id;
            r->mark_done(err, status, type, code);
            if (sid >= 0 && sid < max_slots) {
                release_slot(sid, keep_inplace && !(mg_metal && r->cancelled.load(std::memory_order_relaxed)));
            }
            active.erase(active.begin() + (ptrdiff_t)idx);
        };

        auto drain_all_requests = [&](const std::string& reason, int status,
                                      const char* type, const char* code) {
            if (admitting_req) {
                auto r = std::move(admitting_req);
                if (r->hit_snap_id >= 0) {
                    prefix_cache.release_snapshot_pin(r->hit_snap_id);
                    r->hit_snap_id = -1;
                }
                int sid = r->slot_id;
                metrics_.on_dequeue();
                r->mark_done(reason, status, type, code);
                if (sid >= 0 && sid < max_slots && slot_used[sid]) {
                    release_slot(sid, false);
                }
            }
            while (!active.empty()) {
                finish_active_at(active.size() - 1, reason, status, type, code, false);
            }
            drain_pending_requests(sched_mu_, pending_, reason, status, type, code);
        };

        auto has_active_leader = [&]() -> bool {
            for (const auto& r : active) {
                if (!r->prefill_done && r->shared_checkpoint_pos > 0 && r->pos < r->shared_checkpoint_pos) {
                    return true;
                }
            }
            return false;
        };

        VcapCostTracker vcap_cost_tracker;
        const char* vcap_raw = getenv("WARPGRID_DFLASH2_VCAP");
        const bool vcap_explicit_off = (vcap_raw != nullptr && atoi(vcap_raw) == 0);
        const bool vcap_explicit_on = (vcap_raw != nullptr && atoi(vcap_raw) != 0);
        bool model_prefers_fixed_k = false;
        if constexpr (requires(const ModelT& m) { { m.prefers_fixed_spec_k() } -> std::same_as<bool>; }) {
            model_prefers_fixed_k = model_.prefers_fixed_spec_k();
        }
        const int force_verify_k = (getenv("WARPGRID_BATCH_K") != nullptr) ? atoi(getenv("WARPGRID_BATCH_K")) : 0;
#if defined(WARPGRID_METAL)
        const bool is_mg = (tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer);
        const char* chunk_env = std::getenv("WARPGRID_MG_PREFIX_CHUNKS");
        const bool mg_chunk_eligible = is_mg && max_slots == 1 && !use_inplace_cache;
        const bool mg_observed = mg_chunk_eligible && chunk_env && std::strcmp(chunk_env, "observed") == 0;
        ObservedEditHistory mg_edit_history;
        const bool mg_retain_tail = mg_observed || (chunk_env && std::strcmp(chunk_env, "retain") == 0);
        const bool mg_revision_snapshot = mg_retain_tail || (chunk_env && std::strcmp(chunk_env, "rolling") == 0);
        const bool mg_edit_snapshots = mg_revision_snapshot ||
                                       (chunk_env && std::strcmp(chunk_env, "adaptive") == 0);
        const bool mg_chunk_snapshots = mg_chunk_eligible &&
                                        (mg_edit_snapshots || (chunk_env && std::strcmp(chunk_env, "1") == 0));
        auto plan_snapshot_request = [&](RequestState& r) {
            if (!aligned_snapshots || r.snapshot_plan_ready) return;
            r.snapshot_plan_ready = true;
            const int plen = (int)r.prompt_ids.size();
            r.cp_positions = plan_prefill_checkpoints(plen, plen, 0, r.shared_checkpoint_pos, false,
                                                       model_.num_snapshots, r.system_checkpoint_pos);
            if (mg_chunk_snapshots)
                mg_add_snapshot_boundaries(r.cp_positions, model_.max_batch_tokens,
                                           model_.num_snapshots, snapshot_df2_rows);
            // This worker has no in-place, image, SSD or ragged path. Its
            // cache_keys copy is used solely for private radix operations.
            // A malformed key vector can neither acquire nor publish a hit.
            if (!r.images.empty() || !mg_mark_snapshot_calls(r.cache_keys, r.prompt_ids, r.cp_positions,
                                                             model_.max_batch_tokens, snapshot_df2_rows))
                r.cache_keys.clear();
        };
        const char* mg_spec_env = getenv("WARPGRID_MG_SPEC_POLICY");
        const auto mg_spec_parsed = muse_glimmer_parse_spec_policy_env(mg_spec_env);
        if (!mg_spec_parsed.valid && is_mg) {
            fprintf(stderr, "[warpgrid] Warning: invalid WARPGRID_MG_SPEC_POLICY='%s'; using auto\n", mg_spec_env);
        }
        const MgSpecPolicy mg_spec_policy = (MgSpecPolicy)mg_spec_parsed.mode;
        const bool mg_fixed_k = is_mg && !vcap_explicit_on &&
            (mg_spec_policy == MgSpecPolicy::Fixed ||
             (mg_spec_policy == MgSpecPolicy::Auto && model_prefers_fixed_k));
        const char* prompt_only_env = mg_metal ? std::getenv("WARPGRID_MG_TREE_PROMPT_ONLY") : nullptr;
        const bool prompt_only_requested = prompt_only_env && std::string_view(prompt_only_env) == "1";
        const bool prompt_only_tree = prompt_only_requested &&
            mg_fixed_k && !request_aligned_snapshots && use_inplace_cache &&
            max_slots == 1 && !model_.num_snapshots && align_prefill && tiled_prefill &&
            replay_enabled && !nvfp4_tiles && inplace_df2 > 0;
        const bool env_vcap_enabled = !vcap_explicit_off && !mg_fixed_k;
        const MgSpecPolicy eff_mg_spec_policy = (mg_spec_policy == MgSpecPolicy::Auto)
            ? MgSpecPolicy::Fixed : mg_spec_policy;
        const bool use_m3_mg_spec = is_mg &&
                                    (mg_spec_policy == MgSpecPolicy::VcapOnly ||
                                     mg_spec_policy == MgSpecPolicy::DraftOnly ||
                                     mg_spec_policy == MgSpecPolicy::Both);
        const MgM3SpecCostModel mg_m3_cost;
        std::vector<MgM3DraftLengthController> mg_draft_ctrls((size_t)std::max(1, max_slots));
        const auto w8_env_s = parse_mg_w8_route_env(std::getenv("WARPGRID_MG_W8_ROUTE"));
        const auto w8_mw_s = parse_mg_w8_max_w_env(std::getenv("WARPGRID_MG_W8_MAX_W"), 8);
        if (is_mg && w8_env_s.mode != MgW8RouteMode::Off) {
            const auto l_env_s = parse_mg_lookup_env(std::getenv("WARPGRID_MG_LOOKUP"));
            const auto w8_res_s = resolve_mg_w8_route(
                w8_env_s, w8_mw_s, l_env_s.mode, /*is_greedy=*/true,
                !model_.dflash2_dir.empty(), /*logits_override=*/false, max_slots, model_.draft_k);
            if (w8_res_s.effective != MgW8RouteMode::Off) {
                MgSuffixConfig scfg;
                scfg.upstream_compat = true;
                scfg.max_width = w8_res_s.max_w;
                bool calibrated = false;
                if constexpr (requires { model_.target_verify_capacity; model_.startup_diagnostics(); }) {
                    calibrated = mg_w8_calibrated(model_.startup_diagnostics(), model_.draft_k, w8_res_s.effective);
                }
                if (!w8_route_s.init(w8_res_s.effective, w8_res_s.max_w, MgDynamicEngramConfig{}, scfg, calibrated)) {
                    fprintf(stderr, "[warpgrid] CPU history route disabled (%s)\n", mg_w8_init_failure(w8_res_s.effective));
                }
            } else if (mg_w8_is_narrow(w8_env_s.mode)) {
                fprintf(stderr, "[warpgrid] CPU history route disabled (%s)\n", w8_res_s.reason.c_str());
            }
        }
        if constexpr (requires { model_.startup_diagnostics().int4_three_row; }) {
            if (mg_diag) {
                const auto d = model_.startup_diagnostics();
                fprintf(stderr, "[mg-startup] w8_route=%s w8_max_w=%d draft_k=%d "
                        "int4_three_row=%s quant_format=%s\n", mg_w8_route_mode_name(w8_route_s.mode()),
                        w8_route_s.max_w(), model_.draft_k, d.int4_three_row.c_str(), d.quant_format.c_str());
            }
        }
#ifdef WARPGRID_MG_SERVER_PARITY
        const bool probe_cut = cache_probe.cut;
#else
        constexpr bool probe_cut = false;
#endif
        [[maybe_unused]] const bool merge_tree_prefill = [&] {
            if constexpr (requires { model_.df2_tree_config().gpu_walk; }) {
                const char* opt = mg_metal ? std::getenv("WARPGRID_MG_TREE_PREFILL_MERGE") : nullptr;
                if (opt && std::strcmp(opt, "1") == 0) {
                    const bool on = model_.df2_tree_config().gpu_walk && mg_fixed_k && !force_verify_k &&
                        !w8_route_s.active() && !probe_cut && max_slots == 1 && use_inplace_cache &&
                        !model_.num_snapshots && model_.max_batch_tokens == kMgReuseChunk && model_.draft_k == 7;
                    fprintf(stderr, "[mg-tree-prefill-config] requested=1 enabled=%d\n", int(on));
                    return on;
                }
            }
            return false;
        }();
        tiles.resolve_branch(model_, mg_fixed_k, w8_route_s.mode() != MgW8RouteMode::Off, probe_cut);
        if (tiles.requested.branch)
            fprintf(stderr, "[mg-startup] branch_tiles=%d requested=1\n", int(branch_tiles));
        if constexpr (requires { model_.df2_tree_config().gpu_walk; model_.df2_tree_config().nodes; }) {
            if (prompt_only_requested) {
                const auto& tree = model_.df2_tree_config();
                const bool eligible = prompt_only_tree && tree.gpu_walk && tree.nodes == 7 && !branch_tiles &&
                    !w8_route_s.active() && force_verify_k == 0 && df2_swa > 0 && df2_cap - df2_swa >= 8;
                fprintf(stderr, "[mg-tree-prompt-only] requested=1 eligible=%d\n", int(eligible));
            }
        }
        if (mg_diag) {
            if (const char* reason = tiles.first_fallback())
                fprintf(stderr, "[mg-tile-fallback] reason=%s\n", reason);
        }
        (void)eff_mg_spec_policy;
#else
        constexpr bool mg_observed = false;
        const bool env_vcap_enabled = !vcap_explicit_off;
#endif

        auto reset_history = [&](const std::shared_ptr<RequestState>& r) {
#if defined(WARPGRID_METAL)
            if (mg_diag && r->slot_id == 0) {
                dispatch_req_id = r->req_id;
                dispatch_start = read_dispatch();
            }
            if (w8_route_s.active() && r->slot_id == 0) {
                if (r->temperature <= 0.0f) w8_route_s.reset_prompt(r->prompt_ids);
                else w8_route_s.reset();
                if (mg_w8_is_narrow(w8_route_s.mode()) && r->temperature <= 0.0f)
                    narrow_req_id = r->req_id;
            }
#endif
        };
        while (!stop_worker_) {
            // 1. Admit pending requests into free slots using cross-slot paged RadixPrefixCache!
            {
                std::unique_lock<std::mutex> lk(sched_mu_);
                if (active.empty() && pending_.empty()) {
                    sched_cv_.wait(lk, [&]() { return stop_worker_ || !pending_.empty(); });
                    if (stop_worker_) break;
                }
                prune_cancelled_pending_locked(pending_);
                while (!pending_.empty() && (int)active.size() < max_slots && !has_active_leader()) {
                    int first_free = -1;
                    for (int s = 0; s < max_slots; ++s) {
                        if (!slot_used[s]) { first_free = s; break; }
                    }
                    if (first_free < 0) break;

                    // Pick the pending request with the smallest remaining uncached prefill
                    // (so cache-hit requests aren't head-of-line blocked behind cold 30K prefills!).
                    size_t best_idx = 0;
                    int best_rem = std::numeric_limits<int>::max();
                    int best_peek_hit = 0;
                    int best_slot = first_free;
                    for (size_t i = 0; i < pending_.size(); ++i) {
#if defined(WARPGRID_METAL)
                        plan_snapshot_request(*pending_[i]);
#endif
                        const auto& cview = pending_[i]->cache_keys;
                        int hit = 0;
                        int chosen_slot = first_free;
                        if (use_inplace_cache) {
                            int best_s_hit = -1;
                            size_t best_s_len = std::numeric_limits<size_t>::max();
                            for (int s = 0; s < max_slots; ++s) {
                                if (slot_used[s]) continue;
                                const int sh = inplace_hit_for(s, *pending_[i]);
                                size_t slen = slot_inplace_toks[s].size();
                                if (sh > best_s_hit || (sh == best_s_hit && slen < best_s_len)) {
                                    best_s_hit = sh;
                                    best_s_len = slen;
                                    chosen_slot = s;
                                }
                            }
                            hit = std::max(0, best_s_hit);
                        } else {
                            hit = prefix_cache.peek_prefix_hit(cview);
                        }
                        int rem = (int)pending_[i]->prompt_ids.size() - hit;
                        if (rem < best_rem) {
                            best_rem = rem;
                            best_idx = i;
                            best_peek_hit = hit;
                            best_slot = chosen_slot;
                        }
                    }

                    auto req = pending_[best_idx];
                    const auto& req_cview = req->cache_keys;
                    int peek_hit = best_peek_hit;
                    int shared_lcp = 0;
                    // Queued requests must not change an isolated prefill partition.
                    if (!use_inplace_cache && !aligned_snapshots) {
                        for (size_t j = 0; j < pending_.size(); ++j) {
                            if (j == best_idx) continue;
                            const auto& other_cview = pending_[j]->cache_keys;
                            int lcp = compute_lcp_aligned(req_cview, other_cview);
                            if (lcp > peek_hit && lcp > shared_lcp) shared_lcp = lcp;
                        }
                    }

                    admitting_req = req;
                    pending_.erase(pending_.begin() + (ptrdiff_t)best_idx);
#if defined(WARPGRID_METAL)
                    if (mg_diag) admission_waits = read_dispatch().waits;
#endif
                    if (use_inplace_cache) {
                        int hwm = std::max(slot_inplace_hwm[best_slot], (int)slot_inplace_toks[best_slot].size());
                        const int inplace_hit = inplace_hit_for(best_slot, *req, &req->edit_lcp, &req->branch_lcp);
#ifdef WARPGRID_MG_SERVER_PARITY
                        if (mg_metal) {
                            const auto& old = slot_inplace_toks[best_slot];
                            const auto end = std::mismatch(old.begin(), old.end(), req_cview.begin(), req_cview.end());
                            const int lcp = (int)(end.first - old.begin());
                            const int raw = match_inplace_slot_prefix_lcp(old, req_cview, inplace_max_trunc);
                            const int candidate = partition_hit(best_slot, raw, (int)req_cview.size(), req->images.empty());
                            const bool swa = can_resume_sliding_kv_in_place(candidate, hwm, inplace_max_trunc,
                                slot_inplace_min_swa[best_slot], model_.cfg.sliding_window_size);
                            const char* reason = inplace_hit ? "ok" : old.empty() ? "cold" : !lcp ? "no_match" :
                                                 raw && !candidate ? "partition" : swa ? "df2" : "swa";
                            fprintf(stderr, "[mg-cache] req=%llu slot=%d committed=%zu hwm=%d lcp=%d hit=%d "
                                    "ds_start=%d ds_end=%d source=%s reason=%s\n",
                                    (unsigned long long)req->req_id, best_slot, old.size(), hwm, lcp, inplace_hit,
                                    slot_dspark_start[best_slot], slot_dspark_written[best_slot],
                                    inplace_hit ? "inplace" : "none", reason);
                        }
#endif
                        slot_used[best_slot] = true;
                        req->slot_id = best_slot;
                        req->hit_snap_id = -1;
                        req->shared_checkpoint_pos = 0;
                        // Replays preserve both original boundaries. An append
                        // can promote only the prefix certified at admission.
                        const bool replay = replay_enabled && inplace_hit && inplace_hit == (int)req_cview.size();
                        req->append_from = (fine_append || direct_append || first_append ||
                                            req->edit_lcp || req->branch_lcp) && !replay
                            ? slot_prompt_end[best_slot] : 0;
                        if constexpr (requires { model_.flush_pending_dspark_commit(); }) {
                            if (req->branch_lcp) model_.flush_pending_dspark_commit();
                        }
                        if (align_prefill && !replay) {
                            slot_chunk_end[best_slot] = tiled_prefill
                                ? inplace_hit - inplace_hit % kMgReuseChunk : inplace_hit;
                            if (tiled_prefill) slot_prompt_end[best_slot] = 0;
                            if (replay_enabled) greedy_replay[best_slot].invalidate();
                        }
                        if (inplace_hit > 0) {
                            slot_inplace_hwm[best_slot] = hwm;
                            slot_inplace_toks[best_slot].resize(inplace_hit);
                            req->cached_tokens = inplace_hit;
                            req->in_place_hit = true;
                        } else {
                            prefix_cache.release_slot_blocks(slot_blocks[best_slot]);
                            slot_inplace_toks[best_slot].clear();
                            slot_inplace_hwm[best_slot] = 0;
                            slot_inplace_min_swa[best_slot] = 0;
                            slot_dspark_valid[best_slot] = false;
                            slot_dspark_start[best_slot] = -1;
                            slot_dspark_written[best_slot] = 0;
                            req->cached_tokens = 0;
                            req->in_place_hit = false;
                        }
                    } else {
                        PrefixMatch match = prefix_cache.acquire_prefix(req_cview);
                        if (match.hit_tokens == 0 && model_.ssd_cache_enabled()) {
                            if (model_.import_prefix_from_ssd(req_cview, prefix_cache, match) &&
                                match.snap_id >= 0 && match.snap_id < (int)snap_dspark_valid.size()) {
                                snap_dspark_valid[match.snap_id] = false;
                                snap_dspark_pos[match.snap_id] = 0;
                            }
                        }
                        slot_used[first_free] = true;
                        slot_blocks[first_free] = std::move(match.phys_blocks);
                        req->slot_id = first_free;
                        req->cached_tokens = match.hit_tokens;
                        req->matched_prefix = match.matched_tokens;
#ifdef WARPGRID_MG_SERVER_PARITY
                        if (aligned_snapshots) {
                            const auto raw = prefix_cache.probe_text_prefix(req->prompt_ids);
                            req->matched_prefix = raw.matched_tokens;
                            req->snapshot_partition_miss = raw.hit_tokens && !match.hit_tokens;
                        }
#endif
                        req->hit_snap_id = match.snap_id;
                        req->in_place_hit = false;
                        if (shared_lcp > req->shared_checkpoint_pos) {
                            req->shared_checkpoint_pos = shared_lcp;
                        }
                    }
                    int admitted_slot = req->slot_id;
                    if (!slot_blocks[admitted_slot].empty()) {
                        model_.set_slot_block_table(admitted_slot, slot_blocks[admitted_slot].data(),
                                                    (int)slot_blocks[admitted_slot].size());
                    }
                    active.push_back(req);
                    admitting_req.reset();
                    metrics_.on_dequeue();
                    publish_slot(req);
                    if (shared_lcp > peek_hit) {
                        // Break so leader prefills & checkpoints shared_lcp before admitting followers
                        break;
                    }
                }
            }

            // 2. Chunked Prefill Interleaving:
            //    - Finish any tiny remaining prefills (<= 1 chunk, e.g. cache hits & short prompts) immediately.
            //    - If any request just finished prefill (generated < 4), go straight to decode so it emits
            //      its first visible SSE token without waiting behind a cold 30K prefill chunk.
            //    - Otherwise run ONE prefill chunk (max_chunk) on ONE prefilling request (leader first),
            //      then interleave batched decode steps for all ready-to-decode slots!
            int chunk = model_.max_batch_tokens;
            bool defer_heavy_for_ttft = false;
            size_t prefilling_cnt = 0;
            size_t decoding_cnt = 0;
            for (const auto& r : active) {
                if (r->prefill_done) {
                    ++decoding_cnt;
                    if (r->generated < 4) defer_heavy_for_ttft = true;
                } else {
                    ++prefilling_cnt;
                }
            }
            int max_heavy_chunks = max_heavy_prefill_chunks_per_iter(prefilling_cnt, decoding_cnt);
            int heavy_chunks_done = 0;

            for (size_t idx = 0; idx < active.size(); ) {
                auto& r = active[idx];
                if (r->prefill_done || r->prefill_initialized) { ++idx; continue; }
                if (r->cancelled.load(std::memory_order_relaxed)) {
                    finish_active_at(idx);
                    continue;
                }
                int plen = (int)r->prompt_ids.size();
                int clamped_max_tokens = clamp_max_tokens(plen, r->max_tokens, model_.max_seq_len);
                if (clamped_max_tokens <= 0) {
                    finish_active_at(idx, format_context_length_exceeded_message(plen, model_.max_seq_len),
                                     400, "invalid_request_error", "context_length_exceeded", true);
                    continue;
                }
                r->max_tokens = clamped_max_tokens;
                if (!ensure_blocks(r->slot_id, plen)) {
                    finish_active_at(idx, "KV cache block pool exhausted",
                                     503, "server_error", "kv_cache_exhausted", false);
                    continue;
                }
                bool restored_df2 = false;
                if (r->in_place_hit) {
                    r->pos = r->cached_tokens;
                } else if (r->cached_tokens > 0) {
                    int32_t hsid = r->hit_snap_id;
                    bool restore_ok = true;
                    if constexpr (requires {
                        { model_.restore_boundary_snapshot(r->slot_id, hsid, r->cached_tokens, false) } -> std::same_as<bool>;
                    }) {
                        const bool require_df2 = !model_.dflash2_dir.empty() && model_.draft_k > 0 &&
                            r->slot_id < model_.max_dspark_slots() &&
                            (aligned_snapshots || plen - r->cached_tokens < df2_swa);
                        restore_ok = (!require_df2 || can_resume_dflash2_from_snapshot(
                            true, r->slot_id, model_.max_dspark_slots(), model_.draft_k, hsid,
                            r->cached_tokens, snap_dspark_valid, snap_dspark_pos)) &&
                            model_.restore_boundary_snapshot(r->slot_id, hsid, r->cached_tokens, require_df2);
                    } else if constexpr (std::is_same_v<decltype(model_.restore_boundary_snapshot(r->slot_id, hsid)), bool>) {
                        restore_ok = model_.restore_boundary_snapshot(r->slot_id, hsid);
                    } else {
                        model_.restore_boundary_snapshot(r->slot_id, hsid);
                    }
#if defined(WARPGRID_METAL)
                    if (restore_ok && mg_chunk_snapshots && mg_retain_tail && r->images.empty() &&
                        r->cached_tokens == compute_prefill_checkpoint_end(plen, plen, 0, false)) {
                        prefix_cache.prefer_restored_tail(hsid);
                    }
#endif
                    prefix_cache.release_snapshot_pin(hsid);
                    r->hit_snap_id = -1;
                    if (!restore_ok) {
                        prefix_cache.invalidate_snapshot(hsid);
                        if (hsid >= 0 && hsid < (int)snap_dspark_valid.size()) {
                            snap_dspark_valid[hsid] = false;
                            snap_dspark_pos[hsid] = 0;
                        }
                        prefix_cache.release_slot_blocks(slot_blocks[r->slot_id]);
                        r->cached_tokens = 0;
                        if (!ensure_blocks(r->slot_id, plen)) {
                            finish_active_at(idx, "KV cache block pool exhausted",
                                             503, "server_error", "kv_cache_exhausted", false);
                            continue;
                        }
                        model_.reset_cache(r->slot_id);
                        slot_dspark_valid[r->slot_id] = false;
                        slot_dspark_start[r->slot_id] = -1;
                        slot_dspark_written[r->slot_id] = 0;
                        r->pos = 0;
                    } else {
                        bool is_ngram_spec = false;
                        if constexpr (requires { model_.spec_ngram; }) {
                            is_ngram_spec = model_.spec_ngram && model_.dflash2_dir.empty();
                        }
                        restored_df2 = is_ngram_spec
                            ? (r->slot_id < model_.max_dspark_slots() && model_.draft_k > 0)
                            : can_resume_dflash2_from_snapshot(
                                  !model_.dflash2_dir.empty(),
                                  r->slot_id,
                                  model_.max_dspark_slots(),
                                  model_.draft_k,
                                  hsid,
                                  r->cached_tokens,
                                  snap_dspark_valid,
                                  snap_dspark_pos);
                        slot_dspark_valid[r->slot_id] = restored_df2;
                        const int swa_r = model_.dspark_swa_window();
                        slot_dspark_start[r->slot_id] = restored_df2 ? ((swa_r > 0) ? std::max(0, r->cached_tokens - swa_r) : 0) : -1;
                        slot_dspark_written[r->slot_id] = restored_df2 ? r->cached_tokens : 0;
                        r->pos = r->cached_tokens;
                    }
                } else {
                    model_.reset_cache(r->slot_id);
                    r->pos = 0;
                }
#ifdef WARPGRID_MG_SERVER_PARITY
                if (mg_metal && !use_inplace_cache) {
                    fprintf(stderr, "[mg-cache] req=%llu slot=%d committed=0 hwm=0 lcp=%d hit=%d "
                            "ds_start=%d ds_end=%d source=%s reason=%s\n",
                            (unsigned long long)r->req_id, r->slot_id, r->matched_prefix, r->cached_tokens,
                            slot_dspark_start[r->slot_id], slot_dspark_written[r->slot_id],
                            r->cached_tokens ? "snapshot" : "none",
                            r->cached_tokens ? "ok" : r->snapshot_partition_miss ? "partition" : "cold");
                }
#endif
                if constexpr (requires { model_.spec_seed_history(r->slot_id, r->prompt_ids.data(), r->cached_tokens); }) {
                    if (r->cached_tokens > 0 &&
                        model_.spec_seed_history(r->slot_id, r->prompt_ids.data(), r->cached_tokens)) {
                        restored_df2 = true;
                        slot_dspark_valid[r->slot_id] = true;
                        const int swa_s = model_.dspark_swa_window();
                        slot_dspark_start[r->slot_id] = (swa_s > 0) ? std::max(0, r->cached_tokens - swa_s) : 0;
                        slot_dspark_written[r->slot_id] = r->cached_tokens;
                    }
                }
                if (!r->images.empty() && has_image_tokens_at_or_after(r->prompt_ids, tok_.image_token_id, r->pos)) {
                    try {
                        model_.prepare_slot_vision(r->slot_id, r->images, r->prompt_ids, tok_.image_token_id);
                    } catch (const std::exception& e) {
                        finish_active_at(idx, e.what(), 400, "invalid_request_error", "vision_error", false);
                        continue;
                    }
                } else {
                    model_.clear_slot_vision(r->slot_id);
                    if (!r->images.empty()) {
                        if constexpr (requires(ModelT& m) {
                            m.prepare_slot_mrope(r->slot_id, r->images, r->prompt_ids, tok_.image_token_id);
                        }) {
                            model_.prepare_slot_mrope(r->slot_id, r->images, r->prompt_ids, tok_.image_token_id);
                        }
                    }
                }
                r->can_commit_ds = false;
                if (r->slot_id < model_.max_dspark_slots() && model_.draft_k > 0) {
                    const int sid = r->slot_id, cached = r->cached_tokens;
                    // Check the retained interval itself before shortening it.
                    // A long new suffix may rebuild DF2 from scratch, never bridge a gap.
                    const bool reuse = cached > 0 && (r->in_place_hit || restored_df2) && slot_dspark_valid[sid] &&
                        can_resume_dspark_in_place(slot_dspark_start[sid], slot_dspark_written[sid],
                                                   cached, cached, df2_swa, df2_cap);
                    if (reuse && df2_cap > 0)
                        slot_dspark_start[sid] = std::max(slot_dspark_start[sid], slot_dspark_written[sid] - df2_cap);
                    if (!reuse) slot_dspark_start[sid] = -1;
                    slot_dspark_valid[sid] = reuse;
                    slot_dspark_written[sid] = cached;
                    r->can_commit_ds = !cached || reuse || (df2_swa > 0 && plen - cached >= df2_swa);
                }
                bool unhashed_images = !r->images.empty() && r->cache_keys.empty();
                int cache_lim = unhashed_images
                    ? cacheable_text_prefix_len(r->prompt_ids, tok_.image_token_id, true)
                    : plen;
                r->cp_shared = (!use_inplace_cache && r->shared_checkpoint_pos > r->pos &&
                                r->shared_checkpoint_pos <= cache_lim && r->shared_checkpoint_pos < plen)
                    ? r->shared_checkpoint_pos : 0;
                if (!aligned_snapshots) {
                    r->cp_positions = !use_inplace_cache
                        ? plan_prefill_checkpoints(plen, cache_lim, r->pos, r->cp_shared, unhashed_images,
                                                   model_.num_snapshots, r->system_checkpoint_pos)
                        : std::vector<int>{};
                }
#if defined(WARPGRID_METAL)
                if (!aligned_snapshots && mg_observed) {
                    mg_edit_history.begin_request(r->prompt_ids, r->matched_prefix, !r->images.empty());
                }
                if (!aligned_snapshots && mg_chunk_snapshots && r->images.empty()) {
                    if (!mg_edit_snapshots ||
                        !plan_edit_checkpoints(r->cp_positions, r->pos, r->matched_prefix,
                                               r->cp_shared, r->system_checkpoint_pos, model_.num_snapshots)) {
                        add_prefill_chunk_checkpoints(r->cp_positions, r->pos, chunk, model_.num_snapshots);
                    } else if (mg_revision_snapshot) {
                        const int observed = mg_observed
                            ? mg_edit_history.observe(r->matched_prefix, model_.num_snapshots) : 0;
                        add_revision_checkpoint(r->cp_positions, r->matched_prefix, chunk, model_.num_snapshots,
                                                observed);
                    }
                }
#endif
                // Replanning from a hit can move later cuts when slots are scarce.
                // On a failed restore pos is zero, so all original cuts run again.
                r->cp_idx = aligned_snapshots
                    ? std::upper_bound(r->cp_positions.begin(), r->cp_positions.end(), r->pos) - r->cp_positions.begin()
                    : 0;
                r->prefill_initialized = true;
                ++idx;
            }

            if (model_.supports_ragged_prefill()) {
                while (true) {
                    std::vector<RaggedPrefillCandidate> cands;
                    std::vector<int> cand_lens(active.size(), 0);
                    bool leader_active = has_active_leader();
                    for (size_t idx = 0; idx < active.size(); ++idx) {
                        auto& r = active[idx];
                        if (r->prefill_done || r->cancelled.load(std::memory_order_relaxed) || r->grammar_active()) continue;
                        int plen = (int)r->prompt_ids.size();
                        int p = r->pos;
                        int rem = plen - p;
                        bool is_tiny = (rem <= chunk);
                        bool is_leader = (r->cp_shared > 0 && p < r->cp_shared);
                        int n = std::min(chunk, rem);
                        int next_cp = (r->cp_idx < r->cp_positions.size()) ? r->cp_positions[r->cp_idx] : 0;
                        if (next_cp > 0 && p < next_cp && p + n > next_cp) {
                            n = next_cp - p;
                        }
                        cand_lens[idx] = n;
                        bool eligible = is_tiny && (!leader_active || is_leader);
                        cands.push_back({idx, n, !r->images.empty(), false, eligible});
                    }
                    auto sel = plan_ragged_prefill_batch(cands, chunk, model_.cfg.sliding_window_size, max_slots);
                    if (sel.empty()) break;

                    int B = (int)sel.size();
                    std::vector<int32_t> h_tokens;
                    std::vector<int32_t> h_tok_slots;
                    std::vector<int32_t> h_tok_pos;
                    std::vector<int32_t> h_slots(B);
                    std::vector<int32_t> h_offsets(B + 1, 0);
                    std::vector<int32_t> h_out(B, 0);
                    std::vector<float> b_temps(B), b_top_ps(B), b_min_ps(B);
                    std::vector<int> b_top_ks(B);
                    std::vector<std::mt19937*> b_rngs(B);
                    bool any_stoch = false;
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[sel[b]];
                        int p = r->pos;
                        int n = cand_lens[sel[b]];
                        h_slots[b] = r->slot_id;
                        h_offsets[b] = (int32_t)h_tokens.size();
                        bool is_final_chunk = (p + n == (int)r->prompt_ids.size());
                        b_temps[b] = is_final_chunk ? r->temperature : 0.0f;
                        b_top_ps[b] = r->top_p;
                        b_top_ks[b] = r->top_k;
                        b_min_ps[b] = is_final_chunk ? r->min_p : 0.0f;
                        b_rngs[b] = &r->rng;
                        if (b_temps[b] > 0.0f) any_stoch = true;
                        for (int t = 0; t < n; ++t) {
                            h_tokens.push_back(r->prompt_ids[p + t]);
                            h_tok_slots.push_back(r->slot_id);
                            h_tok_pos.push_back(p + t);
                        }
                    }
                    h_offsets[B] = (int32_t)h_tokens.size();

                    int min_pos = h_tok_pos[0];
                    for (int t = 1; t < h_offsets[B]; ++t) min_pos = std::min(min_pos, h_tok_pos[t]);
                    int common_pages = use_inplace_cache ? 0
                        : compute_common_prefix_pages(slot_blocks, h_slots.data(), B, min_pos, model_.cfg.rel_extent);
                    model_.set_common_prefix_pages(common_pages);

                    model_.forward_ragged_prefill_greedy(
                        h_tokens.data(), h_tok_slots.data(), h_tok_pos.data(),
                        h_slots.data(), h_offsets.data(), B, h_offsets[B], h_out.data(),
                        any_stoch ? b_temps.data() : nullptr,
                        any_stoch ? b_top_ps.data() : nullptr,
                        any_stoch ? b_top_ks.data() : nullptr,
                        any_stoch ? b_rngs.data() : nullptr,
                        any_stoch ? b_min_ps.data() : nullptr);

                    std::vector<size_t> finished_indices;
                    for (int b = 0; b < B; ++b) {
                        size_t aidx = sel[b];
                        auto& r = active[aidx];
                        int plen = (int)r->prompt_ids.size();
                        int p = r->pos;
                        int n = cand_lens[aidx];
                        bool last = (p + n == plen);
                        if (use_inplace_cache) {
                            slot_inplace_toks[r->slot_id].insert(
                                slot_inplace_toks[r->slot_id].end(),
                                r->prompt_ids.begin() + p,
                                r->prompt_ids.begin() + p + n);
                        }
                        if (r->can_commit_ds) {
                            // Keep the requested DF2 rewind slack for in-place slots. Otherwise
                            // a single attention window suffices at each planned boundary.
                            int next_cp_target = (r->cp_idx < r->cp_positions.size() && r->cp_positions[r->cp_idx] > 0)
                                                 ? std::min(plen, r->cp_positions[r->cp_idx]) : plen;
                            int tail_start = prefill_df2_rows > 0 ? std::max(0, next_cp_target - prefill_df2_rows) : 0;
                            if (p + n > tail_start) {
                                int skip = std::max(0, tail_start - p);
                                model_.commit_dspark_context(n - skip, p + skip, r->slot_id, h_offsets[b] + skip);
                                note_dspark(r->slot_id, p + skip, p + n);
                                r->dspark_ready = slot_dspark_valid[r->slot_id];
                            }
                        }
                        p += n;
                        r->pos = p;
                        publish_slot(r);
                        int next_cp = (r->cp_idx < r->cp_positions.size()) ? r->cp_positions[r->cp_idx] : 0;
                        if (next_cp > 0 && p == next_cp) {
                            r->cp_idx++;
                            int32_t sid = prefix_cache.alloc_snapshot(mg_observed && r->images.empty());
                            const int32_t attached_sid = save_snapshot(r, sid, p)
                                ? prefix_cache.publish_prefix(r->cache_keys, p / kKvBlockSize, slot_blocks[r->slot_id], sid)
                                : -1;
                            metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                                     prefix_cache.total_blocks());
                            if (attached_sid >= 0 && model_.ssd_cache_enabled()) {
                                const bool exp_ok = model_.export_prefix_to_ssd(
                                    r->slot_id, r->cache_keys, p / kKvBlockSize,
                                    slot_blocks[r->slot_id], attached_sid);
                                if constexpr (requires(const ModelT& m) { m.ssd_only_snapshots(); }) {
                                    if (!exp_ok && model_.ssd_only_snapshots()) {
                                        prefix_cache.invalidate_snapshot(attached_sid);
                                    }
                                }
                            }
                            if (sid >= 0 && attached_sid != sid && sid < (int)snap_dspark_valid.size()) {
                                snap_dspark_valid[sid] = false;
                                snap_dspark_pos[sid] = 0;
                            }
                            model_.set_slot_block_table(r->slot_id, slot_blocks[r->slot_id].data(),
                                                        (int)slot_blocks[r->slot_id].size());
                        }
                        if (last) {
                            int32_t first_tok = h_out[b];
                            r->prefill_done = true;
                            r->last_tok = first_tok;
                            r->think_tracker.on_token(first_tok);
                            r->dry_tracker.on_token(first_tok);
                            r->generated = 1;
                            r->push_token(first_tok);
                            reset_history(r);
                            publish_slot(r);
                            defer_heavy_for_ttft = true;
                            if (tok_.is_stop_token(first_tok) || r->generated >= r->max_tokens) {
                                finished_indices.push_back(aidx);
                            }
                        }
                    }
                    for (auto it = finished_indices.rbegin(); it != finished_indices.rend(); ++it) {
                        finish_active_at(*it);
                    }
                }
            }

            for (size_t idx = 0; idx < active.size(); ) {
                auto& r = active[idx];
                if (r->prefill_done) { ++idx; continue; }
                if (r->cancelled.load(std::memory_order_relaxed)) {
                    finish_active_at(idx);
                    continue;
                }
                int plen = (int)r->prompt_ids.size();

                int rem = plen - r->pos;
                bool is_tiny = (rem <= chunk);
                bool is_leader = (r->cp_shared > 0 && r->pos < r->cp_shared);
                if (!is_tiny) {
                    if (heavy_chunks_done >= max_heavy_chunks || defer_heavy_for_ttft) { ++idx; continue; }
                    if (has_active_leader() && !is_leader) { ++idx; continue; }
                }

                int prefill_chunk = chunk;
                if constexpr (requires(const ModelT& m) { m.prefill_mega_chunk_size(); }) {
                    prefill_chunk = std::max(chunk, model_.prefill_mega_chunk_size());
                }
                int p = r->pos;
                if (tiled_prefill)
                    prefill_chunk = mg_tiled_prefill_limit(p);
                int next_cp = (r->cp_idx < r->cp_positions.size()) ? r->cp_positions[r->cp_idx] : 0;
#ifdef WARPGRID_MG_SERVER_PARITY
                if (!cache_probe.valid_cut(r->req_id, r->cached_tokens, plen, use_inplace_cache,
                                           !r->cp_positions.empty())) {
                    finish_active_at(idx, "Expected a fresh full prompt and an interior probe cut",
                                     400, "invalid_request_error", "invalid_probe_cut", false);
                    continue;
                }
                prefill_chunk = cache_probe.chunk(p, prefill_chunk);
#endif
                int min_suffix_rows = 0;
                if constexpr (requires(const ModelT& m) { m.exact_decoder_suffix_min_rows(); }) {
                    min_suffix_rows = model_.exact_decoder_suffix_min_rows();
                }
                ExactDecoderSuffixPlan splan = plan_exact_decoder_suffix_chunk(
                    p, prefill_chunk, plen, next_cp, min_suffix_rows,
                    r->decoder_suffix_origin, true, kKvBlockSize);
                int n = splan.chunk_len;
                bool encoder_only = splan.encoder_only;
                bool last = (p + n == plen);
                const bool replay = replay_enabled && r->in_place_hit && r->cached_tokens == plen;
                if (r->branch_lcp) {
                    const int base = slot_chunk_end[r->slot_id];
                    if (!branch_tiles || !last || replay || encoder_only || !r->in_place_hit ||
                        !r->can_commit_ds || r->slot_id != 0 || !MgGreedyReplay::eligible(*r) ||
                        mg_branch_tile_hit(base, r->append_from, plen, r->branch_lcp, model_.max_seq_len) != p ||
                        !mg_short_final_resume(base, r->cached_tokens, p, n, plen))
                        throw std::runtime_error("invalid branch tile partition");
#ifdef WARPGRID_MG_SERVER_PARITY
                    if (cache_probe.trace)
                        fprintf(stderr, "[mg-branch-tile] base=%d previous=%d matched=%d pos=%d rows=%d\n",
                                base, r->append_from, r->branch_lcp, p, n);
#endif
                }
                const bool edit_step = fine_edit && r->edit_lcp && last && !replay && !encoder_only &&
                    r->in_place_hit && r->can_commit_ds && r->slot_id == 0 && MgGreedyReplay::eligible(*r) &&
                    mg_fine_edit_resume(slot_chunk_end[r->slot_id], r->append_from, r->edit_lcp,
                                        r->cached_tokens, p, n, plen);
                if (r->edit_lcp && !edit_step) throw std::runtime_error("invalid fine edit partition");
                const bool first_step = first_append && last && !replay && !encoder_only && r->images.empty() &&
                    mg_first_append_resume(slot_chunk_end[r->slot_id], r->append_from, r->cached_tokens,
                                           p, n, plen, first_append);
                const bool fine_step = fine_append && last && !replay && !encoder_only && r->images.empty() &&
                    mg_fine_append_resume(slot_chunk_end[r->slot_id], r->append_from, r->cached_tokens, p, n, plen);
                const int direct_panel = direct_append && last && !replay && !encoder_only && r->images.empty()
                    ? mg_direct_append_resume(slot_chunk_end[r->slot_id], r->append_from, r->cached_tokens, p, n,
                                              plen, direct32_append, direct64_append) : 0;
                // A short suffix must use the original projection and
                // attention routes, including any deferred assistant commit.
                [[maybe_unused]] auto tile_scope = [&] {
                    if constexpr (requires { model_.short_tiled_prefill_scope(0, 0, 0, 0); }) {
                        using Scope = decltype(model_.short_tiled_prefill_scope(0, 0, 0, 0));
                        if (short_tiles && !replay && p == r->cached_tokens && p % kMgReuseChunk &&
                            n < kMgReuseMinRows) {
                            const int base = slot_chunk_end[r->slot_id];
                            if constexpr (requires { model_.fine_tiled_edit_scope(0, 0, 0, 0, 0, 0, 0); }) {
                                if (edit_step)
                                    return model_.fine_tiled_edit_scope(base, r->append_from, r->edit_lcp,
                                                                        p, n, r->slot_id, plen);
                            }
                            if constexpr (requires { model_.first_tiled_append_scope(0, 0, 0, 0, 0, 0, 0); }) {
                                if (first_step)
                                    return model_.first_tiled_append_scope(base, r->append_from, p, n,
                                                                           r->slot_id, plen, first_append);
                            }
                            if constexpr (requires { model_.direct_tiled_append_scope(0, 0, 0, 0, 0, 0, 0); }) {
                                if (direct_panel)
                                    return model_.direct_tiled_append_scope(base, r->append_from, p, n,
                                                                            r->slot_id, plen, direct_panel);
                            }
                            if constexpr (requires { model_.fine_tiled_append_scope(0, 0, 0, 0, 0, 0); }) {
                                if (fine_step)
                                    return model_.fine_tiled_append_scope(base, r->append_from, p, n, r->slot_id, plen);
                            }
                            if constexpr (requires { model_.short_final_tiled_prefill_scope(0, 0, 0, 0, 0); }) {
                                if (partial_tiles && !encoder_only && last &&
                                    mg_short_final_resume(base, r->cached_tokens, p, n, plen))
                                    return model_.short_final_tiled_prefill_scope(base, p, n, r->slot_id, plen);
                            }
                            if (encoder_only || !mg_short_tile_resume(base, r->cached_tokens, p, n, plen))
                                throw std::runtime_error("invalid short prefill partition");
                            return model_.short_tiled_prefill_scope(base, p, n, r->slot_id);
                        }
                        return Scope{};
                    } else {
                        return false;
                    }
                }();
                if constexpr (requires(ModelT& m, int rem) { m.set_prefill_tail_remaining(rem); }) {
                    if (!replay) model_.set_prefill_tail_remaining(plen - (p + n));
                }
                if constexpr (requires(ModelT& m, bool eo, int so) { m.set_prefill_decoder_suffix(eo, so); }) {
                    if (!replay) model_.set_prefill_decoder_suffix(encoder_only, encoder_only ? 0 : splan.suffix_origin);
                }
                if constexpr (requires(ModelT& m, bool pf) { m.set_next_forward_is_prefill(pf); }) {
                    if (!replay) model_.set_next_forward_is_prefill(true);
                }
                int32_t first_tok = 0;
#if defined(WARPGRID_METAL)
                const auto try_prefill_merge = [&] {
                    if constexpr (requires { model_.try_continue_tree_prefill(r->prompt_ids.data(),
                                                n, p, r->slot_id, r->cached_tokens, &first_tok); }) {
                        // The first call can never borrow an earlier request's
                        // pending projection, even at a contiguous position.
                        if (p > r->cached_tokens && !encoder_only && r->can_commit_ds && r->images.empty() &&
                            r->temperature == 0 && !r->grammar && !r->dry_tracker.enabled() &&
                            !r->cancel_layers && !r->cancel_last_layers && r->max_tokens >= 9 &&
                            !r->think_tracker.may_trigger_within(8))
                            return model_.try_continue_tree_prefill(r->prompt_ids.data() + p, n, p,
                                r->slot_id, r->cached_tokens, last ? &first_tok : nullptr);
                    }
                    return false;
                };
#endif
                if (replay) {
                    // The normal prefill call waits for deferred writes. Make
                    // the same check before publishing any replayed output.
                    if constexpr (requires { model_.flush_pending_dspark_commit(); })
                        model_.flush_pending_dspark_commit();
                    first_tok = greedy_replay[r->slot_id].first;
                    r->dspark_ready = r->can_commit_ds && slot_dspark_valid[r->slot_id];
                } else if (last && (r->temperature > 0.0f || r->grammar_constraining())) {
                    model_.forward_logits(r->prompt_ids.data() + p, n, p, logits, r->slot_id);
                    if (r->grammar_constraining()) {
                        r->grammar->apply_mask(logits.data(), (int)logits.size());
                    }
                    first_tok = sample_token(logits, r->temperature, r->top_p, r->rng,
                                             model_.cfg.final_logit_softcapping, -1, 0.0f, r->top_k, r->min_p);
#if defined(WARPGRID_METAL)
                } else if (merge_tree_prefill && try_prefill_merge()) {
                    if (mg_diag)
                        fprintf(stderr, "[mg-tree-prefill-merge] req=%llu pos=%d rows=%d final=%d\n",
                                (unsigned long long)r->req_id, p, n, int(last));
#endif
                } else if (!last) {
                    if constexpr (requires { model_.forward_kv_only_checked(r->prompt_ids.data(), n, p,
                                                                     r->slot_id, 0, &r->cancelled); }) {
                        const int limit = short_tiles && !encoder_only && r->images.empty() ? r->cancel_layers : 0;
                        if (!model_.forward_kv_only_checked(r->prompt_ids.data() + p, n, p, r->slot_id,
                                                            limit, &r->cancelled)) {
                            // Never commit DF2, advance the watermark or save a replay after cancellation.
                            finish_active_at(idx, "", 500, "server_error", "cancelled", false);
                            continue;
                        }
                    } else if constexpr (requires(ModelT& m, const int32_t* t, int cnt, int pos, int sid) {
                        m.forward_kv_only(t, cnt, pos, sid);
                    }) {
                        model_.forward_kv_only(r->prompt_ids.data() + p, n, p, r->slot_id);
                    } else {
                        (void)model_.forward_and_greedy(r->prompt_ids.data() + p, n, p, r->slot_id);
                    }
                } else if constexpr (requires { model_.forward_and_greedy_checked(r->prompt_ids.data(), n, p,
                                                                                    r->slot_id, first_tok, 0, &r->cancelled); }) {
                    const int limit = short_tiles && !encoder_only && r->images.empty() && !r->grammar_active()
                        ? r->cancel_last_layers : 0;
                    if (!model_.forward_and_greedy_checked(r->prompt_ids.data() + p, n, p, r->slot_id,
                                                           first_tok, limit, &r->cancelled)) {
                        finish_active_at(idx, "", 500, "server_error", "cancelled", false);
                        continue;
                    }
                } else {
                    first_tok = model_.forward_and_greedy(r->prompt_ids.data() + p, n, p, r->slot_id);
                }
                // The client can disconnect while a command buffer is in flight,
                // including when the first generated token exhausts the budget.
                if (mg_metal && r->cancelled.load(std::memory_order_relaxed)) {
                    finish_active_at(idx);
                    continue;
                }
                const bool tile_complete = tiled_prefill && !replay && r->images.empty() && !encoder_only &&
                    (edit_step || first_step || direct_panel || fine_step ||
                     mg_tiled_complete_step(slot_chunk_end[r->slot_id], r->cached_tokens, p, n, plen, tile_options));
                if constexpr (requires { model_.last_prefill_logits(); model_.cfg.vocab_size; }) {
                    if (replay_enabled && !replay && last && !encoder_only && MgGreedyReplay::eligible(*r) &&
                        (tiled_prefill ? tile_complete : p == slot_chunk_end[r->slot_id]) &&
                        n > 0 && n <= model_.max_batch_tokens)
                        greedy_replay[r->slot_id].remember(plen, first_tok, model_.cfg.vocab_size);
                }
#ifdef WARPGRID_MG_SERVER_PARITY
                if (cache_probe.trace) {
                    fprintf(stderr, "[mg-prefill] req=%llu slot=%d pos=%d rows=%d prompt=%d hit=%d "
                            "cut=%d checkpoint=%d encoder=%d\n", (unsigned long long)r->req_id,
                            r->slot_id, p, n, plen, r->cached_tokens, cache_probe.cut, next_cp, int(encoder_only));
                }
                if constexpr (requires { model_.last_prefill_logits(); }) {
                    if (last && !encoder_only && mg_metal) {
                        const int v = model_.cfg.vocab_size;
                        if (replay && greedy_replay[r->slot_id].logits.size() != (size_t)v) {
                            finish_active_at(idx, "Missing replay probe logits", 500, "server_error",
                                             "probe_replay_error", false);
                            continue;
                        }
                        const float* raw = replay ? greedy_replay[r->slot_id].logits.data()
                                                  : model_.last_prefill_logits();
                        const bool finite = std::all_of(raw, raw + v, [](float x) { return std::isfinite(x); });
                        if (replay_enabled && !replay && greedy_replay[r->slot_id].prompt_end != 0) {
                            if (finite && !cache_probe.cut) greedy_replay[r->slot_id].logits.assign(raw, raw + v);
                            else greedy_replay[r->slot_id].invalidate();
                        }
                        if (finite && !cache_probe.write_logits(r->req_id, raw, v)) {
                            finish_active_at(idx, "Could not save private probe logits", 500, "server_error",
                                             "probe_io_error", false);
                            continue;
                        }
                        const auto digest = ::wg_sha256_bytes_hex(raw, size_t(v) * sizeof(float));
                        const int best = (int)(std::max_element(raw, raw + v) - raw);
                        fprintf(stderr, "[mg-logits] req=%llu count=%d sha256=%s finite=%d argmax=%d\n",
                                (unsigned long long)r->req_id, v, digest.c_str(), int(finite), best);
                    }
                }
#endif
                if (encoder_only) {
                    r->decoder_suffix_origin = splan.suffix_origin;
                    if (use_inplace_cache) {
                        int exact_swa = exact_decoder_suffix_min_valid_swa(
                            splan.suffix_origin, min_suffix_rows, model_.cfg.sliding_window_size);
                        slot_inplace_min_swa[r->slot_id] = std::max(slot_inplace_min_swa[r->slot_id], exact_swa);
                    }
                }
                if (use_inplace_cache) {
                    const auto& cvec = r->cache_keys;
                    if (tiled_prefill) {
                        if (tile_complete) {
                            if (last) slot_prompt_end[r->slot_id] = plen;
                            else slot_chunk_end[r->slot_id] = p + n;
                        }
                    } else if (align_prefill && !last && n == model_.max_batch_tokens &&
                               p == slot_chunk_end[r->slot_id] && r->images.empty() && !encoder_only) {
                        slot_chunk_end[r->slot_id] = p + n;
                    }
#ifdef WARPGRID_MG_SERVER_PARITY
                    if (cache_probe.cut) {
                        // No incomplete prefix is available for a later request, even on cancellation.
                        if (last) slot_inplace_toks[r->slot_id] = cvec;
                    } else
#endif
                    slot_inplace_toks[r->slot_id].insert(
                        slot_inplace_toks[r->slot_id].end(),
                        cvec.begin() + p,
                        cvec.begin() + p + n);
                }
                int committed_rows = 0;
                if (!replay && r->can_commit_ds && !encoder_only) {
                    // Keep the requested DF2 rewind slack for in-place slots. Otherwise
                    // a single attention window suffices at each planned boundary.
                    int next_cp_target = (r->cp_idx < r->cp_positions.size() && r->cp_positions[r->cp_idx] > 0)
                                         ? std::min(plen, r->cp_positions[r->cp_idx]) : plen;
                    int tail_start = prefill_df2_rows > 0 ? std::max(0, next_cp_target - prefill_df2_rows) : 0;
                    if (p + n > tail_start) {
                        // Align the assistant too. Otherwise a different prompt
                        // length can turn this full projection into a short
                        // one, even if the target reused only whole chunks.
                        int skip = align_prefill ? 0 : std::max(0, tail_start - p);
                        model_.commit_dspark_context(n - skip, p + skip, r->slot_id, skip);
                        committed_rows = n - skip;
                        note_dspark(r->slot_id, p + skip, p + n);
                        r->dspark_ready = slot_dspark_valid[r->slot_id];
                    }
                }
                if (r->branch_lcp && (committed_rows != n || !r->dspark_ready))
                    throw std::runtime_error("incomplete branch DF2 commit");
                if (aligned_snapshots && !last &&
                    (encoder_only || !mg_snapshot_call_matches(r->cache_keys, p, n, committed_rows)))
                    r->cache_keys.clear(); // suppress all subsequent publication on a dispatch mismatch
                p += n;
                r->pos = p;
                publish_slot(r);

                if (next_cp > 0 && p == next_cp) {
                    r->cp_idx++;
                    int32_t sid = aligned_snapshots && r->cache_keys.empty()
                        ? -1 : prefix_cache.alloc_snapshot(mg_observed && r->images.empty());
                    const int32_t attached_sid = save_snapshot(r, sid, p)
                        ? prefix_cache.publish_prefix(r->cache_keys, p / kKvBlockSize, slot_blocks[r->slot_id], sid)
                        : -1;
                    metrics_.update_kv_usage(prefix_cache.total_blocks() - prefix_cache.free_block_count(),
                                             prefix_cache.total_blocks());
                    if (attached_sid >= 0 && model_.ssd_cache_enabled()) {
                        const bool exp_ok = model_.export_prefix_to_ssd(
                            r->slot_id, r->cache_keys, p / kKvBlockSize,
                            slot_blocks[r->slot_id], attached_sid);
                        if constexpr (requires(const ModelT& m) { m.ssd_only_snapshots(); }) {
                            if (!exp_ok && model_.ssd_only_snapshots()) {
                                prefix_cache.invalidate_snapshot(attached_sid);
                            }
                        }
                    }
                    if (sid >= 0 && attached_sid != sid && sid < (int)snap_dspark_valid.size()) {
                        snap_dspark_valid[sid] = false;
                        snap_dspark_pos[sid] = 0;
                    }
                    model_.set_slot_block_table(r->slot_id, slot_blocks[r->slot_id].data(),
                                                (int)slot_blocks[r->slot_id].size());
                }
                if (!is_tiny) ++heavy_chunks_done;

                if (last) {
#ifdef WARPGRID_MG_SERVER_PARITY
                    // A terminal first token has no decode call to encode the
                    // deferred assistant projection. Keep its dispatch evidence
                    // with this request, before the token can reach the client.
                    if constexpr (requires { model_.flush_pending_dspark_commit(); }) {
                        if (cache_probe.trace && short_tiles && committed_rows > 0 &&
                            (r->max_tokens == 1 || tok_.is_stop_token(first_tok)))
                            model_.flush_pending_dspark_commit();
                    }
#endif
                    r->prefill_done = true;
                    r->last_tok = first_tok;
                    r->think_tracker.on_token(first_tok);
                    r->dry_tracker.on_token(first_tok);
                    if (r->grammar) r->grammar->on_token(first_tok);
                    r->generated = 1;
                    r->push_token(first_tok);
                    reset_history(r);
                    publish_slot(r);
                    defer_heavy_for_ttft = true;
                    if (tok_.is_stop_token(first_tok) || r->generated >= r->max_tokens) {
                        finish_active_at(idx);
                        continue;
                    }
                } else if (!is_tiny && heavy_chunks_done < max_heavy_chunks && !defer_heavy_for_ttft &&
                           (!has_active_leader() || is_leader)) {
                    continue;
                }
                ++idx;
            }

            if (active.empty()) continue;

            // Collect ready-to-decode slots
            std::vector<size_t> dec_indices;
            dec_indices.reserve(active.size());
            for (size_t i = 0; i < active.size(); ++i) {
                if (active[i]->prefill_done) dec_indices.push_back(i);
            }
            bool any_prefilling = (dec_indices.size() < active.size());

            // If more requests arrived and we have free slots (and aren't waiting on a leader),
            // admit them before decoding unless we have new decoders waiting for their first visible token!
            bool has_pending = false;
            {
                std::lock_guard<std::mutex> lk(sched_mu_);
                has_pending = !pending_.empty();
            }
            if (dec_indices.empty()) continue;
            if (has_pending && (int)active.size() < max_slots && !has_active_leader() && !defer_heavy_for_ttft) {
                continue;
            }

            // 3. Single active request on slot 0 with DSpark / N-gram enabled -> speculative decode!
            bool skip_batched_spec = false;
            if (!any_prefilling && active.size() == 1 && (!has_pending || (int)active.size() >= max_slots) && active[0]->slot_id == 0 &&
                !active[0]->grammar_constraining() &&
                can_use_speculative_slot(active[0]->dspark_ready, model_.draft_k, active[0]->slot_id,
                                         model_.max_dspark_slots(), false, active[0]->temperature))
            {
                auto& r = active[0];
                if (r->cancelled) {
                    finish_active_at(0);
                    continue;
                }
                bool is_df2 = !model_.dflash2_dir.empty();
                int rem = r->max_tokens - r->generated;
                if (rem <= 0) {
                    finish_active_at(0);
                    continue;
                }
                int ctx_rem = std::max(0, model_.max_seq_len - r->pos - 1);
                int cur_k = is_df2 ? std::min(model_.draft_k, ctx_rem)
                                   : std::min(std::min(r->dyn_k, model_.draft_k), std::min(rem, ctx_rem));
#if defined(WARPGRID_METAL)
                const bool use_m3_draft_ctrl = is_df2 && use_m3_mg_spec &&
                    (mg_spec_policy == MgSpecPolicy::DraftOnly || mg_spec_policy == MgSpecPolicy::Both);
                const bool use_m3_vcap = is_df2 && use_m3_mg_spec &&
                    (mg_spec_policy == MgSpecPolicy::VcapOnly || mg_spec_policy == MgSpecPolicy::Both);
                if (is_df2 && use_m3_mg_spec && r->generated <= 1) {
                    mg_draft_ctrls[(size_t)r->slot_id].reset(std::min(model_.draft_k, 7));
                }
                if (use_m3_draft_ctrl && cur_k >= 1) {
                    cur_k = mg_draft_ctrls[(size_t)r->slot_id].select_draft_k(
                        model_.draft_k, rem, ctx_rem, kMaxDraftTokens, kMaxDraftTokens - 1);
                }
#endif
                const int planned_k = is_df2 && cur_k == std::min(model_.draft_k, ctx_rem)
                    ? model_.draft_k : cur_k;
                if (mg_metal) cur_k = mg_round_candidates(cur_k, rem, ctx_rem + 1);
                if (cur_k >= 1) {
                constexpr int target_rows = std::max(kMaxDraftTokens, kMgW8MaxVerifyWidth);
                int32_t drafts[target_rows], verify_in[target_rows], verify_out[target_rows];
                bool need_logits_verify = (r->temperature > 0.0f) || r->think_tracker.may_trigger_within(cur_k + 1);
                DraftTokenDist h_q_dists[kMaxDraftTokens] = {};
                std::vector<std::vector<std::pair<double, int32_t>>> q_vec;
                const std::vector<std::vector<std::pair<double, int32_t>>>* q_ptr = nullptr;
                int verify_k = cur_k;
                bool did_chained_verify = false;
                bool did_w8_cpu_verify = false;
#if defined(WARPGRID_METAL)
                MgW8RoundDecision w8_dec_s{};
#endif
                auto t_vcap0 = std::chrono::steady_clock::now();
#if defined(WARPGRID_METAL)
                const bool round_vcap_active = use_m3_vcap || (!use_m3_mg_spec && env_vcap_enabled);
#else
                const bool round_vcap_active = env_vcap_enabled;
#endif
                const bool can_chain = is_df2 && r->slot_id == 0 && r->temperature <= 0.0f && !need_logits_verify &&
                    !r->grammar_active() && !r->dry_tracker.enabled() &&
                    force_verify_k == 0 && !round_vcap_active;
                if (can_chain) {
#if defined(WARPGRID_METAL)
                    if (w8_route_s.active()) {
                        int capacity = 0;
                        if constexpr (requires { model_.target_verify_capacity; })
                            capacity = model_.target_verify_capacity;
                        w8_dec_s = w8_route_s.select_round(
                            r->last_tok, ctx_rem, rem, capacity,
                            [&](int32_t t) { return tok_.is_stop_token(t); }, r->pos, cur_k);
                        // The single-slot Metal loader allocates both tap stride and
                        // SWA padding for at least max(max_batch_tokens, 16) rows.
                        const int rows = std::max(model_.max_batch_tokens, 16);
                        const auto plan = mg_history_plan(r->pos, model_.max_seq_len, rem, w8_dec_s.verify_w,
                            std::min(capacity, target_rows), rows, rows, max_slots,
                            [&](int n){ return r->think_tracker.may_trigger_within(n); }, w8_route_s.mode());
                        if (w8_dec_s.use_cpu_verify && plan.allowed() &&
                            w8_dec_s.verify_k == plan.physical_rows - 1 &&
                            ensure_blocks(r->slot_id, plan.logical_end)) {
                            verify_k = w8_dec_s.verify_k;
                            for (int j = 0; j < verify_k; ++j) drafts[j] = w8_dec_s.cand.tokens[(size_t)j];
                            did_w8_cpu_verify = true;
                        } else if (w8_dec_s.use_cpu_verify) {
                            w8_dec_s = {}; // no cursor, acceptance or history from a rejected plan
                        }
                    }
#endif
                }
                if (!did_w8_cpu_verify && !ensure_blocks(r->slot_id, r->pos + cur_k + 1)) {
                    finish_active_at(0, "KV cache block pool exhausted",
                                     503, "server_error", "kv_cache_exhausted", false);
                    continue;
                }
                MgTreeRound tree;
                int tree_prompt = 0;
                const char* tree_reason = nullptr;
#if defined(WARPGRID_METAL)
                if constexpr (requires {
                    model_.df2_tree_config().gpu_walk;
                    { model_.run_df2_tree_round(r->last_tok, r->pos, cur_k, rem, 0, tree, &r->cancelled, 0) }
                        -> std::same_as<bool>;
                }) {
                    const auto& tc = model_.df2_tree_config();
                    if (tc.active()) {
                        if (r->temperature > 0.0f) tree_reason = "sampling";
                        else if (r->grammar_active()) tree_reason = "grammar";
                        else if (need_logits_verify) tree_reason = "budget";
                        else if (w8_route_s.active()) tree_reason = "w8";
                        else if (!can_chain || !r->images.empty() || r->dry_tracker.is_armed()) tree_reason = "route";
                        else if (cur_k != 7) tree_reason = "tail";
                        else {
                            try {
                                // Only cur_k+1 input positions were reserved. A larger
                                // node budget changes the private scratch rows only.
                                // Exact replay and the tiled edit/append policies can
                                // never resume past the previous prompt. Raw LCP and
                                // branch reuse do not provide that guarantee.
                                if (prompt_only_tree && tc.gpu_walk && tc.nodes == 7 && !branch_tiles &&
                                    r->slot_id == 0 && slot_dspark_valid[0] &&
                                    slot_prompt_end[0] == int(r->prompt_ids.size()) &&
                                    slot_inplace_toks[0].size() == size_t(r->pos) &&
                                    mg_tree_prompt_covered(slot_prompt_end[0], r->pos, slot_chunk_end[0],
                                                           slot_dspark_start[0], slot_dspark_written[0],
                                                           df2_swa, df2_cap))
                                    tree_prompt = slot_prompt_end[0];
                                if (model_.run_df2_tree_round(r->last_tok, r->pos, cur_k, rem, 0, tree, &r->cancelled,
                                                              tree_prompt)) {
                                    if (tree.cancelled) {
                                        if (trace_width)
                                            width_traces[r->slot_id].append(r->req_id, r->slot_id,
                                                {r->pos, rem, planned_k, cur_k, tc.nodes, tc.nodes + 1,
                                                 0, 0, "cancel", "cancel", false, 0, 0, "cancel"});
                                        finish_active_at(0, "", 500, "server_error", "cancelled", false);
                                        continue;
                                    }
                                    if (tree.rows != tc.nodes + 1 || tree.count < 1 || tree.count > cur_k + 1 ||
                                        tree.count > rem || tree.input[0] != r->last_tok)
                                        throw std::logic_error("Tree DF2 returned an invalid path");
                                    verify_k = tree.rows - 1;
                                    std::copy_n(tree.input.begin() + 1, tree.accepted(), drafts);
                                    tree_reason = "ok";
                                } else tree_reason = "unsupported";
                            } catch (const std::exception& e) {
                                // A submitted command may have changed the durable KV.
                                // Never retry this request or reuse the slot's old prefix.
                                fprintf(stderr, "[mg-tree] round failed: %s\n", e.what());
                                finish_active_at(0, "Tree DF2 verification failed", 500, "server_error",
                                                 "tree_verification_failed", false);
                                continue;
                            }
                        }
                    } else if (tc.explicit_mode) tree_reason = tc.reason;
                }
#endif
                if (can_chain && !tree.rows) {
                    if (!did_w8_cpu_verify) {
                        if constexpr (requires(ModelT& m, int32_t a, int p, int k, int32_t* d, int32_t* v, int s) {
                            { m.draft_and_verify_greedy_round(a, p, k, d, v, s) } -> std::same_as<bool>;
                        }) {
                            did_chained_verify = model_.draft_and_verify_greedy_round(
                                r->last_tok, r->pos, cur_k, drafts, verify_out, 0);
                        }
                    }
                }
                if (tree.rows) {
                    // Target KV is durable. The assistant may use the same
                    // pending projection as the ordinary chained path.
                } else if (did_w8_cpu_verify) {
                    // CPU candidate already staged in drafts[0..verify_k-1]; target verify runs below.
                } else if (did_chained_verify) {
                    verify_k = cur_k;
                } else if (is_df2 && r->temperature > 0.0f) {
                    DFlash2SelectParams sel_p{};
                    sel_p.inv_temp = 1.0f / r->temperature;
                    sel_p.top_p = r->top_p;
                    sel_p.top_k = r->top_k;
                    sel_p.softcap = model_.cfg.final_logit_softcapping;
                    std::uniform_real_distribution<float> udist(0.0f, 1.0f);
                    for (int j = 0; j < cur_k; ++j) sel_p.u[j] = udist(r->rng);
                    model_.draft_tokens(r->last_tok, r->pos, cur_k, drafts, 0, &sel_p, h_q_dists);
                    if (force_verify_k > 0) {
                        verify_k = std::min(cur_k, force_verify_k);
#if defined(WARPGRID_METAL)
                    } else if (use_m3_vcap && cur_k > 1) {
                        float confs[kMaxDraftTokens];
                        for (int j = 0; j < cur_k; ++j) confs[j] = h_q_dists[j].pre_conf;
                        verify_k = mg_m3_select_verify_k(cur_k, rem, ctx_rem, confs, r->pos, mg_m3_cost);
                    } else if (use_m3_mg_spec) {
                        verify_k = cur_k;
#endif
                    } else if (env_vcap_enabled && cur_k > 1) {
                        float confs[kMaxDraftTokens];
                        for (int j = 0; j < cur_k; ++j) confs[j] = h_q_dists[j].pre_conf;
                        verify_k = select_vcap_verify_k(1, cur_k, rem, model_.max_batch_tokens, confs, cur_k, r->pos, model_.tp_size, &vcap_cost_tracker);
                    }
                    q_vec = draft_token_dists_to_vec(h_q_dists, verify_k);
                    q_ptr = &q_vec;
                } else if (is_df2) {
                    model_.draft_tokens(r->last_tok, r->pos, cur_k, drafts, 0, nullptr, h_q_dists);
                    if (force_verify_k > 0) {
                        verify_k = std::min(cur_k, force_verify_k);
#if defined(WARPGRID_METAL)
                    } else if (use_m3_vcap && cur_k > 1) {
                        float confs[kMaxDraftTokens];
                        for (int j = 0; j < cur_k; ++j) confs[j] = h_q_dists[j].pre_conf;
                        verify_k = mg_m3_select_verify_k(cur_k, rem, ctx_rem, confs, r->pos, mg_m3_cost);
                    } else if (use_m3_mg_spec) {
                        verify_k = cur_k;
#endif
                    } else if (env_vcap_enabled && cur_k > 1) {
                        float confs[kMaxDraftTokens];
                        for (int j = 0; j < cur_k; ++j) confs[j] = h_q_dists[j].pre_conf;
                        verify_k = select_vcap_verify_k(1, cur_k, rem, model_.max_batch_tokens, confs, cur_k, r->pos, model_.tp_size, &vcap_cost_tracker);
                    }
                } else {
                    verify_k = try_draft_tokens_compat(model_, r->last_tok, r->pos, cur_k, drafts, 0);
                }
                if (r->grammar_active() && verify_k > 0) {
                    int32_t trig = r->grammar->trigger_token_id();
                    if (r->last_tok == trig) {
                        verify_k = 0;
                    } else {
                        for (int j = 0; j < verify_k; ++j) {
                            if (drafts[j] == trig) {
                                verify_k = 0;
                                break;
                            }
                        }
                    }
                }
                if (verify_k <= 0) {
                    // SPEC-21: Zero-overhead fallthrough on N-gram miss -> normal T=1 sub-graphed decode
                    skip_batched_spec = true;
                } else {
                verify_in[0] = r->last_tok;
                std::copy_n(drafts, tree.rows ? tree.accepted() : verify_k, verify_in + 1);
                if (!tree.rows && !did_chained_verify && !need_logits_verify && r->dry_tracker.may_penalize_block(drafts, verify_k)) {
                    need_logits_verify = true;
                }
                int acc = 0;
                int32_t next_tok = 0;
                if (tree.rows) {
                    acc = tree.accepted();
                    next_tok = tree.next();
                } else if (did_chained_verify) {
                    for (int j = 0; j < verify_k; ++j) {
                        if (verify_out[j] == drafts[j]) ++acc;
                        else break;
                    }
                    next_tok = verify_out[acc];
                } else if (!need_logits_verify) {
                    model_.forward_verify_greedy(verify_in, verify_k + 1, r->pos, verify_out);
                    for (int j = 0; j < verify_k; ++j) {
                        if (verify_out[j] == drafts[j]) ++acc;
                        else break;
                    }
                    next_tok = verify_out[acc];
                } else {
                    auto sr = model_.forward_verify_sampled(
                        verify_in, verify_k + 1, r->pos, r->temperature, r->top_p, r->rng,
                        &r->think_tracker, r->top_k, q_ptr, r->min_p, &r->dry_tracker);
                    acc = sr.accepted;
                    next_tok = sr.next_token;
                }
                if (mg_metal && r->cancelled.load(std::memory_order_relaxed)) {
                    // The verifier has already written tentative target KV.
                    // Invalidate this slot before any subsequent admission.
                    if (trace_width)
                        width_traces[r->slot_id].append(r->req_id, r->slot_id,
                            {r->pos, rem, planned_k, cur_k, verify_k, verify_k + 1, 0, 0, "cancel", "cancel", false});
                    finish_active_at(0, "", 500, "server_error", "cancelled", false);
                    continue;
                }
                const auto extent = mg_metal
                    ? mg_draft_commit(drafts, acc, next_tok, rem, [&](int32_t t) { return tok_.is_stop_token(t); })
                    : MgDraftCommit{acc, std::min(acc + 1, rem), false};
                if (tree.prompt_only_terminal && (!tree_prompt || !tree.rows ||
                    (!extent.stop && extent.emitted != rem))) {
                    finish_active_at(0, "Tree DF2 terminal mismatch", 500, "server_error", "tree_commit_failed", false);
                    continue;
                }
                if (tree.rows && (extent.emitted != tree.count || extent.accepted != tree.accepted())) {
                    finish_active_at(0, "Tree DF2 commit mismatch", 500, "server_error", "tree_commit_failed", false);
                    continue;
                }
                acc = extent.accepted;
                r->spec_steps.fetch_add(1, std::memory_order_relaxed);
                r->spec_drafted.fetch_add(verify_k, std::memory_order_relaxed);
                r->spec_accepted.fetch_add(acc, std::memory_order_relaxed);
                if (is_df2) r->used_dflash2.store(true, std::memory_order_relaxed);
                if (!is_df2 && verify_k > 0) {
                    if (acc == verify_k && r->dyn_k < model_.draft_k) r->dyn_k++;
                    else if (acc <= verify_k - 2 && r->dyn_k > 3) r->dyn_k--;
                }
                const int emitted = extent.emitted;
                if (trace_width) {
                    const int actual = (did_w8_cpu_verify || !is_df2) ? verify_k : cur_k;
                    const char* source = tree.rows ? tree.source : did_w8_cpu_verify ? "history" : !is_df2 ? "ngram"
                        : did_chained_verify ? "chained" : need_logits_verify ? "sampled" : "df2";
                    width_traces[r->slot_id].append(r->req_id, r->slot_id,
                        {r->pos, rem, planned_k, actual, verify_k, verify_k + 1, acc, emitted, source,
                         mg_width_limit(model_.draft_k, planned_k, actual, verify_k, rem, ctx_rem + 1,
                                        did_w8_cpu_verify, false), extent.stop,
                         tree.depth, tree.branches, tree_reason});
                }
                if (!tree.rows && emitted < verify_k + 1) model_.rollback_conv_states(emitted);
                if (use_inplace_cache && (r->images.empty() || !r->cache_keys.empty())) {
                    slot_inplace_hwm[r->slot_id] = std::max(slot_inplace_hwm[r->slot_id],
                                                             r->pos + (tree.rows ? emitted : verify_k + 1));
                    slot_inplace_toks[r->slot_id].insert(
                        slot_inplace_toks[r->slot_id].end(),
                        verify_in,
                        verify_in + emitted);
                }
                if (!tree.rows) model_.commit_dspark_context(emitted, r->pos);
                note_dspark(r->slot_id, r->pos, r->pos + emitted);
                if (tree.prompt_only_terminal) {
                    // Keep the original ring eviction bound, target high-water mark,
                    // and LCP length. Advertise only the projected assistant rows.
                    slot_dspark_written[0] = r->pos;
#if defined(WARPGRID_MG_SERVER_PARITY) && defined(WARPGRID_METAL)
                    if (mg_diag)
                        fprintf(stderr, "[mg-prompt-terminal] req=%llu prompt=%d start=%d end=%d count=%d stop=%d\n",
                                (unsigned long long)r->req_id, tree_prompt, slot_dspark_start[0], r->pos,
                                emitted, int(extent.stop));
#endif
                }
                if (is_df2) {
                    double round_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_vcap0).count();
                    vcap_cost_tracker.observe(1, verify_k + 1, r->pos, round_ms, model_.tp_size);
#if defined(WARPGRID_METAL)
                    if (use_m3_draft_ctrl) {
                        mg_draft_ctrls[(size_t)r->slot_id].observe(
                            cur_k, verify_k, acc, emitted, round_ms, model_.draft_k, mg_m3_cost, r->pos);
                    }
#endif
                }

                bool done = false;
                for (int j = 0; j < acc && !done && r->generated < r->max_tokens; ++j) {
                    r->think_tracker.on_token(drafts[j]);
                    r->dry_tracker.on_token(drafts[j]);
                    if (r->grammar) r->grammar->on_token(drafts[j]);
                    r->push_token(drafts[j]);
                    r->generated++;
                    if (tok_.is_stop_token(drafts[j])) done = true;
                }
                if (!done && r->generated < r->max_tokens) {
                    r->last_tok = next_tok;
                    r->think_tracker.on_token(r->last_tok);
                    r->dry_tracker.on_token(r->last_tok);
                    if (r->grammar) r->grammar->on_token(r->last_tok);
                    r->push_token(r->last_tok);
                    r->generated++;
                    if (tok_.is_stop_token(r->last_tok)) done = true;
                }
                r->pos += emitted;
#if defined(WARPGRID_METAL)
                if (w8_route_s.active() && r->slot_id == 0 && r->temperature <= 0.0f) {
                    const bool has_na = (!done && r->generated < r->max_tokens);
                    w8_route_s.commit_round(verify_in[0], drafts, acc, emitted, has_na, next_tok, r->pos, w8_dec_s,
                                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_vcap0).count());
                }
#endif
                publish_slot(r);
                if (done || r->generated >= r->max_tokens) {
                    finish_active_at(0);
                }
                continue;
                } // else (verify_k > 0)
                }
            }

            // 3b. Batched DSpark speculative decode for B = 1..2 active sequences on DSpark slots (0..1)!
            if (!skip_batched_spec && can_run_batched_speculative((int)dec_indices.size(), model_.max_dspark_slots(), model_.draft_k)) {
                int B = (int)dec_indices.size();
                bool all_ds = true;
                bool any_stochastic = false;
                int min_rem = 1000000;
                int min_ctx_rem = 1000000;
                for (int b = 0; b < B; ++b) {
                    auto& r = active[dec_indices[b]];
                    if (r->grammar_constraining() ||
                        !can_use_speculative_slot(r->dspark_ready, model_.draft_k, r->slot_id,
                                                  model_.max_dspark_slots(), r->cancelled, r->temperature)) {
                        all_ds = false;
                        break;
                    }
                    if (r->temperature > 0.0f || r->think_tracker.may_trigger_within(model_.draft_k + 1)) any_stochastic = true;
                    min_rem = std::min(min_rem, r->max_tokens - r->generated);
                    min_ctx_rem = std::min(min_ctx_rem, std::max(0, model_.max_seq_len - r->pos - 1));
                }
                int eff_rem = std::min((B > 1 && min_rem >= 1) ? model_.draft_k : min_rem, min_ctx_rem);
                if (mg_metal) eff_rem = mg_round_candidates(model_.draft_k, min_rem, min_ctx_rem + 1);
                int batch_k = select_batch_verify_k(!model_.dflash2_dir.empty(), B, model_.draft_k, eff_rem, model_.max_batch_tokens);
                if constexpr (requires(const ModelT& m) { m.effective_batch_draft_k(B, batch_k, any_stochastic); }) {
                    batch_k = model_.effective_batch_draft_k(B, batch_k, any_stochastic);
                } else if constexpr (requires(const ModelT& m) { m.effective_batch_draft_k(B, batch_k); }) {
                    batch_k = model_.effective_batch_draft_k(B, batch_k);
                }
                if (all_ds && batch_k >= 1 && B <= kMaxDFlash2Slots && B * (batch_k + 1) <= kSampledVerifyMaxRows) {
                    int L = batch_k + 1;
                    int32_t drafts[kMaxDFlash2Slots][kMaxDraftTokens];
                    int32_t verify_in[kSampledVerifyMaxRows], verify_out[kSampledVerifyMaxRows];
                    int32_t h_slots[kMaxDFlash2Slots], h_pos[kMaxDFlash2Slots];
                    bool blocks_ok = true;
                    for (int b = 0; b < B; ++b) {
                        if (!ensure_blocks(active[dec_indices[b]]->slot_id, active[dec_indices[b]]->pos + L)) { blocks_ok = false; break; }
                    }
                    if (blocks_ok) {
                    bool is_df2 = !model_.dflash2_dir.empty();
                    int32_t h_anchors[kMaxDFlash2Slots];
                    DFlash2SelectParams h_sel_params[kMaxDFlash2Slots];
                    DraftTokenDist h_batch_q[kMaxDFlash2Slots * kMaxDraftTokens];
                    int32_t flat_drafts[kMaxDFlash2Slots * kMaxDraftTokens];
                    float confs[kMaxDFlash2Slots * kMaxDraftTokens];
                    std::vector<std::vector<std::pair<double, int32_t>>> b_q_vecs[kMaxDFlash2Slots];
                    const std::vector<std::vector<std::pair<double, int32_t>>>* b_q_ptrs[kMaxDFlash2Slots] = {};
                    int max_seq_pos = 0;
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[dec_indices[b]];
                        h_slots[b] = r->slot_id;
                        h_pos[b] = r->pos;
                        if (r->pos > max_seq_pos) max_seq_pos = r->pos;
                        h_anchors[b] = r->last_tok;
                        h_sel_params[b] = {};
                        h_sel_params[b].softcap = model_.cfg.final_logit_softcapping;
                        if (is_df2 && r->temperature > 0.0f) {
                            h_sel_params[b].inv_temp = 1.0f / r->temperature;
                            h_sel_params[b].top_p = r->top_p;
                            h_sel_params[b].top_k = r->top_k;
                            std::uniform_real_distribution<float> udist(0.0f, 1.0f);
                            for (int j = 0; j < batch_k; ++j) h_sel_params[b].u[j] = udist(r->rng);
                        } else {
                            h_sel_params[b].inv_temp = 0.0f;
                            h_sel_params[b].top_p = 1.0f;
                            h_sel_params[b].top_k = 0;
                        }
                    }
                    int draft_k_batch = is_df2 ? std::min(model_.draft_k, std::max(batch_k, 1)) : batch_k;
                    auto t_vcap_batch0 = std::chrono::steady_clock::now();
                    if (is_df2 && B > 1) {
                        model_.draft_tokens_batch(
                            h_anchors, h_pos, h_slots, B, draft_k_batch,
                            flat_drafts, any_stochastic ? h_sel_params : nullptr,
                            h_batch_q);
                        if (force_verify_k > 0) {
                            batch_k = std::min(batch_k, force_verify_k);
                        } else if (env_vcap_enabled && draft_k_batch > 1 && should_use_batch_vcap(is_df2, B, any_stochastic)) {
                            for (int b = 0; b < B; ++b) {
                                for (int j = 0; j < draft_k_batch; ++j) {
                                    confs[(size_t)b * draft_k_batch + j] = h_batch_q[(size_t)b * draft_k_batch + j].pre_conf;
                                }
                            }
                            int vk = select_vcap_verify_k(B, batch_k, eff_rem, model_.max_batch_tokens, confs, draft_k_batch, max_seq_pos, model_.tp_size, &vcap_cost_tracker);
                            batch_k = select_adaptive_batch_verify_k(is_df2, B, vk);
                        } else {
                            batch_k = select_adaptive_batch_verify_k(is_df2, B, batch_k);
                        }
                        L = batch_k + 1;
                        for (int b = 0; b < B; ++b) {
                            verify_in[b * L + 0] = h_anchors[b];
                            for (int j = 0; j < batch_k; ++j) {
                                drafts[b][j] = flat_drafts[(size_t)b * draft_k_batch + j];
                                verify_in[b * L + j + 1] = drafts[b][j];
                            }
                            if (active[dec_indices[b]]->temperature > 0.0f) {
                                b_q_vecs[b] = draft_token_dists_to_vec(h_batch_q + (size_t)b * draft_k_batch, batch_k);
                                b_q_ptrs[b] = &b_q_vecs[b];
                            }
                        }
                    } else {
                        int max_non_df2_k = 0;
                        for (int b = 0; b < B; ++b) {
                            auto& r = active[dec_indices[b]];
                            if (is_df2 && r->temperature > 0.0f) {
                                model_.draft_tokens(r->last_tok, r->pos, draft_k_batch, drafts[b], r->slot_id,
                                                    &h_sel_params[b], h_batch_q + (size_t)b * draft_k_batch);
                            } else if (is_df2) {
                                model_.draft_tokens(r->last_tok, r->pos, draft_k_batch, drafts[b], r->slot_id,
                                                    nullptr, h_batch_q + (size_t)b * draft_k_batch);
                            } else {
                                int got = try_draft_tokens_compat(model_, r->last_tok, r->pos, draft_k_batch, drafts[b], r->slot_id);
                                if (got < 0) got = 0;
                                if (got > draft_k_batch) got = draft_k_batch;
                                for (int j = got; j < draft_k_batch; ++j) drafts[b][j] = r->last_tok;
                                if (got > max_non_df2_k) max_non_df2_k = got;
                            }
                        }
                        if (!is_df2) {
                            batch_k = std::min(batch_k, max_non_df2_k);
                            L = batch_k + 1;
                        }
                        if (is_df2) {
                            if (force_verify_k > 0) {
                                batch_k = std::min(draft_k_batch, force_verify_k);
                            } else if (env_vcap_enabled && draft_k_batch > 1) {
                                for (int b = 0; b < B; ++b) {
                                    for (int j = 0; j < draft_k_batch; ++j) {
                                        confs[(size_t)b * draft_k_batch + j] = h_batch_q[(size_t)b * draft_k_batch + j].pre_conf;
                                    }
                                }
                                batch_k = select_vcap_verify_k(B, draft_k_batch, eff_rem, model_.max_batch_tokens, confs, draft_k_batch, max_seq_pos, model_.tp_size, &vcap_cost_tracker);
                            }
                            L = batch_k + 1;
                        }
                        for (int b = 0; b < B; ++b) {
                            auto& r = active[dec_indices[b]];
                            verify_in[b * L + 0] = r->last_tok;
                            for (int j = 0; j < batch_k; ++j) verify_in[b * L + j + 1] = drafts[b][j];
                            if (is_df2 && r->temperature > 0.0f) {
                                b_q_vecs[b] = draft_token_dists_to_vec(h_batch_q + (size_t)b * draft_k_batch, batch_k);
                                b_q_ptrs[b] = &b_q_vecs[b];
                            }
                        }
                    }
                    if (batch_k > 0) {
                        for (int b = 0; b < B && batch_k > 0; ++b) {
                            auto& rb = active[dec_indices[b]];
                            if (rb->grammar_active()) {
                                int32_t trig = rb->grammar->trigger_token_id();
                                if (rb->last_tok == trig) {
                                    batch_k = 0;
                                    break;
                                }
                                for (int j = 0; j < batch_k; ++j) {
                                    if (drafts[b][j] == trig) {
                                        batch_k = 0;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if (batch_k > 0) {
                    SpecVerifyResult batch_sr[kMaxDFlash2Slots];
                    if (!any_stochastic) {
                        for (int b = 0; b < B; ++b) {
                            if (active[dec_indices[b]]->dry_tracker.may_penalize_block(drafts[b], batch_k)) {
                                any_stochastic = true;
                                break;
                            }
                        }
                    }
                    int min_pos = h_pos[0];
                    for (int b = 1; b < B; ++b) min_pos = std::min(min_pos, h_pos[b]);
                    int common_pages = use_inplace_cache ? 0
                        : compute_common_prefix_pages(slot_blocks, h_slots, B, min_pos, model_.cfg.rel_extent);
                    model_.set_common_prefix_pages(common_pages);
                    if (!any_stochastic) {
                        model_.forward_batch_verify_greedy(verify_in, h_slots, h_pos, B, L, verify_out);
                    } else {
                        float b_temps[kMaxDFlash2Slots], b_top_ps[kMaxDFlash2Slots], b_min_ps[kMaxDFlash2Slots];
                        int b_top_ks[kMaxDFlash2Slots];
                        std::mt19937* b_rngs[kMaxDFlash2Slots];
                        const ThinkingBudgetTracker* b_thinks[kMaxDFlash2Slots];
                        const DryRepetitionTracker* b_drys[kMaxDFlash2Slots];
                        for (int b = 0; b < B; ++b) {
                            auto& rb = active[dec_indices[b]];
                            b_temps[b] = rb->temperature;
                            b_top_ps[b] = rb->top_p;
                            b_min_ps[b] = rb->min_p;
                            b_top_ks[b] = rb->top_k;
                            b_rngs[b] = &rb->rng;
                            b_thinks[b] = &rb->think_tracker;
                            b_drys[b] = &rb->dry_tracker;
                        }
                        model_.forward_batch_verify_sampled(
                            verify_in, h_slots, h_pos, B, L,
                            b_temps, b_top_ps, b_rngs, b_thinks, batch_sr,
                            b_top_ks, is_df2 ? b_q_ptrs : nullptr, b_min_ps, b_drys);
                    }

                    int32_t c_counts[kMaxDFlash2Slots], c_starts[kMaxDFlash2Slots], c_slots[kMaxDFlash2Slots], c_aux_offs[kMaxDFlash2Slots];
                    int32_t rb_lens[kMaxDFlash2Slots], rb_slots[kMaxDFlash2Slots];
                    int c_n = 0;
                    int rb_n = 0;
                    for (int b = B - 1; b >= 0; --b) {
                        auto& r = active[dec_indices[b]];
                        int acc = 0;
                        int32_t next_tok = 0;
                        if (!any_stochastic) {
                            for (int j = 0; j < batch_k; ++j) {
                                if (verify_out[b * L + j] == drafts[b][j]) ++acc;
                                else break;
                            }
                            next_tok = verify_out[b * L + acc];
                        } else {
                            acc = batch_sr[b].accepted;
                            next_tok = batch_sr[b].next_token;
                        }
                        int rem_b = r->max_tokens - r->generated;
                        if (mg_metal && r->cancelled.load(std::memory_order_relaxed)) {
                            if (trace_width)
                                width_traces[r->slot_id].append(r->req_id, r->slot_id,
                                    {r->pos, rem_b, model_.draft_k, draft_k_batch, batch_k, L, 0, 0, "cancel", "cancel", false});
                            finish_active_at(dec_indices[b], "", 500, "server_error", "cancelled", false);
                            continue;
                        }
                        const auto extent = mg_metal
                            ? mg_draft_commit(drafts[b], acc, next_tok, rem_b, [&](int32_t t) { return tok_.is_stop_token(t); })
                            : MgDraftCommit{acc, std::min(acc + 1, rem_b), false};
                        acc = extent.accepted;
                        const int emitted = extent.emitted;
                        if (trace_width) {
                            const int configured = model_.draft_k;
                            width_traces[r->slot_id].append(r->req_id, r->slot_id,
                                {r->pos, rem_b, configured, draft_k_batch, batch_k, L, acc, emitted, "batch",
                                 mg_width_limit(configured, configured, draft_k_batch, batch_k, min_rem,
                                                min_ctx_rem + 1, false, true), extent.stop});
                        }
                        r->spec_steps.fetch_add(1, std::memory_order_relaxed);
                        r->spec_drafted.fetch_add(batch_k, std::memory_order_relaxed);
                        r->spec_accepted.fetch_add(acc, std::memory_order_relaxed);
                        if (!model_.dflash2_dir.empty()) r->used_dflash2.store(true, std::memory_order_relaxed);
                        if (emitted < L) {
                            rb_lens[rb_n] = emitted;
                            rb_slots[rb_n] = r->slot_id;
                            ++rb_n;
                        }
                        if (use_inplace_cache && (r->images.empty() || !r->cache_keys.empty())) {
                            slot_inplace_hwm[r->slot_id] = std::max(slot_inplace_hwm[r->slot_id], r->pos + L);
                            slot_inplace_toks[r->slot_id].insert(
                                slot_inplace_toks[r->slot_id].end(),
                                verify_in + b * L,
                                verify_in + b * L + emitted);
                        }
                        c_counts[c_n] = emitted;
                        c_starts[c_n] = r->pos;
                        c_slots[c_n] = r->slot_id;
                        c_aux_offs[c_n] = b * L;
                        ++c_n;
                        bool done = false;
                        for (int j = 0; j < acc && !done && r->generated < r->max_tokens; ++j) {
                            r->think_tracker.on_token(drafts[b][j]);
                            r->dry_tracker.on_token(drafts[b][j]);
                            if (r->grammar) r->grammar->on_token(drafts[b][j]);
                            r->push_token(drafts[b][j]);
                            r->generated++;
                            if (tok_.is_stop_token(drafts[b][j])) done = true;
                        }
                        if (!done && r->generated < r->max_tokens) {
                            r->last_tok = next_tok;
                            r->think_tracker.on_token(r->last_tok);
                            r->dry_tracker.on_token(r->last_tok);
                            if (r->grammar) r->grammar->on_token(r->last_tok);
                            r->push_token(r->last_tok);
                            r->generated++;
                            if (tok_.is_stop_token(r->last_tok)) done = true;
                        }
                        r->pos += emitted;
                        publish_slot(r);
                        if (done || r->generated >= r->max_tokens) {
                            finish_active_at(dec_indices[b]);
                        }
                    }
                    if (rb_n > 0) {
                        model_.rollback_conv_states_batch(rb_lens, rb_slots, rb_n);
                    }
                    if (c_n > 0) {
                        model_.commit_dspark_context_batch(c_counts, c_starts, c_slots, c_aux_offs, c_n);
                        for (int i = 0; i < c_n; ++i) {
                            const int sid = c_slots[i];
                            if (slot_used[sid] || (use_inplace_cache && !slot_inplace_toks[sid].empty()))
                                note_dspark(sid, c_starts[i], c_starts[i] + c_counts[i]);
                        }
                    }
                    if (is_df2) {
                        double round_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_vcap_batch0).count();
                        vcap_cost_tracker.observe(B, L, max_seq_pos, round_ms, model_.tp_size);
                    }
                    continue;
                    } // if (batch_k > 0)
                    }
                }
            }

            // 4. Parallel continuous-batching decode step across ALL ready-to-decode sequences!
            // When prefilling slots are interleaved, run up to 4 decode steps per chunk so newly
            // finished cache-hit requests emit their first visible token immediately and stream smoothly.
            int decode_burst = (any_prefilling && (active.size() - dec_indices.size()) <= 1) ? 4 : 1;
            for (int step = 0; step < decode_burst; ++step) {
                std::vector<size_t> batch_idx;
                batch_idx.reserve(active.size());
                for (size_t i = 0; i < active.size(); ++i) {
                    if (active[i]->prefill_done) batch_idx.push_back(i);
                }
                for (int k = (int)batch_idx.size() - 1; k >= 0; --k) {
                    auto& r = active[batch_idx[k]];
                    if (r->cancelled.load(std::memory_order_relaxed)) {
                        finish_active_at(batch_idx[k]);
                        batch_idx.erase(batch_idx.begin() + k);
                        for (size_t m = (size_t)k; m < batch_idx.size(); ++m) batch_idx[m]--;
                        continue;
                    }
                    if (!ensure_blocks(r->slot_id, r->pos + 1)) {
                        finish_active_at(batch_idx[k], "KV cache block pool exhausted",
                                         503, "server_error", "kv_cache_exhausted", false);
                        batch_idx.erase(batch_idx.begin() + k);
                        for (size_t m = (size_t)k; m < batch_idx.size(); ++m) batch_idx[m]--;
                    }
                }
                if (batch_idx.empty()) break;
                int B = (int)batch_idx.size();
                std::vector<int32_t> h_toks(B), h_slots(B), h_pos(B), h_out(B);
                std::vector<uint8_t> keep_ds(B, 0);
                bool any_stochastic = false;
                bool any_grammar = false;
                for (int b = 0; b < B; ++b) {
                    auto& r = active[batch_idx[b]];
                    keep_ds[b] = (!r->grammar_constraining() && r->dspark_ready && r->slot_id < model_.max_dspark_slots() && model_.draft_k > 0 &&
                                  B <= model_.max_batch_tokens &&
                                  slot_dspark_valid[r->slot_id] && slot_dspark_written[r->slot_id] == r->pos) ? 1 : 0;
                    if (!keep_ds[b]) {
                        r->dspark_ready = false;
                        slot_dspark_valid[r->slot_id] = false;
                        slot_dspark_start[r->slot_id] = -1;
                        slot_dspark_written[r->slot_id] = 0;
                    }
                    if (r->grammar_constraining()) any_grammar = true;
                    if (r->temperature > 0.0f || r->think_tracker.end_message_bias() > 0.0f || r->dry_tracker.is_armed()) any_stochastic = true;
                    h_toks[b] = r->last_tok;
                    h_slots[b] = r->slot_id;
                    h_pos[b] = r->pos;
                }
                int min_pos = h_pos[0];
                for (int b = 1; b < B; ++b) min_pos = std::min(min_pos, h_pos[b]);
                int common_pages = use_inplace_cache ? 0
                    : compute_common_prefix_pages(slot_blocks, h_slots.data(), B, min_pos, model_.cfg.rel_extent);
                model_.set_common_prefix_pages(common_pages);
                auto run_logits_decode = [&]() {
                    model_.forward_batch_decode_logits(h_toks.data(), h_slots.data(), h_pos.data(), B, verify_logits);
                    const size_t V = (size_t)model_.cfg.unpadded_vocab_size;
                    std::vector<std::pair<int32_t, float>> dry_pens;
                    for (int b = 0; b < B; ++b) {
                        auto& r = active[batch_idx[b]];
                        float* row_logits = verify_logits.data() + (size_t)b * V;
                        if (r->grammar_constraining()) {
                            r->grammar->apply_mask(row_logits, model_.cfg.unpadded_vocab_size);
                        }
                        float tb = r->think_tracker.end_message_bias();
                        int32_t btok = (tb > 0.0f) ? r->think_tracker.end_message_id : -1;
                        const std::vector<std::pair<int32_t, float>>* dp = nullptr;
                        if (r->dry_tracker.is_armed()) {
                            r->dry_tracker.compute_penalties(nullptr, 0, dry_pens);
                            if (!dry_pens.empty()) dp = &dry_pens;
                        }
                        h_out[b] = sample_token(row_logits,
                                                model_.cfg.unpadded_vocab_size,
                                                r->temperature, r->top_p, r->rng,
                                                model_.cfg.final_logit_softcapping,
                                                btok, tb, r->top_k, r->min_p, dp);
                    }
                };
                if (!any_stochastic && !any_grammar) {
                    model_.forward_batch_decode_greedy(h_toks.data(), h_slots.data(), h_pos.data(), B, h_out.data());
                } else if constexpr (requires(ModelT& m,
                                              const int32_t* t, const int32_t* s, const int32_t* p, int n,
                                              const float* temps, const float* top_ps, std::mt19937* const* rngs,
                                              const ThinkingBudgetTracker* const* thinks, int32_t* out,
                                              const int* top_ks, const float* min_ps,
                                              const DryRepetitionTracker* const* drys) {
                    m.forward_batch_decode_sampled(t, s, p, n, temps, top_ps, rngs, thinks, out, top_ks, min_ps, drys);
                }) {
                    if (!any_grammar) {
                        std::vector<float> b_temps(B), b_top_ps(B), b_min_ps(B);
                        std::vector<int> b_top_ks(B);
                        std::vector<std::mt19937*> b_rngs(B);
                        std::vector<const ThinkingBudgetTracker*> b_thinks(B);
                        std::vector<const DryRepetitionTracker*> b_drys(B);
                        for (int b = 0; b < B; ++b) {
                            auto& r = active[batch_idx[b]];
                            b_temps[b] = r->temperature;
                            b_top_ps[b] = r->top_p;
                            b_min_ps[b] = r->min_p;
                            b_top_ks[b] = r->top_k;
                            b_rngs[b] = &r->rng;
                            b_thinks[b] = (r->think_tracker.end_message_bias() > 0.0f) ? &r->think_tracker : nullptr;
                            b_drys[b] = r->dry_tracker.is_armed() ? &r->dry_tracker : nullptr;
                        }
                        model_.forward_batch_decode_sampled(
                            h_toks.data(), h_slots.data(), h_pos.data(), B,
                            b_temps.data(), b_top_ps.data(), b_rngs.data(), b_thinks.data(),
                            h_out.data(), b_top_ks.data(), b_min_ps.data(), b_drys.data());
                    } else {
                        run_logits_decode();
                    }
                } else {
                    run_logits_decode();
                }
                for (int b = 0; b < B; ++b) {
                    if (keep_ds[b]) {
                        model_.commit_dspark_context(1, h_pos[b], h_slots[b], b);
                        note_dspark(h_slots[b], h_pos[b], h_pos[b] + 1);
                    }
                }

                for (int b = B - 1; b >= 0; --b) {
                    size_t ai = batch_idx[b];
                    auto& r = active[ai];
                    if (use_inplace_cache && (r->images.empty() || !r->cache_keys.empty())) {
                        slot_inplace_toks[r->slot_id].push_back(h_toks[b]);
                    }
                    if (r->cancelled) {
                        finish_active_at(ai);
                        continue;
                    }
                    r->last_tok = h_out[b];
                    r->think_tracker.on_token(r->last_tok);
                    r->dry_tracker.on_token(r->last_tok);
                    if (r->grammar) r->grammar->on_token(r->last_tok);
                    r->pos += 1;
                    r->generated += 1;
                    r->push_token(r->last_tok);
                    publish_slot(r);
                    if (tok_.is_stop_token(r->last_tok) || r->generated >= r->max_tokens) {
                        finish_active_at(ai);
                    }
                }
            }
        }
        if (stop_worker_) {
            drain_all_requests("server shutting down", 503, "server_error", "service_unavailable");
        }
        }, [&](const std::string& reason) {
            if constexpr (requires { model_.abort_tp(); }) {
                model_.abort_tp();
            }
            if (admitting_req) {
                auto r = std::move(admitting_req);
                metrics_.on_dequeue();
                r->mark_done(reason, 503, "server_error", "worker_unhealthy");
            }
            while (!active.empty()) {
                auto r = std::move(active.back());
                active.pop_back();
                if (r) {
                    if (r->slot_id >= 0) metrics_.clear_slot(r->slot_id);
                    r->mark_done(reason, 503, "server_error", "worker_unhealthy");
                }
            }
            drain_pending_requests(sched_mu_, pending_, reason, 503, "server_error", "worker_unhealthy");
        });
    }

    enum class ParseMode { None, Header, Thinking, Content, ToolJson };

    void handle_chat(socket_t fd, const json::Value& req) override {
        bool stream = req.contains("stream") && req["stream"].as_bool(false);
        std::string req_err, req_param;
        if (!validate_chat_request_params(req, req_err, req_param)) {
            metrics_.on_request_error();
            send_json(fd, 400, std::string("{\"error\":{\"message\":") + json::escape_str(req_err) +
                               ",\"type\":\"invalid_request_error\",\"param\":" + json::escape_str(req_param) + "}}");
            return;
        }
        std::vector<std::string> stop_seqs;
        std::string stop_err;
        if (!parse_stop_sequences(req, stop_seqs, stop_err)) {
            metrics_.on_request_error();
            send_json(fd, 400, std::string("{\"error\":{\"message\":") + json::escape_str(stop_err) +
                               ",\"type\":\"invalid_request_error\",\"param\":\"stop\"}}");
            return;
        }
        ResponseFormatConfig rf_cfg;
        std::string rf_err;
        if (!parse_response_format(req, rf_cfg, rf_err)) {
            metrics_.on_request_error();
            send_json(fd, 400, std::string("{\"error\":{\"message\":") + json::escape_str(rf_err) +
                               ",\"type\":\"invalid_request_error\",\"param\":\"response_format\"}}");
            return;
        }
        auto st = std::make_shared<RequestState>();
        st->max_tokens = resolve_requested_max_tokens(req, model_.max_seq_len);
        auto sp = parse_sampling_params(
            req, default_temp_, default_top_p_, default_thinking_budget_, default_top_k_,
            default_min_p_, default_dry_multiplier_, default_dry_base_,
            default_dry_allowed_length_, default_dry_penalty_last_n_);
        st->temperature = sp.temperature;
        st->top_p = sp.top_p;
        st->top_k = sp.top_k;
        st->min_p = sp.min_p;
        st->seed = sp.seed;
        st->rng.seed(st->seed);
        st->think_tracker.budget = sp.thinking_budget;
        st->dry_tracker.multiplier = sp.dry_multiplier;
        st->dry_tracker.base = sp.dry_base;
        st->dry_tracker.allowed_length = sp.dry_allowed_length;
        st->dry_tracker.penalty_last_n = sp.dry_penalty_last_n;
        if (!dry_breaker_table_.empty()) {
            st->dry_tracker.breakers = dry_breaker_table_.data();
            st->dry_tracker.breaker_size = dry_breaker_table_.size();
        }
        st->t_start = std::chrono::steady_clock::now();
        st->start_unix_ns = now_unix_ns();

        int vis_patch = 20;
        int vis_merge = 2;
        if constexpr (requires(const ModelT& m) { m.vision_patch_size(); }) {
            vis_patch = model_.vision_patch_size();
        }
        if constexpr (requires(const ModelT& m) { m.vision_merge_size(); }) {
            vis_merge = model_.vision_merge_size();
        }
        if (!extract_and_preprocess_images(req, st->images, 576, vis_patch, vis_merge)) {
            metrics_.on_request_error();
            send_json(fd, 400, "{\"error\":\"invalid or unsupported image_url (base64 data:image/... URLs only)\"}");
            return;
        }
        if (!st->images.empty() && !model_.has_vision()) {
            metrics_.on_request_error();
            send_json(fd, 400, "{\"error\":\"loaded model checkpoint has no vision encoder\"}");
            return;
        }
        std::vector<int> img_counts;
        img_counts.reserve(st->images.size());
        for (const auto& img : st->images) img_counts.push_back(img.num_tokens());
        st->prompt_ids = tok_.encode_chat(req, img_counts.empty() ? nullptr : &img_counts);
        st->think_tracker.configure(
            tok_.thinking_id, tok_.thinking_end_id, tok_.end_message_id,
            tok_.prompt_opens_thinking(st->prompt_ids));
        if (tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer) {
            st->think_tracker.configure_muse(
                tok_.muse_start_id, tok_.muse_message_id, tok_.muse_eom_id,
                [this](int32_t id) { return tok_.decode_token(id, false); },
                tok_.prompt_opens_muse_content(st->prompt_ids));
        }
        if (rf_cfg.type != ResponseFormatType::Text) {
            const ToolGrammarMode tg_mode = resolve_tool_grammar_mode(req);
            if (tg_mode != ToolGrammarMode::SkipJsonForToolCall) {
                std::call_once(json_vocab_once_, [&]() { json_vocab_index_.build(tok_); });
                std::string g_err;
                st->grammar = build_request_grammar_matcher(
                    rf_cfg, &json_vocab_index_, tok_, st->prompt_ids, g_err,
                    tg_mode == ToolGrammarMode::JsonOrToolCall);
                if (!st->grammar) {
                    metrics_.on_request_error();
                    send_json(fd, 400, std::string("{\"error\":{\"message\":") + json::escape_str(g_err) +
                                       ",\"type\":\"invalid_request_error\",\"param\":\"response_format\"}}");
                    return;
                }
            }
        }
        if (prefill_scout_.enabled() && st->images.empty()) {
            auto scout_res = prefill_scout_.prune(st->prompt_ids);
            if (scout_res.applied) {
                st->prompt_ids = std::move(scout_res.pruned_tokens);
            }
        }
        if (!st->images.empty()) {
            int expected_img_toks = 0;
            for (int c : img_counts) expected_img_toks += c;
            int actual_img_toks = 0;
            for (int32_t id : st->prompt_ids) {
                if (id == tok_.image_token_id) actual_img_toks++;
            }
            if (actual_img_toks != expected_img_toks) {
                metrics_.on_request_error();
                send_json(fd, 400, "{\"error\":\"image placeholder token count mismatch\"}");
                return;
            }
            std::vector<uint64_t> img_hashes;
            img_hashes.reserve(st->images.size());
            for (const auto& img : st->images) img_hashes.push_back(img.content_hash);
            st->cache_keys = build_multimodal_cache_keys(st->prompt_ids, tok_.image_token_id, img_counts, img_hashes);
        } else {
            st->cache_keys.reserve(st->prompt_ids.size());
            for (int32_t t : st->prompt_ids) st->cache_keys.push_back(static_cast<int64_t>(t));
        }
        int prompt_len = (int)st->prompt_ids.size();
        // Identify system + tool-schema boundary so concurrent agents sharing the same system
        // prompt + tools hit RadixPrefixCache on Turn 1 even when their user/task suffixes diverge.
        // Inkling emits a separate tool_declare message before leading system/developer messages.
        int leading_sys_msgs = 1;
        if (tok_.chat_template == Tokenizer::ChatTemplate::Inkling) {
            int cnt = 0;
            if (req.contains("tools") && req["tools"].is_array() && !req["tools"].arr.empty()) {
                ++cnt;
            }
            if (req.contains("messages") && req["messages"].is_array()) {
                for (const auto& m : req["messages"].arr) {
                    if (!m.is_object() || !m.contains("role") || !m["role"].is_string()) break;
                    const std::string& role = m["role"].str;
                    if (role == "system" || role == "developer") ++cnt;
                    else break;
                }
            }
            if (cnt > 0) leading_sys_msgs = cnt;
        } else if (tok_.chat_template == Tokenizer::ChatTemplate::Ergo) {
            leading_sys_msgs = ergo_leading_system_message_count(req);
        } else if (tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer) {
            leading_sys_msgs = muse_glimmer_leading_system_message_count(req);
        }
        st->system_checkpoint_pos = find_system_boundary_checkpoint(
            st->prompt_ids, tok_.end_message_id, leading_sys_msgs);
        // Identify message-turn boundary (end of system/history before the final user message)
        // so single-snapshot low-mem mode and persistent SSD prefix cache share long documents across queries!
        if (st->shared_checkpoint_pos == 0) {
            st->shared_checkpoint_pos = find_turn_boundary_checkpoint(st->prompt_ids, tok_.end_message_id);
        }

        int clamped_max_tokens = clamp_max_tokens(prompt_len, st->max_tokens, model_.max_seq_len);
        if (clamped_max_tokens <= 0) {
            metrics_.on_request_error();
            fprintf(stderr, "[warpgrid] req_error 400 prompt=%d exceeds max_seq_len=%d\n",
                    prompt_len, model_.max_seq_len);
            send_json(fd, 400, format_context_length_exceeded_error_json(prompt_len, model_.max_seq_len));
            return;
        }
        st->req_id = next_req_id_.fetch_add(1, std::memory_order_relaxed);
#ifdef WARPGRID_METAL
        if (stream && tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer) {
            st->cancel_layers = mg_cancel_layers(stream, std::getenv("WARPGRID_MG_PREFILL_KEEPALIVE"),
                                                std::getenv("WARPGRID_MG_PREFILL_CANCEL_LAYERS"));
            st->cancel_last_layers = mg_cancel_last(st->cancel_layers, std::getenv("WARPGRID_MG_PREFILL_CANCEL_LAST"));
        }
#endif
        st->max_tokens = clamped_max_tokens;
        const int reserve_ans = parse_reserve_answer_tokens(req, default_reserve_answer_tokens_);
        st->think_tracker.budget = compute_effective_thinking_budget(
            sp.thinking_budget, clamped_max_tokens, reserve_ans);

        bool loop_nudge_applied = false;
        SessionLoopResult session_loop_res;
        if (loop_stop_ && req.contains("messages") && req["messages"].is_array()) {
            session_loop_res = SessionLoopAnalyzer::analyze(req["messages"], loop_tool_threshold_);
            if (session_loop_res.triggered) {
                const char* act_str = loop_action_name(loop_action_);
                fprintf(stderr, "[warpgrid] warn: session_loop req#%llu prompt=%d tier=%s repeats=%d action=%s detail=\"%s\"\n",
                        (unsigned long long)st->req_id, prompt_len, session_loop_res.tier.c_str(),
                        session_loop_res.repeats, act_str, session_loop_res.detail.c_str());
                std::string extra_hdr = "X-WarpGrid-Loop-Detected: "
                    + SessionLoopAnalyzer::format_header_value(session_loop_res.tier, session_loop_res.repeats, act_str)
                    + "\r\n";
                if (loop_action_ == LoopAction::ContextError) {
                    metrics_.on_request_error();
                    send_json(fd, 400,
                              SessionLoopAnalyzer::format_context_error_json(
                                  session_loop_res.tier, session_loop_res.repeats, session_loop_res.detail),
                              extra_hdr);
                    return;
                }
                std::string notice = (loop_action_ == LoopAction::CompactHint)
                    ? ("[warpgrid] Loop detected (" + session_loop_res.detail + "). Compacting context or changing approach is recommended.")
                    : ("[warpgrid] Stopped repetition loop (" + session_loop_res.detail + ").");
                json::Value loop_meta = SessionLoopAnalyzer::make_loop_json(
                    session_loop_res.tier, session_loop_res.repeats, act_str, session_loop_res.detail);
                if (stream) {
                    if (!send_sse_headers(fd, extra_hdr)) return;
                    std::string c1 = "{\"id\":\"chatcmpl-warpgrid\",\"object\":\"chat.completion.chunk\",\"model\":"
                        + json::escape_str(served_name_) + ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":"
                        + json::escape_str(notice) + "},\"finish_reason\":null}]}";
                    send_all(fd, "data: " + c1 + "\n\n");
                    send_sse_done(fd, served_name_, "stop", prompt_len, 0, 0,
                                  ",\"warpgrid_loop\":" + json::dump(loop_meta));
                } else {
                    json::Value resp = build_chat_completion_response(
                        served_name_, notice, "", {}, "stop", prompt_len, 0, 0);
                    resp["warpgrid_loop"] = std::move(loop_meta);
                    send_json(fd, 200, json::dump(resp), extra_hdr);
                }
                return;
            }
            if (session_loop_res.warn && loop_nudge_) {
                st->temperature = std::max(st->temperature, 1.0f);
                st->top_p = 1.0f;
                st->min_p = 0.0f;
                loop_nudge_applied = true;
                fprintf(stderr, "[warpgrid] info: loop_nudge req#%llu tier=%s repeats=%d -> temp=%.2f top_p=1.00 min_p=0.00\n",
                        (unsigned long long)st->req_id, session_loop_res.tier.c_str(),
                        session_loop_res.repeats, st->temperature);
            }
        }

        if (verbose_) {
            fprintf(stderr, "[warpgrid-v] req#%llu start prompt=%d max_tokens=%d temp=%.2f top_p=%.2f stream=%d\n",
                    (unsigned long long)st->req_id, prompt_len, st->max_tokens, st->temperature, st->top_p, (int)stream);
        }

        if (stream) {
            std::string extra_hdr;
            if (loop_nudge_applied) {
                extra_hdr = "X-WarpGrid-Loop-Detected: "
                    + SessionLoopAnalyzer::format_header_value(session_loop_res.tier, session_loop_res.repeats, "nudge")
                    + "\r\n";
            }
            if (!send_sse_headers(fd, extra_hdr)) return;
        }

        if (!enqueue_request_or_reject(sched_mu_, sched_cv_, pending_, stop_worker_, fd, stream, st)) {
            return;
        }

        const bool muse_prefilled_content = tok_.prompt_opens_muse_content(st->prompt_ids);
        ParseMode mode = muse_prefilled_content ? ParseMode::Content : ParseMode::None;
        bool gemma4_channel_hdr = false;
        std::string gemma4_hdr_buf;
        bool muse_in_header = (tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer) && !muse_prefilled_content;
        std::string muse_hdr_buf;
        bool muse_in_atem = false;
        std::string muse_atem_buf;
        std::string full_reasoning, full_content, tool_buf, recent_tail;
        std::string pending_reasoning_utf8, pending_content_utf8;
        std::vector<json::Value> tool_calls;
        int completion_tokens = 0;
#ifdef WARPGRID_MG_SERVER_PARITY
        std::vector<int32_t> consumed_ids;
#endif
        std::string finish_reason = "length";
        const json::Value* req_tools = (req.contains("tools") && req["tools"].is_array()) ? &req["tools"] : nullptr;

        auto parse_mode_name = [](ParseMode m) -> const char* {
            switch (m) {
                case ParseMode::Header: return "header";
                case ParseMode::Thinking: return "thinking";
                case ParseMode::Content: return "content";
                case ParseMode::ToolJson: return "tool_json";
                default: return "none";
            }
        };
        auto publish_stream_state = [&]() {
            int sid = st->assigned_slot.load(std::memory_order_acquire);
            if (sid >= 0) {
                metrics_.update_slot_stream(sid, st->req_id, parse_mode_name(mode), tool_buf.size(), recent_tail);
            }
        };
        auto set_mode = [&](ParseMode next_mode) {
            if (mode == next_mode) return;
            ParseMode prev = mode;
            mode = next_mode;
            if (verbose_) {
                int sid = st->assigned_slot.load(std::memory_order_acquire);
                fprintf(stderr, "[warpgrid-v] req#%llu slot=%d gen=%d mode=%s->%s tool_buf=%zuB\n",
                        (unsigned long long)st->req_id, sid, completion_tokens,
                        parse_mode_name(prev), parse_mode_name(mode), tool_buf.size());
            }
            publish_stream_state();
        };

        const int ka_ms = keepalive_interval_ms_.load(std::memory_order_relaxed);
        SseDeltaEmitter sse{fd, served_name_, stream, ka_ms};
#ifdef WARPGRID_METAL
        if (tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer)
            sse.keepalive_interval_ms = mg_initial_keepalive_ms(ka_ms, stream, std::getenv("WARPGRID_MG_PREFILL_KEEPALIVE"));
#endif
        StopSequenceMatcher stop_matcher(std::move(stop_seqs));
        bool stop_triggered = false;

        auto flush_pending_utf8 = [&]() -> bool {
            bool ok = true;
            if (!pending_reasoning_utf8.empty()) {
                ok = sse.flush_utf8("reasoning", pending_reasoning_utf8, full_reasoning) && ok;
            }
            if (!stop_triggered && stop_matcher.active()) {
                std::string tail = stop_matcher.flush();
                if (!tail.empty()) {
                    ok = sse.push_utf8("content", pending_content_utf8, tail, full_content) && ok;
                }
            }
            if (!pending_content_utf8.empty()) {
                ok = sse.flush_utf8("content", pending_content_utf8, full_content) && ok;
            }
            return ok;
        };

        auto emit_content_piece = [&](const std::string& text) -> bool {
            if (text.empty()) return true;
            auto sr = stop_matcher.push(text);
            bool ok = true;
            if (!sr.emit.empty()) {
                ok = sse.push_utf8("content", pending_content_utf8, sr.emit, full_content);
            }
            if (sr.matched) {
                stop_triggered = true;
                if (ok) {
                    ok = sse.flush_utf8("content", pending_content_utf8, full_content);
                }
                finish_reason = "stop";
            }
            return ok;
        };

        auto finish_tool_buf = [&]() {
            if (tool_buf.empty()) return;
            try {
                size_t first_nw = tool_buf.find_first_not_of(" \t\r\n");
                if (first_nw != std::string::npos && tool_buf[first_nw] == '<' &&
                    tool_buf.find("<atem:invoke", first_nw) != std::string::npos) {
                    auto calls = Tokenizer::parse_atem_tool_calls(tool_buf, req_tools);
                    if (calls.empty()) throw std::runtime_error("invalid atem tool_call payload");
                    for (auto& c : calls) {
                        json::Value tc;
                        tc["id"] = json::Value{json::Value::String, false, 0,
                            "call_" + std::to_string(st->start_unix_ns / 1000000ULL) + "_" +
                            std::to_string(st->req_id) + "_" + std::to_string(tool_calls.size())};
                        tc["type"] = json::Value{json::Value::String, false, 0, "function"};
                        tc["function"]["name"] = json::Value{json::Value::String, false, 0, c.first};
                        tc["function"]["arguments"] = json::Value{json::Value::String, false, 0, c.second};
                        sse.send_tool_call(tc, tool_calls.size());
                        tool_calls.push_back(std::move(tc));
                    }
                    tool_buf.clear();
                    return;
                }
                std::string fname, fargs;
                if (!tok_.parse_tool_call(tool_buf, fname, fargs, req_tools)) {
                    throw std::runtime_error("invalid tool_call payload");
                }
                json::Value tc;
                tc["id"] = json::Value{json::Value::String, false, 0,
                    "call_" + std::to_string(st->start_unix_ns / 1000000ULL) + "_" +
                    std::to_string(st->req_id) + "_" + std::to_string(tool_calls.size())};
                tc["type"] = json::Value{json::Value::String, false, 0, "function"};
                tc["function"]["name"] = json::Value{json::Value::String, false, 0, fname};
                tc["function"]["arguments"] = json::Value{json::Value::String, false, 0, fargs};
                sse.send_tool_call(tc, tool_calls.size());
                tool_calls.push_back(std::move(tc));
            } catch (...) {
                fprintf(stderr, "[warpgrid] warn: dropped unparseable tool_call (%zu bytes)\n", tool_buf.size());
            }
            tool_buf.clear();
        };

        auto flush_muse_atem = [&]() -> bool {
            bool ok = true;
            if (!muse_atem_buf.empty()) {
                std::string rem = std::move(muse_atem_buf);
                muse_atem_buf.clear();
                ok = emit_content_piece(rem);
            }
            if (muse_in_atem) {
                muse_in_atem = false;
                finish_tool_buf();
            }
            return ok;
        };

        auto maybe_keepalive = [&]() -> bool {
            return sse.maybe_keepalive();
        };

        bool client_ok = true;
        bool loop_stopped = false;
        LoopDetection intra_loop_det;
        RepetitionLoopDetector loop_detector;
        double ttft_ms = 0.0;
        bool got_first = false;
        while (client_ok) {
            int32_t tid = -1;
            bool woke = false;
            {
                std::unique_lock<std::mutex> lk(st->mu);
                woke = st->cv.wait_for(lk, std::chrono::milliseconds(sse.keepalive_interval_ms),
                                       [&]() { return !st->tokens.empty() || st->finished; });
                if (woke) {
                    if (st->tokens.empty()) break;
                    tid = st->tokens.front();
                    st->tokens.pop_front();
                }
            }
            if (!woke) {
                client_ok = maybe_keepalive();
                continue;
            }
            if (!got_first) {
                got_first = true;
                sse.keepalive_interval_ms = ka_ms;
                ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st->t_start).count();
            }
            ++completion_tokens;
#ifdef WARPGRID_MG_SERVER_PARITY
            // Capture the IDs before channel parsing, including any consumed EOS.
            consumed_ids.push_back(tid);
#endif
            if (tok_.is_stop_token(tid)) {
                client_ok = flush_muse_atem() && client_ok;
                client_ok = flush_pending_utf8() && client_ok;
                finish_tool_buf();
                finish_reason = tool_calls.empty() ? "stop" : "tool_calls";
                break;
            }
            if (tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer) {
                if ((tok_.muse_start_id >= 0 && tid == tok_.muse_start_id) ||
                    (tok_.muse_eom_id >= 0 && tid == tok_.muse_eom_id)) {
                    client_ok = flush_muse_atem() && client_ok;
                    client_ok = flush_pending_utf8() && client_ok;
                    if (mode == ParseMode::ToolJson) finish_tool_buf();
                    muse_in_header = true;
                    muse_hdr_buf.clear();
                    continue;
                }
                if (tok_.muse_message_id >= 0 && tid == tok_.muse_message_id) {
                    client_ok = flush_muse_atem() && client_ok;
                    client_ok = flush_pending_utf8() && client_ok;
                    if (mode == ParseMode::ToolJson) finish_tool_buf();
                    std::string recip;
                    size_t tp = muse_hdr_buf.find("to=");
                    if (tp != std::string::npos) {
                        tp += 3;
                        size_t te = muse_hdr_buf.find_first_of(" \t\r\n", tp);
                        recip = (te == std::string::npos) ? muse_hdr_buf.substr(tp) : muse_hdr_buf.substr(tp, te - tp);
                    }
                    if (recip == "self") {
                        set_mode(ParseMode::Thinking);
                    } else if (recip.empty() || recip == "user" || recip == "commentary") {
                        set_mode(ParseMode::Content);
                    } else {
                        tool_buf.clear();
                        set_mode(ParseMode::ToolJson);
                    }
                    muse_in_header = false;
                    muse_hdr_buf.clear();
                    continue;
                }
                if (muse_in_header) {
                    muse_hdr_buf += tok_.decode_token(tid, false);
                    continue;
                }
            }
            if (tok_.uses_think_tags()) {
                if (completion_tokens == 1 && tok_.prompt_opens_thinking(st->prompt_ids)) {
                    set_mode(ParseMode::Thinking);
                }
                if (tid == tok_.thinking_id && tok_.thinking_id >= 0) {
                    client_ok = flush_pending_utf8();
                    gemma4_channel_hdr = (tok_.chat_template == Tokenizer::ChatTemplate::Gemma4);
                    gemma4_hdr_buf.clear();
                    set_mode(ParseMode::Thinking);
                    continue;
                } else if (tid == tok_.thinking_end_id && tok_.thinking_end_id >= 0) {
                    client_ok = flush_pending_utf8();
                    gemma4_channel_hdr = false;
                    gemma4_hdr_buf.clear();
                    set_mode(ParseMode::Content);
                    continue;
                } else if (mode != ParseMode::Thinking && tid == tok_.invoke_tool_id && tok_.invoke_tool_id >= 0) {
                    client_ok = flush_pending_utf8();
                    if (tok_.chat_template == Tokenizer::ChatTemplate::Mistral5 &&
                        mode == ParseMode::ToolJson && !tool_buf.empty()) {
                        finish_tool_buf();
                    }
                    bool had_buf = !tool_buf.empty();
                    tool_buf.clear();
                    set_mode(ParseMode::ToolJson);
                    if (had_buf) publish_stream_state();
                    continue;
                } else if (mode == ParseMode::ToolJson && tid == tok_.tool_call_end_id && tok_.tool_call_end_id >= 0) {
                    client_ok = flush_pending_utf8();
                    finish_tool_buf();
                    set_mode(ParseMode::Content);
                    continue;
                } else if (tok_.chat_template == Tokenizer::ChatTemplate::Gemma4 &&
                           mode != ParseMode::Thinking && !tool_calls.empty() &&
                           tok_.tool_response_id >= 0 && tid == tok_.tool_response_id) {
                    client_ok = flush_pending_utf8();
                    finish_tool_buf();
                    finish_reason = "tool_calls";
                    st->cancelled.store(true, std::memory_order_relaxed);
                    break;
                }
            }
            if (tok_.message_model_id >= 0 && tid == tok_.message_model_id) {
                client_ok = flush_pending_utf8();
                finish_tool_buf();
                set_mode(ParseMode::Header);
            } else if (tok_.thinking_id >= 0 && tid == tok_.thinking_id) {
                client_ok = flush_pending_utf8();
                set_mode(ParseMode::Thinking);
            } else if (tok_.content_text_id >= 0 && tid == tok_.content_text_id) {
                client_ok = flush_pending_utf8();
                set_mode(ParseMode::Content);
            } else if (tok_.invoke_tool_id >= 0 && tid == tok_.invoke_tool_id) {
                client_ok = flush_pending_utf8();
                bool had_buf = !tool_buf.empty();
                tool_buf.clear();
                set_mode(ParseMode::ToolJson);
                if (had_buf) publish_stream_state();
            } else if (tok_.end_message_id >= 0 && tid == tok_.end_message_id) {
                client_ok = flush_pending_utf8();
                if (mode == ParseMode::ToolJson) finish_tool_buf();
                set_mode(ParseMode::None);
            } else {
                std::string piece = tok_.decode_token(tid, true);
                std::string tail_piece = piece.empty() ? tok_.decode_token(tid, false) : piece;
                if (!tail_piece.empty()) {
                    recent_tail += tail_piece;
                    if (recent_tail.size() > 512) {
                        size_t cut = recent_tail.size() - 256;
                        while (cut < recent_tail.size() && (static_cast<unsigned char>(recent_tail[cut]) & 0xC0) == 0x80) {
                            ++cut;
                        }
                        recent_tail.erase(0, cut);
                    }
                }
                if (mode == ParseMode::Thinking) {
                    if (gemma4_channel_hdr) {
                        gemma4_hdr_buf += piece;
                        size_t nl = gemma4_hdr_buf.find('\n');
                        if (nl != std::string::npos) {
                            gemma4_channel_hdr = false;
                            std::string rest = gemma4_hdr_buf.substr(nl + 1);
                            gemma4_hdr_buf.clear();
                            if (!rest.empty()) {
                                client_ok = sse.push_utf8("reasoning", pending_reasoning_utf8, rest, full_reasoning);
                            }
                        } else if (gemma4_hdr_buf.size() >= 16) {
                            gemma4_channel_hdr = false;
                            std::string flush_s = std::move(gemma4_hdr_buf);
                            gemma4_hdr_buf.clear();
                            client_ok = sse.push_utf8("reasoning", pending_reasoning_utf8, flush_s, full_reasoning);
                        }
                    } else {
                        client_ok = sse.push_utf8("reasoning", pending_reasoning_utf8, piece, full_reasoning);
                    }
                } else if (mode == ParseMode::Content || mode == ParseMode::None) {
                    if (tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer) {
                        static constexpr const char kAtemOpen[] = "<atem:function_calls>";
                        static constexpr size_t kAtemOpenLen = 21;
                        static constexpr const char kAtemClose[] = "</atem:function_calls>";
                        static constexpr size_t kAtemCloseLen = 22;
                        if (muse_in_atem) {
                            tool_buf += piece;
                        } else {
                            muse_atem_buf += piece;
                        }
                        while (true) {
                            if (!muse_in_atem) {
                                size_t op = muse_atem_buf.find(kAtemOpen);
                                if (op != std::string::npos) {
                                    if (op > 0) {
                                        client_ok = emit_content_piece(muse_atem_buf.substr(0, op));
                                        if (stop_triggered || !client_ok) break;
                                    }
                                    tool_buf = muse_atem_buf.substr(op);
                                    muse_atem_buf.clear();
                                    muse_in_atem = true;
                                } else {
                                    size_t hold = 0;
                                    size_t max_k = std::min(muse_atem_buf.size(), kAtemOpenLen - 1);
                                    for (size_t k = max_k; k > 0; --k) {
                                        if (muse_atem_buf.compare(muse_atem_buf.size() - k, k, kAtemOpen, k) == 0) {
                                            hold = k;
                                            break;
                                        }
                                    }
                                    if (muse_atem_buf.size() > hold) {
                                        size_t emit_n = muse_atem_buf.size() - hold;
                                        client_ok = emit_content_piece(muse_atem_buf.substr(0, emit_n));
                                        muse_atem_buf.erase(0, emit_n);
                                    }
                                    break;
                                }
                            }
                            if (muse_in_atem) {
                                size_t cp = tool_buf.find(kAtemClose);
                                if (cp != std::string::npos) {
                                    std::string after = tool_buf.substr(cp + kAtemCloseLen);
                                    tool_buf.erase(cp + kAtemCloseLen);
                                    finish_tool_buf();
                                    muse_in_atem = false;
                                    if (!after.empty()) {
                                        muse_atem_buf += after;
                                        continue;
                                    }
                                }
                                break;
                            }
                        }
                        if (stop_triggered) break;
                    } else {
                        client_ok = emit_content_piece(piece);
                        if (stop_triggered) break;
                    }
                } else if (mode == ParseMode::ToolJson) {
                    tool_buf += (tok_.chat_template == Tokenizer::ChatTemplate::Gemma4 ||
                                 tok_.chat_template == Tokenizer::ChatTemplate::Mistral5)
                                    ? tok_.decode_token(tid, false)
                                    : piece;
                }
                if (completion_tokens == 1 || (completion_tokens & 15) == 0) {
                    publish_stream_state();
                }
                if (verbose_ && (completion_tokens & 255) == 0) {
                    int sid = st->assigned_slot.load(std::memory_order_acquire);
                    fprintf(stderr, "[warpgrid-v] req#%llu slot=%d gen=%d mode=%s tool_buf=%zuB tail=\"%s\"\n",
                            (unsigned long long)st->req_id, sid, completion_tokens,
                            parse_mode_name(mode), tool_buf.size(),
                            format_log_snippet(recent_tail, 160).c_str());
                }
            }
            if (loop_stop_) {
                LoopDetection ld = loop_detector.push(tid);
                if (ld.triggered) {
                    int sid = st->assigned_slot.load(std::memory_order_acquire);
                    fprintf(stderr, "[warpgrid] warn: loop_stop req#%llu slot=%d gen=%d mode=%s kind=%s period=%d repeats=%d tail=\"%s\"\n",
                            (unsigned long long)st->req_id, sid, completion_tokens,
                            parse_mode_name(mode), ld.ngram ? "ngram" : "periodic", ld.period, ld.repeats,
                            format_log_snippet(recent_tail, 160).c_str());
                    intra_loop_det = ld;
                    loop_stopped = true;
                    break;
                }
            }
            if (client_ok) {
                client_ok = maybe_keepalive();
            }
        }
        RequestErrorInfo worker_err = client_ok ? st->read_error()
            : cancel_disconnected_request(*st, sched_cv_, stop_worker_);
        auto record_telemetry = [&](bool cancelled, const std::string& fin_reason) {
#ifdef WARPGRID_MG_SERVER_PARITY
            if (!consumed_ids.empty() && tok_.chat_template == Tokenizer::ChatTemplate::MuseGlimmer) {
                const auto prompt_digest = ::wg_sha256_bytes_hex(st->prompt_ids.data(), st->prompt_ids.size()*sizeof(int32_t));
                const auto digest = ::wg_sha256_bytes_hex(consumed_ids.data(), consumed_ids.size()*sizeof(int32_t));
                fprintf(stderr, "[mg-ids] req=%llu prompt_count=%zu prompt_sha256=%s count=%zu sha256=%s\n",
                        (unsigned long long)st->req_id, st->prompt_ids.size(), prompt_digest.c_str(),
                        consumed_ids.size(), digest.c_str());
                if constexpr (requires { model_.cfg.vocab_size; }) {
                    const int vocab = model_.cfg.vocab_size;
                    fprintf(stderr, "[mg-id-range] req=%llu count=%zu vocab=%d invalid=%zu\n",
                            (unsigned long long)st->req_id, consumed_ids.size(), vocab,
                            mg_invalid_output_ids(consumed_ids, vocab));
                }
            }
#endif
            RequestTelemetryInput tin;
            tin.req_id = st->req_id;
            tin.slot_id = st->slot_id;
            tin.prompt_tokens = prompt_len;
            tin.cached_tokens = st->cached_tokens;
            tin.completion_tokens = completion_tokens;
            tin.ttft_ms = ttft_ms;
            tin.temperature = st->temperature;
            tin.t_start = st->t_start;
            tin.start_unix_ns = st->start_unix_ns;
            tin.spec_steps = st->spec_steps.load(std::memory_order_relaxed);
            tin.spec_drafted = st->spec_drafted.load(std::memory_order_relaxed);
            tin.spec_accepted = st->spec_accepted.load(std::memory_order_relaxed);
            tin.used_dflash2 = st->used_dflash2.load(std::memory_order_relaxed);
            tin.cancelled = cancelled;
            tin.finish_reason = fin_reason;
            tin.error = worker_err.message;
            record_request_telemetry(tin);
        };

        if (!client_ok) {
            record_telemetry(true, "cancelled");
            return;
        }
        if (!worker_err.message.empty()) {
            record_telemetry(false, "error");
            send_client_error(fd, stream, worker_err);
            return;
        }
        if (loop_stopped) {
            st->cancelled.store(true, std::memory_order_relaxed);
            sched_cv_.notify_one();
            {
                std::unique_lock<std::mutex> lk(st->mu);
                st->cv.wait(lk, [&]() { return st->finished || stop_worker_.load(std::memory_order_relaxed); });
            }
            flush_muse_atem();
            flush_pending_utf8();
            tool_buf.clear();
            if (full_content.empty() && tool_calls.empty()) {
                const std::string note = "[warpgrid] stopped a repetition loop; please retry with a simpler step.";
                full_content = note;
                sse.send_delta("content", note);
            }
            finish_reason = "stop";
        } else if (stop_triggered) {
            st->cancelled.store(true, std::memory_order_relaxed);
            sched_cv_.notify_one();
            {
                std::unique_lock<std::mutex> lk(st->mu);
                st->cv.wait(lk, [&]() { return st->finished || stop_worker_.load(std::memory_order_relaxed); });
            }
            finish_reason = "stop";
        } else {
            flush_muse_atem();
            flush_pending_utf8();
            finish_tool_buf();
            if (finish_reason == "length" && !tool_calls.empty()) {
                // Keep "length" if truncated by max_tokens, otherwise finish_reason was already set.
            }
        }
        record_telemetry(false, loop_stopped ? "loop_stop" : finish_reason);

        bool has_loop_meta = loop_stopped || loop_nudge_applied;
        json::Value loop_meta;
        std::string loop_hdr;
        if (loop_stopped) {
            std::string tier = intra_loop_det.ngram ? "intra_gen_ngram" : "intra_gen";
            std::string det = (intra_loop_det.ngram ? "16-tok ngram x" : "period=" + std::to_string(intra_loop_det.period) + " x")
                + std::to_string(intra_loop_det.repeats);
            if (!stream && loop_action_ == LoopAction::ContextError) {
                metrics_.on_request_error();
                std::string err_hdr = "X-WarpGrid-Loop-Detected: "
                    + SessionLoopAnalyzer::format_header_value(tier, intra_loop_det.repeats, "context-error") + "\r\n";
                send_json(fd, 400, SessionLoopAnalyzer::format_context_error_json(tier, intra_loop_det.repeats, det), err_hdr);
                return;
            }
            // Streaming responses already committed HTTP 200 headers; report the action actually performed.
            std::string act = (stream && loop_action_ == LoopAction::ContextError)
                ? "stop"
                : std::string(loop_action_name(loop_action_));
            loop_meta = SessionLoopAnalyzer::make_loop_json(tier, intra_loop_det.repeats, act, det);
            loop_hdr = "X-WarpGrid-Loop-Detected: "
                + SessionLoopAnalyzer::format_header_value(tier, intra_loop_det.repeats, act) + "\r\n";
        } else if (loop_nudge_applied) {
            loop_meta = SessionLoopAnalyzer::make_loop_json(
                session_loop_res.tier, session_loop_res.repeats, "nudge", session_loop_res.detail);
            loop_hdr = "X-WarpGrid-Loop-Detected: "
                + SessionLoopAnalyzer::format_header_value(session_loop_res.tier, session_loop_res.repeats, "nudge") + "\r\n";
        }

        const bool truncated_in_reasoning =
            (!loop_stopped && finish_reason == "length" && full_content.empty() &&
             tool_calls.empty() && !full_reasoning.empty());
        json::Value trunc_warn;
        if (truncated_in_reasoning) {
            fprintf(stderr,
                    "[warpgrid] warn: truncated_in_reasoning req#%llu prompt=%d completion=%d max_seq_len=%d "
                    "(content empty; raise --max-seq-len or set --reserve-answer-tokens)\n",
                    (unsigned long long)st->req_id, prompt_len, completion_tokens, model_.max_seq_len);
            trunc_warn["code"] = json::Value{json::Value::String, false, 0, "truncated_in_reasoning"};
            trunc_warn["prompt_tokens"] = json::Value{json::Value::Number, false, (double)prompt_len};
            trunc_warn["completion_tokens"] = json::Value{json::Value::Number, false, (double)completion_tokens};
            trunc_warn["max_seq_len"] = json::Value{json::Value::Number, false, (double)model_.max_seq_len};
            trunc_warn["message"] = json::Value{
                json::Value::String, false, 0,
                "Token/context limit reached during reasoning before final content was emitted; "
                "increase --max-seq-len or set --reserve-answer-tokens."};
            loop_hdr += "X-WarpGrid-Truncated-In-Reasoning: true\r\n";
        }

        if (stream) {
            std::string extra_fields;
            if (has_loop_meta) extra_fields += ",\"warpgrid_loop\":" + json::dump(loop_meta);
            if (truncated_in_reasoning) extra_fields += ",\"warpgrid_warning\":" + json::dump(trunc_warn);
            send_sse_done(fd, served_name_, finish_reason, prompt_len, completion_tokens, st->cached_tokens, extra_fields);
        } else {
            json::Value resp = build_chat_completion_response(
                served_name_, full_content, full_reasoning, std::move(tool_calls),
                finish_reason, prompt_len, completion_tokens, st->cached_tokens);
            if (has_loop_meta) {
                resp["warpgrid_loop"] = std::move(loop_meta);
            }
            if (truncated_in_reasoning) {
                resp["warpgrid_warning"] = std::move(trunc_warn);
            }
            send_json(fd, 200, json::dump(resp), loop_hdr);
        }
    }

    void on_before_start() override {
        metrics_.set_vision_enabled(model_.has_vision());
        metrics_.set_runtime_profile(collect_runtime_profile(model_)); // once, before serving
        metrics_.update_cold_moe_metrics(collect_cold_moe_metrics(model_));
        worker_ = std::thread(&OpenAIServer::worker_loop, this);
    }

    void on_request_stop() override {
        stop_worker_.store(true, std::memory_order_release);
        sched_cv_.notify_all();
    }

    void log_listening() const override {
        fprintf(stderr, "[warpgrid] Listening on %s:%d (version: %s, model: %s, max_slots=%d, continuous batching ON, auth=%s, dashboard=%s, default_temp=%.2f, default_top_p=%.2f, default_top_k=%d, default_min_p=%.2f, dry=%.2f/%.2f/%d/%d, verbose=%s, loop_stop=%s(%s,nudge=%s,thresh=%d), thinking_budget=%d, reserve_answer=%d)\n",
                bind_host_.c_str(), port_, warpgrid_version(), served_name_.c_str(), model_.max_slots, api_key_.empty() ? "OFF" : "ON",
                dashboard_enabled_ ? "ON (/dashboard)" : "OFF",
                default_temp_, default_top_p_, default_top_k_, default_min_p_,
                default_dry_multiplier_, default_dry_base_, default_dry_allowed_length_, default_dry_penalty_last_n_,
                verbose_ ? "ON" : "OFF", loop_stop_ ? "ON" : "OFF",
                loop_action_name(loop_action_), loop_nudge_ ? "ON" : "OFF", loop_tool_threshold_,
                default_thinking_budget_, default_reserve_answer_tokens_);
    }

public:
    OpenAIServer(ModelT& m, Tokenizer& t, std::string name, int port,
                 std::string otlp_endpoint = "", std::string api_key = "",
                 float default_temp = kDefaultTemperature, float default_top_p = kDefaultTopP,
                 bool verbose = false, bool loop_stop = true, int default_thinking_budget = 0,
                 float default_min_p = kDefaultMinP,
                 float default_dry_multiplier = kDefaultDryMultiplier,
                 float default_dry_base = kDefaultDryBase,
                 int default_dry_allowed_length = kDefaultDryAllowedLength,
                 int default_dry_penalty_last_n = kDefaultDryPenaltyLastN,
                 bool dashboard_enabled = false,
                 std::string dashboard_cors_origin = "",
                 LoopAction loop_action = LoopAction::Stop,
                 bool loop_nudge = false,
                 int loop_tool_threshold = 3,
                 int default_top_k = kDefaultTopK,
                 int default_reserve_answer_tokens = 0)
        : HttpServerBase(
              std::move(name), port, std::move(otlp_endpoint), std::move(api_key),
              dashboard_enabled, std::move(dashboard_cors_origin),
              [&]() -> std::string {
                  if constexpr (requires(const ModelT& x) { x.backend_name(); }) {
                      return m.backend_name();
                  } else {
#ifdef WARPGRID_METAL
                      return "metal";
#elif defined(WARPGRID_ROCM)
                      return "rocm";
#elif defined(WARPGRID_NO_CUDA)
                      return "cpu";
#else
                      return "cuda";
#endif
                  }
              }(),
              m.max_slots, m.max_seq_len, !m.dflash2_dir.empty()),
          model_(m),
          tok_(t),
          default_temp_(default_temp),
          default_top_p_(default_top_p),
          default_top_k_(std::max(0, default_top_k)),
          default_min_p_(clamp_finite_float(default_min_p, 0.0f, 1.0f, kDefaultMinP)),
          default_dry_multiplier_(clamp_finite_float(default_dry_multiplier, 0.0f, 100.0f, kDefaultDryMultiplier)),
          default_dry_base_(clamp_finite_float(default_dry_base, 1.0f, 10.0f, kDefaultDryBase)),
          default_dry_allowed_length_(std::min(64, std::max(1, default_dry_allowed_length))),
          default_dry_penalty_last_n_(std::min(8192, std::max(0, default_dry_penalty_last_n))),
          default_thinking_budget_(std::max(0, default_thinking_budget)),
          default_reserve_answer_tokens_(std::max(0, default_reserve_answer_tokens)),
          verbose_(verbose),
          loop_stop_(loop_stop),
          loop_action_(loop_action),
          loop_nudge_(loop_nudge),
          loop_tool_threshold_(std::max(2, loop_tool_threshold)),
          dry_breaker_table_(t.build_dry_breaker_table()) {}

    ~OpenAIServer() override {
        shutdown_worker_and_clients(stop_worker_, sched_cv_, worker_);
    }

    void set_prefill_scout(const PrefillScoutConfig& cfg) {
        prefill_scout_.configure(cfg);
    }
};

} // namespace ink
