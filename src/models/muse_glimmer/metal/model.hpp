#pragma once
#include "models/muse_glimmer/config.hpp"
#include "models/muse_glimmer/tree_round.hpp"
#include "models/muse_glimmer/snapshot_reuse.hpp"
#include "ngram_drafter.hpp"
#include "prefix_cache.hpp"
#include "runtime_profile.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace ink {

class MuseGlimmerModel {
public:
    MuseGlimmerConfig cfg;
    SafetensorsFile st;

    int max_seq_len = 32768;
    int max_batch_tokens = 512;
    int target_verify_capacity = 16;
    int max_slots = 4;
    int num_kv_blocks = 0;
    int num_snapshots = 0;
    int inplace_max_trunc_ = 0;
    int tp_size = 1;
    int draft_k = 0;
    bool spec_ngram = false;
    bool profile_stages = false;
    bool enable_prefix_snapshots = true;
    std::string dflash2_dir;

    struct DFlash2Info {
        bool loaded = false;
        int block_size = 16;
        int window = 2048;
    } df2;

    struct BenchDiagnostics {
        double load_ms = 0.0;
        uint64_t current_allocated_bytes = 0;
        uint64_t recommended_ws_bytes = 0;
        uint64_t weight_bytes = 0;
        uint64_t kv_bytes = 0;
        uint64_t resident_bf16_bytes = 0;
        bool metal4_lib = false;
        uint32_t linear_multi_m_max = 3u;
        std::string int4_three_row = "off";
        std::string int4_three_row_1sg = "off";
        std::string int4_three_row_heads = "off";
        std::string attn_split_kv;
        std::string gqa_attn;
        std::string gqa_balanced_split;
        std::string attn_t1_gqa;
        std::string df2_attn_gqa;
        std::string sg8_verify;
        std::string gate_up_sg8;
        std::string prefill_gemm;
        bool w9_flat = false;
        uint64_t w9_flat_calls = 0;
        std::string w10_tile = "off";
        uint64_t w10_calls = 0;
        std::string mlp_panels = "off";
        uint64_t mlp_panel_gate_calls = 0, mlp_panel_up_calls = 0;
        uint64_t mlp_panel_down_calls = 0, mlp_panel_joined_calls = 0;
        uint64_t mlp_panel_tail_calls = 0;
        bool w9_sg4 = false;
        uint64_t w9_sg4_calls = 0;
        bool w9_direct = false;
        uint64_t w9_direct_calls = 0;
        std::string prefix_snaps;
        std::string snapshot_rows;
        std::string prefix_blit_coalesce;
        std::string kv_only_prefill;
        std::string resident_bf16;
        std::string quant_format;
        std::string int4_fast;
        std::string verify_v2;
        std::string df2_fusion;
        std::string packed_unpack;
        std::string opt_profile_req;
        std::string opt_profile;
        bool eight_row = false;
        bool canonical_gqa = false;
        std::string gpu_df2_verify;
        std::string prepack_req = "off";
        std::string prepack_eff = "off";
        std::string prepack_scope = "off";
        std::string prepack_fallback_reason = "none";
        std::string qkvg_fused_reduce = "off";
        std::string splitk_norm_fusion = "off";
        std::string tap_norm_fusion = "off";
        std::string nvfp4_fast_alu = "off";
        std::string int4_subnorm_alu = "off";
        std::string norm_2bar = "off";
        std::string fast_argmax = "off";
        uint64_t prepack_bytes = 0;
        double prepack_ms = 0.0;
        std::string pso_summary;
        std::string fallback_reason;
        uint64_t dequant_calls = 0;
        uint64_t dequant_ffn_calls = 0;
        uint64_t dequant_qkvg_calls = 0;
        uint64_t dequant_other_calls = 0;
        uint64_t blit_calls = 0;
        uint64_t blit_bytes = 0;
        uint64_t wait_count = 0;
        double gpu_cb_ms = 0.0;
        uint64_t attn_gqa_sram32 = 0;
        uint64_t attn_gqa_devq64 = 0;
        uint64_t attn_gqa_splitkv = 0;
        uint64_t gqa_balanced_split_calls = 0;
        uint64_t attn_decode_legacy = 0;
        uint64_t attn_decode_splitkv = 0;
        uint64_t attn_t1_gqa_calls = 0;
        uint64_t attn_prefill_legacy = 0;
        uint64_t target_lm_head_calls = 0;
        uint64_t kv_only_chunks = 0;
        uint64_t last_layer_kv_stop_chunks = 0;
        uint64_t last_layer_kv_proj_chunks = 0;
        uint64_t df2_gpu_selector_calls = 0;
        uint64_t df2_chained_round_calls = 0;
        uint64_t df2_attn_gqa_calls = 0;
        uint64_t df2_attn_legacy_calls = 0;
        uint64_t df2_pipelined_commits = 0;
        uint64_t df2_bf16_v2_calls = 0;
        uint64_t df2_fused_conv_calls = 0;
        uint64_t df2_fused_k_ring_calls = 0;
        uint64_t lm_head_bn64_sg8_calls = 0;
        uint64_t light_gate_up_sg8_calls = 0;
        uint64_t light_gate_up_v2_calls = 0;
        uint64_t light_linear_sg8_calls = 0;
        uint64_t light_int4_three_row_o_calls = 0;
        uint64_t light_int4_three_row_down_calls = 0;
        uint64_t light_int4_three_row_1sg_o_calls = 0;
        uint64_t light_int4_three_row_1sg_down_calls = 0;
        uint64_t light_int4_three_row_qkvg_calls = 0;
        uint64_t light_int4_three_row_lm_calls = 0;
        uint64_t light_linear_v2_calls = 0;
        uint64_t light_qkvg_sg8_calls = 0;
        uint64_t light_qkvg_v2_calls = 0;
        uint64_t light_prepack_gate_up_calls = 0;
        uint64_t light_prepack_linear_calls = 0;
        uint64_t light_prepack_qkvg_calls = 0;
        uint64_t light_prepack_weight_bytes = 0;
        uint64_t light_df2_chained_calls = 0;
        uint64_t tree_split_calls = 0, tree_cpu_calls = 0, tree_gpu_calls = 0;
        uint64_t tree_device_walks = 0, tree_deferred_commits = 0, tree_scalar_merges = 0;
        uint64_t light_target_verify_calls = 0;
        uint64_t light_qkvg_fused_reduce_calls = 0;
        uint64_t light_qkvg_fused_reduce_decode_calls = 0;
        uint64_t light_splitk_norm_fused_calls = 0;
        uint64_t light_splitk_norm_fused_decode_calls = 0;
        uint64_t light_post_norm_tap_fused_calls = 0;
        uint64_t light_post_norm_tap_fused_decode_calls = 0;
        uint64_t light_tap_copy_calls = 0;
        uint64_t light_nvfp4_fast_alu_calls = 0;
        uint64_t light_nvfp4_fast_alu_prefill_calls = 0;
        uint64_t light_nvfp4_fast_alu_decode_calls = 0;
        uint64_t light_nvfp4_fast_alu_df2_calls = 0;
        uint64_t light_nvfp4_fast_alu_target_decode_calls = 0;
        uint64_t light_nvfp4_alu_v2_calls = 0;
        uint64_t light_nvfp4_alu_v2_decode_calls = 0;
        uint64_t light_nvfp4_alu_v3_calls = 0;
        uint64_t light_nvfp4_alu_v3_decode_calls = 0;
        uint64_t light_int4_subnorm_alu_calls = 0;
        uint64_t light_int4_subnorm_alu_decode_calls = 0;
        uint64_t light_norm_2bar_calls = 0;
        uint64_t light_norm_2bar_decode_calls = 0;
        uint64_t light_fast_argmax_calls = 0;
        uint64_t light_fast_argmax_decode_calls = 0;
        uint32_t splits_req_min = 0;
        uint32_t splits_req_max = 0;
        uint32_t splits_act_min = 0;
        uint32_t splits_act_max = 0;
        std::string attn_fallback_summary;
    };

    MuseGlimmerModel();
    ~MuseGlimmerModel();

    void load(const std::string& model_dir, int max_seq = 32768, int max_chunk = 512, int n_slots = 4);
    void reset_cache(int slot_id = 0);
    void begin_bench_trial(bool count_dispatches);
    void mark_bench_decode_start();
    void flush_pending_dspark_commit();
    // A one-shot CPU callback while the current GPU command owns the
    // model's shared scratch. It may inspect host metadata. Do not change
    // fields, destroy the model or call back into its compute or cache APIs.
    // Model instances require external serialization across threads.
    void set_inflight_hook(std::function<void()> fn);
    BenchDiagnostics end_bench_trial();
    BenchDiagnostics startup_diagnostics() const;
    // Borrowed until the next dispatch, only after a completed single-row
    // readout (LastGreedy or LastLogits).
    const float* last_prefill_logits() const;
    int inplace_prefix_max_truncate() const { return inplace_max_trunc_; }
    int prefill_mega_chunk_size() const { return max_batch_tokens; }
    bool supports_native_nvfp4_tiled_prefill_reuse() const;
    bool supports_tiled_prefill_reuse() const;
    // The server owns policy. This scope may cover exactly one resumed final
    // or KV-only call and, if present, its pending assistant context commit.
    class ShortTiledPrefillScope {
        friend class MuseGlimmerModel;
        explicit ShortTiledPrefillScope(MuseGlimmerModel* model) noexcept : model_(model) {}
        MuseGlimmerModel* model_ = nullptr;
        void release() noexcept;
    public:
        ShortTiledPrefillScope() noexcept = default;
        ShortTiledPrefillScope(const ShortTiledPrefillScope&) = delete;
        ShortTiledPrefillScope& operator=(const ShortTiledPrefillScope&) = delete;
        ShortTiledPrefillScope(ShortTiledPrefillScope&&) noexcept;
        ShortTiledPrefillScope& operator=(ShortTiledPrefillScope&&) noexcept;
        ~ShortTiledPrefillScope() noexcept;
    };
    bool supports_short_tiled_prefill_reuse() const;
    [[nodiscard]] ShortTiledPrefillScope short_tiled_prefill_scope(int base, int pos, int rows, int slot);
    // A separate opt-in path for a final prefill shorter than a full chunk.
    // The caller proves the retained prefix and supplies the exclusive prompt end.
    bool supports_short_final_tiled_prefill_reuse() const;
    [[nodiscard]] ShortTiledPrefillScope short_final_tiled_prefill_scope(
        int base, int pos, int rows, int slot, int prompt_end);
    bool supports_branch_tiles() const;
    int branch_tile_hit(int base, int previous, int end, int matched) const;
    bool supports_fine_tiled_edit() const;
    [[nodiscard]] ShortTiledPrefillScope fine_tiled_edit_scope(
        int base, int previous, int lcp, int pos, int rows, int slot, int prompt_end);
    bool supports_fine_tiled_append() const;
    [[nodiscard]] ShortTiledPrefillScope fine_tiled_append_scope(
        int base, int previous, int pos, int rows, int slot, int prompt_end);
    bool supports_direct_tiled_append(int panel) const;
    [[nodiscard]] ShortTiledPrefillScope direct_tiled_append_scope(
        int base, int previous, int pos, int rows, int slot, int prompt_end, int panel);
    bool supports_first_tiled_append(int alignment) const;
    [[nodiscard]] ShortTiledPrefillScope first_tiled_append_scope(
        int base, int previous, int pos, int rows, int slot, int prompt_end, int alignment);
    bool supports_aligned_snapshots() const {
        return mg_snapshot_reuse_supported(max_slots, num_snapshots, max_batch_tokens,
                                           prefill_mega_chunk_size(), has_vision(), ssd_cache_enabled(),
                                           supports_ragged_prefill(), spec_ngram) &&
               (draft_k <= 0 || (dflash2_dir.empty() && max_dspark_slots() == 0) ||
                (!dflash2_dir.empty() && max_dspark_slots() > 0 && snapshots_include_dspark() &&
                 dspark_swa_window() > 0 && dspark_kv_cap() >= dspark_swa_window()));
    }
    size_t kv_bytes_allocated() const;
    void fill_runtime_profile(RuntimeProfile& p) const;
    bool prefers_fixed_spec_k() const;

    void forward_kv_only(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0);
    // False means that only a prefix of the layers completed. The caller
    // must discard this slot before admitting another request.
    bool forward_kv_only_checked(const int32_t* tokens, int rows, int pos, int slot,
                                 int cancel_layers, const std::atomic<bool>* cancelled);
    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0);
    // On cancellation leave first untouched. The caller must invalidate the partial slot.
    bool forward_and_greedy_checked(const int32_t* tokens, int rows, int pos, int slot, int32_t& first,
                                    int cancel_layers, const std::atomic<bool>* cancelled);
    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0);

    void forward_batch_decode_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int32_t* h_out_tokens);
    void forward_batch_decode_logits(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, std::vector<float>& h_logits_flat);
    void forward_batch_decode_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
        const int* top_ks = nullptr, const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr);

    bool has_vision() const { return false; }
    bool ssd_cache_enabled() const { return false; }
    bool supports_ragged_prefill() const { return false; }
    int max_dspark_slots() const { return ((df2.loaded || spec_ngram) && draft_k > 0) ? max_slots : 0; }
    int dspark_swa_window() const { return df2.loaded ? df2.window : 0; }
    int dspark_kv_cap() const;
    // Populate the slack during prefill when this same slot can be rewound.
    int inplace_dflash2_retention() const { return dspark_kv_cap(); }
    bool snapshots_include_dspark() const { return df2.loaded; }
    int effective_batch_draft_k(int batch_size, int requested_k, bool = false) const {
        if (df2.loaded && requested_k > 0 && batch_size >= 1) {
            return mg_draft_width(requested_k, true, false, true, kMgDraftRows,
                                  df2.block_size, target_verify_capacity).configured;
        }
        return (spec_ngram && batch_size == 1 && requested_k > 0) ? std::min(requested_k, 7) : 0;
    }
    void set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks);
    void set_common_prefix_pages(int) {}
    bool save_boundary_snapshot(int slot_id, int snap_id, bool include_df2 = true);
    bool restore_boundary_snapshot(int slot_id, int snap_id, int expected_pos = 0, bool require_df2 = false);
    bool export_prefix_to_ssd(int, const std::vector<int64_t>&, int, const std::vector<int32_t>&, int) { return false; }
    bool import_prefix_from_ssd(const std::vector<int64_t>&, RadixPrefixCache&, PrefixMatch&) { return false; }
    template <typename... Args> void clear_slot_vision(Args&&...) {}
    template <typename... Args> void prepare_slot_vision(Args&&...) {}
    void commit_dspark_context(int count, int start_pos, int slot_id = 0, int aux_tok_offset = 0);
    void commit_dspark_context_batch(const int32_t* counts, const int32_t* start_pos,
                                     const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B);
    bool has_pending_dspark_commit() const;

    bool spec_seed_history(int slot_id, const int32_t* toks, int n, bool reset = true);
    int try_draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0);
    void draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id = 0,
                      const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* h_out_q = nullptr);
    void draft_tokens_batch(const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
                            int B_seq, int num_draft, int32_t* h_out_drafts,
                            const DFlash2SelectParams* h_sel_params = nullptr,
                            DraftTokenDist* h_out_q = nullptr);

    void forward_verify_greedy(const int32_t* h_tokens, int L, int start_pos, int32_t* h_out_tokens, int slot_id = 0);
    // Bench only, immediately after a successful single-slot chained round.
    std::string df2_shadow_json(int32_t anchor, int nd, const int32_t* drafts,
                                const std::function<bool(int32_t)>& stop) const;

    void configure_df2_tree(int32_t eos, int32_t eos_alt, bool can_collect_shadow);
    const MgTreeConfig& df2_tree_config() const { return tree_config_; }
    void discard_unsubmitted_tree_context(int slot);
    // Single-slot HTTP prefill only. Pass the prompt's admission hit and
    // a non-null first for the last greedy call. A decline owns no work.
    bool try_continue_tree_prefill(const int32_t* tokens, int rows, int pos, int slot,
                                   int cached, int32_t* first);
    bool supports_dflash2_tree() const { return tree_config_.active(); }
    // False means no tree dispatch. A submitted failure throws and must not
    // be retried as a chain. A client disconnect is reported in the result.
    // A positive reusable_prompt is a server guarantee that future hits
    // cannot extend past the prompt. A terminal result can then omit this
    // round's assistant projection. See MgTreeRound::prompt_only_terminal.
    bool run_df2_tree_round(int32_t anchor, int pos, int k, int remaining, int slot,
                            MgTreeRound& result, const std::atomic<bool>* cancelled = nullptr,
                            int reusable_prompt = 0);
    std::string df2_tree_trace_json() const;

    bool draft_and_verify_greedy_round(int32_t anchor_tok, int start_pos, int k,
                                       int32_t* h_out_drafts, int32_t* h_out_verify,
                                       int slot_id = 0);
    void forward_batch_verify_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L, int32_t* h_out_tokens);
    SpecVerifyResult forward_verify_sampled(
        const int32_t* h_tokens, int L, int start_pos,
        float temp, float top_p, std::mt19937& rng,
        const ThinkingBudgetTracker* think_tracker = nullptr,
        int top_k = 0,
        const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists = nullptr,
        float min_p = 0.0f,
        const DryRepetitionTracker* dry_tracker = nullptr,
        int slot_id = 0);
    void forward_batch_verify_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L,
        const float* temps, const float* top_ps,
        std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers,
        SpecVerifyResult* h_out_results,
        const int* top_ks = nullptr,
        const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists = nullptr,
        const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr);
    void rollback_conv_states(int accepted_len, int slot_id = 0);
    void rollback_conv_states_batch(const int32_t* h_accepted_lens, const int32_t* h_slot_ids, int B);
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}
    void reset_profile();
    void print_profile();
    void run_prepack_microbench(const std::string& out_json_path);
    void print_loop_stats() const {}
    void run_tp_worker_loop() {}
    void shutdown_tp_workers() {}

private:
    MgTreeConfig tree_config_{};
    friend struct MgTestAccess;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
