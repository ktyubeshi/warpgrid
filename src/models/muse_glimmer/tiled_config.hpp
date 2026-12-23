#pragma once
#include "models/muse_glimmer/tiled_reuse.hpp"
#include <cstdio>
#include <string_view>

namespace ink {

// Unset and unknown modes preserve the cold partition. The explicit lcp
// diagnostic can reproduce the historical partial-row numerical drift.
inline constexpr bool mg_align_inplace_prefix(bool muse_metal, bool inplace, const char* mode) {
    return muse_metal && inplace && (!mode || std::string_view(mode) != "lcp");
}

struct MgTiledSettings {
    MgTiledOptions options{};
    bool exact = false, tiled = false, nvfp4 = false, fine_edit = false, branch = false;

    constexpr const char* mode() const {
        return exact ? (tiled ? "exact+tiled" : "exact") : (tiled ? "tiled" : "aligned");
    }
};

struct MgTiledConfig {
    MgTiledSettings requested, effective;
    bool align_prefill = false, invalid_first = false;
    const char* branch_blocker = nullptr;

    // The worker knows the effective speculation routes only after W8 initialization.
    template<class Model>
    constexpr void resolve_branch(Model& model, bool fixed_k, bool w8_active, bool probe_cut) {
        effective.branch = false;
        branch_blocker = nullptr;
        if (!requested.branch) return;
        const auto& o = effective.options;
        if (!effective.exact || !o.append_tiles || !o.partial_tiles) branch_blocker = "branch_needs_exact_append_partial";
        else if (!fixed_k || w8_active) branch_blocker = "branch_needs_fixed_k_without_w8";
        else if (o.fine_append || o.direct32_append || o.direct64_append || o.first_append || effective.fine_edit)
            branch_blocker = "branch_conflict";
        else if (probe_cut) branch_blocker = "branch_probe_cut";
        else if constexpr (requires { model.supports_branch_tiles(); model.branch_tile_hit(0, 0, 0, 0); }) {
            effective.branch = model.supports_branch_tiles();
            if (!effective.branch) branch_blocker = "branch_unsupported";
        } else branch_blocker = "branch_unavailable";
    }

    // Report the first rejected request without guessing about private PSOs,
    // loaded weights or environment settings the model may have rejected.
    constexpr const char* first_fallback() const {
        const auto& r = requested.options;
        const auto& o = effective.options;
        if (requested.exact && !effective.exact) return "exact_unavailable";
        if (requested.tiled && !effective.tiled) return "tiled_unsupported";
        if (requested.nvfp4 && !effective.nvfp4) return "int4_preferred";
        if (r.short_tiles && !o.short_tiles) return "short_needs_int4_capability";
        if (r.append_tiles && !o.append_tiles) return "append_needs_int4_capability";
        if (r.partial_tiles && !o.partial_tiles) return o.short_tiles ? "partial_unsupported" : "partial_needs_short";
        if (invalid_first) return "first_invalid";
        if ((r.fine_append || r.direct32_append || r.direct64_append || r.first_append || requested.fine_edit) &&
            (!o.partial_tiles || !o.append_tiles)) return "needs_append_partial";
        if (r.fine_append && !o.fine_append) return "fine_append_unsupported";
        if (r.direct32_append && !o.direct32_append) return "direct32_unsupported";
        if (r.direct64_append && !o.direct64_append) return "direct64_unsupported";
        if (r.first_append && !o.first_append) return "first_unsupported";
        if (requested.fine_edit && !effective.fine_edit) return effective.exact ? "edit_unsupported" : "edit_needs_exact";
        return branch_blocker;
    }

    // Existing parity tools match these individual lines and their order.
    void log_startup() const {
        const auto& r = requested.options;
        const auto& o = effective.options;
        auto flag = [](const char* key, bool want, bool on) {
            if (want) std::fprintf(stderr, "[mg-startup] %s=%d requested=1\n", key, int(on));
        };
        flag("nvfp4_tiled_prefill", requested.nvfp4, effective.nvfp4);
        flag("short_tiled_prefill", r.short_tiles, o.short_tiles);
        flag("append_tiled_prefill", r.append_tiles, o.append_tiles);
        flag("partial_tiled_prefill", r.partial_tiles, o.partial_tiles);
        flag("fine_append", r.fine_append, o.fine_append);
        flag("direct32_append", r.direct32_append, o.direct32_append);
        flag("direct64_append", r.direct64_append, o.direct64_append);
        if (r.first_append || invalid_first)
            std::fprintf(stderr, "[mg-startup] first_append=%d requested=%d\n", o.first_append, r.first_append);
        flag("fine_edit", requested.fine_edit, effective.fine_edit);
        if (requested.tiled || requested.exact)
            std::fprintf(stderr, "[mg-startup] inplace_reuse=%s requested=%s\n", effective.mode(), requested.mode());
    }
};

// Resolve once per worker. Probe only requested capabilities. Real model
// checks include slots, loaded PSOs, projection modes and DF2 compatibility.
template<class Model, class Env>
constexpr MgTiledConfig mg_resolve_tiled_config(Model& model, bool muse_metal, bool inplace,
                                                int max_truncate, Env env) {
    MgTiledConfig cfg{};
    if (!muse_metal) return cfg;
    auto& r = cfg.requested;
    auto& e = cfg.effective;
    const auto on = [&](const char* key) {
        const char* raw = env(key);
        return raw && std::string_view(raw) == "1";
    };
    r.branch = on("WARPGRID_MG_BRANCH_TILES");
    if (!inplace) return cfg;
    const char* raw = env("WARPGRID_MG_INPLACE_REUSE");
    cfg.align_prefill = mg_align_inplace_prefix(muse_metal, inplace, raw);
    const std::string_view mode = raw ? raw : "";
    r.exact = mode == "exact" || mode == "exact+tiled";
    r.tiled = mode == "tiled" || mode == "exact+tiled";
    if constexpr (requires { model.last_prefill_logits(); model.spec_ngram; model.flush_pending_dspark_commit(); })
        e.exact = r.exact && !model.spec_ngram && max_truncate > 0;
    if (!r.tiled) return cfg;

    r.nvfp4 = on("WARPGRID_MG_NVFP4_TILED_PREFILL");
    r.options.short_tiles = on("WARPGRID_MG_SHORT_TILED_PREFILL");
    r.options.append_tiles = on("WARPGRID_MG_APPEND_TILED_PREFILL");
    r.options.partial_tiles = on("WARPGRID_MG_PARTIAL_TILED_PREFILL");
    r.options.fine_append = on("WARPGRID_MG_FINE_APPEND");
    r.options.direct32_append = on("WARPGRID_MG_DIRECT32_APPEND");
    r.options.direct64_append = on("WARPGRID_MG_DIRECT64_APPEND");
    if (const char* value = env("WARPGRID_MG_FIRST_APPEND")) {
        const std::string_view first(value);
        r.options.first_append = first == "128" ? 128 : first == "32" ? 32 : 0;
        cfg.invalid_first = !r.options.first_append && first != "0";
    }
    r.fine_edit = on("WARPGRID_MG_FINE_EDIT");

    if constexpr (requires(const Model& m) { m.supports_tiled_prefill_reuse(); })
        e.tiled = model.supports_tiled_prefill_reuse();
    if (!e.tiled) {
        if constexpr (requires(const Model& m) { m.supports_native_nvfp4_tiled_prefill_reuse(); })
            e.nvfp4 = r.nvfp4 && model.supports_native_nvfp4_tiled_prefill_reuse();
        e.tiled = e.nvfp4;
        return cfg;  // NVFP4 permits native tiles only.
    }

    const auto& want = r.options;
    auto& o = e.options;
    if constexpr (requires { model.supports_short_tiled_prefill_reuse();
                             model.short_tiled_prefill_scope(0, 0, 0, 0); })
        o.short_tiles = want.short_tiles && model.supports_short_tiled_prefill_reuse();
    // Whole-chunk append needs the short capability, not the short switch or scope.
    if constexpr (requires(const Model& m) { m.supports_short_tiled_prefill_reuse(); })
        o.append_tiles = want.append_tiles && (o.short_tiles || model.supports_short_tiled_prefill_reuse());
    if constexpr (requires { model.supports_short_final_tiled_prefill_reuse();
                             model.short_final_tiled_prefill_scope(0, 0, 0, 0, 0); })
        o.partial_tiles = o.short_tiles && want.partial_tiles && model.supports_short_final_tiled_prefill_reuse();
    if (!o.partial_tiles || !o.append_tiles) return cfg;

    // These switches are independent. Each route checks its own PSOs.
    if constexpr (requires { model.supports_fine_tiled_append(); model.fine_tiled_append_scope(0, 0, 0, 0, 0, 0); })
        o.fine_append = want.fine_append && model.supports_fine_tiled_append();
    if constexpr (requires { model.supports_direct_tiled_append(0);
                             model.direct_tiled_append_scope(0, 0, 0, 0, 0, 0, 0); }) {
        o.direct32_append = want.direct32_append && model.supports_direct_tiled_append(32);
        o.direct64_append = want.direct64_append && model.supports_direct_tiled_append(64);
    }
    if constexpr (requires { model.supports_first_tiled_append(0);
                             model.first_tiled_append_scope(0, 0, 0, 0, 0, 0, 0); }) {
        if (want.first_append && model.supports_first_tiled_append(want.first_append))
            o.first_append = want.first_append;
    }
    if constexpr (requires { model.supports_fine_tiled_edit(); model.fine_tiled_edit_scope(0, 0, 0, 0, 0, 0, 0); })
        e.fine_edit = r.fine_edit && e.exact && model.supports_fine_tiled_edit();
    return cfg;
}

}  // namespace ink
