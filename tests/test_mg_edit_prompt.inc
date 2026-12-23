#include "models/muse_glimmer/edit_prompt.hpp"
#include "models/muse_glimmer/w8_route.hpp"

#include <numeric>
#include <string>
#include <vector>

namespace mg_edit_test {

using Tokens = std::vector<int32_t>;

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "mg_edit_prompt failed on %s\n", message);
        ++g_failed;
    }
}

Tokens sequence(int first, int n) {
    Tokens ids(n);
    std::iota(ids.begin(), ids.end(), first);
    return ids;
}

ink::MgEditHit match(const Tokens& prompt, const Tokens& emitted, int32_t eos = -1) {
    return ink::mg_edit_prompt(prompt, std::span(emitted).first(emitted.size() - 1),
                               emitted.back(), [eos](int32_t id) { return id == eos; });
}

void windows() {
    const auto prompt = sequence(10, 34);
    auto history = sequence(10, 32);
    auto hit = match(prompt, history);
    check(hit.next == 32 && hit.exact_suffix == 32 && hit.mismatches == 0 && hit.support == 1 &&
          hit.drafts[0] == 42 && hit.drafts[1] == 43, "full match");
    check(!match(prompt, sequence(11, 31)).hit(), "too little emitted history");
    check(!match(sequence(10, 33), history).hit(), "partial continuation");
    for (int stop : {41, 42, 43}) check(!match(prompt, history, stop).hit(), "stop token");
    history.back() = 900;
    check(!match(prompt, history).hit(), "changed anchor");
    history.back() = 41;
    history[1] = 901;
    history[14] = 902;
    history[29] = 903;
    history.insert(history.begin(), 4096, 99);
    hit = match(prompt, history);
    check(hit.next == 32 && hit.mismatches == 3 && hit.exact_suffix == 2 &&
          hit.drafts[0] == 42 && hit.drafts[1] == 43, "three edits with a short exact suffix");
    history[4096] = 904;
    check(!match(prompt, history).hit(), "four changes");
}

void ambiguity() {
    const auto history = sequence(1, 32);
    auto a = sequence(1, 34);
    auto b = a;
    b[33] = 77;
    Tokens prompt;
    auto append = [&](const Tokens& row) { prompt.insert(prompt.end(), row.begin(), row.end()); };
    append(a);
    append(a);
    check(match(prompt, history).support == 2, "equal continuations");
    append(b);
    check(!match(prompt, history).hit(), "different second continuation token");
    prompt.clear();
    a[3] = b[3] = 800;
    append(a);
    append(b);
    check(!match(prompt, history).hit(), "tied approximate continuations");
    append(sequence(1, 34));
    const auto hit = match(prompt, history);
    check(hit.next == 100 && hit.mismatches == 0 && hit.support == 1, "stronger later match");
    append(history);
    check(!match(prompt, history).hit(), "tied match at end of prompt");
}

void edits() {
    auto prompt = sequence(1, 34);
    auto history = sequence(1, 32);
    history[4] = 501;
    prompt[32] = 5;
    check(!match(prompt, history).hit(), "known change after 27 matching tokens");
    prompt[32] = 33;
    prompt[33] = 5;
    check(!match(prompt, history).hit(), "change on second token");
    prompt[16] = 5;
    history[16] = 502;
    check(!match(prompt, history).hit(), "inconsistent past replacements");
    prompt[33] = 34;
    check(match(prompt, history).drafts[0] == 33, "unaffected source stays literal");

    // A tied, unsafe occurrence must veto even a matching continuation.
    auto a = sequence(1, 34);
    auto b = a;
    a[5] = 33;
    b[5] = 85;
    b.insert(b.end(), a.begin(), a.end());
    check(!match(b, sequence(1, 32)).hit(), "one tied source was changed");
}

void long_prompt() {
    auto prompt = sequence(1, 34);
    prompt.resize(64500, 0);
    const auto history = sequence(1, 32);
    auto row = sequence(1, 34);
    for (int i = 0; i < 24; ++i) prompt.insert(prompt.end(), row.begin(), row.end());
    check(match(prompt, history).support == 25, "all repeated occurrences");
    prompt[32] = 701;
    check(!match(prompt, history).hit(), "oldest conflicting occurrence");
    auto shifted = sequence(1, 32);
    shifted.insert(shifted.begin() + 20, 777);
    check(!match(row, shifted).hit(), "insertion drift");
}

void route_guards() {
    using namespace ink;
    constexpr auto mode = MgW8RouteMode::Edit;
    const auto env = parse_mg_w8_route_env("edit");
    check(env.mode == mode && mg_w8_is_narrow(mode) &&
          std::string(mg_w8_route_mode_name(mode)) == "edit", "opt-in route");
    auto resolve = [&](int k, const char* cap, int slots = 1, bool greedy = true,
                       MgLookupMode lookup = MgLookupMode::Off) {
        return resolve_mg_w8_route(env, parse_mg_w8_max_w_env(cap), lookup, greedy, true, false, slots, k);
    };
    for (auto cap : {static_cast<const char*>(nullptr), "8", "16", "32", "64"}) {
        auto res = resolve(2, cap);
        check(res.effective == mode && res.max_w == 3, "fixed three-row verification");
    }
    check(resolve(2, "3").effective == MgW8RouteMode::Off, "invalid width");
    check(resolve(7, "8").reason == "edit_requires_k2", "wrong draft k");
    check(resolve(2, "8", 2).effective == MgW8RouteMode::Off, "multiple slots");
    check(resolve(2, "8", 1, false).effective == MgW8RouteMode::Off, "sampling");
    check(resolve(2, "8", 1, true, MgLookupMode::Prompt).effective == MgW8RouteMode::Off, "old lookup");
    struct Diagnostics {
        std::string quant_format = "int4", opt_profile = "m3_ultra", gpu_df2_verify = "chained";
        std::string resident_bf16 = "off", prepack_eff = "off", attn_split_kv = "decode", attn_t1_gqa = "off";
        unsigned linear_multi_m_max = 3;
    } d;
    check(mg_w8_calibrated(d, 2, mode) && !mg_w8_calibrated(d, 7, mode), "calibrated k2");
    d.attn_split_kv = "auto";
    check(!mg_w8_calibrated(d, 2, mode), "decode attention required");
    MgW8RouteController rc;
    check(!rc.init(mode, 8) && !rc.active(), "uncalibrated");
    auto plan = [&](int width, int budget) {
        return mg_history_plan(62, 68, 6, width, 8, 8, 8, 1, [=](int n) { return budget < n; }, mode);
    };
    check(plan(3, 3).logical_end == 65 && plan(3, 2).needs_logits &&
          !plan(2, 3).allowed() && !plan(4, 4).allowed(), "row plan and budget");
}

void route_history() {
    using namespace ink;
    MgW8RouteController rc;
    check(rc.init(MgW8RouteMode::Edit, 64, {}, {}, true) && rc.max_w() == 3, "edit init");
    const auto prompt = sequence(1, 40);
    auto seed = [&](const Tokens& source, const Tokens& generated) {
        rc.reset_prompt(source);
        for (auto id : generated) rc.commit_round(id, nullptr, 0, 1, true, id + 1, rc.history_size() + 1, {});
    };
    auto select = [&](int anchor = 32, int stop = -1, int ctx = 2, int out = 3, int cap = 3,
                      int k = 2, int delta = 0) {
        return rc.select_round(anchor, ctx, out, cap, [=](int id) { return id == stop; },
                               rc.history_size() + delta, k);
    };
    seed(prompt, sequence(17, 15));
    check(select().prompt_unavailable, "no fallback on exact 16");
    auto generated = sequence(1, 31);
    generated[29] = 700;
    seed(prompt, generated);
    check(!rc.suffix().config().index_ngrams, "no unused index");
    for (int stop : {32, 33, 34}) check(!select(32, stop).use_cpu_verify, "stop near edit");
    check(!select(32, -1, 1).use_cpu_verify && !select(32, -1, 2, 2).use_cpu_verify &&
          !select(32, -1, 2, 3, 2).use_cpu_verify, "short context, output or capacity");
    check(!select(32, -1, 2, 3, 3, 1).use_cpu_verify &&
          !select(32, -1, 2, 3, 3, 2, 1).use_cpu_verify, "wrong k or position");
    const auto d = select();
    check(d.use_cpu_verify && d.verify_w == 3 && d.verify_k == 2 &&
          d.cand.origin == MgMatchOrigin::Prompt && d.cand.match_len == 2 &&
          d.cand.len == 2 && d.cand.tokens[0] == 33 && d.cand.tokens[1] == 34, "short suffix in aligned edit");
    rc.commit_round(32, d.cand.tokens.data(), 2, 3, true, 35, rc.history_size() + 3, d);
    check(!rc.suffix().cursor_locked(), "no stale cursor");
    const auto e = select(35);
    check(e.use_cpu_verify && !e.cand.from_cursor && e.cand.tokens[0] == 36, "fresh alignment");
    rc.commit_round(35, e.cand.tokens.data(), 1, 2, true, 800, rc.history_size() + 2, e);
    check(rc.history_size() == 76 && rc.suffix().snapshot().hist.back() == 36 &&
          select(800).prompt_unavailable, "rejected suffix excluded");
    check(rc.stats().suffix_rounds == 2 && rc.stats().verify_w_hist[3] == 2 &&
          rc.stats().suffix_accepted == 3 && rc.stats().df2_rounds == 31, "existing counters");
    auto repeated = prompt;
    repeated.insert(repeated.end(), generated.begin(), generated.end());
    seed(sequence(101, 40), repeated);
    check(select().prompt_unavailable, "no generated source");
    auto changed = prompt;
    changed[32] = 30;
    seed(changed, generated);
    check(select().prompt_unavailable, "no substitution");
    check(rc.init(MgW8RouteMode::Narrow, 64, {}, {}, true), "narrow init");
    seed(prompt, generated);
    check(select().prompt_unavailable, "narrow keeps exact-match requirement");
    seed(prompt, sequence(17, 15));
    check(select().use_cpu_verify, "narrow keeps exact 16");
}

void run() {
    windows();
    ambiguity();
    edits();
    long_prompt();
    route_guards();
    route_history();
}

}  // namespace mg_edit_test
