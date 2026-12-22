#include "json.hpp"
#include "models/muse_glimmer/spec_lookup.hpp"
#include "models/muse_glimmer/suffix_drafter.hpp"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

static std::string esc(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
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
                if (c < 0x20) {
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

static void write_i32_arr(std::ostream& os, const int32_t* p, size_t n) {
    os << '[';
    for (size_t i = 0; i < n; ++i) {
        if (i) os << ',';
        os << p[i];
    }
    os << ']';
}

static void write_prop(std::ostream& os, const ink::MgLookupProposal& p) {
    os << "{\"hit\":" << (p.hit ? "true" : "false")
       << ",\"source\":\"" << esc(p.source ? p.source : "none") << "\""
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
    write_i32_arr(os, p.tokens.data(), (size_t)std::max(0, p.len));
    os << '}';
}

static void write_suffix_prop(std::ostream& os, const ink::MgSuffixProposal& p) {
    os << "{\"hit\":" << (p.hit ? "true" : "false")
       << ",\"source\":\"suffix\""
       << ",\"matched_n\":" << p.matched_n
       << ",\"key_start\":" << p.key_start
       << ",\"cont_pos\":" << p.cont_pos
       << ",\"avail\":" << p.cont_len
       << ",\"len\":" << p.draft_tokens.size()
       << ",\"recommended_w\":" << p.recommended_w
       << ",\"tentative_cursor\":" << p.tentative_cursor
       << ",\"from_cursor\":" << (p.from_cursor ? "true" : "false")
       << ",\"from_gen\":" << (p.from_gen ? "true" : "false")
       << ",\"origin\":\"" << (p.from_gen ? "generated" : "prompt") << "\""
       << ",\"tokens\":";
    write_i32_arr(os, p.draft_tokens.data(), p.draft_tokens.size());
    os << '}';
}

static int lcp_len(const ink::MgLookupProposal& p, const std::vector<int32_t>& gt) {
    if (!p.hit || p.len <= 0) return -1;
    const size_t lim = std::min((size_t)p.len, gt.size());
    size_t i = 0;
    while (i < lim && p.tokens[i] == gt[i]) ++i;
    return (int)i;
}

static std::vector<int32_t> read_i32_vec(const json::Value& v) {
    std::vector<int32_t> out;
    if (!v.is_array()) return out;
    out.reserve(v.arr.size());
    for (const auto& el : v.arr) out.push_back((int32_t)el.as_i64());
    return out;
}

static std::vector<int> read_int_vec(const json::Value& v, const std::vector<int>& def) {
    if (!v.is_array() || v.arr.empty()) return def;
    std::vector<int> out;
    out.reserve(v.arr.size());
    for (const auto& el : v.arr) out.push_back(el.as_int());
    return out;
}

} // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        try {
            json::Value req = json::Parser(line.data(), line.size()).parse();
            const std::string req_id = req["request_id"].as_str();
            const auto orders = read_int_vec(req["orders"], {4, 8, 16, 32});
            const int max_k = req.contains("max_k") ? req["max_k"].as_int(7) : 7;
            const int ring_cap = req.contains("ring_capacity") ? req["ring_capacity"].as_int(65536) : 65536;
            const size_t max_bytes = req.contains("max_index_bytes")
                ? (size_t)std::max<int64_t>(0, req["max_index_bytes"].as_i64(8 * 1024 * 1024))
                : (8u * 1024u * 1024u);
            const int cd_strikes = req.contains("cooldown_strikes") ? req["cooldown_strikes"].as_int(2) : 2;
            const int cd_tokens = req.contains("cooldown_tokens") ? req["cooldown_tokens"].as_int(16) : 16;
            const bool eval_ngrams = !req.contains("eval_ngrams") || req["eval_ngrams"].as_bool(true);
            const bool eval_suffix = req.contains("eval_suffix") && req["eval_suffix"].as_bool(false);
            const int suffix_max_w = req.contains("suffix_max_w") ? req["suffix_max_w"].as_int(std::min(64, max_k + 1)) : std::min(64, max_k + 1);

            const std::vector<int32_t> prompt_ids = read_i32_vec(req["prompt_ids"]);
            const int64_t prompt_len = (int64_t)prompt_ids.size();

            ink::MgDynamicEngramConfig cfg;
            cfg.orders = orders;
            cfg.max_k = max_k;
            cfg.ring_capacity = ring_cap;
            cfg.max_index_bytes = max_bytes;
            cfg.cooldown_strikes = cd_strikes;
            cfg.cooldown_tokens = cd_tokens;

            ink::MgDynamicEngramIndex idx_nocd;
            ink::MgDynamicEngramIndex idx_cd;
            if (!idx_nocd.init(cfg) || !idx_cd.init(cfg)) {
                std::cout << "{\"request_id\":\"" << esc(req_id) << "\",\"error\":\"engram_init_failed\"}\n" << std::flush;
                continue;
            }

            auto tb0 = std::chrono::steady_clock::now();
            idx_nocd.build_from_prompt(prompt_ids.data(), (int)prompt_ids.size());
            auto tb1 = std::chrono::steady_clock::now();
            const int64_t build_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(tb1 - tb0).count();
            idx_cd.build_from_prompt(prompt_ids.data(), (int)prompt_ids.size());

            ink::MgSuffixDrafter suf;
            if (eval_suffix) {
                ink::MgSuffixConfig scfg;
                scfg.upstream_compat = true;
                scfg.max_width = std::clamp(suffix_max_w, 2, 64);
                suf.configure(scfg);
                suf.reset(prompt_ids);
            }

            std::vector<int32_t> hist = prompt_ids;

            std::ostringstream os;
            os << "{\"request_id\":\"" << esc(req_id) << "\""
               << ",\"allocated_bytes\":" << idx_nocd.allocated_bytes()
               << ",\"entry_capacity\":" << idx_nocd.entry_capacity()
               << ",\"ring_capacity\":" << idx_nocd.ring_capacity()
               << ",\"build_ns\":" << build_ns
               << ",\"rounds\":[";

            const auto& rarr = req["rounds"];
            bool first_r = true;
            bool had_error = false;
            if (rarr.is_array()) {
                for (const auto& rv : rarr.arr) {
                    const int round_id = rv["round_id"].as_int();
                    const int64_t pos = rv["pos"].as_i64();
                    const int32_t anchor = (int32_t)rv["anchor_id"].as_i64();
                    const int cur_k = std::min(rv["requested_k"].as_int(max_k), max_k);
                    const std::vector<int32_t> committed = read_i32_vec(rv["committed_tokens"]);
                    const std::vector<int32_t> gt_after = read_i32_vec(rv["gt_after"]);

                    if ((int64_t)hist.size() != pos || idx_nocd.end_pos() != pos || idx_cd.end_pos() != pos) {
                        had_error = true;
                        os.str("");
                        os.clear();
                        os << "{\"request_id\":\"" << esc(req_id)
                           << "\",\"error\":\"history_desync_round_" << round_id
                           << "_hist_" << hist.size() << "_pos_" << pos << "\"}";
                        break;
                    }

                    const uint64_t ev_before = idx_nocd.evictions();
                    std::array<ink::MgLookupProposal, 3> p_nocd{};
                    std::array<ink::MgLookupProposal, 3> p_cd{};
                    auto tl0 = std::chrono::steady_clock::now();
                    const int n_nocd = idx_nocd.lookup_top3(anchor, cur_k, p_nocd.data(), 3, false);
                    auto tl1 = std::chrono::steady_clock::now();
                    const int64_t lookup_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(tl1 - tl0).count();
                    const int n_cd = idx_cd.lookup_top3(anchor, cur_k, p_cd.data(), 3, true);
                    const bool cd_skip = (n_nocd > 0 && n_cd == 0);

                    ink::MgLookupProposal p_ng, p_ng4, p_pr, p_pr4;
                    if (eval_ngrams) {
                        p_ng = ink::mg_lookup_ngram_full(hist, anchor, cur_k, 2, 4, 1, prompt_len);
                        p_ng4 = ink::mg_lookup_ngram_full(hist, anchor, cur_k, 4, 4, 4, prompt_len);
                        p_pr = ink::mg_lookup_prompt_only(hist, prompt_len, anchor, cur_k, 2, 4, 1);
                        p_pr4 = ink::mg_lookup_prompt_only(hist, prompt_len, anchor, cur_k, 4, 4, 4);
                    }
                    ink::MgSuffixProposal p_suf;
                    int64_t suffix_lookup_ns = -1;
                    if (eval_suffix) {
                        auto ts0 = std::chrono::steady_clock::now();
                        p_suf = suf.peek_before_anchor(anchor, suffix_max_w);
                        auto ts1 = std::chrono::steady_clock::now();
                        suffix_lookup_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(ts1 - ts0).count();
                    }

                    auto tu0 = std::chrono::steady_clock::now();
                    for (int32_t tok : committed) {
                        idx_nocd.append_token(tok);
                    }
                    auto tu1 = std::chrono::steady_clock::now();
                    const int64_t update_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(tu1 - tu0).count();
                    const uint64_t ev_after = idx_nocd.evictions();

                    const int cd_lcp = (n_cd > 0) ? lcp_len(p_cd[0], gt_after) : -1;
                    for (int32_t tok : committed) {
                        hist.push_back(tok);
                        idx_cd.append_token(tok);
                    }
                    if (n_cd > 0 && cd_lcp >= 0) {
                        idx_cd.record_outcome(p_cd[0], cd_lcp, pos + (int64_t)committed.size());
                    }
                    if (eval_suffix) {
                        suf.commit_warpgrid((int)committed.size(), committed.data(), false, 0, -1);
                    }

                    if (!first_r) os << ',';
                    first_r = false;
                    os << "{\"round_id\":" << round_id
                       << ",\"lookup_ns\":" << lookup_ns
                       << ",\"update_ns\":" << update_ns
                       << ",\"evictions_before\":" << ev_before
                       << ",\"evictions_after\":" << ev_after
                       << ",\"cooldown_skipped\":" << (cd_skip ? "true" : "false")
                       << ",\"top3_nocd\":[";
                    for (int i = 0; i < n_nocd; ++i) {
                        if (i) os << ',';
                        write_prop(os, p_nocd[(size_t)i]);
                    }
                    os << "],\"top3_cd\":[";
                    for (int i = 0; i < n_cd; ++i) {
                        if (i) os << ',';
                        write_prop(os, p_cd[(size_t)i]);
                    }
                    os << "]";
                    if (eval_ngrams) {
                        os << ",\"ngram_full\":"; write_prop(os, p_ng);
                        os << ",\"ngram_4x4\":"; write_prop(os, p_ng4);
                        os << ",\"prompt_only\":"; write_prop(os, p_pr);
                        os << ",\"prompt_only_4x4\":"; write_prop(os, p_pr4);
                    }
                    if (eval_suffix) {
                        os << ",\"suffix_lookup_ns\":" << suffix_lookup_ns;
                        os << ",\"suffix\":"; write_suffix_prop(os, p_suf);
                    }
                    os << '}';
                }
            }
            if (had_error) {
                std::cout << os.str() << "\n" << std::flush;
            } else {
                std::cout << os.str() << "]"
                          << ",\"evictions\":" << idx_nocd.evictions()
                          << ",\"evictions_cd\":" << idx_cd.evictions()
                          << "}\n" << std::flush;
            }
        } catch (const std::exception& e) {
            std::cout << "{\"error\":\"" << esc(e.what()) << "\"}\n" << std::flush;
        }
    }
    return 0;
}
