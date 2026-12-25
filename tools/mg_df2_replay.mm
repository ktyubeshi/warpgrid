// Standalone, single-slot Metal diagnostic. Like mg_wave15, do not link model.o.
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "models/muse_glimmer/metal/model.mm"
#include "models/muse_glimmer/df2_replay.hpp"
#include "tokenizer.hpp"

namespace {
using namespace ink::df2_replay;

struct Sample {
    Tape tape;
    id<MTLBuffer> kv;
};

// A committed context row is computed from the target taps through fc,
// hidden_norm and each layer's K/V projections. None uses residual gains.
// Copy just the occupied prefix, with no ring wrap. The attention kernel
// bounds historical reads by anchor_pos, even on a fully populated tape.
void transfer(auto* p, const Sample& s, bool save) {
    replay_require(!p->pending_df2_commit.valid, "pending DF2 commit at snapshot boundary");
    const size_t bytes = s.kv.length / (2 * p->df2_num_layers);
    id<MTLCommandBuffer> cb = [p->queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    replay_require(blit != nil, "replay blit unavailable");
    size_t offset = 0;
    for (int l = 0; l < p->df2_num_layers; ++l) {
        for (int v = 0; v < 2; ++v) {
            id<MTLBuffer> buf = v ? p->df2_v_cache[l] : p->df2_k_cache[l];
            replay_require(bytes && bytes <= buf.length, "invalid DF2 snapshot size");
            if (save)
                [blit copyFromBuffer:buf sourceOffset:0 toBuffer:s.kv destinationOffset:offset size:bytes];
            else
                [blit copyFromBuffer:s.kv sourceOffset:offset toBuffer:buf destinationOffset:0 size:bytes];
            offset += bytes;
        }
    }
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    ink::mg_require_completed(cb, "DF2 replay transfer");
}

void worker(const char* target, const char* assistant, int k, int budget, int context, int chunk, int mib) {
    replay_require(k >= 1 && k < 16 && budget >= 3 && budget < context && context <= 1048576 &&
          chunk >= k+1 && chunk <= context && mib > 0, "invalid replay options");
    ink::Tokenizer tok;
    tok.load(std::string(target) + "/tokenizer.json");
    tok.set_chat_template(ink::Tokenizer::ChatTemplate::MuseGlimmer);
    ink::MuseGlimmerModel model;
    model.dflash2_dir = assistant;
    model.draft_k = k;
    model.enable_prefix_snapshots = false;
    model.load(target, context, chunk, 1);
    auto* p = ink::MgTestAccess::impl(model);
    replay_require(model.df2.loaded && p->df2_num_layers == 5 && model.draft_k == k, "unsupported DF2 shape or width");
    const size_t limit = size_t(mib) << 20;
    const size_t row_bytes = size_t(2) * p->df2_kv_heads * p->df2_head_dim;
    size_t used = 0;
    std::vector<Sample> samples;
    auto stop = [&](int32_t token) { return tok.is_stop_token(token); };
    auto draft = [&](int32_t anchor, int pos, int width, int32_t* out) {
        model.draft_tokens(anchor, pos, width, out);
    };
    auto verify = [&](const int32_t* inputs, int rows, int pos, int32_t* out) {
        if (rows == 1) p->flush_pending_df2_commit(); // scalar tail has no preceding draft call
        model.forward_verify_greedy(inputs, rows, pos, out);
    };
    auto commit = [&](int pos, int rows, int accepted_inputs) {
        if (rows > accepted_inputs) model.rollback_conv_states(accepted_inputs);
        model.commit_dspark_context(accepted_inputs, pos);
    };
    std::cout << "{\"ready\":true,\"cap\":" << p->df2_kv_cap
              << ",\"fusion\":" << int(p->df2_fusion_enabled && p->p_df2_conv1_add_rmsnorm != nil)
              << "}" << std::endl;
    std::string line;
    while (std::getline(std::cin, line)) {
        @autoreleasepool {
            const auto cmd = json::parse(line);
            if (cmd.contains("messages")) {
                auto ids = tok.encode_chat(cmd);
                replay_require(!ids.empty() && ids.size()+budget <= size_t(std::min(context, p->df2_kv_cap)),
                      "prompt + budget exceeds replay ring or context");
                for (auto id : ids) replay_require(id >= 0 && id < model.cfg.vocab_size, "prompt ID out of range");
                model.reset_cache();
                p->df2_gains = ink::MgDf2Gains{};
                const int n = int(ids.size());
                const int first = model.forward_and_greedy(ids.data(), n, 0);
                model.commit_dspark_context(n, 0);
                auto tape = capture(n, budget, k, first, draft, verify, commit, stop);
                p->flush_pending_df2_commit();
                const size_t rows = n + tape.output.size() - 1;
                const size_t bytes = rows * row_bytes * 2 * p->df2_num_layers;
                replay_require(bytes <= limit-used, "replay cache limit exceeded");
                samples.push_back({std::move(tape), p->alloc_private(bytes)});
                transfer(p, samples.back(), true);
                used += bytes;
                std::cout << "{\"prompt_tokens\":" << n << ",\"tokens\":" << samples.back().tape.output.size()
                          << ",\"cache_bytes\":" << used << "}" << std::endl;
            } else if (cmd.contains("gains")) {
                replay_require(!samples.empty() && cmd["gains"].is_string(), "invalid replay request");
                p->df2_gains = ink::MgDf2Gains::parse(cmd["gains"].as_str().c_str(), 5);
                const bool unit = p->df2_gains.values == ink::MgDf2Gains{}.values;
                std::ostringstream result;
                result << "{\"identity\":" << (unit ? "true" : "false") << ",\"rows\":[";
                for (size_t i = 0; i < samples.size(); ++i) {
                    const auto& s = samples[i];
                    transfer(p, s, false);
                    auto rounds = replay(s.tape, draft, stop);
                    if (unit) replay_require(rounds == s.tape.live, "unit replay differs from live draft");
                    if (i) result << ',';
                    result << '[';
                    for (size_t j = 0; j < rounds.size(); ++j) {
                        const auto& r = rounds[j];
                        if (j) result << ',';
                        result << '[' << r.pos << ',' << r.width << ',' << r.accepted << ']';
                    }
                    result << ']';
                }
                std::cout << result.str() << "]}" << std::endl;
            } else if (cmd.contains("clear")) {
                samples.clear();
                used = 0;
                std::cout << "{\"cleared\":true}" << std::endl;
            } else {
                throw std::runtime_error("unknown replay command");
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            if (argc != 8) throw std::runtime_error("expected MODEL DRAFT K TOKENS CONTEXT CHUNK CACHE_MIB");
            worker(argv[1], argv[2], std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]),
                   std::stoi(argv[6]), std::stoi(argv[7]));
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "DF2 replay failed: " << e.what() << std::endl;
            return 1;
        }
    }
}
