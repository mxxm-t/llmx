// A reply's decode path on a real model: the prompt read as one prefill, then each forced id of a fixture fed as a decode step, as a request alone runs through the server.
// Each step prints its greedy token and the forced one with their logits, and with `draft_from` forced first the drafts from that id; it exits 1 where a forced id is off the greedy path and 2 on a bad fixture entry (docs/TESTS.md).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#include "backends/devices.hpp"
#include "core/args.hpp"
#include "core/json.hpp"
#include "inference/load.hpp"
#include "inference/logprobs.hpp"

// Entry i of a fixture's array `name` as a token id: a finite whole number from 0 to 2^32 - 1 below `vocab`, or an error naming the entry.
static uint32_t fixture_id(const jmini::Value& v, const char* name, size_t i, size_t vocab) {
    const std::string at = std::string(name) + "[" + std::to_string(i) + "]";
    if (!v.isNumber()) throw std::runtime_error(at + " is not a number");
    const double x = v.asNumber();
    if (!std::isfinite(x) || x != std::floor(x) || x < 0 || x > 4294967295.0) throw std::runtime_error(at + " is not a whole number from 0 to 4294967295");
    if (x >= (double)vocab) throw std::runtime_error(at + " lies outside the vocabulary");
    return (uint32_t)x;
}

int main(int argc, char** argv) {
    const core::Utf8Args utf8_args(argc, argv);
    if (argc < 3) {
        std::fprintf(stderr, "usage: llmx-decode-probe <model.gguf> <fixture.json> [device [tensor width]]\n");
        return 2;
    }
    try {
        std::ifstream in(argv[2], std::ios::binary);
        if (!in) throw std::runtime_error(std::string("cannot read ") + argv[2]);
        const jmini::Value fixture = jmini::parse(std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()));
        const jmini::Value *prompt = fixture.get("prompt"), *prompt_ids = fixture.get("prompt_ids"), *ids = fixture.get("ids"), *tokens = fixture.get("tokens");
        const bool text = prompt && prompt->isString() && !prompt_ids, given = !prompt && prompt_ids && prompt_ids->isArray() && !prompt_ids->asArray().empty();
        if (!(text || given) || !ids || !ids->isArray() || !tokens || !tokens->isArray() || tokens->asArray().size() != 2)
            throw std::runtime_error("the fixture needs a prompt or its ids, its forced ids and the two tokens where the replies part");
        const std::string device = argc > 3 ? argv[3] : "0";
        const jmini::Value* draft = fixture.get("draft");
        if (draft && (!draft->isNumber() || draft->asNumber() != std::floor(draft->asNumber()) || draft->asNumber() < 1 || draft->asNumber() > 63))
            throw std::runtime_error("draft is not a whole number from 1 to 63");
        infer::PlacementRequest request;
        // A bare index is a Vulkan device; a named one, rocm:1 say, is taken as named.
        for (const std::string& d : core::comma_list(device)) request.names.push_back(d == "cpu" || d.find(':') != std::string::npos ? d : "vulkan:" + d);
        request.width = argc > 4 ? (size_t)std::atoi(argv[4]) : 1;
        // A fixture's `drafter_file` holds the MTP blocks the draft takes, beside the model, rather than its own (infer::load_model).
        const jmini::Value* drafter_file = fixture.get("drafter_file");
        if (drafter_file && (!drafter_file->isString() || !draft)) throw std::runtime_error("drafter_file is not a path beside a draft count");
        request.drafter = draft != nullptr && !drafter_file;
        const jmini::Value* draft_from = fixture.get("draft_from");
        if (draft_from && (!draft_from->isString() || draft_from->asString() != "forced" || !draft)) throw std::runtime_error("draft_from is not forced beside a draft count");
        const bool forced_drafts = draft_from != nullptr;
        if (const jmini::Value* dtype = fixture.get("dtype")) {
            if (!dtype->isString() || dtype->asString() != "f32") throw std::runtime_error("dtype is not f32");
            request.dtype = backend::Dtype::f32;
        }
        // One share of the layers a stage, as --layer-shares takes them; without it the fit places the layers.
        if (const jmini::Value* shares = fixture.get("layer_shares")) {
            if (!shares->isArray()) throw std::runtime_error("layer_shares is not a list of whole numbers");
            for (const jmini::Value& share : shares->asArray()) {
                if (!share.isNumber() || share.asNumber() != std::floor(share.asNumber()) || share.asNumber() < 0 || share.asNumber() > 999999) throw std::runtime_error("layer_shares is not a list of whole numbers");
                request.shares.push_back((int)share.asNumber());
            }
        }
        infer::ModelOptions options;
        options.kv_tokens = 4096;
        // A verify retracted inside a mark needs a mark slot saving the rows of a verify pass of at most 64.
        if (fixture.get("verify")) options.mark_slots = 1, options.mark_rows = 64;
        if (const jmini::Value* cache = fixture.get("cache")) {
            if (!cache->isString()) throw std::runtime_error("cache is not a cache type");
            options.kv_k = options.kv_v = backend::kv_type_of(cache->asString());
        }
        const auto loaded = infer::load_model(argv[1], backend::make_backends(request.names, false, request.width), request, options, {}, infer::LoadMode{},
                                              drafter_file ? drafter_file->asString() : std::string());
        std::fputs(loaded->plan.c_str(), stderr);
        infer::Model& model = *loaded->model;
        const size_t vocab = model.n_vocab();
        std::vector<uint32_t> forced;
        for (size_t i = 0; i < ids->asArray().size(); ++i) forced.push_back(fixture_id(ids->asArray()[i], "ids", i, vocab));
        const uint32_t a = fixture_id(tokens->asArray()[0], "tokens", 0, vocab), b = fixture_id(tokens->asArray()[1], "tokens", 1, vocab);

        std::vector<uint32_t> prompt_tokens;
        if (text) prompt_tokens = loaded->tok->encode(prompt->asString());
        else
            for (size_t i = 0; i < prompt_ids->asArray().size(); ++i) prompt_tokens.push_back(fixture_id(prompt_ids->asArray()[i], "prompt_ids", i, vocab));
        std::printf("%s on %s: %zu prompt tokens, %zu forced ids\n", argv[1], request.names[0].c_str(), prompt_tokens.size(), forced.size());
        std::vector<float> logits = model.prefill(prompt_tokens);
        // Draft row m of a draft from `id`, its logits printed after `label`.
        const auto print_drafts = [&](const char* label, uint32_t id) {
            std::vector<uint32_t> drafts;
            model.draft(id, (size_t)draft->asNumber(), drafts);
            std::printf("%s pick %u, %zu drafts\n", label, id, drafts.size());
            for (size_t m = 0; m < drafts.size(); ++m) {
                const float* row = model.draft_logits(m);
                std::printf("%s %zu %u:", label, m, drafts[m]);
                for (size_t i = 0; i < vocab; ++i) std::printf(" %.9g", row[i]);
                std::printf("\n");
            }
        };
        // The n best ids, or every id of a smaller vocabulary, best first and a tie to the lower id, as greedy sampling takes the first.
        auto best = [&](size_t n) { return infer::top_logprobs(logits.data(), vocab, 0.0, n); };
        size_t off = 0;
        for (size_t s = 0; s < forced.size(); ++s) {
            const auto top = best(2);
            off += top[0].id != forced[s];
            std::printf("step %zu greedy %u %.6f", s, top[0].id, logits[top[0].id]);
            if (top.size() > 1) std::printf(" second %u %.6f", top[1].id, logits[top[1].id]);
            std::printf(" forced %u %.6f\n", forced[s], logits[forced[s]]);
            if (forced_drafts) print_drafts(("forced draft " + std::to_string(s)).c_str(), forced[s]);
            const float* p = model.step((int)forced[s]);
            logits.assign(p, p + model.n_vocab());
        }
        // A fixture's `verify` ids are fed as one verify inside a mark and retracted to the first `keep` of them, as a partly accepted draft is; the last kept row's logits go on.
        if (const jmini::Value* verify = fixture.get("verify")) {
            const jmini::Value* keep = fixture.get("keep");
            if (!verify->isArray() || verify->asArray().empty() || !keep || !keep->isNumber() || keep->asNumber() != std::floor(keep->asNumber()) || keep->asNumber() < 1 ||
                keep->asNumber() > (double)verify->asArray().size())
                throw std::runtime_error("verify is not a list of ids beside a keep from 1 to its length");
            std::vector<uint32_t> chain;
            for (size_t i = 0; i < verify->asArray().size(); ++i) chain.push_back(fixture_id(verify->asArray()[i], "verify", i, vocab));
            const size_t kept = (size_t)keep->asNumber(), length = prompt_tokens.size() + forced.size() + kept;
            // As generate does, a draft runs before the mark, so the verify's rows fall over rows a block already wrote.
            if (draft) {
                std::vector<uint32_t> before;
                model.draft(best(1)[0].id, (size_t)draft->asNumber(), before);
            }
            if (!model.mark()) throw std::runtime_error("the model refused a mark before the verify");
            const float* rows = model.step(chain.data(), chain.size());
            logits.assign(rows + (kept - 1) * model.n_vocab(), rows + kept * model.n_vocab());
            if (model.retract(length) != length) throw std::runtime_error("the retract did not reach the kept length");
            std::printf("verify %zu ids, %zu kept\n", chain.size(), kept);
        }
        std::printf("step %zu best", forced.size());
        for (const auto& t : best(5)) std::printf(" %u %.6f", t.id, logits[t.id]);
        std::printf("\nstep %zu tokens %u %.6f %u %.6f, the first ahead by %.6f\n", forced.size(), a, logits[a], b, logits[b], logits[a] - logits[b]);
        if (draft) print_drafts("draft", best(1)[0].id);
        std::printf("%s\n", off ? "the forced ids left the greedy path" : "every forced id is its step's greedy token");
        return off ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "llmx-decode-probe: %s\n", e.what());
        return 2;
    }
}
