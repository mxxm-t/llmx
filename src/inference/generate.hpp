#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
#include <functional>

#include "model/runtime.hpp"
#include "tokenizer/tokenizer.hpp"
#include "inference/sampler.hpp"
#include "inference/spec.hpp"

// Generation driven over the model and tokenizer, one sampled token a step, or with drafts several a verify (docs/SPECULATIVE.md, section 3).

namespace infer {

// Generate tokens from `logits`, stopping at eos unless gp.ignore_eos masks it, and return the generated ids without the eos; text callbacks run synchronously and may split a UTF-8 character between chunks.
// Every generated token is fed but an eos and one completing the stop text, so the history is the same however they were generated; with `drafting`, rounds retract the rows that missed, so tokens, draws and history are those without drafts.
inline std::vector<uint32_t> generate(infer::Model& model, bpe::Tokenizer& tok,
                                      const infer::GenParams& gp, infer::RNG& rng,
                                      std::vector<float> logits,
                                      const std::function<void(const std::string&)>& emit = {},
                                      spec::Drafting* drafting = nullptr) {
    std::vector<uint32_t> gen;
    std::string decoded;
    if (gp.max_tokens <= 0) return gen;
    // How a pick ends the reply: not at all, unfed (an eos, or the token completing the stop text) or fed (the last one the limit allows).
    enum class End { none, unfed, fed } end = End::none;
    auto take = [&](uint32_t id) {
        if (tok.is_eos(id)) { end = End::unfed; return false; }
        gen.push_back(id);
        const std::string text = tok.decode({ id });
        if (emit) emit(text);
        decoded += text;
        if (!gp.stop.empty() && decoded.find(gp.stop) != std::string::npos) { end = End::unfed; return false; }
        if (gen.size() >= (size_t)gp.max_tokens) { end = End::fed; return false; }
        return true;
    };
    const size_t n_vocab = logits.size();
    const float* row = logits.data();   // the prompt's logits, then each step's, read in place
    uint32_t y = infer::sample(row, n_vocab, gp, tok.eos_id, gen, rng);
    bool going = take(y);
    if (end == End::fed) model.step((int)y);
    std::vector<uint32_t> drafts, rest, feed, history;
    // A draft longer than a pass takes is verified in passes of the model's mark rows, each pass taking the rest only where every draft before it was kept, so its last pick is the rest's first draft.
    // A proposer on the model's devices drafts no more than one pass takes, its chain's rows being the mark's; the passes of one draft count as one verify in its record.
    const size_t pass_drafts = (model.mark_rows() ? model.mark_rows() : spec::kVerifyRows) - 1;
    size_t chain_kept = 0, chain_fed = 0;
    const auto chain_end = [&] {
        if (chain_fed) drafting->record.verified(chain_kept, chain_fed);
        chain_kept = chain_fed = 0;
    };
    static const spec::Acceptance fresh;
    const bool argmax = infer::plain_argmax(gp);
    // Plain argmax decode runs a pass ahead where the model feeds, with a drafter only through rounds known to be plain (DraftPolicy::plain_next); under ignore_eos the device passes over the end token.
    const bool chain = argmax && model.feeds();
    bool chained = false;   // a pass is ahead, so this round is plain
    const uint32_t skip = gp.ignore_eos && tok.eos_id >= 0 ? uint32_t(tok.eos_id) : UINT32_MAX;
    double ready_ms = drafting ? drafting->policy.now_ms() : 0.0;   // when the last step_ahead gave its id
    const auto plain_next = [&](bool completing_plain = false) {
        if (!drafting) return true;
        return drafting->policy.plain_next(drafting->record, drafting->proposer->after_lookup(), completing_plain);
    };
    while (going) {
        // y is the last pick, not yet fed.
        size_t k = 0;
        bool on_device = false;   // the verify takes the proposer's drafts on the device (Model::draft_verify)
        bool priced = false;      // the round is a verify of one source's drafts, which its time prices
        double round_start_ms = drafting ? drafting->policy.now_ms() : 0.0;
        if (drafting) {
            // One request alone: its verify is the pass, so every column its kernels hold is its own.
            const size_t left = (size_t)gp.max_tokens - gen.size(), room = model.positions() - std::min(model.positions(), (size_t)model.n_tokens());
            spec::Record& record = drafting->record;
            if (!rest.empty()) {
                drafts.swap(rest);
                rest.clear();
                k = spec::draft_length(drafts.size(), left, room, drafts.size(), SIZE_MAX, fresh);
            } else if (!chained) {
                record.drafted = spec::Source::proposer;
                const bool first = drafting->proposer->after_lookup();
                if (first || (!record.proposer.resting() && !drafting->proposer->feeds_verify())) {
                    history = drafting->history;
                    history.insert(history.end(), gen.begin(), gen.end());
                }
                // The history's own convincing continuation is the draft where it has one and pays, and the proposer is not run that round.
                if (first && !drafting->policy.plain_due()) {
                    k = spec::lookup_first(record, drafting->draft_max, left, room, drafting->draft_max, history, drafts, drafting->images);
                    if (k) k = drafting->policy.plan_one(record, k, false);
                    if (!k) record.drafted = spec::Source::proposer, drafts.clear();
                    priced = k > 0;
                }
                if (!k && !drafting->policy.plain_due()) {
                    k = spec::draft_length(drafting->draft_max, left, room, drafting->proposer->on_device() ? pass_drafts : drafting->draft_max,
                                           drafting->proposer->block(), record.proposer);
                    k = drafting->proposer->fit(drafting->policy.plan_one(record, k, true), room);
                    priced = k > 0;
                    on_device = k && drafting->proposer->feeds_verify();
                    if (k && !on_device) {
                        const double chain_start = drafting->policy.now_ms();
                        drafting->proposer->draft(nullptr, history, k, drafts, drafting->images);
                        const double chain_ms = drafting->policy.now_ms() - chain_start;
                        if (k <= pass_drafts) drafting->policy.observe(0, k, 1, chain_ms);
                    }
                }
                // A draft past the vocabulary, and those after it, are not fed: the verify needs nothing a decode does not.
                const auto past = std::find_if(drafts.begin(), drafts.end(), [&](uint32_t id) { return id >= n_vocab; });
                drafts.erase(past, drafts.end());
            }
            if (!on_device) k = std::min(k, drafts.size());
            if (!on_device && k > pass_drafts) rest.assign(drafts.begin() + (std::ptrdiff_t)pass_drafts, drafts.begin() + (std::ptrdiff_t)k);
            k = std::min(k, pass_drafts);
            priced = priced && k && rest.empty();
            if (!on_device) round_start_ms = drafting->policy.now_ms();
        }
        const size_t start = (size_t)model.n_tokens();
        // On the device the verify is queued behind the chain before the host reads the drafts, of which it keeps those inside the vocabulary.
        if (!k || !(on_device ? model.draft_verify(y, k, drafts, argmax) : model.mark())) {
            if (drafting) {
                chain_end();
                rest.clear();
                drafting->record.stepped();
            }
            const bool timed = drafting && !k && (chained || !chain);
            if (chain && (chained || plain_next())) {
                // The pass after y's id is recorded before that id comes back, so the devices run on while the host takes it (Model::step_ahead), unless the next round may draft.
                const float* back = nullptr;
                const uint32_t id = model.step_ahead(y, skip, &back, plain_next(timed));
                const double now_ms = drafting ? drafting->policy.now_ms() : 0.0;
                const double was_ms = std::exchange(ready_ms, now_ms);
                if (timed) drafting->policy.observe(1, 0, 0, now_ms - was_ms, true);
                chained = model.has_ahead();
                y = back ? infer::sample(back, n_vocab, gp, tok.eos_id, gen, rng) : id;
                try {
                    going = take(y);
                } catch (...) {
                    model.end_ahead(false);
                    throw;
                }
                if (!going && !model.end_ahead(end == End::fed) && end == End::fed) model.step((int)y);
                continue;
            }
            const double step_start = drafting ? drafting->policy.now_ms() : 0.0;
            row = model.step((int)y);   // predict the token after y
            y = infer::sample(row, n_vocab, gp, tok.eos_id, gen, rng);
            going = take(y);
            if (timed) drafting->policy.observe(1, 0, 0, drafting->policy.now_ms() - step_start, true);
            if (end == End::fed) model.step((int)y);
            continue;
        }
        if (on_device) {
            ++drafting->device_fed;
            k = std::min(k, drafts.size());
        } else {
            feed.assign(1, y);
            feed.insert(feed.end(), drafts.begin(), drafts.begin() + (std::ptrdiff_t)k);
            // Plain argmax draws read the rows' ids, which the output device takes where it can, and only a row whose ids say nothing.
            model.step(feed.data(), feed.size(), argmax);
        }
        const Accepted a = infer::accept_ids([&](size_t i) { return model.argmax_id(i); }, [&](size_t i) { return model.logits(i); }, n_vocab, drafts.data(), k, gp,
                                             tok.eos_id, gen, rng, [&](uint32_t id) { return going = take(id); });
        // y and the drafts its picks equalled were fed, and a last pick the reply ends on fed where the verify fed it as its draft.
        const bool last_fed = end == End::fed && a.rows <= k && a.last == drafts[a.rows - 1];
        model.retract(start + a.rows + (last_fed ? 1 : 0));
        chain_kept += a.rows - 1;
        chain_fed += k;
        y = a.last;
        // Every draft kept and the pick the rest's first: the next pass verifies the rest after it.
        if (going && a.rows == k + 1 && !rest.empty() && rest.front() == y) {
            rest.erase(rest.begin());
            ++chain_kept, ++chain_fed;
        } else {
            rest.clear();
        }
        if (rest.empty()) chain_end();
        drafting->policy.stepped(a.rows);
        if (priced) {
            const double elapsed = drafting->policy.now_ms() - round_start_ms;
            if (on_device) drafting->policy.observe(1 + k, k, 1, elapsed);
            else drafting->policy.observe(1 + k, 0, 0, elapsed);
        }
        if (end == End::fed && !last_fed) model.step((int)y);
    }
    return gen;
}

} // namespace infer
