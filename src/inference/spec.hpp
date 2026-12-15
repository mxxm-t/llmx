#pragma once
#include <algorithm>
#include <chrono>
#include <functional>
#include <iterator>
#include <limits>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "model/runtime.hpp"
#include "inference/sampler.hpp"

// Speculative decoding (docs/SPECULATIVE.md, section 3): proposers that draft the next tokens, the length of a draft, and the acceptance of a verify's rows, which keeps every token, draw and end what the run without drafts gives.

namespace infer {

// What `accept` ends with: the rows it sampled, at least one, and the last pick.
struct Accepted {
    size_t rows;
    uint32_t last;
};

// accept (below) where row i's argmax may be known without its row, as `id(i)` gives it after an argmax pass (Model::argmax_id) for draws that are plain argmax (plain_argmax).
// An id that is not the pick (argmax_drawn), a row whose largest logit is not finite or the end token the draw masks, is drawn from its row `row(i)` instead, so every pick is accept's.
template <class Id, class Row, class Pick>
Accepted accept_ids(Id&& id, Row&& row, size_t n_vocab, const uint32_t* drafts, size_t k, const Sampling& s, int32_t end, const std::vector<uint32_t>& gen,
                    RNG& rng, Pick&& pick) {
    for (size_t i = 0;; ++i) {
        uint32_t y = id(i);
        if (!argmax_drawn(y, n_vocab, s, end)) y = sample(row(i), n_vocab, s, end, gen, rng);
        if (!pick(y) || i == k || y != drafts[i]) return Accepted{i + 1, y};
    }
}

// The rows of a verify of the drafts `drafts[0..k)`, row i the logits after the last pick and the first i drafts, sampled in order exactly as the run without drafts samples: one call of `sample` a row with the request's own settings.
// `pick` takes each token as that run does and says whether the request goes on, and sampling stops at the first pick that ends the request or differs from its draft, or after row k.
template <class Pick>
Accepted accept(const float* rows, size_t n_vocab, const uint32_t* drafts, size_t k, const Sampling& s, int32_t end, const std::vector<uint32_t>& gen,
                RNG& rng, Pick&& pick) {
    return accept_ids([](size_t) { return std::numeric_limits<uint32_t>::max(); }, [&](size_t i) { return rows + i * n_vocab; }, n_vocab, drafts, k, s, end, gen, rng, pick);
}

namespace spec {

// The most drafts one draft holds; a longer draft than a pass takes is verified in passes, each taking the rest only where every draft before it was kept (generate).
inline constexpr int kMaxDrafts = 1023;
// The most rows one verify pass feeds, its last pick and 63 drafts: the rows a mark saves and the logits rows the pass holds, which the fit counts (docs/SPECULATIVE.md, section 3).
using infer::kVerifyRows;
// The rows a mark saves for verifies of up to `draft_max` drafts.
inline size_t verify_rows(size_t draft_max) { return std::min(draft_max, kVerifyRows - 1) + 1; }

// The rows of a history's images, [first, end) each in order, as its sequence's runs give them (Model::image_rows).
using ImageRows = std::vector<std::pair<size_t, size_t>>;

// A drafter of the next tokens of a history: it proposes, the verify decides, so a wrong proposal costs time and never output.
// A proposer drafts deterministically and never touches a request's generator.

class Proposer {
public:
    virtual ~Proposer() = default;
    // Up to `k` tokens likely to follow `history`, in `out`; fewer, or none, where it has nothing to propose.
    // `seq` is the history's sequence in the model, or null for the model's own, as `generate` runs it; `images` are the history's image rows, which are not tokens to draft from.
    virtual void draft(Sequence* seq, const std::vector<uint32_t>& history, size_t k, std::vector<uint32_t>& out, const ImageRows& images = {}) = 0;

    // One history's draft among several: its sequence in the model, its history and its image rows, the most drafts it takes and its drafts.
    struct Ask {
        Sequence* seq = nullptr;
        std::vector<uint32_t> history;
        ImageRows images;
        size_t k = 0;
        std::vector<uint32_t> out;
    };
    // Each of `n` asks' drafts, each what draft gives it alone; a proposer that drafts several histories at once does so here.
    virtual void draft_all(Ask* asks, size_t n) {
        for (size_t i = 0; i < n; ++i) draft(asks[i].seq, asks[i].history, asks[i].k, asks[i].out, asks[i].images);
    }
    // Whether a history's own convincing continuation is drafted in this proposer's place where it has one (lookup_first), as the commands ask of a proposer that runs a model.
    virtual bool after_lookup() const { return false; }
    // Whether its drafts run on the model's devices, as they may unless it says not: on the head stage's alone, which a server records on that stage's thread, or on others too, for which it holds every stage.
    virtual bool on_device() const { return true; }
    // The most drafts one chain gives, as the drafter defines it, beside the pass's bound on a chain's rows.
    virtual size_t block() const { return SIZE_MAX; }
    // The most drafts up to k whose chain fits in `left` positions after the history; a proposer whose chain writes no rows of the model's takes k.
    virtual size_t fit(size_t k, size_t) const { return k; }
    virtual bool on_head() const { return false; }
    // Whether generate's verify may take this proposer's drafts of the model's own sequence on the device (Model::draft_verify) in place of draft.
    virtual bool feeds_verify() const { return false; }
    // For a proposer on the head's devices, the asks' chain begun for a caller that records it on the head stage's thread behind the work queued there and ends it (Model::Chain); null where no ask drafts.
    virtual std::unique_ptr<Model::Chain> begin_all(Ask*, size_t) { throw std::logic_error("inference: a proposer without a chain on the head's devices"); }
};

// Whether row `at` of a history is an image's.
inline bool image_row(const ImageRows& images, size_t at) {
    for (const auto& [first, end] : images)
        if (first <= at && at < end) return true;
    return false;
}
// Whether rows [from, to) hold no image row.
inline bool text_rows(const ImageRows& images, size_t from, size_t to) {
    for (const auto& [first, end] : images)
        if (first < to && from < end) return false;
    return true;
}

// Prompt lookup: the tokens that followed the latest earlier occurrence of the history's last three tokens, else two, else one.
// An image's rows are no tokens (docs/VISION.md, section 5): no occurrence or tail holds one, and a draft stops where one begins.
class Lookup final : public Proposer {
public:
    void draft(Sequence*, const std::vector<uint32_t>& h, size_t k, std::vector<uint32_t>& out, const ImageRows& images = {}) override {
        out.clear();
        const size_t size = h.size();
        for (size_t n = std::min<size_t>(3, size); n >= 1 && k; --n) {
            const auto tail = h.end() - (std::ptrdiff_t)n;
            if (!text_rows(images, size - n, size)) continue;
            // An occurrence that ends before the history's last token, so a token follows it.
            for (size_t i = size - n; i-- > 0;) {
                if (!std::equal(h.begin() + (std::ptrdiff_t)i, h.begin() + (std::ptrdiff_t)(i + n), tail) || !text_rows(images, i, i + n)) continue;
                for (size_t j = i + n; j < size && out.size() < k && !image_row(images, j); ++j) out.push_back(h[j]);
                return;
            }
        }
    }

    // The match that stands in for a model's draft, in tokens; docs/SPECULATIVE.md, section 8, has the measurement it comes from.
    static constexpr size_t kConvincing = 8;
    // The longest match a draft's acceptance is told apart by (match_bucket).
    static constexpr size_t kLongestMatch = 128;
    // A match long enough that the search for a longer one stops: a copy is being followed.
    static constexpr size_t kFarEnough = 32;
    // Up to `k` tokens in `out` after the earlier occurrence of the last kConvincing tokens whose match runs back furthest, the latest of equal ones, the search stopping at the first that reaches kFarEnough.
    // Returns that match's length, at most kLongestMatch, or 0 for none; an occurrence overlapping the history's end goes on into its own draft.
    static size_t convincing(const std::vector<uint32_t>& h, size_t k, std::vector<uint32_t>& out, const ImageRows& images = {}) {
        out.clear();
        const size_t size = h.size(), n = kConvincing;
        if (size <= n || !k || !text_rows(images, size - n, size)) return 0;
        const uint32_t last = h[size - 1];
        // In a long file a later repeat of the last kConvincing tokens often continues elsewhere than the passage being copied; kFarEnough bounds this search.
        size_t best = SIZE_MAX, best_run = 0;
        for (size_t i = size - n; i-- > 0 && best_run < kFarEnough;) {
            if (h[i + n - 1] != last || !std::equal(h.begin() + (std::ptrdiff_t)i, h.begin() + (std::ptrdiff_t)(i + n - 1), h.end() - (std::ptrdiff_t)n) ||
                !text_rows(images, i, i + n))
                continue;
            size_t run = n;
            while (run < kLongestMatch && i + n > run && h[i + n - 1 - run] == h[size - 1 - run] && !image_row(images, i + n - 1 - run)) ++run;
            if (run > best_run) best = i, best_run = run;
        }
        if (best == SIZE_MAX) return 0;
        for (size_t j = best + n; out.size() < k && !image_row(images, j); ++j) out.push_back(j < size ? h[j] : out[j - size]);
        return best_run;
    }
    bool on_device() const override { return false; }
};

// The embedded drafter a model was loaded with (docs/SPECULATIVE.md, section 7): its chain of drafts after the history's last pick, which the model drafts from the row its history carries.
class Embedded final : public Proposer {
public:
    explicit Embedded(Model& model, bool after_lookup = false) : model_(model), after_lookup_(after_lookup) {}
    void draft(Sequence* seq, const std::vector<uint32_t>& h, size_t k, std::vector<uint32_t>& out, const ImageRows& = {}) override {
        out.clear();
        if (h.empty()) return;
        if (seq) model_.draft(*seq, h.back(), k, out);
        else model_.draft(h.back(), k, out);
    }
    // Every ask's chain in one batch of the model's (Model::draft), so the drafter's weights and the head are read once a step for all of them; each ask names its sequence.
    void draft_all(Ask* asks, size_t n) override {
        batch(asks, n);
        model_.draft(batch_.data(), batch_.size());
    }
    std::unique_ptr<Model::Chain> begin_all(Ask* asks, size_t n) override {
        batch(asks, n);
        return model_.draft_begin(batch_.data(), batch_.size(), true);
    }
    bool after_lookup() const override { return after_lookup_; }
    bool on_device() const override { return true; }
    bool on_head() const override { return true; }
    bool feeds_verify() const override { return model_.feeds_drafts(); }
    size_t block() const override { return model_.draft_block(); }
    size_t fit(size_t k, size_t left) const override { return model_.draft_fit(k, left); }

private:
    void batch(Ask* asks, size_t n) {
        batch_.clear();
        for (size_t i = 0; i < n; ++i) {
            asks[i].out.clear();
            if (!asks[i].history.empty()) batch_.push_back({asks[i].seq, asks[i].history.back(), asks[i].k, &asks[i].out});
        }
    }

    Model& model_;
    const bool after_lookup_;
    std::vector<Model::DraftAsk> batch_;
};

// A draft model (docs/SPECULATIVE.md, step 6): a model of its own sharing the target's tokenizer, drafting greedily, ties to the lowest id and never the end token `end`, on its own history, which follows the one it is given.
// A draft takes that history back to what it shares with the given one, feeds the rest in one pass (keeping the state there on a model that keeps one), then drafts a token a step.
class DraftModel final : public Proposer {
public:
    DraftModel(Model& model, int32_t end, bool after_lookup) : model_(model), after_lookup_(after_lookup), end_(end >= 0 ? (size_t)end : SIZE_MAX) {}
    void draft(Sequence* seq, const std::vector<uint32_t>& h, size_t k, std::vector<uint32_t>& out, const ImageRows& = {}) override {
        out.clear();
        if (seq) throw std::logic_error("inference: a draft model drafts for one history, not a sequence of another model");
        if (h.empty() || !k) return;
        size_t shared = 0;
        while (shared < fed_.size() && shared < h.size() && fed_[shared] == h[shared]) ++shared;
        // The last token is fed again where the history holds no more, since its logits are what the first draft is drawn from.
        shared = std::min(shared, h.size() - 1);
        if (shared < fed_.size()) fed_.resize(model_.retract(shared));
        if (h.size() + k > model_.positions()) return;
        const std::vector<uint32_t> rest(h.begin() + (std::ptrdiff_t)fed_.size(), h.end());
        // What a verify kept and its pick, at most a verify's rows, go in as generated tokens through the decode kernels; a longer rest, a new prompt, goes through the prompt path.
        const size_t n_vocab = model_.n_vocab();
        std::vector<float> prompt;
        const float* logits = nullptr;
        if (rest.size() <= kVerifyRows) {
            logits = model_.step(rest.data(), rest.size()) + (rest.size() - 1) * n_vocab;
        } else {
            prompt = model_.prefill(rest);
            logits = prompt.data();
        }
        fed_ = h;
        if (model_.keeps_state()) model_.keep();
        for (;;) {
            const uint32_t d = (uint32_t)infer::detail::argmax(logits, n_vocab, end_);
            out.push_back(d);
            if (out.size() == k) return;
            logits = model_.step((int)d);
            fed_.push_back(d);
        }
    }
    bool after_lookup() const override { return after_lookup_; }
    bool on_device() const override { return true; }

private:
    Model& model_;
    const bool after_lookup_;
    const size_t end_;            // the end token its picks pass over, SIZE_MAX for none
    std::vector<uint32_t> fed_;   // the tokens the model's history holds
};

// What each verify a request's acceptance counts, and each pass or chain step the pass cost measures, weighs of the next, so about the last hundred count and a figure set by a few early ones gives way to later ones.
inline constexpr double kForget = 0.99;
// The most of one measured pass a price takes, as a multiple of what it predicts (PassTimes::pass, server::PriceTable::observe).
inline constexpr double kOutlier = 2.0;

// A request's acceptance figure (docs/SPECULATIVE.md, section 3): a running average of the drafts its verifies kept, each moving it an eighth of the way to what that one kept.
// Below kBreakEven the request drafts nothing for its next 16 tokens, and it counts by draft position the drafts its verifies fed and kept.
class Acceptance {
public:
    // A verify that fed `fed` drafts and kept the first `kept` of them; one that measures a narrower width (measuring) leaves the figures as they are.
    void verified(size_t kept, size_t fed) {
        if (std::exchange(measuring_, false)) return;
        average_ += ((double)kept - average_) / kWeight;
        if (average_ < kBreakEven) rest_ = kRest;
        probes_ -= std::min<size_t>(probes_, 1);
        if (drafted_.size() < fed) drafted_.resize(fed), kept_.resize(fed), reached_.resize(fed), kept_w_.resize(fed), reached_w_.resize(fed);
        for (size_t i = 0; i < kept_w_.size(); ++i) kept_w_[i] *= kForget, reached_w_[i] *= kForget;
        for (size_t i = 0; i < fed; ++i) {
            ++drafted_[i];
            kept_[i] += i < kept;
            reached_[i] += i <= kept;
            kept_w_[i] += i < kept;
            reached_w_[i] += i <= kept;
        }
    }
    // `n` tokens generated without this acceptance's drafts.
    void stepped(size_t n = 1) { rest_ -= std::min(rest_, n); }
    // Drafts that would not pay for their round's cost (DraftPolicy::plan): a rest of the span, which doubles to kSpanMost, then kProbes verifies at the reach, the figures they read weighing at most kProbeWeight verifies so a probe moves them.
    void unpaid() {
        rest_ = std::max(rest_, span_);
        span_ = std::min(2 * span_, kSpanMost);
        probes_ = kProbes;
        after_rest_ = true;
        // Clear the decayed counts so post-rest probes judge the new text on its own verifies rather than carrying pre-rest failures.
        std::fill(kept_w_.begin(), kept_w_.end(), 0.0);
        std::fill(reached_w_.begin(), reached_w_.end(), 0.0);
    }
    // Drafts that pay by their measured cost: the next rest is the shortest span.
    void paid() { span_ = kSpan, paid_ = true, after_rest_ = false; }
    // Whether the next verify only measures a narrower width for DraftPolicy, which keeps its drafts out of these figures.
    void measuring(bool on) { measuring_ = on; }
    bool has_paid() const { return paid_; }
    bool after_rest() const { return after_rest_; }
    // Whether verifies after a rest still probe at the reach, which the cost rule does not decide.
    bool probing() const { return probes_ > 0; }
    bool resting(size_t after = 0) const { return rest_ > after; }
    const std::vector<size_t>& drafted() const { return drafted_; }
    const std::vector<size_t>& kept() const { return kept_; }
    const std::vector<size_t>& reached() const { return reached_; }
    // The chance a verify keeps its drafts up to position i: the product of each position's chance over the verifies that reached it (docs/SPECULATIVE.md, section 3).
    // Each is weighed with kPrior verifies at `prior`'s, that at the last reached position's (one half for the first draft), and each verify weighs kForget of the next.
    double keeps(size_t i, const Acceptance& prior) const {
        double chance = 1.0, before = 1.0;
        for (size_t j = 0; j <= i; ++j) {
            const double p = (prior.kept_at(j) + kPrior * (j ? before : 0.5)) / (prior.reached_at(j) + kPrior);
            const double c = (kept_at(j) + kPrior * p) / (reached_at(j) + kPrior);
            chance *= c;
            if (prior.reached_at(j) + reached_at(j) > 0) before = c;
        }
        return chance;
    }
    // Single-request chance of keeping draft i with Laplace smoothing (kSinglePrior = 1.0): avoids pooling a standalone request toward 0.50 with kPrior = 4.0 phantom verifies.
    double keeps(size_t i) const {
        double chance = 1.0, before = 0.5;
        for (size_t j = 0; j <= i; ++j) {
            const double r = reached_at(j);
            const double c = (kept_at(j) + kSinglePrior * before) / (r + kSinglePrior);
            chance *= c;
            if (r > 0) before = c;
        }
        return chance;
    }

private:
    static constexpr double kBreakEven = 0.5, kWeight = 8.0, kPrior = 4.0, kSinglePrior = 1.0;
    static constexpr size_t kRest = 16, kSpan = 16, kSpanMost = 512, kProbes = 2;
    double kept_at(size_t i) const { return i < kept_w_.size() ? kept_w_[i] : 0.0; }
    double reached_at(size_t i) const { return i < reached_w_.size() ? reached_w_[i] : 0.0; }
    double average_ = 2.0;
    size_t rest_ = 0, span_ = kSpan, probes_ = 0;
    bool paid_ = false, measuring_ = false, after_rest_ = false;
    std::vector<size_t> drafted_, kept_, reached_;   // by position, the drafts fed, those kept and those fed after every draft before them was kept
    std::vector<double> kept_w_, reached_w_;          // the kept and reached the chances read, each verify weighing kForget of the next
};

// Where a draft comes from: the request's own history ahead of a model proposer (lookup_first), or its proposer.
enum class Source : uint8_t { lookup, proposer };

// The ranges of a history draft's match length at its start that keep their acceptance apart: 8 to 15, 16 to 31, 32 to 127, and 128 or more tokens.
// A long match is a verbatim copy and a short one often a coincidence, so they are priced apart (docs/SPECULATIVE.md, section 8, has the profiles).
inline constexpr size_t kMatchBuckets = 4;
inline size_t match_bucket(size_t match) { return match >= 128 ? 3 : match >= 32 ? 2 : match >= 16 ? 1 : 0; }

// A request's drafting record: an acceptance for the proposer and one for each match bucket of the history's own drafts, so none's misses rest another, and the source and bucket of the draft its verify in flight feeds.
struct Record {
    Acceptance lookup[kMatchBuckets], proposer;
    Source drafted = Source::proposer;
    size_t bucket = 0;
    // The acceptance of source `s`, a history draft's in match bucket `b`.
    Acceptance& at(Source s, size_t b) { return s == Source::lookup ? lookup[b] : proposer; }
    const Acceptance& at(Source s, size_t b) const { return s == Source::lookup ? lookup[b] : proposer; }
    // The acceptance of the draft in flight.
    Acceptance& drafting() { return at(drafted, bucket); }
    // Whether every match bucket of the history's own drafts rests, so no walk of the history can give a draft.
    bool lookup_resting(size_t after = 0) const { return std::all_of(std::begin(lookup), std::end(lookup), [after](const Acceptance& a) { return a.resting(after); }); }
    // A verify that fed `fed` drafts of the draft in flight and kept the first `kept`, the tokens it generated counted against every other acceptance's rest.
    void verified(size_t kept, size_t fed) {
        Acceptance& d = drafting();
        d.verified(kept, fed);
        for (Acceptance* a : all())
            if (a != &d) a->stepped(kept + 1);
    }
    // A token generated without drafts.
    void stepped() {
        for (Acceptance* a : all()) a->stepped();
    }
    // History bucket b about to price a draft: with no verify of its own yet it starts from the next shorter bucket that has one, not resting, so a longer match is not priced as a fresh record.
    void seed(size_t b) {
        if (!lookup[b].drafted().empty()) return;
        for (size_t s = b; s-- > 0;)
            if (!lookup[s].drafted().empty()) {
                lookup[b] = lookup[s];
                lookup[b].stepped(std::numeric_limits<size_t>::max());
                return;
            }
    }
    // The drafts fed and kept by position over source `s`, its buckets summed.
    void tally(Source s, std::vector<size_t>& drafted_at, std::vector<size_t>& kept_at) const {
        drafted_at.clear();
        kept_at.clear();
        for (size_t b = 0; b < (s == Source::lookup ? kMatchBuckets : 1); ++b) {
            const Acceptance& a = at(s, b);
            if (drafted_at.size() < a.drafted().size()) drafted_at.resize(a.drafted().size()), kept_at.resize(a.drafted().size());
            for (size_t i = 0; i < a.drafted().size(); ++i) drafted_at[i] += a.drafted()[i], kept_at[i] += a.kept()[i];
        }
    }

private:
    std::array<Acceptance*, kMatchBuckets + 1> all() { return {&lookup[0], &lookup[1], &lookup[2], &lookup[3], &proposer}; }
};

// How many drafts a request verifies next, the one rule for every caller: at most `draft_max`, one fewer than the tokens it may still generate and than the positions its context has left, and none while it rests (Acceptance).
// It is also at most `columns`, the rows the pass's decode kernels read each weight once for, and `block`, the most drafts one chain of its source gives (docs/src/inference-spec.md).
inline size_t draft_length(size_t draft_max, size_t tokens_left, size_t context_left, size_t columns, size_t block, const Acceptance& acceptance) {
    if (acceptance.resting() || !tokens_left || !context_left) return 0;
    return std::min({draft_max, tokens_left - 1, context_left - 1, columns, block});
}

// A request's draft ahead of its proposer (docs/SPECULATIVE.md, section 8): the convincing continuation of its own `history` (Lookup::convincing), up to the drafts draft_length allows the acceptance of its match's bucket, in `out`.
// It sets the record's source and bucket and returns the drafts; with none the source is the proposer's, which the caller asks under that source's acceptance.
inline size_t lookup_first(Record& r, size_t draft_max, size_t tokens_left, size_t context_left, size_t columns, const std::vector<uint32_t>& history,
                           std::vector<uint32_t>& out, const ImageRows& images = {}) {
    out.clear();
    r.drafted = Source::proposer;
    if (r.lookup_resting()) return 0;
    static const Acceptance fresh;
    const size_t k = draft_length(draft_max, tokens_left, context_left, columns, SIZE_MAX, fresh);
    const size_t match = k ? Lookup::convincing(history, k, out, images) : 0;
    if (out.empty()) return 0;
    r.seed(match_bucket(match));
    if (r.lookup[match_bucket(match)].resting()) {
        out.clear();
        return 0;
    }
    r.drafted = Source::lookup;
    r.bucket = match_bucket(match);
    return out.size();
}

// A draft longer than a pass verifies, taken in passes of `pass` drafts (docs/src/inference-spec.md): the next pass takes the rest only where the one before kept every draft and its last pick is the rest's first.
// The passes of one draft count as one verify in its record, which takes it once the draft ends.
class LongDraft {
public:
    // The drafts and kept of one draft's passes once it has ended, none fed while it goes on.
    struct Ended {
        size_t kept = 0, fed = 0;
    };
    bool pending() const { return !rest_.empty(); }
    // The rest into `drafts`, which the next pass verifies.
    void resume(std::vector<uint32_t>& drafts) {
        drafts.swap(rest_);
        rest_.clear();
    }
    // The drafts this pass takes of the first `k` of `drafts`, at most `pass`, the others held as the rest.
    size_t split(const std::vector<uint32_t>& drafts, size_t k, size_t pass) {
        if (k > pass) rest_.assign(drafts.begin() + (std::ptrdiff_t)pass, drafts.begin() + (std::ptrdiff_t)k);
        return std::min(k, pass);
    }
    // A pass that fed `k` drafts and gave `rows` picks, `y` the last, with the reply `going` on after it: the rest goes on where it may, and the draft ends otherwise.
    Ended verified(Record& r, size_t rows, size_t k, uint32_t y, bool going) {
        kept_ += rows - 1;
        fed_ += k;
        if (going && rows == k + 1 && !rest_.empty() && rest_.front() == y) {
            rest_.erase(rest_.begin());
            ++kept_, ++fed_;
        } else {
            rest_.clear();
        }
        return rest_.empty() ? end(r) : Ended{};
    }
    // The draft ended, its rest dropped, and its passes recorded as one verify.
    Ended end(Record& r) {
        const Ended e{kept_, fed_};
        if (fed_) r.verified(kept_, fed_);
        kept_ = fed_ = 0;
        rest_.clear();
        return e;
    }

private:
    std::vector<uint32_t> rest_;
    size_t kept_ = 0, fed_ = 0;
};

// What a pass of generated rows costs, `base_ms` and `row_ms` a row, and a step of the drafter's chains, which run before the pass, `step_ms` and `step_row_ms` a chain.
// The pass's part is unknown until passes of different rows have been measured (PassTimes), `seen_rows` being their rows, and `rows_ms[r]` is r rows' price from the server's price table in server time, 0 where it has none (pass_ms).
struct PassCost {
    double base_ms = 0, row_ms = 0, step_ms = 0, step_row_ms = 0, seen_rows = 0;
    bool known = false;
    std::vector<double> rows_ms;
};

// A pass of `rows` generated rows: the price table's where it prices them, between two priced widths the line through them, past its last priced width or before its first that width's price on the line's slope, else the line.
// Continuing from the table rather than jumping to the line keeps a draft past the measured widths from looking free where the line sits below them.
inline double pass_ms(const PassCost& c, size_t rows) {
    if (rows < c.rows_ms.size() && c.rows_ms[rows] > 0) return c.rows_ms[rows];
    size_t first = c.rows_ms.size(), last = 0;
    for (size_t r = 0; r < c.rows_ms.size(); ++r)
        if (c.rows_ms[r] > 0) first = std::min(first, r), last = r;
    if (first == c.rows_ms.size()) return c.base_ms + c.row_ms * (double)rows;
    if (rows > last) return c.rows_ms[last] + c.row_ms * (double)(rows - last);
    if (rows < first) return std::max(0.0, c.rows_ms[first] - c.row_ms * (double)(first - rows));
    size_t lo = rows, hi = rows;
    while (!(c.rows_ms[lo] > 0)) --lo;
    while (!(c.rows_ms[hi] > 0)) ++hi;
    return c.rows_ms[lo] + (c.rows_ms[hi] - c.rows_ms[lo]) * (double)(rows - lo) / (double)(hi - lo);
}

// The pass cost measured as passes run: lines through passes' rows and chains' steps, and the server's time past the table's prices, each weighing kForget of the next.
// A line is known while its inputs spread by half a unit or more, an unknown chain line being its mean step.
class PassTimes {
public:
    // A width's first pass pays its one-time costs, such as kernel builds made on first use, and is not taken, and the next two are taken as the lesser, as a price table cell's are, so one stall does not price the width out.
    // Past those a pass past kOutlier times the line's prediction, a stall, is taken as that.
    void pass(size_t rows, double ms) {
        if (seen_.size() <= rows) seen_.resize(rows + 1, 0), held_.resize(rows + 1, 0.0);
        if (seen_[rows] < 2) {
            held_[rows] = ms;
            ++seen_[rows];
            return;
        }
        if (seen_[rows] == 2) ms = std::min(ms, held_[rows]), seen_[rows] = 3;
        double at0 = 0, slope = 0;
        if (passes_.fit(at0, slope)) ms = std::min(ms, kOutlier * (at0 + slope * (double)rows));
        passes_.add((double)rows, ms);
    }
    // A pass the price table priced at `stage_ms` took `ms` of the server's time, taken as at most kOutlier times what the reconciled passes predict.
    void reconcile(double stage_ms, double ms) {
        const double predicted = stages_.w >= 2 ? server_ms(stage_ms) : 0.0;
        if (predicted > 0) ms = std::min(ms, kOutlier * predicted);
        stages_.add(stage_ms, ms);
    }
    // The server time of a pass priced at `stage_ms`, 0 for an unpriced pass: that price and the reconciled passes' mean difference, the host's time past the stages.
    double server_ms(double stage_ms) const { return stage_ms > 0 ? stage_ms + stages_.mean() - stages_.mean_x() : 0.0; }
    void chain(size_t steps, size_t chains, double ms) {
        if (steps) chains_.add((double)chains, ms / (double)steps);
    }
    PassCost cost() const {
        PassCost c;
        if (!chains_.fit(c.step_ms, c.step_row_ms)) c.step_ms = chains_.mean();
        c.known = passes_.fit(c.base_ms, c.row_ms);
        if (!c.known) c.seen_rows = passes_.mean_x();
        return c;
    }

private:
    struct Line {
        double w = 0, x = 0, y = 0, xx = 0, xy = 0;
        void add(double a, double b) {
            w = w * kForget + 1;
            x = x * kForget + a;
            y = y * kForget + b;
            xx = xx * kForget + a * a;
            xy = xy * kForget + a * b;
        }
        double mean() const { return w ? y / w : 0.0; }
        double mean_x() const { return w ? x / w : 0.0; }
        // The line's value at 0 and its slope, neither below 0.
        bool fit(double& at0, double& slope) const {
            if (w < 2) return false;
            const double mx = x / w, my = y / w, var = xx / w - mx * mx;
            if (var < 0.25) return false;
            slope = std::max(0.0, (xy / w - mx * my) / var);
            at0 = std::max(0.0, my - slope * mx);
            return true;
        }
    };
    Line passes_, chains_, stages_;
    std::vector<uint8_t> seen_;   // by rows, the passes of them run, counted to 3
    std::vector<double> held_;    // by rows, the last pass of them not yet taken
};

// The drafts each of a pass's drafting requests verifies (docs/SPECULATIVE.md, section 3), from the pass cost `c`, the pass's `decoders` and each request's chance of keeping each draft its cap allows (`keeps[i]`), into `takes`.
// The depth taken gives the most tokens a millisecond within each cap, or each cap for an unknown cost (docs/src/inference-spec.md), and `chained` marks a chain's requests.
inline void draft_depths(const PassCost& c, size_t decoders, const std::vector<std::vector<double>>& keeps, std::vector<size_t>& takes,
                         const std::vector<uint8_t>* chained = nullptr) {
    takes.assign(keeps.size(), 0);
    size_t depth = 0, capped = decoders;
    for (const auto& k : keeps) depth = std::max(depth, k.size()), capped += k.size();
    if (!c.known && c.seen_rows > 0 && std::fabs(c.seen_rows - (double)capped) < 0.5) return;
    if (!c.known) {
        for (size_t i = 0; i < keeps.size(); ++i) takes[i] = keeps[i].size();
        return;
    }
    const double plain_ms = pass_ms(c, decoders), rate = (double)decoders / plain_ms;
    // A depth is weighed with the chain and without it, where only the requests that need no chain draft, so a dear chain does not take their drafts with it.
    const auto take = [&](size_t K, bool chain, std::vector<size_t>* out) {
        double tokens = (double)decoders;
        size_t rows = decoders, chains = 0, steps = 0;
        for (size_t i = 0; i < keeps.size(); ++i) {
            const bool chains_it = !chained || (*chained)[i];
            const size_t k = chains_it && !chain ? 0 : std::min(K, keeps[i].size());
            double kept = 0;
            for (size_t j = 0; j < k; ++j) kept += keeps[i][j];
            if (!k || kept < rate * (pass_ms(c, rows + k) - pass_ms(c, rows))) continue;
            tokens += kept;
            rows += k;
            if (chains_it) ++chains, steps = std::max(steps, k);
            if (out) (*out)[i] = k;
        }
        double ms = pass_ms(c, rows);
        if (chains) ms += (double)steps * (c.step_ms + c.step_row_ms * (double)chains);
        return tokens / ms;
    };
    double best = rate;
    size_t best_depth = 0;
    bool best_chain = true;
    for (size_t K = 1; K <= depth; ++K)
        for (bool chain : {true, false}) {
            const double r = take(K, chain, nullptr);
            if (r > best) best = r, best_depth = K, best_chain = chain;
        }
    if (best_depth) take(best_depth, best_chain, &takes);
}

// One owner of draft depth, rest/backoff, plain re-measurement and round pricing for both generate and the server (docs/SPECULATIVE.md, section 3).
class DraftPolicy {
public:
    using Clock = std::function<double()>;

    static constexpr size_t kPlainWarmup = 4, kPlainAged = 256, kPriced = 2, kLearn = 7, kExplore = 2;

    struct Ask {
        Record* record = nullptr;
        const Acceptance* prior = nullptr;   // server-wide tally for this ask's source and bucket, or null for one request alone
        size_t cap = 0;                      // drafts allowed before cost pricing (draft_length / proposer->fit)
        bool chained = true;                 // true for a proposer chain, false for a history lookup
        bool step_chained = false;           // true when chain cost scales with depth (autoregressive MTP), false for block drafters
    };

    explicit DraftPolicy(bool priced = true, Clock clock = {})
        : priced_(priced), plain_due_(priced ? kPlainWarmup : 0), clock_(std::move(clock)) {}

    double now_ms() const {
        if (clock_) return clock_();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    bool has_clock() const { return static_cast<bool>(clock_); }
    bool plain_due() const { return plain_due_ > 0; }

    // Whether the next round is known to be plain (plain warmup/refresh due past `pending_plain`, or every active source still resting past `pending_rest` in-flight steps).
    bool plain_next(const Record& record, bool after_lookup, size_t pending_plain = 0, size_t pending_rest = 0) const {
        if (plain_due_ > pending_plain) return true;
        if (after_lookup && !record.lookup_resting(pending_rest)) return false;
        return record.proposer.resting(pending_rest);
    }

    // Count generated tokens since the last plain measurement; past kPlainAged a plain step is due before drafting again.
    void stepped(size_t tokens = 1) {
        if (!priced_) return;
        since_plain_ += tokens;
        if (since_plain_ >= kPlainAged) plain_due_ = std::max<size_t>(plain_due_, 1);
    }

    // Record one observed pass (chains == 0), chain (rows == 0), or device-fed coupled round (rows > 0 && chains > 0).
    // The first observation of each width pays one-time costs and is skipped; later ones fall at once and rise 1/kMean toward slower rounds, clamped at kOutlier.
    void observe(size_t rows, size_t chain_steps, size_t chains, double ms, bool is_plain = false) {
        if (is_plain || (rows == 1 && chains == 0)) {
            plain_due_ -= std::min<size_t>(plain_due_, 1);
            since_plain_ = 0;
        }
        if (rows > 0 && chains == 0) {
            record_cell(pass_cells_, rows, ms);
            times_.pass(rows, ms);
        } else if (rows == 0 && chains > 0) {
            if (chain_steps > 0) {
                if (chains == 1) record_cell(chain_cells_, chain_steps, ms);
                if (chain_seen_++ > 0) times_.chain(chain_steps, chains, ms);
            }
        } else if (rows > 0 && chains > 0) {
            record_cell(coupled_cells_, rows, ms);
        }
    }

    void reconcile(double stage_ms, double server_ms) { times_.reconcile(stage_ms, server_ms); }

    // Choose draft counts for `asks` in a pass of `decoders` decoding requests, updating each ask's Acceptance (paid/unpaid/measuring).
    void plan(size_t decoders, const std::vector<Ask>& asks, std::vector<size_t>& takes, std::vector<std::vector<double>>& keeps,
              double stall = 0.0, const std::vector<double>* overlay_rows_ms = nullptr, bool force_plain = false) {
        takes.assign(asks.size(), 0);
        keeps.assign(asks.size(), {});
        for (const Ask& q : asks) q.record->drafting().measuring(false);
        if (asks.empty()) return;

        auto fill_keeps = [&](size_t i, size_t depth) {
            const Acceptance& a = asks[i].record->drafting();
            const bool use_prior = asks[i].prior != nullptr && !a.after_rest();
            keeps[i].resize(depth);
            for (size_t j = 0; j < depth; ++j) keeps[i][j] = use_prior ? a.keeps(j, *asks[i].prior) : a.keeps(j);
        };

        if (!priced_) {
            for (size_t i = 0; i < asks.size(); ++i) {
                takes[i] = asks[i].cap;
                fill_keeps(i, takes[i]);
            }
            return;
        }
        if (plain_due_ > 0 || force_plain) return;

        if (decoders == 1 && asks.size() == 1) {
            plan_single(asks[0], takes, keeps, stall, overlay_rows_ms, fill_keeps);
            return;
        }

        PassCost c = multi_cost(stall, overlay_rows_ms);
        if (!c.known) {
            for (size_t i = 0; i < asks.size(); ++i) {
                takes[i] = std::min(asks[i].cap, kLearn);
                fill_keeps(i, takes[i]);
            }
            return;
        }

        std::vector<uint8_t> ch(asks.size(), 0);
        for (size_t i = 0; i < asks.size(); ++i) {
            ch[i] = asks[i].chained ? 1 : 0;
            fill_keeps(i, asks[i].cap);
        }
        draft_depths(c, decoders, keeps, takes, &ch);
        for (size_t i = 0; i < asks.size(); ++i) {
            Acceptance& a = asks[i].record->drafting();
            if (a.probing()) {
                takes[i] = std::min(asks[i].cap, kLearn);
                continue;
            }
            const size_t paid_take = takes[i];
            if (a.drafted().empty() || a.drafted()[0] < kPriced) takes[i] = std::max(takes[i], std::min(asks[i].cap, kExplore));
            if (paid_take) a.paid();
            else if (!takes[i]) a.unpaid();
        }
    }

    // Single-request convenience entry calling the same plan() rule with decoders = 1, stall = 0 and no overlay.
    size_t plan_one(Record& record, size_t cap, bool chained, bool step_chained = false) {
        if (!cap) {
            record.drafting().measuring(false);
            return 0;
        }
        std::vector<Ask> asks{{&record, nullptr, cap, chained, step_chained}};
        std::vector<size_t> takes;
        std::vector<std::vector<double>> keeps;
        plan(1, asks, takes, keeps);
        return takes[0];
    }

private:
    static constexpr size_t kMean = 8;
    struct Cell {
        double ms = 0;
        size_t seen = 0;
    };

    static void record_cell(std::vector<Cell>& cells, size_t idx, double ms) {
        if (!(ms > 0.0)) return;
        if (cells.size() <= idx) cells.resize(idx + 1);
        Cell& c = cells[idx];
        if (c.seen++ == 0) return;
        if (c.ms <= 0 || ms < c.ms) c.ms = ms;
        else c.ms += (std::min(ms, kOutlier * c.ms) - c.ms) / (double)kMean;
    }

    static bool has_verify_cells(const std::vector<Cell>& cells) {
        for (size_t r = 2; r < cells.size(); ++r)
            if (cells[r].ms > 0) return true;
        return false;
    }

    static size_t widest_drafts(const std::vector<Cell>& cells) {
        size_t w = 0;
        for (size_t r = 2; r < cells.size(); ++r)
            if (cells[r].ms > 0) w = r - 1;
        return w;
    }

    static size_t narrowest_drafts(const std::vector<Cell>& cells) {
        for (size_t r = 2; r < cells.size(); ++r)
            if (cells[r].ms > 0) return r - 1;
        return 0;
    }

    static bool build_cells_cost(const std::vector<Cell>& plain_src, const std::vector<Cell>& verify_src, size_t cap, PassCost& c, bool interpolate_below = false) {
        c = PassCost{};
        c.rows_ms.assign(cap + 2, 0.0);
        std::vector<size_t> measured;
        for (size_t r = 2; r < c.rows_ms.size() && r < verify_src.size(); ++r)
            if (verify_src[r].ms > 0) measured.push_back(r);
        c.known = plain_src.size() > 1 && plain_src[1].ms > 0 && !measured.empty();
        if (!c.known) return false;
        c.rows_ms[1] = plain_src[1].ms;
        const size_t lo = measured.front(), hi = measured.back();
        const size_t below = measured.size() > 1 ? measured[measured.size() - 2] : 1;
        const double below_ms = below == 1 ? plain_src[1].ms : verify_src[below].ms;
        c.row_ms = hi > below ? std::max(0.0, (verify_src[hi].ms - below_ms) / (double)(hi - below)) : 0.0;
        for (size_t r = 2, m = 0; r < c.rows_ms.size(); ++r) {
            while (m + 1 < measured.size() && measured[m + 1] <= r) ++m;
            const size_t a = measured[m];
            if (r < lo && interpolate_below)
                c.rows_ms[r] = plain_src[1].ms + (verify_src[lo].ms - plain_src[1].ms) * (double)(r - 1) / (double)(lo - 1);
            else if (r <= lo) c.rows_ms[r] = verify_src[lo].ms;
            else if (r >= hi) c.rows_ms[r] = verify_src[hi].ms + c.row_ms * (double)(r - hi);
            else {
                const size_t b = measured[m + 1];
                c.rows_ms[r] = verify_src[a].ms + (verify_src[b].ms - verify_src[a].ms) * (double)(r - a) / (double)(b - a);
            }
        }
        c.base_ms = c.rows_ms[1];
        return true;
    }

    bool chain_curve(size_t cap, double scale, std::vector<double>& out, double& slope) const {
        std::vector<size_t> measured;
        for (size_t k = 1; k <= cap && k < chain_cells_.size(); ++k)
            if (chain_cells_[k].ms > 0) measured.push_back(k);
        if (measured.empty()) return false;
        out.assign(cap + 1, 0.0);
        const size_t lo = measured.front(), hi = measured.back();
        const size_t below = measured.size() > 1 ? measured[measured.size() - 2] : 0;
        const double below_ms = below == 0 ? 0.0 : chain_cells_[below].ms;
        slope = hi > below ? std::max(0.0, (chain_cells_[hi].ms - below_ms) / (double)(hi - below)) * scale : 0.0;
        for (size_t k = 1, m = 0; k <= cap; ++k) {
            while (m + 1 < measured.size() && measured[m + 1] <= k) ++m;
            const size_t a = measured[m];
            double ms = 0;
            if (k <= lo) ms = chain_cells_[lo].ms;
            else if (k >= hi) ms = chain_cells_[hi].ms + (slope / (scale > 0 ? scale : 1.0)) * (double)(k - hi);
            else {
                const size_t b = measured[m + 1];
                ms = chain_cells_[a].ms + (chain_cells_[b].ms - chain_cells_[a].ms) * (double)(k - a) / (double)(b - a);
            }
            out[k] = ms * scale;
        }
        return true;
    }

    PassCost single_cost(size_t cap, bool chained, bool step_chained, double stall, const std::vector<double>* overlay, size_t& reach_cap, size_t& narrow) const {
        PassCost c;
        if (chained && has_verify_cells(coupled_cells_)) {
            build_cells_cost(pass_cells_, coupled_cells_, cap, c, step_chained);
            reach_cap = std::min(cap, 2 * widest_drafts(coupled_cells_));
            narrow = narrowest_drafts(coupled_cells_);
            return c;
        }
        build_cells_cost(pass_cells_, pass_cells_, cap, c);
        if (overlay && !overlay->empty() && !has_clock()) {
            if (c.rows_ms.size() < cap + 2) c.rows_ms.resize(cap + 2, 0.0);
            for (size_t r = 1; r < c.rows_ms.size() && r < overlay->size(); ++r) {
                const bool have_cell = r < pass_cells_.size() && pass_cells_[r].ms > 0;
                if (!have_cell && (*overlay)[r] > 0) c.rows_ms[r] = server_ms((*overlay)[r]);
            }
        }
        size_t w = widest_drafts(pass_cells_);
        narrow = narrowest_drafts(pass_cells_);
        if (chained) {
            std::vector<double> ch_ms;
            double ch_slope = 0;
            if (!chain_curve(cap, 1.0 + stall, ch_ms, ch_slope)) {
                c.known = false;
                return c;
            }
            size_t cw = 0;
            for (size_t k = 1; k < chain_cells_.size(); ++k)
                if (chain_cells_[k].ms > 0) cw = k;
            if (cw) w = std::min(w, cw);
            if (c.known) {
                for (size_t k = 1; k <= cap && k + 1 < c.rows_ms.size(); ++k) c.rows_ms[k + 1] += ch_ms[k];
                c.row_ms += ch_slope;
            }
        }
        reach_cap = std::min(cap, 2 * w);
        return c;
    }

    double server_ms(double stage_ms) const { return times_.server_ms(stage_ms); }

    PassCost multi_cost(double stall, const std::vector<double>* overlay) const {
        PassCost c = times_.cost();
        c.step_ms *= 1.0 + stall;
        c.step_row_ms *= 1.0 + stall;
        if (overlay && !overlay->empty() && !has_clock()) {
            c.rows_ms.resize(overlay->size(), 0.0);
            for (size_t r = 0; r < overlay->size(); ++r) c.rows_ms[r] = server_ms((*overlay)[r]);
        }
        for (size_t r = 1; r < pass_cells_.size(); ++r) {
            if (!(pass_cells_[r].ms > 0)) continue;
            if (c.rows_ms.size() <= r) c.rows_ms.resize(r + 1, 0.0);
            if (!(c.rows_ms[r] > 0)) c.rows_ms[r] = pass_cells_[r].ms;
        }
        return c;
    }

    template <typename FillKeeps>
    void plan_single(const Ask& q, std::vector<size_t>& takes, std::vector<std::vector<double>>& keeps, double stall,
                     const std::vector<double>* overlay, FillKeeps&& fill_keeps) {
        Acceptance& a = q.record->drafting();
        if (!q.cap) return;
        size_t reach_cap = 0, narrow = 0;
        const PassCost c = single_cost(q.cap, q.chained, q.step_chained, stall, overlay, reach_cap, narrow);
        if (!c.known) {
            takes[0] = std::min(q.cap, kLearn);
            fill_keeps(0, takes[0]);
            return;
        }
        const size_t k = reach_cap;
        if (!k) return;
        if (a.probing()) {
            takes[0] = std::min(k, kLearn);
            fill_keeps(0, takes[0]);
            return;
        }
        fill_keeps(0, k);
        std::vector<uint8_t> ch{uint8_t(q.chained ? 1 : 0)};
        draft_depths(c, 1, keeps, takes, &ch);
        const size_t paid_take = takes[0];
        if (a.drafted().empty() || a.drafted()[0] < kPriced) takes[0] = std::max(takes[0], std::min(k, kExplore));
        if (!takes[0] && narrow > 1 && !a.has_paid()) {
            PassCost line = c;
            const double wide_ms = pass_ms(c, narrow + 1);
            for (size_t r = 2; r <= narrow && r < line.rows_ms.size(); ++r)
                line.rows_ms[r] = c.rows_ms[1] + (wide_ms - c.rows_ms[1]) * (double)(r - 1) / (double)narrow;
            std::vector<size_t> probe;
            draft_depths(line, 1, keeps, probe, &ch);
            if (probe[0]) {
                a.measuring(true);
                takes[0] = std::min(k, narrow / 2);
                return;
            }
        }
        if (paid_take) a.paid();
        else if (!takes[0]) a.unpaid();
    }

    bool priced_ = true;
    size_t plain_due_ = 0, since_plain_ = 0, chain_seen_ = 0;
    Clock clock_;
    std::vector<Cell> pass_cells_, chain_cells_, coupled_cells_;
    PassTimes times_;
};

// A request's drafting: its proposer, its most drafts a verify, the tokens its history held before it generated, its record and its policy.
struct Drafting {
    Proposer* proposer = nullptr;
    size_t draft_max = 0;
    std::vector<uint32_t> history;
    ImageRows images;   // the history's image rows
    Record record;
    DraftPolicy policy;
    size_t device_fed = 0;   // generate's verifies that took the proposer's drafts on the device
};

} // namespace spec
} // namespace infer
