#pragma once
#include <algorithm>
#include <chrono>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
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
    // Whether it may have a draft once one more token follows `prompt` then `gen`.
    virtual bool may_draft(const std::vector<uint32_t>&, const std::vector<uint32_t>&) const { return true; }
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

// Prompt lookup: the history's convincing continuation where it has one (lookup_first), else the tokens that followed the latest earlier occurrence of its last kShort tokens.
// An image's rows are no tokens (docs/VISION.md, section 5): no occurrence or tail holds one, and a draft stops where one begins.
class Lookup final : public Proposer {
public:
    void draft(Sequence*, const std::vector<uint32_t>& h, size_t k, std::vector<uint32_t>& out, const ImageRows& images = {}) override {
        out.clear();
        const size_t size = h.size();
        if (const size_t n = kShort; size > n && k) {
            const auto tail = h.end() - (std::ptrdiff_t)n;
            if (!text_rows(images, size - n, size)) return;
            // An occurrence that ends before the history's last token, so a token follows it.
            for (size_t i = size - n; i-- > 0;) {
                if (!std::equal(h.begin() + (std::ptrdiff_t)i, h.begin() + (std::ptrdiff_t)(i + n), tail) || !text_rows(images, i, i + n)) continue;
                for (size_t j = i + n; j < size && out.size() < k && !image_row(images, j); ++j) out.push_back(h[j]);
                return;
            }
        }
    }

    bool after_lookup() const override { return true; }
    // Whether the last kShort - 1 tokens of `prompt` then `gen` occur earlier, without which no token after them can end a short match.
    bool may_draft(const std::vector<uint32_t>& prompt, const std::vector<uint32_t>& gen) const override { return tail_seen(prompt, gen, kShort - 1); }
    // Whether the last `n` tokens of `prompt` then `gen` occur earlier in them; an image's rows count as tokens, which only errs towards true.
    static bool tail_seen(const std::vector<uint32_t>& prompt, const std::vector<uint32_t>& gen, size_t n) {
        const size_t p = prompt.size(), size = p + gen.size();
        if (size <= n) return true;
        const auto at = [&](size_t i) { return i < p ? prompt[i] : gen[i - p]; };
        for (size_t end = size - 1; end >= n; --end) {
            size_t same = 0;
            while (same < n && at(end - 1 - same) == at(size - 1 - same)) ++same;
            if (same == n) return true;
        }
        return false;
    }

    // The match a short continuation is drafted from.
    static constexpr size_t kShort = 3;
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
    // The longest rest of the span, and of a lone request's probe share (DraftPolicy::probe_rest).
    static constexpr size_t kSpanMost = 512;
    // Every verify counts toward the reported positions. Only ordinary verifies teach the chooser.
    void verified(size_t kept, size_t fed) {
        if (drafted_.size() < fed) drafted_.resize(fed), kept_.resize(fed), reached_.resize(fed);
        for (size_t i = 0; i < fed; ++i) {
            ++drafted_[i];
            kept_[i] += i < kept;
            reached_[i] += i <= kept;
        }
        std::vector<double> promised;
        promised.swap(promised_);
        if (std::exchange(measuring_, false)) return;
        if (fed) ++verifies_;
        if (!promised.empty()) {
            const size_t n = std::min(fed, promised.size());
            promised_w_ = promised_w_ * kTrustForget + std::accumulate(promised.begin(), promised.begin() + (std::ptrdiff_t)n, 0.0);
            realised_w_ = realised_w_ * kTrustForget + (double)std::min(kept, n);
        }
        average_ += ((double)kept - average_) / kWeight;
        if (average_ < kBreakEven) rest_ = kRest, rested_for_ = 0;
        window_ = kept == fed ? std::max(window_, 2 * fed) : std::max(kWindow, 2 * kept);
        probes_ -= std::min<size_t>(probes_, 1);
        if (kept_w_.size() < fed) kept_w_.resize(fed), reached_w_.resize(fed);
        for (size_t i = 0; i < kept_w_.size(); ++i) kept_w_[i] *= kForget, reached_w_[i] *= kForget;
        for (size_t i = 0; i < fed; ++i) {
            kept_w_[i] += i < kept;
            reached_w_[i] += i <= kept;
        }
    }
    // A pass held for this acceptance's draft that got none (docs/SERVER.md, Fed decode): a verify that kept nothing of one draft in the average, the chances and the probes, and in no count of drafts fed.
    void missed() {
        measuring_ = false;
        promised_.clear();
        average_ -= average_ / kWeight;
        if (average_ < kBreakEven) rest_ = kRest, rested_for_ = 0;
        probes_ -= std::min<size_t>(probes_, 1);
        if (kept_w_.empty()) kept_w_.resize(1), reached_w_.resize(1);
        for (size_t i = 0; i < kept_w_.size(); ++i) kept_w_[i] *= kForget, reached_w_[i] *= kForget;
        reached_w_[0] += 1;
        ++misses_;
    }
    // The verifies and misses the chooser learned from, including those from a shorter match.
    size_t tries() const { return verifies_ + misses_; }
    bool learned() const { return verifies_ != 0; }
    // Borrow the shorter match's estimates and wake up. Keep this bucket's own counts, even its first width probes.
    void seed_from(const Acceptance& from) {
        Acceptance seed = from;
        drafted_.swap(seed.drafted_);
        kept_.swap(seed.kept_);
        reached_.swap(seed.reached_);
        *this = std::move(seed);
        stepped(std::numeric_limits<size_t>::max());
    }
    // `n` tokens generated without this acceptance's drafts.
    void stepped(size_t n = 1) { rest_ -= std::min(rest_, n); }
    // Drafts that would not pay for their round's cost (DraftPolicy::plan): a rest of the span, doubling to kSpanMost, or of `least` where that is longer, then kProbes verifies at the reach.
    // `least` holds those probes to a small share of the time (DraftPolicy::probe_rest), and `requests` are those of the pass it was priced at, decoding or waiting for their prompt.
    void unpaid(size_t least = 0, size_t requests = 1, size_t waiting = 0) {
        rest_ = std::max({rest_, span_, least});
        rested_for_ = requests;
        rested_waiting_ = waiting;
        if (!waiting) {
            span_ = std::min(2 * span_, kSpanMost);
            probes_ = kProbes;
            after_rest_ = true;
            // Clear decayed counts so post-rest probes judge new text on its own verifies.
            std::fill(kept_w_.begin(), kept_w_.end(), 0.0);
            std::fill(reached_w_.begin(), reached_w_.end(), 0.0);
        }
    }
    // Drafts that pay by their measured cost: the next rest is the shortest span.
    void paid() { span_ = kSpan, paid_ = true, after_rest_ = false; }
    // Whether the next verify only measures a narrower width for DraftPolicy, leaving its estimates unchanged.
    void measuring(bool on) { measuring_ = on; }
    bool has_paid() const { return paid_; }
    // Whether no verify has paid since its last rest.
    bool after_rest() const { return after_rest_; }
    // Whether verifies after a rest still probe at the reach, which the cost rule does not decide.
    bool probing() const { return probes_ > 0; }
    // The most drafts its next verify takes: twice what its last one kept, so a draft that other requests' record makes look deep proves itself first.
    size_t window() const { return window_; }
    bool resting(size_t after = 0) const { return rest_ > after; }
    // A pass of `n` requests (`waiting` prefilling): a cost rest ends once fewer requests run or fewer prompts wait.
    void requests(size_t n, size_t waiting = SIZE_MAX) {
        if (rest_ && (n < rested_for_ || waiting < rested_waiting_)) rest_ = 0, probes_ = 0, rested_for_ = 0, rested_waiting_ = 0;
    }
    // The plan's chance of keeping each draft its next verify feeds (DraftPolicy::plan), which that verify's kept drafts are weighed against.
    void promise(std::vector<double> chances) { promised_ = std::move(chances); }
    // The drafts its verifies were promised and those they kept, each verify weighing kTrustForget of the next.
    double promised() const { return promised_w_; }
    double realised() const { return realised_w_; }
    const std::vector<size_t>& drafted() const { return drafted_; }
    const std::vector<size_t>& kept() const { return kept_; }
    const std::vector<size_t>& reached() const { return reached_; }
    // The chance a verify keeps its drafts up to position i: the product of each position's chance over the verifies that reached it (docs/SPECULATIVE.md, section 3).
    // Each is weighed with kPrior verifies at `prior`'s, that at the last reached position's (one half for the first draft), and each verify weighs kForget of the next.
    double keeps(size_t i, const Acceptance& prior) const {
        const double own = after_rest_ ? kSinglePrior : kPrior;
        double chance = 1.0, before = 1.0;
        for (size_t j = 0; j <= i; ++j) {
            const double p = (prior.kept_at(j) + kPrior * (j ? before : 0.5)) / (prior.reached_at(j) + kPrior);
            const double c = (kept_at(j) + own * p) / (reached_at(j) + own);
            chance *= c;
            if (prior.reached_at(j) + reached_at(j) > 0) before = c;
        }
        return chance;
    }
    // A request alone: the first draft weighed with kSinglePrior verifies at one half, so it is not pooled toward one half, and each later one with kPrior at the chance before it.
    // A depth the plan stops feeding after a few misses so returns toward the depth before it as those verifies age (docs/SPECULATIVE.md, section 3).
    double keeps(size_t i) const {
        double chance = 1.0, before = 0.5;
        for (size_t j = 0; j <= i; ++j) {
            const double r = reached_at(j), w = j ? kPrior : kSinglePrior;
            const double c = (kept_at(j) + w * before) / (r + w);
            chance *= c;
            if (r > 0) before = c;
        }
        return chance;
    }

private:
    static constexpr double kBreakEven = 0.5, kWeight = 8.0, kPrior = 4.0, kSinglePrior = 1.0, kTrustForget = 1.0 - 1.0 / 32.0;
    static constexpr size_t kRest = 16, kSpan = 16, kProbes = 2, kWindow = 7;
    double kept_at(size_t i) const { return i < kept_w_.size() ? kept_w_[i] : 0.0; }
    double reached_at(size_t i) const { return i < reached_w_.size() ? reached_w_[i] : 0.0; }
    double average_ = 2.0, promised_w_ = 0, realised_w_ = 0;
    size_t rest_ = 0, span_ = kSpan, probes_ = 0, window_ = kWindow, verifies_ = 0, misses_ = 0, rested_for_ = 0, rested_waiting_ = 0;
    bool paid_ = false, measuring_ = false, after_rest_ = false;
    std::vector<size_t> drafted_, kept_, reached_;   // by position, the drafts fed, those kept and those fed after every draft before them was kept
    std::vector<double> kept_w_, reached_w_;          // the kept and reached the chances read, each verify weighing kForget of the next
    std::vector<double> promised_;                    // the chances the plan gave the drafts of the verify in flight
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
    // A pass of `n` requests, `waiting` prefilling (Acceptance::requests).
    void requests(size_t n, size_t waiting = SIZE_MAX) {
        for (Acceptance* a : all()) a->requests(n, waiting);
    }
    // A fresh history bucket starts with the nearest shorter match's pricing history. A width probe alone teaches neither bucket.
    void seed(size_t b) {
        if (lookup[b].learned()) return;
        for (size_t s = b; s-- > 0;)
            if (lookup[s].learned()) {
                lookup[b].seed_from(lookup[s]);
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

// What a pass of generated rows costs, `base_ms` and `row_ms` a row, and a step of the drafter's chains, which run before the pass, `step_ms` and `step_row_ms` a chain, one step whatever their depth for a block drafter's (`block`).
// `rows_ms[r]` is r rows' price in server time, 0 where unknown, and `plain_ms` the pass without drafts where that is measured apart, else 0 (docs/src/inference-spec.md).
struct PassCost {
    double base_ms = 0, row_ms = 0, step_ms = 0, step_row_ms = 0, seen_rows = 0, plain_ms = 0;
    bool known = false, block = false;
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
    if (rows > last) {
        const double from_last = c.rows_ms[last] + c.row_ms * (double)(rows - last);
        return c.plain_ms > 0 ? std::max(from_last, c.base_ms + c.row_ms * (double)rows) : from_last;
    }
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
    void reconcile(double stage_ms, double ms, bool verify = false) {
        Line& stages = stages_[verify];
        const double predicted = stages.w >= 2 ? server_ms(stage_ms, verify) : 0.0;
        if (predicted > 0) ms = std::min(ms, kOutlier * predicted);
        stages.add(stage_ms, ms);
    }
    // The server time of a pass priced at `stage_ms`, 0 for an unpriced pass: that price and its kind's reconciled passes' mean difference, the host's time past the stages, which a verify's marks and retracts add to.
    double server_ms(double stage_ms, bool verify = false) const { return stage_ms > 0 ? stage_ms + stages_[verify].mean() - stages_[verify].mean_x() : 0.0; }
    // A plain pass of `decoders` requests: a mean that starts from the lesser of two after the first, which pays one-time costs, and starts again where kStale passes ran since its last measure.
    // A lower pass is taken at once, and the verifies' extra moves by what the price moved, so a verify's price stays what it was measured at.
    void plain(size_t decoders, double ms) {
        if (plains_.size() <= decoders) plains_.resize(decoders + 1);
        Plain& p = plains_[decoders];
        if (p.seen > 2 && ran_ - p.at > kStale) p.seen = 1;
        p.at = ++ran_;
        const double was = p.ms;
        if (p.seen > 2) p.ms = ms < p.ms ? ms : p.ms + (std::min(ms, kOutlier * p.ms) - p.ms) / 8.0;
        else if (p.seen == 2) p.ms = std::min(p.held, ms);
        if (was > 0 && p.extra.w > 0) p.extra.shift(was - p.ms);
        p.held = ms;
        p.seen = std::min<size_t>(p.seen + 1, 3);
    }
    double plain_ms(size_t decoders) const { return decoders < plains_.size() ? plains_[decoders].ms : 0.0; }
    // Whether `decoders` requests' plain price was measured, or a plain pass asked for (plain_asked), half of kStale passes ago or more.
    bool plain_aged(size_t decoders) const {
        if (decoders >= plains_.size() || plains_[decoders].seen < 3) return false;
        const Plain& p = plains_[decoders];
        return ran_ - std::max(p.at, p.asked) >= kStale / 2;
    }
    void plain_asked(size_t decoders) {
        if (decoders < plains_.size()) plains_[decoders].asked = ran_;
    }
    // What a verify of `drafts` beside as many decoders takes past their plain pass: each concurrency keeps its own line, skipping its first sample.
    void verify(size_t decoders, size_t drafts, double ms) {
        ++ran_;
        const double plain = plain_ms(decoders);
        if (!(plain > 0)) return;
        Plain& p = plains_[decoders];
        if (p.extra_seen++ == 0) return;
        double at0 = 0, slope = 0;
        const bool have = extra(decoders, at0, slope);
        const double capped = have && (p.extra.w >= 2 || extra_.w >= 2) ? std::min(ms, kOutlier * (plain + at0 + slope * (double)drafts)) : ms;
        const double diff = std::max(0.0, capped - plain);
        p.extra.add((double)drafts, diff);
        extra_.add((double)drafts, diff);
    }
    // What verifies take past the plain pass: `decoders`' own line where fitted, else an origin-anchored slope so cross-concurrency knees cannot invent a steep line.
    bool extra(size_t decoders, double& at0, double& slope) const {
        const bool own = decoders < plains_.size() && plains_[decoders].extra.w > 0;
        const Line& src = own ? plains_[decoders].extra : extra_;
        if (own && src.fit(at0, slope)) return true;
        if (!(src.w > 0)) return false;
        at0 = src.xx > 0.0 ? 0.0 : src.mean();
        slope = src.xx > 0.0 ? std::max(0.0, src.xy / src.xx) : 0.0;
        return true;
    }
    // Chains of `steps` drafts, measured both as that many steps and as one, an autoregressive drafter's and a block drafter's.
    void chain(size_t steps, size_t chains, double ms) {
        if (!steps) return;
        add_chain(steps_, chains, ms / (double)steps);
        add_chain(blocks_, chains, ms);
    }
    PassCost cost(bool block = false) const {
        PassCost c;
        const Line& chains = block ? blocks_ : steps_;
        if (!chains.fit(c.step_ms, c.step_row_ms)) c.step_ms = chains.mean();
        c.block = block;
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
        void shift(double dy) { y += dy * w, xy += dy * x; }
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
    // A chain behind a prompt also reads the prompt's rows, which no later one does.
    static void add_chain(Line& line, size_t chains, double ms) {
        double at0 = 0, slope = 0;
        if (line.w >= 2) ms = std::min(ms, kOutlier * (line.fit(at0, slope) ? at0 + slope * (double)chains : line.mean()));
        line.add((double)chains, ms);
    }
    Line passes_, steps_, blocks_, stages_[2];   // passes, chains a step and a chain, and the stages' of plain passes, then of those that verify
    static constexpr uint64_t kStale = 64;
    struct Plain {
        double ms = 0, held = 0;
        size_t seen = 0, extra_seen = 0;
        uint64_t at = 0, asked = 0;
        Line extra;
    };
    std::vector<Plain> plains_;   // by decoders, their plain passes' mean
    Line extra_;                  // verifies' time past those, by drafts
    uint64_t ran_ = 0;            // the passes seen, plain and verifying
    std::vector<uint8_t> seen_;   // by rows, the passes of them run, counted to 3
    std::vector<double> held_;    // by rows, the last pass of them not yet taken
};

// The drafts each of a pass's drafting requests verifies, into `takes`, from the pass cost `c`, its `decoders` and each request's chance of keeping each draft its cap allows (`keeps[i]`; docs/SPECULATIVE.md, section 3).
// The depth gives the most tokens a millisecond within each cap (docs/src/inference-spec.md); `chained` marks chains' requests, kSitsOut those that sit a pass out, and each `waiting` prompt counts as a token a pass.
inline constexpr uint8_t kSitsOut = 2;
inline void draft_depths(const PassCost& c, size_t decoders, const std::vector<std::vector<double>>& keeps, std::vector<size_t>& takes,
                         const std::vector<uint8_t>* chained = nullptr, size_t waiting = 0) {
    takes.assign(keeps.size(), 0);
    size_t depth = 0, capped = decoders;
    for (const auto& k : keeps) depth = std::max(depth, k.size()), capped += k.size();
    if (!c.known && c.seen_rows > 0 && std::fabs(c.seen_rows - (double)capped) < 0.5) return;
    if (!c.known) {
        for (size_t i = 0; i < keeps.size(); ++i) takes[i] = keeps[i].size();
        return;
    }
    const double plain_ms = c.plain_ms > 0 ? c.plain_ms : pass_ms(c, decoders), rate = (double)(decoders + waiting) / plain_ms;
    // A depth is weighed with the chain and without it, where only the requests that need no chain draft, so a dear chain does not take their drafts with it.
    const auto take = [&](size_t K, bool chain, std::vector<size_t>* out) {
        double tokens = (double)(decoders + waiting);
        size_t rows = decoders, chains = 0, steps = 0, sitting = 0;
        for (size_t i = 0; i < keeps.size(); ++i) {
            const bool chains_it = !chained || (*chained)[i];
            const size_t k = chains_it && !chain ? 0 : std::min(K, keeps[i].size());
            double kept = 0;
            for (size_t j = 0; j < k; ++j) kept += keeps[i][j];
            if (!k || kept < rate * (pass_ms(c, rows + k) - pass_ms(c, rows))) continue;
            tokens += kept;
            rows += k;
            if (chains_it) ++chains, steps = std::max(steps, k), sitting += chained && (*chained)[i] == kSitsOut;
            if (out) (*out)[i] = k;
        }
        double ms = pass_ms(c, rows);
        if (chains) ms += (c.block ? 1.0 : (double)steps) * (c.step_ms + c.step_row_ms * (double)chains);
        // The others' pass while those requests sit out gives its tokens and takes its time, which without drafts all would have shared.
        if (sitting && sitting < decoders) tokens += (double)(decoders - sitting + waiting), ms += plain_ms;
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

    static constexpr size_t kPlainWarmup = 4, kPlainAged = 256, kPriced = 2, kLearn = 7, kStepLearn = 3, kExplore = 2;

    struct Ask {
        Record* record = nullptr;
        const Acceptance* prior = nullptr;   // server-wide tally for this ask's source and bucket, or null for one request alone
        size_t cap = 0;                      // drafts allowed before cost pricing (draft_length / proposer->fit)
        bool chained = true;                 // true for a proposer chain, false for a history lookup
        bool step_chained = false;           // true when chain cost scales with depth (autoregressive MTP), false for block drafters
        bool sits_out = false;               // its chain runs on a stage's thread while the others' pass goes without it
    };

    explicit DraftPolicy(bool priced = true, Clock clock = {})
        : priced_(priced), plain_due_(priced ? kPlainWarmup : 0), clock_(std::move(clock)) {}

    double now_ms() const {
        if (clock_) return clock_();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    bool has_clock() const { return static_cast<bool>(clock_); }
    bool plain_due() const { return plain_due_ > 0; }

    // Whether the round after one more token is known to be plain: a plain step is due past `pending_plain`, or every source rests past `pending_rest` in-flight steps or can match nothing in `prompt` then `gen`.
    bool plain_next(const Record& record, const Proposer& proposer, const std::vector<uint32_t>& prompt, const std::vector<uint32_t>& gen, size_t pending_plain = 0, size_t pending_rest = 0) const {
        if (plain_due_ > pending_plain) return true;
        if (proposer.after_lookup() && !record.lookup_resting(pending_rest) && Lookup::tail_seen(prompt, gen, Lookup::kConvincing - 1)) return false;
        return record.proposer.resting(pending_rest) || !proposer.may_draft(prompt, gen);
    }

    // Count generated tokens since the last plain measurement; past kPlainAged a plain step is due before drafting again.
    void stepped(size_t tokens = 1) {
        if (!priced_) return;
        since_plain_ += tokens;
        if (since_plain_ >= kPlainAged) plain_due_ = std::max<size_t>(plain_due_, 1);
    }

    // Record one observed pass (chains == 0), chain (rows == 0), or device-fed coupled round (rows > 0 && chains > 0), each width's first one skipped.
    // Several decoders' plain pass prices that many decoders alone, and their verify no single request's.
    void observe(size_t rows, size_t chain_steps, size_t chains, double ms, bool is_plain = false, size_t decoders = 1) {
        if (is_plain || (rows == 1 && chains == 0)) {
            plain_due_ -= std::min<size_t>(plain_due_, 1);
            since_plain_ = 0;
        }
        passes_ += rows > 0;
        if (rows > 0 && chains == 0) {
            if (decoders < 2) record_cell(pass_cells_, rows, ms);
            if (is_plain) times_.plain(rows, ms);
            else times_.verify(decoders, rows - decoders, ms + std::exchange(unfed_ms_, 0.0));
            times_.pass(rows, ms);
        } else if (rows == 0 && chains > 0) {
            if (chain_steps > 0) {
                if (chains == 1) record_cell(chain_cells_, chain_steps, ms);
                if (chain_seen_.size() <= chains) chain_seen_.resize(chains + 1, 0);
                if (chain_seen_[chains]++ > 0) times_.chain(chain_steps, chains, ms);
            }
        } else if (rows > 0 && chains > 0) {
            record_cell(coupled_cells_, rows, ms);
        }
    }

    // A plain pass of `decoders` requests that was not fed where passes are (docs/SERVER.md, Fed decode), held for a draft that did not come or behind a verify: it is no plain price.
    // What it took past the fed pass goes to the next verify's time, so the price of drafting holds what drafting cost every request of the pass.
    void unfed(size_t decoders, double ms) {
        plain_due_ -= std::min<size_t>(plain_due_, 1);
        since_plain_ = 0;
        if (const double plain = times_.plain_ms(decoders); plain > 0 && ms > plain) unfed_ms_ = std::min(unfed_ms_ + ms - plain, kOutlier * plain);
    }

    void reconcile(double stage_ms, double server_ms, bool verify = false) { times_.reconcile(stage_ms, server_ms, verify); }

    // Choose draft counts for `asks` in a pass of `decoders` decoding requests with `waiting` prompts not yet decoding, updating each ask's Acceptance (paid/unpaid/measuring).
    // Each chance is the record's times what the asks' verifies kept of what the plan promised them, at most one, and each draft taken is promised its record's chance.
    void plan(size_t decoders, const std::vector<Ask>& asks, std::vector<size_t>& takes, std::vector<std::vector<double>>& keeps,
              double stall = 0.0, const std::vector<double>* overlay_rows_ms = nullptr, bool force_plain = false, double plain_stage_ms = 0.0, bool measures_plain = false, size_t waiting = 0) {
        takes.assign(asks.size(), 0);
        keeps.assign(asks.size(), {});
        for (const Ask& q : asks) q.record->drafting().measuring(false);
        if (asks.empty()) return;
        const auto chance = [&](size_t i, size_t j) {
            const Acceptance& a = asks[i].record->drafting();
            return asks[i].prior ? a.keeps(j, *asks[i].prior) : a.keeps(j);
        };
        double promised = kTrustPrior, realised = kTrustPrior;
        for (const Ask& q : asks) promised += q.record->drafting().promised(), realised += q.record->drafting().realised();
        const double trust = std::min(1.0, realised / promised);
        choose(decoders, asks, takes, keeps, stall, overlay_rows_ms, force_plain, plain_stage_ms, measures_plain, waiting, [&](size_t i, size_t depth) {
            keeps[i].resize(depth);
            for (size_t j = 0; j < depth; ++j) keeps[i][j] = trust * chance(i, j);
        });
        for (size_t i = 0; i < asks.size(); ++i) {
            if (!takes[i]) continue;
            std::vector<double> chances(takes[i]);
            for (size_t j = 0; j < takes[i]; ++j) chances[j] = chance(i, j);
            asks[i].record->drafting().promise(std::move(chances));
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
    // The drafts the plan weighs a pass's asks' promises as kept and as promised beside theirs, so a few verifies do not stop drafts on their own.
    static constexpr double kTrustPrior = 16.0;

    template <typename FillKeeps>
    void choose(size_t decoders, const std::vector<Ask>& asks, std::vector<size_t>& takes, std::vector<std::vector<double>>& keeps,
                double stall, const std::vector<double>* overlay_rows_ms, bool force_plain, double plain_stage_ms, bool measures_plain, size_t waiting, FillKeeps&& fill_keeps) {
        if (!priced_) {
            for (size_t i = 0; i < asks.size(); ++i) {
                takes[i] = asks[i].cap;
                fill_keeps(i, takes[i]);
            }
            return;
        }
        if (plain_due_ > 0 || force_plain) return;

        if (decoders == 1 && asks.size() == 1) {
            plan_single(asks[0], takes, keeps, stall, overlay_rows_ms, fill_keeps, waiting);
            return;
        }

        // What drafts are weighed against comes first: until this many decoders' plain pass is measured none draft.
        if (measures_plain && !(times_.plain_ms(decoders) > 0)) return;
        // A plain price is measured again while drafts are taken, so one learned from slow first passes does not keep pricing them (PassTimes::plain_aged).
        if (measures_plain && times_.plain_aged(decoders)) {
            times_.plain_asked(decoders);
            return;
        }
        bool block = false;
        for (const Ask& q : asks) block |= q.chained && !q.step_chained;
        PassCost c = multi_cost(decoders, stall, overlay_rows_ms, plain_stage_ms, block);
        if (!c.known) {
            for (size_t i = 0; i < asks.size(); ++i) {
                takes[i] = std::min(asks[i].cap, kLearn);
                fill_keeps(i, takes[i]);
            }
            return;
        }

        std::vector<uint8_t> ch(asks.size(), 0);
        for (size_t i = 0; i < asks.size(); ++i) {
            ch[i] = asks[i].chained ? (asks[i].sits_out ? kSitsOut : 1) : 0;
            fill_keeps(i, asks[i].cap);
        }
        draft_depths(c, decoders, keeps, takes, &ch, waiting);
        for (size_t i = 0; i < asks.size(); ++i) {
            Acceptance& a = asks[i].record->drafting();
            if (a.probing()) {
                takes[i] = std::min(asks[i].cap, kExplore);
                continue;
            }
            const size_t paid_take = takes[i];
            takes[i] = std::min(takes[i], a.window());
            // The server's record of the source stands in for the request's own first tries.
            const bool known = asks[i].prior && asks[i].prior->tries() >= kPriced;
            if (!known && a.tries() < kPriced) takes[i] = std::max(takes[i], std::min(asks[i].cap, kExplore));
            if (paid_take) a.paid();
            else if (!takes[i]) {
                // The rest is shortened by the source's record only where drafts kept at that record would pay at this pass's cost, so a request no worse than its source rests the whole probe share.
                const double likely = record_pays(c, decoders, asks[i], ch[i], waiting) ? asks[i].prior->keeps(0, *asks[i].prior) : 0.0;
                a.unpaid((size_t)(std::min(1.0, 2.0 * (1.0 - likely)) * (double)probe_rest(c, decoders, asks[i].chained)), decoders + waiting, waiting);
            }
        }
    }

    // Rolling window of recent cell timings: lower-median resists one-sided host-contention spikes without drifting upward (issue 1817).
    static constexpr size_t kCellHist = 5;
    // Probes take at most this share of a lone request's time, and a quarter of it beside other requests, whose passes a probe delays all while a request that wakes there gains less.
    static constexpr double kProbeShare = 0.02, kProbeShareShared = 0.005;
    // Passes after which a width the plan left is taken once more (plan_single).
    static constexpr size_t kStale = 64;
    struct Cell {
        double ms = 0;
        double hist[kCellHist] = {};
        size_t seen = 0, n = 0, at = 0;   // measures seen, window count, and pass last measured or taken
    };

    // The tokens a source that does not pay rests so its probes, two verifies of kExplore drafts that keep none and their chain, take at most their share of the time of a pass's `decoders` requests.
    // A lone request rests at most Acceptance::kSpanMost, so a source whose probes cost more than five plain steps still drafts again where its text turns copyable.
    static size_t probe_rest(const PassCost& c, size_t decoders, bool chained) {
        const double plain = c.plain_ms > 0 ? c.plain_ms : pass_ms(c, decoders), extra = pass_ms(c, decoders + kExplore) - plain + (chained ? (c.block ? 1.0 : (double)kExplore) * (c.step_ms + c.step_row_ms) : 0.0);
        const double share = decoders > 1 ? kProbeShareShared : kProbeShare, most = decoders > 1 ? 1e6 : (double)Acceptance::kSpanMost;
        return plain > 0 && extra > 0 ? (size_t)std::min(most, 2 * extra * (double)decoders / (share * plain)) : 0;
    }

    // Whether ask `q`'s drafts kept at its server-wide record would pay in a pass of `decoders` priced by `c`.
    static bool record_pays(const PassCost& c, size_t decoders, const Ask& q, uint8_t chained, size_t waiting) {
        if (!q.prior || !q.cap) return false;
        std::vector<std::vector<double>> keeps(1, std::vector<double>(q.cap));
        for (size_t j = 0; j < q.cap; ++j) keeps[0][j] = q.prior->keeps(j, *q.prior);
        std::vector<size_t> takes;
        const std::vector<uint8_t> ch{chained};
        draft_depths(c, decoders, keeps, takes, &ch, waiting);
        return takes[0] > 0;
    }

    void record_cell(std::vector<Cell>& cells, size_t idx, double ms) {
        if (!(ms > 0.0)) return;
        if (cells.size() <= idx) cells.resize(idx + 1);
        Cell& c = cells[idx];
        const size_t prev_at = c.at;
        c.at = passes_;
        if (c.seen++ == 0) return;
        if (c.n > 0 && passes_ - prev_at >= kStale) c.n = 0;
        c.hist[c.n++ % kCellHist] = ms;
        const size_t len = std::min(c.n, kCellHist);
        double tmp[kCellHist];
        for (size_t i = 0; i < len; ++i) {
            double v = c.hist[i];
            size_t j = i;
            while (j > 0 && tmp[j - 1] > v) tmp[j] = tmp[j - 1], --j;
            tmp[j] = v;
        }
        const double med = tmp[(len - 1) / 2];
        c.ms = c.ms > 0.0 && ms < c.ms ? ms : med;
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
        // Drop narrower cells not strictly below a wider measured one (early stalls) so a noisy narrow cell never flattens or inverts the curve.
        std::vector<size_t> mono;
        for (size_t i = measured.size(); i-- > 0;)
            if (mono.empty() || verify_src[measured[i]].ms < verify_src[mono.back()].ms) mono.push_back(measured[i]);
        std::reverse(mono.begin(), mono.end());
        measured.swap(mono);
        std::vector<double> eff(measured.size());
        for (size_t i = 0; i < measured.size(); ++i) eff[i] = std::max(verify_src[measured[i]].ms, plain_src[1].ms);
        const size_t lo = measured.front(), hi = measured.back();
        const size_t below = measured.size() > 1 ? measured[measured.size() - 2] : 1;
        const double below_ms = measured.size() > 1 ? eff[eff.size() - 2] : plain_src[1].ms;
        c.row_ms = hi > below ? std::max(0.0, (eff.back() - below_ms) / (double)(hi - below)) : 0.0;
        for (size_t r = 2, m = 0; r < c.rows_ms.size(); ++r) {
            while (m + 1 < measured.size() && measured[m + 1] <= r) ++m;
            const size_t a = measured[m];
            if (r < lo && interpolate_below)
                c.rows_ms[r] = plain_src[1].ms + (eff.front() - plain_src[1].ms) * (double)(r - 1) / (double)(lo - 1);
            else if (r <= lo) c.rows_ms[r] = eff.front();
            else if (r >= hi) c.rows_ms[r] = eff.back() + c.row_ms * (double)(r - hi);
            else {
                const size_t b = measured[m + 1];
                c.rows_ms[r] = eff[m] + (eff[m + 1] - eff[m]) * (double)(r - a) / (double)(b - a);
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
                if (!have_cell && (*overlay)[r] > 0) c.rows_ms[r] = server_ms((*overlay)[r], r > 1);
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

    double server_ms(double stage_ms, bool verify) const { return times_.server_ms(stage_ms, verify); }

    PassCost multi_cost(size_t decoders, double stall, const std::vector<double>* overlay, double plain_stage_ms, bool block) const {
        PassCost c = times_.cost(block);
        c.step_ms *= 1.0 + stall;
        c.step_row_ms *= 1.0 + stall;
        const bool has_plain = plain_stage_ms > 0 || times_.plain_ms(decoders) > 0;
        if (overlay && !overlay->empty() && !has_clock()) {
            c.rows_ms.resize(overlay->size(), 0.0);
            const size_t from_r = has_plain ? decoders + 1 : 0;
            for (size_t r = from_r; r < overlay->size(); ++r) c.rows_ms[r] = server_ms((*overlay)[r], plain_stage_ms > 0);
            c.plain_ms = server_ms(plain_stage_ms, false);
        }
        double at0 = 0, slope = 0;
        if (const double plain = times_.plain_ms(decoders); plain > 0 && times_.extra(decoders, at0, slope)) {
            // Verifies have been measured against plain passes, so a width without a price of its own is priced by what they took past them.
            c.plain_ms = plain;
            c.row_ms = slope;
            c.base_ms = plain + at0 - slope * (double)decoders;
            c.known = true;
            return c;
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
                     const std::vector<double>* overlay, FillKeeps&& fill_keeps, size_t waiting) {
        Acceptance& a = q.record->drafting();
        if (!q.cap) return;
        size_t reach_cap = 0, narrow = 0;
        const PassCost c = single_cost(q.cap, q.chained, q.step_chained, stall, overlay, reach_cap, narrow);
        if (!c.known) {
            // Flat-cost history and block chains learn at kLearn; step-chained drafters whose chain scales with depth learn at kStepLearn (3 -> 6 -> 12 -> 24).
            takes[0] = std::min(q.cap, q.step_chained ? kStepLearn : kLearn);
            fill_keeps(0, takes[0]);
            return;
        }
        const size_t k = reach_cap;
        if (!k) return;
        if (a.probing()) {
            // A block chain's cost is flat across its block, so it probes at kLearn; step-chained and history drafts probe at kExplore.
            takes[0] = std::min(k, q.chained && !q.step_chained ? kLearn : kExplore);
            fill_keeps(0, takes[0]);
            return;
        }
        fill_keeps(0, k);
        std::vector<uint8_t> ch{uint8_t(q.chained ? 1 : 0)};
        draft_depths(c, 1, keeps, takes, &ch, waiting);
        const size_t paid_take = takes[0];
        takes[0] = std::min(takes[0], a.window());
        if (a.tries() < kPriced) takes[0] = std::max(takes[0], std::min(k, kExplore));
        std::vector<Cell>& cells = q.chained && has_verify_cells(coupled_cells_) ? coupled_cells_ : pass_cells_;
        // A width left behind after slow first passes is taken once more after kStale passes, clearing its window so old spikes do not stick.
        if (takes[0] && takes[0] < std::min(k, a.window())) {
            if (Cell* up = takes[0] + 2 < cells.size() ? &cells[takes[0] + 2] : nullptr; up && up->ms > 0 && passes_ - up->at >= kStale)
                up->n = 0, up->at = passes_, ++takes[0];
        }
        // Confirm a single-sample explore cell once before resting a drafter whose first draft keeps well, so one startup stall cannot force a rest.
        if (!takes[0] && a.keeps(0) >= 0.5) {
            const size_t probe_k = std::min(k, kExplore);
            if (probe_k && probe_k + 1 < cells.size() && cells[probe_k + 1].n == 1) {
                a.measuring(true);
                takes[0] = probe_k;
                return;
            }
        }
        // The take where widths narrower than any measured verify are priced on the line from the plain step to the narrowest one, not at its cost.
        const auto line_take = [&]() {
            PassCost line = c;
            const double wide_ms = pass_ms(c, narrow + 1);
            for (size_t r = 2; r <= narrow && r < line.rows_ms.size(); ++r)
                line.rows_ms[r] = c.rows_ms[1] + (wide_ms - c.rows_ms[1]) * (double)(r - 1) / (double)narrow;
            std::vector<size_t> probe;
            draft_depths(line, 1, keeps, probe, &ch);
            return probe[0];
        };
        if (!takes[0] && narrow > 1 && !a.has_paid()) {
            if (line_take() || (q.step_chained && a.keeps(0) >= 0.5)) {
                a.measuring(true);
                takes[0] = std::min(k, narrow / 2);
                return;
            }
        } else if (takes[0] && narrow > 1) {
            // A narrower width that line says pays better is verified once to measure it, so its price comes from its own pass and not from the narrowest measured verify.
            const size_t t = line_take();
            if (t && t < narrow && t < takes[0]) a.measuring(true), takes[0] = t;
        }
        if (paid_take) a.paid();
        // A source rests the span first, so a few misses on a cold start or on text hard for a few tokens cost no long rest; the probe share holds once that rest's probes did not pay either.
        else if (!takes[0]) a.unpaid(a.after_rest() ? probe_rest(c, 1, q.chained) : 0, 1 + waiting);
    }

    bool priced_ = true;
    size_t plain_due_ = 0, since_plain_ = 0, passes_ = 0;
    std::vector<size_t> chain_seen_;
    double unfed_ms_ = 0;   // what unfed plain passes took past the fed ones since the last verify (unfed)
    Clock clock_;
    std::vector<Cell> pass_cells_, chain_cells_, coupled_cells_;   // one request's, by rows or chain steps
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
