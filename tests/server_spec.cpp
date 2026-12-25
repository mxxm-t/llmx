// Drafting in the scheduler (docs/SPECULATIVE.md, section 3): requests that verify drafts beside each other give, token for token, the ids and log-probabilities they give alone without drafts.
// The models, placements and request kinds it runs over are listed under `server-spec` in docs/TESTS.md.
#include <iostream>
#include <cmath>
#include <cstring>
#include <array>
#include <atomic>
#include <numeric>
#include <chrono>
#include <functional>
#include <limits>
#include <thread>

#include "server_harness.hpp"
#include "inference/load.hpp"
#include "qwen4exp_mtp_fixture.hpp"
#include "tiny_qwen.hpp"
#include "device_absent.hpp"

namespace {

constexpr size_t kDraftMax = 3;

// A CPU backend whose decode kernels hold 16 columns, so a pass of several decoding requests has columns to spare for their drafts.
struct Wide : backend::CpuBackend {
    Wide() { set_threads(1); }
    size_t decode_columns() const override { return 16; }
};

struct FlashRerunFault {
    std::atomic<bool> armed{false}, threw{false}, retrying{false};
    std::atomic<size_t> marked_ple_replays{0}, marked_gdn_completions{0}, retry_ple_replays{0};
};

// Fails GDN only after the marked rerun has replayed PLE's stateful convolution.
struct FlashRerunFailingWide : Wide {
    std::shared_ptr<FlashRerunFault> fault;
    bool fail_member = false, ple_after_mark = false;
    bool unordered_on = false;
    FlashRerunFailingWide(std::shared_ptr<FlashRerunFault> f, bool member) : fault(std::move(f)), fail_member(member) {}
    void unordered(bool on) override { unordered_on = on; }
    backend::ConvDone depthwise_conv_items(const backend::ConvRows* items, size_t n, size_t layer, const backend::StateView* views, size_t n_views, const backend::ConvKv* kv) override {
        const backend::ConvDone posts = backend::CpuBackend::depthwise_conv_items(items, n, layer, views, n_views, kv);
        if (fault->armed.load()) { ple_after_mark = true; ++fault->marked_ple_replays; }
        if (fault->retrying.load()) ++fault->retry_ple_replays;
        return posts;
    }
    void gated_delta_rule(backend::Slice out, backend::CSlice qkv, backend::CSlice alpha, backend::CSlice b,
                          backend::CSlice a, backend::CSlice dt_bias, size_t layer,
                          const backend::StateView* views, size_t n_views, float decay_floor) override {
        if (fault->armed.load() && fail_member && ple_after_mark) {
            fault->armed.store(false);
            fault->threw.store(true);
            throw std::runtime_error("injected Flash GDN rerun failure");
        }
        backend::CpuBackend::gated_delta_rule(out, qkv, alpha, b, a, dt_bias, layer, views, n_views, decay_floor);
        if (fault->armed.load()) ++fault->marked_gdn_completions;
    }
};

std::vector<backend::BackendPtr> wide(size_t n) {
    std::vector<backend::BackendPtr> v;
    for (size_t i = 0; i < n; ++i) v.push_back(std::make_shared<Wide>());
    return v;
}

using MakeProposer = std::function<std::unique_ptr<infer::spec::Proposer>(infer::Model&)>;

size_t total(const std::vector<size_t>& v) { return std::accumulate(v.begin(), v.end(), size_t(0)); }

// Each request alone on a fresh model without drafts, then alone with them, then all at once with them: every reply its reply alone, and drafts fed and kept, which a scheduler `priced` by its passes' timing need not feed.
void against_alone(const Make& plain, const Make& drafting, const MakeProposer& proposer, const bpe::Tokenizer& tok, size_t pool, size_t max_seqs,
                   size_t passes, const std::vector<Req>& reqs, const std::string& what, bool pauses = false, bool priced = false,
                   size_t draft_max = kDraftMax, server::Scheduler::Stats* counted = nullptr) {
    std::vector<Reply> alone;
    for (const Req& r : reqs) {
        auto model = plain(pool, 0);
        alone.push_back(serve(*model, tok, max_seqs, {{r}}, nullptr, passes).back());
    }
    for (size_t i = 0; i < reqs.size(); ++i) {
        auto model = drafting(pool, 0);
        auto p = proposer(*model);
        same(alone[i], serve(*model, tok, max_seqs, {{reqs[i]}}, nullptr, passes, 0, p.get(), draft_max, priced).back(),
             what + ", request " + std::to_string(i) + " alone with drafts");
    }
    auto model = drafting(pool, 0);
    auto p = proposer(*model);
    server::Scheduler::Stats stats;
    const std::vector<Reply> together = serve(*model, tok, max_seqs, {reqs}, &stats, passes, 0, p.get(), draft_max, priced);
    for (size_t i = 0; i < reqs.size(); ++i) same(alone[i], together[i], what + ", request " + std::to_string(i) + " beside the others with drafts");
    if (!pauses) {
        uint64_t prompt = 0;
        for (const Req& r : reqs) prompt += r.prompt.size();
        require(stats.prefilled_tokens == prompt - stats.prefix_tokens, what + ": verify or drafter rows counted as prompt work");
    }
    require(priced || (total(stats.drafted) > 0 && total(stats.kept) > 0),
            what + ": " + std::to_string(total(stats.drafted)) + " drafts fed and " + std::to_string(total(stats.kept)) + " kept");
    if (pauses) require(stats.pauses >= 1, what + ": nothing paused");
    if (counted) *counted = stats;
    std::cout << "server-spec: " << what << ": " << total(stats.kept) << " of " << total(stats.drafted) << " drafts kept, " << stats.pauses << " pauses" << std::endl;
}

// A timed scheduler (serve --timing) counts the thread's time in the drafters' chains and in the verifies' retracts apart from forming passes, and the reply is its reply without drafts.
void timed_phases(const Make& plain, const Make& drafting, const MakeProposer& proposer, const bpe::Tokenizer& tok, uint32_t vocab, const std::string& what) {
    const Req r{prompt_of(1, 40, vocab), 160};
    auto fresh = plain(1024, 0);
    const Reply want = serve(*fresh, tok, 3, {{r}}).back();
    auto model = drafting(1024, 0);
    auto p = proposer(*model);
    server::Scheduler sched(*model, tok, 3, 64, 0, true, 0, p.get(), kDraftMax, false);
    std::thread runner([&] { sched.run(); });
    server::Scheduler::Stats stats;
    try {
        same(want, drain(*sched.submit(r.prompt, params_of(r))), what);
        stats = sched.stats();
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    const server::Scheduler::Timing& t = stats.timing;
    require(stats.timed && total(stats.drafted) > 0, what + ": " + std::to_string(total(stats.drafted)) + " drafts fed under a timed scheduler");
    require(t.drafting_ms > 0 && t.settling_ms > 0 && t.assembly_ms >= 0,
            what + ": chains " + std::to_string(t.drafting_ms) + " ms, retracts " + std::to_string(t.settling_ms) + " ms, forming " + std::to_string(t.assembly_ms) + " ms");
    std::cout << "server-spec: " << what << ": chains " << t.drafting_ms << " ms, retracts " << t.settling_ms << " ms over " << t.rounds << " rounds" << std::endl;
}

// One reply drafting alone in steady state, between its 60th and 300th token, never stops the stages' recorders: marks, verifies' retracts and drafters' chains go to the stages' threads instead (docs/SERVER.md, the round).
void steady_holds(const Make& drafting, const MakeProposer& proposer, const bpe::Tokenizer& tok, uint32_t vocab, size_t passes, const std::string& what) {
    std::vector<uint32_t> prompt = prompt_of(21, 60, vocab);
    prompt.insert(prompt.end(), prompt.begin(), prompt.begin() + 30);
    auto model = drafting(4096, 0);
    auto p = proposer(*model);
    server::Scheduler sched(*model, tok, 2, 64, passes, false, 0, p.get(), kDraftMax, false);
    // The counters as the first pass retires whose history has reached the 60th and the 300th generated token, taken on the scheduler's thread, so the window follows the reply's positions however late its tokens are read.
    server::Scheduler::Stats early, late;
    bool at_early = false, at_late = false;
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        for (size_t e = 0; e < t.from.size(); ++e) {
            if (!at_early && t.from[e] >= prompt.size() + 60) early = sched.stats(), at_early = true;
            if (!at_late && t.from[e] >= prompt.size() + 300) late = sched.stats(), at_late = true;
        }
    };
    std::thread runner([&] { sched.run(); });
    size_t read = 0;
    try {
        auto r = sched.submit(prompt, params_of({prompt, 400}));
        // The reader starts once the reply has ended, as a reader starved on a slow machine does, so the window is held by the reply's positions and not by when its tokens are read.
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(120);
        while (sched.stats().finished == 0) {
            require(std::chrono::steady_clock::now() < until, what + ": the reply did not end in 120 seconds");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        server::Request::Token t;
        for (;;) {
            const auto got = r->next(t, server::Request::Clock::now() + std::chrono::seconds(120));
            if (got == server::Request::Next::end) break;
            require(got == server::Request::Next::id, what + ": a channel gave nothing for 120 seconds");
            ++read;
        }
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    require(read == 400 && at_early && at_late, what + ": " + std::to_string(read) + " tokens read, the window's ends " + (at_early ? "" : "not ") + "reached at 60 and " + (at_late ? "" : "not ") + "at 300");
    require(total(late.drafted) > total(early.drafted), what + ": " + std::to_string(total(late.drafted) - total(early.drafted)) + " drafts fed in steady state");
    require(late.holds == early.holds, what + ": " + std::to_string(late.holds - early.holds) + " holds of every recorder in steady drafting");
    std::cout << "server-spec: " << what << ": " << total(late.drafted) - total(early.drafted) << " drafts fed in steady state with no hold of the recorders" << std::endl;
}

// A wide CPU backend whose copy into a host slab throws once `armed` is set, the first such copy taking it.
struct SaveThrows : Wide {
    std::shared_ptr<std::atomic<bool>> armed, threw;
    SaveThrows(std::shared_ptr<std::atomic<bool>> a, std::shared_ptr<std::atomic<bool>> t) : armed(std::move(a)), threw(std::move(t)) {}
    void copy(backend::Buffer& dst, size_t dst_off, const backend::Buffer& src, size_t src_off, size_t bytes) override {
        bool expected = true;
        if (dst.size() == infer::Model::host_slab_bytes() && armed->compare_exchange_strong(expected, false)) {
            threw->store(true);
            throw std::runtime_error("injected save failure");
        }
        backend::CpuBackend::copy(dst, dst_off, src, src_off, bytes);
    }
};

// A drafting reply beside short requests on a pool their finished histories outgrow, so donors are copied to host memory while the reply drafts, over two CPU stages at two passes.
// The copies take no hold of the recorders and the reply is its reply alone; with a copy failing on its stage's thread, that copy alone is lost and every request still ends by its length.
void host_saves(const gguf::GGUFModel& file, const bpe::Tokenizer& tok, uint32_t vocab, bool failing) {
    auto armed = std::make_shared<std::atomic<bool>>(failing), threw = std::make_shared<std::atomic<bool>>(false);
    const auto backends = [&] {
        std::vector<backend::BackendPtr> v;
        for (size_t i = 0; i < 2; ++i) v.push_back(std::make_shared<SaveThrows>(armed, threw));
        return v;
    };
    const Make plain = on(file, [] { return cpus(2); });
    const Make drafting = on(file, backends, 8, 0, 4, kDraftMax + 1);
    std::vector<uint32_t> prompt = prompt_of(21, 60, vocab);
    prompt.insert(prompt.end(), prompt.begin(), prompt.begin() + 30);
    const Req reply{prompt, 400};
    Reply alone;
    {
        auto m = plain(1024, 0);
        alone = serve(*m, tok, 2, {{reply}}, nullptr, 2).back();
    }
    const std::string what = failing ? "host saves, one failing" : "host saves";
    auto model = drafting(1024, 0);
    infer::spec::Lookup lookup;
    server::Scheduler sched(*model, tok, 2, 64, 2, false, size_t(256) << 20, &lookup, kDraftMax, false);
    std::thread runner([&] { sched.run(); });
    server::Scheduler::Stats first, last;
    Reply got;
    try {
        auto r = sched.submit(reply.prompt, params_of(reply));
        for (uint32_t s = 0; s < 6; ++s) {
            const Req q{prompt_of(40 + s, 250, vocab), 4};
            auto h = sched.submit(q.prompt, params_of(q));
            collect(*h);
            require(h->finish() == "length", what + ": a short request ended " + h->finish() + " " + h->error());
            if (!s) first = sched.stats();
        }
        last = sched.stats();
        got = collect(*r);
        require(r->finish() == "length", what + ": the reply ended " + r->finish() + " " + r->error());
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    require(last.host_bytes_moved > first.host_bytes_moved, what + ": no donor was copied to host memory");
    require(last.holds == first.holds, what + ": " + std::to_string(last.holds - first.holds) + " holds of every recorder while donors were copied");
    require(threw->load() == failing, what + ": the injected failure " + (failing ? "did not happen" : "happened"));
    same(alone, got, what + ": the drafting reply beside the copies");
    std::cout << "server-spec: " << what << ": " << (last.host_bytes_moved - first.host_bytes_moved) / 1024 << " KiB copied to host memory with no hold of the recorders, the reply its reply alone" << std::endl;
}

// A proposer that stands behind lookup as a model drafter does and drafts the token after each history's last, which a reply seldom holds next.
struct Astray final : infer::spec::Proposer {
    uint32_t vocab = 0;
    void draft(infer::Sequence*, const std::vector<uint32_t>& h, size_t k, std::vector<uint32_t>& out, const infer::spec::ImageRows& = {}) override { out.assign(k, (h.back() + 1) % vocab); }
    bool after_lookup() const override { return true; }
    bool on_device() const override { return false; }
};

// A proposer whose chain takes its longest ask's rows, k and one anchor row a chain, for every ask, as DSpine's does (Model::draft_begin), and throws where an ask's history leaves the model too few positions for them.
// It drafts each request's reply alone, so every draft is kept and both requests ask for as many as their room allows.
struct LongestRows final : infer::spec::Proposer {
    const infer::Model& model;
    std::vector<std::pair<std::vector<uint32_t>, Reply>> replies;   // each request's prompt and its reply alone
    mutable size_t cut = 0;   // fits that gave fewer drafts than asked, which only the scheduler's check of an asker's room against the chain asks for
    explicit LongestRows(const infer::Model& m) : model(m) {}
    void draft(infer::Sequence*, const std::vector<uint32_t>& h, size_t k, std::vector<uint32_t>& out, const infer::spec::ImageRows& = {}) override {
        out.assign(k, 0);
        for (const auto& [prompt, reply] : replies)
            if (h.size() >= prompt.size() && std::equal(prompt.begin(), prompt.end(), h.begin()))
                for (size_t j = 0, at = h.size() - prompt.size(); j < k && at + j < reply.size(); ++j) out[j] = reply[at + j].id;
    }
    void draft_all(Ask* asks, size_t n) override {
        size_t longest = 0;
        for (size_t i = 0; i < n; ++i) longest = std::max(longest, asks[i].k);
        for (size_t i = 0; i < n; ++i)
            if (asks[i].k && longest + 1 > model.positions() - std::min(model.positions(), asks[i].seq->length()))
                throw std::runtime_error("context length exceeded (" + std::to_string(model.positions()) + " tokens)");
        infer::spec::Proposer::draft_all(asks, n);
    }
    bool on_device() const override { return false; }
    size_t fit(size_t k, size_t left) const override {
        size_t f = k;
        while (f && f + 1 > left) --f;
        cut += f < k;
        return f;
    }
};

// A request whose reply runs to the last of the model's positions beside one with room: with two tokens left it asks one draft, and a chain of the other's three would not fit its history.
// The scheduler leaves it out of the chain in those passes, so no draft fails and both replies are their replies alone.
void chain_room(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a reply to the end of the positions beside one with room, a chain of the longest ask's rows";
    const Make plain = on(weights, [] { return cpus(1); });
    const Make drafting = on(weights, [] { return wide(1); }, 8, 0, 4, kDraftMax + 1);
    const size_t pool = 8192;
    const size_t positions = drafting(pool, 0)->positions();
    require(positions > 64 && positions <= 4096, what + ": the model holds " + std::to_string(positions) + " positions");
    const std::vector<Req> reqs{{prompt_of(7, positions - 23, vocab), 23}, {prompt_of(9, 30, vocab), 120}};
    std::vector<Reply> alone;
    for (const Req& r : reqs) {
        auto model = plain(pool, 0);
        alone.push_back(serve(*model, tok, 2, {{r}}, nullptr, 1).back());
    }
    auto model = drafting(pool, static_cast<int>(reqs[0].prompt.size() + reqs[1].prompt.size()));
    LongestRows proposer(*model);
    for (size_t i = 0; i < reqs.size(); ++i) proposer.replies.emplace_back(reqs[i].prompt, alone[i]);
    server::Scheduler::Stats stats;
    // One ubatch holds both prompts, so both decode together from the second pass and no price or timing decides who is in a pass.
    const std::vector<Reply> got = serve(*model, tok, 2, {reqs}, &stats, 1, 0, &proposer, kDraftMax);
    for (size_t i = 0; i < reqs.size(); ++i) same(alone[i], got[i], what + ", request " + std::to_string(i));
    require(stats.draft_failures == 0, what + ": " + std::to_string(stats.draft_failures) + " drafts failed");
    require(total(stats.kept) > 0 && proposer.cut > 0, what + ": " + std::to_string(total(stats.kept)) + " drafts kept, " + std::to_string(proposer.cut) + " asks left out of a chain");
    std::cout << "server-spec: " << what << ": " << total(stats.kept) << " of " << total(stats.drafted) << " drafts kept, " << proposer.cut << " asks left out of a chain" << std::endl;
}

// Lookup ahead of a proposer in the scheduler (docs/SPECULATIVE.md, section 8): greedy replies that come to repeat themselves draft their own continuation, the proposer drafting for the others in the same passes, each reply its own alone.
void own_history(const Make& plain, const Make& drafting, const bpe::Tokenizer& tok, uint32_t vocab, size_t stages, const std::string& what) {
    const MakeProposer astray = [vocab](infer::Model&) {
        auto p = std::make_unique<Astray>();
        p->vocab = vocab;
        return p;
    };
    std::vector<Req> reqs;
    for (uint32_t seed : {3u, 4u, 5u}) reqs.push_back({prompt_of(seed, 40, vocab), 300});
    reqs.push_back({prompt_of(6, 40, vocab), 300, "", 0.8f, 7});
    server::Scheduler::Stats stats;
    against_alone(plain, drafting, astray, tok, 4096, 4, stages, reqs, what, false, false, kDraftMax, &stats);
    const size_t own = total(stats.own_drafted), kept = total(stats.own_kept);
    require(kept * 2 > own && kept >= 100, what + ": " + std::to_string(kept) + " of " + std::to_string(own) + " drafts of the replies' own continuations kept");
    require(total(stats.drafted) > own && total(stats.kept) >= kept, what + ": the proposer drafted nothing beside them, " + std::to_string(total(stats.drafted)) + " drafts fed in all");
    std::cout << "server-spec: " << what << ": " << kept << " of " << own << " drafts of the replies' own continuations kept, " << total(stats.drafted) - own << " of the proposer's fed" << std::endl;
}

// A proposer behind lookup that drafts the next token of one request's reply alone and then tokens after it the reply seldom holds, so that request keeps one draft a verify and never rests.
struct FirstRight final : infer::spec::Proposer {
    std::vector<uint32_t> prompt;
    Reply reply;
    uint32_t vocab = 0;
    void draft(infer::Sequence*, const std::vector<uint32_t>& h, size_t k, std::vector<uint32_t>& out, const infer::spec::ImageRows& = {}) override {
        const bool known = h.size() >= prompt.size() && std::equal(prompt.begin(), prompt.end(), h.begin()) && h.size() - prompt.size() < reply.size();
        out.assign(1, known ? reply[h.size() - prompt.size()].id : (h.back() + 1) % vocab);
        while (out.size() < k) out.push_back((out.back() + 1) % vocab);
    }
    bool after_lookup() const override { return true; }
    bool on_device() const override { return false; }
};

// Two decoders in every pass on 16 decode columns leave 14 for drafts: sampled A, admitted first, keeps one draft of its proposer's a verify, and greedy B comes to repeat itself and drafts its own continuation.
// The columns go to the likelier kept drafts, so B keeps beside A at least four fifths of the drafts it keeps alone, and both replies are their replies alone.
void columns_to_likelier(const Make& plain, const Make& drafting, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "draft columns to the likelier kept drafts";
    const Req a{prompt_of(6, 40, vocab), 300, "", 0.8f, 7}, b{prompt_of(3, 40, vocab), 300};
    std::vector<Reply> alone;
    for (const Req& r : {a, b}) {
        auto model = plain(4096, 0);
        alone.push_back(serve(*model, tok, 2, {{r}}).back());
    }
    FirstRight proposer;
    proposer.prompt = a.prompt;
    proposer.reply = alone[0];
    proposer.vocab = vocab;
    server::Scheduler::Stats solo, both;
    {
        auto model = drafting(4096, 0);
        same(alone[1], serve(*model, tok, 2, {{b}}, &solo, 1, 0, &proposer, 14).back(), what + ", B alone");
    }
    auto model = drafting(4096, 0);
    const std::vector<Reply> got = serve(*model, tok, 2, {{a, b}}, &both, 1, 0, &proposer, 14);
    same(alone[0], got[0], what + ", A beside B");
    same(alone[1], got[1], what + ", B beside A");
    const size_t own_solo = total(solo.own_kept), own_both = total(both.own_kept), a_kept = total(both.kept) - own_both;
    require(own_solo >= 100, what + ": B alone kept " + std::to_string(own_solo) + " drafts of its own continuation");
    require(a_kept > 0, what + ": A kept none of its proposer's drafts");
    require(own_both * 5 >= own_solo * 4, what + ": B kept " + std::to_string(own_both) + " drafts beside A against " + std::to_string(own_solo) + " alone");
    std::cout << "server-spec: " << what << ": B kept " << own_both << " of its own drafts beside A against " << own_solo << " alone, A kept " << a_kept << std::endl;
}

// A host proposer that drafts the next tokens of one request's reply alone, so its verifies keep every draft.
struct Oracle final : infer::spec::Proposer {
    std::vector<uint32_t> prompt;
    Reply reply;
    void draft(infer::Sequence*, const std::vector<uint32_t>& h, size_t k, std::vector<uint32_t>& out, const infer::spec::ImageRows& = {}) override {
        out.clear();
        if (h.size() < prompt.size() || !std::equal(prompt.begin(), prompt.end(), h.begin())) return;
        for (size_t i = h.size() - prompt.size(); i < reply.size() && out.size() < k; ++i) out.push_back(reply[i].id);
    }
    bool on_device() const override { return false; }
};

// One request at --draft-max 127 on marks of 64 rows: a draft longer than a pass verifies goes on in the next pass after one that kept every draft, so drafts past the 63rd are fed and kept, and the reply is its reply alone.
void long_draft(const Make& plain, const Make& drafting, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "Q8_0 with a host proposer at 127 drafts over passes of 63";
    const Req r{prompt_of(3, 40, vocab), 300};
    Oracle proposer;
    proposer.prompt = r.prompt;
    {
        auto model = plain(4096, 0);
        proposer.reply = serve(*model, tok, 1, {{r}}).back();
    }
    require(proposer.reply.size() > 128, what + ": the reply alone has " + std::to_string(proposer.reply.size()) + " tokens");
    server::Scheduler::Stats stats;
    auto model = drafting(4096, 0);
    same(proposer.reply, serve(*model, tok, 1, {{r}}, &stats, 1, 0, &proposer, 127).back(), what);
    const size_t past = stats.kept.size() > 63 ? std::accumulate(stats.kept.begin() + 63, stats.kept.end(), size_t(0)) : 0;
    require(stats.drafted.size() > 63 && past > 0, what + ": drafts fed to position " + std::to_string(stats.drafted.size()) + ", " + std::to_string(past) + " kept past the 63rd");
    std::cout << "server-spec: " << what << ": " << total(stats.kept) << " of " << total(stats.drafted) << " drafts kept, " << past << " past the 63rd" << std::endl;
}

// A host proposer that drafts the next tokens of each of several requests' replies, so every verify keeps every draft.
struct Oracles final : infer::spec::Proposer {
    std::vector<Oracle> of;
    void draft(infer::Sequence* seq, const std::vector<uint32_t>& h, size_t k, std::vector<uint32_t>& out, const infer::spec::ImageRows& images = {}) override {
        out.clear();
        for (size_t i = 0; i < of.size() && out.empty(); ++i) of[i].draft(seq, h, k, out, images);
    }
    bool on_device() const override { return false; }
};

// Requests decoding at once draft on a backend whose kernels read the weights once a row (Backend::decode_columns 1, the CPU's and ROCm's), where their drafts are right: most of their tokens are kept drafts.
// A request alone in a pass drafts there either way, so `n` requests of one length keep few drafts where only such passes draft.
void several_draft(const Make& plain, const Make& drafting, const bpe::Tokenizer& tok, uint32_t vocab, size_t n) {
    const std::string what = "Q8_0, " + std::to_string(n) + " requests drafting at once on one decode column";
    std::vector<Req> reqs;
    Oracles proposer;
    size_t tokens = 0;
    for (size_t i = 0; i < n; ++i) {
        reqs.push_back({prompt_of((uint32_t)(20 + i), 40, vocab), 100});
        auto model = plain(4096, 0);
        Oracle o;
        o.prompt = reqs[i].prompt;
        o.reply = serve(*model, tok, n, {{reqs[i]}}, nullptr, 1).back();
        tokens += o.reply.size();
        proposer.of.push_back(std::move(o));
    }
    server::Scheduler::Stats stats;
    auto model = drafting(4096, 0);
    const std::vector<Reply> got = serve(*model, tok, n, {reqs}, &stats, 1, 0, &proposer, kDraftMax);
    for (size_t i = 0; i < n; ++i) same(proposer.of[i].reply, got[i], what + ", request " + std::to_string(i));
    require(total(stats.kept) * 2 > tokens, what + ": " + std::to_string(total(stats.kept)) + " drafts kept of " + std::to_string(tokens) + " tokens");
    std::cout << "server-spec: " << what << ": " << total(stats.kept) << " of " << total(stats.drafted) << " drafts kept in " << tokens << " tokens" << std::endl;
}

// A wide CPU backend that runs `hook` as the model submits its work (Hooked), so a case acts while a pass is in flight.
struct WideHooked : Hooked {
    WideHooked() { set_threads(1); }
    size_t decode_columns() const override { return 16; }
};

// A request cancelled while its pass is in flight, at each of several submissions so some cancels find a verify, ends cancelled with its history back at its last pick.
// A request after it gives its reply on a fresh model without drafts, and every block comes back.
void cancelled_in_flight(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab, const MakeProposer& proposer, bool drafter,
                         size_t states, const std::string& what) {
    const Req v{prompt_of(1, 40, vocab), 300}, after{prompt_of(2, 30, vocab), 40};
    auto fresh = on(weights, [] { return cpus(1); }, states)(1024, 0);
    const Reply want = serve(*fresh, tok, 3, {{after}}).back();
    for (size_t at = 12; at < 20; ++at) {
        const std::string case_what = what + ", cancelled at submission " + std::to_string(at);
        auto device = std::make_shared<WideHooked>();
        auto model = on(weights, [device] { return std::vector<backend::BackendPtr>{device}; }, states, 0, 4, kDraftMax + 1, drafter)(1024, 0);
        auto p = proposer(*model);
        server::Scheduler sched(*model, tok, 3, 64, 0, false, 0, p.get(), kDraftMax, false);
        std::shared_ptr<server::Request> hv = sched.submit(v.prompt, params_of(v));
        size_t submits = 0;
        device->hook = [&submits, &hv, at] { if (++submits == at) hv->cancel(); };
        std::thread runner([&] { sched.run(); });
        try {
            collect(*hv);
            require(hv->finish() == "cancel", case_what + ": it ended with " + hv->finish());
            device->hook = nullptr;
            same(want, drain(*sched.submit(after.prompt, params_of(after))), case_what + ": the request after it");
            ledger(sched.stats(), *model, case_what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        whole_pool_free(*model, 1024, vocab, case_what);
    }
}

// Greedy and sampled, capped and uncapped, and one ended by a stop string its reply alone holds.
std::vector<Req> requests(const Make& plain, const bpe::Tokenizer& tok, uint32_t vocab) {
    std::vector<Req> reqs = {{prompt_of(1, 40, vocab), 160}, {prompt_of(2, 9, vocab), 120, "", 0.8f, 7}, {prompt_of(3, 23, vocab), 0}};
    Req stopped{prompt_of(4, 30, vocab), 140};
    auto model = plain(1024, 0);
    const Reply reply = serve(*model, tok, 4, {{stopped}}).back();
    std::vector<uint32_t> ids;
    for (const auto& t : reply) ids.push_back(t.id);
    stopped.stop = stop_at(tok, ids, 90);
    reqs.push_back(stopped);
    return reqs;
}

// A request resumed by a fork of its whole history drafts nothing until a pass has fed it, and nobody ends with an error (docs/SPECULATIVE.md, section 3).
// Two uncapped requests on 4096 tokens with a host tier take turns, each resumed from a copy promoted from host memory, the second submitted at the first's sampled pass `at`; nothing is recomputed, on a whole block or inside one.
void resumed_by_fork(const Make& plain, const Make& drafting, const MakeProposer& proposer, const bpe::Tokenizer& tok, uint32_t vocab, size_t at, const std::string& what) {
    const Req a{prompt_of(1, 2306, vocab)}, b{prompt_of(2, 641, vocab)};
    std::vector<Reply> alone;
    for (const Req& r : {a, b}) {
        auto model = plain(4096, 0);
        alone.push_back(serve(*model, tok, 4, {{r}}).back());
    }
    auto model = drafting(4096, 0);
    auto p = proposer(*model);
    server::Scheduler sched(*model, tok, 4, 64, 0, false, size_t(1) << 28, p.get(), kDraftMax, false);
    std::mutex m;
    std::shared_ptr<server::Request> ha, hb;
    size_t sampled = 0;
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        std::lock_guard<std::mutex> lock(m);
        for (size_t i = 0; i < t.requests.size(); ++i)
            if (t.requests[i] == ha.get() && t.want[i] && ++sampled == at) hb = sched.submit(b.prompt, params_of(b));
    };
    {
        std::lock_guard<std::mutex> lock(m);
        ha = sched.submit(a.prompt, params_of(a));
    }
    std::thread runner([&] { sched.run(); });
    Reply got_a, got_b;
    std::string end_a, end_b;
    server::Scheduler::Stats stats;
    try {
        got_a = collect(*ha);
        {
            std::lock_guard<std::mutex> lock(m);
            require(hb != nullptr, what + ": the first request ended before its sampled pass " + std::to_string(at));
        }
        got_b = collect(*hb);
        end_a = ha->finish() + " " + ha->error();
        end_b = hb->finish() + " " + hb->error();
        stats = sched.stats();
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    require(end_a == "length " && end_b == "length ", what + ": the requests ended with \"" + end_a + "\" and \"" + end_b + "\", against the pool's end for both");
    same(alone[0], got_a, what + ", the request that ran to the pool's end");
    same(alone[1], got_b, what + ", the request paused beside it");
    require(stats.pauses >= 1 && stats.host_hits >= 1 && stats.recomputed == 0,
            what + ": " + std::to_string(stats.pauses) + " pauses, " + std::to_string(stats.host_hits) + " promotions from host memory and " + std::to_string(stats.recomputed) + " tokens recomputed, against one at least of each and none");
    std::cout << "server-spec: " << what << ": " << total(stats.kept) << " of " << total(stats.drafted) << " drafts kept" << std::endl;
}

// A request drafts while another waits for room, and not while one waits for a seat (docs/SPECULATIVE.md, section 3).
// Queued for room, the drafts fed are those the two feed each alone; queued for the one seat, the first feeds none; every reply is the request's reply alone.
void drafts_while_one_waits(const Make& plain, const Make& drafting, const MakeProposer& proposer, const bpe::Tokenizer& tok, uint32_t vocab, const std::string& what) {
    std::vector<Req> reqs;
    for (uint32_t r = 0; r < 2; ++r) {
        std::vector<uint32_t> prompt = prompt_of(20 + r, 80, vocab);
        prompt.insert(prompt.end(), {prompt[0], prompt[1], prompt[2]});
        reqs.push_back({prompt, 60});
    }
    reqs.push_back({prompt_of(22, 900, vocab), 20});
    std::vector<Reply> alone;
    std::vector<size_t> fed;
    for (const Req& r : reqs) {
        auto model = plain(1024, 0);
        alone.push_back(serve(*model, tok, 2, {{r}}).back());
        auto with = drafting(1024, 0);
        auto p = proposer(*with);
        server::Scheduler::Stats stats;
        same(alone.back(), serve(*with, tok, 2, {{r}}, &stats, 0, 0, p.get(), kDraftMax, false).back(), what + ", a request alone with drafts");
        fed.push_back(total(stats.drafted));
    }
    require(fed[0] > 0 && fed[1] > 0, what + ": lookup found no draft for the requests alone");
    const auto together = [&](size_t seats, const std::vector<size_t>& which, size_t want, const std::string& name) {
        auto model = drafting(1024, 0);
        auto p = proposer(*model);
        server::Scheduler::Stats stats;
        std::vector<Req> wave;
        for (size_t i : which) wave.push_back(reqs[i]);
        const std::vector<Reply> got = serve(*model, tok, seats, {wave}, &stats, 0, 0, p.get(), kDraftMax, false);
        for (size_t i = 0; i < which.size(); ++i) same(alone[which[i]], got[i], what + ", " + name + ", request " + std::to_string(i));
        require(total(stats.drafted) == want, what + ", " + name + ": " + std::to_string(total(stats.drafted)) + " drafts fed, against " + std::to_string(want));
    };
    together(2, {0, 2}, fed[0] + fed[2], "a request queued for room");
    together(1, {0, 1}, fed[1], "a request queued for the one seat");
    std::cout << "server-spec: " << what << ": " << fed[0] << " drafts fed beside a request waiting for room, none beside one waiting for the seat" << std::endl;
}

// Delegates every draft unchanged and witnesses that simultaneous requests reach the model's batched drafter.
struct FlashDrafts final : infer::spec::Proposer {
    infer::spec::Embedded embedded;
    bool batched = false;
    size_t begun = 0;   // chains begun for the head stage's thread
    std::function<void(const Ask*, size_t)> queued;   // called on the scheduler's thread with the asks of a chain just begun
    explicit FlashDrafts(infer::Model& model) : embedded(model) {}
    void draft(infer::Sequence* seq, const std::vector<uint32_t>& history, size_t k, std::vector<uint32_t>& out, const infer::spec::ImageRows& = {}) override {
        embedded.draft(seq, history, k, out);
    }
    void draft_all(Ask* asks, size_t n) override {
        batched = batched || n > 1;
        embedded.draft_all(asks, n);
    }
    std::unique_ptr<infer::Model::Chain> begin_all(Ask* asks, size_t n) override {
        batched = batched || n > 1;
        ++begun;
        auto chain = embedded.begin_all(asks, n);
        if (chain && queued) queued(asks, n);
        return chain;
    }
    bool on_head() const override { return embedded.on_head(); }
};

// Public sidecar loading and real scheduler verifies share the native Flash fixture, without an HTTP transport claim.
void flash_sidecar(bool split, int compression, int layout, const std::vector<std::string>& devices, size_t passes = 0) {
    const bool grouped = devices.size() > 1;
    flash_mtp::Fixture fixture(split, compression, grouped);
    fixture.c.context_length = 512;
    // Positive random A makes the original short fixture overflow after 73 rows; long server histories need genuine decay.
    auto& decay = fixture.data.at("blk.0.ssm_a");
    std::fill(decay.begin(), decay.end(), -0.5f);
    auto [target, side] = flash_mtp::headers(fixture, layout);
    std::map<std::string, std::vector<float>> private_data;
    if (layout == 2) private_data = flash_mtp::private_globals(fixture, side);
    flash_mtp::Files files(fixture, std::move(target), std::move(side), private_data);
    std::vector<backend::BackendPtr> selected;
    if (std::any_of(devices.begin(), devices.end(), [](const std::string& name) { return name != "cpu"; }))
        for (const auto& name : devices) selected.push_back(name == "cpu" ? std::make_shared<Wide>() : backend::make_backend(name));
    const auto load = [&](bool paired) {
        infer::ModelOptions options;
        options.kv_tokens = 1024; options.state_slots = 3; options.checkpoint_slots = 3;
        options.mark_slots = 3; options.mark_rows = kDraftMax + 1;
        infer::PlacementRequest request;
        request.dtype = backend::Dtype::f32;
        request.width = grouped ? 2 : 1;
        if (grouped) {
            request.names = devices;
            request.shares.assign(devices.size() / 2, 1);
        }
        auto loaded = infer::load_model(files.target_path, selected.empty() ? wide(devices.size()) : selected, request, options, {},
                                        infer::LoadMode::mapped, paired ? files.side_path : "");
        if (grouped) {
            require(loaded->model->stage_count() == devices.size() / 2, "Flash public loader stage count");
            for (size_t stage = 0; stage < loaded->model->stage_count(); ++stage)
                require(loaded->model->stage_grouped(stage), "Flash public loader tensor-group stage");
        }
        return loaded;
    };
    std::string where;
    for (const auto& name : devices) where += (where.empty() ? "" : ",") + name;
    const std::string what = "Flash " + std::string(split ? "split QSA" : "fused dense") + (layout == 1 ? " shared" : " private") +
                             " on " + where + " width=" + std::to_string(grouped ? 2 : 1) + " stages=" + std::to_string(grouped ? devices.size() / 2 : 1);
    const std::vector<Req> reqs{{prompt_of(1, 151, flash_mtp::V), 27}, {prompt_of(3, 137, flash_mtp::V), 19, "", 0.8f, 7}};
    std::vector<Reply> wants;
    for (const auto& req : reqs) {
        auto plain = load(false);
        wants.push_back(serve(*plain->model, *plain->tok, 2, {{req}}, nullptr, passes).back());
        for (const auto& token : wants.back()) {
            require(std::isfinite(token.logprob), what + ": nonfinite target logprob");
            for (const auto& top : token.top) require(std::isfinite(top.logprob), what + ": nonfinite top logprob");
        }
        auto off = load(true);
        require(off->drafter == infer::spec::DrafterKind::mtp, what + ": public loader selected MTP");
        same(wants.back(), serve(*off->model, *off->tok, 2, {{req}}, nullptr, passes).back(), what + ": loaded/off");
    }
    Req follow{reqs[0].prompt, 17}, edited{reqs[0].prompt, 13};
    for (const auto& token : wants[0]) follow.prompt.push_back(token.id);
    follow.prompt.insert(follow.prompt.end(), {2, 4, 1});
    for (size_t i = 135; i < edited.prompt.size(); ++i) edited.prompt[i] = (edited.prompt[i] + 3) % flash_mtp::V;
    for (const auto& req : {follow, edited}) {
        auto fresh = load(false);
        wants.push_back(serve(*fresh->model, *fresh->tok, 2, {{req}}, nullptr, passes).back());
    }
    auto loaded = load(true);
    FlashDrafts proposer(*loaded->model);
    server::Scheduler::Stats stats;
    const auto got = serve(*loaded->model, *loaded->tok, 2, {reqs, {follow}, {edited}}, &stats, passes, 0, &proposer, kDraftMax);
    for (size_t i = 0; i < wants.size(); ++i) same(wants[i], got[i], what + ": verified reply " + std::to_string(i));
    require(total(stats.drafted) > total(stats.kept) && total(stats.kept) > 0,
            what + ": need fed, kept and rejected drafts, got " + std::to_string(total(stats.kept)) + "/" + std::to_string(total(stats.drafted)));
    require(stats.prefix_hits == 2 && stats.prefix_tokens == 256, what + ": follow-up/edit did not reuse the exact checkpoints");
    const bool served_batched = proposer.batched;
    // The served requests may fall out of step, one asking while the other verifies, so the batched chain the scheduler records on the head stage's thread is checked here on the loaded model.
    // Each history is its prompt fed and its first pick, and unequal chains in either order give each request's drafts alone.
    {
        infer::Model& m = *loaded->model;
        infer::Sequence first = m.make_sequence(), second = m.make_sequence();
        infer::Sequence* seqs[2] = {&first, &second};
        std::vector<uint32_t> histories[2];
        for (size_t i = 0; i < 2; ++i) {
            infer::ExecContext ctx;
            infer::BatchEntry entry{seqs[i], reqs[i].prompt.data(), reqs[i].prompt.size(), true};
            entry.extent = reqs[i].prompt.size();
            m.forward(ctx, &entry, 1);
            histories[i] = reqs[i].prompt;
            histories[i].push_back(wants[i][0].id);
        }
        for (const auto& ks : {std::array<size_t, 2>{kDraftMax, 1}, std::array<size_t, 2>{1, kDraftMax}}) {
            std::vector<uint32_t> alone[2];
            for (size_t i = 0; i < 2; ++i) proposer.draft(seqs[i], histories[i], ks[i], alone[i]);
            infer::spec::Proposer::Ask asks[2];
            for (size_t i = 0; i < 2; ++i) {
                asks[i].seq = seqs[i];
                asks[i].history = histories[i];
                asks[i].k = ks[i];
            }
            const auto chain = proposer.begin_all(asks, 2);
            require(chain != nullptr, what + ": unequal requests began no chain");
            m.draft_record(*chain);
            m.draft_end(*chain);
            for (size_t i = 0; i < 2; ++i)
                require(!alone[i].empty() && asks[i].out == alone[i], what + ": unequal requests drafted together differ from request " + std::to_string(i) + "'s drafts alone");
        }
    }
    if (grouped) require(stats.passes == (passes ? passes : devices.size() / 2 > 1 ? devices.size() / 2 + 1 : 1), what + ": scheduler did not retain the requested pass count");
    require(wants[0][0].logprob != wants[3][0].logprob, what + ": edited suffix did not change the target row");
    require(stats.draft_failures == 0, what + ": drafter failed");
    std::cout << "server-spec: " << what << ": " << total(stats.kept) << " of " << total(stats.drafted)
              << " drafts kept, " << stats.prefix_tokens << " prefix tokens reused, passes=" << stats.passes << " batched=" << served_batched << '\n';
}

// A CPU backend that counts the times two threads were inside its recording calls at once, each call held a little so an overlap is seen.
// Every stage thread recording on a device holds that device (Model::Recording) where the device runs several stages, so the count stays 0.
struct OneRecorder : Wide {
    std::shared_ptr<std::atomic<size_t>> overlaps;
    std::mutex m;
    std::thread::id in;
    size_t depth = 0;
    explicit OneRecorder(std::shared_ptr<std::atomic<size_t>> o) : overlaps(std::move(o)) {}
    struct Enter {
        OneRecorder& b;
        explicit Enter(OneRecorder& x) : b(x) {
            {
                std::lock_guard<std::mutex> lk(b.m);
                if (b.depth && b.in != std::this_thread::get_id()) ++*b.overlaps;
                b.in = std::this_thread::get_id();
                ++b.depth;
            }
            // A yielding wait, not a sleep: Windows rounds a sleep this short up to its timer's tick of some 15 ms.
            const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(200);
            while (std::chrono::steady_clock::now() < until) std::this_thread::yield();
        }
        ~Enter() {
            std::lock_guard<std::mutex> lk(b.m);
            --b.depth;
        }
    };
    void copy(backend::Buffer& dst, size_t dst_off, const backend::Buffer& src, size_t src_off, size_t bytes) override {
        Enter e(*this);
        Wide::copy(dst, dst_off, src, src_off, bytes);
    }
    void write(backend::Buffer& dst, size_t off, const void* src, size_t bytes) override {
        Enter e(*this);
        Wide::write(dst, off, src, bytes);
    }
    void argmax_pick(backend::Slice ids, backend::CSlice cands, size_t rows, size_t slots, size_t n, backend::CSlice after = {}) override {
        Enter e(*this);
        Wide::argmax_pick(ids, cands, rows, slots, n, after);
    }
};

// The README's Flash-Next serve in small: the four-layer Flash fixture with its MTP sidecar on two tensor groups of two CPUs, each running two stages (rounds), drafting beside a host and a disk tier.
// Two conversations read again turn by turn put one's copies on the first stage's thread while the other's chain records on the head stage's, both on the same devices (docs/TESTS.md).
void flash_disk() {
    flash_mtp::Fixture fixture(true, 4, true, false, 4);
    fixture.c.context_length = 512;
    // Both linear layers decay, as flash_sidecar's one does, or a long history overflows to NaN.
    for (const char* name : {"blk.0.ssm_a", "blk.2.ssm_a"}) {
        auto& decay = fixture.data.at(name);
        std::fill(decay.begin(), decay.end(), -0.5f);
    }
    auto [target, side] = flash_mtp::headers(fixture, 2);
    std::map<std::string, std::vector<float>> private_data = flash_mtp::private_globals(fixture, side);
    flash_mtp::Files files(fixture, std::move(target), std::move(side), private_data);
    auto overlaps = std::make_shared<std::atomic<size_t>>(0);
    const auto load = [&](bool paired) {
        infer::ModelOptions options;
        options.kv_tokens = 1024; options.state_slots = 4; options.checkpoint_slots = 4;
        options.mark_slots = 3; options.mark_rows = kDraftMax + 1;
        infer::PlacementRequest request;
        request.dtype = backend::Dtype::f32;
        request.width = 2;
        request.rounds = 2;
        request.names = {"cpu", "cpu", "cpu", "cpu"};
        request.shares = {1, 1};
        std::vector<backend::BackendPtr> backends;
        for (size_t i = 0; i < 4; ++i) backends.push_back(std::make_shared<OneRecorder>(overlaps));
        auto loaded = infer::load_model(files.target_path, backends, request, options, {}, infer::LoadMode::mapped, paired ? files.side_path : "");
        require(loaded->model->stage_count() == 4 && loaded->model->stage_devices() == 2, "Flash disk case: two stages on each of two tensor groups");
        return loaded;
    };
    const std::string what = "Flash with its MTP sidecar beside a disk tier, two stages on each of two groups of two CPUs";
    DiskRoot disk("flash-disk");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    options.idle = std::chrono::milliseconds(0);
    auto loaded = load(true);
    FlashDrafts proposer(*loaded->model);
    std::vector<Req> asked;
    std::vector<Reply> got;
    server::Scheduler::Stats stats;
    {
        server::Scheduler sched(*loaded->model, *loaded->tok, 4, 64, 0, false, size_t(1) << 30, &proposer, kDraftMax, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
            std::vector<std::vector<uint32_t>> prompts{prompt_of(1, 140, flash_mtp::V), prompt_of(3, 130, flash_mtp::V)};
            const int lengths[2] = {6, 40};
            for (size_t turn = 0; turn < 3; ++turn) {
                std::vector<std::shared_ptr<server::Request>> hs;
                for (size_t c = 0; c < 2; ++c) {
                    asked.push_back(Req{prompts[c], lengths[c]});
                    hs.push_back(sched.submit(prompts[c], params_of(asked.back())));
                }
                for (size_t c = 0; c < 2; ++c) {
                    got.push_back(drain(*hs[c]));
                    for (const auto& token : got.back()) prompts[c].push_back(token.id);
                    prompts[c].insert(prompts[c].end(), {2, 4, 1});
                    sched.follow(hs[c], prompts[c], true);
                    const std::vector<uint32_t> tail = prompt_of(uint32_t(turn * 2 + c + 4) % flash_mtp::V, 20, flash_mtp::V);
                    prompts[c].insert(prompts[c].end(), tail.begin(), tail.end());
                }
            }
            within_disk_wait([&] { return !sched.stats().disk_in_flight; }, what + ": the disk tier's writes ended");
            stats = sched.stats();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(overlaps->load() == 0, what + ": two threads recorded on one device at once " + std::to_string(overlaps->load()) + " times");
    require(stats.draft_failures == 0, what + ": drafter failed");
    require(proposer.begun > 0, what + ": no chain was recorded");
    require(stats.host_bytes_moved > 0, what + ": nothing was copied to host memory");
    require(stats.disk_errors == 0, what + ": " + std::to_string(stats.disk_errors) + " disk errors");
    for (size_t i = 0; i < asked.size(); ++i) {
        auto plain = load(false);
        same(serve(*plain->model, *plain->tok, 2, {{asked[i]}}).back(), got[i], what + ": turn reply " + std::to_string(i));
    }
    std::cout << "server-spec: " << what << ": " << proposer.begun << " chains, " << total(stats.kept) << " of " << total(stats.drafted) << " drafts kept, " << stats.host_bytes_moved / 1024
              << " KiB to host memory, " << stats.disk_bytes_written / 1024 << " KiB to disk, no device recorded by two threads at once\n";
}

void flash_sidecars(const std::vector<std::string>& devices) {
    const size_t before = checks;
    flash_sidecar(false, 0, 1, devices);
    flash_sidecar(false, 0, 2, devices);
    flash_sidecar(true, 4, 2, devices);
    if (devices.size() == 4) flash_sidecar(true, 4, 2, devices, 1);
    std::cout << "server-spec: Flash scheduler/public-loader " << devices.size() << " backends: " << checks - before << " checks pass\n";
}

// A marked MTP verify whose accepted-state replay fails after PLE has mutated its tail, then retries the same mark.
void flash_marked_rerun_failure() {
    flash_mtp::Fixture fixture(true, 4, true, true, 3);
    auto [target, side] = flash_mtp::headers(fixture, 1);
    flash_mtp::Files files(fixture, std::move(target), std::move(side));
    struct Loaded {
        std::unique_ptr<infer::LoadedModel> model;
        std::vector<std::shared_ptr<FlashRerunFailingWide>> injected;
    };
    const auto load = [&](const std::shared_ptr<FlashRerunFault>& fault) {
        std::vector<backend::BackendPtr> backends;
        std::vector<std::shared_ptr<FlashRerunFailingWide>> injected;
        for (size_t i = 0; i < 6; ++i) {
            if (fault) {
                auto b = std::make_shared<FlashRerunFailingWide>(fault, i % 2 == 1);
                injected.push_back(b);
                backends.push_back(std::move(b));
            } else {
                backends.push_back(std::make_shared<Wide>());
            }
        }
        infer::PlacementRequest request;
        request.width = 2;
        request.drafter = true;
        request.shares.assign(3, 1);
        for (size_t i = 0; i < backends.size(); ++i) request.names.push_back("device " + std::to_string(i));
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        options.kv_tokens = 1024;
        options.state_slots = 1;
        options.mark_slots = 1;
        options.mark_rows = kDraftMax + 1;
        auto loaded = infer::load_model(files.target_path, std::move(backends), request, options, {}, infer::LoadMode::mapped, files.side_path);
        require(loaded->drafter == infer::spec::DrafterKind::mtp, "Flash rerun fixture did not load its MTP sidecar");
        require(loaded->model->stage_count() == 3, "Flash rerun fixture did not make three stages");
        for (size_t s = 0; s < loaded->model->stage_count(); ++s)
            require(loaded->model->stage_grouped(s), "Flash rerun fixture has an ungrouped stage");
        return Loaded{std::move(loaded), std::move(injected)};
    };
    const auto exercise = [&](bool check_draft) {
        auto fault = std::make_shared<FlashRerunFault>();
        auto clean = load({});
        auto broken = load(fault);
        const std::vector<uint32_t> prompt = prompt_of(6, 9, flash_mtp::V);
        const size_t mark_at = prompt.size();
        clean.model->model->prefill(prompt);
        broken.model->model->prefill(prompt);
        require(clean.model->model->mark() && broken.model->model->mark(), "Flash rerun mark was refused");
        const uint32_t verify[] = {1, 4, 2};
        const float* expected_rows = clean.model->model->step(verify, 3);
        const float* actual_rows = broken.model->model->step(verify, 3);
        require(std::all_of(expected_rows, expected_rows + 3 * flash_mtp::V, [](float x) { return std::isfinite(x); }) &&
                    std::memcmp(expected_rows, actual_rows, 3 * flash_mtp::V * sizeof(float)) == 0,
                "Flash rerun pre-failure verify logits differ from the clean control");
        fault->armed.store(true);
        bool threw = false;
        try { (void)broken.model->model->retract(mark_at + 2); }
        catch (const std::runtime_error& e) { threw = std::string(e.what()) == "injected Flash GDN rerun failure"; }
        require(threw && fault->threw.load() && fault->marked_ple_replays.load() >= 2 && fault->marked_gdn_completions.load() == 1,
                "Flash rerun fault did not follow both PLE replays and exactly one member's GDN completion");
        for (const auto& b : broken.injected)
            require(!b->unordered_on, "a failed Flash rerun left a backend recording unordered");
        fault->retrying.store(true);
        require(broken.model->model->retract(mark_at + 2) == mark_at + 2,
                "Flash rerun retry of the same mark did not reach the kept length");
        fault->retrying.store(false);
        require(fault->retry_ple_replays.load() > 0, "Flash retry did not replay the saved PLE inputs");
        require(clean.model->model->retract(mark_at + 2) == mark_at + 2, "Flash clean control did not reach the kept length");
        require(clean.model->model->n_tokens() == broken.model->model->n_tokens(), "Flash retry history length differs from the clean control");
        if (check_draft) {
            std::vector<uint32_t> want, got;
            clean.model->model->draft(verify[1], 2, want);
            broken.model->model->draft(verify[1], 2, got);
            require(want.size() == 2 && got.size() == 2 && want == got,
                    "Flash MTP drafts after failed-rerun retry differ from the clean control");
            for (size_t i = 0; i < got.size(); ++i) {
                const float* expected = clean.model->model->draft_logits(i);
                const float* actual = broken.model->model->draft_logits(i);
                require(std::all_of(expected, expected + flash_mtp::V, [](float x) { return std::isfinite(x); }) &&
                            std::memcmp(expected, actual, flash_mtp::V * sizeof(float)) == 0,
                        "Flash MTP draft logits after failed-rerun retry differ from the clean control");
            }
        } else {
            const uint32_t continuation[] = {5, 3, 7, 1, 6, 2, 4, 0, 3, 5, 1, 7};
            for (uint32_t id : continuation) {
                const std::vector<float> want = step_row(*clean.model->model, int(id));
                const std::vector<float> got = step_row(*broken.model->model, int(id));
                require(std::all_of(want.begin(), want.end(), [](float x) { return std::isfinite(x); }) &&
                            std::memcmp(want.data(), got.data(), flash_mtp::V * sizeof(float)) == 0,
                        "Flash target logits after failed-rerun retry differ from the clean control");
            }
        }
    };
    exercise(false);
    exercise(true);
    std::cout << "server-spec: Flash MTP marked rerun failure after both PLE replays and one GDN member, then retry; width 2 over three CPU stages: pass\n";
}

// A wide CPU backend whose recurrence throws once, inside the rerun call that takes `armed` from 0 below it, the backends sharing the count: a verify's retract, which records unordered on its stage's thread.
struct RerunThrows : Wide {
    std::shared_ptr<std::atomic<long>> armed;
    std::shared_ptr<std::atomic<bool>> threw;
    bool unordered_on = false;
    RerunThrows(std::shared_ptr<std::atomic<long>> a, std::shared_ptr<std::atomic<bool>> t) : armed(std::move(a)), threw(std::move(t)) {}
    void unordered(bool on) override { unordered_on = on; }
    void gated_delta_rule(backend::Slice out, backend::CSlice qkv, backend::CSlice alpha, backend::CSlice b, backend::CSlice a, backend::CSlice dt_bias, size_t layer,
                          const backend::StateView* views, size_t n_views, float decay_floor) override {
        if (unordered_on && armed->fetch_sub(1) == 0) {
            // The scheduler forms passes holding the request while its item waits, so the failure finds it in flight beside others.
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            threw->store(true);
            throw std::runtime_error("injected rerun failure");
        }
        backend::CpuBackend::gated_delta_rule(out, qkv, alpha, b, a, dt_bias, layer, views, n_views, decay_floor);
    }
};

// Four replies verifying drafts two to a pass over two tensor-group stages at two passes, whose stages' threads run the verifies' reruns: one rerun throws once its request is in flight again beside another.
// Its request ends with the error alone, and the others, whose passes formed after it are rolled back and formed again, give every byte of their replies alone.
void rerun_failure_alone() {
    flash_mtp::Fixture fixture(false, 0, true);
    fixture.c.context_length = 512;
    auto& decay = fixture.data.at("blk.0.ssm_a");
    std::fill(decay.begin(), decay.end(), -0.5f);
    auto [target, side] = flash_mtp::headers(fixture, 1);
    flash_mtp::Files files(fixture, std::move(target), std::move(side));
    // The rerun calls before the one that throws, enough that every request is decoding beside another by then.
    auto armed = std::make_shared<std::atomic<long>>(std::numeric_limits<long>::min() / 2);
    auto threw = std::make_shared<std::atomic<bool>>(false);
    const auto load = [&](bool paired, bool injected) {
        std::vector<backend::BackendPtr> backends;
        for (size_t i = 0; i < 4; ++i) {
            if (injected) backends.push_back(std::make_shared<RerunThrows>(armed, threw));
            else backends.push_back(std::make_shared<Wide>());
        }
        infer::ModelOptions options;
        options.kv_tokens = 2048; options.state_slots = 4; options.checkpoint_slots = 4;
        options.mark_slots = 4; options.mark_rows = kDraftMax + 1;
        infer::PlacementRequest request;
        request.dtype = backend::Dtype::f32;
        request.width = 2;
        request.names.assign(4, "cpu");
        request.shares.assign(2, 1);
        auto loaded = infer::load_model(files.target_path, std::move(backends), request, options, {}, infer::LoadMode::mapped, paired ? files.side_path : "");
        require(loaded->model->stage_count() == 2 && loaded->model->stage_grouped(0) && loaded->model->stage_grouped(1), "rerun failure: two tensor-group stages");
        return loaded;
    };
    const std::vector<Req> reqs{{prompt_of(1, 151, flash_mtp::V), 60}, {prompt_of(3, 137, flash_mtp::V), 60, "", 0.8f, 7}, {prompt_of(5, 120, flash_mtp::V), 60}, {prompt_of(7, 129, flash_mtp::V), 60, "", 0.8f, 11}};
    std::vector<Reply> alone;
    for (const Req& r : reqs) {
        auto plain = load(false, false);
        alone.push_back(serve(*plain->model, *plain->tok, 2, {{r}}, nullptr, 3).back());
    }
    auto loaded = load(true, true);
    FlashDrafts proposer(*loaded->model);
    server::Scheduler sched(*loaded->model, *loaded->tok, 4, 64, 2, false, 0, &proposer, kDraftMax, false, {});
    std::thread runner([&] { sched.run(); });
    std::vector<Reply> got(reqs.size());
    std::vector<std::string> ends(reqs.size());
    try {
        armed->store(60);
        std::vector<std::shared_ptr<server::Request>> handles;
        for (const Req& r : reqs) handles.push_back(sched.submit(r.prompt, params_of(r)));
        for (size_t i = 0; i < handles.size(); ++i) {
            got[i] = collect(*handles[i], true);
            ends[i] = handles[i]->finish() + (handles[i]->error().empty() ? "" : ": " + handles[i]->error());
        }
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    require(threw->load(), "rerun failure: no rerun threw");
    size_t failed = 0;
    for (size_t i = 0; i < reqs.size(); ++i) {
        if (ends[i] == "error: injected rerun failure") {
            ++failed;
            continue;
        }
        require(ends[i] == "length", "rerun failure: request " + std::to_string(i) + " ended " + ends[i]);
        same(alone[i], got[i], "rerun failure: request " + std::to_string(i) + " beside the request whose rerun threw");
    }
    require(failed == 1, "rerun failure: " + std::to_string(failed) + " requests ended with the rerun's error");
    std::cout << "server-spec: a verify's rerun throwing on its stage's thread ends its request alone, the others beside it their replies alone" << std::endl;
}

// A sampled reply drafting alone over two tensor-group stages at two passes, whose chains go to the head stage's thread: no hold of the recorders in steady state, and the token gaps and the rate from token 60 to 300 printed (docs/STATUS.md).
void steady_gap() {
    flash_mtp::Fixture fixture(false, 0, true);
    fixture.c.context_length = 512;
    auto& decay = fixture.data.at("blk.0.ssm_a");
    std::fill(decay.begin(), decay.end(), -0.5f);
    auto [target, side] = flash_mtp::headers(fixture, 1);
    flash_mtp::Files files(fixture, std::move(target), std::move(side));
    std::vector<backend::BackendPtr> backends;
    for (size_t i = 0; i < 4; ++i) backends.push_back(std::make_shared<Wide>());
    infer::ModelOptions options;
    options.kv_tokens = 1024; options.state_slots = 2; options.checkpoint_slots = 2;
    options.mark_slots = 2; options.mark_rows = kDraftMax + 1;
    infer::PlacementRequest request;
    request.dtype = backend::Dtype::f32;
    request.width = 2;
    request.names.assign(4, "cpu");
    request.shares.assign(2, 1);
    auto loaded = infer::load_model(files.target_path, std::move(backends), request, options, {}, infer::LoadMode::mapped, files.side_path);
    FlashDrafts proposer(*loaded->model);
    server::Scheduler sched(*loaded->model, *loaded->tok, 2, 64, 2, false, 0, &proposer, kDraftMax, false, {});
    std::thread runner([&] { sched.run(); });
    std::vector<uint32_t> prompt = prompt_of(2, 60, flash_mtp::V);
    prompt.insert(prompt.end(), prompt.begin(), prompt.begin() + 30);
    server::Scheduler::Stats early, late;
    std::vector<server::Request::Clock::time_point> at;
    try {
        auto r = sched.submit(prompt, params_of({prompt, 400, "", 0.8f, 5}));
        server::Request::Token t;
        for (;;) {
            const auto got = r->next(t, server::Request::Clock::now() + std::chrono::seconds(120));
            if (got == server::Request::Next::end) break;
            require(got == server::Request::Next::id, "steady gap: a channel gave nothing for 120 seconds");
            at.push_back(server::Request::Clock::now());
            if (at.size() == 60) early = sched.stats();
            if (at.size() == 300) late = sched.stats();
        }
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    require(at.size() == 400, "steady gap: the reply gave " + std::to_string(at.size()) + " tokens");
    require(late.holds == early.holds, "steady gap: " + std::to_string(late.holds - early.holds) + " holds of every recorder in steady drafting");
    std::vector<double> gaps;
    for (size_t i = 60; i < 300; ++i) gaps.push_back(std::chrono::duration<double, std::milli>(at[i] - at[i - 1]).count());
    std::sort(gaps.begin(), gaps.end());
    const double span = std::chrono::duration<double>(at[299] - at[59]).count();
    std::printf("server-spec: steady gap, a sampled reply on Flash over two grouped CPU stages at two passes: %zu drafts fed, %zu chains begun for the head's thread, token gap p50 %.3f ms p99 %.3f ms, %.1f tokens/s\n",
                total(late.drafted) - total(early.drafted), proposer.begun, gaps[gaps.size() / 2], gaps[gaps.size() * 99 / 100], 240.0 / span);
}

// A wide CPU backend whose drafter argmax, one device's or a group's pick, throws once `armed` is set, the first such call taking it, so a chain on the head stage's thread fails.
struct ChainThrows : Wide {
    std::shared_ptr<std::atomic<bool>> armed;
    explicit ChainThrows(std::shared_ptr<std::atomic<bool>> a) : armed(std::move(a)) {}
    void fire() {
        bool expected = true;
        if (armed->compare_exchange_strong(expected, false)) throw std::runtime_error("injected chain failure");
    }
    void argmax_rows(backend::Slice ids, backend::CSlice logits, size_t rows, size_t n, backend::CSlice after = {}, size_t skip = SIZE_MAX) override {
        fire();
        backend::CpuBackend::argmax_rows(ids, logits, rows, n, after, skip);
    }
    void argmax_pick(backend::Slice ids, backend::CSlice cands, size_t rows, size_t slots, size_t n, backend::CSlice after = {}) override {
        fire();
        backend::CpuBackend::argmax_pick(ids, cands, rows, slots, n, after);
    }
};

// Requests with chains queued on the head stage's thread, over two tensor-group stages at three passes: one cancelled, three paused on a pool too small for all of them, and a chain failing.
// The cancelled one ends cancelled, every other reply is its reply alone, and a failed chain costs its requests their drafts alone.
enum class ChainCase { cancelled, paused, failed };
void chain_cases(ChainCase which) {
    const std::string what = std::string("a chain queued on the head stage's thread, ") + (which == ChainCase::cancelled ? "its request cancelled" : which == ChainCase::paused ? "its requests paused" : "the chain failing");
    flash_mtp::Fixture fixture(false, 0, true);
    fixture.c.context_length = 512;
    auto& decay = fixture.data.at("blk.0.ssm_a");
    std::fill(decay.begin(), decay.end(), -0.5f);
    auto [target, side] = flash_mtp::headers(fixture, 1);
    flash_mtp::Files files(fixture, std::move(target), std::move(side));
    auto armed = std::make_shared<std::atomic<bool>>(false);
    const auto load = [&](bool paired) {
        std::vector<backend::BackendPtr> backends;
        for (size_t i = 0; i < 4; ++i) backends.push_back(std::make_shared<ChainThrows>(armed));
        infer::ModelOptions options;
        // The paused case runs three uncapped replies of the 512-token context on 1024 tokens, so their growth pauses one.
        options.kv_tokens = 1024; options.state_slots = 3; options.checkpoint_slots = 3;
        options.mark_slots = 3; options.mark_rows = kDraftMax + 1;
        infer::PlacementRequest request;
        request.dtype = backend::Dtype::f32;
        request.width = 2;
        request.names.assign(4, "cpu");
        request.shares.assign(2, 1);
        return infer::load_model(files.target_path, std::move(backends), request, options, {}, infer::LoadMode::mapped, paired ? files.side_path : "");
    };
    std::vector<Req> reqs{{prompt_of(1, 151, flash_mtp::V), 120}, {prompt_of(3, 137, flash_mtp::V), 120, "", 0.8f, 7}};
    if (which == ChainCase::paused) reqs = {{prompt_of(1, 40, flash_mtp::V), 0}, {prompt_of(3, 9, flash_mtp::V), 0, "", 0.8f, 7}, {prompt_of(5, 23, flash_mtp::V), 0}};
    std::vector<Reply> alone;
    for (const Req& r : reqs) {
        auto plain = load(false);
        alone.push_back(serve(*plain->model, *plain->tok, 2, {{r}}, nullptr, 3).back());
    }
    auto loaded = load(true);
    FlashDrafts proposer(*loaded->model);
    server::Scheduler sched(*loaded->model, *loaded->tok, reqs.size(), 64, 3, false, 0, &proposer, kDraftMax, false, {});
    if (which == ChainCase::failed) armed->store(true);
    std::vector<std::shared_ptr<server::Request>> handles;
    for (const Req& r : reqs) handles.push_back(sched.submit(r.prompt, params_of(r)));
    // The third chain that drafts for the first request cancels it, on the scheduler's thread with that chain queued, so its reply cannot end first.
    size_t chained = 0;
    if (which == ChainCase::cancelled)
        proposer.queued = [&](const FlashDrafts::Ask* asks, size_t n) {
            for (size_t i = 0; i < n; ++i) {
                const auto& h = asks[i].history;
                if (h.size() > reqs[0].prompt.size() && std::equal(reqs[0].prompt.begin(), reqs[0].prompt.end(), h.begin()) && ++chained == 3) handles[0]->cancel();
            }
        };
    std::thread runner([&] { sched.run(); });
    std::vector<Reply> got(reqs.size());
    std::vector<std::string> ends(reqs.size());
    server::Scheduler::Stats stats;
    try {
        for (size_t i = 0; i < handles.size(); ++i) {
            got[i] = collect(*handles[i]);
            ends[i] = handles[i]->finish();
        }
        stats = sched.stats();
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    require(proposer.begun > 0 && total(stats.drafted) > 0, what + ": no chain was queued on the head stage's thread or no draft fed");
    for (size_t i = 0; i < reqs.size(); ++i) {
        if (which == ChainCase::cancelled && i == 0) {
            require(ends[i] == "cancel", what + ": the cancelled request ended " + ends[i]);
            require(chained >= 3, what + ": fewer than 3 chains drafted for it");
            continue;
        }
        require(ends[i] == "length", what + ": request " + std::to_string(i) + " ended " + ends[i]);
        same(alone[i], got[i], what + ": request " + std::to_string(i));
    }
    if (which == ChainCase::paused) require(stats.pauses > 0, what + ": no request was paused");
    if (which == ChainCase::failed) require(!armed->load() && stats.draft_failures > 0, what + ": no chain failed");
    std::cout << "server-spec: " << what << ": " << proposer.begun << " chains begun, " << total(stats.drafted) << " drafts fed, every other reply its reply alone" << std::endl;
}

void write_flash_http(const std::filesystem::path& directory) {
    require(std::filesystem::is_directory(directory) && std::filesystem::is_empty(directory), "Flash HTTP fixture needs an empty directory");
    flash_mtp::Fixture fixture(false, 0);
    fixture.c.context_length = 512;
    auto& decay = fixture.data.at("blk.0.ssm_a");
    std::fill(decay.begin(), decay.end(), -0.5f);
    auto [target, side] = flash_mtp::headers(fixture, 1);
    const auto format = flash_mtp::string("{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}a{% endif %}");
    target.kv.push_back({"tokenizer.chat_template", format});
    side.kv.push_back({"tokenizer.chat_template", format});
    flash_mtp::Files files(fixture, std::move(target), std::move(side));
    std::filesystem::copy_file(std::filesystem::u8path(files.target_path), directory / "model.gguf");
    std::filesystem::copy_file(std::filesystem::u8path(files.side_path), directory / "mtp.gguf");
}

}   // namespace

namespace {

// A wide backend that is no CPU, so a model on it feeds (Model::feeds).
struct DeviceWide final : Wide {
    bool is_cpu() const override { return false; }
};
std::unique_ptr<infer::Model> feeding(const gguf::GGUFModel& file, size_t mark_slots, size_t mark_rows) {
    infer::PlacementRequest req;
    req.names = {"device 0"};
    infer::ModelOptions opt;
    opt.kv_tokens = 1024;
    opt.mark_slots = mark_slots;
    opt.mark_rows = mark_rows;
    opt.argmax_rows = 32;
    std::vector<backend::BackendPtr> bs{std::make_shared<DeviceWide>()};
    return std::move(infer::place_model(infer::gguf_weights(file), std::move(bs), req, opt).model);
}

// Four requests decode at once on a feeding device backend, and the proposer may draft for one of them alone and finds it no draft, as a lookup whose short tail occurs earlier with no match after it.
// Their passes stay fed as a server's without a proposer are: fed passes are at least half of that server's, and every reply is the request's without drafts.
void fed_beside_one_that_may_draft(const gguf::GGUFModel& file, const bpe::Tokenizer& tok, uint32_t vocab) {
    struct FindsNone final : infer::spec::Proposer {
        std::vector<uint32_t> marked;
        void draft(infer::Sequence*, const std::vector<uint32_t>&, size_t, std::vector<uint32_t>& out, const infer::spec::ImageRows& = {}) override { out.clear(); }
        bool may_draft(const std::vector<uint32_t>& prompt, const std::vector<uint32_t>&) const override { return prompt == marked; }
        bool on_device() const override { return false; }
    };
    const size_t n = 4;
    server::SampleParams sp;
    sp.temp = 0;
    sp.ignore_eos = true;
    sp.max_tokens = 128;
    FindsNone prop;
    prop.marked = prompt_of(11, 16, vocab);
    const auto run = [&](infer::spec::Proposer* proposer, server::Scheduler::Stats& st) {
        auto model = feeding(file, proposer ? 2 : 0, proposer ? 16 : 0);
        require(model->feeds(), "fed_beside_one_that_may_draft: the model does not feed");
        double clk = 0.0;
        server::Scheduler sched(*model, tok, n, 64, 0, false, 0, proposer, 3, /*priced=*/true, {}, 0, [&] { clk += 10.0; return clk; });
        std::thread runner([&] { sched.run(); });
        std::vector<std::shared_ptr<server::Request>> reqs;
        for (size_t i = 0; i < n; ++i) reqs.push_back(sched.submit(prompt_of((uint32_t)(11 + i), 16, vocab), sp));
        std::vector<std::vector<uint32_t>> ids(n);
        for (size_t i = 0; i < n; ++i)
            for (const auto& t : drain(*reqs[i])) ids[i].push_back(t.id);
        st = sched.stats();
        sched.stop();
        runner.join();
        return ids;
    };
    server::Scheduler::Stats st_plain, st_draft;
    const auto ids_plain = run(nullptr, st_plain);
    const auto ids_draft = run(&prop, st_draft);
    require(ids_draft == ids_plain, "fed_beside_one_that_may_draft: a reply differs from the server's without a proposer");
    require(st_plain.fed > 100 && st_draft.fed * 2 >= st_plain.fed,
            "fed_beside_one_that_may_draft: fed passes plain=" + std::to_string(st_plain.fed) + " draft=" + std::to_string(st_draft.fed));
    std::cout << "server-spec: fed decode beside one request that may draft and finds none: plain fed=" << st_plain.fed << ", draft fed=" << st_draft.fed << std::endl;
}

// On a feeding device backend, a server with a never-paying proposer keeps a second slot and runs fed decode passes once the policy rests.
void fed_with_resting_drafter(const gguf::GGUFModel& file, const bpe::Tokenizer& tok, uint32_t vocab) {
    struct NeverKeep final : infer::spec::Proposer {
        uint32_t vocab = 0;
        void draft(infer::Sequence*, const std::vector<uint32_t>& h, size_t k, std::vector<uint32_t>& out, const infer::spec::ImageRows& = {}) override {
            out.assign(k, (h.back() + 1) % vocab);
        }
        bool on_device() const override { return false; }
    };
    const std::vector<uint32_t> prompt = prompt_of(11, 16, vocab);
    server::SampleParams sp;
    sp.temp = 0;
    sp.ignore_eos = true;
    sp.max_tokens = 128;

    auto m_plain = feeding(file, 0, 0);
    require(m_plain->feeds(), "fed_with_resting_drafter: plain model does not feed");
    server::Scheduler::Stats st_plain;
    std::vector<uint32_t> ids_plain;
    {
        server::Scheduler sched(*m_plain, tok, 1, 4, 0);
        std::thread runner([&] { sched.run(); });
        auto req = sched.submit(prompt, sp);
        for (const auto& t : drain(*req)) ids_plain.push_back(t.id);
        st_plain = sched.stats();
        sched.stop();
        runner.join();
    }

    auto m_draft = feeding(file, 2, 16);
    require(m_draft->feeds(), "fed_with_resting_drafter: drafting model does not feed");
    NeverKeep prop;
    prop.vocab = vocab;
    double clk = 0.0;
    server::Scheduler::Stats st_draft;
    std::vector<uint32_t> ids_draft;
    {
        server::Scheduler sched(*m_draft, tok, 1, 4, 0, false, 0, &prop, 3, /*priced=*/true, {}, 0, [&] { clk += 10.0; return clk; });
        std::thread runner([&] { sched.run(); });
        auto req = sched.submit(prompt, sp);
        for (const auto& t : drain(*req)) ids_draft.push_back(t.id);
        st_draft = sched.stats();
        sched.stop();
        runner.join();
    }
    require(ids_draft == ids_plain, "fed_with_resting_drafter: reply differs from drafter-less server");
    require(st_plain.fed > 100 && st_draft.fed > 50,
            "fed_with_resting_drafter: fed passes plain=" + std::to_string(st_plain.fed) + " draft=" + std::to_string(st_draft.fed));
    require(st_draft.argmax_ids >= 100, "fed_with_resting_drafter: argmax_ids=" + std::to_string(st_draft.argmax_ids));
    std::cout << "server-spec: fed decode with resting drafter: plain fed=" << st_plain.fed << ", draft fed=" << st_draft.fed
              << ", argmax_ids=" << st_draft.argmax_ids << std::endl;
}

// A split that is not pipelined, as one with experts on the host beside its devices, holds a lone prompt's slices to kArrivalGapMs, since each pays the host stage's fixed cost again.
// A slice beside another prompt's rows keeps kMaxStepGapMs, since that prompt waits for the pass; `slow` scales the stages' times.
void unpipelined_slices(const gguf::GGUFModel& file, const bpe::Tokenizer& tok, uint32_t vocab, double slow) {
    const size_t ubatch = 512, rows = 3 * ubatch, joined = rows - 1, few = 100;
    infer::ModelOptions options;
    options.kv_tokens = 8192;
    infer::Placement placement;
    placement.mixer_device = {0, 1};
    placement.ffn_device = {1, 1};
    placement.output_device = 1;
    infer::Model model(infer::gguf_weights(file), cpus(2), placement, options);
    model.set_ubatch((int)ubatch);
    require(model.stage_count() == 2 && !model.pipelined(), "unpipelined slices: the fixture is not an unpipelined split of two stages");
    // The first two prompts price both stages at several sizes; a whole ubatch then takes 565 ms through them, past kMaxStepGapMs, and one slice more costs 300 ms.
    const auto stage_ms = [slow](size_t s, const server::PassWork& work) {
        size_t n = work.decode_rows;
        for (const auto& c : work.chunks) n += c.rows;
        return slow * (s == 0 ? 300 + 0.3 * (double)n : 60 + 0.1 * (double)n);
    };
    std::vector<size_t> slices, beside;
    serve(model, tok, 4, {{{prompt_of(5, 300, vocab), 4}}, {{prompt_of(6, 700, vocab), 4}}, {{prompt_of(7, rows, vocab), 4}}, {{prompt_of(8, joined, vocab), 4}, {prompt_of(9, few, vocab), 4}}}, nullptr, 0, 0, nullptr, 0, true,
          [&](const server::Scheduler::Retired& t) {
              size_t of_few = 0, of_joined = 0;
              for (size_t e = 0; e < t.requests.size(); ++e) {
                  const size_t prompt = t.requests[e]->prompt_tokens();
                  if (t.from[e] >= prompt) continue;
                  if (prompt == rows) slices.push_back(t.rows[e]);
                  if (prompt == few) of_few = t.rows[e];
                  if (prompt == joined) of_joined = t.rows[e];
              }
              if (of_few && of_joined) beside.push_back(of_joined);
          },
          stage_ms, true);
    std::string got;
    for (size_t n : slices) got += " " + std::to_string(n);
    if (slow > 1) {
        const double most = slow * (360 + 0.4 * (double)*std::max_element(slices.begin(), slices.end()));
        // The stages' price lines are fitted, so a slice may pass the bound by their error.
        require(most <= 1.01 * 2 * server::kMaxStepGapMs, "unpipelined slices: a pass takes " + std::to_string(most) + " ms, slices of" + got);
        return;
    }
    require(slices == std::vector<size_t>(rows / ubatch, ubatch), "unpipelined slices: " + std::to_string(rows) + " prompt tokens at ubatch " + std::to_string(ubatch) + " were read in slices of" + got);
    require(beside.size() == 1 && beside[0] < ubatch - few, "unpipelined slices: " + std::to_string(beside.size()) + " passes held both prompts, the first with " + std::to_string(beside.empty() ? 0 : beside[0]) + " rows beside the short one's " + std::to_string(few));
}

// A split that is not pipelined has no stage working beside another, so a reply's step beside a chunk is the stages' times added, and the chunk is bounded by that sum (pass_price).
// The stages times the slowest one, the pipelined bound, would leave most of kMaxStepGapMs unused where one stage takes nearly all of the pass.
void unpipelined_chunks(const gguf::GGUFModel& file, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t ubatch = 512, rows = 1900, few = 100;
    infer::ModelOptions options;
    options.kv_tokens = 8192;
    infer::Placement placement;
    placement.mixer_device = {0, 1};
    placement.ffn_device = {1, 1};
    placement.output_device = 1;
    infer::Model model(infer::gguf_weights(file), cpus(2), placement, options);
    model.set_ubatch((int)ubatch);
    require(model.stage_count() == 2 && !model.pipelined(), "unpipelined chunks: the fixture is not an unpipelined split of two stages");
    const auto pass_ms = [](size_t s, size_t replies, size_t n) { return (replies ? s == 0 ? 20.0 : 5.0 : 0.0) + (n ? s == 0 ? 80 + 0.8 * (double)n : 5 + 0.04 * (double)n : 0.0); };
    const auto stage_ms = [&](size_t s, const server::PassWork& work) {
        size_t n = 0;
        for (const auto& c : work.chunks) n += c.rows;
        return pass_ms(s, work.decode_rows, n);
    };
    std::vector<size_t> chunks;
    // Three prompts price a whole ubatch as often as its price needs to stand (kSliceTries), so none is read again beside the reply.
    serve(model, tok, 4, {{{prompt_of(5, 300, vocab), 8}}, {{prompt_of(6, 700, vocab), 8}}, {{prompt_of(9, 700, vocab), 8}}, {{prompt_of(10, 700, vocab), 8}}, {{prompt_of(7, few, vocab), 400}, {prompt_of(8, rows, vocab), 4}}}, nullptr, 0, 0, nullptr, 0, true,
          [&](const server::Scheduler::Retired& t) {
              bool replies = false;
              size_t chunk = 0;
              for (size_t e = 0; e < t.requests.size(); ++e) {
                  const size_t prompt = t.requests[e]->prompt_tokens();
                  if (t.from[e] >= prompt) replies = true;
                  else if (prompt == rows) chunk = t.rows[e];
              }
              if (replies && chunk) chunks.push_back(chunk);
          },
          stage_ms, true);
    std::string got;
    size_t widest = 0;
    for (size_t n : chunks) got += " " + std::to_string(n), widest = std::max(widest, n);
    const double step = pass_ms(0, 1, widest) + pass_ms(1, 1, widest);
    require(step > 0.8 * server::kMaxStepGapMs && step <= 1.05 * server::kMaxStepGapMs, "unpipelined chunks: the widest pass beside a reply takes " + std::to_string(step) + " ms, chunks of" + got);
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--write-flash-http") {
            write_flash_http(std::filesystem::u8path(argv[2]));
            return 0;
        }
        const char* usage = "usage: llmx-server-spec-test [--flash-only [--device cpu|vulkan:N|rocm:N] [--group-devices D0,D1[,D2,D3]]] | --write-flash-http EMPTY_DIRECTORY";
        bool flash_only = false, device_given = false, groups_given = false;
        std::string device = "cpu";
        std::vector<std::string> group_devices;
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--flash-only") flash_only = true;
            else if (flag == "--device" && i + 1 < argc) { device = backend::canonical_device(argv[++i]); device_given = true; }
            else if (flag == "--group-devices" && i + 1 < argc) { group_devices = core::comma_list(argv[++i]); groups_given = true; }
            else throw std::runtime_error(usage);
        }
        if ((device_given || groups_given) && !flash_only) throw std::runtime_error("device options require --flash-only");
        if (groups_given) {
            if (group_devices.size() != 2 && group_devices.size() != 4) throw std::runtime_error(usage);
            for (size_t i = 0; i < group_devices.size(); ++i) {
                group_devices[i] = backend::canonical_device(group_devices[i]);
                for (size_t j = 0; j < i; ++j)
                    if (group_devices[i] != "cpu" && group_devices[i] == group_devices[j])
                        throw std::runtime_error("--group-devices requires distinct device names except cpu");
            }
        }
        if (device_absent(device)) return 77;
        flash_sidecars({device});
        if (device == "cpu") flash_marked_rerun_failure();
        if (device == "cpu" && !flash_only) {
            rerun_failure_alone();
            for (const ChainCase c : {ChainCase::cancelled, ChainCase::paused, ChainCase::failed}) chain_cases(c);
            steady_gap();
        }
        if (groups_given) flash_sidecars(group_devices);
        else {
            flash_disk();
            flash_sidecars({"cpu", "cpu"});
            flash_sidecars({"cpu", "cpu", "cpu", "cpu"});
        }
        if (flash_only) {
            std::cout << "server-spec: " << checks << " Flash checks pass\n";
            return 0;
        }
        const gguf::GGUFModel q8 = served(kCpu);
        const bpe::Tokenizer q8_tok(q8);
        const uint32_t q8_vocab = (uint32_t)kCpu.vocab;
        for (double slow : {1.0, 2.0}) unpipelined_slices(q8, q8_tok, q8_vocab, slow);
        unpipelined_chunks(q8, q8_tok, q8_vocab);
        const MakeProposer lookup = [](infer::Model&) { return std::make_unique<infer::spec::Lookup>(); };
        const MakeProposer embedded = [](infer::Model& m) { return std::make_unique<infer::spec::Embedded>(m); };
        for (size_t stages : {size_t(1), size_t(2)}) {
            const std::string where = stages == 1 ? "one CPU" : "a two-CPU split";
            const Make plain = on(q8, [stages] { return cpus(stages); });
            const Make drafting = on(q8, [stages] { return wide(stages); }, 8, 0, 4, kDraftMax + 1);
            against_alone(plain, drafting, lookup, q8_tok, 4096, 4, stages, requests(plain, q8_tok, q8_vocab), "Q8_0 with lookup on " + where);
            own_history(plain, drafting, q8_tok, q8_vocab, stages, "Q8_0 with lookup ahead of a proposer on " + where);
            // Three uncapped requests on 8 blocks: they pause and resume, with drafts as without.
            against_alone(plain, drafting, lookup, q8_tok, 1024, 3, stages, {{prompt_of(1, 40, q8_vocab)}, {prompt_of(2, 9, q8_vocab)}, {prompt_of(3, 23, q8_vocab)}},
                          "Q8_0 with lookup on " + where + ", paused", true);
        }
        // Three requests, each a lone decoder in a pass of its own over three CPU stages at three passes, each verify the 63 drafts lookup finds in a prompt that ends as it began.
        // The draft rows in flight stay within the 64 the logits rows hold, and every reply is its reply alone.
        {
            const Make plain = on(q8, [] { return cpus(3); });
            const Make deep = on(q8, [] { return wide(3); }, 8, 0, 4, infer::spec::kVerifyRows);
            std::vector<Req> reqs;
            for (uint32_t r = 0; r < 3; ++r) {
                std::vector<uint32_t> prompt = prompt_of(10 + r, 80, q8_vocab);
                prompt.insert(prompt.end(), {prompt[0], prompt[1], prompt[2]});
                reqs.push_back({prompt, 100});
            }
            against_alone(plain, deep, lookup, q8_tok, 4096, 3, 3, reqs, "Q8_0 with lookup at 63 drafts over three CPUs at three passes", false, false,
                          infer::spec::kVerifyRows - 1);
        }
        long_draft(on(q8, [] { return cpus(1); }), on(q8, [] { return wide(1); }, 8, 0, 4, infer::spec::kVerifyRows), q8_tok, q8_vocab);
        for (const size_t n : {size_t(2), size_t(4)}) several_draft(on(q8, [] { return cpus(1); }), on(q8, [] { return cpus(1); }, 8, 0, 4, kDraftMax + 1), q8_tok, q8_vocab, n);
        const gguf::GGUFModel hybrid = served_hybrid(kHybrid, true);
        const bpe::Tokenizer hybrid_tok(hybrid);
        const uint32_t hybrid_vocab = (uint32_t)kHybrid.vocab;
        for (size_t stages : {size_t(1), size_t(2)}) {
            const std::string where = stages == 1 ? "one CPU" : "a two-CPU split";
            const Make plain = on(hybrid, [stages] { return cpus(stages); }, 4);
            const Make with_drafter = on(hybrid, [stages] { return wide(stages); }, 4, 0, 4, kDraftMax + 1, true);
            const Make with_marks = on(hybrid, [stages] { return wide(stages); }, 4, 0, 4, kDraftMax + 1);
            const std::vector<Req> reqs = requests(plain, hybrid_tok, hybrid_vocab);
            against_alone(plain, with_drafter, embedded, hybrid_tok, 4096, 4, stages, reqs, "the hybrid model with its embedded drafter on " + where);
            against_alone(plain, with_marks, lookup, hybrid_tok, 4096, 4, stages, reqs, "the hybrid model with lookup on " + where);
            // Priced by the passes' timing, which decides how much each pass drafts, every reply is still its reply alone.
            against_alone(plain, with_drafter, embedded, hybrid_tok, 4096, 4, stages, reqs, "the hybrid model with its embedded drafter on " + where + ", priced", false, true);
        }
        for (size_t stages : {size_t(1), size_t(2)}) {
            const std::string where = stages == 1 ? "one CPU" : "a two-CPU split at two passes";
            steady_holds(on(q8, [stages] { return wide(stages); }, 8, 0, 4, kDraftMax + 1), lookup, q8_tok, q8_vocab, stages, "steady drafting, Q8_0 with lookup on " + where);
            steady_holds(on(hybrid, [stages] { return wide(stages); }, 4, 0, 4, kDraftMax + 1, true), embedded, hybrid_tok, hybrid_vocab, stages,
                         "steady drafting, the hybrid model with its embedded drafter on " + where);
        }
        host_saves(q8, q8_tok, q8_vocab, false);
        host_saves(q8, q8_tok, q8_vocab, true);
        for (const size_t at : {size_t(50), size_t(550)})
            resumed_by_fork(on(hybrid, [] { return cpus(1); }, 4, 3), on(hybrid, [] { return wide(1); }, 4, 3, 4, kDraftMax + 1, true), embedded, hybrid_tok, hybrid_vocab, at,
                            "a request resumed by a fork of its whole history at pass " + std::to_string(at) + ", the hybrid model with its embedded drafter");
        drafts_while_one_waits(on(q8, [] { return cpus(1); }), on(q8, [] { return wide(1); }, 8, 0, 4, kDraftMax + 1), lookup, q8_tok, q8_vocab, "drafts while a request waits, Q8_0 with lookup");
        chain_room(q8, q8_tok, q8_vocab);
        columns_to_likelier(on(q8, [] { return cpus(1); }), on(q8, [] { return wide(1); }, 8, 0, 4, 15), q8_tok, q8_vocab);
        timed_phases(on(hybrid, [] { return cpus(1); }, 4), on(hybrid, [] { return wide(1); }, 4, 0, 4, kDraftMax + 1, true), embedded, hybrid_tok, hybrid_vocab,
                     "a timed scheduler, the hybrid model with its embedded drafter");
        fed_with_resting_drafter(q8, q8_tok, q8_vocab);
        fed_beside_one_that_may_draft(q8, q8_tok, q8_vocab);
        cancelled_in_flight(q8, q8_tok, q8_vocab, lookup, false, 8, "Q8_0 with lookup");
        cancelled_in_flight(hybrid, hybrid_tok, hybrid_vocab, embedded, true, 4, "the hybrid model with its embedded drafter");
        std::cout << "server-spec: " << checks << " checks pass\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "server-spec: FAIL: " << e.what() << "\n";
        return 1;
    }
}
