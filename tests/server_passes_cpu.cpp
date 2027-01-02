// The scheduler with passes in flight (docs/SERVER.md, the round) over the synthetic Q8_0 model and a hybrid one, on one CPU and split over two and three, at P = 1, S, S + 1 and 2S, each request equal to its run alone.
// Cancels, stops and failures from inside a stage, and the replay of a never-pausing load through Model::forward, are checked too, each leaving every block free (docs/TESTS.md).
#include <thread>
#include <chrono>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>
#include <optional>
#include <iterator>
#include <limits>
#include <iostream>
#include <map>
#include <condition_variable>
#include <future>
#include <mutex>
#include <set>

#include "server_harness.hpp"
#include "server/api.hpp"
#include "stepped_cache.hpp"
#include "inference/generate.hpp"

// Fails the calling thread's Nth allocation after arming, once (round_without_memory).
static thread_local size_t fail_allocation = 0;
static thread_local bool allocation_failed = false;   // whether it did since the arming
// While no_memory is set every allocation of a thread that asks for it fails (loop_failures).
static std::atomic<bool> no_memory{false};
static thread_local bool runs_short = false;

void* operator new(std::size_t n) {
    if (fail_allocation && --fail_allocation == 0) {
        allocation_failed = true;
        throw std::bad_alloc();
    }
    if (runs_short && no_memory) throw std::bad_alloc();
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
#if defined(__GNUC__) && !defined(__clang__)
// GCC takes the free below for a mismatch with operator new, though the replaced new above allocates with malloc.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace {

// Prompts past it take several passes.
constexpr int kUbatch = 16;
constexpr size_t kSeqs = 6;

// A placement of S CPUs with P passes in flight.
struct Run {
    size_t stages, passes;
};
std::vector<Run> runs() {
    std::vector<Run> r{{1, 1}};
    for (size_t s = 2; s <= 3; ++s)
        for (size_t p : {size_t(1), s, s + 1, 2 * s}) r.push_back({s, p});
    return r;
}
std::string name(const Run& r) {
    return std::to_string(r.stages) + " CPU" + (r.stages == 1 ? "" : "s") + " at P = " + std::to_string(r.passes);
}

// Every request alone on one CPU with one pass in flight, each on a fresh model with a pool of `pool` tokens.
std::vector<Reply> alone(const Make& one, const bpe::Tokenizer& tok, size_t pool, const std::vector<Req>& reqs) {
    std::vector<Reply> out;
    for (const Req& r : reqs) {
        auto model = one(pool, kUbatch);
        out.push_back(serve(*model, tok, kSeqs, {{r}}, nullptr, 1)[0]);
    }
    return out;
}

// Two uncapped requests, one sampled, beside capped ones with prompts past the ubatch, on 8 blocks of 128 tokens, which the uncapped ones outgrow, so they pause and resume.
std::vector<Req> paused_load(uint32_t vocab) {
    return {{prompt_of(1, 40, vocab), 60},
            {prompt_of(2, 5, vocab), 0, {}, 0.8f, 7},
            {prompt_of(3, 70, vocab), 30, {}, 1.0f, 11},
            {prompt_of(4, 12, vocab)},
            {prompt_of(5, 3, vocab), 90},
            {prompt_of(6, 25, vocab), 45, {}, 0.7f, 3}};
}

// Two uncapped requests on 9 blocks, which they fill: the older's growth step falls due four tokens before the younger's, so the younger is in flight as the older's plan pauses it, and the plan waits for its pass to retire.
std::vector<Req> held_load(uint32_t vocab) {
    return {{prompt_of(21, 5, vocab)}, {prompt_of(22, 385, vocab)}};
}

// Capped requests on a pool that holds them all, so nothing pauses or forks: prompts past the ubatch and short ones, greedy and sampled.
std::vector<Req> steady_load(uint32_t vocab) {
    return {{prompt_of(1, 40, vocab), 50},
            {prompt_of(2, 5, vocab), 70, {}, 0.8f, 7},
            {prompt_of(3, 33, vocab), 20},
            {prompt_of(4, 9, vocab), 60, {}, 1.0f, 5},
            {prompt_of(5, 2, vocab), 40}};
}

// The paused load and the held load at every run, each reply its reply alone.
void paused(const Make& one, const std::function<Make(size_t)>& split, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::vector<Req> reqs = paused_load(vocab), held = held_load(vocab);
    const std::vector<Reply> ref = alone(one, tok, 8 * kBlock, reqs), held_ref = alone(one, tok, 9 * kBlock, held);
    for (const Run& run : runs()) {
        auto model = split(run.stages)(8 * kBlock, kUbatch);
        server::Scheduler::Stats s;
        const std::vector<Reply> got = serve(*model, tok, kSeqs, {reqs}, &s, run.passes);
        require(s.passes == run.passes, name(run) + ": the scheduler kept " + std::to_string(s.passes) + " passes in flight");
        require(s.pauses > 0, "the paused load on " + name(run) + ": nothing paused");
        for (size_t i = 0; i < reqs.size(); ++i) same(ref[i], got[i], "the paused load on " + name(run) + ", request " + std::to_string(i));
        model = split(run.stages)(9 * kBlock, kUbatch);
        const std::vector<Reply> kept = serve(*model, tok, kSeqs, {held}, &s, run.passes);
        require(s.pauses == 1 && (run.passes != run.stages || run.stages == 1 || s.waits > 0),
                "the held load on " + name(run) + ": " + std::to_string(s.pauses) + " pauses and " + std::to_string(s.waits) +
                " plans waiting on a request in flight, against 1 and some at P = S");
        for (size_t i = 0; i < held.size(); ++i) same(held_ref[i], kept[i], "the held load on " + name(run) + ", request " + std::to_string(i));
    }
}

// The steady load at every run, each pass recorded as it retires, then replayed in that order through forward on a fresh model of the same placement: every logits row bit for bit, and every reply its reply alone.
void replayed(const Make& one, const std::function<Make(size_t)>& split, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t pool = 32 * kBlock;
    const std::vector<Req> reqs = steady_load(vocab);
    const std::vector<Reply> ref = alone(one, tok, pool, reqs);
    for (const Run& run : runs()) {
        const std::string what = "the replay on " + name(run);
        auto model = split(run.stages)(pool, kUbatch);
        std::vector<server::Scheduler::Retired> passes;
        std::vector<std::shared_ptr<server::Request>> handles;
        std::vector<Reply> got;
        {
            server::Scheduler sched(*model, tok, kSeqs, 64, run.passes);
            sched.on_retire = [&passes](const server::Scheduler::Retired& t) { passes.push_back(t); };
            for (const Req& r : reqs) handles.push_back(sched.submit(r.prompt, params_of(r)));
            Running runner(sched);
            try {
                for (auto& h : handles) got.push_back(drain(*h));
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
        }
        for (size_t i = 0; i < reqs.size(); ++i) same(ref[i], got[i], what + ", request " + std::to_string(i));
        // Each request's history, its prompt then its reply, which its entries read from.
        std::map<const server::Request*, size_t> index;
        std::vector<std::vector<uint32_t>> history;
        for (size_t i = 0; i < reqs.size(); ++i) {
            index[handles[i].get()] = i;
            history.push_back(reqs[i].prompt);
            for (const auto& t : got[i]) history.back().push_back(t.id);
        }
        auto fresh = split(run.stages)(pool, kUbatch);
        std::vector<infer::Sequence> seqs;
        for (size_t i = 0; i < reqs.size(); ++i) seqs.push_back(fresh->make_sequence());
        infer::ExecContext ctx;
        size_t rows = 0;
        for (size_t p = 0; p < passes.size(); ++p) {
            const server::Scheduler::Retired& t = passes[p];
            std::vector<infer::BatchEntry> entries;
            for (size_t e = 0; e < t.requests.size(); ++e) {
                const size_t i = index.at(t.requests[e]);
                require(seqs[i].length() == t.from[e] && t.from[e] + t.rows[e] <= history[i].size(),
                        what + ": pass " + std::to_string(p) + " continues request " + std::to_string(i) + " from another history");
                infer::BatchEntry b{&seqs[i], history[i].data() + t.from[e], t.rows[e], t.want[e] != 0};
                b.extent = t.extent[e];
                entries.push_back(b);
            }
            fresh->forward(ctx, entries.data(), entries.size());
            require(ctx.n_logits == t.logits.size(), what + ": pass " + std::to_string(p) + " gave another count of logits rows");
            for (size_t w = 0; w < t.logits.size(); ++w, ++rows)
                require(std::memcmp(ctx.logits(w), t.logits[w].data(), t.logits[w].size() * sizeof(float)) == 0,
                        what + ": pass " + std::to_string(p) + ", logits row " + std::to_string(w) + " differs through forward");
        }
        for (auto& s : seqs) fresh->reset(s);
        require(rows > 0, what + ": no logits rows replayed");
    }
}

// A burst of four 512-token prompts on two CPU stages with a ubatch of 256 takes whole ubatches, every reply its reply alone.
void slices(const Make& one, const std::function<Make(size_t)>& split, const bpe::Tokenizer& tok, uint32_t vocab) {
    constexpr int kWide = 256;
    const size_t pool = 32 * kBlock;
    const auto run = [&](const std::vector<Req>& queued, const Req* arriving, std::vector<server::Scheduler::Retired>& passes,
                         std::vector<std::shared_ptr<server::Request>>& handles) {
        auto model = split(2)(pool, kWide);
        std::vector<Reply> got;
        server::Scheduler sched(*model, tok, kSeqs, 64, 2);
        // The arriving request is submitted on the scheduler thread as the first pass retires, so it is queued before that round's admissions.
        std::shared_ptr<server::Request> late;
        std::atomic<bool> sent{false};
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            passes.push_back(t);
            if (arriving && !sent.load()) {
                late = sched.submit(arriving->prompt, params_of(*arriving));
                sent.store(true);
            }
        };
        for (const Req& r : queued) handles.push_back(sched.submit(r.prompt, params_of(r)));
        Running runner(sched);
        try {
            for (auto& h : handles) got.push_back(drain(*h));
            if (arriving) {
                while (!sent.load()) std::this_thread::yield();
                handles.push_back(late);
                got.push_back(drain(*late));
            }
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        return got;
    };
    const auto alone_on_one = [&](const Req& r) {
        auto model = one(pool, kWide);
        return serve(*model, tok, kSeqs, {{r}}, nullptr, 1)[0];
    };
    // The burst: every prompt slice a whole ubatch.
    {
        std::vector<Req> burst;
        for (uint32_t i = 0; i < 4; ++i) burst.push_back({prompt_of(40 + i, 512, vocab), 1});
        std::vector<server::Scheduler::Retired> passes;
        std::vector<std::shared_ptr<server::Request>> handles;
        const std::vector<Reply> got = run(burst, nullptr, passes, handles);
        // The last of the burst may be read alone once the others have ended, and is then cut as a lone prompt is.
        for (const auto& t : passes)
            for (size_t e = 0; e < t.requests.size(); ++e)
                require(t.requests[e] == handles.back().get() || t.rows[e] == 1 || t.rows[e] == (size_t)kWide, "a burst of four prompts took a cut slice of " + std::to_string(t.rows[e]) + " rows");
        for (size_t i = 0; i < burst.size(); ++i) same(alone_on_one(burst[i]), got[i], "the burst, request " + std::to_string(i));
    }
    // A lone prompt: its first slice a quarter of it so both stages read while it is the only work, every slice after at least 128 rows but its last, at most a ubatch.
    {
        const std::vector<Req> lone{{prompt_of(44, 768, vocab), 1}};
        std::vector<server::Scheduler::Retired> passes;
        std::vector<std::shared_ptr<server::Request>> handles;
        const std::vector<Reply> got = run(lone, nullptr, passes, handles);
        std::vector<size_t> cut;
        for (const auto& t : passes)
            for (size_t e = 0; e < t.requests.size(); ++e) cut.push_back(t.rows[e]);
        require(!cut.empty() && cut[0] == 192, "a lone 768-token prompt's first slice took " + std::to_string(cut.empty() ? 0 : cut[0]) + " rows, against 192");
        for (size_t i = 0; i + 1 < cut.size(); ++i) require(cut[i] >= 128 && cut[i] <= (size_t)kWide, "a lone prompt's slice " + std::to_string(i) + " took " + std::to_string(cut[i]) + " rows");
        same(alone_on_one(lone[0]), got[0], "the lone prompt");
    }
}

// Short prompts beside a long one (docs/SERVER.md): a 60-token prompt arriving behind a 2000-token one, on one CPU and over two and three at P = S and 2S, is read before the long prompt is,
// and both replies are their replies alone.
void short_beside_long(const std::function<Make(size_t)>& split, const Make& one, const bpe::Tokenizer& tok, uint32_t vocab) {
    constexpr int kWide = 256;
    const size_t pool = 32 * kBlock;
    const Req long_one{prompt_of(60, 2000, vocab), 4}, short_one{prompt_of(61, 60, vocab), 4};
    const auto alone_on_one = [&](const Req& r) {
        auto model = one(pool, kWide);
        return serve(*model, tok, kSeqs, {{r}}, nullptr, 1)[0];
    };
    const Reply own_long = alone_on_one(long_one), own_short = alone_on_one(short_one);
    for (const size_t stages : {size_t(1), size_t(2), size_t(3)})
        for (const size_t passes : {stages, 2 * stages}) {
            if (stages == 1 && passes > 1) continue;
            const std::string where = "a short prompt behind a long one on " + std::to_string(stages) + " CPU" + (stages == 1 ? "" : "s") + " at P = " + std::to_string(passes);
            auto model = split(stages)(pool, kWide);
            server::Scheduler sched(*model, tok, kSeqs, 64, passes);
            std::vector<server::Scheduler::Retired> retired;
            std::shared_ptr<server::Request> late;
            std::atomic<bool> sent{false};
            // The short prompt is submitted on the scheduler thread as the long prompt's first pass retires, so the long one is mid-prompt.
            sched.on_retire = [&](const server::Scheduler::Retired& t) {
                retired.push_back(t);
                if (!sent.load()) {
                    late = sched.submit(short_one.prompt, params_of(short_one));
                    sent.store(true);
                }
            };
            auto first = sched.submit(long_one.prompt, params_of(long_one));
            Running runner(sched);
            Reply got_long, got_short;
            try {
                got_long = drain(*first);
                while (!sent.load()) std::this_thread::yield();
                got_short = drain(*late);
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
            // The pass that ends each prompt: the short one's must retire before the long one's.
            size_t long_end = retired.size(), short_end = retired.size();
            for (size_t p = 0; p < retired.size(); ++p)
                for (size_t e = 0; e < retired[p].requests.size(); ++e) {
                    if (retired[p].from[e] + retired[p].rows[e] != retired[p].requests[e]->prompt_tokens()) continue;
                    if (retired[p].requests[e] == first.get()) long_end = std::min(long_end, p);
                    if (retired[p].requests[e] == late.get()) short_end = std::min(short_end, p);
                }
            require(short_end < long_end && long_end < retired.size(), where + ": the short prompt ended in pass " + std::to_string(short_end) + ", not before the long one's " + std::to_string(long_end));
            same(own_long, got_long, where + ", the long prompt");
            same(own_short, got_short, where + ", the short prompt");
            ++checks;
        }
}

// The steady load at every run without logprobs, so no row is copied out of a pass's logits: every id its id alone, where the row is copied for its values, and no values.
void in_place(const Make& one, const std::function<Make(size_t)>& split, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t pool = 32 * kBlock;
    const std::vector<Req> reqs = steady_load(vocab);
    const std::vector<Reply> ref = alone(one, tok, pool, reqs);
    for (const Run& run : runs()) {
        const std::string what = "the steady load without logprobs on " + name(run);
        auto model = split(run.stages)(pool, kUbatch);
        std::vector<Reply> got;
        {
            server::Scheduler sched(*model, tok, kSeqs, 64, run.passes);
            std::vector<std::shared_ptr<server::Request>> handles;
            for (const Req& r : reqs) {
                server::SampleParams p = params_of(r);
                p.logprobs = false;
                p.top_logprobs = 0;
                handles.push_back(sched.submit(r.prompt, p));
            }
            Running runner(sched);
            try {
                for (auto& h : handles) got.push_back(drain(*h));
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
        }
        for (size_t i = 0; i < reqs.size(); ++i) {
            require(got[i].size() == ref[i].size(), what + ", request " + std::to_string(i) + ": " + std::to_string(got[i].size()) + " tokens against " +
                    std::to_string(ref[i].size()) + " alone");
            for (size_t t = 0; t < got[i].size(); ++t)
                require(got[i][t].id == ref[i][t].id && got[i][t].top.empty() && got[i][t].logprob == 0.0f,
                        what + ", request " + std::to_string(i) + ": token " + std::to_string(t) + " differs from alone or carries values");
        }
    }
}

// `reqs` on `run` over a fresh model in `model`, whose last device runs `hook` with the requests and its count of submissions at each; their replies and how each ended.
struct Ended {
    std::vector<Reply> replies;
    std::vector<std::string> finish, error;
    uint64_t continued = 0;   // the scheduler's passes that continued a prompt (Stats::continued)
};
Ended hooked_run(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, const Run& run, size_t pool,
                 const std::function<void(const std::vector<std::shared_ptr<server::Request>>&, size_t)>& hook,
                 const std::vector<Req>& reqs, std::unique_ptr<infer::Model>& model) {
    const std::vector<std::shared_ptr<Hooked>> devices = hooked(run.stages, false);
    model = on(weights, [&devices] { return std::vector<backend::BackendPtr>(devices.begin(), devices.end()); })(pool, kUbatch);
    Ended out;
    {
        server::Scheduler sched(*model, tok, kSeqs, 64, run.passes, false, 0, nullptr, 0, true, {});
        std::vector<std::shared_ptr<server::Request>> h;
        for (const Req& r : reqs) h.push_back(sched.submit(r.prompt, params_of(r)));
        size_t submits = 0;
        devices.back()->hook = [&] { hook(h, ++submits); };
        Running runner(sched);
        try {
            for (auto& r : h) {
                out.replies.push_back(collect(*r, true));
                out.finish.push_back(r->finish());
                out.error.push_back(r->error());
            }
            const auto work = sched.stats();
            out.continued = work.continued;
            ledger(work, *model, name(run));
            uint64_t published = 0;
            for (const Reply& reply : out.replies) published += reply.size();
            require(work.published_tokens == published, "cancelled or failed passes changed published output accounting");
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    for (auto& d : devices) d->hook = nullptr;
    return out;
}

// Four capped requests, one sampled, two with prompts past the ubatch.
std::vector<Req> four(uint32_t vocab) {
    return {{prompt_of(11, 20, vocab), 200}, {prompt_of(12, 7, vocab), 200, {}, 0.9f, 5}, {prompt_of(13, 30, vocab), 200}, {prompt_of(14, 3, vocab), 200}};
}

// A request cancelled from inside the last stage's twelfth and thirteenth submissions, one of which records a pass it is in: it ends cancelled with its ids alone so far, the others with their replies whole.
void cancelled(const gguf::GGUFModel& weights, const Make& one, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t pool = 16 * kBlock;
    const std::vector<Req> reqs = four(vocab);
    const std::vector<Reply> ref = alone(one, tok, pool, reqs);
    for (const Run& run : runs())
        for (size_t at : {12, 13}) {
            const std::string what = "a request cancelled at the last stage's submission " + std::to_string(at) + " on " + name(run);
            std::unique_ptr<infer::Model> model;
            const Ended e = hooked_run(weights, tok, run, pool, [at](const std::vector<std::shared_ptr<server::Request>>& h, size_t n) {
                if (n == at) h[0]->cancel();
            }, reqs, model);
            // A cancelled request's rows are dropped unread, so its tokens read after the cancel carry no values: its ids must be a prefix of its ids alone.
            require(e.finish[0] == "cancel" && e.replies[0].size() < ref[0].size(), what + ": it ended with " + e.finish[0] + " after " +
                    std::to_string(e.replies[0].size()) + " tokens");
            for (size_t t = 0; t < e.replies[0].size(); ++t)
                require(e.replies[0][t].id == ref[0][t].id, what + ": its token " + std::to_string(t) + " differs from alone");
            for (size_t i = 1; i < reqs.size(); ++i) {
                require(e.finish[i] == "length", what + ": request " + std::to_string(i) + " ended with " + e.finish[i]);
                same(ref[i], e.replies[i], what + ", request " + std::to_string(i));
            }
            whole_pool_free(*model, pool, vocab, what);
        }
}

// The harness's own checks: a request whose first pass fails is refused by collect(), and two replies without a token are refused by same().
void failure_refused(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab) {
    const auto refused = [](const std::function<void()>& check) {
        try {
            check();
        } catch (const std::runtime_error& e) {
            return std::string(e.what());
        }
        return std::string();
    };
    const Req lone{prompt_of(11, 20, vocab), 8};
    const std::vector<std::shared_ptr<Hooked>> devices = hooked(1, false);
    auto model = on(weights, [&devices] { return std::vector<backend::BackendPtr>(devices.begin(), devices.end()); })(16 * kBlock, kUbatch);
    server::Scheduler sched(*model, tok, kSeqs, 64, 1, false, 0, nullptr, 0, true, {});
    const auto r = sched.submit(lone.prompt, params_of(lone));
    devices.back()->hook = [] { throw std::runtime_error("injected"); };
    Running runner(sched);
    const std::string why = refused([&] { collect(*r); });
    sched.stop();
    runner.join();
    devices.back()->hook = nullptr;
    require(r->finish() == "error" && r->error() == "injected", std::string("the planted request ended with ") + r->finish() + " " + r->error());
    require(why.find("injected") != std::string::npos, "collect() took a request that failed: " + (why.empty() ? "no refusal" : why));
    require(!refused([] { same(Reply{}, Reply{}, "two empty replies"); }).empty(), "same() took two replies without a token as equal");
}

// Waits for what `sent`'s requests are to reach; a wait that ends first says how each of them stood then, with the error it named.
void within_or_stand(std::chrono::seconds limit, const std::function<bool()>& done, const std::string& what, const std::function<std::vector<std::shared_ptr<server::Request>>()>& sent) {
    try {
        within(limit, done, what, "within " + std::to_string(limit.count()) + " seconds");
    } catch (const std::runtime_error& e) {
        std::string stood;
        size_t i = 0;
        for (const auto& r : sent()) stood += ", request " + std::to_string(i++) + (r->finish().empty() ? " runs on" : " ended with " + r->finish() + " " + r->error());
        throw std::runtime_error(e.what() + stood);
    }
}

// A throw in a round with the passes of two replies in flight over two stages: a runtime error ends both and the next reply is as alone.
// A logic error ends the loop: every request ends, later ones are refused, and the failure is said, here with no memory left for the scheduler's thread.
void loop_failures(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    const std::vector<Req> reqs{{prompt_of(3, 40, vocab), 60}, {prompt_of(5, 30, vocab), 60}, {prompt_of(7, 30, vocab), 6}};
    const std::vector<Reply> ref = alone(on(weights, [] { return cpus(1); }), tok, pool, reqs);
    for (const bool logic : {false, true}) {
        const std::string what = logic ? "a logic error in a round: " : "a runtime error in a round: ";
        auto model = on(weights, [] { return cpus(2); })(pool, kUbatch);
        server::Scheduler sched(*model, tok, kSeqs, 64, 2);
        const std::logic_error broken("planted: a broken rule of the scheduler");
        std::atomic<bool> thrown{false};
        std::atomic<size_t> told{0};
        size_t seen = 0;
        sched.on_flights = [&](const std::vector<server::Flight>& f) {
            if (thrown || f.size() < 2 || ++seen < 6) return;
            thrown = true;
            if (!logic) throw std::runtime_error("planted: a round that fails");
            no_memory = true;
            throw broken;
        };
        sched.on_failed = [&](const std::string&) { ++told; };
        const auto a = sched.submit(reqs[0].prompt, params_of(reqs[0])), b = sched.submit(reqs[1].prompt, params_of(reqs[1]));
        Running runner(sched, [&] {
            runs_short = true;
            sched.run();
        });
        // Ahead of the runner's end where a check throws, since a loop without memory never ends.
        struct Refill {
            ~Refill() { no_memory = false; }
        } refill;
        within_or_stand(std::chrono::seconds(60), [&] { return !a->finish().empty() && !b->finish().empty(); }, what + "a request never ended", [&] { return std::vector{a, b}; });
        // The scheduler's thread gets its memory back only after both requests have ended without it.
        no_memory = false;
        require(thrown && a->finish() == "error" && b->finish() == "error" && !a->error().empty() && !b->error().empty(), what + "the two replies did not both end with the error");
        std::string hang;
        try {
            within_or_stand(std::chrono::seconds(0), [] { return false; }, "a wait", [&] { return std::vector{a, b}; });
        } catch (const std::runtime_error& e) {
            hang = e.what();
        }
        require(hang.find("request 0 ended with error " + a->error()) != std::string::npos && hang.find("request 1 ended with error " + b->error()) != std::string::npos, what + "a wait that ended first does not say the requests' errors: " + hang);
        if (logic) {
            std::string refusal;
            try {
                sched.submit(reqs[2].prompt, params_of(reqs[2]));
            } catch (const server::NotServing& e) {
                refusal = e.what();
            }
            require(!refusal.empty() && !sched.failure().empty(), what + "a later request was not refused");
        } else {
            const auto next = sched.submit(reqs[2].prompt, params_of(reqs[2]));
            same(ref[2], drain(*next), what + "the request after it");
            sched.stop();
        }
        runner.join();
        require(told == (logic ? 1u : 0u) && sched.failure().empty() == !logic, what + "the failure was not said as it is");
        ++checks;
    }
}

// The last stage's twentieth submission throws, failing the pass it records: that pass's requests end with the error, and with passes in flight beside it the others run to their ends as alone.
void failed(const gguf::GGUFModel& weights, const Make& one, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t pool = 16 * kBlock;
    const std::vector<Req> reqs = four(vocab);
    const std::vector<Reply> ref = alone(one, tok, pool, reqs);
    for (const Run& run : runs()) {
        const std::string what = "a stage failing on " + name(run);
        std::unique_ptr<infer::Model> model;
        const Ended e = hooked_run(weights, tok, run, pool, [](const std::vector<std::shared_ptr<server::Request>>&, size_t n) {
            if (n == 20) throw std::runtime_error("injected");
        }, reqs, model);
        size_t errors = 0;
        for (size_t i = 0; i < reqs.size(); ++i) {
            if (e.finish[i] == "error") {
                require(e.error[i] == "injected", what + ": request " + std::to_string(i) + " ended with the error " + e.error[i]);
                same(ref[i], e.replies[i], what + ", request " + std::to_string(i) + " before the failure", true);
                ++errors;
                continue;
            }
            require(e.finish[i] == "length", what + ": request " + std::to_string(i) + " ended with " + e.finish[i]);
            same(ref[i], e.replies[i], what + ", request " + std::to_string(i));
        }
        // Four decoding requests share the passes in flight evenly once the passes fill the stages, so a failed pass takes some and leaves the rest.
        const bool shared = run.passes >= run.stages && run.passes > 1;
        require(errors > 0 && (!shared || errors < reqs.size()),
                what + ": " + std::to_string(errors) + " of " + std::to_string(reqs.size()) + " requests ended with the error");
        whole_pool_free(*model, pool, vocab, what);
    }
}

// A lone prompt whose slice fails at the last stage while the slice after it is in flight at an earlier one: the request ends with the error and the pool comes back whole.
// The last stage takes 2 ms a submission, so a slice waits there and the next continues behind it.
void failed_continued(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t pool = 16 * kBlock;
    const std::vector<Req> lone{{prompt_of(7, 300, vocab), 3}};
    for (const Run& run : runs()) {
        if (run.stages < 2 || run.passes < run.stages) continue;
        for (size_t at : {size_t(2), size_t(3)}) {
            const std::string what = "a continued prompt's slice failing at the last stage's submission " + std::to_string(at) + " on " + name(run);
            std::unique_ptr<infer::Model> model;
            const Ended e = hooked_run(weights, tok, run, pool, [at](const std::vector<std::shared_ptr<server::Request>>&, size_t n) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                if (n == at) throw std::runtime_error("injected");
            }, lone, model);
            require(e.finish[0] == "error" && e.error[0] == "injected", what + ": it ended with " + e.finish[0]);
            require(e.continued > 0, what + ": no slice continued another, so none was in flight beside the failing one");
            whole_pool_free(*model, pool, vocab, what);
        }
    }
}

// Stages that fail while a prompt's three slices are in flight, one in each stage of a split over three devices: any one stage, or several at once, the first on the scheduler's thread and the others on their own.
// The failed requests end with the error and give their blocks back, no history of theirs kept, and the others and a request sent after them get their replies as alone.
void failed_in_flight(const gguf::GGUFModel& weights, const Make& one, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t pool = 16 * kBlock, stages = 3;
    const Req next{prompt_of(8, 40, vocab), 12};
    const std::vector<Req> reqs{{prompt_of(7, 300, vocab), 3}, {prompt_of(12, 7, vocab), 60}, {prompt_of(9, 200, vocab), 20}};
    const std::vector<Reply> ref = alone(one, tok, pool, reqs);
    const Reply next_ref = alone(one, tok, pool, {next})[0];
    // The first `n` requests with `at` run at each submission of a stage's work, given the stage and its count; the number that ended with the error.
    const auto run = [&](const std::string& what, size_t passes, size_t n, const std::function<void(size_t, size_t)>& at) {
        const std::vector<std::shared_ptr<Hooked>> devices = hooked(stages, true);
        auto model = on(weights, [&devices] { return std::vector<backend::BackendPtr>(devices.begin(), devices.end()); })(pool, kUbatch);
        size_t errors = 0;
        {
            server::Scheduler sched(*model, tok, kSeqs, 64, passes, false, 0, nullptr, 0, true, {});
            for (size_t s = 0; s < stages; ++s)
                devices[s]->hook = [&at, d = devices[s].get(), s, count = size_t(0)]() mutable {
                    if (d->computed.exchange(false)) at(s, ++count);
                };
            std::vector<std::shared_ptr<server::Request>> h;
            for (size_t i = 0; i < n; ++i) h.push_back(sched.submit(reqs[i].prompt, params_of(reqs[i])));
            Running runner(sched);
            for (size_t i = 0; i < n; ++i) {
                const std::string which = what + ", request " + std::to_string(i);
                const Reply got = collect(*h[i], true);
                const bool failed = h[i]->finish() == "error";
                require(failed ? h[i]->error() == "injected" : h[i]->finish() == "length", which + " ended with " + h[i]->finish() + " " + h[i]->error());
                same(ref[i], got, which, failed);
                errors += failed;
            }
            const server::Scheduler::Stats ended = sched.stats();
            same(next_ref, drain(*sched.submit(next.prompt, params_of(next))), what + ", the request after the failure");
            ledger(ended, *model, what);
            require(ended.donors + errors <= n, what + ": a history was kept of a request that failed");
            sched.stop();
            runner.join();
        }
        for (auto& d : devices) d->hook = nullptr;
        whole_pool_free(*model, pool, vocab, what);
        return errors;
    };
    const auto named = [&](size_t failing) {
        std::string s;
        for (size_t i = 0; i < stages; ++i)
            if (failing >> i & 1) s += (s.empty() ? "" : " and ") + std::to_string(i);
        return s;
    };
    for (size_t passes : {stages, stages + 1, 2 * stages}) {
        for (size_t failing = 1; failing < size_t(1) << stages; ++failing) {
            const std::string what = "a lone prompt failing at stage " + named(failing) + " of three at P = " + std::to_string(passes);
            std::atomic<size_t> held{0};
            // Slice i stands in stage 2 - i until all three stand: slice 2 is formed after its round has given the other two to their stages' threads. Then the failing stages throw and the others end a little later.
            const size_t errors = run(what, passes, 1, [&](size_t s, size_t count) {
                if (count != stages - s) return;
                ++held;
                for (const WaitEnd end(std::chrono::seconds(60)); held < stages;) {
                    if (end.passed()) throw std::runtime_error("only " + std::to_string(held) + " slices stood in flight at once");
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                if (failing >> s & 1) throw std::runtime_error("injected");
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            });
            require(errors == 1, what + ": it did not end with the error");
        }
    }
    // Beside a reply and another prompt, whichever pass the submission falls in.
    size_t errors = 0, sent = 0;
    for (size_t passes : {stages + 1, 2 * stages}) {
        for (size_t failing : {size_t(2), size_t(6)}) {
            for (size_t at : {size_t(2), size_t(5), size_t(9)}) {
                const std::string what = "three requests, stage " + named(failing) + " of three failing at submission " + std::to_string(at) + " at P = " + std::to_string(passes);
                const size_t failed = run(what, passes, reqs.size(), [&](size_t s, size_t count) {
                    if (count == at && (failing >> s & 1)) throw std::runtime_error("injected");
                });
                require(failed > 0, what + ": no request ended with the error");
                errors += failed, sent += reqs.size();
            }
        }
    }
    require(errors < sent, "every request beside a failing one ended with it");
    ++checks;
}

// A stop from inside the first stage's twelfth submission: every request ends cancelled, and the ledger and the pool hold nothing.
void stopped(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t pool = 16 * kBlock;
    for (const Run& run : runs()) {
        const std::string what = "a stop from inside a stage on " + name(run);
        const std::vector<std::shared_ptr<Hooked>> devices = hooked(run.stages, false);
        auto model = on(weights, [&devices] { return std::vector<backend::BackendPtr>(devices.begin(), devices.end()); })(pool, kUbatch);
        {
            server::Scheduler sched(*model, tok, kSeqs, 64, run.passes, false, 0, nullptr, 0, true, {});
            std::vector<std::shared_ptr<server::Request>> h;
            for (const Req& r : four(vocab)) h.push_back(sched.submit(r.prompt, params_of(r)));
            size_t submits = 0;
            devices.front()->hook = [&] { if (++submits == 12) sched.stop(); };
            Running runner(sched);
            runner.join();
            devices.front()->hook = nullptr;
            for (auto& r : h) {
                collect(*r);
                require(r->finish() == "cancel", what + ": a request ended with " + r->finish());
            }
            const auto s = sched.stats();
            require(s.active == 0 && s.queued == 0 && s.paused == 0 && s.donors == 0 && s.in_flight == 0, what + ": requests, donors or passes were left once it stopped");
            for (size_t p = 0; p < s.reserved.size(); ++p) require(s.reserved[p] == 0, what + ": the ledger holds blocks once it stopped");
        }
        whole_pool_free(*model, pool, vocab, what);
    }
}

// Work advances while requests are running, cached rows are skipped, and a split counts each row and published token once.
void live_work(const Make& one, const std::function<Make(size_t)>& split, const bpe::Tokenizer& tok, uint32_t vocab) {
    size_t callback_checks = 0;
    std::string callback_error;
    const auto callback_require = [&](bool ok, const std::string& what) {
        ++callback_checks;
        if (!ok && callback_error.empty()) callback_error = what;
        return ok;
    };
    {
        auto model = one(32 * kBlock, kUbatch);
        server::Scheduler sched(*model, tok, 1, 64);
        const Req request{prompt_of(3, 5, vocab), 1};
        const auto h = sched.submit(request.prompt, params_of(request));
        size_t retired = 0;
        sched.on_retire = [&](const server::Scheduler::Retired&) {
            ++retired;
            const auto s = sched.stats();
            callback_require(!s.live.total && !s.live.count && !s.live.sample_elapsed_ms &&
                             !s.live.prefilled_tokens && !s.live.published_tokens, "short request was sampled before demand");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        };
        Running runner(sched);
        server::Scheduler::LiveRequests final, repeated;
        try {
            drain(*h);
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            do {
                final = sched.stats().live;
                if (final.published_tokens == 1) break;
                require(std::chrono::steady_clock::now() < until, "short completed request never reached its empty live snapshot");
                std::this_thread::yield();
            } while (true);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            repeated = sched.stats().live;
        } catch (...) {
            sched.stop(); runner.join(); throw;
        }
        sched.stop(); runner.join();
        require(retired == 1 && !final.total && !final.count && final.sample_elapsed_ms > 0 &&
                final.prefilled_tokens == request.prompt.size() && final.published_tokens == 1,
                "short request's final snapshot lost completed work or its sample time");
        require(final.sample_elapsed_ms == repeated.sample_elapsed_ms && final.prefilled_tokens == repeated.prefilled_tokens &&
                final.published_tokens == repeated.published_tokens, "idle polls changed the short request's final sample");
    }
    for (const Run run : {Run{1, 1}, Run{2, 2}}) {
        auto model = run.stages == 1 ? one(32 * kBlock, kUbatch) : split(run.stages)(32 * kBlock, kUbatch);
        server::Scheduler sched(*model, tok, kSeqs, 64, run.passes);
        const auto empty = sched.stats();
        require(empty.prefilled_tokens == 0 && empty.published_tokens == 0 &&
                empty.live.prefilled_tokens == 0 && empty.live.published_tokens == 0, "new scheduler has nonzero work");
        bool prompt_running = false, output_running = false, monotonic = true;
        bool live_prompt = false, live_output = false, live_reuse = false;
        std::map<uint64_t, server::Scheduler::RequestView> observed;
        uint64_t sampled = 0;
        uint64_t last_prompt = 0, last_output = 0;
        sched.on_retire = [&](const server::Scheduler::Retired&) {
            const auto s = sched.stats();
            monotonic = monotonic && s.prefilled_tokens >= last_prompt && s.published_tokens >= last_output;
            last_prompt = s.prefilled_tokens;
            last_output = s.published_tokens;
            prompt_running = prompt_running || (s.finished == 0 && s.prefilled_tokens > 0);
            output_running = output_running || (s.finished == 0 && s.published_tokens > 0);
            if (!callback_require(s.live.count <= s.live.limit && s.live.count <= s.live.total, "live request snapshot exceeds its bound")) return;
            callback_require(s.live.prefilled_tokens <= s.prefilled_tokens && s.live.published_tokens <= s.published_tokens,
                    "snapshot work is ahead of current cumulative work");
            const auto repeated = sched.stats().live;
            callback_require(repeated.sample_elapsed_ms == s.live.sample_elapsed_ms && repeated.prefilled_tokens == s.live.prefilled_tokens &&
                    repeated.published_tokens == s.live.published_tokens, "polls changed work before a scheduler boundary");
            callback_require(s.live.sample_elapsed_ms >= sampled, "live request sample time decreased");
            sampled = s.live.sample_elapsed_ms;
            std::set<uint64_t> ids;
            for (size_t i = 0; i < s.live.count; ++i) {
                const auto& r = s.live.items[i];
                callback_require(r.id && ids.insert(r.id).second, "live requests have invalid or repeated identities");
                const auto before = observed.find(r.id);
                if (before != observed.end()) {
                    const auto& old = before->second;
                    callback_require(r.prefilled_tokens >= old.prefilled_tokens && r.published_tokens >= old.published_tokens &&
                            r.elapsed_ms >= old.elapsed_ms && r.prompt_tokens == old.prompt_tokens, "live request counters decreased or identity changed");
                }
                observed[r.id] = r;
                live_prompt = live_prompt || (std::string(r.phase) == "prefill" && r.prefilled_tokens > 0);
                live_output = live_output || (std::string(r.phase) == "generate" && r.published_tokens > 0);
                live_reuse = live_reuse || r.reused_tokens > 0;
                callback_require(r.reused_tokens <= r.prompt_tokens && r.prefilled_tokens <= r.prompt_tokens - r.reused_tokens,
                        "live prompt work includes reused or generated rows on an unpaused request");
                callback_require(r.prefilled_tokens <= s.live.prefilled_tokens && r.published_tokens <= s.live.published_tokens,
                        "live request work exceeds its snapshot's aggregate work");
            }
        };
        const Req first{prompt_of(5, 513, vocab), 8};
        std::vector<std::shared_ptr<server::Request>> handles;
        uint64_t expected_prompt = 0, expected_output = 0;
        std::atomic<bool> polling{true}, poll_ok{true};
        std::thread poller([&] {
            uint64_t last_sample = 0;
            while (polling.load()) {
                const auto s = sched.stats();
                if (s.live.count > s.live.limit || s.live.count > s.live.total || s.live.sample_elapsed_ms < last_sample) poll_ok.store(false);
                last_sample = s.live.sample_elapsed_ms;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        });
        Running runner(sched);
        try {
            handles.push_back(sched.submit(first.prompt, params_of(first)));
            expected_output += drain(*handles.back()).size();
            // The repeated prompt can reuse the first request's donor while another prompt starts beside it.
            handles.push_back(sched.submit(first.prompt, params_of(first)));
            const Req other{prompt_of(7, 257, vocab), 8};
            handles.push_back(sched.submit(other.prompt, params_of(other)));
            expected_output += drain(*handles[1]).size();
            expected_output += drain(*handles[2]).size();
        } catch (...) {
            sched.stop();
            runner.join();
            polling.store(false);
            poller.join();
            throw;
        }
        const auto idle_until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (sched.stats().live.total && std::chrono::steady_clock::now() < idle_until) std::this_thread::yield();
        const auto idle = sched.stats().live;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const auto idle_again = sched.stats().live;
        const bool idle_ok = !idle.total && !idle.count && !idle_again.total && idle.sample_elapsed_ms == idle_again.sample_elapsed_ms &&
                             idle.prefilled_tokens == idle_again.prefilled_tokens && idle.published_tokens == idle_again.published_tokens;
        sched.stop();
        runner.join();
        polling.store(false);
        poller.join();
        for (const auto& r : handles) expected_prompt += r->prompt_tokens() - r->reused();
        const auto done = sched.stats();
        require(monotonic, "work counters decreased");
        require(prompt_running && output_running, "work did not advance before the first request finished");
        require(poll_ok.load() && live_prompt && live_output && observed.size() == 3, "live requests did not advance safely through their phases");
        require(done.live.count == 0 && done.live.total == 0, "ended requests remain in the live snapshot");
        require(idle_ok, "idle polling advanced the cached snapshot or retained ended requests");
        require(done.prefilled_tokens == expected_prompt, "retired prompt work includes cached, generated or duplicate stage rows");
        require(done.published_tokens == expected_output, "published work differs from the channels' tokens");
        require(done.live.prefilled_tokens == expected_prompt && done.live.published_tokens == expected_output,
                "final empty snapshot lost cumulative work of completed requests");
        if (!model->keeps_state()) require(handles[1]->reused() > 0 && live_reuse, "the work check did not exercise a cached prompt");
    }
    auto model = one(32 * kBlock, kUbatch);
    server::Scheduler bounded(*model, tok, 1, 70);
    const Req request{prompt_of(9, 513, vocab), 2};
    std::vector<std::shared_ptr<server::Request>> waiting;
    for (size_t i = 0; i < 70; ++i) waiting.push_back(bounded.submit(request.prompt, params_of(request)));
    bool saw_bound = false, first_poll = true;
    bounded.on_retire = [&](const server::Scheduler::Retired&) {
        const auto s = bounded.stats();
        if (first_poll) {
            callback_require(!s.live.total && !s.live.count && !s.live.sample_elapsed_ms &&
                             !s.live.prefilled_tokens && !s.live.published_tokens, "an unrequested snapshot was collected");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            const auto repeated = bounded.stats();
            callback_require(repeated.live.sample_elapsed_ms == s.live.sample_elapsed_ms && repeated.live.total == s.live.total &&
                    repeated.live.prefilled_tokens == s.live.prefilled_tokens && repeated.live.published_tokens == s.live.published_tokens,
                    "polls changed a snapshot before a scheduler boundary");
            first_poll = false;
        }
        if (saw_bound || !s.live.count) return;
        callback_require(s.live.total == 70 && s.live.count == 64 && s.live.total - s.live.count == 6, "live request truncation lost its total or cap");
        callback_require(s.live.items[0].id == 1 && std::string(s.live.items[0].phase) == "prefill", "queued requests hid the active request");
        saw_bound = true;
        for (size_t i = 1; i < waiting.size(); ++i) waiting[i]->cancel();
    };
    Running runner(bounded);
    try {
        drain(*waiting[0]);
        for (size_t i = 1; i < waiting.size(); ++i) {
            require(collect(*waiting[i]).empty() && waiting[i]->finish() == "cancel", "a queued cancelled request published tokens");
        }
    } catch (...) {
        bounded.stop(); runner.join(); throw;
    }
    const auto cancel_until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (bounded.stats().live.total && std::chrono::steady_clock::now() < cancel_until) std::this_thread::yield();
    const bool cleared = !bounded.stats().live.total;
    bounded.stop();
    runner.join();
    require(saw_bound && cleared && bounded.stats().live.count == 0, "bounded snapshot or cancellation cleanup was not observed");
    checks += callback_checks;
    require(callback_error.empty(), callback_error);
}

// Every case over `weights`, served one pass at a time on one CPU and with passes in flight on splits.
void cases(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const Make one = on(weights, [] { return cpus(1); });
    const auto split = [&weights](size_t stages) { return on(weights, [stages] { return cpus(stages); }); };
    failure_refused(weights, tok, vocab);
    live_work(one, split, tok, vocab);
    // Passes in flight need a pipelined split, and one CPU runs one at a time.
    {
        auto model = one(kBlock, kUbatch);
        bool refused = false;
        try {
            server::Scheduler sched(*model, tok, kSeqs, 64, 2);
        } catch (const std::runtime_error& e) {
            refused = std::string(e.what()).find("passes in flight") != std::string::npos;
        }
        require(refused, "two passes in flight on one CPU were not refused");
    }
    paused(one, split, tok, vocab);
    replayed(one, split, tok, vocab);
    slices(one, split, tok, vocab);
    short_beside_long(split, one, tok, vocab);
    in_place(one, split, tok, vocab);
    cancelled(weights, one, tok, vocab);
    failed(weights, one, tok, vocab);
    failed_continued(weights, tok, vocab);
    failed_in_flight(weights, one, tok, vocab);
    stopped(weights, tok, vocab);
}

// Two CPUs taking their layers in two runs each (stage rounds, docs/MULTI-DEVICE.md): four stages on two devices, the paused and the held load at P = 1, 2, 3 and 4 and at the scheduler's own P, every reply its reply alone on one CPU.
void stage_rounds(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const Make one = on(weights, [] { return cpus(1); });
    const Make two = on(weights, [] { return cpus(2); }, 8, 0, 0, 0, false, 1, {}, 2);
    const std::vector<Req> reqs = paused_load(vocab), held = held_load(vocab);
    const std::vector<Reply> ref = alone(one, tok, 8 * kBlock, reqs), held_ref = alone(one, tok, 9 * kBlock, held);
    for (size_t passes : {size_t(0), size_t(1), size_t(2), size_t(3), size_t(4)}) {
        const std::string where = "two CPUs in two rounds at P = " + (passes ? std::to_string(passes) : std::string("the scheduler's"));
        auto model = two(8 * kBlock, kUbatch);
        require(model->stage_count() == 4 && model->stage_devices() == 2, where + ": the stages are not two rounds of two devices");
        server::Scheduler::Stats s;
        const std::vector<Reply> got = serve(*model, tok, kSeqs, {reqs}, &s, passes);
        require(s.passes == (passes ? passes : 3), where + ": the scheduler kept " + std::to_string(s.passes) + " passes in flight");
        require(s.pauses > 0, "the paused load on " + where + ": nothing paused");
        for (size_t i = 0; i < reqs.size(); ++i) same(ref[i], got[i], "the paused load on " + where + ", request " + std::to_string(i));
        model = two(9 * kBlock, kUbatch);
        const std::vector<Reply> kept = serve(*model, tok, kSeqs, {held}, &s, passes);
        for (size_t i = 0; i < held.size(); ++i) same(held_ref[i], kept[i], "the held load on " + where + ", request " + std::to_string(i));
        ++checks;
    }
}

// The loads over tensor groups of two CPUs (docs/TENSOR-SPLIT.md, step 2): every reply on 1, 2 and 3 stages of width 2 at each P its reply alone on one group with one pass in flight, since a group gives its own bits, not one CPU's.
void grouped(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const Make one = on(weights, [] { return cpus(2); }, 8, 0, 0, 0, false, 2);
    const auto split = [&weights](size_t stages) { return on(weights, [stages] { return cpus(2 * stages); }, 8, 0, 0, 0, false, 2); };
    paused(one, split, tok, vocab);
    replayed(one, split, tok, vocab);
}

// Two stages of CPU groups over a routed model at P = 2 and 4: each stage's thread records routed layers, which rebuild the run list of their rows, while the other stage's thread records its own; every reply its reply alone on one group.
void routed_groups(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    const std::vector<Req> reqs = steady_load(vocab);
    const std::vector<Reply> ref = alone(on(weights, [] { return cpus(2); }, 8, 0, 0, 0, false, 2), tok, pool, reqs);
    const Make split = on(weights, [] { return cpus(4); }, 8, 0, 0, 0, false, 2);
    for (const size_t passes : {size_t(2), size_t(4)}) {
        auto model = split(pool, kUbatch);
        server::Scheduler::Stats s;
        const std::vector<Reply> got = serve(*model, tok, kSeqs, {reqs}, &s, passes);
        require(s.passes == passes, "routed layers over two stages of groups: the scheduler kept " + std::to_string(s.passes) + " passes in flight");
        for (size_t i = 0; i < reqs.size(); ++i) same(ref[i], got[i], "routed layers over two stages of groups at P = " + std::to_string(passes) + ", request " + std::to_string(i));
    }
}

// A layer split whose stages are no CPU's, as a split over devices is: the paused and the held load at each P, every reply its reply alone.
// Then the rule by the threads that submit: a request alone by the scheduler's thread only, the steady load by more than one (recorded_apart).
struct Submitters {
    std::mutex m;
    std::set<std::thread::id> threads;
    size_t count() {
        std::lock_guard<std::mutex> lk(m);
        return threads.size();
    }
    void clear() {
        std::lock_guard<std::mutex> lk(m);
        threads.clear();
    }
};
struct NoCpu : backend::CpuBackend {
    Submitters* seen;
    // The CPU's collective takes CPU members, which these are for as long as one is made.
    static inline thread_local bool joining = false;
    explicit NoCpu(Submitters* s) : seen(s) { set_threads(1); }
    bool is_cpu() const override { return joining; }
    // It cannot tell its free memory, so a fit does not wait for it to settle.
    std::optional<size_t> memory_available() const override { return std::nullopt; }
    std::unique_ptr<backend::Collective> join(const std::vector<backend::Backend*>& members, size_t rows, size_t width, bool conv_reads = false) override {
        joining = true;
        std::unique_ptr<backend::Collective> c = CpuBackend::join(members, rows, width, conv_reads);
        joining = false;
        return c;
    }
    backend::Ticket submit() override {
        {
            std::lock_guard<std::mutex> lk(seen->m);
            seen->threads.insert(std::this_thread::get_id());
        }
        return CpuBackend::submit();
    }
};
void recorded_stages(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const Make one = on(weights, [] { return cpus(1); });
    Submitters seen;
    const auto split = [&weights, &seen](size_t stages) {
        return on(weights, [stages, &seen] {
            std::vector<backend::BackendPtr> v;
            for (size_t i = 0; i < stages; ++i) v.push_back(std::make_shared<NoCpu>(&seen));
            return v;
        });
    };
    paused(one, split, tok, vocab);
    // The same over stages of tensor groups of two such backends.
    const Make one_group = on(weights, [] { return cpus(2); }, 8, 0, 0, 0, false, 2);
    const auto groups = [&weights, &seen](size_t stages) {
        return on(weights, [stages, &seen] {
            std::vector<backend::BackendPtr> v;
            for (size_t i = 0; i < 2 * stages; ++i) v.push_back(std::make_shared<NoCpu>(&seen));
            return v;
        }, 8, 0, 0, 0, false, 2);
    };
    paused(one_group, groups, tok, vocab);
    const size_t pool = 32 * kBlock;
    const std::vector<Req> reqs = steady_load(vocab);
    const std::vector<Reply> ref = alone(one, tok, pool, reqs);
    for (const Run& run : runs()) {
        if (run.stages < 2 || run.passes < run.stages) continue;
        const std::string what = "stages that are no CPU's on " + name(run);
        auto model = split(run.stages)(pool, kUbatch);
        seen.clear();
        // A request alone whose prompt is one slice has one pass in flight at a time; a longer prompt's slices continue each other (continued) and are recorded on the stages' threads.
        same(ref[4], serve(*model, tok, kSeqs, {{reqs[4]}}, nullptr, run.passes)[0], what + ", a request alone");
        require(seen.count() == 1, what + ": " + std::to_string(seen.count()) + " threads submitted the stages of a lone request of one slice, against the scheduler's alone");
        model = split(run.stages)(pool, kUbatch);
        seen.clear();
        const std::vector<Reply> got = serve(*model, tok, kSeqs, {reqs}, nullptr, run.passes);
        require(seen.count() > 1, what + ": no stage of several requests' passes was recorded on a thread of its own");
        for (size_t i = 0; i < reqs.size(); ++i) same(ref[i], got[i], what + ", request " + std::to_string(i));
    }
}

// A backend that is no CPU's and takes `nap` a submission, so a split's stages run long enough for passes to wait between them.
struct Slow : NoCpu {
    std::chrono::milliseconds nap{0};
    Slow(Submitters* s, int ms) : NoCpu(s), nap(ms) {}
    backend::Ticket submit() override {
        std::this_thread::sleep_for(nap);
        return NoCpu::submit();
    }
};

// A scheduler whose stages have threads, made and destroyed at once, many times: a stage's thread that first runs as the scheduler is destroyed must still find its own record.
// It needs no assertion: the fault it guards is a crash, which the C++ library of the macOS build shows and those of the Linux and Windows builds hide (docs/STATUS.md, a stage's thread is given its record).
void made_and_destroyed(const gguf::GGUFModel& weights) {
    const bpe::Tokenizer tok(weights);
    Submitters seen;
    auto model = on(weights, [&seen] { return std::vector<backend::BackendPtr>{std::make_shared<NoCpu>(&seen)}; })(16 * kBlock, kUbatch);
    for (size_t i = 0; i < 400; ++i) server::Scheduler sched(*model, tok, kSeqs, 64, 0, false, 0, nullptr, 0, true, {});
    ++checks;
}

// A device that reports `room` bytes free and keeps the most it held allocated at once, so a buffer made and dropped, as a fit's passes are, is not counted twice.
struct Metered : NoCpu {
    struct Meter {
        std::mutex lock;
        size_t live = 0, peak = 0;
    };
    size_t room = 0;
    std::shared_ptr<Meter> meter = std::make_shared<Meter>();
    using NoCpu::NoCpu;
    std::optional<size_t> memory_available() const override { return room; }
    size_t decode_columns() const override { return 16; }
    size_t peak() const {
        std::lock_guard<std::mutex> held(meter->lock);
        return meter->peak;
    }
    backend::BufferPtr alloc(size_t bytes, backend::Memory where) override {
        backend::BufferPtr buffer = NoCpu::alloc(bytes, where);
        {
            std::lock_guard<std::mutex> held(meter->lock);
            meter->live += bytes;
            meter->peak = std::max(meter->peak, meter->live);
        }
        // The returned pointer shares the buffer and gives its bytes back to the meter when the last holder drops it.
        return backend::BufferPtr(buffer.get(), [buffer, bytes, meter = meter](backend::Buffer*) {
            std::lock_guard<std::mutex> held(meter->lock);
            meter->live -= bytes;
        });
    }
};

// A model fitted to a device's free memory as the command line asks for a server (`open_model`), then a scheduler made over it: the most bytes both held on the device at once, and the bytes of one KV block.
// Without `arena` the request leaves the draft rows out of a pass's rows, and without `logits` out of its logits rows, each as before the fix.
std::pair<size_t, size_t> fitted_server(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, size_t room, bool drafting, bool arena = true, bool logits = true) {
    Submitters seen;
    auto device = std::make_shared<Metered>(&seen);
    device->room = room;
    const size_t seqs = 16, slots = 1;
    infer::PlacementRequest request;
    request.names = {"device"};
    request.slots = slots;
    request.decode_rows = seqs;
    // Four drafts a request for 16 requests give the 64 draft rows a pass reserves at most.
    const size_t draft_max = drafting ? 4 : 0;
    request.draft_rows = arena ? server::Scheduler::draft_rows(seqs, draft_max) : 0;
    request.logit_rows = server::logit_rows(slots, logits ? server::Scheduler::logits_a_pass(seqs, draft_max) : seqs).size;
    infer::ModelOptions options;
    options.kv_tokens = size_t(1) << 20;
    options.mark_slots = drafting ? 4 : 0;
    options.mark_rows = drafting ? draft_max + 1 : 0;
    auto model = infer::place_model(infer::gguf_weights(weights), {device}, request, options).model;
    infer::spec::Lookup lookup;
    server::Scheduler sched(*model, tok, seqs, 64, 0, false, 0, drafting ? &lookup : nullptr, draft_max, false, {});
    return {device->peak(), model->kv_allocated_bytes() / (model->kv_tokens_total() / kBlock)};
}
// A drafter's rows come out of the fitted KV budget and not on top of it: fitted to the same free memory, a drafting server allocates within the room and no more than one without a drafter.
// Fitted without the draft rows in a pass's rows, in its logits rows, or in both as before the fix, it allocates more, so each half of the fix is seen alone.
void fitted_reservation(const gguf::GGUFModel& weights) {
    const bpe::Tokenizer tok(weights);
    // A room just below a KV block's edge: the logits rows alone are a quarter of a block on this model, and are seen only where the room leaves less than that.
    const size_t room = (size_t(24) << 20) + (size_t(52) << 10);
    const auto plain = fitted_server(weights, tok, room, false), drafting = fitted_server(weights, tok, room, true), before = fitted_server(weights, tok, room, true, false, false);
    const auto no_arena = fitted_server(weights, tok, room, true, false, true), no_logits = fitted_server(weights, tok, room, true, true, false);
    const std::string what = "a server fitted to " + std::to_string(room) + " bytes: " + std::to_string(plain.first) + " allocated without a drafter, " + std::to_string(drafting.first) +
                             " with one, " + std::to_string(before.first) + " with the draft rows left out of the fit, " + std::to_string(no_arena.first) + " out of a pass's rows alone, " +
                             std::to_string(no_logits.first) + " out of its logits rows alone, a KV block " + std::to_string(plain.second);
    // The drafts' rows, whole blocks together on this model, leave the fitted server at the bytes of one without a drafter.
    require(plain.first <= room && drafting.first <= room && drafting.first <= plain.first, what);
    require(before.first > plain.first + plain.second && no_arena.first > plain.first + plain.second && no_logits.first > plain.first, what + "; the comparison does not tell the fits apart");
}

// A CPU backend whose decode kernels hold 16 columns, so a pass of several decoding requests has columns to spare for their drafts.
// It counts its submissions in a plain member, as a device keeps its open command buffer, so a submission beside a recording is a data race the thread sanitizer reports.
struct Wide : backend::CpuBackend {
    size_t submissions = 0;
    Wide() { set_threads(1); }
    size_t decode_columns() const override { return 16; }
    backend::Ticket submit() override {
        ++submissions;
        return CpuBackend::submit();
    }
};

// A CPU that counts its submissions as a device's, done only once something waited for them; asking whether one is done, as the service record does from its thread, waits for nothing.
struct Queued : backend::CpuBackend {
    std::atomic<backend::Ticket> sent{0}, waited{0};
    Queued() { set_threads(1); }
    backend::Ticket submit() override { return sent = CpuBackend::submit(); }
    void wait(backend::Ticket t) noexcept override {
        for (backend::Ticket w = waited; w < t && !waited.compare_exchange_weak(w, t);) {}
    }
    bool done(backend::Ticket t) noexcept override { return t <= waited; }
};

// A prompt alone, on one device and over two, keeps one whole pass queued behind the one the last device runs, never all of them, so an arrival waits for few passes and not for the prompt (docs/SERVER.md, The round).
void prompt_queue_bounded(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    for (const size_t stages : {1, 2}) {
        const std::string where = " of a prompt alone over " + std::to_string(stages) + " devices";
        std::shared_ptr<Queued> last;
        auto model = on(weights, [&] {
            std::vector<backend::BackendPtr> v;
            for (size_t i = 0; i < stages; ++i) v.push_back(last = std::make_shared<Queued>());
            return v;
        })(32 * kBlock, 256);
        server::Scheduler sched(*model, tok, kSeqs, 64);
        const Req long_one{prompt_of(62, 2000, vocab), 2};
        // What the last device had been given and what had been waited for there as each prompt pass retired; a pass recorded on its thread may already be given then.
        const backend::Ticket base = last->sent;
        backend::Ticket given = 0;
        std::vector<backend::Ticket> waited;
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            if (t.from[0] >= long_one.prompt.size()) return;
            given = last->sent - base;
            waited.push_back(last->waited);
        };
        auto r = sched.submit(long_one.prompt, params_of(long_one));
        Running runner(sched);
        try {
            drain(*r);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        const size_t n = waited.size();
        require(n >= 8 && given % n == 0, std::to_string(n) + " passes" + where + " gave the last device " + std::to_string(given) + " submissions");
        const auto sent = [&](size_t p) { return base + (p + 1) * (given / n); };
        for (size_t p = 2; p < n; ++p) {
            require(waited[p] >= sent(p - 2), "pass " + std::to_string(p) + where + " retired with more than two passes before it on the last device");
            // The last pass has waited for its own logits by then.
            require(p + 1 == n || waited[p] < sent(p - 1), "pass " + std::to_string(p) + where + " retired only once the last device had run dry");
            ++checks;
        }
    }
}

// A CPU backend that keeps each prompt run of the layers' attention products as the model names it (backend::RowRun).
struct PromptRuns : backend::CpuBackend {
    std::vector<backend::RowRun> seen;
    PromptRuns() { set_threads(1); }
    void matmul_group(std::initializer_list<backend::Projection> projections, backend::CSlice x, size_t nin, size_t rows, backend::RowRuns runs = {},
                      backend::Dtype dtype = backend::Dtype::f16) override {
        for (size_t i = 0; i < runs.n; ++i)
            if (!runs.runs[i].reply) seen.push_back(runs.runs[i]);
        CpuBackend::matmul_group(projections, x, nin, rows, runs, dtype);
    }
};

// Every slice of a prompt names the rows the prompt runs in all, a reused prefix not among them, and the last one alone that it ends the prompt: by Model::prefill, and by the scheduler for a second turn.
void prompt_rows_named(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    std::shared_ptr<PromptRuns> cpu = std::make_shared<PromptRuns>();
    const Make make = on(weights, [&] { return std::vector<backend::BackendPtr>{cpu}; });
    const auto named = [&](size_t rows, const std::string& what) {
        size_t open = 0, ends = 0;
        for (const backend::RowRun& r : cpu->seen) {
            require(r.prompt == rows, what + ": a slice names a prompt of " + std::to_string(r.prompt) + " rows, against " + std::to_string(rows));
            ++(r.ends ? ends : open);
        }
        require(ends > 0 && open > 0 && open % ends == 0 && cpu->seen.back().ends, what + ": " + std::to_string(ends) + " of " + std::to_string(ends + open) + " runs end the prompt");
        cpu->seen.clear();
        ++checks;
    };
    const std::vector<uint32_t> first = prompt_of(5, 3 * kBlock, vocab), more = prompt_of(9, 2 * kUbatch + 7, vocab);
    {
        auto model = make(32 * kBlock, kUbatch);
        model->prefill(first);
        named(first.size(), "a prompt");
        model->prefill(more);
        named(more.size(), "a prompt after another");
    }
    auto model = make(32 * kBlock, kUbatch);
    server::Scheduler sched(*model, tok, kSeqs, 64);
    std::vector<uint32_t> turn = first;
    turn.insert(turn.end(), more.begin(), more.end());
    size_t reused = 0;
    Running runner(sched);
    try {
        drain(*sched.submit(first, params_of(Req{first, 2})));
        cpu->seen.clear();
        const auto r = sched.submit(turn, params_of(Req{turn, 2}));
        drain(*r);
        reused = r->reused();
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    require(reused > 0, "a second turn reused nothing");
    named(turn.size() - reused, "a second turn");
}

// Drafting over two stages of tensor groups at two passes, each stage recorded on its own thread (docs/TENSOR-SPLIT.md, step 5): a hybrid model's verifies of host drafts give the replies they give alone without drafts on one group.
// Each member saves a marked entry's recurrent inputs on its stage's thread and reruns its state on a retract, called with that thread idle.
void drafted_groups(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    std::vector<Req> reqs;
    for (uint32_t r = 0; r < 3; ++r) reqs.push_back({prompt_of(10 + r, 63, vocab), 48});
    const std::vector<Reply> ref = alone(on(weights, [] { return cpus(2); }, 8, 0, 0, 0, false, 2), tok, pool, reqs);
    const Make make = on(weights, [] {
        std::vector<backend::BackendPtr> v;
        for (size_t i = 0; i < 4; ++i) v.push_back(std::make_shared<Wide>());
        return v;
    }, 8, 0, 4, 4, false, 2);
    auto model = make(pool, kUbatch);
    Replies proposer;
    proposer.reqs = &reqs, proposer.replies = &ref, proposer.vocab = vocab;
    server::Scheduler::Stats stats;
    const std::vector<Reply> got = serve(*model, tok, kSeqs, {reqs}, &stats, 2, 0, &proposer, 3);
    for (size_t i = 0; i < reqs.size(); ++i) same(ref[i], got[i], "drafts over two stages of hybrid groups, request " + std::to_string(i));
    size_t drafted = 0, kept = 0;
    for (size_t n : stats.drafted) drafted += n;
    for (size_t n : stats.kept) kept += n;
    require(stats.passes == 2 && drafted > 0 && kept > 0,
            "drafts over two stages of hybrid groups: " + std::to_string(stats.passes) + " passes in flight, " + std::to_string(kept) + " of " + std::to_string(drafted) + " drafts kept");
}

// The same placement drafting with the file's embedded drafter, whose chain is work on the head's group that the scheduler's thread does while the last stage's thread may be recording there: every reply its reply alone without a drafter.
void chained_groups(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    std::vector<Req> reqs;
    for (uint32_t r = 0; r < 3; ++r) reqs.push_back({prompt_of(10 + r, 60, vocab), 48});
    const std::vector<Reply> ref = alone(on(weights, [] { return cpus(2); }, 8, 0, 0, 0, false, 2), tok, pool, reqs);
    const Make make = on(weights, [] {
        std::vector<backend::BackendPtr> v;
        for (size_t i = 0; i < 4; ++i) v.push_back(std::make_shared<Wide>());
        return v;
    }, 8, 0, 4, 4, true, 2);
    auto model = make(pool, kUbatch);
    infer::spec::Embedded drafter(*model);
    server::Scheduler::Stats stats;
    const std::vector<Reply> got = serve(*model, tok, kSeqs, {reqs}, &stats, 2, 0, &drafter, 3);
    for (size_t i = 0; i < reqs.size(); ++i) same(ref[i], got[i], "the embedded drafter over two stages of hybrid groups, request " + std::to_string(i));
    size_t drafted = 0;
    for (size_t n : stats.drafted) drafted += n;
    require(stats.passes == 2 && drafted > 0, "the embedded drafter over two stages of hybrid groups: " + std::to_string(stats.passes) + " passes in flight, " + std::to_string(drafted) + " drafts");
}

// A CPU backend that reports a device time, as a timed device does, and notes whether that reading ever met a submission of its own: a device takes its timing read from the thread that records on it and from no other while it records.
struct Timed : backend::CpuBackend {
    std::atomic<bool> submitting{false}, reading{false};
    std::atomic<size_t>* met = nullptr;
    backend::Ticket submit() override {
        submitting = true;
        if (reading) ++*met;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        const backend::Ticket t = CpuBackend::submit();
        submitting = false;
        return t;
    }
    double device_ms() override {
        reading = true;
        if (submitting) ++*met;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        reading = false;
        return 0.0;
    }
};

// A timed scheduler (serve --timing) over two stages of tensor groups with two passes in flight: no reading of a stage's device time may meet a recording on its devices, and every reply stays its reply alone.
void timed_groups(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    const std::vector<Req> reqs = steady_load(vocab);
    const std::vector<Reply> ref = alone(on(weights, [] { return cpus(2); }, 8, 0, 0, 0, false, 2), tok, pool, reqs);
    std::atomic<size_t> met{0};
    const Make make = on(weights, [&met] {
        std::vector<backend::BackendPtr> v;
        for (size_t i = 0; i < 4; ++i) {
            auto c = std::make_shared<Timed>();
            c->set_threads(1);
            c->met = &met;
            v.push_back(c);
        }
        return v;
    }, 8, 0, 0, 0, false, 2);
    auto model = make(pool, kUbatch);
    std::vector<std::shared_ptr<server::Request>> handles;
    std::vector<Reply> got;
    {
        server::Scheduler sched(*model, tok, kSeqs, 64, 2, true);
        for (const Req& r : reqs) handles.push_back(sched.submit(r.prompt, params_of(r)));
        Running runner(sched);
        try {
            for (auto& h : handles) got.push_back(drain(*h));
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    for (size_t i = 0; i < reqs.size(); ++i) same(ref[i], got[i], "a timed scheduler over two stages of groups, request " + std::to_string(i));
    require(met == 0, "a timed scheduler read a stage's device time " + std::to_string(met.load()) + " times while that stage was being recorded");
    ++checks;
}

// What the sums of a group of GivingUp backends still meet: how many give up waiting for a member, each counted once its collective was made anew, and whether a sum fails for another reason.
struct SumFaults {
    std::atomic<int> gives{0};
    std::atomic<int> joined{0}, refuses{0};   // refuses: how many joins find no memory
    bool fails = false;
    std::atomic<int> asked{0};   // how often a collective was asked for a sum that gave up
    // With `slow`, a copy to host memory and a join take 100 ms each, and beside counts those that met one another.
    std::atomic<bool> slow{false}, copying{false}, joining{false};
    std::atomic<int> copies{0}, beside{0};
    std::atomic<std::thread::id> joiner{};   // the last join's thread
    std::atomic<int> apart{0};               // the copies made on another thread than that
    void last(std::atomic<bool>& own, const std::atomic<bool>& other) {
        own = true;
        beside += other;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        beside += other;
        own = false;
    }
};

// The CPU's collective whose sums give up as a device's do: the call returns with rows that end in NaN, and only gave_up tells.
// Its later sums are the slow path's and hold, so a collective gives up at most once.
struct GivingUpSums final : backend::Collective {
    std::unique_ptr<backend::Collective> c;
    SumFaults& plan;
    std::atomic<bool> gave{false};
    GivingUpSums(std::unique_ptr<backend::Collective> of, SumFaults& p) : c(std::move(of)), plan(p) {}
    backend::Slice partial(size_t member) override { return c->partial(member); }
    void meet() {
        if (plan.fails) throw std::runtime_error("a planted launch failed");
        if (!gave && plan.gives) --plan.gives, gave = true;
    }
    void sum_into(const std::vector<backend::Slice>& residual, size_t rows, size_t width) override {
        meet();
        c->sum_into(residual, rows, width);
    }
    void sum_in_place(size_t rows, size_t width, const backend::MixShape* next) override {
        meet();
        c->sum_in_place(rows, width, next);
    }
    bool gave_up() noexcept override {
        ++plan.asked;
        return gave;
    }
};

struct GivingUp : backend::CpuBackend {
    SumFaults* plan = nullptr;
    std::unique_ptr<backend::Collective> join(const std::vector<backend::Backend*>& members, size_t rows, size_t width, bool conv_reads = false) override {
        if (plan->refuses) {
            --plan->refuses;
            throw std::runtime_error("a planted join without memory");
        }
        ++plan->joined;
        plan->joiner = std::this_thread::get_id();
        if (plan->slow) plan->last(plan->joining, plan->copying);
        return std::make_unique<GivingUpSums>(CpuBackend::join(members, rows, width, conv_reads), *plan);
    }
    // The copy itself is watched, not the slab's allocation, which an idle server has already made (Cache::grow_host).
    // A slab is told by its size, which no other buffer of these small models has.
    void copy(backend::Buffer& dst, size_t dst_off, const backend::Buffer& src, size_t src_off, size_t bytes) override {
        if (plan->slow && dst.size() == infer::Model::host_slab_bytes()) {
            ++plan->copies;
            plan->apart += std::this_thread::get_id() != plan->joiner.load();
            plan->last(plan->copying, plan->joining);
        }
        CpuBackend::copy(dst, dst_off, src, src_off, bytes);
    }
};

// A server's start whose warm-up meets a tensor group's sum that gave up (issue 2351): the warm-up runs once more on a group joined anew, and after a second give-up once more on that group's slow path.
// The start then ends well and a request's reply is its reply alone, while a warm-up that fails for any other reason still ends the start with that error, after one try.
void warm_after_give_up(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    const std::vector<Req> reqs{{prompt_of(3, 40, vocab), 12}};
    const std::vector<Reply> ref = alone(on(weights, [] { return cpus(2); }, 8, 0, 0, 0, false, 2), tok, pool, reqs);
    int plain = 0;
    for (const int gives : {0, 1, 2, 3, -1}) {
        const std::string what = gives < 0 ? "a warm-up whose launch fails" : "a warm-up whose sums gave up " + std::to_string(gives) + " times";
        SumFaults plan;
        const Make make = on(weights, [&plan] {
            std::vector<backend::BackendPtr> v;
            for (size_t i = 0; i < 2; ++i) {
                auto c = std::make_shared<GivingUp>();
                c->set_threads(1);
                c->plan = &plan;
                v.push_back(c);
            }
            return v;
        }, 8, 0, 0, 0, false, 2);
        auto model = make(pool, kUbatch);
        server::Scheduler sched(*model, tok, kSeqs, 64, 1);
        const int joined = plan.joined;
        plan.gives = std::max(gives, 0);
        plan.fails = gives < 0;
        Running runner(sched);
        std::string error;
        Reply got;
        try {
            sched.warm();
        } catch (const std::exception& e) {
            error = e.what();
        }
        const int met = plan.gives;
        const int made = plan.joined;
        bool fast = false;
        if (error.empty()) {
            got = drain(*sched.submit(reqs[0].prompt, params_of(reqs[0])));
            // Only a fast sum gives up, so a loss planted now is met where the group's sums are fast.
            plan.gives = 1;
            same(ref[0], drain(*sched.submit(reqs[0].prompt, params_of(reqs[0]))), what + ", a request behind a loss after it");
            fast = !plan.gives;
        }
        sched.stop();
        runner.join();
        if (gives < 0) {
            require(error.find("warm-up request failed: a planted launch failed") != std::string::npos, what + " ended the start with \"" + error + "\"");
            require(made == joined, what + " joined its group anew");
            continue;
        }
        require(error.empty(), what + " ended the start: " + error);
        require(!met, what + ": " + std::to_string(met) + " of them were not met");
        // The first loss joins the group anew at once and the second leaves it on the slow path to the warm-up's end, which joins it anew whatever was lost; one in the second warm-up leaves it there.
        if (!gives) plain = made - joined;
        require(made - joined == plain + std::min(gives, 2), what + " joined its group " + std::to_string(made - joined) + " times, " + std::to_string(plain) + " without one");
        same(ref[0], got, what + ", a request after it");
        require(gives < 3 ? fast : !fast, what + (fast ? " left its group's sums fast" : " left its group on the slow path"));
        ++checks;
    }
}


// A pass on a tensor group asks its sums once, at its first row read, whatever rows it holds: a device's answer can cost a wait (docs/src/model-passes.md).
// Rows found whole stay readable after a later pass lost a sum, every row of that pass is refused, and the next pass in the first one's slot asks anew.
void rows_asked_once(const gguf::GGUFModel& weights, uint32_t vocab) {
    constexpr size_t kReqs = 4;
    SumFaults plan;
    auto model = on(weights, [&plan] {
        std::vector<backend::BackendPtr> v;
        for (size_t i = 0; i < 4; ++i) {
            auto c = std::make_shared<GivingUp>();
            c->set_threads(1);
            c->plan = &plan;
            v.push_back(c);
        }
        return v;
    }, 8, 0, 0, 0, false, 2)(32 * kBlock, kUbatch);
    infer::ExecContext ctx;
    model->reserve_passes(ctx, 2, kUbatch, 2 * kReqs);
    std::vector<infer::Sequence> seqs;
    for (size_t i = 0; i < 3 * kReqs; ++i) seqs.push_back(model->make_sequence());
    const std::vector<uint32_t> ids = prompt_of(3, 4, vocab);
    const auto run = [&](size_t slot, size_t first) {
        std::vector<infer::BatchEntry> entries;
        for (size_t i = 0; i < kReqs; ++i) entries.push_back({&seqs[first + i], ids.data(), 2, true});
        model->begin_pass(ctx, slot, entries.data(), entries.size(), slot * kReqs);
        for (size_t s = 0; s < model->stage_count(); ++s) model->run_pass_stage(ctx, slot, s);
    };
    const auto read = [&](size_t slot, size_t row) {
        try {
            const float* v = model->pass_logits(ctx, slot, row);
            return std::all_of(v, v + vocab, [](float x) { return std::isfinite(x); });
        } catch (const std::runtime_error&) {
            return false;
        }
    };
    const auto asks = [&](size_t slot, size_t row) {
        const int before = plan.asked;
        require(read(slot, row), "row " + std::to_string(row) + " of a pass whose sums all met is refused");
        return plan.asked - before;
    };
    run(0, 0);
    require(asks(0, 0) > 0, "the first row read of a pass on a tensor group asked no sum");
    for (size_t i = 1; i < kReqs; ++i) {
        const int n = asks(0, i);
        require(!n, "row " + std::to_string(i) + " of a pass on a tensor group asked its sums again, " + std::to_string(n) + " times");
    }
    plan.gives = 1;
    run(1, kReqs);
    require(!plan.gives, "the planted sum was not met");
    for (size_t i = 0; i < kReqs; ++i) require(read(0, i), "a row found whole is refused after a later pass lost a sum");
    for (size_t i = 0; i < kReqs; ++i) require(!read(1, i), "a row of a pass that lost a sum is given out");
    model->end_pass(ctx, 0);
    run(0, 2 * kReqs);
    require(!read(0, 0), "a pass in a slot whose last pass was whole does not ask its own sums");
    ++checks;
}

using RingFault = Faulted<backend::CpuBackend>;

// While its fault stands the fake's sums come out negated, finite and wrong, as rows without their experts do.
template <class Base>
struct Spoiling : Faulted<Base> {
    using Faulted<Base>::Faulted;
    void add(backend::Slice x, backend::CSlice y, size_t n) override {
        Base::add(x, y, n);
        float* const v = const_cast<float*>((const float*)x.buffer->host_ptr()) + x.offset;
        for (size_t i = 0; this->stands && i < n; ++i) v[i] = -v[i];
    }
};
// Its fault comes at its submission `at`, counted down.
struct Spoils : Spoiling<backend::CpuBackend> {
    std::atomic<int> at{-1};
    backend::Ticket submit() override {
        if (at >= 0 && at-- == 0) stands = true;
        return CpuBackend::submit();
    }
};

// A ring's fault belongs to the rows computed behind it, not to whoever asks first (issue 3035): a prompt chunk without logits ends unasked, and another sequence's read takes the fault.
// The chunk's sequence is then refused at its next read, a row found whole before the fault stays readable, and on two stages a fault of the first stage's device is met before a row is given out.
void ring_fault_owned(const gguf::GGUFModel& weights, uint32_t vocab) {
    std::string found;
    const auto expect = [&](bool ok, const std::string& what) {
        if (!ok) found += (found.empty() ? "" : "; ") + what;
    };
    const std::vector<uint32_t> ids = prompt_of(3, 8, vocab);
    for (const size_t stages : {size_t(1), size_t(2)}) {
        const std::string what = stages == 1 ? "one device: " : "two stages: ";
        std::vector<std::shared_ptr<RingFault>> devices;
        auto model = on(weights, [&devices, stages] {
            std::vector<backend::BackendPtr> v;
            for (size_t i = 0; i < stages; ++i) {
                devices.push_back(std::make_shared<RingFault>());
                devices.back()->set_threads(1);
                v.push_back(devices.back());
            }
            return v;
        })(32 * kBlock, kUbatch);
        require(model->stage_count() == stages, what + "the model has " + std::to_string(model->stage_count()) + " stages");
        infer::ExecContext ctx;
        // One device takes one pass in flight, so every pass of it runs in slot 0.
        model->reserve_passes(ctx, stages, kUbatch, 4);
        infer::Sequence a = model->make_sequence(), b = model->make_sequence(), c = model->make_sequence();
        // Whether the pass ran and its row came out; a refusal at any call of the pass counts as one.
        const auto read = [&](size_t slot) {
            try {
                const float* v = model->pass_logits(ctx, slot, 0);
                return std::all_of(v, v + vocab, [](float x) { return std::isfinite(x); });
            } catch (const std::runtime_error&) {
                return false;
            }
        };
        const auto run = [&](size_t slot, infer::Sequence& s, size_t from, size_t n, bool logits) {
            try {
                infer::BatchEntry e{&s, ids.data() + from, n, logits};
                model->begin_pass(ctx, slot, &e, 1, slot * 2);
                for (size_t st = 0; st < model->stage_count(); ++st) model->run_pass_stage(ctx, slot, st);
                return true;
            } catch (const std::runtime_error&) {
                return false;
            }
        };
        if (stages == 2) {
            // The first stage's device has the fault, and the row is read from the second's.
            devices[0]->stands = true;
            expect(!(run(0, a, 0, 4, true) && read(0)), what + "a row computed behind a fault of the first stage's device is given out");
            // The same read as generate reads a pass, whose last token no later pass checks.
            devices[0]->stands = true;
            infer::ExecContext alone;
            infer::Sequence d = model->make_sequence();
            const infer::BatchEntry entry{&d, ids.data(), 4, true};
            bool out = true;
            try {
                model->forward(alone, &entry, 1);
                alone.logits(0);
            } catch (const std::runtime_error&) {
                out = false;
            }
            expect(!out, what + "a row read alone behind a fault of the first stage's device is given out");
            ++checks;
            continue;
        }
        require(run(0, c, 0, 4, true) && read(0), what + "a pass before any fault is refused");
        devices[0]->stands = true;
        expect(read(0), what + "a row found whole before the fault is refused after it");
        model->end_pass(ctx, 0);
        devices[0]->stands = true;
        require(run(0, a, 0, 4, false), what + "a prompt chunk without logits did not run");
        model->end_pass(ctx, 0);
        expect(!(run(0, b, 0, 4, true) && read(0)), what + "the next read after a fault is not refused");
        model->abort_pass(ctx, 0);
        expect(!(run(0, a, 4, 4, true) && read(0)), what + "the sequence whose chunk had the fault reads its next chunk's row once another sequence's read took the fault");
        ++checks;
    }
    require(found.empty(), found);
}

// A server's requests around a fault of an expert ring that comes in one request's prompt (issue 3035): whoever's rows it touched reads them again, so every request gets its reply alone.
// One fault ends nobody, since only a second one names its request, and the prompt asked again takes no history the fault spoilt.
void ring_fault_in_serving(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    const Req lasting{prompt_of(4, 5, vocab), 60}, spoilt{prompt_of(3, 200, vocab), 6}, after{prompt_of(5, 40, vocab), 6};
    const std::vector<Reply> ref = alone(on(weights, [] { return cpus(1); }), tok, pool, {lasting, spoilt, after});
    size_t met_all = 0, unsettled_all = 0;
    std::string first;
    for (const size_t stages : {size_t(1), size_t(2)})
        for (size_t passes = 1; passes <= stages; ++passes) {
            size_t met = 0, unsettled = 0, wrong = 0, ended = 0;   // replies that end whole with wrong ids, and requests the fault ended
            for (size_t device = 0; device < stages; ++device)
                for (int at = 0; at < 24; ++at) {
                    std::vector<std::shared_ptr<Spoils>> devices;
                    auto model = on(weights, [&] {
                        std::vector<backend::BackendPtr> v;
                        for (size_t i = 0; i < stages; ++i) {
                            devices.push_back(std::make_shared<Spoils>());
                            devices.back()->set_threads(1);
                            v.push_back(devices.back());
                        }
                        return v;
                    })(pool, kUbatch);
                    server::Scheduler sched(*model, tok, kSeqs, 64, passes);
                    const auto a = sched.submit(lasting.prompt, params_of(lasting)), b = sched.submit(spoilt.prompt, params_of(spoilt));
                    devices[device]->at = at;
                    Running runner(sched);
                    const Reply ra = collect(*a, true), rb = collect(*b, true);
                    const bool faulted = devices[device]->faults() > 0;
                    devices[device]->at = -1;
                    const auto c = sched.submit(after.prompt, params_of(after)), d = sched.submit(spoilt.prompt, params_of(spoilt));
                    const Reply rc = collect(*c, true), rd = collect(*d, true);
                    sched.stop();
                    runner.join();
                    met += faulted;
                    unsettled += devices[device]->stands;
                    const auto check = [&](const server::Request& r, const Reply& want, const Reply& got, const std::string& who) {
                        std::string bad;
                        if (r.finish() != "length") ++ended, bad = "ended with " + r.finish() + " " + r.error();
                        else {
                            try { same(want, got, ""); } catch (const std::exception& e) { ++wrong, bad = e.what(); }
                        }
                        if (!bad.empty() && first.empty()) first = who + ", fault at submission " + std::to_string(at) + " of device " + std::to_string(device) + ", " + std::to_string(stages) + " stages at P = " + std::to_string(passes) + ": " + bad;
                    };
                    check(*a, ref[0], ra, "the request beside it");
                    check(*b, ref[1], rb, "the request with the fault");
                    check(*c, ref[2], rc, "the request after it");
                    check(*d, ref[1], rd, "the prompt asked again");
                }
            std::printf("an expert ring's fault in serving, %zu stages at P = %zu: %zu met, %zu replies end whole with wrong ids, %zu requests ended, %zu faults left standing\n", stages, passes, met, wrong, ended, unsettled);
            require(met > 0, "no planted fault of an expert ring was met on " + std::to_string(stages) + " stages at P = " + std::to_string(passes));
            met_all += met;
            unsettled_all += unsettled;
        }
    require(first.empty(), first);
    require(!unsettled_all, std::to_string(unsettled_all) + " of " + std::to_string(met_all) + " faults still stand after the requests that followed them");
    ++checks;
}

// A prompt whose expert can never be read, so each pass over its rows faults again: it ends with the error after a few tries, and the reply beside it and the prompt waiting behind it get their replies alone.
// The fault is told as the pass's row is read, or thrown by a later layer of the same pass as it is recorded; the device relents after 64 faults, so an endless retry fails here and hangs nothing.
void ring_fault_again(const gguf::GGUFModel& weights, uint32_t vocab, size_t checkpoints, const std::string& kind) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    const Req lasting{prompt_of(4, 5, vocab), 40}, unread{prompt_of(3, 60, vocab), 6}, behind{prompt_of(7, 40, vocab), 6};
    const std::vector<Reply> ref = alone(on(weights, [] { return cpus(1); }, 8, checkpoints), tok, pool, {lasting, unread, behind});
    struct Unread : RingFault {
        std::vector<uint32_t> key;
        std::atomic<int> left{64};
        std::atomic<bool> throws{false};
        void embed(backend::Slice dst, backend::WeightView weight, size_t nin, size_t nrows, const uint32_t* ids, size_t count) override {
            CpuBackend::embed(dst, weight, nin, nrows, ids, count);
            if (std::search(ids, ids + count, key.begin(), key.end()) != ids + count && left > 0) --left, stands = 1;
        }
        void add(backend::Slice x, backend::CSlice y, size_t n) override {
            if (stands && throws) {
                clear_faults();
                throw std::runtime_error("cpu: an expert cache pull found its experts unread; the cache starts empty");
            }
            CpuBackend::add(x, y, n);
        }
    };
    std::string bad;
    for (const size_t stages : {size_t(1), size_t(2)})
        for (const bool throws : {false, true})
            for (const bool beside : {false, true}) {
                std::vector<std::shared_ptr<Unread>> devices;
                auto model = on(weights, [&] {
                    std::vector<backend::BackendPtr> v;
                    for (size_t i = 0; i < stages; ++i) {
                        devices.push_back(std::make_shared<Unread>());
                        devices.back()->set_threads(1);
                        // Four ids inside the prompt's third slice, so a hybrid history has rows to read again before it, and more than the replies beside it have rows in a pass.
                        devices.back()->key = {unread.prompt.begin() + 36, unread.prompt.begin() + 40};
                        for (const Req* r : {&lasting, &behind})
                            require(std::search(r->prompt.begin(), r->prompt.end(), devices.back()->key.begin(), devices.back()->key.end()) == r->prompt.end(), "another prompt holds the ids whose expert is never read");
                        devices.back()->throws = throws;
                        v.push_back(devices.back());
                    }
                    return v;
                }, 8, checkpoints)(pool, kUbatch);
                server::Scheduler sched(*model, tok, kSeqs, 64, stages);
                std::vector<std::pair<std::shared_ptr<server::Request>, const Reply*>> others;
                if (beside) others.push_back({sched.submit(lasting.prompt, params_of(lasting)), &ref[0]});
                const auto b = sched.submit(unread.prompt, params_of(unread));
                if (beside) others.push_back({sched.submit(behind.prompt, params_of(behind)), &ref[2]});
                Running runner(sched);
                const std::string what = kind + ", " + std::to_string(stages) + " stages, " + (throws ? "thrown as recorded" : "told as read") + (beside ? ", beside others: " : ", alone: ");
                collect(*b, true);
                const int met = 64 - devices[0]->left;
                if (b->finish() != "error" || !met || met > 4) bad += "\n" + what + "the prompt ended with " + b->finish() + " after " + std::to_string(met) + " faults";
                for (const auto& [r, want] : others) {
                    const Reply got = collect(*r, true);
                    if (r->finish() != "length") bad += "\n" + what + "another request ended with " + r->finish() + " " + r->error();
                    else try { same(*want, got, ""); } catch (const std::exception& e) { bad += "\n" + what + "another request's reply " + e.what(); }
                }
                sched.stop();
                runner.join();
            }
    require(bad.empty(), bad);
    ++checks;
}
// A device that counts the prompt rows it embeds, chunks of more than one, and whose fault comes with the chunk that brings them to `at`.
struct FaultAtRow : Spoiling<backend::CpuBackend> {
    std::atomic<size_t> at{0}, rows{0}, after{0};   // `after` counts those behind the fault
    std::atomic<bool> came{false};
    void embed(backend::Slice dst, backend::WeightView weight, size_t nin, size_t nrows, const uint32_t* ids, size_t count) override {
        CpuBackend::embed(dst, weight, nin, nrows, ids, count);
        if (count < 2) return;
        rows += count;
        if (came) after += count;
        if (at && rows >= at) at = 0, came = true, stands = 1;
    }
};
std::function<std::vector<backend::BackendPtr>()> faults_at_row(std::vector<std::shared_ptr<FaultAtRow>>& devices, size_t stages) {
    return [&devices, stages] {
        std::vector<backend::BackendPtr> v;
        for (size_t i = 0; i < stages; ++i) {
            devices.push_back(std::make_shared<FaultAtRow>());
            devices.back()->set_threads(1);
            v.push_back(devices.back());
        }
        return v;
    };
}

// A fault late in a long prompt, whose chunks are read by nobody: the prompt gets its reply and reads again the few chunks behind the last one known to be whole, never the prompt from its start.
void ring_fault_late(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    const Req req{prompt_of(3, 400, vocab), 6};
    const std::vector<Reply> ref = alone(on(weights, [] { return cpus(1); }), tok, pool, {req});
    std::string bad;
    for (const size_t stages : {size_t(1), size_t(2)}) {
        std::vector<std::shared_ptr<FaultAtRow>> devices;
        auto model = on(weights, faults_at_row(devices, stages))(pool, kUbatch);
        server::Scheduler sched(*model, tok, kSeqs, 64, stages);
        const auto r = sched.submit(req.prompt, params_of(req));
        devices[0]->rows = 0;
        devices[0]->at = 340;
        Running runner(sched);
        const Reply got = collect(*r, true);
        sched.stop();
        runner.join();
        const std::string what = "\n" + std::to_string(stages) + " stages: ";
        const size_t rows = devices[0]->rows, again = rows - std::min(rows, req.prompt.size());
        std::printf("an expert ring's fault late in a prompt of %zu, %zu stages: %zu rows read again\n", req.prompt.size(), stages, again);
        if (devices[0]->at) bad += what + "the fault never came";
        if (r->finish() != "length") bad += what + "the prompt ended with " + r->finish() + " " + r->error();
        else try { same(ref[0], got, ""); } catch (const std::exception& e) { bad += what + e.what(); }
        if (!again || again > 8 * (size_t)kUbatch) bad += what + std::to_string(again) + " rows were read again, of at most " + std::to_string(8 * kUbatch);
    }
    require(bad.empty(), bad);
    ++checks;
}

// A fault in the middle of a job, which reads a conversation's next turn while nobody waits: the job ends and reads nothing again, and a request behind it gets its reply alone.
void ring_fault_job(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    const Req first{prompt_of(3, 20, vocab), 4}, other{prompt_of(5, 40, vocab), 6};
    const std::vector<Reply> ref = alone(on(weights, [] { return cpus(1); }), tok, pool, {first, other});
    std::string bad;
    for (const size_t stages : {size_t(1), size_t(2)}) {
        std::vector<std::shared_ptr<FaultAtRow>> devices;
        auto model = on(weights, faults_at_row(devices, stages))(pool, kUbatch);
        server::Scheduler sched(*model, tok, kSeqs, 64, stages);
        const auto h = sched.submit(first.prompt, params_of(first));
        Running runner(sched);
        const std::string what = "\n" + std::to_string(stages) + " stages: ";
        try {
            std::vector<uint32_t> next = first.prompt;
            for (const uint32_t id : ids_of(collect(*h, true))) next.push_back(id);
            for (const uint32_t id : prompt_of(6, 400, vocab)) next.push_back(id);
            devices[0]->rows = 0;
            devices[0]->at = 200;
            sched.follow(h, next, true);
            within_a_minute([&] { return devices[0]->came && !devices[0]->stands && !sched.stats().jobs; }, "a job behind an expert ring's fault: the job never ended");
            const size_t again = devices[0]->after;
            if (sched.stats().reprefills) bad += what + "the job read its turn whole behind the fault";
            // The chunks in flight as the fault came, at most.
            if (again > 2 * (size_t)kUbatch) bad += what + "the job read " + std::to_string(again) + " rows behind the fault";
            const auto o = sched.submit(other.prompt, params_of(other));
            const Reply got = collect(*o, true);
            if (o->finish() != "length") bad += what + "the request behind the job ended with " + o->finish() + " " + o->error();
            else try { same(ref[1], got, ""); } catch (const std::exception& e) { bad += what + e.what(); }
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(bad.empty(), bad);
    ++checks;
}

// A fault that outlives the request it belongs to and comes in the first pass of a later one that takes that request's rows, with and without a neighbour in flight: the rows were read whole before it, so every request gets its reply alone.
void ring_fault_follow_up(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    const Req first{prompt_of(3, 2 * kBlock + 40, vocab), 6}, lasting{prompt_of(4, 5, vocab), 40};
    Req follow{first.prompt, 6};
    for (const uint32_t id : prompt_of(6, 30, vocab)) follow.prompt.push_back(id);
    const std::vector<Reply> ref = alone(on(weights, [] { return cpus(1); }), tok, pool, {first, follow, lasting});
    struct Late : RingFault {
        std::vector<uint32_t> key;
        std::atomic<bool> armed{false};
        void embed(backend::Slice dst, backend::WeightView weight, size_t nin, size_t nrows, const uint32_t* ids, size_t count) override {
            CpuBackend::embed(dst, weight, nin, nrows, ids, count);
            if (armed && std::search(ids, ids + count, key.begin(), key.end()) != ids + count) armed = false, stands = 1;
        }
    };
    std::string bad;
    for (const size_t stages : {size_t(1), size_t(2)})
        for (const bool beside : {false, true}) {
            std::vector<std::shared_ptr<Late>> devices;
            auto model = on(weights, [&] {
                std::vector<backend::BackendPtr> v;
                for (size_t i = 0; i < stages; ++i) {
                    devices.push_back(std::make_shared<Late>());
                    devices.back()->set_threads(1);
                    devices.back()->key = {first.prompt[2 * kBlock + 2], first.prompt[2 * kBlock + 3]};
                    v.push_back(devices.back());
                }
                return v;
            })(pool, kUbatch);
            server::Scheduler sched(*model, tok, kSeqs, 64, stages);
            Running runner(sched);
            const auto a = sched.submit(first.prompt, params_of(first));
            const Reply ra = collect(*a, true);
            std::shared_ptr<server::Request> n;
            devices[0]->armed = true;
            if (beside) n = sched.submit(lasting.prompt, params_of(lasting));
            const auto f = sched.submit(follow.prompt, params_of(follow));
            const Reply rf = collect(*f, true), rn = n ? collect(*n, true) : Reply{};
            sched.stop();
            runner.join();
            const std::string what = std::to_string(stages) + " stages" + (beside ? ", beside a reply: " : ": ");
            const auto check = [&](const server::Request& r, const Reply& want, const Reply& got, const std::string& who) {
                if (r.finish() != "length") bad += "\n" + what + who + " ended with " + r.finish() + " " + r.error();
                else try { same(want, got, ""); } catch (const std::exception& e) { bad += "\n" + what + who + " " + e.what(); }
            };
            if (devices[0]->armed) bad += "\n" + what + "the fault never came, so the request read its shared rows again";
            check(*a, ref[0], ra, "the first request");
            check(*f, ref[1], rf, "another request, which takes its rows,");
            if (n) check(*n, ref[2], rn, "another request, in flight beside it,");
        }
    require(bad.empty(), bad);
    ++checks;
}

// A fault while requests are paused for room and read their rows again, at 12 places of the run: no reply ends whole with wrong ids, a paused request's kept rows included, and no fault is left standing.
void ring_fault_paused(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 8 * kBlock;
    const std::vector<Req> reqs = paused_load(vocab);
    const std::vector<Reply> ref = alone(on(weights, [] { return cpus(1); }), tok, pool, reqs);
    constexpr int kMany = 1 << 30, kPlaces = 12;
    std::string bad;
    for (const size_t stages : {size_t(1), size_t(2)}) {
        size_t met = 0, pauses = 0, failed = 0;
        int submissions = 0;
        for (int place = -1; place < kPlaces; ++place) {
            std::vector<std::shared_ptr<Spoils>> devices;
            auto model = on(weights, [&] {
                std::vector<backend::BackendPtr> v;
                for (size_t i = 0; i < stages; ++i) {
                    devices.push_back(std::make_shared<Spoils>());
                    devices.back()->set_threads(1);
                    v.push_back(devices.back());
                }
                return v;
            })(pool, kUbatch);
            server::Scheduler sched(*model, tok, kSeqs, 64, stages);
            std::vector<std::shared_ptr<server::Request>> handles;
            for (const Req& r : reqs) handles.push_back(sched.submit(r.prompt, params_of(r)));
            devices[0]->at = place < 0 ? kMany : (int)((int64_t)submissions * place / kPlaces);
            Running runner(sched);
            std::vector<Reply> got;
            for (const auto& h : handles) got.push_back(collect(*h, true));
            const server::Scheduler::Stats stats = sched.stats();
            sched.stop();
            runner.join();
            if (place < 0) submissions = kMany - devices[0]->at;
            const std::string what = std::to_string(stages) + " stages, " + (place < 0 ? "no fault" : "place " + std::to_string(place)) + ", request ";
            met += devices[0]->faults() > 0;
            pauses += stats.pauses;
            if (devices[0]->stands) bad += "\n" + what + "any: the fault still stands";
            for (size_t i = 0; i < reqs.size(); ++i) {
                if (handles[i]->finish() == "error" && place >= 0) {
                    ++failed;
                    continue;
                }
                try { same(ref[i], got[i], ""); } catch (const std::exception& e) { bad += "\n" + what + std::to_string(i) + ": " + e.what(); }
            }
        }
        std::printf("a ring's fault beside paused requests, %zu stages: %zu met over %d submissions, %zu pauses, %zu requests ended\n", stages, met, submissions, pauses, failed);
        require(met > kPlaces / 2 && pauses > 0, "too few faults were met or nothing paused on " + std::to_string(stages) + " stages");
    }
    require(bad.empty(), bad);
    ++checks;
}

// Which sum of a server's tensor groups gives up, counted from 0 over every group, and on which member of its group.
struct LateSum {
    std::atomic<int> at{-1}, met{0};
    size_t member = 0;
    int behind = 1;   // that member's submissions until the host sees its word without a wait
    std::atomic<int> pending{0};
    std::atomic<const backend::Backend*> late{nullptr};
    std::atomic<bool> gave{false}, seen{false};
    size_t from = 0;              // the first group whose sums count
    std::function<void()> then;   // what the planted sum does at its end, on the thread that records it
    // For a slice still queued as its request ends: what the first sum of the first group does, whether only the second group's sums count, and whether the planted one is lost or only late.
    std::function<void()> first;
    bool second_only = false, lost = true;
    std::atomic<bool> held{false};         // the late member's work from the planted sum on has not run
    std::atomic<uint64_t> held_from{0};    // its first ticket
    std::atomic<int> beside{0};            // the first group's sums met meanwhile, each of a pass formed since
};

struct LateSums;
struct LateMember : backend::CpuBackend {
    LateSum* plan = nullptr;
    size_t group = 0;
    std::unique_ptr<backend::Collective> join(const std::vector<backend::Backend*>& members, size_t rows, size_t width, bool conv_reads = false) override;
    // The host sees the word some submissions of the late member after the sum, as from a device that runs behind it, and at once where it waits for that member.
    // A wait for its peer shows nothing, nor one for a later group, which runs behind one member of the group before it.
    backend::Ticket submit() override {
        const backend::Ticket t = CpuBackend::submit();
        if (plan->late == this && plan->pending && !--plan->pending) plan->seen = true;
        return t;
    }
    bool queued(backend::Ticket t) const noexcept { return plan->held && plan->late == this && (uint64_t)t >= plan->held_from; }
    void wait(backend::Ticket t) noexcept override {
        while (queued(t)) std::this_thread::yield();
        show();
    }
    bool done(backend::Ticket t) noexcept override { return !queued(t) && (show(), true); }
    void sync() noexcept override {
        CpuBackend::sync();
        show();
    }
    void show() noexcept {
        if (plan->gave && !plan->held && plan->late == this) plan->seen = true;
    }
};

// The CPU's collective with one sum that gives up as a device's kernel does on one member: the call returns, and that member's last row ends in NaN.
struct LateSums final : backend::Collective {
    std::unique_ptr<backend::Collective> c;
    LateSum& plan;
    std::atomic<bool> gave{false};
    const std::vector<backend::Backend*> members;
    LateSums(std::unique_ptr<backend::Collective> of, LateSum& p, const std::vector<backend::Backend*>& m) : c(std::move(of)), plan(p), members(m) {}
    backend::Slice partial(size_t member) override { return c->partial(member); }
    static void spoil(backend::Slice s, size_t floats) {
        float* v = const_cast<float*>((const float*)s.buffer->host_ptr()) + s.offset;
        for (size_t i = floats - 4; i < floats; ++i) v[i] = std::numeric_limits<float>::quiet_NaN();
    }
    bool late() {
        const size_t group = static_cast<const LateMember*>(members[0])->group;
        const bool head = !group;
        if (head && plan.first) std::exchange(plan.first, nullptr)();
        if (head) plan.beside += plan.held;
        return group >= plan.from && !(head && plan.second_only) && plan.met++ == plan.at;
    }
    void give(backend::Slice rows, size_t floats) {
        if (plan.second_only) {
            plan.late = members[plan.member];
            plan.held_from = (uint64_t)members[plan.member]->last_ticket() + 1;
            plan.held = true;
        }
        if (plan.lost) {
            spoil(rows, floats);
            gave = true;
            plan.late = members[plan.member];
            plan.pending = plan.behind;
            plan.gave = true;
        }
        if (plan.then) plan.then();
    }
    bool gave_up() noexcept override { return gave && plan.seen; }
    void sum_into(const std::vector<backend::Slice>& residual, size_t rows, size_t width) override {
        const bool gives = late();
        c->sum_into(residual, rows, width);
        if (gives) give(residual[plan.member], rows * width);
    }
    void sum_in_place(size_t rows, size_t width, const backend::MixShape* next) override {
        const bool gives = late();
        c->sum_in_place(rows, width, next);
        if (gives) give(partial(plan.member), rows * width);
    }
};

std::unique_ptr<backend::Collective> LateMember::join(const std::vector<backend::Backend*>& of, size_t rows, size_t width, bool conv_reads) {
    return std::make_unique<LateSums>(CpuBackend::join(of, rows, width, conv_reads), *plan, of);
}

// A model over `groups` tensor groups of two CPUs whose sums give up as `plan` says.
Make late_groups(const gguf::GGUFModel& weights, LateSum& plan, size_t groups, size_t checkpoints = 0) {
    return on(weights, [&plan, groups] {
        std::vector<backend::BackendPtr> v;
        for (size_t i = 0; i < 2 * groups; ++i) {
            auto c = std::make_shared<LateMember>();
            c->set_threads(1);
            c->plan = &plan;
            c->group = i / 2;
            v.push_back(c);
        }
        return v;
    }, 8, checkpoints, 0, 0, false, 2);
}

// A sum that gives up while the passes behind an expert's fault are drained is met with it: the reply in flight goes on as its reply alone, and so does the prompt asked again.
void sum_lost_behind_ring_fault(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    const Req lasting{prompt_of(4, 5, vocab), 30};
    const Reply ref = alone(on(weights, [] { return cpus(2); }, 8, 0, 0, 0, false, 2), tok, pool, {lasting})[0];
    // The host sees the sum's word only as the ring is emptied, the last step of the drain.
    struct Drained : Faulted<LateMember> {
        void wait(backend::Ticket) noexcept override {}
        bool done(backend::Ticket) noexcept override { return true; }
        void sync() noexcept override { CpuBackend::sync(); }
        std::string clear_faults() override {
            const std::string why = Faulted<LateMember>::clear_faults();
            if (plan->gave) plan->seen = true;
            return why;
        }
    };
    int sums = 0;
    for (int at = -1; at < sums; at += at < 0 ? 1 + sums / 2 : sums) {
        LateSum plan;
        plan.behind = 1 << 20;
        std::vector<std::shared_ptr<Drained>> devices;
        auto model = on(weights, [&] {
            std::vector<backend::BackendPtr> v;
            for (size_t i = 0; i < 2; ++i) {
                devices.push_back(std::make_shared<Drained>());
                devices.back()->set_threads(1);
                devices.back()->plan = &plan;
                v.push_back(devices.back());
            }
            return v;
        }, 8, 0, 0, 0, false, 2)(pool, kUbatch);
        plan.met = 0;
        plan.then = [&] { devices[0]->stands = 1; };
        plan.at = at;
        server::Scheduler sched(*model, tok, kSeqs, 64, 1);
        const auto a = sched.submit(lasting.prompt, params_of(lasting));
        Running runner(sched);
        const Reply first = collect(*a, true);
        const auto again = sched.submit(lasting.prompt, params_of(lasting));
        const Reply second = collect(*again, true);
        sched.stop();
        runner.join();
        if (at < 0) {
            same(ref, first, "a reply over a group with no fault");
            sums = plan.met / 2;
            require(sums > 4, "a reply over a group met " + std::to_string(sums) + " sums");
            continue;
        }
        require(plan.gave && plan.seen, "the sum planted behind an expert's fault was not met");
        require(a->finish() == "length", "a reply behind a sum that gave up while an expert's fault was drained ended with " + a->finish() + " " + a->error());
        same(ref, first, "a reply behind a sum that gave up while an expert's fault was drained");
        require(again->finish() == "length", "the prompt asked again behind both ended with " + again->finish() + " " + again->error());
        same(ref, second, "the prompt asked again behind both");
    }
    ++checks;
}

// A pass over two tensor groups, read as `generate` reads one, is refused whichever of its sums gave up on whichever member, the host seeing the word only by a wait for that member.
void given_up_in_forward(const gguf::GGUFModel& weights, uint32_t vocab) {
    const std::vector<uint32_t> ids = prompt_of(3, 5, vocab);
    size_t out = 0;
    for (const size_t member : {size_t(0), size_t(1)}) {
        int sums = 1;
        for (int at = -1; at < sums; ++at) {
            LateSum plan;
            plan.behind = 1 << 20;
            plan.member = member;
            auto model = late_groups(weights, plan, 2)(32 * kBlock, kUbatch);
            plan.met = 0;
            plan.at = at;
            infer::ExecContext ctx;
            infer::Sequence s = model->make_sequence();
            const infer::BatchEntry entry{&s, ids.data(), ids.size(), true};
            bool read = true;
            model->forward(ctx, &entry, 1);
            try { ctx.logits(0); } catch (const std::runtime_error&) { read = false; }
            require(plan.gave == (at >= 0) && (at >= 0 || read), "sum " + std::to_string(at) + " of a pass read alone was not met, or a whole pass is refused");
            if (at < 0) sums = plan.met;
            else out += read;
        }
        require(sums > 1, "a pass over two tensor groups met " + std::to_string(sums) + " sums");
    }
    require(!out, std::to_string(out) + " rows of a pass that lost a sum are given out where the pass is read alone");
    ++checks;
}

// Tensor groups with passes in flight whose `member` is late, the host seeing its word `behind` submissions later or, at kUnseen, only by a wait.
struct LateLayout {
    size_t groups, passes, member;
    int behind;
};
constexpr int kUnseen = 1 << 20;
std::string name(const LateLayout& l) {
    return std::to_string(l.groups) + " groups at P = " + std::to_string(l.passes) + ", member " + std::to_string(l.member) + " late, " + std::to_string(l.behind) + " behind";
}

// Whichever sum of a tensor group gives up on either member while requests are served, each reply is its reply alone, sampled ones too, and so is that of each request asked again, which may take a kept history.
// A hybrid model, `checkpoints` above 0, goes back to a state it kept.
void given_up_in_serving(const gguf::GGUFModel& weights, uint32_t vocab, size_t checkpoints, const LateLayout& layout_run) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    const std::vector<Req> reqs{{prompt_of(3, 200, vocab), 6}, {prompt_of(4, 5, vocab), 12, {}, 0.8f, 11}, {prompt_of(5, 40, vocab), 6}};
    const std::vector<Reply> ref = alone(on(weights, [] { return cpus(2); }, 8, checkpoints, 0, 0, false, 2), tok, pool, reqs);
    std::string first;
    const auto wrong = [&](server::Request& h, size_t i, const std::string& what, size_t& errors) {
        const Reply got = collect(h, true);
        if (h.finish() == "error") {
            if (first.empty()) first = what + ", request " + std::to_string(i) + ": " + h.error();
            return ++errors, false;
        }
        try {
            require(h.finish() == "length", "ended with " + h.finish() + " " + h.error());
            same(ref[i], got, "");
        } catch (const std::exception& e) {
            if (first.empty()) first = what + ", request " + std::to_string(i) + ": " + e.what();
            return true;
        }
        return false;
    };
    const auto& [groups, passes, member, behind] = layout_run;
    const std::string layout = name(layout_run) + (checkpoints ? ", a hybrid model" : "");
    size_t errors = 0, bad = 0, kept = 0, blamed = 0;
    const auto serve = [&](int at) {
        LateSum plan;
        plan.behind = behind;
        plan.member = member;
        auto model = late_groups(weights, plan, groups, checkpoints)(pool, kUbatch);
        plan.met = 0;
        plan.at = at;
        server::Scheduler sched(*model, tok, kSeqs, 64, passes);
        std::vector<std::shared_ptr<server::Request>> handles;
        for (const Req& r : reqs) handles.push_back(sched.submit(r.prompt, params_of(r)));
        Running runner(sched);
        const std::string what = "sum " + std::to_string(at) + " of " + layout;
        for (size_t i = 0; i < reqs.size(); ++i) bad += wrong(*handles[i], i, what, errors);
        const int met = plan.met;
        // The requests asked again are not to meet the sum where these made fewer passes than the counted ones.
        plan.at = -1;
        const bool gave = plan.gave;
        for (size_t i = 0; i < reqs.size(); ++i) kept += wrong(*sched.submit(reqs[i].prompt, params_of(reqs[i])), i, what + ", asked again", blamed);
        sched.stop();
        runner.join();
        return at < 0 ? met : int(gave);
    };
    // How the passes form differs from run to run and with the machine's load, so a run that made fewer sums than the one planted is made again, and the planting ends at a sum 20 runs do not reach.
    // Every run makes the passes of the longest prompt's chunks and of its reply's steps, so each of their sums is met; a hybrid model's layers differ in their sums, so there only the passes are counted.
    const int counted = std::min({serve(-1), serve(-1), serve(-1)}), sure = int((checkpoints ? 1 : 2 * kSplit.layers) * ((reqs[0].prompt.size() + kUbatch - 1) / kUbatch + reqs[0].cap - 1));
    int sums = 0;
    for (int tries = 0; sums < counted && tries < 20;) serve(sums) ? (++sums, tries = 0) : ++tries;
    require(sums >= sure, "sum " + std::to_string(sums) + " of " + layout + " was never met, and every run makes " + std::to_string(sure));
    std::printf("%s: %d sums of %d counted planted and met, %d of them made by every run, %zu errors, %zu wrong, %zu asked again wrong, %zu asked again end with an error\n", layout.c_str(), sums, counted, sure, errors, bad, kept, blamed);
    require(sums > 0, layout + ": no request met a sum that gave up");
    const size_t all = errors + bad + kept + blamed;
    require(!all, std::to_string(all) + " requests met a sum that gave up in another reply or in an error, first " + first);
    ++checks;
}

// A tensor group whose sum gives up while requests are served joins anew, so its later sums are fast again, and a second loss soon after leaves it on the slow path.
// Every reply is its request's alone, and none ends with an error.
void joined_anew_in_serving(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    const std::vector<Req> reqs{{prompt_of(3, 40, vocab), 12}};
    const std::vector<Reply> ref = alone(on(weights, [] { return cpus(2); }, 8, 0, 0, 0, false, 2), tok, pool, reqs);
    SumFaults plan;
    const Make make = on(weights, [&plan] {
        std::vector<backend::BackendPtr> v;
        for (size_t i = 0; i < 2; ++i) {
            auto c = std::make_shared<GivingUp>();
            c->set_threads(1);
            c->plan = &plan;
            v.push_back(c);
        }
        return v;
    }, 8, 0, 0, 0, false, 2);
    auto model = make(pool, kUbatch);
    server::Scheduler sched(*model, tok, kSeqs, 64, 1);
    Running runner(sched);
    // One request behind `gives` planted losses, the next `refuses` joins failing: how many losses no sum met, and how often a group was joined for it.
    // The joins are counted from before the wait changes, since the round that ended the last request may join as well.
    const auto ask = [&](int gives, const std::string& what, int refuses = 0, bool waited = false) {
        const int joined = plan.joined;
        plan.refuses = refuses;
        if (waited) sched.rejoin_after_ms = 0;
        plan.gives = gives;
        same(ref[0], drain(*sched.submit(reqs[0].prompt, params_of(reqs[0]))), what);
        return std::pair<int, int>(plan.gives.exchange(0), plan.joined - joined);
    };
    const auto is = [](std::pair<int, int> got, std::pair<int, int> want, const std::string& what) {
        require(got == want, what + ": " + std::to_string(got.first) + " losses not met and " + std::to_string(got.second) + " joins, not " + std::to_string(want.first) + " and " + std::to_string(want.second));
        ++checks;
    };
    try {
        ask(0, "the first request");
        is(ask(0, "no loss"), {0, 0}, "a request without a loss");
        is(ask(1, "the first loss"), {0, 1}, "a request that met the first loss");
        is(ask(1, "the second loss"), {0, 0}, "a request that met a second loss soon after");
        is(ask(1, "the slow path"), {1, 0}, "a request on the slow path");
        // Once the loss is long enough ago the group joins anew before the next request's pass, and that request's own loss joins it again.
        is(ask(0, "after the wait", 0, true), {0, 1}, "a request long after the losses");
        is(ask(1, "a later loss"), {0, 1}, "a request that met a loss after that");
        // A join that fails keeps the group on the slow path, whose sums hold, and is tried again.
        is(ask(1, "a loss whose joins fail", std::numeric_limits<int>::max()), {0, 0}, "a request that met a loss while every join failed");
        is(ask(0, "a join that fails once", 1), {0, 1}, "a request whose first join failed");
        require(!plan.refuses, "no join was tried after the wait");
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
}

// A group left on the slow path joins anew under a server that is never idle: the passes in flight retire, the group joins and the requests go on, each with its reply alone.
void joined_anew_under_load(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    const std::vector<Req> reqs{{prompt_of(3, 40, vocab), 60}, {prompt_of(5, 25, vocab), 60}};
    const std::vector<Reply> ref = alone(on(weights, [] { return cpus(2); }, 8, 0, 0, 0, false, 2), tok, pool, reqs);
    SumFaults plan;
    const Make make = on(weights, [&plan] {
        std::vector<backend::BackendPtr> v;
        for (size_t i = 0; i < 2; ++i) {
            auto c = std::make_shared<GivingUp>();
            c->set_threads(1);
            c->plan = &plan;
            v.push_back(c);
        }
        return v;
    }, 8, 0, 0, 0, false, 2);
    auto model = make(pool, kUbatch);
    server::Scheduler sched(*model, tok, kSeqs, 64, 1);
    const int made = plan.joined;
    int rounds = 0, slow = -1, flown = 0;   // the scheduler's thread's: rounds since both losses were met, the joins by then, and those behind the last pass in flight
    sched.on_flights = [&](const std::vector<server::Flight>& in_flight) {
        if (std::none_of(in_flight.begin(), in_flight.end(), [](const server::Flight& f) { return f.live; })) return;
        flown = plan.joined - made;
        // The second loss is settled in the round that sees it, so the join after these rounds has no loss behind it.
        if (flown && !plan.gives && ++rounds == 8) {
            slow = flown;
            sched.rejoin_after_ms = 0;
        }
    };
    plan.gives = 2;
    Running runner(sched);
    std::vector<Reply> got;
    try {
        std::vector<std::shared_ptr<server::Request>> sent;
        for (const Req& r : reqs) sent.push_back(sched.submit(r.prompt, params_of(r)));
        for (const auto& r : sent) got.push_back(drain(*r));
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    for (size_t i = 0; i < reqs.size(); ++i) same(ref[i], got[i], "a group joined anew under load, request " + std::to_string(i));
    require(slow == 1 && flown == 2, "a server that is never idle had joined its group " + std::to_string(slow) + " times after two losses and " + std::to_string(flown) + " times behind its last pass, not 1 and 2");
    ++checks;
}

// A group on the slow path joins anew only once the recorders are idle, though no pass is in flight: a kept history that leaves for host memory in the same round is copied first.
// Two groups run two passes in flight and the first is watched, since with one pass the scheduler's own thread makes the copy (stage_threaded).
void joined_anew_behind_copy(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 8 * kBlock;
    // The second prompt has no room beside the first one's history.
    const std::vector<Req> reqs{{prompt_of(3, 2 * kBlock + 10, vocab), 3}, {prompt_of(5, 7 * kBlock - 16, vocab), 3}};
    const std::vector<Reply> ref = alone(on(weights, [] { return cpus(4); }, 8, 0, 0, 0, false, 2), tok, pool, reqs);
    SumFaults plan, other;
    const Make make = on(weights, [&plan, &other] {
        std::vector<backend::BackendPtr> v;
        for (size_t i = 0; i < 4; ++i) {
            auto c = std::make_shared<GivingUp>();
            c->set_threads(1);
            c->plan = i < 2 ? &plan : &other;
            v.push_back(c);
        }
        return v;
    }, 8, 0, 0, 0, false, 2);
    auto model = make(pool, kUbatch);
    server::Scheduler sched(*model, tok, kSeqs, 64, 2, false, (size_t)1 << 30);
    const int made = plan.joined;
    plan.gives = 2;
    Running runner(sched);
    std::vector<Reply> got;
    int before = 0;
    try {
        got.push_back(drain(*sched.submit(reqs[0].prompt, params_of(reqs[0]))));
        // The round that ended the request is over by then, so the join is left to the next request's.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        before = plan.joined - made;
        plan.slow = true;
        sched.rejoin_after_ms = 0;
        got.push_back(drain(*sched.submit(reqs[1].prompt, params_of(reqs[1]))));
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    for (size_t i = 0; i < reqs.size(); ++i) same(ref[i], got[i], "a group joined anew behind a copy, request " + std::to_string(i));
    const int after = plan.joined - made;
    require(before == 1 && after == 2 && plan.copies, "a group behind a copy to host memory had joined " + std::to_string(before) + " times before it and " + std::to_string(after) + " after, not 1 and 2, with " + std::to_string(plan.copies) + " copies to it");
    require(plan.apart > 0, "no recorder made a copy to host memory, so none could meet the join: all " + std::to_string(plan.copies) + " ran on the join's own thread");
    require(!plan.beside, "a group joined anew while a recorder copied to host memory");
    ++checks;
}

// A sum lost in the model's own context, which the host learns of only by waiting for that context's work, is found through another context before a join, so none is left to the join's own wait.
void drained_in_every_context(const gguf::GGUFModel& weights, uint32_t vocab) {
    const std::vector<uint32_t> ids = prompt_of(3, 5, vocab);
    for (const bool lost : {true, false}) {
        LateSum plan;
        plan.behind = 1 << 20;
        plan.member = 1;
        plan.lost = lost;
        auto model = late_groups(weights, plan, 1)(32 * kBlock, kUbatch);
        plan.met = 0;
        plan.at = 0;
        infer::ExecContext other;
        infer::Sequence s = model->make_sequence();
        // A pass that wants no logits is read by nobody, so nothing waited for it.
        const infer::BatchEntry entry{&s, ids.data(), ids.size(), false};
        try { model->step(&entry, 1); } catch (const std::out_of_range&) {}
        require(plan.met > 0 && plan.gave == lost, "the pass without logits met " + std::to_string(plan.met) + " sums");
        require(model->rows_lost(other) == infer::Lost::none, "the host knew of the lost sum before any wait");
        require((model->drained_lost(other) == infer::Lost::sum) == lost, lost ? "a sum lost in the model's own context is not found before a join" : "a whole pass counts as lost");
        ++checks;
    }
}

// A request cancelled in its prompt behind a sum that gave up leaves no history, since no row of it was read.
// It ends as cancelled whenever the host sees the word, and the same prompt asked again gets its reply alone and reuses the cancelled rows only where the sum held.
void given_up_then_cancelled(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    const Req req{prompt_of(3, 200, vocab), 6};
    const Reply ref = alone(on(weights, [] { return cpus(2); }, 8, 0, 0, 0, false, 2), tok, pool, {req})[0];
    for (const size_t groups : {size_t(1), size_t(2)}) {
        // The last group's sums in the pass that fills the first block, before which no history is kept, and in the four after it, all short of the prompt's end.
        const int a_pass = int(2 * kSplit.layers / groups), full = int(kBlock / kUbatch) - 1;
        for (int at = full * a_pass; at < (full + 5) * a_pass; ++at)
            for (const bool lost : {true, false}) {
                LateSum plan;
                plan.behind = 1 << 20;
                plan.from = groups - 1;
                plan.member = groups > 1 ? 1 : at % 2;   // with two groups a pass that ends waits for the last group's first member, which would show the word
                plan.lost = lost;
                auto model = late_groups(weights, plan, groups)(pool, kUbatch);
                plan.met = 0;
                plan.at = at;
                server::Scheduler sched(*model, tok, kSeqs, 64, groups);
                const auto h = sched.submit(req.prompt, params_of(req));
                // The sum itself cancels the request, so its prompt is still being read, however slow the machine.
                plan.then = [&] { h->cancel(); };
                Running runner(sched);
                collect(*h, true);
                const auto again = sched.submit(req.prompt, params_of(req));
                const Reply got = collect(*again, true);
                sched.stop();
                runner.join();
                const std::string what = "a prompt cancelled with sum " + std::to_string(at) + " of " + std::to_string(groups) + " groups " + (lost ? "given up" : "held");
                require(h->finish() == "cancel", what + " ended with " + h->finish() + " " + h->error());
                require(again->finish() == "length", what + ", asked again, ended with " + again->finish() + " " + again->error());
                require(again->reused() == (lost ? 0 : kBlock), what + ", asked again, reused " + std::to_string(again->reused()) + " tokens");
                same(ref, got, what + ", asked again");
            }
        ++checks;
    }
}

// A request cancelled in its prompt ends while its last slice is still queued on the second group, and another request's pass is formed meanwhile (docs/SERVER.md, The round).
// Its history stays unchecked until that slice is done: where the slice's sum then proves lost, the history is in no reply, its copy in host memory neither, and a stop writes nothing of it to disk.
void cancelled_while_queued(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    enum Case { other, same_prompt, copied, stopped };
    const Req first{prompt_of(3, 200, vocab), 6};
    const Make whole = on(weights, [] { return cpus(2); }, 8, 0, 0, 0, false, 2);
    for (const Case c : {other, same_prompt, copied, stopped})
        for (const bool lost : {true, false}) {
            const std::string what = std::string(c == other ? "another prompt" : c == same_prompt ? "the same prompt" : c == copied ? "a prompt that takes its room" : "a stop") + " behind a queued slice whose sum " + (lost ? "is lost" : "holds");
            // Three blocks hold the cancelled history or the long prompt, not both, so that one sends the history to host memory.
            const size_t pool = (c == copied ? 3 : 32) * kBlock;
            const Req next = c == other ? Req{prompt_of(4, 5, vocab), 6} : c == same_prompt ? first : Req{prompt_of(6, 300, vocab), 6};
            const std::vector<Reply> ref = alone(whole, tok, 32 * kBlock, {first, next});
            const DiskRoot disk("unchecked");
            server::DiskOptions keeps;
            if (c == stopped) keeps = disk.options(uint64_t(1) << 30), keeps.keep = true;
            LateSum plan;
            plan.member = lost;
            plan.behind = 1 << 20;
            plan.second_only = true;
            auto model = late_groups(weights, plan, 2)(pool, (int)kBlock);
            plan.lost = lost;
            std::atomic<bool> over{false}, stuck{false};
            bool made = !keeps.bytes;
            std::shared_ptr<server::Request> h, b;
            size_t reused = 0, to_host = 0, copied_before = 0;
            Reply got, again;
            std::string ended;
            {
                server::Scheduler sched(*model, tok, kSeqs, 64, 2, false, c >= copied ? size_t(1) << 30 : 0, nullptr, 0, true, keeps);
                Running runner(sched);
                // A first request grows the passes' buffers, for which a pass does wait.
                collect(*sched.submit(prompt_of(8, kBlock + 2, vocab), params_of(first)));
                // A stop writes nothing before the disk cache is made, which a busy disk holds up.
                for (const WaitEnd end(kDiskWait); !made && !end.passed();) {
                    made = sched.stats().disk_ready;
                    if (!made) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                std::promise<void> known;
                plan.met = 0;
                plan.at = 0;
                plan.first = [&] { known.get_future().wait(), h->cancel(); };
                h = sched.submit(first.prompt, params_of(first));
                known.set_value();
                // A round that waits for the slice would stand for good, so it goes on by itself in the end.
                Joined watch([&] {
                    for (const WaitEnd end(std::chrono::seconds(20)); !over && !end.passed();) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    if (!over) stuck = true;
                    plan.held = false;
                });
                collect(*h);
                if (c == stopped) {
                    Joined late([&] {
                        std::this_thread::sleep_for(std::chrono::milliseconds(50));
                        over = true;
                    });
                    sched.stop();
                    runner.join();
                    late.join();
                } else {
                    copied_before = sched.stats().host_bytes_moved;
                    b = sched.submit(next.prompt, params_of(next));
                    // Room taken from a history whose slice is queued is waited for, behind its copy to host memory.
                    if (c == copied) std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    else while (!plan.beside && !stuck) std::this_thread::yield();
                    over = true;
                    got = collect(*b, lost);
                    reused = b->reused();
                    const auto a = sched.submit(first.prompt, params_of(first));
                    again = collect(*a);
                    ended = a->finish() + " " + a->error();
                    to_host = sched.stats().host_bytes_moved - copied_before;
                    sched.stop();
                    runner.join();
                }
                over = true;
                watch.join();
            }
            require(made, "the disk cache was not made within five minutes, before " + what);
            require(!stuck, "no pass was formed before the queued slice was done: " + what);
            require(h->finish() == "cancel", "the request cancelled in its prompt ended with " + h->finish() + " " + h->error());
            if (c == stopped) {
                // The first request's history is one file, and the cancelled one's another where its sum holds.
                const size_t files = disk.files(".kv").size();
                require(files == (lost ? 1 : 2), std::to_string(files) + " histories on disk after " + what);
                ++checks;
                continue;
            }
            require(b->finish() == "length", "the request behind it ended with " + b->finish() + " " + b->error() + ": " + what);
            same(ref[1], got, what);
            require((reused > 0) == (c == same_prompt), "the request behind it reused " + std::to_string(reused) + " tokens: " + what);
            require(c != copied || to_host > 0, "no copy went to host memory: " + what);
            require(ended == "length ", "the cancelled prompt asked again ended with " + ended + ": " + what);
            same(ref[0], again, "the cancelled prompt asked again after " + what);
            ++checks;
        }
}

// A hybrid model's state copied to host memory at a message boundary behind a lost sum is dropped with it, though a kept history holds the boundary's rows, so an edit of that message gets its reply alone.
// The request before the edit reads its prompt again and may keep the boundary anew, so what the edit takes up is not asked, only its reply.
void boundary_behind_lost_sum(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t start = kBlock + 2, pool = 32 * kBlock;
    const auto after = [&](uint32_t seed, size_t n) {
        std::vector<uint32_t> ids = prompt_of(11, start, vocab), more = prompt_of(seed, n, vocab);
        ids.insert(ids.end(), more.begin(), more.end());
        return ids;
    };
    const Req longer{after(12, 200), 3}, asked{after(13, 60), 3}, edit{after(14, 40), 3};
    const std::vector<Reply> ref = alone(on(weights, [] { return cpus(2); }, 8, 2, 0, 0, false, 2), tok, pool, {edit, asked});
    for (const bool lost : {true, false}) {
        LateSum plan;
        plan.member = 1;
        plan.behind = 1 << 20;
        plan.second_only = true;
        plan.lost = lost;
        // Two checkpoint slots, the longer history's and the asked one's own, so the boundary's state goes to host memory as its slice retires.
        auto model = late_groups(weights, plan, 2, 2)(pool, (int)kBlock);
        server::Scheduler sched(*model, tok, kSeqs, 64, 2, false, (size_t)1 << 30);
        Running runner(sched);
        collect(*sched.submit(longer.prompt, params_of(longer)));
        plan.met = 0;
        plan.at = 0;
        const auto a = sched.submit(asked.prompt, params_of(asked), asked.prompt.size(), start);
        while (!plan.held) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        plan.held = false;
        const Reply first = collect(*a, lost);
        const uint64_t kept = sched.stats().boundaries;
        const auto e = sched.submit(edit.prompt, params_of(edit), edit.prompt.size(), start);
        const Reply got = collect(*e);
        sched.stop();
        runner.join();
        const std::string what = std::string("an edit past a boundary whose sum ") + (lost ? "is lost" : "holds");
        require(a->finish() == "length" && e->finish() == "length", what + " ended with " + e->finish() + ", the request before it with " + a->finish() + " " + a->error());
        // The run whose sum holds shows that the boundary is made before the edit comes.
        require(lost || kept == 1, what + ": " + std::to_string(kept) + " boundaries kept");
        same(ref[0], got, what);
        same(ref[1], first, what + ", the request before it");
        ++checks;
    }
}

// A message boundary that a request holds in its checkpoint slot until its first token goes with rows of its slice that are lost, so an edit of that message gets its reply alone.
// An expert's fault comes in a slice that keeps the boundary beside the checkpoint; a sum is lost in the boundary's own slice, and a shorter prompt then holds the only other checkpoint slot as the boundary is read again.
void held_boundary_behind_lost_rows(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t start = kBlock + 2;
    const auto after = [&](uint32_t seed, size_t n) {
        std::vector<uint32_t> ids = prompt_of(11, start, vocab), more = prompt_of(seed, n, vocab);
        ids.insert(ids.end(), more.begin(), more.end());
        return ids;
    };
    std::string bad;
    for (const bool sum : {false, true}) {
        const size_t pool = (sum ? 8 : 32) * kBlock, slots = sum ? 2 : 8;
        const Req longer{after(12, 200), 3}, asked{after(13, sum ? 166 : 134), 3}, edit{after(14, 40), 3}, shorter{prompt_of(15, kBlock + 12, vocab), 120};
        const std::vector<Reply> ref = alone(on(weights, [sum] { return cpus(sum ? 2 : 1); }, 8, slots, 0, 0, false, sum ? 2 : 1), tok, pool, {edit, asked, shorter});
        LateSum plan;
        plan.member = 1;
        plan.behind = 1 << 20;
        std::vector<std::shared_ptr<FaultAtRow>> devices;
        auto model = sum ? late_groups(weights, plan, 1, slots)(pool, (int)kBlock) : on(weights, faults_at_row(devices, 1), 8, slots)(pool, 2 * (int)kBlock);
        server::Scheduler sched(*model, tok, kSeqs, 64, 1, false, (size_t)1 << 30);
        std::shared_ptr<server::Request> c;
        Running runner(sched);
        // A kept history holds the boundary's rows; for the sum it goes to host memory, so it holds no checkpoint slot.
        collect(*sched.submit(longer.prompt, params_of(longer)));
        if (sum) {
            const Req evicting{prompt_of(16, 7 * kBlock - 16, vocab), 1};
            collect(*sched.submit(evicting.prompt, params_of(evicting), 0));
            plan.then = [&] { c = sched.submit(shorter.prompt, params_of(shorter)); };
            plan.met = 0;
            plan.at = 0;
        } else {
            devices[0]->rows = 0;
            devices[0]->at = 1;
        }
        const auto a = sched.submit(asked.prompt, params_of(asked), asked.prompt.size(), start);
        const Reply first = collect(*a, true);
        const Reply beside = c ? collect(*c, true) : Reply{};
        const auto e = sched.submit(edit.prompt, params_of(edit), edit.prompt.size(), start);
        const Reply got = collect(*e, true);
        const size_t reused = e->reused();
        sched.stop();
        runner.join();
        const std::string what = std::string("\na boundary held behind ") + (sum ? "a lost sum: " : "an expert's fault: ");
        if (sum ? !plan.gave : !devices[0]->came) bad += what + "the loss never came";
        const auto check = [&](const server::Request& r, const Reply& want, const Reply& have, const std::string& who) {
            if (r.finish() != "length") bad += what + who + " ended with " + r.finish() + " " + r.error();
            else try { same(want, have, who); } catch (const std::exception& x) { bad += what + x.what(); }
        };
        check(*a, ref[1], first, "the request");
        if (c) check(*c, ref[2], beside, "the shorter one");
        check(*e, ref[0], got, "the edit");
        if (reused != kBlock) bad += what + "the edit reused " + std::to_string(reused) + " tokens";
    }
    require(bad.empty(), bad);
    ++checks;
}

// A sum that gave up is told though the context has grown since, its collective replaced by one for more rows.
void given_up_before_growth(const gguf::GGUFModel& weights, uint32_t vocab) {
    for (const bool plant : {false, true}) {
        LateSum plan;
        plan.behind = 1 << 20;
        auto model = late_groups(weights, plan, 1)(32 * kBlock, kUbatch);
        const std::vector<uint32_t> ids = prompt_of(3, 2 + kUbatch, vocab);
        infer::Sequence s = model->make_sequence();
        infer::ExecContext ctx;
        plan.met = 0;
        plan.at = plant ? 0 : -1;
        const infer::BatchEntry few{&s, ids.data(), 2, false}, many{&s, ids.data() + 2, (size_t)kUbatch, true};
        model->forward(ctx, &few, 1);
        const size_t rows = ctx.collective_rows;
        std::string error;
        try {
            model->forward(ctx, &many, 1);
            (void)ctx.logits(0);
        } catch (const std::exception& e) {
            error = e.what();
        }
        require(ctx.collective_rows > rows, "the context did not grow");
        require(plan.gave == plant && (error.find("gave up") != std::string::npos) == plant, plant ? "a sum given up before the context grew is not told: " + error : "a context that grew threw " + error);
        model->reset(s);
    }
    ++checks;
}

// A timed scheduler (serve --timing) on the CPU alone and split over two CPUs: stages on the host keep a time from the first pass on, every reply is its reply alone and the timing counts its rounds.
void timed_cpu(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    const std::vector<Req> reqs = steady_load(vocab);
    const Make one = on(weights, [] { return cpus(1); });
    const std::vector<Reply> ref = alone(one, tok, pool, reqs);
    for (const size_t stages : {size_t(1), size_t(2)}) {
        const std::string what = "a timed scheduler on " + std::to_string(stages) + " CPU stage" + (stages > 1 ? "s" : "");
        auto model = on(weights, [stages] { return cpus(stages); })(pool, kUbatch);
        std::vector<std::shared_ptr<server::Request>> handles;
        std::vector<Reply> got;
        server::Scheduler::Stats stats;
        {
            server::Scheduler sched(*model, tok, kSeqs, 64, stages, true);
            for (const Req& r : reqs) handles.push_back(sched.submit(r.prompt, params_of(r)));
            Running runner(sched);
            try {
                for (auto& h : handles) got.push_back(drain(*h));
                stats = sched.stats();
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
        }
        for (size_t i = 0; i < reqs.size(); ++i) same(ref[i], got[i], what + ", request " + std::to_string(i));
        require(stats.timed && stats.timing.rounds > 0 && stats.timing.stage_ms.size() == stages, what + ": the timing holds " + std::to_string(stats.timing.rounds) + " rounds and " + std::to_string(stats.timing.stage_ms.size()) + " stages");
        for (double ms : stats.timing.stage_ms) require(std::isfinite(ms) && ms >= 0, what + ": a stage's time is " + std::to_string(ms));
        ++checks;
    }
}

// A CPU backend playing a device, so passes of plain argmax draws keep their rows on it; with `forced` at 0 or above every id its argmax gives is replaced by that one, so the draws read their rows.
// `unusable` counts the rows whose own id is the end token `end` or the invalid id, which a draw under ignore_eos cannot take.
struct DeviceIds : backend::CpuBackend {
    std::shared_ptr<std::atomic<uint64_t>> calls, unusable;
    int64_t forced;
    uint32_t end;
    DeviceIds(std::shared_ptr<std::atomic<uint64_t>> c, std::shared_ptr<std::atomic<uint64_t>> u, int64_t f, uint32_t e)
        : calls(std::move(c)), unusable(std::move(u)), forced(f), end(e) { set_threads(1); }
    // Not the CPU but while a tensor group joins, as NoCpu.
    bool is_cpu() const override { return NoCpu::joining; }
    std::optional<size_t> memory_available() const override { return std::nullopt; }
    std::unique_ptr<backend::Collective> join(const std::vector<backend::Backend*>& members, size_t rows, size_t width, bool conv_reads = false) override {
        NoCpu::joining = true;
        std::unique_ptr<backend::Collective> c = CpuBackend::join(members, rows, width, conv_reads);
        NoCpu::joining = false;
        return c;
    }
    void argmax_rows(backend::Slice ids, backend::CSlice logits, size_t rows, size_t n, backend::CSlice after = {}, size_t skip = SIZE_MAX) override {
        CpuBackend::argmax_rows(ids, logits, rows, n, after, skip);
        ++*calls;
        float* out = const_cast<float*>((const float*)ids.buffer->host_ptr()) + ids.offset;
        for (size_t r = 0; r < rows; ++r) {
            uint32_t id;
            std::memcpy(&id, out + r, sizeof(id));
            if (forced >= 0) {
                id = (uint32_t)forced;
                std::memcpy(out + r, &id, sizeof(id));
            }
            *unusable += id == end || id >= n;
        }
    }
};

// A device whose fault comes in the pass begun as its `first`, and once more in the `second` begun after that one was dealt with, `then` run as it does.
struct TwiceFaulted : Spoiling<DeviceIds> {
    std::atomic<int> first{-1}, second{-1}, begun{0}, after{0}, settled{0};
    std::function<void()> then;
    TwiceFaulted() : Spoiling<DeviceIds>(std::make_shared<std::atomic<uint64_t>>(0), std::make_shared<std::atomic<uint64_t>>(0), int64_t(-1), UINT32_MAX) {}
    void begin() {
        const bool again = settled == 1 && ++after == second;
        if (begun++ != first && !again) return;
        stands = 1;
        if (then && (again || second < 0)) then();
    }
    void embed(backend::Slice dst, backend::WeightView weight, size_t nin, size_t nrows, const uint32_t* ids, size_t count) override {
        begin();
        DeviceIds::embed(dst, weight, nin, nrows, ids, count);
    }
    void embed_ids(backend::Slice dst, backend::WeightView weight, size_t nin, size_t nrows, backend::CSlice ids, size_t count) override {
        begin();
        DeviceIds::embed_ids(dst, weight, nin, nrows, ids, count);
    }
    std::string clear_faults() override {
        settled += stands ? 1 : 0;
        return Spoiling<DeviceIds>::clear_faults();
    }
};
std::unique_ptr<infer::Model> twice_faulted(const gguf::GGUFModel& weights, const std::shared_ptr<TwiceFaulted>& device) {
    infer::ModelOptions options;
    options.kv_tokens = 32 * kBlock;
    options.argmax_rows = 64;
    infer::PlacementRequest request;
    request.names = {"device 0"};
    request.ubatch = kUbatch;
    return std::move(infer::place_model(infer::gguf_weights(weights), {device}, request, options).model);
}

// A backend that is no CPU, so a lone chain's ids are read on the device by its verify (Model::draft_round).
// It counts those reads, two a verify: one embeds the verify's rows, one the drafter's rows of the same pass (Architecture::draft_rows).
struct DraftRounds : backend::CpuBackend {
    size_t chain_reads = 0;
    size_t rows = 0;           // the rows embedded from the host's ids since the last submit
    size_t fail_beside = 0;    // the allocation to fail from the first verify on that shares its pass with other rows, a prompt's where the other request never decodes
    bool beside = false;       // whether that verify came
    DraftRounds() { set_threads(1); }
    bool is_cpu() const override { return false; }
    size_t decode_columns() const override { return 16; }
    void embed_ids(backend::Slice dst, backend::WeightView weight, size_t nin, size_t nrows, backend::CSlice ids, size_t count) override {
        chain_reads += count > 1;
        if (fail_beside && count > 1 && rows > count + 1) {
            beside = true;
            allocation_failed = false;
            fail_allocation = std::exchange(fail_beside, 0);
        }
        CpuBackend::embed_ids(dst, weight, nin, nrows, ids, count);
    }
    void embed(backend::Slice dst, backend::WeightView weight, size_t nin, size_t nrows, const uint32_t* ids, size_t count) override {
        if (count > 1) rows = count;
        CpuBackend::embed(dst, weight, nin, nrows, ids, count);
    }
    backend::Ticket submit() override {
        rows = 0;
        return CpuBackend::submit();
    }
};

// What the round does whose allocations fail in turn: admits a queued request, forms a pass fed by the one in flight, or records a verify behind its draft chain.
enum class Short { admission, fed, draft };

// Host memory that runs out in a round: that request ends, by itself or with the error, and the server serves the next one.
// Each allocation of the scheduler's thread from the round's start fails in turn, until a round ends before the one named; a loop that ends is a failed check.
void round_without_memory(const gguf::GGUFModel& weights, uint32_t vocab, Short kind) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    const bool fed = kind == Short::fed, draft = kind == Short::draft;
    const std::string round = fed ? "a round with a fed pass" : draft ? "a draft round" : "a round";
    // The prompt that drafts is one pass, so its first reply token and the first draft round come in the round that retires it.
    const std::vector<Req> reqs{{prompt_of(3, draft ? 12 : 40, vocab), draft ? 12 : 6}, {prompt_of(5, draft ? 10 : 30, vocab), 6}};
    const Make one = on(weights, [] { return cpus(1); });
    const auto params = [&](const Req& r) { return kind == Short::admission ? params_of(r) : plain_params_of(r); };
    std::vector<Reply> ref;
    for (const Req& r : reqs) {
        auto model = one(pool, kUbatch);
        server::Scheduler sched(*model, tok, kSeqs, 64, 1);
        const auto lone = sched.submit(r.prompt, params(r));
        Running runner(sched);
        ref.push_back(drain(*lone));
    }
    const auto as_alone = [&](const Reply& want, const Reply& got, const std::string& what) {
        if (kind == Short::admission) return same(want, got, what);
        require(ids_of(want) == ids_of(got), what + " has other ids than alone");
    };
    size_t fired = 0, ended = 0;
    for (size_t nth = 1; fired + 1 == nth; ++nth) {
        require(nth <= 4000, round + " without memory: 4000 allocations met and no end");
        const std::string what = "allocation " + std::to_string(nth) + " of " + round + " failing: ";
        const auto device = std::make_shared<DraftRounds>();
        auto model = fed     ? twice_faulted(weights, std::make_shared<TwiceFaulted>())
                     : draft ? on(weights, [&] { return std::vector<backend::BackendPtr>{device}; }, 4, 0, 2, 8, true)(pool, kUbatch)
                             : one(pool, kUbatch);
        std::optional<infer::spec::Embedded> proposer;
        if (draft) proposer.emplace(*model);
        server::Scheduler sched(*model, tok, draft ? 2 : kSeqs, 64, kind == Short::admission ? 1 : 0, false, 0, draft ? &*proposer : nullptr, draft ? 3 : 0, !draft);
        std::atomic<bool> over{false};
        // The scheduler thread's own, read here once it has ended; the armed round ends where the next one begins, and later ones say nothing about it.
        enum class Armed { not_yet, now, past } armed = Armed::not_yet;
        bool met = false;
        size_t chain_reads = 0;
        sched.on_flights = [&](const std::vector<server::Flight>& flights) {
            if (armed == Armed::past) return;
            if (armed == Armed::now) {
                fail_allocation = 0;
                met = allocation_failed;
                chain_reads = device->chain_reads - chain_reads;
                armed = Armed::past;
                return;
            }
            if (kind != Short::admission && std::none_of(flights.begin(), flights.end(), [&](const server::Flight& f) { return f.live && (draft || f.fed); })) return;
            armed = Armed::now;
            chain_reads = device->chain_reads;
            allocation_failed = false;
            fail_allocation = nth;
        };
        const auto hit = sched.submit(reqs[0].prompt, params(reqs[0]));
        Running runner(sched, [&] {
            sched.run();
            fail_allocation = 0;
            over = true;
        });
        within_a_minute([&] { return over || !hit->finish().empty(); }, what + "its request never ended");
        if (over) {
            // A scheduler whose loop left by a throw holds a request nobody ends, so nothing here waits for it.
            std::cerr << "server-passes-cpu: " << what << "the scheduler's loop ended (" << sched.failure() << "), and with it the server\n";
            std::_Exit(1);
        }
        const auto next = sched.submit(reqs[1].prompt, params(reqs[1]));
        const Reply got = collect(*next, true);
        require(next->finish() == "length" || next->finish() == "stop", what + "the request after it ended with " + next->finish() + " " + next->error());
        sched.stop();
        runner.join();
        as_alone(ref[1], got, what + "the request after it");
        if (hit->finish() == "error") {
            require(!hit->error().empty(), what + "its request ended with no error said");
            ++ended;
        } else {
            as_alone(ref[0], drain(*hit), what + "its request");
        }
        require(armed == Armed::past, what + "no such round ran to its end");
        // The round nothing failed in is what the ones before it were cut from: one verify behind its chain.
        require(met || !draft || chain_reads == 2, round + " with no allocation failing read its chain's ids " + std::to_string(chain_reads) + " times, not the 2 of one verify");
        fired += met;
        ++checks;
    }
    require(fired > 0 && ended > 0, "no allocation of " + round + " failed (" + std::to_string(fired) + " met, " + std::to_string(ended) + " requests ended)");
    std::printf("%s without memory: %zu allocations met, %zu requests ended with the error\n", round.c_str(), fired, ended);
}

// A draft round whose pass also takes a prompt's rows, without memory from its verify on: each allocation fails in turn until the round ends before the one named, and the request after it gets its reply alone.
// The pass has begun in the model by then, and pricing the prompt's rows allocates, so a slot the scheduler takes only after that stays taken in the model and fails every later request.
void draft_round_beside_prompt(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    // The request beside writes one token and so never has a decode row: every other row in a verify's pass is its prompt's.
    const std::vector<Req> reqs{{prompt_of(3, 12, vocab), 40}, {prompt_of(7, 30, vocab), 1}, {prompt_of(5, 10, vocab), 6}};
    std::vector<Reply> ref;
    for (const Req& r : reqs) {
        auto model = on(weights, [] { return cpus(1); })(pool, kUbatch);
        server::Scheduler sched(*model, tok, 2, 64, 1);
        const auto lone = sched.submit(r.prompt, plain_params_of(r));
        Running runner(sched);
        ref.push_back(drain(*lone));
    }
    size_t fired = 0, after = 0;
    for (size_t nth = 1; fired + 1 == nth; ++nth) {
        require(nth <= 4000, "a draft round beside a prompt without memory: 4000 allocations met and no end");
        const std::string what = "allocation " + std::to_string(nth) + " of a draft round beside a prompt failing: ";
        const auto device = std::make_shared<DraftRounds>();
        device->fail_beside = nth;
        auto model = on(weights, [&] { return std::vector<backend::BackendPtr>{device}; }, 4, 0, 2, 8, true)(pool, kUbatch);
        infer::spec::Embedded proposer(*model);
        server::Scheduler sched(*model, tok, 2, 64, 0, false, 0, &proposer, 3, false);
        // The scheduler thread's own, read here once it has ended.
        bool ended = false, met = false;
        sched.on_flights = [&](const std::vector<server::Flight>&) {
            if (ended || !device->beside) return;
            fail_allocation = 0;
            met = allocation_failed;
            ended = true;
        };
        // A chunk rides a verify once the replies' pass has a price, which its third measured pass gives (server::PriceTable), and a reply whose drafts miss stops drafting after twelve.
        // So the prompt comes with the third verify, once the record's thread has measured that pass and the two before it behind the first request's prompt, and rides the fourth.
        std::shared_ptr<server::Request> beside;
        std::atomic<bool> sent{false}, over{false};
        size_t retired = 0;
        sched.on_retire = [&](const server::Scheduler::Retired&) {
            if (++retired != 4) return;
            within_a_minute([&] { return sched.stats().service.stages.at(0).passes >= 4; }, what + "the first four passes were never measured");
            beside = sched.submit(reqs[1].prompt, plain_params_of(reqs[1]));
            sent = true;
        };
        const auto drafting = sched.submit(reqs[0].prompt, plain_params_of(reqs[0]));
        Running runner(sched, [&] {
            sched.run();
            fail_allocation = 0;
            over = true;
        });
        within_or_stand(std::chrono::seconds(60), [&] { return over || (sent && !drafting->finish().empty() && !beside->finish().empty()); }, what + "its requests never ended",
                        [&] { return sent ? std::vector{drafting, beside} : std::vector{drafting}; });
        if (over) {
            // A scheduler whose loop left by a throw holds a request nobody ends, so nothing here waits for it.
            std::cerr << "server-passes-cpu: " << what << "the scheduler's loop ended (" << sched.failure() << "), and with it the server\n";
            std::_Exit(1);
        }
        const auto next = sched.submit(reqs[2].prompt, plain_params_of(reqs[2]));
        const Reply got = collect(*next, true);
        require(next->finish() == "length" || next->finish() == "stop", what + "the request after it ended with " + next->finish() + " " + next->error());
        sched.stop();
        runner.join();
        require(device->beside, what + "no draft round ran beside the prompt");
        require(ended, what + "the round never ended");
        require(ids_of(ref[2]) == ids_of(got), what + "the request after it has other ids than alone");
        const std::vector<std::shared_ptr<server::Request>> hit{drafting, beside};
        for (size_t i = 0; i < hit.size(); ++i) {
            if (hit[i]->finish() == "error") require(!hit[i]->error().empty(), what + "a request ended with no error said");
            else require(ids_of(ref[i]) == ids_of(drain(*hit[i])), what + "a request has other ids than alone");
        }
        fired += met;
        after += met && !sched.stats().draft_failures;
        ++checks;
    }
    require(after > 0, "a draft round beside a prompt: none of " + std::to_string(fired) + " allocations failed once the verify was recorded");
    std::printf("a draft round beside a prompt without memory: %zu allocations met, %zu of them once the verify was recorded\n", fired, after);
}

// A reply alone on a device, whose passes are fed one behind another: a second fault comes in the third pass begun after the first, past the two rows at most that the first lost, so it is no fault of the rows read again and the reply goes on.
void ring_fault_lone(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const Req req{prompt_of(3, 5, vocab), 24};
    server::Scheduler::Stats stats;
    std::vector<uint32_t> want;
    std::string bad;
    for (const int first : {-1, 0, 1, 4, 9}) {
        const auto device = std::make_shared<TwiceFaulted>();
        auto model = twice_faulted(weights, device);
        server::Scheduler sched(*model, tok, kSeqs, 64, 0);
        const auto r = sched.submit(req.prompt, plain_params_of(req));
        device->begun = 0;
        device->first = first;
        device->second = 3;
        Running runner(sched);
        const std::vector<uint32_t> got = ids_of(collect(*r, true));
        stats = sched.stats();
        sched.stop();
        runner.join();
        if (first < 0) {
            want = got;
            require(r->finish() == "length" && stats.fed > 0, "a reply alone on a device ended with " + r->finish() + " after " + std::to_string(stats.fed) + " fed passes");
            continue;
        }
        const std::string what = "\nthe first fault in pass " + std::to_string(first) + ": ";
        if (device->settled != 2) bad += what + std::to_string(device->settled) + " faults were dealt with, of 2";
        if (r->finish() != "length") bad += what + "the reply ended with " + r->finish() + " " + r->error();
        else if (got != want) bad += what + "the reply has other ids";
    }
    require(bad.empty(), bad);
    ++checks;
}

// A client that leaves as a pass of its request faults, in the prompt or the reply, at the first fault or as the lost rows are read again: the pass's row is never drawn, and the same prompt sent again gets its reply alone.
void ring_fault_left(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const Req req{prompt_of(3, 2 * kBlock + 40, vocab), 8};
    const int slices = (int)((req.prompt.size() + kUbatch - 1) / kUbatch);
    std::vector<uint32_t> want;
    std::string bad;
    size_t left = 0;
    for (const int first : {-1, 2, slices - 2, slices - 1, slices + 2})
        for (const int second : {-1, 1}) {
            if (first < 0 && second > 0) continue;
            const auto device = std::make_shared<TwiceFaulted>();
            auto model = twice_faulted(weights, device);
            server::Scheduler sched(*model, tok, kSeqs, 64, 0);
            const auto r = sched.submit(req.prompt, plain_params_of(req));
            device->then = [&] { r->cancel(); };
            device->begun = 0;
            device->second = second;
            device->first = first;
            Running runner(sched);
            const std::vector<uint32_t> one = ids_of(collect(*r, true));
            const auto again = sched.submit(req.prompt, plain_params_of(req));
            const std::vector<uint32_t> two = ids_of(collect(*again, true));
            sched.stop();
            runner.join();
            if (first < 0) {
                want = one;
                require(r->finish() == "length" && two == want, "a prompt asked twice on a device with no fault gets two replies");
                continue;
            }
            left += r->finish() != "length";
            const std::string what = "\nthe client left at the " + std::string(second < 0 ? "first" : "second") + " fault, the first in pass " + std::to_string(first) + ": ";
            if (r->finish() == "length") bad += what + "its request ran to its end";
            if (device->stands) bad += what + "the fault still stands";
            if (again->finish() != "length") bad += what + "the same prompt sent again ended with " + again->finish() + " " + again->error();
            else if (two != want) bad += what + "the same prompt sent again has other ids";
        }
    require(bad.empty(), bad);
    require(left == 8, "a client left in " + std::to_string(left) + " runs of 8");
    ++checks;
}

// A request whose logits hold NaNs ends with the sampler's error after the tokens before them, and the requests beside it, in its passes too, and after it get the replies of the undamaged file (issue 3332).
// One request meets the damaged token in its reply and one in its prompt, greedy and drawn, over one CPU and two, on a device that draws the ids itself, and with drafts.
void refused_rows(const gguf::GGUFModel& w, uint32_t vocab) {
    const bpe::Tokenizer tok(w);
    const size_t pool = 32 * kBlock;
    for (const float temp : {0.0f, 0.8f}) {
        std::vector<Req> reqs;
        std::vector<Reply> ref;
        uint32_t bad = 0;
        size_t at = 0;
        // The damaged token is one only the first request's reply holds, past its first tokens.
        for (uint32_t salt = 1; !at && salt < 40; ++salt) {
            reqs = {{prompt_of(salt, 9, vocab), 16, {}, temp, 3}, {prompt_of(salt + 1, 6, vocab), 12}, {prompt_of(salt + 2, 20, vocab), 12, {}, 0.8f, 7}};
            ref = alone(on(w, [] { return cpus(1); }), tok, pool, reqs);
            const std::vector<uint32_t> ids = ids_of(ref[0]);
            const auto in = [](const std::vector<uint32_t>& v, uint32_t id) { return std::find(v.begin(), v.end(), id) != v.end(); };
            for (size_t i = 2; !at && i + 2 < ids.size(); ++i) {
                bool only = std::find(ids.begin(), ids.end(), ids[i]) == ids.begin() + (std::ptrdiff_t)i;
                for (size_t r = 0; r < reqs.size(); ++r) only = only && !in(reqs[r].prompt, ids[i]) && (!r || !in(ids_of(ref[r]), ids[i]));
                if (only) at = i, bad = ids[i];
            }
        }
        require(at > 0, "refused rows: no reply holds a token to damage");
        Req first = reqs[0];
        first.prompt.push_back(bad);
        const gguf::GGUFModel weights = damaged_token(w, bad);
        for (const int way : {0, 1, 2, 3}) {
            const std::string what = std::string("refused rows, ") + (temp > 0 ? "drawn, " : "greedy, ") + (way == 0 ? "one CPU" : way == 1 ? "two CPUs" : way == 2 ? "a device's ids" : "drafted");
            std::unique_ptr<infer::Model> model;
            auto calls = std::make_shared<std::atomic<uint64_t>>(0), unusable = std::make_shared<std::atomic<uint64_t>>(0);
            if (way == 2) {
                infer::ModelOptions options;
                options.kv_tokens = pool;
                options.argmax_rows = 64;
                infer::PlacementRequest request;
                request.names.push_back("device 0");
                request.ubatch = kUbatch;
                model = infer::place_model(infer::gguf_weights(weights), {std::make_shared<DeviceIds>(calls, unusable, int64_t(-1), UINT32_MAX)}, request, options).model;
            } else {
                model = on(weights, [way] { return cpus(way == 1 ? 2 : 1); }, 8)(pool, kUbatch);
            }
            Replies replies;
            replies.reqs = &reqs;
            replies.replies = &ref;
            replies.vocab = vocab;
            server::Scheduler sched(*model, tok, kSeqs, 64, way == 1 ? 2 : 1, false, 0, way == 3 ? &replies : nullptr, way == 3 ? 7 : 0, way != 3);
            const auto params = [&](const Req& r) { return way == 2 ? plain_params_of(r) : params_of(r); };
            std::vector<std::shared_ptr<server::Request>> handles;
            for (const Req& r : {reqs[0], reqs[1], reqs[2], first}) handles.push_back(sched.submit(r.prompt, params(r)));
            Running runner(sched);
            std::vector<std::vector<uint32_t>> got;
            for (auto& h : handles) got.push_back(ids_of(collect(*h, true)));
            const auto again = sched.submit(reqs[1].prompt, params(reqs[1]));
            const std::vector<uint32_t> after = ids_of(collect(*again, true));
            sched.stop();
            runner.join();
            const std::vector<uint32_t> whole = ids_of(ref[0]), kept(whole.begin(), whole.begin() + (std::ptrdiff_t)at + 1);
            require(handles[0]->finish() == "error" && handles[0]->error().find("hold a NaN") != std::string::npos, what + ": the damaged reply ended with " + handles[0]->finish() + " " + handles[0]->error());
            require(got[0] == kept, what + ": the damaged reply holds " + std::to_string(got[0].size()) + " tokens, not the " + std::to_string(kept.size()) + " before the row");
            require(handles[3]->finish() == "error" && got[3].empty(), what + ": a prompt that ends on the damaged token ended with " + handles[3]->finish() + " after " + std::to_string(got[3].size()) + " tokens");
            for (size_t i : {size_t(1), size_t(2)})
                require(handles[i]->finish() == "length" && got[i] == ids_of(ref[i]), what + ": request " + std::to_string(i) + " beside it ended with " + handles[i]->finish() + " " + handles[i]->error() + ", or with another reply");
            require(again->finish() == "length" && after == ids_of(ref[1]), what + ": a request after it ended with " + again->finish() + " " + again->error() + ", or with another reply");
            require(way != 2 || temp > 0 || unusable->load() > 0, what + ": no row's id was the device's invalid one");
            ++checks;
        }
    }
}

// Greedy ignore_eos replies without log-probabilities take their tokens from the device's argmax ids on one device and on a layer split of two at P = 2, one device also feeding decode passes their ids; each reply is the CPU's.
// An id the draw cannot take (the end token ignore_eos masks, or the invalid id of a row whose largest logit is not finite) reads its row back and draws from it, and a fed row whose id the draw did not take is void and computed again.
void device_ids(const gguf::GGUFModel& file, uint32_t vocab) {
    gguf::GGUFModel weights = file;
    constexpr uint32_t kEnd = 5;
    gguf::MetaValue end;
    end.vtype = gguf::V_UINT32;
    end.u = kEnd;
    weights.kv.push_back({"tokenizer.ggml.eos_token_id", end});
    const bpe::Tokenizer tok(weights);
    require(tok.eos_id == (int32_t)kEnd, "device ids: the model has no end token");
    const size_t pool = 16 * kBlock;
    std::vector<server::SampleParams> params;
    std::vector<std::vector<uint32_t>> prompts;
    for (uint32_t i = 0; i < 4; ++i) {
        server::SampleParams p;
        p.temp = 0.0f;
        p.max_tokens = 24;
        p.ignore_eos = true;
        params.push_back(p);
        prompts.push_back(prompt_of(41 + 3 * i, 5 + i, vocab));
    }
    const auto replies = [&](infer::Model& model, size_t passes, server::Scheduler::Stats* stats) {
        server::Scheduler sched(model, tok, kSeqs, 64, passes);
        std::vector<std::shared_ptr<server::Request>> handles;
        for (size_t i = 0; i < prompts.size(); ++i) handles.push_back(sched.submit(prompts[i], params[i]));
        Running runner(sched);
        std::vector<std::vector<uint32_t>> got;
        try {
            for (auto& h : handles) {
                std::vector<uint32_t> ids;
                for (const auto& t : drain(*h)) ids.push_back(t.id);
                got.push_back(ids);
            }
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        if (stats) *stats = sched.stats();
        sched.stop();
        runner.join();
        return got;
    };
    auto cpu = on(weights, [] { return cpus(1); })(pool, kUbatch);
    const std::vector<std::vector<uint32_t>> want = replies(*cpu, 1, nullptr);
    for (const size_t stages : {size_t(1), size_t(2)})
        for (const int64_t forced : {int64_t(-1), int64_t(kEnd), int64_t(vocab)}) {
            const std::string where = "device ids on " + std::to_string(stages) + " stage" + (stages == 1 ? "" : "s") +
                                      (forced < 0 ? "" : forced == kEnd ? ", every id the end token" : ", every id invalid");
            auto calls = std::make_shared<std::atomic<uint64_t>>(0), unusable = std::make_shared<std::atomic<uint64_t>>(0);
            std::vector<backend::BackendPtr> devices;
            for (size_t i = 0; i < stages; ++i) devices.push_back(std::make_shared<DeviceIds>(calls, unusable, forced, kEnd));
            infer::ModelOptions options;
            options.kv_tokens = pool;
            options.argmax_rows = 64;
            infer::PlacementRequest request;
            for (size_t i = 0; i < stages; ++i) request.names.push_back("device " + std::to_string(i));
            if (stages > 1) request.shares.assign(stages, 1);
            request.ubatch = kUbatch;
            auto model = infer::place_model(infer::gguf_weights(weights), std::move(devices), request, options).model;
            server::Scheduler::Stats stats;
            const std::vector<std::vector<uint32_t>> got = replies(*model, stages == 1 ? 0 : stages, &stats);
            require(got == want, where + ": a reply differs from the CPU's");
            require(calls->load() > 0, where + ": no pass kept its rows on the device");
            const uint64_t drawn = 4 * 24;
            require(stats.argmax_rows == drawn, where + ": " + std::to_string(stats.argmax_rows) + " rows drawn as plain argmax of " + std::to_string(drawn));
            require((stages == 1) == (stats.fed > 0), where + ": " + std::to_string(stats.fed) + " passes fed their ids on the device");
            // The rows read back are those drawn whose id the draw cannot take, all of them where the ids are forced; a void fed row's id is not drawn.
            const uint64_t reads = stats.argmax_reads;
            require((forced < 0 ? reads < drawn : reads == drawn) && stats.argmax_ids == drawn - reads && unusable->load() >= reads && (stats.fed || unusable->load() == reads),
                    where + ": " + std::to_string(stats.argmax_ids) + " rows from the device's ids and " + std::to_string(stats.argmax_reads) + " read back");
            ++checks;
        }
}

// Under ignore_eos the device's argmax passes over the end token, so a draw whose row's largest logit is the end token takes the id beside it with no row read back and its fed row stays live.
// The end token is the one the plain greedy replies give most, so many rows have it as their largest.
void masked_end(const gguf::GGUFModel& file, uint32_t vocab) {
    const size_t pool = 16 * kBlock;
    std::vector<std::vector<uint32_t>> prompts;
    for (uint32_t i = 0; i < 4; ++i) prompts.push_back(prompt_of(43 + 3 * i, 5 + i, vocab));
    const auto replies = [&](const gguf::GGUFModel& weights, bool device, server::Scheduler::Stats* stats) {
        const bpe::Tokenizer tok(weights);
        auto calls = std::make_shared<std::atomic<uint64_t>>(0), unusable = std::make_shared<std::atomic<uint64_t>>(0);
        std::unique_ptr<infer::Model> model;
        if (device) {
            infer::ModelOptions options;
            options.kv_tokens = pool;
            options.argmax_rows = 64;
            infer::PlacementRequest request;
            request.names = {"device 0"};
            request.ubatch = kUbatch;
            model = infer::place_model(infer::gguf_weights(weights), {std::make_shared<DeviceIds>(calls, unusable, -1, (uint32_t)std::max(tok.eos_id, 0))}, request, options).model;
        } else {
            model = on(weights, [] { return cpus(1); })(pool, kUbatch);
        }
        server::Scheduler sched(*model, tok, kSeqs, 64, 0);
        std::vector<std::shared_ptr<server::Request>> handles;
        for (const auto& p : prompts) {
            server::SampleParams s;
            s.temp = 0.0f;
            s.max_tokens = 24;
            s.ignore_eos = true;
            handles.push_back(sched.submit(p, s));
        }
        Running runner(sched);
        std::vector<std::vector<uint32_t>> got;
        try {
            for (auto& h : handles) {
                std::vector<uint32_t> ids;
                for (const auto& t : drain(*h)) ids.push_back(t.id);
                got.push_back(ids);
            }
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        if (stats) *stats = sched.stats();
        sched.stop();
        runner.join();
        return got;
    };
    std::map<uint32_t, size_t> seen;
    for (const auto& reply : replies(file, true, nullptr))
        for (uint32_t id : reply) ++seen[id];
    const uint32_t end = std::max_element(seen.begin(), seen.end(), [](const auto& a, const auto& b) { return a.second < b.second; })->first;
    gguf::GGUFModel weights = file;
    gguf::MetaValue meta;
    meta.vtype = gguf::V_UINT32;
    meta.u = end;
    weights.kv.push_back({"tokenizer.ggml.eos_token_id", meta});
    const std::vector<std::vector<uint32_t>> want = replies(weights, false, nullptr);
    server::Scheduler::Stats stats;
    const std::vector<std::vector<uint32_t>> got = replies(weights, true, &stats);
    const std::string where = "masked end token " + std::to_string(end) + ", the largest in " + std::to_string(seen[end]) + " plain rows";
    require(seen[end] > 4, where + ": too few rows to hold the end token largest");
    require(got == want, where + ": a reply differs from the CPU's");
    require(stats.fed > 0, where + ": no pass fed its ids on the device");
    require(stats.argmax_reads == 0 && stats.argmax_ids == stats.argmax_rows, where + ": " + std::to_string(stats.argmax_reads) + " rows read back of " + std::to_string(stats.argmax_rows));
    ++checks;
}

// A device that counts the buffers made on it.
struct CountsBuffers : DeviceIds {
    std::atomic<size_t> made{0};
    explicit CountsBuffers(uint32_t vocab) : DeviceIds(std::make_shared<std::atomic<uint64_t>>(0), std::make_shared<std::atomic<uint64_t>>(0), -1, vocab) {}
    backend::BufferPtr alloc(size_t bytes, backend::Memory where) override {
        ++made;
        return DeviceIds::alloc(bytes, where);
    }
};

// In a reserved context the first argmax pass is begun without a buffer made on any device, since begin_pass runs beside the stages' threads and a device zeroes a new buffer in the commands such a thread may be recording (issue 4527).
// The pass's ids are those of a second argmax pass over the same prompt.
void argmax_room(const gguf::GGUFModel& weights, uint32_t vocab) {
    for (const size_t stages : {size_t(1), size_t(2)}) {
        const std::string where = "argmax room on " + std::to_string(stages) + " stage" + (stages == 1 ? "" : "s");
        std::vector<std::shared_ptr<CountsBuffers>> counted;
        for (size_t i = 0; i < stages; ++i) counted.push_back(std::make_shared<CountsBuffers>(vocab));
        infer::ModelOptions options;
        options.kv_tokens = 8 * kBlock;
        options.argmax_rows = 64;
        infer::PlacementRequest request;
        for (size_t i = 0; i < stages; ++i) request.names.push_back("device " + std::to_string(i));
        if (stages > 1) request.shares.assign(stages, 1);
        request.ubatch = kUbatch;
        auto model = infer::place_model(infer::gguf_weights(weights), std::vector<backend::BackendPtr>(counted.begin(), counted.end()), request, options).model;
        infer::ExecContext ctx;
        model->reserve_passes(ctx, stages, kUbatch, 4);
        const auto made = [&] {
            size_t n = 0;
            for (const auto& d : counted) n += d->made;
            return n;
        };
        const std::vector<uint32_t> prompt = prompt_of(29, 9, vocab);
        std::vector<uint32_t> ids;
        for (size_t pass = 0; pass < 2; ++pass) {
            infer::Sequence seq = model->make_sequence();
            infer::BatchEntry e{&seq, prompt.data(), prompt.size(), true};
            e.argmax = true;
            const size_t before = made();
            model->begin_pass(ctx, 0, &e, 1, 0);
            require(made() == before, where + ": beginning argmax pass " + std::to_string(pass) + " made " + std::to_string(made() - before) + " buffers");
            require(model->argmax_pass(ctx, 0), where + ": the pass did not keep its rows on the device");
            for (size_t s = 0; s < stages; ++s) model->run_pass_stage(ctx, 0, s);
            ids.push_back(model->pass_argmax_id(ctx, 0, 0));
            model->end_pass(ctx, 0);
        }
        require(ids[0] < vocab && ids[0] == ids[1], where + ": the two passes' ids differ");
        ++checks;
    }
}

// A chain of one-token argmax passes on one device, each recorded while the one before is in flight and fed its ids on the device by that pass's argmax (BatchEntry::fed_slot), gives the ids of the same chain fed from the host.
// Aborting a pass abandons the fed pass after it too, each history back where that pass found it, and leaves alone an older pass its slot had fed before.
void fed_chain(const gguf::GGUFModel& weights, uint32_t vocab) {
    constexpr size_t kFed = 3, kSteps = 12;
    std::vector<std::vector<uint32_t>> prompts;
    for (uint32_t i = 0; i < kFed; ++i) prompts.push_back(prompt_of(23 + 5 * i, 4 + i, vocab));
    const auto chain = [&](bool fed, size_t abort_at, size_t other_at = SIZE_MAX) {
        auto calls = std::make_shared<std::atomic<uint64_t>>(0), unusable = std::make_shared<std::atomic<uint64_t>>(0);
        std::vector<backend::BackendPtr> devices{std::make_shared<DeviceIds>(calls, unusable, -1, vocab)};
        infer::ModelOptions options;
        options.kv_tokens = 8 * kBlock;
        options.argmax_rows = 64;
        infer::PlacementRequest request;
        request.names = {"device 0"};
        request.ubatch = kUbatch;
        auto model = infer::place_model(infer::gguf_weights(weights), std::move(devices), request, options).model;
        require(model->feeds(), "fed chain: a model on one device takes no fed entries");
        infer::ExecContext ctx;
        model->reserve_passes(ctx, fed ? 2 : 1, kUbatch + kFed, 2 * kFed);
        std::vector<infer::Sequence> seqs;
        seqs.reserve(kFed);
        for (size_t i = 0; i < kFed; ++i) seqs.push_back(model->make_sequence());
        std::vector<infer::BatchEntry> entries;
        for (size_t i = 0; i < kFed; ++i) {
            entries.push_back({&seqs[i], prompts[i].data(), prompts[i].size(), true});
            entries.back().argmax = true;
        }
        model->begin_pass(ctx, 0, entries.data(), entries.size(), 0);
        model->run_pass_stage(ctx, 0, 0);
        std::vector<std::vector<uint32_t>> got(kFed);
        std::vector<uint32_t> host(kFed);
        const uint32_t placeholder = 0;
        const auto retire = [&](size_t slot) {
            require(model->argmax_pass(ctx, slot), "fed chain: a pass did not keep its rows on the device");
            for (size_t i = 0; i < kFed; ++i) got[i].push_back(host[i] = model->pass_argmax_id(ctx, slot, i));
            model->end_pass(ctx, slot);
        };
        size_t prev = 0;
        for (size_t step = 0; step < kSteps; ++step) {
            const size_t next = fed ? 1 - prev : 0;
            if (!fed) retire(prev);
            if (step == other_at) {
                infer::Sequence other = model->make_sequence();
                infer::BatchEntry e{&other, prompts[0].data(), prompts[0].size(), true};
                model->begin_pass(ctx, next, &e, 1, (step + 1) % 2 * kFed);
                model->run_pass_stage(ctx, next, 0);
                require(model->abort_pass(ctx, next).empty(), "fed chain: an aborted pass took an older pass that its slot had fed before");
                require(!other.in_flight() && !other.length() && seqs[0].in_flight(), "fed chain: an aborted pass left its sequence in flight, or the older pass is not");
            }
            entries.clear();
            for (size_t i = 0; i < kFed; ++i) {
                entries.push_back({&seqs[i], fed ? &placeholder : &host[i], 1, true});
                entries.back().argmax = true;
                if (fed) {
                    entries.back().fed_slot = prev;
                    entries.back().fed_row = i;
                }
            }
            model->begin_pass(ctx, next, entries.data(), entries.size(), (step + 1) % 2 * kFed);
            model->run_pass_stage(ctx, next, 0);
            if (step == abort_at) {
                const std::vector<size_t> later = model->abort_pass(ctx, prev);
                require(later == std::vector<size_t>{next}, "fed chain: an aborted pass left the pass it feeds in flight");
                for (size_t i = 0; i < kFed; ++i)
                    require(!seqs[i].in_flight() && seqs[i].length() == prompts[i].size() + step - 1, "fed chain: an aborted pass and the pass it feeds left a history past where they found it");
                return got;
            }
            if (fed) retire(prev);
            prev = next;
        }
        retire(prev);
        for (const auto& s : seqs) require(!s.in_flight() && s.length() == prompts[&s - seqs.data()].size() + kSteps, "fed chain: a sequence left in flight or short of its rows");
        require(!unusable->load(), "fed chain: a row's argmax gave an id no embedding row has");
        return got;
    };
    const auto want = chain(false, SIZE_MAX), got = chain(true, SIZE_MAX);
    require(got == want, "fed chain: ids fed on the device differ from ids fed from the host");
    chain(true, 5);
    require(chain(true, SIZE_MAX, 5) == want, "fed chain: ids after another sequence's aborted pass differ from ids fed from the host");
    checks += 3;
}

// A plain routed model on one device that caches 2 of its 4 experts a layer: it takes fed passes and lets a pass into a held prompt, so both use the second slot in turn.
// Two replies run fed, go on between the steps of a long prompt sent beside them, and run fed again after it, each request with its text alone (docs/TESTS.md, server-passes-cpu).
void fed_beside_held(const gguf::GGUFModel& weights, uint32_t vocab) {
    // A held pass's steps are slowed, so the replies' passes have steps to go between on any runner.
    struct Lending : SteppedCache {
        std::atomic<size_t> held{0}, beside{0}, since{0};   // the held steps, and the replies' steps between two of them
        void expert_lend(const backend::ExpertSlots& c, const backend::ExpertLend& d) override { d.words(c); }
        void moe_step(const backend::MoeStep& m, backend::Slice h, backend::Slice y, size_t nin, size_t rows, backend::RowRuns runs, backend::Dtype dtype) override {
            if (m.held != backend::HeldStep::none) {
                if (held++) beside += since.load();
                since = 0;
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            } else {
                ++since;
            }
            SteppedCache::moe_step(m, h, y, nin, rows, runs, dtype);
        }
    };
    const bpe::Tokenizer tok(weights);
    const infer::ModelWeights w = infer::gguf_weights(weights);
    constexpr size_t kReplies = 2;
    size_t experts = 0;
    for (const auto& t : w.tensors)
        if (t.name.find("_exps") != std::string::npos) experts += t.bytes;
    std::shared_ptr<Lending> device;
    const auto made = [&] {
        device = std::make_shared<Lending>();
        device->room = size_t(1) << 30, device->per_row = device->room / infer::kHeldShare / (4 * kUbatch);
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        options.kv_k = options.kv_v = backend::KVType::f32;
        options.kv_tokens = 32 * kBlock;
        options.argmax_rows = 2 * kSeqs;
        infer::PlacementRequest request;
        request.names = {"device 0"};
        request.ubatch = kUbatch;
        request.cpu_moe = -1;
        request.expert_cache = experts / 2;
        request.slots = 2;
        request.decode_rows = kSeqs;
        infer::PlacedModel placed = infer::place_model(w, {device}, request, options);
        placed.model->fill_homes(placed.model->home_stacks());
        return placed;
    };
    const std::vector<Req> reqs{{prompt_of(3, 5, vocab), 600}, {prompt_of(9, 7, vocab), 600}, {prompt_of(17, 400, vocab), 2}};
    std::vector<Reply> want, got(reqs.size());
    for (const Req& r : reqs) want.push_back(serve(*made().model, tok, kSeqs, {{r}})[0]);
    infer::PlacedModel placed = made();
    infer::Model& model = *placed.model;
    require(model.feeds() && model.lets_in() && model.prefill_batch() > (size_t)kUbatch, "fed beside held: a plain routed model that misses experts does not both feed and let a pass into a held prompt: " + placed.plan);
    server::Scheduler sched(model, tok, kSeqs, 64, 0);
    device->held = device->beside = 0;
    // No observer is set (on_retire), under which the device draws no ids.
    size_t before = 0, through = 0;
    Running runner(sched);
    try {
        std::vector<std::shared_ptr<server::Request>> sent;
        for (size_t i = 0; i < kReplies; ++i) sent.push_back(sched.submit(reqs[i].prompt, plain_params_of(reqs[i])));
        within_a_minute([&] { return sched.stats().fed > 0; }, "fed beside held: the replies never ran fed before the prompt");
        before = sched.stats().fed;
        sent.push_back(sched.submit(reqs.back().prompt, plain_params_of(reqs.back())));
        for (size_t i = 0; i < sent.size(); ++i) got[i] = drain(*sent[i]);
        // A reply after the prompt runs fed again.
        through = sched.stats().fed;
        same_ids(want[0], drain(*sched.submit(reqs[0].prompt, plain_params_of(reqs[0]))), "fed beside held, the first request again");
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    const size_t fed = sched.stats().fed;
    std::cout << "server-passes-cpu: a plain routed model on one device: " << before << " fed passes before a long prompt, " << device->beside << " replies' steps between its steps, " << fed - through << " fed passes of a reply after it" << std::endl;
    require(device->held > 1 && device->beside > 0, "fed beside held: no reply went on between the steps of the long prompt");
    require(fed > through, "fed beside held: a reply after the long prompt did not run fed");
    for (size_t i = 0; i < reqs.size(); ++i) same_ids(want[i], got[i], "fed beside held, request " + std::to_string(i));
}

// infer::generate's greedy decode a pass ahead (Model::step_ahead) on one device and on a tensor group of two gives the ids, the history and the end of the same decode on CPUs read from the host.
// Under ignore_eos the device passes over the end token, on a group in the member whose slice holds it; a pass ahead abandoned leaves the history where it found it.
void ahead_chain(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const std::vector<uint32_t> prompt = prompt_of(41, 6, vocab);
    for (size_t width : {1, 2})
        for (bool ignore_eos : {false, true}) {
            const auto decode = [&](bool device, infer::Model::Ahead& ahead, size_t& length) {
                auto calls = std::make_shared<std::atomic<uint64_t>>(0), unusable = std::make_shared<std::atomic<uint64_t>>(0);
                std::vector<backend::BackendPtr> b;
                for (size_t m = 0; m < width; ++m)
                    b.push_back(device ? backend::BackendPtr(std::make_shared<DeviceIds>(calls, unusable, -1, (uint32_t)tok.eos_id)) : cpus(1)[0]);
                infer::ModelOptions options;
                options.kv_tokens = 8 * kBlock;
                options.argmax_rows = 2;
                infer::PlacementRequest request;
                for (size_t m = 0; m < width; ++m) request.names.push_back("device " + std::to_string(m));
                request.width = width;
                request.ubatch = kUbatch;
                auto model = infer::place_model(infer::gguf_weights(weights), std::move(b), request, options).model;
                require(model->feeds() == device, "ahead chain: a model takes fed passes where its devices give no argmax, or none where they do");
                infer::Sampling gp;
                gp.temp = 0;
                gp.max_tokens = 24;
                gp.ignore_eos = ignore_eos;
                bpe::Tokenizer t(weights);
                infer::RNG rng;
                const std::vector<uint32_t> gen = infer::generate(*model, t, gp, rng, model->prefill(prompt));
                ahead = model->ahead_passes();
                length = (size_t)model->n_tokens();
                if (device) {
                    // A pass ahead abandoned undoes its row and keeps the one fed before it.
                    const float* row = nullptr;
                    model->step_ahead(gen.back(), UINT32_MAX, &row);
                    require(model->end_ahead() == !row && (size_t)model->n_tokens() == length + 1, "ahead chain: an abandoned pass ahead left the history off its last fed row");
                }
                return gen;
            };
            infer::Model::Ahead host, dev;
            size_t host_length = 0, dev_length = 0;
            const std::vector<uint32_t> want = decode(false, host, host_length), got = decode(true, dev, dev_length);
            const std::string at = " at width " + std::to_string(width) + (ignore_eos ? " under ignore_eos" : "");
            require(got == want, "ahead chain: ids a pass ahead differ from the host's" + at);
            require(dev_length == host_length, "ahead chain: the history after the decode differs from the host's" + at);
            require(!host.recorded && dev.recorded + 2 >= want.size() && dev.abandoned <= 1, "ahead chain: passes ahead " + std::to_string(dev.recorded) + " for " + std::to_string(want.size()) + " ids" + at);
            checks += 3;
        }
}

// The room rule at its owner (docs/SERVER.md, A prompt larger than the context), with no route before the scheduler.
// Under refuse a prompt may take all but one row and a reply ends at the limit; under shift a prompt leaves an eighth or its cap.
void reply_room(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const auto pool_of = [&](size_t blocks) { return on(weights, [] { return cpus(1); })(blocks * kBlock, kUbatch); };
    const auto refused = [&](server::Scheduler& sched, size_t n, const server::SampleParams& p) {
        try {
            sched.submit(prompt_of(71, n, vocab), p);
        } catch (const server::TooLong& e) {
            return std::string(e.what());
        }
        return std::string();
    };
    const auto has = [](const std::string& why, const std::string& part) { return why.find(part) != std::string::npos; };
    server::SampleParams open, capped, huge;
    open.until_limit = true;
    capped.max_tokens = 100;
    huge.max_tokens = std::numeric_limits<int>::max();
    {
        auto model = pool_of(8);
        server::Scheduler sched(*model, tok, kSeqs, 64, 0, false, 0, nullptr, 0, true, {}, 0, {}, nullptr, true);
        const size_t limit = sched.token_limit(), room = limit - limit / server::Scheduler::kReplyRoom;
        require(sched.prompt_room(open) == room && sched.prompt_room(capped) == limit - 100 && sched.prompt_room(huge) == 0,
                "under shift, the rows a prompt may take beside its reply: " + std::to_string(sched.prompt_room(open)) + " of " + std::to_string(limit));
        const std::string why = refused(sched, room + 1, open);
        require(has(why, std::to_string(room + 1) + " tokens") && has(why, "leaves " + std::to_string(limit - room - 1) + " for its reply") && has(why, std::to_string(limit - room)),
                "under shift, an uncapped prompt a row past its room was admitted, or refused without its numbers: " + why);
        require(refused(sched, room, open).empty() && refused(sched, limit - 100, capped).empty() && !refused(sched, limit - 99, capped).empty() && !refused(sched, 1, huge).empty(),
                "under shift, the room's edge, uncapped and capped, was not held at submit");
    }
    const size_t limit = 4 * kBlock;
    {
        auto model = pool_of(4);
        server::Scheduler sched(*model, tok, kSeqs, 64);
        require(sched.token_limit() == limit, "a pool of " + std::to_string(limit) + " tokens gave requests " + std::to_string(sched.token_limit()));
        for (const auto* p : {&open, &capped, &huge}) {
            const std::string at = refused(sched, limit, *p), past = refused(sched, limit + 1, *p);
            require(sched.prompt_room(*p) == limit - 1 && refused(sched, limit - 1, *p).empty(), "under refuse, a prompt that leaves one token of room was not taken");
            require(has(at, std::to_string(limit) + " tokens") && has(past, std::to_string(limit + 1) + " tokens") && has(past, std::to_string(limit)) && !has(at + past, "max_tokens"),
                    "under refuse, a prompt that fills the limit was admitted, or refused without its numbers: " + at + "; " + past);
        }
    }
    // Replies up to the limit, on a pool of one request's limit and on one of three, plain and with lookup drafts: each is its reply on a model with more room, cut at the limit.
    const size_t lengths[] = {limit - 1, limit - 2, limit - 9, limit - 60, limit - 200};
    std::vector<Req> asked, wide;
    for (size_t i = 0; i < std::size(lengths); ++i)
        for (const int cap : {0, 100, std::numeric_limits<int>::max()}) {
            const std::vector<uint32_t> prompt = prompt_of((uint32_t)(5 + i), lengths[i], vocab);
            asked.push_back(Req{prompt, cap});
            wide.push_back(Req{prompt, (int)std::min<size_t>(cap ? (size_t)cap : limit, limit - lengths[i])});
        }
    std::vector<Reply> alone;
    for (const Req& r : wide) {
        auto model = pool_of(8);
        alone.push_back(serve(*model, tok, 1, {{r}})[0]);
        require(alone.back().size() == (size_t)r.cap, "a reply with room beside it did not run to its cap");
    }
    for (const size_t blocks : {4, 12})
        for (const size_t draft_max : {0, 7}) {
            const std::string what = "on " + std::to_string(blocks) + " blocks with " + std::to_string(draft_max) + " drafts, ";
            auto model = on(weights, [] { return cpus(1); }, 8, 0, 3, draft_max + 1)(blocks * kBlock, kUbatch);
            infer::spec::Lookup lookup;
            server::Scheduler sched(*model, tok, 3, 64, 0, false, 0, draft_max ? &lookup : nullptr, draft_max, false, {}, limit);
            require(sched.token_limit() == limit, what + "a request may hold " + std::to_string(sched.token_limit()));
            std::vector<std::shared_ptr<server::Request>> handles;
            for (const Req& r : asked) handles.push_back(sched.submit(r.prompt, params_of(r)));
            Running runner(sched);
            try {
                for (size_t i = 0; i < asked.size(); ++i) {
                    const std::string one = what + "a prompt of " + std::to_string(asked[i].prompt.size()) + " with a cap of " + std::to_string(asked[i].cap);
                    same(alone[i], drain(*handles[i]), one);
                    require(handles[i]->finish() == "length", one + " ended with " + handles[i]->finish());
                }
                uint64_t verifies = 0;
                for (const auto& h : handles) verifies += h->passes().verifies;
                require((verifies > 0) == (draft_max > 0), what + std::to_string(verifies) + " verifies ran");
                ledger(sched.stats(), *model, what + "after the replies to the limit");
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
        }
    // The CLI's reply ends at the same row, whatever -n asks past it.
    auto model = pool_of(4);
    infer::Sampling gp;
    gp.temp = 0;
    gp.max_tokens = 1000;
    infer::RNG rng;
    bpe::Tokenizer t(weights);
    const std::vector<uint32_t> gen = infer::generate(*model, t, gp, rng, model->prefill(prompt_of(5 + 3, limit - 60, vocab)));
    std::vector<uint32_t> want;
    for (const auto& token : alone[9]) want.push_back(token.id);
    require(gen == want, "generate past the context gave " + std::to_string(gen.size()) + " tokens, or others than a served reply");
}

// A backend whose queue a submission holds for its whole nap, as a Vulkan member's is between prepare() and queued(): a copy, a write or a submission on it from another thread meanwhile is counted.
// While `watching`, a stage's submission holds the queue for kSlow and a call of the scheduler's thread first waits up to kWindow for one, which only a call outside the stages' hold can meet.
struct Owned : NoCpu {
    static constexpr std::chrono::milliseconds kWindow{500}, kSlow{200};
    std::chrono::milliseconds nap;
    std::atomic<std::thread::id> lent{}, scheduler{}, stage{};
    std::atomic<size_t> crossed{0}, waited{0};
    std::atomic<bool> watching{false};
    std::mutex m;
    std::condition_variable lending;
    Owned(Submitters* s, int ms) : NoCpu(s), nap(ms) {}
    void check() {
        const std::thread::id me = std::this_thread::get_id();
        if (watching.load() && me == scheduler.load()) {
            std::unique_lock<std::mutex> lk(m);
            ++waited;
            lending.wait_for(lk, kWindow, [&] { const std::thread::id h = lent.load(); return h != std::thread::id() && h != me; });
        }
        const std::thread::id holder = lent.load();
        if (holder != std::thread::id() && holder != me) ++crossed;
    }
    backend::Ticket submit() override {
        check();
        const std::thread::id me = std::this_thread::get_id();
        if (me != scheduler.load()) stage.store(me);
        {
            std::lock_guard<std::mutex> lk(m);
            lent.store(me);
        }
        lending.notify_all();
        std::this_thread::sleep_for(watching.load() && me != scheduler.load() ? kSlow : nap);
        const backend::Ticket t = NoCpu::submit();
        lent.store(std::thread::id());
        return t;
    }
    void copy(backend::Buffer& dst, size_t dst_off, const backend::Buffer& src, size_t src_off, size_t bytes) override {
        check();
        NoCpu::copy(dst, dst_off, src, src_off, bytes);
    }
    void write(backend::Buffer& dst, size_t off, const void* src, size_t bytes) override {
        check();
        NoCpu::write(dst, off, src, bytes);
    }
};

// A boundary's state forked from host memory while a prompt is read beside a reply: the copies run on the stage's thread, and no call of the scheduler's thread goes into a held queue.
// A hybrid model on a layer split of two non-CPU devices at its default passes, so the last stage's device is recorded on its thread while another pass is in flight.
void boundary_fork_held(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    Submitters seen;
    std::shared_ptr<Owned> device;
    const Make owned = on(weights, [&seen, &device] {
        device = std::make_shared<Owned>(&seen, 15);
        return std::vector<backend::BackendPtr>{std::make_shared<Slow>(&seen, 15), device};
    }, 4, 3);
    auto model = owned(4096, 0);
    device->crossed = 0;
    std::vector<uint32_t> edit;
    Reply got;
    server::Scheduler::Stats stats;
    {
        server::Scheduler sched(*model, tok, 4, 64, 0, false, (size_t)1 << 30, nullptr, 0, false, {});
        Running runner(sched);
        device->scheduler = runner.thread.thread.get_id();
        try {
            // Two turns, each read again: the second's donor supersedes the first's, so an edit of the second turn forks the first turn's boundary with its state from host memory.
            std::vector<uint32_t> prompt = prompt_of(5, 300, vocab), first_next;
            for (size_t turn = 1; turn <= 2; ++turn) {
                const auto h = sched.submit(prompt, params_of(Req{prompt, 100}));
                std::vector<uint32_t> next = prompt;
                for (const auto& t : drain(*h)) next.push_back(t.id);
                next.push_back(1);
                next.push_back(2);
                sched.follow(h, next, true);
                const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
                while (sched.stats().reprefills < turn || sched.stats().boundaries < turn) {
                    require(std::chrono::steady_clock::now() < until, "a boundary fork beside a prompt read beside a reply: a turn was not read again with its boundary kept in 60 seconds");
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                if (turn == 1) first_next = next;
                prompt = next;
                const std::vector<uint32_t> tail = prompt_of(10 + (int)turn, 50, vocab);
                prompt.insert(prompt.end(), tail.begin(), tail.end());
            }
            // A long request evicts the donors to host memory, so the edit's history is a host copy and its state the boundary's.
            const std::vector<uint32_t> evicting = prompt_of(9, 3600, vocab);
            drain(*sched.submit(evicting, params_of(Req{evicting, 8})));
            const std::vector<uint32_t> other = prompt_of(30, 50, vocab), reply_prompt = prompt_of(40, 50, vocab), long_prompt = prompt_of(41, 2000, vocab);
            edit = first_next;
            edit.insert(edit.end(), other.begin(), other.end());
            const auto r = sched.submit(reply_prompt, params_of(Req{reply_prompt, 300}));
            server::Request::Token first;
            require(r->next(first, server::Request::Clock::now() + std::chrono::seconds(120)) == server::Request::Next::id, "a boundary fork beside a prompt read beside a reply: the reply gave no token");
            // The long prompt is recorded on the stage's thread; once that thread has submitted, the edit comes, watched until its first token.
            device->stage = std::thread::id();
            const auto l = sched.submit(long_prompt, params_of(Req{long_prompt, 8}));
            for (const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60); device->stage.load() == std::thread::id();) {
                require(std::chrono::steady_clock::now() < until, "a boundary fork beside a prompt read beside a reply: no stage's thread submitted in 60 seconds");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            device->watching = true;
            const auto e = sched.submit(edit, params_of(Req{edit, 32}));
            server::Request::Token edited;
            const bool came = e->next(edited, server::Request::Clock::now() + std::chrono::seconds(120)) == server::Request::Next::id;
            device->watching = false;
            require(came, "a boundary fork beside a prompt read beside a reply: the edit gave no token");
            got.push_back(edited);
            for (const auto& t : drain(*e)) got.push_back(t);
            drain(*l);
            collect(*r);
            stats = sched.stats();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(stats.boundary_hits >= 1, "a boundary fork beside a prompt read beside a reply: " + std::to_string(stats.boundary_hits) + " requests forked a boundary, against one at least");
    std::cout << "server-passes-cpu: a boundary fork beside a prompt read beside a reply: " << device->waited.load() << " calls of the scheduler's thread watched, " << device->crossed.load() << " met a held queue\n";
    require(device->crossed == 0, "a boundary fork beside a prompt read beside a reply: " + std::to_string(device->crossed.load()) + " calls met a queue a stage's submission held");
    const Make plain = on(weights, [] { return cpus(1); }, 3, 3);
    auto fresh = plain(4096, 0);
    same(serve(*fresh, tok, 3, {{Req{edit, 32}}})[0], got, "a boundary fork beside a prompt read beside a reply, the edit's reply");
    ++checks;
}

// Drafts shared among replies: four replies on a hybrid model whose two marks let two of them draft at once, every draft right so the price tells none apart, on one CPU and on two at two passes in flight.
// Every reply verifies drafts in at least half as many passes as the one that verifies most, a guard for uneven replies once measured (28, 28, 14 and 14 tokens a second on Flash-Next 2x2), which this does not reproduce.
void shared_drafts(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    std::vector<Req> reqs;
    for (uint32_t r = 0; r < 4; ++r) reqs.push_back({prompt_of(20 + r, 43, vocab), 160});
    const std::vector<Reply> ref = alone(on(weights, [] { return cpus(1); }), tok, pool, reqs);
    // A slow device that is no CPU's, so a pass stays in flight while the next is formed, with columns for drafts.
    struct WideSlow : Slow {
        using Slow::Slow;
        size_t decode_columns() const override { return 16; }
    };
    Submitters seen;
    for (const size_t stages : {size_t(1), size_t(2)}) {
        const Make make = on(weights, [stages, &seen] {
            std::vector<backend::BackendPtr> v;
            for (size_t i = 0; i < stages; ++i) v.push_back(std::make_shared<WideSlow>(&seen, 2));
            return v;
        }, 8, 0, 2, 4);
        // A ubatch that holds the four prompts, so they are read before any reply decodes, as no prompt then waits for the service rule's measured prices to let it beside a reply.
        auto model = make(pool, (int)(reqs.size() * reqs.front().prompt.size()));
        Replies right;
        right.reqs = &reqs, right.replies = &ref, right.vocab = vocab, right.miss = false;
        server::Scheduler sched(*model, tok, kSeqs, 64, stages, false, 0, &right, 3, false, {});
        std::map<const server::Request*, size_t> verifies;
        std::vector<std::shared_ptr<server::Request>> handles;
        std::set<const server::Request*> decoding;
        // The retired pass in which each reply first decoded and the one in which the first reply came within a verify of its end, so a run where the four never decoded at once says so.
        std::map<const server::Request*, size_t> first_decode;
        size_t retired = 0, first_end = 0, together = 0;
        bool ended = false;
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            ++retired;
            for (size_t e = 0; e < t.requests.size(); ++e) {
                if (!ended && t.from[e] + t.rows[e] + 4 >= t.requests[e]->prompt_tokens() + 160) ended = true, first_end = retired;
                // Counted while all four decode and none is within a verify of its end.
                if (t.from[e] >= t.requests[e]->prompt_tokens() && decoding.insert(t.requests[e]).second) first_decode[t.requests[e]] = retired;
                if (!ended && decoding.size() == reqs.size() && t.every[e] && t.rows[e] > 1) ++verifies[t.requests[e]];
            }
            together += !ended && decoding.size() == reqs.size();
        };
        for (const Req& r : reqs) handles.push_back(sched.submit(r.prompt, params_of(r)));
        Running runner(sched);
        try {
            for (auto& h : handles) drain(*h);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        size_t lo = SIZE_MAX, hi = 0;
        std::string counts, starts;
        for (const auto& h : handles) {
            lo = std::min(lo, verifies[h.get()]), hi = std::max(hi, verifies[h.get()]);
            counts += " " + std::to_string(verifies[h.get()]);
            starts += " " + (first_decode.count(h.get()) ? std::to_string(first_decode[h.get()]) : std::string("none"));
        }
        const std::string where = "drafts shared among four replies over two marks on " + std::to_string(stages) + " CPU" + (stages == 1 ? "" : "s");
        const std::string passes = "first decoded in retired passes" + starts + ", the first end in pass " + std::to_string(first_end) + " of " + std::to_string(retired) + ", " +
                                   std::to_string(together) + " passes with all four decoding";
        std::cout << "server-passes-cpu: " << where << ": verifies per reply" << counts << "; " << passes << std::endl;
        require(together > 0, where + ": the four replies never decoded at once, so no verify was counted; " + passes);
        require(hi > 0 && 2 * lo >= hi, where + ": verifies per reply" + counts);
    }
}

// A prompt's rows ride a reply's pass, and its next pass is formed and takes the first stage while the ride has yet to run the second (Model::begin_pass): every logits bit is that of the passes run one after another.
// Abandoning the ride takes the pass behind it along, and abandoning that one alone and then the ride leaves both histories where the ride found them.
void behind_ride(const gguf::GGUFModel& weights, uint32_t vocab) {
    const std::vector<uint32_t> reply = prompt_of(51, 5, vocab), prompt = prompt_of(52, 32, vocab);
    enum class Way { apart, behind, undo_ride, undo_last };
    const auto run = [&](Way way) {
        auto model = on(weights, [] { return cpus(2); })(8 * kBlock, 64);
        infer::ExecContext ctx;
        model->reserve_passes(ctx, 2, 64, 2);
        infer::Sequence a = model->make_sequence(), b = model->make_sequence();
        const auto stage = [&](size_t slot, size_t s) { model->run_pass_stage(ctx, slot, s); };
        const infer::BatchEntry first{&a, reply.data(), 4, false};
        model->begin_pass(ctx, 0, &first, 1, 0);
        stage(0, 0), stage(0, 1);
        model->end_pass(ctx, 0);
        const std::vector<infer::BatchEntry> ride{{&a, &reply[4], 1, true}, {&b, prompt.data(), 16, false}};
        const infer::BatchEntry last{&b, prompt.data() + 16, 16, true};
        std::vector<float> rows;
        const auto take = [&](size_t slot) {
            const float* row = model->pass_logits(ctx, slot, 0);
            rows.insert(rows.end(), row, row + vocab);
            model->end_pass(ctx, slot);
        };
        model->begin_pass(ctx, 0, ride.data(), ride.size(), 0, true);
        stage(0, 0);
        if (way == Way::apart) stage(0, 1), take(0);
        model->begin_pass(ctx, 1, &last, 1, 1);
        stage(1, 0);
        if (way == Way::undo_ride || way == Way::undo_last) {
            if (way == Way::undo_last) require(model->abort_pass(ctx, 1).empty(), "behind a ride: the pass behind it took another along");
            const std::vector<size_t> later = model->abort_pass(ctx, 0);
            require(way == Way::undo_last ? later.empty() : later == std::vector<size_t>{1}, "behind a ride: the ride abandoned did not take the pass behind it along");
            require(!a.in_flight() && !b.in_flight() && a.length() == 4 && b.length() == 0, "behind a ride: an abandoned ride left a history past where it found it");
            return rows;
        }
        if (way == Way::behind) stage(0, 1);
        stage(1, 1);
        if (way == Way::behind) take(0);
        take(1);
        require(a.length() == 5 && b.length() == 32, "behind a ride: a history short of its rows");
        return rows;
    };
    const std::vector<float> want = run(Way::apart), got = run(Way::behind);
    require(want.size() == 2 * vocab && got.size() == want.size() && !std::memcmp(want.data(), got.data(), want.size() * sizeof(float)), "behind a ride: the logits differ from those of the passes run one after another");
    run(Way::undo_ride);
    run(Way::undo_last);
    ++checks;
}

// A short newcomer's last 13 rows fail at the first stage behind a replies' pass in flight that carried its rows: it ends with the error, and the others give the ids they give alone (docs/TESTS.md).
// With `draft_max` the replies draft their own next tokens, and the pass undone must be one that verified drafts; `drafter` loads the embedded drafter too, with which both are read again from their start, once each.
void failed_behind_ride(const gguf::GGUFModel& weights, uint32_t vocab, size_t draft_max = 0, bool drafter = false, size_t ids_a_row = 1 /* the ids the model embeds a row */, const std::vector<int>& shares = {} /* the two stages' layers */) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    Submitters seen;
    struct Refuses : Slow {
        size_t most = 34;                                    // the rows of a ride at most
        size_t ids_a_row = 1;                                // the ids the model embeds a row
        std::atomic<size_t> refused{0}, rides{0}, last{0};   // the last rows' passes, those of the replies with the 32 rows before them, and the rows of the latest of these
        using Slow::Slow;
        void embed(backend::Slice dst, backend::WeightView weight, size_t nin, size_t nrows, const uint32_t* ids, size_t n) override {
            const size_t rows = n / ids_a_row;
            if (!refused.load() && rows >= 33 && rows <= most) ++rides, last = rows;
            // The newcomer's alone: the rows a reply reads again may be 13 too.
            if (rows == 13 && !refused.load()) {
                ++refused;
                throw std::runtime_error("injected");
            }
            Slow::embed(dst, weight, nin, nrows, ids, n);
        }
    };
    std::vector<Req> others{{prompt_of(47, 4, vocab), 60}, {prompt_of(48, 4, vocab), 60}, {prompt_of(49, 1200, vocab), 2}};
    // A file's own end token must not end a drafting reply before the failure.
    for (Req& r : others) r.ignore_eos = drafter;
    const std::vector<Reply> want = alone(on(weights, [] { return cpus(1); }), tok, pool, others);
    size_t refused = 0, undone = 0;
    for (size_t round = 0; round < 6 && !undone; ++round) {
        const auto first = std::make_shared<Refuses>(&seen, 70);
        first->most = 32 + 2 * (draft_max + 1);
        first->ids_a_row = ids_a_row;
        const auto devices = [&] { return std::vector<backend::BackendPtr>{first, std::make_shared<Slow>(&seen, 70)}; };
        auto model = on(weights, devices, 8, 0, draft_max ? 3 : 0, draft_max ? draft_max + 1 : 0, drafter, 1, {}, 0, shares)(pool, 512);
        Replies drafts;
        drafts.reqs = &others, drafts.replies = &want, drafts.vocab = vocab, drafts.miss = false;
        server::Scheduler sched(*model, tok, kSeqs, 64, 0, false, 0, draft_max ? &drafts : nullptr, draft_max);
        // Priced as in short_newcomer.
        sched.stage_ms = [](size_t, const server::PassWork& w) {
            size_t rows = w.decode_rows;
            for (const auto& c : w.chunks) rows += c.rows;
            return 70.0 + 0.05 * (double)rows;
        };
        std::atomic<size_t> chunks{0};
        size_t rides = 0;
        std::vector<std::shared_ptr<server::Request>> handles;
        std::vector<size_t> starts(2);   // how often each reply's rows were read from its start
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            bool replies = false, late = false;
            for (size_t e = 0; e < t.requests.size(); ++e) {
                for (size_t i = 0; i < starts.size(); ++i) starts[i] += t.requests[e] == handles[i].get() && t.from[e] == 0;
                chunks += t.requests[e]->prompt_tokens() == 1200 && t.from[e] < 1200;
                replies = replies || (t.requests[e]->prompt_tokens() == 4 && t.from[e] >= 4);
                late = late || (t.requests[e]->prompt_tokens() == 45 && t.rows[e] == 32);
            }
            rides += replies && late;
        };
        for (const Req& r : others) handles.push_back(sched.submit(r.prompt, params_of(r)));
        std::thread runner([&] { sched.run(); });
        std::vector<Reply> got;
        std::string finish, error;
        try {
            for (const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60); sched.stats().service.objective.unmet == 0 || chunks.load() < 4;) {
                require(std::chrono::steady_clock::now() < until, "failed behind a ride: the long prompt read no four chunks");
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            const Req late{prompt_of(50, 45, vocab), 2};
            const auto h = sched.submit(late.prompt, params_of(late));
            collect(*h, true);
            finish = h->finish(), error = h->error();
            for (auto& o : handles) got.push_back(drain(*o));
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        refused = first->refused.load();
        // The undone ride is the latest one, and more than a row a reply in it are drafts; with `drafter` both replies are in it with all of theirs.
        undone = refused && (!draft_max || first->last.load() > (drafter ? first->most - 1 : 34)) ? first->rides.load() - rides : 0;
        std::cout << "server-passes-cpu: a newcomer whose last rows fail in a pass of their own" << (draft_max ? ", drafting" : "") << ": ended with " << finish << ", " << refused << " refused, " << undone << " rides undone, the latest of "
                  << first->last.load() << " rows" << std::endl;
        require(!refused || (finish == "error" && error == "injected"), "failed behind a ride: the newcomer ended with " + finish + " " + error);
        for (size_t i = 0; i < want.size(); ++i) same(want[i], got[i], "failed behind a ride, request " + std::to_string(i));
        for (size_t i = 0; drafter && undone && i < starts.size(); ++i)
            require(starts[i] == 2, "failed behind a ride: reply " + std::to_string(i) + " was read from its start " + std::to_string(starts[i]) + " times, against 2");
    }
    require(undone > 0, "failed behind a ride: the newcomer's last rows never failed behind a replies' pass in flight that carried its rows");
    ++checks;
}

// A reply that cannot grow while a prompt's chunk holds the blocks it asks for, beside two replies that each write in a pass of their own on two stages (issue 3014).
// The prompt cannot go on while a reply is stalled, and a second replies' pass in its slot would keep the chunk from the second stage, so the stalled reply would wait until one of the others ended.
void stalled_beside_two_passes(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    Submitters seen;
    struct Wide : Slow {
        using Slow::Slow;
        size_t decode_columns() const override { return 64; }
    };
    // The second stage is the slower one, so two replies' passes keep it busy.
    const Make wide = on(weights, [&seen] { return std::vector<backend::BackendPtr>{std::make_shared<Wide>(&seen, 1), std::make_shared<Wide>(&seen, 2)}; });
    // The first reply reserves three blocks and asks for more past 384 tokens; the others' and the prompt's reservations leave none free.
    const Req grows{prompt_of(47, 128, vocab)}, b{prompt_of(48, 4, vocab), 380}, c{prompt_of(49, 4, vocab), 380}, late{prompt_of(50, 400, vocab)};
    const auto params = [](const Req& r) {
        server::SampleParams p = params_of(r);
        p.logprobs = false;
        p.ignore_eos = true;
        return p;
    };
    auto model = wide(15 * kBlock, 512);
    server::Scheduler sched(*model, tok, kSeqs, 64, 0);
    sched.stage_ms = [](size_t, const server::PassWork& w) {
        size_t n = w.decode_rows;
        for (const auto& c : w.chunks) n += c.rows;
        return 4.0 + 0.05 * (double)n;
    };
    std::shared_ptr<server::Request> prompt;
    size_t behind = 0, most = 0;
    bool nearing = false;
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        behind += prompt != nullptr;
        bool with = false;
        for (size_t e = 0; e < t.requests.size(); ++e) {
            if (t.requests[e]->prompt_tokens() != grows.prompt.size()) continue;
            with = true;
            most = std::max(most, behind);
            behind = 0;
            nearing = t.from[e] == 382;
        }
        // Sent as the pass without the reply retires, so its first chunk is formed just before the reply's own pass lands, whose next row is past its blocks.
        if (nearing && !with && !prompt) prompt = sched.submit(late.prompt, params(late));
    };
    const auto first = sched.submit(grows.prompt, params(grows)), second = sched.submit(b.prompt, params(b)), third = sched.submit(c.prompt, params(c));
    std::thread runner([&] { sched.run(); });
    try {
        drain(*second);
        drain(*third);
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    first->cancel();
    sched.stop();
    runner.join();
    most = std::max(most, behind);
    std::cout << "server-passes-cpu: a reply that could not grow beside a prompt's chunk waited behind " << most << " passes, " << sched.stats().stalls << " stalls\n";
    require(prompt != nullptr && sched.stats().stalls > 0, "the reply never failed to grow beside the prompt's chunk");
    require(most <= 24, "a reply that could not grow beside a prompt's chunk on two stages waited behind " + std::to_string(most) + " passes of the others");
    ++checks;
}

// The long prompt's rows, its passes retired before the newcomer arrives, and the newcomer's rows.
struct Newcomer {
    size_t rows, passes, newcomer;
};

// A newcomer under overload (docs/SERVER.md, The service rule): two slow replies leave the objective unmet, beside a long prompt just begun or read for some passes, and alone.
// An 85-token prompt sent then is quick and rides the replies' pass, held by counts of passes rather than their times: a slower runner adds no pass between its rides, since the objective only falls further short there.
void short_newcomer(const gguf::GGUFModel& weights, uint32_t vocab, const Newcomer& c) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock, ubatch = 512;
    Submitters seen;
    // Devices whose decode kernels hold every reply in one pass, as a GPU's do, so the replies pack into one pass and a slot formed while it flies has no prompt due.
    struct Wide : Slow {
        using Slow::Slow;
        size_t decode_columns() const override { return 64; }
    };
    const Make split = on(weights, [&seen] {
        std::vector<backend::BackendPtr> v;
        for (size_t i = 0; i < 2; ++i) v.push_back(std::make_shared<Slow>(&seen, 70));
        return v;
    });
    const Make wide = on(weights, [&seen] {
        std::vector<backend::BackendPtr> v;
        for (size_t i = 0; i < 2; ++i) v.push_back(std::make_shared<Wide>(&seen, 70));
        return v;
    });
    const Req a{prompt_of(47, 4, vocab), 120}, b{prompt_of(48, 4, vocab), 120};
    const Req late{prompt_of(50, c.newcomer, vocab), 2};
    const bool beside = c.rows > 0;
    const std::string where = std::string(!beside ? " alone" : c.passes ? " beside a long prompt under way" : " beside a long prompt") + (c.newcomer < 85 ? ", of 48 rows," : "");
    const Req slow{prompt_of(49, std::max<size_t>(c.rows, 1), vocab), 2};
    auto model = (beside ? split : wide)(pool, ubatch);
    server::Scheduler sched(*model, tok, kSeqs, 64, 0);
    // Each stage's time is given, its device's 70 ms and a little a row, so the rule prices the newcomer alike on any runner.
    // Measured, a stage the test's process was descheduled in priced it past the step gap's cap, and it waited for the wait bound.
    sched.stage_ms = [](size_t, const server::PassWork& w) {
        size_t rows = w.decode_rows;
        for (const auto& c : w.chunks) rows += c.rows;
        return 70.0 + 0.05 * (double)rows;
    };
    // The scheduler thread counts retired passes, and once the newcomer is sent, the replies' passes without its rows before its first rows and between its rides, and its rides; the newcomer is the only prompt of its length.
    std::atomic<size_t> retired{0}, long_passes{0};
    std::atomic<bool> sent{false};
    size_t misses = 0, before = 0, between = 0, rides = 0, tail = 0;   // tail: the rows of its last pass
    std::vector<std::pair<size_t, bool>> turns;   // the long prompt's chunk passes and, true, the newcomer's passes, by formation
    bool rode = false, read = false, long_read = false;
    // Between two steps of a reply until the long prompt is read, the most other passes that retired and the long prompt's slice furthest past its bound, counted, since a slower runner stretches times.
    // Only the newcomer's rides can be priced within the chunk budget, and which follows the machine, so the layout gives a step or at most twice the largest of them.
    struct Since {
        size_t passes = 0, rows = 0, bound = 0;
    };
    std::map<const server::Request*, Since> stepped;
    size_t most_passes = 0, most_rows = 0, at_bound = 0, newcomer_cell = 0;
    const auto past = [](size_t rows, size_t bound) { return (long long)rows - (long long)bound; };
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        ++retired;
        // The long prompt's rows, but not from where its rest fits one pass, since it may be quick itself there and ride whole (docs/SERVER.md, The service rule).
        size_t long_rows = 0, newcomer_rows = 0;
        for (size_t e = 0; e < t.requests.size(); ++e) {
            if (t.requests[e]->prompt_tokens() == slow.prompt.size() && t.from[e] + ubatch < slow.prompt.size()) long_rows = std::max(long_rows, t.rows[e]);
            if (t.requests[e]->prompt_tokens() == late.prompt.size() && t.from[e] < late.prompt.size()) newcomer_rows = std::max(newcomer_rows, t.rows[e]);
        }
        for (size_t e = 0; e < t.requests.size(); ++e) long_read = long_read || (t.requests[e]->prompt_tokens() == slow.prompt.size() && t.from[e] + t.rows[e] >= slow.prompt.size());
        long_passes += long_rows > 0;
        const size_t bound = std::max(server::kPieceStep, 2 * newcomer_cell);
        newcomer_cell = std::max(newcomer_cell, server::PriceTable::step_of(newcomer_rows));
        for (auto& entry : stepped) {
            ++entry.second.passes;
            if (long_rows && (!entry.second.rows || past(long_rows, bound) > past(entry.second.rows, entry.second.bound))) entry.second.rows = long_rows, entry.second.bound = bound;
        }
        for (size_t e = 0; e < t.requests.size(); ++e)
            if (t.requests[e]->prompt_tokens() == 4 && t.from[e] >= 4) {
                const auto it = stepped.find(t.requests[e]);
                if (it != stepped.end()) {
                    if (!long_read) most_passes = std::max(most_passes, it->second.passes - 1);
                    if (it->second.rows && (!most_rows || past(it->second.rows, it->second.bound) > past(most_rows, at_bound))) most_rows = it->second.rows, at_bound = it->second.bound;
                }
                stepped[t.requests[e]] = {};
            }
        const auto prompt_in = [&](size_t length) {
            for (size_t e = 0; e < t.requests.size(); ++e)
                if (t.requests[e]->prompt_tokens() == length && t.from[e] < length) return true;
            return false;
        };
        if (prompt_in(late.prompt.size())) turns.push_back({t.formed, true});
        else if (prompt_in(slow.prompt.size())) turns.push_back({t.formed, false});
        if (!sent.load() || read) return;
        bool replies = false, carried = false;
        for (size_t e = 0; e < t.requests.size(); ++e) {
            replies = replies || (t.requests[e]->prompt_tokens() == 4 && t.from[e] >= 4);
            if (t.requests[e]->prompt_tokens() != late.prompt.size()) continue;
            carried = true;
            tail = t.rows[e];
            read = t.from[e] + t.rows[e] == late.prompt.size();
        }
        if (carried) {
            (rode ? between : before) = std::max(rode ? between : before, misses);
            misses = 0;
            rode = true;
            ++rides;
        } else if (replies) {
            ++misses;
        }
    };
    std::vector<std::shared_ptr<server::Request>> handles{sched.submit(a.prompt, params_of(a)), sched.submit(b.prompt, params_of(b))};
    if (beside) handles.push_back(sched.submit(slow.prompt, params_of(slow)));
    Running runner(sched);
    try {
        // Once the objective has gone unmet beside the long prompt, or alone once the replies have taken a dozen passes and their pass is priced, the newcomer arrives.
        for (const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60); beside ? sched.stats().service.objective.unmet == 0 || long_passes.load() < c.passes : retired.load() < 12;) {
            require(std::chrono::steady_clock::now() < until, "the reply objective never went unmet on two devices of 70 ms a pass");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        sent = true;
        handles.push_back(sched.submit(late.prompt, params_of(late)));
        for (auto& h : handles) drain(*h);
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    // Before its first rows, the passes in flight when it arrived (S + 1 = 3 slots), one formed before its admission and one replies' pass whose turn it was not; between its rides, the passes in flight beside its ride's and that one.
    // Two learning steps, 16 rows and twice that, price the rest, which rides whole: three rides at most, where chunks' turns of the smallest slice took six.
    const size_t slots = 3, most_rides = 3;
    require(read, "a short newcomer under an unmet objective" + where + " never read its prompt");
    require(before <= slots + 2, "a short newcomer under an unmet objective" + where + " waited " + std::to_string(before) + " replies' passes for its first rows, against the passes in flight and two more");
    require(between <= slots, "a short newcomer under an unmet objective" + where + " missed " + std::to_string(between) + " replies' passes in a row between its rides, against the passes in flight");
    require(rides <= most_rides, "a short newcomer under an unmet objective" + where + " took " + std::to_string(rides) + " passes to read its rows, against " + std::to_string(most_rides) + ", the learning steps and the rest");
    // The long prompt's chunks formed between the newcomer's last two passes.
    std::sort(turns.begin(), turns.end());
    while (!turns.empty() && !turns.back().second) turns.pop_back();
    size_t ahead = 0;
    require(c.newcomer == 85 || (rides > 1 && tail == 16), "a short newcomer" + where + " read its last " + std::to_string(tail) + " rows in pass " + std::to_string(rides) + ", where a ride should leave 16");
    while (ahead + 1 < turns.size() && !turns[turns.size() - 2 - ahead].second) ++ahead;
    require(c.newcomer == 85 || ahead == 0, "a short newcomer under an unmet objective" + where + " let " + std::to_string(ahead) + " chunks of the long prompt go ahead of its last 16 rows, which a chunk's turn finishes");
    std::cout << "server-passes-cpu: a quick newcomer" << where << ": at most " << most_passes << " other passes and " << most_rows << " rows of the long prompt a pass between two steps of a reply, against " << at_bound << std::endl;
    // Between two steps of a reply, the passes in flight beside its own, none holding more of the long prompt than the chunk search gives it beside an unmet objective, never the ubatch or the cut it reads alone.
    require(most_passes <= slots - 1, "a reply saw " + std::to_string(most_passes) + " other passes retire between two steps beside a quick newcomer" + where + ", against the passes in flight beside its own");
    require(most_rows <= at_bound, "a pass between two steps of a reply held " + std::to_string(most_rows) + " rows of the long prompt beside a quick newcomer" + where + ", against " + std::to_string(at_bound) + ", a step or twice the newcomer's largest slice in steps");
}

// The cold rule (docs/SERVER.md, The service rule): a reply and a long prompt arriving together on a fresh server, ubatch 256, on one CPU and on layer splits of two and three slow devices at P = S + 1.
// Once the reply decodes, the prompt's slices start small, one step while the replies' pass has no price; on one pass in flight the replies' pass goes alone first, so it is measured.
void cold_start(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    constexpr int kWide = 256;
    Submitters seen;
    const Req prompt{prompt_of(62, 1800, vocab), 4};
    struct Case { size_t stages; bool slow_reply; };
    for (const Case c : {Case{1, false}, Case{2, false}, Case{3, false}, Case{1, true}}) {
        const size_t stages = c.stages;
        const size_t passes = stages == 1 ? 1 : stages + 1;
        // The slow reply is short, so its passes end well within kPromptWaitMs of wall time even on a loaded host.
        const Req reply{prompt_of(61, 4, vocab), c.slow_reply ? 12 : 40};
        const std::string where = "a reply and a prompt on a fresh server on " + std::to_string(stages) + " stage" + (stages == 1 ? "" : "s") + (c.slow_reply ? " with a slow reply" : "");
        const Make split = on(weights, [&seen, stages] {
            std::vector<backend::BackendPtr> v;
            for (size_t i = 0; i < stages; ++i) v.push_back(std::make_shared<Slow>(&seen, 2));
            return v;
        });
        auto model = split(pool, kWide);
        server::Scheduler sched(*model, tok, kSeqs, 64, passes);
        // The slow reply's pass is longer than the step gap's 500 ms cap, and the prompt still reads beside it (service_layout).
        const double decode_ms = c.slow_reply ? 600.0 : 5.0;
        // Fixed prices, since a measured one follows host load: a pass costs its decode rows' price and 2 ms for prompt rows, so a slice riding the replies' pass is priced too.
        sched.stage_ms = [decode_ms](size_t, const server::PassWork& w) { return (w.decode_rows ? decode_ms : 0.0) + (w.chunks.empty() ? 0.0 : 2.0); };
        std::vector<server::Scheduler::Retired> retired;
        sched.on_retire = [&](const server::Scheduler::Retired& t) { retired.push_back(t); };
        auto a = sched.submit(reply.prompt, params_of(reply));
        auto b = sched.submit(prompt.prompt, params_of(prompt));
        Running runner(sched);
        try {
            drain(*a);
            drain(*b);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        // The pass that gave the reply its first token, then the first slice of the prompt formed after it: a pass retiring more than P passes later was formed after it.
        size_t first = retired.size(), last_reply = 0;
        for (size_t i = 0; i < retired.size(); ++i) {
            for (size_t e = 0; e < retired[i].requests.size(); ++e) {
                if (retired[i].requests[e] != a.get()) continue;
                last_reply = i;
                if (retired[i].from[e] + retired[i].rows[e] == reply.prompt.size()) first = i;
            }
        }
        require(first < retired.size(), where + ": the reply's prompt never retired");
        size_t next = 0, selected = retired.size();
        bool alone = true;
        for (size_t i = first + 1; i < retired.size() && !next; ++i)
            for (size_t e = 0; e < retired[i].requests.size(); ++e) {
                if (retired[i].requests[e] != b.get() || retired[i].from[e] + retired[i].rows[e] == prompt.prompt.size()) continue;
                if (i == first + 1) alone = false;
                if (i > first + passes) {
                    next = retired[i].rows[e];
                    selected = i;
                }
            }
        require(selected <= last_reply, where + ": no prompt slice overlapped the decoding reply");
        require(next > 0 && next <= 2 * server::kPieceStep, where + ": the first overlapping prompt slice took " + std::to_string(next) + " rows");
        require(stages > 1 || alone, where + ": on one pass in flight the reply's first decode pass carried the prompt's rows before it was priced");
        ++checks;
    }
}

// A split's stage whose passes last what they are priced at while `on`, {a replies' pass, 16 rows} over its `layers`, so how many replies' passes meet a chunk is the plan's doing and not the machine's (docs/TESTS.md).
// The processor holds its thread for a submission's time, and a card retires it that much after the one before.
struct Lasting : NoCpu {
    using When = std::chrono::steady_clock::time_point;
    const bool card;
    const std::pair<double, double> price;
    const size_t layers, embd;
    std::atomic<bool> on{false};
    std::mutex m;
    double due = 0;                        // under m, the time of the layers computed since the last submission
    When free{};                           // under m, when a card has done all it was given
    std::map<backend::Ticket, When> ends;  // under m, a card's submissions
    Lasting(Submitters* s, bool card, std::pair<double, double> price, size_t layers, size_t embd) : NoCpu(s), card(card), price(price), layers(layers), embd(embd) {}
    bool is_cpu() const override { return !card || NoCpu::is_cpu(); }
    // A layer norms its rows twice at the model's width, a replies' pass a row each and a chunk at least a piece's.
    void rms_norm_rows(backend::Slice dst, backend::CSlice src, backend::CSlice w, size_t rows, size_t n, size_t stride, float eps, backend::RowRuns runs = {}) override {
        if (on && n == embd) {
            std::lock_guard<std::mutex> lk(m);
            due += (rows >= server::kPieceStep ? price.second * (double)rows / (double)server::kPieceStep : price.first) / (2.0 * (double)layers);
        }
        NoCpu::rms_norm_rows(dst, src, w, rows, n, stride, eps, runs);
    }
    backend::Ticket submit() override {
        const backend::Ticket t = NoCpu::submit();
        std::chrono::duration<double, std::milli> lasts{0};
        {
            std::lock_guard<std::mutex> lk(m);
            lasts = decltype(lasts)(std::exchange(due, 0.0));
            if (card && lasts.count() > 0) ends[t] = free = std::max(free, std::chrono::steady_clock::now()) + std::chrono::duration_cast<When::duration>(lasts);
        }
        if (!card && lasts.count() > 0) std::this_thread::sleep_for(lasts);
        return t;
    }
    When end_of(backend::Ticket t) {
        std::lock_guard<std::mutex> lk(m);
        const auto after = ends.upper_bound(t);
        return after == ends.begin() ? When{} : std::prev(after)->second;
    }
    bool done(backend::Ticket t) noexcept override { return std::chrono::steady_clock::now() >= end_of(t) && NoCpu::done(t); }
    void wait(backend::Ticket t) noexcept override {
        std::this_thread::sleep_until(end_of(t));
        NoCpu::wait(t);
    }
};

// Replies beside a question on a layer split of two cards, up to and past the question's last chunk (docs/TESTS.md).
// The order of passes alone is judged: from the last chunk's forming on the replies have a pass in flight, and one is formed anew beside the last two chunks.
void last_chunk(const gguf::GGUFModel& weights, const Shape& shape, size_t replies) {
    const bpe::Tokenizer tok(weights);
    const uint32_t vocab = (uint32_t)shape.vocab;
    const size_t pool = 64 * kBlock, stages = 2;
    const std::pair<double, double> price{10, 100};
    Submitters seen;
    std::vector<std::shared_ptr<Lasting>> cards;
    const Make split = on(weights, [&] {
        cards.clear();
        for (size_t s = 0; s < stages; ++s) cards.push_back(std::make_shared<Lasting>(&seen, true, price, (size_t)shape.layers / stages, (size_t)shape.embd));
        return std::vector<backend::BackendPtr>(cards.begin(), cards.end());
    });
    std::vector<Req> asked;
    for (size_t i = 0; i < replies; ++i) asked.push_back({prompt_of(40 + (uint32_t)i, server::kPieceStep, vocab), 250});
    const Req question{prompt_of(50, 20 * server::kPieceStep, vocab), 4};
    const std::vector<Reply> own = alone(split, tok, pool, asked), own_question = alone(split, tok, pool, {question});
    const std::string where = std::to_string(replies) + " replies beside a question's last chunks over two cards";
    // On a loaded machine a chunk may end before the replies' pass ahead of it does, which leaves nothing to see; the case then runs again.
    bool beside = false;
    for (size_t attempt = 0; attempt < 3 && !beside; ++attempt) {
        auto model = split(pool, 256);
        server::Scheduler sched(*model, tok, kSeqs, 64, stages + 1);
        sched.stage_ms = [price](size_t, const server::PassWork& w) {
            size_t rows = 0;
            for (const auto& c : w.chunks) rows += c.rows;
            return (w.decode_rows ? price.first : 0.0) + price.second * (double)rows / (double)server::kPieceStep;
        };
        std::shared_ptr<server::Request> late;
        std::atomic<bool> sent{false};
        std::map<const server::Request*, size_t> steps;
        size_t retired = 0, read = 0;
        // Each round's passes in flight once the question is sent.
        std::vector<std::vector<server::Flight>> rounds;
        sched.on_flights = [&](const std::vector<server::Flight>& flights) {
            if (sent.load()) rounds.push_back(flights);
        };
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            for (size_t e = 0; e < t.requests.size(); ++e) {
                if (late && t.requests[e] == late.get()) read += t.from[e] < question.prompt.size() ? t.rows[e] : 0;
                else ++steps[t.requests[e]];
            }
            await_prices(sched, ++retired);
            if (read >= question.prompt.size())
                for (const auto& c : cards) c->on = false;
            const bool warm = steps.size() == replies && std::all_of(steps.begin(), steps.end(), [](const auto& s) { return s.second >= 4; });
            if (warm && !sent.load()) {
                for (const auto& c : cards) c->on = true;
                late = sched.submit(question.prompt, params_of(question));
                sent.store(true);
            }
        };
        std::vector<std::shared_ptr<server::Request>> running;
        for (const Req& r : asked) running.push_back(sched.submit(r.prompt, params_of(r)));
        Running runner(sched);
        std::vector<Reply> got;
        Reply got_late;
        try {
            for (const auto& r : running) got.push_back(drain(*r));
            while (!sent.load()) std::this_thread::yield();
            got_late = drain(*late);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        for (size_t i = 0; i < replies; ++i) same(own[i], got[i], where + ", reply " + std::to_string(i));
        same(own_question[0], got_late, where + ", the question");
        // The question's chunks are the passes without replies, the last one formed the newest of them.
        uint64_t last = 0, before = 0;
        for (const auto& flights : rounds)
            for (const server::Flight& f : flights)
                if (f.live && !f.replies && f.formed > last) before = std::exchange(last, f.formed);
        const auto live = [](const std::vector<server::Flight>& flights, uint64_t pass) { return std::any_of(flights.begin(), flights.end(), [&](const server::Flight& f) { return f.live && f.formed == pass; }); };
        // Past the last chunk's forming a round keeps a pass more than the chunks in flight (`passes_in_flight`), so a replies' pass that retires has the next formed in its round.
        size_t both = 0, without = 0, behind = 0, since = rounds.size();
        uint64_t newest = last;
        for (size_t i = 0; i < rounds.size(); ++i) {
            const auto& flights = rounds[i];
            if (!live(flights, last)) continue;
            both += live(flights, before);
            without += std::none_of(flights.begin(), flights.end(), [](const server::Flight& f) { return f.live && f.replies; });
            for (const server::Flight& f : flights) {
                if (!f.live || !f.replies || f.formed <= newest) continue;
                newest = f.formed;
                ++behind;
                // One formed in the last chunk's own round had its place from the overlap before it.
                beside |= since < i && live(flights, before);
            }
            since = std::min(since, i);
        }
        std::cout << "  " << where << ": " << behind << " of their passes formed while the last chunk was in flight, " << (beside ? "one at least" : "none") << " beside both chunks, and none was in flight in " << without << " rounds\n";
        require(both > 0, where + ": the last two chunks were never in flight together");
        require(without == 0, where + ": the replies had no pass in flight in " + std::to_string(without) + " rounds with the last chunk in flight");
    }
    require(beside, where + ": the replies had no pass until the chunk before the last had left the last stage");
    ++checks;
}

// The first stage's thread ends a chunk in the round that retires the reply's pass, after the round collected the ends: that round forms the next pass and leaves it to no later one (docs/TESTS.md).
// The round waits for the thread at its chunk's last norm, and the thread there for the pass to retire, so the meeting is made and not waited for; on two tensor groups of two, as one group alone runs one pass at a time.
void chunk_ends_in_round(const gguf::GGUFModel& weights, const Shape& shape) {
    struct First : Lasting {
        using Lasting::Lasting;
        std::mutex gate;
        std::condition_variable turn;
        size_t norms = 0;                  // under gate, of chunks, whose stages are recorded one after another
        bool asked = false, held = false;  // under gate, whether the thread is to stop at its chunk's last norm, and whether it stands there
        bool sends = false, late = false;  // under gate, whether it has the submission of the chunk's last products still to make, and whether a wait ran into its limit
        // Waits for `done` up to a limit that only a fault of the test or a thread that stands still reaches.
        void meet(std::unique_lock<std::mutex>& lk, const std::function<bool()>& done) { late |= !turn.wait_for(lk, std::chrono::seconds(20), done); }
        void rms_norm_rows(backend::Slice dst, backend::CSlice src, backend::CSlice w, size_t rows, size_t n, size_t stride, float eps, backend::RowRuns runs = {}) override {
            Lasting::rms_norm_rows(dst, src, w, rows, n, stride, eps, runs);
            if (n != embd || rows < server::kPieceStep) return;
            std::unique_lock<std::mutex> lk(gate);
            if (++norms % (2 * layers) || !asked) return;
            held = true;
            turn.notify_all();
            meet(lk, [&] { return !held; });
            asked = held = false;
        }
        backend::Ticket submit() override {
            const backend::Ticket t = Lasting::submit();
            std::lock_guard<std::mutex> lk(gate);
            if (std::exchange(sends, false)) turn.notify_all();
            return t;
        }
        // Waits until the thread stands at the last norm of the chunk it records; nothing where it records none or is past that norm.
        void stop_at_end() {
            std::unique_lock<std::mutex> lk(gate);
            if (!(norms % (2 * layers))) return;
            asked = true;
            meet(lk, [&] { return held; });
        }
        // Lets the thread go on and waits until it has submitted its chunk's last products; whether it stood there.
        bool let_end() {
            std::unique_lock<std::mutex> lk(gate);
            asked = false;
            if (!held) return false;
            held = false, sends = true;
            turn.notify_all();
            meet(lk, [&] { return !sends; });
            return true;
        }
        bool in_time() {
            std::lock_guard<std::mutex> lk(gate);
            return !late;
        }
    };
    const bpe::Tokenizer tok(weights);
    const uint32_t vocab = (uint32_t)shape.vocab;
    const size_t pool = 64 * kBlock, stages = 2, width = 2;
    const std::pair<double, double> price{10, 100};
    Submitters seen;
    std::shared_ptr<First> first;
    std::vector<std::shared_ptr<Lasting>> cards;
    const Make split = on(weights, [&] {
        const size_t layers = (size_t)shape.layers / stages;
        first = std::make_shared<First>(&seen, true, price, layers, (size_t)shape.embd);
        cards.assign(1, first);
        while (cards.size() < stages * width) cards.push_back(std::make_shared<Lasting>(&seen, true, price, layers, (size_t)shape.embd));
        return std::vector<backend::BackendPtr>(cards.begin(), cards.end());
    }, 8, 0, 0, 0, false, width);
    const Req reply{prompt_of(40, server::kPieceStep, vocab), 250}, question{prompt_of(50, 40 * server::kPieceStep, vocab), 4};
    const std::vector<Reply> own = alone(split, tok, pool, {reply}), own_question = alone(split, tok, pool, {question});
    const size_t drawn = ids_of(own[0]).size();
    const std::string where = "a chunk's end on " + std::to_string(stages) + " groups of " + std::to_string(width);
    auto model = split(pool, 256);
    server::Scheduler sched(*model, tok, kSeqs, 64, stages + 1);
    sched.stage_ms = [price](size_t, const server::PassWork& w) {
        size_t rows = 0;
        for (const auto& c : w.chunks) rows += c.rows;
        return (w.decode_rows ? price.first : 0.0) + price.second * (double)rows / (double)server::kPieceStep;
    };
    const auto running = sched.submit(reply.prompt, params_of(reply));
    std::shared_ptr<server::Request> late;
    std::atomic<bool> sent{false};
    size_t retired = 0, steps = 0, met = 0, unformed = 0;
    uint64_t newest = 0;
    bool ended = false;   // whether a chunk's recording ended in the round before
    // A round begins with the ends collected, so a chunk stopped from here on ends behind that.
    sched.on_flights = [&](const std::vector<server::Flight>& flights) {
        uint64_t top = newest;
        for (const server::Flight& f : flights)
            if (f.live) top = std::max<uint64_t>(top, f.formed);
        met += ended, unformed += ended && top == newest;
        ended = false, newest = top;
        for (const size_t k : server::round_steps(flights, stages).retire)
            if (sent.load() && flights[k].replies) first->stop_at_end();
    };
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        const bool stood = first->let_end();
        for (size_t e = 0; e < t.requests.size(); ++e) {
            if (t.requests[e] != running.get() || t.rows[e] != 1) continue;
            ++steps;
            // Behind the reply's last pass there may be none left to form.
            ended = stood && t.from[e] + 2 < reply.prompt.size() + drawn;
        }
        // Behind that submission the thread has only the end to note; where it takes longer the next pass cuts in, and the round shows nothing.
        if (ended) std::this_thread::sleep_for(std::chrono::milliseconds(60));
        await_prices(sched, ++retired);
        if (steps < 4 || sent.load()) return;
        for (const auto& c : cards) c->on = true;
        late = sched.submit(question.prompt, params_of(question));
        sent.store(true);
    };
    Running runner(sched);
    Reply got, got_late;
    try {
        got = drain(*running);
        while (!sent.load()) std::this_thread::yield();
        got_late = drain(*late);
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    std::cout << "  " << where << ": a chunk's last work went out in " << met << " rounds that retired the reply's pass, " << unformed << " of them formed no pass" << std::endl;
    same(own[0], got, where + ", the reply");
    same(own_question[0], got_late, where + ", the question");
    require(first->in_time(), where + ": a wait between the round and the first stage's thread ran into its 20 s");
    require(met > 0, where + ": no chunk's recording ended in a round that retired the reply's pass");
    require(!unformed, where + ": " + std::to_string(unformed) + " of " + std::to_string(met) + " rounds in which the first stage's thread ended a chunk left the next pass to the round after");
    ++checks;
}

// Short questions one after another beside two replies on two stages, three passes in flight, no slice of which fits the replies' gap, so each rides their pass whole once its price is known (docs/SERVER.md, The service rule).
// From the third on their rides take 1200 ms more until one is refused; the spell over, a question must ride whole again while the same replies still write (issue 4935).
void slow_rides(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock, rows = 85, horizon = server::kPriceHorizon;
    Submitters seen;
    const Make split = on(weights, [&seen] { return std::vector<backend::BackendPtr>{std::make_shared<Slow>(&seen, 1), std::make_shared<Slow>(&seen, 1)}; });
    const std::vector<Req> replies{{prompt_of(61, 4, vocab), 900}, {prompt_of(62, 4, vocab), 900}};
    auto model = split(pool, 256);
    server::Scheduler sched(*model, tok, kSeqs, 64, 3);
    std::atomic<bool> slow{false};
    sched.stage_ms = [&slow](size_t, const server::PassWork& w) {
        const size_t n = w.chunk_rows();
        return (w.decode_rows ? 40.0 : 0.0) + (n ? 150 + 0.5 * (double)n : 0.0) + (n && w.decode_rows && slow.load() ? 1200.0 : 0.0);
    };
    std::vector<std::shared_ptr<server::Request>> asked;
    // `quiet` counts the passes since a question was read, and `since` the replies' own passes since the spell ended.
    size_t retired = 0, quiet = 0, whole = 0, refused = 0, since = 0, parts = 0;
    bool reading = false, ridden = false, over = false, again = false;
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        await_prices(sched, ++retired);
        size_t replied = 0, read = 0, from = 0;
        for (size_t e = 0; e < t.requests.size(); ++e) {
            if (t.requests[e]->prompt_tokens() == 4) replied += t.from[e] >= 4;
            else if (reading && t.requests[e] == asked.back().get() && t.from[e] < rows) read = t.rows[e], from = t.from[e];
        }
        since += over && !again && replied && !read;
        if (read) {
            ++parts;
            ridden = replied && read == rows;
            if (from + read == rows) {
                reading = false;
                quiet = 0;
                if (ridden) ++whole;
                else if (slow.load()) ++refused;
                if (over && ridden) again = true;
                if (refused && !over) over = true, slow = false;
                else if (whole == 2 && !over) slow = true;
            }
        }
        if (reading || again || ++quiet < 12 || since > 4 * horizon || !replied) return;
        reading = true;
        const uint32_t i = (uint32_t)asked.size();
        Req q{prompt_of(i % vocab, rows, vocab), 1};
        q.prompt[1] = (q.prompt[1] + 1 + i / vocab) % vocab;   // so no question reads another's rows, nor a reply's
        asked.push_back(sched.submit(q.prompt, params_of(q)));
    };
    std::vector<std::shared_ptr<server::Request>> handles;
    for (const Req& r : replies) handles.push_back(sched.submit(r.prompt, params_of(r)));
    Running runner(sched);
    try {
        for (auto& h : handles) drain(*h);
        for (auto& h : asked) drain(*h);
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    std::cout << "  slow rides: " << asked.size() << " questions in " << parts << " passes, " << whole << " rode whole, " << (again ? "again after " : "not again in ") << since << " replies' passes" << std::endl;
    require(over, "slow rides: no question was refused its ride by slow passes, " + std::to_string(whole) + " rode whole");
    require(again, "slow rides: no question rode whole again in " + std::to_string(since) + " replies' passes behind a slow spell");
    require(since <= 2 * horizon, "slow rides: a question rode whole again only after " + std::to_string(since) + " replies' passes");
    ++checks;
}

// A prompt longer than a pass can not ride whole, so the price that refuses it leaves the old rides of its class and band to the shorter prompts that ride by them, where a slice read alone passes the cap (docs/SERVER.md, The price table).
// On two stages a short question behind it must still ride whole, and there and on one pass in flight, whose layout prices by the rides, each size that rode before it must still have its price.
void long_prompt_keeps_rides(const gguf::GGUFModel& weights, uint32_t vocab, size_t stages, size_t passes) {
    const bpe::Tokenizer tok(weights);
    const size_t horizon = server::kPriceHorizon;
    Submitters seen;
    const Make split = on(weights, [&seen, stages] {
        std::vector<backend::BackendPtr> b;
        for (size_t s = 0; s < stages; ++s) b.push_back(std::make_shared<Slow>(&seen, 1));
        return b;
    });
    const std::vector<Req> replies{{prompt_of(61, 4, vocab), 1500}, {prompt_of(62, 4, vocab), 1500}};
    auto model = split(64 * kBlock, 256);
    server::Scheduler sched(*model, tok, kSeqs, 64, passes);
    std::atomic<bool> dear{passes == 1};
    sched.stage_ms = [&dear](size_t, const server::PassWork& w) {
        const size_t n = w.chunk_rows();
        return (w.decode_rows ? 40.0 : 0.0) + (n ? (w.decode_rows ? 20.0 : dear.load() ? 600.0 : 150.0) + 0.6 * (double)n : 0.0);
    };
    // The prompts in turn, each with its rows, the replies' passes that go before it, and its slices by rows, those read alone negative.
    struct Ask {
        size_t rows, after;
        std::vector<int> slices;
    };
    std::vector<Ask> asks;
    if (passes > 1) {
        asks.assign(8, {85, 12, {}});
        asks.push_back({900, horizon + 20, {}});
        asks.push_back({85, 12, {}});
    } else {
        asks = {{900, 12, {}}, {900, horizon + 20, {}}};
    }
    const size_t longest = asks.size() - (passes > 1 ? 2 : 1);   // the long prompt's place
    // The sizes that have a ride's price at the first stage.
    const auto priced = [&sched] {
        const server::Scheduler::Stats now = sched.stats();
        std::set<std::tuple<size_t, size_t, size_t>> sizes;
        for (const auto& [size, cell] : now.service.stages[0].prices.rides) sizes.insert(size);
        return sizes;
    };
    std::set<std::tuple<size_t, size_t, size_t>> rode, left;
    std::vector<std::shared_ptr<server::Request>> asked;
    size_t retired = 0, quiet = 0;
    bool reading = false;
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        await_prices(sched, ++retired);
        size_t replied = 0, read = 0, from = 0;
        for (size_t e = 0; e < t.requests.size(); ++e) {
            if (t.requests[e]->prompt_tokens() == 4) replied += t.from[e] >= 4;
            else if (reading && t.requests[e] == asked.back().get() && t.from[e] < asks[asked.size() - 1].rows) read = t.rows[e], from = t.from[e];
        }
        if (read) {
            Ask& a = asks[asked.size() - 1];
            a.slices.push_back(replied ? (int)read : -(int)read);
            if (from + read == a.rows) {
                reading = false;
                quiet = 0;
                dear = dear || asked.size() == 8;
                if (asked.size() == longest + 1) left = priced();
            }
            return;
        }
        quiet += replied && !reading;
        if (reading || !replied || asked.size() == asks.size() || quiet < asks[asked.size()].after) return;
        reading = true;
        const uint32_t i = (uint32_t)asked.size();
        if (i == longest) rode = priced();
        Req q{prompt_of(i, asks[i].rows, vocab), 1};
        q.prompt[1] = (q.prompt[1] + 1) % vocab;   // so no question reads another's rows, nor a reply's
        asked.push_back(sched.submit(q.prompt, params_of(q)));
    };
    std::vector<std::shared_ptr<server::Request>> handles;
    for (const Req& r : replies) handles.push_back(sched.submit(r.prompt, params_of(r)));
    Running runner(sched);
    try {
        for (auto& h : handles) drain(*h);
        for (auto& h : asked) drain(*h);
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    const auto text = [](const Ask& a) {
        std::string s;
        for (const int n : a.slices) s += " " + std::to_string(n);
        return s;
    };
    const Ask& before = asks[longest - 1];
    const std::string where = "long prompt on " + std::to_string(passes) + " passes in flight: ";
    std::cout << "  " << where << "before it" << text(before) << ", its slices" << text(asks[longest]) << (passes > 1 ? ", behind it" + text(asks.back()) : std::string()) << std::endl;
    require(asked.size() == asks.size() && !reading, where + "only " + std::to_string(asked.size()) + " prompts came beside the replies");
    if (passes > 1) {
        require(before.slices == std::vector<int>{85}, where + "no question rode whole before it:" + text(before));
        require(asks.back().slices == std::vector<int>{85}, where + "the question behind it did not ride whole:" + text(asks.back()));
    }
    const size_t kept = (size_t)std::count_if(rode.begin(), rode.end(), [&](const auto& size) { return left.count(size) > 0; });
    require(rode.size() >= 2 && kept == rode.size(), where + "of " + std::to_string(rode.size()) + " sizes that rode before it " + std::to_string(kept) + " kept their price");
    ++checks;
}

// A layer split of a card and the processor, whose stage takes a chunk whole (docs/SERVER.md, The service rule): one reply beside a question no slice of which fits its gap, at the prices of `card` and `host`, {a replies' pass, 16 rows}.
// The reply's steps keep the gap on average, the longer of the objective's and twice its lap, by passes alone after each chunk, and the question is read to its end beside it.
void processor_stage(const gguf::GGUFModel& weights, uint32_t vocab, std::pair<double, double> card, std::pair<double, double> host) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    Submitters seen;
    const Make split = on(weights, [&seen] { return std::vector<backend::BackendPtr>{std::make_shared<NoCpu>(&seen), cpus(1)[0]}; });
    // The reply's prompt fills the 16-row cell the question's chunks are priced by, so its time is theirs.
    const Req reply{prompt_of(43, server::kPieceStep, vocab), 250}, question{prompt_of(44, 300, vocab), 4};
    const std::vector<Reply> own = alone(split, tok, pool, {reply}), own_question = alone(split, tok, pool, {question});
    const double lap = card.first + host.first, gap = std::max(1000 / server::kReplyTokensPerSecond, server::share_gap(lap));
    const std::string where = "a question beside a reply of " + std::to_string((int)lap) + " ms a step over a card and the processor";
    auto model = split(pool, 256);
    server::Scheduler sched(*model, tok, kSeqs, 64, 3);
    sched.stage_ms = [card, host](size_t s, const server::PassWork& w) {
        const auto& at = s ? host : card;
        size_t rows = 0;
        for (const auto& c : w.chunks) rows += c.rows;
        return (w.decode_rows ? at.first : 0.0) + at.second * (double)rows / (double)server::kPieceStep;
    };
    std::shared_ptr<server::Request> late;
    std::atomic<bool> sent{false};
    // Each retired pass: whether the reply stepped in it, and the question's rows it read.
    std::vector<std::pair<bool, size_t>> passes;
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        bool stepped = false;
        size_t rows = 0;
        for (size_t e = 0; e < t.requests.size(); ++e) {
            if (late && t.requests[e] == late.get()) rows += t.from[e] < question.prompt.size() ? t.rows[e] : 0;
            else stepped = true;
        }
        passes.push_back({stepped, rows});
        await_prices(sched, passes.size());
        if (passes.size() == 6 && !sent.load()) {
            late = sched.submit(question.prompt, params_of(question));
            sent.store(true);
        }
    };
    auto first_one = sched.submit(reply.prompt, params_of(reply));
    Running runner(sched);
    Reply got, got_late;
    try {
        got = drain(*first_one);
        while (!sent.load()) std::this_thread::yield();
        got_late = drain(*late);
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    same(own[0], got, where + ", the reply");
    same(own_question[0], got_late, where + ", the question");
    // From the fifth chunk, since those formed before the first is measured have no price, to the last, whose own time is after it.
    size_t chunks = 0, first = passes.size(), last = 0, last_step = 0, steps = 0;
    for (size_t i = 0; i < passes.size(); ++i) {
        if (passes[i].second && ++chunks == 5) first = i;
        if (passes[i].second) last = i;
        if (passes[i].first) last_step = i;
    }
    require(first < last && last < last_step, where + ": the question was not read while the reply decoded");
    // The 16 rows priced before the question came cost more than the step gap's cap, so no more of them can fit it, and none ride the reply's pass to learn a price (quick_prompt).
    const auto rode = std::count_if(passes.begin(), passes.end(), [](const std::pair<bool, size_t>& p) { return p.first && p.second; });
    require(host.second <= server::kMaxStepGapMs || !rode, where + ": " + std::to_string(rode) + " passes of the reply carried rows of a question whose first 16 already cost " + std::to_string(host.second) + " ms");
    double chunks_ms = 0;
    for (size_t i = first; i < last; ++i) {
        steps += passes[i].first;
        chunks_ms += host.second * (double)passes[i].second / (double)server::kPieceStep;
    }
    const double step = steps ? lap + chunks_ms / (double)steps : 1e9;
    std::cout << "  " << where << ": " << step << " ms a step beside it, within " << gap << "\n";
    require(step <= 1.15 * gap, where + ": the reply took " + std::to_string(step) + " ms a step, against a gap of " + std::to_string(gap));
    require(step >= 0.75 * gap, where + ": the question was left unread, at " + std::to_string(step) + " ms a step of the reply against a gap of " + std::to_string(gap));
    ++checks;
}

// The reply share on one pass in flight (docs/SERVER.md, The service rule): beside a long prompt three replies get about half the priced time, the prompt finishes and every reply matches its run alone.
// It holds at any `reply_ms` a replies' pass, over the objective's gap and over the step gap's cap too, so the prompt reads to its first token before any reply ends.
void reply_share(const gguf::GGUFModel& weights, uint32_t vocab, double reply_ms) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    constexpr int kWide = 256;
    const Make one = on(weights, [] { return cpus(1); });
    const std::vector<Req> replies{{prompt_of(55, 4, vocab), 400}, {prompt_of(56, 4, vocab), 400}, {prompt_of(57, 4, vocab), 400}};
    const Req late{prompt_of(58, 1500, vocab), 4};
    const std::vector<Reply> own = alone(one, tok, pool, replies), own_late = alone(one, tok, pool, {late});
    const bool slow = reply_ms > server::kReplyShare * 1000 / server::kReplyTokensPerSecond;
    const std::string where = std::string("three replies beside a long prompt on one pass in flight") + (slow ? ", their pass over the objective's gap" : "");
    auto model = one(pool, kWide);
    server::Scheduler sched(*model, tok, kSeqs, 64, 1);
    // At 0.47 ms a row a full 256-row chunk is shorter than a slow replies' pass and no replies-only pass could follow, so the slow case prices rows at 1.4 ms and the step gap's cap ends each chunk.
    // A replies' pass past half the cap leaves its chunk as long as itself, so it has its half without going alone.
    const bool even = reply_ms > server::kMaxStepGapMs / 2;
    const double row_ms = even ? 4 : slow ? 1.4 : 0.47;
    const auto chunk_ms = [row_ms](size_t rows) { return 23 + row_ms * (double)rows; };
    sched.stage_ms = [&chunk_ms, reply_ms](size_t, const server::PassWork& w) {
        size_t rows = 0;
        for (const auto& c : w.chunks) rows += c.rows;
        return (w.decode_rows ? reply_ms : 0.0) + (rows ? chunk_ms(rows) : 0.0);
    };
    std::shared_ptr<server::Request> prompt;
    std::atomic<bool> sent{false};
    // Each retired pass: the replies that rode it and the prompt rows it read; the prompt is submitted once every reply decodes.
    std::vector<std::pair<size_t, size_t>> passes;
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        size_t replying = 0, rows = 0;
        for (size_t e = 0; e < t.requests.size(); ++e) {
            if (prompt && t.requests[e] == prompt.get()) rows += t.from[e] < prompt->prompt_tokens() ? std::min(t.rows[e], prompt->prompt_tokens() - t.from[e]) : 0;
            else ++replying;
        }
        passes.push_back({replying, rows});
        await_prices(sched, passes.size());
        if (passes.size() == 4 && !sent.load()) {
            prompt = sched.submit(late.prompt, params_of(late));
            sent.store(true);
        }
    };
    std::vector<std::shared_ptr<server::Request>> handles;
    for (const Req& r : replies) handles.push_back(sched.submit(r.prompt, params_of(r)));
    Running runner(sched);
    std::vector<Reply> got;
    Reply got_late;
    try {
        for (auto& h : handles) got.push_back(drain(*h));
        while (!sent.load()) std::this_thread::yield();
        got_late = drain(*prompt);
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    for (size_t i = 0; i < replies.size(); ++i) same(own[i], got[i], where + ", reply " + std::to_string(i));
    same(own_late[0], got_late, where + ", the prompt");
    size_t first = passes.size(), last = 0, last_reply = 0, read = 0, lone = 0;
    for (size_t i = 0; i < passes.size(); ++i) {
        if (passes[i].second) first = std::min(first, i), last = i;
        if (passes[i].first) last_reply = i;
    }
    require(first < passes.size() && last_reply > last, where + ": the replies did not decode through the prompt's reading");
    double replies_ms = 0, prompt_ms = 0;
    for (size_t i = first; i <= last; ++i) {
        replies_ms += passes[i].first ? reply_ms : 0.0;
        prompt_ms += passes[i].second ? chunk_ms(passes[i].second) : 0.0;
        read += passes[i].second;
        lone += passes[i].first && !passes[i].second;
    }
    const double got_share = replies_ms / (replies_ms + prompt_ms);
    std::cout << "  reply share at " << reply_ms << " ms a replies' pass: " << got_share << " of the priced time, " << lone << " replies-only passes of " << (last - first + 1) << "\n";
    require(read == late.prompt.size(), where + ": the prompt read " + std::to_string(read) + " rows");
    if (even) {
        // Every chunk rides a replies' pass, so the share is the rule's where the chunk is the layout's slice, the largest piece step no longer than the replies' pass, and higher where one is shorter: before its price is known, and the prompt's last.
        size_t most = 0, from = last;
        for (size_t i = first; i <= last; ++i) most = std::max(most, passes[i].second);
        for (size_t i = last; i > first && passes[i - 1].second == most; --i) from = i - 1;
        require(!lone && chunk_ms(most) <= reply_ms && chunk_ms(most + server::kPieceStep) > reply_ms, where + ": the largest chunk took " + std::to_string(most) + " rows");
        require(from < last && passes[last].second <= most, where + ": the prompt did not read the layout's slice up to its end");
        for (size_t i = first; i < from; ++i) require(passes[i].second < passes[i + 1].second, where + ": a chunk was cut again once its price was known");
    } else {
        require(lone > 0 && got_share >= 0.4 && got_share <= (slow ? 0.55 : 0.6), where + ": the replies had " + std::to_string(got_share) + " of the priced time");
    }
    // Every reply rode every pass up to the prompt's last row, so the prompt's first token came before any reply ended.
    for (size_t i = first; i <= last; ++i)
        require(passes[i].first == replies.size(), where + ": a pass while the prompt read carried " + std::to_string(passes[i].first) + " replies");
    ++checks;
}

// The reply share once chosen holds for a question (server::ShareHold): one reply at 100 ms a pass beside a question the objective would keep more than a second longer, whose passes fall to 80 ms once a pass under the share formed.
// At 80 ms the objective would cost the question less than the second, yet none of its later passes keeps it, as the health counts them, and a short question after it is read within the objective again.
void share_held(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const Make one = on(weights, [] { return cpus(1); });
    const Req reply{prompt_of(41, 4, vocab), 400};
    // Submitted on the scheduler's thread, each as the one before it ended: the first measures the slices, the second is judged and the short one follows it.
    const std::vector<Req> ask{{prompt_of(42, 1200, vocab), 4}, {prompt_of(43, 1200, vocab), 4}, {prompt_of(44, 40, vocab), 4}};
    auto model = one(64 * kBlock, 64);
    server::Scheduler sched(*model, tok, kSeqs, 64, 1);
    std::vector<std::shared_ptr<server::Request>> asked;
    size_t passes = 0, unmet = 0, met_after = 0, met_brief = 0;
    server::ServiceRecord::Objective before{};
    sched.stage_ms = [&](size_t, const server::PassWork& w) {
        size_t rows = 0;
        for (const auto& c : w.chunks) rows += c.rows;
        return (w.decode_rows ? unmet && asked.size() == 2 ? 80.0 : 100.0 : 0.0) + 0.6 * (double)rows;
    };
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        await_prices(sched, ++passes);
        const server::ServiceRecord::Objective now = sched.stats().service.objective;
        const bool reading = !asked.empty() && std::any_of(t.requests.begin(), t.requests.end(), [&](const server::Request* r) { return r == asked.back().get(); });
        if (asked.size() == 2) {
            met_after += unmet ? now.met - before.met : 0;
            unmet += now.unmet - before.unmet;
        }
        if (reading && asked.size() == 3) met_brief += now.met - before.met;
        before = now;
        if (passes >= 4 && asked.size() < ask.size() && (asked.empty() || !asked.back()->finish().empty())) {
            const Req& q = ask[asked.size()];
            asked.push_back(sched.submit(q.prompt, params_of(q)));
        }
    };
    auto handle = sched.submit(reply.prompt, params_of(reply));
    Running runner(sched);
    try {
        drain(*handle);
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    std::cout << "  a question beside a reply at 100 ms a pass, then 80: " << unmet << " passes under the share, " << met_after << " under the objective after the first, " << met_brief << " for the short one after it" << std::endl;
    require(asked.size() == ask.size(), "the reply ended before every question was asked beside it");
    require(unmet > 4, "the question was not read under the share");
    require(!met_after, "the objective's gap came back " + std::to_string(met_after) + " times once the share's was chosen for a question");
    require(met_brief, "a short question after one under the share was not read within the objective");
    ++checks;
}

// Replies on a layer split whose pass alone outlasts the objective's gap (docs/SERVER.md, The service rule) beside a long prompt: its first token comes long before a reply ends, and every request matches its run alone.
// The stages' times are given, 40 ms a replies' pass and 45 ms and 0.6 ms a row a chunk, those of DeepSeek-V4.1-Flash with its experts in host memory over four MI50s.
void slow_replies_split(const gguf::GGUFModel& weights, uint32_t vocab, size_t columns) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    struct Columns : Slow {
        size_t columns;
        Columns(Submitters* s, size_t n) : Slow(s, 1), columns(n) {}
        size_t decode_columns() const override { return columns; }
    };
    Submitters seen;
    const Make one = on(weights, [] { return cpus(1); });
    const Make split = on(weights, [&] {
        std::vector<backend::BackendPtr> v;
        for (size_t i = 0; i < 4; ++i) v.push_back(std::make_shared<Columns>(&seen, columns));
        return v;
    });
    const std::vector<Req> replies{{prompt_of(36, 4, vocab), 400}, {prompt_of(37, 4, vocab), 400}, {prompt_of(38, 4, vocab), 400}, {prompt_of(39, 4, vocab), 400}};
    const Req late{prompt_of(40, 1000, vocab), 4};
    const std::vector<Reply> own = alone(one, tok, pool, replies), own_late = alone(one, tok, pool, {late});
    const std::string where = "a prompt beside four slow replies on four devices of " + std::to_string(columns) + " decode columns";
    auto model = split(pool, 512);
    server::Scheduler sched(*model, tok, kSeqs, 64, 0);
    sched.stage_ms = [](size_t, const server::PassWork& w) {
        double ms = w.decode_rows ? 38 + 2.0 * (double)w.decode_rows : 0.0;
        for (const auto& c : w.chunks) ms += 45 + 0.6 * (double)c.rows;
        return ms;
    };
    std::vector<std::shared_ptr<server::Request>> handles;
    std::shared_ptr<server::Request> prompt;
    std::atomic<bool> sent{false};
    // The replies' tokens while the prompt reads, and its rows a chunk; it is submitted on the scheduler's thread once every reply decodes and their pass is priced.
    size_t passes = 0, steps = 0, chunks = 0, read = 0, ended = 0;
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        ++passes;
        for (size_t e = 0; e < t.requests.size(); ++e) {
            const server::Request* r = t.requests[e];
            if (r == prompt.get()) {
                if (t.from[e] < r->prompt_tokens()) read += t.rows[e], ++chunks;
            } else {
                steps += prompt && read < late.prompt.size();
                ended += t.from[e] + 2 == r->prompt_tokens() + (size_t)replies[0].cap && read < late.prompt.size();
            }
        }
        await_prices(sched, passes);
        if (passes == 24 && !sent.load()) {
            prompt = sched.submit(late.prompt, params_of(late));
            sent.store(true);
        }
    };
    for (const Req& r : replies) handles.push_back(sched.submit(r.prompt, params_of(r)));
    Running runner(sched);
    std::vector<Reply> got;
    Reply got_late;
    try {
        for (auto& h : handles) got.push_back(drain(*h));
        while (!sent.load()) std::this_thread::yield();
        got_late = drain(*prompt);
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    const auto objective = sched.stats().service.objective;
    sched.stop();
    runner.join();
    for (size_t i = 0; i < replies.size(); ++i) same(own[i], got[i], where + ", reply " + std::to_string(i));
    same(own_late[0], got_late, where + ", the prompt");
    std::cout << "  " << where << ": " << read << " rows in " << chunks << " chunks beside " << steps << " reply tokens" << std::endl;
    require(!ended, where + ": " + std::to_string(ended) + " replies ended before it was read");
    require(steps, where + ": no reply decoded while it was read");
    require(objective.unmet && !objective.met, where + ": the health did not count the objective as unmet");
    ++checks;
}

// A short prompt under the reply share is followed by the replies' passes its own chunk owes, not those of the longest chunk the gap allows, so one prompt after another is read soon.
void reply_share_short(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    const Make one = on(weights, [] { return cpus(1); });
    const std::vector<Req> replies{{prompt_of(41, 4, vocab), 300}, {prompt_of(42, 4, vocab), 300}};
    const std::vector<Req> shorts{{prompt_of(43, 20, vocab), 2}, {prompt_of(44, 300, vocab), 2}, {prompt_of(45, 20, vocab), 2}, {prompt_of(46, 20, vocab), 2}};
    const std::vector<Reply> own = alone(one, tok, pool, replies), own_shorts = alone(one, tok, pool, shorts);
    auto model = one(pool, 256);
    server::Scheduler sched(*model, tok, kSeqs, 64, 1);
    const double reply_ms = 12.6;
    const auto chunk_ms = [](size_t rows) { return 23 + 0.47 * (double)rows; };
    sched.stage_ms = [&](size_t, const server::PassWork& w) {
        double ms = w.decode_rows ? reply_ms : 0.0;
        for (const auto& c : w.chunks) ms += chunk_ms(c.rows);
        return ms;
    };
    // The 300-row prompt goes in first and prices the widest chunks, and the three short ones go in together at the first pass after its last row.
    std::vector<std::shared_ptr<server::Request>> sent;
    std::vector<std::pair<size_t, size_t>> passes;   // each retired pass's short prompt rows, and how many of `shorts` were in
    size_t long_rows = 0;
    std::atomic<bool> all{false};
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        size_t rows = 0;
        for (size_t e = 0; e < t.requests.size(); ++e)
            for (const auto& s : sent)
                if (t.requests[e] == s.get() && t.from[e] < s->prompt_tokens()) rows += t.rows[e];
        passes.push_back({rows, sent.size()});
        await_prices(sched, passes.size());
        if (sent.size() == 1) long_rows += rows;
        if (passes.size() == 10) sent.push_back(sched.submit(shorts[1].prompt, params_of(shorts[1])));
        if (sent.size() == 1 && long_rows == shorts[1].prompt.size() && !rows) {
            for (size_t i : {0, 2, 3}) sent.push_back(sched.submit(shorts[i].prompt, params_of(shorts[i])));
            all = true;
        }
    };
    std::vector<std::shared_ptr<server::Request>> handles;
    for (const Req& r : replies) handles.push_back(sched.submit(r.prompt, params_of(r)));
    Running runner(sched);
    std::vector<Reply> got, got_shorts;
    try {
        for (auto& h : handles) got.push_back(drain(*h));
        while (!all.load()) std::this_thread::yield();
        for (auto& h : sent) got_shorts.push_back(drain(*h));
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    const std::string where = "short prompts beside two replies on one pass in flight";
    for (size_t i = 0; i < replies.size(); ++i) same(own[i], got[i], where + ", reply " + std::to_string(i));
    const size_t order[] = {1, 0, 2, 3};
    for (size_t i = 0; i < 4; ++i) same(own_shorts[order[i]], got_shorts[i], where + ", prompt " + std::to_string(i));
    size_t first = passes.size(), last = 0, read = 0;
    for (size_t i = 0; i < passes.size(); ++i)
        if (passes[i].second == 4 && passes[i].first) first = std::min(first, i), last = i, read += passes[i].first;
    require(read == 60, where + ": the short prompts read " + std::to_string(read) + " rows");
    // A 20-row chunk of 32 ms owes the replies two passes of 12.6 ms after the one it rode, so three are read in about 7 passes; by the widest chunk's price they took over 20.
    std::cout << "  reply share, short prompts: three of 20 rows read over " << (last - first + 1) << " passes\n";
    require(last - first < 13, where + ": three prompts of 20 rows took " + std::to_string(last - first + 1) + " passes to read");
    ++checks;
}

// A CPU backend on which a prompt past 300 rows is of a class of its own, as a device whose tiles change with the extent has them.
struct TwoClasses : backend::CpuBackend {
    TwoClasses() { set_threads(1); }
    size_t row_class(size_t extent) const override { return extent <= 1 ? 1 : extent <= 300 ? 2 : 3; }
};

// Of two prompts that wait beside replies the next chunk goes to the one with less left, and its width is that prompt's class's, though the other, first in line, is of a class not yet measured.
void chunk_own_class(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    const Make one = on(weights, [] { return std::vector<backend::BackendPtr>{std::make_shared<TwoClasses>()}; });
    const std::vector<Req> replies{{prompt_of(41, 4, vocab), 300}, {prompt_of(42, 4, vocab), 300}};
    // The first prices its class; the other two come in together once it is read.
    const std::vector<Req> prompts{{prompt_of(43, 280, vocab), 2}, {prompt_of(44, 320, vocab), 2}, {prompt_of(45, 290, vocab), 2}};
    const std::vector<Reply> own = alone(one, tok, pool, replies), own_prompts = alone(one, tok, pool, prompts);
    auto model = one(pool, 256);
    server::Scheduler sched(*model, tok, kSeqs, 64, 1);
    sched.stage_ms = [](size_t, const server::PassWork& w) {
        double ms = w.decode_rows ? 5.0 : 0.0;
        for (const auto& c : w.chunks) ms += 10 + 0.15 * (double)c.rows;
        return ms;
    };
    std::vector<std::shared_ptr<server::Request>> sent;
    std::vector<size_t> read(prompts.size(), 0), chunks(prompts.size(), 0);
    size_t passes = 0;
    std::atomic<bool> all{false};
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        for (size_t e = 0; e < t.requests.size(); ++e)
            for (size_t i = 0; i < sent.size(); ++i)
                if (t.requests[e] == sent[i].get() && t.from[e] < prompts[i].prompt.size()) read[i] += t.rows[e], ++chunks[i];
        await_prices(sched, ++passes);
        if (passes == 10) sent.push_back(sched.submit(prompts[0].prompt, params_of(prompts[0])));
        if (sent.size() == 1 && read[0] == prompts[0].prompt.size()) {
            for (size_t i : {1, 2}) sent.push_back(sched.submit(prompts[i].prompt, params_of(prompts[i])));
            all = true;
        }
    };
    std::vector<std::shared_ptr<server::Request>> handles;
    for (const Req& r : replies) handles.push_back(sched.submit(r.prompt, params_of(r)));
    Running runner(sched);
    std::vector<Reply> got, got_prompts;
    try {
        for (auto& h : handles) got.push_back(drain(*h));
        while (!all.load()) std::this_thread::yield();
        for (auto& h : sent) got_prompts.push_back(drain(*h));
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    const std::string where = "two prompts of two classes beside two replies";
    for (size_t i = 0; i < replies.size(); ++i) same(own[i], got[i], where + ", reply " + std::to_string(i));
    for (size_t i = 0; i < prompts.size(); ++i) same(own_prompts[i], got_prompts[i], where + ", prompt " + std::to_string(i));
    std::cout << "  " << where << ": 290 rows of a measured class in " << chunks[2] << " chunks, 320 of a new one in " << chunks[1] << "\n";
    // A chunk is a ubatch of 256 rows by the first prompt's prices, so the second is read in two.
    require(read[2] == prompts[2].prompt.size() && chunks[2] <= 2, where + ": the 290 rows of the class already measured took " + std::to_string(chunks[2]) + " chunks");
    ++checks;
}

// The passes in flight follow the queue (docs/SERVER.md, The service rule), on two slow devices at the default S + 1 slots.
// Four replies alone keep at most one pass a stage in flight, and a reply beside a long prompt uses the one more.
void passes_choice(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 32 * kBlock;
    Submitters seen;
    const Make split = on(weights, [&seen] {
        std::vector<backend::BackendPtr> v;
        for (size_t i = 0; i < 2; ++i) v.push_back(std::make_shared<Slow>(&seen, 2));
        return v;
    });
    // The most passes in flight the scheduler reports while `reqs` run, sampled every millisecond.
    const auto most = [&](const std::vector<Req>& reqs) {
        auto model = split(pool, 64);
        server::Scheduler sched(*model, tok, kSeqs, 64, 0);
        std::vector<std::shared_ptr<server::Request>> handles;
        for (const Req& r : reqs) handles.push_back(sched.submit(r.prompt, params_of(r)));
        std::atomic<bool> done{false};
        size_t seen_most = 0;
        Running runner(sched);
        std::thread sampler([&] {
            while (!done.load()) {
                seen_most = std::max(seen_most, sched.stats().in_flight);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        });
        try {
            for (auto& h : handles) drain(*h);
        } catch (...) {
            done = true;
            sampler.join();
            sched.stop();
            runner.join();
            throw;
        }
        done = true;
        sampler.join();
        require(sched.stats().passes == 3, "the scheduler reserved " + std::to_string(sched.stats().passes) + " slots on two stages, against 3");
        sched.stop();
        runner.join();
        return seen_most;
    };
    std::vector<Req> replies;
    for (uint32_t i = 0; i < 4; ++i) replies.push_back({prompt_of(41 + i, 4, vocab), 60});
    const size_t alone = most(replies);
    require(alone <= 2, "four replies alone on two stages kept " + std::to_string(alone) + " passes in flight, against one a stage");
    const size_t beside = most({{prompt_of(45, 4, vocab), 80}, {prompt_of(46, 1500, vocab), 2}});
    require(beside == 3, "a reply beside a long prompt on two stages kept at most " + std::to_string(beside) + " passes in flight, against 3");
}

// Four replies decoding together share the passes evenly: on one CPU and on layer splits of two and three slow devices at P = S, S + 1 and 2S, after every retired pass the steps each has taken differ by one at most.
// A measurement showed four replies at 28, 28, 14 and 14 tokens a second on Flash-Next 2x2; a share that gave its leftover to the same requests every round would show here.
void equal_replies(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 16 * kBlock;
    constexpr int kCap = 60;
    Submitters seen;
    std::vector<Req> replies;
    for (uint32_t i = 0; i < 4; ++i) replies.push_back({prompt_of(51 + i, 4, vocab), kCap});
    for (const size_t stages : {size_t(1), size_t(2), size_t(3)})
        for (const size_t passes : {stages, stages + 1, 2 * stages}) {
            if (stages == 1 && passes > 1) continue;
            const std::string where = "four replies on " + std::to_string(stages) + " stage" + (stages == 1 ? "" : "s") + " at P = " + std::to_string(passes);
            const Make split = on(weights, [&seen, stages] {
                std::vector<backend::BackendPtr> v;
                for (size_t i = 0; i < stages; ++i) v.push_back(std::make_shared<Slow>(&seen, 2));
                return v;
            });
            auto model = split(pool, kUbatch);
            server::Scheduler sched(*model, tok, kSeqs, 64, passes);
            std::vector<std::shared_ptr<server::Request>> handles;
            std::map<const server::Request*, size_t> steps;
            size_t worst = 0;
            bool ended = false;
            sched.on_retire = [&](const server::Scheduler::Retired& t) {
                for (size_t e = 0; e < t.requests.size(); ++e)
                    if (t.from[e] >= 4) {
                        ++steps[t.requests[e]];
                        ended = ended || t.from[e] + 2 >= 4 + (size_t)kCap;
                    }
                if (ended || steps.size() < replies.size()) return;
                size_t lo = SIZE_MAX, hi = 0;
                for (const auto& kv : steps) lo = std::min(lo, kv.second), hi = std::max(hi, kv.second);
                worst = std::max(worst, hi - lo);
            };
            for (const Req& r : replies) handles.push_back(sched.submit(r.prompt, params_of(r)));
            Running runner(sched);
            try {
                for (auto& h : handles) drain(*h);
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
            require(worst <= 1, where + ": the replies' steps differed by " + std::to_string(worst) + " after a retired pass");
            ++checks;
        }
}

// A prompt that lands while four replies decode on a layer split of two, at P = S and S + 1: it reads its prompt and gives its first token before any reply ends, every reply its reply alone.
// Production's case on Qwen3-8B (four uncapped replies, a 16k prompt that read no row for 900 s): the replies' passes took every free slot, since four decoders over the passes fill each one.
void prompt_beside_replies(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 16 * kBlock;
    Submitters seen;
    const Make one = on(weights, [] { return cpus(1); });
    const std::vector<Req> replies{{prompt_of(31, 4, vocab), 150}, {prompt_of(32, 4, vocab), 150}, {prompt_of(33, 4, vocab), 150}, {prompt_of(34, 4, vocab), 150}};
    const Req late{prompt_of(35, 200, vocab), 4};
    const std::vector<Reply> own = alone(one, tok, pool, replies), own_late = alone(one, tok, pool, {late});
    for (const size_t passes : {size_t(2), size_t(3)}) {
            const std::string where = std::string("a prompt beside four replies on two devices at P = ") + std::to_string(passes);
            const Make split = on(weights, [&seen] {
                std::vector<backend::BackendPtr> v;
                for (size_t i = 0; i < 2; ++i) v.push_back(std::make_shared<Slow>(&seen, 2));
                return v;
            });
            auto model = split(pool, kUbatch);
            server::Scheduler sched(*model, tok, kSeqs, 64, passes);
            std::vector<std::shared_ptr<server::Request>> handles;
            std::shared_ptr<server::Request> prompt;
            std::atomic<bool> sent{false};
            size_t pass = 0, first_token = 0, first_end = 0;
            // The prompt is submitted on the scheduler thread once every reply decodes, as the tenth pass retires; the passes that end the prompt and the first reply are counted.
            sched.on_retire = [&](const server::Scheduler::Retired& t) {
                ++pass;
                for (size_t e = 0; e < t.requests.size(); ++e) {
                    const server::Request* r = t.requests[e];
                    if (r == prompt.get() && t.want[e] && t.from[e] + t.rows[e] == r->prompt_tokens() && !first_token) first_token = pass;
                    if (r != prompt.get() && t.from[e] + 2 == r->prompt_tokens() + (size_t)replies[0].cap && !first_end) first_end = pass;
                }
                if (pass == 10 && !sent.load()) {
                    prompt = sched.submit(late.prompt, params_of(late));
                    sent.store(true);
                }
            };
            for (const Req& r : replies) handles.push_back(sched.submit(r.prompt, params_of(r)));
            Running runner(sched);
            std::vector<Reply> got;
            Reply got_late;
            try {
                for (auto& h : handles) got.push_back(drain(*h));
                while (!sent.load()) std::this_thread::yield();
                got_late = drain(*prompt);
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
            for (size_t i = 0; i < replies.size(); ++i) same(own[i], got[i], where + ", reply " + std::to_string(i));
            same(own_late[0], got_late, where + ", the prompt");
            require(first_token && first_end && first_token < first_end,
                    where + ": the prompt's first token came in pass " + std::to_string(first_token) + ", not before the first reply ended in pass " + std::to_string(first_end));
            ++checks;
        }
}

// A prompt in consecutive passes (docs/MULTI-DEVICE.md, phase 4) on layer splits of two and three slow devices, none a CPU, at P = S and S + 1.
// A lone prompt of 300 tokens continues while its slice before is in flight (Stats::continued); beside a reply the service rule never puts both in one pass (docs/SERVER.md, The service rule).
void continued(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    const size_t pool = 16 * kBlock;
    Submitters seen;
    const Make one = on(weights, [] { return cpus(1); });
    const std::vector<Req> lone{{prompt_of(61, 300, vocab), 3}};
    const std::vector<Req> beside{{prompt_of(62, 4, vocab), 40}, {prompt_of(63, 300, vocab), 3}};
    const std::vector<Reply> own_lone = alone(one, tok, pool, lone), own_beside = alone(one, tok, pool, beside);
    for (const size_t stages : {size_t(2), size_t(3)})
        for (const size_t passes : {stages, stages + 1})
            {
                const std::string where = "a continued prompt on " + std::to_string(stages) + " devices at P = " + std::to_string(passes);
                const Make split = on(weights, [&seen, stages] {
                    std::vector<backend::BackendPtr> v;
                    for (size_t i = 0; i < stages; ++i) v.push_back(std::make_shared<Slow>(&seen, 2));
                    return v;
                });
                {
                    auto model = split(pool, kUbatch);
                    server::Scheduler::Stats st;
                    const std::vector<Reply> got = serve(*model, tok, kSeqs, {lone}, &st, passes);
                    same(own_lone[0], got[0], where + ", alone");
                    require(st.continued > 0, where + ": a lone prompt never continued while its slice before was in flight");
                    ledger(st, *model, where + ", alone");
                }
                auto model = split(pool, kUbatch);
                server::Scheduler::Stats st;
                const std::vector<Reply> got = serve(*model, tok, kSeqs, {beside}, &st, passes);
                for (size_t i = 0; i < beside.size(); ++i) same(own_beside[i], got[i], where + ", beside a reply, request " + std::to_string(i));
                require(st.rule_replies > 0 && st.rule_chunks > 0 && st.rule_mixed == 0,
                        where + ": beside a reply " + std::to_string(st.rule_replies) + " passes of replies, " + std::to_string(st.rule_chunks) + " chunks and " + std::to_string(st.rule_mixed) + " passes of both");
                ledger(st, *model, where + ", beside a reply");
            }
}

// A message boundary on a split whose prompt continues in consecutive passes (Stats::continued), on a hybrid model with checkpoint slots and a host tier, at P = 2 and 3 on two slow devices.
// The boundary is kept once the pass whose slice reaches it retires, not when the pass of an earlier slice still in flight retires first, and an edit of the last message forks it with its reply alone;
// a boundary at the first slice's end is kept as before.
void boundary_continued(const gguf::GGUFModel& weights, uint32_t vocab) {
    const bpe::Tokenizer tok(weights);
    Submitters seen;
    const size_t pool = 16 * kBlock;
    // The host's free memory as a fixed ample figure, so a boundary's copy is admitted whatever the machine has free.
    const auto host_memory = []() -> std::optional<size_t> { return (size_t)64 << 30; };
    const Make one = on(weights, [] { return cpus(1); }, 3, 3, 0, 0, false, 1, host_memory);
    for (const size_t start : {size_t(600), size_t(200)})
    for (const size_t passes : {size_t(2), size_t(3)}) {
        const std::vector<uint32_t> before = prompt_of(11, start, vocab), message = prompt_of(12, 100, vocab), other = prompt_of(13, 50, vocab);
        std::vector<uint32_t> first = before, edit = before;
        first.insert(first.end(), message.begin(), message.end());
        edit.insert(edit.end(), other.begin(), other.end());
        const Reply own = serve(*one(pool, kUbatch), tok, 3, {{Req{edit, 3}}})[0];
        const std::string where = "a message boundary at " + std::to_string(start / kBlock * kBlock) + " on two slow devices at P = " + std::to_string(passes);
        const Make split = on(weights, [&seen] {
            return std::vector<backend::BackendPtr>{std::make_shared<Slow>(&seen, 2), std::make_shared<Slow>(&seen, 2)};
        }, 3, 3, 0, 0, false, 1, host_memory);
        auto model = split(pool, kUbatch);
        server::Scheduler sched(*model, tok, 3, 64, passes, false, (size_t)1 << 30);
        Running runner(sched);
        Reply reply;
        size_t reused = 0;
        server::Scheduler::Stats after_first, st;
        try {
            drain(*sched.submit(first, params_of(Req{first, 3}), first.size(), before.size()));
            after_first = sched.stats();
            const auto e = sched.submit(edit, params_of(Req{edit, 3}), edit.size(), before.size());
            reply = drain(*e);
            reused = e->reused();
            st = sched.stats();
            ledger(st, *model, where);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        require(start < 2 * kBlock || after_first.continued > 0, where + ": the prompt never continued while its slice before was in flight");
        require(after_first.boundaries == 1, where + ": " + std::to_string(after_first.boundaries) + " boundaries kept where the last message starts, against 1");
        const size_t want = before.size() / kBlock * kBlock;
        require(reused == want && st.boundary_hits == 1,
                where + ": the edit reused " + std::to_string(reused) + " tokens through " + std::to_string(st.boundary_hits) + " boundaries, against " + std::to_string(want) + " through 1");
        same(own, reply, where + ", the edit");
        ++checks;
    }
}

// A first stage recorded as its pass forms, as a device's is, fails with a long prompt's chunk: that pass's requests end with its error, and the round's next pass is formed without them.
// Of two long prompts, on one device and on two, the one the pass did not hold runs whole, and so do `replies` replies beside a long prompt on two.
void failed_chunk(const gguf::GGUFModel& weights, uint32_t vocab, size_t stages, size_t replies) {
    struct Refuses : Slow {
        std::atomic<size_t> chunks{0};
        using Slow::Slow;
        void embed(backend::Slice dst, backend::WeightView weight, size_t nin, size_t nrows, const uint32_t* ids, size_t n) override {
            if (n > 8 && ++chunks == 3) throw std::runtime_error("injected");
            Slow::embed(dst, weight, nin, nrows, ids, n);
        }
    };
    const std::string what = "a failed chunk on " + std::to_string(stages) + " devices beside " + (replies ? std::to_string(replies) + " replies" : "a long prompt");
    const bpe::Tokenizer tok(weights);
    // The pool is as long as the model's context, so a prompt can take all of it, and holds every request at once.
    const size_t pool = 16 * kBlock;
    std::vector<Req> reqs{{prompt_of(49, 800, vocab), 2}};
    if (!replies) reqs.push_back({prompt_of(50, 900, vocab), 2});
    for (size_t i = 0; i < replies; ++i) reqs.push_back({prompt_of(uint32_t(47 + i), 4, vocab), 60});
    const std::vector<Reply> want = alone(on(weights, [] { return cpus(1); }), tok, pool, reqs);
    Submitters seen;
    const auto first = std::make_shared<Refuses>(&seen, 2);
    // At a ubatch of one smallest slice two long prompts share no pass.
    const auto model = on(weights, [&] {
        std::vector<backend::BackendPtr> devices{first};
        while (devices.size() < stages) devices.push_back(std::make_shared<Slow>(&seen, 2));
        return devices;
    })(pool, replies ? 512 : 16);
    size_t errors = 0;
    {
        server::Scheduler sched(*model, tok, kSeqs, 64, 0);
        // At 70 ms a stage beside replies the objective is unmet, so chunks and replies take passes of their own.
        sched.stage_ms = [](size_t, const server::PassWork& w) {
            size_t rows = w.decode_rows;
            for (const auto& c : w.chunks) rows += c.rows;
            return 70.0 + 0.05 * (double)rows;
        };
        std::vector<std::shared_ptr<server::Request>> handles;
        for (const Req& r : reqs) handles.push_back(sched.submit(r.prompt, params_of(r)));
        Running runner(sched);
        std::vector<Reply> got;
        for (auto& h : handles) got.push_back(collect(*h, true));
        sched.stop();
        runner.join();
        for (size_t i = 0; i < reqs.size(); ++i) {
            const std::string which = what + ", request " + std::to_string(i);
            const bool fell = handles[i]->finish() == "error";
            require(fell ? handles[i]->error() == "injected" : handles[i]->finish() == "length", which + " ended with " + handles[i]->finish() + " " + handles[i]->error());
            errors += fell;
            if (!fell) same(want[i], got[i], which);
        }
    }
    require(errors == 1, what + ": " + std::to_string(errors) + " requests ended with the chunk's error, against 1");
    whole_pool_free(*model, pool, vocab, what);
    ++checks;
}

// What a caller asks the fit for is what the scheduler reserves: a row a request and, where requests draft, a pass's draft rows, at most 64 and at most --draft-max a request, in each logits ring.
void planned_rows() {
    using S = server::Scheduler;
    require(S::logits_a_pass(16, 0) == 16 && S::draft_rows(16, 0) == 0 && S::draft_rows(1, 3) == 3 && S::draft_rows(16, 3) == 48 && S::logits_a_pass(16, 3) == 64 &&
                S::draft_rows(16, 31) == 64 && S::draft_rows(2, 31) == 62 && S::draft_rows(3, 31) == 64 && S::draft_rows(1, 63) == 63,
            "the logits rows of a pass with and without drafts");
}

// One device plans a second pass where experts on the CPU have its slots, which they have without --expert-cache too.
void planned_slots() {
    const auto slots = [](size_t passes, size_t devices, int cpu_moe, std::optional<uint64_t> expert_cache) { return server::load_shape(4, passes, devices, 0, cpu_moe, expert_cache).slots; };
    require(slots(0, 1, -1, std::nullopt) == 2 && slots(0, 1, 3, std::nullopt) == 2 && slots(0, 1, -1, uint64_t(8) << 30) == 2, "one device with a cache of experts, by default or by size, does not plan its second pass");
    require(slots(0, 1, 0, std::nullopt) == 1 && slots(0, 1, -1, 0) == 1 && slots(1, 1, -1, std::nullopt) == 1 && slots(0, 4, 0, std::nullopt) == 5, "a load without a cache of experts, or with --passes, plans other passes than before");
}

// A case, by a name of its own, and the CTest part that runs it, 1 to kParts (docs/TESTS.md).
struct Entry {
    std::string name;
    int part;
    std::function<void()> run;
};
constexpr int kParts = 4;

// Every case, in the order a run without --part takes them.
// Part 2 holds the cases a measured time or passes that have to meet in flight can change, so that no two of them run at once; docs/TESTS.md names them and the waits the other parts bound.
std::vector<Entry> entries() {
    const auto over = [](auto weights, uint32_t vocab) {
        return [=](auto test, auto... more) { return [=] { test(weights(), vocab, more...); }; };
    };
    const auto dense = over([] { return served(kSplit); }, (uint32_t)kSplit.vocab);
    const auto routed = over([] { return served_routed(kSplit); }, (uint32_t)kSplit.vocab);
    const auto hybrid = over([] { return served_hybrid(kHybrid); }, (uint32_t)kHybrid.vocab);
    const auto hybrid_mtp = over([] { return served_hybrid(kHybrid, true); }, (uint32_t)kHybrid.vocab);
    const auto even = over([] { return served_hybrid(kHybridEven); }, (uint32_t)kHybridEven.vocab);
    const auto even_mtp = over([] { return served_hybrid(kHybridEven, true); }, (uint32_t)kHybridEven.vocab);
    // Sixteen layers on the processor: a chunk the replies cut into between them would fit the gap, this one does not.
    constexpr Shape kDeep{32, 64, 128, 4, 2, 16, 64};
    const auto deep = over([=] { return served(kDeep); }, (uint32_t)kDeep.vocab);
    using Ms = std::pair<double, double>;
    std::vector<Entry> all{{"planned_rows", 1, planned_rows}, {"planned_slots", 1, planned_slots}, {"given_up_in_forward", 1, dense(given_up_in_forward)}};
    for (const LateLayout& l : std::vector<LateLayout>{{1, 1, 0, 1}, {1, 1, 1, 3}, {1, 1, 1, kUnseen}, {2, 1, 1, 1}, {2, 2, 0, kUnseen}, {2, 2, 1, 2}, {2, 3, 0, 1}, {2, 3, 1, kUnseen}})
        all.push_back({"given_up_in_serving, " + name(l), 1, dense(given_up_in_serving, size_t(0), l)});
    for (const LateLayout& l : std::vector<LateLayout>{{1, 1, 1, kUnseen}, {2, 3, 1, kUnseen}})
        all.push_back({"given_up_in_serving, hybrid, " + name(l), 1, even(given_up_in_serving, kSeqs + 2, l)});
    const std::vector<Entry> rest{
        {"given_up_then_cancelled", 1, dense(given_up_then_cancelled)},
        {"cancelled_while_queued", 1, dense(cancelled_while_queued)},
        {"joined_anew_in_serving", 1, dense(joined_anew_in_serving)},
        {"joined_anew_under_load", 2, dense(joined_anew_under_load)},
        {"joined_anew_behind_copy", 2, dense(joined_anew_behind_copy)},
        {"drained_in_every_context", 1, dense(drained_in_every_context)},
        {"boundary_behind_lost_sum", 1, even(boundary_behind_lost_sum)},
        {"held_boundary_behind_lost_rows", 1, even(held_boundary_behind_lost_rows)},
        {"given_up_before_growth", 1, dense(given_up_before_growth)},
        {"reply_room", 3, dense(reply_room)},
        {"device_ids", 3, dense(device_ids)},
        {"refused_rows", 3, dense(refused_rows)},
        {"masked_end", 3, dense(masked_end)},
        {"argmax_room", 3, dense(argmax_room)},
        {"fed_chain", 3, dense(fed_chain)},
        {"ahead_chain", 3, dense(ahead_chain)},
        {"fed_beside_held", 3, routed(fed_beside_held)},
        {"grouped", 4, dense(grouped)},
        {"routed_groups", 4, routed(routed_groups)},
        {"grouped, hybrid", 4, even(grouped)},
        {"drafted_groups", 4, even(drafted_groups)},
        {"chained_groups", 4, even_mtp(chained_groups)},
        {"timed_groups", 4, dense(timed_groups)},
        {"warm_after_give_up", 4, dense(warm_after_give_up)},
        {"rows_asked_once", 4, dense(rows_asked_once)},
        {"ring_fault_owned", 1, dense(ring_fault_owned)},
        {"ring_fault_in_serving", 1, dense(ring_fault_in_serving)},
        {"ring_fault_again", 1, dense(ring_fault_again, size_t(0), "plain")},
        {"sum_lost_behind_ring_fault", 1, dense(sum_lost_behind_ring_fault)},
        {"ring_fault_follow_up", 1, dense(ring_fault_follow_up)},
        {"ring_fault_late", 1, dense(ring_fault_late)},
        {"ring_fault_job", 1, dense(ring_fault_job)},
        {"ring_fault_paused", 4, dense(ring_fault_paused)},
        {"ring_fault_lone", 1, dense(ring_fault_lone)},
        {"ring_fault_left", 1, dense(ring_fault_left)},
        {"ring_fault_again, hybrid", 1, even(ring_fault_again, size_t(4), "hybrid")},
        {"round_without_memory, admission", 3, dense(round_without_memory, Short::admission)},
        {"round_without_memory, fed", 3, dense(round_without_memory, Short::fed)},
        {"round_without_memory, draft", 3, hybrid_mtp(round_without_memory, Short::draft)},
        {"draft_round_beside_prompt", 3, hybrid_mtp(draft_round_beside_prompt)},
        {"loop_failures", 3, dense(loop_failures)},
        {"timed_cpu", 2, dense(timed_cpu)},
        {"recorded_stages", 4, dense(recorded_stages)},
        {"made_and_destroyed", 4, [] { made_and_destroyed(served(kSplit)); }},
        {"equal_replies", 2, dense(equal_replies)},
        {"behind_ride", 2, dense(behind_ride)},
        {"stalled_beside_two_passes", 2, dense(stalled_beside_two_passes)},
        {"short_newcomer, beside a long prompt", 2, dense(short_newcomer, Newcomer{1500, 0, 85})},
        {"short_newcomer, beside a long prompt under way", 2, dense(short_newcomer, Newcomer{1200, 4, 85})},
        // The replies are owed time in every round there and a slice of a step is measured: 48 tokens leave one such slice after the learning step of 32, which the next chunk's turn finishes.
        {"short_newcomer, of 48 rows", 2, dense(short_newcomer, Newcomer{1200, 4, 48})},
        // A slot no prompt is due for goes to the replies and must still take the quick prompt.
        {"short_newcomer, alone", 2, dense(short_newcomer, Newcomer{0, 0, 85})},
        {"slow_rides", 2, dense(slow_rides)},
        {"long_prompt_keeps_rides", 2, dense(long_prompt_keeps_rides, size_t(2), size_t(3))},
        {"long_prompt_keeps_rides, one pass", 2, dense(long_prompt_keeps_rides, size_t(1), size_t(1))},
        {"failed_behind_ride", 2, dense(failed_behind_ride, size_t(0), false, size_t(1), std::vector<int>{})},
        {"failed_behind_ride, hybrid, drafts", 2, hybrid(failed_behind_ride, size_t(3), false, size_t(1), std::vector<int>{})},
        {"prompt_queue_bounded", 3, dense(prompt_queue_bounded)},
        {"prompt_rows_named", 3, dense(prompt_rows_named)},
        {"passes_choice", 2, dense(passes_choice)},
        {"shared_drafts", 2, hybrid(shared_drafts)},
        {"cold_start", 2, dense(cold_start)},
        {"processor_stage", 4, dense(processor_stage, Ms{32, 211}, Ms{316, 1966})},
        {"processor_stage, deep", 4, deep(processor_stage, Ms{20, 40}, Ms{20, 300})},
        {"last_chunk, beside one reply", 2, [=] { last_chunk(served(kDeep), kDeep, 1); }},
        {"last_chunk, beside four replies", 2, [=] { last_chunk(served(kDeep), kDeep, 4); }},
        {"chunk_ends_in_round", 2, [=] { chunk_ends_in_round(served(kDeep), kDeep); }},
        {"prompt_beside_replies", 2, dense(prompt_beside_replies)},
        {"failed_chunk, one stage", 4, dense(failed_chunk, size_t(1), size_t(0))},
        {"failed_chunk, two stages", 4, dense(failed_chunk, size_t(2), size_t(0))},
        {"failed_chunk, beside replies", 4, dense(failed_chunk, size_t(2), size_t(2))},
        {"reply_share, 12.6 ms", 3, dense(reply_share, 12.6)},
        {"reply_share, 150 ms", 3, dense(reply_share, 150.0)},
        {"reply_share, 600 ms", 3, dense(reply_share, 600.0)},
        {"reply_share_short", 3, dense(reply_share_short)},
        {"chunk_own_class", 3, dense(chunk_own_class)},
        {"share_held", 3, dense(share_held)},
        {"slow_replies_split, 1 column", 4, dense(slow_replies_split, size_t(1))},
        {"slow_replies_split, 16 columns", 4, dense(slow_replies_split, size_t(16))},
        {"continued", 2, dense(continued)},
        {"boundary_continued", 2, hybrid(boundary_continued)},
        {"fitted_reservation", 4, [] { fitted_reservation(served(kSplit)); }},
        {"cases", 3, dense(cases)},
        {"stage_rounds", 4, dense(stage_rounds)},
        {"stage_rounds, hybrid", 4, even(stage_rounds)},
        // A hybrid model, whose linear-attention layers keep a recurrent state, over the same cases: without checkpoint slots it keeps no donor, and a stage may hold only states.
        {"cases, hybrid", 3, hybrid(cases)},
        {"boundary_fork_held", 2, hybrid(boundary_fork_held)},
    };
    all.insert(all.end(), rest.begin(), rest.end());
    return all;
}

// failed_behind_ride on an Inkling-2 file with its DSpark sidecar, whose verify's mark is one in place: the undone replies are read again from the start, and drafts still held would have the first slice settled as a verify and read twice.
void failed_behind_ride_dspark(const std::string& target, const std::string& sidecar) {
    gguf::GGUFModel file = gguf::read_gguf(target), side = gguf::read_gguf(sidecar);
    require(infer::spec::pair(file, target, side, sidecar) != infer::spec::DrafterKind::model, "the sidecar pairs as the target's own drafter");
    infer::spec::join_blocks(file, std::move(side));
    gguf::map_payload(file);
    // The three passes of the loop, execution layers 3 to 20 of 24, stay on one device.
    failed_behind_ride(file, 256, 3, true, 6, {21, 3});
}

} // namespace

// Runs every case of entries(), or with `--part K/N` those of part K, or with `--dspark TARGET SIDECAR` failed_behind_ride_dspark alone; the first two hold first that each case has a name of its own and one of the N parts.
int main(int argc, char** argv) {
    using Clock = std::chrono::steady_clock;
    try {
        if (argc == 4 && std::string(argv[1]) == "--dspark") {
            failed_behind_ride_dspark(argv[2], argv[3]);
            std::cout << "server-passes-cpu: " << checks << " checks pass\n";
            return 0;
        }
        int part = 0;
        if (argc > 1) {
            for (int k = 1; k <= kParts; ++k)
                if (argc == 3 && std::string(argv[1]) == "--part" && argv[2] == std::to_string(k) + "/" + std::to_string(kParts)) part = k;
            require(part, "takes --part K/" + std::to_string(kParts) + ", K from 1, --dspark TARGET SIDECAR for that one case, or nothing for every other");
        }
        const std::vector<Entry> all = entries();
        std::set<std::string> names;
        for (const Entry& e : all) {
            require(e.part >= 1 && e.part <= kParts, "case " + e.name + " is in part " + std::to_string(e.part) + ", which no CTest runs");
            require(names.insert(e.name).second, "two cases are named " + e.name);
        }
        // Each case names itself on stderr, among the requests' lines, and every case runs before a fault ends the test.
        std::string faults;
        size_t ran = 0;
        for (const Entry& e : all) {
            if (part && e.part != part) continue;
            std::cout << std::flush;
            std::cerr << "server-passes-cpu: case " << e.name << std::endl;
            const auto start = Clock::now();
            try {
                e.run();
            } catch (const std::exception& x) {
                faults += "\n" + e.name + ": " + x.what();
            }
            std::cout << std::flush;
            std::cerr << "server-passes-cpu: " << std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count() << " ms in " << e.name << std::endl;
            ++ran;
        }
        require(faults.empty(), "failed" + faults);
        std::cout << "server-passes-cpu: " << ran << " of " << all.size() << " cases, " << checks << " checks pass\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "server-passes-cpu: " << e.what() << '\n';
        return 1;
    }
}
