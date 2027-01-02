// Requests the scheduler pauses and resumes give, token for token, the ids and log-probabilities they give alone, over the synthetic Q8_0 model, and room goes by first admission (docs/SERVER.md).
// Usage: llmx-server-resume-test [cpu|device], both by default, the device cases on Vulkan device 0 when it opens; the cases are listed in docs/TESTS.md.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <set>
#include <utility>
#if !defined(_WIN32)
#include <csignal>
#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "core/crc32c.hpp"
#include "server/api.hpp"
#include "server/context_cut.hpp"
#include "server/disk_index.hpp"
#include "server/disk_store.hpp"
#include "server_harness.hpp"

namespace {

// Each request alone on a fresh model, after the `setup` requests, which leave the donors a case needs; then the setup again and every request at once on another fresh model.
// Each reply must equal its reply alone, and the run together must pause; passes are priced at 5 ms of decode rows and 2 ms of prompt rows, since a reply's measured price past the objective's gap leaves a prompt beside it unread.
server::Scheduler::Stats alone_then_together(const Make& make, const bpe::Tokenizer& tok, size_t pool, int ubatch, size_t max_seqs,
                                             const std::vector<Req>& setup, const std::vector<Req>& reqs, const std::string& what, bool settle = false,
                                             std::string* slices = nullptr) {
    const auto price = [](size_t, const server::PassWork& w) { return (w.decode_rows ? 5.0 : 0.0) + (w.chunks.empty() ? 0.0 : 2.0); };
    std::vector<std::vector<Req>> waves;
    for (const Req& s : setup) waves.push_back({s});
    std::vector<Reply> alone;
    for (const Req& r : reqs) {
        auto model = make(pool, ubatch);
        waves.push_back({r});
        alone.push_back(serve(*model, tok, max_seqs, waves, nullptr, 0, 0, nullptr, 0, false, {}, price).back());
        waves.pop_back();
    }
    auto model = make(pool, ubatch);
    waves.push_back(reqs);
    server::Scheduler::Stats stats;
    // The prompt rows each pass read, as prompt length:rows, equal neighbours counted.
    std::vector<std::pair<std::string, size_t>> read;
    const auto note = [&](const server::Scheduler::Retired& t) {
        for (size_t e = 0; e < t.requests.size(); ++e) {
            if (t.from[e] >= t.requests[e]->prompt_tokens()) continue;
            const std::string one = std::to_string(t.requests[e]->prompt_tokens()) + ":" + std::to_string(t.rows[e]);
            if (!read.empty() && read.back().first == one) ++read.back().second;
            else read.push_back({one, 1});
        }
    };
    const std::vector<Reply> together = serve(*model, tok, max_seqs, waves, &stats, 0, 0, nullptr, 0, false, note, price, settle);
    if (slices)
        for (const auto& [one, times] : read) *slices += " " + one + "x" + std::to_string(times);
    require(stats.pauses >= 1, what + ": nothing paused");
    for (size_t i = 0; i < reqs.size(); ++i)
        same(alone[i], together[setup.size() + i], what + ", request " + std::to_string(i));
    return stats;
}

// Three uncapped requests whose prompts differ in their first token, so none forks another, on 8 blocks of 128 tokens.
// Two fit at first; the first's growth pauses the second with generated tokens in its partial block and its donor taken, so it recomputes its whole history, and the third then runs beside the first and is paused in turn.
void three_uncapped(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, const std::string& what) {
    const std::vector<Req> reqs = {{prompt_of(1, 40, vocab)}, {prompt_of(2, 9, vocab)}, {prompt_of(3, 23, vocab)}};
    const server::Scheduler::Stats stats = alone_then_together(make, tok, 1024, 0, 3, {}, reqs, what);
    // A resume recomputed more rows than every pause's longest prompt, so generated tokens among them.
    require(stats.recomputed > stats.pauses * 40, what + ": no resume recomputed a generated token");
}

// A prompt read one token a pass is still prefilling when the request beside it has to grow and the pool is short, so it is paused part-way through its prompt, its donor then going to the one that grew.
void prefilling_victim(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::vector<Req> reqs = {{prompt_of(1, 4, vocab)}, {prompt_of(2, 384, vocab)}};
    const auto s = alone_then_together(make, tok, 1024, 1, 3, {}, reqs, "a victim still prefilling", true);
    require(s.taken_back == 0 && s.recomputed >= 2 * kBlock, "a victim still prefilling: " + std::to_string(s.taken_back) + " taken back and " +
            std::to_string(s.recomputed) + " rows recomputed, against 0 and at least the two blocks of its prompt it had read");
}

// A follow-up turn repeating a 20-token prompt and its reply forks none of that history, whose only whole blocks hold the reply's decode rows, and computes it as its own prompt.
// Paused beside an uncapped request with a short prompt, it must recompute its history as it first computed it.
void follow_up(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const Req first{prompt_of(5, 20, vocab), 200};
    auto model = make(1024, 0);
    const Reply turn = serve(*model, tok, 3, {{first}})[0];
    std::vector<uint32_t> again = first.prompt;
    for (const auto& t : turn) again.push_back(t.id);
    const std::vector<uint32_t> more = prompt_of(6, 30, vocab);
    again.insert(again.end(), more.begin(), more.end());
    std::string slices;
    const auto s = alone_then_together(make, tok, 1024, 0, 3, {first}, {{prompt_of(1, 9, vocab)}, {again}}, "a follow-up turn paused", false, &slices);
    // It sat out passes at the end of its 512-token reservation and was paused there, so a resume that forked nothing recomputes those 512 rows.
    require(s.taken_back == 0 && s.recomputed >= 4 * kBlock, "a follow-up turn paused: " + std::to_string(s.taken_back) + " taken back and " +
            std::to_string(s.recomputed) + " rows recomputed, against 0 and at least 512; prompt slices as length:rows x passes:" + slices);
}

// On a device, a 100-token prompt sharing the first block of a 600-token prompt's history, whose rows the longer prompt's tile split computed: it forks nothing, since the classes differ.
// Admitted after an uncapped request with a short prompt, it is paused when that one grows, and its donor then goes too, so it recomputes its rows at its own extent.
void device_classes(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const Req donor{prompt_of(9, 600, vocab), 4};
    std::vector<uint32_t> forked(donor.prompt.begin(), donor.prompt.begin() + 64);
    const std::vector<uint32_t> own = prompt_of(10, 36, vocab);
    forked.insert(forked.end(), own.begin(), own.end());
    const auto s = alone_then_together(make, tok, 1024, 0, 3, {donor}, {{prompt_of(1, 9, vocab)}, {forked}}, "on a device, a forked prefix of another extent");
    // It had grown past its first 384-token reservation when it was paused, so a resume that recomputed at least that much forked nothing and computed the forked prefix again.
    require(s.taken_back == 0 && s.recomputed >= 384, "on a device, a forked prefix of another extent: " + std::to_string(s.taken_back) + " taken back and " +
            std::to_string(s.recomputed) + " rows recomputed, against 0 and at least 384");
    three_uncapped(make, tok, vocab, "on a device, three uncapped requests");
}

// A first admission forks only rows computed as it would compute them (Model::row_class): the reply after `setup` must equal the same request on a fresh model with no donor, and `forked` tokens must have been reused.
void as_on_fresh(const Make& make, const bpe::Tokenizer& tok, const std::vector<Req>& setup, const Req& r, size_t forked, const std::string& what) {
    auto fresh = make(1024, 0);
    const Reply alone = serve(*fresh, tok, 3, {{r}})[0];
    std::vector<std::vector<Req>> waves;
    for (const Req& s : setup) waves.push_back({s});
    waves.push_back({r});
    auto model = make(1024, 0);
    server::Scheduler::Stats stats;
    const Reply after = serve(*model, tok, 3, waves, &stats).back();
    same(alone, after, what);
    require(stats.prefix_tokens == forked, what + ": " + std::to_string(stats.prefix_tokens) + " tokens reused, against " + std::to_string(forked));
}

// A follow-up turn repeating an `n`-token prompt and its reply: it forks the prompt's whole blocks, `forked` tokens, and computes the reply's rows, which decode computed, as rows of its own prompt.
void follow_up_as_cli(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, size_t n, size_t forked, const std::string& what) {
    const Req first{prompt_of(5, n, vocab), 100};
    auto model = make(1024, 0);
    std::vector<uint32_t> again = first.prompt;
    for (uint32_t id : ids_of(serve(*model, tok, 3, {{first}})[0])) again.push_back(id);
    const std::vector<uint32_t> more = prompt_of(6, 30, vocab);
    again.insert(again.end(), more.begin(), more.end());
    as_on_fresh(make, tok, {first}, Req{again, 64}, forked, what);
}

// On a device, a 100-token prompt sharing the first block of a 600-token prompt, whose tile split its sums another way: it forks nothing.
void other_split_as_cli(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const Req donor{prompt_of(9, 600, vocab), 4};
    std::vector<uint32_t> forked(donor.prompt.begin(), donor.prompt.begin() + 64);
    const std::vector<uint32_t> own = prompt_of(10, 36, vocab);
    forked.insert(forked.end(), own.begin(), own.end());
    as_on_fresh(make, tok, {donor}, Req{forked, 32}, 0, "on a device, a prompt sharing a block of another split's prompt");
    // A 500-token prompt sharing the first 448 tokens of the 600-token one takes the same split, and forks them.
    std::vector<uint32_t> longer(donor.prompt.begin(), donor.prompt.begin() + 448);
    const std::vector<uint32_t> tail = prompt_of(11, 52, vocab);
    longer.insert(longer.end(), tail.begin(), tail.end());
    as_on_fresh(make, tok, {donor}, Req{longer, 32}, 448, "on a device, a prompt sharing blocks of a prompt of its own split");
}

// `victim` given a stop string that ends it with its reply's token `at`, found from its reply alone after the `setup` requests.
Req stopping(const Make& make, const bpe::Tokenizer& tok, size_t pool, const std::vector<Req>& setup, Req victim, size_t at) {
    std::vector<std::vector<Req>> waves;
    for (const Req& s : setup) waves.push_back({s});
    waves.push_back({victim});
    auto model = make(pool, 0);
    victim.stop = stop_at(tok, ids_of(serve(*model, tok, 3, waves).back()), at);
    return victim;
}

// On 13 blocks uncapped A (40 tokens), uncapped B (60) and capped C (380 in all) leave 4 free; B takes its step of 3 blocks at 384 tokens, and A's step 20 passes later pauses B, whose unused headroom covers it, so B's donor stays.
// C ends 16 passes later and B takes its donor back whole, recomputing nothing, and its stop string ends it before either needs room again.
void take_back(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t pool = 13 * kBlock;
    const Req a{prompt_of(1, 40, vocab)}, c{prompt_of(3, 20, vocab), 360};
    const Req b = stopping(make, tok, pool, {}, Req{prompt_of(2, 60, vocab)}, 420);
    const auto s = alone_then_together(make, tok, pool, 0, 3, {}, {a, b, c}, "a paused request taking its donor back", true);
    require(s.pauses == 1 && s.taken_back == 1 && s.recomputed == 0,
            "a paused request whose donor stayed: " + std::to_string(s.pauses) + " pauses, " + std::to_string(s.taken_back) + " taken back, " +
            std::to_string(s.recomputed) + " rows recomputed, against 1, 1 and 0");
}

// A follow-up turn, which forks nothing of the previous turn's reply rows at its first admission, paused with its donor intact as B above is (14 blocks, the previous turn's donor going to its first growth step): it takes back its donor whole.
void take_back_follow_up(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t pool = 14 * kBlock;
    const Req first{prompt_of(5, 20, vocab), 200};
    auto model = make(pool, 0);
    std::vector<uint32_t> again = first.prompt;
    for (uint32_t id : ids_of(serve(*model, tok, 3, {{first}})[0])) again.push_back(id);
    const std::vector<uint32_t> more = prompt_of(6, 30, vocab);
    again.insert(again.end(), more.begin(), more.end());
    const Req a{prompt_of(1, 40, vocab)}, c{prompt_of(3, 20, vocab), 360};
    const Req b = stopping(make, tok, pool, {first}, Req{again}, 420);
    const auto s = alone_then_together(make, tok, pool, 0, 3, {first}, {a, b, c}, "a follow-up turn taking its donor back", true);
    require(s.pauses == 1 && s.taken_back == 1 && s.recomputed == 0,
            "a follow-up turn whose donor stayed: " + std::to_string(s.pauses) + " pauses, " + std::to_string(s.taken_back) + " taken back, " +
            std::to_string(s.recomputed) + " rows recomputed, against 1, 1 and 0");
}

// B and capped C fork the first block of the setup's 200-token prompt; on 14 blocks B's step at 512 takes the setup's donor and A's step at 384 pauses B near 532, as their passes fall, so once C ends only C's donor holds that block.
// B forks that block, computed as its own was, and recomputes the rest of a history past its step at 512 in their classes.
void partial_eviction(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t pool = 14 * kBlock;
    const Req setup{prompt_of(7, 200, vocab), 4};
    const auto after_shared = [&](uint32_t first, size_t n) {
        std::vector<uint32_t> p(setup.prompt.begin(), setup.prompt.begin() + kBlock);
        const std::vector<uint32_t> own = prompt_of(first, n, vocab);
        p.insert(p.end(), own.begin(), own.end());
        return p;
    };
    const Req a{prompt_of(1, 40, vocab)}, c{after_shared(3, 12), 380};
    const Req b = stopping(make, tok, pool, {setup}, Req{after_shared(2, 60)}, 420);
    const auto s = alone_then_together(make, tok, pool, 0, 3, {setup}, {a, b, c}, "a paused request whose donor went, part of its history kept", true);
    require(s.pauses == 1 && s.taken_back == 0 && s.recomputed > 512 - kBlock && s.recomputed < 640 - kBlock,
            "a paused request with part of its history kept: " + std::to_string(s.pauses) + " pauses, " + std::to_string(s.taken_back) + " taken back, " +
            std::to_string(s.recomputed) + " rows recomputed, against 1, 0 and between 384 and 512");
}

// A donor that matches a paused request's history by tokens further than by how it was computed: C's prompt is B's prompt and B's first 80 tokens alone, so C's donor holds B's generated rows 188 to 268 as prompt rows.
// Paused as in partial_eviction, B must fork only the first block, which both computed as the setup's prompt, and recompute the rest past 512.
void fork_within_class(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t pool = 14 * kBlock;
    const Req setup{prompt_of(7, 200, vocab), 4};
    std::vector<uint32_t> prompt(setup.prompt.begin(), setup.prompt.begin() + kBlock);
    const std::vector<uint32_t> own = prompt_of(2, 60, vocab);
    prompt.insert(prompt.end(), own.begin(), own.end());
    auto model = make(pool, 0);
    const std::vector<uint32_t> reply = ids_of(serve(*model, tok, 3, {{setup}, {Req{prompt}}}).back());
    Req b{prompt};
    b.stop = stop_at(tok, reply, 420);
    std::vector<uint32_t> longer = prompt;
    longer.insert(longer.end(), reply.begin(), reply.begin() + 80);
    const Req a{prompt_of(1, 40, vocab)}, c{longer, 370};
    const auto s = alone_then_together(make, tok, pool, 0, 3, {setup}, {a, b, c}, "a paused request beside a donor holding its reply as prompt rows", true);
    require(s.pauses == 1 && s.taken_back == 0 && s.recomputed > 512 - kBlock && s.recomputed < 640 - kBlock,
            "a paused request beside a donor holding its reply as prompt rows: " + std::to_string(s.pauses) + " pauses, " + std::to_string(s.taken_back) +
            " taken back, " + std::to_string(s.recomputed) + " rows recomputed, against 1, 0 and between 384 and 512");
}

// B paused as in take_back, its donor intact, and cancelled from the scheduler's thread at the first pass retired after the pause: it ends where it waits, taking nothing back, and A and C finish as they do alone.
void cancel_while_paused_donor(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t pool = 16 * kBlock;
    const Req a{prompt_of(1, 40, vocab)}, b{prompt_of(2, 60, vocab)}, c{prompt_of(3, 20, vocab), 700};
    std::vector<Reply> alone;
    for (const Req& r : {a, c}) {
        auto model = make(pool, 0);
        alone.push_back(serve(*model, tok, 3, {{r}})[0]);
    }
    auto model = make(pool, 0);
    {
        server::Scheduler sched(*model, tok, 3, 64);
        std::vector<std::shared_ptr<server::Request>> h;
        for (const Req& r : {a, b, c}) h.push_back(sched.submit(r.prompt, params_of(r)));
        std::atomic<bool> cancelled{false};
        sched.on_retire = [&](const server::Scheduler::Retired&) {
            if (cancelled.load() || !sched.stats().pauses) return;
            h[1]->cancel();
            cancelled.store(true);
        };
        std::thread runner([&] { sched.run(); });
        try {
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
            while (!cancelled.load()) {
                require(std::chrono::steady_clock::now() < until, "a paused request cancelled: nothing paused in 60 seconds");
                std::this_thread::yield();
            }
            same(alone[0], drain(*h[0]), "beside a paused request cancelled, the uncapped request");
            same(alone[1], drain(*h[2]), "beside a paused request cancelled, the capped request");
            server::Request::Token t;
            while (h[1]->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id) {}
            require(h[1]->finish() == "cancel", "a paused request cancelled ended with " + h[1]->finish());
            const auto s = sched.stats();
            require(s.pauses == 1 && s.taken_back == 0 && s.active == 0 && s.queued == 0,
                    "a paused request cancelled: " + std::to_string(s.pauses) + " pauses, " + std::to_string(s.taken_back) + " taken back, " +
                    std::to_string(s.active) + " active and " + std::to_string(s.queued) + " queued, against 1, 0, 0 and 0");
            ledger(s, *model, "after a paused request with its donor was cancelled");
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(model->kv_used_bytes() == 0, "a pool holds blocks once the scheduler has stopped, after a paused request was cancelled");
}

// On a split of `stages` CPUs, a request cancelled from inside a stage of its pass, at the last device's tenth submission, is in flight until a later round retires that pass.
// It ends then with its history kept as a donor, which a request repeating its prompt forks, and once the scheduler has stopped the whole pool is free.
void cancelled_in_flight(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab, size_t stages) {
    const std::string what = "a request cancelled in flight on " + std::to_string(stages) + " CPUs";
    const std::vector<std::shared_ptr<Hooked>> devices = hooked(stages);
    auto model = on(weights, [&devices] { return std::vector<backend::BackendPtr>(devices.begin(), devices.end()); })(1024, 0);
    const Req v{prompt_of(1, 130, vocab), 300}, f{prompt_of(1, 130, vocab), 4};
    std::shared_ptr<server::Request> hv;
    size_t submits = 0;
    {
        server::Scheduler sched(*model, tok, 3, 64);
        hv = sched.submit(v.prompt, params_of(v));
        devices.back()->hook = [&submits, &hv] { if (++submits == 10) hv->cancel(); };
        std::thread runner([&] { sched.run(); });
        try {
            size_t got = 0;
            server::Request::Token t;
            server::Request::Next next;
            while ((next = hv->next(t, server::Request::Clock::now() + std::chrono::seconds(120))) == server::Request::Next::id) ++got;
            require(next == server::Request::Next::end && hv->finish() == "cancel" && got < 300,
                    what + ": it ended with " + hv->finish() + " after " + std::to_string(got) + " tokens, against cancel before 300");
            const Reply forked = drain(*sched.submit(f.prompt, params_of(f)));
            const auto s = sched.stats();
            require(forked.size() == 4 && s.prefix_hits == 1 && s.prefix_tokens == kBlock,
                    what + ": a request repeating its prompt gave " + std::to_string(forked.size()) + " tokens and reused " + std::to_string(s.prefix_tokens) +
                    ", against 4 and " + std::to_string(kBlock));
            ledger(s, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    devices.back()->hook = nullptr;
    whole_pool_free(*model, 1024, vocab, what);
}

// On `stages` CPUs, a stop from inside the first stage of a pass, at the first device's sixth submission, finds the pass in flight.
// The scheduler abandons it before it releases the request, which ends cancelled, and the whole pool is free while the request's handle still holds its sequence.
void stopped_in_flight(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab, size_t stages) {
    const std::string what = "a stop with a pass in flight on " + std::to_string(stages) + " CPU" + (stages == 1 ? "" : "s");
    const std::vector<std::shared_ptr<Hooked>> devices = hooked(stages);
    auto model = on(weights, [&devices] { return std::vector<backend::BackendPtr>(devices.begin(), devices.end()); })(1024, 0);
    const Req v{prompt_of(1, 130, vocab), 300};
    std::shared_ptr<server::Request> hv;
    {
        server::Scheduler sched(*model, tok, 3, 64);
        hv = sched.submit(v.prompt, params_of(v));
        size_t submits = 0;
        devices.front()->hook = [&submits, &sched] { if (++submits == 6) sched.stop(); };
        std::thread runner([&] { sched.run(); });
        runner.join();
        devices.front()->hook = nullptr;
        server::Request::Token t;
        while (hv->next(t, server::Request::Clock::now() + std::chrono::seconds(10)) == server::Request::Next::id) {}
        require(hv->finish() == "cancel", what + ": the request ended with " + hv->finish());
        const auto s = sched.stats();
        require(s.active == 0 && s.queued == 0 && s.paused == 0 && s.donors == 0, what + ": requests or donors were left once it stopped");
        for (size_t p = 0; p < s.reserved.size(); ++p) require(s.reserved[p] == 0, what + ": the ledger holds blocks once it stopped");
    }
    whole_pool_free(*model, 1024, vocab, what);
}

// Every request submitted before the scheduler starts, so its first admission takes them in order and their prompts share its first pass.
std::vector<Reply> started_together(infer::Model& model, const bpe::Tokenizer& tok, size_t max_seqs, const std::vector<Req>& reqs,
                                    server::Scheduler::Stats& stats) {
    server::Scheduler sched(model, tok, max_seqs, 64);
    std::vector<std::shared_ptr<server::Request>> handles;
    for (const Req& r : reqs) handles.push_back(sched.submit(r.prompt, params_of(r)));
    std::thread runner([&] { sched.run(); });
    std::vector<Reply> replies;
    try {
        for (auto& h : handles) replies.push_back(drain(*h));
        stats = sched.stats();
        ledger(stats, model, "after requests started together");
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    return replies;
}

// A resumed request that cannot grow waits for room rather than being paused again, since only requests admitted after it give room up for it.
// On 16 blocks A's growth pauses B, B takes its donor back once A ends at its stop string, and B's next step at 768 tokens finds the room held by capped K and by L, which started beside it and ends 15 passes later.
void resumed_short_of_room(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t pool = 16 * kBlock;
    const Req a = stopping(make, tok, pool, {}, Req{prompt_of(1, 20, vocab)}, 380);
    const Req b = stopping(make, tok, pool, {}, Req{prompt_of(2, 120, vocab)}, 800);
    const Req k{prompt_of(3, 20, vocab), 700}, l{prompt_of(4, 20, vocab), 300};
    const std::vector<Req> reqs = {a, b, k, l};
    std::vector<Reply> alone;
    for (const Req& r : reqs) {
        auto model = make(pool, 0);
        alone.push_back(serve(*model, tok, 3, {{r}})[0]);
    }
    auto model = make(pool, 0);
    server::Scheduler::Stats s;
    const std::vector<Reply> together = started_together(*model, tok, 3, reqs, s);
    for (size_t i = 0; i < reqs.size(); ++i) same(alone[i], together[i], "beside a resumed request short of room, request " + std::to_string(i));
    require(s.pauses == 1 && s.taken_back == 1 && s.recomputed == 0 && s.stalls > 0,
            "a resumed request short of room for its own growth: " + std::to_string(s.pauses) + " pauses, " + std::to_string(s.taken_back) +
            " taken back, " + std::to_string(s.recomputed) + " rows recomputed and " + std::to_string(s.stalls) + " passes sat out, against 1, 1, 0 and some");
}

// A request that cannot grow sits out passes for longer than a block while a capped request holds the room it needs, and nothing is admitted meanwhile.
// On 10 blocks A, E (128 tokens and 300) and D (138 and 600) start as in the case above, so A's step at 384 tokens waits for D's end, and capped F, submitted from the scheduler's thread at the first stall, starts only after it.
void stall_holds_room(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t pool = 10 * kBlock;
    const Req a{prompt_of(1, 40, vocab)}, e{prompt_of(3, 128, vocab), 300}, d{prompt_of(4, 138, vocab), 600}, f{prompt_of(5, 10, vocab), 20};
    std::vector<Reply> alone;
    for (const Req& r : {a, e, d, f}) {
        auto model = make(pool, 0);
        alone.push_back(serve(*model, tok, 3, {{r}})[0]);
    }
    auto model = make(pool, 0);
    server::Scheduler sched(*model, tok, 3, 64);
    std::vector<std::shared_ptr<server::Request>> h;
    for (const Req& r : {a, e, d}) h.push_back(sched.submit(r.prompt, params_of(r)));
    std::atomic<bool> submitted{false};
    sched.on_retire = [&](const server::Scheduler::Retired&) {
        if (submitted.load() || !sched.stats().stalls) return;
        h.push_back(sched.submit(f.prompt, params_of(f)));
        submitted.store(true);
    };
    std::thread runner([&] { sched.run(); });
    try {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (!submitted.load()) {
            require(std::chrono::steady_clock::now() < until, "a request short of room: nothing sat out a pass in 60 seconds");
            std::this_thread::yield();
        }
        server::Request::Token t;
        require(h[3]->next(t, server::Request::Clock::now() + std::chrono::seconds(120)) == server::Request::Next::id, "a request submitted during a stall gave nothing");
        require(h[2]->finish() == "length", "a request submitted while another sat out passes started before the capped request holding its room ended");
        Reply late = {t};
        for (const auto& rest : drain(*h[3])) late.push_back(rest);
        same(alone[3], late, "a request submitted during a stall");
        for (size_t i = 0; i < 3; ++i) same(alone[i], drain(*h[i]), "beside a stall, request " + std::to_string(i));
        const auto s = sched.stats();
        require(s.stalls > kBlock && s.pauses == 0, "a stall held by a capped request: " + std::to_string(s.stalls) + " passes sat out and " +
                std::to_string(s.pauses) + " pauses, against more than a block and 0");
        ledger(s, *model, "after a stall");
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
}

// A request that cannot grow beside an older one still reading its prompt leaves the pass to that prompt, which reads as though no reply waited: whole ubatches, not the slice a reply's gap allows.
// Capped X and uncapped Y fill 7 blocks, so Y's step waits for X's end, and until the first stall the last stage prices a chunk at many replies' passes, so the replies go alone after one (docs/TESTS.md, Native tests).
void stalled_beside_prompt(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a request that cannot grow beside a prompt still read";
    const size_t pool = 7 * kBlock;
    constexpr int kWide = 64;
    const Req x{prompt_of(1, 400, vocab), 4}, y{prompt_of(2, kBlock, vocab)};
    std::vector<Reply> alone;
    for (const Req& r : {x, y}) {
        auto model = on(weights, [] { return cpus(4); })(pool, kWide);
        alone.push_back(serve(*model, tok, 2, {{r}})[0]);
    }
    const std::vector<std::shared_ptr<Hooked>> devices = hooked(4);
    auto model = on(weights, [&devices] { return std::vector<backend::BackendPtr>(devices.begin(), devices.end()); })(pool, kWide);
    server::Scheduler::Stats s;
    size_t read_alone = 0, cut = 0;   // X's slices read while Y sat out, and those shorter than a ubatch with rows left
    {
        server::Scheduler sched(*model, tok, 2, 64, 1);
        std::atomic<bool> slow{true};
        devices.back()->hook = [&] {
            if (slow.load() && sched.stats().stalls) slow.store(false);
        };
        // Until the first stall a chunk is priced at 200 replies' passes, which the replies are then owed alone (ReplyDebt), so X's prompt is still read as Y stalls.
        sched.stage_ms = [&slow](size_t stage, const server::PassWork& w) { return (w.decode_rows ? 1.0 : 0.0) + (w.chunks.empty() ? 0.0 : stage == 3 && slow.load() ? 800.0 : 1.0); };
        // X is alone in a pass once Y decodes only where Y sits it out.
        bool replying = false;
        size_t passes = 0;
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            const server::Request* other = nullptr;
            size_t from = 0, rows = 0;
            bool stepped = false;
            for (size_t e = 0; e < t.requests.size(); ++e) {
                if (t.requests[e]->prompt_tokens() == x.prompt.size()) other = t.requests[e], from = t.from[e], rows = t.rows[e];
                else stepped = true, replying = replying || t.from[e] >= y.prompt.size();
            }
            // A chunk formed before the one ahead of it is priced owes nothing, and X's prompt would be read before Y stalls.
            await_prices(sched, ++passes);
            if (!other || stepped || !replying || from >= x.prompt.size()) return;
            ++read_alone;
            cut += rows < std::min((size_t)kWide, x.prompt.size() - from);
        };
        // Both submitted before the scheduler starts, so X is admitted first.
        std::vector<std::shared_ptr<server::Request>> h;
        for (const Req& r : {x, y}) h.push_back(sched.submit(r.prompt, params_of(r)));
        std::thread runner([&] { sched.run(); });
        try {
            for (size_t i = 0; i < h.size(); ++i) same(alone[i], drain(*h[i]), what + ", request " + std::to_string(i));
            s = sched.stats();
        } catch (...) {
            sched.stop();
            runner.join();
            devices.back()->hook = nullptr;
            throw;
        }
        sched.stop();
        runner.join();
    }
    devices.back()->hook = nullptr;
    require(s.stalls > 0 && s.pauses == 0, what + ": " + std::to_string(s.stalls) + " passes sat out and " + std::to_string(s.pauses) + " pauses, against some and 0");
    require(read_alone > 0 && !cut, what + ": " + std::to_string(cut) + " of the " + std::to_string(read_alone) + " slices the prompt read while the reply sat out were cut as beside a reply");
}

// An older request's growth step that falls due in the iteration a newer request could first be admitted takes the room first.
// On 10 blocks uncapped A and capped E start together and capped D waits; E ends before A's step at 384 tokens falls due, and D fits only in the room that step needs, so D waits for A's stop rather than A sitting out D's reply.
void growth_before_admission(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t pool = 10 * kBlock;
    const Req a = stopping(make, tok, pool, {}, Req{prompt_of(1, 40, vocab)}, 500);
    const Req e{prompt_of(3, 128, vocab), 345}, d{prompt_of(4, 138, vocab), 600};
    const std::vector<Req> reqs = {a, e, d};
    std::vector<Reply> alone;
    for (const Req& r : reqs) {
        auto model = make(pool, 0);
        alone.push_back(serve(*model, tok, 3, {{r}})[0]);
    }
    auto model = make(pool, 0);
    server::Scheduler::Stats s;
    const std::vector<Reply> together = started_together(*model, tok, 3, reqs, s);
    for (size_t i = 0; i < reqs.size(); ++i) same(alone[i], together[i], "beside a growth step due at an admission, request " + std::to_string(i));
    require(s.stalls == 0, "a growth step due in the iteration a newer request could be admitted: the older request sat out " + std::to_string(s.stalls) +
            " passes, against 0");
}

// A paused request cancelled while its donor holds less than a block leaves no donor behind, since no fork can share one.
// On 8 blocks uncapped A and capped E start together and uncapped B waits for E's end; A's step at 384 tokens pauses B with its donor kept, and B is cancelled while it waits, so once A ends A's history is the one donor.
void cancelled_short_donor(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t pool = 8 * kBlock;
    const Req a = stopping(make, tok, pool, {}, Req{prompt_of(1, 40, vocab)}, 650);
    const Req e{prompt_of(3, 20, vocab), 300}, b{prompt_of(2, 10, vocab)};
    std::vector<Reply> alone;
    for (const Req& r : {a, e}) {
        auto model = make(pool, 0);
        alone.push_back(serve(*model, tok, 3, {{r}})[0]);
    }
    auto model = make(pool, 0);
    server::Scheduler sched(*model, tok, 3, 64);
    std::vector<std::shared_ptr<server::Request>> h;
    for (const Req& r : {a, e, b}) h.push_back(sched.submit(r.prompt, params_of(r)));
    // The cancel comes from the scheduler's own thread, as the first pass after the pause retires, so no round can admit the paused request between its pause and its cancel.
    std::atomic<bool> cancelled{false};
    sched.on_retire = [&](const server::Scheduler::Retired&) {
        if (cancelled.load() || !sched.stats().pauses) return;
        h[2]->cancel();
        cancelled.store(true);
    };
    std::thread runner([&] { sched.run(); });
    try {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (!cancelled.load()) {
            require(std::chrono::steady_clock::now() < until, "a paused request with a short donor: nothing paused in 60 seconds");
            std::this_thread::yield();
        }
        same(alone[0], drain(*h[0]), "beside a paused request with a short donor cancelled, the uncapped request");
        same(alone[1], drain(*h[1]), "beside a paused request with a short donor cancelled, the capped request");
        server::Request::Token t;
        while (h[2]->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id) {}
        require(h[2]->finish() == "cancel", "a paused request with a short donor cancelled ended with " + h[2]->finish());
        const auto s = sched.stats();
        require(s.pauses == 1 && s.taken_back == 0 && s.paused == 0 && s.donors == 1,
                "a paused request with a short donor cancelled: " + std::to_string(s.pauses) + " pauses, " + std::to_string(s.taken_back) + " taken back, " +
                std::to_string(s.paused) + " paused and " + std::to_string(s.donors) + " donors, against 1, 0, 0 and 1");
        ledger(s, *model, "after a paused request with a short donor was cancelled");
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
}

// An uncapped reply continued past the request limit on the history a cut keeps (docs/SERVER.md, A reply that reaches the context), beside a capped request waiting for the one seat.
// The next part takes the ended part's place in line, so it is admitted first, and then runs as any request does; it shares less than a block with the ended history, so it reads it all again.
void continued_by_age(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, const std::string& what) {
    const size_t pool = 8 * kBlock, limit = 4 * kBlock;
    const auto run = [&](infer::Model& model, const std::function<void(server::Scheduler&)>& body) {
        server::Scheduler sched(model, tok, 1, 64, 0, false, 0, nullptr, 0, true, {}, limit);
        std::thread runner([&] { sched.run(); });
        try {
            body(sched);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    };
    const auto alone = [&](const Req& r) {
        auto model = make(pool, 0);
        Reply out;
        run(*model, [&](server::Scheduler& sched) { out = drain(*sched.submit(r.prompt, params_of(r))); });
        return out;
    };
    const Req a{prompt_of(1, 40, vocab)}, b{prompt_of(2, 30, vocab), 20};
    const Reply first = alone(a), b_alone = alone(b);
    require(first.size() == limit - a.prompt.size(), what + ": the uncapped request gave " + std::to_string(first.size()) + " tokens before the limit");
    std::vector<uint32_t> history = a.prompt;
    for (const auto& t : first) history.push_back(t.id);
    const server::RowCut cut = server::cut_rows({}, history.size(), limit - limit / 8, limit / 2);
    std::vector<uint32_t> kept(history.begin(), history.begin() + (std::ptrdiff_t)cut.lead);
    kept.insert(kept.end(), history.begin() + (std::ptrdiff_t)cut.from, history.end());
    const Reply next_alone = alone(Req{kept});

    // A and B are queued before the scheduler runs, so B waits for A's seat from the start and the hook sees both handles.
    auto model = make(pool, 0);
    server::Scheduler sched(*model, tok, 1, 64, 0, false, 0, nullptr, 0, true, {}, limit);
    const std::shared_ptr<server::Request> ha = sched.submit(a.prompt, params_of(a)), hb = sched.submit(b.prompt, params_of(b));
    std::shared_ptr<server::Request> hc;
    std::atomic<bool> queued{false};
    std::mutex m;
    std::vector<const server::Request*> order;
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        std::lock_guard<std::mutex> lock(m);
        for (size_t e = 0; e < t.requests.size(); ++e) {
            if (std::find(order.begin(), order.end(), t.requests[e]) == order.end()) order.push_back(t.requests[e]);
            if (t.requests[e] == ha.get() && !queued.load() && t.from[e] + t.rows[e] + 2 >= limit) {
                hc = sched.carry_on(*ha, kept, std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), {}, {}, {});
                queued.store(true);
            }
        }
    };
    std::thread runner([&] { sched.run(); });
    try {
        same(first, drain(*ha), what + ", the part that ended");
        require(queued.load(), what + ": no next part was queued");
        same(next_alone, drain(*hc), what + ", the next part against its history alone");
        same(b_alone, drain(*hb), what + ", the capped request");
        std::lock_guard<std::mutex> lock(m);
        const auto at = [&](const server::Request* r) { return std::find(order.begin(), order.end(), r) - order.begin(); };
        require(order.size() == 3 && at(hc.get()) < at(hb.get()), what + ": the next part, older in line, was not admitted before the capped request submitted ahead of it");
        require(hc->reused() == 0, what + ": the next part forked " + std::to_string(hc->reused()) + " tokens of a history it shares less than a block with");
        ledger(sched.stats(), *model, what);
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
}

// A request refused room evicts no donor for it.
// On 8 blocks the setup leaves a donor of 2 blocks, N finds no room beside capped K even with it gone, and K ends holding less than a block, so N then starts beside the donor, which a prompt repeating the setup's still forks.
void refused_evicts_nothing(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t pool = 8 * kBlock;
    const Req setup{prompt_of(5, 200, vocab), 1};
    const Req k = stopping(make, tok, pool, {}, Req{prompt_of(1, 10, vocab), 600}, 60);
    const Req n{prompt_of(2, 10, vocab), 600};
    auto model = make(pool, 0);
    server::Scheduler sched(*model, tok, 3, 64);
    std::thread runner([&] { sched.run(); });
    try {
        drain(*sched.submit(setup.prompt, params_of(setup)));
        const auto hk = sched.submit(k.prompt, params_of(k)), hn = sched.submit(n.prompt, params_of(n));
        server::Request::Token t;
        require(hn->next(t, server::Request::Clock::now() + std::chrono::seconds(120)) == server::Request::Next::id, "a request refused room gave nothing");
        require(!hk->finish().empty(), "a request that finds no room beside a capped request started before that request ended");
        drain(*hk);
        drain(*hn);
        drain(*sched.submit(setup.prompt, params_of(Req{setup.prompt, 4})));
        const auto s = sched.stats();
        require(s.prefix_hits == 1 && s.prefix_tokens == kBlock,
                "a donor evicted for a request then refused: a prompt repeating it reused " + std::to_string(s.prefix_tokens) + " tokens against " +
                std::to_string(kBlock));
        ledger(s, *model, "after a request refused room");
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
}

// A request waiting for room asks the reuse question every round, and each round compares at most the two holders its answers name token by token, however many donors share its prompt (Stats::reuse_scans).
// On 16 blocks four requests of two blocks leave three donors (max_seqs 3) sharing N's first block, capped A holds 8 blocks for 900 tokens and N needs 10, so N waits about 900 rounds and then gives its reply on a fresh server.
void waiting_round_cost(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t pool = 16 * kBlock;
    const std::vector<uint32_t> shared = prompt_of(7, 200, vocab);
    std::vector<Req> setup;
    for (uint32_t k = 0; k < 4; ++k) {
        std::vector<uint32_t> p = shared;
        p.push_back(k + 1);
        setup.push_back(Req{p, 1});
    }
    const Req a{prompt_of(1, 10, vocab), 900};
    std::vector<uint32_t> np = shared;
    const std::vector<uint32_t> tail = prompt_of(3, 1000, vocab);
    np.insert(np.end(), tail.begin(), tail.end());
    const Req n{np, 10};
    const Reply alone = serve(*make(pool, 0), tok, 3, {{n}})[0];
    auto model = make(pool, 0);
    server::Scheduler sched(*model, tok, 3, 64);
    std::thread runner([&] { sched.run(); });
    try {
        for (const Req& r : setup) drain(*sched.submit(r.prompt, params_of(r)));
        const size_t before = sched.stats().reuse_scans;
        const auto ha = sched.submit(a.prompt, params_of(a)), hn = sched.submit(n.prompt, params_of(n));
        drain(*ha);
        same(alone, drain(*hn), "a request that waited for room beside three donors sharing its prompt");
        const size_t scans = sched.stats().reuse_scans - before;
        require(scans <= 3 * (size_t)(a.cap + n.cap) + 64,
                "a request waiting about " + std::to_string(a.cap) + " rounds for room compared " + std::to_string(scans) + " holders token by token, more than 3 a round");
        std::cout << "server-resume: a request waiting " << a.cap << " rounds for room beside three donors compared " << scans << " holders token by token" << std::endl;
        ledger(sched.stats(), *model, "after a request waited for room beside donors");
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
}

// The reuse question by hashes gives the token compare's kind, index and tokens on random holders, also with every block hashing to 0 and asked of a holder's own tokens.
// Prefixes, row classes and states end on and off block edges; some holders are passed over and some boundaries lack their rows.
void reuse_question_by_hashes() {
    static constexpr size_t bt = 16;
    std::mt19937_64 rng(20261102);
    const auto pick = [&](size_t n) { return (size_t)(rng() % n); };
    const auto row_class = [](size_t e) { return e <= 1 ? 0 : e <= 16 ? 1 : 2; };
    const auto alike = [&](const std::vector<server::RowClass>& a, const std::vector<server::RowClass>& b, size_t n) { return server::alike(a, b, n, row_class); };
    // Row classes over n positions: runs of random extents, their ends anywhere, mid-block included.
    const auto classes_of = [&](size_t n) {
        std::vector<server::RowClass> c;
        for (size_t at = 0; at < n;) {
            const size_t end = std::min(n, at + 1 + pick(3 * bt));
            c.push_back({end, std::vector<size_t>{1, 8, 16, 64}[pick(4)], {}});
            at = end;
        }
        return c;
    };
    size_t fell_back = 0, answered = 0;
    for (int trial = 0; trial < 3000; ++trial) {
        const size_t len = bt * (2 + pick(12)) + pick(bt);
        std::vector<uint32_t> base(len);
        for (uint32_t& t : base) t = (uint32_t)pick(5);
        // A holder or the question: base's tokens up to a random point, on a block edge or not, then tokens of its own.
        const auto derived = [&]() {
            const size_t keep = pick(2) ? bt * pick(len / bt + 1) : pick(len + 1);
            std::vector<uint32_t> t(base.begin(), base.begin() + (std::ptrdiff_t)keep);
            const size_t more = pick(3 * bt);
            for (size_t k = 0; k < more; ++k) t.push_back(5 + (uint32_t)pick(3));
            return t;
        };
        const std::vector<server::RowClass> shared = classes_of(len + 4 * bt);
        const auto classes_for = [&](size_t n) {
            if (pick(3)) return shared;
            return classes_of(n);
        };
        std::deque<server::HeldTokens> held;
        std::deque<std::vector<server::RowClass>> cls;
        std::vector<server::ReuseHolder> holders;
        std::vector<char> rows;
        const size_t counts[3] = {pick(5), pick(5), pick(6)};
        const server::Served::Kind kinds[3] = {server::Served::Kind::donor, server::Served::Kind::host, server::Served::Kind::bound};
        for (size_t k = 0; k < 3; ++k)
            for (size_t i = 0; i < counts[k]; ++i) {
                held.emplace_back(derived());
                cls.push_back(classes_for(held.back().size()));
                const size_t n = held.back().size();
                const size_t on_hand = pick(4) ? n : pick(n + 1);
                std::optional<size_t> kept;
                if (pick(4)) kept = pick(2) ? bt * pick(on_hand / bt + 1) : pick(on_hand + 1);
                holders.push_back({kinds[k], i, &held.back(), on_hand, &cls.back(), kept, pick(6) == 0});
                if (kinds[k] == server::Served::Kind::bound) rows.push_back(pick(4) != 0);
            }
        const std::vector<uint32_t> asked = derived();
        const std::vector<server::RowClass> own = classes_for(asked.size());
        const bool state = pick(3) == 0;
        std::atomic<size_t> scans{0};
        const auto common = [](const server::HeldTokens& a, const server::HeldTokens& b) { return server::common_prefix(a.data(), b.data(), std::min(a.size(), b.size())); };
        const auto blocks = [](const server::HeldTokens& t) -> const std::vector<uint64_t>& { return t.blocks(bt); };
        const auto has_rows = [&](size_t i) { return rows.at(i) != 0; };
        const auto same = [&](const server::Served& a, const server::Served& b, const std::string& what) {
            require(a.kind == b.kind && a.index == b.index && a.tokens == b.tokens,
                    "the reuse question " + what + " gave kind " + std::to_string((int)a.kind) + " index " + std::to_string(a.index) + " tokens " + std::to_string(a.tokens) +
                        " against the token compare's kind " + std::to_string((int)b.kind) + " index " + std::to_string(b.index) + " tokens " + std::to_string(b.tokens) +
                        " (trial " + std::to_string(trial) + ")");
        };
        const server::ReuseAsked q{asked.data(), asked.size(), nullptr, &own, nullptr, state};
        const server::Served exact = server::reuse_answer(q, holders, bt, true, scans, alike, common, blocks, has_rows);
        answered += exact.kind != server::Served::Kind::none;
        same(server::reuse_answer(q, holders, bt, false, scans, alike, common, blocks, has_rows), exact, "by hashes");
        const std::vector<uint64_t> hashes = server::block_hashes(asked.data(), asked.size(), bt);
        server::ReuseAsked given = q;
        given.hashes = hashes.data();
        same(server::reuse_answer(given, holders, bt, false, scans, alike, common, blocks, has_rows), exact, "by hashes made once");
        // Every block hashing to 0: each holder seems to share all it holds, and the token compare must still give the answer.
        const std::vector<uint64_t> zeros(asked.size() / bt + len + 8 * bt, 0);
        const auto zero_blocks = [&](const server::HeldTokens&) -> const std::vector<uint64_t>& { return zeros; };
        server::ReuseAsked colliding = q;
        colliding.hashes = zeros.data();
        const size_t before = scans.load();
        same(server::reuse_answer(colliding, holders, bt, false, scans, alike, common, zero_blocks, has_rows), exact, "with every block hashing to 0");
        fell_back += scans.load() - before > 1;
        // The question asked of a holder's own tokens, compared by what pairs share.
        const server::HeldTokens mine(asked);
        server::ReuseAsked own_tokens = q;
        own_tokens.held = &mine;
        same(server::reuse_answer(own_tokens, holders, bt, false, scans, alike, common, blocks, has_rows), exact, "of a holder's own tokens");
    }
    require(answered > 1000 && fell_back > 100, "the reuse question's trials answered " + std::to_string(answered) + " and fell back " + std::to_string(fell_back) + " times, too few to test");
    std::cout << "server-resume: the reuse question by hashes gave the token compare's answer in 3000 trials, " << answered << " answered and " << fell_back << " falling back on colliding hashes" << std::endl;
}

// The pair memo follows a donor trimmed shorter (Cache::trim), which decides Cache::holds and so a boundary's rank.
// Past its cap it keeps the live holders' pairs and drops the rest.
void pair_memo() {
    std::atomic<size_t> scans{0};
    server::PairMemo memo;
    std::vector<uint32_t> t(256);
    for (size_t k = 0; k < t.size(); ++k) t[k] = (uint32_t)k;
    server::HeldTokens bound(std::vector<uint32_t>(t.begin(), t.begin() + 128)), donor(t);
    std::vector<uint64_t> live{bound.generation(), donor.generation()};
    const auto live_of = [&] { return live; };
    require(memo.common(bound, donor, scans, live_of) == 128, "a donor holding a boundary's tokens shares all of them");
    donor.resize(64);
    live = {bound.generation(), donor.generation()};
    require(memo.common(bound, donor, scans, live_of) == 64, "a donor trimmed to 64 tokens still shares 128 with a boundary in the pair memo");
    donor.assign(t.begin(), t.begin() + 200);
    live = {bound.generation(), donor.generation()};
    require(memo.common(bound, donor, scans, live_of) == 128, "a donor given its tokens again shares the boundary's 128");
    // Many dead pairs beside the live one: the live pair is never compared again, and the memo stays within twice its least cap.
    const size_t scans_live = scans.load();
    for (size_t k = 0; k < 20000; ++k) {
        server::HeldTokens gone(std::vector<uint32_t>(t.begin(), t.begin() + 32));
        require(memo.common(gone, donor, scans, live_of) == 32, "a short holder shares its 32 tokens");
        require(memo.common(bound, donor, scans, live_of) == 128, "the live pair's 128 shared tokens");
    }
    require(scans.load() - scans_live == 20000, "the live pair was compared again " + std::to_string(scans.load() - scans_live - 20000) + " times past the memo's cap");
    require(memo.size() <= 8192, "the pair memo holds " + std::to_string(memo.size()) + " pairs, dead ones not dropped");
    std::cout << "server-resume: the pair memo follows a trimmed donor and keeps its live pair past its cap, holding " << memo.size() << " pairs" << std::endl;
}

// A prompt's hashes, made once, find the openings it begins with among 63 of equal or mixed lengths, where a compare of tokens and images finds them.
// The one it begins with is the oldest, the newest or none, and one image's digest or place is another in some.
void openings() {
    constexpr size_t bt = 16;
    std::mt19937 rng(17);
    const auto pick = [&](size_t n) { return (size_t)(rng() % n); };
    size_t hits = 0, misses = 0, repeats = 0;
    for (size_t trial = 0; trial < 600; ++trial) {
        const bool equal = trial % 2 == 0;
        const size_t at = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 62 : 63, length = 1 + pick(5 * bt);
        std::vector<uint32_t> asked(length + pick(2 * bt));
        for (uint32_t& t : asked) t = (uint32_t)pick(1000);
        std::vector<infer::MediaRun> media(1);
        media[0].first = pick(length), media[0].rows = 2, media[0].digest.fill(7);
        const std::vector<uint64_t> hashes = server::block_hashes(asked.data(), asked.size(), bt);
        std::vector<server::Opening> kept;
        for (size_t k = 0; k < 63; ++k) {
            const size_t n = equal || k == at ? length : 1 + pick(8 * bt);
            std::vector<uint32_t> t = asked;
            t.resize(std::max(t.size(), n), 1);
            std::vector<infer::MediaRun> m = media;
            if (k != at) switch (pick(4)) {
                case 0: t[0] ^= 1; break;
                case 1: t[n - 1] ^= 1; break;
                case 2: m[0].digest[31] ^= 1; break;
                default: m[0].first += 1; break;
            }
            kept.push_back(server::Opening::of(t, n, m, bt));
            const bool want = n <= asked.size() && std::equal(t.begin(), t.begin() + (std::ptrdiff_t)n, asked.begin()) && server::same_images(m, media, n);
            require(kept.back().begins(asked, hashes, media, bt) == want, "an opening of " + std::to_string(n) + " rows was " + (want ? "not found" : "found") + " in a prompt of " + std::to_string(asked.size()) + " (trial " + std::to_string(trial) + ")");
            require(k != at || want, "the opening a prompt begins with is not one by its tokens");
            ++(want ? hits : misses);
        }
        // The same request again replaces its own opening and no other.
        const server::Opening again = server::Opening::of(asked, length, media, bt);
        for (size_t k = 0; k < kept.size(); ++k) {
            const bool same = again.same(kept[k]);
            require(same == (kept[k].rows == length && kept[k].begins(asked, hashes, media, bt)), "an opening's compare with another gave what its tokens do not");
            repeats += same;
        }
    }
    // Two images, the second beginning at the last row of the opening or right behind it, with its own digest or another: only an image within the opening counts.
    const std::vector<uint32_t> text(40, 3);
    const std::vector<uint64_t> text_hashes = server::block_hashes(text.data(), text.size(), bt);
    const auto shown = [](size_t second, uint8_t digest) {
        std::vector<infer::MediaRun> m(2);
        m[0].first = 4, m[0].rows = 2, m[0].digest.fill(1);
        m[1].first = second, m[1].rows = 2, m[1].digest.fill(digest);
        return m;
    };
    const auto found = [&](size_t second, uint8_t digest) { return server::Opening::of(text, 20, shown(second, 2), bt).begins(text, text_hashes, shown(second, digest), bt); };
    require(found(19, 2), "an opening was not found by its own two images");
    require(!found(19, 3), "an opening was found though the image at its last row is another");
    require(found(20, 3), "an image behind an opening kept it from being found");
    require(!server::Opening::of(text, 20, shown(19, 2), bt).begins(text, text_hashes, {shown(19, 2)[0]}, bt), "an opening of two images was found in a prompt with the first alone");
    require(hits >= 400 && misses > 10000 && repeats >= 400, "the openings' trials hit " + std::to_string(hits) + ", missed " + std::to_string(misses) + " and repeated " + std::to_string(repeats) + " times, too few to test");
    std::cout << "server-resume: a prompt's hashes made once found the " << hits << " openings of 37800 it begins with" << std::endl;
}

// Paused requests wait apart from the queue, so they do not fill the queue --max-queue bounds: with a queue of one, A's growth pauses B as in three_uncapped and a request submitted meanwhile is queued, not refused.
// The scheduler's own thread submits B inside A's first pass and C inside the first pass that finds B paused, so the case follows from the blocks alone and not from when the test's thread runs.
void paused_outside_queue(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::vector<std::shared_ptr<Hooked>> devices = hooked(1);
    auto model = on(weights, [&devices] { return std::vector<backend::BackendPtr>(devices.begin(), devices.end()); })(1024, 0);
    {
        server::Scheduler sched(*model, tok, 3, 1);
        const std::shared_ptr<server::Request> a = sched.submit(prompt_of(1, 40, vocab), params_of(Req{}));
        std::shared_ptr<server::Request> b, c;
        std::atomic<int> submitted{0};   // 1 once B is submitted, 2 once C is, 3 once C was refused
        devices[0]->hook = [&] {
            const int s = submitted.load();
            if (s == 0) {
                b = sched.submit(prompt_of(2, 9, vocab), params_of(Req{}));
                submitted.store(1);
            } else if (s == 1 && sched.stats().paused > 0) {
                try {
                    c = sched.submit(prompt_of(3, 10, vocab), params_of(Req{{}, 4}));
                    submitted.store(2);
                } catch (const server::QueueFull&) {
                    submitted.store(3);
                }
            }
        };
        std::thread runner([&] { sched.run(); });
        try {
            // Only a hang guard: C is submitted once B is paused, whenever this thread runs.
            const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(60);
            while (submitted.load() < 2) {
                require(std::chrono::steady_clock::now() < limit, "paused requests and the queue: nothing paused in 60 seconds");
                std::this_thread::yield();
            }
            require(submitted.load() == 2, "a request submitted while another was paused was refused as though the queue were full");
            // New requests wait until no request is paused, so the queued one starts only once B has resumed.
            server::Request::Token t;
            require(c->next(t, server::Request::Clock::now() + std::chrono::seconds(120)) == server::Request::Next::id, "a request queued while another was paused gave nothing");
            require(sched.stats().paused == 0, "a request queued while another was paused started before the paused request resumed");
            for (const auto& r : {a, b, c}) drain(*r);
            require(sched.stats().pauses == 1, "paused requests and the queue: " + std::to_string(sched.stats().pauses) + " pauses, against one");
        } catch (...) {
            sched.stop();
            runner.join();
            devices[0]->hook = nullptr;
            throw;
        }
        sched.stop();
        runner.join();
    }
    devices[0]->hook = nullptr;
}

// A paused request whose client leaves ends where it waits, and once the scheduler stops every pool is empty again.
// The three requests are cancelled from the scheduler's thread at the first pass retired after a pause, none having ended, so each must end cancelled.
void cancelled_while_paused(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    auto model = make(1024, 0);
    {
        server::Scheduler sched(*model, tok, 3, 64);
        std::vector<std::shared_ptr<server::Request>> handles;
        for (uint32_t first : {1u, 2u, 3u}) handles.push_back(sched.submit(prompt_of(first, 9 + first, vocab), params_of(Req{})));
        std::atomic<bool> cancelled{false};
        sched.on_retire = [&](const server::Scheduler::Retired&) {
            if (cancelled.load() || !sched.stats().pauses) return;
            for (auto& h : handles) h->cancel();
            cancelled.store(true);
        };
        std::thread runner([&] { sched.run(); });
        try {
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
            while (!cancelled.load()) {
                require(std::chrono::steady_clock::now() < until, "a cancelled request: nothing paused in 60 seconds");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            for (auto& h : handles) {
                server::Request::Token t;
                while (h->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id) {}
                require(h->finish() == "cancel", "a cancelled request ended with " + h->finish());
            }
            const auto s = sched.stats();
            require(s.active == 0 && s.queued == 0, "cancelled requests left active or queued");
            ledger(s, *model, "after paused requests were cancelled");
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(model->kv_used_bytes() == 0, "a pool holds blocks once the scheduler has stopped");
}

// A model whose layers keep a recurrent state keeps no donor, so every resume recomputes its request's history from its start, and nothing is forked or taken back.
void no_donors(const server::Scheduler::Stats& s, const std::string& what) {
    require(s.donors == 0 && s.taken_back == 0 && s.prefix_hits == 0, what + ": " + std::to_string(s.donors) + " donors, " + std::to_string(s.taken_back) +
            " taken back and " + std::to_string(s.prefix_hits) + " prefixes reused, against none");
}

// `n` capped requests at once on `model`, each of which must run whole: with the scheduler's max_seqs at the model's state slots, every slot is free.
void every_slot_free(infer::Model& model, const bpe::Tokenizer& tok, uint32_t vocab, size_t n, const std::string& what) {
    std::vector<Req> reqs;
    for (uint32_t i = 0; i < n; ++i) reqs.push_back({prompt_of(20 + i, 30, vocab), 40});
    const std::vector<Reply> got = serve(model, tok, n, {reqs});
    for (size_t i = 0; i < n; ++i) require(got[i].size() == 40, what + ": request " + std::to_string(i) + " on the recycled slots gave " + std::to_string(got[i].size()) + " tokens");
}

// The hybrid model: requests paused and resumed give their replies alone on one CPU and over a two-CPU split with passes in flight, a follow-up turn recomputes its history, and cancels and stops leave every block and state slot free.
// With checkpoint slots (docs/SPECULATIVE.md, section 2) a finished request keeps its state at its prompt's last whole block for a follow-up to fork, and a paused request keeps its whole history as its checkpoint.
void hybrid_checkpoints(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab) {
    const auto follow_up_of = [&](const Make& make, const Req& first) {
        auto model = make(1024, 0);
        std::vector<uint32_t> again = first.prompt;
        for (uint32_t id : ids_of(serve(*model, tok, 3, {{first}})[0])) again.push_back(id);
        const std::vector<uint32_t> more = prompt_of(6, 30, vocab);
        again.insert(again.end(), more.begin(), more.end());
        return Req{again, 32};
    };
    const Make kept = on(weights, [] { return cpus(1); }, 3, 3);
    const Req a{prompt_of(5, 300, vocab), 40}, b{prompt_of(7, 300, vocab), 40};
    as_on_fresh(kept, tok, {a}, follow_up_of(kept, a), 2 * kBlock, "a hybrid model's follow-up turn from its checkpoint");
    const Make split = on(weights, [] { return cpus(2); }, 3, 3);
    as_on_fresh(split, tok, {a}, follow_up_of(split, a), 2 * kBlock, "a hybrid model's follow-up turn from its checkpoint over a two-CPU split");
    const Make one_slot = on(weights, [] { return cpus(1); }, 3, 1);
    as_on_fresh(one_slot, tok, {a, b}, follow_up_of(one_slot, a), 0, "a hybrid model's older conversation, its checkpoint taken by a newer one");
    as_on_fresh(one_slot, tok, {a, b}, follow_up_of(one_slot, b), 2 * kBlock, "a hybrid model's newer conversation, one checkpoint slot");
    take_back(kept, tok, vocab);
    // A donor parked at its checkpoint holds none of the live slots admission counts on: with one, the same prompt again forks it and runs, and with three, three requests at once beside the donor each find their slot.
    {
        auto model = on(weights, [] { return cpus(1); }, 1, 1)(1024, 0);
        server::Scheduler::Stats stats;
        const std::vector<Reply> r = serve(*model, tok, 1, {{a}, {a}}, &stats);
        same(r[0], r[1], "a hybrid model's repeated prompt with one live slot");
        require(stats.prefix_tokens == 2 * kBlock, "a hybrid model's repeated prompt with one live slot reused " + std::to_string(stats.prefix_tokens) + " tokens");
    }
    {
        const std::vector<Req> three = {{prompt_of(1, 40, vocab), 64}, {prompt_of(2, 9, vocab), 64}, {prompt_of(3, 23, vocab), 64}};
        auto model = kept(1024, 0);
        const std::vector<Reply> r = serve(*model, tok, 3, {{a}, three});
        for (size_t i = 0; i < three.size(); ++i) {
            auto fresh = kept(1024, 0);
            same(serve(*fresh, tok, 3, {{three[i]}})[0], r[1 + i], "a hybrid model's request beside a donor, " + std::to_string(i));
        }
    }
}

// Message boundaries (docs/SPECULATIVE.md, section 2, Host tier): a hybrid model with three checkpoint slots and a host tier, six turns each read again, each job's donor superseding the one before, every state kept, room allowing.
// A 2000-token request then evicts every donor, and an edit of turn 2 and a regenerated turn 6 fork the boundaries and give their replies on a fresh model; `whole`, where given, is how many boundaries the six turns leave in host memory.
void message_boundaries(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, const std::string& what, size_t host = (size_t)1 << 30,
                        const server::DiskOptions& disk = {}, size_t whole = 0) {
    // Under a disk tier its prompts read in passes of 16 rows, which measure no prompt rate, so its requests wait for their reads however fast the model computes.
    const int ub = disk.bytes ? 16 : 0;
    auto model = make(2048, ub);
    std::vector<std::vector<uint32_t>> prompts, nexts;
    Reply edit_reply, regen_reply;
    std::vector<uint32_t> edit;
    size_t edit_reused = 0, regen_reused = 0;
    server::Scheduler::Stats after_turns, after_long, stats;
    {
        server::Scheduler sched(*model, tok, 3, 64, 0, false, host, nullptr, 0, false, disk);
        std::thread runner([&] { sched.run(); });
        try {
            // The disk tier writes nothing until the model file's digest is known and its store made, which a slow runner reaches only after the turns would have ended.
            if (disk.bytes) within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
            std::vector<uint32_t> prompt = prompt_of(5, 300, vocab);
            for (size_t turn = 1; turn <= 6; ++turn) {
                prompts.push_back(prompt);
                const auto h = sched.submit(prompt, params_of(Req{prompt, 100}));
                std::vector<uint32_t> next = prompt;
                for (uint32_t id : ids_of(drain(*h))) next.push_back(id);
                next.push_back(1);
                next.push_back(2);
                nexts.push_back(next);
                sched.follow(h, next, true);
                within_a_minute([&] { return sched.stats().reprefills >= turn; }, what + ": reply " + std::to_string(turn) + " read again");
                // Under a disk tier each turn's writes end before the next turn, so what reaches the disk does not hang on how fast the turns come.
                if (disk.bytes) within_disk_wait([&] { return !sched.stats().disk_in_flight; }, what + ": turn " + std::to_string(turn) + "'s writes ended");
                prompt = next;
                const std::vector<uint32_t> tail = prompt_of(10 + (int)turn, 50, vocab);
                prompt.insert(prompt.end(), tail.begin(), tail.end());
            }
            after_turns = sched.stats();
            const std::vector<uint32_t> long_prompt = prompt_of(9, 2000, vocab);
            drain(*sched.submit(long_prompt, params_of(Req{long_prompt, 40})));
            if (disk.bytes) within_disk_wait([&] { return !sched.stats().disk_in_flight; }, what + ": the disk tier's writes ended");
            after_long = sched.stats();
            edit = nexts[0];
            const std::vector<uint32_t> other = prompt_of(30, 50, vocab);
            edit.insert(edit.end(), other.begin(), other.end());
            const auto e = sched.submit(edit, params_of(Req{edit, 32}));
            edit_reply = drain(*e);
            edit_reused = e->reused();
            const auto g = sched.submit(prompts[5], params_of(Req{prompts[5], 32}));
            regen_reply = drain(*g);
            regen_reused = g->reused();
            stats = sched.stats();
            ledger(stats, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    // The 2000-token request is one message, so it keeps a boundary of its own kTailTokens before its end beside the turns' six.
    require(disk.bytes || after_long.boundaries == 7, what + ": " + std::to_string(after_long.boundaries) + " boundaries in host memory, against 7");
    require(!whole || after_turns.boundaries == whole,
            what + ": the turns left " + std::to_string(after_turns.boundaries) + " boundaries in host memory, against " + std::to_string(whole));
    require(!disk.bytes || whole || (stats.disk_hits >= 1 && stats.disk_errors == 0), what + ": " + std::to_string(stats.disk_hits) + " entries read back from disk");
    const size_t first = nexts[0].size() / kBlock * kBlock, newest = nexts[4].size() / kBlock * kBlock;
    // Under a small host tier beside a disk tier, a boundary room takes mid-write hangs on until the writer reaches it, so a request may fork an earlier boundary than the one before its message.
    const auto forked = [&](size_t reused, size_t most) { return disk.bytes && !whole ? reused && reused <= most && reused % kBlock == 0 : reused == most; };
    require(forked(edit_reused, first), what + ": the edit of turn 2 reused " + std::to_string(edit_reused) + " tokens, against " + std::to_string(first));
    require(forked(regen_reused, newest), what + ": the regenerated turn 6 reused " + std::to_string(regen_reused) + " tokens, against " + std::to_string(newest));
    // Under a disk tier a request may also fork a boundary read back where the history it would fork has left memory.
    require(disk.bytes ? stats.boundary_hits >= 2 : stats.boundary_hits == 2, what + ": " + std::to_string(stats.boundary_hits) + " requests forked a boundary, against 2");
    auto fresh = make(2048, ub);
    same(serve(*fresh, tok, 3, {{Req{edit, 32}}})[0], edit_reply, what + ", the edit of turn 2");
    fresh = make(2048, ub);
    same(serve(*fresh, tok, 3, {{Req{prompts[5], 32}}})[0], regen_reply, what + ", the regenerated turn 6");
}

// A boundary kept where a request's prompt passes its last user message's start (docs/SPECULATIVE.md, section 2, Host tier): a regenerate given that start keeps a boundary at the whole block below it beside its prompt-end checkpoint.
// An edit of the same message then forks that boundary with the regenerate's blocks and gives its reply on a fresh model, while without the start the regenerate keeps no boundary and the edit forks nothing.
void edit_after_regenerate(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::vector<uint32_t> before = prompt_of(5, 300, vocab);
    std::vector<uint32_t> regen = before, edit = before;
    const std::vector<uint32_t> message = prompt_of(6, 200, vocab), other = prompt_of(7, 50, vocab);
    regen.insert(regen.end(), message.begin(), message.end());
    edit.insert(edit.end(), other.begin(), other.end());
    for (const bool known : {true, false}) {
        const std::string what = std::string("an edit after a regenerate, ") + (known ? "the message's start given" : "no start given");
        auto model = make(2048, 0);
        Reply reply;
        size_t reused = 0;
        server::Scheduler::Stats stats;
        {
            server::Scheduler sched(*model, tok, 3, 64, 0, false, (size_t)1 << 30);
            std::thread runner([&] { sched.run(); });
            try {
                const size_t start = known ? before.size() : 0;
                drain(*sched.submit(regen, params_of(Req{regen, 32}), regen.size(), start));
                const auto e = sched.submit(edit, params_of(Req{edit, 32}), edit.size(), start);
                reply = drain(*e);
                reused = e->reused();
                stats = sched.stats();
                ledger(stats, *model, what);
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
        }
        const size_t want = known ? before.size() / kBlock * kBlock : 0;
        require(reused == want, what + ": the edit reused " + std::to_string(reused) + " tokens, against " + std::to_string(want));
        require(stats.boundary_hits == (known ? 1u : 0u), what + ": " + std::to_string(stats.boundary_hits) + " requests forked a boundary");
        auto fresh = make(2048, 0);
        same(serve(*fresh, tok, 3, {{Req{edit, 32}}})[0], reply, what + ", the edit");
    }
    // A message that starts in its prompt's last whole block, where the request's own checkpoint sits, keeps its boundary too, so the state outlives the request's donor.
    const std::string what = "a short last message";
    auto model = make(2048, 0);
    server::Scheduler::Stats stats;
    {
        server::Scheduler sched(*model, tok, 3, 64, 0, false, (size_t)1 << 30);
        std::thread runner([&] { sched.run(); });
        try {
            drain(*sched.submit(edit, params_of(Req{edit, 32}), edit.size(), before.size()));
            stats = sched.stats();
            ledger(stats, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(stats.boundaries == 1, what + ": " + std::to_string(stats.boundaries) + " boundaries kept where the message starts, against 1");
}

// A long message whose question changes (docs/SERVER.md, the host tier): one user message of a 1640-token text and a 60-token question, then the same text with another question.
// The first keeps a boundary kTailTokens before its prompt's end, as its message starts at the conversation's start and its own checkpoint sits inside the question, so the second forks it and gives its reply on a fresh model.
void edit_tail_of_message(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::vector<uint32_t> text = prompt_of(8, 1640, vocab), first_q = prompt_of(9, 60, vocab), second_q = prompt_of(10, 60, vocab);
    std::vector<uint32_t> first = text, second = text;
    first.insert(first.end(), first_q.begin(), first_q.end());
    second.insert(second.end(), second_q.begin(), second_q.end());
    const std::string what = "a long message whose question changes";
    auto model = make(2048, 2048);
    Reply reply;
    size_t reused = 0;
    server::Scheduler::Stats stats;
    {
        server::Scheduler sched(*model, tok, 3, 64, 0, false, (size_t)1 << 30);
        std::thread runner([&] { sched.run(); });
        try {
            drain(*sched.submit(first, params_of(Req{first, 32}), first.size(), 0));
            // The prompt keeps two states, its tail boundary and its checkpoint, in the one pass its rows fit in.
            const uint64_t passes = sched.stats().prompt_passes;
            require(passes == 1, what + ": the first prompt was read in " + std::to_string(passes) + " passes, against 1");
            const auto e = sched.submit(second, params_of(Req{second, 32}), second.size(), 0);
            reply = drain(*e);
            reused = e->reused();
            stats = sched.stats();
            ledger(stats, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    const size_t want = (first.size() - server::kTailTokens) / kBlock * kBlock;
    require(reused == want, what + ": the second question reused " + std::to_string(reused) + " tokens, against " + std::to_string(want));
    require(stats.boundary_hits == 1, what + ": " + std::to_string(stats.boundary_hits) + " requests forked a boundary, against 1");
    auto fresh = make(2048, 0);
    same(serve(*fresh, tok, 3, {{Req{second, 32}}})[0], reply, what + ", the second question");
}

// Requests through one scheduler over a host tier of `slabs`, a history's copy and a state of this model taking one each.
struct Tier {
    const std::string what;
    const Make& make;
    const bpe::Tokenizer& tok;
    const uint32_t vocab;
    const size_t seats;
    std::unique_ptr<infer::Model> model = make(8192, 2048);
    server::Scheduler sched;
    std::thread runner{[this] { sched.run(); }};
    int seed = 40;
    std::vector<uint32_t> asked;
    Reply reply;

    Tier(std::string w, const Make& mk, const bpe::Tokenizer& t, uint32_t v, size_t n, size_t slabs, const server::DiskOptions& disk = {}) : what(std::move(w)), make(mk), tok(t), vocab(v), seats(n), sched(*model, t, n, 64, 0, false, slabs * ((size_t)64 << 20), nullptr, 0, false, disk) {}
    ~Tier() {
        sched.stop();
        runner.join();
    }
    // `ids` and `n` new ones after them.
    std::vector<uint32_t> with(std::vector<uint32_t> ids, size_t n) {
        const std::vector<uint32_t> more = prompt_of(seed++, n, vocab);
        ids.insert(ids.end(), more.begin(), more.end());
        return ids;
    }
    std::shared_ptr<server::Request> submit(const std::vector<uint32_t>& ids, size_t message = 0, int most = 8) { return sched.submit(ids, params_of(Req{ids, most}), ids.size(), message); }
    // `ids` asked for and answered, its last message starting at `message`; the rows it reused.
    size_t ask(const std::vector<uint32_t>& ids, size_t message = 0) {
        const auto h = submit(ids, message);
        asked = ids;
        reply = drain(*h);
        return h->reused();
    }
    // A turn of the conversation `ids`, its reply read again by a job with a guess of the next turn after it; `ids` is then what the job read, and the rows the turn reused are given.
    size_t turn(std::vector<uint32_t>& ids, size_t text, size_t message = 0) {
        ids = with(ids, text);
        const auto h = submit(ids, message);
        asked = ids;
        reply = drain(*h);
        const std::vector<uint32_t> said = ids_of(reply);
        ids.insert(ids.end(), said.begin(), said.end());
        ids = with(ids, kBlock);
        const size_t before = sched.stats().reprefills;
        sched.follow(h, ids, true);
        within_a_minute([&] { return sched.stats().reprefills > before; }, what + ": the reply read again");
        return h->reused();
    }
    void at_least(size_t got, size_t want, const std::string& who) const { require(got >= want, what + ": " + who + " reused " + std::to_string(got) + " tokens, against at least " + std::to_string(want)); }
    // The last reply is the one a server with nothing kept gives, and the ledger holds.
    void done() {
        ledger(sched.stats(), *model, what);
        auto fresh = make(8192, 0);
        same(serve(*fresh, tok, seats, {{Req{asked, 8}}})[0], reply, what + ", the last reply");
    }
};

// A follow-up turn that parts from the ids its conversation's job read forks the state the turn before kept at its prompt's end, whose donor the job's took the one place of.
void parted_from_job(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    Tier t("a turn parting from its job's ids", make, tok, vocab, 1, 16);
    std::vector<uint32_t> read;
    t.turn(read, 1700);
    const std::vector<uint32_t> first(read.begin(), read.begin() + 1700);
    t.at_least(t.ask(t.with(first, 300)), (first.size() - 1) / kBlock * kBlock, "the turn");
    t.done();
}

// How the job of parted_from_paused_job stands to the turn's donor: it gives way and starts again from the donor's copy, it keeps its seat, or it does so having forked the turn itself while its reply was written.
enum class Paused { gives, stays, early };

// The same where the turn's donor left the devices, copied whole, before its job had read a row: a reply keeps the job paused while other prompts come and end.
// With two seats the job gives way for each prompt's seat, the way for a checkpoint slot being the same park_job and not run here; with three it keeps its seat and its own hold of the state.
void parted_from_paused_job(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, Paused how) {
    const bool gives = how == Paused::gives, early = how == Paused::early;
    std::mutex handles;
    std::vector<uint32_t> first;
    std::shared_ptr<server::Request> h;
    size_t passes = 0;
    bool beside = false;   // the job was admitted while the turn still ran
    Tier t(gives ? "a turn parting from the ids of a job that gave way" : early ? "a turn parting from the ids of a job admitted before the turn ended" : "a turn parting from the ids of a job that outlived the turn's donor", make, tok, vocab, gives ? 2 : 3, 6);
    const auto moves = [&](server::Move m) { return t.sched.stats().moves[(size_t)m]; };
    // Set before anything is submitted, so no pass has asked for it: the turn's 20th pass gives the job the ids so far, whose whole blocks are the prompt's.
    if (early)
        t.sched.on_retire = [&](const server::Scheduler::Retired& p) {
            std::lock_guard<std::mutex> lock(handles);
            if (!h || std::find(p.requests.begin(), p.requests.end(), h.get()) == p.requests.end()) return;
            if (++passes == 20) t.sched.follow(h, first, false);
            beside = beside || t.sched.stats().moves[(size_t)server::Move::job_started] == 1;
        };
    // Under one block, so the reply that keeps the job paused holds no state.
    const auto running = t.submit(t.with({}, 40), 0, 1900);
    first = t.with({}, 900);
    {
        std::lock_guard<std::mutex> lock(handles);
        h = t.submit(first, 0, early ? 200 : 8);
    }
    std::vector<uint32_t> read = first;
    for (uint32_t id : ids_of(drain(*h))) read.push_back(id);
    {
        std::lock_guard<std::mutex> lock(handles);
        require(beside == early, t.what + ": the job was not admitted while the turn ran, so the case was not exercised");
    }
    read = t.with(read, 2 * kBlock);
    t.sched.follow(h, read, true);
    within_a_minute([&] { return moves(server::Move::job_started) == 1; }, t.what + ": the job started");
    for (int k = 0; k < 3; ++k) t.ask(t.with({}, 700));
    const size_t gave = moves(server::Move::job_gave_way), copied = moves(server::Move::to_host);
    require(t.sched.stats().reprefill_rows == 0, t.what + ": the job read on while the reply ran, so the case was not exercised");
    require(gives ? gave > 0 : gave == 0, t.what + ": the job gave way " + std::to_string(gave) + " times");
    require(copied > 0, t.what + ": the turn's donor was not copied to host memory, so the case was not exercised");
    drain(*running);
    within_a_minute([&] { return t.sched.stats().reprefills == 1; }, t.what + ": the reply read again");
    const size_t promoted = moves(server::Move::promoted);
    require(promoted == (gives ? 1u : 0u), t.what + ": the job started again from " + std::to_string(promoted) + " copies");
    // The copies' room fills, so the superseded copy goes.
    for (int k = 0; k < 4; ++k) t.ask(t.with({}, 700));
    t.at_least(t.ask(t.with(first, 300)), (first.size() - 1) / kBlock * kBlock, "the turn");
    t.done();
}

// A conversation's only copy outlives the states another writes over a full tier, its message's start among them.
void states_leave_the_only_copy(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    Tier t("a conversation's copy beside another's states", make, tok, vocab, 1, 4);
    std::vector<uint32_t> a, b;
    for (std::vector<uint32_t>* c : {&a, &b}) {
        t.turn(*c, 700, 300);
        t.turn(*c, 100);
    }
    const size_t held = (a.size() - 1) / kBlock * kBlock;
    t.at_least(t.turn(a, 100), held, "its next turn");
    t.done();
}

// More conversations than the states' room holds states of keep a message's start each while the tier has room.
void starts_past_the_states_room(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    Tier t("four messages' starts, a room for two states", make, tok, vocab, 1, 16);
    std::vector<std::vector<uint32_t>> before;
    for (int k = 0; k < 4; ++k) {
        before.push_back(t.with({}, 300));
        t.ask(t.with(before.back(), 400), 300);
    }
    for (size_t k = 0; k < before.size(); ++k) t.at_least(t.ask(t.with(before[k], 400), 300), 300 / kBlock * kBlock, "message " + std::to_string(k) + " written anew");
    t.done();
}

// A message's start that newer ones pushed out of the states' room stands there again once its conversation returns, so the next copy in a full tier does not take it.
void start_comes_back(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    Tier t("a returned conversation's start", make, tok, vocab, 1, 6);
    const std::vector<uint32_t> before = t.with({}, 300);
    const size_t start = 300 / kBlock * kBlock;
    t.ask(t.with(before, 400), 300);
    for (int k = 0; k < 2; ++k) t.ask(t.with({}, 700), 300);
    t.at_least(t.ask(t.with(before, 400), 300), start, "its message written anew");
    t.ask(t.with({}, 700), 300);
    t.at_least(t.ask(t.with(before, 400), 300), start, "its message written anew after another's copy");
    t.done();
}

// Of a returned conversation's states past the states' room the one that costs the fewest rows goes for another's copy, so an edit at the dearer one forks it (`edit`).
// A conversation that never came back keeps its only copy, older than every state.
void cheapest_state_goes(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, bool edit) {
    Tier t(edit ? "an edit at a state past the states' room" : "a one-off copy beside states past the states' room", make, tok, vocab, 1, 7);
    const std::vector<uint32_t> once = t.with({}, 700);
    t.ask(once);
    // Messages starting at blocks 6 and 12 fill the states' room; those at 16 and 18 stay past it.
    // Once the copies of the turns between are gone they lie four blocks and two above the state before each.
    std::vector<uint32_t> chat, dear;
    for (const size_t block : {6, 12, 16, 18}) {
        const std::vector<uint32_t> before = t.with(chat, block * kBlock + 40 - chat.size());
        if (block == 16) dear = before;
        chat = t.with(before, 160);
        t.ask(chat, before.size());
    }
    const auto moves = [&](server::Move m) { return t.sched.stats().moves[(size_t)m]; };
    const uint64_t kept = moves(server::Move::boundary_kept);
    require(kept == 4 && !moves(server::Move::boundary_dropped), "set-up: " + t.what + ": " + std::to_string(kept) + " message starts kept, against 4, or one gone before the tier was full");
    // The copies of the chat's earlier turns, whose rows its last one holds, go for the others' first, then one state.
    for (int k = 0; k < 10 && !moves(server::Move::boundary_dropped); ++k) t.ask(t.with({}, 700));
    require(moves(server::Move::boundary_dropped) == 1, "set-up: " + t.what + ": " + std::to_string(moves(server::Move::boundary_dropped)) + " states went for the copies, against 1");
    if (edit) t.at_least(t.ask(t.with(dear, 160), dear.size()), 16 * kBlock, "the edit");
    else t.at_least(t.ask(t.with(once, 100)), (once.size() - 1) / kBlock * kBlock, "its next turn");
    t.done();
}

// Conversations that share an opening and no state are told apart before they are compared from the start, so a new one beside many compares no more holders token by token than one beside few (Stats::reuse_scans).
void others_told_apart(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    Tier t("conversations that share an opening", make, tok, vocab, 1, 40);
    const std::vector<uint32_t> opening = t.with({}, 2 * kBlock);
    std::vector<size_t> scans;
    for (int k = 0; k < 9; ++k) {
        t.ask(t.with(opening, 700), 3 * kBlock + 40);
        scans.push_back(t.sched.stats().reuse_scans);
    }
    require(!t.sched.stats().moves[(size_t)server::Move::boundary_dropped], "set-up: " + t.what + ": a state went, so the tier held fewer than it was given");
    const size_t few = scans[4] - scans[1], many = scans[8] - scans[5];
    require(many <= few, t.what + ": three beside six or more compared " + std::to_string(many) + " holders token by token, against " + std::to_string(few) + " beside two to four");
    t.done();
}

// The start a running request wrote outlives an older conversation's as another request's start takes room in a full tier, though no donor holds its rows yet.
void running_start_stays(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    Tier t("a running request's message start beside another's", make, tok, vocab, 2, 4);
    for (int k = 0; k < 4; ++k) t.ask(t.with({}, 700), k == 3 ? 300 : 0);
    const std::vector<uint32_t> before = t.with({}, 300);
    const auto kept = [&] { return t.sched.stats().moves[(size_t)server::Move::boundary_kept]; };
    const uint64_t was = kept();
    const auto running = t.submit(t.with(before, 400), 300, 1500);
    within_a_minute([&] { return kept() > was; }, t.what + ": the running request's start kept");
    t.ask(t.with({}, 700), 300);
    require(t.sched.stats().active == 1, "set-up: " + t.what + ": the first request ended before the other's start was written");
    drain(*running);
    t.at_least(t.ask(t.with(before, 400), 300), 300 / kBlock * kBlock, "its message written anew");
    t.done();
}

// The start a running request wrote that newer ones pushed out of the states' room outlives older conversations' there as another's copy takes room, though no donor holds its rows yet.
// The older ones left after that make room for the copies of what follows.
void pushed_start_stays(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    Tier t("a running request's start past the states' room", make, tok, vocab, 2, 12);
    const auto moves = [&](server::Move m) { return t.sched.stats().moves[(size_t)m]; };
    for (int k = 0; k < 4; ++k) t.ask(t.with({}, 700), 300);
    const std::vector<uint32_t> before = t.with({}, 300);
    const uint64_t was = moves(server::Move::boundary_kept);
    const auto running = t.submit(t.with(before, 400), 300, 3000);
    within_a_minute([&] { return moves(server::Move::boundary_kept) > was; }, t.what + ": the running request's start kept");
    for (int k = 0; k < 2; ++k) t.ask(t.with({}, 700), 300);
    require(moves(server::Move::boundary_dropped) == 0, "set-up: " + t.what + ": a state went before the tier was full");
    for (int k = 0; k < 10 && !moves(server::Move::boundary_dropped); ++k) t.ask(t.with({}, 700));
    require(moves(server::Move::boundary_dropped) > 0, "set-up: " + t.what + ": no state went for a copy");
    require(t.sched.stats().active == 1, "set-up: " + t.what + ": the first request ended before the copies filled the tier");
    drain(*running);
    t.at_least(t.ask(t.with(before, 400), 300), 300 / kBlock * kBlock, "its message written anew");
    t.done();
}

// The start a running request forked outlives an older conversation's as another request's start takes room in a full tier, though the donor it was forked from and that donor's copy are gone.
void forked_start_stays(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    Tier t("a running request's forked start beside another's", make, tok, vocab, 2, 4);
    const size_t start = 300 / kBlock * kBlock;
    // The older conversation comes back, so its donor outlives the forked one.
    const std::vector<uint32_t> older = t.with({}, 300), before = t.with({}, 300);
    for (int k = 0; k < 2; ++k) t.ask(t.with(older, 400), 300);
    t.ask(t.with(before, 400), 300);
    const auto running = t.submit(t.with(before, 400), 300, 1500);
    within_a_minute([&] { return running->reused() > 0; }, t.what + ": the running request's fork");
    t.at_least(running->reused(), start, "set-up: the running request");
    for (int k = 0; k < 4; ++k) t.ask(t.with({}, 700), k == 3 ? 300 : 0);
    require(t.sched.stats().active == 1, "set-up: " + t.what + ": the first request ended before the other's start was written");
    drain(*running);
    t.at_least(t.ask(t.with(before, 400), 300), start, "its message written anew");
    t.done();
}

// A message that starts past what the next turn keeps of its prompt: the boundary at its start lies past the prompt's checkpoint, both within one slice, and an edit of the message continues from the state at its start.
void message_past_stable(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::vector<uint32_t> before = prompt_of(14, 600, vocab), message = prompt_of(15, 100, vocab), other = prompt_of(16, 50, vocab);
    std::vector<uint32_t> first = before, edit = before;
    first.insert(first.end(), message.begin(), message.end());
    edit.insert(edit.end(), other.begin(), other.end());
    const std::string what = "a message past its prompt's checkpoint";
    auto model = make(2048, 0);
    Reply reply;
    size_t reused = 0;
    server::Scheduler::Stats stats;
    {
        server::Scheduler sched(*model, tok, 3, 64, 0, false, (size_t)1 << 30);
        std::thread runner([&] { sched.run(); });
        try {
            drain(*sched.submit(first, params_of(Req{first, 32}), 300, before.size()));
            const auto e = sched.submit(edit, params_of(Req{edit, 32}), 300, before.size());
            reply = drain(*e);
            reused = e->reused();
            stats = sched.stats();
            ledger(stats, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    const size_t want = before.size() / kBlock * kBlock;
    require(reused == want, what + ": the edit reused " + std::to_string(reused) + " tokens, against " + std::to_string(want));
    auto fresh = make(2048, 0);
    same(serve(*fresh, tok, 3, {{Req{edit, 32}}})[0], reply, what + ", the edit");
}

// A tail boundary goes first until a request forks it: another conversation's message boundary takes the follow-up's own tail, not the boundary it forked.
void tail_boundary_goes_first(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::vector<uint32_t> text = prompt_of(8, 1640, vocab), first_q = prompt_of(9, 60, vocab), second_q = prompt_of(10, 188, vocab), third_q = prompt_of(12, 60, vocab);
    std::vector<uint32_t> first = text, second = text, third = text;
    first.insert(first.end(), first_q.begin(), first_q.end());
    second.insert(second.end(), second_q.begin(), second_q.end());
    third.insert(third.end(), third_q.begin(), third_q.end());
    const std::vector<uint32_t> other = prompt_of(11, 600, vocab);
    std::vector<uint32_t> other_edit(other.begin(), other.begin() + 300);
    const std::vector<uint32_t> edit_tail = prompt_of(13, 300, vocab);
    other_edit.insert(other_edit.end(), edit_tail.begin(), edit_tail.end());
    const std::string what = "a reused request's tail boundary beside a message boundary needing its room";
    auto model = make(2048, 0);
    size_t reused_second = 0, reused_third = 0, reused_edit = 0;
    server::Scheduler::Stats before, after;
    {
        server::Scheduler sched(*model, tok, 3, 64, 0, false, 3 * model->host_bytes(640, false));
        std::thread runner([&] { sched.run(); });
        try {
            drain(*sched.submit(first, params_of(Req{first, 8}), first.size(), 0));
            within_a_minute([&] { return sched.stats().boundaries == 1; }, what + ": the first tail boundary kept");
            const auto h2 = sched.submit(second, params_of(Req{second, 8}), second.size(), 0);
            drain(*h2);
            reused_second = h2->reused();
            within_a_minute([&] { return sched.stats().boundaries == 2; }, what + ": the follow-up's tail boundary kept");
            before = sched.stats();
            drain(*sched.submit(other, params_of(Req{other, 8}), other.size(), 300));
            const auto settled = [&](const server::Scheduler::Stats& st) { return st.moves[(size_t)server::Move::boundary_kept] + st.moves[(size_t)server::Move::boundary_not_kept]; };
            within_a_minute([&] { return settled(sched.stats()) > settled(before); }, what + ": the message boundary kept or refused");
            const auto he = sched.submit(other_edit, params_of(Req{other_edit, 8}), other_edit.size(), 300);
            drain(*he);
            reused_edit = he->reused();
            const auto h3 = sched.submit(third, params_of(Req{third, 8}), third.size(), 0);
            drain(*h3);
            reused_third = h3->reused();
            after = sched.stats();
            ledger(after, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    const size_t tail1 = (first.size() - server::kTailTokens) / kBlock * kBlock;
    require(reused_second == tail1, what + ": the follow-up reused " + std::to_string(reused_second) + " tokens, against " + std::to_string(tail1));
    require(reused_edit == 256, what + ": the other conversation's edit reused " + std::to_string(reused_edit) + " tokens, against its message boundary's 256");
    require(reused_third == tail1, what + ": the third question reused " + std::to_string(reused_third) + " tokens, against the forked tail boundary's " + std::to_string(tail1));
}

// Paused jobs hold every checkpoint slot, one each, their donors', while a reply runs on, and a prompt that asks for one state beside them has one job give way.
// With a host tier the state is a message boundary, which an edit of that message reuses, and the job starts again from its donor's copy; without one it is the prompt's checkpoint, and the job reads from its first row.
void state_beside_jobs(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, size_t jobs, bool host, const std::function<void()>& let = {}) {
    const std::vector<uint32_t> running = prompt_of(17, 40, vocab), other = prompt_of(19, 600, vocab), more = prompt_of(20, 300, vocab);
    std::vector<uint32_t> edit(other.begin(), other.begin() + 300);
    edit.insert(edit.end(), more.begin(), more.end());
    const std::string what = std::string(host ? "a message boundary" : "a checkpoint with no host tier") + " due beside " + (jobs == 1 ? "a paused job" : std::to_string(jobs) + " paused jobs") + (let ? ", copies to host memory held" : "");
    auto model = make(4096, 0);
    server::Scheduler::Stats before, after, end;
    size_t reused = 0;
    Reply reply;
    const auto count = [](const server::Scheduler::Stats& s, server::Move m) { return s.moves[(size_t)m]; };
    {
        server::Scheduler sched(*model, tok, 4, 64, 0, false, host ? (size_t)1 << 30 : 0);
        std::thread runner([&] { sched.run(); });
        try {
            // Under one block, so the reply that keeps the jobs paused holds no state of its own.
            const auto long_reply = sched.submit(running, params_of(Req{running, 2000}), running.size(), 0);
            for (size_t n = 0; n < jobs; ++n) {
                const std::vector<uint32_t> asked = prompt_of(18 + 10 * (uint32_t)n, 300, vocab), tail = prompt_of(21 + 10 * (uint32_t)n, 200, vocab);
                const auto h = sched.submit(asked, params_of(Req{asked, 8}), asked.size(), 0);
                std::vector<uint32_t> next = asked;
                for (uint32_t id : ids_of(drain(*h))) next.push_back(id);
                next.insert(next.end(), tail.begin(), tail.end());
                sched.follow(h, next, true);
                within_a_minute([&] { return count(sched.stats(), server::Move::job_started) == n + 1; }, what + ": job " + std::to_string(n + 1) + " started");
            }
            before = sched.stats();
            drain(*sched.submit(other, params_of(Req{other, 8}), other.size(), host ? 300 : 0));
            after = sched.stats();
            // Copies of a device that runs them beside its passes are held to here (HeldBeside), so the slot has to open before the job's has retired.
            if (let) let();
            require(after.reprefill_rows == 0 && after.jobs == jobs, what + ": a job read on while the reply ran, so nothing held the slots");
            drain(*long_reply);
            within_a_minute([&] { return sched.stats().jobs == 0; }, what + ": the jobs ended once the reply had");
            end = sched.stats();
            if (host) {
                const auto e = sched.submit(edit, params_of(Req{edit, 8}), edit.size(), 300);
                reply = drain(*e);
                reused = e->reused();
            }
            ledger(sched.stats(), *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    const size_t lost = count(after, server::Move::boundary_not_kept) - count(before, server::Move::boundary_not_kept);
    require(lost == 0, what + ": " + std::to_string(lost) + " boundaries were not kept, against 0");
    const size_t gave = count(after, server::Move::job_gave_way) - count(before, server::Move::job_gave_way);
    require(gave == 1, what + ": " + std::to_string(gave) + " jobs gave way, against 1");
    // A job that waits counts its whole ids as left; 256 rows of them are its donor's, which only a copy brings back.
    const size_t left = after.job_rows_left - (host ? 256 : 0);
    require(end.reprefill_rows == left, what + ": the jobs read " + std::to_string(end.reprefill_rows) + " rows, against " + std::to_string(left));
    if (!host) return;
    require(reused == 256, what + ": the edit reused " + std::to_string(reused) + " tokens, against the boundary's 256");
    auto fresh = make(4096, 0);
    same(serve(*fresh, tok, 4, {{Req{edit, 8}}})[0], reply, what + ", the edit");
}

// A running reply holds the one checkpoint slot, which it never gives, so a prompt beside it goes on without its checkpoint, and /v1/health counts that apart from a message boundary's (issue 3989).
// The move is looked up by its name there.
void checkpoint_without_slot(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::vector<uint32_t> first = prompt_of(17, 300, vocab), other = prompt_of(19, 300, vocab);
    const std::string what = "a checkpoint due while a running reply holds the one slot";
    auto model = make(4096, 0);
    server::Scheduler::Stats held, after;
    Reply reply;
    const auto count = [](const server::Scheduler::Stats& s, const std::string& name) {
        for (size_t m = 0; m < s.moves.size(); ++m)
            if (name == server::move_name((server::Move)m)) return (size_t)s.moves[m];
        return size_t(0);
    };
    {
        server::Scheduler sched(*model, tok, 4, 64, 0, false, (size_t)1 << 30);
        std::thread runner([&] { sched.run(); });
        try {
            const auto long_reply = sched.submit(first, params_of(Req{first, 1500}), first.size(), 0);
            within_a_minute([&] { return sched.stats().checkpoints == 1; }, what + ": the running reply's checkpoint");
            held = sched.stats();
            reply = drain(*sched.submit(other, params_of(Req{other, 8}), other.size(), 0));
            after = sched.stats();
            require(long_reply->finish().empty(), what + ": the long reply ended before the prompt beside it");
            drain(*long_reply);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(count(held, "checkpoint_not_kept") == 0 && count(after, "checkpoint_not_kept") == 1, what + ": " + std::to_string(count(held, "checkpoint_not_kept")) + " checkpoints counted as not kept before the prompt and " + std::to_string(count(after, "checkpoint_not_kept")) + " after it, against 0 and 1");
    require(count(after, "boundary_not_kept") == 0, what + ": " + std::to_string(count(after, "boundary_not_kept")) + " message boundaries counted as not kept, where none was asked for");
    auto fresh = make(4096, 0);
    same(serve(*fresh, tok, 4, {{Req{other, 8}}})[0], reply, what);
}

// Starts `jobs` jobs, each of a reply of 8 tokens to a prompt of 300, which a reply running on keeps paused, each with a checkpoint slot of its own.
void start_jobs(server::Scheduler& sched, uint32_t vocab, size_t jobs, const std::string& what) {
    for (size_t n = 0; n < jobs; ++n) {
        const std::vector<uint32_t> asked = prompt_of(18 + 10 * (uint32_t)n, 300, vocab), tail = prompt_of(21 + 10 * (uint32_t)n, 200, vocab);
        const auto h = sched.submit(asked, params_of(Req{asked, 8}), asked.size(), 0);
        std::vector<uint32_t> next = asked;
        for (uint32_t id : ids_of(drain(*h))) next.push_back(id);
        next.insert(next.end(), tail.begin(), tail.end());
        sched.follow(h, next, true);
        within_a_minute([&] { return sched.stats().moves[(size_t)server::Move::job_started] == n + 1; }, what + ": job " + std::to_string(n + 1) + " started");
    }
}

// Paused jobs hold the checkpoint slots while a reply runs on, a seat is free, and a chat's next turn takes its kept state back, one job alone giving way for its slot (issue 4173).
// The state is the chat's copy in host memory, or with `edit` a message boundary over the rows of its donor, which holds a slot beside the job's.
void copy_beside_jobs(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, size_t jobs, bool edit) {
    const std::vector<uint32_t> running = prompt_of(17, 40, vocab), chat = prompt_of(23, edit ? 600 : 300, vocab), more = prompt_of(24, 40, vocab);
    const std::string what = std::string(edit ? "an edit at a message boundary" : "a turn whose copy is in host memory") + " beside " + (jobs == 1 ? "a paused job" : std::to_string(jobs) + " paused jobs");
    auto model = make(4096, 0);
    server::Scheduler::Stats before, after;
    size_t reused = 0;
    std::vector<uint32_t> turn;
    Reply reply;
    const auto count = [](const server::Scheduler::Stats& s, server::Move m) { return s.moves[(size_t)m]; };
    {
        server::Scheduler sched(*model, tok, 4, 64, 0, false, (size_t)1 << 30);
        std::thread runner([&] { sched.run(); });
        try {
            // Under one block, so the reply that keeps the jobs paused holds no state of its own.
            const auto long_reply = sched.submit(running, params_of(Req{running, 2000}), running.size(), 0);
            const std::vector<uint32_t> said = ids_of(drain(*sched.submit(chat, params_of(Req{chat, 8}), chat.size(), edit ? 300 : 0)));
            start_jobs(sched, vocab, jobs, what);
            // Short enough that the turn has no further state to keep, which would ask for a slot of its own.
            turn.assign(chat.begin(), chat.begin() + 300);
            if (!edit) turn.insert(turn.end(), said.begin(), said.end());
            turn.insert(turn.end(), more.begin(), more.end());
            within_a_minute([&] { const auto s = sched.stats(); return s.active == 1 && s.jobs == jobs && s.checkpoints == jobs + (edit ? 1 : 0); }, what + ": every checkpoint slot held and a seat free");
            before = sched.stats();
            const auto asks = sched.submit(turn, params_of(Req{turn, 8}), turn.size(), edit ? 300 : 0);
            reply = drain(*asks);
            reused = asks->reused();
            after = sched.stats();
            require(after.reprefill_rows == 0, what + ": a job read on while the reply ran, so it was not paused");
            drain(*long_reply);
            within_a_minute([&] { return sched.stats().jobs == 0; }, what + ": the jobs ended once the reply had");
            ledger(sched.stats(), *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(reused == 256, what + ": it reused " + std::to_string(reused) + " tokens, against the kept state's 256");
    const size_t gave = count(after, server::Move::job_gave_way) - count(before, server::Move::job_gave_way), promoted = count(after, server::Move::promoted) - count(before, server::Move::promoted);
    require(gave == 1, what + ": " + std::to_string(gave) + " jobs gave way, against 1");
    require(promoted == (edit ? 0u : 1u), what + ": " + std::to_string(promoted) + " copies were promoted, against " + (edit ? "0" : "1"));
    auto fresh = make(4096, 0);
    same(serve(*fresh, tok, 4, {{Req{turn, 8}}})[0], reply, what);
}

// A job gives its checkpoint slot as a pass is formed, and the drop of its donor throws, with a host tier that no copy fits in, so the drop is told as a loss.
// The replies end with the error and every kept history goes, so the job reads from its first row, and a later prompt gets the reply it gets alone.
void slot_given_in_a_throw(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::vector<uint32_t> running = prompt_of(17, 40, vocab), asked = prompt_of(18, 300, vocab), tail = prompt_of(21, 200, vocab), other = prompt_of(19, 600, vocab);
    const std::string what = "a throw as a job gives its checkpoint slot";
    auto model = make(4096, 0);
    size_t ids = 0, rows = 0;   // the whole blocks of the job's ids, where a job ends, and the rows it read after the throw
    std::atomic<bool> armed{false}, thrown{false};
    Reply reply;
    {
        server::Scheduler sched(*model, tok, 4, 64, 0, false, 4096);
        sched.on_move = [&](const server::Scheduler::Moved& m) {
            if (!armed || thrown || m.kind != server::Move::not_to_host) return;
            thrown = true;
            throw std::runtime_error("planted: a donor whose drop fails");
        };
        std::thread runner([&] { sched.run(); });
        try {
            const auto long_reply = sched.submit(running, params_of(Req{running, 2000}), running.size(), 0);
            const auto h = sched.submit(asked, params_of(Req{asked, 8}), asked.size(), 0);
            std::vector<uint32_t> next = asked;
            for (uint32_t id : ids_of(drain(*h))) next.push_back(id);
            next.insert(next.end(), tail.begin(), tail.end());
            ids = next.size() / kBlock * kBlock;
            sched.follow(h, next, true);
            within_a_minute([&] { return sched.stats().moves[(size_t)server::Move::job_started] == 1; }, what + ": the job started");
            armed = true;
            const auto asks = sched.submit(other, params_of(Req{other, 8}), other.size(), 0);
            within_a_minute([&] { return !asks->finish().empty() && !long_reply->finish().empty(); }, what + ": both requests ended");
            require(thrown, what + ": no donor's drop threw, so the case was not exercised");
            require(asks->finish() == "error" && long_reply->finish() == "error", what + ": the requests ended with " + asks->finish() + " and " + long_reply->finish() + ", against error");
            within_a_minute([&] { return sched.stats().jobs == 0; }, what + ": the job ended once the replies had");
            rows = sched.stats().reprefill_rows;
            reply = drain(*sched.submit(other, params_of(Req{other, 8}), other.size(), 0));
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(rows == ids, what + ": the job read " + std::to_string(rows) + " rows, against the " + std::to_string(ids) + " from its first to its last whole block, so a kept history outlived the throw");
    auto fresh = make(4096, 0);
    same(serve(*fresh, tok, 4, {{Req{other, 8}}})[0], reply, what + ", the prompt after it");
}

// A paused job and, with `idle`, another chat's donor hold a checkpoint slot each, all there are, and a prompt reads beside a running reply in slices far under a ubatch.
// For one state to keep it takes the donor's slot, for two the job's as well, and cancelled before its first (`states` 0) it leaves every donor and job as they were.
void state_finds_its_slot(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, bool idle, size_t states) {
    const bool cancel = !states;
    const std::vector<uint32_t> running = prompt_of(17, 40, vocab), asked = prompt_of(18, 300, vocab), tail = prompt_of(21, 200, vocab), chat = prompt_of(23, 300, vocab);
    // The one to cancel has its state at 896, passes past its first slice.
    const std::vector<uint32_t> other = prompt_of(19, cancel ? 1000 : 600, vocab);
    const std::string what = std::string("a prompt ") + (cancel ? "cancelled before its state" : states == 1 ? "keeping one state" : "keeping two states") + " beside a paused job" + (idle ? " and an idle donor" : "");
    auto model = make(4096, 1024);
    server::Scheduler::Stats before, after;
    size_t rows = 0, reused = 0;   // the prompt's rows read, and its next turn's reused
    const auto count = [](const server::Scheduler::Stats& s, server::Move m) { return s.moves[(size_t)m]; };
    {
        server::Scheduler sched(*model, tok, 4, 64, 0, false, (size_t)1 << 30);
        std::mutex m;
        bool counting = false;                       // under m: the paused job reads none, so every prompt row is the prompt's
        std::shared_ptr<server::Request> leaving;    // under m, the prompt to cancel
        std::condition_variable named;               // `leaving` is there
        // Every pass with prompt rows costs far more than the reply's gap, so a prompt beside it reads the smallest slice.
        sched.stage_ms = [&](size_t, const server::PassWork& w) {
            std::lock_guard<std::mutex> lk(m);
            if (counting) rows += w.chunk_rows();
            return (w.decode_rows ? 20.0 : 0.0) + (w.chunks.empty() ? 0.0 : 100.0 + double(w.chunk_rows()));
        };
        // The prompt to cancel is cancelled as its first pass retires, on the scheduler thread, which waits for the handle: no thread that runs late lets it read on to its state.
        if (cancel)
            sched.on_retire = [&](const server::Scheduler::Retired& t) {
                if (std::none_of(t.requests.begin(), t.requests.end(), [&](const server::Request* r) { return r->prompt_tokens() == other.size(); })) return;
                std::unique_lock<std::mutex> lk(m);
                named.wait(lk, [&] { return leaving != nullptr; });
                leaving->cancel();
            };
        std::thread runner([&] { sched.run(); });
        try {
            const auto long_reply = sched.submit(running, params_of(Req{running, 2000}), running.size(), 0);
            const auto h = sched.submit(asked, params_of(Req{asked, 8}), asked.size(), 0);
            std::vector<uint32_t> next = asked;
            for (uint32_t id : ids_of(drain(*h))) next.push_back(id);
            next.insert(next.end(), tail.begin(), tail.end());
            sched.follow(h, next, true);
            within_a_minute([&] { return count(sched.stats(), server::Move::job_started) == 1; }, what + ": the job started");
            if (idle) drain(*sched.submit(chat, params_of(Req{chat, 8}), chat.size(), 0));
            within_a_minute([&] { const auto s = sched.stats(); return s.active == 1 && s.checkpoints == (idle ? 2u : 1u); }, what + ": every checkpoint slot held");
            before = sched.stats();
            {
                std::lock_guard<std::mutex> lk(m);
                counting = true;
            }
            const auto read = sched.submit(other, params_of(Req{other, 8}), other.size(), cancel ? 900 : states == 1 ? 0 : 300);
            if (cancel) {
                std::lock_guard<std::mutex> lk(m);
                leaving = read;
                named.notify_one();
            }
            const Reply said = collect(*read);
            require(read->finish() == (cancel ? "cancel" : "length"), what + ": it ended with " + read->finish());
            within_a_minute([&] { return sched.stats().active == 1; }, what + ": the prompt left");
            after = sched.stats();
            require(after.reprefill_rows == 0, what + ": the job read on while the reply ran, so it was not paused");
            if (!cancel) {
                std::vector<uint32_t> turn = other;
                for (uint32_t id : ids_of(said)) turn.push_back(id);
                turn.insert(turn.end(), tail.begin(), tail.end());
                const auto again = sched.submit(turn, params_of(Req{turn, 8}), turn.size(), 0);
                drain(*again);
                reused = again->reused();
            }
            long_reply->cancel();
            collect(*long_reply);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    const auto moved = [&](server::Move k) { return count(after, k) - count(before, k); };
    // The donor's slot holds the boundary's state while the pass that keeps the checkpoint reads from it, so the second state needs a slot of its own.
    const size_t gave = moved(server::Move::job_gave_way), giving = states == 2 ? 1 : 0;
    require(cancel || reused == 512, what + ": its next turn reused " + std::to_string(reused) + " tokens, against the checkpoint's 512");
    require(gave == giving && after.jobs == 1, what + ": " + std::to_string(gave) + " jobs gave way, against " + std::to_string(giving) + ", and " + std::to_string(after.jobs) + " jobs are left, against 1");
    require(giving || after.job_rows_left == before.job_rows_left, what + ": " + std::to_string(after.job_rows_left) + " rows are left to read, against " + std::to_string(before.job_rows_left));
    if (cancel) {
        require(rows > 0 && rows < 896, what + ": it had read " + std::to_string(rows) + " rows, against 1 to 895, so the case was not exercised");
        require(moved(server::Move::to_host) == 0 && after.donors == before.donors, what + ": " + std::to_string(after.donors) + " donors are left, against " + std::to_string(before.donors) + ", and " + std::to_string(moved(server::Move::to_host)) + " went to host memory");
    } else {
        require(moved(server::Move::boundary_not_kept) == 0 && moved(server::Move::to_host) > 0, what + ": " + std::to_string(moved(server::Move::boundary_not_kept)) + " boundaries were not kept, against 0, and " + std::to_string(moved(server::Move::to_host)) + " donors went to host memory, against one or more");
    }
}

// A job the stats count as started stands among the jobs now in the same reading, until they count it as done.
// Three threads read them without a rest while one conversation after another is read again, so a reading falls between any two holds of the scheduler's lock.
void started_jobs_stand(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    constexpr size_t kTurns = 200;
    const std::string what = "a job counted as started";
    auto model = make(4096, 0);
    server::Scheduler sched(*model, tok, 4, 64);
    std::atomic<bool> over{false};
    std::atomic<size_t> missed{0}, seen{0};
    const auto count = [](const server::Scheduler::Stats& s, server::Move m) { return s.moves[(size_t)m]; };
    std::vector<std::thread> threads;
    threads.emplace_back([&] { sched.run(); });
    for (size_t t = 0; t < 3; ++t)
        threads.emplace_back([&] {
            while (!over) {
                const auto s = sched.stats();
                if (count(s, server::Move::job_started) == count(s, server::Move::job_done)) continue;
                ++seen;
                if (!s.jobs) ++missed;
            }
        });
    const auto end = [&] {
        over = true;
        sched.stop();
        for (std::thread& t : threads) t.join();
    };
    const std::vector<uint32_t> tail = prompt_of(5, 200, vocab);
    size_t turn = 0;
    try {
        while (turn < kTurns && !missed) {
            // The first two ids tell the conversations apart, so each is read from its start.
            std::vector<uint32_t> asked = prompt_of(uint32_t(turn % vocab), 140, vocab);
            asked[1] = uint32_t(turn / vocab);
            const auto h = sched.submit(asked, params_of(Req{asked, 2}), asked.size(), 0);
            std::vector<uint32_t> next = asked;
            for (uint32_t id : ids_of(drain(*h))) next.push_back(id);
            next.insert(next.end(), tail.begin(), tail.end());
            sched.follow(h, next, true);
            ++turn;
            within_a_minute([&] { return count(sched.stats(), server::Move::job_done) == turn; }, what + ": job " + std::to_string(turn) + " done");
        }
    } catch (...) {
        end();
        throw;
    }
    end();
    require(!missed, what + ": a reading at job " + std::to_string(turn) + " had it started, not done and no job now");
    require(seen > 0, what + ": no reading fell while a job ran, so the case was not exercised");
}

// Message boundaries whose copies fail: three turns on a hybrid model with three checkpoint slots and a host tier, each reply read again, an unrelated request, and an edit of turn 2 while the last job's donor is on the devices.
// Copies to host memory failing keep no boundary and no host copy, copies from it failing keep the boundaries and the edit reads its prompt from the start, and either way every reply is its reply alone and the ledger adds up.
void boundary_faults(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab, bool reads) {
    const std::string what = std::string("message boundaries, copies ") + (reads ? "to" : "from") + " host memory failing";
    std::shared_ptr<FailingCopies> failing;
    const Make make = on(weights, [&] {
        failing = std::make_shared<FailingCopies>();
        failing->set_threads(1);
        return std::vector<backend::BackendPtr>{failing};
    }, 3, 3);
    auto model = make(2048, 0);
    failing->fail_read = reads;
    failing->fail_write = !reads;
    std::vector<uint32_t> first, edit;
    Reply edit_reply;
    size_t edit_reused = 0;
    server::Scheduler::Stats stats;
    {
        server::Scheduler sched(*model, tok, 3, 64, 0, false, (size_t)1 << 30);
        std::thread runner([&] { sched.run(); });
        try {
            std::vector<uint32_t> prompt = prompt_of(5, 300, vocab);
            for (size_t turn = 1; turn <= 3; ++turn) {
                const auto h = sched.submit(prompt, params_of(Req{prompt, 100}));
                std::vector<uint32_t> next = prompt;
                for (uint32_t id : ids_of(drain(*h))) next.push_back(id);
                next.push_back(1);
                next.push_back(2);
                if (turn == 1) first = next;
                sched.follow(h, next, true);
                const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
                while (sched.stats().reprefills < turn) {
                    require(std::chrono::steady_clock::now() < until, what + ": a reply was not read again in 60 seconds");
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                prompt = next;
                const std::vector<uint32_t> tail = prompt_of(10 + (int)turn, turn == 1 ? 200 : 50, vocab);
                prompt.insert(prompt.end(), tail.begin(), tail.end());
            }
            // An unrelated request's donor takes the place of the oldest superseded one, the first job's.
            const std::vector<uint32_t> unrelated = prompt_of(40, 300, vocab);
            drain(*sched.submit(unrelated, params_of(Req{unrelated, 32})));
            edit = first;
            const std::vector<uint32_t> other = prompt_of(30, 50, vocab);
            edit.insert(edit.end(), other.begin(), other.end());
            const auto g = sched.submit(edit, params_of(Req{edit, 32}));
            edit_reply = drain(*g);
            edit_reused = g->reused();
            stats = sched.stats();
            ledger(stats, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    if (reads) {
        require(stats.boundaries == 0 && stats.host_donors == 0 && stats.host_bytes == 0,
                what + ": " + std::to_string(stats.boundaries) + " boundaries and " + std::to_string(stats.host_donors) + " donors in host memory");
    } else {
        require(stats.boundaries == 3 && stats.boundary_hits == 0 && edit_reused == 0,
                what + ": " + std::to_string(stats.boundaries) + " boundaries, " + std::to_string(stats.boundary_hits) + " forked, the edit reusing " +
                    std::to_string(edit_reused) + " tokens");
    }
    auto fresh = make(2048, 0);
    failing->fail_read = failing->fail_write = false;
    same(serve(*fresh, tok, 3, {{Req{edit, 32}}})[0], edit_reply, what + ", the edit of turn 2");
}

// A reply read again as prompt rows (docs/SPECULATIVE.md, section 2, Idle re-prefill): the ids a 300-token prompt's next turn begins with go to the scheduler, whose job reads them on a fork and keeps a donor for a follow-up to fork.
// The variants (idle, `interrupt` k, `small`, `writing`, `at_once`, `passes`) are in docs/TESTS.md; each gives every reply its reply alone, and with two passes on a split the job's slices must continue each other.
enum class When { idle, writing, at_once };

void reprefilled(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, size_t interrupt, When when, const std::string& what, bool small = false, size_t passes = 1) {
    const bool writing = when != When::idle;
    const Req first{prompt_of(5, 300, vocab), writing ? 400 : 100}, other{prompt_of(9, small ? 40 : 700, vocab), 20};
    // Answered at once, the follow-up must fit beside the job and the donor it forked, or the job gives way to it; the other request, but a small one, cannot be admitted beside the job.
    const size_t pool = when == When::at_once ? 4096 : writing || !interrupt ? 2048 : 1024;
    std::vector<uint32_t> written;
    if (writing) {
        auto alone = make(pool, 16);
        written = ids_of(serve(*alone, tok, 3, {{first}})[0]);
    }
    auto model = make(pool, 16);
    Reply follow_reply, other_reply;
    std::vector<uint32_t> next;
    {
        server::Scheduler sched(*model, tok, 3, 64, passes);
        std::shared_ptr<server::Request> h, interrupter;
        size_t job_passes = 0, request_passes = 0, job_rows_writing = 0;
        bool written_whole = false;   // the pass that samples the reply's last token has retired
        std::mutex handles;
        // A pass that holds none of the case's requests is the job's.
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            std::lock_guard<std::mutex> lock(handles);
            // Counted by the passes, not by when the test thread looks: a job's rows in a pass that retires before the reply's last were read while the reply was written.
            if (writing && !written_whole)
                for (size_t e = 0; e < t.requests.size(); ++e)
                    if (t.requests[e] != h.get() && t.requests[e] != interrupter.get()) job_rows_writing += t.rows[e];
            for (const server::Request* r : t.requests)
                if (r == h.get() || r == interrupter.get()) {
                    // 19 passes read the prompt, so the 20th after it has written more than 20 tokens: the 120th gives the ids written, and while writing every 20th to the 400th, as the routes do.
                    if (writing && r == h.get()) {
                        const size_t e = (size_t)(std::find(t.requests.begin(), t.requests.end(), r) - t.requests.begin());
                        if (t.from[e] + t.rows[e] + 1 >= first.prompt.size() + written.size()) written_whole = true;
                        ++request_passes;
                        if (request_passes >= 120 && request_passes <= (when == When::writing ? 400u : 120u) && request_passes % 20 == 0) {
                            std::vector<uint32_t> ids = first.prompt;
                            ids.insert(ids.end(), written.begin(), written.begin() + (std::ptrdiff_t)(request_passes - 20));
                            sched.follow(h, ids, false);
                        }
                    }
                    return;
                }
            if (++job_passes == interrupt) interrupter = sched.submit(other.prompt, params_of(other));
        };
        std::thread runner([&] { sched.run(); });
        try {
            {
                std::lock_guard<std::mutex> lock(handles);
                h = sched.submit(first.prompt, params_of(first));
            }
            const Reply reply = drain(*h);
            if (writing) {
                size_t rows;
                {
                    std::lock_guard<std::mutex> lock(handles);
                    rows = job_rows_writing;
                }
                // A job yields to the reply it reads ahead for: nothing is read while it is written (docs/SERVER.md, The service rule).
                require(rows == 0, what + ": the job read " + std::to_string(rows) + " rows while the reply was written, against none");
            }
            next = first.prompt;
            for (uint32_t id : ids_of(reply)) next.push_back(id);
            next.push_back(1);
            next.push_back(2);
            sched.follow(h, next, true);
            const auto read_again = [&] {
                const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
                while (sched.stats().reprefills == 0) {
                    require(std::chrono::steady_clock::now() < until, what + ": the reply was not read again in 60 seconds");
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            };
            if (when != When::at_once) read_again();
            // A regenerated reply resends the prompt alone: it forks the request's own donor, which the job's donor stands beside, at the prompt's last whole block, and gives the reply again.
            if (when == When::idle && !interrupt) {
                const auto work = sched.stats();
                require(work.reprefill_rows > 0 && work.prefilled_tokens == first.prompt.size() - h->reused() && work.published_tokens == reply.size(),
                        what + ": background read-again rows counted as client work");
                const auto g = sched.submit(first.prompt, params_of(first));
                same(reply, drain(*g), what + ", the regenerated reply");
                require(g->reused() == 2 * kBlock, what + ": the regenerated reply reused " + std::to_string(g->reused()) + " tokens, against " + std::to_string(2 * kBlock));
            }
            if (interrupt) {
                std::shared_ptr<server::Request> o;
                {
                    std::lock_guard<std::mutex> lock(handles);
                    o = interrupter;
                }
                require(o != nullptr, what + ": the job took fewer than " + std::to_string(interrupt) + " passes");
                other_reply = drain(*o);
            }
            std::vector<uint32_t> again = next;
            const std::vector<uint32_t> more = prompt_of(6, 30, vocab);
            again.insert(again.end(), more.begin(), more.end());
            const Req follow{again, 32};
            const auto f = sched.submit(follow.prompt, params_of(follow));
            follow_reply = drain(*f);
            const size_t kept = next.size() / kBlock * kBlock;
            if (when == When::at_once) {
                // The job has read nothing yet, so the follow-up forks at least the request's prompt blocks.
                const size_t least = 2 * kBlock;
                require(f->reused() >= least && f->reused() % kBlock == 0,
                        what + ": the follow-up turn reused " + std::to_string(f->reused()) + " tokens, against " + std::to_string(least) + " or more");
                read_again();
            } else {
                require(f->reused() == kept, what + ": the follow-up turn reused " + std::to_string(f->reused()) + " tokens, against " + std::to_string(kept));
            }
            const server::Scheduler::Stats stats = sched.stats();
            require(stats.reprefills == 1 && stats.reprefill_cancels == (interrupt && !small ? 1u : 0u),
                    what + ": " + std::to_string(stats.reprefills) + " jobs done and " + std::to_string(stats.reprefill_cancels) + " cancelled");
            require(passes == 1 || stats.continued > 0, what + ": the job's slices never continued each other");
            ledger(stats, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    std::vector<uint32_t> again = next;
    const std::vector<uint32_t> more = prompt_of(6, 30, vocab);
    again.insert(again.end(), more.begin(), more.end());
    auto fresh = make(pool, 16);
    same(serve(*fresh, tok, 3, {{Req{again, 32}}})[0], follow_reply, what + ", the follow-up turn");
    if (interrupt) {
        fresh = make(pool, 16);
        same(serve(*fresh, tok, 3, {{other}})[0], other_reply, what + ", the request that cancelled the job");
    }
}

// A job beside a decoding request over a two-CPU split yields to the reply (docs/SERVER.md, The service rule): no pass formed while it decodes carries its rows, and it reads once the reply ends.
// `idle`: a job begun once the reply has ended, beside another request; otherwise a job begun mid-reply, beside its own.
void job_beside_decode(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab, bool idle) {
    const std::string what = idle ? "a job begun at idle beside a decoding request over a two-CPU split" : "a job begun while its reply is written over a two-CPU split";
    const size_t ubatch = 256;
    const Make make = on(weights, [] { return cpus(2); });
    const Req first{prompt_of(5, 300, vocab), idle ? 100 : 400}, other{prompt_of(9, 40, vocab), 200};
    Reply alone;
    std::vector<uint32_t> early = first.prompt;
    {
        auto model = make(4096, (int)ubatch);
        const std::vector<Reply> replies = serve(*model, tok, 3, {{idle ? other : first}});
        alone = replies[0];
        if (!idle) {
            const std::vector<uint32_t> ids = ids_of(alone);
            early.insert(early.end(), ids.begin(), ids.begin() + 100);
        }
    }
    auto model = make(4096, (int)ubatch);
    Reply reply;
    std::vector<std::pair<bool, size_t>> passes;   // per retired pass, whether it held the decoding request and the job's rows in it
    size_t followed_at = 0;                        // the passes retired when the job's ids were given
    server::Scheduler::Stats stats;
    {
        server::Scheduler sched(*model, tok, 3, 64);
        require(sched.stats().passes == 3, what + ": the scheduler keeps " + std::to_string(sched.stats().passes) + " passes in flight, against 3");
        std::shared_ptr<server::Request> h, o;
        size_t request_passes = 0;
        std::mutex handles;
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            std::lock_guard<std::mutex> lock(handles);
            const server::Request* decoding = idle ? o.get() : h.get();
            bool held = false;
            size_t job = 0;
            for (size_t i = 0; i < t.requests.size(); ++i) {
                if (t.requests[i] == decoding) held = true;
                else if (t.requests[i] != h.get()) job += t.rows[i];
            }
            passes.push_back({held, job});
            // The prompt takes two passes, so the 120th of the request has written more than 100 tokens.
            if (!idle && held && ++request_passes == 120) {
                sched.follow(h, early, false);
                followed_at = passes.size();
            }
        };
        std::thread runner([&] { sched.run(); });
        try {
            {
                std::lock_guard<std::mutex> lock(handles);
                h = sched.submit(first.prompt, params_of(first));
            }
            if (idle) {
                std::vector<uint32_t> next = first.prompt;
                for (uint32_t id : ids_of(drain(*h))) next.push_back(id);
                const std::vector<uint32_t> more = prompt_of(3, 1200, vocab);
                next.insert(next.end(), more.begin(), more.end());
                {
                    std::lock_guard<std::mutex> lock(handles);
                    sched.follow(h, next, true);
                    followed_at = passes.size();
                    o = sched.submit(other.prompt, params_of(other));
                }
                reply = drain(*o);
                const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
                while (sched.stats().reprefills == 0) {
                    require(std::chrono::steady_clock::now() < until, what + ": the job did not complete in 60 seconds once the request had ended");
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            } else {
                reply = drain(*h);
                // Its ids read, the job waits for the rest of the turn, live with nothing left and counted as no completed job; given the whole turn it completes and leaves.
                auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
                for (server::Scheduler::Stats s = sched.stats(); s.jobs != 1 || s.job_rows_left != 0 || s.reprefill_rows == 0; s = sched.stats()) {
                    require(std::chrono::steady_clock::now() < until, what + ": the job did not read its ids in 60 seconds once the reply had ended");
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                require(sched.stats().reprefills == 0, what + ": a job given part of its turn counted as completed");
                std::vector<uint32_t> whole = first.prompt;
                for (uint32_t id : ids_of(reply)) whole.push_back(id);
                whole.push_back(1);
                whole.push_back(2);
                {
                    std::lock_guard<std::mutex> lock(handles);
                    sched.follow(h, whole, true);
                }
                until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
                for (server::Scheduler::Stats s = sched.stats(); s.reprefills != 1 || s.jobs != 0 || s.job_rows_left != 0; s = sched.stats()) {
                    require(std::chrono::steady_clock::now() < until, what + ": the job given the whole turn did not complete in 60 seconds, " + std::to_string(s.jobs) + " live with " +
                                                                          std::to_string(s.job_rows_left) + " rows left and " + std::to_string(s.reprefills) + " completed");
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
            stats = sched.stats();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    same(alone, reply, what);
    size_t first_pass = passes.size(), last_pass = 0, most = 0, read = 0;
    for (size_t i = followed_at; i < passes.size(); ++i)
        if (passes[i].first) {
            first_pass = std::min(first_pass, i);
            last_pass = i;
        }
    require(first_pass < passes.size(), what + ": no pass held the request once the job's ids were given");
    for (size_t i = first_pass; i <= last_pass; ++i) {
        most = std::max(most, passes[i].second);
        read += passes[i].second;
    }
    // Beside the decoding request the job's rows come only in the chunks in flight as it became ready, at most one a pass slot past the request's, and never in the request's pass.
    size_t together = 0, chunks = 0;
    for (size_t i = first_pass; i <= last_pass; ++i) {
        together += passes[i].first && passes[i].second;
        chunks += passes[i].second > 0;
    }
    require(together == 0 && chunks <= 2, what + ": the job read " + std::to_string(read) + " rows in " + std::to_string(chunks) + " passes beside the decoding request, at most " +
                                              std::to_string(most) + " a pass, " + std::to_string(together) + " passes holding both, against at most 2 passes and none");
}

// A job begun while its reply is written forks its request's prompt blocks whenever its ids arrive, also in a round where a pass holds the request, and never reads the prompt again.
// Eight requests in turn over a two-CPU split, each a 300-token prompt and 200 tokens, give their next turn's ids from the reader's thread once 100 tokens are read and whole at the end, each job reading the one block past its request's two.
void job_forks_running(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a job begun while its reply is written";
    auto model = on(weights, [] { return cpus(2); })(4096, 256);
    server::Scheduler sched(*model, tok, 3, 64);
    std::thread runner([&] { sched.run(); });
    try {
        for (uint32_t k = 0; k < 8; ++k) {
            const Req r{prompt_of(20 + k, 300, vocab), 200};
            const size_t before = sched.stats().reprefill_rows;
            const auto h = sched.submit(r.prompt, params_of(r));
            std::vector<uint32_t> next = r.prompt;
            server::Request::Token t;
            for (;;) {
                const auto got = h->next(t, server::Request::Clock::now() + std::chrono::seconds(120));
                if (got == server::Request::Next::end) break;
                require(got == server::Request::Next::id, what + ": a channel gave nothing for 120 seconds");
                next.push_back(t.id);
                if (next.size() == r.prompt.size() + 100) sched.follow(h, next, false);
            }
            next.push_back(1);
            next.push_back(2);
            sched.follow(h, next, true);
            for (const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60); sched.stats().reprefills != k + 1;) {
                require(std::chrono::steady_clock::now() < until, what + ": the job of request " + std::to_string(k) + " did not complete in 60 seconds");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            const size_t rows = sched.stats().reprefill_rows - before, past = next.size() / kBlock * kBlock - r.prompt.size() / kBlock * kBlock;
            require(rows <= past, what + ": the job of request " + std::to_string(k) + " read " + std::to_string(rows) + " rows, against the " + std::to_string(past) + " past its request's prompt blocks");
        }
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
}

// A job whose ids grow while its reply is written reserves the blocks they take before it reads them: on 16 blocks a request needing 5 finds no free room beside a 700-token request and its 896-token job, so the job gives way.
// Every request runs to its length with its reply alone, and once the reply has ended the job starts again and the follow-up forks its 896 tokens.
void writing_growth(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a job whose ids grow while its reply is written";
    const Req first{prompt_of(5, 300, vocab), 700}, other{prompt_of(11, 500, vocab), 100};
    std::vector<uint32_t> written;
    {
        auto alone = make(2048, 16);
        written = ids_of(serve(*alone, tok, 3, {{first}})[0]);
    }
    auto model = make(2048, 16);
    Reply first_reply, other_reply, follow_reply;
    std::vector<uint32_t> again;
    {
        server::Scheduler sched(*model, tok, 3, 64);
        std::shared_ptr<server::Request> h, o;
        size_t passes = 0;
        std::mutex handles;
        // 19 passes read the prompt, so the 20th pass after it has written more than 20 tokens: from the 120th to the 620th every 20th gives the ids written, as the routes do, and by the 640th the job, a step every few passes, has read its 896.
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            std::lock_guard<std::mutex> lock(handles);
            if (std::find(t.requests.begin(), t.requests.end(), h.get()) == t.requests.end()) return;
            ++passes;
            if (passes >= 120 && passes <= 620 && passes % 20 == 0) {
                std::vector<uint32_t> ids = first.prompt;
                ids.insert(ids.end(), written.begin(), written.begin() + (std::ptrdiff_t)(passes - 20));
                sched.follow(h, ids, false);
            }
            if (passes == 640) o = sched.submit(other.prompt, params_of(other));
        };
        std::thread runner([&] { sched.run(); });
        try {
            {
                std::lock_guard<std::mutex> lock(handles);
                h = sched.submit(first.prompt, params_of(first));
            }
            first_reply = drain(*h);
            std::shared_ptr<server::Request> other_handle;
            {
                std::lock_guard<std::mutex> lock(handles);
                other_handle = o;
            }
            require(other_handle != nullptr, what + ": the request needing the room was not submitted");
            other_reply = drain(*other_handle);
            std::vector<uint32_t> next = first.prompt;
            for (uint32_t id : ids_of(first_reply)) next.push_back(id);
            next.push_back(1);
            next.push_back(2);
            sched.follow(h, next, true);
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
            while (sched.stats().reprefills == 0) {
                require(std::chrono::steady_clock::now() < until, what + ": the reply was not read again in 60 seconds");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            again = next;
            const std::vector<uint32_t> more = prompt_of(6, 30, vocab);
            again.insert(again.end(), more.begin(), more.end());
            const auto f = sched.submit(again, params_of(Req{again, 32}));
            follow_reply = drain(*f);
            require(f->reused() == 7 * kBlock, what + ": the follow-up turn reused " + std::to_string(f->reused()) + " tokens, against " + std::to_string(7 * kBlock));
            const server::Scheduler::Stats stats = sched.stats();
            require(stats.reprefill_cancels >= 1, what + ": the job did not give way to the request needing its room");
            ledger(stats, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    auto fresh = make(2048, 16);
    same(serve(*fresh, tok, 3, {{first}})[0], first_reply, what + ", its request");
    fresh = make(2048, 16);
    same(serve(*fresh, tok, 3, {{other}})[0], other_reply, what + ", the request needing its room");
    fresh = make(2048, 16);
    same(serve(*fresh, tok, 3, {{Req{again, 32}}})[0], follow_reply, what + ", the follow-up turn");
}

// Turns at the pool's edge (docs/SERVER.md, turns at the pool's edge): two uncapped requests on 16 blocks with a host tier each run to the pool's end, which only one can hold.
// Read from the retired passes, the newer one, once it has waited, must be in a pass again before the older one's last; each reply is its reply alone.
void turns_at_edge(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, const std::string& what) {
    const size_t pool = 16 * kBlock, host = (size_t)1 << 30;
    const std::vector<Req> reqs = {{prompt_of(1, 40, vocab)}, {prompt_of(2, 60, vocab)}};
    std::vector<Reply> alone, got;
    for (const Req& r : reqs) {
        auto model = make(pool, 0);
        alone.push_back(serve(*model, tok, 2, {{r}}, nullptr, 0, host)[0]);
    }
    auto model = make(pool, 0);
    std::mutex m;
    std::vector<int> passes;   // a retired pass: 1 with the older request in it, 2 with the newer, 3 with both
    const server::Request* older = nullptr;
    const server::Request* newer = nullptr;
    server::Scheduler::Stats stats;
    size_t late = 0;   // requests whose restore came after their first token
    {
        server::Scheduler sched(*model, tok, 2, 64, 0, false, host);
        sched.on_retire = [&](const server::Scheduler::Retired& p) {
            std::lock_guard<std::mutex> lk(m);
            int in = 0;
            for (const server::Request* r : p.requests) in |= r == older ? 1 : r == newer ? 2 : 0;
            passes.push_back(in);
        };
        std::thread runner([&] { sched.run(); });
        try {
            std::shared_ptr<server::Request> a, b;
            {
                std::lock_guard<std::mutex> lk(m);
                a = sched.submit(reqs[0].prompt, params_of(reqs[0]));
                b = sched.submit(reqs[1].prompt, params_of(reqs[1]));
                older = a.get();
                newer = b.get();
            }
            got.push_back(drain(*a));
            got.push_back(drain(*b));
            stats = sched.stats();
            // A promotion a resume takes comes after the request's first token: its parts are after_first_ms, so no span's remainder falls below 0.
            for (const auto& h : {a, b}) {
                const server::Request::Restore x = h->restore();
                const server::Request::Timings t = h->timings();
                const double queued_rest = t.queued_ms - x.wait_ms - x.hold_ms - x.enqueue_ms, prompt_rest = t.prompt_ms - x.first_pass_ms;
                require(queued_rest >= 0 && prompt_rest >= 0, what + ": a span's remainder below 0: queued " + std::to_string(queued_rest) + " ms, prompt " + std::to_string(prompt_rest) + " ms");
                late += x.restores && x.after_first ? 1 : 0;
            }
            ledger(stats, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    for (size_t i = 0; i < reqs.size(); ++i) same(alone[i], got[i], what + ", request " + std::to_string(i));
    // The first pass of the older request alone, the newer one's first pass after it, and the older one's last pass.
    const size_t n = passes.size();
    size_t waits = n, back = n, last = 0;
    bool seen = false;   // the newer request has been in a pass, before which the older one alone is its start and no wait
    for (size_t i = 0; i < n; ++i) {
        seen = seen || (passes[i] & 2);
        if (seen && waits == n && passes[i] == 1) waits = i;
        if (waits != n && back == n && (passes[i] & 2)) back = i;
        if (passes[i] & 1) last = i;
    }
    require(waits != n, what + ": the newer request never waited for the older one");
    require(stats.yields >= 1, what + ": no turn at the pool's edge was given up");
    require(late >= 1, what + ": no request restored after its first token, which a resume from host memory does");
    require(back < last, what + ": the newer request, waiting from pass " + std::to_string(waits) + ", decoded again at pass " + std::to_string(back) + " of " + std::to_string(n) +
                             ", after the older one's last pass " + std::to_string(last) + " (" + std::to_string(stats.pauses) + " pauses)");
    std::cout << "server-resume: " << what << ": the newer request waited from pass " << waits << ", decoded again at pass " << back << " and the older one ended at pass " << last << ", " << stats.pauses << " pauses\n";
}

// A kept conversation beside turns at the pool's edge: a conversation of two turns in a host tier with room for three copies, then two uncapped requests changing turns a growth step each.
// A request's copy supersedes the one its pause before left, so the conversation's third turn still forks its second, promoted from host memory.
void turns_keep_others(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, const std::string& what, size_t older = 40, bool exact = false, size_t slabs = 3) {
    const size_t pool = 16 * kBlock, host = slabs * ((size_t)64 << 20);
    const auto follow = [&](const Req& first, const Reply& reply, uint32_t seed) {
        Req f{first.prompt, 20};
        for (uint32_t id : ids_of(reply)) f.prompt.push_back(id);
        const std::vector<uint32_t> more = prompt_of(seed, 30, vocab);
        f.prompt.insert(f.prompt.end(), more.begin(), more.end());
        return f;
    };
    std::vector<Req> turns = {{prompt_of(9, 300, vocab), 20}};
    for (uint32_t k = 0; k < 2; ++k) {
        auto model = make(pool, 0);
        turns.push_back(follow(turns.back(), serve(*model, tok, 2, {{turns.back()}})[0], 60 + k));
    }
    const std::vector<Req> edge = {{prompt_of(1, older, vocab)}, {prompt_of(2, 60, vocab)}};
    std::vector<Req> all = turns;
    all.insert(all.end(), edge.begin(), edge.end());
    std::vector<Reply> alone, got(all.size());
    for (const Req& r : all) {
        auto model = make(pool, 0);
        alone.push_back(serve(*model, tok, 2, {{r}})[0]);
    }
    auto model = make(pool, 0);
    server::Scheduler::Stats at_edge, after;
    size_t reused = 0;
    {
        server::Scheduler sched(*model, tok, 2, 64, 0, false, host);
        sched.turn_steps = 1;
        std::thread runner([&] { sched.run(); });
        try {
            for (size_t k = 0; k < 2; ++k) got[k] = drain(*sched.submit(turns[k].prompt, params_of(turns[k])));
            const auto a = sched.submit(edge[0].prompt, params_of(edge[0])), b = sched.submit(edge[1].prompt, params_of(edge[1]));
            got[3] = drain(*a);
            got[4] = drain(*b);
            at_edge = sched.stats();
            const auto h = sched.submit(turns[2].prompt, params_of(turns[2]));
            got[2] = drain(*h);
            reused = h->reused();
            after = sched.stats();
            ledger(after, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    for (size_t i = 0; i < all.size(); ++i) same(alone[i], got[i], what + ", request " + std::to_string(i));
    require(at_edge.yields >= 4, what + ": the two requests changed turns " + std::to_string(at_edge.yields) + " times, against four at least, so the case did not fill the tier");
    // A request paused for the other's growth inside a block leaves a copy of its whole blocks, and computes the rest of that block again once; a turn given up ends on a whole block and computes nothing again.
    require(exact ? at_edge.recomputed == 0 : at_edge.recomputed < kBlock, what + ": " + std::to_string(at_edge.recomputed) + " tokens recomputed at the changes of turn, against " + (exact ? "none" : "less than a block"));
    require(reused >= 2 * kBlock && after.host_hits > at_edge.host_hits,
            what + ": the conversation's third turn reused " + std::to_string(reused) + " tokens after " + std::to_string(at_edge.yields) + " changes of turn, " + std::to_string(at_edge.host_donors) +
                " copies then in host memory, against the two blocks of its second turn promoted from there");
    std::cout << "server-resume: " << what << ": " << at_edge.yields << " changes of turn left " << at_edge.host_donors << " copies in host memory, and the conversation's third turn reused " << reused << " tokens\n";
}

// A request waiting for a turn whose client leaves is cancelled from the scheduler's thread while paused: the turn goes to nobody, and a later pair still takes turns.
// No case reaches a receiver that leaves between a yield and its first pass, a round having no point between them to act at; its number is then overwritten by the next yield.
void turn_receiver_leaves(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a request waiting for a turn whose client leaves";
    const size_t pool = 16 * kBlock, host = (size_t)1 << 30;
    const std::vector<Req> reqs = {{prompt_of(1, 40, vocab)}, {prompt_of(2, 60, vocab)}, {prompt_of(3, 50, vocab)}, {prompt_of(4, 70, vocab)}};
    std::vector<Reply> alone;
    for (const Req& r : reqs) {
        auto model = make(pool, 0);
        alone.push_back(serve(*model, tok, 2, {{r}}, nullptr, 0, host)[0]);
    }
    auto model = make(pool, 0);
    server::Scheduler::Stats first, second;
    std::vector<Reply> got(reqs.size());
    std::string left;
    std::atomic<bool> cancelled{false};
    {
        server::Scheduler sched(*model, tok, 2, 64, 0, false, host);
        sched.turn_steps = 1;
        std::shared_ptr<server::Request> a, b;
        std::mutex m;
        sched.on_retire = [&](const server::Scheduler::Retired&) {
            std::lock_guard<std::mutex> lk(m);
            if (cancelled.load() || !b || !sched.stats().pauses) return;
            b->cancel();
            cancelled.store(true);
        };
        std::thread runner([&] { sched.run(); });
        try {
            {
                std::lock_guard<std::mutex> lk(m);
                a = sched.submit(reqs[0].prompt, params_of(reqs[0]));
                b = sched.submit(reqs[1].prompt, params_of(reqs[1]));
            }
            got[0] = drain(*a);
            server::Request::Token t;
            while (b->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id) {}
            left = b->finish();
            first = sched.stats();
            const auto c = sched.submit(reqs[2].prompt, params_of(reqs[2])), d = sched.submit(reqs[3].prompt, params_of(reqs[3]));
            got[2] = drain(*c);
            got[3] = drain(*d);
            second = sched.stats();
            ledger(second, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(cancelled.load() && left == "cancel", what + ": the paused request ended with \"" + left + "\", against a cancel while it was paused");
    require(first.pauses == 1 && first.yields == 0, what + ": " + std::to_string(first.pauses) + " pauses and " + std::to_string(first.yields) + " turns given up beside it, against one and none");
    require(second.yields >= 1, what + ": the later pair gave no turn up");
    for (const size_t i : {(size_t)0, (size_t)2, (size_t)3}) same(alone[i], got[i], what + ", request " + std::to_string(i));
    std::cout << "server-resume: " << what << ": passed over, the older request ran on with no turn given up, and a later pair changed turns " << second.yields << " times\n";
}

// A request that arrives while two take turns (docs/SERVER.md, turns at the pool's edge) is submitted from the scheduler's thread once they have changed turns twice.
// It stands in the one line of what waits, so it is in a pass within two changes of turn and before either of the two has ended.
void arrives_during_turns(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a request arriving while two take turns";
    const size_t pool = 16 * kBlock, host = (size_t)1 << 30;
    const std::vector<Req> reqs = {{prompt_of(1, 40, vocab)}, {prompt_of(2, 60, vocab)}, {prompt_of(3, 20, vocab), 40}};
    std::vector<Reply> alone, got(reqs.size());
    for (const Req& r : reqs) {
        auto model = make(pool, 0);
        alone.push_back(serve(*model, tok, 3, {{r}}, nullptr, 0, host)[0]);
    }
    auto model = make(pool, 0);
    std::mutex m;
    std::vector<int> passes;        // a retired pass: 1 with the older uncapped request in it, 2 with the newer, 4 with the one that arrives
    std::vector<size_t> turns;      // the turns given up when that pass retired
    size_t sent = 0, turns_sent = 0;
    std::shared_ptr<server::Request> a, b, c;
    {
        server::Scheduler sched(*model, tok, 3, 64, 0, false, host);
        sched.turn_steps = 1;
        sched.on_retire = [&](const server::Scheduler::Retired& p) {
            std::lock_guard<std::mutex> lk(m);
            int in = 0;
            for (const server::Request* r : p.requests) in |= r == a.get() ? 1 : r == b.get() ? 2 : c && r == c.get() ? 4 : 0;
            passes.push_back(in);
            turns.push_back(sched.stats().yields);
            if (!c && a && turns.back() >= 2) {
                sent = passes.size();
                turns_sent = turns.back();
                c = sched.submit(reqs[2].prompt, params_of(reqs[2]));
            }
        };
        std::thread runner([&] { sched.run(); });
        try {
            {
                std::lock_guard<std::mutex> lk(m);
                a = sched.submit(reqs[0].prompt, params_of(reqs[0]));
                b = sched.submit(reqs[1].prompt, params_of(reqs[1]));
            }
            got[0] = drain(*a);
            got[1] = drain(*b);
            std::shared_ptr<server::Request> third;
            {
                std::lock_guard<std::mutex> lk(m);
                third = c;
            }
            require(third != nullptr, what + ": the two requests never changed turns twice, so nothing arrived");
            got[2] = drain(*third);
            ledger(sched.stats(), *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    for (size_t i = 0; i < reqs.size(); ++i) same(alone[i], got[i], what + ", request " + std::to_string(i));
    const size_t n = passes.size();
    size_t first = n, last_a = 0, last_b = 0;
    for (size_t i = 0; i < n; ++i) {
        if (first == n && (passes[i] & 4)) first = i;
        if (passes[i] & 1) last_a = i;
        if (passes[i] & 2) last_b = i;
    }
    require(first != n, what + ": it was in no pass");
    require(first < std::min(last_a, last_b) && turns[first] - turns_sent <= 2,
            what + ": submitted at pass " + std::to_string(sent) + " after " + std::to_string(turns_sent) + " changes of turn, it was first in a pass at " + std::to_string(first) + " after " +
                std::to_string(turns[first]) + ", the two ending at passes " + std::to_string(last_a) + " and " + std::to_string(last_b) + ", against within two changes of turn and before either ends");
    std::cout << "server-resume: " << what << ": submitted at pass " << sent << ", in a pass at " << first << " after " << turns[first] - turns_sent << " changes of turn, the two ending at passes " << last_a << " and " << last_b << "\n";
}

// Turns at the pool's edge are given up only where the history left behind is kept (production, 2026-10-17: a reply paused 20 times, nothing taken back, 67456 tokens recomputed).
// Two uncapped replies on a pool too small for both, a host tier of 1 GiB and the host's free memory enough for every copy or 1 MiB, the expectations in docs/TESTS.md.
void turns_need_host_memory(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab, bool hybrid, bool memory) {
    const std::string what = std::string("turns at the pool's edge on a ") + (hybrid ? "hybrid" : "Q8_0") + " model, " + (memory ? "the host's memory for every copy" : "1 MiB of host memory free");
    const size_t room = memory ? (size_t)1 << 32 : (size_t)1 << 20;
    const Make make = on(weights, [] { return cpus(1); }, 8, hybrid ? 4 : 0, 0, 0, false, 1, [room]() -> std::optional<size_t> { return room; });
    const size_t pool = (hybrid ? 24 : 16) * kBlock, host = (size_t)1 << 30;
    const size_t older = hybrid ? 2500 : 1500, newer = hybrid ? 2300 : 1400;
    const std::vector<Req> reqs = {stopping(make, tok, pool, {}, Req{prompt_of(1, 200, vocab)}, older), stopping(make, tok, pool, {}, Req{prompt_of(2, 300, vocab)}, newer)};
    std::vector<Reply> alone, got;
    for (const Req& r : reqs) {
        auto model = make(pool, 0);
        alone.push_back(serve(*model, tok, 2, {{r}}, nullptr, 0, host)[0]);
    }
    auto model = make(pool, 0);
    server::Scheduler::Stats s;
    {
        server::Scheduler sched(*model, tok, 2, 64, 0, false, host);
        sched.turn_steps = 2;
        std::vector<std::shared_ptr<server::Request>> h;
        for (const Req& r : reqs) h.push_back(sched.submit(r.prompt, params_of(r)));
        std::thread runner([&] { sched.run(); });
        try {
            for (auto& x : h) got.push_back(drain(*x));
            s = sched.stats();
            ledger(s, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    for (size_t i = 0; i < reqs.size(); ++i) same(alone[i], got[i], what + ", request " + std::to_string(i));
    const std::string seen = std::to_string(s.yields) + " turns given up, " + std::to_string(s.turns_without_memory) + " kept for want of memory, " + std::to_string(s.pauses) + " pauses, " + std::to_string(s.host_hits) + " restored from host memory, " + std::to_string(s.recomputed) + " rows recomputed";
    std::cout << "server-resume: " << what << ": " << seen << "\n";
    if (memory) require(s.yields >= 2 && s.turns_without_memory == 0 && s.recomputed < kBlock, what + ": " + seen + ", against two turns at least, none kept for want of memory and less than a block recomputed");
    else require(s.yields == 0 && s.turns_without_memory >= 1 && s.recomputed <= 300 + newer, what + ": " + seen + ", against no turn, one kept for want of memory at least and at most one history of " + std::to_string(300 + newer) + " rows recomputed");
}

// Donors kept in host memory (docs/SPECULATIVE.md, section 2, Host tier): two conversations of a 300-token prompt alternate on a pool of 4 blocks of 128, so each turn's admission evicts the other conversation's donor.
// With a host tier each follow-up promotes its conversation's donor back and forks its 256 tokens, without one it reuses nothing, and with `fail` a failing copy to or from host memory loses only the copy; every reply is its reply alone.
enum class HostFault { none, write_back, promotion };

// With a `width` above 1 the devices form tensor groups of that many (docs/TENSOR-SPLIT.md), each member's storage copied to host memory and back on its own.
// With `threads` the devices are two non-CPU ones on a layer split whose stages record on their own threads, copies landing 50 ms late, and a second follow-up of the first conversation must not read them before they have.
void host_tier(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab, size_t devices, size_t checkpoints, HostFault fault,
               const std::string& what, size_t width = 1, bool threads = false) {
    std::shared_ptr<FailingCopies> failing;
    const Make make = on(weights, [&] {
        failing = std::make_shared<FailingCopies>();
        failing->set_threads(1);
        failing->device = threads;
        if (threads) failing->late = std::chrono::milliseconds(50);
        std::vector<backend::BackendPtr> b;
        for (size_t d = 1; d < devices; ++d) {
            auto other = std::make_shared<FailingCopies>();
            other->set_threads(1);
            other->device = threads;
            b.push_back(other);
        }
        // On threads the failing device is the last, whose stage records on a thread of its own; the first stage of such a split stays on the scheduler's.
        if (threads) b.push_back(failing);
        else b.insert(b.begin(), failing);
        return b;
    }, 3, checkpoints, 0, 0, false, width);
    const Req a{prompt_of(5, 300, vocab), 40}, b{prompt_of(7, 300, vocab), 40};
    const auto follow = [&](const Req& first, uint32_t seed) {
        auto model = make(512, 0);
        std::vector<uint32_t> again = first.prompt;
        for (uint32_t id : ids_of(serve(*model, tok, 3, {{first}})[0])) again.push_back(id);
        const std::vector<uint32_t> more = prompt_of(seed, 30, vocab);
        again.insert(again.end(), more.begin(), more.end());
        return Req{again, 32};
    };
    const Req fa = follow(a, 6), fb = follow(b, 8), fa2 = follow(a, 9);
    std::vector<Reply> alone;
    for (const Req& r : {a, b, fa, fb, fa2}) {
        auto model = make(512, 0);
        alone.push_back(serve(*model, tok, 3, {{r}})[0]);
    }
    for (const bool host : {false, true}) {
        auto model = make(512, 0);
        failing->fail_read = fault == HostFault::write_back;
        failing->fail_write = fault == HostFault::promotion;
        server::Scheduler::Stats stats;
        const std::vector<std::vector<Req>> waves = threads ? std::vector<std::vector<Req>>{{a}, {b}, {fa, fa2}, {fb}} : std::vector<std::vector<Req>>{{a}, {b}, {fa}, {fb}};
        const std::vector<Reply> got = serve(*model, tok, 3, waves, &stats, 0, host ? (size_t)1 << 30 : 0);
        const std::string arm = what + (host ? ", with a host tier" : ", without one");
        const std::vector<size_t> order = threads ? std::vector<size_t>{0, 1, 2, 4, 3} : std::vector<size_t>{0, 1, 2, 3};
        for (size_t i = 0; i < got.size(); ++i) same(alone[order[i]], got[i], arm + ", request " + std::to_string(i));
        if (threads) {
            // Copies on the stages' threads: a promotion is made and a failed one is the history gone, read again from the start (Scheduler::history_failed), so only the replies and that the copies ran are held here.
            require(!host || fault == HostFault::write_back || stats.host_hits >= 1, arm + ": nothing was promoted from host memory");
            // A follow-up comes right after its conversation's write-back, whose copy lands late, and is promoted only once that copy has, so the scheduler's thread waits for none (a review ruling of 2026-10-30).
            require(fault != HostFault::none || stats.stage_waits == 0, arm + ": the scheduler's thread waited " + std::to_string(stats.stage_waits) + " times for work on a stage's thread");
            continue;
        }
        const bool hits = host && fault == HostFault::none;
        require(stats.host_hits == (hits ? 2u : 0u) && stats.prefix_tokens == (hits ? 4 * kBlock : 0u),
                arm + ": " + std::to_string(stats.host_hits) + " promotions and " + std::to_string(stats.prefix_tokens) + " tokens reused");
        // Each promotion a restore from host memory the follow-up took, its copies seen retired; a failed copy back restores nothing.
        require(stats.restore.promotions == stats.host_hits && stats.restore.from_host == (hits ? 2u : 0u) && !stats.restore.from_disk && stats.restore.copies == stats.restore.promotions && !stats.restore.reads,
                arm + ": " + std::to_string(stats.restore.promotions) + " promotions timed, " + std::to_string(stats.restore.from_host) + " restores from host memory and " + std::to_string(stats.restore.copies) + " copies seen");
        // The second follow-up evicts the first's donor too: on the dense model its 384 tokens are a third entry, and on the hybrid one its checkpoint is at the first turn's 256, whose entry it renews; a failed write-back keeps nothing.
        const size_t held = !host || fault == HostFault::write_back ? 0 : checkpoints ? 2 : 3;
        require(stats.host_donors == held && (stats.host_bytes == 0) == (held == 0),
                arm + ": " + std::to_string(stats.host_donors) + " donors held in host memory, against " + std::to_string(held));
    }
}

// A follow-up submitted right after its conversation's donor is written back to host memory, while that copy still retires; it is promoted only once the copy has retired, and its reply is its reply alone.
// One request at a time on a pool that holds them all, with a checkpoint slot per conversation on the hybrid model, over two non-CPU devices whose slab copies land 5 ms late and retire 500 ms after their submission.
void promotion_after_write_back(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab, bool hybrid) {
    const std::string what = std::string("a follow-up right after its write-back on two devices' threads") + (hybrid ? ", a hybrid model" : "");
    const Make make = on(weights, [] {
        std::vector<backend::BackendPtr> b;
        for (size_t d = 0; d < 2; ++d) {
            auto c = std::make_shared<FailingCopies>();
            c->set_threads(1);
            c->device = true;
            c->late = std::chrono::milliseconds(5);
            c->retire_late = std::chrono::milliseconds(500);
            b.push_back(c);
        }
        return b;
    }, 3, hybrid ? 2 : 0);
    const Req a{prompt_of(5, 300, vocab), 40}, b{prompt_of(7, 300, vocab), 40};
    Req fa;
    {
        auto model = make(2048, 0);
        fa.prompt = a.prompt;
        for (uint32_t id : ids_of(serve(*model, tok, 1, {{a}})[0])) fa.prompt.push_back(id);
        const std::vector<uint32_t> more = prompt_of(6, 30, vocab);
        fa.prompt.insert(fa.prompt.end(), more.begin(), more.end());
        fa.cap = 32;
    }
    Reply alone;
    {
        auto model = make(2048, 0);
        alone = serve(*model, tok, 1, {{fa}})[0];
    }
    auto model = make(2048, 0);
    server::Scheduler::Stats stats;
    const std::vector<Reply> got = serve(*model, tok, 1, {{a}, {b}, {fa}}, &stats, 0, (size_t)1 << 30);
    same(alone, got[2], what + ", the follow-up");
    require(stats.host_hits >= 1, what + ": the follow-up was not promoted from host memory");
    require(stats.stage_waits == 0, what + ": the scheduler's thread waited " + std::to_string(stats.stage_waits) + " times for a stage's work or a device");
    std::cout << "server-resume: " << what << ": " << stats.host_hits << " promoted with no wait of the scheduler's thread, its reply its reply alone\n";
}

// A request arriving while an idle disk write's copy off the devices still lands: under --disk-cache-keep, idle writes starting at once, over two non-CPU devices whose slab copies land 5 ms late and retire 500 ms after their submission.
// The write goes on once its copy has landed, so the scheduler's thread waits for no stage's work or device, and the request's reply is its reply alone.
void arrival_beside_idle_write(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab, bool hybrid) {
    const std::string what = std::string("a request arriving beside an idle disk write's copy on two devices' threads") + (hybrid ? ", a hybrid model" : "");
    const Make make = on(weights, [] {
        std::vector<backend::BackendPtr> b;
        for (size_t d = 0; d < 2; ++d) {
            auto c = std::make_shared<FailingCopies>();
            c->set_threads(1);
            c->device = true;
            c->late = std::chrono::milliseconds(5);
            c->retire_late = std::chrono::milliseconds(500);
            b.push_back(c);
        }
        return b;
    }, 3, hybrid ? 2 : 0);
    const Req a{prompt_of(5, 300, vocab), 40}, b{prompt_of(7, 300, vocab), 40};
    Reply alone;
    {
        auto model = make(2048, 0);
        alone = serve(*model, tok, 1, {{b}})[0];
    }
    DiskRoot disk("arrival");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    options.idle = std::chrono::milliseconds(0);
    auto model = make(2048, 0);
    server::Scheduler sched(*model, tok, 1, 64, 0, false, (size_t)1 << 30, nullptr, 0, false, options);
    std::thread runner([&] { sched.run(); });
    Reply got;
    server::Scheduler::Stats stats;
    try {
        within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
        drain(*sched.submit(a.prompt, params_of(a)));
        // The idle write of the first request's donor begins as it ends, and its copy retires half a second later.
        got = drain(*sched.submit(b.prompt, params_of(b)));
        within_a_minute([&] {
            const auto s = sched.stats();
            return s.disk_bytes_written > 0 && !s.disk_in_flight;
        }, what + ": the donors written");
        stats = sched.stats();
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    same(alone, got, what + ", the request");
    require(stats.stage_waits == 0, what + ": the scheduler's thread waited " + std::to_string(stats.stage_waits) + " times for a stage's work or a device");
    std::cout << "server-resume: " << what << ": " << stats.disk_bytes_written / 1024 << " KiB written with no wait of the scheduler's thread, the request's reply its reply alone\n";
}

// Two devices whose copies to and from host memory a case holds from retiring, so what the server does while one is owed is read after a count of its rounds and not after a time.
struct HeldCopies {
    std::vector<std::shared_ptr<FailingCopies>> made;
    std::vector<backend::BackendPtr> devices() {
        std::vector<backend::BackendPtr> b;
        for (size_t d = 0; d < 2; ++d) {
            made.push_back(std::make_shared<FailingCopies>());
            made.back()->set_threads(1);
            made.back()->device = true;
            made.back()->late = std::chrono::milliseconds(5);
            made.back()->retire_late = std::chrono::milliseconds(1);   // so that its copies are counted
            b.push_back(made.back());
        }
        return b;
    }
    void hold(bool on) {
        for (const auto& c : made) c->hold_copies(on);
    }
    // Whether every device has submitted its part of a copy, which each stage's thread does after the server lists the entry.
    bool submitted() {
        return std::all_of(made.begin(), made.end(), [](const auto& c) { return c->copies_submitted() > 0; });
    }
    // The state of a server that times its rounds, 20 of them after a held copy was submitted: a round asks for an owed write again every millisecond, and another entry's write would start in the first of them.
    server::Scheduler::Stats rounds_held(server::Scheduler& sched, const std::string& what) {
        within_a_minute([&] { return std::any_of(made.begin(), made.end(), [](const auto& c) { return c->copies_held() > 0; }); }, what + ": the copy to host memory submitted");
        const uint64_t from = sched.stats().timing.rounds;
        within_a_minute([&] { return sched.stats().timing.rounds >= from + 20; }, what + ": 20 rounds while the copy is held");
        return sched.stats();
    }
};

// A host entry's write waiting for its copy counts as in flight: a donor written back to host memory, its copy held from retiring, is written past three quarters of a small host tier.
// It is in flight in every round the copy is held, and no byte is written once the disk tier says nothing is in flight.
void owed_write_in_flight(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a host entry's write waiting for its copy";
    HeldCopies copies;
    const Make make = on(weights, [&] { return copies.devices(); }, 3, 0);
    const Req a{prompt_of(5, 300, vocab), 40}, b{prompt_of(7, 300, vocab), 40};
    DiskRoot disk("owed");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    auto model = make(2048, 0);
    // A host tier of 160 MiB, so the written-back entry's slabs pass three quarters of it and it is written at once (write_ahead).
    server::Scheduler sched(*model, tok, 1, 64, 0, true, (size_t)160 << 20, nullptr, 0, false, options);
    std::thread runner([&] { sched.run(); });
    server::Scheduler::Stats before, held, quiet, later;
    try {
        within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
        drain(*sched.submit(a.prompt, params_of(a)));
        within_disk_wait([&] { return !sched.stats().disk_in_flight; }, what + ": the first donor's writes");
        // The second request takes the first donor's room, which writes it back to host memory.
        before = sched.stats();
        copies.hold(true);
        drain(*sched.submit(b.prompt, params_of(b)));
        held = copies.rounds_held(sched, what);
        copies.hold(false);
        within_disk_wait([&] { return !sched.stats().disk_in_flight; }, what + ": the host entry's write");
        quiet = sched.stats();
    } catch (...) {
        copies.hold(false);
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    later = sched.stats();
    require(held.disk_in_flight == 1 && held.disk_bytes_written == before.disk_bytes_written,
            what + ": " + std::to_string(held.disk_in_flight) + " calls in flight and " + std::to_string(held.disk_bytes_written - before.disk_bytes_written) + " bytes written while the copy was held, against 1 and 0");
    require(quiet.disk_bytes_written > held.disk_bytes_written, what + ": the owed write was not made");
    require(quiet.host_bytes_moved > 0, what + ": the first donor was not written back to host memory");
    require(later.disk_bytes_written == quiet.disk_bytes_written,
            what + ": " + std::to_string(later.disk_bytes_written - quiet.disk_bytes_written) + " bytes written after the disk tier said nothing was in flight");
    std::cout << "server-resume: " << what << ": counted in flight, nothing written once the disk tier said nothing was\n";
}

// A host entry's write waiting for its copy is the round's write: no other entry's write starts before it.
// An entry sits unwritten in host memory as a conversation's next turn leaves its first turn's donor below it, which goes there too, ranks below the older entry and takes the host tier past three quarters, its copy held from retiring.
void owed_write_first(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a host entry's write waiting for its copy, beside an older entry";
    HeldCopies copies;
    const Make make = on(weights, [&] { return copies.devices(); }, 3, 0);
    const Req a{prompt_of(5, 300, vocab), 40}, b{prompt_of(7, 300, vocab), 40};
    DiskRoot disk("owed-first");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    auto model = make(2048, 0);
    // A host tier of 320 MiB: one entry's slabs stay under three quarters of it and two pass them (write_ahead).
    server::Scheduler sched(*model, tok, 1, 64, 0, true, (size_t)320 << 20, nullptr, 0, false, options);
    std::thread runner([&] { sched.run(); });
    server::Scheduler::Stats one, owed, quiet;
    try {
        within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
        drain(*sched.submit(b.prompt, params_of(b)));
        // The first conversation's donor goes to host memory as the second's is kept, its copy landing before the next request.
        const Reply first = drain(*sched.submit(a.prompt, params_of(a)));
        within_a_minute([&] { return sched.stats().host_donors == 1 && copies.submitted(); }, what + ": the first conversation's donor in host memory");
        one = sched.stats();
        // The second conversation's next turn leaves its first turn's donor below it, which goes to host memory and is written first; while its copy is held, it is the one write in flight and nothing is written.
        Req again{a.prompt, 40};
        for (uint32_t id : ids_of(first)) again.prompt.push_back(id);
        const std::vector<uint32_t> more = prompt_of(11, 30, vocab);
        again.prompt.insert(again.prompt.end(), more.begin(), more.end());
        copies.hold(true);
        drain(*sched.submit(again.prompt, params_of(again)));
        owed = copies.rounds_held(sched, what);
        copies.hold(false);
        within_disk_wait([&] { return !sched.stats().disk_in_flight; }, what + ": the host entry's write");
        quiet = sched.stats();
    } catch (...) {
        copies.hold(false);
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    require(one.host_donors == 1 && one.disk_bytes_written == 0, what + ": " + std::to_string(one.host_donors) + " entries in host memory and " + std::to_string(one.disk_bytes_written) + " bytes written, against 1 and 0");
    require(owed.disk_in_flight == 1 && owed.disk_bytes_written == 0,
            what + ": " + std::to_string(owed.disk_in_flight) + " calls in flight and " + std::to_string(owed.disk_bytes_written) + " bytes of another entry written while the owed write waited for its copy, against 1 and 0");
    require(quiet.disk_bytes_written > 0, what + ": the owed write was not made");
    std::cout << "server-resume: " << what << ": nothing written before it, " << quiet.disk_bytes_written / 1024 << " KiB written once its copy landed\n";
}

// A job's donor supersedes the request's donor of the same conversation (one copy per conversation in each tier): on 16 blocks, C's donor and A's request donor and, read again, A's job's donor of 384 tokens.
// An 800-token request then takes a donor's room: A's superseded donor goes though C is older, and is not copied to host memory, so C's repeat forks 256 tokens, A's follow-up its job's 384, and every reply is its reply alone.
void superseded_donor(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    for (const size_t host : {(size_t)0, (size_t)1 << 30}) {
        const std::string what = std::string("a superseded donor") + (host ? " with a host tier" : "");
        const Req c{prompt_of(3, 300, vocab), 40}, a{prompt_of(5, 300, vocab), 100}, big{prompt_of(9, 800, vocab), 40};
        auto model = make(2048, 0);
        Reply a_reply, c_again_reply, follow_reply;
        std::vector<uint32_t> next, c_again;
        size_t c_reused = 0, follow_reused = 0;
        server::Scheduler::Stats stats;
        {
            // Four at once, so the donor count, which max_seqs bounds, evicts nothing here.
            server::Scheduler sched(*model, tok, 4, 64, 0, false, host);
            std::thread runner([&] { sched.run(); });
            try {
                drain(*sched.submit(c.prompt, params_of(c)));
                const auto h = sched.submit(a.prompt, params_of(a));
                a_reply = drain(*h);
                next = a.prompt;
                for (uint32_t id : ids_of(a_reply)) next.push_back(id);
                next.push_back(1);
                next.push_back(2);
                sched.follow(h, next, true);
                const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
                while (sched.stats().reprefills == 0) {
                    require(std::chrono::steady_clock::now() < until, what + ": the reply was not read again in 60 seconds");
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                drain(*sched.submit(big.prompt, params_of(big)));
                c_again = c.prompt;
                const std::vector<uint32_t> more = prompt_of(7, 30, vocab);
                c_again.insert(c_again.end(), more.begin(), more.end());
                const auto ca = sched.submit(c_again, params_of(Req{c_again, 32}));
                c_again_reply = drain(*ca);
                c_reused = ca->reused();
                stats = sched.stats();
                std::vector<uint32_t> follow = next;
                const std::vector<uint32_t> tail = prompt_of(6, 30, vocab);
                follow.insert(follow.end(), tail.begin(), tail.end());
                const auto f = sched.submit(follow, params_of(Req{follow, 32}));
                follow_reply = drain(*f);
                follow_reused = f->reused();
                next = follow;
                ledger(sched.stats(), *model, what);
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
        }
        require(c_reused == 2 * kBlock, what + ": the older conversation's repeat reused " + std::to_string(c_reused) + " tokens, against " + std::to_string(2 * kBlock));
        require(follow_reused == 3 * kBlock, what + ": the follow-up reused " + std::to_string(follow_reused) + " tokens, against " + std::to_string(3 * kBlock));
        require(stats.host_donors == 0 && stats.host_bytes_moved == 0,
                what + ": " + std::to_string(stats.host_donors) + " donors in host memory and " + std::to_string(stats.host_bytes_moved) + " bytes moved");
        auto fresh = make(2048, 0);
        same(serve(*fresh, tok, 3, {{Req{c_again, 32}}})[0], c_again_reply, what + ", the older conversation's repeat");
        fresh = make(2048, 0);
        same(serve(*fresh, tok, 3, {{Req{next, 32}}})[0], follow_reply, what + ", the follow-up");
    }
}

// One copy per conversation in host memory: conversation A takes two turns, each reply read again, so its second job's donor supersedes its second request's donor and the first job's, beside an unrelated conversation C.
// A request needing the whole pool of 16 blocks evicts every donor, host memory keeps C's and A's second job's alone, and C's repeat and A's third turn fork 256 and 384 tokens from host memory, every reply its reply alone.
void one_copy_per_conversation(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "one copy per conversation in host memory";
    const Req c{prompt_of(3, 300, vocab), 40}, a{prompt_of(5, 300, vocab), 40}, big{prompt_of(9, 2000, vocab), 40};
    auto model = make(2048, 0);
    std::vector<uint32_t> next, c_again;
    Reply c_again_reply, third_reply;
    size_t c_reused = 0, third_reused = 0, kept = 0;
    {
        server::Scheduler sched(*model, tok, 4, 64, 0, false, (size_t)1 << 30);
        std::thread runner([&] { sched.run(); });
        try {
            drain(*sched.submit(c.prompt, params_of(c)));
            next = a.prompt;
            for (size_t turn = 1; turn <= 2; ++turn) {
                const auto h = sched.submit(next, params_of(Req{next, 40}));
                for (uint32_t id : ids_of(drain(*h))) next.push_back(id);
                next.push_back(1);
                next.push_back(2);
                sched.follow(h, next, true);
                const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
                while (sched.stats().reprefills < turn) {
                    require(std::chrono::steady_clock::now() < until, what + ": a reply was not read again in 60 seconds");
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                if (turn == 1) {
                    const std::vector<uint32_t> tail = prompt_of(6, 30, vocab);
                    next.insert(next.end(), tail.begin(), tail.end());
                }
            }
            drain(*sched.submit(big.prompt, params_of(big)));
            kept = sched.stats().host_donors;
            c_again = c.prompt;
            const std::vector<uint32_t> more = prompt_of(7, 30, vocab);
            c_again.insert(c_again.end(), more.begin(), more.end());
            const auto ca = sched.submit(c_again, params_of(Req{c_again, 32}));
            c_again_reply = drain(*ca);
            c_reused = ca->reused();
            const std::vector<uint32_t> tail = prompt_of(8, 30, vocab);
            next.insert(next.end(), tail.begin(), tail.end());
            const auto t = sched.submit(next, params_of(Req{next, 32}));
            third_reply = drain(*t);
            third_reused = t->reused();
            ledger(sched.stats(), *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(kept == 2, what + ": " + std::to_string(kept) + " donors in host memory once every donor was evicted, against 2");
    require(c_reused == 2 * kBlock, what + ": the older conversation's repeat reused " + std::to_string(c_reused) + " tokens, against " + std::to_string(2 * kBlock));
    require(third_reused == 3 * kBlock, what + ": the third turn reused " + std::to_string(third_reused) + " tokens, against " + std::to_string(3 * kBlock));
    auto fresh = make(2048, 0);
    same(serve(*fresh, tok, 3, {{Req{c_again, 32}}})[0], c_again_reply, what + ", the older conversation's repeat");
    fresh = make(2048, 0);
    same(serve(*fresh, tok, 3, {{Req{next, 32}}})[0], third_reply, what + ", the third turn");
}

// A job promotes a host copy only while no request runs (docs/SERVER.md, Protocol): A's donor, evicted to host memory by a request needing the whole pool of 16 blocks, is the source of A's read-again job, given while B decodes 200 tokens.
// No copy is promoted while B decodes, and once B has ended the job promotes A's copy and completes, B's reply its reply alone.
void job_promotes_at_idle(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a job's promotion beside a decoding request";
    const Req a{prompt_of(5, 300, vocab), 40}, big{prompt_of(9, 2000, vocab), 40}, b{prompt_of(4, 40, vocab), 200};
    auto model = make(2048, 0);
    Reply b_reply;
    server::Scheduler::Stats during, after;
    {
        server::Scheduler sched(*model, tok, 4, 64, 0, false, (size_t)1 << 30);
        std::shared_ptr<server::Request> h, o;
        std::vector<uint32_t> next;
        size_t b_passes = 0;   // retired passes holding B, under `handles`
        std::mutex handles;
        // B's own retired passes give the job at its 20th and read the counts at its 120th, on the scheduler's thread, so B decodes at both whatever the host's sleep granularity.
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            std::lock_guard<std::mutex> lock(handles);
            if (!o || std::find(t.requests.begin(), t.requests.end(), o.get()) == t.requests.end()) return;
            ++b_passes;
            if (b_passes == 20) sched.follow(h, next, true);
            if (b_passes == 120) during = sched.stats();
        };
        std::thread runner([&] { sched.run(); });
        try {
            h = sched.submit(a.prompt, params_of(a));
            next = a.prompt;
            for (uint32_t id : ids_of(drain(*h))) next.push_back(id);
            next.push_back(1);
            next.push_back(2);
            drain(*sched.submit(big.prompt, params_of(big)));
            {
                std::lock_guard<std::mutex> lock(handles);
                o = sched.submit(b.prompt, params_of(b));
            }
            b_reply = drain(*o);
            {
                std::lock_guard<std::mutex> lock(handles);
                require(b_passes >= 120, what + ": B ended after " + std::to_string(b_passes) + " passes, against at least 120");
            }
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
            while (sched.stats().reprefills == 0) {
                require(std::chrono::steady_clock::now() < until, what + ": the job did not complete in 60 seconds once B had ended");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            after = sched.stats();
            ledger(after, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(during.host_hits == 0 && during.reprefills == 0, what + ": " + std::to_string(during.host_hits) + " promotions and " + std::to_string(during.reprefills) + " completed jobs while B decoded, against none");
    require(after.host_hits == 1, what + ": " + std::to_string(after.host_hits) + " promotions once B had ended, against 1");
    auto fresh = make(2048, 0);
    same(serve(*fresh, tok, 3, {{b}})[0], b_reply, what + ", B");
}

// Host memory keeps the conversations that came back against newcomers (Scheduler::write_back): one request at a time, each finished request's donor evicting the one before it, each host copy one 64 MiB slab.
// X' repeats X and so came back, then new prompts Y, Z and W evict donors; X''s copy outranks every newcomer (Scheduler::rank), so with room for one Z's repeat forks nothing and X'' forks X'.
void conversations_that_came_back(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    for (const size_t slabs : {(size_t)2, (size_t)1}) {
        const std::string what = "host memory for " + std::to_string(slabs) + " cop" + (slabs == 1 ? "y" : "ies") + " keeping conversations that came back";
        const std::vector<uint32_t> x = prompt_of(5, 300, vocab), y = prompt_of(3, 300, vocab), z = prompt_of(9, 300, vocab), w = prompt_of(11, 300, vocab);
        std::vector<uint32_t> x1 = x;
        const std::vector<uint32_t> t1 = prompt_of(6, 200, vocab);
        x1.insert(x1.end(), t1.begin(), t1.end());
        std::vector<uint32_t> x2 = x1, z1 = z;
        const std::vector<uint32_t> t2 = prompt_of(7, 30, vocab);
        x2.insert(x2.end(), t2.begin(), t2.end());
        z1.insert(z1.end(), t2.begin(), t2.end());
        const std::vector<std::vector<uint32_t>> order = slabs == 2 ? std::vector<std::vector<uint32_t>>{x, x1, y, z, w, x2} : std::vector<std::vector<uint32_t>>{x, x1, y, z, w, z1, x2};
        auto model = make(2048, 0);
        std::vector<Reply> replies;
        std::vector<size_t> reused;
        {
            server::Scheduler sched(*model, tok, 1, 64, 0, false, slabs * ((size_t)64 << 20));
            std::thread runner([&] { sched.run(); });
            try {
                for (const auto& p : order) {
                    const auto h = sched.submit(p, params_of(Req{p, 20}));
                    replies.push_back(drain(*h));
                    reused.push_back(h->reused());
                }
                ledger(sched.stats(), *model, what);
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
        }
        const std::vector<size_t> want = slabs == 2 ? std::vector<size_t>{0, 2 * kBlock, 0, 0, 0, 3 * kBlock} : std::vector<size_t>{0, 2 * kBlock, 0, 0, 0, 0, 3 * kBlock};
        for (size_t i = 0; i < order.size(); ++i) {
            require(reused[i] == want[i], what + ": request " + std::to_string(i) + " reused " + std::to_string(reused[i]) + " tokens, against " + std::to_string(want[i]));
            auto fresh = make(2048, 0);
            same(serve(*fresh, tok, 1, {{Req{order[i], 20}}})[0], replies[i], what + ", request " + std::to_string(i));
        }
    }
}

// The donor count gives up the donors a job's donor supersedes: with two at most, A's job completing gives up A's request's donor, not an unrelated C's.
// So a prompt repeating C forks its 256 tokens, A's follow-up forks the job's 384, and with a host tier nothing has been copied to host memory.

// A waiting request's matched device donor or host copy stays pinned while an earlier request in the same admission pass promotes from host memory (Cache::pin_waiting).
// Tested in both tiers behind short blockers so two requests wait together: C promotes by evicting idle rank-2 A rather than waiting B, and A's write-back skips waiting D in a two-slab host tier.
void waiting_holders_pinned(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const size_t slab = infer::Model::host_slab_bytes();
    const std::vector<uint32_t> a = prompt_of(5, 300, vocab), b = prompt_of(3, 300, vocab), c = prompt_of(9, 300, vocab), d = prompt_of(11, 300, vocab), e = prompt_of(13, 300, vocab);
    const std::vector<uint32_t> long_tail = prompt_of(6, 200, vocab), tail = prompt_of(7, 30, vocab);
    auto extend = [&](const std::vector<uint32_t>& base, const std::vector<uint32_t>& add) {
        std::vector<uint32_t> out = base;
        out.insert(out.end(), add.begin(), add.end());
        return out;
    };
    const std::vector<uint32_t> a1 = extend(a, long_tail), e1 = extend(e, long_tail), b1 = extend(b, tail), c1 = extend(c, tail), d1 = extend(d, tail);
    const std::vector<uint32_t> blk1 = prompt_of(17, 10, vocab);
    auto fresh_reply = [&](const std::vector<uint32_t>& prompt, int cap) {
        auto m = make(2048, 0);
        return serve(*m, tok, 1, {{Req{prompt, cap}}})[0];
    };
    const Reply ref_b1 = fresh_reply(b1, 10), ref_c1 = fresh_reply(c1, 10), ref_d1 = fresh_reply(d1, 10);

    // 1. Device donor pinned against an idle back=true donor during a concurrent promotion.
    {
        const std::string what = "waiting request's device donor pinned against idle rank-2 donor";
        auto model = make(2048, 0);
        Reply rb, rc;
        size_t reused_b = 0, reused_c = 0;
        server::Scheduler::Stats before{}, after{};
        {
            server::Scheduler sched(*model, tok, 2, 64, 0, false, 4 * slab);
            std::mutex mu;
            bool armed = false;
            std::shared_ptr<server::Request> hc, hb;
            // Submit both waiters on the scheduler thread as a 1-token trigger (< kBlock) retires so both enter admit_waiting together with 2 free seats.
            sched.on_retire = [&](const server::Scheduler::Retired&) {
                std::lock_guard<std::mutex> lk(mu);
                if (!armed) return;
                armed = false;
                hc = sched.submit(c1, params_of(Req{c1, 10}));
                hb = sched.submit(b1, params_of(Req{b1, 10}));
            };
            std::thread runner([&] { sched.run(); });
            try {
                for (const auto& pr : {a, a1, c, b}) drain(*sched.submit(pr, params_of(Req{pr, 10})));
                before = sched.stats();
                { std::lock_guard<std::mutex> lk(mu); armed = true; }
                drain(*sched.submit(blk1, params_of(Req{blk1, 1})));
                std::shared_ptr<server::Request> c_req, b_req;
                { std::lock_guard<std::mutex> lk(mu); c_req = hc; b_req = hb; }
                require(c_req && b_req, what + ": trigger did not submit both waiting requests");
                rc = drain(*c_req);
                rb = drain(*b_req);
                hc = c_req;
                hb = b_req;
                reused_c = hc->reused();
                reused_b = hb->reused();
                after = sched.stats();
                ledger(after, *model, what);
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
        }
        same(ref_c1, rc, what + ", C");
        same(ref_b1, rb, what + ", B");
        require(reused_c == 2 * kBlock && reused_b == 2 * kBlock,
                what + ": reused C=" + std::to_string(reused_c) + " B=" + std::to_string(reused_b));
        const size_t promos = after.host_hits - before.host_hits;
        require(promos == 1, what + ": expected 1 host promotion (B kept on device), got " + std::to_string(promos));
    }

    // 2. Host copy pinned against an idle rank-2 donor's write-back in a 2-slab host tier.
    {
        const std::string what = "waiting request's host copy pinned against idle rank-2 write-back";
        auto model = make(2048, 0);
        Reply rc, rd;
        size_t reused_c = 0, reused_d = 0;
        server::Scheduler::Stats before{}, after{};
        {
            server::Scheduler sched(*model, tok, 2, 64, 0, false, 2 * slab);
            std::mutex mu;
            bool armed = false;
            std::shared_ptr<server::Request> hc, hd;
            sched.on_retire = [&](const server::Scheduler::Retired&) {
                std::lock_guard<std::mutex> lk(mu);
                if (!armed) return;
                armed = false;
                hc = sched.submit(c1, params_of(Req{c1, 10}));
                hd = sched.submit(d1, params_of(Req{d1, 10}));
            };
            std::thread runner([&] { sched.run(); });
            try {
                for (const auto& pr : {a, a1, e, e1, c, d}) drain(*sched.submit(pr, params_of(Req{pr, 10})));
                before = sched.stats();
                { std::lock_guard<std::mutex> lk(mu); armed = true; }
                drain(*sched.submit(blk1, params_of(Req{blk1, 1})));
                std::shared_ptr<server::Request> c_req, d_req;
                { std::lock_guard<std::mutex> lk(mu); c_req = hc; d_req = hd; }
                require(c_req && d_req, what + ": trigger did not submit both waiting requests");
                rc = drain(*c_req);
                rd = drain(*d_req);
                hc = c_req;
                hd = d_req;
                reused_c = hc->reused();
                reused_d = hd->reused();
                after = sched.stats();
                ledger(after, *model, what);
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
        }
        same(ref_c1, rc, what + ", C");
        same(ref_d1, rd, what + ", D");
        require(reused_c == 2 * kBlock && reused_d == 2 * kBlock,
                what + ": reused C=" + std::to_string(reused_c) + " D=" + std::to_string(reused_d));
        const size_t promos = after.host_hits - before.host_hits;
        require(promos == 2, what + ": expected 2 host promotions, got " + std::to_string(promos));
    }
}

void count_gives_up_superseded(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    for (const size_t host : {(size_t)0, (size_t)1 << 30}) {
        const std::string what = std::string("the donor count giving up a superseded donor") + (host ? " with a host tier" : "");
        const Req c{prompt_of(3, 300, vocab), 40}, a{prompt_of(5, 300, vocab), 100};
        auto model = make(2048, 0);
        std::vector<uint32_t> next, c_again, follow;
        Reply c_again_reply, follow_reply;
        size_t c_reused = 0, follow_reused = 0;
        server::Scheduler::Stats stats;
        {
            server::Scheduler sched(*model, tok, 2, 64, 0, false, host);
            std::thread runner([&] { sched.run(); });
            try {
                drain(*sched.submit(c.prompt, params_of(c)));
                const auto h = sched.submit(a.prompt, params_of(a));
                next = a.prompt;
                for (uint32_t id : ids_of(drain(*h))) next.push_back(id);
                next.push_back(1);
                next.push_back(2);
                sched.follow(h, next, true);
                const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
                while (sched.stats().reprefills == 0) {
                    require(std::chrono::steady_clock::now() < until, what + ": the reply was not read again in 60 seconds");
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                stats = sched.stats();
                c_again = c.prompt;
                const std::vector<uint32_t> more = prompt_of(7, 30, vocab);
                c_again.insert(c_again.end(), more.begin(), more.end());
                const auto ca = sched.submit(c_again, params_of(Req{c_again, 32}));
                c_again_reply = drain(*ca);
                c_reused = ca->reused();
                follow = next;
                const std::vector<uint32_t> tail = prompt_of(6, 30, vocab);
                follow.insert(follow.end(), tail.begin(), tail.end());
                const auto f = sched.submit(follow, params_of(Req{follow, 32}));
                follow_reply = drain(*f);
                follow_reused = f->reused();
                ledger(sched.stats(), *model, what);
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
        }
        require(stats.host_donors == 0 && stats.host_bytes_moved == 0,
                what + ": " + std::to_string(stats.host_donors) + " donors in host memory and " + std::to_string(stats.host_bytes_moved) + " bytes moved once the job completed");
        require(c_reused == 2 * kBlock, what + ": the older conversation's repeat reused " + std::to_string(c_reused) + " tokens, against " + std::to_string(2 * kBlock));
        require(follow_reused == 3 * kBlock, what + ": the follow-up reused " + std::to_string(follow_reused) + " tokens, against " + std::to_string(3 * kBlock));
        auto fresh = make(2048, 0);
        same(serve(*fresh, tok, 3, {{Req{c_again, 32}}})[0], c_again_reply, what + ", the older conversation's repeat");
        fresh = make(2048, 0);
        same(serve(*fresh, tok, 3, {{Req{follow, 32}}})[0], follow_reply, what + ", the follow-up");
    }
}

// A host copy that a job's donor of the same history renews stands for that donor again: J1, A's job donor evicted to host memory, is promoted by a regenerated reply whose job supersedes J1's copy, and long requests press host memory twice.
// The renewed copy is not taken as superseded, so A's follow-up forks its 384 tokens from host memory; every reply is its reply alone.
void renewed_copy_current(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a renewed host copy standing for its donor";
    const Req a{prompt_of(5, 300, vocab), 100};
    auto model = make(2048, 0);
    std::vector<uint32_t> next, follow;
    Reply a_reply, regen_reply, follow_reply;
    size_t regen_reused = 0, follow_reused = 0;
    {
        server::Scheduler sched(*model, tok, 4, 64, 0, false, (size_t)2 << 26);
        std::thread runner([&] { sched.run(); });
        const auto read_again = [&](size_t n) {
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
            while (sched.stats().reprefills < n) {
                require(std::chrono::steady_clock::now() < until, what + ": a reply was not read again in 60 seconds");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        };
        const auto long_request = [&](int seed) {
            const std::vector<uint32_t> p = prompt_of(seed, 2000, vocab);
            drain(*sched.submit(p, params_of(Req{p, 40})));
        };
        try {
            const auto h = sched.submit(a.prompt, params_of(a));
            a_reply = drain(*h);
            next = a.prompt;
            for (uint32_t id : ids_of(a_reply)) next.push_back(id);
            next.push_back(1);
            next.push_back(2);
            sched.follow(h, next, true);
            read_again(1);
            long_request(9);
            const auto g = sched.submit(a.prompt, params_of(a));
            regen_reply = drain(*g);
            regen_reused = g->reused();
            sched.follow(g, next, true);
            read_again(2);
            long_request(10);
            long_request(11);
            long_request(12);
            follow = next;
            const std::vector<uint32_t> tail = prompt_of(6, 30, vocab);
            follow.insert(follow.end(), tail.begin(), tail.end());
            const auto f = sched.submit(follow, params_of(Req{follow, 32}));
            follow_reply = drain(*f);
            follow_reused = f->reused();
            ledger(sched.stats(), *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    same(regen_reply, a_reply, what + ", the regenerated reply against the first");
    require(regen_reused == 2 * kBlock, what + ": the regenerated reply reused " + std::to_string(regen_reused) + " tokens, against " + std::to_string(2 * kBlock));
    require(follow_reused == 3 * kBlock, what + ": the follow-up reused " + std::to_string(follow_reused) + " tokens, against " + std::to_string(3 * kBlock));
    auto fresh = make(2048, 0);
    same(serve(*fresh, tok, 3, {{Req{follow, 32}}})[0], follow_reply, what + ", the follow-up");
}

// A promotion that evicts the device donor a request would otherwise fork: with host memory for one copy, making room for a host copy evicts the second request's donor, whose copy wants the memory the first holds.
// The copy being promoted keeps it (A18 in docs/CACHE-PLAN.md), so the promotion succeeds, the evicted donor is not kept, and every request gives its reply alone.
void failed_promotion(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const Req a{prompt_of(5, 300, vocab), 40};
    std::vector<uint32_t> fork = a.prompt;
    fork.resize(kBlock);
    const std::vector<uint32_t> tail = prompt_of(9, 200, vocab);
    fork.insert(fork.end(), tail.begin(), tail.end());
    std::vector<uint32_t> again = a.prompt;
    const std::vector<uint32_t> more = prompt_of(6, 30, vocab);
    again.insert(again.end(), more.begin(), more.end());
    const std::vector<Req> reqs = {a, Req{fork, 40}, Req{again, 32}};
    auto model = make(1024, 0);
    server::Scheduler::Stats stats;
    const std::vector<Reply> got = serve(*model, tok, 1, {{reqs[0]}, {reqs[1]}, {reqs[2]}}, &stats, 0, (size_t)64 << 20);
    for (size_t i = 0; i < reqs.size(); ++i) {
        auto fresh = make(1024, 0);
        same(serve(*fresh, tok, 1, {{reqs[i]}})[0], got[i], "a promotion beside the donor it evicts, request " + std::to_string(i));
    }
    require(stats.host_hits == 1 && stats.host_donors == 1, "a promotion beside the donor it evicts: " + std::to_string(stats.host_hits) + " promotions and " +
                                                            std::to_string(stats.host_donors) + " donors in host memory, against 1 and 1");
}

// The next restore point down (N9 in docs/CACHE-PLAN.md): a conversation's two turns in host memory, the second's copy of 512 rows failing its promotion once, so the third turn forks the first's 256 rather than computing them.
void next_candidate(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a promotion failing, the next restore point down";
    std::shared_ptr<FailingCopies> failing;
    const Make make = on(weights, [&] {
        failing = std::make_shared<FailingCopies>();
        failing->set_threads(1);
        return std::vector<backend::BackendPtr>{failing};
    });
    const Req a{prompt_of(5, 300, vocab), 40}, filler{prompt_of(9, 800, vocab), 20};
    Req b{a.prompt, 40}, c;
    size_t reused = 0;
    Reply got;
    {
        auto model = make(1024, 0);
        server::Scheduler sched(*model, tok, 3, 64, 0, false, (size_t)1 << 30);
        std::thread runner([&] { sched.run(); });
        try {
            for (uint32_t id : ids_of(drain(*sched.submit(a.prompt, params_of(a))))) b.prompt.push_back(id);
            const std::vector<uint32_t> more = prompt_of(6, 200, vocab);
            b.prompt.insert(b.prompt.end(), more.begin(), more.end());
            c = Req{b.prompt, 32};
            for (uint32_t id : ids_of(drain(*sched.submit(b.prompt, params_of(b))))) c.prompt.push_back(id);
            const std::vector<uint32_t> again = prompt_of(7, 30, vocab);
            c.prompt.insert(c.prompt.end(), again.begin(), again.end());
            // An 820-token request takes the pool, so both turns' donors go to host memory: the first's 256 prompt rows, the second's 512.
            drain(*sched.submit(filler.prompt, params_of(filler)));
            require(sched.stats().host_donors == 2, what + ": " + std::to_string(sched.stats().host_donors) + " donors in host memory, against 2");
            failing->fail_writes = 1;
            const auto f = sched.submit(c.prompt, params_of(c));
            got = drain(*f);
            reused = f->reused();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    std::cout << "server-resume: " << what << ": reused " << reused << " tokens\n";
    require(reused == 2 * kBlock, what + ": reused " + std::to_string(reused) + " tokens, against the first turn's 256");
    auto fresh = make(1024, 0);
    same(serve(*fresh, tok, 3, {{c}})[0], got, what + ", the third turn");
}

// A cut ranks its conversation's uncut history first to go (step 9 of docs/CACHE-PLAN.md): X, then a longer conversation L, then L's next turn cut to its first block and 100 tokens, which names L's first dropped row.
// L's donor is then superseded, so a request needing one donor's room takes it rather than the older X, and X's repeat forks its 256 tokens; every reply is its reply alone.
void cut_ranked_out(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a cut's uncut history ranked out";
    const Req x{prompt_of(3, 300, vocab), 20}, l{prompt_of(5, 500, vocab), 20}, y{prompt_of(9, 1100, vocab), 20};
    Req cut{std::vector<uint32_t>(l.prompt.begin(), l.prompt.begin() + kBlock), 20}, again{x.prompt, 32};
    const std::vector<uint32_t> tail = prompt_of(7, 100, vocab), more = prompt_of(8, 30, vocab);
    cut.prompt.insert(cut.prompt.end(), tail.begin(), tail.end());
    again.prompt.insert(again.prompt.end(), more.begin(), more.end());
    // The uncut prompt through its first dropped row: L's prompt agrees with it there, so L's donor holds that row.
    const std::vector<uint32_t> dropped(l.prompt.begin(), l.prompt.begin() + kBlock + 1);
    size_t reused = 0;
    std::vector<Reply> got;
    {
        auto model = make(2048, 0);
        server::Scheduler sched(*model, tok, 3, 64);
        std::thread runner([&] { sched.run(); });
        try {
            got.push_back(drain(*sched.submit(x.prompt, params_of(x))));
            got.push_back(drain(*sched.submit(l.prompt, params_of(l))));
            got.push_back(drain(*sched.submit(cut.prompt, params_of(cut), std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), dropped)));
            // A 1120-token request takes nine of 16 blocks, where seven are free and the cut turn's donor gives one, which it shares with L: one more donor's room.
            got.push_back(drain(*sched.submit(y.prompt, params_of(y))));
            const auto h = sched.submit(again.prompt, params_of(again));
            got.push_back(drain(*h));
            reused = h->reused();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    std::cout << "server-resume: " << what << ": X's repeat reused " << reused << " tokens\n";
    require(reused == 2 * kBlock, what + ": X's repeat reused " + std::to_string(reused) + " tokens, against its 256");
    const std::vector<Req> reqs{x, l, cut, y, again};
    for (size_t i = 0; i < reqs.size(); ++i) {
        auto fresh = make(2048, 0);
        same(serve(*fresh, tok, 3, {{reqs[i]}})[0], got[i], what + ", request " + std::to_string(i));
    }
}

// A finished donor keeps the whole blocks its next turn's ids share with it (design review, 2026-10-20 08:29): one request of 600 prompt and 200 generated tokens, its donor seven blocks.
// A next turn without the reply's reasoning keeps the prompt's four, one with the reply all seven, a token changed at 300 two, and none given (a raw continuation) seven.
void trims_finished_donor(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    enum class Next { stripped, kept, changed, none };
    for (const Next next : {Next::stripped, Next::kept, Next::changed, Next::none}) {
        const std::string what = std::string("a finished donor trimmed to its next turn, ") +
                                 (next == Next::stripped ? "the reply's reasoning left out" : next == Next::kept ? "the reply kept" : next == Next::changed ? "a token changed" : "no next turn given");
        const Req first{prompt_of(5, 600, vocab), 200}, other{prompt_of(9, 40, vocab), 1900};
        auto model = make(4096, 0);
        size_t blocks = 0, readings = 0;
        bool given = false;
        {
            // One request at a time, so the job its next turn starts waits while the other request decodes its 1900 tokens and leaves the donors as the trim made them.
            // The ids are given and the donors read at that request's retiring passes, on the scheduler's thread, so both fall while it holds the seat however the test's thread is scheduled; once it ends, its history takes the one donor's place.
            server::Scheduler sched(*model, tok, 1, 64);
            std::mutex m;
            std::shared_ptr<server::Request> h, o;
            std::vector<uint32_t> ids;
            sched.on_retire = [&](const server::Scheduler::Retired& t) {
                std::lock_guard<std::mutex> lock(m);
                if (!o || std::find(t.requests.begin(), t.requests.end(), o.get()) == t.requests.end()) return;
                if (!given) {
                    if (next != Next::none) sched.follow(h, ids, true);
                    given = true;
                    return;
                }
                blocks = sched.stats().donor_blocks[0];
                ++readings;
            };
            std::thread runner([&] { sched.run(); });
            try {
                const auto f = sched.submit(first.prompt, params_of(first));
                std::vector<uint32_t> history = first.prompt;
                for (uint32_t id : ids_of(drain(*f))) history.push_back(id);
                std::shared_ptr<server::Request> other_h;
                {
                    std::lock_guard<std::mutex> lock(m);
                    const auto joined = [](std::vector<uint32_t> a, const std::vector<uint32_t>& b) { a.insert(a.end(), b.begin(), b.end()); return a; };
                    ids = history;
                    if (next == Next::stripped) ids = joined(first.prompt, prompt_of(11, 100, vocab));
                    if (next == Next::kept) ids = joined(history, prompt_of(11, 30, vocab));
                    if (next == Next::changed) ids[300] = (ids[300] + 1) % vocab;
                    h = f;
                    o = other_h = sched.submit(other.prompt, params_of(other));
                }
                drain(*other_h);
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
        }
        const size_t want = next == Next::stripped ? 4 : next == Next::changed ? 2 : 7;
        require(given && readings, what + ": the other request's passes did not retire after its first");
        require(blocks == want, what + ": the donor holds " + std::to_string(blocks) + " blocks, against " + std::to_string(want));
        std::cout << "server-resume: " << what << ": the donor holds " << blocks << " blocks\n";
    }
}

// A paused request's donor is not trimmed by its next turn's ids (design review, 2026-10-20 08:29): take_back's three requests, the paused one given whole ids that share none of its blocks while it waits.
// It still takes its donor back whole, recomputing nothing, and every reply is its reply alone.
void keeps_paused_donor(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a paused request given its next turn's ids";
    const size_t pool = 13 * kBlock;
    const Req a{prompt_of(1, 40, vocab)}, c{prompt_of(3, 20, vocab), 360};
    const Req b = stopping(make, tok, pool, {}, Req{prompt_of(2, 60, vocab)}, 420);
    std::vector<Reply> alone;
    for (const Req& r : {a, b, c}) {
        auto fresh = make(pool, 0);
        alone.push_back(serve(*fresh, tok, 3, {{r}})[0]);
    }
    auto model = make(pool, 0);
    std::vector<Reply> got;
    server::Scheduler::Stats s;
    bool given = false;
    {
        server::Scheduler sched(*model, tok, 3, 64);
        std::vector<uint32_t> ids = b.prompt;
        const std::vector<uint32_t> rest = prompt_of(11, 2 * kBlock, vocab);
        ids.insert(ids.end(), rest.begin(), rest.end());
        // All three submitted before the scheduler starts, as in started_together, so their prompts share its first pass and B reaches its step at 384 tokens before A, whose step then pauses B.
        // Submitted while it runs, A could be admitted alone and B's prompt sliced beside A's replies, so A's step came first and B stalled instead.
        std::vector<std::shared_ptr<server::Request>> hs;
        for (const Req& r : {a, b, c}) hs.push_back(sched.submit(r.prompt, params_of(r)));
        const std::shared_ptr<server::Request> hb = hs[1];
        sched.on_retire = [&](const server::Scheduler::Retired&) {
            if (given || sched.stats().paused == 0) return;
            sched.follow(hb, ids, true);
            given = true;
        };
        std::thread runner([&] { sched.run(); });
        try {
            for (auto& h : hs) got.push_back(drain(*h));
            s = sched.stats();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(given, what + ": the request was never seen paused");
    for (size_t i = 0; i < alone.size(); ++i) same(alone[i], got[i], what + ", request " + std::to_string(i));
    require(s.pauses == 1 && s.taken_back == 1 && s.recomputed == 0,
            what + ": " + std::to_string(s.pauses) + " pauses, " + std::to_string(s.taken_back) + " taken back, " + std::to_string(s.recomputed) + " rows recomputed, against 1, 1 and 0");
    std::cout << "server-resume: " << what << ": its donor taken back whole\n";
}

// The store's writes held at their "write" step (DiskOptions::fault) while `held`, each counted as it reaches the store, until let_go.
struct WriteHold {
    std::mutex m;
    std::condition_variable cv;
    bool held = true;
    size_t entered = 0;
    static std::shared_ptr<WriteHold> on(server::DiskOptions& options, bool held = true) {
        auto h = std::make_shared<WriteHold>();
        h->held = held;
        options.fault = [h](const char* step) {
            std::unique_lock<std::mutex> lk(h->m);
            if (std::string(step) != "write") return false;
            ++h->entered;
            h->cv.notify_all();
            h->cv.wait(lk, [&] { return !h->held; });
            return false;
        };
        return h;
    }
    // Waits until a write has reached the store.
    void reached(const std::string& what) {
        within_disk_wait([&] { std::lock_guard<std::mutex> lk(m); return entered > 0; }, what);
    }
    void let_go() {
        {
            std::lock_guard<std::mutex> lk(m);
            held = false;
        }
        cv.notify_all();
    }
};

// A turn-end write in flight when its donor is trimmed (2026-10-22): one request of 600 prompt and 200 generated tokens, its donor of seven blocks beyond a host tier a byte short of a slab, the next turn's ids the prompt's four blocks.
// With the donor's whole write held at the store across the trim, it stops and the prefix is written again, so no file holds the rows let go; a write whole before the trim stays.
void trim_stops_write(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    for (const bool in_flight : {true, false}) {
        const std::string what = std::string("a finished donor trimmed ") + (in_flight ? "while its write is in flight" : "once its write is whole");
        DiskRoot disk(in_flight ? "trim-write" : "trim-written");
        server::DiskOptions options = disk.options(uint64_t(1) << 30);
        const auto hold = WriteHold::on(options, in_flight);
        const auto let_go = [hold] { hold->let_go(); };
        const Req first{prompt_of(5, 600, vocab), 200};
        auto model = make(4096, 0);
        server::Scheduler sched(*model, tok, 2, 64, 0, false, model->host_bytes(kBlock) - 1, nullptr, 0, true, options);
        std::thread runner([&] { sched.run(); });
        try {
            within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
            const auto h = sched.submit(first.prompt, params_of(first));
            drain(*h);
            if (in_flight) {
                hold->reached(what + ": the donor's write at the store");
            } else {
                within_disk_wait([&] { return sched.stats().moves[(size_t)server::Move::write_whole] >= 1; }, what + ": the donor's file whole");
            }
            sched.follow(h, first.prompt, true);
            // The job its next turn starts reads the prompt's 512 rows in a job's class and keeps them beside the trimmed donor: four blocks each, where the untrimmed donor would make eleven.
            within_a_minute([&] { return sched.stats().reprefills == 1; }, what + ": the job done");
            const size_t held = sched.stats().donor_blocks.empty() ? 0 : sched.stats().donor_blocks[0];
            require(held == 8, what + ": the donors hold " + std::to_string(held) + " blocks, against the trimmed donor's four and the job's four");
            let_go();
            // In flight, the write stops and a second writes the prefix with the job's donor, which supersedes the trimmed one; whole before the trim, the file stays and holds the prefix too.
            const size_t want = in_flight ? 2 : 1;
            within_disk_wait([&] {
                const auto st = sched.stats();
                return st.moves[(size_t)server::Move::write_whole] == 1 && st.moves[(size_t)server::Move::write_started] == want;
            }, what + ": " + std::to_string(want) + " writes started and one file whole");
            const auto st = sched.stats();
            require(st.disk_entries == 1 && !st.moves[(size_t)server::Move::write_failed],
                    what + ": " + std::to_string(st.disk_entries) + " files on disk and " + std::to_string(st.moves[(size_t)server::Move::write_failed]) + " failed writes, against one and none");
        } catch (...) {
            let_go();
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    std::cout << "server-resume: a finished donor trimmed while its write is in flight: the write stopped with no failure counted and the prefix written again\n";
}

// The donor count keeps a donor whose turn-end write is in flight (A19 in docs/CACHE-PLAN.md): one donor at most, a host tier a byte short of a slab, so the disk is a history's only save, and that write held.
// A's donor is being written when B ends, so B's newcomer goes rather than A's and A's repeat forks its 256 tokens, also where B begins with A's first block (`shared`), as under one system prompt; every reply is its reply alone.
void count_keeps_writing(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, bool shared) {
    const std::string what = std::string("the donor count keeping a donor being written") + (shared ? ", the two sharing their first block" : "");
    const Req a{prompt_of(3, 300, vocab), 20};
    Req b{prompt_of(5, 300, vocab), 20};
    if (shared) std::copy(a.prompt.begin(), a.prompt.begin() + kBlock, b.prompt.begin());
    Req again{a.prompt, 32};
    const std::vector<uint32_t> more = prompt_of(8, 30, vocab);
    again.prompt.insert(again.prompt.end(), more.begin(), more.end());
    DiskRoot disk("count-writing");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.idle = std::chrono::hours(1);
    // The writes' chunks wait while held.
    const auto hold = WriteHold::on(options);
    const auto release = [&] { hold->let_go(); };
    size_t reused = 0, reads = 0;
    std::vector<Reply> got;
    {
        auto model = make(2048, 0);
        server::Scheduler sched(*model, tok, 1, 64, 0, false, infer::Model::host_slab_bytes() - 1, nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
            got.push_back(drain(*sched.submit(a.prompt, params_of(a))));
            hold->reached(what + ": A's write started");
            got.push_back(drain(*sched.submit(b.prompt, params_of(b))));
            release();
            within_disk_wait([&] { return !sched.stats().disk_in_flight; }, what + ": A's write ended");
            const auto h = sched.submit(again.prompt, params_of(again));
            got.push_back(drain(*h));
            reused = h->reused();
            reads = sched.stats().moves[(size_t)server::Move::read_started];
        } catch (...) {
            release();
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    std::cout << "server-resume: " << what << ": A's repeat reused " << reused << " tokens\n";
    require(reused == 2 * kBlock, what + ": A's repeat reused " + std::to_string(reused) + " tokens, against its 256");
    // Forked from A's donor on the devices, not read back from A's file: a read would mean the donor count gave A's donor up while its write was in flight.
    require(!reads, what + ": A's repeat read " + std::to_string(reads) + " histories from disk, against none, A's donor being kept");
    const std::vector<Req> reqs{a, b, again};
    for (size_t i = 0; i < reqs.size(); ++i) {
        auto fresh = make(2048, 0);
        same(serve(*fresh, tok, 1, {{reqs[i]}})[0], got[i], what + ", request " + std::to_string(i));
    }
}

void hybrid(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab) {
    const Make one = on(weights, [] { return cpus(1); }, 3);
    const std::vector<Req> three = {{prompt_of(1, 40, vocab)}, {prompt_of(2, 9, vocab)}, {prompt_of(3, 23, vocab)}};
    auto s = alone_then_together(one, tok, 1024, 0, 3, {}, three, "a hybrid model's three uncapped requests");
    no_donors(s, "a hybrid model's three uncapped requests");
    require(s.recomputed > s.pauses * 40, "a hybrid model's three uncapped requests: no resume recomputed a generated token");
    s = alone_then_together(one, tok, 1024, 1, 3, {}, {{prompt_of(1, 4, vocab)}, {prompt_of(2, 384, vocab)}}, "a hybrid model's victim still prefilling");
    no_donors(s, "a hybrid model's victim still prefilling");
    // A follow-up turn repeating a finished request's history forks nothing, so it recomputes that history as its prompt.
    const Req first{prompt_of(5, 20, vocab), 200};
    auto model = one(1024, 0);
    std::vector<uint32_t> again = first.prompt;
    const Reply turn = serve(*model, tok, 3, {{first}})[0];
    for (const auto& t : turn) again.push_back(t.id);
    const std::vector<uint32_t> more = prompt_of(6, 30, vocab);
    again.insert(again.end(), more.begin(), more.end());
    s = alone_then_together(one, tok, 1024, 0, 3, {first}, {{prompt_of(1, 9, vocab)}, {again}}, "a hybrid model's follow-up turn");
    no_donors(s, "a hybrid model's follow-up turn");
    s = alone_then_together(on(weights, [] { return cpus(2); }, 3), tok, 1024, 0, 3, {}, three, "a hybrid model on a two-CPU split");
    no_donors(s, "a hybrid model on a two-CPU split");
    require(s.passes == 3, "a hybrid model on a two-CPU split kept " + std::to_string(s.passes) + " passes in flight, against 3");
    // Paused requests cancelled from the scheduler's thread at the first pass retired after a pause, then the slots and blocks they held taken by as many requests at once.
    model = one(1024, 0);
    {
        server::Scheduler sched(*model, tok, 3, 64);
        std::vector<std::shared_ptr<server::Request>> handles;
        for (const Req& r : three) handles.push_back(sched.submit(r.prompt, params_of(r)));
        std::atomic<bool> cancelled{false};
        sched.on_retire = [&](const server::Scheduler::Retired&) {
            if (cancelled.load() || !sched.stats().pauses) return;
            for (auto& h : handles) h->cancel();
            cancelled.store(true);
        };
        std::thread runner([&] { sched.run(); });
        try {
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
            while (!cancelled.load()) {
                require(std::chrono::steady_clock::now() < until, "a hybrid model's cancelled requests: nothing paused in 60 seconds");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            for (auto& h : handles) {
                collect(*h);
                require(h->finish() == "cancel", "a hybrid model's cancelled request ended with " + h->finish());
            }
            ledger(sched.stats(), *model, "a hybrid model's paused requests cancelled");
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    every_slot_free(*model, tok, vocab, 3, "a hybrid model after paused requests were cancelled");
    require(model->kv_used_bytes() == 0, "a hybrid model's pool holds blocks once its schedulers have stopped");
    // A request cancelled in flight and a stop in flight, on a split of three CPUs.
    for (const bool stop : {false, true}) {
        const std::string what = stop ? "a hybrid model stopped in flight" : "a hybrid model's request cancelled in flight";
        const std::vector<std::shared_ptr<Hooked>> devices = hooked(3);
        auto split = on(weights, [&devices] { return std::vector<backend::BackendPtr>(devices.begin(), devices.end()); }, 3)(1024, 0);
        {
            server::Scheduler sched(*split, tok, 3, 64);
            const Req v{prompt_of(1, 130, vocab), 300};
            const auto hv = sched.submit(v.prompt, params_of(v));
            size_t submits = 0;
            devices.back()->hook = [&] { if (++submits == 10) (stop ? sched.stop() : hv->cancel()); };
            std::thread runner([&] { sched.run(); });
            try {
                const Reply got = collect(*hv);
                require(hv->finish() == "cancel" && got.size() < 300, what + ": it ended with " + hv->finish() + " after " + std::to_string(got.size()) + " tokens");
                if (!stop) ledger(sched.stats(), *split, what);
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
            no_donors(sched.stats(), what);
        }
        devices.back()->hook = nullptr;
        every_slot_free(*split, tok, vocab, 3, what);
        whole_pool_free(*split, 1024, vocab, what);
    }
    // A scheduler that would run more requests at once than the model holds states is refused as it is made.
    bool refused = false;
    try {
        server::Scheduler sched(*model, tok, 4, 64);
    } catch (const std::logic_error& e) {
        refused = std::string(e.what()).find("recurrent state slots") != std::string::npos;
    }
    require(refused, "a scheduler of 4 requests at once over a hybrid model holding 3 states was not refused");
}

namespace fs = std::filesystem;

// Demotion to disk (docs/design/DISK-TIER.md): eight conversations in turn evict each donor to a host tier of four copies, the oldest being written to disk while it stays in host memory and released at once when room is needed.
// So after turn k the disk holds the k - 3 oldest, and with a disk tier of two entries the two newest; every reply is its reply alone, the files in the directory are the entries counted, and a clean exit leaves no directory.
void disk_demotion(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, size_t devices) {
    uint64_t entry_bytes = 0;
    for (const bool small : {false, true}) {
        const std::string what = "demotion to disk on " + std::to_string(devices) + " CPU" + (devices > 1 ? "s" : "") + (small ? ", a disk tier of two entries" : "");
        DiskRoot disk("demotion");
        auto model = make(2048, 0);
        std::vector<Req> reqs;
        for (uint32_t k = 0; k < 8; ++k) reqs.push_back(Req{prompt_of(20 + k, 300, vocab), 20});
        std::vector<Reply> replies;
        server::Scheduler::Stats stats;
        uint64_t file_bytes = 0;
        size_t kv_files = 0, tmp_files = 0;
        {
            const uint64_t cap = small ? 2 * entry_bytes + entry_bytes / 2 : uint64_t(1) << 30;
            server::Scheduler sched(*model, tok, 1, 64, 0, false, 4 * devices * ((size_t)64 << 20), nullptr, 0, false, disk.options(cap));
            std::thread runner([&] { sched.run(); });
            try {
                for (size_t k = 0; k < reqs.size(); ++k) {
                    replies.push_back(drain(*sched.submit(reqs[k].prompt, params_of(reqs[k]))));
                    const size_t written = k >= 4 ? k - 3 : 0, kept = small ? std::min<size_t>(written, 2) : written;
                    within_disk_wait([&] { const auto st = sched.stats(); return st.disk_entries == kept && (!entry_bytes || st.disk_bytes_written == written * entry_bytes); },
                                    what + ": " + std::to_string(kept) + " entries on disk after turn " + std::to_string(k));
                    if (!entry_bytes && written) {
                        entry_bytes = sched.stats().disk_bytes;
                        require(entry_bytes > 0, what + ": an entry of no bytes");
                    }
                }
                stats = sched.stats();
                ledger(stats, *model, what);
                kv_files = disk.files(".kv", &file_bytes).size();
                tmp_files = disk.files(".tmp").size();
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
        }
        const size_t kept = small ? 2 : 4;
        require(stats.disk_entries == kept && stats.host_donors == 4 && stats.disk_writing && stats.disk_errors == 0,
                what + ": " + std::to_string(stats.disk_entries) + " entries on disk and " + std::to_string(stats.host_donors) + " in host memory, against " +
                    std::to_string(kept) + " and 4");
        // Every copy that left host memory had its file, and the small tier deleted two entries for its cap.
        require(stats.lost_before_written == 0 && stats.disk_capped == 4 - kept,
                what + ": " + std::to_string(stats.lost_before_written) + " copies dropped unwritten and " + std::to_string(stats.disk_capped) + " entries deleted for the cap, against 0 and " + std::to_string(4 - kept));
        require(stats.disk_bytes == kept * entry_bytes && stats.disk_bytes_written == 4 * entry_bytes,
                what + ": " + std::to_string(stats.disk_bytes) + " bytes on disk and " + std::to_string(stats.disk_bytes_written) + " written");
        require(kv_files == kept && file_bytes == stats.disk_bytes && tmp_files == 0,
                what + ": " + std::to_string(kv_files) + " entry files of " + std::to_string(file_bytes) + " bytes and " + std::to_string(tmp_files) + " temporary files");
        require(disk.servers().empty(), what + ": the server's directory is left after a clean exit");
        for (size_t k = 0; k < reqs.size(); ++k) {
            auto fresh = make(2048, 0);
            same(serve(*fresh, tok, 1, {{reqs[k]}})[0], replies[k], what + ", turn " + std::to_string(k));
        }
    }
}

// A history a later turn supersedes stays on disk as that turn's base (docs/design/DISK-TIER.md, Entries written as what changed): A's first job donor, evicted to a host tier of two copies, is written to disk.
// A's second turn promotes it and forks its 384 tokens, its read-again reply supersedes the first job's donor in host memory while the file stays, nothing else is written, and the reply is its reply on a fresh model.
void disk_superseded(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a superseded history on disk";
    DiskRoot disk("superseded");
    auto model = make(2048, 0);
    const Req a{prompt_of(5, 300, vocab), 100}, b{prompt_of(7, 300, vocab), 20}, c{prompt_of(9, 300, vocab), 20};
    Req a2;
    Reply a2_reply;
    size_t a2_reused = 0, kv_files = 0;
    server::Scheduler::Stats before, stats;
    {
        server::Scheduler sched(*model, tok, 1, 64, 0, false, 2 * ((size_t)64 << 20), nullptr, 0, false, disk.options(uint64_t(1) << 30));
        std::thread runner([&] { sched.run(); });
        try {
            const auto read_again = [&](const std::shared_ptr<server::Request>& h, const Req& r, size_t jobs) {
                std::vector<uint32_t> next = r.prompt;
                for (uint32_t id : ids_of(drain(*h))) next.push_back(id);
                next.push_back(1);
                next.push_back(2);
                sched.follow(h, next, true);
                within_a_minute([&] { return sched.stats().reprefills == jobs; }, what + ": reply " + std::to_string(jobs) + " read again");
                return next;
            };
            const std::vector<uint32_t> next = read_again(sched.submit(a.prompt, params_of(a)), a, 1);
            drain(*sched.submit(b.prompt, params_of(b)));
            drain(*sched.submit(c.prompt, params_of(c)));
            within_disk_wait([&] { return sched.stats().disk_entries == 1; }, what + ": the first job's donor on disk");
            a2.prompt = next;
            const std::vector<uint32_t> tail = prompt_of(6, 30, vocab);
            a2.prompt.insert(a2.prompt.end(), tail.begin(), tail.end());
            a2.cap = 100;
            const auto h2 = sched.submit(a2.prompt, params_of(a2));
            a2_reply = drain(*h2);
            a2_reused = h2->reused();
            before = sched.stats();
            std::vector<uint32_t> next2 = a2.prompt;
            for (uint32_t id : ids_of(a2_reply)) next2.push_back(id);
            next2.push_back(1);
            next2.push_back(2);
            sched.follow(h2, next2, true);
            within_a_minute([&] { return sched.stats().reprefills == 2; }, what + ": the second reply read again");
            stats = sched.stats();
            ledger(stats, *model, what);
            kv_files = disk.files(".kv").size();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(a2_reused == 3 * kBlock, what + ": the second turn reused " + std::to_string(a2_reused) + " tokens, against " + std::to_string(3 * kBlock));
    require(before.host_hits == 1 && before.disk_entries == 1, what + ": " + std::to_string(before.host_hits) + " promotions and " + std::to_string(before.disk_entries) + " entries on disk, against 1 and 1");
    require(stats.disk_entries == 1 && kv_files == 1, what + ": " + std::to_string(stats.disk_entries) + " entries and " + std::to_string(kv_files) + " files on disk once A's first job's donor was superseded, against 1 and 1");
    require(stats.disk_bytes_written == before.disk_bytes, what + ": " + std::to_string(stats.disk_bytes_written) + " bytes written, against the first job's donor's " + std::to_string(before.disk_bytes));
    auto fresh = make(2048, 0);
    same(serve(*fresh, tok, 1, {{a2}})[0], a2_reply, what + ", A's second turn");
}

// Writes never hold up a request (docs/design/DISK-TIER.md, Demotion): with every write held for a minute a chunk, the turn after the host tier of `copies` copies fills ends in far less than the write would take.
// With four copies the next oldest copy gives the room and the write stays in flight, with one the copy being written is the only one to take, so its write is cancelled and its entry not kept; every reply is its reply alone.
void disk_never_blocks(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, size_t copies) {
    const std::string what = copies > 1 ? "a held write left in flight" : "a held write giving way";
    DiskRoot disk("held");
    auto model = make(2048, 0);
    std::vector<Req> reqs;
    for (uint32_t k = 0; k < copies + 2; ++k) reqs.push_back(Req{prompt_of(40 + k, 300, vocab), 20});
    std::vector<Reply> replies;
    server::Scheduler::Stats stats;
    double last_ms = 0;
    bool first_tmp_left = true, first_kv = true;
    {
        server::Scheduler sched(*model, tok, 1, 64, 0, false, copies * ((size_t)64 << 20), nullptr, 0, false, disk.options(uint64_t(1) << 30, std::chrono::minutes(1)));
        std::thread runner([&] { sched.run(); });
        try {
            // The store is made before the turns: made after them, on a slow runner, its write probe's temporary file was taken for the entry's, and no write was in flight when the last turn came.
            within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
            for (size_t k = 0; k <= copies; ++k) replies.push_back(drain(*sched.submit(reqs[k].prompt, params_of(reqs[k]))));
            std::vector<fs::path> writing;
            within_disk_wait([&] { return !(writing = disk.files(".tmp")).empty(); }, what + ": the oldest copy's write in flight");
            const fs::path first = writing[0];
            require(first.filename().u8string().rfind("entry-", 0) == 0, what + ": the file in flight is " + first.filename().u8string() + ", not an entry's");
            const auto start = std::chrono::steady_clock::now();
            replies.push_back(drain(*sched.submit(reqs[copies + 1].prompt, params_of(reqs[copies + 1]))));
            last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            if (copies == 1) within_disk_wait([&] { return !present(first); }, what + ": the cancelled write's temporary file removed");
            first_tmp_left = present(first);
            first_kv = present(fs::path(first).replace_extension(".kv"));
            stats = sched.stats();
            ledger(stats, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(last_ms < 20000, what + ": the turn needing room took " + std::to_string(last_ms) + " ms");
    require(first_tmp_left == (copies > 1) && !first_kv && stats.disk_entries == 0,
            what + ": the write's temporary file " + (first_tmp_left ? "is in place, " : "is gone, ") + std::to_string(stats.disk_entries) + " entries kept");
    require(stats.host_donors == copies && stats.disk_errors == 0 && stats.disk_writing,
            what + ": " + std::to_string(stats.host_donors) + " copies in host memory, against " + std::to_string(copies) + ", " + std::to_string(stats.disk_errors) +
                " disk errors");
    require(disk.servers().empty(), what + ": the server's directory is left after a clean exit");
    for (size_t k = 0; k < reqs.size(); ++k) {
        auto fresh = make(2048, 0);
        same(serve(*fresh, tok, 1, {{reqs[k]}})[0], replies[k], what + ", turn " + std::to_string(k));
    }
}

// Six conversations in turn through a host tier of `copies` copies, each turn's writes waited for, so the first conversation's copy is on disk alone (docs/design/DISK-TIER.md, Restore).
// Then that conversation's follow-up, its prompt, reply and 30 tokens more, is asked for.
struct Demoted {
    std::vector<Req> turns;
    std::vector<Reply> replies;
    Req follow;
};
// `files` is how many files a copy is on disk: its blocks' segment and, on a model that keeps a state, its state.
Demoted demote(server::Scheduler& sched, uint32_t vocab, const std::string& what, size_t files = 1, size_t copies = 4) {
    Demoted d;
    for (uint32_t k = 0; k < 6; ++k) d.turns.push_back(Req{prompt_of(30 + k, 300, vocab), 20});
    for (size_t k = 0; k < d.turns.size(); ++k) {
        d.replies.push_back(drain(*sched.submit(d.turns[k].prompt, params_of(d.turns[k]))));
        const size_t written = (k >= copies ? k - copies + 1 : 0) * files;
        within_disk_wait([&] { return sched.stats().disk_entries == written; }, what + ": " + std::to_string(written) + " entries on disk after turn " + std::to_string(k));
    }
    d.follow.prompt = d.turns[0].prompt;
    for (uint32_t id : ids_of(d.replies[0])) d.follow.prompt.push_back(id);
    const std::vector<uint32_t> more = prompt_of(50, 30, vocab);
    d.follow.prompt.insert(d.follow.prompt.end(), more.begin(), more.end());
    d.follow.cap = 32;
    return d;
}

// A conversation demoted to disk and asked for again: its history is read back into host memory, promoted and forked at 256 tokens, with the reply it gives on a fresh model, on the Q8_0 model and the hybrid one.
// Its prompts read in passes of 16 rows measure no prompt rate, so the follow-up waits for its read however fast the model computes.
void disk_restore(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, size_t devices, const std::string& what) {
    DiskRoot disk("restore");
    auto model = make(2048, 16);
    Demoted d;
    Reply got;
    size_t reused = 0;
    server::Request::Restore restored, none;
    server::Scheduler::Stats stats;
    {
        server::Scheduler sched(*model, tok, 1, 64, 0, false, 4 * devices * ((size_t)64 << 20), nullptr, 0, false, disk.options(uint64_t(1) << 30));
        std::thread runner([&] { sched.run(); });
        try {
            // A state slot past the one sequence takes a copy's place in the tier.
            d = demote(sched, vocab, what, model->keeps_state() ? 2 : 1, model->keeps_state() ? 3 : 4);
            const auto h = sched.submit(d.follow.prompt, params_of(d.follow));
            got = drain(*h);
            reused = h->reused();
            restored = h->restore();
            // A prompt nothing holds restores nothing and waits for no read.
            const Req fresh_prompt{prompt_of(11, 100, vocab), 4};
            const auto n = sched.submit(fresh_prompt.prompt, params_of(fresh_prompt));
            drain(*n);
            none = n->restore();
            stats = sched.stats();
            ledger(stats, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(reused == 2 * kBlock, what + ": the follow-up reused " + std::to_string(reused) + " tokens, against " + std::to_string(2 * kBlock));
    require(stats.disk_hits == 1 && stats.disk_waits == 1 && stats.disk_bytes_read > 0 && stats.host_hits == 1,
            what + ": " + std::to_string(stats.disk_hits) + " entries read from disk for " + std::to_string(stats.disk_waits) + " waits and " + std::to_string(stats.host_hits) +
                " promotions, against 1, 1 and 1");
    // What the restore cost (Request::Restore): the follow-up waited for one read, completed one restore from disk, and its copies and its first pass after them were seen; the server counted the read and the promotion once.
    const std::string seen = std::string(restored.kind) + ", " + std::to_string(restored.restores) + " restores of " + std::to_string(restored.tokens) + " tokens, " + std::to_string(restored.waits) + " waits, " +
                             std::to_string(restored.timeouts) + " at the bound, " + std::to_string(restored.failed) + " failed, " + std::to_string(restored.copies) + " copies seen and " + std::to_string(restored.first_passes) + " first passes";
    require(std::string(restored.kind) == "disk" && restored.restores == 1 && restored.tokens >= 2 * kBlock && restored.bytes > 0 && restored.waits == 1 && !restored.timeouts && !restored.failed &&
                restored.copies == 1 && restored.first_passes == 1,
            what + ": the follow-up's restore: " + seen + ", against disk, 1 of 256 or more, 1 wait, none at the bound or failed, 1 copy and 1 first pass");
    require(stats.restore.reads == 1 && stats.restore.promotions == 1 && stats.restore.from_disk == 1 && !stats.restore.from_host && stats.restore.copies == 1 && !stats.restore.timeouts,
            what + ": the server counted " + std::to_string(stats.restore.reads) + " reads, " + std::to_string(stats.restore.promotions) + " promotions and " + std::to_string(stats.restore.from_disk) +
                " restores from disk, against 1 each");
    require(std::string(none.kind) == "none" && !none.restores && !none.waits && !none.tokens, what + ": a prompt nothing holds recorded a restore or a wait");
    auto fresh = make(2048, 16);
    same(serve(*fresh, tok, 1, {{d.follow}})[0], got, what + ", the follow-up");
}

// The rule a recording backend keeps (backends/backend.hpp, wait), on a guarded stage's devices: while a stage's thread records on a device, no other thread calls it but to wait.
// A recording is held still when armed, counting the calls other threads make while it is parked (`met`) and the scheduler's own (`own`), a letter each in `calls`: S copy into host history memory, R copy out, A allocation, s submission.
struct Recording {
    std::mutex m;
    std::condition_variable cv;
    std::thread::id scheduler, holder;
    bool armed = false, parked = false, go = false;
    size_t met = 0, own = 0;
    std::string calls;                        // the scheduler thread's calls on the stage's devices, a letter each (Guarded::seen)
    std::set<const backend::Buffer*> slabs;   // the host memory a model keeps copies of histories in
    void arm() {
        std::lock_guard<std::mutex> lk(m);
        armed = true;
        go = false;
    }
    bool wait_parked() {
        const WaitEnd end(std::chrono::seconds(60));
        std::unique_lock<std::mutex> lk(m);
        while (!parked && !end.passed()) cv.wait_until(lk, end.at());
        return parked;
    }
    void release() {
        {
            std::lock_guard<std::mutex> lk(m);
            go = true;
        }
        cv.notify_all();
    }
    size_t count(size_t Recording::* which) {
        std::lock_guard<std::mutex> lk(m);
        return this->*which;
    }
};
struct Guarded : backend::CpuBackend {
    Recording* rule = nullptr;
    bool guarded = false;
    // A stage of one backend goes to a thread of its own only where it is not the host's, so the layer split's backends say they are no CPU.
    bool device = false;
    bool is_cpu() const override { return !device; }
    void seen(char kind, const backend::Buffer* dst = nullptr, const backend::Buffer* src = nullptr) {
        if (!guarded) return;
        const std::thread::id me = std::this_thread::get_id();
        std::lock_guard<std::mutex> lk(rule->m);
        if (me == rule->scheduler) {
            ++rule->own;
            rule->calls += dst && rule->slabs.count(dst) ? 'S' : src && rule->slabs.count(src) ? 'R' : kind;
        }
        if (rule->parked && me != rule->holder) ++rule->met;
    }
    backend::Ticket submit() override {
        if (guarded) {
            std::unique_lock<std::mutex> lk(rule->m);
            const std::thread::id me = std::this_thread::get_id();
            if (rule->armed && me != rule->scheduler) {
                rule->armed = false;
                rule->parked = true;
                rule->holder = me;
                rule->cv.notify_all();
                rule->cv.wait(lk, [&] { return rule->go; });
                rule->parked = false;
            }
        }
        seen('s');
        return CpuBackend::submit();
    }
    void sync() noexcept override {
        seen('y');
        CpuBackend::sync();
    }
    double device_ms() override {
        seen('t');
        return CpuBackend::device_ms();
    }
    backend::BufferPtr alloc(size_t bytes, backend::Memory where) override {
        const bool slab = where == backend::Memory::host && bytes >= ((size_t)1 << 20);
        seen(slab ? 'A' : 'a');
        backend::BufferPtr b = CpuBackend::alloc(bytes, where);
        if (slab && guarded) {
            std::lock_guard<std::mutex> lk(rule->m);
            rule->slabs.insert(b.get());
        }
        return b;
    }
    void read(const backend::Buffer& src, size_t off, void* dst, size_t bytes) override {
        seen('r');
        CpuBackend::read(src, off, dst, bytes);
    }
    void write(backend::Buffer& dst, size_t off, const void* src, size_t bytes) override {
        seen('w', &dst);
        CpuBackend::write(dst, off, src, bytes);
    }
    void copy(backend::Buffer& dst, size_t dst_off, const backend::Buffer& src, size_t src_off, size_t bytes) override {
        seen('c', &dst, &src);
        CpuBackend::copy(dst, dst_off, src, src_off, bytes);
    }
};

// What a scheduler's thread does on a stage's devices outside a pass's stage while that stage's recording is parked: room sending a donor to host memory, a promotion from host memory, and a read back from disk.
// `width` 2 holds it over two stages of groups, `width` 1 over a layer split of two with two requests decoding.
void recorder_rule(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab, size_t width) {
    const std::string what = std::string(width > 1 ? "the recorder rule over two stages of groups" : "the recorder rule over a layer split of two");
    Recording rule;
    const Make make = on(weights, [&rule, width] {
        std::vector<backend::BackendPtr> v;
        for (size_t i = 0; i < 2 * width; ++i) {
            auto g = std::make_shared<Guarded>();
            g->set_threads(1);
            g->rule = &rule;
            g->guarded = i >= width;
            g->device = width == 1;
            v.push_back(g);
        }
        return v;
    }, 8, 0, 0, 0, false, width);
    const Make plain = on(weights, [width] { return cpus(2 * width); }, 8, 0, 0, 0, false, width);
    DiskRoot disk("recorder");
    auto model = make(2048, 16);
    std::vector<Req> turns;
    std::vector<Reply> replies;
    // A conversation's next turn: its prompt, its reply and 30 tokens more.
    const auto follow = [&](size_t k, uint32_t seed) {
        Req r{turns[k].prompt, 32};
        for (uint32_t id : ids_of(replies[k])) r.prompt.push_back(id);
        const std::vector<uint32_t> more = prompt_of(seed, 30, vocab);
        r.prompt.insert(r.prompt.end(), more.begin(), more.end());
        return r;
    };
    struct Step {
        std::string name;
        Req trigger, beside, pair;
        Reply got, got_beside, got_pair;
        size_t own_parked = 0, own_after = 0, met = 0;
        std::string calls;   // the scheduler thread's calls on the stage's devices once the recording was let go
        server::Scheduler::Stats before, after;
    };
    std::vector<Step> steps(4);
    Step first_read;
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    // No idle writes: a flush longer than their delay would give the donors on the devices files, and another conversation would leave for host memory than the one step 2 promotes.
    options.idle = std::chrono::hours(1);
    // No pass retires while a step's requests are queued, so the first cannot run to its end before the second is in.
    std::mutex submitting;
    // One step: a request beside parks a recording, the trigger is submitted and given the hold, and the recording is let go.
    const auto hold = [&](server::Scheduler& sched, Step& s) {
        // The step before it has its copies written, so which tier holds a conversation does not turn on a write's timing.
        within_disk_wait([&] { return !sched.stats().disk_in_flight; }, what + ": the writes before " + s.name);
        s.before = sched.stats();
        rule.arm();
        // On the layer split a second request decodes beside the first, each in a pass of its own, both under one block, which leaves no donor.
        std::shared_ptr<server::Request> beside, pair;
        {
            std::lock_guard<std::mutex> lock(submitting);
            beside = sched.submit(s.beside.prompt, params_of(s.beside));
            if (width == 1) pair = sched.submit(s.pair.prompt, params_of(s.pair));
        }
        if (!rule.wait_parked()) {
            const auto st = sched.stats();
            require(false, what + ", " + s.name + ": no recording parked within a minute and five minutes of the last flush; active " + std::to_string(st.active) + ", queued " + std::to_string(st.queued) + ", passes " + std::to_string(st.passes) + ", in flight " + std::to_string(st.in_flight) + ", disk in flight " + std::to_string(st.disk_in_flight));
        }
        const size_t own0 = rule.count(&Recording::own);
        {
            std::lock_guard<std::mutex> lk(rule.m);
            rule.calls.clear();
        }
        const auto h = sched.submit(s.trigger.prompt, params_of(s.trigger));
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        s.own_parked = rule.count(&Recording::own) - own0;
        s.met = rule.count(&Recording::met);
        rule.release();
        s.got = drain(*h);
        s.got_beside = drain(*beside);
        if (pair) s.got_pair = drain(*pair);
        s.own_after = rule.count(&Recording::own) - own0 - s.own_parked;
        s.after = sched.stats();
        {
            std::lock_guard<std::mutex> lk(rule.m);
            s.calls = rule.calls;
        }
    };
    // The requests beside a step: one over groups, and on the layer split two, which decode beside each other.
    const auto company = [&](Step& s, uint32_t seed) {
        s.beside = Req{prompt_of(seed, 20, vocab), width > 1 ? 8 : 60};
        if (width == 1) s.pair = Req{prompt_of(10 + seed, 20, vocab), 60};
    };
    {
        server::Scheduler sched(*model, tok, width > 1 ? 2 : 3, 64, width > 1 ? 2 : 3, false, 2 * 2 * width * ((size_t)64 << 20), nullptr, 0, false, options);
        sched.on_retire = [&](const server::Scheduler::Retired&) { std::lock_guard<std::mutex> lock(submitting); };
        std::thread runner([&] {
            {
                std::lock_guard<std::mutex> lk(rule.m);
                rule.scheduler = std::this_thread::get_id();
            }
            sched.run();
        });
        try {
            within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
            // Conversations in turn, each turn's writes waited for, until the oldest copy has left host memory for disk.
            for (uint32_t k = 0; k < (width > 1 ? 6u : 7u); ++k) {
                turns.push_back(Req{prompt_of(30 + k, 300, vocab), 20});
                replies.push_back(drain(*sched.submit(turns[k].prompt, params_of(turns[k]))));
                within_disk_wait([&] { return !sched.stats().disk_in_flight; }, what + ": the writes after turn " + std::to_string(k));
            }
            require(sched.stats().disk_entries >= 2 && sched.stats().host_donors == 2, what + ": " + std::to_string(sched.stats().disk_entries) + " entries on disk and " + std::to_string(sched.stats().host_donors) + " copies in host memory after " + std::to_string(turns.size()) + " conversations");
            steps[0].name = "a follow-up whose room sends a donor to host memory";
            steps[0].trigger = follow(3, 51);
            steps[1].name = "a new conversation";
            steps[1].trigger = Req{prompt_of(60, 300, vocab), 20};
            steps[2].name = "a conversation promoted from host memory";
            // The newest conversation's donor is the last holder of its rows and stays on the devices (Scheduler::rank), so the one promoted is the conversation step 0 came back to.
            steps[2].trigger = follow(3, 52);
            steps[3].name = "a conversation read back from disk and promoted";
            steps[3].trigger = follow(0, 50);
            for (size_t k = 0; k < steps.size(); ++k) {
                company(steps[k], 1 + (uint32_t)k);
                hold(sched, steps[k]);
            }
        } catch (...) {
            rule.release();
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    // A streamed read: a second scheduler with a host tier smaller than an entry adopts the entries, and a conversation read back streams to the devices, its storage grown and copied into from the stage's thread.
    {
        auto again = make(2048, 16);
        {
            std::lock_guard<std::mutex> lk(rule.m);
            rule.slabs.clear();
        }
        server::Scheduler sched(*again, tok, width > 1 ? 2 : 3, 64, width > 1 ? 2 : 3, false, (size_t)1 << 16, nullptr, 0, false, options);
        sched.on_retire = [&](const server::Scheduler::Retired&) { std::lock_guard<std::mutex> lock(submitting); };
        std::thread runner([&] {
            {
                std::lock_guard<std::mutex> lk(rule.m);
                rule.scheduler = std::this_thread::get_id();
            }
            sched.run();
        });
        try {
            within_disk_wait([&] { return sched.stats().disk_entries >= 2; }, what + ": the entries adopted after a restart");
            first_read.name = "a conversation streamed back to the devices";
            first_read.trigger = follow(1, 53);
            company(first_read, 9);
            hold(sched, first_read);
        } catch (...) {
            rule.release();
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    steps.push_back(first_read);
    for (const Step& s : steps) {
        require(s.met == 0, what + ", " + s.name + ": " + std::to_string(s.met) + " calls reached the stage's devices from another thread while its recording was parked");
        require(s.own_parked == 0, what + ", " + s.name + ": the scheduler's thread made " + std::to_string(s.own_parked) + " calls on the stage's devices while its recording was parked");
        auto fresh = plain(2048, 16);
        same(serve(*fresh, tok, 1, {{s.trigger}})[0], s.got, what + ", " + s.name);
        auto fresh_beside = plain(2048, 16);
        same(serve(*fresh_beside, tok, 1, {{s.beside}})[0], s.got_beside, what + ", the request beside " + s.name);
        if (width > 1) continue;
        auto fresh_pair = plain(2048, 16);
        same(serve(*fresh_pair, tok, 1, {{s.pair}})[0], s.got_pair, what + ", the second request beside " + s.name);
    }
    // A donor's copy to host memory and a promotion's copy back are made on the stage's thread, behind its recording, so the scheduler's thread makes none of them.
    require(steps[0].calls.find('S') == std::string::npos && steps[0].after.host_bytes_moved > steps[0].before.host_bytes_moved,
            what + ", " + steps[0].name + ": the donor was not copied to host memory, or the scheduler's thread made the copy (" + steps[0].calls + ")");
    require(steps[2].calls.find('R') == std::string::npos && steps[2].calls.find('S') == std::string::npos && steps[2].after.host_hits == steps[2].before.host_hits + 1 && steps[2].after.disk_hits == steps[2].before.disk_hits,
            what + ", " + steps[2].name + ": the scheduler's thread made a copy to or from host memory, or it was read from disk (" + steps[2].calls + ", " +
                std::to_string(steps[2].after.host_hits - steps[2].before.host_hits) + " promotions, " + std::to_string(steps[2].after.disk_hits - steps[2].before.disk_hits) + " reads from disk)");
    require(steps[3].after.disk_hits == steps[3].before.disk_hits + 1 && steps[3].after.host_hits == steps[3].before.host_hits + 1, what + ", " + steps[3].name + ": it was not read back from disk and promoted (" + steps[3].calls + ")");
    // Every copy into or out of host memory and every slab is made on the stage's thread; a stage the scheduler's thread records itself, as a layer split's is while one pass is in flight, takes its own passes' calls there.
    for (const Step& s : steps)
        require(s.calls.find_first_of("SRA") == std::string::npos, what + ", " + s.name + ": the scheduler's thread copied to or from host memory or took slabs on the stage's devices (" + s.calls + ")");
    require(steps[4].after.disk_hits == steps[4].before.disk_hits + 1 && steps[4].after.host_hits == steps[4].before.host_hits,
            what + ", " + steps[4].name + ": it was not read back from disk alone (" + steps[4].calls + ")");
    std::cout << "server-resume: " << what << ": a donor's copy to host memory and a promotion from it on the stage's thread, a conversation read back from disk and one streamed back to the devices, each waited for a parked recording\n";
}

// A request waiting for its read keeps its place (docs/design/DISK-TIER.md, Restore): with every read held two seconds a chunk, a follow-up on disk has had no pass when a later unrelated request ends, then forks the copy read back.
// A follow-up whose read fails its checksum, a byte flipped, computes its history, the entry gone and the failure counted; every reply is its reply alone.
void disk_read_waits(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    for (const bool corrupt : {false, true}) {
        const std::string what = corrupt ? "a read failing its checksum" : "a request waiting for its read";
        DiskRoot disk(corrupt ? "corrupt" : "wait");
        auto model = make(2048, 16);
        Demoted d;
        const Req other{prompt_of(55, 300, vocab), 20};
        Reply got, other_got;
        size_t reused = 0;
        double follow_ms = 0;
        server::Scheduler::Stats stats;
        {
            server::Scheduler sched(*model, tok, 1, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false,
                                    disk.options(uint64_t(1) << 30, corrupt ? std::chrono::milliseconds(0) : std::chrono::milliseconds(2000)));
            std::mutex m;
            std::shared_ptr<server::Request> h, o;
            size_t follow_passes = 0, other_sampled = 0;
            long follow_at_other_end = -1;
            sched.on_retire = [&](const server::Scheduler::Retired& t) {
                std::lock_guard<std::mutex> lock(m);
                for (size_t i = 0; i < t.requests.size(); ++i) {
                    if (t.requests[i] == h.get()) ++follow_passes;
                    if (t.requests[i] == o.get() && t.want[i] && ++other_sampled == (size_t)other.cap) follow_at_other_end = (long)follow_passes;
                }
            };
            std::thread runner([&] { sched.run(); });
            try {
                d = demote(sched, vocab, what);
                if (corrupt) {
                    // The oldest entry is the first conversation's: its payload's first byte, past the header's first mebibyte at most, flipped in place.
                    std::vector<fs::path> files = disk.files(".kv");
                    std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
                        return std::stoull(a.stem().u8string().substr(6)) < std::stoull(b.stem().u8string().substr(6));
                    });
                    std::fstream f(files.at(0), std::ios::in | std::ios::out | std::ios::binary);
                    f.seekg(-(std::streamoff)server::DiskStore::kAlign, std::ios::end);
                    const char byte = (char)f.peek();
                    f.seekp(-(std::streamoff)server::DiskStore::kAlign, std::ios::end);
                    f.put((char)(byte ^ 0x5a));
                }
                const auto start = std::chrono::steady_clock::now();
                {
                    std::lock_guard<std::mutex> lock(m);
                    h = sched.submit(d.follow.prompt, params_of(d.follow));
                    o = sched.submit(other.prompt, params_of(other));
                }
                other_got = drain(*o);
                got = drain(*h);
                follow_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                reused = h->reused();
                stats = sched.stats();
                if (!corrupt) {
                    std::lock_guard<std::mutex> lock(m);
                    require(follow_at_other_end == 0, what + ": the follow-up had been in " + std::to_string(follow_at_other_end) + " passes when the later request's last token was sampled, against none while its read was held");
                }
                ledger(stats, *model, what);
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
        }
        if (corrupt) {
            require(reused == 0 && stats.disk_hits == 0 && stats.disk_errors == 1,
                    what + ": the follow-up reused " + std::to_string(reused) + " tokens, " + std::to_string(stats.disk_hits) + " entries read, " +
                        std::to_string(stats.disk_errors) + " errors");
        } else {
            require(follow_ms >= 1900, what + ": the follow-up ended after " + std::to_string(follow_ms) + " ms, against a read held two seconds");
            require(reused == 2 * kBlock && stats.disk_hits == 1 && stats.disk_waits == 1 && stats.disk_wait_ms >= 1900,
                    what + ": the follow-up reused " + std::to_string(reused) + " tokens after " + std::to_string(stats.disk_wait_ms) + " ms waiting");
        }
        auto fresh = make(2048, 16);
        same(serve(*fresh, tok, 1, {{d.follow}})[0], got, what + ", the follow-up");
        fresh = make(2048, 16);
        same(serve(*fresh, tok, 1, {{other}})[0], other_got, what + ", the later request");
    }
}

// A CPU backend whose passes take at least kRowMs a row, slept at their first layer, so the prompt rate the scheduler measures has a floor on any runner.
constexpr double kRowMs = 1;
struct PacedRows : backend::CpuBackend {
    void attention(backend::CSlice q, size_t layer, const backend::KVView* views, size_t n_views, backend::Slice out, int n_head, int n_head_kv, int head_dim,
                   const backend::AttentionTerms* terms = nullptr) override {
        size_t rows = 0;
        for (size_t i = 0; layer == 0 && i < n_views; ++i) rows += views[i].nq;
        if (rows) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(kRowMs * (double)rows));
        CpuBackend::attention(q, layer, views, n_views, out, n_head, n_head_kv, head_dim, terms);
    }
};

// A read held past its bound, 100 ms or, `measured`, the time its rows take to compute, but shorter than kWaitBound (docs/design/DISK-TIER.md, Restore).
// The follow-up is admitted without it and ends with its reply alone while the read is still in flight at its last sampled pass.
void disk_read_bound(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, bool measured) {
    const std::string what = measured ? "a read past the time its rows take to compute" : "a read past its bound";
    DiskRoot disk("bound");
    auto model = make(2048, 0);
    Demoted d;
    Reply got;
    size_t reused = 0, late_rows = 0;
    server::Request::Restore late;
    server::Scheduler::Stats stats, at_end;
    bool ended = false;
    {
        server::DiskOptions options = disk.options(uint64_t(1) << 30, std::chrono::milliseconds(measured ? 6000 : 2000));
        options.read_wait = std::chrono::milliseconds(100);
        if (measured) options.read_wait.reset();
        server::Scheduler sched(*model, tok, 1, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, options);
        std::mutex m;
        std::shared_ptr<server::Request> h;
        size_t sampled = 0;
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            std::lock_guard<std::mutex> lock(m);
            for (size_t i = 0; i < t.requests.size(); ++i)
                if (t.requests[i] == h.get() && t.want[i] && ++sampled == (size_t)d.follow.cap) {
                    at_end = sched.stats();
                    ended = true;
                }
        };
        std::thread runner([&] { sched.run(); });
        try {
            d = demote(sched, vocab, what);
            {
                std::lock_guard<std::mutex> lock(m);
                h = sched.submit(d.follow.prompt, params_of(d.follow));
            }
            got = drain(*h);
            reused = h->reused();
            late_rows = h->restore_late();
            late = h->restore();
            stats = sched.stats();
            ledger(stats, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(reused == 0 && ended && at_end.disk_hits == 0 && at_end.disk_in_flight > 0 && stats.disk_waits == 1,
            what + ": the follow-up reused " + std::to_string(reused) + " tokens, with " + std::to_string(at_end.disk_hits) + " entries read and " + std::to_string(at_end.disk_in_flight) +
                " reads in flight at its last token, after " + std::to_string(stats.disk_waits) + " waits");
    // The wait that reached its bound is counted, and the request keeps the rows its read covered, which the cache scenario counts as a failed restore (P2).
    require(stats.disk_wait_timeouts == 1 && late_rows == 2 * kBlock, what + ": " + std::to_string(stats.disk_wait_timeouts) + " waits at their bound and a read of " + std::to_string(late_rows) + " rows past its bound, against 1 and " + std::to_string(2 * kBlock));
    // It is kept with its outcome, and no restore is counted as done: no tokens, no bytes, no promotion.
    require(late.waits == 1 && late.timeouts == 1 && !late.restores && !late.tokens && !late.bytes && std::string(late.kind) == "none" && stats.restore.timeouts == 1 && !stats.restore.from_disk,
            what + ": the follow-up's record holds " + std::to_string(late.waits) + " waits, " + std::to_string(late.timeouts) + " at the bound and " + std::to_string(late.restores) + " restores of " +
                std::to_string(late.tokens) + " tokens, against 1, 1 and none");
    // Half, since a pass's price is the smaller of its own time and the time since the last one retired.
    const double floor_ms = kRowMs * 2 * kBlock / 2;
    require(!measured || late.wait_ms >= floor_ms, what + ": it was waited for " + std::to_string(late.wait_ms) + " ms, under half of the " + std::to_string(2 * floor_ms) + " ms its rows take at least");
    auto fresh = make(2048, 0);
    same(serve(*fresh, tok, 1, {{d.follow}})[0], got, what + ", the follow-up");
}

// A CPU backend whose attention, once armed, holds the call past `skip` until the test opens it, so a test acts while a pass is held at a known point (a pass's recording takes no scheduler lock there).
struct HeldAttention : backend::CpuBackend {
    std::mutex m;
    std::condition_variable cv;
    bool armed = false, held = false, open = false;
    size_t skip = 0;
    void attention(backend::CSlice q, size_t layer, const backend::KVView* views, size_t n_views, backend::Slice out, int n_head, int n_head_kv, int head_dim,
                   const backend::AttentionTerms* terms = nullptr) override {
        {
            std::unique_lock<std::mutex> lk(m);
            if (armed && !open) {
                if (skip) {
                    --skip;
                } else {
                    held = true;
                    cv.notify_all();
                    cv.wait(lk, [&] { return open || !held; });
                }
            }
        }
        CpuBackend::attention(q, layer, views, n_views, out, n_head, n_head_kv, head_dim, terms);
    }
    void arm(size_t past) {
        std::lock_guard<std::mutex> lk(m);
        skip = past;
        armed = true;
    }
    // Waits, up to a bound only a hang reaches, until a call is held.
    void wait_held(const std::string& what) {
        std::unique_lock<std::mutex> lk(m);
        require(cv.wait_for(lk, std::chrono::minutes(10), [&] { return held; }), what + ": no pass held within ten minutes");
    }
    // Lets the held call go and holds the next one.
    void release() {
        {
            std::lock_guard<std::mutex> lk(m);
            held = false;
        }
        cv.notify_all();
    }
    // Lets every call go from now on.
    void open_all() {
        {
            std::lock_guard<std::mutex> lk(m);
            open = true;
        }
        cv.notify_all();
    }
    // Lets held calls go one at a time until `ready` holds at one; the scheduler's rounds run between held calls, so `ready` sees each round's end.
    void hold_until(const std::function<bool()>& ready, const std::string& what) {
        for (size_t calls = 0; !ready(); ++calls) {
            require(calls < 1000000, what + ": not ready within a million held calls");
            release();
            wait_held(what);
        }
    }
};

// Three conversations of 140 tokens, each ending its turn after one token: their donors fill the donor count of a scheduler of three, so the last one's park drops the oldest donor whose conversation did not come back.
std::vector<std::shared_ptr<server::Request>> other_turns(server::Scheduler& sched, uint32_t vocab) {
    std::vector<std::shared_ptr<server::Request>> others;
    for (uint32_t k = 0; k < 3; ++k) others.push_back(sched.submit(prompt_of(20 + k, 140, vocab), params_of(Req{{}, 1})));
    return others;
}

// A stop under --disk-cache-keep while a read-again job is in flight (the 27B restart leg of 2026-10-18); beside its donor, on the hybrid model and four blocks, the job shares every block of the turn's donor.
// `lone`, on the synthetic model, it reads 1000 more ids while three other turns end, so the donor count drops the turn's donor and only the job holds the rows past its 256.
void stop_keeps_job(const gguf::GGUFModel& weights, uint32_t vocab, bool lone) {
    const std::string what = lone ? "a stop with a job in flight holding its history alone" : "a stop with a job in flight beside its donor";
    const bpe::Tokenizer tok(weights);
    const Make plain = on(weights, [] { return cpus(1); }, 3, 3);
    const size_t pool = lone ? 24 * kBlock : 4 * kBlock;
    const Req a{prompt_of(5, 300, vocab), 100};
    std::vector<uint32_t> ids = a.prompt;
    {
        auto model = plain(pool, 16);
        for (uint32_t id : ids_of(serve(*model, tok, 3, {{a}})[0])) ids.push_back(id);
    }
    ids.push_back(1);
    ids.push_back(2);
    if (lone) {
        const std::vector<uint32_t> tail = prompt_of(9, 1000, vocab);
        ids.insert(ids.end(), tail.begin(), tail.end());
    }
    Req follow{ids, 32};
    const std::vector<uint32_t> more = prompt_of(6, 30, vocab);
    follow.prompt.insert(follow.prompt.end(), more.begin(), more.end());
    DiskRoot disk(lone ? "stop-job-lone" : "stop-job");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    {
        auto gate = std::make_shared<HeldAttention>();
        gate->set_threads(1);
        auto model = on(weights, [gate] { return std::vector<backend::BackendPtr>{gate}; }, 3, 3)(pool, 16);
        server::Scheduler sched(*model, tok, 3, 64, 0, false, (size_t)1 << 30, nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
            const auto h = sched.submit(a.prompt, params_of(a));
            drain(*h);
            gate->arm(0);
            sched.follow(h, ids, true);
            gate->wait_held(what);
            std::vector<std::shared_ptr<server::Request>> turns;
            if (lone) {
                turns = other_turns(sched, vocab);
                // Held until the others have ended and the job, which reads to its ids' last whole block, has read past 512, two blocks more than the turn's donor holds as prompt rows.
                gate->hold_until([&] {
                    const auto st = sched.stats();
                    return st.moves[(size_t)server::Move::parked] >= 4 && st.job_rows_left <= ids.size() / kBlock * kBlock - 4 * kBlock;
                }, what);
            }
            const auto st = sched.stats();
            require(st.moves[(size_t)server::Move::job_started] >= 1 && !st.moves[(size_t)server::Move::consumed] && !st.reprefills && st.jobs == 1 && st.job_rows_left > 0,
                    what + ": the held pass is not the job's, its donor not consumed");
            require(!lone || st.donors == 3, what + ": " + std::to_string(st.donors) + " donors once three other turns ended, against the donor count of 3");
            sched.stop();
            gate->open_all();
        } catch (...) {
            gate->open_all();
            sched.stop();
            runner.join();
            throw;
        }
        runner.join();
    }
    auto model = plain(pool, 16);
    server::Scheduler sched(*model, tok, 3, 64, 0, false, (size_t)1 << 30, nullptr, 0, false, options);
    std::thread runner([&] { sched.run(); });
    size_t reused = 0;
    Reply got;
    try {
        within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the second disk tier made");
        const auto f = sched.submit(follow.prompt, params_of(follow));
        got = drain(*f);
        reused = f->reused();
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    const size_t held = (lone ? 4 : 2) * kBlock;
    require(reused >= held, what + ": the follow-up after the restart reused " + std::to_string(reused) + " tokens, against the " + std::to_string(held) + " the job held");
    auto fresh = plain(pool, 16);
    same(serve(*fresh, tok, 3, {{follow}})[0], got, what + ", the follow-up");
    std::cout << "server-resume: " << what << ": the follow-up after the restart reused " << reused << " tokens" << std::endl;
}

// A stop under --disk-cache-keep while a follow-up turn is mid-reply; beside its donor, on the hybrid model and seven blocks, its 41st attention call, inside its reply, is held for the stop.
// `lone`, on the synthetic model, its prompt passes 512 and three other turns end while it replies, so the donor count drops the conversation's donor and only the request holds the prompt past its 256.
void stop_keeps_request(const gguf::GGUFModel& weights, uint32_t vocab, bool lone) {
    const std::string what = lone ? "a stop with a request mid-reply holding its history alone" : "a stop with a request mid-reply beside its donor";
    const bpe::Tokenizer tok(weights);
    const Make plain = on(weights, [] { return cpus(1); }, 3, 3);
    const size_t pool = (lone ? 24 : 7) * kBlock;
    const Req a{prompt_of(5, 300, vocab), 20};
    Req b{a.prompt, 300};
    {
        auto model = plain(pool, 16);
        for (uint32_t id : ids_of(serve(*model, tok, 3, {{a}})[0])) b.prompt.push_back(id);
    }
    const std::vector<uint32_t> more = prompt_of(6, lone ? 200 : 30, vocab), again = prompt_of(8, 20, vocab);
    b.prompt.insert(b.prompt.end(), more.begin(), more.end());
    Req c{b.prompt, 16};
    c.prompt.insert(c.prompt.end(), again.begin(), again.end());
    DiskRoot disk(lone ? "stop-request-lone" : "stop-request");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    {
        auto gate = std::make_shared<HeldAttention>();
        gate->set_threads(1);
        auto model = on(weights, [gate] { return std::vector<backend::BackendPtr>{gate}; }, 3, 3)(pool, 16);
        server::Scheduler sched(*model, tok, 3, 64, 0, false, (size_t)1 << 30, nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
            drain(*sched.submit(a.prompt, params_of(a)));
            gate->arm(lone ? 0 : 40);
            const auto h = sched.submit(b.prompt, params_of(b));
            gate->wait_held(what);
            // The others' turns publish one token each.
            const uint64_t others = lone ? 3 : 0;
            std::vector<std::shared_ptr<server::Request>> turns;
            if (lone) {
                turns = other_turns(sched, vocab);
                gate->hold_until([&] {
                    const auto st = sched.stats();
                    return st.moves[(size_t)server::Move::parked] >= 4 && st.published_tokens > (uint64_t)a.cap + others;
                }, what);
            }
            const auto st = sched.stats();
            require(!st.moves[(size_t)server::Move::consumed] && st.active == 1 && st.published_tokens > (uint64_t)a.cap + others, what + ": the held pass is not the follow-up's reply, its donor not consumed");
            require(!lone || st.donors == 3, what + ": " + std::to_string(st.donors) + " donors once three other turns ended, against the donor count of 3");
            sched.stop();
            gate->open_all();
        } catch (...) {
            gate->open_all();
            sched.stop();
            runner.join();
            throw;
        }
        runner.join();
    }
    auto model = plain(pool, 16);
    server::Scheduler sched(*model, tok, 3, 64, 0, false, (size_t)1 << 30, nullptr, 0, false, options);
    std::thread runner([&] { sched.run(); });
    size_t reused = 0;
    Reply got;
    try {
        within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the second disk tier made");
        const auto f = sched.submit(c.prompt, params_of(c));
        got = drain(*f);
        reused = f->reused();
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    const size_t held = (lone ? 4 : 2) * kBlock;
    require(reused >= held, what + ": the next turn after the restart reused " + std::to_string(reused) + " tokens, against the prompt's " + std::to_string(held) + " the request held");
    auto fresh = plain(pool, 16);
    same(serve(*fresh, tok, 3, {{c}})[0], got, what + ", the next turn");
    std::cout << "server-resume: " << what << ": the next turn after the restart reused " << reused << " tokens" << std::endl;
}

// A CPU backend whose `done` the test holds false while `held`, as a device's is until its copies retire; it counts the loop's asks and the submissions meanwhile.
struct HeldDone : backend::CpuBackend {
    std::mutex m;
    bool held = false;
    std::thread::id loop;
    size_t asked = 0, submitted = 0;
    backend::Ticket submit() override {
        {
            std::lock_guard<std::mutex> lk(m);
            submitted += held;
        }
        return CpuBackend::submit();
    }
    bool done(backend::Ticket t) noexcept override {
        {
            std::lock_guard<std::mutex> lk(m);
            if (held) {
                asked += std::this_thread::get_id() == loop;
                return false;
            }
        }
        return CpuBackend::done(t);
    }
};
// A streamed restore on a device whose copies retire after their submission (A20): nothing wakes the round for that retirement, so it must look again on its own while a stream runs.
// The turn's wait bound is ten minutes, past the test's minute, so a loop that slept to its next bound looks at the held stream about once a second, the host check, and fails the count.
void stream_end_seen(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a streamed restore on a device whose copies retire after their submission";
    DiskRoot disk("held");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    const Req first{prompt_of(10, 300, vocab), 20};
    Reply reply;
    {
        server::DiskOptions writes_at_once = options;
        writes_at_once.idle = std::chrono::milliseconds(0);
        auto model = on(weights, [] { return cpus(1); })(2048, 16);
        server::Scheduler sched(*model, tok, 1, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, writes_at_once);
        std::thread runner([&] { sched.run(); });
        try {
            reply = drain(*sched.submit(first.prompt, params_of(first)));
            within_disk_wait([&] { const auto st = sched.stats(); return st.disk_entries >= 1 && !st.disk_in_flight; }, what + ": the conversation written while idle");
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    Req next{first.prompt, 32};
    for (uint32_t id : ids_of(reply)) next.prompt.push_back(id);
    const std::vector<uint32_t> more = prompt_of(50, 30, vocab);
    next.prompt.insert(next.prompt.end(), more.begin(), more.end());
    options.read_wait = std::chrono::minutes(10);
    auto held = std::make_shared<HeldDone>();
    held->set_threads(1);
    const Make short_of = on(weights, [held] { return std::vector<backend::BackendPtr>{held}; }, 8, 0, 0, 0, false, 1, []() -> std::optional<size_t> { return (size_t)1 << 20; });
    Reply got;
    size_t reused = 0;
    server::Scheduler::Stats st;
    {
        auto model = short_of(2048, 16);
        server::Scheduler sched(*model, tok, 1, 64, 0, false, (size_t)1 << 16, nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            within_disk_wait([&] { return sched.stats().disk_entries >= 1; }, what + ": the kept entry adopted");
            {
                std::lock_guard<std::mutex> lk(held->m);
                held->loop = runner.get_id();
                held->held = true;
            }
            const auto h = sched.submit(next.prompt, params_of(next));
            within_a_minute([&] {
                std::lock_guard<std::mutex> lk(held->m);
                return held->asked >= 200;
            }, what + ": the round looking at the held stream 200 times");
            {
                std::lock_guard<std::mutex> lk(held->m);
                held->held = false;
            }
            got = drain(*h);
            reused = h->reused();
            st = sched.stats();
        } catch (...) {
            // A stop waits for the stream's copies, so a failed case lets them go first.
            {
                std::lock_guard<std::mutex> lk(held->m);
                held->held = false;
            }
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(reused == 2 * kBlock && st.disk_hits == 1, what + ": the next turn reused " + std::to_string(reused) + " tokens and " + std::to_string(st.disk_hits) + " entries read, against 256 and 1");
    auto fresh = on(weights, [] { return cpus(1); })(2048, 16);
    same(serve(*fresh, tok, 1, {{next}})[0], got, what + ", the next turn");
    std::cout << "server-resume: " << what << ": the round looked at the held stream 200 times, and the next turn reused " << reused << " tokens" << std::endl;
}

// A job's read from disk straight into the devices never holds room a queued request needs (docs/SERVER.md, Protocol); the arms are described in docs/TESTS.md.
enum class JobRead { paced, held, held_group, shared, seat, same_round };
void job_read_gives_room(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab, JobRead arm) {
    const std::string what = std::string("a job's read into the devices with a request needing its room") +
                             (arm == JobRead::held ? ", its copies held" : arm == JobRead::held_group ? ", its copies held on a tensor group of two" : arm == JobRead::shared ? ", the request its next turn" :
                              arm == JobRead::seat ? ", the request short of a seat alone" : arm == JobRead::same_round ? ", the next turn arriving in the same round" : "");
    DiskRoot disk("job-read");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    options.read_wait = std::chrono::minutes(10);
    const Req first{prompt_of(10, 300, vocab), 20};
    const size_t width = arm == JobRead::held_group ? 2 : 1;
    Reply reply;
    {
        // Written on the layout that reads it, since a kept directory of another layout is not adopted.
        server::DiskOptions writes_at_once = options;
        writes_at_once.idle = std::chrono::milliseconds(0);
        auto model = on(weights, [width] { return cpus(width); }, 8, 0, 0, 0, false, width)(2048, 16);
        server::Scheduler sched(*model, tok, 1, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, writes_at_once);
        std::thread runner([&] { sched.run(); });
        try {
            reply = drain(*sched.submit(first.prompt, params_of(first)));
            within_disk_wait([&] { const auto st = sched.stats(); return st.disk_entries >= 1 && !st.disk_in_flight; }, what + ": the conversation written while idle");
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    std::vector<uint32_t> ids = first.prompt;
    for (uint32_t id : ids_of(reply)) ids.push_back(id);
    const std::vector<uint32_t> more = prompt_of(50, 30, vocab);
    ids.insert(ids.end(), more.begin(), more.end());
    const bool held = arm == JobRead::held || arm == JobRead::held_group;
    // Each chunk read waits ten seconds where the request must run before the read could end, and less where the read must end.
    options.pace = std::chrono::milliseconds(arm == JobRead::paced ? 10000 : arm == JobRead::same_round || arm == JobRead::seat ? 2000 : held ? 0 : 500);
    std::vector<std::shared_ptr<HeldDone>> holds;
    for (size_t k = 0; k < width; ++k) {
        holds.push_back(std::make_shared<HeldDone>());
        holds.back()->set_threads(1);
    }
    const auto hold = [&](bool on, std::thread::id loop) {
        for (const auto& h : holds) {
            std::lock_guard<std::mutex> lk(h->m);
            h->loop = loop;
            h->held = on;
        }
    };
    const auto count = [&](size_t HeldDone::*field) {
        size_t n = 0;
        for (const auto& h : holds) {
            std::lock_guard<std::mutex> lk(h->m);
            n += (*h).*field;
        }
        return n;
    };
    const auto asked = [&] { return count(&HeldDone::asked); };
    const Make short_of = held ? on(weights, [holds] { return std::vector<backend::BackendPtr>(holds.begin(), holds.end()); }, 8, 0, 0, 0, false, width, []() -> std::optional<size_t> { return (size_t)1 << 20; })
                               : on(weights, [] { return cpus(1); }, 8, 0, 0, 0, false, 1, []() -> std::optional<size_t> { return (size_t)1 << 20; });
    const Req donor{prompt_of(20, 1580, vocab), 20}, big{prompt_of(30, 1800, vocab), 20}, small{prompt_of(60, 100, vocab), 10};
    const size_t seats = arm == JobRead::shared || arm == JobRead::seat ? 1 : arm == JobRead::same_round ? 3 : 2;
    Reply got;
    size_t done_at_end = 0, started = 0, gave_way = 0, reused = 0;
    std::atomic<size_t> started_waiting{0}, still_queued{0};
    double queued = 0;
    {
        auto model = short_of(2048, 16);
        require(model->kv_pool_blocks(0) == 16, what + ": a pool of " + std::to_string(model->kv_pool_blocks(0)) + " blocks, against 16");
        server::Scheduler sched(*model, tok, seats, 64, 0, false, (size_t)1 << 16, nullptr, 0, false, options);
        const auto moves = [&](server::Move m) { return sched.stats().moves[(size_t)m]; };
        // What each arm does as a pass retires, on the scheduler's thread, set before it runs.
        std::atomic<const server::Request*> watched{nullptr};
        std::shared_ptr<server::Request> h, second, wh, xh;
        std::atomic<size_t> passes{0};
        std::atomic<bool> seen{false}, sent{false}, counting{false};
        const Req w{prompt_of(63, 1400, vocab), 20};
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            if (arm == JobRead::paced || held) {
                // The request's first pass says how many reads started while it waited.
                const server::Request* b = watched.load();
                if (!b || seen.load() || std::find(t.requests.begin(), t.requests.end(), b) == t.requests.end()) return;
                started_waiting.store(sched.stats().moves[(size_t)server::Move::read_started]);
                seen.store(true);
            } else if (arm == JobRead::seat && counting.load()) {
                // The request in the one seat submits a second, which waits for the seat, and then gives the job its ids, whose read must start while the second waits.
                const size_t n = ++passes;
                if (n == 1) {
                    second = sched.submit(small.prompt, params_of(small));
                    sent.store(true);
                }
                if (n == 2) sched.follow(h, ids, true);
                if (n == 40) {
                    const auto st = sched.stats();
                    started_waiting.store(st.moves[(size_t)server::Move::read_started]);
                    still_queued.store(st.queued);
                }
            } else if (arm == JobRead::same_round && !sent.load() && sched.stats().moves[(size_t)server::Move::read_started]) {
                // At the first pass of the request running beside the job's read, one needing more room than the read leaves and the job's own next turn arrive together.
                wh = sched.submit(w.prompt, params_of(w));
                xh = sched.submit(ids, params_of(Req{ids, 20}));
                sent.store(true);
            }
        };
        std::thread runner([&] { sched.run(); });
        try {
            within_disk_wait([&] { return sched.stats().disk_entries >= 1; }, what + ": the kept entry adopted");
            if (arm == JobRead::paced || held) {
                // A donor of 13 blocks leaves three free, the job's whole room, of which its read takes two.
                h = sched.submit(donor.prompt, params_of(donor));
                drain(*h);
                if (held) hold(true, runner.get_id());
                sched.follow(h, ids, true);
                within_a_minute([&] { return moves(server::Move::read_started) >= 1; }, what + ": the job's read started");
                // Nothing but the read submits while the copies are held, so the request arrives with copies in flight.
                if (held) within_disk_wait([&] { return count(&HeldDone::submitted) >= width; }, what + ": the read's first copies submitted");
                const size_t before = asked();
                const auto b = sched.submit(big.prompt, params_of(big));
                watched.store(b.get());
                if (held) {
                    within_a_minute([&] { return asked() >= before + 200; }, what + ": the round looking at the held copies 200 times");
                    still_queued.store(sched.stats().queued);
                    gave_way = moves(server::Move::job_gave_way);
                    hold(false, runner.get_id());
                }
                got = drain(*b);
                queued = b->timings().queued_ms;
                const auto st = sched.stats();
                done_at_end = st.moves[(size_t)server::Move::read_done];
                started = st.moves[(size_t)server::Move::read_started];
            } else if (arm == JobRead::shared) {
                h = sched.submit(small.prompt, params_of(small));
                drain(*h);
                sched.follow(h, ids, true);
                within_a_minute([&] { return moves(server::Move::read_started) >= 1; }, what + ": the job's read started");
                // The next turn reserves the whole pool, so it lacks the read's room, and the job's read, which prefetch never shows it with its one seat, is its own history.
                const Req next{ids, 1650};
                const auto x = sched.submit(next.prompt, params_of(next));
                got = drain(*x);
                reused = x->reused();
                gave_way = moves(server::Move::job_gave_way);
                done_at_end = moves(server::Move::read_done);
            } else if (arm == JobRead::seat) {
                h = sched.submit(small.prompt, params_of(small));
                drain(*h);
                const Req a{prompt_of(62, 200, vocab), 64};
                counting.store(true);
                drain(*sched.submit(a.prompt, params_of(a)));
                require(passes.load() >= 40 && sent.load(), what + ": the first request ran " + std::to_string(passes.load()) + " passes, against 40");
                drain(*second);
                within_disk_wait([&] { return moves(server::Move::read_done) >= 1; }, what + ": the job's read done");
                gave_way = moves(server::Move::job_gave_way);
                started = moves(server::Move::read_started);
            } else {
                h = sched.submit(small.prompt, params_of(small));
                drain(*h);
                sched.follow(h, ids, true);
                within_a_minute([&] { return moves(server::Move::read_started) >= 1; }, what + ": the job's read started");
                // A request of four blocks runs beside the job's read.
                const Req a{prompt_of(62, 300, vocab), 200};
                drain(*sched.submit(a.prompt, params_of(a)));
                require(sent.load(), what + ": the two requests were not sent while the first ran");
                drain(*wh);
                got = drain(*xh);
                reused = xh->reused();
                gave_way = moves(server::Move::job_gave_way);
            }
        } catch (...) {
            hold(false, std::thread::id{});
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    std::cout << "server-resume: " << what << ": " << started << " reads started, " << started_waiting.load() << " by the request's first pass or while it waited, " << done_at_end << " completed, " << gave_way << " given way, "
              << reused << " tokens reused, the request queued " << queued << " ms" << std::endl;
    if (arm == JobRead::paced || held) {
        require(!done_at_end, what + ": the request ran only once the job's read had completed (" + std::to_string(done_at_end) + " reads done), so the read held the room it needed");
        require(started_waiting == 1, what + ": " + std::to_string(started_waiting.load()) + " reads started by the request's first pass, against the job's one, no job read starting while it waited for room");
        auto fresh = on(weights, [width] { return cpus(width); }, 8, 0, 0, 0, false, width)(2048, 16);
        same(serve(*fresh, tok, 1, {{big}})[0], got, what + ", the request");
    }
    // Its room comes back once the read's copies have retired, not once its reader has ended its ten-second chunk.
    if (arm == JobRead::paced) require(queued < 5000, what + ": the request queued " + std::to_string(queued) + " ms, waiting for the read's reader");
    if (held) require(still_queued == 1 && gave_way >= 1, what + ": with the copies held, " + std::to_string(still_queued.load()) + " requests queued and " + std::to_string(gave_way) + " given way, against the request waiting for its room behind the read stopped");
    if (arm == JobRead::shared) {
        require(done_at_end == 1 && !gave_way && reused >= 2 * kBlock, what + ": " + std::to_string(done_at_end) + " reads done, " + std::to_string(gave_way) + " given way and " + std::to_string(reused) + " tokens reused, against the turn waiting for the job's read and forking its 256 rows");
    }
    if (arm == JobRead::seat) {
        require(started_waiting == 1 && still_queued == 1, what + ": " + std::to_string(started_waiting.load()) + " reads started with " + std::to_string(still_queued.load()) + " requests waiting for the seat, against the job's read starting while one waits");
        require(!gave_way && started == 1, what + ": " + std::to_string(gave_way) + " given way and " + std::to_string(started) + " reads started, against a read no request short of a seat alone stops");
    }
    if (arm == JobRead::same_round) {
        require(gave_way >= 1, what + ": the job's read did not give way to the request needing its room");
        require(reused >= 2 * kBlock, what + ": the next turn reused " + std::to_string(reused) + " tokens, against the 256 on disk, so it waited for the read stopped in its round and looked at the disk no more");
        auto fresh = on(weights, [] { return cpus(1); })(2048, 16);
        same(serve(*fresh, tok, 1, {{Req{ids, 20}}})[0], got, what + ", the next turn");
    }
}

// Reads from disk straight into the devices, a job's or a queued request's, hold the last free blocks when a running request's growth step falls due (docs/SERVER.md, The round); the arms are described in docs/TESTS.md.
enum class GrowthRead { job, queued, beside, pausing };
void read_gives_growth_room(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab, GrowthRead arm) {
    const std::string what = std::string("a request growing into the room of ") + (arm == GrowthRead::queued ? "a queued request's read" : arm == GrowthRead::beside ? "a job's read beside another request" :
                              arm == GrowthRead::pausing ? "a later request in flight, a queued request's read beside" : "a job's read");
    const bool queued = arm == GrowthRead::queued || arm == GrowthRead::pausing;
    const size_t stages = arm == GrowthRead::pausing ? 2 : 1;
    DiskRoot disk("growth-read");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    options.read_wait = std::chrono::minutes(10);
    const Req first{prompt_of(10, 300, vocab), 20};
    Reply reply;
    {
        server::DiskOptions writes_at_once = options;
        writes_at_once.idle = std::chrono::milliseconds(0);
        auto model = on(weights, [stages] { return cpus(stages); })(2048, 16);
        server::Scheduler sched(*model, tok, 1, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, writes_at_once);
        std::thread runner([&] { sched.run(); });
        try {
            reply = drain(*sched.submit(first.prompt, params_of(first)));
            within_disk_wait([&] { const auto st = sched.stats(); return st.disk_entries >= 1 && !st.disk_in_flight; }, what + ": the conversation written while idle");
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    std::vector<uint32_t> ids = first.prompt;
    for (uint32_t id : ids_of(reply)) ids.push_back(id);
    const std::vector<uint32_t> more = prompt_of(50, 30, vocab);
    ids.insert(ids.end(), more.begin(), more.end());
    // A chunk's read outlasts the tokens up to the growth step.
    options.pace = std::chrono::milliseconds(4000);
    const auto alone = [&](const Req& r) {
        auto fresh = on(weights, [stages] { return cpus(stages); })(2048, 16);
        return serve(*fresh, tok, 1, {{r}})[0];
    };
    const Req small{prompt_of(60, 100, vocab), 10}, next{ids, 20};
    // The read holds two blocks and the requests every other one once the first's step falls due.
    std::vector<Req> running = {{prompt_of(30, arm == GrowthRead::beside ? 1018 : 1530, vocab), 0}};
    if (arm == GrowthRead::beside) running.push_back({prompt_of(31, 100, vocab), 400});
    if (arm == GrowthRead::pausing) {
        running.push_back({prompt_of(31, 1530, vocab), 0});
        for (Req& r : running) r.stop = stop_at(tok, ids_of(alone(r)), 320);
    }
    std::vector<Reply> got;
    Reply after;
    server::Scheduler::Stats st;
    size_t reused = 0;
    {
        const std::vector<std::shared_ptr<Hooked>> devices = hooked(stages);
        auto model = on(weights, [&devices] { return std::vector<backend::BackendPtr>(devices.begin(), devices.end()); }, 8, 0, 0, 0, false, 1,
                        []() -> std::optional<size_t> { return (size_t)1 << 20; })(arm == GrowthRead::pausing ? 3840 : 2048, 16);
        server::Scheduler sched(*model, tok, 3, 64, 0, false, (size_t)1 << 16, nullptr, 0, false, options);
        // The prompt with the fewest rows left reads first, so the later request comes after `lead` of the first's slices, and the first's step falls due first.
        std::vector<std::shared_ptr<server::Request>> handles(running.size());
        std::atomic<size_t> lead{0};
        devices[0]->hook = [&] {
            if (!lead) return;
            if (lead == 1) handles[1] = sched.submit(running[1].prompt, params_of(running[1]));
            --lead;
        };
        std::thread runner([&] { sched.run(); });
        try {
            within_disk_wait([&] { return sched.stats().disk_entries >= 1; }, what + ": the kept entry adopted");
            std::shared_ptr<server::Request> waits;
            if (queued) {
                waits = sched.submit(next.prompt, params_of(next));
            } else {
                const auto h = sched.submit(small.prompt, params_of(small));
                drain(*h);
                sched.follow(h, ids, true);
            }
            within_a_minute([&] { return sched.stats().moves[(size_t)server::Move::read_started] >= 1; }, what + ": the read started");
            const size_t at_once = arm == GrowthRead::pausing ? 1 : running.size();
            if (arm == GrowthRead::pausing) lead = 32;
            for (size_t i = 0; i < at_once; ++i) handles[i] = sched.submit(running[i].prompt, params_of(running[i]));
            got.push_back(drain(*handles[0]));
            require(!lead, what + ": the later request was never submitted");
            st = sched.stats();
            for (size_t i = 1; i < handles.size(); ++i) got.push_back(drain(*handles[i]));
            if (waits) {
                after = drain(*waits);
                reused = waits->reused();
            }
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    const auto moves = [&](server::Move m) { return st.moves[(size_t)m]; };
    const size_t started = moves(server::Move::read_started), done = moves(server::Move::read_done), refused = moves(server::Move::read_refused), gave_way = moves(server::Move::job_gave_way);
    std::cout << "server-resume: " << what << ": " << got[0].size() << " tokens, " << st.stalls << " passes sat out, " << st.waits << " for a request in flight, " << started << " reads started, " << done << " done, " << refused << " refused and " << gave_way
              << " given way by its end, " << reused << " tokens reused by the queued request" << std::endl;
    require(!done, what + ": the read ended before the request did, so its growth may not have met it");
    if (arm == GrowthRead::pausing) require(st.waits >= 1 && !refused, what + ": " + std::to_string(st.waits) + " waits for the request in flight and " + std::to_string(refused) + " reads refused, against one or more and none");
    else require((queued ? refused : gave_way) == 1, what + ": " + std::to_string(refused) + " refused and " + std::to_string(gave_way) + " given way, against one read stopped once");
    for (size_t i = 0; i < running.size(); ++i) same(alone(running[i]), got[i], what + ", request " + std::to_string(i));
    if (!queued) return;
    require(reused >= 2 * kBlock, what + ": the queued request reused " + std::to_string(reused) + " tokens, against the 256 on disk");
    same(alone(next), after, what + ", the queued request");
}

// A device whose copies run beside its passes and retire only when the test lets them, as those of a card with a second stream may.
struct HeldBeside : backend::CpuBackend {
    std::mutex m;
    bool held = true;
    std::vector<backend::Ticket> tickets;
    bool runs_beside() const override { return true; }
    backend::Ticket submit_beside() override {
        const backend::Ticket t = CpuBackend::submit_beside();
        std::lock_guard<std::mutex> lk(m);
        tickets.push_back(t);
        return t;
    }
    bool done(backend::Ticket t) noexcept override {
        {
            std::lock_guard<std::mutex> lk(m);
            if (held && std::find(tickets.begin(), tickets.end(), t) != tickets.end()) return false;
        }
        return CpuBackend::done(t);
    }
    void let() {
        std::lock_guard<std::mutex> lk(m);
        held = false;
    }
};
// A donor the count evicted holds its two blocks while its copy to host memory runs, and a lone request's growth step needs them: it waits for the copy, and past the wait's bound (`never`) it ends alone and the next request is served.
void held_copy_gives_growth_room(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab, bool never) {
    const std::string what = std::string("a request growing into the room of a donor being copied") + (never ? ", the copy never retiring" : "");
    auto held = std::make_shared<HeldBeside>();
    held->set_threads(1);
    DiskRoot disk("growth-copy");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.wait = never ? std::chrono::milliseconds(300) : std::chrono::milliseconds(60000);
    const Req long_one{prompt_of(30, 1530, vocab), 0}, next{prompt_of(63, 200, vocab), 20};
    const auto alone = [&](const Req& r) {
        auto fresh = on(weights, [] { return cpus(1); })(2048, 16);
        return serve(*fresh, tok, 1, {{r}})[0];
    };
    Reply got, after;
    std::string end;
    {
        auto model = on(weights, [held] { return std::vector<backend::BackendPtr>{held}; })(2048, 16);
        server::Scheduler sched(*model, tok, 1, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            // One seat keeps one donor, so the second conversation evicts the first.
            for (uint32_t k = 0; k < 2; ++k) {
                const Req r{prompt_of(60 + k, 240, vocab), 10};
                drain(*sched.submit(r.prompt, params_of(r)));
            }
            within_a_minute([&] { std::lock_guard<std::mutex> lk(held->m); return !held->tickets.empty(); }, what + ": the evicted donor's copy submitted");
            const auto h = sched.submit(long_one.prompt, params_of(long_one));
            const auto n = sched.submit(next.prompt, params_of(next));
            if (!never) {
                within_a_minute([&] { return sched.stats().stalls >= 1; }, what + ": the request's step finding no room");
                held->let();
            }
            got = collect(*h, never);
            end = h->finish() + " " + h->error();
            after = drain(*n);
        } catch (...) {
            held->let();
            sched.stop();
            runner.join();
            throw;
        }
        held->let();
        sched.stop();
        runner.join();
    }
    std::cout << "server-resume: " << what << ": " << got.size() << " tokens, ended with " << end << std::endl;
    if (never) require(end.rfind("error", 0) == 0 && end.find("no room for the reply to go on") != std::string::npos, what + ": the request ended with " + end + ", against its own error");
    else {
        require(end.rfind("length", 0) == 0, what + ": the request ended with " + end);
        same(alone(long_one), got, what + ", the request");
    }
    same(alone(next), after, what + ", the request after it");
}

// The only reply waits for a step of two blocks, one free and one held by an evicted donor's copy: a job that fits the free one starts and reads only once the reply has left, the copy held all the while (issue 4615).
void job_waits_for_stalled_reply(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a job beside the only reply, which waits for room";
    auto held = std::make_shared<HeldBeside>();
    held->set_threads(1);
    const Req long_one{prompt_of(30, 1530, vocab), 0};
    auto fresh = on(weights, [] { return cpus(1); })(2048, 16);
    const Reply alone = serve(*fresh, tok, 1, {{long_one}})[0];
    Reply got;
    const auto started = [](const server::Scheduler::Stats& s) { return s.moves[(size_t)server::Move::job_started]; };
    {
        auto model = on(weights, [held] { return std::vector<backend::BackendPtr>{held}; })(2048, 16);
        server::Scheduler sched(*model, tok, 2, 64, 0, false, 4 * ((size_t)64 << 20));
        std::thread runner([&] { sched.run(); });
        try {
            // Two seats keep two donors, so the third conversation evicts the first; each holds one block, its reply's one token never read.
            std::shared_ptr<server::Request> last;
            for (uint32_t k = 0; k < 3; ++k) {
                const Req r{prompt_of(60 + k, 128, vocab), 1};
                last = sched.submit(r.prompt, params_of(r));
                drain(*last);
            }
            within_a_minute([&] { std::lock_guard<std::mutex> lk(held->m); return !held->tickets.empty(); }, what + ": the evicted donor's copy submitted");
            const auto h = sched.submit(long_one.prompt, params_of(long_one));
            within_a_minute([&] { return sched.stats().stalls >= 1; }, what + ": the reply's step finding no room");
            const auto before = sched.stats();
            sched.follow(last, prompt_of(40, 150, vocab), true);
            within_a_minute([&] { const auto s = sched.stats(); return s.jobs == 1 || started(s) > started(before); }, what + ": the job in line");
            // The loop looks for the copy's end every millisecond meanwhile, each time with a seat and a block free, which the job takes once the reply is cancelled.
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            const auto during = sched.stats();
            require(during.active == 1 && started(during) == started(before) && during.reprefill_rows == before.reprefill_rows,
                    what + ": " + std::to_string(started(during) - started(before)) + " jobs started and read " + std::to_string(during.reprefill_rows - before.reprefill_rows) + " rows, against none");
            // Read before the cancel, behind which the channel gives a waiting row's id alone.
            for (server::Request::Token t; h->next(t, server::Request::Clock::now()) == server::Request::Next::id;) got.push_back(std::move(t));
            require(!got.empty(), what + ": no token of the reply on its channel");
            h->cancel();
            collect(*h);
            within_a_minute([&] { const auto s = sched.stats(); return s.jobs == 0 && s.reprefill_rows == during.reprefill_rows + 128; }, what + ": the job's block read once the reply had left");
            held->let();
        } catch (...) {
            held->let();
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    same(alone, got, what, true);
}

// A job that gave way to a conversation's turn starts again only where that turn's room is spare beside it (Cache::job_spare, docs/SERVER.md, Protocol).
// On 16 blocks a job that fits only while the conversation is idle must start once over five turns, and no pass may hold its rows beside a turn's.
void job_between_turns(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a job that fits only between a long conversation's turns";
    const size_t turns = 5, at = 4;
    // The conversation as it runs alone: each turn its history and a new message of 10 tokens, capped at 512 and ended at its reply's token `at` by a stop string.
    std::vector<Req> conversation;
    std::vector<Reply> alone;
    std::vector<uint32_t> history = prompt_of(40, 390, vocab);
    for (size_t k = 0; k < turns; ++k) {
        if (k) {
            for (uint32_t id : ids_of(alone.back())) history.push_back(id);
            const std::vector<uint32_t> message = prompt_of(41 + (uint32_t)k, 10, vocab);
            history.insert(history.end(), message.begin(), message.end());
        }
        Req turn{history, 8};
        auto first = make(2048, 16);
        turn.stop = stop_at(tok, ids_of(serve(*first, tok, 1, {{turn}})[0]), at);
        turn.cap = 512;
        auto model = make(2048, 16);
        alone.push_back(serve(*model, tok, 1, {{turn}})[0]);
        require(alone.back().size() == at + 1, what + ": turn " + std::to_string(k) + " alone gave " + std::to_string(alone.back().size()) + " tokens, against its stop at token " + std::to_string(at));
        conversation.push_back(turn);
    }
    const Req other{prompt_of(50, 300, vocab), 20};
    std::vector<Reply> got;
    size_t started = 0, gave_way = 0, mixed = 0, job_passes = 0;
    {
        auto model = make(2048, 16);
        require(model->kv_pool_blocks(0) == 16, what + ": a pool of " + std::to_string(model->kv_pool_blocks(0)) + " blocks, against 16");
        server::Scheduler sched(*model, tok, 3, 64, 0, false, 0);
        std::mutex handles;
        // Every handle stays held until the scheduler stops, so no request the case sent is freed and its address given to the job, which would read as the test's own.
        std::vector<std::shared_ptr<server::Request>> held;
        std::set<const server::Request*> mine;
        std::shared_ptr<server::Request> second;
        std::atomic<bool> sent{false};
        // A pass's rows are a turn's or the other conversation's where the test holds the request, and the job's otherwise.
        // The job's first pass sends the second turn, so the turn finds the job running whatever the threads' timing.
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            std::lock_guard<std::mutex> lk(handles);
            bool request = false, job = false;
            for (const server::Request* r : t.requests) (mine.count(r) ? request : job) = true;
            mixed += request && job;
            job_passes += job;
            if (job && !sent.load()) {
                second = sched.submit(conversation[1].prompt, params_of(conversation[1]));
                mine.insert(second.get());
                sent.store(true);
            }
        };
        const auto submit = [&](const Req& r) {
            std::lock_guard<std::mutex> lk(handles);
            auto h = sched.submit(r.prompt, params_of(r));
            mine.insert(h.get());
            held.push_back(h);
            return h;
        };
        const auto moves = [&](server::Move m) { return sched.stats().moves[(size_t)m]; };
        std::thread runner([&] { sched.run(); });
        try {
            got.push_back(drain(*submit(conversation[0])));
            const auto h = submit(other);
            std::vector<uint32_t> ids = other.prompt;
            for (uint32_t id : ids_of(drain(*h))) ids.push_back(id);
            // The other conversation's next turn: 1340 ids, eight whole blocks past the two it forks, which the pool holds only while the long conversation is idle.
            const std::vector<uint32_t> more = prompt_of(51, 1340 - ids.size(), vocab);
            ids.insert(ids.end(), more.begin(), more.end());
            sched.follow(h, ids, true);
            within_a_minute([&] { return moves(server::Move::job_started) >= 1; }, what + ": the job started while the conversation was idle");
            within_a_minute([&] { return sent.load(); }, what + ": the second turn sent at the job's first pass");
            for (size_t k = 1; k < turns; ++k) {
                got.push_back(drain(*(k == 1 ? second : submit(conversation[k]))));
                // Between turns the job may restart; a turn sent before that round's job check skips it, which can hide a restart but never fail the case.
                within_a_minute([&] { return sched.stats().active == 0; }, what + ": turn " + std::to_string(k) + " left the scheduler");
            }
            started = moves(server::Move::job_started);
            gave_way = moves(server::Move::job_gave_way);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    for (size_t k = 0; k < turns; ++k) same(alone[k], got[k], what + ", turn " + std::to_string(k));
    const std::string seen = std::to_string(started) + " job starts, " + std::to_string(gave_way) + " given way, " + std::to_string(job_passes) + " passes of the job, " + std::to_string(mixed) + " holding a turn's rows too";
    std::cout << "server-resume: " << what << ": " << seen << std::endl;
    require(gave_way >= 1 && job_passes >= 1, what + ": " + seen + ", against a job that read and gave way to a turn");
    require(started == 1, what + ": " + seen + ", against one start, the job starting again only where the turn's room is spare beside it");
    require(!mixed, what + ": " + seen + ", against no pass holding both");
}

// A restart whose host memory cannot hold one whole copy of a kept conversation (A20, docs/CACHE-PLAN.md): its next turn must still reuse every row its files hold, read from disk straight to the devices, with its reply on a fresh model.
// The second server has a host tier of 64 KiB and 1 MiB free, and the stream's faults are a flipped byte, a turn cancelled mid-read and a stop mid-read (docs/TESTS.md).
enum class Streamed { whole, corrupt, cancelled, stopped, device_fails, shared, partial, group, setup_fails };
// A CPU backend whose first submission after a copy out of a read ring's slot it imported (a streamed chunk's, kChunk bytes) throws.
struct StreamFails : backend::CpuBackend {
    std::mutex m;
    std::set<const backend::Buffer*> views;
    bool armed = false, copied = false, failed = false;
    bool setup = false;   // the read's first view of a slot throws instead, so the stream fails as it is set up
    backend::BufferPtr wrap_host(void* memory, size_t bytes) override {
        {
            std::lock_guard<std::mutex> lk(m);
            if (setup && armed && !failed && bytes == server::DiskStore::kChunk) {
                failed = true;
                throw std::runtime_error("injected stream setup failure");
            }
        }
        backend::BufferPtr b = CpuBackend::wrap_host(memory, bytes);
        std::lock_guard<std::mutex> lk(m);
        if (b && bytes == server::DiskStore::kChunk) views.insert(b.get());
        return b;
    }
    void copy(backend::Buffer& dst, size_t dst_off, const backend::Buffer& src, size_t src_off, size_t bytes) override {
        {
            std::lock_guard<std::mutex> lk(m);
            copied = copied || (armed && views.count(&src));
        }
        CpuBackend::copy(dst, dst_off, src, src_off, bytes);
    }
    backend::Ticket submit() override {
        {
            std::lock_guard<std::mutex> lk(m);
            if (copied && !failed) {
                failed = true;
                throw std::runtime_error("injected stream submission failure");
            }
        }
        return CpuBackend::submit();
    }
};
void restart_without_host_memory(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab, Streamed fault) {
    const std::string what = std::string("a restart with host memory for no whole copy") +
                             (fault == Streamed::corrupt ? ", its file corrupt" : fault == Streamed::cancelled ? ", its turn cancelled mid-read" : fault == Streamed::stopped ? ", stopped mid-read" :
                              fault == Streamed::device_fails ? ", its copies' submission failing beside another reply" : fault == Streamed::shared ? ", two turns on one stream, one cancelled" :
                              fault == Streamed::partial ? ", its file longer than the turn's use of it" : fault == Streamed::group ? ", over a tensor group of two" :
                              fault == Streamed::setup_fails ? ", its stream failing as it is set up" : "");
    // A tensor group restores each member's storage into the blocks its first member takes (Model::restore_into), on both servers alike, since a file's layout names the members.
    const size_t width = fault == Streamed::group ? 2 : 1;
    const Make whole = on(weights, [width] { return cpus(width); }, 8, 0, 0, 0, false, width);
    DiskRoot disk("streamed");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    // A file longer than the turn's use of it: the conversation keeps 384 rows, of which the turn shares 256, so the stream reads the rest of the file and sends none of it.
    const Req first{prompt_of(10, fault == Streamed::partial ? 400 : 300, vocab), 20};
    Reply reply;
    {
        // The first server writes its turn as soon as it is idle, while the second keeps the default moment, so no idle write runs beside its read.
        server::DiskOptions writes_at_once = options;
        writes_at_once.idle = std::chrono::milliseconds(0);
        auto model = whole(2048, 16);
        server::Scheduler sched(*model, tok, 1, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, writes_at_once);
        std::thread runner([&] { sched.run(); });
        try {
            reply = drain(*sched.submit(first.prompt, params_of(first)));
            within_disk_wait([&] { const auto st = sched.stats(); return st.disk_entries >= 1 && !st.disk_in_flight; }, what + ": the conversation written while idle");
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    Req next{first.prompt, 32};
    for (uint32_t id : ids_of(reply)) next.prompt.push_back(id);
    const std::vector<uint32_t> more = prompt_of(50, 30, vocab);
    next.prompt.insert(next.prompt.end(), more.begin(), more.end());
    if (fault == Streamed::partial) {
        next.prompt.assign(first.prompt.begin(), first.prompt.begin() + 300);
        next.prompt.insert(next.prompt.end(), more.begin(), more.end());
    }
    if (fault == Streamed::corrupt) {
        const std::vector<fs::path> files = disk.files(".kv");
        require(files.size() == 1, what + ": " + std::to_string(files.size()) + " entry files kept, against one");
        std::fstream f(files[0], std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(-(std::streamoff)server::DiskStore::kAlign, std::ios::end);
        const char byte = (char)f.peek();
        f.seekp(-(std::streamoff)server::DiskStore::kAlign, std::ios::end);
        f.put((char)(byte ^ 0x5a));
    }
    if (fault == Streamed::cancelled || fault == Streamed::stopped || fault == Streamed::shared) options.pace = std::chrono::milliseconds(2000);
    auto failing = std::make_shared<StreamFails>();
    failing->set_threads(1);
    failing->setup = fault == Streamed::setup_fails;
    const auto host_memory = []() -> std::optional<size_t> { return (size_t)1 << 20; };
    const Make short_of = fault == Streamed::device_fails || fault == Streamed::setup_fails ? on(weights, [failing] { return std::vector<backend::BackendPtr>{failing}; }, 8, 0, 0, 0, false, 1, host_memory)
                                                          : on(weights, [width] { return cpus(width); }, 8, 0, 0, 0, false, width, host_memory);
    const Req other{prompt_of(33, 200, vocab), 64};
    Reply got, other_got;
    size_t reused = 0, file_bytes = 0;
    server::Scheduler::Stats st;
    server::Request::Restore record;
    {
        auto model = short_of(2048, 16);
        for (size_t b : model->host_layout(3 * kBlock).device_bytes) file_bytes += b;
        // Two turns wait for a read side by side only where two may wait.
        server::Scheduler sched(*model, tok, fault == Streamed::shared ? 2 : 1, 64, 0, false, (size_t)1 << 16, nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            within_disk_wait([&] { return sched.stats().disk_entries >= 1; }, what + ": the kept entry adopted");
            {
                std::lock_guard<std::mutex> lk(failing->m);
                failing->armed = true;
            }
            const auto o = fault == Streamed::device_fails ? sched.submit(other.prompt, params_of(other)) : nullptr;
            auto h = sched.submit(next.prompt, params_of(next));
            if (fault == Streamed::shared) {
                // A second turn of the same length on the same history, its last words another's, waits for the same stream; the first is cancelled while both wait.
                Req second = next;
                const std::vector<uint32_t> tail = prompt_of(51, more.size(), vocab);
                std::copy(tail.begin(), tail.end(), second.prompt.end() - (std::ptrdiff_t)tail.size());
                const auto h2 = sched.submit(second.prompt, params_of(second));
                within_disk_wait([&] { return sched.stats().disk_waits >= 2; }, what + ": both turns waiting for the read");
                h->cancel();
                collect(*h);
                require(h->finish() == "cancel", what + ": the cancelled turn ended with " + h->finish());
                h = h2;
                next = second;
            }
            if (fault == Streamed::cancelled || fault == Streamed::stopped) {
                within_disk_wait([&] { return sched.stats().disk_waits >= 1; }, what + ": the turn waiting for its read");
                if (fault == Streamed::stopped) {
                    sched.stop();
                    runner.join();
                    collect(*h);
                    require(h->finish() == "cancel", what + ": the turn ended with " + h->finish() + " at the stop");
                    std::cout << "server-resume: " << what << ": the stop ended the turn and the read" << std::endl;
                    return;
                }
                h->cancel();
                collect(*h);
                require(h->finish() == "cancel", what + ": the cancelled turn ended with " + h->finish());
                // A stream still running holds its blocks as a donor being filled, so the ledger adds up whether it has ended or not.
                ledger(sched.stats(), *model, what + ", mid-read");
                h = sched.submit(next.prompt, params_of(next));
            }
            got = drain(*h);
            if (o) other_got = drain(*o);
            reused = h->reused();
            record = h->restore();
            // A stream that failed as it was set up leaves no read in flight behind it, its files' pin given back.
            if (fault == Streamed::setup_fails) within_disk_wait([&] { return !sched.stats().disk_in_flight; }, what + ": nothing left in flight");
            // The job a turn leaves behind may still run once its reply is drained; the ledger holds once it has ended too.
            within_a_minute([&] { const auto now = sched.stats(); return !now.active && !now.jobs; }, what + ": every request and job ended");
            st = sched.stats();
            ledger(st, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    if (fault == Streamed::device_fails) {
        require(failing->failed && !reused && !st.disk_hits && !st.disk_errors && st.disk_entries == 1, what + ": the next turn reused " + std::to_string(reused) + " tokens, " + std::to_string(st.disk_hits) +
                                                                     " entries read, " + std::to_string(st.disk_errors) + " reads failed and " + std::to_string(st.disk_entries) + " entries kept, against none, none, none and one");
        auto alone = on(weights, [] { return cpus(1); })(2048, 16);
        same(serve(*alone, tok, 1, {{other}})[0], other_got, what + ", the other reply");
    } else if (fault == Streamed::setup_fails) {
        require(failing->failed && !reused && !st.disk_hits && st.disk_refused == 1 && !st.disk_in_flight && st.disk_entries == 1,
                what + ": the next turn reused " + std::to_string(reused) + " tokens, " + std::to_string(st.disk_hits) + " entries read, " + std::to_string(st.disk_refused) + " reads refused, " +
                    std::to_string(st.disk_in_flight) + " in flight and " + std::to_string(st.disk_entries) + " entries kept, against none, none, one, none and one");
    } else if (fault == Streamed::corrupt)
        require(!reused && !st.disk_hits && st.disk_errors == 1, what + ": the next turn reused " + std::to_string(reused) + " tokens, " + std::to_string(st.disk_hits) + " entries read and " +
                                                                     std::to_string(st.disk_errors) + " reads failed, against none, none and one");
    else
        require(reused == 2 * kBlock && st.disk_hits == 1 && !st.disk_refused && (fault != Streamed::shared || st.disk_waits == 2),
                what + ": the next turn reused " + std::to_string(reused) + " tokens, " + std::to_string(st.disk_hits) + " entries read, " + std::to_string(st.disk_refused) + " reads refused and " +
                    std::to_string(st.disk_waits) + " waits, against 256, 1, none and two on one read");
    if (fault == Streamed::partial)
        require(st.disk_bytes_read == file_bytes, what + ": " + std::to_string(st.disk_bytes_read) + " bytes read, against the 384-row file's " + std::to_string(file_bytes));
    // The streamed read's record: one wait and one restore from disk of its 256 rows with its read's time on the request, and one read and one restore from disk in the server's totals, no promotion.
    if (fault == Streamed::whole)
        require(record.waits == 1 && record.restores == 1 && std::string(record.kind) == "disk" && record.tokens == 2 * kBlock && record.read_ms > 0 && record.first_passes == 1 &&
                    st.restore.reads == 1 && st.restore.from_disk == 1 && st.restore.promotions == 0,
                what + ": the turn's record holds " + std::to_string(record.waits) + " waits and " + std::to_string(record.restores) + " restores of " + std::to_string(record.tokens) +
                    " tokens from " + record.kind + ", the server's " + std::to_string(st.restore.reads) + " reads, " + std::to_string(st.restore.from_disk) + " from disk and " +
                    std::to_string(st.restore.promotions) + " promotions");
    auto fresh = whole(2048, 16);
    same(serve(*fresh, tok, 1, {{next}})[0], got, what + ", the next turn");
    std::cout << "server-resume: " << what << ": the next turn reused " << reused << " tokens" << std::endl;
}

// Paused jobs hold the checkpoint slots while a reply runs on, a seat is free, and a chat's next turn has its history on disk, larger than the host tier (issue 4183).
// One job alone gives its slot, and the history is streamed to the devices rather than read again from its first row.
void stream_beside_jobs(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, size_t jobs) {
    const std::string what = "a turn whose history streams from disk beside " + (jobs == 1 ? std::string("a paused job") : std::to_string(jobs) + " paused jobs");
    const std::vector<uint32_t> running = prompt_of(17, 40, vocab), chat = prompt_of(23, 300, vocab), more = prompt_of(24, 40, vocab);
    DiskRoot disk("stream-beside-jobs");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    // Short enough that the turn has no further state to keep, which would ask for a slot of its own.
    std::vector<uint32_t> turn = chat;
    server::Scheduler::Stats before, after;
    size_t reused = 0;
    Reply reply;
    const auto count = [](const server::Scheduler::Stats& s, server::Move m) { return s.moves[(size_t)m]; };
    // The first server writes the chat as soon as it is idle, and the second, with a host tier no history fits, adopts its file.
    for (const bool second : {false, true}) {
        server::DiskOptions own = options;
        if (!second) own.idle = std::chrono::milliseconds(0);
        const size_t host = second ? (size_t)1 << 16 : (size_t)1 << 30;
        auto model = make(4096, 0);
        require(!second || model->host_bytes(kBlock) > host, what + ": the fixture's shortest history fits the host tier");
        server::Scheduler sched(*model, tok, 4, 64, 0, false, host, nullptr, 0, false, own);
        std::thread runner([&] { sched.run(); });
        try {
            if (!second) {
                for (uint32_t id : ids_of(drain(*sched.submit(chat, params_of(Req{chat, 8}), chat.size(), 0)))) turn.push_back(id);
                turn.insert(turn.end(), more.begin(), more.end());
                within_disk_wait([&] { const auto s = sched.stats(); return s.disk_states >= 1 && !s.disk_in_flight; }, what + ": the chat written while idle");
            } else {
                within_disk_wait([&] { return sched.stats().disk_entries >= 1; }, what + ": the chat's file adopted");
                // Under one block, so the reply that keeps the jobs paused holds no state of its own.
                const auto long_reply = sched.submit(running, params_of(Req{running, 2000}), running.size(), 0);
                start_jobs(sched, vocab, jobs, what);
                within_a_minute([&] { const auto s = sched.stats(); return s.active == 1 && s.jobs == jobs && s.checkpoints == jobs; }, what + ": every checkpoint slot held and a seat free");
                before = sched.stats();
                const auto asks = sched.submit(turn, params_of(Req{turn, 8}), turn.size(), 0);
                reply = drain(*asks);
                reused = asks->reused();
                after = sched.stats();
                require(after.reprefill_rows == 0, what + ": a job read on while the reply ran, so it was not paused");
                drain(*long_reply);
                within_a_minute([&] { return sched.stats().jobs == 0; }, what + ": the jobs ended once the reply had");
                ledger(sched.stats(), *model, what);
            }
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    const auto moved = [&](server::Move m) { return count(after, m) - count(before, m); };
    require(reused == 256, what + ": it reused " + std::to_string(reused) + " tokens, against the 256 its file holds, with " + std::to_string(moved(server::Move::read_refused)) + " reads refused");
    require(moved(server::Move::read_started) == 1 && moved(server::Move::read_refused) == 0, what + ": " + std::to_string(moved(server::Move::read_started)) + " reads started and " +
                                                                                                  std::to_string(moved(server::Move::read_refused)) + " refused, against 1 and 0");
    require(moved(server::Move::job_gave_way) == 1, what + ": " + std::to_string(moved(server::Move::job_gave_way)) + " jobs gave way, against 1");
    auto fresh = make(4096, 0);
    same(serve(*fresh, tok, 4, {{Req{turn, 8}}})[0], reply, what);
}

// Entries kept across a restart (docs/design/DISK-TIER.md, Keeping entries across a restart): under --disk-cache-keep three conversations leave three entry files at the stop, which a second scheduler on a fresh model adopts and forks from.
// Variants: `restart_host` bytes for the second scheduler's host tier, `first_host` for the first's, a stop before the idle moment, no byte landing, slow writes, one call to the disk longer than the limit, and repeated idle periods.
void disk_flush(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    for (const int form : {0, 1, 2, 3, 4, 5}) {
        const std::string what = form == 0 ? "a stop before the idle moment" : form == 1 ? "a flush nothing of which lands" : form == 2 ? "a second idle period" : form == 3 ? "a disk slower at the stop than at its probe" : form == 4 ? "a last flush longer than the limit" : "a write longer than the limit";
        DiskRoot disk("flush");
        server::DiskOptions options = disk.options(uint64_t(1) << 30, std::chrono::milliseconds(form == 1 ? 60000 : 0));
        options.keep = true;
        // One call of 25 s to the disk, a file's last flush or the write of a chunk, is past kDiskFlush alone and cannot be cut short, so its file is kept.
        if (form >= 4)
            options.fault = [slow = std::string(form == 4 ? "sync" : "write")](const char* step) {
                if (step == slow) std::this_thread::sleep_for(std::chrono::seconds(25));
                return false;
            };
        // Each file takes 9 s, so the three take longer than kDiskFlush in all while none does alone, and the probe's rate does not show it.
        if (form == 3)
            options.fault = [](const char* step) {
                if (std::string(step) == "write") std::this_thread::sleep_for(std::chrono::seconds(9));
                return false;
            };
        // How long nothing landed before the stop cancelled the write, from the first chunk's end on: the disk's own calls, which the stop waits for however long they take, are no part of it.
        std::chrono::steady_clock::time_point paused;
        double still_s = 0;
        if (form == 1)
            options.fault = [&paused, &still_s](const char* step) {
                const auto now = std::chrono::steady_clock::now();
                if (std::string(step) == "paused") paused = now;
                if (std::string(step) == "resumed") still_s += std::chrono::duration<double>(now - paused).count();
                return false;
            };
        auto model = make(2048, 16);
        double stop_s = 0;
        {
            server::Scheduler sched(*model, tok, 1, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, options);
            std::thread runner([&] { sched.run(); });
            try {
                within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
                for (uint32_t k = 0; k < (form == 0 || form == 3 ? 3u : form == 2 ? 2u : 1u); ++k) {
                    const Req r{prompt_of(40 + k, 300, vocab), 20};
                    drain(*sched.submit(r.prompt, params_of(r)));
                    if (form == 2) within_disk_wait([&] { return sched.stats().disk_entries == k + 1 && !sched.stats().disk_in_flight; }, what + ": conversation " + std::to_string(k) + " written while idle");
                }
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            const auto start = std::chrono::steady_clock::now();
            sched.stop();
            runner.join();
            stop_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }
        // What an entry's description holds at this version of the store's layout (Scheduler::disk_blob), read out of the three files: a change to it without a new DiskStore::kVersion moves these digests.
        // So does a change of behaviour with the layout unchanged, which turn's copy came back or how a prompt's rows are classed, and then the digests are taken again and the version stays.
        if (form == 0) {
            std::vector<std::string> blobs;
            for (const fs::path& file : disk.files(".kv")) {
                std::ifstream in(file, std::ios::binary);
                std::string head((size_t)1 << 20, 0);
                in.read(head.data(), (std::streamsize)head.size());
                uint64_t blob = 0, chunks = 0;
                uint32_t runs = 0;
                std::memcpy(&blob, head.data() + 52, 8);
                std::memcpy(&runs, head.data() + 60, 4);
                std::memcpy(&chunks, head.data() + 64 + 8 * (size_t)runs, 8);
                core::Sha sha(true);
                sha.update(head.data() + 72 + 8 * (size_t)runs + 4 * (size_t)chunks, (size_t)blob);
                blobs.push_back(sha.hex());
            }
            std::sort(blobs.begin(), blobs.end());
            const std::vector<std::string> golden{"1ea3a633430894b6d66b569b8ed56fea7bff1e474327716404c0f72cd115e35b", "4ed81cad3a8d1968469bad680e7a6cc3715157b8b591555fbb1ed69ceecb88c4", "53e3a59594258645edf48056a2abcc07be5945d6414d57cb29c62ca664c98096"};
            std::string got;
            for (const std::string& b : blobs) got += " " + b;
            require(blobs == golden, what + ": the entries' descriptions are" + got + ", not those of layout version 2: bump DiskStore::kVersion if DiskIndex::describe changed, or take the digests again if what the turns leave did");
        }
        const size_t files = disk.files(".kv").size(), want = form == 0 || form == 3 ? 3 : form == 1 ? 0 : form == 2 ? 2 : 1;
        require(files == want && disk.files(".tmp").empty(), what + ": " + std::to_string(files) + " entry files and " + std::to_string(disk.files(".tmp").size()) + " temporary ones left, against " + std::to_string(want) + " and 0");
        if (form == 1) require(still_s >= 19 && still_s < 45, what + ": the stop gave up after " + std::to_string(still_s) + " s with nothing written, against 20 s, and took " + std::to_string(stop_s) + " s in all");
    }
}

// A stop while the store is being made, its digest read and its probe slow, still keeps the conversation: the exit has to wait for the store in any case.
void disk_stop_making(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a stop while the store is being made";
    DiskRoot disk("making");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    options.wait = std::chrono::milliseconds(1);
    auto probing = std::make_shared<std::atomic<bool>>(false);
    options.fault = [probing](const char* step) {
        if (std::string(step) == "probe") {
            probing->store(true);
            std::this_thread::sleep_for(std::chrono::seconds(8));
        }
        return false;
    };
    auto model = make(2048, 16);
    server::Scheduler sched(*model, tok, 1, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, options);
    std::thread runner([&] { sched.run(); });
    const Req r{prompt_of(40, 300, vocab), 20};
    drain(*sched.submit(r.prompt, params_of(r)));
    while (!probing->load() && !sched.stats().disk_ready) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const bool ready = sched.stats().disk_ready;
    sched.stop();
    runner.join();
    const size_t files = disk.files(".kv").size();
    require(!ready && files == 1, what + ": " + std::to_string(files) + " entry files left, against 1, the store " + (ready ? "made" : "not made") + " at the stop");
}

// A second signal ends a stop whose write is held, SIGINT after SIGTERM and the other way round, and the entry whole by then is the next server's.
// The server is a process of its own, forked before this one has threads, with the listener, handler and scheduler `server::serve` stops in this order.
void disk_stop_twice(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
#if defined(_WIN32)
    (void)make, (void)tok, (void)vocab;
    std::cout << "server-resume: a second signal at the stop not checked on Windows, where this test sends no console event\n";
#else
    for (const auto& [first, second] : {std::pair{SIGTERM, SIGINT}, std::pair{SIGINT, SIGTERM}}) {
        const std::string what = std::string("a stop with its write held, ") + (first == SIGTERM ? "SIGTERM then SIGINT" : "SIGINT then SIGTERM");
        DiskRoot disk("twice");
        server::DiskOptions options = disk.options(uint64_t(1) << 30);
        options.keep = true;
        int told[2];
        require(::pipe(told) == 0, what + ": no pipe");
        const pid_t child = ::fork();
        require(child >= 0, what + ": no process");
        if (child == 0) {
            ::close(told[0]);
            const auto tell = [fd = told[1]](char c) { if (::write(fd, &c, 1) != 1) ::_exit(3); };
            try {
                // The first file is written, the second held until the process ends.
                auto writes = std::make_shared<std::atomic<int>>(0);
                options.fault = [writes, tell](const char* step) {
                    if (std::string(step) != "write" || writes->fetch_add(1) == 0) return false;
                    tell('h');
                    std::this_thread::sleep_for(std::chrono::minutes(5));
                    return false;
                };
                auto model = make(2048, 16);
                http::Listener listener("127.0.0.1", 0);
                server::Scheduler sched(*model, tok, 1, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, options);
                std::thread runner([&] { sched.run(); });
                within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
                for (uint32_t k = 0; k < 2; ++k) {
                    const Req r{prompt_of(40 + k, 300, vocab), 20};
                    drain(*sched.submit(r.prompt, params_of(r)));
                }
                const server::detail::StopOnSignal stop_on_signal(listener);
                tell('r');
                while (listener.accept().open()) {}
                tell('c');
                sched.stop();
                runner.join();
            } catch (const std::exception& e) {
                std::fprintf(stderr, "server-resume: %s\n", e.what());
                ::_exit(4);
            }
            ::_exit(0);
        }
        ::close(told[1]);
        // The process tells in turn that it takes signals, that the first closed its listener and that its second file is held.
        std::string heard;
        // The child's flushes are not counted in this process, so the wait is the whole of kDiskWait from its start.
        const auto hear = [&](const std::string& all) {
            const auto until = std::chrono::steady_clock::now() + kDiskWait;
            while (std::any_of(all.begin(), all.end(), [&](char c) { return heard.find(c) == std::string::npos; })) {
                pollfd p{told[0], POLLIN, 0};
                char c = 0;
                if (std::chrono::steady_clock::now() >= until || (::poll(&p, 1, 1000) > 0 && ::read(told[0], &c, 1) != 1)) return false;
                if (c) heard += c;
            }
            return true;
        };
        const bool held = hear("r") && ::kill(child, first) == 0 && hear("ch") && ::kill(child, second) == 0;
        int status = 0;
        pid_t ended = 0;
        for (int i = 0; held && i < 100 && !(ended = ::waitpid(child, &status, WNOHANG)); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (!ended) {
            ::kill(child, SIGKILL);
            ::waitpid(child, &status, 0);
        }
        ::close(told[0]);
        require(held, what + ": the process told '" + heard + "', against r, c and h");
        require(ended == child, what + ": still running 10 s after the second signal");
        require(WIFSIGNALED(status) && WTERMSIG(status) == second, what + ": ended with wait status " + std::to_string(status) + ", not by the second signal");
        require(disk.files(".kv").size() == 1, what + ": " + std::to_string(disk.files(".kv").size()) + " entry files left, against the one whole by then");
        options.fault = nullptr;
        auto model = make(2048, 16);
        server::Scheduler next(*model, tok, 1, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, options);
        std::thread runner([&] { next.run(); });
        std::string failed;
        try {
            within_disk_wait([&] { return next.stats().disk_ready && next.stats().disk_entries == 1; }, what + ": the whole entry adopted by the next server");
        } catch (const std::exception& e) {
            failed = e.what();
        }
        next.stop();
        runner.join();
        require(failed.empty(), failed);
        require(disk.files(".tmp").empty(), what + ": a file half written left after the next server");
    }
#endif
}

// A stop while the disk tier still reads the model file's digest ends that read between its pieces, and under --disk-cache-keep the flush does not wait for a store not yet made, so the server stops at once.
void disk_stop_digest(const Make& make, const bpe::Tokenizer& tok) {
#if defined(_WIN32)
    (void)make;
    (void)tok;
    std::printf("server-resume: a stop during the model's digest is checked where a resized file has holes, not on Windows\n");
#else
    for (const bool keep : {false, true}) {
        const std::string what = keep ? "a stop during the model's digest under --disk-cache-keep" : "a stop during the model's digest";
        DiskRoot disk("digest-stop");
        // The model file grown to 64 GiB of holes after its header: at about 2 GB/s, the SHA extensions' rate on a fast runner, its digest reads for about 32 s, so a stop that waits for it cannot pass the 10 s bound.
        fs::resize_file(fs::u8path(disk.model), uint64_t(64) << 30);
        server::DiskOptions options = disk.options(uint64_t(1) << 30);
        options.keep = keep;
        auto model = make(2048, 16);
        server::Scheduler sched(*model, tok, 1, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        const bool ready = sched.stats().disk_ready;
        const auto start = std::chrono::steady_clock::now();
        sched.stop();
        runner.join();
        const double stop_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        require(!ready && stop_s < 10, what + " took " + std::to_string(stop_s) + " s, against 10, the tier " + (ready ? "made" : "not made"));
    }
#endif
}

// Disk writes write what changed (docs/design/DISK-TIER.md, Entries written as what changed): one conversation with replies read again on `make`'s model, under --disk-cache-keep, writes after each of 4 turns what it added, nothing twice.
// The bytes written are the bytes on disk and the stop writes nothing more, and a second server adopts the files, so a follow-up forks the whole conversation and an edit of its third message forks below it.
void disk_increment(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, const std::string& what) {
    DiskRoot disk("increment");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    options.idle = std::chrono::seconds(1);   // the idle writes start a second after a turn, to keep the case short
    const auto on_disk = [&] {
        uint64_t bytes = 0;
        disk.files(".kv", &bytes);
        return bytes;
    };
    std::vector<std::vector<uint32_t>> prompts;
    std::vector<uint32_t> prompt = prompt_of(49, 1200, vocab);
    size_t files_before = 0;
    {
        auto model = make(4096, 16);
        server::Scheduler sched(*model, tok, 3, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
            const size_t more[4] = {0, 50, 600, 40};
            for (size_t turn = 0; turn < 4; ++turn) {
                if (more[turn]) {
                    const std::vector<uint32_t> tail = prompt_of(50 + (uint32_t)turn, more[turn], vocab);
                    prompt.insert(prompt.end(), tail.begin(), tail.end());
                }
                prompts.push_back(prompt);
                const uint64_t before = sched.stats().disk_bytes_written;
                const auto h = sched.submit(prompt, params_of(Req{prompt, 20}));
                for (uint32_t id : ids_of(drain(*h))) prompt.push_back(id);
                prompt.push_back(1);
                prompt.push_back(2);
                sched.follow(h, prompt, true);
                within_a_minute([&] { return sched.stats().reprefills == turn + 1; }, what + ": reply " + std::to_string(turn + 1) + " read again");
                // The idle writes begin a second after the turn and end when nothing more is written for two.
                uint64_t seen = 0;
                auto still = std::chrono::steady_clock::now();
                within_disk_wait([&] {
                    const auto stats = sched.stats();
                    if (stats.disk_bytes_written != seen || stats.disk_in_flight) {
                        seen = stats.disk_bytes_written;
                        still = std::chrono::steady_clock::now();
                    }
                    return seen > before && std::chrono::steady_clock::now() - still > std::chrono::seconds(2);
                }, what + ": turn " + std::to_string(turn + 1) + " written while idle");
                require(seen == on_disk(), what + ": after turn " + std::to_string(turn + 1) + " " + std::to_string(seen) + " bytes were written and " + std::to_string(on_disk()) +
                                               " are on disk, so something was written twice or replaced");
                const size_t files = disk.files(".kv").size();
                require(model->keeps_state() || (turn != 1 && turn != 3) || files == files_before + 1,
                        what + ": a turn of a block wrote " + std::to_string(files - files_before) + " files, against the one segment it added");
                files_before = files;
            }
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        const uint64_t before_stop = on_disk();
        sched.stop();
        runner.join();
        require(on_disk() == before_stop, what + ": the stop wrote " + std::to_string(on_disk() - before_stop) + " bytes after the idle writes");
    }
    // The follow-up goes on from the whole conversation; the edit replaces the third message and what followed it.
    Req follow{prompt, 24}, edit{prompts[2], 24};
    const std::vector<uint32_t> tail = prompt_of(47, 30, vocab);
    follow.prompt.insert(follow.prompt.end(), tail.begin(), tail.end());
    edit.prompt.resize(prompts[1].size() + 22);
    edit.prompt.insert(edit.prompt.end(), tail.begin(), tail.end());
    Reply follow_got, edit_got;
    size_t follow_reused = 0, edit_reused = 0;
    {
        auto model = make(4096, 16);
        server::Scheduler sched(*model, tok, 3, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            within_disk_wait([&] { return sched.stats().disk_entries > 0; }, what + ": the files adopted");
            const auto e = sched.submit(edit.prompt, params_of(edit));
            edit_got = drain(*e);
            edit_reused = e->reused();
            const auto f = sched.submit(follow.prompt, params_of(follow));
            follow_got = drain(*f);
            follow_reused = f->reused();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    // On a model that keeps a state a request forks where a state was kept: the conversation's last, and the one where the third message starts.
    const bool state = make(4096, 16)->keeps_state();
    const size_t whole = prompt.size() / kBlock * kBlock, third = (prompts[1].size() + 22) / kBlock * kBlock;
    require(follow_reused == whole, what + ": the follow-up after the restart reused " + std::to_string(follow_reused) + " tokens, against " + std::to_string(whole));
    require(state ? edit_reused == third : edit_reused >= third, what + ": the edit of the third message reused " + std::to_string(edit_reused) + " tokens, against " + std::to_string(third));
    auto fresh = make(4096, 16);
    same(serve(*fresh, tok, 3, {{follow}})[0], follow_got, what + ", the follow-up");
    fresh = make(4096, 16);
    same(serve(*fresh, tok, 3, {{edit}})[0], edit_got, what + ", the edit");
}

// What a file of a kept directory is, read from its header as a start reads it: a segment's range or a state's position.
struct OnDisk {
    fs::path path;
    bool state = false;
    size_t first = 0, end = 0;
};
std::vector<OnDisk> described(const DiskRoot& disk) {
    std::vector<OnDisk> out;
    for (const fs::path& file : disk.files(".kv")) {
        std::ifstream in(file, std::ios::binary);
        std::string head(size_t(1) << 20, 0);
        in.read(head.data(), (std::streamsize)head.size());
        uint64_t blob = 0, chunks = 0;
        uint32_t runs = 0;
        std::memcpy(&blob, head.data() + 52, 8);
        std::memcpy(&runs, head.data() + 60, 4);
        std::memcpy(&chunks, head.data() + 64 + 8 * (size_t)runs, 8);
        const size_t from = 72 + 8 * (size_t)runs + 4 * (size_t)chunks;
        server::DiskIndex::File f;
        require(in.gcount() == (std::streamsize)head.size() && from + blob <= head.size() && server::DiskIndex::parse(head.substr(from, (size_t)blob), f), "a kept file's description did not read: " + file.u8string());
        out.push_back(OnDisk{file, f.state, f.first, f.end});
    }
    std::sort(out.begin(), out.end(), [](const OnDisk& a, const OnDisk& b) { return a.state != b.state ? !a.state : a.end < b.end; });
    return out;
}

// Files lost or damaged between two servers (docs/design/DISK-TIER.md, Crash safety, case by case), on `make`'s model: a three-turn conversation's directory is copied with one fault in it for each case.
// The start must keep exactly the files a whole path from an empty history still reaches, and the next turn must fork what they give with the reply of a fresh model, for a lost or damaged segment or state or a leftover temporary file.
void disk_faults(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, const std::string& what) {
    DiskRoot kept("faults");
    const auto options_of = [](const DiskRoot& d) {
        server::DiskOptions o = d.options(uint64_t(1) << 30);
        o.keep = true;
        o.idle = std::chrono::seconds(1);
        return o;
    };
    std::vector<uint32_t> prompt = prompt_of(41, 1200, vocab);
    {
        auto model = make(4096, 16);
        server::Scheduler sched(*model, tok, 3, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, options_of(kept));
        std::thread runner([&] { sched.run(); });
        try {
            within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
            const size_t more[3] = {0, 200, 500};
            for (size_t turn = 0; turn < 3; ++turn) {
                if (more[turn]) {
                    const std::vector<uint32_t> tail = prompt_of(42 + (uint32_t)turn, more[turn], vocab);
                    prompt.insert(prompt.end(), tail.begin(), tail.end());
                }
                const uint64_t before = sched.stats().disk_bytes_written;
                const auto h = sched.submit(prompt, params_of(Req{prompt, 20}));
                for (uint32_t id : ids_of(drain(*h))) prompt.push_back(id);
                prompt.push_back(1);
                prompt.push_back(2);
                sched.follow(h, prompt, true);
                within_a_minute([&] { return sched.stats().reprefills == turn + 1; }, what + ": reply " + std::to_string(turn + 1) + " read again");
                uint64_t seen = 0;
                auto still = std::chrono::steady_clock::now();
                within_disk_wait([&] {
                    const auto stats = sched.stats();
                    if (stats.disk_bytes_written != seen || stats.disk_in_flight) {
                        seen = stats.disk_bytes_written;
                        still = std::chrono::steady_clock::now();
                    }
                    return seen > before && std::chrono::steady_clock::now() - still > std::chrono::seconds(2);
                }, what + ": turn " + std::to_string(turn + 1) + " written while idle");
            }
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    const bool state = make(4096, 16)->keeps_state();
    const std::vector<OnDisk> whole = described(kept);
    size_t segments = 0;
    for (const OnDisk& f : whole) segments += !f.state;
    require(segments >= 3 && whole[0].first == 0 && whole[0].end == 1024 && (!state || whole.size() >= segments + 2),
            what + ": the conversation was kept as " + std::to_string(segments) + " segments and " + std::to_string(whole.size() - segments) + " states, too few for the faults");
    Req follow{prompt, 24};
    const std::vector<uint32_t> tail = prompt_of(40, 30, vocab);
    follow.prompt.insert(follow.prompt.end(), tail.begin(), tail.end());
    auto fresh = make(4096, 16);
    const Reply alone = serve(*fresh, tok, 3, {{follow}})[0];

    // What a start keeps of the files `left`, and what the next turn forks of them: the segments from 0 end to end, the states on them, and the highest of those or, without states, the segments' end.
    // A server that loses a segment while it runs (`running`) keeps the states above it until its next start: the history is computed again and its blocks written again under them.
    struct Usable {
        size_t files = 0, states = 0, reuse = 0;
    };
    const auto usable = [&](const std::vector<OnDisk>& left, bool running) {
        Usable u;
        size_t cover = 0;
        for (bool more = true; more;) {
            more = false;
            for (const OnDisk& f : left)
                if (!f.state && f.first == cover && f.end > cover) {
                    cover = f.end;
                    ++u.files;
                    more = true;
                }
        }
        for (const OnDisk& f : left)
            if (f.state && (running || f.end <= cover)) {
                ++u.files;
                ++u.states;
                u.reuse = std::max(u.reuse, f.end);
            }
        if (!state) u.reuse = cover;
        return u;
    };
    // One case: `fault` damages a copy of the kept directory; `late` says the start cannot see it, so every file is adopted and the read finds it.
    const auto run = [&](const std::string& name, const std::function<void(const std::vector<OnDisk>&, std::vector<OnDisk>&)>& fault, bool late = false) {
        const std::string at = what + ", " + name;
        DiskRoot disk("fault");
        fs::copy(kept.root, disk.root, fs::copy_options::recursive | fs::copy_options::overwrite_existing);
        const std::vector<OnDisk> files = described(disk);
        std::vector<OnDisk> left = files;
        fault(files, left);
        const Usable u = usable(left, late);
        auto model = make(4096, 16);
        server::Scheduler sched(*model, tok, 3, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, options_of(disk));
        std::thread runner([&] { sched.run(); });
        Reply got;
        size_t reused = 0;
        server::Scheduler::Stats after;
        try {
            within_disk_wait([&] { return sched.stats().disk_ready; }, at + ": the disk tier made");
            const auto f = sched.submit(follow.prompt, params_of(follow));
            got = drain(*f);
            reused = f->reused();
            after = sched.stats();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        require(disk.files(".tmp").empty(), at + ": a temporary file is left");
        require(after.disk_entries == u.files && after.disk_states == u.states, at + ": " + std::to_string(after.disk_entries) + " files are kept, " + std::to_string(after.disk_states) + " of them states, against the " + std::to_string(u.files) + " and " + std::to_string(u.states) + " a whole path reaches");
        require(late ? after.disk_errors == 1 : (after.disk_errors == 0 && reused == u.reuse),
                at + ": the next turn reused " + std::to_string(reused) + " tokens with " + std::to_string(after.disk_errors) + " errors, against " + std::to_string(u.reuse));
        same(alone, got, at);
    };
    const auto lose = [](std::vector<OnDisk>& left, const fs::path& file) {
        fs::remove(file);
        left.erase(std::remove_if(left.begin(), left.end(), [&](const OnDisk& f) { return f.path == file; }), left.end());
    };
    run("a segment lost from the middle of the path", [&](const std::vector<OnDisk>& files, std::vector<OnDisk>& left) { lose(left, files[1].path); });
    run("the first segment lost", [&](const std::vector<OnDisk>& files, std::vector<OnDisk>& left) { lose(left, files[0].path); });
    run("a temporary file a crash left", [&](const std::vector<OnDisk>& files, std::vector<OnDisk>&) { std::ofstream(files[0].path.parent_path() / "entry-9999.tmp", std::ios::binary) << "half a file"; });
    run("a byte flipped in the second segment", [&](const std::vector<OnDisk>& files, std::vector<OnDisk>& left) {
        std::fstream f(files[1].path, std::ios::binary | std::ios::in | std::ios::out);
        f.seekg((std::streamoff)(size_t(1) << 20) + 100);
        char c = 0;
        f.get(c);
        f.seekp((std::streamoff)(size_t(1) << 20) + 100);
        f.put((char)(c ^ 0x40));
        // The read finds it: the file goes, and the segments above it with it.
        left.erase(std::remove_if(left.begin(), left.end(), [&](const OnDisk& x) { return !x.state && x.first >= files[1].first; }), left.end());
    }, true);
    if (!state) return;
    run("the newest state lost", [&](const std::vector<OnDisk>& files, std::vector<OnDisk>& left) { lose(left, files.back().path); });
    run("every state lost", [&](const std::vector<OnDisk>& files, std::vector<OnDisk>& left) {
        for (const OnDisk& f : files)
            if (f.state) lose(left, f.path);
    });
}

// The cap never takes a file another stands on (docs/design/DISK-TIER.md, Room, the cap and the age limit): with room for two segments, a second turn's segment finds only files it would stand on, so is not written and nothing is deleted.
// The two files stay through four seconds, the idle writes and the stop, and a second scheduler forks their 1152 tokens for the next turn with the reply of a fresh model.
void disk_cap_base(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "the cap and a conversation's base";
    DiskRoot disk("capbase");
    server::DiskOptions options = disk.options(5 << 20);
    options.keep = true;
    options.idle = std::chrono::seconds(1);
    std::vector<uint32_t> prompt = prompt_of(45, 1200, vocab);
    {
        auto model = make(4096, 16);
        server::Scheduler sched(*model, tok, 3, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
            for (size_t turn = 0; turn < 2; ++turn) {
                if (turn) {
                    const std::vector<uint32_t> tail = prompt_of(46, 200, vocab);
                    prompt.insert(prompt.end(), tail.begin(), tail.end());
                }
                const auto h = sched.submit(prompt, params_of(Req{prompt, 20}));
                for (uint32_t id : ids_of(drain(*h))) prompt.push_back(id);
                prompt.push_back(1);
                prompt.push_back(2);
                sched.follow(h, prompt, true);
                within_a_minute([&] { return sched.stats().reprefills == turn + 1; }, what + ": reply " + std::to_string(turn + 1) + " read again");
                if (!turn) within_disk_wait([&] { return sched.stats().disk_entries == 2 && !sched.stats().disk_in_flight; }, what + ": the first turn's two segments written while idle");
                else std::this_thread::sleep_for(std::chrono::seconds(4));
                const auto stats = sched.stats();
                require(stats.disk_entries == 2 && stats.disk_capped == 0 && stats.disk_errors == 0 && stats.disk_writing,
                        what + ": after turn " + std::to_string(turn + 1) + " " + std::to_string(stats.disk_entries) + " files are on disk and " + std::to_string(stats.disk_capped) + " were deleted for the cap, against the first turn's two and none");
            }
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    const std::vector<OnDisk> files = described(disk);
    require(files.size() == 2 && files[0].first == 0 && files[0].end == 1024 && files[1].first == 1024 && files[1].end == 1152, what + ": the stop did not leave the first turn's two segments");
    Req follow{prompt, 24};
    const std::vector<uint32_t> tail = prompt_of(40, 30, vocab);
    follow.prompt.insert(follow.prompt.end(), tail.begin(), tail.end());
    options.bytes = uint64_t(1) << 30;
    Reply got;
    size_t reused = 0;
    {
        auto model = make(4096, 16);
        server::Scheduler sched(*model, tok, 3, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the second disk tier made");
            const auto f = sched.submit(follow.prompt, params_of(follow));
            got = drain(*f);
            reused = f->reused();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(reused == 1152, what + ": the next turn after the restart reused " + std::to_string(reused) + " tokens, against the 1152 on disk");
    auto fresh = make(4096, 16);
    same(serve(*fresh, tok, 3, {{follow}})[0], got, what);
}

void disk_kept(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, size_t restart_host = 4 * ((size_t)64 << 20), size_t first_host = 4 * ((size_t)64 << 20)) {
    const bool through = restart_host < ((size_t)64 << 20), beyond = first_host < ((size_t)64 << 20);
    const std::string what = beyond ? "entries written from a host tier smaller than an entry" : through ? "entries kept across a restart into a host tier smaller than an entry" : "entries kept across a restart";
    DiskRoot disk("kept");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    // Beyond the host tier each conversation is written as its turn ends, but one the donor count gives up for the next before its write is whole is not waited for (it did not come back), so at least the last is kept.
    const size_t kept = beyond ? 1 : 3;
    std::vector<Req> turns;
    std::vector<Reply> replies;
    for (uint32_t k = 0; k < 3; ++k) turns.push_back(Req{prompt_of(10 + k, 300, vocab), 20});
    server::Scheduler::Stats first;
    {
        auto model = make(2048, 16);
        server::Scheduler sched(*model, tok, 1, 64, 0, false, first_host, nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            for (const Req& r : turns) replies.push_back(drain(*sched.submit(r.prompt, params_of(r))));
            // Beyond the host tier a conversation may be written as more than one segment, each a file.
            within_disk_wait([&] { const auto st = sched.stats(); return (beyond ? st.disk_entries >= kept : st.disk_entries == kept) && !st.disk_in_flight; }, what + ": the idle server's entries written");
            first = sched.stats();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require((beyond ? first.disk_entries >= kept : first.disk_entries == kept) && (!beyond || first.host_bytes <= first_host),
            what + ": " + std::to_string(first.disk_entries) + " entries on disk before the stop, " + std::to_string(first.host_bytes) + " bytes in host memory");
    const std::vector<fs::path> servers = disk.servers();
    const size_t left = disk.files(".kv").size();
    require(servers.size() == 1 && fs::exists(servers[0] / "kept") && (beyond ? left >= kept : left == kept),
            what + ": " + std::to_string(servers.size()) + " directories and " + std::to_string(left) + " entry files left, against 1 and " + std::to_string(kept));
    if (beyond) return;
    std::vector<Req> follows;
    for (const size_t k : {(size_t)0, (size_t)2}) {
        Req f{turns[k].prompt, 32};
        for (uint32_t id : ids_of(replies[k])) f.prompt.push_back(id);
        const std::vector<uint32_t> more = prompt_of(50, 30, vocab);
        f.prompt.insert(f.prompt.end(), more.begin(), more.end());
        follows.push_back(f);
    }
    std::vector<Reply> got;
    std::vector<size_t> reused;
    server::Scheduler::Stats second;
    size_t slabs = 0;
    {
        auto model = make(2048, 16);
        server::Scheduler sched(*model, tok, 1, 64, 0, false, restart_host, nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            within_disk_wait([&] { return sched.stats().disk_entries == 3; }, what + ": three entries adopted");
            for (const Req& f : follows) {
                const auto h = sched.submit(f.prompt, params_of(f));
                got.push_back(drain(*h));
                reused.push_back(h->reused());
            }
            // The job that reads the first follow-up's history back, once room is spare, has run.
            within_disk_wait([&] { return !sched.stats().jobs && !sched.stats().disk_in_flight; }, what + ": no job left");
            second = sched.stats();
            ledger(second, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        slabs = model->host_allocated();
    }
    // Beyond the tier each history streams to the devices, the first follow-up's leaves them for the second's room with no copy, and a job reads it back once room is spare.
    // Its donor takes the one slot, and the second's job may read that one back in turn before the count is taken, a job asking the disk as a request does (gap 5 in docs/CACHE-PLAN.md).
    const size_t reads = through ? 3 : 2;
    require((second.disk_hits == reads || (through && second.disk_hits == reads + 1)) && reused == std::vector<size_t>{2 * kBlock, 2 * kBlock},
            what + ": " + std::to_string(second.disk_hits) + " entries read back, the follow-ups reusing " + std::to_string(reused[0]) + " and " + std::to_string(reused[1]) + " tokens, against " +
                (through ? "3 or 4" : "2") + ", 256 and 256");
    for (size_t i = 0; i < follows.size(); ++i) {
        auto fresh = make(2048, 16);
        same(serve(*fresh, tok, 1, {{follows[i]}})[0], got[i], what + ", follow-up " + std::to_string(i));
    }
    if (through) {
        // Neither the copies nor the host memory they were read through outlive their requests.
        require(second.host_donors == 0 && slabs == 0, what + ": " + std::to_string(second.host_donors) + " copies and " + std::to_string(slabs) + " bytes of slabs left in host memory");
        return;
    }
    // The second scheduler left its entries kept too; one made two days old is past the age limit and not adopted.
    std::vector<fs::path> files = disk.files(".kv");
    require(!files.empty(), what + ": the second scheduler kept nothing");
    fs::last_write_time(files[0], fs::file_time_type::clock::now() - std::chrono::hours(48));
    {
        auto model = make(2048, 16);
        server::Scheduler sched(*model, tok, 1, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        size_t adopted = 0;
        try {
            within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the third disk tier made");
            within_disk_wait([&] { return sched.stats().disk_entries + 1 == files.size(); }, what + ": all but the old entry adopted");
            adopted = sched.stats().disk_entries;
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        require(adopted + 1 == files.size(), what + ": " + std::to_string(adopted) + " of " + std::to_string(files.size()) + " entries adopted, the old one among them");
    }
}

// The age limit on a running server (docs/design/DISK-TIER.md, Age): with entries unused for five seconds deleted, the files six turns leave on disk are deleted, and a copy in host memory unused for longer is not written again.
// The deletion is awaited as the cache's own move, since on a disk that flushes slowly a file is past the limit by the time its write ends.
void disk_age(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "the age limit";
    DiskRoot disk("age");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.max_age = 5;
    auto model = make(2048, 16);
    size_t before = 0, after = 0;
    server::Scheduler::Stats stats;
    {
        server::Scheduler sched(*model, tok, 1, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        const auto count = [&](server::Move k) { return sched.stats().moves[(size_t)k]; };
        try {
            within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
            for (uint32_t k = 0; k < 6; ++k) {
                const Req r{prompt_of(30 + k, 300, vocab), 20};
                drain(*sched.submit(r.prompt, params_of(r)));
            }
            // Past the limit of every copy and one sweep, a second apart here.
            const auto past = std::chrono::steady_clock::now() + std::chrono::seconds(options.max_age + 2);
            within_disk_wait([&] { return std::chrono::steady_clock::now() >= past && count(server::Move::disk_removed) >= 1 && !sched.stats().disk_in_flight; }, what + ": a file deleted and no write in flight");
            before = count(server::Move::write_started);
            // Four sweeps, each of which would delete such a copy's file and find it unwritten.
            std::this_thread::sleep_for(std::chrono::seconds(4));
            after = count(server::Move::write_started);
            if (after == before) within_disk_wait([&] { return disk.files(".kv").empty(); }, what + ": the entries deleted");
            stats = sched.stats();
            ledger(stats, *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(after == before, what + ": " + std::to_string(after - before) + " writes started in four seconds for copies past the limit, " + std::to_string(before) + " before them");
    require(stats.disk_writing && stats.disk_bytes_written > 0, what + ": nothing was written before the limit");
    std::cout << "server-resume: " << what << ": " << before << " files written, " << stats.moves[(size_t)server::Move::disk_removed] << " deleted, none written again" << std::endl;
}

// What the age limit leaves in memory is worth nothing (docs/design/DISK-TIER.md, Age), each finding a line of its own, so one run shows every fault.
// What each part looks at must itself come within the limit, so a run too slow for one limit shows nothing and is done again under a longer one.
void disk_age_memory(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    using Clock = std::chrono::steady_clock;
    const std::string what = "memory past the age limit";
    std::string found;
    const auto finding = [&](bool good, const std::string& text) {
        if (!good) found += "\n  " + text;
    };
    const auto turn = [&](uint32_t seed) { return Req{prompt_of(seed, 300, vocab), 20}; };
    // Turns `seeds` on a server under a limit of `limit` seconds, their copies left to pass it and their files to go, then `then` on the same server; false where the run was too slow for the limit.
    const auto aged = [&](const char* name, size_t context, size_t seats, size_t cap, bool keep, uint64_t limit, uint32_t seeds, const auto& then) {
        bool judged = false;
        DiskRoot disk(name);
        server::DiskOptions options = disk.options(uint64_t(1) << 30);
        options.max_age = limit;
        options.keep = keep;
        options.idle = std::chrono::milliseconds(100);
        // Neither a save nor a read is given up because this model computes the rows sooner.
        options.recompute_row_ms = 1000;
        options.read_wait = std::chrono::minutes(2);
        auto model = make(context, 16);
        server::Scheduler sched(*model, tok, seats, 64, 0, false, cap, nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
            for (uint32_t k = 0; k < seeds; ++k) {
                const Req r = turn(30 + k);
                drain(*sched.submit(r.prompt, params_of(r)));
            }
            std::this_thread::sleep_until(Clock::now() + std::chrono::seconds(limit + 2));
            // Past the limit no write starts, so this comes even where no write ended whole, which shows nothing under this limit; a file still there would pass for a fresh one below.
            within_disk_wait([&] { const auto st = sched.stats(); return !st.disk_in_flight && !st.disk_entries; }, what + ": no write in flight and no file left");
            judged = sched.stats().moves[(size_t)server::Move::disk_removed] >= 1 && then(sched, limit);
            ledger(sched.stats(), *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        if (keep) finding(disk.files(".kv").empty(), "a stop kept " + std::to_string(disk.files(".kv").size()) + " files of a history past the limit for the next server");
        return judged;
    };
    // One part under each limit in turn until a run came within it, which one must.
    const auto part = [&](const char* name, size_t context, size_t seats, size_t cap, bool keep, uint32_t seeds, const auto& then) {
        for (const uint64_t limit : {6, 30, 120})
            if (aged(name, context, seats, cap, keep, limit, seeds, then)) return;
        require(false, what + ", " + name + ": no run came within its limit, the longest two minutes" + found);
    };
    const auto writes = [](const server::Scheduler::Stats& s) { return s.moves[(size_t)server::Move::write_started]; };
    // The first of `turns` fresh turns asked again, whether it was served from the tier it was left in; false where that took longer than the limit.
    // `each` runs after every turn with `late`, whether the limit is reached: what it waits for may be gone with the limit, so its wait ends there too.
    const auto fresh = [&](server::Scheduler& sched, uint32_t turns, uint64_t limit, const auto& each, const auto& last) {
        const auto late = [end = Clock::now() + std::chrono::seconds(limit - 1)] { return Clock::now() >= end; };
        Req again;
        for (uint32_t k = 0; k < turns; ++k) {
            const Req r = turn(60 + k);
            const Reply reply = drain(*sched.submit(r.prompt, params_of(r)));
            each(k, late);
            if (late()) return false;
            if (k) continue;
            again.prompt = r.prompt;
            for (uint32_t id : ids_of(reply)) again.prompt.push_back(id);
        }
        const std::vector<uint32_t> more = prompt_of(50, 30, vocab);
        again.prompt.insert(again.prompt.end(), more.begin(), more.end());
        again.cap = 20;
        const auto before = sched.stats();
        const auto h = sched.submit(again.prompt, params_of(again));
        drain(*h);
        if (late()) return false;
        last(before, sched.stats(), h->reused());
        return true;
    };
    // A host tier full of such copies: three fresh ones take their room, none of them has to be written for it, and the first is promoted from host memory.
    part("age-host", 2048, 1, 4 * ((size_t)64 << 20), false, 6, [&](server::Scheduler& sched, uint64_t limit) {
        const size_t written = writes(sched.stats());
        return fresh(sched, 4, limit, [](uint32_t, const auto&) {}, [&](const server::Scheduler::Stats& before, const server::Scheduler::Stats& after, size_t reused) {
            finding(writes(before) == written, "host memory: " + std::to_string(writes(before) - written) + " writes started for three fresh copies beside copies past the limit");
            finding(after.host_hits == before.host_hits + 1 && after.disk_hits == before.disk_hits && reused >= 256,
                    "host memory: a fresh copy came back with " + std::to_string(reused) + " tokens reused, " + std::to_string(after.host_hits - before.host_hits) + " promotions and " +
                        std::to_string(after.disk_hits - before.disk_hits) + " reads from disk");
        });
    });
    // Donors no host tier can keep: a request takes the room of one past the limit without a wait for its write, and such a donor goes before a fresh one whose files are whole.
    part("age-donor", 1024, 4, (size_t)1 << 16, false, 2, [&](server::Scheduler& sched, uint64_t limit) {
        const size_t waits = sched.stats().room_waits;
        size_t waited = 0;
        const auto each = [&](uint32_t k, const auto& late) {
            if (!k) waited = sched.stats().room_waits - waits;
            within_disk_wait([&] { return late() || (sched.stats().disk_entries > k && !sched.stats().disk_in_flight); }, what + ": a fresh donor written");
        };
        return fresh(sched, 2, limit, each, [&](const server::Scheduler::Stats& before, const server::Scheduler::Stats& after, size_t reused) {
            finding(!waited, "devices: a request waited for the write of a donor past the limit");
            finding(after.disk_hits == before.disk_hits && reused >= 256, "devices: a fresh donor came back with " + std::to_string(reused) + " tokens reused and " +
                                                                            std::to_string(after.disk_hits - before.disk_hits) + " reads from disk");
        });
    });
    // A donor an idle server under keep wrote: its file goes with the limit and is not written again within another one, nor at the stop.
    part("age-keep", 2048, 1, 4 * ((size_t)64 << 20), true, 1, [&](server::Scheduler& sched, uint64_t limit) {
        const size_t written = writes(sched.stats());
        std::this_thread::sleep_for(std::chrono::seconds(limit + 2));
        finding(writes(sched.stats()) == written, "devices: " + std::to_string(writes(sched.stats()) - written) + " writes started in " + std::to_string(limit + 2) + " idle seconds for a donor past the limit");
        return true;
    });
    require(found.empty(), what + ":" + found);
    std::cout << "server-resume: " << what << ": fresh copies and donors stay, nothing past the limit is written or waited for" << std::endl;
}

// A copy in host memory takes the last use of the donor that leaves a device beside it, not the time it leaves (issue 2820): both past the age limit, no write starts for the copy.
// Two seats and a host tier of one copy: the first turn's goes there, its promotion for a turn sharing 256 of its tokens leaves a donor beside it, and two turns after the limit put that donor and its fork out.
void disk_age_copy(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a host copy past the age limit whose donor leaves";
    DiskRoot disk("age-copy");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.max_age = 6;
    auto model = make(2048, 16);
    size_t before = 0, after = 0;
    server::Scheduler::Stats stats;
    {
        server::Scheduler sched(*model, tok, 2, 64, 0, false, (size_t)64 << 20, nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        const auto turn = [&](const std::vector<uint32_t>& prompt) {
            const Req r{prompt, 20};
            drain(*sched.submit(r.prompt, params_of(r)));
        };
        const auto writes = [&] { return sched.stats().moves[(size_t)server::Move::write_started]; };
        try {
            within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
            for (uint32_t k = 0; k < 3; ++k) turn(prompt_of(40 + k, 300, vocab));
            std::vector<uint32_t> other = prompt_of(40, 300, vocab);
            const std::vector<uint32_t> tail = prompt_of(45, 50, vocab);
            other.resize(256);
            other.insert(other.end(), tail.begin(), tail.end());
            turn(other);
            stats = sched.stats();
            require(stats.host_hits == 1 && stats.disk_hits == 0, what + ": " + std::to_string(stats.host_hits) + " promotions and " + std::to_string(stats.disk_hits) + " reads from disk for the turn that shares the first one's start");
            std::this_thread::sleep_for(std::chrono::seconds(options.max_age + 2));
            within_disk_wait([&] { return !sched.stats().disk_in_flight && disk.files(".kv").empty(); }, what + ": the files deleted and no write in flight");
            before = writes();
            // The donors these two leave on the devices are fresh and stay there, so nothing is due for the disk.
            for (uint32_t k = 0; k < 2; ++k) turn(prompt_of(50 + k, 300, vocab));
            std::this_thread::sleep_for(std::chrono::seconds(2));
            after = writes();
            ledger(sched.stats(), *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(after == before, what + ": " + std::to_string(after - before) + " writes started for histories past the limit");
    std::cout << "server-resume: " << what << ": it keeps its last use and is not written again" << std::endl;
}

// The file on disk keeps the donor's last use too when the donor leaves the devices (issue 2820), where the leaving makes the host copy and where the copy is there already; each finding is a line of its own.
// One seat, a host tier of one copy and idle writes: a history is on disk before it leaves, so its copy is made with the file whole, and a turn that forks the copy leaves a donor that leaves beside it.
void disk_age_files(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    using Time = fs::file_time_type;
    const std::string what = "the file of a history whose donor leaves";
    DiskRoot disk("age-files");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    options.idle = std::chrono::milliseconds(100);
    auto model = make(2048, 16);
    std::string found;
    {
        server::Scheduler sched(*model, tok, 1, 64, 0, false, (size_t)64 << 20, nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        const auto turn = [&](const std::vector<uint32_t>& prompt) {
            const Req r{prompt, 20};
            const auto parked = [&] { return sched.stats().moves[(size_t)server::Move::parked]; };
            const size_t before = parked();
            drain(*sched.submit(r.prompt, params_of(r)));
            // The turn's own donor takes the seat, and the one before it leaves, under one hold of the lock.
            within_disk_wait([&] { return parked() > before; }, what + ": a turn's donor kept");
        };
        const auto copies = [&] { return sched.stats().moves[(size_t)server::Move::to_host]; };
        // A time later than every use so far and earlier than every one to come.
        const auto between = [] {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            const Time t = Time::clock::now();
            std::this_thread::sleep_for(std::chrono::seconds(1));
            return t;
        };
        try {
            within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
            const std::vector<uint32_t> first = prompt_of(40, 300, vocab);
            turn(first);
            within_disk_wait([&] { return disk.files(".kv").size() == 1 && !sched.stats().disk_in_flight; }, what + ": the idle write of the first turn");
            const fs::path file = disk.files(".kv")[0];
            require(copies() == 0, what + ": a host copy before the donor left");
            const Time made = between();
            turn(prompt_of(41, 300, vocab));
            require(copies() == 1, what + ": " + std::to_string(copies()) + " host copies made as the donor left, against 1");
            if (fs::last_write_time(file) > made) found += "\n  the copy made as the donor left renewed the file";

            std::vector<uint32_t> fork(first.begin(), first.begin() + 256);
            const std::vector<uint32_t> tail = prompt_of(42, 50, vocab);
            fork.insert(fork.end(), tail.begin(), tail.end());
            turn(fork);
            const server::Scheduler::Stats stats = sched.stats();
            require(stats.host_hits == 1 && stats.disk_hits == 0, what + ": " + std::to_string(stats.host_hits) + " promotions and " + std::to_string(stats.disk_hits) + " reads from disk for the turn that forks the copy");
            const Time there = between();
            turn(prompt_of(43, 300, vocab));
            require(copies() == 1, what + ": " + std::to_string(copies()) + " host copies made, against the first alone");
            const Time last = fs::last_write_time(file);
            if (last > there) found += "\n  the donor that left beside its copy renewed the file";
            if (last < made) found += "\n  the file did not take the use of the turn that forked its history";
            ledger(sched.stats(), *model, what);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(found.empty(), what + ":" + found);
    std::cout << "server-resume: " << what << ": it keeps the donor's last use, with the copy made then and with the copy there" << std::endl;
}

// The age limit at a restart follows a conversation, not a file (docs/design/DISK-TIER.md, Age): a first turn's files made two days old below a second turn's left fresh.
// A second scheduler under a limit of a day adopts them all, and the third turn forks the whole of the second.
void disk_age_restart(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "the age limit at a restart below a file used since";
    DiskRoot disk("age-restart");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    const auto follow = [&](const Req& before, const Reply& reply, uint32_t seed) {
        Req f{before.prompt, 20};
        for (uint32_t id : ids_of(reply)) f.prompt.push_back(id);
        const std::vector<uint32_t> more = prompt_of(seed, 200, vocab);
        f.prompt.insert(f.prompt.end(), more.begin(), more.end());
        return f;
    };
    std::vector<Req> turns = {{prompt_of(21, 300, vocab), 20}};
    std::vector<fs::path> first;
    size_t kept = 0;
    {
        auto model = make(2048, 16);
        server::Scheduler sched(*model, tok, 1, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            Reply reply = drain(*sched.submit(turns[0].prompt, params_of(turns[0])));
            within_disk_wait([&] { return sched.stats().disk_entries > 0 && !sched.stats().disk_in_flight; }, what + ": the first turn's files written");
            first = disk.files(".kv");
            turns.push_back(follow(turns[0], reply, 22));
            reply = drain(*sched.submit(turns[1].prompt, params_of(turns[1])));
            within_disk_wait([&] { return disk.files(".kv").size() > first.size() && !sched.stats().disk_in_flight; }, what + ": the second turn's files written");
            turns.push_back(follow(turns[1], reply, 23));
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    kept = disk.files(".kv").size();
    require(!first.empty() && kept > first.size(), what + ": " + std::to_string(first.size()) + " files after the first turn and " + std::to_string(kept) + " kept, against some and more");
    // The first turn's files by their names, which the stop keeps, made two days old; the second turn's stay as written.
    size_t aged = 0;
    for (const fs::path& f : disk.files(".kv"))
        if (std::any_of(first.begin(), first.end(), [&](const fs::path& g) { return g.filename() == f.filename(); })) {
            fs::last_write_time(f, fs::file_time_type::clock::now() - std::chrono::hours(48));
            ++aged;
        }
    require(aged == first.size(), what + ": " + std::to_string(aged) + " of the first turn's " + std::to_string(first.size()) + " files found after the stop");
    options.max_age = 24 * 3600;
    const size_t whole = (turns[1].prompt.size() + 20) / kBlock * kBlock;
    size_t reused = 0, adopted = 0;
    Reply got;
    {
        auto model = make(2048, 16);
        server::Scheduler sched(*model, tok, 1, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
            // The entries are entered in the round after the tier is made; ten seconds for them, and what is there then is what was adopted.
            for (const WaitEnd end(std::chrono::seconds(10)); sched.stats().disk_entries < kept && !end.passed();) std::this_thread::sleep_for(std::chrono::milliseconds(20));
            adopted = sched.stats().disk_entries;
            const auto h = sched.submit(turns[2].prompt, params_of(turns[2]));
            got = drain(*h);
            reused = h->reused();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(adopted == kept && reused == whole, what + ": " + std::to_string(adopted) + " of " + std::to_string(kept) + " files adopted and the third turn reused " + std::to_string(reused) +
                                                    " tokens, against all of them and the " + std::to_string(whole) + " of the second turn");
    auto fresh = make(2048, 16);
    same(serve(*fresh, tok, 1, {{turns[2]}})[0], got, what + ", the third turn");
    std::cout << "server-resume: " << what << ": " << adopted << " files adopted, " << aged << " of them two days old, and the third turn reused " << reused << " tokens\n";
}

// An idle server's writes start although the idle moment has passed by the time the loop waits (docs/design/DISK-TIER.md, Keeping entries across a restart): with an idle time of nothing the moment is past as it is set.
// The turn's entry must be written with nothing else to wake the loop, and the loop must not spin once it is.
void disk_idle_past(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "an idle write whose moment has passed";
    DiskRoot disk("idle-past");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    options.max_age = 0;
    options.idle = std::chrono::milliseconds(0);
    auto model = make(2048, 16);
    server::Scheduler sched(*model, tok, 1, 64, 0, true, 4 * ((size_t)64 << 20), nullptr, 0, false, options);
    std::thread runner([&] { sched.run(); });
    uint64_t before = 0, after = 0;
    try {
        // The tier is made first, so its own wake is behind the turn and not after it.
        within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
        const Req turn{prompt_of(21, 300, vocab), 20};
        drain(*sched.submit(turn.prompt, params_of(turn)));
        within_disk_wait([&] { return sched.stats().disk_entries > 0 && !sched.stats().disk_in_flight; }, what + ": the turn's entry written by the idle server");
        // A loop that spins on the past moment runs hundreds of thousands of rounds in a fifth of a second, and a write's end reported late is one honest round, so fewer than a hundred pass.
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        before = sched.stats().timing.rounds;
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        after = sched.stats().timing.rounds;
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    require(after - before < 100, what + ": the idle loop ran " + std::to_string(after - before) + " rounds in a fifth of a second with nothing to do, against fewer than a hundred");
    std::cout << "server-resume: " << what << ": the entry written with nothing to wake the loop, which then ran " << after - before << " rounds in a fifth of a second\n";
}

// What an entry file holds, as its description says.
server::DiskIndex::File described(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    std::vector<char> head(size_t(1) << 20);
    in.read(head.data(), (std::streamsize)head.size());
    uint32_t runs;
    uint64_t blob, chunks;
    std::memcpy(&blob, head.data() + 52, 8);
    std::memcpy(&runs, head.data() + 60, 4);
    std::memcpy(&chunks, head.data() + 64 + 8 * (size_t)runs, 8);
    server::DiskIndex::File f;
    server::DiskIndex::parse(std::string(head.data() + 72 + 8 * (size_t)runs + 4 * (size_t)chunks, (size_t)blob), f);
    return f;
}

enum class Plant { none, first, last, state, cancel, fault, copy };
// A CPU backend that fails one pass of two sequences or more once `armed`.
struct FailsShared : backend::CpuBackend {
    std::shared_ptr<std::atomic<bool>> armed;
    void attention(backend::CSlice q, size_t layer, const backend::KVView* views, size_t n_views, backend::Slice out, int n_head, int n_head_kv, int head_dim,
                   const backend::AttentionTerms* terms = nullptr) override {
        if (n_views > 1 && armed->exchange(false)) throw std::runtime_error("injected failure over restored rows");
        CpuBackend::attention(q, layer, views, n_views, out, n_head, n_head_kv, head_dim, terms);
    }
};
// A history proved from another build's files makes its room in host memory of what loses nothing alone, so a one-turn chat's only copy stays where the tier has no room for both (issue 4347).
// That copy fills the copies' room of under two slabs; with `state` a chat's state past a states' room of two, whose loss costs rows, and another chat's only copy hold two of under three, and neither is enough for a write ahead.
void proof_leaves_the_only_copy(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, bool state = false) {
    const std::string what = state ? "a history proved from disk beside a chat's state past the states' room" : "a history proved from disk beside a chat's only copy";
    const size_t past = 16 * kBlock;
    std::atomic<size_t> states_lost{0};
    const size_t slab = (size_t)64 << 20;
    DiskRoot disk("proof-room");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    options.idle = std::chrono::seconds(1);
    options.build = server::build_facts();
    options.build->numerics = std::string(64, 'a');
    Req next{prompt_of(31, 600, vocab), 20};
    const auto run = [&](size_t host, const std::function<void(server::Scheduler&)>& body) {
        auto model = make(state ? 8192 : 2048, 16);
        server::Scheduler sched(*model, tok, 1, 64, 0, false, host, nullptr, 0, false, options);
        sched.on_move = [&](const server::Scheduler::Moved& m) { states_lost += m.kind == server::Move::boundary_lost && m.tokens == past; };
        // The proved request's reply is held back, so the counters are read before its own donor takes a place.
        sched.on_retire = [](const server::Scheduler::Retired&) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); };
        std::thread runner([&] { sched.run(); });
        try {
            body(sched);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    };
    run(4 * slab, [&](server::Scheduler& sched) {
        // A model that keeps a state proves a path only from a state below its end, so the first build keeps two turns of it.
        for (uint32_t t = 0; t < (state ? 2u : 1u); ++t) {
            const size_t before = disk.files(".kv").size();
            const Reply reply = drain(*sched.submit(next.prompt, params_of(next)));
            within_disk_wait([&] { return disk.files(".kv").size() > before && !sched.stats().disk_in_flight; }, what + ": the first build's files written");
            for (uint32_t id : ids_of(reply)) next.prompt.push_back(id);
            const std::vector<uint32_t> added = prompt_of(32 + t, 200, vocab);
            next.prompt.insert(next.prompt.end(), added.begin(), added.end());
        }
    });
    next.cap = 200;
    const size_t files = disk.files(".kv").size();
    options.build->numerics = std::string(64, 'b');
    options.adopt_proved = true;
    options.idle = std::chrono::minutes(10);
    options.read_wait = std::chrono::minutes(10);
    run(slab * (state ? 39 : 15) / 8, [&](server::Scheduler& sched) {
        within_disk_wait([&] { return sched.stats().disk_unproved == files; }, what + ": the other build's files adopted unproved");
        if (state) {
            // The messages starting at blocks 6 and 12 fill the states' room; the one at 16 costs less than either.
            // Another chat's only copy then takes the place of the copies of the first one's earlier turns.
            std::vector<uint32_t> chat;
            uint32_t seed = 40;
            for (const size_t block : {6, 12, 16}) {
                for (const size_t n : {block * kBlock + 40, block * kBlock + 200}) {
                    const std::vector<uint32_t> text = prompt_of(seed++, n - chat.size(), vocab);
                    chat.insert(chat.end(), text.begin(), text.end());
                }
                drain(*sched.submit(chat, params_of(Req{chat, 8}), chat.size(), block * kBlock + 40));
            }
            const Req other{prompt_of(seed, 700, vocab), 8};
            drain(*sched.submit(other.prompt, params_of(other)));
            within_disk_wait([&] {
                const server::Scheduler::Stats s = sched.stats();
                return s.host_bytes == 4 * slab && !s.disk_in_flight;
            }, what + ": set-up: three states and the other chat's copy held");
        }
        for (uint32_t k = 0; !state && k < 2; ++k) {
            const Req chat{prompt_of(40 + k, 300, vocab), 4};
            drain(*sched.submit(chat.prompt, params_of(chat)));
        }
        const server::Scheduler::Stats before = sched.stats();
        const auto moves = [&](server::Move m) { return (size_t)before.moves[(size_t)m]; };
        const size_t held = state ? 4 : 1, kept = moves(server::Move::boundary_kept);
        // The chat's earlier copies went unwritten, their rows held by its last history, so of the chat only states count.
        const size_t gone = state ? moves(server::Move::boundary_lost) + moves(server::Move::boundary_dropped) : before.lost_before_written;
        require(before.host_bytes == held * slab && !gone && kept == (state ? 3u : 0u) && !before.disk_in_flight,
                what + ": set-up: the tier held " + std::to_string(before.host_bytes >> 20) + " MiB with " + std::to_string(kept) + " message starts kept and " + std::to_string(gone) + " entries lost before the proof, against " +
                    std::to_string(held * 64) + ", " + (state ? "3" : "0") + " and 0");
        const auto h = sched.submit(next.prompt, params_of(next));
        within_disk_wait([&] { return sched.stats().disk_proved > 0; }, what + ": set-up: the files proved");
        const size_t said = sched.stats().published_tokens;
        within_a_minute([&] { return sched.stats().published_tokens > said + 4; }, what + ": set-up: the reply under way after the proof");
        const server::Scheduler::Stats after = sched.stats();
        require(after.active == 1, what + ": set-up: the proved request ended before the counters were read");
        require(!states_lost, what + ": the proof's room took the state at " + std::to_string(past) + " tokens, which costs its chat rows");
        require(after.lost_before_written == before.lost_before_written, what + ": the proof's room took " + std::to_string(after.lost_before_written - before.lost_before_written) + " unwritten copies out of host memory, against 0");
        h->cancel();
        collect(*h);
    });
}

// Another build's entries, adopted and proved (docs/design/DISK-TIER.md, Adopting another build's entries): `turns` turns kept under one build's fingerprint, the next served by a scheduler of another that is asked to adopt them.
// The request proves its path and reuses it below the fork; a planted byte fails the proof and that build's files go, and a pass (`fault`) or a restore's copy (`copy`) that `fail` has fail ends the proof alone.
void disk_adopt_proved(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, size_t turns, Plant plant, const std::string& what, size_t first = 600, size_t more = 200, size_t path_end = 0, const Make* proving = nullptr,
                       const std::function<void()>& fail = nullptr) {
    DiskRoot disk("adopt");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    options.idle = std::chrono::seconds(1);   // the idle writes start a second after a turn, to keep the case short
    const auto built = [](char numerics) {
        server::BuildFacts f = server::build_facts();
        f.numerics = std::string(64, numerics);
        return f;
    };
    options.build = built('a');
    const size_t host = 4 * ((size_t)64 << 20);
    Req next{prompt_of(31, first, vocab), 20};
    bool state = false;
    size_t bt = kBlock;
    {
        auto model = make(2048, 16);
        state = model->keeps_state();
        bt = model->kv_block_tokens();
        server::Scheduler sched(*model, tok, 1, 64, 0, false, host, nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            for (size_t t = 0; t < turns; ++t) {
                const size_t before = disk.files(".kv").size();
                const Reply reply = drain(*sched.submit(next.prompt, params_of(next)));
                within_disk_wait([&] { return disk.files(".kv").size() > before && !sched.stats().disk_in_flight; }, what + ": a turn's files written");
                for (uint32_t id : ids_of(reply)) next.prompt.push_back(id);
                const std::vector<uint32_t> added = prompt_of(32 + (uint32_t)t, more, vocab);
                next.prompt.insert(next.prompt.end(), added.begin(), added.end());
            }
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    const std::vector<fs::path> files = disk.files(".kv");
    require(!files.empty(), what + ": no entry file kept by the first build");
    // The path's end and its fork as the files give them: the highest state and the one below it on a model that keeps one, the last block and the block below it otherwise.
    size_t end = 0, fork = 0;
    const fs::path* root = nullptr;
    const fs::path* tail = nullptr;
    const fs::path* top = nullptr;
    std::vector<size_t> states;
    for (const fs::path& f : files) {
        const server::DiskIndex::File d = described(f);
        if (d.state) {
            states.push_back(d.end);
            if (d.end >= end) top = &f;
        } else {
            if (!d.first) root = &f;
            if (!tail || d.end > described(*tail).end) tail = &f;
        }
        if (d.state == state) end = std::max(end, d.end);
    }
    std::sort(states.begin(), states.end());
    // A path the next turn shares only part of the last file of, as where a device computes a reply's rows another way: it ends at `path_end`, and that file is used in part and not claimed.
    if (path_end) end = path_end;
    fork = !state ? end - bt : states.size() > 1 ? states[states.size() - 2] : 0;
    require(root && tail && end >= 2 * bt, what + ": the first build kept no path of two blocks");
    if (plant == Plant::first) plant_byte(*root, false);
    if (plant == Plant::last) plant_byte(*tail, true);
    if (plant == Plant::state) plant_byte(*top, true);
    options.build = built('b');
    options.adopt_proved = true;
    size_t reused = 0, later_reused = 0, reread = 0;
    Reply got, later_got, beside_got;
    Req later;
    Req beside{prompt_of(33, 40, vocab), 4000};
    beside.ignore_eos = true;
    server::Scheduler::Stats adopted, after;
    {
        auto model = (proving ? *proving : make)(plant == Plant::fault ? 8192 : 2048, 16);
        server::Scheduler sched(*model, tok, plant == Plant::fault ? 2 : 1, 64, 0, false, host, nullptr, 0, false, options);
        // A client that leaves between the two comparisons: as the pass that computed its first block retires.
        std::atomic<server::Request*> leaving{nullptr};
        // A retirement waits until a request sent is watched for, so the pass at its first block is not missed.
        std::mutex sending;
        // The reply beside a failing pass writes on until the proof has ended, held back to stay within its length, so a pass holds both.
        std::atomic<bool> paced{plant == Plant::fault};
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            if (paced.load()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            std::lock_guard<std::mutex> lock(sending);
            for (size_t e = 0; e < t.requests.size(); ++e)
                if (t.requests[e] == leaving.load() && t.from[e] + t.rows[e] == bt) {
                    // Once: the history read again may end a pass at the first block too.
                    server::Request* const r = leaving.exchange(nullptr);
                    if (plant == Plant::fault) fail();
                    else r->cancel();
                }
        };
        const auto watched = [&](const Req& r, bool watch) {
            std::lock_guard<std::mutex> lock(sending);
            const auto h = sched.submit(r.prompt, params_of(r));
            if (watch) leaving.store(h.get());
            return h;
        };
        std::thread runner([&] { sched.run(); });
        try {
            within_disk_wait([&] { return sched.stats().disk_unproved == files.size(); }, what + ": the other build's files adopted unproved");
            adopted = sched.stats();
            if (plant == Plant::cancel) {
                const auto gone = watched(next, true);
                collect(*gone);
                leaving.store(nullptr);
                require(gone->finish() == "cancel", what + ": the client that left ended with " + gone->finish());
                const server::Scheduler::Stats s = sched.stats();
                require(s.disk_unproved == files.size() && !s.disk_proved && !s.disk_disproved && !s.active,
                        what + ": after the client left, " + std::to_string(s.disk_unproved) + " unproved, " + std::to_string(s.disk_proved) + " proved and " + std::to_string(s.disk_disproved) +
                            " deleted, against all " + std::to_string(files.size()) + " still unproved");
            }
            std::shared_ptr<server::Request> replying;
            if (plant == Plant::fault) {
                replying = sched.submit(beside.prompt, params_of(beside));
                within_a_minute([&] { return sched.stats().published_tokens > 0; }, what + ": a reply under way beside the proof");
            }
            if (plant == Plant::copy) fail();
            const auto h = watched(next, replying != nullptr);
            got = drain(*h);
            leaving.store(nullptr);
            reused = h->reused();
            if (replying) {
                // What it has written so far, read before it is cancelled, since a cancelled reply's tokens carry no log-probabilities.
                server::Request::Token token;
                while (replying->next(token, server::Request::Clock::now()) == server::Request::Next::id) beside_got.push_back(token);
                replying->cancel();
                collect(*replying);
                require(replying->finish() == "cancel", what + ": the reply beside ended with " + replying->finish() + " before the proof did");
                beside.cap = (int)beside_got.size();
                paced.store(false);
            }
            within_disk_wait([&] { return !sched.stats().disk_in_flight; }, what + ": the claims ended");
            after = sched.stats();
            // The turn after a proved one finds what that one left, as after any turn, and so does the job that reads its reply again.
            if (plant == Plant::none && (!state || fork) && !proving) {
                later = next;
                for (uint32_t id : ids_of(got)) later.prompt.push_back(id);
                const std::vector<uint32_t> added = prompt_of(30, more, vocab);
                later.prompt.insert(later.prompt.end(), added.begin(), added.end());
                sched.follow(h, later.prompt, true);
                within_a_minute([&] { return sched.stats().reprefills > 0; }, what + ": the reply read again");
                reread = sched.stats().reprefill_rows;
                const auto l = sched.submit(later.prompt, params_of(later));
                later_got = drain(*l);
                later_reused = l->reused();
            }
            // A path left unproved goes once this build's own entry for it is written.
            if (state && (!fork || proving)) within_disk_wait([&] { return !sched.stats().disk_unproved; }, what + ": the unproved files dropped for this build's own");
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    auto fresh = (proving ? *proving : make)(plant == Plant::fault ? 8192 : 2048, 16);
    same(serve(*fresh, tok, 1, {{next}})[0], got, what + ", the next turn");
    if (plant == Plant::fault) same(serve(*fresh, tok, 1, {{beside}})[0], beside_got, what + ", the reply beside it");
    if (!later.prompt.empty()) {
        same(serve(*fresh, tok, 1, {{later}})[0], later_got, what + ", the turn after");
        require(later_reused >= end, what + ": the turn after the proved one reused " + std::to_string(later_reused) + " tokens, against the " + std::to_string(end) + " of the proved path at least");
        require(reread && reread < end, what + ": the job after the proved turn read " + std::to_string(reread) + " rows, against fewer than the " + std::to_string(end) + " of the proved path");
    }
    // A server of one checkpoint slot (`proving`) starts no proof on a model that keeps a state.
    const bool provable = (!state || fork) && !proving;
    const bool equal = plant == Plant::none || plant == Plant::cancel;
    const std::string seen = "reused " + std::to_string(reused) + " tokens, " + std::to_string(after.disk_proved) + " files proved, " + std::to_string(after.disk_disproved) + " deleted, " +
                             std::to_string(after.disk_unproved) + " left unproved, " + std::to_string(after.recomputed) + " rows computed again";
    if (!provable)
        require(!reused && !after.disk_proved && !after.disk_disproved && !after.recomputed, what + ": " + seen + ", against a path that cannot be proved left alone");
    else if (equal)
        require(reused == fork && (after.disk_proved != 0) == !path_end && !after.disk_disproved && !after.recomputed, what + ": " + seen + ", against " + std::to_string(fork) + " reused below the path's end at " + std::to_string(end));
    else if (plant == Plant::fault || plant == Plant::copy)
        require(!reused && !after.disk_proved && !after.disk_disproved && after.recomputed, what + ": " + seen + ", against nothing reused, proved or deleted and the history computed again");
    else
        require(!reused && !after.disk_proved && after.disk_disproved == files.size() && !after.disk_unproved && (after.recomputed != 0) == (plant != Plant::first),
                what + ": " + seen + ", against nothing reused and all " + std::to_string(files.size()) + " files deleted");
    std::cout << "server-resume: " << what << ": a path to " << end << " forked at " << fork << ", " << seen << "\n";
}

// A full states' room is written ahead to disk only where the copies' room has no place for the state that leaves it next; with `free` copies' room no write starts.
void states_written_when_lost(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, bool free) {
    DiskRoot disk("states");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.idle = std::chrono::hours(1);   // no idle write, so each write is one ahead of need
    Tier t(std::string("a full states' room beside a ") + (free ? "free" : "full") + " copies' room", make, tok, vocab, 1, free ? 16 : 4, options);
    within_a_minute([&] { return t.sched.stats().disk_ready; }, t.what + ": the disk tier made");
    for (int k = 0; k < 5; ++k) t.ask(t.with({}, 700), k < 3 ? 0 : 300);
    require(t.sched.stats().boundaries == 2, "set-up: " + t.what + ": " + std::to_string(t.sched.stats().boundaries) + " messages' starts kept, against 2");
    if (free) {
        const uint64_t started = t.sched.stats().moves[(size_t)server::Move::write_started];
        require(!started && disk.files(".kv").empty(), t.what + ": " + std::to_string(started) + " writes to disk started, against none");
    } else {
        within_disk_wait([&] {
            const std::vector<fs::path> files = disk.files(".kv");
            return std::any_of(files.begin(), files.end(), [](const fs::path& f) { const server::DiskIndex::File d = described(f); return d.state && d.end == 300 / kBlock * kBlock; });
        }, t.what + ": a message's start on disk");
    }
    t.done();
}

// A job whose ids a donor already holds whole reads nothing and leaves nothing: a turn's next-turn ids are given twice, as after a restart the history read from disk is the one its job would write.
// The second job must fork the first's donor at its end and read no row, with the donors, the checkpoint slots, the reserved blocks and, once the server has stopped under keep, the files on disk those of one job.
void job_holds_its_ids(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, const std::string& what) {
    struct Seen {
        size_t rows = 0, donors = 0, checkpoints = 0, files = 0, states_at_ids = 0;
        std::vector<size_t> reserved;
    };
    size_t held = 0;
    bool model_keeps_state = false;
    // The state after a job for each of `longer`, the ids with that many tokens more, and the entry files the stopped server leaves.
    const auto after = [&](const std::vector<size_t>& longer) {
        DiskRoot disk("job-ids");
        server::DiskOptions options = disk.options(uint64_t(1) << 30);
        options.keep = true;
        Seen seen;
        {
            auto model = make(2048, 16);
            model_keeps_state = model->keeps_state();
            server::Scheduler sched(*model, tok, 2, 64, 0, false, 4 * ((size_t)64 << 20), nullptr, 0, false, options);
            std::thread runner([&] { sched.run(); });
            try {
                const Req turn{prompt_of(21, 300, vocab), 20};
                const auto h = sched.submit(turn.prompt, params_of(turn));
                std::vector<uint32_t> next = turn.prompt;
                for (uint32_t id : ids_of(drain(*h))) next.push_back(id);
                const std::vector<uint32_t> more = prompt_of(22, 200, vocab);
                next.insert(next.end(), more.begin(), more.end());
                held = next.size() / kBlock * kBlock;
                for (size_t k = 1; k <= longer.size(); ++k) {
                    std::vector<uint32_t> ids = next;
                    const std::vector<uint32_t> tail = prompt_of(23, longer[k - 1] + 1, vocab);
                    ids.insert(ids.end(), tail.begin() + 1, tail.end());
                    sched.follow(h, ids, true);
                    within_a_minute([&] { return sched.stats().reprefills == k; }, what + ": the ids read, job " + std::to_string(k));
                }
                const server::Scheduler::Stats s = sched.stats();
                seen.rows = s.reprefill_rows;
                seen.donors = s.donors;
                seen.checkpoints = s.checkpoints;
                seen.reserved = s.reserved;
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
        }
        for (const fs::path& f : disk.files(".kv")) {
            const server::DiskIndex::File d = described(f);
            seen.states_at_ids += d.state && d.end == held;
            ++seen.files;
        }
        return seen;
    };
    const Seen one = after({0}), two = after({0, 0});
    const auto said = [](const Seen& s) {
        size_t blocks = 0;
        for (size_t b : s.reserved) blocks += b;
        return std::to_string(s.rows) + " rows read, " + std::to_string(s.donors) + " donors, " + std::to_string(s.checkpoints) + " checkpoints, " + std::to_string(blocks) + " blocks reserved, " +
               std::to_string(s.files) + " files kept";
    };
    require(one.rows && one.files && two.rows == one.rows && two.donors == one.donors && two.checkpoints == one.checkpoints && two.reserved == one.reserved && two.files == one.files,
            what + ": after a second job of the same " + std::to_string(held) + " ids " + said(two) + ", against the first job's " + said(one));
    // The ids given again after a job of a block more, whose donor superseded the first's: the third job forks every id from that donor and reads nothing, and the state at the ids is kept at the stop.
    const Seen grown = after({0, kBlock}), back = after({0, kBlock, 0});
    require(back.rows == grown.rows && (!model_keeps_state || back.states_at_ids == 1),
            what + ": after a job of the ids, one of a block more and one of the ids again, " + said(back) + " and " + std::to_string(back.states_at_ids) + " states at the ids, against the two jobs' " + said(grown) + " and one state");
    std::cout << "server-resume: " << what << ": a second job of the same " << held << " ids left the first's " << said(one) << "\n";
}

// A lone uncapped request whose growth step finds the pool full because the job reading its own reply holds the rest: the job gives way and the request grows in the same round, so a pass is formed.
// With `beside`, a second request of an equal prompt runs with it, both prompts read in one pass, so both steps fall due in one round; each reply is its reply alone.
void stalled_alone(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, size_t pool, bool beside, const std::string& what) {
    std::vector<Req> reqs = {{prompt_of(5, 700, vocab)}};
    if (beside) reqs.push_back({prompt_of(9, 700, vocab)});
    // The ids each next turn begins with once 250 tokens are written: the prompt and the reply's first 230, 896 as whole blocks, 7 blocks beside the 8 the request holds until its step at 1024.
    std::vector<Reply> alone;
    std::vector<std::vector<uint32_t>> early;
    for (const Req& r : reqs) {
        auto fresh = make(pool, 16);
        alone.push_back(serve(*fresh, tok, 3, {{r}})[0]);
        const std::vector<uint32_t> ids = ids_of(alone.back());
        require(ids.size() > 600, what + ": the reply alone has " + std::to_string(ids.size()) + " tokens, too few to pass a growth step");
        early.push_back(r.prompt);
        early.back().insert(early.back().end(), ids.begin(), ids.begin() + 230);
    }
    auto model = make(pool, beside ? 2048 : 16);
    std::vector<Reply> replies;
    server::Scheduler::Stats stats;
    // The pass after which each request's cache holds its 8 blocks, so its step falls due in the next round.
    std::vector<size_t> full(reqs.size(), 0);
    {
        // A seat for each request and for each one's job.
        server::Scheduler sched(*model, tok, 2 * reqs.size() + 1, 64);
        std::vector<std::shared_ptr<server::Request>> handles;
        std::vector<char> given(reqs.size(), 0);
        size_t passes = 0;
        std::mutex submitting;
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            std::lock_guard<std::mutex> lock(submitting);
            ++passes;
            for (size_t i = 0; i < handles.size(); ++i)
                for (size_t k = 0; k < t.requests.size(); ++k) {
                    if (t.requests[k] != handles[i].get()) continue;
                    if (t.from[k] + t.rows[k] == 8 * kBlock) full[i] = passes;
                    if (!given[i] && t.from[k] + t.rows[k] >= reqs[i].prompt.size() + 250) {
                        given[i] = 1;
                        sched.follow(handles[i], early[i], false);
                    }
                }
        };
        // Both submitted before the scheduler starts, so its first admission takes them together and their prompts share its first pass whatever the machine's speed.
        for (const Req& r : reqs) handles.push_back(sched.submit(r.prompt, params_of(r)));
        std::thread runner([&] { sched.run(); });
        try {
            for (auto& h : handles) replies.push_back(drain(*h));
            stats = sched.stats();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    for (size_t i = 0; i < reqs.size(); ++i) same(alone[i], replies[i], what + ", request " + std::to_string(i));
    // The path ran: with nothing queued or paused, a job gives way only for a request that could not grow.
    require(stats.reprefill_cancels >= 1, what + ": no job gave way for a request that could not grow");
    // A lone request takes its step in the round its job gave way, so it sat no pass out.
    require(beside || stats.stalls == 0, what + ": the request sat out " + std::to_string(stats.stalls) + " passes");
    require(!beside || (full[0] && full[0] == full[1]), what + ": the two requests did not fill their blocks in one pass");
    std::cout << "server-resume: " << what << ": " << stats.stalls << " stalls, " << stats.reprefill_cancels << " jobs gave way, " << stats.reprefill_rows << " rows read again\n";
}

// A CPU backend that counts the host-visible allocations of a megabyte or more, which are the host tier's slabs.
struct CountingSlabs : backend::CpuBackend {
    std::atomic<size_t>* slabs = nullptr;
    backend::BufferPtr alloc(size_t bytes, backend::Memory where) override {
        if (where == backend::Memory::host && bytes >= ((size_t)1 << 20)) ++*slabs;
        return CpuBackend::alloc(bytes, where);
    }
};

// The host tier's slabs are taken while the server is idle (Scheduler::grow_host): a scheduler over two CPUs with a host tier of six slabs and nothing to do takes all six, three a device, and stops there.
// Two conversations then take turns, each follow-up evicting the other's donor to host memory and promoting its own: no slab is allocated after the six, every reply is its reply alone, and trimming the pool to the tier frees nothing.
void host_growth(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "the host tier's slabs taken while idle";
    std::atomic<size_t> slabs{0};
    const Make make = on(weights, [&] {
        std::vector<backend::BackendPtr> b;
        for (size_t d = 0; d < 2; ++d) {
            auto c = std::make_shared<CountingSlabs>();
            c->set_threads(1);
            c->slabs = &slabs;
            b.push_back(c);
        }
        return b;
    }, 3);
    const Req a{prompt_of(5, 300, vocab), 40}, b{prompt_of(7, 300, vocab), 40};
    const auto follow = [&](const Req& first, uint32_t seed) {
        auto model = make(512, 0);
        std::vector<uint32_t> again = first.prompt;
        for (uint32_t id : ids_of(serve(*model, tok, 3, {{first}})[0])) again.push_back(id);
        const std::vector<uint32_t> more = prompt_of(seed, 30, vocab);
        again.insert(again.end(), more.begin(), more.end());
        return Req{again, 32};
    };
    const std::vector<Req> turns{a, b, follow(a, 6), follow(b, 8)};
    std::vector<Reply> alone;
    for (const Req& r : turns) {
        auto model = make(512, 0);
        alone.push_back(serve(*model, tok, 3, {{r}})[0]);
    }
    const size_t slab = infer::Model::host_slab_bytes(), cap = 6 * slab;
    auto model = make(512, 0);
    slabs = 0;
    server::Scheduler sched(*model, tok, 3, 64, 0, false, cap);
    std::thread runner([&] { sched.run(); });
    server::Scheduler::Stats stats;
    try {
        within_a_minute([&] { return slabs.load() == 6; }, what + ": " + std::to_string(slabs.load()) + " slabs taken by an idle scheduler, against the tier's six");
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        require(slabs.load() == 6, what + ": the growth went past the tier, to " + std::to_string(slabs.load()) + " slabs");
        for (size_t i = 0; i < turns.size(); ++i) {
            const auto h = sched.submit(turns[i].prompt, params_of(turns[i]));
            same(alone[i], drain(*h), what + ", request " + std::to_string(i));
            require(slabs.load() == 6, what + ": request " + std::to_string(i) + " had a slab allocated, " + std::to_string(slabs.load()) + " in all against the six taken while idle");
        }
        stats = sched.stats();
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    require(stats.host_hits == 2 && stats.host_donors > 0, what + ": " + std::to_string(stats.host_hits) + " promotions from host memory and " + std::to_string(stats.host_donors) + " donors held there, against two and some");
    require(model->host_allocated() == cap, what + ": " + std::to_string(model->host_allocated() / slab) + " slabs are alive after the turns, against six");
    model->trim_host(cap);
    require(model->host_allocated() == cap, what + ": trimming the pool to the tier freed a slab");
    std::cout << "server-resume: " << what << ": six slabs taken by an idle scheduler, none allocated over four turns that evict and promote\n";
}

// The idle growth takes a step at a time (Cache::grow_ahead), so a request arriving while a step's slabs are being made on the stages' threads waits for that step alone, never for every slab of the tier queued ahead of its passes.
// The cache's device work is held by the test in place of the stages' threads, so the order is the test's: rounds while a step is unmade take nothing more, and each step once made lets the next go until the tier is whole.
void host_growth_one_step(const gguf::GGUFModel& weights) {
    const std::string what = "the idle growth a step at a time";
    const Make make = on(weights, [] { return cpus(1); }, 3);
    auto model = make(512, 0);
    const size_t slab = infer::Model::host_slab_bytes(), tier = 8;
    std::mutex m;
    server::Cache cache(*model, m, server::Scheduler::pools_of(*model), 3, tier * slab, server::Scheduler::request_limit(*model, 0), std::chrono::seconds(10), std::nullopt,
                        std::nullopt, server::Cache::Clock::now());
    std::vector<infer::Model::StageItem> held;
    cache.on_defer([&](infer::Model::StageItem it) { held.push_back(std::move(it)); });
    size_t steps = 0;
    for (bool took = true; took;) {
        size_t step = 0, after = 0;
        {
            std::lock_guard<std::mutex> lk(m);
            took = cache.grow_ahead();
            step = model->host_allocated();
            for (int round = 0; round < 3; ++round) cache.grow_ahead();
            after = model->host_allocated();
        }
        require(after == step, what + ": " + std::to_string(after / slab) + " slabs queued by idle rounds while a step of " + std::to_string(step / slab) +
                                   " was still to be made, against that step alone");
        steps += took ? 1 : 0;
        require(steps <= tier, what + ": more steps than the tier's slabs");
        require(held.empty(), what + ": a step's slab work was handed on under the lock");
        cache.run_growth();
        std::vector<infer::Model::StageItem> run = std::move(held);
        held.clear();
        for (infer::Model::StageItem& it : run) it.run();
        cache.copies_retired();
    }
    require(model->host_allocated() == tier * slab,
            what + ": " + std::to_string(model->host_allocated() / slab) + " slabs taken once each step was made, against the tier's " + std::to_string(tier));
    std::cout << "server-resume: " << what << ": " << tier << " slabs in " << steps << " steps, none queued behind a step still to be made\n";
}

// A step of the idle growth whose hand-over fails at its first or its second part (issue 2240): the call throws nothing, parts that never ran leave their copy's count, so the round's next look gives the step back, and the growth pauses.
// The slabs counted afterwards are those the parts that ran made, counted by the backends, since a copy still waiting for a part would hold the count of all of its own.
void host_growth_refused(const gguf::GGUFModel& weights) {
    std::atomic<size_t> made{0};
    const Make make = on(weights, [&] {
        std::vector<backend::BackendPtr> b;
        for (int i = 0; i < 2; ++i) {
            auto c = std::make_shared<CountingSlabs>();
            c->set_threads(1);
            c->slabs = &made;
            b.push_back(c);
        }
        return b;
    }, 3);
    for (const size_t taken : {(size_t)0, (size_t)1}) {
        const std::string what = "an idle growth refused after " + std::to_string(taken) + " parts";
        auto model = make(512, 0);
        made = 0;
        const size_t slab = infer::Model::host_slab_bytes();
        std::mutex m;
        server::Cache cache(*model, m, server::Scheduler::pools_of(*model), 3, 8 * slab, server::Scheduler::request_limit(*model, 0), std::chrono::seconds(10), std::nullopt,
                            std::nullopt, server::Cache::Clock::now());
        std::vector<infer::Model::StageItem> held;
        size_t offered = 0;
        cache.on_defer([&](infer::Model::StageItem it) {
            if (offered++ == taken) throw std::bad_alloc();
            held.push_back(std::move(it));
        });
        const auto grow = [&] {
            std::lock_guard<std::mutex> lk(m);
            return cache.grow_ahead();
        };
        require(grow() && !made, what + ": no step was taken, or its slabs were made under the lock");
        bool threw = false;
        try {
            cache.run_growth();
        } catch (const std::exception&) {
            threw = true;
        }
        require(offered == taken + 1 && held.size() == taken, what + ": " + std::to_string(offered) + " parts were offered and " + std::to_string(held.size()) + " taken");
        for (infer::Model::StageItem& it : held) it.run();
        held.clear();
        cache.copies_retired();
        require((made > 0) == (taken > 0) && model->host_allocated() == made * slab,
                what + ": " + std::to_string(model->host_allocated() / slab) + " slabs are counted, against the " + std::to_string(made.load()) + " made, so a copy waits for a part that never ran");
        require(!threw, what + ": the refusal left run_growth");
        require(!grow(), what + ": the growth went on at once");
    }
    std::cout << "server-resume: an idle growth refused at either part leaves no history waiting and pauses\n";
}

// A CPU backend whose first host slab, once armed, waits up to 20 s for the word that a request was submitted: whether the word came in time, and the thread that made the slab.
struct WaitingSlabs : backend::CpuBackend {
    std::mutex m;
    std::condition_variable cv;
    bool armed = false, entered = false, submitted = false, heard = false;
    std::thread::id maker;
    backend::BufferPtr alloc(size_t bytes, backend::Memory where) override {
        if (where == backend::Memory::host && bytes == infer::Model::host_slab_bytes()) {
            std::unique_lock<std::mutex> lk(m);
            if (armed) {
                armed = false;
                entered = true;
                maker = std::this_thread::get_id();
                cv.notify_all();
                heard = cv.wait_for(lk, std::chrono::seconds(20), [&] { return submitted; });
            }
        }
        return CpuBackend::alloc(bytes, where);
    }
};

// A CPU backend whose host slabs take 50 ms each to make.
struct SlowSlabs : backend::CpuBackend {
    backend::BufferPtr alloc(size_t bytes, backend::Memory where) override {
        if (where == backend::Memory::host && bytes == infer::Model::host_slab_bytes()) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        return CpuBackend::alloc(bytes, where);
    }
};

// Donors leave the devices for one prompt, newest first, on a host tier of two slabs: the third came back, so it takes the place of a lesser copy, whose slab the stage's thread has yet to make (docs/TESTS.md, server-resume).
void copy_over_pending(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "a donor that came back beside copies whose slabs are still being made";
    const size_t pool = 12 * kBlock;
    // Once a model is made the host has one and a half times its reserve free, which admits a copy's slabs and refuses the idle growth that would make them beforehand (Model::host_admits).
    const size_t host = size_t(64) << 30;
    const auto free = std::make_shared<std::atomic<size_t>>(host);
    const Make made = on(weights, [] {
        auto slow = std::make_shared<SlowSlabs>();
        slow->set_threads(1);
        return std::vector<backend::BackendPtr>{slow};
    }, 8, 0, 0, 0, false, 1, [free] { return std::optional<size_t>(free->load()); });
    const Make make = [&](size_t tokens, int ubatch) {
        *free = host;
        auto model = made(tokens, ubatch);
        *free = core::host_reserve(host) * 3 / 2;
        return model;
    };
    const auto after = [&](const std::vector<Req>& turns, uint32_t first, size_t more) {
        auto model = make(pool, 0);
        std::vector<std::vector<Req>> waves;
        for (const Req& t : turns) waves.push_back({t});
        std::vector<uint32_t> prompt = turns.back().prompt;
        for (uint32_t id : ids_of(serve(*model, tok, 4, waves).back())) prompt.push_back(id);
        const std::vector<uint32_t> tail = prompt_of(first, more, vocab);
        prompt.insert(prompt.end(), tail.begin(), tail.end());
        return prompt;
    };
    const Req a{prompt_of(3, 150, vocab), 20}, one{prompt_of(4, 138, vocab), 20}, b{prompt_of(5, 150, vocab), 20}, whole{prompt_of(9, 1400, vocab), 20};
    const Req second{after({b}, 6, 400), 20}, third{after({b, second}, 7, 10), 8};
    auto alone = make(pool, 0);
    const Reply want = serve(*alone, tok, 4, {{third}})[0];
    auto model = make(pool, 0);
    server::Scheduler::Stats s;
    const std::vector<Reply> got = serve(*model, tok, 4, {{b}, {second}, {a}, {one}, {whole}, {third}}, &s, 0, 2 * infer::Model::host_slab_bytes());
    same(want, got.back(), what);
    require(s.prefix_tokens == 5 * kBlock, what + ": " + std::to_string(s.prefix_tokens) + " tokens of its two next turns kept, against 640");
}

// The idle growth's slabs are made outside the scheduler's lock: on one CPU, a stage with no thread of its own, the scheduler's thread makes them itself, and a request submitted while one is being made returns from submit at once.
// The slab waits for the submit to return, so where the scheduler made it under its lock the submit waits behind the slab and the word comes too late; the only bound is the 20 s the slab waits for that word.
void host_growth_unlocked(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "the idle growth outside the scheduler's lock";
    auto slabs = std::make_shared<WaitingSlabs>();
    slabs->set_threads(1);
    const Make make = on(weights, [slabs] { return std::vector<backend::BackendPtr>{slabs}; }, 3);
    auto model = make(512, 0);
    server::Scheduler sched(*model, tok, 3, 64, 0, false, 4 * infer::Model::host_slab_bytes());
    {
        std::lock_guard<std::mutex> lk(slabs->m);
        slabs->armed = true;
    }
    std::thread runner([&] { sched.run(); });
    const std::thread::id scheduler = runner.get_id();
    bool heard = false, on_scheduler = false;
    try {
        {
            std::unique_lock<std::mutex> lk(slabs->m);
            require(slabs->cv.wait_for(lk, std::chrono::seconds(60), [&] { return slabs->entered; }), what + ": an idle scheduler made no slab within a minute");
        }
        const Req r{prompt_of(5, 40, vocab), 8};
        const auto h = sched.submit(r.prompt, params_of(r));
        {
            std::lock_guard<std::mutex> lk(slabs->m);
            slabs->submitted = true;
        }
        slabs->cv.notify_all();
        drain(*h);
        std::lock_guard<std::mutex> lk(slabs->m);
        heard = slabs->heard;
        on_scheduler = slabs->maker == scheduler;
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    require(on_scheduler, what + ": the slab was made on another thread than the scheduler's, so the single stage had a thread of its own and the path was not reached");
    require(heard, what + ": a request submitted while a slab was being made returned only after the slab, the scheduler holding its lock through it");
    std::cout << "server-resume: " << what << ": a request submitted while the scheduler's thread made a slab returned before the slab\n";
}

// The host pool under memory pressure, through the scheduler, the host's free memory given by the test as a base less the pool's own slabs (docs/src/server.md).
// The idle growth stops where a step would leave less than twice the reserve, a host below the reserve gets an idle slab back once and nothing is taken again, and the histories held in host memory still serve.
void host_pool_pressure(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, uint32_t vocab) {
    const std::string what = "the host pool under memory pressure";
    const size_t slab = infer::Model::host_slab_bytes(), reserve = 4 * slab;
    std::atomic<size_t> slabs{0}, base{20 * reserve};
    std::atomic<infer::Model*> pool{nullptr};
    const auto free = [&]() -> std::optional<size_t> {
        infer::Model* m = pool.load();
        const size_t taken = m ? m->host_allocated() : 0, b = base.load();
        return b > taken ? b - taken : 0;
    };
    const Make make = on(weights, [&] {
        std::vector<backend::BackendPtr> b;
        for (size_t d = 0; d < 2; ++d) {
            auto c = std::make_shared<CountingSlabs>();
            c->set_threads(1);
            c->slabs = &slabs;
            b.push_back(c);
        }
        return b;
    }, 3, 0, 0, 0, false, 1, free);
    const Req a{prompt_of(5, 300, vocab), 40}, b{prompt_of(7, 300, vocab), 40};
    const auto follow = [&](const Req& first, uint32_t seed) {
        auto model = make(512, 0);
        std::vector<uint32_t> again = first.prompt;
        for (uint32_t id : ids_of(serve(*model, tok, 3, {{first}})[0])) again.push_back(id);
        const std::vector<uint32_t> more = prompt_of(seed, 30, vocab);
        again.insert(again.end(), more.begin(), more.end());
        return Req{again, 32};
    };
    const std::vector<Req> turns{a, b, follow(a, 6), follow(b, 8)};
    std::vector<Reply> alone;
    for (const Req& r : turns) {
        auto model = make(512, 0);
        alone.push_back(serve(*model, tok, 3, {{r}})[0]);
    }
    // Rounds enough for three more looks at the host's memory, each look a round or two of an idle scheduler.
    const auto looks = [&](server::Scheduler& sched, const std::string& why) {
        const uint64_t from = sched.stats().timing.rounds;
        within_a_minute([&] { return sched.stats().timing.rounds >= from + 6; }, what + ": " + why);
    };
    size_t given = 0, taken = 0;
    {
        auto model = make(512, 0);
        slabs = 0;
        // Room for ten slabs beside twice the reserve in a tier of twelve: two steps of four and a last one of the two that are left, admitted by what it takes and not by a whole step.
        base = 2 * reserve + 10 * slab;
        pool = model.get();
        server::Scheduler sched(*model, tok, 3, 64, 0, true, 12 * slab);
        std::thread runner([&] { sched.run(); });
        try {
            within_a_minute([&] { return slabs.load() == 10; }, what + ": the idle growth standing at the ten slabs the host has room for");
            looks(sched, "the scheduler looking at the host's memory");
            require(slabs.load() == 10, what + ": the idle growth took " + std::to_string(slabs.load()) + " slabs of the tier's twelve within twice the reserve, against ten");
            for (size_t i = 0; i < turns.size(); ++i) same(alone[i], drain(*sched.submit(turns[i].prompt, params_of(turns[i]))), what + ", request " + std::to_string(i));
            server::Scheduler::Stats s = sched.stats();
            taken = slabs.load();
            require(s.host_bytes > 0 && s.host_bytes < taken * slab && !s.host_yielded,
                    what + ": " + std::to_string(s.host_bytes / slab) + " of " + std::to_string(taken) + " slabs held by histories after the turns, against some and not all");
            // The host falls a byte below the reserve: one idle slab goes back, which leaves it short of twice the reserve, so nothing is taken again.
            base = reserve - 1 + taken * slab;
            within_a_minute([&] { return sched.stats().host_yielded == slab; }, what + ": an idle slab given back to a host a byte below the reserve");
            looks(sched, "the scheduler looking again after the slab went back");
            s = sched.stats();
            given = s.host_yielded;
            require(given == slab && slabs.load() == taken, what + ": " + std::to_string(given / slab) + " slabs given back and " + std::to_string(slabs.load() - taken) + " taken again under the same pressure, against one and none");
            // The host has room again at once, as when another process's file cache shrinks: the pool takes no slab ahead for a while after giving one back, so slabs are not taken and given back in turn while something else takes the host's memory.
            base = 2 * reserve + 12 * slab;
            std::this_thread::sleep_for(std::chrono::seconds(3));
            looks(sched, "the scheduler looking after the host had room again");
            require(slabs.load() == taken, what + ": " + std::to_string(slabs.load() - taken) + " slabs taken ahead within seconds of one given back, against none");
            // The histories held through it still serve: the first follow-up again forks what its conversation left.
            const auto h = sched.submit(turns[2].prompt, params_of(turns[2]));
            same(alone[2], drain(*h), what + ", a follow-up after the pressure");
            require(h->reused() > 0, what + ": the follow-up after the pressure reused nothing");
        } catch (...) {
            sched.stop();
            runner.join();
            pool = nullptr;
            throw;
        }
        sched.stop();
        runner.join();
        pool = nullptr;
    }
    // A read from disk whose slabs would leave the host less than the reserve is refused whole: the request computes its prompt and no slab is taken.
    DiskRoot disk("pool-pressure");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    options.idle = std::chrono::seconds(1);
    {
        auto model = make(512, 0);
        base = 20 * reserve;
        pool = model.get();
        server::Scheduler sched(*model, tok, 3, 64, 0, false, 6 * slab, nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            drain(*sched.submit(a.prompt, params_of(a)));
            within_disk_wait([&] { return sched.stats().disk_entries > 0 && !sched.stats().disk_in_flight; }, what + ": the turn's files written");
        } catch (...) {
            sched.stop();
            runner.join();
            pool = nullptr;
            throw;
        }
        sched.stop();
        runner.join();
        pool = nullptr;
    }
    size_t reused = 0, hits = 0;
    {
        auto model = make(512, 0);
        slabs = 0;
        base = reserve + slab - 1;
        pool = model.get();
        server::Scheduler sched(*model, tok, 3, 64, 0, false, 6 * slab, nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            within_disk_wait([&] { return sched.stats().disk_entries > 0; }, what + ": the kept files adopted");
            const auto h = sched.submit(turns[2].prompt, params_of(turns[2]));
            same(alone[2], drain(*h), what + ", a follow-up whose read was refused");
            reused = h->reused();
            hits = sched.stats().disk_hits;
        } catch (...) {
            sched.stop();
            runner.join();
            pool = nullptr;
            throw;
        }
        sched.stop();
        runner.join();
        pool = nullptr;
    }
    require(!reused && !hits && !slabs.load(), what + ": a read the host had no room for reused " + std::to_string(reused) + " tokens with " + std::to_string(hits) + " entries read and " + std::to_string(slabs.load()) +
                                                    " slabs taken, against none of each");
    std::cout << "server-resume: " << what << ": ten slabs of a tier of twelve taken beside twice the reserve, one given back a byte below it, none taken again, the held histories serving, a read with no room refused\n";
}

// The idle growth's shortest copy is admitted by its own size (Scheduler::grow_host): six layers over six CPUs, so the shortest copy takes six slabs, two more than a step's four, beside a reserve of four.
// With twelve slabs free it needs fourteen and none is taken, where a test of a step's four would pass it; with fourteen free the six are taken, and no more after them.
void host_pool_shortest_copy() {
    const std::string what = "the idle growth's shortest copy admitted by its own size";
    Shape six = kCpu;
    six.layers = 6;
    const gguf::GGUFModel weights = served(six);
    const bpe::Tokenizer tok(weights);
    const size_t slab = infer::Model::host_slab_bytes(), reserve = 4 * slab;
    std::atomic<size_t> slabs{0}, base{20 * reserve};
    std::atomic<infer::Model*> pool{nullptr};
    const auto free = [&]() -> std::optional<size_t> {
        infer::Model* m = pool.load();
        const size_t taken = m ? m->host_allocated() : 0, b = base.load();
        return b > taken ? b - taken : 0;
    };
    const Make make = on(weights, [&] {
        std::vector<backend::BackendPtr> b;
        for (size_t d = 0; d < 6; ++d) {
            auto c = std::make_shared<CountingSlabs>();
            c->set_threads(1);
            c->slabs = &slabs;
            b.push_back(c);
        }
        return b;
    }, 3, 0, 0, 0, false, 1, free);
    auto model = make(512, 0);
    slabs = 0;
    base = 12 * slab;
    pool = model.get();
    server::Scheduler sched(*model, tok, 3, 64, 0, true, 12 * slab);
    std::thread runner([&] { sched.run(); });
    const auto looks = [&](const std::string& why) {
        const uint64_t from = sched.stats().timing.rounds;
        within_a_minute([&] { return sched.stats().timing.rounds >= from + 6; }, what + ": " + why);
    };
    size_t refused = 0, taken = 0;
    try {
        looks("the scheduler looking at a host with twelve slabs free");
        refused = slabs.load();
        base = 14 * slab;
        within_a_minute([&] { return slabs.load() >= 6; }, what + ": the six slabs taken once the host has fourteen free");
        looks("the scheduler looking again after the six");
        taken = slabs.load();
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    require(!refused && taken == 6, what + ": " + std::to_string(refused) + " slabs taken with twelve free and " + std::to_string(taken) + " with fourteen, against none and six");
    std::cout << "server-resume: " << what << ": none of its six slabs taken with twelve free, six with fourteen and no more\n";
}

// A conversation larger than the host tier, on disk, behind its message boundary in host memory (docs/design/DISK-TIER.md, Restore): a turn and its job on the hybrid model over four CPUs, then another's request takes its room.
// The follow-up turn must read the history back from disk, streamed also with no host memory free (A20), and a request taking the room before any file holds it waits for its write.
enum class Behind { read, no_memory, at_once, views };  // views: CPUs that say they are devices, and each view a stream makes must be dropped on the thread that made it, as a GPU backend records as it drops one

// A CPU device whose views of host memory (Backend::wrap_host) count those made and those dropped on another thread than the one that made them.
struct ViewThreads : backend::CpuBackend {
    std::shared_ptr<std::atomic<size_t>> made, elsewhere;
    bool is_cpu() const override { return false; }
    backend::BufferPtr wrap_host(void* memory, size_t bytes) override {
        if (!memory) return nullptr;
        ++*made;
        return std::shared_ptr<backend::CpuBuffer>(new backend::CpuBuffer(memory, bytes), [o = elsewhere, at = std::this_thread::get_id()](backend::CpuBuffer* b) {
            if (std::this_thread::get_id() != at) ++*o;
            delete b;
        });
    }
};

void boundary_is_not_a_history(const gguf::GGUFModel& mixed, Behind arm) {
    const std::string what = std::string("a history larger than the host tier behind its boundary") + (arm == Behind::no_memory ? ", no host memory free for its read" : arm == Behind::at_once ? ", its room asked before it was written" :
                                                                                                         arm == Behind::views ? ", on devices whose stages record on their own threads" : "");
    const uint32_t v = (uint32_t)kHybrid.vocab;
    const bpe::Tokenizer tok(mixed);
    const size_t slab = infer::Model::host_slab_bytes(), cap = 3 * slab;
    std::atomic<size_t> base{80 * slab};
    std::atomic<infer::Model*> pool{nullptr};
    const auto free = [&]() -> std::optional<size_t> {
        infer::Model* m = pool.load();
        const size_t taken = m ? m->host_allocated() : 0, b = base.load();
        return b > taken ? b - taken : 0;
    };
    auto made = std::make_shared<std::atomic<size_t>>(0), elsewhere = std::make_shared<std::atomic<size_t>>(0);
    const auto devices = [arm, made, elsewhere]() -> std::vector<backend::BackendPtr> {
        if (arm != Behind::views) return cpus(4);
        std::vector<backend::BackendPtr> v;
        for (size_t i = 0; i < 4; ++i) {
            auto b = std::make_shared<ViewThreads>();
            b->set_threads(1);
            b->made = made;
            b->elsewhere = elsewhere;
            v.push_back(b);
        }
        return v;
    };
    const Make make = on(mixed, devices, 3, 3, 0, 0, false, 1, free);
    DiskRoot disk("behind-boundary");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    // The other request and the follow-up count on a write, which the server waits 15 s for (kWaitBound).
    disk.wait_long(options, kDiskWait);
    options.idle = std::chrono::seconds(1);
    // At once, the turn's write is held at the store until the other request has asked for its room, so that request waits for it however fast the write would be.
    const auto hold = arm == Behind::at_once ? WriteHold::on(options) : nullptr;
    const Req t1{prompt_of(5, 700, v), 20}, small{prompt_of(9, 500, v), 20};
    Req t2;
    size_t reused = 0;
    Reply got;
    server::Scheduler::Stats written, taken, after;
    {
        auto model = make(1024, 16);
        require(model->host_bytes(768) > cap && model->host_bytes(768, false) <= cap, what + ": the fixture's history is not larger than the tier with a state that fits it");
        pool = model.get();
        // Timed, so the test sees the scheduler's rounds.
        server::Scheduler sched(*model, tok, 2, 64, 0, hold != nullptr, cap, nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            const auto h1 = sched.submit(t1.prompt, params_of(t1));
            t2.prompt = t1.prompt;
            for (uint32_t id : ids_of(drain(*h1))) t2.prompt.push_back(id);
            const std::vector<uint32_t> more = prompt_of(6, 48, v);
            t2.prompt.insert(t2.prompt.end(), more.begin(), more.end());
            if (arm != Behind::at_once) {
                // The job reads the reply again and keeps the boundary, and the idle server writes the history, its state last.
                sched.follow(h1, t2.prompt, true);
                within_a_minute([&] { return sched.stats().reprefills == 1 && sched.stats().boundaries == 1; }, what + ": the reply read again and its boundary kept");
                within_disk_wait([&] { return sched.stats().disk_states >= 1 && !sched.stats().disk_in_flight; }, what + ": the history written while idle");
            }
            if (hold) hold->reached(what + ": the turn's write at the store");
            written = sched.stats();
            const auto hs = sched.submit(small.prompt, params_of(small));
            if (hold) {
                // A round that ends after the submission may have begun before it, so the one after it is the first sure to have looked at the request; its wait wakes the next round.
                const uint64_t rounds = sched.stats().timing.rounds;
                within_a_minute([&] { return sched.stats().timing.rounds >= rounds + 2; }, what + ": a round begun after the other request arrived");
                hold->let_go();
            }
            drain(*hs);
            taken = sched.stats();
            const std::vector<uint32_t> tail = prompt_of(7, 30, v);
            t2.prompt.insert(t2.prompt.end(), tail.begin(), tail.end());
            t2.cap = 20;
            if (arm == Behind::no_memory) base = 0;
            const auto h2 = sched.submit(t2.prompt, params_of(t2));
            got = drain(*h2);
            reused = h2->reused();
            after = sched.stats();
        } catch (...) {
            if (hold) hold->let_go();
            sched.stop();
            runner.join();
            pool = nullptr;
            throw;
        }
        sched.stop();
        runner.join();
        pool = nullptr;
    }
    auto fresh = make(1024, 16);
    same(serve(*fresh, tok, 2, {{t2}})[0], got, what + ", the follow-up turn");
    const std::string seen = "reused " + std::to_string(reused) + " tokens, " + std::to_string(after.disk_hits) + " histories read from disk, " + std::to_string(after.disk_refused) + " reads refused, " +
                             std::to_string(taken.lost_before_written) + " histories lost before any file held them";
    if (arm != Behind::at_once)
        require(reused == 768 && after.disk_hits == 1 && !after.disk_refused && !taken.lost_before_written && written.boundaries == 1, what + ": " + seen + ", against 768 reused from one history read and nothing refused or lost");
    else
        // The other request waits for the history's write before it takes the room, so nothing is lost and the turn reads the prompt's 640 whole-block rows back, no job having read the reply.
        require(reused == 640 && after.disk_hits == 1 && !taken.lost_before_written && !written.disk_entries && taken.room_waits >= 1 && !taken.room_wait_timeouts,
                what + ": " + seen + ", " + std::to_string(written.disk_entries) + " files before the other request, " + std::to_string(taken.room_waits) + " waits, " +
                    std::to_string(taken.room_wait_timeouts) + " at their bound, against 640 reused from one history read, nothing lost, no file and the other request waiting for the write");
    if (arm == Behind::views)
        require(*made > 0 && !*elsewhere, what + ": " + std::to_string(elsewhere->load()) + " of " + std::to_string(made->load()) + " views of the read's slots dropped on another thread than their stage's");
    std::cout << "server-resume: " << what << ": " << seen << "\n";
}

// A request arriving while a job reads its conversation takes the job's rows over (Scheduler::hand_jobs): a 300-token turn, its job reading 768 ids in passes of 16, and a request sent as the job's pass reaches `at` rows.
// The pool or the one seat is full of the job, so the request cannot be admitted beside it; it must fork what the job has read to its last kept block, where giving way discards it.
enum class Take { follow, one_seat, in_flight, first_leaves, edited, unrelated, one_slot };
void request_takes_job(const Make& make, const bpe::Tokenizer& tok, uint32_t vocab, Take arm, const std::string& on_what) {
    const std::string what = std::string("a request arriving while a job reads its conversation") +
                             (arm == Take::one_seat ? ", the job in the one seat" : arm == Take::in_flight ? ", sent from another thread" : arm == Take::first_leaves ? ", a first follower leaving" :
                              arm == Take::edited ? ", its prompt parting from the job's ids before the job's kept block" : arm == Take::unrelated ? ", another conversation's" : arm == Take::one_slot ? ", one checkpoint slot" : "") + on_what;
    const size_t pool = arm == Take::one_seat ? 2048 : 1024, seats = arm == Take::one_seat ? 1 : 3, at = 528;
    const Req t1{prompt_of(5, 300, vocab), 20};
    Req next, other{prompt_of(9, 500, vocab), 20};
    std::vector<uint32_t> ids;
    size_t reused = 0;
    Reply got;
    server::Scheduler::Stats after;
    bool state = false;
    {
        auto model = make(pool, 16);
        state = model->keeps_state();
        server::Scheduler sched(*model, tok, seats, 64, 0, false, 0);
        std::shared_ptr<server::Request> h1, first, h2;
        std::mutex handles;
        std::atomic<bool> reached{false};
        // The job is the one request of a pass that no handle of the test's names.
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            for (size_t e = 0; e < t.requests.size(); ++e) {
                if (reached.load() || t.requests[e] == h1.get() || t.from[e] + t.rows[e] != at) continue;
                if (arm != Take::in_flight) {
                    std::lock_guard<std::mutex> lk(handles);
                    if (arm == Take::first_leaves) {
                        first = sched.submit(next.prompt, params_of(next));
                        first->cancel();
                    }
                    h2 = sched.submit(arm == Take::unrelated ? other.prompt : next.prompt, params_of(arm == Take::unrelated ? other : next));
                }
                reached = true;
            }
        };
        std::thread runner([&] { sched.run(); });
        try {
            h1 = sched.submit(t1.prompt, params_of(t1));
            ids = t1.prompt;
            for (uint32_t id : ids_of(drain(*h1))) ids.push_back(id);
            const std::vector<uint32_t> more = prompt_of(6, 448, vocab);
            ids.insert(ids.end(), more.begin(), more.end());
            next.prompt = ids;
            // An edit of the last message: the prompt parts from the job's ids at 400, below the block the job last kept.
            if (arm == Take::edited) next.prompt.resize(400);
            const std::vector<uint32_t> tail = prompt_of(arm == Take::edited ? 8 : 7, 30, vocab);
            next.prompt.insert(next.prompt.end(), tail.begin(), tail.end());
            next.cap = 20;
            sched.follow(h1, ids, true);
            within_a_minute([&] { return reached.load(); }, what + ": the job's pass reaching " + std::to_string(at) + " rows");
            std::shared_ptr<server::Request> mine;
            {
                std::lock_guard<std::mutex> lk(handles);
                if (arm == Take::in_flight) h2 = sched.submit(next.prompt, params_of(next));
                mine = h2;
            }
            got = drain(*mine);
            reused = mine->reused();
            if (first) collect(*first);
            // Another conversation's request leaves the job no spare room to start again in, its donor holding the pool, so the job is dropped (docs/CACHE-PLAN.md, question 2).
            if (arm == Take::unrelated) within_a_minute([&] { return !sched.stats().jobs; }, what + ": no job left after it gave way");
            after = sched.stats();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    auto fresh = make(pool, 16);
    same(serve(*fresh, tok, seats, {{arm == Take::unrelated ? other : next}})[0], got, what + ", the request's reply");
    const std::string seen = "reused " + std::to_string(reused) + " tokens, " + std::to_string(after.reprefill_handed) + " jobs handed over, " + std::to_string(after.reprefill_cancels) + " given way";
    // The job's last kept block below `at` is 512; a request sent from another thread meets it at some later block.
    if (arm == Take::follow || arm == Take::one_seat || arm == Take::first_leaves)
        require(reused == 512 && after.reprefill_handed == 1 && !after.reprefill_cancels, what + ": " + seen + ", against 512 reused from one job handed over and none given way");
    else if (arm == Take::in_flight)
        require(reused >= 512 && reused % kBlock == 0 && !after.reprefill_cancels, what + ": " + seen + ", against whole blocks from 512 on, the job handed over or finished, and none given way");
    else if (arm == Take::one_slot)
        // With one slot the turn's donor holds it and the job keeps no state of its own, so there is nothing of the job's to hand over: the request forks the turn's 256, as before.
        require(reused == 256 && !after.reprefill_handed, what + ": " + seen + ", against the turn's own 256 and no job handed over");
    else if (arm == Take::edited)
        require(reused == (state ? 256 : 384) && after.reprefill_handed == (state ? 0 : 1), what + ": " + seen + ", against " + (state ? "the turn's own 256 and no job handed over, its state being kept past the edit" : "the 384 the job's rows share with it"));
    else
        require(!reused && !after.reprefill_handed && after.reprefill_cancels >= 1 && !after.reprefills, what + ": " + seen + ", against nothing reused, the job giving way and not starting again without spare room");
    std::cout << "server-resume: " << what << ": " << seen << "\n";
}

// A shorter boundary whose rows are held serves where the longest has none (Scheduler::served), on the hybrid model: two conversations share their first 300 tokens.
// One leaves a boundary at 256 and a donor kept past the point they part; the other leaves a boundary at 512 and no rows, its donor superseded and gone, so a request continuing the second must fork the first's 256.
void shorter_boundary_with_rows(const gguf::GGUFModel& mixed) {
    const std::string what = "a shorter boundary whose rows are held, behind a longer one without rows";
    const uint32_t v = (uint32_t)kHybrid.vocab;
    const bpe::Tokenizer tok(mixed);
    const Make make = on(mixed, [] { return cpus(1); }, 3, 6);
    const std::vector<uint32_t> common = prompt_of(5, 684, v);
    // The first conversation parts from the common tokens at 300 and keeps a boundary at 256; its donor's own state is at 384, past that.
    Req first{std::vector<uint32_t>(common.begin(), common.begin() + 300), 20};
    const std::vector<uint32_t> apart = prompt_of(11, 120, v);
    first.prompt.insert(first.prompt.end(), apart.begin(), apart.end());
    // The second is the common tokens whole, a boundary at 512; the request under test continues it from 520.
    const Req second{common, 20}, filler{prompt_of(40, 200, v), 20};
    Req next{std::vector<uint32_t>(common.begin(), common.begin() + 520), 20};
    const std::vector<uint32_t> tail = prompt_of(12, 100, v);
    next.prompt.insert(next.prompt.end(), tail.begin(), tail.end());
    size_t reused = 0;
    Reply got;
    server::Scheduler::Stats before, after;
    {
        auto model = make(2048, 16);
        server::Scheduler sched(*model, tok, 3, 64, 0, false, (size_t)1 << 30);
        std::thread runner([&] { sched.run(); });
        try {
            drain(*sched.submit(first.prompt, params_of(first), std::numeric_limits<size_t>::max(), 256));
            const auto h = sched.submit(second.prompt, params_of(second), std::numeric_limits<size_t>::max(), 512);
            drain(*h);
            within_a_minute([&] { return sched.stats().boundaries == 2; }, what + ": the two boundaries kept");
            // A job of other ids for the second conversation's request supersedes that request's donor, and the next donor made takes its place: its rows are gone, its boundary stays.
            sched.follow(h, prompt_of(41, 256, v), true);
            within_a_minute([&] { return sched.stats().reprefills == 1; }, what + ": the job that supersedes the second conversation's donor");
            drain(*sched.submit(filler.prompt, params_of(filler)));
            before = sched.stats();
            const auto f = sched.submit(next.prompt, params_of(next));
            got = drain(*f);
            reused = f->reused();
            after = sched.stats();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    auto fresh = make(2048, 16);
    same(serve(*fresh, tok, 3, {{next}})[0], got, what + ", the request's reply");
    require(before.donors == 3 && before.boundaries >= 2 && reused == 256 && after.boundary_hits == before.boundary_hits + 1,
            what + ": reused " + std::to_string(reused) + " tokens with " + std::to_string(after.boundary_hits - before.boundary_hits) + " boundaries forked, " + std::to_string(before.donors) + " donors and " +
                std::to_string(before.boundaries) + " boundaries held before, against 256 from one boundary");
    std::cout << "server-resume: " << what << ": reused " << reused << " tokens from the boundary at 256\n";
}

// A state read alone from disk keeps the host copy whose rows it is for (Scheduler::start_read), on the hybrid model: a 720-token conversation in a host tier of exactly its size, whole on disk, with an older state at 256.
// A request agreeing with it for 384 tokens can use only that state; with no room for it beside the copy the first 256 tokens are read whole, and with room the boundary stays in memory and nothing is read.
void state_read_keeps_its_rows(const gguf::GGUFModel& mixed, bool spare) {
    const std::string what = std::string("a state read alone from disk, the host tier ") + (spare ? "with room for it beside the copy holding its rows" : "full of the copy holding its rows");
    const uint32_t v = (uint32_t)kHybrid.vocab;
    const bpe::Tokenizer tok(mixed);
    const Make make = on(mixed, [] { return cpus(1); }, 3, 6);
    DiskRoot disk(spare ? "state-read-spare" : "state-read-full");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    options.idle = std::chrono::seconds(1);
    const Req t1{prompt_of(5, 700, v), 20}, small{prompt_of(9, 500, v), 20};
    Req next{std::vector<uint32_t>(t1.prompt.begin(), t1.prompt.begin() + 384), 20};
    const std::vector<uint32_t> tail = prompt_of(12, 40, v);
    next.prompt.insert(next.prompt.end(), tail.begin(), tail.end());
    size_t reused = 0;
    Reply got;
    server::Scheduler::Stats written, taken, after;
    {
        auto model = make(1024, 16);
        // The conversation's donor keeps its state at 640, so its host copy is 640 rows and a state.
        const size_t cap = model->host_bytes(640) + (spare ? model->host_bytes(256, false) : 0);
        server::Scheduler sched(*model, tok, 2, 64, 0, false, cap, nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            drain(*sched.submit(t1.prompt, params_of(t1), std::numeric_limits<size_t>::max(), 256));
            within_disk_wait([&] { return sched.stats().disk_states >= 2 && !sched.stats().disk_in_flight; }, what + ": the conversation and its boundary written while idle");
            written = sched.stats();
            // Another conversation takes the devices, so the first leaves for host memory, where its boundary, on disk, makes room for it unless there is room for both.
            drain(*sched.submit(small.prompt, params_of(small)));
            taken = sched.stats();
            const auto h = sched.submit(next.prompt, params_of(next));
            got = drain(*h);
            reused = h->reused();
            after = sched.stats();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    auto fresh = make(1024, 16);
    same(serve(*fresh, tok, 2, {{next}})[0], got, what + ", the request's reply");
    const std::string seen = "reused " + std::to_string(reused) + " tokens, " + std::to_string(after.disk_hits) + " read from disk, " + std::to_string(after.boundary_hits) + " boundaries and " + std::to_string(after.host_hits) +
                             " host copies used, " + std::to_string(after.disk_refused) + " reads refused; before the request " + std::to_string(taken.host_donors) + " host copies and " + std::to_string(taken.boundaries) + " boundaries";
    require(written.boundaries == 1 && taken.host_donors == 1 && taken.boundaries == (spare ? 1u : 0u), what + ": " + seen + ", against one host copy and " + (spare ? "its boundary kept" : "no boundary") + " before the request");
    require(reused == 256 && after.disk_hits == (spare ? 0u : 1u) && !after.disk_refused && after.boundary_hits == (spare ? 1u : 0u) && after.host_hits == 1,
            what + ": " + seen + ", against 256 reused from " + (spare ? "the boundary in memory over the copy's rows" : "the 256 tokens read whole from disk"));
    std::cout << "server-resume: " << what << ": " << seen << "\n";
}

// What leaves memory with no file is counted once where it is released (Stats::lost_before_written), on the hybrid model beside a disk tier that finishes no write while the case runs.
// A boundary's state dropped for a copy's room and then a donor refused the room of a copy in use, or, the host having no memory, a donor whose copy fails.
void lost_restore_points(const gguf::GGUFModel& mixed, bool no_memory) {
    const std::string what = std::string("restore points released with no file") + (no_memory ? ", the host with no memory for a copy" : "");
    const uint32_t v = (uint32_t)kHybrid.vocab;
    const bpe::Tokenizer tok(mixed);
    // Short of memory from the start in that arm: an idle round before the other request would otherwise take slabs (Scheduler::grow_host) that the copy then finds idle.
    std::atomic<bool> short_of{no_memory};
    const auto free = [&]() -> std::optional<size_t> { return short_of.load() ? 0 : std::numeric_limits<size_t>::max() / 2; };
    const Make make = on(mixed, [] { return cpus(1); }, 3, 6, 0, 0, false, 1, free);
    DiskRoot disk(no_memory ? "lost-no-memory" : "lost");
    // No idle writes, and a write ahead that pauses three seconds after its first chunk, so no file is whole while the case runs.
    server::DiskOptions options = disk.options(uint64_t(1) << 30, std::chrono::milliseconds(3000));
    options.idle = std::chrono::hours(1);
    const Req t1{prompt_of(5, 700, v), 20}, small{prompt_of(9, 500, v), 20};
    Req t2;
    size_t reused = 0;
    server::Scheduler::Stats first, taken, after;
    {
        auto model = make(1024, 16);
        // A host tier of exactly the first conversation's copy, 640 rows and a state.
        server::Scheduler sched(*model, tok, 2, 64, 0, false, model->host_bytes(640), nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            // With no memory to come the first conversation keeps no boundary, whose slab its copy would otherwise take.
            const auto h1 = sched.submit(t1.prompt, params_of(t1), std::numeric_limits<size_t>::max(), no_memory ? 0 : 256);
            t2.prompt = t1.prompt;
            for (uint32_t id : ids_of(drain(*h1))) t2.prompt.push_back(id);
            const std::vector<uint32_t> more = prompt_of(6, 30, v);
            t2.prompt.insert(t2.prompt.end(), more.begin(), more.end());
            t2.cap = 20;
            if (!no_memory) within_a_minute([&] { return sched.stats().boundaries == 1; }, what + ": the first conversation's boundary kept");
            first = sched.stats();
            // Another conversation takes the devices: the first one's copy takes the boundary's room in host memory, or is not made at all.
            drain(*sched.submit(small.prompt, params_of(small)));
            taken = sched.stats();
            if (!no_memory) {
                // The first conversation comes back and is promoted, so the other's donor, leaving the devices for it, is refused the room of a copy in use.
                const auto h2 = sched.submit(t2.prompt, params_of(t2));
                drain(*h2);
                reused = h2->reused();
            }
            after = sched.stats();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    const std::string seen = std::to_string(first.lost_before_written) + " lost before the other conversation, " + std::to_string(taken.lost_before_written) + " after it with " + std::to_string(taken.boundaries) + " boundaries and " +
                             std::to_string(taken.host_donors) + " host copies held, " + std::to_string(after.lost_before_written) + " at the end, " + std::to_string(reused) + " tokens reused by the follow-up, " +
                             std::to_string(after.disk_entries) + " files on disk";
    if (no_memory)
        require(!first.lost_before_written && !first.boundaries && taken.lost_before_written == 1 && !taken.host_donors && !after.disk_entries, what + ": " + seen + ", against 1 lost, the donor whose copy failed");
    else
        require(!first.lost_before_written && taken.lost_before_written == 1 && !taken.boundaries && taken.host_donors == 1 && after.lost_before_written == 2 && reused == 640 && after.host_donors == 1 && !after.disk_entries,
                what + ": " + seen + ", against 1 lost with the boundary, then 2 with the donor refused room, and 640 reused");
    std::cout << "server-resume: " << what << ": " << seen << "\n";
}

} // namespace

int main(int argc, char** argv) {
    const std::string only = argc > 1 ? argv[1] : "";
    if (!only.empty() && only != "cpu" && only != "cpu-resume" && only != "cpu-cache" && only != "device") {
        std::fprintf(stderr, "usage: llmx-server-resume-test [cpu|cpu-resume|cpu-cache|device]\n");
        return 2;
    }
    try {
        if (only != "device") {
            // The CPU half is two groups of about equal time, the cases up to disk_faults and those from disk_cap_base on; each builds its own models and directories.
            const bool resume_group = only != "cpu-cache";
            const bool cache_group = only != "cpu-resume";
            const gguf::GGUFModel weights = served(kCpu);
            const bpe::Tokenizer tok(weights);
            const Make one = on(weights, [] { return cpus(1); });
            const uint32_t vocab = (uint32_t)kCpu.vocab;
            const gguf::GGUFModel mixed = served_hybrid(kHybrid);
            if (resume_group) {
            // First, while the process has no threads a fork would lose.
            disk_stop_twice(one, tok, vocab);
            three_uncapped(one, tok, vocab, "three uncapped requests");
            prefilling_victim(one, tok, vocab);
            follow_up(one, tok, vocab);
            follow_up_as_cli(one, tok, vocab, 200, kBlock, "a follow-up turn against its prompt on a fresh model");
            three_uncapped(on(weights, [] { return cpus(2); }), tok, vocab, "a two-CPU layer split");
            const gguf::GGUFModel deep = served(kSplit);
            for (size_t stages = 2; stages <= 3; ++stages) cancelled_in_flight(deep, tok, vocab, stages);
            for (size_t stages = 1; stages <= 3; stages += 2) stopped_in_flight(deep, tok, vocab, stages);
            cancelled_while_paused(one, tok, vocab);
            take_back(one, tok, vocab);
            turns_at_edge(one, tok, vocab, "turns at the pool's edge");
            turns_keep_others(one, tok, vocab, "a kept conversation beside turns at the pool's edge", 40, true);
            turns_keep_others(one, tok, vocab, "a kept conversation beside turns of a long and a short request", 500);
            turn_receiver_leaves(one, tok, vocab);
            arrives_during_turns(one, tok, vocab);
            for (const bool memory : {true, false}) {
                turns_need_host_memory(weights, tok, vocab, false, memory);
                turns_need_host_memory(mixed, bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, true, memory);
            }
            take_back_follow_up(one, tok, vocab);
            partial_eviction(one, tok, vocab);
            fork_within_class(one, tok, vocab);
            cancel_while_paused_donor(one, tok, vocab);
            resumed_short_of_room(one, tok, vocab);
            copy_over_pending(weights, tok, vocab);
            refused_evicts_nothing(one, tok, vocab);
            reuse_question_by_hashes();
            pair_memo();
            openings();
            waiting_round_cost(one, tok, vocab);
            paused_outside_queue(weights, tok, vocab);
            growth_before_admission(one, tok, vocab);
            stall_holds_room(one, tok, vocab);
            stalled_beside_prompt(deep, tok, vocab);
            cancelled_short_donor(one, tok, vocab);
            continued_by_age(one, tok, vocab, "a reply continued past the limit");
            continued_by_age(on(mixed, [] { return cpus(1); }, 3, 2), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, "a reply continued past the limit on a hybrid model");
            hybrid(mixed, bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab);
            hybrid_checkpoints(mixed, bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab);
            turns_at_edge(on(mixed, [] { return cpus(1); }, 3, 1), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, "turns at the pool's edge on a hybrid model");
            // Three state slots for two sequences: the tier has a slab for states beside the three copies.
            turns_keep_others(on(mixed, [] { return cpus(1); }, 3, 3), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, "a kept conversation beside turns at the pool's edge on a hybrid model", 40, false, 4);
            for (size_t devices = 1; devices <= 2; ++devices)
                message_boundaries(on(mixed, [devices] { return cpus(devices); }, 3, 3), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab,
                                   "message boundaries on " + std::to_string(devices) + " CPU" + (devices > 1 ? "s" : ""));
            for (const bool reads : {true, false}) boundary_faults(mixed, bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, reads);
            edit_after_regenerate(on(mixed, [] { return cpus(1); }, 3, 3), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab);
            edit_tail_of_message(on(mixed, [] { return cpus(1); }, 3, 3), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab);
            message_past_stable(on(mixed, [] { return cpus(1); }, 3, 3), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab);
            {
                const Make one_seat = on(mixed, [] { return cpus(1); }, 1, 3);
                const bpe::Tokenizer words(mixed);
                parted_from_job(one_seat, words, (uint32_t)kHybrid.vocab);
                for (const Paused how : {Paused::gives, Paused::stays, Paused::early}) parted_from_paused_job(on(mixed, [&] { return cpus(1); }, how == Paused::gives ? 2 : 3, how == Paused::gives ? 4 : 5), words, (uint32_t)kHybrid.vocab, how);
                states_leave_the_only_copy(one_seat, words, (uint32_t)kHybrid.vocab);
                starts_past_the_states_room(one_seat, words, (uint32_t)kHybrid.vocab);
                start_comes_back(one_seat, words, (uint32_t)kHybrid.vocab);
                for (const bool edit : {false, true}) cheapest_state_goes(one_seat, words, (uint32_t)kHybrid.vocab, edit);
                others_told_apart(one_seat, words, (uint32_t)kHybrid.vocab);
                running_start_stays(on(mixed, [] { return cpus(1); }, 2, 4), words, (uint32_t)kHybrid.vocab);
                pushed_start_stays(on(mixed, [] { return cpus(1); }, 2, 4), words, (uint32_t)kHybrid.vocab);
                forked_start_stays(on(mixed, [] { return cpus(1); }, 2, 4), words, (uint32_t)kHybrid.vocab);
                for (const bool free : {true, false}) states_written_when_lost(one_seat, words, (uint32_t)kHybrid.vocab, free);
            }
            tail_boundary_goes_first(on(mixed, [] { return cpus(1); }, 3, 3), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab);
            state_beside_jobs(on(mixed, [] { return cpus(1); }, 4, 1), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, 1, true);
            state_beside_jobs(on(mixed, [] { return cpus(1); }, 4, 2), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, 2, false);
            {
                // The model the edit is checked against runs on a device of its own.
                const auto held = std::make_shared<HeldBeside>();
                held->set_threads(1);
                bool first = true;
                state_beside_jobs(on(mixed, [&] { return std::exchange(first, false) ? std::vector<backend::BackendPtr>{held} : cpus(1); }, 4, 1), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, 1, true, [held] { held->let(); });
            }
            checkpoint_without_slot(on(mixed, [] { return cpus(1); }, 4, 1), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab);
            for (const size_t jobs : {size_t(1), size_t(2)}) copy_beside_jobs(on(mixed, [] { return cpus(1); }, 4, jobs), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, jobs, false);
            copy_beside_jobs(on(mixed, [] { return cpus(1); }, 4, 2), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, 1, true);
            slot_given_in_a_throw(on(mixed, [] { return cpus(1); }, 4, 1), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab);
            state_finds_its_slot(on(mixed, [] { return cpus(1); }, 4, 2), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, true, 0);
            state_finds_its_slot(on(mixed, [] { return cpus(1); }, 4, 1), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, false, 0);
            for (const size_t states : {size_t(1), size_t(2)}) state_finds_its_slot(on(mixed, [] { return cpus(1); }, 4, 2), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, true, states);
            started_jobs_stand(on(weights, [] { return cpus(1); }), tok, vocab);
            for (size_t devices = 1; devices <= 2; ++devices) disk_demotion(on(weights, [devices] { return cpus(devices); }), tok, vocab, devices);
            disk_superseded(one, tok, vocab);
            for (const size_t copies : {size_t(4), size_t(1)}) disk_never_blocks(one, tok, vocab, copies);
            for (size_t devices = 1; devices <= 2; ++devices) {
                const std::string on_cpus = std::to_string(devices) + " CPU" + (devices > 1 ? "s" : "");
                DiskRoot bounds_disk("boundaries");
                message_boundaries(on(mixed, [devices] { return cpus(devices); }, 3, 3), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab,
                                   "message boundaries read back from disk on " + on_cpus, 3 * devices * ((size_t)64 << 20), bounds_disk.options(uint64_t(1) << 30));
                if (devices == 1) {
                    DiskRoot whole_disk("boundaries-whole");
                    message_boundaries(on(mixed, [] { return cpus(1); }, 3, 3), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab,
                                       "message boundaries beside a disk tier, none thinned, on " + on_cpus, (size_t)1 << 30, whole_disk.options(uint64_t(1) << 30), 6);
                }
                disk_restore(on(weights, [devices] { return cpus(devices); }), tok, vocab, devices, "a conversation read back from disk on " + on_cpus);
                disk_restore(on(mixed, [devices] { return cpus(devices); }, 3, 2), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, devices,
                             "a hybrid conversation read back from disk on " + on_cpus);
            }
            recorder_rule(weights, tok, vocab, 2);
            recorder_rule(weights, tok, vocab, 1);
            disk_read_waits(one, tok, vocab);
            disk_read_bound(one, tok, vocab, false);
            disk_read_bound(on(weights, [] {
                auto paced = std::make_shared<PacedRows>();
                paced->set_threads(1);
                return std::vector<backend::BackendPtr>{paced};
            }), tok, vocab, true);
            disk_stop_making(one, tok, vocab);
            disk_flush(one, tok, vocab);
            disk_stop_digest(one, tok);
            disk_increment(one, tok, vocab, "disk writes of what changed");
            disk_increment(on(mixed, [] { return cpus(1); }, 3, 3), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, "disk writes of what changed, a model keeping a state");
            disk_faults(one, tok, vocab, "files lost between two servers");
            disk_faults(on(mixed, [] { return cpus(1); }, 3, 3), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, "files lost between two servers, a model keeping a state");
            }
            if (cache_group) {
            disk_cap_base(one, tok, vocab);
            disk_kept(one, tok, vocab);
            disk_kept(one, tok, vocab, (size_t)1 << 16);
            for (const Streamed fault : {Streamed::whole, Streamed::corrupt, Streamed::cancelled, Streamed::stopped, Streamed::device_fails, Streamed::shared, Streamed::partial, Streamed::group,
                                          Streamed::setup_fails})
                restart_without_host_memory(weights, tok, vocab, fault);
            for (const size_t jobs : {size_t(1), size_t(2)}) stream_beside_jobs(on(mixed, [] { return cpus(1); }, 4, jobs), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, jobs);
            stream_end_seen(weights, tok, vocab);
            for (const JobRead arm : {JobRead::paced, JobRead::held, JobRead::held_group, JobRead::shared, JobRead::seat, JobRead::same_round}) job_read_gives_room(weights, tok, vocab, arm);
            for (const GrowthRead arm : {GrowthRead::job, GrowthRead::queued, GrowthRead::beside, GrowthRead::pausing}) read_gives_growth_room(weights, tok, vocab, arm);
            for (const bool never : {false, true}) held_copy_gives_growth_room(weights, tok, vocab, never);
            job_waits_for_stalled_reply(weights, tok, vocab);
            disk_kept(one, tok, vocab, 4 * ((size_t)64 << 20), (size_t)1 << 16);
            disk_age(one, tok, vocab);
            disk_age_memory(one, tok, vocab);
            disk_age_copy(one, tok, vocab);
            disk_age_files(one, tok, vocab);
            disk_age_restart(one, tok, vocab);
            disk_idle_past(one, tok, vocab);
            host_growth(weights, tok, vocab);
            host_growth_one_step(weights);
            host_growth_refused(weights);
            host_growth_unlocked(weights, tok, vocab);
            host_pool_pressure(weights, tok, vocab);
            host_pool_shortest_copy();
            for (const Behind arm : {Behind::read, Behind::no_memory, Behind::at_once, Behind::views}) boundary_is_not_a_history(mixed, arm);
            shorter_boundary_with_rows(mixed);
            for (const bool spare : {true, false}) state_read_keeps_its_rows(mixed, spare);
            for (const bool no_memory : {false, true}) lost_restore_points(mixed, no_memory);
            for (bool lone : {false, true}) {
                stop_keeps_job(lone ? weights : mixed, lone ? vocab : (uint32_t)kHybrid.vocab, lone);
                stop_keeps_request(lone ? weights : mixed, lone ? vocab : (uint32_t)kHybrid.vocab, lone);
            }
            for (const Take arm : {Take::follow, Take::one_seat, Take::in_flight, Take::first_leaves, Take::edited, Take::unrelated}) {
                request_takes_job(one, tok, vocab, arm, "");
                request_takes_job(on(mixed, [] { return cpus(1); }, 3, 3), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, arm, ", a model keeping a state");
            }
            request_takes_job(on(mixed, [] { return cpus(1); }, 3, 1), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, Take::one_slot, ", a model keeping a state");
            job_holds_its_ids(one, tok, vocab, "a job given ids a donor holds whole");
            job_between_turns(one, tok, vocab);
            stalled_alone(one, tok, vocab, 2048, false, "a lone request stalled by its own reply's job");
            stalled_alone(on(mixed, [] { return cpus(1); }, 3, 3), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, 2048, false, "a lone request stalled by its own reply's job, a model keeping a state");
            stalled_alone(one, tok, vocab, 3840, true, "two requests stalled by their replies' jobs");
            job_holds_its_ids(on(mixed, [] { return cpus(1); }, 3, 3), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, "a job given ids a donor holds whole, a model keeping a state");
            proof_leaves_the_only_copy(one, tok, vocab);
            proof_leaves_the_only_copy(on(mixed, [] { return cpus(1); }, 1, 3), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, true);
            for (const Plant plant : {Plant::none, Plant::first, Plant::last, Plant::cancel})
                disk_adopt_proved(one, tok, vocab, 1, plant, std::string("another build's entries adopted and proved") + (plant == Plant::first ? ", a byte planted in the first block" : plant == Plant::last ? ", a byte planted in the last block" : plant == Plant::cancel ? ", the client leaving between the comparisons" : ""));
            for (const Plant plant : {Plant::none, Plant::last, Plant::state})
                disk_adopt_proved(on(mixed, [] { return cpus(1); }, 3, 3), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, 2, plant, std::string("another build's entries adopted and proved, a model keeping a state") + (plant == Plant::last ? ", a byte planted in the last block" : plant == Plant::state ? ", a byte planted in the state" : ""));
            disk_adopt_proved(on(mixed, [] { return cpus(1); }, 3, 3), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, 1, Plant::none, "another build's entries of one turn, a model keeping a state");
            {
                const auto armed = std::make_shared<std::atomic<bool>>(false);
                const Make failing = on(mixed, [armed] {
                    auto b = std::make_shared<FailsShared>();
                    b->set_threads(1);
                    b->armed = armed;
                    return std::vector<backend::BackendPtr>{b};
                }, 3, 3);
                disk_adopt_proved(failing, bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, 2, Plant::fault, "another build's entries adopted, a model keeping a state, a pass over the restored rows failing beside a reply", 600, 200, 0, nullptr, [&] { armed->store(true); });
                require(!armed->load(), "no pass of both requests followed the proof's first block");
            }
            {
                // The device whose stage records on its own thread fails its next three copies off host memory, so a proof that restores again meets them again and then goes on.
                std::vector<std::shared_ptr<FailingCopies>> last;   // of each model made: the first build's, the proving server's and a fresh one
                const Make failing = on(mixed, [&] {
                    std::vector<backend::BackendPtr> b;
                    for (size_t d = 0; d < 2; ++d) {
                        last.push_back(std::make_shared<FailingCopies>());
                        last.back()->set_threads(1);
                        last.back()->device = true;
                        b.push_back(last.back());
                    }
                    last.erase(last.end() - 2);
                    return b;
                }, 3, 3);
                disk_adopt_proved(failing, bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, 2, Plant::none, "another build's entries adopted and proved over two devices, a model keeping a state");
                last.clear();
                disk_adopt_proved(failing, bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, 2, Plant::copy, "another build's entries adopted, a model keeping a state, the copies of its restore failing", 600, 200, 0, nullptr, [&] {
                    std::lock_guard<std::mutex> lock(last[1]->m);
                    last[1]->fail_writes = 3;
                });
                require(last[1]->fail_writes == 2, "a restore that failed under a proof was made again: " + std::to_string(last[1]->fail_writes) + " of 3 planted failures left, against 2");
            }
            {
                const Make one_slot = on(mixed, [] { return cpus(1); }, 3, 1);
                disk_adopt_proved(on(mixed, [] { return cpus(1); }, 3, 3), bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, 2, Plant::none, "another build's entries adopted and proved by a server of one checkpoint slot", 600, 200, 0, &one_slot);
            }
            for (size_t devices = 1; devices <= 2; ++devices)
                host_tier(mixed, bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, devices, 1, HostFault::none,
                          "a hybrid model's donors in host memory on " + std::to_string(devices) + " CPU" + (devices > 1 ? "s" : ""));
            promotion_after_write_back(mixed, bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, true);
            arrival_beside_idle_write(mixed, bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, true);
            host_tier(mixed, bpe::Tokenizer(mixed), (uint32_t)kHybrid.vocab, 1, 1, HostFault::promotion, "a hybrid model's donors in host memory, a promotion failing");
            // The job reads 128 rows in passes of 16, so it can be cancelled at each of the seven boundaries before its last pass.
            writing_growth(one, tok, vocab);
            job_beside_decode(weights, tok, vocab, true);
            job_beside_decode(weights, tok, vocab, false);
            job_forks_running(weights, tok, vocab);
            for (size_t devices = 1; devices <= 2; ++devices)
                host_tier(weights, tok, vocab, devices, 0, HostFault::none, "donors in host memory on " + std::to_string(devices) + " CPU" + (devices > 1 ? "s" : ""));
            host_tier(weights, tok, vocab, 1, 0, HostFault::write_back, "donors in host memory, a write-back failing");
            host_tier(weights, tok, vocab, 1, 0, HostFault::promotion, "donors in host memory, a promotion failing");
            // The copies on the stages' threads of a split over two devices: a promotion failing there is the history gone, read again from the start (a review ruling of 2026-10-29).
            host_tier(weights, tok, vocab, 2, 0, HostFault::none, "donors in host memory on two devices' threads", 1, true);
            host_tier(weights, tok, vocab, 2, 0, HostFault::write_back, "donors in host memory on two devices' threads, a write-back failing", 1, true);
            host_tier(weights, tok, vocab, 2, 0, HostFault::promotion, "donors in host memory on two devices' threads, a promotion failing", 1, true);
            promotion_after_write_back(weights, tok, vocab, false);
            arrival_beside_idle_write(weights, tok, vocab, false);
            owed_write_in_flight(weights, tok, vocab);
            owed_write_first(weights, tok, vocab);
            failed_promotion(one, tok, vocab);
            next_candidate(weights, tok, vocab);
            cut_ranked_out(one, tok, vocab);
            for (const bool shared : {false, true}) count_keeps_writing(one, tok, vocab, shared);
            trims_finished_donor(one, tok, vocab);
            keeps_paused_donor(one, tok, vocab);
            trim_stops_write(one, tok, vocab);
            // Over tensor groups of two CPUs (docs/TENSOR-SPLIT.md, step 2), each reply against its run alone on one group, since a group gives its own bits: pauses, take-backs, forks and donors in host memory, each member's storage copied on its own.
            const Make group = on(weights, [] { return cpus(2); }, 8, 0, 0, 0, false, 2);
            three_uncapped(group, tok, vocab, "three uncapped requests on a group of two CPUs");
            three_uncapped(on(weights, [] { return cpus(4); }, 8, 0, 0, 0, false, 2), tok, vocab, "three uncapped requests on two stages of groups of two CPUs");
            take_back(group, tok, vocab);
            follow_up_as_cli(group, tok, vocab, 200, kBlock, "a follow-up turn on a group of two CPUs against its prompt on a fresh model");
            host_tier(weights, tok, vocab, 2, 0, HostFault::none, "donors in host memory on a group of two CPUs", 2);
            // A hybrid model over a group of two CPUs, each member keeping the state of its own heads under the shared slot ids: pauses, a fork at a checkpoint, a state kept and taken back, and a donor's state copied to host memory and back.
            {
                const gguf::GGUFModel even = served_hybrid(kHybridEven);
                const bpe::Tokenizer even_tok(even);
                const uint32_t v = (uint32_t)kHybridEven.vocab;
                no_donors(alone_then_together(on(even, [] { return cpus(2); }, 3, 0, 0, 0, false, 2), even_tok, 1024, 0, 3, {},
                                              {{prompt_of(1, 40, v)}, {prompt_of(2, 9, v)}, {prompt_of(3, 23, v)}}, "a hybrid model's three uncapped requests on a group of two CPUs"),
                          "a hybrid model's three uncapped requests on a group of two CPUs");
                const Make kept = on(even, [] { return cpus(2); }, 3, 3, 0, 0, false, 2);
                auto model = kept(1024, 0);
                server::Scheduler::Stats stats;
                const Req a{prompt_of(5, 300, v), 40};
                const std::vector<Reply> r = serve(*model, even_tok, 1, {{a}, {a}}, &stats);
                same(r[0], r[1], "a hybrid model's repeated prompt on a group of two CPUs");
                require(stats.prefix_tokens == 2 * kBlock, "a hybrid model's repeated prompt on a group of two CPUs reused " + std::to_string(stats.prefix_tokens) + " tokens");
                take_back(kept, even_tok, v);
                host_tier(even, even_tok, v, 2, 1, HostFault::none, "a hybrid model's donors in host memory on a group of two CPUs", 2);
            }
            superseded_donor(one, tok, vocab);
            one_copy_per_conversation(one, tok, vocab);
            job_promotes_at_idle(one, tok, vocab);
            conversations_that_came_back(one, tok, vocab);
            waiting_holders_pinned(one, tok, vocab);
            count_gives_up_superseded(one, tok, vocab);
            renewed_copy_current(one, tok, vocab);
            for (const When w : {When::idle, When::writing, When::at_once}) {
                const std::string when = w == When::writing ? " while it is written" : w == When::at_once ? " and answered at once" : "";
                reprefilled(one, tok, vocab, 0, w, "a reply read again" + when);
                reprefilled(on(weights, [] { return cpus(2); }), tok, vocab, 0, w, "a reply read again over a two-CPU split" + when);
                if (w == When::idle) {
                    reprefilled(on(weights, [] { return cpus(2); }), tok, vocab, 0, w, "a reply read again over a two-CPU split with two passes in flight", false, 2);
                }
                const bpe::Tokenizer mixed_tok(mixed);
                const Make kept = on(mixed, [] { return cpus(1); }, 3, 3);
                for (size_t k = 0; k <= (w == When::idle ? 7u : 0u); ++k)
                    reprefilled(kept, mixed_tok, (uint32_t)kHybrid.vocab, k, w,
                                "a hybrid model's reply read again" + when + (k ? ", cancelled after pass " + std::to_string(k) : std::string()));
                if (w == When::idle) reprefilled(kept, mixed_tok, (uint32_t)kHybrid.vocab, 3, w, "a hybrid model's reply read again beside a request that fits", true);
                reprefilled(on(mixed, [] { return cpus(2); }, 3, 3), mixed_tok, (uint32_t)kHybrid.vocab, 0, w, "a hybrid model's reply read again over a two-CPU split" + when);
            }
            }
            std::printf("server-resume: CPU cases pass (%s)\n", only.empty() ? "cpu" : only.c_str());
        }
        if (only != "cpu") {
            backend::BackendPtr device;
#if LLMX_HAS_BACKEND_VULKAN
            try { device = backend::make_backend("vulkan:0"); } catch (const std::exception&) {}
#endif
            if (device) {
                device.reset();
                const gguf::GGUFModel weights = served(kDevice);
                const bpe::Tokenizer tok(weights);
                const Make on_device = on(weights, [] { return std::vector<backend::BackendPtr>{backend::make_backend("vulkan:0")}; });
                device_classes(on_device, tok, (uint32_t)kDevice.vocab);
                // 500 and 630 tokens take the same tile split, so the follow-up forks the first prompt's seven whole blocks of 64.
                follow_up_as_cli(on_device, tok, (uint32_t)kDevice.vocab, 500, 448, "on a device, a follow-up turn against its prompt on a fresh model");
                other_split_as_cli(on_device, tok, (uint32_t)kDevice.vocab);
                // 500 and 630 tokens take the same tile split, so the next turn's path is the kept turn's, and the copies the proof compares are a device's, done only once waited for.
                for (const Plant plant : {Plant::none, Plant::first})
                    disk_adopt_proved(on_device, tok, (uint32_t)kDevice.vocab, 1, plant, std::string("on a device, another build's entries adopted and proved") + (plant == Plant::first ? ", a byte planted in the first block" : ""), 500, 110, 448);
                std::printf("server-resume: device cases pass\n");
            } else {
                std::printf("server-resume: no Vulkan device, device cases skipped\n");
                if (only == "device") return 77;
            }
        }
        std::cout << "server-resume: " << checks << " checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "server-resume: " << error.what() << '\n';
        return 1;
    }
}
