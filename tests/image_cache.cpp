// An image's identity in every tier of the server's cache (docs/VISION.md, section 5), and its encode in pieces (section 10), through the scheduler over a tiny hybrid model (docs/TESTS.md).
// Each reply is held to the same request's reply on a fresh model, bit for bit.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "server_harness.hpp"

namespace {

// The hybrid model with rope sections [2, 1, 1]: its four rotated pairs take an image row's start, row, column and start; with `mtp`, an MTP block after its layers.
gguf::GGUFModel image_hybrid(bool mtp = false, int interval = 2) {
    HybridShape shape = kHybrid;
    shape.interval = interval;
    gguf::GGUFModel m = served_hybrid(shape, mtp);
    for (auto& kv : m.kv)
        if (kv.first == "qwen35.rope.dimension_sections")
            for (size_t i = 0; i < kv.second.arr.size(); ++i) kv.second.arr[i].i = i == 0 ? 2 : i < 3 ? 1 : 0;
    return m;
}

// An image of `h` by `w` rows from row `first`, its rows and digest made from `seed`, so two seeds are two images of one grid.
infer::MediaRun image(size_t first, uint32_t h, uint32_t w, uint8_t seed) {
    infer::MediaRun run;
    run.first = first;
    run.rows = size_t(h) * w;
    run.grid_h = h;
    run.grid_w = w;
    std::vector<float> rows(run.rows * (size_t)kHybrid.embd);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = float(int((i * 13 + seed * 31) % 23) - 11) / 16.0f;
    run.encoded = std::make_shared<const std::vector<float>>(std::move(rows));
    for (size_t i = 0; i < run.digest.size(); ++i) run.digest[i] = uint8_t(seed * 7 + i);
    return run;
}

const uint32_t kVocab = (uint32_t)kHybrid.vocab;

// A prompt of `before` text ids, an image, then `after` text ids, the image's rows holding id 0.
Req with_image(uint32_t first, size_t before, uint32_t h, uint32_t w, size_t after, uint8_t seed, int cap) {
    Req r;
    r.prompt = prompt_of(first, before, kVocab);
    r.images = {image(before, h, w, seed)};
    r.prompt.insert(r.prompt.end(), size_t(h) * w, 0u);
    const std::vector<uint32_t> tail = prompt_of(first + 1, after, kVocab);
    r.prompt.insert(r.prompt.end(), tail.begin(), tail.end());
    r.cap = cap;
    return r;
}

// The follow-up turn of `first`: its prompt, its reply and 30 more ids, with its images.
Req follow(const Make& make, const bpe::Tokenizer& tok, const Req& first, uint32_t seed) {
    auto model = make(1024, 0);
    Req f = first;
    const Reply reply = serve(*model, tok, 3, {{first}})[0];
    for (const auto& t : reply) f.prompt.push_back(t.id);
    const std::vector<uint32_t> more = prompt_of(seed, 30, kVocab);
    f.prompt.insert(f.prompt.end(), more.begin(), more.end());
    f.cap = 32;
    return f;
}

// `r` after the `setup` requests forks `forked` tokens and gives its reply on a fresh model.
void as_on_fresh(const Make& make, const bpe::Tokenizer& tok, const std::vector<Req>& setup, const Req& r, size_t forked, const std::string& what) {
    auto fresh = make(1024, 0);
    const Reply alone = serve(*fresh, tok, 3, {{r}})[0];
    std::vector<std::vector<Req>> waves;
    for (const Req& s : setup) waves.push_back({s});
    waves.push_back({r});
    auto model = make(1024, 0);
    server::Scheduler::Stats stats;
    same(alone, serve(*model, tok, 3, waves, &stats).back(), what);
    require(stats.prefix_tokens == forked, what + ": " + std::to_string(stats.prefix_tokens) + " tokens reused, against " + std::to_string(forked));
}

// A follow-up turn of the same image forks the first turn's checkpoint at 256 tokens, past its image and inside one, and the same turn with another image of the same grid and pad ids at that place forks nothing.
void follow_ups(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok) {
    const Make kept = on(weights, [] { return cpus(1); }, 3, 3);
    const Req past = with_image(5, 100, 6, 5, 170, 1, 40), inside = with_image(7, 240, 6, 5, 30, 2, 40);
    as_on_fresh(kept, tok, {past}, follow(kept, tok, past, 6), 2 * kBlock, "a follow-up past an image");
    const Req again = follow(kept, tok, inside, 8);
    as_on_fresh(kept, tok, {inside}, again, 2 * kBlock, "a follow-up forking inside an image");
    Req other = again;
    other.images = {image(240, 6, 5, 3)};
    as_on_fresh(kept, tok, {inside}, other, 0, "a follow-up with another image of the same grid at the same place");
}

// Three uncapped requests with images on a pool too small for them: paused and resumed, each recomputing its image's rows from what gives them again, each with its reply alone.
void paused(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok) {
    const Make make = on(weights, [] { return cpus(1); }, 3, 0);
    const std::vector<Req> reqs = {with_image(1, 20, 4, 4, 10, 4, 0), with_image(2, 5, 3, 5, 4, 5, 0), with_image(3, 12, 5, 3, 6, 6, 0)};
    std::vector<Reply> alone;
    for (const Req& r : reqs) {
        auto model = make(1024, 0);
        alone.push_back(serve(*model, tok, 3, {{r}})[0]);
    }
    auto model = make(1024, 0);
    server::Scheduler::Stats stats;
    const std::vector<Reply> together = serve(*model, tok, 3, {reqs}, &stats);
    require(stats.pauses >= 1 && stats.recomputed > 0, "requests with images on a small pool: " + std::to_string(stats.pauses) + " pauses, " + std::to_string(stats.recomputed) + " rows recomputed");
    for (size_t i = 0; i < reqs.size(); ++i) same(alone[i], together[i], "a paused request with an image, " + std::to_string(i));
}

// Two conversations with images and their follow-ups, the second evicting the first's donor to host memory: each follow-up is promoted from the host tier, forks 256 tokens and gives its reply alone.
void host_tier(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok) {
    const Make make = on(weights, [] { return cpus(1); }, 3, 3);
    const Req a = with_image(5, 240, 6, 5, 30, 7, 40), b = with_image(9, 100, 4, 6, 176, 8, 40);
    const Req fa = follow(make, tok, a, 6), fb = follow(make, tok, b, 10);
    std::vector<Reply> alone;
    for (const Req& r : {a, b, fa, fb}) {
        auto model = make(512, 0);
        alone.push_back(serve(*model, tok, 3, {{r}})[0]);
    }
    auto model = make(512, 0);
    server::Scheduler::Stats stats;
    const std::vector<Reply> got = serve(*model, tok, 3, {{a}, {b}, {fa}, {fb}}, &stats, 0, (size_t)1 << 30);
    for (size_t i = 0; i < got.size(); ++i) same(alone[i], got[i], "the host tier with images, request " + std::to_string(i));
    require(stats.host_hits == 2 && stats.prefix_tokens == 4 * kBlock,
            "the host tier with images: " + std::to_string(stats.host_hits) + " promotions and " + std::to_string(stats.prefix_tokens) + " tokens reused, against 2 and " + std::to_string(4 * kBlock));
}

// A host tier for one sequence of `model` whose copies' room holds four copies' slabs and a MiB for the images' last rows they keep (ImageTail), the states' room beside it (server::host_state_share).
size_t four_copies(const infer::Model& model) {
    return 4 * ((size_t)64 << 20) + ((size_t)1 << 20) + server::state_slots_bytes(model.checkpoint_slots(), 1, model.host_bytes(model.kv_block_tokens(), false));
}

// Six conversations with images demoted to disk, the first's asked for again: its history is read back from disk, given its images by the request, forked at 256 tokens and gives the reply it gives on a fresh model.
void disk_tier(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok) {
    const Make make = on(weights, [] { return cpus(1); }, 3, 3);
    DiskRoot disk("image");
    auto model = make(2048, 16);
    std::vector<Req> turns;
    std::vector<Reply> replies;
    Req again;
    Reply got;
    size_t reused = 0;
    server::Scheduler::Stats stats;
    {
        server::Scheduler sched(*model, tok, 1, 64, 0, false, four_copies(*model), nullptr, 0, false, disk.options(uint64_t(1) << 30));
        std::thread runner([&] { sched.run(); });
        const auto submit = [&](const Req& r) {
            return sched.submit(r.prompt, params_of(r), std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), {}, images_of(r));
        };
        try {
            for (uint32_t k = 0; k < 6; ++k) turns.push_back(with_image(30 + k, 240, 6, 5, 30, uint8_t(20 + k), 20));
            for (size_t k = 0; k < turns.size(); ++k) {
                replies.push_back(drain(*submit(turns[k])));
                const size_t written = (k >= 4 ? k - 3 : 0) * 2;
                within_disk_wait([&] { return sched.stats().disk_entries == written; }, "images on disk: " + std::to_string(written) + " entries after turn " + std::to_string(k));
            }
            again = turns[0];
            for (const auto& t : replies[0]) again.prompt.push_back(t.id);
            const std::vector<uint32_t> more = prompt_of(50, 30, kVocab);
            again.prompt.insert(again.prompt.end(), more.begin(), more.end());
            again.cap = 32;
            const auto h = submit(again);
            got = drain(*h);
            reused = h->reused();
            stats = sched.stats();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
    require(reused == 2 * kBlock && stats.disk_hits == 1, "a history with an image from disk: " + std::to_string(reused) + " tokens reused and " + std::to_string(stats.disk_hits) +
                                                              " entries read, against " + std::to_string(2 * kBlock) + " and 1");
    auto fresh = make(2048, 16);
    same(serve(*fresh, tok, 1, {{again}})[0], got, "a history with an image from disk, its follow-up");
}

// Two devices whose copies to and from host memory take 50 ms on their stages' threads, the second in `failing`.
std::vector<backend::BackendPtr> late_copies(std::shared_ptr<FailingCopies>& failing) {
    std::vector<backend::BackendPtr> b;
    for (size_t d = 0; d < 2; ++d) {
        failing = std::make_shared<FailingCopies>();
        failing->set_threads(1);
        failing->device = true;
        failing->late = std::chrono::milliseconds(50);
        b.push_back(failing);
    }
    return b;
}

// Two conversations with an image take turns on a pool of one's length over two devices, whose copies out of host memory fail on a stage's thread (Scheduler::history_failed).
// Each follow-up loses the history it took back and reads it again with its image, and every reply is its reply on a fresh model.
void lost_restore(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok) {
    std::shared_ptr<FailingCopies> failing;
    const Make make = on(weights, [&] { return late_copies(failing); }, 3, 3);
    const Req a = with_image(5, 240, 6, 5, 30, 7, 40), b = with_image(9, 100, 4, 6, 176, 8, 40);
    const Req fa = follow(make, tok, a, 6), fb = follow(make, tok, b, 10);
    const std::vector<Req> reqs = {a, b, fa, fb};
    std::vector<Reply> alone;
    for (const Req& r : reqs) {
        auto model = make(512, 0);
        alone.push_back(serve(*model, tok, 3, {{r}})[0]);
    }
    auto model = make(512, 0);
    failing->fail_write = true;
    server::Scheduler::Stats stats;
    const std::vector<Reply> got = serve(*model, tok, 3, {{a}, {b}, {fa}, {fb}}, &stats, 0, (size_t)1 << 30);
    require(stats.host_hits == 2 && stats.recomputed >= 4 * kBlock,
            "two failed restores with images: " + std::to_string(stats.host_hits) + " promotions and " + std::to_string(stats.recomputed) + " rows read again, against 2 and " + std::to_string(4 * kBlock) + " at least");
    for (size_t i = 0; i < got.size(); ++i) same(alone[i], got[i], "failed restores with images, request " + std::to_string(i));
}

// Another build's history with an image in its first block, taken back to be proved: a byte planted in its last state fails the proof, or the copy to its fork fails (Cache::unprove).
// The request reads its prompt again with its image, and it and its follow-up give their replies on a fresh model.
enum class Lost { proof, copy };
void lost_proof(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, Lost lost) {
    const std::string what = lost == Lost::proof ? "a failed proof with an image" : "a proof with an image whose restore fails";
    std::shared_ptr<FailingCopies> failing;
    const Make make = on(weights, [&] {
        failing = std::make_shared<FailingCopies>();
        failing->set_threads(1);
        return std::vector<backend::BackendPtr>{failing};
    }, 3, 3);
    DiskRoot disk("image-proof");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    options.idle = std::chrono::seconds(1);
    options.build = server::build_facts();
    options.build->numerics = std::string(64, 'a');
    // `run` with a scheduler over a new model, its requests sent with their images.
    using Ask = std::function<std::shared_ptr<server::Request>(const Req&)>;
    const auto with_server = [&](const std::function<void(server::Scheduler&, const Ask&)>& run) {
        auto model = make(2048, 16);
        server::Scheduler sched(*model, tok, 1, 64, 0, false, four_copies(*model), nullptr, 0, false, options);
        std::thread runner([&] { sched.run(); });
        try {
            run(sched, [&](const Req& r) { return sched.submit(r.prompt, params_of(r), std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), {}, images_of(r)); });
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    };
    const auto go_on = [](Req& r, const Reply& reply, uint32_t seed) {
        for (const auto& t : reply) r.prompt.push_back(t.id);
        const std::vector<uint32_t> more = prompt_of(seed, 200, kVocab);
        r.prompt.insert(r.prompt.end(), more.begin(), more.end());
    };
    Req turn = with_image(31, 100, 6, 5, 470, 9, 20);
    std::vector<std::filesystem::path> first;   // the first turn's files, whose state the proof starts from
    with_server([&](server::Scheduler& sched, const Ask& ask) {
        for (const uint32_t seed : {32u, 33u}) {
            const size_t before = disk.files(".kv").size();
            go_on(turn, drain(*ask(turn)), seed);
            within_disk_wait([&] { return disk.files(".kv").size() > before && !sched.stats().disk_in_flight; }, what + ": a turn's files written");
            if (first.empty()) first = disk.files(".kv");
        }
    });
    const std::vector<std::filesystem::path> files = disk.files(".kv");
    if (lost == Lost::proof)
        for (const auto& f : files)
            if (std::find(first.begin(), first.end(), f) == first.end()) plant_byte(f, true);
    options.build->numerics = std::string(64, 'b');
    options.adopt_proved = true;
    Req next = turn;
    std::vector<Reply> got;
    with_server([&](server::Scheduler& sched, const Ask& ask) {
        within_disk_wait([&] { return sched.stats().disk_unproved == files.size(); }, what + ": the other build's files adopted unproved");
        failing->fail_write = lost == Lost::copy;
        const auto h = ask(turn);
        got.push_back(drain(*h));
        failing->fail_write = false;
        const server::Scheduler::Stats s = sched.stats();
        require(!h->reused() && !s.disk_proved && (lost == Lost::proof) == (s.disk_disproved > 0),
                what + ": " + std::to_string(h->reused()) + " tokens reused, " + std::to_string(s.disk_proved) + " files proved and " + std::to_string(s.disk_disproved) + " deleted");
        go_on(next, got[0], 34);
        const auto n = ask(next);
        got.push_back(drain(*n));
        require(n->reused() > 0, what + ": the turn after it reused nothing");
    });
    size_t i = 0;
    for (const Req& r : {turn, next}) {
        auto fresh = make(2048, 16);
        same(serve(*fresh, tok, 1, {{r}})[0], got[i], what + (i ? ", the turn after" : ", its request"));
        ++i;
    }
}

// An image whose encode fails beside another request with an image, the pieces on the first of two stages' threads: its beginning, a piece or taking its rows throws, or its rows are too few (Cache::encode_piece).
// Its request alone ends with the error, its rows never asked for after a failed piece and once where that throws, and the other reply is its reply alone.
enum class Bad { begin, piece, size, rows };
void encode_fails(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, Bad bad) {
    const std::string what = std::string("an image whose ") + (bad == Bad::begin ? "encode does not begin" : bad == Bad::piece ? "piece fails" : bad == Bad::size ? "rows are too few" : "rows fail");
    const Req lost = with_image(2, 3, 3, 3, 6, 14, 16), beside = with_image(5, 40, 4, 4, 20, 9, 60);
    const Make make = on(weights, [] {
        const auto devices = hooked(2, true);
        return std::vector<backend::BackendPtr>(devices.begin(), devices.end());
    }, 3, 0);
    auto fresh = make(1024, 0);
    const Reply alone = serve(*fresh, tok, 2, {{beside}})[0];
    std::atomic<size_t> asked{0};
    server::Scheduler::Images images = images_of(lost);
    for (auto& run : images.runs) run.encoded.reset();
    images.encode = [&asked, bad, whole = images.encode](size_t i) {
        if (bad == Bad::begin) throw std::runtime_error("planted");
        server::ImageSteps s = whole(i);
        s.pieces = 2;
        if (bad == Bad::piece) s.piece = [] { throw std::runtime_error("planted"); };
        s.rows = [&asked, bad, rows = s.rows]() -> std::shared_ptr<const std::vector<float>> {
            ++asked;
            if (bad == Bad::rows) throw std::runtime_error("planted");
            return bad == Bad::size ? std::make_shared<const std::vector<float>>(3, 0.0f) : rows();
        };
        return s;
    };
    auto model = make(1024, 0);
    server::Scheduler sched(*model, tok, 2, 64);
    const auto submit = [&](const Req& r, server::Scheduler::Images with) {
        return sched.submit(r.prompt, params_of(r), std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), {}, std::move(with));
    };
    const auto b = submit(beside, images_of(beside)), h = submit(lost, std::move(images));
    std::thread runner([&] { sched.run(); });
    Reply got;
    size_t given = 0;
    try {
        given = collect(*h, true).size();
        got = collect(*b);
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    require(h->finish() == "error" && h->error().find("an image's encode failed") == 0 && !given, what + ": its request ended with " + h->finish() + " " + h->error() + " after " + std::to_string(given) + " tokens");
    require(b->finish() == "length", what + ": the request beside it ended with " + b->finish() + " " + b->error());
    same(alone, got, what + ": the request beside it");
    const size_t asks = bad == Bad::size || bad == Bad::rows;
    require(asked == asks, what + ": its rows were asked for " + std::to_string(asked.load()) + " times, against " + std::to_string(asks));
}

// An image the model refuses as its request is admitted, beside a reply under way and after a kept turn: its request alone ends with the error.
// The reply goes on to its text alone, and the kept turn's follow-up still reuses its rows and gives its reply alone.
void refused_beside(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok) {
    const std::string what = "an image refused beside a reply";
    const Make make = on(weights, [] { return cpus(1); }, 4, 4);
    const Req kept = with_image(5, 100, 6, 5, 170, 1, 40), after = follow(make, tok, kept, 6), beside = with_image(5, 40, 4, 4, 20, 9, 60);
    Req bad = with_image(2, 3, 3, 3, 6, 14, 16);
    bad.images[0].grid_w = 4;   // its rows do not fill its grid, which the submit does not check
    std::vector<Reply> alone;
    for (const Req& r : {beside, after}) {
        auto fresh = make(2048, 0);
        alone.push_back(serve(*fresh, tok, 3, {{r}})[0]);
    }
    auto model = make(2048, 0);
    server::Scheduler sched(*model, tok, 3, 64);
    const auto submit = [&](const Req& r) {
        return sched.submit(r.prompt, params_of(r), std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), {}, images_of(r));
    };
    std::atomic<bool> replying{false}, sent{false}, went_on{false}, over{false};
    size_t passes = 0;
    std::shared_ptr<server::Request> h;
    sched.on_retire = [&](const server::Scheduler::Retired&) {
        if (sent) went_on = went_on || !h->finish().empty();
        else if (replying && ++passes == 8) h = submit(bad), sent = true;
    };
    std::thread runner([&] {
        sched.run();
        over = true;
    });
    Reply got, next;
    std::shared_ptr<server::Request> b, f;
    try {
        drain(*submit(kept));
        replying = true;
        b = submit(beside);
        within_a_minute([&] { return over || (sent && !h->finish().empty()); }, what + ": its request never ended");
        if (over) {
            // A scheduler whose loop left by a throw holds requests nobody ends, so nothing here waits for them.
            std::fprintf(stderr, "image-cache: FAIL %s: the scheduler's loop ended (%s), and with it the server\n", what.c_str(), sched.failure().c_str());
            std::_Exit(1);
        }
        got = drain(*b);
        f = submit(after);
        next = drain(*f);
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    require(h->finish() == "error" && h->error().find("do not fill its grid") != std::string::npos, what + ": its request ended with " + h->finish() + " " + h->error());
    require(went_on, what + ": no pass of the reply came after the refusal");
    same(alone[0], got, what + ": the reply");
    require(f->reused() == 2 * kBlock, what + ": the kept turn's follow-up reused " + std::to_string(f->reused()) + " tokens, against " + std::to_string(2 * kBlock));
    same(alone[1], next, what + ": the kept turn's follow-up");
}

// A follow-up whose restore fails on a stage's thread and a prompt with an image in one pass: the pass is abandoned, and the prompt that goes on is read again with its image (Scheduler::leave_flight).
// Both are sent as the turn before them ends, so one round admits both, and each reply is its reply on a fresh model.
void shared_pass_lost(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, const std::string& kind) {
    const std::string what = "a pass abandoned beside a prompt with an image" + kind;
    std::shared_ptr<FailingCopies> failing;
    const Make make = on(weights, [&] { return late_copies(failing); }, 4, 4);
    const Req first = with_image(5, 100, 6, 5, 130, 7, 4), last{prompt_of(9, 500, kVocab), 8};
    const Req lost = follow(make, tok, first, 6), beside = with_image(2, 3, 3, 3, 6, 14, 16);
    std::vector<Reply> alone;
    for (const Req& r : {lost, beside}) {
        auto model = make(1024, 0);
        alone.push_back(serve(*model, tok, 3, {{r}})[0]);
    }
    auto model = make(5 * kBlock, 0);
    server::Scheduler sched(*model, tok, 3, 64, 0, false, (size_t)1 << 30);
    const auto submit = [&](const Req& r, server::Scheduler::Images images) {
        return sched.submit(r.prompt, params_of(r), std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), {}, std::move(images));
    };
    std::atomic<size_t> encodes{0};
    std::shared_ptr<server::Request> h, b;
    std::atomic<bool> sent{false};
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        if (sent || t.from[0] + t.rows[0] != last.prompt.size() + (size_t)last.cap - 1) return;
        server::Scheduler::Images images = images_of(beside);
        images.encode = [&encodes, whole = images.encode](size_t i) { return ++encodes, whole(i); };
        h = submit(lost, images_of(lost));
        b = submit(beside, std::move(images));
        sent = true;
    };
    std::thread runner([&] { sched.run(); });
    std::vector<Reply> got;
    try {
        drain(*submit(first, images_of(first)));
        failing->fail_write = true;
        drain(*submit(last, {}));
        within_a_minute([&] { return sent.load(); }, what + ": the two requests sent");
        got = {drain(*h), drain(*b)};
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    same(alone[0], got[0], what + ": the follow-up");
    same(alone[1], got[1], what + ": the prompt beside it");
    require(encodes == 1, what + ": its image was encoded " + std::to_string(encodes.load()) + " times after it was given, against 1");
}

// A CPU backend of 16 decode columns, so verifies of drafts fit a pass.
struct Wide : backend::CpuBackend {
    Wide() { set_threads(1); }
    size_t decode_columns() const override { return 16; }
};

// Requests with images drafting with lookup and with the embedded drafter give each reply its reply without drafts, drafts fed: lookup drafts no image row, and the drafter's rows take their positions after the image.
void drafts(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok) {
    const std::vector<Req> reqs = {with_image(1, 40, 4, 4, 20, 9, 48), with_image(2, 10, 3, 5, 30, 10, 48)};
    const Make plain = on(weights, [] { return cpus(1); }, 3, 0);
    const Make drafting = on(weights, [] { return std::vector<backend::BackendPtr>{std::make_shared<Wide>()}; }, 3, 0, 3, 9, true);
    std::vector<Reply> alone;
    for (const Req& r : reqs) {
        auto model = plain(1024, 0);
        alone.push_back(serve(*model, tok, 2, {{r}})[0]);
    }
    for (const bool embedded : {false, true}) {
        auto model = drafting(1024, 0);
        std::unique_ptr<infer::spec::Proposer> proposer;
        if (embedded) proposer = std::make_unique<infer::spec::Embedded>(*model);
        else proposer = std::make_unique<infer::spec::Lookup>();
        server::Scheduler::Stats stats;
        const std::vector<Reply> got = serve(*model, tok, 2, {reqs}, &stats, 0, 0, proposer.get(), 8);
        const std::string what = std::string(embedded ? "the embedded drafter" : "lookup") + " beside images";
        size_t fed = 0;
        for (size_t d : stats.drafted) fed += d;
        require(!embedded || fed > 0, what + ": no draft fed");
        for (size_t i = 0; i < reqs.size(); ++i) same(alone[i], got[i], what + ", request " + std::to_string(i));
    }
}


// An image's encode in `steps` pieces, each counted with the passes retired before it, its steps' life watched: the rows those of r's image, which the request does not hold.
struct Encodes {
    std::atomic<size_t> steps{0}, passes{0};
    std::atomic<int> alive{0};
    std::chrono::milliseconds pause{0};
    std::mutex m;
    std::vector<size_t> at;  // the passes retired as each piece began
    std::function<void(size_t)> on_step;   // called as piece k, counted from 1, begins, on the scheduler's thread; set before the submit
};
server::Scheduler::Images stepped(const Req& r, size_t steps, const std::shared_ptr<Encodes>& seen) {
    server::Scheduler::Images images;
    images.runs = r.images;
    for (auto& run : images.runs) run.encoded.reset();
    const auto rows = r.images.at(0).encoded;
    images.encode = [rows, steps, seen](size_t) {
        struct Life {
            std::shared_ptr<Encodes> seen;
            ~Life() {
                if (seen) --seen->alive;
            }
        };
        ++seen->alive;
        auto life = std::make_shared<Life>();
        life->seen = seen;
        auto left = std::make_shared<std::atomic<size_t>>(steps);
        return server::ImageSteps{[seen, life, left] {
                                      const size_t k = ++seen->steps;
                                      if (seen->on_step) seen->on_step(k);
                                      {
                                          std::lock_guard<std::mutex> lk(seen->m);
                                          seen->at.push_back(seen->passes.load());
                                      }
                                      std::this_thread::sleep_for(seen->pause);
                                      --*left;
                                  },
                                  [rows, left]() -> std::shared_ptr<const std::vector<float>> { return left->load() ? nullptr : rows; }, steps};
    };
    return images;
}

// A follow-up turn that forks the first turn's history inside its image encodes nothing: the rows past the fork, those of the image's last block, are kept from the first turn's encode.
// Its reply is its reply on a fresh model; a follow-up with another image of the same grid at that place forks nothing and encodes its image.
void reused_inside(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok) {
    const Make kept = on(weights, [] { return cpus(1); }, 3, 3);
    const Req inside = with_image(7, 240, 6, 5, 30, 2, 40);
    const Req again = follow(kept, tok, inside, 8);
    Req other = again;
    other.images = {image(240, 6, 5, 3)};
    for (const Req* r : std::vector<const Req*>{&again, &other}) {
        auto fresh = kept(1024, 0);
        const Reply alone = serve(*fresh, tok, 3, {{*r}})[0];
        auto model = kept(1024, 0);
        server::Scheduler sched(*model, tok, 3, 64);
        std::thread runner([&] { sched.run(); });
        const auto submit = [&](const Req& q, server::Scheduler::Images images) {
            return sched.submit(q.prompt, params_of(q), std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), {}, std::move(images));
        };
        const bool same_image = r == &again;
        const std::string what = same_image ? "a follow-up forking inside its image" : "a follow-up with another image where the first turn's was";
        try {
            auto first = std::make_shared<Encodes>(), next = std::make_shared<Encodes>();
            drain(*submit(inside, stepped(inside, 2, first)));
            const auto h = submit(*r, stepped(*r, 2, next));
            same(alone, drain(*h), what);
            require(first->steps == 2, what + ": the first turn's image ran " + std::to_string(first->steps.load()) + " pieces, against 2");
            require(h->reused() == (same_image ? 2 * kBlock : 0), what + ": " + std::to_string(h->reused()) + " tokens reused");
            require(next->steps == (same_image ? 0u : 2u), what + ": its image ran " + std::to_string(next->steps.load()) + " pieces, against " + (same_image ? "none" : "2"));
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
}

// A follow-up whose first turn's history went to host memory forks the copy inside its image and encodes nothing, the image's last rows going with the copy.
// With no host tier the history leaves with nothing kept and the follow-up encodes its image again; each reply is its reply on a fresh model.
void reused_evicted(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok) {
    const Make make = on(weights, [] { return cpus(1); }, 3, 3);
    const Req a = with_image(5, 240, 6, 5, 30, 7, 40), b = with_image(9, 100, 4, 6, 176, 8, 40);
    const Req fa = follow(make, tok, a, 6);
    auto fresh = make(512, 0);
    const Reply alone = serve(*fresh, tok, 3, {{fa}})[0];
    for (const size_t host : {size_t(1) << 30, size_t(0)}) {
        const std::string what = host ? "a follow-up of a history in host memory" : "a follow-up of a history evicted with no copy";
        auto model = make(512, 0);
        server::Scheduler sched(*model, tok, 3, 64, 0, false, host);
        std::thread runner([&] { sched.run(); });
        const auto submit = [&](const Req& q, server::Scheduler::Images images) {
            return sched.submit(q.prompt, params_of(q), std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), {}, std::move(images));
        };
        try {
            auto first = std::make_shared<Encodes>(), other = std::make_shared<Encodes>(), next = std::make_shared<Encodes>();
            drain(*submit(a, stepped(a, 2, first)));
            drain(*submit(b, stepped(b, 2, other)));
            const auto h = submit(fa, stepped(fa, 2, next));
            same(alone, drain(*h), what);
            const server::Scheduler::Stats stats = sched.stats();
            require(stats.host_hits == (host ? 1u : 0u), what + ": " + std::to_string(stats.host_hits) + " promotions");
            require(h->reused() == (host ? 2 * kBlock : 0), what + ": " + std::to_string(h->reused()) + " tokens reused");
            require(next->steps == (host ? 0u : 2u), what + ": its image ran " + std::to_string(next->steps.load()) + " pieces, against " + (host ? "none" : "2"));
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
    }
}

// A prompt of 20 ids, then for each of `seeds` that picture of `h` by 5 rows and 7 more ids, for a reply of 12 tokens; `first` begins its text, so two prompts share no block.
Req with_pictures(uint32_t first, const std::vector<uint8_t>& seeds, uint32_t h = 6) {
    Req r;
    r.prompt = prompt_of(first, 20, kVocab);
    r.cap = 12;
    for (const uint8_t seed : seeds) {
        r.images.push_back(image(r.prompt.size(), h, 5, seed));
        r.prompt.insert(r.prompt.end(), r.images.back().rows, 0u);
        const std::vector<uint32_t> tail = prompt_of(first + 1, 7, kVocab);
        r.prompt.insert(r.prompt.end(), tail.begin(), tail.end());
    }
    return r;
}

// Requests in waves, each wave sent together, with `host` bytes of host memory: every image's encode counted against `encodes`, every reply its reply on a fresh model whose every picture is encoded, and the host tier within its limit.
void encoded_once(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, size_t host, const std::vector<std::vector<Req>>& waves, size_t encodes, const std::string& what) {
    const Make make = on(weights, [] { return cpus(1); }, 3, 3);
    std::atomic<size_t> ran{0};
    auto model = make(1024, 0);
    server::Scheduler sched(*model, tok, 3, 64, 0, false, host);
    const auto send = [&](const std::vector<Req>& wave) {
        std::vector<std::shared_ptr<server::Request>> sent;
        for (const Req& r : wave) {
            server::Scheduler::Images images = images_of(r);
            for (auto& run : images.runs) run.encoded.reset();
            images.encode = [&ran, whole = images.encode](size_t i) { return ++ran, whole(i); };
            sent.push_back(sched.submit(r.prompt, params_of(r), std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), {}, std::move(images)));
        }
        return sent;
    };
    // The first wave is sent before the scheduler runs, so one round admits it whole.
    auto sent = send(waves[0]);
    std::thread runner([&] { sched.run(); });
    std::vector<std::vector<Reply>> got;
    size_t held = 0;
    try {
        for (size_t w = 0; w < waves.size(); ++w) {
            if (w) sent = send(waves[w]);
            got.emplace_back();
            for (const auto& h : sent) got.back().push_back(drain(*h));
            held = std::max(held, (size_t)sched.stats().host_bytes);
        }
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    for (size_t w = 0; w < waves.size(); ++w)
        for (size_t i = 0; i < waves[w].size(); ++i) {
            // A fresh model for each request, whose equal pictures are told apart by their digests, so each is encoded.
            Req apart = waves[w][i];
            for (size_t k = 0; k < apart.images.size(); ++k) apart.images[k].digest[31] = uint8_t(200 + k);
            auto fresh = make(1024, 0);
            same(serve(*fresh, tok, 3, {{apart}})[0], got[w][i], what + ", request " + std::to_string(i) + " of wave " + std::to_string(w));
        }
    require(ran == encodes, what + ": " + std::to_string(ran.load()) + " encodes, against " + std::to_string(encodes));
    require(held <= host, what + ": " + std::to_string(held) + " bytes of host memory held, against a limit of " + std::to_string(host));
}

// The same picture twice in one request, in two requests sent together and in a later one that shares no history is encoded once; without a host tier only the later request encodes it again.
// Another picture of the same grid is encoded, and a tier with room for one picture's rows gives it to a newer picture unless it was used again.
void pictures_once(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok) {
    const size_t tier = size_t(1) << 30, one = 30 * (size_t)kHybrid.embd * sizeof(float);
    const Req twice = with_pictures(5, {1, 1}), a = with_pictures(7, {1}), b = with_pictures(9, {1}), other = with_pictures(11, {2}), both = with_pictures(13, {1, 2, 1});
    for (const size_t host : {size_t(0), tier}) {
        const std::string with = host ? ", with a host tier" : ", without a host tier";
        encoded_once(weights, tok, host, {{twice}}, 1, "one picture twice in a request" + with);
        encoded_once(weights, tok, host, {{a, b}}, 1, "two requests with one picture together" + with);
        encoded_once(weights, tok, host, {{both}}, 2, "two pictures, the first twice" + with);
        encoded_once(weights, tok, host, {{a}, {b}}, host ? 1 : 2, "a later request with the same picture" + with);
        encoded_once(weights, tok, host, {{a}, {other}}, 2, "a later request with another picture" + with);
    }
    encoded_once(weights, tok, one + one / 2, {{a}, {other}, {a}}, 3, "a host tier with room for one picture");
    encoded_once(weights, tok, one + one / 2, {{a}, {b}, {other}, {a}}, 2, "a host tier with room for one picture, used again before another came");
    // Two pictures fit, the first used again; a third as large as both is refused, and the second, which it could take but not fit into, stays.
    encoded_once(weights, tok, 2 * one + one / 2, {{a}, {b}, {other}, {with_pictures(15, {3}, 12)}, {with_pictures(17, {2})}}, 3, "a picture too large for the room it may take");
}

// Two requests with one picture sent together and a later one, the picture's first encode spoilt by an expert ring's fault, which comes in its piece (`at` 0) or as its rows are asked for the `at`th time (issue 3251).
// The spoilt rows reach no request and are not kept, so every reply is its reply alone and the picture is encoded twice in all.
void picture_spoilt(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, size_t at) {
    const std::string what = "a picture's encode spoilt " + (at ? "as its rows are asked for, time " + std::to_string(at) : std::string("in its piece"));
    const std::vector<Req> reqs = {with_pictures(7, {1}), with_pictures(9, {1}), with_pictures(15, {1})};
    const auto device = std::make_shared<Faulted<backend::CpuBackend>>();
    device->set_threads(1);
    auto model = on(weights, [&] { return std::vector<backend::BackendPtr>{device}; }, 3, 3)(1024, 0);
    std::atomic<size_t> ran{0};
    server::Scheduler sched(*model, tok, 3, 64, 0, false, size_t(1) << 30);
    const auto send = [&](const Req& r) {
        server::Scheduler::Images images = images_of(r);
        for (auto& run : images.runs) run.encoded.reset();
        images.encode = [&ran, device, at, whole = images.encode](size_t i) {
            server::ImageSteps steps = whole(i);
            if (ran++) return steps;
            std::vector<float> bad(*steps.rows());
            for (float& v : bad) v = -v;
            if (!at) steps.piece = [device] { device->stands = 1; };
            steps.rows = [device, at, asked = size_t(0), rows = std::make_shared<const std::vector<float>>(std::move(bad))]() mutable -> std::shared_ptr<const std::vector<float>> {
                if (++asked < at) return nullptr;
                if (at) device->stands = 1;
                return rows;
            };
            return steps;
        };
        return sched.submit(r.prompt, params_of(r), std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), {}, std::move(images));
    };
    std::vector<Reply> got;
    const auto a = send(reqs[0]), b = send(reqs[1]);
    {
        Running runner(sched);
        got.push_back(collect(*a));
        got.push_back(collect(*b));
        got.push_back(collect(*send(reqs[2])));
        sched.stop();
        runner.join();
    }
    require(device->faults() == 1 && !device->stands, what + ": " + std::to_string(device->faults()) + " faults were met, against 1");
    for (size_t i = 0; i < reqs.size(); ++i) {
        auto fresh = on(weights, [] { return cpus(1); }, 3, 3)(1024, 0);
        same(serve(*fresh, tok, 3, {{reqs[i]}})[0], got[i], what + ", request " + std::to_string(i));
    }
    require(ran == 2, what + ": " + std::to_string(ran.load()) + " encodes, against 2");
}

// Beside a reply an image's six pieces, each longer than the chunk budget, meet one a replies' pass (encode_pieces), so with one pass in flight no more than two begin between two retirements while the reply has passes to come.
// A request cancelled mid-encode ends it at a piece boundary, freeing the encoder for the next image.
void pieces(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok) {
    const Make make = on(weights, [] { return cpus(1); }, 3, 0);
    Req text;
    text.prompt = prompt_of(40, 30, kVocab);
    text.cap = 200;
    const Req img = with_image(3, 20, 4, 4, 10, 11, 20), next = with_image(4, 8, 3, 3, 5, 12, 12);
    std::vector<Reply> alone;
    for (const Req& r : {text, img, next}) {
        auto model = make(1024, 0);
        alone.push_back(serve(*model, tok, 3, {{r}})[0]);
    }
    auto model = make(1024, 0);
    server::Scheduler sched(*model, tok, 3, 64);
    auto seen = std::make_shared<Encodes>();
    seen->pause = std::chrono::milliseconds((long long)(1000 / server::kReplyTokensPerSecond) + 75);
    std::atomic<const server::Request*> replying{nullptr};
    std::atomic<size_t> reply_last{0};
    sched.on_retire = [&](const server::Scheduler::Retired& done) {
        const size_t n = ++seen->passes;
        if (std::find(done.requests.begin(), done.requests.end(), replying.load()) != done.requests.end()) reply_last = n;
    };
    std::thread runner;
    const auto submit = [&](const Req& r, server::Scheduler::Images images) {
        return sched.submit(r.prompt, params_of(r), std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), {}, std::move(images));
    };
    try {
        const auto t = submit(text, images_of(text)), i = submit(img, stepped(img, 6, seen));
        replying = t.get();
        runner = std::thread([&] { sched.run(); });
        same(alone[0], drain(*t), "a reply beside an image's encode");
        same(alone[1], drain(*i), "a request whose image encodes in pieces beside a reply");
        require(seen->steps == 6 && seen->alive == 0, "an image's six pieces: " + std::to_string(seen->steps.load()) + " run, " + std::to_string(seen->alive.load()) + " encodes alive");
        std::map<size_t, size_t> between;
        for (const size_t n : seen->at)
            if (n < reply_last) ++between[n];
        // One check whatever the passes the pieces fell between, and all six beside the reply, so none goes unread.
        size_t beside = 0, most = 0;
        for (const auto& b : between) beside += b.second, most = std::max(most, b.second);
        require(beside == 6 && most <= 2, std::to_string(beside) + " of an image's six pieces began beside a reply, at most " + std::to_string(most) + " between two retirements, against six and two");

        auto slow = std::make_shared<Encodes>();
        slow->pause = std::chrono::milliseconds(2);
        const auto c = submit(img, stepped(img, 100000, slow));
        within_a_minute([&] { return slow->steps.load() >= 3; }, "a long encode's first pieces");
        c->cancel();
        within_a_minute([&] { return slow->alive.load() == 0; }, "a cancelled request's encode ended");
        collect(*c);
        require(c->finish() == "cancel", "a request cancelled mid-encode ended with " + c->finish());
        require(slow->steps < 100000, "a cancelled request's encode ran to its end");
        auto after = std::make_shared<Encodes>();
        same(alone[2], drain(*submit(next, stepped(next, 4, after))), "an image after a cancelled encode");
        require(after->steps == 4 && after->alive == 0, "the image after a cancelled encode: " + std::to_string(after->steps.load()) + " pieces");
    } catch (...) {
        sched.stop();
        if (runner.joinable()) runner.join();
        throw;
    }
    sched.stop();
    runner.join();
}

// A prompt that keeps two states beside another request's image: read in one pass while that image encodes and also as its rows come due, and cut at its states only in a pass that holds the image's rows (Scheduler::form).
void states_beside_image(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok) {
    const Make make = on(weights, [] { return cpus(1); }, 3, 3);
    Req text;
    text.prompt = prompt_of(50, 700, kVocab);
    text.cap = 8;
    Req lead;
    lead.prompt = prompt_of(60, 700, kVocab);
    lead.cap = 1;
    struct Case {
        size_t step, after;   // the piece of four at which the text arrives, and the ids after the image, by which the shorter of the two prompts goes first
        bool led;             // another text arrives at that piece and this one once the first is read, when the image is encoded and its rows are due
        bool shared;          // the text's first rows run beside the image's
        const char* what;
    };
    for (const Case& c : {Case{2, 900, false, false, "a prompt during an image's encode"}, Case{4, 900, true, false, "a prompt ahead of an image's rows"}, Case{4, 40, false, true, "a prompt beside an image's rows"}}) {
        const Req img = with_image(3, 8, 3, 3, c.after, 11, 8);
        std::vector<Reply> alone;
        for (const Req& r : {text, img}) {
            auto model = make(2048, 1024);
            alone.push_back(serve(*model, tok, 3, {{r}})[0]);
        }
        auto model = make(2048, 1024);
        server::Scheduler sched(*model, tok, 3, 64, 0, false, (size_t)1 << 30);
        auto seen = std::make_shared<Encodes>();
        std::shared_ptr<server::Request> t, first;
        size_t passes = 0;
        bool shared = false;
        seen->on_step = [&](size_t k) {
            if (k == c.step) (c.led ? first : t) = sched.submit((c.led ? lead : text).prompt, params_of(c.led ? lead : text), 600, 300);
        };
        sched.on_retire = [&](const server::Scheduler::Retired& done) {
            if (first && !t) t = sched.submit(text.prompt, params_of(text), 600, 300);
            for (size_t e = 0; e < done.requests.size(); ++e)
                if (t && done.requests[e] == t.get() && done.from[e] < text.prompt.size()) ++passes, shared = shared || done.requests.size() > 1;
        };
        const auto i = sched.submit(img.prompt, params_of(img), std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), {}, stepped(img, 4, seen));
        std::thread runner([&] { sched.run(); });
        try {
            same(alone[1], drain(*i), std::string(c.what) + ", the image's reply");
            require(t != nullptr, std::string(c.what) + ": the text never arrived");
            same(alone[0], drain(*t), std::string(c.what) + ", the text's reply");
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        require(shared == c.shared && (passes == 1) == !c.shared, std::string(c.what) + ": read in " + std::to_string(passes) + " passes, " + (shared ? "" : "not ") + "beside the image's request");
    }
}

// A reply beside another request's image encode: on two devices whose second stage records on its own thread, the encode's pieces take no hold that stops the stages.
// Both replies are their replies alone; holds are counted, not times, and how many pieces a replies' pass meets is the price rule's (server-passes, encode_pieces).
void no_hold(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok) {
    const Make make = on(weights, [] {
        std::vector<backend::BackendPtr> v;
        for (const auto& h : hooked(2, true)) v.push_back(h);
        return v;
    }, 3, 0);
    Req text;
    text.prompt = prompt_of(40, 30, kVocab);
    text.cap = 200;
    const Req img = with_image(3, 20, 4, 4, 10, 11, 12);
    std::vector<Reply> alone;
    for (const Req& r : {text, img}) {
        auto model = make(1024, 0);
        alone.push_back(serve(*model, tok, 3, {{r}}, nullptr, 2)[0]);
    }
    auto model = make(1024, 0);
    server::Scheduler sched(*model, tok, 3, 64, 2);
    auto seen = std::make_shared<Encodes>();
    std::thread runner([&] { sched.run(); });
    const auto submit = [&](const Req& r, server::Scheduler::Images images) {
        return sched.submit(r.prompt, params_of(r), std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), {}, std::move(images));
    };
    try {
        const auto t = submit(text, images_of(text));
        server::Request::Token first;
        require(t->next(first, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id, "a reply gave no token within a minute");
        const uint64_t holds = sched.stats().holds;
        const auto i = submit(img, stepped(img, 24, seen));
        Reply got{first};
        for (const auto& u : collect(*t)) got.push_back(u);
        same(alone[0], got, "a reply beside an image's encode on two devices");
        same(alone[1], drain(*i), "a request whose image encodes beside a reply on two devices");
        require(seen->steps == 24, "an image's 24 pieces: " + std::to_string(seen->steps.load()) + " run");
        const uint64_t held = sched.stats().holds - holds;
        require(held == 0, "an image's encode beside a reply stopped the stages " + std::to_string(held) + " times");
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
}

// A request alone at its image runs its pieces in one round, which a health poll ends, so the live items show it in phase "encode": its image's rows and its pieces done rising to their total.
void encode_live(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok) {
    const Make make = on(weights, [] { return cpus(1); }, 3, 0);
    const Req img = with_image(3, 20, 4, 4, 10, 11, 8);
    auto fresh = make(1024, 0);
    const Reply alone = serve(*fresh, tok, 3, {{img}})[0];
    auto model = make(1024, 0);
    server::Scheduler sched(*model, tok, 3, 64);
    auto seen = std::make_shared<Encodes>();
    seen->pause = std::chrono::milliseconds(5);
    std::thread runner([&] { sched.run(); });
    try {
        const auto h = sched.submit(img.prompt, params_of(img), std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), {}, stepped(img, 400, seen));
        size_t first = 0, last = 0;
        uint64_t first_ms = 0, last_ms = 0;
        within_a_minute([&] {
            const server::Scheduler::Stats s = sched.stats();
            for (size_t i = 0; i < s.live.count; ++i) {
                const auto& v = s.live.items[i];
                if (std::string(v.phase) != "encode") continue;
                require(v.image_index == 1 && v.image_count == 1 && v.image_rows == 16 &&
                            (v.pieces_total ? v.pieces_total == 400 && v.pieces_done <= 400 : !v.pieces_done && !v.image_elapsed_ms),
                        "an encoding request's live item: image " + std::to_string(v.image_index) + " of " + std::to_string(v.image_count) + ", " + std::to_string(v.image_rows) +
                            " rows, " + std::to_string(v.pieces_done) + " of " + std::to_string(v.pieces_total) + " pieces in " + std::to_string(v.image_elapsed_ms) + " ms");
                if (!first) first = v.pieces_done, first_ms = v.image_elapsed_ms;
                last = v.pieces_done;
                last_ms = v.image_elapsed_ms;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return first && last > first && last_ms > first_ms;
        }, "a lone request's encode in the live items, its pieces and its time rising");
        same(alone, drain(*h), "a request whose encode the live items showed");
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
}

// A job reading its reply again on a fork inside its image without a digest, so no rows of it are kept (Cache::keep_tail), encodes it again in background turns.
// A request whose image arrives meanwhile takes the encoder from the job and gives its reply alone, and the job starts its image again and completes after it.
void job_gives_way(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok) {
    const Make make = on(weights, [] { return cpus(1); }, 3, 3);
    Req first = with_image(5, 100, 6, 5, 40, 13, 20);
    first.images[0].digest = {};
    const Req next = with_image(4, 8, 3, 3, 5, 12, 12);
    auto fresh = make(1024, 0);
    const Reply alone = serve(*fresh, tok, 3, {{next}})[0];
    auto model = make(1024, 0);
    server::Scheduler sched(*model, tok, 3, 64);
    // The conversation's first encode is one piece, and each later one, the job's, 3000 pieces of a millisecond.
    auto job = std::make_shared<Encodes>();
    job->pause = std::chrono::milliseconds(1);
    server::Scheduler::Images images = stepped(first, 3000, job);
    auto calls = std::make_shared<std::atomic<size_t>>(0);
    images.encode = [whole = images_of(first).encode, slow = images.encode, calls](size_t i) { return (*calls)++ ? slow(i) : whole(i); };
    std::thread runner([&] { sched.run(); });
    const auto submit = [&](const Req& r, server::Scheduler::Images given) {
        return sched.submit(r.prompt, params_of(r), std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), {}, std::move(given));
    };
    try {
        const auto h = submit(first, std::move(images));
        std::vector<uint32_t> ids = first.prompt;
        for (const auto& t : drain(*h)) ids.push_back(t.id);
        const std::vector<uint32_t> more = prompt_of(9, 80, kVocab);
        ids.insert(ids.end(), more.begin(), more.end());
        sched.follow(h, ids, true);
        within_a_minute([&] { return job->steps.load() >= 3; }, "a job's encode of its conversation's image");
        auto own = std::make_shared<Encodes>();
        const auto n = submit(next, stepped(next, 4, own));
        server::Request::Token t;
        require(n->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id, "a request whose image arrived while a job encoded gave no token within a minute");
        Reply got{t};
        for (const auto& u : collect(*n)) got.push_back(u);
        require(n->finish() == "length", "a request whose image arrived while a job encoded ended with " + n->finish());
        same(alone, got, "a request whose image arrived while a job encoded");
        require(own->steps == 4, "the request's image beside a job's encode: " + std::to_string(own->steps.load()) + " pieces, against 4");
        within_a_minute([&] { return sched.stats().reprefills >= 1; }, "the job's read after it gave way");
        require(job->steps > 3000, "a job that gave way ran " + std::to_string(job->steps.load()) + " pieces, against more than one encode's 3000");
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
}

// A follow-up whose restore fails once its first slice, which keeps the state its next turn forks and its message boundary, is in flight (Scheduler::leave_flight): read again, it keeps both.
void checkpoint_lost(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok) {
    const std::string what = "a restore that fails under the slice that keeps the state";
    std::shared_ptr<FailingCopies> failing;
    const Make make = on(weights, [&] { return late_copies(failing); }, 4, 4);
    const Req first{prompt_of(5, 260, kVocab), 4}, last{prompt_of(9, 500, kVocab), 8};
    Req turn{first.prompt, 8};
    const auto longer = [](Req& r, uint32_t seed, size_t n) {
        const std::vector<uint32_t> more = prompt_of(seed, n, kVocab);
        r.prompt.insert(r.prompt.end(), more.begin(), more.end());
    };
    longer(turn, 6, 140);
    auto model = make(5 * kBlock, 0);
    server::Scheduler sched(*model, tok, 3, 64, 0, false, (size_t)1 << 30);
    std::thread runner([&] { sched.run(); });
    const auto kept = [&] { return sched.stats().moves[(size_t)server::Move::boundary_kept]; };
    Req next = turn;
    Reply got;
    size_t reused = 0, boundaries = 0;
    try {
        drain(*sched.submit(first.prompt, params_of(first)));
        failing->fail_write = true;
        drain(*sched.submit(last.prompt, params_of(last)));
        boundaries = kept();
        for (const auto& t : drain(*sched.submit(turn.prompt, params_of(turn), std::numeric_limits<size_t>::max(), 390))) next.prompt.push_back(t.id);
        boundaries = kept() - boundaries;
        failing->fail_write = false;
        longer(next, 7, 30);
        const auto n = sched.submit(next.prompt, params_of(next));
        got = drain(*n);
        reused = n->reused();
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    require(sched.stats().recomputed >= 2 * kBlock, what + ": no restore failed");
    require(reused == 3 * kBlock && boundaries == 1, what + ": the next turn reused " + std::to_string(reused) + " tokens and " + std::to_string(boundaries) + " boundaries were kept, against " + std::to_string(3 * kBlock) + " and 1");
    auto fresh = make(1024, 0);
    same(serve(*fresh, tok, 1, {{next}})[0], got, what + ": the next turn");
}

// A job reading its turn again on two stages, called back out of its passes by a request it does not fit beside, whose room waits for a donor's held write, so the job reads its last block and goes on (Scheduler::recall).
// Where the model keeps a state the history loses the image with them and is given it again, from host memory where the host tier has `room` for its rows; the next turn, which forks what the job read, gives its reply on a fresh model.
void job_recalled(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, const std::string& kind, bool state, bool room) {
    const std::string what = "a job called back out of its passes" + kind + (room ? "" : ", its picture's rows not kept");
    struct Gate {
        std::mutex m;
        std::condition_variable cv;
        bool held = true;
    };
    auto gate = std::make_shared<Gate>();
    const auto let_go = [gate] {
        {
            std::lock_guard<std::mutex> lk(gate->m);
            gate->held = false;
        }
        gate->cv.notify_all();
    };
    DiskRoot disk("image-recall");
    server::DiskOptions options = disk.options(uint64_t(1) << 30);
    options.keep = true;
    options.idle = std::chrono::hours(1);
    // `kDiskWait` for the file of what the job read, where the server waits 15 s (kWaitBound): past it the other request takes that history's room and its rows are gone.
    disk.wait_long(options, kDiskWait);
    options.fault = [gate](const char* step) {
        std::unique_lock<std::mutex> lk(gate->m);
        if (std::string(step) == "write") gate->cv.wait(lk, [&] { return !gate->held; });
        return false;
    };
    const std::vector<std::shared_ptr<Hooked>> devices = hooked(2, true);
    const Make make = on(weights, [devices] { return std::vector<backend::BackendPtr>(devices.begin(), devices.end()); }, 4, 4), plain = on(weights, [] { return cpus(1); }, 4, 4);
    // The turn holds 5 whole blocks, and its job reads to the sixth, the image in the rows between.
    const Req turn = with_image(44, 640, 4, 6, 36, 15, 20), other{prompt_of(45, 500, kVocab), 20};
    auto model = make(1024, 16);
    server::Scheduler sched(*model, tok, 2, 64, 2, false, room ? infer::Model::host_slab_bytes() - 1 : 24 * (size_t)kHybrid.embd * sizeof(float) - 1, nullptr, 0, true, options);
    std::atomic<bool> job{false}, sent{false};
    std::atomic<size_t> encodes{0}, formed{0}, last{0}, behind{0}, retired{0}, abandoned{0};
    std::shared_ptr<server::Request> b;
    // The first stage runs on the scheduler's thread, so nothing here may wait: it counts the job's slices.
    devices[0]->hook = [&] {
        if (devices[0]->computed.exchange(false) && job) ++formed;
    };
    // Ends once `done`, by `until`, or with the case.
    const auto stay = [&](server::Request::Clock::time_point until, const std::function<bool()>& done) {
        while (!done() && server::Request::Clock::now() < until) {
            std::unique_lock<std::mutex> lk(gate->m);
            if (gate->cv.wait_for(lk, std::chrono::milliseconds(1), [&] { return !gate->held; })) return;
        }
    };
    std::thread::id main_loop;
    // The last stage has a thread of its own while two slices are in flight, and there the oldest, with another behind it, sends the other request, so the scheduler meets it as that slice retires.
    // A slice stays up to a second to be that one, and the one behind it until the round that retires the oldest is over: that round asks the job's passes to end, and it counts the passes in flight last.
    devices[1]->hook = [&] {
        if (!devices[1]->computed.exchange(false) || !job) return;
        const size_t slice = ++last;
        if (std::this_thread::get_id() == main_loop) return;
        const auto now = server::Request::Clock::now();
        if (!sent) {
            const auto oldest = [&] { return retired + 1 == slice && formed > slice; };
            stay(now + std::chrono::seconds(1), oldest);
            if (!oldest()) return;
            behind = slice + 1;
            b = sched.submit(other.prompt, params_of(other));
            sent = true;
        } else if (slice == behind) {
            stay(now + kDiskWait, [&] { return sched.stats().in_flight < 2; });
        }
    };
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        if (!job) return;
        ++retired;
        if (t.from[0] + t.rows[0] == 6 * kBlock) abandoned = formed - retired;
    };
    std::thread runner([&] {
        main_loop = std::this_thread::get_id();
        sched.run();
    });
    const auto count = [&](server::Move k) { return sched.stats().moves[(size_t)k]; };
    std::vector<Reply> got;
    Req next = turn;
    size_t reused = 0;
    try {
        within_disk_wait([&] { return sched.stats().disk_ready; }, what + ": the disk tier made");
        server::Scheduler::Images images = images_of(turn);
        images.encode = [&encodes, whole = images.encode](size_t i) { return ++encodes, whole(i); };
        const auto h = sched.submit(turn.prompt, params_of(turn), std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), {}, std::move(images));
        for (const auto& t : drain(*h)) next.prompt.push_back(t.id);
        const std::vector<uint32_t> more = prompt_of(46, 768 - next.prompt.size(), kVocab), last = prompt_of(47, 30, kVocab);
        next.prompt.insert(next.prompt.end(), more.begin(), more.end());
        job = true;
        sched.follow(h, next.prompt, true);
        within_a_minute([&] { return sent.load(); }, what + ": the other request sent");
        within_a_minute([&] { return sched.stats().job_stops == 1; }, what + ": the job called back");
        within_a_minute([&] { return count(server::Move::job_done) + count(server::Move::job_gave_way) >= 1; }, what + ": the job ended or gave way");
        job = false;
        let_go();
        got.push_back(drain(*b));
        next.prompt.insert(next.prompt.end(), last.begin(), last.end());
        const auto n = sched.submit(next.prompt, params_of(next), std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), {}, images_of(next));
        got.push_back(drain(*n));
        reused = n->reused();
    } catch (...) {
        let_go();
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    auto fresh = plain(1024, 16);
    const std::vector<Reply> alone = serve(*fresh, tok, 2, {{other}, {next}});
    same(alone[0], got[0], what + ": the other request");
    same(alone[1], got[1], what + ": the next turn");
    // A state goes back to the block the job started from, where the image takes its rows from host memory or is encoded again; without one the history keeps the first slice, and the image that began there keeps its rows.
    const size_t encoded = state && !room ? 2 : 1;
    require(reused == 6 * kBlock && abandoned == 1 && encodes == encoded, what + ": the next turn reused " + std::to_string(reused) + " tokens, " + std::to_string(abandoned.load()) + " slices were called back and the job's image was encoded " +
                                                                              std::to_string(encodes.load()) + " times, against " + std::to_string(6 * kBlock) + ", 1 and " + std::to_string(encoded) +
                                                                              "; " + std::to_string(count(server::Move::job_done)) + " jobs ended and " + std::to_string(count(server::Move::job_gave_way)) + " gave way");
}

enum class Fault { once, rounds, passes };
// A backend that is no CPU, so a lone chain's ids are read on the device by its verify (Model::draft_round), and that throws while `armed` where that verify runs beside a prompt's rows: once, at every such pass, or from then on at every pass.
struct RoundThrows : Wide {
    std::shared_ptr<std::atomic<bool>> armed;
    Fault fault;
    bool alone;   // where the verify has the pass to itself instead
    size_t rows = 0;
    bool broken = false;
    std::atomic<bool> thrown{false};   // whether a round has failed here
    bool is_cpu() const override { return false; }
    RoundThrows(std::shared_ptr<std::atomic<bool>> a, Fault f, bool alone = false) : armed(std::move(a)), fault(f), alone(alone) {}
    void embed(backend::Slice dst, backend::WeightView weight, size_t nin, size_t nrows, const uint32_t* ids, size_t count) override {
        if (broken) throw std::runtime_error("injected pass failure");
        if (count > 1) rows = count;
        CpuBackend::embed(dst, weight, nin, nrows, ids, count);
    }
    void embed_ids(backend::Slice dst, backend::WeightView weight, size_t nin, size_t nrows, backend::CSlice ids, size_t count) override {
        if (count > 1 && (alone ? !rows : rows > count + 1) && *armed) {
            *armed = fault != Fault::once;
            broken = fault == Fault::passes;
            thrown = true;
            throw std::runtime_error("injected round failure");
        }
        CpuBackend::embed_ids(dst, weight, nin, nrows, ids, count);
    }
    backend::Ticket submit() override {
        rows = 0;
        return CpuBackend::submit();
    }
};

// One run of round_lost: false where no draft round ran beside the slice, so none failed.
bool round_lost_beside(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, const Req& drafting, const Req& beside, size_t at, const std::string& what, Fault fault, const std::vector<Reply>& alone) {
    const auto armed = std::make_shared<std::atomic<bool>>(false);
    const auto device = std::make_shared<RoundThrows>(armed, fault);
    auto model = on(weights, [&] { return std::vector<backend::BackendPtr>{device}; }, 3, 0, 3, 9, true)(1024, 32);
    infer::spec::Embedded proposer(*model);
    server::Scheduler sched(*model, tok, 2, 64, 0, false, 0, &proposer, 8, false);
    std::shared_ptr<server::Request> b;
    std::atomic<bool> sent{false};
    size_t retired = 0;
    bool reached = !at;
    // The other prompt comes while the first request's reply drafts, and the round after its rows up to `at` fails, once.
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        for (size_t e = 0; b && e < t.requests.size(); ++e)
            if (!reached && t.requests[e]->prompt_tokens() == beside.prompt.size() && t.from[e] + t.rows[e] == at) *armed = reached = true;
        if (++retired != 4) return;
        b = sched.submit(beside.prompt, params_of(beside), std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), {}, images_of(beside));
        *armed = !at;
        sent = true;
    };
    std::thread runner([&] { sched.run(); });
    std::vector<Reply> got;
    try {
        const auto a = sched.submit(drafting.prompt, params_of(drafting));
        got.push_back(collect(*a, fault == Fault::passes));
        within_a_minute([&] { return sent.load(); }, what + ": the prompt beside it sent");
        got.push_back(collect(*b, fault == Fault::passes));
        const std::string end = fault == Fault::passes && device->thrown ? "error" : "length";
        require(a->finish() == end && b->finish() == end, what + ": the requests ended with " + a->finish() + " " + a->error() + " and " + b->finish() + " " + b->error());
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    if (!device->thrown) return false;
    const size_t failed = sched.stats().draft_failures;
    require(failed == 1 || (fault == Fault::rounds && failed == 2), what + ": " + std::to_string(failed) + " rounds failed");
    if (fault == Fault::passes) return true;
    same(alone[1], got[1], what + ": the prompt");
    same(alone[0], got[0], what + ": the request that drafts");
    return true;
}

// A draft round that fails in its first stage beside the slice of `beside`'s prompt that starts at `at`: the pass is undone, and both requests go on to their replies on a fresh model (Scheduler::form).
// So they do where every such round fails; where the pass formed anew fails too, both end with the error.
void round_lost(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, const Req& beside, size_t at, const std::string& kind, Fault fault = Fault::once) {
    const std::string what = "a draft round that fails beside " + kind;
    const Req drafting{prompt_of(1, 40, kVocab), 80};
    std::vector<Reply> alone;
    for (const Req& r : {drafting, beside}) {
        auto model = on(weights, [] { return cpus(1); }, 3, 0)(1024, 32);
        alone.push_back(serve(*model, tok, 2, {{r}})[0]);
    }
    // A stalled first slice owes the replies so many passes of their own that the drafting request rests before the slice at `at`; no round then runs beside it, and the case starts again.
    for (size_t tries = 1; !round_lost_beside(weights, tok, drafting, beside, at, what, fault, alone); ++tries)
        require(tries < 20, what + ": no draft round ran beside it in " + std::to_string(tries) + " tries");
}

// The hybrid model and its embedded drafter with layers that keep entries of no use and mix nothing, so a verify is marked in place and an undone one takes its history to row 0 (docs/src/model-history.md, mark).
struct MarksInPlace final : infer::Architecture {
    explicit MarksInPlace(std::shared_ptr<const infer::Architecture> base) : base(std::move(base)) {}
    infer::ModelPlan plan(const infer::TensorIndex& t) const override {
        infer::ModelPlan p = base->plan(t);
        for (infer::LayerPlan& layer : p.layers) {
            layer.cache = infer::Cache::entries;
            layer.state_tail = 8;
            layer.native = infer::LayerPlan::Widths{0, 8};
            layer.headroom = 128;
        }
        return p;
    }
    void fill_tables(std::vector<std::vector<float>>& t, const std::vector<infer::TensorView>& sources) const override { base->fill_tables(t, sources); }
    const infer::rope::Policy& rope_policy() const override { return base->rope_policy(); }
    void embed(const infer::Step& s, const uint32_t* ids) const override { base->embed(s, ids); }
    bool embeds_fed() const override { return true; }
    void mixer(const infer::Step&) const override {}
    void ffn(const infer::Step& s) const override { base->ffn(s); }
    void head(const infer::HeadStep& s) const override { base->head(s); }
    void plan_drafter(const infer::TensorIndex& t, infer::ModelPlan& p) const override { base->plan_drafter(t, p); }
    void draft_rows(const infer::DraftRowsStep& s) const override { base->draft_rows(s); }
    void draft(const infer::DraftStep& s) const override { base->draft(s); }
    std::shared_ptr<const infer::Architecture> base;
};

// A draft round that fails for the one active request, whose undo leaves it a prompt to read from row 0: the round is planned again and it goes on to its reply.
// So it does where every such round would fail, since it asks for no more drafts, and where the passes after it fail too it ends with the error.
void lone_round_lost(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, Fault fault) {
    const std::string what = std::string("a draft round that fails for the one active request") + (fault == Fault::once ? "" : fault == Fault::rounds ? ", each time" : ", and the pass after it");
    const Req drafting{prompt_of(1, 40, kVocab), 40};
    const auto armed = std::make_shared<std::atomic<bool>>(false);
    infer::ModelWeights w = infer::gguf_weights(weights);
    w.arch = std::make_shared<const MarksInPlace>(w.arch);
    const auto make = [&](backend::BackendPtr device, bool drafter) {
        infer::ModelOptions options;
        options.kv_tokens = 1024;
        options.state_slots = 2;
        options.mark_slots = drafter ? 2 : 0;
        options.mark_rows = drafter ? 9 : 0;
        infer::PlacementRequest request;
        request.drafter = drafter;
        request.names = {"device 0"};
        request.ubatch = 32;
        return std::move(infer::place_model(w, {std::move(device)}, request, options).model);
    };
    const auto plain = make(cpus(1)[0], false);
    const Reply alone = serve(*plain, tok, 1, {{drafting}})[0];
    const auto model = make(std::make_shared<RoundThrows>(armed, fault, true), true);
    infer::spec::Embedded proposer(*model);
    server::Scheduler sched(*model, tok, 1, 64, 0, false, 0, &proposer, 8, false);
    size_t retired = 0, again = 0;
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        if (++retired == 6) *armed = true;
        again += retired > 6 && !t.from[0];
    };
    std::thread runner([&] { sched.run(); });
    const auto a = sched.submit(drafting.prompt, params_of(drafting));
    const Reply got = collect(*a, fault == Fault::passes);
    sched.stop();
    runner.join();
    require(a->finish() == (fault == Fault::passes ? "error" : "length"), what + ": it ended with " + a->finish() + " " + a->error());
    if (fault == Fault::passes) return;
    const size_t failed = sched.stats().draft_failures;
    require(failed == 1 && again == 1, what + ": " + std::to_string(failed) + " rounds failed and " + std::to_string(again) + " passes read from row 0");
    same(alone, got, what);
}

}  // namespace

int main() {
    try {
        const gguf::GGUFModel weights = image_hybrid();
        const bpe::Tokenizer tok(weights);
        pieces(weights, tok);
        states_beside_image(weights, tok);
        no_hold(weights, tok);
        job_gives_way(weights, tok);
        encode_live(weights, tok);
        follow_ups(weights, tok);
        reused_inside(weights, tok);
        reused_evicted(weights, tok);
        pictures_once(weights, tok);
        for (size_t at = 0; at <= 6; ++at) picture_spoilt(weights, tok, at);
        paused(weights, tok);
        host_tier(weights, tok);
        disk_tier(weights, tok);
        const gguf::GGUFModel dense = image_hybrid(false, 1);
        shared_pass_lost(weights, tok, ", on a model that keeps a state");
        shared_pass_lost(dense, bpe::Tokenizer(dense), "");
        for (const Bad bad : {Bad::begin, Bad::piece, Bad::size, Bad::rows}) encode_fails(weights, tok, bad);
        refused_beside(weights, tok);
        checkpoint_lost(weights, tok);
        for (const bool room : {true, false}) {
            job_recalled(weights, tok, ", on a model that keeps a state", true, room);
            job_recalled(dense, bpe::Tokenizer(dense), "", false, room);
        }
        lost_restore(weights, tok);
        for (const Lost lost : {Lost::proof, Lost::copy}) lost_proof(weights, tok, lost);
        const gguf::GGUFModel with_mtp = image_hybrid(true);
        drafts(with_mtp, bpe::Tokenizer(with_mtp));
        const bpe::Tokenizer mtp_tok(with_mtp);
        const Req picture = with_image(2, 2, 2, 3, 4, 14, 24), text{prompt_of(6, 60, kVocab), 24};
        round_lost(with_mtp, mtp_tok, picture, 0, "the text before an image");
        round_lost(with_mtp, mtp_tok, picture, 2, "an image's rows");
        round_lost(with_mtp, mtp_tok, text, 0, "a prompt's first slice");
        round_lost(with_mtp, mtp_tok, text, 32, "a prompt's second slice");
        round_lost(with_mtp, mtp_tok, text, 32, "a prompt's slices, each time", Fault::rounds);
        round_lost(with_mtp, mtp_tok, text, 32, "a prompt's slice, its pass formed anew too", Fault::passes);
        for (const Fault fault : {Fault::once, Fault::rounds, Fault::passes}) lone_round_lost(with_mtp, mtp_tok, fault);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "image-cache: FAIL %s\n", e.what());
        return 1;
    }
    std::printf("image-cache: %zu checks passed\n", checks.load());
    return 0;
}
