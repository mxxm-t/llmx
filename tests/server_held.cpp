// The server beside a held prompt (docs/SERVER.md, docs/SPECULATIVE.md): drafter chains between the held pass's layers, and which requests an idle server's first pass waits for, through the routes that send them.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/nap.hpp"
#include "server_harness.hpp"
#include "server/api.hpp"
#include "stepped_cache.hpp"
#include "tiny_qwen35.hpp"

namespace {

constexpr size_t kUbatch = 16, kDrafts = 3, kSeqs = 4;
constexpr size_t kLayers = 4;   // of the model without its MTP block, each one held step of a held pass
using Clock = server::Request::Clock;

// A card with slots for half its experts whose held steps, those over more rows than a ubatch, take `held_ms`.
// It notes its routed steps in order and the runs of ids it embeds from its own memory, as a verify behind its chain does.
struct HeldCard : SteppedCache {
    std::chrono::milliseconds held_ms{0}, reply_ms{0};   // reply_ms: of each routed step over fewer rows, a replies' pass's
    size_t held_steps = 0;    // so far, on the thread that records, read once the scheduler has ended
    bool in_gap = false;      // on that thread: whether a layer of a held pass but its last has ended, the next one's held step has not begun and no chain ran since
    size_t gap_chains = 0;    // the gaps in which a drafter's block ran
    // Whether a held step goes on until a drafter's chain waits for its end, or with `waves` until one ran within it, `chain_wait` at most, and lets in the passes that wait meanwhile; over once a chain ran there.
    std::atomic<bool> until_chain{false};
    std::chrono::seconds chain_wait{20};
    size_t stood = 0;         // the held steps that did
    bool missed = false;      // whether one waited in vain
    std::atomic<bool> asked{false};              // whether a reply asked for drafts since the last pass or chain of the replies
    std::atomic<size_t> short_steps{SIZE_MAX};   // the routed steps of a ubatch's rows or fewer that may run yet, the next one waiting for more
    std::thread::id by;       // the thread that records the held steps
    size_t fed_runs = 0;
    size_t waves = 0;                 // of a held step, 1 ms each before its products read the step's rows, the pass that waits let in between two of them
    size_t let_in = 0, changed = 0;   // the times one was, and those the paused step's input rows had other bytes after
    std::atomic<size_t> chains_in{0}; // the routed steps of a drafter's block meanwhile
    std::function<bool()> lasts;      // whether a held step goes on past its waves, asked before each further one
    bool pausing = false;
    std::atomic<double> charged{0};                         // the milliseconds the card was held for
    std::array<std::atomic<double>, 1 << 12> charged_to{};  // and until each ticket
    std::atomic<bool> stuck{false};   // a routed step waits, as on a device that does not answer, until it is cleared
    enum class Caught { none, next, held, timed };
    std::atomic<Caught> caught{Caught::none};   // the next ticket wait of the thread `round` is held, and timed as a device's own wait is once the test says so
    std::thread::id round;                      // set before `caught`
    void wait(backend::Ticket t) noexcept override {
        Caught next = Caught::next;
        if (caught == next && std::this_thread::get_id() == round && caught.compare_exchange_strong(next, Caught::held)) {
            while (caught == Caught::held) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            backend::LongWaits::Wait waiting(long_waits, "submission", t);
            for (; caught == Caught::timed; std::this_thread::sleep_for(std::chrono::milliseconds(1))) waiting.look();
        }
        SteppedCache::wait(t);
    }
    // A held step until a reply asked for drafts, whose chain then waits for the step's end: the round waits for that chain, so no pass comes that the step could be asked for.
    // The chain is posted some microseconds after the ask; one that comes later than the 20 ms meets the next held step, which stands too.
    void stand(const backend::MoeStep& m) {
        ++stood;
        for (const Clock::time_point end = Clock::now() + chain_wait; Clock::now() < end;) {
            if (asked) return core::nap(std::chrono::milliseconds(20));
            if (m.pause && m.pause->due()) m.pause->run();
            else core::nap(std::chrono::milliseconds(1));
        }
        missed = true, until_chain = false;
    }
    // The card is held for `d`, which its times count as work; by the fine timer, as a tick of Windows would make 1 ms 16.
    void hold(std::chrono::milliseconds d) {
        core::nap(d);
        charged = charged + double(d.count());
    }
    backend::Ticket submit() override {
        const backend::Ticket t = SteppedCache::submit();
        charged_to[t % charged_to.size()] = charged.load();
        return t;
    }
    // A step that waits is no work of the device, so by its times a held pass would let one pass in and no other; without times the share asks for nothing (Model::share_met).
    double busy_ms(backend::Ticket a, backend::Ticket b) override {
        const double ops = until_chain ? -1.0 : SteppedCache::busy_ms(a, b);
        return ops < 0 ? ops : ops + charged_to[b % charged_to.size()] - charged_to[a % charged_to.size()];
    }
    void moe_step(const backend::MoeStep& m, backend::Slice h, backend::Slice y, size_t nin, size_t rows, backend::RowRuns runs, backend::Dtype dtype) override {
        if (m.slots && rows <= kUbatch && short_steps != SIZE_MAX) {
            while (!short_steps) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            if (short_steps != SIZE_MAX) --short_steps;
        }
        if (rows < kUbatch) asked = false;
        if (!m.slots && in_gap) ++gap_chains, in_gap = until_chain = false;
        if (rows > kUbatch) {
            by = std::this_thread::get_id(), in_gap = false, ++held_steps;
            hold(held_ms);
            if (until_chain && !waves) stand(m);
        } else if (reply_ms.count()) hold(reply_ms);
        if (pausing && !m.slots) ++chains_in, until_chain = false;
        if (stuck) {
            backend::LongWaits::Wait waiting(long_waits, "submission", 1);
            for (; stuck; std::this_thread::sleep_for(std::chrono::milliseconds(1))) waiting.look();
        }
        const Clock::time_point end = Clock::now() + chain_wait;
        for (size_t i = 0; m.pause && m.held != backend::HeldStep::none && (i < waves || (waves && until_chain) || (lasts && lasts())); ++i) {
            if (until_chain && Clock::now() > end) missed = true, until_chain = false;
            hold(std::chrono::milliseconds(1));
            if (!m.pause->due()) continue;
            pausing = true, ++let_in;
            const float* rows_in = (const float*)h.buffer->host_ptr() + h.offset;
            const std::vector<float> before(rows_in, rows_in + rows * nin);
            m.pause->run();
            changed += std::memcmp(before.data(), rows_in, before.size() * sizeof(float)) != 0;
            pausing = false;
        }
        SteppedCache::moe_step(m, h, y, nin, rows, runs, dtype);
        if (rows > kUbatch) in_gap = !waves && held_steps % kLayers;
    }
    void embed_ids(backend::Slice dst, backend::WeightView weight, size_t nin, size_t nrows, backend::CSlice ids, size_t count) override {
        fed_runs += count > 1;
        SteppedCache::embed_ids(dst, weight, nin, nrows, ids, count);
    }
};

// The MTP block's chains with the tokens the reply goes on with in place of their drafts, for one reply alone, so that it goes on drafting beside another that never does.
struct Told final : infer::spec::Proposer {
    infer::spec::Embedded chains;
    HeldCard& card;
    size_t least = 0;   // the positions a reply has left at least where it drafts
    std::vector<uint32_t> prompt, reply;
    std::vector<std::thread::id> at;   // the thread that ran each chain the round waited for
    Told(infer::Model& m, HeldCard& c, std::vector<uint32_t> p, std::vector<uint32_t> r) : chains(m), card(c), prompt(std::move(p)), reply(std::move(r)) {}
    bool may_draft(const std::vector<uint32_t>& p, const std::vector<uint32_t>&) const override { return p == prompt; }
    bool on_head() const override { return true; }
    size_t fit(size_t k, size_t left) const override {
        const size_t n = left < least ? 0 : chains.fit(k, left);
        if (n) card.asked = true;
        return n;
    }
    void draft(infer::Sequence*, const std::vector<uint32_t>&, size_t, std::vector<uint32_t>& out, const infer::spec::ImageRows&) override { out.clear(); }
    std::unique_ptr<infer::Model::Chain> begin_all(Ask* asks, size_t n) override { return chains.begin_all(asks, n); }
    void draft_all(Ask* asks, size_t n) override {
        at.push_back(std::this_thread::get_id());
        chains.draft_all(asks, n);
        for (size_t i = 0; i < n; ++i)
            for (size_t k = 0, g = asks[i].history.size() - prompt.size(); k < asks[i].out.size() && g + k < reply.size(); ++k) asks[i].out[k] = reply[g + k];
    }
};

// The tiny routed model with its MTP block and a context of `context` tokens, its tokens one letter each.
gguf::GGUFModel lettered(uint64_t context) {
    gguf::GGUFModel m = with_tokens(tiny35::routed(tiny35::tiny_mtp([&](gguf::GGUFModel& t) { tiny35::set(t, "context_length", context); })), int(tiny35::VOCAB));
    for (auto& kv : m.kv)
        if (kv.first == "tokenizer.ggml.tokens")
            for (size_t i = 0; i < kv.second.arr.size(); ++i) kv.second.arr[i].s = std::string(1, char('A' + i));
    return m;
}

struct Fixture {
    const size_t context;   // the tokens a request may hold
    gguf::GGUFModel file = lettered(context);
    infer::ModelWeights w = infer::gguf_weights(file);
    bpe::Tokenizer tok{file};
    std::shared_ptr<HeldCard> card;   // of the last stage
    std::vector<std::shared_ptr<HeldCard>> cards;
    explicit Fixture(size_t n = 512) : context(n) {}

    infer::PlacedModel placed(bool drafter, size_t stages = 1, size_t seqs = kSeqs, bool holds = true, size_t checkpoints = 0) {
        size_t expert_bytes = 0;
        for (const auto& t : w.tensors)
            if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes;
        infer::PlacementRequest request;
        std::vector<backend::BackendPtr> devices;
        cards.clear();
        for (size_t i = 0; i < stages; ++i) {
            card = std::make_shared<HeldCard>();
            card->room = size_t(1) << 28;
            cards.push_back(card), devices.push_back(card);
            request.names.push_back("card" + std::to_string(i));
            if (stages > 1) request.shares.push_back(1);
        }
        request.ubatch = int(kUbatch);
        // Without the experts in host memory a prompt is read in chunks and no pass is held.
        request.cpu_moe = holds ? -1 : 0;
        request.expert_cache = holds ? 4 * expert_bytes / 2 : 0;
        request.slots = 2;
        request.decode_rows = seqs;
        request.drafter = drafter;
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        options.kv_k = options.kv_v = backend::KVType::f32;
        options.kv_tokens = context * seqs;
        options.state_slots = seqs;
        options.checkpoint_slots = checkpoints;
        options.argmax_rows = 2 * seqs;
        if (drafter) request.draft_rows = server::Scheduler::draft_rows(kSeqs, kDrafts), options.mark_rows = kDrafts + 1, options.mark_slots = server::draft_marks(kSeqs, infer::spec::kVerifyRows);
        infer::PlacedModel out = infer::place_model(w, devices, request, options);
        if (holds) out.model->fill_homes(out.model->home_stacks());
        require(!holds ? !out.model->holds_rows() : out.model->holds_rows() && out.model->lets_in() == (stages == 1) && out.model->prefill_batch() >= 8 * kUbatch, "the server's card holds no prompt");
        return out;
    }
};

// A scheduler's thread, ended with the scope whether or not a check threw.
struct Runs {
    server::Scheduler& sched;
    std::thread thread{[this] { sched.run(); }};
    ~Runs() { sched.stop(), thread.join(); }
};

// The replies' routed steps at the card, `steps` at most while the test's thread does not wait: a late thread finds them standing, and one that waits gives them again.
// Without limit once the scope ends, whether or not a check threw, so it goes behind Runs.
struct StepLimit {
    HeldCard& card;
    const size_t steps;
    StepLimit(HeldCard& c, size_t n) : card(c), steps(n) { card.short_steps = steps; }
    ~StepLimit() { card.short_steps = SIZE_MAX; }
    // Whether `done` came true within 60 s.
    bool wait(const std::function<bool()>& done) {
        for (const auto until = Clock::now() + std::chrono::seconds(60); !done();) {
            if (Clock::now() > until) return false;
            card.short_steps = steps;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return true;
    }
    void first_ids(server::Request& r, size_t n) {
        server::Request::Token t;
        const bool came = wait([&] {
            for (; n; --n)
                if (r.next(t, Clock::now()) != server::Request::Next::id) return false;
            return true;
        });
        require(came, "a reply beside held prompts gave " + std::to_string(n) + " of its first ids too few");
    }
    void to_end(server::Request& r) {
        require(wait([&] { return !r.finish().empty(); }), "a prompt did not end");
        collect(r);
    }
};

// A reply that drafts with the MTP block beside prompts held over several layers, one after another, and a reply that never drafts: chains run between two layers of a held pass, and every reply has the ids it has alone without drafts.
// A lone reply's chain is read on the device by the verify behind it, though its stage has a thread.
void chains_beside_held(Fixture& f) {
    const uint32_t V = uint32_t(tiny35::VOCAB);
    const std::vector<Req> asks{{prompt_of(5, 6, V), 160}, {prompt_of(9, 5, V), 160}, {prompt_of(3, 7 * kUbatch, V), 3}, {prompt_of(4, 7 * kUbatch, V), 3}, {prompt_of(6, 7 * kUbatch, V), 3}, {prompt_of(8, 7 * kUbatch, V), 3}};
    std::vector<Reply> want;
    for (const Req& r : asks) {
        infer::PlacedModel placed = f.placed(false);
        server::Scheduler sched(*placed.model, f.tok, kSeqs, 64, 2, false, 0, nullptr, 0, false);
        Runs runs{sched};
        want.push_back(collect(*sched.submit(r.prompt, plain_params_of(r))));
    }
    {
        infer::PlacedModel placed = f.placed(true);
        infer::spec::Embedded proposer(*placed.model);
        {
            server::Scheduler sched(*placed.model, f.tok, kSeqs, 64, 2, false, 0, &proposer, kDrafts, false);
            Runs runs{sched};
            same_ids(want[0], collect(*sched.submit(asks[0].prompt, plain_params_of(asks[0]))), "a drafting reply alone");
        }
        std::cout << "server-held: a drafting reply alone: " << f.card->fed_runs << " verifies read from the device\n";
        require(f.card->fed_runs, "a drafting reply alone: no verify read its chain's ids on the device");
        ++checks;
    }
    const std::string what = "a drafting reply beside held prompts";
    infer::PlacedModel placed = f.placed(true);
    f.card->held_ms = std::chrono::milliseconds(40);
    // Events order it, not the machine's load: the replies stand until the first prompt is sent, and a held step until a chain waits for its end.
    f.card->until_chain = true, f.card->short_steps = 0;
    Told proposer(*placed.model, *f.card, asks[0].prompt, ids_of(want[0]));
    {
        server::Scheduler sched(*placed.model, f.tok, kSeqs, 64, 2, false, 0, &proposer, kDrafts, false);
        Runs runs{sched};
        std::vector<std::shared_ptr<server::Request>> sent;
        std::vector<Reply> got(2);
        for (size_t i = 0; i < 2; ++i) sent.push_back(sched.submit(asks[i].prompt, plain_params_of(asks[i])));
        f.card->short_steps = 80;
        server::Request::Token t;
        for (size_t i = 0; i < 2; ++i)
            while (got[i].size() < 6 && sent[i]->next(t, Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id) got[i].push_back(t);
        for (size_t i = 2; i < asks.size(); ++i) {
            const auto prompt = sched.submit(asks[i].prompt, plain_params_of(asks[i]));
            f.card->short_steps = SIZE_MAX;
            same_ids(want[i], collect(*prompt), what + ", prompt " + std::to_string(i - 2));
        }
        for (size_t i = 0; i < 2; ++i) {
            for (const auto& more : collect(*sent[i])) got[i].push_back(more);
            same_ids(want[i], got[i], what + ", reply " + std::to_string(i));
        }
    }
    const HeldCard& card = *f.card;
    std::cout << "server-held: " << what << ": " << proposer.at.size() << " chains, " << card.gap_chains << " gaps between two layers of held passes with a chain, " << card.held_steps << " held steps, " << card.stood << " until a chain waited\n" << std::flush;
    require(card.held_steps == kLayers * (asks.size() - 2), what + ": a prompt was not one held step a layer");
    require(card.gap_chains > 0, what + ": no chain ran between two layers of a held pass" + (card.missed ? "; a held step waited in vain for a chain" : ""));
    require(std::all_of(proposer.at.begin(), proposer.at.end(), [&](std::thread::id by) { return by == card.by; }), what + ": a chain ran on another thread than the one that records on its card");
    ++checks;
}

// A drafter's chain queued to the last of two stages may run between two waves of a held step (docs/TESTS.md, server-held).
// It works in the model's own context and the held pass in the scheduler's, so the paused step's rows keep their bytes, every prompt has the bits it has alone and every reply its ids.
void chains_in_step(Fixture& f) {
    const uint32_t V = uint32_t(tiny35::VOCAB);
    std::vector<Req> asks{{prompt_of(5, 6, V), 500}, {prompt_of(9, 5, V), 240}};
    for (uint32_t i = 0; i < 4; ++i) asks.push_back({prompt_of(3 + i, 7 * kUbatch, V), 6});
    std::vector<Reply> want;
    for (size_t i = 0; i < asks.size(); ++i) {
        infer::PlacedModel placed = f.placed(false);
        server::Scheduler sched(*placed.model, f.tok, kSeqs, 64, 2, false, 0, nullptr, 0, false);
        Runs runs{sched};
        want.push_back(collect(*sched.submit(asks[i].prompt, i < 2 ? plain_params_of(asks[i]) : params_of(asks[i]))));
    }
    const std::string what = "chains beside held steps of 12 waves over two stages";
    infer::PlacedModel placed = f.placed(true, 2);
    f.card->waves = 12;
    // Events order it here too: a held step's waves go on until a chain ran between two of them.
    f.card->until_chain = true, f.card->short_steps = 0;
    Told proposer(*placed.model, *f.card, asks[0].prompt, ids_of(want[0]));
    const size_t block = placed.model->kv_block_tokens();
    // The second reply never drafts, so its next pass comes to the paused step while the other's chain waits, and the chain runs before it.
    proposer.least = backend::blocks_for(asks[1].prompt.size() + size_t(asks[1].cap), block) * block + 1;
    {
        server::Scheduler sched(*placed.model, f.tok, kSeqs, 64, 0, false, 0, &proposer, kDrafts, false);
        Runs runs{sched};
        std::vector<std::shared_ptr<server::Request>> sent;
        std::vector<Reply> got(2);
        for (size_t i = 0; i < 2; ++i) sent.push_back(sched.submit(asks[i].prompt, plain_params_of(asks[i])));
        f.card->short_steps = 40;
        server::Request::Token t;
        for (size_t i = 0; i < 2; ++i)
            while (got[i].size() < 6 && sent[i]->next(t, Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id) got[i].push_back(t);
        for (size_t i = 2; i < asks.size(); ++i) {
            const auto prompt = sched.submit(asks[i].prompt, params_of(asks[i]));
            f.card->short_steps = SIZE_MAX;
            same(want[i], collect(*prompt), what + ", prompt " + std::to_string(i - 2));
        }
        for (size_t i = 0; i < 2; ++i) {
            for (const auto& more : collect(*sent[i])) got[i].push_back(more);
            same_ids(want[i], got[i], what + ", reply " + std::to_string(i));
        }
    }
    std::cout << "server-held: " << what << ": " << f.card->let_in << " pauses let something in, " << f.card->chains_in << " steps of chains in them, " << f.card->changed << " changed the paused step's rows\n" << std::flush;
    require(f.card->chains_in > 0, what + ": no chain ran between two waves" + (f.card->missed ? "; a held step waited in vain for a chain" : ""));
    require(!f.card->changed, what + ": a pause changed the rows of the step it stands in");
    ++checks;
}

// Two replies beside prompts held at the second of two stages, priced so that the round plans a pass for each there (held_passes; docs/TESTS.md, server-held).
// The bounds count passes in the scheduler's order, and a held pass lasts until kBeside of theirs have been beside it, so no host is too slow for them.
void replies_beside_held() {
    Fixture f(1024);   // a round that puts both replies in every pass takes about 650 ids of each, and it is the bounds below that must find it, not a reply's end
    const uint32_t V = uint32_t(tiny35::VOCAB);
    constexpr size_t kBeside = 8, kPacked = 2, prompts = 4, kRunOn = 80;   // kPacked: the replies' passes the round plans; kRunOn: the replies' routed steps while the test's thread is late, so none ends early
    struct Case { int slow; size_t passes; bool two; };   // two: a second prompt waits for that stage while the first is recorded there
    for (const Case c : {Case{0, 4, false}, Case{10, 4, false}, Case{10, 3, false}, Case{10, 5, true}}) {
        infer::PlacedModel placed = f.placed(false, 2);
        std::map<uint64_t, std::set<uint64_t>> before, beside;   // by held pass, the replies' passes seen while it waited for that stage and while it was recorded there
        std::set<uint64_t> paired;                               // those of `beside` with another in flight
        std::atomic<bool> counts{false}, first{false};
        std::atomic<size_t> met{0};                              // the replies' passes that have been beside the held pass recorded now
        f.card->reply_ms = std::chrono::milliseconds(c.slow);
        f.card->waves = 40;
        f.card->lasts = [&, until = Clock::now() + std::chrono::seconds(60)] { return counts && met < kBeside && Clock::now() < until; };
        size_t over = 0, seen = 0, waited_too = 0;
        bool ended = false;
        {
            server::Scheduler sched(*placed.model, f.tok, kSeqs, 64, c.passes, false, 0, nullptr, 0, true);
            sched.stage_ms = [](size_t, const server::PassWork& w) {
                double ms = w.decode_rows < 2 ? 0.2 * double(w.decode_rows) : 1.0 * double(w.decode_rows);
                for (const auto& chunk : w.chunks) ms += 0.01 * double(chunk.rows);
                return ms;
            };
            sched.on_flights = [&](const std::vector<server::Flight>& flights) {
                const auto at_stage = [&](bool recording) { return std::find_if(flights.begin(), flights.end(), [&](const server::Flight& p) { return p.live && !p.replies && p.ran == 1 && p.recording == recording; }); };
                const auto held = at_stage(true) != flights.end() ? at_stage(true) : at_stage(false);
                if (!counts || held == flights.end()) return void(met = 0);
                first = true;
                waited_too += held->recording && at_stage(false) != flights.end();
                std::set<uint64_t> replies;
                for (const server::Flight& p : flights)
                    if (p.live && p.replies) replies.insert(p.formed);
                std::set<uint64_t>& at = (held->recording ? beside : before)[held->formed];
                at.insert(replies.begin(), replies.end());
                if (!held->recording) return;
                met = at.size();
                if (replies.size() > 1) paired.insert(replies.begin(), replies.end());
            };
            Runs runs{sched};
            std::vector<std::shared_ptr<server::Request>> replies;
            StepLimit limit{*f.card, kRunOn};
            const auto send = [&](uint32_t i) { return sched.submit(prompt_of(3 + i, 7 * kUbatch, V), plain_params_of({{}, 1})); };
            const auto prompt = [&](uint32_t i) { limit.to_end(*send(i)); };
            for (uint32_t i = 0; i < kPacked; ++i) {
                replies.push_back(sched.submit(prompt_of(15 + i, 6, V), plain_params_of({{}, 900})));
                limit.first_ids(*replies[i], 12);
                prompt(i);
            }
            counts = true;
            for (uint32_t i = 0; i < prompts; ++i) {
                first = false;
                std::shared_ptr<server::Request> ahead;
                if (c.two) {
                    ahead = send(uint32_t(kPacked) + i++);
                    require(limit.wait([&] { return first.load(); }), "the first of two prompts was not held at the second stage");
                }
                prompt(uint32_t(kPacked) + i);
                if (ahead) limit.to_end(*ahead);
            }
            counts = false;
            ended = std::any_of(replies.begin(), replies.end(), [](const auto& r) { return !r->finish().empty(); });
            for (const auto& r : replies) r->cancel();
        }
        for (const auto& [pass, waited] : before) over = std::max(over, waited.size());
        for (const auto& [pass, met_by] : beside) seen += met_by.size();
        const std::string what = "two replies of " + std::to_string(c.slow) + " ms a step beside prompts held at the second of two stages, " + std::to_string(c.passes) + " passes in flight" + (c.two ? ", two prompts at once" : "");
        std::cout << "server-held: " << what << ": " << seen << " passes of theirs beside " << prompts << " prompts, " << paired.size() << " with another in flight, at most " << over << " before a held pass began there\n" << std::flush;
        require(!ended, what + ": a reply ended before the prompts did");
        require(!c.two || waited_too, what + ": no second prompt waited for that stage");
        require(seen >= kBeside * prompts, what + ": only " + std::to_string(seen) + " passes of theirs ran");
        require(2 * paired.size() > seen, what + ": " + std::to_string(paired.size()) + " of " + std::to_string(seen) + " passes had another in flight");
        // Those in flight as it comes there, and as many formed before it was seen there.
        require(over <= 2 * kPacked, what + ": a held pass began there behind " + std::to_string(over) + " of theirs");
        ++checks;
    }
}

// Replies beside a prompt over three and four stages whose second takes as long as the others together and more, the prompt held or read in chunks (issue 3014; docs/TESTS.md, server-held).
// The prices are told, in the late cases only once the prompt has waited behind three of the replies' passes, and the bound counts passes, so it holds on a slow host.
void replies_beside_slow_stage(Fixture& f) {
    const uint32_t V = uint32_t(tiny35::VOCAB);
    struct Case { bool held; size_t stages, replies, passes; bool late; };
    std::vector<Case> cases;
    for (const bool held : {false, true})
        for (const size_t stages : {3, 4})
            for (const size_t replies : {1, 3, 6})
                for (const size_t passes : {3, 4, 5}) cases.push_back({held, stages, replies, passes, false});
    for (const bool held : {false, true}) cases.push_back({held, 3, 3, 4, true});
    std::string failed;
    for (const Case& c : cases) {
        infer::PlacedModel placed = f.placed(false, c.stages, 8, c.held);
        f.cards[1]->reply_ms = std::chrono::milliseconds(4);
        std::map<uint64_t, std::set<uint64_t>> before;   // by the prompt's pass, the replies' passes in flight while it waited for the second stage
        std::atomic<bool> counts{false}, told{!c.late};
        size_t came = 0;
        {
            server::Scheduler sched(*placed.model, f.tok, 8, 64, c.passes, false, 0, nullptr, 0, true);
            // A held prompt's round plans more passes than one only where a pass costs more than its rows in proportion (held_passes).
            sched.stage_ms = [&](size_t s, const server::PassWork& w) {
                if (!told) return 0.0;
                const double n = double(w.decode_rows);
                double ms = c.held ? 0.05 * n * n : 0.05 * n;
                for (const auto& chunk : w.chunks) ms += 0.005 * double(chunk.rows);
                return s == 1 ? 10 * ms : ms;
            };
            sched.on_flights = [&](const std::vector<server::Flight>& flights) {
                if (!counts) return;
                for (const server::Flight& p : flights) {
                    if (!p.live || p.replies || p.ran != 1) continue;
                    ++came;
                    if (p.recording) continue;
                    std::set<uint64_t>& at = before[p.formed];
                    for (const server::Flight& r : flights)
                        if (r.live && r.replies) at.insert(r.formed);
                    if (at.size() > 3) told = true;
                }
            };
            Runs runs{sched};
            std::vector<std::shared_ptr<server::Request>> replies;
            server::Request::Token t;
            for (uint32_t i = 0; i < c.replies; ++i) {
                replies.push_back(sched.submit(prompt_of(15 + i, 6, V), plain_params_of({{}, 300})));
                for (size_t n = 0; n < 4; n += replies[i]->next(t, Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id) {}
            }
            counts = true;
            collect(*sched.submit(prompt_of(3, 7 * kUbatch, V), plain_params_of({{}, 1})));
            counts = false;
            for (const auto& r : replies) r->cancel();
        }
        size_t over = 0;
        for (const auto& [pass, waited] : before) over = std::max(over, waited.size());
        const std::string what = std::to_string(c.replies) + " replies beside a prompt " + (c.held ? "held" : "in chunks") + " over " + std::to_string(c.stages) + " stages, the second slow" + (c.late ? " and priced late, " : ", ") + std::to_string(c.passes) + " passes in flight";
        std::cout << "server-held: " << what << ": at most " << over << " of theirs before a pass of the prompt began there\n" << std::flush;
        require(came, what + ": no pass of the prompt was seen at the slow stage");
        // Those in flight as it comes there, and as many between the prompt's passes ahead of it.
        if (over > 4 * c.passes) failed += (failed.empty() ? "" : "; ") + what + ": " + std::to_string(over);
        ++checks;
    }
    require(failed.empty(), "the prompt waited behind too many of the replies' passes: " + failed);
}

// A connection whose client reads nothing until it closes, which a short answer does not need.
struct Client {
    http::Socket s;
    explicit Client(uint16_t port) {
        http::platform_init();
        s = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        require(::connect(s, (const sockaddr*)&addr, sizeof(addr)) == 0, "a client could not connect");
    }
    ~Client() { http::close_socket(s); }
};

// An image encoder whose requests stop where their images are about to be decoded, until let go, and are refused there.
struct Stopped final : infer::VisionArchitecture {
    mutable std::mutex m;
    mutable std::condition_variable cv;
    mutable bool reached = false;
    bool go = false;
    uint64_t min_tokens(const image::Params&) const override {
        std::unique_lock<std::mutex> lk(m);
        reached = true;
        cv.notify_all();
        cv.wait(lk, [&] { return go; });
        throw std::runtime_error("no image is decoded here");
    }
    image::Params preprocess(std::optional<uint64_t>) const override { return {}; }
    uint64_t max_tokens(const image::Params&) const override { return 0; }
    size_t tokens(uint32_t, uint32_t) const override { return 0; }
    infer::EncodeBound bound(const image::Params&) const override { return {}; }
    infer::VisionPositions positions() const override { return infer::VisionPositions::grid; }
    infer::ImageTokenTexts token_texts() const override { return {}; }
    infer::EncoderPlan plan(const infer::TensorIndex&) const override { return {}; }
    void fill_tables(std::vector<std::vector<float>>&) const override {}
    infer::EncodeInputs inputs(uint32_t, uint32_t) const override { return {}; }
    size_t pieces(size_t) const override { return 1; }
    void encode(const infer::EncodeStep&, size_t) const override {}
};

// The prompts an idle server's first pass reads where it starts with one submitted and another still on its way, which its route has read (Scheduler::Coming).
// 0 where the attempt does not show that order: the other was submitted before the server began, or its route may have read it only after the first was submitted.
size_t read_with_coming(Fixture& f, const chat::ChatFormat& format, const http::Request& other) {
    infer::PlacedModel placed = f.placed(false);
    server::Config cfg;
    cfg.max_seqs = kSeqs;
    server::Scheduler sched(*placed.model, f.tok, kSeqs, 64, 2, false, 0, nullptr, 0, false);
    std::shared_ptr<server::Request> one;
    size_t first = 0;
    Clock::time_point read = Clock::time_point::max();   // when the route had read the other, at the latest
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        const Clock::time_point now = Clock::now();
        if (!first) first = t.requests.size();
        for (const server::Request* r : t.requests)
            if (r != one.get()) {
                const auto times = r->timings();
                read = std::min(read, now - std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(times.prepared_ms + times.queued_ms)));
            }
    };
    server::Api api(*placed.model, f.tok, format, sched, cfg);
    http::Listener listener("127.0.0.1", 0);
    std::atomic<bool> begun{false};
    std::thread sent([&] {
        Client client(listener.port());
        http::Connection c = listener.accept();
        begun = true;
        api.handle(c, other, [] {});
    });
    while (!begun) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    // The first has been on its way for a minute, so the server may wait as long for the other.
    const Req r{prompt_of(5, kUbatch, uint32_t(tiny35::VOCAB)), 2};
    const Clock::time_point submitted = Clock::now();
    one = sched.submit(r.prompt, plain_params_of(r), std::numeric_limits<size_t>::max(), 0, submitted - std::chrono::seconds(60));
    const bool on_its_way = sched.stats().queued == 1;
    {
        Runs runs{sched};
        drain(*one);
        sent.join();
    }
    return on_its_way && (first > 1 || read <= submitted) ? first : 0;
}

// Two requests sent together are read in one pass, the first submitted waiting for the one its connection has read already.
// One whose image is being decoded holds nobody up, however long it has been underway, and one sent alone waits for nobody, itself included.
void sent_together(Fixture& f) {
    backend::BackendPtr cpu = backend::make_cpu_backend();
    const auto stopped = std::make_shared<Stopped>();
    infer::Vision vision;
    vision.encoder = std::make_unique<infer::VisionEncoder>(stopped, std::vector<infer::TensorView>{}, *cpu, backend::Dtype::f32);
    const chat::ChatFormat format = chat::chat_format("{% for m in messages %}{{ m['role'] }}{% endfor %}", "", "");
    const auto post = [](const std::string& path, const std::string& body) {
        http::Request r;
        r.method = "POST", r.path = path, r.body = body;
        return r;
    };
    // The padding is read before the prompt is, so a request is on its way for as long as it takes.
    const auto padded = [&](size_t n) {
        std::string pad = "0";
        for (size_t i = 1; i < n; ++i) pad += ",0";
        return post("/v1/generate", "{\"prompt\":\"" + std::string(kUbatch, 'C') + "\",\"max_tokens\":2,\"temperature\":0,\"pad\":[" + pad + "]}");
    };
    const http::Request other = padded(1500000);
    size_t read = 0, attempts = 0;
    for (const Clock::time_point end = Clock::now() + std::chrono::seconds(60); !read && Clock::now() < end; ++attempts) read = read_with_coming(f, format, other);
    std::cout << "server-held: two prompts sent together: " << attempts << " attempts\n";
    require(read, "two prompts sent together: none was on its way as the server began, in " + std::to_string(attempts) + " attempts");
    require(read == 2, "two prompts sent together: the first pass read " + std::to_string(read) + " prompts");
    ++checks;
    enum Case { image, alone };
    for (const Case sends : {image, alone}) {
        const std::string what = sends == image ? "a prompt beside one whose image is being decoded" : "a prompt sent alone";
        infer::PlacedModel placed = f.placed(false);
        size_t first = 0;
        server::Request::Timings times;   // of the first request read
        server::Config cfg;
        cfg.max_seqs = kSeqs;
        if (sends == image) cfg.vision = &vision;
        {
            server::Scheduler sched(*placed.model, f.tok, kSeqs, 64, 2, false, 0, nullptr, 0, false);
            sched.on_retire = [&](const server::Scheduler::Retired& t) {
                if (!first) first = t.requests.size(), times = t.requests[0]->timings();
            };
            server::Api api(*placed.model, f.tok, format, sched, cfg);
            Runs runs{sched};
            http::Listener listener("127.0.0.1", 0);
            const auto serve = [&](const http::Request& r) {
                Client client(listener.port());
                http::Connection c = listener.accept();
                api.handle(c, r, [] {});
            };
            const http::Request pictured = post("/v1/chat", "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AAAA\"}}]}]}");
            const http::Request lone = padded(sends == image ? 1 : 1000000);
            if (sends == image) {
                std::thread sent([&] { serve(pictured); });
                std::unique_lock<std::mutex> lk(stopped->m);
                const bool reached = stopped->cv.wait_for(lk, std::chrono::seconds(60), [&] { return stopped->reached; });
                lk.unlock();
                std::this_thread::sleep_for(std::chrono::seconds(reached ? 3 : 0));
                const Clock::time_point at = Clock::now();
                serve(lone);
                const double waited = std::chrono::duration<double>(Clock::now() - at).count();
                lk.lock();
                stopped->go = true;
                lk.unlock();
                stopped->cv.notify_all();
                sent.join();
                require(reached, what + ": the image's request never came to its decode");
                require(waited < 2, what + ": it waited " + std::to_string(waited) + " s");
            } else {
                serve(lone);
            }
        }
        std::cout << "server-held: " << what << ": " << times.prepared_ms << " ms preparing, " << times.queued_ms << " ms queued\n";
        require(first == 1, what + ": the first pass read " + std::to_string(first) + " prompts");
        require(sends != alone || times.queued_ms < times.prepared_ms / 2, what + ": it waited " + std::to_string(times.queued_ms) + " ms after " + std::to_string(times.prepared_ms) + " ms of preparing");
        ++checks;
    }
}

// An idle server's first request that has an image waits for no other, however long its own images took to prepare (Scheduler::gather).
void image_first(Fixture& f) {
    infer::PlacedModel placed = f.placed(false);
    server::Scheduler sched(*placed.model, f.tok, kSeqs, 64, 2, false, 0, nullptr, 0, false);
    Req r{prompt_of(5, 2 * kUbatch, uint32_t(tiny35::VOCAB)), 2};
    infer::MediaRun run;
    run.first = 4, run.rows = 4, run.grid_h = 2, run.grid_w = 2, run.digest[0] = 1;
    run.encoded = std::make_shared<const std::vector<float>>(run.rows * tiny35::E, 0.1f);
    r.images = {run};
    const Clock::time_point begin = Clock::now(), received = begin - std::chrono::seconds(20);
    const server::Scheduler::Coming coming(sched, received);
    Runs runs{sched};
    collect(*sched.submit(r.prompt, plain_params_of(r), std::numeric_limits<size_t>::max(), 0, received, {}, images_of(r)));
    const double took = std::chrono::duration<double>(Clock::now() - begin).count();
    require(took < 10, "a first request with an image waited for another: its reply took " + std::to_string(took) + " s");
    ++checks;
}

// An idle server's lone request waits for nobody, however long it took to prepare (Scheduler::gather).
void lone_request(Fixture& f) {
    const Req r{prompt_of(5, 2 * kUbatch, uint32_t(tiny35::VOCAB)), 2};
    infer::PlacedModel placed = f.placed(false);
    server::Scheduler sched(*placed.model, f.tok, kSeqs, 64, 2, false, 0, nullptr, 0, false);
    const Clock::time_point begin = Clock::now();
    Runs runs{sched};
    collect(*sched.submit(r.prompt, plain_params_of(r), std::numeric_limits<size_t>::max(), 0, begin - std::chrono::seconds(20)));
    const double took = std::chrono::duration<double>(Clock::now() - begin).count();
    require(took < 10, "a lone first request waited: its reply took " + std::to_string(took) + " s");
    ++checks;
}

// A server's scheduler and routes with a client of the health route.
struct Polled {
    server::Config cfg;
    const chat::ChatFormat format = chat::chat_format("{% for m in messages %}{{ m['role'] }}{% endfor %}", "", "");
    server::Scheduler sched;
    server::Api api;
    http::Listener listener{"127.0.0.1", 0};
    std::atomic<bool> asked{false};   // a poll is in the route
    Polled(infer::Model& model, const bpe::Tokenizer& tok) : cfg(config()), sched(model, tok, kSeqs, 64, 2, false, 0, nullptr, 0, false), api(model, tok, format, sched, cfg) {}
    static server::Config config() {
        server::Config c;
        c.max_seqs = kSeqs;
        return c;
    }
    // The route's whole answer, to the end of its connection, or nothing for a client that has `left` before the route is asked.
    std::string health(bool left = false) {
        std::optional<Client> client(std::in_place, listener.port());
        {
            http::Connection c = listener.accept();
            if (left) client.reset();
            http::Request r;
            r.method = "GET", r.path = "/v1/health";
            asked = true;
            api.handle(c, r, [] {});
        }
        std::string got;
        char part[4096];
        for (int n; client && (n = (int)::recv(client->s, part, sizeof(part), 0)) > 0;) got.append(part, size_t(n));
        return got;
    }
};

// Whether a health reply has the status and the word for it.
bool health_is(const std::string& reply, const char* status, const char* word) {
    return reply.rfind(std::string("HTTP/1.1 ") + status, 0) == 0 && reply.find(std::string("{\"status\":\"") + word + "\"") != std::string::npos;
}

// While a pass waits on its card past the limit the health route answers 503 with the card's name, and 200 again once the wait has ended, with the reply whole.
void stuck_card(Fixture& f) {
    infer::PlacedModel placed = f.placed(false);
    f.card->long_waits.device = "card:7";
    f.card->long_waits.limit = std::chrono::milliseconds(20);
    Polled server(*placed.model, f.tok);
    Runs runs{server.sched};
    // Cleared before the scheduler is joined, also where a check throws.
    struct Clear {
        HeldCard& card;
        ~Clear() { card.stuck = false; }
    } clear{*f.card};
    const std::string before = server.health();
    f.card->stuck = true;
    const Req r{prompt_of(5, 2 * kUbatch, uint32_t(tiny35::VOCAB)), 2};
    const auto reply = server.sched.submit(r.prompt, plain_params_of(r), std::numeric_limits<size_t>::max(), 0, Clock::now());
    for (const Clock::time_point until = Clock::now() + std::chrono::seconds(20); !f.card->long_waits.seconds() && Clock::now() < until;) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const std::string during = server.health();
    f.card->stuck = false;
    collect(*reply);
    const std::string after = server.health();
    require(health_is(before, "200", "ok"), "the health is not ok before a card is stuck: " + before);
    require(health_is(during, "503", "waiting") && during.find("\"waiting\":{\"device\":\"card:7\",\"waited_s\":") != std::string::npos, "the health does not name the card that does not answer: " + during);
    require(health_is(after, "200", "ok"), "the health is not ok after the wait ended: " + after);
    ++checks;
}

// The health route gives the time a card's driver kept the queues stopped, and names no device whose driver does not say.
void stopped_queues(Fixture& f) {
    infer::PlacedModel placed = f.placed(false);
    f.card->held_queues.device = "card:7";
    Polled server(*placed.model, f.tok);
    const std::string before = server.health();
    f.card->held_queues.take({354, "because a test says so"});
    const std::string after = server.health();
    require(before.find("\"held_queues\":{\"since_start\":[]}") != std::string::npos, "the health names a card whose driver does not say: " + before);
    require(health_is(after, "200", "ok") && after.find("\"held_queues\":{\"since_start\":[{\"device\":\"card:7\",\"ms\":354}]}") != std::string::npos, "the health does not give the time the queues were stopped: " + after);
    ++checks;
}

// While a round holds the scheduler's lock and waits on its card, a health poll that came before the limit is answered 503 once the limit has passed, and one whose client has left ends before it.
void stuck_round(Fixture& f) {
    for (const bool left : {true, false}) {
        infer::PlacedModel placed = f.placed(false, 1, kSeqs, true, kSeqs);
        HeldCard& card = *f.card;
        card.long_waits.device = "card:7";
        if (!left) card.long_waits.limit = std::chrono::seconds(1);
        Polled server(*placed.model, f.tok);
        Runs runs{server.sched};
        std::future<std::string> poll;
        // Let go before the poll and the scheduler are joined, also where a check throws.
        struct Go {
            HeldCard& card;
            ~Go() { card.stuck = false, card.caught = HeldCard::Caught::none; }
        } end{card};
        // Every request leaves a donor of a block, twice as many as are kept, so rounds drop donors, which waits for the card under the lock (Model::settle).
        // None gets past its first routed step before all are queued and the card catches the round's waits.
        card.stuck = true;
        std::vector<std::shared_ptr<server::Request>> replies;
        for (uint32_t i = 0; i < 2 * kSeqs; ++i) {
            const Req r{prompt_of(3 + i, 10 * kUbatch, uint32_t(tiny35::VOCAB)), 2};
            replies.push_back(server.sched.submit(r.prompt, plain_params_of(r), std::numeric_limits<size_t>::max(), 0, Clock::now()));
        }
        card.round = runs.thread.get_id();
        card.caught = HeldCard::Caught::next;
        card.stuck = false;
        // A caught wait is the one looked for where the lock stays taken: a recorder gives it back between two tries, and a round stopped in this wait does not.
        bool holds = false;
        for (const Clock::time_point until = Clock::now() + std::chrono::seconds(60); !holds && Clock::now() < until; std::this_thread::sleep_for(std::chrono::milliseconds(1))) {
            if (card.caught != HeldCard::Caught::held) continue;
            int tries = 0;
            holds = !server.sched.stats([&] { return ++tries > 50; });
            if (!holds) card.caught = HeldCard::Caught::next;
        }
        require(holds, "no round waited on its card while it held the scheduler's lock");
        poll = std::async(std::launch::async, [&] { return server.health(left); });
        // The wait's time starts once the poll is in the route.
        while (!server.asked && poll.wait_for(std::chrono::milliseconds(1)) != std::future_status::ready) {}
        card.caught = HeldCard::Caught::timed;
        const bool ended = poll.wait_for(std::chrono::seconds(20)) == std::future_status::ready;
        card.caught = HeldCard::Caught::none;
        poll.wait();
        for (const auto& r : replies) collect(*r);
        require(ended, left ? "a health poll whose client has left keeps its place while a round holds the lock" : "a health poll from before the limit is not answered once the limit has passed");
        const std::string got = poll.get();
        require(left || (health_is(got, "503", "waiting") && got.find("\"device\":\"card:7\"") != std::string::npos), "a health poll from before the limit does not name the card: " + got);
        ++checks;
    }
}

}  // namespace

int main() {
    try {
        Fixture f;
        chains_beside_held(f);
        chains_in_step(f);
        replies_beside_held();
        replies_beside_slow_stage(f);
        sent_together(f);
        image_first(f);
        lone_request(f);
        stuck_card(f);
        stopped_queues(f);
        stuck_round(f);
        std::cout << "server-held: " << checks << " checks pass\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
