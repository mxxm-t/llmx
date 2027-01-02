// The scheduler's policy core (server/policy.hpp) by hand, then its round under a simulated executor in random schedules (docs/TESTS.md).
// `llmx-server-passes-test N` runs N schedules, 2000 by default; `--replay FILE` or `--load NAME` replays loads under each share rule instead (docs/SERVER.md, Prompt shares).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/json.hpp"
#include "server/policy.hpp"

namespace {

size_t checks = 0;

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

// No stage's line at any band, so a lone prompt takes the cut without prices.
std::vector<infer::StageLine> unpriced_lines(size_t) { return {}; }

constexpr size_t npos = (size_t)-1;

// make_room over counts that share nothing, as the simulation's ledger keeps them: a donor gives its blocks, a paused request its reservation (`needs`) less what it keeps, and with its donor that too.
server::Taken room_of(const std::vector<size_t>& pool, const std::vector<size_t>& reserved, const std::vector<std::vector<size_t>>& donors, size_t keep, bool keep_first, const std::vector<server::Holder>& active,
                      const std::vector<std::vector<size_t>>& needs, uint64_t after, bool preempt, const std::vector<size_t>& need) {
    std::vector<size_t> free(pool.size());
    for (size_t s = 0; s < pool.size(); ++s) free[s] = pool[s] - reserved[s];
    std::vector<size_t> order(donors.size());
    for (size_t d = 0; d < order.size(); ++d) order[d] = d;
    return server::make_room(free, order, keep, keep_first, active, after, preempt, need, [&](const server::Taken& t) {
        std::vector<size_t> g(pool.size(), 0);
        for (size_t d : t.donors) server::add(g, donors[d]);
        for (const auto& [i, with] : t.paused) {
            server::add(g, server::less(needs[i], active[i].kept));
            if (with) server::add(g, active[i].kept);
        }
        return g;
    });
}

// A stage's time in milliseconds as a replay prices it (docs/SERVER.md, Prompt shares): a replies' pass, a chunk pass's fixed time, a prompt row by its depth and each further row class.
// The defaults fit Qwen3.8-Flash-Next's stage device times over four MI50s in two stages of two (docs/STATUS.md, the serving rework); a reply's further rows and a further class are estimates.
struct Prices {
    double reply_ms = 11.9, reply_row_ms = 3.25, reply_depth_ms = 7.9e-6;
    double chunk_ms = 46, row_ms = 0.48, row_depth_ms = 3.99e-6, class_ms = 5;
    static size_t row_class(size_t extent) { return extent <= 1 ? 0 : (std::min<size_t>(extent, 512) + 63) / 64; }
};

// The share rules the replay measures against the server's, a rule that orders the ready prompts or one that gives each a part (docs/SERVER.md, Prompt shares).
// `part` is the oldest's part or floor, `age` and `wait_ms` least remaining's aging and idle bound, and `short_rows` what today's order reads first.
struct Share {
    enum class Rule { today, oldest_first, oldest_keeps, equal, least_remaining, least_remaining_floor, least_attained };
    Rule rule = Rule::oldest_first;
    double part = 0.75;
    double age = 0;
    double wait_ms = 10000;
    size_t short_rows = 0;
};
// Each ready prompt's part of prompt time under a rule that divides it, by index into `p` in arrival order; empty for a rule that orders.
std::vector<double> share_parts(const Share& s, const std::vector<server::ReadyPrompt>& p) {
    using R = Share::Rule;
    if (s.rule != R::oldest_keeps && s.rule != R::equal && s.rule != R::least_remaining_floor) return {};
    std::vector<double> parts(p.size(), 0.0);
    if (p.size() == 1) parts[0] = 1;
    if (p.size() < 2) return parts;
    if (s.rule == R::equal) {
        std::fill(parts.begin(), parts.end(), 1.0 / (double)p.size());
        return parts;
    }
    size_t other = 1;
    if (s.rule == R::least_remaining_floor)
        for (size_t i = 2; i < p.size(); ++i)
            if (p[i].remaining_ms < p[other].remaining_ms) other = i;
    parts[0] = s.part;
    parts[other] = 1 - s.part;
    return parts;
}
// The prompt the next chunk goes to, an index into `p` (in arrival order): by the rule's order, or under a rule that divides, the largest credit (charge_share), the oldest of equals.
// `attained` is the stage time each has had, which least_attained reads.
size_t next_prompt(const Share& s, const std::vector<server::ReadyPrompt>& p, const std::vector<double>& credit, const std::vector<double>& attained = {}) {
    using R = Share::Rule;
    if (p.empty()) return 0;
    const auto least = [&](auto key) {
        size_t best = 0;
        for (size_t i = 1; i < p.size(); ++i)
            if (key(i) < key(best)) best = i;
        return best;
    };
    switch (s.rule) {
    case R::today:
        for (size_t i = 0; i < p.size(); ++i)
            if (p[i].remaining_rows <= s.short_rows) return i;
        return 0;
    case R::oldest_first:
        return 0;
    case R::least_remaining: {
        if (s.age == 0) return server::next_prompt(p, s.wait_ms);
        size_t idle = p.size();
        for (size_t i = 0; i < p.size(); ++i)
            if (p[i].idle_ms >= s.wait_ms && (idle == p.size() || p[i].idle_ms > p[idle].idle_ms)) idle = i;
        if (idle < p.size()) return idle;
        return least([&](size_t i) { return p[i].remaining_ms - s.age * p[i].idle_ms; });
    }
    case R::least_attained:
        return least([&](size_t i) { return i < attained.size() ? attained[i] : 0.0; });
    default: {
        // The largest credit among the prompts the rule gives a part, so one it gives none is never read by a rounding of the others' credits.
        const std::vector<double> parts = share_parts(s, p);
        const auto of = [&](size_t i) { return i < credit.size() ? credit[i] : 0.0; };
        size_t best = p.size();
        for (size_t i = 0; i < p.size(); ++i)
            if (parts[i] > 0 && (best == p.size() || of(i) > of(best))) best = i;
        return best < p.size() ? best : 0;
    }
    }
}
// A chunk of `ms` given to prompt `served`: under a rule that divides, every ready prompt's credit grows by its part of it and the served one's falls by all of it.
void charge_share(const Share& s, const std::vector<server::ReadyPrompt>& p, std::vector<double>& credit, size_t served, double ms) {
    const std::vector<double> parts = share_parts(s, p);
    if (parts.empty()) return;
    credit.resize(p.size(), 0.0);
    for (size_t i = 0; i < p.size(); ++i) credit[i] += parts[i] * ms;
    credit[served] -= ms;
}

// A replay's rule (docs/SERVER.md, The service rule) and what it measures: the share rule, the reply objective, the decode columns, each stage's price table and each prompt's credit.
struct Service {
    Share share{Share::Rule::least_remaining, 0.75, 0, server::kPromptWaitMs};
    double rate = server::kReplyTokensPerSecond;
    size_t met = 0, unmet = 0;   // passes formed while replies and prompt work both waited, by whether the objective left a chunk room
    size_t columns = 16;
    double record_ms = 0.2;
    Prices prices;
    double slow_from = 0, slow_to = 0, slow_ms = 0;   // a pass with both replies and prompt rows that a stage starts in this time takes that much longer there
    std::vector<double> replied;                       // the starts of the replies' own passes at the last stage
    std::vector<server::PriceTable> tables;
    std::map<uint64_t, double> credit;
    std::vector<double> gaps;   // every gap between two tokens of a request
    std::vector<std::pair<double, double>> gaps_at;   // each of those gaps by the time it ended
    size_t chunk_passes = 0, chunk_rows = 0;
    double step_tokens = 1;   // the replies' tokens a step the rule plans by, a drafting reply's mean (StepTokens)
    // At the first stage, between two passes carrying replies while a prompt also reads: the passes with prompt rows met and their prompt rows' stage time.
    std::vector<size_t> met_passes;
    std::vector<double> met_ms, met_steps;   // met_steps: the time from one of those passes to the next at the first stage, a reply's step while a prompt reads
    size_t met_now = 0;
    double met_ms_now = 0, budget_ms = 0, step_at = 0;
};

// The scheduler's round over the policy core, driven by a simulated executor: stage s runs on device s for a random time, the host waiting for a handoff before recording the next stage and for a last stage before it samples.
// The pools, the growth rule, make_room, the round's stages and the logits rows are the scheduler's own functions, and the order of the round's steps is the scheduler's run restated here.
struct Sim {
    struct Req {
        uint64_t id = 0, admission = 0, donor = 0;   // donor: the one its last pause left, which it takes back if it is still there
        uint64_t line = 0;                           // its place in the line of what waits: its submission's number, 0 once paused for another's growth, a new number once it gave the pool's edge up
        size_t edge = 0;                             // growth steps it took, its admission one of them, while an uncapped request was paused
        bool uncapped = false, stalled = false, cancel = false;
        bool job = false;                                     // a job reading a turn ahead (docs/SERVER.md, The service rule): prompt rows alone, no token, ending once they are read
        size_t prompt = 0, max_tokens = 0, gen = 0, len = 0;   // len: what its cache holds, a pass in flight's rows not counted
        std::vector<size_t> in;                               // the slots of its passes in flight, oldest first: one, or a prompt's consecutive slices (docs/MULTI-DEVICE.md, phase 4)
        uint64_t since = 0, cancelled = 0;                    // the round it last got a token or could not, and the round its cancel was first seen in
        uint64_t landed = 0;                                  // the formation order of the last pass it left flight from
        bool beside_prompts = false;                          // prompt work waited in some round since it last got a token, which the service rule packs its pass beside
        // A read of its history from disk (docs/design/DISK-TIER.md, Restore): whether it has one, the round the read ends, failed or not, and the round its bound passes; it waits while both are ahead.
        bool reads = false, read_fails = false;
        uint64_t read_end = 0, bound = 0;
        std::vector<size_t> need;
        // Under a replay: the history its first admission forks, its place in the load, its times and its longest wait for rows while ready.
        size_t base = 0, tag = 0;
        double arrived = 0, first_at = -1, last_token = -1, rows_at = 0, attained = 0, worst_wait = 0, ended_at = 0;
        size_t chunks = 0, rides = 0, refused = 0;   // its slices in chunks' turns and those that rode a replies' pass, and the formations whose prices refused it a ride
        size_t history() const { return prompt + gen; }
        bool decoding() const { return gen && len + 1 == history(); }
    };
    struct Donor {
        uint64_t id = 0;
        size_t len = 0;
        std::vector<size_t> blocks;
    };
    struct Pass : server::Flight {
        size_t base = 0, want = 0, decoders = 0;
        uint64_t born = 0;           // the round it was formed in
        std::vector<uint64_t> ids;   // by entry
        std::vector<size_t> rows;
        std::vector<char> wants;
        double ready = 0;            // when its last recorded stage ends on its device
        std::vector<size_t> from, extent;   // by entry, the history it found and its extent, which a replay prices it by
    };
    size_t S, P, lap, max_seqs = 4, ubatch = 16, fail_per_mille = 2;
    std::vector<size_t> failed_now;   // the slots a failure emptied in this round's steps
    uint64_t formed_before = 0;       // the passes formed before this round's steps
    // A model whose layers keep a recurrent state and no checkpoint slots: each active request holds one of max_seqs state slots, and no request leaves a donor.
    bool stateful = false;
    // Turns at the pool's edge (server::Growth::yields): whether a yielding request's history can be kept, as with a host tier that has room, and the steps of a turn.
    bool tier = false;
    size_t turn_steps = 1, yields = 0;
    server::Pools pools{{64, 32}, {64, 128}};
    server::Growth growth{16};
    std::vector<size_t> reserved{0, 0};
    std::vector<Donor> donors;               // oldest first
    std::vector<Req> queue, active, paused;  // active and paused in order of first admission
    std::vector<Pass> slots;
    server::ShareHold share;   // the replay's, as the scheduler keeps it
    server::ReplyDebt debt;    // likewise
    std::vector<char> host;                  // per stage, whether it runs on the host, whose stages the round records after its device stages
    // A stage recorded on a thread of its own, as a tensor group's is (the scheduler's recorders): its recording takes 0 to `slow` rounds, the round going on meanwhile, and now and then fails as it ends.
    // Half of those schedules are a layer split's, whose stage of one device goes to its thread only while another pass is in flight (recorded_apart).
    std::vector<char> threaded;
    bool grouped = true;
    void clear(Pass& p) { p = Pass{}; }
    // Under a replay the stages take the prices' times, each starting once its device is free, the pass's stage before has ended and the host has recorded it; null otherwise.
    Service* service = nullptr;
    Service rule;            // the rule's constants and credits where no replay gives its own
    std::vector<Req> done;   // under a replay, every request that ended
    struct Recording {
        bool busy = false, fails = false;
        size_t slot = 0;
        uint64_t until = 0;
        double post = 0;   // the host's clock when the post was taken, which places an urgent post on the device (urgent_stage)
    };
    std::vector<Recording> recording;
    std::vector<Recording> urgent;   // per stage, the replies' pass posted while its recorder records a chunk, recorded between two of its groups (Recorder::urgent)
    size_t layers = 24;              // layers a stage, the groups a chunk's stage is recorded in
    size_t urgent_taken[2] = {0, 0};   // replies' passes recorded between a chunk's groups, on a single device's stage and on a tensor group's
    size_t urgent_first = 0, formed_beside = 0;   // of those, the ones at the first stage, and replies' passes formed while a chunk was recorded there
    std::vector<size_t> urgent_at;   // per stage, the replies' passes recorded between a chunk's groups there
    size_t slow = 0, recorded = 0, record_failures = 0, held_formations = 0, continued_passes = 0, replies_passes = 0, chunk_passes = 0, quick_rides = 0, jobs_passes = 0;
    // Slices formed behind a ride in flight, rides a failed slice behind them took along, those that took another slice too, rides that failed with a slice behind them, and rounds that held a prompt back for its ride.
    size_t rides_followed = 0, rides_undone = 0, rides_undone_with_more = 0, rides_failed = 0, rides_held = 0;
    // Formations in which a slow stage kept a replies' pass back that as many equal stages would let go.
    size_t slow_turns = 0;
    bool quick_turn = true;   // whether the next replies' pass may take the quick prompt, every other one (Scheduler::form_round)
    bool last_ride = false;   // whether the last replies' pass carried one
    server::LogitRows rows;
    std::vector<double> device_free;
    std::vector<std::array<uint64_t, 2>> device_last;   // per device, the formation order of the last pass of each kind it ran: chunk passes, then replies' passes
    double clock = 0;
    uint64_t replies_failed = 0;   // the last round a failure took a replies' pass
    uint64_t round_no = 0, formed = 0, next_id = 1, admissions = 0, donor_ids = 0, first_admitted = 0;
    uint64_t waiter = 0, waited = 0, waiting_from = 0;   // the oldest request while its plan waits on a request in flight, that request, and the round it first waited
    size_t ended = 0, stalls = 0, pauses = 0, taken_back = 0, waits = 0, resolved = 0, failures = 0, flying_cancels = 0, unrecorded_cancels = 0;
    size_t passed_reads = 0, reads_past_bound = 0, failed_reads = 0;   // requests admitted past one waiting for its read, reads given up at their bound, reads that failed
    std::mt19937 rng;
    std::string at;   // what the simulation was doing, for a failure's message

    Sim(uint32_t seed, size_t stages, size_t passes) : S(stages), P(passes), lap(stages + passes - 1), rng(seed) {
        slots.resize(P);
        host.assign(S, 0);
        threaded.assign(S, 0);
        recording.assign(S, Recording{});
        urgent.assign(S, Recording{});
        device_free.assign(S, 0.0);
        device_last.assign(S, {0, 0});
        rows = server::logit_rows(P, max_seqs);
    }
    // A small random configuration, so schedules pause, stall and hold often.
    void randomize() {
        max_seqs = 2 + rng() % 7;
        ubatch = rng() % 2 ? 16 : 4;
        const size_t b = rng() % 2 ? 4 : 8;
        pools.block_tokens = {b, 2 * b};
        pools.blocks = {12 + rng() % 36, 0};
        pools.blocks[1] = pools.blocks[0] / 2 + rng() % 4;
        growth.tokens = b * (1 + rng() % 4);
        rows = server::logit_rows(P, max_seqs);
        stateful = rng() % 4 == 0;
        tier = !stateful && rng() % 2;
        turn_steps = 1 + rng() % 3;
        // Now and then one stage runs on the host, and now and then every one, as a split over CPUs.
        const size_t h = rng() % 8;
        if (h < 2) host[rng() % S] = 1;
        else if (h == 2) host.assign(S, 1);
        // One schedule in three records every stage on a thread of its own, each recording 0 to 2 rounds long; a stage's every step then takes up to slow + 1 rounds, and so does a lap.
        if (rng() % 3 == 0) {
            threaded.assign(S, 1);
            grouped = rng() % 2;
            layers = 1 + rng() % 48;
            // A layer split's first stage receives nothing and has no thread.
            if (!grouped) threaded[0] = 0;
            slow = rng() % 3;
            lap *= slow + 1;
            // Formation waits for the first stage's recorder, a stage's time more before a pass's first step.
            lap += slow + 1;
        }
    }

    // A pool of longer prompts and priced stages, for the quick rule, with failures ten times as often.
    void slow_replies() {
        ubatch = 64;
        fail_per_mille = 20;
        pools.block_tokens = {16, 32};
        growth.tokens = 16;
        price();
    }
    // The stages' prices drawn anew: replies so slow that mostly no slice fits their gap, and each row class measured at no, one or two steps. In one draw of three a stage takes 2 to 9 times the others.
    void price() {
        rule.tables.assign(S, server::PriceTable{});
        const double reply = 20.0 + (double)(rng() % 100), step = reply + (double)(rng() % 400);
        std::vector<double> times(S, 1.0);
        if (rng() % 3 == 0) times[rng() % S] = 2.0 + (double)(rng() % 8);
        for (size_t s = 0; s < S; ++s) rule.tables[s].decode[{0, 1}] = {times[s] * reply, times[s] * reply, 3, 1};
        for (size_t cls = 1; cls <= 4; ++cls)
            for (size_t rows = server::kPieceStep, last = rng() % 3 * server::kPieceStep; rows <= last; rows += server::kPieceStep)
                for (size_t band = 0; band <= server::depth_band(limit()); ++band)
                    for (size_t s = 0; s < S; ++s) rule.tables[s].chunks[{cls, band, rows}] = {times[s] * step * (double)(rows / server::kPieceStep), times[s] * step, 1, 1};
    }

    // Whether a pass waits for the first stage's recorder or is being recorded there, when no other is formed behind it.
    bool first_stage_held() const {
        if (!threaded[0]) return false;
        for (const Pass& p : slots)
            if (p.live && p.ran == 0) return true;
        return false;
    }
    // Whether the first stage's recorder holds a chunk, with no urgent post, and no other pass waits there, so a replies' pass formed now goes between two of its groups (Scheduler::first_stage_paced).
    bool first_stage_paced() const {
        if (!threaded[0] || !recording[0].busy || urgent[0].busy || slots[recording[0].slot].replies) return false;
        for (size_t k = 0; k < slots.size(); ++k)
            if (slots[k].live && slots[k].ran == 0 && k != recording[0].slot) return false;
        return true;
    }

    // The prompt work the first stage runs between two passes carrying replies: a replies' pass closes a step, a pass with prompt rows adds their part of its time.
    void meet(const Pass& p, double start, double ms) {
        Service& v = *service;
        size_t prompt_rows = 0;
        for (size_t e = 0; e < p.ids.size(); ++e) prompt_rows += p.extent[e] != 1 ? p.rows[e] : 0;
        double chunk = ms;
        if (p.decoders) {
            Pass alone = p;
            alone.ids.resize(p.decoders);
            alone.rows.resize(p.decoders);
            alone.from.resize(p.decoders);
            alone.extent.resize(p.decoders);
            chunk = prompt_rows ? ms - stage_ms(alone) : 0;
        }
        if (prompt_rows) {
            ++v.met_now;
            v.met_ms_now += chunk;
        }
        if (!p.decoders) return;
        if (v.met_now) {
            v.met_passes.push_back(v.met_now);
            v.met_ms.push_back(v.met_ms_now);
            v.met_steps.push_back(start - v.step_at);
        }
        v.step_at = start;
        v.met_now = 0;
        v.met_ms_now = 0;
    }

    // What a stage's device or thread does with the pass once it is recorded, from `at` where the caller places it on the device (urgent_stage); its start.
    double recorded_stage(Pass& p, size_t s, double at = -1) {
        if (service) {
            const double start = at >= 0 ? at : std::max({clock, device_free[s], s ? p.ready : 0.0});
            const bool slow = p.decoders && p.ids.size() > p.decoders && start >= service->slow_from && start < service->slow_to;
            const double ms = stage_ms(p) + (slow ? service->slow_ms : 0.0);
            p.ready = start + ms;
            if (at < 0) device_free[s] = p.ready;
            if (s + 1 == S && p.decoders == p.ids.size()) service->replied.push_back(start);
            service->tables[s].observe(work_of(p), ms);
            if (!s) meet(p, start, ms);
            clock = host[s] ? p.ready : clock + service->record_ms;
            ++p.ran;
            return start;
        }
        if (s) clock = std::max(clock, p.ready);
        size_t n = 0;
        for (size_t r : p.rows) n += r;
        const double start = at >= 0 ? at : std::max(clock, device_free[s]);
        p.ready = start + (0.5 + (double)(rng() % 100) / 100.0) * (1.0 + 0.05 * (double)n);
        if (at < 0) device_free[s] = p.ready;
        clock = host[s] ? p.ready : clock + 0.05;
        ++p.ran;
        return start;
    }

    // A replies' pass taken between two groups of the chunk on stage s, which runs over [cs, ce) on its device in `layers` groups: it starts where the groups queued when the host took it at `post` end, kQueuedGroups past the device's group then.
    // Its residual arriving later moves it to the next group's end, and past the chunk's end it goes after the chunk; the chunk's end shifts by it, and the wait is held to kQueuedGroups groups.
    void urgent_stage(Pass& p, size_t s, double post, double cs, double ce, size_t chunk_slot) {
        const double g = (ce - cs) / (double)layers, k = (double)infer::kQueuedGroups;
        if (!(g > 0)) {
            recorded_stage(p, s);
            return;
        }
        const double base = std::max(post, cs), ready = s ? p.ready : 0.0;
        double t = cs + (std::floor((base - cs) / g) + k) * g;
        if (ready > cs) t = std::max(t, cs + std::ceil((ready - cs) / g) * g);
        const bool between = t < ce;
        if (!between) t = std::max(ce, ready);
        const double start = recorded_stage(p, s, t), ms = p.ready - start;
        require(start - std::max(base, ready) <= k * g + 1e-9, at + ": a replies' pass waited past " + std::to_string(infer::kQueuedGroups) + " groups of the chunk its stage records");
        device_free[s] = between ? ce + ms : p.ready;
        if (between) slots[chunk_slot].ready += ms;
        ++urgent_taken[grouped ? 1 : 0];
        urgent_first += s == 0;
        if (urgent_at.size() < S) urgent_at.resize(S, 0);
        ++urgent_at[s];
    }

    // A pass's work as the price table keys it, a prompt's class by its extent (Prices::row_class).
    server::PassWork work_of(const Pass& p) const {
        server::PassWork w;
        for (size_t e = 0; e < p.ids.size(); ++e) {
            if (p.extent[e] == 1) w.decode(p.rows[e], p.from[e]);
            else w.chunk(Prices::row_class(p.extent[e]), p.rows[e], p.from[e]);
        }
        return w;
    }
    // A stage's time for a pass at the replay's prices.
    double stage_ms(const Pass& p) const {
        const Prices& c = service->prices;
        double ms = 0;
        size_t decode = 0, deepest = 0;
        std::vector<size_t> classes;
        for (size_t e = 0; e < p.ids.size(); ++e) {
            if (p.extent[e] == 1) {
                decode += p.rows[e];
                deepest = std::max(deepest, p.from[e]);
                continue;
            }
            ms += (double)p.rows[e] * (c.row_ms + c.row_depth_ms * ((double)p.from[e] + (double)p.rows[e] / 2));
            classes.push_back(Prices::row_class(p.extent[e]));
        }
        if (decode) {
            ms += c.reply_ms + c.reply_row_ms * (double)decode + c.reply_depth_ms * (double)deepest;
            classes.push_back(0);
        } else {
            ms += c.chunk_ms;
        }
        std::sort(classes.begin(), classes.end());
        ms += c.class_ms * (double)(std::unique(classes.begin(), classes.end()) - classes.begin() - 1);
        return ms;
    }

    // The recorders that are done, taken at the start of a round: a recorded stage counts, a failed one fails its pass alone.
    // A stage's urgent post ends with the chunk's recording it went between and is placed inside the chunk's device time (urgent_stage), or recorded as any other where that recording was taken away.
    void collect() {
        at = "collection";
        for (size_t i = 0; i < recording.size(); ++i) {
            const size_t s = i % S;
            double chunk_start = -1, chunk_end = 0;
            size_t chunk_slot = 0;
            for (Recording* rec : {&recording[i], &urgent[i]}) {
                if (!rec->busy || rec->until > round_no) continue;
                rec->busy = false;
                Pass& p = slots[rec->slot];
                require(p.live && p.recording && p.ran == s, at + ": a recorder held a pass that was not waiting on it");
                p.recording = false;
                if (rec->fails) {
                    fail(rec->slot);
                    ++record_failures;
                } else if (rec == &urgent[i] && chunk_start >= 0) {
                    urgent_stage(p, s, rec->post, chunk_start, chunk_end, chunk_slot);
                    ++recorded;
                } else {
                    chunk_start = recorded_stage(p, s);
                    chunk_end = p.ready;
                    chunk_slot = rec->slot;
                    ++recorded;
                }
            }
            check();
        }
    }

    size_t largest_block() const { return *std::max_element(pools.block_tokens.begin(), pools.block_tokens.end()); }
    size_t limit() const { return std::min(pools.blocks[0] * pools.block_tokens[0], pools.blocks[1] * pools.block_tokens[1]); }
    std::vector<size_t> blocks_for(size_t tokens) const { return pools.blocks_for(tokens); }
    size_t find(uint64_t id) const {
        for (size_t i = 0; i < active.size(); ++i)
            if (active[i].id == id) return i;
        return npos;
    }
    size_t in_flight() const {
        size_t n = 0;
        for (const Pass& p : slots) n += p.live;
        return n;
    }
    size_t free_slot() const {
        for (size_t k = 0; k < slots.size(); ++k)
            if (!slots[k].live) return k;
        return npos;
    }
    // Rows its passes in flight add to a request's history, each pass's prepared blocks counted once.
    size_t flying_rows(const Req& r) const {
        size_t n = 0;
        for (size_t k : r.in)
            for (size_t e = 0; e < slots[k].ids.size(); ++e)
                if (slots[k].ids[e] == r.id) n += slots[k].rows[e];
        return n;
    }
    bool ready(const Req& r) const { return r.in.empty() && !r.stalled; }
    // A paused request's history stays as a donor however short, so what it keeps is what it holds.
    std::vector<server::Holder> holders() const {
        std::vector<server::Holder> h;
        for (const Req& r : active)
            h.push_back({r.admission, r.uncapped, r.len ? blocks_for(r.len) : std::vector<size_t>(pools.blocks.size(), 0), !r.in.empty()});
        return h;
    }
    std::vector<std::vector<size_t>> needs() const {
        std::vector<std::vector<size_t>> n;
        for (const Req& r : active) n.push_back(r.need);
        return n;
    }
    std::vector<std::vector<size_t>> donor_blocks() const {
        std::vector<std::vector<size_t>> b;
        for (const Donor& d : donors) b.push_back(d.blocks);
        return b;
    }
    void drop(size_t i) {
        sub(reserved, donors[i].blocks);
        donors.erase(donors.begin() + (std::ptrdiff_t)i);
    }
    static void add(std::vector<size_t>& a, const std::vector<size_t>& b) { for (size_t s = 0; s < a.size(); ++s) a[s] += b[s]; }
    static void sub(std::vector<size_t>& a, const std::vector<size_t>& b) { for (size_t s = 0; s < a.size(); ++s) a[s] -= b[s]; }

    // Whether the pass wants the request's logits.
    static bool wants(const Pass& p, uint64_t id) { return p.wants[(size_t)(std::find(p.ids.begin(), p.ids.end(), id) - p.ids.begin())]; }

    // The invariants that hold after every event; after growth, every ready decoding request has reserved room for its next token.
    void check(bool grown = false) {
        std::vector<size_t> sum(pools.blocks.size(), 0);
        for (const Req& r : active) {
            add(sum, r.need);
            const bool next = grown && r.decoding() && ready(r);
            const std::vector<size_t> held = blocks_for(r.len + flying_rows(r) + (next ? 1 : 0));
            for (size_t s = 0; s < held.size(); ++s) require(held[s] <= r.need[s], at + ": a request holds more than it reserved");
            for (size_t k : r.in) require(k < slots.size() && slots[k].live, at + ": a request in flight in no pass");
            // A request's passes in flight are its prompt's consecutive slices, oldest first, each past the stages of the one after it, and only the last wanting its logits.
            // Each is a pass of its own but the oldest, which may be a replies' pass that carries its rows.
            for (size_t j = 1; j < r.in.size(); ++j) {
                const Pass& a = slots[r.in[j - 1]];
                const Pass& b = slots[r.in[j]];
                require(a.formed < b.formed && a.ran >= b.ran && (a.ids.size() == 1 || (j == 1 && a.decoders)) && b.ids.size() == 1 && !wants(a, r.id),
                        at + ": a request's passes in flight are not its prompt's consecutive slices");
            }
        }
        for (const auto& d : donors) add(sum, d.blocks);
        for (size_t s = 0; s < sum.size(); ++s) {
            require(reserved[s] <= pools.blocks[s], at + ": pool " + std::to_string(s) + " over-reserved");
            require(reserved[s] == sum[s], at + ": the ledger does not add up in pool " + std::to_string(s));
        }
        for (const auto* waiting : {&queue, &paused})
            for (const Req& r : *waiting) require(r.in.empty(), at + ": a waiting request in flight");
        // The slot ledger: a state slot for each active request, and none held by a donor.
        require(active.size() <= max_seqs, at + ": more requests active than there are slots");
        require(!stateful || donors.empty(), at + ": a model keeping a recurrent state kept a donor");
        std::vector<std::pair<size_t, size_t>> runs;
        for (size_t k = 0; k < slots.size(); ++k) {
            const Pass& p = slots[k];
            if (!p.live) continue;
            require(!p.ids.empty(), at + ": an empty pass in flight");
            for (uint64_t id : p.ids) {
                const size_t i = find(id);
                require(i != npos && std::find(active[i].in.begin(), active[i].in.end(), k) != active[i].in.end(), at + ": a pass holds a request that is not in flight in it");
            }
            for (size_t j = 0; j < slots.size(); ++j)
                if (j != k && slots[j].live) require(slots[j].formed != p.formed, at + ": two passes formed as one");
            if (p.want) {
                require(p.base == k * rows.per_pass && p.want <= rows.per_pass && p.base + p.want <= rows.size, at + ": a pass's logits rows are not its slot's region");
                runs.push_back({p.base, p.want});
            }
        }
        std::sort(runs.begin(), runs.end());
        for (size_t i = 1; i < runs.size(); ++i) require(runs[i - 1].first + runs[i - 1].second <= runs[i].first, at + ": two passes share logits rows");
    }

    void submit() {
        Req r;
        r.id = next_id++;
        r.uncapped = rng() % 3 != 0;
        r.prompt = 1 + rng() % std::min<size_t>(limit() - 1, 4 * largest_block());
        r.max_tokens = r.uncapped ? limit() - r.prompt : 1 + rng() % std::min<size_t>(limit() - r.prompt, 48);
        // One request in five is a job, capped at no token.
        if (rng() % 5 == 0) {
            r.job = true;
            r.uncapped = false;
            r.max_tokens = 0;
            r.line = ++admissions;
            queue.push_back(r);
            return;
        }
        // One request in three waits for a read of a random time, which fails one time in four, under a random bound.
        if (rng() % 3 == 0) {
            r.reads = true;
            r.read_fails = rng() % 4 == 0;
            r.read_end = round_no + rng() % 6;
            r.bound = round_no + rng() % 6;
        }
        r.line = ++admissions;
        queue.push_back(r);
    }

    // A request leaves the active set: its history a donor when it holds at least `least` tokens and the model keeps no state, its blocks returned otherwise; the donor's id, 0 when none.
    uint64_t park(size_t i, size_t least) {
        Req r = active[i];
        require(r.in.empty(), at + ": a request in flight parked");
        active.erase(active.begin() + (std::ptrdiff_t)i);
        sub(reserved, r.need);
        if (stateful || !r.len || r.len < least) return 0;
        if (donors.size() >= max_seqs) drop(0);
        donors.push_back({++donor_ids, r.len, blocks_for(r.len)});
        add(reserved, donors.back().blocks);
        return donor_ids;
    }
    void finish(size_t i) {
        if (service) {
            done.push_back(active[i]);
            done.back().ended_at = clock;
        }
        park(i, largest_block());
        ++ended;
    }

    bool enter(Req& r) {
        std::vector<size_t> need = blocks_for(growth.entry(r.history(), r.uncapped, r.max_tokens, r.gen));
        // A resumed request whose donor is still there takes it back, first; otherwise now and then the request forks a donor, which make_room keeps for last, or takes first when told to.
        size_t own = donors.size();
        for (size_t d = 0; r.donor && d < donors.size(); ++d)
            if (donors[d].id == r.donor) own = d;
        const bool take = own < donors.size();
        const size_t keep = take ? own : !donors.empty() && rng() % 2 ? rng() % donors.size() : npos;
        const bool keep_first = take || (keep < donors.size() && rng() % 2);
        const server::Taken t = room_of(pools.blocks, reserved, donor_blocks(), keep, keep_first, holders(), needs(), 0, false, need);
        if (!t.enough) {
            // Refused, so even every donor would not do.
            std::vector<size_t> all = reserved;
            for (const auto& d : donors) sub(all, d.blocks);
            bool short_somewhere = false;
            for (size_t s = 0; s < all.size(); ++s) short_somewhere = short_somewhere || all[s] + need[s] > pools.blocks[s];
            require(short_somewhere, at + ": admission refused though the donors held enough");
            return false;
        }
        require(t.paused.empty() && !t.wait, at + ": admission paused a request");
        std::vector<size_t> gone = t.donors;
        if (take && std::find(gone.begin(), gone.end(), own) == gone.end()) gone.push_back(own);
        std::sort(gone.begin(), gone.end(), std::greater<size_t>());
        // A donor taken back gives the request what it held; a resume otherwise recomputes all it holds, a first admission all its prompt, which is what the ledger sees.
        r.len = take ? donors[own].len : 0;
        if (service && !r.admission) {
            r.len = r.base;
            r.rows_at = clock;
        }
        for (size_t i : gone) drop(i);
        add(reserved, need);
        r.need = need;
        r.donor = 0;
        r.stalled = false;
        r.edge = 1;
        r.since = round_no;
        taken_back += take;
        for (size_t s = 0; s < need.size(); ++s)
            require(blocks_for(r.len)[s] <= need[s], at + ": a request took back more than it reserved");
// One line of what waits: a queued request is admitted behind every paused one that began to wait before it, those paused for another's growth always.
// A request that gave the edge up is admitted behind every queued one submitted before its yield; requests waiting for a read are passed.
        if (!r.admission)
            for (const Req& w : paused) require(reading(w) || (w.line && w.line > r.line), at + ": a queued request admitted before a paused one that waited before it");
        else if (r.line)
            for (const Req& w : queue) require(reading(w) || w.line > r.line, at + ": a request that gave the edge up admitted before a queued one submitted before its yield");
        if (!r.admission) {
            // First-come, but for requests still waiting for their reads, which those behind them pass.
            for (const auto* waiting : {&queue, &paused})
                for (const Req& w : *waiting)
                    if (w.id < r.id && !w.admission) {
                        require(reading(w), at + ": a request admitted before one submitted earlier that was not waiting for a read");
                        ++passed_reads;
                    }
            if (r.reads) {
                reads_past_bound += r.bound < r.read_end;
                failed_reads += r.read_fails && r.read_end <= r.bound;
            }
            first_admitted = std::max(first_admitted, r.id);
            r.admission = ++admissions;
        }
        active.insert(std::upper_bound(active.begin(), active.end(), r, [](const Req& a, const Req& b) { return a.admission < b.admission; }), r);
        return true;
    }

    // Whether it left a donor.
    bool pause(size_t i, bool yielded = false) {
        Req r = active[i];
        r.donor = park(i, 1);
        r.stalled = false;
        r.line = yielded ? ++admissions : 0;
        yields += yielded;
        paused.insert(std::upper_bound(paused.begin(), paused.end(), r, [](const Req& a, const Req& b) { return std::make_pair(a.line, a.admission) < std::make_pair(b.line, b.admission); }), r);
        ++pauses;
        return r.donor != 0;
    }

    // Cancelled requests end where they wait, and active ones once no pass holds them.
    void sweep_waiting() {
        for (size_t i = 0; i < queue.size();)
            if (queue[i].cancel) { queue.erase(queue.begin() + (std::ptrdiff_t)i); ++ended; }
            else ++i;
        for (size_t i = 0; i < paused.size();) {
            if (!paused[i].cancel) { ++i; continue; }
            // A paused request's own donor goes with it when it holds less than a block, which no fork can share.
            for (size_t d = 0; paused[i].donor && d < donors.size(); ++d)
                if (donors[d].id == paused[i].donor && donors[d].len < largest_block()) { drop(d); break; }
            paused.erase(paused.begin() + (std::ptrdiff_t)i);
            ++ended;
        }
    }
    void sweep_active() {
        for (size_t i = 0; i < active.size();)
            if (active[i].cancel && active[i].in.empty()) finish(i);
            else ++i;
    }

    // Stage s of the pass in slot k; now and then it fails, which fails that pass alone; whether it was recorded.
    // A device stage takes its time on its device, a host stage on the thread, which computes it as it records it.
    bool record(size_t k, size_t s) {
        Pass& p = slots[k];
        require(p.live && p.ran == s, at + ": a stage recorded out of order");
        const size_t live = (size_t)std::count_if(slots.begin(), slots.end(), [](const Pass& q) { return q.live; });
        // A device runs the passes of a kind in formation order; a replies' pass goes before the chunk passes waiting at its stage (round_steps).
        const size_t i = s;
        if (threaded[s] && server::recorded_apart(grouped, live)) {
            // A stage records one pass at a time, but a replies' pass given a stage recording a chunk (round_steps) goes in as its one urgent post, between two of the chunk's groups; any other pass finding the recorder taken waits a round.
            const bool between = recording[i].busy && p.replies && !slots[recording[i].slot].replies && !urgent[i].busy;
            if (recording[i].busy && !between) return false;
            require(!p.recording, at + ": a pass handed to a recorder twice");
            require(device_last[i][p.replies] < p.formed, at + ": device " + std::to_string(s) + " ran a pass before one of its kind formed earlier");
            device_last[i][p.replies] = p.formed;
            p.recording = true;
            // The urgent post's recording ends with the chunk's, its device time placed inside the chunk's (collect).
            (between ? urgent : recording)[i] = Recording{true, rng() % 1000 < 10 * fail_per_mille, k, between ? recording[i].until : round_no + rng() % (slow + 1), clock};
            return true;
        }
        require(device_last[i][p.replies] < p.formed, at + ": device " + std::to_string(s) + " ran a pass before one of its kind formed earlier");
        device_last[i][p.replies] = p.formed;
        if (rng() % 1000 < fail_per_mille) {
            fail(k);
            return false;
        }
        recorded_stage(p, s);
        return true;
    }

    // A failed pass fails as the scheduler's fail_pass does: every device drained, the pass abandoned and its requests ended with the error, while every other pass in flight goes on but a continued prompt's other slices, which go with it.
    // A replies' pass that carried the prompt's rows goes with a slice behind it, and its replies are formed again.
    void fail(size_t k) {
        for (double t : device_free) clock = std::max(clock, t);
        const size_t flying = in_flight();
        const std::vector<uint64_t> ids = slots[k].ids;
        if (slots[k].decoders) replies_failed = round_no;
        size_t taken = 0, rides = 0;
        for (uint64_t id : ids)
            for (size_t j : active[find(id)].in) {
                if (j == k) continue;
                rides += slots[j].decoders > 0;
                if (slots[j].decoders) replies_failed = round_no;
                for (uint64_t other : slots[j].ids) {
                    if (std::find(ids.begin(), ids.end(), other) != ids.end()) continue;
                    auto& in = active[find(other)].in;
                    require(slots[j].decoders && in == std::vector<size_t>{j}, at + ": a pass abandoned with a slice behind it held more than its replies");
                    in.clear();
                }
                for (auto* recs : {&recording, &urgent})
                    for (Recording& rec : *recs)
                        if (rec.busy && rec.slot == j) rec.busy = false;
                clear(slots[j]);
                failed_now.push_back(j);
                ++taken;
            }
        rides_undone += rides;
        rides_undone_with_more += rides && taken > rides;
        rides_failed += slots[k].decoders && taken;
        clear(slots[k]);
        failed_now.push_back(k);
        for (uint64_t id : ids) {
            const size_t i = find(id);
            sub(reserved, active[i].need);
            active.erase(active.begin() + (std::ptrdiff_t)i);
            ++ended;
        }
        require(in_flight() + 1 + taken == flying, at + ": a failed pass took other passes with it than its prompt's slices");
        ++failures;
    }

    // The pass in slot k after its last stage: its rows committed and each wanting row sampled but a cancelled request's, as the scheduler's retire does; now and then reading its logits fails, which fails the pass.
    void retire(size_t k) {
        Pass& p = slots[k];
        require(p.live && p.ran == S, at + ": a pass retired before its last stage");
        clock = std::max(clock, p.ready);
        if (rng() % 1000 < fail_per_mille) {
            fail(k);
            return;
        }
        for (size_t e = 0; e < p.ids.size(); ++e) {
            const size_t i = find(p.ids[e]);
            require(i != npos && !active[i].in.empty() && active[i].in.front() == k, at + ": a retired pass's request not in flight in it, or a later slice retired first");
            Req& r = active[i];
            r.len += p.rows[e];
            r.in.erase(r.in.begin());
            r.landed = p.formed;
            if (p.wants[e] && !r.cancel) {
                ++r.gen;
                r.since = round_no;
                r.beside_prompts = false;
                if (service) {
                    if (r.first_at < 0) r.first_at = clock;
                    else service->gaps.push_back(clock - r.last_token), service->gaps_at.push_back({clock, clock - r.last_token});
                    r.last_token = clock;
                }
            }
            if (service && p.extent[e] != 1) r.rows_at = clock;
        }
        clear(p);
    }

    // After the round's retirements, the requests whose last token has been sampled finish, in order of first admission.
    void finish_ended() {
        for (size_t i = 0; i < active.size();)
            if (active[i].job ? active[i].len >= active[i].prompt && active[i].in.empty() : active[i].gen >= active[i].max_tokens) finish(i);
            else ++i;
    }

    // Growth, the earliest admitted first, of the requests not in flight: the step the growth rule gives, which make_room makes room for, is taken, and one it refuses, or whose plan would pause a request in flight, is sat out.
    // A step never passes one uncapped request's reservation, so a plan pauses one request at most, and the round that request's pass retires in makes room with it out of flight.
    void grow_all() {
        for (size_t i = 0; i < active.size(); ++i) {
            Req& r = active[i];
            r.stalled = false;
            if (!r.in.empty()) continue;
            const std::vector<size_t> step = growth.step(pools, r.uncapped, r.decoding(), r.len, r.need);
            if (step.empty()) continue;
            // Its turn at the pool's edge over, it gives its room to the uncapped request paused longest, which must then fit: that one is ahead of it in the line, so it is admitted before the yielder is.
            const Req* w = waiting();
            if (w && growth.yields(r.edge, turn_steps, true, tier)) {
                std::vector<size_t> held = reserved;
                sub(held, r.need);
                if (room_of(pools.blocks, held, donor_blocks(), npos, false, {}, {}, 0, false, blocks_for(growth.entry(w->history(), true, 0, w->gen))).enough) {
                    const uint64_t first = w->id, self = r.id;
                    pause(i--, true);
                    require(paused.back().id == self, at + ": a request that gave the edge up is not last in the line");
                    require(waiting() && waiting()->id == first, at + ": the request a turn went to is no longer first among the uncapped paused");
                    continue;
                }
            }
            const server::Taken t = room_of(pools.blocks, reserved, donor_blocks(), npos, false, holders(), needs(), r.admission, true, step);
            require(t.paused.size() <= 1, at + ": a growth plan paused " + std::to_string(t.paused.size()) + " requests, though one uncapped request's reservation holds a step");
            if (i == 0 && waiter == r.id) {
                if (find(waited) == npos || active[find(waited)].in.empty()) {
                    require(t.enough && !t.wait, at + ": the oldest request's plan still waits once the request it waited on left flight");
                    ++resolved;
                }
                require(!t.wait || round_no - waiting_from < lap, at + ": the oldest request's plan waited on requests in flight for a lap");
            }
            if (i == 0 && !t.wait) waiter = 0;
            if (!t.enough) {
                // Refused: even every donor and every uncapped request admitted after it would not do, so what it lacks is held by capped requests or by requests admitted before it.
                std::vector<size_t> could = reserved;
                for (const auto& d : donors) sub(could, d.blocks);
                for (size_t j = i + 1; j < active.size(); ++j)
                    if (active[j].uncapped) sub(could, active[j].need);
                bool short_somewhere = false;
                for (size_t s = 0; s < could.size(); ++s) short_somewhere = short_somewhere || could[s] + step[s] > pools.blocks[s];
                require(short_somewhere, at + ": a request was refused room that donors or requests admitted after it held");
                if (i == 0) {
                    bool capped = false;
                    for (size_t j = 1; j < active.size(); ++j) capped = capped || !active[j].uncapped;
                    require(capped, at + ": the oldest request was refused though only uncapped requests after it hold room");
                }
                r.stalled = true;
                ++stalls;
                continue;
            }
            for (const auto& p : t.paused) require(active[p.first].uncapped && active[p.first].admission > r.admission, at + ": a request paused one it may not");
            if (t.wait) {
                require(!active[t.paused[0].first].in.empty(), at + ": a plan waited on no request in flight");
                if (i == 0) {
                    if (waiter != r.id) waiting_from = round_no;
                    waiter = r.id;
                    waited = active[t.paused[0].first].id;
                }
                r.stalled = true;
                ++stalls;
                ++waits;
                continue;
            }
            std::vector<size_t> gone = t.donors;
            std::sort(gone.begin(), gone.end(), std::greater<size_t>());
            for (size_t d : gone) drop(d);
            std::vector<uint64_t> victims;
            for (const auto& p : t.paused) victims.push_back(active[p.first].id);
            for (size_t v = 0; v < victims.size(); ++v)
                if (pause(find(victims[v])) && t.paused[v].second) drop(donors.size() - 1);
            add(reserved, step);
            add(r.need, step);
            r.edge = waiting() ? r.edge + 1 : 0;
        }
    }
    // The uncapped request paused longest.
    const Req* waiting() const {
        for (const Req& p : paused)
            if (p.uncapped && !p.cancel) return &p;
        return nullptr;
    }

    // Room, only while a slot is free: growth, then, while nothing is stalled, what waits in its one line: the paused for another's growth, then yielders and the queue by number.
    void room() {
        at = "growth";
        grow_all();
        check(true);
        // A request that could not grow makes the jobs not in flight give way, as Cache::yield_jobs does, so a reply a job waits behind never waits for the job.
        if (std::any_of(active.begin(), active.end(), [](const Req& r) { return r.stalled; }))
            for (size_t i = active.size(); i-- > 0;)
                if (active[i].job && active[i].in.empty()) finish(i);
        const bool stalled = std::any_of(active.begin(), active.end(), [](const Req& r) { return r.stalled; });
        at = "admission";
        if (!stalled)
            server::admit_waiting(paused, queue, [&] { return active.size() < max_seqs; }, [](std::vector<Req>&, size_t) { return false; },
                                  [&](const Req& r) { return reading(r); }, [&](Req& r) { return enter(r); }, [](const Req& r) { return r.line; });
        check(true);
    }

    // Whether a request waits for its read: its read and its bound both ahead.
    bool reading(const Req& r) const { return r.reads && round_no < std::min(r.read_end, r.bound); }

    // New passes while a slot is free, by the service rule (form_service), each taking its logits rows and recording its first stage or leaving a host stage in `deferred`.
    void form(std::vector<std::pair<size_t, size_t>>& deferred) { form_service(deferred); }

    // Whether a prompt in flight continues in a pass of its own, as the scheduler's continues: each of its passes has run the first stage and does not want its logits, formed in an earlier round, and nothing could not grow.
    // A replies' pass that carried its rows is one of them.
    bool continuing(const Req& r) const {
        if (r.in.empty() || r.cancel || r.decoding() || std::any_of(active.begin(), active.end(), [](const Req& q) { return q.stalled; })) return false;
        for (size_t k : r.in)
            if ((slots[k].ids.size() != 1 && !slots[k].decoders) || !slots[k].ran || wants(slots[k], r.id) || slots[k].formed > formed_before) return false;
        return true;
    }
    // A pass formed in slot k: its logits rows, its requests in flight, and its first stage recorded or left for the host.
    void launch(Pass& p, size_t k, std::vector<std::pair<size_t, size_t>>& deferred) {
        for (char w : p.wants) p.want += (size_t)w;
        p.base = server::take_rows(rows, k, p.want);
        require(p.base != rows.size, at + ": no logits rows for a pass though a pass wants at most its slot's");
        p.live = true;
        p.formed = ++formed;
        p.born = round_no;
        p.replies = p.decoders > 0;
        slots[k] = p;
        for (uint64_t id : p.ids) {
            auto& in = active[find(id)].in;
            rides_followed += !in.empty() && slots[in.front()].decoders;
            in.push_back(k);
        }
        check();
        if (host[0]) deferred.push_back({k, 0});
        else record(k, 0);
        check();
    }
    // The service rule's passes as the scheduler's form_round makes them (docs/SERVER.md, The service rule).
    // While both wait, on a split the replies go in their packed passes and each other slot takes one prompt's chunk; on one pass the chunk rides the replies' pass.
    void form_service(std::vector<std::pair<size_t, size_t>>& deferred) {
        at = "formation";
        Service& v = service ? *service : rule;
        const auto left = [&](const Req& q) { return q.history() - std::min(q.history(), q.len + flying_rows(q)); };
        size_t decoders = 0, replying = 0, deepest = 0;
        for (const Pass& q : slots) {
            decoders += q.live ? q.decoders : 0;
            replying += q.live && q.decoders;
        }
        for (const Req& r : active)
            if (r.decoding()) {
                deepest = std::max(deepest, r.len);
                decoders += ready(r);
            }
        // A job forms rows only in a round where no reply decodes, ready or in flight, and no client prompt is read (Scheduler::plan).
        const bool replies_on = std::any_of(active.begin(), active.end(), [](const Req& q) { return q.decoding() && !q.cancel; });
        const bool client_work = std::any_of(active.begin(), active.end(), [&](const Req& q) { return !q.job && !q.decoding() && left(q) && !q.cancel; });
        const bool jobs_run = !replies_on && !client_work;
        const bool prompt_work = client_work || (jobs_run && std::any_of(active.begin(), active.end(), [&](const Req& q) { return q.job && left(q) && !q.cancel; }));
        const bool overlap = decoders && prompt_work;
        size_t packed = server::packed_passes(decoders, v.columns, P), packed_share = server::packed_share(decoders, packed), slice_rows = 0;
        // The round's layout once the replies' pass is measured, as the scheduler forms it; the replays' replies take a token a step.
        bool met = true, shared = false, priced = false;
        std::vector<double> replies_at(S, 0.0);   // each stage's price of a replies' pass
        double replies_ms = 0, turn_ms = 0, chunk_ms = 0, owes = 0;
        const auto first = std::find_if(active.begin(), active.end(), [&](const Req& q) { return !q.job && !q.decoding() && left(q) && !q.cancel; });
        std::vector<uint64_t> reply_ids, prompt_ids;
        for (const Req& q : active)
            if (!q.job && !q.cancel && (q.decoding() || left(q))) (q.decoding() ? reply_ids : prompt_ids).push_back(q.id);
        share.round(std::move(reply_ids), std::move(prompt_ids));
        if (overlap && v.tables.size() == S && first != active.end()) {
            const size_t band = server::depth_band(deepest), at_len = first->len + flying_rows(*first), cls = Prices::row_class(first->prompt);
            const auto decode = [&](size_t w) {
                std::vector<double> d(S);
                for (size_t s = 0; s < S; ++s) d[s] = v.tables[s].decode_ms(band, w);
                return d;
            };
            const auto price = [&](size_t rows) {
                double ms = 0;
                for (size_t s = 0; s < S; ++s) {
                    const double at = v.tables[s].layout_ms({cls, server::depth_band(at_len), rows}, P < 2).ms;
                    if (!(at > 0)) return 0.0;
                    ms = std::max(ms, at);
                }
                return ms;
            };
            const std::vector<double> d = decode(packed_share);
            replies_ms = *std::max_element(d.begin(), d.end());
            if (replies_ms > 0) {
                size_t waiting = 0;
                for (const Req& q : active) waiting += !q.job && !q.decoding() && left(q) && !q.cancel ? q.history() : 0;
                // A replay's chunk stage is one recording, so a reply waits it out, as over the groups always queued.
                const server::Layout l = server::service_layout(decoders, P, S, std::vector<size_t>(S, infer::kQueuedGroups), server::step_gap(v.step_tokens, v.rate).ms, decode, price, ubatch, waiting, share.held());
                share.chose(l);
                met = l.met;
                shared = l.shared;
                priced = true;
                packed = l.passes;
                packed_share = server::packed_share(decoders, packed);
                replies_at = decode(packed_share);
                slice_rows = l.rows;
                v.budget_ms = l.budget_ms;
                owes = l.owes;
                turn_ms = server::replies_lap(decode(packed_share), packed) / (double)packed;
                chunk_ms = price(slice_rows);
            }
        }
        if (!owes) debt.clear();
        const size_t chunks = (size_t)std::count_if(slots.begin(), slots.end(), [&](const Pass& q) {
            return q.live && !q.decoders && std::any_of(q.ids.begin(), q.ids.end(), [&](uint64_t id) { return find(id) < active.size() && !active[find(id)].job; });
        });
        const size_t limit = server::passes_in_flight(P, S, overlap, packed, chunks);
        const auto live = [&] { return (size_t)std::count_if(slots.begin(), slots.end(), [](const Pass& q) { return q.live; }); };
        for (size_t k = free_slot(); k != npos && live() < limit; k = free_slot()) {
            std::vector<const Req*> ready_now;
            for (const Req& r : active)
                if (r.decoding() && ready(r)) ready_now.push_back(&r);
            std::stable_sort(ready_now.begin(), ready_now.end(), [](const Req* a, const Req* b) { return a->landed < b->landed; });
            std::vector<Req*> prompts;
            for (Req& r : active)
                if (!r.decoding() && left(r) && !r.cancel && (!r.job || jobs_run) && (r.in.empty() ? ready(r) : continuing(r))) prompts.push_back(&r);
            // Where no slice fits the layout's gap one quick prompt, the least remaining whose rows cost no more than the replies' pass, goes at once and whole.
            // A slot no prompt can use goes to the replies.
            const Req* quick = nullptr;
            size_t quick_rows = 0;
            if (!met) {
                const auto priced_rows = [&](const Req& r) {
                    const server::PassWork::Chunk rest{Prices::row_class(r.prompt), server::depth_band(r.len + flying_rows(r)), left(r)};
                    double cost = 0, most = 0;
                    size_t step = SIZE_MAX;
                    for (size_t s = 0; s < S; ++s) {
                        size_t learn = server::kPieceStep;
                        double least = 0;
                        const double ms = v.tables[s].slice_ms(rest, learn, least);
                        cost = std::max(cost, ms > 0 ? ms : least);
                        if (ms <= 0) step = std::min(step, learn);
                    }
                    if (step == SIZE_MAX) return server::QuickPrice{cost, rest.rows, cost, cost};
                    step = std::min(step, rest.rows);
                    for (size_t s = 0; s < S; ++s) {
                        const double ms = v.tables[s].chunk_ms({rest.cls, rest.band, step}, true);
                        if (ms <= 0) return server::QuickPrice{0.0, step, cost};
                        most = std::max(most, ms);
                    }
                    return server::QuickPrice{0.0, step, cost, most};
                };
                std::vector<const Req*> held;
                for (Req* r : prompts) {
                    if (left(*r) > ubatch) continue;
                    // Its price not yet known, it rides with the learning step while the least it costs fits; known, whole when it and the replies' pass fit within the step gap's cap.
                    const auto take = [&] {
                        std::vector<server::PriceTable::Slices> aged;
                        for (server::PriceTable& t : v.tables) aged.push_back(t.take_aged_rides(Prices::row_class(r->prompt), server::depth_band(r->len + flying_rows(*r))));
                        return aged;
                    };
                    const auto put = [&](std::vector<server::PriceTable::Slices> aged) {
                        for (size_t s = 0; s < aged.size(); ++s) v.tables[s].rides.merge(aged[s]);
                    };
                    const server::QuickPrice price = server::quick_price(replies_ms, [&] { return priced_rows(*r); }, take, put);
                    if (!price.rides(replies_ms)) {
                        ++r->refused;
                        continue;
                    }
                    // One with rows in flight waits for them to land and rides again, unless a chunk's turn finishes it (Scheduler::plan).
                    if (!r->in.empty()) {
                        const bool riding = std::any_of(r->in.begin(), r->in.end(), [&](size_t k) { return slots[k].decoders > 0; });
                        if (price.lands(left(*r), slice_rows, replies_ms) && (prompts.size() > 1 || riding)) held.push_back(r);
                    } else if (!quick || left(*r) < left(*quick)) {
                        quick = r;
                        quick_rows = price.step;
                    }
                }
                rides_held += !held.empty();
                prompts.erase(std::remove_if(prompts.begin(), prompts.end(), [&](const Req* r) { return std::count(held.begin(), held.end(), r) > 0; }), prompts.end());
                // The quick prompt rides the replies' pass, here also while they are owed time and its step is not known to fit.
                prompts.erase(std::remove(prompts.begin(), prompts.end(), quick), prompts.end());
            }
            // Cold, until the replies' pass is priced: on one pass the replies go alone first, and a chunk is one small step.
            const bool cold = overlap && v.tables.size() == S && !priced;
            const bool chunk_in_flight = std::any_of(slots.begin(), slots.end(), [](const Pass& q) { return q.live && !q.decoders; });
            const bool more_replies = !chunk_in_flight || server::leaves_turns(replies_at, replying + 1);
            slow_turns += !more_replies && replying + 1 < S;
            if (overlap && P > 1 && prompts.empty() && replying >= packed && !more_replies) return;
            const bool replies_pass = (overlap && P > 1 && !ready_now.empty() && (replying < packed || prompts.empty())) || (cold && P == 1 && !ready_now.empty());
            const bool chunk_pass = overlap && P > 1 && !replies_pass;
            // The replies go alone until they have had the time a chunk owes them (Layout::owes).
            if (chunk_pass && replying && debt.due(turn_ms)) return;
            // No pass is formed behind one that waits for the first stage's recorder, but a replies' pass carrying no prompt is formed beside a chunk recorded there.
            if (first_stage_held()) {
                if (!replies_pass || (quick && quick_turn) || !first_stage_paced()) {
                    ++held_formations;
                    return;
                }
                ++formed_beside;
            }
            Pass p;
            bool rode_quick = false;
            if (!chunk_pass) {
                const size_t share = std::min(overlap ? packed_share : server::decode_share(decoders, limit, S), ready_now.size());
                for (const Req& r : active)
                    if (std::find(ready_now.begin(), ready_now.begin() + (std::ptrdiff_t)share, &r) != ready_now.begin() + (std::ptrdiff_t)share) {
                        p.ids.push_back(r.id);
                        p.rows.push_back(1);
                        p.wants.push_back(1);
                        p.from.push_back(r.len);
                        p.extent.push_back(1);
                        ++p.decoders;
                    }
                // Every other replies' pass takes the quick prompt with it.
                if (p.decoders && quick && quick_turn) {
                    const size_t at_len = quick->len + flying_rows(*quick);
                    Req& q = active[find(quick->id)];
                    q.worst_wait = std::max(q.worst_wait, clock - q.rows_at);
                    p.ids.push_back(q.id);
                    p.rows.push_back(quick_rows);
                    p.wants.push_back(at_len + quick_rows == q.history());
                    p.from.push_back(at_len);
                    p.extent.push_back(q.prompt);
                    rode_quick = true;
                    ++quick_rides;
                    ++q.rides;
                }
                // A stream of quick prompts leaves every second replies' pass to the replies alone.
                if (rode_quick) require(!last_ride, at + ": two replies' passes in a row carried a quick prompt");
                if (p.decoders) last_ride = rode_quick;
                if (p.decoders && quick) quick_turn = !rode_quick;
            }
            if (!replies_pass && !prompts.empty()) {
                // The prompts in the share rule's order, the earliest admitted of equals first.
                std::vector<server::ReadyPrompt> views;
                std::vector<double> attained;
                for (const Req* r : prompts) {
                    const size_t at_len = r->len + flying_rows(*r), rows_left = r->history() - at_len;
                    Pass whole;
                    whole.ids = {r->id};
                    whole.rows = {rows_left};
                    whole.from = {at_len};
                    whole.extent = {r->prompt};
                    views.push_back({service ? stage_ms(whole) : (double)rows_left, r->in.empty() ? clock - r->rows_at : 0.0, rows_left});
                    attained.push_back(r->attained);
                }
                size_t budget = ubatch;
                while (!views.empty() && budget) {
                    std::vector<double> credit;
                    for (const Req* r : prompts) credit.push_back(v.credit[r->id]);
                    const size_t i = next_prompt(v.share, views, credit, attained);
                    Req& r = *prompts[i];
                    const bool continued = !r.in.empty();
                    // A prompt in flight continues only in a pass of its own.
                    if (continued && !p.ids.empty()) {
                        prompts.erase(prompts.begin() + (std::ptrdiff_t)i);
                        views.erase(views.begin() + (std::ptrdiff_t)i);
                        continue;
                    }
                    const size_t at_len = r.len + flying_rows(r);
                    size_t n = std::min({budget, ubatch, r.history() - at_len});
                    // Unpriced, a lone prompt on a split is cut so every stage reads and any other takes a ubatch.
                    n = std::min(n, server::next_slice(at_len, r.history() - at_len, S, unpriced_lines, ubatch, {}, active.size() == 1 && queue.empty() && paused.empty(), true, false));
                    if (cold) n = std::min(n, server::kPieceStep);
                    else if (slice_rows) n = std::min(n, slice_rows);
                    if (r.in.empty()) r.worst_wait = std::max(r.worst_wait, clock - r.rows_at);
                    p.ids.push_back(r.id);
                    p.rows.push_back(n);
                    p.wants.push_back(!r.job && at_len + n == r.history());
                    p.from.push_back(at_len);
                    p.extent.push_back(r.prompt);
                    budget -= n;
                    require(!r.job || jobs_run, at + ": a job's rows in a round where a reply decodes or a client prompt is read");
                    jobs_passes += r.job;
                    Pass one;
                    one.ids = {r.id};
                    one.rows = {n};
                    one.from = {at_len};
                    one.extent = {r.prompt};
                    const double ms = service ? stage_ms(one) : (double)n;
                    r.attained += ms;
                    ++r.chunks;
                    charge_share(v.share, views, credit, i, ms);
                    for (size_t j = 0; j < prompts.size(); ++j) v.credit[prompts[j]->id] = credit.empty() ? 0.0 : credit[j];
                    v.chunk_rows += n;
                    continued_passes += continued;
                    if (continued || overlap) break;
                    prompts.erase(prompts.begin() + (std::ptrdiff_t)i);
                    views.erase(views.begin() + (std::ptrdiff_t)i);
                }
            }
            if (p.ids.empty()) {
                // A free slot stays empty only when no request is ready: every decoder and prompt is in flight or sits the round out, or is a prompt in flight that cannot continue, or waits for the replies' pass it rides.
                for (const Req& r : active)
                    require(!ready(r) || (quick && r.id == quick->id && replying) || (!r.decoding() && !left(r)) || r.cancel || (r.job && !jobs_run),
                            at + ": a free slot idled while a request was ready");
                return;
            }
            size_t prompts_in = 0;
            for (size_t e = p.decoders; e < p.ids.size(); ++e) ++prompts_in;
            if (overlap && P > 1) require((!(p.decoders && prompts_in) || rode_quick) && prompts_in <= 1, at + ": on a split a pass held both replies and a prompt, or two prompts, while both waited");
            replying += p.decoders > 0;
            replies_passes += p.decoders && !prompts_in;
            chunk_passes += prompts_in && !p.decoders;
            v.chunk_passes += prompts_in > 0;
            if (overlap && priced) ++(met && !shared ? v.met : v.unmet);
            if (owes) p.decoders ? debt.paid(turn_ms) : debt.chunk(chunk_ms, 0, owes);
            // Now and then a request is cancelled while its pass is formed and not yet recorded.
            if (!service && rng() % 40 == 0) {
                active[find(p.ids[rng() % p.ids.size()])].cancel = true;
                ++unrecorded_cancels;
            }
            launch(p, k, deferred);
        }
    }

    // The round's steps as the scheduler's run takes them: cancellations, each device stage's oldest waiting pass from the last stage down, retirements, ended and cancelled requests, new passes while a slot is free, and last the host stages due.
    void steps() {
        at = "the sweep";
        sweep_waiting();
        check();
        collect();
        const server::Steps st = server::round_steps(std::vector<server::Flight>(slots.begin(), slots.end()), S);
        for (const auto& a : st.advance)
            require(!slots[a.first].recording && (!recording[a.second].busy || (slots[a.first].replies && !slots[recording[a.second].slot].replies)),
                    "the round gave a stage a pass while it records one of its kind, or a pass being recorded");
        for (size_t k : st.retire) require(!slots[k].recording, "the round retired a pass being recorded");
        std::vector<std::pair<size_t, size_t>> deferred;
        formed_before = formed;
        at = "advance";
        failed_now.clear();
        for (const auto& a : st.advance) {
            // A failure this round takes a continued prompt's other slices, which the round's steps may still name; the scheduler passes over them.
            if (!slots[a.first].live && std::count(failed_now.begin(), failed_now.end(), a.first)) continue;
            require(slots[a.first].live && slots[a.first].ran == a.second, at + ": a stage given a pass that does not wait for it");
            if (host[a.second]) {
                deferred.push_back(a);
                continue;
            }
            record(a.first, a.second);
            check();
        }
        at = "retirement";
        for (size_t k : st.retire) {
            if (!slots[k].live && std::count(failed_now.begin(), failed_now.end(), k)) continue;
            retire(k);
            check();
        }
        finish_ended();
        check();
        at = "the active sweep";
        sweep_active();
        check();
        if (free_slot() != npos) {
            room();
            form(deferred);
        }
        at = "host stages";
        for (const auto& a : deferred)
            if (slots[a.first].live && slots[a.first].ran == a.second && (!a.second || slots[a.first].formed <= formed_before)) {
                record(a.first, a.second);
                check();
            }
    }

    // One round, and after it the bounds a lap sets.
    void round() {
        ++round_no;
        for (auto* all : {&queue, &paused, &active})
            for (Req& r : *all)
                if (r.cancel && !r.cancelled) r.cancelled = round_no;
        // Prompt rows left to read anywhere in the round, as its formation sees them, those in flight counted read.
        const auto waiting_prompts = [&] { return std::any_of(active.begin(), active.end(), [&](const Req& q) { return !q.decoding() && !q.cancel && q.len + flying_rows(q) < q.history(); }); };
        const bool prompts_before = waiting_prompts();
        steps();
        // With nothing in flight the host waits for a submission.
        if (!in_flight()) clock += 1.0;
        // A replay measures its service, the laps bounding the schedules alone.
        if (service) return;
        // Laps: a ready decoder waits one lap at most, and beside prompt work, where its pass is packed with the others' and a chunk may go first at each stage, two and a round; a cancellation ends within one.
        // A replies' pass that failed is formed again and takes its turns anew, so what waits behind it counts from there.
        const bool prompt_work = prompts_before || waiting_prompts() || std::any_of(active.begin(), active.end(), [](const Req& q) { return !q.decoding() && !q.in.empty(); });
        for (Req& r : active) {
            if (!r.decoding() || r.stalled) r.since = round_no, r.beside_prompts = false;
            r.beside_prompts = r.beside_prompts || prompt_work;
            const uint64_t bound = r.beside_prompts ? 2 * lap + 1 : lap;
            require(round_no - r.since <= bound, "round " + std::to_string(round_no) + ": a decoder went " + std::to_string(round_no - r.since) +
                    " rounds without a token, past " + std::to_string(bound) + (r.beside_prompts ? " beside prompt work" : ""));
        }
        for (const auto* all : {&queue, &paused, &active})
            for (const Req& r : *all)
                require(!r.cancelled || round_no < std::max(r.cancelled, replies_failed) + lap, "round " + std::to_string(round_no) + ": a cancellation outlived a lap");
        // A chunk passes the stages within two laps and a round, whoever reads it, since the replies' passes leave it turns (leaves_turns, issue 3014).
        for (const Pass& p : slots)
            require(!p.live || p.decoders || round_no - std::max(p.born, replies_failed) <= 2 * lap + 1, "round " + std::to_string(round_no) + ": a chunk was in flight for more than two laps and a round");
    }

    void cancel() {
        const size_t n = active.size() + paused.size() + queue.size();
        if (!n) return;
        size_t k = rng() % n;
        if (k < active.size()) {
            active[k].cancel = true;
            flying_cancels += !active[k].in.empty();
        } else if ((k -= active.size()) < paused.size()) {
            paused[k].cancel = true;
        } else {
            queue[k - paused.size()].cancel = true;
        }
    }

    // Every pass in flight is abandoned, and then every request ends and every donor goes.
    void stop() {
        at = "the stop";
        recording.assign(recording.size(), Recording{});
        urgent.assign(urgent.size(), Recording{});
        for (Pass& p : slots)
            if (p.live) {
                for (uint64_t id : p.ids) active[find(id)].in.clear();
                clear(p);
            }
        for (const Req& r : active) sub(reserved, r.need);
        ended += active.size() + paused.size() + queue.size();
        active.clear();
        paused.clear();
        queue.clear();
        while (!donors.empty()) drop(0);
        require(reserved == std::vector<size_t>(pools.blocks.size(), 0), "after a stop the ledger holds something");
    }
};

// A few cases by hand: a request that fits or cannot fit takes nothing, the donor it forks goes last or first, and growth pauses the latest admitted uncapped request after it, its donor going only when its headroom is short.
// A plan that would pause a request in flight waits and takes nothing.
void rooms_by_hand() {
    const std::vector<size_t> pool{10};
    const std::vector<std::vector<size_t>> donors{{2}, {3}};
    auto t = room_of(pool, {4}, donors, npos, false, {}, {}, 0, false, {1});
    require(t.enough && t.donors.empty(), "a request that fits took something");
    t = room_of(pool, {9}, donors, npos, false, {}, {}, 0, false, {7});
    require(!t.enough && t.donors.empty(), "a request that cannot fit took donors");
    t = room_of(pool, {9}, donors, 0, false, {}, {}, 0, false, {5});
    require(t.enough && t.donors == std::vector<size_t>({1, 0}), "the donor a request forks did not go last");
    t = room_of(pool, {9}, donors, 1, true, {}, {}, 0, false, {3});
    require(t.enough && t.donors == std::vector<size_t>({1}), "the donor a request shares whole did not go first");
    t = room_of(pool, {9}, donors, npos, false, {}, {}, 0, false, {4});
    require(t.enough && t.donors == std::vector<size_t>({0, 1}), "donors did not go oldest first, the newer alone sparing the oldest");
    t = room_of(pool, {9}, {{0}, {3}}, 0, true, {}, {}, 0, false, {3});
    require(t.enough && t.donors == std::vector<size_t>({1}), "a donor freeing nothing beside the others was taken");
    std::vector<server::Holder> active{{1, true, {1}}, {2, false, {1}}, {3, true, {2}}, {4, true, {0}}};
    const std::vector<std::vector<size_t>> needs{{2}, {2}, {3}, {2}};
    t = room_of(pool, {10}, {}, npos, false, active, needs, 1, true, {3});
    require(t.enough && !t.wait && t.paused == std::vector<std::pair<size_t, bool>>({{3, false}, {2, false}}), "growth did not pause the latest uncapped requests after it, headroom first");
    t = room_of(pool, {10}, {}, npos, false, active, needs, 1, true, {5});
    require(t.enough && t.paused == std::vector<std::pair<size_t, bool>>({{3, false}, {2, true}}), "a paused request's donor did not go when its headroom was short");
    t = room_of(pool, {10}, {}, npos, false, active, needs, 1, false, {1});
    require(!t.enough && t.paused.empty(), "admission paused a request");
    t = room_of(pool, {10}, {}, npos, false, active, needs, 3, true, {3});
    require(!t.enough && t.paused.empty(), "a request paused one admitted before it or a capped one");
    active[2].flying = true;
    t = room_of(pool, {10}, {}, npos, false, active, needs, 1, true, {3});
    require(t.enough && t.wait && t.paused == std::vector<std::pair<size_t, bool>>({{3, false}, {2, false}}), "a plan pausing a request in flight did not wait");
    t = room_of(pool, {10}, {}, npos, false, active, needs, 1, true, {2});
    require(t.enough && !t.wait && t.paused == std::vector<std::pair<size_t, bool>>({{3, false}}), "a plan pausing only requests not in flight waited");
    active[2].flying = false;
    active[1].flying = true;
    t = room_of(pool, {10}, {}, npos, false, active, needs, 1, true, {3});
    require(t.enough && !t.wait, "a capped request in flight held up a plan that does not pause it");
    // Two forks of one prefix, the gain asked of the victims together as Model::freed asks it: donors of blocks {0, 1, 2} and {0, 1, 3} each free one block alone and all four together.
    const std::vector<std::vector<int>> sets{{0, 1, 2}, {0, 1, 3}};
    const server::Gain together = [&](const server::Taken& p) {
        std::vector<int> refs(4, 0), mine(4, 0);
        for (const auto& b : sets)
            for (int id : b) ++refs[(size_t)id];
        for (size_t d : p.donors)
            for (int id : sets[d]) ++mine[(size_t)id];
        size_t n = 0;
        for (size_t id = 0; id < refs.size(); ++id) n += mine[id] && mine[id] == refs[id];
        return std::vector<size_t>{n};
    };
    t = server::make_room({0}, {0, 1}, npos, false, {}, 0, false, {1}, together);
    require(t.enough && t.donors == std::vector<size_t>({0}), "one fork's own block did not do for one block");
    t = server::make_room({0}, {0, 1}, npos, false, {}, 0, false, {2}, together);
    require(t.enough && t.donors == std::vector<size_t>({0, 1}), "two forks of one prefix were counted as freeing it one at a time");
    t = server::make_room({0}, {0, 1}, npos, false, {}, 0, false, {5}, together);
    require(!t.enough && t.donors.empty(), "forks freeing less than asked took something");
    // Victims go in the order given, the scheduler's ranking (Scheduler::ranked): the second donor ranked first goes first and, with the first ranked last but forked, still last.
    const server::Gain apart = [](const server::Taken& p) { return std::vector<size_t>{2 * p.donors.size()}; };
    t = server::make_room({0}, {1, 0}, npos, false, {}, 0, false, {2}, apart);
    require(t.enough && t.donors == std::vector<size_t>({1}), "the donor ranked first did not go first");
    t = server::make_room({0}, {1, 0}, 1, false, {}, 0, false, {2}, apart);
    require(t.enough && t.donors == std::vector<size_t>({0}), "the forked donor did not go last whatever its rank");
}

// The host tier's default size: max_seqs histories within the prefixes' share of the host budget (infer::host_shares), none where the share is unknown or a history takes nothing.
void host_cache_by_hand() {
    require(server::host_state_share(3, 1, 128, 640, 896) == 256, "two states of 128 bytes beside a history of 640 did not take 256 of 896");
    require(server::host_state_share(3, 1, 128, 640, 700) == 60, "the states' share passed what the tier holds above its histories");
    require(server::host_state_share(3, 1, 128, 640, 640) == 0, "a tier that holds only its histories gave the states a share");
    require(server::host_state_share(16, 16, 128, 640, 20000) == 0, "one state slot a sequence gave the states a share");
    require(server::host_state_share(0, 4, 128, 640, 20000) == 0, "fewer state slots than sequences gave the states a share");
    require(server::host_cache_default(640, 1, 2000, 256) == 896, "a history of 640 bytes and 256 for its states did not take 896");
    require(server::host_cache_default(640, 1, 700, 256) == 700, "a history and its states past a cap of 700 bytes did not take 700");
    require(server::host_cache_default(100, 8, 1000) == 800, "8 histories of 100 bytes below a cap of 1000 bytes did not take 800");
    require(server::host_cache_default(100, 8, 800) == 800, "8 histories of 100 bytes at a cap of 800 bytes did not take 800");
    require(server::host_cache_default(100, 8, 500) == 500, "8 histories of 100 bytes past a cap of 500 bytes did not take 500");
    require(server::host_cache_default(std::numeric_limits<size_t>::max() / 2, 4, 500) == 500, "histories whose sum overflows did not take the cap");
    require(server::host_cache_default(100, 8, std::nullopt) == 0, "an unknown cap did not take none");
    require(server::host_cache_default(0, 8, 500) == 0, "histories of no bytes did not take none");
}

// An idle step's history (grow_tokens): the longest whose copy fits the room and allocates no more fresh slabs than the step takes, counted a device, so idle slabs on one device do not pay for another's.
void grow_step_by_hand() {
    // Two devices: the first takes a slab for any copy, the second a slab for every 128 tokens; four slabs stand idle on the first and none on the second.
    const size_t slab = size_t(64) << 20;
    const auto bytes = [&](size_t tokens) { return (1 + tokens / 128) * slab; };
    const auto fresh = [&](size_t tokens) { return tokens / 128; };
    require(server::grow_tokens(8 * slab, 4, 128, 4096, true, bytes, fresh) == 4 * 128, "a step of four fresh slabs took a history that allocates more, its bytes fitting the room through another device's idle slabs");
    require(server::grow_tokens(3 * slab, 4, 128, 4096, true, bytes, fresh) == 2 * 128, "a step took a history past its room");
    require(server::grow_tokens(64 * slab, 64, 128, 4096, true, bytes, fresh) == 4096, "a step with room and slabs for the longest history did not take it");
    // A shortest copy that needs more fresh slabs than a step takes is taken by a step that has taken nothing, and by no other.
    const auto wide = [](size_t) { return size_t(6); };
    require(server::grow_tokens(8 * slab, 4, 128, 4096, true, bytes, wide) == 128 && server::grow_tokens(8 * slab, 4, 128, 4096, false, bytes, wide) == 0, "a model whose shortest copy passes a step's slabs did not grow by that copy alone");
    require(server::grow_tokens(slab, 4, 128, 4096, true, bytes, wide) == 0 && server::grow_tokens(8 * slab, 4, 0, 4096, true, bytes, wide) == 0, "a step took a history with no room or no block for it");
}

// The start line for a host tier that holds some histories: turn_tokens finds the longest in whole blocks (0 where not one fits), the line names it, and turns_line selects among the sentences.
void turns_line_by_hand() {
    const auto slabs = [](size_t tokens) { return (tokens / 128 + 1) * (size_t(1) << 20); };
    require(server::turn_tokens(10 << 20, 128, 4096, slabs) == 9 * 128, "a tier of ten blocks less one for the state did not hold nine");
    require(server::turn_tokens(1 << 20, 128, 4096, slabs) == 0, "a tier of one block's bytes held a history with its state");
    require(server::turn_tokens(size_t(1) << 40, 128, 4096, slabs) == 4096, "a tier past the longest history did not hold it");
    require(server::turn_tokens(10 << 20, 0, 4096, slabs) == 0, "a model with no block tokens held a history");
    const std::string line = server::short_tier_line(size_t(10) << 20, size_t(33) << 20, 1152);
    require(line == "uncapped requests that fill the pool together take turns only while a request's history is within 1152 tokens, a longer one keeping the edge until it ends: host memory for evicted prefixes holds 10 MiB and the longest history a request may have takes 33 MiB (--host-cache-bytes)", "the line for a tier holding part was: " + line);
    // Replies' passes leave a prompt a turn at every stage where the slowest is not busy with them alone, whichever stage that is; before any price the stages count alike (issue 3014).
    using Prices = std::vector<double>;
    require(!server::leaves_turns(Prices{1, 1}, 2) && !server::leaves_turns(Prices{1, 3}, 2) && !server::leaves_turns(Prices{3, 1}, 2) && server::leaves_turns(Prices{1, 3}, 1), "two replies' passes left a turn on two stages, or one did not");
    require(server::leaves_turns(Prices{1, 1, 1}, 2) && server::leaves_turns(Prices{4, 10, 7}, 2) && !server::leaves_turns(Prices{1, 1, 1}, 3), "equal or nearly equal stages gave the wrong turns");
    require(!server::leaves_turns(Prices{1, 10, 1}, 2) && !server::leaves_turns(Prices{1, 1, 10, 1}, 2), "two replies' passes left a turn at a stage slower than the others together");
    require(server::leaves_turns(Prices{0, 0, 0}, 2) && !server::leaves_turns(Prices{0, 0, 0}, 3) && !server::leaves_turns(Prices{0, 0}, 2) && server::leaves_turns(Prices{0}, 1), "stages without a price did not count alike");
    require(server::short_tier_line(0, size_t(33) << 20, 0).find("do not take turns") != std::string::npos, "the line for a tier of none did not say turns are off");
    require(server::short_tier_line(size_t(1) << 20, size_t(33) << 20, 0).find("do not take turns") != std::string::npos, "the line for a tier that holds no history did not say turns are off");
    // The selection: a model that keeps a state with no checkpoint slot refuses every turn (Scheduler::yields), so the line says that first, whatever the tier holds.
    const size_t part = size_t(10) << 20, whole = size_t(40) << 20, need = size_t(33) << 20;
    require(server::turns_line(part, need, 1152, true, 0) == server::no_checkpoint_line(), "a tier holding part, on a model that keeps a state with no checkpoint slot, did not say so first: " + server::turns_line(part, need, 1152, true, 0));
    require(server::turns_line(0, need, 0, true, 0) == server::no_checkpoint_line(), "a tier of none, on a model that keeps a state with no checkpoint slot, did not say so first");
    require(server::turns_line(whole, need, 4096, true, 0) == server::no_checkpoint_line(), "a tier holding a history, on a model that keeps a state with no checkpoint slot, did not say so");
    require(server::turns_line(whole, need, 4096, true, 3).empty() && server::turns_line(whole, need, 4096, false, 0).empty(), "a tier holding a history, with a checkpoint slot or no state, did not take turns silently");
    require(server::turns_line(part, need, 1152, true, 3) == server::short_tier_line(part, need, 1152) && server::turns_line(part, need, 1152, false, 0) == server::short_tier_line(part, need, 1152), "a tier holding part, with a checkpoint slot or no state, did not give the length line");
    require(server::turns_line(0, need, 0, false, 0) == server::short_tier_line(0, need, 0), "a tier of none, on a model with no state, did not give the old sentence");
}

// The growth rule by hand: admission reserves a capped request's history and what it may still generate, an uncapped one's history and a step, and a step falls due only for an uncapped decoding request whose next position passes its blocks.
// Then the logits rows a context reserves, one pass's alone and twice that once passes overlap, and the decode share.
void growth_by_hand() {
    const server::Pools pools{{10, 5}, {4, 8}};
    const server::Growth g{6};
    require(g.entry(9, false, 20, 3) == 26 && g.entry(9, true, 20, 3) == 15, "admission did not reserve the history and what is left, or uncapped a step past it");
    require(pools.blocks_for(0) == std::vector<size_t>({0, 0}) && pools.blocks_for(41) == std::vector<size_t>({10, 5}), "blocks were not counted whole up to the pool");
    require(g.step(pools, true, true, 7, {2, 1}).empty(), "a step fell due while the next position fit");
    require(g.step(pools, true, true, 8, {2, 1}) == std::vector<size_t>({2, 1}), "a due step did not reach a step past the next position");
    require(g.step(pools, false, true, 8, {2, 1}).empty() && g.step(pools, true, false, 8, {2, 1}).empty(), "a capped or prefilling request grew");
    require(g.step(pools, true, true, 8, {}) == std::vector<size_t>({4, 2}), "a request with nothing reserved did not take the whole step");
    require(g.step(pools, true, true, 36, {9, 5}) == std::vector<size_t>({1, 0}), "a step passed what a pool holds");
    // A turn at the pool's edge: the steps that make its change kTurnShare of it, never under one, and one where a time is not measured; a request yields only once it has held the edge a turn, with one waiting and its own history kept.
    require(g.turn(0, 100) == 1 && g.turn(5, 0) == 1 && g.turn(1, 100) == 1 && g.turn(10, 100) == 1 && g.turn(11, 100) == 2 && g.turn(95, 100) == 10, "a turn was not the steps its change is a tenth of, or under one");
    require(g.change(0, 900) == 900 && g.change(900, 60) == 60 && g.change(60, 900) == 60 && g.change(900, 900) == 900 && g.turn(g.change(60, 900), 100) == 6 && g.turn(g.change(900, 900), 100) == 90,
            "a change of turn was not timed as the smaller of the last two: one slow change between quick ones moved the turn, or two in a row did not");
    require(g.yields(2, 2, true, true) && g.yields(3, 2, true, true) && !g.yields(1, 2, true, true) && !g.yields(2, 2, false, true) && !g.yields(2, 2, true, false), "a request gave the edge up before its turn, to nobody, or with nowhere to keep its history");
    const server::LogitRows one = server::logit_rows(1, 5), many = server::logit_rows(4, 5);
    require(one.size == 5 && one.per_pass == 5 && many.size == 20, "the logits rows were not a region a pass slot");
    require(server::decode_share(0, 3, 3) == 0 && server::decode_share(7, 1, 1) == 7 && server::decode_share(7, 3, 2) == 3 && server::decode_share(6, 3, 3) == 2 && server::decode_share(1, 4, 2) == 1,
            "the decode share was not the decoding requests over passes that fill the stages, rounded up");
    require(server::decode_share(7, 2, 3) == 7, "passes that do not fill the stages held a decoding request back");
    require(server::recorded_apart(true, 1) && server::recorded_apart(true, 3), "a tensor group's stage stayed on the scheduler's thread");
    require(!server::recorded_apart(false, 1) && server::recorded_apart(false, 2), "a single device's stage left the scheduler's thread for a pass alone, or stayed on it beside another");
}

// The round by hand: each stage records its oldest waiting pass from the last stage down, one stage a pass, and passes past their last stage retire oldest first.
void rounds_by_hand() {
    auto st = server::round_steps({{true, 5, 1}, {true, 3, 1}, {false, 1, 2}, {true, 4, 2}, {true, 2, 3}, {true, 1, 3}}, 3);
    require(st.advance == std::vector<std::pair<size_t, size_t>>({{3, 2}, {1, 1}}), "a stage did not take its oldest waiting pass, or took a free slot");
    require(st.retire == std::vector<size_t>({5, 4}), "passes past their last stage did not retire oldest first");
    st = server::round_steps({{true, 7, 1}}, 1);
    require(st.advance.empty() && st.retire == std::vector<size_t>({0}), "one stage's pass did not retire the round after it was formed");
    // A fed pass past its last stage retires a round after the older pass past it that feeds it, and alone once that one has retired.
    st = server::round_steps({{true, 9, 1, false, true, true}, {true, 8, 1, false, true, false}}, 1);
    require(st.retire == std::vector<size_t>({1}), "a fed pass retired in the round of the older pass that feeds it");
    st = server::round_steps({{true, 9, 1, false, true, true}, {false, 8, 1, false, true, false}}, 1);
    require(st.retire == std::vector<size_t>({0}), "a fed pass did not retire once the pass that fed it had retired");
    st = server::round_steps({{false, 0, 0}, {false, 0, 0}}, 4);
    require(st.advance.empty() && st.retire.empty(), "a round without passes did something");
    // A pass being recorded: its stage takes no other pass this round, and it neither advances nor retires; a pass formed without its first stage waits for the round to give it that stage.
    st = server::round_steps({{true, 5, 1, true}, {true, 3, 1, false}, {true, 4, 2, false}, {true, 6, 0, false}, {true, 7, 0, false}}, 3);
    require(st.advance == std::vector<std::pair<size_t, size_t>>({{2, 2}, {3, 0}}) && st.retire.empty(),
            "a stage took a pass while it recorded another, or the first stage did not take its oldest waiting pass");
    st = server::round_steps({{true, 1, 2, true}, {true, 2, 3, false}}, 3);
    require(st.advance.empty() && st.retire == std::vector<size_t>({1}), "a pass being recorded at its last stage advanced or retired");
    // A replies' pass formed after two chunk passes waiting at the same stage goes first; the chunk passes keep their order, and a stage with chunk passes alone takes the oldest.
    st = server::round_steps({{true, 3, 1, false, false}, {true, 4, 1, false, false}, {true, 5, 1, false, true}, {true, 6, 0, false, false}, {true, 7, 0, false, false}}, 2);
    require(st.advance == std::vector<std::pair<size_t, size_t>>({{2, 1}, {3, 0}}) && st.retire.empty(), "a replies' pass waited behind a chunk pass formed before it");
    st = server::round_steps({{true, 3, 1, false, true}, {true, 4, 1, false, true}, {true, 5, 1, false, false}}, 2);
    require(st.advance == std::vector<std::pair<size_t, size_t>>({{0, 1}}), "two replies' passes did not go oldest first");
    // A stage recording a chunk pass still takes a replies' pass waiting there, which its thread records between the chunk's groups; one recording a replies' pass takes none, and a chunk never cuts in.
    st = server::round_steps({{true, 3, 1, true, false}, {true, 4, 1, false, true}, {true, 5, 1, false, false}}, 2);
    require(st.advance == std::vector<std::pair<size_t, size_t>>({{1, 1}}), "a replies' pass did not cut in at a stage recording a chunk");
    st = server::round_steps({{true, 3, 1, true, true}, {true, 4, 1, false, true}, {true, 5, 1, false, false}}, 2);
    require(st.advance.empty(), "a pass cut in at a stage recording a replies' pass");
    st = server::round_steps({{true, 3, 1, true, false}, {true, 4, 1, false, false}}, 2);
    require(st.advance.empty(), "a chunk pass cut in at a stage recording a chunk");
    // A prompt's pass forms before the replies' next only once more than a lap of theirs went since its last, and never a chunk more than the round's.
    require(!server::prompt_due(3, 3, 0, 5) && server::prompt_due(4, 3, 0, 5) && server::prompt_due(4, 3, 1, 5) && !server::prompt_due(9, 3, 2, 5) && !server::prompt_due(9, 0, 0, 2),
            "prompt work due before the replies' pass");
    // Replies that are owed time go before a prompt that is due, and never in more passes than their share.
    require(server::replies_first(true, true, 0, 2) && server::replies_first(false, false, 1, 2) && !server::replies_first(true, false, 0, 2) && !server::replies_first(false, true, 2, 2),
            "the replies' pass before or behind a prompt that is due");
}

// The logits rows by hand: runs follow the newest and wrap to row 0, come back oldest first, and a run given back early waits for the ones before it.
// A wait for a write by hand, and a request read as a prompt's or a reply's.
void waits_by_hand() {
    // How long nothing may reach the disk (server::standstill_ms): the longest of 5 s, a tenth of computing the rows again, four chunks at the rate and 1.5 times the last flush's bytes, never past computing them.
    require(server::standstill_ms(0, 1e9, 4e6, 0) == 0, "a standstill was bounded with no measure of recomputing");
    require(server::standstill_ms(1000, 0, 4e6, 0) == 1000 && server::standstill_ms(20000, 0, 4e6, 0) == 5000 && server::standstill_ms(80000, 1e9, 4e6, 0) == 8000,
            "a standstill was not 5 s or a tenth of recomputing the rows, or was longer than recomputing them");
    require(server::standstill_ms(80000, 1e6, 4e6, 0) == 16000 && server::standstill_ms(10000, 1e6, 4e6, 0) == 10000, "a slow disk's standstill was not four chunks at its rate, or longer than recomputing the rows");
    require(server::standstill_ms(80000, 1e9, 4e6, 20e9) == 30000 && server::standstill_ms(20000, 1e9, 4e6, 20e9) == 20000 && server::standstill_ms(80000, 0, 4e6, 20e9) == 8000,
            "a last flush had not half as long again as its bytes take at the rate, or longer than recomputing the rows");
    // When the wait ends (server::room_wait_ms): at the constant or by the cost for room alone; for a write in flight a standstill after the store last moved, however long ago; for one not begun not before the constant.
    require(server::room_wait_ms(15000, 0, true, 0, 0) == 15000 && server::room_wait_ms(15000, 1000) == 1000 && server::room_wait_ms(15000, 60000) == 15000, "a wait for room was not the constant, or longer than recomputing the rows");
    require(server::room_wait_ms(15000, 60000, true, 7000, 6000) == 13000 && server::room_wait_ms(15000, 60000, true, 58000, 6000) == 60000 && server::room_wait_ms(15000, 60000, true, -60000, 6000) == -54000,
            "a wait for a write in flight did not end a standstill after the store last moved, or outlasted recomputing the rows");
    require(server::room_wait_ms(15000, 60000, false, -60000, 6000) == 15000 && server::room_wait_ms(15000, 60000, false, 7000, 6000) == 22000 && server::room_wait_ms(15000, 200000, false, 0, 20000) == 20000,
            "a wait for a write not yet begun did not last the constant from the wait's begin or the store's last move");
    // The cap of a wait (server::AwaitedCost): the most the awaited donor's rows cost while files of it land, and another donor's cost, higher or lower, from the start.
    server::AwaitedCost awaited;
    require(awaited.most(7, 60000) == 60000 && awaited.most(7, 20000) == 60000 && awaited.most(7, 70000) == 70000, "files that landed lowered the cap of a wait for their donor's write");
    require(awaited.most(8, 1000) == 1000 && awaited.most(7, 20000) == 20000 && awaited.most(0, 30000) == 30000, "a wait for another donor's write kept the cap of the one before");
    // The write in flight's own rate (server::in_flight_rate): none before a second or 256 MiB, then its bytes over its time.
    require(server::in_flight_rate(100 << 20, 0.5) == 0 && server::in_flight_rate(0, 0) == 0 && server::in_flight_rate(uint64_t(512) << 20, 0) == 0 &&
                server::in_flight_rate(100 << 20, 2.0) == double(50 << 20) && server::in_flight_rate(uint64_t(512) << 20, 0.5) == double(uint64_t(1) << 30) && server::in_flight_rate(0, 3.0) == 0,
            "a write in flight's rate was not its bytes over its time past its minimum");
    // A request is a prompt's before its first token and while its cache lacks more than its last token, as a resumed one's does; a reply's rows in a pass in flight, its cache one short or whole, keep it a reply.
    require(server::reads_prompt(0, 0, 40) && server::reads_prompt(0, 40, 40) && server::reads_prompt(30, 0, 70) && server::reads_prompt(30, 68, 70) && !server::reads_prompt(30, 69, 70) &&
                !server::reads_prompt(30, 70, 70),
            "a request was read as a prompt's or a reply's wrongly");
}

void rows_by_hand() {
    const server::LogitRows rows = server::logit_rows(3, 8);
    require(rows.size == 24 && rows.per_pass == 8, "the logits rows were not a region a pass slot");
    require(server::take_rows(rows, 0, 8) == 0 && server::take_rows(rows, 2, 1) == 16 && server::take_rows(rows, 1, 0) == 8, "a pass's rows were not its slot's region");
    require(server::take_rows(rows, 1, 9) == rows.size && server::take_rows(rows, 3, 1) == rows.size, "a pass wanting more than a slot's rows, or a slot past the reservation, found rows");
    // Replies' passes recorded between a chunk's groups retire before the chunk formed ahead of them, so their rows must not depend on that order.
    const server::LogitRows three = server::logit_rows(3, 16);
    const size_t chunk = server::take_rows(three, 0, 1);
    for (size_t i = 0; i < 16; ++i) {
        const size_t reply = server::take_rows(three, 1 + i % 2, 8);
        require(reply != three.size && reply != chunk, "a replies' pass found no logits rows of its own behind a chunk pass still in flight");
    }
}

// An uncapped request whose growth step falls due and a queued capped request that fits only in the room that step needs, in one round: the step takes the room and the newer request waits.
void due_step_first() {
    Sim sim(1, 1, 1);
    sim.max_seqs = 3;
    sim.ubatch = 512;
    sim.growth.tokens = 256;
    sim.pools.blocks = {18, 9};
    sim.rows = server::logit_rows(1, sim.max_seqs);
    Sim::Req a;
    a.id = 1, a.admission = 1, a.uncapped = true, a.prompt = 40, a.gen = 345, a.len = 384;
    a.max_tokens = sim.limit() - a.prompt;
    a.need = sim.blocks_for(384);
    sim.active.push_back(a);
    sim.reserved = a.need;
    Sim::Req d;
    d.id = 2, d.prompt = 138, d.max_tokens = 600;
    sim.queue.push_back(d);
    sim.next_id = 3, sim.admissions = 1, sim.first_admitted = 1;
    require(sim.blocks_for(d.prompt + d.max_tokens) == std::vector<size_t>({12, 6}), "the case's queued request needs the room its step leaves free");
    sim.fail_per_mille = 0;
    sim.round();
    require(sim.stalls == 0 && !sim.active[0].stalled && sim.queue.size() == 1,
            "a growth step due beside a newer request's admission: " + std::to_string(sim.stalls) + " stalls and " + std::to_string(sim.queue.size()) +
            " queued, against 0 and 1");
}

// A chunk recorded in groups at the first stage of a tensor group while a reply waits: the replies' pass forms beside it and is recorded between two of its groups, within the groups queued, and every lap still holds.
void replies_beside_chunk() {
    Sim sim(5, 2, 3);
    sim.threaded.assign(2, 1);
    sim.grouped = true;
    sim.layers = 12;
    sim.slow = 6;
    sim.lap = sim.lap * (sim.slow + 1) + sim.slow + 1;
    sim.fail_per_mille = 0;
    sim.ubatch = 16;
    Sim::Req a;
    a.id = 1, a.prompt = 3, a.max_tokens = 40, a.line = 1;
    Sim::Req b;
    b.id = 2, b.prompt = 300, b.max_tokens = 1, b.line = 2;
    sim.queue = {a, b};
    sim.next_id = 3, sim.admissions = 2;
    for (int i = 0; i < 20000 && sim.ended < 2; ++i) sim.round();
    require(sim.ended == 2, "the case's requests never ended");
    require(sim.formed_beside > 0 && sim.urgent_first > 0, "a replies' pass waited for a chunk's recording at the first stage to end: " + std::to_string(sim.formed_beside) + " formed beside it, " +
                                                             std::to_string(sim.urgent_first) + " recorded between its groups");
}

// A four-stage layer split whose hand-overs are served on the devices, the layout of a ROCm layer split: the stages past the first have threads, and the first where it reads its rows or passes hold theirs (server::stage_threaded).
// Two replies beside two 300-token prompts then go in between two of a chunk's groups at each of them over 16 seeds, its wait held to kQueuedGroups groups (Sim::urgent_stage), rather than behind the chunk's whole stage.
void replies_beside_chunk_on_served_stages() {
    for (const auto& [reads, holds] : {std::pair{false, false}, std::pair{true, false}, std::pair{false, true}}) {
        std::vector<size_t> taken(4, 0);
        for (uint32_t seed = 1; seed <= 16; ++seed) {
            Sim sim(seed, 4, 5);
            for (size_t s = 0; s < 4; ++s) sim.threaded[s] = server::stage_threaded(5, s, false, true, false, reads && s == 0, holds);
            require(sim.threaded == std::vector<char>({char(reads || holds), 1, 1, 1}), "a pipelined split's device stages past the first have no thread of their own");
            sim.grouped = false;
            sim.layers = 12;
            sim.slow = 6;
            sim.lap = sim.lap * (sim.slow + 1) + sim.slow + 1;
            sim.fail_per_mille = 0;
            sim.ubatch = 16;
            sim.queue.clear();
            for (uint64_t id = 1; id <= 4; ++id) {
                Sim::Req r;
                r.id = id, r.prompt = id % 2 ? 3 : 300, r.max_tokens = id % 2 ? 40 : 1, r.line = id;
                sim.queue.push_back(r);
            }
            sim.next_id = 5, sim.admissions = 4;
            for (int i = 0; i < 40000 && sim.ended < 4; ++i) sim.round();
            require(sim.ended == 4, "the case's requests never ended");
            sim.urgent_at.resize(4, 0);
            for (size_t s = 0; s < 4; ++s) taken[s] += sim.urgent_at[s];
        }
        std::printf("server-passes: served layer split%s, urgent takes by stage %zu %zu %zu %zu\n", reads ? " reading its rows at the first stage" : holds ? " whose passes hold their rows" : "", taken[0], taken[1], taken[2], taken[3]);
        for (size_t s = 1; s < 4; ++s)
            require(taken[s] > 0, "a reply waited behind a chunk's whole stage " + std::to_string(s) + " of a served layer split");
    }
    require(!server::stage_threaded(1, 2, false, true, false, false, true) && !server::stage_threaded(5, 2, false, true, true, false, true), "a lone pass or a host stage got a thread");
}

// One schedule of random submissions, cancellations and rounds, every eighth drained; `priced` draws its prices anew now and then.
void run_schedule(Sim& sim, uint32_t seed, size_t S, size_t P, bool priced = false) {
    const bool drain = seed % 8 == 0;
    const size_t events = 20 + sim.rng() % 200;
    const double rate = 0.05 + (double)(sim.rng() % 100) / 400.0;
    double last = 0;
    try {
        for (size_t e = 0; e < events; ++e) {
            for (double t = sim.clock - last; t > 0; t -= 1.0)
                if ((double)(sim.rng() % 1000) < 1000.0 * rate * std::min(t, 1.0)) sim.submit();
            last = sim.clock;
            if (sim.rng() % 100 < 3) sim.cancel();
            if (priced && sim.rng() % 4 == 0) sim.price();
            sim.round();
        }
        if (drain) {
            // Submissions stop, and every request ends.
            const size_t submitted = sim.next_id - 1;
            for (int i = 0; i < 200000 && sim.ended < submitted; ++i) sim.round();
            require(sim.ended == submitted, std::to_string(submitted - sim.ended) + " requests never ended");
            require(sim.reserved == std::vector<size_t>(sim.reserved.size(), 0) || !sim.donors.empty(), "a drained pool holds blocks no donor holds");
        }
        sim.stop();
    } catch (const std::exception& e) {
        throw std::runtime_error("schedule " + std::to_string(seed) + " (" + std::to_string(S) + " stages, " + std::to_string(P) + " slots): " + e.what());
    }
}
// Random schedules: schedule n runs over 1 + n % 4 stages and 1 to twice that many pass slots, submissions arriving with the host's time, and ends either in a stop at a random round or, one in eight, once every request has ended.
void random_schedules(size_t n) {
    size_t totals[14] = {0}, rounds = 0, recorded = 0, record_failures = 0, held_formations = 0, continued_passes = 0, replies_passes = 0, chunk_passes = 0, jobs_passes = 0, urgent_single = 0, urgent_group = 0, urgent_first = 0, formed_beside = 0;
    for (uint32_t seed = 1; seed <= n; ++seed) {
        const size_t S = 1 + seed % 4, P = 1 + (seed / 4) % (2 * S);
        Sim sim(seed, S, P);
        sim.randomize();
        run_schedule(sim, seed, S, P);
        const size_t counts[14] = {sim.ended, sim.pauses, sim.stalls, sim.taken_back, sim.waits, sim.resolved, sim.failures, sim.flying_cancels, sim.unrecorded_cancels,
                                   sim.stateful ? sim.pauses : 0, sim.passed_reads, sim.reads_past_bound, sim.failed_reads, sim.yields};
        for (size_t i = 0; i < 14; ++i) totals[i] += counts[i];
        rounds += sim.round_no;
        recorded += sim.recorded;
        record_failures += sim.record_failures;
        held_formations += sim.held_formations;
        continued_passes += sim.continued_passes;
        replies_passes += sim.replies_passes;
        chunk_passes += sim.chunk_passes;
        jobs_passes += sim.jobs_passes;
        urgent_single += sim.urgent_taken[0];
        urgent_group += sim.urgent_taken[1];
        urgent_first += sim.urgent_first;
        formed_beside += sim.formed_beside;
    }
    // Enough schedules must meet every rule's case.
    if (n >= 1000) {
        require(recorded > 0 && record_failures > 0 && held_formations > 0, "the schedules met no stage recorded on a thread of its own, none that failed while it was recorded, or no formation held for the first stage's recorder");
        require(continued_passes > 0, "the schedules met no prompt continued while its slice before was in flight");
        require(replies_passes > 0 && chunk_passes > 0, "the schedules formed no pass of replies alone or no prompt's chunk alone while both waited");
        require(jobs_passes > 0, "the schedules formed no pass of a job's rows");
        require(urgent_single > 0 && urgent_group > 0, "the schedules recorded no replies' pass between a chunk's groups on a single device's stage, or none on a tensor group's");
        require(formed_beside > 0 && urgent_first > 0, "the schedules formed no replies' pass beside a chunk recorded at the first stage, or recorded none between its groups there");
    }
    if (n >= 1000)
        for (size_t i = 1; i < 14; ++i) require(totals[i] > 0, "the schedules met no case " + std::to_string(i) + " of pauses, stalls, donors taken back, plans waiting on a request in flight, the oldest request's waits ended, failures, cancellations in flight, cancellations before a first stage, pauses of a model keeping a state, requests passing one waiting for its read, reads given up at their bound, reads that failed and turns at the pool's edge");
    std::printf("server-passes: %zu schedules, %zu rounds, %zu requests, %zu pauses (%zu keeping a state), %zu stalls, %zu donors taken back, %zu growth plans that waited on a request in flight, %zu waits of the oldest request ended in the round the request left flight, %zu failed passes, %zu cancellations in flight (%zu before a first stage), %zu admissions past a request waiting for its read, %zu reads given up at their bound, %zu failed reads, %zu turns at the pool's edge\n",
                n, rounds, totals[0], totals[1], totals[9], totals[2], totals[3], totals[4], totals[5], totals[6], totals[7], totals[8], totals[10], totals[11], totals[12], totals[13]);
    std::printf("server-passes: %zu stages recorded on a thread of their own, %zu of them failing as they ended, %zu formations held for the first stage's recorder, %zu prompt passes continuing a slice in flight, %zu passes of replies and %zu chunks while both waited, %zu job slices, none beside a reply or a client prompt\n",
                recorded, record_failures, held_formations, continued_passes, replies_passes, chunk_passes, jobs_passes);
    std::printf("server-passes: %zu replies' passes recorded between a chunk's groups on a single device's stage and %zu on a tensor group's, each within %zu groups\n", urgent_single, urgent_group,
                infer::kQueuedGroups);
    std::printf("server-passes: %zu replies' passes formed beside a chunk recorded at the first stage, %zu recorded between its groups there\n", formed_beside, urgent_first);
}

// Schedules of quick prompts beside slow replies: rides, a prompt's slice behind one, and what fails with them.
void quick_schedules(size_t n) {
    size_t rounds = 0, rides = 0, held = 0, followed = 0, undone = 0, with_more = 0, failed = 0, slow = 0;
    for (uint32_t seed = 1; seed <= n; ++seed) {
        const size_t S = 2 + seed % 3, P = S + 1 + (seed / 3) % S;
        Sim sim(seed, S, P);
        sim.randomize();
        sim.slow_replies();
        run_schedule(sim, seed, S, P, true);
        rounds += sim.round_no;
        rides += sim.quick_rides;
        held += sim.rides_held;
        followed += sim.rides_followed;
        undone += sim.rides_undone;
        with_more += sim.rides_undone_with_more;
        failed += sim.rides_failed;
        slow += sim.slow_turns;
    }
    std::printf("server-passes: %zu quick schedules, %zu rounds, %zu rides of a quick prompt, %zu formations that held one back for its ride, %zu slices behind a ride in flight, %zu rides undone by a slice behind them that failed, %zu of them with another slice, %zu rides that failed with a slice behind them\n",
                n, rounds, rides, held, followed, undone, with_more, failed);
    std::printf("server-passes: %zu formations in which a slow stage kept a replies' pass back that equal stages would let go\n", slow);
    if (n >= 500) require(rides && held && followed && undone && with_more && failed, "the quick schedules met no ride, no prompt held back for one, no slice behind one, or no failure of either with the other in flight");
    if (n >= 500) require(slow > 0, "the quick schedules met no stage slow enough to keep a replies' pass back");
}

// The groups a paced stage keeps queued (infer::queued_groups): kQueuedGroups as a floor, past it enough device time to cover the host's replies' recording and the next group, and never past the stage's wait.
// The recording it covers is the median of the last few (infer::recording_median), so one inflated sample moves no queue, and the layout cuts a chunk's groups so the covering queue fits the wait.
void pacing_by_hand() {
    const size_t k = infer::kQueuedGroups;
    const double open = std::numeric_limits<double>::infinity();
    require(infer::queued_groups(0, 0, open) == k && infer::queued_groups(20, 0, open) == k && infer::queued_groups(0, 5, open) == k, "a stage without a measured group or replies' recording did not keep kQueuedGroups");
    require(infer::queued_groups(4, 7, open) == k && infer::queued_groups(7, 7, open) == k, "a group that outlasts the replies' recording kept more than kQueuedGroups");
    // A measured layer-4 reading: one-layer groups of about 7 ms against about 14 ms or more of recording the urgent replies' stage.
    require(infer::queued_groups(14.5, 7, open) == 4 && infer::queued_groups(30, 7, open) == 6, "a replies' recording longer than the queued groups was not covered with the next group");
    for (double g = 0.5; g < 40; g *= 1.7)
        for (double r = 0.3; r < 200; r *= 1.9) {
            const size_t n = infer::queued_groups(r, g, open);
            require(n >= k && (n - 1) * g >= r - 1e-9 && (n <= k || (n - 2) * g < r), "the queued groups did not cover a replies' recording with the fewest groups");
            // The queue's device time never passes the stage's wait, one group alone excepted, and within it the covering queue is kept.
            for (double w = 0.2; w < 400; w *= 1.6) {
                const size_t m = infer::queued_groups(r, g, w);
                require(m >= 1 && ((double)m * g <= w + 1e-9 || m == 1), "a paced stage queued past the layout's wait");
                require(m == std::min(n, std::max<size_t>(1, (size_t)std::floor(w / g))), "a paced stage kept fewer groups than its wait allows");
            }
        }
    // A measured 2x2 tail: a 125 ms gap less one replies' pass of 46 ms leaves 39.5 ms at each of two stages; an inflated 300 ms recording would ask 25 groups of 13 ms, and the wait holds three.
    const double wait = infer::stage_wait_ms(125, 1, 46, 2);
    require(std::abs(wait - 39.5) < 1e-9 && infer::stage_wait_ms(40, 2, 30, 2) == 0, "a reply's wait at a stage was read wrongly");
    require(infer::queued_groups(300, 13, wait) == 3 && infer::queued_groups(300, 13, open) == 25, "an inflated replies' recording grew the queue past the wait");
    // One recording held 300 ms by a lookup or an allocation among seven of about 9 ms leaves the median, and so the queue, within the seven.
    const std::array<double, 8> ring{9, 9.5, 8.7, 300, 9.1, 8.9, 9.2, 9.3};
    const double median = infer::recording_median(ring, 8);
    require(median >= 8.7 && median <= 9.5, "one inflated replies' recording moved the median past the others");
    require(infer::queued_groups(median, 7, open) == infer::queued_groups(9.5, 7, open) && infer::queued_groups(median, 7, open) < infer::queued_groups(300, 7, open), "one inflated replies' recording inflated the queue");
    require(infer::recording_median(ring, 0) == 0 && infer::recording_median(ring, 1) == 9 && infer::recording_median(ring, 3) == 9, "the median of the first recordings was read wrongly");
    // The layout cuts a chunk's groups by the host's recording, so the queue covering it fits the wait: one reply over two stages of 24 layers at 20 ms, gap 120, 40 ms a stage.
    const auto flat = [](size_t) { return std::vector<double>(2, 20.0); };
    const auto unpriced_slice = [](size_t) { return 0.0; };
    for (double h : {0.0, 5.0, 15.0, 30.0, 39.0}) {
        const server::Layout l = server::pipeline_layout(1, 3, 2, std::vector<size_t>(2, 24), 120, flat, unpriced_slice, 512, std::vector<double>(2, h));
        const double g = l.budget_ms / 24.0;
        require(std::abs(l.wait_ms - 40) < 1e-9 && l.budget_ms <= 24.0 * (40 - h) / (double)k + 1e-9, "the layout did not cut a chunk's groups by the host's recording");
        require(g <= 0 || (double)infer::queued_groups(h, g, l.wait_ms) * g <= l.wait_ms + 1e-9, "the queue covering the host's recording passed the layout's wait");
    }
}

// The service rule's policy by hand (docs/SERVER.md, The price table, The service rule, Prompt shares): depth bands, the price table's prices and its slice search, the gap and packing, and each share rule's choice.
void service_by_hand() {
    require(server::depth_band(0) == 0 && server::depth_band(4095) == 0 && server::depth_band(4096) == 1 && server::depth_band(8191) == 1 && server::depth_band(8192) == 2 &&
                server::depth_band(150000) == 6 && server::depth_band(262143) == 6 && server::depth_band(262144) == 7,
            "a depth band was read wrongly");
    server::PriceTable t;
    server::PassWork decode;
    decode.decode(1, 100);
    decode.decode(1, 5000);
    require(decode.decode_rows == 2 && decode.decode_band == 1, "decode rows took another band than their deepest's");
    require(t.predict(decode) == 0, "a table that measured nothing predicted");
    // A decode cell's first measure pays its width's one-time costs, so the cell prices from the lesser of its next two, and one stall does not price it.
    require(t.observe(decode, 30) && t.predict(decode) == 0 && t.decode.at({1, 2}).last_ms == 30, "a decode cell's first measure priced it");
    require(t.observe(decode, 10) && t.predict(decode) == 0, "a decode cell's second measure priced it alone");
    require(t.observe(decode, 12) && t.predict(decode) == 10, "a decode pass alone was not priced at the lesser of its second and third measures");
    t.observe(decode, 14);
    require(std::fabs(t.decode.at({1, 2}).ms - (0.75 * 10 + 0.25 * 14)) < 1e-9 && t.decode.at({1, 2}).last_ms == 14 && t.decode.at({1, 2}).samples == 4, "a cell did not keep the forgetting mean and the last measure");
    server::PassWork three;
    three.decode(3, 5000);
    require(t.predict(three) == t.decode.at({1, 2}).ms, "three decode rows did not take the nearest measured rows of their band");
    // A reply crossing into a deeper band not yet measured takes the band below's price, and a band below every measure has none.
    // On the owner's scenario of 2026-10-29 a reply crossing 8192 and 16384 tokens read as unpriced and let a whole ubatch's chunk through.
    require(t.decode_ms(4, 2) == t.decode.at({1, 2}).ms && t.decode_ms(0, 2) == 0, "a decode band not yet measured did not take the band below's price");
    const auto chunk = [](size_t cls, size_t rows, size_t depth) {
        server::PassWork w;
        w.chunk(cls, rows, depth);
        return w;
    };
    require(t.observe(chunk(7, 30, 0), 40) && t.chunks.count({7, 0, 32}), "a slice alone was not priced at its rows' step");
    server::PassWork both = chunk(7, 30, 0);
    both.decode(1, 5000);
    require(std::fabs(t.predict(both) - (40 + t.decode.at({1, 2}).ms)) < 1e-9, "a pass of two parts was not predicted as its parts");
    // A slice beside priced decode rows takes what remains; one beside a pass shorter than their price, or a pass of two slices, prices nothing.
    server::PassWork pair = chunk(7, 30, 0);
    pair.chunk(7, 30, 0);
    require(!t.observe(pair, 99) && t.observe(both, 40 + t.decode.at({1, 2}).ms) && std::fabs(t.chunks.at({7, 0, 32}).last_ms - 40) < 1e-9 && !t.observe(both, 1),
            "a slice beside priced decode rows was not priced at what remains, or a pass of two slices priced one");
    require(t.predict(chunk(7, 64, 0)) == 80 && t.predict(chunk(7, 16, 0)) == 40 && t.predict(chunk(7, 16, 4096)) == 0 && t.predict(chunk(8, 16, 0)) == 0,
            "a slice's rows not measured were not priced from their class and band's nearest measure");
    // The objective's gap: 8 tokens a second give 125 ms a token and two tokens a step 250 ms; a drafting reply of 16 tokens a step is held to the step gap's maximum, which exactly 4 reach without passing it.
    const server::StepGap drafting = server::step_gap(16), edge = server::step_gap(4);
    require(server::step_gap(1).ms == 125 && server::step_gap(2).ms == 250 && !server::step_gap(2).capped && drafting.capped && drafting.ms == server::kMaxStepGapMs && !edge.capped && edge.ms == 500,
            "the reply objective's gap was read wrongly");
    // The reply share: a 265 ms chunk beside 12.6 ms replies gives them 20 passes alone.
    require(server::kReplyShare == 0.5 && server::share_gap(160) == 320, "the gap of the replies' half was read wrongly");
    // Beside a held pass the replies get half of their own rate: more of the device the slower their pass is there, never all of it, and half of it while a price is missing or no higher.
    require(std::fabs(server::rate_share(20, 26) - 0.65) < 1e-12 && server::rate_share(20, 20) == 0.5 && server::rate_share(20, 15) == 0.5 && server::rate_share(0, 26) == 0.5 && server::rate_share(20, 0) == 0.5,
            "the replies' share of the device beside a held pass does not give half of their rate");
    require(server::rate_share(20, 40) == 1 - server::kPromptShare && server::rate_share(1, 1e9) == 1 - server::kPromptShare, "slow replies' passes left a held prompt less than its share");
    {
        server::PriceTable p;
        server::PassWork alone, beside;
        alone.decode(2, 100), beside.decode(2, 100), beside.beside = true;
        for (const double ms : {30.0, 10.0, 12.0}) p.observe(alone, ms);
        require(p.cell_ms(0, 2) == 10 && p.cell_ms(server::kBesideBands, 2) == 0 && p.predict(beside) == 10, "a pass beside a held one, not yet measured, did not take its price alone, or has a cell");
        for (const double ms : {60.0, 25.0, 27.0}) p.observe(beside, ms);
        require(p.cell_ms(0, 2) == 10 && p.predict(alone) == 10 && p.predict(beside) == 25 && p.cell_ms(server::kBesideBands, 3) == 0, "passes beside a held one moved the price of those alone");
    }
    // The passes of `pass_ms` the replies run alone after a chunk of `chunk_ms` that rode one of them, `plain_ms` being their pass without drafts.
    const auto alone_after = [](double chunk_ms, double pass_ms, double plain_ms) {
        server::ReplyDebt d;
        d.chunk(chunk_ms, pass_ms, 1);
        size_t n = 0;
        for (; n < 100 && d.due(plain_ms); ++n) d.paid(pass_ms);
        return n;
    };
    require(alone_after(265, 12.6, 12.6) == 20 && alone_after(10, 12.6, 12.6) == 0 && alone_after(0, 12.6, 12.6) == 0 && alone_after(265, 0, 0) == 0,
            "the replies' passes alone under the reply share were counted wrongly");
    // A verify pays its own time, so verifies of 125 ms after a 265 ms chunk are one and not the seven their 33 ms plain pass would be.
    require(alone_after(265, 33, 33) == 7 && alone_after(265, 125, 33) == 1 && alone_after(130, 125, 33) == 0, "the replies' verifies did not pay for their own time under the reply share");
    // Chunks of 18 ms each owe less than half a pass of 12.6 ms past the one they ride, and over many the replies still have half of the time.
    server::ReplyDebt small;
    double chunks_ms = 0, replies_ms = 0;
    for (size_t i = 0; i < 100; ++i) {
        small.chunk(18, 12.6, 1), chunks_ms += 18, replies_ms += 12.6;
        for (; small.due(12.6); replies_ms += 12.6) small.paid(12.6);
    }
    require(replies_ms > chunks_ms - 12.6 && replies_ms < chunks_ms * 1.1, "short chunks one after another took the replies' half of the time");
    // The lap (pipeline_layout): on one slot a chunk rides the replies' pass and takes what they leave; one reply over two stages at 20 ms a stage beside two chunk passes leaves what they do too.
    // `slices(fixed, ms)` prices a slice of n steps of kPieceStep rows at fixed + n * ms; the layout takes the smallest at its price where none fits the budget.
    const auto flat = [](size_t S, double ms) { return [=](size_t) { return std::vector<double>(S, ms); }; };
    const auto layers = [](size_t S) { return std::vector<size_t>(S, 24); };
    const auto slices = [](double fixed, double ms) {
        return [=](size_t rows) { return fixed + ms * (double)(rows / server::kPieceStep); };
    };
    const server::Layout riding = server::pipeline_layout(1, 1, 1, layers(1), 120, flat(1, 20), slices(0, 25), 1024), riding2 = server::pipeline_layout(3, 1, 2, layers(2), 120, flat(2, 20), slices(0, 10), 1024);
    require(riding.passes == 1 && riding.chunks == 1 && riding.met && riding.budget_ms == 100 && riding.rows == 64 && riding2.budget_ms == 80,
            "a chunk riding the replies' pass did not take the chunk budget");
    // Over four uneven stages the replies' pass takes 60 ms in all, and the chunk the 440 ms that leaves of the gap.
    const server::Layout uneven = server::pipeline_layout(1, 1, 4, layers(4), 500, [](size_t) { return std::vector<double>{45, 5, 5, 5}; }, slices(80, 20), 1024);
    require(uneven.met && uneven.budget_ms == 440 && uneven.rows == 18 * server::kPieceStep, "a chunk over uneven stages was not planned by the pass's whole time");
    // One reply over two stages and three slots: a chunk pass at every stage, recorded in groups the replies' pass goes between, within the 40 ms wait the gap leaves a stage, 24 * 40 / 2 = 480 ms.
    // Slices of 20 ms and 5 ms a step: 352 rows at 130 ms score highest, the step 40 + 2 * 2 * 130 / 24 = 61.7 ms and the lap 130 / (1 - 20 / 61.7) = 192.3 ms, 2 * 352 / 192.3 / 61.7; the budget is that slice's time.
    const server::Layout lone = server::pipeline_layout(1, 3, 2, layers(2), 120, flat(2, 20), slices(20, 5), 1024);
    require(lone.passes == 1 && lone.chunks == 2 && lone.met && lone.budget_ms == 130 && lone.rows == 352, "one reply's layout over two stages was priced wrongly");
    require(!server::pipeline_layout(0, 3, 2, layers(2), 120, flat(2, 20), slices(20, 5), 1024).passes, "a layout was formed without a reply");
    // A slice without a fixed cost buys the prompts nothing a smaller one does not, so the smallest slice, 16 rows at 25 ms, wins: the replies' step is the shortest and the rows a millisecond the same.
    const server::Layout smallest = server::pipeline_layout(1, 3, 2, layers(2), 120, flat(2, 20), slices(0, 25), 1024);
    require(smallest.met && smallest.passes == 1 && smallest.chunks == 2 && smallest.rows == server::kPieceStep && smallest.budget_ms == 25, "a slice without a fixed cost was not cut to the smallest");
    // The 2x2 tail: one reply at 8.6 ms a stage over two stages beside two chunk passes, slices of 32, 48 and 64 rows at 49, 57 and 65 ms, the 53.9 ms wait a stage allowing 646.8 ms.
    // 64 rows score highest, 0.0487 against 0.0428 for 48, at a 28 ms step.
    const auto measured = [](size_t rows) { return rows == 64 ? 65.0 : rows == 48 ? 57.0 : rows == 32 ? 49.0 : rows == 16 ? 32.0 : 0.0; };
    const server::Layout tail = server::pipeline_layout(1, 3, 2, layers(2), 125, flat(2, 8.6), measured, 64);
    require(tail.passes == 1 && tail.chunks == 2 && tail.met && tail.rows == 64 && tail.budget_ms == 65, "a reply's lap over two stages was priced past the objective's gap");
    // The candidates are by the table's prices alone: a 32-row slice priced over the budget is skipped and 64 still wins, and with room above 64 the unpriced 128 is tried at the budget so its first pass measures it.
    const auto stale = [&](size_t rows) { return rows == 32 ? 700.0 : measured(rows); };
    const server::Layout skipped = server::pipeline_layout(1, 3, 2, layers(2), 125, flat(2, 8.6), stale, 64), untried = server::pipeline_layout(1, 3, 2, layers(2), 125, flat(2, 8.6), measured, 512);
    require(skipped.met && skipped.rows == 64 && skipped.budget_ms == 65, "a slice priced over the budget capped the candidates below it");
    require(untried.met && untried.rows == 128 && std::abs(untried.budget_ms - 646.8) < 1e-6, "a slice not yet priced within twice the largest priced was not tried at the budget");
    // A size's first pass is slow, 1.4 times the later ones at 150 ms and 3.6 a row, so 64 and 80 rows pass the 477 ms the replies' pass leaves of the gap once and fit after: the rounds must come to 80 rows, the most that fit.
    {
        server::PriceTable prices;
        std::map<size_t, size_t> read;
        size_t rows = 0, over = 0;
        for (size_t round = 0; round < 200; ++round) {
            const server::Layout l = server::pipeline_layout(1, 1, 1, layers(1), 500, flat(1, 23), [&](size_t n) { return prices.layout_ms({0, 0, n}); }, 256);
            rows = l.rows;
            const double ms = (150 + 3.6 * double(rows)) * (read[rows]++ ? 1 : 1.4);
            over += ms > 477;
            server::PassWork w;
            w.chunks = {{0, 0, rows}};
            prices.observe(w, ms);
        }
        require(rows == 80, "a slice whose first pass was slow was not tried again: the rounds read " + std::to_string(rows) + " rows where 80 fit");
        require(over <= 6, std::to_string(over) + " rounds of 200 passed the gap to learn the slices' prices");
        // A size that never fits is given up after its third pass.
        server::PriceTable steep;
        size_t wide = 0;
        for (size_t round = 0; round < 200; ++round) {
            const server::Layout l = server::pipeline_layout(1, 1, 1, layers(1), 500, flat(1, 23), [&](size_t n) { return steep.layout_ms({0, 0, n}); }, 256);
            wide += l.rows > 48;
            server::PassWork w;
            w.chunks = {{0, 0, l.rows}};
            steep.observe(w, l.rows > 48 ? 900 : 5 * double(l.rows));
        }
        require(wide && wide <= 9, "slices past the gap were read in " + std::to_string(wide) + " rounds of 200");
        // The quick rule reads the same prices: a cold first step past the cap keeps a short prompt off the replies' pass only until the step is read again.
        server::PriceTable cold;
        server::PassWork step;
        step.chunk(0, server::kPieceStep, 0);
        size_t learn = 0;
        double least = 0;
        const auto rides = [&](double ms) {
            cold.observe(step, ms);
            cold.slice_ms({0, 0, 85}, learn, least);
            return server::QuickPrice{0, learn, least}.rides(120);
        };
        require(!rides(600), "a short prompt rode the replies' pass where its first step costs more than the cap");
        require(rides(100), "a cold first step kept a short prompt off the replies' passes after a fast one, at " + std::to_string(least) + " ms");
    }
    // Sixteen replies over ten stages at 4.6 ms and 1.7 ms a row a stage, slices of 20 ms and 2.5 ms a step: at 100 ms the replies' passes alone pass the gap however packed, so the shortest lap, four passes of four beside seven smallest slices.
    // At 500 ms one pass of sixteen leaves 19.9 ms of wait a stage, 238.8 ms of chunk, and ten chunk passes of 592 rows at 112.5 ms score highest.
    const auto rising = [](size_t w) { return std::vector<double>(10, 4.6 + 1.7 * (double)(w - 1)); };
    const server::Layout tight = server::pipeline_layout(16, 11, 10, layers(10), 100, rising, slices(20, 2.5), 1024), wide = server::pipeline_layout(16, 11, 10, layers(10), 500, rising, slices(20, 2.5), 1024);
    require(!tight.met && tight.passes == 4 && tight.chunks == 7 && tight.rows == server::kPieceStep && wide.met && wide.passes == 1 && wide.chunks == 10 && wide.budget_ms == 112.5 && wide.rows == 592,
            "the layout scoring the most rows a millisecond for each millisecond of the step was not chosen");
    // Four replies over four stages and five slots at 10 ms a stage: one replies' pass beside four chunk passes within the 21.25 ms wait the gap leaves a stage, 255 ms, and 384 rows at 80 ms score highest.
    const server::Layout quad = server::pipeline_layout(4, 5, 4, layers(4), 125, flat(4, 10), slices(20, 2.5), 1024);
    require(quad.passes == 1 && quad.chunks == 4 && quad.met && quad.budget_ms == 80 && quad.rows == 384, "four stages and five slots were priced wrongly");
    // Where the replies' shortest lap over kReplyShare is longer than the objective's gap, it is the layout's gap (service_layout), whatever they cost.
    // Four replies of one column at 40 ms a stage lap in 160 ms however they pack, so a prompt reads within 320 ms; a pass that costs as much as its rows keeps them apart, and a gap that holds takes the objective's layout.
    require(server::replies_lap({40, 40, 40, 40}, 1) == 160 && server::replies_lap({40, 40, 40, 40}, 6) == 240 && server::replies_lap({}, 1) == 0, "the replies' lap was read wrongly");
    for (double ms : {40.0, 400.0, 4000.0}) {
        const server::Layout s = server::service_layout(4, 5, 4, layers(4), 125, flat(4, ms), slices(45, 9.6), 512, 2048, false);
        require(s.shared && s.passes && s.chunks == std::min<size_t>(4, 5 - s.passes) && s.rows > server::kPieceStep && s.met && s.gap_ms == 8 * ms, "replies of " + std::to_string(ms) + " ms a stage starved a prompt");
    }
    // A layout's lap is a prompt row's time with every chunk pass counted, so the score counts them once: four replies that cost 30% more a row go in two passes beside three chunks, not in one beside four (issue 2476).
    const auto by_row = [](size_t w) { return std::vector<double>(4, 22.0 * (1 + 0.3 * (double)(w - 1))); };
    const server::Layout once = server::service_layout(4, 5, 4, std::vector<size_t>(4, 32), 125, by_row, [](size_t n) { return 15 + (double)n; }, 512, 4096, false);
    require(once.passes == 2 && once.chunks == 3 && once.step_ms < 160 && once.row_ms < 2.4, "the layout's score counted its chunk passes twice: " + std::to_string(once.passes) + " replies' passes beside " + std::to_string(once.chunks) + " chunks");
    // Two replies of 30 ms a stage on two stages fit the objective's 125 ms one behind the other, but would keep the second stage, so a chunk goes beside one pass of both, its slice priced or not (issue 3014).
    for (double ms : {30.0, 31.0})
        for (double fixed : {0.0, 45.0}) {
            const server::Layout l = server::service_layout(2, 3, 2, layers(2), 125, flat(2, ms), [=](size_t n) { return fixed > 0 ? fixed + 9.6 * (double)n / 64 : 0.0; }, 512, 2048, false);
            require(l.passes == 1 && l.chunks == 2, "two replies' passes of " + std::to_string(ms) + " ms a stage kept the second of two stages from a chunk");
        }
    const auto wide_rows = [](size_t w) { return std::vector<double>(4, 40.0 * (double)w); };
    const server::Layout apart = server::service_layout(4, 5, 4, layers(4), 125, wide_rows, slices(45, 9.6), 512, 2048, false), objective = server::service_layout(4, 5, 4, layers(4), 330, flat(4, 40), slices(45, 9.6), 512, 2048, false);
    require(apart.shared && apart.passes > 1 && apart.gap_ms == 320, "replies that cost by the row were packed past their half");
    require(!objective.shared && objective.passes == 1 && objective.gap_ms == 330, "a gap that holds the replies did not take the objective's layout");
    // Beside a prompt read whole the replies have half of the stage it is in, so four of them go in one pass where a pass costs the same whatever its rows, and in two where it costs by the row, a third or fourth taking more of that stage.
    require(server::held_passes(4, 5, flat(4, 40)) == std::pair<size_t, double>(1, 160) && server::held_passes(4, 5, wide_rows) == std::pair<size_t, double>(2, 320) && server::held_passes(4, 2, wide_rows).first == 1 && server::held_passes(1, 5, wide_rows).first == 1,
            "the replies' passes beside a prompt read whole were not those of the shortest lap");
    // Measured beside a 512-token prompt on three cards with the experts in host memory: one pass of three replies laps in 21.1 ms, three of one in 19.8 to 23.4 as their price at the last stage moves.
    for (const double last : {3.3, 3.5, 3.6, 3.9}) {
        const auto priced = [last](size_t w) { return w == 1 ? std::vector<double>{3.0, 3.0, last} : w == 2 ? std::vector<double>{5.0, 5.0, 5.9} : std::vector<double>{6.6, 6.5, 8.0}; };
        require(server::held_passes(3, 4, priced).first == 1, "a price that moved by a tenth turned the replies' passes beside a prompt read whole");
    }
    // One reply at a lap of 100 ms, over the share's 62.5 and within the objective's 125: the share's layout stands where it brings a prompt's first token a second sooner, else the objective's.
    // On one slot at 0.6 ms a row the objective reads 32 rows a pass, 256 rows wait 0.6 s longer than under the share and 2048 rows 5 s; four stages at 45 ms more a slice show the same, and a slice of 200 ms holds no objective.
    for (size_t slots : {1, 5}) {
        const size_t S = slots < 2 ? 1 : 4;
        const auto at = [&](double fixed, size_t rows) { return server::service_layout(1, slots, S, std::vector<size_t>(S, 10), 125, flat(S, 100.0 / (double)S), slices(fixed, 9.6), 512, rows, false); };
        const server::Layout brief = at(slots < 2 ? 0 : 45, 256), long_one = at(slots < 2 ? 0 : 45, 2048), over = at(200, 16);
        require(!brief.shared && !brief.owes && brief.step_ms <= 125 && long_one.shared && long_one.rows > brief.rows && over.shared, "the reply share did not give way to the objective exactly where that costs a prompt less than a second");
        require(long_one.owes == (slots < 2 ? 1 : 0) && over.owes == (slots < 2 ? 1 : 0), "replies-only passes followed a chunk whose layout keeps the gap");
    }
    // A card and the processor, whose stage takes a chunk whole (0 layers): a slice that fits keeps the gap and owes nothing, and the smallest that does not is followed by its time over what a lap leaves of the gap.
    const auto beside_host = [&](double card, double processor, double chunk) {
        const auto d = [=](size_t) { return std::vector<double>{card, processor}; };
        return server::service_layout(1, 3, 2, {48, 0}, 125, d, slices(0, chunk), 512, 2048, false, {1, processor});
    };
    const server::Layout slow_host = beside_host(32, 316, 1966), quick_host = beside_host(20, 20, 400), fits = beside_host(100, 20, 40);
    require(!slow_host.met && slow_host.shared && slow_host.owes == 1 && slow_host.rows == server::kPieceStep && slow_host.step_ms > 1966, "a chunk that holds the processor's stage was priced as one the replies cut into");
    require(!quick_host.met && !quick_host.shared && std::abs(quick_host.owes - 40.0 / 85) < 1e-9, "replies within the objective were owed other than what keeps it");
    require(fits.met && !fits.owes && fits.step_ms <= fits.gap_ms, "a chunk within the gap on the processor's stage owed the replies time");
    // The share once chosen stays while the same requests reply and wait, and any that joins or leaves opens the choice again.
    const auto over_share = [](bool shared) {
        server::Layout l;
        l.shared = shared;
        return l;
    };
    server::ShareHold hold;
    hold.round({1, 2}, {3});
    hold.chose(over_share(false));
    require(!hold.held(), "the objective's layout held the share");
    hold.chose(over_share(true));
    hold.round({2, 1}, {3});
    hold.chose(over_share(false));
    require(hold.held(), "a round of the same requests let the share go");
    for (const auto& [replies, prompts] : std::vector<std::pair<std::vector<uint64_t>, std::vector<uint64_t>>>{{{1, 2}, {3, 4}}, {{1, 2, 3}, {4}}, {{1, 2, 3}, {}}, {{1, 3}, {}}}) {
        hold.chose(over_share(true));
        hold.round(replies, prompts);
        require(!hold.held(), "the share was held past the requests it was chosen for");
    }
    // Questions around the second at which the share is chosen, beside one reply of 100 ms on one slot and on four stages, at prices that move 5% to either side from round to round: the choice turns once at most.
    // The first word and the reply's rate, taken at the unmoved prices, stay between those of the objective's layout and of the share's kept throughout, where a choice made anew each round turns back and forth.
    enum class Keep { rule, anew, objective, share };
    for (size_t slots : {1, 5}) {
        const size_t S = slots < 2 ? 1 : 4;
        const auto priced = [&](double move, size_t rows, bool held) {
            return server::service_layout(1, slots, S, std::vector<size_t>(S, 10), 125, flat(S, 100.0 * move / (double)S), slices(slots < 2 ? 0 : 12 * move, 9.6 * move), slots < 2 ? 64 : 512, rows, held);
        };
        // Every stage reads one chunk at a time, however many are in flight.
        for (bool held : {false, true}) {
            const server::Layout l = priced(1, held ? 2048 : 0, held);
            require(l.shared == held && l.row_ms * (double)l.rows >= (slots < 2 ? 0 : 12) + 9.6 * (double)l.rows / (double)server::kPieceStep - 1e-6, "a prompt's rows were priced below the time one stage takes for them");
        }
        const auto question = [&](size_t rows, Keep keep) {
            server::ShareHold h;
            double ms = 0, tokens = 0, turns = 0;
            bool last = false;
            for (size_t read = 0, round = 0; read < rows; ++round) {
                h.round({1}, {2});
                bool shared = keep == Keep::share;
                if (keep == Keep::rule || keep == Keep::anew) {
                    const server::Layout l = priced(round % 2 ? 0.95 : 1.05, rows, keep == Keep::rule && h.held());
                    h.chose(l);
                    shared = l.shared;
                }
                turns += read && shared != last;
                last = shared;
                const server::Layout l = priced(1, shared ? rows : 0, shared);
                require(l.shared == shared, "a question without rows did not keep the objective's layout");
                const size_t n = std::min(l.chunks * l.rows, rows - read);
                read += n;
                ms += l.row_ms * (double)n;
                tokens += l.row_ms * (double)n / l.step_ms;
            }
            return std::array<double, 3>{ms, tokens / ms, turns};
        };
        double most_turns = 0;
        size_t judged = 0;
        for (size_t rows = 64; rows <= 4096; rows += 16) {
            const auto anew = question(rows, Keep::anew);
            if (anew[2] < 1) continue;
            const auto rule = question(rows, Keep::rule), slow = question(rows, Keep::objective), quick = question(rows, Keep::share);
            const std::string where = "a question of " + std::to_string(rows) + " rows over " + std::to_string(S) + " stages";
            ++judged;
            most_turns = std::max(most_turns, anew[2]);
            require(rule[2] <= 1, where + " turned its choice " + std::to_string(rule[2]) + " times");
            require(rule[0] >= quick[0] - 1e-6 && rule[0] <= slow[0] + 1e-6 && rule[1] >= quick[1] - 1e-9 && rule[1] <= slow[1] + 1e-9, where + " was read outside the two layouts' first words or replies' rates");
        }
        std::cout << "server-passes: " << judged << " questions near the second over " << S << " stages, " << most_turns << " turns where the choice is made anew\n";
        require(most_turns > 1, "no question lay where the prices turn a choice made anew each round");
    }
    // Sixteen replies at 2 + w ms a stage over four stages: one pass of 16 is past a 60 ms gap, and two passes of 8 take 80 ms of a reply's step, so no layout meets it.
    // The shortest lap is the two passes beside three chunk passes of the smallest slice, with no budget.
    const auto rows_ms = [](size_t S) { return [=](size_t w) { return std::vector<double>(S, 2.0 + (double)w); }; };
    const server::Layout split = server::pipeline_layout(16, 5, 4, layers(4), 60, rows_ms(4), slices(0, 5), 1024);
    require(!split.met && split.passes == 2 && split.chunks == 3 && split.budget_ms == 0 && split.rows == server::kPieceStep,
            "more than one replies' pass did not win where one is past the gap");
    // Eight replies at w ms a stage over two stages and three slots: one pass of eight beside two chunks of 80 rows scores more than two passes of four beside one chunk of 80, and than two chunks of 32.
    const auto piecewise = [](size_t rows) { return rows == 80 ? 18.0 : rows == 32 ? 10.0 : 0.0; };
    const server::Layout rate = server::pipeline_layout(8, 3, 2, layers(2), 40, [](size_t w) { return std::vector<double>(2, (double)w); }, piecewise, 80);
    require(rate.met && rate.passes == 1 && rate.chunks == 2 && rate.rows == 80 && rate.budget_ms == 18, "the layout with fewer rows a millisecond won");
    // One device, one slot: where the smallest priced slice is over the budget a chunk still rides the replies' pass with the smallest slice.
    const server::Layout least = server::pipeline_layout(1, 1, 1, layers(1), 125, flat(1, 100), slices(0, 40), 1024);
    require(least.met && least.passes == 1 && least.chunks == 1 && least.rows == server::kPieceStep && least.budget_ms == 25,
            "a chunk riding the replies' pass lost the smallest slice");
    // The layout prices a slice by its own cell or the class's cost line, never by a larger measured slice, so a slice cut below the only measured ubatch is tried and measured.
    server::PriceTable table;
    server::PassWork whole, part;
    whole.chunk(0, 512, 0);
    table.observe(whole, 270);
    require(table.layout_ms({0, 0, 112}).ms == 0 && table.layout_ms({0, 0, 512}).ms == 270, "a slice not yet measured took a larger slice's price");
    part.chunk(0, 64, 0);
    table.observe(part, 65);
    const double line = table.layout_ms({0, 0, 112}).ms;
    require(line > 65 && line < 270 && table.layout_ms({0, 0, 64}).ms == 65, "a slice between two measured ones was not priced by the cost line");
    {
        // A slice that rode the replies' pass prices rides alone: read as a pass of its own, 32 rows at 24 ms beside 16 at 158 would be called within a gap no slice fits.
        server::PriceTable mixed;
        server::PassWork replies_alone, slice_alone, ride;
        replies_alone.decode(2, 0);
        slice_alone.chunk(0, server::kPieceStep, 0);
        ride.decode(2, 0);
        ride.chunk(0, 2 * server::kPieceStep, 0);
        for (int i = 0; i < 3; ++i) mixed.observe(replies_alone, 59);
        for (int i = 0; i < 3; ++i) mixed.observe(slice_alone, 158);
        mixed.observe(ride, 59 + 24);
        const server::Layout past = server::pipeline_layout(2, 3, 2, layers(2), 125, flat(2, 59), [&](size_t n) { return mixed.layout_ms({0, 0, n}); }, 512);
        require(!past.met && past.rows == server::kPieceStep, "a ride's price called " + std::to_string(past.rows) + " rows of a pass alone within the gap");
        size_t next = 0;
        double floor = 0;
        require(mixed.slice_ms({0, 0, 32}, next, floor) == 24 && mixed.slice_ms({0, 0, 85}, next, floor) == 0 && next == 64 && floor == 24, "a short prompt's ride was priced by a pass alone");
        // Beside decode rows not above their price a ride says nothing, so the rides measured before keep theirs.
        require(!mixed.observe(ride, 59) && mixed.slice_ms({0, 0, 32}, next, floor) == 24, "a ride as cheap as the replies alone took a price");
    }
    {
        // On one pass in flight the chunk rides the replies' 260 ms pass at 2 ms a row, and read alone it pays that fixed cost itself, so by the slices alone not even 16 rows fit the 260 ms left of the gap where 128 do as rides.
        server::PriceTable one;
        server::PassWork replies_alone, slice_alone[2];
        replies_alone.decode(2, 0);
        slice_alone[0].chunk(0, 256, 0), slice_alone[1].chunk(0, 512, 0);
        for (int i = 0; i < 3; ++i) one.observe(replies_alone, 260);
        for (const server::PassWork& w : slice_alone) one.observe(w, 260 + 2.0 * (double)w.chunk_rows());
        size_t rows = 0;
        for (int round = 0; round < 200; ++round) {
            rows = server::pipeline_layout(2, 1, 1, layers(1), 520, flat(1, 260), [&](size_t n) { return one.layout_ms({0, 0, n}, true); }, 512).rows;
            server::PassWork ride;
            ride.decode(2, 0);
            ride.chunk(0, rows, 0);
            one.observe(ride, 260 + 2.0 * (double)rows);
        }
        require(rows == 128, "after 200 rounds on one pass in flight a prompt still rode " + std::to_string(rows) + " rows a pass where 128 fit");
    }
    {
        // Slices alone at 80 ms and 1 a row, each size read once, and one ride of 464 rows, which leaves the 80 ms to the replies' 28 ms pass: a ride of 512 rows is priced from both and never read past the 500 ms gap to learn its price.
        server::PriceTable one_ride;
        server::PassWork replies_alone, half, whole, ride;
        replies_alone.decode(1, 0);
        half.chunk(0, 256, 0);
        whole.chunk(0, 512, 0);
        ride.decode(1, 0);
        ride.chunk(0, 464, 0);
        for (int i = 0; i < 3; ++i) one_ride.observe(replies_alone, 28);
        one_ride.observe(half, 80 + 256);
        one_ride.observe(whole, 80 + 512);
        one_ride.observe(ride, 28 + 464);
        const auto ridden = [&](size_t n) { return one_ride.layout_ms({0, 0, n}, true); };
        const auto same_ms = [](double a, double b) { return std::abs(a - b) < 1e-6; };
        const size_t rows = server::pipeline_layout(1, 1, 1, layers(1), 500, flat(1, 28), ridden, 512).rows;
        require(rows == 464, "after one ride of 464 rows a gap of 500 ms took " + std::to_string(rows) + " rows, whose pass takes " + std::to_string(28 + rows) + " ms");
        size_t next = 0;
        double floor = 0;
        require(same_ms(ridden(512).ms, 512), "a ride larger than the one measured was priced at " + std::to_string(ridden(512).ms) + " ms");
        require(same_ms(ridden(128).ms, 128), "a ride smaller than the one measured was not priced by it");
        require(same_ms(one_ride.slice_ms({0, 0, 512}, next, floor), 512), "the quick rule did not price a ride larger than the one measured");
        require(same_ms(one_ride.layout_ms({0, 1, 512}, true).ms, 80 + 512) && !(one_ride.layout_ms({1, 0, 512}, true).ms > 0), "a ride priced the slices of another band or class");
    }
    {
        // Read alone, 512 rows measured faster than 464 by noise: no larger ride is priced below the 400 ms ride of 464, before a line rises through the slices alone and after.
        server::PriceTable noisy;
        server::PassWork replies_alone, small, half, whole, ride;
        replies_alone.decode(1, 0);
        small.chunk(0, 128, 0);
        half.chunk(0, 464, 0);
        whole.chunk(0, 512, 0);
        ride.decode(1, 0);
        ride.chunk(0, 464, 0);
        for (int i = 0; i < 3; ++i) noisy.observe(replies_alone, 28);
        noisy.observe(half, 500);
        noisy.observe(whole, 460);
        noisy.observe(ride, 28 + 400);
        size_t next = 0;
        double floor = 0;
        const double fell = noisy.slice_ms({0, 0, 512}, next, floor);
        require(fell == 0 && floor == 400, "a ride larger than one of 400 ms was priced at " + std::to_string(fell) + " ms by noise");
        noisy.observe(small, 200);
        require(noisy.slice_ms({0, 0, 512}, next, floor) > 400 && noisy.layout_ms({0, 0, 512}, true).ms > 400, "a ride larger than one of 400 ms was priced below it by a rising line");
    }
    // A reply's tokens a step count 1 until a window of steps is seen, then the window's mean, never below 1.
    server::StepTokens steps;
    for (size_t i = 0; i + 1 < server::StepTokens::kSteps; ++i) steps.add(4);
    require(steps.mean() == 1, "one lucky stretch short of the window widened the gap");
    steps.add(4);
    require(steps.mean() == 4, "a window of four-token steps was not read as four");
    for (size_t i = 0; i < server::StepTokens::kSteps; ++i) steps.add(i < 4 ? 1 : 3);
    require(steps.mean() == 2, "the window did not follow its last steps");
    // The line of prompts' passes needs one size twice another, and takes the least fixed cost a size leaves, so a first pass read cold does not raise it.
    server::PriceTable held;
    held.observe_prompts(512, 1812);
    held.observe_prompts(528, 1828);
    require(!held.prompts_line(), "two sizes 16 rows apart gave a line");
    held.observe_prompts(1536, 2836);
    const auto fitted = held.prompts_line();
    require(fitted && std::fabs(fitted->fixed_ms - 1300) < 1e-6 && std::fabs(fitted->row_ms - 1) < 1e-9, "three passes on one line gave another");
    held.observe_prompts(1024, 5000);
    require(held.prompts_line() && held.prompts_line()->fixed_ms < 1300, "a pass read cold raised the fixed cost");
    // What a stop gains over waiting is the difference of the sums of first tokens and, where the replies outlast the second pass, of the device time each reply loses to the prompts' passes.
    // Here F is 1000 ms and 1 ms a row on one stage, and half of both on a second.
    const std::vector<infer::StageLine> one{{1000, 1, 0}}, two{{1000, 1, 0}, {500, 0.5, 0}};
    // A pass of m prompts and `ahead` rows, at its first stage for `lost` ms, with k prompts of `behind` rows in all behind it; beside replies it had 1 / now of the device.
    const auto asked = [](size_t m, size_t ahead, size_t k, size_t behind, double lost, double now, double then, size_t running, size_t replying, const std::vector<infer::StageLine>& stages) {
        server::EnterAsk a;
        a.ahead = m, a.ahead_rows = a.rows = ahead, a.lost_ms = lost, a.now = now, a.then = then, a.running = running, a.replying = replying, a.ends = true;
        for (size_t i = 0; i < k; ++i) a.behind.push_back(behind / k + (k - i <= behind % k));
        a.left.assign(stages.size(), 1);
        if (!stages.empty()) a.left[0] = 1 - lost / now / (stages[0].fixed_ms + stages[0].row_ms * double(ahead));
        a.left_rows = double(ahead) * (stages.empty() ? 1 : a.left[0]);
        return a;
    };
    const auto gain = [](const server::EnterAsk& a, const std::vector<infer::StageLine>& stages, bool outlast) { return server::enter_cost(a, stages, false, 0, outlast) - server::enter_cost(a, stages, true, 0, outlast); };
    const auto sums = [](const server::EnterAsk& a, double second, bool outlast) {
        const auto pass = [&](double rows) { return 1000 + rows; };
        const double r1 = double(a.ahead_rows), r2 = 700, k = double(a.behind.size()), whole = 1 + second;
        const double first = a.now * whole * pass(r1) - a.lost_ms, start = a.now * pass(r1) - a.lost_ms;
        const double tokens = double(a.ahead) * first + k * (start + (outlast ? a.then : a.now) * whole * pass(r2)) - (double(a.ahead) + k) * a.now * whole * pass(r1 + r2);
        if (!outlast) return tokens;
        return tokens + double(a.running) * (whole * pass(r1) - a.lost_ms / a.now + whole * pass(r2) - whole * pass(r1 + r2)) + double(a.replying) * whole * pass(r2);
    };
    for (const double lost : {0.0, 50.0, 900.0, 1500.0})
        for (const size_t m : {1, 2, 5})
            for (const double then : {1.0, 1.25, 2.0, 4.0})
                for (const size_t running : {0, 1, 3})
                    for (const bool outlast : {true, false}) {
                        const auto a = [&](const std::vector<infer::StageLine>& stages) { return asked(m, m * 100, 3, 700, lost, running ? then : 1.0, then, running, then > 1 ? m : 0, stages); };
                        require(std::fabs(gain(a(one), one, outlast) - sums(a(one), 0, outlast)) < 1e-6 && std::fabs(gain(a(two), two, outlast) - sums(a(two), 0.5, outlast)) < 1e-6, "a stop's gain is not the difference of the sums");
                    }
    // F 850 ms and 0.63 ms a row (docs/SERVER.md, The service rule): a pass ends where its gain with replies that outlast the second pass and its gain with replies that end at once are positive in sum.
    const std::vector<infer::StageLine> card{{850, 0.63, 0}};
    struct Stop {
        const char* name;
        server::EnterAsk ask;
        double outlast, at_once;
        bool stops;
    };
    for (const Stop& c : {Stop{"one prompt behind seven that will reply, early", asked(7, 5250, 1, 750, 300, 1, 2, 0, 7, card), 5722.5, -4857.5, true},
                          Stop{"one prompt behind seven that will reply, late", asked(7, 5250, 1, 750, 400, 1, 2, 0, 7, card), 4922.5, -5657.5, false},
                          Stop{"a fourth prompt behind the third, beside two replies", asked(1, 630, 1, 630, 600, 2, 2, 2, 1, card), 2053.1, -293.8, true},
                          Stop{"the same once its prompt has lost a pass's fixed cost", asked(1, 630, 1, 630, 850, 2, 2, 2, 1, card), 1303.1, -793.8, false},
                          Stop{"prompts that no reply follows", asked(2, 1000, 1, 500, 200, 1, 1, 0, 0, card), -380, -380, false},
                          Stop{"three prompts behind one", asked(1, 630, 3, 1890, 100, 1, 2, 0, 1, card), 9122.1, 959.3, true}}) {
        const double outlast = gain(c.ask, card, true), at_once = gain(c.ask, card, false);
        require(std::fabs(outlast - c.outlast) < 0.1 && std::fabs(at_once - c.at_once) < 0.1, std::string(c.name) + ": a stop gains " + std::to_string(outlast) + " and " + std::to_string(at_once) + " ms");
        const server::Enter e = server::enter(c.ask, card);
        require(e.stop == c.stops && !e.joins, std::string(c.name) + (c.stops ? ": the pass goes on" : ": the pass is stopped"));
    }
    require(!server::enter(asked(1, 630, 3, 1890, 0, 1, 2, 0, 1, {}), {}).stop && !server::enter(asked(0, 630, 3, 1890, 0, 1, 1, 0, 0, card), card).stop, "a pass without a price, or in which no prompt ends, is stopped");
    {
        server::EnterAsk full = asked(1, 630, 3, 1890, 100, 1, 2, 0, 1, card);
        full.ends = false;
        require(!server::enter(full, card).stop, "a pass is stopped for more rows than the next one holds");
    }
    // A prompt after every layer of 40 ms, each stop's loss carried on, costs the first at most a pass's fixed cost and that layer, however many replies run.
    for (const size_t running : {0, 1, 8}) {
        double lost = 0;
        for (size_t i = 0; i < 1000 && server::enter(asked(1, 630, 3, 1890, lost, running ? 2.0 : 1.0, 4, running, 1, card), card).stop; ++i) lost += 40;
        require(lost >= 850 && lost < 850 + 40, "prompts without end held one back for " + std::to_string(lost) + " ms beside " + std::to_string(running) + " replies");
    }
    // One choice for the prompts behind a held pass: it stops, they join it or they wait, whichever costs all of them and the pass's prompts least.
    // F is 800 ms and 0.7 ms a row, a joined pass takes 512 rows of 8 of 256 experts at half of the device, and every prompt of the pass will reply.
    {
        const std::vector<infer::StageLine> priced{{800, 0.7, 0}}, none;
        const auto ask = [&](size_t m, size_t ahead, std::vector<size_t> behind, double lost, const std::vector<infer::StageLine>& stages) {
            const size_t k = behind.size();
            server::EnterAsk a = asked(m, ahead, k, k, lost, 1, 2, 0, m, stages);
            a.behind = std::move(behind), a.room = 512, a.ends = ahead + 630 <= 8192;
            a.picked = [](size_t n) { return 1 - std::pow(1 - 8.0 / 256, double(n)); };
            return a;
        };
        const auto is = [&](const server::EnterAsk& a, const std::vector<infer::StageLine>& stages, bool stop, size_t joins, const std::string& what) {
            const server::Enter e = server::enter(a, stages);
            require(e.stop == stop && e.joins == joins, what + ": the pass " + (e.stop ? "stops" : "goes on") + " and " + std::to_string(e.joins) + " join it, at " + std::to_string(e.wait_cost) + " to wait, " + std::to_string(e.join_cost) + " to join and " + std::to_string(e.stop_cost) + " to stop");
        };
        is(ask(7, 4410, {630}, 50, priced), priced, true, 0, "one behind seven, early");
        is(ask(7, 4410, {630}, 900, priced), priced, false, 0, "one behind seven that have lost a pass's fixed cost");
        is(ask(1, 16000, {100}, 1000, priced), priced, false, 1, "a short prompt behind a long one");
        is(ask(7, 4410, {630}, 50, none), none, false, 0, "one behind seven, no pass priced");
        is(ask(1, 16000, {100}, 1000, none), none, false, 1, "a short prompt behind a long one, no pass priced");
        // A prompt whose slice the pass reads waits for a joined pass as one that ends in it does, so a short one behind joins while much of the slice is left and waits near its end.
        for (const auto& [left, joins] : {std::pair<double, size_t>{0.5, 1}, {0.25, 0}}) {
            server::EnterAsk a = ask(0, 8000, {100}, 1000, priced);
            a.more = 1, a.then = 1, a.left[0] = left, a.left_rows = 8000 * left;
            is(a, priced, false, joins, "a short prompt behind a slice of a long one with " + std::to_string(left) + " of it left");
        }
        // Prompts that join share their passes, and one too long to join waits while the short ones before it join.
        is(ask(1, 16000, {100, 100, 2000}, 1000, priced), priced, false, 2, "two short prompts and a long one behind a long one");
        // As the pass goes on, waiting never turns into joining it or stopping it.
        for (const auto& stages : {priced, none})
            for (const auto& [m, ahead, late] : {std::tuple<size_t, size_t, size_t>{7, 4410, 630}, {3, 288, 96}, {3, 1890, 16}, {1, 16000, 100}, {1, 630, 630}}) {
                bool waits = false;
                for (double lost = 0; lost < 800 + 0.7 * double(ahead); lost += 10) {
                    server::EnterAsk a = ask(m, ahead, {late}, lost, priced);
                    if (stages.empty()) a.left.clear();
                    const server::Enter e = server::enter(a, stages);
                    require(!(waits && (e.stop || e.joins)) && !(e.stop && lost >= 800), "behind " + std::to_string(m) + " prompts of " + std::to_string(ahead) + " rows the choice came back to " + (e.stop ? "stop" : "join") + " after " + std::to_string(lost) + " ms");
                    waits = !e.stop && !e.joins;
                }
                require(waits, "a prompt joined or stopped a pass about to end");
            }
    }
    // A lone prompt on two stages reads about a quarter of what it lacks a slice, at least 128 rows and at most the ubatch, and a ubatch on one stage.
    // A slice's price for the quick rule: a line through the two largest measured below, its step twice the largest below while one is measured, none before.
    server::PriceTable q;
    size_t learn = 0;
    double at_least = 0;
    require(q.slice_ms(chunk(3, 85, 0).chunks[0], learn, at_least) == 0 && learn == server::kPieceStep && at_least == 0, "an unmeasured slice was priced");
    q.observe(chunk(3, 16, 0), 40);
    require(q.slice_ms(chunk(3, 85, 0).chunks[0], learn, at_least) == 0 && learn == 32 && at_least == 40, "a slice above one measure was priced, its step was not twice that measure, or its least price not that measure's");
    q.observe(chunk(3, 32, 0), 44);
    require(std::fabs(q.slice_ms(chunk(3, 96, 0).chunks[0], learn, at_least) - (44 + 0.25 * 64)) < 1e-9 && q.slice_ms(chunk(3, 20, 0).chunks[0], learn, at_least) == 44,
            "a slice was not priced by the line through the two largest measures below, or by the nearest above");
    // A prompt is quick while its remaining cost and the replies' pass fit within the step gap's cap, and never before it is priced.
    // A prompt joins a held pass whose rows to go are more than twice those of the passes it would take, each counted full where it picks every expert; here nobody waits for the pass, so nothing else is weighed.
    const auto all = [](size_t) { return 1.0; };
    const auto some = [](size_t n) { return 1 - std::pow(1 - 8.0 / 256, double(n)); };
    const auto joins = [](size_t rows, size_t room, double left, double share, const std::function<double(size_t)>& picked) {
        server::EnterAsk a;
        a.rows = size_t(left), a.left_rows = left, a.behind = {rows}, a.room = room, a.share = share, a.picked = picked;
        return server::enter(a, {}).joins == 1;
    };
    require(!joins(1, 512, 1024, server::kReplyShare, all) && joins(1, 512, 1025, server::kReplyShare, all) && !joins(513, 512, 2048, server::kReplyShare, all) && joins(1024, 512, 2049, server::kReplyShare, all) && !joins(1025, 512, 1 << 20, server::kReplyShare, all) && !joins(1, 0, 4096, server::kReplyShare, all), "a prompt joined a held pass that ends sooner than its own, or waited for a longer one");
    // At 8 of 256 experts a token 20 rows pick 47% of a layer's, so a question joins behind 1000 rows and no longer behind 480, while 648 rows wait for 594.
    require(joins(20, 512, 1000, server::kReplyShare, some) && !joins(20, 512, 480, server::kReplyShare, some) && !joins(648, 512, 594, server::kReplyShare, some) && joins(20, 512, 41, server::kReplyShare, [](size_t) { return 0.0; }), "a short question was priced as a full pass, or as its rows alone");
    require(!joins(20, 512, 1000, 0.2, some), "a question joined a held pass that gives it less of the device than it needs to end first");
    // Replies of 25 ms a step beside work that waits take one every 125 ms at a fifth of the device, never over their share.
    require(std::abs(server::gap_share(125, 25, 25) - 0.2) < 1e-12 && server::gap_share(40, 25, 25) == server::kReplyShare && server::gap_share(125, 0, 0) == server::kReplyShare && server::gap_share(20, 25, 25) == server::kReplyShare, "the share that keeps the objective's gap");
    require(server::quick_prompt(380, 120) && !server::quick_prompt(381, 120) && !server::quick_prompt(0, 40), "a quick prompt was read wrongly");
    // One without a price rides to learn it, unless a measured slice shorter than its rows already takes them past the cap.
    require(server::QuickPrice{0, 16}.rides(120) && server::QuickPrice{0, 32, 380}.rides(120) && !server::QuickPrice{0, 32, 381}.rides(120) && !server::QuickPrice{381, 85, 40}.rides(120), "a prompt rode the replies' pass past the cap, or was kept from learning its price");
    // With rows in flight it is held from the chunks' turns before any price and after its first, while the step after that fits, and neither past the cap nor where a turn's slice finishes it.
    require(server::QuickPrice{0, 16}.lands(69, 16, 120) && server::QuickPrice{0, 32, 40, 80}.lands(69, 16, 120) && !server::QuickPrice{0, 32, 40, 381}.lands(69, 16, 120) &&
                server::QuickPrice{44, 17, 44, 44}.lands(17, 16, 120) && !server::QuickPrice{44, 16, 44, 44}.lands(16, 16, 120) && !server::QuickPrice{0, 16}.lands(16, 16, 120),
            "a prompt with rows in flight was held back wrongly");
    // An image's encode takes the pieces the chunk budget holds at a piece's measured time beside a replies' pass, one at least, and one before either is known.
    const double unpriced = std::numeric_limits<double>::infinity();
    require(server::encode_pieces(45, 15) == 3 && server::encode_pieces(45, 16) == 2 && server::encode_pieces(45, 55) == 1 && server::encode_pieces(0, 10) == 1 &&
                server::encode_pieces(unpriced, 10) == 1 && server::encode_pieces(45, 0) == 1,
            "an encode's pieces beside replies were not the chunk budget's");
    // Without prices a lone prompt on a split is cut into about 2S slices, at least kSliceFloor rows and at most the cap; one stage takes the cap.
    const auto one_line = [](size_t) { return std::vector<infer::StageLine>{infer::StageLine{36, 0.3}}; };
    require(infer::prompt_slice(0, 768, 2, unpriced_lines, 256) == 192 && infer::prompt_slice(0, 300, 2, unpriced_lines, 256) == 128 && infer::prompt_slice(0, 4000, 2, unpriced_lines, 256) == 256 &&
                infer::prompt_slice(0, 768, 1, unpriced_lines, 256) == 256 && infer::prompt_slice(0, 100, 2, unpriced_lines, 64) == 64 && infer::prompt_slice(0, 100, 1, unpriced_lines, 256) == 100 &&
                infer::prompt_slice(0, 0, 2, unpriced_lines, 256) == 0 && infer::prompt_slice(0, 768, 2, one_line, 256) == 192,
            "a lone prompt's slice without prices was not the 2S cut");
    // Without prices every slice is chosen again on what remains, the scheduler's lone_slice before this owner, over whole prompts.
    for (size_t S = 2; S <= 5; ++S)
        for (size_t cap : {64, 256, 1024})
            for (size_t rows : {1, 127, 128, 300, 2048, 5000, 16384})
                for (size_t left = rows; left;) {
                    const size_t old = std::min({left, cap, std::max(std::min<size_t>(128, cap), (left + 2 * S - 1) / (2 * S))});
                    require(infer::prompt_slice(rows - left, left, S, unpriced_lines, cap) == old, "an unpriced lone prompt's slices were not lone_slice's");
                    left -= old;
                }
    // Where a pass reads streamed experts every slice reads its picked experts again, so the cut without prices takes the fewest slices of at most the cap, cut equal, in the scheduler as in prompt_slice.
    for (size_t S = 2; S <= 5; ++S)
        for (size_t cap : {64, 256, 2048})
            for (size_t rows : {1, 127, 300, 2048, 5000, 17002})
                for (size_t left = rows; left;) {
                    const size_t n = (left + cap - 1) / cap, equal = (left + n - 1) / n;
                    require(infer::prompt_slice(rows - left, left, S, unpriced_lines, cap, {}, std::numeric_limits<double>::infinity(), true) == equal &&
                                server::next_slice(rows - left, left, S, unpriced_lines, cap, {}, true, false, false, server::kMaxStepGapMs, true) == equal &&
                                server::next_slice(rows - left, left, S, unpriced_lines, cap, {}, true, true, false, server::kMaxStepGapMs, true) == equal,
                            "a prompt reading streamed experts was not cut into the fewest equal slices without prices");
                    left -= equal;
                }
    {
        uint64_t seed = 7;
        const auto next = [&] { return (seed = seed * 6364136223846793005ull + 1442695040888963407ull) >> 33; };
        const auto random_line = [&] { return infer::StageLine{1.0 + double(next() % 6000) / 100.0, 0.01 + double(next() % 1000) / 1000.0}; };
        // The latest finish over every path of the grid from a stage's backlog at the first slice to the last stage at the last slice, each cell a stage's time on a slice.
        const auto paths = [](const std::vector<std::vector<double>>& t, const std::vector<double>& backlog) {
            const size_t S = backlog.size(), n = t.size();
            double most = 0;
            const std::function<void(size_t, size_t, double)> walk = [&](size_t s, size_t i, double sum) {
                sum += t[i][s];
                if (s + 1 == S && i + 1 == n) most = std::max(most, sum);
                if (s + 1 < S) walk(s + 1, i, sum);
                if (i + 1 < n) walk(s, i + 1, sum);
            };
            for (size_t s = 0; s < S; ++s) walk(s, 0, backlog[s]);
            return most;
        };
        // The stage recurrence equals the path enumeration, for slices of their own sizes and lines after any backlog.
        for (int k = 0; k < 300; ++k) {
            const size_t S = 2 + next() % 3, n = 1 + next() % 6;
            std::vector<double> backlog(S), finish;
            for (auto& b : backlog) b = double(next() % 5000) / 10.0;
            finish = backlog;
            std::vector<std::vector<double>> t(n, std::vector<double>(S));
            for (size_t i = 0; i < n; ++i) {
                std::vector<infer::StageLine> lines(S);
                for (auto& l : lines) l = random_line();
                const size_t rows = 1 + next() % 1024;
                for (size_t s = 0; s < S; ++s) t[i][s] = lines[s].at(rows);
                infer::pipeline_add(finish, lines, rows);
            }
            require(std::fabs(finish.back() - paths(t, backlog)) < 1e-9 * (1 + finish.back()), "the stage recurrence was not the pipeline's latest path");
        }
        // The cuts prompt_slice tries: a first slice of `r` rows, each after it `q` times the one before, at most `cap` and the last the remainder.
        const auto family = [](size_t rows, size_t cap, size_t r, double q) {
            std::vector<size_t> k;
            double size = (double)r;
            for (size_t at = 0; at < rows; size *= q) at += k.emplace_back(std::min({rows - at, cap, std::max<size_t>(1, (size_t)size)}));
            return k;
        };
        // The slice chosen is the first of a cut of the family that finishes, by the path enumeration, no later than every equal cut within the cap.
        for (int k = 0; k < 300; ++k) {
            const size_t S = 2 + next() % 3, rows = 1 + next() % 24, cap = 1 + next() % 32;
            std::vector<infer::StageLine> lines(S);
            for (auto& l : lines) l = random_line();
            std::vector<double> backlog(S);
            for (auto& b : backlog) b = next() % 2 ? double(next() % 3000) / 10.0 : 0.0;
            const auto cut_time = [&](size_t r, double q) {
                std::vector<std::vector<double>> t;
                for (const size_t n : family(rows, cap, r, q)) {
                    t.emplace_back(S);
                    for (size_t s = 0; s < S; ++s) t.back()[s] = lines[s].at(n);
                }
                return paths(t, backlog);
            };
            const auto time = [&](size_t r) {
                double most = std::numeric_limits<double>::infinity();
                for (const double q : infer::kSliceRatios) most = std::min(most, cut_time(r, q));
                return most;
            };
            const size_t r = infer::prompt_slice(0, rows, S, [&](size_t) { return lines; }, cap, backlog);
            double best = std::numeric_limits<double>::infinity();
            for (size_t n = (rows + cap - 1) / cap; n <= rows; ++n) best = std::min(best, cut_time((rows + n - 1) / n, 1.0));
            require(r >= 1 && r <= cap && r <= rows && time(r) <= best * (1 + 1e-12), "a priced lone prompt's slice did not lead a cut as fast as the fastest equal cut within the cap");
        }
        // An increment cap: none is the choice without it, and with one every slice leaves the last stage at most that much after the backlog does and leads a cut as fast as the fastest such equal cut, or none can and it is the floor slice.
        for (int k = 0; k < 300; ++k) {
            const size_t S = 2 + next() % 3, rows = 1 + next() % 3000, cap = 64 + next() % 1024;
            std::vector<infer::StageLine> lines(S);
            for (auto& l : lines) l = random_line();
            std::vector<double> backlog(S);
            for (auto& b : backlog) b = next() % 2 ? double(next() % 3000) / 10.0 : 0.0;
            const auto at = [&](size_t) { return lines; };
            const size_t free = infer::prompt_slice(0, rows, S, at, cap, backlog);
            require(infer::prompt_slice(0, rows, S, at, cap, backlog, std::numeric_limits<double>::infinity()) == free, "an infinite increment cap changed the slice");
            const double drain_cap = 20.0 + double(next() % 8000) / 10.0;
            const auto drain = [&](size_t r) {
                std::vector<double> f = backlog;
                infer::pipeline_add(f, lines, r);
                return f.back() - backlog.back();
            };
            const auto total = [&](size_t r, const auto& ratios) {
                double most = std::numeric_limits<double>::infinity();
                for (const double q : ratios) {
                    std::vector<double> f = backlog;
                    for (const size_t n : family(rows, cap, r, q)) infer::pipeline_add(f, lines, n);
                    most = std::min(most, f.back());
                }
                return most;
            };
            const double equal_only[] = {1.0};
            const size_t floor = std::min<size_t>({rows, cap, infer::kSliceFloor});
            double best = std::numeric_limits<double>::infinity();
            for (size_t n = (rows + cap - 1) / cap; n <= rows; ++n) {
                const size_t r = (rows + n - 1) / n;
                if (r >= floor && drain(r) <= drain_cap) best = std::min(best, total(r, equal_only));
            }
            const size_t r = infer::prompt_slice(0, rows, S, at, cap, backlog, drain_cap);
            if (best < std::numeric_limits<double>::infinity())
                require(r >= floor && r <= cap && drain(r) <= drain_cap && total(r, infer::kSliceRatios) <= best * (1 + 1e-12), "a capped slice did not lead a cut as fast as the fastest equal cut within the increment cap");
            else
                require(r == floor, "a capped slice that no cut keeps within the increment was not the floor slice");
            require(infer::prompt_slice(0, rows, S, unpriced_lines, cap, backlog, drain_cap) == infer::prompt_slice(0, rows, S, unpriced_lines, cap), "an increment cap changed the cut without prices");
        }
        // The scheduler's slice after the passes in flight (server::next_slice), against the backlog built here.
        const double gap = server::kMaxStepGapMs, unbounded = std::numeric_limits<double>::infinity();
        for (int k = 0; k < 300; ++k) {
            const size_t S = 2 + next() % 3, rows = 1 + next() % 6000, ubatch = 64 + next() % 1024, at = next() % 40000;
            std::vector<infer::StageLine> lines(S);
            for (auto& l : lines) l = random_line();
            const auto at_band = [&](size_t) { return lines; };
            // A lone prompt's own slices in flight run through its lines, its choice the one it took with the backlog of those slices alone.
            std::vector<server::InFlight> own;
            std::vector<double> mine(S, 0.0);
            for (size_t i = 0, n = next() % 4; i < n; ++i) {
                own.push_back({next() % S, true, at, 1 + next() % 1024, {}});
                infer::pipeline_add(mine, lines, own.back().rows, own.back().ran);
            }
            require(server::next_slice(at, rows, S, at_band, ubatch, own, true, server::slice_capped(true, SIZE_MAX, rows, ubatch), false) == infer::prompt_slice(at, rows, S, at_band, ubatch, mine, gap),
                    "a lone prompt's slice was not its choice after its own slices");
            // Another request's passes at their formation prices: the cut after the whole backlog, its next slice adding at most the cap at the last stage.
            std::vector<server::InFlight> mixed = own;
            std::vector<double> all = mine;
            for (size_t i = 0, n = 1 + next() % 4; i < n; ++i) {
                server::InFlight f{next() % S, false, 0, 0, std::vector<double>(S)};
                for (auto& ms : f.predicted) ms = 1.0 + double(next() % 6000) / 10.0;
                infer::pipeline_run(all, f.predicted, f.ran);
                mixed.push_back(f);
            }
            const size_t r = server::next_slice(at, rows, S, at_band, ubatch, mixed, false, true, false);
            require(r == infer::prompt_slice(at, rows, S, at_band, ubatch, all, gap), "a prompt's slice beside other passes was not the cut after the whole backlog");
            std::vector<double> after = all;
            infer::pipeline_add(after, lines, r);
            require(r == std::min<size_t>({rows, ubatch, infer::kSliceFloor}) || after.back() - all.back() <= gap, "a prompt's slice beside other passes added more than the cap");
            // A pass with a stage left unpriced leaves the cut uncapped.
            mixed.push_back({0, false, 0, 0, std::vector<double>(S, 0.0)});
            require(server::next_slice(at, rows, S, at_band, ubatch, mixed, false, true, false) == infer::prompt_slice(at, rows, S, at_band, ubatch, all, unbounded),
                    "a pass unpriced at a stage left a cap on the slice");
            // One stage takes what it lacks up to a ubatch, as does a prompt that is not lone without a line for every stage.
            for (const bool capped : {false, true})
                require(server::next_slice(at, rows, 1, at_band, ubatch, mixed, false, capped, false) == std::min(rows, ubatch) &&
                            server::next_slice(at, rows, S, unpriced_lines, ubatch, mixed, false, capped, false) == std::min(rows, ubatch) &&
                            server::next_slice(at, rows, S, unpriced_lines, ubatch, mixed, true, capped, false) == infer::prompt_slice(at, rows, S, unpriced_lines, ubatch),
                        "one stage or a prompt without prices took another slice");
            // Nobody waiting behind the slice leaves it uncapped, priced passes in flight or not: the prompt's own cut without other ready prompts, a ubatch beside them, and a capped slice the same either way.
            mixed.pop_back();
            require(server::next_slice(at, rows, S, at_band, ubatch, mixed, false, false, false) == infer::prompt_slice(at, rows, S, at_band, ubatch, all, unbounded),
                    "an uncapped prompt's slice beside other passes was not the cut after the whole backlog without a cap");
            require(server::next_slice(at, rows, S, at_band, ubatch, mixed, false, false, true) == std::min(rows, ubatch) &&
                        server::next_slice(at, rows, S, at_band, ubatch, mixed, false, true, true) == server::next_slice(at, rows, S, at_band, ubatch, mixed, false, true, false),
                    "other ready prompts did not give an uncapped slice a ubatch, or changed a capped one");
        }
        // A backlog already past the cap still takes the cut whose slice adds at most the cap, not the floor: four even stages of 20 ms and 0.1 ms a row behind 2 s of passes take 1024 rows.
        {
            const std::vector<infer::StageLine> even4(4, infer::StageLine{20, 0.1});
            const auto even4_at = [&](size_t) { return even4; };
            const std::vector<server::InFlight> busy{{0, false, 0, 0, {500, 500, 500, 500}}};
            const size_t r = server::next_slice(0, 4096, 4, even4_at, 1024, busy, false, true, false);
            require(r > infer::kSliceFloor && r == infer::prompt_slice(0, 4096, 4, even4_at, 1024, {500, 1000, 1500, 2000}), "a backlog past the cap gave the floor slice, not the increment-capped cut");
        }
        // Whom the cap serves (server::slice_capped): an arrival admitted at once, or an unread admitted prompt with fewer rows than min(left, ubatch); a reply is the layout's (service_layout).
        require(server::slice_capped(true, SIZE_MAX, 4096, 1024) && !server::slice_capped(false, SIZE_MAX, 4096, 1024) && server::slice_capped(false, 1023, 4096, 1024) &&
                    !server::slice_capped(false, 1024, 4096, 1024) && !server::slice_capped(false, 4096, 4096, 1024) && server::slice_capped(false, 299, 300, 1024) &&
                    !server::slice_capped(false, 300, 300, 1024) && server::slice_capped(true, 4096, 4096, 1024),
                "the cap did not follow who waits behind a slice");
        {
            // Four even stages of 20 ms and 0.5 ms a row behind two other prompts' slices in flight, where a ubatch adds more than the cap at the last stage.
            const std::vector<infer::StageLine> even4(4, infer::StageLine{20, 0.5});
            const auto even4_at = [&](size_t) { return even4; };
            const std::vector<server::InFlight> busy{{0, false, 0, 0, {150, 150, 150, 150}}, {1, false, 0, 0, {150, 150, 150, 150}}};
            std::vector<double> backlog(4, 0.0);
            for (const auto& f : busy) infer::pipeline_run(backlog, f.predicted, f.ran);
            // A lone prompt with a sequence free stays capped, the cut it took before the rule.
            const size_t lone = server::next_slice(0, 4096, 4, even4_at, 1024, {}, true, server::slice_capped(true, SIZE_MAX, 4096, 1024), false);
            require(lone == infer::prompt_slice(0, 4096, 4, even4_at, 1024, std::vector<double>(4, 0.0), server::kMaxStepGapMs), "a lone prompt's slice was not the capped cut");
            // Every sequence held by prompts, the rest queued and no reply: the ubatch cut beside the other prompts' rows, and the prompt's own cut once they are read.
            const size_t full = server::next_slice(0, 4096, 4, even4_at, 1024, busy, false, server::slice_capped(false, SIZE_MAX, 4096, 1024), true);
            require(full == 1024, "prompts with nobody waiting behind them took " + std::to_string(full) + " rows, not the ubatch");
            require(server::next_slice(0, 4096, 4, even4_at, 1024, busy, false, false, false) == infer::prompt_slice(0, 4096, 4, even4_at, 1024, backlog), "a prompt without other ready prompts did not take its own cut");
            // A newly admitted prompt of fewer rows than the ubatch caps the same backlog until its first slice; one of a ubatch or more, as every newcomer of a queued 4k load, leaves the ubatch, and once it has read a slice it no longer caps.
            const size_t capped = infer::prompt_slice(0, 4096, 4, even4_at, 1024, backlog, server::kMaxStepGapMs);
            require(capped < 1024 && server::next_slice(0, 4096, 4, even4_at, 1024, busy, false, server::slice_capped(false, 600, 4096, 1024), true) == capped,
                    "a short unread newcomer left the slice uncapped beside other ready prompts");
            require(server::next_slice(0, 4096, 4, even4_at, 1024, busy, false, server::slice_capped(false, 4096, 4096, 1024), true) == 1024 &&
                        server::next_slice(0, 4096, 4, even4_at, 1024, busy, false, server::slice_capped(false, 1024, 4096, 1024), true) == 1024,
                    "a newcomer of a ubatch or more capped the slice");
            require(server::next_slice(0, 4096, 4, even4_at, 1024, busy, false, server::slice_capped(false, SIZE_MAX, 4096, 1024), true) == 1024, "a newcomer that has read its first slice still capped the slice");
            // One stage reads a ubatch either way.
            require(server::next_slice(0, 4096, 1, even4_at, 1024, busy, false, false, false) == 1024 && server::next_slice(0, 4096, 1, even4_at, 1024, busy, false, true, false) == 1024 &&
                        server::next_slice(0, 4096, 1, even4_at, 1024, busy, false, false, true) == 1024 && server::next_slice(0, 4096, 1, even4_at, 1024, busy, false, true, true) == 1024,
                    "one stage's slice followed the cap");
        }
        // A whole prompt's slices as Model::prefill cuts it at known lines (SlicePeriods::cut), the family of prompt_cut's one cut, and its finish.
        const auto plan = [](size_t rows, size_t S, const std::vector<infer::StageLine>& lines, size_t cap, double& end) {
            std::vector<size_t> slices;
            std::vector<double> finish(S, 0.0);
            const infer::SliceCut cut = infer::prompt_cut(0, rows, S, [&](size_t) { return lines; }, cap, finish);
            double size = (double)cut.first;
            for (size_t at = 0; at < rows; at += slices.back()) {
                slices.push_back(slices.empty() ? cut.first : cut.next(size, rows - at, cap));
                infer::pipeline_add(finish, lines, slices.back());
            }
            end = finish.back();
            return slices;
        };
        // A whole prompt's cut finishes no later than its fastest equal cut, at even and uneven lines.
        for (int k = 0; k < 300; ++k) {
            const size_t S = 2 + next() % 4, rows = 256 + next() % 20000, cap = 128 + next() % 1920;
            std::vector<infer::StageLine> lines(S, random_line());
            if (k % 2)
                for (auto& l : lines) l = random_line();
            double end = 0, equal = std::numeric_limits<double>::infinity();
            plan(rows, S, lines, cap, end);
            for (size_t n = (rows + cap - 1) / cap; n <= rows && n <= 256; ++n) {
                std::vector<double> f(S, 0.0);
                const size_t r = (rows + n - 1) / n;
                for (size_t at = 0; at < rows; at += r) infer::pipeline_add(f, lines, std::min(r, rows - at));
                equal = std::min(equal, f.back());
            }
            require(end <= equal * (1 + 1e-12), "a whole prompt's cut finished after its fastest equal cut");
        }
        // A first stage slower than the others with a small fixed cost shrinks the slices toward the end, which shortens the drain: none larger than the first and the last smaller.
        const std::vector<infer::StageLine> uneven{{2, 0.5}, {2, 0.25}, {2, 0.25}, {2, 0.25}};
        double tail_end = 0;
        const std::vector<size_t> tail = plan(16384, 4, uneven, 1024, tail_end);
        require(tail.size() > 2 && *std::max_element(tail.begin(), tail.end()) == tail.front() && tail.back() < tail.front(), "uneven lines with a small fixed cost took no shrinking tail");
        // A slower last stage grows the slices toward it out of a smaller first one, so the fill is short and the last stage's fixed costs are paid fewer times than an equal cut would.
        const std::vector<infer::StageLine> even(4, infer::StageLine{36, 0.323}), heavy{{36, 0.323}, {36, 0.323}, {36, 0.323}, {72, 0.323}};
        const auto even_at = [&](size_t) { return even; };
        const auto heavy_at = [&](size_t) { return heavy; };
        const infer::SliceCut grown = infer::prompt_cut(0, 2048, 4, heavy_at, 1024);
        require(infer::prompt_slice(0, 2048, 4, even_at, 1024) == 293 && grown.first == 266 && grown.ratio > 1 && infer::prompt_slice(0, 2048, 4, even_at, 200) <= 200,
                "a priced lone prompt's slices did not follow its stages' lines");
        // A 16k prompt whose only line is band 2's, as a warm-up cut leaves it: a slice starting in bands 0 and 1, which have no line, takes the cut without prices, and one in band 2 its own line's finer cut.
        const std::vector<infer::StageLine> deep(4, infer::StageLine{5, 0.3});
        const auto deep_only = [&](size_t band) { return band >= 2 ? deep : std::vector<infer::StageLine>{}; };
        for (size_t at = 0; at < 2 * infer::kBandTokens; at += 512)
            require(infer::prompt_slice(at, 16384 - at, 4, deep_only, 512) == infer::prompt_slice(at, 16384 - at, 4, unpriced_lines, 512), "a band without a line of its own was cut by a deeper band's line");
        require(infer::prompt_slice(8192, 8192, 4, deep_only, 512) < 512, "a band's own line did not cut its slices");
        // Streamed experts change only the cut without prices: a priced cut follows its lines, and a band without a line takes the streamed cut without prices.
        const double inf = std::numeric_limits<double>::infinity();
        require(infer::prompt_slice(0, 2048, 4, even_at, 1024, {}, inf, true) == 293 && infer::prompt_slice(8192, 8192, 4, deep_only, 512, {}, inf, true) == infer::prompt_slice(8192, 8192, 4, deep_only, 512) &&
                    infer::prompt_slice(0, 16384, 4, deep_only, 512, {}, inf, true) == 512,
                "streamed experts changed a priced cut, or a band without a line did not take the streamed cut without prices");
    }
    // A slice cost line (infer::fit_line): none before two sizes or for a line without a positive fixed cost and cost a row, the line itself through measures on it, and the weighted least-squares line through measures off it.
    require(!infer::fit_line({{64, 50.0}}) && !infer::fit_line({{64, 50.0}, {64, 60.0}}) && !infer::fit_line({{64, 10.0}, {128, 30.0}}) && !infer::fit_line({{64, 50.0}, {128, 0.0}}) &&
                std::fabs(infer::fit_line({{256, 30 + 0.3 * 256}, {64, 30 + 0.3 * 64}, {128, 30 + 0.3 * 128}})->row_ms - 0.3) < 1e-12,
            "a slice cost line was refused or missed measures on one line");
    {
        // Stage 0's cells as a queued load measured them on four stages: the 1024-row cell of 7 measures at 1124 ms is the load's first passes, whose stage 0 also paid each fresh request's start, against 300-380 ms at the other stages.
        // The line through the cells farthest apart read them as 13 ms and 1.09 ms a row; the weighted least-squares line is the closed-form one, near the 29 ms and 0.31 ms of the rest.
        std::vector<infer::LinePoint> cells{{16, 30.5, 1792}, {32, 33.3, 7},  {64, 46.4, 32},  {80, 54.2, 1},   {128, 70.5, 23},  {144, 73.8, 97},  {160, 76.5, 35}, {176, 79.8, 43},
                                            {192, 86.2, 3},   {208, 88.7, 2}, {224, 92.8, 1}, {352, 168.6, 1}, {624, 272.9, 1}, {960, 497.6, 28}, {1024, 1123.9, 7}};
        const auto closed = [](const std::vector<infer::LinePoint>& c) {
            double w = 0, x = 0, xx = 0, y = 0, xy = 0;
            for (const auto& q : c) w += q.weight, x += q.weight * q.rows, xx += q.weight * q.rows * q.rows, y += q.weight * q.ms, xy += q.weight * q.rows * q.ms;
            const double row = (w * xy - x * y) / (w * xx - x * x);
            return infer::StageLine{(y - row * x) / w, row};
        };
        const auto same_line = [](const infer::StageLine& a, const infer::StageLine& b) { return std::fabs(a.fixed_ms - b.fixed_ms) < 1e-9 * b.fixed_ms && std::fabs(a.row_ms - b.row_ms) < 1e-9 * b.row_ms; };
        const auto l = infer::fit_line(cells);
        require(l && same_line(*l, closed(cells)) && l->row_ms < 0.7 && l->fixed_ms > 15, "an outlier cell at the far end set the slice cost line, or the line was not the weighted least-squares line");
        // Remeasured by ubatch slices, as in the load on the stage's other cells, the far cell leaves the line near the rest's.
        cells.back() = {1024, 349.5, 70};
        const auto again = infer::fit_line(cells);
        require(again && same_line(*again, closed(cells)) && again->row_ms < 0.4 && again->fixed_ms > 20, "a remeasured far cell did not bring the slice cost line back");
        // The weights are the cells' measures: the outlier with as many measures as the rest together pulls the line toward it.
        cells.back() = {1024, 1123.9, 2200};
        require(infer::fit_line(cells)->row_ms > l->row_ms, "a cell's measures did not weight the slice cost line");
    }
    // A prefill's own prices (infer::SlicePeriods): each stage's least-squares line through the device time each slice held it, its fixed costs calibrated by whole prefills.
    {
        const std::vector<infer::StageLine> truth{{30, 0.2}, {20, 0.3}, {25, 0.25}, {40, 0.1}};
        // Each stage's time on each slice at `t`, the first slice unmeasured as Model::run_chunks leaves it.
        const auto held = [](const std::vector<std::pair<size_t, size_t>>& parts, const std::vector<infer::StageLine>& t, size_t start = 0) {
            std::vector<std::pair<size_t, size_t>> slices;
            std::vector<std::vector<double>> busy;
            for (const auto& [at, rows] : parts) {
                slices.push_back({start + at, rows});
                busy.emplace_back();
                for (const infer::StageLine& l : t) busy.back().push_back(busy.size() == 1 ? -1.0 : l.at(rows));
            }
            return std::make_pair(slices, busy);
        };
        const auto same = [](const std::vector<infer::StageLine>& a, const std::vector<infer::StageLine>& b, double scale) {
            if (a.size() != b.size()) return false;
            for (size_t s = 0; s < a.size(); ++s)
                if (std::fabs(a[s].fixed_ms - scale * b[s].fixed_ms) > 1e-9 || std::fabs(a[s].row_ms - scale * b[s].row_ms) > 1e-12) return false;
            return true;
        };
        infer::SlicePeriods p;
        std::vector<double> finish;
        require(p.lines(0, 4).empty(), "a prefill priced its slices before any was measured");
        const std::vector<std::pair<size_t, size_t>> even{{0, 512}, {512, 512}, {1024, 512}, {1536, 512}};
        const auto [even_slices, even_busy] = held(even, truth);
        p.observe(even_slices, even_busy, 1000, {});
        require(p.lines(0, 4).empty(), "a prefill priced its slices from one slice size");
        // Without prices the second slice is halved, so the first prefill's points already tell each stage's fixed cost from its rows.
        const auto first = p.cut(0, 2048, 4, 512, 0, finish);
        require(finish.empty() && first.size() > 3 && 2 * first[1].second <= first[0].second && first[1].second < first[2].second, "an unpriced cut did not halve its second slice");
        // A model reading streamed experts takes the fewest equal slices of the cap without prices, its second halved: 17002 rows at 2048 are 9 slices, not the 2S cut's 30 or so.
        {
            infer::SlicePeriods streamed;
            streamed.set_streamed(true);
            std::vector<double> f;
            const auto parts = streamed.cut(0, 17002, 4, 2048, 0, f);
            require(f.empty() && parts.size() == 9 && parts[0].second == 1890 && parts[1].second == 944 &&
                        std::all_of(parts.begin() + 2, parts.end(), [](const auto& part) { return part.second == 2024; }) && p.cut(0, 17002, 4, 2048, 0, f).size() > 20,
                    "a prefill reading streamed experts was not cut into the fewest equal slices without prices");
        }
        const auto [slices, busy] = held(first, truth);
        p.observe(slices, busy, 1000, finish);
        require(same(p.lines(0, 4), truth, 1) && same(p.lines(2, 4), truth, 1) && p.lines(0, 3).empty(),
                "a stage's line was not its own slices', a band above did not take it, or another stage count did");
        const auto priced = p.cut(0, 2048, 4, 512, 0, finish);
        std::vector<double> predicted(4, 0.0);
        for (const auto& part : priced) infer::pipeline_add(predicted, p.lines(0, 4), part.second);
        require(finish == predicted, "a priced cut did not predict its finish by its stages' lines");
        // A stage unmeasured on a slice gives no point there, and a band above keeps its own slices' lines.
        auto [deep, deep_busy] = held(first, truth, infer::kBandTokens);
        for (auto& b : deep_busy)
            for (double& ms : b) ms *= 2;
        deep_busy[2][1] = -1.0;
        p.observe(deep, deep_busy, 2000, {});
        require(same(p.lines(1, 4), truth, 2) && same(p.lines(0, 4), truth, 1), "a band's lines took another band's slices or an unmeasured time");
        // A band keeps its last kBandPoints points a stage, so a cost that changed is the line once that many points were measured at it.
        infer::SlicePeriods aged;
        for (const double scale : {1.0, 2.0})
            for (size_t k = 0; k <= infer::SlicePeriods::kBandPoints / 11; ++k) {
                std::vector<std::pair<size_t, size_t>> parts;
                for (size_t c = 0, at = 0; c < 12; at += parts.back().second, ++c) parts.push_back({at, 96 + 32 * ((c + k) % 4)});
                auto [s, b] = held(parts, truth);
                for (auto& row : b)
                    for (double& ms : row) ms *= scale;
                aged.observe(s, b, 1000, {});
            }
        require(same(aged.lines(0, 4), truth, 2), "a band's line kept points past its last kBandPoints");
        // Each stage pays `hidden` ms a slice that its device time leaves out: the prefills' wall time beyond the prediction raises every stage's fixed cost toward it, by at most kCalibrationShare of the least.
        const auto calibrated = [&](double hidden, double stall) {
            infer::SlicePeriods q;
            const auto [s0, b0] = held(first, truth);
            q.observe(s0, b0, 1000, {});
            std::vector<infer::StageLine> real = truth;
            for (infer::StageLine& l : real) l.fixed_ms += hidden;
            const auto run = [&](double extra) {
                std::vector<double> f;
                const auto parts = q.cut(0, 3000, 4, 1024, 0, f);
                std::vector<double> wall(4, 0.0);
                for (const auto& part : parts) infer::pipeline_add(wall, real, part.second);
                const auto [s, b] = held(parts, truth);
                q.observe(s, b, wall.back() + extra, f);
            };
            for (int k = 0; k < 60; ++k) run(0);
            const double settled = q.lines(0, 4)[0].fixed_ms - truth[0].fixed_ms;
            run(stall);
            const double stalled = q.lines(0, 4)[0].fixed_ms - truth[0].fixed_ms;
            for (int k = 0; k < 16; ++k) run(0);
            return std::make_tuple(settled, stalled, q.lines(0, 4)[0].fixed_ms - truth[0].fixed_ms);
        };
        const double bound = infer::SlicePeriods::kCalibrationShare * 20;
        const auto [low, low_stall, low_after] = calibrated(4, 5000);
        require(std::fabs(low - 4) < 0.4 && low_stall <= bound + 1e-9 && std::fabs(low_after - 4) < 0.4,
                "a fixed cost the device time leaves out was not recovered, a stall moved it past the bound, or it did not come back within the window");
        const auto [high, high_stall, high_after] = calibrated(30, 0);
        require(std::fabs(high - bound) < 1e-9 && std::fabs(high_after - bound) < 1e-9, "the calibration moved a fixed cost past kCalibrationShare of the least");
        (void)high_stall;
        // A band's calibration is bounded by the lines it is added to when they are used, not only when it was learned: a band above priced by band 0's line keeps its calibration while band 0's fixed costs fall.
        // Bounded only when learned, the fallen lines less the old calibration priced no fixed cost at all and cut a prompt from history position kBandTokens into one-row slices.
        {
            infer::SlicePeriods q;
            std::vector<double> f;
            const auto [s0, b0] = held(even, truth);
            q.observe(s0, b0, 1000, {});
            const auto [s1, b1] = held(first, truth);
            q.observe(s1, b1, 1000, f);
            for (int k = 0; k < 4; ++k) {
                std::vector<double> predicted_deep(4, 0.0);
                for (const auto& part : even) infer::pipeline_add(predicted_deep, q.lines(1, 4), part.second);
                const auto [s, b] = held(even, truth, infer::kBandTokens);
                q.observe(s, b, 0.5 * predicted_deep.back(), predicted_deep);
            }
            std::vector<infer::StageLine> cheap = truth;
            for (infer::StageLine& l : cheap) l.fixed_ms /= 4;
            for (int k = 0; k < 40; ++k) {
                const auto parts = q.cut(0, 2048, 4, 512, 0, f);
                std::vector<double> wall(4, 0.0);
                for (const auto& part : parts) infer::pipeline_add(wall, cheap, part.second);
                const auto [s, b] = held(parts, cheap);
                q.observe(s, b, wall.back(), f);
            }
            const auto deep_lines = q.lines(1, 4), low_lines = q.lines(0, 4);
            bool positive = deep_lines.size() == 4;
            for (size_t s = 0; s < deep_lines.size(); ++s) positive = positive && deep_lines[s].fixed_ms > 0.25 * low_lines[s].fixed_ms;
            const auto deep_cut = q.cut(infer::kBandTokens, 2048, 4, 512, 0, f);
            require(positive && deep_cut.size() <= 2 * q.cut(0, 2048, 4, 512, 0, f).size(),
                    "a calibration learned against an earlier line took a later line's fixed cost to nothing and cut the prompt into one-row slices");
        }
        // A first prefill measured cold, at a cost a row that grows with its rows as a model's first prefill after a load pays, or one at a uniform excess, is shed by the next prefill: each stage's line is the clean prefills' from the second on.
        // Kept, a cold prefill's points refuse a stage's line for up to 32 prefills and bias it after, as DeepSeek-V4.1-Flash's layer split on ten MI50s showed, and a uniform excess sets the lines its share too high.
        for (const size_t S : {2, 5, 10})
            for (const double fx : {1.0, 0.25})
                for (const bool cold : {true, false}) {
                    std::vector<infer::StageLine> clean(S);
                    for (size_t s = 0; s < S; ++s) clean[s] = {fx * (20 + 7.0 * double(s % 3)), 0.3 + 0.02 * double(s % 4)};
                    infer::SlicePeriods q;
                    for (int k = 0; k < 4; ++k) {
                        std::vector<double> f;
                        const auto parts = q.cut(0, 4096, S, 512, 0, f);
                        std::vector<std::pair<size_t, size_t>> s;
                        std::vector<std::vector<double>> b;
                        std::vector<double> wall(S, 0.0), ms(S);
                        for (const auto& [at, rows] : parts) {
                            const double excess = k ? 1.0 : cold ? 0.45 + 2.42 * double(rows) / 512 : 1.6;
                            for (size_t t = 0; t < S; ++t) ms[t] = excess * clean[t].at(rows);
                            infer::pipeline_run(wall, ms, 0);
                            s.push_back({at, rows});
                            b.push_back(b.empty() ? std::vector<double>(S, -1.0) : ms);
                        }
                        q.observe(s, b, wall.back(), f);
                        if (!k) continue;
                        const auto l = q.lines(0, S);
                        bool on_line = l.size() == S;
                        for (size_t t = 0; on_line && t < S; ++t) on_line = std::fabs(l[t].fixed_ms - clean[t].fixed_ms) <= 0.2 * clean[t].fixed_ms;
                        require(on_line, "a stale first prefill kept a stage's line from its clean prefills' (" + std::to_string(S) + " stages, fixed x" + std::to_string(fx) + (cold ? ", cold" : ", uniform") + ", prefill " + std::to_string(k) + ")");
                    }
                }
        // Stages 0 2 on one device and 1 3 on another, three slices of 1 ms a stage: run_chunks dispatches (0,0) (1,0) (0,1) (2,0) (1,1) (0,2) (3,0) (2,1) (1,2) (3,1) (2,2) (3,2), and each device runs them so.
        // Played in that order the last slice ends at 7 ms, while a device taking its oldest slice ready first runs (2,1) before (0,2) at 3 ms and ends at 8 ms, an order the devices never run.
        {
            const std::vector<size_t> device = {0, 1, 0, 1};
            const std::vector<infer::StageLine> ms(4, infer::StageLine{1, 0});
            const std::vector<const std::vector<infer::StageLine>*> held(3, &ms);
            std::vector<double> wall(4, 0.0);
            infer::pipeline_rounds(wall, device, held, {1, 1, 1});
            require(std::fabs(wall.back() - 7) < 1e-9, "stage rounds priced three slices on two devices at " + std::to_string(wall.back()) + " ms, not the 7 ms of run_chunks' dispatch order");
        }
        // Twelve stages in rounds on four devices, one stage's time a slice growing faster than its rows so its own line has a negative fixed cost, as busy times under stage rounds measured on Qwen3.8-Flash-Next.
        // That stage takes the band's shape and the others keep their own lines, so every prefill after the cold one is priced; dropping the band left each at the cut without prices, 14 slices against 4 or 5.
        {
            const size_t S = 12;
            std::vector<infer::StageLine> clean(S);
            std::vector<size_t> device(S);
            for (size_t s = 0; s < S; ++s) clean[s] = {6 + 2.0 * double(s % 3), 0.04 + 0.005 * double(s % 4)}, device[s] = s / 3;
            const size_t bent = 7;
            const auto at = [&](size_t s, size_t rows) { return s == bent ? clean[s].row_ms * double(rows) * (1 + double(rows) / 1024) : clean[s].at(rows); };
            infer::SlicePeriods q;
            q.set_devices(device);
            std::vector<double> f;
            const size_t unpriced = q.cut(0, 2048, S, 2048, 0, f).size();
            for (int k = 0; k < 6; ++k) {
                const auto parts = q.cut(0, 2048, S, 2048, 0, f);
                require(k < 2 || (!f.empty() && parts.size() < unpriced), "a stage whose own line had a negative fixed cost left prefill " + std::to_string(k) + " at the cut without prices (" + std::to_string(parts.size()) + " slices)");
                std::vector<std::pair<size_t, size_t>> s;
                std::vector<std::vector<double>> b;
                // The wall time is the true costs' rounds, each slice's time a stage given as a line without rows.
                std::vector<std::vector<infer::StageLine>> real;
                std::vector<const std::vector<infer::StageLine>*> held;
                std::vector<size_t> rows_at;
                for (const auto& [from, rows] : parts) {
                    real.emplace_back();
                    for (size_t t = 0; t < S; ++t) real.back().push_back({(k ? 1.0 : 0.45 + 2.42 * double(rows) / 512) * at(t, rows), 0});
                    s.push_back({from, rows});
                    b.emplace_back();
                    for (const infer::StageLine& x : real.back()) b.back().push_back(b.size() == 1 ? -1.0 : x.fixed_ms);
                    rows_at.push_back(rows);
                }
                for (const auto& r : real) held.push_back(&r);
                std::vector<double> wall(S, 0.0);
                infer::pipeline_rounds(wall, device, held, rows_at);
                q.observe(s, b, wall.back(), f);
            }
            const auto l = q.lines(0, S);
            bool own = l.size() == S && l[bent].fixed_ms > 0 && l[bent].row_ms > 0;
            for (size_t t = 0; own && t < S; ++t)
                if (t != bent) own = std::fabs(l[t].fixed_ms - clean[t].fixed_ms) <= 0.2 * clean[t].fixed_ms;
            require(own, "a stage without a line of its own did not take the band's shape, or moved another stage's line");
            // The same stages from a cold start or an equal cut of 9, with a wall cost a slice the busy times do not hold: the plan settles near the best cut and follows that cost.
            // A shed decided by the shaped stage's line dropped every other prefill's points and its calibration, so the cut cycled between 5 and 7 slices.
            const auto walls = [&](const std::vector<std::pair<size_t, size_t>>& parts, double cold, double extra, std::vector<std::vector<double>>* busy) {
                std::vector<std::vector<infer::StageLine>> real;
                std::vector<const std::vector<infer::StageLine>*> held;
                std::vector<size_t> rows_at;
                for (const auto& [from, rows] : parts) {
                    real.emplace_back();
                    for (size_t t = 0; t < S; ++t) real.back().push_back({(cold > 0 ? cold + 2.42 * double(rows) / 512 : 1.0) * at(t, rows), 0});
                    if (busy) {
                        busy->emplace_back();
                        for (const infer::StageLine& x : real.back()) busy->back().push_back(busy->size() == 1 ? -1.0 : x.fixed_ms);
                    }
                    for (infer::StageLine& x : real.back()) x.fixed_ms += extra;
                    rows_at.push_back(rows);
                }
                for (const auto& r : real) held.push_back(&r);
                std::vector<double> wall(S, 0.0);
                infer::pipeline_rounds(wall, device, held, rows_at);
                return wall.back();
            };
            for (const bool equal : {false, true})
                for (const double extra : {0.0, 1.0, 3.0}) {
                    const std::string name = std::string(equal ? "an equal cut of 9" : "a cold start") + ", wall cost " + std::to_string(extra).substr(0, 3) + " ms a slice";
                    double best = std::numeric_limits<double>::infinity();
                    for (size_t n = 2; n <= 10; ++n) {
                        std::vector<std::pair<size_t, size_t>> even;
                        for (size_t from = 0, r = (2048 + n - 1) / n; from < 2048; from += r) even.push_back({from, std::min(r, 2048 - from)});
                        best = std::min(best, walls(even, 0, extra, nullptr));
                    }
                    infer::SlicePeriods p;
                    p.set_devices(device);
                    size_t last = 0, changes = 0;
                    for (int k = 0; k < 7; ++k) {
                        std::vector<double> f;
                        auto parts = p.cut(0, 2048, S, 2048, 0, f);
                        if (k == 1 && equal) {
                            parts.clear(), f.clear();
                            for (size_t from = 0; from < 2048; from += 228) parts.push_back({from, std::min<size_t>(228, 2048 - from)});
                        }
                        std::vector<std::vector<double>> b;
                        const double wall = walls(parts, k ? 0 : 0.45, extra, &b);
                        if (k >= 3) {
                            require(!f.empty() && wall <= 1.01 * best, name + ": prefill " + std::to_string(k) + " took " + std::to_string(parts.size()) + (f.empty() ? " slices without prices" : " slices") + ", " + std::to_string(wall) + " ms against the best cut's " + std::to_string(best));
                            changes += k > 3 && parts.size() != last;
                        }
                        last = parts.size();
                        p.observe(parts, b, wall, f);
                    }
                    require(changes <= 1, name + ": the cut did not settle, " + std::to_string(changes) + " changes over prefills 3 to 6");
                }
        }
        // A prompt first reaching a deeper band, where one stage's own line fails and the band fits only through the shape, keeps the calibrated band's points and calibration.
        // A shed on the new band's missing older points dropped every seen band's points, the calibrated band's included.
        {
            const size_t S = 4;
            const auto cost = [](size_t s, size_t band, size_t rows) { return band == 1 && s == 2 ? 0.25 * double(rows) - 1.0 : 6.0 + 0.25 * double(rows) + 0.1 * double(s); };
            infer::SlicePeriods q;
            const auto run = [&](const std::vector<std::pair<size_t, size_t>>& parts) {
                std::vector<std::vector<double>> busy;
                std::vector<double> f(S, 0.0), wall(S, 0.0);
                bool priced = true;
                for (const auto& [from, rows] : parts) {
                    busy.emplace_back();
                    for (size_t s = 0; s < S; ++s) busy.back().push_back(cost(s, infer::depth_band(from), rows));
                    infer::pipeline_run(wall, busy.back(), 0);
                    const auto l = q.lines(infer::depth_band(from), S);
                    if (l.empty()) priced = false;
                    else if (priced) infer::pipeline_add(f, l, rows);
                }
                if (!priced) f.clear();
                q.observe(parts, busy, wall.back() + 40.0, f);
            };
            run({{0, 256}, {256, 128}, {384, 1664}});
            for (int k = 0; k < 5; ++k) run({{0, 512}, {512, 512}, {1024, 512}, {1536, 400}, {1936, 112}});
            const auto before = q.lines(0, S);
            run({{3584, 200}, {3784, 312}, {4096, 512}, {4608, 384}, {4992, 256}});
            const auto after = q.lines(0, S);
            bool kept = before.size() == S && after.size() == S && !q.lines(1, S).empty();
            for (size_t s = 0; kept && s < S; ++s) kept = std::fabs(after[s].fixed_ms - before[s].fixed_ms) < 1.0;
            require(kept, "a prompt first reaching a band that fits only through the shape dropped a calibrated band's points");
        }
    }
    // A round keeps a pass a stage in flight, and the one more only while prompt rows and replies overlap.
    require(server::passes_in_flight(3, 2, false, 1, 0) == 2 && server::passes_in_flight(3, 2, true, 1, 0) == 3 && server::passes_in_flight(1, 1, false, 0, 0) == 1 && server::passes_in_flight(5, 4, false, 0, 0) == 4 &&
                server::passes_in_flight(2, 4, false, 0, 0) == 2 && server::passes_in_flight(4, 2, true, 1, 0) == 3 && server::passes_in_flight(2, 2, true, 1, 0) == 2 && server::passes_in_flight(6, 2, true, 2, 0) == 4,
            "the passes kept in flight were not a stage's each, with one more only beside replies");
    // Past the last chunk the replies keep one place beside a chunk a stage, where they had none, and with fewer chunks in flight a pass a stage as before.
    require(server::passes_in_flight(3, 2, false, 1, 2) == 3 && server::passes_in_flight(3, 2, false, 2, 1) == 2 && server::passes_in_flight(4, 3, false, 1, 3) == 4 && server::passes_in_flight(4, 3, false, 1, 2) == 3 &&
                server::passes_in_flight(2, 2, false, 1, 2) == 2 && server::passes_in_flight(1, 1, false, 1, 1) == 1 && server::passes_in_flight(6, 2, true, 2, 2) == 4,
            "the replies' place beside a prompt's last chunks was not one more than the chunks in flight");
    // A prompt read alone keeps a pass a stage however many of its chunks are in flight.
    require(server::passes_in_flight(3, 2, false, 0, 2) == 2 && server::passes_in_flight(4, 3, false, 0, 3) == 3 && server::passes_in_flight(6, 2, false, 0, 5) == 2, "a prompt read alone took the place meant for replies");
    require(server::packed_passes(0, 16, 4) == 0 && server::packed_passes(1, 16, 4) == 1 && server::packed_passes(16, 16, 4) == 1 && server::packed_passes(17, 16, 4) == 2, "replies were not packed by the columns");
    require(server::packed_passes(4, 1, 2) == 1 && server::packed_passes(4, 1, 3) == 2 && server::packed_passes(40, 16, 1) == 1 && server::packed_share(4, 1) == 4 && server::packed_share(5, 2) == 3,
            "the replies' passes left prompt work no slot, or their share missed a reply");

    // The share rules over three ready prompts in arrival order: an old long one, a newer short one and a newest middle one.
    std::vector<server::ReadyPrompt> p{{9000, 0, 150000}, {300, 0, 327}, {3000, 0, 3334}};
    const std::vector<double> attained{500, 0, 0};
    using R = Share::Rule;
    const auto pick = [&](Share s, const std::vector<double>& credit = {}) { return next_prompt(s, p, credit); };
    require(pick({R::oldest_first}) == 0, "oldest first did not take the oldest");
    Share today{R::today};
    today.short_rows = 128;
    require(pick(today) == 0, "today's rule read a prompt past its short rows ahead of the oldest");
    today.short_rows = 512;
    require(pick(today) == 1, "today's rule did not read the short prompt first");
    require(pick({R::least_remaining}) == 1, "least remaining did not take the least work left");
    Share aged{R::least_remaining};
    aged.age = 1;
    p[2].idle_ms = 2800;
    require(pick(aged) == 2, "least remaining with aging did not move a prompt that waited ahead");
    p[0].idle_ms = 10000;
    require(pick(aged) == 0, "a prompt idle for the bound did not go first");
    require(server::next_prompt(p, 10000) == 0 && server::next_prompt(p, 10001) == 1, "the server's rule did not put a prompt idle for the bound first, or the least remaining first below it");
    // The price record may take a new measure while the prompts are priced, so two equal prompts tie only where one reading serves both, and the oldest of them goes first.
    double reading = 2.0;
    const std::vector<double> work = server::remaining_work({{600, 1, 2}, {600, 1, 2}, {600, 1, 3}, {600, 2, 2}}, [&](size_t, size_t) { return reading -= 0.25; });
    require(work == std::vector<double>{1050, 1050, 900, 750}, "the prompts' work left was not priced by one reading for each row class and depth band");
    require(server::next_prompt({{work[0], 0, 600}, {work[1], 0, 600}}, 10000) == 0, "the newer of two equal prompts went first");
    require(server::remaining_work({{600, 0, 0}}, [](size_t, size_t) { return 0.0; }) == std::vector<double>{600}, "a prompt without a price was not weighed by its rows");
    // A row of 0.05 ms puts 1200 rows at 60, so a newcomer of a class not yet measured must not be weighed as if its row took 1 ms: it takes the dearest price of those waiting.
    const auto known = [](size_t cls, size_t) { return cls == 1 ? 0.05 : cls == 2 ? 0.5 : 0.0; };
    const std::vector<double> mixed = server::remaining_work({{1200, 1, 0}, {85, 3, 0}}, known);
    require(server::next_prompt({{mixed[0], 0, 1200}, {mixed[1], 0, 85}}, 10000) == 1, "a short prompt of a class without a price went behind a long one with a price");
    require(server::remaining_work({{100, 3, 0}, {1000, 1, 0}, {100, 2, 0}}, known) == std::vector<double>{50, 50, 50}, "a prompt without a price did not take the dearest price of those waiting");
    // The quick rule's price by the same reading: a measure taken between two equal prompts once let the newer be quick where the older was not.
    double slice = 600;
    const std::vector<server::QuickPrice> quick = server::quick_prices({{80, 1, 2}, {80, 1, 2}, {80, 1, 3}, {80, 2, 2}, {90, 1, 2}, {80, 1, 2}}, [&](const server::RemainingRows& q) { return server::QuickPrice{slice -= 100, q.rows}; });
    std::vector<double> quick_ms;
    for (const server::QuickPrice& q : quick) quick_ms.push_back(q.ms);
    require(quick_ms == std::vector<double>{500, 500, 400, 300, 200, 500}, "the prompts were not priced for the quick rule by one reading for each row class, depth band and rows left");
    require(quick[1].step == 80 && quick[4].step == 90, "a prompt's quick price lost the rows it reads");
    p[0].idle_ms = p[2].idle_ms = 0;
    require(next_prompt({R::least_attained}, p, {}, attained) == 1, "least attained did not take the first that had none, the oldest of equals");
    // A rule that divides gives each its part over many chunks of equal time, a chunk at a time.
    const auto parts = [&](Share s) {
        std::vector<double> credit(p.size(), 0.0), got(p.size(), 0.0);
        for (int c = 0; c < 400; ++c) {
            const size_t i = next_prompt(s, p, credit);
            charge_share(s, p, credit, i, 1.0);
            got[i] += 1.0;
        }
        for (double& g : got) g /= 400.0;
        return got;
    };
    const std::vector<double> keeps = parts({R::oldest_keeps, 0.75}), equal = parts({R::equal}), floor = parts({R::least_remaining_floor, 0.25});
    require(std::fabs(keeps[0] - 0.75) < 0.01 && std::fabs(keeps[1] - 0.25) < 0.01 && keeps[2] == 0, "the oldest did not keep its part, the next in arrival order the rest");
    require(std::fabs(equal[0] - 1.0 / 3) < 0.01 && std::fabs(equal[2] - 1.0 / 3) < 0.01, "equal shares were not equal");
    require(std::fabs(floor[0] - 0.25) < 0.01 && std::fabs(floor[1] - 0.75) < 0.01 && floor[2] == 0, "the oldest's floor was not kept, the least remaining of the others taking the rest");
    require(share_parts({R::oldest_keeps, 0.75}, {p[2]}) == std::vector<double>{1.0} && share_parts({R::least_remaining}, p).empty(), "a lone prompt did not take all the time, or an ordering rule divided it");
}

// A request of a load: when it arrives, or the request it follows and the client's time after that one ends, its prompt, the history its first admission forks and the tokens it generates.
struct LoadRequest {
    double arrive_ms = 0;
    size_t prompt = 0, base = 0, gen = 1;
    long pred = -1;
    double think_ms = 0;
};
struct Load {
    std::string name;
    std::vector<LoadRequest> requests;
};
// The placement and pool a replay serves on: stages, passes in flight, requests at once, the ubatch and the pool's tokens.
struct Bench {
    size_t stages = 2, passes = 3, max_seqs = 8, ubatch = 512, pool_tokens = 262144;
};

// One replay of a load under a rule: the requests as they ended, every gap between two tokens of a request, and the requests skipped as larger than a request may hold.
struct Outcome {
    std::vector<Sim::Req> done;
    std::vector<double> gaps;
    std::vector<std::pair<double, double>> gaps_at;
    std::vector<double> replied;
    double span_ms = 0;
    size_t chunk_passes = 0, chunk_rows = 0, skipped = 0, met = 0, unmet = 0;
    std::vector<size_t> met_passes;
    std::vector<double> met_ms, met_steps;
    double budget_ms = 0;
};
Outcome replay(const Load& load, const Bench& b, const Service& rule) {
    Sim sim(1, b.stages, b.passes);
    sim.max_seqs = b.max_seqs;
    sim.ubatch = b.ubatch;
    sim.fail_per_mille = 0;
    sim.pools.block_tokens = {256, 512};
    sim.pools.blocks = {b.pool_tokens / 256, b.pool_tokens / 512};
    sim.growth.tokens = 256;
    sim.rows = server::logit_rows(b.passes, b.max_seqs);
    Service v = rule;
    v.tables.assign(b.stages, server::PriceTable{});
    v.credit.clear();
    v.gaps.clear();
    v.gaps_at.clear();
    sim.service = &v;
    Outcome out;
    const size_t n = load.requests.size();
    const double never = std::numeric_limits<double>::infinity();
    std::vector<double> when(n, never);
    std::vector<char> sent(n, 0);
    std::vector<std::vector<size_t>> followers(n);
    for (size_t i = 0; i < n; ++i) {
        const LoadRequest& q = load.requests[i];
        if (q.pred < 0) when[i] = q.arrive_ms;
        else followers[(size_t)q.pred].push_back(i);
    }
    size_t submitted = 0, seen = 0;
    for (uint64_t rounds = 0;; ++rounds) {
        require(rounds < 200000000, load.name + ": the replay ran past its bound of rounds");
        for (; seen < sim.done.size(); ++seen)
            for (size_t j : followers[sim.done[seen].tag]) when[j] = sim.done[seen].ended_at + load.requests[j].think_ms;
        double next = never;
        for (size_t i = 0; i < n; ++i) {
            if (sent[i]) continue;
            if (when[i] > sim.clock) {
                next = std::min(next, when[i]);
                continue;
            }
            sent[i] = 1;
            const LoadRequest& q = load.requests[i];
            if (q.prompt + 1 >= sim.limit()) {
                ++out.skipped;
                // A skipped request's followers arrive as if it had ended at once.
                for (size_t j : followers[i]) when[j] = sim.clock + load.requests[j].think_ms;
                next = sim.clock;
                continue;
            }
            Sim::Req r;
            r.id = sim.next_id++;
            r.line = ++sim.admissions;
            r.tag = i;
            r.prompt = q.prompt;
            r.base = std::min(q.base, q.prompt - 1) / 256 * 256;
            r.max_tokens = std::max<size_t>(1, std::min(q.gen, sim.limit() - q.prompt));
            r.arrived = when[i];
            sim.queue.push_back(r);
            ++submitted;
        }
        if (sim.ended == submitted && next == never && std::all_of(sent.begin(), sent.end(), [](char c) { return c != 0; })) break;
        if (sim.active.empty() && sim.queue.empty() && sim.paused.empty() && !sim.in_flight()) {
            require(next != never, load.name + ": requests wait for a request that never ends");
            sim.clock = std::max(sim.clock, next);
            continue;
        }
        sim.round();
    }
    out.done = std::move(sim.done);
    out.gaps = std::move(v.gaps);
    out.gaps_at = std::move(v.gaps_at);
    out.replied = std::move(v.replied);
    out.span_ms = sim.clock;
    out.chunk_passes = v.chunk_passes;
    out.met = v.met;
    out.unmet = v.unmet;
    out.chunk_rows = v.chunk_rows;
    out.met_passes = std::move(v.met_passes);
    out.met_ms = std::move(v.met_ms);
    out.met_steps = std::move(v.met_steps);
    out.budget_ms = v.budget_ms;
    return out;
}

// The nearest-rank percentile of `v`, 0 for none.
double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)std::ceil(q * (double)v.size()) - 1)];
}

// The candidate share rules A0 to A7 as the replay names them (docs/SERVER.md, Prompt shares).
struct Candidate {
    std::string name;
    Share share;
};
std::vector<Candidate> candidates(size_t ubatch) {
    using R = Share::Rule;
    std::vector<Candidate> c;
    Share today{R::today};
    today.short_rows = ubatch / 4;
    c.push_back({"A0", today});
    c.push_back({"A1", {R::oldest_first}});
    c.push_back({"A2", {R::oldest_keeps, 0.75}});
    c.push_back({"A3", {R::oldest_keeps, 0.5}});
    c.push_back({"A4", {R::equal}});
    for (const double k : {1.0, 2.0, 4.0, 0.0})
        for (const double wait_s : {5.0, 10.0, 30.0}) {
            Share s{R::least_remaining};
            s.age = k > 0 ? 1.0 / k : 0.0;
            s.wait_ms = wait_s * 1000;
            c.push_back({"A5(k=" + (k > 0 ? std::to_string((int)k) : std::string("inf")) + ",W=" + std::to_string((int)wait_s) + "s)", s});
        }
    c.push_back({"A6(1/4)", {R::least_remaining_floor, 0.25}});
    c.push_back({"A6(1/2)", {R::least_remaining_floor, 0.5}});
    c.push_back({"A7", {R::least_attained}});
    return c;
}

// The figures of one load under one rule (docs/SERVER.md, Prompt shares), the score being the mean over the size classes present of the p95 slowdown against the prompt alone.
struct Figures {
    double score = 0, worst_wait_s = 0, longest_s = 0, longest_alone_s = 0, gap_p50_ms = 0, gap_p99_ms = 0, prompt_rate = 0, output_rate = 0, chunks_per_k = 0;
    size_t longest = 0, skipped = 0;
    std::string classes;
};
Figures figures(const Outcome& o, const std::function<double(size_t, size_t)>& alone_ms) {
    Figures f;
    static const size_t edges[] = {1000, 8000, 32000};
    static const char* const names[] = {"<1k", "1k-8k", "8k-32k", ">=32k"};
    std::vector<double> ttft[4], slow[4];
    size_t prompt = 0, generated = 0;
    for (const Sim::Req& r : o.done) {
        const size_t read = r.prompt - r.base;
        const size_t c = (size_t)(std::upper_bound(std::begin(edges), std::end(edges), read - 1) - std::begin(edges));
        const double t = r.first_at - r.arrived;
        ttft[c].push_back(t / 1000);
        slow[c].push_back(t / std::max(1.0, alone_ms(r.prompt, r.base)));
        f.worst_wait_s = std::max(f.worst_wait_s, r.worst_wait / 1000);
        prompt += read;
        generated += r.gen;
        if (read > f.longest) {
            f.longest = read;
            f.longest_s = t / 1000;
            f.longest_alone_s = alone_ms(r.prompt, r.base) / 1000;
        }
    }
    size_t present = 0;
    char line[256];
    for (size_t c = 0; c < 4; ++c) {
        if (ttft[c].empty()) continue;
        ++present;
        f.score += percentile(slow[c], 0.95);
        std::snprintf(line, sizeof line, " | %s n=%zu ttft p50/p95/p99 %.1f/%.1f/%.1f s, slowdown p50/p95/max %.2f/%.2f/%.2f", names[c], ttft[c].size(), percentile(ttft[c], 0.5),
                      percentile(ttft[c], 0.95), percentile(ttft[c], 0.99), percentile(slow[c], 0.5), percentile(slow[c], 0.95), percentile(slow[c], 1.0));
        f.classes += line;
    }
    f.score = present ? f.score / (double)present : 0;
    f.gap_p50_ms = percentile(o.gaps, 0.5);
    f.gap_p99_ms = percentile(o.gaps, 0.99);
    f.prompt_rate = o.span_ms > 0 ? 1000.0 * (double)prompt / o.span_ms : 0;
    f.output_rate = o.span_ms > 0 ? 1000.0 * (double)generated / o.span_ms : 0;
    f.chunks_per_k = o.chunk_rows ? 1000.0 * (double)o.chunk_passes / (double)o.chunk_rows : 0;
    f.skipped = o.skipped;
    return f;
}

// The UTC time `2026-10-27T11:03:12.972Z` in milliseconds since 1970, or a negative value where the text is not one.
double utc_ms(const std::string& t) {
    int y, mo, d, h, mi;
    double sec;
    if (std::sscanf(t.c_str(), "%d-%d-%dT%d:%d:%lfZ", &y, &mo, &d, &h, &mi, &sec) != 6) return -1;
    y -= mo <= 2;
    const long era = (y >= 0 ? y : y - 399) / 400;
    const long yoe = y - era * 400, doy = (153 * (mo + (mo > 2 ? -3 : 9)) + 2) / 5 + d - 1, doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    const double days = (double)(era * 146097 + doe - 719468);
    return ((days * 24 + h) * 60 + mi) * 60000.0 + sec * 1000.0;
}

// Production's requests with an arrival time from a trace of one JSON object a line (docs/SERVER.md, Prompt shares), a server's smoke request of 17 prompt and 151 generated tokens left out.
// A request follows the one it reuses at least half of, or whose end it arrives within 3 s of, unless the trace gives `pred` and `think_ms`.
Load trace(const std::string& path) {
    std::ifstream in(path);
    require((bool)in, "the trace " + path + " cannot be read");
    struct Row {
        LoadRequest q;
        double arrive = 0, end = -1;
        long given = -2;
    };
    std::vector<Row> rows;
    std::string line;
    while (std::getline(in, line)) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        const jmini::Value v = jmini::parse(line);
        const auto num = [&](const char* k, double fallback) {
            const jmini::Value* x = v.get(k);
            return x && x->isNumber() ? x->asNumber() : fallback;
        };
        const auto text = [&](const char* k) {
            const jmini::Value* x = v.get(k);
            return x && x->isString() ? x->asString() : std::string();
        };
        double arrive = utc_ms(text("arrival_utc_poller"));
        if (arrive < 0) arrive = utc_ms(text("arrival_utc_derived"));
        if (arrive < 0) continue;
        Row r;
        r.q.prompt = (size_t)num("prompt_tokens", 0);
        r.q.base = (size_t)num("reused_tokens", 0);
        r.q.gen = (size_t)std::max(1.0, num("generated_tokens", 1));
        if (!r.q.prompt || (num("seq", -1) == 0 && r.q.prompt == 17 && r.q.gen == 151)) continue;
        r.arrive = arrive;
        r.end = utc_ms(text("finish_utc"));
        r.given = (long)num("pred", -2);
        r.q.think_ms = num("think_ms", 0);
        rows.push_back(r);
    }
    require(!rows.empty(), "the trace " + path + " holds no request with an arrival time");
    std::stable_sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.arrive < b.arrive; });
    Load load{"trace", {}};
    const double t0 = rows.front().arrive;
    for (size_t i = 0; i < rows.size(); ++i) {
        LoadRequest q = rows[i].q;
        q.arrive_ms = rows[i].arrive - t0;
        if (rows[i].given >= -1) {
            q.pred = rows[i].given;
        } else {
            double best_key = 1e300;
            for (size_t j = 0; j < i; ++j) {
                const Row& y = rows[j];
                if (y.end < 0 || y.end > rows[i].arrive + 1000) continue;
                const double gap = rows[i].arrive - y.end;
                const bool reuse = q.base > 0 && y.q.prompt <= q.prompt && 2 * q.base >= y.q.prompt;
                if (!reuse && gap > 3000) continue;
                const double key = (reuse ? 0 : 1e12) + gap;
                if (key < best_key) {
                    best_key = key;
                    q.pred = (long)j;
                    q.think_ms = std::max(0.0, gap);
                }
            }
        }
        load.requests.push_back(q);
    }
    return load;
}

// The synthetic loads S1 to S7 (docs/SERVER.md, Prompt shares), `hours` long where they run on, their turns drawn from `pool` where it has any.
std::vector<Load> synthetic(double hours, const std::vector<LoadRequest>& pool, const Prices& prices, size_t ubatch) {
    std::mt19937 rng(1);
    std::vector<Load> loads;
    const auto turn = [&](double at) {
        LoadRequest q;
        if (!pool.empty()) {
            q = pool[rng() % pool.size()];
            q.gen = std::min<size_t>(q.gen, 4000);
            q.pred = -1;
        } else {
            q.prompt = 1000 + rng() % 7000;
            q.gen = 64 + rng() % 448;
        }
        q.arrive_ms = at;
        return q;
    };
    // A prompt's stage time alone, by which a stream's rate is set to a load.
    const auto cost = [&](const LoadRequest& q) {
        const double rows = (double)(q.prompt - std::min(q.base, q.prompt));
        return std::ceil(rows / (double)ubatch) * prices.chunk_ms + rows * (prices.row_ms + prices.row_depth_ms * ((double)q.base + rows / 2));
    };
    const auto stream = [&](Load& l, double load, double from, double until) {
        double mean = 0;
        for (int i = 0; i < 64; ++i) mean += cost(turn(0)) / 64;
        for (double t = from + std::exponential_distribution<double>(load / mean)(rng); t < until; t += std::exponential_distribution<double>(load / mean)(rng)) l.requests.push_back(turn(t));
    };
    const LoadRequest reply{0, 1000, 0, 4000};
    loads.push_back({"S1", {reply, {500, 150000, 0, 800}, {1500, 327, 0, 100}, {1500, 3334, 0, 160}}});
    loads.push_back({"S2", {reply, {0, 150000, 0, 800}, {10000, 2000, 0, 300}, {30000, 2000, 0, 300}, {50000, 2000, 0, 300}, {70000, 2000, 0, 300}}});
    loads.push_back({"S3", {{0, 150000, 0, 600}, {1000, 150000, 0, 600}}});
    for (const size_t burst : {8, 16, 32}) {
        Load l{"S4-" + std::to_string(burst), {reply, reply, reply, reply}};
        for (size_t i = 0; i < burst; ++i) l.requests.push_back({5000, 1000 + rng() % 7000, 0, 64 + rng() % 448});
        loads.push_back(l);
    }
    for (const double load : {0.7, 0.9}) {
        Load l{"S5-" + std::to_string((int)(load * 100)), {{60000, 150000, 0, 800}}};
        stream(l, load, 0, hours * 3600000);
        loads.push_back(l);
    }
    Load six{"S6", {{300000, 150000, 0, 800}}};
    stream(six, 0.5, 0, hours * 3600000);
    loads.push_back(six);
    for (const size_t users : {1, 4, 16, 64}) {
        Load l{"S7-" + std::to_string(users), {}};
        for (size_t u = 0; u < users; ++u)
            for (size_t k = 0; k < 8; ++k) l.requests.push_back({0, 1024, 0, 64, k ? (long)(l.requests.size() - 1) : -1, 0});
        loads.push_back(l);
    }
    return loads;
}

// The replay of loads under rules, a line a load and rule (llmx-server-passes-test --replay FILE or --load NAME): see docs/SERVER.md, Prompt shares.
int replay_main(int argc, char** argv) {
    Bench b;
    Service rule;
    std::string trace_path, only_load, only_rules;
    double hours = 1, row_scale = 1, fixed_scale = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--replay") trace_path = value();
        else if (a == "--load") only_load = value();
        else if (a == "--rules") only_rules = value();
        else if (a == "--hours") hours = std::stod(value());
        else if (a == "--stages") b.stages = std::stoul(value());
        else if (a == "--passes") b.passes = std::stoul(value());
        else if (a == "--max-seqs") b.max_seqs = std::stoul(value());
        else if (a == "--ubatch") b.ubatch = std::stoul(value());
        else if (a == "--pool") b.pool_tokens = std::stoul(value());
        else if (a == "--rate") rule.rate = std::stod(value());
        else if (a == "--columns") rule.columns = std::stoul(value());
        else if (a == "--row-scale") row_scale = std::stod(value());
        else if (a == "--fixed-scale") fixed_scale = std::stod(value());
        else if (a == "--class-ms") rule.prices.class_ms = std::stod(value());
        else throw std::runtime_error("unknown argument " + a);
    }
    rule.prices.row_ms *= row_scale;
    rule.prices.row_depth_ms *= row_scale;
    rule.prices.chunk_ms *= fixed_scale;
    rule.prices.reply_ms *= fixed_scale;
    std::vector<Load> loads;
    std::vector<LoadRequest> pool;
    if (!trace_path.empty()) {
        loads.push_back(trace(trace_path));
        pool = loads.back().requests;
    }
    for (Load& l : synthetic(hours, pool, rule.prices, b.ubatch)) loads.push_back(std::move(l));
    std::printf("replay: %zu stages, %zu passes, %zu requests at once, ubatch %zu, pool %zu tokens, replies' objective %.2f tok/s, %zu columns; prices: reply %.2f + %.2f a row ms, chunk %.2f ms, row %.3f + %.3g a token of depth ms, class %.2f ms\n",
                b.stages, b.passes, b.max_seqs, b.ubatch, b.pool_tokens, rule.rate, rule.columns, rule.prices.reply_ms, rule.prices.reply_row_ms, rule.prices.chunk_ms, rule.prices.row_ms,
                rule.prices.row_depth_ms, rule.prices.class_ms);
    for (const Load& load : loads) {
        if (!only_load.empty() && load.name.rfind(only_load, 0) != 0) continue;
        // Each prompt alone on the same placement, once, for the slowdowns.
        std::map<std::pair<size_t, size_t>, double> alone;
        const auto alone_ms = [&](size_t prompt, size_t base) {
            const auto key = std::make_pair(prompt, base);
            const auto it = alone.find(key);
            if (it != alone.end()) return it->second;
            Service one = rule;
            one.share = Share{};
            const Outcome o = replay(Load{"alone", {{0, prompt, base, 1}}}, b, one);
            const double ms = o.done.empty() ? 0.0 : o.done[0].first_at - o.done[0].arrived;
            alone[key] = ms;
            return ms;
        };
        std::printf("load %s: %zu requests\n", load.name.c_str(), load.requests.size());
        for (const Candidate& c : candidates(b.ubatch)) {
            if (!only_rules.empty() && ("," + only_rules + ",").find("," + c.name.substr(0, 2) + ",") == std::string::npos && ("," + only_rules + ",").find("," + c.name + ",") == std::string::npos) continue;
            Service r = rule;
            r.share = c.share;
            const Outcome o = replay(load, b, r);
            const Figures f = figures(o, alone_ms);
            std::printf("  %s %s: score %.2f, worst wait %.1f s, longest %zu rows %.1f s (alone %.1f s), gaps p50/p99 %.1f/%.1f ms, %.0f prompt and %.1f output tok/s, %.2f chunk passes a 1k rows%s%s\n", load.name.c_str(), c.name.c_str(),
                        f.score, f.worst_wait_s, f.longest, f.longest_s, f.longest_alone_s, f.gap_p50_ms, f.gap_p99_ms, f.prompt_rate, f.output_rate, f.chunks_per_k, f.classes.c_str(),
                        f.skipped ? (", " + std::to_string(f.skipped) + " skipped as too long").c_str() : "");
            std::fflush(stdout);
        }
    }
    return 0;
}

// The reply objective out of reach (docs/SERVER.md, The service rule): replies whose pass alone takes longer than the gap the objective gives, writing beside a waiting prompt on two and four stages.
// Every pass formed while both wait leaves the objective unmet; the prompt reads in every round to its first token within a few times its time alone, and the replies keep their half (kReplyShare).
void replay_unmet(size_t stages, size_t replies, size_t columns, double reply_ms) {
    Bench b;
    b.stages = stages;
    b.passes = stages + 1;
    b.max_seqs = replies + 1;
    b.pool_tokens = 262144;
    Service rule;
    rule.columns = columns;
    rule.prices.reply_ms = reply_ms;
    Load load{"unmet", {}};
    for (size_t i = 0; i < replies; ++i) load.requests.push_back({0, 8, 0, 2000});
    load.requests.push_back({30000, 3000, 0, 4});
    const Outcome o = replay(load, b, rule), lone = replay(Load{"alone", {{0, 3000, 0, 4}}}, b, rule);
    require(o.done.size() == load.requests.size(), "with the objective unmet a replay left requests that never ended");
    require(o.unmet > 0 && o.met == 0, "replies slower than the objective did not leave it unmet: " + std::to_string(o.met) + " met, " + std::to_string(o.unmet) + " unmet");
    double worst = 0, first = 0, before = 0, during = 0;
    size_t steps_before = 0, steps_during = 0;
    for (const Sim::Req& q : o.done)
        if (q.prompt == 3000) worst = q.worst_wait, first = q.first_at - q.arrived;
    const double alone = lone.done[0].first_at - lone.done[0].arrived;
    for (const auto& [at, gap] : o.gaps_at) {
        if (at > 5000 && at < 30000) before += gap, ++steps_before;
        if (at > 31000 && at < 30000 + first) during += gap, ++steps_during;
    }
    before /= (double)std::max<size_t>(1, steps_before);
    during /= (double)std::max<size_t>(1, steps_during);
    std::printf("server-passes: %zu replies of %.0f ms a stage on %zu stages: a 3000-token prompt's first token after %.0f ms, alone %.0f, at most %.0f ms without rows; a reply's step %.0f ms, before %.0f\n", replies, reply_ms, stages,
                first, alone, worst, during, before);
    require(first <= 8 * alone && worst <= 2 * before / server::kReplyShare, "a prompt beside replies that miss the objective had its first token after " + std::to_string(first) + " ms, against " + std::to_string(alone) + " alone");
    require(during <= 1.1 * before / server::kReplyShare, "a reply beside a prompt stepped at " + std::to_string(during) + " ms, against " + std::to_string(before) + " before it");
}
// Two replies in a pass each on two stages, which fit the objective's gap one behind the other, beside a prompt whose class has no price yet: the prompt is read while they write, not once one of them ends (issue 3014).
void replay_two_replies() {
    Bench b;
    b.stages = 2;
    b.passes = 3;
    b.max_seqs = 3;
    b.pool_tokens = 262144;
    std::string late;
    for (double reply_ms : {20.0, 24.0, 25.0, 26.0, 27.0, 28.0, 30.0}) {
        Service rule;
        rule.columns = 16;
        rule.prices.reply_ms = reply_ms;
        const Outcome o = replay(Load{"two", {{0, 8, 0, 2000}, {0, 8, 0, 2000}, {30000, 3000, 0, 4}}}, b, rule), lone = replay(Load{"alone", {{0, 3000, 0, 4}}}, b, rule);
        require(o.done.size() == 3, "two replies and a prompt on two stages did not all end");
        const double alone = lone.done[0].first_at - lone.done[0].arrived;
        for (const Sim::Req& q : o.done) {
            if (q.prompt != 3000) continue;
            std::printf("server-passes: two replies of %.0f ms a stage on 2 stages: a 3000-token prompt's first token after %.0f ms, alone %.0f\n", reply_ms, q.first_at - q.arrived, alone);
            if (q.first_at - q.arrived > 8 * alone) late += " " + std::to_string((int)reply_ms);
        }
    }
    require(late.empty(), "a prompt beside two replies on two stages waited over 8 times its time alone, at replies of (ms a stage)" + late);
}
// Short prompts under an unmet objective (docs/SERVER.md, The service rule): two replies a stage's smallest slice outlasts, beside a stream of 85-token prompts arriving every 2 s, each fitting a replies' pass within the step gap's cap.
// Each newcomer is quick: once the slice sizes are measured it is read in the first round it can be, whole, and the replies still get a step every other pass.
void replay_quick() {
    Bench b;
    b.max_seqs = 8;
    b.pool_tokens = 65536;
    Service rule;
    rule.prices.reply_ms = 40;
    rule.prices.chunk_ms = 150;
    std::vector<LoadRequest> reqs = {{0, 8, 0, 600}, {0, 8, 0, 600}};
    for (int i = 0; i < 12; ++i) reqs.push_back({4000.0 + 2000.0 * i, 85, 0, 2});
    const Load load{"quick", reqs};
    const Outcome o = replay(load, b, rule);
    require(o.done.size() == load.requests.size(), "with short prompts beside slow replies a replay left requests that never ended");
    require(o.unmet > 0, "replies slower than the objective did not leave it unmet");
    double worst_first = 0, worst_later = 0, worst_idle = 0, first_arrival = 1e300;
    for (const Sim::Req& q : o.done)
        if (q.prompt == 85) first_arrival = std::min(first_arrival, q.arrived);
    for (const Sim::Req& q : o.done)
        if (q.prompt == 85) {
            worst_first = std::max(worst_first, q.first_at - q.arrived);
            if (q.arrived > first_arrival) worst_later = std::max(worst_later, q.first_at - q.arrived);
            worst_idle = std::max(worst_idle, q.worst_wait);
        }
    // A replies' cycle: their pass and the quick prompt's ride at each of the two stages.
    const double cycle = 2.0 * (rule.prices.reply_ms + rule.prices.chunk_ms + 85 * rule.prices.row_ms);
    // Each newcomer rides within two cycles of the replies; the first learns the price in steps on every other replies' pass, within eight cycles, and those after it, the price known, within three.
    require(worst_idle <= 2 * cycle, "a quick newcomer went " + std::to_string(worst_idle) + " ms without rows, against " + std::to_string(2 * cycle));
    require(worst_first <= 8 * cycle, "the first quick newcomer waited " + std::to_string(worst_first) + " ms for its first token, against " + std::to_string(8 * cycle));
    require(worst_later <= 3 * cycle, "a later quick newcomer waited " + std::to_string(worst_later) + " ms for its first token, against " + std::to_string(3 * cycle));
    double worst_gap = 0;
    size_t quick_rode = 0;
    for (const Sim::Req& q : o.done) quick_rode += q.prompt == 85 && q.arrived >= 16000 && q.rides == 1 && !q.chunks;
    // The first six are read as well in the chunks' turns that measure each slice size three times (SlicePrice::stands); each later one rides whole.
    require(quick_rode == 6, "of the six newcomers behind the measured sizes " + std::to_string(quick_rode) + " rode a replies' pass whole");
    for (double g : o.gaps) worst_gap = std::max(worst_gap, g);
    // The quick rule holds the cap at the slowest stage alone and a reply's step crosses every one, which issue 3001 is to change.
    require(worst_gap <= (double)b.stages * server::kMaxStepGapMs + 1, "the replies went " + std::to_string(worst_gap) + " ms without a step beside quick prompts, against the cap");
    std::printf("server-passes: quick newcomers under an unmet objective, the first token within %.0f ms, the replies' longest gap %.0f ms, %zu of the last six rode whole\n",
                worst_first, worst_gap, quick_rode);
}
// A newcomer whose row class no other prompt has priced, beside two long prompts and four slow replies (docs/SERVER.md, The service rule).
// It rides three replies' passes, two learning steps and the rest, and arrives while the long prompts' slices leave it no chunk's turn that finishes it, so it has to wait for its rides (QuickPrice::lands).
void replay_newcomer_class() {
    Bench b;
    b.pool_tokens = 65536;
    Service rule;
    rule.prices.reply_ms = 20;
    rule.prices.chunk_ms = 60;
    const Load load{"newcomer", {{0, 8, 0, 400}, {0, 8, 0, 400}, {0, 8, 0, 400}, {0, 8, 0, 400}, {4000, 1200, 0, 2}, {4000, 2000, 0, 2}, {5500, 85, 0, 2}}};
    const Outcome o = replay(load, b, rule);
    require(o.done.size() == load.requests.size() && o.unmet > 0, "the newcomer's replay left a request or met the objective in every round");
    const auto q = std::find_if(o.done.begin(), o.done.end(), [](const Sim::Req& r) { return r.prompt == 85; });
    std::printf("server-passes: a newcomer of its own row class read in %zu rides and %zu chunks' turns, its first token after %.0f ms\n", q->rides, q->chunks, q->first_at - q->arrived);
    require(q->rides == 3 && !q->chunks, "a newcomer of its own row class took " + std::to_string(q->rides) + " rides and " + std::to_string(q->chunks) + " chunks' turns, against three rides, two learning steps and the rest");
    // The 1200-token prompt's last rows wait for their rides past its first price too, where let go they would be read a step a turn: its slices read alone price no ride, so it learns in two steps as the newcomer does.
    const auto tail = std::find_if(o.done.begin(), o.done.end(), [](const Sim::Req& r) { return r.prompt == 1200; });
    std::printf("server-passes: the 1200-token prompt beside it read in %zu rides and %zu chunks' turns, its first token after %.0f ms\n", tail->rides, tail->chunks, tail->first_at - tail->arrived);
    require(tail->rides == 3 && tail->chunks < 50, "a long prompt's last rows took " + std::to_string(tail->rides) + " rides and " + std::to_string(tail->chunks) + " chunks' turns beside another prompt, against three rides, two learning steps and the rest, and under 50 turns");
}
// A price that refuses a ride is read once more without the rides older than kPriceHorizon of the replies' passes, and those go only where the prompt then rides (server::quick_price), by hand on one stage beside a replies' pass of 40 ms.
void aged_rides_by_hand() {
    using Cells = std::map<size_t, server::PriceTable::Cell>;
    const auto measure = [](server::PriceTable& t, size_t rows, bool riding, double ms) {
        server::PassWork w;
        if (riding) w.decode(1, 0);
        w.chunk(0, rows, 0);
        t.observe(w, ms + (riding ? 40 : 0));
    };
    const auto replied = [](server::PriceTable& t, size_t passes) {
        server::PassWork w;
        w.decode(1, 0);
        for (size_t i = 0; i < passes; ++i) t.observe(w, 40);
    };
    const auto rides = [](const server::PriceTable& t) {
        Cells cells;
        for (const auto& [size, cell] : t.rides) cells[std::get<2>(size)] = cell;
        return cells;
    };
    const auto same = [](const server::PriceTable::Cell& a, const server::PriceTable::Cell& b) { return a.ms == b.ms && a.last_ms == b.last_ms && a.samples == b.samples && a.at == b.at; };
    // Whether `rows` ride, `between` running once the price without the aged rides is read.
    const auto asks = [](server::PriceTable& t, size_t rows, const std::function<void()>& between = {}) {
        size_t reads = 0;
        const auto price = [&] {
            size_t step = 0;
            double least = 0;
            const double ms = t.slice_ms({0, 0, rows}, step, least);
            if (++reads == 2 && between) between();
            return ms > 0 ? server::QuickPrice{ms, rows, ms, ms} : server::QuickPrice{0, step, least, least};
        };
        return server::quick_price(40, price, [&] { return std::vector<server::PriceTable::Slices>{t.take_aged_rides(0, 0)}; }, [&](std::vector<server::PriceTable::Slices> aged) { t.rides.merge(aged[0]); }).rides(40);
    };
    // Two cheap rides, old, and slices alone past the cap at any size.
    const auto cheap = [&] {
        server::PriceTable t;
        replied(t, 3);
        measure(t, 16, true, 20);
        measure(t, 96, true, 80);
        measure(t, 16, false, 600);
        measure(t, 32, false, 610);
        replied(t, server::kPriceHorizon);
        return t;
    };
    {
        server::PriceTable t = cheap();
        const Cells before = rides(t);
        require(before.size() == 2 && !asks(t, 1008), "1008 rows too dear beside the replies and alone rode");
        const Cells after = rides(t);
        require(after.size() == 2 && same(after.at(16), before.at(16)) && same(after.at(96), before.at(96)), "a prompt too dear either way did not leave the old rides as they stood: " + std::to_string(after.size()) + " of 2 are left");
        require(asks(t, 85) && rides(t).size() == 2, "a short prompt behind one too dear either way did not ride by the old rides");
    }
    {
        server::PriceTable t = cheap();
        const Cells before = rides(t);
        require(!asks(t, 1008, [&] { measure(t, 96, true, 200); }), "1008 rows too dear either way rode");
        const Cells after = rides(t);
        require(after.size() == 2 && same(after.at(16), before.at(16)) && after.at(96).ms == 200 && after.at(96).samples == 1, "a ride measured while the old ones were out lost its new price");
    }
    // Dear old rides over cheap slices alone, with and without a fresh ride of a larger size.
    for (const bool fresh : {false, true}) {
        server::PriceTable t;
        replied(t, 3);
        measure(t, 16, true, 700);
        measure(t, 96, true, 900);
        measure(t, 16, false, 150);
        measure(t, 96, false, 200);
        require(!asks(t, 85) && rides(t).size() == 2, "a dear ride not yet old did not refuse the next");
        replied(t, server::kPriceHorizon);
        if (fresh) measure(t, 128, true, 300);
        require(asks(t, 85), "old dear rides kept a prompt from riding that rides without them");
        const Cells after = rides(t);
        require(after.size() == (fresh ? 1u : 0u) && after.count(128) == after.size(), "of old dear rides and a fresh one " + std::to_string(after.size()) + " are left");
    }
}
std::string rides_lost;
// Once the prices a slow spell left on rides are kPriceHorizon of the replies' own passes old, none refuses a short question its ride while the same replies still write (issue 4935).
// `first` puts the spell on the first ride of all, which a class's price starts with, else on questions whose price stands.
void replay_slow_ride(size_t stages, size_t passes, size_t replies, bool first) {
    Bench b;
    b.stages = stages;
    b.passes = passes;
    b.max_seqs = 8;
    b.pool_tokens = 65536;
    Service rule;
    rule.prices.reply_ms = 40;
    rule.prices.chunk_ms = 150;
    std::vector<LoadRequest> reqs(replies, {0, 8, 0, 4000});
    for (int i = 0; i < 70; ++i) reqs.push_back({4000.0 + 2000.0 * i, 85, 0, 2});
    const Load load{"slow ride", reqs};
    const Outcome clean = replay(load, b, rule);
    rule.slow_from = first ? 0 : 20000;
    rule.slow_to = first ? 6000 : 26000;
    rule.slow_ms = 1200;
    const Outcome o = replay(load, b, rule);
    require(o.done.size() == load.requests.size() && clean.done.size() == o.done.size(), "with slow rides a replay left requests that never ended");
    const std::string where = std::to_string(replies) + " replies on " + std::to_string(stages) + " stages, " + std::to_string(passes) + " passes in flight, " + (first ? "the first ride slow" : "rides slow from 20 to 26 s");
    const auto after = std::lower_bound(o.replied.begin(), o.replied.end(), rule.slow_to);
    // The horizon counts from the last slow ride at each stage, so the passes in flight then do not count.
    const auto horizon = (std::ptrdiff_t)(server::kPriceHorizon + passes);
    require(o.replied.end() - after > horizon, where + ": too few passes of the replies behind the spell");
    const double aged = after[horizon];
    // The questions that came once the spell's prices had aged: their first token, those read by one ride, and those a price refused.
    const auto late = [&](const Outcome& out) {
        struct { double ms = 0; size_t n = 0, whole = 0, refused = 0; } f;
        for (const Sim::Req& q : out.done)
            if (q.prompt == 85 && q.arrived >= aged) f.ms += q.first_at - q.arrived, ++f.n, f.whole += q.rides == 1 && !q.chunks, f.refused += q.refused > 0;
        f.ms /= (double)std::max<size_t>(1, f.n);
        return f;
    };
    const auto was = late(clean), now = late(o);
    std::printf("server-passes: %s: of %zu questions from %.1f s behind it on %zu were refused a ride, %zu rode whole, %.0f ms to the first token; without it %zu, %zu, %.0f ms\n", where.c_str(), now.n, (aged - rule.slow_to) / 1000, now.refused,
                now.whole, now.ms, was.refused, was.whole, was.ms);
    std::fflush(stdout);
    require(now.n >= 10, where + ": only " + std::to_string(now.n) + " questions came once the spell's prices had aged");
    if (!was.refused && now.refused) rides_lost += "\n  " + where + ": " + std::to_string(now.refused) + " of " + std::to_string(now.n);
    // On two stages no two questions overlap then, so each rides whole; on four they can keep each other from it with no slow pass (issue 4960).
    require(now.refused || stages != 2 || now.whole == now.n, where + ": only " + std::to_string(now.whole) + " of " + std::to_string(now.n) + " questions rode whole");
}
// The owner's case at 20k tokens under three rules: every request ends, and least remaining reads the short prompts sooner than the oldest first.
void replay_smoke() {
    Bench b;
    b.max_seqs = 4;
    b.pool_tokens = 65536;
    Service rule;
    const Load load{"smoke", {{0, 1000, 0, 400}, {500, 20000, 0, 50}, {1500, 327, 0, 20}, {1500, 3334, 0, 20}}};
    double ttft[3] = {0, 0, 0};
    const Share rules[] = {{Share::Rule::today}, {Share::Rule::oldest_first}, {Share::Rule::least_remaining}};
    for (size_t i = 0; i < 3; ++i) {
        Service r = rule;
        r.share = rules[i];
        r.share.short_rows = b.ubatch / 4;
        const Outcome o = replay(load, b, r);
        require(o.done.size() == load.requests.size(), "a replay left requests that never ended");
        for (const Sim::Req& q : o.done)
            if (q.prompt == 327 || q.prompt == 3334) ttft[i] = std::max(ttft[i], q.first_at - q.arrived);
        require(!o.gaps.empty() && o.chunk_passes > 0, "a replay measured no gap or formed no chunk pass");
        require(o.met > 0 && o.unmet == 0, "the reply objective was not met at the measured prices, or no pass was formed under it");
    }
    require(ttft[2] < ttft[1], "least remaining did not read the short prompts before the long one: " + std::to_string(ttft[2]) + " ms against " + std::to_string(ttft[1]) + " ms oldest first");
    std::printf("server-passes: replay of the owner's case at 20k tokens, the later prompts' first token at %.0f ms today, %.0f ms oldest first and %.0f ms least remaining\n", ttft[0], ttft[1], ttft[2]);
}

// A reply beside a long prompt on two stages (docs/SERVER.md, The service rule): one drafting reply, planned at two tokens a step, decodes while a 140k-token prompt reads, at production's prices.
// At every P a reply's step meets one chunk a stage, each within the budget, and the reply holds the objective.
void replay_long_prompt() {
    for (size_t passes : {2, 3, 4}) {
        Bench b;
        b.passes = passes;
        b.max_seqs = 4;
        b.ubatch = 1024;
        Service rule;
        rule.step_tokens = 2;
        const Load load{"long prompt", {{0, 64, 0, 30000}, {1000, 140000, 0, 1}}};
        const Outcome o = replay(load, b, rule);
        require(o.done.size() == load.requests.size(), "a reply beside a long prompt left requests that never ended");
        require(o.met_ms.size() > 100 && o.budget_ms > 0, "a reply beside a long prompt met no prompt work under a budget");
        std::vector<double> ms = o.met_ms, gaps = o.met_steps;
        std::vector<size_t> n = o.met_passes;
        std::sort(ms.begin(), ms.end());
        std::sort(n.begin(), n.end());
        std::sort(gaps.begin(), gaps.end());
        double prompt = 0;
        for (const Sim::Req& q : o.done)
            if (q.prompt == 140000) prompt = q.first_at - q.arrived;
        std::printf("server-passes: a reply beside a 140k prompt at P = %zu: prompt work a step %.0f ms in %zu passes against a budget of %.0f ms, the prompt's first token at %.1f s, the reply's median gap %.0f ms\n",
                    passes, ms[ms.size() / 2], n[n.size() / 2], o.budget_ms, prompt / 1000, gaps[gaps.size() / 2]);
        // A stage records the replies' pass before the chunk passes waiting there (round_steps), so a step meets the one chunk running at each stage, within the budget, however many chunk passes are in flight.
        // At P = S the slot beside the replies' pass leaves one chunk pass, a stage idle half the step: one prompt in flight continues only in passes holding it alone (Model::begin_pass), so no second chunk of it can ride the replies.
        const size_t want = 1;
        const double step = 1000.0 * rule.step_tokens / rule.rate, work = ms[ms.size() / 2];
        const std::string at = "at P = " + std::to_string(passes) + " ";
        require(n[n.size() / 2] == want, at + "the first stage met " + std::to_string(n[n.size() / 2]) + " chunk passes between two of the reply's steps, against " + std::to_string(want));
        require(work <= 1.1 * (double)want * o.budget_ms && work >= 0.8 * (double)want * o.budget_ms,
                at + "the first stage ran " + std::to_string(work) + " ms of prompt work between two of the reply's steps, against the stages times a budget of " + std::to_string(o.budget_ms));
        require(gaps[gaps.size() / 2] <= 1.15 * step, at + "the reply's median gap was " + std::to_string(gaps[gaps.size() / 2]) + " ms against the objective's " + std::to_string(step));
    }
}

} // namespace

// Why a turn reused little (reuse_miss): the closest held history by tokens, the message the difference falls in, and what limited the reuse below the agreement.
void reuse_miss_by_hand() {
    using server::ReuseMiss;
    const size_t block = 8;
    std::vector<uint32_t> prompt(60);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t(100 + i);
    const server::MessageSpans spans{{10, 30, 50, 60}, {"system", "user", "assistant", "user"}};
    const auto full = [](size_t n) { return n; };
    // The first message differs: the history agrees for 2 tokens, inside the first block, in message 1, the system message.
    std::vector<uint32_t> head = prompt;
    head[2] = 7;
    std::vector<uint32_t> other(40, 9);
    ReuseMiss m = server::reuse_miss(prompt, 0, {{&other, full, nullptr}, {&head, full, nullptr}}, block, spans);
    require(m.prompt == 60 && m.reused == 0 && m.agreed == 2 && m.limit == ReuseMiss::Limit::tokens && m.at == 2 && m.messages == 4 && m.message == 0 && m.role == "system",
            "a first message that differs is not named as the history agreeing for 2 tokens in message 1, the system message");
    // The last message differs at 45, in message 3, the assistant's; on a model that keeps a state the history's only state, at 48, lies past it, so nothing could be forked.
    std::vector<uint32_t> tail = prompt;
    tail[45] = 7;
    const auto state48 = [](size_t n) { return n >= 48 ? size_t(48) : size_t(0); };
    m = server::reuse_miss(prompt, 0, {{&tail, full, state48}}, block, spans);
    require(m.agreed == 45 && m.limit == ReuseMiss::Limit::state && m.at == 0 && m.message == 2 && m.role == "assistant",
            "a last message that differs past the history's only state is not named as the state limiting the reuse in message 3");
    // The same history with a state at 40: the 40 rows below it were forkable, so a turn that reused them is limited by the tokens, and one that reused none by the room.
    const auto state40 = [](size_t n) { return n >= 40 ? size_t(40) : size_t(0); };
    m = server::reuse_miss(prompt, 40, {{&tail, full, state40}}, block, spans);
    require(m.limit == ReuseMiss::Limit::tokens && m.at == 45, "a turn that forked every row below its difference is not named as limited by the tokens");
    m = server::reuse_miss(prompt, 0, {{&tail, full, state40}}, block, spans);
    require(m.limit == ReuseMiss::Limit::room && m.at == 40, "a history the turn did not fork though it held 40 rows is not named as limited by the room");
    // A completions prompt, no messages: the tokens agree whole, but the row classes only for 20, so no message is named and the classes limit it at 20.
    std::vector<uint32_t> same = prompt;
    m = server::reuse_miss(prompt, 16, {{&same, [](size_t n) { return std::min<size_t>(n, 20); }, nullptr}}, block, {});
    require(m.agreed == 60 && m.limit == ReuseMiss::Limit::classes && m.at == 20 && m.messages == 0 && m.role.empty(),
            "a completions prompt whose rows were computed in other classes from 20 is not named so, or names a message");
}

// A prefill's slices whose time grows with the history they read, as attention's does: the pooled depth coefficient gives each stage its depth cost, and the cut shrinks its slices toward the drain.
void depth_by_hand() {
    const size_t S = 4;
    // Stage s is one line scaled by 1 + s/50, so every stage has the same shape and the pooled coefficient gives each its own depth cost exactly; near Qwen3.8-Flash-Next's layer split of 4 (docs/src/model-slicing.md).
    const auto truth = [&](double depth) {
        std::vector<infer::StageLine> t;
        for (size_t s = 0; s < S; ++s) t.push_back({36 * (1 + 0.02 * double(s)), 0.12 * (1 + 0.02 * double(s)), depth * (1 + 0.02 * double(s))});
        return t;
    };
    // A prefill of slices `cut` at lines `t`, the first slice unmeasured as Model::run_chunks leaves it, each time scaled by `jitter(slice, stage)`.
    const auto observe = [&](infer::SlicePeriods& p, const std::vector<size_t>& cut, const std::vector<infer::StageLine>& t, auto jitter) {
        std::vector<std::pair<size_t, size_t>> slices;
        std::vector<std::vector<double>> busy;
        size_t at = 0;
        for (const size_t r : cut) {
            slices.push_back({at, r});
            busy.emplace_back();
            for (size_t s = 0; s < S; ++s) busy.back().push_back(busy.size() == 1 ? -1.0 : t[s].at(r, at) * jitter(busy.size(), s));
            at += r;
        }
        p.observe(slices, busy, 1000, {});
    };
    const auto exact = [](size_t, size_t) { return 1.0; };
    const std::vector<std::vector<size_t>> cuts{{512, 512, 512, 512}, {293, 293, 293, 293, 293, 293, 290}, {400, 340, 289, 245, 208, 177, 150, 239}};
    const auto close_to = [](double a, double b) { return std::fabs(a - b) <= 1e-6 * std::fabs(b) + 1e-12; };
    const auto finish_at = [&](const std::vector<infer::StageLine>& t, const std::vector<std::pair<size_t, size_t>>& parts) {
        std::vector<double> f(S, 0.0);
        for (const auto& [at, rows] : parts) infer::pipeline_add(f, t, rows, 0, at);
        return f.back();
    };
    const auto real = truth(1.7e-5);
    infer::SlicePeriods p;
    for (const auto& c : cuts) observe(p, c, real, exact);
    const auto l = p.lines(0, S);
    bool same = l.size() == S;
    for (size_t s = 0; same && s < S; ++s) same = close_to(l[s].fixed_ms, real[s].fixed_ms) && close_to(l[s].row_ms, real[s].row_ms) && close_to(l[s].depth_ms, real[s].depth_ms);
    require(same, "a prefill's slices growing with their depth did not give each stage its line and depth cost");
    {
        infer::SlicePeriods flat;
        const auto line = truth(0);
        for (const auto& c : cuts) observe(flat, c, line, exact);
        const auto f = flat.lines(0, S);
        bool straight = f.size() == S;
        for (size_t s = 0; straight && s < S; ++s) straight = f[s].depth_ms == 0 && close_to(f[s].fixed_ms, line[s].fixed_ms) && close_to(f[s].row_ms, line[s].row_ms);
        require(straight, "slices without a depth cost were given one");
        infer::SlicePeriods noisy;
        for (const auto& c : cuts) observe(noisy, c, line, [](size_t c, size_t s) { return 1 + 0.005 * double(int((c * 7 + s * 3) % 5) - 2); });
        const auto n = noisy.lines(0, S);
        require(n.size() == S && std::all_of(n.begin(), n.end(), [](const infer::StageLine& x) { return x.depth_ms == 0; }), "one percent of noise on straight lines was taken for a depth cost");
    }
    std::vector<double> f;
    const auto parts = p.cut(0, 2048, S, 512, 0, f);
    double equal = std::numeric_limits<double>::infinity();
    for (size_t n = 4; n <= 16; ++n) {
        std::vector<std::pair<size_t, size_t>> e;
        for (size_t at = 0, r = (2048 + n - 1) / n; at < 2048; at += r) e.push_back({at, std::min(r, 2048 - at)});
        equal = std::min(equal, finish_at(real, e));
    }
    // The cut of straight lines carrying the depth cost at the prompt's middle in their cost a row, as a fit without the depth term gives.
    std::vector<infer::StageLine> straight = real;
    for (infer::StageLine& x : straight) x.row_ms += x.depth_ms * 1024, x.depth_ms = 0;
    const infer::SliceCut old = infer::prompt_cut(0, 2048, S, [&](size_t) { return straight; }, 512);
    std::vector<std::pair<size_t, size_t>> was;
    double size = (double)old.first;
    for (size_t at = 0, n = std::min<size_t>(old.first, 2048); at < 2048; at += n, n = at < 2048 ? old.next(size, 2048 - at, 512) : 0) was.push_back({at, n});
    const double mine = finish_at(real, parts), before = finish_at(real, was);
    require(old.ratio > 0 && mine <= equal + 1e-9 && mine < before && !f.empty() && close_to(f.back(), mine),
            "a depth cost did not cut a prompt to end before the best equal cut and the straight lines' cut (" + std::to_string(mine) + " against " + std::to_string(equal) + " and " + std::to_string(before) + " ms)");
}

// A pass's rows and marks shared among drafts (share_drafts): alike copies split the rows evenly, a likelier draft gets the rows first, and marks short of the requests go round rather than to the first two each time.
void shares_by_hand() {
    const auto split = [](std::vector<std::vector<double>> keeps, std::vector<size_t> turns, size_t rows, size_t marks) {
        std::vector<size_t> takes;
        for (const auto& k : keeps) takes.push_back(k.size());
        server::share_drafts(keeps, turns, rows, marks, takes);
        return takes;
    };
    // Each draft kept with chance `p` once those before it are.
    const auto run = [](double p, size_t n) {
        std::vector<double> keeps;
        for (double chance = p; keeps.size() < n; chance *= p) keeps.push_back(chance);
        return keeps;
    };
    const std::vector<double> copy = run(0.97, 63), poor = run(0.3, 63);
    require(split({copy, copy, copy, copy}, {0, 0, 0, 0}, 60, 8) == std::vector<size_t>{15, 15, 15, 15}, "four copies did not split a pass's 60 rows evenly");
    require(split({poor, copy}, {0, 0}, 60, 8) == std::vector<size_t>{1, 59}, "a poor draft took rows from a better one");
    require(split({{0.9, 0.5}, {}, {0.8, 0.7, 0.1}}, {0, 0, 0}, 4, 8) == std::vector<size_t>{2, 0, 2}, "the rows did not go to the likeliest drafts");
    require(split({copy, copy, poor}, {0, 0, 0}, 60, 0) == std::vector<size_t>{0, 0, 0}, "requests drafted without a mark");
    std::vector<size_t> turns(4, 0), drafts(4, 0);
    for (size_t pass = 1; pass <= 6; ++pass) {
        const std::vector<size_t> got = split({copy, run(0.6, 3), copy, copy}, turns, 60, 2);
        for (size_t i = 0; i < 4; ++i)
            if (got[i]) turns[i] = pass, ++drafts[i];
    }
    require(drafts == std::vector<size_t>{3, 3, 3, 3}, "two marks did not go round four alike requests");
    // Two passes of two requests each, formed in turn while the other is in flight.
    require(server::pass_part(2, 2, 2, true) == 1 && server::pass_part(1, 2, 2, true) == 1 && server::pass_part(1, 2, 2, false) == 0 && server::pass_part(8, 2, 2, false) == 4 &&
                server::pass_part(2, 2, 0, false) == 2 && server::pass_part(SIZE_MAX, 2, 2, false) == SIZE_MAX,
            "a pass beside another did not take its part of the marks");
    require(split({poor, copy, copy}, {0, 5, 6}, 60, 2)[0] == 0, "a poor draft took a mark from a better one by waiting");
}

int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string(argv[1]).rfind("--", 0) == 0) return replay_main(argc, argv);
        const size_t schedules = argc > 1 ? (size_t)std::stoul(argv[1]) : 2000;
        rooms_by_hand();
        host_cache_by_hand();
        turns_line_by_hand();
        grow_step_by_hand();
        growth_by_hand();
        rounds_by_hand();
        rows_by_hand();
        pacing_by_hand();
        waits_by_hand();
        due_step_first();
        replies_beside_chunk();
        replies_beside_chunk_on_served_stages();
        service_by_hand();
        aged_rides_by_hand();
        replay_smoke();
        replay_unmet(2, 2, 16, 120);
        for (size_t columns : {1, 16}) replay_unmet(4, 4, columns, 36);
        replay_unmet(4, 8, 16, 60);
        replay_unmet(3, 1, 1, 400);
        replay_two_replies();
        replay_quick();
        replay_newcomer_class();
        for (const bool first : {true, false})
            for (const size_t stages : {1, 2, 4})
                for (const size_t replies : {1, 2, 4}) replay_slow_ride(stages, stages > 1 ? stages + 1 : 1, replies, first);
        require(rides_lost.empty(), "questions are refused their rides long after slow passes:" + rides_lost);
        replay_long_prompt();
        reuse_miss_by_hand();
        depth_by_hand();
        shares_by_hand();
        random_schedules(schedules);
        quick_schedules(schedules);
        std::cout << "server-passes: " << checks << " checks pass\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "server-passes: " << e.what() << '\n';
        return 1;
    }
}
