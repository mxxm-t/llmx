#pragma once
// The scheduler's policy core (docs/SERVER.md, the round): pool blocks, reservation growth, who gives up blocks, which stages a round records, decode entries per pass and logits rows, as free functions over plain data.
// The scheduler calls them with its requests and passes, and the server-passes CTest with a simulated executor's.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <numeric>
#include <utility>
#include <vector>
#include "backends/backend.hpp"
#include "inference/spec.hpp"
#include "model/slicing.hpp"

namespace server {

// The cache pools as the ledger counts them: each pool's blocks and the tokens one of its blocks holds.
struct Pools {
    std::vector<size_t> blocks, block_tokens;
    // What `tokens` positions take in each pool, in that pool's own blocks, never more than the pool holds.
    std::vector<size_t> blocks_for(size_t tokens) const {
        std::vector<size_t> b(blocks.size());
        for (size_t s = 0; s < b.size(); ++s) b[s] = std::min(backend::blocks_for(tokens, block_tokens[s]), blocks[s]);
        return b;
    }
};

// The marks a server of `max_seqs` requests needs for drafts on devices whose decode kernels hold `columns`: a request drafting takes a column for its last pick and one a draft.
// So at most half the columns' requests draft in a pass, one at least (docs/SERVER.md, Drafts).
inline size_t draft_marks(size_t max_seqs, size_t columns) {
    return std::min(max_seqs, std::max<size_t>(1, columns / 2));
}

// A pass's part of `all` marks or rows by its requests that want drafts, `here`, beside `away` such requests in passes in flight, so no pass takes them all each time it is formed.
// The odd one goes to the pass whose request has waited longest (`first`); a model that keeps no state has marks without end.
inline size_t pass_part(size_t all, size_t here, size_t away, bool first) {
    if (!away || all == SIZE_MAX) return all;
    return all * here / (here + away) + (first && all * here % (here + away) ? 1 : 0);
}

// Splits a pass's `rows` and `marks` among requests that want `takes` drafts each, cutting `takes` to what each gets (docs/SERVER.md, Drafts); `keeps[i][j]` is the share of request i's draft j that is kept and `turns[i]` when it last drafted.
// Marks short of the requests go first to those whose first draft is kept at least half the time, then to the one that has waited longest; each row goes to the draft likeliest kept, equal ones to the request with the fewest.
inline void share_drafts(const std::vector<std::vector<double>>& keeps, const std::vector<size_t>& turns, size_t rows, size_t marks, std::vector<size_t>& takes) {
    const auto keep = [&](size_t i, size_t j) { return j < keeps[i].size() ? keeps[i][j] : 0.0; };
    std::vector<size_t> wants = takes, who;
    for (size_t i = 0; i < takes.size(); ++i) {
        if (takes[i]) who.push_back(i);
        takes[i] = 0;
    }
    if (who.size() > marks) {
        const auto poor = [&](size_t i) { return keep(i, 0) < 0.5; };
        std::stable_sort(who.begin(), who.end(), [&](size_t a, size_t b) { return std::make_tuple(poor(a), turns[a]) < std::make_tuple(poor(b), turns[b]); });
        who.resize(marks);
    }
    for (; rows; --rows) {
        size_t best = SIZE_MAX;
        for (const size_t i : who)
            if (takes[i] < wants[i] && (best == SIZE_MAX || std::make_tuple(-keep(i, takes[i]), takes[i]) < std::make_tuple(-keep(best, takes[best]), takes[best]))) best = i;
        if (best == SIZE_MAX) return;
        ++takes[best];
    }
}

// The ledger's arithmetic over blocks per pool.
inline void add(std::vector<size_t>& to, const std::vector<size_t>& b) {
    if (to.size() < b.size()) to.resize(b.size(), 0);
    for (size_t s = 0; s < b.size(); ++s) to[s] += b[s];
}
inline void sub(std::vector<size_t>& from, const std::vector<size_t>& b) {
    for (size_t s = 0; s < b.size(); ++s) from[s] -= b[s];
}
inline std::vector<size_t> less(std::vector<size_t> from, const std::vector<size_t>& b) {
    sub(from, b);
    return from;
}

// A stretch of a history computed one way: the rows before `end`, from the stretch before it on, took this extent (Model::row_class), and are the rows of the image of `image`'s digest, zero for text (docs/src/server.md).
// A prompt takes its whole length, a generated token extent 1, and a forked prefix keeps the stretches its donor recorded.
struct RowClass {
    size_t end, extent;
    std::array<uint8_t, 32> image{};
};

// The stretch holding position `at`.
inline const RowClass& class_at(const std::vector<RowClass>& rows, size_t at) {
    size_t i = 0;
    while (rows[i].end <= at) ++i;
    return rows[i];
}
// The stretches of the first `n` positions.
inline std::vector<RowClass> clip(const std::vector<RowClass>& rows, size_t n) {
    std::vector<RowClass> out;
    for (size_t i = 0; i < rows.size() && (out.empty() || out.back().end < n); ++i) {
        out.push_back(rows[i]);
        out.back().end = std::min(out.back().end, n);
    }
    return out;
}

// Where each message of a chat prompt ends in its rows, and its role: what reuse_miss names the message a difference falls in by; empty for a prompt without messages.
struct MessageSpans {
    std::vector<size_t> ends;
    std::vector<std::string> roles;
    // How many of the prompt's rows the conversation's next request begins with (chat::lasting), a text's all; 0 where it asks nothing, as a system prompt sent ahead.
    size_t lasting = std::numeric_limits<size_t>::max();
};

// A history the cache holds, as reuse_miss reads it: its tokens, how far below `n` its row classes agree with the request's, and on a model that keeps a state the furthest state it can be forked at, at or below `n`.
struct HeldHistory {
    const std::vector<uint32_t>* tokens = nullptr;
    std::function<size_t(size_t)> alike;
    std::function<size_t(size_t)> state;
};

// A first admission that reused under half of its prompt: how far the closest held history agrees with it, and what held the reuse below that (docs/SERVER.md, A turn that reuses little).
struct ReuseMiss {
    enum class Limit { tokens, classes, state, room };
    size_t prompt = 0, reused = 0, agreed = 0, at = 0;
    size_t message = 0, messages = 0;   // the message `agreed` falls in, of `messages`; none where messages is 0
    std::string role;
    Limit limit = Limit::tokens;
};

inline const char* limit_name(ReuseMiss::Limit l) {
    switch (l) {
    case ReuseMiss::Limit::tokens: return "tokens";
    case ReuseMiss::Limit::classes: return "classes";
    case ReuseMiss::Limit::state: return "state";
    case ReuseMiss::Limit::room: return "room";
    }
    return "tokens";
}

// The closest of `held` to `tokens`, which reused `reused`, with forks in whole blocks of `block`: each compare stops at the first differing token, and row classes and states are asked of the closest alone.
inline ReuseMiss reuse_miss(const std::vector<uint32_t>& tokens, size_t reused, const std::vector<HeldHistory>& held, size_t block, const MessageSpans& spans) {
    ReuseMiss m;
    m.prompt = tokens.size();
    m.reused = reused;
    const HeldHistory* best = nullptr;
    for (const HeldHistory& h : held) {
        const size_t limit = std::min(tokens.size(), h.tokens->size());
        size_t n = 0;
        while (n < limit && (*h.tokens)[n] == tokens[n]) ++n;
        if (!best || n > m.agreed) {
            best = &h;
            m.agreed = n;
        }
    }
    if (!spans.ends.empty()) {
        m.messages = spans.ends.size();
        m.message = std::min<size_t>((size_t)(std::upper_bound(spans.ends.begin(), spans.ends.end(), m.agreed) - spans.ends.begin()), spans.ends.size() - 1);
        if (m.message < spans.roles.size()) m.role = spans.roles[m.message];
    }
    m.at = m.agreed;
    if (!best || m.agreed < block) return m;
    const size_t alike = best->alike ? best->alike(m.agreed) : m.agreed, whole = alike / block * block;
    if (alike < m.agreed && whole <= reused) {
        m.limit = ReuseMiss::Limit::classes;
        m.at = alike;
        return m;
    }
    if (best->state) {
        const size_t s = best->state(whole);
        if (s <= reused && s < whole) {
            m.limit = ReuseMiss::Limit::state;
            m.at = s;
            return m;
        }
    }
    if (whole > reused) {
        m.limit = ReuseMiss::Limit::room;
        m.at = whole;
    }
    return m;
}

// How a request reserves room: a capped one its history and what it may still generate, an uncapped one `tokens` past its history, and again `tokens` past its next position whenever that position would pass what it holds.
// Admission and growth read the same `tokens`, so the first uncapped request a growth plan pauses always frees a whole step, and a plan never pauses more than one.
struct Growth {
    size_t tokens = 256;
    // The tokens a request reserves as it is admitted, first or on resuming.
    size_t entry(size_t history, bool uncapped, size_t max_tokens, size_t generated) const {
        return history + (uncapped ? tokens : max_tokens - generated);
    }
    // The blocks per pool an uncapped decoding request's growth step adds before a pass, whose cache holds `held` positions under the `need` blocks it has reserved; empty when no step falls due.
    std::vector<size_t> step(const Pools& pools, bool uncapped, bool decoding, size_t held, const std::vector<size_t>& need) const {
        if (!uncapped || !decoding) return {};
        const std::vector<size_t> next = pools.blocks_for(held + 1), to = pools.blocks_for(held + 1 + tokens);
        const auto has = [&](size_t s) { return s < need.size() ? need[s] : 0; };
        bool due = false;
        for (size_t s = 0; s < next.size(); ++s) due = due || next[s] > has(s);
        if (!due) return {};
        std::vector<size_t> more(to.size());
        for (size_t s = 0; s < more.size(); ++s) more[s] = to[s] > has(s) ? to[s] - has(s) : 0;
        return more;
    }
    // Turns at the pool's edge (docs/SERVER.md, turns at the pool's edge): the growth steps a request holds the last room for, so many that a change of turn, `swap_ms`, costs kTurnShare of the turn.
    // A tenth is a constant from the measured turns (at histories of 14k tokens 5 percent doubles a turn and 20 percent shortens none); never under a step, and one where either time is not yet measured.
    static constexpr double kTurnShare = 0.10;
    static size_t turn(double swap_ms, double step_ms) {
        if (!(swap_ms > 0) || !(step_ms > 0)) return 1;
        return (size_t)std::max(1.0, std::ceil(std::min(swap_ms / (kTurnShare * step_ms), 1e6)));
    }
// The time of a change of turn that `turn` takes: the smaller of the one just timed and the one before it, and the one timed where none was before.
// So one slow change does not lengthen the next turn and two in a row do.
    static double change(double before, double timed) { return before > 0 ? std::min(before, timed) : timed; }
    // Whether a request whose step falls due gives its room up instead: it has held the edge for `taken` steps while an uncapped request is paused (`waiting`) that would then fit, and its own history can be kept whole meanwhile (`kept`).
    static bool yields(size_t taken, size_t turn, bool waiting, bool kept) { return waiting && kept && taken >= turn; }
};

// A running request as make_room sees it: its first admission, whether it may be paused (an uncapped one), the blocks its history would keep as a donor once paused, per pool, and whether a pass in flight holds it.
struct Holder {
    uint64_t admission;
    bool uncapped;
    std::vector<size_t> kept;
    bool flying = false;
};

// What make_room takes, in the order it takes it: donors by index, then running requests to pause by index, each with whether the donor its history becomes goes too.
// With `wait` a request to pause is in flight, so the caller takes nothing and plans again at its next room.
struct Taken {
    bool enough = false;
    bool wait = false;
    std::vector<size_t> donors;
    std::vector<std::pair<size_t, bool>> paused;
};

// What dropping the victims of a plan together frees, per pool: asked of the whole set of victims so far, never of one victim alone, since two forks of one prefix free it only together (Model::freed).
using Gain = std::function<std::vector<size_t>(const Taken&)>;

// Who gives up blocks for whom (docs/SERVER.md, room by first admission): for `need` blocks beside `free`, donors go in `order`, the scheduler's ranking, the forked one (`keep`) last or, with `keep_first`, first.
// Only growth (`preempt`) then pauses uncapped requests admitted after `after`, latest first, each giving its headroom and, if still short, its donor; nothing is taken unless the whole is enough.
inline Taken make_room(const std::vector<size_t>& free, const std::vector<size_t>& order, size_t keep, bool keep_first, const std::vector<Holder>& active, uint64_t after, bool preempt,
                       const std::vector<size_t>& need, const Gain& gain) {
    Taken t;
    const auto gained = [&] { return t.donors.empty() && t.paused.empty() ? std::vector<size_t>(need.size()) : gain(t); };
    const auto fits = [&] {
        const std::vector<size_t> g = gained();
        for (size_t s = 0; s < need.size(); ++s)
            if (need[s] > (s < free.size() ? free[s] : 0) + (s < g.size() ? g[s] : 0)) return false;
        return true;
    };
    t.enough = fits();
    std::vector<size_t> victims;
    const bool kept = std::find(order.begin(), order.end(), keep) != order.end();
    if (kept && keep_first) victims.push_back(keep);
    for (size_t d : order)
        if (d != keep) victims.push_back(d);
    if (kept && !keep_first) victims.push_back(keep);
    for (size_t i = 0; i < victims.size() && !t.enough; ++i) {
        t.donors.push_back(victims[i]);
        t.enough = fits();
    }
    if (preempt && !t.enough) {
        std::vector<size_t> later;
        for (size_t i = 0; i < active.size(); ++i)
            if (active[i].uncapped && active[i].admission > after) later.push_back(i);
        std::sort(later.begin(), later.end(), [&](size_t a, size_t b) { return active[a].admission > active[b].admission; });
        for (size_t i = 0; i < later.size() && !t.enough; ++i) {
            const Holder& h = active[later[i]];
            t.paused.push_back({later[i], false});
            t.wait = t.wait || h.flying;
            if ((t.enough = fits()) || std::all_of(h.kept.begin(), h.kept.end(), [](size_t b) { return b == 0; })) continue;
            t.paused.back().second = true;
            t.enough = fits();
        }
    }
    if (!t.enough) return Taken{};
    // A donor that frees nothing beside the other victims goes back, so one whose blocks a fork keeps is not taken for nothing; the order above stands for every other.
    const auto same = [](const std::vector<size_t>& a, const std::vector<size_t>& b) {
        for (size_t s = 0; s < std::max(a.size(), b.size()); ++s)
            if ((s < a.size() ? a[s] : 0) != (s < b.size() ? b[s] : 0)) return false;
        return true;
    };
    for (size_t i = t.donors.size(); i-- > 0;) {
        const std::vector<size_t> with = gained();
        const size_t d = t.donors[i];
        t.donors.erase(t.donors.begin() + (std::ptrdiff_t)i);
        if (!same(gained(), with)) t.donors.insert(t.donors.begin() + (std::ptrdiff_t)i, d);
    }
    return t;
}

// The host tier's default size (Scheduler, --host-cache-bytes): `seqs` histories of `history` bytes, within `cap`, the donors' share of the host budget (infer::host_shares); none where that is unknown.
// `states` bytes come on top for the state slots past one a sequence (state_slots_bytes), within the same cap.
inline size_t host_cache_default(size_t history, size_t seqs, std::optional<size_t> cap, size_t states = 0) {
    if (!cap) return 0;
    if (!history) return 0;
    return seqs > *cap / history ? *cap : history * seqs + std::min(states, *cap - history * seqs);
}

// What the state slots past one a sequence hold in host memory, a state taking `state` bytes; none where there are no more slots than sequences.
inline size_t state_slots_bytes(size_t slots, size_t seqs, size_t state) { return slots > seqs ? (slots - seqs) * state : 0; }

// The states' share of a host tier of `cap` bytes: state_slots_bytes within what the tier holds above `seqs` histories.
inline size_t host_state_share(size_t slots, size_t seqs, size_t state, size_t history, size_t cap) {
    const size_t above = history && seqs > cap / history ? 0 : cap - history * seqs;
    return std::min(above, state_slots_bytes(slots, seqs, state));
}

// The most tokens a history may have for a request to yield the pool's edge (Scheduler::yields keeps a history whole only where `bytes_of(its length)` is within the host tier's `cap`): whole blocks of `bt` up to `limit`, 0 where not one fits.
template <class Bytes>
size_t turn_tokens(size_t cap, size_t bt, size_t limit, Bytes bytes_of) {
    size_t lo = 0, hi = bt ? limit / bt : 0;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo + 1) / 2;
        if (bytes_of(mid * bt) <= cap) lo = mid;
        else hi = mid - 1;
    }
    return lo * bt;
}

// The longest history an idle step takes slabs for (Scheduler::grow_host): whole blocks of `bt` up to `limit`, its copy within `room` bytes and allocating at most `fresh` slabs anew, which `fresh_of` counts device by device.
// Where none is, the shortest history if `least`, the step having taken nothing yet, so a model whose shortest copy needs more slabs than a step takes still grows.
template <class Bytes, class Fresh>
size_t grow_tokens(size_t room, size_t fresh, size_t bt, size_t limit, bool least, Bytes bytes_of, Fresh fresh_of) {
    const size_t n = turn_tokens(room, bt, limit, [&](size_t t) { return fresh_of(t) > fresh ? std::numeric_limits<size_t>::max() : bytes_of(t); });
    return n || !least || !bt || bt > limit || bytes_of(bt) > room ? n : bt;
}

// The start line for a host tier of `cap` bytes that does not hold the longest history, which takes `need` bytes; `tokens` is what turn_tokens gives, 0 where no history fits and so none takes turns.
inline std::string short_tier_line(size_t cap, size_t need, size_t tokens) {
    const std::string sizes = "host memory for evicted prefixes holds " + std::to_string(cap >> 20) + " MiB and the longest history a request may have takes " + std::to_string((need + ((size_t)1 << 20) - 1) >> 20) + " MiB (--host-cache-bytes)";
    if (tokens) return "uncapped requests that fill the pool together take turns only while a request's history is within " + std::to_string(tokens) + " tokens, a longer one keeping the edge until it ends: " + sizes;
    return "uncapped requests that fill the pool together do not take turns, the one that waits waiting for the other's end: " + sizes;
}

// The start line for a model that keeps a state and a server with no checkpoint slot for it: Scheduler::yields refuses every turn then, whatever the host tier holds.
inline std::string no_checkpoint_line() {
    return "uncapped requests that fill the pool together do not take turns, the one that waits waiting for the other's end: the model keeps a state and the server no checkpoint for it (--state-checkpoints)";
}

// What the start line says for a tier of `cap` bytes, `need` the longest history's and `tokens` what turn_tokens gives, on a model that keeps a state or not with `slots` checkpoint slots; empty where every request takes turns.
// The missing checkpoint slot comes first, since it refuses every history before any length is asked.
inline std::string turns_line(size_t cap, size_t need, size_t tokens, bool keeps_state, size_t slots) {
    if (keeps_state && !slots) return no_checkpoint_line();
    return cap && cap >= need ? std::string() : short_tier_line(cap, need, tokens);
}

// A pass slot as the round sees it: whether a pass is in flight in it, its place in formation order, the stages recorded and whether its next stage is being recorded now on its stage's thread.
// It also says whether the pass carries replies and whether the pass before it feeds its ids on the device.
struct Flight {
    bool live = false;
    uint64_t formed = 0;
    size_t ran = 0;
    bool recording = false;
    bool replies = false;
    bool fed = false;
};

// What a round records and retires, by slot, before it makes room and forms passes.
struct Steps {
    std::vector<std::pair<size_t, size_t>> advance;   // (slot, stage), in the order to record them
    std::vector<size_t> retire;                       // oldest first
};

// From the last stage down, each stage records the oldest replies' pass waiting for it, else the oldest pass waiting, chunk passes keeping formation order, and each pass whose last stage an earlier round recorded retires, oldest first.
// A stage recording a chunk pass still takes a replies' pass, which its thread records between the chunk's layer groups, so a reply waits at most the groups queued ahead at each stage (docs/SERVER.md, The round).
inline Steps round_steps(const std::vector<Flight>& slots, size_t stages) {
    Steps st;
    const size_t none = slots.size();
    for (size_t s = stages; s-- > 0;) {
        size_t pick = none;
        bool busy = false, replies_busy = false;
        for (size_t k = 0; k < slots.size(); ++k) {
            if (!slots[k].live || slots[k].ran != s) continue;
            if (slots[k].recording) {
                busy = true;
                replies_busy = replies_busy || slots[k].replies;
            } else if (pick == none || (slots[k].replies != slots[pick].replies ? slots[k].replies : slots[k].formed < slots[pick].formed)) pick = k;
        }
        if (pick != none && (!busy || (!replies_busy && slots[pick].replies))) st.advance.push_back({pick, s});
    }
    const auto older_done = [&](size_t k) {
        return std::any_of(slots.begin(), slots.end(), [&](const Flight& o) { return o.live && o.ran == stages && o.formed < slots[k].formed; });
    };
    for (size_t k = 0; k < slots.size(); ++k)
        if (slots[k].live && slots[k].ran == stages && !(slots[k].fed && older_done(k))) st.retire.push_back(k);
    std::sort(st.retire.begin(), st.retire.end(), [&](size_t a, size_t b) { return slots[a].formed < slots[b].formed; });
    return st;
}

// The most decode entries a new pass takes when `decoders` requests decode, those in flight included, over `passes` passes in flight on `stages` stages: an even share, so every pass carries about as many rows however the requests arrived.
// Only passes that fill the stages share, since then a pass retires every round and a request held back joins the next; with fewer, a request held back could wait for most of a pass, and every ready one goes.
inline size_t decode_share(size_t decoders, size_t passes, size_t stages) { return passes < stages ? decoders : (decoders + passes - 1) / passes; }

// Whether stage s has a Recorder thread with `passes` in flight: a tensor group's, a pipelined split's device stage past the first or, where passes hold rows (`holds`), the first, and a device stage reading its rows.
// Recorded inline, a chunk's stage is whole and unpaced, so a reply or a short prompt behind it waits for all of it, not kQueuedGroups groups (docs/SERVER.md, The round).
inline bool stage_threaded(size_t passes, size_t s, bool grouped, bool pipelined, bool on_host, bool reads, bool holds) {
    return (passes > 1 && (grouped || (pipelined && (s > 0 || holds) && !on_host))) || (!on_host && reads);
}

// Whether a stage with a thread of its own goes to that thread, with `live` passes in flight, the stage's own among them.
// A tensor group's does, since its recording waits on the host for its lookup rows and an unserved member's residual; a single device's only while another pass is in flight, since a pass alone has nothing to overlap with.
inline bool recorded_apart(bool grouped, size_t live) { return grouped || live > 1; }

// Whether a request counts as a prompt for the service rule: before its first token, and while its cache lacks more than its last token, as after a pause.
// Otherwise it is a reply, whether its rows are in a pass in flight or not.
inline bool reads_prompt(size_t generated, size_t cached, size_t history) { return !generated || cached + 1 < history; }

// How long a request waits at most for a restore or a save it needs, until the server has measured the whole path (step 8 of docs/CACHE-PLAN.md): past it the request goes on and computes, or takes the room, said and counted.
// Production read 9.9 GiB back in 10 s; the bound leaves a write of that size its time too.
inline constexpr std::chrono::seconds kWaitBound{15};

// How long nothing may reach the disk before a request stops waiting for a donor's write: longer than the pauses of a disk that then goes on, measured up to 3.8 s.
inline constexpr std::chrono::seconds kStandstill{5};
// The part of a history's cost to wait on a disk that stands still: worth it where the disk goes on, and the conversation comes back, in more than one case of ten.
inline constexpr double kStandstillPart = 0.1;

// That time for a history that takes `recompute_ms` to compute again, never longer than that, and 0 where that is not measured (step 8 of docs/CACHE-PLAN.md).
// At `bytes_per_s`, 0 where unknown, it leaves four chunks of `chunk_bytes` their time, and the last flush of `flush_bytes`, 0 before it, half as long again as writing them.
inline double standstill_ms(double recompute_ms, double bytes_per_s, double chunk_bytes, double flush_bytes) {
    if (recompute_ms <= 0) return 0;
    double ms = std::max(1000.0 * (double)kStandstill.count(), kStandstillPart * recompute_ms);
    if (bytes_per_s > 0) ms = std::max(ms, 1000.0 * std::max(4.0 * chunk_bytes, 1.5 * flush_bytes) / bytes_per_s);
    return std::min(ms, recompute_ms);
}

// When a request's wait for a restore or a save ends, in ms from its begin: at `constant_ms`, and never later than computing the rows again takes where that is measured.
// For a donor's write the store last moved at `moved_ms`: one in flight has `still_ms` from then, and one not yet begun the longer of that and the constant, from the wait's begin at the least.
inline double room_wait_ms(double constant_ms, double recompute_ms, bool in_flight = false, double moved_ms = 0, double still_ms = 0) {
    if (recompute_ms <= 0) return constant_ms;
    return std::min(in_flight ? moved_ms + still_ms : std::max(0.0, moved_ms) + std::max(constant_ms, still_ms), recompute_ms);
}

// The most that computing the awaited donor's rows again took while a request waits, which caps the wait: files that land leave less to compute and never lower that cap, and another donor starts anew.
struct AwaitedCost {
    uint64_t donor = 0;   // 0 for room alone
    double ms = 0;
    double most(uint64_t d, double cost) {
        ms = d == donor ? std::max(ms, cost) : cost;
        donor = d;
        return ms;
    }
};

// A write in flight gives its own rate once it has run a second or written 256 MiB, so a server's first write is not left to the start's probe; 0 before that.
inline double in_flight_rate(uint64_t bytes, double seconds) {
    if (seconds <= 0 || (seconds < 1.0 && bytes < (uint64_t(256) << 20))) return 0;
    return (double)bytes / seconds;
}

// What a measured cost a row keeps of its old value at each new measurement, a forgetting mean (forget); spec::PassTimes weighs its passes by spec::kForget.
inline constexpr double kCostKeep = 0.75;
inline double forget(double old, double now) { return old > 0 ? kCostKeep * old + (1 - kCostKeep) * now : now; }

// The time a segment of a turn-end write may take beside prompts (Cache::flush_one), 50 ms, and the step a prompt's slices are measured and cut in (PriceTable).
inline constexpr double kPieceMs = 50;
inline constexpr size_t kPieceStep = 16;
using infer::depth_band;
using infer::kBandTokens;

// A pass's work at a stage as the price table keys it: its rows of extent 1 (decode entries, verifies and a resume's recomputed tokens) with the band of the deepest, and each prompt slice by its row class, band and rows.
// A pass that verifies drafts costs what no plain pass of as many rows does, so it is priced in bands of its own, this far past its depth's (PassWork::decode_key).
inline constexpr size_t kVerifyBands = 64;
// Beside a held prompt pass the same rows pull more experts, so those passes have bands of their own too, for plain and for verifying ones.
inline constexpr size_t kBesideBands = 2 * kVerifyBands;

struct PassWork {
    struct Chunk {
        size_t cls = 0, band = 0, rows = 0;
    };
    size_t decode_rows = 0, decode_band = 0;
    bool verifies = false;   // some decode entry carries drafts
    bool beside = false;     // let in beside a held prompt pass
    std::vector<Chunk> chunks;
    void decode(size_t rows, size_t depth) {
        decode_rows += rows;
        decode_band = std::max(decode_band, depth_band(depth));
    }
    size_t decode_key() const { return decode_band + (verifies ? kVerifyBands : 0) + (beside ? kBesideBands : 0); }
    void chunk(size_t cls, size_t rows, size_t depth) { chunks.push_back({cls, depth_band(depth), rows}); }
    size_t chunk_rows() const {
        return std::accumulate(chunks.begin(), chunks.end(), size_t(0), [](size_t n, const Chunk& c) { return n + c.rows; });
    }
};

// The decode passes of a band a decode cell stays fresh for after its last measure, spec::kForget's horizon (docs/SERVER.md, The price table).
inline constexpr uint64_t kPriceHorizon = (uint64_t)(1.0 / (1.0 - infer::spec::kForget) + 0.5);

// A slice's price for the service rule's layout (pipeline_layout), 0 while unpriced, and whether it stands: a size measured fewer than kSliceTries times is read again before its price refuses it.
struct SlicePrice {
    double ms = 0;
    bool stands = true;
    explicit SlicePrice(double v = 0, bool s = true) : ms(v), stands(s) {}
};
// The passes that price a slice's size at first, by the least of them: the first pays one-time costs, such as experts pulled cold.
inline constexpr uint64_t kSliceTries = 3;

// A stage's measured prices (docs/SERVER.md, The price table): a pass of decode rows alone by its band and rows, and a pass of one prompt slice alone by the slice's row class, band and rows in steps of kPieceStep.
// A cell keeps a forgetting mean, which predicts, and its last measure, which the slice search reads so that an overrun acts at once; a decode cell also keeps its band's pass count at that measure.
struct PriceTable {
    struct Cell {
        double ms = 0, last_ms = 0;
        uint64_t samples = 0, at = 0;   // at: the decode passes at its last measure, its band's for a decode cell and all of them for a ride
        bool held = false;   // a decode cell's last measure waits for the next to price it
    };
    std::map<std::pair<size_t, size_t>, Cell> decode;              // by (band, rows)
    std::map<size_t, uint64_t> decode_passes;                      // by depth band, the decode passes it measured of either kind, so a plain width ages while every pass verifies
    uint64_t replies = 0;                                          // the decode passes of every band, by which a ride ages (take_aged_rides)
    using Slices = std::map<std::tuple<size_t, size_t, size_t>, Cell>;   // by (class, band, rows in steps)
    Slices chunks;                                                 // slices read as passes of their own
    Slices rides;                                                  // slices beside decode rows, what the pass took past those rows' price
    std::map<size_t, Cell> prompts;                                // by rows in steps, the passes of prompt rows alone that no other pass was let into, their slices together
    static size_t step_of(size_t rows) { return (rows + kPieceStep - 1) / kPieceStep * kPieceStep; }

    // A measured stage time: a pass of decode rows alone prices its decode cell and one slice alone its slice's; a pass of several parts prices nothing, which says so.
    bool observe(const PassWork& w, double ms) {
        if (!(ms >= 0)) return false;
        Cell* c = nullptr;
        const bool rows_alone = w.chunks.empty() && w.decode_rows;
        bool aged = false;
        if (rows_alone) {
            uint64_t& n = decode_passes[w.decode_band];
            c = &decode[{w.decode_key(), w.decode_rows}];
            aged = c->ms > 0 && !fresh(n, c->at);
            ++n;
            ++replies;
            if (!aged) c->at = n;
        } else if (w.chunks.size() == 1) {
            // A slice beside decode rows already priced takes what remains, in a cell of its own: the pass's fixed cost is the decode rows', so a ride is far cheaper than the same rows alone.
            const double d = w.decode_rows ? decode_ms(w.decode_key(), w.decode_rows) : 0;
            if (w.decode_rows && !(d > 0 && ms > d)) return false;
            ms -= d;
            c = &(w.decode_rows ? rides : chunks)[{w.chunks[0].cls, w.chunks[0].band, step_of(w.chunks[0].rows)}];
            if (w.decode_rows) c->at = replies;
        }
        if (!c) return false;
        // A decode cell's first measure pays its width's one-time costs, such as kernel builds made on first use (vulkan_dispatch.hpp), so its price starts at the lesser of the next two, as an aged cell's starts again.
        // One stalled measure would price its width out, and a width priced out is not measured again until it ages (docs/SERVER.md, The price table).
        if (rows_alone && c->samples && (aged || !(c->ms > 0))) {
            if (c->held) c->ms = std::min(c->last_ms, ms), c->at = decode_passes[w.decode_band];
            c->held = !c->held;
        } else if (!rows_alone && c->samples && c->samples < kSliceTries) {
            c->ms = std::min(c->ms, ms);
        } else if (c->samples || !rows_alone) {
            // A decode measure past spec::kOutlier times its cell's mean, a stall such as a 273 ms pass among 17 ms ones, moves the mean as kOutlier times it would; its last measure keeps it.
            c->ms = forget(c->ms, rows_alone ? std::min(ms, infer::spec::kOutlier * c->ms) : ms);
        }
        c->last_ms = ms;
        ++c->samples;
        return true;
    }
    // Decode rows' price: their cell, else the nearest priced rows above in their band, else below; 0 where none is.
    // A band not yet priced takes the nearest band below, so a reply crossing into a deeper band is still priced, and a kind of pass not yet priced takes another's, so replies that verify in every pass still price the chunks beside them.
    double decode_ms(size_t band, size_t rows) const {
        for (const size_t kind : {band, band ^ kBesideBands, band ^ kVerifyBands, band ^ kBesideBands ^ kVerifyBands})
            if (const double ms = kind_ms(kind, rows); ms > 0) return ms;
        return 0;
    }
    // The price of that cell alone, 0 where it has none.
    double cell_ms(size_t band, size_t rows) const {
        const auto it = decode.find({band, rows});
        return it != decode.end() ? it->second.ms : 0;
    }
    // decode_ms among the bands of one kind of pass: plain or verifying, alone or beside a held one.
    double kind_ms(size_t band, size_t rows) const {
        for (size_t b = band + 1, least = band / kVerifyBands * kVerifyBands; b-- > least;) {
            const auto first = decode.lower_bound({b, 0}), end = decode.lower_bound({b + 1, 0});
            const auto at = decode.lower_bound({b, rows});
            for (auto it = at; it != end; ++it)
                if (it->second.ms > 0) return it->second.ms;
            for (auto it = at; it != first;)
                if ((--it)->second.ms > 0) return it->second.ms;
        }
        return 0;
    }
    // Whether a decode cell last measured at its band's pass `at` is fresh, `newest` being the band's passes: measured within kPriceHorizon of them.
    static bool fresh(uint64_t newest, uint64_t at) { return newest - at < kPriceHorizon; }
    uint64_t band_passes(size_t band) const {
        const auto it = decode_passes.find(band % kVerifyBands);
        return it != decode_passes.end() ? it->second : 0;
    }
    // Whether `rows` decode rows in band `band` are aged: not measured within kPriceHorizon of the band's newest measure, never measured counting from the band's first.
    bool decode_aged(size_t band, size_t rows) const {
        const auto it = decode.find({band, rows});
        return !fresh(band_passes(band), it != decode.end() ? it->second.at : 0);
    }
    // Decode rows' prices in band `band` for 0 to `most` rows, for the depth rule (Scheduler::propose): each fresh cell, between two the line through them, past the widest a rising slope of the band's, and none above a fresh wider cell.
    // An aged cell is priced as a width not measured, so the rule may take it and measure it again (docs/SERVER.md, The price table).
    std::vector<double> decode_curve(size_t band, size_t most) const {
        std::vector<double> out(most + 1, 0.0);
        std::vector<std::pair<size_t, double>> priced;
        const uint64_t newest = band_passes(band);
        for (auto it = decode.lower_bound({band, 1}); it != decode.end() && it->first.first == band; ++it)
            if (it->second.ms > 0 && fresh(newest, it->second.at)) priced.push_back({it->first.second, it->second.ms});
        // Past the widest fresh cell: the two widest's slope, else the narrowest to widest's; with neither rising those widths fall to the line.
        const auto slope = [&](size_t a, size_t b) { return (priced[b].second - priced[a].second) / double(priced[b].first - priced[a].first); };
        double past = 0;
        if (priced.size() >= 2) {
            past = slope(priced.size() - 2, priced.size() - 1);
            if (!(past > 0)) past = slope(0, priced.size() - 1);
        }
        size_t hi = 0;
        for (size_t r = 1; r <= most; ++r) {
            while (hi < priced.size() && priced[hi].first < r) ++hi;
            if (hi == priced.size()) {
                if (!(past > 0)) break;
                out[r] = priced.back().second + past * double(r - priced.back().first);
                continue;
            }
            if (priced[hi].first == r) out[r] = priced[hi].second;
            else if (hi > 0) {
                const auto& [l, lo_ms] = priced[hi - 1];
                out[r] = lo_ms + (priced[hi].second - lo_ms) * double(r - l) / double(priced[hi].first - l);
            }
        }
        double cheapest = std::numeric_limits<double>::infinity();
        for (size_t r = most, j = priced.size(); r >= 1; --r) {
            while (j > 0 && priced[j - 1].first > r) cheapest = std::min(cheapest, priced[--j].second);
            out[r] = std::min(out[r], cheapest);
        }
        return out;
    }
    // Takes out the rides of a class and band not measured within kPriceHorizon decode passes, for quick_price.
    // A ride the quick rule refuses is not measured, so only the replies' passes since can end a price that slow passes left.
    Slices take_aged_rides(size_t cls, size_t band) {
        Slices aged;
        for (auto it = rides.lower_bound({cls, band, 0}), end = rides.lower_bound({cls, band + 1, 0}); it != end;) {
            const auto at = it++;
            if (!fresh(replies, at->second.at)) aged.insert(rides.extract(at));
        }
        return aged;
    }
    // A ride's price for the quick rule (quick_prompt), by the rides of its class and band, or by its slices read alone while none rode, which cost more.
    // Rows past the largest ride are priced from it (ride_by), rows below the smallest at that ride's whole price.
    double slice_ms(const PassWork::Chunk& c, size_t& step, double& least) const {
        const double ms = slice_ms(rides, c, step, least);
        if (ms > 0) return ms;
        return least > 0 ? ride_by(c).ms : slice_ms(chunks, c, step, least);
    }
    // A slice's price by `cells`: its cell or the nearest measured above, else a line through the two largest measured below.
    // 0 where neither is measured, with `step` then the rows to read next to learn it, twice the largest measured below, at least kPieceStep, and `least` that one's price, which more rows do not go below.
    static double slice_ms(const Slices& cells, const PassWork::Chunk& c, size_t& step, double& least) {
        const size_t rows = step_of(c.rows);
        const auto same = [&](const auto& key) { return std::get<0>(key) == c.cls && std::get<1>(key) == c.band; };
        step = kPieceStep;
        least = 0;
        const auto it = cells.lower_bound({c.cls, c.band, rows});
        if (it != cells.end() && same(it->first)) return it->second.ms;
        if (it == cells.begin() || !same(std::prev(it)->first)) return 0;
        const auto hi = std::prev(it);
        step = 2 * std::get<2>(hi->first);
        least = hi->second.ms;
        if (hi == cells.begin() || !same(std::prev(hi)->first)) return 0;
        const auto lo = std::prev(hi);
        const double r1 = (double)std::get<2>(lo->first), r2 = (double)std::get<2>(hi->first);
        const double slope = std::max(0.0, (hi->second.ms - lo->second.ms) / (r2 - r1));
        return hi->second.ms + slope * ((double)rows - r2);
    }
    // A slice's price for the service rule's layout (pipeline_layout): its own cell, else the class's cost line at its band (chunk_line), else 0 while not yet priced; never a larger slice's price.
    // `riding` says it goes beside decode rows, priced by the rides (ride_by where its size has none), and by the slices alone only while none rode in its class and band: their fixed cost would keep a larger ride from ever being tried.
    SlicePrice layout_ms(const PassWork::Chunk& c, bool riding = false) const {
        const Slices& cells = riding ? rides : chunks;
        const auto it = cells.find({c.cls, c.band, step_of(c.rows)});
        if (it != cells.end()) return SlicePrice{it->second.ms, it->second.samples >= kSliceTries};
        const auto line = slice_line(cells, c.cls, c.band);
        const double ms = line ? std::max(0.0, line->at(c.rows)) : 0.0;
        if (ms > 0 || !riding) return SlicePrice{ms};
        return nearest_ride(c) == rides.end() ? layout_ms(c) : ride_by(c);
    }
    // The ride of a slice's class and band nearest to its rows, the largest at or below them, else the smallest above; the end where none rode.
    Slices::const_iterator nearest_ride(const PassWork::Chunk& c) const {
        const auto same = [&](auto it) { return std::get<0>(it->first) == c.cls && std::get<1>(it->first) == c.band; };
        const auto above = rides.upper_bound({c.cls, c.band, step_of(c.rows)});
        if (above != rides.begin() && same(std::prev(above))) return std::prev(above);
        return above != rides.end() && same(above) ? above : rides.end();
    }
    // A ride's price by the nearest one that rode and the difference of their rows on the cost line of the slices alone (chunk_line), in which the line's fixed cost cancels; 0 without a line.
    // It stands, as a price by a line does, so a size past the budget is not read beside a reply only to learn its price.
    SlicePrice ride_by(const PassWork::Chunk& c) const {
        const auto rode = nearest_ride(c);
        const auto line = chunk_line(c.cls, c.band);
        if (rode == rides.end() || !line) return SlicePrice{};
        return SlicePrice{std::max(0.0, rode->second.ms + line->at(c.rows) - line->at(std::get<2>(rode->first)))};
    }
    // A slice's price by its cell, the nearest above or the largest below scaled to its rows: `riding` by the rides first, else by the slices alone first, the other where those have none.
    double chunk_ms(const PassWork::Chunk& c, bool riding = false) const {
        const double ms = chunk_ms(riding ? rides : chunks, c);
        return ms > 0 ? ms : chunk_ms(riding ? chunks : rides, c);
    }
    static double chunk_ms(const Slices& cells, const PassWork::Chunk& c) {
        const size_t rows = step_of(c.rows);
        const auto same = [&](const auto& key) { return std::get<0>(key) == c.cls && std::get<1>(key) == c.band; };
        const auto it = cells.lower_bound({c.cls, c.band, rows});
        if (it != cells.end() && same(it->first)) return it->second.ms;
        if (it != cells.begin() && same(std::prev(it)->first)) return std::prev(it)->second.ms * (double)rows / (double)std::get<2>(std::prev(it)->first);
        return 0;
    }
    // A pass's predicted stage time: its decode rows' price and each slice's, as a ride beside decode rows, so a pass of several slices is priced high by their fixed costs; 0 where a part has no price yet.
    double predict(const PassWork& w) const {
        double ms = 0;
        if (w.decode_rows) {
            const double d = decode_ms(w.decode_key(), w.decode_rows);
            if (d <= 0) return 0;
            ms += d;
        }
        for (const PassWork::Chunk& c : w.chunks) {
            const double x = chunk_ms(c, w.decode_rows > 0);
            if (x <= 0) return 0;
            ms += x;
        }
        return ms;
    }
    void observe_prompts(size_t rows, double ms) {
        if (!(ms > 0)) return;
        Cell& c = prompts[step_of(rows)];
        c.ms = forget(c.ms, ms);
        c.last_ms = ms;
        ++c.samples;
    }
    // The cost line of a pass of prompt rows alone, with the least fixed cost any size measured leaves at the fitted cost a row; none before one size is twice another, whose times would differ by noise.
    std::optional<infer::StageLine> prompts_line() const {
        if (prompts.empty() || prompts.rbegin()->first < 2 * prompts.begin()->first) return std::nullopt;
        std::vector<infer::LinePoint> points;
        for (const auto& [rows, c] : prompts) points.push_back({(double)rows, c.ms, (double)c.samples});
        auto line = infer::fit_line(points);
        if (!line) return std::nullopt;
        for (const auto& p : points) line->fixed_ms = std::min(line->fixed_ms, p.ms - line->row_ms * p.rows);
        return line->fixed_ms > 0 ? line : std::nullopt;
    }
    // The cost line of class `cls`'s slices read alone in band `band` (slice_line), which prices a split's slices.
    std::optional<infer::StageLine> chunk_line(size_t cls, size_t band) const { return slice_line(chunks, cls, band); }
    // The cost line of `cells` of class `cls` in band `band`, the least-squares line through its measured cells weighted by their measures (infer::fit_line), else the nearest band below's; none before two sizes are measured.
    static std::optional<infer::StageLine> slice_line(const Slices& cells, size_t cls, size_t band) {
        for (size_t b = band + 1; b-- > 0;) {
            std::vector<infer::LinePoint> points;
            for (auto it = cells.lower_bound({cls, b, 0}); it != cells.end() && std::get<0>(it->first) == cls && std::get<1>(it->first) == b; ++it)
                points.push_back({(double)std::get<2>(it->first), it->second.ms, (double)it->second.samples});
            if (const auto line = infer::fit_line(points)) return line;
        }
        return std::nullopt;
    }
};

// The reply rate the service rule aims for while prompt work waits, a product objective and not a guaranteed rate (docs/SERVER.md, The service rule).
inline constexpr double kReplyTokensPerSecond = 8;
// The longest a reply's steps may lie apart while prompt work waits, however many tokens a step brings, so a drafting reply is delivered without long pauses; a reader's property, not the hardware's.
inline constexpr double kMaxStepGapMs = 500;
// The same bound for an arrival that has not come, on a split that is not pipelined: every slice there pays the host stage's fixed cost again.
inline constexpr double kArrivalGapMs = 2 * kMaxStepGapMs;
// The replies' share while they and a prompt both always wait, the prompt having the rest: of their own rate in a layout's gap longer than the objective's, and of the device within a stage they are let into (docs/SERVER.md, The service rule).
inline constexpr double kReplyShare = 0.5;
// A pass in flight as a prompt's next slice queues behind it (next_slice): the first stage it has not recorded, and the request's own slice by its start and rows, or another pass by its formation price a stage (0 where unpriced).
struct InFlight {
    size_t ran = 0;
    bool own = false;
    size_t from = 0, rows = 0;
    std::vector<double> predicted;
};
// Whether a prompt's next slice is held to kMaxStepGapMs: while an arrival would be admitted at once, or an admitted prompt yet to read a slice has fewer rows left (`newcomer_rows`, SIZE_MAX without one) than min(left, ubatch).
// A reply's bound is the service rule's chunk (service_layout), not this cap (docs/SERVER.md, The service rule).
inline bool slice_capped(bool admission_open, size_t newcomer_rows, size_t left, size_t ubatch) { return admission_open || newcomer_rows < std::min(left, ubatch); }
// A prompt's next slice on a split (infer::prompt_slice): the fastest equal cut after the passes in flight, at most `gap_ms` more at the last stage when `capped` (slice_capped) and every pass in flight is priced.
// Uncapped beside other ready prompts (`others_ready`), or not alone without a line for every stage, it is a ubatch; `streamed` is the model's Model::streams_experts (docs/src/model-slicing.md).
template <class Lines>
size_t next_slice(size_t at, size_t left, size_t stages, const Lines& lines, size_t ubatch, const std::vector<InFlight>& flying, bool alone, bool capped, bool others_ready, double gap_ms = kMaxStepGapMs,
                  bool streamed = false) {
    if (stages < 2 || (!capped && others_ready) || (!alone && lines(depth_band(at + left / 2)).size() != stages)) return std::min(left, ubatch);
    std::vector<double> backlog(stages, 0.0);
    double cap = capped ? gap_ms : std::numeric_limits<double>::infinity();
    for (const InFlight& f : flying) {
        if (f.own) {
            const auto l = lines(depth_band(f.from));
            if (l.size() == stages) infer::pipeline_add(backlog, l, f.rows, f.ran);
        } else if (f.predicted.size() == stages && std::all_of(f.predicted.begin() + (std::ptrdiff_t)std::min(f.ran, stages), f.predicted.end(), [](double ms) { return ms > 0; })) {
            infer::pipeline_run(backlog, f.predicted, f.ran);
        } else {
            cap = std::numeric_limits<double>::infinity();
        }
    }
    return infer::prompt_slice(at, left, stages, lines, ubatch, backlog, cap, streamed);
}
// A reply's tokens a step over its last kSteps steps, a verify's kept drafts and its pick or one decoded token; 1 until it has that many, so one lucky verify cannot widen the gap.
class StepTokens {
public:
    static constexpr size_t kSteps = 8;
    void add(size_t tokens) {
        sum_ += tokens - last_[at_];
        last_[at_] = tokens;
        at_ = (at_ + 1) % kSteps;
        seen_ += seen_ < kSteps;
    }
    double mean() const { return seen_ < kSteps ? 1.0 : std::max(1.0, (double)sum_ / (double)kSteps); }

private:
    std::array<size_t, kSteps> last_{};
    size_t sum_ = 0, at_ = 0, seen_ = 0;
};
// The objective's gap between a reply's steps while replies and prompt work both wait: the largest that keeps every reply at kReplyTokensPerSecond, from the fewest tokens a step among them, at most kMaxStepGapMs.
struct StepGap {
    double ms = 0;
    bool capped = false;
};
inline StepGap step_gap(double fewest_tokens_per_step, double rate = kReplyTokensPerSecond) {
    const double by_tokens = 1000.0 * fewest_tokens_per_step / rate;
    return {std::min(by_tokens, kMaxStepGapMs), by_tokens > kMaxStepGapMs};
}
// The gap that leaves the replies kReplyShare of their own rate, from the lap of theirs that a prompt stretches: it follows the measured price however slow the machine is.
inline double share_gap(double replies_ms) { return replies_ms / kReplyShare; }
// The share of a stage's device with which replies of `pass_ms` a pass there and `lap_ms` a lap take a step every `gap_ms`, at most kReplyShare.
inline double gap_share(double gap_ms, double lap_ms, double pass_ms) { return pass_ms > 0 && gap_ms > lap_ms ? std::min(kReplyShare, pass_ms / (gap_ms - lap_ms + pass_ms)) : kReplyShare; }
// The least share of a stage's device a held prompt pass keeps from the replies let in, however many they are or slow beside it.
inline constexpr double kPromptShare = 0.25;
// The share of a stage's device that gives replies kReplyShare of their own rate beside a held pass, from a pass's price alone and beside it; kReplyShare of the device while either has none.
inline double rate_share(double alone_ms, double beside_ms) { return alone_ms > 0 && beside_ms > alone_ms ? std::min(1 - kPromptShare, kReplyShare * beside_ms / alone_ms) : kReplyShare; }
// The time the replies are owed alone for chunks that leave them less than their gap allows, `owes` ms for each ms of a chunk (Layout::owes; docs/SERVER.md, The service rule).
// A chunk owes by its own price and each replies' pass, the one it rode and those after it, pays its own, so a short chunk is not followed by a long one's passes and a verify pays for the plain passes it is as long as.
class ReplyDebt {
public:
    // What was too little for a pass carries over, so one short chunk after another leaves the replies their half too.
    void chunk(double chunk_ms, double replies_ms, double owes) { owed_ms_ = std::max(0.0, owed_ms_ + owes * chunk_ms - replies_ms); }
    void paid(double replies_ms) { owed_ms_ = std::max(0.0, owed_ms_ - replies_ms); }
    void clear() { owed_ms_ = 0; }
    // Whether the replies go alone once more: half a pass of `replies_ms` or more is still owed.
    bool due(double replies_ms) const { return replies_ms > 0 && owed_ms_ >= replies_ms / 2; }

private:
    double owed_ms_ = 0;
};
// The pieces of an image's encode a replies' pass meets: as many as the chunk budget holds at the measured time of a piece, and one at least, or one before both are known.
inline size_t encode_pieces(double budget_ms, double piece_ms) {
    if (!(budget_ms < std::numeric_limits<double>::infinity()) || !(piece_ms > 0)) return 1;
    return std::max<size_t>(1, (size_t)(budget_ms / piece_ms));
}
// How long a ready prompt goes without rows at most before it reads first, the bound of least-remaining-first (Share::wait_ms) the replays chose (docs/SERVER.md, Prompt shares).
inline constexpr double kPromptWaitMs = 10000;
// Whether a prompt is quick while the reply objective is unmet: its whole remaining cost and the replies-only pass fit within the step gap's cap by the measured prices.
// A quick prompt runs whole in a pass shared with the replies, at most every other replies' pass, shortest first, so a newcomer never waits the wait bound and no reply step lies further apart than the cap.
inline bool quick_prompt(double remaining_ms, double replies_ms) { return remaining_ms > 0 && remaining_ms + replies_ms <= kMaxStepGapMs; }
// The passes a round keeps in flight of the `slots` reserved: one a stage, with the replies' `replies` passes beside them while prompt rows overlap; past the last chunk, running replies get one place beside the `chunks` in flight.
// So a reply's step meets one chunk at every stage, as the layout plans, and past the last chunk a replies' pass need not wait for a chunk's to retire (docs/SERVER.md, The service rule).
inline size_t passes_in_flight(size_t slots, size_t stages, bool overlap, size_t replies, size_t chunks) {
    const size_t S = std::max<size_t>(1, stages);
    return std::min(slots, overlap ? S + replies : replies ? std::max(S, chunks + 1) : S);
}
// Whether prompt work forms its pass before the replies form their next: `since` replies' passes were formed after its last one, more than a lap of their `packed`, and fewer than a chunk a stage are in flight of the `limit` passes.
inline bool prompt_due(size_t since, size_t packed, size_t chunks, size_t limit) { return packed && since > packed && chunks + packed < limit; }
// Whether the replies' pass forms before the prompt work that waits, with `replying` of their `packed` passes in flight: while they are owed time also before a prompt that is due.
inline bool replies_first(bool due, bool owed, size_t replying, size_t packed) { return (owed || !due) && replying < packed; }
// Replies while prompt work waits go in as few passes as the decode kernels' columns hold them, leaving prompt work a slot of `slots`, and in the one pass where there is one.
inline size_t packed_passes(size_t decoders, size_t columns, size_t slots) {
    if (!decoders) return 0;
    const size_t n = columns ? (decoders + columns - 1) / columns : decoders;
    return slots > 1 ? std::min(n, slots - 1) : 1;
}
// The passes a prompt that joins a held one takes at most (Scheduler::joins).
inline constexpr size_t kJoinPasses = 2;
// The share of a pass's fixed cost its prompts may have lost to stops for one more to be chosen (enter).
inline constexpr double kStopLoss = 1;
// A held prompts' pass and the prompts that came since and wait behind it, for enter.
struct EnterAsk {
    size_t ahead = 0, ahead_rows = 0;     // the requests whose prompts end in the pass, and the rows its members had to read as it formed
    size_t more = 0;                      // those it reads a slice of, whose first tokens it holds back as much; no job, since nobody waits for one
    std::vector<size_t> behind;           // the rows of each prompt that waits, fewest first
    double lost_ms = 0;                   // the pass's age and the most a member lost to passes stopped before
    double now = 1, then = 1;             // how much longer than alone a prompts' pass takes beside the replies running now, and beside those and the pass's own once it has ended
    size_t running = 0, replying = 0;     // those replies running now, and the pass's own
    size_t rows = 0;                      // the pass's rows
    std::vector<double> left;             // the share of each stage's layers it has yet to record
    double left_rows = 0;                 // its rows by the share of the whole model's layers it has yet to record
    size_t room = 0;                      // the rows of a pass that joins it, 0 where none may
    double share = kReplyShare;           // of the device, what the passes let in get (Scheduler::beside_share)
    std::function<double(size_t)> picked; // the share of a layer's experts that many rows pick
    bool ends = false;                    // whether it may end for them: the only pass in flight, at its first stage, and the next one holds all the rows
};
// What the prompts that wait do: the pass ends and all are read in one, or the first `joins` of them join it and the others wait.
// With it what each choice costs (enter_cost, both ends in sum), infinite where it is not allowed.
struct Enter {
    bool stop = false;
    size_t joins = 0;
    double wait_cost = 0, join_cost = std::numeric_limits<double>::infinity(), stop_cost = std::numeric_limits<double>::infinity();
};
// The rows `rows` rows count for in passes of a.room that join: each pass pulls its experts anew, so it counts as a full one by the share of a layer's experts it picks, and its own rows at least.
inline double joined_rows(const EnterAsk& a, size_t rows) {
    double own = 0;
    for (size_t n = 0; rows; rows -= n) n = std::min(rows, a.room), own += std::max(double(n), double(a.room) * a.picked(n));
    return own;
}
// What all those requests wait for in sum by each stage's cost line, in ms, or in rows where no pass is priced (docs/SERVER.md, The service rule).
// Replies that `outlast` the prompts that wait each lose the device's time in them.
inline double enter_cost(const EnterAsk& a, const std::vector<infer::StageLine>& stages, bool stop, size_t joins, bool outlast) {
    double fixed = 0, row = stages.empty() ? 1 : 0, first = stages.empty() ? a.left_rows : 0, later = 0;   // `first` and `later` are what the pass still takes at the first stage, where the others start, and after it
    for (size_t s = 0; s < stages.size(); ++s) {
        fixed += stages[s].fixed_ms, row += stages[s].row_ms;
        (s ? later : first) += a.left[s] * (stages[s].fixed_ms + stages[s].row_ms * double(a.rows));
    }
    const double slow = outlast ? a.then : a.now, ahead = double(a.ahead + a.more), running = outlast ? double(a.running) : 0, replies = outlast ? double(a.running + a.replying) : 0;
    size_t rest = std::accumulate(a.behind.begin(), a.behind.end(), size_t(0));
    if (stop) return (ahead + double(a.behind.size())) * a.now * (fixed + row * double(a.ahead_rows + rest)) + running * (a.lost_ms / a.now + row * double(rest));
    // The rows that join share their passes, so each prompt ends with those before it; with no reply running they hold back all that the pass does.
    double joined = 0, sum = 0;
    for (size_t i = 0, rows = 0; i < joins; ++i) {
        rows += a.behind[i], rest -= a.behind[i];
        joined = fixed * double((rows + a.room - 1) / a.room) + row * joined_rows(a, rows);
        sum += std::min(joined / a.share, a.now * (first + later) + slow * joined);
    }
    const double held = a.running ? 0 : joined, others = double(a.behind.size() - joins), own = others > 0 ? fixed + row * double(rest) : 0;
    return ahead * (a.now * (first + later) + held) + sum + others * (a.now * first + held + slow * own) + running * joined + replies * own;
}
// The choice that costs least, on a tie to wait, then to join, then to stop; both ends count alike, since how long a reply will be is not known.
// A prompt joins only where it ends before the pass does, and a pass ends only while its prompts have lost less than its fixed cost (kStopLoss), so prompts that keep coming hold one back for no longer than that and a layer.
inline Enter enter(const EnterAsk& a, const std::vector<infer::StageLine>& stages) {
    const auto cost = [&](bool stop, size_t joins) { return enter_cost(a, stages, stop, joins, true) + enter_cost(a, stages, stop, joins, false); };
    Enter e;
    double least = e.wait_cost = cost(false, 0);
    for (size_t n = 1; n <= a.behind.size() && a.room && a.behind[n - 1] <= kJoinPasses * a.room && a.left_rows > joined_rows(a, a.behind[n - 1]) / a.share; ++n) {
        const double joined = cost(false, n);
        e.join_cost = std::min(e.join_cost, joined);
        if (joined >= least) break;
        least = joined, e.joins = n;
    }
    if (!a.ends || !a.ahead || a.behind.empty() || stages.empty() || a.lost_ms >= kStopLoss * stages.front().fixed_ms) return e;
    e.stop_cost = cost(true, 0);
    if (e.stop_cost < least) e.stop = true, e.joins = 0;
    return e;
}
// How many times a reply's own prompt another may be for the reply to wait as long for both read together (Scheduler::beside_share).
inline constexpr size_t kTogetherPrompts = 2;
// The replies each of those passes takes.
inline size_t packed_share(size_t decoders, size_t passes) { return passes ? (decoders + passes - 1) / passes : decoders; }

// The passes of a round while replies and prompt work both wait (docs/SERVER.md, The service rule): the replies' passes, the chunk passes beside them, a chunk's stage time and its rows, and whether its lap is within the gap.
struct Layout {
    size_t passes = 0, chunks = 0, rows = 0;
    double budget_ms = 0;
    double wait_ms = 0;   // a reply's wait at each stage, which a paced chunk's stage keeps queued within (infer::stage_wait_ms)
    bool met = false;
    double gap_ms = 0;    // the gap it was priced within
    double step_ms = 0;   // a reply's step beside the chunks
    double row_ms = 0;    // the round's time a prompt row takes, the replies' passes between the chunks included, one chunk done at every stage's turn
    bool shared = false;  // that gap is the reply share's, which is longer than the objective's (service_layout)
    double owes = 0;      // the replies' time alone each ms of a chunk is followed by, so that their steps keep the gap on average; 0 where every step is within it (ReplyDebt)
};
// The lap of `passes` replies' passes with no chunk beside them, each `d` at the stages: a pass's own way through them, or the slowest stage's work where that is longer.
inline double replies_lap(const std::vector<double>& d, size_t passes) {
    double own = 0, slowest = 0;
    for (double ms : d) own += ms, slowest = std::max(slowest, ms);
    return std::max(own, (double)passes * slowest);
}
// Whether `passes` replies' passes leave a prompt's pass a turn at every stage: they go ahead of it there, so together they must not keep the slowest busy, and one pass leaves it the time it spends at the others.
// Before any stage has a price they count as equal, where as many passes as stages take every turn.
inline bool leaves_turns(const std::vector<double>& d, size_t passes) {
    const double slowest = d.empty() ? 0 : *std::max_element(d.begin(), d.end());
    return passes < 2 || (slowest > 0 ? replies_lap(d, passes) > (double)passes * slowest : passes < d.size());
}
// The best scored layout of `slots` passes on `stages` stages of `layers` layers each, 0 where a chunk holds the stage, whose reply step is within `gap_ms` (docs/SERVER.md, The service rule), the replies priced by their lap where `shared`.
// `decode(w)` gives each stage's price of w decode rows, `price(n)` a slice of n rows' slowest stage price, or riding, its pass's, 0 while unpriced, `most` the largest slice, `host` each stage's replies' recording.
template <class Decode, class Price>
Layout pipeline_layout(size_t decoders, size_t slots, size_t stages, const std::vector<size_t>& layers, double gap_ms, Decode decode, Price price, size_t most, const std::vector<double>& host = {},
                       bool shared = false) {
    Layout best;
    double best_score = 0, best_lap = 0;
    const size_t S = std::max<size_t>(1, stages);
    const bool riding = slots < 2;
    const double k = (double)infer::kQueuedGroups;
    const auto whole = [&](size_t s) { return s < layers.size() && !layers[s]; };
    for (size_t r = 1; r <= std::min(decoders, riding ? size_t(1) : slots - 1); ++r) {
        const size_t c = riding ? 1 : std::min(S, slots - r);
        const std::vector<double> d = decode((decoders + r - 1) / r);
        double own = 0, slowest = 0, budget = std::numeric_limits<double>::infinity();
        size_t fewest = SIZE_MAX;
        for (size_t s = 0; s < d.size(); ++s) {
            own += d[s];
            slowest = std::max(slowest, d[s]);
            if (!whole(s)) fewest = std::min(fewest, s < layers.size() ? layers[s] : size_t(1));
        }
        const double replies = shared ? replies_lap(d, r) : (double)r * own;
        if ((shared ? replies : own) > gap_ms || !leaves_turns(d, r)) continue;
        const size_t met_at = shared ? c : S;
        const double allowed = infer::stage_wait_ms(gap_ms, 1, replies, met_at);
        for (size_t s = 0; s < d.size(); ++s) {
            if (whole(s)) {
                budget = std::min(budget, allowed);
                continue;
            }
            const size_t L = s < layers.size() ? layers[s] : 1;
            // The gap bounds the chunk: a group within a kth of the stage's wait past the host's recording of a replies' stage, so the queue that covers that recording and a group more fits the wait (infer::queued_groups).
            const double h = s < host.size() ? host[s] : 0.0;
            budget = std::min(budget, std::max(0.0, allowed - h) * std::max(1.0, (double)L / k));
        }
        // Riding, the chunk and the replies cross the stages in one pass with none beside it, so the chunk's budget over all of them is what the replies' pass leaves of the gap, however uneven the stages.
        if (riding) budget = std::max(0.0, gap_ms - own);
        // The candidates are the priced slices within the budget by the table's prices alone, so no single measure caps them: the largest first and each next a step smaller, and the smallest at its price where none is within.
        // A slice not yet priced up to twice the largest within is tried instead, so its first pass measures it; riding, the first candidate alone.
        size_t top = 0;
        for (size_t n = kPieceStep; n <= most; n += kPieceStep)
            if (const double p = SlicePrice{price(n)}.ms; p > 0 && p <= budget) top = n;
        size_t learn = std::min(most, std::max(2 * top, kPieceStep));
        bool learning = !(SlicePrice{price(learn)}.ms > 0);
        // A size past the budget whose price does not stand yet is read again, the largest first.
        for (size_t n = learn; !learning && n > top; n -= std::min(n, kPieceStep))
            if (const SlicePrice p{price(n)}; p.ms > budget && !p.stands) learn = n, learning = true;
        for (size_t rows = learning ? learn : std::max(top, kPieceStep); rows; rows = rows > kPieceStep ? rows - kPieceStep : 0) {
            const double p = learning ? 0.0 : SlicePrice{price(rows)}.ms;
            if (!learning && top && !(p > 0 && p <= budget)) continue;
            const double ms = p > 0 ? p : budget;
            // The reply's step is its replies' passes and the chunk's groups queued at each stage (infer::queued_groups); a chunk's stage is its own time and the reply steps that cut in, a lap S of those over c chunk passes.
            const double group = ms / (double)fewest;
            double queued = 0;
            for (size_t s = 0; s < S && !riding; ++s) queued += whole(s) ? ms : std::min(ms, (double)infer::queued_groups(s < host.size() ? host[s] : 0.0, group, allowed) * group);
            const double step = replies + queued * ((double)met_at / (double)S);
            const double stage = riding ? ms + own : ms / std::max(1e-9, 1.0 - (double)r * slowest / std::max(step, (double)r * slowest + 1e-9));
            const double lap = riding ? stage : (double)S * stage / (double)c;
            // Riding, a pass is met wherever the replies' pass leaves a budget.
            const bool met = budget > 0 && (riding || step <= gap_ms);
            // Chunk rows a millisecond of the lap for each millisecond of the reply's step: what the prompts get times what a reply gets, so a wider slice wins only while it buys the prompts more than it costs the replies, in proportion.
            const double score = (double)rows / lap / step;
            const bool better = met != best.met ? met : met ? score > best_score || (score == best_score && lap < best_lap) : !best.passes || lap < best_lap;
            if (better) {
                // A met layout's budget is its slice's stage time, so the chunks formed by it are that slice; unmet or riding, the bound itself.
                best = {r, c, rows, riding || !met ? budget : ms, allowed, met, gap_ms, riding ? stage : step, lap / (double)rows, shared, false};
                best_score = score;
                best_lap = lap;
            }
            if (riding || learning || !top) break;
        }
    }
    return best;
}
// Laps within this factor of the shortest are equal to held_passes: a stage's price moves by as much from pass to pass.
inline constexpr double kEqualLaps = 1.1;
// The replies' passes and their lap beside a prompt that is read whole in a stage they get kReplyShare of (Scheduler::held_layout): the shortest by the measured prices, the fewest of equals (kEqualLaps), as each pass holds that stage again.
template <class Decode>
std::pair<size_t, double> held_passes(size_t decoders, size_t slots, Decode decode) {
    std::vector<std::pair<double, double>> laps;   // by passes: the lap at the share, and the replies' own
    double least = std::numeric_limits<double>::infinity();
    for (size_t r = 1; r <= std::min(decoders, std::max<size_t>(slots, 2) - 1); ++r) {
        const std::vector<double> d = decode(packed_share(decoders, r));
        const double slowest = d.empty() ? 0 : *std::max_element(d.begin(), d.end()), own = replies_lap(d, r);
        laps.push_back({std::max(own, share_gap((double)r * slowest)), own});
        least = std::min(least, laps.back().first);
    }
    for (size_t r = 0; r < laps.size(); ++r)
        if (laps[r].first <= least * kEqualLaps) return {r + 1, laps[r].second};
    return {0, 0};
}
// A question's first word may come this much later than the reply share would bring it before the replies give up the objective for it (service_layout): a reply's speed outranks a wait below a second.
inline constexpr double kFirstWordMs = 1000;
// Whether the share's gap was once chosen for the replies and prompts of now: it then stays theirs, so prices that move cannot turn the rounds of one question back and forth.
// A prompt that joins, is read to its end or is cancelled, and a reply that starts or ends, open the choice again.
class ShareHold {
public:
    // The round's replies and waiting prompts by their requests' ids, in any order.
    void round(std::vector<uint64_t> replies, std::vector<uint64_t> prompts) {
        std::sort(replies.begin(), replies.end());
        std::sort(prompts.begin(), prompts.end());
        if (replies == replies_ && prompts == prompts_) return;
        replies_ = std::move(replies);
        prompts_ = std::move(prompts);
        held_ = false;
    }
    void chose(const Layout& l) { held_ = held_ || l.shared; }
    bool held() const { return held_; }

private:
    std::vector<uint64_t> replies_, prompts_;
    bool held_ = false;
};
// The round's layout for prompts of `rows` rows in all (docs/SERVER.md, The service rule): within the objective's `gap_ms`, or the longer gap that leaves the replies kReplyShare.
// Where the share's gap is longer, the objective's layout stands while it costs the prompts less than kFirstWordMs, unless the share is `held` for them (ShareHold).
template <class Decode, class Price>
Layout service_layout(size_t decoders, size_t slots, size_t stages, const std::vector<size_t>& layers, double gap_ms, Decode decode, Price price, size_t most, size_t rows, bool held, const std::vector<double>& host = {}) {
    if (!decoders) return {};
    const auto within = [&](double gap, bool shared) { return pipeline_layout(decoders, slots, stages, layers, gap, decode, price, most, host, shared); };
    double shortest = std::numeric_limits<double>::infinity(), beside = shortest;
    for (size_t r = 1; r <= std::min(decoders, slots < 2 ? size_t(1) : slots - 1); ++r) {
        const std::vector<double> d = decode((decoders + r - 1) / r);
        const double lap = replies_lap(d, r);
        shortest = std::min(shortest, lap);
        if (leaves_turns(d, r)) beside = std::min(beside, lap);
    }
    const double share = std::max(share_gap(shortest), beside);
    const bool shared = held || share > gap_ms;
    Layout l = within(std::max(slots < 2 ? kMaxStepGapMs : gap_ms, share), shared);
    if (slots < 2) {
        l.owes = kReplyShare / (1 - kReplyShare);
        l.row_ms = std::max(l.row_ms, (l.step_ms - shortest) / (1 - kReplyShare) / (double)std::max<size_t>(1, l.rows));
    }
    // Where even the smallest slice stretches a step past the gap, each lap of the replies' alone leaves gap - lap of it for chunks, and more than kReplyShare is never owed.
    if (slots > 1 && l.passes && !l.met) {
        const double lap = replies_lap(decode(packed_share(decoders, l.passes)), l.passes);
        l.owes = kReplyShare / (1 - kReplyShare);
        if (l.gap_ms > lap) l.owes = std::min(l.owes, lap / (l.gap_ms - lap));
    }
    if (held || !shared) return l;
    const Layout kept = within(gap_ms, false);
    return kept.met && kept.step_ms <= gap_ms && (kept.row_ms - l.row_ms) * (double)rows < kFirstWordMs ? kept : l;
}

// A prompt with rows left to read as the share rule sees it, the rule taking them in arrival order: its rows left and their price, and how long it has been ready without rows.
struct ReadyPrompt {
    double remaining_ms = 0, idle_ms = 0;
    size_t remaining_rows = 0;
};
// The prompt the next chunk goes to, an index into `p` (in arrival order): the least remaining time, but a prompt ready without rows for `wait_ms` first, the longest idle of those (docs/SERVER.md, Prompt shares).
inline size_t next_prompt(const std::vector<ReadyPrompt>& p, double wait_ms) {
    size_t idle = p.size(), best = 0;
    for (size_t i = 0; i < p.size(); ++i)
        if (p[i].idle_ms >= wait_ms && (idle == p.size() || p[i].idle_ms > p[idle].idle_ms)) idle = i;
    if (idle < p.size()) return idle;
    for (size_t i = 1; i < p.size(); ++i)
        if (p[i].remaining_ms < p[best].remaining_ms) best = i;
    return best;
}

// A ready prompt's rows left, with the row class and depth band their price is for.
struct RemainingRows {
    size_t rows = 0, cls = 0, band = 0;
};
// Each price is read once, since the record may take a measure between two readings, and equal prompts must tie.
// Each prompt's ReadyPrompt::remaining_ms, `row_ms` giving a row's price at a class and band, 0 before one is measured: such a row counts at the dearest price of those waiting, or as 1 where none has a price.
template <class RowMs>
std::vector<double> remaining_work(const std::vector<RemainingRows>& p, const RowMs& row_ms) {
    std::vector<double> work;
    std::map<std::pair<size_t, size_t>, double> prices;
    double dearest = 0;
    for (const RemainingRows& q : p) {
        const auto [at, unread] = prices.try_emplace({q.cls, q.band}, 0.0);
        if (unread) dearest = std::max(dearest, at->second = row_ms(q.cls, q.band));
        work.push_back(at->second);
    }
    for (size_t i = 0; i < p.size(); ++i) work[i] = (double)p[i].rows * (work[i] > 0 ? work[i] : dearest > 0 ? dearest : 1.0);
    return work;
}
// What the quick rule (quick_prompt) knows of a ready prompt's rows left: their price, 0 where a stage cannot price them yet, and the rows it would read, all of them once priced, else the step that learns the price.
// Until then `least` is what they cost at least and `most` what those it would read cost at most, the largest slice measured below scaled to them where none above is; both 0 where nothing is measured.
struct QuickPrice {
    double ms = 0;
    size_t step = 0;
    double least = 0;
    double most = 0;
    // Whether the prompt may ride the replies' pass of `replies_ms`: by its price, or to learn it while the least it costs still fits.
    bool rides(double replies_ms) const { return ms > 0 || least > 0 ? quick_prompt(ms > 0 ? ms : least, replies_ms) : true; }
    // Whether one that rides, with rows in flight and `left` more, waits beside other prompts for them to land: its next rows fit such a ride or have no price yet, and a chunk's turn of `slice` rows would not finish it.
    // More chunks' turns would read it a slice at a time, which teaches no price and keeps it from riding.
    bool lands(size_t left, size_t slice, double replies_ms) const { return left > slice && (most <= 0 || quick_prompt(most, replies_ms)); }
};
// Each prompt's QuickPrice, `price` giving it for rows left at their class and band, read once for each, as remaining_work reads.
template <class Price>
std::vector<QuickPrice> quick_prices(const std::vector<RemainingRows>& p, const Price& price) {
    std::vector<QuickPrice> out;
    std::map<std::tuple<size_t, size_t, size_t>, QuickPrice> prices;
    for (const RemainingRows& q : p) {
        const auto [at, unread] = prices.try_emplace({q.cls, q.band, q.rows});
        if (unread) at->second = price(q);
        out.push_back(at->second);
    }
    return out;
}
// A prompt's QuickPrice beside a replies' pass of `replies_ms`: where `price` refuses the ride it is read once more without the aged rides `take` gives out (PriceTable::take_aged_rides), and `put` returns those unless the ride then goes.
// So a price slow passes left ends, and a prompt too dear either way leaves the rides shorter ones go by.
template <class Price, class Take, class Put>
QuickPrice quick_price(double replies_ms, const Price& price, const Take& take, const Put& put) {
    const QuickPrice stands = price();
    if (stands.rides(replies_ms)) return stands;
    auto aged = take();
    if (std::all_of(aged.begin(), aged.end(), [](const auto& a) { return a.empty(); })) return stands;
    const QuickPrice without = price();
    if (without.rides(replies_ms)) return without;
    put(std::move(aged));
    return stands;
}

// The logits rows of a context reserved for passes, a region of `per_pass` rows a pass slot, so a pass's rows are its slot's however the passes in flight retire.
struct LogitRows {
    size_t size = 0, per_pass = 0;
};

// The logits rows of a context for `slots` passes in flight that each want `per_pass` rows at most.
inline LogitRows logit_rows(size_t slots, size_t per_pass) { return {slots * per_pass, per_pass}; }

// The first row of the pass in `slot` wanting `n` rows, or `rows.size` when its slot's region does not hold them.
inline size_t take_rows(const LogitRows& rows, size_t slot, size_t n) {
    return n <= rows.per_pass && slot * rows.per_pass + n <= rows.size ? slot * rows.per_pass : rows.size;
}

// The order waiting requests are admitted in, one line: those paused for another's growth first (`line` 0), then yielders and queued requests merged by `line`, until one does not fit.
// A request whose client left goes where it waits (`gone`), and one being read from disk keeps its place while those behind it that fit pass it (docs/SERVER.md, turns at the pool's edge).
template <class Queue, class Seat, class Gone, class Reading, class Enter, class Line>
void admit_waiting(Queue& paused, Queue& queue, Seat seat, Gone gone, Reading reading, Enter enter, Line line) {
    for (size_t p = 0, q = 0; seat() && (p < paused.size() || q < queue.size());) {
        const bool first = p < paused.size() && (q == queue.size() || line(paused[p]) < line(queue[q]));
        Queue& from = first ? paused : queue;
        size_t& i = first ? p : q;
        if (gone(from, i)) continue;
        if (reading(from[i])) { ++i; continue; }
        if (!enter(from[i])) return;
        from.erase(from.begin() + (std::ptrdiff_t)i);
    }
}

} // namespace server
