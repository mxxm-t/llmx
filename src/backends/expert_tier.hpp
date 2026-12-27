#pragma once
// The host's one tier of experts read from their files (docs/src/backends-expert_tier.md): pages sized from what the process may still take, filled as the ring's reader reads, ranked by one need, beside the cards' slots.
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <unordered_map>
#include <utility>
#include <vector>

#include "backends/backend.hpp"
#include "backends/expert_shape.hpp"
#include "backends/gpu/kernels/shapes.h"
#include "core/bf16.hpp"
#include "core/fp16.hpp"
#include "core/host_memory.hpp"
#include "core/nap.hpp"
#include "format/read_queue.hpp"

namespace backend {

// How a wave's step was recorded, for the tier that serves it (ExpertTier::take); a braced list, where an integer does not turn into a flag unseen.
struct ExpertWave {
    uint64_t pass = 0;                // the prompt pass of the step, 0 for none
    bool backs = false;               // the wave can copy the slots it takes back into frames, so the tier keeps one copy
    bool holds = false;               // the pass keeps the layer's frames
    bool last = false;                // the step is the pass's last at the layer
    uint64_t serial = ~uint64_t(0);   // the pool's serial at the recording (ExpertTier::serial)
    bool behind = false;              // the step's wave before it still reads, so its reads go behind every wave's a card waits for (ExpertTier::first)
};

// A layer's guess of a coming layer's experts, a record in host memory that a device writes while the host reads (kernels/f32_expert_guess.h).
// It is a hint: a line that fails a check is dropped, and what it names is looked up before any use.
struct ExpertRecord {
    static constexpr size_t kBytes = gpu_shape::kGuessWords * sizeof(uint64_t);
    uint64_t word[gpu_shape::kGuessWords]{};
    // The record that pass `from` wrote, or nothing while it is not there: the writer clears the stamp before the words and stores it after them, so an unchanged stamp around the words means they are one record's.
    static std::optional<ExpertRecord> read(const uint64_t* line, uint64_t from) {
        const auto load = [&](size_t i) { return reinterpret_cast<const std::atomic<uint64_t>*>(line + i)->load(std::memory_order_acquire); };
        ExpertRecord r;
        r.word[gpu_shape::kGuessStamp] = load(gpu_shape::kGuessStamp);
        if (!from || r.from() != from) return std::nullopt;
        for (size_t i = 1; i < gpu_shape::kGuessHead; ++i) r.word[i] = load(i);
        for (size_t i = gpu_shape::kGuessHead; r.rows() > 1 && i < std::min<size_t>(gpu_shape::kGuessWords, gpu_shape::kGuessHead + r.rows() * gpu_shape::kGuessRowWords); ++i) r.word[i] = load(i);
        if (load(gpu_shape::kGuessStamp) != from) return std::nullopt;
        return r;
    }
    uint64_t from() const { return word[gpu_shape::kGuessStamp]; }  // the pass whose step wrote it, and whose step of the target it is for
    size_t n() const { return word[6] & 0xff; }
    size_t rows() const { return word[6] >> 8 & 0xff; }
    size_t distance() const { return word[6] >> 16 & 0xff; }
    uint32_t target() const { return uint32_t(word[6] >> 32); }
    uint32_t id(size_t i) const { return uint32_t(word[2 + i / 4] >> i % 4 * 16 & 0xffff); }
    // Row r's own expert at place i, from 0; one row's are the step's.
    uint32_t row_id(size_t r, size_t i) const { return rows() == 1 ? id(i) : uint32_t(word[gpu_shape::kGuessHead + r * gpu_shape::kGuessRowWords + i / 4] >> i % 4 * 16 & 0xffff); }
};

// A source of forecasts for the tier (docs/src/backends-expert_tier.md, Forecasts): which experts a later layer of the same token will pick.
struct ExpertPredictor {
    virtual ~ExpertPredictor() = default;
    // Raises p[e], e < n_expert, to the probability that tier layer `to` picks expert e, k a row, for the `rows` rows that entered layer `from`'s router as `h`, nin floats each; to > from.
    virtual void forecast(uint32_t from, uint32_t to, const float* h, size_t rows, size_t nin, size_t k, float* p, size_t n_expert) = 0;
    // Raises p[e] to the probability that `layer` picks expert e at the next token, from the same rows as forecast's.
    virtual void forecast_next(uint32_t, const float*, size_t, size_t, size_t, float*, size_t) {}
    // By expert, its best place, from 1, among the experts the last of these calls named, or 0; empty where that call named none, or from a source that gives chances of its own, which the tier then does not measure.
    virtual const std::vector<uint8_t>& places() const {
        static const std::vector<uint8_t> none;
        return none;
    }
};

// What the host's other uses take of the memory open to its expert tier and return within two seconds, time after time: the second largest such take of this period and the one before.
// A take that does not come again, as another program's peak, and memory taken for good are none: the tier gives that much back once and leaves the host no more for it.
class HostSwing {
public:
    using Time = std::chrono::steady_clock::time_point;
    static constexpr std::chrono::seconds kWindow{2};
    static constexpr std::chrono::minutes kPeriod{10};
    // The memory open to the tier, between `least` and `most`: a take counts by the least it can have been, so frames whose reads are still to fill them make none.
    void read(size_t least, size_t most, Time now) {
        const auto close = [&] {
            add(most_, std::exchange(back_, 0));
            std::fill(open_.begin(), open_.end() - 1, Reading{});
        };
        // A period ends with what came back in it.
        if (now - since_ >= kPeriod) close(), last_ = now - since_ < 2 * kPeriod ? most_ : Two{}, most_ = {}, since_ = now;
        // Memory that falls again after some came back is the next take, seen from there on.
        if (back_ && most < open_.back().least) close();
        size_t high = 0;
        for (const Reading& r : open_) {
            if (now - r.at > kWindow) continue;
            high = std::max(high, r.least);
            const size_t level = std::min(high, least);
            back_ = std::max(back_, level - std::min(level, r.most));
        }
        std::rotate(open_.begin(), open_.begin() + 1, open_.end());
        open_.back() = {least, most, now};
    }
    size_t bytes() const {
        Two top = most_;
        add(top, last_[0]), add(top, last_[1]), add(top, back_);
        return top[1];
    }

private:
    using Two = std::array<size_t, 2>;   // the largest first
    struct Reading {
        size_t least = 0, most = 0;
        Time at{};
    };
    static void add(Two& top, size_t n) {
        if (n > top[0]) top = {n, top[0]};
        else top[1] = std::max(top[1], n);
    }
    std::array<Reading, 9> open_{};   // oldest first, those of the window at the tier's readings
    Two last_{}, most_{};             // of the period before and of this one
    size_t back_ = 0;                 // what has come back so far of the take last seen
    Time since_{};                    // this period's start
};

class ExpertTier {
public:
    static constexpr size_t kAhead = 4;         // the layers after a step's that its forecast covers
    static constexpr size_t kAgain = kAhead + 1, kDistances = kAgain + 1;  // the distance under which the names of a second run of the pass count (again), past those of a layer ahead and 0, the next token's
    static constexpr size_t kPlaces = 16;       // the places of a row's pick whose share is measured apart; a later one counts with the last
    static constexpr size_t kAheadRows = 16;    // the most rows a step's forecast is made from: all of a decode step's, and as many of a longer step's (spread)
    static constexpr float kLeast = 0.02f;      // a route head gives every expert a chance, and below this one is not named
    static constexpr double kPooled = 16;       // the names of all layers' share that join a layer's own count of names (share)
    static constexpr size_t kRouteHead = 7;     // the forecast source number of a trained route head (Forecast::source); those the planner asks count up from 0
    static constexpr size_t kAgainSource = 6;   // the forecast source number of a second run's picks
    static constexpr size_t kBacklog = 128;     // the steps the planner may fall behind
    static constexpr uint64_t kRegret = 256;    // tokens in which a disk read of an expert that an unused forecast's read pushed out counts as its fault (Counts::ahead_regret)
    static constexpr double kHalfLife = 4096;   // tokens over which what the forecasts' names proved right halves
    static constexpr double kLength = 150;      // the rows of replies taken to pass from one request's end to the next, which counts as one such distance
    static constexpr double kTurnover = 32;     // the rows over which the mean of a layer's pulls a row halves
    static constexpr uint32_t kRecent = 8;      // the ended requests that weigh alike in what they left, so the older ones fade
    static constexpr uint32_t kPick = 1024;     // what a reply's row adds to the count of an expert it picks (ExpertSlots::picks)
    static constexpr size_t kLastRows = 16;     // a prompt's last rows, which add kPick too (ExpertRing::adds_of)
    using Room = std::function<std::optional<size_t>()>;

    // The rows of a step of `rows` that its forecast is made from: all, or kAheadRows spread evenly from its first to its last.
    static std::vector<uint32_t> spread(size_t rows) {
        std::vector<uint32_t> at(std::min(rows, kAheadRows));
        for (size_t i = 0; i < at.size(); ++i) at[i] = uint32_t(at.size() < 2 ? i : (i * (rows - 1) + (at.size() - 1) / 2) / (at.size() - 1));
        return at;
    }

    // The layers a step at layer `from` of `layers` forecasts from its device's records: the next kAhead that have a tier, past any whose experts are all on a card.
    template <class Tiered>
    static std::vector<size_t> covered(size_t from, size_t layers, const Tiered& tiered) {
        std::vector<size_t> at;
        for (size_t to = from + 1; to < layers && at.size() < kAhead; ++to)
            if (tiered(to)) at.push_back(to);
        return at;
    }

    // What a row of a prompt that runs `rows` rows adds: together they count as the root of their number, so a long prompt does not outweigh the replies beside it (docs/src/backends-expert_tier.md, One need).
    static uint32_t prompt_pick(size_t rows) { return std::max(1u, uint32_t(kPick / std::sqrt(double(std::max<size_t>(1, rows))) + 0.5)); }

    // Whole pages, which a shrink gives back one frame at a time.
    static size_t whole_pages(size_t bytes) {
        const size_t page = core::page_size();
        return (bytes + page - 1) / page * page;
    }

    // `frame`: the most bytes an expert's frame takes in any layer (ExpertShape::end); `frames`: the most experts it may ever hold, none for a tier that serves nothing.
    // It holds at most what `room` says the process may still take, less `reserve`, read again by refresh; `reads` is the queue every file read of an expert goes through.
    ExpertTier(size_t frame, size_t frames, size_t reserve, Room room, format::ReadQueue& reads)
        : frame_(whole_pages(frame)), pitch_(span(frame_, 1)), reserve_(reserve), room_(std::move(room)), pages_(std::make_shared<core::HostPages>(core::HostPages::reserved(span(frame_, frames) + kBlock))), lead_((kBlock - uintptr_t(pages_->data()) % kBlock) % kBlock), frames_(frames), reads_(reads) {
        // A frame is in uncommitted_ or free_ at most once, and in work_ and gone_ at most once each, so the reader, a shrink, a pass's end and the threads beside the reader never allocate for them.
        uncommitted_.reserve(frames);
        free_.reserve(frames);
        pin_.resize(frames);
        state_ = std::make_unique<std::atomic<Pinned>[]>(frames);
        for (size_t f = 0; f < frames; ++f) state_[f].store(Pinned::unknown, std::memory_order_relaxed);
        work_.resize(frames);
        gone_.reserve(frames), giving_.reserve(frames), giving_bare_.reserve(frames);
        for (size_t f = frames; f-- > 0;) uncommitted_.push_back(f);
        refresh(true);
        if (!frames) return;
        router_ahead_ = static_cast<RouterAhead*>(predictors_.emplace_back(std::make_unique<RouterAhead>(*this)).get());
        predictors_.push_back(std::make_unique<History>(*this));
        planner_ = std::thread([this] { plans(); });
    }
    // The reads ahead land in its frames, so it waits for the pieces of them being read.
    ~ExpertTier() {
        std::vector<format::ReadQueue::Id> cut;
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
            for (size_t f = 0; f < slot_.size(); ++f)
                if (slot_[f].stream || slot_[f].ahead) drop(f, cut);
        }
        cancel(cut);
        jobs_ready_.notify_all(), done_.notify_all();
        if (planner_.joinable()) planner_.join();
        // A guess handed over and not yet taken goes while its frame is there.
        for (Layer& L : layers_)
            if (L.guesses) L.guesses(Guess());
        if (thread_.joinable()) thread_.join();
        std::unique_lock<std::mutex> lock(m_);
        landed_.wait(lock, [&] { return !streaming_; });
    }
    // The most mappings a committed frame adds to the process, its own and the unused end of its last block (docs/src/backends-expert_tier.md, Giving frames back).
    static constexpr size_t kFrameMappings = 2;
    ExpertTier(const ExpertTier&) = delete;
    ExpertTier& operator=(const ExpertTier&) = delete;
    // Expires as the tier goes, so a holder that may outlive it, a ring's record of a state it served, reaches it only while this has not expired; the tier never goes during a call of a backend that holds it.
    std::weak_ptr<const void> alive() const { return alive_; }

    // A cached layer of `n_expert` experts laid in a frame as `shape` gives them: `slots` slots starting with `cards`, `seen` by expert a routing profile's chance that a request picks it (or empty), and `width` picks a row; its number.
    // Layers of one `pool` share its slots, each with those `dealt` names, ascending, or the first; without a pool a layer has its own.
    uint32_t add_layer(size_t n_expert, size_t slots, const ExpertShape& shape, const std::vector<uint32_t>& cards, const std::vector<double>& seen, size_t pool = ~size_t(0), const std::vector<uint32_t>& dealt = {}, size_t width = 1) {
        const auto home = [&](size_t s) { return dealt.empty() ? s : size_t(dealt[s]); };
        const size_t end = slots ? home(slots - 1) + 1 : 0;
        if (shape.end > frame_ || n_expert > 0xffff || end > 0xffff) throw std::runtime_error("expert tier: a layer wider than its frame");
        std::lock_guard<std::mutex> lock(m_);
        const uint32_t id = uint32_t(layers_.size());
        Layer L;
        if (pool == ~size_t(0)) pool = pools_.size();
        L.pool = pool, L.shape = shape;
        if (pools_.size() <= pool) pools_.resize(pool + 1);
        std::vector<Slot>& slot = pools_[pool].slots;
        if (slot.size() < end) slot.resize(end);
        for (size_t s = 0; s < slots; ++s) L.list.push_back(uint32_t(home(s)));
        L.frame.assign(n_expert, 0);
        L.since.assign(n_expert, kOff);
        L.score.assign(n_expert, 0.0), L.outlasts.assign(n_expert, 0.0);
        L.first = seen, L.width = double(std::max<size_t>(width, 1));
        // Until replies have run, one row stands for them, each of whose picks the card lacked.
        L.turned = L.width, L.turned_rows = 1;
        L.made.assign(kTurnRows * n_expert, 0.0f), L.picked.assign(kTurnRows * n_expert, 0);
        L.heard_all.assign(n_expert, 0);
        L.let.assign(n_expert, 0);
        L.told.assign(n_expert, 0);
        L.ousted.assign(n_expert, 0);
        L.dropped.assign(n_expert, 0);
        L.chance.assign(n_expert, 0.0f);
        L.own.assign(n_expert, 0);
        start_over(L);
        for (size_t s = 0; s < cards.size() && s < slots; ++s)
            if (cards[s] < n_expert) slot[home(s)] = {id, cards[s], true}, L.since[cards[s]] = 0;
        layers_.push_back(std::move(L));
        return id;
    }
    // Where the files hold the layer's stacks, each one run an expert, from which the reads ahead take it; a layer without them is left to its pulls.
    void source(uint32_t layer, const format::FileReader* const (&file)[ExpertShape::kMost], const uint64_t (&at)[ExpertShape::kMost]) {
        std::lock_guard<std::mutex> lock(m_);
        Layer& L = layers_.at(layer);
        L.sourced = L.shape.stacks > 0;
        for (size_t i = 0; i < L.shape.stacks; ++i) {
            L.file[i] = file[i], L.file_at[i] = at[i];
            L.sourced = L.sourced && (!L.shape.stride[i] || (file[i] && L.shape.one_run(i)));
        }
    }

    // The layer's running count by expert of what its picks add, a prompt's, a reply's and those its card served (ExpertSlots::picks), which outlives the layer's waves; the picks so far count from here.
    // `picks` holds ExpertSlots::turn_words: a row of the layer's experts for each request, row 0 the shared one, then as many of its answers, and a word a request the answers stored whole.
    void heard_from(uint32_t layer, const uint32_t* picks) {
        std::lock_guard<std::mutex> lock(m_);
        Layer& L = layers_.at(layer);
        L.picks = picks;
        L.heard.assign(picks, picks + ExpertSlots::turn_words(L.score.size())), L.gave.assign(L.made.size(), 0.0f);
        std::fill(L.heard_all.begin(), L.heard_all.end(), 0u);
        for (size_t i = 0; i < L.made.size(); ++i) L.heard_all[i % L.score.size()] += L.heard[i];
    }

    // A request's picks as it ended, without what an end net expected of it: an expert of each layer after the other, and each layer's sum.
    struct Picks {
        std::vector<float> made;
        std::vector<size_t> at;   // where each layer's end
        std::vector<double> sum;
    };
    // A request whose picks count apart, from its prompt's first row to its end, for the history it runs: at rest it keeps them, and the history's next request starts from them.
    class Turn {
    public:
        Turn() = default;
        Turn(Turn&& o) noexcept { *this = std::move(o); }
        Turn& operator=(Turn&& o) noexcept {
            if (this != &o) end(), tier_ = o.tier_, alive_ = std::move(o.alive_), row_ = o.row_, use_ = o.use_, live_ = std::exchange(o.live_, false), picks_ = std::move(o.picks_), net = o.net;
            return *this;
        }
        ~Turn() { end(); }
        // The row of picks the request's steps add to (RowRun::turn), 0 the shared one.
        uint32_t row() const { return row_; }
        bool live() const { return live_; }
        ExpertNet::Held net;  // what the row's set of an end net's counts holds (ExpertNet::seen)
        // The request has ended: its picks join what every request starts from.
        void end() {
            if (std::exchange(live_, false) && !alive_.expired()) tier_->end_turn(row_, picks_.get());
        }
        // Whether it ended with picks of its own, which the shared row's requests have not.
        bool picked() const { return !live_ && picks_; }
        // A place for another request that goes on with this one's history, from its picks as it ended or as they are; of an ended one the first to go on also has its row.
        Turn past() const {
            Turn t;
            if (!tier_ || alive_.expired()) return t;
            t.tier_ = tier_, t.alive_ = alive_, t.picks_ = live_ && picks_ ? tier_->picks_of(row_) : picks_;
            if (!live_) t.row_ = row_, t.use_ = use_, t.net = net;
            return t;
        }

    private:
        friend class ExpertTier;
        ExpertTier* tier_ = nullptr;
        std::weak_ptr<const void> alive_;
        uint32_t row_ = 0;
        uint64_t use_ = 0;  // the row's use it was given, over once another request starts on the row
        bool live_ = false;
        std::shared_ptr<Picks> picks_;  // at rest, the picks the next request of its history starts from; while it runs, the room its end writes them to, none on the shared row
    };
    // Ranks the experts by the picks of all requests together, halving over kHalfLife tokens, in place of each request's own (docs/src/backends-expert_tier.md, One need).
    // The model asks for it before any step where no file says what a new request or a reply picks (Model::fill_homes); every request then has row 0.
    void count_together() {
        std::lock_guard<std::mutex> lock(m_);
        together_ = true;
    }
    // `turn`'s history starts a request from its last one's picks, on that one's row where no other request started there since, else on the row free longest, or without them on row 0 where kExpertTurns others run.
    void start_turn(Turn& turn) {
        turn.end();
        std::lock_guard<std::mutex> lock(m_);
        const bool same = turn.row_ && turn.tier_ == this && turn.use_ == rows_[turn.row_].use && !rows_[turn.row_].live;
        uint32_t row = same ? turn.row_ : 0;
        for (uint32_t r = 1; !same && !together_ && r < kTurnRows; ++r)
            if (!rows_[r].live && (!row || rows_[r].freed < rows_[row].freed)) row = r;
        TurnRow& R = rows_[row];
        // Its end allocates nothing, so what may fail comes before anything has changed.
        std::shared_ptr<Picks> from = row ? room_for_picks() : nullptr;
        std::swap(from, turn.picks_);
        if (!row || turn.tier_ != this) from = nullptr;
        // What a step still counted after the row's last request belongs to nobody.
        if (row)
            for (Layer& L : layers_) hear(L, row, false), begin(L, row, from.get());
        R.use += row != 0, ++R.live;
        ++counts_.turns, counts_.turns_shared += !row, counts_.turns_on += from != nullptr;
        turn.tier_ = this, turn.alive_ = alive_, turn.row_ = row, turn.use_ = R.use, turn.live_ = true;
        turn.net.start(same);
    }

    // The layer's slots were put back to `cards` by slot outside a wave, with none in flight (Model::restore_homes): its record of who holds each slot follows, and its needs are the profile's again.
    void reseat(uint32_t layer, const std::vector<uint32_t>& cards) {
        std::lock_guard<std::mutex> lock(m_);
        Layer& L = layers_.at(layer);
        std::vector<Slot>& slot = pools_[L.pool].slots;
        for (const uint32_t s : L.list) unseat(slot[s]), slot[s].expert = kNoExpert;
        for (Slot& S : slot)
            if (S.layer == layer) unseat(S);
        for (size_t s = 0; s < cards.size() && s < L.list.size(); ++s)
            if (Slot& S = slot[L.list[s]]; cards[s] < L.frame.size()) S.layer = layer, S.expert = cards[s], S.seated = true, S.came = Came::load, L.since[cards[s]] = L.pulls;
        for (uint32_t r = 0; r < kTurnRows; ++r) hear(L, r, false);
        start_over(L);
    }
    // A ring's fault emptied every slot of `layer`'s pool: no layer of it, run or not, has an expert in one, a slot already back with its lender included.
    void empty_pool(uint32_t layer) {
        std::lock_guard<std::mutex> lock(m_);
        Pool& P = pools_[layers_.at(layer).pool];
        for (Slot& S : P.slots) unseat(S), S.expert = kNoExpert;
        // A lend of the room taken back after this returns empty slots (undo_lend).
        for (Lend& d : P.room.borrowed) d.expert = kNoExpert;
    }
    // The one device whose ring takes `layer`'s waves, bound as the ring first serves it (ExpertRing::of): a pull joins no other reader's fill in flight, so a second is refused.
    void bind(uint32_t layer, const void* reader) {
        std::lock_guard<std::mutex> lock(m_);
        Layer& L = layers_.at(layer);
        if (!L.reader) L.reader = reader;
        else if (L.reader != reader) throw std::runtime_error("expert tier: layer " + std::to_string(layer) + " is read by another device's ring");
    }
    // The layer's pulls since `expert` came into a slot of its card, or none while no slot holds it.
    std::optional<uint64_t> seated(uint32_t layer, uint32_t expert) const {
        std::lock_guard<std::mutex> lock(m_);
        const Layer& L = layers_.at(layer);
        if (expert >= L.since.size() || L.since[expert] == kOff) return std::nullopt;
        return L.pulls - L.since[expert];
    }

    // A pool slot an open layer borrows, the lender's layer, and the expert it held with that expert's own layer, `owner`, or kNoExpert and the lender for an empty slot.
    struct Lend {
        uint32_t slot = 0, layer = 0, expert = 0;
        uint64_t since = 0;  // the owner's `since` of that expert, which undo_lend puts back
        uint32_t owner = 0;
    };
    static_assert(std::is_trivially_copyable_v<Lend>, "publish copies lends into reserved storage");
    static constexpr uint32_t kNoExpert = ~uint32_t(0);
    // Held pass `pass` opens `layer` for up to `want` more of its pool's slots and gets those that move, chosen by least need (docs/src/backends-expert_tier.md, Open layers).
    // A layer open already adds the pass as a holder and borrows nothing, and an open layer lends to none.
    std::vector<Lend> lend_to(uint64_t pass, uint32_t layer, size_t want, size_t floor) {
        std::lock_guard<std::mutex> lock(m_);
        Layer& L = layers_.at(layer);
        if (std::find(L.openers.begin(), L.openers.end(), pass) != L.openers.end()) return {};
        if (!L.openers.empty() || !want) {
            L.openers.push_back(pass);
            return {};
        }
        // Staging reads the tier and reserves every destination, so a throw before publish leaves the tier as it was.
        const std::vector<Slot>& slot = pools_[L.pool].slots;
        std::vector<std::pair<double, Lend>> can;
        for (Layer& M : layers_)
            if (M.pool == L.pool) hear(M);
        for (uint32_t l = 0; l < layers_.size(); ++l) {
            Layer& M = layers_[l];
            if (l == layer || M.pool != L.pool || !M.openers.empty()) continue;
            // A lender keeps `floor` slots and at least one, since a view of 0 is its whole pool: its hottest residents, then empty slots.
            std::vector<std::pair<double, Lend>> mine;
            for (const uint32_t s : M.list) {
                const Slot& S = slot[s];
                if (!S.seated) mine.push_back({-1.0, {s, l, kNoExpert, 0, l}});
                else mine.push_back({layers_[S.layer].score[S.expert], {s, l, S.expert, layers_[S.layer].since[S.expert], S.layer}});
            }
            std::sort(mine.begin(), mine.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second.slot < b.second.slot); });
            for (size_t i = std::min(std::max<size_t>(floor, 1), mine.size()); i < mine.size(); ++i) can.push_back(mine[i]);
        }
        std::sort(can.begin(), can.end(), [](const auto& a, const auto& b) { return a.first < b.first || (a.first == b.first && a.second.slot < b.second.slot); });
        // A resident of a layer a prompt pass comes to would be read again for it.
        distances(pass, layer);
        std::stable_partition(can.begin(), can.end(), [&](const auto& c) { return c.second.expert == kNoExpert || away_[c.second.layer] == kNone; });
        std::stable_partition(can.begin(), can.end(), [&](const auto& c) { return !layers_[c.second.layer].moving && !layers_[c.second.owner].moving; });
        const bool short_lend = can.size() < want;
        std::vector<Lend> out;
        const size_t n = std::min(can.size(), want);
        out.reserve(n);
        for (size_t i = 0; i < n; ++i) out.push_back(can[i].second);
        // Every list of the pool takes room for all its slots, so no later move into a list (publish, give_back, undo_lend, restore) allocates, whoever else opens.
        for (Layer& M : layers_)
            if (M.pool == L.pool) M.list.reserve(slot.size());
        L.openers.reserve(L.openers.size() + 1), L.borrowed.reserve(out.size());
        publish(L.pool, &L, pass, out, short_lend);
        return out;
    }
    // Held pass `pass` takes the last `n` slots of `layer`'s pool for its rows and gets them with the experts they held, or none where another pass has them, an open layer lists one or a layer would keep fewer than `floor` or none.
    // The pass's rows overwrite the slots, so from here on they name no expert, not even one that a wave recorded before the lend pulls there.
    std::vector<Lend> lend_room(uint64_t pass, uint32_t layer, size_t n, size_t floor) {
        std::lock_guard<std::mutex> lock(m_);
        const size_t pool = layers_.at(layer).pool;
        Pool& P = pools_[pool];
        if (!n || n > P.slots.size() || !P.room.openers.empty()) return {};
        const uint32_t first = uint32_t(P.slots.size() - n);
        if (barred(pool, first, floor)) return {};
        std::vector<Lend> out;
        out.reserve(n);
        for (uint32_t l = 0; l < layers_.size(); ++l) {
            Layer& M = layers_[l];
            if (M.pool != pool) continue;
            hear(M);
            for (auto at = std::lower_bound(M.list.begin(), M.list.end(), first); at != M.list.end(); ++at) {
                const Slot& S = P.slots[*at];
                out.push_back(S.seated ? Lend{*at, l, S.expert, layers_[S.layer].since[S.expert], S.layer} : Lend{*at, l, kNoExpert, 0, l});
            }
        }
        for (Layer& M : layers_)
            if (M.pool == pool) M.list.reserve(P.slots.size());
        P.room.openers.reserve(1), P.room.borrowed.reserve(out.size());
        // The lend's cost to the replies: the experts it takes off the card, and those of them a choice of the pool's n least needed slots would have kept.
        std::vector<double> need;
        need.reserve(P.slots.size());
        const auto need_of = [&](const Slot& S) { return S.seated ? layers_[S.layer].score[S.expert] : -1.0; };
        for (const Slot& S : P.slots) need.push_back(need_of(S));
        std::nth_element(need.begin(), need.begin() + std::ptrdiff_t(n - 1), need.end());
        for (const Lend& d : out)
            if (d.expert != kNoExpert) ++counts_.room_experts, counts_.room_hot += layers_[d.owner].score[d.expert] > need[n - 1];
        publish(pool, nullptr, pass, out, false);
        for (const Lend& d : out) P.slots[d.slot].expert = kNoExpert, P.slots[d.slot].wiped = P.serial, P.slots[d.slot].passed = false;
        return out;
    }
    // The layer that keeps lend_room from the last `n` slots of `layer`'s pool, and whether it does because it is open rather than for the slots it would keep; none where no layer does.
    struct Bar {
        uint32_t layer;
        bool open;
    };
    std::optional<Bar> room_bar(uint32_t layer, size_t n, size_t floor) const {
        std::lock_guard<std::mutex> lock(m_);
        const size_t pool = layers_.at(layer).pool, slots = pools_[pool].slots.size();
        return barred(pool, uint32_t(slots - std::min(n, slots)), floor);
    }
    // The slots of `layer`'s pool that the running replies do not need, all of them where none runs (docs/src/backends-expert_tier.md, A held pass's rows).
    // An expert needs its slot where its next pick is expected before the pool's slots turn over once by the replies' misses, those of the experts past the pool's most needed.
    size_t spare_slots(uint32_t layer) {
        std::lock_guard<std::mutex> lock(m_);
        const size_t pool = layers_.at(layer).pool, slots = pools_[pool].slots.size();
        std::vector<double> need;
        bool replies = false;
        for (Layer& L : layers_) {
            if (L.pool != pool) continue;
            hear(L);
            // Only what the running replies pick themselves counts: a prompt is who the slots are lent to, and the next request's chance waits.
            std::array<double, kTurnRows> sum = L.sum;
            for (uint32_t r = 0; r < kTurnRows; ++r)
                if (runs(L, r) && L.replies[r]) replies = true;
                else sum[r] = 0;
            need.resize(need.size() + L.score.size());
            own_shares(L, sum, need.data() + need.size() - L.score.size());
        }
        if (!replies || !slots) return slots;
        std::sort(need.begin(), need.end(), std::greater<>());
        const size_t held = std::min(slots, need.size());
        const double missed = std::accumulate(need.begin() + std::ptrdiff_t(held), need.end(), 0.0);
        const auto needed = std::partition_point(need.begin(), need.begin() + std::ptrdiff_t(held), [&](double n) { return n > 0 && n * double(slots) >= missed; });
        return slots - size_t(needed - need.begin());
    }
    // The pass that has the room of `layer`'s pool, or none.
    std::optional<uint64_t> room_of(uint32_t layer) const {
        std::lock_guard<std::mutex> lock(m_);
        const std::vector<uint64_t>& o = pools_[layers_.at(layer).pool].room.openers;
        return o.empty() ? std::nullopt : std::optional<uint64_t>(o[0]);
    }
    // Pass `pass` leaves the open `layer`; with its last holder the borrowed slots go back empty to their lenders, which this returns, and the layer's experts in them leave the card, or with `stay` keep to it until a pull takes their slot.
    // With `room` it is the pool's room (lend_room) that comes back, here and in undo_lend and restore.
    std::vector<Lend> give_back(uint64_t pass, uint32_t layer, bool room = false, bool stay = false) {
        std::lock_guard<std::mutex> lock(m_);
        Layer& L = layers_.at(layer);
        Pool& P = pools_[L.pool];
        Open& o = room ? P.room : static_cast<Open&>(L);
        const auto at = std::find(o.openers.begin(), o.openers.end(), pass);
        if (at == o.openers.end()) return {};
        o.openers.erase(at);
        owed_ -= pass == kEnded;
        if (!o.openers.empty()) return {};
        std::vector<Lend> out = std::move(o.borrowed);
        o.borrowed.clear();
        if (!out.empty()) ++P.serial, counts_.returned += out.size();
        for (Lend& d : out) {
            if (!stay) unseat(P.slots[d.slot]), P.slots[d.slot].moved = P.serial;
            d.expert = kNoExpert;
            if (!room) L.list.erase(std::find(L.list.begin(), L.list.end(), d.slot));
            Layer& M = layers_[d.layer];
            M.list.insert(std::upper_bound(M.list.begin(), M.list.end(), d.slot), d.slot);
        }
        return out;
    }
    // Undoes lend_to(pass, layer) where the device never recorded it: each slot goes back to its lender with the expert, owner and `since` it had, the serial still moves, and the open counts as failed, not as opened, lent, returned or short.
    // Other holders that joined keep the layer open, borrowing nothing; it allocates nothing, as lend_to reserved the lists.
    void undo_lend(uint64_t pass, uint32_t layer, bool room = false) {
        std::lock_guard<std::mutex> lock(m_);
        Layer& L = layers_.at(layer);
        Pool& P = pools_[L.pool];
        Open& o = room ? P.room : static_cast<Open&>(L);
        const auto at = std::find(o.openers.begin(), o.openers.end(), pass);
        if (at == o.openers.end() || o.borrowed.empty()) return;
        o.openers.erase(at);
        ++P.serial;
        for (const Lend& d : o.borrowed) {
            if (!room) L.list.erase(std::find(L.list.begin(), L.list.end(), d.slot));
            Layer& M = layers_[d.layer];
            M.list.insert(std::upper_bound(M.list.begin(), M.list.end(), d.slot), d.slot);
            // A wave recorded before the lend may have filled the slot since, and then the lender's expert is no longer in it.
            // A room's slots name nothing since, so an expert such a wave took from one is not put back either.
            Slot& S = P.slots[d.slot];
            if (room && !S.passed) S.layer = d.owner, S.expert = d.expert;
            if (d.expert != kNoExpert && S.layer == d.owner && S.expert == d.expert) S.seated = true, layers_[d.owner].since[d.expert] = d.since;
            S.moved = P.serial;
        }
        --(room ? counts_.rooms : counts_.opens), (room ? counts_.room_slots : counts_.lent) -= o.borrowed.size(), ++counts_.failed_opens;
        if (o.short_open) --counts_.short_lends, o.short_open = false;
        o.borrowed.clear();
    }
    // The need of `layer`'s experts as the steps recorded so far leave it, on one scale for the card: what was heard as words, and for each request with rows still to be heard what one of its card's counts adds, by the picks it will then have.
    ExpertNeed needs(uint32_t layer) {
        std::lock_guard<std::mutex> lock(m_);
        Layer& L = layers_.at(layer);
        hear(L);
        const size_t n = L.score.size();
        if (together_) {
            // The card's own count goes on from the picks heard, in the unit a pick weighs now.
            const double w = weight() / kPick;
            ExpertNeed out;
            out.words.resize(n), out.open.push_back({0, 1});
            for (size_t e = 0; e < n; ++e) out.words[e] = uint32_t(std::min(L.score[e] / w, double(1u << 30))) - (e < L.heard.size() ? L.heard[e] : 0);
            return out;
        }
        std::array<double, kTurnRows> all{};
        double live = 1;
        for (uint32_t r = 0; r < kTurnRows; ++r)
            if (runs(L, r)) all[r] = std::max(L.sum[r], (L.sent[r] + std::max(L.asked[r] * L.answer, L.part[r])) * L.width), live += requests(r);
        std::vector<double> need(n);
        weigh(L, all, need);
        // A request picks an expert at most once a row and the chance of the next one's pick is at most as much, so no need passes the word.
        const double unit = double(1u << 30) / live;
        ExpertNeed out;
        out.words.resize(n);
        for (size_t e = 0; e < n; ++e) out.words[e] = uint32_t(need[e] * unit);
        for (uint32_t r = 0; r < kTurnRows; ++r) {
            // A request that ended before its answer was whole has nothing to weigh by, and what the device still stores of it counts for nobody.
            if (!(all[r] > 0) || (!(all[r] > L.sum[r]) && !L.asked[r])) continue;
            // Whole, so coarse for a very long request, but it weighs only the picks still to be heard.
            const uint32_t weight = uint32_t(std::lround(unit * L.width * requests(r) / (all[r] * kPick)));
            for (const uint32_t row : {r, r + kTurnRows}) {
                if (row != r && !L.asked[r]) continue;
                out.open.push_back({row, weight});
                for (size_t e = 0; e < n && !L.heard.empty(); ++e) out.words[e] -= weight * L.heard[row * n + e];
            }
        }
        return out;
    }
    // A wave that moves `layer`'s experts between slots as it closes is queued, or its reader is done with it: until then the tier does not know which experts its slots hold, so lend_to takes them last.
    void move_queued(uint32_t layer) {
        std::lock_guard<std::mutex> lock(m_);
        ++layers_.at(layer).moving;
    }
    void move_filled(uint32_t layer) noexcept {
        std::lock_guard<std::mutex> lock(m_);
        --layers_[layer].moving;
    }
    // Undoes give_back(pass, layer), which returned `back`, where the device never recorded it: the layer holds the slots open again, as the device still lists them, each with the expert give_back left in it.
    // It takes `back` by move and allocates nothing: give_back's erase left the holder's room, and lend_to reserved the lists.
    void restore(uint64_t pass, uint32_t layer, std::vector<Lend>&& back, bool room = false) {
        std::lock_guard<std::mutex> lock(m_);
        Layer& L = layers_.at(layer);
        Pool& P = pools_[L.pool];
        Open& o = room ? P.room : static_cast<Open&>(L);
        o.openers.push_back(pass);
        owed_ += pass == kEnded;
        if (!back.empty()) ++P.serial, counts_.returned -= std::min<uint64_t>(counts_.returned, back.size());
        for (const Lend& d : back) {
            Layer& M = layers_[d.layer];
            if (const auto at = std::find(M.list.begin(), M.list.end(), d.slot); at != M.list.end()) M.list.erase(at);
            if (!room) L.list.insert(std::upper_bound(L.list.begin(), L.list.end(), d.slot), d.slot);
        }
        o.borrowed = std::move(back);
    }
    // The holder of what an ended pass had lent, which belongs to nobody until give_back(kEnded, ...) returns it; passes are numbered from 1.
    static constexpr uint64_t kEnded = 0;
    // Pass `pass` ended early: the layers it has open and the rooms it has are kEnded's from here on, for the next pass that records on their device to give back (Model::take_back).
    void disown(uint64_t pass) noexcept {
        std::lock_guard<std::mutex> lock(m_);
        const auto end = [&](Open& o) {
            for (uint64_t& p : o.openers)
                if (p == pass && pass != kEnded) p = kEnded, ++owed_;
        };
        for (Layer& L : layers_) end(L);
        for (Pool& P : pools_) end(P.room);
    }
    // Whether an ended pass's lends are still out.
    bool owed() const { return owed_.load() != 0; }
    // The layers pass `pass` has opened and not left, for kEnded one that several ended passes had open once for each.
    std::vector<uint32_t> opened(uint64_t pass) const {
        std::lock_guard<std::mutex> lock(m_);
        std::vector<uint32_t> out;
        for (uint32_t l = 0; l < layers_.size(); ++l)
            for (const uint64_t p : layers_[l].openers)
                if (p == pass) out.push_back(l);
        return out;
    }
    // The layer's pool's count of lends and returns, which a step's waves carry from when it was recorded (ExpertRing::Source::serial).
    uint64_t serial(uint32_t layer) const {
        std::lock_guard<std::mutex> lock(m_);
        return pools_[layers_.at(layer).pool].serial;
    }
    // Whether every slot of `layer`'s list holds an expert the layer finds there, by the waves the reader has taken.
    bool full(uint32_t layer) const {
        std::lock_guard<std::mutex> lock(m_);
        const Layer& L = layers_.at(layer);
        const std::vector<Slot>& slot = pools_[L.pool].slots;
        return std::all_of(L.list.begin(), L.list.end(), [&](uint32_t s) { return slot[s].seated && slot[s].layer == layer; });
    }
    // The layer's pool slots, ascending, as its wave scans them.
    std::vector<uint32_t> list(uint32_t layer) const {
        std::lock_guard<std::mutex> lock(m_);
        return layers_.at(layer).list;
    }

    // What a step's rows add to their picks, kPick a reply's row, which moves the clock as far through every layer; one relaxed add.
    void tick(uint64_t adds) { adds_.fetch_add(adds, std::memory_order_relaxed); }
    // A request's rows in a step: what they add to each place of a row's picks, and how many continue its reply.
    struct Rows {
        uint64_t adds = 0, replies = 0;
        bool asks = false;  // whether an end net answers it, and the rows of a reply the answer stands for, about
        double answer = 0;
    };
    // A recorded step of `layer` has the rows `of[r]` of each request r whose bit is in `turns`, which count for `needs` and for the rows between two ends before their picks are heard.
    void tell(uint32_t layer, uint64_t turns, const Rows* of) {
        std::lock_guard<std::mutex> lock(m_);
        Layer& L = layers_.at(layer);
        for (uint32_t r = 0; r < kTurnRows; ++r) {
            if (!(turns >> r & 1)) continue;
            L.sent[r] = std::max(L.sent[r], L.sum[r] / L.width - L.part[r]) + double(of[r].adds) / kPick;
            if (of[r].asks) L.asked[r] = true, L.answer = of[r].answer;
            L.replied += double(of[r].replies), L.ran[r] = true, L.replies[r] = L.replies[r] || of[r].replies;
        }
    }
    // That a history's last pass was `pass()`: while one is held, a pass may still go on from that one, so what is forecast for the step after it counts (foresee).
    // A history drops its own as its next pass begins, as it rests and as it goes, which may be after the tier.
    class Follow {
    public:
        Follow(ExpertTier& t, uint64_t pass) : alive_(t.alive_), tier_(&t), pass_(pass) {}
        ~Follow() {
            if (const auto alive = alive_.lock()) tier_->unfollowed(pass_);
        }
        Follow(const Follow&) = delete;
        Follow& operator=(const Follow&) = delete;
        uint64_t pass() const { return pass_; }
    private:
        std::weak_ptr<const void> alive_;
        ExpertTier* tier_;
        uint64_t pass_;
    };
    // Pass `pass` begins, under a number no other pass of the model has: its flight goes once it has ended and its last wave is filled.
    // It goes on from the passes `after`, whose forecasts for their next token it takes, as does every other pass that goes on from them; a prompt's pass (`prompt`) also holds back what a leaver may take (distances).
    std::shared_ptr<const Follow> begin_pass(uint64_t pass, bool prompt, const std::vector<uint64_t>& after = {}) {
        auto follow = std::make_shared<const Follow>(*this, pass);
        std::lock_guard<std::mutex> lock(m_);
        Flight f{};
        f.pass = pass, f.prompt = prompt, f.after = after, f.names.resize(layers_.size()), f.heard.resize(layers_.size()), f.came = reads_.free_ns(), f.pulls = reads_.pulls();
        // The copies are of one forecast, so they change no expert's chance (rate).
        for (const After& a : afters_)
            if (std::find(after.begin(), after.end(), a.pass) != after.end()) {
                for (size_t l = 0; l < a.names.size(); ++l) f.names[l].insert(f.names[l].end(), a.names[l].begin(), a.names[l].end()), f.heard[l] |= a.heard[l];
                f.due.push_back(a.due);
            }
        if (f.due.empty()) f.due.push_back(undue());
        afters_.push_back({pass, std::vector<std::vector<Name>>(layers_.size()), std::vector<uint8_t>(layers_.size()), undue()});
        flights_.push_back(std::move(f));
        // While a pass it goes on from still runs, that one's steps tell when this one begins.
        if (std::none_of(flights_.begin(), flights_.end(), [&](const Flight& x) { return std::find(after.begin(), after.end(), x.pass) != after.end(); })) expect(flights_.back());
        return follow;
    }
    // Pass `pass` has come to `layer`: the first wave of its step there ran, or its experts were all in slots and it has none, so a guess for that layer or an earlier one is too late.
    void come(uint64_t pass, uint32_t layer) noexcept {
        std::vector<format::ReadQueue::Id> cut;
        {
            std::lock_guard<std::mutex> lock(m_);
            reach(pass, layer, cut);
        }
        cancel(cut);
    }

    // Where a pull's bytes come from: a frame to copy from, one to read the file into first (fill), or one a read ahead is still filling (joined, until await); no frame reads the file into the ring alone.
    struct Use {
        uint8_t* frame = nullptr;
        bool fill = false, joined = false;
        bool held = false;  // a device reads the frame in place (pinned), so a wave that succeeded keeps it held past done, until release
        uint8_t* back = nullptr;  // a registered frame for the expert the pull takes the slot from, which the wave's copy back fills from the slot on the device, held and filling until release
        bool lost = false;        // the wave could not queue that copy, so release gives the frame back
        uint8_t landed = 0;       // of a joined one, a bit a stack of the frame that is whole (await)
        bool failed = false;      // of a joined one, its read failed: the frame stays held until give_up
        bool waited = false;      // it joined a read under way, which stays set once `await` ends the joining, so the ring does not count it as served from memory
        const ExpertShape* back_shape = nullptr;  // where that frame's layer lays an expert's stacks, the tier's own, which stands as no layer is added past the load
    };
    // A pull's entry word with this bit names the slot of the same pool the expert comes from, so it reads neither a frame nor a file (kernels/f32_expert_ring.h, kExpertInSlot).
    static constexpr uint32_t kInSlot = 0x40000000u;
    // The reader's call for a wave of `n` pulls of `layer`: moves the layer's record of its slots, counts each pull and gives each its Use, every frame held until done.
    // docs/src/backends-expert_tier.md, A wave's pulls, gives the pairs, and the wave's fields.
    void take(uint32_t layer, const uint32_t* pairs, size_t n, Use* uses, const ExpertWave& wave = {}) {
        std::vector<format::ReadQueue::Id> cut;  // the reads ahead this wave outranks
        std::unique_lock<std::mutex> lock(m_);
        Layer& L = layers_.at(layer);
        const uint64_t pass = wave.pass;
        const bool holds = wave.holds;
        // A wave of a pass that ended is a wave of no pass, so it opens no hold that nothing would close.
        const bool held = holds && !stopped(pass), early = held && open(pass, layer, wave.last);
        counts_.held_late += holds && !held;
        reach(pass, layer, cut);
        // Where the devices refused every frame asked so far no leaver could have one, so the pulls keep what they read.
        const bool backs = wave.backs && (counts_.pinned || !counts_.refused);
        L.stale = L.stale || L.backs != backs, L.backs = backs;
        turn_over(L, pairs, n);
        hear(L);
        for (size_t p = 0; p < n; ++p) {
            const uint32_t e = pairs[2 * p] & 0xffffu, s = pairs[2 * p] >> 16;
            const bool need = pairs[2 * p + 1] != 0, stays = pairs[2 * p + 1] & kInSlot;
            uses[p] = {};
            Came unkept, *came = &unkept;
            if (e >= L.frame.size()) continue;
            if (std::vector<Slot>& slot = pools_[L.pool].slots; s < slot.size()) {
                // The slot a close's pull leaves goes empty, also where a pass's rows were given it since, whose undo then does not put the expert back.
                if (const uint32_t from = pairs[2 * p + 1] & ~kInSlot; stays && from < slot.size()) {
                    if (slot[from].layer == layer && slot[from].expert == e) unseat(slot[from]), slot[from].expert = kNoExpert;
                    slot[from].passed |= slot[from].wiped > wave.serial;
                }
                Slot& S = slot[s];
                unseat(S);
                if (backs && S.expert != kNoExpert) taken_.push_back({p, S.layer, S.expert});
                S.layer = layer, S.expert = e, S.came = stays ? Came::slot : Came::file, came = &S.came;
                if (S.wiped > wave.serial) S.expert = kNoExpert, S.passed = true;
                if (S.moved > wave.serial) stays ? ++counts_.stayed_moved : (++L.moved_pulls, ++counts_.moved_pulls);
                else S.seated = true, L.since[e] = L.pulls;
            }
            counts_.stayed += stays;
            if (stays) continue;
            ++L.pulls;
            if (need) {
                const uint64_t now = token();
                ++counts_.misses;
                counts_.foretold += L.told[e] && now + 1 - L.told[e] <= 1;
            }
            if (const uint32_t f = L.frame[e]) {
                Frame& F = slot_[f - 1];
                // A read ahead still in flight becomes the pull's: it goes first and the wave waits for it, so no expert is read twice.
                const bool joined = F.parts != 0;
                if (F.filling && !joined) {
                    ++counts_.met_filling;
                    counts_.held_reads += held, counts_.held_passed += held;
                    continue;
                }
                ++F.pins, uses[p] = {at(f - 1), false, joined}, uses[p].waited = joined, ask(f - 1);
                *came = joined ? Came::joined : F.ahead ? Came::guess : Came::frame;
                counts_.hits += !joined;
                counts_.ahead_joined += F.ahead && joined;
                spend(F, true);
                if (joined) raise(f - 1, wave.behind ? format::ReadQueue::Class::next : held ? format::ReadQueue::Class::prompt : format::ReadQueue::Class::demand);
                if (held) {
                    counts_.held_hits += !joined;
                    if (F.stream) ++counts_.stream_used, counts_.stream_joined += joined;
                    F.kept = true, F.stream = false;
                }
                continue;
            }
            if (uint64_t& o = L.ousted[e]; need && o) counts_.ahead_regret += token() + 1 - o <= kRegret, o = 0;
            // A prompt's other pull takes only a free frame, as does a reply's where the layer copies back; another below every need held takes one the stream read before it reads past the tier.
            const bool takes = need && !held && !backs;
            // Counted together, a pull's own need is its picks alone, without its forecasts' chance.
            const double own = together_ ? L.score[e] : needed(L, e);
            size_t g = held ? room_held(layer, early) : takes ? room_for(own) : fresh();
            const bool reply = takes && g == kNone;
            if (reply) g = room_streamed();
            if (held) ++counts_.held_reads, again(L, e);
            if (g == kNone) {
                counts_.held_passed += held;
                if (takes) outrank(own, cut);
                ++counts_.passed;
                continue;
            }
            slot_[g] = {layer, e, 1, true, true, held};
            slot_[g].reply = reply;
            L.frame[e] = uint32_t(g + 1);
            ++counts_.fills, uses[p] = {at(g), true}, ask(g), *came = Came::fill;
        }
        double least = -1;
        for (const Gone& g : taken_) {
            Layer& M = layers_[g.layer];
            if (g.layer != layer) hear(M);
            if (M.frame[g.expert] || M.since[g.expert] != kOff) continue;
            ++counts_.left;
            const bool stays = pairs[2 * g.pull + 1] & kInSlot;
            if (stays && least < 0) least = free_.empty() ? least_kept() : 0;
            // The card waits for a close's copies, so a leaver needed no more than every expert the tier keeps by its one copy is not copied, though a second copy's frame could take it.
            if (stays && M.score[g.expert] <= least) {
                ++counts_.stayed_dropped;
                continue;
            }
            if (const size_t f = registered(g.layer, g.expert); f != kNone) {
                uses[g.pull].back = at(f), uses[g.pull].back_shape = &M.shape;
                if (stays) ++counts_.stayed_backs, counts_.stayed_bytes += M.shape.bytes;
            }
        }
        taken_.clear();
        pulled(pass, layer, pairs, uses, n, cut);
        if (held) stream();
        lock.unlock();
        cancel(cut);
    }
    // The card now waits for a wave begun `behind`: the reads it joined take the class of its own, as `take` gives it for a wave that is not.
    void first(const Use* uses, size_t n, const ExpertWave& wave) {
        std::lock_guard<std::mutex> lock(m_);
        const auto cls = wave.holds && !stopped(wave.pass) ? format::ReadQueue::Class::prompt : format::ReadQueue::Class::demand;
        for (size_t p = 0; p < n; ++p)
            if (uses[p].joined && slot_[index(uses[p].frame)].parts) raise(index(uses[p].frame), cls);
    }
    // Whether a joined use's read has ended, so that `await` would not wait.
    bool landed(const Use& u) {
        std::lock_guard<std::mutex> lock(m_);
        return !slot_[index(u.frame)].parts;
    }
    // Waits until a stack more of a joined use's frame is whole (Use::landed) or its reads have ended, which ends the joining, and calls `go_on` meanwhile; false once no use of the `n` is joined.
    // Where a read failed (Use::failed) the caller ends the copies that read the frame, then gives it up and reads the expert itself.
    template <class GoOn>
    bool await(Use* uses, size_t n, const GoOn& go_on) {
        std::unique_lock<std::mutex> lock(m_);
        bool any = false, news = false;
        const auto look = [&] {
            any = news = false;
            for (size_t p = 0; p < n; ++p) {
                Use& u = uses[p];
                if (!u.joined) continue;
                any = true;
                const size_t f = index(u.frame);
                const Frame& F = slot_[f];
                if (F.parts && F.landed == u.landed) continue;
                news = true, u.landed = F.landed, u.joined = F.parts != 0;
                u.failed = !u.joined && F.failed;
            }
            return news || !any;
        };
        core::wait_beside(landed_, lock, look, go_on);
        return any;
    }
    // Lets go the frame of a use whose joined read failed, once no copy reads it.
    void give_up(Use& u) {
        std::lock_guard<std::mutex> lock(m_);
        unpin(index(u.frame));
        u.frame = nullptr, u.failed = false;
    }
    // Held pass `pass` is about to run the tier's layers in their order, so the first two are read ahead before its first wave (docs/src/backends-expert_tier.md, The prompt's stream).
    void expect(uint64_t pass) {
        std::lock_guard<std::mutex> lock(m_);
        for (uint32_t l = 0; l < 2 && l < layers_.size(); ++l) hold(pass, l);
        stream();
    }
    // After the last wave of the layer's last step of held pass `pass`: with no other pass at the layer its frames rank by their need again, and go first to the next held layer.
    void close(uint64_t pass, uint32_t layer) {
        std::vector<format::ReadQueue::Id> cut;
        {
            std::lock_guard<std::mutex> lock(m_);
            for (size_t i = 0; i < holds_.size(); ++i)
                if (holds_[i].pass == pass && holds_[i].layer == layer) {
                    // A layer whose every expert was on the card had no wave that opened the next one's hold.
                    if (layer + 1 < layers_.size()) hold(pass, layer + 1);
                    shut(i, cut);
                    break;
                }
            stream();
        }
        cancel(cut);
    }
    // A held pass that ends before its layers' last steps, cancelled, faulted or its client gone, closes every layer it holds and no other pass's, with no wait.
    // Its waves still in a ring come after: its flight is marked stopped, so a wave of it holds nothing.
    void end_holds(uint64_t pass) noexcept {
        std::vector<format::ReadQueue::Id> cut;
        {
            std::lock_guard<std::mutex> lock(m_);
            shut_all(pass, cut);
            for (Flight& f : flights_)
                if (f.pass == pass) f.ended = f.stopped = true;
            land(pass, cut);
            // What it forecast for its next token came from rows that are undone.
            forget_after(pass, cut);
            stream();
        }
        cancel(cut);
    }
    // A pass left flight, run to its end or stopped: it records no wave after this, and its flight goes once the readers have filled those it has.
    void end_pass(uint64_t pass) noexcept {
        std::vector<format::ReadQueue::Id> cut;
        {
            std::lock_guard<std::mutex> lock(m_);
            for (Flight& f : flights_)
                if (f.pass == pass) f.ended = true;
            land(pass, cut);
            stream();
        }
        cancel(cut);
    }
    // A ring takes a wave of a pass in flight (ExpertRing::request), and its reader is done with one of `layer`.
    void wave_queued(uint64_t pass) noexcept {
        std::lock_guard<std::mutex> lock(m_);
        for (Flight& f : flights_)
            if (f.pass == pass) ++f.waves;
    }
    void wave_filled(uint64_t pass, uint32_t layer) noexcept {
        std::vector<format::ReadQueue::Id> cut;
        {
            std::lock_guard<std::mutex> lock(m_);
            reach(pass, layer, cut);
            for (Flight& f : flights_)
                if (f.pass == pass) --f.waves;
            if (land(pass, cut)) stream();
        }
        cancel(cut);
    }
    // After a wave's copies: each frame let go, and a filled one kept where they all succeeded, else given back.
    // A copied-back frame stays pinned and filling past done, since its copy lands on the device behind the pull's ticket, until release; one the wave did not queue, or of a failed wave, is given back there.
    void done(const Use* uses, size_t n, bool ok) {
        std::lock_guard<std::mutex> lock(m_);
        for (size_t p = 0; p < n; ++p) {
            if (uses[p].back) slot_[index(uses[p].back)].lost = !ok || uses[p].lost;
            if (!uses[p].frame) continue;
            const size_t f = index(uses[p].frame);
            Frame& F = slot_[f];
            if (!(ok && uses[p].held)) unpin(f);
            if (!uses[p].fill) continue;
            F.filling = false;
            if (ok) {
                wrote(f);
                continue;
            }
            layers_[F.layer].frame[F.expert] = 0;
            F.used = false;
            free_.push_back(f);
        }
    }
    // The queue every file read of an expert goes through, whose link is the disk's.
    format::ReadQueue& reads() const { return reads_; }
    // A registration of a frame's whole bytes for the devices, or null where a device cannot read them in place (Backend::pin_frame).
    using Pin = std::function<std::shared_ptr<void>(void*, size_t)>;
    // The tier's registrar, asked at each cached step by a device whose pull reads frames in place: the first, of `kind`, gives `make` once, and the tier's thread registers every frame through it for every device of that kind.
    // Whether the asking device's pulls read the frames in place; a device of another kind is refused and counted (Counts::other_kind), and copies through the ring.
    template <class Make>
    bool registrar(const std::type_info& kind, Make&& make) {
        if (const std::type_info* k = kind_.load(std::memory_order_acquire)) return *k == kind || refuse();
        try {
            std::call_once(beside_, [this] {
                if (!thread_.joinable()) thread_ = std::thread([this] { work(); });
            });
            std::lock_guard<std::mutex> lock(m_);
            if (!kind_.load(std::memory_order_relaxed)) {
                registrar_ = Pin(std::forward<Make>(make));
                kind_.store(&kind, std::memory_order_release);
                done_.notify_one();
            }
        } catch (const std::exception&) {
            unstarted_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        return *kind_.load(std::memory_order_acquire) == kind || refuse();
    }
    // A host wait for a wave's copies back (ExpertRing::settle), counted as done or, where the wait threw and proved nothing, as stranding its frames.
    void settled(bool ok) {
        std::lock_guard<std::mutex> lock(m_);
        ++(ok ? counts_.back_syncs : counts_.stranded);
    }
    // Once no device reads them any more: lets go the frames a wave kept held past done (Use::held), and the copies back they hold (Use::back), each kept or, lost, given back.
    void release(uint8_t* const* frames, size_t n) {
        std::lock_guard<std::mutex> lock(m_);
        for (size_t i = 0; i < n; ++i) {
            const size_t f = index(frames[i]);
            Frame& F = slot_[f];
            if (!F.back) {
                unpin(f);
                continue;
            }
            --F.pins;
            F.back = F.filling = false;
            if (!F.lost) {
                wrote(f);
                ++counts_.kept;
                continue;
            }
            ++counts_.lost;
            layers_[F.layer].frame[F.expert] = 0;
            F.used = false;
            free_.push_back(f);
        }
    }
    // How the devices' registration of a frame stands, read without the lock: it moves from asking to yes or no only while a Use holds the frame, never back.
    enum class Pinned : uint8_t { unknown, asking, yes, no };
    Pinned pinned(const uint8_t* frame) const { return state_[index(frame)].load(std::memory_order_acquire); }
    // The registration of a frame pinned() gives yes for, which stays while a Use or a release still to come holds the frame.
    std::shared_ptr<void> registration(const uint8_t* frame) const { return pin_[index(frame)].handle; }
    // A hold on a ready, pinned frame for a copy made before the expert's step asks for it: it changes no slot, need or count of a pull, and the frame keeps its expert until the hold ends, at its destructor.
    // It ends before its tier, once no copy reads the frame, and never under the tier's lock.
    class Guess {
    public:
        Guess() = default;
        Guess(Guess&& o) noexcept { swap(o); }
        Guess& operator=(Guess&& o) noexcept {
            Guess(std::move(o)).swap(*this);
            return *this;
        }
        ~Guess() {
            hold_.reset();
            if (frame_) tier_->release(&frame_, 1);
        }
        explicit operator bool() const { return frame_ != nullptr; }
        // Where the expert's first stack lies in its frame.
        const uint8_t* frame() const { return frame_; }
        // The frame's pin with the memory under it, for a copy that may fail and still run (Backend::Piece::hold).
        const std::shared_ptr<void>& hold() const { return hold_; }
        uint32_t layer() const { return layer_; }
        uint32_t expert() const { return expert_; }
        // The pass whose step of the layer it is for, and its expert's place in the forecast, 1 the first.
        uint64_t pass() const { return pass_; }
        size_t rank() const { return rank_; }
        bool is_for(const ExpertTier& t, uint32_t layer, uint64_t pass) const { return tier_ == &t && layer_ == layer && pass_ == pass; }
        // Whether the pass has come to the layer or is over, after which no copy for it starts; read without the tier's lock.
        bool late() const { return at_ && at_->load(std::memory_order_acquire) >= int64_t(layer_); }

    private:
        friend class ExpertTier;
        Guess(ExpertTier& t, uint8_t* frame, uint32_t layer, uint32_t expert, uint64_t pass, std::shared_ptr<const std::atomic<int64_t>> at, size_t rank, std::shared_ptr<void> hold)
            : tier_(&t), frame_(frame), layer_(layer), expert_(expert), pass_(pass), at_(std::move(at)), rank_(rank), hold_(std::move(hold)) {}
        void swap(Guess& o) noexcept {
            std::swap(tier_, o.tier_), std::swap(frame_, o.frame_), std::swap(layer_, o.layer_);
            std::swap(expert_, o.expert_), std::swap(pass_, o.pass_), at_.swap(o.at_), std::swap(rank_, o.rank_), hold_.swap(o.hold_);
        }
        ExpertTier* tier_ = nullptr;
        uint8_t* frame_ = nullptr;
        uint32_t layer_ = 0, expert_ = 0;
        uint64_t pass_ = 0;
        std::shared_ptr<const std::atomic<int64_t>> at_;  // the last layer its pass came to (Flight)
        size_t rank_ = 0;
        std::shared_ptr<void> hold_;
    };
    // The guess that pass `pass` picks `expert` at `layer`, or an empty one, counted by its reason: the pass has come to the layer or is over, or the expert is on the card, has no frame, is being read, or no device has pinned its frame.
    Guess guess(uint32_t layer, uint32_t expert, uint64_t pass, size_t rank) {
        std::lock_guard<std::mutex> lock(m_);
        const Layer& L = layers_.at(layer);
        const uint32_t f = L.frame.at(expert);
        const Flight* const flight = under_way(pass, layer);
        if (!flight) return ++counts_.guess_late, Guess();
        if (L.since[expert] != kOff) return ++counts_.guess_resident, Guess();
        if (!f) return ++counts_.guess_absent, Guess();
        if (slot_[f - 1].filling) return ++counts_.guess_filling, Guess();
        if (state_[f - 1].load(std::memory_order_acquire) != Pinned::yes) return ask(f - 1), ++counts_.guess_unpinned, Guess();
        ++slot_[f - 1].pins, ++counts_.guesses;
        return Guess(*this, at(f - 1) + L.shape.at[0], layer, expert, pass, flight->at, rank, pin_[f - 1].handle);
    }
    // Who copies ahead for `layer`: the planner calls it with one guess at a one-row step of the layer before, or with none given makes no guess for the layer.
    using Guesses = std::function<void(Guess)>;
    void guesses_to(uint32_t layer, Guesses to) {
        std::unique_lock<std::mutex> lock(m_);
        // A call under way ends first, so the receiver may go once this returns.
        landed_.wait(lock, [this] { return !guessing_; });
        Guesses& had = layers_.at(layer).guesses;
        guessed_ += size_t(bool(to)) - size_t(bool(had));
        had = std::move(to);
    }
    // A device guesses for `layer`, so the planner makes no guess for it.
    void guessed_by_device(uint32_t layer) {
        std::lock_guard<std::mutex> lock(m_);
        layers_.at(layer).by_device = true;
    }
    // The picks that a second run of pass `pass` made at `layer` (MoeStep::again) name that layer's experts for the pass itself, each at the share measured for its place; any thread, and false for a record that is not that run's.
    bool again(const ExpertRecord& r, uint32_t layer, uint64_t pass) {
        Forecast f{kAgainSource, {}};
        {
            std::lock_guard<std::mutex> lock(m_);
            const Layer& L = layers_.at(layer);
            std::vector<uint32_t> ids;
            for (size_t i = 0; i < std::min<size_t>(r.n(), gpu_shape::kGuessIds); ++i) ids.push_back(r.id(i));
            if (r.from() != pass || r.distance() || r.target() != layer || r.rows() != 1 || ids.empty() || r.n() > ids.size() ||
                std::any_of(ids.begin(), ids.end(), [&](uint32_t e) { return e >= L.frame.size(); }))
                return ++counts_.told_wrong, false;
            ++counts_.again_lines;
            f.p.assign(L.frame.size(), 0.0f), f.place.assign(L.frame.size(), 0);
            best_places(ids, ids.size(), f.place);
            for (const uint32_t e : ids) f.p[e] = share(L, kAgain, f.place[e]);
        }
        foresee(layer, {pass}, {f}, int(kAgain));
        return true;
    }
    // The record that pass `pass` made at `layer` for a coming layer of its own: the first of its first `most` experts that can be held goes to that layer's receiver; any thread, and false for a record that is not that pass's.
    bool foretell(const ExpertRecord& r, uint32_t layer, uint64_t pass, size_t most) {
        const uint64_t to = uint64_t(layer) + r.distance();
        Guesses give;
        {
            std::lock_guard<std::mutex> lock(m_);
            if (!tells(r, layer, pass)) return ++counts_.told_wrong, false;
            for (size_t i = 0; i < r.n(); ++i)
                if (r.id(i) >= layers_[to].frame.size()) return ++counts_.told_wrong, false;
            ++counts_.told_lines;
            Layer& T = layers_[to];
            give = T.guesses;
            // An earlier record's guess for the pass goes on while this one still names its expert.
            if (T.told_pass == pass)
                for (size_t i = 0; i < r.n(); ++i)
                    if (r.id(i) == T.told_expert) return ++counts_.told_kept, true;
        }
        for (size_t i = 0; give && i < std::min(r.n(), most); ++i)
            if (Guess g = guess(uint32_t(to), r.id(i), pass, i + 1)) {
                {
                    std::lock_guard<std::mutex> lock(m_);
                    layers_[to].told_pass = pass, layers_[to].told_expert = r.id(i);
                }
                try {
                    give(std::move(g));
                } catch (...) {
                    std::lock_guard<std::mutex> lock(m_);
                    ++counts_.guess_failed;
                }
                return true;
            }
        return true;
    }
    // Whether pass `pass` has come to `layer` or is over, after which no guess is for its step there.
    bool over(uint64_t pass, uint32_t layer) const {
        std::lock_guard<std::mutex> lock(m_);
        return !under_way(pass, layer);
    }
    // A record that was not there before the step it was for.
    void unread() {
        std::lock_guard<std::mutex> lock(m_);
        ++counts_.told_unread;
    }
    // Router-ahead's copy of `layer`'s router, n_expert rows of nin F32 values, empty for a router it cannot read; wants_router until one is given.
    bool wants_router(uint32_t layer) const {
        std::lock_guard<std::mutex> lock(m_);
        return !layers_.at(layer).routed;
    }
    // The host's copy of a router's weights, in BF16 where that holds every one of them exactly, half the bytes a forecast reads.
    class Router {
    public:
        Router() = default;
        explicit Router(std::vector<float> w) {
            if (std::all_of(w.begin(), w.end(), [](float x) { return same(bf16_to_f32(f32_to_bf16(x)), x); })) {
                half_.resize(w.size());
                std::transform(w.begin(), w.end(), half_.begin(), f32_to_bf16);
            } else {
                full_ = std::move(w);
            }
        }
        size_t size() const { return half_.size() + full_.size(); }
        bool empty() const { return size() == 0; }
        bool halved() const { return !half_.empty(); }
        // Every expert's row times `h` into `out`; both forms widen to the same floats and add them in one order, so a product's bits do not depend on the form.
        void products(const float* h, size_t nin, float* out) const {
            const size_t n = size() / nin;
            size_t e = 0;
            const auto rows = [&](const auto* w) {
                for (; e + 4 <= n; e += 4) dot<4>(w + e * nin, h, nin, out + e);
                for (; e < n; ++e) dot<1>(w + e * nin, h, nin, out + e);
            };
            halved() ? rows(half_.data()) : rows(full_.data());
        }

    private:
        static bool same(float a, float b) { return std::memcmp(&a, &b, sizeof a) == 0; }
        static __m256 eight(const float* w) { return _mm256_loadu_ps(w); }
        static __m256 eight(const uint16_t* w) { return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)w)), 16)); }
        static float widen(float x) { return x; }
        static float widen(uint16_t x) { return bf16_to_f32(x); }
        // R rows of `n` weights times x in one pass over it, two vectors of sums a row; each row is fetched a few lines early, since four rows at once are more streams than the core follows by itself.
        template <size_t R, class W>
        static void dot(const W* w, const float* x, size_t n, float* out) {
            constexpr size_t kEarly = 512 / sizeof(W);
            __m256 s[R][2];
            for (auto& r : s) r[0] = r[1] = _mm256_setzero_ps();
            size_t i = 0;
            for (; i + 16 <= n; i += 16) {
                const __m256 a = _mm256_loadu_ps(x + i), b = _mm256_loadu_ps(x + i + 8);
                for (size_t r = 0; r < R; ++r) {
                    const W* p = w + r * n + i;
                    _mm_prefetch((const char*)(p + kEarly), _MM_HINT_T0);
                    s[r][0] = _mm256_fmadd_ps(eight(p), a, s[r][0]), s[r][1] = _mm256_fmadd_ps(eight(p + 8), b, s[r][1]);
                }
            }
            for (size_t r = 0; r < R; ++r) {
                alignas(32) float v[8];
                _mm256_store_ps(v, _mm256_add_ps(s[r][0], s[r][1]));
                out[r] = (v[0] + v[4]) + (v[1] + v[5]) + (v[2] + v[6]) + (v[3] + v[7]);
                for (size_t j = i; j < n; ++j) out[r] += widen(w[r * n + j]) * x[j];
            }
        }
        std::vector<uint16_t> half_;
        std::vector<float> full_;
    };
    // How the layer ranks its router's products: score(product) + bias (empty: none), on rows normed with the weights `norm`; without a score, by the product alone.
    // Its guesses are among the first `guesses` experts of a forecast one layer ahead, a number measured for the model, or none at 0.
    struct RouterRule {
        std::vector<float> norm, bias;
        float (*score)(float) = nullptr;
        size_t guesses = 0;
    };
    void router(uint32_t layer, std::vector<float> w, size_t nin, RouterRule rule) {
        std::lock_guard<std::mutex> lock(m_);
        Layer& L = layers_.at(layer);
        L.router = Router(std::move(w)), L.nin = nin, L.rule = std::move(rule), L.routed = true;
    }
    // One more source of forecasts; every source's probabilities join by the highest.
    void predictor(std::unique_ptr<ExpertPredictor> p) {
        std::lock_guard<std::mutex> lock(m_);
        predictors_.push_back(std::move(p));
    }
    // Whether a forecast for `layer` and the `ahead` layers after it can serve now (docs/src/backends-expert_tier.md, Forecasts): one of them has an expert in its file alone, or the planner guesses for the first of those after it.
    bool serves(uint32_t layer, size_t ahead = 0) const {
        std::lock_guard<std::mutex> lock(m_);
        return may_serve(layer, ahead);
    }
    // Lends `layer`'s rows buffer to its step's forecast, or false where none can serve, or counted as busy while the planner has yet to make or drop the forecast it was last lent to, so a pass never writes rows the planner may still read.
    bool lend(uint32_t layer) {
        std::lock_guard<std::mutex> lock(m_);
        bool& lent = layers_.at(layer).lent;
        if (!may_serve(layer, kAhead)) return counts_.unserved += frames_ != 0, false;
        if (lent) return ++counts_.lent_busy, false;
        return lent = true;
    }
    // Pass `pass`'s call for its step of `layer` whose rows buffer it was lent: once `wait` returns, `h` holds the rows x nin floats that entered its router, and the planner forecasts the next layers from them (plan).
    // `ready` says without waiting whether they are there, `of` is the step's rows where `h` holds only some (spread), and `more` says the pass has more steps at the layer.
    void ahead(std::function<void()> wait, uint64_t pass, uint32_t layer, const float* h, size_t rows, size_t nin, size_t k, std::function<bool()> ready = {}, size_t of = 0, bool more = false) {
        Job j{std::move(wait), std::move(ready), layer, h, rows, nin, k, 0, pass};
        j.of = std::max(rows, of), j.more = more;
        enqueue(std::move(j));
    }
    // Whether a source needs the rows a step's router reads, which no record of a device gives it.
    bool wants_rows() const {
        std::lock_guard<std::mutex> lock(m_);
        return predictors_.size() > kOwnSources;
    }
    // Whether a record holds every row's k picks; a longer step's rows go to the planner itself (ahead).
    static bool short_step(size_t rows, size_t k) { return rows && rows <= gpu_shape::kGuessRows && k <= gpu_shape::kGuessIds; }
    // A record that a device writes at a step for layer `to`, `to` ascending over a step's.
    struct Line {
        uint32_t to;
        const uint64_t* line;
    };
    // Pass `pass`'s call as its step of `layer` records the guesses of coming layers (ExpertAhead), whose lines' first k experts a row the planner takes as they come (plan_told).
    // Once `wait` returns the first line may be there, and `ended` says that all work before them has ended.
    void ahead_told(std::function<void()> wait, std::function<bool()> ready, std::function<bool()> ended, uint64_t pass, uint32_t layer, const std::vector<Line>& lines, size_t k) {
        {
            std::lock_guard<std::mutex> lock(m_);
            if (!frames_) return;
            if (told_.size() >= kBacklog) told_.pop_front(), ++counts_.stale;
            told_.push_back({std::move(wait), std::move(ready), std::move(ended), layer, pass, ++jobs_made_, k, lines});
        }
        jobs_ready_.notify_all();
    }
    // The call after such a step: once `wait` returns, `ids` holds the k experts each of its rows picked, in the layer's lent buffer (lend), for the step's own part of a plan: calibrate and the next token.
    void ahead_own(std::function<void()> wait, std::function<bool()> ready, uint64_t pass, uint32_t layer, const uint32_t* ids, size_t rows, size_t k) {
        Job j{std::move(wait), std::move(ready), layer, nullptr, rows, 0, k, 0, pass};
        j.of = rows, j.ids = ids, j.guessed = true;
        enqueue(std::move(j));
    }
    // Lends a logits buffer of the route head that forecasts `layer`, as lend does a layer's rows: that of a held pass's `last` step at the head's layer, or the other steps'.
    bool lend_head(uint32_t layer, bool last = false) {
        std::lock_guard<std::mutex> lock(m_);
        bool& lent = layers_.at(layer).head_lent[last];
        if (!frames_ || lent) return counts_.head_busy += frames_ != 0, false;
        return lent = true;
    }
    // Pass `pass`'s call after an earlier layer's route head: once `wait` returns, `o` holds its logits of `layer`'s experts, `joined` over the step's rows where it has several, and the planner forecasts `layer` from them (plan_head).
    void ahead_head(std::function<void()> wait, uint64_t pass, uint32_t layer, const float* o, bool joined, bool last = false) {
        Job j{std::move(wait), {}, layer, o, 0, 0, 0, 0, pass};
        j.head = true, j.last = last, j.joined = joined;
        enqueue(std::move(j));
    }
    // The step's picks join each expert's need (calibrate); then the forecast of the kAhead layers after `layer` and of its next token from its router input, whose named experts consider reads ahead.
    // The newest step whose rows have come is guessed for before each of these, since a guess is worth only the time before its step.
    void plan(uint32_t layer, const float* h, size_t rows, size_t nin, size_t k, uint64_t pass, size_t of = 0, bool more = false) {
        uint64_t id;
        {
            std::lock_guard<std::mutex> lock(m_);
            id = ++jobs_made_;
        }
        Job j{{}, {}, layer, h, rows, nin, k, id, pass};
        j.of = std::max(rows, of), j.more = more;
        plan(std::move(j));
    }
    // The step a forecast is for: pass `pass`'s own, or with `next` that of every pass that goes on from it.
    struct Target {
        uint64_t pass;
        bool next = false;
    };
    // What forecast source `source`, below 8, says of a step: the chance p[e] that it picks expert e, 0 not named.
    struct Forecast {
        size_t source;
        std::vector<float> p;
        std::vector<uint8_t> place{};  // ExpertPredictor::places, or empty
    };
    // The forecasts for layer `to`'s step of `t`, each in place of what its source last gave from the same pass; a step that has come takes none, and `distance` is the layers to `to`, 0 for the next token, below 0 for one not measured.
    // With `some` they come from some of the step's rows, each place the number of them that named the expert; with `more` the pass runs more steps there.
    void foresee(uint32_t to, Target t, const std::vector<Forecast>& all, int distance = -1, bool some = false, bool more = false) {
        std::vector<format::ReadQueue::Id> cut;
        std::unique_lock<std::mutex> lock(m_);
        if (stop_) return;
        Layer& L = layers_.at(to);
        std::vector<std::vector<Said>> said(all.size());
        std::vector<uint32_t> order;
        size_t named = 0, absent = 0;
        const bool head = std::any_of(all.begin(), all.end(), [](const Forecast& f) { return f.source == kRouteHead; });
        for (uint32_t e = 0; e < L.frame.size(); ++e) {
            bool any = false;
            for (size_t i = 0; i < all.size(); ++i) {
                if (e >= all[i].p.size() || all[i].p[e] <= 0) continue;
                any = true;
                // One on the card needs no copy, so it says nothing of the chance that decides one.
                if (L.since[e] == kOff) said[i].push_back({std::min(all[i].p[e], 1.0f), e, e < all[i].place.size() ? all[i].place[e] : uint8_t(0)});
            }
            named += any, absent += any && L.since[e] == kOff && !L.frame[e];
            if (any && L.since[e] == kOff) order.push_back(e);
        }
        bool taken = false;
        // Every source's names are there before a read is given up, so one that another source names now goes on.
        const auto give = [&](std::vector<std::vector<Name>>& names, std::vector<uint8_t>& heard) {
            taken = true;
            for (const Forecast& of : all) heard[to] |= uint8_t(1u << of.source);
            for (size_t i = 0; i < all.size(); ++i) put(names.at(to), to, t.pass, all[i].source, said[i], distance, some, more);
            rate(to, names[to], cut);
        };
        for (Flight& f : flights_)
            if ((t.next ? std::find(f.after.begin(), f.after.end(), t.pass) != f.after.end() : f.pass == t.pass) && f.at->load(std::memory_order_relaxed) < int64_t(to)) give(f.names, f.heard);
        for (After& a : afters_)
            if (t.next && a.pass == t.pass) give(a.names, a.heard);
        if (distance >= 0) {
            Counts::Timely& at = counts_.timely[std::min<size_t>(size_t(distance), kAgain)];
            at.named += named, at.absent += absent;
            if (taken) at.in_time += named, at.absent_in_time += absent;
        }
        if (!taken) {
            counts_.told_late += named, counts_.head_late += head;
            return;
        }
        const uint64_t now = token();
        counts_.told += named, counts_.ahead_there += named - order.size();
        for (const Forecast& f : all)
            for (uint32_t e = 0; e < f.p.size() && e < L.frame.size(); ++e)
                if (f.p[e] > 0) L.told[e] = now + 1;
        // The prompt's stream reads for a held pass, the most needed first, so its forecast orders that and starts no read of its own.
        if (!t.next && std::any_of(holds_.begin(), holds_.end(), [&](const Hold& h) { return h.pass == t.pass; })) {
            counts_.head_streamed += head;
            stream();
            lock.unlock();
            return cancel(cut);
        }
        struct Read {
            double saves;
            uint32_t rows;  // of a step read in part, those that named it, which order equal savings
            uint32_t e;
            format::ReadQueue::Worth value;
        };
        std::vector<Read> reads;
        const auto rows = [&](uint32_t e) {
            uint32_t n = 0;
            for (const Forecast& of : all)
                if (some && e < of.place.size()) n = std::max<uint32_t>(n, of.place[e]);
            return n;
        };
        for (const uint32_t e : order) {
            if (L.frame[e]) {
                ++counts_.ahead_there;
                continue;
            }
            if (!L.sourced) continue;
            const format::ReadQueue::Worth value{L.chance[e], due_at(e, to)};
            if (const double saves = reads_.saving(value, L.shape.bytes); saves > 0) reads.push_back({saves, rows(e), e, value});
            else ++counts_.ahead_vain;
        }
        std::stable_sort(reads.begin(), reads.end(), [](const Read& x, const Read& y) { return std::tie(x.saves, x.rows) > std::tie(y.saves, y.rows); });
        for (const auto& [saves, n, e, value] : reads) {
            // The share of a read it saves is the need that saves as much.
            const size_t f = room_ahead(std::max(L.score[e], saves * certain()));
            if (f == kNone) {
                ++counts_.ahead_full;
                continue;
            }
            slot_[f] = {to, e, 0, true, true};
            slot_[f].ahead = slot_[f].forecast = true, slot_[f].value = value, slot_[f].value.tag = f;
            L.frame[e] = uint32_t(f + 1);
            slot_[f].head = std::any_of(all.begin(), all.end(), [&](const Forecast& of) { return of.source == kRouteHead && of.p[e] > 0; });
            ++counts_.ahead_reads, counts_.head_reads += slot_[f].head;
            read_ahead(f);
        }
        lock.unlock();
        cancel(cut);
    }
    // Waits until the planner and the reads ahead have nothing queued or running.
    void settle() {
        std::unique_lock<std::mutex> lock(m_);
        landed_.wait(lock, [this] { return jobs_.empty() && told_.empty() && !streaming_ && !running_; });
    }

    // Whether some of `others` experts are held in their files alone.
    bool short_of(size_t others) const {
        std::lock_guard<std::mutex> lock(m_);
        return budget_ < others;
    }
    // Reads the room again, at most every kReadEvery unless `now`: past the budget, frames nothing uses go.
    // The tier takes memory while more than the reserve and the swing is free and gives it back once less than the reserve is, so what a pass takes and returns in between moves no expert; a swing past the reserve stands in for it.
    void refresh(bool now = false) {
        const auto t = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(m_);
            if (!now && t - checked_ < kReadEvery) return;
            checked_ = t;
        }
        const std::optional<size_t> room = room_ ? room_() : std::nullopt;
        std::lock_guard<std::mutex> lock(m_);
        // The room falls as a frame's bytes arrive, not as it is made, so frames not filled yet have still to take theirs.
        const size_t held = held_ * frame_, filled = filled_ * frame_, free = room.value_or(0), sure = free - std::min(free, held - filled);
        if (!now) swing_.read(free + filled, free + held, t);
        const size_t least = std::max(reserve_, swing_.bytes()), most = least + swing_.bytes();
        budget_ = std::min(frames_ * frame_, sure > most ? held + (sure - most) : free < least ? held - std::min(held, least - free) : held);
        while ((held_ - going_) * frame_ > budget_) {
            size_t f = kNone;
            if (!free_.empty()) {
                f = free_.back();
                free_.pop_back();
            } else {
                f = victim(true);
                if (f == kNone) break;
                layers_[slot_[f].layer].frame[slot_[f].expert] = 0;
                counts_.stream_taken += slot_[f].stream;
                spend(slot_[f], false);
                slot_[f].used = slot_[f].stream = false;
            }
            // The registration goes before the memory it holds, and the next commit of the frame is asked again.
            // The thread beside the reader does both once any ask of the frame queued before is answered, so the reader waits for neither.
            if (const Pinned st = state_[f].load(std::memory_order_relaxed); st == Pinned::asking || st == Pinned::yes) {
                ++going_;
                pin_[f].going = true;
                gone_.push_back(f);
                done_.notify_one();
                continue;
            }
            state_[f].store(Pinned::unknown, std::memory_order_relaxed);
            giving_bare_.push_back(f);
            uncommitted_.push_back(f);
            filled_ -= std::exchange(written_[f], false);
            --held_, ++counts_.dropped;
        }
        decommit(giving_bare_.begin(), giving_bare_.end());
        giving_bare_.clear();
    }

    // The names given at a distance and place, 0 the next token's, and those of them their layer then picked, on the needs' scale.
    struct Tally {
        double named = 0, picked = 0;
    };
    struct Counts {
        // The forecasts' counts, in the order the expert forecast line prints them (docs/src/backends-expert_tier.md, Forecasts).
        uint64_t forecasts = 0, stale = 0, lent_busy = 0, unserved = 0, told = 0;  // steps forecast, those dropped or passed over with the planner behind, those a forecast could not serve (lend), and experts named, a layer and a step each
        uint64_t unsaid = 0, unsaid_picked = 0;                              // experts a source's nearer forecast named no more, and those of them their step then picked
        uint64_t landed_vain = 0;                                             // the bytes of whole stacks that reads ahead given up had landed, beside the queue's own (ReadQueue::Counts::vain)
        uint64_t cut_picked = 0;                                              // experts a step picked whose read ahead had been cancelled at the same token
        uint64_t ahead_again = 0;                                             // cancelled reads begun again, their expert named again before they ended
        // By layers ahead, 0 the next token: the names forecast and those that came before their step, and of both those that only the file held.
        struct Timely {
            uint64_t named = 0, in_time = 0, absent = 0, absent_in_time = 0;
        } timely[kDistances];
        uint64_t plans = 0, plan_ns = 0, product_ns = 0, told_plans = 0, told_lost = 0;  // jobs the planner ran, its time in them without its waits and that in router products, those from a device's records, and the records that were not there or not sound
        uint64_t told_late = 0;                                               // experts named for a step that had come, or for the next token of a pass nothing goes on from
        uint64_t ahead_there = 0, ahead_vain = 0, ahead_full = 0;  // of the experts named, those on a card or in a frame, and those not read for want of a saving or of a frame
        uint64_t ahead_reads = 0, ahead_used = 0, ahead_joined = 0, ahead_wasted = 0, ahead_cut = 0, ahead_failed = 0, ahead_bytes = 0;  // reads begun, those a pull used, joined while read, let go unused, cancelled and failed, and the bytes landed
        uint64_t ahead_outbid = 0;                                           // of those let go unused, the ones whose frame a likelier forecast's read took
        uint64_t ahead_blocked = 0;                                          // a reply's pulls read past the tier while an unused read ahead held a frame of less picked an expert
        uint64_t ahead_regret = 0;                                           // a reply's pulls from the file of an expert that a read ahead pushed out in the last kRegret tokens and no pull then used
        uint64_t head_forecasts = 0, head_late = 0, head_busy = 0;           // a route head's forecasts, those that came after their step, and those skipped while their logits were in use
        uint64_t head_reads = 0, head_used = 0, head_streamed = 0;           // of the reads begun those for a route head, of them those a pull used, and its forecasts that ordered the prompt's stream
        uint64_t head_served[2][4] = {};                                     // with a route head, a reply's pulls and a prompt's: of experts it named that only a file held, those served from a frame, joined while read and read from the file, and the file reads of experts it had not named
        uint64_t misses = 0, foretold = 0;                                   // a reply's pulls, and of them those a forecast named at the last token
        float some_picked[kAhead] = {};                                       // as `picked`, of a prompt's steps forecast from some of their rows
        Tally by_rows[kPlaces];                                              // and of those over all distances, by how many of the rows read named the expert
        float picked[kAhead] = {}, next_share = 0;                           // by layers ahead, 1 first, and for the next token, the share of the experts a forecast named that were then picked
        uint64_t guesses = 0, guess_resident = 0, guess_absent = 0, guess_filling = 0, guess_unpinned = 0;  // guesses held, and the experts they passed over by reason (guess)
        float again_picked[2] = {};                                               // the share of a second run's first and second places that the pass picked
        uint64_t again_lines = 0;                                                 // the steps of second runs whose picks were taken (again)
        uint64_t told_lines = 0, told_wrong = 0, told_unread = 0, told_kept = 0;  // a device's records taken, refused by a check, not there before the step they were for, and those that still named the expert of the guess before
        uint64_t guess_late = 0, guess_passed = 0, guess_failed = 0;         // guesses that came after their step's wave, steps passed over for a newer one, and guesses that threw
        uint64_t turns = 0, turns_shared = 0, turns_on = 0;  // requests started, those that found every row of picks taken and share row 0, and those that went on with their history's picks
        uint64_t warmed = 0, hits = 0, fills = 0, passed = 0, evicted = 0, dropped = 0;  // experts the load filled, pulls served, pulls kept as read, pulls read past it, experts it let go for another, frames a shrink gave back
        uint64_t held_reads = 0, held_hits = 0, held_passed = 0;             // a held pass's pulls: experts read from a file, pulls served from a frame, and of the reads those that got no frame
        uint64_t met_filling = 0;                                            // pulls that met their expert's frame still filling, from a read or a copy back, so the ring served them
        uint64_t held_again = 0;                                             // the file reads of held passes and their stream for an expert let go while one had still to come to it
        uint64_t held_ns = 0, held_disk_ns = 0;                              // the time held passes were at the tier's layers, and of it the time the disk link was busy
        // The prompt's stream: experts read ahead for held passes, and of them those used, joined while still being read, unused when their layer closed, taken by another pull, and dropped as cancelled or failed.
        uint64_t stream_reads = 0, stream_used = 0, stream_joined = 0, stream_unused = 0, stream_taken = 0, stream_dropped = 0;
        size_t streaming = 0;
        uint64_t held_late = 0;                                              // waves of a held pass that ended while they were queued, which hold nothing
        size_t held = 0, filled = 0, used = 0, budget = 0, frame = 0, reserve = 0, swing = 0;                    // frames it holds memory for, of them those whose bytes have arrived and those with an expert, and its budget and frame, the least it leaves the host and what the host's other uses take of the room and return (HostSwing), in bytes
        size_t flights = 0;                                                  // passes that have not ended or have a wave in a ring, none once each has ended and every ring drained
        size_t seated = 0;                 // of the frames with an expert's bytes, those whose expert a card slot holds too, by the slot record
        uint64_t pinned = 0, refused = 0;  // frames a device was given to read in place, and frames it refused, once a commit each
        uint64_t left = 0, kept = 0, lost = 0;                    // experts with no frame that a wave took off their card, of them those a copy back kept, and copies back lost
        // Of those that left, those offered no frame, by the nearest cause (registered): a frame not registered, the prompt rule, a frame a wave or a read holds, every frame's expert needed more, or this one not needed at all.
        uint64_t unregistered = 0, ruled = 0, busy = 0, outranked = 0, unneeded = 0;
        uint64_t stranded = 0;    // host waits for copies back that threw: their frames stay pinned and filling, never read or given back, as the copies may still land
        uint64_t back_syncs = 0;  // host waits for copies back where no ticket proved them done: a failure, a drain, a half released without its tag
        uint64_t unstarted = 0;            // the steps whose registrar threw starting, which read no frame in place (registrar)
        uint64_t other_kind = 0;           // the steps of a device of another kind than the registrar's, which read no frame in place (registrar)
        uint64_t short_lends = 0;     // open layers that found fewer slots to borrow than they asked for
        uint64_t opens = 0, lent = 0, returned = 0;  // open layers that borrowed, the slots they borrowed and the slots given back, a room's included
        uint64_t rooms = 0, room_slots = 0;          // held passes whose rows lay in lent slots (lend_room), once a device, and those slots
        uint64_t room_experts = 0, room_hot = 0;     // the experts those lends took off the card, and those of them needed more than some slot left there, a lend taken back included
        uint64_t failed_opens = 0;  // opens taken back because the device never recorded them (undo_lend), not counted in opens, lent, returned, rooms or room_slots
        uint64_t moved_pulls = 0;                    // pulls of waves recorded before a lend or return moved their slot, which name nothing there
        std::vector<uint64_t> moved_by_layer;        // those by layer
        uint64_t stayed = 0, stayed_backs = 0, stayed_moved = 0;  // experts a close moved to slots their layer keeps, of them those whose slot's last expert was copied back first, and those whose slot a later lend had moved
        uint64_t stayed_bytes = 0, stayed_dropped = 0;            // the bytes of those copies, and the last experts let go without one as the tier's least needed
        double registering_ms = 0, giving_back_ms = 0;  // what the thread beside the reader spent making those registrations, refused ones included, and what it spent dropping a shrink's registrations and memory
        size_t leaving = 0, asking = 0;    // of the frames held, those a shrink let go whose registration and memory that thread has still to give back, and those whose registration the thread beside the reader has still to make, asked or not
    };
    Counts counts() const {
        std::lock_guard<std::mutex> lock(m_);
        Counts c = counts_;
        c.product_ns = product_ns_.load(std::memory_order_relaxed);
        for (size_t i = 0; i < 2; ++i)
            if (const Tally& t = tallies_[tally(kAgain, uint8_t(i + 1))]; t.named > 0) c.again_picked[i] = float(t.picked / t.named);
        for (size_t d = 0; d < kAhead; ++d) c.picked[d] = share(d + 1), c.some_picked[d] = share(d + 1, true);
        for (size_t n = 0; n < kPlaces; ++n)
            for (size_t d = 1; d <= kAhead; ++d) c.by_rows[n].named += tallies_[tally(d, uint8_t(n + 1), true)].named / scale(), c.by_rows[n].picked += tallies_[tally(d, uint8_t(n + 1), true)].picked / scale();
        c.next_share = share(size_t(0));
        c.held = held_, c.filled = filled_, c.reserve = std::max(reserve_, swing_.bytes()), c.swing = swing_.bytes(), c.budget = budget_, c.frame = frame_, c.flights = flights_.size(), c.streaming = streaming_, c.leaving = going_, c.asking = asking_, c.other_kind = other_kind_.load(std::memory_order_relaxed), c.unstarted = unstarted_.load(std::memory_order_relaxed);
        const Span at = holds_.empty() ? held_to_ : now();
        c.held_ns += at.ns - held_from_.ns, c.held_disk_ns += at.disk - held_from_.disk;
        for (size_t f = 0; f < slot_.size(); ++f) {
            const Frame& F = slot_[f];
            c.used += F.used, c.asking += registrar_ && f >= sweep_ && unseen(f);
            c.seated += F.used && !F.filling && layers_[F.layer].since[F.expert] != kOff;
        }
        if (c.moved_pulls)
            for (const Layer& L : layers_) c.moved_by_layer.push_back(L.moved_pulls);
        return c;
    }
    // The records of `layer`'s pool's slots, those of every frame, and the frames that hold memory and no expert, copied as they stand for a check against the card's and the file's bytes.
    auto snapshot(uint32_t layer) const {
        std::lock_guard<std::mutex> lock(m_);
        return std::tuple(pools_[layers_.at(layer).pool].slots, slot_, free_);
    }
    // Bytes of the frames that lie in large pages, read from the system now for a report; nothing where it does not tell.
    std::optional<size_t> large_page_bytes() const { return core::large_page_bytes(data(), size()); }
    // Where `layer`'s expert `e` has its bytes in the tier, or null.
    const uint8_t* holds(uint32_t layer, uint32_t e) const {
        std::lock_guard<std::mutex> lock(m_);
        const uint32_t f = layers_.at(layer).frame.at(e);
        return f && !slot_[f - 1].filling ? at(f - 1) : nullptr;
    }
    // Where the last pull into a pool's slot had its expert's bytes: none since the load, another slot, a frame in memory, one a guess read ahead, one whose read ahead it joined, one it filled from the file, or the file past the tier.
    enum class Came : uint8_t { load, slot, frame, guess, joined, fill, file };
    // That of `layer`'s expert `e` in its pool's slot `s`, or nothing where the tier's record has another expert there (tools/slot_check.hpp).
    std::optional<Came> came(uint32_t layer, size_t s, uint32_t e) const {
        std::lock_guard<std::mutex> lock(m_);
        const std::vector<Slot>& slot = pools_[layers_.at(layer).pool].slots;
        if (s >= slot.size() || slot[s].layer != layer || slot[s].expert != e) return std::nullopt;
        return slot[s].came;
    }
    // Calls f(layer, expert, frame) for each frame whose expert is whole, with no pass under way, since it holds the tier's lock.
    template <class F>
    void each_frame(F&& f) const {
        std::lock_guard<std::mutex> lock(m_);
        for (size_t i = 0; i < slot_.size(); ++i)
            if (slot_[i].used && !slot_[i].filling) f(slot_[i].layer, slot_[i].expert, (const uint8_t*)at(i));
    }
    // A frame for `layer`'s expert `e` at the load, which the caller fills before any pass: inside the budget and taking no other expert's, else null.
    uint8_t* warm(uint32_t layer, uint32_t e) {
        std::lock_guard<std::mutex> lock(m_);
        Layer& L = layers_.at(layer);
        if (e >= L.frame.size()) return nullptr;
        if (L.frame[e]) return at(L.frame[e] - 1);
        const size_t f = fresh();
        if (f == kNone) return nullptr;
        slot_[f] = {layer, e, 0, true, false};
        wrote(f);
        L.frame[e] = uint32_t(f + 1);
        ++counts_.warmed;
        ask(f);
        return at(f);
    }
    // At the load, warm frames for the experts no card starts with, the routing profile's most picked first, until the budget ends; `every` takes those it never picked too, then the cards' own, which a prompt pushes out of their slots.
    // Returns the frames given, which the caller fills before any pass.
    size_t warm_ranked(bool every) {
        std::vector<std::pair<double, std::pair<uint32_t, uint32_t>>> order, cards;
        {
            std::lock_guard<std::mutex> lock(m_);
            for (uint32_t l = 0; l < layers_.size(); ++l)
                for (uint32_t e = 0; e < layers_[l].frame.size(); ++e) {
                    if (layers_[l].frame[e]) continue;
                    if (layers_[l].since[e] != kOff) cards.push_back({layers_[l].score[e], {l, e}});
                    else if (every || layers_[l].score[e] > 0) order.push_back({layers_[l].score[e], {l, e}});
                }
        }
        const auto higher = [](const auto& x, const auto& y) { return x.first > y.first; };
        std::stable_sort(order.begin(), order.end(), higher);
        std::stable_sort(cards.begin(), cards.end(), higher);
        if (every) order.insert(order.end(), cards.begin(), cards.end());
        size_t n = 0;
        for (const auto& o : order) {
            if (!warm(o.second.first, o.second.second)) break;
            ++n;
        }
        return n;
    }
    // The pages every frame lies in, which a load's writes into warm frames address.
    uint8_t* data() const { return pages_->data() + lead_; }
    size_t size() const { return frames_ * pitch_; }
    // The bytes of a frame that take memory, and the bytes from one frame to the next, whose rest never does.
    size_t frame() const { return frame_; }
    size_t pitch() const { return pitch_; }
    // Frame f, whose stacks lie at their ExpertShape::at, and the number of the frame at an address: the one place that turns either into the other.
    uint8_t* at(size_t f) const { return data() + f * pitch_; }
    size_t index(const uint8_t* frame) const { return size_t(frame - data()) / pitch_; }

private:
    static constexpr size_t kNone = ~size_t(0);
    static constexpr uint32_t kTurnRows = 1 + kExpertTurns;
    static constexpr float kCarried = 0.25f;  // the part of its last request's picks a history's next one starts with (docs/src/backends-expert_tier.md, One need)
    static constexpr uint64_t kOff = ~uint64_t(0);
    // Who holds slots lent out of their layers' lists: the held passes, the first of which borrowed `borrowed`, and whether it found fewer than it asked for, counted in short_lends.
    struct Open {
        std::vector<uint64_t> openers;
        std::vector<Lend> borrowed;
        bool short_open = false;
    };
    struct Layer : Open {                   // open while held passes run it in several steps
        std::vector<uint32_t> frame;        // by expert its frame + 1, 0 none
        size_t pool = 0;                    // the pool its slots are of
        ExpertShape shape;                  // where its experts' stacks lie in a frame
        std::vector<uint32_t> list;         // its pool slots now, ascending
        uint32_t moving = 0;                // its close's waves queued and not yet read (move_queued)
        uint64_t moved_pulls = 0;           // its pulls that named a slot moved since their wave was recorded
        std::vector<uint64_t> since;        // by expert the layer's pulls when it came into a slot, kOff while no slot holds it
        uint64_t pulls = 0;                 // the layer's pulls so far
        bool backs = false;                 // its waves copy a slot back to host memory (Backend::queue_expert_slots)
        bool stale = false;                 // a request started or ended, or its waves began or ceased to copy back, since the needs were weighed
        std::vector<double> score;          // by expert its need, the picks of it that the next step is expected to make (weigh)
        std::vector<double> outlasts;       // by expert the part of its need that comes after its card has let it go (weigh), kept where nothing is copied back
        std::vector<double> first, seen;    // by expert the profile's chance that a request picks it, and the share of the ended requests that did, the profile as the first of them
        uint32_t ended = 0;                 // those requests
        double between = kLength;           // the mean rows of replies from one request's end to the next's (count_end)
        uint32_t ends = 1;                  // the distances in it, kLength as the first
        double end_at = 0;                  // `replied` at the last one
        double width = 1;                   // picks a row
        std::vector<float> made;            // by request and expert its picks, row 0 the shared ones, in a reply's rows: exact up to 2^14 of one expert, and small, as each step goes over all of it
        std::vector<uint8_t> picked;        // the same, whether it picked the expert since it started
        std::array<double, kTurnRows> sum{}, sent{};  // by request the sum of `made`, and all it has once every recorded row is heard, in a reply's rows
        std::array<bool, kTurnRows> ran{}, replies{};  // whether a step had a row of it since it started, and a row of its reply
        double replied = 0;                 // the rows of replies its recorded steps had
        double turned = 0, turned_rows = 0, turned_at = 0;  // a reply's pulls and the rows they came in, both halving every kTurnover rows, and `replied` then (turn_over)
        const uint32_t* picks = nullptr;    // by request and expert the rows that picked it, which the layer's device adds to (heard_from), and those the needs have
        std::vector<uint32_t> heard, heard_all;  // heard_all: the picks by expert over every request
        std::vector<float> gave;            // what of `made` is a net's answer to the request, which goes as the request ends
        std::array<bool, kTurnRows> asked{};  // by request whether its answer, told as `answer` rows, is not yet heard whole, and the rows heard of it, which `sent` leaves out
        std::array<double, kTurnRows> part{};
        double answer = 0;
        std::vector<uint8_t> let;           // by expert whether a held pass's read took its frame while one had still to come to it
        const format::FileReader* file[ExpertShape::kMost]{};  // with file_at, each stack's file and first expert (source)
        uint64_t file_at[ExpertShape::kMost]{};
        bool sourced = false;               // the reads ahead may read its experts
        const void* reader = nullptr;       // the device whose ring takes its waves (bind)
        double step_ns[2]{};                // the mean free time of a step there, a reply's and a prompt's, 0 not measured (timed)
        std::vector<uint64_t> told;         // by expert the token + 1 a forecast last named it at, 0 never
        std::vector<uint64_t> dropped;      // by expert the token + 1 at which its read ahead was last cancelled, 0 once a step picked it
        std::vector<uint64_t> ousted;       // by expert the token + 1 at which a read ahead that pushed it out went unused, 0 once a pull read it again
        std::vector<float> chance;          // by expert the chance that a step still to come picks it, from every name it has (rate)
        std::array<Tally, 2 * kDistances * kPlaces> tallies{};  // the names given for its steps, by distance and place (share)
        std::vector<uint8_t> own;           // by expert its best place, from 1, among a row's picks by the layer's router at its last step, or 0
        size_t nin = 0;
        Router router;                      // router-ahead's copy, n_expert x nin
        RouterRule rule;                    // how the router ranks, for guesses
        Guesses guesses;                    // who copies the layer's guesses ahead, or none
        std::vector<uint32_t> ranked;       // its first experts in the forecast from the layer before, of the step numbered ranked_by, which its guess and that step's forecast share
        uint64_t ranked_by = 0;
        bool routed = false;
        bool by_device = false;             // a device guesses for it (guessed_by_device)
        uint64_t told_pass = 0;             // the pass a device's record last made a guess for, and its expert
        uint32_t told_expert = 0;
        bool lent = false;                  // its rows buffer is lent to a forecast the planner has not yet made or dropped
        bool head_lent[2] = {};             // the logits a route head forecasts it from are lent likewise (lend_head)
    };
    // A pool slot: the layer and expert whose bytes it holds until a pull overwrites them, and whether that layer still finds the expert there, which a lend or return ends.
    struct Slot {
        uint32_t layer = 0, expert = kNoExpert;
        bool seated = false;
        uint64_t moved = 0;  // the pool's serial at its last lend or return
        uint64_t wiped = 0;  // the pool's serial as it last went to a pass's rows (lend_room), before which no wave's expert is still there
        bool passed = false;  // such a wave took it since, or the expert it held
        Came came = Came::load;
    };
    struct Pool {
        std::vector<Slot> slots;
        uint64_t serial = 0;  // its lends and returns that moved a slot
        Open room;            // its last slots while a held pass's rows lie there
    };
    // An expert whose slot pull `pull` of a wave takes.
    struct Gone {
        size_t pull;
        uint32_t layer, expert;
    };
    struct Frame {
        uint32_t layer = 0, expert = 0, pins = 0;
        bool used = false, filling = false;
        bool kept = false;                  // a held pass pulled it or pulls it again, so no other layer's expert takes the frame until the last pass at its layer closes it
        bool back = false, lost = false;  // a copy back fills it until release, and gives it back there where lost
        bool stream = false;                // the prompt's stream read or reads it for a held pass that has not pulled it yet
        bool reply = false;                 // a reply's pull took it from the prompt's stream, which does not take it back
        bool cut = false, failed = false;   // its read was given to cancel, and a stack of it did not land
        bool ahead = false;                 // a forecast's read fills or filled it and no pull has used it yet (spend)
        bool forecast = false;              // a forecast's read fills or filled it, where false one of the prompt's stream
        bool head = false;                  // a route head named its expert as that read began
        bool again = false;                 // it was cut for want of a name and has one again (rate)
        format::ReadQueue::Worth value{};   // while that read is under way, its expert's chance and when a step comes to it (rate)
        uint32_t parts = 0;                 // the stacks of a read ahead that have not ended
        uint8_t landed = 0;                 // by bit the stacks it has read whole, which a read begun again leaves out
        format::ReadQueue::Id read[ExpertShape::kMost]{};
    };
    // A held pass at a layer it has waves at, or that it comes to next (`begun` false), whose frames then wait for it.
    struct Hold {
        uint64_t pass;
        uint32_t layer;
        bool begun = false, last = false;   // a wave of the pass came, and one of its last step there
        size_t tail = 0;                    // the experts the stream read for the pass's last closed layer that no pull used
        std::vector<uint32_t> failed;       // the experts whose read of the stream failed, left to their pulls
    };
    // The clock and the disk link's busy time, in ns.
    struct Span {
        uint64_t ns = 0, disk = 0;
    };
    // What a registered frame's handle keeps: the tier's memory, and the device's registration, which goes first.
    struct Kept {
        std::shared_ptr<core::HostPages> pages;
        std::shared_ptr<void> device;
    };
    struct Pinning {
        std::shared_ptr<void> handle;
        bool going = false;  // its drop is queued, so a registration still asked for is not made
    };

    // Linux tells the devices of a change to a whole 2 MiB block when a mapping is split inside it, which stops their queues, so no two frames share one (docs/src/backends-expert_tier.md, Giving frames back).
    static constexpr size_t kBlock = size_t(2) << 20;
    struct Job {
        std::function<void()> wait;
        std::function<bool()> ready;
        uint32_t layer;
        const float* h;
        size_t rows, nin, k;
        uint64_t id, pass;      // its number, from 1, and its pass
        bool guessed = false;   // it was guessed from, or passed over for a newer one
        size_t of = 0;          // the step's rows, past `rows` where `h` holds some of them
        bool more = false;      // the pass runs more steps at `layer` after it
        const uint32_t* ids = nullptr;  // of a step a device forecast (ahead_own), its rows' picks, k a row, in place of `h`
        bool head = false, last = false, joined = false;  // `h` is a route head's logits for the pass's step at `layer`, in the second of its buffers (lend_head), and joined over several rows
    };
    struct Told {
        std::function<void()> wait;
        std::function<bool()> ready, ended;
        uint32_t layer;
        uint64_t pass, id;
        size_t k;
        std::vector<Line> lines;
    };
    static constexpr size_t kOwnSources = 2;  // RouterAhead and History, which a device's records serve
    // The first forecast source: layer `to`'s router applied to the rows entering layer `from`'s, each of a row's first k experts at the share measured for its place at that distance (calibrate).
    struct RouterAhead final : ExpertPredictor {
        explicit RouterAhead(ExpertTier& t) : t_(t) {}
        void forecast(uint32_t from, uint32_t to, const float* h, size_t rows, size_t nin, size_t k, float* p, size_t n_expert) override {
            const Layer& L = t_.layers_[to];
            place_.assign(n_expert, 0);
            {
                // A router is given once and then kept, so it is read outside the lock.
                std::lock_guard<std::mutex> lock(t_.m_);
                if (!L.routed || L.nin != nin || L.router.size() != n_expert * nin) return;
            }
            const size_t top = std::min(k, n_expert);
            std::vector<uint32_t> ids;
            if (rows == 1 && to == from + 1 && L.ranked_by == t_.planning_ && L.ranked.size() >= top) ids.assign(L.ranked.begin(), L.ranked.begin() + ptrdiff_t(top));
            else t_.picks(from, to, h, rows, nin, k, ids);
            weigh(from, to, ids, top, t_.planned_of_ > rows, p, n_expert);
        }
        // Raises p for layer `to`'s experts `ids`, `top` a row, by the shares measured for their places; `some`: of a step read in part.
        void weigh(uint32_t from, uint32_t to, const std::vector<uint32_t>& ids, size_t top, bool some, float* p, size_t n_expert) {
            const Layer& L = t_.layers_[to];
            place_.assign(n_expert, 0);
            best_places(ids, top, place_);
            std::lock_guard<std::mutex> lock(t_.m_);
            const size_t distance = std::min<size_t>(to - from, kAhead);
            if (!some) {
                for (uint32_t e : ids) p[e] = std::max(p[e], t_.share(L, distance, place_[e]));
                return;
            }
            // Of a step read in part, the share of experts that as many of the rows read named and that any row of the step then picked (docs/src/backends-expert_tier.md, Forecasts).
            place_.assign(n_expert, 0);
            for (const uint32_t e : ids) ++place_[e];
            for (const uint32_t e : ids) p[e] = std::max(p[e], t_.share(L, distance, place_[e], true));
        }
        void forecast_next(uint32_t, const float*, size_t, size_t, size_t, float*, size_t) override { place_.clear(); }
        const std::vector<uint8_t>& places() const override { return place_; }
        ExpertTier& t_;
        std::vector<uint8_t> place_;
    };
    // The next-token source: the experts a layer's router picked at its last step, each at the share measured for its place there.
    struct History final : ExpertPredictor {
        explicit History(ExpertTier& t) : t_(t) {}
        void forecast(uint32_t, uint32_t, const float*, size_t, size_t, size_t, float*, size_t) override { place_.clear(); }
        void forecast_next(uint32_t layer, const float*, size_t, size_t, size_t, float* p, size_t n_expert) override {
            std::lock_guard<std::mutex> lock(t_.m_);
            const Layer& L = t_.layers_[layer];
            place_ = L.own;
            place_.resize(n_expert, 0);
            for (size_t e = 0; e < n_expert; ++e)
                if (place_[e]) p[e] = std::max(p[e], t_.share(L, 0, place_[e]));
        }
        const std::vector<uint8_t>& places() const override { return place_; }
        ExpertTier& t_;
        std::vector<uint8_t> place_;
    };
    // By expert, its best place in `ids`, `top` a row in the order of the row's rank.
    static void best_places(const std::vector<uint32_t>& ids, size_t top, std::vector<uint8_t>& place) {
        for (size_t i = 0; i < ids.size(); ++i) {
            const uint8_t at = uint8_t(std::min<size_t>(i % top + 1, 255));
            if (uint8_t& x = place[ids[i]]; !x || at < x) x = at;
        }
    }
    // `some`: of a step forecast from some of its rows, whose place is the number of them that named the expert.
    static size_t tally(size_t distance, uint8_t place, bool some = false) { return ((some ? kDistances : 0) + distance) * kPlaces + std::min<size_t>(place, kPlaces) - 1; }
    // The chance that layer L picks an expert named `distance` layers ahead at `place`, from 1: the share of such names it picked, joined by kPooled names at all layers' share, which starts from one name half picked; with m_ held.
    float share(const Layer& L, size_t distance, uint8_t place, bool some = false) const {
        const double name = scale();
        const Tally &own = L.tallies[tally(distance, place, some)], &all = tallies_[tally(distance, place, some)];
        // The many counts of rows are seen seldom each, so one starts from the share of all of them at its distance.
        const double start = some ? share(distance, true) : 0.5;
        return float((own.picked + kPooled * name * (all.picked + name * start) / (all.named + name)) / (own.named + kPooled * name));
    }
    // The share of the names `distance` layers ahead that were picked, over all layers and places, before any 0, or half of a step read in part; with m_ held.
    float share(size_t distance, bool some = false) const {
        Tally t;
        if (some) t = {scale(), scale() / 2};
        for (size_t i = tally(distance, 1, some); i <= tally(distance, kPlaces, some); ++i) t.named += tallies_[i].named, t.picked += tallies_[i].picked;
        return t.named > 0 ? float(t.picked / t.named) : 0.0f;
    }

    void plan(Job j) {
        planning_ = j.id, planned_of_ = j.of;
        const bool whole = j.of <= j.rows;
        guess_newest(j);
        // Some rows of a step tell neither which names it did not pick nor what its last one picked, so they measure no share and forecast no next token.
        if (j.ids) calibrate(j.pass, j.layer, std::vector<uint32_t>(j.ids, j.ids + j.rows * j.k), j.k);
        else if (whole) calibrate(j.pass, j.layer, j.h, j.rows, j.nin, j.k);
        size_t n_layers = 0;
        std::vector<ExpertPredictor*> sources;
        {
            std::lock_guard<std::mutex> lock(m_);
            n_layers = layers_.size(), ++counts_.forecasts;
            for (const auto& s : predictors_) sources.push_back(s.get());
        }
        std::vector<Forecast> all(sources.size());
        for (uint32_t to = j.layer + 1; !j.ids && to < n_layers && to <= j.layer + kAhead; ++to) {
            guess_newest(j);
            for (size_t s = 0; s < sources.size(); ++s) {
                all[s].source = s, all[s].p.assign(layers_[to].frame.size(), 0.0f);
                sources[s]->forecast(j.layer, to, j.h, j.rows, j.nin, j.k, all[s].p.data(), all[s].p.size());
                all[s].place = sources[s]->places();
            }
            foresee(to, {j.pass}, all, int(to - j.layer), !whole, j.more);
        }
        guess_newest(j);
        for (size_t s = 0; whole && s < sources.size(); ++s) {
            all[s].source = s, all[s].p.assign(layers_[j.layer].frame.size(), 0.0f);
            sources[s]->forecast_next(j.layer, j.h, j.rows, j.nin, j.k, all[s].p.data(), all[s].p.size());
            all[s].place = sources[s]->places();
        }
        if (whole) foresee(j.layer, {j.pass, true}, all, 0);
        jobs_ready_.notify_all();
    }
    // At pass `pass`'s own step of a layer: whether its router picks the experts forecast for it joins the measured shares of the distances and places they were named at, the next token's at distance 0, and the pass's names there end.
    // They stay as the layer's `own`; their need takes them from the count the layer's device keeps, which is the one count of picks.
    void calibrate(uint64_t pass, uint32_t layer, const float* h, size_t rows, size_t nin, size_t k) {
        Layer& L = layers_.at(layer);
        {
            std::lock_guard<std::mutex> lock(m_);
            if (!L.routed || L.nin != nin || L.router.empty()) return;
        }
        std::vector<uint32_t> ids;
        picks(layer, layer, h, rows, nin, k, ids);
        calibrate(pass, layer, ids, k);
    }
    void calibrate(uint64_t pass, uint32_t layer, const std::vector<uint32_t>& ids, size_t k) {
        Layer& L = layers_.at(layer);
        std::vector<uint8_t> own(L.frame.size(), 0);
        if (std::any_of(ids.begin(), ids.end(), [&](uint32_t e) { return e >= own.size(); })) return;
        best_places(ids, std::min(k, own.size()), own);
        std::vector<format::ReadQueue::Id> cut;  // cancelled once the lock is let go, since a read's end takes it
        std::unique_lock<std::mutex> lock(m_);
        hear(L);
        const double w = weight();
        for (size_t e = 0; e < own.size(); ++e)
            if (uint64_t& at = L.dropped[e]; own[e] && at) counts_.cut_picked += token() + 1 - at <= 1, at = 0;
        L.own = own;
        const auto f = std::find_if(flights_.begin(), flights_.end(), [&](const Flight& x) { return x.pass == pass; });
        if (f == flights_.end()) return;
        std::vector<Name>& names = f->names.at(layer);
        std::vector<uint8_t> said(own.size(), 0), live(own.size(), 0);
        std::vector<Places> place(own.size(), Places{});
        for (const Name& n : names) {
            said[n.expert] |= n.said, live[n.expert] |= n.p > 0 || n.pulled;
            for (size_t d = 0; d < kDistances; ++d)
                if (n.place[d]) place[n.expert][d] = n.place[d];
        }
        for (size_t e = 0; e < own.size(); ++e)
            if (said[e] && !live[e]) ++counts_.unsaid, counts_.unsaid_picked += own[e] != 0;
        for (size_t d = 0; d < kDistances; ++d)
            for (size_t e = 0; e < own.size(); ++e)
                if (place[e][d])
                    for (Tally* t : {&L.tallies[tally(d, place[e][d])], &tallies_[tally(d, place[e][d])]}) t->named += w, t->picked += own[e] ? w : 0;
        // A named expert it picks is certain until the pull, which a card's needs none of, and one it does not pick is no longer named, so its read ahead is dropped where no other step's names keep it.
        const bool past = f->at->load(std::memory_order_relaxed) > int64_t(layer);
        for (Name& n : names) n.p = own[n.expert] && !n.pulled && !past && L.since[n.expert] == kOff ? 1.0f : 0.0f, n.said = 0, n.place = {};
        rate(layer, names, cut);
        names.erase(std::remove_if(names.begin(), names.end(), [](const Name& n) { return n.p <= 0 && n.some == Places{}; }), names.end());
        lock.unlock();
        cancel(cut);
    }

    // Forecasts each coming layer from the record its line holds, the nearest first, since a read for it is the most urgent and its record is written first.
    void plan_told(const Told& j) {
        Forecast f{0, {}};
        for (const Line& at : j.lines) {
            std::optional<ExpertRecord> r;
            for (size_t spins = 1; !(r = ExpertRecord::read(at.line, j.pass)); ++spins) {
                if (spins % 64) continue;
                if (j.ended() || over(j.pass, at.to)) {
                    r = ExpertRecord::read(at.line, j.pass);
                    break;
                }
                std::this_thread::yield();
            }
            const size_t top = std::min(j.k, layers_[at.to].frame.size());
            std::vector<uint32_t> ids;
            for (size_t row = 0; r && tells(*r, j.layer, j.pass) && r->target() == at.to && r->n() && row < r->rows(); ++row)
                for (size_t i = 0; i < top; ++i) ids.push_back(r->row_id(row, i));
            if (ids.empty() || std::any_of(ids.begin(), ids.end(), [&](uint32_t e) { return e >= layers_[at.to].frame.size(); })) {
                std::lock_guard<std::mutex> lock(m_);
                ++counts_.told_lost;
                continue;
            }
            f.p.assign(layers_[at.to].frame.size(), 0.0f);
            router_ahead_->weigh(j.layer, at.to, ids, top, false, f.p.data(), f.p.size());
            f.place = router_ahead_->places();
            foresee(at.to, {j.pass}, {f}, int(at.to - j.layer));
        }
        std::lock_guard<std::mutex> lock(m_);
        ++counts_.forecasts, ++counts_.told_plans;
    }
    // Whether a record is one that pass `pass` made at `layer` for a coming layer of its own.
    bool tells(const ExpertRecord& r, uint32_t layer, uint64_t pass) const {
        return r.from() == pass && r.distance() && r.target() == uint64_t(layer) + r.distance() && r.target() < layers_.size() && r.rows() && r.rows() <= gpu_shape::kGuessRows && r.n() <= gpu_shape::kGuessIds;
    }

    // Appends the first k experts of each of `rows` rows by layer `to`'s router and its rule (RouterRule), a row that entered layer `from`'s turned by the ratio of the two layers' norm weights where both are known.
    void picks(uint32_t from, uint32_t to, const float* h, size_t rows, size_t nin, size_t k, std::vector<uint32_t>& ids) const {
        const auto t0 = std::chrono::steady_clock::now();
        // A router and its rank are given once and then kept, so they are read outside the lock.
        const RouterRule &F = layers_[from].rule, &T = layers_[to].rule;
        const Router& router = layers_[to].router;
        const size_t n = router.size() / nin, top = std::min(n, k);
        const bool turn = from != to && F.norm.size() == nin && T.norm.size() == nin;
        std::vector<float> x(turn ? nin : 0), products(n);
        std::vector<std::pair<float, uint32_t>> order(n);
        for (size_t r = 0; r < rows; ++r) {
            const float* row = h + r * nin;
            if (turn) {
                for (size_t i = 0; i < nin; ++i) x[i] = row[i] * std::clamp(T.norm[i] / (F.norm[i] == 0 ? 1.0f : F.norm[i]), -16.0f, 16.0f);
                row = x.data();
            }
            router.products(row, nin, products.data());
            for (uint32_t e = 0; e < n; ++e) {
                const float v = products[e];
                order[e] = {-(T.score ? T.score(v) + (T.bias.empty() ? 0.0f : T.bias[e]) : v), e};
            }
            std::partial_sort(order.begin(), order.begin() + top, order.end());
            for (size_t i = 0; i < top; ++i) ids.push_back(order[i].second);
        }
        product_ns_.fetch_add(uint64_t(std::chrono::nanoseconds(std::chrono::steady_clock::now() - t0).count()), std::memory_order_relaxed);
    }
    // Guesses from the newest one-row step whose rows have come, `now` or one queued after it; the steps before it are passed over, since their guesses would come later still.
    void guess_newest(Job& now) {
        uint64_t newest = now.id;
        // Steps end in the order they were queued, so the first one not ready ends the search.
        for (;;) {
            std::function<bool()> ready;
            uint64_t id = 0;
            {
                std::lock_guard<std::mutex> lock(m_);
                if (!guessed_) return;
                const auto q = std::find_if(jobs_.begin(), jobs_.end(), [&](const Job& x) { return x.id > newest && x.rows == 1 && !x.guessed; });
                if (q != jobs_.end()) ready = q->ready, id = q->id;
            }
            if (!ready || !ready()) break;
            newest = id;
        }
        Job j{};
        {
            std::lock_guard<std::mutex> lock(m_);
            const auto take = [&](Job& q) {
                if (q.id > newest || q.rows != 1 || q.guessed) return;
                q.guessed = true;
                if (q.id == newest) j = q;
                else ++counts_.guess_passed;
            };
            take(now);
            for (Job& q : jobs_) take(q);
            if (!j.id) return;
            guessing_ = j.id;
        }
        // A guess only saves time, so one that throws is no guess: its hold ends with it and the forecasts go on.
        try {
            guess_from(j);
        } catch (const std::exception&) {
            std::lock_guard<std::mutex> lock(m_);
            ++counts_.guess_failed;
        }
        {
            std::lock_guard<std::mutex> lock(m_);
            guessing_ = 0;
            // The queue let the step go meanwhile, so its rows go back here.
            if (j.id != now.id && std::none_of(jobs_.begin(), jobs_.end(), [&](const Job& q) { return q.id == j.id; })) layers_[j.layer].lent = false;
        }
        landed_.notify_all();
    }
    // Hands over the first of the forecast's experts for the step after j's that can be held, among as many as the next layer's RouterRule lets it guess.
    void guess_from(const Job& j) {
        const uint32_t to = j.layer + 1;
        Guesses give;
        {
            std::lock_guard<std::mutex> lock(m_);
            if (to >= layers_.size()) return;
            const Layer& T = layers_[to];
            if (!T.guesses || T.by_device || !T.rule.guesses || T.router.empty() || T.router.size() != T.frame.size() * j.nin) return;
            if (!under_way(j.pass, to)) return void(++counts_.guess_late);
            give = T.guesses;
        }
        Layer& T = layers_[to];
        T.ranked.clear(), T.ranked_by = 0;
        picks(j.layer, to, j.h, 1, j.nin, std::max(j.k, T.rule.guesses), T.ranked);
        T.ranked_by = j.id;
        for (size_t i = 0; i < T.rule.guesses && i < T.ranked.size(); ++i) {
            if (Guess g = guess(to, T.ranked[i], j.pass, i + 1)) return give(std::move(g));
            if (over(j.pass, to)) return;
        }
    }
    // By layer, when a step comes to it on the read queue's free clock (ReadQueue::free_ns), which the queue reads as it picks.
    using Due = std::vector<std::atomic<int64_t>>;
    // An expert that forecast source `source` named from pass `from` for one step: the chance it gave, 0 once that no longer counts, and a bit for each distance it was named at.
    // By distance the place its forecast named it at (ExpertPredictor::places), or 0.
    using Places = std::array<uint8_t, kDistances>;
    struct Name {
        uint64_t from;
        float p;
        uint16_t expert;
        uint8_t source, said;
        Places place{};
        bool pulled = false;  // the step's wave pulled it
        bool absent = false;  // only the file held the expert when the source named it
        Places some{};        // the same for a step forecast from some of its rows: by distance how many of them named it, still to be measured (learn)
        uint32_t count = 0;   // the device's count of its picks when such a forecast first named it
        float best = 0;       // the best chance the pass's steps gave it from the newest distance that named it, `best_at`
        int8_t best_at = -1;
    };
    struct Said {
        float p;
        uint32_t expert;
        uint8_t place;
    };
    // `source`'s forecast from pass `from`, its experts with their chances, takes the place of its last one among one step's names at `layer`, whose distances stay to be measured; with m_ held.
    // Where the pass runs several steps `distance` layers before, each adds its names, and what only farther layers named ends with the last of them, the one without `more`.
    void put(std::vector<Name>& names, uint32_t layer, uint64_t from, size_t source, const std::vector<Said>& order, int distance, bool some, bool more) {
        const Layer& L = layers_[layer];
        const uint8_t said = distance < 0 || some ? 0 : uint8_t(1u << distance);
        const int8_t at_distance = int8_t(distance);
        place_.assign(L.frame.size(), 0);
        for (size_t i = 0; i < names.size(); ++i)
            if (names[i].from == from && names[i].source == source) {
                // One not measured and the next token's come once, or whole again.
                if (distance <= 0) names[i].best = 0;
                place_[names[i].expert] = uint32_t(i + 1);
            }
        for (const auto& [q, e, at] : order) {
            if (!place_[e]) names.push_back({from, 0, uint16_t(e), uint8_t(source), said}), names.back().absent = missing(L, e), place_[e] = uint32_t(names.size());
            Name& n = names[place_[e] - 1];
            n.said |= said;
            n.best = n.best_at == at_distance ? std::max(n.best, q) : q, n.best_at = at_distance;
            n.p = std::max(n.p, n.best);
            if (some) {
                if (n.some == Places{} && L.picks) n.count = picks_now(L, e);
                n.some[size_t(distance)] = std::max(n.some[size_t(distance)], at);
            } else if (distance >= 0) {
                n.place[size_t(distance)] = at;
            }
        }
        for (size_t i = 0; !more && i < names.size(); ++i)
            if (names[i].from == from && names[i].source == source) names[i].p = names[i].best_at == at_distance ? names[i].best : 0;
    }
    static uint32_t picked_now(const Layer& L, size_t at, std::memory_order order = std::memory_order_relaxed) { return reinterpret_cast<const std::atomic<uint32_t>*>(L.picks + at)->load(order); }
    // Whether the kHeardAlike counts from `at` on are all heard: a request's step picks few of a layer's experts, so most of its row is, and it is read two counts at a time.
    static constexpr size_t kHeardAlike = 8;
    static bool heard_alike(const Layer& L, size_t at) {
        const uint32_t* const now = L.picks + at;
        if (reinterpret_cast<uintptr_t>(now) % sizeof(uint64_t)) return false;
        uint64_t differ = 0;
        for (size_t i = 0; i < kHeardAlike; i += 2) {
            uint64_t was;
            std::memcpy(&was, L.heard.data() + at + i, sizeof(was));
            differ |= reinterpret_cast<const std::atomic<uint64_t>*>(now + i)->load(std::memory_order_relaxed) ^ was;
        }
        return !differ;
    }
    // Every request's picks of expert e, as its device counted them so far: those heard, and what the running ones' and the shared row have since.
    uint32_t picks_now(const Layer& L, size_t e) const {
        uint32_t all = L.heard_all[e];
        for (uint32_t r = 0; r < kTurnRows; ++r)
            if (const size_t at = r * L.score.size() + e; !r || rows_[r].live) all += picked_now(L, at) - L.heard[at];
        return all;
    }
    // A pass has run all its rows at `layer`: whether any of them picked the experts some of its rows named joins the shares measured by how many named them, one name a distance; with m_ held.
    // The device's own count tells it, so another pass's pick there since counts too (docs/src/backends-expert_tier.md, Forecasts).
    void learn(uint32_t layer, std::vector<Name>& names) {
        Layer& L = layers_[layer];
        const double w = weight();
        for (Name& n : names) {
            if (n.some == Places{}) continue;
            const bool picked = L.picks && picks_now(L, n.expert) != n.count;
            for (size_t d = 0; L.picks && d < kDistances; ++d)
                if (n.some[d])
                    for (Tally* t : {&L.tallies[tally(d, n.some[d], true)], &tallies_[tally(d, n.some[d], true)]}) t->named += w, t->picked += picked ? w : 0;
            n.some = {};
        }
    }
    // The experts of `names`, of `layer`, take the chance that all their names together give: a forecast given to several passes counts once, and forecasts of several sources or passes join by the chance that not all miss.
    // One that nothing names any more has its read ahead dropped, its ids in `cut`; with m_ held.
    void rate(uint32_t layer, const std::vector<Name>& names, std::vector<format::ReadQueue::Id>& cut) {
        Layer& L = layers_[layer];
        said_.clear();
        // Only the experts of `names` are rated, so the names of others, most of them where many requests run, are passed over.
        miss_.assign(L.frame.size(), -1.0), due_.assign(L.frame.size(), nullptr);
        for (const Name& of : names) miss_[of.expert] = 1.0;
        const auto join = [&](const std::vector<Name>& all, const std::shared_ptr<Due>& due) {
            for (const Name& n : all) {
                if (n.p <= 0 || miss_[n.expert] < 0) continue;
                said_.push_back(n);
                // The first of the steps that name it is the one its read has to be there for.
                const std::shared_ptr<Due>*& first = due_[n.expert];
                if (!first || (*due)[layer].load(std::memory_order_relaxed) < (**first)[layer].load(std::memory_order_relaxed)) first = &due;
            }
        };
        for (const Flight& f : flights_) join(f.names[layer], f.due.front());
        for (const After& a : afters_) join(a.names[layer], a.due);
        // The copies of one forecast's name lie together, the highest first, which counts.
        std::sort(said_.begin(), said_.end(), [](const Name& x, const Name& y) { return std::tie(x.expert, x.from, x.source, y.p) < std::tie(y.expert, y.from, y.source, x.p); });
        for (size_t i = 0; i < said_.size(); ++i) {
            const Name& n = said_[i];
            if (!i || n.expert != said_[i - 1].expert || n.from != said_[i - 1].from || n.source != said_[i - 1].source) miss_[n.expert] *= 1.0 - double(n.p);
        }
        for (const Name& of : names) {
            const float p = L.chance[of.expert] = float(1.0 - miss_[of.expert]);
            if (!L.frame[of.expert]) continue;
            Frame& F = slot_[L.frame[of.expert] - 1];
            if (!F.ahead) continue;
            if (F.parts) {
                F.again = F.again || (F.cut && F.value.chance <= 0 && p > 0);
                F.value.chance = p;
                if (p > 0) F.value.due = due_at(of.expert, layer);
                for (const format::ReadQueue::Id id : F.read)
                    if (id && !F.cut) reads_.value(id, F.value);
            }
            if (p <= 0) drop(L.frame[of.expert] - 1, cut);
        }
    }
    // The planner's forecast of pass j.pass's step at layer j.layer from a route head's logits: each expert at its chance, which foresee weighs, but for those below kLeast.
    void plan_head(const Job& j) {
        Forecast f{kRouteHead, {}};
        {
            std::lock_guard<std::mutex> lock(m_);
            ++counts_.head_forecasts;
            f.p.assign(j.h, j.h + layers_[j.layer].frame.size());
        }
        for (float& v : f.p) {
            v = j.joined ? 1.0f - std::exp(-v) : 1.0f / (1.0f + std::exp(-v));
            if (v < kLeast) v = 0;
        }
        foresee(j.layer, {j.pass}, {f});
    }
    // A buffer a job reads goes back to its layer; with m_ held.
    void give_back(const Job& j) { (j.head ? layers_[j.layer].head_lent[j.last] : layers_[j.layer].lent) = false; }
    // Hands the planner a job, the oldest let go past kBacklog.
    void enqueue(Job j) {
        {
            std::lock_guard<std::mutex> lock(m_);
            if (jobs_.size() >= kBacklog) {
                // Rows a guess is being made from go back once it is made (guess_newest).
                if (jobs_.front().id != guessing_) give_back(jobs_.front());
                jobs_.pop_front(), ++counts_.stale;
            }
            j.id = ++jobs_made_;
            jobs_.push_back(std::move(j));
        }
        jobs_ready_.notify_all();
    }
    // When the first step comes that names expert e of `layer`, as rate last found it.
    std::shared_ptr<const std::atomic<int64_t>> due_at(uint32_t e, uint32_t layer) const { return due_[e] ? std::shared_ptr<const std::atomic<int64_t>>(*due_[e], &(**due_[e])[layer]) : nullptr; }
    // A wave of pass `pass` pulled the experts of `pairs`, each served as `uses` says, so its own names of them end; with m_ held.
    void pulled(uint64_t pass, uint32_t layer, const uint32_t* pairs, const Use* uses, size_t n, std::vector<format::ReadQueue::Id>& cut) {
        for (Flight& f : flights_) {
            if (f.pass != pass) continue;
            const bool head = f.heard[layer] >> kRouteHead & 1;
            if (f.names[layer].empty() && !head) continue;
            for (size_t p = 0; p < n; ++p) {
                bool named = false, told = false;
                for (Name& x : f.names[layer]) {
                    if ((pairs[2 * p] & 0xffffu) != x.expert) continue;
                    if (x.source == kRouteHead) told = true, named = x.absent;
                    x.p = 0, x.pulled = true;
                }
                if (!head) continue;
                const bool frame = uses[p].frame && !uses[p].fill;
                if (!frame) ++counts_.head_served[!pairs[2 * p + 1]][told ? 2 : 3];
                else if (named) ++counts_.head_served[!pairs[2 * p + 1]][uses[p].joined];
            }
            rate(layer, f.names[layer], cut);
        }
    }
    // One step's names end, their distances still to be measured; with m_ held.
    void forget(uint32_t layer, std::vector<Name>& names, std::vector<format::ReadQueue::Id>& cut) {
        bool any = false;
        for (Name& n : names) any = any || n.p > 0, n.p = 0;
        if (any) rate(layer, names, cut);
    }
    // No pass goes on from `pass` any more: what is forecast for its next token ends, but for the passes that went on; with m_ held.
    void forget_after(uint64_t pass, std::vector<format::ReadQueue::Id>& cut) {
        const auto a = std::find_if(afters_.begin(), afters_.end(), [&](const After& x) { return x.pass == pass; });
        if (a == afters_.end()) return;
        for (uint32_t l = 0; l < a->names.size(); ++l) forget(l, a->names[l], cut);
        afters_.erase(a);
    }
    void unfollowed(uint64_t pass) noexcept {
        std::vector<format::ReadQueue::Id> cut;
        {
            std::lock_guard<std::mutex> lock(m_);
            forget_after(pass, cut);
        }
        cancel(cut);
    }
    // The planner thread: each step's forecast once its rows are in host memory.
    void plans() {
        for (;;) {
            Job j;
            Told t;
            std::function<bool()> ready;
            uint64_t first = 0;
            {
                std::unique_lock<std::mutex> lock(m_);
                jobs_ready_.wait(lock, [this] { return stop_ || !jobs_.empty() || !told_.empty(); });
                if (stop_) return;
                if (!told_.empty()) ready = told_.front().ready, first = told_.front().id;
            }
            // Records that are there go before every other job, since theirs are the forecasts with the least time left; else the jobs go in their order.
            const bool there = ready && ready();
            {
                std::lock_guard<std::mutex> lock(m_);
                if (!told_.empty() && ((there && told_.front().id == first) || jobs_.empty() || told_.front().id < jobs_.front().id)) t = std::move(told_.front()), told_.pop_front();
                else if (!jobs_.empty()) j = std::move(jobs_.front()), jobs_.pop_front();
                else continue;
                ++running_;
            }
            (t.wait ? t.wait : j.wait)();
            const auto t0 = std::chrono::steady_clock::now();
            if (t.wait) plan_told(t);
            else if (j.head) plan_head(j);
            else plan(j);
            {
                std::lock_guard<std::mutex> lock(m_);
                ++counts_.plans, counts_.plan_ns += uint64_t(std::chrono::nanoseconds(std::chrono::steady_clock::now() - t0).count());
                --running_;
                if (!t.wait) give_back(j);
            }
            landed_.notify_all();
        }
    }

    static size_t span(size_t frame, size_t frames) {
        const size_t blocks = frame / kBlock + (frame % kBlock != 0);
        if (!frame || blocks > (SIZE_MAX - kBlock) / kBlock / std::max<size_t>(frames, 1)) throw std::runtime_error("expert tier: no frame, or more frames than an address space holds");
        return blocks * kBlock * frames;
    }
    double clock() const { return layers_.empty() ? 0.0 : double(adds_.load(std::memory_order_relaxed)) / kPick / double(layers_.size()); }
    uint64_t token() const { return uint64_t(clock()); }
    // Whether the request of a row of picks ranks experts; row 0 also takes the picks of steps that name none.
    bool runs(const Layer& L, uint32_t row) const { return rows_[row].live || (!row && L.ran[0]); }
    double requests(uint32_t row) const { return std::max<uint32_t>(rows_[row].live, 1); }
    // The layer's pulls a row of a reply join their mean; a prompt's pulls and rows are none of it, since they come in one step.
    // Rows told of at once count as faded one by one, or a long stretch without a pull would outweigh the rows after it.
    void turn_over(Layer& L, const uint32_t* pairs, size_t n) {
        const double now = L.replied, rows = now - L.turned_at, keep = std::exp2(-rows / kTurnover);
        size_t pulls = 0;
        for (size_t p = 0; p < n; ++p) pulls += pairs[2 * p + 1] == 1;
        L.turned = L.turned * keep + double(pulls), L.turned_rows = L.turned_rows * keep + (1 - keep) / (1 - std::exp2(-1 / kTurnover)), L.turned_at = now;
    }
    // Adds the picks its layer's device counted since the last call; a count only grows, modulo 2^32, so one read late or before another is added by the next call.
    void hear(Layer& L) {
        bool more = false;
        for (uint32_t r = 0; r < kTurnRows; ++r)
            if (!r || rows_[r].live) more = hear(L, r, true) || more;
        if (more || L.stale) weigh(L);
    }
    // The same of one request's row, and whether there were any; without `counts` they are nobody's.
    bool hear(Layer& L, uint32_t row, bool counts) {
        if (L.heard.empty()) return false;
        const size_t n = L.score.size(), from = row * n, answers = ExpertSlots::answers_at(n) + from, whole = ExpertSlots::whole_at(n) + row;
        // An answer is counted whole after its last word, so those counted here are read below in full.
        const uint32_t ends = picked_now(L, whole, std::memory_order_acquire);
        if (ends != std::exchange(L.heard[whole], ends)) L.asked[row] = false;
        const auto grown = [&](size_t at) {
            const uint32_t now = picked_now(L, at);
            const int32_t more = int32_t(now - L.heard[at]);
            return more > 0 ? (L.heard[at] = now, uint32_t(more)) : 0u;
        };
        const double w = together_ ? weight() / kPick : 0;
        uint64_t all = 0, given = 0;
        for (size_t b = 0; b < n; b += kHeardAlike) {
            const size_t end = std::min(b + kHeardAlike, n);
            if (end - b == kHeardAlike && heard_alike(L, from + b) && (L.answer <= 0 || heard_alike(L, answers + b))) continue;
            for (size_t e = b; e < end; ++e) {
                const uint32_t more = grown(from + e), said = L.answer > 0 ? grown(answers + e) : 0;
                L.heard_all[e] += more;
                // Counted together no pick is nobody's, those of a layer put back to its homes included (reseat).
                if (together_) L.score[e] += double(more) * w;
                if (!counts || !(more || said)) continue;
                // An answer weighs in its own request as picks do, and is none.
                L.made[from + e] += float(more + said) / kPick, L.gave[from + e] += float(said) / kPick;
                if (more) L.picked[from + e] = 1;
                all += more + said, given += said;
            }
        }
        L.sum[row] += double(all) / kPick;
        L.part[row] += double(given) / kPick / L.width;
        // What an answer adds in all is known once it is heard whole.
        if (!L.asked[row]) L.sent[row] += std::exchange(L.part[row], 0.0);
        return all > 0;
    }
    // The need of every expert (docs/src/backends-expert_tier.md, One need): of each running request its share of the request's picks, times the picks of a row, and the chance that the request after it picks the expert, over the rows until then.
    // Those are a row of each request that replies, against the rows of replies from one end to the next in the mean or those since the last end, whichever are more.
    void weigh(Layer& L) {
        L.stale = false;
        // Counted together, the picks were added as they were heard (hear).
        if (together_) return;
        weigh(L, L.sum, L.score);
        // Where a card's expert is copied back its frame ranks by the need itself (needed).
        if (L.backs) return;
        // A card's expert stays while the layer's slots turn over once from its last pick, so it is read again only where the next pick comes later than that.
        // The mean of pulls falls to 0 over many rows without one, and an infinite turn would make no need not a number.
        const double turn = double(L.list.size()) * L.turned_rows / std::max(L.turned, 1e-9) / replying(L);
        for (size_t e = 0; e < L.score.size(); ++e) L.outlasts[e] = L.score[e] * std::exp(-L.score[e] * turn);
    }
    // The rows of replies in a step, one of each request that replies, those still in their prompt left out, and 1 where none does.
    double replying(const Layer& L) const {
        double all = 0;
        for (uint32_t r = 0; r < kTurnRows; ++r)
            if (rows_[r].live && L.replies[r]) all += requests(r);
        return std::max(all, 1.0);
    }
    // Adds to `need` what each request's next row picks of the experts if it goes on as it has, by its picks in all, `sum`; one whose sum is 0 adds nothing.
    void own_shares(const Layer& L, const std::array<double, kTurnRows>& sum, double* need) const {
        const size_t n = L.score.size();
        for (uint32_t r = 0; r < kTurnRows; ++r) {
            if (!runs(L, r) || !(sum[r] > 0)) continue;
            const double share = L.width * requests(r) / sum[r];
            const float* const made = L.made.data() + r * n;
            for (size_t e = 0; e < n; ++e) need[e] += share * made[e];
        }
    }
    void weigh(const Layer& L, const std::array<double, kTurnRows>& sum, std::vector<double>& need) const {
        const size_t n = need.size();
        std::fill(need.begin(), need.end(), 0.0);
        own_shares(L, sum, need.data());
        // The mean is floored and not each distance, since requests that end together leave no row between them.
        const double next = replying(L) / std::max({L.between, L.replied - L.end_at, 1.0});
        // By then one of the running requests has ended, any as likely, so `seen` counts here as that end will leave it (leave).
        double ran = 0;
        for (uint32_t r = 0; r < kTurnRows; ++r)
            if (runs(L, r) && L.ran[r]) ran += requests(r);
        const double part = ran ? 1.0 / std::min(L.ended + 1, kRecent) : 0.0;
        for (size_t e = 0; e < n; ++e) need[e] += next * (1 - part) * L.seen[e];
        for (uint32_t r = 0; r < kTurnRows; ++r) {
            if (!runs(L, r) || !L.ran[r]) continue;
            const double share = next * part * requests(r) / ran;
            const uint8_t* const picked = L.picked.data() + r * n;
            for (size_t e = 0; e < n; ++e) need[e] += share * picked[e];
        }
    }
    // The layer's needs are the profile's alone.
    void start_over(Layer& L) {
        L.seen = L.first, L.seen.resize(L.score.size(), 0.0);
        L.ended = !L.first.empty(), L.ends = 1, L.between = kLength, L.end_at = L.replied;
        std::fill(L.made.begin(), L.made.end(), 0.0f), std::fill(L.picked.begin(), L.picked.end(), uint8_t(0));
        std::fill(L.gave.begin(), L.gave.end(), 0.0f);
        L.sum = L.sent = L.part = {}, L.asked = {}, L.ran = L.replies = {};
        weigh(L);
    }
    // A request starts on `row`, with a part of its history's last picks (`from`) or without any.
    void begin(Layer& L, uint32_t row, const Picks* from = nullptr) {
        const size_t n = L.score.size();
        std::fill_n(L.picked.begin() + std::ptrdiff_t(row * n), n, uint8_t(0));
        const size_t l = size_t(&L - layers_.data());
        for (size_t e = 0; e < n; ++e) L.made[row * n + e] = from ? from->made[from->at[l] - n + e] * kCarried : 0.0f;
        L.sum[row] = from ? from->sum[l] * kCarried : 0.0;
        if (!L.gave.empty()) std::fill_n(L.gave.begin() + std::ptrdiff_t(row * n), n, 0.0f);
        L.asked[row] = false, L.part[row] = 0;
        L.ran[row] = L.replies[row] = false, L.sent[row] = L.sum[row] / L.width, L.stale = true;
    }
    // A request ends: its picks leave the need, `kept` taking a copy, and the experts it picked join what every request starts from.
    // The shared row keeps no copy and gives up an equal part of its picks with each of its requests, since nothing says whose they are, and the rest with the last.
    void end_turn(uint32_t row, Picks* kept) {
        std::lock_guard<std::mutex> lock(m_);
        for (Layer& L : layers_) hear(L, row, true);
        if (kept) copy_picks(row, *kept);
        for (Layer& L : layers_) {
            if (L.ran[row]) count_end(L);
            if (row) leave(L, row);
            else if (rows_[0].live > 1) share_out(L);
            else leave(L, 0), begin(L, 0);
        }
        --rows_[row].live, rows_[row].freed = ++freed_;
        // Row 0 also has the picks of steps that name no request, which go once none runs.
        if (std::all_of(rows_.begin(), rows_.end(), [](const TurnRow& r) { return !r.live; }))
            for (Layer& L : layers_) hear(L, 0, true), leave(L, 0), begin(L, 0);
        for (Layer& L : layers_) L.stale = true;
    }
    std::shared_ptr<Picks> room_for_picks() const {
        const auto p = std::make_shared<Picks>();
        size_t n = 0;
        for (const Layer& L : layers_) p->at.push_back(n += L.score.size());
        p->made.resize(n), p->sum.resize(layers_.size());
        return p;
    }
    void copy_picks(uint32_t row, Picks& to) const {
        for (size_t l = 0; l < layers_.size(); ++l) {
            const Layer& L = layers_[l];
            const size_t n = L.score.size();
            float* const out = to.made.data() + (to.at[l] - n);
            std::copy_n(L.made.begin() + std::ptrdiff_t(row * n), n, out), to.sum[l] = L.sum[row];
            for (size_t e = 0; e < (L.gave.empty() ? 0 : n); ++e)
                if (const float gave = L.gave[row * n + e]; gave > 0) out[e] = std::max(0.0f, out[e] - gave), to.sum[l] = std::max(0.0, to.sum[l] - double(gave));
        }
    }
    // A copy of a running request's picks, those its layers' devices counted by now with them.
    std::shared_ptr<Picks> picks_of(uint32_t row) {
        std::lock_guard<std::mutex> lock(m_);
        std::shared_ptr<Picks> p = room_for_picks();
        for (Layer& L : layers_) L.stale = hear(L, row, true) || L.stale;
        copy_picks(row, *p);
        return p;
    }
    void share_out(Layer& L) {
        const double left = 1 - 1 / requests(0);
        for (size_t e = 0; e < L.score.size(); ++e) L.made[e] = float(L.made[e] * left);
        L.sum[0] *= left, L.sent[0] *= left;
    }
    // Another request comes as often as one ends, a prompt alone too.
    static void count_end(Layer& L) {
        L.between += (L.replied - L.end_at - L.between) / std::min(++L.ends, kRecent), L.end_at = L.replied;
    }
    void leave(Layer& L, uint32_t row) {
        if (!L.ran[row]) return;
        const size_t n = L.score.size();
        const double part = 1.0 / std::min(++L.ended, kRecent);
        for (size_t e = 0; e < n; ++e) L.seen[e] += part * (double(L.picked[row * n + e] != 0) - L.seen[e]);
    }
    // A step's weight now in what the forecasts' names proved right; past 2^512 every count is scaled down, which keeps their shares.
    double weight() {
        const double t = clock();
        if (t - t0_ > 512 * kHalfLife) {
            const double down = std::exp2(-(t - t0_) / kHalfLife);
            for (Layer& L : layers_) {
                for (Tally& x : L.tallies) x.named *= down, x.picked *= down;
                if (!together_) continue;
                for (double& x : L.score) x *= down;
            }
            for (Tally& x : tallies_) x.named *= down, x.picked *= down;
            t0_ = t;
        }
        return scale();
    }
    double scale() const { return std::exp2((clock() - t0_) / kHalfLife); }
    // The need of an expert every token picks, which the chances are shares of.
    double certain() const {
        if (!together_) return 1;
        const double first = std::exp2(-t0_ / kHalfLife);
        return first + kHalfLife / std::log(2.0) * (scale() - first);
    }
    // Frame F's need: its expert's, raised and never lowered by its forecasts' chance that a step picks it, both in picks a step.
    double worth(const Frame& F) const { return needed(layers_[F.layer], F.expert); }
    // Where nothing is copied back, a card's expert is read from its frame only once the card has let it go (weigh).
    double needed(const Layer& L, size_t e) const {
        if (!together_ && !L.backs && L.since[e] != kOff) return L.outlasts[e];
        return L.chance[e] > 0 ? std::max(L.score[e], double(L.chance[e]) * certain()) : L.score[e];
    }
    // How early a frame goes, the greater first: a card's expert before one whose frame is its one copy off the file, of the card's the surest to stay there, then the lowest need (worth).
    struct Rank {
        double stays, score;
        bool before(const Rank& o) const { return stays > o.stays || (stays == o.stays && score < o.score); }
    };
    // `stays`: the share of its layer's slots of pulls a card's expert is still sure to stay, as the slots give up the least recently used, which starts over once the card must have used it again.
    // It is -1 for a frame that is the one copy: of an expert no card holds, or of a layer whose waves copy no slot back, where a card's expert ranks by its need too (need).
    Rank rank(const Frame& F) const {
        const Layer& L = layers_[F.layer];
        const uint64_t since = L.since[F.expert], slots = L.list.size();
        if (!L.backs || since == kOff) return {-1, worth(F)};
        return {L.pulls - since >= slots ? 1.0 : double(slots - (L.pulls - since)) / double(slots), worth(F)};
    }
    // The lowest need of the experts whose frame is their one copy, 0 where there is none; not of those a held pass keeps or the prompt's stream read, whose frames no leaver gets.
    double least_kept() const {
        double least = std::numeric_limits<double>::infinity();
        for (const Frame& F : slot_)
            if (F.used && !F.filling && !F.kept && !F.stream && rank(F).stays < 0) least = std::min(least, worth(F));
        return std::isfinite(least) ? least : 0;
    }
    // The frame to let go first (Rank), none held or filling: with `any` false only a second copy or one needed less than `below`, and none a held pass or the prompt's stream keeps.
    // With `past` only one of a layer no prompt pass comes to (distances).
    size_t victim(bool any, double below = 0, bool past = false) const {
        size_t best = kNone;
        Rank first{};
        for (size_t f = 0; f < slot_.size(); ++f) {
            const Frame& F = slot_[f];
            if (!F.used || F.pins || F.filling || (!any && (F.kept || F.stream)) || (past && away_[F.layer] != kNone)) continue;
            const Rank r = rank(F);
            if (!any && r.stays < 0 && r.score >= below) continue;
            if (best == kNone || r.before(first)) best = f, first = r;
        }
        return best;
    }
    // For a reply's pull scored `score` that found no frame: names in `cut` the reads of the least needed read ahead below it that no pull has joined, whose frame the queue's cancel then gives up; with m_ held.
    void outrank(double score, std::vector<format::ReadQueue::Id>& cut) {
        size_t best = kNone;
        double best_need = score;
        bool blocked = false;
        for (size_t f = 0; f < slot_.size(); ++f) {
            const Frame& F = slot_[f];
            if (!F.ahead) continue;
            blocked = blocked || layers_[F.layer].score[F.expert] < score;
            if (!F.parts || F.cut) continue;
            if (const double n = worth(F); n < best_need) best = f, best_need = n;
        }
        counts_.ahead_blocked += blocked;
        if (best != kNone) drop(best, cut);
    }
    // Frame F's read ahead ends its wait for a pull, which used it or not; with m_ held.
    void spend(Frame& F, bool used) {
        if (!F.ahead) return;
        F.ahead = false;
        settle_pushed(F, used);
        counts_.head_used += used && F.head;
        ++(used ? counts_.ahead_used : counts_.ahead_wasted);
    }
    // What the read ahead of F pushed out went in vain where no pull used that read.
    void settle_pushed(const Frame& F, bool used) {
        const auto o = pushed_.find(size_t(&F - slot_.data()));
        if (o == pushed_.end()) return;
        if (!used) layers_[o->second.first].ousted[o->second.second] = token() + 1;
        pushed_.erase(o);
    }
    // A frame for a forecast's read of an expert of need `score`: a fresh one, or a less needed expert's of a layer no held pass comes to.
    size_t room_ahead(double score) {
        if (const size_t f = fresh(); f != kNone) return f;
        distances();
        const size_t f = victim(false, score, true);
        if (f == kNone) return kNone;
        const std::pair<uint32_t, uint32_t> out{slot_[f].layer, slot_[f].expert};
        counts_.ahead_outbid += slot_[f].ahead;
        evict(f);
        pushed_[f] = out;
        return f;
    }
    // A registered frame for leaver `e` of `layer`, pinned and filling until release: a free one, else the first by Rank of its own layer's second copies and of the frames of a layer no prompt pass comes to (distances).
    // Those go where needed less, or whatever their need to a leaver of some need that a held pass pulls again, which keeps it; kNone where there is none, counted by its cause (Counts::unregistered and on).
    size_t registered(uint32_t layer, uint32_t e) {
        Layer& L = layers_[layer];
        const auto ready = [&](size_t f) { return state_[f].load(std::memory_order_relaxed) == Pinned::yes; };
        const bool again = L.score[e] > 0 && std::any_of(holds_.begin(), holds_.end(), [&](const Hold& h) { return h.layer == layer && !h.last; });
        bool late = false, ruled = false, busy = false;
        size_t f = kNone;
        if (const auto it = std::find_if(free_.begin(), free_.end(), ready); it != free_.end()) {
            f = *it;
            free_.erase(it);
        } else {
            distances();
            late = !free_.empty();
            Rank first{};
            for (size_t g = 0; g < slot_.size(); ++g) {
                const Frame& F = slot_[g];
                if (!F.used) continue;
                const Rank r = rank(F);
                // The pass has its own layer's second copies on the card, so those wait for nothing.
                const bool gives = !F.stream && ((r.stays >= 0 && F.layer == layer) || (!F.kept && away_[F.layer] == kNone));
                if (r.stays < 0 && r.score >= L.score[e] && !(again && gives)) continue;
                if (F.pins || F.filling) busy = true;
                else if (!gives) ruled = true;
                else if (!ready(g)) late = true;
                else if (f == kNone || r.before(first)) f = g, first = r;
            }
            if (f == kNone) {
                ++(late ? counts_.unregistered : ruled ? counts_.ruled : busy ? counts_.busy : L.score[e] > 0 ? counts_.outranked : counts_.unneeded);
                return kNone;
            }
            evict(f);
        }
        slot_[f] = {layer, e, 1, true, true, again}, slot_[f].back = true;
        L.frame[e] = uint32_t(f + 1);
        return f;
    }
    bool refuse() noexcept {
        other_kind_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    // Under the lock: whether frame f holds an expert whose registration nothing has asked for since its commit.
    bool unseen(size_t f) const { return slot_[f].used && !slot_[f].filling && state_[f].load(std::memory_order_relaxed) == Pinned::unknown && !pin_[f].going; }
    // Under the lock: asks the thread beside the reader to register frame f once, if a device reads frames in place and nothing was asked of it since its commit.
    void ask(size_t f) noexcept {
        if (!registrar_ || state_[f].load(std::memory_order_relaxed) != Pinned::unknown || pin_[f].going) return;
        state_[f].store(Pinned::asking, std::memory_order_relaxed);
        ++asking_;
        queue(f);
    }
    // Gives back the memory of the frames from `first` to `last`, which it sorts, a run of neighbours in one call, since each call may stop the devices' queues (docs/src/core-host_memory.md).
    using Frames = std::vector<size_t>::iterator;
    void decommit(Frames first, Frames last) {
        std::sort(first, last);
        for (Frames n; first != last; first = n) {
            for (n = first + 1; n != last && *n == *first + size_t(n - first);) ++n;
            pages_->decommit(lead_ + *first * pitch_, size_t(n - first - 1) * pitch_ + frame_);
        }
    }
    // Under the lock: whether a shrink let go a frame whose ask, if any, is answered.
    bool leaving() const {
        return std::any_of(gone_.begin(), gone_.end(), [this](size_t f) { return state_[f].load(std::memory_order_relaxed) != Pinned::asking; });
    }
    // The thread beside the reader: gives back what a shrink let go, then in queue order registers each asked frame outside the lock, but one a shrink let go meanwhile.
    // With nothing queued it asks the frames with an expert it has not seen, in frame order, so the load's frames are registered before their first pulls; once the tier goes it registers nothing more.
    void work() {
        std::unique_lock<std::mutex> lock(m_);
        for (;;) {
            done_.wait(lock, [&] { return stop_ || queued_ || leaving() || (registrar_ && sweep_ < slot_.size()); });
            if (leaving()) {
                give(lock);
                continue;
            }
            size_t f;
            if (queued_) {
                f = work_[head_];
                head_ = (head_ + 1) % work_.size(), --queued_;
            } else if (stop_) {
                return;
            } else {
                f = sweep_++;
                if (!unseen(f)) continue;
                state_[f].store(Pinned::asking, std::memory_order_relaxed);
                ++asking_;
            }
            std::shared_ptr<void> handle;
            if (!stop_ && !pin_[f].going) {
                lock.unlock();
                const auto t0 = std::chrono::steady_clock::now();
                try {
                    if (std::shared_ptr<void> made = registrar_(at(f), frame_)) handle = std::make_shared<Kept>(Kept{pages_, std::move(made)});
                } catch (const std::exception&) {
                }
                const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - t0;
                lock.lock();
                ++(handle ? counts_.pinned : counts_.refused);
                counts_.registering_ms += took.count();
            }
            pin_[f].handle = std::move(handle);
            if (pin_[f].handle) wrote(f);
            state_[f].store(pin_[f].handle ? Pinned::yes : Pinned::no, std::memory_order_release);
            --asking_;
        }
    }
    // On that thread: drops the registrations of the leaving frames whose asks are answered, then gives their memory back, outside the lock.
    // Nothing waits for a device here: that no Use holds the frame, which a shrink's choice of it needs, is the only proof that no device reads it.
    void give(std::unique_lock<std::mutex>& lock) {
        giving_.clear();
        for (size_t i = 0; i < gone_.size();) {
            const size_t f = gone_[i];
            if (state_[f].load(std::memory_order_relaxed) == Pinned::asking) {
                ++i;
                continue;
            }
            giving_.push_back(f);
            gone_[i] = gone_.back();
            gone_.pop_back();
        }
        lock.unlock();
        const auto t0 = std::chrono::steady_clock::now();
        // The handle of a leaving frame is this thread's alone, as nothing asks for the frame until it is committed again.
        // A failed copy to a device may still read the frame, and keeps its registration and memory until it ends (Backend::Piece::hold).
        const Frames kept = std::partition(giving_.begin(), giving_.end(), [this](size_t f) { return pin_[f].handle.use_count() <= 1; });
        for (const size_t f : giving_) pin_[f].handle.reset();
        decommit(giving_.begin(), kept);
        const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - t0;
        lock.lock();
        for (const size_t f : giving_) {
            pin_[f] = {};
            state_[f].store(Pinned::unknown, std::memory_order_relaxed);
            uncommitted_.push_back(f);
            filled_ -= std::exchange(written_[f], false);
        }
        held_ -= giving_.size(), going_ -= giving_.size(), counts_.dropped += giving_.size();
        counts_.giving_back_ms += took.count();
    }
    // Under the lock: a registration to make, at most one a frame, so work_ has room.
    void queue(size_t f) noexcept {
        work_[(head_ + queued_) % work_.size()] = f;
        ++queued_;
        done_.notify_one();
    }
    // A frame with no expert: a free one, or a new one inside the budget whose pages commit; kNone past those.
    size_t fresh() {
        if (!free_.empty()) {
            const size_t f = free_.back();
            free_.pop_back();
            return f;
        }
        if ((held_ + 1) * frame_ > budget_ || uncommitted_.empty()) return kNone;
        const size_t f = uncommitted_.back();
        try {
            if (slot_.size() <= f) slot_.resize(f + 1), written_.resize(f + 1);
            pages_->commit(lead_ + f * pitch_, frame_);
            // Registering a frame costs by its pages and the devices; a decommit leaves a fresh mapping, so each commit asks.
            core::ask_large_pages(at(f), frame_);
        } catch (const std::exception&) {
            return kNone;
        }
        uncommitted_.pop_back();
        ++held_;
        return f;
    }
    // Frame f's bytes have arrived once, or a registration holds its pages, so its memory is taken until it goes; a read that failed or was cancelled may have touched none of it.
    void wrote(size_t f) noexcept { filled_ += !std::exchange(written_[f], true); }
    // A frame for an expert scored `score`: a fresh one, or one taken from a less needed expert.
    size_t room_for(double score) {
        if (const size_t f = fresh(); f != kNone) return f;
        const size_t f = victim(false, score);
        return f == kNone ? kNone : evict(f);
    }
    // Frame f lets its expert go for another.
    size_t evict(size_t f) {
        Frame& F = slot_[f];
        layers_[F.layer].frame[F.expert] = 0;
        ++counts_.evicted, counts_.stream_taken += F.stream;
        spend(F, false);
        return f;
    }
    // One use of frame f ends, and with the last one a frame whose read ahead failed is free.
    void unpin(size_t f) {
        Frame& F = slot_[f];
        if (!--F.pins && F.failed && !F.parts) F = {}, free_.push_back(f);
    }
    Span now() const {
        return {uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count()), reads_.link().busy_ns()};
    }

    // Held pass `pass` is at `layer` or will come to it: its hold there, with what its last closed layer left unread for; with m_ held.
    Hold& hold(uint64_t pass, uint32_t layer) {
        size_t tail = 0;
        std::vector<uint32_t> failed;
        for (Hold& h : holds_) {
            if (h.layer == layer) failed = h.failed;
            if (h.pass != pass) continue;
            if (h.layer == layer) return h;
            tail = h.tail;
        }
        // The record first, which may throw.
        holds_.push_back({pass, layer, false, false, tail, std::move(failed)});
        // The time between two layers of one pass counts as held, since its next layer's hold is there before the last one's goes.
        if (holds_.size() == 1) {
            counts_.held_ns += held_to_.ns - held_from_.ns, counts_.held_disk_ns += held_to_.disk - held_from_.disk;
            held_from_ = now();
        }
        return holds_.back();
    }
    // Held pass `pass` has a wave at `layer`, of its last step there where `last`, and the layer after it is the next it comes to; with m_ held.
    // True where the pass still holds a layer it came to earlier, so this one is its early layer.
    bool open(uint64_t pass, uint32_t layer, bool last) {
        Hold& h = hold(pass, layer);
        h.begun = true, h.last = h.last || last;
        if (layer + 1 < layers_.size()) hold(pass, layer + 1);
        return std::any_of(holds_.begin(), holds_.end(), [&](const Hold& o) { return o.pass == pass && o.begun && o.layer < layer; });
    }
    // Whether pass `pass` was stopped with a wave still in a ring; with m_ held.
    bool stopped(uint64_t pass) const {
        return std::any_of(flights_.begin(), flights_.end(), [&](const Flight& f) { return f.pass == pass && f.stopped; });
    }
    // Pass `pass` has come to `layer`, and so past every layer before it (distances), where nothing is forecast for it any more; with m_ held.
    void reach(uint64_t pass, uint32_t layer, std::vector<format::ReadQueue::Id>& cut) {
        for (Flight& f : flights_) {
            const int64_t at = f.at->load(std::memory_order_relaxed);
            if (f.pass != pass || at >= int64_t(layer)) continue;
            f.at->store(int64_t(layer), std::memory_order_release);
            timed(f, at, layer, cut);
            for (uint32_t l = uint32_t(std::max<int64_t>(at, 0)); l < layer && l < f.names.size(); ++l) {
                // A layer a held pass still has steps at is measured as its hold goes (shut).
                if (std::none_of(holds_.begin(), holds_.end(), [&](const Hold& h) { return h.pass == pass && h.layer == l; })) learn(l, f.names[l]);
                forget(l, f.names[l], cut);
            }
        }
    }
    struct Flight;
    // Flight f came from layer `from` to `to`: the time of the layers between and the pulls that came in it join their means, every time due follows, and a read ahead that would no longer save time is dropped, its ids in `cut`; with m_ held.
    void timed(Flight& f, int64_t from, uint32_t to, std::vector<format::ReadQueue::Id>& cut) {
        const int64_t now = reads_.free_ns();
        const uint64_t pulls = reads_.pulls();
        // What lies before a pass's first layer may be the pass before it, so it is no layer's time.
        if (from >= 0 && now > f.came) {
            const double each = double(now - f.came) / double(to - from), keep = 1.0 - 1.0 / (8.0 * double(layers_.size()));
            for (uint32_t l = uint32_t(from); l < to; ++l) {
                double& mean = layers_[l].step_ns[f.prompt];
                mean = mean > 0 ? mean + (each - mean) / 8 : each;
            }
            free_ns_ = free_ns_ * keep + double(now - f.came), came_ = came_ * keep + double(pulls - f.pulls);
            reads_.expect_pulls(came_ / free_ns_);
        }
        f.came = now, f.pulls = pulls;
        expect(f);
        vain_.clear();
        reads_.vain(vain_);
        // The step that has come to its layer may pull a read there yet, so that one stays until its names end.
        const auto here = [&](uint32_t layer) { return std::any_of(flights_.begin(), flights_.end(), [&](const Flight& x) { return x.at->load(std::memory_order_relaxed) == int64_t(layer); }); };
        for (const size_t v : vain_)
            if (!here(slot_[v].layer)) drop(v, cut);
    }
    // Times that nothing is known of yet.
    std::shared_ptr<Due> undue() const {
        auto due = std::make_shared<Due>(layers_.size());
        for (auto& d : *due) d.store(format::ReadQueue::kNever, std::memory_order_relaxed);
        return due;
    }
    // When flight f comes to each layer after its own, and the pass after it to every layer, by the layers' mean times; never where none on the way is measured; with m_ held.
    void expect(const Flight& f) {
        const int64_t at = f.at->load(std::memory_order_relaxed);
        double t = double(f.came);
        const auto fill = [&](const std::vector<std::shared_ptr<Due>>& due, int64_t here, bool prompt) {
            for (size_t l = size_t(std::max<int64_t>(here, 0)); l < layers_.size(); ++l) {
                for (const auto& d : due) (*d)[l].store(t > double(f.came) || int64_t(l) == here ? int64_t(t) : format::ReadQueue::kNever, std::memory_order_relaxed);
                t += layers_[l].step_ns[prompt];
            }
        };
        fill(f.due, at, f.prompt);
        for (const After& a : afters_)
            if (a.pass == f.pass) fill({a.due}, -1, false);
    }
    // Pass `pass`'s flight where it has yet to come to `layer`, else null; with m_ held.
    const Flight* under_way(uint64_t pass, uint32_t layer) const {
        for (const Flight& f : flights_)
            if (f.pass == pass) return f.at->load(std::memory_order_relaxed) < int64_t(layer) ? &f : nullptr;
        return nullptr;
    }
    // The flight of an ended pass goes with its last wave, and any layer it still holds closes, since nothing after it would, true where it went; with m_ held.
    bool land(uint64_t pass, std::vector<format::ReadQueue::Id>& cut) {
        for (size_t i = 0; i < flights_.size(); ++i)
            if (flights_[i].pass == pass && flights_[i].ended && !flights_[i].waves) {
                // A guess for a layer the pass never came to is late from here.
                const int64_t at = flights_[i].at->exchange(INT64_MAX, std::memory_order_acq_rel);
                for (int64_t l = std::max<int64_t>(at, 0); !flights_[i].stopped && l <= at; ++l) learn(uint32_t(l), flights_[i].names[size_t(l)]);
                for (uint32_t l = 0; l < flights_[i].names.size(); ++l) forget(l, flights_[i].names[l], cut);
                flights_.erase(flights_.begin() + ptrdiff_t(i));
                shut_all(pass, cut);
                return true;
            }
        return false;
    }
    void shut_all(uint64_t pass, std::vector<format::ReadQueue::Id>& cut) {
        for (size_t i = holds_.size(); i-- > 0;)
            if (holds_[i].pass == pass) shut(i, cut);
    }
    // Hold i goes: with its layer's last begun one the layer's frames are kept no more; with m_ held.
    // With its last one of any kind what the stream read there and no pull used ranks by need, its reads under way named in `cut`.
    void shut(size_t i, std::vector<format::ReadQueue::Id>& cut) {
        const Hold gone = std::move(holds_[i]);
        for (Flight& f : flights_)
            if (f.pass == gone.pass && !f.stopped) learn(gone.layer, f.names[gone.layer]);
        holds_.erase(holds_.begin() + ptrdiff_t(i));
        if (holds_.empty()) held_to_ = now();
        bool held = false, begun = false;
        for (const Hold& h : holds_)
            if (h.layer == gone.layer) held = true, begun = begun || h.begun;
        size_t unused = 0;
        for (size_t f = 0; f < slot_.size(); ++f) {
            Frame& F = slot_[f];
            if (!F.used || F.layer != gone.layer) continue;
            if (!begun) F.kept = false;
            if (!F.stream) continue;
            unused += !F.filling;
            if (held) continue;
            // A read under way counts as it ends (part).
            if (F.filling) drop(f, cut);
            else ++counts_.stream_unused;
            F.stream = false;
        }
        for (Hold& h : holds_)
            if (h.pass == gone.pass) h.tail = unused;
    }
    // Names in `cut` the reads of frame f, which no pull has joined, for cancel once the lock is let go, since their ends take it; with m_ held.
    // Those there is no memory to name run to their end.
    void drop(size_t f, std::vector<format::ReadQueue::Id>& cut) noexcept {
        Frame& F = slot_[f];
        if (!F.parts || F.pins || F.cut) return;
        F.cut = true;
        try {
            for (const format::ReadQueue::Id id : F.read)
                if (id) cut.push_back(id);
        } catch (const std::bad_alloc&) {
        }
    }
    void cancel(const std::vector<format::ReadQueue::Id>& cut) {
        for (const format::ReadQueue::Id id : cut) reads_.cancel(id);
    }
    // By layer, how many layers the nearest prompt pass is before it, or kNone for a layer behind them all; with m_ held, and a pass that holds no layer counts as it may still pull where it is.
    // Pass `own` counts from layer `at`, where its steps are recorded, though the readers have yet to end its layers before.
    void distances(uint64_t own = 0, uint32_t at = 0) {
        away_.assign(layers_.size(), kNone);
        for (const Hold& h : holds_) {
            // A pass is at the first layer it holds.
            if (std::any_of(holds_.begin(), holds_.end(), [&](const Hold& o) { return o.pass == h.pass && o.layer < h.layer; })) continue;
            const size_t from = h.pass == own ? std::max(h.layer, at) : h.layer;
            for (size_t l = from; l < away_.size(); ++l) away_[l] = std::min(away_[l], l - from);
        }
        for (const Flight& f : flights_)
            if (f.prompt && std::none_of(holds_.begin(), holds_.end(), [&](const Hold& h) { return h.pass == f.pass; }))
                for (int64_t at = f.at->load(std::memory_order_relaxed), l = std::max<int64_t>(at, 0); l < int64_t(away_.size()); ++l) away_[size_t(l)] = std::min(away_[size_t(l)], size_t(l - at));
    }
    // Whether frame F may go to an expert of a layer held passes come to in `away` layers: nothing holds it, and its own expert is of a layer behind every held pass or farther off.
    bool yields(const Frame& F, size_t away) const { return F.used && !F.pins && !F.filling && !F.kept && away_[F.layer] > away; }
    // Whether frame f goes before frame g: a layer behind every held pass first, then the farthest, and of layers as far the first by Rank.
    bool sooner(size_t f, size_t g) const {
        const Frame &F = slot_[f], &G = slot_[g];
        return away_[F.layer] != away_[G.layer] ? away_[F.layer] > away_[G.layer] : rank(F).before(rank(G));
    }
    // A frame for a held layer's expert, whatever its need: a fresh one, else the first by `sooner` of a layer farther off than `layer`, since trading as near a one saves no read.
    // An early layer takes only a fresh frame or one behind every pass, and the stream none of its own (docs/src/backends-expert_tier.md, Held layers).
    size_t room_held(uint32_t layer, bool early, bool streams = false) {
        if (const size_t f = fresh(); f != kNone) return f;
        distances();
        size_t best = kNone;
        for (size_t f = 0; f < slot_.size(); ++f) {
            const Frame& F = slot_[f];
            if (!yields(F, away_[layer]) || (early && away_[F.layer] != kNone) || (streams && (F.stream || F.reply || F.ahead))) continue;
            if (best == kNone || sooner(f, best)) best = f;
        }
        if (best == kNone) return kNone;
        if (away_[slot_[best].layer] != kNone) layers_[slot_[best].layer].let[slot_[best].expert] = 1;
        return evict(best);
    }
    // Counts a held pass's file read of an expert that host memory let go while a pass still had to come to it.
    void again(Layer& L, uint32_t e) { counts_.held_again += L.let[e], L.let[e] = 0; }
    // For a reply's expert that ranks below every other: a frame of the prompt's stream no pull has used, so a prompt does not leave a reply without frames.
    size_t room_streamed() {
        distances();
        size_t best = kNone;
        for (size_t f = 0; f < slot_.size(); ++f) {
            const Frame& F = slot_[f];
            if (F.used && F.stream && !F.pins && !F.filling && (best == kNone || sooner(f, best))) best = f;
        }
        return best == kNone ? kNone : evict(best);
    }
    // An expert of `L` a pull would read from its file: in no frame and no card slot.
    static bool missing(const Layer& L, size_t e) { return !L.frame[e] && L.since[e] == kOff; }
    // As serves, with m_ held.
    bool may_serve(uint32_t layer, size_t ahead) const {
        if (!frames_) return false;
        const size_t end = std::min(layers_.size(), layer + ahead + 1);
        for (size_t l = layer; l < end; ++l) {
            const Layer& L = layers_[l];
            for (size_t e = 0; e < L.frame.size(); ++e)
                if (missing(L, e)) return true;
        }
        if (size_t(layer) + 1 >= end) return false;
        const Layer& T = layers_[layer + 1];
        return T.guesses && !T.by_device && T.rule.guesses;
    }
    // The prompt's stream: reads the missing experts of the layers held passes are at and come to next, the most needed first, behind every other read; with m_ held.
    // It has no thread: a hold that opens or goes, and the end of each of its reads, let it go on, after a read it had no memory for too (docs/src/backends-expert_tier.md, The prompt's stream).
    void stream() noexcept try {
        // Twice what may be under way, so the disk goes from one expert to the next with no gap.
        const size_t most = 2 * reads_.depth_bytes(format::ReadQueue::Class::forecast);
        while (!stop_ && !holds_.empty() && streaming_ - foreseen_ < most)
            if (!stream_next()) return;
    } catch (const std::bad_alloc&) {
    }
    // Starts the stream's next read; false where no layer has one with a frame for it.
    bool stream_next() {
        distances();
        targets_.clear();
        // The experts the layers held passes are at, or start with, may still pull into a frame, each layer's once however many passes are at it.
        size_t owed = 0;
        for (uint32_t l = 0; l < layers_.size(); ++l) {
            bool begun = false, wanted = false;
            size_t tail = kNone;
            for (const Hold& h : holds_)
                if (h.layer == l && !h.last) wanted = true, begun = begun || h.begun, tail = std::min(tail, h.tail);
            if (!wanted) continue;
            const Layer& L = layers_[l];
            Wanted t{l, away_[l], 0, tail, 0};
            for (uint32_t e = 0; e < L.frame.size(); ++e) {
                if (!missing(L, e)) continue;
                owed += begun || !t.away;
                if (std::any_of(holds_.begin(), holds_.end(), [&](const Hold& h) { return h.layer == l && std::find(h.failed.begin(), h.failed.end(), e) != h.failed.end(); })) continue;
                if (!t.left++ || needed(L, e) > needed(L, t.expert)) t.expert = e;
            }
            if (t.left && L.sourced) targets_.push_back(t);
        }
        if (targets_.empty()) return false;
        std::sort(targets_.begin(), targets_.end(), [](const Wanted& x, const Wanted& y) { return x.away != y.away ? x.away < y.away : x.left > y.left; });
        // The frames a running layer's pull could still take without one of the stream's own.
        const size_t most = budget_ / frame_, empty = free_.size() + std::min(uncommitted_.size(), most - std::min(held_, most));
        size_t room = empty;
        for (const Frame& F : slot_) room += yields(F, 0) && !F.stream && !F.reply && !F.ahead;
        for (const Wanted& t : targets_) {
            // As many of a layer's least needed as the pass's last layer left unused are worth a free frame past those owed, and no other expert's.
            const bool tail = t.left <= t.tail;
            if (t.away && (tail ? empty : room) <= owed) continue;
            const size_t f = tail ? fresh() : room_held(t.layer, false, true);
            if (f == kNone) continue;
            slot_[f] = {t.layer, t.expert, 0, true, true};
            slot_[f].stream = true;
            layers_[t.layer].frame[t.expert] = uint32_t(f + 1);
            ++counts_.stream_reads, again(layers_[t.layer], t.expert);
            read_ahead(f);
            return true;
        }
        return false;
    }
    // Queues frame f's read ahead, a read a stack, whose ends call part and let the stream go on, and has its registration made meanwhile; with m_ held.
    void read_ahead(size_t f) {
        Frame& F = slot_[f];
        const Layer& L = layers_[F.layer];
        // One part is this call's own, so no read's end finds the frame done before all are queued.
        F.parts = 1;
        for (size_t i = 0; i < L.shape.stacks; ++i) {
            const size_t bytes = L.shape.stride[i];
            if (!bytes || F.landed >> i & 1) continue;
            const size_t foreseen = F.forecast ? bytes : 0;
            ++F.parts, streaming_ += bytes, foreseen_ += foreseen;
            const auto end = [this, f, i, bytes, foreseen](bool ok) {
                streaming_ -= bytes, foreseen_ -= foreseen;
                if (ok) slot_[f].landed |= uint8_t(1u << i);
                part(f, ok);
            };
            try {
                F.read[i] = reads_.submit(format::ReadQueue::Class::forecast, *L.file[i], L.file_at[i] + L.shape.first(i, F.expert), at(f) + L.shape.at[i], bytes, [this, end](bool ok) {
                    std::lock_guard<std::mutex> lock(m_);
                    end(ok);
                    stream();
                    // Under the lock, since the destructor may let the tier go once it sees nothing streaming.
                    landed_.notify_all();
                }, F.forecast, F.forecast ? F.value : format::ReadQueue::Worth{});
            } catch (const std::exception&) {
                end(false);
            }
        }
        ask(f);
        part(f, true);
    }
    // One stack of frame f's read ahead, the stream's or a forecast's, ended; the last one leaves the frame with its expert, or free where a stack failed and no wave has joined it; with m_ held.
    void part(size_t f, bool ok) {
        Frame& F = slot_[f];
        F.failed = F.failed || !ok;
        if (--F.parts) return;
        F.filling = false;
        if (!F.failed) {
            wrote(f);
            if (F.forecast) counts_.ahead_bytes += layers_[F.layer].shape.bytes;
            else counts_.stream_unused += F.cut;
            return;
        }
        // One cancelled and named again since is read again, where no pull has joined it to read for itself.
        if (F.again && F.ahead && !F.pins && !stop_ && F.value.chance > 0) {
            F.cut = F.failed = F.again = false, F.filling = true;
            ++counts_.ahead_again;
            return read_ahead(f);
        }
        // One that failed is left to its pull; one that was cancelled, or that there is no memory to note, may be read again.
        try {
            for (Hold& h : holds_)
                if (!F.cut && h.layer == F.layer) h.failed.push_back(F.expert);
        } catch (const std::bad_alloc&) {
        }
        ++(!F.forecast ? counts_.stream_dropped : F.cut ? counts_.ahead_cut : counts_.ahead_failed);
        for (size_t i = 0; i < ExpertShape::kMost; ++i)
            if (F.landed >> i & 1) counts_.landed_vain += layers_[F.layer].shape.stride[i];
        if (F.forecast && F.cut) layers_[F.layer].dropped[F.expert] = token() + 1;
        settle_pushed(F, false);
        F.stream = F.kept = F.ahead = false;
        layers_[F.layer].frame[F.expert] = 0;
        if (!F.pins) F = {}, free_.push_back(f);
    }

    static constexpr std::chrono::milliseconds kReadEvery{250};
    const size_t frame_, pitch_, reserve_;
    HostSwing swing_;
    const Room room_;
    std::shared_ptr<core::HostPages> pages_;       // a registered frame's handle keeps them too (Kept)
    const size_t lead_;                            // the bytes of pages_ before frame 0, which starts a 2 MiB block
    const size_t frames_;
    format::ReadQueue& reads_;
    mutable std::mutex m_;
    std::atomic<size_t> owed_{0};  // the openers that are kEnded
    // The first layer of `pool` that has slots from `first` on and is open or would keep fewer than `floor` or none; with m_ held.
    std::optional<Bar> barred(size_t pool, uint32_t first, size_t floor) const {
        for (uint32_t l = 0; l < layers_.size(); ++l) {
            const Layer& M = layers_[l];
            if (M.pool != pool || M.list.empty() || M.list.back() < first) continue;
            const size_t keeps = size_t(std::lower_bound(M.list.begin(), M.list.end(), first) - M.list.begin());
            if (!M.openers.empty() || keeps < std::max<size_t>(floor, 1)) return Bar{l, !M.openers.empty()};
        }
        return std::nullopt;
    }
    // The moves of a lend to layer `to`, or to the pool's room, over storage its caller reserved, so nothing here allocates and a pass never sees half a lend; with m_ held.
    void publish(size_t pool, Layer* to, uint64_t pass, const std::vector<Lend>& out, bool short_lend) noexcept {
        Pool& P = pools_[pool];
        Open& o = to ? static_cast<Open&>(*to) : P.room;
        o.openers.push_back(pass);
        if (short_lend) ++counts_.short_lends;
        o.short_open = short_lend;
        if (!out.empty()) ++P.serial, ++(to ? counts_.opens : counts_.rooms), (to ? counts_.lent : counts_.room_slots) += out.size();
        for (const Lend& d : out) {
            Layer& M = layers_[d.layer];
            M.list.erase(std::find(M.list.begin(), M.list.end(), d.slot));
            unseat(P.slots[d.slot]);
            P.slots[d.slot].moved = P.serial;
            if (to) to->list.insert(std::upper_bound(to->list.begin(), to->list.end(), d.slot), d.slot);
        }
        o.borrowed.assign(out.begin(), out.end());
    }
    // Gives the reads of frame `f` under way a higher class; with m_ held.
    void raise(size_t f, format::ReadQueue::Class c) {
        for (size_t i = 0; i < layers_[slot_[f].layer].shape.stacks; ++i) reads_.raise(slot_[f].read[i], c);
    }
    // The expert in a slot is off its card from here on, while the slot keeps its bytes; with m_ held.
    void unseat(Slot& s) noexcept {
        if (s.seated) layers_[s.layer].since[s.expert] = kOff;
        s.seated = false;
    }
    std::vector<Pool> pools_;
    std::vector<Layer> layers_;
    std::shared_ptr<const void> alive_ = std::make_shared<char>();
    std::vector<char> written_;                    // by frame as slot_, whether its bytes have arrived since its pages were committed (wrote)
    std::vector<Frame> slot_;                      // by frame, grown as frames are first committed
    std::vector<Pinning> pin_;                     // by frame, the devices' registration of its bytes while they stay committed
    std::unique_ptr<std::atomic<Pinned>[]> state_;  // by frame, how that registration stands (pinned)
    std::vector<size_t> free_, uncommitted_;       // frames with memory and no expert, frames without memory
    std::vector<Hold> holds_;                      // the layers held passes are at and the next each comes to
    Span held_from_, held_to_;                     // where the span of holds under way or last ended began, and where it ended
    // A layer the stream may read for: how far the nearest pass is, its missing experts, those its pass's last layer says go unused, and the most needed.
    struct Wanted {
        uint32_t layer;
        size_t away, left, tail;
        uint32_t expert;
    };
    std::vector<size_t> away_;                     // by layer, distances
    std::vector<Wanted> targets_;                  // stream_next's, kept for its memory
    size_t streaming_ = 0;                         // the bytes of the reads ahead queued or being read, the prompt's stream's and the forecasts'
    size_t foreseen_ = 0;                          // of them the forecasts'
    std::condition_variable landed_;               // a read ahead, a guess or a forecast ended
    // A pass in flight: its waves in the rings, whether it is a prompt's, whether it records no more, and whether it was stopped, so that its waves hold nothing.
    // `at` is the last layer it came to, -1 before its first and past every layer once the flight is gone: written with m_ held, read by its guesses without.
    struct Flight {
        uint64_t pass, waves;
        bool prompt;
        bool ended = false, stopped = false;
        std::shared_ptr<std::atomic<int64_t>> at = std::make_shared<std::atomic<int64_t>>(-1);
        std::vector<uint64_t> after;             // the passes it goes on from
        std::vector<std::vector<Name>> names;    // by layer, the experts forecast for its step there
        std::vector<uint8_t> heard;              // by layer, a bit for each source that forecast its step there, which may have named no expert
        std::vector<std::shared_ptr<Due>> due;   // its own first, or those of the passes it goes on from, which reads begun for them still hold
        int64_t came = 0;                        // when it came to its layer, on the free clock, and the pulls until then
        uint64_t pulls = 0;
    };
    // What is forecast for the next token of a pass that another may still go on from (Follow), by layer.
    struct After {
        uint64_t pass;
        std::vector<std::vector<Name>> names;
        std::vector<uint8_t> heard;
        std::shared_ptr<Due> due;
    };
    std::vector<Flight> flights_;                  // from a pass's beginning until it has ended and every ring has filled its waves
    std::vector<After> afters_;                    // from a pass's beginning until no history follows it
    std::vector<Name> said_;                       // rate's own: a layer's names that count, and by expert the chance that all of them miss
    std::vector<double> miss_;
    std::vector<const std::shared_ptr<Due>*> due_;  // and of the steps that name it the first one's times
    std::vector<size_t> vain_;                     // timed's own list of frames
    double free_ns_ = 0, came_ = 0;                // the passes' free time and the pulls that came in it, decayed over about 8 tokens
    std::vector<uint32_t> place_;                  // put's own: by expert its name's place + 1
    std::vector<Gone> taken_;                      // take's own list of a wave
    size_t held_ = 0, filled_ = 0, budget_ = 0, going_ = 0;    // frames with memory, of them those whose bytes have arrived, the budget in bytes, and of the held frames those thread_ still gives back
    std::vector<size_t> work_;                     // a ring of the frames thread_ is to register, queued_ of them from head_
    std::vector<size_t> gone_, giving_, giving_bare_;  // the frames a shrink let go that thread_ has not taken, those it gives back, and refresh's own, let go unregistered
    size_t head_ = 0, queued_ = 0, asking_ = 0, sweep_ = 0;  // sweep_: the next frame thread_ looks at with nothing queued
    Pin registrar_;                               // the first in-place device's registration, which every registration uses (registrar)
    std::atomic<const std::type_info*> kind_{nullptr};  // that device's kind, set once registrar_ is
    std::atomic<uint64_t> other_kind_{0};         // the steps of a device of another kind that asked, refused
    std::atomic<uint64_t> unstarted_{0};          // the steps whose registrar could not start its thread or keep `make`, which read no frame in place
    std::condition_variable done_;                // work for thread_
    std::once_flag beside_;                       // thread_ started, by the registrar's first call
    std::thread thread_;
    bool stop_ = false;
    double t0_ = 0;
    bool together_ = false;  // the experts rank by the picks of all requests together (count_together)
    std::atomic<uint64_t> adds_{0};
    struct TurnRow {
        uint32_t live = 0;                // the requests that add to it, more than one in row 0 alone
        uint64_t use = 0, freed = 0;      // the request it was last given to, and when that ended, in ended requests
    };
    std::array<TurnRow, kTurnRows> rows_{};
    uint64_t freed_ = 0;
    std::chrono::steady_clock::time_point checked_{};
    Counts counts_;
    std::vector<std::unique_ptr<ExpertPredictor>> predictors_;
    RouterAhead* router_ahead_ = nullptr;           // the first of them
    std::deque<Told> told_;                         // steps a device forecast, their records still to be read
    mutable std::atomic<uint64_t> product_ns_{0};   // the time in router products (picks)
    std::deque<Job> jobs_;                         // steps whose forecast the planner has yet to make
    uint64_t jobs_made_ = 0, planning_ = 0;        // the steps handed over so far, and the number of the one being planned (the planner's own)
    size_t planned_of_ = 0;                        // the rows of the step being planned, past those read where it is forecast from some of them (the planner's own)
    uint64_t guessing_ = 0;                        // the step the planner is making or handing over a guess from, or 0
    size_t guessed_ = 0;                           // the layers something copies guesses for
    size_t running_ = 0;                           // forecasts under way
    std::unordered_map<size_t, std::pair<uint32_t, uint32_t>> pushed_;  // by frame of a read ahead no pull has used, the layer and expert it pushed out
    std::array<Tally, 2 * kDistances * kPlaces> tallies_{};  // the names of all layers (share)
    std::condition_variable jobs_ready_;           // a step to forecast came
    std::thread planner_;
};

}  // namespace backend
