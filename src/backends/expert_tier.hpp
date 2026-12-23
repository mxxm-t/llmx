#pragma once
// The host's one tier of experts read from their files (docs/src/backends-expert_tier.md): pages sized from what the process may still take, filled as the ring's reader reads, ranked by one need, beside the cards' slots.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include "backends/expert_shape.hpp"
#include "core/host_memory.hpp"
#include "format/read_queue.hpp"

namespace backend {

// How a wave's step was recorded, for the tier that serves it (ExpertTier::take); a braced list, where an integer does not turn into a flag unseen.
struct ExpertWave {
    uint64_t pass = 0;                // the prompt pass of the step, 0 for none
    bool backs = false;               // the wave can copy the slots it takes back into frames, so the tier keeps one copy
    bool holds = false;               // the pass keeps the layer's frames
    bool last = false;                // the step is the pass's last at the layer
    uint64_t serial = ~uint64_t(0);   // the pool's serial at the recording (ExpertTier::serial)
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
    static constexpr double kHalfLife = 4096;   // tokens over which a pull's weight halves
    static constexpr uint32_t kPick = 1024;     // what a reply's row adds to the count of an expert it picks (ExpertSlots::picks)
    using Room = std::function<std::optional<size_t>()>;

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
        : frame_(whole_pages(frame)), pitch_(span(frame_, 1)), reserve_(reserve), room_(std::move(room)), pages_(core::HostPages::reserved(span(frame_, frames) + kBlock)), lead_((kBlock - uintptr_t(pages_.data()) % kBlock) % kBlock), frames_(frames), reads_(reads) {
        // A frame is in uncommitted_ or free_ at most once, and in work_ and gone_ at most once each, so the reader, a shrink, a pass's end and the threads beside the reader never allocate for them.
        uncommitted_.reserve(frames);
        free_.reserve(frames);
        pin_.resize(frames);
        state_ = std::make_unique<std::atomic<Pinned>[]>(frames);
        for (size_t f = 0; f < frames; ++f) state_[f].store(Pinned::unknown, std::memory_order_relaxed);
        work_.resize(frames);
        gone_.reserve(frames);
        for (size_t f = frames; f-- > 0;) uncommitted_.push_back(f);
        refresh(true);
    }
    // The prompt's stream reads into its frames, so it waits for the pieces of it being read.
    ~ExpertTier() {
        std::vector<format::ReadQueue::Id> cut;
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
            for (size_t f = 0; f < slot_.size(); ++f)
                if (slot_[f].stream) drop(f, cut);
        }
        cancel(cut);
        done_.notify_all();
        give_.notify_all();
        if (thread_.joinable()) thread_.join();
        for (std::thread& g : givers_) g.join();
        std::unique_lock<std::mutex> lock(m_);
        landed_.wait(lock, [&] { return !streaming_; });
    }
    // The most mappings a committed frame adds to the process, its own and the unused end of its last block (docs/src/backends-expert_tier.md, Giving frames back).
    static constexpr size_t kFrameMappings = 2;
    ExpertTier(const ExpertTier&) = delete;
    ExpertTier& operator=(const ExpertTier&) = delete;
    // Expires as the tier goes, so a holder that may outlive it, a ring's record of a state it served, reaches it only while this has not expired; the tier never goes during a call of a backend that holds it.
    std::weak_ptr<const void> alive() const { return alive_; }

    // A cached layer of `n_expert` experts laid in a frame as `shape` gives them, with `slots` slots starting with `cards` by slot, and each expert's share of a routing profile's picks `seed` (empty: none); its number.
    // Layers of one `pool` share its slots, each with those `dealt` names, ascending, or the first; without a pool a layer has its own.
    uint32_t add_layer(size_t n_expert, size_t slots, const ExpertShape& shape, const std::vector<uint32_t>& cards, const std::vector<double>& seed, size_t pool = ~size_t(0), const std::vector<uint32_t>& dealt = {}) {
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
        L.score.assign(n_expert, 0.0);
        L.let.assign(n_expert, 0);
        for (size_t e = 0; e < n_expert && e < seed.size(); ++e) L.score[e] = seed[e] * std::exp2((clock() - t0_) / kHalfLife);
        for (size_t s = 0; s < cards.size() && s < slots; ++s)
            if (cards[s] < n_expert) slot[home(s)] = {id, cards[s], true}, L.since[cards[s]] = 0;
        layers_.push_back(std::move(L));
        return id;
    }
    // Where the files hold the layer's stacks, each one run an expert, from which the prompt's stream reads it; a layer without them is left to its pulls.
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
    void heard_from(uint32_t layer, const uint32_t* picks) {
        std::lock_guard<std::mutex> lock(m_);
        Layer& L = layers_.at(layer);
        L.picks = picks;
        L.heard.assign(picks, picks + L.score.size());
    }

    // The layer's slots were put back to `cards` by slot outside a wave, with none in flight (Model::restore_homes): its record of who holds each slot follows.
    void reseat(uint32_t layer, const std::vector<uint32_t>& cards) {
        std::lock_guard<std::mutex> lock(m_);
        Layer& L = layers_.at(layer);
        std::vector<Slot>& slot = pools_[L.pool].slots;
        for (const uint32_t s : L.list) unseat(slot[s]), slot[s].expert = kNoExpert;
        for (size_t s = 0; s < cards.size() && s < L.list.size(); ++s)
            if (Slot& S = slot[L.list[s]]; cards[s] < L.frame.size()) S.layer = layer, S.expert = cards[s], S.seated = true, L.since[cards[s]] = L.pulls;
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

    // A pool slot an open layer borrows, and who held it: the lender's layer and its expert there, or kNoExpert for an empty slot.
    struct Lend {
        uint32_t slot = 0, layer = 0, expert = 0;
        uint64_t since = 0;  // the lender's `since` of that expert, which undo_lend puts back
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
        for (uint32_t l = 0; l < layers_.size(); ++l) {
            Layer& M = layers_[l];
            if (l == layer || M.pool != L.pool || !M.openers.empty()) continue;
            hear(M);
            // A lender keeps `floor` slots and at least one, since a view of 0 is its whole pool: its hottest residents, then empty slots.
            std::vector<std::pair<double, Lend>> mine;
            for (const uint32_t s : M.list) {
                const Slot& S = slot[s];
                if (!S.seated) mine.push_back({-1.0, {s, l, kNoExpert}});
                else mine.push_back({M.score[S.expert], {s, l, S.expert, M.since[S.expert]}});
            }
            std::sort(mine.begin(), mine.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second.slot < b.second.slot); });
            for (size_t i = std::min(std::max<size_t>(floor, 1), mine.size()); i < mine.size(); ++i) can.push_back(mine[i]);
        }
        std::sort(can.begin(), can.end(), [](const auto& a, const auto& b) { return a.first < b.first || (a.first == b.first && a.second.slot < b.second.slot); });
        std::stable_partition(can.begin(), can.end(), [&](const auto& c) { return !layers_[c.second.layer].moving; });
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
                out.push_back(S.seated ? Lend{*at, l, S.expert, M.since[S.expert]} : Lend{*at, l, kNoExpert});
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
            if (d.expert != kNoExpert) ++counts_.room_experts, counts_.room_hot += layers_[d.layer].score[d.expert] > need[n - 1];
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
    // The pass that has the room of `layer`'s pool, or none.
    std::optional<uint64_t> room_of(uint32_t layer) const {
        std::lock_guard<std::mutex> lock(m_);
        const std::vector<uint64_t>& o = pools_[layers_.at(layer).pool].room.openers;
        return o.empty() ? std::nullopt : std::optional<uint64_t>(o[0]);
    }
    // Pass `pass` leaves the open `layer`; with its last holder the borrowed slots go back empty to their lenders, which this returns, and the layer's experts in them leave the card, each copied back when a pull takes its slot (Slot).
    // With `room` it is the pool's room (lend_room) that comes back, here and in undo_lend and restore.
    std::vector<Lend> give_back(uint64_t pass, uint32_t layer, bool room = false) {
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
            unseat(P.slots[d.slot]);
            d.expert = kNoExpert;
            if (!room) L.list.erase(std::find(L.list.begin(), L.list.end(), d.slot));
            Layer& M = layers_[d.layer];
            M.list.insert(std::upper_bound(M.list.begin(), M.list.end(), d.slot), d.slot);
            P.slots[d.slot].moved = P.serial;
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
            if (room && !S.passed) S.layer = d.layer, S.expert = d.expert;
            if (d.expert != kNoExpert && S.layer == d.layer && S.expert == d.expert) S.seated = true, M.since[d.expert] = d.since;
            S.moved = P.serial;
        }
        --(room ? counts_.rooms : counts_.opens), (room ? counts_.room_slots : counts_.lent) -= o.borrowed.size(), ++counts_.failed_opens;
        if (o.short_open) --counts_.short_lends, o.short_open = false;
        o.borrowed.clear();
    }
    // By expert of `layer`, what its card count of picks is added to, modulo 2^32, for its need now in picks: the need the tier has less the picks that need has heard.
    std::vector<uint32_t> needs(uint32_t layer) {
        std::lock_guard<std::mutex> lock(m_);
        Layer& L = layers_.at(layer);
        hear(L);
        const double w = weight() / kPick;
        std::vector<uint32_t> out(L.score.size());
        for (size_t e = 0; e < out.size(); ++e) out[e] = uint32_t(std::min(L.score[e] / w, double(1u << 30))) - (e < L.heard.size() ? L.heard[e] : 0);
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
    // Undoes give_back(pass, layer), which returned `back`, where the device never recorded it: the layer holds the slots open again, empty, as the device still lists them.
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
            unseat(P.slots[d.slot]);
            P.slots[d.slot].moved = P.serial;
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
        return std::all_of(L.list.begin(), L.list.end(), [&](uint32_t s) { return slot[s].seated; });
    }
    // The layer's pool slots, ascending, as its wave scans them.
    std::vector<uint32_t> list(uint32_t layer) const {
        std::lock_guard<std::mutex> lock(m_);
        return layers_.at(layer).list;
    }

    // What a step's rows add to their picks, kPick a reply's row, which moves the clock as far through every layer; one relaxed add.
    void tick(uint64_t adds) { adds_.fetch_add(adds, std::memory_order_relaxed); }

    // Where a pull's bytes come from: a frame to copy from, one to read the file into first (fill), or one the prompt's stream is still reading (joined, until await); no frame reads the file into the ring alone.
    struct Use {
        uint8_t* frame = nullptr;
        bool fill = false, joined = false;
        bool held = false;  // a device reads the frame in place (pinned), so a wave that succeeded keeps it held past done, until release
        uint8_t* back = nullptr;  // a registered frame for the expert the pull takes the slot from, which the wave's copy back fills from the slot on the device, held and filling until release
        bool lost = false;        // the wave could not queue that copy, so release gives the frame back
        const ExpertShape* back_shape = nullptr;  // where that frame's layer lays an expert's stacks, the tier's own, which stands as no layer is added past the load
    };
    // A pull's entry word with this bit names the slot of the same pool the expert comes from, so it reads neither a frame nor a file (kernels/f32.gpu, kExpertInSlot).
    static constexpr uint32_t kInSlot = 0x40000000u;
    // The reader's call for a wave of `n` pulls of `layer`: moves the layer's record of its slots, counts each pull and gives each its Use, every frame held until done.
    // docs/src/backends-expert_tier.md, A wave's pulls, gives the pairs, and the wave's fields.
    void take(uint32_t layer, const uint32_t* pairs, size_t n, Use* uses, const ExpertWave& wave = {}) {
        std::lock_guard<std::mutex> lock(m_);
        Layer& L = layers_.at(layer);
        const uint64_t pass = wave.pass;
        const bool holds = wave.holds;
        // A wave of a pass that ended is a wave of no pass, so it opens no hold that nothing would close.
        const bool held = holds && !stopped(pass), early = held && open(pass, layer, wave.last);
        counts_.held_late += holds && !held;
        reach(pass, layer);
        hear(L);
        // Where the devices refused every frame asked so far no leaver could have one, so the pulls keep what they read.
        const bool backs = wave.backs && (counts_.pinned || !counts_.refused);
        L.backs = backs;
        for (size_t p = 0; p < n; ++p) {
            const uint32_t e = pairs[2 * p] & 0xffffu, s = pairs[2 * p] >> 16;
            const bool need = pairs[2 * p + 1] != 0, stays = pairs[2 * p + 1] & kInSlot;
            uses[p] = {};
            if (e >= L.frame.size()) continue;
            if (std::vector<Slot>& slot = pools_[L.pool].slots; s < slot.size()) {
                Slot& S = slot[s];
                unseat(S);
                if (backs && S.expert != kNoExpert) taken_.push_back({p, S.layer, S.expert});
                S.layer = layer, S.expert = e;
                if (S.wiped > wave.serial) S.expert = kNoExpert, S.passed = true;
                if (S.moved > wave.serial) stays ? ++counts_.stayed_moved : (++L.moved_pulls, ++counts_.moved_pulls);
                else S.seated = true, L.since[e] = L.pulls;
            }
            counts_.stayed += stays;
            if (stays) continue;
            ++L.pulls;
            if (const uint32_t f = L.frame[e]) {
                Frame& F = slot_[f - 1];
                // A read of the stream still in flight becomes the pull's: it goes first and the wave waits for it, so no expert is read twice.
                const bool joined = F.parts != 0;
                if (F.filling && !joined) {
                    ++counts_.met_filling;
                    counts_.held_reads += held, counts_.held_passed += held;
                    continue;
                }
                ++F.pins, uses[p] = {at(f - 1), false, joined}, ask(f - 1);
                counts_.hits += !joined;
                for (size_t i = 0; joined && i < L.shape.stacks; ++i) reads_.raise(F.read[i], held ? format::ReadQueue::Class::prompt : format::ReadQueue::Class::demand);
                if (held) {
                    counts_.held_hits += !joined;
                    if (F.stream) ++counts_.stream_used, counts_.stream_joined += joined;
                    F.kept = true, F.stream = false;
                }
                continue;
            }
            // A prompt's other pull takes only a free frame, as does a reply's where the layer copies back; another below every need held takes one the stream read before it reads past the tier.
            const bool takes = need && !held && !backs;
            size_t g = held ? room_held(layer, early) : takes ? room_for(L.score[e]) : fresh();
            const bool reply = takes && g == kNone;
            if (reply) g = room_streamed();
            if (held) ++counts_.held_reads, again(L, e);
            if (g == kNone) {
                counts_.held_passed += held;
                ++counts_.passed;
                continue;
            }
            slot_[g] = {layer, e, 1, true, true, held};
            slot_[g].reply = reply;
            L.frame[e] = uint32_t(g + 1);
            ++counts_.fills, uses[p] = {at(g), true}, ask(g);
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
        if (held) stream();
    }
    // Waits until a joined use's read has landed; false where it failed, whose frame is given up and whose pull reads the expert itself.
    bool await(Use& u) {
        std::unique_lock<std::mutex> lock(m_);
        const size_t f = index(u.frame);
        landed_.wait(lock, [&] { return !slot_[f].parts; });
        u.joined = false;
        if (!slot_[f].failed) return true;
        unpin(f);
        u.frame = nullptr;
        return false;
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
            stream();
        }
        cancel(cut);
    }
    // A prompt pass left flight, run to its end or stopped: it records no wave after this, and its flight goes once the readers have filled those it has.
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
    // A ring takes a prompt pass's wave (ExpertRing::request), which may throw before the wave is queued, the first opening the pass's flight, and its reader is done with one of `layer`.
    void wave_queued(uint64_t pass) {
        std::lock_guard<std::mutex> lock(m_);
        for (Flight& f : flights_)
            if (f.pass == pass) return void(++f.waves);
        flights_.push_back({pass, 1});
    }
    void wave_filled(uint64_t pass, uint32_t layer) noexcept {
        std::vector<format::ReadQueue::Id> cut;
        {
            std::lock_guard<std::mutex> lock(m_);
            reach(pass, layer);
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
                givers_.reserve(kGivers);
                while (givers_.size() < kGivers) givers_.emplace_back([this] { give(); });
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
                slot_[f].used = slot_[f].stream = false;
            }
            // The registration goes before the memory it holds, and the next commit of the frame is asked again.
            // Dropping one may wait on the devices' streams, which may wait on this thread's next ticket, so a giver drops it once any ask of the frame queued before is answered, then gives the memory back.
            if (const Pinned st = state_[f].load(std::memory_order_relaxed); st == Pinned::asking || st == Pinned::yes) {
                ++going_;
                pin_[f].going = true;
                gone_.push_back(f);
                give_.notify_one();
                continue;
            }
            state_[f].store(Pinned::unknown, std::memory_order_relaxed);
            pages_.decommit(lead_ + f * pitch_, frame_);
            uncommitted_.push_back(f);
            filled_ -= std::exchange(written_[f], false);
            --held_, ++counts_.dropped;
        }
    }

    struct Counts {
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
        size_t flights = 0;                                                  // prompt passes that queued a wave and have not ended or have one in a ring, none once each has ended and every ring drained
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
        double registering_ms = 0, giving_back_ms = 0;  // what the thread beside the reader spent making those registrations, refused ones included, and what the givers spent, each its own, dropping a shrink's registrations and memory
        size_t leaving = 0, asking = 0;    // of the frames held, those a shrink let go whose registration and memory the givers have still to give back, and those whose registration the thread beside the reader has still to make, asked or not
    };
    Counts counts() const {
        std::lock_guard<std::mutex> lock(m_);
        Counts c = counts_;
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
    // Bytes of the frames that lie in large pages, read from the system now for a report; nothing where it does not tell.
    std::optional<size_t> large_page_bytes() const { return core::large_page_bytes(data(), size()); }
    // Where `layer`'s expert `e` has its bytes in the tier, or null.
    const uint8_t* holds(uint32_t layer, uint32_t e) const {
        std::lock_guard<std::mutex> lock(m_);
        const uint32_t f = layers_.at(layer).frame.at(e);
        return f && !slot_[f - 1].filling ? at(f - 1) : nullptr;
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
    uint8_t* data() const { return pages_.data() + lead_; }
    size_t size() const { return frames_ * pitch_; }
    // The bytes of a frame that take memory, and the bytes from one frame to the next, whose rest never does.
    size_t frame() const { return frame_; }
    size_t pitch() const { return pitch_; }
    // Frame f, whose stacks lie at their ExpertShape::at, and the number of the frame at an address: the one place that turns either into the other.
    uint8_t* at(size_t f) const { return data() + f * pitch_; }
    size_t index(const uint8_t* frame) const { return size_t(frame - data()) / pitch_; }

private:
    static constexpr size_t kNone = ~size_t(0);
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
        std::vector<double> score;          // by expert its need, its decayed picks, scaled by 2^(t0_ / kHalfLife)
        const uint32_t* picks = nullptr;    // by expert the rows that picked it, which the layer's device adds to (heard_from), and those the needs have
        std::vector<uint32_t> heard;
        std::vector<uint8_t> let;           // by expert whether a held pass's read took its frame while one had still to come to it
        const format::FileReader* file[ExpertShape::kMost]{};  // with file_at, each stack's file and first expert (source)
        uint64_t file_at[ExpertShape::kMost]{};
        bool sourced = false;               // the stream may read its experts
        const void* reader = nullptr;       // the device whose ring takes its waves (bind)
    };
    // A pool slot: the layer and expert whose bytes it holds until a pull overwrites them, and whether that layer still finds the expert there, which a lend or return ends.
    struct Slot {
        uint32_t layer = 0, expert = kNoExpert;
        bool seated = false;
        uint64_t moved = 0;  // the pool's serial at its last lend or return
        uint64_t wiped = 0;  // the pool's serial as it last went to a pass's rows (lend_room), before which no wave's expert is still there
        bool passed = false;  // such a wave took it since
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
        uint32_t parts = 0;                 // the stacks of the stream's read that have not ended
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
    struct Pinning {
        std::shared_ptr<void> handle;
        bool going = false;  // its drop is queued, so a registration still asked for is not made
    };

    // Linux tells the devices of a change to a whole 2 MiB block when a mapping is split inside it, which stops their queues, so no two frames share one (docs/src/backends-expert_tier.md, Giving frames back).
    static constexpr size_t kBlock = size_t(2) << 20;
    static size_t span(size_t frame, size_t frames) {
        const size_t blocks = frame / kBlock + (frame % kBlock != 0);
        if (!frame || blocks > (SIZE_MAX - kBlock) / kBlock / std::max<size_t>(frames, 1)) throw std::runtime_error("expert tier: no frame, or more frames than an address space holds");
        return blocks * kBlock * frames;
    }
    double clock() const { return layers_.empty() ? 0.0 : double(adds_.load(std::memory_order_relaxed)) / kPick / double(layers_.size()); }
    // Adds to each expert's need the picks its layer's device counted since the last call; the count only grows, modulo 2^32, so one read late or before another is added by the next call.
    void hear(Layer& L) {
        const double w = weight() / kPick;
        for (size_t e = 0; e < L.heard.size(); ++e) {
            const uint32_t now = reinterpret_cast<const std::atomic<uint32_t>*>(L.picks + e)->load(std::memory_order_relaxed);
            const int32_t more = int32_t(now - L.heard[e]);
            if (more > 0) L.score[e] += double(more) * w, L.heard[e] = now;
        }
    }
    // A pick's weight now on the scores' scale; past 2^512 every score is scaled down, which keeps their order.
    double weight() {
        const double t = clock();
        if (t - t0_ > 512 * kHalfLife) {
            const double down = std::exp2(-(t - t0_) / kHalfLife);
            for (Layer& L : layers_)
                for (double& s : L.score) s *= down;
            t0_ = t;
        }
        return std::exp2((t - t0_) / kHalfLife);
    }
    // How early a frame goes, the greater first: a card's expert before one whose frame is its one copy off the file, of the card's the surest to stay there, then the lowest need.
    struct Rank {
        double stays, score;
        bool before(const Rank& o) const { return stays > o.stays || (stays == o.stays && score < o.score); }
    };
    // `stays`: the share of its layer's slots of pulls a card's expert is still sure to stay, as the slots give up the least recently used, which starts over once the card must have used it again.
    // It is -1 for a frame that is the one copy: of an expert no card holds, or of a layer whose waves copy no slot back, where a card's expert ranks by its need like any other.
    Rank rank(const Frame& F) const {
        const Layer& L = layers_[F.layer];
        const uint64_t since = L.since[F.expert], slots = L.list.size();
        if (!L.backs || since == kOff) return {-1, L.score[F.expert]};
        return {L.pulls - since >= slots ? 1.0 : double(slots - (L.pulls - since)) / double(slots), L.score[F.expert]};
    }
    // The lowest need of the experts whose frame is their one copy, 0 where there is none; not of those a held pass keeps or the prompt's stream read, whose frames no leaver gets.
    double least_kept() const {
        double least = std::numeric_limits<double>::infinity();
        for (const Frame& F : slot_)
            if (F.used && !F.filling && !F.kept && !F.stream && rank(F).stays < 0) least = std::min(least, layers_[F.layer].score[F.expert]);
        return std::isfinite(least) ? least : 0;
    }
    // The frame to let go first (Rank), none held or filling; with `any` false only a second copy or one needed less than `below`, and none a held pass keeps or the prompt's stream read.
    size_t victim(bool any, double below = 0) const {
        size_t best = kNone;
        Rank first{};
        for (size_t f = 0; f < slot_.size(); ++f) {
            const Frame& F = slot_[f];
            if (!F.used || F.pins || F.filling || (!any && (F.kept || F.stream))) continue;
            const Rank r = rank(F);
            if (!any && r.stays < 0 && r.score >= below) continue;
            if (best == kNone || r.before(first)) best = f, first = r;
        }
        return best;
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
    // The thread beside the reader: in queue order, registers each asked frame outside the lock, but one a shrink let go meanwhile, which its giver takes unregistered.
    // With nothing queued it asks the frames with an expert it has not seen, in frame order, so the load's frames are registered before their first pulls; once the tier goes it registers nothing more.
    void work() {
        std::unique_lock<std::mutex> lock(m_);
        for (;;) {
            done_.wait(lock, [&] { return stop_ || queued_ || (registrar_ && sweep_ < slot_.size()); });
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
                    handle = registrar_(at(f), frame_);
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
            if (pin_[f].going) give_.notify_one();
        }
    }
    // A giver: takes a leaving frame whose ask is answered, drops its registration, then gives its memory back, outside the lock.
    // A drop waits for the work its device's streams hold, so the frames let go together wait for the same work side by side, and no registration waits for one.
    void give() {
        std::unique_lock<std::mutex> lock(m_);
        for (;;) {
            size_t at = 0;
            give_.wait(lock, [&] {
                for (at = 0; at < gone_.size() && state_[gone_[at]].load(std::memory_order_relaxed) == Pinned::asking;) ++at;
                return at < gone_.size() || (stop_ && gone_.empty());
            });
            if (at == gone_.size()) return;
            const size_t f = gone_[at];
            gone_[at] = gone_.back();
            gone_.pop_back();
            if (stop_ && gone_.empty()) give_.notify_all();
            std::shared_ptr<void> handle = std::move(pin_[f].handle);
            pin_[f] = {};
            state_[f].store(Pinned::unknown, std::memory_order_relaxed);
            lock.unlock();
            const auto t0 = std::chrono::steady_clock::now();
            handle.reset();
            pages_.decommit(lead_ + f * pitch_, frame_);
            const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - t0;
            lock.lock();
            uncommitted_.push_back(f);
            filled_ -= std::exchange(written_[f], false);
            --held_, --going_, ++counts_.dropped;
            counts_.giving_back_ms += took.count();
        }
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
            pages_.commit(lead_ + f * pitch_, frame_);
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
        const Frame& F = slot_[f];
        layers_[F.layer].frame[F.expert] = 0;
        ++counts_.evicted, counts_.stream_taken += F.stream;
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
    // Pass `pass` has come to `layer`, and so past every layer before it (distances); with m_ held.
    void reach(uint64_t pass, uint32_t layer) noexcept {
        for (Flight& f : flights_)
            if (f.pass == pass) f.at = std::max(f.at, int64_t(layer));
    }
    // The flight of an ended pass goes with its last wave, and any layer it still holds closes, since nothing after it would, true where it went; with m_ held.
    bool land(uint64_t pass, std::vector<format::ReadQueue::Id>& cut) {
        for (size_t i = 0; i < flights_.size(); ++i)
            if (flights_[i].pass == pass && flights_[i].ended && !flights_[i].waves) {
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
    // By layer, how many layers a prompt pass is before it, the nearest pass's, or kNone for a layer behind them all; with m_ held.
    // A pass that holds no layer may still pull at the layer it is at, so that one waits for it too.
    void distances() {
        away_.assign(layers_.size(), kNone);
        for (const Hold& h : holds_) {
            // A pass is at the first layer it holds.
            if (std::any_of(holds_.begin(), holds_.end(), [&](const Hold& o) { return o.pass == h.pass && o.layer < h.layer; })) continue;
            for (size_t l = h.layer; l < away_.size(); ++l) away_[l] = std::min(away_[l], l - h.layer);
        }
        for (const Flight& f : flights_)
            if (std::none_of(holds_.begin(), holds_.end(), [&](const Hold& h) { return h.pass == f.pass; }))
                for (size_t l = size_t(std::max<int64_t>(f.at, 0)); l < away_.size(); ++l) away_[l] = std::min(away_[l], size_t(int64_t(l) - f.at));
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
            if (!yields(F, away_[layer]) || (early && away_[F.layer] != kNone) || (streams && (F.stream || F.reply))) continue;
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
    // The prompt's stream: reads the missing experts of the layers held passes are at and come to next, the most needed first, behind every other read; with m_ held.
    // It has no thread: a hold that opens or goes, and the end of each of its reads, let it go on, after a read it had no memory for too (docs/src/backends-expert_tier.md, The prompt's stream).
    void stream() noexcept try {
        // Twice what may be under way, so the disk goes from one expert to the next with no gap.
        const size_t most = 2 * reads_.depth_bytes(format::ReadQueue::Class::forecast);
        while (!stop_ && !holds_.empty() && streaming_ < most)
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
            Target t{l, away_[l], 0, tail, 0};
            for (uint32_t e = 0; e < L.frame.size(); ++e) {
                if (!missing(L, e)) continue;
                owed += begun || !t.away;
                if (std::any_of(holds_.begin(), holds_.end(), [&](const Hold& h) { return h.layer == l && std::find(h.failed.begin(), h.failed.end(), e) != h.failed.end(); })) continue;
                if (!t.left++ || L.score[e] > L.score[t.expert]) t.expert = e;
            }
            if (t.left && L.sourced) targets_.push_back(t);
        }
        if (targets_.empty()) return false;
        std::sort(targets_.begin(), targets_.end(), [](const Target& x, const Target& y) { return x.away != y.away ? x.away < y.away : x.left > y.left; });
        // The frames a running layer's pull could still take without one of the stream's own.
        const size_t most = budget_ / frame_, empty = free_.size() + std::min(uncommitted_.size(), most - std::min(held_, most));
        size_t room = empty;
        for (const Frame& F : slot_) room += yields(F, 0) && !F.stream && !F.reply;
        for (const Target& t : targets_) {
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
            if (!bytes) continue;
            ++F.parts, streaming_ += bytes;
            const auto end = [this, f, bytes](bool ok) {
                streaming_ -= bytes;
                part(f, ok);
            };
            try {
                F.read[i] = reads_.submit(format::ReadQueue::Class::forecast, *L.file[i], L.file_at[i] + L.shape.first(i, F.expert), at(f) + L.shape.at[i], bytes, [this, end](bool ok) {
                    std::lock_guard<std::mutex> lock(m_);
                    end(ok);
                    stream();
                    // Under the lock, since the destructor may let the tier go once it sees nothing streaming.
                    landed_.notify_all();
                });
            } catch (const std::exception&) {
                end(false);
            }
        }
        ask(f);
        part(f, true);
    }
    // One stack of frame f's read ahead ended; the last one leaves the frame with its expert, or free where a stack failed and no wave has joined it; with m_ held.
    void part(size_t f, bool ok) {
        Frame& F = slot_[f];
        F.failed = F.failed || !ok;
        if (--F.parts) return;
        F.filling = false;
        if (!F.failed) {
            wrote(f);
            counts_.stream_unused += F.cut;
            return;
        }
        // One that failed is left to its pull; one that was cancelled, or that there is no memory to note, may be read again.
        try {
            for (Hold& h : holds_)
                if (!F.cut && h.layer == F.layer) h.failed.push_back(F.expert);
        } catch (const std::bad_alloc&) {
        }
        ++counts_.stream_dropped;
        F.stream = F.kept = false;
        layers_[F.layer].frame[F.expert] = 0;
        if (!F.pins) F = {}, free_.push_back(f);
    }

    static constexpr std::chrono::milliseconds kReadEvery{250};
    const size_t frame_, pitch_, reserve_;
    HostSwing swing_;
    const Room room_;
    core::HostPages pages_;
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
    struct Target {
        uint32_t layer;
        size_t away, left, tail;
        uint32_t expert;
    };
    std::vector<size_t> away_;                     // by layer, distances
    std::vector<Target> targets_;                  // stream_next's, kept for its memory
    size_t streaming_ = 0;                         // the bytes of the prompt's stream queued or being read
    std::condition_variable landed_;               // a read of the stream ended
    // A prompt pass in flight: its waves in the rings, the last layer it came to, whether it records no more, and whether it was stopped, so that its waves hold nothing.
    struct Flight {
        uint64_t pass, waves;
        int64_t at = -1;
        bool ended = false, stopped = false;
    };
    std::vector<Flight> flights_;                  // from a pass's first wave until it has ended and every ring has filled its waves
    std::vector<Gone> taken_;                      // take's own list of a wave
    size_t held_ = 0, filled_ = 0, budget_ = 0, going_ = 0;    // frames with memory, of them those whose bytes have arrived, the budget in bytes, and of the held frames those the givers still give back
    std::vector<size_t> work_;                     // a ring of the frames thread_ is to register, queued_ of them from head_
    std::vector<size_t> gone_;                     // the frames a shrink let go that no giver has taken
    size_t head_ = 0, queued_ = 0, asking_ = 0, sweep_ = 0;  // sweep_: the next frame thread_ looks at with nothing queued
    Pin registrar_;                               // the first in-place device's registration, which every registration uses (registrar)
    std::atomic<const std::type_info*> kind_{nullptr};  // that device's kind, set once registrar_ is
    std::atomic<uint64_t> other_kind_{0};         // the steps of a device of another kind that asked, refused
    std::atomic<uint64_t> unstarted_{0};          // the steps whose registrar could not start its thread or keep `make`, which read no frame in place
    std::condition_variable done_, give_;          // work for thread_, and for a giver
    std::once_flag beside_;                       // thread_ and the givers started, by the registrar's first call
    std::thread thread_;
    static constexpr size_t kGivers = 8;           // the drops that wait side by side (docs/src/backends-expert_tier.md)
    std::vector<std::thread> givers_;
    bool stop_ = false;
    double t0_ = 0;
    std::atomic<uint64_t> adds_{0};
    std::chrono::steady_clock::time_point checked_{};
    Counts counts_;
};

}  // namespace backend
