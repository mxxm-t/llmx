#pragma once
// The device expert cache's ring and reader (docs/src/backends-expert_ring.md): the one owner, for every GPU backend, of the thread that copies a wave's missing experts into ring entries the device pulls from.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "backends/backend.hpp"
#include "backends/expert_tier.hpp"
#include "core/job_threads.hpp"
#include "core/nap.hpp"
#include "format/file_reader.hpp"

namespace backend {

// A device's ring: an exchange of host-coherent words and 2 * half ring entries a stack, allocated here as Memory::host_coherent, and the reader that fills them.
// The exchange holds a header (kFault, kUnplaced) and two halves that waves alternate by their seq, each a 64-bit ticket, the pulls n, the seq's low word and n pairs {slot << 16 | expert, ring entry}, each part on 64 bytes.
class ExpertRing {
public:
    static constexpr size_t kFault = 0, kUnplaced = 1;
    static constexpr size_t kTicket = 0, kPulls = 2, kTag = 3, kPairs = 4;
    static constexpr size_t kHalf = 8;               // experts a wave, half the ring's entries
    static constexpr size_t kMaxHalf = 64;           // llmx_expert_wave's want list
    static constexpr size_t kThreads = 4;
    static constexpr uint64_t kSeqLimit = uint64_t(1) << 31;
    // Added to a failed wave's ticket: above every seq, and not the top bit, since a stream's wait may compare as signed and would never pass it.
    static constexpr uint64_t kFailed = uint64_t(1) << 62;
    static constexpr size_t kAlign = 16;  // words a header or half is rounded up to
    static constexpr size_t kChunk = 65536;  // bytes of a stack's entry one pull workgroup copies
    static size_t half_words(size_t half) { return (kPairs + 2 * half + kAlign - 1) / kAlign * kAlign; }
    static size_t words(size_t half) { return kAlign + 2 * half_words(half); }

    ExpertRing(Backend& b, size_t half, const size_t entry[3]) : b_(b), half_(half), pool_(kThreads - 1) {
        if (!half || half > kMaxHalf) throw std::runtime_error("expert ring: a wave of " + std::to_string(half) + " experts, outside 1 to 64");
        xchg_ = b.alloc(words(half) * sizeof(uint32_t), Memory::host_coherent);
        exchange_ = (uint32_t*)const_cast<void*>(xchg_->host_ptr());
        for (int i = 0; i < 3; ++i) {
            entry_[i] = entry[i];
            mem_[i] = b.alloc(size_mul(2 * half, entry[i]), Memory::host_coherent);
            ring_[i] = (uint8_t*)const_cast<void*>(mem_[i]->host_ptr());
        }
        reader_ = std::thread([this] { read(); });
    }
    ~ExpertRing() {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
        }
        cv_.notify_all();
        reader_.join();
    }
    ExpertRing(const ExpertRing&) = delete;
    ExpertRing& operator=(const ExpertRing&) = delete;

    // A layer's host stacks: each stack's first expert and an expert's bytes, the same in its ring entries, and where given the file read in place of its memory (ExpertSlots::Stack).
    struct Source {
        const uint8_t* at[3];
        size_t stride[3];
        const format::FileReader* file[3];
        uint64_t file_at[3];
        ExpertSlots::RingCounts* counts;
        ExpertTier* tier;
        uint32_t tier_layer;
        bool one_row;
        bool by_tag;  // the reader takes a wave by its half's tag, where the ticket may retire only behind the pull that waits for the reader (Api::batched_events)
    };
    // The source of a cached step over layer `c`, with the layer's counts, in which a one-row step is counted.
    static Source source(const ExpertSlots& c, size_t rows) {
        Source s{};
        for (int i = 0; i < 3; ++i) {
            const ExpertSlots::Stack& st = c.stack[i];
            s.at[i] = st.host, s.stride[i] = st.stride, s.file[i] = st.file, s.file_at[i] = st.file_at;
        }
        s.counts = c.counts;
        s.tier = c.tier, s.tier_layer = c.tier_layer;
        s.one_row = rows == 1;
        if (s.counts && s.one_row) s.counts->one_steps.fetch_add(1, std::memory_order_relaxed);
        if (s.tier) s.tier->tick(rows);
        return s;
    }

    // Bytes [at, at + len) of expert e of stack i where the reader takes them: the host's memory or the file.
    static void copy_expert(const Source& s, int i, size_t e, size_t at, uint8_t* to, size_t len) {
        const size_t stride = s.stride[i];
        if (!s.file[i]) std::memcpy(to, s.at[i] + e * stride + at, len);
        else if (s.file[i]->read(s.file_at[i] + e * stride + at, to, len) != len) throw std::runtime_error("expert ring: a short read of an expert");
    }

    // A wave's `n` pulls, pairs[2 p] = slot << 16 | expert, copied in pieces over `pool` into ring entries base + p of each stack, through the host's tier where the source has one; the pulls the host served from memory.
    static size_t copy_wave(const Source& s, const uint32_t* pairs, size_t n, uint8_t* const ring[3], size_t base, core::JobThreads& pool) {
        ExpertTier::Use uses[kMaxHalf];
        if (n > kMaxHalf) throw std::runtime_error("expert ring: a wave of more pulls than its want list");
        if (s.tier) s.tier->take(s.tier_layer, pairs, n, s.one_row, uses);
        try {
            size_t pieces[3], off[3] = {0, s.stride[0], s.stride[0] + s.stride[1]};
            for (int i = 0; i < 3; ++i) pieces[i] = (s.stride[i] + ExpertSlots::kPiece - 1) / ExpertSlots::kPiece;
            const size_t per = pieces[0] + pieces[1] + pieces[2];
            pool.run(n * per, [&](size_t job) {
                const size_t p = job / per;
                size_t q = job % per;
                int i = 0;
                while (q >= pieces[i]) q -= pieces[i++];
                const size_t e = pairs[2 * p] & 0xffffu, stride = s.stride[i], at = q * ExpertSlots::kPiece, len = std::min(ExpertSlots::kPiece, stride - at);
                uint8_t* to = ring[i] + (base + p) * stride + at;
                const ExpertTier::Use& u = s.tier ? uses[p] : ExpertTier::Use{};
                if (!u.frame) return copy_expert(s, i, e, at, to, len);
                uint8_t* kept = u.frame + off[i] + at;
                if (u.fill && s.file[i]->read(s.file_at[i] + e * stride + at, kept, len) != len) throw std::runtime_error("expert ring: a short read of an expert");
                std::memcpy(to, kept, len);
            });
        } catch (...) {
            if (s.tier) s.tier->done(uses, n, false);
            throw;
        }
        size_t host = 0;
        if (!s.tier) return 0;
        for (size_t p = 0; p < n; ++p) host += uses[p].frame && !uses[p].fill;
        s.tier->done(uses, n, true);
        return host;
    }

    // A fault from a pull or a short round, thrown once the device is idle by the backend's next check of its results or by the next cached step.
    // It leaves slots claiming experts whose bytes never came, so every live state the ring served is zeroed first.
    static void raise(const std::unique_ptr<ExpertRing>& ring, Backend& b, const std::string& prefix) {
        if (!ring || !ring->faulted()) return;
        b.sync();
        ring->reset();
        ring->emptied_ = ring->emptying_ = true;
        for (const auto& [owner, n] : ring->states_) {
            const BufferPtr s = owner.lock();
            if (!s) continue;
            const std::vector<uint32_t> zero(n, 0);
            b.write(*s, 0, zero.data(), n * sizeof(uint32_t));
        }
        b.sync();
        ring->emptying_ = false;
        throw std::runtime_error(prefix + "an expert cache pull found its experts unread, or a step's experts outnumbered what its slots took; the cache starts empty");
    }
    // The device's ring for `c`'s step, made at its first cached step and again for a wider expert, the layers it served kept.
    static ExpertRing& of(std::unique_ptr<ExpertRing>& ring, Backend& b, const ExpertSlots& c, const std::string& prefix) {
        raise(ring, b, prefix);
        // Pulls compare the seq's low word, so the ring starts over long before it wraps.
        if (ring && ring->seq_ >= kSeqLimit) {
            b.sync();
            ring->reset();
        }
        bool fits = ring != nullptr;
        for (int i = 0; i < 3 && fits; ++i) fits = c.stack[i].stride <= ring->entry_[i];
        if (!fits) {
            size_t entry[3];
            std::vector<std::pair<std::weak_ptr<Buffer>, size_t>> states;
            const bool emptied = ring && ring->emptied_;
            for (int i = 0; i < 3; ++i) entry[i] = std::max(ring ? ring->entry_[i] : 0, c.stack[i].stride);
            if (ring) {
                b.sync();
                states = std::move(ring->states_);
            }
            ring.reset();
            ring = std::make_unique<ExpertRing>(b, kHalf, entry);
            ring->states_ = std::move(states);
            ring->emptied_ = emptied;
        }
        auto& st = ring->states_;
        st.erase(std::remove_if(st.begin(), st.end(), [](const auto& s) { return s.first.expired(); }), st.end());
        if (std::find_if(st.begin(), st.end(), [&](const auto& s) { return s.first.lock().get() == c.state.buffer; }) == st.end()) st.push_back({c.state_owner, c.words()});
        return *ring;
    }

    size_t half() const { return half_; }
    // The exchange and each stack's entries, which a pull binds, and an entry's bytes.
    const Buffer& exchange_buffer() const { return *xchg_; }
    const Buffer& entries(int i) const { return *mem_[i]; }
    // The next wave's seq, from 1, and the word its half starts at.
    uint64_t next() { return ++seq_; }
    size_t half_at(uint64_t seq) const { return kAlign + (seq & 1) * half_words(half_); }

    // A step's rounds and a round's waves, fixed by the host: rounds of the slots cover every picked expert, and a round's waves every slot it can fill.
    // Where the slots are full from the load, a step of several rounds runs the picks they hold first, with no wave, and its other rounds cover the experts outside them.
    struct Plan {
        size_t rounds, waves;   // the rounds with waves before them, and each one's waves
        bool held = false;      // a round without waves comes first
    };
    static Plan plan(size_t entries, size_t n_expert, size_t slots, size_t half, bool full) {
        const auto over = [](size_t n, size_t by) { return (n + by - 1) / by; };
        const size_t needed = std::min(entries, n_expert), rounds = over(needed, slots);
        if (full && rounds > 1) {
            const size_t outside = std::min(entries, n_expert - slots);
            if (over(outside, slots) < rounds) return {over(outside, slots), over(std::min(slots, outside), half), true};
        }
        return {rounds, over(std::min(slots, needed), half)};
    }
    Plan plan(size_t entries, const ExpertSlots& c) const { return plan(entries, c.n_expert, c.slots, half_, c.full && !emptied_); }
    // A cached step's order, the one every backend records: wave g + 1 before pull g, and round r + 1's first wave after round r's ids and before its products, so the reader's copies overlap device work.
    // wave(land) records a wave and hands it to request, returning its seq, land false where products recorded after it still read its slots; pull(seq) waits and copies; round(r, last) runs the ids; products() the round's experts.
    template <class Wave, class Pull, class Round, class Products>
    static void run(const Plan& p, Wave&& wave, Pull&& pull, Round&& round, Products&& products) {
        if (p.held) round(size_t(0), false);
        uint64_t cur = wave(!p.held);
        if (p.held) products();
        for (size_t r = 0; r < p.rounds; ++r) {
            for (size_t w = 0; w < p.waves; ++w) {
                const uint64_t next = w + 1 < p.waves ? wave(true) : 0;
                pull(cur);
                cur = next;
            }
            round(r, r + 1 == p.rounds);
            if (r + 1 < p.rounds) cur = wave(false);
            products();
        }
    }

    // A cached step's own refusals, before its ring: another expert count, over 65535 slots or experts, or scaled stacks.
    static void check_step(const MoeStep& m, const std::string& prefix) {
        const ExpertSlots& c = *m.slots;
        const size_t n_expert = m.router.rows;
        if (n_expert != c.n_expert || c.slots > 0xffff || n_expert > 0xffff || m.gate.weight.scales.buffer || m.up.weight.scales.buffer || m.down.scales.buffer)
            throw std::runtime_error(prefix + "an expert cache step of another expert count, over 65535 slots or experts, or of scaled stacks");
    }
    // Each stack of `c` checked against this ring (alignment, allocation, width) and then handed to stack(i, s); the kChunk pieces of the widest stack a pull copies.
    template <class Stack>
    size_t stacks(const ExpertSlots& c, const std::string& prefix, Stack&& stack) const {
        size_t chunks = 0;
        for (int i = 0; i < 3; ++i) {
            const ExpertSlots::Stack& s = c.stack[i];
            if (s.stride % 16 || !s.host || s.dst->size() < c.slots * s.stride || s.stride > entry_[i])
                throw std::runtime_error(prefix + "an expert cache stack off its alignment, outside its allocation or wider than the ring");
            stack(i, s);
            chunks = std::max<size_t>(chunks, (s.stride + kChunk - 1) / kChunk);
        }
        return chunks;
    }
    // A cached step once routed and marked: run's rounds, each round's products reading the slots `round_ids` holds and keeping the down products as parts, then one combine in j order and the shared expert.
    // B is the backend, whose routed_parts and combine_parts keep and join the parts.
    template <class B, class Wave, class Pull, class Round>
    void finish(B& b, const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs, Dtype dtype, CSlice round_ids, Wave&& wave, Pull&& pull, Round&& round) const {
        const ExpertSlots& c = *m.slots;
        const size_t k = m.k, ff = m.gate.rows, entries = size_mul(rows, k);
        const RowRuns entry_runs = scale_runs(runs, k, *m.scratch);
        // A round's products: entries outside it read no expert, so their parts keep the rounds before, which nothing else writes until the combine.
        const auto products = [&] {
            const Backend::Routing routing{round_ids, m.weights, k, c.slots};
            b.matmul_experts({m.gate, m.up}, h, nin, rows, routing, runs, dtype);
            b.silu_mul(m.act, m.gate.out, m.up.out, entries * ff, m.glu, entry_runs);
            b.routed_parts(m.down, m.act, ff, nin, rows, routing, runs, dtype);
        };
        run(plan(entries, c), wave, pull, round, products);
        b.combine_parts(y, nin, rows, Backend::Routing{m.ids, m.weights, k, m.router.rows});
        b.moe_shared(m, h, y, nin, rows, runs, dtype);
    }

    // After the recording thread has submitted wave `seq` under ticket t: the reader waits for t, then fills the wave's pulls and writes its ticket.
    void request(Ticket t, uint64_t seq, const Source& s) {
        {
            std::lock_guard<std::mutex> lock(m_);
            queue_.push_back({t, seq, s});
        }
        cv_.notify_one();
    }
    // Whether a wave failed, a pull found its ticket unfilled or a last round left a picked expert outside a slot, read from the host's copy of the header, or a write of raise() failed before every state was zeroed.
    bool faulted() const { return emptying_ || load(exchange_ + kFault) || load(exchange_ + kUnplaced); }
    // Once the device has retired every requested wave: the reader idle, so it touches no layer's counts or host stacks after their model goes.
    void drain() {
        std::unique_lock<std::mutex> lock(m_);
        idle_.wait(lock, [this] { return queue_.empty() && !busy_; });
    }
    // Once the device is idle and the queue drained: tickets and header back to zero and seq from 1 again, so the caller can zero its slot states and start over.
    void reset() {
        drain();
        std::memset(exchange_, 0, words(half_) * sizeof(uint32_t));
        std::atomic_thread_fence(std::memory_order_seq_cst);
        seq_ = 0;
    }

private:
    struct Request {
        Ticket t;
        uint64_t seq;
        Source s;
    };
    static uint64_t ns(std::chrono::steady_clock::duration d) { return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(d).count(); }
    static uint32_t load(const uint32_t* w) { return reinterpret_cast<const std::atomic<uint32_t>*>(w)->load(std::memory_order_acquire); }
    // Whether the wave's own ticket is in its half: the ticket's low word, as only a wave that took nothing writes it before the reader, and the device writes a later wave's words after it.
    static bool self_ticketed(const uint32_t* w, uint64_t seq) { return load(w + kTicket) >= (uint32_t)seq; }

    void read() {
        for (;;) {
            Request r;
            {
                std::unique_lock<std::mutex> lock(m_);
                cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
                if (queue_.empty()) return;
                r = queue_.front();
                queue_.pop_front();
                busy_ = true;
            }
            fill(r);
            {
                std::lock_guard<std::mutex> lock(m_);
                busy_ = false;
            }
            idle_.notify_all();
        }
    }
    // Until the device has written the wave's tag, its last word, or the wave's own ticket, or the ticket retires without either, as a failed submission's does.
    // Asking the ticket also sends off the batch its event is in, which a runtime that gathers work may not have done yet.
    void await_tag(const uint32_t* w, const Request& r) {
        core::poll([&] { return load(w + kTag) == (uint32_t)r.seq || self_ticketed(w, r.seq) || b_.done(r.t); });
    }
    // The reader calls the backend only to learn that the wave ran; a failed submission retires without its work, so a half neither tagged with the seq nor ticketed by its wave has failed (backend.hpp, Backend::wait).
    // A wave that took nothing writes its own ticket, and the device may then fill the half with the wave two after it, so pulls read before that ticket shows are dropped.
    void fill(const Request& r) {
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t* w = exchange_ + half_at(r.seq);
        if (r.s.by_tag) await_tag(w, r);
        else b_.wait(r.t);
        const auto t1 = std::chrono::steady_clock::now();
        const auto ticket = [&](uint64_t v) { reinterpret_cast<std::atomic<uint64_t>*>(w + kTicket)->store(v, std::memory_order_release); };
        // A failed wave still gets a ticket, or the pull that waits for it would never return; the fault goes first, since a pull of nothing sets none.
        const auto fail = [&] {
            reinterpret_cast<std::atomic<uint32_t>*>(exchange_ + kFault)->store(1, std::memory_order_release);
            ticket(r.seq | kFailed);
        };
        const bool tagged = load(w + kTag) == (uint32_t)r.seq;
        size_t n = tagged ? load(w + kPulls) : 0;
        if (self_ticketed(w, r.seq)) n = 0;
        else if (!tagged) return fail();
        const size_t base = (r.seq & 1) * half_;
        if (ExpertSlots::RingCounts* c = r.s.counts) {
            c->waves.fetch_add(1, std::memory_order_relaxed);
            c->wait_ns.fetch_add(ns(t1 - t0), std::memory_order_relaxed);
        }
        if (!n) return;
        // A pull may pass its wait on the failed ticket of its half's last wave, and a slot may lack its expert's bytes, so a faulted ring takes no wave until the cache starts over (raise).
        bool failed = n > half_ || faulted();
        size_t host = 0;
        if (!failed) {
            try {
                host = copy_wave(r.s, w + kPairs, n, ring_, base, pool_);
                for (size_t p = 0; p < n; ++p) w[kPairs + 2 * p + 1] = uint32_t(base + p);
            } catch (const std::exception&) {
                failed = true;
            }
        }
        if (ExpertSlots::RingCounts* c = r.s.counts) {
            const uint64_t t = ns(std::chrono::steady_clock::now() - t1);
            c->read_ns.fetch_add(t, std::memory_order_relaxed);
            if (!failed) {
                c->pulled.fetch_add(n, std::memory_order_relaxed);
                c->kept.fetch_add(host, std::memory_order_relaxed);
                c->bytes.fetch_add(n * (r.s.stride[0] + r.s.stride[1] + r.s.stride[2]), std::memory_order_relaxed);
            }
            if (r.s.one_row) {
                c->one_pulled.fetch_add(n, std::memory_order_relaxed);
                if (!failed) c->one_kept.fetch_add(host, std::memory_order_relaxed);
                c->one_read_ns.fetch_add(t, std::memory_order_relaxed);
            }
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (failed) fail();
        else ticket(r.seq);
        if (r.s.tier) r.s.tier->refresh();
    }

    Backend& b_;
    const size_t half_;
    BufferPtr xchg_, mem_[3];
    size_t entry_[3];
    uint32_t* exchange_;
    uint8_t* ring_[3];
    std::vector<std::pair<std::weak_ptr<Buffer>, size_t>> states_;  // the layers' states the ring served and their words, zeroed on a fault while they live
    uint64_t seq_ = 0;
    bool emptying_ = false;  // a fault's writes have not all ended, set with the reader idle: a layer may still name slots whose bytes never came
    bool emptied_ = false;  // a fault has emptied the slots of the layers served, so none counts as full from the load again
    core::JobThreads pool_;
    std::mutex m_;
    std::condition_variable cv_, idle_;
    std::deque<Request> queue_;
    bool stop_ = false, busy_ = false;
    std::thread reader_;
};

}  // namespace backend
