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

// A device's ring: an exchange of host-coherent words and 2 * half ring entries a stack, allocated here as Memory::host_coherent, and the reader that fills them (docs/src/backends-expert_ring.md, the exchange).
// A wave writes a pull's pair with its need as the second word, 1 where a reply's row picked the expert, and the reader writes the ring entry there once ExpertTier::take has read it.
class ExpertRing {
public:
    static constexpr size_t kFault = 0, kUnplaced = 1;
    static constexpr size_t kTicket = 0, kPulls = 2, kTag = 3, kPairs = 4;
    static constexpr size_t kBack = 4;               // a half's 64-bit word in the header, its wave's seq once its copies back have ended (Held)
    static constexpr size_t kHalf = 8;               // experts a wave, half the ring's entries
    static constexpr size_t kMaxHalf = 64;           // llmx_expert_wave's want list
    static constexpr size_t kThreads = 4;
    static constexpr uint64_t kSeqLimit = uint64_t(1) << 31;
    static constexpr size_t kAlign = 16;  // words a header or half is rounded up to
    static constexpr size_t kChunk = 65536;  // bytes of a stack's entry one pull workgroup copies
    static constexpr size_t kStretches = 8;  // stretches of a step's entries the mark takes; a step of more counts its last ones as one of a prompt and is counted (RingCounts::reply_cut)
    // A cached step's entries as llmx_expert_mark reads them, `n` stretches in order: stretch i ends before entry end[i], continues replies where bit i of `reply` is set, and each of its entries adds pick[i] to its expert's count.
    struct Stretches {
        uint32_t n = 0, reply = 0, end[kStretches] = {}, pick[kStretches] = {};
    };
    static constexpr uint32_t kInFrame = 0x80000000u;  // a pull's entry word naming a frame of the host's tier, which the device reads in place (kernels/f32.gpu, kExpertInFrame)
    static constexpr uint32_t kLanded = 0xffffffffu;   // a pull whose bytes Backend::land copies into its slot before the ticket, which the device's pull skips (kernels/f32.gpu, kExpertLanded)
    static size_t half_words(size_t half) { return (kPairs + 2 * half + kAlign - 1) / kAlign * kAlign; }
    static size_t words(size_t half) { return kAlign + 2 * half_words(half); }

    ExpertRing(Backend& b, size_t half, const size_t entry[3]) : b_(b), half_(half), pool_(kThreads - 1) {
        if (!half || half > kMaxHalf) throw std::runtime_error("expert ring: a wave of " + std::to_string(half) + " experts, outside 1 to 64");
        xchg_ = b.alloc(words(half) * sizeof(uint32_t), Memory::host_coherent);
        exchange_ = (uint32_t*)const_cast<void*>(xchg_->host_ptr());
        early_ = b.alloc(2 * Landing::kWords * sizeof(uint64_t), Memory::host_coherent);
        // A wave holds at most its pulls' frames and as many copied back, so copy_wave's pushes after its copies are queued never allocate.
        for (Held& h : held_) h.frames.reserve(2 * kMaxHalf);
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

    // A layer's host stacks: where an expert's bytes lie, each stack's first expert, and where given the file read in place of its memory (ExpertSlots::Stack).
    struct Source {
        ExpertShape shape;
        const uint8_t* at[ExpertShape::kMost];
        const format::FileReader* file[ExpertShape::kMost];
        uint64_t file_at[ExpertShape::kMost];
        ExpertSlots::RingCounts* counts;
        ExpertTier* tier;
        uint32_t tier_layer;
        Backend* back;            // the backend whose slot stream copies a slot back into a registered frame for the tier (Backend::queue_expert_slots), or null
        const ExpertSlots* slots; // the layer's cache, whose slots a copy back reads and a landing writes
        bool one_row, reply;      // a one-row step, counted as decode's; a step a run of which continues a reply, read first (RowRun::reply)
        Stretches stretches;      // whose entries they are and what each adds
        uint64_t pass;            // a prompt pass's step, by the pass's number, else 0, which the tier follows from layer to layer (ExpertTier::take)
        bool held;                // the pass is held: its pulls keep frames in the tier until it closes the layer
        bool close;               // the step is the layer's last of its held pass, so the tier reads no more ahead for the layer and the reader closes the pass's hold on the layer after the step's last wave
        bool place;               // the device's pull reads a frame in place, pinned through the tier's registrar (ExpertTier::registrar)
        bool leaves;              // a prompt's last step at the layer, whose slots start the reply: its waves leave the most picked experts in them (plan), which later waves take last (llmx_expert_round)
        bool by_tag;              // the reader takes a wave by its half's tag, where the ticket may retire only behind the pull that waits for the reader (Api::batched_events)
        uint64_t serial = ~uint64_t(0);  // the tier's pool serial when the step was recorded, past which a moved slot is not its waves' to name (ExpertTier::take)
        uint64_t nth = 0;         // a one-row step's number among the layer's, from 1 (RingCounts::add_ends)
        bool moves = false;       // a close's wave, whose pulls copy experts between the pool's slots (closing)
        bool full = false;        // every slot of the layer held an expert when the step was recorded, by its tier's record (plan)
    };
    // The frames a wave left for its half's pull to read in place, held in their tier until the half's next wave has run.
    // A wave's copies back fill frames among them on the slot stream, which writes the pull's ticket behind them (backs): their release waits for a proof the copies ran (settle).
    struct Held {
        ExpertTier* tier = nullptr;
        std::vector<uint8_t*> frames;
        bool backs = false;
        const Buffer* words = nullptr;  // the ring's exchange, whose word of the half at byte `back_at` the slot stream sets to `seq` behind the copies back, for Landing
        size_t back_at = 0;
        uint64_t seq = 0;
        void release() {
            if (tier && !frames.empty()) tier->release(frames.data(), frames.size());
            frames.clear();
            backs = false;
        }
        // After a wait for its copies back threw: its frames stay pinned and filling in their tier, so none is read or given back while a copy may still land.
        void strand() {
            frames.clear();
            backs = false;
        }
    };
    // A wave's pulls by the path the device reads them on (ExpertSlots::RingCounts).
    struct Paths {
        uint64_t in_frame = 0, no_frame = 0, late = 0, unpinned = 0, no_place = 0, landed = 0;
    };
    // Whether a wave whose slots are free once it retired (request) may have its frames copied into them by Backend::land.
    static bool may_land(const Backend& b, const Source& s, bool free) { return free && s.place && b.lands(); }
    // One wave's landings (Backend::land): its registered frames copied into their slots beside the device's work, while the wave's other reads run (early) or behind the last (finish).
    // The engine runs the calls in order, so the ticket, the last call's word, comes behind every byte (docs/src/backends-expert_ring.md).
    class Landing {
    public:
        // `words` holds a word an early call, kWords from byte `at`; the wave's own ticket, `after`, has retired.
        Landing(Backend& b, const Source& s, const uint32_t* pairs, Ticket after, uint64_t seq, bool free, Buffer& words, size_t at) : b_(b), s_(s), pairs_(pairs), after_(after), seq_(seq), at_(at), free_(may_land(b, s, free)), words_(words) {}
        ~Landing() { wait(); }
        static constexpr size_t kWords = kMaxHalf * ExpertShape::kMost;
        // A wave with copies back, whose slots a landing must find read; set before the wave's first read.
        void behind(const Held& h) { back_ = &h; }
        // Pull p's stack i, whole in the registered frame of `u`, copied now where the slot is free; any thread's, false leaves it to finish.
        bool early(size_t p, size_t i, const ExpertTier::Use& u) noexcept {
            if (!free_ || !s_.shape.stride[i]) return false;
            const std::lock_guard<std::mutex> lock(m_);
            if (!open() || calls_ == kWords) return false;
            try {
                const Backend::Piece piece = one(p, i, u.frame);
                if (!b_.land(&piece, 1, after_, words_, at_ + calls_ * sizeof(uint64_t), seq_)) return false;
            } catch (const std::exception&) {
                return false;
            }
            ++calls_, landed_[p] |= uint8_t(1u << i);
            if (s_.counts) s_.counts->land_early.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        // Once no read of the wave runs: what no early call took of its `n` pulls read from frames (kInFrame), then the ticket at byte `ticket` of `xchg`; false leaves them all to the device's pull in place, counted by its reason.
        // `count` adds the wave's counts from `paths` before the ticket can let the step's results out, and a refusal takes the landed ones back.
        template <class Count>
        bool finish(uint32_t* pairs, size_t n, Buffer& xchg, size_t ticket, Paths& paths, Count&& count) {
            if (!paths.in_frame || !s_.place || !b_.lands()) return false;
            ExpertSlots::RingCounts* const c = s_.counts;
            const auto no = [&](std::atomic<uint64_t> ExpertSlots::RingCounts::* why) {
                wait();
                if (c) (c->*why).fetch_add(paths.in_frame, std::memory_order_relaxed);
                return false;
            };
            if (!free_) return no(&ExpertSlots::RingCounts::land_order);
            if (!open()) return no(&ExpertSlots::RingCounts::land_back);
            uint32_t entry[kMaxHalf];
            for (size_t p = 0; p < n; ++p) entry[p] = pairs[2 * p + 1];
            bool issued = false;
            try {
                std::vector<Backend::Piece> rest;
                Backend::Piece any{};
                for (size_t p = 0; p < n; ++p) {
                    if (!(entry[p] & kInFrame)) continue;
                    const uint8_t* const frame = s_.tier->at(entry[p] & ~kInFrame);
                    for (size_t i = 0; i < s_.shape.stacks; ++i) {
                        if (!s_.shape.stride[i]) continue;
                        any = one(p, i, frame);
                        if (!(landed_[p] >> i & 1)) rest.push_back(any);
                    }
                }
                // The ticket needs a copy to follow; where early calls took them all, one goes again with the same bytes.
                if (rest.empty()) rest.push_back(any);
                for (size_t p = 0; p < n; ++p)
                    if (entry[p] & kInFrame) pairs[2 * p + 1] = kLanded;
                paths.landed = paths.in_frame, paths.in_frame = 0;
                count();
                std::atomic_thread_fence(std::memory_order_seq_cst);
                issued = b_.land(rest.data(), rest.size(), after_, xchg, ticket, seq_);
            } catch (const std::exception&) {
            }
            if (issued) return calls_ = 0, true;
            if (paths.landed) {
                paths.in_frame = paths.landed, paths.landed = 0;
                if (c) c->landed.fetch_sub(paths.in_frame, std::memory_order_relaxed), c->in_frame.fetch_add(paths.in_frame, std::memory_order_relaxed);
            }
            for (size_t p = 0; p < n; ++p) pairs[2 * p + 1] = entry[p];
            return no(&ExpertSlots::RingCounts::land_refused);
        }
        // Until every early call has ended, its bytes there or its failure the backend's: before a frame it reads or a slot it writes goes to anything else.
        // The backend bounds the wait; a copy still running past it only reads the frame, whose registration the backend keeps, and writes a slot of a failed device.
        void wait() noexcept {
            const std::lock_guard<std::mutex> lock(m_);
            if (calls_) b_.wait_landings();
            calls_ = 0;
        }

    private:
        bool open() const {
            return !back_ || !back_->backs || (back_->words && reinterpret_cast<const std::atomic<uint64_t>*>((const uint8_t*)back_->words->host_ptr() + back_->back_at)->load(std::memory_order_acquire) == seq_);
        }
        Backend::Piece one(size_t p, size_t i, const uint8_t* frame) const {
            const size_t stride = s_.shape.stride[i];
            return {frame + s_.shape.at[i], s_.slots->stack[i].dst, (pairs_[2 * p] >> 16) * stride, stride, s_.tier->registration(frame)};
        }
        Backend& b_;
        const Source& s_;
        const uint32_t* const pairs_;
        const Ticket after_;
        const uint64_t seq_;
        const size_t at_;
        const bool free_;
        Buffer& words_;
        const Held* back_ = nullptr;
        std::mutex m_;
        size_t calls_ = 0;                // the early calls, whose words are the first of `words`
        uint8_t landed_[kMaxHalf] = {};   // by pull, a bit a stack an early call took
    };
    // Layer `c`'s stacks and tier, of no step.
    static Source layer(const ExpertSlots& c) {
        Source s{};
        s.shape = c.shape(), s.slots = &c;
        for (size_t i = 0; i < s.shape.stacks; ++i) {
            const ExpertSlots::Stack& st = c.stack[i];
            s.at[i] = st.host, s.file[i] = st.file, s.file_at[i] = st.file_at;
        }
        s.tier = c.tier, s.tier_layer = c.tier_layer;
        return s;
    }
    // The source of the waves that keep a closing layer's most needed experts (ExpertLend::need), of no pass and counted by the tier alone, since they read nothing.
    static Source closing(const ExpertSlots& c, const ExpertLend& d) {
        Source s = layer(c);
        s.moves = true, s.serial = d.serial;
        return s;
    }
    // The source of a cached step over layer `c`, its rows' runs and `k` entries a row, with the layer's counts, in which a one-row step is counted; `held` and `pass` place it in a prompt pass.
    static Source source(const ExpertSlots& c, size_t rows, RowRuns runs, size_t k, HeldStep held = HeldStep::none, uint64_t pass = 0) {
        Source s = layer(c);
        s.counts = c.counts;
        // A held step that names no pass would lose its hold with nothing to show it.
        s.pass = pass, s.held = held != HeldStep::none, s.close = held == HeldStep::last;
        if (s.held && !pass) throw std::runtime_error("expert ring: a held step without its pass");
        s.one_row = rows == 1 && !s.held;
        // Neighbours of one kind and weight are one stretch; those past the last the mark takes join it as a prompt's, at their mean weight.
        bool cut = false;
        Stretches& t = s.stretches;
        const RowRun whole{rows, rows};
        const size_t n = runs.n ? runs.n : 1;
        uint64_t adds = 0, tail = 0;
        for (size_t i = 0, from = 0; i < n; ++i) {
            const RowRun& r = runs.n ? runs.runs[i] : whole;
            const size_t own = r.end - from;
            if (!own) continue;
            const uint32_t pick = r.reply ? ExpertTier::kPick : ExpertTier::prompt_pick(r.prompt ? r.prompt : own);
            s.reply = s.reply || r.reply, s.leaves = s.leaves || r.ends;
            adds += uint64_t(own) * pick;
            const bool joins = t.n && t.pick[t.n - 1] == pick && bool(t.reply >> (t.n - 1) & 1) == r.reply;
            if (!joins && t.n < kStretches) t.reply |= uint32_t(r.reply) << t.n, t.pick[t.n++] = pick, tail = 0;
            else if (!joins) cut = true;
            tail += uint64_t(own) * pick;
            t.end[t.n - 1] = uint32_t(r.end * k);
            from = r.end;
        }
        if (cut) {
            const size_t from = t.end[t.n - 2] / k;
            t.reply &= ~(1u << (t.n - 1)), t.pick[t.n - 1] = uint32_t(std::max<uint64_t>(1, tail / (rows - from)));
            if (s.counts) s.counts->reply_cut.fetch_add(1, std::memory_order_relaxed);
        }
        if (s.counts && s.one_row) s.nth = s.counts->one_steps.fetch_add(1, std::memory_order_relaxed) + 1;
        if (s.tier) s.tier->tick(adds), s.serial = s.tier->serial(s.tier_layer), s.full = s.tier->full(s.tier_layer);
        return s;
    }

    // Bytes [at, at + len) of expert e's entry in stack i, from the host's memory or the file.
    static void copy_expert(const Source& s, size_t i, size_t e, size_t at, uint8_t* to, size_t len) {
        const size_t first = e * s.shape.part[i].whole;
        s.shape.runs(i, at, len, [&](size_t from, size_t held, size_t n) {
            if (!s.file[i]) std::memcpy(to + (held - at), s.at[i] + first + from, n);
            else if (s.file[i]->read(s.file_at[i] + first + from, to + (held - at), n) != n) throw std::runtime_error("expert ring: a short read of an expert");
        });
    }

    // A wave's `n` pulls, pairs[2 p] = slot << 16 | expert, into ring entries base + p of each stack, through the host's tier where the source has one; the pulls the host served from memory (docs/src/backends-expert_ring.md).
    // Each pull's entry word, pairs[2 p + 1], is its ring entry, or its frame's number under kInFrame where the frame is registered by the wave's end: a piece is copied only while it is not, and `held` keeps the frame.
    static size_t copy_wave(const Source& s, uint32_t* pairs, size_t n, uint8_t* const ring[3], size_t base, core::JobThreads& pool, Held& held, Paths& paths, Landing* landing = nullptr) {
        ExpertTier::Use uses[kMaxHalf];
        if (n > kMaxHalf) throw std::runtime_error("expert ring: a wave of more pulls than its want list");
        const auto t0 = std::chrono::steady_clock::now();
        const auto pinned = [&](const ExpertTier::Use& u) { return s.place && u.frame && s.tier->pinned(u.frame) == ExpertTier::Pinned::yes; };
        if (s.tier) s.tier->take(s.tier_layer, pairs, n, uses, {s.pass, s.back != nullptr, s.held, s.close, s.serial});
        // The wave's copies back go first, on the slot stream beside this wave's reads (back-before-pull, docs/src/backends-expert_ring.md); a wave that cannot queue them all waits for what it queued and loses them.
        uint32_t bslot[kMaxHalf];
        uint8_t* bdst[kMaxHalf];
        const ExpertShape* bshape[kMaxHalf];
        size_t nb = 0;
        bool backs = false, stranded = false;
        for (size_t p = 0; p < n; ++p)
            if (uses[p].back) bslot[nb] = pairs[2 * p] >> 16, bshape[nb] = uses[p].back_shape, bdst[nb++] = uses[p].back;
        if (nb) {
            try {
                backs = s.back->queue_expert_slots(*s.slots, bslot, bdst, bshape, nb);
            } catch (const std::exception&) {
                // A wait that throws proves nothing of what was queued: the frames stay pinned and filling (Held::strand) and the wave fails.
                if (!settle(*s.back, s.tier)) {
                    stranded = true, nb = 0;
                    for (size_t p = 0; p < n; ++p) uses[p].back = nullptr;
                }
            }
            if (!backs)
                for (size_t p = 0; p < n; ++p) uses[p].lost |= uses[p].back != nullptr;
            held.backs = backs;
            // A word of their own behind the copies back, so what this wave reads from the disk may land once they have ended; without it the wave's pulls stay in place.
            if (backs && landing && held.words) {
                try {
                    s.back->ticket_expert_slots(*held.words, held.back_at, held.seq);
                } catch (const std::exception&) {
                }
            }
        }
        format::ReadQueue* const queue = s.tier ? &s.tier->reads() : nullptr;
        core::LinkClock disk, copy;
        uint64_t copied = 0;  // when the copies from memory ended, in ns from t0, or 0 for a wave with none
        try {
            if (stranded) throw std::runtime_error("expert ring: a wait for copies back failed");
            for (size_t p = 0; p < n; ++p) uses[p].held = !uses[p].joined && pinned(uses[p]);
            const ExpertShape& shape = s.shape;
            size_t pieces[ExpertShape::kMost]{}, per = 0;
            for (size_t i = 0; i < shape.stacks; ++i) per += pieces[i] = (shape.stride[i] + ExpertSlots::kPiece - 1) / ExpertSlots::kPiece;
            // The queue's reads of this wave, waited for before anything they write to or count on goes.
            struct Reads {
                format::ReadQueue* q;
                std::vector<format::ReadQueue::Id> ids;
                std::atomic<bool> failed{false};
                void wait() {
                    for (const format::ReadQueue::Id id : ids) q->wait(id);
                    ids.clear();
                }
                ~Reads() { wait(); }
            } reads{queue};
            // Room for every read first: a read submitted and then not recorded would outlive the wait.
            reads.ids.reserve(shape.stacks * n);
            // The reads from the file still to end: the last one's bytes go with finish, whose ticket needs a copy to follow.
            std::atomic<size_t> left{0};
            // An expert that comes from another slot needs no byte of the host's.
            const auto in_slot = [&](size_t p) { return (pairs[2 * p + 1] & ExpertTier::kInSlot) != 0; };
            const auto queued = [&](size_t p) { return queue && !in_slot(p) && (uses[p].fill || !uses[p].frame); };
            // A pull's stacks from the file: into its frame, and from there to its entry while the frame is not registered, where it fills one, else into its entry.
            const auto from_file = [&](size_t p) {
                for (size_t i = 0; i < shape.stacks; ++i) {
                    const size_t e = pairs[2 * p] & 0xffffu, stride = shape.stride[i];
                    if (!stride) continue;
                    uint8_t* const to = ring[i] + (base + p) * stride;
                    uint8_t* const frame = uses[p].frame ? uses[p].frame + shape.at[i] : nullptr;
                    const ExpertTier::Use* const u = &uses[p];
                    disk.enter();
                    try {
                        reads.ids.push_back(queue->submit(s.reply ? format::ReadQueue::Class::demand : format::ReadQueue::Class::prompt, *s.file[i], s.file_at[i] + shape.first(i, e), frame ? frame : to, stride, [&, p, i, to, frame, stride, u](bool ok) {
                            const bool more = left.fetch_sub(1) > 1;
                            if (!ok) reads.failed = true;
                            else if (frame && landing && more && pinned(*u)) landing->early(p, i, *u);
                            else if (frame && !u->held && !pinned(*u)) {
                                const core::LinkClock::Use on(&copy);
                                std::memcpy(to, frame, stride);
                            }
                            disk.leave();
                        }));
                    } catch (...) {
                        disk.leave();
                        throw;
                    }
                }
            };
            for (size_t p = 0; p < n; ++p)
                if (queued(p))
                    for (size_t i = 0; i < shape.stacks; ++i) left += shape.stride[i] != 0;
            const bool reading = left != 0;
            for (size_t p = 0; p < n; ++p)
                if (queued(p)) from_file(p);
            // The other pulls, in pieces over `pool`: from a frame not registered or the host's stacks, or without a tier read from the file.
            size_t rest[kMaxHalf], m = 0;
            const auto copy_rest = [&] {
                pool.run(m * per, [&](size_t job) {
                    const size_t p = rest[job / per];
                    size_t k = job % per;
                    size_t i = 0;
                    while (k >= pieces[i]) k -= pieces[i++];
                    const size_t e = pairs[2 * p] & 0xffffu, stride = shape.stride[i], at = k * ExpertSlots::kPiece, len = std::min(ExpertSlots::kPiece, stride - at);
                    uint8_t* const to = ring[i] + (base + p) * stride + at;
                    if (uses[p].frame && pinned(uses[p])) return;
                    const core::LinkClock::Use on(uses[p].frame || !s.file[i] ? &copy : &disk);
                    if (uses[p].frame) std::memcpy(to, uses[p].frame + shape.at[i] + at, len);
                    else copy_expert(s, i, e, at, to, len);
                });
                if (queue) copied = ns(std::chrono::steady_clock::now() - t0);
            };
            for (size_t p = 0; p < n; ++p)
                if (!queued(p) && !in_slot(p) && !uses[p].held && !uses[p].joined) rest[m++] = p;
            if (m) copy_rest();
            // The frames in memory land while the wave's reads run.
            for (size_t p = 0; p < n && reading && landing; ++p)
                for (size_t i = 0; i < shape.stacks && uses[p].held && !uses[p].fill && !uses[p].joined; ++i) landing->early(p, i, uses[p]);
            // A read ahead the wave joined: its frame once it has landed, or the pull's own read where it failed.
            m = 0;
            for (size_t p = 0; p < n; ++p) {
                if (!uses[p].joined) continue;
                const core::LinkClock::Use on(&disk);
                if (!s.tier->await(uses[p])) {
                    for (size_t i = 0; i < shape.stacks; ++i) left += shape.stride[i] != 0;
                    from_file(p);
                }
                else if (!(uses[p].held = pinned(uses[p]))) rest[m++] = p;
            }
            if (m) copy_rest();
            reads.wait();
            if (reads.failed) throw std::runtime_error("expert ring: a short read of an expert");
            for (size_t p = 0; p < n; ++p) uses[p].held = uses[p].held || pinned(uses[p]);
        } catch (...) {
            if (landing) landing->wait();
            held.backs = false;
            const bool landed = !backs || settle(*s.back, s.tier);
            if (s.tier) s.tier->done(uses, n, false);
            if (nb && landed) s.tier->release(bdst, nb);
            throw;
        }
        if (ExpertSlots::RingCounts* c = s.counts) {
            c->copy_ns.fetch_add(copy.busy_ns(), std::memory_order_relaxed);
            c->disk_ns.fetch_add(disk.busy_ns(), std::memory_order_relaxed);
            // A wave of both kinds ends with its reads, so its copies from memory, done at `copied`, waited for them from then on.
            if (copied && disk.uses()) {
                c->mixed.fetch_add(1, std::memory_order_relaxed);
                c->held_ns.fetch_add(ns(std::chrono::steady_clock::now() - t0) - copied, std::memory_order_relaxed);
            }
        }
        size_t host = 0;
        held.tier = s.tier;
        for (size_t p = 0; p < n; ++p) {
            if (pairs[2 * p + 1] & ExpertTier::kInSlot) continue;
            const ExpertTier::Use& u = s.tier ? uses[p] : ExpertTier::Use{};
            host += u.frame && !u.fill && !u.joined;
            pairs[2 * p + 1] = uint32_t(base + p);
            if (!u.frame) ++paths.no_frame;
            else if (!s.place) ++paths.no_place;
            else if (!u.held) ++(s.tier->pinned(u.frame) == ExpertTier::Pinned::no ? paths.unpinned : paths.late);
            else {
                ++paths.in_frame;
                pairs[2 * p + 1] = kInFrame | uint32_t(s.tier->index(u.frame));
                held.frames.push_back(u.frame);
            }
        }
        for (size_t p = 0; p < nb; ++p) held.frames.push_back(bdst[p]);
        held.backs = backs;
        if (s.tier) s.tier->done(uses, n, true);
        return host;
    }
    // A host wait for every copy back queued on `b`, where no ticket proves them done: a failure, a drain or a half released without its tag; counted on the tier.
    static bool settle(Backend& b, ExpertTier* tier) {
        bool ok = true;
        try {
            b.wait_expert_slots();
        } catch (const std::exception&) {
            ok = false;
        }
        if (tier) tier->settled(ok);
        return ok;
    }

    // A fault from a pull or a short round, thrown once the device is idle by the backend's next check of its results or by the next cached step.
    // It leaves slots claiming experts whose bytes never came, so every live state the ring served takes its load's words first, with every slot empty.
    static void raise(const std::unique_ptr<ExpertRing>& ring, Backend& b, const std::string& prefix) {
        if (!ring || !ring->faulted()) return;
        b.sync();
        ring->reset();
        ring->emptied_ = ring->emptying_ = true;
        std::vector<const Buffer*> emptied;
        for (const State& served : ring->states_) {
            const BufferPtr s = served.owner.lock();
            if (!s) continue;
            // A layer of the pool that has not run yet has its homes mapped by the load, and its slots lose their owners here too, so every map of the pool goes.
            if (std::find(emptied.begin(), emptied.end(), s.get()) == emptied.end()) {
                emptied.push_back(s.get());
                const std::vector<uint32_t> none(served.n_expert, 0);
                for (size_t t = 0; t < served.pool_layers; ++t) b.write(*s, (served.at - served.pool_from + t * ExpertSlots::layer_words(served.n_expert) + 1) * sizeof(uint32_t), none.data(), none.size() * sizeof(uint32_t));
            }
            // The layer's slots hold no expert from here, and its tier's record of them follows; its list stays as its tier has it, an open lend's included, and the pool's owners and ages go with every layer's.
            std::vector<uint32_t> words = served.fresh;
            if (!served.alive.expired()) {
                served.tier->empty_pool(served.layer);
                const std::vector<uint32_t> list = served.tier->list(served.layer);
                for (size_t i = 0; i < served.n_expert; ++i) words[served.list_at + i] = i < list.size() ? list[i] : 0;
            }
            b.write(*s, served.at * sizeof(uint32_t), words.data(), served.own * sizeof(uint32_t));
            b.write(*s, (served.at + served.owner_at) * sizeof(uint32_t), served.fresh.data() + served.owner_at, served.pool * sizeof(uint32_t));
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
        const ExpertShape shape = c.shape();
        bool fits = ring != nullptr;
        for (size_t i = 0; i < ExpertShape::kMost && fits; ++i) fits = shape.stride[i] <= ring->entry_[i];
        if (!fits) {
            size_t entry[3];
            std::vector<State> states;
            const bool emptied = ring && ring->emptied_;
            for (size_t i = 0; i < ExpertShape::kMost; ++i) entry[i] = std::max(ring ? ring->entry_[i] : 0, shape.stride[i]);
            if (ring) {
                b.sync();
                ring->drain();
                states = std::move(ring->states_);
            }
            ring.reset();
            ring = std::make_unique<ExpertRing>(b, kHalf, entry);
            ring->states_ = std::move(states);
            ring->emptied_ = emptied;
        }
        auto& st = ring->states_;
        st.erase(std::remove_if(st.begin(), st.end(), [](const State& s) { return s.owner.expired(); }), st.end());
        // A pool's layers share one state buffer, zeroed whole on a fault, so each layer is a state of its own for its tier's record.
        if (std::find_if(st.begin(), st.end(), [&](const State& s) { return s.owner.lock().get() == c.state.buffer && s.at == c.state.offset; }) == st.end()) {
            if (c.tier) c.tier->bind(c.tier_layer, &b);
            st.push_back({c.state_owner, c.state.offset, c.picks_at(), c.owner_at(), 2 * c.slots, c.fresh(), c.tier, c.tier ? c.tier->alive() : std::weak_ptr<const void>(), c.tier_layer, c.n_expert, c.list_at(), c.pool_from(), c.pool_layers()});
        }
        return *ring;
    }

    size_t half() const { return half_; }
    // The exchange and each stack's entries, which a pull binds, and an entry's bytes.
    const Buffer& exchange_buffer() const { return *xchg_; }
    const Buffer& entries(int i) const { return *mem_[i]; }
    // The next wave's seq, from 1, and the word its half starts at.
    uint64_t next() { return ++seq_; }
    size_t half_at(uint64_t seq) const { return kAlign + (seq & 1) * half_words(half_); }

    // A step's rounds and a round's waves, fixed by the host, which cover every picked expert (docs/src/backends-expert_ring.md).
    // Where every slot holds an expert, a step of several rounds runs the picks they hold first, with no wave, and its other rounds cover the experts outside them.
    struct Plan {
        size_t rounds, waves;   // the rounds with waves before them, and each one's waves
        bool held = false;      // a round without waves comes first
        size_t all() const { return rounds * waves; }  // the step's waves, which a backend counts down so its last can close a held layer
    };
    static Plan plan(size_t entries, size_t n_expert, size_t slots, size_t half, bool full, bool leaves) {
        const auto over = [](size_t n, size_t by) { return (n + by - 1) / by; };
        const size_t needed = std::min(entries, n_expert), rounds = over(needed, slots);
        const auto of = [&](size_t pulls, bool held) -> Plan {
            const size_t r = over(pulls, slots);
            if (leaves && rounds > 1) return {r + 1, over(over(pulls, r + 1), half), held};
            return {r, over(std::min(slots, pulls), half), held};
        };
        if (full && rounds > 1) {
            const size_t outside = std::min(entries, n_expert - slots);
            if (over(outside, slots) < rounds) return of(outside, true);
        }
        return of(needed, false);
    }
    // A step's plan, taken once as it is recorded: a tier's record says whether the slots are full now, and without one they are from the load until a fault.
    // The record runs behind the device, whose recorded waves only replace experts, so slots it has full are full when the step runs.
    Plan plan(size_t entries, const ExpertSlots& c, const Source& s) const { return plan(entries, c.n_expert, c.usable(), half_, c.tier ? s.full : c.full && !emptied_, s.leaves); }
    // `n` waves and their pulls, the first wave recorded as `cur`: wave g + 1 goes before pull g.
    template <class Wave, class Pull>
    static void pulls(size_t n, uint64_t cur, Wave&& wave, Pull&& pull) {
        for (size_t w = 0; w < n; ++w) {
            const uint64_t next = w + 1 < n ? wave(true) : 0;
            pull(cur);
            cur = next;
        }
    }
    // The waves of a close (ExpertLend::need): each moves up to half() experts, from distinct lent slots to distinct ones of the layer's own, and no slot is a source or target twice.
    template <class Wave, class Pull>
    void close(const ExpertSlots& c, const ExpertLend& d, Wave&& wave, Pull&& pull) const {
        const size_t n = (std::min(d.slots.size(), d.own(c).size()) + half_ - 1) / half_;
        if (n) pulls(n, wave(true), wave, pull);
    }
    // A cached step's order, the one every backend records: wave g + 1 before pull g, and round r + 1's first wave after round r's ids and before its products, so the reader's copies overlap device work.
    // wave(land) records a wave and hands it to request, returning its seq, land false where products recorded after it still read its slots; pull(seq) waits and copies; round(r, last) runs the ids; products() the round's experts.
    template <class Wave, class Pull, class Round, class Products>
    static void run(const Plan& p, Wave&& wave, Pull&& pull, Round&& round, Products&& products) {
        if (p.held) round(size_t(0), false);
        uint64_t cur = wave(!p.held);
        if (p.held) products();
        for (size_t r = 0; r < p.rounds; ++r) {
            pulls(p.waves, cur, wave, pull);
            round(r, r + 1 == p.rounds);
            if (r + 1 < p.rounds) cur = wave(false);
            products();
        }
    }

    // A cached step's own refusals, before its ring: another expert count, over 65535 slots or experts, a view past its experts or the pool (a lent list lies anywhere in it), or scaled stacks.
    static void check_step(const MoeStep& m, const std::string& prefix) {
        const ExpertSlots& c = *m.slots;
        const size_t n_expert = m.router.rows;
        if (n_expert != c.n_expert || c.slots > 0xffff || n_expert > 0xffff || c.usable() > n_expert || c.usable() > c.slots || c.tag > 0xffff || m.gate.weight.scales.buffer ||
            m.up.weight.scales.buffer || m.down.scales.buffer)
            throw std::runtime_error(prefix + "an expert cache step of another expert count, over 65535 slots or experts, a view past its experts or pool, or of scaled stacks");
    }
    // Each stack of `c` checked against this ring (alignment, allocation, width) and then handed to stack(i, s, its stride); the kChunk pieces of the widest stack a pull copies.
    // The file queue reads an entry as one run, so a part of several runs has to come from the host's memory.
    template <class Stack>
    size_t stacks(const ExpertSlots& c, const std::string& prefix, Stack&& stack) const {
        size_t chunks = 0;
        const ExpertShape shape = c.shape();
        for (size_t i = 0; i < shape.stacks; ++i) {
            const ExpertSlots::Stack& s = c.stack[i];
            const size_t stride = shape.stride[i];
            if (stride % ExpertShape::kAlign || !s.host || (s.file && !shape.one_run(i)) || s.dst->size() < c.slots * stride || stride > entry_[i])
                throw std::runtime_error(prefix + "an expert cache stack off its alignment, outside its allocation or wider than the ring");
            stack(i, s, stride);
            chunks = std::max<size_t>(chunks, (stride + kChunk - 1) / kChunk);
        }
        return chunks;
    }
    // A cached step once routed and marked: run's rounds, each round's products reading the slots `round_ids` holds and keeping the down products as parts, then one combine in j order and the shared expert.
    // B is the backend, whose routed_parts and combine_parts keep and join the parts.
    template <class B, class Wave, class Pull, class Round>
    void finish(B& b, const Plan& p, const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs, Dtype dtype, CSlice round_ids, Wave&& wave, Pull&& pull, Round&& round) const {
        const ExpertSlots& c = *m.slots;
        const size_t k = m.k, ff = m.gate.rows, entries = size_mul(rows, k);
        const RowRuns entry_runs = scale_runs(runs, k, *m.scratch);
        // A round's products: entries outside it read no expert, so their parts keep the rounds before, which nothing else writes until the combine.
        const auto products = [&] {
            const Backend::Routing routing{round_ids, m.weights, k, c.slots, m.ids, m.router.rows, c.usable()};
            b.matmul_experts({m.gate, m.up}, h, nin, rows, routing, runs, dtype);
            b.silu_mul(m.act, m.gate.out, m.up.out, entries * ff, m.glu, entry_runs);
            b.routed_parts(m.down, m.act, ff, nin, rows, routing, runs, dtype);
        };
        run(p, wave, pull, round, products);
        b.combine_parts(y, nin, rows, Backend::Routing{m.ids, m.weights, k, m.router.rows});
        b.moe_shared(m, h, y, nin, rows, runs, dtype);
    }

    // After the recording thread has submitted wave `seq` under ticket t: the reader waits for t, then fills the wave's pulls and writes its ticket.
    // With `land` no product recorded after the wave reads the slots it gives (run), so its frames may be copied into them as soon as it retired.
    void request(Ticket t, uint64_t seq, const Source& s, bool last = true, bool land = false) {
        reads_landed_[seq & 1] = may_land(b_, s, land);
        {
            std::lock_guard<std::mutex> lock(m_);
            // Counted before the reader can take the wave, which needs this lock; a push that throws takes the count back.
            if (s.pass && s.tier) s.tier->wave_queued(s.pass);
            if (s.moves && s.tier) s.tier->move_queued(s.tier_layer);
            try {
                queue_.push_back({t, seq, s, last, land});
            } catch (...) {
                if (s.moves && s.tier) s.tier->move_filled(s.tier_layer);
                if (s.pass && s.tier) s.tier->wave_filled(s.pass, s.tier_layer);
                throw;
            }
        }
        cv_.notify_one();
    }
    // Whether wave `seq`, one of the last two requested, may have landed bytes for its pull to read; asked by the recording thread.
    bool reads_landed(uint64_t seq) const { return reads_landed_[seq & 1]; }
    // Whether a wave failed, a pull found its ticket unfilled or a last round left a picked expert outside a slot, read from the host's copy of the header, or a write of raise() failed before every slot was empty.
    bool faulted() const { return emptying_ || load(exchange_ + kFault) || load(exchange_ + kUnplaced); }
    // Once the device has retired every requested wave: the reader idle, so it touches no layer's counts or host stacks after their model goes.
    // The frames the last pulls read in place go too, so no tier is named after its model goes; the destructor leaves them, as the tier may be gone by then.
    void drain() {
        std::unique_lock<std::mutex> lock(m_);
        idle_.wait(lock, [this] { return queue_.empty() && !busy_; });
        for (Held& h : held_) {
            if (!h.backs || settle(b_, h.tier)) h.release();
            else h.strand();
        }
    }
    // Once the device is idle and the queue drained: tickets and header back to zero and seq from 1 again, so the caller can zero its slot states and start over.
    void reset() {
        drain();
        // The backend may still look at the words of landings that came, which would read as not there once zeroed.
        b_.wait_landings();
        std::memset(exchange_, 0, words(half_) * sizeof(uint32_t));
        std::memset(const_cast<void*>(early_->host_ptr()), 0, early_->size());
        std::atomic_thread_fence(std::memory_order_seq_cst);
        seq_ = 0;
        step_ = {};
    }

private:
    struct Request {
        Ticket t;
        uint64_t seq;
        Source s;
        bool last;  // the step's last wave
        bool land;  // its slots are free once it retired
    };
    // What the device ran between two waves of a step, in run's order, so that the reader's wait for the second is counted as copying, as empty, or, with products between, as neither (docs/src/backends-expert_ring.md, Card time).
    struct StepWaits {
        size_t left[2] = {};     // by ring half, the experts of its last wave whose pull no wave has come behind yet
        bool inside = false;     // the next wave follows another of its step
        bool products = false;   // products were recorded behind the last wave (Request::land)
        void wave(const Request& r, size_t n, uint64_t waited) {
            size_t ran = 0;
            if (inside) {
                // A wave runs behind the pull of its half's last wave, and a round's first one, after which products follow, behind both last pulls of the round before.
                ran = std::exchange(left[r.seq & 1], 0);
                if (!r.land) ran += std::exchange(left[~r.seq & 1], 0);
            }
            size_t beside = products ? ran : 0;
            left[r.seq & 1] = n;
            if (r.last) beside += left[0] + left[1];
            if (ExpertSlots::RingCounts* const c = r.s.counts) {
                if (inside && !products) (ran ? c->pull_wait_ns : c->empty_wait_ns).fetch_add(waited, std::memory_order_relaxed);
                c->rest_pulled.fetch_add(beside, std::memory_order_relaxed);
            }
            if (r.last) left[0] = left[1] = 0;
            inside = !r.last, products = !r.land;
        }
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
            const std::chrono::steady_clock::time_point filled = fill(r);
            if (r.s.moves && r.s.tier) r.s.tier->move_filled(r.s.tier_layer);
            if (r.s.close && r.last && r.s.tier) r.s.tier->close(r.s.pass, r.s.tier_layer);
            if (r.s.pass && r.s.tier) r.s.tier->wave_filled(r.s.pass, r.s.tier_layer);
            if (r.s.counts) r.s.counts->after_ns.fetch_add(ns(std::chrono::steady_clock::now() - filled), std::memory_order_relaxed);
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
    // A failed submission retires without its work (backend.hpp, Backend::wait), so a half with neither its wave's tag nor its ticket gets a failed ticket, or the pull that waits for it would never return.
    // A wave that took nothing writes its own ticket, and the device may then fill the half with the wave two after it, so pulls read before that ticket shows are dropped.
    std::chrono::steady_clock::time_point fill(const Request& r) {
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t* w = exchange_ + half_at(r.seq);
        if (r.s.by_tag) await_tag(w, r);
        else b_.wait(r.t);
        const auto t1 = std::chrono::steady_clock::now();
        // The wave runs after the pull of this half's last wave on the stream (run), so the frames that pull read in place are free, and that pull waited for the half's copies back (back-before-pull).
        // A ticket that retired with neither tag nor ticket proves no copy back ran.
        Held& h = held_[r.seq & 1];
        if (!h.backs || load(w + kTag) == (uint32_t)r.seq || self_ticketed(w, r.seq) || settle(b_, h.tier)) h.release();
        else h.strand();
        const auto ticket = [&](uint64_t v) { reinterpret_cast<std::atomic<uint64_t>*>(w + kTicket)->store(v, std::memory_order_release); };
        // A failed wave still gets a ticket, or the pull that waits for it would never return; the fault goes first, since a pull of nothing sets none.
        const auto fail = [&] {
            reinterpret_cast<std::atomic<uint32_t>*>(exchange_ + kFault)->store(1, std::memory_order_release);
            ticket(r.seq | Backend::kLandFailed);
        };
        const bool tagged = load(w + kTag) == (uint32_t)r.seq;
        size_t n = tagged ? load(w + kPulls) : 0;
        if (self_ticketed(w, r.seq)) n = 0;
        else if (!tagged) return fail(), t1;
        const size_t base = (r.seq & 1) * half_;
        if (ExpertSlots::RingCounts* c = r.s.counts) {
            c->waves.fetch_add(1, std::memory_order_relaxed);
            c->wait_ns.fetch_add(ns(t1 - t0), std::memory_order_relaxed);
        }
        step_.wave(r, n, ns(t1 - t0));
        // From here the time returned is when the wave's reads ended, or its wait where it has none.
        if (!n) return t1;
        // After a fault a slot may lack its expert's bytes, so no wave moves the tier's record or copies a slot back until the cache starts over (raise).
        bool failed = n > half_ || faulted(), landed = false;
        size_t host = 0;
        Paths paths;
        bool counted = false;
        auto filled = t1;
        const auto count = [&] {
            counted = true, filled = std::chrono::steady_clock::now();
            ExpertSlots::RingCounts* const c = r.s.counts;
            if (!c) return;
            const uint64_t t = ns(filled - t1);
            c->read_ns.fetch_add(t, std::memory_order_relaxed);
            if (!failed) {
                c->pulled.fetch_add(n, std::memory_order_relaxed);
                c->kept.fetch_add(host, std::memory_order_relaxed);
                c->bytes.fetch_add(n * r.s.shape.bytes, std::memory_order_relaxed);
                c->in_frame.fetch_add(paths.in_frame, std::memory_order_relaxed);
                c->no_frame.fetch_add(paths.no_frame, std::memory_order_relaxed);
                c->late.fetch_add(paths.late, std::memory_order_relaxed);
                c->unpinned.fetch_add(paths.unpinned, std::memory_order_relaxed);
                c->no_place.fetch_add(paths.no_place, std::memory_order_relaxed);
                c->landed.fetch_add(paths.landed, std::memory_order_relaxed);
            }
            if (r.s.one_row) {
                c->one_pulled.fetch_add(n, std::memory_order_relaxed);
                if (!failed) c->one_kept.fetch_add(host, std::memory_order_relaxed), c->add_ends(r.s.nth, n, host);
                c->one_read_ns.fetch_add(t, std::memory_order_relaxed);
            }
        };
        if (!failed) {
            try {
                h.words = xchg_.get(), h.back_at = (kBack + 2 * (r.seq & 1)) * sizeof(uint32_t), h.seq = r.seq;
                Landing landing(b_, r.s, w + kPairs, r.t, r.seq, r.land, *early_, (r.seq & 1) * Landing::kWords * sizeof(uint64_t));
                landing.behind(h);
                host = copy_wave(r.s, w + kPairs, n, ring_, base, pool_, h, paths, &landing);
                landed = landing.finish(w + kPairs, n, *xchg_, (half_at(r.seq) + kTicket) * sizeof(uint32_t), paths, count);
            } catch (const std::exception&) {
                failed = true;
            }
        }
        if (!counted) count();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        // A wave with copies back has its ticket written by the slot stream behind them, so the pull that overwrites their slots waits on the device, not the host.
        // A landed wave's comes behind its bytes alone, its copies back having ended before.
        bool streamed = landed;
        if (h.backs && !landed && !failed) {
            try {
                streamed = r.s.back->ticket_expert_slots(*xchg_, (half_at(r.seq) + kTicket) * sizeof(uint32_t), r.seq);
            } catch (const std::exception&) {
            }
        }
        // Without a proof the copies landed, the pull must not overwrite their slots: the wave fails, so the device faults and the cache starts empty (raise).
        if (h.backs && !streamed && !settle(b_, h.tier)) failed = true, h.strand();
        if (failed) fail();
        else if (!streamed) ticket(r.seq);
        if (r.s.tier) r.s.tier->refresh();
        return filled;
    }

    Backend& b_;
    const size_t half_;
    BufferPtr xchg_, early_, mem_[3];  // early_: the words of a half's early landings, two halves of Landing::kWords
    size_t entry_[3];
    uint32_t* exchange_;
    uint8_t* ring_[3];
    StepWaits step_;             // the step the reader is in, touched as held_ is
    Held held_[2];  // by ring half, touched by the reader while busy and by drain while it is idle
    // A layer's state the ring served with its words, zeroed on a fault while it lives, and its tier's layer, whose record of the slots is emptied with it.
    // Its buffer at its offset serves one layer of one tier for life, so those alone find it; the tier is reached only while `alive` has not expired, as another holder may keep the buffer after the tier goes.
    struct State {
        std::weak_ptr<Buffer> owner;
        size_t at, own, owner_at, pool;  // in words: the layer's state's offset, its own words, its pool's owner words from there, and the pool's owner and age words
        std::vector<uint32_t> fresh;  // its words from there to the pool's end as the load gives them (ExpertSlots::fresh), of which the layer's own and the pool's are written
        ExpertTier* tier;  // where given, the host's tier whose record of the layer's slots empties with them
        std::weak_ptr<const void> alive;
        uint32_t layer;
        size_t n_expert;  // the layer's experts
        size_t list_at;   // the word of its list in its words (ExpertSlots::list_at)
        size_t pool_from, pool_layers;  // the words from its pool's first state to its own, and the pool's layers
    };
    std::vector<State> states_;
    uint64_t seq_ = 0;
    bool reads_landed_[2] = {};  // by ring half (reads_landed)
    bool emptying_ = false;  // a fault's writes have not all ended, set with the reader idle: a pool may be half empty
    bool emptied_ = false;  // a fault has emptied the slots of the layers served, so without a tier none counts as full again
    core::JobThreads pool_;
    std::mutex m_;
    std::condition_variable cv_, idle_;
    std::deque<Request> queue_;
    bool stop_ = false, busy_ = false;
    std::thread reader_;
};

}  // namespace backend
