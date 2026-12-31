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
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "backends/backend.hpp"
#include "backends/expert_stage.hpp"
#include "backends/expert_tier.hpp"
#include "core/job_threads.hpp"
#include "core/nap.hpp"
#include "core/notes.hpp"
#include "format/file_reader.hpp"

namespace backend {

// A device's ring: an exchange of host-coherent words and 2 * half ring entries a stack, allocated here as Memory::host_coherent, and the reader that fills them (docs/src/backends-expert_ring.md, the exchange).
// A wave writes a pull's pair with its need as the second word, 1 where a reply's row picked the expert, and the reader writes the ring entry there once ExpertTier::take has read it.
class ExpertRing {
public:
    static constexpr size_t kFault = 0, kUnplaced = 1, kFaultWords = 2;   // the header's first words, each set while a fault of its kind stands
    static constexpr size_t kTicket = 0, kPulls = 2, kTag = 3, kPairs = 4;
    static constexpr size_t kBack = 4;               // a half's 64-bit word in the header, its wave's seq once its copies back have ended (Held)
    static constexpr size_t kHalf = 8;               // experts a wave, half the ring's entries
    static constexpr size_t kMaxHalf = 64;           // llmx_expert_wave's want list
    static constexpr size_t kThreads = 4;
    static constexpr uint64_t kSeqLimit = uint64_t(1) << 31;
    static constexpr size_t kAlign = 16;  // words a header or half is rounded up to
    static constexpr size_t kChunk = 65536;  // bytes of a stack's entry one pull workgroup copies
    // What a cached step's rows add to the counts of the experts they pick, as llmx_expert_mark and llmx_expert_look read it: a word holds what a row adds, kReplyBit where it continues a reply, and its request's row of picks from bit kTurnAt.
    struct Adds {
        static constexpr uint32_t kReplyBit = 1u << 15, kTurnAt = 16;
        static_assert(ExpertTier::kPick < kReplyBit && kExpertTurns < 64);
        uint32_t word = 0;            // every row's, where `rows` is empty
        std::vector<uint32_t> rows;   // a word a row, where they differ
        uint64_t turns = 0;           // bit r: a row of request r is among them
        uint64_t all = 0;             // what the rows add together
        bool reply = false, ends = false;  // whether a row continues a reply, and whether one is its prompt's last
        std::vector<uint32_t> asks;   // the request of each prompt that ends here and asks its layer's net (ExpertNet)
        size_t bytes() const { return rows.size() * sizeof(uint32_t); }
        // What gives a kernel entry j's row of `k` entries without a division, the high word of 2 j times it: exact while j k is below 2^31.
        static constexpr uint32_t by_row(size_t k) { return uint32_t((uint64_t(1) << 31) / k + 1); }
    };
    static Adds adds_of(size_t rows, RowRuns runs) {
        Adds a;
        const RowRun whole{rows, rows};
        const size_t n = runs.n ? runs.n : 1;
        size_t from = 0;
        const auto add = [&](size_t end, uint32_t pick, uint32_t word) {
            if (end == from) return;
            if (!from) a.word = word;
            if (word != a.word && a.rows.empty()) a.rows.assign(from, a.word), a.rows.reserve(rows);
            if (word != a.word || !a.rows.empty()) a.rows.resize(end, word);
            a.all += uint64_t(end - from) * pick;
            from = end;
        };
        for (size_t i = 0; i < n; ++i) {
            const RowRun& r = runs.n ? runs.runs[i] : whole;
            const size_t own = r.end - from;
            if (!own) continue;
            if (r.turn > kExpertTurns) throw std::logic_error("expert ring: rows of a request past those counted");
            const uint32_t pick = r.reply ? ExpertTier::kPick : ExpertTier::prompt_pick(r.prompt ? r.prompt : own), marks = (r.reply ? Adds::kReplyBit : 0) | r.turn << Adds::kTurnAt;
            // A prompt's last rows weigh as its reply's will, since the reply picks first what they picked (docs/src/backends-expert_ring.md).
            if (r.ends && !r.reply) add(r.end - std::min(own, ExpertTier::kLastRows), pick, pick | marks), add(r.end, ExpertTier::kPick, ExpertTier::kPick | marks);
            else add(r.end, pick, pick | marks);
            a.turns |= uint64_t(1) << r.turn;
            a.reply = a.reply || r.reply, a.ends = a.ends || r.ends;
            if (ExpertNet::asks(r)) a.asks.push_back(r.turn);
        }
        return a;
    }
    // The tier of layer `c` hears what a recorded step will add, which moves its clock, and what of it is each request's, before the device has counted it.
    static void tell(const ExpertSlots& c, const Adds& a, size_t rows) {
        if (!c.tier) return;
        c.tier->tick(a.all);
        ExpertTier::Rows of[1 + kExpertTurns];
        const auto count = [&](uint32_t w, size_t n) {
            ExpertTier::Rows& r = of[w >> Adds::kTurnAt];
            r.adds += n * (w & (Adds::kReplyBit - 1)), r.replies += w & Adds::kReplyBit ? n : 0;
        };
        if (a.rows.empty()) count(a.word, rows);
        for (const uint32_t w : a.rows) count(w, 1);
        for (const uint32_t turn : a.asks)
            if (c.net) of[turn].asks = true, of[turn].answer = double(c.net->weight);
        c.tier->tell(c.tier_layer, a.turns, of);
    }
    static constexpr uint32_t kInFrame = 0x80000000u;  // a pull's entry word naming a frame of the host's tier, which the device reads in place (kernels/f32_expert_ring.h, kExpertInFrame)
    static constexpr uint32_t kLanded = 0xffffffffu;   // a pull whose bytes Backend::land copies into its slot before the ticket, which the device's pull skips (kernels/f32_expert_ring.h, kExpertLanded)
    static constexpr uint32_t kInStage = 0x20000000u;  // a pull whose expert's first bytes, as many 16-byte units as the half's staged word says, are in the half's staging buffer: beside kInFrame the frame gives the rest, alone Backend::land copies it (kernels/f32_expert_ring.h, kExpertInStage)
    static constexpr size_t kStageWord = 8;               // the header's 64-bit word that ExpertStage's copies store
    // Within a half, after its pairs, the units of its staged pull.
    static size_t staged(size_t half) { return kPairs + 2 * half; }
    static size_t half_words(size_t half) { return (staged(half) + 1 + kAlign - 1) / kAlign * kAlign; }
    static size_t words(size_t half) { return kAlign + 2 * half_words(half); }

    ExpertRing(Backend& b, size_t half, const size_t entry[3]) : b_(b), half_(half), pool_(kThreads - 1) {
        if (!half || half > kMaxHalf) throw std::runtime_error("expert ring: a wave of " + std::to_string(half) + " experts, outside 1 to 64");
        xchg_ = b.alloc(words(half) * sizeof(uint32_t), Memory::host_coherent);
        exchange_ = (uint32_t*)const_cast<void*>(xchg_->host_ptr());
        if (b.lands()) told_ = b.alloc(words(half) * sizeof(uint32_t), Memory::device);
        early_ = b.alloc(2 * Landing::kWords * sizeof(uint64_t), Memory::host_coherent);
        // A wave holds at most its pulls' frames and as many copied back, so Copy's pushes after its copies are queued never allocate.
        for (Held& h : held_) h.frames.reserve(2 * kMaxHalf);
        for (int i = 0; i < 3; ++i) {
            entry_[i] = entry[i];
            ring_[i] = nullptr;
            if (!entry[i]) continue;
            mem_[i] = b.alloc(size_mul(2 * half, entry[i]), Memory::host_coherent);
            ring_[i] = (uint8_t*)const_cast<void*>(mem_[i]->host_ptr());
        }
        reader_ = std::thread([this] { read(); });
        b.ring_faults.watch(exchange_, kFaultWords);
    }
    ~ExpertRing() {
        b_.ring_faults.watch(nullptr, 0);
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
        }
        cv_.notify_all();
        reader_.join();
        if (stage_) stage_->settle();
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
        Backend* back;            // the backend whose copy engine copies a slot back into a registered frame for the tier (Backend::queue_expert_slots), or null
        const ExpertSlots* slots; // the layer's cache, whose slots a copy back reads and a landing writes
        Ticket after;             // the wave's submission, which the reader waited for and a copy back names, since only its end proves the slots' bytes are in memory
        bool one_row, reply;      // a one-row step, counted as decode's; a step a run of which continues a reply, read first (RowRun::reply)
        bool few_rows;            // a step a guess may be made for (ExpertStage::kRows), no held pass's
        uint64_t pass;            // the step's pass under a tier, by its number, which the tier follows from layer to layer (ExpertTier::come, take), 0 without one
        bool held;                // the pass is held: its pulls keep frames in the tier until it closes the layer
        bool close;               // the step is the layer's last of its held pass, so the tier reads no more ahead for the layer and the reader closes the pass's hold on the layer after the step's last wave
        bool place;               // the device's pull reads a frame in place, pinned through the tier's registrar (ExpertTier::registrar)
        bool leaves;              // a prompt's last step at the layer, whose slots start the reply: its waves leave the most picked experts in them (plan), which later waves take last (llmx_expert_round)
        ExpertShare share;        // which of a tensor group's members this is and the step's name for all of them; its wave number counts up as waves are requested
        bool by_tag;              // the reader takes a wave by its half's tag, where the ticket may retire only behind the pull that waits for the reader (Api::batched_events)
        uint64_t serial = ~uint64_t(0);  // the tier's pool serial when the step was recorded, past which a moved slot is not its waves' to name (ExpertTier::take)
        uint64_t nth = 0;         // a one-row step's number among the layer's, from 1 (RingCounts::add_ends)
        bool moves = false;       // a close's wave, whose pulls copy experts between the pool's slots (closing)
        bool full = false;        // every slot of the layer held an expert when the step was recorded, by its tier's record (plan)
    };
    // The frames a wave left for its half's pull to read in place, held in their tier until the half's next wave has run.
    // A wave's copies back fill frames among them on the device's copy engine, which writes the pull's ticket behind them (backs): their release waits for a proof the copies ran (settle).
    struct Held {
        ExpertTier* tier = nullptr;
        std::vector<uint8_t*> frames;
        bool backs = false;
        const Buffer* words = nullptr;  // the ring's exchange, whose word of the half at byte `back_at` the copy ring to the host sets to `seq` behind the copies back, for Landing
        size_t back_at = 0;
        uint64_t seq = 0;
        // Whether the half's copies back have ended, asked and never waited for: there are none, or their word has come.
        bool backs_ended() const {
            return !backs || (words && reinterpret_cast<const std::atomic<uint64_t>*>((const uint8_t*)words->host_ptr() + back_at)->load(std::memory_order_acquire) == seq);
        }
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
    // One wave's landings (Backend::land), beside the device's work and its own reads (early) or behind the last (finish), or as copies nobody waits for yet (Backend::copy_behind).
    // The engine runs the calls in order, so the ticket, the last call's word, comes behind every byte (docs/src/backends-expert_ring.md).
    class Landing {
    public:
        // `free` is lands_for's answer for the wave; `words` holds a word an early call, kWords from byte `at`; the wave's own ticket, `after`, has retired; `ahead` is a wave begun while the one before it reads.
        Landing(Backend& b, const Source& s, const uint32_t* pairs, Ticket after, uint64_t seq, bool free, Buffer& words, size_t at, bool ahead = false) : b_(b), s_(s), pairs_(pairs), after_(after), seq_(seq), at_(at), free_(free), words_(words), ahead_(ahead) {}
        ~Landing() { wait(); }
        static constexpr size_t kWords = kMaxHalf * ExpertShape::kMost;
        // A wave with copies back, whose slots a landing must find read; set before the wave's first read.
        void behind(const Held& h) { back_ = &h; }
        // Whether the slots are the wave's to write, its copies back having ended.
        bool open() const {
            return !back_ || back_->backs_ended();
        }
        // Whether any stack of the wave may land.
        bool takes() const { return free_; }
        // Pull p's stack i, whole in the registered frame of `u`, copied now, or queued while the wave is ahead, where the slot is free; any thread's, false leaves it to finish.
        bool early(size_t p, size_t i, const ExpertTier::Use& u) noexcept {
            if (!free_ || !s_.shape.stride[i]) return false;
            const std::lock_guard<std::mutex> lock(m_);
            if (landed_[p] >> i & 1) return true;
            if (!open() || calls_ == kWords) return false;
            try {
                const Backend::Piece piece = one(p, i, u.frame, issued_[p][i]);
                if (ahead_) return behind_[p][i] || (behind_[p][i] = b_.copy_behind(&piece, 1, after_, false));
                if (!b_.land(&piece, 1, after_, words_, at_ + calls_ * sizeof(uint64_t), seq_)) return false;
            } catch (const std::exception&) {
                return false;
            }
            ++calls_, landed_[p] |= uint8_t(1u << i);
            if (s_.counts) s_.counts->land_early.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        // Pull `p` of the wave has the first `there` bytes of its expert in the stage and `sent` of them once every call before this wave's has ended (`word`: the half's staged word).
        void staged(size_t p, size_t there, size_t sent, uint32_t* word) { stage_p_ = p, there_ = there, sent_ = sent, stage_word_ = word; }
        // The bytes of the staged expert the pull takes from the stage, after finish.
        size_t from_stage() const { return *stage_word_ * size_t(16); }
        // The card waits for the wave from here on: what its queued copies have not issued goes with the other landings, and what they did ends before a later call's word.
        void front() {
            const std::lock_guard<std::mutex> lock(m_);
            if (!ahead_) return;
            ahead_ = false;
            cut();
            uint64_t queued = 0, issued = 0;
            for (size_t p = 0; p < kMaxHalf; ++p)
                for (size_t i = 0; i < ExpertShape::kMost; ++i) {
                    if (!behind_[p][i]) continue;
                    issued_[p][i] = b_.copy_at(behind_[p][i]).sent;
                    if (issued_[p][i] == s_.shape.stride[i]) landed_[p] |= uint8_t(1u << i);
                    queued += s_.shape.stride[i], issued += issued_[p][i];
                }
            if (s_.counts && queued) s_.counts->land_queued.fetch_add(queued, std::memory_order_relaxed), s_.counts->land_ahead.fetch_add(issued, std::memory_order_relaxed);
        }
        // Once no read of the wave runs: what no early call took of its `n` pulls read from frames (kInFrame), then the ticket at byte `ticket` of `xchg`; false leaves them all to the device's pull in place, counted by its reason.
        // `told`, the half's words for the device's copy of them, goes last, so the ticket always follows a copy; `count` adds the wave's counts from `paths` before the ticket can let the step's results out, and a refusal takes the landed ones back.
        template <class Count>
        bool finish(uint32_t* pairs, size_t n, Buffer& xchg, size_t ticket, const Backend::Piece& told, Paths& paths, Count&& count) {
            if (stage_word_) *stage_word_ = uint32_t(there_ / 16), pairs[2 * stage_p_ + 1] |= there_ >= 16 ? kInStage : 0;
            if (!paths.in_frame || !s_.place) return false;
            ExpertSlots::RingCounts* const c = s_.counts;
            const auto no = [&](std::atomic<uint64_t> ExpertSlots::RingCounts::* why) {
                wait();
                if (c) (c->*why).fetch_add(paths.in_frame, std::memory_order_relaxed);
                return false;
            };
            if (!b_.lands()) return no(&ExpertSlots::RingCounts::land_engine);
            if (!takes_shape(b_, s_.shape)) return no(&ExpertSlots::RingCounts::land_runs);
            if (!free_) return no(&ExpertSlots::RingCounts::land_order);
            if (!open()) return no(&ExpertSlots::RingCounts::land_back);
            uint32_t entry[kMaxHalf];
            for (size_t p = 0; p < n; ++p) entry[p] = pairs[2 * p + 1];
            bool issued = false;
            try {
                std::vector<Backend::Piece> rest;
                for (size_t p = 0; p < n; ++p) {
                    if (!(entry[p] & kInFrame)) continue;
                    const uint8_t* const frame = s_.tier->at(entry[p] & ~(kInFrame | kInStage));
                    const size_t have = stage_word_ && p == stage_p_ ? sent_ / 16 * 16 : 0;
                    for (size_t i = 0; i < s_.shape.stacks; ++i) {
                        if (!s_.shape.stride[i]) continue;
                        const size_t stride = s_.shape.stride[i];
                        if (landed_[p] >> i & 1) continue;
                        // What the stage has is left to the pull, in the pull's own chunks (kernels/f32_expert_ring.h, llmx_expert_pull), and what a queued copy issued has gone.
                        const size_t in = s_.shape.at[i] - s_.shape.at[0];
                        size_t from = 0;
                        while (from < stride && in + std::min(from + kChunk, stride) <= have) from = std::min(from + kChunk, stride);
                        if (from < stride) rest.push_back(one(p, i, frame, std::max(from, issued_[p][i])));
                    }
                }
                // With every byte in the stage already nothing is left to copy, so the pull needs no landing.
                if (stage_word_ && rest.empty() && !calls_ && sent_ == there_) return false;
                rest.push_back(told);
                for (size_t p = 0; p < n; ++p)
                    if (entry[p] & kInFrame) pairs[2 * p + 1] = stage_word_ && p == stage_p_ && sent_ >= 16 ? (entry[p] & ~kInFrame) | kInStage : kLanded;
                if (stage_word_) *stage_word_ = uint32_t(sent_ / 16);
                paths.landed = paths.in_frame, paths.in_frame = 0;
                count();
                std::atomic_thread_fence(std::memory_order_seq_cst);
                issued = b_.land(rest.data(), rest.size(), after_, xchg, ticket, seq_);
            } catch (const std::exception&) {
            }
            if (issued) return calls_ = 0, drop(), true;
            if (paths.landed) {
                paths.in_frame = paths.landed, paths.landed = 0;
                if (c) c->landed.fetch_sub(paths.in_frame, std::memory_order_relaxed), c->in_frame.fetch_add(paths.in_frame, std::memory_order_relaxed);
            }
            for (size_t p = 0; p < n; ++p) pairs[2 * p + 1] = entry[p];
            if (stage_word_) *stage_word_ = uint32_t(there_ / 16);
            return no(&ExpertSlots::RingCounts::land_refused);
        }
        bool go_on() { return b_.copies_go_on(); }
        // Until every early call has ended, its bytes there or its failure the backend's: before a frame it reads or a slot it writes goes to anything else.
        // The backend bounds the wait; a copy still running past it only reads the frame, whose registration the backend keeps, and writes a slot of a failed device.
        void wait() noexcept {
            const std::lock_guard<std::mutex> lock(m_);
            if (cut() || calls_) b_.wait_landings();
            calls_ = 0;
            drop();
        }

    private:
        // Pull p's stack i from its byte `from`, on a run's start past the first run.
        Backend::Piece one(size_t p, size_t i, const uint8_t* frame, size_t from) const { return piece(p, i, frame, from, s_.shape.stride[i] - from); }
        // Bytes [at, at + len) of pull p's stack i, inside its first run or whole runs from `at` on.
        Backend::Piece piece(size_t p, size_t i, const uint8_t* frame, size_t at, size_t len) const {
            const ExpertShape::Part& part = s_.shape.part[i];
            const bool one = len <= part.run;
            return {frame + s_.shape.at[i] + part.from + (s_.shape.one_run(i) ? at : at / part.run * part.pitch), s_.slots->stack[i].dst, (pairs_[2 * p] >> 16) * s_.shape.stride[i] + at, len, s_.tier->registration(frame), one ? 0 : part.run, one ? 0 : part.pitch};
        }
        // No queued copy issues another piece; false where none was queued. What it throws comes after the cut.
        bool cut() noexcept {
            bool any = false;
            for (auto& pull : behind_)
                for (Backend::BehindPtr& b : pull) {
                    if (!b) continue;
                    any = true;
                    try {
                        b_.copy_cut(b);
                    } catch (const std::exception&) {
                    }
                }
            return any;
        }
        void drop() noexcept {
            for (auto& pull : behind_)
                for (Backend::BehindPtr& b : pull) b.reset();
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
        size_t stage_p_ = 0, there_ = 0, sent_ = 0;   // staged's
        uint32_t* stage_word_ = nullptr;
        uint8_t landed_[kMaxHalf] = {};   // by pull, a bit a stack an early call or a queued copy took whole
        bool ahead_;                      // the wave before this one still reads, so nobody waits for its copies
        Backend::BehindPtr behind_[kMaxHalf][ExpertShape::kMost];
        size_t issued_[kMaxHalf][ExpertShape::kMost] = {};   // what each had issued as the card came to wait
    };
    // Whether `b` copies every stack's part of a frame beside its work, a tensor group member's columns of the down matrix as runs.
    static bool takes_shape(const Backend& b, const ExpertShape& s) {
        for (size_t i = 0; i < s.stacks; ++i)
            if (!s.one_run(i) && !b.lands_runs(s.part[i].run, s.part[i].pitch, s.stride[i] / s.part[i].run)) return false;
        return true;
    }
    // Whether a wave whose slots are free once it retired (`free`) may have its pulls' bytes landed in them.
    static bool lands_for(const Backend& b, const Source& s, bool free) { return free && s.place && b.lands() && takes_shape(b, s.shape); }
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
        s.moves = true, s.serial = d.serial, s.share = d.share;
        return s;
    }
    // The source of a cached step of `rows` rows over layer `c`, what they add, with the layer's counts, in which a one-row step is counted; `held` and `pass` place it in a prompt pass.
    static Source source(const ExpertSlots& c, size_t rows, const Adds& adds, HeldStep held = HeldStep::none, uint64_t pass = 0, const ExpertShare& share = {}) {
        Source s = layer(c);
        s.counts = c.counts;
        // A held step that names no pass would lose its hold with nothing to show it.
        s.pass = pass, s.held = held != HeldStep::none, s.close = held == HeldStep::last;
        if (s.held && !pass) throw std::runtime_error("expert ring: a held step without its pass");
        s.one_row = rows == 1 && !s.held;
        s.few_rows = rows <= ExpertStage::kRows && !s.held;
        s.reply = adds.reply, s.leaves = adds.ends;
        // A group is one step to the tier, which hears of it from its first member.
        if (!share.member) tell(c, adds, rows);
        if (s.counts && s.one_row) s.nth = s.counts->one_steps.fetch_add(1, std::memory_order_relaxed) + 1;
        s.share = share;
        if (s.tier) {
            const ExpertTier::Recorded r = s.tier->recorded(s.tier_layer, share);
            s.serial = r.serial, s.full = r.full;
        }
        return s;
    }

    // Bytes [at, at + len) of expert e's entry in stack i, from the host's memory or the file.
    static void copy_expert(const Source& s, size_t i, size_t e, size_t at, uint8_t* to, size_t len) {
        if (!len) return;
        const size_t first = e * s.shape.part[i].whole;
        if (!s.file[i] || s.shape.one_run(i)) {
            s.shape.runs(i, at, len, [&](size_t from, size_t held, size_t n) {
                if (!s.file[i]) std::memcpy(to + (held - at), s.at[i] + first + from, n);
                else if (s.file[i]->read(s.file_at[i] + first + from, to + (held - at), n) != n) throw std::runtime_error("expert ring: a short read of an expert");
            });
            return;
        }
        // A piece of several runs is one read of the stored bytes from its first run to its last, its runs copied out of them.
        size_t lo = SIZE_MAX, hi = 0;
        s.shape.runs(i, at, len, [&](size_t from, size_t, size_t n) { lo = std::min(lo, from), hi = std::max(hi, from + n); });
        std::vector<uint8_t> span(hi - lo);
        if (s.file[i]->read(s.file_at[i] + first + lo, span.data(), span.size()) != span.size()) throw std::runtime_error("expert ring: a short read of an expert");
        s.shape.runs(i, at, len, [&](size_t from, size_t held, size_t n) { std::memcpy(to + (held - at), span.data() + (from - lo), n); });
    }

    // The time a device's waves copied from memory and read files, which two waves under way at once share.
    struct Links {
        core::LinkClock disk, copy;
        uint64_t disk_seen = 0, copy_seen = 0;
        // What `clock` ran since the last call.
        static uint64_t since(const core::LinkClock& clock, uint64_t& seen) { const uint64_t now = clock.busy_ns(); return now - std::exchange(seen, now); }
    };
    // A wave's `n` pulls, pairs[2 p] = slot << 16 | expert, into ring entries base + p of each stack, in three steps so that another wave may begin beside it (docs/src/backends-expert_ring.md, Two waves at once).
    // Each pull's entry word, pairs[2 p + 1], becomes its ring entry, or its frame's number under kInFrame where the frame is registered by the wave's end, which `held` then keeps.
    class Copy {
    public:
        Copy(const Source& s, uint32_t* pairs, size_t n, uint8_t* const ring[3], size_t base, core::JobThreads& pool, Held& held, Links& links, Landing* landing)
            : s(s), pairs(pairs), n(n), ring{ring[0], ring[1], ring[2]}, base(base), pool(pool), held(held), landing(landing), disk(links.disk), copy(links.copy), links_(links), queue(s.tier ? &s.tier->reads() : nullptr) {
            if (n > kMaxHalf) throw std::runtime_error("expert ring: a wave of more pulls than its want list");
            // Room for every read first: a read submitted and then not recorded would outlive the wait.
            ids.reserve(2 * s.shape.stacks * n);
        }
        ~Copy() {
            if (open_) undo();
        }
        Copy(const Copy&) = delete;
        Copy& operator=(const Copy&) = delete;
        // Whether a read of its files is still to end, its own or one it joined.
        bool reading() const {
            return left != 0 || std::any_of(uses, uses + n, [&](const ExpertTier::Use& u) { return u.joined && !s.tier->landed(u); });
        }
        void begin(bool behind = false) {
            front = !behind;
            if (s.tier) s.tier->take(s.tier_layer, pairs, n, uses, wave(behind));
            open_ = true;
            queue_backs();
            if (stranded) throw std::runtime_error("expert ring: a wait for copies back failed");
            for (size_t p = 0; p < n; ++p) uses[p].held = !uses[p].joined && pinned(uses[p]);
            for (size_t i = 0; i < s.shape.stacks; ++i) per += pieces[i] = (s.shape.stride[i] + ExpertSlots::kPiece - 1) / ExpertSlots::kPiece;
            for (size_t p = 0; p < n; ++p) {
                joins += uses[p].joined;
                if (queued(p))
                    for (size_t i = 0; i < s.shape.stacks; ++i) left += s.shape.stride[i] != 0;
            }
            read_ = left != 0;
            for (size_t p = 0; p < n; ++p)
                if (queued(p)) from_file(p);
            if (behind) ahead();
        }
        // The wave begun beside this one, whose copies go on while this one waits for the disk.
        void beside(Copy& next) { next_ = &next; }
        // While the wave before it reads: what is in memory queues to land once this wave's copies back have ended.
        void ahead() {
            if (asked_ || !landing || !landing->open()) return;
            asked_ = true;
            land_there();
        }
        // Once the card waits for this wave.
        void rest() {
            if (!std::exchange(front, true)) {
                if (landing) landing->front();
                for (const format::ReadQueue::Id id : ids) queue->raise(id, cls());
                if (s.tier) s.tier->first(uses, n, wave(false));
            }
            // The other pulls, in pieces over `pool`: from a frame not registered or the host's stacks, or without a tier read from the file.
            for (size_t p = 0; p < n; ++p)
                if (!queued(p) && !in_slot(p) && !uses[p].held && !uses[p].joined) copies[m++] = p;
            if (m) copy_rest();
            // What is in memory lands while the wave's reads run.
            if (landing && more()) land_there();
        }
        size_t end(Paths& paths) {
            // A read the wave joined, ahead of it or another member's of the group: each stack once it is whole while others are read, the rest with finish, or the pull's own read where it failed.
            m = 0;
            if (joins) {
                read_ = true;
                uint8_t took[kMaxHalf] = {};  // by joined pull, a bit a stack whose early landing was asked for
                bool joined[kMaxHalf];
                for (size_t p = 0; p < n; ++p) joined[p] = uses[p].joined;
                const core::LinkClock::Use on(&disk);
                while (s.tier->await(uses, n, [this] { return go_on(); }))
                    for (size_t p = 0; p < n; ++p) {
                        if (!joined[p]) continue;
                        ExpertTier::Use& u = uses[p];
                        if (u.failed) {
                            if (took[p]) landing->wait();
                            s.tier->give_up(u);
                            for (size_t i = 0; i < s.shape.stacks; ++i) left += s.shape.stride[i] != 0;
                            from_file(p);
                        }
                        joined[p] = u.joined;
                        joins -= !u.joined;
                        const bool last = !more();
                        if (!u.frame) continue;
                        for (size_t i = 0; i < s.shape.stacks && !last && landing; ++i)
                            if (const uint8_t bit = uint8_t(1u << i); u.landed & ~took[p] & bit && pinned(u)) took[p] |= bit, landing->early(p, i, u);
                        if (!u.joined && !(u.held = pinned(u))) copies[m++] = p;
                    }
            }
            if (m) copy_rest();
            wait();
            if (failed) throw std::runtime_error("expert ring: a short read of an expert");
            for (size_t p = 0; p < n; ++p) uses[p].held = uses[p].held || pinned(uses[p]);
            if (ExpertSlots::RingCounts* c = s.counts) {
                c->copy_ns.fetch_add(Links::since(copy, links_.copy_seen), std::memory_order_relaxed);
                c->disk_ns.fetch_add(Links::since(disk, links_.disk_seen), std::memory_order_relaxed);
                // A wave of both kinds ends with its reads, so its copies from memory, done at `copied`, waited for them from then on.
                if (copied && read_) {
                    c->mixed.fetch_add(1, std::memory_order_relaxed);
                    c->held_ns.fetch_add(ns(std::chrono::steady_clock::now() - t0) - copied, std::memory_order_relaxed);
                }
            }
            open_ = false;
            return publish(paths);
        }

    private:
        ExpertWave wave(bool behind) const { return {s.pass, s.back != nullptr, s.held, s.close, s.serial, behind, s.share}; }
        format::ReadQueue::Class cls() const { return !front ? format::ReadQueue::Class::next : s.reply ? format::ReadQueue::Class::demand : format::ReadQueue::Class::prompt; }
        bool pinned(const ExpertTier::Use& u) const { return s.place && u.frame && s.tier->pinned(u.frame) == ExpertTier::Pinned::yes; }
        // An expert that comes from another slot needs no byte of the host's.
        bool in_slot(size_t p) const { return (pairs[2 * p + 1] & ExpertTier::kInSlot) != 0; }
        bool queued(size_t p) const { return queue && !in_slot(p) && (uses[p].fill || !uses[p].frame); }
        // Whether a read of the wave is still to end or a read ahead it joined is still to be taken (end), so that a copy will follow one that lands now.
        bool more() const { return left != 0 || joins != 0; }
        // Whether this wave, ahead, may still queue a stack: its copies back have not ended, or a read of its own may still bring one.
        bool adds() const { return landing && landing->takes() && (!asked_ || bringing_ != 0); }
        // The copies nobody waits for yet go on while the wave waits for the disk, and so does the look at the next wave, as a wait asks no more after a no.
        bool go_on() const {
            if (next_) next_->ahead();
            // Asked before the queue's turn, so a stack queued since that turn is looked for again.
            const bool adding = next_ && next_->adds();
            return (landing && landing->go_on()) || adding;
        }
        // Every stack whole in a registered frame.
        void land_there() {
            for (size_t p = 0; p < n; ++p) {
                const bool memory = uses[p].held && !uses[p].fill && !uses[p].joined;
                for (size_t i = 0; i < s.shape.stacks; ++i)
                    if (memory || (came[p] >> i & 1 && pinned(uses[p]))) landing->early(p, i, uses[p]);
            }
        }
        void wait() {
            for (const format::ReadQueue::Id id : ids) queue->wait(id, [this] { return go_on(); });
            ids.clear();
        }
        // The wave's copies back go first, on the copy engine beside this wave's reads (back-before-pull, docs/src/backends-expert_ring.md); a wave that cannot queue them all waits for what it queued and loses them.
        void queue_backs() {
            uint32_t bslot[kMaxHalf];
            const ExpertShape* bshape[kMaxHalf];
            for (size_t p = 0; p < n; ++p)
                if (uses[p].back) bslot[nb] = pairs[2 * p] >> 16, bshape[nb] = uses[p].back_shape, bdst[nb++] = uses[p].back;
            if (nb) {
                try {
                    // A group's first member may have asked for copies this one's device cannot make, which are lost.
                    backs = s.back && s.back->queue_expert_slots(*s.slots, bslot, bdst, bshape, nb, s.after);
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
        }
        // Bytes [at, at + len) of pull p's entry of stack i from its frame, which holds the stack as the file does.
        void from_frame(size_t p, size_t i, size_t at, uint8_t* to, size_t len) const {
            s.shape.runs(i, at, len, [&](size_t from, size_t in, size_t m) { std::memcpy(to + (in - at), uses[p].frame + s.shape.at[i] + from, m); });
        }
        // A pull's stacks from the file: each whole into its frame, and from there to its entry while the frame is not registered, where it fills one, else its share into its entry.
        // A share of several runs with no frame is read as the stored stack whole into `bounce` and its runs copied out.
        void from_file(size_t p) {
            for (size_t i = 0; i < s.shape.stacks; ++i) {
                const size_t e = pairs[2 * p] & 0xffffu, stride = s.shape.stride[i], whole = s.shape.part[i].whole;
                if (!stride) continue;
                uint8_t* const to = ring[i] + (base + p) * stride;
                uint8_t* const aside = uses[p].frame || s.shape.one_run(i) ? nullptr : bounce.emplace_back(whole).data();
                uint8_t* const all = uses[p].frame ? uses[p].frame + s.shape.at[i] : aside;
                const ExpertTier::Use* const u = &uses[p];
                disk.enter(), ++bringing_;
                try {
                    ids.push_back(queue->submit(cls(), *s.file[i], s.file_at[i] + (all ? e * whole : s.shape.first(i, e)), all ? all : to, all ? whole : stride, [this, p, i, to, aside, stride, u](bool ok) {
                        if (ok && u->frame) came[p] |= uint8_t(1u << i);
                        const bool more = left.fetch_sub(1) > 1 || joins != 0;
                        if (!ok) failed = true;
                        else if (aside) s.shape.runs(i, 0, stride, [&](size_t from, size_t in, size_t m) { std::memcpy(to + in, aside + from, m); });
                        else if (u->frame && landing && more && pinned(*u)) landing->early(p, i, *u);
                        else if (u->frame && !u->held && !pinned(*u)) {
                            const core::LinkClock::Use on(&copy);
                            from_frame(p, i, 0, to, stride);
                        }
                        --bringing_, disk.leave();
                    }));
                } catch (...) {
                    --bringing_, disk.leave();
                    throw;
                }
            }
        }
        void copy_rest() {
            pool.run(m * per, [&](size_t job) {
                const size_t p = copies[job / per];
                size_t k = job % per;
                size_t i = 0;
                while (k >= pieces[i]) k -= pieces[i++];
                const size_t e = pairs[2 * p] & 0xffffu, stride = s.shape.stride[i], at = k * ExpertSlots::kPiece, len = std::min(ExpertSlots::kPiece, stride - at);
                uint8_t* const to = ring[i] + (base + p) * stride + at;
                if (uses[p].frame && pinned(uses[p])) return;
                const core::LinkClock::Use on(uses[p].frame || !s.file[i] ? &copy : &disk);
                if (uses[p].frame) from_frame(p, i, at, to, len);
                else copy_expert(s, i, e, at, to, len);
            });
            if (queue) copied = ns(std::chrono::steady_clock::now() - t0);
        }
        // After a throw, or for a wave whose ring failed before its end: no read, landing or copy back of it runs on, and its frames go.
        void undo() noexcept {
            open_ = false;
            try {
                if (queue) wait();
                if (landing) landing->wait();
                held.backs = false;
                const bool landed = !backs || settle(*s.back, s.tier);
                if (s.tier) s.tier->done(uses, n, false);
                if (nb && landed) s.tier->release(bdst, nb);
            } catch (const std::exception&) {
            }
        }
        // The wave's entry words for its device; the pulls whose bytes host memory had as the wave took them.
        size_t publish(Paths& paths) {
            size_t host = 0;
            held.tier = s.tier;
            for (size_t p = 0; p < n; ++p) {
                if (pairs[2 * p + 1] & ExpertTier::kInSlot) continue;
                const ExpertTier::Use& u = s.tier ? uses[p] : ExpertTier::Use{};
                host += u.frame && !u.fill && !u.waited;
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

        const Source& s;
        uint32_t* const pairs;
        const size_t n;
        uint8_t* const ring[3];
        const size_t base;
        core::JobThreads& pool;
        Held& held;
        Landing* const landing;
        core::LinkClock &disk, &copy;
        Links& links_;
        format::ReadQueue* const queue;
        const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ExpertTier::Use uses[kMaxHalf];
        uint8_t* bdst[kMaxHalf];
        size_t nb = 0, pieces[ExpertShape::kMost]{}, per = 0, copies[kMaxHalf], m = 0;
        bool backs = false, stranded = false, read_ = false, open_ = false;
        uint64_t copied = 0;             // when the copies from memory ended, in ns from t0, or 0 for a wave with none
        std::deque<std::vector<uint8_t>> bounce;  // whole stacks read for a member's part of them where no frame takes them, kept until every read has ended
        std::vector<format::ReadQueue::Id> ids;
        std::atomic<bool> failed{false};
        bool front = true;               // no wave before this one still reads
        bool asked_ = false;             // `ahead` has queued what was in memory
        Copy* next_ = nullptr;
        std::atomic<uint8_t> came[kMaxHalf] = {};      // by pull, a bit a stack read into its frame
        std::atomic<size_t> joins{0};    // the reads ahead it joined and has not taken yet
        std::atomic<size_t> bringing_{0};   // the reads whose stack is not yet queued to land, or never will be
        std::atomic<size_t> left{0};     // the reads from the file still to end: the last one's bytes go with finish, whose ticket needs a copy to follow
    };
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

    // A fault from a pull or a short round, thrown once the device is idle by the backend's next read or by the next cached step.
    static void raise(const std::unique_ptr<ExpertRing>& ring, Backend& b, const std::string& prefix) {
        if (const std::string why = clear(ring, b); !why.empty()) throw std::runtime_error(prefix + why + "; the cache starts empty");
    }
    // The cause of a fault that stood, whose ring starts empty from here, or nothing where none did.
    // It leaves slots claiming experts whose bytes never came, so every live state the ring served takes its load's words first, with every slot empty.
    static std::string clear(const std::unique_ptr<ExpertRing>& ring, Backend& b) {
        if (!ring || !ring->faulted()) return {};
        // Counted before the words are zeroed, so a reader on another thread never finds the fault neither standing nor met.
        b.ring_faults.meet();
        b.sync();
        ring->drain();
        const std::string why = ring->cause();
        ring->reset();
        ring->emptied_ = ring->emptying_ = true;
        std::vector<const Buffer*> done;
        for (State& served : ring->states_) {
            const BufferPtr s = served.owner.lock();
            if (!s) continue;
            // The tier's record of the layer's slots follows, and tells a group's other members to empty theirs (of).
            const bool first = std::find(done.begin(), done.end(), s.get()) == done.end();
            if (first) done.push_back(s.get());
            if (!served.alive.expired()) served.emptied = first ? served.tier->empty_pool(served.layer) : served.tier->emptied(served.layer);
            served.empty(b, *s, first);
        }
        b.sync();
        ring->emptying_ = false;
        b.ring_faults.watch(ring->exchange_, kFaultWords);
        return why;
    }
    // The device's ring for `c`'s step, made at its first cached step and again for a wider expert, the layers it served kept.
    static ExpertRing& of(std::unique_ptr<ExpertRing>& ring, Backend& b, const ExpertSlots& c, const std::string& prefix) {
        raise(ring, b, prefix);
        const ExpertShape shape = c.shape();
        bool fits = ring != nullptr;
        for (size_t i = 0; i < ExpertShape::kMost && fits; ++i) fits = shape.stride[i] <= ring->entry_[i];
        // Pulls compare the seq's low word, so the ring starts over long before it wraps.
        const bool wraps = ring && ring->seq_ >= kSeqLimit;
        if (ring && (wraps || !fits)) {
            // A pull still in flight tells its fault as it drains, and its word goes with the ring's.
            b.sync();
            ring->drain();
            raise(ring, b, prefix);
        }
        if (wraps) ring->reset();
        if (!fits) {
            size_t entry[3];
            std::vector<State> states;
            const bool emptied = ring && ring->emptied_;
            for (size_t i = 0; i < ExpertShape::kMost; ++i) entry[i] = std::max(ring ? ring->entry_[i] : 0, shape.stride[i]);
            if (ring) states = std::move(ring->states_);
            ring.reset();
            ring = std::make_unique<ExpertRing>(b, kHalf, entry);
            for (State& s : states) s.guessed = false;
            ring->states_ = std::move(states);
            ring->emptied_ = emptied;
        }
        auto& st = ring->states_;
        st.erase(std::remove_if(st.begin(), st.end(), [](const State& s) { return s.owner.expired(); }), st.end());
        // A pool's layers share one state buffer, zeroed whole on a fault, so each layer is a state of its own for its tier's record.
        auto own = std::find_if(st.begin(), st.end(), [&](const State& s) { return s.owner.lock().get() == c.state.buffer && s.at == c.state.offset; });
        if (own == st.end()) {
            if (c.tier) c.tier->bind(c.tier_layer, &b);
            // A layer first served after another of its pool emptied it here starts at that count.
            const auto pooled = std::find_if(st.begin(), st.end(), [&](const State& s) { return s.owner.lock().get() == c.state.buffer; });
            const uint64_t emptied = pooled == st.end() ? 0 : pooled->emptied;
            own = st.insert(st.end(), {c.state_owner, c.state.offset, c.picks_at(), c.owner_at(), 2 * c.slots, c.fresh(), c.tier, c.tier ? c.tier->alive() : std::weak_ptr<const void>(), c.tier_layer, c.n_expert, c.list_at(), c.pool_from(), c.pool_layers(), emptied});
        }
        // Another member of the group emptied a pool after a fault: this one's slots of it go too, so the members' slots stay alike and pull alike.
        const auto moved = [](const State& s) { return !s.alive.expired() && s.emptied != s.tier->emptied(s.layer); };
        if (std::any_of(st.begin(), st.end(), moved)) {
            b.sync();
            ring->drain();
            ring->emptied_ = ring->emptying_ = true;
            std::vector<const Buffer*> done;
            for (State& served : st) {
                const BufferPtr s = served.owner.lock();
                if (!s || !moved(served)) continue;
                const bool first = std::find(done.begin(), done.end(), s.get()) == done.end();
                if (first) done.push_back(s.get());
                served.emptied = served.tier->emptied(served.layer);
                served.empty(b, *s, first);
            }
            b.sync();
            ring->emptying_ = false;
        }
        if (!own->guessed) ring->guess_for(c), own->guessed = true;
        return *ring;
    }

    size_t half() const { return half_; }
    // The exchange and each stack's entries, which a pull binds, and an entry's bytes.
    const Buffer& exchange_buffer() const { return *xchg_; }
    const Buffer& entries(int i) const { return *mem_[i]; }
    // The staging buffer a wave's pull reads its guessed expert's first bytes from, or null where the ring copies no guesses.
    const Buffer* stage(uint64_t seq) const { return stage_ ? &stage_->buffer(seq & 1) : nullptr; }
    // Given the ticket after a wave's pull, once a pull: no guess is copied until it retires, so none shares the link with the pulls before it.
    void pulled(Ticket t) { pulled_ = t; }
    // The next wave's seq, from 1, and the word its half starts at.
    uint64_t next() { return ++seq_; }
    size_t half_at(uint64_t seq) const { return kAlign + (seq & 1) * half_words(half_); }

    // A step's rounds and a round's waves, fixed by the host, which cover every picked expert (docs/src/backends-expert_ring.md).
    // Where every slot holds an expert, a step of several rounds runs the picks they hold first, with no wave, and its other rounds cover the experts outside them.
    struct Plan {
        size_t rounds, waves;   // the rounds with waves before them, and each one's waves
        bool held = false;      // a round without waves comes first
    };
    static Plan plan(size_t entries, size_t n_expert, size_t slots, size_t half, bool full, bool leaves) {
        const auto over = [](size_t n, size_t by) { return (n + by - 1) / by; };
        const size_t needed = std::min(entries, n_expert), rounds = over(needed, slots);
        const auto of = [&](size_t pulls, bool held) -> Plan {
            const size_t r = over(pulls, slots);
            if (leaves && rounds > 1) {
                // Shares rounded up to whole waves can bring every pull in fewer rounds, and the one past them would move nothing.
                const size_t waves = over(over(pulls, r + 1), half);
                return {over(pulls, std::min(slots, waves * half)), waves, held};
            }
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
    // Whether a step's plan gives `entries` picks a slot each in one round; neither full slots nor a sequence's end changes that, so asking reads no tier and counts nothing.
    bool one_round(size_t entries, const ExpertSlots& c) const {
        const Plan p = plan(entries, c.n_expert, c.usable(), half_, false, false);
        return p.rounds == 1 && !p.held;
    }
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
    // A cached step's order, the one every backend records (docs/src/backends-expert_ring.md, run): wave g + 1 before pull g, and round r + 1's first wave after round r's ids and before its products.
    // Where due() lets another pass in after a wave or between two rounds, no wave is outstanding as pause() runs it, which gives the waves that refill the slots it may have taken.
    template <class Wave, class Pull, class Round, class Products, class Due, class Pause>
    static void run(const Plan& p, Wave&& wave, Pull&& pull, Round&& round, Products&& products, Due due, Pause pause) {
        size_t left = p.waves;  // the round's waves not recorded yet
        const auto next = [&](size_t r, bool land) {
            --left;
            return wave(land, r + 1 == p.rounds && !left);
        };
        // Between two rounds no pick is in a slot unread, so a pass let in there costs no wave, and the next round's first wave follows it.
        uint64_t cur = 0;
        const auto to = [&](size_t r) {
            const bool first = due();
            if (!first) cur = next(r, false);
            products();
            if (first) pause(), cur = next(r, true);
        };
        if (p.held) round(size_t(0), false), to(0);
        else cur = next(0, true);
        for (size_t r = 0; r < p.rounds; ++r) {
            size_t since = 1, refill = 0, refilled = 0;  // the waves since the last pause, those it added and those the round's pauses did
            while (left) {
                const bool first = since > refill && refilled < p.waves && due();
                const uint64_t ahead = first ? 0 : next(r, true);
                pull(cur);
                if (first) {
                    // A round's waves fill every slot it can use from any state, so no more than those are left after a pause.
                    refill = std::min(pause(), p.waves - left);
                    left += refill, refilled += refill, since = 0;
                }
                cur = first ? next(r, true) : ahead;
                ++since;
            }
            pull(cur);
            round(r, r + 1 == p.rounds);
            left = p.waves;
            if (r + 1 < p.rounds) to(r + 1);
            else products();
        }
    }

    // A cached step's own refusals, before its ring: another expert count, over 65535 slots or experts, a view past its experts or the pool (a lent list lies anywhere in it), or scaled stacks.
    static void check_step(const MoeStep& m, const std::string& prefix) {
        const ExpertSlots& c = *m.slots;
        if (c.shape().stacks != (m.gated() ? 3 : 2) || (m.latent && !m.zero)) throw std::runtime_error(prefix + "an expert cache step of other stacks than its slots, or in a latent without its row of zeros");
        const size_t n_expert = m.router.rows;
        if (n_expert != c.n_expert || c.slots > 0xffff || n_expert > 0xffff || c.usable() > n_expert || c.usable() > c.slots || c.tag > 0xffff || m.gate.weight.scales.buffer ||
            m.up.weight.scales.buffer || m.down.scales.buffer)
            throw std::runtime_error(prefix + "an expert cache step of another expert count, over 65535 slots or experts, a view past its experts or pool, or of scaled stacks");
    }
    // Each stack of `c` checked against this ring (alignment, allocation, width) and then handed to stack(i, s, its stride); the kChunk pieces of the widest stack a pull copies.
    template <class Stack>
    size_t stacks(const ExpertSlots& c, const std::string& prefix, Stack&& stack) const {
        size_t chunks = 0;
        const ExpertShape shape = c.shape();
        for (size_t i = 0; i < shape.stacks; ++i) {
            const ExpertSlots::Stack& s = c.stack[i];
            const size_t stride = shape.stride[i];
            if (stride % ExpertShape::kAlign || !s.host || s.dst->size() < c.slots * stride || stride > entry_[i])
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
        const size_t k = m.k, width = m.width(nin), entries = size_mul(rows, k);
        const CSlice x = b.moe_enter(m, h, nin, rows, runs, dtype);
        const RowRuns entry_runs = scale_runs(runs, k, *m.scratch);
        // A round's products: entries outside it read no expert, so their parts keep the rounds before, which nothing else writes until the combine.
        const auto products = [&] {
            const Backend::Routing routing{round_ids, m.weights, k, c.slots, m.ids, m.router.rows, c.usable()};
            b.moe_products(m, x, width, rows, routing, runs, dtype);
            b.glu_act(m.act, m.gate, m.up, entries, m.glu, entry_runs);
            b.routed_parts(m.down, m.act, m.up.rows, width, rows, routing, runs, dtype);
        };
        // Another pass may run this layer: the step's flags are kept beside it, its round's ids and parts are not the ones that pass writes, and each expert it picks may take a slot of the round's.
        const auto due = [&] { return m.pause && m.pause->due(); };
        const auto pause = [&] {
            const size_t at = (c.state.offset + c.flags_at()) * sizeof(uint32_t), bytes = c.n_expert * sizeof(uint32_t);
            const Buffer& flags = b.set_round_aside(bytes);
            // Taken back also where the other pass or a copy throws, so a later step finds the wide pair and allocates no second one.
            const struct Back {
                decltype(b) of;
                ~Back() { of.take_round_back(); }
            } back{b};
            b.copy(const_cast<Buffer&>(flags), 0, *c.state.buffer, at, bytes);
            const size_t picks = size_mul(m.pause->run(), k);
            b.copy(*const_cast<Buffer*>(c.state.buffer), at, flags, 0, bytes);
            return (std::min(picks, c.usable()) + half_ - 1) / half_;
        };
        run(p, wave, pull, round, products, due, pause);
        b.combine_parts(m.total(y), width, rows, Backend::Routing{m.ids, m.weights, k, m.router.rows});
        b.moe_leave(m, h, y, nin, rows, runs, dtype);
    }

    // After the recording thread has submitted wave `seq` under ticket t: the reader waits for t, then fills the wave's pulls and writes its ticket.
    // With `land` its frames may be copied as soon as it retired, and a source that closes its layer does so only with the step's `last` wave (docs/src/backends-expert_ring.md).
    void request(Ticket t, uint64_t seq, Source& s, bool last = true, bool land = false) {
        const bool lands = lands_for(b_, s, land);
        reads_landed_[seq & 1] = lands;
        {
            std::lock_guard<std::mutex> lock(m_);
            // Counted before the reader can take the wave, which needs this lock; a push that throws takes the count back.
            if (s.pass && s.tier) s.tier->wave_queued(s.pass);
            if (s.moves && s.tier) s.tier->move_queued(s.tier_layer);
            try {
                queue_.push_back({t, seq, s, last, land, lands, pulled_});
                queue_.back().s.after = t;
            } catch (...) {
                if (s.moves && s.tier) s.tier->move_filled(s.tier_layer);
                if (s.pass && s.tier) s.tier->wave_filled(s.pass, s.tier_layer);
                throw;
            }
            ++s.share.wave;
        }
        cv_.notify_one();
    }
    // A record that recorded work writes for a coming layer of its pass (ExpertRecord): the reader looks for it beside its other work until it is there or the pass has come to that layer.
    struct Look {
        const uint64_t* line;
        ExpertTier* tier;
        uint32_t layer, to;     // the layer whose step writes it, and the one it is for
        uint64_t pass;
        size_t guesses;         // how many of its experts a guess may take
        bool again = false;     // the record of a second run's picks at `to` itself (MoeStep::again)
    };
    void look(const Look& at) {
        {
            std::lock_guard<std::mutex> lock(m_);
            asked_.push_back(at);
        }
        cv_.notify_one();
    }
    // What a pull asks of its half's landings; `told` is the device's copy of the exchange, which a landed wave's copies end with, or null where the backend does not land.
    struct Landed { bool read; const Buffer* told; };
    // `read`: whether wave `seq`'s pull and the work behind it may read bytes Backend::land brought or will bring, wherever a landing puts them, until the half's next wave is requested; the recording thread's.
    // Every stream that waits for such bytes asks this and the backend whether its copies need a fence behind the wait; a copy that belongs to no wave's pull is not in the answer, and a wait for one takes hold_landed itself.
    Landed reads_landed(uint64_t seq) const { return {reads_landed_[seq & 1], told_.get()}; }
    // Whether a wave failed, a pull found its ticket unfilled or a last round left a picked expert outside a slot, read from the host's copy of the header, or a write of raise() failed before every slot was empty.
    bool faulted() const { return emptying_ || load(exchange_ + kFault) || load(exchange_ + kUnplaced); }
    // Once the device has retired every requested wave: the reader idle, so it touches no layer's counts or host stacks after their model goes.
    // The frames the last pulls read in place go too, so no tier is named after its model goes; the destructor leaves them, as the tier may be gone by then.
    void drain() {
        std::unique_lock<std::mutex> lock(m_);
        // A look without a line ends those that are left, whose lines and tier may go.
        queue_.push_back(Request::forget());
        cv_.notify_one();
        idle_.wait(lock, [this] { return queue_.empty() && !busy_; });
        for (Held& h : held_) {
            if (!h.backs || settle(b_, h.tier)) h.release();
            else h.strand();
        }
        if (stage_) stage_->settle();
    }
    // Keeps the first cause since the last reset, none once the device has faulted by itself; without memory for it the fault stands and only its cause is lost.
    void blame(const char* what) noexcept {
        try {
            if (why_.empty() && !faulted()) why_ = what;
        } catch (const std::exception&) {
        }
    }
    // What faulted() found, with the device and the reader idle: a wave the reader failed names its error, and a pull no failed wave explains ended its wait before the ticket came.
    std::string cause() const {
        if (load(exchange_ + kUnplaced)) return "a step's experts outnumbered what its slots took";
        if (!load(exchange_ + kFault)) return "the slots of an earlier fault were not all emptied";
        return "an expert cache pull found its experts unread, " + (why_.empty() ? "its wait having ended before the host had read them" : "a wave having failed: " + why_);
    }
    // Once the device is idle and the queue drained: tickets and header back to zero and seq from 1 again, so the caller can zero its slot states and start over.
    void reset() {
        drain();
        // The backend may still look at the words of landings that came, which would read as not there once zeroed.
        b_.wait_landings();
        // The seqs start over, so a tag from before would name a wave to come; the fault's words go behind this write, which may throw.
        if (told_) {
            const std::vector<uint32_t> none(words(half_), 0);
            b_.write(*told_, 0, none.data(), none.size() * sizeof(uint32_t));
        }
        std::memset(exchange_, 0, words(half_) * sizeof(uint32_t));
        std::memset(const_cast<void*>(early_->host_ptr()), 0, early_->size());
        std::atomic_thread_fence(std::memory_order_seq_cst);
        seq_ = 0;
        step_ = {};
        why_.clear();
    }

private:
    // Wave `seq`'s half behind its ticket, from the exchange into the device's copy.
    Backend::Piece told_piece(uint64_t seq) const {
        const size_t at = (half_at(seq) + kPulls) * sizeof(uint32_t);
        return {(const uint8_t*)exchange_ + at, told_.get(), at, (staged(half_) + 1 - kPulls) * sizeof(uint32_t), xchg_};
    }
    struct Request {
        Ticket t;
        uint64_t seq;
        Source s;
        bool last;      // the step's last wave
        bool free;      // no product recorded after the wave reads the slots it gives (request)
        bool land;      // its pulls may come by Backend::land (lands_for)
        Ticket pulled;  // the pull recorded before it (ExpertRing::pulled)
        bool looks = false;   // no wave: the reader looks for the records asked for, and one of drain forgets them all
        // A wave, which gives every field: one more here is refused wherever a request does not give it.
        Request(Ticket t, uint64_t seq, const Source& s, bool last, bool free, bool land, Ticket pulled) : t(t), seq(seq), s(s), last(last), free(free), land(land), pulled(pulled) {}
        static Request forget() {
            Request r(0, 0, {}, false, false, false, 0);
            r.looks = true;
            return r;
        }
    };
    // What the device ran between two waves of a step, in run's order, so that the reader's wait for the second is counted as copying, as empty, or, with products between, as neither (docs/src/backends-expert_ring.md, Card time).
    struct StepWaits {
        size_t left[2] = {};     // by ring half, the experts of its last wave whose pull no wave has come behind yet
        bool inside = false;     // the next wave follows another of its step
        bool products = false;   // products were recorded behind the last wave (Request::free)
        void wave(const Request& r, size_t n, uint64_t waited) {
            size_t ran = 0;
            if (inside) {
                // A wave runs behind the pull of its half's last wave, and a round's first one, after which products follow, behind both last pulls of the round before.
                ran = std::exchange(left[r.seq & 1], 0);
                if (!r.free) ran += std::exchange(left[~r.seq & 1], 0);
            }
            size_t beside = products ? ran : 0;
            left[r.seq & 1] = n;
            if (r.last) beside += left[0] + left[1];
            if (ExpertSlots::RingCounts* const c = r.s.counts) {
                if (inside && !products) (ran ? c->pull_wait_ns : c->empty_wait_ns).fetch_add(waited, std::memory_order_relaxed);
                c->rest_pulled.fetch_add(beside, std::memory_order_relaxed);
            }
            if (r.last) left[0] = left[1] = 0;
            inside = !r.last, products = !r.free;
        }
    };
    static uint64_t ns(std::chrono::steady_clock::duration d) { return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(d).count(); }
    static uint32_t load(const uint32_t* w) { return reinterpret_cast<const std::atomic<uint32_t>*>(w)->load(std::memory_order_acquire); }
    // Whether the wave's own ticket is in its half: the ticket's low word, as only a wave that took nothing writes it before the reader, and the device writes a later wave's words after it.
    static bool self_ticketed(const uint32_t* w, uint64_t seq) { return load(w + kTicket) >= (uint32_t)seq; }

    // A wave from its pulls' first read to its ticket; it stays where it is made, since its copy and landings point into it.
    struct Open {
        explicit Open(const Request& r) : r(r) {}
        Request r;
        size_t n = 0, host = 0;
        bool failed = false, counted = false;
        Paths paths;
        std::chrono::steady_clock::time_point from{};    // since when its time counts as reading: its wait's end, or where the wave before it, still reading then, ended
        std::chrono::steady_clock::time_point filled{};  // when its reads ended, or its wait where it has none
        std::optional<Landing> landing;
        std::optional<Copy> copy;
    };
    void read() {
        Open* next = nullptr;
        for (;;) {
            Open* o = std::exchange(next, nullptr);
            if (!o) {
                std::unique_lock<std::mutex> lock(m_);
                const auto told = [this] { return stop_ || !queue_.empty() || !asked_.empty(); };
                // The later pieces of a copy nobody waits for go while no wave comes (Backend::copies_go_on).
                if (looks_.empty()) core::wait_beside(cv_, lock, told, [this] { return b_.copies_go_on(); });
                if (queue_.empty() && stop_) return;
                if (queue_.empty() || queue_.front().looks) {
                    if (!queue_.empty()) queue_.pop_front(), asked_.clear(), looks_.clear();
                    busy_ = true;
                    lock.unlock();
                    if (!look()) b_.copies_go_on(), std::this_thread::yield();
                    lock.lock();
                    busy_ = false;
                    lock.unlock();
                    idle_.notify_all();
                    continue;
                }
                o = &take_front();
                busy_ = true;
                lock.unlock();
                begin(*o, false);
                rest(*o);
            }
            next = beside(*o);
            finish(*o);
            const Request& r = o->r;
            if (r.s.moves && r.s.tier) r.s.tier->move_filled(r.s.tier_layer);
            if (r.s.close && r.last && r.s.tier) r.s.tier->close(r.s.pass, r.s.tier_layer);
            if (r.s.pass && r.s.tier) r.s.tier->wave_filled(r.s.pass, r.s.tier_layer);
            const auto now = std::chrono::steady_clock::now();
            if (r.s.counts) r.s.counts->after_ns.fetch_add(ns(now - o->filled), std::memory_order_relaxed);
            open_[r.seq & 1].reset();
            // From here the card waits for the wave beside it.
            if (next) next->from = next->filled = now, rest(*next);
            {
                std::lock_guard<std::mutex> lock(m_);
                busy_ = next != nullptr;
            }
            idle_.notify_all();
        }
    }
    // The oldest request as the open wave of its half, whose last wave has ended; with m_ held.
    Open& take_front() {
        Open& o = open_[queue_.front().seq & 1].emplace(queue_.front());
        queue_.pop_front();
        return o;
    }
    // The next wave of `o`'s step, begun as soon as the device gives its pulls while `o` still reads, so the disk has the next reads before these run out; null where `o`'s reads end first.
    // Never one of the next run while a wave is under way, as only within a run is a slot a wave fills safe from the next (docs/src/backends-expert_ring.md, Two waves at once).
    Open* beside(Open& o) {
        if (o.r.last || o.failed || !o.copy) return nullptr;
        const Request* q = nullptr;
        bool given = false;
        core::poll([&] {
            if (!o.copy->reading()) return true;
            if (!q) {
                std::lock_guard<std::mutex> lock(m_);
                if (!queue_.empty() && !queue_.front().looks) q = &queue_.front();
            }
            // Asked without m_: the recording thread may hold the backend while it queues a request.
            // Its copies back go on the engine that writes this one's ticket where the word of this one's has not come.
            given = q && held_[o.r.seq & 1].backs_ended() && shown(*q);
            // Copies nobody waits for go on while this wave waits for the disk.
            if (!given) look(), b_.copies_go_on();
            return given;
        });
        if (!given || faulted()) return nullptr;
        Open* next;
        {
            std::lock_guard<std::mutex> lock(m_);
            next = &take_front();
        }
        begin(*next, true);
        if (next->copy) o.copy->beside(*next->copy);
        return next;
    }
    // Whether begin would not wait for the wave.
    bool shown(const Request& r) {
        const uint32_t* const w = exchange_ + half_at(r.seq);
        return r.s.by_tag ? load(w + kTag) == (uint32_t)r.seq || self_ticketed(w, r.seq) : b_.done(r.t);
    }
    // The layer's guesses come to this ring where its device copies beside its other work; a device without room for the staging buffers takes none, nor does a tensor group's, whose part of an expert is not the frame's first bytes.
    void guess_for(const ExpertSlots& c) {
        if (!c.tier || !b_.lands() || !c.shape().whole()) return;
        if (stage_ && stage_->buffer(0).size() < c.tier->frame()) {
            // Another tier's wider frames: once nothing reads the stage it is made anew, and every layer served asks again.
            b_.sync();
            drain();
            stage_.reset();
            for (State& s : states_) s.guessed = false;
        }
        if (!stage_) {
            try {
                stage_ = std::make_unique<ExpertStage>(b_, c.tier->frame(), *xchg_, kStageWord * sizeof(uint32_t));
            } catch (const std::exception&) {
                core::note("expert cache: no device memory to copy guessed experts to, so none are copied ahead");
                return;
            }
        }
        c.tier->guesses_to(c.tier_layer, [mail = stage_->mail()](ExpertTier::Guess g) { mail->give(std::move(g)); });
    }
    // Until the device has written the wave's tag, its last word, or the wave's own ticket, or the ticket retires without either, as a failed submission's does.
    // Asking the ticket also sends off the batch its event is in, which a runtime that gathers work may not have done yet.
    bool ran(const uint32_t* w, const Request& r) const { return (r.s.by_tag && (load(w + kTag) == (uint32_t)r.seq || self_ticketed(w, r.seq))) || b_.done(r.t); }
    // Waits for a wave to have run; before the first wave of a step of few rows the pieces of its guess go out meanwhile, once the pull before it has ended.
    void await(const uint32_t* w, const Request& r) {
        if (stage_ && r.s.tier && r.s.few_rows && r.s.place) {
            const auto t0 = std::chrono::steady_clock::now();
            while (!ran(w, r))
                if (look(), b_.copies_go_on(); !b_.done(r.pulled) || !stage_->send(*r.s.tier, r.s.tier_layer, r.s.pass, r.seq & 1, stage_bytes(r.s.shape), r.pulled, r.s.counts)) stage_->pause(t0);
        } else if (r.s.by_tag) {
            core::poll([&] { return ran(w, r) || !b_.copies_go_on(); }), core::poll([&] { return ran(w, r); });
        }
        if (!r.s.by_tag) b_.wait(r.t);
    }
    // The bytes of a frame a guess copies: from the first stack to the last one's end, the pages between them included, as the pull finds each stack as far into the staging buffer as it lies in the frame.
    static size_t stage_bytes(const ExpertShape& s) { return s.stacks ? s.at[s.stacks - 1] + s.stride[s.stacks - 1] - s.at[0] : 0; }
    // Hands the tier each record that is there and forgets those whose step has come; false when it found none.
    bool look() {
        {
            // Those asked for since, which a step may ask for behind its first wave.
            std::lock_guard<std::mutex> lock(m_);
            looks_.insert(looks_.end(), asked_.begin(), asked_.end());
            asked_.clear();
        }
        bool found = false;
        for (size_t i = 0; i < looks_.size();) {
            const Look at = looks_[i];
            const std::optional<ExpertRecord> line = ExpertRecord::read(at.line, at.pass);
            if (!line && !at.tier->over(at.pass, at.to)) {
                ++i;
                continue;
            }
            looks_.erase(looks_.begin() + (ptrdiff_t)i);
            if (line) at.again ? at.tier->again(*line, at.to, at.pass) : at.tier->foretell(*line, at.layer, at.pass, at.guesses), found = true;
            else at.tier->unread();
        }
        return found;
    }
    // A failed submission retires without its work (backend.hpp, Backend::wait), so a half with neither its wave's tag nor its ticket gets a failed ticket, or the pull that waits for it would never return.
    // `begin` waits for the wave and queues its reads, `behind` a wave that still reads or not; `rest` copies what is in memory once none does; `finish` ends it and writes its ticket.
    void begin(Open& o, bool behind) {
        const Request& r = o.r;
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t* w = exchange_ + half_at(r.seq);
        await(w, r);
        if (r.s.tier) r.s.tier->come(r.s.pass, r.s.tier_layer);
        // The record of a guess for the layer after this one runs beside this wave: a look now and one after the wave's pulls, so neither waits for the other.
        look();
        const auto t1 = std::chrono::steady_clock::now();
        // The wave runs after the pull of this half's last wave on the stream (run), so the frames that pull read in place are free, and that pull waited for the half's copies back (back-before-pull).
        // A ticket that retired with neither tag nor ticket proves no copy back ran, and one that failed left a frame's bytes unknown.
        Held& h = held_[r.seq & 1];
        if (!h.backs || ((load(w + kTag) == (uint32_t)r.seq || self_ticketed(w, r.seq)) && !b_.copies_failed()) || settle(b_, h.tier)) h.release();
        else h.strand();
        const bool tagged = load(w + kTag) == (uint32_t)r.seq;
        size_t n = tagged ? load(w + kPulls) : 0;
        if (self_ticketed(w, r.seq)) n = 0;
        o.from = o.filled = t1;
        if (!tagged && !self_ticketed(w, r.seq)) return void((o.failed = true, blame("the wave's words never came")));
        const size_t base = (r.seq & 1) * half_;
        if (ExpertSlots::RingCounts* c = r.s.counts) {
            c->waves.fetch_add(1, std::memory_order_relaxed);
            c->wait_ns.fetch_add(ns(t1 - t0), std::memory_order_relaxed);
        }
        step_.wave(r, n, ns(t1 - t0));
        o.n = n;
        if (!n) return;
        // After a fault a slot may lack its expert's bytes, so no wave moves the tier's record or copies a slot back until the cache starts over (raise).
        if (n > half_) blame("more pulls in a wave than its half holds");
        if (n > half_ || faulted()) return void(o.failed = true);
        try {
            h.words = xchg_.get(), h.back_at = (kBack + 2 * (r.seq & 1)) * sizeof(uint32_t), h.seq = r.seq;
            o.landing.emplace(b_, r.s, w + kPairs, r.t, r.seq, r.land, *early_, (r.seq & 1) * Landing::kWords * sizeof(uint64_t), behind);
            o.landing->behind(h);
            o.copy.emplace(r.s, w + kPairs, n, ring_, base, pool_, h, links_, &*o.landing);
            o.copy->begin(behind);
        } catch (const std::exception& e) {
            o.copy.reset();
            o.failed = true, blame(e.what());
        }
    }
    // A wave that ends as failed needs none of it (finish).
    void rest(Open& o) {
        if (o.failed || !o.copy || faulted()) return;
        try {
            o.copy->rest();
        } catch (const std::exception& e) {
            o.copy.reset();
            o.failed = true, blame(e.what());
        }
    }
    void finish(Open& o) {
        const Request& r = o.r;
        uint32_t* const w = exchange_ + half_at(r.seq);
        Held& h = held_[r.seq & 1];
        const auto ticket = [&](uint64_t v) { reinterpret_cast<std::atomic<uint64_t>*>(w + kTicket)->store(v, std::memory_order_release); };
        // A failed wave still gets a ticket, or the pull that waits for it would never return; the fault goes first, since a pull of nothing sets none.
        const auto fail = [&] {
            reinterpret_cast<std::atomic<uint32_t>*>(exchange_ + kFault)->store(1, std::memory_order_release);
            ticket(r.seq | Backend::kLandFailed);
        };
        const bool guessed = stage_ && r.s.tier;
        if (!o.n) {
            if (o.failed) fail();
            else if (guessed) stage_->meet(*r.s.tier, r.s.tier_layer, r.s.pass, r.s.counts, [](const uint8_t*, size_t, size_t) { return size_t(0); });
            return;
        }
        const auto count = [&] {
            o.counted = true, o.filled = std::chrono::steady_clock::now();
            ExpertSlots::RingCounts* const c = r.s.counts;
            if (!c) return;
            const uint64_t t = ns(o.filled - o.from);
            c->read_ns.fetch_add(t, std::memory_order_relaxed);
            if (!o.failed) {
                c->pulled.fetch_add(o.n, std::memory_order_relaxed);
                c->kept.fetch_add(o.host, std::memory_order_relaxed);
                c->bytes.fetch_add(o.n * r.s.shape.bytes, std::memory_order_relaxed);
                c->in_frame.fetch_add(o.paths.in_frame, std::memory_order_relaxed);
                c->no_frame.fetch_add(o.paths.no_frame, std::memory_order_relaxed);
                c->late.fetch_add(o.paths.late, std::memory_order_relaxed);
                c->unpinned.fetch_add(o.paths.unpinned, std::memory_order_relaxed);
                c->no_place.fetch_add(o.paths.no_place, std::memory_order_relaxed);
                c->landed.fetch_add(o.paths.landed, std::memory_order_relaxed);
            }
            if (r.s.one_row) {
                c->one_pulled.fetch_add(o.n, std::memory_order_relaxed);
                if (!o.failed) c->one_kept.fetch_add(o.host, std::memory_order_relaxed), c->add_ends(r.s.nth, o.n, o.host);
                c->one_read_ns.fetch_add(t, std::memory_order_relaxed);
            }
        };
        bool landed = false;
        // A wave begun beside one that then failed ends as failed too: its pulls count on slots the other's filled.
        if (faulted()) o.failed = true;
        if (!o.failed) {
            try {
                o.host = o.copy->end(o.paths);
                const auto last = [&] { landed = o.landing->finish(w + kPairs, o.n, *xchg_, (half_at(r.seq) + kTicket) * sizeof(uint32_t), told_piece(r.seq), o.paths, count); };
                bool finished = false;
                if (guessed)
                    stage_->meet(*r.s.tier, r.s.tier_layer, r.s.pass, r.s.counts, [&](const uint8_t* frame, size_t there, size_t sent) -> size_t {
                        for (size_t p = 0; p < o.n; ++p)
                            if (w[kPairs + 2 * p + 1] == (kInFrame | uint32_t(r.s.tier->index(frame)))) {
                                o.landing->staged(p, there, sent, w + staged(half_));
                                finished = true, last();
                                return o.landing->from_stage();
                            }
                        return 0;
                    });
                if (!finished) last();
            } catch (const std::exception& e) {
                o.failed = true, blame(e.what());
            }
        }
        if (o.failed) o.copy.reset();
        o.landing.reset();
        if (!o.counted) count();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        // A wave whose copies back have not ended has its ticket written by the copy engine behind them, so the pull that overwrites their slots waits on the device, not the host.
        // A landed wave's comes behind its bytes alone, its copies back having ended before.
        const bool ended = h.backs_ended();
        bool streamed = landed;
        if (!ended && !landed && !o.failed) {
            try {
                streamed = r.s.back->ticket_expert_slots(*xchg_, (half_at(r.seq) + kTicket) * sizeof(uint32_t), r.seq);
            } catch (const std::exception&) {
            }
        }
        // Without a proof the copies landed, the pull must not overwrite their slots: the wave fails, so the device faults and the cache starts empty (raise).
        if (!ended && !streamed && !settle(b_, h.tier)) o.failed = true, blame("the copies back did not end"), h.strand();
        if (o.failed) fail();
        else if (!streamed) ticket(r.seq);
        if (r.s.tier) r.s.tier->refresh();
    }

    Backend& b_;
    const size_t half_;
    BufferPtr xchg_, told_, early_, mem_[3];  // early_: the words of a half's early landings, two halves of Landing::kWords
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
        uint64_t emptied;  // the tier's count of its pool's faults (ExpertTier::empty_pool) when these slots last were emptied
        bool guessed = false;  // its guesses were asked for (guess_for)
        // No slot of the layer holds an expert from here; its list stays as its tier has it, an open lend's included, and the pool's owners and ages go with every layer's.
        // A layer of the pool that has not run yet has its homes mapped by the load, and its slots lose their owners here too, so the `first` of a pool empties every map of it.
        void empty(Backend& b, Buffer& s, bool first) const {
            if (first) {
                const std::vector<uint32_t> none(n_expert, 0);
                for (size_t t = 0; t < pool_layers; ++t) b.write(s, (at - pool_from + t * ExpertSlots::layer_words(n_expert) + 1) * sizeof(uint32_t), none.data(), none.size() * sizeof(uint32_t));
            }
            std::vector<uint32_t> words = fresh;
            if (!alive.expired()) {
                const std::vector<uint32_t> list = tier->list(layer);
                for (size_t i = 0; i < n_expert; ++i) words[list_at + i] = i < list.size() ? list[i] : 0;
            }
            b.write(s, at * sizeof(uint32_t), words.data(), own * sizeof(uint32_t));
            b.write(s, (at + owner_at) * sizeof(uint32_t), fresh.data() + owner_at, pool * sizeof(uint32_t));
        }
    };
    std::vector<State> states_;
    std::unique_ptr<ExpertStage> stage_;
    std::vector<Look> looks_;   // the reader's alone
    Ticket pulled_{};
    uint64_t seq_ = 0;
    bool reads_landed_[2] = {};  // by ring half (reads_landed)
    std::string why_;        // what failed the first wave since the last reset, on the reader, read by raise() with the reader idle
    bool emptying_ = false;  // a fault's writes have not all ended, set with the reader idle: a pool may be half empty
    bool emptied_ = false;  // a fault has emptied the slots of the layers served, so without a tier none counts as full again
    core::JobThreads pool_;
    std::mutex m_;
    std::condition_variable cv_, idle_;
    std::deque<Request> queue_;
    std::vector<Look> asked_;        // for the reader to take into looks_
    Links links_;                    // the reader's, as step_ is
    std::optional<Open> open_[2];    // by ring half, the reader's alone
    bool stop_ = false, busy_ = false;
    std::thread reader_;
};

}  // namespace backend
