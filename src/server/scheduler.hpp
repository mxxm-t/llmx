#pragma once
// The scheduler of docs/SERVER.md: one thread drives the model in rounds over its pass API, each pass carrying ready decoding requests and slices of what other caches lack, and samples each request's logits into its channel.
// Room in the KV pool goes by first admission (make_room, policy core in server/policy.hpp), and a request records how each stretch of its history was computed (RowClass), so a paused request resumes to the logits it gives when never paused.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <condition_variable>
#include <thread>
#include <deque>
#include <filesystem>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/cpus.hpp"
#include "core/host_memory.hpp"
#include "core/job_threads.hpp"
#include "core/notes.hpp"
#include "inference/logprobs.hpp"
#include "inference/reply.hpp"
#include "inference/sampler.hpp"
#include "inference/spec.hpp"
#include "model/runtime.hpp"
#include "model/stage_lanes.hpp"
#include "server/cache.hpp"
#include "server/disk_tier.hpp"
#include "server/image_encoder.hpp"
#include "server/policy.hpp"
#include "server/request.hpp"
#include "server/service_record.hpp"
#include "tokenizer/tokenizer.hpp"

namespace server {

// The queue is full: the request is refused now rather than waiting.
struct QueueFull : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The loop stopped serving after a failure (Scheduler::stop_serving), so no request is taken any more.
struct NotServing : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// A request whose prompt is past what Scheduler::prompt_room gives it.
struct TooLong : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class Scheduler {
public:
    using Moved = Cache::Moved;
    struct Completion {
        uint64_t id;
        size_t prompt, reused, generated;
        Request::Timings timing;
        bool first_token;
        const char* reason;
        const char* error;
        // The callback is synchronous. Read pass and restore counters only if it displays them.
        const Request& details;
        size_t stalls, pauses, taken_back, recomputed;
    };
    using CompletionReport = void (*)(const Completion&) noexcept;

    // The model's context is reserved here for `passes` passes in flight (Model::default_passes when none is given; passes that do not fit run fewer, and stderr says so).
    Scheduler(infer::Model& model, const bpe::Tokenizer& tok, size_t max_seqs, size_t max_queue, size_t passes = 0, bool timed = false,
              size_t host_bytes = 0, infer::spec::Proposer* proposer = nullptr, size_t draft_max = 0, bool priced = true, const DiskOptions& disk = {},
              size_t ctx_size = 0, infer::spec::DraftPolicy::Clock draft_clock = {}, CompletionReport completion = nullptr, bool context_shift = false)
        : model_(model), tok_(tok), max_seqs_(max_seqs), ubatch_(model.prefill_batch()), max_queue_(max_queue), limit_(request_limit(model, ctx_size)), context_shift_(context_shift), timed_(timed), host_cap_(host_bytes),
          completion_(completion),
          wait_bound_(std::chrono::duration_cast<Clock::duration>(disk.wait ? *disk.wait : std::chrono::milliseconds(kWaitBound))), read_wait_(disk.read_wait), recompute_row_ms_(disk.recompute_row_ms),
          proposer_(draft_max ? proposer : nullptr), draft_max_(proposer ? draft_max : 0), verify_rows_(model.holds_rows() ? std::min((size_t)model.ubatch(), infer::spec::kVerifyRows) : infer::spec::kVerifyRows), pass_drafts_(std::min(draft_max_, (model.mark_rows() ? std::min(model.mark_rows(), verify_rows_) : verify_rows_) - 1)), draft_rows_(draft_rows(max_seqs, pass_drafts_)), priced_(priced), policy_(priced, std::move(draft_clock)), pools_(pools_of(model)),
          samplers_(std::min<size_t>(kSamplers, (size_t)core::automatic_threads() - 1)) {
        record_.on_slice = [this](size_t start, size_t rows, const std::vector<double>& busy, size_t prefill) {
            return model_.observe_slice(start, rows, busy, prefill);
        };
        record_.on_calibrate = [this](const std::vector<std::pair<size_t, size_t>>& slices, double wall_ms, const std::vector<double>& finish) {
            model_.calibrate_slices(slices, wall_ms, finish);
        };
        if (model_.keeps_state() && max_seqs_ > model_.state_slots())
            throw std::logic_error("server: " + std::to_string(max_seqs_) + " requests at once need as many recurrent state slots, and the model holds " +
                                   std::to_string(model_.state_slots()));
        size_t p = passes ? passes : model_.default_passes();
        if (p > 1 && !model_.pipelined() && !(p == 2 && model_.lets_in()))
            throw std::runtime_error("server: " + std::to_string(p) + " passes in flight need a layer split over several devices, each running its layers whole; this placement runs one at a time");
        passes_ = p;
        // One stage that feeds keeps a second slot, for a decode pass fed its ids on the device behind the one in flight (docs/SERVER.md, Fed decode).
        feeds_ = model_.feeds() && !model_.stage_on_host(0);
        if (!passes && p == 1 && feeds_) p = 2;
        // A pass carries at most draft_rows draft rows beside a row a decoding request and a ubatch of prompt rows, each draft row wanting its logits.
        const size_t drafts = draft_rows_;
        for (;; --p) {
            logit_rows_ = logit_rows(p, logits_a_pass(max_seqs_, pass_drafts_));
            try {
                // Above one pass in flight the replies' passes get a scratch set of their own, so a stage records one between the groups of a chunk's (docs/SERVER.md, The round).
                model_.reserve_passes(ctx_, p, ubatch_ + max_seqs_ + drafts, logit_rows_.size, p > 1 ? max_seqs_ + drafts : 0);
                break;
            } catch (const std::logic_error&) {
                throw;
            } catch (const std::exception& e) {
                if (p == 1) throw;
                core::note("server: %zu passes in flight do not fit (%s); running %zu", p, e.what(), p - 1);
            }
        }
        slots_.resize(p);
        passes_ = std::min(passes_, p);
        ctx_.freed = [this] {
            freed_ = true;
            wake();
        };
        // A chain on the head stage's thread and a mark's rerun on the state stages' threads take the model's context, and the chain the drafter's buffers, as taken now (Model::reserve_drafting).
        model_.reserve_drafting();
        // A stage that passes share gets a thread of its own, so the round goes on to the other stages while it records and a reply waits there for a chunk's groups, not its whole stage (docs/SERVER.md, the round).
        recorders_.resize(model_.stage_count());
        plain_.resize(recorders_.size());
        for (size_t s = 0; s < recorders_.size(); ++s) {
            plain_[s] = stage_threaded(passes_, s, model_.stage_grouped(s), model_.pipelined() || model_.lets_in(), model_.stage_on_host(s), model_.stage_reads(s), model_.holds_rows());
            if (!plain_[s]) continue;
            locks_.push_back(std::make_unique<std::mutex>());
            recorders_[s] = std::make_unique<Recorder>(*locks_.back(), lanes_.add(s, *locks_.back()));
            // The lane is given its record, not the place it is kept: a scheduler destroyed before the thread first runs is emptying that place.
            Recorder* rec = recorders_[s].get();
            infer::StageLanes::Policy policy;
            policy.ready = [rec] { return rec->pass.posted || rec->urgent.posted || !rec->items.empty(); };
            // Items go first: each was queued before any pass formed after it, and touches no pass formed before it; a replies' pass posted urgent to an idle thread records as any other.
            policy.step = [this, rec, s](std::unique_lock<std::mutex>& lk) {
                if (!rec->items.empty()) run_item(*rec, lk);
                else if (rec->pass.posted) record(*rec, s, lk, false);
                else record(*rec, s, lk, true);
            };
            lanes_.start(s, std::move(policy));
        }
        // A history settling waits for its parts on the stages' threads as a hold waits for them (wake).
        model_.on_stage_wait([this](bool waiting) {
            if (waiting) {
                ++quieting_;
                ++stage_waits_;
            } else {
                --quieting_;
            }
        });
        // A job reads the next turn's ids at one extent for every extent that turn's prompt can have, so only where rows are one class from there up to the limit.
        const size_t limit = token_limit();
        steady_from_ = limit;
        while (steady_from_ > 2 && model_.row_class(steady_from_ - 1) == model_.row_class(limit)) --steady_from_;
        // The cache's copies go to the stages' threads as items of no request, each reporting to its copy (Model::copy_out).
        cache_.on_defer([this](infer::Model::StageItem it) { defer_item(nullptr, std::move(it)); });
        cache_.on_lost([this] { return model_.rows_lost(ctx_) != infer::Lost::none; });
        cache_.open_disk(disk, [this] { cv_.notify_all(); });
    }

    // Tokens one request may hold, prompt and reply together, the one figure admission, the cut, jobs and the host tier read: the smallest of what the caller asks (`asked`, 0 for none) and the positions the model covers.
    static size_t request_limit(const infer::Model& model, size_t asked) {
        const size_t limit = model.positions();
        return asked ? std::min(asked, limit) : limit;
    }
    size_t token_limit() const { return limit_; }

    // The part of what a request may hold that a reply without a cap is given room for under --context-overflow shift: an eighth.
    // With cuts of half the limit (kCutTo) a conversation then runs from about three eighths of the limit to seven between two cuts, so a cut reads three eighths again to buy half; a fraction, so it is the same at any context.
    static constexpr size_t kReplyRoom = 8;
    // The rows a prompt may take: all but one of what a request may hold, or under --context-overflow shift, whose cut needs a reply's room, that less the tokens it asks for or, where it names none, less an eighth.
    // The one rule of what fits: a route cuts a prompt to it (Api::fit) and submit refuses a prompt past it.
    size_t prompt_room(const SampleParams& params) const {
        const size_t limit = token_limit();
        const size_t reply = !context_shift_ ? 1 : params.until_limit ? std::max<size_t>(1, limit / kReplyRoom) : (size_t)std::max(params.max_tokens, 0);
        return limit > reply ? limit - reply : 0;
    }
    // Why a prompt of `n` tokens does not fit beside its reply, with its numbers.
    std::string too_long(size_t n, const SampleParams& params) const {
        const size_t limit = token_limit();
        if (!context_shift_) return "the prompt is " + std::to_string(n) + " tokens and leaves no room for a reply, of the " + std::to_string(limit) + " a request may hold";
        if (!params.until_limit)
            return "the prompt is " + std::to_string(n) + " tokens and asks for " + std::to_string(params.max_tokens) + " more, and a request may hold " + std::to_string(limit);
        return "the prompt is " + std::to_string(n) + " tokens and leaves " + std::to_string(limit > n ? limit - n : 0) + " for its reply, fewer than the " + std::to_string(limit - prompt_room(params)) +
               " a request without max_tokens is given, of the " + std::to_string(limit) + " a request may hold";
    }

    // A prompt's images (docs/VISION.md, section 5): its runs in prompt order with their digests and, where the caller has them, their rows, and what gives an image's rows where a sequence reads them, which the scheduler's thread calls.
    struct Images {
        std::vector<infer::MediaRun> runs;
        std::function<ImageSteps(size_t)> encode;
    };

    // A request on its way to submit, from when its connection had read it (`received`) until this goes: an idle server's first pass waits for those received before its own prompt was submitted (gather).
    class Coming {
    public:
        Coming(Scheduler& s, Request::Clock::time_point received) : s_(s) {
            std::lock_guard<std::mutex> lk(s_.m_);
            at_ = s_.coming_.insert(received);
        }
        Coming(const Coming&) = delete;
        Coming& operator=(const Coming&) = delete;
        ~Coming() {
            {
                std::lock_guard<std::mutex> lk(s_.m_);
                s_.coming_.erase(at_);
            }
            s_.cv_.notify_all();
        }

    private:
        Scheduler& s_;
        std::multiset<Request::Clock::time_point>::iterator at_;
    };

    // Queue a request; the handle's channel delivers its tokens.
    // A prompt that leaves its reply no room is refused here, before it waits (prompt_room), and so is a request arriving at a full queue; a reply's max_tokens is at most the room its prompt leaves.
    std::shared_ptr<Request> submit(std::vector<uint32_t> prompt, SampleParams params, size_t stable = std::numeric_limits<size_t>::max(), size_t message = 0,
                                    Request::Clock::time_point received = Request::Clock::now(), std::vector<uint32_t> cut = {}, Images images = {}, MessageSpans spans = {}) {
        auto r = make(std::move(prompt), std::move(params), stable, message, received, std::move(cut), std::move(images), std::move(spans));
        {
            std::lock_guard<std::mutex> lk(m_);
            if (queue_.size() >= max_queue_)
                throw QueueFull("server: the queue holds " + std::to_string(max_queue_) + " requests; try again later");
            r->line_ = ++lines_;
            enqueue(r);
        }
        cv_.notify_all();
        return r;
    }

    // An uncapped reply that reached what a request may hold, continued under --context-overflow shift on `prompt`, the history the route's cut kept (docs/SERVER.md, A reply that reaches the context).
    // The continuation takes `from`'s settings, id and place in line, so a full queue never refuses a reply partway, and its stop texts read on across the shift from the end of `from`'s text.
    std::shared_ptr<Request> carry_on(const Request& from, std::vector<uint32_t> prompt, size_t stable, size_t message, Request::Clock::time_point received, std::vector<uint32_t> cut,
                                      Images images, MessageSpans spans) {
        if (!from.params_.until_limit) throw std::logic_error("server: only an uncapped reply reaches what a request may hold");
        auto r = make(std::move(prompt), from.params_, stable, message, received, std::move(cut), std::move(images), std::move(spans));
        r->reply_.emplace(tok_, r->params_, from.reply_->tail());
        {
            std::lock_guard<std::mutex> lk(m_);
            r->line_ = from.line_;
            r->id_ = from.id_;
            enqueue(r);
        }
        cv_.notify_all();
        return r;
    }

    // Whether follow reads anything: rows of one class from some extent up to the limit, and on a model that keeps a state, checkpoint slots to keep it in.
    bool follows() const { return steady_from_ < token_limit() && (!model_.keeps_state() || model_.checkpoint_slots()); }

    // The ids the conversation's next turn begins with after request r's reply (docs/SPECULATIVE.md, section 2, Idle re-prefill): those known while the reply is written, `whole` once it has ended, none where there is no next turn.
    // A job reads them on a fork of r's history as prompt rows of the class every longer prompt takes, to their last whole block, and keeps them as a donor; ids shorter than where that class begins are not read.
    void follow(const std::shared_ptr<Request>& r, std::vector<uint32_t> ids, bool whole) {
        const size_t bt = model_.kv_block_tokens();
        ids.resize(std::min(ids.size(), token_limit() - 1) / bt * bt);
        if (!follows() || ids.size() < steady_from_) ids.clear();
        if (ids.empty() && !whole) return;
        {
            std::lock_guard<std::mutex> lk(m_);
            cache_.follow(r, std::move(ids), whole);
            ++arrivals_;
        }
        cv_.notify_all();
    }

    // What a timed scheduler measured (docs/SERVER.md, health), totals in milliseconds: its rounds, the thread's time in them by what it did and where it was held, and each stage's device time over the span its readings cover.
    // A stage's device time comes from timestamps on a device and from the thread's own time on the host, whose stages compute as they are recorded.
    struct Timing {
        uint64_t rounds = 0;
        double round_ms = 0, recording_ms = 0, relaying_ms = 0, sampling_ms = 0, assembly_ms = 0;
        double drafting_ms = 0, settling_ms = 0;   // the drafters' chains as completed work, which the thread waits for, and the verifies' retracts as it records them
        double receive_wait_ms = 0, staging_wait_ms = 0, open_wait_ms = 0, logits_wait_ms = 0;
        std::vector<double> stage_ms;
        double span_ms = 0;
        size_t rows = 0;
    };

    struct RequestView {
        uint64_t id = 0, prefilled_tokens = 0, published_tokens = 0, elapsed_ms = 0;
        size_t prompt_tokens = 0, reused_tokens = 0;
        const char* phase = "queued";
        // In phase "encode": its image's place among the request's (from 1) and rows, the pieces run of the encode's and the time since it began, 0 of 0 in 0 ms while another image holds the encoder.
        size_t image_index = 0, image_count = 0, image_rows = 0, pieces_done = 0, pieces_total = 0;
        uint64_t image_elapsed_ms = 0;
        // Its wait for admission (so far, while it waits), its time from reading to the first token (0 before it) and its mean gap between tokens since.
        uint64_t queued_ms = 0, first_token_ms = 0;
        double inter_token_ms = 0;
        // Its steps as a reply, those that verified drafts, and the drafts they fed and kept.
        uint64_t steps = 0, verifies = 0, drafted = 0, kept = 0;
    };
    struct LiveRequests {
        static constexpr size_t limit = 64;
        uint64_t sample_elapsed_ms = 0;
        uint64_t prefilled_tokens = 0, published_tokens = 0;
        size_t total = 0, count = 0;
        std::array<RequestView, limit> items{};
    };
    struct Stats {
        size_t active = 0, queued = 0, donors = 0, prefix_hits = 0, prefix_tokens = 0, pauses = 0;
        size_t paused = 0;       // requests paused now, waiting to resume
        size_t stalls = 0;       // passes a request sat out, unable to grow
        size_t waits = 0;        // of those, the ones whose room waited on a request in flight
        size_t recomputed = 0;   // rows resumes computed again
        size_t taken_back = 0;   // resumes that took their own donor back whole
        size_t checkpoints = 0;  // states kept as checkpoints now, on a model whose layers keep one
        size_t passes = 0, in_flight = 0;   // the passes the context keeps in flight at most, and those in flight now
        size_t samplers = 0;                // the threads that sample beside the scheduler thread
        std::vector<size_t> reserved, donor_blocks;   // per cache pool, the blocks the ledger holds reserved and those the donors hold, those being streamed in among them
        bool timed = false;
        Timing timing;   // a timed scheduler's, as of its last round
        size_t reprefills = 0;         // jobs that kept a reply's next turn as a donor
        size_t jobs = 0, job_rows_left = 0;   // jobs running or waiting to start now, and the ids they have yet to read
        size_t room_waits = 0, room_wait_timeouts = 0;   // admissions that waited for a donor's write to disk or for room for a restore, and those that reached their bound
        double room_wait_ms = 0, room_wait_longest_ms = 0;
        size_t reprefill_rows = 0;     // rows jobs read
        size_t reprefill_cancels = 0;  // jobs that gave way to a request at a pass boundary
        size_t reprefill_handed = 0;   // jobs whose rows a waiting request took over, the job's history made a donor for it
        size_t host_donors = 0, host_bytes = 0;   // donors held in host memory now, and their bytes
        size_t host_hits = 0;                     // donors promoted from host memory for a request
        size_t host_allocated = 0, host_yielded = 0;   // bytes of host slabs alive, held or idle, and bytes of idle slabs given back to a host short of memory
        size_t host_bytes_moved = 0;              // bytes copied between the devices and host memory, both ways
        size_t boundaries = 0, boundary_hits = 0; // message boundaries' states held in host memory now, and the requests that forked one
        size_t reuse_scans = 0;        // holders the reuse question compared token by token rather than by their blocks' hashes or a pair's remembered length (Cache::served)
        size_t reuse_misses = 0;       // first admissions of a long prompt that reused under half of it (Cache, kMissTokens), the last one's numbers beside
        ReuseMiss last_miss{};
        size_t disk_entries = 0, disk_errors = 0; // files on disk now, and writes and reads that failed
        size_t disk_states = 0;                   // those of them that are states, the rest being segments
        size_t disk_hits = 0, disk_waits = 0;     // entries read back for a request, and requests that waited for a read
        size_t disk_wait_timeouts = 0;            // of those waits, the ones that reached their bound, the request computing what the read would have given
        size_t disk_unproved = 0;                 // another build's files on disk now, not yet proved this build's (--disk-cache-adopt proved)
        size_t disk_proved = 0, disk_disproved = 0;   // such files proofs made this build's, and those deleted with a build one of whose entries failed its proof
        size_t disk_refused = 0;                  // reads of a history on disk not started for want of host room or memory, the request reading its prompt
        size_t disk_refused_dirs = 0;             // kept directories of another identity the start did not adopt, kept until their age limit
        std::array<size_t, (size_t)Move::count> moves{};   // the cache's moves since start, by kind (moved)
        size_t reprefill_released = 0;            // rows jobs had read and released as they gave way
        size_t uncopyable = 0;                    // donors holding a block whose checkpoint no copy can take (copy_length 0), counted as they are made
        size_t lost_before_written = 0, disk_capped = 0;   // beside a disk tier, histories and boundaries' states released while no file held them (lost), and entries deleted for the disk's cap
        uint64_t disk_bytes_read = 0;             // their bytes
        double disk_wait_ms = 0;                  // the time requests waited for reads
        // Each read and promotion once, where Request::Restore attributes them to requests: counts, and each part's sum and largest (docs/SERVER.md, What a restore cost).
        using RestoreTotals = server::RestoreTotals;
        RestoreTotals restore{};
        size_t disk_in_flight = 0;                // the write and the reads the disk tier has in flight now
        bool disk_ready = false;                  // the disk tier's store made, once the model file's digest is known
        DiskTier::Start disk_digest{"off", {}, "off"};   // the tier's digest and adoption (DiskTier::Start), `off` without a tier
        uint64_t disk_bytes = 0, disk_bytes_written = 0;   // their files' bytes, and every finished write's
        bool disk_writing = false;                // a disk tier that has not stopped writing
        std::vector<size_t> drafted{}, kept{};    // by draft position, the drafts verifies fed and those they kept
        std::vector<size_t> own_drafted{}, own_kept{};   // those of them requests' own histories gave ahead of the proposer (spec::lookup_first)
        std::vector<infer::spec::Acceptance> by_source{};   // the proposer's acceptance, then the history drafts' by match bucket, as the server prices drafts with them
        size_t draft_failures = 0;                // drafts that threw, each costing its pass the drafts and no request
        size_t holds = 0;                         // times the scheduler's thread stopped every stage's recorder to work on their devices itself (quiet, Held)
        size_t stage_waits = 0;                   // times the scheduler's thread waited for work it had queued on a stage's thread (Model::on_stage_wait)
        size_t paces = 0, idle_paces = 0;         // a chunk's stage paced before its next layer group, and those that found its devices dry (Model::pacing)
        double queued_mean = 0;                   // the groups those paces kept queued, on average, and the most (Model::pacing)
        size_t queued_max = 0;
        size_t job_stops = 0, job_stop_rows = 0;       // jobs' passes ended early for a request that waited, and their rows, read again
        size_t prompt_stops = 0, prompt_stop_rows = 0;   // the same of prompts' passes, ended for prompts that are read with them
        size_t urgent_taken = 0, urgent_refused = 0;   // replies' passes recorded between two groups of a paced chunk, and those a recording stage turned away for a later round
        size_t yields = 0, kv_tokens = 0, kv_donor_tokens = 0;   // pauses that gave the pool's edge to a paused request (Growth::yields), and the pool's reserved blocks as tokens, each the largest over the pools: the running requests' part, and the donors'
        size_t turns_without_memory = 0;          // turns at the pool's edge kept because the host had no memory for the copy the history would leave (host_room)
        uint64_t finished = 0, prompt_tokens = 0, generated_tokens = 0;   // since start, the clients' requests that were admitted and ended, and their prompt and generated tokens
        uint64_t prefilled_tokens = 0, published_tokens = 0;   // client prompt rows retired and output tokens published, including requests still running
        uint64_t host_limit = 0, disk_limit = 0;  // the host tier's and the disk tier's byte caps, 0 for a tier that is off
        uint64_t prompt_passes = 0;               // since start, the passes that carried a request's prompt rows
        // Since start, the rows drawn as plain argmax (Scheduler::device_pick), those of them drawn from the output device's id, and those read whole for an id the draw cannot take (infer::argmax_drawn).
        uint64_t argmax_rows = 0, argmax_ids = 0, argmax_reads = 0;
        uint64_t fed = 0;                         // since start, the passes whose ids the pass before gave on the device (docs/SERVER.md, Fed decode)
        uint64_t continued = 0;                   // since start, those formed while the same prompt's pass before them was in flight (Scheduler::continues)
        // Since start, the passes formed while replies and prompt work both waited (docs/SERVER.md, The service rule): of replies alone, of one prompt's chunk alone, and of both kinds or two prompts, which on a split the rule never forms.
        uint64_t rule_replies = 0, rule_chunks = 0, rule_mixed = 0;
        uint64_t rule_jobs = 0;   // passes of a job's rows alone, which form only with no reply and no client prompt
        LiveRequests live{};
        ServiceRecord::Snapshot service{};        // the service record (docs/SERVER.md, The price table)
    };
    Stats stats() const {
        // The service record is copied under its own lock alone, before the scheduler's, so a health poll never holds the round.
        ServiceRecord::Snapshot service = record_.snapshot();
        std::lock_guard<std::mutex> lk(m_);
        Stats s{active_count_.load(), queue_.size(), 0, 0, 0, (size_t)pauses_, paused_count_.load(), stalls_, waits_, recomputed_, 0, checkpoints_.load(), slots_.size(), in_flight_.load(), samplers_.threads(), {}, {},
                timed_, timing_};
        cache_.fill(s);
        for (size_t p = 0; p < s.reserved.size(); ++p) {
            const size_t held = p < s.donor_blocks.size() ? s.donor_blocks[p] : 0;
            s.kv_tokens = std::max(s.kv_tokens, (s.reserved[p] - held) * pools_.block_tokens[p]);
            s.kv_donor_tokens = std::max(s.kv_donor_tokens, held * pools_.block_tokens[p]);
        }
        s.finished = finished_.load();
        s.prompt_passes = prompt_passes_.load();
        s.argmax_rows = argmax_rows_.load();
        s.argmax_ids = argmax_ids_.load();
        s.argmax_reads = argmax_reads_.load();
        s.fed = fed_.load();
        s.continued = continued_.load();
        s.rule_replies = rule_replies_.load();
        s.rule_chunks = rule_chunks_.load();
        s.rule_mixed = rule_mixed_.load();
        s.rule_jobs = rule_jobs_.load();
        s.prompt_tokens = prompt_total_.load();
        s.generated_tokens = generated_total_.load();
        s.prefilled_tokens = prefilled_total_.load();
        s.published_tokens = published_total_.load();
        s.draft_failures = draft_failures_.load();
        s.holds = holds_.load();
        s.stage_waits = stage_waits_.load();
        const auto pacing = model_.pacing();
        s.paces = pacing.paces;
        s.idle_paces = pacing.idle;
        s.queued_mean = pacing.paces ? (double)pacing.queued / (double)pacing.paces : 0.0;
        s.queued_max = pacing.most_queued;
        s.urgent_taken = urgent_taken_.load();
        s.urgent_refused = urgent_refused_.load();
        s.job_stops = job_stops_.load();
        s.job_stop_rows = job_stop_rows_.load();
        s.prompt_stops = prompt_stops_.load();
        s.prompt_stop_rows = prompt_stop_rows_.load();
        s.yields = yields_.load();
        s.turns_without_memory = turns_without_memory_.load();
        s.host_limit = host_cap_;
        // Every source's by position, and the requests' own histories' apart.
        tally_.tally(infer::spec::Source::lookup, s.own_drafted, s.own_kept);
        tally_.tally(infer::spec::Source::proposer, s.drafted, s.kept);
        s.by_source.assign({tally_.proposer, tally_.lookup[0], tally_.lookup[1], tally_.lookup[2], tally_.lookup[3]});
        if (s.drafted.size() < s.own_drafted.size()) s.drafted.resize(s.own_drafted.size()), s.kept.resize(s.own_drafted.size());
        for (size_t i = 0; i < s.own_drafted.size(); ++i) s.drafted[i] += s.own_drafted[i], s.kept[i] += s.own_kept[i];
        s.live = live_;
        live_requested_ = true;
        s.service = std::move(service);
        return s;
    }

    // The loop, in the caller's thread, until stop(): rounds over the model's pass API with up to slots_.size() passes in flight (docs/SERVER.md, the round).
    // The only thread that calls the model; a throw that ends the loop ends here, and `failure` then says why.
    void run() {
        try {
            rounds();
        } catch (const std::exception& e) {
            stop_serving(e.what());
        }
    }
private:
    void rounds() {
        if (stage_ms) record_.priced = stage_ms;
        record_.to_end = !model_.pipelined() && model_.stage_count() > 1;
        std::vector<std::shared_ptr<Request>>& active = active_;
        active.reserve(max_seqs_);   // so a request's place in it takes no memory (Cache::seated)
        // Destroyed after the lock below, also where its block is left by the stop or a throw: the idle growth's slabs are made outside the lock (Cache::run_growth).
        struct Growth {
            Cache& cache;
            ~Growth() {
                try {
                    cache.run_growth();
                } catch (...) {}
            }
        };
        // One round; false once the server stops.
        const auto round = [&] {
            {
                const Growth growth{cache_};
                std::unique_lock<std::mutex> lk(m_);
                cache_.note_room(active);
                if (live_requested_ || (live_.total && !active_count_.load() && queue_.empty() && paused_.empty())) snapshot_requests(active);
                // A pass being recorded gives the round nothing to do until its recorder is done, which wakes it.
                const auto due = [&] {
                    return stopping_ || ended() || acting() || (warm_ended_ && active.empty() && !flying()) || Cache::ready(queue_) || Cache::ready(paused_) || cache_.due(active.size() < max_seqs_) ||
                           std::any_of(active.begin(), active.end(), [&](const std::shared_ptr<Request>& r) { return working(*r) && !(room_awaited_ && r->stalled_) && !cache_.encoder().waits(r.get()) && !(r->job_ && replying(active)) && (!r->seq_.in_flight() || continues(*r)); });
                };
                // Under --disk-cache-keep a server with nothing to do for kDiskIdle writes ahead (disk_round), and the loop wakes for it.
                cache_.idle_moment(!active.empty() || flying() || !queue_.empty() || !paused_.empty());
                const auto bound = soonest(cache_.next_disk_bound(lines()), cache_.encoder().bound());
                // With nothing to do the host tier's slabs are taken ahead, a step at a time, so a copy made later allocates none (grow_host).
                const bool ahead = !stopping_ && active.empty() && !flying() && queue_.empty() && paused_.empty() && cache_.grow_ahead();
                // A pass after an idle server's wait took its own time, not the wait.
                if (active.empty() && !flying()) retirement_.any = false;
                if (!ahead && bound) cv_.wait_until(lk, *bound, due);
                else if (!ahead) cv_.wait(lk, due);
                if (active.empty() && !flying() && model_.holds_rows()) gather(lk);
                if (stopping_) return false;
                if (warm_ended_ && active.empty() && !flying()) forget_warm_up();
                seen_ = arrivals_;
                cache_.host_pressure();
                cache_.write_turn(write_turn(active));
                cache_.disk_round(active, lines());
                // A waiting request whose client left ends wherever it waits, queued or paused, not only once admission reaches it, which may be after every active request has finished.
                for (auto* waiting : {&queue_, &paused_})
                    for (auto it = waiting->begin(); it != waiting->end();) it = (*it)->cancel_.load() ? leave(*waiting, it) : it + 1;
            }
            const Clock::time_point round_start = timed_ ? Clock::now() : Clock::time_point{};
            acted_ = false;
            encoded_ = false;
            freed_ = false;
            at_ = At::collecting;
            collect(active);
            at_ = At::round;
            cache_.copies_retired();
            // Stages on the host compute as they are recorded, so they wait until every device stage of the round is on its way.
            std::vector<std::pair<size_t, size_t>> host;
            formed_before_ = formed_;
            const std::vector<Flight> in_flight = flights();
            if (on_flights) on_flights(in_flight);
            const Steps steps = round_steps(in_flight, model_.stage_count());
            for (const auto& a : steps.advance) {
                // A failure abandons a continued prompt's other slices, which this round's steps may still name.
                if (!slots_[a.first].live || slots_[a.first].stopping || slots_[a.first].ran != a.second) continue;
                if (model_.stage_on_host(a.second)) host.push_back(a);
                else advance(active, a.first, a.second);
            }
            for (const size_t k : steps.retire)
                if (slots_[k].live && !slots_[k].stopping) retire(active, k);
            end_decided(active);
            cache_.complete_jobs(active, lines());
            // Cancelled requests leave before the next pass, and a request in flight once its pass has retired.
            for (size_t i = 0; i < active.size();) {
                if (active[i]->cancel_.load() && !active[i]->seq_.in_flight() && !active[i]->seq_.landing()) finish(active, i, "cancel");
                else ++i;
            }
            // A sum that gave up or an expert cache that faulted since the last round leaves no row in flight to trust; a request whose reply was already drawn has ended above.
            // The last slice of a cancelled request may still be queued, so a request admitted beside it ends too where that slice loses its rows.
            if (const infer::Lost why = model_.rows_lost(ctx_); why != infer::Lost::none) recover(active, why);
            // Room is made and passes formed only in a free slot; a request in flight is never paused, parked or given room.
            if (free_slot() < slots_.size()) {
                const Clock::time_point room_start = timed_ ? Clock::now() : Clock::time_point{};
                formed_stages_ms_ = 0;
                formed_chains_ms_ = 0;
                // A job gives way at this pass boundary to a waiting request that needs its seat or room, and after growth to one that could not grow; it runs again once nothing waits.
                std::shared_ptr<Request> waiter;
                {
                    std::lock_guard<std::mutex> lk(m_);
                    if (!paused_.empty() && !cache_.admits(*paused_.front(), active.size(), active)) waiter = paused_.front();
                    else if (!queue_.empty() && !cache_.admits(*queue_.front(), active.size(), active)) waiter = queue_.front();
                }
                if (waiter) {
                    stop_passes(active, true);
                    cache_.hand_jobs(active, lines());
                    cache_.yield_jobs(active, lines(), waiter);
                }
                // Growth steps that fall due take their room before anything is admitted, so a request admitted now never holds what an older request's step needs in this pass.
                grow(active);
                // A request that could not grow makes the jobs give way and takes its step from what they held, in this round: with no other request ready, a round later nothing would be in flight.
                // Where no plan gave the room, not even one that waits for a pass to retire, a queued request's read stops too.
                if (std::any_of(active.begin(), active.end(), [](const std::shared_ptr<Request>& r) { return r->stalled_; }) && cache_.yield_jobs(active, lines(), nullptr, short_)) grow(active, true);
                stalled_now_ = std::any_of(active.begin(), active.end(), [](const std::shared_ptr<Request>& r) { return r->stalled_; });
                jobs_yield_ = waiter || stalled_now_ || replying(active);
                {
                    std::lock_guard<std::mutex> lk(m_);
                    // Room goes by first admission: nothing resumes or is admitted while a request that could not grow sits out the pass, paused requests resume oldest first, and new requests come in queue order once none is paused.
                    // A client can leave after the sweep, while the requests before its own are admitted; its request ends here, before any donor gives blocks up for it or it forks one.
                    const bool stalled = std::any_of(active.begin(), active.end(), [](const std::shared_ptr<Request>& r) { return r->stalled_; });
                    // A request whose history is being read from disk keeps its place, and those behind it that fit pass it (docs/design/DISK-TIER.md, Restore); one submitted since the round began is looked for first.
                    cache_.prefetch(active, lines());
                    using Waiting = std::deque<std::shared_ptr<Request>>;
                    if (!stalled) {
                        const auto waiting = cache_.pin_waiting(active, paused_, queue_);
                        admit_waiting(paused_, queue_, [&] { return active.size() < max_seqs_; },
                                      [&](Waiting& q, size_t i) {
                                          if (!q[i]->cancel_.load()) return false;
                                          leave(q, q.begin() + (std::ptrdiff_t)i);
                                          return true;
                                      },
                                      [&](const std::shared_ptr<Request>& r) { return cache_.reading(lines(), *r); },
                                      [&](const std::shared_ptr<Request>& r) {
                                          if (!cache_.enter(r, active)) return false;
                                          if (r->finish_pending_.empty() && (flying() || active.size() > 1)) prefetch_prompt_lookups(*r, r->seq_.length());
                                          return true;
                                      },
                                      [](const std::shared_ptr<Request>& r) { return r->line_; });
                    }
                    active_count_.store(requests(active));
                    paused_count_.store(paused_.size());
                }
                // One whose admission threw may lack its row classes, so it ends before anything below reads it.
                end_decided(active);
                for (size_t i = 0; i < active.size(); ++i)
                    if (active[i]->proof_ && !active[i]->seq_.in_flight()) cache_.prove(lines(), *active[i]);
                cache_.follow_up(active, lines());
                cache_.complete_jobs(active, lines());
                cache_.count_jobs(active);
                {
                    at_ = At::forming;
                    // A pass is formed when its first stage can be recorded, so it takes the requests ready then and not those of a stage's time before.
                    // Before a pass is formed, so a short prompt does not join a job's.
                    stop_passes(active, false);
                    if (const auto [pass, ask, choice] = std::exchange(chosen_, {}); !ask.behind.empty()) on_enter(pass, ask, choice);
                    if (!stopping()) {
                        form_round(active, host);
                        form_fed(active);
                    }
                    // A request in flight outside a pass, its chain on the head stage's thread, comes back when the chain reports.
                    const bool nothing = !flying() && chains_.empty() && !encoded_;
                    const auto left = std::find_if(active.begin(), active.end(), [](const std::shared_ptr<Request>& r) { return !r->job_ && !r->stalled_ && !r->seq_.in_flight() && r->finish_pending_.empty() && Cache::image_stop(*r) > r->seq_.length(); });
                    if (nothing && left != active.end()) throw std::logic_error("server: a round with active requests formed an empty pass: " + left_out(active, **left, requests(active)));
                    await_room(active, nothing && stalled_now_);
                    at_ = At::round;
                }
                checkpoints_.store(model_.checkpoint_slots() - model_.checkpoints_free());
                if (timed_) round_.assembly_ms += ms_since(room_start) - formed_stages_ms_ - formed_chains_ms_;
            }
            // A failure may have emptied a deferred stage's slot and a new pass taken it, which the stage is not for, or this round may have asked the pass to end, which take_back may undo.
            for (const auto& a : host)
                if (slots_[a.first].live && !slots_[a.first].stopping && slots_[a.first].ran == a.second && (!a.second || slots_[a.first].formed <= formed_before_)) advance(active, a.first, a.second);
            in_flight_.store(flights_live());
            apart_to_come_.store(apart_to_come(active));
            if (timed_) end_round(round_start);
            // A round that could do nothing while a stage records waits for what could give it something: a recorder done, a request or a reply to follow arriving, the disk tier, or the disk tier's next bound.
            // A cancellation does not wake it: a request whose client left ends at the next round, within a stage's time, as when a stage held this thread.
            if (!acted_ && recording()) {
                std::unique_lock<std::mutex> lk(m_);
                const auto woken = [&] { return ended() || freed_ || stopping_ || cache_.woken() || arrivals_ != seen_; };
                const auto bound = soonest(cache_.next_disk_bound(lines()), cache_.encoder().bound());
                if (bound) cv_.wait_until(lk, *bound, woken);
                else cv_.wait(lk, woken);
            }
            return true;
        };
        for (bool serving = true; serving;) {
            try {
                serving = round();
                failed_rounds_ = 0;
            } catch (const std::exception& e) {
                round_failed(active, e);
            }
        }
        abort_all();
        // Under --disk-cache-keep every active job and request is parked at its checkpoint before anything is released: one that took its conversation's donor over is the only holder of those rows, which the flush then writes.
        // A request keeps its earlier turns' rows so, a hybrid one its prompt's whole blocks; its partial reply is not kept, and it ends cancelled.
        const bool keeps = cache_.keeps();
        while (keeps && !active.empty()) {
            const auto r = active.back();
            const size_t rows = r->seq_.length();
            const char* why = "";
            const uint64_t id = cache_.park(active, lines(), active.size() - 1, r->job_ ? r->prompt_ : history(*r), 0, &why);
            active_count_.store(requests(active));
            r->finished_ = true;
            if (id) core::note("server: cache: a %s holding %zu rows parked at the stop for the next server", r->job_ ? "job" : "request", rows);
            else core::note("server: cache: a %s holding %zu rows released at the stop, %s", r->job_ ? "job" : "request", rows, why);
            if (!r->job_) r->end("cancel");
        }
        for (auto& r : active) {
            if (r->job_) core::note("server: cache: a job holding %zu rows released at the stop", r->seq_.length());
            cache_.release(*r, active);
            r->end("cancel");
        }
        cache_.stop(active, lines(), cv_);
        std::lock_guard<std::mutex> lk(m_);
        for (auto* waiting : {&queue_, &paused_}) {
            for (auto& r : *waiting) r->end("cancel");
            waiting->clear();
        }
        live_.count = live_.total = 0;
        active_count_.store(0);
        paused_count_.store(0);
        in_flight_.store(0);
    }

public:
    // The model's cache pools, the scheduler's and the cache's alike.
    static Pools pools_of(const infer::Model& model) {
        Pools p;
        for (size_t s = 0; s < model.kv_pools(); ++s) {
            p.blocks.push_back(model.kv_pool_blocks(s));
            p.block_tokens.push_back(model.kv_pool_block_tokens(s));
        }
        return p;
    }
    // The draft rows a pass carries at most, kDraftRows or `draft_max` a request where that is less, and the rows of a pass that want logits: a row a request and those drafts.
    // A caller asks the fit for both, so what the scheduler reserves is what was fitted.
    static size_t draft_rows(size_t max_seqs, size_t draft_max) { return std::min(kDraftRows, max_seqs * draft_max); }
    static size_t logits_a_pass(size_t max_seqs, size_t draft_max) { return max_seqs + draft_rows(max_seqs, draft_max); }

    ~Scheduler() { model_.on_stage_wait({}); }

    // Runs greedy and sampled requests through run() and a reply's passes before the server serves, and where a stage builds kernels on first use a whole ubatch's prompt and every decode width to max_seqs (docs/SERVER.md, Warm-up).
    // Where a tensor group's sum gave up in it, it runs again, once on the group joined anew and after a second one on the slow path the sums keep.
    void warm() {
        for (;;) {
            const std::string error = warm_requests();
            std::unique_lock<std::mutex> lk(m_);
            warm_ended_ = true;
            cv_.notify_all();
            cv_.wait(lk, [&] { return !warm_ended_ || stopping_ || failed_; });
            if (failed_) throw NotServing(refusal());
            if (!error.empty() && (!warm_gave_up_ || stopping_)) throw std::runtime_error("server: the warm-up request failed: " + error);
            if (!warm_error_.empty()) throw std::runtime_error("server: the state before the warm-up was not restored: " + warm_error_);
            if (error.empty()) return;
            core::note("server: the warm-up runs once more, a tensor group's sum having given up in it (%s)", error.c_str());
        }
    }
    // The warm-up's requests, each run to its end; the first error of one, or empty.
    std::string warm_requests() {
        bool builds = false;
        for (size_t s = 0; s < model_.stage_count(); ++s) builds = builds || model_.stage_builds_on_first_use(s);
        // Half the smallest pool, in whole blocks, so the warm-up never waits for room.
        size_t room = SIZE_MAX / 2, block = 1;
        for (size_t p = 0; p < pools_.blocks.size(); ++p) {
            room = std::min(room, pools_.blocks[p] * pools_.block_tokens[p] / 2);
            block = std::max(block, pools_.block_tokens[p]);
        }
        room = room / block * block;
        const size_t count = builds ? std::max<size_t>(2, max_seqs_) : 2;
        std::vector<std::shared_ptr<Request>> warming;
        for (size_t i = 0; i < count; ++i) {
            SampleParams p;
            p.temp = i % 2 ? 0.8f : 0.0f;
            p.seed = 1;
            p.max_tokens = kWarmGenerated + (builds ? int(i) : 0);
            p.ignore_eos = true;
            const size_t want = builds && i == 0 ? std::max(kWarmPrompt, ubatch_) : kWarmPrompt;
            const size_t reply = size_t(p.max_tokens);
            size_t n = std::min(want, limit_ > reply ? limit_ - reply : 0);
            if (builds) n = std::min(n, room + 1 > reply + block ? room + 1 - reply - block : 0);
            if (!n) {
                if (warming.empty()) return {};
                break;
            }
            if (builds) room -= (n + reply + block - 1) / block * block;
            auto r = make(std::vector<uint32_t>(n, 0u), p, 0, 0, Request::Clock::now(), {}, {}, {});
            r->warm_ = true;
            {
                std::lock_guard<std::mutex> lk(m_);
                r->line_ = ++lines_;
                enqueue(r);
            }
            warming.push_back(std::move(r));
        }
        cv_.notify_all();
        Request::Token t;
        std::string error;
        for (const auto& r : warming) {
            while (r->next(t, Request::Clock::now() + std::chrono::hours(1)) != Request::Next::end) {}
            if (r->finish() == "error" && error.empty()) error = r->error();
        }
        return error;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stopping_ = true;
            cache_.stopping();
        }
        cv_.notify_all();
    }

    // Why the loop stopped serving, or empty while it serves.
    std::string failure() {
        std::lock_guard<std::mutex> lk(m_);
        return failed_ ? refusal() : std::string();
    }
    // Called on the scheduler thread once the loop has stopped serving after a failure, with the reason, and a second later again where it throws; set before run.
    std::function<void(const std::string&)> on_failed;

    // A pass as it retires, for a test that replays the passes in their order through Model::forward: each entry's request, the history it found, its rows, its extent and whether it wanted logits, and a copy of each wanting row in entry order.
    struct Retired {
        std::vector<const Request*> requests;
        std::vector<size_t> from, rows, extent;
        std::vector<char> want, every;
        std::vector<std::vector<float>> logits;
    };
    // Called on the scheduler thread with each pass that retires, before its rows are sampled; set before run.
    std::function<void(const Retired&)> on_retire;
    // Called on the scheduler thread each round with the passes in flight, once the recorders' ends are counted and before any is advanced; set before run.
    std::function<void(const std::vector<Flight>&)> on_flights;
    // Called on the scheduler thread each round that chose for prompts behind a held pass (enters), once that pass has been asked to end if it is to; set before run.
    std::function<void(uint64_t pass, const EnterAsk&, const Enter&)> on_enter;
    size_t turn_steps = 0;   // for tests: the growth steps of a turn at the pool's edge, in place of the measured ones; set before run
    std::function<double(size_t stage, const PassWork& work)> stage_ms;   // for tests: ServiceRecord::priced; set before run

private:
    using Clock = std::chrono::steady_clock;

    // A request of `prompt`, held to what fits (prompt_room) and to its images lying in it in order, before it is queued.
    // A request without a cap, or with one past the room its prompt leaves, has that room as its max_tokens and reserves its blocks as it grows.
    std::shared_ptr<Request> make(std::vector<uint32_t> prompt, SampleParams params, size_t stable, size_t message, Request::Clock::time_point received,
                                  std::vector<uint32_t> cut, Images images, MessageSpans spans) const {
        if (prompt.empty()) throw std::runtime_error("server: empty prompt");
        if (!images.runs.empty() && (!model_.takes_images() || !images.encode)) throw std::runtime_error("server: images for a model that takes none, or without their encoder");
        for (size_t i = 0; i < images.runs.size(); ++i) {
            const infer::MediaRun& m = images.runs[i];
            if (!m.rows || m.first + m.rows > prompt.size() || (i && m.first < images.runs[i - 1].first + images.runs[i - 1].rows))
                throw std::runtime_error("server: an image outside its prompt or out of order");
        }
        if (!params.until_limit && params.max_tokens <= 0) throw std::runtime_error("server: max_tokens must be positive");
        if (prompt.size() > prompt_room(params)) throw TooLong(too_long(prompt.size(), params));
        const size_t left = token_limit() - prompt.size();
        params.until_limit = params.until_limit || (size_t)params.max_tokens > left;
        if (params.until_limit) params.max_tokens = (int)left;
        auto r = std::make_shared<Request>(std::move(prompt), std::move(params), stable, message, received);
        r->reply_.emplace(tok_, r->params_);
        r->cut_ = std::move(cut);
        r->spans_ = std::move(spans);
        r->media_ = std::move(images.runs);
        r->encode_ = std::move(images.encode);
        return r;
    }
    // Under the lock, with nothing active or in flight once the warm-up ended: the expert caches take back the load's slots, and the record, the model and the scheduler forget what they counted (docs/SERVER.md, Warm-up).
    void forget_warm_up() {
        try {
            const bool failed = std::exchange(sums_failed_, false);
            warm_gave_up_ = model_.settle_rows(ctx_, !warm_gave_up_) == infer::Lost::sum || failed;
            model_.restore_homes([this](infer::Model::StageItem it) { run_on(it.stage, it.run); });
        } catch (const std::exception& e) {
            warm_error_ = e.what();
        }
        record_.forget();
        model_.forget_counts();
        for (auto* c : {&finished_, &prompt_total_, &generated_total_, &prefilled_total_, &published_total_, &prompt_passes_, &argmax_rows_, &argmax_ids_, &argmax_reads_, &fed_, &continued_,
                        &rule_replies_, &rule_chunks_, &rule_mixed_, &rule_jobs_})
            c->store(0);
        for (auto* c : {&draft_failures_, &holds_, &stage_waits_, &urgent_taken_, &urgent_refused_, &job_stops_, &job_stop_rows_, &prompt_stops_, &prompt_stop_rows_, &yields_, &turns_without_memory_}) c->store(0);
        pauses_ = 0;
        stalls_ = waits_ = recomputed_ = 0;
        tally_ = infer::spec::Record{};
        live_ = LiveRequests{};
        warm_ended_ = false;
        cv_.notify_all();
    }
    // A made request into the queue at its place in line, under the lock; a continuation keeps the id it was given, so a reply keeps one id across a shift.
    void enqueue(const std::shared_ptr<Request>& r) {
        if (failed_) throw NotServing(refusal());
        if (!r->id_ && !r->warm_) r->id_ = ++request_ids_;
        queue_.insert(std::upper_bound(queue_.begin(), queue_.end(), r, [](const auto& a, const auto& b) { return a->line_ < b->line_; }), r);
        ++arrivals_;
    }

    // How requests reserve room, at admission and as uncapped ones grow.
    static constexpr Growth kGrowth{};
    // The most generated tokens a pass recomputes for one resume, each taking 1 / kReplayRows of the pass's budget since it takes the decode kernels; docs/STATUS-2026-09.md (Exact resume of a paused request) records the timing that sets it.
    static constexpr size_t kReplayRows = 64;
    // The most sampling threads beside the scheduler thread; docs/STATUS-2026-09.md (layer split phase 3, step 4) records why four.
    static constexpr size_t kSamplers = 4;
    // The most rows of a job a pass carries beside requests' rows, while the reply it follows is written; docs/STATUS.md (a reply read again as prompt rows) records the latency it costs.

    // The most draft rows a pass carries (docs/SPECULATIVE.md, section 3).
    static constexpr size_t kDraftRows = 64;
    // The warm-up's prompt and reply in tokens: a prompt pass and decode passes, one fed by the last on the device.
    static constexpr size_t kWarmPrompt = 16;
    static constexpr int kWarmGenerated = 3;

    // One wanting entry of a retiring pass as the sampling pool draws it: the request, its mapped logits rows read in place, the rows the channel may still take copies of, the tokens drawn and the rows sampled.
    // After an argmax pass it holds each row's device id in `ids` instead, and in `reads` the rows read back for ids the draw cannot take (docs/src/server.md).
    struct Draw {
        Request* r;
        const float* row;
        size_t copies;
        std::vector<Request::Token> picks;
        size_t sampled = 0;
        std::vector<uint32_t> ids;
        std::vector<const float*> reads;
    };

    // A slot of the context reserved for passes: the round's view of it (Flight), its pass's requests by entry with the history each had and the rows each adds, those it samples in logits order, its logits rows and its decode entries.
    struct Slot : Flight {
        std::vector<std::shared_ptr<Request>> members, wanting;
        std::vector<size_t> from, rows, first_row;   // first_row: per wanting entry, its first logits row in the pass
        size_t base = 0, want = 0, decoders = 0;
        size_t generated = 0;        // its rows where it is decode rows alone, which the pass cost is measured on, else 0
        double decode_ms = 0;        // then the price it was formed with (ServiceRecord::decode_price), which its server time is reconciled with (PassTimes::reconcile), else 0
        bool continues = false;      // formed while its request's pass before it was in flight (Scheduler::continues)
        bool device_fed = false;     // verify pass recorded behind its drafter chain through Model::draft_round
        bool held = false;           // formed after the price rule held the fed pass for its drafts (holds)
        bool joined = false;         // holds prompt rows that join a held pass in flight (joins)
        size_t device_fed_k = 0;     // draft steps asked in that coupled chain+verify round
        bool stopping = false;       // asked to end (stop_passes), so it takes no further step until take_back
        bool stopped = false;        // its recording ended before its last layer for that
        uint64_t job = 0;            // its hand-over to a recorder, which the recorder's result names
        Clock::time_point begun;
        double begun_ms = 0;
        PassWork work;                  // its work as the price table keys it
        std::vector<double> predicted;  // per stage, the stage time the prices predicted as it was formed, 0 where they did not price it
        size_t pieces = 0;              // an image's pieces queued on the first stage's thread ahead of it, which a replies' pass waits behind
        double pieces_host_ms = 0;      // this thread's time queuing them, the pieces' own time where the first stage records here
        double wait_ms = std::numeric_limits<double>::infinity();   // a reply's wait at each stage by the plan it was formed in, which its chunk's paced stages keep queued within (Layout::wait_ms)
        std::shared_ptr<SliceRun> slice_run;
        size_t slice_index = 0;
    };

    bool flying() const {
        return std::any_of(slots_.begin(), slots_.end(), [](const Slot& k) { return k.live; });
    }
    size_t flights_live() const {
        return (size_t)std::count_if(slots_.begin(), slots_.end(), [](const Slot& k) { return k.live; });
    }
    // A free slot for a pass; slots_.size() when none.
    size_t free_slot() const { return (size_t)(std::find_if(slots_.begin(), slots_.end(), [](const Slot& s) { return !s.live; }) - slots_.begin()); }
    // What a pass is formed of: every ready request's rows, the generating requests' alone, or one prompt's chunk alone.
    enum class Rows { all, generated, prompt, quick };   // quick: the replies and the plan's quick prompt in one pass
    enum class Formed { nothing, pass, undone };   // undone: a draft round failed and its pass was taken back, so the plan no longer fits the histories
    std::vector<Flight> flights() const { return std::vector<Flight>(slots_.begin(), slots_.end()); }

    // The service rule's plan for a round (docs/SERVER.md, The service rule): whether replies and prompt work both wait, the replies' passes, a chunk's stage time and the prompts' order.
    // Prompt work is the clients' prompts, and with none waiting and no reply decoding the jobs', which so take only what no request wants (docs/SERVER.md, The service rule).
    struct Plan {
        bool overlap = false, priced = false, met = true, capped = false;
        const Request* alone = nullptr;   // the one request that may take a row, behind an expert's fault (form_round)
        bool out = false;                 // the reply share's gap is longer than the objective's (Layout::shared), so its health counts the pass unmet whatever the layout met
        std::shared_ptr<Request> quick;   // while the objective is unmet, the shortest prompt that rides the replies' pass (quick_prompt), whole once its cost is measured
        size_t quick_rows = 0;            // its rows: all it lacks, or the learning step while its price is not yet known
        bool quick_fits = false;          // whether those rows and the replies' pass are known to fit within the step gap's cap
        double replies_ms = 0;
        size_t packed = 0, share = 0, limit = 0;
        size_t rotation = 1;   // the replies' passes in rotation, which a pass's price takes its stages' sum over (ServiceRecord::combine)
        double budget_ms = std::numeric_limits<double>::infinity(), gap_ms = 0;
        double wait_ms = std::numeric_limits<double>::infinity();   // a reply's wait at each stage (Layout::wait_ms), where a layout reads
        size_t rows = 0;                  // the layout's slice (Layout::rows), which a chunk formed where it reads takes
        double owes = 0;                  // above 0 the replies keep their share by time: they go alone after each chunk until they have had it (Layout::owes)
        double turn_ms = 0;               // the time one of their passes takes of a lap of theirs alone, which pays that (replies_turn)
        std::vector<std::shared_ptr<Request>> order;
    };
    Plan plan(const std::vector<std::shared_ptr<Request>>& active) {
        Plan p;
        size_t decoders = 0, deepest = 0;
        double fewest = std::numeric_limits<double>::infinity();
        std::vector<std::shared_ptr<Request>> prompts, jobs;
        std::vector<uint64_t> replying, waiting;
        for (const auto& r : active) {
            if (r->cancel_.load()) continue;
            if (r->job_) {
                if (working(*r)) jobs.push_back(r);
            } else if (!r->gen_.empty() && r->seq_.length() + 1 >= history_tokens(*r)) {
                // A reply, waiting for its decode entry or with it in flight; one that could not grow sits the pass out, so prompts do not wait for it.
                replying.push_back(r->id_);
                if (r->stalled_) continue;
                ++decoders;
                deepest = std::max(deepest, r->seq_.length());
                fewest = std::min(fewest, r->steps_.mean());
            } else if (r->seq_.length() < history_tokens(*r)) {
                prompts.push_back(r);
                waiting.push_back(r->id_);
            }
        }
        share_.round(std::move(replying), std::move(waiting));
        // A job has no one waiting for it, so it buys nothing that justifies slowing a reply: it forms rows only in a round with no reply and no client prompt.
        if (prompts.empty() && !decoders) prompts = jobs;
        // A prompt whose last slice has left the first stage still takes the later ones, so the replies keep the round beside it until that slice retires.
        p.overlap = decoders && (!prompts.empty() || (holds_beside() && join_rows()));
        const size_t S = model_.stage_count();
        p.packed = packed_passes(decoders, model_.decode_columns(), passes_);
        const size_t band = depth_band(deepest);
        const Clock::time_point now = Clock::now();
        std::vector<ReadyPrompt> views;
        const size_t room = join_rows();
        std::vector<RemainingRows> remaining;
        for (const auto& r : prompts) {
            const size_t at = r->seq_.length();
            remaining.push_back({history_tokens(*r) - std::min(history_tokens(*r), at), class_id(class_at(r->classes_, at).extent), depth_band(at)});
        }
        const std::vector<double> work = remaining_work(remaining, [&](size_t cls, size_t band) { return record_.row_ms(0, cls, band, ubatch_); });
        std::vector<QuickPrice> cost = quick_prices(remaining, [&](const RemainingRows& q) { return quick_price(q); });
        for (size_t i = 0; i < prompts.size(); ++i) {
            const auto& r = prompts[i];
            const Clock::time_point since = std::max(r->rows_at_, r->admitted_);
            views.push_back({work[i], r->seq_.in_flight() ? 0.0 : std::chrono::duration<double, std::milli>(now - since).count(), remaining[i].rows});
        }
        // The replies' pass packed; before it is measured no budget binds.
        if (p.overlap && replies_price(band, packed_share(decoders, p.packed)) > 0) {
            // The round is the layout's (service_layout), so prompts read in every round, at the smallest slice where none fits its gap.
            const StepGap gap = step_gap(fewest);
            size_t rows = 0;
            for (const auto& r : prompts) rows += history_tokens(*r) - std::min(history_tokens(*r), r->reused());
            // Priced by the rows of the prompt the next chunk goes to: another's may be of a class not yet measured.
            const Layout l = holds_beside() ? held_layout(decoders, band, gap.ms) : layout(*prompts[next_prompt(views, kPromptWaitMs)], decoders, band, gap.ms, rows);
            share_.chose(l);
            p.owes = l.owes;
            p.priced = true;
            p.met = l.met;
            p.out = l.shared;
            p.packed = l.passes;
            p.capped = gap.capped && !l.shared;
            p.budget_ms = l.budget_ms;
            p.wait_ms = l.wait_ms;
            p.rows = l.rows;
            p.gap_ms = l.gap_ms;
        }
        p.limit = passes_in_flight(passes_, S, p.overlap, p.packed);
        p.share = packed_share(decoders, p.packed);
        if (p.priced) {
            p.replies_ms = replies_price(band, p.share);
            p.turn_ms = replies_turn(band, p.share, p.packed);
        }
        const size_t reply_share = p.overlap ? p.share : decode_share(decoders, p.limit, S);
        p.rotation = reply_share ? std::max<size_t>(1, (decoders + reply_share - 1) / reply_share) : 1;
        // Least remaining priced work first, any prompt without rows for kPromptWaitMs first of all, the oldest of equals (docs/SERVER.md, Prompt shares).
        while (!views.empty()) {
            const size_t i = next_prompt(views, kPromptWaitMs);
            // Where no slice fits the layout's gap every prompt reads the smallest, and the shortest quick prompt rides the replies' pass: whole, or the learning step while its price is not yet known.
            // A prompt longer than a pass cannot run whole, so it is never quick, nor is one too long to join a held pass, which no replies' pass beside that one carries (form).
            const bool rides = !p.met && views[i].remaining_rows <= ubatch_ && (!room || joins(*prompts[i])) && cost[i].rides(p.replies_ms);
            const bool quick = rides && !prompts[i]->seq_.in_flight() &&
                               (!p.quick || views[i].remaining_rows < history_tokens(*p.quick) - std::min(history_tokens(*p.quick), p.quick->seq_.length()));
            if (quick) {
                p.quick = prompts[i];
                p.quick_rows = cost[i].step;
                p.quick_fits = quick_prompt(cost[i].most, p.replies_ms);
            }
            // Beside other prompts one with rows in flight waits for them to land where its next rows fit such a ride or have no price yet: more chunks' turns would read it a smallest slice at a time and keep it from riding.
            const bool lands = rides && prompts[i]->seq_.in_flight() && (cost[i].most <= 0 || quick_prompt(cost[i].most, p.replies_ms));
            if (!lands || (prompts.size() == 1 && p.order.empty())) p.order.push_back(prompts[i]);
            prompts.erase(prompts.begin() + (std::ptrdiff_t)i);
            views.erase(views.begin() + (std::ptrdiff_t)i);
            cost.erase(cost.begin() + (std::ptrdiff_t)i);
        }
        // A quick prompt whose rows are not known to fit rides no pass the replies are owed, so beside other prompts it takes a chunk's turn too, or their chunks could keep it out.
        if (p.quick && (p.quick_fits || !p.owes || p.order.size() == 1)) p.order.erase(std::remove(p.order.begin(), p.order.end(), p.quick), p.order.end());
        return p;
    }
    // The round's layout for `decoders` replies at depth band `band` and r's next chunk within `gap_ms` (service_layout), by each stage's prices, with `waiting` rows of prompts read beside them in all.
    Layout layout(const Request& r, size_t decoders, size_t band, double gap_ms, size_t waiting) {
        const size_t S = model_.stage_count(), at = r.seq_.length(), cls = class_id(class_at(r.classes_, at).extent), rows_band = depth_band(at);
        std::vector<size_t> layers(S);
        std::vector<double> host(S);
        for (size_t s = 0; s < S; ++s) {
            layers[s] = model_.stage_on_host(s) ? 0 : model_.stage_layers(s);
            host[s] = model_.reply_host_ms(s);
        }
        const auto price = [&](size_t rows) { return slice_price(cls, rows_band, rows); };
        return service_layout(decoders, passes_, S, layers, gap_ms, [&](size_t w) { return decode_prices(band, w); }, price, ubatch_, waiting, share_.held(), host);
    }
    // The round where no prompt is cut into chunks (holds_beside): the replies' passes by their prices (held_passes), a prompt's slice whole, and a gap in which the replies have at least kReplyShare of the device, as Model::Between keeps it.
    // No wait of a chunk binds, since a reply waits for the waves queued ahead of it and not for a layer group; the budget is an encode's (encode_pieces).
    Layout held_layout(size_t decoders, size_t band, double gap_ms) {
        const auto [passes, lap] = held_passes(decoders, passes_, [&](size_t w) { return decode_prices(band + kBesideBands, w); });
        const double share = share_gap(lap), gap = std::max(gap_ms, share);
        return {passes, 1, ubatch_, gap - lap, std::numeric_limits<double>::infinity(), true, gap, share, 0, share > gap_ms, 0};
    }
    // The share of a stage's device of the replies' passes let in beside the held pass `f`: rate_share's, but beside prompts that waited when every reply's own last prompt pass formed only what keeps the objective's gap (gap_share).
    // That pass had no room for them, so they are read as if with it; one of over kTogetherPrompts times the rows a reply's prompt read, which it would have waited for longer, leaves the share.
    double beside_share(const std::vector<std::shared_ptr<Request>>& active, const Slot& f) {
        std::vector<const Request*> replies;
        for (const auto& r : active)
            if (!r->job_ && replying(*r)) replies.push_back(r.get());
        std::vector<std::pair<const Request*, size_t>> held;
        for (size_t e = 0; e < f.members.size(); ++e) held.push_back({f.members[e].get(), f.from[e]});
        const auto [share, priced] = beside_share(replies, held);
        if (priced) record_.share(share, *priced);
        return share;
    }
    // That share for `running` beside a pass of the requests in `held`, each read from its row, and whether prices gave it, nullopt where no reply runs or the prompts count as read with theirs.
    std::pair<double, std::optional<bool>> beside_share(const std::vector<const Request*>& running, const std::vector<std::pair<const Request*, size_t>>& held) {
        const size_t room = model_.apart_rows(ctx_);
        size_t replies = 0, deepest = 0;
        bool together = true, drafted = false;
        double fewest = std::numeric_limits<double>::infinity();
        for (const Request* r : running) {
            const size_t read = r->prompt_.size() - std::min(r->prompt_.size(), r->reused());
            for (const auto& [m, from] : held)
                together = together && !(m->job_ || m->submitted_ > r->read_at_ || history_tokens(*m) - std::min(history_tokens(*m), from) > kTogetherPrompts * std::max(room, read));
            ++replies;
            drafted = drafted || r->verify_.size() > 1;
            deepest = std::max(deepest, r->seq_.length());
            fewest = std::min(fewest, r->steps_.mean());
        }
        if (!replies) return {kReplyShare, std::nullopt};
        const size_t band = depth_band(deepest), beside = band + kBesideBands;
        const auto [passes, lap] = held_passes(replies, passes_, [&](size_t w) { return decode_prices(beside, w); });
        const size_t rows = packed_share(replies, passes);
        if (together) return {gap_share(step_gap(fewest).ms, lap, replies_price(beside, rows)), std::nullopt};
        // Replies that verify drafts run passes of changing rows, which no one cell prices.
        bool priced = !drafted;
        double alone_ms = 0, beside_ms = 0;
        for (size_t s = 0; priced && s < model_.stage_count(); ++s) {
            const double a = record_.cell_ms(s, band, rows), b = record_.cell_ms(s, beside, rows);
            priced = a > 0 && b > 0;
            alone_ms += a, beside_ms += b;
        }
        return {priced ? rate_share(alone_ms, beside_ms) : kReplyShare, priced};
    }
    // Each stage's price of `rows` decode rows at depth band `band`.
    std::vector<double> decode_prices(size_t band, size_t rows) {
        std::vector<double> d(model_.stage_count());
        for (size_t s = 0; s < d.size(); ++s) d[s] = record_.decode_ms(s, band, rows);
        return d;
    }
    // A row class's index for the price table, numbered as first seen.
    size_t class_id(size_t extent) {
        const size_t id = class_ids_.emplace(model_.row_class(extent), class_ids_.size()).first->second;
        record_.class_extent(id, extent);
        return id;
    }
    // A pass's price with a stage of `ms` more: its slowest stage's, and on one pass in flight, where no stage works beside another, the stages' added.
    double pass_price(double pass_ms, double ms) const { return passes_ == 1 ? pass_ms + ms : std::max(pass_ms, ms); }
    // The rows left of a ready prompt at a pass's price (pass_price) for the quick rule.
    QuickPrice quick_price(const RemainingRows& q) const {
        double ms = 0;
        size_t step = SIZE_MAX;
        for (size_t s = 0; s < model_.stage_count(); ++s) {
            size_t learn = kPieceStep;
            double least = 0;
            const double at = record_.slice_ms(s, q.cls, q.band, std::max<size_t>(q.rows, 1), learn, least);
            ms = pass_price(ms, at > 0 ? at : least);
            if (at <= 0) step = std::min(step, learn);
        }
        if (step == SIZE_MAX) return {ms, q.rows, ms, ms};
        step = std::min(q.rows, step);
        double most = 0;
        for (size_t s = 0; s < model_.stage_count(); ++s) {
            const double row = record_.row_ms(s, q.cls, q.band, step);
            if (row <= 0) return {0.0, step, ms};
            most = pass_price(most, row * (double)step);
        }
        return {0.0, step, ms, most};
    }
    // The price of a replies' pass of `rows` at depth band `band` (pass_price), 0 before it is measured.
    double replies_price(size_t band, size_t rows) const {
        double ms = 0;
        for (size_t s = 0; s < model_.stage_count(); ++s) ms = pass_price(ms, record_.decode_ms(s, band, rows));
        return ms;
    }
    // The time one of `passes` replies' passes of `rows` rows takes of their lap (replies_lap).
    double replies_turn(size_t band, size_t rows, size_t passes) {
        return replies_lap(decode_prices(band, rows), std::max<size_t>(1, passes)) / (double)std::max<size_t>(1, passes);
    }
    // A slice's price for the layout (pass_price), 0 while some stage has none (PriceTable::layout_ms).
    SlicePrice slice_price(size_t cls, size_t band, size_t rows) const {
        SlicePrice sum;
        for (size_t s = 0; s < model_.stage_count(); ++s) {
            const SlicePrice at = record_.layout_ms(s, cls, band, rows);
            if (!(at.ms > 0)) return SlicePrice{};
            sum = SlicePrice{pass_price(sum.ms, at.ms), sum.stands && at.stands};
        }
        return sum;
    }
    // A prompt's next slice on a split through the model's one SlicePeriods record (docs/src/model-slicing.md):
    // alone and uncapped with only its own slices in flight, it follows Model::slice_cut (the exact cut Model::prefill runs); otherwise next_slice applies the scheduler's caps over Model::slice_lines.
    size_t slice_rows(Request& r, size_t left, bool alone, bool capped, bool others_ready, double gap_ms, bool& planned) {
        planned = false;
        const size_t at = r.seq_.length(), S = model_.stage_count();
        const bool pipelined = model_.pipelined();
        if (S < 2) {
            r.slice_plan_.clear();
            r.slice_finish_.clear();
            r.slice_plan_idx_ = 0;
            return std::min(left, ubatch_);
        }
        // Off a pipelined split the model keeps no slice periods (Model::slice_lines), so each stage's line is its class's as the record fits it (ServiceRecord::chunk_line), fitted once for this slice.
        const size_t cls = pipelined ? 0 : class_id(class_at(r.classes_, at).extent);
        std::map<size_t, std::vector<infer::StageLine>> fitted;
        const auto lines = [&](size_t band) {
            const auto [it, fresh] = fitted.try_emplace(band);
            if (fresh && pipelined) it->second = model_.slice_lines(band);
            else if (fresh)
                for (size_t s = 0; s < S; ++s) {
                    const auto line = record_.chunk_line(s, cls, band);
                    if (!line) {
                        it->second.clear();
                        break;
                    }
                    it->second.push_back(*line);
                }
            return it->second;
        };
        std::vector<std::pair<uint64_t, size_t>> order;
        for (size_t k = 0; k < slots_.size(); ++k)
            if (slots_[k].live) order.push_back({slots_[k].formed, k});
        std::sort(order.begin(), order.end());
        std::vector<InFlight> flying;
        bool all_own = true;
        for (const auto& fk : order) {
            const Slot& f = slots_[fk.second];
            const bool own = (!pipelined || (!f.members.empty() && !f.decoders)) &&
                             std::all_of(f.members.begin(), f.members.end(), [&](const std::shared_ptr<Request>& m) { return m.get() == &r; });
            if (own)
                for (size_t e = 0; e < f.members.size(); ++e) flying.push_back({f.ran, true, f.from[e], f.rows[e], {}});
            else {
                all_own = false;
                flying.push_back({f.ran, false, 0, 0, f.predicted});
            }
        }
        size_t n = 0;
        if (pipelined && alone && !capped && !others_ready && all_own) {
            if (r.slice_plan_.empty() || r.slice_plan_idx_ >= r.slice_plan_.size() ||
                r.slice_plan_at_ + r.slice_plan_[r.slice_plan_idx_].first != at) {
                r.slice_plan_ = model_.slice_cut(at, left, ubatch_, 0, r.slice_finish_);
                r.slice_plan_at_ = at;
                r.slice_plan_idx_ = 0;
            }
            planned = !r.slice_plan_.empty();
            n = planned ? r.slice_plan_[r.slice_plan_idx_].second : std::min(left, ubatch_);
        } else {
            r.slice_plan_.clear();
            r.slice_finish_.clear();
            r.slice_plan_idx_ = 0;
            n = next_slice(at, left, S, lines, ubatch_, flying, alone, capped, others_ready, gap_ms, model_.streams_experts());
        }
        const bool priced = !lines(depth_band(at + left / 2)).empty();
        if (int(priced) != slices_priced_) {
            slices_priced_ = priced;
            core::note("server: prompt slices on a split are %s", priced ? "priced by every stage's line" : "the cut without prices");
        }
        return n;
    }
    // The round's new passes by the service rule, one in each free slot while a request is ready.
    // While both wait, on a split the replies go in the plan's passes and each other slot takes one prompt's chunk; on one pass in flight the chunk rides the replies' pass.
    void form_round(std::vector<std::shared_ptr<Request>>& active, std::vector<std::pair<size_t, size_t>>& host, bool drafts = true) {
        // A request that lost rows behind an expert's fault reads them again in passes of its own, so a second fault names its request; the others wait for those few passes.
        std::shared_ptr<Request> lone;
        for (const auto& r : active) {
            if (!reads_alone(*r)) continue;
            if (r->seq_.in_flight()) return;
            if (!lone) lone = r;
        }
        if (lone) {
            if (flying()) return;
            const size_t k = free_slot();
            Plan own = plan({lone});
            own.alone = lone.get();
            if (form(k, active, host, Rows::all, own, 0, false) != Formed::nothing) {
                if (!slots_[k].live) return form_round(active, host, drafts);
                slots_[k].wait_ms = own.wait_ms;
                return;
            }
        }
        const Plan p = plan(active);
        size_t replying = 0;
        for (const Slot& s : slots_) replying += s.live && s.decoders;
        // No pass forms behind one held at the first stage, but a replies' pass forms beside a chunk recorded there in groups, which takes it as the urgent post.
        // Behind a held one a short prompt's pass forms too, of the rows the replies' scratch takes (join_rows).
        size_t room = 0;
        const auto held = [&](Rows r) { return first_stage_held() && !(first_stage_paced(r != Rows::generated) && (r == Rows::generated || room)); };
        if (!p.overlap || !p.owes) debt_.clear();
        // A held pass shares its stages with the passes that join it, so it takes none of their places in flight.
        for (size_t k = free_slot(); k < slots_.size() && flights_live() < p.limit + (join_rows() > 0); k = free_slot()) {
            Rows rows = Rows::all;
            // Replies that keep the first stage busy would else form there each time it is free, and the prompt not until they end.
            const bool due = recorders_[0] && !first_stage_held() && prompt_due(replies_since_prompt_, p.packed, flights_live() - std::min(flights_live(), replying), p.limit);
            // Under the reply share the replies go alone after each chunk until they have had their time.
            const bool owed = p.overlap && p.priced && debt_.due(p.turn_ms);
            if (p.overlap && passes_ > 1) {
                rows = (owed || !due) && replying < p.packed && ready_decoders(active) ? Rows::generated : Rows::prompt;
                if (owed && rows == Rows::prompt && replying) return;
            }
            // Cold, on one pass in flight the replies go alone first, so their pass is measured before a chunk rides it.
            if (p.overlap && !p.priced && passes_ == 1 && ready_decoders(active)) rows = Rows::generated;
            if (owed && passes_ == 1 && ready_decoders(active)) rows = Rows::generated;
            // A replies' pass takes the quick prompt every other time, but while the replies are owed time none whose rows are not known to fit.
            const auto riding = [&](Rows r) { return (r == Rows::generated || (r == Rows::all && p.overlap)) && p.quick && quick_turn_ && !(owed && !p.quick_fits) && ready_decoders(active) ? Rows::quick : r; };
            rows = riding(rows);
            room = join_rows();
            if (held(rows)) return;
            Formed formed = form(k, active, host, rows, p, room, drafts);
            // A slot no prompt can use goes to the replies, but beside a prompt read whole they wait for their pass in flight, as each pass more takes from their share of the stage (held_passes).
            const bool wait = p.priced && holds_beside() && replying >= p.packed;
            if (formed == Formed::nothing && rows == Rows::prompt && !wait && !held(riding(Rows::generated))) formed = form(k, active, host, rows = riding(Rows::generated), p, room, drafts);
            // The undo may have turned a reply into a prompt that this plan's order does not hold, so the round is planned once more, now without drafts.
            if (formed == Formed::undone) return form_round(active, host, false);
            if (formed == Formed::nothing) return;
            // A pass that failed as it was formed has ended requests this plan names, so the round is planned again without them.
            if (!slots_[k].live) return form_round(active, host, drafts);
            slots_[k].wait_ms = p.wait_ms;
            if (slots_[k].decoders && p.quick) quick_turn_ = rows != Rows::quick;
            replying += slots_[k].decoders > 0;
            replies_since_prompt_ = p.overlap && slots_[k].replies ? replies_since_prompt_ + 1 : 0;
            rule_jobs_ += std::all_of(slots_[k].members.begin(), slots_[k].members.end(), [](const std::shared_ptr<Request>& m) { return m->job_; });
            if (!p.overlap) continue;
            if (p.priced) record_.objective(p.gap_ms, p.met && !p.out, p.capped);
            size_t prompts = 0;
            for (size_t e = slots_[k].decoders; e < slots_[k].members.size(); ++e) ++prompts;
            if (p.owes) {
                const PassWork& w = slots_[k].work;
                const double replies_ms = slots_[k].decoders ? replies_turn(w.decode_key(), w.decode_rows, p.packed) : 0.0;
                double chunk_ms = 0;
                for (const PassWork::Chunk& c : w.chunks) chunk_ms += slice_price(c.cls, c.band, c.rows).ms;
                if (w.chunks.empty()) debt_.paid(replies_ms);
                else debt_.chunk(chunk_ms, replies_ms, p.owes);
            }
            rule_replies_ += slots_[k].decoders && !prompts;
            rule_chunks_ += prompts && !slots_[k].decoders;
            rule_mixed_ += (slots_[k].decoders && prompts) || prompts > 1;
        }
    }
    // On one stage that feeds, a quiet round forms the next decode pass of the one in flight now, its ids fed on the device by that pass's argmax, so the device records it before the host has waited (docs/SERVER.md, Fed decode).
    // Quiet: every active request decodes in that pass by device argmax alone, nothing is queued, paused, stalled, chained or due cache work, and each has room and tokens for one more step.
    void form_fed(std::vector<std::shared_ptr<Request>>& active) {
        if (!feeds_ || slots_.size() != 2 || flights_live() != 1 || stalled_now_ || encoded_ || !chains_.empty()) return;
        const size_t s = slots_[0].live ? 0 : 1, k = 1 - s;
        const Slot& o = slots_[s];
        if (o.ran != model_.stage_count() || o.recording || !o.decoders || o.members.size() != o.decoders || o.wanting.size() != o.decoders || active.size() != o.decoders ||
            !model_.argmax_pass(ctx_, s))
            return;
        {
            std::lock_guard<std::mutex> lk(m_);
            if (!queue_.empty() || !paused_.empty() || cache_.due(active.size() < max_seqs_)) return;
        }
        for (size_t w = 0; w < o.wanting.size(); ++w) {
            const Request& r = *o.wanting[w];
            // A pass over rows read again alone runs with none behind it, whose fault would look like the request's second.
            if (r.job_ || r.alone_to_ || !device_pick(r) || r.cancel_.load() || !r.finish_pending_.empty() || r.fed_void_ || !r.verify_.empty() || r.chained_at_ != SIZE_MAX || o.rows[w] != 1 ||
                std::find(active.begin(), active.end(), o.wanting[w]) == active.end() || (int)r.gen_.size() + 2 > r.params_.max_tokens ||
                !kGrowth.step(pools_, r.params_.until_limit, true, r.seq_.length(), r.need_).empty())
                return;
        }
        if (proposer_ && holds(o)) return;
        Slot& f = slots_[k];
        entries_.clear();
        f.members = o.wanting;
        f.wanting = o.wanting;
        f.from.clear();
        f.rows.assign(o.wanting.size(), 1);
        f.first_row.clear();
        for (size_t w = 0; w < o.wanting.size(); ++w) {
            Request& r = *o.wanting[w];
            infer::BatchEntry e{&r.seq_, &r.last_id_, 1, true};
            e.skip = argmax_skip(r), e.reply = true;
            e.fed_row = o.first_row[w];
            entries_.push_back(e);
            f.from.push_back(r.seq_.length());
            f.first_row.push_back(w);
        }
        f.decoders = f.want = o.wanting.size();
        f.base = take_rows(logit_rows_, k, f.want);
        if (f.base == logit_rows_.size) throw std::logic_error("server: no logits rows for a fed pass");
        model_.fed_pass(ctx_, s, k, entries_.data(), entries_.size(), f.base, true);
        take_flight(f);
        price(f);
        f.pieces = 0;
        f.pieces_host_ms = 0;
        f.wait_ms = std::numeric_limits<double>::infinity();
        f.continues = false;
        f.replies = true;
        f.joined = false;
        f.fed = true;
        f.held = false;
        last_fed_ = f.formed;
        f.generated = f.work.chunks.empty() ? f.work.decode_rows : 0;
        f.decode_ms = f.generated ? record_.decode_price(f.work.decode_key(), f.generated, 1) : 0;
        f.begun = Clock::now();
        f.begun_ms = policy_.now_ms();
        ++fed_;
        advance(active, k, 0);
    }

    // Whether the round after pass `o` waits for o's ids so its requests can draft, asked once a pass: the price rule's answer (DraftPolicy::plan) for the requests that may draft then.
    // The rule weighs their drafts against the fed pass of all the pass's requests, so a pass none of whose rows pays to draft stays fed (docs/SERVER.md, Fed decode).
    bool holds(const Slot& o) {
        using infer::spec::Lookup;
        using infer::spec::Source;
        if (held_for_ == o.formed) return hold_;
        held_for_ = o.formed;
        hold_ = false;
        holders_.clear();
        policy_asks_.clear();
        for (const auto& w : o.wanting) {
            Request& r = *w;
            r.record_.requests(o.wanting.size(), 0);
            if (policy_.plain_next(r.record_, *proposer_, r.prompt_, r.gen_, o.fed ? 1 : 0, 1)) continue;
            infer::spec::Record& record = r.record_;
            const size_t at = r.seq_.length() + 1, room = std::min(reserved_tokens(r), token_limit());
            const size_t left = (size_t)r.params_.max_tokens - r.gen_.size() - 1, positions = room > at ? room - at : 0;
            record.drafted = Source::proposer;
            size_t k = 0;
            // Its history's match one token on falls in the bucket of the match it has now and one more token.
            if (proposer_->after_lookup() && Lookup::tail_seen(r.prompt_, r.gen_, Lookup::kConvincing - 1)) {
                held_history_.assign(r.prompt_.begin(), r.prompt_.end());
                held_history_.insert(held_history_.end(), r.gen_.begin(), r.gen_.end());
                const size_t b = infer::spec::match_bucket(std::max(Lookup::convincing(held_history_, 1, held_draft_, model_.image_rows(r.seq_)) + 1, Lookup::kConvincing));
                if ((k = infer::spec::draft_length(draft_max_, left, positions, pass_drafts_, SIZE_MAX, record.lookup[b]))) record.drafted = Source::lookup, record.bucket = b;
            }
            if (!k && !record.proposer.resting(1) && proposer_->may_draft(r.prompt_, r.gen_))
                k = proposer_->fit(infer::spec::draft_length(draft_max_, left, positions, pass_drafts_, proposer_->block(), record.proposer), positions);
            if (!k) continue;
            const infer::spec::Acceptance* prior = o.wanting.size() > 1 ? &tally_.at(record.drafted, record.bucket) : nullptr;
            const bool is_chained = record.drafted == Source::proposer;
            const size_t blk = proposer_->block();
            policy_asks_.push_back({&record, prior, k, is_chained, is_chained && (blk == SIZE_MAX || blk == 1), is_chained && queues_chains()});
            holders_.push_back({&r, record.drafted, record.bucket});
        }
        if (policy_asks_.empty()) return false;
        policy_.plan(o.wanting.size(), policy_asks_, takes_, keeps_, 0.0, nullptr, false, 0.0, !policy_.has_clock());
        size_t n = 0;
        for (size_t i = 0; i < holders_.size(); ++i)
            if (takes_[i]) holders_[n++] = holders_[i];
        holders_.resize(n);
        return hold_ = n > 0;
    }

    // The pass formed after a hold: each request the pass before was held for that verifies no draft in it, and was not refused one by the price rule here, counts a miss (Acceptance::missed), as does the server's record of its source.
    void held_pass(Slot& f, const std::vector<std::shared_ptr<Request>>& rs) {
        f.held = !rs.empty() && std::exchange(hold_, false);
        if (!f.held) return;
        for (const HeldFor& h : holders_) {
            Request& r = *h.r;
            const bool here = std::any_of(rs.begin(), rs.end(), [&](const std::shared_ptr<Request>& m) { return m.get() == &r; });
            const bool refused = std::find(askers_.begin(), askers_.end(), &r) != askers_.end() && !r.wants_drafts_;
            if (!here || r.verify_.size() > 1 || r.seq_.in_flight() || refused) continue;
            r.record_.at(h.source, h.bucket).missed();
            std::lock_guard<std::mutex> lk(m_);
            tally_.at(h.source, h.bucket).missed();
        }
        holders_.clear();
    }

    // Requests sent together reach an idle server's queue moments apart, and one pass loads each expert once for all of them, so the first waits for those received before it was submitted.
    // They are rendered and tokenized on their own threads meanwhile, and it waits at most as long again as the oldest of them, itself among them, has been underway.
    void gather(std::unique_lock<std::mutex>& lk) {
        if (queue_.empty() || queue_.front()->job_) return;
        const Request& first = *queue_.front();
        // A pass with an image's rows holds none, and past the sequences none can join, so neither waits.
        const auto full = [&] { return queue_.size() + paused_.size() >= max_seqs_; };
        if (!first.media_.empty() || full()) return;
        const Clock::time_point sent = first.submitted_, until = sent + (sent - (coming_.empty() ? first.received_ : std::min(first.received_, *coming_.begin())));
        cv_.wait_until(lk, until, [&] { return stopping_ || full() || coming_.empty() || *coming_.begin() > sent; });
    }

    // Whether a decoding request is ready for a pass.
    static bool ready_decoders(const std::vector<std::shared_ptr<Request>>& active) {
        return std::any_of(active.begin(), active.end(), [](const std::shared_ptr<Request>& r) { return !r->job_ && decoding(*r) && !r->seq_.in_flight() && !r->stalled_; });
    }

    // A new pass in slot k: decode entries first, then prompt rows in the plan's order, up to ubatch tokens; while replies and prompts both wait, the replies packed by the decode columns and one prompt's chunk by the gap's budget.
    // Then its logits rows, begin_pass and its first stage, or on the host that stage's place in `host`; nothing when no request has rows to add, which with nothing in flight throws rather than leaving the loop to spin.
    Formed form(size_t k, std::vector<std::shared_ptr<Request>>& active, std::vector<std::pair<size_t, size_t>>& host, Rows rows, const Plan& plan, size_t room, bool drafts) {
        Slot& f = slots_[k];
        entries_.clear();
        f.members.clear();
        f.wanting.clear();
        f.from.clear();
        f.rows.clear();
        f.first_row.clear();
        f.decoders = 0;
        f.want = 0;
        const auto add_entry = [&](const std::shared_ptr<Request>& r, const infer::BatchEntry& e) {
            entries_.push_back(e);
            r->fed_void_ = false;
            f.members.push_back(r);
            f.from.push_back(r->seq_.length());
            f.rows.push_back(e.n);
            if (!e.want_logits) return;
            entries_.back().argmax = device_pick(*r);
            entries_.back().skip = argmax_skip(*r);
            f.wanting.push_back(r);
            f.first_row.push_back(f.want);
            f.want += e.every_logits ? e.n : 1;
        };
        const auto ready = [&plan](const Request& r) { return !r.seq_.in_flight() && !r.stalled_ && r.finish_pending_.empty() && (!plan.alone || plan.alone == &r); };
        // A pass abandoned since (leave_flight, take_back) may have taken a member's images back with its rows.
        for (const auto& r : active)
            if (!r->seq_.in_flight()) cache_.give_lost_media(*r);
        // The share goes to the decoders that left flight earliest, so one held back takes the next pass; they join in order of first admission.
        std::vector<const Request*> waiting;
        size_t decoders = 0;
        for (const Slot& s : slots_) decoders += s.live ? s.decoders : 0;
        for (const auto& r : active)
            if (rows != Rows::prompt && !r->job_ && ready(*r) && decoding(*r)) waiting.push_back(r.get());
        decoders += waiting.size();
        const size_t share = std::min(plan.overlap ? plan.share : decode_share(decoders, plan.limit, model_.stage_count()), waiting.size());
        std::stable_sort(waiting.begin(), waiting.end(), [](const Request* a, const Request* b) { return a->landed_ < b->landed_; });
        waiting.resize(share);
        // A decoding request with drafts takes a verify entry, its last pick then the drafts, every row's logits, extent 1, in the decode columns the pass's decoders leave.
        std::vector<std::shared_ptr<Request>> decoding_now;
        for (auto& r : active)
            if (std::find(waiting.begin(), waiting.end(), r.get()) != waiting.end()) decoding_now.push_back(r);
        // A pass takes prompt rows only from the plan's order or its quick prompt, so without them it carries decode rows alone and measures the plain width.
        const bool plain = rows == Rows::generated || (rows == Rows::all && plan.order.empty());
        // Prompts not yet decoding wait behind every millisecond a verify adds, so the price weighs them (spec::draft_depths).
        size_t prompts = 0;
        for (const auto& r : active) prompts += !r->job_ && r->seq_.length() + 1 < history_tokens(*r);
        // Behind a pass whose verifies left a prompt fewer rows than they took, the pass that takes a prompt's drafts nothing, so the two take turns.
        const bool turn = crowded_ && !plain && std::any_of(plan.order.begin(), plan.order.end(), [&](const std::shared_ptr<Request>& r) { return ready(*r) && Cache::image_stop(*r) > r->seq_.length(); });
        propose(decoding_now, drafts && !turn ? draft_columns(share, active.size()) : 0, plan.rotation, plain, prompts);
        held_pass(f, decoding_now);
        for (auto& r : decoding_now) {
            // A request whose chain went to the head stage's thread sits this pass out and verifies its drafts once they land.
            if (r->seq_.in_flight()) continue;
            if (r->verify_.size() > 1) {
                infer::BatchEntry e{&r->seq_, r->verify_.data(), r->verify_.size(), true, true};
                e.extent = 1, e.reply = true;
                add_entry(r, e);
            } else {
                infer::BatchEntry e{&r->seq_, &r->last_id_, 1, true};
                e.reply = true;
                add_entry(r, e);
            }
            ++f.decoders;
        }
        size_t budget = plain ? 0 : rows == Rows::quick ? plan.quick_rows : model_.pass_rows(), keeps = 0;
        const size_t taken = std::accumulate(f.rows.begin(), f.rows.end(), size_t(0));
        // A pass past the ubatch holds its rows, which none with a marked sequence can (Model::begin), so beside a verify the prompt gets what the ubatch has left.
        crowded_ = false;
        if (model_.holds_rows() && std::any_of(entries_.begin(), entries_.end(), [](const infer::BatchEntry& e) { return e.every_logits; })) {
            const size_t left = (size_t)model_.ubatch() - std::min((size_t)model_.ubatch(), taken);
            budget = std::min(budget, left);
            crowded_ = left < taken;
        }
        const size_t join_room = room - std::min(room, taken);
        const bool behind = room && first_stage_held();
        bool joined = false;
        // Whether the pass may keep a state inside a slice, which one that verifies drafts or holds an image's rows cannot (infer::BatchEntry::keep_rows), and whether an entry so far holds an image's rows or keeps a state inside its slice.
        const bool inside = model_.keeps_inside() && std::none_of(entries_.begin(), entries_.end(), [](const infer::BatchEntry& e) { return e.every_logits; });
        bool imaged = false, parted = false;
        size_t whole = 0;   // the budget before the pass's first slice
        // What r's cache lacks, one stretch's slice of at most `most` rows within the budget, and of at most `chunk` where no pass holds it beside the replies (holds_beside) or its rows are replayed.
        const auto slice = [&](const std::shared_ptr<Request>& r, size_t most, size_t chunk) {
            const size_t at = r->seq_.length(), end = history_tokens(*r), stop = Cache::image_stop(*r);
            if (at >= end || at >= stop) return;
            if (!whole) whole = budget;
            const RowClass& c = class_at(r->classes_, at);
            const bool replayed = c.extent == 1 && at < r->reached_;
            if (replayed || !holds_beside()) most = std::min(most, chunk);
            size_t n = std::min({c.end, end, stop, at + most}) - at;
            // A job's slice ends on a whole block where it can, so what it has read can be forked there.
            const size_t bt = model_.kv_block_tokens();
            if (r->job_ && (at + n) / bt * bt > at) n = (at + n) / bt * bt - at;
            // Where the pass takes no state inside a slice, one that would pass the request's checkpoint or its message boundary ends there; a slice that proves restored rows does too, and one ends at a checkpoint before the boundary it also reaches.
            const auto image = std::find_if(r->media_.begin(), r->media_.end(), [&](const auto& m) { return m.first + m.rows > at; });
            const auto shows = [&] { return image != r->media_.end() && image->first < at + n; };
            // Behind an entry that keeps a state inside its slice an image's rows take a later pass, which this prompt leads at the latest once the wait bound makes it due (next_prompt).
            if (parted && shows()) n = image->first > at ? image->first - at : 0;
            if (!n) return;
            const bool within = inside && !imaged && !shows() && !r->unproved_ && !r->prove_at_;
            const auto passes = [&](size_t stop) { return stop > at && stop < at + n; };
            if (passes(r->keep_at_) && (!within || (r->boundary_at_ > r->keep_at_ && r->boundary_at_ <= at + n))) n = r->keep_at_ - at;
            if (!within && passes(r->boundary_at_)) n = r->boundary_at_ - at;
            // And at the next position its proof compares at (prove).
            if (r->prove_at_ > at && r->prove_at_ < at + n) n = r->prove_at_ - at;
            if (replayed) {
                // Rows of extent 1 a resume computes again, generated tokens or a forked reply's: a pass takes at most kReplayRows of them, each costing 1 / kReplayRows of what the pass has for prompts, so a request gets one while that is untouched.
                // A one-token prompt read for the first time costs its row as any prompt does.
                const size_t cost = std::max<size_t>(1, whole / kReplayRows);
                n = std::min({n, kReplayRows, budget / cost});
                if (!n) return;
                budget -= std::min(budget, n * cost);
            } else {
                n = std::min(n, budget);
                budget -= n;
            }
            const auto reaches = [&](size_t stop) { return stop > at && stop <= at + n; };
            bool keep = false, bound = false;   // the checkpoint slots found for the request's checkpoint, or for its boundary alone, and for a boundary before that checkpoint
            const bool both = reaches(r->keep_at_) && reaches(r->boundary_at_) && r->boundary_at_ < r->keep_at_;
            if (reaches(r->keep_at_) || reaches(r->boundary_at_)) {
                keep = cache_.checkpoint_room(keeps, r->source_);
                keeps += keep;
                if (both && keep) {
                    bound = cache_.checkpoint_room(keeps, r->source_);
                    keeps += bound;
                    // With one slot for two states the slice ends at the boundary, whose state leaves the slot before the checkpoint takes it.
                    if (!bound) budget += at + n - r->boundary_at_, n = r->boundary_at_ - at;
                }
            }
            // The entry that ends a request's history wants the logits the next token is sampled from, a job's none, and every entry carries its stretch's extent, so its rows take the kernels and the streamed path that first computed them.
            infer::BatchEntry e{&r->seq_, token_ptr(*r, at), n, at + n == end && !r->job_};
            e.extent = c.extent;
            if (c.extent != 1) e.prompt = r->prompt_.size() - std::min(r->reused(), r->prompt_.size() - 1);
            e.keep = keep;
            if (keep) e.keep_rows = (reaches(r->keep_at_) ? r->keep_at_ : r->boundary_at_) - at;
            if (bound) e.bound_rows = r->boundary_at_ - at;
            imaged = imaged || shows();
            parted = parted || (keep && (e.keep_rows < n || bound));
            const bool boundary = reaches(r->boundary_at_);
            // The boundary's state goes to host memory once its pass retires (keep_boundary); where it and the checkpoint are one position, one state is both.
            if (boundary) {
                if (!e.keep) cache_.moved(Move::boundary_not_kept, "server: cache: the message boundary asked at %zu tokens was not kept (no checkpoint slot for it)", r->boundary_at_);
                r->boundary_kept_ = e.keep ? r->boundary_at_ : 0;
            }
            // The slice that ends a proof's path keeps its state there, which the proof compares.
            if (r->prove_state_ && r->prove_at_ == at + n && !e.keep) {
                e.keep = cache_.checkpoint_room(keeps, r->source_);
                keeps += e.keep;
            }
            add_entry(r, e);
        };
        // Prompt rows in the plan's order: while replies and prompts both wait one prompt's chunk, of the rows the gap's budget gives, and otherwise a slice of each in turn up to the ubatch.
        // A prompt in flight whose slice has committed the first stage continues in a pass of its own (continues); one at an image without rows spends its turn on a piece of that image's encode (docs/VISION.md, section 10).
        bool company;
        {
            std::lock_guard<std::mutex> lk(m_);
            company = !queue_.empty() || !paused_.empty();
        }
        const bool alone = active.size() == 1 && !active[0]->job_ && !company;
        // Who would wait behind a capped slice (slice_capped): an arrival admitted at once, or the fewest rows an admitted prompt yet to read a slice has left; and whether another admitted prompt has rows left (next_slice).
        const auto replying = [&](const Request& o) { return !o.gen_.empty() && o.seq_.length() + 1 >= history_tokens(o); };
        const bool admission_open = active.size() < max_seqs_ && !company;
        const auto other_prompts = [&](const Request& r, bool unread) {
            size_t fewest = SIZE_MAX;
            for (const auto& o : active)
                if (o.get() != &r && !o->job_ && !replying(*o) && (!unread || o->rows_at_ == Clock::time_point{}) && o->seq_.length() < history_tokens(*o))
                    fewest = std::min(fewest, history_tokens(*o) - o->seq_.length());
            return fewest;
        };
        const std::vector<std::shared_ptr<Request>> only_quick = rows == Rows::quick ? std::vector<std::shared_ptr<Request>>{plan.quick} : std::vector<std::shared_ptr<Request>>{};
        bool pass_planned = false;
        for (const auto& r : rows == Rows::quick ? only_quick : plan.order) {
            if (!budget) break;
            const bool continued = r->seq_.in_flight();
            if (continued && !(entries_.empty() && continues(*r))) continue;
            if (!continued && !ready(*r)) continue;
            // Beside a held pass a prompt too long to join it takes a pass of its own once the first stage is free, as the held prompt's next slice does.
            const bool joining = room && joins(*r);
            if (room && !joining && (behind || !entries_.empty())) continue;
            if (joining && !joined && !(budget = std::min(budget, join_room))) break;
            if (Cache::image_stop(*r) <= r->seq_.length()) {
                // Beside replies an encode takes the pieces a replies' pass meets as a prompt takes a chunk, by the chunk budget at a piece's measured time (encode_pieces).
                const size_t allowed = plan.overlap ? encode_pieces(plan.budget_ms, piece_ms_) : 0;
                if (encoded_ || continued || (plan.overlap && pieces_since_replies_ >= allowed)) continue;
                // Every piece while nothing else could use the stages; a health poll ends the run of pieces too, so the round boundary it waits for comes.
                size_t queued = 1;
                const auto more = [&] {
                    if (plan.overlap) return pieces_since_replies_ + queued < allowed && ++queued;
                    if (!alone || r->job_ || flying() || !entries_.empty() || r->cancel_.load()) return false;
                    std::lock_guard<std::mutex> lk(m_);
                    return arrivals_ == seen_ && !stopping_ && !live_requested_;
                };
                const Clock::time_point piece_start = Clock::now();
                if (cache_.encode_piece(*r, more)) {
                    pieces_host_ms_ += ms_since(piece_start);
                    pieces_since_replies_ += queued;
                    acted_ = encoded_ = true;
                    budget = 0;
                    break;
                }
                continue;
            }
            // No slice forms while a held pass keeps the first stage's scratch set: the slice would wait there unrecorded, and no replies' pass forms behind it (first_stage_held).
            if (!joining && model_.first_stage_kept()) continue;
            const size_t before = entries_.size();
            // Until the replies' pass is priced a chunk is one small step.
            // Beside replies the service rule's chunk; otherwise on a split the slice next_slice cuts after the passes in flight, which a lone prompt without prices takes as the cut that keeps every stage reading.
            const size_t left = history_tokens(*r) - r->seq_.length();
            const size_t newcomer = other_prompts(*r, true);
            const bool capped = slice_capped(admission_open, newcomer, left, ubatch_), others_ready = other_prompts(*r, false) != SIZE_MAX;
            // Off a pipelined split a prompt alone in its pass, with no newcomer waiting, takes the wider bound (kArrivalGapMs).
            const bool lone = !model_.pipelined() && !r->job_ && entries_.empty() && !slice_capped(false, newcomer, left, ubatch_);
            bool planned = false;
            const size_t most = plan.overlap || joining ? ubatch_ : slice_rows(*r, left, alone, capped, others_ready, lone ? kArrivalGapMs : kMaxStepGapMs, planned);
            // The quick prompt rides whole, or as the learning step while its price is not yet known; a chunk is the layout's slice.
            const size_t chunk = rows == Rows::quick ? plan.quick_rows : !plan.priced ? kPieceStep : plan.rows;
            slice(r, std::min(budget, most), plan.overlap ? chunk : most);
            if (entries_.size() == before) continue;
            if (planned && !plan.overlap && entries_.back().n == most) {
                ++r->slice_plan_idx_;
                pass_planned = true;
            } else {
                r->slice_plan_.clear();
                r->slice_finish_.clear();
                r->slice_plan_idx_ = 0;
            }
            r->rows_at_ = r->read_at_ = Clock::now();
            joined = joined || joining;
            // Beside replies one chunk is as long as their gap allows, but where a prompt is read whole its pass takes the other waiting prompts too, as without replies, and loads each expert once for all.
            if (continued || (plan.overlap && (rows == Rows::quick || !holds_beside())) || (room && !joining)) break;
        }
        if (entries_.empty()) return Formed::nothing;
        if (plain && f.members.size() > f.decoders) throw std::logic_error("server: a pass formed as decode rows alone took prompt rows");
        const bool continuing = f.members.front()->seq_.in_flight();
        const FedDraft fed_draft = fed_draft_;
        fed_draft_ = {};
        // A pass of replies alone, or with the prompts that join a held pass, goes between a chunk's groups in the replies' scratch, which holds its rows (join_rows).
        const bool apart = joined || (f.decoders > 0 && f.members.size() == f.decoders);
        f.base = take_rows(logit_rows_, k, f.want);
        if (f.base == logit_rows_.size) throw std::logic_error("server: no logits rows for a new pass");
        bool round_ran = false;
        size_t round_k = 0;
        const Clock::time_point round_start = Clock::now();
        const double round_start_ms = policy_.now_ms();
        if (fed_draft.r) {
            size_t verify_idx = SIZE_MAX;
            for (size_t e = 0; e < f.members.size(); ++e)
                if (f.members[e].get() == fed_draft.r) { verify_idx = e; break; }
            if (verify_idx != SIZE_MAX) {
                std::vector<uint32_t> drafted_out;
                infer::Model::DraftAsk ask{&fed_draft.r->seq_, fed_draft.r->last_id_, fed_draft.k, &drafted_out};
                const backend::Backend::HostTimes before = timed_ ? host_times() : backend::Backend::HostTimes{};
                bool verified = false;
                try {
                    verified = model_.draft_round(ctx_, k, ask, entries_.data(), entries_.size(), verify_idx, f.base, apart, [this] { quiet(); });
                } catch (const std::exception& e) {
                    // Before the note, which allocates.
                    const bool begun = ctx_.passes[k].in_flight;
                    if (begun) take_flight(f);
                    core::note("server: a draft round failed (%s)", e.what());
                    ++draft_failures_;
                    if (begun) {
                        price(f);
                        f.replies = f.decoders > 0 || joined;
                        f.joined = joined;
                        f.fed = false;
                        f.device_fed = false;
                        f.device_fed_k = 0;
                        const std::vector<size_t> taken = abandon(k);
                        fail_pass(active, k, e.what(), taken);
                        return Formed::pass;
                    }
                    // Undoing the pass may have left a member fewer rows or images than its entry was formed on, so the round is planned again, without drafts.
                    for (const auto& m : f.members) form_again(*m);
                    fed_draft.r->round_lost_ = true;
                    return Formed::undone;
                }
                if (verified) {
                    take_flight(f);
                    const auto past = std::find_if(drafted_out.begin(), drafted_out.end(), [&](uint32_t id) { return id >= model_.n_vocab(); });
                    const size_t valid_k = std::min(entries_[verify_idx].n - 1, (size_t)(past - drafted_out.begin()));
                    fed_draft.r->verify_.assign(1, fed_draft.r->last_id_);
                    fed_draft.r->verify_.insert(fed_draft.r->verify_.end(), drafted_out.begin(), drafted_out.begin() + (std::ptrdiff_t)valid_k);
                    f.rows[verify_idx] = entries_[verify_idx].n;
                    round_ran = true;
                    round_k = entries_[verify_idx].n - 1;
                    if (timed_) {
                        const backend::Backend::HostTimes after = host_times();
                        const double took = ms_since(round_start), ticket = after.ticket_ms - before.ticket_ms, slot = after.slot_ms - before.slot_ms,
                                     staging = after.staging_ms - before.staging_ms, write = after.write_ms - before.write_ms, own = took - ticket - slot - staging;
                        round_.receive_wait_ms += ticket;
                        round_.open_wait_ms += slot;
                        round_.staging_wait_ms += staging;
                        round_.relaying_ms += write;
                        round_.recording_ms += own - write;
                        formed_stages_ms_ += took;
                    }
                } else {
                    // Fallback to a plain decode row when the chain produced no drafts or no mark was free.
                    fed_draft.r->verify_.clear();
                    infer::BatchEntry plain_e{&fed_draft.r->seq_, &fed_draft.r->last_id_, 1, true};
                    if (device_pick(*fed_draft.r)) {
                        plain_e.argmax = true;
                        if (fed_draft.r->params_.ignore_eos) plain_e.skip = tok_.eos_id;
                    }
                    entries_[verify_idx] = plain_e;
                    f.rows[verify_idx] = 1;
                    f.want = 0;
                    f.first_row.clear();
                    for (size_t e = 0; e < entries_.size(); ++e) {
                        if (!entries_[e].want_logits) continue;
                        f.first_row.push_back(f.want);
                        f.want += entries_[e].every_logits ? entries_[e].n : 1;
                    }
                    f.base = take_rows(logit_rows_, k, f.want);
                    if (f.base == logit_rows_.size) throw std::logic_error("server: no logits rows for a new pass");
                }
            }
        }
        if (!round_ran) {
            model_.begin_pass(ctx_, k, entries_.data(), entries_.size(), f.base, apart);
            take_flight(f);
        }
        for (size_t e = 0; e < entries_.size(); ++e) {
            const Request& m = *f.members[e];
            const size_t next_at = f.from[e] + entries_[e].n;
            if (!m.job_ && next_at < m.prompt_.size()) {
                prefetch_prompt_lookups(m, next_at);
                break;
            }
        }
        price(f);
        prompt_passes_ += f.members.size() > f.decoders;
        f.pieces = 0;
        f.pieces_host_ms = 0;
        if (f.decoders) {
            f.pieces = pieces_since_replies_;
            f.pieces_host_ms = pieces_host_ms_;
            pieces_since_replies_ = 0;
            pieces_host_ms_ = 0;
        }
        continued_ += continuing;
        f.continues = continuing;
        f.replies = f.decoders > 0 || joined;
        f.joined = joined;
        f.fed = false;
        f.device_fed = round_ran;
        f.device_fed_k = round_k;
        // Measured as the price table keys it, so a one-row prompt slice is not taken for a decode row.
        f.generated = f.work.chunks.empty() ? f.work.decode_rows : 0;
        f.decode_ms = f.generated ? record_.decode_price(f.work.decode_key(), f.generated, plan.rotation) : 0;
        f.begun = round_ran ? round_start : Clock::now();
        f.begun_ms = round_ran ? round_start_ms : policy_.now_ms();
        f.slice_run.reset();
        f.slice_index = 0;
        if (model_.pipelined() && model_.stage_count() > 1) {
            if (f.members.size() == 1 && !f.decoders && !f.members[0]->job_ && f.work.chunks.size() == 1 && !f.work.decode_rows) {
                Request& m = *f.members[0];
                if (!m.slice_run_) {
                    m.slice_run_ = std::make_shared<SliceRun>();
                    m.slice_run_->stages = model_.stage_count();
                    m.slice_run_->prefill = model_.begin_slice_run();
                    m.slice_run_->began = f.begun;
                    if (pass_planned && m.slice_plan_idx_ == 1 && !m.slice_finish_.empty()) {
                        m.slice_run_->finish = m.slice_finish_;
                        m.slice_run_->calibrate = true;
                    }
                }
                const bool last_slice = f.from[0] + f.rows[0] >= history_tokens(m);
                {
                    std::lock_guard<std::mutex> slk(m.slice_run_->m);
                    if (!pass_planned) m.slice_run_->calibrate = false;
                    f.slice_index = m.slice_run_->slices.size();
                    m.slice_run_->slices.push_back({f.from[0], f.rows[0]});
                    m.slice_run_->busy.emplace_back(m.slice_run_->stages, -1.0);
                    m.slice_run_->stage_done.push_back(0);
                    if (last_slice) m.slice_run_->finalized = true;
                }
                f.slice_run = m.slice_run_;
                if (last_slice) {
                    m.slice_run_.reset();
                    m.slice_plan_.clear();
                    m.slice_finish_.clear();
                    m.slice_plan_idx_ = 0;
                }
            } else {
                for (size_t e = 0; e < f.members.size(); ++e) {
                    Request& m = *f.members[e];
                    if (!m.slice_run_) continue;
                    if (f.from[e] + f.rows[e] >= history_tokens(m)) {
                        record_.finish_slice_run(m.slice_run_, false, false);
                        m.slice_run_.reset();
                    } else {
                        std::lock_guard<std::mutex> slk(m.slice_run_->m);
                        m.slice_run_->calibrate = false;
                    }
                }
            }
        }
        if (round_ran) {
            acted_ = true;
            const auto sent = model_.stage_sent(ctx_, k);
            const auto waits = model_.stage_host_waits(ctx_, k);
            record_.post({f.formed, 0, f.work, f.predicted[0], f.begun, Clock::now(), waits.first, waits.second, sent.backend, sent.first, sent.sent});
            f.ran = 1;
        } else if (model_.stage_on_host(0)) {
            host.push_back({k, 0});
        } else {
            advance(active, k, 0);
        }
        return Formed::pass;
    }

    // The pass the model has just begun in f's slot is in flight here too, called before anything else may throw, so abort_all finds every pass the model holds.
    void take_flight(Slot& f) noexcept {
        f.live = true;
        f.formed = ++formed_;
        f.ran = 0;
    }

    // A pass's work as the price table keys it, each stage's predicted time and its rows by kind, for the service record (docs/SERVER.md, The price table); it changes nothing a pass holds.
    void price(Slot& f) {
        f.work = PassWork{};
        f.work.beside = join_rows(&f) > 0;
        RowKinds kinds;
        for (size_t e = 0; e < entries_.size(); ++e) {
            const infer::BatchEntry& x = entries_[e];
            const Request& m = *f.members[e];
            const size_t extent = x.extent ? x.extent : x.n;
            if (extent == 1) {
                f.work.decode(x.n, f.from[e]);
                f.work.verifies = f.work.verifies || x.n > 1;
            } else {
                const size_t id = class_ids_.emplace(model_.row_class(extent), class_ids_.size()).first->second;
                record_.class_extent(id, extent);
                f.work.chunk(id, x.n, f.from[e]);
                const size_t b = depth_band(f.from[e]);
                if (kinds.by_band.size() <= b) kinds.by_band.resize(b + 1, 0);
                kinds.by_band[b] += x.n;
            }
            if (m.job_) {
                kinds.reread += x.n;
            } else if (extent != 1) {
                kinds.prompt += x.n;
            } else if (f.from[e] < m.reached_) {
                kinds.recomputed += x.n;
            } else {
                kinds.decode += 1;
                kinds.drafts += x.n - 1;
            }
        }
        f.predicted.assign(model_.stage_count(), 0.0);
        for (size_t s = 0; s < f.predicted.size(); ++s) f.predicted[s] = record_.predict(s, f.work);
        record_.formed(kinds);
    }

    // Whether a request waits that this round may form a pass of beside one past the first stage, which this thread cannot do while it records; a job forms none beside a request.
    static bool to_form(const std::vector<std::shared_ptr<Request>>& active) {
        return std::any_of(active.begin(), active.end(), [](const std::shared_ptr<Request>& r) { return !r->job_ && !r->seq_.in_flight() && !r->stalled_ && !r->cancel_.load(); });
    }

    // Stage s of the pass in slot k; a failure has abandoned the pass in the model, and it fails that pass alone.
    void advance(std::vector<std::shared_ptr<Request>>& active, size_t k, size_t s) {
        // A stage whose device still holds another pass's rows waits for the round after that pass's next stage has taken them (Model::stage_held).
        if (model_.stage_held(ctx_, k, s)) return;
        // A stage with a thread records there what would overlap another pass: a stage that reads its rows always, a tensor group's always, a single device's while another pass is in flight.
        // So does a stage whose thread still holds items, after them, a held pass alone, which a short prompt may join before the stage ends, and past the first stage a pass alone while a request waits to form one.
        if (Recorder* r = plain_[s] && (model_.stage_reads(s) || model_.pass_held(ctx_, k) || recorded_apart(model_.stage_grouped(s), flights_live()) || busy_items(s) || (s > 0 && to_form(active))) ? recorders_[s].get() : nullptr) {
            // A stage records one pass at a time, but a replies' pass in the replies' scratch goes to a thread recording a chunk in groups as its one urgent post, taken between two groups (record); any other waits for a later round.
            // One with prompt rows goes only between a held pass's, where the thread runs the items queued before it, such as its history's restore, first.
            bool urgent = false;
            if (recording(s)) {
                if (!slots_[k].replies) return;
                std::lock_guard<std::mutex> lk(r->m);
                const bool refused = !model_.pass_apart(ctx_, k) || !r->takes_urgent(slots_[k].joined);
                if (refused) {
                    ++urgent_refused_;
                    return;
                }
                urgent = true;
            }
            acted_ = true;
            // The stage's blocks are taken here, on the thread that owns the pools; a pass that cannot have them fails alone, as a stage recorded inline does.
            try {
                model_.prepare_pass_stage(ctx_, k, s);
            } catch (const std::exception& e) {
                const std::vector<size_t> taken = abandon(k);
                fail_pass(active, k, e.what(), taken);
                return;
            }
            slots_[k].recording = true;
            {
                std::lock_guard<std::mutex> lk(r->m);
                Recorder::Post& post = urgent ? r->urgent : r->pass;
                post.slot = k;
                post.job = slots_[k].job = ++jobs_posted_;
                post.pass = slots_[k].formed;
                post.work = slots_[k].work;
                post.predicted_ms = slots_[k].predicted[s];
                post.wait_ms = slots_[k].wait_ms;
                // A chunk's stage is paced in layer groups while some request replies, so the replies' pass to come waits for a group and not the stage; a pass alone records whole.
                // A held pass is paced at every stage, whoever is active as it is posted, since a stage of it lasts long enough for a short prompt to come (joins).
                post.held = model_.pass_held(ctx_, k) && model_.apart_rows(ctx_);
                post.share = post.held ? beside_share(active, slots_[k]) : kReplyShare;
                post.stop = false;
                post.left = model_.stage_layers(s);
                post.paced = !urgent && !slots_[k].replies && (post.held || replying(active));
                post.slice_run = slots_[k].slice_run;
                post.slice_index = slots_[k].slice_index;
                post.posted = true;
            }
            r->cv.notify_all();
            return;
        }
        acted_ = true;
        const Clock::time_point start = timed_ ? Clock::now() : Clock::time_point{};
        const Clock::time_point begun = Clock::now();
        const backend::Backend::HostTimes before = timed_ ? host_times() : backend::Backend::HostTimes{};
        try {
            // Undoing the pass drains every device, which a stage being recorded on its thread must not see, so the recorders go quiet first.
            model_.run_pass_stage(ctx_, k, s, [this] { quiet(); });
        } catch (const std::exception& e) {
            fail_pass(active, k, e.what());
            return;
        }
        const auto sent = model_.stage_sent(ctx_, k);
        const auto waits = model_.stage_host_waits(ctx_, k);
        record_.post({slots_[k].formed, s, slots_[k].work, slots_[k].predicted[s], begun, Clock::now(), waits.first, waits.second, sent.backend, sent.first, sent.sent, {}, slots_[k].slice_run, slots_[k].slice_index});
        ++slots_[k].ran;
        if (!timed_) return;
        // The stage's time on the thread, apart from where it was held and its uploads; on the host that is the stage's own time.
        const backend::Backend::HostTimes after = host_times();
        const double took = ms_since(start), ticket = after.ticket_ms - before.ticket_ms, slot = after.slot_ms - before.slot_ms,
                     staging = after.staging_ms - before.staging_ms, write = after.write_ms - before.write_ms, own = took - ticket - slot - staging;
        round_.receive_wait_ms += ticket;
        round_.open_wait_ms += slot;
        round_.staging_wait_ms += staging;
        round_.relaying_ms += write;
        round_.recording_ms += own - write;
        if (model_.stage_on_host(s)) host_stage_ms_[s] += own;
        if (s == 0) formed_stages_ms_ += took;
    }

    // The host times of every stage's backend, summed.
    backend::Backend::HostTimes host_times() { return model_.host_times(); }

    // A timed round's end: its time, and every kReadRounds rounds each stage's device time since the last reading, which on a device waits for its queue, so the span a reading covers starts after it.
    // A reading is a call on the stage's devices, so it is taken on the stage's thread between its recordings (run_on).
    void end_round(Clock::time_point start) {
        static constexpr uint64_t kReadRounds = 32;
        round_.round_ms += ms_since(start);
        ++round_.rounds;
        const size_t S = model_.stage_count();
        if (round_.stage_ms.size() != S) {
            round_.stage_ms.assign(S, 0.0);
            std::fill(host_stage_ms_.begin(), host_stage_ms_.end(), 0.0);
            for (size_t s = 0; s < S; ++s) run_on(s, [&] { model_.stage_backend(s).device_ms(); });
            span_start_ = Clock::now();
            span_rows_ = 0;
        } else if (round_.rounds % kReadRounds == 0) {
            round_.span_ms += ms_since(span_start_);
            for (size_t s = 0; s < S; ++s) {
                double ms = 0;
                run_on(s, [&] { ms = model_.stage_backend(s).device_ms(); });
                round_.stage_ms[s] += model_.stage_on_host(s) ? host_stage_ms_[s] : std::max(ms, 0.0);
                host_stage_ms_[s] = 0;
            }
            round_.rows += span_rows_;
            span_rows_ = 0;
            span_start_ = Clock::now();
        }
        std::lock_guard<std::mutex> lk(m_);
        timing_ = round_;
    }

    // The pass in slot k after its last stage: each wanting row drawn with its request's own state on the sampling pool, the tokens pushed in entry order, then the pass ended and the slot given back.
    // A request cancelled in flight is not sampled: its history stays what the pass computed, which its donor keeps.
    void retire(std::vector<std::shared_ptr<Request>>& active, size_t k) {
        Slot& f = slots_[k];
        if (turn_to_ && std::any_of(f.members.begin(), f.members.end(), [&](const std::shared_ptr<Request>& m) { return m->admission_ == turn_to_; })) {
            const double ms = ms_since(turned_);
            swap_ms_ = kGrowth.change(changed_ms_, ms);
            changed_ms_ = ms;
            turn_to_ = 0;
        }
        // A fed pass's void rows, read before this retire marks those of the fed pass behind it.
        std::vector<char> gone(f.members.size(), 0);
        if (f.fed)
            for (size_t e = 0; e < f.members.size(); ++e) {
                gone[e] = f.members[e]->fed_void_;
                f.members[e]->fed_void_ = false;
            }
        try {
            if (on_retire) {
                Retired t;
                const std::vector<infer::BatchEntry>& entries = ctx_.passes[k].entries;
                for (size_t e = 0; e < f.members.size(); ++e) {
                    t.requests.push_back(f.members[e].get());
                    t.from.push_back(f.from[e]);
                    t.rows.push_back(f.rows[e]);
                    t.extent.push_back(entries[e].extent ? entries[e].extent : entries[e].n);
                    t.want.push_back(entries[e].want_logits);
                    t.every.push_back(entries[e].every_logits);
                }
                for (size_t w = 0; w < f.want; ++w) {
                    const float* row = model_.pass_logits(ctx_, k, w);
                    t.logits.emplace_back(row, row + ctx_.width);
                }
                on_retire(t);
            }
            // The scheduler thread waits for the logits and reads each request's state; the pool draws the rows, and every read of the pass's logits ends before end_pass gives them back.
            const Clock::time_point start = timed_ ? Clock::now() : Clock::time_point{};
            double waited = 0;
            uint64_t rows = 0, ids = 0;
            struct Back {
                size_t draw, i, row;
            };
            std::vector<Back> backs;
            draws_.clear();
            const uint32_t vocab = (uint32_t)ctx_.width;
            const bool argmax = model_.argmax_pass(ctx_, k);
            for (size_t w = 0; w < f.wanting.size(); ++w) {
                Request& r = *f.wanting[w];
                if (r.cancel_.load() || gone[w]) continue;
                const Clock::time_point read = timed_ ? Clock::now() : Clock::time_point{};
                // A plain argmax draw takes its rows' ids where the pass kept its rows on the device, and reads back only a row whose id it cannot take.
                Draw d{&r, nullptr, 0, {}, 0, {}, {}};
                const size_t n = r.verify_.empty() ? 1 : r.verify_.size();
                if (argmax) {
                    d.ids.resize(n);
                    d.reads.assign(n, nullptr);
                    for (size_t i = 0; i < n; ++i) {
                        d.ids[i] = model_.pass_argmax_id(ctx_, k, f.first_row[w] + i);
                        if (!infer::argmax_drawn(d.ids[i], vocab, r.params_, tok_.eos_id)) backs.push_back({draws_.size(), i, f.first_row[w] + i});
                    }
                    ids += n;
                } else {
                    d.row = model_.pass_logits(ctx_, k, f.first_row[w]);
                    const size_t waiting = r.params_.logprobs ? r.rows_waiting() : Request::kRowsWaiting;
                    d.copies = waiting < Request::kRowsWaiting ? Request::kRowsWaiting - waiting : 0;
                }
                if (device_pick(r)) rows += n;
                if (timed_) waited += ms_since(read);
                draws_.push_back(std::move(d));
            }
            // A row read back is a copy on the output device, which only the head stage's thread may ask while it records.
            if (!backs.empty()) {
                const Clock::time_point read = timed_ ? Clock::now() : Clock::time_point{};
                run_on(model_.stage_count() - 1, [&] {
                    for (const Back& b : backs) draws_[b.draw].reads[b.i] = model_.pass_logits(ctx_, k, b.row);
                });
                if (timed_) waited += ms_since(read);
            }
            const uint64_t reads = backs.size();
            if (rows) argmax_rows_ += rows;
            if (ids) argmax_ids_ += ids - reads;
            if (reads) argmax_reads_ += reads;
            samplers_.run(draws_.size(), [this](size_t i) { draw(draws_[i]); });
            for (Draw& d : draws_) step(d);
            // The fed pass behind this one took each request's id on the device: its row is void where the draw kept another id, or none, or the request ends.
            for (const Slot& n : slots_) {
                if (!n.live || !n.fed || n.formed <= f.formed) continue;
                for (const auto& m : n.members) {
                    const auto d = std::find_if(draws_.begin(), draws_.end(), [&](const Draw& x) { return x.r == m.get(); });
                    if (d == draws_.end() || d->sampled != 1 || d->ids.empty() || m->last_id_ != d->ids[0] || m->cancel_.load() || !m->finish_pending_.empty()) m->fed_void_ = true;
                }
            }
            if (timed_) {
                round_.logits_wait_ms += waited;
                round_.sampling_ms += ms_since(start) - waited;
                for (size_t n : f.rows) span_rows_ += n;
            }
            // A pass over rows read again alone is proved here, whether or not a row of it was drawn, and only it is in flight.
            if (std::any_of(f.members.begin(), f.members.end(), [](const std::shared_ptr<Request>& m) { return m->alone_to_ > 0; })) model_.prove_pass(ctx_, k);
        } catch (const std::exception& e) {
            const std::vector<size_t> taken = abandon(k);
            fail_pass(active, k, e.what(), taken);
            return;
        }
        for (size_t e = 0; e < f.members.size(); ++e)
            if (f.from[e] + f.rows[e] >= f.members[e]->alone_to_) f.members[e]->alone_to_ = 0;
        // A pass without logits retires once recorded, so while its prompt has the devices, or on one pass in flight, this thread waits for the pass before it to leave the last stage.
        // The devices keep this whole pass queued, and an arrival is seen before the prompt's other passes (docs/SERVER.md, The round).
        const bool waits = !f.want && (passes_ == 1 || !replying(active));
        if (waits && before_.backend) before_.backend->wait(before_.sent);
        before_ = waits ? model_.stage_sent(ctx_, k) : infer::Model::StageSent{};
        model_.end_pass(ctx_, k);
        // A void row of a fed pass leaves the history, which then holds what its request has published, as a pass formed on the host would have left it.
        if (f.fed) {
            for (size_t e = 0; e < f.members.size(); ++e) {
                Request& r = *f.members[e];
                if (!gone[e]) continue;
                try {
                    model_.retract(r.seq_, f.from[e]);
                } catch (const std::exception& ex) {
                    r.finish_pending_ = "error";
                    r.error_pending_ = ex.what();
                }
            }
        }
        uint64_t prefilled = 0;
        for (size_t e = f.decoders; e < f.members.size(); ++e) {
            Request& r = *f.members[e];
            if (!r.job_) {
                const size_t n = std::min(f.rows[e], r.prompt_.size() - std::min(f.from[e], r.prompt_.size()));
                r.prefilled_ += n;
                prefilled += n;
            }
        }
        if (prefilled) prefilled_total_ += prefilled;
        settle_verifies(k);
        // A pass's cost is the time the server gave it since the last pass retired, less the chains drafted meanwhile, which the price counts apart.
        Retirement& last = retirement_;
        const double now_ms = policy_.now_ms();
        const double since_retired = last.any ? ms_since(last.at) - last.chain_ms : std::numeric_limits<double>::infinity();
        const double since_retired_p = last.any ? (now_ms - last.at_ms) - last.chain_ms : std::numeric_limits<double>::infinity();
        const double took = std::min(ms_since(f.begun), since_retired);
        const double policy_took = policy_.has_clock() ? (since_retired_p > 0 ? std::min(now_ms - f.begun_ms, since_retired_p) : now_ms - f.begun_ms) : took;
        // A replies' pass that waited behind an image's pieces took their time beside its own, which the prices predicted; pieces run on this thread, before the pass began, took the time they held it.
        if (f.pieces) {
            double own = 0;
            for (double ms : f.predicted) own = std::max(own, ms);
            const double ms = std::max(own > 0 && took > own ? took - own : 0.0, f.pieces_host_ms);
            if (ms > 0) piece_ms_ = piece_ms_ > 0 ? 0.75 * piece_ms_ + 0.25 * ms / (double)f.pieces : ms / (double)f.pieces;
        }
        if (f.generated) {
            const bool was_plain = f.generated == f.decoders;
            const bool fed_behind = slots_.size() == 2 && slots_[1 - k].live && slots_[1 - k].fed;
            if (!was_plain) {
                size_t emitted = 0;
                for (const Draw& d : draws_) emitted = std::max(emitted, d.picks.size());
                if (emitted) policy_.stepped(emitted);
            }
            // A pass formed after the last one retired took the server the whole step since then, the host's time before it formed too, which a fed pass does not pay.
            const double step = policy_.has_clock() ? (last.any && since_retired_p > 0 ? since_retired_p : policy_took) : (last.any ? since_retired : took);
            // A plain pass held for drafts, or unfed for another reason within kFedLately passes of a fed one, is no plain price: what it took past the fed pass is the drafts' cost (DraftPolicy::unfed).
            const bool unfed = was_plain && !f.fed && (f.held || (last_fed_ && f.formed - last_fed_ <= kFedLately));
            // As in generate, a device-fed draft round observes its coupled chain+verify cost, and the unfed starter of a fed run is not timed as the plain resting price.
            if (f.device_fed) policy_.observe(f.generated, f.device_fed_k, 1, policy_took, false);
            else if (was_plain && !f.fed && fed_behind) {}
            else if (unfed) policy_.unfed(f.decoders, step);
            else policy_.observe(f.generated, 0, 0, f.fed ? policy_took : step, was_plain, f.decoders);
            if (!f.device_fed && f.decode_ms > 0 && !policy_.has_clock()) policy_.reconcile(f.decode_ms, took, f.work.verifies);
        } else {
            measure_prompt(f, since_retired);
        }
        last = Retirement{Clock::now(), now_ms, true, 0};
        // Rows a resume computed again are those below the longest history the cache has held, a verify's those its retract kept.
        size_t again = 0, job_rows = 0;
        for (size_t e = 0; e < f.members.size(); ++e) {
            Request& r = *f.members[e];
            // A pass in flight behind this one holds rows past this pass's, which it counts itself.
            const bool behind = std::any_of(slots_.begin(), slots_.end(), [&](const Slot& n) {
                return n.live && n.formed > f.formed && std::any_of(n.members.begin(), n.members.end(), [&](const std::shared_ptr<Request>& m) { return m.get() == &r; });
            });
            const size_t to = behind ? f.from[e] + f.rows[e] : r.seq_.length(), n = std::min(to, r.reached_) - std::min(f.from[e], r.reached_);
            r.recomputed_ += n;
            again += n;
            r.reached_ = std::max(r.reached_, to);
            r.landed_ = f.formed;
            if (r.first_pass_) {
                r.first_pass_ = false;
                std::lock_guard<std::mutex> lk(r.m_);
                ++r.restore_.first_passes;
                r.restore_.part(r.restore_.first_pass_ms, std::chrono::duration<double, std::milli>(Clock::now() - f.begun).count(), r.first_before_);
            }
            if (r.job_) job_rows += f.rows[e];
            if (e >= f.decoders) r.rows_at_ = Clock::now();
            // Only the pass whose rows reach the boundary holds its state: an earlier slice of a continued prompt retires first.
            if (r.boundary_kept_ && f.from[e] + f.rows[e] >= r.boundary_kept_) {
                // A state computed over rows restored from unproved files is kept by no one: prove keeps the one at its path's end once the proof has ended equal.
                if (!r.unproved_ || to != r.prove_at_) r.boundary_kept_ = 0;
                std::lock_guard<std::mutex> lk(m_);
                if (!r.cancel_.load() && !r.unproved_) cache_.asked_boundary(r);
                else model_.drop_boundary(r.seq_);
            }
            // A boundary held in a checkpoint slot goes to host memory once the first token is out.
            if (r.first_at_ != Clock::time_point{}) cache_.boundary_out(r, !r.cancel_.load());
        }
        if (again || job_rows) {
            std::lock_guard<std::mutex> lk(m_);
            recomputed_ += again;
            cache_.job_rows_read(job_rows);
        }
        vacate(k);
    }

    // Slot k is free again.
    void vacate(size_t k) {
        Slot& f = slots_[k];
        f.live = false;
        f.recording = false;
        f.fed = false;
        f.stopping = f.stopped = false;
        f.members.clear();
        f.wanting.clear();
        f.decoders = 0;
        f.want = 0;
        f.slice_run.reset();
        f.slice_index = 0;
    }

    // The rows a pass with `decoders` decode entries leaves for drafts: verify_rows_ past one a decoder, less the drafts in flight, at most draft_rows_; the price decides how many pay.
    // None while every seat is taken (`seated`) and a request is queued for one (docs/SERVER.md, Drafts).
    size_t draft_columns(size_t decoders, size_t seated) {
        if (!proposer_) return 0;
        if (seated >= max_seqs_) {
            std::lock_guard<std::mutex> lk(m_);
            if (!queue_.empty()) return 0;
        }
        const size_t free = verify_rows_ - std::min(verify_rows_, decoders);
        size_t flying = 0;
        for (const Slot& s : slots_)
            if (s.live)
                for (const auto& m : s.members) flying += m->verify_.empty() ? 0 : m->verify_.size() - 1;
        return std::min(free, draft_rows_ - std::min(draft_rows_, flying));
    }

    // The verifies of the decoding requests `rs` in the pass being formed, each in r.verify_ on a mark of its sequence, its last pick then its drafts, or empty for a decode entry.
    // Each drafts within the `columns`, its reservation and tokens left (spec::draft_length) and the price's gain (spec::draft_depths): from its own history where that convinces (spec::lookup_first), else from the proposer.
    void propose(const std::vector<std::shared_ptr<Request>>& rs, size_t columns, size_t rotation, bool plain, size_t prompts) {
        using infer::spec::Source;
        fed_draft_ = {};
        for (const auto& r : rs) r->verify_.clear(), r->wants_drafts_ = false;
        if (!proposer_) return;
        keeps_.clear();
        askers_.clear();
        policy_asks_.clear();
        chained_.clear();
        rooms_.clear();
        // A request whose chain landed verifies those drafts, within the columns and a free mark, and asks for none; drafts of another history are dropped.
        landed_.clear();
        for (const auto& r : rs) {
            if (r->chained_at_ == SIZE_MAX) continue;
            landed_.push_back(r.get());
            std::vector<uint32_t> d = std::move(r->chained_);
            const bool here = r->chained_at_ == r->seq_.length();
            r->chained_.clear();
            r->chained_at_ = SIZE_MAX;
            const auto past = std::find_if(d.begin(), d.end(), [&](uint32_t id) { return id >= model_.n_vocab(); });
            const size_t k = here ? std::min({columns, (size_t)(past - d.begin()), d.size()}) : 0;
            if (!k || !model_.mark(r->seq_)) continue;
            columns -= k;
            r->verify_.assign(1, r->last_id_);
            r->verify_.insert(r->verify_.end(), d.begin(), d.begin() + (std::ptrdiff_t)k);
        }
        // A request whose last pass kept every draft of one longer than a pass verifies takes its rest, within the columns and a free mark, and asks for none; elsewhere the draft ends.
        for (const auto& r : rs) {
            if (!r->long_draft_.pending() || std::find(landed_.begin(), landed_.end(), r.get()) != landed_.end()) continue;
            std::vector<uint32_t>& d = r->own_draft_;
            r->long_draft_.resume(d);
            const size_t at = r->seq_.length(), room = std::min(reserved_tokens(*r), token_limit());
            const size_t left = (size_t)r->params_.max_tokens - r->gen_.size(), positions = room > at ? room - at : 0;
            static const infer::spec::Acceptance fresh;
            const size_t k = r->job_ || !model_.can_draft(r->seq_) ? 0 : infer::spec::draft_length(d.size(), left, positions, d.size(), SIZE_MAX, fresh);
            if (!k || !columns || !model_.mark(r->seq_)) {
                drafted(*r, r->long_draft_.end(r->record_));
                continue;
            }
            const size_t now = r->long_draft_.split(d, k, std::min(columns, pass_drafts_));
            columns -= now;
            r->verify_.assign(1, r->last_id_);
            r->verify_.insert(r->verify_.end(), d.begin(), d.begin() + (std::ptrdiff_t)now);
            landed_.push_back(r.get());
        }
        const bool first = proposer_->after_lookup();
        // A draft longer than a pass verifies is asked for only on the host and where the pass has the columns of a whole pass for it.
        const size_t reach = columns && columns >= pass_drafts_ ? draft_max_ : columns;
        for (const auto& r : rs) {
            // A request resumed by a fork of its whole history decodes before any pass has fed its sequence, and drafts from the pass after (Model::can_draft).
            if (r->job_ || !model_.can_draft(r->seq_)) continue;
            if (std::find(landed_.begin(), landed_.end(), r.get()) != landed_.end()) continue;
            const size_t at = r->seq_.length(), room = std::min(reserved_tokens(*r), token_limit());
            const size_t left = (size_t)r->params_.max_tokens - r->gen_.size(), positions = room > at ? room - at : 0;
            infer::spec::Record& record = r->record_;
            record.requests(rs.size() + prompts, prompts);
            record.drafted = Source::proposer;
            size_t k = 0;
            // Its history goes into the ask it would be this pass's next asker of, where the proposer's ask finds it again.
            if (first) {
                if (asks_.size() <= askers_.size()) asks_.resize(askers_.size() + 1);
                std::vector<uint32_t>& history = asks_[askers_.size()].history;
                history.assign(r->prompt_.begin(), r->prompt_.end());
                history.insert(history.end(), r->gen_.begin(), r->gen_.end());
                asks_[askers_.size()].images = model_.image_rows(r->seq_);
                k = infer::spec::lookup_first(record, draft_max_, left, positions, reach, history, r->own_draft_, asks_[askers_.size()].images);
            }
            if (!k && !r->round_lost_)
                k = proposer_->fit(infer::spec::draft_length(draft_max_, left, positions, proposer_->on_device() ? std::min(columns, pass_drafts_) : reach, proposer_->block(), record.proposer),
                                   positions);
            if (!k) continue;
            // The server's record of a history bucket starts from a shorter one's as the request's does (spec::Record::seed).
            if (record.drafted == Source::lookup) {
                std::lock_guard<std::mutex> lk(m_);
                tally_.seed(record.bucket);
            }
            const infer::spec::Acceptance* prior = rs.size() > 1 ? &tally_.at(record.drafted, record.bucket) : nullptr;
            const bool is_chained = record.drafted == Source::proposer;
            const size_t blk = proposer_->block();
            policy_asks_.push_back({&record, prior, k, is_chained, is_chained && (blk == SIZE_MAX || blk == 1), is_chained && queues_chains()});
            chained_.push_back(is_chained);
            rooms_.push_back(positions);
            askers_.push_back(r.get());
        }
        size_t deepest = 0;
        for (const auto& r : rs) deepest = std::max(deepest, r->seq_.length());
        const size_t band = depth_band(deepest) + (join_rows() ? kBesideBands : 0);
        overlay_ms_.clear();
        double plain_ms = 0;
        if (priced_ && !policy_asks_.empty() && !policy_.has_clock()) {
            size_t most = rs.size();
            for (const auto& a : policy_asks_) most += a.cap;
            overlay_ms_ = record_.decode_curve(band + kVerifyBands, most, rotation);
            plain_ms = record_.decode_curve(band, rs.size(), rotation)[rs.size()];
        }
        const bool verifying = std::any_of(rs.begin(), rs.end(), [](const std::shared_ptr<Request>& r) { return r->verify_.size() > 1; });
        const bool force_plain = priced_ && plain && !policy_asks_.empty() && !verifying && !policy_.has_clock() && record_.decode_aged(band, rs.size());
        policy_.plan(rs.size(), policy_asks_, takes_, keeps_, (double)flights_live(), overlay_ms_.empty() ? nullptr : &overlay_ms_, force_plain, plain_ms, !policy_.has_clock(), prompts);
        // A model that keeps a state holds as many marks as its fit gave, some held by verifies in flight, and a request without one drafts nothing, so no more draft than are free.
        // Both are shared with the requests in flight that wanted drafts when last asked, by count and by turns.
        size_t held = 0, here = 0, away = 0, oldest = SIZE_MAX, waited = SIZE_MAX;
        for (const Slot& s : slots_)
            if (s.live)
                for (const auto& m : s.members) {
                    held += !m->verify_.empty();
                    if (m->wants_drafts_) ++away, waited = std::min(waited, m->drafted_turn_);
                }
        for (size_t i = 0; i < askers_.size(); ++i)
            if ((askers_[i]->wants_drafts_ = takes_[i] > 0)) ++here, oldest = std::min(oldest, askers_[i]->drafted_turn_);
        const size_t all = model_.mark_slots();
        const bool goes_first = oldest <= waited;
        const size_t marks = std::min(all > held ? all - held : 0, pass_part(all, here, away, goes_first));
        const size_t rows = std::min(columns, pass_part(verify_rows_ - std::min(verify_rows_, rs.size()), here, away, goes_first));
        // A draft longer than a pass verifies takes a whole pass's rows here and keeps its length where it got them all (long_draft_).
        wants_ = takes_;
        for (size_t& k : takes_) k = std::min(k, pass_drafts_);
        turns_.clear();
        for (const Request* r : askers_) turns_.push_back(r->drafted_turn_);
        share_drafts(keeps_, turns_, rows, marks, takes_);
        ++draft_turn_;
        for (size_t i = 0; i < askers_.size(); ++i) {
            if (!takes_[i]) continue;
            askers_[i]->drafted_turn_ = draft_turn_;
            columns -= takes_[i];
            if (takes_[i] == pass_drafts_) takes_[i] = wants_[i];
        }
        // A chain's asks take its longest ask's rows (Model::draft_begin), so an ask whose room cannot hold them sits the chain out and decodes.
        size_t longest = 0;
        for (size_t i = 0; i < askers_.size(); ++i)
            if (chained_[i]) longest = std::max(longest, takes_[i]);
        for (size_t i = 0; i < askers_.size(); ++i)
            if (chained_[i] && takes_[i] && proposer_->fit(longest, rooms_[i]) < longest) {
                columns += std::min(takes_[i], pass_drafts_);
                takes_[i] = 0;
            }
        // The requests that draft: `asked_[i]` is request i's place among the proposer's asks, or none for a draft of its own history.
        size_t n = 0, chains = 0, steps = 0;
        asked_.assign(askers_.size(), SIZE_MAX);
        for (size_t i = 0; i < askers_.size(); ++i) {
            if (!takes_[i]) continue;
            ++n;
            if (!chained_[i]) continue;
            Request& r = *askers_[i];
            if (asks_.size() <= chains) asks_.resize(chains + 1);
            infer::spec::Proposer::Ask& a = asks_[chains];
            a.seq = &r.seq_;
            if (first) {
                if (chains != i) {
                    std::swap(a.history, asks_[i].history);
                    std::swap(a.images, asks_[i].images);
                }
            } else {
                a.history.assign(r.prompt_.begin(), r.prompt_.end());
                a.history.insert(a.history.end(), r.gen_.begin(), r.gen_.end());
                a.images = model_.image_rows(r.seq_);
            }
            a.k = takes_[i];
            asked_[i] = chains++;
            steps = std::max(steps, a.k);
        }
        if (!n) return;
        // A draft is an optimisation: one that fails costs its pass the proposer's drafts and no request.
        // A chain on the head's devices is queued to the head stage's thread where the other stages can go on (queues_chains), and on one stage with a thread it runs there, between two layers of a held pass; elsewhere it runs here.
        const bool device_fed_chain = chains == 1 && proposer_->feeds_verify() && model_.stage_count() == 1 && !model_.stage_on_host(0) && idle(0);
        bool failed = false, queued = false;
        if (chains && !device_fed_chain) {
            const Clock::time_point start = Clock::now();
            const double start_ms = policy_.now_ms();
            try {
                if (queues_chains() || (proposer_->on_head() && recorders_.back() && plain && !prompts && chains == rs.size())) {
                    queued = queue_chain(chains, steps);
                } else if (proposer_->on_head() && recorders_.back() && recorders_.size() == 1) {
                    run_on(0, [&] { proposer_->draft_all(asks_.data(), chains); });
                } else if (proposer_->on_device() && (!proposer_->on_head() || recorders_.back())) {
                    const Held still(*this);
                    proposer_->draft_all(asks_.data(), chains);
                } else {
                    proposer_->draft_all(asks_.data(), chains);
                }
            } catch (const std::exception& e) {
                core::note("server: a draft failed and its pass runs without the proposer's drafts (%s)", e.what());
                ++draft_failures_;
                failed = true;
            }
            const double chain = ms_since(start);
            const double policy_chain = policy_.has_clock() ? policy_.now_ms() - start_ms : chain;
            if (!failed && !queued && steps <= pass_drafts_) policy_.observe(0, steps, chains, policy_chain);
            round_.drafting_ms += chain;
            formed_chains_ms_ += chain;
            retirement_.chain_ms += policy_chain;
        }
        for (size_t i = 0; i < askers_.size(); ++i) {
            if (!takes_[i] || (chained_[i] && (failed || queued))) continue;
            Request& r = *askers_[i];
            if (chained_[i] && device_fed_chain) {
                fed_draft_ = {&r, takes_[i]};
                r.verify_.assign(takes_[i] + 1, 0);
                r.verify_[0] = r.last_id_;
                continue;
            }
            const std::vector<uint32_t>& d = chained_[i] ? asks_[asked_[i]].out : r.own_draft_;
            // A draft past the vocabulary, and those after it, are not fed: a verify needs nothing a decode does not.
            const auto past = std::find_if(d.begin(), d.end(), [&](uint32_t id) { return id >= model_.n_vocab(); });
            const size_t k = std::min(takes_[i], (size_t)(past - d.begin()));
            // A mark is the model's bookkeeping and waits on no device but the history's own tickets, so it needs no hold of the recorders.
            if (!k || !model_.mark(r.seq_)) continue;
            const size_t now = r.long_draft_.split(d, k, pass_drafts_);
            r.verify_.assign(1, r.last_id_);
            r.verify_.insert(r.verify_.end(), d.begin(), d.begin() + (std::ptrdiff_t)now);
        }
    }

    // The positions request r's reserved blocks hold in every pool.
    size_t reserved_tokens(const Request& r) const {
        if (r.need_.empty()) return 0;
        size_t n = SIZE_MAX;
        for (size_t s = 0; s < r.need_.size(); ++s) n = std::min(n, r.need_[s] * pools_.block_tokens[s]);
        return n;
    }

    // After slot k's pass has ended, each verify's history goes back to what the run without drafts holds, the last pick and the drafts its picks kept, before anything parks, pauses or forks it (docs/SPECULATIVE.md, section 3).
    // A request cancelled in flight keeps its last pick alone, and a retract whose rerun fails ends the request with the error.
    void settle_verifies(size_t k) {
        Slot& f = slots_[k];
        const Clock::time_point start = timed_ ? Clock::now() : Clock::time_point{};
        for (size_t e = 0; e < f.members.size(); ++e) {
            Request& r = *f.members[e];
            if (r.verify_.empty()) continue;
            size_t keep = f.from[e] + 1;
            bool drawn = false;
            for (const Draw& d : draws_)
                if (d.r == &r) keep = f.from[e] + d.sampled, drawn = true;
            const size_t k_drafts = r.verify_.size() - 1;
            r.verify_.clear();
            try {
                // The rerun goes to the state stages' threads behind the verify; the lengths change here, and the mark goes back once the rerun has run (release_settled).
                model_.retract(r.seq_, keep, [this, &r](infer::Model::StageItem it) { defer_item(&r, std::move(it)); });
                model_.release_settled(r.seq_);
            } catch (const std::exception& ex) {
                r.finish_pending_ = "error";
                r.error_pending_ = ex.what();
                continue;
            }
            // A drawn verify's drafts went to the tally as their draft ended (step); one with no draw ends its draft here.
            if (!drawn) drafted(r, r.long_draft_.end(r.record_), k_drafts);
        }
        if (timed_) round_.settling_ms += ms_since(start);
    }

    // A stage's thread: it records the pass the round hands it (advance) and decides nothing, and the round takes what it did (collect); a failure is the scheduler's thread's to undo.
    struct Recorder {
        Recorder(std::mutex& mutex, infer::StageLanes::Lane& lane) : m(mutex), cv(lane.cv) {}
        struct Post {
            bool posted = false;
            bool paced = false;      // recorded in layer groups, infer::queued_groups queued ahead, the urgent post taken between two of them
            bool held = false;       // a held pass's, between whose groups the stage's items run too
            bool stop = false;       // whether a held pass's recording ends before its next layer (Scheduler::stop_passes)
            size_t left = 0;         // of the stage's layers, those not recorded whole yet (Scheduler::held_left)
            size_t slot = 0;
            uint64_t job = 0;        // the hand-over, which the recording's end names
            uint64_t pass = 0;       // the pass's formation order, work and predicted stage time, for the service record
            PassWork work;
            double predicted_ms = 0;
            double wait_ms = std::numeric_limits<double>::infinity();   // the device time a paced stage keeps queued within (Model::pace_pass_stage)
            double share = kReplyShare;   // of the device's time, what the passes let in take at most within a held one's stage (Scheduler::beside_share)
            std::shared_ptr<SliceRun> slice_run;
            size_t slice_index = 0;
        };
        struct End {
            size_t slot = 0;
            uint64_t job = 0;
            bool failed = false;
            std::string error;
            bool stopped = false;    // it ended at the round's word (Post::stop) and nothing failed
        };
        // Device work of a request outside a pass (infer::Model::StageItem) or a drafter's chain, queued on the scheduler's thread in formation order.
        // An item with `then` reports to the round whether or not it threw, and the round calls `then` with its error; one without reports only a failure, which ends its request.
        struct Item {
            const Request* r = nullptr;
            std::function<void()> run;
            std::function<void(const std::string&)> then{};
        };
        struct ItemEnd {
            const Request* r = nullptr;
            std::string error;
            std::function<void(const std::string&)> then;
        };
        // Whether the thread takes one more post between two groups of the pass it records: a paced one's, and for a pass with prompt rows (`joined`) a held one's; under `m`.
        bool takes_urgent(bool joined) const { return pass.posted && pass.paced && !urgent.posted && (!joined || pass.held); }
        std::mutex& m;                 // its lane's
        std::condition_variable& cv;   // its lane's wake (infer::StageLanes)
        Post pass;                     // under m
        Post urgent;                   // under m: a replies' pass's stage, posted while `pass` records a chunk in groups and recorded between two of them, or whole once the thread is idle
        std::vector<End> ends;         // under m, the recordings ended since the round last collected
        std::deque<Item> items;        // under m, waiting
        bool item_running = false;     // under m
        std::vector<ItemEnd> reports;  // under m, items that threw or report since the round last collected
    };

    // One item on its stage's thread; a failure is its request's alone, which the round ends, and a chain's end is the round's.
    void run_item(Recorder& rec, std::unique_lock<std::mutex>& lk) {
        Recorder::Item it = std::move(rec.items.front());
        rec.items.pop_front();
        rec.item_running = true;
        lk.unlock();
        std::string error;
        try {
            it.run();
        } catch (const std::exception& e) {
            error = e.what();
        }
        lk.lock();
        rec.item_running = false;
        const bool report = !error.empty() || it.then;
        if (report) rec.reports.push_back({it.r, error, std::move(it.then)});
        rec.cv.notify_all();
        lk.unlock();
        if (report) wake();
        lk.lock();
    }

    // Whether a chain goes to the head stage's thread: on one stage it and the others' pass would only take turns on the same devices, and its requests would lose that pass.
    bool queues_chains() const { return proposer_->on_head() && recorders_.back() && recorders_.size() > 1; }

    // A drafter's chain on the head stage's thread (infer::Model::Chain): begun here, recorded there behind the work queued before it, and ended by the round once it has run.
    struct Chaining {
        std::vector<infer::spec::Proposer::Ask> asks;
        std::vector<Request*> rs;             // asks[i]'s request
        std::unique_ptr<infer::Model::Chain> chain;
        size_t steps = 0;
        double record_ms = 0;                 // the head stage's thread's, read once it has reported
        bool ended = false;
    };

    // The first `chains` of asks_ as one chain on the head stage's thread, each request in flight until it ends; false where none drafts.
    bool queue_chain(size_t chains, size_t steps) {
        auto c = std::make_shared<Chaining>();
        c->rs.assign(chains, nullptr);
        for (size_t i = 0; i < askers_.size(); ++i)
            if (asked_[i] != SIZE_MAX) c->rs[asked_[i]] = askers_[i];
        c->asks.resize(chains);
        for (size_t i = 0; i < chains; ++i) std::swap(c->asks[i], asks_[i]);
        c->steps = steps;
        c->chain = proposer_->begin_all(c->asks.data(), chains);
        if (!c->chain) return false;
        chains_.push_back(c);
        Recorder& rec = *recorders_.back();
        infer::Model::Chain* chain = c->chain.get();
        double* ms = &c->record_ms;
        {
            std::lock_guard<std::mutex> lk(rec.m);
            rec.items.push_back({nullptr, [this, chain, ms] {
                                     const Clock::time_point start = Clock::now();
                                     model_.draft_record(*chain);
                                     *ms = ms_since(start);
                                 },
                                 [this, c](const std::string& error) { end_chain(*c, error); }});
        }
        rec.cv.notify_all();
        return true;
    }

    // A chain's end: its requests out of flight, each with the drafts its next pass verifies, or none where the chain failed.
    void end_chain(Chaining& c, const std::string& error) {
        if (c.ended) return;
        c.ended = true;
        const auto at = std::find_if(chains_.begin(), chains_.end(), [&](const std::shared_ptr<Chaining>& x) { return x.get() == &c; });
        const std::shared_ptr<Chaining> held = *at;
        chains_.erase(at);
        const Clock::time_point start = Clock::now();
        model_.draft_end(*c.chain);
        const double end_ms = ms_since(start);
        const bool drafted = c.chain->recorded;
        if (drafted) policy_.observe(0, c.steps, c.rs.size(), c.record_ms + end_ms);
        else {
            core::note("server: a draft failed and its requests decode without the proposer's drafts (%s)", error.empty() ? "abandoned" : error.c_str());
            ++draft_failures_;
        }
        for (size_t i = 0; i < c.rs.size(); ++i) {
            Request& r = *c.rs[i];
            r.chained_at_ = r.seq_.length();
            r.chained_ = drafted ? std::move(c.asks[i].out) : std::vector<uint32_t>{};
        }
        const double ms = ms_since(start);
        round_.drafting_ms += ms;
        retirement_.chain_ms += c.record_ms + ms;
    }

    // Request r's work outside a pass on a stage: queued to the stage's thread, or run here where the stage has none.
    void defer_item(const Request* r, infer::Model::StageItem it) {
        Recorder* rec = it.stage < recorders_.size() ? recorders_[it.stage].get() : nullptr;
        if (!rec) {
            it.run();
            return;
        }
        // A restore's part that fails is the history gone, which the round meets in every holder of it (history_failed); every part of a copy reports, so the round wakes for what waited on it (Cache::promote).
        std::function<void(const std::string&)> then;
        if (it.restore) then = [this, tag = it.restore](const std::string& error) {
            if (!error.empty()) failed_restores_.push_back({tag, error});
        };
        else if (!r) then = [](const std::string&) {};
        {
            std::lock_guard<std::mutex> lk(rec->m);
            rec->items.push_back({r, std::move(it.run), std::move(then)});
        }
        rec->cv.notify_all();
    }

    // Work on stage s's devices that this thread waits for: an item on the stage's thread, behind what it was given before, or run here where the stage has none.
    // The other stages' threads go on recording; this thread waits as it would on the stage's ticket, its own state untouched meanwhile.
    void run_on(size_t s, const std::function<void()>& work) {
        Recorder* rec = s < recorders_.size() ? recorders_[s].get() : nullptr;
        if (!rec) {
            work();
            return;
        }
        auto done = std::make_shared<std::promise<void>>();
        std::future<void> ran = done->get_future();
        {
            std::lock_guard<std::mutex> lk(rec->m);
            rec->items.push_back({nullptr, [work, done] {
                try {
                    work();
                    done->set_value();
                } catch (...) {
                    done->set_exception(std::current_exception());
                }
            }});
        }
        rec->cv.notify_all();
        // The stage's thread may end a recording meanwhile, which tells the round without this thread's lock only while it waits so (wake).
        ++quieting_;
        ran.wait();
        --quieting_;
        ran.get();
    }

    // The earlier of two times the round wakes at, either possibly none.
    static std::optional<Clock::time_point> soonest(std::optional<Clock::time_point> a, std::optional<Clock::time_point> b) {
        if (!a) return b;
        if (!b) return a;
        return std::min(*a, *b);
    }

    // Whether stage s has no thread, or one with nothing to record or run, so this thread may work on the stage's devices.
    bool idle(size_t s) {
        Recorder* rec = recorders_[s].get();
        if (!rec) return true;
        std::lock_guard<std::mutex> lk(rec->m);
        return !rec->pass.posted && !rec->urgent.posted && rec->items.empty() && !rec->item_running;
    }

    // Whether stage s's thread holds an item, waiting or running.
    bool busy_items(size_t s) {
        Recorder* rec = s < recorders_.size() ? recorders_[s].get() : nullptr;
        if (!rec) return false;
        std::lock_guard<std::mutex> lk(rec->m);
        return !rec->items.empty() || rec->item_running;
    }

    // One recording of the pass posted to stage s (`urgent` the urgent post's), on its lane's thread under the stage's lock (infer::StageLanes): whole, or paced a layer group at a time with the urgent post taken between two groups.
    // Before a group the thread waits beside the devices until fewer groups are queued than infer::queued_groups gives (Model::pace_pass_stage), and records the urgent post first where its input has arrived (Model::pass_interleaves).
    void record(Recorder& r, size_t s, std::unique_lock<std::mutex>& lk, bool urgent) {
        const Recorder::Post taken = urgent ? r.urgent : r.pass;
        lk.unlock();
        Recorder::End end{taken.slot, taken.job, false, {}};
        const Clock::time_point begun = Clock::now();
        bool alone = true;
        // A held pass takes the urgent post between two waves of a step's experts, too.
        const infer::Model::Between between{[&] { return apart_to_come_.load(); },
                                            [&] {
                                                const std::lock_guard<std::mutex> own(r.m);
                                                return r.urgent.posted && model_.pass_interleaves(ctx_, r.urgent.slot) ? r.urgent.slot : SIZE_MAX;
                                            },
                                            [&] {
                                                lk.lock();
                                                // What was queued before that pass formed goes first, such as its history's restore.
                                                while (!r.items.empty()) run_item(r, lk);
                                                ++urgent_taken_;
                                                alone = false;
                                                record(r, s, lk, true);
                                                lk.unlock();
                                            },
                                            taken.share,
                                            [&] {
                                                const std::lock_guard<std::mutex> own(r.m);
                                                return r.pass.stop;
                                            }};
        try {
            for (bool done = false; !done;) {
                if (taken.paced) {
                    lk.lock();
                    while (taken.held && !r.items.empty()) run_item(r, lk);
                    lk.unlock();
                    model_.pass_between(ctx_, taken.slot, between);
                    model_.pace_pass_stage(ctx_, taken.slot, taken.wait_ms);
                }
                done = model_.record_pass_stage(ctx_, taken.slot, s, taken.paced ? 1 : 0, taken.held ? &between : nullptr);
                if (!taken.held || done) continue;
                const std::lock_guard<std::mutex> own(r.m);
                r.pass.left = model_.open_layers(ctx_, taken.slot);
            }
            const auto sent = model_.stage_sent(ctx_, taken.slot);
            const auto waits = model_.stage_host_waits(ctx_, taken.slot);
            record_.post({taken.pass, s, taken.work, taken.predicted_ms, begun, Clock::now(), waits.first, waits.second, sent.backend, sent.first, sent.sent, model_.stage_spans(ctx_, taken.slot), taken.slice_run, taken.slice_index, alone});
        } catch (const infer::Model::PassStopped&) {
            end.stopped = true;
        } catch (const std::exception& e) {
            end.failed = true;
            end.error = e.what();
        }
        lk.lock();
        auto& post = urgent ? r.urgent : r.pass;
        post.posted = false;
        post.slice_run.reset();
        r.ends.push_back(std::move(end));
        r.cv.notify_all();
        lk.unlock();
        wake();
        lk.lock();
    }

    static bool replying(const Request& r) { return !reads_prompt(r.gen_.size(), r.seq_.length(), history_tokens(r)); }
    // Whether a request of a client is generating, its prompt read.
    static bool replying(const std::vector<std::shared_ptr<Request>>& active) {
        return std::any_of(active.begin(), active.end(), [](const std::shared_ptr<Request>& r) { return !r->job_ && replying(*r); });
    }
    // How a turn-end write beyond the host tier may go this round (Cache::flush_one): whole while nothing runs or waits, a piece at a time beside prompts alone, and beside replies none but an awaited write.
    // A write starved so is lost when its donor goes, which the health counts (docs/SERVER.md, The service rule).
    Cache::WriteTurn write_turn(const std::vector<std::shared_ptr<Request>>& active) const {
        if (!requests(active) && queue_.empty() && paused_.empty()) return Cache::WriteTurn::whole;
        return replying(active) ? Cache::WriteTurn::none : Cache::WriteTurn::piece;
    }

    // A recording's end told to the round without waiting for the scheduler's lock, which the scheduler may hold while it waits for this very recorder (quiet).
    // The round's waits read the ends themselves; the lock is passed through, by a spin that yields, so an end is not put between a wait's look and its sleep.
    void wake() {
        while (!quieting_.load()) {
            if (m_.try_lock()) {
                m_.unlock();
                break;
            }
            std::this_thread::yield();
        }
        cv_.notify_all();
    }

    // Whether a recorder has ended a recording the round has not collected; under the lock.
    bool ended() const {
        for (const auto& rec : recorders_) {
            if (!rec) continue;
            std::lock_guard<std::mutex> lk(rec->m);
            if (!rec->ends.empty() || !rec->reports.empty()) return true;
        }
        return false;
    }

    // Whether a pass is being recorded at stage s.
    bool recording(size_t s) const {
        return std::any_of(slots_.begin(), slots_.end(), [&](const Slot& k) { return k.live && k.recording && k.ran == s; });
    }
    // Whether a pass waits for the first stage's recorder or is being recorded there, so that no other is formed behind it.
    bool first_stage_held() const {
        return recorders_[0] && std::any_of(slots_.begin(), slots_.end(), [&](const Slot& k) { return k.live && k.ran == 0; });
    }
    // Whether every pass at the first stage is a chunk its thread records in layer groups with no urgent post yet, so a replies' pass formed now, or one that joins a held pass, is taken between two groups.
    bool first_stage_paced(bool joining) const {
        Recorder* r = recorders_[0].get();
        if (!r) return false;
        std::lock_guard<std::mutex> lk(r->m);
        if (!r->takes_urgent(joining)) return false;
        for (size_t k = 0; k < slots_.size(); ++k)
            if (slots_[k].live && slots_[k].ran == 0 && (k != r->pass.slot || !slots_[k].recording || slots_[k].replies)) return false;
        return true;
    }
    // Whether a prompt's own pass is a held one (Model::pass_held) with the replies' passes between its waves, so beside replies a slice of any length is the one it is alone and no chunk (docs/SERVER.md, The round).
    bool holds_beside() const { return passes_ > 1 && model_.apart_rows(ctx_) && model_.holds_rows(); }
    // Whether a pass that goes between a held one's waves may come while that is recorded (Model::Between::expected): some reply runs, or a short prompt waits that may join.
    bool apart_to_come(const std::vector<std::shared_ptr<Request>>& active) const {
        const size_t room = model_.apart_rows(ctx_);
        return room && std::any_of(active.begin(), active.end(), [&](const std::shared_ptr<Request>& r) {
                   return !r->job_ && !r->cancel_.load() && (replying(*r) || (r->seq_.length() < history_tokens(*r) && joins(*r)));
               });
    }
    // The rows a pass may take that joins a held pass in flight, between whose groups each stage records it (advance), 0 where none is held but `own`.
    size_t join_rows(const Slot* own = nullptr) const {
        for (size_t k = 0; k < slots_.size(); ++k)
            if (&slots_[k] != own && slots_[k].live && slots_[k].ran < model_.stage_count() && model_.pass_held(ctx_, k)) return model_.apart_rows(ctx_);
        return 0;
    }
    // The slot of the held pass formed last, SIZE_MAX where none is held; those before it are past the first stage or end sooner.
    size_t held_pass() const {
        size_t last = SIZE_MAX;
        for (size_t k = 0; k < slots_.size(); ++k)
            if (slots_[k].live && slots_[k].ran < model_.stage_count() && model_.pass_held(ctx_, k) && (last == SIZE_MAX || slots_[k].formed > slots_[last].formed)) last = k;
        return last;
    }
    // What the held pass in slot k has to go, by the layers it has not recorded, and the share of the device a pass let into it takes.
    void held_left(size_t k, EnterAsk& ask) const {
        const Slot& f = slots_[k];
        size_t left = 0, all = 0;
        for (size_t s = 0; s < model_.stage_count(); ++s) {
            const size_t layers = model_.stage_layers(s);
            size_t n = s < f.ran ? 0 : layers;
            if (Recorder* r = s == f.ran && f.recording ? recorders_[s].get() : nullptr) {
                const std::lock_guard<std::mutex> lk(r->m);
                if (r->pass.posted && r->pass.slot == k) n = r->pass.left, ask.share = r->pass.share;
            }
            ask.left.push_back(double(n) / double(layers));
            left += n, all += layers;
        }
        ask.rows = std::accumulate(f.rows.begin(), f.rows.end(), size_t(0));
        ask.left_rows = double(ask.rows) * double(left) / double(all);
    }
    // Whether prompt r joins the held pass in flight, as this round's choice has it (enters), or is one whose passes in flight all joined.
    // Another one is read once the first stage is free, with the others that wait, each layer's experts once and not once a pass.
    bool joins(const Request& r) const {
        if (!r.seq_.in_flight()) {
            const size_t k = held_pass();
            return k != SIZE_MAX && r.joins_ == slots_[k].formed;
        }
        return std::all_of(slots_.begin(), slots_.end(), [&](const Slot& s) {
            return !s.live || s.joined || std::none_of(s.members.begin(), s.members.end(), [&](const std::shared_ptr<Request>& m) { return m.get() == &r; });
        });
    }
    bool recording() const {
        return std::any_of(slots_.begin(), slots_.end(), [](const Slot& k) { return k.live && k.recording; });
    }
    // Whether the round has a pass to advance or retire: one in flight that no recorder holds.
    bool acting() const {
        return std::any_of(slots_.begin(), slots_.end(), [](const Slot& k) { return k.live && !k.recording && !k.stopping; });
    }

    // What the recorders finished since the last round: a recorded stage counts, and a failed one is undone here and fails its pass alone.
    void collect(std::vector<std::shared_ptr<Request>>& active) {
        for (size_t s = 0; s < recorders_.size(); ++s) {
            auto& rec = recorders_[s];
            if (!rec) continue;
            std::vector<Recorder::End> ends;
            std::vector<Recorder::ItemEnd> reports;
            {
                std::lock_guard<std::mutex> lk(rec->m);
                ends.swap(rec->ends);
                reports.swap(rec->reports);
            }
            for (const Recorder::ItemEnd& f : reports) {
                acted_ = true;
                if (f.then) f.then(f.error);
                else item_failed(active, f.r, f.error);
            }
            for (const auto& [tag, error] : std::vector<std::pair<std::shared_ptr<const void>, std::string>>(std::move(failed_restores_))) history_failed(active, tag.get(), error);
            failed_restores_.clear();
            for (const Recorder::End& e : ends) {
                // The end of a recording whose pass was abandoned meanwhile (abort_all) is nobody's.
                if (!slots_[e.slot].live || !slots_[e.slot].recording || slots_[e.slot].job != e.job) continue;
                acted_ = true;
                slots_[e.slot].recording = false;
                if (e.stopped) {
                    slots_[e.slot].stopped = true;
                    continue;
                }
                if (!e.failed) {
                    model_.commit_pass_stage(ctx_, e.slot);
                    ++slots_[e.slot].ran;
                    continue;
                }
                const std::vector<size_t> taken = abandon(e.slot);
                fail_pass(active, e.slot, e.error, taken);
            }
        }
        take_back();
        // A retract's mark goes back once its rerun has run on the stages' threads, so another reply's verify can take it this round.
        for (const auto& r : active) model_.release_settled(r->seq_);
    }

    // Every recorder idle: before passes are abandoned, which drains every device and returns histories.
    void quiet() {
        hold();
        release();
    }
    // Every recorder idle until release(): the scheduler's thread then works on the stages' devices between two of their recordings.
    void hold() {
        ++holds_;
        ++quieting_;
        for (auto& rec : recorders_) {
            if (!rec) continue;
            std::unique_lock<std::mutex> lk(rec->m);
            rec->cv.wait(lk, [&] { return !rec->pass.posted && !rec->urgent.posted && rec->items.empty() && !rec->item_running; });
        }
    }

    // A request's item failed on its stage's thread: it ends with the error alone.
    // Its passes in flight, all formed after the item, are abandoned in formation order, which puts every member's history back; the other members leave flight unchanged and are formed again, a verify's mark returned first.
    void item_failed(std::vector<std::shared_ptr<Request>>& active, const Request* r, const std::string& what) {
        const auto it = std::find_if(active.begin(), active.end(), [&](const std::shared_ptr<Request>& a) { return a.get() == r; });
        if (it == active.end()) return;
        leave_flight(r);
        // A request whose chain is still on the head stage's thread ends once the chain has.
        if (r->seq_.in_flight()) {
            (*it)->finish_pending_ = "error";
            (*it)->error_pending_ = what;
            return;
        }
        finish(active, (size_t)(it - active.begin()), "error", what);
    }

    // A restore whose copy failed on a stage's thread: the history is gone, so each request holding it leaves flight and reads it again from the start, and a donor holding it is dropped.
    void history_failed(std::vector<std::shared_ptr<Request>>& active, const void* tag, const std::string& what) {
        for (const auto& r : active) {
            if (!r->seq_.restoring(tag)) continue;
            leave_flight(r.get());
            core::note("server: a restore of %zu tokens failed (%s); its request reads them again", r->seq_.length(), what.c_str());
            r->verify_.clear();
            // Under a proof the same files would be restored again, so the proof ends with its restore.
            if (r->unproved_) cache_.unprove(lines(), *r);
            else cache_.read_again(*r);
        }
        cache_.drop_restoring(tag);
    }

    // A member of an abandoned pass that goes on: its verify's mark is returned, and the drafts are made again.
    void form_again(Request& m) {
        if (m.verify_.empty()) return;
        m.verify_.clear();
        model_.retract(m.seq_, m.seq_.length());
    }

    // Every pass in flight holding r abandoned in formation order, with the passes after each, which puts every member's history back; the other members leave flight unchanged and are formed again, a verify's mark returned first.
    void leave_flight(const Request* r) {
        std::vector<size_t> held;
        for (size_t k = 0; k < slots_.size(); ++k)
            if (slots_[k].live && std::any_of(slots_[k].members.begin(), slots_[k].members.end(), [&](const std::shared_ptr<Request>& m) { return m.get() == r; }))
                held.push_back(k);
        undo(std::move(held), r);
    }

    // The passes `held`, with every recorder that works on one idle, abandoned in formation order with the passes after each, which puts every member's history back; the members leave flight and are formed again, but for `leaving`.
    void undo(std::vector<size_t> held, const Request* leaving) {
        std::sort(held.begin(), held.end(), [&](size_t a, size_t b) { return slots_[a].formed < slots_[b].formed; });
        std::vector<size_t> gone;
        for (size_t k : held) {
            if (std::find(gone.begin(), gone.end(), k) != gone.end()) continue;
            const std::vector<size_t> later = abandon(k);
            gone.push_back(k);
            gone.insert(gone.end(), later.begin(), later.end());
        }
        for (size_t k : gone) {
            for (const auto& m : slots_[k].members)
                if (m.get() != leaving) form_again(*m);
            vacate(k);
        }
    }

    // Whether undoing slot k's pass, and those before it that hold a member of it, leaves each history at the row it had before them (Model::undoes_whole).
    bool undoes_whole(size_t k) {
        for (size_t i = 0; i < slots_.size(); ++i)
            if (slots_[i].live && slots_[i].formed < slots_[k].formed && std::any_of(slots_[i].members.begin(), slots_[i].members.end(), [&](const std::shared_ptr<Request>& m) {
                    return std::find(slots_[k].members.begin(), slots_[k].members.end(), m) != slots_[k].members.end();
                }))
                return undoes_whole(i);
        return model_.undoes_whole(ctx_, k);
    }

    // Whether a request has rows to read and no pass in flight.
    static bool waits(const Request& r) {
        return !r.job_ && !r.stalled_ && !r.seq_.in_flight() && !r.cancel_.load() && r.finish_pending_.empty() && Cache::image_stop(r) > r.seq_.length();
    }

    // What the prompts that wait behind the held pass formed last do, by this server's own cost lines (server::enter): asked once a round, it marks those that join (joins) and says whether the pass ends for all of them.
    // The pass goes on where the next one could not read them all, for its rows or for an image yet to be encoded.
    bool enters(const std::vector<std::shared_ptr<Request>>& active) {
        for (const auto& r : active) r->joins_ = 0;
        // Rows read again alone share no pass (form_round), so none is joined or ends for a pass that would read them with others.
        if (std::any_of(active.begin(), active.end(), [](const std::shared_ptr<Request>& r) { return reads_alone(*r); })) return false;
        const size_t k = held_pass();
        if (k == SIZE_MAX || stopping()) return false;
        const Slot& f = slots_[k];
        std::vector<Request*> late;
        std::vector<const Request*> running;   // the replies beside the pass, then those that will run beside the prompts that wait
        bool whole = true;
        for (const auto& r : active) {
            if (r->job_) continue;
            if (replying(*r)) running.push_back(r.get());
            else if (!r->stalled_ && !r->seq_.in_flight() && !r->cancel_.load() && r->finish_pending_.empty() && r->seq_.length() < history_tokens(*r)) late.push_back(r.get()), whole = whole && waits(*r);
        }
        if (late.empty()) return false;
        const auto rows = [](const Request* r) { return history_tokens(*r) - r->seq_.length(); };
        std::stable_sort(late.begin(), late.end(), [&](const Request* a, const Request* b) { return rows(a) < rows(b); });
        EnterAsk ask;
        held_left(k, ask);
        ask.running = running.size();
        std::vector<std::pair<const Request*, size_t>> held, next;
        for (size_t e = 0; e < f.members.size(); ++e) {
            const Request& m = *f.members[e];
            if (f.decoders && replying(m)) continue;
            const size_t left = history_tokens(m) - std::min(history_tokens(m), f.from[e]);
            const bool ends = !m.job_ && left == f.rows[e];
            ask.ahead += ends, ask.more += !m.job_ && !ends;
            ask.ahead_rows += left;
            ask.lost_ms = std::max(ask.lost_ms, m.lost_ms_);
            held.push_back({&m, f.from[e]});
            if (ends && (int)m.gen_.size() + 1 < m.params_.max_tokens) running.push_back(&m);
        }
        size_t waiting = 0;
        for (const Request* r : late) ask.behind.push_back(rows(r)), waiting += rows(r), next.push_back({r, r->seq_.length()});
        ask.replying = running.size() - ask.running;
        if (!running.empty()) ask.then = 1 / (1 - beside_share(running, next).first);
        running.resize(ask.running);
        if (ask.running) ask.now = 1 / (1 - beside_share(running, held).first);
        ask.lost_ms += ms_since(f.begun);
        ask.room = model_.apart_rows(ctx_);
        ask.picked = [&](size_t n) { return model_.experts_picked(n); };
        ask.ends = whole && chains_.empty() && flights_live() == 1 && f.recording && !f.ran && !f.decoders && ask.ahead_rows + waiting <= model_.pass_rows() && undoes_whole(k);
        const std::vector<infer::StageLine> lines = record_.prompts_lines();
        const Enter choice = server::enter(ask, lines);
        for (size_t i = 0; i < choice.joins; ++i) late[i]->joins_ = f.formed;
        if (on_enter) chosen_ = {f.formed, ask, choice};
        const std::array<size_t, 4> said{size_t(f.formed), late.size(), choice.joins, size_t(choice.stop)};
        if (said != entered_)
            core::note("server: %zu prompts of %zu rows behind a held pass of %zu rows, %.0f left: %s, %zu join; the sums are %.0f to wait, %.0f to join and %.0f to stop, in %s", late.size(), waiting, ask.rows, ask.left_rows,
                         choice.stop ? "it stops" : "it goes on", choice.joins, choice.wait_cost, choice.join_cost, choice.stop_cost, lines.empty() ? "rows" : "ms");
        entered_ = said;
        return choice.stop;
    }

    // Passes in flight are asked to end for a request that waits, for its rows or (`seat`) for a seat or room: a held one ends before its next layer, and take_back undoes them.
    // Which ones go is in docs/SERVER.md, The service rule.
    void stop_passes(const std::vector<std::shared_ptr<Request>>& active, bool seat) {
        const bool ends = !seat && enters(active);
        if (!flying() || !chains_.empty() || stopping()) return;
        if (!seat && (!first_stage_held() || std::none_of(active.begin(), active.end(), [](const std::shared_ptr<Request>& r) { return waits(*r); }))) return;
        const auto jobs = [](const Slot& s) { return std::all_of(s.members.begin(), s.members.end(), [](const std::shared_ptr<Request>& m) { return m->job_; }); };
        bool alone = true;
        for (size_t k = 0; k < slots_.size() && alone; ++k) alone = !slots_[k].live || (jobs(slots_[k]) && undoes_whole(k));
        for (size_t k = 0; k < slots_.size(); ++k) {
            Slot& f = slots_[k];
            if (!f.live) continue;
            const bool follows = seat && jobs(f) && f.members.size() == 1 && std::any_of(slots_.begin(), slots_.end(), [&](const Slot& o) { return o.live && o.continues && o.members == f.members; });
            if (!alone && !follows && !ends) continue;
            f.stopping = true;
            recalled_ = recalled_ || follows;
            if (!f.recording || !recorders_[f.ran]) continue;
            Recorder& r = *recorders_[f.ran];
            const std::lock_guard<std::mutex> lk(r.m);
            if (r.pass.posted && r.pass.slot == k) r.pass.stop = true;
        }
        take_back();
    }

    // The passes asked to end, once none is being recorded: undone where one ended early or its job was recalled, and otherwise, the asking having come after the last layer, they go on.
    void take_back() {
        std::vector<size_t> held;
        bool early = recalled_;
        for (size_t k = 0; k < slots_.size(); ++k) {
            if (!slots_[k].live || !slots_[k].stopping) continue;
            if (slots_[k].recording) return;
            held.push_back(k);
            early = early || slots_[k].stopped;
        }
        recalled_ = false;
        if (held.empty()) return;
        for (size_t k : held) slots_[k].stopping = false;
        if (!early) return;
        acted_ = true;
        for (size_t k : held) {
            const Slot& f = slots_[k];
            const size_t rows = std::accumulate(f.rows.begin(), f.rows.end(), size_t(0));
            const bool job = std::all_of(f.members.begin(), f.members.end(), [](const std::shared_ptr<Request>& m) { return m->job_; });
            const double spent = ms_since(f.begun);
            for (const auto& m : f.members) m->lost_ms_ += spent;
            ++(job ? job_stops_ : prompt_stops_);
            (job ? job_stop_rows_ : prompt_stop_rows_) += rows;
            record_.finish_slice_run(f.slice_run, true);
            core::note("server: a pass of %s stopped after %.0f ms, %zu rows to read again", job ? "read-ahead jobs" : "prompts", spent, rows);
        }
        undo(std::move(held), nullptr);
    }

    // Whether a pass in flight was asked to end and is not undone yet: none is formed beside it, which the undo would wait for.
    bool stopping() const {
        return std::any_of(slots_.begin(), slots_.end(), [](const Slot& s) { return s.live && s.stopping; });
    }
    void release() { --quieting_; }
    // The model for work on a stage's devices that is not a pass's stage (a history copied to or from host memory, a mark, a retract, a kept state, a drafter's chain): held for as long as the value lives, the expression it is called in.
    struct Held {
        Scheduler& s;
        explicit Held(Scheduler& sched) : s(sched) { s.hold(); }
        Held(const Held&) = delete;
        Held& operator=(const Held&) = delete;
        ~Held() { s.release(); }
    };

    // A failed pass, which the model has abandoned, returned its requests' histories to where it found them: they end with the error and give their blocks back, while the other passes in flight go on.
    // A continued prompt's later passes go with it: those the model abandoned with it (`taken`, abort_pass's), and those it could not, a stage having failed, abandoned here.
    void fail_pass(std::vector<std::shared_ptr<Request>>& active, size_t k, const std::string& what, const std::vector<size_t>& taken = {}) {
        // An expert that never came is no fault of this pass's requests alone.
        if (model_.rows_lost(ctx_) == infer::Lost::expert) {
            core::note("server: a pass failed behind an expert that never came (%s)", what.c_str());
            std::vector<size_t> gone = taken;
            gone.push_back(k);
            return recover(active, infer::Lost::expert, gone);
        }
        const std::vector<std::shared_ptr<Request>> members = slots_[k].members;
        // Rows restored from another build's files may have failed the pass, so it is formed again without them; one whose stages all ran may have given out tokens, so it is not.
        const bool again = slots_[k].ran < model_.stage_count() && std::any_of(members.begin(), members.end(), [](const std::shared_ptr<Request>& m) { return m->unproved_; });
        record_.finish_slice_run(slots_[k].slice_run, true, false);
        vacate(k);
        std::vector<size_t> later;
        for (size_t j = 0; j < slots_.size(); ++j)
            if (slots_[j].live && std::any_of(slots_[j].members.begin(), slots_[j].members.end(), [&](const std::shared_ptr<Request>& m) {
                    return std::find(members.begin(), members.end(), m) != members.end();
                }))
                later.push_back(j);
        std::sort(later.begin(), later.end(), [&](size_t a, size_t b) { return slots_[a].formed < slots_[b].formed; });
        if (!later.empty() && std::find(taken.begin(), taken.end(), later.front()) == taken.end()) {
            const std::vector<size_t> rest = abandon(later.front());
            for (size_t j : later)
                if (j != later.front() && std::find(rest.begin(), rest.end(), j) == rest.end()) throw std::logic_error("server: a continued prompt's later pass not abandoned with the one before it");
        }
        for (size_t j : later) {
            record_.finish_slice_run(slots_[j].slice_run, true, false);
            slots_[j].recording = false;
            vacate(j);
        }
        for (const auto& m : members) {
            const auto it = std::find(active.begin(), active.end(), m);
            if (it == active.end()) continue;
            if (!again) {
                finish(active, (size_t)(it - active.begin()), "error", what);
                continue;
            }
            form_again(*m);
            if (!m->unproved_) continue;
            core::note("server: a pass over another build's unproved history failed (%s); its request reads that history again", what.c_str());
            cache_.unprove(lines(), *m);
        }
    }

    // What becomes of a throw that left a round, the one place that decides it (docs/SERVER.md, the round); called in its catch, it throws on what ends the server.
    // Terminal are a throw out of collect, whose reports it lost, a logic error from outside the forming of a pass, a second failing round in a row and a throw of fail_all.
    void round_failed(std::vector<std::shared_ptr<Request>>& active, const std::exception& e) {
        const At at = std::exchange(at_, At::round);
        failed_rounds_ = at == At::forming ? 0 : failed_rounds_ + 1;
        if (at == At::collecting || (at != At::forming && (failed_rounds_ > 1 || dynamic_cast<const std::logic_error*>(&e)))) throw;
        const std::shared_ptr<Request> between = std::exchange(moving_, nullptr);
        if (between) end_failed(*between, e.what());
        // Outside the forming of a pass, or with a request between two lists, a kept history may be half changed, so all of them go.
        fail_all(active, e.what(), at != At::forming || between);
        if (between) cache_.release(*between, active);
        std::lock_guard<std::mutex> lk(m_);
        // One admitted as the throw came stands in its line still.
        for (auto* waiting : {&queue_, &paused_})
            for (auto it = waiting->begin(); it != waiting->end();) it = (*it)->finished_ || *it == between ? waiting->erase(it) : it + 1;
        paused_count_.store(paused_.size());
        in_flight_.store(0);
        apart_to_come_.store(0);
        checkpoints_.store(model_.checkpoint_slots() - model_.checkpoints_free());
    }
    // Ends r's channel with the error, also where no memory is left for its text.
    static void end_failed(Request& r, const char* what) {
        try {
            r.end("error", what);
        } catch (const std::bad_alloc&) {
            r.end("error", kNoMemory);
        }
    }

    // The loop has ended by a throw: every request ends with the error, later ones are refused (enqueue), and nothing is written to disk.
    // Memory may have run out and passes may still run, so only the messages need memory, and no slot, sequence or history is released before the recorders are joined.
    void stop_serving(const char* what) {
        {
            std::lock_guard<std::mutex> lk(m_);
            failed_ = true;
            try {
                failure_ = what;
            } catch (const std::bad_alloc&) {
                failure_ = kNoMemory;
            }
            if (moving_) end_failed(*moving_, what);
            for (const auto& r : active_) end_failed(*r, what);
            for (const auto* waiting : {&queue_, &paused_})
                for (const auto& r : *waiting) end_failed(*r, what);
            live_.count = live_.total = 0;
            active_count_.store(0);
            paused_count_.store(0);
            in_flight_.store(0);
        }
        cv_.notify_all();
        for (bool told = false; !told;) {
            try {
                core::note("server: no longer serving after a failure (%s)", failure_.c_str());
                if (on_failed) on_failed(failure_);
                told = true;
            } catch (const std::exception&) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
            }
        }
        quiet();
        cache_.abandon();
    }
    // What a request is told once the loop has stopped serving; under the lock.
    std::string refusal() const { return "server: no longer serving after a failure: " + failure_; }

    // A round that the scheduler's own rules cannot go on with abandons every pass in flight, and every active request ends with the error rather than the loop.
    // With `all` every kept history goes too, not only those whose rows are not known to be whole.
    void fail_all(std::vector<std::shared_ptr<Request>>& active, const std::string& what, bool all = false) {
        abort_all();
        for (size_t i = 0; i < active.size();) finish(active, i, "error", what);
        // A kept history whose rows are not known to be whole goes too, so nothing holds a lost row and later reads count from here.
        cache_.drop_unchecked(all);
        sums_failed_ = model_.settle_rows(ctx_, false) == infer::Lost::sum || sums_failed_;
    }

    // Rows in flight or not yet proved whole are lost (Model::rows_lost): the one place that decides what becomes of their requests (docs/src/server.md).
    // `gone` are the slots whose passes the model has abandoned already.
    void recover(std::vector<std::shared_ptr<Request>>& active, infer::Lost why, const std::vector<size_t>& gone = {}) {
        const std::string what = infer::lost_text(why);
        if (why == infer::Lost::sum) return fail_all(active, what);
        // Each request that lost a pass, and the end of its last one's rows.
        std::vector<std::pair<const Request*, size_t>> lost;
        for (const Slot& s : slots_)
            for (size_t e = 0; s.live && e < s.members.size(); ++e) lost.push_back({s.members[e].get(), s.from[e] + s.rows[e]});
        for (const size_t k : gone) vacate(k);
        abort_all();
        for (size_t i = 0; i < active.size();) {
            Request& r = *active[i];
            size_t to = 0;
            for (const auto& [m, end] : lost)
                if (m == &r) to = std::max(to, end);
            const bool named = to && r.alone_to_;   // its own pass, read alone, was in flight
            // Rows of passes retired unproved, a prompt's chunks without logits, may hold the fault as well, so they are read again alone with the rows in flight.
            if (!model_.whole(r.seq_)) to = std::max(to, r.seq_.length());
            // A job that lost rows ends at once, since the replies would wait while it read them alone; only the next turn's reuse is lost.
            if (named || (to && r.job_)) {
                finish(active, i, "error", what);
                continue;
            }
            if (to) r.alone_to_ = std::max(r.alone_to_, to);
            ++i;
        }
        cache_.drop_unchecked();
        // A sum that gave up as the passes were drained ends every request, and so does a cache that could not be emptied, which serves no step.
        const infer::Lost drained = model_.settle_rows(ctx_, false);
        sums_failed_ = sums_failed_ || drained == infer::Lost::sum;
        if (drained == infer::Lost::sum) return fail_all(active, infer::lost_text(drained));
        if (model_.rows_lost(ctx_) != infer::Lost::none) return fail_all(active, what);
        for (size_t i = 0; i < active.size();) {
            Request& r = *active[i];
            r.fed_void_ = false;
            try {
                form_again(r);
                // An unproved history goes back to its proved rows once the devices are drained and their faults met, so its wait throws no fault of another's.
                // Under a proof of another build's files the same files would be restored again, so that proof ends and its history is read from its start (history_failed).
                if (!model_.whole(r.seq_)) {
                    if (r.unproved_) cache_.unprove(lines(), r);
                    else model_.retract(r.seq_, model_.proved(r.seq_));
                }
            } catch (const std::exception& e) {
                finish(active, i, "error", e.what());
                continue;
            }
            ++i;
        }
    }

    // The pass in slot k abandoned in the model, with every recorder idle first: abandoning a pass drains every device, and a device a recorder is recording on takes no call from this thread but a wait on a returned ticket.
    // So a failed pass waits for the stages being recorded, and leaves their passes as they are.
    std::vector<size_t> abandon(size_t k) {
        quiet();
        return model_.abort_pass(ctx_, k);
    }

    // Advise file-backed lookup tables to read the next prompt slice [from, end) of r into their hot-row store.
    void prefetch_prompt_lookups(const Request& r, size_t from) const {
        if (r.job_) return;
        const size_t stop = std::min(r.prompt_.size(), Cache::image_stop(r));
        if (from >= stop) return;
        const size_t n = std::min(ubatch_, stop - from);
        model_.prefetch_lookups(r.prompt_.data() + from, n, r.prompt_.data(), from);
    }

    // Every pass in flight abandoned, each request's history back where its pass found it.
    // A continued prompt's later passes go with its earliest, so the passes are taken in formation order.
    void abort_all() {
        model_.cancel_lookup_prefetch();
        quiet();
        // Every chain has run, so each ends now, its report then naming an ended chain.
        while (!chains_.empty()) end_chain(*chains_.front(), "");
        std::vector<size_t> order;
        for (size_t k = 0; k < slots_.size(); ++k)
            if (slots_[k].live) order.push_back(k);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return slots_[a].formed < slots_[b].formed; });
        std::vector<size_t> taken;
        for (size_t k : order) {
            // A throw between a pass's end in the model and its slot's leaves nothing to abandon.
            if (ctx_.passes[k].in_flight && std::find(taken.begin(), taken.end(), k) == taken.end()) {
                const std::vector<size_t> later = abandon(k);
                taken.insert(taken.end(), later.begin(), later.end());
            }
            slots_[k].recording = false;
            vacate(k);
        }
    }

    // Whether r, in flight, may continue its prompt or its job's ids in another pass of its own, as Model::begin_pass allows, after a slice formed in an earlier round (docs/MULTI-DEVICE.md, phase 4).
    // Not while a request could not grow, nor a cancelled request, nor a job while a request waits for its seat or room; the slot beyond the stages takes the replies meanwhile (docs/SERVER.md, The service rule).
    bool continues(const Request& r) const {
        if (!r.seq_.in_flight() || stalled_now_ || r.cancel_.load() || decoding(r) || (r.job_ && jobs_yield_)) return false;
        // A boundary's pass retires before the next slice is formed, since its copy to host memory, or the fork that holds it until the first token, needs the sequence at rest (Cache::asked_boundary).
        if (r.boundary_kept_) return false;
        // Nor past where its proof compares next, which needs the sequence at rest there (Cache::prove).
        if (r.prove_at_ && r.seq_.length() == r.prove_at_) return false;
        for (size_t k = 0; k < slots_.size(); ++k) {
            const Slot& s = slots_[k];
            if (!s.live) continue;
            const auto is = [&](const std::shared_ptr<Request>& m) { return m.get() == &r; };
            if (std::none_of(s.members.begin(), s.members.end(), is)) continue;
            if (s.members.size() != 1 || !s.ran || !s.wanting.empty() || s.formed > formed_before_) return false;
        }
        return true;
    }

    // Whether r's cache lacks only its last generated token, which a decode entry reads.
    static bool decoding(const Request& r) { return !r.gen_.empty() && r.seq_.length() + 1 == history_tokens(r); }
    // Whether r's rows are drawn as their argmax alone, which a pass may give as ids from the output device (BatchEntry::argmax): greedy, no penalty, no log-probabilities, and no observer reading the rows.
    bool device_pick(const Request& r) const { return !on_retire && !r.params_.logprobs && infer::plain_argmax(r.params_); }
    // The id the device's argmax passes over for r (BatchEntry::skip): the end token its draw masks under ignore_eos, so that draw takes the device's id and reads no row back.
    uint32_t argmax_skip(const Request& r) const { return r.params_.ignore_eos && tok_.eos_id >= 0 ? (uint32_t)tok_.eos_id : UINT32_MAX; }
    // Whether r has work for a pass: a request always, a job while its cache lacks some of its ids.
    static bool working(const Request& r) { return !r.job_ || r.seq_.length() < r.prompt_.size(); }
    // Whether r has rows lost behind an expert's fault in a pass of its own, or ready for one: the others' passes wait for it.
    static bool reads_alone(const Request& r) { return r.alone_to_ && (r.seq_.in_flight() || (working(r) && !r.cancel_.load() && !r.stalled_ && r.finish_pending_.empty())); }

    // Before a pass, every uncapped decoding request not in flight whose next token would pass its reservation takes another step, the earliest admitted first, with what make_room gives it.
    // A request make_room cannot give it to, or whose plan would pause a request in flight, sits the pass out with its cache as it is (a stall) and asks again before the next; it is never paused for its own growth.
    void grow(std::vector<std::shared_ptr<Request>>& active, bool again = false) {
        // `again` is a round's second call, once the jobs gave way: only the stalled ask, and a stall is counted after the last call that could lift it.
        if (!again) short_ = false;
        const bool last = again || std::none_of(active.begin(), active.end(), [](const std::shared_ptr<Request>& j) { return j->job_ && !j->seq_.in_flight(); });
        for (size_t i = 0; i < active.size(); ++i) {
            Request& r = *active[i];
            if (again && !r.stalled_) continue;
            r.stalled_ = false;
            if (r.seq_.in_flight()) continue;
            const std::vector<size_t> step = kGrowth.step(pools_, r.params_.until_limit, decoding(r), r.seq_.length(), r.need_);
            if (step.empty()) continue;
            if (yields(active, r)) {
                turn_to_ = waiting()->admission_;
                turned_ = Clock::now();
                pause(active, i--, true);
                continue;
            }
            const Taken t = make_room(cache_.room(active), cache_.ranked(), npos, false, holders(active), r.admission_, true, step, cache_.gain_of(active));
            if (!t.enough || t.wait) {
                r.stalled_ = true;
                short_ = short_ || !t.enough;
                if (!last || room_awaited_) continue;
                ++r.stalls_;
                std::lock_guard<std::mutex> lk(m_);
                ++stalls_;
                waits_ += t.wait;
                continue;
            }
            take(t, active);
            r.edge_steps_ = waiting() ? r.edge_steps_ + 1 : 0;
            r.stepped_ = Clock::now();
            std::lock_guard<std::mutex> lk(m_);
            add(r.need_, step);
        }
    }

    // After a round that formed nothing because its one request could not grow (`alone`), a second out of flight being paused for the first: it waits while blocks are on their way back with no pass, at most the wait's bound.
    // Past it, or where none come back, that request ends alone, and those paused or queued go on.
    void await_room(std::vector<std::shared_ptr<Request>>& active, bool alone) {
        room_awaited_ = false;
        if (!alone) {
            room_since_.reset();
            return;
        }
        const Clock::time_point now = Clock::now();
        if (!room_since_) room_since_ = now;
        room_awaited_ = cache_.room_returns() && now - *room_since_ < wait_bound_;
        if (room_awaited_) return;
        room_since_.reset();
        const size_t i = (size_t)(std::find_if(active.begin(), active.end(), [](const std::shared_ptr<Request>& r) { return r->stalled_; }) - active.begin());
        finish(active, i, "error", "server: the cache has no room for the reply to go on: " + left_out(active, *active[i], requests(active)));
    }

    // What the error says of a request left without a pass: its history, whether it could not grow, how many requests are active, and each pool's free blocks.
    std::string left_out(const std::vector<std::shared_ptr<Request>>& active, const Request& r, size_t requests) const {
        std::string s = "a request of " + std::to_string(r.seq_.length()) + " tokens" + (r.stalled_ ? " could not grow" : " was not ready") + ", " + std::to_string(requests) + " active, blocks free";
        const std::vector<size_t> free = cache_.room(active);
        for (size_t p = 0; p < free.size(); ++p) s += " " + std::to_string(free[p]) + " of " + std::to_string(pools_.blocks[p]);
        return s;
    }

    // The uncapped request paused longest, which a turn at the pool's edge goes to.
    const Request* waiting() const {
        const auto p = std::find_if(paused_.begin(), paused_.end(), [](const std::shared_ptr<Request>& q) { return q->params_.until_limit && !q->cancel_.load(); });
        return p == paused_.end() ? nullptr : p->get();
    }
    // Whether `r`, whose growth step is due, gives the pool's edge up (Growth::yields): its turn is over, its history can be kept whole, and the one waiting fits once `r` holds nothing.
    // Kept whole means the copy its history would leave is one write_back keeps (host_room), and on a model that keeps a state a free checkpoint slot; a turn kept for want of host memory is counted and said.
    bool yields(const std::vector<std::shared_ptr<Request>>& active, const Request& r) {
        const Request* w = waiting();
        if (!w || !host_cap_) {
            end_memory_run();
            return false;
        }
        if (!kGrowth.yields(r.edge_steps_, turn_steps ? turn_steps : kGrowth.turn(swap_ms_, ms_since(r.stepped_)), true, !model_.keeps_state() || model_.checkpoints_free())) return false;
        std::vector<size_t> free = cache_.room(active);
        add(free, cache_.promised(r));
        add(free, model_.freed({&r.seq_}).blocks);
        if (!make_room(free, cache_.ranked(), npos, false, {}, 0, false, pools_.blocks_for(kGrowth.entry(history_tokens(*w), true, 0, w->gen_.size())), cache_.gain_of({}, npos, 0, false, {&r.seq_})).enough)
            return false;
        const size_t bt = model_.kv_block_tokens(), n = r.seq_.length() / bt * bt;
        const Cache::HostRoom::Why why = cache_.host_room(n, Cache::Rank{2, std::filesystem::file_time_type::clock::now()}).why;
        if (why == Cache::HostRoom::Why::memory) {
            ++turns_without_memory_;
            if (!memory_run_++) {
                memory_since_ = Clock::now();
                core::note("server: a turn at the pool's edge kept: the host has no memory for the copy of %zu tokens it would leave", n);
            }
            return false;
        }
        if (why != Cache::HostRoom::Why::kept) return false;
        end_memory_run();
        return true;
    }
    // A run of turns kept for want of host memory ends at a turn given up or where none waits: its count and length are said, and the next run's first is said again.
    void end_memory_run() {
        if (memory_run_) core::note("server: %zu turns at the pool's edge kept for want of host memory over %.1f s", memory_run_, ms_since(memory_since_) / 1000.0);
        memory_run_ = 0;
    }


    // Takes what make_room chose for a growing request: the donors, then the requests it pauses, latest admitted first, and the donor a paused request's history became where make_room took that too.
    void take(const Taken& t, std::vector<std::shared_ptr<Request>>& active) {
        cache_.take(t);
        std::vector<std::pair<std::shared_ptr<Request>, bool>> victims;
        for (const auto& p : t.paused) victims.push_back({active[p.first], p.second});
        for (const auto& v : victims) {
            const size_t at = (size_t)(std::find(active.begin(), active.end(), v.first) - active.begin());
            const uint64_t donor = pause(active, at);
            if (donor && v.second) cache_.evict(donor);
        }
    }


    // A paused request's history goes to a donor, even short of a full block, which it takes back whole on resuming unless something evicted it, and the request to the paused requests in order of first admission; the donor it left, or 0.
    uint64_t pause(std::vector<std::shared_ptr<Request>>& active, size_t i, bool yielded = false) {
        auto r = active[i];
        moving_ = r;
        r->paused_as_ = r->donor_ = cache_.park(active, lines(), i, history(*r), 1);
        active_count_.store(requests(active));
        record_.finish_slice_run(r->slice_run_, false, false);
        r->slice_run_.reset();
        r->slice_plan_.clear();
        r->slice_finish_.clear();
        r->slice_plan_idx_ = 0;
        ++r->pauses_;
        r->stalled_ = false;
        yields_ += yielded;
        std::lock_guard<std::mutex> lk(m_);
        ++pauses_;
        r->line_ = yielded ? ++lines_ : 0;
        paused_.insert(std::upper_bound(paused_.begin(), paused_.end(), r, [](const auto& a, const auto& b) { return std::make_pair(a->line_, a->admission_) < std::make_pair(b->line_, b->admission_); }), r);
        paused_count_.store(paused_.size());
        moving_ = nullptr;
        return r->donor_;
    }

    static constexpr size_t npos = std::numeric_limits<size_t>::max();
    // A request in flight is counted by the history its earliest pass found, since its storages disagree until its passes end.
    std::vector<Holder> holders(const std::vector<std::shared_ptr<Request>>& active) const {
        std::vector<Holder> h;
        for (const auto& r : active) {
            size_t len = r->seq_.length();
            for (const Slot& s : slots_)
                for (size_t e = 0; s.live && e < s.members.size(); ++e)
                    if (s.members[e] == r) len = std::min(len, s.from[e]);
            h.push_back(Holder{r->admission_, r->params_.until_limit, len ? pools_.blocks_for(len) : std::vector<size_t>(pools_.blocks.size(), 0), r->seq_.in_flight()});
        }
        return h;
    }


    // A waiting request whose client left ends where it waits, and a paused one's own donor goes with it when it holds less than a block, which no fork can share; the position after it.
    // Under the lock.
    std::deque<std::shared_ptr<Request>>::iterator leave(std::deque<std::shared_ptr<Request>>& waiting, std::deque<std::shared_ptr<Request>>::iterator it) {
        cache_.leave(lines(), **it);
        (*it)->proof_ = 0;
        (*it)->end("cancel");
        return waiting.erase(it);
    }


    // A pass of prompt rows measures the prompt rate a read's bound takes, a moving mean over passes of 64 rows or more.
    void measure_prompt(const Slot& f, double since_retired) {
        size_t rows = 0;
        for (size_t n : f.rows) rows += n;
        if (rows < kMeasuredRows) return;
        const double per = std::min(ms_since(f.begun), since_retired) / (double)rows;
        prompt_ms_row_ = forget(prompt_ms_row_, per);
        cache_.prompt_measured(prompt_ms_row_);
    }


    // On a sampling thread: the tokens drawn from d's rows with its request's own settings, history and generator, in order, as infer::accept takes a verify's rows, a decode entry's one row being a verify of no drafts.
    // Each token goes into the history the next row is drawn after, an end token, a stop text or the length ends the request, and with logprobs asked each token's row is copied or its values computed; it touches only d and its request's state.
    void draw(Draw& d) {
        Request& r = *d.r;
        const size_t w = ctx_.width, k = r.verify_.empty() ? 0 : r.verify_.size() - 1;
        size_t i = 0;
        const auto pick = [&](uint32_t id) {
            const size_t at = i++;
            const infer::Reply::End end = r.reply_->take(id, r.gen_.size());
            if (end == infer::Reply::End::eos) { r.finish_pending_ = "eos"; return false; }
            Request::Token t;
            t.id = id;
            if (r.params_.logprobs) {
                const float* row = d.row + at * w;
                if (d.copies) {
                    // A row the reader has finished with is filled first.
                    --d.copies;
                    r.logits_.assign(row, row + w);
                    t.row = std::move(r.logits_);
                    r.logits_ = std::vector<float>();
                } else {
                    // A reader that has fallen behind gets the values the draw computes, the same the reader would.
                    Request::fill(t, row, w, r.params_.top_logprobs);
                }
            }
            r.gen_.push_back(id);
            d.picks.push_back(std::move(t));
            if (end == infer::Reply::End::stop) { r.finish_pending_ = "stop"; return false; }
            if (end == infer::Reply::End::length) { r.finish_pending_ = "length"; return false; }
            return true;
        };
        const uint32_t* drafts = k ? r.verify_.data() + 1 : nullptr;
        if (d.ids.empty()) d.sampled = infer::accept(d.row, w, drafts, k, r.params_, tok_.eos_id, r.gen_, r.rng_, pick).rows;
        else d.sampled = infer::accept_ids([&](size_t j) { return d.ids[j]; }, [&](size_t j) { return d.reads[j]; }, w, drafts, k, r.params_, tok_.eos_id, r.gen_, r.rng_, pick).rows;
    }

    // A draft of request r that ended, its passes' drafts fed and kept counted as one verify, or `unread` drafts of a verify that gave no picks, none kept.
    void drafted(Request& r, infer::spec::LongDraft::Ended e, size_t unread = 0) {
        if (!e.fed && !unread) return;
        if (e.fed) ++r.verifies_, r.drafted_ += e.fed, r.kept_ += e.kept;
        std::lock_guard<std::mutex> lk(m_);
        infer::spec::Acceptance& a = tally_.at(r.record_.drafted, r.record_.bucket);
        if (e.fed) a.verified(e.kept, e.fed);
        if (unread) a.verified(0, unread);
    }

    // A draw's tokens on the scheduler thread, pushed to the channel in order, the last its next decode feeds; a request that ends is finished after the pass, once every entry's logits have been read.
    void step(Draw& d) {
        Request& r = *d.r;
        // The service record's request times: the first token's wait for admission and time from reading, and later a step's gap spread over the tokens it published.
        if (!d.picks.empty()) {
            const Clock::time_point now = Clock::now();
            const auto ms = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            size_t later = d.picks.size();
            if (r.first_at_ == Clock::time_point{}) {
                record_.first_token(ms(r.submitted_, r.admitted_ == Clock::time_point{} ? now : r.admitted_), ms(r.received_, now));
                r.first_at_ = r.pushed_ = now;
                --later;
            }
            for (size_t i = 0; i < later; ++i) record_.inter_token(ms(r.pushed_, now) / (double)later);
            if (later == d.picks.size()) r.steps_.add(later);
            r.pushed_ = now;
        }
        for (Request::Token& t : d.picks) {
            r.last_id_ = t.id;
            // A row a token goes with comes back, once the reader has finished with another, for a later pass to fill.
            const bool row = !t.row.empty();
            r.push(std::move(t), row ? &r.logits_ : nullptr);
            ++published_total_;
        }
        ++r.steps_taken_;
        if (!proposer_) return;
        if (r.verify_.empty()) {
            drafted(r, r.long_draft_.end(r.record_));
            r.record_.stepped();
        } else {
            drafted(r, r.long_draft_.verified(r.record_, d.sampled, r.verify_.size() - 1, r.last_id_, r.finish_pending_.empty()));
        }
    }

    // Ends every active request whose end is decided and that no pass in flight holds.
    void end_decided(std::vector<std::shared_ptr<Request>>& active) {
        for (size_t i = 0; i < active.size();) {
            if (!active[i]->finish_pending_.empty() && !active[i]->seq_.in_flight()) finish(active, i, active[i]->finish_pending_, active[i]->error_pending_);
            else ++i;
        }
    }

    // A finished request becomes a donor through park, and one line on stderr records it.
    void finish(std::vector<std::shared_ptr<Request>>& active, size_t i, const std::string& why,
                const std::string& err = "") {
        auto r = active[i];
        moving_ = r;
        r->finished_ = true;
        record_.finish_slice_run(r->slice_run_, why == "error", false);
        r->slice_run_.reset();
        r->slice_plan_.clear();
        r->slice_finish_.clear();
        r->slice_plan_idx_ = 0;
        cache_.encoder().drop(r.get());
        if (r->job_ || r->warm_) {
            // A failed job leaves the donor it forked and frees what it held; a warm-up frees its rows too, and ends for the start that waits on it.
            active.erase(active.begin() + (std::ptrdiff_t)i);
            cache_.release(*r, active);
            r->seq_ = infer::Sequence{};
            if (r->warm_) active_count_.store(requests(active)), r->end(why, err);
            moving_ = nullptr;
            return;
        }
        if (why == "error") {
            active.erase(active.begin() + (std::ptrdiff_t)i);
            cache_.release(*r, active);
            r->seq_ = infer::Sequence{};
            active_count_.store(requests(active));
        } else {
            r->parked_ = cache_.park(active, lines(), i, history(*r));
            active_count_.store(requests(active));
        }
        // A request whose client left ends as cancelled, though a fault or a failed pass was seen before its last pass let go of it; its rows went as after any error.
        const std::string end = r->cancel_.load() && why == "error" ? "cancel" : why;
        // The line is queued before the request ends, so it stands before every line of what follows the reply.
        r->stamp_end();
        ++finished_;
        prompt_total_ += r->prompt_tokens();
        generated_total_ += r->gen_.size();
        const Request::Timings t = r->timings();
        if (completion_) {
            completion_({r->id(), r->prompt_tokens(), r->reused(), r->gen_.size(), t,
                         r->first_at_ != Clock::time_point{}, end.c_str(), err.c_str(),
                         *r, r->stalls_, r->pauses_, r->taken_back_, r->recomputed_});
        } else {
            char paused[128] = "", stalled[48] = "", late[64] = "";
            if (r->pauses_)
                std::snprintf(paused, sizeof paused, ", paused %zu time%s, %zu taken back, %zu tokens recomputed", r->pauses_, r->pauses_ == 1 ? "" : "s",
                              r->taken_back_, r->recomputed_);
            if (r->stalls_) std::snprintf(stalled, sizeof stalled, ", sat out %zu pass%s", r->stalls_, r->stalls_ == 1 ? "" : "es");
            if (r->restore_late()) std::snprintf(late, sizeof late, ", a read of %zu tokens past its bound", r->restore_late());
            const Request::Passes p = r->passes();
            core::note("request: %zu prompt tokens (%zu reused), %zu generated, %.0f ms preparing, %.0f ms queued, %.0f ms to first token, %.1f tok/s, "
                         "%llu steps, %llu verifies, %llu drafted, %llu kept, %.2f ms a pass, %s%s%s%s%s",
                         r->prompt_tokens(), r->reused(), r->gen_.size(), t.prepared_ms, t.queued_ms, t.first_token_ms(), t.predicted_per_second(r->gen_.size()),
                         (unsigned long long)p.steps, (unsigned long long)p.verifies, (unsigned long long)p.drafted, (unsigned long long)p.kept, p.mean_ms(t),
                         (err.empty() ? end : end + " (" + err + ")").c_str(), paused, stalled, late, restore_line(r->restore(), t).c_str());
        }
        r->end(end, end == why ? err : "");
        moving_ = nullptr;
    }

    // What a request's restores cost, for its line: the spans as their parts and remainders, adding to its time to first token, and the figures that overlap them; empty where it neither waited for a read nor restored.
    static std::string restore_line(const Request::Restore& x, const Request::Timings& t) {
        if (!x.restores && !x.waits) return {};
        char s[512];
        std::snprintf(s, sizeof s, ", restored %zu tokens from %s (%.1f MiB, %zu restore%s, %zu wait%s, %zu at the bound, %zu failed): queued %.0f ms of waiting %.0f, holding %.0f, enqueuing %.0f, rest %.0f;"
                      " prompt %.0f ms of first pass %.0f, rest %.0f; beside them read %.0f ms, slabs %.0f ms, copies %.0f ms; after the first token %.0f ms",
                      x.tokens, x.kind, (double)x.bytes / (1 << 20), x.restores, x.restores == 1 ? "" : "s", x.waits, x.waits == 1 ? "" : "s", x.timeouts, x.failed, t.queued_ms, x.wait_ms, x.hold_ms,
                      x.enqueue_ms, t.queued_ms - x.wait_ms - x.hold_ms - x.enqueue_ms, t.prompt_ms, x.first_pass_ms, t.prompt_ms - x.first_pass_ms, x.read_ms, x.slabs_ms, x.copies_ms, x.after_first_ms);
        return s;
    }


    // At a round boundary with m_ held: sampling has joined, publication has finished, and failed requests have left active.
    void snapshot_requests(const std::vector<std::shared_ptr<Request>>& active) {
        live_requested_ = false;
        const size_t total = active_count_.load() + paused_.size() + queue_.size();
        const uint64_t prefilled = prefilled_total_.load(), published = published_total_.load();
        if (!total && !live_.total && live_.prefilled_tokens == prefilled && live_.published_tokens == published) return;
        const auto now = Clock::now();
        live_.count = 0;
        live_.total = total;
        live_.sample_elapsed_ms = (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(now - live_started_).count();
        live_.prefilled_tokens = prefilled;
        live_.published_tokens = published;
        const auto append = [&](const Request& r, const char* phase) {
            if (live_.count == LiveRequests::limit) return;
            const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - r.received_).count();
            live_.items[live_.count++] = {r.id_, r.prefilled_, r.gen_.size(), (uint64_t)std::max<int64_t>(0, elapsed),
                                        r.prompt_.size(), r.reused_.load(), phase};
            RequestView& v = live_.items[live_.count - 1];
            const auto ms = [](Clock::time_point a, Clock::time_point b) { return (uint64_t)std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count()); };
            v.queued_ms = ms(r.submitted_, r.admitted_ == Clock::time_point{} ? now : r.admitted_);
            if (r.first_at_ != Clock::time_point{}) v.first_token_ms = ms(r.received_, r.first_at_);
            v.steps = r.steps_taken_.load();
            v.verifies = r.verifies_.load();
            v.drafted = r.drafted_.load();
            v.kept = r.kept_.load();
            if (r.gen_.size() > 1 && r.pushed_ > r.first_at_) v.inter_token_ms = std::chrono::duration<double, std::milli>(r.pushed_ - r.first_at_).count() / (double)(r.gen_.size() - 1);
        };
        for (const auto& r : active) {
            if (live_.count == LiveRequests::limit) break;
            if (r->job_) continue;
            if (Cache::image_stop(*r) > r->seq_.length()) {
                append(*r, r->gen_.empty() ? "prefill" : "generate");
                continue;
            }
            append(*r, "encode");
            RequestView& v = live_.items[live_.count - 1];
            v.image_index = r->media_next_ + 1;
            v.image_count = r->media_.size();
            v.image_rows = r->media_[r->media_next_].rows;
            const ImageEncoder::Progress e = cache_.encoder().progress(r.get());
            v.pieces_done = e.done;
            v.pieces_total = e.total;
            if (e.total) v.image_elapsed_ms = (uint64_t)std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::milliseconds>(now - e.began).count());
        }
        for (const auto* waiting : {&paused_, &queue_})
            for (const auto& r : *waiting) {
                if (live_.count == LiveRequests::limit) break;
                append(*r, waiting == &paused_ ? "paused" : "queued");
            }
    }


    infer::Model& model_;
    const bpe::Tokenizer& tok_;
    size_t max_seqs_, ubatch_, max_queue_;
    const size_t limit_;                  // the tokens a request may hold (request_limit)
    const bool context_shift_;            // --context-overflow shift, which prompt_room reads
    size_t passes_ = 1;                   // the passes in flight the round plans for; slots_ holds one more for a fed decode pass on one stage that feeds
    bool feeds_ = false;                  // the one stage takes fed passes (Model::feeds); two slots alone may also be a prompt read whole and the replies' passes (Model::lets_in)
    const bool timed_;
    const size_t host_cap_;               // the host tier's bytes at most
    const CompletionReport completion_;
    const Clock::duration wait_bound_;    // the constant of a wait for a restore or a save: kWaitBound, or DiskOptions::wait in tests
    const std::optional<std::chrono::milliseconds> read_wait_;   // DiskOptions::read_wait
    const std::optional<double> recompute_row_ms_;   // DiskOptions::recompute_row_ms
    bool jobs_yield_ = false;             // this round a request waits for a job's seat or room, or could not grow, so no job continues (continues)
    bool room_awaited_ = false;           // the last round left a request that could not grow waiting for blocks that come back with no pass (await_room)
    std::optional<Clock::time_point> room_since_;   // since when it waits
    bool short_ = false;                  // this round's growth found no plan at all for a request's step (grow)
    bool stalled_now_ = false;            // this round a request could not grow, so nothing continues and the request its plan waits on leaves flight
    uint64_t formed_before_ = 0;          // the passes formed before this round's steps: a deferred host stage is for one of them, and a continuation follows one of them
    const Clock::time_point epoch_ = Clock::now();   // the stages' clocks count from here
    std::vector<char> plain_;             // per stage, whether it has a thread of its own (Recorder)
    infer::spec::Proposer* const proposer_;   // none drafts nothing
    const size_t draft_max_;             // the most drafts of one draft of a request, verified over passes where it is longer than one takes
    const size_t verify_rows_;           // the most rows a pass that verifies drafts takes: kVerifyRows, and where prompts are held no more than the ubatch, past which a marked sequence cannot go (Model::begin)
    bool crowded_ = false;               // the last pass formed verified drafts and left a prompt fewer rows of the ubatch than they took (form)
    const size_t pass_drafts_;           // the most drafts a pass verifies for a request, at most the model's mark rows less one
    const size_t draft_rows_;             // the draft rows a pass reserves (draft_rows)
    const bool priced_;
    std::vector<infer::spec::Proposer::Ask> asks_;   // the drafts being proposed, the first of them in use
    std::vector<const Request*> landed_;  // the requests of the pass being formed whose chains landed
    std::vector<std::shared_ptr<Chaining>> chains_;   // the chains on the head stage's thread not yet ended
    std::vector<std::pair<std::shared_ptr<const void>, std::string>> failed_restores_;   // restores whose part failed, reported by the stages' threads and met at the round's collect
    std::vector<Request*> askers_;        // the requests that may draft in the pass being formed
    std::vector<uint8_t> chained_;        // per such request, whether the proposer drafts for it, not its own history
    std::vector<size_t> rooms_;           // per such request, the positions its reservation leaves after its history
    std::vector<size_t> asked_;           // per such request, its place among the proposer's asks
    std::vector<std::vector<double>> keeps_;   // per request that may draft, the chance it keeps each draft
    std::vector<size_t> takes_;           // per request that may draft, the drafts the price gives it
    std::vector<size_t> wants_, turns_;   // the drafts the price kept for each, and when each last drafted (share_drafts)
    size_t draft_turn_ = 0;               // counts the passes that shared rows among drafts
    infer::spec::DraftPolicy policy_;     // draft depth, rest/backoff and round pricing, the scheduler thread's
    std::vector<infer::spec::DraftPolicy::Ask> policy_asks_;
    std::vector<double> overlay_ms_;
    struct Retirement {
        Clock::time_point at;             // when the last pass of a kind retired, if one has
        double at_ms = 0;                 // same in policy_.now_ms()
        bool any = false;
        double chain_ms = 0;              // the chains drafted since then
    };
    Retirement retirement_;               // of the passes
    std::atomic<size_t> draft_failures_{0};   // Stats::draft_failures
    std::atomic<size_t> holds_{0};            // Stats::holds
    std::atomic<size_t> stage_waits_{0};      // Stats::stage_waits
    std::atomic<bool> apart_to_come_{false};   // apart_to_come of the round now, written by the scheduler thread and read by the recorders
    std::atomic<size_t> job_stops_{0}, job_stop_rows_{0};       // Stats::job_stops, job_stop_rows
    std::atomic<size_t> prompt_stops_{0}, prompt_stop_rows_{0}; // Stats::prompt_stops, prompt_stop_rows
    std::tuple<uint64_t, EnterAsk, Enter> chosen_;   // this round's choice and what it was made from, for on_enter
    std::array<size_t, 4> entered_{};   // the choice last said (enters): the held pass, the prompts that wait, those that join and whether it stops
    bool recalled_ = false;             // passes asked to end are a job's that gives its seat or room back, so they go however their recordings ended (stop_passes)
    std::atomic<size_t> urgent_taken_{0}, urgent_refused_{0};   // Stats::urgent_taken, urgent_refused
    infer::spec::Record tally_;           // under the lock, every verify's drafts by position, a source apart
    Timing round_;                        // the scheduler thread's, published to timing_ each round
    Timing timing_;                       // under the lock
    std::vector<double> host_stage_ms_ = std::vector<double>(model_.stage_count(), 0.0);   // per stage on the host, its time since the last reading; a stage's first pass adds to it before any round has ended
    Clock::time_point span_start_;
    size_t span_rows_ = 0;                // rows the passes retired since the last reading carried
    double formed_stages_ms_ = 0;         // the round's first stages of new passes, which forming them does not count
    double formed_chains_ms_ = 0;         // and its drafters' chains, counted as drafting
    infer::ExecContext ctx_;
    std::atomic<bool> freed_{false};   // a stage's thread gave a kept scratch set back since the round began (ExecContext::freed)
    std::vector<Slot> slots_;
    infer::Model::StageSent before_{};    // the last submission of the pass retired last where it wanted no logits, which the next such retire waits for
    LogitRows logit_rows_;
    const Pools pools_;                        // the model's cache pools, which never change size
    uint64_t formed_ = 0;                      // passes formed, which orders them
    size_t replies_since_prompt_ = 0;          // the replies' passes formed after the last with prompt rows alone while prompt work waits (prompt_due)
    static constexpr uint64_t kFedLately = 64;
    uint64_t last_fed_ = 0, held_for_ = 0;     // the last fed pass formed, and the pass holds() last answered for
    bool hold_ = false;                        // that answer, until the pass after it forms (held_pass)
    struct HeldFor {
        Request* r = nullptr;
        infer::spec::Source source = infer::spec::Source::proposer;
        size_t bucket = 0;
    };
    std::vector<HeldFor> holders_;             // the requests that pass is held for, each with the source its draft was weighed as
    std::vector<uint32_t> held_history_, held_draft_;   // holds()'s walk of a history
    std::vector<infer::BatchEntry> entries_;   // the pass being formed
    struct FedDraft {
        Request* r = nullptr;
        size_t k = 0;
    };
    FedDraft fed_draft_;                       // lone device-fed draft deferred from propose() to form()'s Model::draft_round
    core::JobThreads samplers_;
    std::vector<Draw> draws_;                  // the retiring pass's rows the pool draws
    mutable std::mutex m_;
    const Clock::time_point live_started_ = Clock::now();
    uint64_t request_ids_ = 0;
    LiveRequests live_;   // last requested boundary snapshot, under m_
    mutable bool live_requested_ = false;   // polls coalesce; analytics never wakes the scheduler
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Request>> queue_;
    // Paused requests in order of first admission, the scheduler thread's; they hold nothing but a donor, and do not count against max_queue.
    std::deque<std::shared_ptr<Request>> paused_;
    size_t steady_from_ = 0;                      // the least extent from which rows are one class up to the limit
    std::atomic<size_t> active_count_{0}, paused_count_{0}, in_flight_{0}, checkpoints_{0};
    std::atomic<uint64_t> finished_{0}, prompt_total_{0}, generated_total_{0};   // what Stats gives as the totals since start
    std::atomic<uint64_t> prefilled_total_{0}, published_total_{0};
    std::atomic<uint64_t> prompt_passes_{0};                                     // Stats::prompt_passes
    std::atomic<uint64_t> argmax_rows_{0}, argmax_ids_{0}, argmax_reads_{0};     // Stats::argmax_rows, argmax_ids, argmax_reads
    std::atomic<uint64_t> fed_{0};                                                // Stats::fed
    int slices_priced_ = -1;                                                     // whether the last prompt slice on a split was priced (slice_rows), -1 before any
    std::atomic<uint64_t> continued_{0};                                         // Stats::continued
    uint64_t lines_ = 0;        // the numbers of Request::line_, under the lock
    bool warm_ended_ = false;   // under the lock, the warm-up's requests ended and what they counted not yet forgotten (forget_warm_up)
    bool sums_failed_ = false;   // a tensor group's sum gave up since the last warm-up ended (fail_all)
    bool warm_gave_up_ = false;   // under the lock, a tensor group's sum gave up in the last warm-up (forget_warm_up)
    std::string warm_error_;    // under the lock, why forget_warm_up could not restore the expert slots or join a group anew, which ends the start
    // What a change of turn at the pool's edge takes (Growth::change over the last two timed, changed_ms_ the last), each from the yield (turned_) to the first pass retired that carries the request the turn went to.
    // That request is held by its first admission's number (turn_to_), given once and to no later request: met, it is set to 0; never met, its client gone before its pass, it is left and overwritten by the next yield.
    double swap_ms_ = 0, changed_ms_ = 0;
    Clock::time_point turned_{};
    uint64_t turn_to_ = 0;
    std::atomic<size_t> yields_{0};   // pauses that gave the pool's edge to a paused request
    std::atomic<size_t> turns_without_memory_{0};   // Stats::turns_without_memory
    size_t memory_run_ = 0;           // the scheduler thread's: turns kept for want of host memory since the last one given up, said as the run starts and ends
    Clock::time_point memory_since_{};
    uint64_t pauses_ = 0;       // under the lock
    size_t stalls_ = 0;         // under the lock
    size_t waits_ = 0;          // under the lock
    size_t recomputed_ = 0;     // under the lock
    bool stopping_ = false;
    bool failed_ = false;       // under the lock, the loop serves no more (stop_serving); written by the scheduler thread alone
    std::string failure_;       // under the lock, why
    std::vector<std::shared_ptr<Request>> active_;   // the scheduler thread's, in order of first admission; declared before the recorders, so a failed loop's requests outlive them
    std::shared_ptr<Request> moving_;                // the scheduler thread's: the request `finish` or `pause` moves, in no list meanwhile, which a throw there ends
    enum class At { round, collecting, forming };
    At at_ = At::round;          // the scheduler thread's: where the round stands, which decides what a throw ends (round_failed)
    size_t failed_rounds_ = 0;   // rounds in a row that failed outside the forming of a pass
    double prompt_ms_row_ = 0;         // the scheduler thread's, a pass's milliseconds a prompt row, measured; 0 until a pass has
    static constexpr size_t kMeasuredRows = 64;   // the prompt rows a pass needs for its time to give a row's
    Cache cache_{model_, m_, pools_, max_seqs_, host_cap_, limit_, wait_bound_, read_wait_, recompute_row_ms_, epoch_};
    // The waiting lines, as the cache's calls that search them take them.
    Cache::Lines lines() { return {queue_, paused_}; }
public:
    // The cache's handler of each loss (Cache::on_move), which tests set before run.
    std::function<void(const Moved&)>& on_move = cache_.on_move;
private:
    std::atomic<int> quieting_{0};        // the scheduler's thread waits for the recorders or holds them, possibly under the lock
    bool acted_ = false;               // the scheduler thread's, whether this round advanced, collected, retired or formed anything
    bool encoded_ = false;             // and whether it ran a piece of an image's encode, which a round forming no pass may have done
    size_t pieces_since_replies_ = 0;  // an image's pieces queued since the last pass that carried replies
    double pieces_host_ms_ = 0;        // and this thread's time queuing them
    double piece_ms_ = 0;              // a piece's measured time, from the replies' passes that waited behind pieces or this thread's time running them, 0 before any did
    uint64_t jobs_posted_ = 0;           // the scheduler thread's, the hand-overs to recorders so far
    std::multiset<Clock::time_point> coming_;   // under the lock, when each request on its way to submit was received (Coming)
    uint64_t arrivals_ = 0, seen_ = 0;   // under the lock, the requests and follows submitted, and how many the round had seen as it began
    std::map<std::vector<size_t>, size_t> class_ids_;   // the scheduler thread's: each row class Model::row_class gave, numbered as first seen, for the price table
    ServiceRecord record_{model_.stage_count()};     // before the recorders' lanes, whose threads post to it
    std::vector<std::unique_ptr<std::mutex>> locks_;   // the recorders' lanes' locks; before the recorders, which refer to them
    bool quick_turn_ = true;   // the scheduler thread's: whether the next replies' pass may take the quick prompt, every other one
    ShareHold share_;          // the scheduler thread's: whether the rounds of the prompts waiting now keep the reply share's gap (plan)
    ReplyDebt debt_;           // the scheduler thread's: what the replies are still owed alone after the last chunk pass (Plan::owes)
    std::atomic<uint64_t> rule_replies_{0}, rule_chunks_{0}, rule_mixed_{0}, rule_jobs_{0};   // written by the scheduler thread, read by stats(): Stats::rule_*
    std::vector<std::unique_ptr<Recorder>> recorders_;   // per stage, one where stage_threaded; before the lanes, whose threads use them
    infer::StageLanes lanes_;   // the recorders' threads (Recorder::cv, quit); last, so they end before anything they record on
};

} // namespace server


