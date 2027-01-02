#pragma once
// One request from submission to completion, with its sampling settings, its channel and the state the scheduler and the cache keep on it (docs/SERVER.md).
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "backends/expert_tier.hpp"
#include "inference/logprobs.hpp"
#include "inference/reply.hpp"
#include "inference/sampler.hpp"
#include "inference/spec.hpp"
#include "model/runtime.hpp"
#include "server/image_encoder.hpp"
#include "server/policy.hpp"
#include "server/service_record.hpp"

namespace server {

// The error a request ends with where memory is too short for its own text: short enough that a string holds it without an allocation.
inline constexpr const char* kNoMemory = "no host memory";

// A request's sampling settings, with the defaults and ranges of infer::Sampling, and what only a request has: no cap and log-probabilities.
struct SampleParams : infer::Sampling {
    // No cap from the client, or one past the room its prompt leaves: submit sets max_tokens to that room, and its blocks are reserved as it grows.
    bool until_limit = false;
    // Each sampled token's log-probability, and the `top_logprobs` most likely tokens at its position, on its channel (Request::Token); computed only when asked.
    // They come from the logits row the sampler reads, before the penalty, the temperature, top-k and top-p: the model's own distribution.
    bool logprobs = false;
    size_t top_logprobs = 0;
};

// An image's rows from the last whole block it reaches into, which a history forked at that block reads, so a fork inside the image encodes nothing (docs/VISION.md, section 5).
// The request and each entry holding its history keep them, counted in the entry's bytes and freed with it (Cache::keep_tail).
struct ImageTail {
    std::array<uint8_t, 32> digest{};
    size_t rows = 0, from = 0;
    std::shared_ptr<const std::vector<float>> encoded;
    size_t bytes() const { return encoded ? encoded->size() * sizeof(float) : 0; }
};

// One request from submission to completion: the connection thread reads its channel, and everything below the channel belongs to the scheduler thread.
class Request {
public:
    using Clock = std::chrono::steady_clock;

    // `stable` is how much of the prompt a follow-up turn would begin with, the whole prompt for a text, and `message` where its last user message starts, 0 where that is not known (docs/SPECULATIVE.md, section 2).
    // `received` is when its connection read it, before the prompt was rendered, tokenized and cut.
    Request(std::vector<uint32_t> prompt, SampleParams params, size_t stable = std::numeric_limits<size_t>::max(), size_t message = 0, Clock::time_point received = Clock::now())
        : prompt_(std::move(prompt)), params_(std::move(params)), stable_(std::min(stable, prompt_.size())), message_(std::min(message, prompt_.size())),
          received_(std::min(received, Clock::now())), submitted_(Clock::now()) {}

    // A sampled token as the channel delivers it; with logprobs asked, its log-probability and the most likely tokens at its position, most likely first.
    struct Token {
        uint32_t id = 0;
        float logprob = 0.0f;
        std::vector<infer::TokenLogprob> top;
        // With logprobs asked, the logits row the id was sampled from, which the channel carries to next and next turns into the values.
        std::vector<float> row;
    };
    // The most tokens of a request that wait on its channel with their rows.
    // A reader this far behind gets the next tokens' values computed by the scheduler instead, so however slowly a client reads, a request holds this many rows and two more.
    static constexpr size_t kRowsWaiting = 8;
    // What a wait on the channel until `until` found: a sampled token, the end of the request with `finish` set ("eos", "stop", "length", "cancel" or "error"), or neither.
    // A token's row becomes its log-probabilities here, in the reader's thread, so no pass waits for a walk over the vocabulary, and goes back for a later pass to fill.
    enum class Next { id, end, timeout };
    Next next(Token& t, Clock::time_point until) {
        {
            std::unique_lock<std::mutex> lk(m_);
            if (!cv_.wait_until(lk, until, [&] { return !out_.empty() || done_; })) return Next::timeout;
            if (out_.empty()) return Next::end;
            t = std::move(out_.front());
            out_.pop_front();
            if (!t.row.empty()) --rows_;
        }
        if (!t.row.empty()) {
            if (cancel_.load()) {
                t.row = std::vector<float>();
                return Next::id;
            }
            fill(t, t.row.data(), t.row.size(), params_.top_logprobs);
            std::lock_guard<std::mutex> lk(m_);
            spare_.push_back(std::move(t.row));
            t.row = std::vector<float>();
        }
        return Next::id;
    }
    // Tokens on the channel still carrying their rows, at most kRowsWaiting.
    size_t rows_waiting() const {
        std::lock_guard<std::mutex> lk(m_);
        return rows_;
    }
    std::string finish() const {
        std::lock_guard<std::mutex> lk(m_);
        return finish_;
    }
    std::string error() const {
        std::lock_guard<std::mutex> lk(m_);
        return error_;
    }
    // Set by the connection thread when the client goes away; at its next round the scheduler drops the request from the queue or from the batch, once no pass in flight holds it.
    void cancel() { cancel_.store(true); }
    uint64_t id() const { return id_; }
    // The client's prompt tokens.
    size_t prompt_tokens() const { return prompt_.size(); }
    // Prompt tokens taken from a donor's cache rather than prefilled.
    size_t reused() const { return reused_.load(); }
    // The rows of its history a read from disk it waited for covered, where the wait reached its bound and it computed them instead; 0 otherwise.
    size_t restore_late() const { return restore_late_.load(); }
    // Milliseconds from its reading to its submission (the prompt rendered, tokenized and cut), from submission to admission, from admission to the first token, and from the first token to the end; read once the request has ended.
    struct Timings {
        double prepared_ms = 0, queued_ms = 0, prompt_ms = 0, predicted_ms = 0;
        // What the client waits for its first token, from the request's reading.
        double first_token_ms() const { return prepared_ms + queued_ms + prompt_ms; }
        // The tokens predicted_ms covers: those after the first, which came with the prompt's pass.
        static size_t predicted(size_t tokens) { return tokens > 1 ? tokens - 1 : 0; }
        static double per_second(size_t n, double ms) { return ms > 0 ? 1000.0 * (double)n / ms : 0.0; }
        double predicted_per_second(size_t tokens) const { return per_second(predicted(tokens), predicted_ms); }
    };
    // What its restores from host memory or disk cost, read once the request has ended: restores, waits and each part (docs/SERVER.md, What a restore cost).
    // wait_ms, hold_ms and enqueue_ms fall in queued_ms and first_pass_ms in prompt_ms; a part that ends after the first token (a resume's) is after_first_ms; read_ms, slabs_ms and copies_ms overlap them, so they are not addends.
    struct Restore {
        const char* kind = "none";
        size_t restores = 0, tokens = 0, waits = 0, timeouts = 0, failed = 0, copies = 0, first_passes = 0, after_first = 0;
        uint64_t bytes = 0;
        double wait_ms = 0, read_ms = 0, slabs_ms = 0, hold_ms = 0, enqueue_ms = 0, copies_ms = 0, first_pass_ms = 0, after_first_ms = 0;
        // A part of `ms` ending now goes to `span` before the first token and to after_first_ms after it; under the request's lock, which first_ is set under.
        void part(double& span, double ms, Clock::time_point first) {
            if (first == Clock::time_point{}) {
                span += ms;
                return;
            }
            ++after_first;
            after_first_ms += ms;
        }
    };
    // Its passes that gave tokens: steps without drafts, and verifies with the drafts they fed and kept; the mean pass is its time after the first token over its passes after the first.
    struct Passes {
        uint64_t steps = 0, verifies = 0, drafted = 0, kept = 0;
        double mean_ms(const Timings& t) const { return steps + verifies > 1 ? t.predicted_ms / (double)(steps + verifies - 1) : 0.0; }
    };
    Passes passes() const {
        const uint64_t all = steps_taken_.load(), v = verifies_.load();
        return {all - v, v, drafted_.load(), kept_.load()};
    }
    Restore restore() const {
        std::lock_guard<std::mutex> lk(m_);
        return restore_;
    }
    Timings timings() const {
        std::lock_guard<std::mutex> lk(m_);
        auto ms = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        Timings t;
        t.prepared_ms = ms(received_, submitted_);
        if (admitted_ != Clock::time_point{}) t.queued_ms = ms(submitted_, admitted_);
        if (first_ != Clock::time_point{}) t.prompt_ms = ms(admitted_, first_), t.predicted_ms = ms(first_, ended_);
        return t;
    }

private:
    friend class Scheduler;
    friend class Cache;
    friend size_t history_tokens(const Request& r);
    friend const uint32_t* token_ptr(const Request& r, size_t at);
    friend std::vector<uint32_t> history(const Request& r);
    friend size_t requests(const std::vector<std::shared_ptr<Request>>& active);
    // A token's log-probability and the `top` most likely tokens at its position, from the row of n logits it was sampled from.
    static void fill(Token& t, const float* row, size_t n, size_t top) {
        const double lse = infer::log_sum_exp(row, n);
        t.logprob = infer::logprob(row, lse, t.id);
        t.top = infer::top_logprobs(row, n, lse, top);
    }
    // A token onto the channel; when `spare` is given, a row next has finished with comes back through it.
    void push(Token t, std::vector<float>* spare = nullptr) {
        std::lock_guard<std::mutex> lk(m_);
        if (first_ == Clock::time_point{}) first_ = Clock::now();
        if (!t.row.empty()) ++rows_;
        if (spare && !spare_.empty()) {
            *spare = std::move(spare_.back());
            spare_.pop_back();
        }
        out_.push_back(std::move(t));
        cv_.notify_all();
    }
    // Its end time, which `end` keeps when set, so its line can give its timings before its client is answered.
    void stamp_end() {
        std::lock_guard<std::mutex> lk(m_);
        ended_ = Clock::now();
    }
    void end(const std::string& why, const std::string& err = "") {
        std::lock_guard<std::mutex> lk(m_);
        if (ended_ == Clock::time_point{}) ended_ = Clock::now();
        finish_ = why;
        error_ = err;
        done_ = true;
        cv_.notify_all();
    }

    std::vector<uint32_t> prompt_;   // never changed but for a job's, which grows as the reply it follows is written
    SampleParams params_;   // never changed once made, since next reads it in the connection thread
    const size_t stable_;
    const size_t message_;
    std::vector<uint32_t> cut_;    // a cut prompt's uncut rows through the first one the cut dropped (Api::fit), whose holders admission supersedes
    MessageSpans spans_;           // where its messages end and their roles, from the chat route (Api::message_spans), for a turn that reuses little
    mutable std::mutex m_;
    std::condition_variable cv_;
    std::deque<Token> out_;
    size_t rows_ = 0;                          // tokens in out_ carrying their rows
    std::vector<std::vector<float>> spare_;    // rows next has finished with, for push to hand back
    bool done_ = false;
    std::string finish_, error_;
    std::atomic<bool> cancel_{false};
    std::atomic<size_t> reused_{0};
    std::atomic<size_t> restore_late_{0};
    Clock::time_point received_, submitted_, admitted_, first_, ended_;   // admitted_ is set once, under m_
    Restore restore_;   // under m_, written by the scheduler's thread at each part (Scheduler::promote, finish_read, end_wait)

    // Scheduler state.
    uint64_t id_ = 0, prefilled_ = 0;
    // The history is the prompt then the generated tokens, neither ever rewritten; the cache holds its first seq_.length(), which is all the progress there is.
    infer::Sequence seq_;
    std::string finish_pending_;   // set by a sampled end, acted on after the pass
    std::string error_pending_;    // with finish_pending_ "error", what failed
    std::vector<size_t> need_;     // blocks reserved for it, per cache pool
    std::vector<RowClass> classes_;   // how its history was computed, stretch by stretch; empty until the first admission
    // Its prompt's images in prompt order with their digests, any rows given held until a sequence takes them (docs/VISION.md, section 5).
    // `encode_` begins image i's encode on the scheduler's thread (ImageSteps); the sequence holds the images before `media_next_`, and its slices stop at the next one's first row until it has its rows.
    std::vector<infer::MediaRun> media_;
    std::function<ImageSteps(size_t)> encode_;
    size_t media_next_ = 0;
    uint32_t last_id_ = 0;
    size_t alone_to_ = 0;   // behind an expert that never came, the end of the rows it lost: its passes run alone until its history is whole up to there, and one that faults ends it (recover); 0 for none
    bool fed_void_ = false;        // its row in the fed pass in flight is void: the pass before gave it no usable id there, or it ended (docs/SERVER.md, Fed decode)
    // Drafting (docs/SPECULATIVE.md, section 3): its record, the draft its own history gave ahead of the proposer, and the verify its pass in flight carries, its last pick then the drafts, empty for a decode entry.
    infer::spec::Record record_;
    bool round_lost_ = false;      // its draft round failed and may have cost it its history, so it asks the proposer for no more drafts
    bool wants_drafts_ = false;    // whether its price wanted drafts when a pass last asked, for the passes formed beside that one (pass_part)
    size_t drafted_turn_ = 0;      // when a pass last gave it rows for drafts (share_drafts)
    std::vector<uint32_t> own_draft_;
    std::vector<uint32_t> verify_;
    infer::spec::LongDraft long_draft_;   // its draft longer than a pass verifies, whose rest a later pass takes
    // The drafts its chain on the head stage's thread gave for its history at length chained_at_, which its next pass verifies (Scheduler::propose).
    std::vector<uint32_t> chained_;
    size_t chained_at_ = SIZE_MAX;
    std::vector<uint32_t> gen_;
    std::optional<infer::Reply> reply_;   // where the reply ends, set by Scheduler::make; a job never draws
    infer::RNG rng_;
    std::vector<float> logits_;    // with logprobs asked, the copy of the row its next token goes to the channel with
    uint64_t admission_ = 0;       // order of first admission, by which room goes; set once
    uint64_t paused_as_ = 0;       // donor_ as its last pause set it, kept through the resume: the id of the copy that pause left in host memory
    uint64_t line_ = 0;            // its place in the line of what waits (admit_waiting): the number it took at its submission, 0 once paused for another's growth, and a new number when it gives the pool's edge up; under the lock
    size_t edge_steps_ = 0;        // growth steps it took, its admission one of them, while an uncapped request was paused, and when it took the last
    Clock::time_point stepped_{};
    uint64_t donor_ = 0;           // the donor its last pause left, which it takes back whole on resuming unless something evicted it
    uint64_t landed_ = 0;          // the formation order of the last pass it left flight from
    bool stalled_ = false;         // it could not grow before this pass and sits it out
    size_t stalls_ = 0;            // passes it sat out
    size_t pauses_ = 0;            // times it was paused
    size_t taken_back_ = 0;        // resumes that took its donor back
    size_t reached_ = 0;           // the longest history its cache has held, past which nothing is recomputed
    size_t recomputed_ = 0;        // rows its resumes computed again
    bool first_pass_ = false;      // a promotion it took waits for its next pass to retire, whose time is Restore::first_pass_ms
    Clock::time_point first_at_{}, pushed_{};   // when its first token and its last went to the channel, the scheduler thread's copies for the service record
    StepTokens steps_;                          // its tokens a step as a reply, which the service rule's gap follows
    std::atomic<uint64_t> steps_taken_{0}, verifies_{0}, drafted_{0}, kept_{0};   // its steps, those that verified drafts and the drafts fed and kept, for the live view
    Clock::time_point first_before_{};   // first_ as that promotion found it: unset where the pass gives the first token, so the pass is in prompt_ms
    size_t boundary_at_ = 0;       // on a model that keeps a state, where the slice that reaches it keeps the state as a message boundary, again where the prompt is read again; 0 for none
    size_t boundary_kept_ = 0;     // where its pass in flight keeps that state, inside that pass's slice or at its end, which goes to host memory once that pass retires; 0 for none
    // What of the request only the cache reads and writes (Cache), kept apart from the scheduler's fields.
    struct CacheState {
        std::vector<ImageTail> tails;   // its images' last rows, its own encodes' and those of the history it forked
        backend::ExpertTier::Turn turn;   // while it is paused, its place in the experts' ranking, which no loss of its history ends
        bool boundary_tail = false;     // its boundary (boundary_kept_) is kTailTokens before its prompt's end rather than at its last user message's start, so it takes only room that loses nothing
        infer::Sequence boundary_seq;   // a fork holding that boundary's checkpoint slot until its first token, when it goes to host memory (Cache::boundary_out)
        // The disk entry whose read it waits for before admission, which requests behind it that fit may pass (docs/design/DISK-TIER.md, Restore).
        // Also when the wait began, the most it lasts (the shared tokens recomputed at the measured prompt rate), and whether its match on disk was looked for.
        uint64_t disk_wait = 0;
        std::chrono::steady_clock::time_point disk_since, disk_until;
        bool disk_checked = false;
        size_t disk_rows = 0;   // the rows of its history the read or proof it waits for covers
        bool looked = false;    // a job prefetch has looked at since it joined the line, which reading waits for
        bool whole = false;     // a job's ids follow the whole reply rather than the part written so far
        bool no_room = false;   // a job that has said it waits for spare room (enter), said once
        // A job's: each turn of a kept conversation it gave way to, the blocks per pool that turn took beyond its fork, the tokens of that fork and the turn, which the job leaves free while the conversation stays (Cache::job_spare).
        struct Room {
            std::vector<size_t> blocks;
            std::vector<uint32_t> tokens;
            std::weak_ptr<const Request> by;
        };
        std::vector<Room> rooms;
    };
    CacheState cache_state_;
    std::vector<std::pair<size_t, size_t>> slice_plan_;   // a lone uncapped prompt's planned SlicePeriods::cut slices on a split
    std::vector<double> slice_finish_;                    // that cut's predicted stage finish for SlicePeriods wall-time calibration
    size_t slice_plan_at_ = 0, slice_plan_idx_ = 0;
    std::shared_ptr<SliceRun> slice_run_;                 // pure-prompt slice busy times collected for Model::observe_slices
    size_t keep_at_ = 0;           // on a model that keeps a state, where the slice that reaches it keeps the state as a checkpoint, again where the prompt is read again; 0 for none
    Clock::time_point rows_at_{};  // when a pass last took or gave back its prompt rows, from which the share rule counts its wait for rows
    double lost_ms_ = 0;           // the time its passes had run as they were stopped (Scheduler::take_back), which the next choice counts (server::enter)
    uint64_t joins_ = 0;           // the held pass it joins, by its place in formation order, as this round's choice has it (Scheduler::enters); 0 for none
    Clock::time_point read_at_{};  // when its last pass with prompt rows formed, which a prompt waiting by then had no room in (Scheduler::beside_share)
    bool finished_ = false;        // it has left the active set for good
    uint64_t parked_ = 0;          // the donor it left as it finished
    size_t parked_at_ = 0;         // where that donor's state stands, by which any holder of the state is known (Cache::turn_state)
    // The proof of another build's files on its history's path (Scheduler::prove): its id, where the slice that reaches it ends for the next comparison and whether that one takes the state there.
    // `unproved_` says its cache holds rows restored from those files, which leave with a proof that does not end equal.
    uint64_t proof_ = 0;
    size_t prove_at_ = 0;
    bool prove_state_ = false, unproved_ = false;
    // A job (docs/SPECULATIVE.md, section 2, Idle re-prefill): an internal request whose prompt is what the conversation's next turn begins with after request `of_`'s reply, read as prompt rows of one class and kept as a donor.
    bool job_ = false;
    bool warm_ = false;            // a start's warm-up request (Scheduler::warm), which takes no id and leaves no request line or donor
    bool room_wait_ = false;       // waiting for a donor's write, or for room for a restore, before its admission (waits_for_room), since room_since_
    bool room_timed_out_ = false;  // that wait reached its bound, counted once
    std::chrono::steady_clock::time_point room_until_{};   // when the wait is looked at again, its end at the latest; worked out anew each round (Cache::waits_for_room)
    std::chrono::steady_clock::time_point room_since_{};
    AwaitedCost room_cost_;        // the donor whose write it waits for and the most its rows cost to compute again meanwhile
    std::shared_ptr<Request> of_;
    uint64_t source_ = 0;          // the donor a job forked
};

// The tokens of r's history, prompt then generated: what a resume holds its cache to.
inline size_t history_tokens(const Request& r) { return r.prompt_.size() + r.gen_.size(); }

// The active requests a client waits on, jobs left out.
inline size_t requests(const std::vector<std::shared_ptr<Request>>& active) {
    return (size_t)std::count_if(active.begin(), active.end(), [](const std::shared_ptr<Request>& r) { return !r->job_; });
}

// Where history token `at` of r lies, prompt or generated; a stretch never spans the two, since the prompt's own ends with it.
inline const uint32_t* token_ptr(const Request& r, size_t at) {
    return at < r.prompt_.size() ? r.prompt_.data() + at : r.gen_.data() + (at - r.prompt_.size());
}

// A request's history, its prompt then what it generated, which a donor keeps as tokens.
inline std::vector<uint32_t> history(const Request& r) {
    std::vector<uint32_t> h = r.prompt_;
    h.insert(h.end(), r.gen_.begin(), r.gen_.end());
    return h;
}

} // namespace server
