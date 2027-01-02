#pragma once
// The service record (docs/SERVER.md, The price table): each stage's measured time against its predicted one, the rows by kind and the requests' waits and gaps, for /v1/health.
// A thread of its own sees each stage retire, so neither a stage nor the round waits for a measure.
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include "backends/backend.hpp"
#include "server/policy.hpp"

namespace server {

// The last kValues values of a figure and their count since start, for percentiles over the recent ones.
struct Recent {
    static constexpr size_t kValues = 1024;
    std::array<double, kValues> values{};
    uint64_t count = 0;
    void add(double v) { values[count++ % kValues] = v; }
    struct Summary {
        uint64_t count = 0;
        double p50 = 0, p95 = 0, p99 = 0, max = 0;
    };
    // The nearest-rank percentiles of the values kept, with the count since start.
    Summary summary() const {
        Summary s;
        s.count = count;
        const size_t n = (size_t)std::min<uint64_t>(count, kValues);
        if (!n) return s;
        std::vector<double> v(values.begin(), values.begin() + (std::ptrdiff_t)n);
        std::sort(v.begin(), v.end());
        const auto at = [&](double q) { return v[std::min(n - 1, (size_t)std::ceil(q * (double)n) - 1)]; };
        s.p50 = at(0.50);
        s.p95 = at(0.95);
        s.p99 = at(0.99);
        s.max = v.back();
        return s;
    }
};

// The rows passes carried since start by kind: decode entries' tokens, drafts their verifies fed, generated tokens a resume computed again, prompt rows, a job's rows read again, and the prompt and job rows by depth band.
struct RowKinds {
    uint64_t decode = 0, drafts = 0, recomputed = 0, prompt = 0, reread = 0;
    std::vector<uint64_t> by_band;
};

// One pipelined prompt prefill's pure-slice stage measurements across its slices, observed once into Model::observe_slices when every stage of every slice has been measured (docs/src/model-slicing.md).
struct SliceRun {
    using Clock = std::chrono::steady_clock;
    std::mutex m;
    size_t stages = 0, prefill = 0;
    Clock::time_point began{}, last_end{};
    std::vector<double> finish;
    std::vector<std::pair<size_t, size_t>> slices;
    std::vector<std::vector<double>> busy;
    std::vector<size_t> stage_done;
    size_t measured = 0;
    bool finalized = false, calibrate = false, observed = false, shedded = false;
};

// One stage of one pass as the record is given it once recorded: the pass's formation order, its work and prediction, when its recording began and ended, its host waits for lookup rows and in sums, and the submission that ends it.
struct StageRun {
    uint64_t pass = 0;
    size_t stage = 0;
    PassWork work;
    double predicted_ms = 0;
    std::chrono::steady_clock::time_point begun, recorded;
    double lookup_ms = 0, sum_ms = 0;
    backend::Backend* backend = nullptr;
    backend::Ticket first = 0, ticket = 0;   // the device's last ticket before the stage, and the stage's last submission there
    std::vector<std::pair<backend::Ticket, backend::Ticket>> spans{};   // a stage recorded in layer groups: each group's ticket before it and its submission, whose busy times sum to the stage's with the passes recorded between its groups left out
    std::shared_ptr<SliceRun> slice_run{};
    size_t slice_index = 0;
    bool alone = true;   // no other pass was let into its recording, whose time would count as its own
};

// What a stage's passes measured since start: passes, those predicted and the predictions' total and absolute error, those over their prediction, those fed in pieces, the longest stage time, the last kRecentPasses passes and the prices.
struct StageRecord {
    static constexpr size_t kRecentPasses = 8;
    uint64_t passes = 0, predicted = 0, over = 0;
    double measured_ms = 0, predicted_ms = 0, error_ms = 0, longest_ms = 0;
    // The measured time split: the host recording the stage, of it the waits for lookup rows and in tensor-group sums, and the device's time after the recording.
    double recording_ms = 0, lookup_ms = 0, sum_ms = 0, after_ms = 0;
    struct Pass {
        uint64_t pass = 0;
        double measured_ms = 0, predicted_ms = 0;
        PassWork work;
    };
    std::deque<Pass> recent;
    PriceTable prices;
};

// The record's owner: the scheduler posts each recorded stage and each request's times, the record's thread measures the stages, and the health reads a copy.
class ServiceRecord {
public:
    using Clock = std::chrono::steady_clock;
    explicit ServiceRecord(size_t stages) : stages_(stages), pending_(stages), last_done_(stages) {}
    // For tests: a stage's time for its work in place of the measured one, so a decision by prices does not follow the test machine's speed; set before the first post.
    std::function<double(size_t stage, const PassWork& work)> priced;
    // A stage's time runs to its end, set before the first post: on a split that is not pipelined a stage's device works after its host did, and the pass waits for both.
    bool to_end = false;
    // Feeds each retired pure-prompt slice live into the model's SlicePeriods record (Model::observe_slice), and calibrates wall time once a planned prompt completes (Model::calibrate_slices).
    std::function<bool(size_t start, size_t rows, const std::vector<double>& busy, size_t prefill)> on_slice;
    std::function<void(const std::vector<std::pair<size_t, size_t>>& slices, double wall_ms, const std::vector<double>& finish)> on_calibrate;
    ~ServiceRecord() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }
    ServiceRecord(const ServiceRecord&) = delete;
    ServiceRecord& operator=(const ServiceRecord&) = delete;

    // A stage recorded, on any thread that records; the record's thread starts with the first.
    void post(StageRun run) {
        {
            std::lock_guard<std::mutex> lk(m_);
            pending_[run.stage].push_back(std::move(run));
            if (!thread_.joinable()) thread_ = std::thread([this] { loop(); });
        }
        cv_.notify_all();
    }
    // The stage time stage s's prices predict for work `w`, 0 where they do not price it yet.
    double predict(size_t s, const PassWork& w) const {
        std::lock_guard<std::mutex> lk(m_);
        return stages_[s].prices.predict(w);
    }
    // Stage s's price of `rows` decode rows at depth band `band`, 0 before one is measured.
    double decode_ms(size_t s, size_t band, size_t rows) const {
        std::lock_guard<std::mutex> lk(m_);
        return stages_[s].prices.decode_ms(band, rows);
    }
    // Stage s's own cell of `rows` decode rows at band `band` (PriceTable::cell_ms).
    double cell_ms(size_t s, size_t band, size_t rows) const {
        std::lock_guard<std::mutex> lk(m_);
        return stages_[s].prices.cell_ms(band, rows);
    }
    // A pass's decode prices at band `band` for 0 to `most` rows with `passes` replies' passes in rotation (combine), 0 at a width some stage does not price.
    std::vector<double> decode_curve(size_t band, size_t most, size_t passes) const {
        std::lock_guard<std::mutex> lk(m_);
        std::vector<std::vector<double>> curves;
        for (const auto& st : stages_) curves.push_back(st.prices.decode_curve(band, most));
        return combine(curves, passes);
    }
    // The price a pass of `rows` decode rows is formed with (decode_curve), which its server time is reconciled with; 0 where a stage has not priced that width's cell, as before its second measure, since its first pays its one-time costs.
    double decode_price(size_t band, size_t rows, size_t passes) const {
        {
            std::lock_guard<std::mutex> lk(m_);
            for (const auto& st : stages_) {
                const auto it = st.prices.decode.find({band, rows});
                if (it == st.prices.decode.end() || !(it->second.ms > 0)) return 0;
            }
        }
        return decode_curve(band, rows, passes)[rows];
    }
    // Whether some stage's `rows` decode rows at band `band` are aged (PriceTable::decode_aged).
    bool decode_aged(size_t band, size_t rows) const {
        std::lock_guard<std::mutex> lk(m_);
        return std::any_of(stages_.begin(), stages_.end(), [&](const StageRecord& st) { return st.prices.decode_aged(band, rows); });
    }
    // A pass's price at each width (docs/SERVER.md, The price table): the larger of the slowest stage and the stages' sum over the `passes` in rotation, 0 where a stage has no price.
    static std::vector<double> combine(const std::vector<std::vector<double>>& stages, size_t passes) {
        if (stages.empty()) return {};
        std::vector<double> out(stages[0].size(), 0.0);
        for (size_t r = 0; r < out.size(); ++r) {
            double slowest = 0, sum = 0;
            bool priced = true;
            for (const auto& c : stages) {
                priced = priced && c[r] > 0;
                slowest = std::max(slowest, c[r]);
                sum += c[r];
            }
            out[r] = priced ? std::max(slowest, sum / (double)std::max<size_t>(1, passes)) : 0.0;
        }
        return out;
    }
    // Stage s's price of a prompt row in a slice of `rows` rows of class `cls` at band `band`, read alone or `riding` beside decode rows, 0 before one is measured.
    double row_ms(size_t s, size_t cls, size_t band, size_t rows, bool riding) const {
        std::lock_guard<std::mutex> lk(m_);
        return rows ? stages_[s].prices.chunk_ms({cls, band, rows}, riding) / (double)rows : 0.0;
    }
    // Stage s's price of a slice of `rows` rows for the quick rule, 0 with `step` the rows to read next and `least` a price it does not go below where it is not yet known (PriceTable::slice_ms).
    double slice_ms(size_t s, size_t cls, size_t band, size_t rows, size_t& step, double& least) const {
        std::lock_guard<std::mutex> lk(m_);
        return stages_[s].prices.slice_ms({cls, band, rows}, step, least);
    }
    // Takes out each stage's aged rides of a class and band (PriceTable::take_aged_rides).
    std::vector<PriceTable::Slices> take_aged_rides(size_t cls, size_t band) {
        std::lock_guard<std::mutex> lk(m_);
        std::vector<PriceTable::Slices> aged;
        for (StageRecord& s : stages_) aged.push_back(s.prices.take_aged_rides(cls, band));
        return aged;
    }
    // Puts them back; a size that rode since keeps its new price.
    void put_rides(std::vector<PriceTable::Slices> aged) {
        std::lock_guard<std::mutex> lk(m_);
        for (size_t s = 0; s < aged.size(); ++s) stages_[s].prices.rides.merge(aged[s]);
    }
    // Stage s's price of a slice of `rows` rows for the service rule's layout, read alone or `riding` beside decode rows, 0 while not yet priced (PriceTable::layout_ms).
    SlicePrice layout_ms(size_t s, size_t cls, size_t band, size_t rows, bool riding) const {
        std::lock_guard<std::mutex> lk(m_);
        return stages_[s].prices.layout_ms({cls, band, rows}, riding);
    }
    // Stage s's cost line of class `cls` at band `band` (PriceTable::chunk_line), which prices prompt slices on a split that is not pipelined.
    std::optional<infer::StageLine> chunk_line(size_t s, size_t cls, size_t band) const {
        std::lock_guard<std::mutex> lk(m_);
        return stages_[s].prices.chunk_line(cls, band);
    }
    // Each stage's cost line of a pass of prompt rows alone (PriceTable::prompts_line), empty while some stage has none.
    std::vector<infer::StageLine> prompts_lines() const {
        std::lock_guard<std::mutex> lk(m_);
        std::vector<infer::StageLine> out;
        for (const auto& st : stages_) {
            const auto line = st.prices.prompts_line();
            if (!line) return {};
            out.push_back(*line);
        }
        return out;
    }
    // Marks a prompt's SliceRun complete (or aborted on failure) and observes it once every posted slice's stages are measured.
    void finish_slice_run(const std::shared_ptr<SliceRun>& run, bool abort, bool keep_calibration = true) {
        if (!run) return;
        std::vector<std::pair<size_t, size_t>> obs_slices;
        std::vector<double> obs_finish;
        double obs_wall = 0;
        bool fire_cal = false;
        {
            std::lock_guard<std::mutex> slk(run->m);
            if (!keep_calibration) run->calibrate = false;
            run->finalized = true;
            if (abort) {
                run->observed = true;
            } else if (!run->observed && !run->slices.empty() && run->measured == run->slices.size() * run->stages) {
                run->observed = true;
                if (run->calibrate && !priced && !run->shedded && !run->finish.empty()) {
                    obs_slices = run->slices;
                    obs_finish = run->finish;
                    obs_wall = std::max(0.0, std::chrono::duration<double, std::milli>(run->last_end - run->began).count());
                    fire_cal = true;
                }
            }
        }
        if (fire_cal && on_calibrate) on_calibrate(obs_slices, obs_wall, obs_finish);
    }
    // A pass formed, its rows by kind.
    void formed(const RowKinds& k) {
        std::lock_guard<std::mutex> lk(m_);
        rows_.decode += k.decode;
        rows_.drafts += k.drafts;
        rows_.recomputed += k.recomputed;
        rows_.prompt += k.prompt;
        rows_.reread += k.reread;
        if (rows_.by_band.size() < k.by_band.size()) rows_.by_band.resize(k.by_band.size(), 0);
        for (size_t b = 0; b < k.by_band.size(); ++b) rows_.by_band[b] += k.by_band[b];
    }
    // A row class's least extent seen, which the health names the class by.
    void class_extent(size_t cls, size_t extent) {
        std::lock_guard<std::mutex> lk(m_);
        if (extents_.size() <= cls) extents_.resize(cls + 1, 0);
        if (!extents_[cls] || extent < extents_[cls]) extents_[cls] = extent;
    }
    // A request's first token, with its wait for admission and its time from reading to that token; and a later token's gap since the one before it.
    // A pass's reply objective while replies and prompt work both waited (docs/SERVER.md, The service rule): the gap it chose, whether the replies' pass left a chunk room and whether the step gap's maximum bound the gap.
    struct Objective {
        double gap_ms = 0;
        uint64_t met = 0, unmet = 0, capped = 0;
    };
    void objective(double gap_ms, bool met, bool capped) {
        std::lock_guard<std::mutex> lk(m_);
        objective_.gap_ms = gap_ms;
        ++(met ? objective_.met : objective_.unmet);
        objective_.capped += capped;
    }
    // The replies' share of the device at the stages of held passes posted beside them (Scheduler::beside_share): the last, the stages, the ones the prices gave, and of these the ones kPromptShare bounds.
    struct Shares {
        double last = 0;
        uint64_t stages = 0, priced = 0, bounded = 0;
    };
    void share(double share, bool priced) {
        std::lock_guard<std::mutex> lk(m_);
        shares_.last = share;
        ++shares_.stages;
        shares_.priced += priced;
        shares_.bounded += priced && share >= 1 - kPromptShare;
    }
    void first_token(double queued_ms, double first_ms) {
        std::lock_guard<std::mutex> lk(m_);
        queue_waits_.add(queued_ms);
        first_tokens_.add(first_ms);
    }
    void inter_token(double ms) {
        std::lock_guard<std::mutex> lk(m_);
        inter_tokens_.add(ms);
    }

    // Forgets every pass and request seen, once the passes posted are measured, as a record made fresh: the server's start forgets its warm-up (docs/SERVER.md, Warm-up).
    // The row classes' extents stay, since the scheduler keeps the classes it numbered.
    void forget() {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return std::all_of(pending_.begin(), pending_.end(), [](const std::deque<StageRun>& q) { return q.empty(); }); });
        stages_.assign(stages_.size(), StageRecord{});
        last_done_.assign(last_done_.size(), Clock::time_point{});
        upstream_.clear();
        rows_ = RowKinds{};
        objective_ = Objective{};
        shares_ = Shares{};
        queue_waits_ = first_tokens_ = inter_tokens_ = Recent{};
    }

    struct Snapshot {
        std::vector<StageRecord> stages;
        RowKinds rows;
        std::vector<size_t> extents;   // by row class, its least extent seen
        Recent::Summary queue_wait, first_token, inter_token;
        Objective objective;
        Shares shares;
    };
    Snapshot snapshot() const {
        std::lock_guard<std::mutex> lk(m_);
        return {stages_, rows_, extents_, queue_waits_.summary(), first_tokens_.summary(), inter_tokens_.summary(), objective_, shares_};
    }

private:
    // Each stage's oldest submission seen retired, by polling every millisecond while any waits, oldest stage first, so a pass's stage before is measured before it.
    // A stage's time is its own submissions' device time or, if longer, its recording past the latest of its recording's start, its previous pass's end and its pass's previous stage's end; the poll's end where the device keeps no times.
    void loop() {
        std::unique_lock<std::mutex> lk(m_);
        while (!stop_) {
            bool waiting = false;
            for (size_t s = 0; s < pending_.size(); ++s) {
                while (!pending_[s].empty()) {
                    // A pass's stage waits for its stage before, whose end it starts from.
                    if (s && !pending_[s - 1].empty() && pending_[s - 1].front().pass <= pending_[s].front().pass) break;
                    backend::Backend* b = pending_[s].front().backend;
                    const backend::Ticket t = pending_[s].front().ticket;
                    lk.unlock();
                    const bool done = !b || b->done(t);
                    const Clock::time_point now = Clock::now();
                    lk.lock();
                    if (!done) {
                        waiting = true;
                        break;
                    }
                    measure(pending_[s].front(), now);
                    pending_[s].pop_front();
                }
            }
            if (waiting) cv_.wait_for(lk, std::chrono::milliseconds(1));
            else {
                // Every pass posted is measured, which forget waits for.
                cv_.notify_all();
                cv_.wait(lk, [&] { return stop_ || std::any_of(pending_.begin(), pending_.end(), [](const std::deque<StageRun>& q) { return !q.empty(); }); });
            }
        }
    }
    // Under m_.
    void measure(const StageRun& r, Clock::time_point end) {
        Clock::time_point from = std::max(r.begun, last_done_[r.stage]);
        const auto up = upstream_.find(r.pass);
        if (r.stage && up != upstream_.end() && up->second.first + 1 == r.stage) from = std::max(from, up->second.second);
        double busy = r.backend && r.first < r.ticket ? r.backend->busy_ms(r.first, r.ticket) : -1.0;
        if (r.backend && r.spans.size() > 1) {
            busy = 0;
            for (const auto& [a, b] : r.spans) {
                const double group = a < b ? r.backend->busy_ms(a, b) : 0.0;
                busy = busy < 0 || group < 0 ? -1.0 : busy + group;
            }
        }
        // Without its device time a stage that let a pass in is reported from its recording's start, that pass in it, and priced by nothing.
        const bool shared = !priced && busy < 0 && !r.alone;
        if (shared) from = r.begun;
        if (busy >= 0 && !to_end) end = std::min(end, std::max(r.recorded, from + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(busy))));
        last_done_[r.stage] = end;
        if (r.stage + 1 < stages_.size()) upstream_[r.pass] = {r.stage, end};
        else if (up != upstream_.end()) upstream_.erase(up);
        // A pass abandoned before its last stage leaves its entry, which goes once passes far newer retire.
        while (!upstream_.empty() && upstream_.begin()->first + 4 * StageRecord::kRecentPasses < r.pass) upstream_.erase(upstream_.begin());
        // A pass recorded between the stage's groups retires inside it and moves that start past them, so the time is the device time of its own submissions where the device keeps times, or its recording past the start if longer.
        const double host = std::max(0.0, std::chrono::duration<double, std::milli>(r.recorded - from).count());
        const double held = std::max(0.0, std::chrono::duration<double, std::milli>(end - from).count());
        const double ms = priced ? priced(r.stage, r.work) : busy >= 0 && !to_end ? std::max(busy, host) : held;
        // The price leaves out the host's waits for lookup rows and in sums, which a read from a file or a slow peer stretches by far more than the width does; the time reported keeps them.
        // Without a device time to hold the price up, only the waits that cannot have ended before the start come off.
        const double before = busy < 0 ? std::chrono::duration<double, std::milli>(from - r.begun).count() : 0.0;
        const double waits = std::max(0.0, r.lookup_ms + r.sum_ms - before);
        const double price_ms = priced ? ms : shared ? -1.0 : std::max(busy, (to_end || busy < 0 ? held : host) - waits);
        StageRecord& st = stages_[r.stage];
        ++st.passes;
        st.measured_ms += ms;
        st.longest_ms = std::max(st.longest_ms, ms);
        st.recording_ms += std::max(0.0, std::chrono::duration<double, std::milli>(r.recorded - r.begun).count());
        st.lookup_ms += r.lookup_ms;
        st.sum_ms += r.sum_ms;
        st.after_ms += std::max(0.0, std::chrono::duration<double, std::milli>(end - std::max(r.recorded, from)).count());
        // A prediction is for the stage's own pass, so a time that holds another is no measure of it.
        if (r.predicted_ms > 0 && !shared) {
            ++st.predicted;
            st.predicted_ms += r.predicted_ms;
            st.error_ms += std::abs(ms - r.predicted_ms);
            st.over += ms > r.predicted_ms;
        }
        st.prices.observe(r.work, price_ms);
        if (r.alone && !r.work.decode_rows && !r.work.chunks.empty()) st.prices.observe_prompts(r.work.chunk_rows(), price_ms);
        st.recent.push_back({r.pass, ms, r.predicted_ms, r.work});
        if (st.recent.size() > StageRecord::kRecentPasses) st.recent.pop_front();
        if (r.slice_run) {
            const double slice_busy = priced ? ms : busy;
            std::pair<size_t, size_t> done_slice{};
            std::vector<double> done_busy;
            size_t done_prefill = 0;
            bool fire_slice = false;
            std::vector<std::pair<size_t, size_t>> obs_slices;
            std::vector<double> obs_finish;
            double obs_wall = 0;
            bool fire_cal = false;
            {
                std::lock_guard<std::mutex> slk(r.slice_run->m);
                if (!r.slice_run->observed && r.slice_index < r.slice_run->busy.size() && r.stage < r.slice_run->stages) {
                    r.slice_run->busy[r.slice_index][r.stage] = slice_busy;
                    if (r.slice_run->last_end == Clock::time_point{} || end > r.slice_run->last_end) r.slice_run->last_end = end;
                    ++r.slice_run->measured;
                    if (++r.slice_run->stage_done[r.slice_index] == r.slice_run->stages) {
                        done_slice = r.slice_run->slices[r.slice_index];
                        done_busy = r.slice_run->busy[r.slice_index];
                        done_prefill = r.slice_run->prefill;
                        fire_slice = true;
                    }
                }
            }
            bool shedded = false;
            if (fire_slice && on_slice) shedded = on_slice(done_slice.first, done_slice.second, done_busy, done_prefill);
            {
                std::lock_guard<std::mutex> slk(r.slice_run->m);
                if (shedded) r.slice_run->shedded = true;
                if (!r.slice_run->observed && r.slice_run->finalized && !r.slice_run->slices.empty() &&
                    r.slice_run->measured == r.slice_run->slices.size() * r.slice_run->stages) {
                    r.slice_run->observed = true;
                    if (r.slice_run->calibrate && !priced && !r.slice_run->shedded && !r.slice_run->finish.empty()) {
                        obs_slices = r.slice_run->slices;
                        obs_finish = r.slice_run->finish;
                        obs_wall = std::max(0.0, std::chrono::duration<double, std::milli>(r.slice_run->last_end - r.slice_run->began).count());
                        fire_cal = true;
                    }
                }
            }
            if (fire_cal && on_calibrate) on_calibrate(obs_slices, obs_wall, obs_finish);
        }
    }

    std::vector<StageRecord> stages_;                  // under m_
    std::vector<std::deque<StageRun>> pending_;        // under m_, per stage in recording order
    std::vector<Clock::time_point> last_done_;         // under m_, per stage, when its last pass seen ended
    std::map<uint64_t, std::pair<size_t, Clock::time_point>> upstream_;   // under m_, by pass, its last stage seen and when it ended
    RowKinds rows_;
    Objective objective_;
    Shares shares_;
    std::vector<size_t> extents_;
    Recent queue_waits_, first_tokens_, inter_tokens_;
    bool stop_ = false;
    mutable std::mutex m_;
    std::condition_variable cv_;
    std::thread thread_;
};

} // namespace server
