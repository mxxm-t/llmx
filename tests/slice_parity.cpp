// Prompt slicing parity between Model::prefill and server::Scheduler over a shared SlicePeriods record (docs/TESTS.md).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "server_harness.hpp"

namespace {

// The scripted lines' unit is a second where the exact cases write milliseconds, so a prompt's predicted finish stays far above its wall time on any host, a sanitizer build's included, and the fixed-cost calibration sits at its bound.
constexpr double kSlow = 1000.0;

// A CPU backend playing a device with a scripted per-row busy_ms line, so stage prices are deterministic on any host.
struct ScriptedStageCpu : backend::CpuBackend {
    infer::StageLine reported;
    size_t rows = 0;
    std::mutex mu;
    std::vector<size_t> cut;
    std::vector<double> busy{0.0};

    explicit ScriptedStageCpu(infer::StageLine r) : reported(r) { set_threads(1); }
    bool is_cpu() const override { return false; }
    void matmul(backend::WeightView weight, backend::CSlice x, backend::Slice y,
                size_t nin, size_t nout, size_t nbatch, backend::RowRuns runs = {}, backend::Dtype dtype = backend::Dtype::f16) override {
        rows = std::max(rows, nbatch);
        backend::CpuBackend::matmul(weight, x, y, nin, nout, nbatch, runs, dtype);
    }
    backend::Ticket submit() override {
        double ms = 0.0;
        if (rows) {
            const size_t n = std::exchange(rows, 0);
            ms = reported.at(n);
            std::lock_guard<std::mutex> lk(mu);
            cut.push_back(n);
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            busy.push_back(busy.back() + ms);
        }
        const backend::Ticket t = backend::CpuBackend::submit();
        require(t + 1 == busy.size(), "scripted stage tickets were not one per submission");
        return t;
    }
    double busy_ms(backend::Ticket a, backend::Ticket b) override {
        std::lock_guard<std::mutex> lk(mu);
        return a <= b && b < busy.size() ? busy[b] - busy[a] : -1.0;
    }
    void clear_cut() {
        std::lock_guard<std::mutex> lk(mu);
        cut.clear();
    }
    std::vector<size_t> take_cut() {
        std::lock_guard<std::mutex> lk(mu);
        return std::exchange(cut, {});
    }
};

std::string fmt(const std::vector<size_t>& v) {
    std::ostringstream os;
    os << '[';
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) os << ',';
        os << v[i];
    }
    os << ']';
    return os.str();
}

gguf::GGUFModel make_split_model(uint64_t ctx) {
    const Shape tiny{4, 32, 64, 2, 2, 16, 32};
    gguf::GGUFModel m = served(tiny);
    for (auto& kv : m.kv)
        if (kv.first == "qwen3.context_length") kv.second.u = ctx;
    return m;
}

struct SplitFixture {
    std::shared_ptr<ScriptedStageCpu> s0, s1;
    infer::PlacedModel placed;
};

SplitFixture make_split(const gguf::GGUFModel& weights, infer::StageLine l0, infer::StageLine l1, size_t pool, int ubatch) {
    auto s0 = std::make_shared<ScriptedStageCpu>(l0);
    auto s1 = std::make_shared<ScriptedStageCpu>(l1);
    infer::PlacementRequest req;
    req.names = {"cpu", "cpu"};
    req.shares = {1, 1};
    req.ubatch = ubatch;
    infer::ModelOptions opts;
    opts.kv_tokens = pool;
    infer::PlacedModel placed = infer::place_model(infer::gguf_weights(weights), {s0, s1}, req, opts);
    placed.model->set_ubatch(ubatch);
    return {s0, s1, std::move(placed)};
}

std::vector<size_t> run_prefill(infer::Model& model, ScriptedStageCpu& s0, const std::vector<uint32_t>& prompt, uint32_t* first_id = nullptr) {
    model.reset();
    s0.clear_cut();
    const std::vector<float> logits = model.prefill(prompt);
    if (first_id) *first_id = (uint32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
    const std::vector<size_t> cut = s0.take_cut();
    require(cut.size() == model.prefill_slices(), "Model::prefill stage 0 cut count did not match prefill_slices");
    return cut;
}

std::vector<size_t> run_sched_one(infer::Model& model, const bpe::Tokenizer& tok, size_t max_seqs,
                                  const std::vector<uint32_t>& prompt, size_t waves, std::vector<std::vector<size_t>>* all_cuts = nullptr,
                                  uint32_t* last_id = nullptr) {
    std::vector<std::vector<Req>> ws;
    for (size_t w = 0; w < waves; ++w) {
        std::vector<uint32_t> p = prompt;
        if (w + 1 < waves) p[0] = (uint32_t)((prompt[0] + 1 + w) % 32);
        ws.push_back({Req{std::move(p), 1}});
    }
    std::vector<std::vector<size_t>> cuts(waves);
    size_t wave = 0;
    const auto replies = serve(
        model, tok, max_seqs, ws, nullptr, 0, 0, nullptr, 0, false,
        [&](const server::Scheduler::Retired& t) {
            for (size_t e = 0; e < t.rows.size(); ++e) {
                cuts[wave].push_back(t.rows[e]);
                if (t.from[e] + t.rows[e] == prompt.size()) ++wave;
            }
        },
        {}, /*settle=*/true);
    require(wave == waves, "scheduler did not finish every prompt wave");
    if (last_id) *last_id = replies.back().front().id;
    if (all_cuts) *all_cuts = cuts;
    return cuts.back();
}

} // namespace

int main() {
    try {
        constexpr size_t kPromptLen = 4096;
        constexpr int kUbatch = 1024;
        constexpr size_t kPool = 16384;
        const gguf::GGUFModel weights = make_split_model(kPool);
        const bpe::Tokenizer tok = bpe::Tokenizer(weights);
        const std::vector<uint32_t> prompt = prompt_of(11, kPromptLen, 32);

        // Cold unpriced reference cut on 2 stages, 4096 rows, ubatch 1024.
        std::vector<double> unused;
        const auto cold_pairs = infer::SlicePeriods{}.cut(0, kPromptLen, 2, (size_t)kUbatch, 0, unused);
        std::vector<size_t> cold_cut;
        for (const auto& p : cold_pairs) cold_cut.push_back(p.second);

        // 1. Model::prefill warms the shared SlicePeriods record; Scheduler (max_seqs=1, admission closed) must take the exact same priced cut immediately.
        {
            SplitFixture f = make_split(weights, {40.0 * kSlow, 0.10 * kSlow}, {40.0 * kSlow, 0.25 * kSlow}, kPool, kUbatch);
            run_prefill(*f.placed.model, *f.s0, prompt);
            run_prefill(*f.placed.model, *f.s0, prompt);
            uint32_t prefill_id = 0, sched_id = 0;
            const std::vector<size_t> prefill_cut = run_prefill(*f.placed.model, *f.s0, prompt, &prefill_id);
            require(prefill_cut != cold_cut, "case 1: warmed Model::prefill stayed on the cold cut " + fmt(prefill_cut));
            f.placed.model->reset();
            const std::vector<size_t> sched_cut = run_sched_one(*f.placed.model, tok, /*max_seqs=*/1, prompt, 1, nullptr, &sched_id);
            require(sched_cut == prefill_cut,
                    "case 1: Scheduler c1 after Model::prefill warm-up took " + fmt(sched_cut) + " != Model::prefill " + fmt(prefill_cut));
            require(sched_id == prefill_id, "case 1: Scheduler c1 first token differed from Model::prefill");
        }

        // 2. Scheduler (max_seqs=1) warms the shared SlicePeriods record on the reverse asymmetric split; Model::prefill must take the exact same priced cut immediately.
        {
            SplitFixture f = make_split(weights, {40.0 * kSlow, 0.25 * kSlow}, {40.0 * kSlow, 0.10 * kSlow}, kPool, kUbatch);
            uint32_t prefill_id = 0, sched_id = 0;
            f.placed.model->reset();
            const std::vector<size_t> sched_cut = run_sched_one(*f.placed.model, tok, /*max_seqs=*/1, prompt, 3, nullptr, &sched_id);
            require(sched_cut != cold_cut, "case 2: warmed Scheduler stayed on the cold cut " + fmt(sched_cut));
            const std::vector<size_t> prefill_cut = run_prefill(*f.placed.model, *f.s0, prompt, &prefill_id);
            require(prefill_cut == sched_cut,
                    "case 2: Model::prefill after Scheduler warm-up took " + fmt(prefill_cut) + " != Scheduler " + fmt(sched_cut));
            require(prefill_id == sched_id, "case 2: Model::prefill first token differed from Scheduler");
        }

        // 3. Two fresh independent models (Model::prefill vs Scheduler max_seqs=1) on identical scripted lines produce identical cold and warm cuts.
        {
            SplitFixture fa = make_split(weights, {40.0 * kSlow, 0.10 * kSlow}, {40.0 * kSlow, 0.25 * kSlow}, kPool, kUbatch);
            SplitFixture fb = make_split(weights, {40.0 * kSlow, 0.10 * kSlow}, {40.0 * kSlow, 0.25 * kSlow}, kPool, kUbatch);
            std::vector<std::vector<size_t>> prefill_cuts(3), sched_cuts;
            uint32_t prefill_id = 0, sched_id = 0;
            for (size_t k = 0; k < 3; ++k) prefill_cuts[k] = run_prefill(*fa.placed.model, *fa.s0, prompt, &prefill_id);
            run_sched_one(*fb.placed.model, tok, /*max_seqs=*/1, prompt, 3, &sched_cuts, &sched_id);
            require(sched_cuts[0] == prefill_cuts[0],
                    "case 3: cold Scheduler cut " + fmt(sched_cuts[0]) + " != cold Model::prefill cut " + fmt(prefill_cuts[0]));
            require(sched_cuts[2] == prefill_cuts[2],
                    "case 3: warm Scheduler cut " + fmt(sched_cuts[2]) + " != warm Model::prefill cut " + fmt(prefill_cuts[2]));
            require(sched_id == prefill_id, "case 3: first token differed between independent models");
        }

        // 4. Open admission (max_seqs=2) still caps slices to kMaxStepGapMs on top of the shared SlicePeriods lines.
        {
            SplitFixture f = make_split(weights, {40.0, 0.10}, {40.0, 0.60}, kPool, kUbatch);
            run_prefill(*f.placed.model, *f.s0, prompt);
            run_prefill(*f.placed.model, *f.s0, prompt);
            const std::vector<size_t> uncapped = run_prefill(*f.placed.model, *f.s0, prompt);
            f.placed.model->reset();
            const std::vector<size_t> open = run_sched_one(*f.placed.model, tok, /*max_seqs=*/2, prompt, 1);
            // Stage 0 + Stage 1 at 1024 rows = 142.4 + 654.4 = 796.8 ms > kMaxStepGapMs (500 ms), so the first slice under open admission must stay below the uncapped cut's upper slices.
            const size_t uncapped_max = *std::max_element(uncapped.begin(), uncapped.end());
            require(!open.empty() && open[0] < uncapped_max,
                    "case 4: open-admission Scheduler first slice " + fmt(open) + " did not respect kMaxStepGapMs below uncapped max " + std::to_string(uncapped_max));
        }

        // 5. Cold open-admission server (max_seqs=4) learns SlicePeriods lines live from retired slices (including slice 0) so the second prompt is priced, not left on the cold cut.
        {
            SplitFixture f = make_split(weights, {40.0, 0.10}, {40.0, 0.25}, kPool, kUbatch);
            std::vector<std::vector<size_t>> cuts;
            run_sched_one(*f.placed.model, tok, /*max_seqs=*/4, prompt, 2, &cuts);
            require(!f.placed.model->slice_lines(0).empty(),
                    "case 5: cold open-admission Scheduler left band 0 SlicePeriods lines empty after two prompts");
            require(cuts.size() == 2 && cuts[1] != cold_cut,
                    "case 5: warm open-admission prompt stayed on cold cut " + (cuts.size() == 2 ? fmt(cuts[1]) : std::string("none")));
        }

        std::printf("slice-parity: PASS (%zu checks)\n", checks.load());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "slice-parity: FAIL: %s\n", e.what());
        return 1;
    }
}
