// Launch-record parity for device-fed draft rounds (`Model::draft_round`, `Model::feeds_drafts`):
// `infer::generate` and a one-request `server::Scheduler` over a single feeding device backend must
// produce identical greedy token IDs and queue each draft chain and its verify pass back-to-back
// through `embed_ids` without a host `wait` between chain submit and verify submit.
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "inference/generate.hpp"
#include "inference/load.hpp"
#include "inference/spec.hpp"
#include "server/scheduler.hpp"
#include "server_harness.hpp"

namespace {

struct Event {
    enum Kind { submit, wait, embed_ids } kind;
    uint64_t val = 0; // ticket for submit/wait, count for embed_ids
};

// CPU backend posing as a device backend (`is_cpu() == false`) while recording `submit`, `wait`,
// and `embed_ids` calls (plus optional invalid draft injection at argmax) to witness launch order.
struct RecordingDevice final : backend::CpuBackend {
    RecordingDevice() { set_threads(1); }
    bool is_cpu() const override { return false; }
    size_t decode_columns() const override { return 16; }

    std::mutex log_m;
    bool record = false;
    std::vector<Event> events;
    // Optional: when > 0, injects out-of-vocab id on the Nth argmax_rows call of width 1 since the first ids were embedded from the device, so a draft step and never the prompt's own argmax, which only serve runs.
    size_t inject_oov_at = 0;
    size_t argmax_single_calls = 0;
    bool embedded = false;

    backend::Ticket submit() override {
        const backend::Ticket t = backend::CpuBackend::submit();
        std::lock_guard<std::mutex> lk(log_m);
        if (record) events.push_back({Event::submit, t});
        return t;
    }

    void wait(backend::Ticket t) noexcept override {
        backend::CpuBackend::wait(t);
        std::lock_guard<std::mutex> lk(log_m);
        if (record && t) events.push_back({Event::wait, t});
    }

    void embed_ids(backend::Slice dst, backend::WeightView weight, size_t nin, size_t nrows,
                   backend::CSlice ids, size_t count) override {
        {
            std::lock_guard<std::mutex> lk(log_m);
            if (record) events.push_back({Event::embed_ids, count});
            embedded = true;
        }
        backend::CpuBackend::embed_ids(dst, weight, nin, nrows, ids, count);
    }

    void argmax_rows(backend::Slice ids, backend::CSlice logits, size_t rows, size_t n,
                     backend::CSlice after = {}, size_t skip = SIZE_MAX) override {
        backend::CpuBackend::argmax_rows(ids, logits, rows, n, after, skip);
        if (inject_oov_at && embedded && rows == 1) {
            ++argmax_single_calls;
            if (argmax_single_calls == inject_oov_at) {
                const uint32_t oov = static_cast<uint32_t>(n);
                write(*ids.buffer, ids.offset * sizeof(uint32_t), &oov, sizeof(oov));
            }
        }
    }
};

struct RoundSummary {
    size_t embed_ids_calls = 0;
    size_t device_fed_rounds = 0; // embed_ids(count>1) preceded by a submit with no intervening wait on that ticket
    size_t waits_before_verify = 0;
};

// Analyze recorded backend events during generation: count device-fed verify passes (each submit
// that executed one or more `embed_ids(count > 1)` calls) and check whether the preceding chain
// submit was waited on before the verify pass began.
RoundSummary analyze(const std::vector<Event>& evs) {
    RoundSummary s;
    uint64_t last_submit = 0;
    bool waited_last_submit = false;
    bool pass_has_verify_embed = false;
    bool pass_waited_before = false;
    for (const Event& e : evs) {
        if (e.kind == Event::submit) {
            if (pass_has_verify_embed) {
                if (pass_waited_before) ++s.waits_before_verify;
                else ++s.device_fed_rounds;
            }
            last_submit = e.val;
            waited_last_submit = false;
            pass_has_verify_embed = false;
            pass_waited_before = false;
        } else if (e.kind == Event::wait) {
            if (last_submit && e.val == last_submit) waited_last_submit = true;
        } else if (e.kind == Event::embed_ids) {
            ++s.embed_ids_calls;
            if (e.val > 1 && !pass_has_verify_embed) {
                pass_has_verify_embed = true;
                pass_waited_before = (!last_submit || waited_last_submit);
            }
        }
    }
    return s;
}

std::unique_ptr<infer::Model> make_model(const gguf::GGUFModel& file, std::shared_ptr<RecordingDevice> dev,
                                         bool with_drafter) {
    infer::PlacementRequest req;
    req.names = {"device 0"};
    infer::ModelOptions opt;
    opt.kv_tokens = 1024;
    opt.state_slots = 4;
    opt.mark_slots = with_drafter ? 2 : 0;
    opt.mark_rows = with_drafter ? 8 : 0;
    opt.argmax_rows = 32;
    req.drafter = with_drafter;
    std::vector<backend::BackendPtr> bs{std::move(dev)};
    return std::move(infer::place_model(infer::gguf_weights(file), std::move(bs), req, opt).model);
}

void run_parity_case(const gguf::GGUFModel& file, bpe::Tokenizer& tok,
                     const std::vector<uint32_t>& prompt, size_t max_tokens, size_t draft_max,
                     size_t inject_oov_at, const std::string& name) {
    // 1. Plain reference (no drafter)
    std::vector<uint32_t> plain_ids;
    {
        auto dev = std::make_shared<RecordingDevice>();
        auto m = make_model(file, dev, false);
        infer::Sampling gp;
        gp.max_tokens = (int)max_tokens;
        gp.temp = 0.0f;
        gp.ignore_eos = true;
        infer::RNG rng;
        plain_ids = infer::generate(*m, tok, gp, rng, m->prefill(prompt), [](const std::string&) {});
    }

    // 2. infer::generate with embedded drafter (Model::draft_verify -> Model::draft_round)
    std::vector<uint32_t> gen_ids;
    RoundSummary gen_sum;
    size_t gen_device_fed = 0;
    {
        auto dev = std::make_shared<RecordingDevice>();
        dev->inject_oov_at = inject_oov_at;
        auto m = make_model(file, dev, true);
        require(m->feeds_drafts(), name + ": model does not feed drafts on RecordingDevice");
        infer::spec::Embedded prop(*m, false);
        infer::spec::Drafting d;
        d.proposer = &prop;
        d.draft_max = draft_max;
        d.history = prompt;
        d.policy = infer::spec::DraftPolicy(/*priced=*/false);
        infer::Sampling gp;
        gp.max_tokens = (int)max_tokens;
        gp.temp = 0.0f;
        gp.ignore_eos = true;
        infer::RNG rng;
        auto logits = m->prefill(prompt);
        dev->record = true;
        gen_ids = infer::generate(*m, tok, gp, rng, std::move(logits), [](const std::string&) {}, &d);
        dev->record = false;
        gen_device_fed = d.device_fed;
        gen_sum = analyze(dev->events);
    }
    require(gen_ids == plain_ids, name + ": generate ids differ from plain");
    // Each device-fed verify submits both the target pass and draft_context with embed_ids(count>1);
    // generate's very first verify may wait once on the chain ticket while growing ctx_.
    const size_t gen_total_fed_submits = gen_sum.device_fed_rounds + gen_sum.waits_before_verify;
    require(gen_device_fed > 1 && gen_total_fed_submits >= gen_device_fed && gen_sum.waits_before_verify <= 1,
            name + ": generate device-fed rounds unexpected (device_fed=" + std::to_string(gen_device_fed) +
                " fed=" + std::to_string(gen_sum.device_fed_rounds) + " waits=" + std::to_string(gen_sum.waits_before_verify) + ")");

    // 3. server::Scheduler c1 with embedded drafter
    std::vector<uint32_t> srv_ids;
    RoundSummary srv_sum;
    {
        auto dev = std::make_shared<RecordingDevice>();
        dev->inject_oov_at = inject_oov_at;
        auto m = make_model(file, dev, true);
        require(m->feeds_drafts(), name + ": serve model does not feed drafts on RecordingDevice");
        infer::spec::Embedded prop(*m, false);
        server::SampleParams sp;
        sp.temp = 0.0f;
        sp.ignore_eos = true;
        sp.max_tokens = max_tokens;
        server::Scheduler sched(*m, tok, 1, 4, 0, false, 0, &prop, draft_max, /*priced=*/false);
        std::thread runner([&] { sched.run(); });
        dev->record = true;
        auto req = sched.submit(prompt, sp);
        for (const auto& t : drain(*req)) srv_ids.push_back(t.id);
        dev->record = false;
        sched.stop();
        runner.join();
        srv_sum = analyze(dev->events);
    }
    require(srv_ids == plain_ids, name + ": serve ids differ from plain");
    require(srv_sum.device_fed_rounds == gen_total_fed_submits,
            name + ": serve device-fed submits (" + std::to_string(srv_sum.device_fed_rounds) +
                ") != generate (" + std::to_string(gen_total_fed_submits) +
                "); embed_ids_calls srv=" + std::to_string(srv_sum.embed_ids_calls) +
                " gen=" + std::to_string(gen_sum.embed_ids_calls));
    require(srv_sum.waits_before_verify == 0,
            name + ": serve waited between chain submit and verify submit (" +
                std::to_string(srv_sum.waits_before_verify) + ")");
    std::cout << "  ok " << name << " (device_fed_rounds=" << srv_sum.device_fed_rounds
              << ", embed_ids=" << srv_sum.embed_ids_calls << ", tokens=" << srv_ids.size() << ")\n";
}

} // namespace

int main() {
    try {
        const gguf::GGUFModel hybrid = served_hybrid(kHybrid, true);
        bpe::Tokenizer tok(hybrid);
        const std::vector<uint32_t> prompt = prompt_of(7, 12, (uint32_t)kHybrid.vocab);
        run_parity_case(hybrid, tok, prompt, 24, 3, 0, "device_fed_mtp");
        run_parity_case(hybrid, tok, prompt, 24, 3, 2, "device_fed_mtp_oov_draft");
        std::cout << "draft-round-parity: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "draft-round-parity: FAIL: " << e.what() << "\n";
        return 1;
    }
}
