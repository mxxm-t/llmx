// Draft-policy parity between infer::generate and a one-request server::Scheduler (docs/SPECULATIVE.md, section 3; docs/TESTS.md).
#include <chrono>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

#include "inference/generate.hpp"
#include "server_harness.hpp"
#include "tiny_qwen.hpp"

namespace {

constexpr size_t kVocab = 16;

// A CPU backend that records each post-prefill pass's draft depth (rows - 1) and advances a scripted clock.
struct ScriptedBackend final : backend::CpuBackend {
    double* clock_ms = nullptr;
    double plain_ms = 10.0, verify_base_ms = 12.0, verify_row_ms = 3.0;
    bool active = false, skip_prefill = false, plays_device = false;
    size_t last_rows = 0;
    std::vector<size_t> depths;

    ScriptedBackend() { set_threads(1); }
    bool is_cpu() const override { return !plays_device; }
    size_t decode_columns() const override { return 32; }
    void matmul(backend::WeightView weight, backend::CSlice x, backend::Slice y,
                size_t nin, size_t nout, size_t nbatch, backend::RowRuns runs = {}, backend::Dtype dtype = backend::Dtype::f16) override {
        if (nout == kVocab) last_rows = nbatch;
        backend::CpuBackend::matmul(weight, x, y, nin, nout, nbatch, runs, dtype);
    }
    backend::Ticket submit() override {
        if (skip_prefill && last_rows > 0) {
            skip_prefill = false;
            last_rows = 0;
            return backend::CpuBackend::submit();
        }
        if (active && last_rows > 0) {
            const size_t k = last_rows - 1;
            depths.push_back(k);
            if (clock_ms) *clock_ms += k == 0 ? plain_ms : verify_base_ms + verify_row_ms * (double)k;
        }
        last_rows = 0;
        return backend::CpuBackend::submit();
    }
};

// A proposer whose first `keep` drafts equal the plain run's tokens and whose next draft misses, advancing the scripted clock.
struct ScriptedProposer final : infer::spec::Proposer {
    double* clock_ms = nullptr;
    const std::vector<uint32_t>* truth = nullptr;
    size_t prompt = 0;
    size_t keep_early = 0, keep_late = 0, switch_at = 0;
    double chain_step_ms = 1.0;
    size_t calls = 0;

    void draft(infer::Sequence*, const std::vector<uint32_t>& h, size_t k, std::vector<uint32_t>& out, const infer::spec::ImageRows& = {}) override {
        ++calls;
        out.clear();
        const size_t g = h.size() - prompt;
        const size_t keep = g < switch_at ? keep_early : keep_late;
        for (size_t i = 0; i < k; ++i) {
            if (g + i >= truth->size()) break;
            uint32_t id = (*truth)[g + i];
            if (i == keep) id = (id + 1) % (uint32_t)kVocab;
            out.push_back(id);
        }
        if (clock_ms && k > 0) *clock_ms += chain_step_ms * (double)k;
    }
    bool on_device() const override { return false; }
};

std::unique_ptr<infer::Model> make_model(const gguf::GGUFModel& weights, std::shared_ptr<ScriptedBackend> b, size_t mark_rows = 32) {
    infer::PlacementRequest req;
    req.names = {"cpu 0"};
    infer::ModelOptions opt;
    opt.mark_slots = 2;
    opt.mark_rows = mark_rows;
    opt.argmax_rows = mark_rows;
    std::vector<backend::BackendPtr> bs{std::move(b)};
    return std::move(infer::place_model(infer::gguf_weights(weights), std::move(bs), req, opt).model);
}

struct Case {
    const char* name;
    double plain_ms, chain_ms, verify_base_ms, verify_row_ms;
    size_t draft_max, keep_early, keep_late, switch_at;
    size_t tokens;
    size_t min_verifies, max_verifies;
};

void run_case(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, const std::vector<uint32_t>& prompt,
              const std::vector<uint32_t>& truth, const Case& tc) {
    infer::Sampling gp;
    gp.temp = 0;
    gp.ignore_eos = true;
    gp.max_tokens = (int)tc.tokens;

    // 1. generate
    double gen_clock = 0.0;
    auto gb = std::make_shared<ScriptedBackend>();
    gb->clock_ms = &gen_clock;
    gb->plain_ms = tc.plain_ms;
    gb->verify_base_ms = tc.verify_base_ms;
    gb->verify_row_ms = tc.verify_row_ms;
    auto gm = make_model(weights, gb);
    const std::vector<float> logits = gm->prefill(prompt);
    gb->active = true;
    ScriptedProposer gp_prop;
    gp_prop.clock_ms = &gen_clock;
    gp_prop.truth = &truth;
    gp_prop.prompt = prompt.size();
    gp_prop.keep_early = tc.keep_early;
    gp_prop.keep_late = tc.keep_late;
    gp_prop.switch_at = tc.switch_at;
    gp_prop.chain_step_ms = tc.chain_ms;
    infer::spec::Drafting drafting;
    drafting.proposer = &gp_prop;
    drafting.draft_max = tc.draft_max;
    drafting.history = prompt;
    drafting.policy = infer::spec::DraftPolicy(true, [&] { return gen_clock; });
    infer::RNG rng;
    rng.seed(gp.seed);
    size_t emitted = 0;
    const std::vector<uint32_t> gen_ids = infer::generate(*gm, const_cast<bpe::Tokenizer&>(tok), gp, rng, logits,
        [&](const std::string&) { if (++emitted >= tc.tokens) gb->active = false; }, &drafting);

    // 2. Scheduler c1 (priced = true, same scripted clock)
    double srv_clock = 0.0;
    auto sb = std::make_shared<ScriptedBackend>();
    sb->clock_ms = &srv_clock;
    sb->plain_ms = tc.plain_ms;
    sb->verify_base_ms = tc.verify_base_ms;
    sb->verify_row_ms = tc.verify_row_ms;
    sb->active = true;
    sb->skip_prefill = true;
    auto sm = make_model(weights, sb);
    ScriptedProposer sp_prop = gp_prop;
    sp_prop.clock_ms = &srv_clock;
    server::SampleParams sp;
    sp.temp = 0;
    sp.ignore_eos = true;
    sp.max_tokens = (int)tc.tokens;
    server::Scheduler sched(*sm, tok, 1, 4, 1, false, 0, &sp_prop, tc.draft_max, /*priced=*/true, {}, 0, [&] { return srv_clock; });
    std::thread runner([&] { sched.run(); });
    auto req = sched.submit(prompt, sp);
    std::vector<uint32_t> srv_ids;
    server::Request::Token t;
    for (;;) {
        const auto got = req->next(t, server::Request::Clock::now() + std::chrono::seconds(60));
        if (got == server::Request::Next::end) break;
        require(got == server::Request::Next::id, "timed out waiting for server token");
        srv_ids.push_back(t.id);
    }
    sched.stop();
    runner.join();

    require(gen_ids == truth, std::string(tc.name) + ": generate ids differ from plain");
    require(srv_ids == truth, std::string(tc.name) + ": serve ids differ from plain");
    if (gb->depths != sb->depths) {
        size_t at = 0;
        const size_t n = std::min(gb->depths.size(), sb->depths.size());
        while (at < n && gb->depths[at] == sb->depths[at]) ++at;
        std::cerr << "FAIL " << tc.name << ": depth trace diverges at step " << at
                  << " (generate len=" << gb->depths.size() << " depth=" << (at < gb->depths.size() ? (long)gb->depths[at] : -1L)
                  << ", serve len=" << sb->depths.size() << " depth=" << (at < sb->depths.size() ? (long)sb->depths[at] : -1L) << ")\n";
        std::exit(1);
    }
    size_t verifies = 0;
    for (size_t d : gb->depths) verifies += d > 0;
    require(verifies >= tc.min_verifies && verifies <= tc.max_verifies,
            std::string(tc.name) + ": verify count " + std::to_string(verifies) + " outside [" +
            std::to_string(tc.min_verifies) + ", " + std::to_string(tc.max_verifies) + "]");
    std::cout << "  ok " << tc.name << " (" << gb->depths.size() << " passes, " << verifies << " verifies identical)\n";
}


// On a model that feeds (Model::feeds), a server with a resting drafter keeps a second slot and runs fed decode passes like generate.
void fed_parity(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, const std::vector<uint32_t>& prompt,
                const std::vector<uint32_t>& truth) {
    const size_t tokens = 256;
    infer::Sampling gp;
    gp.temp = 0;
    gp.ignore_eos = true;
    gp.max_tokens = (int)tokens;

    // 1. generate on feeding device with a never-paying drafter
    double gen_clock = 0.0;
    auto gb = std::make_shared<ScriptedBackend>();
    gb->plays_device = true;
    gb->clock_ms = &gen_clock;
    gb->plain_ms = 10.0;
    gb->verify_base_ms = 14.0;
    gb->verify_row_ms = 4.0;
    auto gm = make_model(weights, gb);
    require(gm->feeds(), "fed_parity: model does not feed on device-playing CPU backend");
    const std::vector<float> logits = gm->prefill(prompt);
    gb->active = true;
    ScriptedProposer gp_prop;
    gp_prop.clock_ms = &gen_clock;
    gp_prop.truth = &truth;
    gp_prop.prompt = prompt.size();
    gp_prop.keep_early = 0;
    gp_prop.keep_late = 0;
    gp_prop.chain_step_ms = 2.0;
    infer::spec::Drafting drafting;
    drafting.proposer = &gp_prop;
    drafting.draft_max = 7;
    drafting.history = prompt;
    drafting.policy = infer::spec::DraftPolicy(true, [&] { return gen_clock; });
    infer::RNG rng;
    rng.seed(gp.seed);
    size_t emitted = 0;
    const std::vector<uint32_t> gen_ids = infer::generate(*gm, const_cast<bpe::Tokenizer&>(tok), gp, rng, logits,
        [&](const std::string&) { if (++emitted >= tokens) gb->active = false; }, &drafting);
    const size_t gen_ahead = gm->ahead_passes().recorded;

    // 2. Scheduler c1 on feeding device with same never-paying drafter (passes = 0 lets Scheduler keep 2nd slot)
    double srv_clock = 0.0;
    auto sb = std::make_shared<ScriptedBackend>();
    sb->plays_device = true;
    sb->clock_ms = &srv_clock;
    sb->plain_ms = 10.0;
    sb->verify_base_ms = 14.0;
    sb->verify_row_ms = 4.0;
    sb->active = true;
    sb->skip_prefill = true;
    auto sm = make_model(weights, sb);
    ScriptedProposer sp_prop = gp_prop;
    sp_prop.clock_ms = &srv_clock;
    server::SampleParams sp;
    sp.temp = 0;
    sp.ignore_eos = true;
    sp.max_tokens = (int)tokens;
    server::Scheduler sched(*sm, tok, 1, 4, /*passes=*/0, false, 0, &sp_prop, 7, /*priced=*/true, {}, 0, [&] { return srv_clock; });
    std::thread runner([&] { sched.run(); });
    auto req = sched.submit(prompt, sp);
    std::vector<uint32_t> srv_ids;
    server::Request::Token t;
    for (;;) {
        const auto got = req->next(t, server::Request::Clock::now() + std::chrono::seconds(60));
        if (got == server::Request::Next::end) break;
        require(got == server::Request::Next::id, "fed_parity: timed out waiting for server token");
        srv_ids.push_back(t.id);
    }
    const server::Scheduler::Stats st = sched.stats();
    sched.stop();
    runner.join();

    const std::vector<uint32_t> want(truth.begin(), truth.begin() + tokens);
    require(gen_ids == want, "fed_parity: generate ids differ from plain");
    require(srv_ids == want, "fed_parity: serve ids differ from plain");
    require(st.fed > 0, "fed_parity: server with resting drafter ran 0 fed passes (generate ahead=" + std::to_string(gen_ahead) + ")");
    require(st.argmax_ids >= 200, "fed_parity: server argmax_ids too low (" + std::to_string(st.argmax_ids) + ")");
    // generate records one trailing pass ahead for its End::fed KV flush on the final token, which serve does not.
    require(st.fed == gen_ahead,
            "fed_parity: serve fed passes (" + std::to_string(st.fed) + ") != generate ahead (" + std::to_string(gen_ahead) + ")");
    std::cout << "  ok fed_parity (gen_ahead=" << gen_ahead << ", srv_fed=" << st.fed << ", argmax_ids=" << st.argmax_ids << ")\n" << std::flush;
}

// A non-device proposer (such as lookup) drafting past one pass (draft_max=127 over mark_rows=16, pass_drafts=15):
// generate and a one-request Scheduler must verify the kept tail across consecutive passes with identical depth traces and proposer call counts.
void multi_pass_parity(const gguf::GGUFModel& weights, const bpe::Tokenizer& tok, const std::vector<uint32_t>& prompt,
                       const std::vector<uint32_t>& truth) {
    const size_t tokens = 256, draft_max = 127, mark_rows = 16;
    infer::Sampling gp;
    gp.temp = 0;
    gp.ignore_eos = true;
    gp.max_tokens = (int)tokens;

    // 1. generate
    double gen_clock = 0.0;
    auto gb = std::make_shared<ScriptedBackend>();
    gb->clock_ms = &gen_clock;
    gb->plain_ms = 10.0;
    gb->verify_base_ms = 12.0;
    gb->verify_row_ms = 1.0;
    auto gm = make_model(weights, gb, mark_rows);
    const std::vector<float> logits = gm->prefill(prompt);
    gb->active = true;
    ScriptedProposer gp_prop;
    gp_prop.clock_ms = &gen_clock;
    gp_prop.truth = &truth;
    gp_prop.prompt = prompt.size();
    gp_prop.keep_early = 40;
    gp_prop.keep_late = 40;
    gp_prop.chain_step_ms = 0.05;
    infer::spec::Drafting drafting;
    drafting.proposer = &gp_prop;
    drafting.draft_max = draft_max;
    drafting.history = prompt;
    drafting.policy = infer::spec::DraftPolicy(true, [&] { return gen_clock; });
    infer::RNG rng;
    rng.seed(gp.seed);
    size_t emitted = 0;
    const std::vector<uint32_t> gen_ids = infer::generate(*gm, const_cast<bpe::Tokenizer&>(tok), gp, rng, logits,
        [&](const std::string&) { if (++emitted >= tokens) gb->active = false; }, &drafting);

    // 2. Scheduler c1 with draft_max=127
    double srv_clock = 0.0;
    auto sb = std::make_shared<ScriptedBackend>();
    sb->clock_ms = &srv_clock;
    sb->plain_ms = 10.0;
    sb->verify_base_ms = 12.0;
    sb->verify_row_ms = 1.0;
    sb->active = true;
    sb->skip_prefill = true;
    auto sm = make_model(weights, sb, mark_rows);
    ScriptedProposer sp_prop = gp_prop;
    sp_prop.clock_ms = &srv_clock;
    sp_prop.calls = 0;
    server::SampleParams sp;
    sp.temp = 0;
    sp.ignore_eos = true;
    sp.max_tokens = (int)tokens;
    server::Scheduler sched(*sm, tok, 1, 4, 1, false, 0, &sp_prop, draft_max, /*priced=*/true, {}, 0, [&] { return srv_clock; });
    std::thread runner([&] { sched.run(); });
    auto req = sched.submit(prompt, sp);
    std::vector<uint32_t> srv_ids;
    server::Request::Token t;
    for (;;) {
        const auto got = req->next(t, server::Request::Clock::now() + std::chrono::seconds(60));
        if (got == server::Request::Next::end) break;
        require(got == server::Request::Next::id, "multi_pass_parity: timed out waiting for server token");
        srv_ids.push_back(t.id);
    }
    sched.stop();
    runner.join();

    const std::vector<uint32_t> want(truth.begin(), truth.begin() + tokens);
    require(gen_ids == want, "multi_pass_parity: generate ids differ from plain");
    require(srv_ids == want, "multi_pass_parity: serve ids differ from plain");
    size_t gen_verifies = 0, srv_verifies = 0;
    for (size_t d : gb->depths) gen_verifies += d > 0;
    for (size_t d : sb->depths) srv_verifies += d > 0;
    require(gp_prop.calls > 0 && gp_prop.calls < gen_verifies,
            "multi_pass_parity: generate did not continue multi-pass drafts (" + std::to_string(gp_prop.calls) + " calls / " + std::to_string(gen_verifies) + " verifies)");
    require(sp_prop.calls == gp_prop.calls,
            "multi_pass_parity: serve proposer calls (" + std::to_string(sp_prop.calls) + ") != generate (" + std::to_string(gp_prop.calls) +
            "; verifies srv=" + std::to_string(srv_verifies) + " gen=" + std::to_string(gen_verifies) + ")");
    if (gb->depths != sb->depths) {
        size_t at = 0;
        const size_t n = std::min(gb->depths.size(), sb->depths.size());
        while (at < n && gb->depths[at] == sb->depths[at]) ++at;
        std::cerr << "FAIL multi_pass_parity: depth trace diverges at step " << at
                  << " (generate len=" << gb->depths.size() << " depth=" << (at < gb->depths.size() ? (long)gb->depths[at] : -1L)
                  << ", serve len=" << sb->depths.size() << " depth=" << (at < sb->depths.size() ? (long)sb->depths[at] : -1L) << ")\n";
        std::exit(1);
    }
    std::cout << "  ok multi_pass_parity (" << gb->depths.size() << " passes, " << gen_verifies << " verifies from " << gp_prop.calls << " draft calls)\n" << std::flush;
}

} // namespace

int main() {
    const gguf::GGUFModel weights = with_tokens(tiny_qwen(2, 1024, false), kVocab);
    bpe::Tokenizer tok(weights);
    const std::vector<uint32_t> prompt = prompt_of(1, 8, (uint32_t)kVocab);

    std::vector<uint32_t> truth;
    {
        auto b = std::make_shared<ScriptedBackend>();
        auto m = make_model(weights, b);
        infer::Sampling gp;
        gp.temp = 0;
        gp.ignore_eos = true;
        gp.max_tokens = 512;
        infer::RNG rng;
        rng.seed(gp.seed);
        truth = infer::generate(*m, tok, gp, rng, m->prefill(prompt));
    }

    const Case cases[] = {
        {"paying",       10.0, 1.0, 12.0, 3.0,  7, 3,  3,  0, 512, 100, 200},
        {"never_paying", 10.0, 2.0, 14.0, 4.0,  7, 0,  0,  0, 512,   1,  20},
        {"unknown_wide", 10.0, 1.0, 11.0, 2.0, 15, 10, 10, 0, 512,  40, 120},
        {"wakeup",       10.0, 1.0, 12.0, 3.0,  7, 0,  4, 24, 512,  70, 160},
    };
    for (const Case& tc : cases) run_case(weights, tok, prompt, truth, tc);
    fed_parity(weights, tok, prompt, truth);
    multi_pass_parity(weights, tok, prompt, truth);
    std::cout << "draft-policy-parity: PASS\n";
    return 0;
}
