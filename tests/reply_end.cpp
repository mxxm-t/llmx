// Where a reply ends, read the same by infer::generate and by the server's scheduler: its ids, its end and the history it leaves, row by row of a table.
#include <iostream>

#include "inference/generate.hpp"
#include "server_harness.hpp"
#include "transition_model.hpp"

namespace {

// After the prompt "A" the model picks `sequence` on from its second token, then the end token, which ignore_eos masks so that a tie takes the lowest id, 1.
struct Row {
    const char* what;
    std::vector<uint32_t> sequence;
    std::vector<std::string> stop;
    int limit;
    bool ignore_eos;
    std::vector<uint32_t> ids;
    size_t history;       // the rows fed: the prompt and every generated token but the one the reply ends on
    const char* finish;   // the scheduler's finish reason
};

const std::vector<uint32_t> kPrompt = {1};

const std::vector<Row> kRows = {
    {"eos", {1, 2, 3, 4}, {}, 8, false, {2, 3, 4}, 4, "eos"},
    {"a stop inside one token", {1, 5, 4}, {"Y"}, 8, false, {5}, 1, "stop"},
    {"a stop across tokens", {1, 2, 3, 4}, {"\xc3\xa9"}, 8, false, {2, 3}, 2, "stop"},
    {"a stop across three tokens", {1, 2, 3, 4}, {"\xc3\xa9Z"}, 8, false, {2, 3, 4}, 3, "stop"},
    {"two stops, the second met", {1, 2, 3, 4}, {"ZA", "\xc3\xa9Z"}, 8, false, {2, 3, 4}, 3, "stop"},
    {"an empty stop beside another", {1, 2, 3, 4}, {"", "Z"}, 8, false, {2, 3, 4}, 3, "stop"},
    {"the limit", {1, 2, 3, 4}, {}, 2, false, {2, 3}, 2, "length"},
    {"the limit at the first token", {1, 2, 3, 4}, {}, 1, false, {2}, 1, "length"},
    {"ignore_eos at the limit", {1, 2, 3, 4}, {}, 6, true, {2, 3, 4, 1, 2, 3}, 6, "length"},
    {"ignore_eos and a stop past the masked eos", {1, 2, 3, 4}, {"ZA"}, 8, true, {2, 3, 4, 1}, 4, "stop"},
    {"a stop completed at the limit", {1, 2, 3, 4}, {"\xc3\xa9"}, 2, false, {2, 3}, 2, "stop"},
};

// A model of `weights` on one CPU, or on a CPU that says it is a device and keeps argmax rows, so that generate decodes a pass ahead (Model::step_ahead).
std::unique_ptr<infer::Model> model_of(const gguf::GGUFModel& weights, bool device) {
    infer::ModelOptions options;
    options.kv_tokens = kBlock;
    options.argmax_rows = device ? 2 : 0;
    infer::PlacementRequest request;
    request.names = {"device 0"};
    std::vector<backend::BackendPtr> b{hooked(1, device)[0]};
    return std::move(infer::place_model(infer::gguf_weights(weights), std::move(b), request, options).model);
}

void check(const Row& row, const std::vector<uint32_t>& ids, size_t history, const std::string& arm) {
    const std::string at = std::string(row.what) + ", " + arm;
    require(ids == row.ids, at + ": the ids differ from the table");
    require(history == row.history, at + ": the history holds " + std::to_string(history) + " rows, not " + std::to_string(row.history));
}

void generated(const Row& row, bool device) {
    const auto weights = transition_model(row.sequence);
    bpe::Tokenizer tok(weights);
    auto model = model_of(weights, device);
    require(model->feeds() == device, std::string(row.what) + ": a model decodes a pass ahead only on a device");
    infer::Sampling gp;
    gp.temp = 0;
    gp.max_tokens = row.limit;
    gp.stop = row.stop;
    gp.ignore_eos = row.ignore_eos;
    infer::RNG rng;
    const std::vector<uint32_t> ids = infer::generate(*model, tok, gp, rng, model->prefill(kPrompt));
    // No pass runs ahead of the last id a limit allows, so a reply of two ids at its limit has none.
    if (device && ids.size() > 2) require(model->ahead_passes().recorded > 0, std::string(row.what) + ": generate on a device ran no pass ahead");
    check(row, ids, (size_t)model->n_tokens(), device ? "generate a pass ahead" : "generate");
}

void served(const Row& row) {
    const auto weights = transition_model(row.sequence);
    const bpe::Tokenizer tok(weights);
    auto model = model_of(weights, false);
    server::Scheduler sched(*model, tok, 1, 64);
    size_t history = 0;
    // A scheduler with on_retire draws every token on the host, so each pass feeds what was drawn before it.
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        for (size_t e = 0; e < t.requests.size(); ++e) history = std::max(history, t.from[e] + t.rows[e]);
    };
    server::SampleParams p;
    p.temp = 0;
    p.max_tokens = row.limit;
    p.ignore_eos = row.ignore_eos;
    p.stop = row.stop;
    auto r = sched.submit(kPrompt, p);
    std::thread runner([&] { sched.run(); });
    Reply reply;
    try {
        reply = collect(*r);
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    std::vector<uint32_t> ids;
    for (const auto& t : reply) ids.push_back(t.id);
    require(r->finish() == row.finish, std::string(row.what) + ": the scheduler ended with " + r->finish() + ", not " + row.finish);
    check(row, ids, history, "scheduler");
}

}  // namespace

int main() {
    // Every row runs on every arm, so a failure names all the rows it reaches.
    size_t failed = 0;
    const auto arm = [&](const std::function<void()>& run) {
        try {
            run();
        } catch (const std::exception& e) {
            std::cerr << "reply end: " << e.what() << "\n";
            ++failed;
        }
    };
    for (const Row& row : kRows) {
        arm([&] { generated(row, false); });
        arm([&] { generated(row, true); });
        arm([&] { served(row); });
    }
    if (failed) return 1;
    std::cout << "reply end: " << kRows.size() << " rows, generate on the host and a pass ahead and the scheduler end alike, " << checks << " checks\n";
    return 0;
}
