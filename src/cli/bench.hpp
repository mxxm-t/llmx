// `llmx bench`: the synthetic kernels and model, and with --model the timed prompt, reply and kernel views of a real one.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include "cli/model_command.hpp"
#include "inference/generate.hpp"
#include "model/arch/registry.hpp"
#include "server/api.hpp"

namespace cli {

// The synthetic bench's prefill of `prefill` tokens and decode of `decode` more, one token a step from a reset history, each timed in milliseconds; `timing` runs as the clock starts.
// The whole run goes once untimed first, so the timed one leaves out the model's first-run setup on its backend: the history's storage growing, kernels made on first use, a device leaving its idle clocks.
struct StepTimes {
    double prefill_ms = 0, decode_ms = 0;
};

inline StepTimes time_steps(infer::Model& model, int prefill, int decode, int vocab, const std::function<void()>& timing = {}) {
    using clock = std::chrono::steady_clock;
    StepTimes t;
    model.reset();
    for (int i = 0; i < prefill + decode; i++) model.step((uint32_t)(i % vocab));
    model.reset();
    if (timing) timing();
    auto t0 = clock::now();
    for (int i = 0; i < prefill; i++) model.step((uint32_t)(i % vocab));
    t.prefill_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    t0 = clock::now();
    for (int i = 0; i < decode; i++) model.step((uint32_t)((prefill + i) % vocab));
    t.decode_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    return t;
}

// Micro-benchmark of the backend hot paths (matmul, RMSNorm, norm+RoPE) plus end-to-end prefill/decode TPS on the synthetic model (infer::synthetic_model).
// Used by tests/perf.py as the perf-regression gate for hot-path changes.
inline int cmd_bench(int size, int iters, int threads, int prefill, int decode,
              const std::string& device) {
    // The hot paths are one backend's; with several devices listed, the first one's.
    const std::string spec = backend::device_specs(device).front();
    auto b = backend::make_backend(spec);
    if (threads > 0) b->set_threads(threads);
    note_unused_threads(threads, 0, b->threads_available());
    cli::Console out(std::cout, cli::terminal_columns(stdout));
    if (out) {
        out.title("bench");
        out.field("Device", spec);
        if (b->threads_available()) out.field("CPU workers", b->threads_available());
        out.field("Kernel repeats", iters);
    } else std::cout << "bench: threads " << b->threads_available() << "\n";

    // Square matmul: mat is [nin, nout] = [size, size], x the input of length nin and out the result of length nout, nout rows of nin/32 blocks.
    const size_t nblocks = (size_t)size / quant::Q8_0_BLOCK;
    std::vector<float> x(size, 0.5f);
    std::vector<uint8_t> mat((size_t)size * nblocks * quant::Q8_0_TYPESIZE);
    std::vector<float> src(size), w(size), dst(size);
    for (int i = 0; i < size; i++) { src[i] = std::sin((float)i * 0.01f); w[i] = 0.1f; }
    std::vector<float> cos(size / 2), sin(size / 2);
    for (int i = 0; i < size / 2; i++) { cos[i] = std::cos(0.1f); sin[i] = std::sin(0.1f); }

    const auto weights = b->adopt(mat.data(), mat.size());
    const auto x_buf = b->adopt(x.data(), x.size() * sizeof(float));
    const auto dst_buf = b->adopt(dst.data(), dst.size() * sizeof(float));

    // One untimed pass, drained, so the timed loop leaves out one-time setup such as the CPU backend starting its workers on its first parallel dispatch.
    b->matmul({quant::GGML_TYPE_Q8_0, {weights.get(), 0}}, {x_buf.get(), 0},
              {dst_buf.get(), 0}, (size_t)size, (size_t)size, 1);
    b->sync();
    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();
    for (int it = 0; it < iters; it++)
        b->matmul({quant::GGML_TYPE_Q8_0, {weights.get(), 0}}, {x_buf.get(), 0},
                  {dst_buf.get(), 0}, (size_t)size, (size_t)size, 1);
    double mm_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count() / iters;

    const auto src_buf = b->adopt(src.data(), src.size() * sizeof(float));
    const auto w_buf = b->adopt(w.data(), w.size() * sizeof(float));

    t0 = clock::now();
    for (int it = 0; it < iters; it++)
        b->rms_norm({dst_buf.get(), 0}, {src_buf.get(), 0}, {w_buf.get(), 0},
                    (size_t)size, 1e-6f);
    double rn_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count() / iters;

    // The op the model runs: one row of one head of `size` floats, at position 0 of a one-entry table.
    const auto cos_buf = b->adopt(cos.data(), cos.size() * sizeof(float));
    const auto sin_buf = b->adopt(sin.data(), sin.size() * sizeof(float));
    const uint32_t pos0 = 0;
    t0 = clock::now();
    for (int it = 0; it < iters; it++)
        b->norm_rope_partial({dst_buf.get(), 0}, {dst_buf.get(), 0}, 1, (size_t)size, (size_t)size, 1, (size_t)size, (size_t)size,
                             {w_buf.get(), 0}, 1e-6f, {cos_buf.get(), 0}, {sin_buf.get(), 0}, &pos0, backend::RopeForm{});
    double rp_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count() / iters;

    double mm_gflops = 2.0 * (double)size * (double)size / (mm_ms * 1e6);
    if (out) {
        const auto n = std::to_string(size);
        out.section("Synthetic kernels");
        out.table({"Kernel", "Size", "Time (ms)", "GFLOPS"},
                  {{"Matmul (Q8_0)", n + "x" + n, cli::decimal(mm_ms, 3), cli::decimal(mm_gflops, 2)},
                   {"RMSNorm", n, cli::decimal(rn_ms, 3), "-"}, {"Norm + RoPE", n, cli::decimal(rp_ms, 3), "-"}});
    } else {
        printf("bench: matmul %dx%d  %8.3f ms  %8.2f GFLOPS\n", size, size, mm_ms, mm_gflops);
        printf("bench: rms_norm n=%d  %8.3f ms\n", size, rn_ms);
        printf("bench: norm_rope n=%d  %8.3f ms\n", size, rp_ms);
    }

    // End-to-end TPS on a small synthetic model (2 layers, 256 embd).
    {
        const int nl = 2, ne = 256, nf = 1024, nh = 8, nk = 2, hd = 32, nv = 512;
        gguf::GGUFModel sm = infer::synthetic_model({nl, ne, nf, nh, nk, hd, nv, 12345u});
        infer::Model model(infer::gguf_weights(sm), b);

        const int P = prefill, G = decode;
        const StepTimes st = time_steps(model, P, G, nv);
        const double pre_ms = st.prefill_ms, dec_ms = st.decode_ms;
        const double pre_tps = (double)P / (pre_ms / 1e3), dec_tps = (double)G / (dec_ms / 1e3);

        if (out) {
            out.section("Synthetic model (one token per step)");
            out.table({"Phase", "Tokens", "Time (ms)", "Rate (tok/s)"},
                      {{"Prompt", std::to_string(P), cli::decimal(pre_ms, 3), cli::decimal(pre_tps, 1)},
                       {"Decode", std::to_string(G), cli::decimal(dec_ms, 3), cli::decimal(dec_tps, 1)}});
        } else {
            printf("bench: prefill %3d tok  %8.3f ms  %8.1f tok/s\n", P, pre_ms, pre_tps);
            printf("bench: decode  %3d tok  %8.3f ms  %8.1f tok/s\n", G, dec_ms, dec_tps);
        }
    }
    return 0;
}

// The fixed ids a model bench feeds, from `seed`, spread over the whole vocabulary as a text's are, so a model that reads a table by token reads as many of its rows as a prompt does.
inline std::vector<uint32_t> bench_ids(uint32_t seed, size_t n, size_t n_vocab) {
    std::vector<uint32_t> ids(n);
    for (auto& t : ids) { seed = seed * 1664525u + 1013904223u; t = uint32_t((uint64_t(seed) * n_vocab) >> 32); }
    return ids;
}

// A model bench's batched decode in tok/s: `seqs` sequences each take `prompt` in ubatch-sized passes of the model's own context, which the fit reserved, then each pass feeds every sequence its token of `gen`.
// `start` runs once the decode is set up and before its first pass, so a profile of it leaves out the sequences' prompts; the sequences are cleared after.
inline double batched_tg(infer::Model& model, const std::vector<uint32_t>& prompt, const std::vector<uint32_t>& gen, int seqs, const std::function<void()>& start) {
    std::vector<infer::Sequence> s;
    for (int i = 0; i < seqs; ++i) s.push_back(model.make_sequence());
    for (auto& q : s) model.prefill(q, prompt);
    if (start) start();
    std::vector<infer::BatchEntry> batch;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t g = 0; g < gen.size(); ++g) {
        batch.clear();
        for (auto& q : s) {
            batch.push_back(infer::BatchEntry{&q, &gen[g], 1, true});
            batch.back().reply = true;
        }
        model.step(batch.data(), batch.size());   // a server reads each pass's logits before it samples the next tokens
    }
    const double rate = (double)gen.size() * seqs / (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    for (auto& q : s) model.reset(q);
    return rate;
}

// The phases a model bench runs, named as its lines name them, all of them without --phases.
struct BenchPhases {
    std::string given;   // the flag's value, empty without it
    bool pp = true, tg = true, tg_forced = true, rollback = true, draft_phase = true;
};

// Times what generate runs after warm-up: the prompt through prefill_turn and, on one sequence, a greedy reply of `G` tokens through infer::generate with `drafts` as generate drafts (docs/CLI.md, bench).
// `text` is a file whose tokens give the depth's history and then the prompt, the next `P` or with `P` 0 the rest, and the kernel views after the reply run fixed ids (pp-synthetic, tg-forced, rollback, draft-phase).
inline int cmd_bench_model(const std::string& path, const std::string& text, const ExecOptions& exec, int P, int G, int R, bool profile, const BenchPhases& phases, int seqs, int D, Drafts& drafts) {
    const bool from_text = !text.empty();
    cli::Console out(std::cout, cli::terminal_columns(stdout));
    cli::Console status(std::cerr, cli::terminal_columns(stderr));
    if (out) {
        out.title("bench");
        if (!status) out.field("Model", std::filesystem::u8path(path).filename().u8string());
        if (!status || exec.verbose) out.field("Device", exec.device);
        out.field("Input", from_text ? text : "fixed token IDs");
        if (seqs > 1) out.field("Sequences", seqs);
        if (!phases.given.empty()) out.field("Phases", phases.given);
        std::cout << std::flush;
    }
    std::vector<uint32_t> ids;   // the text's tokens
    auto take_text = [&](const infer::LoadedModel& l) {
        ids = l.tok->encode(read_text_file(text, "bench"));
        if (P == 0) P = (int)ids.size() - D;
        if (P < 1 || ids.size() < (size_t)D + (size_t)P)
            throw std::runtime_error("bench: " + text + " holds " + std::to_string(ids.size()) + " tokens, fewer than the depth of " + std::to_string(D) + " and a prompt after it");
    };
    // The verify a round's rollback is timed after keeps these rows, which the mark holds; a draft's verify takes up to `--draft-max` drafts after the last pick.
    const size_t rows = std::min<size_t>(4, drafts.mark_rows());
    const bool drafter_rows = drafts.embedded || !drafts.file.empty();
    // What a sequence holds at most: a batched one its prompt and its tokens, the one sequence the depth, the prompt and the reply, or the drafter's verifies after the prompt.
    auto reach = [&]() -> size_t {
        const size_t at = (size_t)D + (size_t)P;
        if (seqs > 1) return (size_t)P + (size_t)G;
        return std::max(at + (size_t)G, drafter_rows ? at + std::max(rows, drafts.draft_max) + 1 : 0);
    };
    std::vector<backend::Backend*> devices;   // the devices --profile times
    std::unique_ptr<infer::LoadedModel> loaded;
    const auto history_budget = [&](const infer::LoadedModel& l) {
        if (from_text) take_text(l);
        return infer::LoadHistory{reach()};   // its passes are timed after a warm-up, which reads the rows
    };
    Open open;
    open.progress = bool(status);
    open.threads = exec.threads;
    open.show_plan = true;
    if (profile) open.profiled = &devices;
    if (seqs > 1) {
        // Opened as a server of `seqs` requests opens it.
        const size_t listed = backend::device_specs(exec.device).size();
        infer::LoadShape shape = server::load_shape((size_t)seqs, 0, listed, drafts.mark_rows(), exec.cpu_moe, exec.expert_cache);
        shape.drafter = drafts.embedded;
        shape.drafter_file = drafts.file;
        shape.argmax_passes = true;
        shape.history = history_budget;
        loaded = open_model(path, exec, open, shape);
    } else {
        // Opened as generate opens it, its history the depth, the prompt and the reply.
        infer::LoadShape shape = drafts.shape();
        shape.history = history_budget;
        loaded = open_model(path, exec, open, shape);
    }
    if (from_text && ids.empty()) take_text(*loaded);
    attach_drafts(drafts, *loaded, exec, false, seqs > 1);
    infer::Model& model = *loaded->model;
    bpe::Tokenizer& tok = *loaded->tok;
    const size_t vocab = model.n_vocab();
    const std::vector<uint32_t> history = from_text ? std::vector<uint32_t>(ids.begin(), ids.begin() + D) : bench_ids(4242u, (size_t)D, vocab);
    const std::vector<uint32_t> prompt = from_text ? std::vector<uint32_t>(ids.begin() + D, ids.begin() + D + P) : bench_ids(12345u, (size_t)P, vocab);
    const std::vector<uint32_t> gen = bench_ids(777u, (size_t)G, vocab);
    const int decode_threads = model.threads_available();
    ExecOptions quiet = exec;
    quiet.verbose = false;
    // A cleared history, then the depth's tokens if any, before a timed test starts.
    auto fresh = [&] {
        model.reset();
        if (D > 0) model.prefill(history);
    };
    using clock = std::chrono::steady_clock;
    auto ms_since = [](clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    };
    // `start` runs once the history is set up, where a profile's interval begins.
    auto pp_from = [&](const std::function<void()>& start) {
        fresh();
        if (start) start();
        const auto t0 = clock::now();
        prefill_turn(model, quiet, prompt, decode_threads, false);
        return (double)P / (ms_since(t0) / 1e3);
    };
    auto pp = [&] { return pp_from({}); };
    // generate's reply after the depth and the prompt, greedy to `G` tokens; `shown` prints generate's --verbose lines for it, the counters taken from before it.
    const bool replies = phases.tg && (size_t)D + (size_t)P + (size_t)G <= (size_t)model.context_length();
    std::vector<uint32_t> before_reply = history;
    before_reply.insert(before_reply.end(), prompt.begin(), prompt.end());
    infer::Sampling gp;
    gp.temp = 0.0f;
    gp.ignore_eos = true;
    gp.max_tokens = G;
    auto reply = [&](bool shown) {
        const infer::Model::LookupReads reads = model.lookup_reads();
        const infer::Model::Ahead ahead = model.ahead_passes();
        if (seqs > 1) {
            model.reset();
            // The benchmark reports the batch. Keep individual request records for verbose and redirected logs.
            const auto quiet_batch = +[](const server::Scheduler::Completion&) noexcept {};
            server::Scheduler sched(model, tok, (size_t)seqs, (size_t)seqs, 0, false, 0, drafts.proposer.get(), drafts.draft_max,
                                    true, {}, 0, {}, status && !exec.verbose ? quiet_batch : nullptr);
            struct Stop {
                server::Scheduler& s;
                std::thread t;
                explicit Stop(server::Scheduler& s_) : s(s_), t([&] { s.run(); }) {}
                ~Stop() { s.stop(); if (t.joinable()) t.join(); }
            } run_sched(sched);
            server::SampleParams sp;
            sp.temp = 0.0f;
            sp.ignore_eos = true;
            sp.max_tokens = G;
            const auto t0 = server::Request::Clock::now();
            std::vector<std::shared_ptr<server::Request>> reqs;
            reqs.reserve((size_t)seqs);
            for (int i = 0; i < seqs; ++i) reqs.push_back(sched.submit(before_reply, sp, std::numeric_limits<size_t>::max(), 0, t0));
            std::vector<std::vector<uint32_t>> outs((size_t)seqs);
            for (int i = 0; i < seqs; ++i) {
                server::Request::Token t;
                for (;;) {
                    const auto r = reqs[(size_t)i]->next(t, server::Request::Clock::now() + std::chrono::seconds(60));
                    if (r == server::Request::Next::id) outs[(size_t)i].push_back(t.id);
                    else if (r == server::Request::Next::end) break;
                }
                if (!reqs[(size_t)i]->error().empty()) throw std::runtime_error("bench: " + reqs[(size_t)i]->error());
            }
            double first_min = std::numeric_limits<double>::max(), end_max = 0.0;
            size_t total_toks = 0;
            for (int i = 0; i < seqs; ++i) {
                const auto tm = reqs[(size_t)i]->timings();
                const double f = tm.first_token_ms();
                first_min = std::min(first_min, f);
                end_max = std::max(end_max, f + tm.predicted_ms);
                total_toks += outs[(size_t)i].size();
            }
            const double span_ms = G > 1 ? std::max(1e-3, end_max - first_min) : std::max(1e-3, end_max);
            const size_t timed_toks = G > 1 ? (total_toks > (size_t)seqs ? total_toks - (size_t)seqs : total_toks) : total_toks;
            if (shown) {
                const auto st = sched.stats();
                const infer::Model::LookupReads after_reads = model.lookup_reads();
                const size_t kept_r = after_reads.kept - reads.kept, rest_r = after_reads.restarted - reads.restarted, late_r = after_reads.late - reads.late;
                if (kept_r + rest_r + late_r) printf("lookup reads: kept %zu, restarted %zu, late %zu\n", kept_r, rest_r, late_r);
                const infer::Model::Ahead after_ahead = model.ahead_passes();
                printf("ahead: %zu passes recorded ahead, %zu abandoned\n", after_ahead.recorded - ahead.recorded, after_ahead.abandoned - ahead.abandoned);
                printf("ids:");
                for (size_t i = 0; i < outs[0].size(); ++i) printf("%s%u", i ? "," : " ", outs[0][i]);
                printf("\n");
                if (drafts.proposer) {
                    printf("drafts kept:");
                    for (size_t i = 0; i < st.drafted.size(); ++i) printf(" %zu/%zu", i < st.kept.size() ? st.kept[i] : 0, st.drafted[i]);
                    printf("\n");
                    if (!st.own_drafted.empty()) {
                        printf("own drafts kept:");
                        for (size_t i = 0; i < st.own_drafted.size(); ++i) printf(" %zu/%zu", i < st.own_kept.size() ? st.own_kept[i] : 0, st.own_drafted[i]);
                        printf("\n");
                    }
                }
            }
            return (double)timed_toks / (span_ms / 1e3);
        }
        fresh();
        const std::vector<float> logits = prefill_turn(model, shown ? exec : quiet, prompt, decode_threads, false);
        infer::RNG rng;
        const auto t0 = clock::now();
        const auto drafting = drafts.drafting(before_reply);
        const std::vector<uint32_t> out = infer::generate(model, tok, gp, rng, logits, {}, drafting.get());
        const double rate = (double)out.size() / (ms_since(t0) / 1e3);
        if (shown) show_reply(model, out, drafting.get(), reads, ahead);
        return rate;
    };
    // Fixed tokens fed one a step, or with `seqs` a pass one token of each sequence; `start` runs once the decode is set up and before its first pass, so a profile of it leaves out the sequences' prompts.
    // Batched decode clears the one sequence too, so the last prompt's blocks are back in the pool before its sequences take theirs.
    auto tg_forced = [&](const std::function<void()>& start) {
        fresh();
        if (seqs <= 1) {
            if (start) start();
            const auto t0 = clock::now();
            for (uint32_t t : gen) model.step((int)t);
            return (double)G / (ms_since(t0) / 1e3);
        }
        return batched_tg(model, prompt, gen, seqs, start);
    };
    std::vector<cli::Console::Row> results;
    auto report = [&](const std::string& what, const char* label, int n, const std::vector<double>& v, int depth) {
        double mean = 0, var = 0;
        for (double x : v) mean += x;
        mean /= (double)v.size();
        for (double x : v) var += (x - mean) * (x - mean);
        const double sd = v.size() > 1 ? std::sqrt(var / (double)(v.size() - 1)) : 0.0;
        if (out) {
            results.push_back({label, std::to_string(n), std::to_string(depth), std::to_string(v.size()), cli::decimal(mean, 2), cli::decimal(sd, 2)});
        } else {
            const std::string at = depth > 0 ? " @ d" + std::to_string(depth) : "";
            printf("bench: %s%d%s  %8.2f +- %.2f tok/s  (%zu runs)\n", what.c_str(), n, at.c_str(), mean, sd, v.size());
        }
    };
    auto quantile = [](std::vector<double> v, double q) {
        std::sort(v.begin(), v.end());
        const double pos = q * (double)(v.size() - 1);
        const size_t i = (size_t)pos;
        return i + 1 < v.size() ? v[i] + (pos - (double)i) * (v[i + 1] - v[i]) : v[i];
    };
    // With --verbose, each timed repetition's graph runs launched and built over every device (Backend::take_runs), so a build inside a timed repetition shows.
    std::string pp_runs, tg_runs, forced_runs, untimed;
    auto runs = [&](std::string& line) {
        size_t launched = 0, built = 0;
        for (const auto& b : loaded->backends) {
            const auto r = b->take_runs();
            launched += r.first;
            built += r.second;
        }
        line += (line.empty() ? "" : ", ") + std::to_string(launched) + "/" + std::to_string(built);
    };
    if (!out && !phases.given.empty()) printf("bench: phases %s\n", phases.given.c_str());
    if (phases.pp) pp();
    if (replies) reply(false);
    runs(untimed);
    std::vector<double> ppv, tgv, forced;
    // Each timed prompt's slices (Model::prefill_slices), which a pipelined split chooses by its own measured period, beside that prompt's rate.
    std::string slices;
    for (int r = 0; phases.pp && r < R; r++) {
        ppv.push_back(pp());
        runs(pp_runs);
        char rate[32];
        std::snprintf(rate, sizeof rate, " (%.2f tok/s)", ppv.back());
        slices += (r ? ", " : "") + std::to_string(model.prefill_slices()) + rate;
    }
    for (int r = 0; replies && r < R; r++) {
        if (out && exec.verbose && r + 1 == R) out.section("Reply diagnostics");
        tgv.push_back(reply(exec.verbose && r + 1 == R));
        runs(tg_runs);
    }
    const std::string pp_what = from_text ? "pp" : "pp-synthetic";
    if (phases.pp) report(pp_what, from_text ? "Prompt" : "Prompt (fixed IDs)", P, ppv, D);
    if (!out && phases.pp) {
        printf("bench: %s%d slices %s\n", pp_what.c_str(), P, slices.c_str());
        if (exec.verbose) printf("bench: %s%d runs launched/built %s\n", pp_what.c_str(), P, pp_runs.c_str());
    }
    const std::string tg_what = seqs > 1 ? "x" + std::to_string(seqs) + " tg" : "tg";
    if (replies) {
        report(tg_what, seqs > 1 ? "Batched generation" : "Generation", G, tgv, D + P);
        if (!out && exec.verbose) printf("bench: %s%d runs launched/built %s\n", tg_what.c_str(), G, tg_runs.c_str());
    } else if (!out && phases.tg)
        printf("bench: %s skipped: the depth, the prompt and %d generated tokens reach %d tokens, past the context of %d\n", tg_what.c_str(), G, D + P + G, model.context_length());
    if (!out || exec.verbose) show_lookup_storage(model, "bench: ");
    // The record names the paths of pp and tg; where --phases leaves no reply to run it waits for the last phase, so it names a decode's too.
    const bool records = !status || exec.verbose, record_last = !phases.given.empty() && !replies;
    if (records && !record_last) matrix_record(*loaded);
    if (!out && ((phases.pp && !from_text) || phases.tg_forced || phases.draft_phase)) printf("bench: pp-synthetic, tg-forced and draft-phase run fixed ids, not a text: kernel views, not a model speed\n");
    if (phases.tg_forced) tg_forced({});
    runs(untimed);
    for (int r = 0; phases.tg_forced && r < R; r++) {
        forced.push_back(tg_forced({}));
        runs(forced_runs);
    }
    const std::string forced_what = seqs > 1 ? "x" + std::to_string(seqs) + " tg-forced-batched" : "tg-forced";
    if (phases.tg_forced) report(forced_what, seqs > 1 ? "Batched decode (fixed IDs)" : "Decode (fixed IDs)", G, forced, seqs > 1 ? (out ? P : 0) : D);
    if (out) {
        out.section("Throughput");
        out.table({"Phase", "Tokens", "History", "Runs", "Mean (tok/s)", "Std dev"}, results);
        out.field("Fixed IDs", "Measure kernel throughput with a fixed token sequence");
        if (seqs > 1) out.field("Batched decode", "Tokens per sequence, rate across all sequences");
        if (phases.tg && !replies) out.field("Generation", "Skipped: " + std::to_string(D + P + G) + " tokens exceed the context of " + std::to_string(model.context_length()));
        if (phases.pp) {
            out.section("Prompt repetitions");
            out.field("Slices, tok/s", slices);
        }
        if (exec.verbose) {
            out.section("Graph runs launched/built");
            if (phases.pp) out.field("Prompt", pp_runs);
            if (replies) out.field("Generation", tg_runs);
            if (phases.tg_forced) out.field("Fixed decode", forced_runs);
        }
    } else if (exec.verbose && phases.tg_forced) printf("bench: %s%d runs launched/built %s\n", forced_what.c_str(), G, forced_runs.c_str());
    // The rollback and the draft phases time a drafter's rows in the model's own passes, which lookup and a draft model do not run.
    const bool embedded = drafts.embedded && seqs <= 1;
    if (out && (embedded || (drafts.proposer && seqs <= 1))) out.section("Draft timings");
    if ((phases.rollback || phases.draft_phase) && drafts.proposer && !embedded && seqs <= 1)
        printf("bench: rollback and draft-phase skipped: they time an embedded drafter's or MTP blocks' rows in the model's passes, not lookup or a draft model\n");
    // With the drafter, a round's rollback (docs/SPECULATIVE.md, section 7): after a mark and a verify of `rows` tokens, each retract keeping some rows and the decode step after it are timed up to the step's logits.
    // Each repeat takes every rejection position in turn after the same history, and the cost of keeping fewer rows is its difference from keeping all in the same repeat, reported as the median and middle half after one uncounted round.
    const size_t rollback_reach = (size_t)D + (size_t)P + rows + 1;
    if (phases.rollback && embedded && G > (int)rows && rollback_reach > (size_t)model.context_length())
        printf("bench: rollback skipped: the depth, the prompt, the verify's %zu rows and the step after them reach %zu tokens, past the context of %d\n", rows, rollback_reach,
               model.context_length());
    else if (phases.rollback && !phases.given.empty() && embedded && G <= (int)rows)
        printf("bench: rollback skipped: the verify's %zu rows and the step after them take %zu generated tokens, and --decode-tokens gives %d\n", rows, rows + 1, G);
    else if (phases.rollback && embedded && G > (int)rows) {
        const size_t L = (size_t)D + (size_t)P;
        const int next = (int)gen[rows];
        std::vector<std::vector<double>> after(rows + 1), recorded(rows + 1);
        std::vector<double> marking;
        for (int r = 0; r <= R; r++)
            for (size_t kept = 1; kept <= rows; ++kept) {
                fresh();
                model.prefill(prompt);
                auto t0 = clock::now();
                if (!model.mark()) throw std::runtime_error("bench: no mark for the rollback");
                const double mark_ms = ms_since(t0);
                model.step(gen.data(), rows);
                t0 = clock::now();
                model.retract(L + kept);
                const double record_ms = ms_since(t0);
                model.step(next);
                if (!r) continue;
                after[kept].push_back(ms_since(t0));
                recorded[kept].push_back(record_ms);
                marking.push_back(mark_ms);
            }
        const double all = quantile(after[rows], 0.5);
        const std::string at = D > 0 ? " @ d" + std::to_string(D) : "";
        printf("bench: rollback%s, a step after keeping all %zu rows %.3f ms, the mark %.3f ms  (%d runs)\n", at.c_str(), rows, all, quantile(marking, 0.5), R);
        for (size_t kept = 1; kept < rows; ++kept) {
            std::vector<double> extra(after[kept].size());
            for (size_t i = 0; i < extra.size(); ++i) extra[i] = after[kept][i] - after[rows][i];
            const double ms = quantile(extra, 0.5);
            printf("bench: rollback keeping %zu of %zu rows%s  %+8.3f ms, %+.2f%% of the step, middle half %+.3f to %+.3f ms, the retract's own call %.3f ms\n", kept, rows,
                   at.c_str(), ms, 100.0 * ms / all, quantile(extra, 0.25), quantile(extra, 0.75), quantile(recorded[kept], 0.5));
        }
    }
    // Device time per kernel since the last reading, each device's on its own under `what`, the output head's products on lines of their own.
    // A reading waits for its device's queue and follows completed work, the timed call having returned, so it never waits on another device's unfinished work.
    const std::vector<std::string> names = backend::device_specs(exec.device);
    auto clear_times = [&] {
        for (backend::Backend* b : devices) b->kernel_times();
    };
    // `tokens` is what the section ran, for the share of it a capped reading timed: the first ops, so the first tokens.
    auto print_times = [&](const std::string& what, size_t tokens) {
        for (size_t i = 0; i < devices.size(); ++i) {
            const backend::Backend::KernelTimes read = devices[i]->kernel_times();
            auto times = read.kernels;
            std::sort(times.begin(), times.end(), [](const auto& x, const auto& y) { return x.second > y.second; });
            double total = 0.0;
            for (const auto& t : times) total += t.second;
            std::cout << "profile " << what << (devices.size() > 1 ? ", device " + names[i] : std::string()) << ": " << total << " ms of device time over "
                      << read.dispatches << " dispatches sampled" << (read.unresolved ? ", " + std::to_string(read.unresolved) + " ops unresolved" : std::string()) << "\n";
            if (read.untimed)
                std::cout << "profile " << what << (devices.size() > 1 ? ", device " + names[i] : std::string()) << ": the first " << read.ops << " of " << read.ops + read.untimed
                          << " ops timed, " << read.untimed << " past the cap untimed, about " << (double)tokens * read.ops / (double)(read.ops + read.untimed) << " of " << tokens
                          << " tokens\n";
            if (read.coarse)
                std::cout << "profile " << what << (devices.size() > 1 ? ", device " + names[i] : std::string())
                          << ": HIP on Windows does not measure fills, nor kernels of a few microseconds, which read low with the rest as idle\n";
            for (const auto& t : times)
                std::cout << "profile:   " << t.first << " " << t.second << " ms (" << (total > 0.0 ? 100.0 * t.second / total : 0.0) << "%)\n";
            // The device's idle time between its timed ops, and of it the gaps of a millisecond or more, where it waited for work.
            double idle = 0, long_idle = 0;
            size_t longs = 0;
            for (double g : read.gaps) {
                idle += g;
                if (g >= 1.0) long_idle += g, ++longs;
            }
            std::cout << "profile " << what << (devices.size() > 1 ? ", device " + names[i] : std::string()) << ": idle " << idle << " ms between timed ops, " << long_idle
                      << " ms of it in " << longs << " gaps of 1 ms or more\n";
        }
    };
    // With the drafter, a draft's two phases at each draft count up to `--draft-max` (docs/SPECULATIVE.md, section 7), as completed work: the chain of that many drafts, then the verify of the last pick and that many tokens to its logits.
    // Each repeat takes every count in turn after the same history, a count of 0 being the plain step, and the medians are over the repeats after one uncounted round; a profile reads each phase's kernels in one more round.
    const size_t draft_reach = (size_t)D + (size_t)P + drafts.draft_max + 1;
    if (phases.draft_phase && embedded && draft_reach > (size_t)model.context_length())
        printf("bench: draft-phase skipped: the depth, the prompt and a verify of %zu rows reach %zu tokens, past the context of %d\n", drafts.draft_max + 1, draft_reach,
               model.context_length());
    else if (phases.draft_phase && !phases.given.empty() && embedded && (size_t)G <= drafts.draft_max)
        printf("bench: draft-phase skipped: a verify of %zu rows takes as many generated tokens, and --decode-tokens gives %d\n", drafts.draft_max + 1, G);
    else if (phases.draft_phase && embedded && (size_t)G > drafts.draft_max) {
        const size_t L = (size_t)D + (size_t)P, K = std::min(drafts.draft_max, model.mark_rows() - 1);
        std::vector<std::vector<double>> chain(K + 1), verify(K + 1);
        // The chain is asked of the proposer over the history, as generate asks it, and the verify feeds fixed ids, since a row costs the same whatever token it holds.
        infer::spec::Embedded proposer(model);
        std::vector<uint32_t> drafted, before = history;
        before.insert(before.end(), prompt.begin(), prompt.end());
        before.push_back(gen[0]);
        for (int r = 0; r <= R + (profile ? 1 : 0); r++)
            for (size_t k = 0; k <= K; ++k) {
                const bool profiled = r > R;
                fresh();
                model.prefill(prompt);
                if (profiled) clear_times();
                auto t0 = clock::now();
                if (k) proposer.draft(nullptr, before, k, drafted);
                const double chain_ms = ms_since(t0);
                if (profiled && k) print_times("draft chain " + std::to_string(k), k);
                if (k && !model.mark()) throw std::runtime_error("bench: no mark for the verify");
                if (profiled) clear_times();
                t0 = clock::now();
                model.step(gen.data(), k + 1);
                const double verify_ms = ms_since(t0);
                if (profiled) print_times("verify " + std::to_string(k), k + 1);
                if (k) model.retract(L + 1);
                if (!r || profiled) continue;
                chain[k].push_back(chain_ms);
                verify[k].push_back(verify_ms);
            }
        const double step = quantile(verify[0], 0.5);
        const std::string at = D > 0 ? " @ d" + std::to_string(D) : "";
        printf("bench: draft-phase 0%s  a step %.3f ms  (%d runs), the verifies fed the ids", at.c_str(), step, R);
        for (size_t i = 0; i <= K; ++i) printf(" %u", gen[i]);
        printf("\n");
        for (size_t k = 1; k <= K; ++k) {
            const double v = quantile(verify[k], 0.5);
            printf("bench: draft-phase %zu%s  chain %.3f ms, verify %.3f ms, %+.3f ms over a step\n", k, at.c_str(), quantile(chain[k], 0.5), v, v - step);
        }
    }
    if (records && record_last) matrix_record(*loaded);
    if (profile) {
        if (out) out.section("Prompt and decode device profile");
        // Each stage's recordings over a run: how often one started, and the host's time in each, its wait for the residual's sender and its write into the stage's device apart (Model::StageTime).
        auto print_stages = [&](const std::string& what) {
            const auto times = model.stage_times();
            size_t S = 0;
            for (const auto& t : times) S = std::max(S, t.stage + 1);
            // The k-th recording of each stage is the k-th pass's, whose first stage's start the others' times are taken from.
            std::vector<double> begun;
            for (const auto& t : times)
                if (t.stage == 0) begun.push_back(t.start);
            for (size_t s = 0; s < S; ++s) {
                size_t n = 0, rows = 0, direct = 0;
                double first = 0, last = 0, recording = 0, waited = 0, wrote = 0, ready = 0;
                for (const auto& t : times) {
                    if (t.stage != s) continue;
                    if (!n) first = t.start;
                    last = t.start;
                    ready += t.start + t.receive_ms - (n < begun.size() ? begun[n] : t.start);
                    ++n, rows += t.rows, direct += t.direct, recording += t.end - t.start, waited += t.receive_ms, wrote += t.write_ms;
                }
                if (!n) continue;
                const double k = (double)n;
                printf("profile %s, stage %zu: %zu recordings of %.0f rows, %zu received device to device, one every %.3f ms, each %.3f ms: %.3f waiting for the sender, %.3f writing, %.3f recording and submitting; "
                       "the residual there %.3f ms after the pass's first stage began\n",
                       what.c_str(), s, n, (double)rows / k, direct, n > 1 ? (last - first) / (k - 1) : 0.0, recording / k, waited / k, wrote / k, (recording - waited - wrote) / k, ready / k);
            }
        };
        // One more prompt and one more decode run, each read on its own, so a pass is attributed to its kernels rather than inferred from kernels timed alone.
        // A run calls its argument where its interval starts: a batched decode's after its sequences' prompts.
        if (phases.pp) {
            pp_from([&] { clear_times(); model.trace_stages(true); });
            print_times("pp", (size_t)P);
            print_stages("pp");
        }
        if (phases.tg_forced) {
            backend::Backend::HostTimes held;
            tg_forced([&] { clear_times(); model.trace_stages(true); model.stage_times(); held = model.host_times(); });
            const backend::Backend::HostTimes now = model.host_times();
            print_times(seqs > 1 ? "batched tg" : "tg", (size_t)G * (size_t)std::max(seqs, 1));
            printf("profile %s: host held per pass %.3f ms on tickets, %.3f for a command slot, %.3f for staging, %.3f writing, %.3f issuing held work\n", seqs > 1 ? "batched tg" : "tg",
                   (now.ticket_ms - held.ticket_ms) / G, (now.slot_ms - held.slot_ms) / G, (now.staging_ms - held.staging_ms) / G, (now.write_ms - held.write_ms) / G,
                   (now.launch_ms - held.launch_ms) / G);
            print_stages(seqs > 1 ? "batched tg" : "tg");
        }
        model.trace_stages(false);
        // And what the driver made of each kernel that ran: registers, shared memory and waves per SIMD, where it reports them.
        for (size_t i = 0; i < devices.size(); ++i) {
            std::istringstream stats(devices[i]->kernel_statistics());
            for (std::string line; std::getline(stats, line);)
                std::cout << "profile: kernel " << (devices.size() > 1 ? names[i] + " " : std::string()) << line << "\n";
        }
    }
    return 0;
}

} // namespace cli
