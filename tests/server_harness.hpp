#pragma once
// What the scheduler's native tests share: the synthetic Q8_0 model and a hybrid one served over CPU backends or a device, requests and their replies, a run of waves through one scheduler, and replies compared bit for bit.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "backends/devices.hpp"
#include "inference/directory.hpp"
#include "inference/spec.hpp"
#include "model/runtime.hpp"
#include "model/place.hpp"
#include "model/arch/registry.hpp"
#include "quant/quant.hpp"
#include "server/scheduler.hpp"
#include "waits.hpp"

inline std::atomic<size_t> checks{0};   // the backends of a test check on the stages' threads too

inline void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

struct Shape {
    int layers, embd, ff, heads, kv_heads, head_dim, vocab;
};
// Small enough that a thousand-token reply takes a fraction of a second on the CPU.
inline const Shape kCpu{2, 64, 128, 4, 2, 16, 64};
// Heads of 128, which take the device's wide attention for a prompt and its per-row attention for a generated token.
inline const Shape kDevice{2, 256, 512, 2, 1, 128, 256};
// The CPU shape with a layer for each of up to four stages, for the cases that split it over several CPUs.
inline const Shape kSplit{4, 64, 128, 4, 2, 16, 64};

// A model with a token list of `vocab` tokens and no end token, so an uncapped reply runs to what the request may hold.
inline gguf::GGUFModel with_tokens(gguf::GGUFModel m, int vocab) {
    gguf::MetaValue tokens;
    tokens.vtype = gguf::V_ARRAY;
    tokens.u = gguf::V_STRING;
    for (int i = 0; i < vocab; ++i) {
        gguf::MetaValue t;
        t.vtype = gguf::V_STRING;
        t.s = "t" + std::to_string(i);
        tokens.arr.push_back(t);
    }
    m.kv.push_back({"tokenizer.ggml.tokens", tokens});
    return m;
}

// The synthetic model, served.
inline gguf::GGUFModel served(const Shape& s) {
    return with_tokens(infer::synthetic_model({s.layers, s.embd, s.ff, s.heads, s.kv_heads, s.head_dim, s.vocab, 20260925u}), s.vocab);
}

// `m` with token `id`'s Q8_0 embedding damaged, NaN in every block's scale, so the logits after that token hold NaNs and those of a history without it are m's.
inline gguf::GGUFModel damaged_token(gguf::GGUFModel m, uint32_t id) {
    size_t t = 0;
    while (t < m.tensors.size() && m.tensors[t].name != "token_embd.weight") ++t;
    require(t < m.tensors.size() && m.tensors[t].type == quant::GGML_TYPE_Q8_0 && id < m.tensors[t].ne[1], "damaged_token: the model has no Q8_0 embedding of that token");
    const size_t blocks = (size_t)m.tensors[t].ne[0] / quant::Q8_0_BLOCK;
    const uint16_t nan = 0x7E00;
    for (size_t b = 0; b < blocks; ++b) std::memcpy(m.blob.data() + m.offsets[t] + (id * blocks + b) * quant::Q8_0_TYPESIZE, &nan, sizeof nan);
    return m;
}

// The synthetic model as a routed file: every layer's feed-forward block is 4 experts of half its width, 2 a token, in F32 with seeded weights, beside the dense tensors a routed layer does not read.
inline gguf::GGUFModel served_routed(const Shape& s) {
    gguf::GGUFModel m = served(s);
    const std::string dense = "qwen3.", routed = "qwen3moe";
    for (auto& kv : m.kv) {
        if (kv.first.rfind(dense, 0) == 0) kv.first.replace(0, dense.size() - 1, routed);
        if (kv.first == "general.architecture") kv.second.s = routed;
    }
    const uint64_t experts = 4, rows = (uint64_t)s.ff / 2, embd = (uint64_t)s.embd;
    for (const auto& kv : std::vector<std::pair<std::string, uint64_t>>{{"expert_count", experts}, {"expert_used_count", 2}, {"expert_feed_forward_length", rows}}) {
        gguf::MetaValue v;
        v.vtype = gguf::V_UINT32;
        v.u = kv.second;
        m.kv.push_back({routed + "." + kv.first, v});
    }
    std::mt19937 rng(20261008u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    const auto add = [&](const std::string& name, std::vector<uint64_t> shape) {
        size_t count = 1;
        for (uint64_t d : shape) count *= (size_t)d;
        const size_t offset = m.blob.size();
        m.blob.resize(offset + count * sizeof(float));
        for (size_t i = 0; i < count; ++i) {
            const float v = dist(rng);
            std::memcpy(m.blob.data() + offset + i * sizeof(float), &v, sizeof v);
        }
        m.tensors.push_back({name, std::move(shape), quant::GGML_TYPE_F32, 0});
        m.offsets.push_back(offset);
    };
    for (int l = 0; l < s.layers; ++l) {
        const std::string pre = "blk." + std::to_string(l) + ".";
        add(pre + "ffn_gate_inp.weight", {embd, experts});
        add(pre + "ffn_gate_exps.weight", {embd, rows, experts});
        add(pre + "ffn_up_exps.weight", {embd, rows, experts});
        add(pre + "ffn_down_exps.weight", {rows, embd, experts});
    }
    return m;
}

// A qwen35 model whose layers alternate linear and full attention, so each request holds a recurrent state slot beside its KV blocks (docs/QWEN35.md); with an `interval` of 1 every layer is full attention and none keeps a state.
struct HybridShape {
    int layers, embd, ff, heads, kv_heads, head_dim, rope_dim, k_heads, v_heads, state_k, state_v, vocab;
    int interval = 2;
};
// The CPU shape's widths, with four layers for up to four stages, two of them linear attention.
inline const HybridShape kHybrid{4, 64, 128, 4, 2, 16, 8, 2, 4, 16, 16, 64};
// The same with V heads of 32, so a tensor group of two splits it whole: each member's V heads of a tile are one Q8_0 block of the linear attention's output projection.
inline const HybridShape kHybridEven{4, 64, 128, 4, 2, 16, 8, 2, 4, 16, 32, 64};

// A hybrid model with random weights, Q8_0 matrices as the synthetic model has, so its prompt and decode rows take different CPU paths, and F32 norms and linear-attention tables; a context of 4096, which the cases' pools bound first.
// With `mtp`, an MTP block after the layers whose weights follow theirs, so the model without its drafter gives the bits of the file without the block (docs/SPECULATIVE.md, section 7).
inline gguf::GGUFModel served_hybrid(const HybridShape& s, bool mtp = false) {
    gguf::GGUFModel m;
    gguf::MetaValue arch;
    arch.vtype = gguf::V_STRING;
    arch.s = "qwen35";
    m.kv.push_back({"general.architecture", arch});
    for (const auto& kv : std::vector<std::pair<std::string, int>>{
             {"block_count", s.layers + (mtp ? 1 : 0)}, {"embedding_length", s.embd}, {"feed_forward_length", s.ff}, {"attention.head_count", s.heads},
             {"attention.head_count_kv", s.kv_heads}, {"attention.key_length", s.head_dim}, {"attention.value_length", s.head_dim},
             {"rope.dimension_count", s.rope_dim}, {"context_length", 4096}, {"ssm.conv_kernel", 4}, {"ssm.state_size", s.state_k},
             {"ssm.group_count", s.k_heads}, {"ssm.time_step_rank", s.v_heads}, {"ssm.inner_size", s.v_heads * s.state_v},
             {"full_attention_interval", s.interval}}) {
        gguf::MetaValue v;
        v.vtype = gguf::V_UINT32;
        v.u = (uint64_t)kv.second;
        m.kv.push_back({"qwen35." + kv.first, v});
    }
    if (mtp) {
        gguf::MetaValue v;
        v.vtype = gguf::V_UINT32;
        v.u = 1;
        m.kv.push_back({"qwen35.nextn_predict_layers", v});
    }
    gguf::MetaValue sections;
    sections.vtype = gguf::V_ARRAY;
    sections.u = gguf::V_INT32;
    for (int n : {s.rope_dim / 4, s.rope_dim / 2 - s.rope_dim / 4, 0, 0}) {
        gguf::MetaValue e;
        e.vtype = gguf::V_INT32;
        e.i = n;
        sections.arr.push_back(e);
    }
    m.kv.push_back({"qwen35.rope.dimension_sections", sections});
    std::mt19937 rng(20260930u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    // A tensor of shape [nin, rest...] with values scale * u + offset, u uniform in [-1, 1]; `q8` quantizes it to Q8_0 by rows of nin.
    auto add = [&](const std::string& name, std::vector<uint64_t> ne, bool q8, float scale = 1.0f, float offset = 0.0f) {
        size_t rows = 1;
        for (size_t d = 1; d < ne.size(); ++d) rows *= (size_t)ne[d];
        const size_t nin = (size_t)ne[0];
        std::vector<float> values(nin * rows);
        for (float& v : values) v = offset + scale * dist(rng);
        std::vector<uint8_t> bytes;
        if (q8) {
            const size_t blocks = nin / quant::Q8_0_BLOCK;
            bytes.resize(rows * blocks * quant::Q8_0_TYPESIZE);
            for (size_t r = 0; r < rows; ++r) quant::quantize_row_q8_0(values.data() + r * nin, bytes.data() + r * blocks * quant::Q8_0_TYPESIZE, blocks);
        } else {
            bytes.resize(values.size() * sizeof(float));
            std::memcpy(bytes.data(), values.data(), bytes.size());
        }
        gguf::TensorInfo t;
        t.name = name;
        t.ne = std::move(ne);
        t.type = q8 ? quant::GGML_TYPE_Q8_0 : quant::GGML_TYPE_F32;
        m.tensors.push_back(std::move(t));
        m.add_tensor_data(bytes);
    };
    const uint64_t E = (uint64_t)s.embd, F = (uint64_t)s.ff, D = (uint64_t)s.head_dim, HV = (uint64_t)s.v_heads, DV = (uint64_t)s.state_v;
    const uint64_t C = 2 * (uint64_t)(s.k_heads * s.state_k) + HV * DV;
    add("token_embd.weight", {E, (uint64_t)s.vocab}, true);
    add("output.weight", {E, (uint64_t)s.vocab}, true);
    add("output_norm.weight", {E}, false, 0.1f, 1.0f);
    for (int l = 0; l < s.layers; ++l) {
        const std::string pre = "blk." + std::to_string(l) + ".";
        add(pre + "attn_norm.weight", {E}, false, 0.1f, 1.0f);
        add(pre + "post_attention_norm.weight", {E}, false, 0.1f, 1.0f);
        if ((l + 1) % s.interval == 0) {
            add(pre + "attn_q.weight", {E, 2 * (uint64_t)s.heads * D}, true);
            add(pre + "attn_k.weight", {E, (uint64_t)s.kv_heads * D}, true);
            add(pre + "attn_v.weight", {E, (uint64_t)s.kv_heads * D}, true);
            add(pre + "attn_q_norm.weight", {D}, false, 0.1f, 1.0f);
            add(pre + "attn_k_norm.weight", {D}, false, 0.1f, 1.0f);
            add(pre + "attn_output.weight", {(uint64_t)s.heads * D, E}, true);
        } else {
            add(pre + "attn_qkv.weight", {E, C}, true);
            add(pre + "attn_gate.weight", {E, HV * DV}, true);
            add(pre + "ssm_alpha.weight", {E, HV}, true);
            add(pre + "ssm_beta.weight", {E, HV}, true);
            add(pre + "ssm_conv1d.weight", {4, C}, false, 0.5f);
            add(pre + "ssm_a", {HV}, false, 0.4f, -0.5f);
            add(pre + "ssm_dt.bias", {HV}, false, 0.5f);
            add(pre + "ssm_norm.weight", {DV}, false, 0.1f, 1.0f);
            add(pre + "ssm_out.weight", {HV * DV, E}, true);
        }
        add(pre + "ffn_gate.weight", {E, F}, true);
        add(pre + "ffn_up.weight", {E, F}, true);
        add(pre + "ffn_down.weight", {F, E}, true);
    }
    if (mtp) {
        const std::string pre = "blk." + std::to_string(s.layers) + ".";
        add(pre + "nextn.eh_proj.weight", {2 * E, E}, true);
        add(pre + "nextn.enorm.weight", {E}, false, 0.1f, 1.0f);
        add(pre + "nextn.hnorm.weight", {E}, false, 0.1f, 1.0f);
        add(pre + "nextn.shared_head_norm.weight", {E}, false, 0.1f, 1.0f);
        add(pre + "attn_norm.weight", {E}, false, 0.1f, 1.0f);
        add(pre + "post_attention_norm.weight", {E}, false, 0.1f, 1.0f);
        add(pre + "attn_q.weight", {E, 2 * (uint64_t)s.heads * D}, true);
        add(pre + "attn_k.weight", {E, (uint64_t)s.kv_heads * D}, true);
        add(pre + "attn_v.weight", {E, (uint64_t)s.kv_heads * D}, true);
        add(pre + "attn_q_norm.weight", {D}, false, 0.1f, 1.0f);
        add(pre + "attn_k_norm.weight", {D}, false, 0.1f, 1.0f);
        add(pre + "attn_output.weight", {(uint64_t)s.heads * D, E}, true);
        add(pre + "ffn_gate.weight", {E, F}, true);
        add(pre + "ffn_up.weight", {E, F}, true);
        add(pre + "ffn_down.weight", {F, E}, true);
    }
    return with_tokens(std::move(m), s.vocab);
}

// A prompt of n ids starting with `first`, the rest a fixed walk through the vocabulary.
inline std::vector<uint32_t> prompt_of(uint32_t first, size_t n, uint32_t vocab) {
    std::vector<uint32_t> p(n);
    for (size_t i = 0; i < n; ++i) p[i] = i ? (uint32_t)((first * 13 + i * 7) % vocab) : first;
    return p;
}

using Reply = std::vector<server::Request::Token>;

// One request: its prompt, a cap or none (0) for an uncapped one, a stop string, a temperature above 0 with a seed for a sampled one, and its prompt's images.
struct Req {
    std::vector<uint32_t> prompt;
    int cap = 0;
    std::string stop = {};
    float temp = 0.0f;
    uint64_t seed = 0;
    std::vector<infer::MediaRun> images = {};
    bool ignore_eos = false;
};

// A request's images as the scheduler takes them, each image's rows given again from the request's own copy.
inline server::Scheduler::Images images_of(const Req& r) {
    server::Scheduler::Images images;
    images.runs = r.images;
    if (!r.images.empty()) {
        auto runs = std::make_shared<std::vector<infer::MediaRun>>(r.images);
        images.encode = [runs](size_t i) { return server::ImageSteps{[] {}, [rows = (*runs)[i].encoded] { return rows; }, 1}; };
    }
    return images;
}

inline server::SampleParams params_of(const Req& r) {
    server::SampleParams p;
    p.temp = r.temp;
    p.seed = r.seed;
    p.logprobs = true;
    p.top_logprobs = 5;
    p.until_limit = r.cap == 0;
    p.ignore_eos = r.ignore_eos;
    if (r.cap) p.max_tokens = r.cap;
    if (!r.stop.empty()) p.stop = {r.stop};
    return p;
}

// Waits for a request's next token, false where its channel has ended; the request may stand behind a history's write.
inline bool next_token(server::Request& r, server::Request::Token& t) {
    for (const WaitEnd end(std::chrono::seconds(120));;) {
        const auto got = r.next(t, end.at());
        if (got != server::Request::Next::timeout) return got == server::Request::Next::id;
        require(!end.passed(), "a channel gave nothing for 120 seconds and five minutes of the last flush");
    }
}
// params_of without log-probabilities and past any end token, whose greedy ids a device draws itself, as a fed pass needs (Scheduler::device_pick).
inline server::SampleParams plain_params_of(const Req& r) {
    server::SampleParams p = params_of(r);
    p.logprobs = false;
    p.top_logprobs = 0;
    p.ignore_eos = true;
    return p;
}

// Every token a request's channel gives until it ends; a request that ended with an error is refused, unless the case plants the error (`may_fail`) and reads the end itself.
inline Reply collect(server::Request& r, bool may_fail = false) {
    Reply out;
    server::Request::Token t;
    while (next_token(r, t)) out.push_back(t);
    require(may_fail || r.finish() != "error", "a request failed after " + std::to_string(out.size()) + " tokens: " + r.error());
    return out;
}

// A device with the header word of an expert ring, which stands as a device's does until the ring is emptied.
template <class Base>
struct Faulted : Base {
    std::atomic<uint32_t> stands{0};
    template <class... A> explicit Faulted(A&&... a) : Base(std::forward<A>(a)...) { watch(); }
    void watch() { this->ring_faults.watch(reinterpret_cast<const uint32_t*>(&stands), 1); }
    std::string clear_faults() override {
        if (!stands) return {};
        this->ring_faults.meet();
        stands = 0;
        watch();
        return "a planted fault";
    }
};

// Whether the record's thread, which runs beside the scheduler's, has measured the first `passes` passes on every stage.
// A case whose choices go by prices waits for it, so none depends on how soon that thread runs on a busy machine.
inline bool prices_measured(const server::Scheduler& sched, size_t passes) {
    const std::vector<server::StageRecord> stages = sched.stats().service.stages;
    return std::all_of(stages.begin(), stages.end(), [&](const server::StageRecord& s) { return s.passes >= passes; });
}
// Whether those prices give every stage the cost line of prompts' passes that server::enter chooses by.
inline bool prompts_priced(const server::Scheduler& sched) {
    const std::vector<server::StageRecord> stages = sched.stats().service.stages;
    return std::all_of(stages.begin(), stages.end(), [](const server::StageRecord& s) { return s.prices.prompts_line().has_value(); });
}

// A thread joined on every way out of its scope, so a check that throws beside it reports and does not end the program.
struct Joined {
    std::thread thread;
    explicit Joined(std::function<void()> f) : thread(std::move(f)) {}
    Joined(const Joined&) = delete;
    Joined& operator=(const Joined&) = delete;
    ~Joined() { join(); }
    void join() {
        if (thread.joinable()) thread.join();
    }
};

// The scheduler's thread, stopped and joined the same way.
struct Running {
    server::Scheduler& sched;
    Joined thread;
    explicit Running(server::Scheduler& s) : Running(s, [&s] { s.run(); }) {}
    // `body` runs the scheduler, with what the check does around it on that thread.
    Running(server::Scheduler& s, std::function<void()> body) : sched(s), thread(std::move(body)) {}
    ~Running() {
        if (thread.thread.joinable()) sched.stop();
    }
    void join() { thread.join(); }
};

// A reply's token ids.
inline std::vector<uint32_t> ids_of(const Reply& r) {
    std::vector<uint32_t> ids;
    for (const auto& t : r) ids.push_back(t.id);
    return ids;
}

// A request's reply, which must run to its length or its stop string.
inline Reply drain(server::Request& r) {
    Reply out = collect(r);
    require(r.finish() == "length" || r.finish() == "stop", "a request ended with " + r.finish() + " " + r.error());
    return out;
}

// A stop string that ends a request whose reply is `ids` with its token `at`: the text of its tokens up to `at`, from the latest start whose text first appears there.
inline std::string stop_at(const bpe::Tokenizer& tok, const std::vector<uint32_t>& ids, size_t at) {
    std::string whole;
    std::vector<size_t> ends;
    for (uint32_t id : ids) {
        whole += tok.decode({id});
        ends.push_back(whole.size());
    }
    for (size_t from = at + 1; from-- > 0;) {
        const size_t begin = from ? ends[from - 1] : 0;
        const std::string s = whole.substr(begin, ends[at] - begin);
        if (whole.find(s) == begin) return s;
    }
    throw std::runtime_error("no stop string ends the reply at its token " + std::to_string(at));
}

// Once every request has ended, the blocks the scheduler holds reserved are the donors' blocks, never more than a pool has.
inline void ledger(const server::Scheduler::Stats& s, const infer::Model& model, const std::string& what) {
    require(s.reserved.size() == model.kv_pools() && s.donor_blocks.size() == model.kv_pools(), what + ": the ledger does not name every pool");
    for (size_t p = 0; p < s.reserved.size(); ++p)
        require(s.reserved[p] <= model.kv_pool_blocks(p) && s.reserved[p] == s.donor_blocks[p],
                what + ": pool " + std::to_string(p) + " holds " + std::to_string(s.reserved[p]) + " blocks reserved and its donors " +
                std::to_string(s.donor_blocks[p]) + ", of " + std::to_string(model.kv_pool_blocks(p)));
}

// Holds the scheduler thread in its `retired`th on_retire until the record's thread has measured every pass so far, so a plan's prices do not depend on how soon that thread runs on a busy machine.
inline void await_prices(const server::Scheduler& sched, size_t retired) {
    const WaitEnd end(std::chrono::seconds(60));
    for (int polls = 0; !prices_measured(sched, retired); ++polls) {
        require(!end.passed(), "the service record has not measured the " + std::to_string(retired) + " passes retired within a minute");
        // A few yields, since the record is mostly a wake-up behind and Windows sleeps 1 ms at least; then sleeps, since each poll copies the scheduler's stats, which on a runner of few cores starves the record's thread and the pool it waits for.
        if (polls < 20) std::this_thread::yield();
        else std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
}

// Runs `waves` through one scheduler over `model` with `passes` in flight (the scheduler's own number when 0) and `host` bytes of host memory for evicted donors, each pass priced by `stage_ms` where given.
// With a `proposer` it drafts up to `draft_max` a verify, `priced` by measured pass cost or by decode columns; the first wave is fully queued before the first pass starts, which `observe` sees.
inline std::vector<Reply> serve(infer::Model& model, const bpe::Tokenizer& tok, size_t max_seqs,
                         const std::vector<std::vector<Req>>& waves, server::Scheduler::Stats* stats = nullptr, size_t passes = 0,
                         size_t host = 0, infer::spec::Proposer* proposer = nullptr, size_t draft_max = 0, bool priced = false,
                         const std::function<void(const server::Scheduler::Retired&)>& observe = {},
                         const std::function<double(size_t, const server::PassWork&)>& stage_ms = {}, bool settle = false) {
    server::Scheduler sched(model, tok, max_seqs, 64, passes, false, host, proposer, draft_max, priced, {});
    if (stage_ms) sched.stage_ms = stage_ms;
    std::mutex submitting;
    uint64_t prompt_rows = 0, retired = 0;
    // The runner starts after the first wave is queued, so the first pass sees the whole wave; the lock still holds retirement against a later wave being queued.
    sched.on_retire = [&](const server::Scheduler::Retired& t) {
        // With `settle` a retirement waits until the service record has measured every pass retired, so a plan prices by the passes before it and not by how far the record's thread lags.
        if (settle) await_prices(sched, ++retired);
        std::lock_guard<std::mutex> lock(submitting);
        for (size_t e = 0; e < t.requests.size(); ++e)
            for (size_t row = 0; row < t.rows[e]; ++row)
                prompt_rows += t.from[e] + row < t.requests[e]->prompt_tokens();
        if (observe) observe(t);
    };
    std::thread runner;
    std::vector<Reply> replies;
    try {
        for (const auto& wave : waves) {
            std::vector<std::shared_ptr<server::Request>> handles;
            {
                std::lock_guard<std::mutex> lock(submitting);
                for (const Req& r : wave) handles.push_back(sched.submit(r.prompt, params_of(r), std::numeric_limits<size_t>::max(), 0, server::Request::Clock::now(), {}, images_of(r)));
            }
            if (!runner.joinable()) runner = std::thread([&] { sched.run(); });
            for (auto& h : handles) replies.push_back(drain(*h));
            const auto current = sched.stats();
            ledger(current, model, "after a wave");
            uint64_t published = 0;
            for (const Reply& reply : replies) published += reply.size();
            require(current.published_tokens == published, "published work differs from the tokens the channels gave");
            require(current.prefilled_tokens == prompt_rows, "prefilled work differs from the client prompt positions the passes read");
        }
        if (stats) *stats = sched.stats();
    } catch (...) {
        sched.stop();
        if (runner.joinable()) runner.join();
        throw;
    }
    sched.stop();
    if (runner.joinable()) runner.join();
    return replies;
}

// The same ids as the request's reply alone, for a request without log-probabilities.
inline void same_ids(const Reply& alone, const Reply& got, const std::string& what) {
    require(alone.size() == got.size() && std::equal(alone.begin(), alone.end(), got.begin(), [](const auto& a, const auto& b) { return a.id == b.id; }), what + ": other ids than alone");
}

// A reply against the same request's reply alone: every id, logprob and top entry equal, bit for bit; a reply that ended early, a cancelled one's, may be a prefix of it.
// A reply alone without a token compares nothing and is refused.
inline void same(const Reply& alone, const Reply& got, const std::string& what, bool prefix = false) {
    require(!alone.empty(), what + ": the request alone gave no token to compare");
    const size_t n = std::min(alone.size(), got.size());
    for (size_t i = 0; i < n; ++i) {
        bool eq = alone[i].id == got[i].id && alone[i].logprob == got[i].logprob && alone[i].top.size() == got[i].top.size();
        for (size_t j = 0; eq && j < alone[i].top.size(); ++j)
            eq = alone[i].top[j].id == got[i].top[j].id && alone[i].top[j].logprob == got[i].top[j].logprob;
        if (!eq) {
            char detail[160];
            std::snprintf(detail, sizeof detail, ": token %zu of %zu differs from the request alone (id %u, logprob %.9g; alone id %u, logprob %.9g)",
                          i, alone.size(), got[i].id, (double)got[i].logprob, alone[i].id, (double)alone[i].logprob);
            require(false, what + detail);
        }
    }
    require(alone.size() == got.size() || (prefix && got.size() < alone.size()),
            what + ": " + std::to_string(got.size()) + " tokens against " + std::to_string(alone.size()) + " alone");
}

// A fresh model over the backends `backends` makes, with a pool of `pool` tokens and prompts taken `ubatch` tokens a pass (the default when 0).
using Make = std::function<std::unique_ptr<infer::Model>(size_t pool, int ubatch)>;

// A host proposer that drafts each request's reply on, with the last token wrong where `miss` is set, so a verify of two drafts or more keeps some and retracts one.
struct Replies final : infer::spec::Proposer {
    const std::vector<Req>* reqs = nullptr;
    const std::vector<Reply>* replies = nullptr;
    uint32_t vocab = 0;
    bool miss = true;
    void draft(infer::Sequence*, const std::vector<uint32_t>& h, size_t k, std::vector<uint32_t>& out, const infer::spec::ImageRows& = {}) override {
        out.clear();
        for (size_t r = 0; r < reqs->size() && out.empty(); ++r) {
            const std::vector<uint32_t>& prompt = (*reqs)[r].prompt;
            if (h.size() < prompt.size() || !std::equal(prompt.begin(), prompt.end(), h.begin())) continue;
            for (size_t i = h.size() - prompt.size(); i < (*replies)[r].size() && out.size() < k; ++i) out.push_back((*replies)[r][i].id);
        }
        if (miss && !out.empty()) out.back() = (out.back() + 1) % vocab;
    }
    bool on_device() const override { return false; }
};

// A hybrid model holds `state_slots` recurrent states, bounding the requests a scheduler runs at once, and `checkpoints` states kept for prefix reuse; the others hold none.
// `marks` sequences at once verify up to `mark_rows` rows, `drafter` loads the embedded drafter, a `width` above 1 forms tensor groups, `rounds` above 0 asks for stage rounds, and `shares` splits the layers in place of equal shares.
inline Make on(const gguf::GGUFModel& weights, std::function<std::vector<backend::BackendPtr>()> backends, size_t state_slots = 8, size_t checkpoints = 0,
               size_t marks = 0, size_t mark_rows = 0, bool drafter = false, size_t width = 1, std::function<std::optional<size_t>()> host_memory = {}, size_t rounds = 0,
               std::vector<int> shares = {}) {
    return [&weights, backends, state_slots, checkpoints, marks, mark_rows, drafter, width, host_memory, rounds, shares](size_t pool, int ubatch) {
        infer::ModelOptions options;
        options.kv_tokens = pool;
        options.state_slots = state_slots;
        options.checkpoint_slots = checkpoints;
        options.mark_slots = marks;
        options.mark_rows = mark_rows;
        options.host_memory = host_memory;
        std::vector<backend::BackendPtr> b = backends();
        infer::PlacementRequest request;
        request.drafter = drafter;
        for (size_t i = 0; i < b.size(); ++i) request.names.push_back("device " + std::to_string(i));
        if (!shares.empty()) request.shares = shares;
        else if (b.size() > width) request.shares.assign(b.size() / width, 1);
        request.width = width;
        request.rounds = rounds;
        request.ubatch = ubatch;
        return std::move(infer::place_model(infer::gguf_weights(weights), std::move(b), request, options).model);
    };
}

inline std::vector<backend::BackendPtr> cpus(size_t n) {
    std::vector<backend::BackendPtr> v;
    for (size_t i = 0; i < n; ++i) {
        auto c = std::make_shared<backend::CpuBackend>();
        c->set_threads(1);
        v.push_back(c);
    }
    return v;
}

// A CPU backend whose copies into or out of host-visible memory throw once `fail_read` or `fail_write` is set (`fail_writes` counts throwing writes out of host memory), as failed copies do in Model::save_host and restore_host.
// As a `device` it says it is no CPU, so a split records its stages on their own threads, and a copy to or from host memory waits `late` and its submission retires `retire_late` after it, with retiring held for every earlier ticket.
struct FailingCopies : backend::CpuBackend {
    std::atomic<bool> fail_read{false}, fail_write{false};
    size_t fail_writes = 0;
    bool device = false;
    std::chrono::milliseconds late{0}, retire_late{0};
    std::mutex m;
    std::vector<std::weak_ptr<const backend::Buffer>> host;                       // the buffers themselves, as a freed one's address may come back as device storage
    bool slab_copied = false;                                                    // under m, since the last submission
    std::map<backend::Ticket, std::chrono::steady_clock::time_point> retire_at;  // under m
    bool holding = false;                                                        // under m
    static constexpr std::chrono::steady_clock::time_point kHeld = std::chrono::steady_clock::time_point::max();
    bool is_cpu() const override { return !device; }
    // Keeps every submission with such a copy made from now on from retiring, or lets those kept go.
    void hold_copies(bool on) {
        std::lock_guard<std::mutex> lock(m);
        holding = on;
        if (on) return;
        for (auto& r : retire_at)
            if (r.second == kHeld) r.second = std::chrono::steady_clock::now();
    }
    // The submissions with such a copy made so far, for a device that times or holds them.
    size_t copies_submitted() {
        std::lock_guard<std::mutex> lock(m);
        return retire_at.size();
    }
    size_t copies_held() {
        std::lock_guard<std::mutex> lock(m);
        return (size_t)std::count_if(retire_at.begin(), retire_at.end(), [](const auto& r) { return r.second == kHeld; });
    }
    backend::Ticket submit() override {
        const backend::Ticket t = CpuBackend::submit();
        std::lock_guard<std::mutex> lock(m);
        if (slab_copied) retire_at[t] = holding ? kHeld : std::chrono::steady_clock::now() + retire_late;
        slab_copied = false;
        return t;
    }
    // When every submission up to `t` has retired.
    std::chrono::steady_clock::time_point retired_at(backend::Ticket t) {
        std::lock_guard<std::mutex> lock(m);
        std::chrono::steady_clock::time_point at{};
        for (auto it = retire_at.begin(); it != retire_at.end() && it->first <= t; ++it) at = std::max(at, it->second);
        return at;
    }
    bool done(backend::Ticket t) noexcept override { return std::chrono::steady_clock::now() >= retired_at(t) && CpuBackend::done(t); }
    void wait(backend::Ticket t) noexcept override {
        // In steps, since a held submission's moment changes when it is let go.
        for (auto now = std::chrono::steady_clock::now(), at = retired_at(t); now < at; now = std::chrono::steady_clock::now(), at = retired_at(t))
            std::this_thread::sleep_for(std::min<std::chrono::steady_clock::duration>(at - now, std::chrono::milliseconds(1)));
        CpuBackend::wait(t);
    }
    backend::BufferPtr alloc(size_t bytes, backend::Memory where) override {
        backend::BufferPtr b = CpuBackend::alloc(bytes, where);
        std::lock_guard<std::mutex> lock(m);
        const bool hosted = where == backend::Memory::host || where == backend::Memory::host_visible;
        if (hosted && (!device || bytes == infer::Model::host_slab_bytes())) host.push_back(b);
        return b;
    }
    void copy(backend::Buffer& dst, size_t dst_off, const backend::Buffer& src, size_t src_off, size_t bytes) override {
        bool out = false, into = false;
        {
            std::lock_guard<std::mutex> lock(m);
            const auto in = [&](const backend::Buffer* b) { return std::any_of(host.begin(), host.end(), [&](const auto& h) { return h.lock().get() == b; }); };
            if (fail_read && in(&dst)) throw std::runtime_error("injected read failure");
            out = in(&src);
            into = in(&dst);
            slab_copied = slab_copied || (device && (retire_late.count() || holding) && (out || into));
        }
        if ((out || into) && late.count()) std::this_thread::sleep_for(late);
        {
            std::lock_guard<std::mutex> lock(m);
            if (out && (fail_write || fail_writes)) {
                if (fail_writes) --fail_writes;
                throw std::runtime_error("injected write failure");
            }
        }
        CpuBackend::copy(dst, dst_off, src, src_off, bytes);
    }
};

// A CPU backend that runs `hook` whenever the model submits its work, which under the scheduler happens only inside a pass's stages, so a case acts while that pass is in flight.
// It runs in the scheduler's own thread, or in the thread of a stage that has one, and only there may it wait for the scheduler.
struct Hooked : backend::CpuBackend {
    std::function<void()> hook;
    bool device = false;   // it says it is no CPU, as a backend of a split over devices does
    std::atomic<bool> computed{false};   // rows were normed since the hook last took it back, so the submit is a pass's and no copy's
    bool is_cpu() const override { return !device; }
    void rms_norm_rows(backend::Slice dst, backend::CSlice src, backend::CSlice w, size_t rows, size_t n, size_t stride, float eps, backend::RowRuns runs = {}) override {
        computed = true;
        CpuBackend::rms_norm_rows(dst, src, w, rows, n, stride, eps, runs);
    }
    backend::Ticket submit() override {
        if (hook) hook();
        return CpuBackend::submit();
    }
};

inline std::vector<std::shared_ptr<Hooked>> hooked(size_t n, bool device = false) {
    std::vector<std::shared_ptr<Hooked>> v;
    for (size_t i = 0; i < n; ++i) {
        v.push_back(std::make_shared<Hooked>());
        v.back()->set_threads(1);
        v.back()->device = device;
    }
    return v;
}

// The CPU's 128-token blocks, of which a case's pool holds a given number.
inline constexpr size_t kBlock = 128;

// Whether file `f` is there while a server may be deleting it: Windows refuses the question for a file whose deletion is pending, which is then still there.
inline bool present(const std::filesystem::path& f) {
    std::error_code ec;
    return std::filesystem::exists(f, ec) || ec;
}

// A disk tier's root for one case, removed after it, with a small file standing for the model, whose digest the entries' identity carries.
struct DiskRoot {
    std::filesystem::path root;
    std::string model;
    explicit DiskRoot(const std::string& name) {
        root = std::filesystem::temp_directory_path() / ("llmx-server-test-" + name + "-" + std::to_string(std::random_device{}()));
        std::filesystem::remove_all(root);
        std::filesystem::create_directories(root);
        model = (root / "model.bin").u8string();
        // A model file the tier can read the files of: a GGUF of no tensors.
        gguf::write_gguf(gguf::GGUFModel{}, model);
    }
    ~DiskRoot() {
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
    }
    server::DiskOptions options(uint64_t bytes, std::chrono::milliseconds pace = std::chrono::milliseconds(0)) const {
        server::DiskOptions o;
        o.bytes = bytes;
        o.dir = root.u8string();
        o.floor = 0;
        o.files = infer::read_model(model).files;
        o.pace = pace;
        // A read is waited for however slow the runner is; disk_read_bound (server-resume) clears this and holds the product's bound.
        o.read_wait = kDiskWait;
        return o;
    }
    // A cost of computing a row again whose tenth outlasts `kDiskWait` from 512 rows on, so no flush of a busy disk ends a request's wait as a write that stands still.
    static constexpr double kPatientRowMs = 10000.0;
    // `o` with a wait of `wait` for a restore or a save that this runner's speed never ends: a tiny model computes its rows again in milliseconds, which caps the wait and how long a disk may stand still.
    static void wait_long(server::DiskOptions& o, std::chrono::milliseconds wait) {
        o.wait = wait;
        o.recompute_row_ms = kPatientRowMs;
    }
    // The servers' directories under the root.
    std::vector<std::filesystem::path> servers() const {
        std::vector<std::filesystem::path> v;
        for (const auto& e : std::filesystem::directory_iterator(root))
            if (e.is_directory() && e.path().filename().u8string().rfind("server-", 0) == 0) v.push_back(e.path());
        return v;
    }
    // The files of extension `ext` in the servers' directories, and their bytes.
    std::vector<std::filesystem::path> files(const std::string& ext, uint64_t* bytes = nullptr) const {
        std::vector<std::filesystem::path> v;
        if (bytes) *bytes = 0;
        for (const std::filesystem::path& d : servers())
            for (const auto& e : std::filesystem::directory_iterator(d))
                if (e.path().extension().u8string() == ext) {
                    v.push_back(e.path());
                    if (bytes) *bytes += (uint64_t)std::filesystem::file_size(e.path());
                }
        return v;
    }
};

// One byte of an entry file's payload changed, the last or the first, with the checksums a file holding that byte would carry, so only a comparison of its bytes finds it.
inline void plant_byte(const std::filesystem::path& file, bool last) {
    std::vector<uint8_t> all;
    {
        std::ifstream in(file, std::ios::binary);
        all.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    const size_t mib = size_t(1) << 20, chunk = server::DiskStore::kChunk;
    uint32_t runs;
    uint64_t blob, chunks, payload = 0;
    std::memcpy(&blob, all.data() + 52, 8);
    std::memcpy(&runs, all.data() + 60, 4);
    std::memcpy(&chunks, all.data() + 64 + 8 * (size_t)runs, 8);
    for (uint32_t i = 0; i < runs; ++i) {
        uint64_t b;
        std::memcpy(&b, all.data() + 64 + 8 * i, 8);
        payload += b;
    }
    const size_t end = 72 + 8 * (size_t)runs + 4 * (size_t)chunks + (size_t)blob, head = (end + 4 + mib - 1) / mib * mib;
    const size_t at = last ? (size_t)payload - 1 : 0, c = at / chunk, n = (size_t)std::min<uint64_t>(chunk, payload - c * chunk);
    all[head + at] ^= 0x40;
    const uint32_t crc = core::crc32c(0, all.data() + head + c * chunk, n);
    std::memcpy(all.data() + 72 + 8 * (size_t)runs + 4 * c, &crc, 4);
    const uint32_t whole = core::crc32c(0, all.data(), end);
    std::memcpy(all.data() + end, &whole, 4);
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out.write((const char*)all.data(), (std::streamsize)all.size());
}

// Once the scheduler has stopped, the model's own history takes the whole pool of `tokens`, so every block has come back, a block of a request whose handle is still held included.
inline void whole_pool_free(infer::Model& model, size_t tokens, uint32_t vocab, const std::string& what) {
    try {
        model.prefill(prompt_of(7, tokens, vocab));
    } catch (const std::exception& e) {
        require(false, what + ": a prompt as long as the pool failed once the scheduler had stopped (" + e.what() + ")");
    }
    model.reset();
}
