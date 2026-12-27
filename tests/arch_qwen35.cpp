// The qwen35 module (model/arch/qwen35.hpp) on tiny models built in memory: every refused key and tensor with its text, the plan of each layer kind, the footprint, and the runtime's rules for a model whose layers keep a recurrent state.
// The math is held to HF by the suite's qwen35 component; here a split and slices are held to one CPU bit for bit, which the per-token recurrence gives.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>
#include <cstdint>
#include <cstdlib>
#include <array>
#include <cstring>
#include <atomic>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "model/runtime.hpp"
#include "model/place.hpp"
#include "model/arch/registry.hpp"
#include "tiny_qwen.hpp"
#include "tiny_qwen35.hpp"
#include "cut_passes.hpp"
#include "moe_step.hpp"
#include "stopped_passes.hpp"
#include "stepped_cache.hpp"

// Fails the calling thread's Nth allocation after arming, once, so a case can fail each allocation of one call in turn.
static thread_local size_t fail_allocation = 0;

void* operator new(std::size_t n) {
    if (fail_allocation && --fail_allocation == 0) throw std::bad_alloc();
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
#if defined(__GNUC__) && !defined(__clang__)
// GCC takes the free below for a mismatch with operator new, though the replaced new above allocates with malloc.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace {

std::atomic<int> checked{0};

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
    ++checked;
}

// `run` must throw a runtime_error or logic_error whose text holds `text`.
void refuses(const std::string& what, const std::string& text, const std::function<void()>& run) {
    try {
        run();
    } catch (const std::exception& e) {
        require(std::string(e.what()).find(text) != std::string::npos, what + ": refused with \"" + e.what() + "\", not \"" + text + "\"");
        return;
    }
    throw std::runtime_error(what + ": not refused");
}

using namespace tiny35;

void drop(gguf::GGUFModel& m, const std::string& key) {
    for (size_t i = 0; i < m.kv.size(); ++i)
        if (m.kv[i].first == "qwen35." + key) m.kv.erase(m.kv.begin() + (long)i);
}

void booleans(gguf::GGUFModel& m, const std::string& key, const std::vector<bool>& values) {
    gguf::MetaValue* v = meta(m, key);
    v->vtype = gguf::V_ARRAY;
    v->u = gguf::V_BOOL;
    v->arr.clear();
    for (bool b : values) {
        gguf::MetaValue e;
        e.vtype = gguf::V_BOOL;
        e.b = b;
        v->arr.push_back(e);
    }
}

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float));
}

// Every refused key with its text.
void configuration() {
    auto read = [](const gguf::GGUFModel& m) { infer::gguf_weights(m); };
    refuses("two MTP blocks", "unsupported metadata qwen35.nextn_predict_layers", [&] { read(tiny([](gguf::GGUFModel& m) { set(m, "nextn_predict_layers", 2); })); });
    refuses("MTP blocks for every block", "unsupported metadata qwen35.nextn_predict_layers", [&] {
        read(tiny([](gguf::GGUFModel& m) { set(m, "block_count", 1); set(m, "nextn_predict_layers", 1); }));
    });
    refuses("a value width apart", "value width must equal key width", [&] { read(tiny([](gguf::GGUFModel& m) { set(m, "attention.value_length", 4); })); });
    refuses("an odd rotary width", "invalid rotary width", [&] {
        read(tiny([](gguf::GGUFModel& m) { set(m, "rope.dimension_count", 3); drop(m, "rope.dimension_sections"); }));
    });
    refuses("a rotary width past the head", "invalid rotary width", [&] {
        read(tiny([](gguf::GGUFModel& m) { set(m, "rope.dimension_count", 10); drop(m, "rope.dimension_sections"); }));
    });
    refuses("sections apart from the rotary width", "rope.dimension_sections does not cover the rotary width",
            [&] { read(tiny([](gguf::GGUFModel& m) { set(m, "rope.dimension_count", 6); })); });
    refuses("a conv of three taps", "unsupported metadata qwen35.ssm.conv_kernel", [&] { read(tiny([](gguf::GGUFModel& m) { set(m, "ssm.conv_kernel", 3); })); });
    refuses("V heads apart from the K heads", "V heads must be a multiple of its K heads", [&] {
        read(tiny([](gguf::GGUFModel& m) { set(m, "ssm.group_count", 2); set(m, "ssm.time_step_rank", 3); set(m, "ssm.inner_size", 12); }));
    });
    refuses("an inner size of part of a head", "ssm.inner_size is not a whole number of V heads", [&] { read(tiny([](gguf::GGUFModel& m) { set(m, "ssm.inner_size", 9); })); });
    refuses("KV heads apart from the query heads", "head count must be divisible by KV head count", [&] {
        read(tiny([](gguf::GGUFModel& m) { set(m, "attention.head_count_kv", 3); }));
    });
    refuses("no layer kinds", "missing metadata qwen35.full_attention_interval", [&] { read(tiny([](gguf::GGUFModel& m) { drop(m, "full_attention_interval"); })); });
    refuses("recurrent layers of another length", "unsupported metadata qwen35.attention.recurrent_layers", [&] {
        read(tiny([](gguf::GGUFModel& m) { booleans(m, "attention.recurrent_layers", {true, false, true}); }));
    });
    refuses("a recurrent MTP block", "unsupported metadata qwen35.attention.recurrent_layers", [&] {
        read(tiny([](gguf::GGUFModel& m) {
            set(m, "block_count", 5);
            set(m, "nextn_predict_layers", 1);
            booleans(m, "attention.recurrent_layers", {true, false, true, false, true});
        }));
    });
    refuses("scaled rope", "scaled RoPE is unsupported", [&] {
        read(tiny([](gguf::GGUFModel& m) {
            gguf::MetaValue* v = meta(m, "rope.scaling.factor");
            v->vtype = gguf::V_FLOAT32;
            const float two = 2.0f;
            std::memcpy(&v->fb, &two, sizeof two);
        }));
    });
}

// The plan of each layer kind, its caches, ops and slots, and every refused tensor with its text.
void plan() {
    const gguf::GGUFModel m = tiny();
    const infer::ModelWeights w = infer::gguf_weights(m);
    const infer::ModelPlan p = infer::plan_model(w);
    require(p.layers.size() == 4 && p.vocab == VOCAB && p.residual == E && p.context_length == CTX, "the plan's shape");
    for (size_t l = 0; l < 4; ++l) {
        const bool full = l % 2;
        const infer::LayerPlan& layer = p.layers[l];
        require(layer.cache == (full ? infer::Cache::kv : infer::Cache::state) && !layer.routed, "layer " + std::to_string(l) + "'s cache");
        require(layer.roles.size() == (full ? 11u : 14u), "layer " + std::to_string(l) + "'s roles");
        require(layer.ops.size() == (full ? 2u : 3u) && layer.ops[0].part == infer::Part::mixer, "layer " + std::to_string(l) + "'s ops");
        for (const infer::Role& role : layer.roles)
            if (role.name.find("ssm_conv1d") != std::string::npos) require(role.kind == infer::RoleKind::table && role.in == 4 && role.out == C, "the conv's taps as a table");
    }
    require(p.state.k_heads == HK && p.state.v_heads == HV && p.state.k_dim == DK && p.state.v_dim == DV, "the state's shape");
    require(p.kv_heads == HKV && p.head_dim == D, "the KV geometry");
    require(p.tables.size() == 2 && infer::table_floats(p, 0, CTX) == CTX * 2, "rope tables of rope_dim / 2 a position");
    require(p.slots.size() == 10 && p.slots[0] == E && p.slots[2] == 2 * HQ * D && p.slots[3] == C && p.slots[5] == HQ * D, "the arena's slots");
    // Without the interval the layers' kinds come from the recurrent layers' array, which names each block, the MTP block's false, and leaves that block unplanned.
    const gguf::GGUFModel mtp = tiny([](gguf::GGUFModel& f) {
        set(f, "block_count", 5);
        set(f, "nextn_predict_layers", 1);
        drop(f, "full_attention_interval");
        booleans(f, "attention.recurrent_layers", {true, false, true, false, false});
    });
    const infer::ModelPlan q = infer::plan_model(infer::gguf_weights(mtp));
    require(q.layers.size() == 4 && q.layers[0].cache == infer::Cache::state && q.layers[1].cache == infer::Cache::kv &&
                q.layers[2].cache == infer::Cache::state && q.layers[3].cache == infer::Cache::kv,
            "the recurrent layers' array");

    auto planned = [](const gguf::GGUFModel& f) { infer::plan_model(infer::gguf_weights(f)); };
    refuses("a linear layer's tensor in a full layer", "a full-attention layer holds the linear-attention tensor blk.1.attn_qkv.weight",
            [&] { planned(tiny([](gguf::GGUFModel& f) { rename(f, "blk.0.attn_qkv.weight", "blk.1.attn_qkv.weight"); })); });
    refuses("a full layer's tensor in a linear layer", "a linear-attention layer holds the full-attention tensor blk.0.attn_q.weight",
            [&] { planned(tiny([](gguf::GGUFModel& f) { rename(f, "blk.1.attn_q.weight", "blk.0.attn_q.weight"); })); });
    refuses("a router", "expert tensors in a dense architecture blk.2.",
            [&] { planned(tiny([](gguf::GGUFModel& f) { rename(f, "blk.0.ffn_gate.weight", "blk.2.ffn_gate_inp.weight"); })); });
    auto built = [](const gguf::GGUFModel& f) { infer::Model model(infer::gguf_weights(f)); };
    refuses("no conv taps", "missing tensor blk.2.ssm_conv1d.weight", [&] { built(tiny([](gguf::GGUFModel& f) { rename(f, "blk.2.ssm_conv1d.weight", "x"); })); });
    refuses("conv taps with HF's middle axis", "incompatible tensor layout blk.0.ssm_conv1d.weight", [&] {
        built(tiny([](gguf::GGUFModel& f) {
            for (auto& t : f.tensors)
                if (t.name == "blk.0.ssm_conv1d.weight") t.ne = {4, 1, C};
        }));
    });
    refuses("a decay of the wrong width", "incompatible tensor layout blk.2.ssm_a", [&] {
        built(tiny([](gguf::GGUFModel& f) {
            for (auto& t : f.tensors)
                if (t.name == "blk.2.ssm_a") t.ne = {1};
        }));
    });
}

// Each layer's cache in the footprint: the KV layers' by the budget, the state layers' by the slots, and the conv's taps no product.
void footprint() {
    const gguf::GGUFModel m = tiny();
    const infer::ModelWeights w = infer::gguf_weights(m);
    const infer::ModelPlan p = infer::plan_model(w);
    infer::ModelOptions options;
    options.state_slots = 3;
    options.kv_k = options.kv_v = backend::KVType::f32;
    const infer::Footprint fp = infer::footprint(w, p, options);
    const size_t kv = CTX * HKV * D * 2 * sizeof(float), state = 3 * (HV * DK * DV + 3 * C) * sizeof(float);
    require(fp.cache.size() == 4 && fp.cache[0] == state && fp.cache[1] == kv && fp.cache[2] == state && fp.cache[3] == kv, "the footprint's caches");
    bool conv_product = false;
    for (const infer::Matrix& t : fp.layers[0])
        if (t.nin == 4 && t.rows == C) conv_product = t.product;
    require(!conv_product, "the conv's taps counted as a product");
}

// A CPU backend without the linear attention's ops, as a device backend is until it has them, and one whose head fails once when armed.
struct Lacking : backend::CpuBackend {
    bool implements(backend::Op op) const override { return op != backend::Op::causal_conv_silu; }
};
struct FailingHead : backend::CpuBackend {
    bool fail = false;
    void matmul_logits(backend::WeightView weight, backend::CSlice x, backend::Slice y, size_t nin, size_t nout, size_t nbatch,
                       backend::RowRuns runs = {}, backend::Dtype dtype = backend::Dtype::f16, float cap = 0.0f) override {
        if (fail) {
            fail = false;
            throw std::runtime_error("injected");
        }
        backend::CpuBackend::matmul_logits(weight, x, y, nin, nout, nbatch, runs, dtype, cap);
    }
};

// The runtime's rules for a model that keeps a state: the op check, no fork without a checkpoint, the slots, and a failed pass going back to the start, where the state reads as zero, when it has no checkpoint.
void state_rules() {
    const gguf::GGUFModel m = tiny();
    const infer::ModelWeights w = infer::gguf_weights(m);
    refuses("a backend without the conv", "inference: layer 0's mixer needs causal_conv_silu, which the backend of its device does not implement",
            [&] { infer::Model model(w, std::make_shared<Lacking>()); });
    infer::Model model(w);
    require(model.keeps_state(), "a qwen35 model keeps a state");
    // Two state layers, each slot the V heads' matrices and three conv rows, all F32 (the state bytes of the kv line of --verbose).
    const size_t slots = model.state_slots() + model.checkpoint_slots() + model.mark_slots();
    require(model.state_bytes() == 2 * slots * (HV * DK * DV + 3 * C) * sizeof(float), "the state bytes are not two layers' F32 slots");
    {
        const gguf::GGUFModel dense = tiny_qwen(1, 16, true);
        infer::Model other(infer::gguf_weights(dense));
        require(!other.keeps_state(), "a Qwen3 model keeps no state");
    }
    const std::vector<uint32_t> ids = {3, 1, 4, 1, 5, 9, 2, 6};
    const std::vector<float> want = model.prefill(ids);
    infer::Sequence a = model.make_sequence();
    infer::ExecContext ctx;
    const infer::BatchEntry first{&a, ids.data(), 4, false};
    // One slot, held by the model's own sequence since its prompt, so a second sequence finds none until that one is reset.
    refuses("a second slot", "every recurrent state slot is held", [&] { model.forward(ctx, &first, 1); });
    model.reset();
    model.forward(ctx, &first, 1);
    refuses("a fork", "a fork of a model whose layers keep a recurrent state takes its source's checkpoint", [&] { model.fork(a, 0); });
    const infer::BatchEntry rest{&a, ids.data() + 4, 4, true};
    model.forward(ctx, &rest, 1);
    require(!std::memcmp(ctx.logits(0), want.data(), VOCAB * sizeof(float)), "a sequence in two passes differs from the prompt in one");
    model.reset(a);

    // A failed pass on a history whose state it may have written, with no checkpoint, goes back to the start; a failure from length 0 leaves a zero state behind, which is no loss.
    auto failing = std::make_shared<FailingHead>();
    infer::Model broken(w, failing);
    failing->fail = true;
    refuses("the first pass failing", "injected", [&] { broken.prefill(ids); });
    require(broken.n_tokens() == 0, "a failed first prompt left a history");
    require(same(broken.prefill(ids), want), "a sequence after a failed first pass differs");
    failing->fail = true;
    refuses("a step failing", "injected", [&] { step_row(broken, 7); });
    require(broken.n_tokens() == 0, "a failed step without a checkpoint kept a history");
    require(same(broken.prefill(ids), want), "a sequence after a failed step differs from a fresh one");
}

struct TokenHistoryCall {
    const backend::Backend* b = nullptr;
    size_t previous_count = 0;
    std::vector<std::vector<uint32_t>> current, previous;
};
struct TokenHistoryLog {
    std::vector<TokenHistoryCall> calls;
    bool fail_next = false;
};

// Test adapter: only the plan and token plumbing differ; all model math stays in Qwen35.
// Each of `owners` keeps a history of one width and padding, and each call records the backend it ran on.
struct TokenHistoryArchitecture final : infer::Architecture {
    TokenHistoryArchitecture(std::shared_ptr<const infer::Architecture> base, std::shared_ptr<TokenHistoryLog> log, std::vector<size_t> owners)
        : base(std::move(base)), log(std::move(log)), owners(std::move(owners)) {}
    infer::ModelPlan plan(const infer::TensorIndex& tensors) const override {
        infer::ModelPlan p = base->plan(tensors);
        for (size_t owner : owners) {
            require(owner < p.layers.size() && p.layers[owner].cache == infer::Cache::state, "token-history owner is not recurrent");
            p.layers[owner].token_history = 2;
            p.layers[owner].token_padding = 31;
        }
        return p;
    }
    void fill_tables(std::vector<std::vector<float>>& tables, const std::vector<infer::TensorView>& sources) const override { base->fill_tables(tables, sources); }
    const infer::rope::Policy& rope_policy() const override { return base->rope_policy(); }
    void embed(const infer::Step& s, const uint32_t* ids) const override { base->embed(s, ids); }
    void mixer(const infer::Step& s) const override {
        if (s.previous_count) {
            require(s.tokens && s.previous_tokens && s.states && s.n_views, "token-history mixer fields are incomplete");
            TokenHistoryCall call;
            call.b = &s.b;
            call.previous_count = s.previous_count;
            size_t row = 0;
            for (size_t e = 0; e < s.n_views; ++e) {
                const size_t n = s.states[e].nq;
                call.current.emplace_back(s.tokens + row, s.tokens + row + n);
                call.previous.emplace_back(s.previous_tokens + e * s.previous_count,
                                           s.previous_tokens + (e + 1) * s.previous_count);
                row += n;
            }
            require(row == s.rows, "token-history entries do not cover the pass rows");
            log->calls.push_back(std::move(call));
            if (log->fail_next) {
                log->fail_next = false;
                throw std::runtime_error("injected before token-history owner commit");
            }
        }
        base->mixer(s);
    }
    void recur(const infer::Step& s) const override { base->recur(s); }
    void ffn(const infer::Step& s) const override { base->ffn(s); }
    void head(const infer::HeadStep& s) const override { base->head(s); }
    void plan_drafter(const infer::TensorIndex& t, infer::ModelPlan& p) const override { base->plan_drafter(t, p); }
    void draft_rows(const infer::DraftRowsStep& s) const override { base->draft_rows(s); }
    void draft(const infer::DraftStep& s) const override { base->draft(s); }

    std::shared_ptr<const infer::Architecture> base;
    std::shared_ptr<TokenHistoryLog> log;
    std::vector<size_t> owners;
};

void use_token_history(infer::ModelWeights& weights, const std::shared_ptr<TokenHistoryLog>& log, std::vector<size_t> owners) {
    weights.arch = std::make_shared<const TokenHistoryArchitecture>(weights.arch, log, std::move(owners));
}

void expect_token_call(const TokenHistoryLog& log, size_t index, const std::vector<std::vector<uint32_t>>& current,
                       const std::vector<std::vector<uint32_t>>& previous) {
    require(index < log.calls.size(), "the token-history owner did not run at call " + std::to_string(index));
    const TokenHistoryCall& call = log.calls[index];
    require(call.previous_count == 2 && call.current == current && call.previous == previous,
            "the token-history owner saw unexpected current or preceding IDs at call " + std::to_string(index));
}

void token_history_short_reset_failure() {
    const gguf::GGUFModel file = tiny([](gguf::GGUFModel& g) { set(g, "context_length", 512); });
    infer::ModelWeights weights = infer::gguf_weights(file);
    const auto log = std::make_shared<TokenHistoryLog>();
    use_token_history(weights, log, {0});
    auto cpu = backend::make_cpu_backend();
    cpu->set_threads(1);
    infer::ModelOptions options;
    options.checkpoint_slots = 1;
    infer::Model model(weights, std::move(cpu), options);
    infer::Sequence seq = model.make_sequence();
    infer::ExecContext ctx;
    const std::vector<uint32_t> short_ids = {0x05u, 31u}; // 31 is both padding and a real token here.
    infer::BatchEntry first{&seq, short_ids.data(), short_ids.size(), false};
    model.forward(ctx, &first, 1);
    expect_token_call(*log, 0, {short_ids}, {{31u, 31u}});
    const std::vector<uint32_t> follow = {0x11u};
    infer::BatchEntry second{&seq, follow.data(), follow.size(), false};
    model.forward(ctx, &second, 1);
    expect_token_call(*log, 1, {follow}, {{short_ids[0], 31u}});

    // A recycled state slot must take fresh padding, never its previous owner's tail.
    model.reset(seq);
    const std::vector<uint32_t> fresh = {0x1bu};
    infer::BatchEntry reset{&seq, fresh.data(), fresh.size(), false};
    model.forward(ctx, &reset, 1);
    expect_token_call(*log, 2, {fresh}, {{31u, 31u}});

    // A throw in the owner mixer happens before its stage commit; retry sees the same prior IDs.
    // A whole-block checkpoint before the failure fixes the rollback point and its tail.
    const std::vector<uint32_t> before_failure = {0x02u, 31u};
    std::vector<uint32_t> establish_ids(127, 0x08u);
    establish_ids[125] = before_failure[0];
    establish_ids[126] = before_failure[1];
    infer::BatchEntry establish{&seq, establish_ids.data(), establish_ids.size(), false};
    establish.keep = true;
    establish.extent = 128;
    model.forward(ctx, &establish, 1);
    expect_token_call(*log, 3, {establish_ids}, {{31u, fresh[0]}});
    const std::vector<uint32_t> retry_id = {0x17u};
    infer::BatchEntry retry{&seq, retry_id.data(), retry_id.size(), false};
    log->fail_next = true;
    refuses("owner stage fails before commit", "injected before token-history owner commit", [&] { model.forward(ctx, &retry, 1); });
    require(seq.length() == 128, "an owner-stage failure did not restore the kept checkpoint length");
    const size_t failed = log->calls.size() - 1;
    model.forward(ctx, &retry, 1);
    const size_t retried = log->calls.size() - 1;
    expect_token_call(*log, failed, {retry_id}, {{before_failure[0], before_failure[1]}});
    expect_token_call(*log, retried, {retry_id}, {{before_failure[0], before_failure[1]}});
}

void token_history_fork_and_marks() {
    const std::vector<uint32_t> base = {0x05u, 31u};
    const std::vector<uint32_t> source_id = {0x12u}, fork_id = {0x1cu};
    const std::vector<uint32_t> next_source = {0x09u}, next_fork = {0x03u};
    {
        const gguf::GGUFModel file = tiny([](gguf::GGUFModel& g) { set(g, "context_length", 512); });
        infer::ModelWeights weights = infer::gguf_weights(file);
        const auto log = std::make_shared<TokenHistoryLog>();
        use_token_history(weights, log, {0});
        auto cpu = backend::make_cpu_backend();
        cpu->set_threads(1);
        infer::ModelOptions options;
        options.state_slots = 3;
        options.checkpoint_slots = 2;
        infer::Model model(weights, std::move(cpu), options);
        infer::Sequence src = model.make_sequence();
        infer::ExecContext ctx;
        std::vector<uint32_t> prefix(128);
        for (size_t i = 0; i < prefix.size(); ++i) prefix[i] = (1u + (uint32_t)i) % (uint32_t)VOCAB;
        prefix[127] = 31u;
        infer::BatchEntry kept{&src, prefix.data(), prefix.size(), false};
        kept.keep = true;
        kept.extent = prefix.size();
        model.forward(ctx, &kept, 1);
        expect_token_call(*log, 0, {prefix}, {{31u, 31u}});
        infer::Sequence fork = model.fork(src, prefix.size());
        infer::BatchEntry branches[] = {{&src, source_id.data(), 1, false}, {&fork, fork_id.data(), 1, false}};
        model.forward(ctx, branches, 2);
        expect_token_call(*log, 1, {{source_id[0]}, {fork_id[0]}}, {{prefix[126], prefix[127]}, {prefix[126], prefix[127]}});
        infer::BatchEntry more[] = {{&src, next_source.data(), 1, false}, {&fork, next_fork.data(), 1, false}};
        model.forward(ctx, more, 2);
        expect_token_call(*log, 2, {{next_source[0]}, {next_fork[0]}}, {{prefix[127], source_id[0]}, {prefix[127], fork_id[0]}});
        model.reset(fork);
        model.reset(src);
    }

    const std::vector<uint32_t> verify = {0x0au, 0x0bu, 0x0cu};
    const std::vector<uint32_t> trigger = {0x1du};
    for (size_t accepted : {size_t(0), size_t(1), verify.size()}) {
        const gguf::GGUFModel file = tiny();
        infer::ModelWeights weights = infer::gguf_weights(file);
        const auto log = std::make_shared<TokenHistoryLog>();
        use_token_history(weights, log, {0});
        auto cpu = backend::make_cpu_backend();
        cpu->set_threads(1);
        infer::ModelOptions options;
        options.state_slots = 2;
        options.mark_slots = 1;
        options.mark_rows = 4;
        infer::Model model(weights, std::move(cpu), options);
        infer::Sequence seq = model.make_sequence();
        infer::ExecContext ctx;
        infer::BatchEntry first{&seq, base.data(), base.size(), false};
        model.forward(ctx, &first, 1);
        require(model.mark(seq), "token-history acceptance mark was refused");
        infer::BatchEntry draft{&seq, verify.data(), verify.size(), false};
        model.forward(ctx, &draft, 1);
        expect_token_call(*log, 1, {verify}, {{base[0], base[1]}});
        const size_t target = base.size() + accepted;
        require(model.retract(seq, target) == target, "token-history acceptance retract reached the wrong length");
        infer::BatchEntry after{&seq, trigger.data(), trigger.size(), false};
        model.forward(ctx, &after, 1);
        std::vector<uint32_t> full = base;
        full.insert(full.end(), verify.begin(), verify.begin() + (std::ptrdiff_t)accepted);
        const std::vector<uint32_t> want = full.size() < 2 ? std::vector<uint32_t>{31u, full.back()}
                                                           : std::vector<uint32_t>{full[full.size() - 2], full.back()};
        expect_token_call(*log, 2, {trigger}, {want});
        model.reset(seq);
    }
}

struct TokenTransferOrderProbe : backend::CpuBackend {
    explicit TokenTransferOrderProbe(size_t token_bytes) : token_bytes(token_bytes) { set_threads(1); }
    void arm() { copies = 0; armed = true; }
    bool disarm() { armed = false; return copies != 0; }
    void read(const backend::Buffer& src, size_t off, void* dst, size_t bytes) override {
        check(bytes);
        backend::CpuBackend::read(src, off, dst, bytes);
    }
    void write(backend::Buffer& dst, size_t off, const void* src, size_t bytes) override {
        check(bytes);
        backend::CpuBackend::write(dst, off, src, bytes);
    }
    void copy(backend::Buffer& dst, size_t dst_off, const backend::Buffer& src, size_t src_off, size_t bytes) override {
        if (armed) ++copies;
        backend::CpuBackend::copy(dst, dst_off, src, src_off, bytes);
    }
    void check(size_t bytes) const {
        if (armed && copies && bytes == token_bytes)
            throw std::runtime_error("token-sized host transfer followed a device copy");
    }
    size_t token_bytes, copies = 0;
    bool armed = false;
};

void token_history_host(bool split) {
    const size_t owner = split ? 2 : 0, owner_device = split ? 1 : 0;
    const gguf::GGUFModel file = tiny([](gguf::GGUFModel& g) { set(g, "context_length", 512); });
    infer::ModelWeights weights = infer::gguf_weights(file);
    const auto log = std::make_shared<TokenHistoryLog>();
    use_token_history(weights, log, {owner});
    const infer::ModelPlan planned = infer::plan_model(weights);
    const size_t token_bytes = 2 * sizeof(uint32_t);
    std::vector<std::shared_ptr<TokenTransferOrderProbe>> probes;
    std::vector<backend::BackendPtr> backends;
    auto first = std::make_shared<TokenTransferOrderProbe>(token_bytes);
    probes.push_back(first);
    backends.push_back(first);
    infer::Placement placement;
    if (split) {
        auto second = std::make_shared<TokenTransferOrderProbe>(token_bytes);
        probes.push_back(second);
        backends.push_back(second);
        placement.mixer_device = {0, 0, 1, 1};
        placement.ffn_device = {0, 0, 1, 1};
        placement.output_device = 1;
    }
    auto ordered_host_operation = [&](const char* label, const std::function<void()>& action) {
        for (auto& probe : probes) probe->arm();
        try {
            action();
        } catch (...) {
            for (auto& probe : probes) probe->disarm();
            throw;
        }
        for (auto& probe : probes)
            require(probe->disarm(), std::string(label) + " did not issue a device copy");
    };
    infer::ModelOptions options;
    options.kv_tokens = 1024;
    options.state_slots = 4;
    options.checkpoint_slots = 4;
    options.mark_slots = 2;
    options.mark_rows = 5;
    const infer::Footprint fp = infer::footprint(weights, planned, options);
    size_t history_owners = 0;
    for (const infer::LayerPlan& layer : planned.layers) history_owners += layer.token_history != 0;
    const size_t expected_history_bytes = (10 * size_t(2) + 2 * size_t(5)) * sizeof(uint32_t);
    require(history_owners == 1 && fp.host_state == expected_history_bytes,
            "host footprint did not count one token tail per state/checkpoint/mark slot plus marked IDs exactly once");
    infer::Model model(weights, std::move(backends), placement, options);
    infer::Sequence source = model.make_sequence();
    infer::ExecContext ctx;
    std::vector<uint32_t> prefix(128);
    for (size_t i = 0; i < prefix.size(); ++i) prefix[i] = (0x21u + (uint32_t)i) % (uint32_t)VOCAB;
    prefix[127] = 31u;
    infer::BatchEntry keep{&source, prefix.data(), prefix.size(), false};
    keep.keep = true;
    keep.extent = prefix.size();
    model.forward(ctx, &keep, 1);
    expect_token_call(*log, 0, {prefix}, {{31u, 31u}});

    const size_t state_layers_per_device = split ? 1 : 2;
    const size_t state_bytes_per_device = state_layers_per_device * planned.state.slot_floats() * sizeof(float);
    const std::vector<uint32_t> expected_tail = {prefix[126], prefix[127]};
    const size_t slab_size = size_t(64) << 20;
    auto inspect_host_tail = [&](infer::HostHistory& h) {
        model.wait_host(h);
        const auto ranges = model.host_state_ranges(h);
        const size_t expected_ranges = split ? 2 : 1;
        require(ranges.size() == expected_ranges, "host history has the wrong number of state-device ranges");
        for (size_t d = 0; d < expected_ranges; ++d) {
            const size_t expected = state_bytes_per_device + (d == owner_device ? 2 * sizeof(uint32_t) : 0);
            auto it = std::find_if(ranges.begin(), ranges.end(), [&](const infer::HostRange& r) { return r.device == d; });
            require(it != ranges.end() && it->bytes == expected, "host history does not place the token tail once after its owner's state");
            if (d != owner_device) continue;
            std::array<uint8_t, 2 * sizeof(uint32_t)> raw{};
            const size_t at = it->offset + state_bytes_per_device;
            for (size_t i = 0; i < raw.size(); ++i) {
                const size_t pos = at + i;
                const void* slab = h.slabs[d][pos / slab_size]->host_ptr();
                raw[i] = ((const uint8_t*)slab)[pos % slab_size];
            }
            std::array<uint32_t, 2> ids{};
            std::memcpy(ids.data(), raw.data(), raw.size());
            require(ids[0] == expected_tail[0] && ids[1] == expected_tail[1], "host serialization changed or reordered raw token IDs");
        }
    };

    infer::HostHistory whole, state;
    const size_t any = std::numeric_limits<size_t>::max();
    ordered_host_operation("full host save", [&] { model.save_host(source, prefix.size(), whole, any); });
    inspect_host_tail(whole);
    ordered_host_operation("state-only host save", [&] { model.save_host(source, prefix.size(), state, any, false); });
    inspect_host_tail(state);

    const std::vector<uint32_t> source_id = {0x04u}, restored_id = {0x0eu}, fork_id = {0x18u};
    infer::BatchEntry advance{&source, source_id.data(), 1, false};
    model.forward(ctx, &advance, 1);
    expect_token_call(*log, 1, {source_id}, {expected_tail});
    infer::Sequence restored;
    ordered_host_operation("whole host restore", [&] { restored = model.restore_host(whole); });
    infer::Sequence fork;
    ordered_host_operation("state-only host fork", [&] { fork = model.fork(source, prefix.size(), state); });
    infer::BatchEntry branches[] = {{&source, restored_id.data(), 1, false}, {&restored, restored_id.data(), 1, false}, {&fork, fork_id.data(), 1, false}};
    model.forward(ctx, branches, 3);
    expect_token_call(*log, 2, {{restored_id[0]}, {restored_id[0]}, {fork_id[0]}},
                      {{prefix[127], source_id[0]}, expected_tail, expected_tail});
    const std::vector<uint32_t> next[] = {{0x02u}, {0x03u}, {0x05u}};
    infer::BatchEntry following[] = {{&source, next[0].data(), 1, false}, {&restored, next[1].data(), 1, false}, {&fork, next[2].data(), 1, false}};
    model.forward(ctx, following, 3);
    expect_token_call(*log, 3, {{next[0][0]}, {next[1][0]}, {next[2][0]}},
                      {{source_id[0], restored_id[0]}, {prefix[127], restored_id[0]}, {prefix[127], fork_id[0]}});
    model.reset(source);
    model.reset(restored);
    model.reset(fork);
    model.release_host(whole);
    model.release_host(state);
}

// State checkpoints (docs/SPECULATIVE.md, section 1) on a model of a 512-token context: keep, retract, fork, failed passes and slot counts, each continuing with the bits of the history never stopped (docs/TESTS.md).
void checkpoints() {
    const gguf::GGUFModel m = tiny([](gguf::GGUFModel& g) { set(g, "context_length", 512); });
    const infer::ModelWeights w = infer::gguf_weights(m);
    std::vector<uint32_t> ids(200);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (uint32_t)((i * 7 + 3) % VOCAB);
    const std::vector<uint32_t> head(ids.begin(), ids.begin() + 128), tail(ids.begin() + 128, ids.end());
    infer::ModelOptions options;
    options.state_slots = 2;
    options.checkpoint_slots = 1;
    infer::Model fresh(w, backend::make_cpu_backend(), options);
    const std::vector<float> want = fresh.prefill(ids);
    std::vector<float> steps;
    for (uint32_t t : {9u, 14u}) {
        const std::vector<float> next = step_row(fresh, (int)t);
        steps.insert(steps.end(), next.begin(), next.end());
    }

    infer::Model model(w, backend::make_cpu_backend(), options);
    require(model.checkpoint_slots() == 1 && model.checkpoints_free() == 1, "the checkpoint slots");
    require(same(model.prefill(ids, 128), want), "a prompt keeping its state at 128 differs");
    {
        infer::Sequence z = model.make_sequence();
        require(!model.checkpoint(z), "a fresh sequence holds a checkpoint");
    }
    require(model.checkpoints_free() == 0, "a kept state took no slot");
    require(model.retract(150) == 128 && model.n_tokens() == 128, "a retract inside the prompt did not reach its checkpoint");
    require(same(model.prefill(tail), want), "the prompt continued from its checkpoint differs");
    std::vector<float> got;
    for (uint32_t t : {9u, 14u}) {
        const std::vector<float> next = step_row(model, (int)t);
        got.insert(got.end(), next.begin(), next.end());
    }
    require(same(got, steps), "decode after a checkpoint's continuation differs");
    model.reset();
    require(model.checkpoints_free() == 1, "a reset kept its checkpoint's slot");

    // Explicit sequences: a keep entry, a fork at its checkpoint read in place beside its source's continuation, and a fork where there is none refused.
    infer::Sequence a = model.make_sequence();
    infer::ExecContext ctx;
    infer::BatchEntry keep{&a, head.data(), head.size(), false};
    keep.keep = true;
    keep.extent = ids.size();
    model.forward(ctx, &keep, 1);
    require(model.checkpoint(a) == std::optional<size_t>(128), "a keep entry left no checkpoint at its end");
    refuses("a fork past the checkpoint", "takes its source's checkpoint", [&] { model.fork(a, 0); });
    infer::Sequence f = model.fork(a, 128);
    // The checkpoint's slot is the source's and the fork's together (Model::freed): neither frees it alone, both do, and a fork still to be made of the source keeps it.
    require(model.freed({&a}).slots == 0 && model.freed({&f}).slots == 0 && model.freed({&a, &f}).slots == 1 && model.freed({&a, &f}, &a, 128).slots == 0,
            "the checkpoint slot a fork shares was counted freed by one of its holders");
    infer::BatchEntry both[] = {{&a, tail.data(), tail.size(), true}, {&f, tail.data(), tail.size(), true}};
    both[0].extent = both[1].extent = ids.size();
    model.forward(ctx, both, 2);
    require(!std::memcmp(ctx.logits(0), want.data(), VOCAB * sizeof(float)) && !std::memcmp(ctx.logits(1), want.data(), VOCAB * sizeof(float)),
            "a source and its fork continued from a checkpoint differ from the prompt in one");
    model.reset(f);
    require(model.checkpoints_free() == 0, "a fork's end gave its source's checkpoint slot back");

    // keep() between passes: the live state at 200 becomes the checkpoint, replacing the one at 128 in the one slot, and the history goes on from it.
    require(model.keep(a) && model.checkpoint(a) == std::optional<size_t>(200), "the live state was not kept");
    const uint32_t t9 = 9, t14 = 14;
    infer::BatchEntry s1{&a, &t9, 1, true}, s2{&a, &t14, 1, true};
    model.forward(ctx, &s1, 1);
    std::vector<float> kept(ctx.logits(0), ctx.logits(0) + VOCAB);
    model.forward(ctx, &s2, 1);
    kept.insert(kept.end(), ctx.logits(0), ctx.logits(0) + VOCAB);
    require(same(kept, steps), "decode after keeping the live state differs");
    require(model.retract(a, 201) == 200 && a.length() == 200, "a retract past the kept state did not reach it");
    model.reset(a);

    // A failed pass goes back to the checkpoint, and the history continues from there with the bits of one never failed.
    auto failing = std::make_shared<FailingHead>();
    infer::Model broken(w, failing, options);
    require(same(broken.prefill(ids, 128), want), "a prompt keeping its state differs on the failing backend");
    failing->fail = true;
    refuses("a step failing", "injected", [&] { step_row(broken, 9); });
    require(broken.n_tokens() == 128, "a failed step did not go back to the checkpoint");
    require(same(broken.prefill(tail), want), "the history after a failed step differs");
}

// A hybrid history copied to host memory and back (Model::save_host, Model::restore_host) continues the prompt with the bits of the prompt read in one; a copy with no checkpoint is refused, and a restore with no slot free holds nothing.
void host_round_trip() {
    const gguf::GGUFModel m = tiny([](gguf::GGUFModel& g) { set(g, "context_length", 512); });
    const infer::ModelWeights w = infer::gguf_weights(m);
    std::vector<uint32_t> ids(200);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (uint32_t)((i * 7 + 3) % VOCAB);
    const std::vector<uint32_t> head(ids.begin(), ids.begin() + 128), tail(ids.begin() + 128, ids.end());
    infer::ModelOptions options;
    options.state_slots = 2;
    options.checkpoint_slots = 1;
    infer::Model fresh(w, backend::make_cpu_backend(), options);
    const std::vector<float> want = fresh.prefill(ids);
    infer::Model model(w, backend::make_cpu_backend(), options);
    infer::Sequence a = model.make_sequence();
    infer::ExecContext ctx;
    infer::BatchEntry keep{&a, head.data(), head.size(), false};
    keep.extent = ids.size();
    model.forward(ctx, &keep, 1);
    infer::HostHistory h;
    const size_t any = std::numeric_limits<size_t>::max();
    refuses("a copy without a checkpoint", "takes its checkpoint", [&] { model.save_host(a, 128, h, any); });
    model.reset(a);
    keep.keep = true;
    model.forward(ctx, &keep, 1);
    model.save_host(a, 128, h, any);
    require(h.length == 128 && h.held == model.host_bytes(128) && h.bytes > 0 && h.slabs.size() == 1 && !h.slabs[0].empty(), "a hybrid copy to host memory holds other bytes");
    refuses("a restore with every checkpoint slot held", "every checkpoint slot is held", [&] { model.restore_host(h); });
    require(model.checkpoints_free() == 0, "a refused restore took a slot");
    model.reset(a);
    infer::Sequence r = model.restore_host(h);
    require(model.checkpoint(r) == std::optional<size_t>(128) && r.length() == 128, "a restored hybrid history's checkpoint");
    infer::BatchEntry rest{&r, tail.data(), tail.size(), true};
    rest.extent = ids.size();
    model.forward(ctx, &rest, 1);
    require(!std::memcmp(ctx.logits(0), want.data(), VOCAB * sizeof(float)), "a hybrid history restored from host memory differs from the prompt in one");
    model.reset(r);
    require(model.checkpoints_free() == 1, "a restored history's reset kept its checkpoint slot");
    // The same copy restored piece by piece (Model::restore_into), its blocks and state copied run by run in pieces of 1 KiB, continues with the same bits, and its reset gives the slot back.
    {
        infer::RestoreInto into = model.restore_into(128);
        require(model.checkpoints_free() == 0, "a restore piece by piece did not take its slot");
        copy_image(model, h, into, {&model.stage_backend(0)}, 1024);
        require(model.checkpoint(into.seq) == std::optional<size_t>(128) && into.seq.length() == 128, "a hybrid history restored piece by piece has another checkpoint");
        infer::BatchEntry more{&into.seq, tail.data(), tail.size(), true};
        more.extent = ids.size();
        model.forward(ctx, &more, 1);
        require(!std::memcmp(ctx.logits(0), want.data(), VOCAB * sizeof(float)), "a hybrid history restored piece by piece differs from the prompt in one");
        model.reset(into.seq);
        require(model.checkpoints_free() == 1, "a history restored piece by piece kept its slot");
    }
    model.release_host(h);
}

// A hybrid history kept inside a block, copied to host memory and restored, decodes 64 single tokens with the bits of a history never interrupted.
void host_tail_round_trip() {
    const gguf::GGUFModel m = tiny([](gguf::GGUFModel& g) { set(g, "context_length", 1024); });
    const infer::ModelWeights w = infer::gguf_weights(m);
    const size_t cut = 850, steps = 64;
    std::vector<uint32_t> ids(cut + steps);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (uint32_t)((i * 7 + 3) % VOCAB);
    infer::ModelOptions options;
    options.state_slots = 2;
    options.checkpoint_slots = 1;
    infer::Model model(w, backend::make_cpu_backend(), options);
    require(cut % model.kv_block_tokens() != 0, "the tail round trip's cut falls inside a block");
    infer::ExecContext ctx;
    const auto run = [&](infer::Sequence& s, std::vector<float>& out) {
        for (size_t j = 0; j < steps; ++j) {
            infer::BatchEntry e{&s, &ids[cut + j], 1, true};
            e.extent = ids.size();
            model.forward(ctx, &e, 1);
            out.insert(out.end(), ctx.logits(0), ctx.logits(0) + VOCAB);
        }
    };
    std::vector<float> want, got;
    {
        infer::Sequence a = model.make_sequence();
        infer::BatchEntry p{&a, ids.data(), cut, false};
        p.extent = ids.size();
        model.forward(ctx, &p, 1);
        run(a, want);
        model.reset(a);
    }
    infer::Sequence a = model.make_sequence();
    infer::BatchEntry p{&a, ids.data(), cut, false};
    p.extent = ids.size();
    model.forward(ctx, &p, 1);
    require(model.keep(a), "a history kept inside a block");
    infer::HostHistory h;
    model.save_host(a, cut, h, std::numeric_limits<size_t>::max());
    require(h.length == cut && h.held == model.host_bytes(cut), "a copy kept inside a block holds its tail block");
    model.reset(a);
    infer::Sequence r = model.restore_host(h);
    require(model.checkpoint(r) == std::optional<size_t>(cut) && r.length() == cut, "a history restored inside a block keeps its length");
    run(r, got);
    require(got.size() == want.size() && !std::memcmp(got.data(), want.data(), want.size() * sizeof(float)), "a history restored inside a block decodes other bits than one never interrupted");
    model.reset(r);
    model.release_host(h);
}

// A hybrid history restored piece by piece over two CPU stages (Model::restore_into), each device's image copied run by run in pieces of 1 KiB, continues the prompt with the bits of the prompt read in one.
void split_restore_into() {
    const gguf::GGUFModel file = tiny([](gguf::GGUFModel& g) { set(g, "context_length", 512); });
    const infer::ModelWeights weights = infer::gguf_weights(file);
    infer::ModelOptions options;
    options.state_slots = options.checkpoint_slots = 1;
    std::vector<uint32_t> ids(200);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t((i * 7 + 3) % VOCAB);
    infer::Model fresh(weights, backend::make_cpu_backend(), options);
    const std::vector<float> want = fresh.prefill(ids);
    auto first = std::make_shared<backend::CpuBackend>(), second = std::make_shared<backend::CpuBackend>();
    first->set_threads(1);
    second->set_threads(1);
    infer::Placement placement;
    placement.mixer_device = placement.ffn_device = {0, 0, 1, 1};
    infer::Model model(weights, {first, second}, placement, options);
    infer::Sequence source = model.make_sequence();
    infer::ExecContext ctx;
    infer::BatchEntry head{&source, ids.data(), 128, false};
    head.keep = true;
    head.extent = ids.size();
    model.forward(ctx, &head, 1);
    infer::HostHistory host;
    model.save_host(source, 128, host, std::numeric_limits<size_t>::max());
    model.reset(source);
    infer::RestoreInto into = model.restore_into(128);
    require(!into.runs[0].empty() && !into.runs[1].empty(), "a restore over two stages gave a device no runs");
    copy_image(model, host, into, {first.get(), second.get()}, 1024);
    infer::BatchEntry tail{&into.seq, ids.data() + 128, ids.size() - 128, true};
    tail.extent = ids.size();
    model.forward(ctx, &tail, 1);
    require(!std::memcmp(ctx.logits(0), want.data(), VOCAB * sizeof(float)), "a hybrid history restored piece by piece over two stages differs from the prompt in one");
    model.reset(into.seq);
    model.release_host(host);
}

// States kept inside a prompt's pass on one CPU and over two CPU stages (check_kept_inside), and a prefill's kept state inside its one slice.
void kept_inside() {
    const gguf::GGUFModel file = tiny([](gguf::GGUFModel& g) { set(g, "context_length", 512); });
    const infer::ModelWeights weights = infer::gguf_weights(file);
    infer::ModelOptions options;
    options.state_slots = options.checkpoint_slots = 2;
    infer::Model one(weights, backend::make_cpu_backend(), options);
    check_kept_inside(one);
    infer::Placement placement;
    placement.mixer_device = placement.ffn_device = {0, 0, 1, 1};
    infer::Model two(weights, {backend::make_cpu_backend(), backend::make_cpu_backend()}, placement, options);
    check_kept_inside(two);
    std::vector<uint32_t> ids(200);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t((i * 7 + 3) % VOCAB);
    one.set_ubatch(256);
    one.prefill(ids, one.block_floor(150));
    require(one.prefill_slices() == 1, "a prefill that keeps a state inside the prompt reads it in " + std::to_string(one.prefill_slices()) + " slices, not one");
    infer::Sequence seq = one.make_sequence();
    one.prefill(seq, ids, one.block_floor(150));
    require(one.checkpoint(seq) == std::optional<size_t>(one.block_floor(150)), "a prefill keeps its state at the row asked for");
    one.reset(seq);
}

// Restore copies borrow their host buffers until retirement; a failed submit leaves its open copies pending too.
struct RestoreSubmitBackend : backend::CpuBackend {
    struct Copy { backend::Buffer* dst; size_t to; const backend::Buffer* src; size_t from, bytes; };
    struct Batch { backend::Ticket ticket; std::vector<Copy> copies; };
    std::vector<Copy> open;
    std::vector<Batch> submitted;
    backend::Ticket last = 0;
    bool defer = false, fail_submit = false;
    size_t drains = 0, failures = 0;
    void copy(backend::Buffer& dst, size_t to, const backend::Buffer& src, size_t from, size_t bytes) override {
        if (defer) open.push_back({&dst, to, &src, from, bytes});
        else backend::CpuBackend::copy(dst, to, src, from, bytes);
    }
    backend::Ticket submit() override {
        if (fail_submit) {
            fail_submit = false;
            ++failures;
            throw std::runtime_error("injected restore submission failure");
        }
        submitted.push_back({++last, std::move(open)});
        open.clear();
        return last;
    }
    void finish(std::vector<Copy>& copies) noexcept {
        for (const Copy& c : copies) backend::CpuBackend::copy(*c.dst, c.to, *c.src, c.from, c.bytes);
        copies.clear();
    }
    void wait(backend::Ticket ticket) noexcept override {
        for (Batch& batch : submitted) if (batch.ticket <= ticket) finish(batch.copies);
    }
    void sync() noexcept override {
        ++drains;
        wait(last);
        finish(open);
    }
    bool pending() const {
        if (!open.empty()) return true;
        for (const Batch& batch : submitted) if (!batch.copies.empty()) return true;
        return false;
    }
};

// A fork with a state whose submission fails retires the copies it recorded before its slot comes back, and syncs no device it never touched.
// Three devices, the mixers on the first two and every feed-forward part on the third, which holds no state; each fails its submission in turn.
void fork_submit_failure() {
    const gguf::GGUFModel file = tiny([](gguf::GGUFModel& g) { set(g, "context_length", 512); });
    const infer::ModelWeights weights = infer::gguf_weights(file);
    infer::ModelOptions options;
    options.state_slots = options.checkpoint_slots = 2;
    std::vector<uint32_t> ids(200);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t((i * 7 + 3) % VOCAB);
    for (size_t failing : {size_t(0), size_t(1)}) {
        std::vector<std::shared_ptr<RestoreSubmitBackend>> b;
        for (int k = 0; k < 3; ++k) {
            b.push_back(std::make_shared<RestoreSubmitBackend>());
            b.back()->set_threads(1);
        }
        infer::Placement placement;
        placement.mixer_device = {0, 0, 1, 1};
        placement.ffn_device = {2, 2, 2, 2};
        infer::Model model(weights, {b[0], b[1], b[2]}, placement, options);
        infer::Sequence source = model.make_sequence();
        infer::ExecContext ctx;
        infer::BatchEntry head{&source, ids.data(), 128, false};
        head.keep = true;
        head.extent = ids.size();
        model.forward(ctx, &head, 1);
        infer::HostHistory state;
        model.save_host(source, 128, state, std::numeric_limits<size_t>::max(), false);
        for (auto& d : b) d->defer = true;
        b[failing]->fail_submit = true;
        const size_t slots = model.checkpoints_free(), untouched = b[2]->drains;
        refuses("fork submission", "injected restore submission failure", [&] { model.fork(source, 128, state); });
        const bool drained = !b[0]->pending() && !b[1]->pending();
        if (!drained) for (auto& d : b) d->sync();
        require(drained, "a failed fork with a state did not retire the copies it recorded");
        require(b[2]->drains == untouched, "a failed fork with a state synced a device it never copied to");
        require(model.checkpoints_free() == slots, "a failed fork with a state kept its checkpoint slot");
        for (auto& d : b) d->defer = false;
        infer::Sequence f = model.fork(source, 128, state);
        require(f.length() == 128 && model.checkpoints_free() == slots - 1, "a fork with a state after a failed one did not take the slot back");
        model.reset(f);
        model.reset(source);
        model.release_host(state);
    }
}

void host_restore_submit_failure() {
    const gguf::GGUFModel file = tiny([](gguf::GGUFModel& g) { set(g, "context_length", 512); });
    const infer::ModelWeights weights = infer::gguf_weights(file);
    infer::ModelOptions options;
    options.state_slots = options.checkpoint_slots = 1;
    std::vector<uint32_t> ids(200);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t((i * 7 + 3) % VOCAB);
    infer::Model fresh(weights, backend::make_cpu_backend(), options);
    const std::vector<float> want = fresh.prefill(ids);
    for (size_t failing : {size_t(0), size_t(1)}) {
        auto first = std::make_shared<RestoreSubmitBackend>(), second = std::make_shared<RestoreSubmitBackend>();
        first->set_threads(1); second->set_threads(1);
        infer::Placement placement;
        placement.mixer_device = placement.ffn_device = {0, 0, 1, 1};
        infer::Model model(weights, {first, second}, placement, options);
        infer::Sequence source = model.make_sequence();
        infer::ExecContext ctx;
        infer::BatchEntry head{&source, ids.data(), 128, false};
        head.keep = true; head.extent = ids.size();
        model.forward(ctx, &head, 1);
        infer::HostHistory host;
        model.save_host(source, 128, host, std::numeric_limits<size_t>::max());
        model.reset(source);
        first->defer = second->defer = true;
        auto failed = failing ? second : first;
        failed->fail_submit = true;
        const backend::Ticket first_ticket = first->last;
        refuses("restore submission", "injected restore submission failure", [&] { model.restore_host(host); });
        const bool drained = !first->pending() && !second->pending();
        // Keep the borrowed slabs alive while cleaning up even when testing the broken implementation.
        if (!drained) { first->sync(); second->sync(); }
        require(drained, "a failed restore submission did not drain borrowed host copies before returning its slot");
        // The first device submits once either way: the restore's own submission, or the drain's of the copies it left open.
        require(failed->failures == 1 && first->last == first_ticket + 1, "restore did not fail at the intended device submission");
        require(model.checkpoints_free() == 1, "a failed restore submission kept its checkpoint slot");
        infer::Sequence restored = model.restore_host(host);
        require(restored.length() == 128 && model.checkpoints_free() == 0, "restore retry did not reuse the returned checkpoint slot");
        model.release_host(host);
        model.trim_host(0);
        require(!model.host_allocated() && !first->pending() && !second->pending(), "host slabs released before restore copies retired");
        first->defer = second->defer = false;
        infer::BatchEntry tail{&restored, ids.data() + 128, ids.size() - 128, true};
        tail.extent = ids.size();
        model.forward(ctx, &tail, 1);
        require(!std::memcmp(ctx.logits(0), want.data(), VOCAB * sizeof(float)), "restore retry continuation differs from a fresh prompt");
        model.reset(restored);
        require(model.checkpoints_free() == 1, "restore retry reset kept a checkpoint slot");
    }
}

// A state alone copied to host memory (Model::save_host without blocks) at a history's checkpoint at 128, which the history then replaces with one at 200.
// A fork at 128 with that state (Model::fork with a state) continues the prompt with the bits of the prompt read in one; a fork or restore the state cannot serve is refused and holds nothing.
void host_state_fork() {
    const gguf::GGUFModel m = tiny([](gguf::GGUFModel& g) { set(g, "context_length", 512); });
    const infer::ModelWeights w = infer::gguf_weights(m);
    std::vector<uint32_t> ids(200);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (uint32_t)((i * 7 + 3) % VOCAB);
    const std::vector<uint32_t> head(ids.begin(), ids.begin() + 128), tail(ids.begin() + 128, ids.end());
    std::vector<uint32_t> more(40);
    for (size_t i = 0; i < more.size(); ++i) more[i] = (uint32_t)((i * 5 + 1) % VOCAB);
    infer::ModelOptions options;
    options.state_slots = 2;
    options.checkpoint_slots = 2;
    infer::Model fresh(w, backend::make_cpu_backend(), options);
    const std::vector<float> want = fresh.prefill(ids);
    std::vector<uint32_t> longer = ids;
    longer.insert(longer.end(), more.begin(), more.end());
    infer::Model model(w, backend::make_cpu_backend(), options);
    infer::ExecContext ctx;
    std::vector<float> want_longer;
    {
        infer::Sequence b = model.make_sequence();
        infer::BatchEntry first{&b, ids.data(), ids.size(), false}, second{&b, more.data(), more.size(), true};
        first.extent = ids.size();
        second.extent = longer.size();
        model.forward(ctx, &first, 1);
        model.forward(ctx, &second, 1);
        want_longer.assign(ctx.logits(0), ctx.logits(0) + VOCAB);
        model.reset(b);
    }
    infer::Sequence a = model.make_sequence();
    infer::BatchEntry keep{&a, head.data(), head.size(), false};
    keep.keep = true;
    keep.extent = ids.size();
    model.forward(ctx, &keep, 1);
    infer::HostHistory st, whole;
    const size_t any = std::numeric_limits<size_t>::max();
    model.save_host(a, 128, st, any, false);
    model.save_host(a, 128, whole, any);
    require(!st.blocks && st.length == 128 && st.held == model.host_bytes(128, false) && st.held <= whole.held && st.bytes < whole.bytes && st.device_bytes.size() == 1 && st.device_bytes[0] == st.bytes,
            "a state alone in host memory holds other bytes");
    infer::BatchEntry rest{&a, tail.data(), tail.size(), false};
    rest.extent = ids.size();
    model.forward(ctx, &rest, 1);
    require(model.keep(a) && model.checkpoint(a) == std::optional<size_t>(200), "the history's state at 200 was not kept");
    refuses("a fork with a state at another length", "a state alone at its length", [&] { model.fork(a, 0, st); });
    refuses("a fork with a whole history's copy", "a state alone at its length", [&] { model.fork(a, 128, whole); });
    refuses("a restore of a state alone", "another layout", [&] { model.restore_host(st); });
    infer::Sequence other = model.make_sequence();
    infer::BatchEntry other_keep{&other, head.data(), head.size(), false};
    other_keep.keep = true;
    other_keep.extent = ids.size();
    model.forward(ctx, &other_keep, 1);
    require(model.checkpoints_free() == 0, "two checkpoints left a slot free");
    refuses("a fork with a state with every checkpoint slot held", "every checkpoint slot is held", [&] { model.fork(a, 128, st); });
    model.reset(other);
    infer::Sequence f = model.fork(a, 128, st);
    require(model.checkpoint(f) == std::optional<size_t>(128) && f.length() == 128, "a fork with a state's checkpoint");
    infer::BatchEntry both[] = {{&f, tail.data(), tail.size(), true}, {&a, more.data(), more.size(), true}};
    both[0].extent = ids.size();
    both[1].extent = longer.size();
    model.forward(ctx, both, 2);
    require(!std::memcmp(ctx.logits(0), want.data(), VOCAB * sizeof(float)), "a fork with a state from host memory differs from the prompt in one");
    require(!std::memcmp(ctx.logits(1), want_longer.data(), VOCAB * sizeof(float)), "the history beside its fork with a state differs from its prompt in one");
    // The state a whole copy holds after its blocks (Model::host_state_ranges) is the state alone, byte for byte, and its blocks are a range copy's (Model::save_host_blocks), which needs no checkpoint.
    {
        const size_t slab = (size_t)64 << 20;
        const auto bytes_of = [&](infer::HostHistory& from, const std::vector<infer::HostRange>& ranges) {
            model.wait_host(from);
            std::vector<uint8_t> out;
            for (const infer::HostRange& r : ranges)
                for (size_t at = r.offset; at < r.offset + r.bytes; ++at) out.push_back(((const uint8_t*)from.slabs[r.device][at / slab]->host_ptr())[at % slab]);
            return out;
        };
        infer::HostHistory blocks;
        model.save_host_blocks(f, 0, 128, blocks, std::numeric_limits<size_t>::max());
        require(bytes_of(whole, model.host_state_ranges(whole)) == bytes_of(st, model.host_state_ranges(st)), "a whole copy's state differs from the state alone");
        require(bytes_of(whole, model.host_ranges(whole, 0, 128)) == bytes_of(blocks, model.host_ranges(blocks, 0, 128)), "a whole copy's blocks differ from the blocks alone");
        require(blocks.bytes + st.bytes == whole.bytes, "blocks alone and a state alone are not a whole copy's bytes");
        model.release_host(blocks);
    }
    model.release_host(st);
    model.release_host(whole);
    model.reset(f);
    model.reset(a);
    require(model.checkpoints_free() == 2, "a fork with a state kept its checkpoint slot after its reset");
}

// A Qwen35 state layer's extra recurrent tail is part of its slot, footprint and host checkpoint, after the common GDN prefix.
struct TailProbe : backend::CpuBackend {
    TailProbe() { set_threads(1); }
    float output_tail = 17.0f;
    std::optional<float> expected_input_tail;
    size_t observed = 0;
    std::vector<size_t> strides;

    void gated_delta_rule(backend::Slice out, backend::CSlice qkv, backend::CSlice alpha, backend::CSlice b,
                          backend::CSlice a, backend::CSlice dt_bias, size_t layer,
                          const backend::StateView* views, size_t n_views, float decay_floor) override {
        for (size_t i = 0; i < n_views; ++i) {
            const backend::StateView& view = views[i];
            backend::StateStorage& storage = *view.storage;
            const size_t core = storage.shape().slot_floats();
            const size_t stride = storage.slot_floats(layer);
            if (strides.size() <= layer) strides.resize(layer + 1);
            if (strides[layer] && strides[layer] != stride)
                throw std::runtime_error("tail probe saw inconsistent per-layer state strides");
            strides[layer] = stride;
            if (stride == core) continue;
            if (stride != core + 7) throw std::runtime_error("tail probe saw an unexpected tail width");
            if (expected_input_tail) {
                std::vector<float> tail(7);
                read(storage.layer(layer), (view.src * stride + core) * sizeof(float), tail.data(), tail.size() * sizeof(float));
                if (!std::all_of(tail.begin(), tail.end(), [&](float value) { return value == *expected_input_tail; }))
                    throw std::runtime_error("a recurrent op did not read the restored host tail sentinel");
                ++observed;
            }
        }
        backend::CpuBackend::gated_delta_rule(out, qkv, alpha, b, a, dt_bias, layer, views, n_views, decay_floor);
        for (size_t i = 0; i < n_views; ++i) {
            const backend::StateView& view = views[i];
            backend::StateStorage& storage = *view.storage;
            const size_t core = storage.shape().slot_floats();
            const size_t stride = storage.slot_floats(layer);
            if (stride == core) continue;
            const std::vector<float> tail(7, output_tail);
            write(storage.layer(layer), (view.dst * stride + core) * sizeof(float), tail.data(), tail.size() * sizeof(float));
        }
    }
};

void per_layer_tail_history(bool split) {
    const gguf::GGUFModel m = tiny([](gguf::GGUFModel& g) { set(g, "context_length", 512); });
    const infer::ModelWeights weights = infer::gguf_weights(m);
    infer::ModelPlan plan = infer::plan_model(weights);
    require(plan.layers[0].cache == infer::Cache::state && plan.layers[2].cache == infer::Cache::state,
            "the tiny plan has its expected two recurrent layers");
    plan.layers[0].state_tail = 7;
    plan.layers[2].state_tail = 0;
    infer::ModelOptions options;
    options.state_slots = 2;
    options.checkpoint_slots = 2;
    const infer::Footprint fp = infer::footprint(weights, plan, options);
    const size_t core_floats = plan.state.slot_floats();
    const size_t core_bytes = core_floats * sizeof(float);
    const size_t footprint_slots = options.state_slots + options.checkpoint_slots + options.mark_slots;
    require(fp.cache.size() == 4 && fp.cache[0] == footprint_slots * (core_bytes + 7 * sizeof(float)) &&
            fp.cache[2] == footprint_slots * core_bytes,
            "the footprint charges the added tail to its layer only");
    auto probe = std::make_shared<TailProbe>();
    std::vector<backend::BackendPtr> backends{probe};
    infer::Placement placement;
    if (split) {
        auto second = backend::make_cpu_backend();
        second->set_threads(1);
        backends.push_back(std::move(second));
        placement.mixer_device = placement.ffn_device = {0, 0, 1, 1};
        placement.output_device = 1;
    }
    infer::Model model(weights, std::move(plan), std::move(backends), placement, options);
    std::vector<uint32_t> ids(129);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (uint32_t)((i * 7 + 3) % VOCAB);
    const std::vector<uint32_t> head(ids.begin(), ids.begin() + 128);
    const std::vector<uint32_t> next(ids.begin() + 128, ids.end());
    infer::Sequence sequence = model.make_sequence();
    infer::ExecContext context;
    infer::BatchEntry first{&sequence, head.data(), head.size(), true};
    first.keep = true;
    first.extent = 128;
    model.forward(context, &first, 1);
    require(model.checkpoint(sequence) == std::optional<size_t>(128), "the mixed-tail state checkpoint");
    require(probe->strides.size() == (split ? 1u : 2u) && probe->strides[0] == core_floats + 7 && (split || probe->strides[1] == core_floats),
            "runtime allocation gives only the selected recurrent layer an extra tail");

    const size_t expected_state_bytes = 2 * core_bytes + 7 * sizeof(float);
    auto check_host_tail = [&](infer::HostHistory& history, bool has_blocks) {
        model.wait_host(history);
        const auto ranges = model.host_state_ranges(history);
        const size_t bytes = std::accumulate(ranges.begin(), ranges.end(), size_t(0),
                                             [](size_t n, const infer::HostRange& r) { return n + r.bytes; });
        require(ranges.size() == (split ? 2u : 1u) && bytes == expected_state_bytes,
                "host state ranges omit or miscount the per-layer tail");
        const size_t slab_bytes = size_t(64) << 20;
        const size_t at = ranges[0].offset + core_bytes;
        const void* slab = history.slabs[ranges[0].device][at / slab_bytes]->host_ptr();
        float sentinel = 0.0f;
        std::memcpy(&sentinel, (const uint8_t*)slab + at % slab_bytes, sizeof(sentinel));
        require(sentinel == 17.0f, has_blocks ? "full history did not preserve its state tail" : "state-only history did not preserve its tail");
    };

    infer::HostHistory full;
    model.save_host(sequence, 128, full, std::numeric_limits<size_t>::max());
    check_host_tail(full, true);
    probe->output_tail = 23.0f;
    infer::BatchEntry advance{&sequence, next.data(), next.size(), true};
    advance.extent = 129;
    model.forward(context, &advance, 1);
    infer::Sequence restored = model.restore_host(full);
    probe->expected_input_tail = 17.0f;
    probe->observed = 0;
    probe->output_tail = 29.0f;
    infer::BatchEntry restored_next{&restored, next.data(), next.size(), true};
    restored_next.extent = 129;
    model.forward(context, &restored_next, 1);
    require(probe->observed > 0, "full-history restore never read the state tail");
    model.reset(restored);
    model.release_host(full);
    model.reset(sequence);

    probe->expected_input_tail.reset();
    probe->output_tail = 17.0f;
    infer::Sequence state_source = model.make_sequence();
    infer::BatchEntry source_first{&state_source, head.data(), head.size(), true};
    source_first.keep = true;
    source_first.extent = 128;
    model.forward(context, &source_first, 1);
    infer::HostHistory only_state;
    model.save_host(state_source, 128, only_state, std::numeric_limits<size_t>::max(), false);
    check_host_tail(only_state, false);
    probe->output_tail = 31.0f;
    infer::BatchEntry source_next{&state_source, next.data(), next.size(), true};
    source_next.extent = 129;
    model.forward(context, &source_next, 1);
    probe->expected_input_tail = 17.0f;
    probe->observed = 0;
    probe->output_tail = 37.0f;
    infer::Sequence fork = model.fork(state_source, 128, only_state);
    infer::BatchEntry fork_next{&fork, next.data(), next.size(), true};
    fork_next.extent = 129;
    model.forward(context, &fork_next, 1);
    require(probe->observed > 0, "state-only fork never read the copied tail");
    model.reset(fork);
    model.reset(state_source);
    model.release_host(only_state);
}

// A device reporting `room` bytes free that keeps copies of what it adopts, so the fit charges it its layers' weights; its first `rise_after` reads report `early` bytes, as a card still taking back an ended process's memory does.
// With `device` it says it is not the CPU, as a card does.
struct SizedRoom : backend::CpuBackend {
    size_t room = 0, early = 1;
    mutable int rise_after = 0, reads = 0;
    bool device = false;
    std::optional<size_t> memory_available() const override { return ++reads, rise_after-- > 0 ? early : room; }
    bool reads_in_place() const override { return false; }
    bool is_cpu() const override { return !device; }
    bool memory_is_host() const override { return !device; }
};

// The automatic checkpoint count is tried through the fit itself (infer::fitted_kv): a device with room for its live states only gets no checkpoint slot, roomy ones get the slots asked for, and counts whose sum a size cannot hold are refused.
void checkpoint_fit() {
    const gguf::GGUFModel m = tiny([](gguf::GGUFModel& g) { set(g, "context_length", 512); });
    const infer::ModelWeights w = infer::gguf_weights(m);
    const infer::ModelPlan plan = infer::plan_model(w);
    const auto devices = [](size_t first) {
        auto a = std::make_shared<SizedRoom>(), b = std::make_shared<SizedRoom>();
        a->room = first;
        b->room = size_t(1) << 30;
        return std::vector<backend::BackendPtr>{a, b};
    };
    infer::PlacementRequest request;
    request.names = {"device 0", "device 1"};
    request.shares = {1, 3};
    request.fit_checkpoints = true;
    infer::ModelOptions options;
    options.state_slots = 2;
    options.checkpoint_slots = 4;
    // At three of the four blocks, where the fit tries the checkpoints: the tables shrink with the budget, so the least room for the whole budget may hold a checkpoint there.
    const auto holds = [&](size_t room, size_t kept) {
        infer::ModelOptions o = options;
        o.checkpoint_slots = kept;
        o.kv_tokens = 384;
        try {
            infer::split_layers(infer::footprint(w, plan, o), infer::budgets_for(devices(room), request.names), infer::kDefaultUbatch, request.shares,
                                core::host_memory_available());
            return true;
        } catch (const std::runtime_error&) {
            return false;
        }
    };
    size_t lo = 1, hi = size_t(1) << 30;
    while (hi - lo > 1) {
        const size_t mid = lo + (hi - lo) / 2;
        (holds(mid, 0) ? hi : lo) = mid;
    }
    require(!holds(hi, 1), "the first device holds a checkpoint more at the least room it needs without one");
    // The KV tokens the checkpoints took (PlacedModel::checkpoint_kv_tokens) are none where they took none or the budget stays whole.
    const infer::PlacedModel none = infer::place_model(w, devices(hi), request, options);
    require(none.model->checkpoint_slots() == 0 && none.checkpoint_kv_tokens == 0 && none.model->kv_tokens_total() == 384, "a checkpoint count the first device cannot hold was taken");
    const infer::PlacedModel roomy = infer::place_model(w, devices(size_t(1) << 30), request, options);
    require(roomy.model->checkpoint_slots() == 4 && roomy.checkpoint_kv_tokens == 0, "roomy devices did not take the checkpoint slots asked for");
    // On one device with room for the whole budget and no more, the checkpoints take at most a quarter of it in whole blocks of 128: four slots leave 384 of 512 tokens, none are taken of 384, and an oversized count ends with one that fits.
    infer::PlacementRequest one = request;
    one.names = {"device 0"};
    one.shares.clear();
    const auto alone = [&](size_t room) {
        auto d = std::make_shared<SizedRoom>();
        d->room = room;
        return std::vector<backend::BackendPtr>{d};
    };
    for (const size_t context : {size_t(512), size_t(384)}) {
        const gguf::GGUFModel mc = tiny([&](gguf::GGUFModel& g) { set(g, "context_length", context); });
        const infer::ModelWeights wc = infer::gguf_weights(mc);
        const infer::ModelPlan pc = infer::plan_model(wc);
        const auto whole = [&](size_t room) {
            infer::ModelOptions o = options;
            o.checkpoint_slots = 0;
            try {
                infer::split_layers(infer::footprint(wc, pc, o), infer::budgets_for(alone(room), one.names), infer::kDefaultUbatch, {},
                                    core::host_memory_available());
                return true;
            } catch (const std::runtime_error&) {
                return false;
            }
        };
        lo = 1, hi = size_t(1) << 30;
        while (hi - lo > 1) {
            const size_t mid = lo + (hi - lo) / 2;
            (whole(mid) ? hi : lo) = mid;
        }
        const infer::PlacedModel placed = infer::place_model(wc, alone(hi), one, options);
        const auto& tight = placed.model;
        const size_t want_slots = context == 512 ? 4 : 0, want_tokens = 384;
        require(tight->checkpoint_slots() == want_slots && tight->kv_tokens_total() == want_tokens && placed.checkpoint_kv_tokens == context - want_tokens,
                "a device holding the whole " + std::to_string(context) + "-token budget and no more took " + std::to_string(tight->checkpoint_slots()) +
                    " checkpoint slots beside " + std::to_string(tight->kv_tokens_total()) + " KV tokens");
        if (context == 512) {
            infer::ModelOptions most = options;
            most.checkpoint_slots = std::numeric_limits<size_t>::max();
            const infer::PlacedModel placed_all = infer::place_model(wc, alone(hi), one, most);
            const auto& all = placed_all.model;
            require(all->checkpoint_slots() >= 4 && all->checkpoint_slots() < 1000 && all->kv_tokens_total() == 384 && placed_all.checkpoint_kv_tokens == 128,
                    "asked for as many checkpoints as a size holds, the fit took " + std::to_string(all->checkpoint_slots()) + " beside " +
                        std::to_string(all->kv_tokens_total()) + " KV tokens");
        }
    }
    // Marks past the first take only the room the budget leaves (PlacementRequest::fit_marks): of six asked for, one, three or all six by the device's room, the 512-token budget whole each time; one mark more than the device holds is not taken.
    {
        infer::PlacementRequest marked = one;
        marked.fit_checkpoints = false;
        marked.fit_marks = true;
        infer::ModelOptions mo = options;
        mo.checkpoint_slots = 0;
        mo.mark_slots = 6;
        mo.mark_rows = 4;
        const auto least = [&](size_t marks) {
            infer::ModelOptions o = mo;
            o.mark_slots = marks;
            const auto holds = [&](size_t room) {
                try {
                    infer::split_layers(infer::footprint(w, plan, o), infer::budgets_for(alone(room), one.names), infer::kDefaultUbatch, {},
                                        core::host_memory_available());
                    return true;
                } catch (const std::runtime_error&) {
                    return false;
                }
            };
            size_t l = 1, h = size_t(1) << 30;
            while (h - l > 1) {
                const size_t mid = l + (h - l) / 2;
                (holds(mid) ? h : l) = mid;
            }
            return h;
        };
        for (const auto& [room, want] : {std::pair<size_t, size_t>{least(1), 1}, {least(3), 3}, {least(4) - 1, 3}, {size_t(1) << 30, 6}}) {
            const infer::PlacedModel placed = infer::place_model(w, alone(room), marked, mo);
            require(placed.model->mark_slots() == want && placed.model->kv_tokens_total() == 512,
                    "a device of " + std::to_string(room) + " bytes took " + std::to_string(placed.model->mark_slots()) + " mark slots beside " +
                        std::to_string(placed.model->kv_tokens_total()) + " KV tokens, where " + std::to_string(want) + " fit beside the whole budget");
        }
    }
    // A device whose free memory is still coming back when the fit first reads it, as a server restarted on the card its predecessor held finds it, gets the whole budget and the checkpoints asked for once the memory has settled.
    {
        auto d = std::make_shared<SizedRoom>();
        d->room = size_t(1) << 30;
        d->rise_after = 2;
        d->device = true;
        const infer::PlacedModel placed_settled = infer::place_model(w, std::vector<backend::BackendPtr>{d}, one, options);
        const auto& settled = placed_settled.model;
        require(settled->checkpoint_slots() == 4 && settled->kv_tokens_total() == 512 && placed_settled.checkpoint_kv_tokens == 0,
                "a device whose memory settled after the first reads took " + std::to_string(settled->checkpoint_slots()) + " checkpoint slots beside " +
                    std::to_string(settled->kv_tokens_total()) + " KV tokens");
    }
    // A device whose free memory first holds the whole budget alone, as a card still taking back an ended process's memory may: the fit waits for that memory and then takes the budget with every checkpoint and mark asked for.
    {
        // A card, not the CPU, since the fit waits only for a device's memory; its first two reads give `early` bytes.
        const auto late = [](size_t early, size_t room = size_t(1) << 30) {
            auto d = std::make_shared<SizedRoom>();
            d->room = room;
            d->early = early;
            d->rise_after = 2;
            d->device = true;
            return std::vector<backend::BackendPtr>{d};
        };
        const auto least = [&](const infer::ModelOptions& o) {
            const auto holds = [&](size_t room) {
                try {
                    infer::split_layers(infer::footprint(w, plan, o), infer::budgets_for(late(room, room), one.names), infer::kDefaultUbatch, {},
                                        core::host_memory_available());
                    return true;
                } catch (const std::runtime_error&) {
                    return false;
                }
            };
            size_t l = 1, h = size_t(1) << 30;
            while (h - l > 1) {
                const size_t mid = l + (h - l) / 2;
                (holds(mid) ? h : l) = mid;
            }
            return h;
        };
        infer::ModelOptions bare = options;
        bare.checkpoint_slots = 0;
        const infer::PlacedModel kept = infer::place_model(w, late(least(bare)), one, options);
        require(kept.model->checkpoint_slots() == 4 && kept.model->kv_tokens_total() == 512 && kept.checkpoint_kv_tokens == 0,
                "a device whose memory first held the budget alone took " + std::to_string(kept.model->checkpoint_slots()) + " checkpoint slots beside " +
                    std::to_string(kept.model->kv_tokens_total()) + " KV tokens once it had settled");
        infer::PlacementRequest marked = one;
        marked.fit_checkpoints = false;
        marked.fit_marks = true;
        infer::ModelOptions mo = bare;
        mo.mark_slots = 6;
        mo.mark_rows = 4;
        infer::ModelOptions first = mo;
        first.mark_slots = 1;
        const infer::PlacedModel marks = infer::place_model(w, late(least(first)), marked, mo);
        require(marks.model->mark_slots() == 6 && marks.model->kv_tokens_total() == 512,
                "a device whose memory first held the budget and one mark took " + std::to_string(marks.model->mark_slots()) + " mark slots beside " +
                    std::to_string(marks.model->kv_tokens_total()) + " KV tokens once it had settled");
    }
    // Two cards fitted to their free memory, the first's coming back some two seconds after the fit first reads it, as when a split server restarts: the plan, KV budget and checkpoints are those of idle cards.
    {
        const auto cards = [](int rise) {
            auto a = std::make_shared<SizedRoom>(), b = std::make_shared<SizedRoom>();
            a->room = b->room = size_t(1) << 30;
            a->device = b->device = true;
            a->rise_after = rise;
            return std::vector<backend::BackendPtr>{a, b};
        };
        infer::PlacementRequest fitted = request;
        fitted.shares.clear();
        const std::vector<backend::BackendPtr> idle_cards = cards(0);
        const infer::PlacedModel idle = infer::place_model(w, idle_cards, fitted, options);
        const infer::PlacedModel late = infer::place_model(w, cards(8), fitted, options);
        require(late.plan == idle.plan && late.model->checkpoint_slots() == idle.model->checkpoint_slots() &&
                    late.model->kv_tokens_total() == idle.model->kv_tokens_total(),
                "a split whose first card's memory came back late was placed as\n" + late.plan + "where idle cards give\n" + idle.plan);
        // Idle cards that hold the whole request are read a few times, not until their memory has stayed level: their plan is the one unbounded memory gives.
        const int idle_reads = static_cast<const SizedRoom&>(*idle_cards[0]).reads;
        require(idle_reads < infer::kSettleQuiet, "idle cards were read " + std::to_string(idle_reads) + " times, as if their memory had to settle");
        // A first card whose early reading holds the request only by giving layers to the second still waits for its memory, then takes the idle cards' plan.
        infer::ModelOptions placed = options;
        placed.kv_tokens = idle.model->kv_tokens_total();
        placed.checkpoint_slots = idle.model->checkpoint_slots();
        const auto first_count = [&](size_t first) {
            const std::vector<backend::BackendPtr> two = cards(0);
            static_cast<SizedRoom&>(*two[0]).room = first;
            try {
                return infer::split_layers(infer::footprint(w, plan, placed), infer::budgets_for(two, fitted.names), infer::kDefaultUbatch, {}, core::host_memory_available())
                    .stages[0]
                    .count;
            } catch (const std::runtime_error&) {
                return -1;
            }
        };
        const int balanced = first_count(size_t(1) << 30);
        size_t early = size_t(1) << 30;
        while (early > 1 && first_count(early) == balanced) early /= 2;
        require(first_count(early) >= 0, "no reading of the first card holds fewer layers than idle cards give it while the second holds the rest");
        const std::vector<backend::BackendPtr> short_first = cards(2);
        static_cast<SizedRoom&>(*short_first[0]).early = early;
        const infer::PlacedModel waited = infer::place_model(w, short_first, fitted, options);
        const int waited_reads = static_cast<const SizedRoom&>(*short_first[0]).reads;
        require(waited.plan == idle.plan && waited_reads > infer::kSettleQuiet,
                "a first card reading " + std::to_string(early) + " bytes at first was read " + std::to_string(waited_reads) + " times and placed as\n" + waited.plan +
                    "where idle cards give\n" + idle.plan);
    }
    infer::ModelOptions wrapped;
    wrapped.state_slots = std::numeric_limits<size_t>::max();
    wrapped.checkpoint_slots = 2;
    refuses("state slots past a size", "size overflows", [&] { infer::Model model(w, backend::make_cpu_backend(), wrapped); });
}

// Runs a pass through every stage of a context reserved for passes and returns its first logits row, or nothing when it wants none.
std::vector<float> run_pass(infer::Model& model, infer::ExecContext& ctx, const infer::BatchEntry* entries, size_t n) {
    model.begin_pass(ctx, 0, entries, n, 0);
    for (size_t s = 0; s < model.stage_count(); ++s) model.run_pass_stage(ctx, 0, s);
    std::vector<float> out;
    if (entries[0].want_logits) out.assign(model.pass_logits(ctx, 0, 0), model.pass_logits(ctx, 0, 0) + VOCAB);
    model.end_pass(ctx, 0);
    return out;
}

// A hybrid prompt's pass stopped between any two layers of its first stage is read again to the same logits, on one device and on a layer split, from row 0 and from a kept state.
void stopped_and_read_again() {
    // A CPU whose stages are recorded a layer a call, as a device's are.
    struct Card : backend::CpuBackend {
        bool is_cpu() const override { return false; }
    };
    const gguf::GGUFModel file = tiny([](gguf::GGUFModel& g) { set(g, "context_length", 512); });
    const infer::ModelWeights weights = infer::gguf_weights(file);
    infer::ModelOptions options;
    options.state_slots = options.checkpoint_slots = 1;
    std::vector<uint32_t> ids(200);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t((i * 7 + 3) % VOCAB);
    for (const bool split : {false, true})
        for (const size_t at : {size_t(0), size_t(128)}) {
            std::vector<backend::BackendPtr> cpus{std::make_shared<Card>()};
            if (split) cpus.push_back(std::make_shared<Card>());
            infer::Placement placement;
            placement.mixer_device = placement.ffn_device = split ? std::vector<int>{0, 0, 1, 1} : std::vector<int>{0, 0, 0, 0};
            infer::Model model(weights, cpus, placement, options);
            stopped_between_layers(model, ids, at, std::string("a hybrid prompt from row ") + std::to_string(at) + (split ? " on a layer split" : ""));
        }
}

// A refused pass takes no state slot: a fresh sequence in a pass refused for its rows, its logits rows, a sequence listed twice or too few slots for all its fresh sequences leaves every slot it did not hold free for the next pass.
// A sequence with a history keeps its slot and its state through a refused pass and continues with the bytes of one never refused.
void refused_passes_take_no_slot() {
    const gguf::GGUFModel m = tiny();
    const infer::ModelWeights w = infer::gguf_weights(m);
    const uint32_t ids[] = {3, 1, 4, 1, 5};
    infer::ModelOptions options;
    options.kv_tokens = 3 * 128;
    {
        options.state_slots = 1;
        infer::Model model(w, backend::make_cpu_backend(), options);
        infer::Sequence a = model.make_sequence(), b = model.make_sequence();
        infer::ExecContext ctx;
        model.reserve_passes(ctx, 1, 2, 1);
        const infer::BatchEntry retry{&b, ids, 1, true};
        const infer::BatchEntry rows{&a, ids, 3, true};
        refuses("a pass of more rows than reserved", "a pass beyond the rows or logits rows reserve_passes reserved", [&] { model.begin_pass(ctx, 0, &rows, 1, 0); });
        run_pass(model, ctx, &retry, 1);
        model.reset(b);
        const infer::BatchEntry logits{&a, ids, 2, true, true};
        refuses("a pass of more logits rows than reserved", "a pass beyond the rows or logits rows reserve_passes reserved", [&] { model.begin_pass(ctx, 0, &logits, 1, 0); });
        run_pass(model, ctx, &retry, 1);
        model.reset(b);
        const infer::BatchEntry twice[] = {{&a, ids, 1, false}, {&a, ids + 1, 1, true}};
        refuses("a sequence listed twice in a pass", "a sequence listed twice in a pass", [&] { model.begin_pass(ctx, 0, twice, 2, 0); });
        run_pass(model, ctx, &retry, 1);
        model.reset(b);
        infer::ExecContext whole;
        refuses("a sequence listed twice in a forward", "a sequence listed twice in a pass", [&] { model.forward(whole, twice, 2); });
        model.forward(whole, &retry, 1);
        model.reset(b);
    }
    options.state_slots = 2;
    infer::Model model(w, backend::make_cpu_backend(), options);
    infer::Model reference(w, backend::make_cpu_backend(), options);
    reference.prefill({ids, ids + 2});
    const std::vector<float> want = step_row(reference, (int)ids[2]);
    infer::Sequence h = model.make_sequence(), a = model.make_sequence(), b = model.make_sequence();
    infer::ExecContext ctx;
    model.reserve_passes(ctx, 1, 3, 3);
    const infer::BatchEntry history{&h, ids, 2, false};
    run_pass(model, ctx, &history, 1);
    // One slot is left for two fresh sequences, so the pass is refused whichever of them comes first, and the history keeps its slot through it.
    const infer::BatchEntry short_of_slots[] = {{&h, ids + 2, 1, true}, {&a, ids, 1, true}, {&b, ids, 1, true}};
    refuses("two fresh sequences and one slot", "every recurrent state slot is held", [&] { model.begin_pass(ctx, 0, short_of_slots, 3, 0); });
    const infer::BatchEntry too_long[] = {{&h, ids + 2, 1, true}, {&a, ids, 3, true}};
    refuses("a history beside a pass of more rows than reserved", "a pass beyond the rows or logits rows reserve_passes reserved", [&] { model.begin_pass(ctx, 0, too_long, 2, 0); });
    require(h.length() == 2 && a.length() == 0 && b.length() == 0, "a refused pass changed a history");
    const infer::BatchEntry fresh{&b, ids, 2, true};
    run_pass(model, ctx, &fresh, 1);
    const infer::BatchEntry next{&h, ids + 2, 1, true};
    require(same(run_pass(model, ctx, &next, 1), want), "a history differs after the passes refused beside it");
    const infer::BatchEntry none_left{&a, ids, 1, true};
    refuses("a third sequence on two slots", "every recurrent state slot is held", [&] { model.begin_pass(ctx, 0, &none_left, 1, 0); });
    model.reset(b);
    run_pass(model, ctx, &none_left, 1);
    model.reset(a);
    model.reset(h);
}

// A pass accepted by every check whose planning then fails to allocate takes no slot either: each allocation of begin_pass fails in turn, on a model of one slot with a fresh reservation, and a valid pass of another fresh sequence must follow.
void failed_admission_takes_no_slot() {
    const gguf::GGUFModel m = tiny();
    const infer::ModelWeights w = infer::gguf_weights(m);
    const uint32_t ids[] = {3, 1, 4};
    infer::ModelOptions options;
    options.kv_tokens = 2 * 128;
    options.state_slots = 1;
    size_t failed = 0;
    for (size_t k = 1;; ++k) {
        infer::Model model(w, backend::make_cpu_backend(), options);
        infer::Sequence a = model.make_sequence(), b = model.make_sequence();
        infer::ExecContext ctx;
        model.reserve_passes(ctx, 1, 3, 1);
        const infer::BatchEntry entry{&a, ids, 3, true};
        bool threw = false;
        fail_allocation = k;
        try {
            model.begin_pass(ctx, 0, &entry, 1, 0);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        fail_allocation = 0;
        if (!threw) {
            model.abort_pass(ctx, 0);
            break;
        }
        ++failed;
        require(a.length() == 0, "a pass whose planning failed changed a history");
        const infer::BatchEntry retry{&b, ids, 1, true};
        run_pass(model, ctx, &retry, 1);
        model.reset(b);
    }
    require(failed > 0, "begin_pass allocated nothing on a fresh reservation");
}

// A mark's holds are returned once, whatever becomes of its sequence: a marked sequence destroyed or moved leaves the one live slot and one mark for the next, and a mark whose allocations fail in turn changes nothing.
void marks() {
    // The weights are read in place, so the file outlives the model.
    const gguf::GGUFModel file = tiny();
    const infer::ModelWeights w = infer::gguf_weights(file);
    const uint32_t ids[] = {3, 1, 4, 1, 5};
    infer::ModelOptions options;
    options.state_slots = 1;
    options.mark_slots = 1;
    options.mark_rows = 4;
    infer::Model model(w, backend::make_cpu_backend(), options);
    infer::ExecContext ctx;
    const auto pass = [&](infer::Sequence& s, size_t n) {
        const infer::BatchEntry e{&s, ids, n, true};
        model.forward(ctx, &e, 1);
    };
    {
        infer::Sequence fresh = model.make_sequence();
        require(model.mark(fresh), "a fresh sequence's mark was refused");
    }
    {
        infer::Sequence live = model.make_sequence();
        pass(live, 3);
        require(model.mark(live), "the mark of a sequence holding the live slot was refused");
    }
    infer::Sequence a = model.make_sequence();
    pass(a, 3);
    require(model.mark(a), "a destroyed sequence kept its mark or the live slot");
    pass(a, 2);
    infer::Sequence b(std::move(a));
    model.reset(a);
    require(model.retract(b, 4) == 4, "a mark moved by construction did not reach its length");
    require(model.mark(b), "a mark was not returned by the retract after a move");
    infer::Sequence c = model.make_sequence();
    c = std::move(b);
    model.reset(b);
    pass(c, 1);
    require(model.retract(c, 4) == 4, "a mark moved by assignment did not reach the mark");
    // A marked sequence assigned over returns its mark, so another sequence takes it.
    require(model.mark(c), "a mark after a retract to the mark was refused");
    c = model.make_sequence();
    infer::Sequence after = model.make_sequence();
    require(model.mark(after), "a sequence assigned over kept its mark");
    model.reset(after);
    model.reset(c);
    // Each allocation of a mark failed in turn: nothing taken or changed, so the history steps and is marked afterwards.
    size_t failed = 0;
    for (size_t k = 1;; ++k) {
        infer::Sequence s = model.make_sequence();
        pass(s, 3);
        bool threw = false, marked = false;
        fail_allocation = k;
        try {
            marked = model.mark(s);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        fail_allocation = 0;
        if (!threw) {
            require(marked && model.retract(s, 3) == 3, "a mark after failed allocations was refused");
            break;
        }
        ++failed;
        require(s.length() == 3, "a mark whose allocation failed changed the history");
        pass(s, 1);
        require(model.mark(s), "a mark whose allocation failed kept a hold");
        model.reset(s);
    }
    require(failed > 0, "a mark allocated nothing");
}

// Drafting never lowers a given budget the devices hold whole (docs/SPECULATIVE.md, section 3): it is refused by its text beside one that leaves no room, and a budget nobody gave is cut for it instead.
// An automatic checkpoint slot gives way to the drafter and a mark a byte short of the budget, and a checkpoint asked for by number does not, so that placement is refused; over two devices roomy ones give the fit without drafts.
void drafting_fit() {
    const gguf::GGUFModel m = tiny_mtp();
    const infer::ModelWeights w = infer::gguf_weights(m);
    infer::PlacementRequest request;
    request.names = {"device 0"};
    request.fit_marks = request.drafter = true;
    infer::ModelOptions options;
    options.state_slots = 2;
    options.mark_slots = 4;
    options.mark_rows = 4;
    const auto alone = [](size_t room) {
        auto d = std::make_shared<SizedRoom>();
        d->room = room;
        return std::vector<backend::BackendPtr>{d};
    };
    // The least room that holds the model with the budget and `kept` checkpoints, with the drafter and `marks` marks beside it or with neither.
    const auto least = [&](bool drafter, size_t marks, size_t kept = 0) {
        const infer::ModelPlan plan = infer::plan_model(w, drafter);
        infer::ModelOptions o = options;
        o.mark_slots = marks;
        o.checkpoint_slots = kept;
        const auto holds = [&](size_t room) {
            try {
                infer::split_layers(infer::footprint(w, plan, o), infer::budgets_for(alone(room), request.names), infer::kDefaultUbatch, {},
                                    core::host_memory_available());
                return true;
            } catch (const std::runtime_error&) {
                return false;
            }
        };
        size_t l = 1, h = size_t(1) << 30;
        while (h - l > 1) {
            const size_t mid = l + (h - l) / 2;
            (holds(mid) ? h : l) = mid;
        }
        return h;
    };
    const size_t bare = least(false, 0);
    refuses("the drafter beside a budget that fills the device", "drafting does not fit beside the model and 0 state checkpoints even at one KV block of 128 tokens",
            [&] { infer::place_model(w, alone(bare), request, options); });
    infer::PlacementRequest lookup = request;
    lookup.drafter = false;
    infer::ModelOptions given = options;
    given.kv_tokens = 512;
    refuses("a mark beside a budget that fills the device", "drafting needs room beyond the KV budget of 512 tokens",
            [&] { infer::place_model(w, alone(bare), lookup, given); });
    const infer::PlacedModel marked = infer::place_model(w, alone(bare), lookup, options);
    require(marked.model->kv_tokens_total() == 384 && marked.model->mark_slots() >= 1,
            "beside a mark the default budget was " + std::to_string(marked.model->kv_tokens_total()) + " KV tokens with " + std::to_string(marked.model->mark_slots()) + " marks");
    // One byte short of the context beside the drafter and a mark, the default gives up one block of 128 tokens, and the same 512 given by number are refused.
    const size_t tight = least(true, 1) - 1;
    refuses("the drafter one byte short of a given budget", "drafting needs room beyond the KV budget of 512 tokens", [&] { infer::place_model(w, alone(tight), request, given); });
    const infer::PlacedModel shorter = infer::place_model(w, alone(tight), request, options);
    require(shorter.model->kv_tokens_total() == 384 && shorter.model->mark_slots() >= 1 && !shorter.checkpoint_kv_tokens,
            "the default budget one byte short of the drafter's room was " + std::to_string(shorter.model->kv_tokens_total()) + " KV tokens, " + std::to_string(shorter.checkpoint_kv_tokens) +
                " of them counted as the checkpoints'");
    // Automatic checkpoints that gave way without saving the context take their share of the cut budget.
    infer::PlacementRequest keeping = request;
    keeping.fit_checkpoints = true;
    infer::ModelOptions keeps = options;
    keeps.checkpoint_slots = 1;
    const infer::PlacedModel held = infer::place_model(w, alone(tight), keeping, keeps);
    require(held.model->kv_tokens_total() == 384 && held.model->checkpoint_slots() == 1 && held.model->mark_slots() >= 1,
            "the default budget cut for the drafter held " + std::to_string(held.model->kv_tokens_total()) + " KV tokens and " + std::to_string(held.model->checkpoint_slots()) + " checkpoints");
    // Histories the request names are held whole, so the budget they set is not cut.
    infer::PlacementRequest whole = request;
    whole.histories = 1;
    whole.history_tokens = 512;
    refuses("the drafter one byte short of a history the request names", "drafting needs room beyond the KV budget of 512 tokens", [&] { infer::place_model(w, alone(tight), whole, options); });
    const infer::PlacedModel placed = infer::place_model(w, alone(least(true, 1)), request, options);
    require(placed.model->kv_tokens_total() == 512 && placed.model->mark_slots() == 1,
            "with room for the drafter and a mark beside the budget the fit took " + std::to_string(placed.model->kv_tokens_total()) + " KV tokens and " +
                std::to_string(placed.model->mark_slots()) + " marks");

    infer::PlacementRequest automatic = request;
    automatic.fit_checkpoints = true;
    infer::ModelOptions one = options;
    one.checkpoint_slots = 1;
    infer::ModelOptions one_given = one;
    one_given.kv_tokens = 512;
    const size_t short_of = least(true, 1, 1) - 1;
    infer::PlacementRequest plain = automatic;
    plain.drafter = false;
    infer::ModelOptions bare_options = one;
    bare_options.mark_slots = 0;
    const infer::PlacedModel without = infer::place_model(w, alone(short_of), plain, bare_options);
    require(without.model->kv_tokens_total() == 512 && without.model->checkpoint_slots() == 1, "the fit without drafts lost its budget or its checkpoint");
    const infer::PlacedModel gave = infer::place_model(w, alone(short_of), automatic, one);
    require(gave.model->kv_tokens_total() == 512 && gave.model->checkpoint_slots() == 0 && gave.model->mark_slots() == 1,
            "the automatic checkpoint did not give way to the drafter: " + std::to_string(gave.model->kv_tokens_total()) + " KV tokens, " +
                std::to_string(gave.model->checkpoint_slots()) + " checkpoints, " + std::to_string(gave.model->mark_slots()) + " marks");
    refuses("a checkpoint asked for by number beside the drafter", "drafting needs room beyond the KV budget of 512 tokens and 1 state checkpoints",
            [&] { infer::place_model(w, alone(short_of), request, one_given); });

    infer::PlacementRequest split = automatic;
    split.names = {"device 0", "device 1"};
    split.shares = {1, 4};
    const auto roomy = [] {
        auto a = std::make_shared<SizedRoom>(), b = std::make_shared<SizedRoom>();
        a->room = b->room = size_t(1) << 30;
        return std::vector<backend::BackendPtr>{a, b};
    };
    infer::PlacementRequest split_plain = split;
    split_plain.drafter = false;
    infer::ModelOptions four = options;
    four.checkpoint_slots = 4;
    infer::ModelOptions four_bare = four;
    four_bare.mark_slots = 0;
    const infer::PlacedModel split_without = infer::place_model(w, roomy(), split_plain, four_bare);
    const infer::PlacedModel split_with = infer::place_model(w, roomy(), split, four);
    require(split_with.model->kv_tokens_total() == split_without.model->kv_tokens_total() &&
                split_with.model->checkpoint_slots() == split_without.model->checkpoint_slots() && split_with.model->checkpoint_slots() == 4,
            "a split with the drafter took another budget or other checkpoints than without");

    // The automatic budget (PlacementRequest::kv_auto) is sized with the drafter and its first mark in the fit (docs/CACHE-PLAN.md, section 7), checkpoints given by number.
    // The budget the fit gives without drafts is refused when passed explicitly with the drafter; the automatic budget with it loads at fewer tokens, and so does that number passed.
    const size_t wide = 2 * least(true, 1);
    // A device, not the CPU, whose free memory the automatic budget reads; the CPU's is the host's and keeps the context.
    const auto device_alone = [](size_t room) {
        auto d = std::make_shared<SizedRoom>();
        d->room = room;
        d->device = true;
        return std::vector<backend::BackendPtr>{d};
    };
    infer::PlacementRequest auto_plain = lookup;
    auto_plain.fit_marks = false;
    auto_plain.kv_auto = true;
    infer::ModelOptions no_marks = options;
    no_marks.mark_slots = 0;
    const size_t old_budget = infer::place_model(w, device_alone(wide), auto_plain, no_marks).model->kv_tokens_total();
    require(old_budget > 512, "the automatic budget without drafts on a roomy device stayed at the context: " + std::to_string(old_budget));
    infer::ModelOptions explicit_old = options;
    explicit_old.kv_tokens = old_budget;
    refuses("the drafter beside the budget the automatic fit gives without drafts, passed explicitly", "drafting needs room beyond the KV budget of " + std::to_string(old_budget) + " tokens",
            [&] { infer::place_model(w, device_alone(wide), request, explicit_old); });
    infer::PlacementRequest auto_drafting = request;
    auto_drafting.kv_auto = true;
    const infer::PlacedModel drafting = infer::place_model(w, device_alone(wide), auto_drafting, options);
    const size_t new_budget = drafting.model->kv_tokens_total();
    require(new_budget < old_budget && new_budget > 512 && drafting.model->mark_slots() >= 1,
            "the automatic budget with the drafter took " + std::to_string(new_budget) + " tokens and " + std::to_string(drafting.model->mark_slots()) + " marks, against fewer than " +
                std::to_string(old_budget) + " and one at least");
    // The automatic budget gives up to an eighth of its blocks for the marks past the first, so every request a pass could draft for has one.
    infer::ModelOptions one_mark = options;
    one_mark.mark_slots = 1;
    const size_t one_budget = infer::place_model(w, device_alone(wide), auto_drafting, one_mark).model->kv_tokens_total();
    require(drafting.model->mark_slots() == options.mark_slots && new_budget < one_budget && new_budget >= one_budget - one_budget / 8 - 128,
            "the automatic budget held " + std::to_string(drafting.model->mark_slots()) + " of " + std::to_string(options.mark_slots) + " marks beside " + std::to_string(new_budget) +
                " tokens, against every mark and at most an eighth fewer tokens than the " + std::to_string(one_budget) + " beside one mark");
    infer::ModelOptions explicit_new = options;
    explicit_new.kv_tokens = new_budget;
    require(infer::place_model(w, device_alone(wide), request, explicit_new).model->kv_tokens_total() == new_budget, "the automatic budget with the drafter, passed explicitly, did not load");

    // A budget two devices do not hold whole even without drafts is cut with the drafter and its first mark in the fit, not refused beside the cut the fit gives without them.
    // The drafter runs on the head's device, so the split moves a layer off it and the budget is smaller than without drafts.
    const auto pair = [&](size_t room) {
        auto a = std::make_shared<SizedRoom>(), b = std::make_shared<SizedRoom>();
        a->room = b->room = room;
        return std::vector<backend::BackendPtr>{a, b};
    };
    const auto head_layers = [](const std::string& plan) {
        const size_t at = plan.find("device 1: layers ");
        int first = 0, last = -1;
        if (at != std::string::npos) std::sscanf(plan.c_str() + at + 17, "%d-%d", &first, &last);
        return last - first + 1;
    };
    infer::PlacementRequest two = request, two_plain = lookup;
    two.names = two_plain.names = {"device 0", "device 1"};
    two_plain.fit_marks = false;
    infer::ModelOptions cut = options, cut_plain = no_marks;
    cut.kv_tokens = cut_plain.kv_tokens = size_t(1) << 20;
    const size_t room = least(true, 1);
    const infer::PlacedModel cut_without = infer::place_model(w, pair(room), two_plain, cut_plain);
    const infer::PlacedModel cut_with = infer::place_model(w, pair(room), two, cut);
    require(cut_with.model->kv_tokens_total() < cut_without.model->kv_tokens_total() && cut_with.model->mark_slots() >= 1 &&
                head_layers(cut_with.plan) < head_layers(cut_without.plan),
            "a budget cut to two devices with the drafter took " + std::to_string(cut_with.model->kv_tokens_total()) + " tokens and the head device " +
                std::to_string(head_layers(cut_with.plan)) + " layers, against " + std::to_string(cut_without.model->kv_tokens_total()) + " and " +
                std::to_string(head_layers(cut_without.plan)) + " without drafts");
}

// A draft's ids and every draft row's logits.
struct Drafted {
    std::vector<uint32_t> ids;
    std::vector<float> logits;
    bool operator==(const Drafted& o) const {
        return ids == o.ids && logits.size() == o.logits.size() && (logits.empty() || !std::memcmp(logits.data(), o.logits.data(), logits.size() * sizeof(float)));
    }
};
Drafted drafted(infer::Model& model, infer::Sequence& s, uint32_t last, size_t k) {
    Drafted d;
    model.draft(s, last, k, d.ids);
    for (size_t m = 0; m < d.ids.size(); ++m) d.logits.insert(d.logits.end(), model.draft_logits(m), model.draft_logits(m) + VOCAB);
    return d;
}

// A CPU backend whose drafter argmax marks its `invalid`-th row, counted over the backend's life, as an id past the vocabulary.
struct InvalidDraft : backend::CpuBackend {
    size_t calls = 0, invalid = 2;
    void argmax_rows(backend::Slice ids, backend::CSlice logits, size_t rows, size_t n, backend::CSlice after, size_t skip) override {
        backend::CpuBackend::argmax_rows(ids, logits, rows, n, after, skip);
        if (++calls != invalid) return;
        const uint32_t past = (uint32_t)n;
        std::memcpy((float*)const_cast<void*>(ids.buffer->host_ptr()) + ids.offset, &past, sizeof(past));
    }
};
// A CPU backend that requires every product to take the model's activation dtype, and counts the heads' products.
struct DtypeWitness : backend::CpuBackend {
    backend::Dtype selected;
    size_t heads = 0;
    explicit DtypeWitness(backend::Dtype dtype) : selected(dtype) { set_threads(1); }
    void seen(backend::Dtype dtype, const char* what) const { require(dtype == selected, std::string(what) + " lost the model's activation dtype"); }
    void matmul(backend::WeightView weight, backend::CSlice x, backend::Slice y, size_t nin, size_t nout, size_t rows, backend::RowRuns runs = {},
                backend::Dtype dtype = backend::Dtype::f16) override {
        seen(dtype, "a product");
        backend::CpuBackend::matmul(weight, x, y, nin, nout, rows, runs, dtype);
    }
    void matmul_add(backend::WeightView weight, backend::CSlice x, backend::Slice y, size_t nin, size_t nout, size_t rows, backend::RowRuns runs = {},
                    backend::Dtype dtype = backend::Dtype::f16) override {
        seen(dtype, "a residual product");
        backend::CpuBackend::matmul_add(weight, x, y, nin, nout, rows, runs, dtype);
    }
    void matmul_group(std::initializer_list<backend::Projection> projections, backend::CSlice x, size_t nin, size_t rows, backend::RowRuns runs = {},
                      backend::Dtype dtype = backend::Dtype::f16) override {
        seen(dtype, "a grouped product");
        backend::CpuBackend::matmul_group(projections, x, nin, rows, runs, dtype);
    }
    void matmul_logits(backend::WeightView weight, backend::CSlice x, backend::Slice y, size_t nin, size_t nout, size_t rows, backend::RowRuns runs = {},
                       backend::Dtype dtype = backend::Dtype::f16, float cap = 0.0f) override {
        seen(dtype, "a head's product");
        ++heads;
        backend::CpuBackend::matmul_logits(weight, x, y, nin, nout, rows, runs, dtype, cap);
    }
};

// A CPU backend without the drafter's argmax.
struct NoArgmax : backend::CpuBackend {
    bool implements(backend::Op op) const override { return op != backend::Op::argmax_rows; }
};

// The embedded drafter (docs/SPECULATIVE.md, section 7) on the tiny MTP model: loaded, it leaves the logits as they were, and its drafts and draft logits are those of a fresh sequence fed the same tokens (docs/TESTS.md).
// It is held across slices, other sequences, retracts, forks, resets, failed passes and four CPU stages; a draft whose blocks run out takes none and changes nothing.
void drafts() {
    const gguf::GGUFModel file = tiny_mtp();
    const infer::ModelWeights w = infer::gguf_weights(file);
    const infer::ModelPlan with = infer::plan_model(w, true);
    require(with.drafter && with.drafter->roles.size() == 18 && with.slots.size() == 14 && with.draft_h == 10, "the drafter's plan");
    refuses("a drafter of a file without an MTP block", "the file carries no MTP block for an embedded drafter",
            [&] { const gguf::GGUFModel plain = tiny(); infer::plan_model(infer::gguf_weights(plain), true); });
    infer::ModelOptions options;
    options.state_slots = 3;
    options.checkpoint_slots = 2;
    options.mark_slots = 1;
    options.mark_rows = 5;
    auto make = [&](backend::BackendPtr b, infer::ModelOptions o) { return std::make_unique<infer::Model>(w, with, std::vector<backend::BackendPtr>{std::move(b)}, infer::Placement{}, o); };
    refuses("a backend without argmax_rows", "the embedded drafter needs argmax_rows, which the backend of its device does not implement",
            [&] { make(std::make_shared<NoArgmax>(), options); });
    std::vector<uint32_t> prompt(140);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (uint32_t)((i * 11 + 5) % VOCAB);
    const std::vector<uint32_t> steps = {9, 14, 3, 27};
    const uint32_t last = 7;
    const size_t depth = 4;

    // The drafter's products take the activation dtype the model was asked for, as the target's do: its context rows, each draft step's layer and its head.
    for (auto dtype : {backend::Dtype::f32, backend::Dtype::f16, backend::Dtype::bf16}) {
        auto witness = std::make_shared<DtypeWitness>(dtype);
        infer::ModelOptions o = options;
        o.dtype = dtype;
        auto model = make(witness, o);
        model->prefill(prompt);
        const size_t before = witness->heads;
        std::vector<uint32_t> out;
        model->draft(last, depth, out);
        require(witness->heads == before + depth, "the drafter's head was not reached once a draft");
    }

    // A verify fed the chain's ids on the device (Model::draft_verify) gives the drafts, every verify row's logits and the draft after a retract of the verify fed from the host, bit for bit.
    // So it does where a draft outside the vocabulary ends the chain after one draft and the verify's later rows read a zero row.
    for (size_t invalid : {SIZE_MAX, size_t(2)}) {
        auto host_b = std::make_shared<InvalidDraft>(), fed_b = std::make_shared<InvalidDraft>();
        host_b->invalid = fed_b->invalid = invalid;
        auto host = make(host_b, options), fed = make(fed_b, options);
        require(fed->feeds_drafts(), "the tiny MTP model on the CPU feeds no drafts on the device");
        require(same(host->prefill(prompt), fed->prefill(prompt)), "two drafting models gave other prompt logits");
        std::vector<uint32_t> want, got;
        host->draft(last, depth, want);
        require(host->mark(), "no mark for the host's verify");
        std::vector<uint32_t> feed{last};
        feed.insert(feed.end(), want.begin(), want.end());
        host->step(feed.data(), feed.size());
        require(fed->draft_verify(last, depth, got, false), "no mark for the verify fed on the device");
        require(got == want && got.size() == (invalid == SIZE_MAX ? depth : 1), "the verify fed on the device read other drafts than the host's");
        for (size_t i = 0; i < feed.size(); ++i)
            require(!std::memcmp(host->logits(i), fed->logits(i), VOCAB * sizeof(float)), "verify row " + std::to_string(i) + " fed on the device differs from the host's");
        host->retract(prompt.size() + 2);
        fed->retract(prompt.size() + 2);
        std::vector<uint32_t> next_host, next_fed;
        host->draft(steps[0], depth, next_host);
        fed->draft(steps[0], depth, next_fed);
        require(next_host == next_fed, "a draft after the verify fed on the device differs");
        for (size_t m = 0; m < next_host.size(); ++m)
            require(!std::memcmp(host->draft_logits(m), fed->draft_logits(m), VOCAB * sizeof(float)), "a draft row after the verify fed on the device differs");
    }

    // Loaded, the drafter leaves every logit of the prompt and of decode as it was.
    {
        infer::Model plain(w, backend::make_cpu_backend(), options);
        auto drafting = make(backend::make_cpu_backend(), options);
        require(same(drafting->prefill(prompt), plain.prefill(prompt)), "a drafter changed the prompt's logits");
        for (uint32_t s : steps) require(same(step_row(*drafting, (int)s), step_row(plain, (int)s)), "a drafter changed a decode step's logits");
        refuses("a draft without a drafter", "a draft without an embedded drafter", [&] { std::vector<uint32_t> out; plain.draft(last, 1, out); });
    }
    auto model = make(backend::make_cpu_backend(), options);
    infer::ExecContext ctx;
    // Each pass one entry: a prompt's rows at the prompt's extent, generated tokens at extent 1.
    auto feed = [&](infer::Model& m, infer::Sequence& s, const uint32_t* ids, size_t n, size_t extent, bool keep = false) {
        infer::BatchEntry e{&s, ids, n, false};
        e.extent = extent;
        e.keep = keep;
        m.forward(ctx, &e, 1);
    };
    auto history = [&](infer::Model& m, infer::Sequence& s, size_t generated) {
        feed(m, s, prompt.data(), prompt.size(), prompt.size());
        for (size_t i = 0; i < generated; ++i) feed(m, s, &steps[i], 1, 1);
    };
    {
        infer::Sequence e = model->make_sequence();
        refuses("a draft of an empty history", "a draft of a history no pass has fed", [&] { drafted(*model, e, last, 1); });
    }
    infer::Sequence a = model->make_sequence();
    history(*model, a, 2);
    const Drafted want = drafted(*model, a, last, depth);
    require(want.ids.size() == depth && a.length() == prompt.size() + 2, "a draft took fewer than its drafts or changed the history");
    require(drafted(*model, a, last, depth) == want, "a second draft of one history differs");
    model->reset(a);

    // The prompt in slices of 1, 3 and the rest, at its extent, then the steps.
    {
        infer::Sequence s = model->make_sequence();
        size_t at = 0;
        for (size_t n : {size_t(1), size_t(3), prompt.size() - 4}) {
            feed(*model, s, prompt.data() + at, n, prompt.size());
            at += n;
        }
        for (size_t i = 0; i < 2; ++i) feed(*model, s, &steps[i], 1, 1);
        require(drafted(*model, s, last, depth) == want, "a history in slices drafts otherwise");
        model->reset(s);
    }
    // Beside another sequence in every pass.
    {
        infer::Sequence s = model->make_sequence(), o = model->make_sequence();
        infer::BatchEntry both[] = {{&s, prompt.data(), prompt.size(), false}, {&o, prompt.data() + 10, 30, false}};
        both[0].extent = prompt.size();
        both[1].extent = 30;
        model->forward(ctx, both, 2);
        for (size_t i = 0; i < 2; ++i) {
            infer::BatchEntry pair[] = {{&o, &steps[3 - i], 1, false}, {&s, &steps[i], 1, false}};
            pair[0].extent = pair[1].extent = 1;
            model->forward(ctx, pair, 2);
        }
        require(drafted(*model, s, last, depth) == want, "a history beside another sequence drafts otherwise");
        model->reset(s);
        model->reset(o);
    }
    // Drafts of several histories in one batch, one a block each, chains of every length and one of none, asked in no order of length: each the drafts and every row's logits of its history alone.
    {
        infer::Sequence s[3] = {model->make_sequence(), model->make_sequence(), model->make_sequence()};
        feed(*model, s[0], prompt.data(), 40, 40);
        feed(*model, s[0], &steps[0], 1, 1);
        feed(*model, s[1], prompt.data(), 30, 30);
        feed(*model, s[2], prompt.data() + 60, 50, 50);
        const uint32_t lasts[3] = {last, 13, 3};
        for (const auto& ks : {std::array<size_t, 3>{1, depth, 0}, std::array<size_t, 3>{depth - 1, 2, depth}}) {
            Drafted alone[3];
            for (size_t i = 0; i < 3; ++i) alone[i] = drafted(*model, s[i], lasts[i], ks[i]);
            std::vector<uint32_t> out[3];
            infer::Model::DraftAsk asks[3];
            for (size_t i = 0; i < 3; ++i) asks[i] = {&s[i], lasts[i], ks[i], &out[i]};
            model->draft(asks, 3);
            for (size_t i = 0; i < 3; ++i) {
                Drafted d;
                d.ids = out[i];
                for (size_t m = 0; m < d.ids.size(); ++m) d.logits.insert(d.logits.end(), model->draft_logits(m, i), model->draft_logits(m, i) + VOCAB);
                require(d == alone[i] && d.ids.size() == ks[i], "a history drafted beside others drafts otherwise");
            }
        }
        for (auto& q : s) model->reset(q);
    }
    // A verify after a mark retracted to every position of it, as a round keeps n of its rows: the drafts are those of the history fed the kept tokens one at a time.
    const std::vector<uint32_t> verify = {11, 22, 5, 6, 17};
    for (size_t kept = 0; kept <= verify.size(); ++kept) {
        infer::Sequence s = model->make_sequence();
        history(*model, s, 2);
        require(model->mark(s), "a mark was refused");
        infer::BatchEntry e{&s, verify.data(), verify.size(), true};
        e.every_logits = true;
        e.extent = 1;
        model->forward(ctx, &e, 1);
        const size_t to = prompt.size() + 2 + kept;
        require(model->retract(s, to) == to, "a retract inside the verify missed its length");
        infer::Sequence f = model->make_sequence();
        history(*model, f, 2);
        for (size_t i = 0; i < kept; ++i) feed(*model, f, &verify[i], 1, 1);
        const Drafted fresh = drafted(*model, f, last, depth);
        require(drafted(*model, s, last, depth) == fresh, "a history retracted to " + std::to_string(kept) + " kept rows drafts otherwise");
        model->reset(s);
        model->reset(f);
    }
    // A checkpoint at a CPU block's end: a fork of it and a retract to it continue as the history never stopped.
    {
        infer::Sequence s = model->make_sequence();
        feed(*model, s, prompt.data(), 128, prompt.size(), true);
        feed(*model, s, prompt.data() + 128, prompt.size() - 128, prompt.size());
        for (size_t i = 0; i < 2; ++i) feed(*model, s, &steps[i], 1, 1);
        require(drafted(*model, s, last, depth) == want, "a history keeping a checkpoint drafts otherwise");
        infer::Sequence f = model->fork(s, 128);
        feed(*model, f, prompt.data() + 128, prompt.size() - 128, prompt.size());
        for (size_t i = 0; i < 2; ++i) feed(*model, f, &steps[i], 1, 1);
        require(drafted(*model, f, last, depth) == want, "a fork at a checkpoint drafts otherwise");
        require(model->retract(s, 135) == 128, "a retract past the checkpoint did not reach it");
        feed(*model, s, prompt.data() + 128, prompt.size() - 128, prompt.size());
        for (size_t i = 0; i < 2; ++i) feed(*model, s, &steps[i], 1, 1);
        require(drafted(*model, s, last, depth) == want, "a history retracted to its checkpoint drafts otherwise");
        model->reset(s);
        model->reset(f);
        history(*model, s, 2);
        require(drafted(*model, s, last, depth) == want, "a reset history drafts otherwise");
        model->reset(s);
    }
    // The host tier: a history copied to host memory at its checkpoint and promoted back into the other checkpoint slot drafts as one never evicted, the drafter's carried row going with the slot.
    {
        infer::Sequence s = model->make_sequence();
        feed(*model, s, prompt.data(), 128, prompt.size(), true);
        infer::HostHistory host;
        model->save_host(s, 128, host, SIZE_MAX);
        infer::Sequence r = model->restore_host(host);
        feed(*model, r, prompt.data() + 128, prompt.size() - 128, prompt.size());
        for (size_t i = 0; i < 2; ++i) feed(*model, r, &steps[i], 1, 1);
        require(drafted(*model, r, last, depth) == want, "a history promoted back from host memory drafts otherwise");
        model->reset(r);
        model->reset(s);
        model->release_host(host);
    }
    // A message boundary's state alone in host memory (Model::save_host without blocks) at the checkpoint at 128, the history going on past it: a fork at 128 with that state, in a checkpoint slot of its own, drafts as one never evicted.
    {
        infer::Sequence s = model->make_sequence();
        feed(*model, s, prompt.data(), 128, prompt.size(), true);
        infer::HostHistory state;
        model->save_host(s, 128, state, SIZE_MAX, false);
        feed(*model, s, prompt.data() + 128, prompt.size() - 128, prompt.size());
        infer::Sequence f = model->fork(s, 128, state);
        feed(*model, f, prompt.data() + 128, prompt.size() - 128, prompt.size());
        for (size_t i = 0; i < 2; ++i) feed(*model, f, &steps[i], 1, 1);
        require(drafted(*model, f, last, depth) == want, "a fork from a state alone in host memory drafts otherwise");
        model->reset(f);
        model->reset(s);
        model->release_host(state);
    }
    // A failed pass goes back to the checkpoint, and the history continues with the drafts of one never failed.
    {
        auto failing = std::make_shared<FailingHead>();
        auto broken = make(failing, options);
        infer::Sequence s = broken->make_sequence();
        feed(*broken, s, prompt.data(), 128, prompt.size(), true);
        feed(*broken, s, prompt.data() + 128, prompt.size() - 128, prompt.size());
        failing->fail = true;
        infer::BatchEntry e{&s, &steps[0], 1, true};
        e.extent = 1;
        refuses("a step failing", "injected", [&] { broken->forward(ctx, &e, 1); });
        require(s.length() == 128, "a failed step did not go back to the checkpoint");
        feed(*broken, s, prompt.data() + 128, prompt.size() - 128, prompt.size());
        for (size_t i = 0; i < 2; ++i) feed(*broken, s, &steps[i], 1, 1);
        require(drafted(*broken, s, last, depth) == want, "a history after a failed pass drafts otherwise");
    }
    // A slot whose carried row is NaN, left by a sequence whose token's embedding is NaN: the next sequence in that slot reads a zero carried row in its first pass, and drafts as a sequence in a clean slot does.
    {
        const uint32_t poison = VOCAB - 1;
        const gguf::GGUFModel tainted = tiny_mtp([&](gguf::GGUFModel& f) {
            add_tensor(f, "output.weight", {E, VOCAB});
            const float nan = std::numeric_limits<float>::quiet_NaN();
            for (size_t i = 0; i < E; ++i) std::memcpy(f.blob.data() + (poison * E + i) * sizeof(float), &nan, sizeof(nan));
        });
        const infer::ModelWeights tw = infer::gguf_weights(tainted);
        infer::Model m(tw, infer::plan_model(tw, true), {backend::make_cpu_backend()}, infer::Placement{}, options);
        const std::vector<uint32_t> clean = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        auto run = [&](infer::Sequence& s) {
            feed(m, s, clean.data(), clean.size(), clean.size());
            feed(m, s, &steps[0], 1, 1);
        };
        infer::Sequence f = m.make_sequence();
        run(f);
        const Drafted first = drafted(m, f, last, depth);
        m.reset(f);
        infer::Sequence nan = m.make_sequence();
        feed(m, nan, &poison, 1, 1);
        m.reset(nan);
        infer::Sequence s = m.make_sequence();
        run(s);
        require(drafted(m, s, last, depth) == first, "a first pass read its slot's NaN carried row");
        m.reset(s);
    }
    // The second draft row's id marked invalid on the device: one draft is kept, the rows after it end too.
    {
        auto invalid = std::make_shared<InvalidDraft>();
        auto m = make(invalid, options);
        infer::Sequence s = m->make_sequence();
        history(*m, s, 2);
        const Drafted d = drafted(*m, s, last, depth);
        require(d.ids.size() == 1 && d.ids[0] == want.ids[0], "drafting went on past an invalid draft");
    }
    // Over four CPU stages, a layer each, the drafter on the last.
    {
        infer::Placement place;
        place.mixer_device = place.ffn_device = {0, 1, 2, 3};
        place.embed_device = 0;
        place.output_device = 3;
        infer::Model four(w, with, {backend::make_cpu_backend(), backend::make_cpu_backend(), backend::make_cpu_backend(), backend::make_cpu_backend()}, place, options);
        infer::Sequence s = four.make_sequence();
        history(four, s, 2);
        require(drafted(four, s, last, depth) == want, "a split over four stages drafts otherwise");
        place.output_device = 2;
        refuses("a drafter away from the last stage", "an embedded drafter runs on the last stage's device",
                [&] { infer::Model off(w, with, {backend::make_cpu_backend(), backend::make_cpu_backend(), backend::make_cpu_backend(), backend::make_cpu_backend()}, place, options); });
    }
    // Two blocks of KV, one held by another sequence: a draft needing a new block takes none and changes nothing, and once the block is free it drafts as before; a draft inside its last block needs none.
    {
        infer::ModelOptions small = options;
        small.kv_tokens = 256;
        auto m = make(backend::make_cpu_backend(), small);
        infer::Sequence s = m->make_sequence(), o = m->make_sequence();
        feed(*m, s, prompt.data(), 127, 127);
        feed(*m, o, prompt.data(), 3, 3);
        require(drafted(*m, s, last, 1).ids.size() == 1, "a draft inside its last block was refused");
        feed(*m, s, &steps[0], 1, 1);
        refuses("a draft past the blocks", "KV cache: block budget exhausted", [&] { drafted(*m, s, last, 2); });
        require(s.length() == 128, "a failed draft changed the history");
        m->reset(o);
        auto other = make(backend::make_cpu_backend(), small);
        infer::Sequence f = other->make_sequence();
        feed(*other, f, prompt.data(), 127, 127);
        feed(*other, f, &steps[0], 1, 1);
        require(drafted(*m, s, last, 2) == drafted(*other, f, last, 2), "a draft after a failed one drafts otherwise");
    }
}

// The tiny MTP drafter keeping `layers` KV layers (ModelPlan::draft_kv_layers), its context rows written into each and its drafts reading the last, attending through a window of `window` positions where it is not 0 (KVView::window).
struct LayeredDrafter final : infer::Architecture {
    LayeredDrafter(std::shared_ptr<const infer::Architecture> base, size_t layers, size_t window) : base(std::move(base)), layers(layers), window(window) {}
    infer::ModelPlan plan(const infer::TensorIndex& t) const override { return base->plan(t); }
    void fill_tables(std::vector<std::vector<float>>& tables, const std::vector<infer::TensorView>& sources) const override { base->fill_tables(tables, sources); }
    const infer::rope::Policy& rope_policy() const override { return base->rope_policy(); }
    void embed(const infer::Step& s, const uint32_t* ids) const override { base->embed(s, ids); }
    void mixer(const infer::Step& s) const override { base->mixer(s); }
    void recur(const infer::Step& s) const override { base->recur(s); }
    void ffn(const infer::Step& s) const override { base->ffn(s); }
    void head(const infer::HeadStep& s) const override { base->head(s); }
    void plan_drafter(const infer::TensorIndex& t, infer::ModelPlan& p) const override {
        base->plan_drafter(t, p);
        p.draft_kv_layers = layers;
        p.draft_window = window;
        if (window) p.drafter->ops.push_back({infer::Part::draft, backend::Op::attention_window});
    }
    void draft_rows(const infer::DraftRowsStep& s) const override {
        for (size_t l = 0; l < layers; ++l) {
            infer::DraftRowsStep own = s;
            own.kv_layer = s.kv_layer + l;
            base->draft_rows(own);
        }
    }
    void draft(const infer::DraftStep& s) const override {
        infer::DraftStep own = s;
        own.kv_layer = s.kv_layer + layers - 1;
        base->draft(own);
    }
    std::shared_ptr<const infer::Architecture> base;
    size_t layers, window;
};

struct NoWindow : backend::CpuBackend {
    bool implements(backend::Op op) const override { return op != backend::Op::attention_window; }
};

// A drafter of several KV layers and a window (docs/SPECULATIVE.md, section 11), as docs/TESTS.md lists under arch-qwen35.
void drafter_layers() {
    const gguf::GGUFModel file = tiny_mtp();
    infer::ModelOptions options;
    options.state_slots = 3;
    options.checkpoint_slots = 2;
    options.mark_slots = 1;
    options.mark_rows = 5;
    const auto weights = [&](size_t layers, size_t window) {
        infer::ModelWeights w = infer::gguf_weights(file);
        w.arch = std::make_shared<const LayeredDrafter>(w.arch, layers, window);
        return w;
    };
    std::vector<size_t> cache;
    for (size_t n : {1, 2, 3}) {
        const infer::ModelWeights w = weights(n, 0);
        cache.push_back(infer::footprint(w, infer::plan_model(w, true), options).drafter_cache);
    }
    require(cache[1] > cache[0] && cache[2] - cache[1] == cache[1] - cache[0], "the fit does not count each drafter KV layer");
    std::vector<uint32_t> prompt(140);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (uint32_t)((i * 11 + 5) % VOCAB);
    const std::vector<uint32_t> steps = {9, 14}, verify = {11, 22, 5, 6, 17};
    const uint32_t last = 7;
    const size_t depth = 4;
    infer::ExecContext ctx;
    const auto feed = [&](infer::Model& m, infer::Sequence& s, const uint32_t* ids, size_t n, size_t extent, bool keep = false) {
        infer::BatchEntry e{&s, ids, n, false};
        e.extent = extent;
        e.keep = keep;
        m.forward(ctx, &e, 1);
    };
    // The drafts of a history fed whole, after a mark's verify retracted to two kept rows, and of a fork at a checkpoint at 128 fed the rest.
    const auto scenarios = [&](const infer::ModelWeights& w) {
        const infer::ModelPlan plan = infer::plan_model(w, true);
        infer::Model model(w, plan, {backend::make_cpu_backend()}, infer::Placement{}, options);
        std::vector<Drafted> got;
        infer::Sequence s = model.make_sequence();
        feed(model, s, prompt.data(), 128, prompt.size(), true);
        feed(model, s, prompt.data() + 128, prompt.size() - 128, prompt.size());
        for (uint32_t t : steps) feed(model, s, &t, 1, 1);
        got.push_back(drafted(model, s, last, depth));
        require(model.mark(s), "a mark was refused");
        infer::BatchEntry e{&s, verify.data(), verify.size(), true};
        e.every_logits = true;
        e.extent = 1;
        model.forward(ctx, &e, 1);
        require(model.retract(s, prompt.size() + 4) == prompt.size() + 4, "a retract inside the verify missed its length");
        got.push_back(drafted(model, s, last, depth));
        infer::Sequence f = model.fork(s, 128);
        feed(model, f, prompt.data() + 128, prompt.size() - 128, prompt.size());
        for (uint32_t t : steps) feed(model, f, &t, 1, 1);
        got.push_back(drafted(model, f, last, depth));
        require(got[2] == got[0], "a fork at a checkpoint drafts otherwise");
        return got;
    };
    const std::vector<Drafted> one = scenarios(weights(1, 0));
    require(scenarios(weights(3, 0)) == one, "three drafter KV layers draft otherwise than one");
    require(scenarios(weights(3, 1000)) == one, "a window past the history changed the drafts");
    const std::vector<Drafted> narrow = scenarios(weights(3, 20));
    require(narrow[0].logits != one[0].logits, "a window of 20 left the drafts as they were");
    {
        const infer::ModelWeights w = weights(3, 20);
        const infer::ModelPlan plan = infer::plan_model(w, true);
        refuses("a backend without attention_window", "the embedded drafter needs attention_window, which the backend of its device does not implement",
                [&] { infer::Model refused(w, plan, {std::make_shared<NoWindow>()}, infer::Placement{}, options); });
    }
}

// A drafter paired with target layers (ModelPlan::draft_pairs), keeping no cache of its own, whose draft calls are recorded; with no pairs it is the tiny MTP drafter as it is.
struct PairedDrafter final : infer::Architecture {
    struct Call {
        int phase;
        size_t kv_layer, state_layer, n_views;
        backend::KVView view;
        backend::StateView state;
    };
    PairedDrafter(std::shared_ptr<const infer::Architecture> base, std::vector<size_t> pairs) : base(std::move(base)), pairs(std::move(pairs)) {}
    infer::ModelPlan plan(const infer::TensorIndex& t) const override { return base->plan(t); }
    void fill_tables(std::vector<std::vector<float>>& tables, const std::vector<infer::TensorView>& sources) const override { base->fill_tables(tables, sources); }
    const infer::rope::Policy& rope_policy() const override { return base->rope_policy(); }
    void embed(const infer::Step& s, const uint32_t* ids) const override { base->embed(s, ids); }
    void mixer(const infer::Step& s) const override { base->mixer(s); }
    void recur(const infer::Step& s) const override { base->recur(s); }
    void ffn(const infer::Step& s) const override { base->ffn(s); }
    void head(const infer::HeadStep& s) const override { base->head(s); }
    void plan_drafter(const infer::TensorIndex& t, infer::ModelPlan& p) const override {
        base->plan_drafter(t, p);
        if (pairs.empty()) return;
        p.drafter->cache = infer::Cache::none;
        p.draft_pairs = pairs;
    }
    void draft_rows(const infer::DraftRowsStep& s) const override {
        if (pairs.empty()) base->draft_rows(s);
    }
    void draft(const infer::DraftStep& s) const override {
        calls->push_back({s.phase, s.kv_layer, s.state_layer, s.n_views, s.views ? s.views[0] : backend::KVView{}, s.states ? s.states[0] : backend::StateView{}});
        if (pairs.empty()) base->draft(s);
    }
    std::shared_ptr<const infer::Architecture> base;
    std::vector<size_t> pairs;
    std::shared_ptr<std::vector<Call>> calls = std::make_shared<std::vector<Call>>();
};

// A paired drafter's parts read each stage's target layer's KV and state views of the history, as docs/TESTS.md lists under arch-qwen35; without pairs the drafts are the plain drafter's.
void drafter_pairs() {
    const gguf::GGUFModel file = tiny_mtp();
    infer::ModelOptions options;
    options.state_slots = 3;
    std::vector<uint32_t> prompt(40);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (uint32_t)((i * 7 + 3) % VOCAB);
    infer::ExecContext ctx;
    const auto run = [&](const std::vector<size_t>& pairs, std::vector<PairedDrafter::Call>& calls, infer::ModelPlan& planned) {
        infer::ModelWeights w = infer::gguf_weights(file);
        auto arch = std::make_shared<const PairedDrafter>(w.arch, pairs);
        w.arch = arch;
        planned = infer::plan_model(w, true);
        infer::Model model(w, planned, {backend::make_cpu_backend()}, infer::Placement{}, options);
        infer::Sequence s = model.make_sequence();
        infer::BatchEntry e{&s, prompt.data(), prompt.size(), false};
        e.extent = prompt.size();
        model.forward(ctx, &e, 1);
        const Drafted d = drafted(model, s, 5, 1);
        calls = *arch->calls;
        return d;
    };
    infer::ModelPlan plan;
    std::vector<PairedDrafter::Call> calls;
    const Drafted plain = run({}, calls, plan);
    require(!calls.empty() && std::all_of(calls.begin(), calls.end(), [](const PairedDrafter::Call& c) { return c.phase == -1; }), "a drafter without pairs ran in parts");
    {
        infer::ModelWeights w = infer::gguf_weights(file);
        infer::Model model(w, infer::plan_model(w, true), {backend::make_cpu_backend()}, infer::Placement{}, options);
        infer::Sequence s = model.make_sequence();
        infer::BatchEntry e{&s, prompt.data(), prompt.size(), false};
        e.extent = prompt.size();
        model.forward(ctx, &e, 1);
        require(drafted(model, s, 5, 1) == plain, "a drafter without pairs drafts otherwise");
    }
    // One stage on an attention layer, one on a state layer, each found at its place among the head's KV and state layers.
    size_t kv_l = SIZE_MAX, state_l = SIZE_MAX;
    for (size_t l = 0; l < plan.layers.size(); ++l) {
        if (infer::keeps_kv(plan.layers[l]) && kv_l == SIZE_MAX) kv_l = l;
        if (infer::keeps_slot(plan.layers[l]) && state_l == SIZE_MAX) state_l = l;
    }
    require(kv_l != SIZE_MAX && state_l != SIZE_MAX, "the tiny model lacks an attention or a state layer");
    const auto local = [&](size_t l, bool kv) {
        size_t n = 0;
        for (size_t i = 0; i < l; ++i) n += kv ? infer::keeps_kv(plan.layers[i]) : infer::keeps_slot(plan.layers[i]);
        return n;
    };
    run({kv_l, state_l}, calls, plan);
    require(calls.size() == plan.draft_sums + std::max<size_t>(plan.draft_block, 1), "a paired drafter did not run each part once");
    const size_t per = plan.draft_sums / 2;
    for (const PairedDrafter::Call& c : calls) {
        require(c.phase >= 0 && c.n_views == 1, "a paired drafter's part ran whole or over other rows");
        const bool first = size_t(c.phase) / per == 0;
        if (first) require(c.kv_layer == local(kv_l, true), "the attention stage read another KV layer");
        else require(c.state_layer == local(state_l, false), "the state stage read another state layer");
        require(c.view.storage && c.view.length == prompt.size() && c.view.nq == infer::draft_call_rows(plan), "a paired view is not the history at its length");
        require(c.state.storage && c.state.length == prompt.size() && c.state.nq == infer::draft_call_rows(plan), "a paired state view is not the history's");
    }
    {
        infer::ModelWeights w = infer::gguf_weights(file);
        w.arch = std::make_shared<const PairedDrafter>(w.arch, std::vector<size_t>{plan.layers.size()});
        const infer::ModelPlan bad = infer::plan_model(w, true);
        refuses("a pair past the layers", "a paired drafter's target layer " + std::to_string(plan.layers.size()) + " is not on the device of the stage reading it",
                [&] { infer::Model refused(w, bad, {backend::make_cpu_backend()}, infer::Placement{}, options); });
    }
}

// A routed MTP block may store its router and its shared expert's gate in BF16 beside an F32 trunk, as Qwen3.6-35B-A3B-MTP-Q8_0 does.
// The drafter loads, and its prompt logits and drafts are those of the same file with those tensors in F32, whose values BF16 holds exactly.
void routed_drafter() {
    auto file = [](bool bf16) {
        gguf::GGUFModel m = routed(tiny_mtp());
        for (size_t i = 0; bf16 && i < m.tensors.size(); ++i) {
            auto& t = m.tensors[i];
            if (t.name != "blk.4.ffn_gate_inp.weight" && t.name != "blk.4.ffn_gate_inp_shexp.weight") continue;
            size_t count = 1;
            for (uint64_t d : t.ne) count *= size_t(d);
            for (size_t k = 0; k < count; ++k) {
                float v;
                std::memcpy(&v, m.blob.data() + m.offsets[i] + k * sizeof(float), sizeof(v));
                const uint16_t h = f32_to_bf16(v);
                require(bf16_to_f32(h) == v, "a gate value BF16 does not hold");
                std::memcpy(m.blob.data() + m.offsets[i] + k * sizeof(h), &h, sizeof(h));
            }
            t.type = quant::GGML_TYPE_BF16;
        }
        return m;
    };
    const gguf::GGUFModel f32 = file(false), bf16 = file(true);
    infer::ModelOptions options;
    options.dtype = backend::Dtype::f32;
    std::vector<uint32_t> prompt(40);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (uint32_t)((i * 11 + 5) % VOCAB);
    std::vector<float> logits[2];
    std::vector<uint32_t> drafts[2];
    for (int b = 0; b < 2; ++b) {
        const infer::ModelWeights w = infer::gguf_weights(b ? bf16 : f32);
        const infer::ModelPlan plan = infer::plan_model(w, true);
        require(plan.drafter && std::any_of(plan.drafter->roles.begin(), plan.drafter->roles.end(), [](const infer::Role& r) { return r.name == "blk.4.ffn_gate_inp_shexp.weight" && r.tensor; }), "the routed MTP block's drafter plan");
        infer::Model model(w, plan, {backend::make_cpu_backend()}, infer::Placement{}, options);
        logits[b] = model.prefill(prompt);
        model.draft(7, 4, drafts[b]);
    }
    require(same(logits[0], logits[1]), "a BF16 router and shared gate in the MTP block changed the prompt logits");
    require(drafts[1].size() == 4 && drafts[0] == drafts[1], "a BF16 router and shared gate in the MTP block changed the drafts");
}

// The KV rows a pass writes: the most one write took, and the write that fails after `left` more.
struct WidestWrite : backend::CpuBackend {
    size_t most = 0, left = SIZE_MAX, writes = 0;
    void kv_write(size_t layer, const backend::KVView* views, size_t n, backend::CSlice k, backend::CSlice v, backend::CSlice aux = {}) override {
        size_t rows = 0;
        for (size_t i = 0; i < n; ++i) rows += views[i].nq;
        most = std::max(most, rows), ++writes;
        if (left != SIZE_MAX && !left--) throw std::runtime_error("planted KV write");
        CpuBackend::kv_write(layer, views, n, k, v, aux);
    }
};

// A prompt of a model with an MTP block read in one held pass, its context rows a part at a time (Model::draft_context): the logits, drafts and draft logits have the bits of the prompt read in slices of a part.
// So they have for two prompts of one held pass, after a held pass that failed in the block's third part, and where another sequence drafts between the layers of a held pass of a server.
void held_drafter() {
    const gguf::GGUFModel file = tiny_mtp();
    const infer::ModelWeights w = infer::gguf_weights(file);
    const infer::ModelPlan plan = infer::plan_model(w, true);
    infer::ModelOptions options;
    options.dtype = backend::Dtype::f32;
    options.state_slots = 4;
    options.mark_slots = 1;
    options.mark_rows = 5;
    constexpr size_t U = 16, depth = 4;
    std::vector<uint32_t> prompt(56);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (uint32_t)((i * 11 + 5) % VOCAB);
    const std::vector<uint32_t> other(prompt.begin() + 7, prompt.begin() + 37);
    const uint32_t steps[] = {9, 14};
    struct Read {
        std::vector<float> logits, next;
        Drafted first, second;
    };
    // What follows a prompt: its drafts, a generated token's logits and the drafts after that, which read the block's rows of the prompt and the row it carried.
    const auto follow = [&](infer::Model& m, infer::ExecContext& ctx, infer::Sequence& s, Read& r) {
        r.first = drafted(m, s, steps[0], depth);
        infer::BatchEntry e{&s, &steps[0], 1, true};
        m.forward(ctx, &e, 1);
        r.next.assign(ctx.logits(0), ctx.logits(0) + VOCAB);
        r.second = drafted(m, s, steps[1], depth);
    };
    const auto agrees = [&](const Read& a, const Read& b, const std::string& what) {
        require(same(a.logits, b.logits), what + ": other prompt logits");
        require(a.first == b.first, what + ": other drafts after the prompt");
        require(same(a.next, b.next) && a.second == b.second, what + ": other logits or drafts after a generated token");
    };
    // `ids` in slices of a part, each at the whole prompt's extent.
    const auto sliced = [&](infer::Model& m, const std::vector<uint32_t>& ids) {
        infer::ExecContext ctx;
        infer::Sequence s = m.make_sequence();
        Read r;
        for (size_t at = 0; at < ids.size(); at += U) {
            infer::BatchEntry e{&s, ids.data() + at, std::min(U, ids.size() - at), at + U >= ids.size()};
            e.extent = ids.size();
            m.forward(ctx, &e, 1);
        }
        r.logits.assign(ctx.logits(0), ctx.logits(0) + VOCAB);
        follow(m, ctx, s, r);
        return r;
    };
    {
        auto b = std::make_shared<WidestWrite>();
        infer::Model m(w, plan, {b}, infer::Placement{}, options);
        m.set_ubatch((int)U);
        const Read want = sliced(m, prompt), want_other = sliced(m, other);
        infer::ExecContext ctx;
        b->most = b->writes = 0;
        infer::Sequence s = m.make_sequence(), t = m.make_sequence();
        infer::BatchEntry both[2] = {{&s, prompt.data(), prompt.size(), true}, {&t, other.data(), other.size(), true}};
        both[0].extent = prompt.size(), both[1].extent = other.size();
        m.forward(ctx, both, 1);
        require(b->most == U, "a prompt of a model with an MTP block was not read in parts of a ubatch: a KV write took " + std::to_string(b->most) + " rows");
        const size_t writes = b->writes, parts = (prompt.size() + U - 1) / U;
        Read got;
        got.logits.assign(ctx.logits(0), ctx.logits(0) + VOCAB);
        follow(m, ctx, s, got);
        agrees(got, want, "a held prompt");
        m.reset(s);

        m.forward(ctx, both, 2);
        Read a, c;
        a.logits.assign(ctx.logits(0), ctx.logits(0) + VOCAB);
        c.logits.assign(ctx.logits(1), ctx.logits(1) + VOCAB);
        follow(m, ctx, s, a);
        follow(m, ctx, t, c);
        agrees(a, want, "the first prompt of a held pass of two");
        agrees(c, want_other, "the second prompt of a held pass of two");
        m.reset(s);

        // The block's parts write last, so the pass fails with two of them written.
        b->left = writes - parts + 2;
        bool threw = false;
        try {
            m.forward(ctx, both, 1);
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()) == "planted KV write";
        }
        b->left = SIZE_MAX;
        require(threw && !s.length(), "a held pass that failed in its MTP block's third part kept rows");
        m.forward(ctx, both, 1);
        Read again;
        again.logits.assign(ctx.logits(0), ctx.logits(0) + VOCAB);
        follow(m, ctx, s, again);
        agrees(again, want, "a held prompt read again after its pass failed");
    }
    // A server's context over a card whose slots hold half the experts, the held pass recorded a layer at a time.
    const gguf::GGUFModel moe = routed(tiny_mtp());
    const infer::ModelWeights mw = infer::gguf_weights(moe);
    infer::Model whole(mw, infer::plan_model(mw, true), {backend::make_cpu_backend()}, infer::Placement{}, options);
    whole.set_ubatch((int)U);
    const Read want = sliced(whole, prompt), want_other = sliced(whole, other);
    size_t expert_bytes = 0;
    for (const auto& t : mw.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes;
    auto card = std::make_shared<SteppedCache>();
    card->room = size_t(1) << 28;
    infer::PlacementRequest request;
    request.names = {"card"};
    request.ubatch = (int)U;
    request.cpu_moe = -1;
    request.expert_cache = 4 * expert_bytes / 2;
    request.drafter = true;
    options.kv_tokens = 512;
    infer::PlacedModel placed = infer::place_model(mw, std::vector<backend::BackendPtr>{card}, request, options);
    infer::Model& m = *placed.model;
    m.fill_homes(m.home_stacks());
    require(m.holds_rows() && m.lets_in() && m.prefill_batch() >= prompt.size(), "a model with an MTP block holds no prompt rows on a card with slots for half its experts");
    infer::ExecContext ctx, alone;
    m.reserve_passes(ctx, 2, prompt.size(), 2, 1);
    infer::Sequence s = m.make_sequence(), t = m.make_sequence();
    infer::BatchEntry e{&s, prompt.data(), prompt.size(), true}, o{&t, other.data(), other.size(), true};
    e.extent = prompt.size(), o.extent = other.size();
    m.forward(alone, &o, 1);
    Read a, c;
    c.logits.assign(alone.logits(0), alone.logits(0) + VOCAB);
    m.begin_pass(ctx, 0, &e, 1, 0);
    m.prepare_pass_stage(ctx, 0, 0);
    size_t between = 0;
    while (!m.record_pass_stage(ctx, 0, 0, 1)) {
        require(m.pass_held(ctx, 0), "the prompt's pass is no held one");
        if (between++ == 1) follow(m, alone, t, c);
    }
    require(between > 1 && card->fewer, "no draft went between the layers of the held pass");
    m.commit_pass_stage(ctx, 0);
    const float* row = m.pass_logits(ctx, 0, 0);
    a.logits.assign(row, row + VOCAB);
    m.end_pass(ctx, 0);
    follow(m, alone, s, a);
    agrees(a, want, "a held prompt with another sequence's drafts between its layers");
    agrees(c, want_other, "drafts between the layers of a held prompt");
}

// A card whose ring's reader is late: it takes no wave until sync, and each cached step records one wave that takes nothing, which writes its own ticket as the device does.
struct LateReader final : SteppedCache {
    static constexpr backend::Ticket kLate = ~backend::Ticket(0);
    std::unique_ptr<backend::ExpertRing> ring;
    std::atomic<bool> shut{true};
    size_t waves = 0;
    ~LateReader() override { shut = false; }
    void wait(backend::Ticket t) noexcept override {
        while (t == kLate && shut.load(std::memory_order_acquire)) std::this_thread::yield();
        if (t != kLate) SteppedCache::wait(t);
    }
    void sync() noexcept override {
        SteppedCache::sync();
        if (!ring) return;
        shut = false;
        ring->drain();
        shut = true;
    }
    void moe_step(const backend::MoeStep& m, backend::Slice h, backend::Slice y, size_t nin, size_t rows, backend::RowRuns runs, backend::Dtype dtype) override {
        SteppedCache::moe_step(m, h, y, nin, rows, runs, dtype);
        if (!m.slots) return;
        const backend::ExpertSlots& c = *m.slots;
        const size_t entry[3] = {64, 64, 64};
        if (!ring) ring = std::make_unique<backend::ExpertRing>(*this, backend::ExpertRing::kHalf, entry);
        const uint32_t hits = 1;
        write(*c.state.buffer, (c.state.offset + c.counts_at()) * sizeof(uint32_t), &hits, sizeof(hits));
        backend::ExpertRing::Source s{};
        s.counts = c.counts;
        const uint64_t seq = ring->next();
        uint32_t* const x = (uint32_t*)const_cast<void*>(ring->exchange_buffer().host_ptr());
        reinterpret_cast<std::atomic<uint64_t>*>(x + ring->half_at(seq) + backend::ExpertRing::kTicket)->store(seq, std::memory_order_release);
        ring->request(kLate, seq, s);
        ++waves;
    }
};

// The expert cache's line at a model's end counts every wave its steps recorded, also those the ring's reader had not come to and no pull waits for.
void report_counts_late_waves() {
    const gguf::GGUFModel moe = routed(tiny());
    const infer::ModelWeights w = infer::gguf_weights(moe);
    size_t expert_bytes = 0;
    for (const auto& t : w.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes;
    auto card = std::make_shared<LateReader>();
    card->room = size_t(1) << 28;
    infer::PlacementRequest request;
    request.names = {"card"};
    request.cpu_moe = -1;
    request.expert_cache = 4 * expert_bytes / 2;
    infer::ModelOptions options;
    options.dtype = backend::Dtype::f32;
    infer::PlacedModel placed = infer::place_model(w, std::vector<backend::BackendPtr>{card}, request, options);
    placed.model->fill_homes(placed.model->home_stacks());
    std::string said;
    {
        infer::ExecContext ctx;
        infer::Sequence s = placed.model->make_sequence();
        const std::vector<uint32_t> prompt{1, 2, 3, 4, 5};
        infer::BatchEntry e{&s, prompt.data(), prompt.size(), true};
        placed.model->forward(ctx, &e, 1);
    }
    const core::LiveLine before = core::hold_live_line([&](const std::string& line) {
        if (line.find("expert cache: ") != std::string::npos && line.find(" waves, ") != std::string::npos) said = line;
    });
    placed.model.reset();
    core::hold_live_line(before);
    require(card->waves && card->fewer, "the prompt ran no step over a card's slots");
    require(said.find(", " + std::to_string(card->waves) + " waves, ") != std::string::npos,
            "a model's end counts other than the " + std::to_string(card->waves) + " waves its steps recorded: " + (said.empty() ? "no line" : said.substr(0, 160)));
}

// The tiny model with a DSpine drafter joined as dflash::normalize_beside leaves it: 2 layers of 2 query heads and 1 KV head `DD` wide, a block of 4 rows, 3 candidates a row and a window of 3.
gguf::GGUFModel tiny_dspine(uint64_t DD = 4) {
    return tiny([DD](gguf::GGUFModel& m) {
        set(m, "context_length", 512);
        for (const auto& kv : std::vector<std::pair<std::string, uint64_t>>{{"block_count", 2}, {"block_size", 4}, {"selector_top_k", 3}, {"attention.head_count", 2},
                                                                            {"attention.head_count_kv", 1}, {"attention.key_length", DD}, {"feed_forward_length", 6},
                                                                            {"attention.sliding_window", 3}, {"mask_token_id", 1}})
            set(m, "dflash." + kv.first, kv.second);
        booleans(m, "dflash.attention.sliding_window_pattern", {true, true});
        meta(m, "dflash.attention.causal")->vtype = gguf::V_BOOL;
        meta(m, "dflash.attention.causal")->b = true;
        for (const auto& list : std::vector<std::pair<std::string, std::vector<uint64_t>>>{{"dflash.target_layers", {1, 2}}, {"dflash.rope.dimension_sections", {DD / 2, 0, 0, 0}}}) {
            gguf::MetaValue* v = meta(m, list.first);
            v->vtype = gguf::V_ARRAY;
            v->u = gguf::V_UINT32;
            v->arr.clear();
            for (uint64_t x : list.second) {
                gguf::MetaValue e;
                e.vtype = gguf::V_UINT32;
                e.u = x;
                v->arr.push_back(e);
            }
        }
        constexpr uint64_t DH = 2, DKV = 1, DF = 6, CODES = 5, ROUTES = 3;
        add_tensor(m, "dflash.fc.weight", {2 * E, E});
        add_tensor(m, "dflash.enc.output_norm.weight", {E}, 0.1f, 1.0f);
        add_tensor(m, "dflash.output_norm.weight", {E}, 0.1f, 1.0f);
        add_tensor(m, "dflash.dspine_codebook.weight", {CODES, VOCAB});
        add_tensor(m, "dflash.dspine_gate.weight", {CODES, ROUTES});
        add_tensor(m, "dflash.dspine_pred_gate.weight", {CODES, ROUTES});
        add_tensor(m, "dflash.dspine_prev.weight", {CODES, ROUTES});
        add_tensor(m, "dflash.dspine_gate.bias", {ROUTES}, 0.1f);
        for (int l = 0; l < 2; ++l) {
            const std::string pre = "dflash.blk." + std::to_string(l) + ".";
            add_tensor(m, pre + "attn_norm.weight", {E}, 0.1f, 1.0f);
            add_tensor(m, pre + "attn_q.weight", {E, DH * DD});
            add_tensor(m, pre + "attn_k.weight", {E, DKV * DD});
            add_tensor(m, pre + "attn_v.weight", {E, DKV * DD});
            add_tensor(m, pre + "attn_q_norm.weight", {DD}, 0.1f, 1.0f);
            add_tensor(m, pre + "attn_k_norm.weight", {DD}, 0.1f, 1.0f);
            add_tensor(m, pre + "attn_output.weight", {DH * DD, E});
            add_tensor(m, pre + "ffn_norm.weight", {E}, 0.1f, 1.0f);
            add_tensor(m, pre + "ffn_gate.weight", {E, DF});
            add_tensor(m, pre + "ffn_up.weight", {E, DF});
            add_tensor(m, pre + "ffn_down.weight", {DF, E});
            add_tensor(m, pre + "dspine_read.weight", {E, CODES});
            add_tensor(m, pre + "dspine_write.weight", {ROUTES, E});
        }
    });
}

struct NoChainPick : backend::CpuBackend {
    bool implements(backend::Op op) const override { return op != backend::Op::chain_pick; }
};

// Drafts equal within the F32 rounding of another pass shape: the same ids, logits within 1e-4.
bool close(const Drafted& a, const Drafted& b) {
    if (a.ids != b.ids || a.logits.size() != b.logits.size()) return false;
    for (size_t i = 0; i < a.logits.size(); ++i)
        if (!(std::fabs(a.logits[i] - b.logits[i]) <= 1e-4f)) return false;
    return true;
}

// --yarn 4 reaches the DSpine drafter's rope tables (2 and 3) as the target's: its 4-wide head's slow pair turns at 0.01 / 4 and both tables scale by 0.1 ln 4 + 1, as docs/CLI.md says of a draft model.
void dspine_yarn() {
    const gguf::GGUFModel file = tiny_dspine();
    for (const bool yarn : {false, true}) {
        infer::rope::Request request;
        if (yarn) request.factor = 4.0f;
        const infer::ModelWeights w = infer::gguf_weights(file, request);
        std::vector<std::vector<float>> tables(4);
        const size_t positions = 200;
        tables[2].resize(positions * 2), tables[3].resize(positions * 2);
        w.arch->fill_tables(tables, w.tensors);
        const double slow = yarn ? 0.01 / 4 : 0.01, scale = yarn ? 0.1 * std::log(4.0) + 1 : 1;
        for (size_t pos : {size_t(0), size_t(100), size_t(199)})
            require(std::fabs(tables[2][pos * 2 + 1] - std::cos(double(pos) * slow) * scale) < 1e-5 && std::fabs(tables[3][pos * 2 + 1] - std::sin(double(pos) * slow) * scale) < 1e-5 &&
                        std::fabs(tables[2][pos * 2] - std::cos(double(pos)) * scale) < 1e-5,
                    std::string("the DSpine drafter's rope ") + (yarn ? "ignores --yarn 4" : "differs from the unscaled one") + " at position " + std::to_string(pos));
    }
}

// A DSpine block over the context rows a history keeps (docs/SPECULATIVE.md, section 11), as docs/TESTS.md lists under arch-qwen35.
void dspine_block() {
    const gguf::GGUFModel file = tiny_dspine();
    infer::ModelOptions options;
    options.state_slots = 8;
    options.checkpoint_slots = 2;
    options.mark_slots = 1;
    options.mark_rows = 5;
    options.kv_tokens = 8 * 128; // two histories, a fork and a fresh history live at once, each of up to two CPU blocks
    options.kv_k = options.kv_v = backend::kv_type_of("f32");
    const infer::ModelWeights w = infer::gguf_weights(file);
    const infer::ModelPlan plan = infer::plan_model(w, true);
    require(plan.draft_block == 3 && plan.draft_anchor == 1 && plan.draft_window == 3, "a DSpine block of 4 rows plans otherwise than 3 drafts after an anchor in a window of 3");
    infer::Model model(w, plan, {backend::make_cpu_backend()}, infer::Placement{}, options);
    std::vector<uint32_t> prompt(140);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (uint32_t)((i * 7 + 3) % VOCAB);
    const size_t N = 136;
    const uint32_t last = 9;
    infer::ExecContext ctx;
    const auto feed = [&](infer::Sequence& s, size_t from, size_t n, size_t extent, bool context = true, bool keep = false) {
        infer::BatchEntry e{&s, prompt.data() + from, n, false};
        e.extent = extent;
        e.context = context;
        e.keep = keep;
        model.forward(ctx, &e, 1);
    };
    const auto fresh = [&](size_t n) {
        infer::Sequence s = model.make_sequence();
        feed(s, 0, n, n);
        return drafted(model, s, prompt[n], 3);
    };
    infer::Sequence s = model.make_sequence();
    feed(s, 0, N, N);
    const Drafted whole = drafted(model, s, last, 3);
    require(whole.ids.size() == 3 && whole.logits.size() == 3 * VOCAB, "a DSpine block of 4 rows gave other than 3 drafts");
    require(drafted(model, s, last, 3) == whole, "a second draft of the same history drafts otherwise");
    require(drafted(model, s, last, 2).ids == std::vector<uint32_t>(whole.ids.begin(), whole.ids.begin() + 2), "a shorter ask drafts other ids than the block's first");
    // A prompt whose first slice reaches no draft's window leaves its context rows out and drafts as the prompt fed whole.
    infer::Sequence sliced = model.make_sequence();
    feed(sliced, 0, 120, N, false);
    feed(sliced, 120, 8, N, true, true);
    feed(sliced, 128, N - 128, N);
    require(close(drafted(model, sliced, last, 3), whole), "a prompt in slices drafts otherwise than whole");
    // A verify retracted below the block's rows leaves stale rows at the next block's positions, which the block writes before it reads them.
    require(model.mark(s), "a mark was refused");
    infer::BatchEntry e{&s, prompt.data() + N, 4, true};
    e.every_logits = true;
    e.extent = 1;
    model.forward(ctx, &e, 1);
    require(model.retract(s, N + 1) == N + 1, "a retract inside the verify missed its length");
    require(close(drafted(model, s, prompt[N + 1], 3), fresh(N + 1)), "a draft after a retract drafts otherwise than the history fed whole");
    // A fork at the checkpoint below the window of the history's end, fed on, drafts as the history fed whole, and the history it shares blocks with drafts as before.
    infer::Sequence f = model.fork(sliced, 128);
    feed(f, 128, 4, 132);
    require(close(drafted(model, f, prompt[132], 3), fresh(132)), "a fork at a checkpoint drafts otherwise than the history fed whole");
    require(close(drafted(model, sliced, last, 3), whole), "a fork's draft changed the drafts of the history it shares blocks with");
    refuses("a backend without chain_pick", "the embedded drafter needs chain_pick, which the backend of its device does not implement",
            [&] { infer::Model refused(w, plan, {std::make_shared<NoChainPick>()}, infer::Placement{}, options); });
}

// A CPU backend that holds every rope over a whole head, the drafter's here, to each row's first position, its start in the text, in every pair.
struct StartsOnly : backend::CpuBackend {
    size_t image_ropes = 0;
    void norm_rope_partial(backend::Slice dst, backend::CSlice src, size_t rows, size_t src_stride, size_t src_head_stride, size_t heads, size_t head_dim, size_t rope_dim,
                           backend::CSlice w, float eps, backend::CSlice cos, backend::CSlice sin, const uint32_t* pos, const backend::RopeForm& form,
                           backend::RopeStreams streams) override {
        if (rope_dim == head_dim && streams.count > 1) {
            ++image_ropes;
            for (size_t j = 0; j < rope_dim / 2; ++j)
                require(streams.of[j] == 0, "pair " + std::to_string(j) + " of a drafter " + std::to_string(head_dim) + " wide turns by position " + std::to_string(streams.of[j]) + " of an image's row");
        }
        backend::CpuBackend::norm_rope_partial(dst, src, rows, src_stride, src_head_stride, heads, head_dim, rope_dim, w, eps, cos, sin, pos, form, streams);
    }
};

// A sidecar's drafter beside an image: its context rows turn by its own sections, every pair by the row's start, at the target's two rotated pairs and at a head that rotates more pairs than the target.
void dspine_image() {
    for (const uint64_t width : {uint64_t(4), uint64_t(8)}) {
        const gguf::GGUFModel file = tiny_dspine(width);
        infer::ModelOptions options;
        options.kv_tokens = 128;
        options.state_slots = 2;
        const infer::ModelWeights w = infer::gguf_weights(file);
        const auto device = std::make_shared<StartsOnly>();
        infer::Model model(w, infer::plan_model(w, true), {device}, infer::Placement{}, options);
        std::vector<uint32_t> prompt(20);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t((i * 7 + 3) % VOCAB);
        infer::MediaRun image;
        image.first = 5;
        image.rows = 6;
        image.grid_h = 2;
        image.grid_w = 3;
        std::vector<float> rows(image.rows * E);
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = float(int(i * 13 % 23) - 11) / 16.0f;
        image.encoded = std::make_shared<const std::vector<float>>(std::move(rows));
        infer::Sequence s = model.make_sequence();
        model.add_media(s, image);
        infer::BatchEntry e{&s, prompt.data(), prompt.size(), false};
        e.extent = prompt.size();
        infer::ExecContext ctx;
        model.forward(ctx, &e, 1);
        require(drafted(model, s, 9, 3).ids.size() == 3, "a drafter " + std::to_string(width) + " wide gave other than 3 drafts after an image");
        require(device->image_ropes == 2, "the drafter's two layers rotated the image's pass " + std::to_string(device->image_ropes) + " times");
    }
}

// A prompt in slices of 1, 3 and 16, and its decode, give the bytes of the prompt in one pass; two sequences in one pass give each one's bytes alone.
void slices(const gguf::GGUFModel& m, backend::Dtype dtype = backend::Dtype::f32) {
    const infer::ModelWeights w = infer::gguf_weights(m);
    const std::vector<uint32_t> ids = {7, 3, 11, 30, 2, 19, 5, 8, 13, 21, 1, 17, 4};
    std::vector<std::vector<float>> runs;
    for (int ubatch : {16, 1, 3}) {
        infer::ModelOptions options;
        options.dtype = dtype;
        infer::Model model(w, backend::make_cpu_backend(), options);
        model.set_ubatch(ubatch);
        std::vector<float> out = model.prefill(ids);
        for (uint32_t t : {9u, 14u, 27u}) {
            const std::vector<float> next = step_row(model, (int)t);
            out.insert(out.end(), next.begin(), next.end());
        }
        runs.push_back(out);
    }
    require(same(runs[1], runs[0]) && same(runs[2], runs[0]), "a prompt's slices or its decode differ from one pass");

    infer::ModelOptions options;
    options.dtype = dtype;
    options.state_slots = 2;
    options.kv_tokens = 2 * 128;
    infer::Model model(w, backend::make_cpu_backend(), options);
    const std::vector<float> alone_a = model.prefill(ids);
    model.reset();
    const std::vector<float> alone_b = model.prefill({ids.begin(), ids.begin() + 5});
    model.reset();
    infer::Sequence a = model.make_sequence(), b = model.make_sequence();
    infer::ExecContext ctx;
    const infer::BatchEntry both[] = {{&a, ids.data(), ids.size(), true}, {&b, ids.data(), 5, true}};
    model.forward(ctx, both, 2);
    require(!std::memcmp(ctx.logits(0), alone_a.data(), VOCAB * sizeof(float)) && !std::memcmp(ctx.logits(1), alone_b.data(), VOCAB * sizeof(float)),
            "two sequences in one pass differ from each alone");
    model.reset(a);
    model.reset(b);
}

// Two CPU backends, the first stage holding only a linear-attention layer, which keeps a state and no KV, give one CPU's bytes: a prompt, decode steps and two sequences in one pass.
// With `ffn_apart` every layer's feed-forward part runs on the second backend and its mixer on the first, as experts on the CPU beside a device run.
void split_with_a_stage_of_states(const gguf::GGUFModel& m, bool ffn_apart = false, backend::Dtype dtype = backend::Dtype::f32) {
    const infer::ModelWeights w = infer::gguf_weights(m);
    infer::ModelOptions options;
    options.dtype = dtype;
    options.state_slots = 2;
    options.kv_tokens = 2 * 128;
    infer::Model one(w, backend::make_cpu_backend(), options);
    infer::Placement place;
    place.mixer_device = place.ffn_device = {0, 1, 1, 1};
    if (ffn_apart) {
        place.mixer_device = {0, 0, 0, 0};
        place.ffn_device = {1, 1, 1, 1};
    }
    place.embed_device = 0;
    place.output_device = 1;
    infer::Model two(w, {backend::make_cpu_backend(), backend::make_cpu_backend()}, place, options);
    require(two.kv_pools() == 1 && one.kv_pools() == 1 && (ffn_apart || two.stage_count() == 2), "a stage of states given a KV storage");
    for (int ubatch : {1, 3, 16}) {
        one.set_ubatch(ubatch);
        two.set_ubatch(ubatch);
        one.reset();
        two.reset();
        const std::vector<uint32_t> ids = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        require(same(one.prefill(ids), two.prefill(ids)), "a split's prompt differs at ubatch " + std::to_string(ubatch));
        for (uint32_t t : {1u, 2u, 3u}) require(same(step_row(one, (int)t), step_row(two, (int)t)), "a split's decode differs");
        require(one.kv_used_bytes() == two.kv_used_bytes() && one.n_tokens() == two.n_tokens(), "a split's counters differ");
    }
    one.reset();
    two.reset();
    const std::vector<uint32_t> ids = {4, 8, 15, 16, 23, 31};
    infer::Sequence a = one.make_sequence(), b = one.make_sequence(), c = two.make_sequence(), d = two.make_sequence();
    infer::ExecContext x, y;
    const infer::BatchEntry warm_one{&a, ids.data(), 3, false}, warm_two{&c, ids.data(), 3, false};
    one.forward(x, &warm_one, 1);
    two.forward(y, &warm_two, 1);
    const infer::BatchEntry pass_one[] = {{&a, ids.data() + 3, 1, true}, {&b, ids.data(), 6, true, true}};
    const infer::BatchEntry pass_two[] = {{&c, ids.data() + 3, 1, true}, {&d, ids.data(), 6, true, true}};
    one.forward(x, pass_one, 2);
    two.forward(y, pass_two, 2);
    for (size_t r = 0; r < 7; ++r) require(!std::memcmp(x.logits(r), y.logits(r), VOCAB * sizeof(float)), "a split's two-sequence pass differs");
    one.reset(a);
    one.reset(b);
    two.reset(c);
    two.reset(d);
}

// A 200-token prompt in consecutive passes of 16 rows over the split whose first stage holds only a linear-attention layer's state (docs/MULTI-DEVICE.md, phase 4).
// Against prefill on one backend, bit for bit: the prompt's logits, the checkpoint the slice ending at 128 keeps and a decode step.
void split_continued(const gguf::GGUFModel& m) {
    const infer::ModelWeights w = infer::gguf_weights(m);
    infer::ModelOptions options;
    options.state_slots = 2;
    options.checkpoint_slots = 1;
    options.kv_tokens = 2 * 128;
    infer::Model one(w, backend::make_cpu_backend(), options);
    infer::Placement place;
    place.mixer_device = place.ffn_device = {0, 1, 1, 1};
    place.embed_device = 0;
    place.output_device = 1;
    infer::Model two(w, {backend::make_cpu_backend(), backend::make_cpu_backend()}, place, options);
    one.set_ubatch(16);
    two.set_ubatch(16);
    std::vector<uint32_t> ids(200);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t(1 + i * 7 % (VOCAB - 1));
    const std::vector<float> want = one.prefill(ids, 128);
    infer::ExecContext ctx;
    two.reserve_passes(ctx, 2, 16, 1);
    infer::Sequence q = two.make_sequence();
    std::vector<infer::BatchEntry> chunk;
    for (size_t i = 0; i < ids.size(); i += 16) {
        const size_t n = std::min<size_t>(16, ids.size() - i);
        infer::BatchEntry e{&q, ids.data() + i, n, i + n == ids.size()};
        e.extent = ids.size();
        e.keep = i + n == 128;
        chunk.push_back(e);
    }
    std::vector<float> got;
    for (size_t t = 0; t <= chunk.size(); ++t)
        for (size_t st = 0; st < 2; ++st) {
            if (t < st || t - st >= chunk.size()) continue;
            const size_t c = t - st, slot = c % 2;
            if (st == 0) two.begin_pass(ctx, slot, &chunk[c], 1, 0);
            two.run_pass_stage(ctx, slot, st);
            if (st == 0) continue;
            if (chunk[c].want_logits) got.assign(two.pass_logits(ctx, slot, 0), two.pass_logits(ctx, slot, 0) + VOCAB);
            two.end_pass(ctx, slot);
        }
    require(same(want, got), "a prompt in consecutive passes over a stage of states differs from one backend");
    require(q.length() == ids.size() && two.checkpoint(q) == std::optional<size_t>(128) && one.checkpoints_free() == 0,
            "a prompt in consecutive passes did not keep its state at 128 as prefill does");
    const uint32_t next = 9;
    const infer::BatchEntry step{&q, &next, 1, true};
    two.begin_pass(ctx, 0, &step, 1, 0);
    two.run_pass_stage(ctx, 0, 0);
    two.run_pass_stage(ctx, 0, 1);
    require(!std::memcmp(two.pass_logits(ctx, 0, 0), step_row(one, (int)next).data(), VOCAB * sizeof(float)), "a step after a prompt in consecutive passes differs from one backend");
    two.end_pass(ctx, 0);
    two.reset(q);
}

// In this fixture only the router projects E to X and only the shared gate E to 1.
// Hold their policy separately: a whole-model witness cannot show one projection silently using the default.
struct GatePolicy : moe::CountingCpu {
    backend::Dtype selected;
    size_t routers = 0, shared = 0;
    explicit GatePolicy(backend::Dtype dtype) : selected(dtype) { set_threads(1); }
    void matmul(backend::WeightView weight, backend::CSlice x, backend::Slice y,
                size_t nin, size_t nout, size_t rows, backend::RowRuns runs = {}, backend::Dtype dtype = backend::Dtype::f16) override {
        if (nin == E && nout == X) {
            require(dtype == backend::Dtype::f32, "router did not keep F32 inputs");
            ++routers;
        } else if (nin == E && nout == 1) {
            require(dtype == selected, "shared expert gate lost the selected dtype");
            ++shared;
        }
        backend::CpuBackend::matmul(weight, x, y, nin, nout, rows, runs, dtype);
    }
};

// qwen35moe: its refused keys, a routed layer's plan, and a prompt, its slices, two sequences and splits giving one pass's and one backend's bytes.
void experts() {
    auto read = [](const gguf::GGUFModel& m) { infer::gguf_weights(m); };
    auto moe_set = [](gguf::GGUFModel& m, const std::string& key, uint64_t value) {
        for (auto& kv : m.kv)
            if (kv.first == "qwen35moe." + key) kv.second.u = value;
    };
    refuses("no shared expert width", "missing metadata qwen35moe.expert_shared_feed_forward_length", [&] {
        gguf::GGUFModel m = routed(tiny());
        for (size_t i = 0; i < m.kv.size(); ++i)
            if (m.kv[i].first == "qwen35moe.expert_shared_feed_forward_length") m.kv.erase(m.kv.begin() + (long)i);
        read(m);
    });
    refuses("more experts a token than a layer has", "more experts per token than the layer has", [&] {
        gguf::GGUFModel m = routed(tiny());
        moe_set(m, "expert_used_count", X + 1);
        read(m);
    });
    refuses("another gating function", "unsupported expert gating function", [&] {
        gguf::GGUFModel m = routed(tiny());
        gguf::MetaValue v;
        v.vtype = gguf::V_UINT32;
        v.u = 2;
        m.kv.push_back({"qwen35moe.expert_gating_func", v});
        read(m);
    });

    const gguf::GGUFModel m = routed(tiny());
    const infer::ModelPlan p = infer::plan_model(infer::gguf_weights(m));
    // Planning reads only the storage tags here; these altered views are not executable quantized fixtures.
    for (const char* name : {"blk.0.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"}) {
        auto weights = infer::gguf_weights(m);
        for (auto& t : weights.tensors)
            if (t.name == name) t.type = quant::GGML_TYPE_Q8_0;
        const auto mixed = infer::plan_model(weights);
        for (size_t l = 0; l < mixed.layers.size(); ++l) {
            const auto& ops = mixed.layers[l].ops;
            const auto count = std::count_if(ops.begin(), ops.end(), [](const auto& u) {
                return u.part == infer::Part::ffn && u.op == backend::Op::mixed_experts;
            });
            const bool needed = (l == 0 && std::string(name) == "blk.0.ffn_gate_exps.weight") ||
                                (l == 1 && std::string(name) == "blk.1.ffn_up_exps.weight");
            require(count == (needed ? 1 : 0), "a routed layer's mixed gate/up capability differs from its projections");
        }
    }
    for (size_t l = 0; l < 4; ++l) {
        const infer::LayerPlan& layer = p.layers[l];
        const bool full = l % 2;
        require(layer.routed && layer.roles.size() == (full ? 16u : 19u), "routed layer " + std::to_string(l) + "'s roles");
        const size_t n_ops = layer.ops.size();
        require(n_ops >= 2 && layer.ops[n_ops - 2].part == infer::Part::ffn && layer.ops[n_ops - 2].op == backend::Op::sigmoid_mul, "the shared expert's gate op");
        require(layer.ops.back().part == infer::Part::ffn && layer.ops.back().op == backend::Op::routed_experts, "the routed products' op");
        for (const infer::Role& role : layer.roles) {
            if (role.part != infer::Part::ffn) continue;
            const bool stack = role.kind == infer::RoleKind::experts;
            require(role.stream == (stack ? infer::Stream::window : infer::Stream::copy), "role " + role.name + "'s stream");
        }
    }
    require(p.slots.size() == 14 && p.slots[9] == K * FE + FS && p.slots[10] == X && p.slots[11] == K && p.slots[13] == 1, "a routed model's slots");
    require(infer::gguf_weights(m).declared_dtype == backend::Dtype::bf16, "routed architecture dtype default");
    for (auto dtype : {backend::Dtype::f32, backend::Dtype::f16, backend::Dtype::bf16}) {
        auto backend = std::make_shared<GatePolicy>(dtype);
        infer::ModelOptions options;
        options.dtype = dtype;
        infer::Model model(infer::gguf_weights(m), backend, options);
        model.prefill({7, 3, 11});
        step_row(model, 9);
        // At f16 the generated row takes CpuBackend::moe_step's fused step, which runs its router and row gate in its own dispatch.
        const size_t calls = dtype == backend::Dtype::f16 ? 4 : 8;
        require(backend->routers == calls && backend->shared == calls, "gate policy check missed a layer or phase");
        require(backend->steps == 8 && backend->outside == 0, "a routed layer did not take one routed step a pass");
        // A qwen3moe model's routed layers too (tiny_qwen_moe), with a plain CPU backend's logits; the file outlives the models, whose weights view it.
        const gguf::GGUFModel f3 = tiny_qwen_moe(2, 128, false);
        const infer::ModelWeights q3 = infer::gguf_weights(f3);
        auto counting = std::make_shared<moe::CountingCpu>();
        auto one = backend::make_cpu_backend();
        one->set_threads(1);
        infer::Model counted(q3, counting, options), plain(q3, one, options);
        require(same(counted.prefill({7, 3, 11}), plain.prefill({7, 3, 11})) && same(step_row(counted, 9), step_row(plain, 9)), "a qwen3moe model's routed steps changed its logits");
        require(counting->steps == 4 && counting->outside == 0, "a qwen3moe routed layer did not take one routed step a pass");
        slices(m, dtype);
        split_with_a_stage_of_states(m, false, dtype);
        split_with_a_stage_of_states(m, true, dtype);
    }
}

} // namespace

// Two history layers, 0 and 2, on two CPU stages (docs/DEEPSEEK4.md, section 4.3): the first stage owns the tails and the second reads its pass's snapshot.
struct TwoLookups {
    std::shared_ptr<TokenHistoryLog> log = std::make_shared<TokenHistoryLog>(), alone_log = std::make_shared<TokenHistoryLog>();
    gguf::GGUFModel file = tiny([](gguf::GGUFModel& g) { set(g, "context_length", 512); });
    infer::ModelWeights weights = infer::gguf_weights(file), alone_weights = infer::gguf_weights(file);
    std::vector<backend::BackendPtr> cpus;
    std::unique_ptr<infer::Model> split, alone;
    explicit TwoLookups(const infer::ModelOptions& options) {
        use_token_history(weights, log, {0, 2});
        use_token_history(alone_weights, alone_log, {0, 2});
        for (int i = 0; i < 2; ++i) {
            cpus.push_back(backend::make_cpu_backend());
            cpus.back()->set_threads(1);
        }
        infer::Placement placement;
        placement.mixer_device = placement.ffn_device = {0, 0, 1, 1};
        placement.output_device = 1;
        split = std::make_unique<infer::Model>(weights, cpus, placement, options);
        auto one = backend::make_cpu_backend();
        one->set_threads(1);
        alone = std::make_unique<infer::Model>(alone_weights, std::move(one), options);
        require(split->stage_count() == 2 && split->pipelined(), "the two history layers are not on two pipelined stages");
    }
    // Calls [from, from + n) of the split's log, each on the CPU of its stage, with these entries' current and preceding IDs.
    void expect(size_t from, const std::vector<size_t>& stage, const std::vector<std::vector<std::vector<uint32_t>>>& current,
                const std::vector<std::vector<std::vector<uint32_t>>>& previous, const std::string& what) const {
        require(log->calls.size() == from + stage.size(), what + ": the history layers ran another number of times");
        for (size_t i = 0; i < stage.size(); ++i) {
            const TokenHistoryCall& c = log->calls[from + i];
            require(c.b == cpus[stage[i]].get() && c.previous_count == 2 && c.current == current[i] && c.previous == previous[i],
                    what + ": call " + std::to_string(i) + " saw other IDs or ran on another stage");
        }
    }
    // A pass through every stage of a reserved context's slot, ended.
    void run(infer::ExecContext& ctx, size_t slot, infer::BatchEntry* entries, size_t n) const {
        split->begin_pass(ctx, slot, entries, n, 0);
        for (size_t s = 0; s < split->stage_count(); ++s) split->run_pass_stage(ctx, slot, s);
        split->end_pass(ctx, slot);
    }
};

std::vector<uint32_t> run_ids(uint32_t first, size_t n) {
    std::vector<uint32_t> ids(n);
    for (size_t i = 0; i < n; ++i) ids[i] = (first + (uint32_t)i) % (uint32_t)VOCAB;
    return ids;
}

// A prompt's chunk B begun once chunk A has committed its first stage, and run there before A's second history layer runs: A's second layer still reads A's own snapshot, and B's both read A's last IDs.
// Then passes of different sequences overlap, one of them of two entries, and each sequence's logits are those of one CPU fed the same passes.
void token_history_overlapping_passes() {
    infer::ModelOptions options;
    options.state_slots = 4;
    TwoLookups t(options);
    infer::Model& m = *t.split;
    infer::ExecContext ctx;
    m.reserve_passes(ctx, 2, 16, 4);
    const std::vector<uint32_t> P = run_ids(1, 10);
    infer::Sequence q = m.make_sequence();
    infer::BatchEntry a{&q, P.data(), 4, false}, b{&q, P.data() + 4, 3, false}, c{&q, P.data() + 7, 3, true};
    a.extent = b.extent = c.extent = P.size();
    m.begin_pass(ctx, 0, &a, 1, 0);
    m.run_pass_stage(ctx, 0, 0);
    m.begin_pass(ctx, 1, &b, 1, 0);
    m.run_pass_stage(ctx, 1, 0);
    m.run_pass_stage(ctx, 0, 1);
    m.end_pass(ctx, 0);
    m.run_pass_stage(ctx, 1, 1);
    m.end_pass(ctx, 1);
    const std::vector<uint32_t> A(P.begin(), P.begin() + 4), B(P.begin() + 4, P.begin() + 7), C(P.begin() + 7, P.end());
    t.expect(0, {0, 0, 1, 1}, {{A}, {B}, {A}, {B}}, {{{31u, 31u}}, {{P[2], P[3]}}, {{31u, 31u}}, {{P[2], P[3]}}}, "chunk B begun inside chunk A");
    m.begin_pass(ctx, 0, &c, 1, 0);
    m.run_pass_stage(ctx, 0, 0);
    m.run_pass_stage(ctx, 0, 1);
    const std::vector<float> split_c(m.pass_logits(ctx, 0, 0), m.pass_logits(ctx, 0, 0) + VOCAB);
    m.end_pass(ctx, 0);
    t.expect(4, {0, 1}, {{C}, {C}}, {{{P[5], P[6]}}, {{P[5], P[6]}}}, "the chunk after them");
    infer::Sequence lone = t.alone->make_sequence();
    infer::ExecContext own;
    for (infer::BatchEntry e : {a, b, c}) {
        e.seq = &lone;
        t.alone->forward(own, &e, 1);
    }
    require(!std::memcmp(own.logits(0), split_c.data(), VOCAB * sizeof(float)), "a prompt in overlapping chunks differs from one CPU");

    // x's pass waits at its second stage while y's runs its first, then a pass of both runs ahead of z's.
    const std::vector<uint32_t> X = run_ids(20, 4), Y = run_ids(40, 3), Z = run_ids(60, 2);
    infer::Sequence x = m.make_sequence(), y = m.make_sequence(), z = m.make_sequence();
    const size_t from = t.log->calls.size();
    infer::BatchEntry x0{&x, X.data(), 3, false}, y0{&y, Y.data(), 2, false};
    m.begin_pass(ctx, 0, &x0, 1, 0);
    m.run_pass_stage(ctx, 0, 0);
    m.begin_pass(ctx, 1, &y0, 1, 0);
    m.run_pass_stage(ctx, 1, 0);
    m.run_pass_stage(ctx, 0, 1);
    m.end_pass(ctx, 0);
    m.run_pass_stage(ctx, 1, 1);
    m.end_pass(ctx, 1);
    infer::BatchEntry both[] = {{&x, X.data() + 3, 1, true}, {&y, Y.data() + 2, 1, true}};
    infer::BatchEntry z0{&z, Z.data(), 2, true};
    m.begin_pass(ctx, 0, both, 2, 0);
    m.run_pass_stage(ctx, 0, 0);
    m.begin_pass(ctx, 1, &z0, 1, 2);
    m.run_pass_stage(ctx, 1, 0);
    m.run_pass_stage(ctx, 0, 1);
    m.run_pass_stage(ctx, 1, 1);
    std::vector<std::vector<float>> rows;
    for (size_t i = 0; i < 2; ++i) rows.emplace_back(m.pass_logits(ctx, 0, i), m.pass_logits(ctx, 0, i) + VOCAB);
    rows.emplace_back(m.pass_logits(ctx, 1, 0), m.pass_logits(ctx, 1, 0) + VOCAB);
    m.end_pass(ctx, 0);
    m.end_pass(ctx, 1);
    const std::vector<uint32_t> x3{X[3]}, y2{Y[2]}, X3(X.begin(), X.begin() + 3), Y2(Y.begin(), Y.begin() + 2);
    t.expect(from, {0, 0, 1, 1, 0, 0, 1, 1}, {{X3}, {Y2}, {X3}, {Y2}, {x3, y2}, {Z}, {x3, y2}, {Z}},
             {{{31u, 31u}}, {{31u, 31u}}, {{31u, 31u}}, {{31u, 31u}}, {{X[1], X[2]}, {Y[0], Y[1]}}, {{31u, 31u}}, {{X[1], X[2]}, {Y[0], Y[1]}}, {{31u, 31u}}},
             "overlapping passes");
    infer::Sequence lx = t.alone->make_sequence(), ly = t.alone->make_sequence(), lz = t.alone->make_sequence();
    infer::BatchEntry lone_firsts[] = {{&lx, X.data(), 3, false}, {&ly, Y.data(), 2, false}};
    for (infer::BatchEntry& e : lone_firsts) t.alone->forward(own, &e, 1);
    infer::BatchEntry lone_both[] = {{&lx, X.data() + 3, 1, true}, {&ly, Y.data() + 2, 1, true}};
    t.alone->forward(own, lone_both, 2);
    for (size_t i = 0; i < 2; ++i) require(!std::memcmp(own.logits(i), rows[i].data(), VOCAB * sizeof(float)), "a pass of two entries in flight differs from one CPU");
    infer::BatchEntry lone_z{&lz, Z.data(), 2, true};
    t.alone->forward(own, &lone_z, 1);
    require(!std::memcmp(own.logits(0), rows[2].data(), VOCAB * sizeof(float)), "a pass behind another in flight differs from one CPU");
    for (infer::Sequence* s : {&q, &x, &y, &z}) m.reset(*s);
    for (infer::Sequence* s : {&lone, &lx, &ly, &lz}) t.alone->reset(*s);
}

// A rerun split over two devices whose first part fails, in the call that hands it over or, `refused`, before it runs: the retract throws its error, and the history's end waits for no part that never ran (issues 1312 and 2227).
struct FailingConv : backend::CpuBackend {
    bool fail = false;
    void causal_conv_silu(backend::Slice y, backend::CSlice x, backend::CSlice w, size_t layer, const backend::StateView* views, size_t n_views) override {
        if (fail) throw std::runtime_error("the convolution fails");
        backend::CpuBackend::causal_conv_silu(y, x, w, layer, views, n_views);
    }
};

// A wait for a part that never ran would never end, so the wait itself is the failure.
void no_part_waits(infer::Model& m, const char* what = "a failed hand-over") {
    m.on_stage_wait([what](bool begins) {
        if (!begins) return;
        std::fprintf(stderr, "FAIL: %s: the history waits for a part that never ran\n", what);
        std::_Exit(1);
    });
}

void failed_split_rerun(bool refused) {
    const gguf::GGUFModel g = tiny();
    const infer::ModelWeights w = infer::gguf_weights(g);
    infer::ModelOptions o;
    o.state_slots = 4;
    o.mark_slots = 2;
    o.mark_rows = 4;
    o.kv_tokens = 256;
    infer::Placement place;
    place.mixer_device = place.ffn_device = {0, 1, 1, 1};
    place.embed_device = 0;
    place.output_device = 1;
    auto first = std::make_shared<FailingConv>();
    infer::Model m(w, {first, backend::make_cpu_backend()}, place, o);
    infer::ExecContext ctx;
    infer::Sequence s = m.make_sequence();
    const uint32_t prompt[3] = {1, 2, 3}, verify[4] = {4, 5, 6, 7};
    const infer::BatchEntry pe{&s, prompt, 3, true};
    m.forward(ctx, &pe, 1);
    require(m.mark(s), "a split rerun that fails: the mark was refused");
    infer::BatchEntry ve{&s, verify, 4, true, true};
    ve.extent = 1;
    m.forward(ctx, &ve, 1);
    first->fail = true;
    no_part_waits(m);
    const std::string want = refused ? "the hand-over fails" : "the convolution fails";
    size_t parts = 0;
    std::string error;
    try {
        m.retract(s, 5, [&](infer::Model::StageItem it) {
            ++parts;
            if (refused) throw std::runtime_error(want);
            it.run();
        });
    } catch (const std::exception& e) {
        error = e.what();
    }
    require(parts == 1 && error == want, "a split rerun that fails: " + std::to_string(parts) + " parts were handed over and it threw \"" + error + "\"");
    m.reset(s);
    first->fail = false;
    m.forward(ctx, &pe, 1);
}

// A mark right after a retract whose rerun has yet to run on the stages' threads waits for none of its parts and takes no second mark or slot: the next verify, recorded behind the parts, gives the bits of the history read without drafts.
void marked_before_the_rerun() {
    const gguf::GGUFModel g = tiny();
    const infer::ModelWeights w = infer::gguf_weights(g);
    infer::ModelOptions o;
    o.state_slots = 1;
    o.mark_slots = 1;
    o.mark_rows = 4;
    o.kv_tokens = 256;
    infer::Placement place;
    place.mixer_device = place.ffn_device = {0, 1, 1, 1};
    place.embed_device = 0;
    place.output_device = 1;
    infer::Model m(w, {backend::make_cpu_backend(), backend::make_cpu_backend()}, place, o), lone(w, {backend::make_cpu_backend()}, infer::Placement{}, o);
    infer::ExecContext ctx, own;
    infer::Sequence s = m.make_sequence(), q = lone.make_sequence();
    const std::vector<uint32_t> prompt{1, 2, 3};
    const infer::BatchEntry pe{&s, prompt.data(), 3, true}, pq{&q, prompt.data(), 3, true};
    m.forward(ctx, &pe, 1);
    lone.forward(own, &pq, 1);
    std::vector<infer::Model::StageItem> parts;
    const auto run_parts = [&] {
        for (auto& it : parts) it.run();
        parts.clear();
    };
    no_part_waits(m, "a mark behind a rerun");
    for (uint32_t round = 0; round < 4; ++round) {
        const size_t at = s.length(), kept = 1 + round % 3;
        require(m.mark(s), "round " + std::to_string(round) + ": a mark behind a rerun's parts was refused");
        run_parts();
        const std::vector<uint32_t> verify{4 + round, 5 + round, 6 + round, 7 + round};
        infer::BatchEntry ve{&s, verify.data(), 4, true, true};
        ve.extent = 1;
        m.forward(ctx, &ve, 1);
        for (size_t i = 0; i < kept; ++i) {
            const infer::BatchEntry e{&q, verify.data() + i, 1, true};
            lone.forward(own, &e, 1);
            require(!std::memcmp(own.logits(0), ctx.logits(i), VOCAB * sizeof(float)), "round " + std::to_string(round) + ": row " + std::to_string(i) + " of a verify behind a rerun differs from the history read without drafts");
        }
        require(m.retract(s, at + kept, [&](infer::Model::StageItem it) { parts.push_back(std::move(it)); }) == at + kept, "a partial accept reached another length");
        require(parts.size() == 2, "a rerun over two devices gave " + std::to_string(parts.size()) + " parts");
    }
    run_parts();
    m.on_stage_wait({});
    m.reset(s);
    infer::Sequence next = m.make_sequence();
    const infer::BatchEntry ne{&next, prompt.data(), 3, true};
    m.forward(ctx, &ne, 1);
    require(m.mark(next), "the marks taken over were not given back with their history");
    lone.reset(q);
}

// A CPU whose submissions are done only once waited for, which notes at its largest allocation the last one waited for by then.
struct LateCpu : backend::CpuBackend {
    std::atomic<backend::Ticket> last{0}, waited{0};
    size_t largest = 0;
    backend::Ticket by_then = 0;
    backend::Ticket submit() override { return last = CpuBackend::submit(); }
    bool done(backend::Ticket t) noexcept override { return t <= waited; }
    void wait(backend::Ticket t) noexcept override { waited = std::max<backend::Ticket>(waited, t); }
    backend::BufferPtr alloc(size_t bytes, backend::Memory where = backend::Memory::device) override {
        if (bytes > largest) largest = bytes, by_then = waited;
        return CpuBackend::alloc(bytes, where);
    }
};

// The model's own context grows only once the rerun recorded in it is done, whether the rerun ran at the retract or as a part handed over.
void growth_waits_for_the_rerun(bool deferred) {
    const gguf::GGUFModel g = tiny();
    const infer::ModelWeights w = infer::gguf_weights(g);
    infer::ModelOptions o;
    o.state_slots = 2;
    o.mark_slots = 1;
    o.mark_rows = 4;
    o.kv_tokens = 256;
    auto late = std::make_shared<LateCpu>();
    infer::Model m(w, {late}, infer::Placement{}, o);
    infer::ExecContext ctx;
    infer::Sequence s = m.make_sequence();
    const uint32_t prompt[3] = {1, 2, 3}, verify[4] = {4, 5, 6, 7};
    const infer::BatchEntry pe{&s, prompt, 3, true};
    m.forward(ctx, &pe, 1);
    require(m.mark(s), "a growth behind a rerun: the mark was refused");
    infer::BatchEntry ve{&s, verify, 4, true, true};
    ve.extent = 1;
    m.forward(ctx, &ve, 1);
    const backend::Ticket before = late->last;
    if (deferred) m.retract(s, 5, [](infer::Model::StageItem it) { it.run(); });
    else m.retract(s, 5);
    const backend::Ticket rerun = late->last;
    require(rerun > before && late->waited < rerun, "a growth behind a rerun: the retract recorded no rerun or waited for it");
    late->largest = 0;
    std::vector<uint32_t> longer(40);
    for (size_t i = 0; i < longer.size(); ++i) longer[i] = uint32_t(i % VOCAB);
    m.prefill(longer);
    require(late->largest && late->by_then >= rerun, std::string("a growth of the context did not wait for a rerun ") + (deferred ? "handed over" : "in place") + ": submission " + std::to_string(late->by_then) +
                                                         " was the last waited for, the rerun's is " + std::to_string(rerun));
}

// A client that goes away behind a mark that took over a queued rerun's hold, with the only state slot and the only mark held: the reset waits for the rerun, which runs or fails, and the next request marks and gives a fresh model's bits.
void gone_behind_the_mark(bool fails) {
    const gguf::GGUFModel g = tiny();
    const infer::ModelWeights w = infer::gguf_weights(g);
    infer::ModelOptions o;
    o.state_slots = 1;
    o.mark_slots = 1;
    o.mark_rows = 4;
    o.kv_tokens = 256;
    const std::string what = std::string("a client gone behind a mark whose rerun ") + (fails ? "fails" : "runs");
    auto conv = std::make_shared<FailingConv>();
    infer::Model m(w, {conv}, infer::Placement{}, o), lone(w, {backend::make_cpu_backend()}, infer::Placement{}, o);
    const std::vector<uint32_t> prompt{1, 2, 3}, verify{4, 5, 6, 7}, again{9, 8, 7, 6};
    const auto verified = [&](infer::Model& model, infer::ExecContext& ctx, infer::Sequence& s, const std::vector<uint32_t>& rows) {
        const infer::BatchEntry pe{&s, prompt.data(), prompt.size(), true};
        model.forward(ctx, &pe, 1);
        require(model.mark(s), what + ": a mark was refused");
        infer::BatchEntry ve{&s, rows.data(), rows.size(), true, true};
        ve.extent = 1;
        model.forward(ctx, &ve, 1);
        return std::vector<float>(ctx.logits(0), ctx.logits(0) + rows.size() * VOCAB);
    };
    infer::ExecContext ctx, own;
    infer::Sequence s = m.make_sequence();
    verified(m, ctx, s, verify);
    std::vector<infer::Model::StageItem> parts;
    m.retract(s, 5, [&](infer::Model::StageItem it) { parts.push_back(std::move(it)); });
    require(parts.size() == 1 && m.mark(s), what + ": the mark behind the rerun was refused");
    std::atomic<bool> waits{false};
    m.on_stage_wait([&](bool begins) { waits = waits || begins; });
    conv->fail = fails;
    size_t ran = 0, failed = 0;
    std::thread stage([&] {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!waits && std::chrono::steady_clock::now() < until) std::this_thread::yield();
        // A failed part throws to the thread that runs it, as the scheduler's takes it.
        for (auto& it : parts) try { it.run(), ++ran; } catch (const std::exception&) { ++failed; }
    });
    m.reset(s);
    stage.join();
    require(fails ? failed == 1 && !ran : ran == 1 && !failed, what + ": the rerun ended the other way");
    m.on_stage_wait({});
    conv->fail = false;
    require(waits, what + ": the reset did not wait for the rerun");
    infer::Sequence next = m.make_sequence(), q = lone.make_sequence();
    require(verified(m, ctx, next, again) == verified(lone, own, q, again), what + ": the next request differs from one on a fresh model");
    require(m.retract(next, 4) == 4, what + ": the next request's accept reached another length");
}

// A copy to host memory, its allocation alone and its restore, each with a part refused before it runs: each throws and waits for no part, the refused copy gives back every slab it counted, and the same call then works.
void refused_host_parts() {
    const gguf::GGUFModel g = tiny();
    const infer::ModelWeights w = infer::gguf_weights(g);
    infer::ModelOptions o;
    o.state_slots = 4;
    o.checkpoint_slots = 2;
    o.kv_tokens = 256;
    infer::Placement place;
    place.mixer_device = place.ffn_device = {0, 1, 1, 1};
    place.embed_device = 0;
    place.output_device = 1;
    infer::Model m(w, {backend::make_cpu_backend(), backend::make_cpu_backend()}, place, o);
    infer::ExecContext ctx;
    infer::Sequence s = m.make_sequence();
    const uint32_t prompt[3] = {1, 2, 3};
    const infer::BatchEntry pe{&s, prompt, 3, true};
    m.forward(ctx, &pe, 1);
    require(m.keep(s), "a refused restore: the live state was not kept");
    no_part_waits(m);
    const infer::Model::Defer refuse = [](infer::Model::StageItem) { throw std::runtime_error("the hand-over fails"); };
    const infer::Model::Defer run = [](infer::Model::StageItem it) { it.run(); };
    const auto refused = [&](const char* what, const std::function<void()>& call) {
        std::string error;
        try {
            call();
        } catch (const std::exception& e) {
            error = e.what();
        }
        require(error == "the hand-over fails", std::string("a refused ") + what + " threw \"" + error + "\"");
    };
    infer::HostHistory h;
    refused("copy", [&] { m.save_host(s, 3, h, std::numeric_limits<size_t>::max(), true, refuse); });
    require(m.host_allocated() == 0, "a refused copy left " + std::to_string(m.host_allocated()) + " bytes of host memory counted");
    refused("allocation", [&] { m.take_host(3, h, std::numeric_limits<size_t>::max(), true, 0, true, refuse); });
    require(m.host_allocated() == 0, "a refused allocation left " + std::to_string(m.host_allocated()) + " bytes of host memory counted");
    // The server's idle growth keeps its parts and runs them later on this thread, so a refused one leaves the wait to the caller.
    std::vector<infer::Model::StageItem> later;
    std::vector<size_t> fresh;
    m.alloc_host(3, h, std::numeric_limits<size_t>::max(), true, 0, true, &fresh, &run);
    refused("growth", [&] {
        m.grow_slabs(h, fresh, [&](infer::Model::StageItem it) {
            if (!later.empty()) refuse(it);
            later.push_back(std::move(it));
        });
    });
    require(!m.host_settle(h, false), "a growth whose first part has yet to run is settled");
    later[0].run();
    require(m.host_settle(h, false), "a growth whose first part has run waits for the refused one");
    m.release_host(h);
    require(m.host_allocated() == fresh[0] * infer::Model::host_slab_bytes(), "a refused growth left " + std::to_string(m.host_allocated()) + " bytes of host memory counted");
    // Parts taken and then destroyed before they ran, as a queue refused later or taken down leaves them: the first and the second one, the other having run.
    for (const size_t lost : {(size_t)0, (size_t)1}) {
        m.trim_host(0);
        later.clear();
        fresh.clear();
        m.alloc_host(3, h, std::numeric_limits<size_t>::max(), true, 0, true, &fresh, &run);
        m.grow_slabs(h, fresh, [&](infer::Model::StageItem it) { later.push_back(std::move(it)); });
        require(later.size() == 2, "a growth over two devices has " + std::to_string(later.size()) + " parts");
        later[1 - lost].run();
        require(!m.host_settle(h, false), "a growth with a part yet to run is settled");
        later.clear();
        require(m.host_settle(h, false), "a growth waits for a part destroyed before it ran");
        require(!h.error.empty(), "a growth that lost a part settles as whole");
        m.release_host(h);
        require(m.host_allocated() == fresh[1 - lost] * infer::Model::host_slab_bytes(), "a growth that lost a part left " + std::to_string(m.host_allocated()) + " bytes of host memory counted");
    }
    m.save_host(s, 3, h, std::numeric_limits<size_t>::max(), true, run);
    refused("restore", [&] { m.restore_host(h, refuse); });
    infer::Sequence again = m.restore_host(h, run);
    require(again.length() == 3, "a host copy whose restore was refused did not restore again");
    m.reset(again);
    m.reset(s);
}

// Both history layers read the kept history's last IDs after a checkpoint restored, by a fork and by a retract to it, and after a partial accept of a verify.
void token_history_restores() {
    {
        infer::ModelOptions options;
        options.state_slots = 2;
        options.checkpoint_slots = 2;
        TwoLookups t(options);
        infer::Model& m = *t.split;
        infer::ExecContext ctx;
        m.reserve_passes(ctx, 2, 136, 4);
        const std::vector<uint32_t> P = run_ids(1, 128), more = run_ids(200, 5);
        infer::Sequence q = m.make_sequence();
        infer::BatchEntry kept{&q, P.data(), P.size(), false};
        kept.keep = true;
        kept.extent = P.size();
        t.run(ctx, 0, &kept, 1);
        require(m.checkpoint(q) == P.size(), "the prompt's checkpoint was not kept at 128");
        infer::BatchEntry on{&q, more.data(), more.size(), false};
        t.run(ctx, 0, &on, 1);
        infer::Sequence r = m.fork(q, P.size());
        require(m.retract(q, P.size()) == P.size(), "a retract to the checkpoint did not reach it");
        const size_t from = t.log->calls.size();
        const std::vector<uint32_t> T = run_ids(300, 1);
        infer::BatchEntry pair[] = {{&q, T.data(), 1, true}, {&r, T.data(), 1, true}};
        t.run(ctx, 0, pair, 2);
        t.expect(from, {0, 1}, {{T, T}, {T, T}}, {{{P[126], P[127]}, {P[126], P[127]}}, {{P[126], P[127]}, {P[126], P[127]}}}, "a checkpoint restored");
        m.reset(q);
        m.reset(r);
    }
    const std::vector<uint32_t> base = run_ids(1, 3), verify = run_ids(10, 3), trigger = run_ids(20, 1);
    for (size_t accepted = 0; accepted <= verify.size(); ++accepted) {
        infer::ModelOptions options;
        options.state_slots = 1;
        options.mark_slots = 1;
        options.mark_rows = 4;
        TwoLookups t(options);
        infer::Model& m = *t.split;
        infer::ExecContext ctx;
        m.reserve_passes(ctx, 2, 8, 2);
        infer::Sequence q = m.make_sequence();
        infer::BatchEntry first{&q, base.data(), base.size(), false};
        t.run(ctx, 0, &first, 1);
        require(m.mark(q), "the mark before a verify was refused");
        infer::BatchEntry draft{&q, verify.data(), verify.size(), false};
        t.run(ctx, 0, &draft, 1);
        const size_t target = base.size() + accepted;
        require(m.retract(q, target) == target, "a partial accept reached another length");
        const size_t from = t.log->calls.size();
        infer::BatchEntry after{&q, trigger.data(), 1, false};
        t.run(ctx, 0, &after, 1);
        std::vector<uint32_t> kept = base;
        kept.insert(kept.end(), verify.begin(), verify.begin() + (std::ptrdiff_t)accepted);
        const std::vector<uint32_t> want{kept[kept.size() - 2], kept.back()};
        t.expect(from, {0, 1}, {{trigger}, {trigger}}, {{want}, {want}}, "a partial accept of " + std::to_string(accepted));
        m.reset(q);
    }
}

int main(int argc, char** argv) {
    const std::string part = argc > 1 ? argv[1] : "";
    if (!part.empty() && part != "fit" && part != "models") {
        std::cerr << "usage: llmx-arch-qwen35-test [fit|models]" << std::endl;
        return 2;
    }
    try {
        if (part != "fit") {
            configuration();
            plan();
            footprint();
            state_rules();
            token_history_short_reset_failure();
            token_history_fork_and_marks();
            token_history_host(false);
            token_history_host(true);
            token_history_overlapping_passes();
            token_history_restores();
            checkpoints();
            host_round_trip();
            host_tail_round_trip();
            host_restore_submit_failure();
            fork_submit_failure();
            split_restore_into();
            kept_inside();
            failed_split_rerun(false);
            failed_split_rerun(true);
            marked_before_the_rerun();
            for (bool deferred : {false, true}) growth_waits_for_the_rerun(deferred);
            for (bool fails : {false, true}) gone_behind_the_mark(fails);
            refused_host_parts();
            host_state_fork();
            per_layer_tail_history(false);
            per_layer_tail_history(true);
            refused_passes_take_no_slot();
            stopped_and_read_again();
            failed_admission_takes_no_slot();
            marks();
            drafts();
            drafter_layers();
            drafter_pairs();
            routed_drafter();
            held_drafter();
            report_counts_late_waves();
            dspine_yarn();
            dspine_block();
            dspine_image();
            slices(tiny());
            split_with_a_stage_of_states(tiny());
            split_continued(tiny([](gguf::GGUFModel& g) { set(g, "context_length", 512); }));
            experts();
        }
        if (part != "models") {
            // The two groups of fit cases wait for their devices' memory side by side.
            auto drafting = std::async(std::launch::async, drafting_fit);
            checkpoint_fit();
            drafting.get();
        }
    } catch (const std::exception& e) {
        std::cerr << "arch-qwen35: FAIL: " << e.what() << "\n";
        return 1;
    }
    std::cout << "arch-qwen35: " << checked << " checks passed\n";
    return 0;
}
