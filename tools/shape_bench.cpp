// Times each op a model's pass issues at the model's real shapes on synthetic full-size weights, from the GGUF header alone, so kernel work can start on a model no card can run (docs/DEVICE-TUNING.md, Microbenchmark translation).
// Usage: llmx-shape-bench MODEL.gguf [--device D] [--rows T] [--context L] [--iters N] [--ring-mb M] [--type NAME] [--extent E] [--dtype f16|int8] [--untimed] [--chain N]; a line a cell, or with --chain one for the routed steps.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include "backends/devices.hpp"
#include "bench_weights.hpp"
#include "core/args.hpp"
#include "format/gguf.hpp"
#include "format/weight_scales.hpp"
#include "model/arch/metadata.hpp"
#include "model/kv_cache.hpp"
#include "quant/types.hpp"

namespace {

using backend::Backend;
using backend::BufferPtr;

struct Options {
    std::string model, device = "0";
    size_t rows = 1, context = 512, iters = 50, ring_mb = 256;
    bool timed = true;
    int type = -1;   // --type: the storage type every weight the file does not keep in F32 takes, where its rows are whole blocks of it
    // --extent: the run's extent; 0 takes 1 up to 16 rows, as generated rows and verified drafts run, and context + rows past that, as a prompt slice does.
    size_t extent = 0;
    backend::Dtype dtype = backend::Dtype::f16;   // --dtype: the activations every product takes, as the model's --dtype gives them
    size_t chain = 0;   // --chain: the passes a block of the routed steps in the file's layer order, waited for once at its end; 0 times the cells

};

// One weight of a layer: its type and its rows of nin values, with as many experts as it stacks.
struct Shape {
    uint32_t type = 0;
    size_t nin = 0, nout = 0, experts = 1;
    bool operator<(const Shape& o) const {
        return std::tie(type, nin, nout, experts) < std::tie(o.type, o.nin, o.nout, o.experts);
    }
};

// A layer's weights by role; layers with the same roles, shapes and types share their cells.
using Layer = std::map<std::string, Shape>;

// A timed op: what it is, how often a pass runs it, the weight bytes a call reads, its weight copies, and the call at iteration `i`, which reads copy i % copies.
struct Cell {
    std::string name;
    size_t count;
    double bytes;
    size_t copies;
    std::function<void(size_t)> run;
};

std::string role_of(const std::string& name, size_t& layer) {
    if (name.compare(0, 4, "blk.") != 0) return {};
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return {};
    layer = (size_t)std::atoll(name.c_str() + 4);
    std::string r = name.substr(dot + 1);
    if (r.size() > 7 && r.compare(r.size() - 7, 7, ".weight") == 0) r.resize(r.size() - 7);
    return r;
}

// Fills `bytes` of weights for `type`: F32 rows as small floats, any other type as bytes whose halves are finite fp16.
std::vector<uint8_t> fill(uint32_t type, size_t bytes, uint32_t seed) {
    if (type != quant::GGML_TYPE_F32) return weights(type, bytes, seed);
    std::vector<uint8_t> v(bytes);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-0.02f, 0.02f);
    for (size_t i = 0; i + 4 <= bytes; i += 4) {
        const float f = u(rng);
        std::memcpy(v.data() + i, &f, 4);
    }
    return v;
}

size_t weight_bytes(const Shape& s) { return row_bytes(s.type, s.nin) * s.nout * s.experts; }

std::string dims(const Shape& s) { return std::to_string(s.nout) + "x" + std::to_string(s.nin) + " t" + std::to_string(s.type); }

} // namespace

int main(int argc, char** argv) {
    const core::Utf8Args utf8_args(argc, argv);
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--device") o.device = next();
        else if (a == "--rows") o.rows = std::stoul(next());
        else if (a == "--context") o.context = std::stoul(next());
        else if (a == "--iters") o.iters = std::stoul(next());
        else if (a == "--ring-mb") o.ring_mb = std::stoul(next());
        else if (a == "--extent") o.extent = std::stoul(next());
        else if (a == "--untimed") o.timed = false;
        else if (a == "--chain") o.chain = std::stoul(next());
        else if (a == "--dtype") {
            const std::string name = next();
            if (name == "int8") o.dtype = backend::Dtype::int8;
            else if (name != "f16") throw std::runtime_error("--dtype: f16 or int8");
        }
        else if (a == "--type") {
            const std::string name = next();
            for (uint32_t id = 0; id < 64 && o.type < 0; ++id)
                if (const quant::StorageType* st = quant::storage_type(id); st && name == st->name) o.type = (int)id;
            if (o.type < 0) throw std::runtime_error("--type: unknown storage type " + name);
        }
        else if (o.model.empty() && a[0] != '-') o.model = a;
        else {
            std::fprintf(stderr, "usage: llmx-shape-bench MODEL.gguf [--device D] [--rows T] [--context L] [--iters N] [--ring-mb M] [--type NAME] [--extent E] [--dtype f16|int8] [--untimed] [--chain N]\n");
            return 2;
        }
    }
    if (o.model.empty() || !o.rows || !o.iters) {
        std::fprintf(stderr, "usage: llmx-shape-bench MODEL.gguf [--device D] [--rows T] [--context L] [--iters N] [--ring-mb M] [--type NAME] [--extent E] [--dtype f16|int8] [--untimed] [--chain N]\n");
        return 2;
    }
    try {
        const gguf::GGUFModel m = gguf::read_gguf(o.model);
        const auto* av = m.find("general.architecture");
        const std::string arch = av ? av->s : "qwen3";
        namespace md = infer::metadata;
        auto meta = [&](const std::string& k, int dflt) { return m.find(arch + "." + k) ? (size_t)md::integer(m, arch + "." + k) : (size_t)dflt; };
        const size_t n_layer = meta("block_count", 0) - meta("nextn_predict_layers", 0);
        const size_t E = meta("embedding_length", 0);
        const size_t n_head = meta("attention.head_count", 0);
        const size_t n_head_kv = meta("attention.head_count_kv", (int)n_head);
        const size_t head_dim = meta("attention.key_length", (int)(E / n_head));
        const size_t rope_dim = meta("rope.dimension_count", (int)head_dim);
        const size_t k_used = meta("expert_used_count", 0);
        const backend::StateShape ss{meta("ssm.group_count", 0), meta("ssm.time_step_rank", 0), meta("ssm.state_size", 0),
                                     meta("ssm.time_step_rank", 0) ? meta("ssm.inner_size", 0) / meta("ssm.time_step_rank", 1) : 0};

        // Each layer's roles, then the layers grouped by identical roles, shapes and types.
        std::vector<Layer> per(n_layer);
        Shape head{}, embd{};
        for (const auto& t : m.tensors) {
            size_t layer = 0;
            const std::string r = role_of(t.name, layer);
            Shape s{t.type, (size_t)t.ne[0], t.ne.size() > 1 ? (size_t)t.ne[1] : 1, t.ne.size() > 2 ? (size_t)t.ne[2] : 1};
            if (o.type >= 0 && t.type != quant::GGML_TYPE_F32 && s.nin % quant::storage_type((uint32_t)o.type)->block_size == 0 &&
                (o.type != (int)quant::GGML_TYPE_F8_E4M3 || s.nin % gguf::kFp8ScaleInputs == 0)) s.type = (uint32_t)o.type;
            if (t.name == "output.weight") head = s;
            if (t.name == "token_embd.weight") embd = s;
            if (!r.empty() && layer < n_layer) per[layer][r] = s;
        }
        if (!head.nin) head = embd;
        std::map<Layer, size_t> groups;
        for (const Layer& l : per) ++groups[l];

        auto bp = backend::make_backend(o.device, o.timed);
        Backend& b = *bp;
        const size_t T = o.rows, ctx = o.context;
        const backend::RowRun run{T, o.extent ? o.extent : T <= 16 ? (size_t)1 : ctx + T};
        const backend::RowRuns runs{&run, 1};
        const size_t ring = o.ring_mb << 20;

        // Activations: wide enough for any product's input or output at T rows; 16 input variants so routed picks change between calls.
        // A routed step's slots hold every pick's rows, the shared expert's past them, and every pick's down output.
        size_t widest = E;
        for (const auto& [l, n] : groups) {
            for (const auto& [r, s] : l) widest = std::max({widest, s.nin, s.nout});
            if (l.count("ffn_gate_exps"))
                widest = std::max({widest, std::max<size_t>(1, k_used) * E, std::max<size_t>(1, k_used) * l.at("ffn_gate_exps").nout + (l.count("ffn_gate_shexp") ? l.at("ffn_gate_shexp").nout : 0)});
        }
        const size_t act_floats = T * (widest + 64);
        constexpr size_t kVariants = 16;
        std::vector<float> host_act(act_floats), host_in(kVariants * T * E);
        {
            std::mt19937 rng(7);
            std::uniform_real_distribution<float> u(-1.0f, 1.0f);
            for (auto& v : host_act) v = u(rng);
            for (auto& v : host_in) v = u(rng);
        }
        BufferPtr xa = b.adopt(host_act.data(), host_act.size() * 4);
        BufferPtr xin = b.adopt(host_in.data(), host_in.size() * 4);
        auto input = [&](size_t i) { return backend::Slice{xin.get(), (i % kVariants) * T * E}; };
        std::vector<BufferPtr> slots;
        for (int i = 0; i < 16; ++i) slots.push_back(b.alloc(act_floats * 4));
        auto slot = [&](int i) { return backend::Slice{slots[(size_t)i].get(), 0}; };
        const std::vector<float> ones(std::max(widest, ss.channels() * backend::kConvTaps), 1.0f);
        BufferPtr norm_w = b.adopt(ones.data(), ones.size() * 4);
        const backend::CSlice nw{norm_w.get(), 0};

        // Weights of a cell, as `copies` back-to-back copies of one random fill, enough copies that the ring is larger than the device's caches.
        std::vector<std::vector<uint8_t>> host_keep;
        auto copies_for = [&](size_t bytes) { return std::max<size_t>(1, (ring + bytes - 1) / std::max<size_t>(bytes, 1)); };
        using Copies = std::shared_ptr<std::vector<BufferPtr>>;
        std::map<const void*, BufferPtr> grids;
        auto upload = [&](const Shape& s, size_t copies, uint32_t seed) {
            const size_t one = weight_bytes(s);
            host_keep.push_back(fill(s.type, one, seed));
            auto out = std::make_shared<std::vector<BufferPtr>>();
            for (size_t c = 0; c < copies; ++c) out->push_back(b.adopt(host_keep.back().data(), one));
            if (s.type == quant::GGML_TYPE_F8_E4M3) {
                const std::vector<float> grid(gguf::fp8_grid_count(s.nin, s.nout, 0, s.experts), 1.0f / 256);
                host_keep.emplace_back((const uint8_t*)grid.data(), (const uint8_t*)(grid.data() + grid.size()));
                grids[out.get()] = b.adopt(host_keep.back().data(), host_keep.back().size());
            }
            return out;
        };
        // A weight of a cell's copy `c`, with its scale grid at row shift 0 where its type runs beside one (F8_E4M3).
        auto weight_of = [&](const Shape& s, const Copies& w, size_t c) {
            backend::WeightView v{s.type, {(*w)[c % w->size()].get(), 0}};
            if (const auto g = grids.find(w.get()); g != grids.end()) {
                v.scales = {g->second.get(), 0};
                v.scale_count = gguf::fp8_grid_count(s.nin, s.nout, 0, s.experts);
            }
            return v;
        };
        auto proj = [&](const Shape& s, const Copies& w, size_t c, backend::Slice out) { return backend::Projection(weight_of(s, w, c), out, s.nout); };

        // Attention history and recurrent state over up to 8 layers, rotated between calls so a call reads cold history as the pass's next layer does.
        size_t attn_layers = 0, delta_layers = 0, norms = 1;
        for (const auto& [l, n] : groups) {
            attn_layers += l.count("attn_q") ? n : 0;
            delta_layers += l.count("attn_qkv") ? n : 0;
            norms += n * (l.count("attn_norm") + l.count("ffn_norm") + l.count("post_attention_norm"));
        }
        const size_t kv_layers = std::min<size_t>(8, attn_layers), state_layers = std::min<size_t>(8, delta_layers);
        std::unique_ptr<backend::KVStorage> kv;
        infer::BlockPool pool;
        std::unique_ptr<infer::KVSequence> seq;
        backend::KVView view{};
        std::vector<float> cos_sin;
        BufferPtr cosb, sinb;
        std::vector<uint32_t> pos(T);
        std::iota(pos.begin(), pos.end(), (uint32_t)ctx);
        if (kv_layers) {
            kv = b.kv_alloc(kv_layers, n_head_kv, head_dim, ctx + T + 256, backend::KVType::f16, backend::KVType::f16);
            pool.configure(kv->max_blocks());
            seq = std::make_unique<infer::KVSequence>(&pool, b.kv_layout().block_tokens);
            seq->prepare(ctx + T);
            view = seq->view(kv.get());
            std::vector<float> hist((ctx + T) * n_head_kv * head_dim, 0.01f);
            BufferPtr hb = b.adopt(hist.data(), hist.size() * 4);
            for (size_t l = 0; l < kv_layers; ++l) b.kv_write(l, &view, 1, {hb.get(), 0}, {hb.get(), 0});
            b.sync();
            view.length = ctx;
            view.nq = T;
            view.extent = run.extent;
            cos_sin.assign((ctx + T) * head_dim, 0.5f);
            cosb = b.adopt(cos_sin.data(), cos_sin.size() * 4);
            sinb = b.adopt(cos_sin.data(), cos_sin.size() * 4);
        }
        std::unique_ptr<backend::StateStorage> state;
        backend::StateView sview{};
        std::vector<float> host_a, host_conv;
        BufferPtr a_w, conv_w;
        if (state_layers) {
            state = b.state_alloc(state_layers, 1, ss);
            sview = {state.get(), 0, 0, ctx, T};
            host_a.assign(ss.v_heads, -0.5f);
            a_w = b.adopt(host_a.data(), host_a.size() * 4);
            host_conv.assign(ss.channels() * backend::kConvTaps, 0.25f);
            conv_w = b.adopt(host_conv.data(), host_conv.size() * 4);
        }

        std::vector<Cell> cells;
        std::map<Layer, size_t> steps;   // the routed step's cell of each kind of layer
        cells.push_back({"rms_norm E", norms, 0, 1, [&](size_t i) { b.rms_norm_rows(slot(1), input(i), nw, T, E, E, 1e-6f, runs); }});
        std::vector<backend::RowRun> moe_scratch;
        std::vector<std::unique_ptr<backend::MoeShared>> shared_keep;
        std::vector<Copies> shared_weights;   // MoeShared holds raw buffer pointers, so its weights live here
        uint32_t seed = 11;
        auto join_cell = [&](const Layer& l, size_t n, const std::string& role, int in) {
            if (!l.count(role)) return;
            const Shape s = l.at(role);
            const size_t copies = copies_for(weight_bytes(s));
            Copies w = upload(s, copies, seed++);
            cells.push_back({role + " " + dims(s), n, (double)weight_bytes(s), copies,
                             [&, s, w, in](size_t i) { b.matmul_add(weight_of(s, w, i), slot(in), {xa.get(), 0}, s.nin, s.nout, T, runs, o.dtype); }});
        };
        for (const auto& [l, n] : groups) {
            // Attention layers: grouped q/k/v, then q/k norm, RoPE, the KV write and attention, plain or with qwen35's output gate, then the output product joining the residual.
            if (l.count("attn_q") && l.count("attn_k") && l.count("attn_v")) {
                const Shape q = l.at("attn_q"), k = l.at("attn_k"), v = l.at("attn_v");
                const bool gated = q.nout == 2 * n_head * head_dim;
                const size_t one = weight_bytes(q) + weight_bytes(k) + weight_bytes(v), copies = copies_for(one);
                Copies wq = upload(q, copies, seed++), wk = upload(k, copies, seed++), wv = upload(v, copies, seed++);
                cells.push_back({"qkv " + std::to_string(q.nout) + "+" + std::to_string(k.nout) + "+" + std::to_string(v.nout) + "x" + std::to_string(E) + " t" + std::to_string(q.type), n,
                                 (double)one, copies, [&, q, k, v, wq, wk, wv](size_t i) {
                    b.matmul_group({proj(q, wq, i, slot(2)), proj(k, wk, i, slot(3)), proj(v, wv, i, slot(4))}, input(i), E, T, runs, o.dtype);
                }});
                if (gated) {
                    cells.push_back({"gated_attention_layer L=" + std::to_string(ctx), n, 0, 1, [&](size_t i) {
                        const Backend::GatedLayer in{slot(5), slot(2), slot(3), slot(4), rope_dim, nw, nw, 1e-6f, {cosb.get(), 0}, {sinb.get(), 0}, pos.data(), {}};
                        const backend::Slice r = slot(2);
                        b.gated_attention_layer(in, i % kv_layers, &view, 1, slot(6), (int)n_head, (int)n_head_kv, (int)head_dim,
                                                {backend::CSlice{r.buffer, r.offset + head_dim}, T, 2 * n_head * head_dim, 2 * head_dim, runs});
                    }});
                } else {
                    cells.push_back({"norm_rope_kv", n, 0, 1, [&](size_t i) {
                        const Backend::RopeArgs rope{{cosb.get(), 0}, {sinb.get(), 0}, head_dim / 2, pos.data(), 1e-6f};
                        b.norm_rope_kv(slot(2), n_head * head_dim, n_head, nw, slot(3), slot(4), n_head_kv * head_dim, n_head_kv, nw, rope, T, i % kv_layers, &view, 1);
                    }});
                    cells.push_back({"attention L=" + std::to_string(ctx), n, 0, 1,
                                     [&](size_t i) { b.attention(slot(2), i % kv_layers, &view, 1, slot(6), (int)n_head, (int)n_head_kv, (int)head_dim); }});
                }
                join_cell(l, n, "attn_output", 6);
            }
            // Linear-attention layers (qwen35): the delta step's products, conv, delta rule and gated norm, then ssm_out joining the residual.
            if (l.count("attn_qkv") && l.count("attn_gate") && l.count("ssm_alpha") && l.count("ssm_beta")) {
                const Shape qkv = l.at("attn_qkv"), z = l.at("attn_gate"), al = l.at("ssm_alpha"), be = l.at("ssm_beta");
                const size_t one = weight_bytes(qkv) + weight_bytes(z) + weight_bytes(al) + weight_bytes(be), copies = copies_for(one);
                Copies wqkv = upload(qkv, copies, seed++), wz = upload(z, copies, seed++), wal = upload(al, copies, seed++), wbe = upload(be, copies, seed++);
                cells.push_back({"delta_step " + dims(qkv) + " L=" + std::to_string(ctx), n, (double)one, copies, [&, qkv, z, al, be, wqkv, wz, wal, wbe](size_t i) {
                    const backend::Slice alpha = slot(5), beta{alpha.buffer, alpha.offset + T * ss.v_heads};
                    const backend::DeltaStep d{proj(qkv, wqkv, i, slot(2)), proj(z, wz, i, slot(4)), proj(al, wal, i, alpha), proj(be, wbe, i, beta),
                                               {conv_w.get(), 0}, {a_w.get(), 0}, {a_w.get(), 0}, nw, slot(3), slot(6), 1e-6f, backend::NormGate::silu};
                    b.delta_step(d, input(i), E, T, i % state_layers, &sview, 1, runs, o.dtype);
                }});
                join_cell(l, n, "ssm_out", 6);
            }
            // Dense FFN: the gate and up products with their SwiGLU in one call, then down joining the residual.
            if (l.count("ffn_gate") && l.count("ffn_up")) {
                const Shape g = l.at("ffn_gate"), u = l.at("ffn_up");
                const size_t one = weight_bytes(g) + weight_bytes(u), copies = copies_for(one);
                Copies wg = upload(g, copies, seed++), wu = upload(u, copies, seed++);
                cells.push_back({"glu " + dims(g), n, (double)one, copies, [&, g, u, wg, wu](size_t i) {
                    b.glu_products(proj(g, wg, i, slot(6)), proj(u, wu, i, slot(7)), slot(8), {}, input(i), g.nin, T, runs, o.dtype);
                }});
                join_cell(l, n, "ffn_down", 8);
            }
            // Routed FFN: the whole step as the model calls it, router, picks, routed products, the shared expert where the layer has one, and the weighted down.
            if (l.count("ffn_gate_exps") && l.count("ffn_gate_inp") && k_used) {
                const Shape r = l.at("ffn_gate_inp"), g = l.at("ffn_gate_exps"), u = l.at("ffn_up_exps"), d = l.at("ffn_down_exps");
                const bool sh = l.count("ffn_gate_shexp") && l.count("ffn_up_shexp") && l.count("ffn_down_shexp");
                double read = (double)(weight_bytes(g) + weight_bytes(u) + weight_bytes(d)) / g.experts * std::min(g.experts, k_used * T) + weight_bytes(r);
                Copies wr = upload(r, copies_for((size_t)read), seed++), wg = upload(g, 1, seed++), wu = upload(u, 1, seed++), wd = upload(d, 1, seed++);
                backend::MoeShared* shared = nullptr;
                std::string name = "moe_step " + std::to_string(g.experts) + "x" + std::to_string(g.nout) + " k" + std::to_string(k_used) + " t" + std::to_string(g.type);
                if (sh) {
                    const Shape sg = l.at("ffn_gate_shexp"), su = l.at("ffn_up_shexp"), sd = l.at("ffn_down_shexp");
                    read += (double)(weight_bytes(sg) + weight_bytes(su) + weight_bytes(sd));
                    Copies wsg = upload(sg, 1, seed++), wsu = upload(su, 1, seed++), wsd = upload(sd, 1, seed++), wsr;
                    Shape srs{quant::GGML_TYPE_F32, E, 1, 1};
                    if (l.count("ffn_gate_inp_shexp")) wsr = upload(srs, 1, seed++);
                    shared_weights.insert(shared_weights.end(), {wsg, wsu, wsd, wsr});
                    // The shared expert's rows follow the routed rows in the same slots, as the model lays them out (blocks::moe_step).
                    const size_t routed = T * k_used * g.nout;
                    auto past = [&](int i) { return backend::Slice{slots[(size_t)i].get(), routed}; };
                    shared_keep.push_back(std::make_unique<backend::MoeShared>(backend::MoeShared{
                        proj(sg, wsg, 0, past(6)), proj(su, wsu, 0, past(7)), weight_of(sd, wsd, 0), past(8),
                        wsr ? proj(srs, wsr, 0, slot(15)) : backend::Projection{}, {}}));
                    shared = shared_keep.back().get();
                    name += " +shared " + std::to_string(sg.nout);
                }
                steps[l] = cells.size();
                cells.push_back({name, n, read, wr->size(), [&, r, g, u, d, wr, wg, wu, wd, shared](size_t i) {
                    // A chained step norms its own input, as qwen35 hands the norm over, so a launch that holds it counts with it; the table has the norms in a cell of their own.
                    const backend::MoeInput in{input(i), nw, 1e-6f};
                    const backend::MoeStep st{proj(r, wr, i, slot(9)), k_used, backend::RouteRule::softmax(true), slot(10), slot(11), proj(g, wg, 0, slot(6)),
                                              proj(u, wu, 0, slot(7)), weight_of(d, wd, 0), slot(8), shared, nullptr, &moe_scratch, {}, o.chain ? &in : nullptr};
                    b.moe_step(st, o.chain ? slot(1) : input(i), {xa.get(), 0}, E, T, runs, o.dtype);
                }});
            }
        }

        // The head: the last row's logits.
        BufferPtr logits;
        if (head.nin) {
            const size_t copies = copies_for(weight_bytes(head));
            Copies w = upload(head, copies, seed++);
            const backend::RowRun one_row{1, 1};
            logits = b.alloc(head.nout * 4);
            cells.push_back({"head " + dims(head), 1, (double)weight_bytes(head), copies, [&, w, one_row](size_t i) {
                b.matmul_logits(weight_of(head, w, i), slot(1), {logits.get(), 0}, head.nin, head.nout, 1, {&one_row, 1}, o.dtype);
            }});
        }

        // Roles no cell above covers, so a reader sees what the table leaves out.
        static const char* covered[] = {"attn_norm", "ffn_norm", "post_attention_norm", "attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm", "attn_output",
                                        "attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta", "ssm_conv1d", "ssm_a", "ssm_dt.bias", "ssm_norm", "ssm_out",
                                        "ffn_gate", "ffn_up", "ffn_down", "ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps",
                                        "ffn_gate_inp_shexp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"};
        std::map<std::string, size_t> left;
        for (const auto& [l, n] : groups)
            for (const auto& [r, s] : l)
                if (std::find_if(std::begin(covered), std::end(covered), [&](const char* c) { return r == c; }) == std::end(covered)) left[r] += n;

        std::printf("model %s arch %s layers %zu in %zu groups, device %s, rows %zu, extent %zu, context %zu, dtype %s, %zu iterations, ring %zu MB, %s\n", o.model.c_str(), arch.c_str(), n_layer,
                    groups.size(), b.identity().c_str(), T, run.extent, ctx, backend::dtype_name(o.dtype), o.iters, o.ring_mb, o.timed ? "kernel timestamps" : "untimed");
        if (!left.empty()) {
            std::printf("not covered:");
            for (const auto& [r, n] : left) std::printf(" %s(%zu)", r.c_str(), n);
            std::printf("\n");
        }
        // The routed steps of a pass in layer order, o.chain passes issued before one wait, each call with the next input so its picks change.
        if (o.chain) {
            std::vector<const Cell*> pass;
            for (const Layer& l : per)
                if (const auto s = steps.find(l); s != steps.end()) pass.push_back(&cells[s->second]);
            if (pass.empty()) throw std::runtime_error("--chain: the file has no routed step");
            using clock = std::chrono::steady_clock;
            size_t i = 0;
            auto chained = [&](size_t passes) {
                const auto t0 = clock::now();
                for (size_t p = 0; p < passes; ++p)
                    for (const Cell* c : pass) c->run(i++);
                b.sync();
                return std::chrono::duration<double, std::milli>(clock::now() - t0).count() / (double)passes;
            };
            for (const auto w0 = clock::now(); clock::now() - w0 < std::chrono::milliseconds(500);) chained(o.chain);
            std::vector<double> ms;
            for (size_t k = 0; k < std::max<size_t>(1, o.iters); ++k) ms.push_back(chained(o.chain));
            std::sort(ms.begin(), ms.end());
            std::printf("chain\t%zu steps a pass\t%zu passes a wait\t%zu blocks\tms_a_pass median %.4f min %.4f max %.4f\n", pass.size(), o.chain, ms.size(), ms[ms.size() / 2], ms.front(), ms.back());
            if (o.timed) {
                b.kernel_times();
                chained(1);
                const Backend::KernelTimes t = b.kernel_times();
                std::printf("chain kernels of a pass\tdispatches %zu\tuntimed %zu", (size_t)t.dispatches, (size_t)t.untimed);
                for (const auto& [kernel, k_ms] : t.kernels) std::printf("\t%s=%.4f", kernel.c_str(), k_ms);
                std::printf("\n");
            }
            if (seq) seq->abort();
            return 0;
        }
        // A decode cell runs each call after repeats of the pass's largest layer product, three times the cell's own wall, so the device stays busy and its clock up (docs/DEVICE-TUNING.md).
        // The spacer's wall and per-kernel device time, measured in blocks of it alone interleaved with the cell's, are subtracted from the cell's by kernel name.
        const Cell* spacer = nullptr;
        if (T == 1)
            for (const auto& c : cells)
                if (c.bytes > 0 && c.name.rfind("head", 0) != 0 && c.name.rfind("moe_step", 0) != 0 && (!spacer || c.bytes > spacer->bytes)) spacer = &c;
        using clock = std::chrono::steady_clock;
        struct Reading {
            double wall = 0;
            std::map<std::string, double> kernels;   // device microseconds, summed over the block's calls
        };
        size_t si = 0, reps = 1;
        // A backend that times only its first ops of a reading (ROCm) gives sums over fewer calls, scaled back by the dispatches it timed against the `disp` an iteration issues.
        auto block = [&](const Cell& c, size_t& i, bool spaced, size_t iters, size_t disp, Reading& r) {
            b.kernel_times();
            const auto t0 = clock::now();
            for (size_t k = 0; k < iters; ++k) {
                for (size_t q = 0; spaced && q < reps; ++q) spacer->run(si++);
                c.run(i++);
            }
            b.sync();
            r.wall += std::chrono::duration<double, std::micro>(clock::now() - t0).count();
            const Backend::KernelTimes reading = b.kernel_times();
            const double scale = reading.dispatches ? (double)(iters * disp) / (double)reading.dispatches : 1.0;
            for (const auto& t : reading.kernels) r.kernels[t.first] += t.second * 1e3 * scale;
        };
        // Dispatches a warm call issues, from 16 calls, since a first call can add uploads.
        auto per_call = [&](const Cell& c, size_t& i) {
            b.kernel_times();
            for (int k = 0; k < 16; ++k) c.run(i++);
            b.sync();
            return (b.kernel_times().dispatches + 8) / 16;
        };
        // Wall microseconds a call of back-to-back calls, after the same calls once to warm.
        auto wall_of = [&](const Cell& c, size_t& i, size_t n) {
            for (int pass = 0; pass < 2; ++pass) {
                const auto t0 = clock::now();
                for (size_t k = 0; k < n; ++k) c.run(i++);
                b.sync();
                if (pass) return std::chrono::duration<double, std::micro>(clock::now() - t0).count() / (double)n;
            }
            return 0.0;
        };
        const double spacer_wall = spacer ? wall_of(*spacer, si, 32) : 0.0;
        const size_t spacer_disp = spacer ? per_call(*spacer, si) : 0;
        double pass_dev = 0, pass_wall = 0;
        for (const auto& c : cells) {
            const bool spaced = spacer && &c != spacer;
            // Warm up for at least 200 ms of back-to-back calls so the device reaches the clocks a running model holds, then time at least --iters calls and 100 ms.
            size_t i = 0, warm = 0;
            reps = spaced ? std::clamp<size_t>((size_t)std::ceil(3.0 * wall_of(c, i, 16) / std::max(spacer_wall, 1.0)), 1, 64) : 0;
            const auto w0 = clock::now();
            while (warm < std::max<size_t>(3, c.copies) || clock::now() - w0 < std::chrono::milliseconds(200)) {
                for (size_t k = 0; k < 8; ++k, ++warm) {
                    for (size_t q = 0; q < reps; ++q) spacer->run(si++);
                    c.run(i++);
                }
                b.sync();
            }
            const double per_warm = std::chrono::duration<double, std::micro>(clock::now() - w0).count() / (double)warm;
            const size_t iters = std::max(o.iters, (size_t)(1e5 / std::max(per_warm, 1.0)));
            const size_t disp = per_call(c, i);
            // Four blocks of the cell, each beside a block of the spacer alone when spaced, so a clock drift falls on both.
            Reading cell, alone;
            const size_t part = std::max<size_t>(1, iters / 4);
            for (int q = 0; q < 4; ++q) {
                block(c, i, spaced, part, disp + (spaced ? reps * spacer_disp : 0), cell);
                if (spaced) block(*spacer, si, false, part * reps, spacer_disp, alone);
            }
            const double n = 4.0 * (double)part;
            const double wall = (cell.wall - alone.wall) / n;
            std::string kernels;
            double dev = 0.0;
            for (const auto& [name, us] : cell.kernels) {
                const auto a = alone.kernels.find(name);
                const double v = (us - (a == alone.kernels.end() ? 0.0 : a->second)) / n;
                dev += v;
                char buf[128];
                std::snprintf(buf, sizeof buf, " %s=%.2f", name.c_str(), v);
                kernels += buf;
            }
            dev = o.timed ? dev : 0.0;
            pass_dev += dev * (double)c.count;
            pass_wall += wall * (double)c.count;
            std::printf("cell\t%s\tcount %zu\tdev_us %.2f\twall_us %.2f\tGB/s %.1f\tbytes %.0f\tpass_dev_ms %.3f\tpass_wall_ms %.3f\tdispatches %zu\titers %zu\tspacer x%zu\t%s\n", c.name.c_str(), c.count, dev,
                        wall, c.bytes / (std::max(o.timed ? dev : wall, 1e-3) * 1e3), c.bytes, dev * (double)c.count * 1e-3, wall * (double)c.count * 1e-3, disp, iters, reps, kernels.c_str());
        }
        std::printf("pass\tdev_ms %.3f\twall_ms %.3f\n", pass_dev * 1e-3, pass_wall * 1e-3);
        if (seq) seq->abort();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "llmx-shape-bench: %s\n", e.what());
        return 1;
    }
    return 0;
}
