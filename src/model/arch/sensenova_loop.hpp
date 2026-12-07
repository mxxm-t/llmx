#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "format/gguf.hpp"
#include "backends/backend.hpp"
#include "model/weights.hpp"
#include "model/architecture.hpp"
#include "model/arch/metadata.hpp"
#include "model/rope.hpp"
#include "model/arch/blocks.hpp"
#include "model/arch/qwen35.hpp"

// SenseNova-Loop (docs/SENSENOVA.md): the Qwen3.5 layers with a middle range run several times per token and two hyper-connection streams over that range.
// The residual row is the two streams [X0 | X1]; layers outside the loop read and write X0 alone, and loop layers route both through deepseek4's mHC ops.

namespace infer::sensenova_loop {

// The file's qwen35 configuration and its loop: physical layers [loop_start, loop_end) run loop_count times, with hc_iterations Sinkhorn rounds in their routers.
struct Config {
    qwen35::Config base;
    int loop_start = 0, loop_end = 0, loop_count = 1, hc_iterations = 20;
    int physical_layers = 0;
};

// Streams a loop row holds; the files have two and the ops are written for any count, but only two are tested.
constexpr size_t kStreams = 2;

// The physical layer execution layer `e` runs.
inline int physical(const Config& c, int e) {
    const int span = c.loop_end - c.loop_start;
    if (e < c.loop_start) return e;
    if (e < c.loop_start + span * c.loop_count) return c.loop_start + (e - c.loop_start) % span;
    return e - span * (c.loop_count - 1);
}

// The block a physical layer's tensors are stored under: the execution layer of its first visit, so layers after the loop sit past its repeats.
inline int stored(const Config& c, int l) { return l < c.loop_end ? l : l + (c.loop_end - c.loop_start) * (c.loop_count - 1); }

inline Config read_config(const gguf::GGUFModel& m, const std::string& p, const rope::Request& request) {
    using metadata::integer;
    Config c;
    c.base = qwen35::read_config(m, p, false, request);
    if (c.base.dflash) throw std::runtime_error("inference: a DFlash sidecar on " + p + " is not supported");
    c.loop_start = integer(m, p + "loop.start");
    c.loop_end = integer(m, p + "loop.end");
    c.loop_count = integer(m, p + "loop.count");
    const int span = c.loop_end - c.loop_start;
    if (c.loop_start < 0 || span <= 0 || c.loop_count < 1) throw std::runtime_error("inference: unsupported metadata " + p + "loop");
    c.physical_layers = c.base.n_layer - span * (c.loop_count - 1);
    if (c.loop_end > c.physical_layers) throw std::runtime_error("inference: unsupported metadata " + p + "loop.end");
    // The hyper-connections cover exactly the loop, two streams, routed rather than fixed, at a pre scale of one.
    if (integer(m, p + "mhc.start") != c.loop_start || integer(m, p + "mhc.end") != c.loop_end || integer(m, p + "mhc.streams") != int(kStreams) ||
        metadata::boolean(m, p + "mhc.fixed_identity", false) || metadata::real(m, p + "mhc.pre_scale", 1.0f) != 1.0)
        throw std::runtime_error("inference: unsupported metadata " + p + "mhc");
    c.hc_iterations = integer(m, p + "mhc.iterations");
    if (c.hc_iterations < 1) throw std::runtime_error("inference: unsupported metadata " + p + "mhc.iterations");
    // Every visit of a physical layer has its kind.
    for (int e = 0; e < c.base.n_layer; ++e)
        if (c.base.full[size_t(e)] != c.base.full[size_t(physical(c, e))])
            throw std::runtime_error("inference: " + p + "attention.recurrent_layers differs between visits of one layer");
    if (c.base.n_expert) throw std::runtime_error("inference: routed experts in " + p);
    return c;
}

// The router roles past qwen35's: each loop sublayer's 8 x 2E F32 product and its 8 biases.
enum Role : uint16_t { hc_attn_fn = qwen35::dflash_roles + dflash::Drafter::layer_roles, hc_attn_base, hc_ffn_fn, hc_ffn_base, role_count };
// A visit's kind: qwen35's linear or full, and whether it is in the loop, copies X0 to X1 before its mixer, or merges the streams after its feed-forward block.
enum Kind : uint8_t { in_loop = 2, enters = 4, leaves = 8 };

// qwen35's slots with slot 0 widened to the two streams, then the router's mixes, pre, post and mix, and a sublayer's output, as wide as a residual row for the head's gather.
enum Slot : size_t { mixes = 10, pre_slot, post_slot, comb_slot, out_slot };

class SenseNovaLoop final : public Architecture {
public:
    explicit SenseNovaLoop(const Config& cfg) : cfg_(cfg) {
        qwen35::Config& b = cfg_.base;
        b.rope_policy = rope::bind(b.rope_policy, {rope::Base::negative_power, b.rope_theta, size_t(b.rope_dim), size_t(b.context_length)});
    }

    // Every visit lists its physical layer's tensors, stored under its first visit's block, so the fit places a layer's weights once; the fused qkv-gate and beta-alpha tensors are read as row runs.
    ModelPlan plan(const TensorIndex& tensors) const override {
        using namespace qwen35;
        const qwen35::Config& c = cfg_.base;
        const TensorView& embedding = tensors.view(tensors.at("token_embd.weight"));
        if (embedding.shape.size() < 2 || !embedding.shape[1] || embedding.shape[1] > uint64_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("inference: invalid vocabulary dimension");
        ModelPlan p;
        p.role_ids = role_count;
        p.vocab = embedding.shape[1];
        const uint64_t E = uint64_t(c.n_embd), Hv = uint64_t(c.v_heads), V = Hv * uint64_t(c.v_dim), C = 2 * uint64_t(c.k_heads) * uint64_t(c.k_dim) + V;
        p.pass = {{token_embd, Part::embed, RoleKind::gather, "token_embd.weight", "", E, p.vocab},
                  {output, Part::head, RoleKind::matrix, "output.weight", "token_embd.weight", E, p.vocab},
                  {output_norm, Part::head, RoleKind::norm, "output_norm.weight", "", E}};
        p.pass_ops = {{Part::head, backend::Op::copy_rows}};
        p.layers.resize(size_t(c.n_layer));
        for (int e = 0; e < c.n_layer; ++e) {
            const int l = physical(cfg_, e);
            const bool loop = l >= cfg_.loop_start && l < cfg_.loop_end;
            const std::string pre = "blk." + std::to_string(stored(cfg_, l)) + ".";
            LayerPlan& layer = p.layers[size_t(e)];
            layer.roles = {{attn_norm, Part::mixer, RoleKind::norm, pre + "attn_norm.weight", "", E}};
            if (c.full[size_t(e)]) {
                full_roles(c, layer, pre, Part::mixer);
            } else {
                linear_roles(c, layer, pre);
                for (Role_& r : layer.roles) fuse(r, pre, C, V, Hv);
            }
            ffn_roles(c, layer, tensors, pre, Part::ffn);
            layer.kind = uint8_t(layer.kind | (loop ? in_loop : 0) | (l == cfg_.loop_start ? enters : 0) | (l == cfg_.loop_end - 1 ? leaves : 0));
            if (loop) {
                layer.roles.insert(layer.roles.end(), {{hc_attn_fn, Part::mixer, RoleKind::matrix, pre + "hc_attn_fn.weight", "", kStreams * E, 8},
                                                       {hc_attn_base, Part::mixer, RoleKind::norm, pre + "hc_attn_fn.bias", "", 8},
                                                       {hc_ffn_fn, Part::ffn, RoleKind::matrix, pre + "hc_ffn_fn.weight", "", kStreams * E, 8},
                                                       {hc_ffn_base, Part::ffn, RoleKind::norm, pre + "hc_ffn_fn.bias", "", 8}});
            } else if (tensors.find(pre + "hc_attn_fn.weight") || tensors.find(pre + "hc_ffn_fn.weight")) {
                throw std::runtime_error("inference: a router outside the loop " + pre);
            }
            for (Part part : {Part::mixer, Part::ffn})
                for (backend::Op op : {backend::Op::copy_rows, backend::Op::hc_coeffs, backend::Op::hc_collapse_norm, backend::Op::hc_expand, backend::Op::unit_rows})
                    if (loop || op == backend::Op::copy_rows) layer.ops.push_back({part, op});
        }
        p.context_length = size_t(c.context_length);
        p.slots = qwen35::slot_widths(c);
        p.slots[0] = kStreams * size_t(E);
        p.slots.insert(p.slots.end(), {8, kStreams, kStreams, kStreams * kStreams, kStreams * size_t(E)});
        p.residual = kStreams * size_t(E);
        p.embed_width = size_t(E);
        p.kv_heads = size_t(c.n_head_kv);
        p.head_dim = size_t(c.head_dim);
        p.state = backend::StateShape{size_t(c.k_heads), size_t(c.v_heads), size_t(c.k_dim), size_t(c.v_dim)};
        {
            backend::PassWidths& w = p.widths;
            const size_t e = size_t(E), q = size_t(c.n_head) * c.head_dim, kv = size_t(c.n_head_kv) * c.head_dim;
            w.heads = size_t(c.n_head);
            w.head_dim = size_t(c.head_dim);
            w.dense_attention = true;
            w.product_in = std::max({kStreams * e, q, size_t(V), size_t(c.n_ff)});
            w.product_out = std::max({2 * q + 2 * kv, size_t(C + V) + 2 * size_t(Hv), e, 2 * size_t(c.n_ff)});
        }
        // Tables 0 and 1 are the rope's, table 2 the routers' scale of ones.
        p.tables = {0, 0, 3};
        p.table_steps = {size_t(c.rope_dim / 2), size_t(c.rope_dim / 2), 0};
        p.image_streams = c.image_streams;
        return p;
    }

    void fill_tables(std::vector<std::vector<float>>& tables, const std::vector<TensorView>&) const override {
        rope::fill(cfg_.base.rope_policy, tables[0], tables[1]);
        std::fill(tables[2].begin(), tables[2].end(), 1.0f);
    }

    const rope::Policy& rope_policy() const override { return cfg_.base.rope_policy; }
    bool embeds_fed() const override { return true; }

    // The token's row in X0 and zeros in X1, from an id past the table.
    void embed(const Step& s, const uint32_t* ids) const override {
        refuse_group(s);
        const Weight& table = s.w[qwen35::token_embd];
        const size_t E = size_t(cfg_.base.n_embd);
        std::vector<uint32_t> two(s.rows * kStreams, uint32_t(table.nout));
        for (size_t r = 0; r < s.rows; ++r) two[r * kStreams] = ids[r];
        s.b.embed(s.x, table.operand(), E, table.nout, two.data(), two.size());
        for (size_t i = 0; i < s.n_fed; ++i)
            for (size_t j = 0; j < s.fed[i].count; ++j)
                s.b.embed_ids({s.x.buffer, s.x.offset + (s.fed[i].row + j) * kStreams * E}, table.operand(), E, table.nout, {s.fed[i].ids.buffer, s.fed[i].ids.offset + j}, 1);
    }

    void mixer(const Step& s) const override {
        refuse_group(s);
        using namespace qwen35;
        const size_t E = size_t(cfg_.base.n_embd);
        if (s.kind & enters) s.b.copy_rows({s.x.buffer, s.x.offset + E}, kStreams * E, s.x, kStreams * E, s.rows, E, false);
        const backend::Slice h = input(s, s.w[attn_norm], hc_attn_fn, hc_attn_base);
        if (s.kind & qwen35::full) emit(s, s.w[attn_output], full_attention(s, cfg_.base, h));
        else emit(s, s.w[ssm_out], linear_attention(s, cfg_.base, h));
    }

    void recur(const Step& s) const override { qwen35::recur(s, cfg_.base); }

    // The dense SwiGLU block; the last loop layer then leaves the streams as their mean in X0.
    void ffn(const Step& s) const override {
        using namespace qwen35;
        const size_t E = size_t(cfg_.base.n_embd);
        const backend::Slice h = input(s, s.w[post_attention_norm], hc_ffn_fn, hc_ffn_base), g = s.slot(7), u = s.slot(8), act = s.slot(9);
        s.b.glu_products(blocks::projection(s.w[ffn_gate], g), blocks::projection(s.w[ffn_up], u), act, {}, h, E, s.rows, s.runs, s.dtype);
        emit(s, s.w[ffn_down], act);
        if (s.kind & leaves) {
            s.b.copy_rows(s.x, kStreams * E, {s.x.buffer, s.x.offset + E}, kStreams * E, s.rows, E, true);
            s.b.unit_rows(s.x, {}, s.x, s.rows, kStreams * E, 0.5f, 0.0f, backend::RowScale::none);
        }
    }

    // X0 of the wanted rows, normed and projected.
    void head(const HeadStep& s) const override {
        const size_t E = size_t(cfg_.base.n_embd);
        s.b.gather_rows(s.slot(out_slot), s.x, kStreams * E, s.pick, s.want);
        s.b.copy_rows(s.slot(1), E, s.slot(out_slot), kStreams * E, s.want, E, false);
        const Weight &norm = s.w[qwen35::output_norm], &out = s.w[qwen35::output];
        s.b.rms_norm_rows(s.slot(1), s.slot(1), norm.slice(), s.want, E, E, cfg_.base.rms_eps);
        s.b.matmul_logits(out.operand(), s.slot(1), s.logits, out.nin, out.nout, s.want, s.head_runs, s.dtype);
    }

private:
    using Role_ = infer::Role;

    // attn_qkv and attn_gate are runs of attn_qkv_gate (C rows, then V), ssm_beta and ssm_alpha runs of ssm_beta_alpha (Hv rows, then Hv).
    static void fuse(Role_& r, const std::string& pre, uint64_t C, uint64_t V, uint64_t Hv) {
        if (r.id == qwen35::attn_qkv || r.id == qwen35::attn_gate) {
            r.name = pre + "attn_qkv_gate.weight";
            r.first_row = r.id == qwen35::attn_gate ? C : 0;
            r.tensor_rows = C + V;
        } else if (r.id == qwen35::ssm_beta || r.id == qwen35::ssm_alpha) {
            r.name = pre + "ssm_beta_alpha.weight";
            r.first_row = r.id == qwen35::ssm_alpha ? Hv : 0;
            r.tensor_rows = 2 * Hv;
        }
    }

    static void refuse_group(const Step& s) {
        if (s.width > 1) throw std::runtime_error("inference: sensenova_loop does not run on a tensor group yet (docs/SENSENOVA.md)");
    }

    // A sublayer's normed input: X0 copied out and normed outside the loop, or inside it the router's coefficients and the streams collapsed by pre and normed.
    backend::Slice input(const Step& s, const Weight& norm, uint16_t fn, uint16_t base) const {
        const qwen35::Config& c = cfg_.base;
        const size_t E = size_t(c.n_embd);
        const backend::Slice h = s.slot(1);
        if (!(s.kind & in_loop)) {
            s.b.copy_rows(h, E, s.x, kStreams * E, s.rows, E, false);
            s.b.rms_norm_rows(h, h, norm.slice(), s.rows, E, E, c.rms_eps, s.runs);
            return h;
        }
        const Weight& w = s.w[fn];
        s.b.matmul(w.operand(), s.x, s.slot(mixes), w.nin, w.nout, s.rows, s.runs, backend::Dtype::f32);
        // HF's router: rsqrt(mean + 1e-6) over both streams, pre a plain sigmoid, Sinkhorn without an epsilon.
        s.b.hc_coeffs(s.slot(pre_slot), s.slot(post_slot), s.slot(comb_slot), s.slot(mixes), s.x, {s.tables[2].get(), 0}, s.w[base].slice(), s.rows, kStreams, E, 1e-6f,
                      0.0f, size_t(cfg_.hc_iterations));
        s.b.hc_collapse_norm(h, s.x, s.slot(pre_slot), norm.slice(), s.rows, kStreams, E, c.rms_eps);
        return h;
    }

    // A sublayer's output projection: added into X0 outside the loop, or expanded into both streams by post and the mix, X'_i = sum_j mix[i][j] X_j + post_i f.
    void emit(const Step& s, const Weight& w, backend::CSlice in) const {
        const size_t E = size_t(cfg_.base.n_embd);
        const backend::Slice f = s.slot(out_slot);
        s.b.matmul(w.operand(), in, f, w.nin, w.nout, s.rows, s.runs, s.dtype);
        if (!(s.kind & in_loop)) s.b.copy_rows(s.x, kStreams * E, f, E, s.rows, E, true);
        else s.b.hc_expand(s.x, f, s.x, s.slot(post_slot), s.slot(comb_slot), s.rows, kStreams, E, backend::CombOrder::dest_source);
    }

    Config cfg_;
};

inline std::shared_ptr<const Architecture> open(const gguf::GGUFModel& m, const std::string& prefix, const rope::Request& request) {
    return std::make_shared<const SenseNovaLoop>(read_config(m, prefix, request));
}

} // namespace infer::sensenova_loop
