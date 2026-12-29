#pragma once
#include <algorithm>
#include <cmath>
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
#include "model/arch/blocks.hpp"
#include "model/arch/nemochonk/config.hpp"
#include "model/rope.hpp"

// Mistral 5's text model (`nemochonk`, docs/NEMOCHONK.md): gated DeltaProduct and sparse MQA mixers, dense and latent MoE feed-forward parts, over three residual streams mixed by fixed weights.
// The residual row is the streams [X0 | X1 | X2]; each part reads them through deepseek4's hc_collapse_norm and writes its update into every stream through hc_expand, on a tensor group after the group's sum (join).

namespace infer::nemochonk {

enum Role : uint16_t {
    token_embd, output, output_norm, hc_head_read,
    attn_norm, hc_attn_read, hc_attn_mix, hc_attn_write,
    // GDP
    gdp_q, gdp_k, gdp_v, ssm_conv1d, ssm_beta, ssm_alpha, ssm_dt, ssm_a, ssm_norm, attn_gate, attn_output,
    // Sparse MQA and its indexer
    attn_q, attn_k, attn_v, index_q_norm, index_q_bias, index_q, index_k, index_k_norm, index_k_bias, index_proj,
    // Feed-forward parts
    ffn_norm, hc_ffn_read, hc_ffn_mix, hc_ffn_write, ffn_up, ffn_down,
    hc_moe_read, ffn_pre_exp_norm, ffn_gate_inp, exp_probs_b, ffn_latent_down, ffn_up_exps, ffn_down_exps, ffn_routed_norm, ffn_latent_up, ffn_up_shexp,
    ffn_down_shexp,
    // The MTP block's own, beside the target's embedding, readout, final norm and head (plan_drafter)
    nextn_enorm, nextn_hnorm, nextn_eh_proj, nextn_shared_head_norm, role_count
};

// A layer's kind: its mixer, its feed-forward part, and whether that part is a latent MoE, whose router reads the streams before the mixer.
// The MTP block is sparse MQA with a latent MoE, and `mtp_shortcut` where its routed input is its own input under ffn_pre_exp_norm rather than the ffn-normed residual.
enum Kind : uint8_t { gdp = 1, mqa = 2, dense = 4, moe = 8, mtp_shortcut = 16 };

// The arena's slots after the residual: a part's normed input and the MoE's shortcut row, the mixers' rows, the part's update, the stream weights repeated per row, the indexer's rows, the router's and the experts' rows, and the head's.
// The GDP's rows are its raw [q | keys | values] row, the conv's output, alpha, beta, the gate and the delta rule's output; the sparse MQA's reuse the same slots for q, k, v, the index query, the index key and the attention's output.
enum Slot : size_t {
    h_rows = 1, shortcut, raw, conv, alpha, beta, gate, out, proj_a, proj_b, proj_c, update, index_scores, index_lens, index_picks,
    router_logits, expert_ids, expert_weights, latent, act, routed_sum, head_rows, slot_count
};

// The MTP drafter's slots after those: the target's final hidden rows at the residual's width (ModelPlan::draft_h), the token and hidden rows, their interleave, and the block's residual.
enum DraftSlot : size_t { draft_hidden = slot_count, draft_pair, draft_side, draft_x };

// The Householder steps a GDP token takes, read from the first GDP layer's attn_k rows (steps x heads x qk width); the plan holds every GDP layer to them.
inline size_t householder_steps(const Config& c, const gguf::GGUFModel& m) {
    const uint64_t key_rows = uint64_t(c.gdp_heads) * uint64_t(c.gdp_qk_dim);
    for (size_t l = 0; l < c.layers.size(); ++l) {
        if (c.layers[l].mixer != Mixer::gdp) continue;
        const std::string name = "blk." + std::to_string(l) + ".attn_k.weight";
        for (const auto& t : m.tensors) {
            if (t.name != name) continue;
            if (t.ne.size() < 2 || !t.ne[1] || t.ne[1] % key_rows) throw std::runtime_error("inference: " + name + " is not whole Householder steps of the GDP heads");
            return size_t(t.ne[1] / key_rows);
        }
        throw std::runtime_error("inference: missing tensor " + name);
    }
    return 1;
}

class Nemochonk final : public Architecture {
public:
    Nemochonk(const Config& cfg, size_t steps, const rope::Request& request) : cfg_(cfg), steps_(steps), rope_(rope::none(request)) {
        if (cfg_.conv_kernel != int(backend::kConvTaps)) throw std::runtime_error("inference: unsupported metadata nemochonk.ssm.conv_kernel");
        if (cfg_.streams < 1) throw std::runtime_error("inference: unsupported metadata nemochonk.hyper_connection.count");
        if (cfg_.top_k < 1 || cfg_.top_k > cfg_.context_length) throw std::runtime_error("inference: unsupported metadata nemochonk.attention.indexer.top_k");
    }

    ModelPlan plan(const TensorIndex& tensors) const override {
        const Config& c = cfg_;
        const TensorView& embedding = tensors.view(tensors.at("token_embd.weight"));
        if (embedding.shape.size() < 2 || !embedding.shape[1] || embedding.shape[1] > uint64_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("inference: invalid vocabulary dimension");
        const uint64_t E = uint64_t(c.n_embd), S = uint64_t(c.streams), R = steps_;
        const uint64_t H = uint64_t(c.gdp_heads), D = uint64_t(c.gdp_qk_dim), Dv = uint64_t(c.gdp_v_dim), C = (1 + R) * H * D + R * H * Dv;
        const uint64_t NH = uint64_t(c.heads), HD = uint64_t(c.head_dim), IH = uint64_t(c.indexer_heads), ID = uint64_t(c.indexer_dim);
        const uint64_t X = uint64_t(c.n_expert), F = uint64_t(c.expert_ff), L = uint64_t(c.latent), FD = uint64_t(c.dense_ff);
        ModelPlan p;
        p.role_ids = role_count;
        p.vocab = embedding.shape[1];
        // The publisher's encoder reads every text of a request as plain text, the assistant's own included.
        p.literal_text.emplace();
        p.pass = {{token_embd, Part::embed, RoleKind::gather, "token_embd.weight", "", E, p.vocab},
                  {output, Part::head, RoleKind::matrix, "output.weight", "", E, p.vocab},
                  {output_norm, Part::head, RoleKind::norm, "output_norm.weight", "", E},
                  {hc_head_read, Part::head, RoleKind::norm, "hc_head_read.weight", "", S}};
        p.pass_ops = {{Part::head, backend::Op::hc_collapse_norm}};
        p.layers.resize(c.layers.size());
        int first_moe = -1;
        for (size_t l = 0; l < c.layers.size(); ++l) {
            const Layer& t = c.layers[l];
            const std::string pre = "blk." + std::to_string(l) + ".";
            LayerPlan& layer = p.layers[l];
            // A member's partial rows: a part's update, then after a routed feed-forward part the routed sum in the latent, rows * E floats after it, which the join norms (join).
            layer.mixer_partial = layer.ffn_partial = size_t(E);
            const auto add = [&](uint16_t id, Part part, RoleKind kind, const char* name, uint64_t in, uint64_t out = 1, uint64_t experts = 0, Stream stream = Stream::none) {
                add_role(layer, pre, id, part, kind, name, in, out, experts, stream);
            };
            const auto ops = [&](Part part, std::initializer_list<backend::Op> list) {
                for (backend::Op op : list) layer.ops.push_back({part, op});
            };
            layer.kind = uint8_t((t.mixer == Mixer::gdp ? gdp : mqa) | (t.ffn == Ffn::dense ? dense : t.ffn == Ffn::moe ? moe : 0));
            add(attn_norm, Part::mixer, RoleKind::norm, "attn_norm.weight", E);
            add(hc_attn_read, Part::mixer, RoleKind::norm, "hc_attn_read.weight", S);
            add(hc_attn_mix, Part::mixer, RoleKind::table, "hc_attn_mix.weight", S, S);
            add(hc_attn_write, Part::mixer, RoleKind::norm, "hc_attn_write.weight", S);
            ops(Part::mixer, {backend::Op::hc_collapse_norm, backend::Op::hc_expand});
            if (t.mixer == Mixer::gdp) {
                layer.cache = Cache::state;
                add(gdp_q, Part::mixer, RoleKind::matrix, "attn_q.weight", E, H * D);
                add(gdp_k, Part::mixer, RoleKind::matrix, "attn_k.weight", E, R * H * D);
                add(gdp_v, Part::mixer, RoleKind::matrix, "attn_v.weight", E, R * H * Dv);
                add(ssm_conv1d, Part::mixer, RoleKind::table, "ssm_conv1d.weight", backend::kConvTaps, C);
                add(ssm_beta, Part::mixer, RoleKind::matrix, "ssm_beta.weight", E, R * H);
                add(ssm_alpha, Part::mixer, RoleKind::matrix, "ssm_alpha.weight", E, H);
                add(ssm_dt, Part::mixer, RoleKind::norm, "ssm_dt.bias", H);
                add(ssm_a, Part::mixer, RoleKind::norm, "ssm_a.weight", H);
                add(ssm_norm, Part::mixer, RoleKind::norm, "ssm_norm.weight", H * Dv);
                add(attn_gate, Part::mixer, RoleKind::matrix, "attn_gate.weight", E, H * Dv);
                add(attn_output, Part::mixer, RoleKind::matrix, "attn_output.weight", H * Dv, E);
                ops(Part::mixer, {backend::Op::copy_rows, backend::Op::causal_conv_silu, backend::Op::gated_delta_rule, backend::Op::gated_rms_norm,
                                  backend::Op::norm_gate_first});
                // A group splits the GDP heads; the keys, values and betas are step-major, a tile a Householder step.
                const ShardSection q{H, D, 1, "GDP heads"}, k{H, D, R, "GDP heads of each step"}, v{H, Dv, R, "GDP heads of each step"}, one{H, 1, 1, "GDP heads"},
                    steps{H, 1, R, "GDP heads of each step"}, gated{H, Dv, 1, "GDP heads"};
                blocks::shard(layer.roles, gdp_q, Axis::rows, {q});
                blocks::shard(layer.roles, gdp_k, Axis::rows, {k});
                blocks::shard(layer.roles, gdp_v, Axis::rows, {v});
                blocks::shard(layer.roles, ssm_conv1d, Axis::rows, {q, k, v});
                blocks::shard(layer.roles, ssm_beta, Axis::rows, {steps});
                blocks::shard(layer.roles, ssm_alpha, Axis::rows, {one});
                blocks::shard(layer.roles, ssm_dt, Axis::columns, {one});
                blocks::shard(layer.roles, ssm_a, Axis::columns, {one});
                blocks::shard(layer.roles, ssm_norm, Axis::columns, {gated});
                blocks::shard(layer.roles, attn_gate, Axis::rows, {gated});
                blocks::shard(layer.roles, attn_output, Axis::columns, {gated});
                if (R > 1 || c.decay_min) ops(Part::mixer, {backend::Op::delta_product});
                // A retract's rerun reads the raw row, alpha and beta, and writes the conv's output and then the delta rule's.
                layer.saved = {{raw, size_t(C)}, {alpha, size_t(H)}, {beta, size_t(R * H)}};
                layer.recur_writes = {conv, out};
                layer.recur_phases = 2;
            } else {
                mqa_roles(layer, pre, Part::mixer);
                // A group splits the query heads; the one K and V head, the indexer and its pooled keys stay whole on every member.
                blocks::shard(layer.roles, attn_q, Axis::rows, {{NH, HD, 1, "heads"}});
                blocks::shard(layer.roles, attn_output, Axis::columns, {{NH, HD, 1, "heads"}});
            }
            if (t.ffn == Ffn::none) {
                for (const char* name : {"ffn_norm.weight", "ffn_up.weight", "ffn_gate_inp.weight"})
                    if (tensors.find(pre + name)) throw std::runtime_error("inference: a tensor its layer's kind does not read " + pre + name);
                continue;
            }
            const Stream copy = t.ffn == Ffn::moe ? Stream::copy : Stream::none;
            add(ffn_norm, Part::ffn, RoleKind::norm, "ffn_norm.weight", E, 1, 0, copy);
            add(hc_ffn_read, Part::ffn, RoleKind::norm, "hc_ffn_read.weight", S, 1, 0, copy);
            add(hc_ffn_mix, Part::ffn, RoleKind::table, "hc_ffn_mix.weight", S, S, 0, copy);
            add(hc_ffn_write, Part::ffn, RoleKind::norm, "hc_ffn_write.weight", S, 1, 0, copy);
            ops(Part::ffn, {backend::Op::hc_collapse_norm, backend::Op::hc_expand, backend::Op::clamped_relu_sq});
            if (t.ffn == Ffn::dense) {
                add(ffn_up, Part::ffn, RoleKind::matrix, "ffn_up.weight", E, FD);
                add(ffn_down, Part::ffn, RoleKind::matrix, "ffn_down.weight", FD, E);
                blocks::shard(layer.roles, ffn_up, Axis::rows, {{FD, 1, 1, "feed-forward rows"}});
                blocks::shard(layer.roles, ffn_down, Axis::columns, {{FD, 1, 1, "feed-forward columns"}});
                continue;
            }
            if (first_moe < 0) first_moe = int(l);
            layer.routed = true;
            layer.ffn_partial += size_t(L);
            // The shortcut's read and norm run with the mixer, before it writes the streams.
            add(hc_moe_read, Part::mixer, RoleKind::norm, "hc_moe_read.weight", S);
            add(ffn_pre_exp_norm, Part::mixer, RoleKind::norm, "ffn_pre_exp_norm.weight", E);
            moe_roles(layer, pre, Part::ffn, Stream::copy, Stream::window);
            // The router and the latent's projections and norm stay whole; the experts and the shared expert split by hidden rows.
            blocks::shard_up_down(layer.roles, tensors, ffn_up_exps, ffn_down_exps, F, X);
            blocks::shard_up_down(layer.roles, tensors, ffn_up_shexp, ffn_down_shexp, F, 1);
        }
        blocks::shard_vocab(p.pass, output, p.vocab);
        p.context_length = size_t(c.context_length);
        p.residual = size_t(S * E);
        p.embed_copies = size_t(S);
        p.text_position_images = c.image_id;
        const size_t k = size_t(c.n_expert_used), q = size_t(NH * HD);
        p.slots.assign(slot_count, 0);
        p.slots[0] = size_t(S * E);
        p.slots[h_rows] = p.slots[shortcut] = p.slots[update] = size_t(E);
        p.slots[raw] = p.slots[conv] = std::max(size_t(C), q);
        p.slots[alpha] = std::max(size_t(H), size_t(HD));
        p.slots[beta] = std::max(size_t(R * H), size_t(HD));
        p.slots[gate] = std::max(size_t(H * Dv), size_t(IH * ID));
        p.slots[out] = std::max(size_t(H * Dv), q);
        p.slots[proj_a] = std::max(size_t(H * D), size_t(E));
        p.slots[proj_b] = std::max(size_t(R * H * D), size_t(ID));
        p.slots[proj_c] = std::max(size_t(R * H * Dv), size_t(std::max(IH, ID)));
        p.slots[index_scores] = size_t(c.context_length);
        p.slots[index_lens] = 1;
        p.slots[index_picks] = size_t(c.top_k);
        p.slots[router_logits] = size_t(X);
        p.slots[expert_ids] = p.slots[expert_weights] = k;
        p.slots[latent] = p.slots[routed_sum] = size_t(L);
        p.slots[act] = std::max({k * size_t(F), size_t(F), size_t(FD)});
        p.slots[head_rows] = size_t(S * E);
        // Slots live only within a mixer part, an ffn step or the head, so a held prompt keeps only x, shortcut and index_lens across parts.
        p.mixer_slots = {raw, conv, alpha, beta, gate, out, proj_a, proj_b, proj_c, index_scores, index_picks};
        p.step_slots = {h_rows, update, router_logits, expert_ids, expert_weights, latent, act, routed_sum};
        p.head_slots = {head_rows};
        p.position_slots = {{index_scores, 1, size_t(c.top_k)}};
        if (first_moe >= 0) p.carried = {{shortcut, first_moe}};
        p.index_width = size_t(S);
        p.kv_heads = 1;
        p.head_dim = size_t(HD);
        p.state = backend::StateShape{size_t(H), size_t(H), size_t(D), size_t(Dv), size_t(R)};
        {
            backend::PassWidths& w = p.widths;
            w.heads = size_t(NH);
            w.head_dim = size_t(HD);
            w.sparse_ids = size_t(c.top_k);
            w.index_compression = 1;
            w.topk_picks = size_t(c.top_k);
            w.topk_compression = 1;
            w.routed = k;
            w.expert_in = std::max(size_t(L), size_t(F));
            w.expert_out = size_t(L);
            w.streams = size_t(S);
            w.mix_width = size_t(S * E);
            w.product_in = std::max({size_t(E), q, size_t(H * Dv), size_t(F), size_t(FD), size_t(L)});
            w.product_out = std::max({size_t(R * H * D), q, size_t(E), size_t(F), size_t(FD), size_t(X), size_t(IH * ID)});
        }
        // Table 0 is a row of zeros a routed sum starts from (Backend::matmul_experts_add).
        p.tables = {size_t(L)};
        p.table_steps = {0};
        return p;
    }

    // The MTP block after the trunk (docs/NEMOCHONK.md, MTP): the target's embedding, readout, final norm and head, the block's input norms and eh_proj, its sparse MQA and latent MoE on one stream, and shared_head_norm.
    // Its KV starts at position 1, as the block keeps no row for a sequence's first token, and its routed input is the shortcut where the block carries ffn_pre_exp_norm.
    void plan_drafter(const TensorIndex& tensors, ModelPlan& p) const override {
        const Config& c = cfg_;
        if (!c.n_mtp) throw std::runtime_error("inference: the file carries no MTP block for an embedded drafter");
        if (p.slots.size() != draft_hidden) throw std::logic_error("inference: the nemochonk drafter planned past another's slots");
        const uint64_t E = uint64_t(c.n_embd), S = uint64_t(c.streams);
        const std::string pre = "blk." + std::to_string(c.layers.size()) + ".";
        const bool cut = tensors.find(pre + "ffn_pre_exp_norm.weight").has_value();
        LayerPlan d;
        d.kind = uint8_t(mqa | moe | (cut ? mtp_shortcut : 0));
        d.roles = {{token_embd, Part::draft, RoleKind::gather, "token_embd.weight", "", E, p.vocab},
                   {output, Part::draft, RoleKind::matrix, "output.weight", "", E, p.vocab},
                   {output_norm, Part::draft, RoleKind::norm, "output_norm.weight", "", E},
                   {hc_head_read, Part::draft, RoleKind::norm, "hc_head_read.weight", "", S}};
        add_role(d, pre, nextn_enorm, Part::draft, RoleKind::norm, "nextn.enorm.weight", E);
        add_role(d, pre, nextn_hnorm, Part::draft, RoleKind::norm, "nextn.hnorm.weight", E);
        add_role(d, pre, nextn_eh_proj, Part::draft, RoleKind::matrix, "nextn.eh_proj.weight", 2 * E, E);
        add_role(d, pre, nextn_shared_head_norm, Part::draft, RoleKind::norm, "nextn.shared_head_norm.weight", E);
        add_role(d, pre, attn_norm, Part::draft, RoleKind::norm, "attn_norm.weight", E);
        add_role(d, pre, ffn_norm, Part::draft, RoleKind::norm, "ffn_norm.weight", E);
        if (cut) add_role(d, pre, ffn_pre_exp_norm, Part::draft, RoleKind::norm, "ffn_pre_exp_norm.weight", E);
        mqa_roles(d, pre, Part::draft);
        moe_roles(d, pre, Part::draft, Stream::none, Stream::none);
        for (backend::Op op : {backend::Op::hc_collapse_norm, backend::Op::clamped_relu_sq, backend::Op::attention_first, backend::Op::argmax_rows, backend::Op::embed_ids})
            d.ops.push_back({Part::draft, op});
        // The block splits no role, so on a tensor group it runs whole on the head's first member (drafts_whole).
        p.draft_first = 1;
        p.draft_h = draft_hidden;
        p.draft_x = draft_x;
        // A held pass runs the block's rows a part at a time and keeps only the final hidden rows between two parts.
        p.mixer_slots.insert(p.mixer_slots.end(), {draft_pair, draft_side, draft_x});
        p.slots.insert(p.slots.end(), {p.residual, 2 * size_t(E), 2 * size_t(E), size_t(E)});
        p.drafter = std::move(d);
    }

    void fill_tables(std::vector<std::vector<float>>& tables, const std::vector<TensorView>&) const override { std::fill(tables[0].begin(), tables[0].end(), 0.0f); }
    const rope::Policy& rope_policy() const override { return rope_; }

    // The token's row in every stream.
    void embed(const Step& s, const uint32_t* ids) const override {
        const size_t S = size_t(cfg_.streams), count = backend::size_mul(s.rows, S);
        if (!s.indices || s.indices_size < count) throw std::runtime_error("inference: the nemochonk embedding's index scratch is too small");
        for (size_t r = 0; r < s.rows; ++r)
            for (size_t i = 0; i < S; ++i) s.indices[r * S + i] = ids[r];
        const Weight& table = s.w[token_embd];
        s.b.embed(s.x, table.operand(), table.nin, table.nout, s.indices, count);
    }

    // Each row's visible positions, position + 1, which topk_rows reads as the row's length.
    void pass_values(const Step& s) const override {
        if (!s.rows) return;
        if (!s.indices || s.indices_size < s.rows) throw std::runtime_error("inference: the nemochonk index lengths' scratch is too small");
        for (size_t r = 0; r < s.rows; ++r) s.indices[r] = uint32_t(size_t(s.pos[r]) + 1);
        s.b.write(*s.at[index_lens].buffer, s.at[index_lens].offset * sizeof(float), s.indices, s.rows * sizeof(uint32_t));
    }

    void mixer(const Step& s) const override {
        const size_t E = size_t(cfg_.n_embd);
        read(s, s.w[hc_attn_read], s.w[attn_norm], s.slot(h_rows));
        if (s.kind & moe) read(s, s.w[hc_moe_read], s.w[ffn_pre_exp_norm], s.slot(shortcut));
        if (s.kind & gdp) delta_product(s);
        else sparse_mqa(s);
        const Weight& o = s.w[attn_output];
        s.b.matmul(o.operand(), s.slot(out), s.width > 1 ? s.partial : s.slot(update), o.nin, E, s.rows, s.runs, s.dtype);
        if (s.width == 1) write(s, s.w[hc_attn_write], s.w[hc_attn_mix], s.slot(update));
    }

    // On a group, the summed update of the part just run written into the streams; a routed layer's routed sum is normed and raised from the latent into the shared expert's first.
    void join(const Step& s) const override {
        const size_t E = size_t(cfg_.n_embd), rows = s.rows;
        if (s.joins == Part::mixer) return write(s, s.w[hc_attn_write], s.w[hc_attn_mix], s.partial);
        if (s.kind & moe) {
            const size_t L = size_t(cfg_.latent);
            const backend::Slice sum{s.partial.buffer, s.partial.offset + rows * E};
            s.b.rms_norm_rows(sum, sum, s.w[ffn_routed_norm].slice(), rows, L, L, cfg_.rms_eps, s.runs);
            s.b.matmul_add(s.w[ffn_latent_up].operand(), sum, s.partial, L, E, rows, s.runs, s.dtype);
        }
        write(s, s.w[hc_ffn_write], s.w[hc_ffn_mix], s.partial);
    }

    // A GDP layer's recurrence over the rows its mixer saved, phase 0 the conv and phase 1 the delta rule.
    void recur(const Step& s) const override {
        if (s.phase != 1) s.b.causal_conv_silu(s.slot(conv), s.slot(raw), s.w[ssm_conv1d].slice(), s.state_layer, s.states, s.n_views);
        if (s.phase != 0)
            s.b.gated_delta_rule(s.slot(out), s.slot(conv), s.slot(alpha), s.slot(beta), s.w[ssm_a].slice(), s.w[ssm_dt].slice(), s.state_layer, s.states, s.n_views,
                                 decay_floor());
    }

    // The dense block, or the latent MoE over the shortcut beside the shared expert over the part's read, each through the clamped squared ReLU.
    void ffn(const Step& s) const override {
        if (!(s.kind & (dense | moe))) return;
        const Config& c = cfg_;
        const Weight* w = s.w;
        const size_t E = size_t(c.n_embd), rows = s.rows;
        const backend::Slice h = s.slot(h_rows), a = s.slot(act), u = s.slot(update);
        read(s, w[hc_ffn_read], w[ffn_norm], h);
        if (s.kind & dense) {
            const Weight &up = w[ffn_up], &down = w[ffn_down];
            s.b.matmul(up.operand(), h, a, E, up.nout, rows, s.runs, s.dtype);
            s.b.clamped_relu_sq(a, a, rows * up.nout, kClamp);
            s.b.matmul(down.operand(), a, s.width > 1 ? s.partial : u, down.nin, E, rows, s.runs, s.dtype);
        } else {
            latent_moe(s, s.slot(shortcut), h, u);
        }
        if (s.width == 1) write(s, w[hc_ffn_write], w[hc_ffn_mix], u);
    }

    // The wanted rows' streams read by the head's weights and normed, then the logits.
    void head(const HeadStep& s) const override {
        const size_t S = size_t(cfg_.streams), E = size_t(cfg_.n_embd);
        s.gather(s.slot(head_rows), 0, S * E);
        s.b.hc_collapse_norm(s.slot(h_rows), s.slot(head_rows), s.w[hc_head_read].slice(), s.w[output_norm].slice(), s.want, S, E, cfg_.rms_eps, backend::HcWeights::shared);
        const Weight& o = s.w[output];
        s.b.matmul_logits(o.operand(), s.slot(h_rows), s.logits, o.nin, o.nout, s.want, s.head_runs, s.dtype);
    }

    // Every pass row's final hidden kept residual-wide for the carried row, then the MTP block's K, V and index key from each token and the hidden row before it (docs/src/model-arch-nemochonk.md).
    // Position 0's row, with no hidden row before it, no draft attends (ModelPlan::draft_first).
    void draft_rows(const DraftRowsStep& s) const override {
        if (s.phase > 0) throw std::logic_error("inference: the nemochonk MTP block's context rows run on the head's device");
        const Weight* w = s.w;
        const size_t S = size_t(cfg_.streams), E = size_t(cfg_.n_embd), rows = s.rows;
        const backend::Slice hidden = s.slot(h_rows), pair = s.slot(draft_pair), x = s.slot(draft_x);
        if (!s.indices || s.indices_size < backend::size_mul(rows, S)) throw std::runtime_error("inference: the nemochonk MTP rows' index scratch is too small");
        s.b.hc_collapse_norm(hidden, s.x, w[hc_head_read].slice(), w[output_norm].slice(), rows, S, E, cfg_.rms_eps, backend::HcWeights::shared);
        for (size_t q = 0; q < rows * S; ++q) s.indices[q] = uint32_t(q / S);
        s.b.gather_rows(s.slot(draft_hidden), hidden, E, s.indices, rows * S);
        blocks::embed(s, w[token_embd], s.ids, pair);
        const size_t prev = pair.offset + rows * E;
        for (size_t e = 0, r0 = 0; e < s.runs.n; r0 = s.runs.runs[e++].end) {
            const size_t r1 = s.runs.runs[e].end;
            s.b.copy(*pair.buffer, (prev + r0 * E) * sizeof(float), *s.carry[e].buffer, s.carry[e].offset * sizeof(float), E * sizeof(float));
            if (r1 - r0 > 1)
                s.b.copy(*pair.buffer, (prev + (r0 + 1) * E) * sizeof(float), *hidden.buffer, (hidden.offset + r0 * E) * sizeof(float), (r1 - r0 - 1) * E * sizeof(float));
        }
        blocks::nextn_input(s, w[nextn_enorm], w[nextn_hnorm], w[nextn_eh_proj], pair, s.slot(draft_side), x, cfg_.rms_eps);
        s.b.rms_norm_rows(hidden, x, w[attn_norm].slice(), rows, E, E, cfg_.rms_eps, s.runs);
        sparse_mqa(s, false);
    }

    // A draft row a sequence: its token and the hidden row before it through eh_proj, the block's sparse MQA and latent MoE on one stream, shared_head_norm into `out`, the head into `logits` and its argmax into the next id.
    // A chain's later draft reads the block's own normed output as its hidden row; the first reads the target's carried row, residual-wide.
    void draft(const DraftStep& s) const override {
        backend::Backend& b = s.b;
        const Weight* w = s.w;
        const size_t E = size_t(cfg_.n_embd), n = s.rows, carried = size_t(cfg_.streams) * E;
        const float eps = cfg_.rms_eps;
        const backend::Slice pair = s.slot(draft_pair), x = s.slot(draft_x), h = s.slot(h_rows);
        const bool cut = s.kind & mtp_shortcut;
        if (s.phase <= 0) {
            b.embed_ids(pair, w[token_embd].operand(), w[token_embd].nin, w[token_embd].nout, s.id, n);
            const size_t prev = pair.offset + n * E;
            if (s.prev_rows)
                for (size_t i = 0; i < n; ++i)
                    b.copy(*pair.buffer, (prev + i * E) * sizeof(float), *s.prev.buffer, (s.prev.offset + size_t(s.prev_rows[i]) * carried) * sizeof(float), E * sizeof(float));
            else
                b.copy(*pair.buffer, prev * sizeof(float), *s.prev.buffer, s.prev.offset * sizeof(float), n * E * sizeof(float));
            blocks::nextn_input(s, w[nextn_enorm], w[nextn_hnorm], w[nextn_eh_proj], pair, s.slot(draft_side), x, eps);
            b.rms_norm_rows(h, x, w[attn_norm].slice(), n, E, E, eps, s.runs);
            if (cut) b.rms_norm_rows(s.slot(shortcut), x, w[ffn_pre_exp_norm].slice(), n, E, E, eps, s.runs);
            std::vector<uint32_t> lens(n);
            for (size_t r = 0; r < n; ++r) lens[r] = s.pos[r] + 1;
            b.write(*s.at[index_lens].buffer, s.at[index_lens].offset * sizeof(float), lens.data(), n * sizeof(uint32_t));
            sparse_mqa(s, true);
            const Weight& o = w[attn_output];
            b.matmul_add(o.operand(), s.slot(out), x, o.nin, E, n, s.runs, s.dtype);
        }
        if (s.phase < 0 || s.phase == 1) {
            const backend::Slice u = s.slot(update);
            b.rms_norm_rows(h, x, w[ffn_norm].slice(), n, E, E, eps, s.runs);
            latent_moe(s, cut ? s.slot(shortcut) : h, h, u);
            b.add(x, u, n * E);
        }
        if (s.phase < 0 || s.phase == 2) {
            b.rms_norm_rows(s.out, x, w[nextn_shared_head_norm].slice(), n, E, E, eps);
            blocks::draft_head(s, w[output], s.out, E);
        }
    }

private:
    // The clamp of the squared ReLU, relu(16 tanh(x / 16))^2, which the file does not carry (docs/NEMOCHONK.md, Latent MoE).
    static constexpr float kClamp = 16.0f;

    static void add_role(LayerPlan& layer, const std::string& pre, uint16_t id, Part part, RoleKind kind, const char* name, uint64_t in, uint64_t out = 1,
                         uint64_t experts = 0, Stream stream = Stream::none) {
        layer.roles.push_back({id, part, kind, pre + name, "", in, out, experts, stream});
        layer.roles.back().repack = kind == RoleKind::experts;
    }

    // A sparse MQA block's roles and ops, its cache KV with each position's index key a pooled row of one position beside K and V.
    void mqa_roles(LayerPlan& layer, const std::string& pre, Part part) const {
        const Config& c = cfg_;
        const uint64_t E = uint64_t(c.n_embd), NH = uint64_t(c.heads), HD = uint64_t(c.head_dim), IH = uint64_t(c.indexer_heads), ID = uint64_t(c.indexer_dim);
        layer.cache = Cache::kv;
        add_role(layer, pre, attn_q, part, RoleKind::matrix, "attn_q.weight", E, NH * HD);
        add_role(layer, pre, attn_k, part, RoleKind::matrix, "attn_k.weight", E, HD);
        add_role(layer, pre, attn_v, part, RoleKind::matrix, "attn_v.weight", E, HD);
        add_role(layer, pre, attn_output, part, RoleKind::matrix, "attn_output.weight", NH * HD, E);
        add_role(layer, pre, index_q_norm, part, RoleKind::norm, "indexer.q_norm.weight", E);
        add_role(layer, pre, index_q_bias, part, RoleKind::norm, "indexer.q_norm.bias", E);
        add_role(layer, pre, index_q, part, RoleKind::matrix, "indexer.attn_q_b.weight", E, IH * ID);
        add_role(layer, pre, index_k, part, RoleKind::matrix, "indexer.attn_k.weight", E, ID);
        add_role(layer, pre, index_k_norm, part, RoleKind::norm, "indexer.k_norm.weight", ID);
        add_role(layer, pre, index_k_bias, part, RoleKind::norm, "indexer.k_norm.bias", ID);
        add_role(layer, pre, index_proj, part, RoleKind::matrix, "indexer.proj.weight", E, IH);
        layer.kv_pool = 1;
        layer.kv_pool_width = size_t(ID);
        for (backend::Op op : {backend::Op::layer_norm, backend::Op::pool_write, backend::Op::indexer_scores, backend::Op::topk_rows, backend::Op::sparse_attention})
            layer.ops.push_back({part, op});
    }

    // A latent MoE's router, its experts in the latent and its shared expert, with its ops; `copy` and `window` say how its matrices and its expert stacks stream.
    void moe_roles(LayerPlan& layer, const std::string& pre, Part part, Stream copy, Stream window) const {
        const Config& c = cfg_;
        const uint64_t E = uint64_t(c.n_embd), X = uint64_t(c.n_expert), F = uint64_t(c.expert_ff), L = uint64_t(c.latent);
        add_role(layer, pre, ffn_gate_inp, part, RoleKind::matrix, "ffn_gate_inp.weight", E, X, 0, copy);
        // One row's router reads a narrower copy where one launch scores and picks, which a bias on the logits keeps apart (Backend::moe_router).
        layer.roles.back().repack = c.bias_space != BiasSpace::logit, layer.roles.back().reader = backend::MatrixReader::router;
        add_role(layer, pre, exp_probs_b, part, RoleKind::norm, "exp_probs_b.bias", X, 1, 0, copy);
        add_role(layer, pre, ffn_latent_down, part, RoleKind::matrix, "ffn_latent_down.weight", E, L, 0, copy);
        add_role(layer, pre, ffn_up_exps, part, RoleKind::experts, "ffn_up_exps.weight", L, F, X, window);
        add_role(layer, pre, ffn_down_exps, part, RoleKind::experts, "ffn_down_exps.weight", F, L, X, window);
        add_role(layer, pre, ffn_routed_norm, part, RoleKind::norm, "ffn_routed_norm.weight", L, 1, 0, copy);
        add_role(layer, pre, ffn_latent_up, part, RoleKind::matrix, "ffn_latent_up.weight", L, E, 0, copy);
        add_role(layer, pre, ffn_up_shexp, part, RoleKind::matrix, "ffn_up_shexp.weight", E, F, 0, copy);
        add_role(layer, pre, ffn_down_shexp, part, RoleKind::matrix, "ffn_down_shexp.weight", F, E, 0, copy);
        layer.ops.push_back({part, backend::Op::routed_experts});
        layer.ops.push_back({part, backend::Op::sigmoid_routing});
        if (c.bias_space == BiasSpace::logit) layer.ops.push_back({part, backend::Op::logit_bias_routing});
    }

    // The latent MoE: the router and latent_down over `routed`, the chosen experts in the latent through the clamped squared ReLU, routed_norm and latent_up into `u`, then the shared expert over `shared` added to it.
    // On a group the member's routed sum and shared expert are its partial rows, the routed sum rows * E floats in, and the join norms and raises the summed latent (join).
    void latent_moe(const Step& s, backend::Slice routed, backend::Slice shared, backend::Slice u) const {
        const Config& c = cfg_;
        const Weight* w = s.w;
        const size_t E = size_t(c.n_embd), rows = s.rows, k = size_t(c.n_expert_used), X = size_t(c.n_expert), L = size_t(c.latent);
        const bool group = s.width > 1;
        const backend::Slice a = s.slot(act), sum = group ? backend::Slice{s.partial.buffer, s.partial.offset + rows * E} : s.slot(routed_sum);
        const Weight &router = w[ffn_gate_inp], &up = w[ffn_up_exps], &down = w[ffn_down_exps];
        const backend::RouteRule rule = c.bias_space == BiasSpace::logit ? backend::RouteRule::sigmoid_logit_bias(w[exp_probs_b].slice(), c.routed_scale, true)
                                                                         : backend::RouteRule::sigmoid(w[exp_probs_b].slice(), c.routed_scale, true);
        // The scores and the picks are one call, which a device may run as one launch with the same bits (Backend::moe_router).
        backend::MoeStep route{};
        route.router = {router.operand(), s.slot(router_logits), X};
        route.k = k;
        route.rule = rule;
        route.ids = s.slot(expert_ids);
        route.weights = s.slot(expert_weights);
        s.b.moe_router(route, routed, E, rows, s.runs);
        if (!s.again) blocks::report_routes(s, k, s.slot(expert_ids), s.slot(router_logits), X);
        s.b.matmul(w[ffn_latent_down].operand(), routed, s.slot(latent), E, L, rows, s.runs, s.dtype);
        if (s.experts) {
            backend::MoeStep m{};
            m.router.rows = X;
            m.k = k;
            m.rule = rule;
            m.ids = s.slot(expert_ids);
            m.weights = s.slot(expert_weights);
            m.up = blocks::projection(up, a);
            m.down = down.operand();
            m.act = a;
            m.zero = s.tables[0].get();
            m.scratch = s.scratch;
            m.slots = s.experts;
            m.held = s.held;
            m.pass = s.pass;
            m.again = s.again;
            m.pause = s.pause;
            m.relu_sq_cap = kClamp;
            s.b.moe_step(m, s.slot(latent), sum, L, rows, s.runs, s.dtype);
        } else {
            const backend::Backend::Routing routing{s.slot(expert_ids), s.slot(expert_weights), k, X};
            s.b.matmul_experts({blocks::projection(up, a)}, s.slot(latent), L, rows, routing, s.runs, s.dtype);
            s.b.clamped_relu_sq(a, a, rows * k * up.nout, kClamp);
            s.b.matmul_experts_add(down.operand(), a, sum, down.nin, L, rows, routing, s.runs, s.dtype, s.tables[0].get());
        }
        if (!group) {
            s.b.rms_norm_rows(sum, sum, w[ffn_routed_norm].slice(), rows, L, L, c.rms_eps, s.runs);
            s.b.matmul(w[ffn_latent_up].operand(), sum, u, L, E, rows, s.runs, s.dtype);
        }
        const Weight &sup = w[ffn_up_shexp], &sdown = w[ffn_down_shexp];
        s.b.matmul(sup.operand(), shared, a, E, sup.nout, rows, s.runs, s.dtype);
        s.b.clamped_relu_sq(a, a, rows * sup.nout, kClamp);
        if (group) s.b.matmul(sdown.operand(), a, s.partial, sdown.nin, E, rows, s.runs, s.dtype);
        else s.b.matmul_add(sdown.operand(), a, u, sdown.nin, E, rows, s.runs, s.dtype);
    }

    float decay_floor() const { return cfg_.decay_min ? *cfg_.decay_min : -std::numeric_limits<float>::infinity(); }

    // A part's read of the streams by its fixed weights, then its norm, into `dst`.
    void read(const Step& s, const Weight& weights, const Weight& norm, backend::Slice dst) const {
        const size_t S = size_t(cfg_.streams);
        s.b.hc_collapse_norm(dst, s.x, weights.slice(), norm.slice(), s.rows, S, size_t(cfg_.n_embd), cfg_.rms_eps, backend::HcWeights::shared);
    }

    // The part's update `u` written into the streams, X'_i = sum_j mix[i][j] X_j + write_i u.
    void write(const Step& s, const Weight& weights, const Weight& mix, backend::CSlice u) const {
        const size_t S = size_t(cfg_.streams);
        s.b.hc_expand(s.x, u, s.x, weights.slice(), mix.slice(), s.rows, S, size_t(cfg_.n_embd), backend::CombOrder::dest_source, backend::HcWeights::shared);
    }

    // The gated DeltaProduct: q, the steps' keys and values formed into one raw row, its conv, the delta rule over the steps, the gate before the norm (docs/NEMOCHONK.md, GDP).
    void delta_product(const Step& s) const {
        const Config& c = cfg_;
        const Weight* w = s.w;
        // A group member's heads are its share of the plan's (Step::width).
        const size_t E = size_t(c.n_embd), H = size_t(c.gdp_heads) / s.width, D = size_t(c.gdp_qk_dim), Dv = size_t(c.gdp_v_dim), R = steps_;
        const size_t Q = H * D, K = R * H * D, V = R * H * Dv, C = Q + K + V;
        const backend::Slice h = s.slot(h_rows), r = s.slot(raw);
        const backend::Slice rk{r.buffer, r.offset + Q}, rv{r.buffer, r.offset + Q + K};
        // One row's q, k and v lie one after another in the raw row, so the projections write it themselves.
        const bool one = s.rows == 1;
        s.b.matmul_group({blocks::projection(w[gdp_q], one ? r : s.slot(proj_a)), blocks::projection(w[gdp_k], one ? rk : s.slot(proj_b)), blocks::projection(w[gdp_v], one ? rv : s.slot(proj_c)),
                          blocks::projection(w[attn_gate], s.slot(gate)), blocks::projection(w[ssm_alpha], s.slot(alpha)), blocks::projection(w[ssm_beta], s.slot(beta))},
                         h, E, s.rows, s.runs, s.dtype);
        if (!one) {
            s.b.copy_rows(r, C, s.slot(proj_a), Q, s.rows, Q, false);
            s.b.copy_rows(rk, C, s.slot(proj_b), K, s.rows, K, false);
            s.b.copy_rows(rv, C, s.slot(proj_c), V, s.rows, V, false);
        }
        // The products above wrote their slots, so the step is `projected`.
        const backend::DeltaStep d{{{}, r, C}, {{}, s.slot(gate), H * Dv}, {{}, s.slot(alpha), H}, {{}, s.slot(beta), R * H},
                                   w[ssm_conv1d].slice(), w[ssm_a].slice(), w[ssm_dt].slice(), w[ssm_norm].slice(), s.slot(conv), s.slot(out), c.rms_eps, backend::NormGate::silu_first, decay_floor(), true};
        s.b.delta_step(d, h, E, s.rows, s.state_layer, s.states, s.n_views, s.runs, s.dtype);
    }

    // Sparse MQA: K, V and the normed index key stored, then unless `attend` is off the indexer's scores over every visible position, its top_k and attention over the picks (docs/NEMOCHONK.md, Sparse MQA).
    // A row seeing top_k positions or fewer picks them all, as the scores past its length are -inf.
    void sparse_mqa(const Step& s, bool attend = true) const {
        const Config& c = cfg_;
        const Weight* w = s.w;
        const size_t E = size_t(c.n_embd), NH = size_t(c.heads) / s.width, HD = size_t(c.head_dim), IH = size_t(c.indexer_heads), ID = size_t(c.indexer_dim);
        const size_t top = size_t(c.top_k);
        const backend::Slice h = s.slot(h_rows), q = s.slot(raw), k = s.slot(alpha), v = s.slot(beta), iq = s.slot(gate), ik = s.slot(proj_b), weights = s.slot(proj_c);
        if (attend)
            s.b.matmul_group({blocks::projection(w[attn_q], q), blocks::projection(w[attn_k], k), blocks::projection(w[attn_v], v),
                              blocks::projection(w[index_k], s.slot(conv)), blocks::projection(w[index_proj], weights)},
                             h, E, s.rows, s.runs, s.dtype);
        else
            s.b.matmul_group({blocks::projection(w[attn_k], k), blocks::projection(w[attn_v], v), blocks::projection(w[index_k], s.slot(conv))}, h, E, s.rows, s.runs, s.dtype);
        s.b.layer_norm_rows(ik, s.slot(conv), w[index_k_norm].slice(), w[index_k_bias].slice(), s.rows, ID, ID, c.indexer_eps);
        if (attend) {
            s.b.layer_norm_rows(s.slot(proj_a), h, w[index_q_norm].slice(), w[index_q_bias].slice(), s.rows, E, E, c.indexer_eps);
            s.b.matmul(w[index_q].operand(), s.slot(proj_a), iq, E, IH * ID, s.rows, s.runs, s.dtype);
        }
        s.b.kv_write(s.kv_layer, s.views, s.n_views, k, v);
        s.b.pool_write(s.kv_layer, s.views, s.n_views, ik);
        if (!attend) return;
        size_t n = top;
        for (size_t e = 0; e < s.n_views; ++e) n = std::max(n, s.views[e].length + s.views[e].nq);
        s.b.indexer_scores(s.slot(index_scores), iq, s.kv_layer, s.views, s.n_views, weights, 1.0f / std::sqrt(float(ID * IH)), IH, ID, backend::ModelFormat::f32, n);
        s.b.topk_rows(s.slot(index_picks), s.slot(index_scores), s.slot(index_lens), s.rows, n, top, 0);
        s.b.sparse_attention(q, s.kv_layer, s.views, s.n_views, s.slot(index_picks), top, s.slot(out), int(NH), 1, int(HD));
    }

    Config cfg_;
    size_t steps_;
    rope::Policy rope_;
};

inline std::shared_ptr<const Architecture> open(const gguf::GGUFModel& m, const std::string&, const rope::Request& request) {
    const Config c = read_config(m);
    return std::make_shared<const Nemochonk>(c, householder_steps(c, m), request);
}

} // namespace infer::nemochonk
