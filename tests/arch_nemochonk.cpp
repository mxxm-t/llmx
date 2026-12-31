// The nemochonk module (docs/NEMOCHONK.md): the keys tests/fixture_nemochonk.py writes for its nano and flash fixtures read as written, every key the model reads required and the values it assumes refused when they differ.
// Its plan of those fixtures' tensors, the Householder steps read from attn_k's shape, and the plan's refusals.
#include <algorithm>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cpu/cpu_backend.hpp"
#include "cut_passes.hpp"
#include "format/gguf.hpp"
#include "model/arch/nemochonk/model.hpp"
#include "model/arch/registry.hpp"
#include "model/place.hpp"
#include "model/shard.hpp"
#include "product_groups.hpp"
#include "stepped_cache.hpp"

namespace {
int failures = 0;
using infer::nemochonk::BiasSpace;
using infer::nemochonk::Ffn;
using infer::nemochonk::Mixer;
using Keys = std::vector<std::pair<std::string, gguf::MetaValue>>;

void require(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

std::string refusal(const std::function<void()>& f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return {};
}

gguf::MetaValue u32(uint64_t v) {
    gguf::MetaValue m;
    m.vtype = gguf::V_UINT32;
    m.u = v;
    return m;
}

gguf::MetaValue f32(float v) {
    gguf::MetaValue m;
    m.vtype = gguf::V_FLOAT32;
    std::memcpy(&m.fb, &v, sizeof v);
    m.f64 = v;
    return m;
}

gguf::MetaValue boolean(bool v) {
    gguf::MetaValue m;
    m.vtype = gguf::V_BOOL;
    m.b = v;
    return m;
}

gguf::MetaValue text(const std::string& s) {
    gguf::MetaValue m;
    m.vtype = gguf::V_STRING;
    m.s = s;
    return m;
}

gguf::MetaValue u32s(const std::vector<uint64_t>& values) {
    gguf::MetaValue m;
    m.vtype = gguf::V_ARRAY;
    m.u = gguf::V_UINT32;
    for (uint64_t v : values) m.arr.push_back(u32(v));
    return m;
}

// The fixture's blocks M-, M, *E, ME, *-, M and the MTP block *E, at its widths; flash bounds the decay and adds the bias to the logits.
Keys fixture_keys(bool flash) {
    const std::string p = "nemochonk.";
    Keys keys = {
        {p + "block_count", u32(7)}, {p + "context_length", u32(4096)}, {p + "embedding_length", u32(48)},
        {p + "feed_forward_length", u32s({64, 0, 0, 0, 64, 0, 0})}, {p + "attention.head_count", u32(2)},
        {p + "attention.head_count_kv", u32s({0, 0, 1, 0, 1, 0, 1})}, {p + "attention.layer_norm_rms_epsilon", f32(1e-5f)},
        {p + "attention.key_length", u32(16)}, {p + "attention.value_length", u32(16)}, {p + "expert_count", u32(8)},
        {p + "expert_used_count", u32(3)}, {p + "expert_shared_count", u32(1)}, {p + "expert_feed_forward_length", u32s({0, 0, 64, 64, 0, 0, 64})},
        {p + "expert_weights_scale", f32(3.16f)}, {p + "expert_weights_norm", boolean(true)}, {p + "expert_gating_func", u32(2)},
        {p + "moe_latent_size", u32(32)}, {p + "attention.indexer.head_count", u32(8)}, {p + "attention.indexer.key_length", u32(8)},
        {p + "attention.indexer.top_k", u32(5)}, {p + "attention.layer_norm_epsilon", f32(1e-6f)}, {p + "ssm.conv_kernel", u32(4)},
        {p + "ssm.group_count", u32(2)}, {p + "ssm.state_size", u32(8)}, {p + "ssm.time_step_rank", u32(2)}, {p + "ssm.inner_size", u32(8)},
        {p + "router_bias_space", text(flash ? "logit" : "score")}, {p + "hyper_connection.count", u32(3)}, {p + "vocab_size", u32(272)},
        {p + "nextn_predict_layers", u32(1)},
    };
    if (flash) keys.push_back({p + "ssm.decay_min", f32(-1.0f)});
    return keys;
}

gguf::GGUFModel file(const Keys& keys) {
    gguf::GGUFModel m;
    for (const auto& [k, v] : keys) m.kv.push_back({k, v});
    return m;
}

gguf::GGUFModel with(const std::string& key, const gguf::MetaValue& value) {
    Keys keys = fixture_keys(key == "ssm.decay_min");
    for (auto& kv : keys)
        if (kv.first == "nemochonk." + key) kv.second = value;
    return file(keys);
}

void reads_fixtures() {
    for (const bool flash : {false, true}) {
        const infer::nemochonk::Config c = infer::nemochonk::read_config(file(fixture_keys(flash)));
        const std::string name = flash ? "flash" : "nano";
        std::string kinds;
        for (const auto& l : c.layers) kinds += std::string(l.mixer == Mixer::mqa ? "*" : "M") + (l.ffn == Ffn::dense ? "-" : l.ffn == Ffn::moe ? "E" : "");
        require(kinds == "M-M*EME*-M" && c.n_mtp == 1, name + ": the layers read as " + kinds + " and " + std::to_string(c.n_mtp) + " MTP blocks");
        require(c.n_embd == 48 && c.vocab == 272 && c.streams == 3 && c.dense_ff == 64 && c.heads == 2 && c.head_dim == 16 && c.indexer_heads == 8 &&
                    c.indexer_dim == 8 && c.top_k == 5 && c.gdp_heads == 2 && c.gdp_qk_dim == 8 && c.gdp_v_dim == 4 && c.conv_kernel == 4 &&
                    c.n_expert == 8 && c.n_expert_used == 3 && c.expert_ff == 64 && c.latent == 32 && c.routed_scale == 3.16f &&
                    c.rms_eps == 1e-5f && c.indexer_eps == 1e-6f,
                name + ": the widths were not read as written");
        require(c.bias_space == (flash ? BiasSpace::logit : BiasSpace::score), name + ": the router bias space");
        require(flash ? c.decay_min == -1.0f : !c.decay_min, name + ": the decay bound");
    }
    // A file without the MTP block reads its layers alone.
    Keys keys = fixture_keys(false);
    for (auto& kv : keys) {
        if (kv.first == "nemochonk.block_count") kv.second = u32(6);
        if (kv.first == "nemochonk.feed_forward_length") kv.second = u32s({64, 0, 0, 0, 64, 0});
        if (kv.first == "nemochonk.attention.head_count_kv") kv.second = u32s({0, 0, 1, 0, 1, 0});
        if (kv.first == "nemochonk.expert_feed_forward_length") kv.second = u32s({0, 0, 64, 64, 0, 0});
    }
    keys.pop_back();
    const infer::nemochonk::Config c = infer::nemochonk::read_config(file(keys));
    require(c.layers.size() == 6 && c.n_mtp == 0, "a file without nextn_predict_layers is not its 6 layers alone");
}

void every_key_required() {
    const Keys all = fixture_keys(true);
    for (size_t i = 0; i < all.size(); ++i) {
        Keys keys = all;
        const std::string key = keys[i].first;
        // A file without the MTP block, or without a decay bound as Nano's, leaves these out.
        if (key == "nemochonk.nextn_predict_layers" || key == "nemochonk.ssm.decay_min") continue;
        keys.erase(keys.begin() + long(i));
        const std::string why = refusal([&] { infer::nemochonk::read_config(file(keys)); });
        require(why == "inference: missing metadata " + key, key + " removed gave \"" + why + "\"");
    }
}

void held_values() {
    const std::string p = "inference: unsupported metadata nemochonk.";
    const auto refused = [&](const std::string& key, const gguf::MetaValue& v, const std::string& want) {
        const std::string why = refusal([&] { infer::nemochonk::read_config(with(key, v)); });
        require(why == want, key + " changed gave \"" + why + "\", not \"" + want + "\"");
    };
    refused("attention.value_length", u32(8), p + "attention.value_length");
    refused("ssm.time_step_rank", u32(4), p + "ssm.time_step_rank");
    refused("ssm.inner_size", u32(9), p + "ssm.inner_size");
    refused("expert_used_count", u32(9), p + "expert_used_count");
    refused("expert_shared_count", u32(2), p + "expert_shared_count");
    refused("expert_gating_func", u32(1), p + "expert_gating_func");
    refused("expert_weights_norm", boolean(false), p + "expert_weights_norm");
    refused("router_bias_space", text("both"), p + "router_bias_space");
    refused("ssm.decay_min", f32(0.5f), p + "ssm.decay_min");
    refused("nextn_predict_layers", u32(7), p + "nextn_predict_layers");
    refused("feed_forward_length", u32s({64, 0, 0, 0, 32, 0, 0}), p + "feed_forward_length");
    refused("expert_feed_forward_length", u32s({0, 0, 64, 32, 0, 0, 64}), p + "expert_feed_forward_length");
    refused("feed_forward_length", u32s({64, 0, 0}), "inference: the nemochonk per-layer arrays do not cover its 7 blocks");
    refused("attention.head_count_kv", u32s({0, 0, 2, 0, 1, 0, 1}), "inference: unsupported nemochonk layer 2");
    refused("feed_forward_length", u32s({64, 0, 64, 0, 64, 0, 0}), "inference: unsupported nemochonk layer 2");
    refused("attention.head_count_kv", u32s({0, 0, 1, 0, 1, 0, 0}), "inference: the nemochonk MTP block 6 is not sparse attention with a latent MoE");
}

using Shapes = std::vector<std::pair<std::string, std::vector<uint64_t>>>;

// The fixture's tensors in GGUF order (fastest dimension first), as tests/fixture_nemochonk.py's parameter_shapes gives them; a step count other than 3 writes layer `at`'s attn_k, attn_v and ssm_beta for it.
Shapes fixture_tensors(bool mtp_shortcut, bool mtp = true, uint64_t steps = 3, int at = -1) {
    const uint64_t E = 48, V = 272, S = 3, H = 2, D = 8, Dv = 4, NH = 2, HD = 16, IH = 8, ID = 8, X = 8, F = 64, L = 32, FD = 64;
    const std::vector<std::string> kinds = {"M-", "M", "*E", "ME", "*-", "M", "*E"};
    Shapes t = {{"token_embd.weight", {E, V}}, {"output.weight", {E, V}}, {"output_norm.weight", {E}}, {"hc_head_read.weight", {S}}};
    const int last = int(kinds.size()) - 1;
    for (int b = 0; b < (mtp ? last + 1 : last); ++b) {
        const std::string p = "blk." + std::to_string(b) + ".", kind = kinds[size_t(b)];
        const uint64_t R = b == at ? steps : 3;
        t.push_back({p + "attn_norm.weight", {E}});
        if (b != last) t.insert(t.end(), {{p + "hc_attn_read.weight", {S}}, {p + "hc_attn_mix.weight", {S, S}}, {p + "hc_attn_write.weight", {S}}});
        if (kind[0] == 'M')
            t.insert(t.end(), {{p + "attn_q.weight", {E, H * D}}, {p + "attn_k.weight", {E, R * H * D}}, {p + "attn_v.weight", {E, R * H * Dv}},
                               {p + "ssm_conv1d.weight", {backend::kConvTaps, H * D * (1 + R) + R * H * Dv}}, {p + "ssm_beta.weight", {E, R * H}},
                               {p + "ssm_alpha.weight", {E, H}}, {p + "ssm_dt.bias", {H}}, {p + "ssm_a.weight", {H}}, {p + "ssm_norm.weight", {H * Dv}},
                               {p + "attn_gate.weight", {E, H * Dv}}, {p + "attn_output.weight", {H * Dv, E}}});
        else
            t.insert(t.end(), {{p + "attn_q.weight", {E, NH * HD}}, {p + "attn_k.weight", {E, HD}}, {p + "attn_v.weight", {E, HD}}, {p + "attn_output.weight", {NH * HD, E}},
                               {p + "indexer.q_norm.weight", {E}}, {p + "indexer.q_norm.bias", {E}}, {p + "indexer.attn_q_b.weight", {E, IH * ID}},
                               {p + "indexer.attn_k.weight", {E, ID}}, {p + "indexer.k_norm.weight", {ID}}, {p + "indexer.k_norm.bias", {ID}}, {p + "indexer.proj.weight", {E, IH}}});
        if (kind.size() == 1) continue;
        t.push_back({p + "ffn_norm.weight", {E}});
        if (b != last) t.insert(t.end(), {{p + "hc_ffn_read.weight", {S}}, {p + "hc_ffn_mix.weight", {S, S}}, {p + "hc_ffn_write.weight", {S}}});
        if (kind[1] == '-') {
            t.insert(t.end(), {{p + "ffn_up.weight", {E, FD}}, {p + "ffn_down.weight", {FD, E}}});
            continue;
        }
        t.insert(t.end(), {{p + "ffn_gate_inp.weight", {E, X}}, {p + "exp_probs_b.bias", {X}}, {p + "ffn_latent_down.weight", {E, L}}, {p + "ffn_up_exps.weight", {L, F, X}},
                           {p + "ffn_down_exps.weight", {F, L, X}}, {p + "ffn_routed_norm.weight", {L}}, {p + "ffn_latent_up.weight", {L, E}},
                           {p + "ffn_up_shexp.weight", {E, F}}, {p + "ffn_down_shexp.weight", {F, E}}});
        if (b != last) t.push_back({p + "hc_moe_read.weight", {S}});
        if (b != last || mtp_shortcut) t.push_back({p + "ffn_pre_exp_norm.weight", {E}});
    }
    if (mtp) {
        const std::string p = "blk." + std::to_string(last) + ".";
        t.insert(t.end(), {{p + "nextn.eh_proj.weight", {2 * E, E}}, {p + "nextn.enorm.weight", {E}}, {p + "nextn.hnorm.weight", {E}}, {p + "nextn.shared_head_norm.weight", {E}}});
    }
    return t;
}

std::vector<infer::TensorView> views_of(const Shapes& shapes) {
    std::vector<infer::TensorView> views;
    for (const auto& [name, shape] : shapes) views.push_back({name, shape, quant::GGML_TYPE_F32, nullptr, 0});
    return views;
}

gguf::GGUFModel model_of(bool flash, const Shapes& shapes) {
    gguf::GGUFModel m = file(fixture_keys(flash));
    for (const auto& [name, shape] : shapes) {
        gguf::TensorInfo info;
        info.name = name, info.ne = shape;
        m.tensors.push_back(info);
    }
    return m;
}

bool lists(const infer::LayerPlan& layer, backend::Op op) {
    for (const infer::OpUse& u : layer.ops)
        if (u.op == op) return true;
    return false;
}

// Both fixtures plan whole: every trunk tensor read and each role fitting its view, none of the MTP block's, the Householder steps from attn_k, and flash alone routing in logit space.
void plans_fixtures() {
    for (const bool flash : {false, true}) {
        const std::string name = flash ? "flash" : "nano";
        const infer::nemochonk::Config c = infer::nemochonk::read_config(file(fixture_keys(flash)));
        const Shapes shapes = fixture_tensors(!flash);
        const size_t steps = infer::nemochonk::householder_steps(c, model_of(flash, shapes));
        require(steps == 3, name + ": " + std::to_string(steps) + " Householder steps read from attn_k");
        const infer::nemochonk::Nemochonk arch(c, steps, {});
        const std::vector<infer::TensorView> views = views_of(shapes);
        const infer::TensorIndex index(views);
        const infer::ModelPlan p = arch.plan(index);
    require(p.literal_text && p.literal_text->empty(), "a request's control-token text reads as plain text, none kept");
        require(p.layers.size() == 6 && p.vocab == 272 && p.residual == 3 * 48 && p.state.steps == 3, name + ": the plan's layers, vocabulary, residual or steps are not the file's");
        // The GDP's six products and sparse MQA's five each run as one call; a group splits the GDP's heads and the query's.
        require(product_groups::priced(p, 1, 48, {16, 48, 24, 8, 2, 6}) && product_groups::priced(p, 1, 48, {32, 16, 16, 8, 8}), name + ": the fit does not price the mixers' products");
        require(product_groups::priced(p, 2, 48, {8, 24, 12, 4, 1, 3}) && product_groups::priced(p, 2, 48, {16, 16, 16, 8, 8}), name + ": a member of two does not price its share of the mixers' products");
        // A pass picks top_k of at least as many scores a row, so the scores' slot keeps that many where the pool covers fewer positions.
        for (const size_t positions : {1, 4, 5, 6, 64}) {
            infer::ModelPlan covered = p;
            infer::cover_positions(covered, positions);
            const size_t width = covered.slots[infer::nemochonk::index_scores];
            require(width == std::max(positions, size_t(c.top_k)), name + ": " + std::to_string(width) + " index scores a row where the tables cover " + std::to_string(positions) + " positions");
        }
        // A group sums each part's own floats, the latent only after a routed feed-forward part, and refuses a width where a part that joins its rows after the sum splits no role.
        size_t widest = 0;
        for (size_t l = 0; l < p.layers.size(); ++l) {
            const bool routed = c.layers[l].ffn == infer::nemochonk::Ffn::moe;
            require(p.layers[l].mixer_partial == size_t(c.n_embd) && p.layers[l].ffn_partial == size_t(c.n_embd) + (routed ? size_t(c.latent) : 0), name + ": layer " + std::to_string(l) + "'s partial rows");
            widest = std::max(widest, p.layers[l].ffn_partial);
            for (const infer::Part part : {infer::Part::mixer, infer::Part::ffn}) {
                infer::ModelPlan whole = p;
                bool any = false;
                for (infer::Role& role : whole.layers[l].roles)
                    if (role.part == part) role.shard = {}, any = true;
                const std::string why = refusal([&] { infer::shard::check_plan(whole, views, 2); });
                const std::string want = "inference: a tensor width of 2 needs layer " + std::to_string(l) + " to split a role of its " + (part == infer::Part::mixer ? "mixer" : "feed-forward part");
                require(why == (any ? want : ""), name + ": a whole part of layer " + std::to_string(l) + " at width 2 gave \"" + why + "\"");
            }
        }
        require(infer::sum_width(p) == (infer::embedding_split(p) ? p.residual : widest), name + ": the group's widest sum is not its widest part's");
        std::set<std::string> seen;
        for (const infer::Role& role : p.pass) {
            require(infer::role_fits(role, views[index.at(role.name)].shape, quant::GGML_TYPE_F32), name + ": pass role does not fit " + role.name);
            seen.insert(role.name);
        }
        for (size_t l = 0; l < p.layers.size(); ++l) {
            const infer::LayerPlan& layer = p.layers[l];
            for (const infer::Role& role : layer.roles) {
                require(role.name.rfind("blk." + std::to_string(l) + ".", 0) == 0, name + ": layer " + std::to_string(l) + " reads " + role.name);
                require(infer::role_fits(role, views[index.at(role.name)].shape, quant::GGML_TYPE_F32), name + ": role does not fit " + role.name);
                if (role.kind == infer::RoleKind::experts)
                    require(role.repack && !role.first_row, name + ": the expert stack " + role.name + " is not offered whole to the load's pack");
                seen.insert(role.name);
                if (role.id == infer::nemochonk::ffn_gate_inp)
                    require(role.repack == (c.bias_space == infer::nemochonk::BiasSpace::score) && role.reader == backend::MatrixReader::router, name + ": the router is not marked as moe_router reads it");
            }
            const bool gdp = c.layers[l].mixer == infer::nemochonk::Mixer::gdp, moe = c.layers[l].ffn == infer::nemochonk::Ffn::moe;
            require(lists(layer, backend::Op::delta_product) == gdp, name + ": layer " + std::to_string(l) + " lists the delta product " + (gdp ? "not" : "off a GDP layer"));
            require(lists(layer, backend::Op::logit_bias_routing) == (flash && moe), name + ": layer " + std::to_string(l) + "'s logit-space routing");
        }
        size_t trunk = 0;
        for (const auto& t : shapes) trunk += t.first.rfind("blk.6.", 0) != 0;
        require(seen.size() == trunk, name + ": the plan reads " + std::to_string(seen.size()) + " of the trunk's " + std::to_string(trunk) + " tensors");
    }
}

// The MTP block plans as the drafter: every tensor of block 6 and the target's embedding, readout, final norm and head, each fitting its view, its KV from position 1.
// Its routed input is the shortcut exactly where the block carries ffn_pre_exp_norm, which nano's does and flash's does not; the shortcut is not read from the variant, so either fixture is planned both ways.
void plans_drafter() {
    for (const bool flash : {false, true})
        for (const bool cut : {false, true}) {
            const std::string name = std::string(flash ? "flash" : "nano") + (cut ? " with" : " without") + " ffn_pre_exp_norm";
            const infer::nemochonk::Config c = infer::nemochonk::read_config(file(fixture_keys(flash)));
            const Shapes shapes = fixture_tensors(cut);
            const infer::nemochonk::Nemochonk arch(c, 3, {});
            const std::vector<infer::TensorView> views = views_of(shapes);
            const infer::TensorIndex index(views);
            infer::ModelPlan p = arch.plan(index);
            arch.plan_drafter(index, p);
            require(p.drafter.has_value() && p.draft_first == 1 && p.draft_groups && infer::drafts_whole(p) && p.drafter->cache == infer::Cache::kv && p.drafter->kv_pool == 1,
                    name + ": the drafter is not a KV block from position 1 that drafts whole on a tensor group");
            // The fixture's two GDP and two attention heads split at width 2, the drafter with them (docs/NEMOCHONK.md, section 10).
            infer::shard::check_plan(p, views, 2);
            const infer::LayerPlan& d = *p.drafter;
            require(bool(d.kind & infer::nemochonk::mtp_shortcut) == cut, name + ": the drafter's shortcut does not follow ffn_pre_exp_norm");
            require(lists(d, backend::Op::logit_bias_routing) == flash && lists(d, backend::Op::attention_first), name + ": the drafter's ops");
            std::set<std::string> seen;
            for (const infer::Role& role : d.roles) {
                require(role.part == infer::Part::draft, name + ": drafter role off the draft part " + role.name);
                require(infer::role_fits(role, views[index.at(role.name)].shape, quant::GGML_TYPE_F32), name + ": drafter role does not fit " + role.name);
                seen.insert(role.name);
            }
            size_t block = 0;
            for (const auto& t : shapes) block += t.first.rfind("blk.6.", 0) == 0;
            require(seen.size() == block + 4 && seen.count("blk.6.ffn_pre_exp_norm.weight") == size_t(cut) && seen.count("hc_head_read.weight"),
                    name + ": the drafter reads " + std::to_string(seen.size()) + " tensors, not block 6's " + std::to_string(block) + " and the target's 4");
        }
    // A file without the MTP block has no drafter.
    infer::nemochonk::Config c = infer::nemochonk::read_config(file(fixture_keys(false)));
    c.n_mtp = 0;
    const infer::nemochonk::Nemochonk arch(c, 3, {});
    const std::vector<infer::TensorView> views = views_of(fixture_tensors(true, false));
    const infer::TensorIndex index(views);
    infer::ModelPlan p = arch.plan(index);
    const std::string why = refusal([&] { arch.plan_drafter(index, p); });
    require(why == "inference: the file carries no MTP block for an embedded drafter", "a file without the MTP block gave \"" + why + "\"");
}

void plan_refusals() {
    const infer::nemochonk::Config c = infer::nemochonk::read_config(file(fixture_keys(false)));
    // attn_k one row past whole steps, and missing; the steps come from the first GDP layer.
    Shapes shapes = fixture_tensors(true);
    for (auto& [name, shape] : shapes)
        if (name == "blk.0.attn_k.weight") shape[1] += 1;
    std::string why = refusal([&] { infer::nemochonk::householder_steps(c, model_of(false, shapes)); });
    require(why == "inference: blk.0.attn_k.weight is not whole Householder steps of the GDP heads", "attn_k past whole steps gave \"" + why + "\"");
    shapes = fixture_tensors(true);
    shapes.erase(std::find_if(shapes.begin(), shapes.end(), [](const auto& t) { return t.first == "blk.0.attn_k.weight"; }));
    why = refusal([&] { infer::nemochonk::householder_steps(c, model_of(false, shapes)); });
    require(why == "inference: missing tensor blk.0.attn_k.weight", "attn_k removed gave \"" + why + "\"");
    require(infer::nemochonk::householder_steps(c, model_of(false, fixture_tensors(true, true, 2, 0))) == 2, "two steps are not read from attn_k");
    // A later GDP layer of two steps: its attn_k, attn_v and ssm_beta do not fit the first layer's three, and its other roles do.
    const infer::nemochonk::Nemochonk arch(c, 3, {});
    const std::vector<infer::TensorView> views = views_of(fixture_tensors(true, true, 2, 3));
    const infer::TensorIndex index(views);
    const infer::ModelPlan p = arch.plan(index);
    std::set<std::string> unfit;
    for (const infer::Role& role : p.layers[3].roles)
        if (!infer::role_fits(role, views[index.at(role.name)].shape, quant::GGML_TYPE_F32)) unfit.insert(role.name);
    require(unfit == std::set<std::string>{"blk.3.attn_k.weight", "blk.3.attn_v.weight", "blk.3.ssm_beta.weight", "blk.3.ssm_conv1d.weight"},
            "a two-step layer's unfit roles are " + std::to_string(unfit.size()) + ", not attn_k, attn_v, ssm_beta and the conv");
    // A stack of one expert may come without its third axis, which the reader drops when it is one.
    infer::Role lone = {};
    lone.kind = infer::RoleKind::experts;
    lone.in = 4, lone.out = 3, lone.experts = 1;
    const auto fits = [&](const std::vector<uint64_t>& shape) { return infer::role_fits(lone, shape, quant::GGML_TYPE_F32); };
    require(fits({4, 3}) && fits({4, 3, 1}) && !fits({4, 3, 2}) && !fits({4, 2}) && !fits({4}), "a stack of one expert is not [in, out] with a third axis of one or none");
    lone.experts = 2;
    require(fits({4, 3, 2}) && !fits({4, 3}) && !fits({4, 6}), "a stack of two experts fits without its third axis");
    // A layer with no feed-forward part refuses a tensor of one; layer 1 is a lone GDP mixer.
    for (const char* stray : {"ffn_norm.weight", "ffn_up.weight", "ffn_gate_inp.weight"}) {
        Shapes extra = fixture_tensors(true);
        extra.push_back({std::string("blk.1.") + stray, {48}});
        const std::vector<infer::TensorView> v = views_of(extra);
        const infer::TensorIndex i(v);
        why = refusal([&] { arch.plan(i); });
        require(why == std::string("inference: a tensor its layer's kind does not read blk.1.") + stray, std::string("blk.1.") + stray + " gave \"" + why + "\"");
    }
}

} // namespace

// The plan takes image rows at text positions under the vocabulary's [IMG], and none where the vocabulary has no such token.
void plans_images() {
    for (const bool marked : {false, true}) {
        const Shapes shapes = fixture_tensors(true);
        gguf::GGUFModel m = model_of(false, shapes);
        gguf::MetaValue tokens;
        tokens.vtype = gguf::V_ARRAY;
        for (const char* t : {"<unk>", "<s>", marked ? "[IMG]" : "[INST]"}) tokens.arr.push_back(text(t));
        m.kv.push_back({"tokenizer.ggml.tokens", tokens});
        const infer::nemochonk::Nemochonk arch(infer::nemochonk::read_config(m), 3, {});
        const std::vector<infer::TensorView> views = views_of(shapes);
        const infer::ModelPlan p = arch.plan(infer::TensorIndex(views));
        require(p.text_position_images == (marked ? std::optional<uint32_t>(2) : std::nullopt) && p.image_streams.empty() && !p.parts_join,
                marked ? "the plan marks image rows with the id of [IMG]" : "a vocabulary without [IMG] plans image rows");
    }
}

// The fixture file `path` with its context lengthened reads a prompt that keeps two states in one pass, on one CPU and over two CPU stages (check_kept_inside).
void kept_inside(const char* path) {
    gguf::GGUFModel m = gguf::read_gguf(path);
    gguf::map_payload(m);
    size_t layers = 0;
    for (auto& [key, value] : m.kv) {
        if (key == "nemochonk.context_length") value.u = 2048;
        if (key == "nemochonk.block_count") layers = size_t(value.u);
    }
    const infer::ModelWeights weights = infer::gguf_weights(m);
    infer::ModelOptions options;
    options.dtype = backend::Dtype::f32;
    options.state_slots = options.checkpoint_slots = 2;
    infer::Model one(weights, backend::make_cpu_backend(), options);
    check_kept_inside(one);
    infer::Placement placement;
    for (size_t l = 0; l < layers; ++l) placement.mixer_device.push_back(l >= layers / 2);
    placement.ffn_device = placement.mixer_device;
    placement.output_device = 1;
    infer::Model two(weights, {backend::make_cpu_backend(), backend::make_cpu_backend()}, placement, options);
    check_kept_inside(two);
}

// The fixture file `path` on a card with slots for three of its eight experts a layer, two stacks an expert, gives the bits of the model on the CPU at `dtype`, its layers' slots in one pool.
void slotted(const char* path, backend::Dtype dtype) {
    gguf::GGUFModel m = gguf::read_gguf(path);
    gguf::map_payload(m);
    const infer::ModelWeights weights = infer::gguf_weights(m);
    size_t experts = 0, routed = 0;
    for (const auto& t : weights.tensors) {
        if (t.name.find("_exps") != std::string::npos) experts += t.bytes;
        routed += t.name.find("ffn_down_exps") != std::string::npos;
    }
    infer::ModelOptions options;
    options.dtype = dtype;
    infer::Model whole(weights, backend::make_cpu_backend(), options);
    auto card = std::make_shared<SteppedCache>();
    card->room = size_t(1) << 28;
    infer::PlacementRequest request;
    request.names = {"card"};
    request.ubatch = 16;
    request.cpu_moe = -1;
    request.expert_cache = experts / 8 * 3;
    // A placement takes its dtype from the request, not from the options, and at f16 a token's MXFP4 rows meet quantized activations.
    request.dtype = dtype;
    infer::PlacedModel placed = infer::place_model(weights, std::vector<backend::BackendPtr>{card}, request, options);
    placed.model->fill_homes(placed.model->home_stacks());
    std::vector<uint32_t> prompt;
    for (int i = 0; i < 40; ++i) prompt.push_back(uint32_t((i * 37 + 11) % 200 + 40));
    const auto same = [&](const float* a, const float* b, size_t n, const char* what) {
        if (std::memcmp(a, b, n * sizeof(float))) throw std::runtime_error(std::string(what) + " with three of eight experts a layer in slots gives other logits than the CPU at " + backend::dtype_name(dtype));
    };
    const std::vector<float> want = whole.prefill(prompt), got = placed.model->prefill(prompt);
    if (want.empty() || want.size() != got.size()) throw std::runtime_error("a prompt gives no row of logits");
    same(got.data(), want.data(), want.size(), "a prompt");
    same(placed.model->step(61), whole.step(61), want.size(), "a token");
    if (routed < 2 || !card->fewer || card->steps.size() != routed) throw std::runtime_error(std::to_string(card->steps.size()) + " of " + std::to_string(routed) + " routed layers ran over slots for some of their experts");
    for (const auto& [layer, rows] : card->steps)
        if (layer.first != card->steps.begin()->first.first) throw std::runtime_error("layers of equal experts have not one pool of slots");
}

// A tensor group of two cards with slots for three of the fixture's eight experts a layer, by a named size, or for all eight, by default, gives the bits of the group whose cards hold every expert.
// Each member's slots hold its part of the up and the down matrix, and its routed sum joins in the latent behind the part's rows.
void slotted_group(const char* path, backend::Dtype dtype, bool named) {
    constexpr size_t W = 2;
    gguf::GGUFModel m = gguf::read_gguf(path);
    gguf::map_payload(m);
    const infer::ModelWeights weights = infer::gguf_weights(m);
    size_t experts = 0, routed = 0;
    for (const auto& t : weights.tensors) {
        if (t.name.find("_exps") != std::string::npos) experts += t.bytes;
        routed += t.name.find("ffn_down_exps") != std::string::npos;
    }
    infer::ModelOptions options;
    options.dtype = dtype;
    using Cards = std::vector<std::shared_ptr<SteppedCache>>;
    const auto load = [&](Cards& cards, bool slots) {
        infer::PlacementRequest request;
        std::vector<backend::BackendPtr> devices;
        for (size_t d = 0; d < W; ++d) {
            cards.push_back(std::make_shared<SteppedCache>());
            cards.back()->room = size_t(1) << 28;
            devices.push_back(cards.back());
            request.names.push_back("card" + std::to_string(d));
        }
        request.width = W;
        request.ubatch = 16;
        request.dtype = dtype;
        if (slots) request.cpu_moe = -1;
        if (slots && named) request.expert_cache = experts / 8 * 3;
        infer::PlacedModel placed = infer::place_model(weights, devices, request, options);
        if (slots) placed.model->fill_homes(placed.model->home_stacks());
        return placed;
    };
    Cards all, some;
    infer::PlacedModel whole = load(all, false), placed = load(some, true);
    std::vector<uint32_t> prompt;
    for (int i = 0; i < 40; ++i) prompt.push_back(uint32_t((i * 37 + 11) % 200 + 40));
    const std::string how = std::string("a group of two with ") + (named ? "three of eight experts a layer in slots" : "its experts in slots by default") + " at " + backend::dtype_name(dtype);
    const auto same = [&](const float* a, const float* b, size_t n, const char* what) {
        if (std::memcmp(a, b, n * sizeof(float))) throw std::runtime_error(how + " gives " + what + " other logits than with every expert on its cards");
    };
    const std::vector<float> want = whole.model->prefill(prompt), got = placed.model->prefill(prompt);
    if (want.empty() || want.size() != got.size()) throw std::runtime_error(how + ": a prompt gives no row of logits");
    same(got.data(), want.data(), want.size(), "a prompt");
    for (const uint32_t id : {61u, 93u, 120u}) same(placed.model->step(id), whole.model->step(id), want.size(), "a token");
    // By default these cards have room for a slot for every expert, and a layer whole in slots runs as a layer of its device, so the plan's line is the witness there.
    if (!named && placed.plan.find("expert homes: " + std::to_string(8 * routed) + " experts of " + std::to_string(routed) + " of those layers in device slots") == std::string::npos)
        throw std::runtime_error(how + ": the plan does not hold all eight experts of " + std::to_string(routed) + " layers in slots: " + placed.plan);
    for (const auto& card : some)
        if (routed < 2 || card->fewer != named || card->steps.size() != (named ? routed : 0)) throw std::runtime_error(how + ": " + std::to_string(card->steps.size()) + " of " + std::to_string(routed) + " routed layers ran over slots on a member");
}

int main(int argc, char** argv) {
    if (argc > 1) {
        try {
            product_groups::check_sent(argv[1]);
            kept_inside(argv[1]);
            for (const backend::Dtype dtype : {backend::Dtype::f32, backend::Dtype::f16}) {
                slotted(argv[1], dtype);
                for (const bool named : {true, false}) slotted_group(argv[1], dtype, named);
            }
        } catch (const std::exception& e) {
            std::cerr << "FAIL: " << e.what() << "\n";
            return 1;
        }
        std::cout << "arch-nemochonk: states kept inside a pass give the bits of passes ended at them, and experts in slots those of the CPU\n";
        return 0;
    }
    reads_fixtures();
    every_key_required();
    held_values();
    try {
        plans_fixtures();
        plans_drafter();
        plan_refusals();
        plans_images();
        gguf::GGUFModel m = file(fixture_keys(false));
        m.kv.push_back({"general.architecture", text("nemochonk")});
        require(std::string(infer::architecture_of(m).name) == "nemochonk", "the registry names nemochonk");
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    if (failures) {
        std::cerr << failures << " failures\n";
        return 1;
    }
    std::cout << "arch-nemochonk: the nano and flash fixtures' keys read, every key required, the assumed values refused, both planned with their steps, drafters, image rows and refusals  [ok]\n";
    return 0;
}
