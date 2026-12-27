#pragma once
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/backend.hpp"
#include "format/gguf.hpp"
#include "model/arch/blocks.hpp"
#include "model/arch/dflash.hpp"
#include "model/arch/hf_config.hpp"
#include "model/arch/metadata.hpp"
#include "model/architecture.hpp"
#include "model/rope.hpp"

// The two mixers Qwen 3.5 and Qwen4 both have, gated full attention and linear attention: their metadata keys, tensors, tensor-group split and Hugging Face names (docs/src/model-arch-qwen_mixers.md).
// Each module keeps its own role ids, layer kinds, saved slots and graph, and hands its ids in.

namespace infer::qwen_mixers {

// The mixers' part of a module's Config.
struct Config {
    int n_embd = 0;
    int n_head = 0, n_head_kv = 0, head_dim = 0;
    int rope_dim = 0;             // the leading dims of each head that rotate
    int context_length = 0;
    float rope_theta = 10000.0f, rms_eps = 1e-6f;
    rope::Policy rope_policy;     // the rope the model runs (model/rope.hpp), from the file and the command line
    int k_heads = 0, v_heads = 0, k_dim = 0, v_dim = 0;   // the linear attention's heads and widths
    // A DFlash sidecar joined to the file (model/arch/dflash.hpp), which drafts in place of an MTP block, and its rope over its whole head, YaRN where --yarn asks it of the target.
    std::optional<dflash::Config> dflash;
    rope::Policy draft_rope;
};

// The heads, the rotary keys and the linear attention's widths under `p`; the caller reads n_embd and the rope sections.
inline void read_config(const gguf::GGUFModel& m, const std::string& p, Config& c) {
    using metadata::integer;
    using metadata::real;
    c.n_head = integer(m, p + "attention.head_count");
    c.n_head_kv = integer(m, p + "attention.head_count_kv", c.n_head);
    c.head_dim = integer(m, p + "attention.key_length");
    if (integer(m, p + "attention.value_length", c.head_dim) != c.head_dim)
        throw std::runtime_error("inference: value width must equal key width");
    c.rope_dim = integer(m, p + "rope.dimension_count", c.head_dim);
    c.context_length = integer(m, p + "context_length");
    c.rope_theta = float(real(m, p + "rope.freq_base", c.rope_theta));
    c.rms_eps = float(real(m, p + "attention.layer_norm_rms_epsilon", c.rms_eps));

    if (integer(m, p + "ssm.conv_kernel") != int(backend::kConvTaps))
        throw std::runtime_error("inference: unsupported metadata " + p + "ssm.conv_kernel");
    c.k_dim = integer(m, p + "ssm.state_size");
    c.k_heads = integer(m, p + "ssm.group_count");
    c.v_heads = integer(m, p + "ssm.time_step_rank");
    const int inner = integer(m, p + "ssm.inner_size");
    if (inner % c.v_heads) throw std::runtime_error("inference: " + p + "ssm.inner_size is not a whole number of V heads");
    c.v_dim = inner / c.v_heads;
}

// The drafter's configuration and both ropes of a checked configuration; true when YaRN from the command line set its own context, which the caller holds to the same limits.
inline bool resolve_rope(const gguf::GGUFModel& m, const std::string& p, rope::Base base, const rope::Request& request, Config& c) {
    if (m.find(p + "dflash.block_count")) c.dflash = dflash::read_config(m, p);
    c.rope_policy = rope::resolve(m, p, {base, c.rope_theta, size_t(c.rope_dim), size_t(c.context_length)}, request);
    if (c.dflash) c.draft_rope = dflash::resolve_rope(m, p, *c.dflash, c.rope_policy, size_t(c.context_length), request);
    if (c.rope_policy.context == size_t(c.context_length)) return false;
    c.context_length = int(c.rope_policy.context);
    return true;
}

// The caller's role ids of a full-attention layer's mixer, and of a linear-attention layer's.
struct FullIds {
    uint16_t q, k, v, q_norm, k_norm, output;
};
struct LinearIds {
    uint16_t qkv, gate, alpha, beta, conv, a, dt, norm, out;
};

// A full-attention layer's mixer under `pre`, run with `part`: its KV cache, roles and ops; attn_q holds each head's q and gate side by side.
inline void full_roles(const Config& c, LayerPlan& layer, const std::string& pre, Part part, const FullIds& id) {
    const uint64_t E = uint64_t(c.n_embd), D = uint64_t(c.head_dim), Q = uint64_t(c.n_head) * D, KV = uint64_t(c.n_head_kv) * D;
    layer.cache = Cache::kv;
    layer.roles.insert(layer.roles.end(), {{id.q, part, RoleKind::matrix, pre + "attn_q.weight", "", E, 2 * Q},
                                           {id.k, part, RoleKind::matrix, pre + "attn_k.weight", "", E, KV},
                                           {id.v, part, RoleKind::matrix, pre + "attn_v.weight", "", E, KV},
                                           {id.q_norm, part, RoleKind::norm, pre + "attn_q_norm.weight", "", D},
                                           {id.k_norm, part, RoleKind::norm, pre + "attn_k_norm.weight", "", D},
                                           {id.output, part, RoleKind::matrix, pre + "attn_output.weight", "", Q, E}});
    layer.ops.push_back({part, backend::Op::norm_rope_partial});
    layer.ops.push_back({part, backend::Op::sigmoid_mul});
    // A tensor group splits it by heads, a q head with its gate, each member's q heads reading its KV heads.
    const ShardSection heads{uint64_t(c.n_head), 2 * D, 1, "heads"}, kv_heads{uint64_t(c.n_head_kv), D, 1, "KV heads", true};
    blocks::shard(layer.roles, id.q, Axis::rows, {heads});
    blocks::shard(layer.roles, id.k, Axis::rows, {kv_heads});
    blocks::shard(layer.roles, id.v, Axis::rows, {kv_heads});
    blocks::shard(layer.roles, id.output, Axis::columns, {{uint64_t(c.n_head), D, 1, "heads"}});
}

// The channels of a linear-attention layer's conv: every K head's q and k and every V head's v.
inline uint64_t conv_channels(const Config& c) {
    return 2 * uint64_t(c.k_heads) * uint64_t(c.k_dim) + uint64_t(c.v_heads) * uint64_t(c.v_dim);
}

// The pairs of the linear-attention layer under `pre` that a file may hold as one tensor (blocks::merged_runs).
inline std::vector<blocks::MergedPair> merged_pairs(const std::string& pre, const LinearIds& id) {
    return {{id.qkv, id.gate, pre + "attn_qkv_gate.weight"}, {id.beta, id.alpha, pre + "ssm_beta_alpha.weight"}};
}

// A linear-attention layer's mixer under `pre`: its recurrent state, roles, ops and split; the caller names the arena slots a retract's rerun reads.
inline void linear_roles(const Config& c, LayerPlan& layer, const std::string& pre, const LinearIds& id) {
    const uint64_t E = uint64_t(c.n_embd), Hv = uint64_t(c.v_heads), V = Hv * uint64_t(c.v_dim), C = conv_channels(c);
    layer.cache = Cache::state;
    layer.roles.insert(layer.roles.end(), {{id.qkv, Part::mixer, RoleKind::matrix, pre + "attn_qkv.weight", "", E, C},
                                           {id.gate, Part::mixer, RoleKind::matrix, pre + "attn_gate.weight", "", E, V},
                                           {id.alpha, Part::mixer, RoleKind::matrix, pre + "ssm_alpha.weight", "", E, Hv},
                                           {id.beta, Part::mixer, RoleKind::matrix, pre + "ssm_beta.weight", "", E, Hv},
                                           {id.conv, Part::mixer, RoleKind::table, pre + "ssm_conv1d.weight", "", backend::kConvTaps, C},
                                           {id.a, Part::mixer, RoleKind::norm, pre + "ssm_a", "", Hv},
                                           {id.dt, Part::mixer, RoleKind::norm, pre + "ssm_dt.bias", "", Hv},
                                           {id.norm, Part::mixer, RoleKind::norm, pre + "ssm_norm.weight", "", uint64_t(c.v_dim)},
                                           {id.out, Part::mixer, RoleKind::matrix, pre + "ssm_out.weight", "", V, E}});
    for (backend::Op op : {backend::Op::causal_conv_silu, backend::Op::gated_delta_rule, backend::Op::gated_rms_norm})
        layer.ops.push_back({Part::mixer, op});
    layer.recur_phases = 2;
    // A tensor group splits it by K heads: each member takes its K heads' q and k rows and the V heads that read them (V head j reads K head j mod Hk).
    // attn_qkv's sections and the conv's channels follow, as do z, alpha, beta, the decay, the time step and ssm_out's columns by V head.
    const uint64_t Hk = uint64_t(c.k_heads), tiles = Hv / Hk;
    const ShardSection k{Hk, uint64_t(c.k_dim), 1, "K heads"}, v{Hk, uint64_t(c.v_dim), tiles, "V heads of each tile"}, one{Hk, 1, tiles, "V heads of each tile"};
    blocks::shard(layer.roles, id.qkv, Axis::rows, {k, k, v});
    blocks::shard(layer.roles, id.conv, Axis::rows, {k, k, v});
    blocks::shard(layer.roles, id.gate, Axis::rows, {v});
    blocks::shard(layer.roles, id.alpha, Axis::rows, {one});
    blocks::shard(layer.roles, id.beta, Axis::rows, {one});
    blocks::shard(layer.roles, id.a, Axis::columns, {one});
    blocks::shard(layer.roles, id.dt, Axis::columns, {one});
    blocks::shard(layer.roles, id.out, Axis::columns, {v});
}

// A full-attention layer's tensors under an HF layer, and a linear-attention layer's, whose V heads the file keeps in another order (hf::VHeads).
inline std::vector<hf::Name> hf_full_names() {
    return {{"self_attn.q_proj.weight", "attn_q.weight"},
            {"self_attn.k_proj.weight", "attn_k.weight"},
            {"self_attn.v_proj.weight", "attn_v.weight"},
            {"self_attn.o_proj.weight", "attn_output.weight"},
            {"self_attn.q_norm.weight", "attn_q_norm.weight", hf::plus_one},
            {"self_attn.k_norm.weight", "attn_k_norm.weight", hf::plus_one}};
}
inline std::vector<hf::Name> hf_linear_names() {
    using hf::VHeads;
    return {{"linear_attn.in_proj_qkv.weight", "attn_qkv.weight", hf::none, VHeads::rows_after_qk},
            {"linear_attn.in_proj_z.weight", "attn_gate.weight", hf::none, VHeads::rows},
            {"linear_attn.in_proj_b.weight", "ssm_beta.weight", hf::none, VHeads::rows},
            {"linear_attn.in_proj_a.weight", "ssm_alpha.weight", hf::none, VHeads::rows},
            {"linear_attn.conv1d.weight", "ssm_conv1d.weight", hf::widen, VHeads::rows_after_qk},
            {"linear_attn.dt_bias", "ssm_dt.bias", hf::none, VHeads::rows},
            {"linear_attn.A_log", "ssm_a", hf::neg_exp, VHeads::rows},
            {"linear_attn.norm.weight", "ssm_norm.weight"},
            {"linear_attn.out_proj.weight", "ssm_out.weight", hf::none, VHeads::columns}};
}

// A directory whose text model's keys sit in text_config: the keys beside it and the linear attention's heads, which the V head order follows.
inline void hf_text_config(hf::Table& t) {
    using hf::Rule;
    t.config = "text_config";
    t.outer = {{"tie_word_embeddings", nullptr, Rule::check, "true|false"},
               {"transformers_version", nullptr, Rule::check, nullptr},
               {"vision_config", nullptr, Rule::check, nullptr},
               {"image_token_id", nullptr, Rule::check, nullptr},
               {"video_token_id", nullptr, Rule::check, nullptr},
               {"vision_start_token_id", nullptr, Rule::check, nullptr},
               {"vision_end_token_id", nullptr, Rule::check, nullptr},
               {"language_model_only", nullptr, Rule::check, "false"}};
    t.k_heads = "ssm.group_count";
    t.v_heads = "ssm.time_step_rank";
    t.k_width = "ssm.state_size";
}

} // namespace infer::qwen_mixers
