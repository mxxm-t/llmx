#pragma once
#include <cmath>
#include <cstddef>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "format/gguf.hpp"
#include "model/arch/metadata.hpp"

// Mistral 5's configuration (`nemochonk`): its keys read from a file and the rules they are held to (docs/NEMOCHONK.md, section 5).
namespace infer::nemochonk {

// A layer's mixer, gated DeltaProduct or sparse MQA, and its feed-forward part.
enum class Mixer : uint8_t { gdp, mqa };
enum class Ffn : uint8_t { none, dense, moe };

struct Layer {
    Mixer mixer = Mixer::gdp;
    Ffn ffn = Ffn::none;
};

// Where the router's selection bias is added: to the sigmoid scores (Nano) or to the logits before them (Flash).
enum class BiasSpace : uint8_t { score, logit };

struct Config {
    int context_length = 0, n_embd = 0, vocab = 0, streams = 0;
    std::vector<Layer> layers;  // the trunk's layers, without the MTP block
    int n_mtp = 0;              // MTP blocks after the trunk, each a sparse MQA with a latent MoE
    int dense_ff = 0;
    // Sparse MQA: query heads over one K and V head of `head_dim`, and the indexer that picks `top_k` keys.
    int heads = 0, head_dim = 0, indexer_heads = 0, indexer_dim = 0, top_k = 0;
    // GDP: heads of q and k width `gdp_qk_dim` and v width `gdp_v_dim`, and the causal convolution's taps.
    int gdp_heads = 0, gdp_qk_dim = 0, gdp_v_dim = 0, conv_kernel = 0;
    // Latent MoE: experts and those a token takes, each `expert_ff` wide in a latent of `latent`, beside one shared expert.
    int n_expert = 0, n_expert_used = 0, expert_ff = 0, latent = 0;
    float rms_eps = 0, indexer_eps = 0, routed_scale = 0;
    BiasSpace bias_space = BiasSpace::score;
    // The lower bound of a GDP head's log decay (Flash); none leaves it unbounded (Nano).
    std::optional<float> decay_min;
    // The id every row of an image holds, its break and end rows too, where the vocabulary has it (docs/VISION.md, section 14).
    std::optional<uint32_t> image_id;
};

// The keys under `nemochonk.`, every one the model reads required; values the model assumes are refused when they differ.
inline Config read_config(const gguf::GGUFModel& m) {
    const std::string p = "nemochonk.";
    using metadata::integer;
    const auto real = [&](const char* k) {
        if (!m.find(p + k)) throw std::runtime_error("inference: missing metadata " + p + k);
        return float(metadata::real(m, p + k, 1));
    };
    const auto supported = [&](bool ok, const char* k) {
        if (!ok) throw std::runtime_error("inference: unsupported metadata " + p + k);
    };
    const auto array = [&](const char* k) {
        if (!m.find(p + k)) throw std::runtime_error("inference: missing metadata " + p + k);
        return metadata::counts(m, p + k);
    };
    Config c;
    const int blocks = integer(m, p + "block_count");
    c.n_mtp = metadata::count(m, p + "nextn_predict_layers", 0);
    supported(c.n_mtp < blocks, "nextn_predict_layers");
    c.context_length = integer(m, p + "context_length");
    c.n_embd = integer(m, p + "embedding_length");
    c.vocab = integer(m, p + "vocab_size");
    c.streams = integer(m, p + "hyper_connection.count");
    const std::vector<int> ff = array("feed_forward_length"), kv = array("attention.head_count_kv"), eff = array("expert_feed_forward_length");
    for (const auto* v : {&ff, &kv, &eff})
        if (v->size() != size_t(blocks)) throw std::runtime_error("inference: the nemochonk per-layer arrays do not cover its " + std::to_string(blocks) + " blocks");
    // A layer's arrays name its kind: one KV head for sparse MQA and none for GDP, a dense width or an expert width or neither.
    for (int l = 0; l < blocks; ++l) {
        const size_t i = size_t(l);
        if (kv[i] > 1 || (ff[i] && eff[i])) throw std::runtime_error("inference: unsupported nemochonk layer " + std::to_string(l));
        Layer layer{kv[i] ? Mixer::mqa : Mixer::gdp, ff[i] ? Ffn::dense : eff[i] ? Ffn::moe : Ffn::none};
        if (ff[i]) {
            if (c.dense_ff && ff[i] != c.dense_ff) supported(false, "feed_forward_length");
            c.dense_ff = ff[i];
        }
        if (eff[i]) {
            if (c.expert_ff && eff[i] != c.expert_ff) supported(false, "expert_feed_forward_length");
            c.expert_ff = eff[i];
        }
        if (l < blocks - c.n_mtp) c.layers.push_back(layer);
        else if (layer.mixer != Mixer::mqa || layer.ffn != Ffn::moe) throw std::runtime_error("inference: the nemochonk MTP block " + std::to_string(l) + " is not sparse attention with a latent MoE");
    }
    c.heads = integer(m, p + "attention.head_count");
    c.head_dim = integer(m, p + "attention.key_length");
    supported(integer(m, p + "attention.value_length") == c.head_dim, "attention.value_length");
    c.indexer_heads = integer(m, p + "attention.indexer.head_count");
    c.indexer_dim = integer(m, p + "attention.indexer.key_length");
    c.top_k = integer(m, p + "attention.indexer.top_k");
    c.gdp_heads = integer(m, p + "ssm.group_count");
    supported(integer(m, p + "ssm.time_step_rank") == c.gdp_heads, "ssm.time_step_rank");
    c.gdp_qk_dim = integer(m, p + "ssm.state_size");
    const int inner = integer(m, p + "ssm.inner_size");
    supported(inner % c.gdp_heads == 0, "ssm.inner_size");
    c.gdp_v_dim = inner / c.gdp_heads;
    c.conv_kernel = integer(m, p + "ssm.conv_kernel");
    c.n_expert = integer(m, p + "expert_count");
    c.n_expert_used = integer(m, p + "expert_used_count");
    supported(c.n_expert_used <= c.n_expert, "expert_used_count");
    supported(integer(m, p + "expert_shared_count") == 1, "expert_shared_count");
    c.latent = integer(m, p + "moe_latent_size");
    // Sigmoid routing whose chosen weights are renormalized and then scaled.
    if (!m.find(p + "expert_gating_func")) throw std::runtime_error("inference: missing metadata " + p + "expert_gating_func");
    metadata::choice(m, p + "expert_gating_func", 2, "inference: unsupported metadata " + p + "expert_gating_func");
    if (!m.find(p + "expert_weights_norm")) throw std::runtime_error("inference: missing metadata " + p + "expert_weights_norm");
    supported(metadata::boolean(m, p + "expert_weights_norm", false), "expert_weights_norm");
    c.routed_scale = real("expert_weights_scale");
    c.rms_eps = real("attention.layer_norm_rms_epsilon");
    c.indexer_eps = real("attention.layer_norm_epsilon");
    const gguf::MetaValue* space = m.find(p + "router_bias_space");
    if (!space) throw std::runtime_error("inference: missing metadata " + p + "router_bias_space");
    supported(space->vtype == gguf::V_STRING && (space->s == "score" || space->s == "logit"), "router_bias_space");
    c.bias_space = space->s == "score" ? BiasSpace::score : BiasSpace::logit;
    if (const gguf::MetaValue* v = m.find(p + "ssm.decay_min")) {
        float d = 0;
        if (v->vtype == gguf::V_FLOAT32) std::memcpy(&d, &v->fb, sizeof d);
        supported(v->vtype == gguf::V_FLOAT32 && std::isfinite(d) && d < 0, "ssm.decay_min");
        c.decay_min = d;
    }
    c.image_id = metadata::token_id(m, "[IMG]");
    return c;
}

} // namespace infer::nemochonk
