#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <set>
#include <string>
#include <vector>

#include "core/notes.hpp"
#include "format/gguf.hpp"
#include "model/arch/metadata.hpp"
#include "model/rope.hpp"
#include "model/arch/blocks.hpp"
#include "model/arch/dflash.hpp"
#include "model/arch/hf_config.hpp"

// Qwen4Exp text configuration, integer n-gram selection and layer graph pieces.
namespace infer::qwen4exp {

enum LayerKind : uint8_t { linear_attention, qwen_sparse_attention };

struct Config {
    int n_layer = 0, n_nextn = 0, n_embd = 0;
    int n_expert = 0, n_expert_used = 0, n_ff_exp = 0, n_ff_shexp = 0;
    int n_ff = 0;  // the dense SwiGLU width, 0 on a routed model
    bool expert_norm = true;
    backend::NormGate gate = backend::NormGate::sigmoid;  // the GDN output norm's gate (ssm.output_gate_activation)
    const char* gate_default = nullptr;  // the default gate of a Qwen4 file naming none and why, which the load says on stderr; Qwen3.8-Flash-Next files take the sigmoid silently
    int n_head = 0, n_head_kv = 0, head_dim = 0, rope_dim = 0, context_length = 0;
    float rope_theta = 10000000.0f, rms_eps = 1e-6f;
    rope::Policy rope_policy;  // the rope the model runs (model/rope.hpp), from the file and the command line
    int k_heads = 0, v_heads = 0, k_dim = 0, v_dim = 0;
    std::vector<int> rope_sections;
    std::vector<LayerKind> layers;
    std::vector<int> compress_ratios;
    int indexer_n_heads = 0, indexer_kv_heads = 1, indexer_head_dim = 0;
    int indexer_budget = 0, indexer_compress_ratio = 0;
    int nextn_compress_ratio = 0;
    int hc_count = 0, hc_low_rank = 0;
    bool has_ple = false;
    int ple_layer = -1;
    int ple_conv_kernel = 0, ple_embedding_length = 0, ple_embedding_dim = 0;
    blocks::NgramHash ple_hash;
    // A DFlash sidecar joined to the file (model/arch/dflash.hpp), which drafts in place of an MTP block, and its rope over its whole head.
    std::optional<dflash::Config> dflash;
    rope::Policy draft_rope;
    // A DFly2 sidecar joined as nextn stages (normalize_dfly2): the target layer each stage reads its picked K/V from, the block, the stages' SwiGLU width and the mask token.
    struct Dfly2 {
        std::vector<int> layers;
        int block = 0, ff = 0;
        uint32_t mask = 0;
    };
    std::optional<Dfly2> dfly2;
};

struct PleWeights {
    const Weight &key, &value, &norm_key, &norm_query, &norm_conv, &conv;
};

// Separate arena rows retained until the layer's state inputs have been saved for a marked pass.
struct PleScratch {
    backend::Slice key, value, query, gated, normed;
};

// Replay just the PLE state update from its saved normalized and gated values.
inline void ple_recur(const Config& c, const Step& s, const Weight& conv, backend::Slice out, const PleScratch& tmp) {
    backend::DepthwiseConv d;
    d.w = conv.slice();
    d.channels = size_t(c.hc_count) * size_t(c.n_embd);
    d.taps = size_t(c.ple_conv_kernel);
    d.dilation = size_t(c.ple_hash.ngram_size);
    d.act = backend::ConvAct::silu;
    d.residual_from = backend::ConvResidual::given;
    d.residual = tmp.gated;
    s.b.depthwise_conv(out, tmp.normed, d, s.state_layer, s.states, s.n_views);
}

// The PLE contribution before its caller adds it to the stream residual; embeddings are the ordered, concatenated n-gram rows.
inline void ple(const Config& c, const Step& s, const PleWeights& w, backend::CSlice embeddings,
                backend::Slice out, const PleScratch& tmp) {
    const size_t E = size_t(c.n_embd), H = size_t(c.hc_count);
    blocks::ngram_gate(s, {w.key, w.value, w.norm_key, w.norm_query}, embeddings, size_t(c.ple_embedding_dim), E, H, c.rms_eps,
                       tmp.gated, {tmp.key, tmp.value, tmp.query});
    s.b.group_rms_norm(tmp.normed, tmp.gated, w.norm_conv.slice(), s.rows, H, E, c.rms_eps, s.runs);
    ple_recur(c, s, w.conv, out, tmp);
}

struct MixWeights {
    const Weight &norm, &down, &up;
};

struct MixScratch {
    backend::Slice normed, low, gates;
};

// Learned mixing of the normalized streams, shared by the attention, expert and final-head inputs.
// A part's inject gates, read from the same normed streams, are made beside the down product into their own slot (inject).
inline void mix(const Config& c, const Step& s, const MixWeights& w, backend::Slice out, const MixScratch& tmp,
                const Weight* inject = nullptr, backend::Slice inject_gates = {}) {
    const backend::Backend::HyperMix m{w.norm.slice(), w.down.operand(), w.up.operand(), inject ? inject->operand() : backend::WeightView{}, tmp.normed, tmp.low, tmp.gates, inject_gates};
    s.b.hyper_mix(out, s.x, m, s.rows, size_t(c.hc_count), size_t(c.n_embd), size_t(c.hc_low_rank), c.rms_eps, s.runs, s.dtype);
}

// A part's block added into the residual streams, weighted by the gates its mix made from the normed streams.
// On a group the block is the member's partial rows, and the inject waits for the group's sum (Qwen4Exp::join).
inline void inject(const Config& c, const Step& s, backend::CSlice block, backend::CSlice gates) {
    if (s.width == 1) s.b.inject_streams(s.x, block, gates, s.rows, size_t(c.hc_count), size_t(c.n_embd));
}

inline void check_config(const Config& c) {
    if (c.n_layer <= 0) throw std::runtime_error("inference: a model without decoder layers");
    if (c.n_nextn < 0 || (c.n_nextn > 1 && !c.dfly2))
        throw std::runtime_error("inference: unsupported number of Qwen4Exp MTP blocks");
    if (c.nextn_compress_ratio < 0 || c.nextn_compress_ratio == 1)
        throw std::runtime_error("inference: MTP compression ratio must be zero or greater than one");
    const bool routed = c.n_expert > 0 || c.n_expert_used > 0 || c.n_ff_exp > 0 || c.n_ff_shexp > 0;
    if (routed == (c.n_ff > 0)) throw std::runtime_error("inference: a Qwen4 model needs exactly one of a dense or a routed feed-forward block");
    if (c.n_ff > 0 && c.has_ple) throw std::runtime_error("inference: PLE is supported on routed Qwen4 models only");
    if (c.n_embd <= 0 || c.n_ff < 0 || (routed && (c.n_expert <= 0 || c.n_expert_used <= 0 || c.n_ff_exp <= 0 || c.n_ff_shexp <= 0)) ||
        c.n_head <= 0 || c.n_head_kv <= 0 || c.head_dim <= 0 || c.context_length <= 0 ||
        c.k_heads <= 0 || c.v_heads <= 0 || c.k_dim <= 0 || c.v_dim <= 0)
        throw std::runtime_error("inference: invalid Qwen4Exp dimensions");
    if (!std::isfinite(c.rope_theta) || c.rope_theta <= 0 || !std::isfinite(c.rms_eps) || c.rms_eps <= 0)
        throw std::runtime_error("inference: invalid Qwen4Exp floating-point configuration");
    if (c.n_expert_used > c.n_expert || c.n_expert_used > 256)
        throw std::runtime_error("inference: more experts per token than the layer has, or above 256");
    if (c.layers.size() != size_t(c.n_layer) || c.compress_ratios.size() != size_t(c.n_layer))
        throw std::runtime_error("inference: invalid Qwen4Exp layer metadata length");
    if (c.n_head % c.n_head_kv)
        throw std::runtime_error("inference: head count must be divisible by KV head count");
    if (c.v_heads % c.k_heads)
        throw std::runtime_error("inference: linear-attention V heads must be a multiple of its K heads");
    if (c.rope_dim <= 0 || c.rope_dim % 2 || c.rope_dim > c.head_dim)
        throw std::runtime_error("inference: invalid rotary width, which must be even and at most the head width");
    // As in HF, only the row and column sections place pairs and the start takes every other pair, so the sections need not sum to the width.
    if (c.rope_sections.size() != 4)
        throw std::runtime_error("inference: qwen4exp.rope.dimension_sections must have four entries");
    if (c.hc_count <= 1) throw std::runtime_error("inference: qwen4exp.hyper_connection.count must be greater than one");
    if (c.hc_low_rank <= 0) throw std::runtime_error("inference: invalid hyper-connection low rank");
    if (uint64_t(c.hc_count) * uint64_t(c.n_embd) > uint64_t(std::numeric_limits<int>::max()) ||
        uint64_t(c.hc_count) * uint64_t(c.hc_low_rank) > uint64_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("inference: invalid hyper-connection dimensions");

    bool has_qsa = false;
    uint64_t qsa_ratio = 0;
    for (size_t layer = 0; layer < c.layers.size(); ++layer) {
        const int ratio = c.compress_ratios[layer];
        if (c.layers[layer] != linear_attention && c.layers[layer] != qwen_sparse_attention)
            throw std::runtime_error("inference: invalid Qwen4Exp layer kind");
        if (c.layers[layer] == linear_attention) {
            if (ratio != 0) throw std::runtime_error("inference: compression ratio on a linear-attention layer");
        } else {
            has_qsa = true;
            if (ratio <= 1) throw std::runtime_error("inference: QSA compression ratio must be greater than one");
            if (qsa_ratio && qsa_ratio != uint64_t(ratio))
                throw std::runtime_error("inference: QSA layers must share one compression ratio");
            qsa_ratio = uint64_t(ratio);
        }
    }
    if (has_qsa) {
        if (c.indexer_n_heads <= 0 || c.indexer_kv_heads != 1 || c.indexer_head_dim <= 0 || c.indexer_budget <= 0)
            throw std::runtime_error("inference: invalid QSA indexer dimensions");
        if (c.indexer_head_dim < c.rope_dim)
            throw std::runtime_error("inference: indexer head width is smaller than the rotary width");
        if (uint64_t(c.indexer_n_heads) * uint64_t(c.indexer_head_dim) > uint64_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("inference: QSA indexer projection dimensions exceed the supported range");
        if (c.indexer_budget % int(qsa_ratio))
            throw std::runtime_error("inference: QSA compression ratio must divide the indexer budget");
        if (c.indexer_compress_ratio != int(qsa_ratio))
            throw std::runtime_error("inference: QSA compression ratio disagrees with the layer metadata");
    }
    if (c.nextn_compress_ratio) {
        if (!c.n_nextn) throw std::runtime_error("inference: MTP compression metadata without an MTP block");
        if (c.indexer_n_heads <= 0 || c.indexer_kv_heads != 1 || c.indexer_head_dim < c.rope_dim || c.indexer_budget <= 0)
            throw std::runtime_error("inference: invalid MTP QSA indexer dimensions");
        if (uint64_t(c.indexer_n_heads) * uint64_t(c.indexer_head_dim) > uint64_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("inference: MTP QSA indexer projection dimensions exceed the supported range");
        if (c.indexer_budget % c.nextn_compress_ratio)
            throw std::runtime_error("inference: MTP compression ratio must divide the indexer budget");
    }

    if (c.has_ple) {
        if (c.ple_layer < 0 || c.ple_layer >= c.n_layer || c.layers[size_t(c.ple_layer)] != linear_attention)
            throw std::runtime_error("inference: PLE layer must be an in-range linear-attention layer");
        if (c.ple_hash.ngram_size < 2 || c.ple_hash.heads_per_ngram <= 0)
            throw std::runtime_error("inference: PLE n-gram size is out of range");
        const uint64_t heads = uint64_t(c.ple_hash.ngram_size - 1) * uint64_t(c.ple_hash.heads_per_ngram);
        if (!heads || heads > uint64_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("inference: PLE head count is out of range");
        if (c.ple_conv_kernel != 4 || c.ple_embedding_length <= 0)
            throw std::runtime_error("inference: unsupported PLE convolution or embedding width");
        if (c.ple_hash.fill_id < 0)
            throw std::runtime_error("inference: invalid PLE EOS token id");
        if (heads * uint64_t(c.ple_embedding_length) > uint64_t(std::numeric_limits<int>::max()) ||
            c.ple_embedding_dim != int(heads * uint64_t(c.ple_embedding_length)))
            throw std::runtime_error("inference: PLE embedding dimensions exceed the supported range");
        if (c.ple_hash.multipliers.size() != size_t(c.ple_hash.ngram_size) ||
            c.ple_hash.head_offsets.size() != size_t(heads) || c.ple_hash.head_vocab_sizes.size() != size_t(heads))
            throw std::runtime_error("inference: PLE integer array length mismatch");
        for (uint64_t multiplier : c.ple_hash.multipliers)
            if (!multiplier || !(multiplier & 1) || multiplier > uint64_t(std::numeric_limits<int64_t>::max()))
                throw std::runtime_error("inference: invalid PLE layer multiplier");
        for (size_t head = 0; head < size_t(heads); ++head) {
            const uint64_t offset = c.ple_hash.head_offsets[head], size = c.ple_hash.head_vocab_sizes[head];
            if (!size || offset > uint64_t(std::numeric_limits<int32_t>::max()) ||
                size > uint64_t(std::numeric_limits<int32_t>::max()) ||
                size - 1 > uint64_t(std::numeric_limits<int32_t>::max()) - offset)
                throw std::runtime_error("inference: PLE head range does not fit the int32 row index");
        }
    } else if (c.ple_layer != -1 || c.ple_hash.ngram_size || c.ple_hash.heads_per_ngram || c.ple_conv_kernel ||
               c.ple_embedding_length || c.ple_hash.fill_id || !c.ple_hash.multipliers.empty() ||
               !c.ple_hash.head_offsets.empty() || !c.ple_hash.head_vocab_sizes.empty()) {
        throw std::runtime_error("inference: PLE metadata without qwen4exp.ple.layers");
    }

    const uint64_t q = uint64_t(c.n_head) * 2 * uint64_t(c.head_dim);
    const uint64_t channels = 2 * uint64_t(c.k_heads) * uint64_t(c.k_dim) + uint64_t(c.v_heads) * uint64_t(c.v_dim);
    const uint64_t kv_width = uint64_t(c.n_head_kv) * uint64_t(c.head_dim);
    const uint64_t max_floats = std::vector<float>().max_size();
    if (q > uint64_t(std::numeric_limits<int>::max()) || channels > uint64_t(std::numeric_limits<int>::max()) ||
        uint64_t(c.k_dim) * uint64_t(c.v_dim) > uint64_t(std::numeric_limits<int>::max()) ||
        uint64_t(c.context_length) > max_floats / kv_width ||
        uint64_t(c.context_length) > max_floats / uint64_t(c.rope_dim))
        throw std::runtime_error("inference: Qwen4Exp dimensions or context exceed allocation limit");
    if (has_qsa && uint64_t(c.context_length) > max_floats / uint64_t(c.indexer_head_dim))
        throw std::runtime_error("inference: QSA indexer cache exceeds allocation limit");
}

// Without ssm.output_gate_activation a dense file gates with silu (HF's default) and a routed one with sigmoid, as the released Qwen4-35B-A3B names it; expert_weights_norm defaults to true.
// The dense default is provisional until a dense Qwen4 config is released (docs/QWEN38-FLASH.md, 1.4 Qwen4 files).
inline void read_gate_and_norm(const gguf::GGUFModel& m, const std::string& p, Config& c) {
    if (c.n_ff == 0) c.expert_norm = metadata::boolean(m, p + "expert_weights_norm", true);
    const gguf::MetaValue* pre = m.find("tokenizer.ggml.pre");
    const bool qwen4_tokenizer = pre && pre->vtype == gguf::V_STRING && pre->s == "qwen4";
    const gguf::MetaValue* act = m.find(p + "ssm.output_gate_activation");
    if (!act) {
        c.gate = c.n_ff > 0 ? backend::NormGate::silu : backend::NormGate::sigmoid;
        if (c.n_ff > 0)
            c.gate_default = "silu, as for a dense model";
        else if (qwen4_tokenizer)
            c.gate_default = "sigmoid, as the released Qwen4-MoE config names it for a routed model with the qwen4 tokenizer";
    } else if (act->vtype == gguf::V_STRING && act->s == "silu") {
        c.gate = backend::NormGate::silu;
    } else if (act->vtype == gguf::V_STRING && act->s == "sigmoid") {
        c.gate = backend::NormGate::sigmoid;
    } else {
        throw std::runtime_error("inference: unsupported metadata " + p + "ssm.output_gate_activation");
    }
}

inline Config read_config(const gguf::GGUFModel& m, const std::string& p, const rope::Request& request = {}) {
    using metadata::integer;
    using metadata::real;
    Config c;
    metadata::option(m, p + "tensor_data_layout", "reference");

    const int blocks = integer(m, p + "block_count");
    c.n_nextn = metadata::count(m, p + "nextn_predict_layers", 0);
    const gguf::MetaValue* kind = m.find(p + "nextn.kind");
    if (kind && (kind->vtype != gguf::V_STRING || kind->s != "dfly2")) throw std::runtime_error("inference: unsupported metadata " + p + "nextn.kind");
    if ((c.n_nextn > 1 && !kind) || c.n_nextn >= blocks)
        throw std::runtime_error("inference: unsupported metadata " + p + "nextn_predict_layers");
    c.n_layer = blocks - c.n_nextn;
    if (size_t(blocks) > std::vector<LayerKind>().max_size())
        throw std::runtime_error("inference: Qwen4Exp layer metadata exceeds allocation limit");
    c.n_embd = integer(m, p + "embedding_length");
    // The file decides dense or routed: a dense SwiGLU width, or experts (check_config holds exactly one).
    if (m.find(p + "feed_forward_length")) {
        c.n_ff = integer(m, p + "feed_forward_length");
        for (const char* key : {"expert_count", "expert_used_count", "expert_feed_forward_length", "expert_shared_feed_forward_length",
                                "expert_weights_norm", "expert_gating_func", "expert_weights_scale"})
            if (m.find(p + key)) throw std::runtime_error("inference: unsupported metadata " + p + key + " on a dense model");
    } else {
        c.n_expert = integer(m, p + "expert_count");
        c.n_expert_used = integer(m, p + "expert_used_count");
        c.n_ff_exp = integer(m, p + "expert_feed_forward_length");
        c.n_ff_shexp = integer(m, p + "expert_shared_feed_forward_length");
        metadata::choice(m, p + "expert_gating_func", 1, "inference: unsupported expert gating function");
        if (real(m, p + "expert_weights_scale", 1) != 1)
            throw std::runtime_error("inference: scaled expert weights are unsupported");
    }
    read_gate_and_norm(m, p, c);
    c.n_head = integer(m, p + "attention.head_count");
    c.n_head_kv = integer(m, p + "attention.head_count_kv", c.n_head);
    c.head_dim = integer(m, p + "attention.key_length");
    if (integer(m, p + "attention.value_length", c.head_dim) != c.head_dim)
        throw std::runtime_error("inference: value width must equal key width");
    c.rope_dim = integer(m, p + "rope.dimension_count", c.head_dim);
    c.context_length = integer(m, p + "context_length");
    c.rope_theta = float(real(m, p + "rope.freq_base", c.rope_theta));
    c.rms_eps = float(real(m, p + "attention.layer_norm_rms_epsilon", c.rms_eps));
    const gguf::MetaValue* sections = m.find(p + "rope.dimension_sections");
    if (!sections) throw std::runtime_error("inference: missing metadata " + p + "rope.dimension_sections");
    if (sections->vtype != gguf::V_ARRAY || sections->arr.size() != 4)
        throw std::runtime_error("inference: " + p + "rope.dimension_sections must have four entries");
    c.rope_sections = metadata::counts(m, p + "rope.dimension_sections");

    if (integer(m, p + "ssm.conv_kernel") != int(backend::kConvTaps))
        throw std::runtime_error("inference: unsupported metadata " + p + "ssm.conv_kernel");
    c.k_dim = integer(m, p + "ssm.state_size");
    c.k_heads = integer(m, p + "ssm.group_count");
    c.v_heads = integer(m, p + "ssm.time_step_rank");
    const int inner = integer(m, p + "ssm.inner_size");
    if (inner % c.v_heads) throw std::runtime_error("inference: " + p + "ssm.inner_size is not a whole number of V heads");
    c.v_dim = inner / c.v_heads;

    c.hc_count = integer(m, p + "hyper_connection.count");
    c.hc_low_rank = integer(m, p + "hyper_connection.low_rank");
    const gguf::MetaValue* recurrent = m.find(p + "attention.recurrent_layers");
    if (recurrent) {
        if (recurrent->vtype != gguf::V_ARRAY || (recurrent->arr.size() != size_t(blocks) && recurrent->arr.size() != size_t(c.n_layer)))
            throw std::runtime_error("inference: unsupported metadata " + p + "attention.recurrent_layers");
        c.layers.reserve(size_t(c.n_layer));
        for (int layer = 0; layer < int(recurrent->arr.size()); ++layer) {
            const gguf::MetaValue& item = recurrent->arr[size_t(layer)];
            if (item.vtype != gguf::V_BOOL)
                throw std::runtime_error("inference: invalid boolean type " + p + "attention.recurrent_layers");
            if (layer >= c.n_layer && item.b)
                throw std::runtime_error("inference: unsupported metadata " + p + "attention.recurrent_layers");
            if (layer < c.n_layer)
                c.layers.push_back(item.b ? linear_attention : qwen_sparse_attention);
        }
    } else {
        const int interval = metadata::count(m, p + "full_attention_interval", 4);
        if (!interval) throw std::runtime_error("inference: invalid positive integer " + p + "full_attention_interval");
        c.layers.reserve(size_t(c.n_layer));
        for (int layer = 0; layer < c.n_layer; ++layer)
            c.layers.push_back(((layer + 1) % interval) ? linear_attention : qwen_sparse_attention);
    }
    std::vector<int> all_compress_ratios;
    const gguf::MetaValue* compress_ratios = m.find(p + "attention.compress_ratios");
    if (compress_ratios) {
        if (compress_ratios->vtype != gguf::V_ARRAY || compress_ratios->arr.size() < size_t(c.n_layer) ||
            compress_ratios->arr.size() > size_t(blocks))
            throw std::runtime_error("inference: unsupported metadata " + p + "attention.compress_ratios");
        all_compress_ratios.reserve(compress_ratios->arr.size());
        for (const gguf::MetaValue& item : compress_ratios->arr)
            all_compress_ratios.push_back(metadata::count_value(item, p + "attention.compress_ratios"));
    } else {
        all_compress_ratios.resize(size_t(blocks), 0);
    }
    c.compress_ratios.assign(all_compress_ratios.begin(), all_compress_ratios.begin() + c.n_layer);

    const bool has_indexer_heads = m.find(p + "attention.indexer.head_count") != nullptr;
    const bool has_indexer_width = m.find(p + "attention.indexer.key_length") != nullptr;
    const bool has_indexer_budget = m.find(p + "attention.indexer.top_k") != nullptr;
    if (has_indexer_heads || has_indexer_width || has_indexer_budget) {
        if (!(has_indexer_heads && has_indexer_width && has_indexer_budget))
            throw std::runtime_error("inference: QSA indexer metadata is incomplete");
        c.indexer_n_heads = integer(m, p + "attention.indexer.head_count");
        c.indexer_head_dim = integer(m, p + "attention.indexer.key_length");
        c.indexer_budget = integer(m, p + "attention.indexer.top_k");
    }
    for (int ratio : c.compress_ratios) {
        if (ratio > 0) {
            if (c.indexer_compress_ratio && c.indexer_compress_ratio != ratio)
                throw std::runtime_error("inference: QSA layers must share one compression ratio");
            c.indexer_compress_ratio = ratio;
        }
    }
    if (c.n_nextn && all_compress_ratios.size() > size_t(c.n_layer))
        c.nextn_compress_ratio = all_compress_ratios[size_t(c.n_layer)];

    if (const gguf::MetaValue* values = m.find(p + "ple.layers"))
        if (values->vtype != gguf::V_ARRAY || values->arr.size() > 1)
            throw std::runtime_error("inference: only one PLE layer is supported");
    const std::vector<int> ple_layers = metadata::counts(m, p + "ple.layers");
    if (!ple_layers.empty()) {
        if (ple_layers.size() != 1) throw std::runtime_error("inference: only one PLE layer is supported");
        c.has_ple = true;
        c.ple_layer = ple_layers[0];
        c.ple_hash.ngram_size = integer(m, p + "ple.ngram_size");
        c.ple_hash.heads_per_ngram = integer(m, p + "ple.heads_per_ngram");
        c.ple_conv_kernel = integer(m, p + "ple.conv_kernel");
        c.ple_embedding_length = integer(m, p + "embedding_length_per_layer_input");
        if (!m.find(p + "ple.eos_token_id"))
            throw std::runtime_error("inference: missing metadata " + p + "ple.eos_token_id");
        c.ple_hash.fill_id = metadata::count(m, p + "ple.eos_token_id", 0);
        if (c.ple_hash.ngram_size < 2 || c.ple_hash.heads_per_ngram <= 0 ||
            uint64_t(c.ple_hash.ngram_size - 1) * uint64_t(c.ple_hash.heads_per_ngram) > uint64_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("inference: PLE n-gram/head dimensions are out of range");
        const uint64_t ple_head_count = uint64_t(c.ple_hash.ngram_size - 1) * uint64_t(c.ple_hash.heads_per_ngram);
        const size_t ple_heads = size_t(ple_head_count);
        if (uint64_t(c.ple_embedding_length) * ple_head_count > uint64_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("inference: PLE embedding dimensions exceed the supported range");
        c.ple_embedding_dim = int(uint64_t(c.ple_embedding_length) * ple_head_count);
        c.ple_hash.multipliers = metadata::uint64s(m, p + "ple.layer_multipliers", size_t(c.ple_hash.ngram_size));
        c.ple_hash.head_offsets = metadata::uint64s(m, p + "ple.head_offsets", ple_heads);
        c.ple_hash.head_vocab_sizes = metadata::uint64s(m, p + "ple.head_vocab_sizes", ple_heads);
    } else if (m.find(p + "ple.ngram_size") || m.find(p + "ple.heads_per_ngram") ||
               m.find(p + "ple.conv_kernel") || m.find(p + "ple.eos_token_id") ||
               m.find(p + "ple.layer_multipliers") || m.find(p + "ple.head_offsets") ||
               m.find(p + "ple.head_vocab_sizes") || m.find(p + "embedding_length_per_layer_input")) {
        throw std::runtime_error("inference: PLE metadata without qwen4exp.ple.layers");
    }
    if (kind) {
        Config::Dfly2 d;
        d.layers = metadata::counts(m, p + "nextn.target_layers");
        d.block = integer(m, p + "nextn.block_size");
        d.ff = integer(m, p + "nextn.feed_forward_length");
        d.mask = uint32_t(integer(m, p + "nextn.mask_token_id"));
        if (d.layers.size() != size_t(c.n_nextn) || d.block < 2 || d.ff < 1) throw std::runtime_error("inference: unsupported DFly2 stages in " + p + "nextn");
        for (size_t i = 0; i < d.layers.size(); ++i)
            if (d.layers[i] >= c.n_layer || c.layers[size_t(d.layers[i])] != qwen_sparse_attention || (i && d.layers[i] <= d.layers[i - 1]))
                throw std::runtime_error("inference: a DFly2 stage must read a later sparse attention layer of the target than the stage before it");
        c.dfly2 = d;
    }
    check_config(c);
    if (m.find(p + "dflash.block_count")) c.dflash = dflash::read_config(m, p);
    c.rope_policy = rope::resolve(m, p, {rope::Base::reciprocal_power, c.rope_theta, size_t(c.rope_dim), size_t(c.context_length)}, request);
    if (c.dflash) c.draft_rope = dflash::resolve_rope(m, p, *c.dflash, c.rope_policy, size_t(c.context_length), request);
    // YaRN from the command line sets its own context, held to the same limits.
    if (c.rope_policy.context != size_t(c.context_length)) {
        c.context_length = int(c.rope_policy.context);
        check_config(c);
    }
    return c;
}

// A DFly2 sidecar (docs/SPECULATIVE.md, section 12) rewritten into nextn stages after the target's layers, as DeepSeek-V4.1's (deepseek4/dspark.hpp, normalize_drafter).
// Its stage tensors follow the target's blocks, fusion.* and mask_embd go to the first stage's nextn names and output_norm and corr.* to the last's.
inline void normalize_dfly2(const gguf::GGUFModel& target, gguf::GGUFModel& side) {
    const std::string p = "qwen4exp.", q = "dflash.";
    const auto refuse = [&](const std::string& text) { return std::runtime_error("inference: DFly2 sidecar " + text); };
    const int layers = metadata::integer(target, p + "block_count");
    if (metadata::count(target, p + "nextn_predict_layers", 0)) throw refuse("beside a target that carries drafter stages");
    const int stages = metadata::integer(side, q + "block_count");
    const std::set<std::string> own{"block_count", "block_size", "feed_forward_length", "kind", "attention.causal", "target_kv_layers", "target_index_layers",
                                    "sample_from_anchor", "rope.freq_base"};
    const gguf::MetaValue mask = dflash::check_sidecar(target, side, p, own, "DFly2");
    if (metadata::boolean(side, q + "attention.causal", true)) throw refuse("must attend over its block non-causally");
    if (metadata::boolean(side, q + "sample_from_anchor", true)) throw refuse("must draft past its anchor, the block's first row");
    if (metadata::counts(side, q + "target_kv_layers") != metadata::counts(side, q + "target_index_layers"))
        throw refuse("must read each stage's K/V and picks from one target layer");
    if (side.find(q + "rope.freq_base") && metadata::real(side, q + "rope.freq_base", 0) != metadata::real(target, p + "rope.freq_base", 10000000.0f))
        throw refuse("rope base differs from the target's");

    std::vector<std::pair<std::string, gguf::MetaValue>> kv;
    for (const auto& item : side.kv)
        if (item.first.compare(0, q.size(), q)) kv.push_back(item);
    for (const auto& item : target.kv)
        if (!item.first.compare(0, p.size(), p)) kv.push_back(item);
    const auto value = [&](const std::string& key) -> gguf::MetaValue& {
        for (auto& item : kv)
            if (item.first == key) return item.second;
        kv.push_back({key, {}});
        return kv.back().second;
    };
    const auto copy = [&](const std::string& key, const std::string& from) {
        const auto* v = side.find(from);
        if (!v) throw refuse("lacks " + from);
        value(key) = *v;
    };
    value("general.architecture").s = "qwen4exp";
    for (const auto& [key, n] : {std::pair<std::string, int>{p + "block_count", layers + stages}, {p + "nextn_predict_layers", stages}}) {
        gguf::MetaValue& v = value(key);
        v = {};
        v.vtype = gguf::V_UINT32;
        v.u = uint64_t(n);
    }
    copy(p + "nextn.kind", q + "kind");
    copy(p + "nextn.block_size", q + "block_size");
    copy(p + "nextn.feed_forward_length", q + "feed_forward_length");
    copy(p + "nextn.target_layers", q + "target_kv_layers");
    value(p + "nextn.mask_token_id") = mask;

    const std::string first = "blk." + std::to_string(layers) + ".nextn.", last = "blk." + std::to_string(layers + stages - 1) + ".nextn.";
    std::vector<std::string> names;
    for (const auto& tensor : side.tensors) {
        if (const auto block = gguf::block_of(tensor.name)) {
            if (*block >= size_t(stages)) throw refuse("tensor " + tensor.name + " is past its stages");
            names.push_back("blk." + std::to_string(size_t(layers) + *block) + tensor.name.substr(tensor.name.find('.', 4)));
        } else if (!tensor.name.compare(0, 7, "fusion.") || tensor.name == "mask_embd.weight") {
            names.push_back(first + tensor.name);
        } else if (!tensor.name.compare(0, 5, "corr.") || tensor.name == "output_norm.weight") {
            names.push_back(last + tensor.name);
        } else {
            throw refuse("unsupported tensor " + tensor.name);
        }
    }
    gguf::GGUFModel header;
    header.kv = kv;
    (void)read_config(header, p);
    side.kv.swap(kv);
    for (size_t i = 0; i < names.size(); ++i) side.tensors[i].name.swap(names[i]);
}

// Released MTP-only exports keep private globals or explicitly borrow the target's, and omit PLE which their graph never reads.
// Normalize headers only after compatibility is proven; tensor order, offsets, file spans and payload owners are untouched.
inline void normalize_drafter(const gguf::GGUFModel& target, gguf::GGUFModel& side) {
    const gguf::MetaValue* arch = target.find("general.architecture");
    if (!arch || arch->vtype != gguf::V_STRING) throw std::runtime_error("inference: missing metadata general.architecture");
    if (dflash::sidecar(side)) {
        const auto* kind = side.find("dflash.kind");
        return kind && kind->vtype == gguf::V_STRING && kind->s == "dfly2" ? normalize_dfly2(target, side) : dflash::normalize_beside(target, side);
    }
    const std::string p = arch->s + ".";
    const int blocks = metadata::integer(target, p + "block_count");
    const int target_nextn = metadata::count(target, p + "nextn_predict_layers", 0), layers = blocks - target_nextn;
    const auto* count = side.find(p + "nextn_predict_layers");
    if (!count || !metadata::count(side, p + "nextn_predict_layers", 0)) return;
    bool has_block = false, global_embedding = false, global_output = false, normalized_embedding = false, normalized_output = false;
    const std::string pre = "blk." + std::to_string(layers) + ".";
    for (const auto& tensor : side.tensors) {
        if (const auto block = gguf::block_of(tensor.name)) {
            if (*block < size_t(layers)) return; // A complete ordinary draft model, possibly with its own MTP.
            has_block = true;
        }
        global_embedding = global_embedding || tensor.name == "token_embd.weight";
        global_output = global_output || tensor.name == "output.weight";
        normalized_embedding = normalized_embedding || tensor.name == pre + "nextn.token_embd.weight";
        normalized_output = normalized_output || tensor.name == pre + "nextn.output.weight";
    }
    if (!has_block) return;
    const auto refuse = [](const std::string& text) { return std::runtime_error("inference: Qwen4Exp MTP sidecar " + text); };
    const auto* shared_value = side.find(p + "nextn_shared_target_tensors");
    const bool shared = metadata::boolean(side, p + "nextn_shared_target_tensors", false);
    // The established llmx blocks-only pack format already shares the target and carries its exact metadata.
    if (!shared_value && !global_embedding && !global_output && !normalized_embedding && !normalized_output) return;
    if (target_nextn) throw refuse("target already carries an MTP block");
    if (metadata::count(side, p + "nextn_predict_layers", 0) != 1 || metadata::integer(side, p + "block_count") != blocks + 1)
        throw refuse("block_count and nextn_predict_layers must describe one block after the target");
    if (shared && (global_embedding || global_output || normalized_embedding || normalized_output))
        throw refuse("nextn_shared_target_tensors conflicts with private embedding or output tensors");
    if (!shared && !((global_embedding && global_output && !normalized_embedding && !normalized_output) ||
                     (normalized_embedding && normalized_output && !global_embedding && !global_output)))
        throw refuse("requires both private token_embd.weight and output.weight, or nextn_shared_target_tensors true");
    const std::set<std::string> roles{
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight",
        "hc_attn_norm.weight", "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight",
        "hc_ffn_norm.weight", "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight",
        "hc_attn_down_inject.weight", "hc_ffn_down_inject.weight", "ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
        "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
        "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "indexer.q_proj.weight", "indexer.k_proj.weight", "indexer.q_norm.weight", "indexer.k_norm.weight",
        "nextn.eh_proj.weight", "nextn.fc_hidden.weight", "nextn.enorm.weight", "nextn.hnorm.weight",
        "nextn.hc_head_norm.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight",
        "nextn.token_embd.weight", "nextn.output.weight"};
    uint64_t vocab = 0;
    for (const auto& tensor : target.tensors)
        if (tensor.name == "token_embd.weight" && tensor.ne.size() >= 2) vocab = tensor.ne[1];
    const uint64_t width = uint64_t(metadata::integer(target, p + "embedding_length"));
    for (const auto& tensor : side.tensors) {
        if (tensor.name == "token_embd.weight" || tensor.name == "output.weight" ||
            tensor.name == pre + "nextn.token_embd.weight" || tensor.name == pre + "nextn.output.weight") {
            if (tensor.ne.size() < 2 || tensor.ne[0] != width || tensor.ne[1] != vocab || !vocab ||
                std::any_of(tensor.ne.begin() + 2, tensor.ne.end(), [](uint64_t n) { return n != 1; }))
                throw refuse("invalid private global shape " + tensor.name);
        } else if (tensor.name.compare(0, pre.size(), pre) || !roles.count(tensor.name.substr(pre.size()))) {
            throw refuse("unsupported tensor " + tensor.name);
        }
    }
    auto normalized = side.kv;
    normalized.erase(std::remove_if(normalized.begin(), normalized.end(), [&](const auto& item) { return item.first == p + "nextn_shared_target_tensors"; }), normalized.end());
    const auto is_ple = [&](const std::string& key) { return key.compare(0, (p + "ple.").size(), p + "ple.") == 0 || key == p + "embedding_length_per_layer_input"; };
    const bool side_ple = std::any_of(side.kv.begin(), side.kv.end(), [&](const auto& item) { return is_ple(item.first); });
    if (!side_ple) for (const auto& item : target.kv) if (is_ple(item.first)) normalized.push_back(item);
    // A scalar key the export omits, such as expert_weights_norm, takes the target's value, the only one `check` admits where the export carries the key; an omitted array stays refused, as a per-block one has the export's own MTP entry.
    for (const auto& item : target.kv)
        if (!item.first.compare(0, p.size(), p) && item.second.vtype != gguf::V_ARRAY && !is_ple(item.first) && !side.find(item.first)) normalized.push_back(item);
    auto find = [&](const std::string& key) -> gguf::MetaValue* {
        for (auto& item : normalized) if (item.first == key) return &item.second;
        return nullptr;
    };
    const auto* target_ratios = target.find(p + "attention.compress_ratios");
    auto* side_ratios = find(p + "attention.compress_ratios");
    if (target_ratios && side_ratios && target_ratios->vtype == gguf::V_ARRAY && side_ratios->vtype == gguf::V_ARRAY &&
        target_ratios->arr.size() == size_t(blocks) && side_ratios->arr.size() == size_t(blocks + 1)) {
        bool legacy_zero_prefix = true;
        for (size_t i = 0; i < size_t(blocks); ++i)
            legacy_zero_prefix = legacy_zero_prefix && metadata::count_value(side_ratios->arr[i], p + "attention.compress_ratios") == 0;
        const int tail = metadata::count_value(side_ratios->arr.back(), p + "attention.compress_ratios");
        if (legacy_zero_prefix && tail > 1)
            std::copy(target_ratios->arr.begin(), target_ratios->arr.end(), side_ratios->arr.begin());
    }
    const auto check = [&](const std::string& key) {
        if (key.compare(0, p.size(), p) || key == p + "block_count" || key == p + "nextn_predict_layers") return;
        const auto* a = target.find(key); const auto* b = find(key);
        if (a && b && gguf::detail::equal_value(*a, *b)) return;
        if (a && b && a->vtype == gguf::V_ARRAY && b->vtype == gguf::V_ARRAY && a->arr.size() == size_t(blocks) && b->arr.size() == size_t(blocks + 1)) {
            bool same = true;
            for (size_t i = 0; i < a->arr.size(); ++i) same = same && gguf::detail::equal_value(a->arr[i], b->arr[i]);
            if (same) return;
        }
        throw refuse("incompatible metadata " + key);
    };
    for (const auto& item : target.kv) check(item.first);
    for (const auto& item : normalized) check(item.first);
    // Validate the resulting model geometry before committing any header edits.
    gguf::GGUFModel header;
    header.kv = normalized;
    (void)read_config(header, p);
    std::vector<std::string> names;
    names.reserve(side.tensors.size());
    for (const auto& tensor : side.tensors)
        names.push_back(tensor.name == "token_embd.weight" ? pre + "nextn.token_embd.weight" :
                        tensor.name == "output.weight" ? pre + "nextn.output.weight" : tensor.name);
    side.kv.swap(normalized);
    for (size_t i = 0; i < names.size(); ++i) side.tensors[i].name.swap(names[i]);
}

// Role ids are local to this architecture.
// The PLE table belongs to its one mixer, while the embedding and final hyper-connection belong to the pass.
enum Role : uint16_t {
    token_embd, output, output_hc_norm, output_hc_down, output_hc_up,
    hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inject,
    hc_ffn_norm, hc_ffn_down, hc_ffn_up, hc_ffn_inject,
    attn_q, attn_k, attn_v, attn_q_norm, attn_k_norm, attn_output,
    index_q, index_k, index_q_norm, index_k_norm,
    attn_qkv, attn_gate, ssm_alpha, ssm_beta, ssm_conv1d, ssm_a, ssm_dt, ssm_norm, ssm_out,
    ple_table, ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv,
    ffn_gate_inp, ffn_gate_exps, ffn_up_exps, ffn_down_exps,
    ffn_gate_inp_shexp, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp,
    nextn_enorm, nextn_hnorm, nextn_eh_proj, nextn_fc_hidden,
    ffn_gate, ffn_up, ffn_down,
    attn_norm, ffn_norm,
    role_count
};

// A DFly2 drafter's own roles, after its stages' (Qwen4Exp::dfly2_role): the fusion of the anchor with the target's row, the mask row, the final norm and the correction.
enum Dfly2Role : uint16_t {
    fusion_proj, fusion_enorm, fusion_hnorm, fusion_gate, mask_embd, dfly2_norm,
    corr_hidden_norm, corr_embed_norm, corr_ffn_gate, corr_ffn_up, corr_ffn_down,
    corr_q, corr_q_norm, corr_k_blk, corr_k_blk_norm, corr_v_blk, corr_output,
    corr_block_gate, corr_gate_bias, corr_rel_bias, corr_block_sinks, dfly2_roles
};

// Saved recurrent inputs have dedicated slots: neither hyper-connection nor expert execution overwrites them before the runtime saves a marked pass.
enum Slot : size_t {
    residual = 0, mixed = 1, raw = 2, conv = 3, alpha_beta = 5, recurrent = 6,
    expert_gate = 7, expert_up = 8, expert_act = 9, scores = 10, expert_ids = 11, expert_weights = 12, shared_gate = 13,
    hc_normed = 14, hc_low = 15, hc_gates = 16, block_output = 17, query = 18, index_query = 19, index_key = 20, selected = 21,
    ple_embeddings = 22, ple_gated = 23, ple_normed = 24, hc_inject = 25
};

inline std::vector<size_t> slot_widths(const Config& c) {
    const size_t E = size_t(c.n_embd), R = size_t(c.hc_count) * E;
    const size_t Q = size_t(c.n_head) * size_t(c.head_dim), KV = size_t(c.n_head_kv) * size_t(c.head_dim);
    const size_t V = size_t(c.v_heads) * size_t(c.v_dim), C = 2 * size_t(c.k_heads) * size_t(c.k_dim) + V;
    const size_t F = std::max(size_t(c.n_expert_used) * size_t(c.n_ff_exp) + size_t(c.n_ff_shexp), size_t(c.n_ff));
    const size_t X = std::max(size_t(1), size_t(c.n_expert)), K = std::max(size_t(1), size_t(c.n_expert_used));
    const size_t ple_save = c.has_ple || c.n_nextn ? R : size_t(1);
    return {R, E, std::max(C, 2 * Q), std::max({C, KV, F, V, Q, R}), 1, 2 * size_t(c.v_heads), 1,
            1, 1, 1, X, K, K, 1,
            std::max({R, Q, F, V}), size_t(c.hc_low_rank), std::max({R, F, V, KV}), E, 1,
            std::max(size_t(1), size_t(c.indexer_n_heads) * size_t(c.indexer_head_dim)),
            std::max(size_t(1), size_t(c.indexer_head_dim)),
            std::max(size_t(1), size_t(c.indexer_budget) + size_t(std::max({c.indexer_compress_ratio, c.nextn_compress_ratio, 1}) - 1)),
            std::max(size_t(1), size_t(c.ple_embedding_dim)), ple_save, ple_save, size_t(c.hc_count)};
}

class Qwen4Exp final : public Architecture {
public:
    explicit Qwen4Exp(const Config& cfg, uint32_t vocab) : cfg_(cfg), vocab_(vocab) {
        cfg_.rope_policy = rope::bind(cfg_.rope_policy, {rope::Base::reciprocal_power, cfg_.rope_theta, size_t(cfg_.rope_dim), size_t(cfg_.context_length)});
        check_config(cfg_);
        if (!vocab_ || vocab_ > uint32_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("inference: invalid vocabulary dimension");
        if (cfg_.has_ple) blocks::ngram_rows(cfg_.ple_hash, vocab_, nullptr, 0, nullptr, 0, nullptr, 0);
        if (cfg_.dflash) {
            draft_rope_ = dflash::bind_rope(cfg_.draft_rope, *cfg_.dflash, size_t(cfg_.context_length));
            tap_of_.assign(size_t(cfg_.n_layer), -1);
            for (size_t i = 0; i < cfg_.dflash->taps.size(); ++i) tap_of_.at(size_t(cfg_.dflash->taps[i])) = int(i);
        }
    }

    ModelPlan plan(const TensorIndex& tensors) const override {
        const Config& c = cfg_;
        const TensorView& embedding = tensors.view(tensors.at("token_embd.weight"));
        if (embedding.shape.size() < 2 || embedding.shape[1] != vocab_)
            throw std::runtime_error("inference: invalid vocabulary dimension");
        const uint64_t E = uint64_t(c.n_embd), R = uint64_t(c.hc_count) * E, L = uint64_t(c.hc_low_rank);
        ModelPlan p;
        p.role_ids = role_count;
        p.vocab = vocab_;
        p.pass = {{token_embd, Part::embed, RoleKind::gather, "token_embd.weight", "", E, p.vocab},
                  {output, Part::head, RoleKind::matrix, "output.weight", "token_embd.weight", E, p.vocab},
                  {output_hc_norm, Part::head, RoleKind::norm, "output_hc_norm.weight", "", R},
                  {output_hc_down, Part::head, RoleKind::matrix, "output_hc_down.weight", "", R, L},
                  {output_hc_up, Part::head, RoleKind::matrix, "output_hc_up.weight", "", L, R}};
        p.pass_ops = {{Part::head, backend::Op::group_rms_norm}, {Part::head, backend::Op::silu_scaled}, {Part::head, backend::Op::mix_streams}};
        blocks::shard_vocab(p.pass, output, p.vocab);
        p.layers.resize(size_t(c.n_layer));
        for (int l = 0; l < c.n_layer; ++l) {
            LayerPlan& layer = p.layers[size_t(l)];
            const std::string pre = "blk." + std::to_string(l) + ".";
            const bool has_ple = c.has_ple && l == c.ple_layer;
            layer.kind = c.layers[size_t(l)] == qwen_sparse_attention ? qsa_kind : (has_ple ? ple_kind : linear_kind);
            hyper_roles(layer, pre, Part::mixer, hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inject, "hc_attn", Stream::none);
            if (c.layers[size_t(l)] == qwen_sparse_attention) {
                if (tensors.find(pre + "attn_qkv.weight"))
                    throw std::runtime_error("inference: a QSA layer holds the linear-attention tensor " + pre + "attn_qkv.weight");
                qsa_roles(layer, pre, size_t(c.indexer_compress_ratio));
            } else {
                if (tensors.find(pre + "attn_q.weight"))
                    throw std::runtime_error("inference: a linear-attention layer holds the QSA tensor " + pre + "attn_q.weight");
                linear_roles(layer, pre);
                if (has_ple) ple_roles(layer, tensors, pre);
            }
            if (!has_ple && tensors.find(pre + "ple_key.weight"))
                throw std::runtime_error("inference: PLE tensors on an undeclared layer " + pre);
            hyper_roles(layer, pre, Part::ffn, hc_ffn_norm, hc_ffn_down, hc_ffn_up, hc_ffn_inject, "hc_ffn", Stream::copy);
            ffn_roles(layer, tensors, pre);
            merged_runs(layer, tensors, pre);
            // The products a load repacks; ssm_beta's 32 rows and ple_key stay on the file's rows (docs/src/backends-gpu.md, Q4_K repack).
            // So do the shared expert's gate and up and the hyper-connection downs, which the fused decode builds (moe_step, hyper_mix) read as file rows; the F32 router and row gate add a BF16 copy (moe_step).
            for (infer::Role& r : layer.roles)
                r.repack = r.kind == RoleKind::matrix && (r.id == attn_qkv || r.id == attn_gate || r.id == ssm_out || r.id == attn_q || r.id == attn_k || r.id == attn_v ||
                                                          r.id == attn_output || r.id == index_q || r.id == index_k || r.id == ffn_gate_inp || r.id == ffn_gate_inp_shexp);
        }
        p.context_length = size_t(c.context_length);
        p.residual = size_t(R);
        // A group sums a part's block, and each member injects the sum into its streams (join).
        p.partial = size_t(c.n_embd);
        p.slots = slot_widths(c);
        p.index_width = std::max(size_t(c.hc_count), c.ple_hash.head_offsets.size());
        p.kv_heads = size_t(c.n_head_kv);
        p.head_dim = size_t(c.head_dim);
        p.state = {size_t(c.k_heads), size_t(c.v_heads), size_t(c.k_dim), size_t(c.v_dim)};
        {
            backend::PassWidths& w = p.widths;
            const size_t e = size_t(c.n_embd), q = size_t(c.n_head) * size_t(c.head_dim), kv = size_t(c.n_head_kv) * size_t(c.head_dim);
            const size_t inner = size_t(c.v_heads) * size_t(c.v_dim), channels = 2 * size_t(c.k_heads) * size_t(c.k_dim) + inner;
            w.heads = size_t(c.n_head);
            w.head_dim = size_t(c.head_dim);
            w.sparse_ids = size_t(c.indexer_budget) + size_t(std::max(c.indexer_compress_ratio, c.nextn_compress_ratio)) - 1;
            const int least = c.nextn_compress_ratio > 1 ? std::min(c.indexer_compress_ratio, c.nextn_compress_ratio) : c.indexer_compress_ratio;
            w.index_compression = size_t(std::max(least, 1));
            if (c.n_expert) {
                w.routed = size_t(c.n_expert_used);
                w.expert_in = size_t(c.n_ff_exp);
                w.expert_out = e;
                w.shared_ff = size_t(c.n_ff_shexp);
            }
            w.streams = size_t(c.hc_count);
            w.mix_width = e;
            w.product_in = std::max({e * size_t(c.hc_count), q, inner, size_t(c.n_ff_shexp), size_t(c.n_ff)});
            w.product_out = std::max({2 * q + 2 * kv, channels + inner + 2 * size_t(c.v_heads), e, 2 * size_t(c.n_ff_shexp), 2 * size_t(c.n_ff)});
        }
        p.tables = {0, 0, size_t(R)};
        p.table_steps = {size_t(c.rope_dim / 2), size_t(c.rope_dim / 2)};
        // Images take Qwen 3.5's interleaved positions, a pooled group turning at its first row's (Step::group_pos), and an embedding row fills every residual stream.
        p.image_streams = blocks::interleaved_streams(c.rope_sections, size_t(c.rope_dim / 2));
        p.embed_copies = size_t(c.hc_count);
        return p;
    }

    void fill_tables(std::vector<std::vector<float>>& tables, const std::vector<TensorView>&) const override {
        rope::fill(cfg_.rope_policy, tables[0], tables[1]);
        std::fill(tables[2].begin(), tables[2].end(), 0.0f);
        if (tables.size() > 3) rope::fill(draft_rope_, tables[3], tables[4]);
    }

    void embed(const Step& s, const uint32_t* ids) const override {
        const size_t H = size_t(cfg_.hc_count), count = backend::size_mul(s.rows, H);
        require_indices(s, count);
        for (size_t r = 0; r < s.rows; ++r)
            for (size_t h = 0; h < H; ++h) s.indices[r * H + h] = ids[r];
        const Weight& table = s.w[token_embd];
        s.b.embed(s.x, table.operand(), table.nin, table.nout, s.indices, count);
    }

    void lookup_ids(const Step& s) const override {
        const size_t heads = cfg_.ple_hash.head_offsets.size(), count = backend::size_mul(s.rows, heads);
        require_indices(s, count);
        if (!s.tokens || !s.states || s.previous_count != size_t(cfg_.ple_hash.ngram_size - 1) || !s.previous_tokens)
            throw std::runtime_error("inference: Qwen4Exp PLE token history is missing");
        size_t first = 0;
        for (size_t v = 0; v < s.n_views; ++v) {
            const size_t n = s.states[v].nq;
            if (n > s.rows - first) throw std::runtime_error("inference: Qwen4Exp PLE views exceed the pass");
            blocks::ngram_rows(cfg_.ple_hash, vocab_, s.previous_tokens + v * s.previous_count, s.previous_count,
                               s.tokens + first, n, reinterpret_cast<int32_t*>(s.indices + first * heads), n * heads);
            first += n;
        }
        if (first != s.rows) throw std::runtime_error("inference: Qwen4Exp PLE views do not cover the pass");
    }

    void mixer(const Step& s) const override {
        if (s.kind == ple_kind) apply_ple(s);
        mix(cfg_, s, {s.w[hc_attn_norm], s.w[hc_attn_down], s.w[hc_attn_up]}, s.slot(mixed), mix_scratch(s), &s.w[hc_attn_inject], s.slot(hc_inject));
        Step block = s;
        block.x = s.width > 1 ? s.partial : s.slot(block_output);
        if (s.kind == qsa_kind || s.kind == pair_kind || s.kind == mtp_qsa_kind || s.kind == dense_kind) sparse_attention(block);
        else linear_attention(block);
        if (s.kind == pair_kind) pair_picks(s);
        inject(cfg_, s, block.x, s.slot(hc_inject));
        if (cfg_.dflash) tap(s);
    }

    void ffn(const Step& s) const override {
        mix(cfg_, s, {s.w[hc_ffn_norm], s.w[hc_ffn_down], s.w[hc_ffn_up]}, s.slot(mixed), mix_scratch(s), &s.w[hc_ffn_inject], s.slot(hc_inject));
        Step block = s;
        block.x = s.width > 1 ? s.partial : s.slot(block_output);
        // The expert products accumulate from zero into the block, a member's partial rows on a group.
        block.width = 1;
        const Weight* w = s.w;
        if (cfg_.n_ff) {
            // The dense SwiGLU writes its down product into the block, a member's partial rows on a group.
            const Weight& down = w[ffn_down];
            s.b.glu_products(blocks::projection(w[ffn_gate], s.slot(conv)), blocks::projection(w[ffn_up], s.slot(hc_normed)), s.slot(hc_gates), {},
                             s.slot(mixed), w[ffn_gate].nin, s.rows, s.runs, s.dtype);
            s.b.matmul(down.operand(), s.slot(hc_gates), block.x, down.nin, down.nout, s.rows, s.runs, s.dtype);
            inject(cfg_, s, block.x, s.slot(hc_inject));
            return;
        }
        const blocks::SharedExpert shared{w[ffn_gate_shexp], w[ffn_up_shexp], w[ffn_down_shexp], &w[ffn_gate_inp_shexp]};
        blocks::moe_step(block, w[ffn_gate_inp], w[ffn_gate_exps], w[ffn_up_exps], w[ffn_down_exps], size_t(cfg_.n_expert_used), backend::RouteRule::softmax(cfg_.expert_norm),
                         s.slot(mixed), s.slot(conv), s.slot(hc_normed), s.slot(hc_gates), s.slot(scores), s.slot(expert_ids), s.slot(expert_weights),
                         &shared, s.slot(shared_gate), s.tables[2].get());
        inject(cfg_, s, block.x, s.slot(hc_inject));
    }

    // On a group, the summed block of the part just run, injected with the gates that part left in hc_inject.
    void join(const Step& s) const override {
        s.b.inject_streams(s.x, s.partial, s.slot(hc_inject), s.rows, size_t(cfg_.hc_count), size_t(cfg_.n_embd));
    }

    void head(const HeadStep& s) const override {
        Step compact = s;
        compact.x = s.slot(conv);
        compact.rows = s.want;
        compact.runs = s.head_runs;
        s.b.gather_rows(compact.x, s.x, size_t(cfg_.hc_count) * size_t(cfg_.n_embd), s.pick, s.want);
        mix(cfg_, compact, {s.w[output_hc_norm], s.w[output_hc_down], s.w[output_hc_up]}, s.slot(mixed), mix_scratch(s));
        const Weight& out = s.w[output];
        s.b.matmul_logits(out.operand(), s.slot(mixed), s.logits, out.nin, out.nout, s.want, s.head_runs, s.dtype);
    }

    // The MTP block uses the target's raw HC residual, its own per-stream input norms and its own HC head.
    void plan_drafter(const TensorIndex& tensors, ModelPlan& p) const override {
        const Config& c = cfg_;
        if (c.dflash) return plan_dflash(tensors, p);
        if (c.dfly2) return plan_dfly2(tensors, p);
        if (!c.n_nextn) throw std::runtime_error("inference: the file carries no MTP block for an embedded drafter");
        const uint64_t E = uint64_t(c.n_embd), R = E * uint64_t(c.hc_count), L = uint64_t(c.hc_low_rank);
        const std::string pre = "blk." + std::to_string(c.n_layer) + ".";
        if (tensors.find(pre + "attn_qkv.weight"))
            throw std::runtime_error("inference: the MTP block holds the linear-attention tensor " + pre + "attn_qkv.weight");
        const TensorView& projection = tensors.view(tensors.at(pre + "nextn.eh_proj.weight"));
        const bool split = !projection.shape.empty() && projection.shape[0] == E;
        if (!split && tensors.find(pre + "nextn.fc_hidden.weight"))
            throw std::runtime_error("inference: fused MTP projection also holds " + pre + "nextn.fc_hidden.weight");
        LayerPlan d;
        d.kind = c.nextn_compress_ratio ? mtp_qsa_kind : dense_kind;
        const bool own_embedding = tensors.find(pre + "nextn.token_embd.weight").has_value();
        if (own_embedding != tensors.find(pre + "nextn.output.weight").has_value())
            throw std::runtime_error("inference: MTP private embedding and output must both be present");
        d.roles = {{token_embd, Part::draft, RoleKind::gather, own_embedding ? pre + "nextn.token_embd.weight" : "token_embd.weight", "", E, p.vocab},
                   {output, Part::draft, RoleKind::matrix, own_embedding ? pre + "nextn.output.weight" : "output.weight", own_embedding ? "" : "token_embd.weight", E, p.vocab},
                   {nextn_enorm, Part::draft, RoleKind::norm, pre + "nextn.enorm.weight", "", E},
                   {nextn_hnorm, Part::draft, RoleKind::norm, pre + "nextn.hnorm.weight", "", R},
                   {nextn_eh_proj, Part::draft, RoleKind::matrix, pre + "nextn.eh_proj.weight", "", split ? E : 2 * E, E},
                   {output_hc_norm, Part::draft, RoleKind::norm, pre + "nextn.hc_head_norm.weight", "", R},
                   {output_hc_down, Part::draft, RoleKind::matrix, pre + "nextn.hc_head_down.weight", "", R, L},
                   {output_hc_up, Part::draft, RoleKind::matrix, pre + "nextn.hc_head_up.weight", "", L, R}};
        if (split) d.roles.push_back({nextn_fc_hidden, Part::draft, RoleKind::matrix, pre + "nextn.fc_hidden.weight", "", E, E});
        hyper_roles(d, pre, Part::draft, hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inject, "hc_attn", Stream::none);
        qsa_roles(d, pre, size_t(c.nextn_compress_ratio));
        hyper_roles(d, pre, Part::draft, hc_ffn_norm, hc_ffn_down, hc_ffn_up, hc_ffn_inject, "hc_ffn", Stream::none);
        ffn_roles(d, tensors, pre);
        merged_runs(d, tensors, pre);
        for (infer::Role& r : d.roles) { r.part = Part::draft; r.stream = Stream::none; }
        for (OpUse& op : d.ops) op.part = Part::draft;
        blocks::shard_vocab(d.roles, output, p.vocab);
        d.ops.push_back({Part::draft, backend::Op::argmax_rows});
        d.ops.push_back({Part::draft, backend::Op::embed_ids});
        // HF's MTP block keeps no row for a sequence's first token, so its attention and its compressed groups start at position 1.
        d.ops.push_back({Part::draft, backend::Op::attention_first});
        if (!split) d.ops.push_back({Part::draft, backend::Op::copy_rows});
        if (d.kind == dense_kind) p.widths.dense_attention = true;
        p.draft_first = 1;
        // Reuse dead PLE saved slots (ple_normed/ple_gated) and HC scratch during MTP; only fused eh_proj appends one 2*R concat slot.
        p.draft_h = ple_normed;
        p.draft_x = ple_gated;
        if (!split) p.slots.push_back(2 * size_t(R));
        p.index_width = std::max(p.index_width, size_t(c.hc_count));
        // The projection takes a row for every residual stream of a pass row (draft_input).
        p.widths.draft_products = size_t(c.hc_count);
        p.widths.draft_in = size_t(split ? E : 2 * E);
        p.widths.draft_out = size_t(E);
        p.drafter = std::move(d);
    }

    void draft_rows(const DraftRowsStep& s) const override {
        if (cfg_.dflash) return drafter().rows(s);
        if (cfg_.dfly2) return dfly2_rows(s);
        const size_t E = size_t(cfg_.n_embd), R = E * size_t(cfg_.hc_count);
        const backend::Slice h = s.slot(ple_normed), prev = s.slot(hc_normed);
        s.b.copy(*h.buffer, h.offset * sizeof(float), *s.x.buffer, s.x.offset * sizeof(float), s.rows * R * sizeof(float));
        for (size_t e = 0, first = 0; e < s.runs.n; ++e) {
            const size_t end = s.runs.runs[e].end;
            s.b.copy(*prev.buffer, (prev.offset + first * R) * sizeof(float), *s.carry[e].buffer, s.carry[e].offset * sizeof(float), R * sizeof(float));
            if (end > first + 1)
                s.b.copy(*prev.buffer, (prev.offset + (first + 1) * R) * sizeof(float), *h.buffer, (h.offset + first * R) * sizeof(float), (end - first - 1) * R * sizeof(float));
            first = end;
        }
        s.b.embed(s.slot(block_output), s.w[token_embd].operand(), E, vocab_, s.ids, s.rows);
        draft_input(s);
        Step layer = s;
        layer.x = s.slot(ple_gated);
        mix(cfg_, layer, {s.w[hc_attn_norm], s.w[hc_attn_down], s.w[hc_attn_up]}, s.slot(mixed), mix_scratch(s));
        attention_cache(layer);
    }

    void draft(const DraftStep& s) const override {
        if (cfg_.dflash) return drafter().draft(s);
        if (cfg_.dfly2) return dfly2_draft(s);
        const size_t R = size_t(cfg_.n_embd) * size_t(cfg_.hc_count);
        Step layer = s;
        layer.x = s.slot(ple_gated);
        if (s.phase <= 0) {
            const backend::Slice prev = s.slot(hc_normed);
            if (s.prev_rows) s.b.gather_rows(prev, s.prev, R, s.prev_rows, s.rows);
            else s.b.copy(*prev.buffer, prev.offset * sizeof(float), *s.prev.buffer, s.prev.offset * sizeof(float), s.rows * R * sizeof(float));
            s.b.embed_ids(s.slot(block_output), s.w[token_embd].operand(), size_t(cfg_.n_embd), vocab_, s.id, s.rows);
            draft_input(s);
            mixer(layer);
        }
        if (s.phase < 0 || s.phase == 1) ffn(layer);
        if (s.phase < 0 || s.phase == 2) {
            s.b.copy(*s.out.buffer, s.out.offset * sizeof(float), *layer.x.buffer, layer.x.offset * sizeof(float), s.rows * R * sizeof(float));
            mix(cfg_, layer, {s.w[output_hc_norm], s.w[output_hc_down], s.w[output_hc_up]}, s.slot(mixed), mix_scratch(s));
            blocks::draft_head(s, s.w[output], s.slot(mixed), size_t(cfg_.n_embd));
        }
    }

    // Only the accepted rows' two convolutions and GDN recurrence are replayed.
    // Projections, lookup, stream mixing, attention and experts are not rerun.
    void recur(const Step& s) const override {
        if (s.phase != 1) {
            s.b.causal_conv_silu(s.slot(conv), s.slot(raw), s.w[ssm_conv1d].slice(), s.state_layer, s.states, s.n_views);
            if (s.kind == ple_kind) ple_recur(cfg_, s, s.w[ple_conv], s.slot(hc_normed), ple_scratch(s));
        }
        if (s.phase != 0) {
            const size_t Hv = s.w[ssm_alpha].nout;
            const backend::Slice alpha = s.plane(alpha_beta, 0, Hv), beta = s.plane(alpha_beta, 1, Hv);
            s.b.gated_delta_rule(s.slot(hc_normed), s.slot(conv), alpha, beta, s.w[ssm_a].slice(), s.w[ssm_dt].slice(),
                                s.state_layer, s.states, s.n_views);
        }
    }

    const rope::Policy& rope_policy() const override { return cfg_.rope_policy; }

private:
    // pair_kind is a QSA layer whose picks a DFly2 stage reads (pair_picks), dfly2_kind the DFly2 drafter.
    static constexpr uint8_t linear_kind = 0, qsa_kind = 1, ple_kind = 2, dense_kind = 3, mtp_qsa_kind = 4, pair_kind = 5, dfly2_kind = 6;
    // A DFly2 drafter's slots after slot_widths' (plan_dfly2).
    static constexpr size_t pair_planes = hc_inject + 1, carry_h = pair_planes + 1, carry_picks = pair_planes + 2, block_h = pair_planes + 3, prev_ids = pair_planes + 4,
                            block_gates = pair_planes + 5, block_ids = pair_planes + 6;
    Config cfg_;
    uint32_t vocab_;

    rope::Policy draft_rope_;    // a DFlash drafter's rope over its whole head (tables 3 and 4)
    std::vector<int> tap_of_;    // each decoder layer's plane in the DFlash taps' slot, -1 where the drafter reads none

    static constexpr size_t draft_slot() { return hc_inject + 1; }

    // A DFly2 stage's roles follow the target's, stage after stage, and the drafter's own roles follow the last stage's.
    static uint16_t stage_role(size_t st, uint16_t role) { return uint16_t((st + 1) * size_t(role_count) + role); }
    uint16_t dfly2_role(Dfly2Role role) const { return stage_role(size_t(cfg_.n_nextn), role); }
    // The ids a target QSA layer's row picks, its selection's stride (sparse_attention).
    size_t pick_width() const { return size_t(cfg_.indexer_budget) + size_t(cfg_.indexer_compress_ratio) - 1; }

    // DFly2 (docs/SPECULATIVE.md, section 12): stages after the target's layers, each with no cache of its own, reading its target layer's KV and picks as they stand (ModelPlan::draft_pairs).
    // Then the fusion of the anchor with the target's normed row before it, the final norm and the correction, over a block of anchor 1 whose rows see the whole block.
    void plan_dfly2(const TensorIndex& tensors, ModelPlan& p) const {
        const Config& c = cfg_;
        const Config::Dfly2& f = *c.dfly2;
        const uint64_t E = uint64_t(c.n_embd), D = uint64_t(c.head_dim), heads = uint64_t(c.n_head), Q = heads * D, KV = uint64_t(c.n_head_kv) * D, F = uint64_t(f.ff);
        const size_t stages = f.layers.size(), A = size_t(f.block), T = pick_width();
        const auto width = [&](const std::string& name, size_t axis) {
            const TensorView& v = tensors.view(tensors.at(name));
            if (v.shape.size() <= axis || !v.shape[axis]) throw std::runtime_error("inference: the DFly2 tensor " + name + " has no such axis");
            return v.shape[axis];
        };
        LayerPlan d;
        d.kind = dfly2_kind;
        d.cache = Cache::none;
        const auto add = [&](uint16_t id, RoleKind kind, const std::string& name, uint64_t in, uint64_t out = 1) {
            tensors.at(name);
            d.roles.push_back({id, Part::draft, kind, name, "", in, out});
        };
        d.roles.push_back({token_embd, Part::draft, RoleKind::gather, "token_embd.weight", "", E, p.vocab});
        d.roles.push_back({output, Part::draft, RoleKind::matrix, "output.weight", "token_embd.weight", E, p.vocab});
        // The context rows norm the target's last residual as its head does (dfly2_rows).
        const uint64_t R = E * uint64_t(c.hc_count), L = uint64_t(c.hc_low_rank);
        add(output_hc_norm, RoleKind::norm, "output_hc_norm.weight", R);
        add(output_hc_down, RoleKind::matrix, "output_hc_down.weight", R, L);
        add(output_hc_up, RoleKind::matrix, "output_hc_up.weight", L, R);
        for (size_t st = 0; st < stages; ++st) {
            const std::string pre = "blk." + std::to_string(size_t(c.n_layer) + st) + ".";
            const auto stage = [&](uint16_t role, RoleKind kind, const char* name, uint64_t in, uint64_t out = 1) { add(stage_role(st, role), kind, pre + name, in, out); };
            stage(attn_norm, RoleKind::norm, "attn_norm.weight", E);
            stage(attn_q, RoleKind::matrix, "attn_q.weight", E, 2 * Q);
            stage(attn_k, RoleKind::matrix, "attn_k.weight", E, KV);
            stage(attn_v, RoleKind::matrix, "attn_v.weight", E, KV);
            stage(attn_q_norm, RoleKind::norm, "attn_q_norm.weight", D);
            stage(attn_k_norm, RoleKind::norm, "attn_k_norm.weight", D);
            stage(attn_output, RoleKind::matrix, "attn_output.weight", Q, E);
            stage(ffn_norm, RoleKind::norm, "ffn_norm.weight", E);
            stage(ffn_gate, RoleKind::matrix, "ffn_gate.weight", E, F);
            stage(ffn_up, RoleKind::matrix, "ffn_up.weight", E, F);
            stage(ffn_down, RoleKind::matrix, "ffn_down.weight", F, E);
            // A stage's roles are its own range, which placement weighs on the device of its paired target layer.
            d.stages.push_back({stage_role(st, 0), stage_role(st + 1, 0)});
        }
        const std::string first = "blk." + std::to_string(c.n_layer) + ".nextn.", last = "blk." + std::to_string(size_t(c.n_layer) + stages - 1) + ".nextn.";
        const uint64_t CF = width(last + "corr.ffn_gate.weight", 1), S = width(last + "corr.block_rel_bias.weight", 0);
        if (S < A) throw std::runtime_error("inference: the DFly2 block is wider than its correction's place bias");
        if (width(last + "corr.block_gate_bias.weight", 0) != S) throw std::runtime_error("inference: the DFly2 correction's gate bias and place bias differ in places");
        add(dfly2_role(fusion_proj), RoleKind::matrix, first + "fusion.eh_proj.weight", 2 * E, E);
        add(dfly2_role(fusion_enorm), RoleKind::norm, first + "fusion.enorm.weight", E);
        add(dfly2_role(fusion_hnorm), RoleKind::norm, first + "fusion.hnorm.weight", E);
        add(dfly2_role(fusion_gate), RoleKind::norm, first + "fusion.gate.weight", E);
        add(dfly2_role(mask_embd), RoleKind::norm, first + "mask_embd.weight", E);
        add(dfly2_role(dfly2_norm), RoleKind::norm, last + "output_norm.weight", E);
        const auto corr = [&](Dfly2Role role, RoleKind kind, const char* name, uint64_t in, uint64_t out = 1) { add(dfly2_role(role), kind, last + "corr." + name, in, out); };
        corr(corr_hidden_norm, RoleKind::norm, "hidden_norm.weight", E);
        corr(corr_embed_norm, RoleKind::norm, "embed_norm.weight", E);
        corr(corr_ffn_gate, RoleKind::matrix, "ffn_gate.weight", 2 * E, CF);
        corr(corr_ffn_up, RoleKind::matrix, "ffn_up.weight", 2 * E, CF);
        corr(corr_ffn_down, RoleKind::matrix, "ffn_down.weight", CF, E);
        corr(corr_q, RoleKind::matrix, "attn_q.weight", 2 * E, Q);
        corr(corr_q_norm, RoleKind::norm, "attn_q_norm.weight", D);
        corr(corr_k_blk, RoleKind::matrix, "attn_k_blk.weight", 2 * E, KV);
        corr(corr_k_blk_norm, RoleKind::norm, "attn_k_blk_norm.weight", D);
        corr(corr_v_blk, RoleKind::matrix, "attn_v_blk.weight", 2 * E, KV);
        corr(corr_output, RoleKind::matrix, "attn_output.weight", Q, E);
        corr(corr_block_gate, RoleKind::matrix, "block_gate.weight", 2 * E, heads);
        corr(corr_gate_bias, RoleKind::table, "block_gate_bias.weight", S, heads);
        corr(corr_rel_bias, RoleKind::table, "block_rel_bias.weight", S, heads);
        corr(corr_block_sinks, RoleKind::norm, "block_sinks.weight", heads);
        blocks::shard_vocab(d.roles, output, p.vocab);
        for (backend::Op op : {backend::Op::argmax_rows, backend::Op::embed_ids, backend::Op::norm_rope_partial, backend::Op::sigmoid_mul, backend::Op::sparse_attention,
                               backend::Op::add_bias, backend::Op::group_rms_norm, backend::Op::silu_scaled, backend::Op::mix_streams, backend::Op::tanh_gate_add,
                               backend::Op::copy_rows, backend::Op::attention_window})
            d.ops.push_back({Part::draft, op});
        // Each target layer a stage reads leaves its rows' picks for the drafter after its attention (pair_picks).
        for (int t : f.layers) p.layers[size_t(t)].kind = pair_kind;
        if (p.slots.size() != pair_planes) throw std::logic_error("inference: Qwen4Exp's slots are not as the DFly2 plan expects");
        p.slots.insert(p.slots.end(), {stages * T, p.residual, stages * T, size_t(E), 1, size_t(heads) * (2 + size_t(heads)), T + A});
        p.slots[raw] = std::max(p.slots[raw], 2 * size_t(E));
        for (size_t slot : {size_t(expert_gate), size_t(expert_up), size_t(expert_act)}) p.slots[slot] = std::max({p.slots[slot], size_t(F), size_t(CF)});
        p.index_width = std::max({p.index_width, T + A, size_t(S), size_t(heads), stages, size_t(c.hc_count), size_t(2)});
        p.role_ids = dfly2_role(dfly2_roles);
        p.draft_block = A - 1;
        p.draft_anchor = 1;
        p.draft_causal = false;
        p.draft_sums = 2 * stages;
        p.draft_pairs.assign(f.layers.begin(), f.layers.end());
        // A split carries the target layers' picks to the head, and a draft's rows cross between its stages' devices with their picks.
        p.carried.push_back({pair_planes, f.layers.front() + 1});
        p.draft_carried = {{pair_planes}};
        p.draft_ids = prev_ids;
        p.draft_rows_x = block_h;
        p.draft_h = carry_h;
        p.draft_picks = stages * T;
        p.draft_picks_slot = carry_picks;
        p.slots[ple_normed] = std::max(p.slots[ple_normed], size_t(Q));
        p.slots[conv] = std::max({p.slots[conv], size_t(F), size_t(Q), size_t(KV)});
        p.slots[hc_normed] = std::max({p.slots[hc_normed], size_t(F), size_t(Q)});
        p.slots[hc_gates] = std::max({p.slots[hc_gates], size_t(F), size_t(KV)});
        p.widths.dense_attention = true;
        p.drafter = std::move(d);
    }

    // A paired target layer's picks of each row, plane st of pair_planes for the stage that reads it.
    void pair_picks(const Step& s) const {
        const std::vector<int>& layers = cfg_.dfly2->layers;
        const size_t st = size_t(std::find(layers.begin(), layers.end(), s.layer) - layers.begin()), T = pick_width();
        if (st == layers.size()) throw std::logic_error("inference: DFly2 picks on a layer the drafter does not read");
        const backend::Slice plane = s.plane(pair_planes, st, T), picked = s.slot(selected);
        s.b.copy(*plane.buffer, plane.offset * sizeof(float), *picked.buffer, picked.offset * sizeof(float), s.rows * T * sizeof(float));
    }

    // DFly2's context rows of a pass: the target's normed rows as its head norms them, each in its residual-wide row of carry_h, and each row's picks of every paired layer side by side in carry_picks.
    void dfly2_rows(const DraftRowsStep& s) const {
        const size_t E = size_t(cfg_.n_embd), H = size_t(cfg_.hc_count), stages = cfg_.dfly2->layers.size(), T = pick_width(), rows = s.rows;
        if (s.phase > 0) throw std::logic_error("inference: DFly2's context rows run on the head's device");
        if (!s.indices || s.indices_size < backend::size_mul(rows, std::max(H, stages))) throw std::runtime_error("inference: the DFly2 context rows' index scratch is too small");
        mix(cfg_, s, {s.w[output_hc_norm], s.w[output_hc_down], s.w[output_hc_up]}, s.slot(mixed), mix_scratch(s));
        for (size_t q = 0; q < rows * H; ++q) s.indices[q] = uint32_t(q / H);
        s.b.gather_rows(s.slot(carry_h), s.slot(mixed), E, s.indices, rows * H);
        for (size_t r = 0; r < rows; ++r)
            for (size_t st = 0; st < stages; ++st) s.indices[r * stages + st] = uint32_t(st * rows + r);
        s.b.gather_rows(s.slot(carry_picks), s.plane(pair_planes, 0, T), T, s.indices, rows * stages);
    }

    // A DFly2 block call over its sequences, in parts: the fusion and stage st's attention (part 2 st) and feed-forward (2 st + 1), then a correction pass a draft.
    // Rows are sequence-major, A = ids + 1 a sequence, and the block's residual is one E-wide stream a row.
    void dfly2_draft(const DraftStep& s) const {
        const size_t R = s.rows, A = s.ids + 1, n = backend::size_mul(R, A), stages = cfg_.dfly2->layers.size(), sums = 2 * stages;
        if (s.width > 1) throw std::runtime_error("inference: the DFly2 drafter does not run on a tensor group yet");
        if (s.phase < 0 || s.stride != R || A != size_t(cfg_.dfly2->block) || size_t(s.phase) >= sums + s.ids)
            throw std::logic_error("inference: a DFly2 draft is one block call over its sequences, in parts");
        for (size_t e = 0; s.views && e < s.n_views; ++e)
            if (s.views[e].nq != A) throw std::logic_error("inference: a DFly2 block's views hold its anchor and drafts");
        using Lookup = DraftStep::Lookup;
        const backend::RowRun run{n, 1};
        Step x = s;
        x.rows = n;
        x.runs = {&run, 1};
        const size_t part = size_t(s.phase);
        // The fusion runs with part 0, or alone on the table's device, whose rows then cross into part 0's (DraftStep::Lookup).
        if (part == 0 && s.lookup != Lookup::crossed) dfly2_fuse(s, x);
        if (s.lookup == Lookup::only) return;
        if (part < sums && part % 2 == 0) return dfly2_stage_attention(x, part / 2);
        if (part < sums) return dfly2_stage_ffn(x, part / 2);
        dfly2_correct(s, x, part - sums);
    }

    // Correction pass j (tools/qwen4exp_dfly2_reference.py): every block row k reads [hidden_norm(h_k); embed_norm(E(t_k))], t_k the anchor for k below 2, else draft k - 2, which pass k - 2 picked.
    // Row k's read is the target layer's picks plus tanh(gate) times its window over the block's own K/V, rows 0 to k; the target's head over row j + 1 gives draft j.
    void dfly2_correct(const DraftStep& s, const Step& x, size_t j) const {
        const size_t E = size_t(cfg_.n_embd), D = size_t(cfg_.head_dim), R = s.rows, A = s.ids + 1, n = x.rows, stages = cfg_.dfly2->layers.size(), T = pick_width();
        const size_t RD = size_t(cfg_.rope_dim), I = size_t(cfg_.indexer_head_dim);
        if (j >= (s.drafts ? std::min(s.drafts, s.ids) : s.ids)) return;
        const auto w = [&](Dfly2Role r) -> const Weight& { return s.w[dfly2_role(r)]; };
        const size_t H = w(corr_q).nout / D, HK = w(corr_k_blk).nout / D, S = w(corr_rel_bias).nin;
        if ((s.next.buffer != s.id.buffer || s.next.offset != s.id.offset + R)) throw std::logic_error("inference: DFly2's drafts must follow their anchors' ids");
        if (!s.indices || s.indices_size < std::max(n, A * H)) throw std::runtime_error("inference: the DFly2 draft's index scratch is too small");
        const Weight& table = s.w[token_embd];
        const size_t V = table.nout;
        const backend::Slice h = s.slot(block_h), e = s.slot(block_output), cat = s.slot(raw), sum = s.slot(mixed), gates = s.slot(block_gates);
        const backend::Slice sinks{gates.buffer, gates.offset + n * H}, rel{gates.buffer, gates.offset + 2 * n * H}, cat_e{cat.buffer, cat.offset + E};
        if (!j) s.b.rms_norm_rows(h, x.x, w(dfly2_norm).slice(), n, E, E, cfg_.rms_eps, x.runs);
        for (size_t i = 0; i < R; ++i)
            for (size_t k = 0; k < A; ++k) s.indices[i * A + k] = k < 2 || k > j + 1 ? uint32_t(i) : uint32_t((k - 1) * R + i);
        s.b.gather_rows(s.slot(prev_ids), s.id, 1, s.indices, n);
        s.b.embed_ids(e, table.operand(), E, V, s.slot(prev_ids), n);
        s.b.copy_rows(cat, 2 * E, h, E, n, E, false);
        s.b.copy_rows(cat_e, 2 * E, e, E, n, E, false);
        s.b.rms_norm_rows(cat, cat, w(corr_hidden_norm).slice(), n, E, 2 * E, cfg_.rms_eps);
        s.b.rms_norm_rows(cat_e, cat_e, w(corr_embed_norm).slice(), n, E, 2 * E, cfg_.rms_eps);
        // The block read's gate before its tanh: the projection plus the bias of the row's place, the bias moved to places x heads first.
        const Weight& gate = w(corr_block_gate);
        s.b.matmul(gate.operand(), cat, gates, gate.nin, gate.nout, n, x.runs, s.dtype);
        for (size_t k = 0; k < A; ++k)
            for (size_t q = 0; q < H; ++q) s.indices[k * H + q] = uint32_t(q * S + k);
        s.b.gather_rows(sinks, w(corr_gate_bias).slice(), 1, s.indices, A * H);
        s.b.add_bias(gates, sinks, R, A * H);
        std::fill(s.indices, s.indices + n, 0u);
        s.b.gather_rows(sinks, w(corr_block_sinks).slice(), H, s.indices, n);
        // The place bias as AttentionTerms: rank H, each head's one-hot row picking its own row of block_rel_bias.
        static thread_local std::vector<float> onehot;
        onehot.assign(backend::size_mul(n, H * H), 0.0f);
        for (size_t r = 0; r < n; ++r)
            for (size_t q = 0; q < H; ++q) onehot[(r * H + q) * H + q] = 1.0f;
        s.b.write(*rel.buffer, rel.offset * sizeof(float), onehot.data(), onehot.size() * sizeof(float));
        // Query, block keys and block values, the keys written over the block's places in the last stage's target layer, whose read of the block is over.
        const backend::CSlice cos{s.tables[0].get(), 0}, sin{s.tables[1].get(), 0};
        s.b.matmul_group({blocks::projection(w(corr_q), s.slot(hc_normed)), blocks::projection(w(corr_k_blk), s.slot(conv)),
                          blocks::projection(w(corr_v_blk), s.slot(hc_gates))}, cat, 2 * E, n, x.runs, s.dtype);
        s.b.norm_rope_partial(s.slot(ple_normed), s.slot(hc_normed), n, H * D, D, H, D, RD, w(corr_q_norm).slice(), cfg_.rms_eps, cos, sin, x.pos, backend::RopeForm{}, x.streams);
        s.b.norm_rope_partial(s.slot(conv), s.slot(conv), n, HK * D, D, HK, D, RD, w(corr_k_blk_norm).slice(), cfg_.rms_eps, cos, sin, x.pos, backend::RopeForm{}, x.streams);
        static thread_local std::vector<float> zeros;
        zeros.assign(backend::size_mul(n, I), 0.0f);
        const backend::Slice aux = s.slot(index_key);
        s.b.write(*aux.buffer, aux.offset * sizeof(float), zeros.data(), zeros.size() * sizeof(float));
        s.b.kv_write(x.kv_layer, s.views, s.n_views, s.slot(conv), s.slot(hc_gates), aux);
        // h + the SwiGLU delta, before the block read takes cat's slot.
        Step y = x;
        y.x = sum;
        s.b.copy(*sum.buffer, sum.offset * sizeof(float), *h.buffer, h.offset * sizeof(float), n * E * sizeof(float));
        blocks::swiglu(y, w(corr_ffn_gate), w(corr_ffn_up), w(corr_ffn_down), cat, s.slot(conv), s.slot(hc_normed), s.slot(hc_gates));
        // The target read over the last stage's picks, then each row's window over the block's rows up to its own.
        static thread_local std::vector<backend::KVView> picks, windows;
        picks.clear();
        windows.clear();
        for (size_t i = 0; i < R; ++i) {
            backend::KVView v = s.views[i];
            const size_t hist = v.length;
            v.length += v.nq - 1;
            v.nq = 1;
            v.causal = true;
            picks.insert(picks.end(), A, v);
            for (size_t k = 0; k < A; ++k) {
                v.length = hist + k;
                v.window = k + 1;
                windows.push_back(v);
            }
        }
        const backend::Slice target = s.slot(conv), block = cat;
        s.b.sparse_attention(s.slot(ple_normed), x.kv_layer, picks.data(), picks.size(), x.plane(pair_planes, stages - 1, T), T, target, int(H), int(HK), int(D));
        const backend::AttentionTerms terms{rel, w(corr_rel_bias).slice(), H, S, sinks};
        s.b.attention(s.slot(ple_normed), x.kv_layer, windows.data(), windows.size(), block, int(H), int(HK), int(D), &terms);
        s.b.tanh_gate_add(target, target, block, gates, n, H, D, H);
        blocks::join(y, w(corr_output), target);
        // The target's head over row j + 1 of each sequence.
        for (size_t i = 0; i < R; ++i) s.indices[i] = uint32_t(i * A + j + 1);
        s.b.gather_rows(s.slot(hc_normed), sum, E, s.indices, R);
        const backend::RowRun lead{R, 1};
        const Weight& head = s.w[output];
        const backend::Slice logits{s.logits.buffer, s.logits.offset + j * R * V};
        s.b.matmul_logits(head.operand(), s.slot(hc_normed), logits, E, V, R, {&lead, 1}, s.dtype);
        s.b.argmax_rows({s.next.buffer, s.next.offset + j * R}, logits, R, V, j ? backend::CSlice{s.next.buffer, s.next.offset + (j - 1) * R} : s.id);
    }

    // The block's rows (tools/qwen4exp_dfly2_reference.py): the anchor's is E(anchor) + gate * eh_proj([enorm(E(anchor)); hnorm(h)]), h the target's normed row before it, the others mask_embd.
    // Each row also takes its sequence's carried picks of every paired layer into the stages' planes.
    void dfly2_fuse(const DraftStep& s, const Step& x) const {
        const size_t E = size_t(cfg_.n_embd), R = s.rows, A = s.ids + 1, n = x.rows, stages = cfg_.dfly2->layers.size(), T = pick_width();
        const size_t residual = size_t(cfg_.hc_count) * E, carried = residual + stages * T;
        if (!s.prev_rows || !s.prev.buffer) throw std::logic_error("inference: DFly2's fusion reads its sequences' carried rows");
        if (!s.indices || s.indices_size < std::max(n, 2 * R)) throw std::runtime_error("inference: the DFly2 draft's index scratch is too small");
        const Weight& table = s.w[token_embd];
        const size_t V = table.nout;
        const auto w = [&](Dfly2Role r) -> const Weight& { return s.w[dfly2_role(r)]; };
        const backend::Slice staged = s.slot(raw), cat = s.slot(mixed), fused = s.slot(block_output);
        s.b.embed_ids(staged, table.operand(), E, V, s.id, R);
        for (size_t i = 0; i < R; ++i) {
            const size_t from = s.prev.offset + size_t(s.prev_rows[i]) * carried;
            s.b.copy(*staged.buffer, (staged.offset + (R + i) * E) * sizeof(float), *s.prev.buffer, from * sizeof(float), E * sizeof(float));
            for (size_t st = 0; st < stages; ++st) {
                const backend::Slice plane = x.plane(pair_planes, st, T);
                for (size_t k = 0; k < A; ++k)
                    s.b.copy(*plane.buffer, (plane.offset + (i * A + k) * T) * sizeof(float), *s.prev.buffer, (from + residual + st * T) * sizeof(float), T * sizeof(float));
            }
        }
        for (size_t i = 0; i < R; ++i) s.indices[2 * i] = uint32_t(i), s.indices[2 * i + 1] = uint32_t(R + i);
        s.b.gather_rows(cat, staged, E, s.indices, 2 * R);
        const backend::Slice side{cat.buffer, cat.offset + E};
        s.b.rms_norm_rows(cat, cat, w(fusion_enorm).slice(), R, E, 2 * E, cfg_.rms_eps);
        s.b.rms_norm_rows(side, side, w(fusion_hnorm).slice(), R, E, 2 * E, cfg_.rms_eps);
        const backend::RowRun lead{R, 1};
        const Weight& proj = w(fusion_proj);
        s.b.matmul(proj.operand(), cat, fused, proj.nin, proj.nout, R, {&lead, 1}, s.dtype);
        // The gate scales the projection over the zero table, and the anchor's embedding gains it.
        s.b.add_bias(fused, {s.tables[2].get(), 0}, R, E, w(fusion_gate).slice());
        s.b.add(staged, fused, R * E);
        const backend::CSlice mask = w(mask_embd).slice();
        s.b.copy(*staged.buffer, (staged.offset + R * E) * sizeof(float), *mask.buffer, mask.offset * sizeof(float), E * sizeof(float));
        for (size_t q = 0; q < n; ++q) s.indices[q] = q % A ? uint32_t(R) : uint32_t(q / A);
        s.b.gather_rows(x.x, staged, E, s.indices, n);
    }

    // Stage st's attention: its K/V joins its target layer's, and every block row reads the sequence's carried picks and the whole block, through a causal view of its own ending at the block's last row.
    void dfly2_stage_attention(const Step& s, size_t st) const {
        dfly2_stage_kv(s, st);
        const Weight* w = s.w + stage_role(st, 0);
        const size_t D = size_t(cfg_.head_dim), H = w[attn_q].nout / (2 * D), HK = w[attn_k].nout / D, T = pick_width(), R = s.n_views, A = s.rows / R, I = T + A;
        const backend::Slice ids = s.slot(block_ids), plane = s.plane(pair_planes, st, T), qraw = s.slot(raw);
        static thread_local std::vector<backend::KVView> rows;
        const size_t count = backend::size_mul(s.rows, I);
        require_indices(s, count);
        uint32_t* places = s.indices;
        std::fill(places, places + count, UINT32_MAX);
        rows.clear();
        for (size_t i = 0; i < R; ++i) {
            backend::KVView v = s.views[i];
            for (size_t k = 0; k < A; ++k)
                for (size_t j = 0; j < A; ++j) places[(i * A + k) * I + T + j] = uint32_t(v.length + j);
            v.length += v.nq - 1;
            v.nq = 1;
            v.causal = true;
            rows.insert(rows.end(), A, v);
        }
        s.b.write(*ids.buffer, ids.offset * sizeof(float), places, count * sizeof(uint32_t));
        s.b.copy_rows(ids, I, plane, T, s.rows, T, false);
        s.b.sparse_attention(s.slot(hc_normed), s.kv_layer, rows.data(), rows.size(), ids, I, s.slot(conv), int(H), int(HK), int(D));
        s.b.sigmoid_mul(s.slot(conv), s.slot(conv), {qraw.buffer, qraw.offset + D}, s.rows, H, D, 2 * H * D, 2 * D, s.runs);
        blocks::join(s, w[attn_output], s.slot(conv));
    }

    // Stage st's SwiGLU over its normed rows, added to the block's residual.
    void dfly2_stage_ffn(const Step& s, size_t st) const {
        const Weight* w = s.w + stage_role(st, 0);
        const size_t E = size_t(cfg_.n_embd);
        s.b.rms_norm_rows(s.slot(mixed), s.x, w[ffn_norm].slice(), s.rows, E, E, cfg_.rms_eps, s.runs);
        blocks::swiglu(s, w[ffn_gate], w[ffn_up], w[ffn_down], s.slot(mixed), s.slot(conv), s.slot(hc_normed), s.slot(hc_gates));
    }

    // Stage st's K/V of the block's rows into its target layer's KV, after the rows' own; the index keys written beside them are zero, as no read of the block's rows uses them.
    void dfly2_stage_kv(const Step& s, size_t st) const {
        const Weight* w = s.w + stage_role(st, 0);
        const size_t E = size_t(cfg_.n_embd), D = size_t(cfg_.head_dim), H = w[attn_q].nout / (2 * D), HK = w[attn_k].nout / D, I = size_t(cfg_.indexer_head_dim);
        const size_t RD = size_t(cfg_.rope_dim);
        const backend::CSlice cos{s.tables[0].get(), 0}, sin{s.tables[1].get(), 0};
        s.b.rms_norm_rows(s.slot(mixed), s.x, w[attn_norm].slice(), s.rows, E, E, cfg_.rms_eps, s.runs);
        s.b.matmul_group({blocks::projection(w[attn_q], s.slot(raw)), blocks::projection(w[attn_k], s.slot(conv)),
                          blocks::projection(w[attn_v], s.slot(hc_gates))}, s.slot(mixed), E, s.rows, s.runs, s.dtype);
        s.b.norm_rope_partial(s.slot(hc_normed), s.slot(raw), s.rows, 2 * H * D, 2 * D, H, D, RD,
                              w[attn_q_norm].slice(), cfg_.rms_eps, cos, sin, s.pos, backend::RopeForm{}, s.streams);
        s.b.norm_rope_partial(s.slot(conv), s.slot(conv), s.rows, HK * D, D, HK, D, RD,
                              w[attn_k_norm].slice(), cfg_.rms_eps, cos, sin, s.pos, backend::RopeForm{}, s.streams);
        static thread_local std::vector<float> zeros;
        zeros.assign(backend::size_mul(s.rows, I), 0.0f);
        const backend::Slice aux = s.slot(index_key);
        s.b.write(*aux.buffer, aux.offset * sizeof(float), zeros.data(), zeros.size() * sizeof(float));
        s.b.kv_write(s.kv_layer, s.views, s.n_views, s.slot(conv), s.slot(hc_gates), aux);
    }

    // A DFlash tap (docs/src/model-arch-qwen4exp.md): the attention-side mix of the streams entering a tap layer, which the layer's block reads and leaves, into its plane of the taps' slot.
    void tap(const Step& s) const {
        const int i = s.layer >= 0 && size_t(s.layer) < tap_of_.size() ? tap_of_[size_t(s.layer)] : -1;
        if (i < 0) return;
        const size_t E = size_t(cfg_.n_embd);
        const backend::Slice plane = s.plane(draft_slot(), size_t(i), E), row = s.slot(mixed);
        s.b.copy(*plane.buffer, plane.offset * sizeof(float), *row.buffer, row.offset * sizeof(float), s.rows * E * sizeof(float));
    }

    // The DFlash drafter over this model's roles and arena (dflash::Drafter): its roles after the target's, its slots after slot_widths', its rope after the fixed zero table.
    dflash::Drafter drafter() const { return {*cfg_.dflash, role_count, token_embd, output, dense_kind, draft_slot(), size_t(cfg_.n_embd), 3}; }

    // The drafter's plan; its taps' slot crosses with the residual from the first tap layer on (ModelPlan::Carried).
    void plan_dflash(const TensorIndex& tensors, ModelPlan& p) const {
        drafter().plan(tensors, p);
        p.carried.push_back({draft_slot(), cfg_.dflash->taps.front() + 1});
    }

    // Normalize the token once and each raw hidden stream separately, then project each [token; hidden] pair with one shared weight.
    void draft_input(const Step& s) const {
        const size_t E = size_t(cfg_.n_embd), H = size_t(cfg_.hc_count), R = E * H, n = s.rows;
        const backend::Slice prev = s.slot(hc_normed), embed_bc = s.slot(hc_gates), out = s.slot(ple_gated), embedding = s.slot(block_output);
        s.b.rms_norm_rows(embedding, embedding, s.w[nextn_enorm].slice(), n, E, E, cfg_.rms_eps, s.runs);
        s.b.group_rms_norm(prev, prev, s.w[nextn_hnorm].slice(), n, H, E, cfg_.rms_eps, s.runs);
        require_indices(s, n * H);
        for (size_t row = 0; row < n * H; ++row) s.indices[row] = uint32_t(row / H);
        s.b.gather_rows(embed_bc, embedding, E, s.indices, n * H);
        auto& runs = *s.scratch;
        runs.clear();
        for (size_t i = 0; i < s.runs.n; ++i) runs.push_back({s.runs.runs[i].end * H, s.runs.runs[i].extent});
        const backend::RowRuns streams{runs.data(), runs.size()};
        const Weight& projection = s.w[nextn_eh_proj];
        if (projection.nin == E) {
            const backend::Slice side = s.slot(conv);
            s.b.matmul(projection.operand(), embed_bc, out, E, E, n * H, streams, s.dtype);
            const Weight& hidden = s.w[nextn_fc_hidden];
            s.b.matmul(hidden.operand(), prev, side, E, E, n * H, streams, s.dtype);
            s.b.add(out, side, n * R);
        } else {
            const backend::Slice side = s.slot(draft_slot());
            s.b.copy_rows(side, 2 * E, embed_bc, E, n * H, E, false);
            s.b.copy_rows({side.buffer, side.offset + E}, 2 * E, prev, E, n * H, E, false);
            s.b.matmul(projection.operand(), side, out, 2 * E, E, n * H, streams, s.dtype);
        }
    }

    static MixScratch mix_scratch(const Step& s) { return {s.slot(hc_normed), s.slot(hc_low), s.slot(hc_gates)}; }
    static PleScratch ple_scratch(const Step& s) {
        return {s.slot(hc_normed), s.slot(block_output), s.slot(hc_gates), s.slot(ple_gated), s.slot(ple_normed)};
    }
    static void require_indices(const Step& s, size_t count) {
        if (count > s.indices_size || (count && !s.indices))
            throw std::runtime_error("inference: Qwen4Exp index scratch is too small");
    }

    void hyper_roles(LayerPlan& layer, const std::string& pre, Part part, uint16_t norm, uint16_t down,
                     uint16_t up, uint16_t injection, const std::string& stem, Stream stream) const {
        const uint64_t E = uint64_t(cfg_.n_embd), R = uint64_t(cfg_.hc_count) * E, L = uint64_t(cfg_.hc_low_rank);
        layer.roles.insert(layer.roles.end(), {
            {norm, part, RoleKind::norm, pre + stem + "_norm.weight", "", R, 1, 0, stream},
            {down, part, RoleKind::matrix, pre + stem + "_down.weight", "", R, L, 0, stream},
            {up, part, RoleKind::matrix, pre + stem + "_up.weight", "", L, R, 0, stream},
            {injection, part, RoleKind::matrix, pre + stem + "_inject.weight", "", R, uint64_t(cfg_.hc_count), 0, stream}});
        for (backend::Op op : {backend::Op::group_rms_norm, backend::Op::silu_scaled, backend::Op::mix_streams, backend::Op::inject_streams})
            layer.ops.push_back({part, op});
    }

    // A file may hold each pair below as one tensor, the first role's rows then the second's, which the two roles read as runs of it in place.
    static void merged_runs(LayerPlan& layer, const TensorIndex& tensors, const std::string& pre) {
        const struct { uint16_t first, second; const char* name; } pairs[] = {
            {attn_qkv, attn_gate, "attn_qkv_gate"}, {ssm_beta, ssm_alpha, "ssm_beta_alpha"},
            {hc_attn_down, hc_attn_inject, "hc_attn_down_inject"}, {hc_ffn_down, hc_ffn_inject, "hc_ffn_down_inject"}};
        for (const auto& pair : pairs) {
            const std::string name = pre + pair.name + ".weight";
            if (!tensors.find(name)) continue;
            infer::Role *first = nullptr, *second = nullptr;
            for (infer::Role& r : layer.roles) {
                if (r.id == pair.first) first = &r;
                if (r.id == pair.second) second = &r;
            }
            if (!first || !second) throw std::runtime_error("inference: unexpected merged tensor " + name);
            for (const infer::Role* r : {first, second})
                if (tensors.find(r->name)) throw std::runtime_error("inference: the file holds both " + name + " and " + r->name);
            first->name = second->name = name;
            second->first_row = first->out;
            first->tensor_rows = second->tensor_rows = first->out + second->out;
        }
    }

    void linear_roles(LayerPlan& layer, const std::string& pre) const {
        const uint64_t E = uint64_t(cfg_.n_embd), Hv = uint64_t(cfg_.v_heads), V = Hv * uint64_t(cfg_.v_dim);
        const uint64_t C = 2 * uint64_t(cfg_.k_heads) * uint64_t(cfg_.k_dim) + V;
        layer.cache = Cache::state;
        layer.roles.insert(layer.roles.end(), {
            {attn_qkv, Part::mixer, RoleKind::matrix, pre + "attn_qkv.weight", "", E, C},
            {attn_gate, Part::mixer, RoleKind::matrix, pre + "attn_gate.weight", "", E, V},
            {ssm_alpha, Part::mixer, RoleKind::matrix, pre + "ssm_alpha.weight", "", E, Hv},
            {ssm_beta, Part::mixer, RoleKind::matrix, pre + "ssm_beta.weight", "", E, Hv},
            {ssm_conv1d, Part::mixer, RoleKind::table, pre + "ssm_conv1d.weight", "", backend::kConvTaps, C},
            {ssm_a, Part::mixer, RoleKind::norm, pre + "ssm_a", "", Hv},
            {ssm_dt, Part::mixer, RoleKind::norm, pre + "ssm_dt.bias", "", Hv},
            {ssm_norm, Part::mixer, RoleKind::norm, pre + "ssm_norm.weight", "", uint64_t(cfg_.v_dim)},
            {ssm_out, Part::mixer, RoleKind::matrix, pre + "ssm_out.weight", "", V, E}});
        for (backend::Op op : {backend::Op::causal_conv_silu, backend::Op::gated_delta_rule, backend::Op::gated_rms_norm})
            layer.ops.push_back({Part::mixer, op});
        layer.saved = {{raw, size_t(C)}, {alpha_beta, size_t(Hv)}, {alpha_beta, size_t(Hv), 1}};
        layer.recur_writes = {conv, hc_normed};
        layer.recur_phases = 2;
        const uint64_t Hk = uint64_t(cfg_.k_heads), tiles = Hv / Hk;
        const ShardSection k{Hk, uint64_t(cfg_.k_dim), 1, "K heads"};
        const ShardSection v{Hk, uint64_t(cfg_.v_dim), tiles, "V heads of each tile"};
        const ShardSection one{Hk, 1, tiles, "V heads of each tile"};
        blocks::shard(layer.roles, attn_qkv, Axis::rows, {k, k, v});
        blocks::shard(layer.roles, ssm_conv1d, Axis::rows, {k, k, v});
        blocks::shard(layer.roles, attn_gate, Axis::rows, {v});
        blocks::shard(layer.roles, ssm_alpha, Axis::rows, {one});
        blocks::shard(layer.roles, ssm_beta, Axis::rows, {one});
        blocks::shard(layer.roles, ssm_a, Axis::columns, {one});
        blocks::shard(layer.roles, ssm_dt, Axis::columns, {one});
        blocks::shard(layer.roles, ssm_out, Axis::columns, {v});
    }

    void ple_roles(LayerPlan& layer, const TensorIndex& tensors, const std::string& pre) const {
        const uint64_t E = uint64_t(cfg_.n_embd), R = uint64_t(cfg_.hc_count) * E, D = uint64_t(cfg_.ple_embedding_dim);
        const TensorView& table = tensors.view(tensors.at("per_layer_token_embd.weight"));
        if (table.shape.size() < 2 || !table.shape[1] || table.shape[1] > uint64_t(std::numeric_limits<int32_t>::max()))
            throw std::runtime_error("inference: invalid PLE table row count");
        for (size_t h = 0; h < cfg_.ple_hash.head_offsets.size(); ++h)
            if (cfg_.ple_hash.head_offsets[h] + cfg_.ple_hash.head_vocab_sizes[h] > table.shape[1])
                throw std::runtime_error("inference: PLE head range exceeds the embedding table");
        layer.roles.insert(layer.roles.end(), {
            {ple_table, Part::mixer, RoleKind::gather, "per_layer_token_embd.weight", "", uint64_t(cfg_.ple_embedding_length), table.shape[1]},
            {ple_key, Part::mixer, RoleKind::matrix, pre + "ple_key.weight", "", D, R},
            {ple_value, Part::mixer, RoleKind::matrix, pre + "ple_value.weight", "", D, E},
            {ple_norm_key, Part::mixer, RoleKind::norm, pre + "ple_norm_key.weight", "", R},
            {ple_norm_query, Part::mixer, RoleKind::norm, pre + "ple_norm_query.weight", "", R},
            {ple_norm_conv, Part::mixer, RoleKind::norm, pre + "ple_norm_conv.weight", "", R},
            {ple_conv, Part::mixer, RoleKind::table, pre + "ple_conv1d.weight", "", uint64_t(cfg_.ple_conv_kernel), R}});
        layer.ops.push_back({Part::mixer, backend::Op::signed_sqrt_gate});
        layer.ops.push_back({Part::mixer, backend::Op::depthwise_conv});
        layer.state_tail = backend::size_mul(backend::size_mul(size_t(cfg_.ple_conv_kernel - 1), size_t(cfg_.ple_hash.ngram_size)), size_t(R));
        layer.token_history = size_t(cfg_.ple_hash.ngram_size - 1);
        layer.token_padding = uint32_t(cfg_.ple_hash.fill_id);
        layer.lookup = Lookup{ple_table, cfg_.ple_hash.head_offsets.size()};
        layer.saved.insert(layer.saved.end(), {{ple_normed, size_t(R), 0, true}, {ple_gated, size_t(R), 0, true}});
        layer.recur_writes.push_back(hc_normed);
    }

    // A QSA layer, whose index keys and the pooled rows of their groups of `compression` the KV's auxiliary blocks keep; 0 is the MTP block's dense attention.
    void qsa_roles(LayerPlan& layer, const std::string& pre, size_t compression) const {
        const bool sparse = compression != 0;
        const uint64_t E = uint64_t(cfg_.n_embd), D = uint64_t(cfg_.head_dim), Q = uint64_t(cfg_.n_head) * D;
        const uint64_t KV = uint64_t(cfg_.n_head_kv) * D, I = uint64_t(cfg_.indexer_head_dim), IQ = uint64_t(cfg_.indexer_n_heads) * I;
        layer.cache = Cache::kv;
        layer.kv_aux = sparse ? size_t(I) : 0;
        layer.kv_pool = compression;
        layer.kv_pool_width = layer.kv_aux;
        layer.roles.insert(layer.roles.end(), {
            {attn_q, Part::mixer, RoleKind::matrix, pre + "attn_q.weight", "", E, 2 * Q},
            {attn_k, Part::mixer, RoleKind::matrix, pre + "attn_k.weight", "", E, KV},
            {attn_v, Part::mixer, RoleKind::matrix, pre + "attn_v.weight", "", E, KV},
            {attn_q_norm, Part::mixer, RoleKind::norm, pre + "attn_q_norm.weight", "", D},
            {attn_k_norm, Part::mixer, RoleKind::norm, pre + "attn_k_norm.weight", "", D},
            {attn_output, Part::mixer, RoleKind::matrix, pre + "attn_output.weight", "", Q, E}});
        for (backend::Op op : {backend::Op::norm_rope_partial, backend::Op::sigmoid_mul})
            layer.ops.push_back({Part::mixer, op});
        if (sparse) {
            layer.roles.insert(layer.roles.end(), {
            {index_q, Part::mixer, RoleKind::matrix, pre + "indexer.q_proj.weight", "", E, IQ},
            {index_k, Part::mixer, RoleKind::matrix, pre + "indexer.k_proj.weight", "", E, I},
            {index_q_norm, Part::mixer, RoleKind::norm, pre + "indexer.q_norm.weight", "", I},
            {index_k_norm, Part::mixer, RoleKind::norm, pre + "indexer.k_norm.weight", "", I}});
            for (backend::Op op : {backend::Op::select_kv, backend::Op::sparse_attention})
                layer.ops.push_back({Part::mixer, op});
        }
        const ShardSection heads{uint64_t(cfg_.n_head), 2 * D, 1, "heads"};
        const ShardSection kv{uint64_t(cfg_.n_head_kv), D, 1, "KV heads", true};
        blocks::shard(layer.roles, attn_q, Axis::rows, {heads});
        blocks::shard(layer.roles, attn_k, Axis::rows, {kv});
        blocks::shard(layer.roles, attn_v, Axis::rows, {kv});
        blocks::shard(layer.roles, attn_output, Axis::columns, {{uint64_t(cfg_.n_head), D, 1, "heads"}});
    }

    // A layer's feed-forward roles: the dense SwiGLU on qwen4, else the router, expert stacks and shared expert.
    void ffn_roles(LayerPlan& layer, const TensorIndex& tensors, const std::string& pre) const {
        if (!cfg_.n_ff) return expert_roles(layer, tensors, pre);
        const uint64_t E = uint64_t(cfg_.n_embd), F = uint64_t(cfg_.n_ff);
        layer.roles.insert(layer.roles.end(), {
            {ffn_gate, Part::ffn, RoleKind::matrix, pre + "ffn_gate.weight", "", E, F},
            {ffn_up, Part::ffn, RoleKind::matrix, pre + "ffn_up.weight", "", E, F},
            {ffn_down, Part::ffn, RoleKind::matrix, pre + "ffn_down.weight", "", F, E}});
        blocks::shard_swiglu(layer.roles, ffn_gate, ffn_up, ffn_down, F);
    }

    void expert_roles(LayerPlan& layer, const TensorIndex& tensors, const std::string& pre) const {
        const uint64_t E = uint64_t(cfg_.n_embd), X = uint64_t(cfg_.n_expert), F = uint64_t(cfg_.n_ff_exp), S = uint64_t(cfg_.n_ff_shexp);
        layer.routed = true;
        layer.roles.insert(layer.roles.end(), {
            {ffn_gate_inp, Part::ffn, RoleKind::matrix, pre + "ffn_gate_inp.weight", "", E, X, 0, Stream::copy},
            {ffn_gate_exps, Part::ffn, RoleKind::experts, pre + "ffn_gate_exps.weight", "", E, F, X, Stream::window},
            {ffn_up_exps, Part::ffn, RoleKind::experts, pre + "ffn_up_exps.weight", "", E, F, X, Stream::window},
            {ffn_down_exps, Part::ffn, RoleKind::experts, pre + "ffn_down_exps.weight", "", F, E, X, Stream::window},
            {ffn_gate_inp_shexp, Part::ffn, RoleKind::matrix, pre + "ffn_gate_inp_shexp.weight", "", E, 1, 0, Stream::copy},
            {ffn_gate_shexp, Part::ffn, RoleKind::matrix, pre + "ffn_gate_shexp.weight", "", E, S, 0, Stream::copy},
            {ffn_up_shexp, Part::ffn, RoleKind::matrix, pre + "ffn_up_shexp.weight", "", E, S, 0, Stream::copy},
            {ffn_down_shexp, Part::ffn, RoleKind::matrix, pre + "ffn_down_shexp.weight", "", S, E, 0, Stream::copy}});
        layer.ops.push_back({Part::ffn, backend::Op::sigmoid_mul});
        blocks::routed_ops(layer, tensors, ffn_gate_exps, ffn_up_exps);
        blocks::shard_experts(layer.roles, tensors, ffn_gate_exps, ffn_up_exps, ffn_down_exps, F, X);
        blocks::shard_experts(layer.roles, tensors, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp, S, 1);
    }

    void apply_ple(const Step& s) const {
        const size_t heads = cfg_.ple_hash.head_offsets.size(), count = backend::size_mul(s.rows, heads);
        const Weight* w = s.w;
        const Weight& table = w[ple_table];
        if (s.lookup) {
            if (!s.lookup->data.buffer || !s.lookup->rows || (count && !s.lookup->ids))
                throw std::runtime_error("inference: Qwen4Exp prepared lookup is incomplete");
            s.b.embed(s.slot(ple_embeddings), s.lookup->operand(table.operand()), table.nin, s.lookup->rows, s.lookup->ids, count);
        } else {
            lookup_ids(s);
            s.b.embed(s.slot(ple_embeddings), table.operand(), table.nin, table.nout, s.indices, count);
        }
        ple(cfg_, s, {w[ple_key], w[ple_value], w[ple_norm_key], w[ple_norm_query], w[ple_norm_conv], w[ple_conv]},
            s.slot(ple_embeddings), s.slot(hc_normed), ple_scratch(s));
        s.b.add(s.x, s.slot(hc_normed), s.rows * size_t(cfg_.hc_count) * size_t(cfg_.n_embd));
    }

    void linear_attention(const Step& s) const {
        const Weight* w = s.w;
        const size_t E = size_t(cfg_.n_embd), Hv = w[ssm_alpha].nout;
        const backend::Slice alpha = s.plane(alpha_beta, 0, Hv), beta = s.plane(alpha_beta, 1, Hv);
        // PLE has already updated its separate tail, so the step runs only the GDN's conv and not that one twice in a forward.
        const backend::DeltaStep d{blocks::projection(w[attn_qkv], s.slot(raw)), blocks::projection(w[attn_gate], s.slot(hc_gates)), blocks::projection(w[ssm_alpha], alpha),
                                   blocks::projection(w[ssm_beta], beta), w[ssm_conv1d].slice(), w[ssm_a].slice(), w[ssm_dt].slice(), w[ssm_norm].slice(), s.slot(conv),
                                   s.slot(hc_normed), cfg_.rms_eps, cfg_.gate};
        s.b.delta_step(d, s.slot(mixed), E, s.rows, s.state_layer, s.states, s.n_views, s.runs, s.dtype);
        s.b.matmul(w[ssm_out].operand(), s.slot(hc_normed), s.x, w[ssm_out].nin, E, s.rows, s.runs, s.dtype);
    }

    // Context rows need only the projections that the next draft reads from its cache.
    void attention_cache(const Step& s) const {
        const Weight* w = s.w;
        const size_t E = size_t(cfg_.n_embd), D = size_t(cfg_.head_dim), HK = w[attn_k].nout / D;
        s.b.matmul_group({blocks::projection(w[attn_k], s.slot(conv)), blocks::projection(w[attn_v], s.slot(hc_gates))},
                         s.slot(mixed), E, s.rows, s.runs, s.dtype);
        const backend::CSlice cos{s.tables[0].get(), 0}, sin{s.tables[1].get(), 0};
        s.b.norm_rope_partial(s.slot(conv), s.slot(conv), s.rows, HK * D, D, HK, D, size_t(cfg_.rope_dim),
                              w[attn_k_norm].slice(), cfg_.rms_eps, cos, sin, s.pos, backend::RopeForm{}, s.streams);
        backend::CSlice auxiliary;
        if (s.kind == mtp_qsa_kind) {
            s.b.matmul(w[index_k].operand(), s.slot(mixed), s.slot(index_key), E, size_t(cfg_.indexer_head_dim), s.rows, s.runs, s.dtype);
            auxiliary = s.slot(index_key);
        }
        s.b.kv_write(s.kv_layer, s.views, s.n_views, s.slot(conv), s.slot(hc_gates), auxiliary);
        // The groups these rows complete get their pooled rows now, as a selection pools its own rows' groups, so the chain's selections read every complete group.
        if (s.kind == mtp_qsa_kind) {
            const size_t I = size_t(cfg_.indexer_head_dim), IH = size_t(cfg_.indexer_n_heads);
            const backend::Backend::IndexArgs args{IH, I, size_t(cfg_.rope_dim), size_t(cfg_.nextn_compress_ratio), size_t(cfg_.indexer_budget), cfg_.rms_eps};
            s.b.pool_kv(s.kv_layer, s.views, s.n_views, args, w[index_k_norm].slice(), cos, sin, s.group_pos);
        }
    }

    void sparse_attention(const Step& s) const {
        const Weight* w = s.w;
        const size_t E = size_t(cfg_.n_embd), D = size_t(cfg_.head_dim), H = w[attn_q].nout / (2 * D), HK = w[attn_k].nout / D;
        const size_t I = size_t(cfg_.indexer_head_dim), IH = size_t(cfg_.indexer_n_heads), R = size_t(cfg_.rope_dim);
        const backend::CSlice cos{s.tables[0].get(), 0}, sin{s.tables[1].get(), 0};
        const size_t compression = s.kind == mtp_qsa_kind ? size_t(cfg_.nextn_compress_ratio) : size_t(cfg_.indexer_compress_ratio);
        const backend::Backend::IndexArgs args{IH, I, R, compression, size_t(cfg_.indexer_budget), cfg_.rms_eps};
        // Where every row sees at most args.whole() positions, each takes all of them (IndexArgs::whole), so the selection reads no query and none is projected.
        bool every = true;
        for (size_t v = 0; v < s.n_views; ++v) every = every && s.views[v].length + s.views[v].nq <= args.whole() + s.views[v].first;
        // The input products read the mixed rows and write slots of their own (Backend::unordered).
        s.b.unordered(true);
        s.b.matmul_group({blocks::projection(w[attn_q], s.slot(raw)), blocks::projection(w[attn_k], s.slot(conv)),
                          blocks::projection(w[attn_v], s.slot(hc_gates))}, s.slot(mixed), E, s.rows, s.runs, s.dtype);
        if (s.kind != dense_kind && every)
            s.b.matmul_group({blocks::projection(w[index_k], s.slot(index_key))}, s.slot(mixed), E, s.rows, s.runs, s.dtype);
        else if (s.kind != dense_kind)
            s.b.matmul_group({blocks::projection(w[index_q], s.slot(index_query)),
                              blocks::projection(w[index_k], s.slot(index_key))}, s.slot(mixed), E, s.rows, s.runs, s.dtype);
        s.b.unordered(false);
        const backend::Slice qraw = s.slot(raw);
        const backend::CSlice gate{qraw.buffer, qraw.offset + D};
        if (s.kind == dense_kind) {
            s.b.norm_rope_partial(s.slot(hc_normed), s.slot(raw), s.rows, 2 * H * D, 2 * D, H, D, R,
                                  w[attn_q_norm].slice(), cfg_.rms_eps, cos, sin, s.pos, backend::RopeForm{}, s.streams);
            s.b.norm_rope_partial(s.slot(conv), s.slot(conv), s.rows, HK * D, D, HK, D, R,
                                  w[attn_k_norm].slice(), cfg_.rms_eps, cos, sin, s.pos, backend::RopeForm{}, s.streams);
            s.b.kv_write(s.kv_layer, s.views, s.n_views, s.slot(conv), s.slot(hc_gates));
            s.b.gated_attention(s.slot(hc_normed), s.kv_layer, s.views, s.n_views, s.slot(conv), int(H), int(HK), int(D), {gate, s.rows, 2 * H * D, 2 * D, s.runs});
        } else {
            const backend::Backend::NormRopeKvAux prep{
                s.slot(hc_normed), s.slot(raw), 2 * H * D, 2 * D, H, D, w[attn_q_norm].slice(),
                s.slot(conv), s.slot(hc_gates), HK, w[attn_k_norm].slice(),
                every ? backend::Slice{} : s.slot(index_query), every ? size_t(0) : IH, I, every ? backend::CSlice{} : w[index_q_norm].slice(),
                s.slot(index_key), R, cfg_.rms_eps, cos, sin, s.pos, s.streams};
            s.b.norm_rope_kv_aux(prep, s.rows, s.kv_layer, s.views, s.n_views);
            s.b.select_kv(s.slot(index_query), s.kv_layer, s.views, s.n_views, s.slot(selected), args, w[index_k_norm].slice(), cos, sin, s.group_pos);
            const size_t stride = size_t(cfg_.indexer_budget) + compression - 1;
            s.b.gated_sparse_attention(s.slot(hc_normed), s.kv_layer, s.views, s.n_views, s.slot(selected), stride, s.slot(conv), int(H), int(HK), int(D),
                                       {gate, s.rows, 2 * H * D, 2 * D, s.runs}, 1, 1, args.whole());
        }
        s.b.matmul(w[attn_output].operand(), s.slot(conv), s.x, H * D, E, s.rows, s.runs, s.dtype);
    }
};

// The keys of a Qwen4 directory's text_config no single value gives (hf::Table::derive): the layers and their kinds, the rotary keys, the gate's activation, the experts' norm and the PLE keys.
inline void hf_derive(const jmini::Value& c, hf::Meta& kv, const std::string& p) {
    using hf::whole;
    const auto put = [&](const std::string& key, uint32_t vtype, uint64_t value) {
        gguf::MetaValue v;
        v.vtype = vtype;
        v.u = value;
        v.i = int64_t(value);
        v.b = value != 0;
        kv.emplace_back(p + key, v);
    };
    const auto list = [&](const std::string& key, uint32_t vtype, const std::vector<uint64_t>& values) {
        gguf::MetaValue a;
        a.vtype = gguf::V_ARRAY;
        a.u = vtype;
        for (uint64_t value : values) {
            gguf::MetaValue v;
            v.vtype = vtype;
            v.u = value;
            v.i = int64_t(value);
            v.b = value != 0;
            a.arr.push_back(v);
        }
        kv.emplace_back(p + key, a);
    };
    const uint64_t layers = whole(c.get("num_hidden_layers"), "num_hidden_layers");
    if (!layers) throw std::runtime_error("config.json num_hidden_layers is 0");
    put("block_count", gguf::V_UINT32, layers);
    put("ssm.inner_size", gguf::V_UINT32, whole(c.get("linear_value_head_dim"), "linear_value_head_dim") * whole(c.get("linear_num_value_heads"), "linear_num_value_heads"));
    const jmini::Value* kinds = c.get("layer_types");
    if (!kinds || !kinds->isArray() || kinds->arr.size() != layers) throw std::runtime_error("config.json layer_types does not give every layer");
    const uint64_t ratio = whole(c.get("indexer_compress_ratio"), "indexer_compress_ratio");
    std::vector<uint64_t> recurrent, ratios;
    // The release names an indexed layer full_attention, which HF's config reads as indexed_attention.
    for (const jmini::Value& kind : kinds->arr) {
        const bool linear = kind.isString() && kind.str == "linear_attention";
        if (!linear && !(kind.isString() && (kind.str == "indexed_attention" || kind.str == "full_attention")))
            throw std::runtime_error("config.json layer_types holds a kind other than linear_attention, indexed_attention and full_attention");
        recurrent.push_back(linear);
        ratios.push_back(linear ? 0 : ratio);
    }
    list("attention.recurrent_layers", gguf::V_BOOL, recurrent);
    list("attention.compress_ratios", gguf::V_INT32, ratios);
    hf::interleaved_rope(c, kv, p);
    gguf::MetaValue gate;
    gate.vtype = gguf::V_STRING;
    gate.s = "sigmoid";
    kv.emplace_back(p + "ssm.output_gate_activation", gate);
    if (const jmini::Value* norm = c.get("norm_topk_prob")) {
        if (norm->t != jmini::Value::T::Bool) throw std::runtime_error("config.json norm_topk_prob is not true or false");
        put("expert_weights_norm", gguf::V_BOOL, norm->b);
    }
    // The PLE layer, one at most since the GGUF holds one table, and its keys.
    const jmini::Value* ple = c.get("ple_layer_ids");
    if (!ple || !ple->isArray()) throw std::runtime_error("config.json ple_layer_ids is not an array");
    if (ple->arr.empty()) return;
    if (ple->arr.size() != 1) throw std::runtime_error("config.json ple_layer_ids names more than one layer, and llmx reads one PLE table");
    const uint64_t one_based = whole(&ple->arr[0], "ple_layer_ids");
    if (!one_based || one_based > layers) throw std::runtime_error("config.json ple_layer_ids names no layer");
    list("ple.layers", gguf::V_UINT32, {one_based - 1});
    const uint64_t ngram = whole(c.get("ngram_size"), "ngram_size"), per_ngram = whole(c.get("heads_per_ngram"), "heads_per_ngram");
    const uint64_t heads = (ngram ? ngram - 1 : 0) * per_ngram, width = whole(c.get("ple_embed_dim"), "ple_embed_dim");
    if (!heads || width % heads) throw std::runtime_error("config.json ple_embed_dim does not split over the PLE heads");
    put("ple.ngram_size", gguf::V_UINT32, ngram);
    put("ple.heads_per_ngram", gguf::V_UINT32, per_ngram);
    put("ple.conv_kernel", gguf::V_UINT32, whole(c.get("ple_conv_kernel_size"), "ple_conv_kernel_size"));
    put("ple.eos_token_id", gguf::V_UINT32, whole(c.get("eos_token_id"), "eos_token_id"));
    put("embedding_length_per_layer_input", gguf::V_UINT32, width / heads);
    // HF's hash constants of the PLE layer at index 0 of ple_layer_ids (modeling_qwen4_moe.py): odd multipliers from splitmix64 over the seed, and each head's table rows the next primes from the base.
    const auto splitmix64 = [](uint64_t v) {
        v += 0x9E3779B97F4A7C15ull;
        v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
        v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
        return v ^ (v >> 31);
    };
    const jmini::Value* seed_key = c.get("seed");
    const uint64_t seed = seed_key ? whole(seed_key, "seed") : 1234, vocab = whole(c.get("vocab_size"), "vocab_size");
    const uint64_t half = std::max<uint64_t>(1, uint64_t(std::numeric_limits<int64_t>::max()) / std::max<uint64_t>(vocab, 1) / 2);
    std::vector<uint64_t> multipliers, offsets, sizes;
    for (uint64_t i = 0; i < ngram; ++i) multipliers.push_back(2 * (splitmix64(seed + 0x9E3779B97F4A7C15ull * (i + 1)) % half) + 1);
    for (uint64_t candidate = whole(c.get("ngram_vocab_size_base"), "ngram_vocab_size_base"), offset = 0; sizes.size() < heads; ++candidate) {
        bool prime = candidate > 1;
        for (uint64_t d = 2; prime && d * d <= candidate; ++d) prime = candidate % d != 0;
        if (!prime) continue;
        offsets.push_back(offset);
        sizes.push_back(candidate);
        offset += candidate;
    }
    list("ple.layer_multipliers", gguf::V_UINT64, multipliers);
    list("ple.head_offsets", gguf::V_UINT64, offsets);
    list("ple.head_vocab_sizes", gguf::V_UINT64, sizes);
}

// The table of a Qwen4 MoE directory (hf::Table), whose text model's keys sit in text_config; the vision tower and the MTP layer are dropped.
// Experts stored one by one are stacked and the PLE table's shards concatenated (hf::Join), and the indexer's fused q and k rows read as two tensors.
inline const hf::Table& hf_table() {
    using hf::Rule;
    using hf::VHeads;
    static const hf::Table table = [] {
        hf::Table t{"qwen4_moe", "Qwen4MoeForConditionalGeneration",
            {{"hidden_size", "embedding_length", Rule::integer, nullptr},
             {"max_position_embeddings", "context_length", Rule::integer, nullptr},
             {"num_attention_heads", "attention.head_count", Rule::integer, nullptr},
             {"num_key_value_heads", "attention.head_count_kv", Rule::integer, nullptr},
             {"head_dim", "attention.key_length", Rule::integer, nullptr},
             {"head_dim", "attention.value_length", Rule::integer, nullptr},
             {"rms_norm_eps", "attention.layer_norm_rms_epsilon", Rule::real, nullptr},
             {"hc_count", "hyper_connection.count", Rule::integer, nullptr},
             {"hc_lowrank", "hyper_connection.low_rank", Rule::integer, nullptr},
             {"num_experts", "expert_count", Rule::integer, nullptr},
             {"num_experts_per_tok", "expert_used_count", Rule::integer, nullptr},
             {"moe_intermediate_size", "expert_feed_forward_length", Rule::integer, nullptr},
             {"shared_expert_intermediate_size", "expert_shared_feed_forward_length", Rule::integer, nullptr},
             {"linear_conv_kernel_dim", "ssm.conv_kernel", Rule::integer, nullptr},
             {"linear_key_head_dim", "ssm.state_size", Rule::integer, nullptr},
             {"linear_num_key_heads", "ssm.group_count", Rule::integer, nullptr},
             {"linear_num_value_heads", "ssm.time_step_rank", Rule::integer, nullptr},
             {"indexer_n_heads", "attention.indexer.head_count", Rule::integer, nullptr},
             {"indexer_head_dim", "attention.indexer.key_length", Rule::integer, nullptr},
             {"indexer_budget", "attention.indexer.top_k", Rule::integer, nullptr},
             {"model_type", nullptr, Rule::check, "\"qwen4_moe_text\""},
             {"output_gate_type", nullptr, Rule::check, "\"sigmoid\""},
             {"attention_bias", nullptr, Rule::check, "false"},
             {"hidden_act", nullptr, Rule::check, "\"silu\""},
             {"indexer_kv_heads", nullptr, Rule::check, "1"},
             {"mamba_ssm_dtype", nullptr, Rule::check, "\"float32\""},
             {"mtp_use_dedicated_embeddings", nullptr, Rule::check, "false"},
             {"tie_word_embeddings", nullptr, Rule::check, "true|false"},
             {"dtype", nullptr, Rule::check, "\"bfloat16\"|\"float16\"|\"float32\""},
             // Read by hf_derive.
             {"num_hidden_layers", nullptr, Rule::check, nullptr},
             {"layer_types", nullptr, Rule::check, nullptr},
             {"linear_value_head_dim", nullptr, Rule::check, nullptr},
             {"indexer_compress_ratio", nullptr, Rule::check, nullptr},
             {"rope_parameters", nullptr, Rule::check, nullptr},
             {"partial_rotary_factor", nullptr, Rule::check, nullptr},
             {"norm_topk_prob", nullptr, Rule::check, nullptr},
             {"ple_layer_ids", nullptr, Rule::check, nullptr},
             {"ngram_size", nullptr, Rule::check, nullptr},
             {"heads_per_ngram", nullptr, Rule::check, nullptr},
             {"ple_embed_dim", nullptr, Rule::check, nullptr},
             {"ple_conv_kernel_size", nullptr, Rule::check, nullptr},
             {"eos_token_id", nullptr, Rule::check, nullptr},
             {"seed", nullptr, Rule::check, nullptr},
             {"vocab_size", nullptr, Rule::check, nullptr},
             // The PLE table's size, which the loader holds the offsets and sizes to, its shards, which the join reads, and the MTP layer, which is dropped.
             {"ngram_vocab_size_base", nullptr, Rule::check, nullptr},
             {"make_ngram_vocab_size_divisible_by", nullptr, Rule::check, nullptr},
             {"split_ngram_parts", nullptr, Rule::check, nullptr},
             {"mtp", nullptr, Rule::check, nullptr},
             {"mtp_num_hidden_layers", nullptr, Rule::check, nullptr},
             // Read elsewhere (vocab_size against the embedding, the token ids beside the tokenizer's) or of no effect on inference: the router's training outputs, and the interval HF reads only to make layer_types, which llmx requires.
             {"bos_token_id", nullptr, Rule::check, nullptr},
             {"pad_token_id", nullptr, Rule::check, nullptr},
             {"attention_dropout", nullptr, Rule::check, nullptr},
             {"initializer_range", nullptr, Rule::check, nullptr},
             {"use_cache", nullptr, Rule::check, nullptr},
             {"output_router_logits", nullptr, Rule::check, nullptr},
             {"router_aux_loss_coef", nullptr, Rule::check, nullptr},
             {"full_attention_interval", nullptr, Rule::check, nullptr}},
            {},
            "token_embd.weight", "output.weight"};
        t.config = "text_config";
        t.outer = {{"tie_word_embeddings", nullptr, Rule::check, "true|false"},
                   {"transformers_version", nullptr, Rule::check, nullptr},
                   {"vision_config", nullptr, Rule::check, nullptr},
                   {"image_token_id", nullptr, Rule::check, nullptr},
                   {"video_token_id", nullptr, Rule::check, nullptr},
                   {"vision_start_token_id", nullptr, Rule::check, nullptr},
                   {"vision_end_token_id", nullptr, Rule::check, nullptr},
                   {"language_model_only", nullptr, Rule::check, "false"}};
        t.derive = hf_derive;
        t.k_heads = "ssm.group_count";
        t.v_heads = "ssm.time_step_rank";
        t.k_width = "ssm.state_size";
        t.joins = {{".experts.", ".experts.", true}, {".shard_", ".", false}};
        t.split_rows = {"attention.indexer.head_count", "attention.indexer.key_length"};
        std::vector<hf::Name> layer = {
            {"self_attn.q_proj.weight", "attn_q.weight"},
            {"self_attn.k_proj.weight", "attn_k.weight"},
            {"self_attn.v_proj.weight", "attn_v.weight"},
            {"self_attn.o_proj.weight", "attn_output.weight"},
            {"self_attn.q_norm.weight", "attn_q_norm.weight", hf::plus_one},
            {"self_attn.k_norm.weight", "attn_k_norm.weight", hf::plus_one},
            {"self_attn.indexer.index_qk_proj.weight", "indexer.q_proj.weight", hf::none, VHeads::none, "blk.{N}.indexer.k_proj.weight"},
            {"self_attn.indexer.q_layernorm.weight", "indexer.q_norm.weight", hf::plus_one},
            {"self_attn.indexer.k_layernorm.weight", "indexer.k_norm.weight", hf::plus_one},
            {"linear_attn.in_proj_qkv.weight", "attn_qkv.weight", hf::none, VHeads::rows_after_qk},
            {"linear_attn.in_proj_z.weight", "attn_gate.weight", hf::none, VHeads::rows},
            {"linear_attn.in_proj_b.weight", "ssm_beta.weight", hf::none, VHeads::rows},
            {"linear_attn.in_proj_a.weight", "ssm_alpha.weight", hf::none, VHeads::rows},
            {"linear_attn.conv1d.weight", "ssm_conv1d.weight", hf::widen, VHeads::rows_after_qk},
            {"linear_attn.dt_bias", "ssm_dt.bias", hf::none, VHeads::rows},
            {"linear_attn.A_log", "ssm_a", hf::neg_exp, VHeads::rows},
            {"linear_attn.norm.weight", "ssm_norm.weight"},
            {"linear_attn.out_proj.weight", "ssm_out.weight", hf::none, VHeads::columns},
            {"ple.key_proj.weight", "ple_key.weight"},
            {"ple.value_proj.weight", "ple_value.weight"},
            {"ple.norm_key.weight", "ple_norm_key.weight", hf::plus_one},
            {"ple.norm_query.weight", "ple_norm_query.weight", hf::plus_one},
            {"ple.norm_conv.weight", "ple_norm_conv.weight", hf::plus_one},
            {"ple.conv1d.weight", "ple_conv1d.weight", hf::widen},
            {"mlp.gate.weight", "ffn_gate_inp.weight"},
            {"mlp.experts.gate_proj.weight", "ffn_gate_exps.weight"},
            {"mlp.experts.up_proj.weight", "ffn_up_exps.weight"},
            {"mlp.experts.down_proj.weight", "ffn_down_exps.weight"},
            {"mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight"},
            {"mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight"},
            {"mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight"},
            {"mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight"}};
        for (const char* side : {"attn", "mlp"}) {
            const std::string hf_side = std::string(side) + "_hyper_connection.", gguf_side = std::string(side == std::string("attn") ? "hc_attn" : "hc_ffn");
            layer.push_back({hf_side + "hc_norm.weight", gguf_side + "_norm.weight", hf::plus_one});
            layer.push_back({hf_side + "input_mix_weight_down.weight", gguf_side + "_down.weight"});
            layer.push_back({hf_side + "input_mix_weight_up.weight", gguf_side + "_up.weight"});
            layer.push_back({hf_side + "block_inject_weight.weight", gguf_side + "_inject.weight"});
        }
        t.names = {{"model.language_model.embed_tokens.weight", "token_embd.weight"},
                   {"model.language_model.norm.weight", "output_norm.weight", hf::plus_one},
                   {"lm_head.weight", "output.weight"},
                   {"model.language_model.hyper_connection_mixer.hc_norm.weight", "output_hc_norm.weight", hf::plus_one},
                   {"model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", "output_hc_down.weight"},
                   {"model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", "output_hc_up.weight"},
                   {"model.language_model.layers.{N}.ple.ple_embedding.ngram_embedding.weight", "per_layer_token_embd.weight"},
                   {"model.language_model.layers.{N}.ple.ple_embedding.layer_multipliers", "ple.layer_multipliers", hf::constant},
                   {"model.language_model.layers.{N}.ple.ple_embedding.ngram_heads_offsets", "ple.head_offsets", hf::constant},
                   {"model.language_model.layers.{N}.ple.ple_embedding.ngram_heads_vocab_sizes", "ple.head_vocab_sizes", hf::constant},
                   {"model.visual.*", ""},
                   {"mtp.*", ""}};
        for (const hf::Name& n : layer) t.names.push_back({"model.language_model.layers.{N}." + n.hf, "blk.{N}." + n.gguf, n.transform, n.heads, n.rest});
        return t;
    }();
    return table;
}

inline std::shared_ptr<const Architecture> open(const gguf::GGUFModel& m, const std::string& prefix, const rope::Request& request) {
    for (const gguf::TensorInfo& tensor : m.tensors)
        if (tensor.name == "token_embd.weight") {
            if (tensor.ne.size() < 2 || !tensor.ne[1] || tensor.ne[1] > uint64_t(std::numeric_limits<int>::max()))
                throw std::runtime_error("inference: invalid vocabulary dimension");
            Config c = read_config(m, prefix, request);
            if (c.gate_default)
                core::note("inference: the file names no %sssm.output_gate_activation; the GDN output gate is %s", prefix.c_str(), c.gate_default);
            return std::make_shared<const Qwen4Exp>(c, uint32_t(tensor.ne[1]));
        }
    throw TensorIndex::missing("token_embd.weight");
}

} // namespace infer::qwen4exp
