#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>
#include "format/gguf.hpp"
#include "quant/quant.hpp"

// A tiny qwen35 model built in memory, which arch-qwen35, image-prompt and placement share.
namespace tiny35 {

constexpr uint64_t E = 8, F = 12, HQ = 2, HKV = 1, D = 8, HK = 1, HV = 2, DK = 4, DV = 4, VOCAB = 32, CTX = 64;
constexpr uint64_t C = 2 * HK * DK + HV * DV;

// A tensor of `shape` appended to `m`, F32 from a fixed pattern of its index and the tensors before it, times `scale` plus `offset`.
inline void add_tensor(gguf::GGUFModel& m, const std::string& name, std::vector<uint64_t> shape, float scale = 1.0f, float offset = 0.0f) {
    size_t count = 1;
    for (uint64_t d : shape) count *= size_t(d);
    const size_t at = m.blob.size();
    m.blob.resize(at + count * sizeof(float));
    for (size_t i = 0; i < count; ++i) {
        const float v = offset + scale * float(int((i * 17 + m.tensors.size() * 7) % 29) - 14) / 64.0f;
        std::memcpy(m.blob.data() + at + i * sizeof(float), &v, sizeof(v));
    }
    m.tensors.push_back({name, std::move(shape), quant::GGML_TYPE_F32, 0});
    m.offsets.push_back(at);
}


// Four layers, linear then full attention twice, 8 wide over a vocabulary of 32, with a rotary width of 4 of each head's 8; `edit` changes the metadata and tensors before the model is read.
inline gguf::GGUFModel tiny(const std::function<void(gguf::GGUFModel&)>& edit = {}) {
    gguf::GGUFModel m;
    auto meta = [&](const std::string& key, uint64_t value) {
        gguf::MetaValue v;
        v.vtype = gguf::V_UINT32;
        v.u = value;
        m.kv.push_back({"qwen35." + key, v});
    };
    gguf::MetaValue arch;
    arch.vtype = gguf::V_STRING;
    arch.s = "qwen35";
    m.kv.push_back({"general.architecture", arch});
    for (const auto& kv : std::vector<std::pair<std::string, uint64_t>>{
             {"block_count", 4}, {"embedding_length", E}, {"feed_forward_length", F}, {"attention.head_count", HQ},
             {"attention.head_count_kv", HKV}, {"attention.key_length", D}, {"attention.value_length", D}, {"rope.dimension_count", 4},
             {"context_length", CTX}, {"ssm.conv_kernel", 4}, {"ssm.state_size", DK}, {"ssm.group_count", HK},
             {"ssm.time_step_rank", HV}, {"ssm.inner_size", HV * DV}, {"full_attention_interval", 2}})
        meta(kv.first, kv.second);
    gguf::MetaValue sections;
    sections.vtype = gguf::V_ARRAY;
    sections.u = gguf::V_INT32;
    for (int s : {1, 1, 0, 0}) {
        gguf::MetaValue e;
        e.vtype = gguf::V_INT32;
        e.i = s;
        sections.arr.push_back(e);
    }
    m.kv.push_back({"qwen35.rope.dimension_sections", sections});
    auto add = [&](const std::string& name, std::vector<uint64_t> shape, float scale = 1.0f, float offset = 0.0f) {
        add_tensor(m, name, std::move(shape), scale, offset);
    };
    add("token_embd.weight", {E, VOCAB});
    add("output_norm.weight", {E}, 0.1f, 1.0f);
    for (int l = 0; l < 4; ++l) {
        const std::string pre = "blk." + std::to_string(l) + ".";
        add(pre + "attn_norm.weight", {E}, 0.1f, 1.0f);
        add(pre + "post_attention_norm.weight", {E}, 0.1f, 1.0f);
        if (l % 2) {
            add(pre + "attn_q.weight", {E, 2 * HQ * D});
            add(pre + "attn_k.weight", {E, HKV * D});
            add(pre + "attn_v.weight", {E, HKV * D});
            add(pre + "attn_q_norm.weight", {D}, 0.1f, 1.0f);
            add(pre + "attn_k_norm.weight", {D}, 0.1f, 1.0f);
            add(pre + "attn_output.weight", {HQ * D, E});
        } else {
            add(pre + "attn_qkv.weight", {E, C});
            add(pre + "attn_gate.weight", {E, HV * DV});
            add(pre + "ssm_alpha.weight", {E, HV});
            add(pre + "ssm_beta.weight", {E, HV}, 4.0f);
            add(pre + "ssm_conv1d.weight", {4, C}, 4.0f);
            add(pre + "ssm_a", {HV}, 4.0f, -1.0f);
            add(pre + "ssm_dt.bias", {HV});
            add(pre + "ssm_norm.weight", {DV}, 0.1f, 1.0f);
            add(pre + "ssm_out.weight", {HV * DV, E});
        }
        add(pre + "ffn_gate.weight", {E, F});
        add(pre + "ffn_up.weight", {E, F});
        add(pre + "ffn_down.weight", {F, E});
    }
    if (edit) edit(m);
    return m;
}

// Tensor `name` renamed to `to`, which leaves a layer without it or holding another kind's.
inline void rename(gguf::GGUFModel& m, const std::string& name, const std::string& to) {
    for (auto& t : m.tensors)
        if (t.name == name) t.name = to;
}

// The tiny model as a qwen35moe file: every key under the qwen35moe prefix, no dense width, and each layer's dense block replaced by X = 4 experts of `fe`, K = 2 a token, and a shared expert of FS with its gate.
constexpr uint64_t X = 4, K = 2, FE = 5, FS = 7;
inline gguf::GGUFModel routed(gguf::GGUFModel m, uint64_t fe = FE) {
    for (auto& kv : m.kv) {
        if (kv.first.rfind("qwen35.", 0) == 0) kv.first = "qwen35moe." + kv.first.substr(7);
        if (kv.first == "general.architecture") kv.second.s = "qwen35moe";
    }
    for (size_t i = 0; i < m.kv.size(); ++i)
        if (m.kv[i].first == "qwen35moe.feed_forward_length") m.kv.erase(m.kv.begin() + (long)i);
    for (const auto& kv : std::vector<std::pair<std::string, uint64_t>>{
             {"expert_count", X}, {"expert_used_count", K}, {"expert_feed_forward_length", fe}, {"expert_shared_feed_forward_length", FS}}) {
        gguf::MetaValue v;
        v.vtype = gguf::V_UINT32;
        v.u = kv.second;
        m.kv.push_back({"qwen35moe." + kv.first, v});
    }
    auto add = [&](const std::string& name, std::vector<uint64_t> shape, float scale) {
        size_t count = 1;
        for (uint64_t d : shape) count *= size_t(d);
        const size_t at = m.blob.size();
        m.blob.resize(at + count * sizeof(float));
        for (size_t i = 0; i < count; ++i) {
            const float v = scale * float(int((i * 13 + m.tensors.size() * 5) % 23) - 11) / 64.0f;
            std::memcpy(m.blob.data() + at + i * sizeof(float), &v, sizeof(v));
        }
        m.tensors.push_back({name, std::move(shape), quant::GGML_TYPE_F32, 0});
        m.offsets.push_back(at);
    };
    const auto dense_at = [&](int l) {
        return std::any_of(m.tensors.begin(), m.tensors.end(), [&](const auto& t) { return t.name == "blk." + std::to_string(l) + ".ffn_gate.weight"; });
    };
    for (int l = 0; dense_at(l); ++l) {
        const std::string pre = "blk." + std::to_string(l) + ".";
        for (const char* dense : {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) rename(m, pre + dense, "unused." + pre + dense);
        add(pre + "ffn_gate_inp.weight", {E, X}, 4.0f);
        add(pre + "ffn_gate_exps.weight", {E, fe, X}, 1.0f);
        add(pre + "ffn_up_exps.weight", {E, fe, X}, 1.0f);
        add(pre + "ffn_down_exps.weight", {fe, E, X}, 1.0f);
        add(pre + "ffn_gate_inp_shexp.weight", {E}, 2.0f);
        add(pre + "ffn_gate_shexp.weight", {E, FS}, 1.0f);
        add(pre + "ffn_up_shexp.weight", {E, FS}, 1.0f);
        add(pre + "ffn_down_shexp.weight", {FS, E}, 1.0f);
    }
    return m;
}

// The value of key `key` of a qwen35 file, added as a zero where it has none.
inline gguf::MetaValue* meta(gguf::GGUFModel& m, const std::string& key) {
    for (auto& kv : m.kv)
        if (kv.first == "qwen35." + key) return &kv.second;
    gguf::MetaValue v;
    v.vtype = gguf::V_UINT32;
    m.kv.push_back({"qwen35." + key, v});
    return &m.kv.back().second;
}

inline void set(gguf::GGUFModel& m, const std::string& key, uint64_t value) {
    gguf::MetaValue* v = meta(m, key);
    v->vtype = gguf::V_UINT32;
    v->u = value;
}

// The tiny model with an MTP block after its four layers, blk.4: a full-attention layer with its feed-forward block, and the block's input norms, eh_proj and final norm; a context of 512, so a prompt passes a CPU block.
inline gguf::GGUFModel tiny_mtp(const std::function<void(gguf::GGUFModel&)>& edit = {}) {
    return tiny([&](gguf::GGUFModel& m) {
        set(m, "block_count", 5);
        set(m, "nextn_predict_layers", 1);
        set(m, "context_length", 512);
        const std::string pre = "blk.4.";
        add_tensor(m, pre + "attn_norm.weight", {E}, 0.1f, 1.0f);
        add_tensor(m, pre + "post_attention_norm.weight", {E}, 0.1f, 1.0f);
        add_tensor(m, pre + "attn_q.weight", {E, 2 * HQ * D});
        add_tensor(m, pre + "attn_k.weight", {E, HKV * D});
        add_tensor(m, pre + "attn_v.weight", {E, HKV * D});
        add_tensor(m, pre + "attn_q_norm.weight", {D}, 0.1f, 1.0f);
        add_tensor(m, pre + "attn_k_norm.weight", {D}, 0.1f, 1.0f);
        add_tensor(m, pre + "attn_output.weight", {HQ * D, E});
        add_tensor(m, pre + "ffn_gate.weight", {E, F});
        add_tensor(m, pre + "ffn_up.weight", {E, F});
        add_tensor(m, pre + "ffn_down.weight", {F, E});
        add_tensor(m, pre + "nextn.eh_proj.weight", {2 * E, E});
        add_tensor(m, pre + "nextn.enorm.weight", {E}, 0.1f, 1.0f);
        add_tensor(m, pre + "nextn.hnorm.weight", {E}, 0.1f, 1.0f);
        add_tensor(m, pre + "nextn.shared_head_norm.weight", {E}, 0.1f, 1.0f);
        if (edit) edit(m);
    });
}

inline void booleans(gguf::GGUFModel& m, const std::string& key, const std::vector<bool>& values) {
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

// The tiny model with a DSpine drafter joined as dflash::normalize_beside leaves it: 2 layers of 2 query heads and 1 KV head `DD` wide, a block of 4 rows, 3 candidates a row and a window of 3.
inline gguf::GGUFModel tiny_dspine(uint64_t DD = 4) {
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

}  // namespace tiny35
