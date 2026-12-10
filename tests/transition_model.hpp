#pragma once
// A one-layer qwen3 model whose greedy pick after each token is the next of a given sequence, with a vocabulary of an end token, one-byte texts, a character split over two tokens and a three-letter token.
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "format/gguf.hpp"
#include "quant/quant.hpp"
#include "tokenizer/tokenizer.hpp"

// Token ids: 0 the end token, 1 "A", 2 and 3 the two bytes of U+00E9, 4 "Z", 5 "XYZ".
inline gguf::GGUFModel transition_model(const std::vector<uint32_t>& sequence) {
    gguf::GGUFModel m;
    for (const auto& setting : std::vector<std::pair<std::string, int>>{
            {"block_count", 1}, {"embedding_length", 16}, {"feed_forward_length", 16},
            {"attention.head_count", 1}, {"attention.head_count_kv", 1},
            {"attention.key_length", 16}, {"context_length", 32}}) {
        gguf::MetaValue value;
        value.vtype = gguf::V_UINT32;
        value.u = setting.second;
        m.kv.push_back({"qwen3." + setting.first, value});
    }
    const auto encoder = bpe::build_byte_encoder();
    const std::vector<std::string> vocab = {"EOS", "A", encoder.at(0xc3), encoder.at(0xa9), "Z", "XYZ"};
    gguf::MetaValue tokens;
    tokens.vtype = gguf::V_ARRAY;
    tokens.u = gguf::V_STRING;
    for (const auto& text : vocab) {
        gguf::MetaValue token;
        token.vtype = gguf::V_STRING;
        token.s = text;
        tokens.arr.push_back(token);
    }
    m.kv.push_back({"tokenizer.ggml.tokens", tokens});
    gguf::MetaValue eos;
    eos.vtype = gguf::V_UINT32;
    eos.u = 0;
    m.kv.push_back({"tokenizer.ggml.eos_token_id", eos});
    auto add = [&](const std::string& name, std::vector<uint64_t> shape, const std::vector<float>& data) {
        m.tensors.push_back({name, shape, quant::GGML_TYPE_F32, 0});
        std::vector<uint8_t> bytes(data.size() * sizeof(float));
        std::memcpy(bytes.data(), data.data(), bytes.size());
        m.add_tensor_data(bytes);
    };
    std::vector<float> embedding(16 * vocab.size(), 0), output(embedding.size(), 0);
    for (size_t i = 0; i < vocab.size(); ++i) embedding[i * 16 + i] = 1;
    // One-hot embeddings and zero residual branches make the output projection a token transition table; the last token of `sequence` leads to the end token.
    for (size_t i = 0; i < sequence.size(); ++i) {
        const uint32_t next = i + 1 < sequence.size() ? sequence[i + 1] : 0;
        output[next * 16 + sequence[i]] = 1;
    }
    add("token_embd.weight", {16, vocab.size()}, embedding);
    add("output.weight", {16, vocab.size()}, output);
    add("output_norm.weight", {16}, std::vector<float>(16, 1));
    for (const char* norm : {"attn_norm", "attn_q_norm", "attn_k_norm", "ffn_norm"})
        add(std::string("blk.0.") + norm + ".weight", {16}, std::vector<float>(16, 1));
    for (const char* matrix : {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"})
        add(std::string("blk.0.") + matrix + ".weight", {16, 16}, std::vector<float>(256, 0));
    return m;
}
