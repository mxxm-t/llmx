// A Qwen4Exp target joined to a DFly2 drafter file, both written here with tiny shapes and hashed weights, drafts the reference's logits.
// The expected logits (tests/data/qwen4exp_dfly2.txt) come from tools/qwen4exp_dfly2_reference.py over these files and the target's cache rows, picks and head inputs.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "backends/devices.hpp"
#include "inference/load.hpp"
#include "qwen4exp_mtp_fixture.hpp"

namespace {
using flash_mtp::E; using flash_mtp::V;
using flash_mtp::integer; using flash_mtp::string; using flash_mtp::array;
constexpr size_t heads = 2, kv_heads = 1, D = E, F = 6, block = 8, drafts = block - 1, prompt = 6, points = 6;

void require(bool ok, const std::string& label) {
    if (!ok) throw std::runtime_error(label);
}

gguf::MetaValue flag(bool b) { gguf::MetaValue v; v.vtype = gguf::V_BOOL; v.b = b; return v; }

// The drafter's tensors and their [in, out] shapes, as the converter writes them (two stages beside target layers 1 and 3).
std::vector<std::pair<std::string, std::vector<uint64_t>>> shapes() {
    std::vector<std::pair<std::string, std::vector<uint64_t>>> out;
    for (size_t st = 0; st < 2; ++st) {
        const std::string p = "blk." + std::to_string(st) + ".";
        for (const auto& item : std::vector<std::pair<std::string, std::vector<uint64_t>>>{
                 {"attn_norm", {E}}, {"attn_q", {E, heads * 2 * D}}, {"attn_k", {E, kv_heads * D}}, {"attn_v", {E, kv_heads * D}},
                 {"attn_q_norm", {D}}, {"attn_k_norm", {D}}, {"attn_output", {heads * D, E}}, {"ffn_norm", {E}},
                 {"ffn_gate", {E, F}}, {"ffn_up", {E, F}}, {"ffn_down", {F, E}}})
            out.push_back({p + item.first + ".weight", item.second});
    }
    for (const auto& item : std::vector<std::pair<std::string, std::vector<uint64_t>>>{
             {"fusion.eh_proj", {2 * E, E}}, {"fusion.enorm", {E}}, {"fusion.hnorm", {E}}, {"fusion.gate", {E}}, {"mask_embd", {E}}, {"output_norm", {E}},
             {"corr.attn_q", {2 * E, heads * D}}, {"corr.attn_k_blk", {2 * E, kv_heads * D}}, {"corr.attn_v_blk", {2 * E, kv_heads * D}},
             {"corr.attn_k_blk_norm", {D}}, {"corr.attn_q_norm", {D}}, {"corr.attn_output", {heads * D, E}}, {"corr.ffn_gate", {2 * E, E}},
             {"corr.ffn_up", {2 * E, E}}, {"corr.ffn_down", {E, E}}, {"corr.hidden_norm", {E}}, {"corr.embed_norm", {E}}, {"corr.block_gate", {2 * E, heads}},
             {"corr.block_gate_bias", {block, heads}}, {"corr.block_rel_bias", {block, heads}}, {"corr.block_sinks", {heads}}})
        out.push_back({item.first + ".weight", item.second});
    return out;
}

// The drafter file's header and weights: hashed values, norms near one.
gguf::GGUFModel drafter(const gguf::GGUFModel& target, std::map<std::string, std::vector<float>>& data) {
    gguf::GGUFModel side;
    side.kv.push_back({"general.architecture", string("dflash")});
    side.kv.push_back({"dflash.kind", string("dfly2")});
    for (const auto& item : std::vector<std::pair<std::string, uint64_t>>{
             {"block_count", 2}, {"block_size", block}, {"feed_forward_length", F}, {"embedding_length", E}, {"attention.head_count", heads},
             {"attention.head_count_kv", kv_heads}, {"attention.key_length", D}, {"attention.value_length", D}, {"rope.dimension_count", 2}})
        side.kv.push_back({"dflash." + item.first, integer(item.second)});
    gguf::MetaValue theta; theta.vtype = gguf::V_FLOAT32;
    const float base = 10000.0f;
    std::memcpy(&theta.fb, &base, sizeof(float));
    side.kv.push_back({"dflash.rope.freq_base", theta});
    side.kv.push_back({"dflash.attention.causal", flag(false)});
    side.kv.push_back({"dflash.sample_from_anchor", flag(false)});
    side.kv.push_back({"dflash.target_kv_layers", array({1, 3})});
    side.kv.push_back({"dflash.target_index_layers", array({1, 3})});
    for (const auto& item : target.kv)
        if (!item.first.compare(0, 10, "tokenizer.")) side.kv.push_back(item);
    side.kv.push_back({"tokenizer.ggml.mask_token_id", integer(V - 1)});
    for (const auto& [name, shape] : shapes()) {
        size_t count = 1;
        for (uint64_t n : shape) count *= size_t(n);
        auto& values = data[name];
        values.resize(count);
        uint32_t hash = 2166136261u;
        for (unsigned char ch : name) hash = (hash ^ ch) * 16777619u;
        const bool norm = name.find("norm") != std::string::npos;
        for (size_t i = 0; i < count; ++i) {
            hash = hash * 1664525u + 1013904223u;
            values[i] = float(int((hash >> 16) % 101) - 50) / (norm ? 256.0f : 64.0f) + (norm ? 1.0f : 0.0f);
        }
        gguf::TensorInfo info; info.name = name; info.ne = shape; info.type = quant::GGML_TYPE_F32;
        side.tensors.push_back(info);
    }
    return side;
}

uint32_t argmax(const float* logits) { return uint32_t(std::max_element(logits, logits + V) - logits); }
}

int main(int argc, char** argv) {
    try {
        if (argc != 2 && !(argc == 4 && std::string(argv[2]) == "--write"))
            throw std::runtime_error("usage: llmx-qwen4exp-dfly2-test tests/data/qwen4exp_dfly2.txt [--write DIR]");
        flash_mtp::Fixture f(false, 0, false, false, 4, 2, int(heads));
        auto target = flash_mtp::headers(f, 0).first;
        // The target names its layers' kinds as the real file does, an array of its own layers, which block_count outgrows once the drafter joins.
        for (auto& [key, value] : target.kv)
            if (key == "qwen4exp.full_attention_interval") {
                key = "qwen4exp.attention.recurrent_layers";
                value = gguf::MetaValue{}; value.vtype = gguf::V_ARRAY; value.u = gguf::V_BOOL;
                for (int l = 0; l < f.c.n_layer; ++l) value.arr.push_back(flag((l + 1) % 2 != 0));
            }
        std::map<std::string, std::vector<float>> data;
        gguf::GGUFModel side = drafter(target, data);
        flash_mtp::Files files(f, std::move(target), std::move(side), data);
        const bool write = argc == 4;
        infer::PlacementRequest request;
        request.dtype = backend::Dtype::f32;
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        options.kv_k = options.kv_v = backend::KVType::f32;
        auto cpu = backend::make_cpu_backend();
        cpu->set_threads(1);
        // --write keeps the files for the reference and runs the target alone, greedy, so a build that dumps its rows gives the reference its inputs.
        if (write) {
            std::filesystem::create_directories(argv[3]);
            std::filesystem::copy_file(files.target_path, std::filesystem::path(argv[3]) / "target.gguf", std::filesystem::copy_options::overwrite_existing);
            std::filesystem::copy_file(files.side_path, std::filesystem::path(argv[3]) / "dfly2.gguf", std::filesystem::copy_options::overwrite_existing);
        }
        auto loaded = infer::load_model(files.target_path, {cpu}, request, options, {}, infer::LoadMode::mapped, write ? std::string() : files.side_path);
        infer::Model& m = *loaded->model;
        std::vector<uint32_t> ids;
        for (size_t i = 0; i < prompt; ++i) ids.push_back(uint32_t(i + 1));
        std::vector<float> first = m.prefill(ids);
        uint32_t anchor = argmax(first.data());
        if (write) {
            for (size_t j = 0; j < points; ++j) anchor = argmax(m.step(int(anchor)));
            std::cout << "qwen4exp-dfly2: wrote the files and ran the target alone\n";
            return 0;
        }
        std::ifstream in(argv[1]);
        require(bool(in), std::string("cannot read ") + argv[1]);
        double most = 0;
        size_t rows = 0;
        for (size_t j = 0; j < points; ++j) {
            uint32_t want_anchor = 0;
            in >> want_anchor;
            std::vector<uint32_t> want(drafts), got;
            for (auto& id : want) in >> id;
            require(bool(in) && want_anchor == anchor, "the target's greedy anchor at point " + std::to_string(j) + " is the reference's");
            m.draft(anchor, drafts, got);
            require(got == want, "DFly2 drafts the reference's ids at point " + std::to_string(j));
            for (size_t k = 0; k < drafts; ++k) {
                const float* logits = m.draft_logits(k);
                for (size_t v = 0; v < V; ++v) {
                    double expected = 0;
                    in >> expected;
                    most = std::max(most, std::abs(double(logits[v]) - expected));
                }
                ++rows;
            }
            anchor = argmax(m.step(int(anchor)));
        }
        require(bool(in), "the reference file holds every point");
        require(most <= 5e-5, "DFly2 draft logits within 5e-5 of the reference's, " + std::to_string(most));
        std::cout << "qwen4exp-dfly2: " << rows << " draft rows' logits within " << most << " of the reference (bound 5e-5)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "qwen4exp-dfly2: FAIL: " << e.what() << "\n";
        return 1;
    }
}
