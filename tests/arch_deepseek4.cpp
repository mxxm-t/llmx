// The deepseek41 module (model/arch/deepseek4/) on the tiny fork-layout file built in memory from the step 2 golden's arguments and Engram constants.
// Every refused key and tensor with its text, the per-layer table, the plan, the footprint, the Engram norm product, and the refusal of the architecture by name.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "core/bf16.hpp"
#include "core/json.hpp"
#include "core/nap.hpp"
#include "format/gguf.hpp"
#include "inference/load.hpp"
#include "model/arch/deepseek4/model.hpp"
#include "model/arch/registry.hpp"
#include "model/layer_split.hpp"
#include "model/place.hpp"
#include "model/runtime.hpp"
#include "count_picks.hpp"
#include "cut_passes.hpp"
#include "loading_backend.hpp"
#include "placed_file.hpp"
#include "server_harness.hpp"
#include "stepped_cache.hpp"
#include "stopped_passes.hpp"

namespace {

void refuses(const std::string& what, const std::string& text, const std::function<void()>& run) {
    try {
        run();
    } catch (const std::exception& e) {
        require(std::string(e.what()) == text, what + ": refused with \"" + e.what() + "\", not \"" + text + "\"");
        return;
    }
    throw std::runtime_error(what + ": not refused");
}

const std::string P = "deepseek41.";

const jmini::Value& field(const jmini::Value& v, const char* name) {
    const jmini::Value* f = v.get(name);
    if (!f) throw std::runtime_error(std::string("reference: no field ") + name);
    return *f;
}

uint64_t whole(const jmini::Value& v) {
    if (!v.isNumber() || !v.whole || v.num < 0 || v.num >= 9007199254740992.0) throw std::runtime_error("reference: not an exact whole number");
    return uint64_t(v.num);
}

std::vector<uint64_t> wholes(const jmini::Value& v) {
    std::vector<uint64_t> out;
    for (const jmini::Value& x : v.asArray()) out.push_back(whole(x));
    return out;
}

// The golden's arguments and Engram constants, which the Python writer (tests/fixture_deepseek4.py) writes the same file from.
struct Golden {
    std::map<std::string, double> args;
    std::vector<uint64_t> compress_ratios, kv_sources, index_sources, engram_layers;
    std::vector<std::vector<uint64_t>> primes, multipliers;
    std::vector<uint64_t> token_map;
    std::vector<std::string> tokens;
    jmini::Value root;
    uint64_t operator[](const std::string& k) const { return uint64_t(args.at(k)); }
};

Golden golden;

jmini::Value parse_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path);
    std::stringstream text;
    text << file.rdbuf();
    return jmini::parse(text.str());
}

void read_golden(const std::string& path) {
    const jmini::Value root = parse_file(path);
    const jmini::Value& args = field(root, "args");
    for (const char* k : {"vocab_size", "dim", "moe_inter_dim", "n_layers", "n_heads", "n_routed_experts", "n_shared_experts",
                          "n_activated_experts", "route_scale", "swiglu_limit", "q_lora_rank", "head_dim", "rope_head_dim", "norm_eps",
                          "o_groups", "o_lora_rank", "window_size", "compress_rope_theta", "original_seq_len", "rope_theta",
                          "rope_factor", "beta_fast", "beta_slow", "index_n_heads", "index_head_dim", "index_topk",
                          "candidate_source_layer", "candidate_topk_blocks", "candidate_block_size", "hc_mult", "hc_sinkhorn_iters",
                          "hc_eps", "engram_max_ngram_size", "engram_n_heads", "engram_head_dim", "engram_pad_id",
                          "engram_compressed_vocab_size", "max_seq_len"})
        golden.args[k] = field(args, k).num;
    golden.compress_ratios = wholes(field(args, "compress_ratios"));
    golden.kv_sources = wholes(field(args, "kv_source_layers"));
    golden.index_sources = wholes(field(args, "index_source_layers"));
    golden.engram_layers = wholes(field(args, "engram_layer_ids"));
    const jmini::Value& e = field(root, "engram");
    for (const jmini::Value& row : field(e, "primes").asArray()) golden.primes.push_back(wholes(row));
    for (const jmini::Value& row : field(e, "multipliers").asArray()) golden.multipliers.push_back(wholes(row));
    golden.token_map = wholes(field(e, "token_map"));
    for (const jmini::Value& t : field(e, "tokens").asArray()) golden.tokens.push_back(t.asString());
    golden.root = root;
}

gguf::MetaValue scalar(uint32_t vtype, uint64_t n) {
    gguf::MetaValue v;
    v.vtype = vtype;
    if (vtype == gguf::V_INT32) v.i = int64_t(n);
    else if (vtype == gguf::V_BOOL) v.b = n != 0;
    else v.u = n;
    return v;
}

gguf::MetaValue f32(double x) {
    gguf::MetaValue v;
    v.vtype = gguf::V_FLOAT32;
    const float f = float(x);
    std::memcpy(&v.fb, &f, sizeof(f));
    return v;
}

gguf::MetaValue text(const std::string& s) {
    gguf::MetaValue v;
    v.vtype = gguf::V_STRING;
    v.s = s;
    return v;
}

gguf::MetaValue array(uint32_t vtype, const std::vector<uint64_t>& entries) {
    gguf::MetaValue v;
    v.vtype = gguf::V_ARRAY;
    v.u = vtype;
    for (uint64_t n : entries) v.arr.push_back(scalar(vtype, n));
    return v;
}

gguf::MetaValue reals(const std::vector<double>& entries) {
    gguf::MetaValue v;
    v.vtype = gguf::V_ARRAY;
    v.u = gguf::V_FLOAT32;
    for (double x : entries) v.arr.push_back(f32(x));
    return v;
}

void put(gguf::GGUFModel& m, const std::string& key, gguf::MetaValue v) {
    for (auto& kv : m.kv)
        if (kv.first == key) { kv.second = std::move(v); return; }
    m.kv.push_back({key, std::move(v)});
}

void drop(gguf::GGUFModel& m, const std::string& key) {
    m.kv.erase(std::remove_if(m.kv.begin(), m.kv.end(), [&](const auto& kv) { return kv.first == key; }), m.kv.end());
}

void add_tensor(gguf::GGUFModel& m, const std::string& name, std::vector<uint64_t> ne, uint32_t type = quant::GGML_TYPE_F32) {
    gguf::TensorInfo t{name, std::move(ne), type, 0};
    m.tensors.push_back(t);
    m.add_tensor_data(std::vector<uint8_t>(size_t(t.data_size())));
}

void drop_tensor(gguf::GGUFModel& m, const std::string& name) {
    for (size_t i = 0; i < m.tensors.size(); ++i)
        if (m.tensors[i].name == name) {
            m.tensors.erase(m.tensors.begin() + std::ptrdiff_t(i));
            m.offsets.erase(m.offsets.begin() + std::ptrdiff_t(i));
            return;
        }
    throw std::runtime_error("no tensor " + name);
}

bool has(const std::vector<uint64_t>& ids, uint64_t l) { return std::find(ids.begin(), ids.end(), l) != ids.end(); }

// The fork layout's metadata as the writer gives it, golden values and GGUF types alike.
void fork_metadata(gguf::GGUFModel& m) {
    const Golden& g = golden;
    const uint64_t n = g["n_layers"];
    put(m, "general.architecture", text("deepseek41"));
    const auto u32 = [&](const std::string& k, uint64_t v) { put(m, P + k, scalar(gguf::V_UINT32, v)); };
    const auto real = [&](const std::string& k, double v) { put(m, P + k, f32(v)); };
    u32("block_count", n);
    u32("context_length", g["max_seq_len"]);
    u32("embedding_length", g["dim"]);
    u32("attention.head_count", g["n_heads"]);
    u32("attention.head_count_kv", 1);
    put(m, P + "rope.scaling.type", text("yarn"));
    real("rope.scaling.factor", g.args.at("rope_factor"));
    u32("rope.scaling.original_context_length", g["original_seq_len"]);
    real("rope.scaling.yarn_beta_fast", g.args.at("beta_fast"));
    real("rope.scaling.yarn_beta_slow", g.args.at("beta_slow"));
    real("rope.freq_base", g.args.at("rope_theta"));
    real("attention.layer_norm_rms_epsilon", g.args.at("norm_eps"));
    u32("expert_count", g["n_routed_experts"]);
    u32("expert_used_count", g["n_activated_experts"]);
    u32("expert_gating_func", 4);
    u32("attention.key_length", g["head_dim"]);
    u32("attention.value_length", g["head_dim"]);
    u32("rope.dimension_count", g["rope_head_dim"]);
    u32("attention.q_lora_rank", g["q_lora_rank"]);
    u32("attention.sliding_window", g["window_size"]);
    u32("expert_feed_forward_length", g["moe_inter_dim"]);
    u32("expert_shared_count", g["n_shared_experts"]);
    real("expert_weights_scale", g.args.at("route_scale"));
    put(m, P + "expert_weights_norm", scalar(gguf::V_BOOL, 1));
    put(m, P + "swiglu_clamp_exp", reals(std::vector<double>(size_t(n), g.args.at("swiglu_limit"))));
    put(m, P + "swiglu_clamp_shexp", reals(std::vector<double>(size_t(n), g.args.at("swiglu_limit"))));
    u32("attention.indexer.head_count", g["index_n_heads"]);
    u32("attention.indexer.key_length", g["index_head_dim"]);
    u32("attention.indexer.top_k", g["index_topk"]);
    u32("attention.output_group_count", g["o_groups"]);
    u32("attention.output_lora_rank", g["o_lora_rank"]);
    put(m, P + "attention.compress_ratios", array(gguf::V_INT32, g.compress_ratios));
    real("attention.compress_rope_freq_base", g.args.at("compress_rope_theta"));
    u32("hyper_connection.count", g["hc_mult"]);
    u32("hyper_connection.sinkhorn_iterations", g["hc_sinkhorn_iters"]);
    real("hyper_connection.epsilon", g.args.at("hc_eps"));
    u32("hash_layer_count", 0);
    gguf::MetaValue tokens;
    tokens.vtype = gguf::V_ARRAY;
    tokens.u = gguf::V_STRING;
    for (const std::string& t : g.tokens) tokens.arr.push_back(text(t));
    put(m, "tokenizer.ggml.tokens", tokens);
    put(m, "tokenizer.ggml.bos_token_id", scalar(gguf::V_UINT32, 0));
    put(m, "tokenizer.ggml.eos_token_id", scalar(gguf::V_UINT32, 1));
    put(m, "tokenizer.ggml.padding_token_id", scalar(gguf::V_UINT32, 1));
    put(m, "tokenizer.ggml.add_bos_token", scalar(gguf::V_BOOL, 0));
    put(m, "tokenizer.ggml.add_eos_token", scalar(gguf::V_BOOL, 0));
    put(m, P + "attention.kv_source_layer_ids", array(gguf::V_UINT32, g.kv_sources));
    put(m, P + "attention.index_source_layer_ids", array(gguf::V_UINT32, g.index_sources));
    u32("attention.candidate_source_layer_id", g["candidate_source_layer"]);
    u32("attention.candidate_block_size", g["candidate_block_size"]);
    u32("attention.candidate_topk_blocks", g["candidate_topk_blocks"]);
    put(m, P + "engram.layer_ids", array(gguf::V_INT32, g.engram_layers));
    u32("engram.head_dim", g["engram_head_dim"]);
    u32("engram.n_heads", g["engram_n_heads"]);
    u32("engram.max_ngram_size", g["engram_max_ngram_size"]);
    u32("engram.pad_token_id", g["engram_pad_id"]);
    u32("engram.compressed_vocab_size", g["engram_compressed_vocab_size"]);
    std::vector<uint64_t> rows, primes, offsets, multipliers;
    for (const auto& row : g.primes) {
        uint64_t sum = 0;
        for (uint64_t p : row) {
            primes.push_back(p);
            offsets.push_back(sum);
            sum += p;
        }
        rows.push_back(sum);
    }
    for (const auto& row : g.multipliers) multipliers.insert(multipliers.end(), row.begin(), row.end());
    put(m, P + "engram.num_embeddings", array(gguf::V_UINT64, rows));
    put(m, P + "engram.primes", array(gguf::V_UINT64, primes));
    put(m, P + "engram.offsets", array(gguf::V_UINT64, offsets));
    put(m, P + "engram.multipliers", array(gguf::V_UINT64, multipliers));
    put(m, P + "engram.token_map", array(gguf::V_INT32, g.token_map));
}

// The fork layout's tensors, as the 1017 file names them and the writer shapes them; every value is zero, since nothing here reads one.
void fork_tensors(gguf::GGUFModel& m) {
    const Golden& g = golden;
    const uint64_t d = g["dim"], hc = g["hc_mult"], h = g["n_heads"], hd = g["head_dim"], q = g["q_lora_rank"], go = g["o_groups"];
    const uint64_t orank = g["o_lora_rank"], e = g["n_routed_experts"], inter = g["moe_inter_dim"], ih = g["index_n_heads"];
    const uint64_t ihd = g["index_head_dim"], V = g["vocab_size"], mix = (2 + hc) * hc, ehd = g["engram_head_dim"];
    const uint64_t cols = (g["engram_max_ngram_size"] - 1) * g["engram_n_heads"] * ehd;
    add_tensor(m, "token_embd.weight", {d, V});
    add_tensor(m, "output_norm.weight", {d});
    add_tensor(m, "output.weight", {d, V});
    for (uint64_t l = 0; l < g["n_layers"]; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const bool kv = has(g.kv_sources, l), index = has(g.index_sources, l);
        for (const char* n : {"attn_norm", "ffn_norm"}) add_tensor(m, p + n + ".weight", {d});
        for (const char* n : {"hc_attn", "hc_ffn"}) {
            add_tensor(m, p + n + "_fn.weight", {hc * d, mix});
            add_tensor(m, p + n + "_base.weight", {mix});
            add_tensor(m, p + n + "_scale.weight", {3});
        }
        add_tensor(m, p + "attn_sinks.weight", {h});
        add_tensor(m, p + "attn_q_a.weight", {d, q});
        add_tensor(m, p + "attn_q_a_norm.weight", {q});
        add_tensor(m, p + "attn_q_b.weight", {q, h * hd});
        add_tensor(m, p + "attn_kv.weight", {d, hd});
        add_tensor(m, p + "attn_kv_a_norm.weight", {hd});
        add_tensor(m, p + "attn_output_a.weight", {h * hd / go, go * orank});
        add_tensor(m, p + "attn_output_b.weight", {go * orank, d});
        add_tensor(m, p + "ffn_gate_inp.weight", {d, e});
        add_tensor(m, p + "exp_probs_b.bias", {e});
        if (kv) {
            add_tensor(m, p + "attn_compressor_norm.weight", {hd});
            add_tensor(m, p + "attn_compressor_kv.weight", {d, hd});
            if (g.compress_ratios[l] > 1) add_tensor(m, p + "attn_compressor_gate.weight", {d, hd});
        }
        if (index) {
            add_tensor(m, p + "indexer.attn_q_b.weight", {q, ih * ihd});
            add_tensor(m, p + "indexer.proj.weight", {d, ih});
            if (kv) {
                add_tensor(m, p + "indexer_compressor_kv.weight", {hd, ihd});
                add_tensor(m, p + "indexer_compressor_norm.weight", {ihd});
            }
        }
        add_tensor(m, p + "ffn_gate_exps.weight", {d, inter, e});
        add_tensor(m, p + "ffn_down_exps.weight", {inter, d, e});
        add_tensor(m, p + "ffn_up_exps.weight", {d, inter, e});
        add_tensor(m, p + "ffn_gate_shexp.weight", {d, inter});
        add_tensor(m, p + "ffn_down_shexp.weight", {inter, d});
        add_tensor(m, p + "ffn_up_shexp.weight", {d, inter});
        if (has(g.engram_layers, l)) {
            const size_t i = size_t(std::find(g.engram_layers.begin(), g.engram_layers.end(), l) - g.engram_layers.begin());
            uint64_t rows = 0;
            for (uint64_t prime : g.primes[i]) rows += prime;
            add_tensor(m, p + "engram_embed.weight", {ehd, rows}, quant::GGML_TYPE_MXFP4);
            add_tensor(m, p + "engram_wkv.weight", {cols, d * (hc + 1)});
            add_tensor(m, p + "engram_q.weight", {d, hc});
            add_tensor(m, p + "engram_k.weight", {d, hc});
        }
    }
}

gguf::GGUFModel fork(const std::function<void(gguf::GGUFModel&)>& edit = {}) {
    gguf::GGUFModel m;
    fork_metadata(m);
    fork_tensors(m);
    if (edit) edit(m);
    return m;
}

// The distinct compression ratios of the index sources: a pass holds each row's index length at each (DeepSeek41::pass_values).
size_t index_lengths() {
    std::vector<uint64_t> ratios;
    for (uint64_t l : golden.index_sources) ratios.push_back(golden.compress_ratios.at(size_t(l)));
    std::sort(ratios.begin(), ratios.end());
    return size_t(std::unique(ratios.begin(), ratios.end()) - ratios.begin());
}
infer::deepseek4::Config config_of(const gguf::GGUFModel& m) { return infer::deepseek4::read_config(m, P, uint32_t(golden["vocab_size"])); }

// The module's plan of a file.
infer::ModelPlan built(const infer::ModelWeights& w) {
    const auto* arch = dynamic_cast<const infer::deepseek4::DeepSeek41*>(w.arch.get());
    require(arch != nullptr, "the registry's deepseek41 entry reads a DeepSeek41");
    return arch->plan(infer::TensorIndex(w.tensors));
}

void plans(const gguf::GGUFModel& m) { built(infer::gguf_weights(m)); }
void reads(const gguf::GGUFModel& m) { infer::gguf_weights(m); }
// A model built on the CPU and one pass of a prompt, which the module refuses by name until its math exists.
void runs(const gguf::GGUFModel& m) {
    infer::Model model(infer::gguf_weights(m));
    model.prefill({1, 2, 3});
}

std::string unsupported(const std::string& key) { return "inference: unsupported metadata " + P + key; }
std::string missing(const std::string& key) { return "inference: missing metadata " + key; }

// Every deepseek41 key removed in turn: refused as missing by name, or taken at the default the format documents.
void removed_keys() {
    const gguf::GGUFModel base = fork();
    const std::map<std::string, std::string> defaults = {
        {P + "attention.value_length", ""},  // the key width
        {P + "hash_layer_count", ""},        // no hash-routed layers
        {P + "attention.candidate_source_layer_id", "inference: candidate metadata without " + P + "attention.candidate_source_layer_id"},
    };
    size_t keys = 0;
    for (const auto& kv : base.kv) {
        if (kv.first.compare(0, P.size(), P)) continue;
        ++keys;
        const gguf::GGUFModel m = fork([&](gguf::GGUFModel& f) { drop(f, kv.first); });
        const auto d = defaults.find(kv.first);
        if (d != defaults.end() && d->second.empty()) {
            plans(m);
            require(true, kv.first + " removed takes its default");
        } else {
            refuses(kv.first + " removed", d != defaults.end() ? d->second : missing(kv.first), [&] { config_of(m); });
        }
    }
    require(keys == 53, "the fork file holds the 1017 file's 53 deepseek41 keys, not " + std::to_string(keys));
    const auto c = config_of(fork([](gguf::GGUFModel& f) {
        for (const char* k : {"attention.candidate_source_layer_id", "attention.candidate_block_size", "attention.candidate_topk_blocks"}) drop(f, P + k);
    }));
    require(c.candidate_source == -1, "no candidate keys turn the candidate blocks off");
}

// Each key the math holds to one value, at another value, and the keys' types.
void held_values() {
    const auto at = [](const std::string& key, gguf::MetaValue v) { return fork([&](gguf::GGUFModel& f) { put(f, P + key, v); }); };
    const auto u32 = [](uint64_t n) { return scalar(gguf::V_UINT32, n); };
    for (const auto& [key, v] : std::vector<std::pair<std::string, gguf::MetaValue>>{
             {"attention.head_count_kv", u32(2)}, {"attention.value_length", u32(16)}, {"expert_gating_func", u32(1)},
             {"hash_layer_count", u32(3)}, {"rope.scaling.type", text("linear")}, {"rope.scaling.type", u32(1)},
             {"expert_weights_norm", scalar(gguf::V_BOOL, 0)}, {"expert_shared_count", u32(2)},
             {"attention.compress_ratios", array(gguf::V_INT32, {0, 0, 2, 2, 2, 1, 1})},
             {"attention.compress_ratios", array(gguf::V_INT32, {0, 0, 2, 2, 2, 1, 1, 1, 0, 1})},
             {"swiglu_clamp_exp", reals({1, 1, 1})}, {"swiglu_clamp_shexp", reals({1, 1, 1, 1, 1, 1, 1, 1, 1})}})
        refuses(key + " at another value", unsupported(key), [&, key = key, v = v] { config_of(at(key, v)); });
    const auto tail = config_of(at("attention.compress_ratios", array(gguf::V_INT32, {0, 0, 2, 2, 2, 1, 1, 1, 0, 0, 0})));
    require(tail.compress_ratios.size() == 8, "a tail of zeros past the blocks is taken and left out");

    gguf::MetaValue ints = array(gguf::V_INT32, {1, 1, 1, 1, 1, 1, 1, 1});
    gguf::MetaValue inf = reals(std::vector<double>(8, 1.0));
    const float infinity = INFINITY;
    std::memcpy(&inf.arr[3].fb, &infinity, sizeof(infinity));
    for (const auto& [key, v, why] : std::vector<std::tuple<std::string, gguf::MetaValue, std::string>>{
             {"block_count", text("8"), "invalid integer type "}, {"rope.freq_base", u32(10000), "invalid floating-point type "},
             {"expert_weights_norm", u32(1), "invalid boolean type "}, {"attention.compress_ratios", u32(0), "invalid array type "},
             {"engram.primes", array(gguf::V_INT32, {41}), "invalid uint64 array type "},
             {"swiglu_clamp_exp", ints, "invalid floating-point type "}, {"swiglu_clamp_exp", inf, "invalid float "},
             {"attention.kv_source_layer_ids", u32(2), "invalid array type "},
             {"engram.token_map", array(gguf::V_INT32, {uint64_t(-1)}), "integer outside supported range "},
             {"embedding_length", u32(0), "integer outside supported range "},
             {"rope.scaling.factor", f32(0), "invalid positive float "}})
        refuses(key + " malformed", "inference: " + why + P + key, [&, key = key, v = v] { config_of(at(key, v)); });
}

// Each rule of check_config broken once, through the file where a file can break it and through the configuration otherwise.
void rules() {
    using infer::deepseek4::Config;
    const auto ids = [](const std::string& key, std::vector<uint64_t> v, uint32_t type = gguf::V_UINT32) {
        return [=](gguf::GGUFModel& f) { put(f, P + key, array(type, v)); };
    };
    const auto both = [](std::function<void(gguf::GGUFModel&)> a, std::function<void(gguf::GGUFModel&)> b) {
        return [=](gguf::GGUFModel& f) { a(f); b(f); };
    };
    const auto ratios = [&](std::vector<uint64_t> v) { return ids("attention.compress_ratios", v, gguf::V_INT32); };
    const auto u32 = [](const std::string& key, uint64_t n) { return [=](gguf::GGUFModel& f) { put(f, P + key, scalar(gguf::V_UINT32, n)); }; };
    const std::vector<std::tuple<std::string, std::function<void(gguf::GGUFModel&)>, std::string>> cases = {
        {"KV sources out of order", ids("attention.kv_source_layer_ids", {4, 2, 5}), "the KV source layers must be ascending distinct layers of the model"},
        {"an index source past the blocks", ids("attention.index_source_layer_ids", {2, 4, 5, 8}), "the index source layers must be ascending distinct layers of the model"},
        {"an Engram layer twice", ids("engram.layer_ids", {1, 1}, gguf::V_INT32), "the Engram layers must be ascending distinct layers of the model"},
        {"a KV source without a ratio", both(ids("attention.kv_source_layer_ids", {1, 2, 4, 5}), ids("attention.index_source_layer_ids", {1, 2, 4, 5, 7})),
         "source layer 1 has no compression ratio"},
        {"an index source without a ratio", ids("attention.index_source_layer_ids", {0, 2, 4, 5, 7}), "source layer 0 has no compression ratio"},
        {"a reader before its source", ratios({0, 2, 2, 2, 2, 1, 1, 1}), "compressed layer 1 has no KV source of its ratio at or before it"},
        {"a reader of another ratio", ratios({0, 0, 2, 1, 2, 1, 1, 1}), "compressed layer 3 has no KV source of its ratio at or before it"},
        {"a KV source that is no index source", ids("attention.index_source_layer_ids", {4, 5, 7}), "KV source layer 2 is not an index source"},
        {"a candidate source that is no index source", u32("attention.candidate_source_layer_id", 6), "the candidate source layer is not an index source"},
        {"a candidate source past the blocks", u32("attention.candidate_source_layer_id", 9), "the candidate source layer is not an index source"},
        {"candidates read at another ratio", u32("attention.candidate_source_layer_id", 4), "index source layer 5 reads candidates of another ratio"},
        {"more experts a token than a layer has", u32("expert_used_count", 5), "more experts per token than the layer has"},
        {"an odd rotary width", u32("rope.dimension_count", 7), "invalid rope base, width or context"},  // the rope owner refuses it first
        {"a rotary width past the indexer head", u32("attention.indexer.key_length", 4), "invalid rotary width, which must be even and at most the head and indexer head widths"},
        {"output groups that do not divide the heads", u32("attention.output_group_count", 3), "the output groups do not divide the attention heads' width"},
        {"an Engram n-gram of one token", u32("engram.max_ngram_size", 1), "invalid Engram dimensions"},
        {"a pad id past the vocabulary", u32("engram.pad_token_id", 128), "the Engram pad id is outside the vocabulary"},
        {"one table size for two layers", ids("engram.num_embeddings", {304}, gguf::V_UINT64), "Engram array lengths do not match its layers and heads"},
        {"a prime short", ids("engram.primes", std::vector<uint64_t>(11, 41), gguf::V_UINT64), "Engram array lengths do not match its layers and heads"},
        {"an offset short", ids("engram.offsets", std::vector<uint64_t>(11, 0), gguf::V_UINT64), "Engram array lengths do not match its layers and heads"},
        {"a multiplier short", ids("engram.multipliers", std::vector<uint64_t>(7, 1), gguf::V_UINT64), "Engram array lengths do not match its layers and heads"},
        {"offsets not from 0", ids("engram.offsets", {1, 41, 84, 131, 184, 243, 0, 67, 138, 211, 290, 373}, gguf::V_UINT64), "an Engram layer's offsets do not start at 0"},
        {"a head past its table", ids("engram.num_embeddings", {303, 462}, gguf::V_UINT64), "an Engram head's rows lie outside its table"},
        {"an empty table", ids("engram.num_embeddings", {0, 462}, gguf::V_UINT64), "invalid Engram table rows"},
        {"a token map short", [](gguf::GGUFModel& f) { put(f, P + "engram.token_map", array(gguf::V_INT32, std::vector<uint64_t>(golden.token_map.begin(), golden.token_map.end() - 1))); },
         "the Engram token map does not cover the vocabulary"},
        {"a token map id past the compressed ids", [](gguf::GGUFModel& f) {
             std::vector<uint64_t> map = golden.token_map;
             map[7] = golden["engram_compressed_vocab_size"];
             put(f, P + "engram.token_map", array(gguf::V_INT32, map));
         }, "an Engram token map id is outside the compressed vocabulary"},
        {"a negative SwiGLU clamp", [](gguf::GGUFModel& f) { put(f, P + "swiglu_clamp_shexp", reals({1, 1, 1, 1, -1, 1, 1, 1})); },
         "invalid compression ratio or SwiGLU clamp of layer 4"},
    };
    for (const auto& [what, edit, why] : cases) refuses(what, "inference: " + why, [&, edit = edit] { config_of(fork(edit)); });
    // Rules a GGUF reader cannot reach, since its integer keys are positive, but another format's reader may.
    const Config good = config_of(fork());
    for (const auto& [what, edit, why] : std::vector<std::tuple<std::string, std::function<void(Config&)>, std::string>>{
             {"a candidate block size of 0", [](Config& c) { c.candidate_block = 0; }, "candidate blocks need a positive block size and count"},
             {"candidate blocks without a source", [](Config& c) { c.candidate_source = -1; }, "candidate blocks without a candidate source layer"},
             {"no blocks", [](Config& c) { c.n_layer = 0; }, "a model without decoder layers"},
             {"no indexer heads", [](Config& c) { c.index_heads = 0; }, "invalid DeepSeek-V4.1 dimensions"},
             {"a NaN epsilon", [](Config& c) { c.rms_eps = NAN; }, "invalid DeepSeek-V4.1 floating-point configuration"},
             {"ratios of another length", [](Config& c) { c.compress_ratios.pop_back(); }, "invalid DeepSeek-V4.1 layer metadata length"},
             {"a context past an allocation", [](Config& c) { c.context_length = 2147483647; c.rope_dim = 8; c.hc_count = 1 << 20; c.n_embd = 1 << 12; },
              "DeepSeek-V4.1 dimensions or context exceed allocation limit"}}) {
        Config c = good;
        edit(c);
        refuses(what, "inference: " + why, [&] { infer::deepseek4::check_config(c); });
    }
}

// A tensor of a kind its layer does not read, and a role without its tensor.
void tensors() {
    const auto added = [](const std::string& name, std::vector<uint64_t> ne) { return [=](gguf::GGUFModel& f) { add_tensor(f, name, ne); }; };
    const std::string kind = "inference: a tensor its layer's kind does not read ";
    for (const auto& [what, edit, why] : std::vector<std::tuple<std::string, std::function<void(gguf::GGUFModel&)>, std::string>>{
             {"a compressor on a ratio-0 layer", added("blk.0.attn_compressor_kv.weight", {64, 32}), kind + "blk.0.attn_compressor_kv.weight"},
             {"a compressor's gate on a ratio-1 source", added("blk.5.attn_compressor_gate.weight", {64, 32}), kind + "blk.5.attn_compressor_gate.weight"},
             {"a compressor on a reader", added("blk.3.attn_compressor_norm.weight", {32}), kind + "blk.3.attn_compressor_norm.weight"},
             {"an indexer on a layer that is no index source", added("blk.3.indexer.proj.weight", {64, 8}), kind + "blk.3.indexer.proj.weight"},
             {"index keys on an index source that owns none", added("blk.7.indexer_compressor_kv.weight", {32, 32}), kind + "blk.7.indexer_compressor_kv.weight"},
             {"Engram outside its layers", added("blk.0.engram_wkv.weight", {192, 320}), kind + "blk.0.engram_wkv.weight"},
             {"a missing router", [](gguf::GGUFModel& f) { drop_tensor(f, "blk.2.ffn_gate_inp.weight"); }, "inference: missing tensor blk.2.ffn_gate_inp.weight"},
             {"a missing head", [](gguf::GGUFModel& f) { drop_tensor(f, "output.weight"); }, "inference: missing tensor output.weight"},
             {"a missing Engram key norm", [](gguf::GGUFModel& f) { drop_tensor(f, "blk.4.engram_k.weight"); }, "inference: missing tensor blk.4.engram_k.weight"},
             {"a missing index key norm", [](gguf::GGUFModel& f) { drop_tensor(f, "blk.2.indexer_compressor_norm.weight"); }, "inference: missing tensor blk.2.indexer_compressor_norm.weight"},
             {"an Engram table of other rows", [](gguf::GGUFModel& f) {
                  for (auto& t : f.tensors) if (t.name == "blk.1.engram_embed.weight") t.ne[1] = 303;
              }, "inference: blk.1.engram_embed.weight does not hold deepseek41.engram.num_embeddings rows"}})
        refuses(what, why, [&, edit = edit] { plans(fork(edit)); });
    refuses("no embedding", "inference: missing tensor token_embd.weight", [] {
        reads(fork([](gguf::GGUFModel& f) { drop_tensor(f, "token_embd.weight"); }));
    });
}

// The upstream layout, refused by its key, and a file holding both layouts' keys.
void layouts() {
    refuses("the upstream layout", unsupported("ple.layers"), [] {
        reads(fork([](gguf::GGUFModel& f) {
            for (const char* k : {"engram.layer_ids", "engram.head_dim", "engram.n_heads", "engram.max_ngram_size", "engram.num_embeddings",
                                  "engram.primes", "engram.offsets", "engram.multipliers", "engram.compressed_vocab_size"}) drop(f, P + k);
            put(f, P + "ple.layers", array(gguf::V_UINT32, golden.engram_layers));
        }));
    });
    refuses("both layouts in one file", "inference: unsupported metadata deepseek41.ple.layers beside deepseek41.engram.layer_ids", [] {
        reads(fork([](gguf::GGUFModel& f) { put(f, P + "ple.layers", array(gguf::V_UINT32, golden.engram_layers)); }));
    });
}

// The tiny file's eight layers against the table of the review of 2026-11-05 16:01, and the plan of each.
// The 1214 release's chat template, byte for byte, gives the plan the grounding texts as kept (ModelPlan::literal_text); a file without it, or with a byte more, gives none.
void literal_text(const std::filesystem::path& data) {
    std::ifstream in(data / "deepseek41-1214" / "chat_template.jinja", std::ios::binary);
    require(bool(in), "tests/data/deepseek41-1214/chat_template.jinja opens");
    const std::string source{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    const auto with = [](const std::string& text) {
        return fork([&](gguf::GGUFModel& m) {
            gguf::MetaValue v;
            v.vtype = gguf::V_STRING;
            v.s = text;
            put(m, "tokenizer.chat_template", v);
        });
    };
    const auto kept = [](const gguf::GGUFModel& m) { return built(infer::gguf_weights(m)).literal_text; };
    require(!kept(fork()), "a file without a chat template reads control text whole");
    const auto texts = kept(with(source));
    require(texts && *texts == infer::deepseek4::grounding_texts() && texts->size() == 8, "the 1214 template keeps the eight grounding texts");
    require(!kept(with(source + "\n")), "a template differing from the 1214 one by a byte reads control text whole");
}

// The widest mixer's floats an arena row holds at a KV budget of `positions`: Engram adds its rows to the streams before the attention writes one, so the wider of the two.
size_t mixer_row(size_t positions) {
    const auto g = [](const char* k) { return size_t(golden[k]); };
    const size_t engram = g("engram_n_heads") * (g("engram_max_ngram_size") - 1) * g("engram_head_dim") + (3 * g("hc_mult") + 1) * g("dim");
    const size_t attention = g("q_lora_rank") + 2 * g("n_heads") * g("head_dim") + g("head_dim") + g("window_size") + g("o_groups") * (1 + g("o_lora_rank")) +
                             3 * g("head_dim") + g("index_head_dim") + g("index_n_heads") * (g("index_head_dim") + 1) + positions;
    return std::max(engram, attention);
}

void plan() {
    const gguf::GGUFModel m = fork();
    const infer::ModelWeights w = infer::gguf_weights(m);
    const auto table = infer::deepseek4::layer_table(config_of(m));
    struct Row { int ratio; bool kv, index, keys, candidates, uses, engram; int source; };
    const Row want[] = {
        {0, false, false, false, false, false, false, -1},  // the window alone
        {0, false, false, false, false, false, true, -1},   // the window with Engram
        {2, true, true, true, false, false, false, 2},      // KV and index source owning its keys
        {2, false, false, false, false, false, false, 2},   // a ratio-2 reader
        {2, true, true, true, false, false, true, 4},       // KV and index source with Engram
        {1, true, true, true, true, false, false, 5},       // KV and index source, the candidate source, at ratio 1
        {1, false, false, false, false, false, false, 5},   // a ratio-1 reader
        {1, false, true, false, false, true, false, 5},     // an index source without keys reading the candidates
    };
    require(table.size() == 8, "eight layers");
    for (size_t l = 0; l < 8; ++l) {
        const auto& t = table[l];
        const Row& r = want[l];
        require(t.ratio == r.ratio && t.kv_source == r.kv && t.index_source == r.index && t.owns_keys == r.keys &&
                    t.candidate_source == r.candidates && t.uses_candidates == r.uses && t.engram == r.engram && t.source == r.source,
                "layer " + std::to_string(l) + "'s place among the sources");
    }
    using namespace infer::deepseek4;
    const infer::ModelPlan p = built(w);
    const uint8_t kinds[] = {0, runs_engram, reads_compressed | compresses_kv | runs_indexer | owns_index_keys, reads_compressed,
                             reads_compressed | compresses_kv | runs_indexer | owns_index_keys | runs_engram,
                             reads_compressed | compresses_kv | runs_indexer | owns_index_keys | picks_candidates, reads_compressed,
                             reads_compressed | runs_indexer | reads_candidates};
    const uint64_t hc = golden["hc_mult"], d = golden["dim"], heads = (golden["engram_max_ngram_size"] - 1) * golden["engram_n_heads"];
    const infer::TensorIndex index(w.tensors);
    size_t roles = p.pass.size();
    for (const infer::Role& role : p.pass) require(infer::role_fits(role, index.view(index.at(role.name)).shape, index.view(index.at(role.name)).type), role.name + " fits its role");
    for (size_t l = 0; l < 8; ++l) {
        const infer::LayerPlan& layer = p.layers[l];
        require(layer.kind == kinds[l], "layer " + std::to_string(l) + "'s kind");
        // Entries: the window ring of window + H rows with H the window, the open group's kv and score rows on a ratio-2 source, and a source's pooled entry and index key.
        const size_t window = golden["window_size"], dim = golden["head_dim"], key = golden["index_head_dim"];
        const size_t ratio = size_t(table[l].ratio), tail = 2 * window * dim + (table[l].kv_source && ratio > 1 ? (ratio + window) * 2 * dim : 0);
        require(layer.cache == infer::Cache::entries && layer.routed && layer.headroom == window && layer.state_tail == tail && !layer.kv_aux,
                "layer " + std::to_string(l) + " keeps entries with its rings");
        require(layer.kv_pool == (table[l].kv_source ? ratio : 0) && layer.kv_pool_width == (table[l].kv_source ? dim + key : 0),
                "layer " + std::to_string(l) + "'s pooled rows");
        // The tiny file's readers 3, 6 and 7 take their entries and keys from sources 2, 5 and 5.
        const int sources[8] = {-1, -1, -1, 2, -1, -1, 5, 5};
        require(layer.entry_source == sources[l] && (sources[l] < 0 || table[size_t(sources[l])].owns_keys) &&
                    layer.entry_source == (table[l].ratio && !table[l].kv_source ? table[l].source : -1),
                "layer " + std::to_string(l) + "'s entry source");
        require(layer.token_history == (table[l].engram ? size_t(golden["engram_max_ngram_size"]) - 1 : 0) &&
                    layer.token_padding == (table[l].engram ? uint32_t(golden["engram_pad_id"]) : 0),
                "layer " + std::to_string(l) + "'s token history");
        require(layer.lookup.has_value() == table[l].engram && (!layer.lookup || (layer.lookup->role == engram_embed && layer.lookup->rows == heads)),
                "layer " + std::to_string(l) + "'s Engram lookup");
        for (const infer::Role& role : layer.roles) {
            const infer::TensorView& t = index.view(index.at(role.name));
            require(infer::role_fits(role, t.shape, t.type), role.name + " fits its role");
            require(role.name.rfind("blk." + std::to_string(l) + ".", 0) == 0, role.name + " is its layer's");
        }
        roles += layer.roles.size();
    }
    require(roles == w.tensors.size() + golden.engram_layers.size(), "every tensor of the file is a role of the plan, engram_wkv two");
    for (const char* name : {"blk.0.attn_sinks.weight", "blk.0.exp_probs_b.bias", "blk.0.hc_attn_base.weight", "blk.0.hc_ffn_scale.weight"})
        for (const infer::Role& role : p.layers[0].roles)
            if (role.name == name) require(role.kind == infer::RoleKind::norm, std::string(name) + " is a norm role");
    for (const infer::Role& role : p.layers[1].roles) {
        if (role.name == "blk.1.hc_attn_fn.weight") require(role.kind == infer::RoleKind::matrix && role.in == hc * d && role.out == (2 + hc) * hc, "hc_attn_fn is a product matrix, so a fit counts a padded copy a backend keeps of it");
        if (role.name == "blk.1.engram_embed.weight") require(role.kind == infer::RoleKind::gather && role.out == 304, "engram_embed is gathered");
        if (role.name == "blk.1.engram_wkv.weight")
            require(role.kind == infer::RoleKind::matrix && role.tensor_rows == d * (hc + 1) &&
                        (role.id == infer::deepseek4::engram_key ? role.first_row == 0 && role.out == hc * d : role.first_row == hc * d && role.out == d),
                    "engram_wkv's key rows and value row are two runs of the one tensor");
        if (role.name == "blk.1.engram_q.weight" || role.name == "blk.1.engram_k.weight")
            require(role.kind == infer::RoleKind::source && role.in == d && role.out == hc, role.name + " is a source of the norm table");
    }
    const size_t ctx = golden["max_seq_len"], rd = golden["rope_head_dim"];
    const size_t hd = size_t(golden["n_heads"]) * size_t(golden["head_dim"]), groups = golden["o_groups"], window = golden["window_size"];
    const std::vector<size_t> slots{hc * d, hc, hc, (2 + hc) * hc, hc, hc * hc, d, hc * d, hc, d, golden["q_lora_rank"], hd, golden["head_dim"], hd, window, groups,
                                    groups * size_t(golden["o_lora_rank"]), d, golden["n_routed_experts"], golden["n_activated_experts"],
                                    golden["n_activated_experts"], (size_t(golden["n_activated_experts"]) + 1) * size_t(golden["moe_inter_dim"]),
                                    (size_t(golden["n_activated_experts"]) + 1) * size_t(golden["moe_inter_dim"]),
                                    (size_t(golden["n_activated_experts"]) + 1) * size_t(golden["moe_inter_dim"]),
                                    heads * size_t(golden["engram_head_dim"]), hc * d, d, hc * d, hc * d, golden["head_dim"], golden["head_dim"],
                                    golden["head_dim"], golden["index_head_dim"], size_t(golden["head_dim"]) + size_t(golden["index_head_dim"]),
                                    size_t(golden["index_n_heads"]) * size_t(golden["index_head_dim"]), golden["index_n_heads"], ctx, index_lengths(), golden["index_topk"], golden["candidate_topk_blocks"], 0};
    require(p.residual == hc * d && p.embed_copies == hc && p.context_length == ctx && p.slots == slots &&
                p.vocab == golden["vocab_size"] && p.index_width == std::max(size_t(heads), window) && !p.kv_heads && !p.head_dim,
            "the residual of the streams, the context, the hyper-connection, window attention, FFN, Engram, compressor, indexer and candidate slots, no routing bias slot without exp_probs_b_vl, and the index scratch of the lookup and the window");
    std::vector<size_t> tables(4, 0);
    tables.push_back(hc * d);
    tables.push_back(hc);
    tables.push_back(groups);
    tables.push_back(d);
    tables.insert(tables.end(), golden.engram_layers.size(), d * hc);
    require(p.tables == tables && p.table_steps == std::vector<size_t>(4, rd / 2),
            "the cosines and sines of two ropes a position, the ones table, the first pre, the group ids, the FFN's zero row and an Engram layer's norm table each");
    require(p.position_slots.size() == 1 && p.position_slots[0].slot == infer::deepseek4::index_scores && p.position_slots[0].per == 1 && !p.position_slots[0].least, "the index scores a float a position at the least ratio, 1");
}

// The runtime's footprint over the plan: each layer's tensors once, the Engram tables resident since no row source is given, the tables, slot 0, the index scratch, and each layer's entries against a sum written here.
void footprint() {
    const gguf::GGUFModel m = fork();
    const infer::ModelWeights w = infer::gguf_weights(m);
    const infer::ModelPlan p = infer::plan_model(w);
    infer::ModelOptions options;
    options.state_slots = 3;
    options.checkpoint_slots = 2;
    const infer::Footprint fp = infer::footprint(w, p, options);
    std::vector<size_t> bytes(8, 0);
    size_t embedding = 0, output = 0, norm = 0;
    for (const auto& t : w.tensors) {
        if (t.name == "token_embd.weight") embedding = t.bytes;
        else if (t.name == "output.weight") output = t.bytes;
        else if (t.name == "output_norm.weight") norm = t.bytes;
        else if (t.name.find(".engram_q.") == std::string::npos && t.name.find(".engram_k.") == std::string::npos) bytes.at(size_t(std::stoul(t.name.substr(4)))) += t.bytes;
    }
    for (size_t l = 0; l < 8; ++l) {
        size_t sum = 0;
        for (const infer::Matrix& x : fp.layers[l]) sum += x.bytes;
        require(sum == bytes[l], "layer " + std::to_string(l) + "'s weights counted once each");
        require(!fp.lookups[l].rows_per_token, "layer " + std::to_string(l) + " counts no row source");
    }
    // The tiny file's ratios 0 0 2 2 2 1 1 1 and KV sources 2, 4 and 5: a ring of 256 rows of 32 in each of 5 slots, 130 kv and 130 score rows more at ratio 2.
    // A source's 64-float pooled rows over the 256-token context, one each 2 positions or each one.
    const size_t ring = 256 * 32, group = 130 * 2 * 32;
    const size_t want[8] = {5 * ring, 5 * ring, 5 * (ring + group) + 128 * 64, 5 * ring, 5 * (ring + group) + 128 * 64, 5 * ring + 256 * 64, 5 * ring, 5 * ring};
    for (size_t l = 0; l < 8; ++l) require(fp.cache[l] == want[l] * sizeof(float), "layer " + std::to_string(l) + "'s entries counted as their slots and pooled rows");
    const size_t pool2 = 128 * 64 * sizeof(float), pool5 = 256 * 64 * sizeof(float);
    require(fp.reads == std::vector<int>{-1, -1, -1, 2, -1, -1, 5, 5} && fp.pooled == std::vector<size_t>{0, 0, pool2, 0, pool2, pool5, 0, 0},
            "the fit holds each reader's source and each source's pooled rows");
    // Two stages cut at layer 3 charge the second a replica of source 2's rows, which reader 3 reads there; source 5's readers share its stage and take none, and a cut at 6 charges source 5's instead.
    infer::DeviceBudget d;
    d.name = "cpu";
    d.bytes = size_t(1) << 32;
    const auto sum = [&](size_t a, size_t b) {
        size_t s = 0;
        for (size_t l = a; l < b; ++l) s += fp.cache[l];
        return s;
    };
    const infer::LayerSplit at3 = infer::split_layers(fp, {d, d}, 4, {3, 5}), at6 = infer::split_layers(fp, {d, d}, 4, {6, 2});
    require(at3.stages.at(0).cache == sum(0, 3) && at3.stages.at(1).cache == sum(3, 8) + pool2, "a cut at layer 3 charges the second stage source 2's replica once");
    require(at6.stages.at(0).cache == sum(0, 6) && at6.stages.at(1).cache == sum(6, 8) + pool5, "a cut at layer 6 charges the second stage source 5's replica once");
    require(fp.host_state == 2 * (5 * 3) * sizeof(uint32_t), "each Engram layer's three preceding ids in every slot");
    // Settled to native, the default (docs/DEEPSEEK4.md, section 4.3): a ring row of 32 values is one 33-byte FP8 block in 9 words, the open group's 8320 floats padded to 925 rows of 9.
    // A pooled row is two 9-byte FP4 entry blocks in 5 words, then a 17-byte MXFP4 key block in 5; settling back to f32 restores the F32 widths.
    infer::ModelPlan settled = p;
    infer::ModelOptions given = options;
    infer::settle_cache(settled, given);
    require(settled.native && given.kv_k == backend::KVType::native && given.kv_v == backend::KVType::native, "a plan that declares its format settles to native by default");
    const infer::Footprint nf = infer::footprint(w, settled, given);
    const size_t nring = 256 * 9, ngroup = 925 * 9, npool = 10;
    const size_t packed[8] = {5 * nring, 5 * nring, 5 * (nring + ngroup) + 128 * npool, 5 * nring, 5 * (nring + ngroup) + 128 * npool, 5 * nring + 256 * npool, 5 * nring,
                              5 * nring};
    for (size_t l = 0; l < 8; ++l) require(nf.cache[l] == packed[l] * sizeof(float), "layer " + std::to_string(l) + "'s entries counted at the packed sizes");
    infer::ModelOptions f32 = options;
    f32.kv_k = f32.kv_v = backend::KVType::f32;
    f32.kv_k_given = f32.kv_v_given = true;
    infer::settle_cache(settled, f32);
    require(!settled.native && infer::footprint(w, settled, f32).cache == fp.cache, "a plan settled back to f32 counts the F32 widths");
    const size_t ctx = golden["max_seq_len"], rd = golden["rope_head_dim"], R = golden["hc_mult"] * golden["dim"];
    const size_t norms = golden.engram_layers.size() * R;
    require(fp.embedding.bytes == embedding && fp.output.bytes == output && fp.output_norm.bytes == norm && !fp.tied && fp.head_aux.empty(), "the pass's weights");
    const size_t groups = golden["o_groups"], window = golden["window_size"];
    // The rows a mixer, a feed-forward and the head each write and read alone are never alive together, so an arena row holds the widest of the three beside the slots that outlive a call.
    const size_t hc = golden["hc_mult"], mixer = mixer_row(ctx);
    const size_t ffn = 3 * (size_t(golden["n_activated_experts"]) + 1) * size_t(golden["moe_inter_dim"]), head = R + hc + size_t(golden["dim"]);
    const size_t slots = R + 3 * hc + (2 + hc) * hc + hc * hc + 2 * size_t(golden["dim"]) + size_t(golden["n_routed_experts"]) + 2 * size_t(golden["n_activated_experts"]) +
                       size_t(golden["head_dim"]) + size_t(golden["index_head_dim"]) + index_lengths() + size_t(golden["index_topk"]) + size_t(golden["candidate_topk_blocks"]) + std::max({mixer, ffn, head});
    require(fp.tables == (2 * ctx * rd + R + norms + hc + groups + size_t(golden["dim"])) * sizeof(float) && fp.activations_per_row == slots * sizeof(float) &&
                fp.handoff_per_row == (R + 2 * hc + size_t(golden["head_dim"]) + size_t(golden["index_head_dim"]) + size_t(golden["index_topk"]) + size_t(golden["candidate_topk_blocks"])) * sizeof(float) && fp.host_scratch_per_row == window * sizeof(uint32_t),
            "the tables, the slots, the handoff row with the carried slots and the index scratch");
    // In an arena of more rows than a part's, Engram's slots follow each other from the byte the mixer's first slot starts at and end inside the kind, past every slot that outlives a call.
    namespace ds = infer::deepseek4;
    const size_t own[] = {ds::engram_rows, ds::engram_keys, ds::engram_value_row, ds::engram_streams, ds::engram_gated};
    const infer::ArenaRows held{64, 8, 32, 8};
    std::vector<size_t> at;
    const size_t end = infer::arena_offsets(p, held, 64, at);
    const auto bytes_of = [&](size_t s, size_t rows) { return (rows * p.slots[s] * sizeof(float) + 63) / 64 * 64; };
    size_t next = at.at(ds::q_lora);
    for (size_t s : own) {
        require(at[s] == next, "Engram slot " + std::to_string(s) + " starts at byte " + std::to_string(at[s]) + ", not " + std::to_string(next) + " over the attention's");
        next += bytes_of(s, held.parts);
    }
    require(next <= end, "Engram's slots end inside the arena");
    // On a device whose kernels read a buffer from every 256th byte alone, each slot starts on one, inside the bytes the fit prices for the arena.
    for (const size_t align : {size_t(64), size_t(256)}) {
        const infer::ArenaRows whole{64, 64, 64, 64};
        std::vector<size_t> on;
        const size_t takes = infer::arena_offsets(p, whole, align, on);
        for (size_t s = 0; s < on.size(); ++s) require(on[s] % align == 0, "slot " + std::to_string(s) + " starts at byte " + std::to_string(on[s]) + ", off " + std::to_string(align));
        infer::Footprint one;
        one.activations_per_row = infer::arena_floats(p, {1, 1, 1, 1}) * sizeof(float);
        one.activation_slots = p.slots.size();
        const size_t priced = infer::arena_bytes(one, whole.rows, 0, align, {});
        require(takes <= priced, "an arena of " + std::to_string(takes) + " bytes on slots of " + std::to_string(align) + ", past the " + std::to_string(priced) + " priced");
    }
    for (size_t s = 0; s < p.slots.size(); ++s)
        if (infer::row_slot(p, s)) require(at[s] + bytes_of(s, held.rows) <= at[ds::q_lora], "slot " + std::to_string(s) + " of the pass's rows ends before the slots that share memory");
}

// The tables and the index scores cover the positions the KV budget reaches, inside the fit's search: a device too small for them at the whole context holds a budget between half and the whole, and a pass past it is refused.
void positions() {
    const gguf::GGUFModel m = fork();
    const infer::ModelWeights w = infer::gguf_weights(m);
    const infer::ModelPlan p = infer::plan_model(w);
    const size_t ctx = golden["max_seq_len"], rd = golden["rope_head_dim"], half = ctx / 2, rows = 512;
    infer::ModelOptions whole, halved;
    halved.kv_tokens = half;
    const infer::Footprint a = infer::footprint(w, p, whole), b = infer::footprint(w, p, halved);
    require(a.tables - b.tables == 2 * half * rd * sizeof(float) && a.activations_per_row - b.activations_per_row == (mixer_row(ctx) - mixer_row(half)) * sizeof(float),
            "the four rope tables and the index scores row not sized by the budget");
    const auto device = [](size_t room) {
        auto d = std::make_shared<Room>();
        d->room = room;
        d->set_threads(1);
        return std::vector<backend::BackendPtr>{d};
    };
    infer::PlacementRequest request;
    request.names = {"device"};
    request.ubatch = int(rows);
    // The least rooms the footprint gives half and the whole budget; the placement charges a mark's rows and the lookup rows beside it. Rooms past the half's go by half gaps, less than the range of rooms that holds half and not the whole.
    const auto least = [&](const infer::Footprint& fp) {
        const auto holds = [&](size_t room) {
            infer::DeviceBudget d;
            d.name = "device";
            d.bytes = room;
            try {
                infer::split_layers(fp, {d}, rows);
                return true;
            } catch (const std::runtime_error&) {
                return false;
            }
        };
        size_t lo = 1, hi = size_t(1) << 34;
        while (hi - lo > 1) {
            const size_t mid = lo + (hi - lo) / 2;
            (holds(mid) ? hi : lo) = mid;
        }
        return hi;
    };
    const size_t half_room = least(b), gap = least(a) - half_room;
    require(gap > 0, "the whole budget's footprint is not larger than half's");
    std::optional<infer::PlacedModel> placed;
    for (size_t i = 1; i <= 16 && !placed; ++i) {
        try {
            placed = infer::place_model(w, device(half_room + i * gap / 2), request, whole);
        } catch (const std::runtime_error&) {
        }
    }
    require(placed.has_value(), "no room past half the budget's footprint placed the model");
    const size_t total = placed->model->kv_tokens_total();
    require(total >= half && total < ctx && placed->model->positions() == total, "the fit did not settle between half and the whole budget with tables to match");
    std::vector<uint32_t> ids(total + 1, 1);
    refuses("a prompt past the covered positions", "inference: context length exceeded (" + std::to_string(total) + " tokens)", [&] { placed->model->prefill(ids); });
    bool refused = false;
    try { infer::place_model(w, device(half_room / 4), request, whole); } catch (const std::runtime_error& e) { refused = std::string(e.what()).rfind("placement: ", 0) == 0; }
    require(refused, "a device too small for one block not refused by the placement");
}

// A device that caches experts, guesses from BF16 routers alone where `guesses`, and counts what its device buffers take in units of 256 bytes.
struct GuessCard : SteppedCache {
    bool guesses = false;
    size_t made = 0;
    size_t mixer = kMixer;   // what a buffer of a layer's mixer rows takes, the largest a guess copies
    bool in_units = false;   // a weight is priced in the units its buffer takes, as a GPU prices it
    bool nets = false;       // says it runs the end net, whose buffers a load makes without a kernel
    static constexpr size_t kMixer = 4096;
    size_t allocation_bytes(size_t bytes) const override { return bytes == kMixer ? mixer : (bytes + 255) / 256 * 256; }
    size_t resident_bytes(uint32_t, size_t, size_t, size_t bytes, bool, bool, backend::MatrixReader) const override { return in_units ? allocation_bytes(bytes) : bytes; }
    size_t memory_kept(size_t) const override { return 0; }   // as a GPU, no share of its room, so a byte charged is a byte of room
    bool asks_net() const override { return nets; }
    bool takes_guess(const backend::ExpertAhead& a, size_t) override { return guesses && a.router.type == quant::GGML_TYPE_BF16; }
    backend::BufferPtr alloc(size_t bytes, backend::Memory where) override {
        if (where == backend::Memory::device) made += allocation_bytes(bytes);
        return SteppedCache::alloc(bytes, where);
    }
};

// The fork fixture over cards of given rooms, its experts read from a file and cached on the cards, the routers of the layers from `bf16` on in BF16 and those before in F32.
struct GuessPlans {
    const gguf::GGUFModel m;
    const infer::ModelWeights w;
    const WeightsFile file;
    infer::ModelOptions options;
    infer::PlacementRequest request;
    bool in_units = false;   // GuessCard::in_units and nets of every card
    static constexpr size_t kRoomy = size_t(1) << 26;
    GuessPlans(const std::string& name, size_t bf16, std::vector<int> shares)
        : m(fork([&](gguf::GGUFModel& f) {
              for (auto& t : f.tensors)
                  if (t.name.find("ffn_gate_inp.weight") != std::string::npos && size_t(std::stoul(t.name.substr(4))) >= bf16) t.type = quant::GGML_TYPE_BF16;
          })),
          w(infer::gguf_weights(m)), file(w, name) {
        options.kv_tokens = 64;
        for (size_t d = 0; d < shares.size(); ++d) request.names.push_back("card" + std::to_string(d));
        request.shares = std::move(shares), request.ubatch = 8, request.cpu_moe = -1, request.expert_cache = size_t(1) << 50;
        request.draft_rows = 1;   // no pass holds rows, which would take slots too
    }
    static std::vector<std::shared_ptr<GuessCard>> cards(const std::vector<size_t>& rooms, bool guesses) {
        std::vector<std::shared_ptr<GuessCard>> out;
        for (const size_t room : rooms) {
            out.push_back(std::make_shared<GuessCard>());
            out.back()->room = room, out.back()->guesses = guesses;
        }
        return out;
    }
    infer::Placement planned(const std::vector<size_t>& rooms, bool guesses, size_t mixer = GuessCard::kMixer) const {
        const auto on = cards(rooms, guesses);
        for (const auto& c : on) c->mixer = mixer, c->in_units = c->nets = in_units;
        return infer::plan_placement(w, {on.begin(), on.end()}, request, options, {}, true, size_t(1) << 40).placement;
    }
    // What each card makes as the load fills the slots, where the guesses' copies are made.
    std::vector<size_t> filled(const std::vector<size_t>& rooms, size_t mixer = GuessCard::kMixer) const {
        const auto on = cards(rooms, true);
        for (const auto& c : on) c->mixer = mixer, c->in_units = c->nets = in_units;
        infer::PlacedModel placed = infer::place_model(w, {on.begin(), on.end()}, request, options, [&](size_t i, backend::Backend& b, const infer::shard::Held*) { return file.adopt(w, i, b); }, {}, true);
        std::vector<size_t> made;
        for (const auto& c : on) made.push_back(c->made);
        placed.model->fill_homes(placed.model->home_stacks());
        for (size_t d = 0; d < on.size(); ++d) made[d] = on[d]->made - made[d];
        return made;
    }
    // The bytes a card copies of one layer: its router in BF16, its norm and bias, and of its mixer's rows the pre's, their bases and their scale.
    static size_t layer_bytes() {
        const size_t d = golden["dim"], hc = golden["hc_mult"], X = golden["n_routed_experts"];
        size_t n = 0;
        for (const size_t bytes : {d * X * sizeof(uint16_t), d * sizeof(float), X * sizeof(float), hc * hc * d * sizeof(float), hc * sizeof(float), sizeof(float)}) n += GuessCard().allocation_bytes(bytes);
        return n;
    }
};

// Whether each layer of `p` from `first` up to `end` has a slot for at least `n` experts.
bool each_holds(const infer::Placement& p, size_t n, size_t first = 0, size_t end = SIZE_MAX) {
    const std::vector<size_t>& s = p.expert_slots;
    end = std::min(end, s.size());
    return first < end && std::all_of(s.begin() + std::ptrdiff_t(first), s.begin() + std::ptrdiff_t(end), [&](size_t have) { return have >= n; });
}

// What a device copies of the coming layers on the next device, to guess their experts itself, comes off its slots byte for byte: the room its plan needs more than one of a device that guesses none is what the load allocates.
void guesses_across_devices() {
    const GuessPlans at("guesses-across", 0, {1, 1});
    const size_t X = golden["n_routed_experts"], roomy = GuessPlans::kRoomy;
    // The second device misses experts, so its layers read them through the tier and are guessed.
    const size_t second = least_room(roomy, [&](size_t room) { return each_holds(at.planned({roomy, room}, false), 2); });
    // Two slots a layer: a device with room for one beside the copies makes them, and one with less leaves those guesses to the host.
    const auto least = [&](bool guesses, bool whole) {
        return std::async(std::launch::async, [&, guesses, whole] {
            return least_room(roomy, [&](size_t room) { return each_holds(at.planned({room, whole ? roomy : second}, guesses), whole ? X : 2); });
        });
    };
    auto bare = least(false, false), beside = least(true, false), bare_whole = least(false, true), beside_whole = least(true, true);
    const size_t first = beside.get(), charged = first - bare.get();
    const infer::Placement p = at.planned({first, second}, true);
    require(std::all_of(p.expert_slots.begin(), p.expert_slots.end(), [&](size_t n) { return n == 2 && n < X; }), "a layer at the least room holds other than two of its experts");
    const size_t later = size_t(std::count(p.mixer_device.begin(), p.mixer_device.end(), p.mixer_device.back()));
    require(later && later < p.mixer_device.size(), "the layers are not split over the two devices");
    const std::vector<size_t> made = at.filled({first, second});
    const size_t want = std::min(later, backend::ExpertTier::kAhead) * GuessPlans::layer_bytes();
    require(made[0] == want, ("the first device copied " + std::to_string(made[0]) + " bytes of the next one's layers, not " + std::to_string(want)).c_str());
    require(made[1] == 0, "the last device copied a layer to guess from");
    require(charged == made[0], ("the placement charged " + std::to_string(charged) + " bytes for the " + std::to_string(made[0]) + " a device copies to guess the next one's layers").c_str());
    // One slot a layer and no room beside them: the device copies nothing, and its plan stands.
    const size_t tight = least_room(roomy, [&](size_t room) { return each_holds(at.planned({room, second}, false), 1); });
    require(each_holds(at.planned({tight, second}, true), 1) && at.filled({tight, second})[0] == 0, "a device with no room beside its fewest slots copied what it guesses from");
    // A device whose slots hold every expert has no tier to guess for.
    require(beside_whole.get() == bare_whole.get(), "a device that holds every expert was charged for guesses");
}

// The room a plan needs more with a route head file than without is what the load allocates for it.
// That is each head's weights and its sum, each a buffer of its own, one scratch the device's heads share, and the counts and the weights of each layer's end net.
void route_heads_priced() {
    GuessPlans at("route-heads", 0, {1});
    at.in_units = true;
    const size_t X = golden["n_routed_experts"], d = golden["dim"], hidden = 64, roomy = GuessPlans::kRoomy;
    const auto least = [&] { return least_room(roomy, [&](size_t room) { return each_holds(at.planned({room}, true), 2); }); };
    const size_t bare = least(), layers = at.planned({bare}, true).expert_slots.size();
    require(layers > 2 && at.filled({bare})[0] == 0, "the load makes other buffers than a route head's as it fills the slots");
    const std::vector<uint16_t> zeros(std::max({hidden * d, X * d, 3 * X * hidden}));
    auto file = std::make_shared<infer::RouteHeadFile>();
    file->lead = 1, file->width = d, file->experts = X, file->hidden = hidden;
    for (size_t l = 0; l + 1 < layers; ++l) {
        infer::RouteHeadLayer r;
        r.source = l, r.target = l + 1, r.hidden = r.direct = r.mix = zeros.data();
        r.bias.resize(hidden), r.out_bias.resize(X);
        file->layers.push_back(std::move(r));
    }
    using Net = backend::ExpertNet;
    file->end.hidden = hidden, file->end.weight = 1, file->end.shares.resize(Net::kShares);
    for (size_t l = 0; l < layers; ++l) {
        infer::RouteHeadEnd::Layer r;
        r.layer = l, r.a = r.c = zeros.data();
        r.rate.resize(X), r.bias.resize(X), r.profile.resize(X), r.h0.resize(hidden), r.b.resize(Net::kFeatures), r.v.resize(hidden * Net::kFeatures);
        file->end.layers.push_back(std::move(r));
    }
    at.request.head = at.options.route_head = file;
    const size_t room = least(), charged = room - bare;
    const infer::Placement p = at.planned({room}, true);
    require(std::all_of(p.expert_slots.begin(), p.expert_slots.end(), [&](size_t n) { return n == 2 && n < X; }), "a layer at the least room holds other than two of its experts, so not every head and end net has a tier to read for");
    const auto units = [](std::initializer_list<size_t> buffers) {
        size_t n = 0;
        for (const size_t bytes : buffers) n += GuessCard().allocation_bytes(bytes);
        return n;
    };
    const size_t rows = infer::RouteAhead::kRows, heads = (layers - 1) * units({2 * hidden * d, 2 * X * d, 2 * X * hidden, 4 * hidden, 4 * X, 4 * X}) + units({4 * rows * hidden, 4 * (rows + 1) * X});
    const size_t want = heads + layers * units({4 * Net::words(X, hidden), Net::bytes(X, hidden)});
    const size_t made = at.filled({room})[0];
    require(made == want, ("the load made " + std::to_string(made) + " bytes for its route heads and end net, not " + std::to_string(want)).c_str());
    require(charged == made, ("the placement charged " + std::to_string(charged) + " bytes for the " + std::to_string(made) + " its route heads and end net take").c_str());
}

// A device with room for every expert until a pass holds rows is charged for its copies only beside those rows, where the fewest slots may no longer fit: it then copies nothing, and its plan stands.
void guesses_beside_held_rows() {
    GuessPlans at("guesses-held", 0, {1, 1});
    at.request.draft_rows = 0;
    const size_t X = golden["n_routed_experts"], roomy = GuessPlans::kRoomy, hc = golden["hc_mult"];
    require(hc * hc * golden["dim"] * sizeof(float) == GuessCard::kMixer, "a layer's mixer rows take other bytes than GuessCard prices");
    const auto least = [&](size_t d, size_t n) {
        return std::async(std::launch::async, [&, d, n] {
            return least_room(roomy, [&](size_t room) { return each_holds(at.planned({d ? roomy : room, d ? room : roomy}, false), n, d ? 4 : 0, d ? 8 : 4); });
        });
    };
    auto one = least(0, 1), whole = least(0, X), other = least(1, X);
    // The second device misses an expert, so that passes hold rows.
    const size_t first = whole.get(), fewest = one.get(), second = other.get() - 1, others = GuessPlans::layer_bytes() - GuessCard::kMixer;
    require(first > fewest && (first - fewest) / backend::ExpertTier::kAhead > others, "the fixture's experts take less than the copies beside the mixer rows");
    // The copies take the bytes between the first device's fewest slots and all of them, so any held row leaves too little for both.
    const size_t mixer = (first - fewest) / backend::ExpertTier::kAhead - others;
    const infer::Placement alone = at.planned({first, roomy}, true, mixer), p = at.planned({first, second}, true, mixer);
    require(each_holds(alone, X) && !alone.held_rows, "the first device does not hold every expert while no pass holds rows");
    require(p.held_rows > 0, "no pass holds rows");
    require(!each_holds(p, X, 0, 4) && each_holds(p, 1), "the held rows leave the first device every expert, or a layer no slot");
    require(p.guess_room.at(1) == 0 && at.planned({first, second}, true).guess_room.at(1) == backend::ExpertTier::kAhead * GuessPlans::layer_bytes(), "the plan gives the first device's copies other than no room, or than theirs at their own size");
    require(at.filled({first, second}, mixer)[0] == 0, "a device with no room for its copies beside the held rows and its fewest slots made them");
    // With copies of their own size the same rooms and rows leave both, so it is the room that stops them above.
    require(at.planned({first, second}, true).held_rows > 0 && at.filled({first, second})[0] > 0, "a device with room for its copies beside the held rows made none");
}

// A guess passes the layers whose every expert has a slot, so a device may copy layers of the device after the next: what the load copies stays inside what the placement charged, whichever layers the slots make whole.
// The middle device's routers are BF16 as the others' or F32, which these devices do not guess from, and it holds all of its two layers' experts or all of one's.
void guesses_past_whole_layers() {
    const size_t X = golden["n_routed_experts"], roomy = GuessPlans::kRoomy, one = GuessPlans::layer_bytes();
    const auto check = [&](size_t bf16, bool both) {
        const std::string what = std::string(bf16 ? "F32" : "BF16") + " routers and " + (both ? "two whole layers" : "one whole layer") + " between";
        const GuessPlans at("guesses-past-" + std::to_string(bf16) + (both ? "-two" : "-one"), bf16, {1, 1, 2});
        // Each device's room is found with the others roomy, since the shares fix the layers and a device's slots come from its own room.
        const auto least = [&](size_t d, bool guesses, auto fits) {
            return std::async(std::launch::async, [&, d, guesses, fits] {
                return least_room(roomy, [&](size_t room) {
                    std::vector<size_t> rooms(3, roomy);
                    rooms[d] = room;
                    return fits(at.planned(rooms, guesses));
                });
            });
        };
        const auto two = [](size_t from, size_t end) { return [=](const infer::Placement& p) { return each_holds(p, 2, from, end); }; };
        auto bare = least(0, false, two(0, 2)), beside = least(0, true, two(0, 2)), third = least(2, true, two(4, 8));
        const size_t middle = both ? roomy : least(1, true, [&](const infer::Placement& p) { return each_holds(p, X, 2, 3) || each_holds(p, X, 3, 4); }).get();
        const size_t first = beside.get(), charged = first - bare.get(), last = third.get();
        const infer::Placement p = at.planned({first, middle, last}, true);
        require(p.mixer_device == std::vector<int>({1, 1, 2, 2, 3, 3, 3, 3}), "the layers are not split two, two and four: " + what);
        const auto whole = [&](size_t l) { return p.expert_slots[l] >= X; };
        require(size_t(std::count_if(p.expert_slots.begin(), p.expert_slots.end(), [&](size_t n) { return n >= X; })) == (both ? 2u : 1u) && (whole(2) || whole(3)), "other layers are whole than wanted: " + what);
        const std::vector<size_t> made = at.filled({first, middle, last});
        size_t copies = 0;
        for (const size_t to : backend::ExpertTier::covered(1, p.expert_slots.size(), [&](size_t l) { return !whole(l); })) copies += to >= bf16;
        require(made[0] == copies * one, "the first device copied " + std::to_string(made[0]) + " bytes, not " + std::to_string(copies) + " layers of " + std::to_string(one) + ": " + what);
        require(made[0] <= charged, "the placement charged " + std::to_string(charged) + " bytes for the " + std::to_string(made[0]) + " the first device copies: " + what);
        require(charged == backend::ExpertTier::kAhead * one, "the placement charged " + std::to_string(charged) + " bytes, not the four costliest layers: " + what);
        require(made[2] == 0, "the last device copied a layer to guess from: " + what);
    };
    std::vector<std::future<void>> runs;
    for (const size_t bf16 : {0, 4})
        for (const bool both : {true, false}) runs.push_back(std::async(std::launch::async, check, bf16, both));
    for (auto& r : runs) r.get();
}

// A device that caches experts and allocates in units of 1000 bytes, so a slot stack's bytes are rarely whole units.
struct Cache : Room {
    bool caches_experts() override { return true; }
    size_t resident_bytes(uint32_t, size_t, size_t, size_t bytes, bool, bool, backend::MatrixReader) const override { return (bytes + 999) / 1000 * 1000; }
};

// Under --cpu-moe --expert-cache the device holds each routed layer's copies (Stream::copy) beside the split's own need, and its slots take only what that leaves, at the units it allocates them in.
// The slots are the most that fit: one more in the layer with the fewest does not, unless every expert has its slot already.
void expert_cache_room() {
    const gguf::GGUFModel m = fork();
    const infer::ModelWeights w = infer::gguf_weights(m);
    const infer::ModelPlan p = infer::plan_model(w);
    const infer::ModelOptions options;
    infer::PlacementRequest request;
    request.names = {"device"};
    request.ubatch = 64;
    request.cpu_moe = -1;
    request.expert_cache = size_t(1) << 50;
    // What the device holds written out here: every role but the routed stacks, whose strides and experts the slots take.
    infer::ModelPlan held = p;
    std::vector<std::pair<uint32_t, size_t>> stacks;
    size_t layers = 0, n_expert = 0, expert = 0;
    for (infer::LayerPlan& layer : held.layers) {
        bool routed = false;
        for (infer::Role& role : layer.roles)
            if (role.stream == infer::Stream::window && role.tensor) {
                const infer::TensorView& t = w.tensors[*role.tensor];
                if (!layers) stacks.push_back({t.type, t.bytes / role.experts}), expert += t.bytes / role.experts;
                n_expert = role.experts;
                role.tensor.reset();
                routed = true;
            }
        layers += routed;
    }
    require(layers > 0 && stacks.size() == 3, "the fixture has no routed layer of three stacks");
    const auto device = [](size_t room) {
        auto d = std::make_shared<Cache>();
        d->room = room;
        d->set_threads(1);
        return std::vector<backend::BackendPtr>{d};
    };
    const auto units = [](size_t bytes) { return (bytes + 999) / 1000 * 1000; };
    const auto layer_bytes = [&](size_t n) {
        backend::ExpertSlots state;
        state.slots = n, state.n_expert = n_expert;
        size_t b = units(state.words() * sizeof(uint32_t));
        for (const auto& s : stacks) b += units(n * s.second);
        return b;
    };
    const infer::Footprint fp = infer::footprint(w, held, options);
    const size_t rows = infer::fitted_rows(request);
    const auto split_at = [&](size_t room) { return infer::split_layers(fp, infer::budgets_for(device(room), {"device"}), rows, {}, std::nullopt, request.slots, std::nullopt, 0); };
    size_t lo = 1, hi = size_t(1) << 34;
    while (hi - lo > 1) {
        const size_t mid = lo + (hi - lo) / 2;
        bool holds = true;
        try { split_at(mid); } catch (const std::runtime_error&) { holds = false; }
        (holds ? hi : lo) = mid;
    }
    size_t checked = 0;
    for (size_t k = 1; k < n_expert && checked < 6; ++k) {
        const size_t room = hi + k * layers * expert + layers * expert / 2 + 7;
        const infer::PlannedModel planned = infer::plan_placement(w, device(room), request, options, {}, false, std::nullopt);
        // The split of the plan and KV budget the placement settled, which the model allocates, without the routed stacks.
        infer::ModelPlan settled = planned.architecture;
        for (infer::LayerPlan& layer : settled.layers)
            for (infer::Role& role : layer.roles)
                if (role.stream == infer::Stream::window) role.tensor.reset();
        infer::Footprint beside = infer::footprint(w, settled, planned.options);
        // The device's buffers are those of a model with an expert cache, as reserve_slot has them for the placement.
        beside.widths.expert_cache = true, beside.again_rows = settled.repeats && !settled.drafter && request.width <= 1;
        const infer::LayerSplit split = infer::split_layers(beside, infer::budgets_for(device(room), {"device"}), rows, {}, std::nullopt, request.slots,
                                                            std::nullopt, 0);
        const infer::LayerSplit::Stage& st = split.stages[0];
        const size_t used = st.weights + st.cache + st.other;
        require(used < room, "the room holds nothing beside the split");
        size_t least = SIZE_MAX, taken = 0;
        for (size_t s : planned.placement.expert_slots)
            if (s) least = std::min(least, s), taken += layer_bytes(s);
        if (!taken) continue;
        require(taken <= room - used, "the expert cache's slots take more than the split leaves the device (" + std::to_string(least) + " a layer at least)");
        require(least == n_expert || taken - layer_bytes(least) + layer_bytes(least + 1) > room - used, "the expert cache left room for another slot (" + std::to_string(least) + " a layer at least)");
        ++checked;
    }
    require(checked > 0, "no room gave the expert cache a slot");
    // A server without --kv-tokens fills the device with its automatic budget, which leaves each cached layer room for one slot first.
    request.kv_auto = true;
    {
        const size_t room = hi + 4 * layers * expert + (size_t(1) << 20);
        const infer::PlannedModel planned = infer::plan_placement(w, device(room), request, options, {}, false, std::nullopt);
        size_t cached = 0;
        for (size_t s : planned.placement.expert_slots) cached += s > 0;
        require(cached == layers, "an automatic KV budget left a cached layer no slot (" + std::to_string(cached) + " of " + std::to_string(layers) + ")");
        require(planned.options.kv_tokens > 0, "an automatic KV budget beside the expert cache holds no token");
    }
    // A layer split of 2048-row prompts over two devices places its layers by their room, which leaves each cached layer room for one slot first: a split that holds never refuses the cache no room.
    request.kv_auto = false;
    request.ubatch = 2048;
    request.names = {"a", "b"};
    const auto two = [](size_t room) {
        std::vector<backend::BackendPtr> d;
        for (int i = 0; i < 2; ++i) {
            auto c = std::make_shared<Cache>();
            c->room = room;
            c->set_threads(1);
            d.push_back(c);
        }
        return d;
    };
    const infer::Footprint wide = infer::footprint(w, held, options);
    const size_t wide_rows = infer::fitted_rows(request);
    lo = 1, hi = size_t(1) << 34;
    while (hi - lo > 1) {
        const size_t mid = lo + (hi - lo) / 2;
        bool holds = true;
        try { infer::split_layers(wide, infer::budgets_for(two(mid), request.names), wide_rows, {}, std::nullopt, request.slots, std::nullopt, 0); } catch (const std::runtime_error&) { holds = false; }
        (holds ? hi : lo) = mid;
    }
    size_t placed = 0;
    for (size_t j : {size_t(0), size_t(4)}) {
        const size_t room = hi + j * layers * expert / 2;
        try {
            const infer::PlannedModel planned = infer::plan_placement(w, two(room), request, options, {}, false, std::nullopt);
            size_t cached = 0;
            for (size_t s : planned.placement.expert_slots) cached += s > 0;
            require(cached == layers, "a split of two devices left a cached layer no slot");
            ++placed;
        } catch (const std::runtime_error& e) {
            require(std::string(e.what()).rfind("--expert-cache:", 0) != 0, std::string("a split of two devices that holds refused the expert cache: ") + e.what());
        }
    }
    require(placed > 0, "no room placed the split of two devices with an expert cache");
}

// engram_q times engram_k against doubles: the fixture's 1 + j/64 values, every pair, and random BF16 pairs whose products are normal F32.
void norm_product() {
    std::vector<uint16_t> q, k;
    for (int a = -16; a <= 16; ++a)
        for (int b = -16; b <= 16; ++b) {
            q.push_back(f32_to_bf16(1.0f + float(a) / 64.0f));
            k.push_back(f32_to_bf16(1.0f + float(b) / 64.0f));
        }
    uint64_t state = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < 100000; ++i) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        const uint32_t bits = uint32_t(state >> 33);
        // A sign, an exponent within 2^-60 to 2^60 and seven mantissa bits each, so every product stays a normal F32.
        const auto draw = [](uint32_t r) { return uint16_t((r & 0x8000u) | (((r >> 7) % 121u + 67u) << 7) | (r & 0x7fu)); };
        q.push_back(draw(bits));
        k.push_back(draw(bits >> 15 | bits << 17));
    }
    const auto view = [](const char* name, const std::vector<uint16_t>& v) {
        return infer::TensorView{name, {v.size(), 1}, quant::GGML_TYPE_BF16, reinterpret_cast<const uint8_t*>(v.data()), v.size() * sizeof(uint16_t)};
    };
    std::vector<float> out(q.size());
    infer::deepseek4::engram_norm_weight(view("q", q), view("k", k), out.data(), q.size());
    for (size_t i = 0; i < q.size(); ++i) {
        const double exact = double(bf16_to_f32(q[i])) * double(bf16_to_f32(k[i]));
        if (double(out[i]) != exact) throw std::runtime_error("engram_norm_weight is not exact at " + std::to_string(i));
    }
    require(true, "engram_q times engram_k exact in F32");
    // F32 views of the same values, as the tiny file holds them, give the same products, and another type or size is refused.
    std::vector<float> qf(q.size()), again(q.size());
    for (size_t i = 0; i < q.size(); ++i) qf[i] = bf16_to_f32(q[i]);
    const infer::TensorView fq{"q", {qf.size(), 1}, quant::GGML_TYPE_F32, reinterpret_cast<const uint8_t*>(qf.data()), qf.size() * sizeof(float)};
    infer::deepseek4::engram_norm_weight(fq, view("k", k), again.data(), q.size());
    require(std::memcmp(out.data(), again.data(), out.size() * sizeof(float)) == 0, "F32 and BF16 sources give the same products");
    infer::TensorView f16 = view("blk.1.engram_q.weight", q);
    f16.type = quant::GGML_TYPE_F16;
    refuses("an F16 norm source", "inference: unsupported tensor type blk.1.engram_q.weight, which DeepSeek-V4.1 reads on the host as BF16 or F32",
            [&] { infer::deepseek4::engram_norm_weight(f16, view("k", k), again.data(), q.size()); });
    refuses("a norm source of another size", "inference: unsupported tensor type q, which DeepSeek-V4.1 reads on the host as BF16 or F32",
            [&] { infer::deepseek4::engram_norm_weight(view("q", q), view("k", k), again.data(), q.size() - 1); });
}

// The position tables against a reference written here from model.py's precompute_freqs_cis in double (model.py:369-389 and :681-697 at e5decd76), and each Engram layer's norm table from its sources.
void position_tables() {
    const gguf::GGUFModel m = fork();
    const infer::ModelWeights w = infer::gguf_weights(m);
    const infer::ModelPlan p = built(w);
    std::vector<std::vector<float>> tables(p.tables.size());
    for (size_t i = 0; i < tables.size(); ++i) tables[i].assign(infer::table_floats(p, i, p.context_length), -1.0f);
    // Sources of values 1 + j/64, a pair a layer.
    const size_t n = golden["dim"] * golden["hc_mult"];
    std::vector<std::vector<float>> values;
    std::vector<infer::TensorView> sources;
    values.reserve(2 * golden.engram_layers.size());
    for (size_t s = 0; s < 2 * golden.engram_layers.size(); ++s) {
        values.emplace_back(n);
        for (size_t i = 0; i < n; ++i) values.back()[i] = 1.0f + float(int((i * 7 + s * 5) % 33) - 16) / 64.0f;
        sources.push_back({"source", {n, 1}, quant::GGML_TYPE_F32, reinterpret_cast<const uint8_t*>(values.back().data()), n * sizeof(float)});
    }
    w.arch->fill_tables(tables, sources);
    const Golden& g = golden;
    const int dim = int(g["rope_head_dim"]);
    const size_t half = size_t(dim / 2), ctx = g["max_seq_len"];
    const double pi = 3.14159265358979323846;
    // precompute_freqs_cis: base^-(2i/dim), and with original_seq_len YaRN's linear ramp between the corrected dims of beta_fast and beta_slow.
    const auto freqs = [&](double base, bool yarn) {
        std::vector<double> f(half);
        for (size_t i = 0; i < half; ++i) f[i] = 1.0 / std::pow(base, double(2 * i) / double(dim));
        if (!yarn) return f;
        const double orig = g.args.at("original_seq_len"), factor = g.args.at("rope_factor");
        const auto cd = [&](double r) { return double(dim) * std::log(orig / (r * 2 * pi)) / (2 * std::log(base)); };
        const double low = std::max(std::floor(cd(g.args.at("beta_fast"))), 0.0), high = std::min(std::ceil(cd(g.args.at("beta_slow"))), double(dim - 1));
        for (size_t i = 0; i < half; ++i) {
            const double smooth = 1 - std::min(std::max((double(i) - low) / std::max(high - low, 1e-3), 0.0), 1.0);
            f[i] = f[i] / factor * (1 - smooth) + f[i] * smooth;
        }
        return f;
    };
    const std::vector<double> window = freqs(g.args.at("rope_theta"), false), compressed = freqs(g.args.at("compress_rope_theta"), true);
    // Within one F32 unit of the double value, which each table rounds once.
    const auto within_unit = [](float got, double want) { return std::fabs(double(got) - want) <= std::ldexp(std::max(std::fabs(want), std::ldexp(1.0, -126)), -23); };
    for (size_t pos = 0; pos < ctx; ++pos)
        for (size_t i = 0; i < half; ++i) {
            const size_t at = pos * half + i;
            const double wa = double(pos) * window[i], ca = double(pos) * compressed[i];
            if (!(within_unit(tables[0][at], std::cos(wa)) && within_unit(tables[1][at], std::sin(wa)) && within_unit(tables[2][at], std::cos(ca)) && within_unit(tables[3][at], std::sin(ca))))
                throw std::runtime_error("the rope tables at position " + std::to_string(pos) + " pair " + std::to_string(i));
        }
    require(std::all_of(tables[4].begin(), tables[4].end(), [](float v) { return v == 1.0f; }), "the ones table");
    const std::vector<float>& zero = tables[infer::deepseek4::zeros];
    require(zero.size() == golden["dim"] && std::all_of(zero.begin(), zero.end(), [](float v) { return v == 0.0f && !std::signbit(v); }), "the FFN's zero row");
    const std::vector<float>& first = tables[infer::deepseek4::first_pre];
    require(first.size() == golden["hc_mult"] && first[0] == 1.0f && std::all_of(first.begin() + 1, first.end(), [](float v) { return v == 0.0f; }),
            "the first block's one-hot pre");
    const std::vector<float>& ids = tables[infer::deepseek4::groups];
    require(ids.size() == golden["o_groups"], "a group id a group");
    for (uint32_t gid = 0; gid < ids.size(); ++gid) require(!std::memcmp(&ids[gid], &gid, sizeof(gid)), "group " + std::to_string(gid) + "'s id as U32 bits");
    for (size_t l = 0; l < golden.engram_layers.size(); ++l)
        for (size_t i = 0; i < n; ++i)
            if (double(tables[infer::deepseek4::engram_norms + l][i]) != double(values[2 * l][i]) * double(values[2 * l + 1][i])) throw std::runtime_error("layer " + std::to_string(l) + "'s norm table");
    require(true, "the rope tables within one F32 unit of the double reference and the norm tables exact");
    // What the reference's own float32 pipeline (float32 frequencies, the angle in float32, then polar) differs by from the tables, at 256 and 65536 positions, for STATUS.
    const std::vector<double> f = infer::rope::frequencies(w.arch->rope_policy());
    for (size_t positions : {size_t(256), size_t(65536)}) {
        double most = 0;
        for (size_t pos = 0; pos < positions; ++pos)
            for (size_t i = 0; i < half; ++i) {
                const float angle = float(pos) * float(f[i]);
                const double exact = double(pos) * f[i];
                most = std::max({most, std::fabs(double(std::cos(angle)) - double(float(std::cos(exact)))), std::fabs(double(std::sin(angle)) - double(float(std::sin(exact))))});
            }
        std::cout << "arch-deepseek4: the float32 pipeline's largest difference from the compressed tables over " << positions << " positions: " << most << "\n";
    }
}

// A model on the CPU is built from the plan and runs its first pass, also with the drafter's zero ratios after the blocks; a cache type given as f16 is refused by its flag before.
// A CPU that lacks one op, and a device beside it, to see the refusal at load and the stream check.
struct Lacking : backend::CpuBackend {
    backend::Op lack;
    explicit Lacking(backend::Op op) : lack(op) {}
    bool implements(backend::Op op) const override { return op != lack; }
};
struct LackingDevice : LoadingBackend {
    std::vector<backend::Op> lack;
    bool implements(backend::Op op) const override { return std::find(lack.begin(), lack.end(), op) == lack.end(); }
};

// Every op and mode the layers issue is declared under its part, so a backend without one refuses the model at load by layer and op, and a stream destination without the FFN's keeps its layer at home.
void device_ops() {
    using backend::Op;
    const gguf::GGUFModel m = fork();
    const infer::ModelWeights weights = infer::gguf_weights(m);
    const infer::ModelPlan p = built(weights);
    require(p.pass_ops.size() == 1 && p.pass_ops[0].part == infer::Part::head && p.pass_ops[0].op == Op::hc_collapse_norm, "the head declares hc_collapse_norm");
    refuses("a head without hc_collapse_norm", "inference: the head needs hc_collapse_norm, which the backend of its device does not implement",
            [&] { infer::Model model(weights, std::make_shared<Lacking>(Op::hc_collapse_norm)); });
    const auto declares = [&](size_t l, infer::Part part, Op op) {
        for (const infer::OpUse& u : p.layers[l].ops)
            if (u.part == part && u.op == op) return true;
        return false;
    };
    const Op every[] = {Op::hc_coeffs, Op::hc_expand, Op::norm_rope_partial, Op::rope_forms, Op::model_format_qdq, Op::sparse_attention_sink,
                        Op::routed_experts, Op::sqrt_softplus_routing, Op::silu_mul_clamp, Op::pool_write, Op::compress_pool,
                        Op::indexer_scores, Op::topk_rows, Op::candidate_blocks, Op::group_rms_norm, Op::signed_sqrt_gate};
    for (Op op : every) {
        size_t l = 0;
        infer::Part part = infer::Part::mixer;
        for (; l < p.layers.size(); ++l) {
            if (declares(l, infer::Part::mixer, op)) break;
            if (declares(l, infer::Part::ffn, op)) { part = infer::Part::ffn; break; }
        }
        require(l < p.layers.size(), std::string("some layer declares ") + backend::op_name(op));
        refuses(std::string("a CPU without ") + backend::op_name(op),
                "inference: layer " + std::to_string(l) + "'s " + (part == infer::Part::mixer ? "mixer" : "feed-forward part") + " needs " +
                    backend::op_name(op) + ", which the backend of its device does not implement",
                [&] { infer::Model model(weights, std::make_shared<Lacking>(op)); });
    }
    const infer::deepseek4::Config c = config_of(m);
    for (size_t l = 0; l < p.layers.size(); ++l) {
        require(declares(l, infer::Part::mixer, Op::rope_forms) && declares(l, infer::Part::ffn, Op::sqrt_softplus_routing) &&
                    declares(l, infer::Part::ffn, Op::routed_experts),
                "layer " + std::to_string(l) + " declares its rope forms, its routing and its routed products");
        require(declares(l, infer::Part::ffn, Op::silu_mul_clamp) == (c.swiglu_exp[l] != 0.0f || c.swiglu_shexp[l] != 0.0f),
                "layer " + std::to_string(l) + " declares the clamp where its block has one");
        require(declares(l, infer::Part::mixer, Op::compress_pool) == (p.layers[l].kv_pool != 0), "layer " + std::to_string(l) + " declares compress_pool where it is a KV source");
    }
    // Experts on the CPU beside a device: the layers stream to it while it has every op, and stay home where it lacks the FFN's routing.
    const auto streams = [&](std::vector<Op> lack) {
        auto device = std::make_shared<LackingDevice>();
        device->lack = std::move(lack);
        device->set_threads(1);
        auto host = backend::make_cpu_backend();
        host->set_threads(1);
        infer::Placement place;
        place.mixer_device.assign(p.layers.size(), 0);
        place.ffn_device.assign(p.layers.size(), 1);
        place.stream_from = 1;
        infer::Model model(weights, {device, host}, place);
        size_t n = 0;
        for (const auto& layer : model.topology().layers) n += !layer.stream_members.empty();
        return n;
    };
    require(streams({}) == p.layers.size(), "every layer streams to a device with every op");
    require(streams({Op::sqrt_softplus_routing}) == 0, "no layer streams to a device without sqrt_softplus_routing");
    refuses("a device mixer without rope_forms", "inference: layer 0's mixer needs rope_forms, which the backend of its device does not implement",
            [&] { streams({Op::rope_forms}); });
}

void named() {
    refuses("an f16 key cache", "--cache-type-k: this model keeps its cache in native or f32, not f16", [] {
        infer::ModelOptions options;
        options.kv_k = backend::KVType::f16;
        options.kv_k_given = true;
        const gguf::GGUFModel m = fork();
        infer::Model model(infer::gguf_weights(m), backend::make_cpu_backend(), options);
    });
    refuses("two cache types", "--cache-type-k and --cache-type-v: this model keeps one cache type for both sides, not f32 and native", [] {
        infer::ModelOptions options;
        options.kv_k = backend::KVType::f32;
        options.kv_k_given = true;
        const gguf::GGUFModel m = fork();
        infer::Model model(infer::gguf_weights(m), backend::make_cpu_backend(), options);
    });
    runs(fork());
    require(true, "the first pass runs every layer");
    runs(fork([](gguf::GGUFModel& f) { put(f, P + "attention.compress_ratios", array(gguf::V_INT32, {0, 0, 2, 2, 2, 1, 1, 1, 0, 0, 0})); }));
    require(true, "the first pass runs every layer with the drafter's zero ratios after the blocks");
}

// `stages` groups of two CPUs whose sums copy beside the work (BesideCpu, tests/cut_passes.hpp), so a group cuts its prompt passes as a device group does, the layers cut evenly between the stages.
std::unique_ptr<infer::Model> beside_groups(const infer::ModelWeights& w, size_t L, size_t stages, std::vector<std::shared_ptr<BesideCpu>>& cpus,
                                           const infer::ModelPlan* plan = nullptr, backend::Dtype dtype = backend::Dtype::f32) {
    std::vector<backend::BackendPtr> backends;
    for (size_t d = 0; d < 2 * stages; ++d) {
        cpus.push_back(std::make_shared<BesideCpu>());
        cpus.back()->set_threads(2);
        backends.push_back(cpus.back());
    }
    infer::Placement placement;
    for (size_t l = 0; l < L; ++l) placement.mixer_device.push_back(int(l * stages / L * 2));
    placement.ffn_device = placement.mixer_device;
    placement.output_device = placement.mixer_device.back();
    placement.width = 2;
    infer::ModelOptions options;
    options.dtype = dtype;
    options.state_slots = 2;
    options.checkpoint_slots = 2;
    if (plan) return std::make_unique<infer::Model>(w, *plan, std::move(backends), placement, options);
    return std::make_unique<infer::Model>(w, std::move(backends), placement, options);
}

// A group of two CPUs whose Engram tables at layers 1 and 4 are split by rows (Model::group_lookup) gives a whole copy's bits on a cut pass of 1024 rows and the decode steps after it.
// A token reads 6 rows of 32 floats and the group sums the residual's 256, so a pass's rows fit one of the sum's chunks; qwen4exp-model --split-lookup holds the chunk edges.
void split_engram(const infer::ModelWeights& w, size_t L) {
    infer::ModelPlan plan = infer::plan_model(w);
    const size_t per_token = (golden["engram_max_ngram_size"] - 1) * golden["engram_n_heads"], nin = golden["engram_head_dim"];
    require(per_token * nin <= infer::sum_width(plan), "a pass's Engram rows fit one of the group's sum chunks");
    size_t split = 0;
    for (infer::LayerPlan& layer : plan.layers)
        if (layer.lookup)
            for (infer::Role& role : layer.roles)
                if (role.id == layer.lookup->role) {
                    infer::ShardSection rows{role.out, 1, 1, "lookup rows"};
                    rows.uneven = true;
                    role.shard = infer::Shard{infer::Axis::rows, {rows}};
                    ++split;
                }
    require(split == golden.engram_layers.size(), "each Engram layer's table is split by rows");
    const size_t V = size_t(golden["vocab_size"]), n = 1024;
    std::vector<uint32_t> ids(n + 3);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t((i * 2654435761u >> 9) % V);
    for (backend::Dtype dtype : {backend::Dtype::f32, backend::Dtype::f16, backend::Dtype::int8}) {
        const std::string label = std::string("an Engram table split by rows, ") + backend::dtype_name(dtype);
        std::vector<std::shared_ptr<BesideCpu>> a, b;
        auto split_model = beside_groups(w, L, 1, a, &plan, dtype);
        auto copy = beside_groups(w, L, 1, b, nullptr, dtype);
        const auto run = [&](infer::Model& model) {
            std::vector<float> out;
            infer::Sequence seq = model.make_sequence();
            infer::ExecContext x;
            infer::BatchEntry e{&seq, ids.data(), n, true};
            e.every_logits = true;
            model.forward(x, &e, 1);
            for (size_t r = 0; r < n; ++r) out.insert(out.end(), x.logits(r), x.logits(r) + V);
            for (size_t t = 0; t < 3; ++t) {
                const infer::BatchEntry d{&seq, &ids[n + t], 1, true};
                model.forward(x, &d, 1);
                out.insert(out.end(), x.logits(0), x.logits(0) + V);
            }
            model.reset(seq);
            return out;
        };
        const std::vector<float> got = run(*split_model), want = run(*copy);
        require(*a[0]->sends > 0, label + ": the group cut the pass");
        for (size_t i = 0; i < got.size(); ++i)
            if (std::memcmp(&got[i], &want[i], sizeof(float)))
                throw std::runtime_error(label + ": logits row " + std::to_string(i / V) + " differs from a whole copy on each member (" + std::to_string(got[i]) + " vs " +
                                         std::to_string(want[i]) + ")");
        check_cut_passes(*split_model, a[0]->below, a[0]->sends, 512, 1024);
        require(true, label + ": a cut pass and 3 decode steps give a whole copy's bits");
    }
}

// A pass of 1024 rows over two stages, the second paced a layer a call as the server records it beside replies.
// The first stage cuts it, the second cuts it at the same row in as many calls as it has layers, and every logits row is the pass's recorded whole.
void paced_cut(infer::Model& model, BesideCpu& first, BesideCpu& second, size_t paced_layers) {
    const size_t V = model.n_vocab(), n = 1024;
    std::vector<uint32_t> ids(n);
    for (size_t i = 0; i < n; ++i) ids[i] = uint32_t((i * 2654435761u >> 7) % V);
    std::vector<float> logits(n * V);
    for (bool cut : {true, false}) {
        *first.below = *second.below = cut ? std::numeric_limits<size_t>::max() : 0;
        *first.sends = *second.sends = 0;
        infer::Sequence seq = model.make_sequence();
        infer::ExecContext ctx;
        infer::BatchEntry entry{&seq, ids.data(), n, true};
        entry.every_logits = true;
        model.reserve_passes(ctx, 1, n, n);
        model.begin_pass(ctx, 0, &entry, 1, 0);
        for (size_t stage = 0; stage < 2; ++stage) {
            model.prepare_pass_stage(ctx, 0, stage);
            size_t calls = 1;
            while (!model.record_pass_stage(ctx, 0, stage, stage)) ++calls;
            require(calls == (stage ? paced_layers : 1), "a paced stage records its layers a call each, " + std::to_string(calls) + " calls at stage " + std::to_string(stage));
            model.commit_pass_stage(ctx, 0);
        }
        require((*first.sends > 0) == cut && (*second.sends > 0) == cut, std::string("both stages ") + (cut ? "cut" : "record whole") + " the paced pass");
        for (size_t r = 0; r < n; ++r) {
            if (cut) std::memcpy(logits.data() + r * V, model.pass_logits(ctx, 0, r), V * sizeof(float));
            else require(!std::memcmp(logits.data() + r * V, model.pass_logits(ctx, 0, r), V * sizeof(float)), "a paced pass cut in two parts gives another logits row " + std::to_string(r));
        }
        model.end_pass(ctx, 0);
        model.reset(seq);
    }
}

// Removes a file when it goes; declared before what maps the file, it goes after it.
struct Gone {
    std::string path;
    ~Gone() { std::error_code e; std::filesystem::remove(path, e); }
};

// The fork file at another context length, with the image marker as the vocabulary's last id and every layer's exp_probs_b_vl, 4 on every other expert, so an image row routes unlike a text row; removed with the object.
struct VisionFile {
    std::string path = (std::filesystem::temp_directory_path() / ("llmx-deepseek4-follow-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf")).string();
    explicit VisionFile(const std::string& fork, uint32_t context = 512) {
        gguf::GGUFModel file = gguf::read_gguf(fork);
        gguf::map_payload(file);
        put(file, P + "context_length", scalar(gguf::V_UINT32, context));
        for (auto& kv : file.kv)
            if (kv.first == "tokenizer.ggml.tokens") kv.second.arr.back().s = "<\xef\xbd\x9c" "deepseek_image\xef\xbd\x9c>";
        const size_t own = file.tensors.size();
        std::vector<float> bias((size_t)golden["n_routed_experts"]);
        for (size_t e = 0; e < bias.size(); e += 2) bias[e] = 4.0f;
        for (size_t l = 0; l < (size_t)golden["n_layers"]; ++l) file.tensors.push_back({"blk." + std::to_string(l) + ".exp_probs_b_vl.bias", {bias.size()}, quant::GGML_TYPE_F32, 0});
        gguf::write_gguf(file, path, [&](size_t i) { return i < own ? file.tensor_data(i) : reinterpret_cast<const uint8_t*>(bias.data()); });
    }
    VisionFile(const VisionFile&) = delete;
    ~VisionFile() { std::error_code e; std::filesystem::remove(path, e); }
};

// The writer's file widened to 2048 tokens, for the cases of cut passes below.
struct CutFile {
    gguf::GGUFModel m;
    infer::ModelWeights w;
    size_t L;
    explicit CutFile(const std::string& path) : m(widened(path)), w(infer::gguf_weights(m)), L(size_t(config_of(m).n_layer)) {}
    CutFile(const CutFile&) = delete;
    static gguf::GGUFModel widened(const std::string& path) {
        gguf::GGUFModel m = gguf::read_gguf(path);
        gguf::map_payload(m);
        for (auto& [key, value] : m.kv)
            if (key == P + "context_length") value.u = 2048;
        return m;
    }
};

// On the file widened to 2048 tokens a pass a group cuts in two parts gives the whole pass's bytes and decode.
// From no history and after 37 tokens beside another sequence, or with `forks` on a fork's first pass across every window ring's wrap.
void cut_one_group(const std::string& path, bool forks) {
    require(golden["window_size"] == 128, "the fixture's 128-row window, whose ring of 256 rows the shapes below wrap");
    std::vector<std::shared_ptr<BesideCpu>> one;
    // Its prompts draw the image id as text, so each part must read its own rows' marks.
    const VisionFile vision(path, 2048);
    gguf::GGUFModel images = gguf::read_gguf(vision.path);
    gguf::map_payload(images);
    auto model = beside_groups(infer::gguf_weights(images), size_t(config_of(images).n_layer), 1, one);
    require(model->text_position_images(), "the vision file's plan marks the image id");
    if (!forks) check_cut_passes(*model, one[0]->below, one[0]->sends, 512, 1024);
    // Forks sit on the CPU's 128-token blocks and a routed pass cuts only from 896 rows: after 128 tokens an 896-row pass wraps the ring inside its first part, after 512 a 1024-row one at the cut, and after 384 the fork reads a wrapped ring.
    else for (const auto& [history, rows] : {std::pair<size_t, size_t>{128, 896}, {512, 1024}, {384, 896}}) check_cut_fork(*model, one[0]->below, one[0]->sends, history, rows);
    std::cout << "arch-deepseek4: a pass cut in two parts gives the whole pass's logits, KV and state bytes and decode on a group of two CPUs, "
              << (forks ? "on a fork's first pass across the window ring's wrap\n" : "from no history and after 37 tokens\n");
}

// Over two stages, which carry pooled rows and picks between them, no stage cuts where the second group's sums never copy beside, and both cut where the second is paced a layer a call.
void cut_two_stages(const std::string& path) {
    const CutFile f(path);
    std::vector<std::shared_ptr<BesideCpu>> two;
    auto staged = beside_groups(f.w, f.L, 2, two);
    *two[2]->below = *two[3]->below = 0;
    check_cut_passes(*staged, two[0]->below, {}, 512, 1024);
    require(*two[0]->sends == 0 && *two[2]->sends == 0, "a stage whose group cannot cut keeps every stage of the pass whole");
    paced_cut(*staged, *two[0], *two[2], f.L - f.L / 2);
    std::vector<uint32_t> again(200);
    for (size_t i = 0; i < again.size(); ++i) again[i] = uint32_t((i * 2654435761u >> 9) % staged->n_vocab());
    stopped_between_layers(*staged, again, 0, "a prompt on two tensor groups");
    std::cout << "arch-deepseek4: a pass over two stages of two CPUs each gives one result recorded whole, where only the first can cut, and cut in two parts, the second paced a layer a call\n";
}

// The writer's tiny file split over CPUs gives one CPU's logits bit for bit: every row of a 40-token text in passes of 3, then 4 decode steps.
// A cut at 3 parts reader 3 from layer 2's entries and picks, which its replica and the carried picks give it; a cut at 6 parts readers 6 and 7 from layer 5's entries, picks and candidate blocks; both pres cross at every cut.
void split_cuts(const std::string& path) {
    gguf::GGUFModel m = gguf::read_gguf(path);
    gguf::map_payload(m);
    const infer::ModelWeights w = infer::gguf_weights(m);
    std::vector<size_t> carried;
    for (const infer::ModelPlan::Carried& c : infer::plan_model(w).carried) carried.push_back(c.from ? SIZE_MAX : c.slot);
    require(carried == std::vector<size_t>{infer::deepseek4::pre_attn, infer::deepseek4::pre_ffn, infer::deepseek4::pooled, infer::deepseek4::index_picks, infer::deepseek4::candidate_ids}, "the carried slots");
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < 40; ++i) ids.push_back((i * 37 + 5) % 128);
    const auto logits = [&](const std::vector<int>& devices) {
        std::vector<backend::BackendPtr> backends;
        for (int d = 0; d <= *std::max_element(devices.begin(), devices.end()); ++d) {
            backends.push_back(backend::make_cpu_backend());
            backends.back()->set_threads(1);
        }
        infer::Placement placement;
        placement.mixer_device = placement.ffn_device = devices;
        placement.output_device = devices.back();
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        infer::Model model(w, std::move(backends), placement, options);
        model.set_ubatch(3);
        std::vector<float> out;
        model.score(ids, [&](size_t, const float* row) { out.insert(out.end(), row, row + 128); });
        for (size_t i = 0; i < 4; ++i) {
            const float* row = model.step(&ids[i], 1);
            out.insert(out.end(), row, row + 128);
        }
        return out;
    };
    const std::vector<float> one = logits({0, 0, 0, 0, 0, 0, 0, 0});
    require(one.size() == 44 * 128 && std::all_of(one.begin(), one.end(), [](float x) { return std::isfinite(x); }), "one CPU's 44 finite rows");
    require(std::memcmp(one.data(), one.data() + 128, 128 * sizeof(float)) != 0, "the file's weights give rows that differ by position");
    size_t cuts = 0;
    for (const std::vector<int>& cut : {std::vector<int>{0, 0, 0, 1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0, 1, 1}, {0, 0, 0, 1, 1, 1, 2, 2}, {0, 0, 1, 1, 2, 2, 3, 3}}) {
        std::string name;
        for (int d : cut) name += std::to_string(d);
        const std::vector<float> got = logits(cut);
        require(got.size() == one.size() && !std::memcmp(got.data(), one.data(), one.size() * sizeof(float)), "devices " + name + " give one CPU's logits bit for bit");
        ++cuts;
    }
    std::cout << "arch-deepseek4: the writer's file over " << cuts << " cuts of two to four CPUs gives one CPU's 44 rows bit for bit\n";
}

// A CPU backend that records, in call order, each hc_coeffs's pre, post and comb and each hc_expand's sublayer output f (hc_post's input in model.py), as Model::forward runs the module.
struct Recorder : backend::CpuBackend {
    Recorder() { set_threads(1); }
    struct Coefficients {
        std::vector<float> pre, post, comb;
    };
    std::vector<Coefficients> coefficients;
    std::vector<std::vector<float>> outputs;
    std::vector<std::vector<uint32_t>> picks, index_picks, candidates;

    std::vector<float> take(backend::CSlice at, size_t n) {
        std::vector<float> v(n);
        read(*at.buffer, at.offset * sizeof(float), v.data(), n * sizeof(float));
        return v;
    }
    void hc_coeffs(backend::Slice pre, backend::Slice post, backend::Slice comb, backend::CSlice mixes, backend::CSlice stream, backend::CSlice scale,
                   backend::CSlice base, size_t rows, size_t hc, size_t dim, float norm_eps, float eps, size_t iters) override {
        CpuBackend::hc_coeffs(pre, post, comb, mixes, stream, scale, base, rows, hc, dim, norm_eps, eps, iters);
        coefficients.push_back({take({pre.buffer, pre.offset}, rows * hc), take({post.buffer, post.offset}, rows * hc), take({comb.buffer, comb.offset}, rows * hc * hc)});
    }
    void route_experts(backend::CSlice scores, size_t rows, size_t n_expert, size_t k, const backend::RouteRule& rule, backend::Slice ids,
                       backend::Slice weights) override {
        CpuBackend::route_experts(scores, rows, n_expert, k, rule, ids, weights);
        std::vector<uint32_t> v(rows * k);
        read(*ids.buffer, ids.offset * sizeof(float), v.data(), v.size() * sizeof(uint32_t));
        picks.push_back(std::move(v));
    }
    void topk_rows(backend::Slice ids, backend::CSlice scores, backend::CSlice lens, size_t rows, size_t n, size_t k, uint32_t offset) override {
        CpuBackend::topk_rows(ids, scores, lens, rows, n, k, offset);
        std::vector<uint32_t> v(rows * k);
        read(*ids.buffer, ids.offset * sizeof(float), v.data(), v.size() * sizeof(uint32_t));
        index_picks.push_back(std::move(v));
        index_k.push_back(k);
    }
    std::vector<size_t> index_k;
    void candidate_blocks(backend::Slice blocks, backend::CSlice scores, backend::CSlice lens, size_t rows, size_t n, size_t block_size, size_t k) override {
        CpuBackend::candidate_blocks(blocks, scores, lens, rows, n, block_size, k);
        std::vector<uint32_t> v(rows * k);
        read(*blocks.buffer, blocks.offset * sizeof(float), v.data(), v.size() * sizeof(uint32_t));
        candidates.push_back(std::move(v));
        candidate_k = k;
    }
    size_t candidate_k = 0;
    void hc_expand(backend::Slice dst, backend::CSlice f, backend::CSlice stream, backend::CSlice post, backend::CSlice comb, size_t rows, size_t hc, size_t dim,
                   backend::CombOrder order = backend::CombOrder::source_dest, backend::HcWeights weights = backend::HcWeights::per_row) override {
        outputs.push_back(take(f, rows * dim));
        CpuBackend::hc_expand(dst, f, stream, post, comb, rows, hc, dim, order, weights);
    }
};

// A file on tensor groups of `width` CPUs (docs/TENSOR-SPLIT.md): the same bits over runs, prompt slices and two staged groups, and one CPU's rows within F32 sum order.
void groups(const std::string& path, size_t width) {
    gguf::GGUFModel m = gguf::read_gguf(path);
    gguf::map_payload(m);
    const infer::ModelWeights w = infer::gguf_weights(m);
    const infer::deepseek4::Config c = config_of(m);
    const size_t V = c.vocab, L = size_t(c.n_layer);
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < 40; ++i) ids.push_back((i * 37 + 5) % uint32_t(V));
    // `stages` groups of `w` CPUs, the layers cut evenly between them.
    const auto logits = [&](size_t w_, size_t stages, int ubatch) {
        std::vector<backend::BackendPtr> backends;
        for (size_t d = 0; d < w_ * stages; ++d) {
            backends.push_back(backend::make_cpu_backend());
            backends.back()->set_threads(1);
        }
        infer::Placement placement;
        for (size_t l = 0; l < L; ++l) placement.mixer_device.push_back(int(l * stages / L * w_));
        placement.ffn_device = placement.mixer_device;
        placement.output_device = placement.mixer_device.back();
        placement.width = w_;
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        infer::Model model(w, std::move(backends), placement, options);
        model.set_ubatch(ubatch);
        std::vector<float> out;
        model.score(ids, [&](size_t, const float* row) { out.insert(out.end(), row, row + V); });
        for (size_t i = 0; i < 4; ++i) {
            const float* row = model.step(&ids[i], 1);
            out.insert(out.end(), row, row + V);
        }
        return out;
    };
    const std::string group = "a group of " + std::to_string(width) + " CPUs";
    const std::vector<float> one = logits(1, 1, 3), got = logits(width, 1, 3);
    require(got.size() == one.size() && std::all_of(got.begin(), got.end(), [](float x) { return std::isfinite(x); }), group + " gives 44 finite rows");
    require(!std::memcmp(logits(width, 1, 3).data(), got.data(), got.size() * sizeof(float)), group + " gives the same bits on a second run");
    require(!std::memcmp(logits(width, 1, 40).data(), got.data(), got.size() * sizeof(float)), group + " gives the same bits for the prompt in one pass and in slices of 3");
    require(!std::memcmp(logits(width, 2, 3).data(), got.data(), got.size() * sizeof(float)), "two staged groups of " + std::to_string(width) + " give one group's bits");
    double most = 0, scale = 0;
    size_t argmax = 0;
    for (size_t r = 0; r < 44; ++r) {
        const float* a = &one[r * V];
        const float* b = &got[r * V];
        for (size_t v = 0; v < V; ++v) {
            most = std::max(most, std::fabs(double(a[v]) - double(b[v])));
            scale = std::max(scale, std::fabs(double(a[v])));
        }
        argmax += std::max_element(a, a + V) - a == std::max_element(b, b + V) - b;
    }
    std::cout << "arch-deepseek4: " << group << ", alone and staged twice, gives the same 44 rows over runs and prompt slices, within " << most << " of one CPU's (largest logit "
              << scale << ", bound 1e-4), the same top token at " << argmax << " of 44\n";
    require(most <= 1e-4 && argmax == 44, group + " within 1e-4 of one CPU's logits with every top token the same");
    // Every member picks the same experts, index entries and candidate blocks, which the replicated chain computes on each.
    std::vector<std::shared_ptr<Recorder>> members;
    std::vector<backend::BackendPtr> backends;
    for (size_t i = 0; i < width; ++i) {
        members.push_back(std::make_shared<Recorder>());
        backends.push_back(members.back());
    }
    infer::Placement placement;
    placement.mixer_device = placement.ffn_device = std::vector<int>(L, 0);
    placement.width = width;
    infer::ModelOptions options;
    options.dtype = backend::Dtype::f32;
    infer::Model model(w, std::move(backends), placement, options);
    model.set_ubatch(int(ids.size()));
    model.prefill(ids);
    require(members[0]->picks.size() == L && !members[0]->index_picks.empty() && !members[0]->candidates.empty(), group + " records a routing a layer and index and candidate picks");
    for (size_t i = 1; i < width; ++i)
        require(members[i]->picks == members[0]->picks && members[i]->index_picks == members[0]->index_picks && members[i]->candidates == members[0]->candidates,
                group + ": member " + std::to_string(i) + " picks member 0's experts, index entries and candidate blocks");
    std::cout << "arch-deepseek4: every member of " << group << " picks the same experts, index entries and candidate blocks over the 40-token prompt\n";
}

// The golden's sequence through Model::forward on the writer's file in one F32 pass: every layer's sublayer outputs y against the reference's.
// Second lines: their coefficients and router picks, the index picks of layers 2, 4, 5 and 7, and layer 5's candidate blocks, which on a group of `width` CPUs every member records alike (docs/DEEPSEEK4.md, section 7).
void forward_records(const std::string& path, size_t width = 1) {
    gguf::GGUFModel file = gguf::read_gguf(path);
    gguf::map_payload(file);
    const infer::deepseek4::Config c = config_of(file);
    const size_t H = size_t(c.hc_count), E = size_t(c.n_embd);
    std::vector<std::shared_ptr<Recorder>> members;
    std::vector<backend::BackendPtr> backends;
    for (size_t m = 0; m < width; ++m) {
        members.push_back(std::make_shared<Recorder>());
        backends.push_back(members.back());
    }
    const std::shared_ptr<Recorder> recorder = members[0];
    infer::ModelOptions options;
    options.dtype = backend::Dtype::f32;
    infer::Placement placement;
    placement.mixer_device = placement.ffn_device = std::vector<int>(size_t(c.n_layer), 0);
    placement.width = width;
    infer::Model model(infer::gguf_weights(file), std::move(backends), placement, options);
    const std::vector<uint64_t> sequence = wholes(field(golden.root, "sequence"));
    model.set_ubatch(int(sequence.size()));
    model.prefill(std::vector<uint32_t>(sequence.begin(), sequence.end()));
    const size_t rows = sequence.size(), layers = size_t(c.n_layer);
    const std::string on = width > 1 ? " on a group of " + std::to_string(width) + " CPUs" : "";
    for (size_t m = 1; m < width; ++m)
        require(members[m]->picks == recorder->picks && members[m]->index_picks == recorder->index_picks && members[m]->candidates == recorder->candidates &&
                    members[m]->outputs == recorder->outputs,
                "member " + std::to_string(m) + " records member 0's router picks, index picks, candidate blocks and summed sublayer outputs");
    require(recorder->outputs.size() == 2 * layers && recorder->coefficients.size() == 2 * layers && recorder->picks.size() == layers &&
                recorder->index_picks.size() == 4 && recorder->candidates.size() == 1,
            "two sublayer outputs, two coefficient sets and a routing a layer, four index selections and one of candidate blocks");
    const auto close = [&](const jmini::Value& want, const float* got, size_t n, const std::string& what, double& most) {
        const auto& list = want.asArray();
        require(list.size() == n, what + " holds " + std::to_string(n) + " values");
        for (size_t i = 0; i < n; ++i) most = std::max(most, std::fabs(double(got[i]) - list[i].num));
    };
    for (size_t l = 0; l < layers; ++l)
        for (const auto& [part, at, what] : {std::tuple{"attn", 2 * l, "attention"}, std::tuple{"ffn", 2 * l + 1, "FFN"}}) {
            const std::string layer = "layer " + std::to_string(l) + "'s ";
            double most = 0;
            for (const auto& [key, want] : field(field(field(golden.root, "outputs"), std::to_string(l).c_str()), part).obj) {
                const size_t r = size_t(std::stoul(key));
                require(r < rows, "the reference's output position " + key);
                close(want, &recorder->outputs[at][r * E], E, layer + what + " output at position " + key, most);
            }
            std::cout << "arch-deepseek4: " << layer << what << " output y through Model::forward" << on << " differs from the reference's by at most " << most << " (bound 1e-5)\n";
            require(most <= 1e-5, layer + what + " output y within 1e-5 of the reference's");
        }
    const auto coefficients = [&](const Recorder::Coefficients& got, size_t l, const char* part, const std::string& what) {
        double worst = 0;
        for (const auto& [key, at] : field(field(field(golden.root, "sinkhorn"), std::to_string(l).c_str()), part).obj) {
            const size_t r = size_t(std::stoul(key));
            close(field(at, "pre"), &got.pre[r * H], H, what + " pre at " + key, worst);
            close(field(at, "post"), &got.post[r * H], H, what + " post at " + key, worst);
            std::vector<float> flat;
            for (const jmini::Value& row : field(at, "comb").asArray())
                for (const jmini::Value& v : row.asArray()) flat.push_back(float(v.num));
            require(flat.size() == H * H, what + " comb at " + key + " is hc x hc");
            for (size_t i = 0; i < H * H; ++i) worst = std::max(worst, std::fabs(double(got.comb[r * H * H + i]) - double(flat[i])));
        }
        std::cout << "arch-deepseek4: " << what << " through Model::forward differ from the reference's by at most " << worst << " (bound 1e-5)\n";
        require(worst <= 1e-5, what + " within 1e-5 of the reference's");
    };
    const size_t k = size_t(c.n_expert_used);
    for (size_t l = 0; l < layers; ++l) {
        const std::string layer = "layer " + std::to_string(l) + "'s ";
        coefficients(recorder->coefficients[2 * l], l, "attn", layer + "attention coefficients");
        coefficients(recorder->coefficients[2 * l + 1], l, "ffn", layer + "FFN coefficients");
        // The reference lists each row's picks sorted; llmx keeps them in score order.
        const auto& router = field(field(field(golden.root, "selections"), "router"), std::to_string(l).c_str()).asArray();
        require(router.size() == rows, "the reference routes every row of layer " + std::to_string(l));
        for (size_t r = 0; r < rows; ++r) {
            std::vector<uint32_t> got(recorder->picks[l].begin() + std::ptrdiff_t(r * k), recorder->picks[l].begin() + std::ptrdiff_t((r + 1) * k));
            std::sort(got.begin(), got.end());
            const std::vector<uint64_t> want = wholes(router[r]);
            require(std::equal(got.begin(), got.end(), want.begin(), want.end()), layer + "router picks at row " + std::to_string(r));
        }
        require(true, layer + "router picks equal the reference's at all " + std::to_string(rows) + " rows");
    }
    // The reference lists each row's reachable picks in position order, as topk_rows writes them before the unreachable ones.
    const char* const sources[] = {"2", "4", "5", "7"};
    for (size_t i = 0; i < 4; ++i) {
        const char* l = sources[i];
        const auto& index = field(field(field(golden.root, "selections"), "index"), l).asArray();
        const size_t k = recorder->index_k[i];
        require(index.size() == rows, std::string("the reference selects at every row of layer ") + l);
        for (size_t r = 0; r < rows; ++r) {
            std::vector<uint32_t> got;
            for (size_t j = 0; j < k; ++j)
                if (const uint32_t id = recorder->index_picks[i][r * k + j]; id != UINT32_MAX) got.push_back(id);
            const std::vector<uint64_t> want = wholes(index[r]);
            require(std::equal(got.begin(), got.end(), want.begin(), want.end()), std::string("layer ") + l + "'s index picks at row " + std::to_string(r));
        }
        require(true, std::string("layer ") + l + "'s index picks equal the reference's at all " + std::to_string(rows) + " rows");
    }
    // The reference's candidate mask, read back as its blocks in ascending order.
    const auto& blocks = field(field(field(golden.root, "selections"), "candidate"), "5").asArray();
    require(blocks.size() == rows, "the reference keeps candidate blocks at every row of layer 5");
    for (size_t r = 0; r < rows; ++r) {
        std::vector<uint32_t> got;
        for (size_t j = 0; j < recorder->candidate_k; ++j)
            if (const uint32_t id = recorder->candidates[0][r * recorder->candidate_k + j]; id != UINT32_MAX) got.push_back(id);
        std::sort(got.begin(), got.end());
        const std::vector<uint64_t> want = wholes(blocks[r]);
        require(std::equal(got.begin(), got.end(), want.begin(), want.end()), "layer 5's candidate blocks at row " + std::to_string(r));
    }
    require(true, "layer 5's candidate blocks equal the reference's at all " + std::to_string(rows) + " rows");
}

// The writer's file widened to a 1024-token context: a 512-row prompt in one pass and in slices of 1, 3 and 16, then 8 decode steps.
// score gives every slice the prompt's extent, so every prompt row takes the CPU's one prompt row class and every step its decode class, and the rows must be the same bits.
void slices(const std::string& path) {
    gguf::GGUFModel file = gguf::read_gguf(path);
    gguf::map_payload(file);
    put(file, P + "context_length", scalar(gguf::V_UINT32, 1024));
    const infer::ModelWeights w = infer::gguf_weights(file);
    const size_t V = golden["vocab_size"];
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < 512; ++i) ids.push_back(uint32_t((i * 2654435761u >> 9) % V));
    const auto run = [&](int ubatch) {
        auto cpu = backend::make_cpu_backend();
        cpu->set_threads(1);
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        infer::Model model(w, std::move(cpu), options);
        model.set_ubatch(ubatch);
        std::vector<float> out;
        model.score(ids, [&](size_t, const float* row) { out.insert(out.end(), row, row + V); });
        for (size_t i = 0; i < 8; ++i) {
            const float* row = model.step(&ids[i * 61], 1);
            out.insert(out.end(), row, row + V);
        }
        return out;
    };
    const std::vector<float> whole = run(512);
    require(whole.size() == 520 * V && std::all_of(whole.begin(), whole.end(), [](float x) { return std::isfinite(x); }), "the 512-row pass's 520 finite rows");
    for (int ubatch : {1, 3, 16}) {
        const std::vector<float> got = run(ubatch);
        size_t differ = 0;
        for (size_t r = 0; r < 520; ++r) differ += std::memcmp(&got[r * V], &whole[r * V], V * sizeof(float)) != 0;
        std::cout << "arch-deepseek4: a 512-row prompt in slices of " << ubatch << " and 8 steps: " << differ << " of 520 rows differ from one pass\n";
        require(differ == 0, "a 512-row prompt in slices of " + std::to_string(ubatch) + " gives one pass's bits");
    }
}

// The reference's prefill-then-decode runs at 128 and 129 on the writer's file: the prefix read as one prompt pass, then every later id as a decode step, all 200 rows held to the golden's logits within 2e-5.
// Above a `width` of 1 on a tensor group of that many CPUs.
void prefill_then_decode(const std::string& path, size_t width = 1) {
    // Counts the host writes of one row's window ids.
    struct Writes : backend::CpuBackend {
        size_t row = 0, ids = 0;
        void write(backend::Buffer& dst, size_t off, const void* src, size_t bytes) override {
            ids += bytes == row;
            CpuBackend::write(dst, off, src, bytes);
        }
    };
    gguf::GGUFModel file = gguf::read_gguf(path);
    gguf::map_payload(file);
    const infer::ModelWeights w = infer::gguf_weights(file);
    const size_t V = golden["vocab_size"];
    const std::vector<uint64_t> wide = wholes(field(golden.root, "sequence"));
    const std::vector<uint32_t> sequence(wide.begin(), wide.end());
    const auto& want = field(golden.root, "logits").asArray();
    require(want.size() == sequence.size(), "the golden's logits hold a row a position");
    const std::string on = width > 1 ? " on a group of " + std::to_string(width) + " CPUs" : "";
    for (size_t length : {size_t(128), size_t(129)}) {
        std::vector<std::shared_ptr<Writes>> counted;
        std::vector<backend::BackendPtr> members;
        for (size_t m = 0; m < width; ++m) {
            counted.push_back(std::make_shared<Writes>());
            counted.back()->row = size_t(config_of(file).window) * sizeof(uint32_t);
            counted.back()->set_threads(1);
            members.push_back(counted.back());
        }
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        infer::Placement placement;
        placement.mixer_device = placement.ffn_device = std::vector<int>(size_t(golden["n_layers"]), 0);
        placement.width = width;
        infer::Model model(w, std::move(members), placement, options);
        model.set_ubatch(int(length));
        std::vector<float> got;
        model.score(std::vector<uint32_t>(sequence.begin(), sequence.begin() + std::ptrdiff_t(length)), [&](size_t, const float* row) { got.insert(got.end(), row, row + V); });
        for (const auto& c : counted) c->ids = 0;
        for (size_t p = length; p < sequence.size(); ++p) {
            const float* row = model.step(&sequence[p], 1);
            got.insert(got.end(), row, row + V);
        }
        require(got.size() == sequence.size() * V, "a row a position");
        for (const auto& c : counted) require(!c->ids, "a reply step's window ids go with the attention call, not as " + std::to_string(c->ids) + " writes into the arena");
        double most = 0;
        for (size_t p = 0; p < sequence.size(); ++p) {
            const auto& row = want[p].asArray();
            require(row.size() == V, "the golden's row " + std::to_string(p));
            for (size_t i = 0; i < V; ++i) most = std::max(most, std::fabs(double(got[p * V + i]) - row[i].num));
        }
        std::cout << "arch-deepseek4: a " << length << "-token prefill then " << sequence.size() - length << " decode steps" << on << ": logits within " << most << " of the reference (bound 2e-5)\n";
        require(most <= 2e-5, "the prefill of " + std::to_string(length) + " then decode" + on + " within 2e-5 of the reference's logits");
    }
}

// The packed cache against f32 on the writer's file: a 129-token prefill in passes of 7, then decode steps, every logit the same bits, and the storages' bytes those of the packed rows.
void native_cache(const std::string& path) {
    gguf::GGUFModel file = gguf::read_gguf(path);
    gguf::map_payload(file);
    const infer::ModelWeights w = infer::gguf_weights(file);
    const size_t V = golden["vocab_size"];
    const std::vector<uint64_t> wide = wholes(field(golden.root, "sequence"));
    const std::vector<uint32_t> sequence(wide.begin(), wide.end());
    size_t bytes[2] = {0, 0};
    std::vector<float> got[2];
    for (int f32 = 0; f32 < 2; ++f32) {
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        if (f32) {
            options.kv_k = options.kv_v = backend::KVType::f32;
            options.kv_k_given = options.kv_v_given = true;
        }
        infer::Model model(w, backend::make_cpu_backend(), options);
        model.set_ubatch(7);
        model.score(std::vector<uint32_t>(sequence.begin(), sequence.begin() + 129), [&](size_t, const float* row) { got[f32].insert(got[f32].end(), row, row + V); });
        for (size_t q = 129; q < sequence.size(); ++q) {
            const float* row = model.step(&sequence[q], 1);
            got[f32].insert(got[f32].end(), row, row + V);
        }
        bytes[f32] = model.kv_allocated_bytes();
    }
    require(got[0].size() == sequence.size() * V && !std::memcmp(got[0].data(), got[1].data(), got[0].size() * sizeof(float)),
            "a prefill and decode steps under native give the f32 cache's logits bit for bit");
    std::cout << "arch-deepseek4: native and f32 give the same logits over " << sequence.size() << " positions; the pooled rows take " << bytes[0] << " and " << bytes[1]
              << " bytes\n";
    require(bytes[0] < bytes[1], "the packed pooled rows take fewer bytes than f32's");
}

// The held cases and those of a writer's file run in parts, each a process of its own that ends in time on a slow machine (tests/deepseek4.py); without a part a run takes them all.
constexpr size_t kHeldParts = 6, kFileParts = 4;
size_t run_part = 0, part_cases = 0, part_ran = 0;
std::string part_seconds;   // of each case this run took, in order
std::chrono::steady_clock::time_point part_began;
bool part_open = false;     // a case runs since part_began

void end_case() {
    char took[32];
    std::snprintf(took, sizeof(took), " %.1f", std::chrono::duration<double>(std::chrono::steady_clock::now() - part_began).count());
    if (part_open) part_seconds += took;
    part_open = false;
}

// Whether this run takes a case of `part`; every run counts all of them, so the parts' cases add up to the whole's.
bool part_case(size_t part, size_t parts) {
    if (part < 1 || part > parts) throw std::runtime_error("a case of part " + std::to_string(part) + " is in no part");
    const bool takes = !run_part || run_part == part;
    end_case();
    ++part_cases, part_ran += takes;
    part_open = takes, part_began = std::chrono::steady_clock::now();
    return takes;
}
void print_part(const char* mode, size_t parts) {
    end_case();
    std::cout << "arch-deepseek4: " << mode << " part " << run_part << " of " << parts << " ran " << part_ran << " of " << part_cases << " cases, in seconds" << part_seconds << "\n";
}
bool held_case(size_t part) { return part_case(part, kHeldParts); }
bool file_case(size_t part) { return part_case(part, kFileParts); }

// A 256-row prompt over slots for half of each layer's experts is one held pass, its feed-forward one step a layer, or steps of whole ubatches where the device prices a step's rows.
// Either way the prompt's logits and 8 decode steps after it have the bits of a slot for every expert, so the slots sized to a step's rows (ModelPlan::step_slots) hold nothing a later step or layer reads.
void held_steps(const std::string& path) {
    // The prompt draws the image id as text, so each part and each step must read its own rows' marks.
    const VisionFile vision(path, 1024);
    gguf::GGUFModel file = gguf::read_gguf(vision.path);
    gguf::map_payload(file);
    const infer::ModelWeights w = infer::gguf_weights(file);
    const size_t V = golden["vocab_size"], L = golden["n_layers"], X = golden["n_routed_experts"], rows = 256, ubatch = 16, room = size_t(1) << 30;
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < rows; ++i) ids.push_back(uint32_t((i * 2654435761u >> 9) % V));
    require(infer::plan_model(w).text_position_images == uint32_t(V - 1) && std::count(ids.begin(), ids.end() - ubatch, uint32_t(V - 1)), "the prompt's first parts hold the image id");
    size_t expert_bytes = 0;
    for (const auto& t : w.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / X;
    require(expert_bytes > 0 && X >= 2, "the file's routed experts");
    const auto run = [&](size_t cache, size_t per_row, const std::string& how, size_t most_steps) {
        auto d = std::make_shared<SteppedCache>();
        d->room = room;
        d->per_row = per_row;
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        options.state_slots = options.checkpoint_slots = 2;
        infer::PlacementRequest request;
        request.names = {"device"};
        request.ubatch = (int)ubatch;
        request.cpu_moe = -1;
        request.expert_cache = cache;
        infer::PlacedModel placed = infer::place_model(w, std::vector<backend::BackendPtr>{d}, request, options);
        placed.model->fill_homes(placed.model->home_stacks());
        check_kept_inside(*placed.model, (int)ubatch);
        d->steps.clear();
        d->marks.clear();
        std::vector<float> out = placed.model->prefill(ids);
        size_t layers = 0, steps = 0;
        uint64_t pass = 0;
        if (most_steps) {
            require(d->fewer && placed.model->prefill_slices() == 1, "a prompt over half the experts' slots " + how + " is one held pass");
            for (const auto& [stack, ran] : d->steps) {
                ++layers;
                steps = std::max(steps, ran.size());
                const size_t step = ran[0];
                bool even = step % ubatch == 0 && ran.size() == (rows + step - 1) / step && (most_steps == 1 ? ran.size() == 1 : ran.size() >= 2);
                for (size_t i = 0; even && i < ran.size(); ++i) even = ran[i] == std::min(step, rows - i * step);
                require(even, "a layer " + how + " runs its " + std::to_string(rows) + " rows in " + std::to_string(ran.size()) + " slotted steps, the first of " + std::to_string(step));
                // The host tier keeps the layer's experts until its last step, for the pass that names them (ExpertTier::take).
                const auto& said = d->marks[stack];
                if (!pass && !said.empty()) pass = said[0].second;
                bool named = pass && said.size() == ran.size() && said.back().first == backend::HeldStep::last;
                for (size_t i = 0; named && i < said.size(); ++i) named = said[i].second == pass && (i + 1 == said.size() || said[i].first == backend::HeldStep::open);
                require(named, "a layer " + how + " names its " + std::to_string(ran.size()) + " steps open and the last one last, each for the pass");
            }
            require(layers == L, "every layer " + how + " runs its slots");
            // The head gathers the streams of the rows that want logits, here one, so a held pass's arena holds them for a part's rows, which a later pass within the ubatch may all want, and not for every row.
            auto twin = std::make_shared<SteppedCache>();
            twin->room = room;
            twin->per_row = per_row;
            const infer::PlannedModel planned = infer::plan_placement(w, std::vector<backend::BackendPtr>{twin}, request, options);
            const auto& plan = planned.architecture;
            const size_t held = std::max(rows, planned.placement.held_rows), step = std::min(held, std::max(ubatch, planned.placement.step_rows));
            // Only the streams, both pres, the routing rows and their bias, the pooled rows and the picks later layers read outlive a call; the coefficients and a sublayer's input and output are a step's.
            // The mixer's own rows, the experts' rows and the head's lie over each other.
            const auto size = [&](const char* name) { return size_t(golden[name]); };
            const size_t hc = size("hc_mult"), E = size("dim"), kept = hc * E + 2 * hc + 2 * X + 2 * size("n_activated_experts") + size("head_dim") + size("index_head_dim") + index_lengths() + size("index_topk") + size("candidate_topk_blocks");
            const size_t call = (2 + hc) * hc + hc + hc * hc + 2 * E, experts = 3 * (size("n_activated_experts") + 1) * size("moe_inter_dim"), head = hc * E + hc + E;
            // A position slot holds the model's 1024 positions.
            infer::ModelPlan covered = plan;
            infer::cover_positions(covered, 1024);
            size_t mixer = 0;
            for (size_t i : plan.mixer_slots) mixer += covered.slots.at(i);
            // The Engram layers' lookup is done before their attention begins, so its rows lie over the attention's.
            const size_t engram = golden.engram_layers.empty() ? 0 : (size("engram_max_ngram_size") - 1) * size("engram_n_heads") * size("engram_head_dim") + 3 * hc * E + E;
            mixer = std::max(engram, mixer - engram);
            const size_t floats = held * kept + step * call + std::max({ubatch * mixer, step * experts, ubatch * head});
            require(d->arena && d->arena <= floats * sizeof(float) + 64 * plan.slots.size(),
                    "a held pass of " + std::to_string(held) + " rows " + how + " has an arena of " + std::to_string(d->arena) + " bytes, past the " + std::to_string(floats * sizeof(float)) +
                        " of the head's streams for a part's rows");
            const infer::DeviceBudget unpriced{};
            const size_t each = infer::held_bytes(plan, unpriced, held, step, ubatch, held), one = infer::held_bytes(plan, unpriced, held, step, ubatch, 1);
            const size_t under = held * head - std::min(held * head, std::max({ubatch * mixer, step * experts, ubatch * head}));
            require(each - one == under * sizeof(float), "a held pass of " + std::to_string(held) + " rows that keeps one logits row is priced " + std::to_string(each - one) +
                                                             " bytes under one that keeps a row each, not the " + std::to_string(under * sizeof(float)) + " the head's rows reach past the mixer's and the experts'");
        }
        std::map<SteppedCache::Layer, size_t> prompt;
        for (const auto& [stack, said] : d->marks) prompt[stack] = said.size();
        for (size_t i = 0; i < 8; ++i) {
            const float* row = placed.model->step(&ids[i * 31], 1);
            out.insert(out.end(), row, row + V);
        }
        // A decode step is in no held pass.
        bool plain = true;
        for (const auto& [stack, said] : d->marks)
            for (size_t i = prompt[stack]; i < said.size(); ++i) plain = plain && said[i].first == backend::HeldStep::none && said[i].second == 0;
        require(plain, "the decode steps after a prompt " + how + " name no held step and no pass");
        return std::pair<std::vector<float>, size_t>{std::move(out), steps};
    };
    const std::vector<float> want = run(size_t(1) << 28, 0, "", 0).first;
    require(want.size() == 9 * V && std::all_of(want.begin(), want.end(), [](float x) { return std::isfinite(x); }), "the resident prompt's 9 finite rows");
    const size_t half = L * (X / 2) * expert_bytes;
    const auto whole = run(half, 0, "on a device that prices no scratch", 1);
    require(!std::memcmp(whole.first.data(), want.data(), want.size() * sizeof(float)), "a held pass of one step a layer gives the bits of a slot for every expert");
    const auto stepped = run(half, room / infer::kHeldShare / (4 * ubatch), "on a device that prices a step's rows", 2);
    require(!std::memcmp(stepped.first.data(), want.data(), want.size() * sizeof(float)), "a held pass in feed-forward steps gives the bits of a slot for every expert");
    std::cout << "arch-deepseek4: a " << rows << "-row held pass in up to " << stepped.second << " feed-forward steps a layer and 8 decode steps give the bits of every expert resident\n";
}

// A SteppedCache that keeps each slotted step's view and every lend's lists, applying no lend, as its steps read the host's experts.
struct LendCache : SteppedCache {
    struct Seen {
        size_t usable = 0;
        backend::HeldStep held = backend::HeldStep::none;
    };
    std::map<uint32_t, std::vector<Seen>> views;                  // by pool tag, each slotted step's view in order
    std::vector<std::vector<std::pair<uint32_t, size_t>>> lends;  // each expert_lend's lists, as tag and length
    std::vector<size_t> lent;                                     // each expert_lend's count of moved slots
    std::vector<bool> keeps;                                      // whether each expert_lend keeps the closing layer's most needed experts
    size_t row0 = 0;                                              // of those, the ones whose needs count row 0 alone, each pick as one (ExpertTier::count_together)
    uint64_t emptied = 0;                                         // the last slotted step's count of the times its pool started over (ExpertTier::empty_pool)
    size_t pool = 0, experts = 0;
    size_t fail_at = ~size_t(0), calls = 0;       // the expert_lend call, counted from 0, that throws before recording anything
    size_t fail_step = ~size_t(0), stepped = 0;  // and the slotted step
    void moe_step(const backend::MoeStep& m, backend::Slice h, backend::Slice y, size_t nin, size_t rows, backend::RowRuns runs, backend::Dtype dtype) override {
        if (m.slots && stepped++ == fail_step) throw std::runtime_error("a planted slotted step failure");
        if (m.slots) views[m.slots->tag].push_back({m.slots->usable(), m.held}), pool = m.slots->slots, experts = m.slots->n_expert;
        if (m.slots && m.slots->tier) emptied = m.slots->tier->emptied(m.slots->tier_layer);
        SteppedCache::moe_step(m, h, y, nin, rows, runs, dtype);
    }
    void expert_lend(const backend::ExpertSlots& c, const backend::ExpertLend& d) override {
        if (calls++ == fail_at) throw std::runtime_error("a planted expert_lend failure");
        d.words(c);
        lends.emplace_back();
        for (const backend::ExpertLend::List& l : d.lists) lends.back().push_back({l.tag, l.slots.size()});
        lent.push_back(d.slots.size());
        keeps.push_back(!d.need.empty());
        row0 += keeps.back() && d.need.open.size() == 1 && d.need.open[0].turn == 0 && d.need.open[0].weight == 1;
    }
};

// A held pass over the host tier opens each layer it runs in several steps: one lend grows its view before its first step and one gives it back after its last, with every lender keeping a slot (docs/TESTS.md, arch-deepseek4).
void held_lend(const std::string& path) {
    const gguf::GGUFModel file = gguf::read_gguf(path);
    const infer::ModelWeights w = infer::gguf_weights(file);
    const size_t V = golden["vocab_size"], L = golden["n_layers"], X = golden["n_routed_experts"], rows = 200, ubatch = 16, room = size_t(1) << 30;
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < rows; ++i) ids.push_back(uint32_t((i * 2654435761u >> 9) % V));
    size_t expert_bytes = 0;
    for (const auto& t : w.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / X;
    require(expert_bytes > 0 && X >= 4 && L >= 2, "the file's routed experts over two layers");
    const auto load = [&](size_t cache, size_t per_row, std::shared_ptr<LendCache> d, std::optional<size_t> host = {}, bool profile = true) {
        d->room = room;
        d->per_row = per_row;
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        options.kv_tokens = 1024;
        // The host states this much free memory on every machine, so the tier holds what `host` allows.
        options.host_memory = [] { return std::optional<size_t>(size_t(64) << 30); };
        infer::PlacementRequest request;
        request.names = {"device"};
        request.dtype = backend::Dtype::f32;
        request.ubatch = (int)ubatch;
        request.cpu_moe = -1;
        request.expert_cache = cache, request.expert_host = host;
        // A profile that names no expert, so each request's own picks rank them.
        if (profile) request.expert_seen.resize(L);
        return infer::load_model(path, std::vector<backend::BackendPtr>{d}, request, options, {}, infer::LoadMode::mapped);
    };
    const auto use = [&](infer::LoadedModel* loaded, LendCache& d) {
        d.steps.clear(), d.marks.clear(), d.views.clear(), d.lends.clear(), d.lent.clear(), d.keeps.clear(), d.row0 = 0;
        std::vector<float> out = loaded->model->prefill(ids);
        for (size_t i = 0; i < 8; ++i) {
            const float* row = loaded->model->step(&ids[i * 23], 1);
            out.insert(out.end(), row, row + V);
        }
        return out;
    };
    const auto run = [&](size_t cache, size_t per_row, std::shared_ptr<LendCache> d) { return use(load(cache, per_row, d).get(), *d); };
    const std::vector<float> want = run(size_t(1) << 28, 0, std::make_shared<LendCache>());
    require(want.size() == 9 * V, "the resident prompt's 9 rows");
    auto d = std::make_shared<LendCache>();
    const std::vector<float> got = run(L * (X - 1) * expert_bytes, room / infer::kHeldShare / (4 * ubatch), d);
    require(!std::memcmp(got.data(), want.data(), want.size() * sizeof(float)), "a held pass whose layers borrow their pool's slots gives the bits of every expert resident");
    require(d->pool >= L * 2 && d->experts == X && d->views.size() == L, "every layer steps over one pool of " + std::to_string(d->pool) + " slots");
    size_t opened = 0, grown = 0;
    for (const auto& [tag, seen] : d->views) {
        size_t held = 0;
        while (held < seen.size() && seen[held].held != backend::HeldStep::none) ++held;
        require(held >= 2 && held < seen.size() && seen[held - 1].held == backend::HeldStep::last, "layer " + std::to_string(tag) + " runs its prompt in several held steps, then decodes");
        const size_t own = seen.back().usable;
        for (size_t i = held; i < seen.size(); ++i) require(seen[i].usable == own, "layer " + std::to_string(tag) + " decodes over its own " + std::to_string(own) + " slots after the pass");
        for (size_t i = 1; i < held; ++i) require(seen[i].usable == seen[0].usable, "layer " + std::to_string(tag) + "'s view changes inside its held steps");
        opened += seen[0].usable > own;
        grown = std::max(grown, seen[0].usable);
    }
    // One lend opens a layer and one closes it, each naming the borrower's list, and no list is left empty, which would read as the whole pool.
    require(opened >= 1 && grown > d->pool / L, "no layer's held steps run over more slots than its own (" + std::to_string(grown) + " at most of " + std::to_string(d->pool) + ")");
    require(d->lends.size() == 2 * opened, std::to_string(d->lends.size()) + " lends for " + std::to_string(opened) + " opened layers");
    for (size_t i = 0; i < d->lends.size(); ++i) {
        require(d->lent[i] > 0 && d->lends[i].size() >= 2, "lend " + std::to_string(i) + " moves no slot or lists one layer");
        require(d->keeps[i] == (i % 2 == 1), "lend " + std::to_string(i) + (i % 2 ? " closes a layer without keeping its most needed experts" : " opens a layer and keeps experts"));
        for (const auto& [tag, n] : d->lends[i]) require(n >= 1, "lend " + std::to_string(i) + " leaves layer " + std::to_string(tag) + " no slot");
    }
    // Without a profile the closes rank by all requests' picks together, over the same slots and with the same bits.
    auto s = std::make_shared<LendCache>();
    const std::vector<float> shared = use(load(L * (X - 1) * expert_bytes, room / infer::kHeldShare / (4 * ubatch), s, {}, false).get(), *s);
    require(!std::memcmp(shared.data(), want.data(), want.size() * sizeof(float)), "a held pass whose closes rank by all requests together does not give the bits of every expert resident");
    require(s->row0 == opened && d->row0 == 0, std::to_string(s->row0) + " of " + std::to_string(opened) + " closes without a profile count the shared row alone, and " + std::to_string(d->row0) + " with one");
    require(s->lends.size() == d->lends.size(), "a held pass without a profile makes other lends");
    for (const auto& [tag, seen] : s->views) require(seen.back().usable == d->views.at(tag).back().usable, "layer " + std::to_string(tag) + " decodes over another view without a profile");
    // The first layer's close fails before the device records it: the tier keeps the layer open, the failed pass's roll_back gives it back, and the next pass has every expert's bits.
    auto f = std::make_shared<LendCache>();
    f->fail_at = 1;
    std::unique_ptr<infer::LoadedModel> failing = load(L * (X - 1) * expert_bytes, room / infer::kHeldShare / (4 * ubatch), f);
    bool threw = false;
    try {
        failing->model->prefill(ids);
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("planted expert_lend") != std::string::npos;
    }
    require(threw, "a failed close did not fail its pass");
    require(f->lends.size() == 2 && f->lent[1] == f->lent[0], "the failed pass's roll_back did not give back what the failed close held (" + std::to_string(f->lends.size()) + " lends)");
    require(!f->keeps[1], "a failed pass's return moved experts whose pulls may not have landed");
    const std::vector<float> again = use(failing.get(), *f);
    require(!std::memcmp(again.data(), want.data(), want.size() * sizeof(float)), "the pass after a failed close does not give the bits of every expert resident");
    for (const auto& [tag, seen] : f->views) require(seen.back().usable == d->views.at(tag).back().usable, "layer " + std::to_string(tag) + " decodes over another view after a failed close");
    // The first layer's open fails before the device records it: the tier gives the slots back at once, the pass fails, and the next pass has every expert's bits over each layer's own view.
    auto o = std::make_shared<LendCache>();
    o->fail_at = 0;
    std::unique_ptr<infer::LoadedModel> refused = load(L * (X - 1) * expert_bytes, room / infer::kHeldShare / (4 * ubatch), o);
    threw = false;
    try {
        refused->model->prefill(ids);
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("planted expert_lend") != std::string::npos;
    }
    require(threw && o->lends.empty(), "a failed open did not fail its pass before any lend was recorded (" + std::to_string(o->lends.size()) + " lends)");
    const std::vector<float> after = use(refused.get(), *o);
    require(!std::memcmp(after.data(), want.data(), want.size() * sizeof(float)), "the pass after a failed open does not give the bits of every expert resident");
    for (const auto& [tag, seen] : o->views) require(seen.back().usable == d->views.at(tag).back().usable, "layer " + std::to_string(tag) + " decodes over another view after a failed open");
    std::cout << "arch-deepseek4: a " << rows << "-row held pass opens " << opened << " of " << L << " layers to " << grown << " of " << d->pool << " pool slots in " << d->lends.size()
              << " lends, with the bits of every expert resident\n";
    // The planner has every router at the first pass's first step, and forecasts from some rows of its steps while host memory holds a quarter of the experts; with all of them there a prompt's forecast can start nothing and none is made.
    struct Foreseen final : LendCache {
        size_t layers = 0, lacked = 0, steps = 0, whole = 0;  // whole: the steps of so few rows that a forecast takes them all, as a prompt's remainder is
        backend::ExpertTier* tier = nullptr;
        void moe_step(const backend::MoeStep& m, backend::Slice h, backend::Slice y, size_t nin, size_t rows, backend::RowRuns runs, backend::Dtype dtype) override {
            if (m.slots && (tier = m.slots->tier))
                for (uint32_t l = 0; l < layers; ++l) lacked += tier->wants_router(l);
            if (m.slots) ++steps, whole += rows <= backend::ExpertTier::kAheadRows;
            LendCache::moe_step(m, h, y, nin, rows, runs, dtype);
        }
    };
    const auto prompted = [&](const std::shared_ptr<Foreseen>& f, std::optional<size_t> host) {
        f->layers = L;
        auto model = load(L * (X - 1) * expert_bytes, room / infer::kHeldShare / (4 * ubatch), f, host);
        model->model->prefill(ids);
        require(f->tier && !f->lacked, "the first prompt of a load ran a layer without every router the planner forecasts by");
        f->tier->settle();
        return model;
    };
    {
        const auto full = std::make_shared<Foreseen>();
        const auto held = prompted(full, {});
        const backend::ExpertTier::Counts c = full->tier->counts();
        require(c.filled == L * X && !c.forecasts && c.unserved == full->steps, "a prompt with " + std::to_string(c.filled) + " of " + std::to_string(L * X) + " experts in host memory made " + std::to_string(c.forecasts) + " forecasts and left out " + std::to_string(c.unserved) + " of " + std::to_string(full->steps) + " steps");
    }
    const auto first = std::make_shared<Foreseen>();
    const auto loaded = prompted(first, L * X * expert_bytes / 4);
    const backend::ExpertTier::Counts told = first->tier->counts();
    require(first->steps > first->whole && told.forecasts > first->whole && told.told + told.told_late > 0 && (first->whole || !told.picked[0]), "the first prompt's steps of more than " + std::to_string(backend::ExpertTier::kAheadRows) + " rows were not forecast from some of them: " + std::to_string(told.forecasts) + " forecasts of " + std::to_string(first->steps) + " steps, " + std::to_string(first->whole) + " of them short, " + std::to_string(told.told) + " experts named and " + std::to_string(told.told_late) +
                                                                                               " too late, " + std::to_string(told.picked[0]) + " of whole steps' picked");
    // A second prompt on the same sequence starts from no request's picks after a reset, and from the last one's where its history was kept.
    infer::Model& m = *loaded->model;
    const std::vector<uint32_t> next(ids.rbegin(), ids.rbegin() + 40);
    const auto turns = [&](size_t all, size_t on, const std::string& what) {
        const backend::ExpertTier::Counts c = first->tier->counts();
        require(c.turns == all && c.turns_on == on, what + ": " + std::to_string(c.turns) + " requests started and " + std::to_string(c.turns_on) + " of them went on with the last one's picks, not " + std::to_string(all) + " and " + std::to_string(on));
    };
    turns(1, 0, "the first prompt");
    m.reset();
    m.prefill(next);
    turns(2, 0, "another prompt after a reset");
    m.reset();
    infer::Sequence chat = m.make_sequence();
    m.prefill(chat, ids);
    m.end_turn(chat);
    m.prefill(chat, next);
    turns(4, 1, "a chat's second request");
    m.reset(chat);
    m.prefill(chat, next);
    turns(5, 1, "another prompt on the chat's sequence after a reset");
    m.prefill(chat, next);
    turns(6, 2, "a chat's next prompt whose last request nobody ended");
    infer::ExecContext ctx;
    // A running request reads its history again on another sequence and on its own, 48 rows in pieces of 16 whose first rows it once reused, and stays one request.
    for (const size_t reused : {0, 16}) {
        const auto pieces = [&](infer::Sequence& s) {
            for (size_t at = 0; at < 48; at += 16) {
                infer::BatchEntry piece{&s, ids.data() + at, 16, at == 32};
                piece.extent = at < reused ? reused : 48, piece.prompt = 48 - reused;
                m.forward(ctx, &piece, 1);
            }
        };
        infer::Sequence other = m.make_sequence();
        infer::Model::give_turn(other, m.take_turn(chat));
        m.reset(chat);   // the fixture has no state slot for both
        pieces(other);
        turns(6, 2, "a running request's rows read again behind " + std::to_string(reused) + " reused ones");
        m.reread(other);
        pieces(other);
        turns(6, 2, "a running request's history lost and read again");
        infer::Model::give_turn(chat, m.take_turn(other));
    }
}

// A SteppedCache that throws in the Nth hc_expand from now, which in a tensor group's pass falls in a sublayer's join after the group's sum.
struct FailingStepped : SteppedCache {
    int fail_at = 0;
    void hc_expand(backend::Slice dst, backend::CSlice f, backend::CSlice stream, backend::CSlice post, backend::CSlice comb, size_t rows, size_t hc, size_t dim,
                   backend::CombOrder order = backend::CombOrder::source_dest, backend::HcWeights weights = backend::HcWeights::per_row) override {
        if (fail_at && --fail_at == 0) throw std::runtime_error("injected in a group's held pass");
        SteppedCache::hc_expand(dst, f, stream, post, comb, rows, hc, dim, order, weights);
    }
};

// A tensor group of `width` over slots for half of each layer's experts reads a 256- and a 250-row prompt as one held pass, in one step or in priced steps, with the bits of a slot for every expert (issue 1659).
// A held pass that fails in a join leaves the history as it was (docs/TESTS.md).
void held_group(const std::string& path, size_t width) {
    const std::string group = "a group of " + std::to_string(width);
    gguf::GGUFModel file = gguf::read_gguf(path);
    gguf::map_payload(file);
    put(file, P + "context_length", scalar(gguf::V_UINT32, 1024));
    const infer::ModelWeights w = infer::gguf_weights(file);
    const size_t V = golden["vocab_size"], L = golden["n_layers"], X = golden["n_routed_experts"], ubatch = 16;
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < 256; ++i) ids.push_back(uint32_t((i * 2654435761u >> 9) % V));
    size_t expert_bytes = 0;
    for (const auto& t : w.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / X;
    require(expert_bytes > 0 && X >= 2, "the file's routed experts");
    // The prompt's first `rows` ids and 8 decode steps; with `fail` member 1 throws in its fail-th join of a first prompt, which must leave nothing behind.
    const auto run = [&](size_t cache, size_t per_row, size_t most_steps, size_t rows, int fail) {
        std::vector<std::shared_ptr<FailingStepped>> d;
        std::vector<backend::BackendPtr> backends;
        for (size_t m = 0; m < width; ++m) {
            d.push_back(std::make_shared<FailingStepped>());
            d.back()->room = size_t(1) << 30;
            d.back()->per_row = per_row;
            backends.push_back(d.back());
        }
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        infer::PlacementRequest request;
        for (size_t m = 0; m < width; ++m) request.names.push_back("device" + std::to_string(m));
        request.ubatch = (int)ubatch;
        request.cpu_moe = -1;
        request.expert_cache = cache;
        request.width = width;
        infer::PlacedModel placed = infer::place_model(w, backends, request, options);
        placed.model->fill_homes(placed.model->home_stacks());
        const std::vector<uint32_t> prompt(ids.begin(), ids.begin() + std::ptrdiff_t(rows));
        if (fail) {
            d[1]->fail_at = fail;
            std::string error = "nothing";
            try {
                placed.model->prefill(prompt);
            } catch (const std::runtime_error& e) {
                error = e.what();
            }
            require(error == "injected in a group's held pass", "a group's held pass failing in a join threw " + error);
            d[1]->fail_at = 0;
            for (size_t m = 0; m < width; ++m) d[m]->steps.clear(), d[m]->shares.clear();
        }
        std::vector<float> out = placed.model->prefill(prompt);
        if (most_steps) {
            require(std::all_of(d.begin(), d.end(), [](const auto& m) { return m->fewer; }), group + " over half the experts' slots runs its layers on slots");
            // The group sums a held pass a part or a step at a time, so its collective holds a step's rows of a sublayer's output.
            std::vector<backend::BackendPtr> twins;
            for (size_t m = 0; m < width; ++m) {
                auto twin = std::make_shared<SteppedCache>();
                twin->room = size_t(1) << 30;
                twin->per_row = per_row;
                twins.push_back(twin);
            }
            const infer::Placement at = infer::plan_placement(w, twins, request, options).placement;
            const size_t step = std::max(ubatch, at.step_rows), dim = golden["dim"];
            // An argmax pass sums 3 floats a member a row in the same partials, which is wider than this model's rows.
            const size_t wide = infer::sum_width(infer::plan_placement(w, twins, request, options).architecture), most = (std::max(step * dim, at.held_rows * 3 * width) + wide - 1) / wide * wide;
            require(d[0]->summed && d[0]->summed <= most, "a group's collective for " + std::to_string(at.held_rows) + " held rows holds " + std::to_string(d[0]->summed) +
                                                              " floats a member, more than the " + std::to_string(most) + " of a step's " + std::to_string(step) + " rows and of every row's argmax candidates");
            require(placed.model->prefill_slices() == 1, "a group's " + std::to_string(rows) + "-row prompt over half the experts' slots is " + std::to_string(placed.model->prefill_slices()) + " slices, not one held pass");
            for (size_t m = 0; m < width; ++m) {
                size_t layers = 0;
                for (const auto& [stack, ran] : d[m]->steps) {
                    ++layers;
                    bool even = most_steps == 1 ? ran.size() == 1 && ran[0] == rows : ran.size() >= 2 && ran[0] % ubatch == 0 && ran.size() == (rows + ran[0] - 1) / ran[0];
                    for (size_t h = 0; even && most_steps > 1 && h < ran.size(); ++h) even = ran[h] == (h + 1 < ran.size() ? ran[0] : rows - h * ran[0]);
                    require(even, "member " + std::to_string(m) + " runs a layer's " + std::to_string(rows) + " rows in " + std::to_string(ran.size()) + " slotted steps, the first of " + std::to_string(ran[0]));
                    if (most_steps > 1 && rows % ubatch) require(rows % ran[0] != 0, "a " + std::to_string(rows) + "-row prompt's last step is as long as the others");
                }
                require(layers == L, "every layer of member " + std::to_string(m) + " runs its slots");
            }
        }
        for (size_t i = 0; i < 8; ++i) {
            const float* row = placed.model->step(&ids[i * 31], 1);
            out.insert(out.end(), row, row + V);
        }
        // The host tier reads an expert once for the group only where every member's step gives the same name (ExpertTier::take).
        const auto& a = d[0]->shares;
        bool named = !most_steps || !a.empty();
        for (size_t m = 0; named && most_steps && m < width; ++m) {
            const auto& b = d[m]->shares;
            named = b.size() == a.size();
            for (size_t i = 0; named && i < b.size(); ++i) named = b[i].step && b[i].step == a[i].step && (!i || b[i].step > b[i - 1].step) && b[i].member == m && b[i].members == width;
        }
        require(named, group + "'s " + std::to_string(a.size()) + " slotted steps do not name one group step for every member, each its own member");
        return out;
    };
    // The prompt logits that differ from the resident group's and the largest difference, then the decode rows that differ.
    const auto same = [&](const std::vector<float>& got, const std::vector<float>& want, const std::string& what) {
        size_t differ = 0, steps = 0;
        float most = 0;
        for (size_t i = 0; i < V; ++i)
            if (std::memcmp(&got[i], &want[i], sizeof(float))) ++differ, most = std::max(most, std::fabs(got[i] - want[i]));
        for (size_t r = 1; r < 9; ++r) steps += std::memcmp(&got[r * V], &want[r * V], V * sizeof(float)) != 0;
        require(!differ && !steps, what + ": " + std::to_string(differ) + " of " + std::to_string(V) + " prompt logits differ, the most by " + std::to_string(most) + ", and " +
                                       std::to_string(steps) + " of 8 decode rows");
    };
    const size_t half = L * (X / 2) * expert_bytes, stepping = (size_t(1) << 30) / infer::kHeldShare / (4 * ubatch);
    for (const size_t rows : {size_t(256), size_t(250)}) {
        const std::vector<float> want = run(size_t(1) << 28, 0, 0, rows, 0);
        require(want.size() == 9 * V && std::all_of(want.begin(), want.end(), [](float x) { return std::isfinite(x); }), "the resident group's 9 finite rows");
        const std::string n = std::to_string(rows) + "-row ";
        same(run(half, 0, 1, rows, 0), want, group + "'s " + n + "held pass in one step against a slot for every expert");
        same(run(half, stepping, 2, rows, 0), want, group + "'s " + n + "held pass in feed-forward steps against a slot for every expert");
        if (rows == 256) same(run(half, stepping, 2, rows, int(L)), want, group + "'s " + n + "held pass in steps after one that failed in a join");
    }
    std::cout << "arch-deepseek4: a tensor group of " << width << " reads 256- and 250-row prompts over half the experts' slots as one held pass, in one feed-forward step a layer or in several and after one that failed, with the bits of every expert resident\n";
}

// A tensor group of two opens and closes a layer's room with the same lend on both members, and where the second refuses a lend or a slotted step the first recorded, both start their pool over from the tier's lists.
// The pass that failed so leaves the next one the bits of a slot for every expert, over the views of a group no lend failed on (docs/TESTS.md, arch-deepseek4).
void group_lend_refused(const std::string& path, size_t width) {
    const gguf::GGUFModel file = gguf::read_gguf(path);
    const infer::ModelWeights w = infer::gguf_weights(file);
    const size_t V = golden["vocab_size"], L = golden["n_layers"], X = golden["n_routed_experts"], rows = 200, ubatch = 16, room = size_t(1) << 30;
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < rows; ++i) ids.push_back(uint32_t((i * 2654435761u >> 9) % V));
    size_t expert_bytes = 0;
    for (const auto& t : w.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / X;
    using Members = std::vector<std::shared_ptr<LendCache>>;
    const auto load = [&](size_t cache, size_t per_row, Members& d) {
        std::vector<backend::BackendPtr> backends;
        for (size_t m = 0; m < width; ++m) {
            d.push_back(std::make_shared<LendCache>());
            d.back()->room = room, d.back()->per_row = per_row;
            backends.push_back(d.back());
        }
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        options.kv_tokens = 1024;
        infer::PlacementRequest request;
        for (size_t m = 0; m < width; ++m) request.names.push_back("device" + std::to_string(m));
        request.dtype = backend::Dtype::f32;
        request.ubatch = (int)ubatch;
        request.cpu_moe = -1;
        request.expert_cache = cache;
        request.width = width;
        return infer::load_model(path, backends, request, options, {}, infer::LoadMode::mapped);
    };
    const auto use = [&](infer::LoadedModel* loaded, Members& d) {
        for (const auto& m : d) m->views.clear(), m->lends.clear(), m->lent.clear(), m->keeps.clear();
        std::vector<float> out = loaded->model->prefill(ids);
        for (size_t i = 0; i < 8; ++i) {
            const float* row = loaded->model->step(&ids[i * 23], 1);
            out.insert(out.end(), row, row + V);
        }
        return out;
    };
    const auto last_views = [](const LendCache& m) {
        std::map<uint32_t, size_t> v;
        for (const auto& [tag, seen] : m.views) v[tag] = seen.back().usable;
        return v;
    };
    const size_t cache = L * (X - 1) * expert_bytes, per_row = room / infer::kHeldShare / (4 * ubatch);
    Members resident, d;
    const std::vector<float> want = use(load(size_t(1) << 28, 0, resident).get(), d);
    const auto same = [&](const std::vector<float>& got) { return got.size() == want.size() && !std::memcmp(got.data(), want.data(), want.size() * sizeof(float)); };
    std::unique_ptr<infer::LoadedModel> healthy = load(cache, per_row, d);
    require(same(use(healthy.get(), d)), "a group's held pass whose layers borrow their pool's slots gives the bits of every expert resident");
    require(d[0]->lends.size() >= 2 && d[0]->lends.size() % 2 == 0, "a group's first member recorded " + std::to_string(d[0]->lends.size()) + " lends");
    for (size_t m = 0; m < width; ++m) {
        require(d[0]->lends == d[m]->lends && d[0]->lent == d[m]->lent && d[0]->keeps == d[m]->keeps, "member " + std::to_string(m) + " of a group recorded " + std::to_string(d[m]->lends.size()) + " lends, or other ones than the first");
        require(!d[m]->emptied, "a group whose members recorded every lend started its pool over");
    }
    // Call 0 of the second member opens the first layer and call 1 closes it, with the layer's slotted steps between them.
    for (const std::string what : {"open", "close", "step"}) {
        const bool step = what == "step";
        const auto slotted = [](const LendCache& m) {
            size_t n = 0;
            for (const auto& [tag, seen] : m.views) n += seen.size();
            return n;
        };
        Members f;
        std::unique_ptr<infer::LoadedModel> failing = load(cache, per_row, f);
        (step ? f[1]->fail_step : f[1]->fail_at) = what == "close" || step ? 1 : 0;
        std::string error = "nothing";
        try {
            failing->model->prefill(ids);
        } catch (const std::runtime_error& e) {
            error = e.what();
        }
        require(error == (step ? "a planted slotted step failure" : "a planted expert_lend failure"), "a group's " + what + " its second member refused threw " + error);
        require(step ? slotted(*f[0]) == slotted(*f[1]) + 1 : f[0]->lends.size() == f[1]->lends.size() + 1, "the first member did not record the " + what + " the second refused");
        require(same(use(failing.get(), f)), "the pass after a " + what + " one member refused does not give the bits of every expert resident");
        for (size_t m = 0; m < width; ++m) {
            require(f[m]->emptied == 1, "a " + what + " one member refused left member " + std::to_string(m) + " the slots it had");
            require(f[0]->lends == f[m]->lends && last_views(*f[m]) == last_views(*d[m]), "a group decodes over other views after a " + what + " one member refused");
        }
    }
    std::cout << "arch-deepseek4: a tensor group of " << width << " records " << d[0]->lends.size() << " lends alike, and starts its pool over where one member refuses an open, a close or a slotted step the other recorded\n";
}

// A SteppedCache whose crossings a Handoff orders and whose host-visible buffers are host memory: it keeps the largest such buffer it made, its takes, and whether each buffer went begin, sent, take, taken in turn.
struct LinkedCache : LendCache {
    size_t visible = 0, took = 0, takes = 0;
    std::function<void()> on_step;   // called as each feed-forward step comes
    void moe_step(const backend::MoeStep& m, backend::Slice h, backend::Slice y, size_t nin, size_t rows, backend::RowRuns runs, backend::Dtype dtype) override {
        if (on_step) on_step();
        LendCache::moe_step(m, h, y, nin, rows, runs, dtype);
    }
    size_t members = 1;   // of its tensor group
    bool ordered = true;
    bool visible_on_host() const override { return true; }
    backend::BufferPtr alloc(size_t bytes, backend::Memory where = backend::Memory::device) override {
        if (where == backend::Memory::host_visible) visible = std::max(visible, bytes);
        return SteppedCache::alloc(bytes, where);
    }
    struct Link final : backend::Handoff {
        std::vector<LinkedCache*> to;
        int state = 0;   // 0 free, 1 begun, 2 sent
        size_t read = 0; // the members that took what was sent
        bool busy = false;
        void step(int from, int next) {
            if (state != from) to[0]->ordered = false;
            state = next;
        }
        bool serves(size_t) const override { return true; }
        bool by_events() const override { return false; }
        void begin() override { step(0, 1); }
        bool clear() const override { return !state && !busy; }
        void sent() override { step(1, 2); }
        void take(size_t r, backend::Buffer& dst, size_t dst_off, const backend::Buffer& src, size_t src_off, size_t bytes) override {
            step(2, 2);
            to[r]->took = std::max(to[r]->took, bytes);
            ++to[r]->takes;
            to[r]->copy(dst, dst_off, src, src_off, bytes);
        }
        // Every member of the group that takes the rows reads the buffer before its next send.
        void taken(size_t) override {
            if (++read < to[0]->members) return step(2, 2);
            read = 0, step(2, 0);
        }
    };
    std::vector<Link*> links;   // those it made, in order
    std::unique_ptr<backend::Handoff> handoff(const std::vector<backend::Backend*>& readers) override {
        auto h = std::make_unique<Link>();
        links.push_back(h.get());
        for (backend::Backend* b : readers) h->to.push_back(static_cast<LinkedCache*>(b));
        return h;
    }
};

// A LinkedCache that takes a second run's steps: it computes one over the host's copies of the even experts alone, so its picks and residual are wrong, and counts them and those it was asked to hold back.
struct SecondCache : LinkedCache {
    bool takes = true;
    size_t again = 0;              // the second runs' steps
    std::function<void()> on_again;   // called as each of them comes
    size_t bytes = 0, loaded = 0;  // of the device buffers made, and of those by the end of the load
    size_t fail_at = ~size_t(0);   // the pass's own step, counted from 0, that throws
    size_t own = 0;
    bool runs_again() const override { return takes; }
    backend::BufferPtr alloc(size_t n, backend::Memory where = backend::Memory::device) override {
        if (where == backend::Memory::device) bytes += n;
        return LinkedCache::alloc(n, where);
    }
    void moe_step(const backend::MoeStep& m, backend::Slice h, backend::Slice y, size_t nin, size_t rows, backend::RowRuns runs, backend::Dtype dtype) override {
        if (!m.again) {
            if (own++ == fail_at) throw std::runtime_error("a planted step failure");
            return LinkedCache::moe_step(m, h, y, nin, rows, runs, dtype);
        }
        ++again;
        if (on_again) on_again();
        if (rows != 1 || !m.pass || !m.slots || !m.slots->tier) throw std::logic_error("a second run's step of another shape");
        LinkedCache::moe_step(m, h, y, nin, rows, runs, dtype);
        float* const out = (float*)y.buffer->host_ptr() + y.offset;
        for (size_t i = 0; i < nin; ++i) out[i] = 0.5f * out[i] + float(i % 7);
    }
};

// The bytes of a cache that holds every expert of the fixture's layers but one a layer.
size_t one_short(const infer::ModelWeights& w) {
    const size_t L = golden["n_layers"], X = golden["n_routed_experts"];
    size_t expert = 0;
    for (const auto& t : w.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert += t.bytes / X;
    return L * (X - 1) * expert;
}

// A generated row whose experts are partly in a file alone runs its layers once ahead of itself, over wrong values here, and every logit and the state behind it keep the bits of a model that never does.
// The rows pass a compression group's close, a window and twice a window; a pass given up midway goes back clean, and two sequences in one pass, a row behind a mark and one behind a checkpoint start none (docs/TESTS.md, arch-deepseek4).
void second_run(const std::string& fork) {
    const size_t V = golden["vocab_size"], L = golden["n_layers"], W = golden["window_size"], ubatch = 16, room = size_t(1) << 30;
    gguf::GGUFModel file = gguf::read_gguf(fork);
    gguf::map_payload(file);
    put(file, P + "context_length", scalar(gguf::V_UINT32, 1024));
    const std::string path = (std::filesystem::temp_directory_path() / ("llmx-deepseek4-second-run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf")).string();
    gguf::write_gguf(file, path);
    const Gone gone{path};
    const infer::ModelWeights w = infer::gguf_weights(file);
    using Cards = std::vector<std::shared_ptr<SecondCache>>;
    const infer::ModelPlan trunk = infer::plan_model(w);
    // The fit prices the second runs' row beside a cache of experts: what a device makes more for them is its arena and lookup rows.
    size_t priced = 0;
    const auto load = [&](bool takes, size_t stages, Cards& cards, bool marks = false) {
        infer::PlacementRequest request;
        std::vector<backend::BackendPtr> devices;
        for (size_t i = 0; i < stages; ++i) {
            cards.push_back(std::make_shared<SecondCache>());
            cards.back()->room = room, cards.back()->takes = takes;
            devices.push_back(cards.back());
            request.names.push_back(std::string(1, char('a' + i)));
            request.shares.push_back(1);
        }
        request.dtype = backend::Dtype::f32;
        request.ubatch = (int)ubatch;
        request.cpu_moe = -1;
        request.expert_cache = one_short(w);
        request.expert_host = 1;
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        options.kv_tokens = 2048;
        options.state_slots = 3;
        if (marks) options.mark_slots = 1, options.mark_rows = 2, options.checkpoint_slots = 1;
        infer::Footprint fp = infer::fit_footprint(w, infer::device_held_plan(trunk, request), options, request);
        const size_t before = infer::arena_bytes(fp, ubatch, 0, 64, {});
        infer::reserve_slot(fp, w, trunk, request);
        priced = infer::arena_bytes(fp, ubatch, 0, 64, {}) - before;
        for (const infer::LookupMemory& l : fp.lookups) priced += fp.again_rows * l.rows_per_token * l.row_bytes;
        auto model = infer::load_model(path, devices, request, options, {}, infer::LoadMode::mapped);
        for (const auto& c : cards) c->loaded = c->bytes;
        return model;
    };
    const size_t prompt = 5, steps = 2 * W + 30;
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < prompt + steps; ++i) ids.push_back(uint32_t((i * 2654435761u >> 9) % V));
    const auto count = [](const Cards& cards) {
        size_t n = 0;
        for (const auto& c : cards) n += c->again;
        return n;
    };
    for (size_t stages : {size_t(1), size_t(2)}) {
        const auto use = [&](infer::LoadedModel& loaded, Cards& cards, size_t fail) {
            std::vector<float> out = loaded.model->prefill(std::vector<uint32_t>(ids.begin(), ids.begin() + prompt));
            for (size_t i = 0; i < steps; ++i) {
                if (fail && i % 11 == 7) {
                    // The pass fails at its last card's step, its second run and other steps behind it, and runs again.
                    cards.back()->fail_at = cards.back()->own + 1;
                    const size_t ran = count(cards);
                    bool threw = false;
                    try {
                        loaded.model->step(&ids[prompt + i], 1);
                    } catch (const std::runtime_error& e) {
                        threw = std::string(e.what()).find("planted step") != std::string::npos;
                    }
                    require(threw, "a planted step failure did not fail its pass");
                    require(count(cards) == ran + L, "the failed pass had " + std::to_string(count(cards) - ran) + " steps of a second run before it");
                    cards.back()->fail_at = ~size_t(0);
                }
                const float* row = loaded.model->step(&ids[prompt + i], 1);
                out.insert(out.end(), row, row + V);
            }
            return out;
        };
        Cards plain, twice, failed;
        const std::vector<float> want = use(*load(false, stages, plain), plain, 0);
        const std::unique_ptr<infer::LoadedModel> model = load(true, stages, twice);
        const std::vector<float> got = use(*model, twice, 0);
        const std::string at = std::to_string(stages) + " stages";
        require(!count(plain) && count(twice) == steps * L, at + ": " + std::to_string(count(twice)) + " steps of second runs for " + std::to_string(steps) + " rows over " + std::to_string(L) + " layers");
        size_t more = 0;
        for (size_t i = 0; i < stages; ++i) more += twice[i]->loaded - plain[i]->loaded;
        require(more <= stages * priced && (stages > 1 || more + 64 * trunk.slots.size() >= priced), at + ": the second runs took " + std::to_string(more) + " device bytes, priced at " + std::to_string(priced) + " a device");
        for (size_t i = 0; i <= steps; ++i)
            require(!std::memcmp(got.data() + i * V, want.data() + i * V, V * sizeof(float)), at + ": the logits " + std::to_string(i) + " rows behind the prompt have the bits of a model without second runs");
        const std::vector<float> after = use(*load(true, stages, failed), failed, 1);
        require(!std::memcmp(after.data(), want.data(), want.size() * sizeof(float)), at + ": passes given up behind a second run leave the bits of a model without one");
        // Two sequences in one pass start none.
        infer::Sequence a = model->model->make_sequence(), b = model->model->make_sequence();
        const size_t before = count(twice);
        infer::ExecContext ctx;
        infer::BatchEntry both[2]{{&a, &ids[0], 1, true}, {&b, &ids[1], 1, true}};
        model->model->forward(ctx, both, 2);
        ctx.logits(0);
        require(count(twice) == before, at + ": a pass of two sequences started a second run");
        // Nor does a row behind a mark, nor the one whose state a checkpoint holds; the row after each does.
        Cards marked;
        const std::unique_ptr<infer::LoadedModel> kept = load(true, stages, marked, true);
        infer::Model& m = *kept->model;
        m.prefill(std::vector<uint32_t>(ids.begin(), ids.begin() + prompt));
        const auto starts = [&](size_t i) {
            const size_t n = count(marked);
            m.step(&ids[prompt + i], 1);
            return count(marked) - n;
        };
        require(starts(0) == L, at + ": a plain row before a mark started no second run");
        require(m.mark(), at + ": a mark");
        require(starts(1) == 0, at + ": a row behind a mark started a second run");
        m.retract(prompt + 1);
        starts(1);
        require(starts(2) == L, at + ": the second row behind a mark given back started no second run");
        require(m.keep(), at + ": a checkpoint");
        require(starts(3) == 0, at + ": the row behind a checkpoint started a second run");
        require(starts(4) == L, at + ": the second row behind a checkpoint started no second run");
    }
    std::cout << "arch-deepseek4: " << steps << " rows that each run their layers once ahead of themselves, over wrong values, keep the bits of a model that runs them once, over one and two stages\n";
}

// The second run beside lookup rows in a file, which it takes where they have come and runs without where not, never waiting; either way every logit has the bits of a model that runs its layers once.
// The file's reads wait at the reader's hook until the run is past their table's layer, or go at once and the run's step before that layer waits for them.
void second_run_rows(const std::string& fork) {
    const size_t V = golden["vocab_size"], L = golden["n_layers"], W = golden["window_size"], prompt = 5, steps = 2 * W + 30, T = golden.engram_layers.size();
    gguf::GGUFModel file = gguf::read_gguf(fork);
    gguf::map_payload(file);
    put(file, P + "context_length", scalar(gguf::V_UINT32, 1024));
    infer::ModelWeights w = infer::gguf_weights(file);
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < prompt + steps; ++i) ids.push_back(uint32_t((i * 2654435761u >> 9) % V));
    // A table's reads: shut, they wait.
    struct Gate {
        std::mutex m;
        std::condition_variable cv;
        bool shut = false, stuck = false;   // stuck where nothing opened it, so a run that waits for its rows fails in place of hanging
        void set(bool to) {
            { std::lock_guard<std::mutex> lk(m); shut = to; }
            cv.notify_all();
        }
    };
    std::vector<Gate> gates(T);
    std::vector<std::shared_ptr<const infer::WeightRows>> rows(T);
    std::shared_ptr<const format::FileReader> experts;
    std::map<size_t, uint64_t> expert_at;
    for (size_t i = 0; i < w.tensors.size(); ++i) {
        infer::TensorView& t = w.tensors[i];
        if (t.name.find("_exps") != std::string::npos) {
            const format::FileSpan span = file.span(i);
            if (!experts) experts = std::make_shared<const format::FileReader>(span.file);
            expert_at[i] = span.offset;
        }
        for (size_t k = 0; k < T; ++k) {
            if (t.name != "blk." + std::to_string(golden.engram_layers[k]) + ".engram_embed.weight") continue;
            const format::FileSpan span = file.span(i);
            auto reader = std::make_shared<format::FileReader>(span.file);
            reader->fault = [&gate = gates[k]](uint64_t, size_t) {
                std::unique_lock<std::mutex> lk(gate.m);
                if (!gate.cv.wait_for(lk, std::chrono::seconds(10), [&] { return !gate.shut; })) gate.shut = false, gate.stuck = true;
                return 0ul;
            };
            rows[k] = std::make_shared<const infer::WeightRows>(t.type, size_t(t.shape[0]), size_t(t.shape[1]), std::vector<infer::WeightRows::Part>{{reader, span.offset, span.bytes}});
            t.row_source = rows[k];
            t.data = nullptr;
        }
    }
    require(experts && std::all_of(rows.begin(), rows.end(), [](const auto& r) { return r != nullptr; }), "the experts and every Engram table read from the file");
    enum class Rows { once, held, in_time };   // no second run, or one before its rows or behind them
    size_t ran = 0;
    for (const size_t stages : {size_t(1), size_t(2)}) {
        std::vector<float> want;
        for (const Rows when : {Rows::once, Rows::held, Rows::in_time}) {
            infer::PlacementRequest request;
            std::vector<std::shared_ptr<SecondCache>> cards;
            std::vector<backend::BackendPtr> devices;
            size_t at = 0;   // the second run's steps in the pass under way
            for (size_t i = 0; i < stages; ++i) {
                cards.push_back(std::make_shared<SecondCache>());
                cards.back()->room = size_t(1) << 30, cards.back()->takes = when != Rows::once;
                cards.back()->on_again = [&] {
                    const size_t layer = at++;
                    for (size_t k = 0; k < T; ++k) {
                        if (when == Rows::held && layer == golden.engram_layers[k]) gates[k].set(false);
                        if (when != Rows::in_time || layer + 1 != golden.engram_layers[k]) continue;
                        // The count falls a moment before the read is over.
                        while (rows[k]->threads()->foreground.load()) std::this_thread::yield();
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    }
                };
                devices.push_back(cards.back());
                request.names.push_back(std::string(1, char('a' + i)));
                request.shares.push_back(1);
            }
            request.dtype = backend::Dtype::f32;
            request.ubatch = 16;
            request.cpu_moe = -1;
            request.expert_cache = one_short(w);
            request.expert_host = 1;
            infer::ModelOptions options;
            options.dtype = backend::Dtype::f32;
            options.kv_tokens = 2048;
            options.state_slots = 3;
            const infer::AdoptWeight adopt = [&](size_t i, backend::Backend& b, const infer::shard::Held*) {
                const infer::TensorView& t = w.tensors[i];
                const auto e = expert_at.find(i);
                return e != expert_at.end() && b.reads_in_place() ? b.adopt_file(t.data, t.bytes, experts, e->second) : b.adopt(t.data, t.bytes);
            };
            infer::PlacedModel placed = infer::place_model(w, devices, request, options, adopt, {}, true);
            infer::Model& m = *placed.model;
            m.fill_homes(m.home_stacks());
            std::vector<float> got = m.prefill(std::vector<uint32_t>(ids.begin(), ids.begin() + prompt));
            for (size_t i = 0; i < steps; ++i) {
                at = 0;
                for (Gate& g : gates) g.set(when == Rows::held);
                const float* row = m.step(&ids[prompt + i], 1);
                got.insert(got.end(), row, row + V);
                ran += at;
                for (const Gate& g : gates) require(!g.stuck, "a second run waited for lookup rows that had not come");
                require(at == (when == Rows::once ? 0 : L), "a row beside lookup rows in a file had " + std::to_string(at) + " steps of a second run");
            }
            const std::string what = std::to_string(stages) + (when == Rows::held ? " stages, lookup rows held back" : " stages, lookup rows in time");
            const size_t without = m.lookup_reads().again_without;
            std::cout << "arch-deepseek4: " << (when == Rows::once ? "no second run over " + std::to_string(stages) + " stages" : what) << ": " << without << " of " << steps * T << " lookup layers without rows\n";
            if (when == Rows::once) {
                want = got;
                continue;
            }
            require(when == Rows::held ? without == steps * T : without * 10 <= steps * T, what + ": " + std::to_string(without) + " lookup layers of a second run without rows");
            require(!std::memcmp(got.data(), want.data(), want.size() * sizeof(float)), what + ": every logit has the bits of a model without second runs");
        }
    }
    require(ran == 4 * steps * L, "the second runs' steps beside lookup rows in a file");
}

// A 256-row held pass over two devices in `rounds` stage rounds crosses each stage boundary a handoff buffer at a time, a ubatch of rows or `crossing` where given, in one device's bits.
// So does a prompt within a ubatch that is longer than such a buffer.
void held_crossing(const std::string& path, size_t rounds, size_t crossing = 0) {
    gguf::GGUFModel file = gguf::read_gguf(path);
    gguf::map_payload(file);
    put(file, P + "context_length", scalar(gguf::V_UINT32, 1024));
    const infer::ModelWeights w = infer::gguf_weights(file);
    const size_t V = golden["vocab_size"], L = golden["n_layers"], X = golden["n_routed_experts"], rows = 256, ubatch = 16, room = size_t(1) << 30;
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < rows; ++i) ids.push_back(uint32_t((i * 2654435761u >> 9) % V));
    size_t expert_bytes = 0;
    for (const auto& t : w.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / X;
    const auto run = [&](size_t n, std::vector<std::shared_ptr<LinkedCache>>& cards, infer::Placement* placement, size_t* width, size_t prompt) {
        std::vector<backend::BackendPtr> devices;
        infer::PlacementRequest request;
        for (size_t i = 0; i < n; ++i) {
            cards.push_back(std::make_shared<LinkedCache>());
            cards.back()->room = room;
            devices.push_back(cards.back());
            request.names.push_back(std::string(1, char('a' + i)));
            request.shares.push_back(1);
        }
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        request.ubatch = (int)ubatch;
        if (n > 1) request.rounds = rounds;
        request.cpu_moe = -1;
        request.expert_cache = L * (X / 2) * expert_bytes;
        if (width) {
            const infer::PlannedModel planned = infer::plan_placement(w, devices, request, options);
            *width = infer::handoff_width(planned.architecture);
            if (crossing) request.crossing_bytes = crossing * *width * sizeof(float);
            *placement = infer::plan_placement(w, devices, request, options).placement;
        }
        infer::PlacedModel placed = infer::place_model(w, devices, request, options);
        placed.model->fill_homes(placed.model->home_stacks());
        std::vector<float> out = placed.model->prefill(std::vector<uint32_t>(ids.begin(), ids.begin() + prompt));
        require(placed.model->prefill_slices() == 1, "a " + std::to_string(prompt) + "-row prompt over " + std::to_string(n) + " devices with slots for half the experts is one held pass");
        for (size_t i = 0; i < 8; ++i) {
            const float* row = placed.model->step(&ids[i * 31], 1);
            out.insert(out.end(), row, row + V);
        }
        return out;
    };
    std::vector<std::shared_ptr<LinkedCache>> one, two;
    const std::vector<float> want = run(1, one, nullptr, nullptr, rows);
    infer::Placement placement;
    size_t width = 0;
    const std::vector<float> got = run(2, two, &placement, &width, rows);
    const size_t buffer = crossing ? crossing : ubatch, fitted = buffer * width * sizeof(float);
    require(placement.crossing_rows == buffer, "the placement gives a crossing " + std::to_string(placement.crossing_rows) + " rows, not " + std::to_string(buffer));
    require(placement.held_rows >= rows && width > 0, "two devices hold the prompt's rows");
    require(two[1]->takes >= rounds * (rows / buffer) && two[1]->took <= fitted, "the held pass's rows cross in " + std::to_string(two[1]->takes) + " takes of at most " + std::to_string(two[1]->took) +
                                                                          " bytes, not a buffer's " + std::to_string(fitted) + " at a time");
    require(two[0]->visible <= fitted && (rounds < 2 || two[1]->visible <= fitted), "the sender's handoff buffers hold " + std::to_string(two[0]->visible) + " bytes, past the " + std::to_string(fitted) + " of its rows");
    require(two[1]->ordered, "each chunk goes begin, sent, take, taken through its buffer");
    require(got.size() == want.size() && !std::memcmp(got.data(), want.data(), want.size() * sizeof(float)), "a held pass crossed a buffer at a time gives one device's bits");
    if (crossing) {
        std::vector<std::shared_ptr<LinkedCache>> alone, pair;
        const std::vector<float> short_want = run(1, alone, nullptr, nullptr, ubatch - 1), short_got = run(2, pair, &placement, &width, ubatch - 1);
        require(pair[1]->takes >= rounds * ((ubatch - 1 + crossing - 1) / crossing) && pair[1]->took <= fitted && pair[1]->ordered, "a prompt within a ubatch crosses a buffer at a time where it is longer than one");
        require(short_got.size() == short_want.size() && !std::memcmp(short_got.data(), short_want.data(), short_want.size() * sizeof(float)), "a prompt within a ubatch crossed a buffer at a time gives one device's bits");
    }
    std::cout << "arch-deepseek4: a " << rows << "-row held pass crosses two devices in " << rounds << " rounds in " << two[1]->takes << " takes of at most " << two[1]->took << " bytes\n";
}

// A 256-row held pass over two tensor groups of `width` crosses from one to the other a handoff buffer at a time, a ubatch of rows or `crossing` where given, into every member, with one group's bits.
// By the reading group's first step no member of the sending one keeps its scratch set, since another pass would wait for it (docs/TESTS.md).
void held_group_crossing(const std::string& path, size_t width, size_t crossing = 0) {
    gguf::GGUFModel file = gguf::read_gguf(path);
    gguf::map_payload(file);
    put(file, P + "context_length", scalar(gguf::V_UINT32, 1024));
    const infer::ModelWeights w = infer::gguf_weights(file);
    const size_t V = golden["vocab_size"], L = golden["n_layers"], X = golden["n_routed_experts"], rows = 256, ubatch = 16;
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < rows; ++i) ids.push_back(uint32_t((i * 2654435761u >> 9) % V));
    size_t expert_bytes = 0;
    for (const auto& t : w.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / X;
    const auto run = [&](size_t groups, std::vector<std::shared_ptr<LinkedCache>>& cards, infer::Placement& placement, size_t& row) {
        std::vector<backend::BackendPtr> devices;
        infer::PlacementRequest request;
        for (size_t i = 0; i < groups * width; ++i) {
            cards.push_back(std::make_shared<LinkedCache>());
            cards.back()->room = size_t(1) << 30, cards.back()->members = width;
            devices.push_back(cards.back());
            request.names.push_back("device" + std::to_string(i));
        }
        request.shares.assign(groups, 1);
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        request.ubatch = (int)ubatch, request.width = width, request.cpu_moe = -1;
        request.expert_cache = L * (X / 2) * expert_bytes;
        row = infer::handoff_width(infer::plan_placement(w, devices, request, options).architecture) * sizeof(float);
        if (crossing) request.crossing_bytes = crossing * row;
        placement = infer::plan_placement(w, devices, request, options).placement;
        infer::PlacedModel placed = infer::place_model(w, devices, request, options);
        placed.model->fill_homes(placed.model->home_stacks());
        std::vector<float> out;
        size_t asked = 0, kept = 0;
        for (size_t m = width; m < cards.size(); ++m) cards[m]->on_step = [&] { ++asked, kept += placed.model->first_stage_kept(); };
        for (size_t turn = 0; turn < 2; ++turn) {
            placed.model->reset();
            const std::vector<float> read = placed.model->prefill(ids);
            require(!kept && (groups == 1 || asked), "a member of the sending group keeps its scratch set in " + std::to_string(kept) + " of the reading group's " + std::to_string(asked) + " steps");
            out.insert(out.end(), read.begin(), read.end());
            require(placed.model->prefill_slices() == 1, "a " + std::to_string(rows) + "-row prompt over " + std::to_string(groups) + " groups with slots for half the experts is one held pass");
            for (size_t i = 0; i < 8; ++i) {
                const float* const logits = placed.model->step(&ids[i * 31], 1);
                out.insert(out.end(), logits, logits + V);
            }
        }
        for (const auto& c : cards) c->on_step = nullptr;
        return out;
    };
    std::vector<std::shared_ptr<LinkedCache>> one, two;
    infer::Placement placement;
    size_t row = 0;
    const std::vector<float> want = run(1, one, placement, row), got = run(2, two, placement, row);
    const size_t buffer = crossing ? crossing : ubatch;
    require(placement.crossing_rows == buffer && placement.held_rows >= rows, "two groups hold " + std::to_string(placement.held_rows) + " rows and give a crossing " + std::to_string(placement.crossing_rows) + ", not " + std::to_string(buffer));
    require(two[0]->visible == buffer * row, "the sending group's handoff buffers hold " + std::to_string(two[0]->visible) + " bytes, not the " + std::to_string(buffer * row) + " of their rows");
    for (size_t m = width; m < 2 * width; ++m)
        require(two[m]->takes >= 2 * (rows / buffer) && two[m]->took <= buffer * row && two[m]->takes == two[width]->takes,
                "member " + std::to_string(m - width) + " takes the rows of two prompts in " + std::to_string(two[m]->takes) + " takes of at most " + std::to_string(two[m]->took) + " bytes");
    require(two[width]->ordered, "each chunk goes begin, sent, take, taken by every member through its buffer");
    require(got.size() == want.size() && !std::memcmp(got.data(), want.data(), want.size() * sizeof(float)), "a held pass that crosses between two groups gives one group's bits");
    std::cout << "arch-deepseek4: a " << rows << "-row held pass crosses two tensor groups of " << width << " in " << two[width]->takes / 2 << " takes a member of at most " << two[width]->took << " bytes\n";
}

// A server's prompts longer than its small handoff buffers leave each stage as it ends, through the sender's one wide buffer, which holds no scratch set; one behind it stays only while that buffer is taken or being read.
void prompts_cross_wide(const std::string& path) {
    gguf::GGUFModel file = gguf::read_gguf(path);
    gguf::map_payload(file);
    put(file, P + "context_length", scalar(gguf::V_UINT32, 2048));
    const infer::ModelWeights w = infer::gguf_weights(file);
    const size_t V = golden["vocab_size"], L = golden["n_layers"], X = golden["n_routed_experts"], ubatch = 1024, rows = 600, prompts = 3;
    size_t expert_bytes = 0;
    for (const auto& t : w.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / X;
    std::vector<std::vector<uint32_t>> ids(prompts);
    for (size_t p = 0; p < prompts; ++p)
        for (uint32_t i = 0; i < rows; ++i) ids[p].push_back(uint32_t(((i + p * 7919) * 2654435761u >> 9) % V));
    const auto place = [&](size_t n, std::vector<std::shared_ptr<LinkedCache>>& cards, infer::Placement& placement, size_t& width) {
        std::vector<backend::BackendPtr> devices;
        infer::PlacementRequest request;
        for (size_t i = 0; i < n; ++i) {
            cards.push_back(std::make_shared<LinkedCache>());
            cards.back()->room = size_t(1) << 30;
            devices.push_back(cards.back());
            request.names.push_back(std::string(1, char('a' + i)));
            request.shares.push_back(1);
        }
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        options.kv_tokens = 4096;
        options.state_slots = prompts;
        options.state_slots = prompts;
        request.ubatch = (int)ubatch;
        request.cpu_moe = -1;
        request.expert_cache = L * (X / 2) * expert_bytes;
        request.slots = n > 1 ? 4 : 1;
        request.decode_rows = 4;
        request.crossing_bytes = 1;
        const infer::PlannedModel planned = infer::plan_placement(w, devices, request, options);
        placement = planned.placement, width = infer::handoff_width(planned.architecture);
        infer::PlacedModel placed = infer::place_model(w, devices, request, options);
        placed.model->fill_homes(placed.model->home_stacks());
        return placed;
    };
    infer::Placement placement;
    size_t width = 0;
    std::vector<std::shared_ptr<LinkedCache>> one, two;
    std::vector<std::vector<float>> want;
    infer::PlacedModel whole = place(1, one, placement, width);
    for (size_t p = 0; p < prompts; ++p) {
        infer::Sequence seq = whole.model->make_sequence();
        infer::ExecContext ctx;
        const infer::BatchEntry entry{&seq, ids[p].data(), rows, true};
        whole.model->reserve_passes(ctx, 1, rows, 1);
        whole.model->begin_pass(ctx, 0, &entry, 1, 0);
        whole.model->run_pass_stage(ctx, 0, 0);
        const float* row = whole.model->pass_logits(ctx, 0, 0);
        want.emplace_back(row, row + V);
        whole.model->end_pass(ctx, 0);
    }
    infer::PlacedModel placed = place(2, two, placement, width);
    infer::Model& m = *placed.model;
    require(placement.held_rows > ubatch && placement.crossing_rows < rows && placement.wide_rows >= rows, "a server of four passes has small handoff buffers of " + std::to_string(placement.crossing_rows) +
                                                                                                             " rows and a wide one of " + std::to_string(placement.wide_rows));
    std::vector<infer::Sequence> seqs;
    for (size_t p = 0; p < prompts; ++p) seqs.push_back(m.make_sequence());
    infer::ExecContext ctx;
    m.reserve_passes(ctx, 4, ubatch + 4, 4, 4);
    require(two[0]->visible == placement.wide_rows * width * sizeof(float), "the sender's largest buffer holds " + std::to_string(two[0]->visible) + " bytes, not the wide one's");
    const auto begin = [&](size_t p) {
        const infer::BatchEntry entry{&seqs[p], ids[p].data(), rows, true};
        m.begin_pass(ctx, p, &entry, 1, p);
        m.run_pass_stage(ctx, p, 0);
    };
    const auto finish = [&](size_t p) {
        m.run_pass_stage(ctx, p, 1);
        const float* row = m.pass_logits(ctx, p, 0);
        require(!std::memcmp(row, want[p].data(), V * sizeof(float)), "prompt " + std::to_string(p) + " crossed beside another gives one device's bits");
        m.end_pass(ctx, p);
    };
    begin(0);
    require(!m.first_stage_kept(), "a prompt whose rows left through the wide buffer keeps the first stage's scratch set from the next");
    begin(1);
    require(m.first_stage_kept(), "a second prompt behind a taken wide buffer does not stay on its device");
    finish(0);
    finish(1);
    require(!m.first_stage_kept(), "a prompt taken by its next stage still keeps the first stage's scratch set");
    LinkedCache::Link* const link = two[0]->links.back();
    link->busy = true;
    begin(2);
    require(m.first_stage_kept(), "a prompt sent into a buffer whose reader still copies, which holds back the device's later work");
    link->busy = false;
    finish(2);
    require(two[1]->ordered, "each crossing goes begin, sent, take, taken through its buffer");
    std::cout << "arch-deepseek4: prompts of " << rows << " rows cross in a wide buffer of " << placement.wide_rows << " beside buffers of " << placement.crossing_rows << "\n";
}

// A file that declares a context 64 times as long holds the same slots and the same prompt rows at one KV budget, since the arenas' position slots cover the budget's positions, on a split with a server's replies too.
void context_takes_no_slots(const std::string& path) {
    gguf::GGUFModel file = gguf::read_gguf(path);
    gguf::map_payload(file);
    const size_t X = golden["n_routed_experts"], L = golden["n_layers"];
    const auto placed = [&](uint32_t context) {
        put(file, P + "context_length", scalar(gguf::V_UINT32, context));
        const infer::ModelWeights w = infer::gguf_weights(file);
        size_t expert_bytes = 0;
        for (const auto& t : w.tensors)
            if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / X;
        infer::PlacementRequest request;
        std::vector<backend::BackendPtr> devices;
        for (size_t i = 0; i < 2; ++i) {
            auto d = std::make_shared<LinkedCache>();
            d->room = size_t(48) << 20;
            devices.push_back(d);
            request.names.push_back(std::string(1, char('a' + i)));
            request.shares.push_back(1);
        }
        request.ubatch = 256;
        request.cpu_moe = -1;
        request.expert_cache = L * (X - 1) * expert_bytes;
        request.slots = 4;
        request.decode_rows = 4;
        request.logit_rows = 4;
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        options.kv_tokens = 1024;
        return infer::plan_placement(w, devices, request, options).placement;
    };
    const infer::Placement at_budget = placed(1024), at_64 = placed(65536);
    const auto slots = [](const infer::Placement& p) { return std::accumulate(p.expert_slots.begin(), p.expert_slots.end(), size_t(0)); };
    require(at_budget.held_rows && at_budget.join_rows, "the split holds a prompt's rows and a short prompt's beside them");
    require(at_64.expert_slots == at_budget.expert_slots && at_64.held_rows == at_budget.held_rows && at_64.join_rows == at_budget.join_rows,
            "a context of 65536 at a budget of 1024 tokens holds " + std::to_string(slots(at_64)) + " slots, " + std::to_string(at_64.held_rows) + " held and " + std::to_string(at_64.join_rows) +
                " joined rows, against " + std::to_string(slots(at_budget)) + ", " + std::to_string(at_budget.held_rows) + " and " + std::to_string(at_budget.join_rows) + " at a context of 1024");
}

// Each prompt length is a row class of its own, as a short prompt's is on a card, so no request forks another's rows unless `alike`.
struct TierCache final : LendCache {
    backend::ExpertTier* tier = nullptr;
    bool alike = false;
    size_t row_class(size_t extent) const override { return alike ? 1 : extent; }
    void moe_step(const backend::MoeStep& s, backend::Slice h, backend::Slice y, size_t nin, size_t rows, backend::RowRuns runs, backend::Dtype dtype) override {
        if (s.slots) tier = s.slots->tier;
        LendCache::moe_step(s, h, y, nin, rows, runs, dtype);
    }
    // Copies out of host memory's slabs fail while `failing`, as a restore's do on a stage's thread.
    std::atomic<bool> failing{false};
    std::atomic<size_t> failures{0};
    std::mutex m;
    std::set<const backend::Buffer*> slabs;   // under m
    backend::BufferPtr alloc(size_t bytes, backend::Memory where = backend::Memory::device) override {
        backend::BufferPtr b = LendCache::alloc(bytes, where);
        std::lock_guard<std::mutex> lock(m);
        if (bytes == infer::Model::host_slab_bytes()) slabs.insert(b.get());
        return b;
    }
    void copy(backend::Buffer& dst, size_t dst_off, const backend::Buffer& src, size_t src_off, size_t bytes) override {
        bool out = false;
        if (failing) {
            std::lock_guard<std::mutex> lock(m);
            out = slabs.count(&src);
        }
        if (out) {
            ++failures;
            throw std::runtime_error("injected restore failure");
        }
        LendCache::copy(dst, dst_off, src, src_off, bytes);
    }
};

// A server over a model of its own, its counts taken from its start.
struct TierServer {
    std::vector<std::shared_ptr<TierCache>> devices;
    std::shared_ptr<TierCache> d;   // the last device
    std::unique_ptr<infer::LoadedModel> loaded;
    std::unique_ptr<server::Scheduler> sched;
    std::thread runs;
    TierServer(const std::string& path, const bpe::Tokenizer& tok, bool alike, size_t kv_tokens, size_t expert_cache, size_t cards = 1, size_t host = 0, const server::DiskOptions& disk = {}, bool profile = true) {
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        options.kv_tokens = kv_tokens;
        options.state_slots = 6, options.checkpoint_slots = 4;
        infer::PlacementRequest request;
        for (size_t i = 0; i < cards; ++i) {
            devices.push_back(d = std::make_shared<TierCache>());
            d->room = size_t(1) << 30, d->alike = alike;
            request.names.push_back("device" + std::to_string(i));
            if (cards > 1) request.shares.push_back(1);
        }
        request.dtype = backend::Dtype::f32;
        request.ubatch = 16;
        request.cpu_moe = -1;
        request.expert_cache = expert_cache;
        // A profile that names no expert, so each request's own picks rank them; without one they count together (Model::fill_homes).
        if (profile) request.expert_seen.resize((size_t)golden["n_layers"]);
        loaded = infer::load_model(path, std::vector<backend::BackendPtr>(devices.begin(), devices.end()), request, options, {}, infer::LoadMode::mapped);
        sched = std::make_unique<server::Scheduler>(*loaded->model, tok, 4, 64, 0, false, host, nullptr, 0, false, disk);
        runs = std::thread([this] { sched->run(); });
    }
    ~TierServer() { sched->stop(), runs.join(); }
    // A request of at most `cap` tokens, 0 for no cap, whose conversation is named by its first `lasting` rows.
    std::shared_ptr<server::Request> send(std::vector<uint32_t> prompt, size_t lasting, int cap = 4, server::Scheduler::Images images = {}) {
        server::SampleParams p;
        p.max_tokens = cap, p.until_limit = !cap;
        server::MessageSpans spans;
        spans.lasting = lasting;
        return sched->submit(std::move(prompt), p, SIZE_MAX, 0, server::Request::Clock::now(), {}, std::move(images), spans);
    }
    std::vector<uint32_t> ask(std::vector<uint32_t> prompt, size_t lasting, server::Scheduler::Images images = {}) { return ids_of(drain(*send(std::move(prompt), lasting, 4, std::move(images)))); }
    void on(size_t want, const std::string& what) const {
        const uint64_t got = d->tier->counts().turns_on;
        require(got == want, what + (d->alike ? " that forks" : "") + ": " + std::to_string(got) + " requests went on with their conversation's picks, not " + std::to_string(want));
    }
};

// A chat's next message through the server's scheduler goes on with the picks of the request before it, ended or still running, as does each other request that begins with that one's rows.
// One that shares only a system prompt sent ahead does not, nor one whose image is another; an idle job neither takes picks nor keeps any, and a request that pauses stays one request.
void server_follow(const std::string& fork) {
    const VisionFile file(fork);
    const gguf::GGUFModel read = gguf::read_gguf(file.path);
    const infer::ModelWeights w = infer::gguf_weights(read);
    const uint32_t V = uint32_t((size_t)golden["vocab_size"]), image_id = V - 1;
    const size_t L = golden["n_layers"], X = golden["n_routed_experts"], D = golden["dim"];
    size_t expert_bytes = 0;
    for (const auto& t : w.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / X;
    const bpe::Tokenizer tok(with_tokens({}, int(V)));
    const size_t cache = L * (X - 1) * expert_bytes;
    const auto text = [&](uint32_t seed, size_t n) {
        std::vector<uint32_t> t;
        for (uint32_t i = 0; i < n; ++i) t.push_back(uint32_t(((i + 1) * 2654435761u * (2 * seed + 1) >> 9) % image_id));
        return t;
    };
    const auto join = [](std::vector<uint32_t> a, const std::vector<uint32_t>& b) { return a.insert(a.end(), b.begin(), b.end()), a; };
    for (const bool alike : {false, true}) {
        TierServer s(file.path, tok, alike, 4096, cache);
        const size_t block = s.loaded->model->kv_block_tokens();
        // The header's last token is another once the reply is there.
        const std::vector<uint32_t> first = text(1, block + 22);
        const std::vector<uint32_t> reply = s.ask(first, first.size() - 1);
        s.on(0, "a first message");
        std::vector<uint32_t> second = first;
        second.back() = (second.back() + 1) % image_id;
        second = join(join(second, reply), text(3, 16));
        const auto r = s.send(second, second.size() - 1);
        drain(*r);
        require(r->reused() == (alike ? block : 0), "the second message reused " + std::to_string(r->reused()) + " rows");
        s.on(1, "a second message");
        s.ask(second, second.size() - 1);
        s.on(2, "a message sent again");
        s.ask(join(join(first, reply), text(4, 16)), SIZE_MAX);
        s.on(3, "a second chat from one request");
        const std::vector<uint32_t> system = text(5, block + 10);
        s.ask(system, 0);
        for (const uint32_t chat : {6u, 7u}) {
            s.ask(join(system, text(chat, 20)), SIZE_MAX);
            s.on(3, "a chat of a known system prompt");
        }
        // The first request still writes its reply when the one that begins with its rows comes.
        const std::vector<uint32_t> long_one = text(8, 40);
        const auto writes = s.send(long_one, SIZE_MAX, 300);
        server::Request::Token t;
        require(writes->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id, "a long reply gave no token in 60 seconds");
        s.ask(join(long_one, text(9, 16)), SIZE_MAX);
        require(writes->finish().empty(), "the long reply ended before the request beside it did");
        writes->cancel();
        collect(*writes);
        s.on(4, "a request that begins with a running one's rows");
        if (!alike) {
            // One text around two images of one size: only the message with the first one's own image goes on with it.
            const auto with = [&](uint8_t seed) {
                infer::MediaRun run;
                run.first = 6, run.rows = 4, run.grid_h = run.grid_w = 2;
                run.encoded = std::make_shared<const std::vector<float>>(run.rows * D, float(seed) / 8);
                run.digest.fill(seed);
                Req q;
                q.images = {run};
                return images_of(q);
            };
            std::vector<uint32_t> shown = text(10, 40);
            std::fill_n(shown.begin() + 6, 4, image_id);
            s.ask(shown, SIZE_MAX, with(1));
            s.ask(join(shown, text(11, 16)), SIZE_MAX, with(2));
            s.on(4, "a chat about another image");
            s.ask(join(shown, text(12, 16)), SIZE_MAX, with(1));
            s.on(5, "a chat's next message about its image");
            continue;
        }
        // The idle job reads on from a chat's request, whose picks it does not take, then from one that names no conversation, whose next message finds no picks of the job's.
        for (const bool named : {true, false}) {
            const std::vector<uint32_t> turn = text(13 + named, block + 22);
            const auto h = s.send(turn, named ? SIZE_MAX : 0);
            const std::vector<uint32_t> next = join(join(turn, ids_of(drain(*h))), text(15, 2 * block));
            const size_t jobs = s.sched->stats().reprefills;
            s.sched->follow(h, next, true);
            within_a_minute([&] { return s.sched->stats().reprefills == jobs + 1; }, "arch-deepseek4: the idle job done");
            s.on(named ? 4 : 5, "an idle job");
            s.ask(next, SIZE_MAX);
            s.on(5, named ? "a message whose rows an idle job read" : "a message behind an idle job of no conversation");
        }
    }
    // Without a profile or an end net the picks of all requests count together, so no request has a row of its own to go on with.
    {
        TierServer s(file.path, tok, false, 4096, cache, 1, 0, {}, false);
        const std::vector<uint32_t> first = text(1, 80);
        s.ask(join(join(first, s.ask(first, SIZE_MAX)), text(3, 16)), SIZE_MAX);
        const backend::ExpertTier::Counts c = s.d->tier->counts();
        require(c.turns == 2 && c.turns_shared == 2 && !c.turns_on, "without a profile " + std::to_string(c.turns_shared) + " of " + std::to_string(c.turns) + " requests share a row and " + std::to_string(c.turns_on) + " went on with their conversation's picks");
    }
    // Three requests without a cap outgrow the pool, so one pauses and goes on, still one request to the ranking; its next message goes on with it.
    {
        TierServer s(file.path, tok, false, 1024, cache);
        std::vector<std::shared_ptr<server::Request>> all;
        for (const uint32_t chat : {16u, 17u, 18u}) all.push_back(s.send(text(chat, 100), SIZE_MAX, 0));
        for (const auto& r : all) drain(*r);
        const auto stats = s.sched->stats();
        const backend::ExpertTier::Counts c = s.d->tier->counts();
        require(stats.pauses > 0, "three requests without a cap on a small pool never paused");
        require(c.turns == all.size() && c.turns_on == 0, std::to_string(all.size()) + " requests with " + std::to_string(stats.pauses) + " pauses count as " + std::to_string(c.turns) + ", " + std::to_string(c.turns_on) + " of them going on with another's picks");
        size_t on = 0;
        for (const uint32_t chat : {16u, 17u, 18u}) s.ask(join(text(chat, 100), text(19, 16)), SIZE_MAX), s.on(++on, "a message after a request that may have paused");
        std::cout << "arch-deepseek4: a chat's next message goes on with its last one's picks in the server, whether or not it forks a row and also while that one runs, chats of one system prompt or with another image do not, an idle job neither takes nor keeps any, and "
                  << all.size() << " requests with " << stats.pauses << " pauses, " << stats.recomputed << " rows read again, stay " << c.turns << "\n";
    }
    // A chat's next message that pauses between its admission and its first pass starts from the chat's picks once it is back: its image has no rows until it has paused for a writer's growth, both taking 3 of the pool's 6 blocks.
    {
        TierServer s(file.path, tok, false, 768, cache);
        const auto shown = [&](uint32_t seed, size_t n) {
            std::vector<uint32_t> t = text(seed, n);
            std::fill_n(t.begin(), 4, image_id);
            return t;
        };
        const auto flag = [] { return std::make_shared<std::atomic<bool>>(false); };
        const auto begun = flag(), written = flag(), seen = flag();
        // The prompt's first rows are the image, encoded already or once `open`; `on` is set as the server begins its encode.
        const auto image = [&](uint8_t seed, std::shared_ptr<const std::atomic<bool>> open, std::shared_ptr<std::atomic<bool>> on = {}) {
            infer::MediaRun run;
            run.rows = 4, run.grid_h = run.grid_w = 2;
            run.digest.fill(seed);
            const auto rows = std::make_shared<const std::vector<float>>(run.rows * D, float(seed) / 8);
            if (!open) run.encoded = rows;
            server::Scheduler::Images images;
            images.runs = {run};
            images.encode = [rows, open, on](size_t) {
                if (on) *on = true;
                return server::ImageSteps{[] {}, [rows, open] { return !open || *open ? rows : nullptr; }, 1};
            };
            return images;
        };
        const std::vector<uint32_t> first = shown(20, 40);
        s.ask(first, SIZE_MAX, image(1, nullptr));
        // The server encodes one image at a time, the shorter prompt's first, so the message comes once the writer's encode has begun or it would keep the writer from its own.
        // The writer reads its prompt once both are admitted, so its first growth, 256 tokens on, finds the message waiting for its image.
        const auto writer = s.send(shown(21, 100), SIZE_MAX, 0, image(2, written, begun));
        within_a_minute([&] { return begun->load(); }, "arch-deepseek4: a writer's image encode begun");
        const auto next = s.send(join(first, text(22, 16)), SIZE_MAX, 0, image(1, seen));
        within_a_minute([&] { const auto now = s.sched->stats(); return now.active == 2 && !now.queued; }, "arch-deepseek4: a writer and a chat's next message admitted");
        *written = true;
        within_a_minute([&] { return s.sched->stats().pauses > 0; }, "arch-deepseek4: a message paused before its first pass");
        require(s.d->tier->counts().turns == 2, "the message that paused had begun a pass");
        *seen = true;
        drain(*writer), drain(*next);
        require(s.sched->stats().pauses == 1 && s.d->tier->counts().turns == 3, "a chat, a writer and a message that paused once count as " + std::to_string(s.d->tier->counts().turns) + " requests with " + std::to_string(s.sched->stats().pauses) + " pauses");
        s.on(1, "a message that paused before its first pass");
        std::cout << "arch-deepseek4: a chat's next message that pauses between its admission and its first pass goes on with the chat's picks\n";
    }
}

// A request whose history the server loses stays one request of the experts' ranking and reads that history again: its restore fails on a stage's thread, its disk proof starts over from its fork, or that proof fails.
void server_losses(const std::string& fork) {
    const VisionFile file(fork);
    const gguf::GGUFModel read = gguf::read_gguf(file.path);
    const infer::ModelWeights w = infer::gguf_weights(read);
    const uint32_t V = uint32_t((size_t)golden["vocab_size"]);
    const size_t L = golden["n_layers"], X = golden["n_routed_experts"], host = size_t(1) << 30;
    size_t expert_bytes = 0;
    for (const auto& t : w.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / X;
    const size_t cache = L * (X - 1) * expert_bytes;
    const bpe::Tokenizer tok(with_tokens({}, int(V)));
    const auto text = [&](uint32_t seed, size_t n) { return prompt_of(seed, n, V - 1); };
    const auto join = [](std::vector<uint32_t> a, const std::vector<uint32_t>& b) { return a.insert(a.end(), b.begin(), b.end()), a; };
    const auto one_each = [](const TierServer& s, size_t requests, size_t on, const std::string& what) {
        const backend::ExpertTier::Counts c = s.d->tier->counts();
        require(c.turns == requests && c.turns_on == on, what + ": " + std::to_string(requests) + " requests count as " + std::to_string(c.turns) + ", " + std::to_string(c.turns_on) + " of them going on with another's picks, not " + std::to_string(on));
    };
    // Two chats take turns on a pool of one's length, so the first one's history comes back from host memory, whose copies fail.
    {
        TierServer s(file.path, tok, true, 512, cache, 2, host);
        std::vector<uint32_t> a = text(21, 300);
        a = join(join(a, s.ask(a, SIZE_MAX)), text(22, 30));
        s.ask(text(23, 300), SIZE_MAX);
        s.d->failing = true;
        const size_t before = s.sched->stats().recomputed;
        s.ask(a, SIZE_MAX);
        const auto stats = s.sched->stats();
        require(stats.host_hits > 0, "no history came back from host memory");
        require(s.d->failures, "no copy of the restore failed");
        one_each(s, 3, 1, "a failed restore of " + std::to_string(stats.recomputed - before) + " rows");
    }
    // A byte is planted in no file, in the path's last files, or also in the first turn's state, whose token ids then fail the pass over it.
    for (const int planted : {0, 1, 2}) {
        DiskRoot disk("picks");
        server::DiskOptions options = disk.options(uint64_t(1) << 30);
        options.keep = true;
        options.idle = std::chrono::seconds(1);
        options.build = server::build_facts();
        options.build->numerics = std::string(64, 'a');
        std::vector<uint32_t> a = text(24, 300);
        std::vector<std::filesystem::path> first;   // the first turn's files, whose state the proof starts over from
        {
            TierServer s(file.path, tok, true, 2048, cache, 1, host, options);
            for (const uint32_t turn : {25u, 26u}) {
                const size_t before = disk.files(".kv").size();
                a = join(join(a, s.ask(a, SIZE_MAX)), text(turn, turn == 25 ? 85 : 60));
                within_disk_wait([&] { return disk.files(".kv").size() > before && !s.sched->stats().disk_in_flight; }, "arch-deepseek4: a turn's files written");
                if (first.empty()) first = disk.files(".kv");
            }
        }
        const std::vector<std::filesystem::path> files = disk.files(".kv");
        if (planted)
            for (const auto& f : files)
                if (planted == 2 || std::find(first.begin(), first.end(), f) == first.end()) plant_byte(f, true);
        options.build->numerics = std::string(64, 'b');
        options.adopt_proved = true;
        TierServer s(file.path, tok, true, 2048, cache, 1, host, options);
        within_disk_wait([&] { return s.sched->stats().disk_unproved == files.size(); }, "arch-deepseek4: the other build's files adopted unproved");
        const auto r = s.send(a, SIZE_MAX);
        drain(*r);
        within_disk_wait([&] { return !s.sched->stats().disk_in_flight; }, "arch-deepseek4: the claims ended");
        const auto stats = s.sched->stats();
        require(planted ? (planted == 2 || stats.disk_disproved) && !stats.disk_proved && !r->reused() && stats.recomputed : stats.disk_proved && r->reused(), planted ? "a planted byte left the proof of another build's files whole" : "another build's files were not proved over their fork");
        one_each(s, 1, 0, planted ? "a disk proof that fails" : "a disk proof that starts over from its fork");
    }
    std::cout << "arch-deepseek4: a request whose restore fails, or whose disk proof starts over or fails, stays one request of the experts' ranking\n";
}

// A prompt that fails over two stages leaves no layer open on either device: every slot its steps had borrowed goes back, and the next prompt has every expert's bits over each layer's own view.
void held_lend_staged(const std::string& path) {
    const gguf::GGUFModel file = gguf::read_gguf(path);
    const infer::ModelWeights w = infer::gguf_weights(file);
    const size_t V = golden["vocab_size"], L = golden["n_layers"], X = golden["n_routed_experts"], rows = 200, ubatch = 16, room = size_t(1) << 30;
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < rows; ++i) ids.push_back(uint32_t((i * 2654435761u >> 9) % V));
    size_t expert_bytes = 0;
    for (const auto& t : w.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / X;
    using Cards = std::vector<std::shared_ptr<LinkedCache>>;
    const auto load = [&](size_t cache, size_t per_row, Cards& cards) {
        infer::PlacementRequest request;
        std::vector<backend::BackendPtr> devices;
        for (size_t i = 0; i < 2; ++i) {
            cards.push_back(std::make_shared<LinkedCache>());
            cards.back()->room = room;
            cards.back()->per_row = per_row;
            devices.push_back(cards.back());
            request.names.push_back(std::string(1, char('a' + i)));
            request.shares.push_back(1);
        }
        request.dtype = backend::Dtype::f32;
        request.ubatch = (int)ubatch;
        request.cpu_moe = -1;
        request.expert_cache = cache;
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        options.kv_tokens = 1024;
        return infer::load_model(path, devices, request, options, {}, infer::LoadMode::mapped);
    };
    const auto use = [&](infer::LoadedModel& loaded) {
        std::vector<float> out = loaded.model->prefill(ids);
        for (size_t i = 0; i < 8; ++i) {
            const float* row = loaded.model->step(&ids[i * 23], 1);
            out.insert(out.end(), row, row + V);
        }
        return out;
    };
    const size_t cache = L * (X - 1) * expert_bytes, per_row = room / infer::kHeldShare / (4 * ubatch);
    Cards resident, healthy;
    const std::vector<float> want = use(*load(size_t(1) << 28, 0, resident));
    const std::vector<float> got = use(*load(cache, per_row, healthy));
    require(!std::memcmp(got.data(), want.data(), want.size() * sizeof(float)), "a held prompt over two stages whose layers borrow slots gives the bits of every expert resident");
    for (size_t card = 0; card < 2; ++card) {
        const size_t lends = healthy[card]->lends.size();
        require(lends >= 2 && lends % 2 == 0, "device " + std::to_string(card) + " opens and closes its layers in " + std::to_string(lends) + " lends");
        // Its first layer's close fails, so that layer is open as the prompt fails.
        Cards cards;
        std::unique_ptr<infer::LoadedModel> failing = load(cache, per_row, cards);
        cards[card]->fail_at = 1;
        bool threw = false;
        try {
            failing->model->prefill(ids);
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("planted expert_lend") != std::string::npos;
        }
        require(threw, "a failed close on device " + std::to_string(card) + " did not fail its prompt");
        for (size_t i = 0; i < 2; ++i)
            require(cards[i]->lends.size() % 2 == 0, "a prompt that failed on device " + std::to_string(card) + " left a layer of device " + std::to_string(i) + " open after " + std::to_string(cards[i]->lends.size()) + " lends");
        const std::vector<float> after = use(*failing);
        require(!std::memcmp(after.data(), want.data(), want.size() * sizeof(float)), "the prompt after one that failed on device " + std::to_string(card) + " does not give the bits of every expert resident");
        for (size_t i = 0; i < 2; ++i)
            for (const auto& [tag, seen] : cards[i]->views)
                require(seen.back().usable == healthy[i]->views.at(tag).back().usable, "layer " + std::to_string(tag) + " of device " + std::to_string(i) + " decodes over another view after a failed prompt");
    }
    std::cout << "arch-deepseek4: a " << rows << "-row held prompt over two stages that fails on either device leaves no layer open, and the next has the bits of every expert resident\n";
}

// Two devices whose crossings a Handoff orders, with room to hold fewer than 512 rows: through Model::prefill a 512-row prompt and one half a ubatch past the held rows run as two held slices, and one as far past twice them as three.
// Each gives one device's bits and crosses a ubatch at a time, or `crossing` rows where given; a watchdog fails the check rather than letting a slice wait forever on a scratch set the slice before it keeps.
void held_two_slices(const std::string& path, size_t rounds, size_t crossing = 0) {
    gguf::GGUFModel file = gguf::read_gguf(path);
    gguf::map_payload(file);
    put(file, P + "context_length", scalar(gguf::V_UINT32, 1024));
    const infer::ModelWeights w = infer::gguf_weights(file);
    const size_t V = golden["vocab_size"], L = golden["n_layers"], X = golden["n_routed_experts"], rows = 512, ubatch = 16;
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < 1000; ++i) ids.push_back(uint32_t((i * 2654435761u >> 9) % V));
    size_t expert_bytes = 0;
    for (const auto& t : w.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / X;
    infer::ModelOptions options;
    options.dtype = backend::Dtype::f32;
    // Fills `devices` as well, so it is called before the call that takes them: the order of a call's arguments is the compiler's.
    const auto request_for = [&](size_t n, size_t room, std::vector<std::shared_ptr<LinkedCache>>& cards, std::vector<backend::BackendPtr>& devices) {
        infer::PlacementRequest request;
        for (size_t i = 0; i < n; ++i) {
            cards.push_back(std::make_shared<LinkedCache>());
            cards.back()->room = room;
            devices.push_back(cards.back());
            request.names.push_back(std::string(1, char('a' + i)));
            request.shares.push_back(1);
        }
        request.ubatch = (int)ubatch;
        if (n > 1) request.rounds = rounds;
        request.cpu_moe = -1;
        request.expert_cache = L * (X / 2) * expert_bytes;
        if (crossing) request.crossing_bytes = crossing * infer::handoff_width(infer::plan_placement(w, devices, request, options).architecture) * sizeof(float);
        return request;
    };
    // The prompt's first n rows and 8 decode steps on n_devices devices of `room` bytes, with the slices the prefill ran in.
    const auto run = [&](size_t n_devices, size_t room, size_t n, std::vector<std::shared_ptr<LinkedCache>>& cards, size_t& slices) {
        std::vector<backend::BackendPtr> devices;
        const infer::PlacementRequest request = request_for(n_devices, room, cards, devices);
        infer::PlacedModel placed = infer::place_model(w, devices, request, options);
        placed.model->fill_homes(placed.model->home_stacks());
        std::atomic<bool> ended{false};
        std::thread dog([&] {
            for (int i = 0; i < 600 && !ended; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(500));
            if (!ended) {
                std::cerr << "FAIL: a " << n << "-row prompt over " << n_devices << " devices did not end in 300 s" << std::endl;
                std::_Exit(1);
            }
        });
        std::vector<float> out = placed.model->prefill(std::vector<uint32_t>(ids.begin(), ids.begin() + n));
        ended = true;
        dog.join();
        slices = placed.model->prefill_slices();
        for (size_t i = 0; i < 8; ++i) {
            const float* row = placed.model->step(&ids[i * 31], 1);
            out.insert(out.end(), row, row + V);
        }
        return out;
    };
    size_t room = size_t(1) << 30, held = 0;
    for (; room > (size_t(1) << 20); room = room * 3 / 4) {
        std::vector<std::shared_ptr<LinkedCache>> cards;
        std::vector<backend::BackendPtr> devices;
        const infer::PlacementRequest request = request_for(2, room, cards, devices);
        held = infer::plan_placement(w, devices, request, options).placement.held_rows;
        if (held < rows && 2 * held >= rows) break;
    }
    require(held < rows && 2 * held >= rows && held > 2 * ubatch, "a room between 1 MiB and 1 GiB holds fewer than 512 rows and at least half of them");
    std::string said;
    for (const size_t n : {rows, held + ubatch / 2, 2 * held + ubatch / 2}) {
        std::vector<std::shared_ptr<LinkedCache>> one, two;
        size_t whole = 0, slices = 0;
        const std::vector<float> want = run(1, size_t(1) << 30, n, one, whole);
        const std::vector<float> got = run(2, room, n, two, slices);
        const std::string what = "a " + std::to_string(n) + "-row prompt over two devices holding " + std::to_string(held) + " rows";
        require(slices == (n + held - 1) / held, what + " runs in " + std::to_string((n + held - 1) / held) + " held slices, not " + std::to_string(slices));
        require(two[1]->takes >= rounds * (n / (crossing ? crossing : ubatch)) && two[1]->ordered, what + " crosses in " + std::to_string(two[1]->takes) + " ordered takes, a buffer at a time");
        require(got.size() == want.size() && !std::memcmp(got.data(), want.data(), want.size() * sizeof(float)), what + " gives one device's bits");
        said += (said.empty() ? "" : " and ") + std::to_string(n) + " rows in " + std::to_string(two[1]->takes) + " takes";
    }
    std::cout << "arch-deepseek4: a 512-row prompt and one half a ubatch past the held rows, in " << rounds << " rounds over two devices holding " << held << " rows, run in 2 held slices each and one past twice them in 3, " << said << ", with one device's bits\n";
}

// A held pass recorded a layer group a call, as the scheduler paces a chunk beside replies, on a device that prices a step's rows.
// No call records more than one feed-forward step, each layer runs the placement's step rows and then a partial tail, and the next token is the unpaced pass's (docs/TESTS.md, arch-deepseek4).
void held_late_join(const std::string& path) {
    gguf::GGUFModel file = gguf::read_gguf(path);
    gguf::map_payload(file);
    put(file, P + "context_length", scalar(gguf::V_UINT32, 1024));
    const infer::ModelWeights w = infer::gguf_weights(file);
    const size_t V = golden["vocab_size"], L = golden["n_layers"], X = golden["n_routed_experts"], rows = 248, ubatch = 16, room = size_t(1) << 30;
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < rows; ++i) ids.push_back(uint32_t((i * 2654435761u >> 9) % V));
    size_t expert_bytes = 0;
    for (const auto& t : w.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / X;
    auto d = std::make_shared<SteppedCache>();
    d->room = room;
    d->per_row = room / infer::kHeldShare / (4 * ubatch);
    infer::ModelOptions options;
    options.dtype = backend::Dtype::f32;
    infer::PlacementRequest request;
    request.names = {"device"};
    request.ubatch = (int)ubatch;
    request.cpu_moe = -1;
    request.expert_cache = L * (X / 2) * expert_bytes;
    const size_t step = std::max(ubatch, infer::plan_placement(w, std::vector<backend::BackendPtr>{d}, request, options).placement.step_rows);
    require(step < rows && rows % step, "a step of " + std::to_string(step) + " rows leaves the " + std::to_string(rows) + "-row prompt a partial last step");
    infer::PlacedModel placed = infer::place_model(w, std::vector<backend::BackendPtr>{d}, request, options);
    infer::Model& model = *placed.model;
    model.fill_homes(model.home_stacks());
    d->steps.clear();
    const auto ran = [&] {
        size_t n = 0;
        for (const auto& [stack, each] : d->steps) n += each.size();
        return n;
    };
    infer::Sequence seq = model.make_sequence();
    infer::ExecContext ctx;
    infer::BatchEntry entry{&seq, ids.data(), rows, true};
    model.reserve_passes(ctx, 1, rows, 1);
    model.begin_pass(ctx, 0, &entry, 1, 0);
    size_t most = 0, calls = 0;
    for (size_t s = 0; s < model.stage_count(); ++s) {
        model.prepare_pass_stage(ctx, 0, s);
        for (bool done = false; !done; ++calls) {
            const size_t before = ran();
            done = model.record_pass_stage(ctx, 0, s, 1);
            most = std::max(most, ran() - before);
        }
        model.commit_pass_stage(ctx, 0);
    }
    require(d->fewer && ran() >= 2 * L, "a " + std::to_string(rows) + "-row held pass on a device that prices a step's rows runs " + std::to_string(ran()) + " feed-forward steps over " + std::to_string(L) + " layers");
    for (const auto& [stack, each] : d->steps) {
        bool exact = each.size() == (rows + step - 1) / step;
        for (size_t i = 0; exact && i < each.size(); ++i) exact = each[i] == std::min(step, rows - i * step);
        require(exact, "a layer of the paced pass runs its " + std::to_string(rows) + " rows in " + std::to_string(each.size()) + " steps, the first of " + std::to_string(each[0]) + " and the last of " +
                           std::to_string(each.back()) + ", not in steps of " + std::to_string(step) + " and a last of " + std::to_string(rows % step));
    }
    require(d->steps.size() == L, "every layer of the paced pass runs its slots");
    const std::vector<float> paced(model.pass_logits(ctx, 0, 0), model.pass_logits(ctx, 0, 0) + V);
    model.end_pass(ctx, 0);
    model.reset(seq);
    infer::ExecContext whole;
    model.forward(whole, &entry, 1);
    const auto next = [&](const float* row) { return size_t(std::max_element(row, row + V) - row); };
    require(next(paced.data()) == next(whole.logits(0)), "the paced pass's next token " + std::to_string(next(paced.data())) + " is not the unpaced pass's " + std::to_string(next(whole.logits(0))));
    require(!std::memcmp(paced.data(), whole.logits(0), V * sizeof(float)), "a held pass paced a layer group a call gives the unpaced pass's logits bit for bit");
    require(most <= 1, "a held pass paced in layer groups records up to " + std::to_string(most) + " feed-forward steps in one of its " + std::to_string(calls) + " calls, so a reply that joins waits for a layer's steps and not for one");
    std::cout << "arch-deepseek4: a " << rows << "-row held pass paced in " << calls << " calls records at most one feed-forward step a call, " << (rows + step - 1) / step << " a layer of " << step << " rows and a last of " << rows % step << "\n";
}

// Throws in the Nth hc_expand from now, which on a later stage of a split falls after the stages before it have committed.
struct FailingExpand : backend::CpuBackend {
    FailingExpand() { set_threads(1); }
    int fail_at = 0;
    void hc_expand(backend::Slice dst, backend::CSlice f, backend::CSlice stream, backend::CSlice post, backend::CSlice comb, size_t rows, size_t hc, size_t dim,
                   backend::CombOrder order = backend::CombOrder::source_dest, backend::HcWeights weights = backend::HcWeights::per_row) override {
        if (fail_at && --fail_at == 0) throw std::runtime_error("injected after a source stage");
        CpuBackend::hc_expand(dst, f, stream, post, comb, rows, hc, dim, order, weights);
    }
};

// A CPU backend counting topk_rows calls, one an index layer's selection.
struct CountingTopk : backend::CpuBackend {
    CountingTopk() { set_threads(1); }
    size_t calls = 0;
    void topk_rows(backend::Slice ids, backend::CSlice scores, backend::CSlice lens, size_t rows, size_t n, size_t k, uint32_t offset) override {
        ++calls;
        CpuBackend::topk_rows(ids, scores, lens, rows, n, k, offset);
    }
};

// The indexer skipped while a pass sees at most its top-k entries (DeepSeek41::picks_all): a sequence decoded across each ratio's edge alone, against its rows beside one past every edge.
// Each step's logits bit for bit and the index layers' selections counted, at the file's candidate blocks and at one block, whose edge of 8 entries then binds before the top-k's 16.
void short_context(const std::string& path) {
    const size_t top_k = golden["index_topk"], block = golden["candidate_block_size"], V = golden["vocab_size"], prompt = 5, end = 40, other = 60;
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < end + other; ++i) ids.push_back(uint32_t((i * 2654435761u >> 11) % V));
    for (const size_t blocks : {size_t(golden["candidate_topk_blocks"]), size_t(1)}) {
        gguf::GGUFModel file = gguf::read_gguf(path);
        gguf::map_payload(file);
        put(file, P + "context_length", scalar(gguf::V_UINT32, 1024));
        put(file, P + "attention.candidate_topk_blocks", scalar(gguf::V_UINT32, blocks));
        const infer::ModelWeights w = infer::gguf_weights(file);
        infer::ModelOptions o;
        o.dtype = backend::Dtype::f32;
        o.kv_tokens = 2048;
        o.state_slots = 2;
        const std::string at = " at " + std::to_string(blocks) + " candidate blocks";
        // Index sources 2 and 4 at ratio 2, 5 and 7 at ratio 1, the candidates' ratio: each pair selects unless its rows see at most top-k entries and, at ratio 1, at most the blocks' entries.
        const auto selections = [&](size_t length) {
            return (length / 2 > top_k ? 2u : 0u) + (length > top_k || (length + block - 1) / block > blocks ? 2u : 0u);
        };
        std::vector<std::vector<float>> alone(end + 1);
        {
            auto cpu = std::make_shared<CountingTopk>();
            infer::Model model(w, cpu, o);
            infer::Sequence seq = model.make_sequence();
            infer::ExecContext ctx;
            infer::BatchEntry head{&seq, ids.data(), prompt, false};
            head.extent = prompt;
            model.forward(ctx, &head, 1);
            require(cpu->calls == selections(prompt), "a prompt of " + std::to_string(prompt) + " tokens selects at no index layer" + at);
            for (size_t p = prompt; p < end; ++p) {
                cpu->calls = 0;
                infer::BatchEntry step{&seq, &ids[p], 1, true};
                step.extent = 1;
                model.forward(ctx, &step, 1);
                require(cpu->calls == selections(p + 1), "a decode step at length " + std::to_string(p + 1) + " selects at " + std::to_string(selections(p + 1)) + " index layers" + at);
                alone[p + 1] = std::vector<float>(ctx.logits(0), ctx.logits(0) + V);
            }
        }
        auto cpu = std::make_shared<CountingTopk>();
        infer::Model model(w, cpu, o);
        infer::Sequence a = model.make_sequence(), b = model.make_sequence();
        infer::ExecContext ctx;
        infer::BatchEntry past{&b, ids.data() + end, other, false};
        past.extent = other;
        model.forward(ctx, &past, 1);
        size_t differ = 0;
        for (size_t p = prompt - 1, q = end + other; p < end; ++p, ++q) {
            const bool first = p + 1 == prompt;
            infer::BatchEntry pair[2] = {{&a, first ? ids.data() : &ids[p], first ? prompt : 1, !first}, {&b, &ids[q % ids.size()], 1, true}};
            pair[0].extent = first ? prompt : 1;
            pair[1].extent = 1;
            cpu->calls = 0;
            model.forward(ctx, pair, 2);
            require(cpu->calls == 4, "a pass beside a sequence past every edge selects at all four index layers" + at);
            if (!first) differ += std::memcmp(ctx.logits(0), alone[p + 1].data(), V * sizeof(float)) != 0;
        }
        require(differ == 0, std::to_string(differ) + " rows differ from the same rows beside a sequence past every edge" + at);
        std::cout << "arch-deepseek4: lengths " << prompt << " to " << end << at << ": selections skipped at and below each edge, run past it, every row bit for bit beside a sequence that runs them\n";
    }
}

// Rollback by length (docs/DEEPSEEK4.md, section 4.3): verifies of 2 to 17 drafts after a mark, the text's tokens up to the kept count and other ids after it, each retracted to that count, then a decode step.
// Every kept row and each step's row must be a fresh sequence's decode-step bits, on one CPU, after a fork and on two CPUs with passes failing after the first stage committed (docs/TESTS.md).
void rollback(const std::string& path) {
    gguf::GGUFModel file = gguf::read_gguf(path);
    gguf::map_payload(file);
    put(file, P + "context_length", scalar(gguf::V_UINT32, 1024));
    const infer::ModelWeights w = infer::gguf_weights(file);
    const size_t V = golden["vocab_size"], end = 320, most = 17;
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < end + most; ++i) ids.push_back(uint32_t((i * 2654435761u >> 11) % V));
    const auto options = [&](size_t states, size_t checkpoints) {
        infer::ModelOptions o;
        o.dtype = backend::Dtype::f32;
        o.kv_tokens = 2048;
        o.state_slots = states;
        o.checkpoint_slots = checkpoints;
        o.mark_slots = 1;
        o.mark_rows = most;
        return o;
    };
    const auto row = [&](infer::ExecContext& ctx, size_t i) { return std::vector<float>(ctx.logits(i), ctx.logits(i) + V); };
    // A fresh sequence's prompt, then one decode step a token: the row of every position from the prompt's end.
    const auto fresh = [&](size_t prompt) {
        auto cpu = backend::make_cpu_backend();
        cpu->set_threads(1);
        infer::Model model(w, std::move(cpu), options(1, 0));
        infer::Sequence seq = model.make_sequence();
        infer::ExecContext ctx;
        infer::BatchEntry head{&seq, ids.data(), prompt, false};
        head.extent = prompt;
        model.forward(ctx, &head, 1);
        std::vector<std::vector<float>> rows(end + most);
        for (size_t p = prompt; p < end + most; ++p) {
            infer::BatchEntry step{&seq, &ids[p], 1, true};
            step.extent = 1;
            model.forward(ctx, &step, 1);
            rows[p] = row(ctx, 0);
        }
        return rows;
    };
    // Rounds from `start` on `seq`; with `fail` every fourth round's verify, and every fourth round's step two rounds later, first fails after the first stage committed.
    const auto rounds = [&](infer::Model& model, infer::Sequence& seq, const std::vector<std::vector<float>>& ref, size_t start, FailingExpand* fail, const std::string& what) {
        size_t verifies = 0, rows = 0, differ = 0, failed = 0;
        bool block = false, group = false;
        infer::ExecContext ctx;
        const auto compare = [&](const std::vector<float>& got, size_t p) {
            ++rows;
            differ += std::memcmp(got.data(), ref[p].data(), V * sizeof(float)) != 0;
        };
        const auto fails = [&](const infer::BatchEntry& entry, size_t length, const std::string& pass) {
            fail->fail_at = 1;
            std::string error = "nothing";
            try {
                model.forward(ctx, &entry, 1);
            } catch (const std::runtime_error& e) {
                error = e.what();
            }
            require(error == "injected after a source stage" && seq.length() == length, what + ": " + pass + " failing after the first stage leaves the history at " +
                                                                                     std::to_string(length) + ", not " + std::to_string(seq.length()) + ", having thrown " + error);
            ++failed;
        };
        for (size_t L = start, r = 0; L + most < end; ++r) {
            const size_t k = 2 + r % 16, a = (r * 7 + 3) % (k + 1);
            std::vector<uint32_t> drafts(ids.begin() + std::ptrdiff_t(L), ids.begin() + std::ptrdiff_t(L + k));
            for (size_t i = a; i < k; ++i) drafts[i] = (drafts[i] + 1 + uint32_t(i)) % uint32_t(V);
            infer::BatchEntry verify{&seq, drafts.data(), k, true};
            verify.every_logits = true;
            verify.extent = 1;
            if (fail && r % 4 == 1) {
                require(model.mark(seq), what + ": a mark before a failing verify");
                fails(verify, L, "a verify");
                model.retract(seq, L);
            }
            require(model.mark(seq), what + ": a mark at " + std::to_string(L));
            model.forward(ctx, &verify, 1);
            ++verifies;
            block = block || (L % 128 && (L + k) / 128 != L / 128);
            group = group || (L % 2 && a);
            for (size_t i = 0; i < a; ++i) compare(row(ctx, i), L + i);
            require(model.retract(seq, L + a) == L + a && seq.length() == L + a, what + ": a retract to " + std::to_string(L + a));
            infer::BatchEntry step{&seq, &ids[L + a], 1, true};
            step.extent = 1;
            if (fail && r % 4 == 3) fails(step, L + a, "a decode step");
            model.forward(ctx, &step, 1);
            compare(row(ctx, 0), L + a);
            L += a + 1;
        }
        std::cout << "arch-deepseek4: " << what << ": " << verifies << " verifies of 2 to 17 drafts, " << failed << " failed passes, " << differ << " of " << rows
                  << " rows differ from a fresh sequence's decode steps\n";
        require(block && group, what + ": verifies across a 128-token block edge and a ratio-2 group edge");
        require(!fail || failed, what + ": failed passes");
        require(differ == 0, what + ": every kept row and the step after each retract are a fresh sequence's bits");
    };
    {
        const auto ref = fresh(120);
        auto cpu = backend::make_cpu_backend();
        cpu->set_threads(1);
        infer::Model model(w, std::move(cpu), options(1, 0));
        infer::Sequence seq = model.make_sequence();
        infer::ExecContext ctx;
        infer::BatchEntry head{&seq, ids.data(), 120, false};
        head.extent = 120;
        model.forward(ctx, &head, 1);
        rounds(model, seq, ref, 120, nullptr, "one CPU from a 120-token prompt");
    }
    {
        const auto ref = fresh(128);
        auto cpu = backend::make_cpu_backend();
        cpu->set_threads(1);
        infer::Model model(w, std::move(cpu), options(2, 1));
        infer::Sequence src = model.make_sequence();
        infer::ExecContext ctx;
        infer::BatchEntry head{&src, ids.data(), 128, false};
        head.extent = 128;
        model.forward(ctx, &head, 1);
        require(model.keep(src), "a checkpoint at 128");
        infer::Sequence seq = model.fork(src, 128);
        rounds(model, seq, ref, 128, nullptr, "a fork at a checkpoint at 128");
    }
    {
        const auto ref = fresh(120);
        std::vector<backend::BackendPtr> backends{backend::make_cpu_backend()};
        backends[0]->set_threads(1);
        auto failing = std::make_shared<FailingExpand>();
        backends.push_back(failing);
        infer::Placement placement;
        placement.mixer_device = placement.ffn_device = {0, 0, 0, 1, 1, 1, 1, 1};
        placement.output_device = 1;
        infer::Model model(w, std::move(backends), placement, options(1, 0));
        infer::Sequence seq = model.make_sequence();
        infer::ExecContext ctx;
        infer::BatchEntry head{&seq, ids.data(), 120, false};
        head.extent = 120;
        model.forward(ctx, &head, 1);
        rounds(model, seq, ref, 120, failing.get(), "two CPUs cut at layer 3 with failures");
    }
    // A prompt continued in two passes in flight on two CPUs cut at layer 3, the first aborted: by lengths where both chunks fit the ring's headroom together, else rewound, though each fits alone.
    const size_t W = golden["window_size"];
    const auto ref = fresh(120);
    const std::pair<size_t, size_t> chunks[] = {{W / 2, W / 2}, {W, W / 2}};
    for (const auto& [a, b] : chunks) {
        std::vector<backend::BackendPtr> backends{backend::make_cpu_backend(), backend::make_cpu_backend()};
        for (auto& b : backends) b->set_threads(1);
        infer::Placement placement;
        placement.mixer_device = placement.ffn_device = {0, 0, 0, 1, 1, 1, 1, 1};
        placement.output_device = 1;
        infer::Model model(w, std::move(backends), placement, options(1, 0));
        infer::Sequence seq = model.make_sequence();
        infer::ExecContext prompt, ctx;
        infer::BatchEntry head{&seq, ids.data(), 120, false};
        head.extent = 120;
        model.forward(prompt, &head, 1);
        model.reserve_passes(ctx, 2, W, 1);
        infer::BatchEntry first{&seq, &ids[120], a, false}, second{&seq, &ids[120 + a], b, false};
        first.extent = a;
        second.extent = b;
        model.begin_pass(ctx, 0, &first, 1, 0);
        model.run_pass_stage(ctx, 0, 0);
        model.run_pass_stage(ctx, 0, 1);
        model.begin_pass(ctx, 1, &second, 1, 0);
        model.run_pass_stage(ctx, 1, 0);
        model.run_pass_stage(ctx, 1, 1);
        const std::string what = "an abort of " + std::to_string(a) + " rows with " + std::to_string(b) + " continuing in flight";
        require(model.abort_pass(ctx, 0) == std::vector<size_t>{1}, what + " abandons the later pass");
        const size_t back = a + b > W ? 0 : 120;
        require(seq.length() == back, what + " leaves the history at " + std::to_string(back) + ", not " + std::to_string(seq.length()));
        if (!back) model.forward(prompt, &head, 1);
        size_t differ = 0;
        for (size_t p = 120; p < 128; ++p) {
            infer::BatchEntry step{&seq, &ids[p], 1, true};
            step.extent = 1;
            model.forward(prompt, &step, 1);
            differ += std::memcmp(row(prompt, 0).data(), ref[p].data(), V * sizeof(float)) != 0;
        }
        std::cout << "arch-deepseek4: " << what << ": back to " << back << ", " << differ << " of 8 steps differ from a fresh sequence's\n";
        require(differ == 0, what + ": the steps after it are a fresh sequence's bits");
    }
    // A follow-up that keeps its state halfway, aborted once its one stage has committed: undone by lengths, and the state it kept, past the history then, goes with it.
    {
        const size_t at = W / 2;
        const auto after = fresh(at);
        auto cpu = backend::make_cpu_backend();
        cpu->set_threads(1);
        infer::Model model(w, std::move(cpu), options(1, 2));
        infer::Sequence seq = model.make_sequence();
        infer::ExecContext prompt, ctx;
        infer::BatchEntry head{&seq, ids.data(), at, false};
        head.extent = at;
        model.forward(prompt, &head, 1);
        model.reserve_passes(ctx, 1, W, 1);
        infer::BatchEntry follow{&seq, &ids[at], W, false};
        follow.extent = W;
        follow.keep = true;
        follow.keep_rows = W - at;
        const size_t free = model.checkpoints_free();
        model.begin_pass(ctx, 0, &follow, 1, 0);
        model.run_pass_stage(ctx, 0, 0);
        require(model.checkpoint(seq) == std::optional<size_t>(W), "a committed pass keeps its state at row " + std::to_string(W));
        model.abort_pass(ctx, 0);
        require(seq.length() == at, "an abort after the commit of a pass that kept a state leaves the history at " + std::to_string(at) + ", not " + std::to_string(seq.length()));
        require(!model.checkpoint(seq) && model.checkpoints_free() == free, "an abort after the commit leaves no state kept past the history, nor its slot held");
        size_t differ = 0;
        for (size_t p = at; p < at + 8; ++p) {
            infer::BatchEntry step{&seq, &ids[p], 1, true};
            step.extent = 1;
            model.forward(prompt, &step, 1);
            differ += std::memcmp(row(prompt, 0).data(), after[p].data(), V * sizeof(float)) != 0;
        }
        require(differ == 0, "the steps after a pass that kept a state was aborted are a fresh sequence's bits");
        std::cout << "arch-deepseek4: a pass that kept a state inside, aborted after its commit, leaves the history at " << at << " and no state past it\n";
    }
}

// The writer's file, its end-of-sentence token typed as a control, loaded with the 1214 template: the loader gives its chat format the plan's kept texts over the tokenizer's specials, so a request's control text renders as a literal range.
// With a byte more, none; the writer types no tokens, so without the control a request's text holds no control text.
void literal_load(const std::string& path, const std::filesystem::path& data) {
    std::ifstream in(data / "deepseek41-1214" / "chat_template.jinja", std::ios::binary);
    require(bool(in), "tests/data/deepseek41-1214/chat_template.jinja opens");
    const std::string source{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    gguf::GGUFModel typed_file = gguf::read_gguf(path);
    gguf::map_payload(typed_file);
    const size_t vocab = golden["vocab_size"];
    std::vector<uint64_t> types(vocab, 1);
    types.at(1) = 3;
    put(typed_file, "tokenizer.ggml.token_type", array(gguf::V_UINT32, types));
    const std::string controlled = (std::filesystem::temp_directory_path() / ("llmx-deepseek4-literal-load-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf")).string();
    gguf::write_gguf(typed_file, controlled);
    const Gone gone{controlled};
    const auto load = [&](const std::string& tmpl) {
        std::vector<backend::BackendPtr> one{backend::make_cpu_backend()};
        infer::PlacementRequest request;
        request.dtype = backend::Dtype::f32;
        infer::ModelOptions o;
        o.dtype = backend::Dtype::f32;
        o.kv_tokens = 256;
        o.state_slots = 1;
        o.chat_template = tmpl;
        return infer::load_model(controlled, std::move(one), request, o, {}, infer::LoadMode::mapped);
    };
    const auto with = load(source);
    const auto& literal = with->chat.literal;
    require(literal && literal->kept == infer::deepseek4::grounding_texts() && literal->controls.list.size() == with->tok->specials.list.size(),
            "the loader gives the 1214 template's chat format the kept texts over the tokenizer's specials");
    const std::string eos = golden.tokens.at(1), typed = "a" + eos + "b";
    const chat::Prompt p = with->chat.prompt({{"user", typed, std::nullopt}}, true);
    const size_t at = p.text.find(typed);
    const std::vector<std::pair<size_t, size_t>> want{{at + 1, at + 1 + eos.size()}};
    require(at != std::string::npos && p.literal == want, "a request's end-of-sentence text renders as one literal range");
    require(!load(source + "\n")->chat.literal, "a template differing from the 1214 one by a byte loads without literal text");
    std::cout << "arch-deepseek4: the loaded 1214 template renders a request's control text as a literal range" << std::endl;
}

// A prompt in passes in flight on two CPUs cut at layer 1, its Engram tables read from the file, each pass formed before the one ahead of it runs its second stage, where the token tails are kept.
// Every layer keeps the read begun at its pass's formation, from the tail the pass ahead leaves, and the rows are the slices' one after another; a pass whose early ids are spoiled reads again and gives them too.
void early_reads(const std::string& path) {
    gguf::GGUFModel file = gguf::read_gguf(path);
    gguf::map_payload(file);
    put(file, P + "context_length", scalar(gguf::V_UINT32, 1024));
    infer::ModelWeights w = infer::gguf_weights(file);
    std::shared_ptr<const format::FileReader> reader;
    size_t tables = 0;
    for (size_t i = 0; i < w.tensors.size(); ++i) {
        infer::TensorView& t = w.tensors[i];
        if (t.name.find("engram_embed.weight") == std::string::npos) continue;
        const format::FileSpan span = file.span(i);
        if (!reader) reader = std::make_shared<const format::FileReader>(span.file);
        t.row_source = std::make_shared<const infer::WeightRows>(t.type, size_t(t.shape[0]), size_t(t.shape[1]), std::vector<infer::WeightRows::Part>{{reader, span.offset, span.bytes}});
        t.data = nullptr;
        ++tables;
    }
    require(tables == golden.engram_layers.size(), "every Engram table reads from the file");
    const size_t V = golden["vocab_size"], chunk = size_t(golden["window_size"]) / 2, chunks = 5;
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < chunk * chunks; ++i) ids.push_back(uint32_t((i * 2654435761u >> 11) % V));
    infer::ModelOptions o;
    o.dtype = backend::Dtype::f32;
    o.kv_tokens = 2048;
    o.state_slots = 1;
    o.mark_slots = 1;
    o.mark_rows = chunk;
    const auto split = [&] {
        std::vector<backend::BackendPtr> backends{backend::make_cpu_backend(), backend::make_cpu_backend()};
        for (auto& b : backends) b->set_threads(1);
        infer::Placement placement;
        placement.mixer_device = placement.ffn_device = {0, 1, 1, 1, 1, 1, 1, 1};
        placement.output_device = 1;
        return std::make_unique<infer::Model>(w, std::move(backends), placement, o);
    };
    const auto serial = split();
    infer::Sequence s = serial->make_sequence();
    infer::ExecContext serial_ctx;
    std::vector<infer::BatchEntry> slices;
    for (size_t c = 0; c < chunks; ++c) {
        infer::BatchEntry e{&s, ids.data() + c * chunk, chunk, c + 1 == chunks};
        e.extent = ids.size();
        slices.push_back(e);
        serial->forward(serial_ctx, &slices.back(), 1);
    }
    const std::vector<float> want(serial_ctx.logits(0), serial_ctx.logits(0) + V);
    for (const bool spoil : {false, true}) {
        const auto flight = split();
        infer::Sequence q = flight->make_sequence();
        infer::ExecContext ctx;
        flight->reserve_passes(ctx, 2, chunk, 1);
        for (infer::BatchEntry& e : slices) e.seq = &q;
        std::vector<float> got;
        for (size_t t = 0; t <= chunks; ++t) {
            if (t < chunks) {
                flight->begin_pass(ctx, t % 2, &slices[t], 1, 0);
                // Another id where the first Engram layer's early read asked for its first row, so its stage finds other ids and reads them again.
                if (spoil && t == 2) {
                    uint32_t& id = ctx.passes[t % 2].lookups[golden.engram_layers[0]].ids[0];
                    id = id ? 0 : 1;
                }
                flight->run_pass_stage(ctx, t % 2, 0);
            }
            if (!t) continue;
            const size_t c = t - 1;
            flight->run_pass_stage(ctx, c % 2, 1);
            if (c + 1 == chunks) got.assign(flight->pass_logits(ctx, c % 2, 0), flight->pass_logits(ctx, c % 2, 0) + V);
            flight->end_pass(ctx, c % 2);
        }
        const infer::Model::LookupReads reads = flight->lookup_reads();
        const std::string what = spoil ? "passes in flight with one early read spoiled" : "passes in flight";
        std::cout << "arch-deepseek4: " << what << ": lookup reads kept " << reads.kept << ", restarted " << reads.restarted << ", late " << reads.late << "\n";
        require(reads.kept + reads.restarted == chunks * tables && reads.restarted == (spoil ? 1u : 0u) && reads.late == 0,
                what + ": every early read kept but the spoiled one");
        require(q.length() == ids.size() && got == want, what + ": the last row is the slices' one after another");
    }
}

// A file the Python writer wrote holds the metadata and the tensor table this test builds: the same keys with the same values and types, and the same tensors with the same shapes and types.
void same_file(const std::string& path) {
    const gguf::GGUFModel file = gguf::read_gguf(path), m = fork();
    std::map<std::string, const gguf::MetaValue*> mine;
    for (const auto& kv : m.kv) mine[kv.first] = &kv.second;
    require(file.kv.size() == m.kv.size(), "the writer's file holds " + std::to_string(file.kv.size()) + " keys, not " + std::to_string(m.kv.size()));
    for (const auto& kv : file.kv) {
        const auto it = mine.find(kv.first);
        require(it != mine.end() && gguf::detail::equal_value(*it->second, kv.second), "the writer's key " + kv.first);
    }
    std::map<std::string, const gguf::TensorInfo*> tensors;
    for (const auto& t : m.tensors) tensors[t.name] = &t;
    require(file.tensors.size() == m.tensors.size(), "the writer's file holds " + std::to_string(file.tensors.size()) + " tensors, not " + std::to_string(m.tensors.size()));
    for (const auto& t : file.tensors) {
        const auto it = tensors.find(t.name);
        require(it != tensors.end() && it->second->ne == t.ne && it->second->type == t.type, "the writer's tensor " + t.name);
    }
}

} // namespace

// A stage placement forced on the joined trunk and sidecar (Placement::draft_device): `devices` CPUs in groups of `width`, the layers cut at `cuts`, the head on the last group, each drafter stage on the device `stages` names.
struct Forced {
    std::string name;
    size_t devices, width;
    std::vector<int> mixers, stages;
};

// A CPU that says it is no CPU, so the scheduler records each stage of a split on its own thread as it does a device's, with 16 decode columns to spare for drafts.
// It counts the rows it gathers by device ids from a table of `table_rows` rows of `table_width` floats, as a draft reads the token embedding; the trunk's lookup takes host ids.
struct ThreadedCpu : backend::CpuBackend {
    std::atomic<size_t> looked{0};
    size_t table_rows = 0, table_width = 0;
    ThreadedCpu() { set_threads(1); }
    bool is_cpu() const override { return false; }
    size_t decode_columns() const override { return 16; }
    void embed_ids(backend::Slice dst, backend::WeightView weight, size_t nin, size_t nrows, backend::CSlice ids, size_t count) override {
        if (nrows == table_rows && nin == table_width) looked += count;
        CpuBackend::embed_ids(dst, weight, nin, nrows, ids, count);
    }
};

// With `threaded` the CPUs are ThreadedCpus, each also put in `made` where given, and `options` gives the pool and slots a scheduler needs.
std::unique_ptr<infer::Model> forced_model(const infer::ModelWeights& w, const Forced& f, infer::ModelOptions options = {}, bool threaded = false,
                                           std::vector<std::shared_ptr<ThreadedCpu>>* made = nullptr) {
    std::vector<backend::BackendPtr> devices;
    for (size_t i = 0; i < f.devices; ++i) {
        if (threaded) {
            auto cpu = std::make_shared<ThreadedCpu>();
            if (made) made->push_back(cpu);
            devices.push_back(std::move(cpu));
            continue;
        }
        devices.push_back(backend::make_cpu_backend());
        devices.back()->set_threads(1);
    }
    infer::Placement placement;
    placement.mixer_device = placement.ffn_device = f.mixers;
    placement.output_device = f.mixers.back();
    placement.draft_device = f.stages;
    placement.width = f.width;
    options.dtype = backend::Dtype::f32;
    options.kv_k = options.kv_v = backend::KVType::f32;
    return std::make_unique<infer::Model>(w, infer::plan_model(w, true), std::move(devices), placement, options);
}

// `reqs` submitted at once to a scheduler over `model` with `passes` in flight, past the end token, and each one's reply in full: one reply's tokens alone, or all of them beside each other.
// With `queued` the scheduler starts once all are in its queue, and its thread is given there.
std::vector<Reply> replies(infer::Model& model, const bpe::Tokenizer& tok, const std::vector<Req>& reqs, size_t passes, infer::spec::Proposer* proposer = nullptr, size_t draft_max = 0,
                           server::Scheduler::Stats* stats = nullptr, std::thread::id* queued = nullptr) {
    server::Scheduler sched(model, tok, reqs.size(), 64, passes, false, 0, proposer, draft_max, false);
    std::thread runner;
    const auto start = [&] { runner = std::thread([&] { sched.run(); }); };
    if (!queued) start();
    std::vector<Reply> out;
    try {
        std::vector<std::shared_ptr<server::Request>> handles;
        for (const Req& r : reqs) {
            server::SampleParams p = params_of(r);
            p.ignore_eos = true;
            handles.push_back(sched.submit(r.prompt, p));
        }
        if (queued) start(), *queued = runner.get_id();
        for (auto& h : handles) {
            out.push_back(collect(*h));
            require(h->finish() == "length" && out.back().size() == size_t(reqs[out.size() - 1].cap), "a served request ended with " + h->finish() + " " + h->error());
        }
        if (stats) *stats = sched.stats();
    } catch (...) {
        sched.stop();
        if (runner.joinable()) runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    return out;
}

// A tier device whose held steps and feed-forward steps past `short_rows` rows take `step_ms` each, so a long prompt stays at a stage for many groups, the held passes' and the others' counted apart.
struct SlowHeld : Faulted<LinkedCache> {
    using Clock = std::chrono::steady_clock;
    // The feed-forward steps of the cards that share it, in the order they ended.
    struct Log {
        struct Ran {
            const SlowHeld* card;
            bool held;
            size_t rows;
            Clock::time_point begun, ended;
        };
        std::mutex m;
        std::vector<Ran> ran;
    };
    size_t short_rows = 0, step_ms = 20;
    std::atomic<bool> host{false};      // set once the model is placed, its stage is one the scheduler computes on its own thread
    std::function<void()> on_held;      // run as a held step begins, on the thread that records it; set before any pass
    bool is_cpu() const override { return host; }
    Log* log = nullptr;
    const SlowHeld* beside = nullptr;   // the card whose held steps are read as this one's last begins
    // Where given, this card stands in the last step of every held slice of a prompt of `prompt_rows` but its last until `ahead` has begun its own last step of the next one, so the order is judged and not the time.
    const SlowHeld* ahead = nullptr;
    size_t prompt_rows = 0, rows_come = 0;                     // the prompt's rows, and those of them the slices here so far have
    size_t slice_layers = 0, slice_ended = 0;                  // the held layers this card has of a slice, and those whose last step it began
    std::atomic<size_t> last_steps{0};                         // the slices whose last step here has begun
    size_t met_ahead = 0, waited_ahead = 0;                    // the stands that saw it, and those that ended after 20 s without
    std::atomic<size_t> held_steps{0}, chunk_steps{0}, beside_steps{0}, let_in{0};
    std::atomic<bool> lets{false};      // the next held step stands between two waves until a pass waits, and lets it in there
    size_t lets_at = 0;                 // and so does the held step of this number, counted from 1, where not 0; written while no pass runs
    // Where reply_ms is given, a step holds the card for its planned time, or under `strict` as long as it sleeps, reply_ms for a short one, and busy_ms times it by that.
    // A held step's plan, where given, runs in ExpertRing::run's order, each wave holding the card 1 ms.
    backend::ExpertRing::Plan plan{0, 0};
    size_t reply_ms = 0, columns = 16;
    std::atomic<size_t> waves{0}, asked{0}, stands{0}, shorts{0};   // the waves, the asks between them, the asks that submitted or waited, and the short steps
    std::atomic<bool> asking{false};
    std::array<std::atomic<double>, 1 << 16> held_ms{};             // per ticket, the milliseconds the card was held until it, planned, or under `strict` as its sleeps really took
    double charged = 0;
    // Within the prompt's stages of `layers` layers: the time its waves or steps held the card, and the time the short steps between two of them did.
    size_t layers = 0, ended = 0, prompt_stages = 0;
    double own_ms = 0, other_ms = 0, since_ms = 0, longest_ms = 0;   // the last the longest such time at once
    // Set once the replies run: these times start anew at the next stage, and from there a stage no short step ran in stands before its last layer until a pass waits, so that one gets in however fast the steps are.
    std::atomic<bool> meets{false};
    bool meeting = false;
    size_t met = 0, unmet = 0;          // `shorts` as the stage began, and the stages no pass came to
    size_t stood_first = 0, stood_for = 0;   // the passes let in where the first stage, and where a later one, stood before its last layer: the prompt waits for them by this card's plan and not the scheduler's
    // While a stage stands: its time, which own_ms leaves out, the asks a waiting pass was refused at, and those refused though the prompt had had the card for as long as the last pass there.
    double stood_ms = 0;
    size_t refused = 0, kept_back = 0;
    std::deque<double> pass_ms;         // what the last pass's short steps held the card for, one a layer
    double since_pass_ms = 0;           // and what the prompt has held it for since
    std::atomic<uint32_t>& fault() { return Faulted<LinkedCache>::stands; }   // while it stands, a step's rows come out as without their experts, finite and wrong
    enum class Ask { none, asked, waits };
    inline static thread_local Ask ask = Ask::none;   // Model::share_met reads the times only where a pass waits
    inline static bool strict = false;                // the checks bound what the steps really took, for a machine with free processors, and not what the scheduler decided (--held-strict)
    // Where set, whether a reply still has a token to come in a pass of the replies' own: a held step then stands, at no charge, until one waits, so a machine that forms it late costs the replies nothing.
    std::function<bool()> owed;
    std::atomic<double> share{0.5};     // the replies' share of the card, which kept_back goes by
    double last_ms = 0;                 // what the prompt's newest step or wave held the card for
    // By the fine timer: a tick of Windows would make a wave of 1 ms as long as a short step of reply_ms.
    double charge(size_t ms) {
        const Clock::time_point begun = Clock::now(), until = begun + std::chrono::milliseconds(ms);
        for (Clock::time_point now = begun; now < until; now = Clock::now()) core::nap(std::chrono::ceil<std::chrono::microseconds>(until - now));
        const double took = std::chrono::duration<double, std::milli>(Clock::now() - begun).count();
        const double counts = strict ? took : (double)ms;
        charged += counts;
        return counts;
    }
    double hold(size_t ms, bool stands = false) {
        longest_ms = std::max(longest_ms, since_ms);
        other_ms += std::exchange(since_ms, 0);
        const double took = charge(ms);
        (stands ? stood_ms : own_ms) += took, since_pass_ms += took, last_ms = took;
        return took;
    }
    // Whether a waiting pass may go in now, as `due` answered; one refused though the prompt has had the card for its share since the last pass there counts as kept back.
    // By this card's own sums and not by busy_ms, which the scheduler goes by, and without the newest hold, since its times may end one submission back.
    bool asks(const backend::WavePause& pause, bool& waits) {
        ask = Ask::asked;
        const bool due = pause.due();
        waits = std::exchange(ask, Ask::none) == Ask::waits;
        if (due || !waits) return due;
        ++refused, kept_back += (since_pass_ms - last_ms) * share > std::accumulate(pass_ms.begin(), pass_ms.end(), 0.0) * (1 - share);
        return false;
    }
    // Stands while a reply's next pass is owed and none waits; the 20 s end only a stand whose pass the scheduler never forms, which `unmet` counts.
    bool stand(const backend::WavePause& pause) {
        const Clock::time_point begun = Clock::now();
        for (bool waits = false;;) {
            if (asks(pause, waits)) return true;
            if (waits || unmet || !owed()) return false;
            if (Clock::now() - begun > std::chrono::seconds(20)) return ++unmet, false;
            core::nap(std::chrono::microseconds(500));
        }
    }
    // One stand without the next slice says enough, so the ones after it do not stand.
    void stand_for_next(size_t slice) {
        if (!ahead || rows_come >= prompt_rows || waited_ahead) return;
        const Clock::time_point begun = Clock::now();
        while (ahead->last_steps <= slice) {
            if (Clock::now() - begun > std::chrono::seconds(20)) return void(++waited_ahead);
            core::nap(std::chrono::microseconds(500));
        }
        ++met_ahead;
    }
    // What the count found wrong on this card, or that it reached nothing.
    bool miscounts() const { return unmet || kept_back || !let_in; }
    std::string counted() const {
        return std::to_string(let_in) + " passes let in, " + std::to_string(refused) + " asks of a waiting one refused, " + std::to_string(kept_back) + " of them past its share, and " + std::to_string(unmet) + " steps no pass came to";
    }
    // Whether a pass waits for the card and may go in, asked for as long as a loaded machine may need to form one.
    // The prompt holds the card meanwhile as in a longer layer, and at an equal share a waiting pass is owed the card once that and the prompt's steps before it come to the last pass's time.
    bool comes(const backend::WavePause& pause) {
        const Clock::time_point begun = Clock::now();
        last_ms = 0;   // the step just held counts whole at the first ask
        for (bool waits = false;;) {
            if (asks(pause, waits)) return true;
            if (Clock::now() - begun > std::chrono::seconds(20)) return false;
            hold(1, true);
        }
    }
    uint64_t wave() {
        hold(1);
        submit();
        return ++waves;
    }
    size_t decode_columns() const override { return columns; }
    backend::Ticket submit() override {
        stands += asking;
        const backend::Ticket t = LinkedCache::submit();
        held_ms[t % held_ms.size()] = charged;
        return t;
    }
    void wait(backend::Ticket t) noexcept override {
        stands += asking;
        LinkedCache::wait(t);
    }
    double busy_ms(backend::Ticket a, backend::Ticket b) override {
        if (ask == Ask::asked) ask = Ask::waits;
        return reply_ms ? held_ms[b % held_ms.size()] - held_ms[a % held_ms.size()] : LinkedCache::busy_ms(a, b);
    }
    void run_waves(const backend::MoeStep& m) {
        const auto due = [&] {
            ++asked, asking = true;
            const bool first = m.pause && (owed ? stand(*m.pause) : m.pause->due());
            asking = false;
            return first;
        };
        const auto pause = [&] {
            ++let_in;
            return (m.pause->run() * m.k + backend::ExpertRing::kHalf - 1) / backend::ExpertRing::kHalf;
        };
        backend::ExpertRing::run(plan, [&](bool, bool) { return wave(); }, [](uint64_t) {}, [](size_t, bool) {}, [] {}, due, pause);
    }
    void begin_stage() {
        if (meets.exchange(false)) meeting = true, own_ms = other_ms = longest_ms = stood_ms = 0, prompt_stages = refused = kept_back = stood_first = stood_for = 0;
        ended = 0, since_ms = 0, met = shorts, ++prompt_stages;
    }
    // A prompt's stage begins at its first mixer op, so a pass let in before its first feed-forward step is one of that stage.
    void norm_rope_partial(backend::Slice dst, backend::CSlice src, size_t rows, size_t stride, size_t head_stride, size_t heads, size_t head_dim, size_t rope_dim, backend::CSlice w, float eps,
                           backend::CSlice cos, backend::CSlice sin, const uint32_t* pos, const backend::RopeForm& form, backend::RopeStreams streams = {}) override {
        if (reply_ms && layers && ended == layers && rows > short_rows) begin_stage();
        LinkedCache::norm_rope_partial(dst, src, rows, stride, head_stride, heads, head_dim, rope_dim, w, eps, cos, sin, pos, form, streams);
    }
    void moe_step(const backend::MoeStep& m, backend::Slice h, backend::Slice y, size_t nin, size_t rows, backend::RowRuns runs, backend::Dtype dtype) override {
        const Clock::time_point begun = Clock::now();
        const bool part = m.held != backend::HeldStep::none;
        if (part || rows > short_rows) {
            ++(part ? held_steps : chunk_steps);
            if (part && on_held) on_held();
            if (beside) beside_steps = beside->held_steps.load();
            if (part && slice_layers && slice_ended % slice_layers == 0) rows_come += rows;   // by the slice's first layer here, which every row runs
            const bool slice_ends = m.held == backend::HeldStep::last && slice_layers && ++slice_ended % slice_layers == 0;
            if (slice_ends) ++last_steps;
            if (!reply_ms) std::this_thread::sleep_for(std::chrono::milliseconds(step_ms));
            if (slice_ends) stand_for_next(last_steps);
        }
        if (part && held_steps == lets_at) lets = true;
        if (m.pause && lets.exchange(false) && comes(*m.pause)) m.pause->run(), ++let_in;
        if (reply_ms && (part || (!plan.waves && rows > short_rows))) {
            if (ended == layers) begin_stage();
            if (plan.waves) run_waves(m);
            else hold(step_ms);
            const bool layer = !part || m.held == backend::HeldStep::last;
            ended += layer;
            if (owed && part && m.pause && !plan.waves && stand(*m.pause)) m.pause->run(), ++let_in;
            if (meeting && layer && ended + 1 == layers && shorts == met) ++(!m.pause || !comes(*m.pause) ? unmet : prompt_stages == 1 ? stood_first : stood_for);
        } else if (reply_ms) {
            const double took = charge(reply_ms);
            ++shorts, since_ms += took, since_pass_ms = 0, pass_ms.push_back(took);
            if (pass_ms.size() > layers) pass_ms.pop_front();
        }
        LinkedCache::moe_step(m, h, y, nin, rows, runs, dtype);
        if (fault()) {
            float* const v = const_cast<float*>((const float*)y.buffer->host_ptr()) + y.offset;
            for (size_t i = 0; i < nin * rows; ++i) v[i] = -v[i];
        }
        if (!log) return;
        const std::lock_guard<std::mutex> own(log->m);
        log->ran.push_back({this, part, rows, begun, Clock::now()});
    }
};

// A tier device whose one-row feed-forward steps take 10 ms each, counted with those that ran while another card's did, and the thread that recorded its first.
struct SlowReply : LinkedCache {
    struct Count {
        std::atomic<size_t> busy{0}, steps{0}, beside{0};
    };
    Count* count = nullptr;
    std::thread::id first;
    void moe_step(const backend::MoeStep& m, backend::Slice h, backend::Slice y, size_t nin, size_t rows, backend::RowRuns runs, backend::Dtype dtype) override {
        if (count && rows == 1 && m.held == backend::HeldStep::none) {
            if (first == std::thread::id()) first = std::this_thread::get_id();
            const bool before = count->busy++ > 0;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            count->beside += before || count->busy > 1;
            ++count->steps;
            --count->busy;
        }
        LinkedCache::moe_step(m, h, y, nin, rows, runs, dtype);
    }
};

// Two replies over two cards with slots for half of each layer's experts: while one's pass is on the second card the other's runs on the first, and each is its reply alone (docs/TESTS.md, arch-deepseek4).
void replies_beside(const std::string& path) {
    gguf::GGUFModel file = gguf::read_gguf(path);
    gguf::map_payload(file);
    const infer::ModelWeights w = infer::gguf_weights(file);
    const bpe::Tokenizer tok(file);
    const uint32_t V = uint32_t(golden["vocab_size"]);
    const size_t L = golden["n_layers"], X = golden["n_routed_experts"];
    size_t expert_bytes = 0;
    for (const auto& t : w.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / X;
    SlowReply::Count count;
    bool inline_first = false;
    const auto run = [&](const std::vector<Req>& reqs) {
        std::vector<backend::BackendPtr> devices;
        std::vector<std::shared_ptr<SlowReply>> cards;
        infer::PlacementRequest request;
        for (size_t i = 0; i < 2; ++i) {
            auto card = std::make_shared<SlowReply>();
            card->room = size_t(1) << 30, card->per_row = card->room / infer::kHeldShare / 64, card->count = &count;
            devices.push_back(card);
            cards.push_back(card);
            request.names.push_back(std::string(1, char('a' + i)));
            request.shares.push_back(1);
        }
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        options.kv_k = options.kv_v = backend::KVType::f32;
        options.kv_tokens = 256;
        options.state_slots = request.decode_rows = 2;
        request.ubatch = 16;
        request.cpu_moe = -1;
        request.expert_cache = L * (X / 2) * expert_bytes;
        request.slots = 3;
        infer::PlacedModel placed = infer::place_model(w, devices, request, options);
        placed.model->fill_homes(placed.model->home_stacks());
        require(placed.model->stage_count() == 2 && placed.model->holds_rows(), "two cards with slots for half the experts are not two stages whose first has a thread");
        count.steps = count.beside = 0;
        std::thread::id scheduler;
        std::vector<Reply> out = replies(*placed.model, tok, reqs, 3, nullptr, 0, nullptr, &scheduler);
        inline_first = cards[0]->first == scheduler;
        return out;
    };
    const std::vector<Req> reqs{{prompt_of(3, 4, V), 12}, {prompt_of(9, 5, V), 12}};
    const auto start = std::chrono::steady_clock::now();
    const std::vector<Reply> both = run(reqs);
    const std::string said = std::to_string(count.beside) + " of " + std::to_string(count.steps) + " slow steps of two replies on two cards ran beside the other card's, both replies in " +
                             std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()) + " s";
    const size_t steps = count.steps, beside = count.beside;
    require(inline_first, "the first reply's pass, alone in flight, left the scheduler's thread at the first stage, where no pass forms behind it");
    for (size_t i = 0; i < reqs.size(); ++i) same(run({reqs[i]})[0], both[i], "reply " + std::to_string(i) + " of two on two cards");
    require(steps > 0 && beside * 2 > steps, said + ": their passes ran one after the other");
    std::cout << "arch-deepseek4: " << said << "\n";
}

// The tokens a retired pass gave the requests with prompts of at most `longest` rows, taken off what they have `left` to come.
void take_given(const server::Scheduler::Retired& t, size_t longest, std::atomic<size_t>& left) {
    for (size_t e = 0; e < t.requests.size(); ++e) {
        const size_t prompt = t.requests[e]->prompt_tokens();
        if (left && prompt <= longest && t.from[e] + t.rows[e] >= prompt) --left;
    }
}

// Short prompts sent while a held prompt nobody replies beside is at any of two or four stages are read before it and go between two of its groups, and every reply is its reply alone.
// Their lengths meet the joiner's width, a ubatch, and pass it by one; a second joiner comes while the first replies, and either side is cancelled (docs/TESTS.md, arch-deepseek4).
void joiner_beside_held(const std::string& path) {
    gguf::GGUFModel file = gguf::read_gguf(path);
    gguf::map_payload(file);
    // The context every case has, and the longer one of a case whose prompts need it.
    const size_t usual = 1024, wide = 3072;
    const auto weights = [&](size_t context) {
        put(file, P + "context_length", scalar(gguf::V_UINT32, (uint32_t)context));
        return infer::gguf_weights(file);
    };
    const infer::ModelWeights w = weights(usual), longer_w = weights(wide);
    const bpe::Tokenizer tok(file);
    const uint32_t V = uint32_t(golden["vocab_size"]);
    const size_t L = golden["n_layers"], X = golden["n_routed_experts"], ubatch = 16, seqs = 4, passes = 3;
    size_t expert_bytes = 0;
    for (const auto& t : w.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / X;
    std::vector<std::shared_ptr<SlowHeld>> cards;
    const auto made = [&](size_t room = size_t(1) << 30, size_t ubatch = 16, size_t slots = 3, size_t stages = 2, size_t checkpoints = 0, size_t requests = 4, size_t drafts = 0, size_t held = 4, bool longer = false) {
        cards.clear();
        std::vector<backend::BackendPtr> devices;
        infer::PlacementRequest request;
        for (size_t i = 0; i < stages; ++i) {
            cards.push_back(std::make_shared<SlowHeld>());
            cards.back()->room = room;
            cards.back()->per_row = cards.back()->room / infer::kHeldShare / (held * ubatch);
            cards.back()->short_rows = ubatch;
            devices.push_back(cards.back());
            request.names.push_back(std::string(1, char('a' + i)));
            request.shares.push_back(1);
        }
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        options.kv_k = options.kv_v = backend::KVType::f32;
        options.kv_tokens = longer ? wide : 2048;
        options.state_slots = requests;
        options.checkpoint_slots = checkpoints;
        request.ubatch = (int)ubatch;
        request.cpu_moe = -1;
        request.expert_cache = L * (X / 2) * expert_bytes;
        request.slots = slots;
        request.decode_rows = requests;
        if (drafts) request.draft_rows = server::Scheduler::draft_rows(requests, drafts), options.mark_rows = drafts + 1, options.mark_slots = server::draft_marks(requests, infer::spec::kVerifyRows);
        // As a server loads a model (load_shaped), so the fed passes' rule has draws of the device to go by.
        options.argmax_rows = slots * requests;
        infer::PlacedModel placed = infer::place_model(longer ? longer_w : w, devices, request, options);
        placed.model->fill_homes(placed.model->home_stacks());
        return placed;
    };
    const Req longer{prompt_of(3, 256, V), 4};
    enum class Drop { none, joiner, held };
    struct Case {
        const char* name;
        std::vector<size_t> joiners;   // prompt lengths, the second sent at the first's first token
        size_t stage;                  // the stage the held prompt is at when the first is sent
        Drop drop;
        size_t stages = 2;
    };
    const std::vector<Case> cases{{"a 4-token joiner", {4}, 0, Drop::none}, {"a joiner of the width", {ubatch}, 0, Drop::none}, {"a joiner one past the width", {ubatch + 1}, 0, Drop::none},
                                  {"a joiner at the held prompt's second stage", {5}, 1, Drop::none}, {"a joiner at the third of four stages", {5}, 2, Drop::none, 4},
                                  {"a joiner at the last of four stages", {5}, 3, Drop::none, 4}, {"a second joiner while the first replies", {5, 7}, 0, Drop::none},
                                  {"a joiner cancelled while its pass waits for a step", {6}, 0, Drop::joiner}, {"a held prompt cancelled while a joiner waits for its step", {6}, 0, Drop::held}};
    const auto params = [](const Req& r) {
        server::SampleParams p = params_of(r);
        p.ignore_eos = true;
        return p;
    };
    // What a request replies with nothing beside it; the cards' planted time changes no bits, so it takes none.
    const auto alone = [&](const Req& r) {
        infer::PlacedModel placed = made();
        for (const auto& d : cards) d->step_ms = 0;
        return replies(*placed.model, tok, {r}, passes)[0];
    };
    if (held_case(1)) {
        // A short prompt whose history comes back from host memory, let in between two waves of a held step: the stage's thread stands in that step as the restore is queued to it, so the pass is right only where the restore runs first.
        const std::string what = "a joiner let in between two waves, its history restored from host memory";
        const size_t kept = 256;   // the first prompt's whole blocks, where its state is kept
        const Req first{prompt_of(11, 260, V), 4}, held{prompt_of(3, 256, V), 4};
        infer::PlacedModel placed = made(size_t(1) << 30, ubatch, 3, 2, 2);
        for (const auto& d : cards) d->step_ms = 0;
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, seqs, 64, passes, false, size_t(1) << 30, nullptr, 0, false);
        server::Scheduler& sched = *on_heap;
        std::thread runner([&] { sched.run(); });
        Req late{first.prompt, 12};
        Reply got;
        size_t reused = 0;
        server::Scheduler::Stats stats;
        try {
            for (const auto& token : collect(*sched.submit(first.prompt, params(first)))) late.prompt.push_back(token.id);
            for (const uint32_t id : prompt_of(6, 5, V)) late.prompt.push_back(id);
            // The pool holds 2048 tokens, so these leave the first conversation in host memory alone.
            for (uint32_t i = 0; i < 6; ++i) collect(*sched.submit(prompt_of(20 + i, 300, V), params(first)));
            cards[0]->held_steps = 0, cards[0]->lets = true;
            const auto beside = sched.submit(held.prompt, params(held));
            within_a_minute([&] { return cards[0]->held_steps > 0; }, what + ": the held prompt never came to stage 0");
            const auto joiner = sched.submit(late.prompt, params(late));
            got = collect(*joiner);
            reused = joiner->reused();
            collect(*beside);
            stats = sched.stats();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        std::cout << "arch-deepseek4: " << what << ": " << reused << " tokens reused, " << stats.host_hits << " promotion, " << cards[0]->let_in << " pass let in\n";
        require(cards[0]->let_in == 1 && stats.host_hits == 1 && reused == kept, what + ": " + std::to_string(stats.host_hits) + " promotions, " + std::to_string(reused) + " tokens reused and " + std::to_string(cards[0]->let_in) + " passes let in");
        same(alone(late), got, what);
        ++checks;
    }
    const Reply long_alone = alone(longer);
    std::string failed;
    if (held_case(1)) for (const Case& c : cases) {
        const std::string what = std::string("beside a held prompt, ") + c.name;
        std::vector<Req> late;
        std::vector<Reply> want;
        for (size_t n : c.joiners) {
            late.push_back({prompt_of(uint32_t(9 + n), n, V), 12});
            want.push_back(alone(late.back()));
        }
        infer::PlacedModel placed = made(size_t(1) << 30, ubatch, c.stages > 2 ? c.stages : 3, c.stages);
        // A later stage of four has a layer or two, so its steps last longer for a joiner to come through the stages before it.
        if (c.stages > 2)
            for (const auto& d : cards) d->step_ms = 80;
        require(placed.model->prefill_batch() >= longer.prompt.size(), "the long prompt is one held pass");
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, seqs, 64, std::max(passes, c.stages), false, 0, nullptr, 0, false);
        server::Scheduler& sched = *on_heap;
        // Passes retired as each prompt was read, the held prompt's steps on the second stage by then, and the passes that held a row the first joiner generated, counted on the scheduler's thread and read once it has ended.
        size_t retired = 0;
        std::map<size_t, size_t> read, second;
        std::set<size_t> replied;
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            ++retired;
            for (size_t e = 0; e < t.requests.size(); ++e) {
                const size_t prompt = t.requests[e]->prompt_tokens();
                if (t.from[e] < prompt && t.from[e] + t.rows[e] == prompt) read[prompt] = retired, second[prompt] = cards[1]->held_steps;
                if (prompt == c.joiners[0] && t.from[e] >= prompt) replied.insert(retired);
            }
        };
        std::thread runner([&] { sched.run(); });
        std::vector<Reply> got;
        Reply long_got;
        server::Scheduler::Stats stats;
        try {
            const auto first = sched.submit(longer.prompt, params(longer));
            within_a_minute([&] { return cards[c.stage]->held_steps > 0; }, what + ": the held prompt never came to stage " + std::to_string(c.stage));
            std::vector<std::shared_ptr<server::Request>> joined;
            for (const Req& r : late) {
                if (!joined.empty()) {
                    server::Request::Token t;
                    require(joined[0]->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id, what + ": the first joiner gave no token");
                    got.push_back({t});
                }
                joined.push_back(sched.submit(r.prompt, params(r)));
            }
            // Two passes in flight are the held one and the joiner's, posted to the held one's thread, which takes it after the step it runs.
            if (c.drop != Drop::none) within_a_minute([&] { return sched.stats().in_flight == 2; }, what + ": the joiner's pass never formed");
            if (c.drop == Drop::joiner) joined[0]->cancel();
            if (c.drop == Drop::held) first->cancel();
            got.resize(joined.size());
            for (size_t i = 0; i < joined.size(); ++i) {
                const Reply rest = collect(*joined[i]);
                got[i].insert(got[i].end(), rest.begin(), rest.end());
            }
            long_got = collect(*first);
            stats = sched.stats();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        if (c.drop != Drop::held) same(long_alone, long_got, what + ", the held prompt's reply");
        if (c.drop == Drop::joiner) continue;
        for (size_t i = 0; i < late.size(); ++i) same(want[i], got[i], what + ", joiner " + std::to_string(i));
        if (c.drop == Drop::held) continue;
        // Every case is run before the check fails, so one run names each case the scheduler leaves waiting.
        for (size_t n : c.joiners) {
            if (!c.stage && second[n]) failed += "\n  " + what + ": its " + std::to_string(n) + " tokens are read after the held prompt left its first stage";
            if (read[n] >= read[longer.prompt.size()]) failed += "\n  " + what + ": its " + std::to_string(n) + " tokens are read at pass " + std::to_string(read[n]) + ", the held prompt at pass " + std::to_string(read[longer.prompt.size()]);
        }
        if (!stats.urgent_taken) failed += "\n  " + what + ": no pass went between two groups of the held one";
        if (c.joiners.size() > 1) {
            // The first joiner's reply goes on until the second is read, and from there until the held prompt is, read in that order.
            const auto replies_in = [&](size_t from, size_t to) { return std::distance(replied.upper_bound(from), replied.upper_bound(to)); };
            const size_t a = read[c.joiners[0]], b = read[c.joiners[1]], h = read[longer.prompt.size()];
            if (!(a < b && b < h) || replies_in(a, b) < 1 || replies_in(b, h - 1) < 1) failed += "\n  " + what + ": the first joiner's reply stops while the second is read, or after it";
        }
        ++checks;
    }
    // A held pass of several steps a layer has whole layers to go: a question sent at a third of its steps is read before it ends, one sent near its end, which would end after it, is not.
    if (held_case(1)) {
        const auto held_run = [&](size_t rows, size_t at) {
            const std::string what = "beside a held prompt of several steps a layer, a prompt of " + std::to_string(rows) + " rows sent at step " + std::to_string(at);
            const Req late{prompt_of(9, std::max<size_t>(rows, 1), V), 4};
            const Reply want = alone(late);
            infer::PlacedModel placed = made(size_t(1) << 30, ubatch, 2, 1);
            const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, seqs, 64, 0, false, 0, nullptr, 0, false);
            server::Scheduler& sched = *on_heap;
            size_t retired = 0;
            std::map<size_t, size_t> read;
            sched.on_retire = [&](const server::Scheduler::Retired& t) {
                ++retired;
                for (size_t e = 0; e < t.requests.size(); ++e) {
                    const size_t prompt = t.requests[e]->prompt_tokens();
                    if (t.from[e] < prompt && t.from[e] + t.rows[e] == prompt) read[prompt] = retired;
                }
            };
            std::thread runner([&] { sched.run(); });
            size_t steps = 0;
            try {
                const auto first = sched.submit(longer.prompt, params(longer));
                std::shared_ptr<server::Request> second;
                if (at) {
                    within_a_minute([&] { return cards[0]->held_steps >= at; }, what + ": the held prompt never came there");
                    second = sched.submit(late.prompt, params(late));
                }
                same(long_alone, collect(*first), what + ", the held prompt's reply");
                steps = cards[0]->held_steps;
                if (second) same(want, collect(*second), what);
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
            if (at) std::cout << "arch-deepseek4: " << what << " is read at pass " << read[rows] << ", the held one at pass " << read[longer.prompt.size()] << "\n";
            return std::pair<size_t, bool>{steps, read[rows] && read[rows] < read[longer.prompt.size()]};
        };
        const size_t steps = held_run(0, 0).first;
        require(steps >= 3 * L, "a held prompt takes " + std::to_string(steps) + " steps over " + std::to_string(L) + " layers, not several a layer");
        if (!held_run(ubatch + 4, steps / 3).second) failed += "\n  a question sent at a third of a held prompt of several steps a layer waits for its end";
        if (held_run(2 * ubatch, steps - steps / 8).second) failed += "\n  a prompt sent in a held one's last layer is read beside it";
        checks += 2;
    }
    if (held_case(1)) {
        // A chunk of a prompt too long to join, at the first stage once the held one has left it, is paced for the reply beside it but takes no prompt rows, so a joiner sent then forms no pass until that stage is free.
        // The devices' room, the most in units of 64 KiB, leaves a joiner 16 of a ubatch's 64 rows beside a held pass of 192.
        const std::string what = "a joiner sent while another prompt's chunk is at the first stage";
        const Req held{prompt_of(3, 192, V), 4}, replying{prompt_of(5, 5, V), 48}, chunk{prompt_of(7, 40, V), 4}, late{prompt_of(9, 6, V), 4};
        const std::vector<const Req*> reqs{&held, &replying, &chunk, &late};
        const auto narrow = [&](size_t room) {
            const std::string plan = made(room, 64, 4).plan;
            return plan.find("up to 192 rows, a step") != std::string::npos && plan.find("a short prompt reads up to 16 rows a pass") != std::string::npos;
        };
        size_t room = 13 << 19;
        while (room > size_t(4) << 20 && !narrow(room)) room -= 64 << 10;
        require(narrow(room), what + ": no room holds a pass of 192 rows and a joiner's 16");
        std::vector<Reply> want, got;
        for (const Req* q : reqs) {
            infer::PlacedModel placed = made(room, 64, 4);
            want.push_back(replies(*placed.model, tok, {*q}, 4)[0]);
        }
        infer::PlacedModel placed = made(room, 64, 4);
        for (const auto& d : cards) d->short_rows = 8, d->step_ms = 40;
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, seqs, 64, 4, false, 0, nullptr, 0, false);
        server::Scheduler& sched = *on_heap;
        size_t retired = 0;
        std::map<size_t, size_t> read;
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            ++retired;
            for (size_t e = 0; e < t.requests.size(); ++e) {
                const size_t prompt = t.requests[e]->prompt_tokens();
                if (t.from[e] < prompt && t.from[e] + t.rows[e] == prompt) read[prompt] = retired;
            }
        };
        std::thread runner([&] { sched.run(); });
        size_t chunk_at = 0, turned_away = 0;   // the held prompt's steps on the second stage as the chunk came to the first, and the passes a recording stage refused while it was there
        try {
            std::vector<std::shared_ptr<server::Request>> sent{sched.submit(held.prompt, params(held))};
            within_a_minute([&] { return cards[1]->held_steps > 0; }, what + ": the held prompt never came to stage 1");
            sent.push_back(sched.submit(replying.prompt, params(replying)));
            server::Request::Token t;
            require(sent[1]->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id, what + ": the first joiner gave no token");
            sent.push_back(sched.submit(chunk.prompt, params(chunk)));
            within_a_minute([&] { return cards[0]->chunk_steps > 0; }, what + ": the chunk never came to stage 0");
            chunk_at = cards[1]->held_steps;
            const size_t before = sched.stats().urgent_refused;
            sent.push_back(sched.submit(late.prompt, params(late)));
            within_a_minute([&] { return cards[0]->chunk_steps >= L / 2; }, what + ": the chunk never left stage 0");
            turned_away = sched.stats().urgent_refused - before;
            for (size_t i = 0; i < sent.size(); ++i) {
                got.push_back(i == 1 ? Reply{t} : Reply{});
                const Reply rest = collect(*sent[i]);
                got[i].insert(got[i].end(), rest.begin(), rest.end());
            }
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        for (size_t i = 0; i < reqs.size(); ++i) same(want[i], got[i], what + ", request " + std::to_string(i));
        if (turned_away) failed += "\n  " + what + ": its pass was formed and turned away " + std::to_string(turned_away) + " times";
        if (chunk_at >= cards[1]->held_steps) failed += "\n  " + what + ": that prompt waited for the end of the held one";
        if (read[6] >= read[192]) failed += "\n  " + what + ": it is read at pass " + std::to_string(read[6]) + ", the held prompt at pass " + std::to_string(read[192]);
        ++checks;
    }
    // A prompt of several held slices where the second device's steps take four times the others': a slice that cannot start yet keeps neither a newcomer nor its reply, which go between two steps there and never wait for a slice's stage.
    // Alone, a slice starts on the first device once the second has taken the rows of the one before it, and runs there whole while the second device still runs that one.
    if (held_case(1)) for (const size_t stages : {size_t(2), size_t(4)}) {
        const Req several{prompt_of(3, 720, V), 2}, late{prompt_of(5, 5, V), 40};
        // The devices' room, the most in units of 64 KiB whose held pass leaves the prompt more than three slices.
        size_t room = 13 << 19;
        while (room > size_t(4) << 20 && 3 * made(room, 64, stages + 1, stages).model->prefill_batch() >= several.prompt.size()) room -= 64 << 10;
        std::vector<Reply> want;
        for (const Req* q : {&several, &late}) {
            infer::PlacedModel placed = made(room, 64, stages + 1, stages);
            want.push_back(replies(*placed.model, tok, {*q}, stages + 1)[0]);
        }
        for (const bool alone : {true, false}) {
            const std::string what = "a prompt of several held slices over " + std::to_string(stages) + " devices, " + (alone ? "alone" : "a short one sent beside it");
            infer::PlacedModel placed = made(room, 64, stages + 1, stages);
            require(3 * placed.model->prefill_batch() < several.prompt.size(), what + ": " + std::to_string(placed.model->prefill_batch()) + " held rows");
            for (const auto& d : cards) d->short_rows = 8;
            SlowHeld &first = *cards[0], &slow = *cards[1];
            slow.step_ms = 4 * first.step_ms;
            if (alone && SlowHeld::strict) first.beside = &slow;
            if (alone && !SlowHeld::strict) slow.ahead = &first, slow.prompt_rows = several.prompt.size(), slow.slice_layers = first.slice_layers = L / stages;
            std::atomic<size_t> to_come{0};   // the short prompt's tokens to come, from when it is sent
            if (!alone && !SlowHeld::strict)
                // The short prompt's own pass goes in between two steps and not within one past the first card (Scheduler::apart_to_come), so the cards stand for the passes after its first token.
                for (const auto& d : cards) d->reply_ms = 1, d->layers = d->ended = L / stages, d->owed = [&to_come, all = (size_t)late.cap] { return to_come > 0 && to_come < all; };
            const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, seqs, 64, stages + 1, false, 0, nullptr, 0, false);
            server::Scheduler& sched = *on_heap;
            size_t slices = 0, widest = 0, tokens = 0;   // the scheduler's thread's, read once it has ended
            std::atomic<size_t> last{0};                 // the slow device's steps as the short prompt was sent or its reply's last token came
            sched.on_retire = [&](const server::Scheduler::Retired& t) {
                take_given(t, late.prompt.size(), to_come);
                for (size_t e = 0; e < t.requests.size(); ++e) {
                    if (t.requests[e]->prompt_tokens() == several.prompt.size()) {
                        slices += t.from[e] < several.prompt.size();
                    } else {
                        const size_t now = slow.held_steps + slow.chunk_steps;
                        widest = std::max(widest, now - last), last = now, ++tokens;
                    }
                }
            };
            std::thread runner([&] { sched.run(); });
            std::vector<Reply> got;
            try {
                std::vector<std::shared_ptr<server::Request>> sent{sched.submit(several.prompt, params(several))};
                if (!alone) {
                    within_a_minute([&] { return slow.held_steps > 0; }, what + ": it never came to the second device");
                    last = slow.held_steps.load(), to_come = (size_t)late.cap;
                    sent.push_back(sched.submit(late.prompt, params(late)));
                }
                for (const auto& r : sent) got.push_back(collect(*r));
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
            for (size_t i = 0; i < got.size(); ++i) same(want[i], got[i], what + ", request " + std::to_string(i));
            const size_t steps = slow.held_steps, left = steps - first.beside_steps;
            if (alone && SlowHeld::strict) {
                std::cout << "arch-deepseek4: " << what << ": " << slices << " slices of " << steps << " steps on the slow device, " << left << " of them left as the first device's last begins\n";
                if (left * slices <= steps) failed += "\n  " + what + ": its last slice starts once the slow device has run every slice before it";
            } else if (alone) {
                std::cout << "arch-deepseek4: " << what << ": " << slices << " slices of " << steps << " steps on the slow device, " << slow.met_ahead << " of them with the next one at its last step on the first device before they end\n";
                if (slow.met_ahead + 1 != slices || slow.waited_ahead) failed += "\n  " + what + ": a slice waits on the first device until the slow device has run the one before it";
            } else {
                std::cout << "arch-deepseek4: " << what << ": at most " << widest << " of the slow device's steps before one of its " << tokens << " passes\n";
                for (size_t s = 0; s < stages && !SlowHeld::strict; ++s) {
                    std::cout << "arch-deepseek4: " << what << ", card " << s << ": " << cards[s]->counted() << "\n";
                    if (cards[s]->miscounts()) failed += "\n  " + what + ", card " + std::to_string(s) + ": " + cards[s]->counted();
                }
                if (SlowHeld::strict && widest > 4) failed += "\n  " + what + ": " + std::to_string(widest) + " of the slow device's steps run before one of its passes ends";
            }
            ++checks;
        }
    }
    // A prompt sent beside a running reply is read in the slices it takes alone, each layer's experts read once a slice, and the reply goes on between their steps.
    // The second case's replies miss the objective by themselves, and its prompt is one a pass holds whole, which rides no replies' pass.
    struct Beside {
        size_t stages, prompt, short_rows, tail = 0;  // with a tail the prompt is two full slices and so many rows
    };
    if (held_case(2)) for (const Beside& c : {Beside{2, 720, 8}, Beside{4, 720, 8}, Beside{2, 180, 0}, Beside{2, 0, 8, 7}, Beside{2, 0, 8, 40}, Beside{1, 720, 8}, Beside{1, 208, 0}}) {
        const size_t held = made(13 << 19, 64, c.stages + 1, c.stages).model->prefill_batch(), prompt = c.tail ? 2 * held + c.tail : c.prompt, slices = (prompt + held - 1) / held;
        const std::string what = "a " + std::to_string(prompt) + "-row prompt sent beside a reply over " + std::to_string(c.stages) + " devices";
        // Where each of the reply's own steps takes a card's planted time, it is as long as outlasts the prompt's few passes.
        const Req replying{prompt_of(5, 5, V), c.short_rows ? 400 : 40}, late{prompt_of(3, prompt, V), 2};
        const size_t passes = c.stages > 1 ? c.stages + 1 : 0;   // 0: what a server of one device keeps
        std::vector<Reply> want, got;
        for (const Req* q : {&replying, &late}) {
            infer::PlacedModel placed = made(13 << 19, 64, c.stages + 1, c.stages);
            want.push_back(replies(*placed.model, tok, {*q}, passes)[0]);
        }
        infer::PlacedModel placed = made(13 << 19, 64, c.stages + 1, c.stages);
        if (placed.model->default_passes() != c.stages + 1) failed += "\n  " + what + ": a server keeps " + std::to_string(placed.model->default_passes()) + " passes in flight";
        require(held > 64 && (c.tail || prompt % held > 64), what + ": every slice of it but a tail is past a ubatch, of " + std::to_string(held) + " held rows");
        SlowHeld::Log log;
        std::atomic<size_t> left{(size_t)replying.cap};
        // Once the reply's row rides the tail's pass, which waits behind the held one, none of its own is to come.
        const auto owed = [&] {
            const std::lock_guard<std::mutex> own(log.m);
            return left > 0 && !(c.tail && std::any_of(log.ran.begin(), log.ran.end(), [&](const auto& step) { return !step.held && step.rows == c.tail + 1; }));
        };
        for (const auto& d : cards) {
            d->short_rows = c.short_rows, d->log = &log;
            // Counted, every step has a planned time: the reply's own 1 ms, or a prompt's where it misses the objective.
            if (!SlowHeld::strict) d->short_rows = 8, d->reply_ms = c.short_rows ? 1 : d->step_ms, d->layers = d->ended = L / c.stages, d->owed = owed;
        }
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, seqs, 64, passes, false, 0, nullptr, 0, false);
        server::Scheduler& sched = *on_heap;
        // The scheduler's thread's, read once it has ended: the prompt's passes and the replies' passes while it was read.
        size_t passes_read = 0, beside = 0;
        bool read = false;
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            take_given(t, replying.prompt.size(), left);
            for (size_t e = 0; e < t.requests.size(); ++e) {
                if (t.requests[e]->prompt_tokens() == prompt) {
                    passes_read += t.from[e] < prompt;
                    read = read || t.from[e] + t.rows[e] >= prompt;
                } else if (!read) {
                    beside += cards[0]->held_steps > 0;
                }
            }
        };
        std::thread runner([&] { sched.run(); });
        try {
            const auto first = sched.submit(replying.prompt, params(replying));
            got.resize(2);
            for (size_t i = 0; i < 4; ++i) {
                server::Request::Token t;
                require(first->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id, what + ": the reply gave no token");
                got[0].push_back(t);
            }
            const auto second = sched.submit(late.prompt, params(late));
            got[1] = collect(*second);
            const Reply rest = collect(*first);
            got[0].insert(got[0].end(), rest.begin(), rest.end());
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        same(want[0], got[0], what + ", the reply");
        same(want[1], got[1], what + ", the prompt");
        // The one reply's steps follow each other over the cards, so what its next step's card ran of the prompt from the end of one to the start of the next is what the reply waited for.
        std::sort(log.ran.begin(), log.ran.end(), [](const auto& a, const auto& b) { return a.begun < b.begun; });
        // A tail's own pass, of 3 rows or more here, is the prompt's too; one row more is the tail with the reply's row in it, which waits for nothing.
        const auto prompts = [&](const SlowHeld::Log::Ran& step) { return step.held || (step.rows > 2 && step.rows != c.tail + 1); };
        const auto ms = [](const SlowHeld::Log::Ran& step) { return std::chrono::duration<double, std::milli>(step.ended - step.begun).count(); };
        std::vector<SlowHeld::Log::Ran> own;
        for (const auto& step : log.ran)
            if (!prompts(step)) own.push_back(step);
        // The replies' share is half, so the prompt has a card for as long as the reply's last pass there held it, and two steps more: one runs as the reply comes and one may begin before its pass is posted.
        double waited = 0, bound = 0, rest = 0, widest = 0, most = -std::numeric_limits<double>::infinity();
        for (size_t i = 1; i < own.size(); ++i) {
            double held_for = 0, longest = 0, last = 0, gap = 0;
            for (const auto& step : log.ran)
                if (prompts(step) && step.card == own[i].card && step.ended > own[i - 1].ended && step.begun < own[i].begun) held_for += ms(step), longest = std::max(longest, ms(step));
            size_t left = L / c.stages;   // the steps of a pass on one card
            for (size_t k = i; k-- && left;) {
                if (own[k].card != own[i].card) continue;
                last += ms(own[k]), --left;
                // The share is of the card's whole time, so the pass's other work between two of its steps counts, and as much again before its first and after its last.
                if (!left || !k || (k - 1) / L != k / L || own[k - 1].card != own[k].card) continue;
                const double between = std::chrono::duration<double, std::milli>(own[k].begun - own[k - 1].ended).count();
                last += between, gap = std::max(gap, between);
            }
            last += 2 * gap;
            if (longest && held_for - last - 2 * longest > most) most = held_for - last - 2 * longest, waited = held_for, bound = last + 2 * longest, rest = last, widest = gap;
        }
        std::cout << "arch-deepseek4: " << what << ": read in " << passes_read << " passes of " << slices << " slices, " << beside << " replies' passes meanwhile, its steps held a card " << waited << " ms before one of the reply's, of " << bound << " allowed, " << rest << " of them its last pass, with twice its widest gap of " << widest << "\n";
        if (passes_read > slices) failed += "\n  " + what + ": it is read in " + std::to_string(passes_read) + " passes, " + std::to_string(slices) + " alone";
        for (size_t s = 0; s < c.stages && !SlowHeld::strict; ++s) {
            std::cout << "arch-deepseek4: " << what << ", card " << s << ": " << cards[s]->counted() << "\n";
            if (cards[s]->miscounts()) failed += "\n  " + what + ", card " + std::to_string(s) + ": " + cards[s]->counted();
        }
        if (beside < c.stages || (SlowHeld::strict && most > 0)) failed += "\n  " + what + ": " + std::to_string(beside) + " replies' passes meanwhile, and its steps held a card " + std::to_string(waited) + " ms before one of the reply's, over " + std::to_string(bound);
        ++checks;
    }
    if (held_case(2)) {
        // The same model on one device as a server without an observer runs it: the device draws the ids, and the second slot holds no fed pass, since the model's states are ones no fed pass can undo.
        const std::string what = "a prompt beside a reply on one device that draws their ids";
        const std::vector<Req> asks{{prompt_of(5, 5, V), 200}, {prompt_of(3, 720, V), 2}};
        std::vector<Reply> want, got;
        for (const Req& q : asks) want.push_back(replies(*made(13 << 19, 64, 2, 1).model, tok, {q}, 0)[0]);
        infer::PlacedModel placed = made(13 << 19, 64, 2, 1);
        require(placed.model->lets_in() && !placed.model->feeds(), what + ": the model must let a pass into a held prompt and take no fed pass");
        for (const auto& d : cards) d->short_rows = 8;
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, seqs, 64, 0, false, 0, nullptr, 0, false);
        server::Scheduler& sched = *on_heap;
        std::thread runner([&] { sched.run(); });
        try {
            std::vector<std::shared_ptr<server::Request>> sent;
            for (const Req& q : asks) sent.push_back(sched.submit(q.prompt, plain_params_of(q)));
            for (const auto& r : sent) got.push_back(drain(*r));
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        const server::Scheduler::Stats stats = sched.stats();
        require(stats.argmax_ids && !stats.fed, what + ": " + std::to_string(stats.argmax_ids) + " ids drawn on the device and " + std::to_string(stats.fed) + " fed passes");
        for (size_t i = 0; i < asks.size(); ++i) same_ids(want[i], got[i], what + ", request " + std::to_string(i));
    }
    // A server whose replies verify drafts reads a prompt whole beside them too, as without drafts, and their verifies go in between its steps; with one pass in flight a prompt that shares a verify's pass stays within the ubatch.
    // Where a draft is longer than the ubatch, a pass verifies as much of it as the ubatch holds, and with one pass in flight the prompt is still read while the reply runs, at no cost in drafts where they leave it room.
    struct Verifies {
        size_t stages, passes, ubatch, drafts;
        size_t room = 13 << 19;
    };
    if (held_case(2)) for (const auto& [stages, passes, ubatch, drafts, room] : {Verifies{1, 0, 64, 3}, Verifies{2, 3, 64, 3}, Verifies{1, 1, 64, 3}, Verifies{1, 0, 16, 31, 13 << 20}, Verifies{1, 1, 16, 31, 13 << 20}}) {
        const std::string what = "a prompt beside a reply that verifies " + std::to_string(drafts) + " drafts over " + std::to_string(stages) + " devices at " + (passes ? std::to_string(passes) : "its own") + " passes in flight and a ubatch of " + std::to_string(ubatch);
        const std::vector<Req> asks{{prompt_of(5, 5, V), passes == 1 ? 400 : 200}, {prompt_of(3, drafts < ubatch ? 720 : 360, V), 2}};
        std::vector<Reply> want, got(asks.size());
        for (const Req& q : asks) {
            infer::PlacedModel lone = made(room, ubatch, stages + 1, stages);
            for (const auto& d : cards) d->step_ms = 0;
            want.push_back(replies(*lone.model, tok, {q}, stages > 1 ? passes : 0)[0]);
        }
        infer::PlacedModel placed = made(room, ubatch, passes ? passes : stages + 1, stages, 0, 4, drafts);
        const size_t held = placed.model->prefill_batch(), slices = (asks[1].prompt.size() + held - 1) / held;
        if (!placed.model->holds_rows() || (!passes && placed.model->default_passes() != 2)) {
            failed += "\n  " + what + ": its prompts are not held";
            continue;
        }
        for (const auto& d : cards) d->short_rows = std::max<size_t>(8, drafts + 1);
        Replies proposer;
        proposer.reqs = &asks, proposer.replies = &want, proposer.vocab = V;
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, seqs, 64, passes, false, 0, &proposer, drafts, false);
        server::Scheduler& sched = *on_heap;
        // One pass in flight shares the device by price, so there the passes' times are given.
        if (passes == 1) sched.stage_ms = [](size_t, const server::PassWork& w) { return (w.decode_rows ? 20.0 : 0.0) + (w.chunks.empty() ? 0.0 : 20.0); };
        // The prompt's passes, the verifies that retired before its last, the most rows of a verify, the prompt's passes that took a reply's row without drafts, and the reply's passes after its last.
        size_t read = 0, beside = 0, widest = 0, bare = 0, after = 0;
        bool done = false;
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            const bool was = done;
            for (size_t e = 0; e < t.requests.size(); ++e) {
                if (t.requests[e]->prompt_tokens() != asks[1].prompt.size()) after += was, bare += !was && t.requests.size() > 1 && t.rows[e] == 1;
                if (t.requests[e]->prompt_tokens() == asks[1].prompt.size()) read += t.from[e] < asks[1].prompt.size(), done = done || t.from[e] + t.rows[e] >= asks[1].prompt.size();
                else if (!done && t.rows[e] > 1) beside += passes == 1 || cards[0]->held_steps > 0;
                if (t.every[e]) widest = std::max(widest, t.rows[e]);
            }
        };
        std::thread runner([&] { sched.run(); });
        try {
            const auto first = sched.submit(asks[0].prompt, params(asks[0]));
            server::Request::Token t;
            require(first->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id, what + ": the reply gave no token");
            got[0].push_back(t);
            got[1] = collect(*sched.submit(asks[1].prompt, params(asks[1])));
            const Reply rest = collect(*first);
            got[0].insert(got[0].end(), rest.begin(), rest.end());
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        for (size_t i = 0; i < asks.size(); ++i) same(want[i], got[i], what + ", request " + std::to_string(i));
        std::cout << "arch-deepseek4: " << what << ": read in " << read << " passes of " << slices << " slices, " << beside << " verifies meanwhile, " << bare << " passes with the reply's row alone and " << after << " passes of the reply after it\n";
        if (widest != std::min(drafts + 1, ubatch)) failed += "\n  " + what + ": its widest verify had " + std::to_string(widest) + " rows";
        if (passes != 1 && (read > slices || !beside)) failed += "\n  " + what + ": it is read in " + std::to_string(read) + " passes, not " + std::to_string(slices) + ", with " + std::to_string(beside) + " verifies meanwhile";
        if (passes == 1 && (!beside || !after || (bare && drafts + 1 < ubatch / 2)))
            failed += "\n  " + what + ": it is read in " + std::to_string(read) + " passes with " + std::to_string(beside) + " verifies meanwhile, " + std::to_string(bare) + " passes with the reply's row alone and " + std::to_string(after) + " passes of the reply after it";
        ++checks;
    }
    // A paused reply is read again beside one that verifies drafts with one pass in flight, in the rows the verifies leave of the ubatch, however many rows a held prompt takes a pass.
    if (held_case(3)) {
        const std::string what = "a paused reply beside one that verifies drafts";
        const std::vector<Req> asks{{prompt_of(5, 5, V)}, {prompt_of(3, 500, V), 500}, {prompt_of(9, 6, V)}};
        const auto fresh = [&](size_t drafts) { return made(size_t(13) << 23, 16, 1, 1, 0, 4, drafts, 64); };
        const std::vector<Reply> want{replies(*fresh(0).model, tok, {{asks[0].prompt, int(1024 - asks[0].prompt.size())}}, 1)[0], replies(*fresh(0).model, tok, {{asks[2].prompt, 600}}, 1)[0]};
        infer::PlacedModel placed = fresh(3);
        const size_t held = placed.model->prefill_batch();
        for (const auto& d : cards) d->short_rows = 8;
        const std::vector<Req> drafted{asks[0]};
        Replies proposer;
        proposer.reqs = &drafted, proposer.replies = &want, proposer.vocab = V;
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, seqs, 64, 1, false, 0, &proposer, 3, false);
        server::Scheduler& sched = *on_heap;
        sched.stage_ms = [](size_t, const server::PassWork& w) { return (w.decode_rows ? 20.0 : 0.0) + (w.chunks.empty() ? 0.0 : 20.0); };
        // The paused reply's longest history, its rows read again and the passes that took them, the other's verifies meanwhile, and its passes once the paused one had its history again.
        size_t longest = 0, again = 0, took = 0, verifies = 0, after = 0;
        bool whole = false;
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            for (size_t e = 0; e < t.requests.size(); ++e) {
                const size_t to = t.from[e] + t.rows[e], prompt = t.requests[e]->prompt_tokens();
                if (prompt == asks[2].prompt.size()) {
                    if (t.from[e] < longest) again += t.rows[e], ++took, whole = to >= longest;
                    longest = std::max(longest, to);
                } else if (prompt == asks[0].prompt.size()) {
                    verifies += again && !whole && t.rows[e] > 1, after += whole;
                }
            }
        };
        std::vector<Reply> got(2);
        std::thread runner([&] { sched.run(); });
        try {
            const auto verifier = sched.submit(asks[0].prompt, params(asks[0]));
            server::Request::Token t;
            require(verifier->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id, what + ": the reply gave no token");
            got[0].push_back(t);
            const auto large = sched.submit(asks[1].prompt, params(asks[1])), paused = sched.submit(asks[2].prompt, params(asks[2]));
            while (!sched.stats().pauses && large->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id) {}
            large->cancel();
            const Reply rest = collect(*verifier);
            got[0].insert(got[0].end(), rest.begin(), rest.end());
            while (paused->next(t, server::Request::Clock::now()) == server::Request::Next::id) got[1].push_back(t);
            paused->cancel();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        same(want[0], got[0], what + ", the one that verifies");
        same(want[1], got[1], what + ", the paused one", true);
        const std::string said = what + ", with " + std::to_string(held) + " held rows a pass: " + std::to_string(again) + " rows read again in " + std::to_string(took) + " passes beside " + std::to_string(verifies) +
                                 " verifies, and " + std::to_string(after) + " passes of the other after them, of " + std::to_string(sched.stats().pauses) + " pauses";
        std::cout << "arch-deepseek4: " << said << "\n";
        if (!again || !after || took > again / 4) failed += "\n  " + said;
        ++checks;
    }
    // Replies' passes that always wait beside a held prompt, one a reply so that several do: they get in between its waves, or its rounds where a round is one wave, and keep it no longer than their share of each card.
    // Alone, the same prompt's thread is never held between two waves, neither to submit nor to wait.
    struct Waves {
        size_t stages;
        backend::ExpertRing::Plan plan;
    };
    if (held_case(3)) for (const auto& [stages, plan] : {Waves{2, {2, 6}}, Waves{2, {12, 1}}, Waves{1, {2, 6}}}) {
        const std::string what = "a held prompt of " + std::to_string(plan.rounds) + " rounds of " + std::to_string(plan.waves) + " waves a step over " + std::to_string(stages) + (stages > 1 ? " devices" : " device");
        const size_t in_flight = stages > 1 ? 6 : 2, reply_ms = 4, prompt = 720;
        const auto placed_as = [&] {
            infer::PlacedModel placed = made(13 << 19, 64, in_flight, stages);
            for (const auto& d : cards) d->short_rows = 64, d->step_ms = 0, d->plan = plan, d->reply_ms = reply_ms, d->columns = 1, d->layers = d->ended = L / stages;
            return placed;
        };
        const Req late{prompt_of(3, prompt, V), 2};
        std::vector<Req> asks;
        for (uint32_t i = 0; i < 3; ++i) asks.push_back({prompt_of(5 + i, 5, V), 200});
        std::vector<Reply> want, got(asks.size());
        double alone_s = 0;
        SlowHeld::Clock::time_point sent;
        {
            infer::PlacedModel placed = placed_as();
            const SlowHeld::Clock::time_point sent = SlowHeld::Clock::now();
            want.push_back(replies(*placed.model, tok, {late}, in_flight)[0]);
            alone_s = std::chrono::duration<double>(SlowHeld::Clock::now() - sent).count();
            for (size_t s = 0; s < stages; ++s) {
                std::cout << "arch-deepseek4: " << what << ", alone: " << cards[s]->waves << " waves on card " << s << ", " << cards[s]->asked << " asks between them, " << cards[s]->stands << " held the thread\n";
                if (!cards[s]->asked || cards[s]->stands) failed += "\n  " + what + " alone: " + std::to_string(cards[s]->stands) + " of " + std::to_string(cards[s]->asked) + " asks between its waves held its thread";
            }
        }
        for (const Req& r : asks) want.push_back(alone(r));
        infer::PlacedModel placed = placed_as();
        std::atomic<size_t> left{asks.size() * (size_t)asks[0].cap};
        if (!SlowHeld::strict)
            for (const auto& d : cards) d->owed = [&left] { return left > 0; };
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, seqs, 64, in_flight, false, 0, nullptr, 0, false);
        server::Scheduler& sched = *on_heap;
        sched.on_retire = [&](const server::Scheduler::Retired& t) { take_given(t, asks[0].prompt.size(), left); };
        std::thread runner([&] { sched.run(); });
        Reply read;
        std::vector<size_t> begun, ended;
        try {
            std::vector<std::shared_ptr<server::Request>> running;
            for (const Req& r : asks) running.push_back(sched.submit(r.prompt, params(r)));
            for (size_t i = 0; i < asks.size(); ++i) {
                server::Request::Token t;
                require(running[i]->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id, what + ": a reply gave no token");
                got[i].push_back(t);
            }
            for (const auto& d : cards) d->waves = 0, d->let_in = 0;
            sent = SlowHeld::Clock::now();
            read = collect(*sched.submit(late.prompt, params(late)));
            std::cout << "arch-deepseek4: " << what << ", beside three replies: " << std::chrono::duration<double>(SlowHeld::Clock::now() - sent).count() << " s against " << alone_s << " alone\n" << std::flush;
            for (const auto& d : cards) begun.push_back(d->let_in), ended.push_back(d->waves);
            for (size_t i = 0; i < asks.size(); ++i) {
                const Reply rest = collect(*running[i]);
                require(rest.size() > 8, what + ": a reply ended before the prompt was read");
                got[i].insert(got[i].end(), rest.begin(), rest.end());
            }
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        same(want[0], read, what + ", beside replies that always wait");
        for (size_t i = 0; i < asks.size(); ++i) same(want[1 + i], got[i], what + ", reply " + std::to_string(i));
        for (size_t s = 0; s < stages; ++s) {
            const size_t steps = cards[s]->held_steps, most = 3 * steps * plan.rounds * plan.waves;
            const double own = cards[s]->own_ms, other = cards[s]->other_ms;
            std::cout << "arch-deepseek4: " << what << ", card " << s << ": within its stages the replies held it " << other << " ms and the prompt " << own << " ms, over " << cards[s]->prompt_stages << " stages, at most " << cards[s]->longest_ms << " ms between two waves\n";
            // A stage lets its first pass in at once, and each after it once the prompt had as long as the one before.
            if (other > 1.1 * own + cards[s]->prompt_stages * cards[s]->longest_ms) failed += "\n  " + what + " beside three replies: they held card " + std::to_string(s) + " for " + std::to_string(other) + " ms within the prompt's stages and it " + std::to_string(own) + " ms";
            std::cout << "arch-deepseek4: " << what << ", beside three replies: " << ended[s] << " waves in " << steps << " steps on card " << s << ", " << begun[s] << " passes let in between them\n";
            // On one card some reply always waits, so the prompt goes on for no longer than they had: a tenth over it and one pass a stage.
            if (stages == 1 && own > 1.1 * other + cards[s]->prompt_stages * cards[s]->longest_ms) failed += "\n  " + what + " beside three replies: the prompt held the card for " + std::to_string(own) + " ms and they for " + std::to_string(other) + " ms";
            if (cards[s]->unmet || cards[s]->kept_back) failed += "\n  " + what + " beside three replies, card " + std::to_string(s) + ": " + cards[s]->counted();
            // Each pass let in holds the card for reply_ms a layer at the least, which as many of the prompt's waves of 1 ms follow, but for the first of each layer.
            if (!begun[s] || ended[s] > most || begun[s] * 4 > ended[s] + 4 * steps)
                failed += "\n  " + what + " beside three replies: " + std::to_string(begun[s]) + " passes let in between " + std::to_string(ended[s]) + " waves of " + std::to_string(steps) + " steps on card " + std::to_string(s);
        }
        ++checks;
    }
    // The share of a held prompt's stages the replies get follows their pass's price beside one over its price alone, once a first prompt has measured it, and leaves the prompt its least share however slow they are beside it.
    if (held_case(3)) for (const auto& [beside_ms, share] : {std::pair<double, double>{26, 0.65}, {60, 0.75}}) {
        const std::string what = "replies of 20 ms a pass alone and " + std::to_string((int)beside_ms) + " ms beside a held prompt";
        infer::PlacedModel placed = made(13 << 19, 64, 2, 1);
        for (const auto& d : cards) d->short_rows = 64, d->step_ms = 0, d->plan = {2, 6}, d->reply_ms = 4, d->columns = 1, d->layers = d->ended = L;
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, seqs, 64, 2, false, 0, nullptr, 0, false);
        server::Scheduler& sched = *on_heap;
        sched.stage_ms = [beside = beside_ms](size_t, const server::PassWork& w) { return (w.decode_rows ? w.beside ? beside : 20.0 : 0.0) + (w.chunks.empty() ? 0.0 : 100.0); };
        std::atomic<size_t> left{3 * 300};
        if (!SlowHeld::strict) cards[0]->owed = [&left] { return left > 0; };
        sched.on_retire = [&](const server::Scheduler::Retired& t) { take_given(t, 5, left); };
        std::thread runner([&] { sched.run(); });
        server::ServiceRecord::Shares first, second;
        // The measured passes of the three replies, alone or beside a held prompt, and their price.
        const auto cell = [&](size_t band) {
            const auto stage = sched.stats().service.stages.at(0);
            const auto at = stage.prices.decode.find({band, 3});
            return at != stage.prices.decode.end() ? at->second : server::PriceTable::Cell{};
        };
        server::PriceTable::Cell alone_at, beside_at;
        double own = 0, other = 0;   // what the second prompt and the replies beside it held the card for, in ms
        try {
            std::vector<std::shared_ptr<server::Request>> running;
            for (uint32_t i = 0; i < 3; ++i) running.push_back(sched.submit(prompt_of(5 + i, 5, V), params({{}, 300})));
            for (const auto& r : running) {
                server::Request::Token t;
                require(r->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id, what + ": a reply gave no token");
            }
            // A prompt sent sooner may find too few passes of the three alone for a price, and none need follow before the second (docs/TESTS.md, arch-deepseek4).
            within_a_minute([&] { return cell(0).ms > 0; }, what + ": three passes of the replies alone gave no price");
            // Each prompt is one held pass, so the replies outlast both.
            for (server::ServiceRecord::Shares* at : {&first, &second}) {
                own = cards[0]->own_ms, other = cards[0]->other_ms;
                collect(*sched.submit(prompt_of(at == &first ? 3 : 4, placed.model->prefill_batch(), V), params({{}, 2})));
                *at = sched.stats().service.shares;
                own = cards[0]->own_ms - own, other = cards[0]->other_ms - other;
                // The second prompt's share goes by the price beside a prompt, which the record's thread may give later than the first one ends.
                if (at == &first) within_a_minute([&] { return cell(server::kBesideBands).ms > 0; }, what + ": the passes beside the first prompt gave no price"), cards[0]->share = share;
            }
            alone_at = cell(0), beside_at = cell(server::kBesideBands);
            for (const auto& r : running) collect(*r);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        const std::string said = what + " got " + std::to_string(second.last) + " of the device, " + std::to_string(second.priced) + " of " + std::to_string(second.stages) + " stages priced and " + std::to_string(second.bounded) + " bounded, by " + std::to_string(alone_at.samples) + " passes alone and " + std::to_string(beside_at.samples) + " beside a prompt";
        const size_t stages = second.stages - first.stages;
        std::cout << "arch-deepseek4: " << said << "; they held the card for " << other << " ms and the second prompt for " << own << " ms, over " << stages << " stages\n";
        if (!SlowHeld::strict) std::cout << "arch-deepseek4: " << what << ": " << cards[0]->counted() << "\n";
        if (!SlowHeld::strict && cards[0]->miscounts()) failed += "\n  " + what + ": " + cards[0]->counted();
        // The card's time follows that share, to one pass a stage.
        const double owed = share / (1 - share) * own;
        if (std::fabs(other - owed) > 0.1 * owed + (double)stages * cards[0]->longest_ms) failed += "\n  " + what + " held the card for " + std::to_string(other) + " ms and the second prompt for " + std::to_string(own) + " ms, not at a share of " + std::to_string(share);
        require(second.priced > first.priced && std::fabs(second.last - share) < 1e-9 && (second.bounded > 0) == (share == 0.75), said);
        ++checks;
    }
    // A prompt sent once a reply's own prompt pass has formed leaves the reply its share, though the reply has given no token yet; one that waited as that pass formed gets the rest of the objective's gap (Scheduler::beside_share).
    if (held_case(4)) for (const bool waited : {false, true}) {
        const std::string what = std::string("a prompt sent ") + (waited ? "before" : "after") + " a reply's prompt pass formed";
        infer::PlacedModel placed = made(13 << 19, 64, 2, 1);
        for (const auto& d : cards) d->short_rows = 64, d->step_ms = 0, d->plan = {2, 6}, d->reply_ms = 4, d->columns = 1, d->layers = d->ended = L;
        // The reply's prompt fills one pass and the other takes two, the second of them beside the reply.
        const size_t pass = placed.model->prefill_batch();
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, seqs, 64, 2, false, 0, nullptr, 0, false);
        server::Scheduler& sched = *on_heap;
        std::vector<std::shared_ptr<server::Request>> sent;
        const auto send = [&](uint32_t seed, size_t rows, size_t tokens) { sent.push_back(sched.submit(prompt_of(seed, rows, V), params({{}, (int)tokens}))); };
        send(5, pass, 100);
        if (waited) send(3, 2 * pass, 2);
        std::thread runner([&] { sched.run(); });
        server::ServiceRecord::Shares shares;
        try {
            if (!waited) {
                within_a_minute([&] { return cards[0]->waves > 0; }, what + ": the reply's prompt was never read");
                send(3, 2 * pass, 2);
            }
            collect(*sent[1]);
            shares = sched.stats().service.shares;
            collect(*sent[0]);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        std::cout << "arch-deepseek4: " << what << ": " << shares.stages << " stages kept the replies' share\n";
        if (waited == (shares.stages > 0)) failed += "\n  " + what + ": " + std::to_string(shares.stages) + " of its stages kept the replies' share";
        ++checks;
    }
    // An idle job sent before a reply's prompt was not read together with it, since no one waits for it: at the job's third card the reply that came at its first keeps its share.
    if (held_case(4)) {
        const std::string what = "a reply beside an idle job's held pass";
        const size_t rows = 128;   // of a step, and of the prompts read beside a held pass
        infer::PlacedModel placed = made(32 << 20, rows, 3, 4, 1, 4, 0, 2, true);
        // Only a job no longer than twice those rows would count as read with the reply, were it no job (Scheduler::beside_share).
        require(placed.plan.find("reads up to " + std::to_string(rows) + " rows a pass") != std::string::npos, what + ": the placement joins other rows beside a held pass: " + placed.plan);
        for (const auto& d : cards) d->short_rows = 64, d->step_ms = 0, d->plan = {2, 6}, d->reply_ms = 4, d->columns = 1, d->layers = d->ended = L / 4;
        // The one checkpoint slot holds the state of the chat the job goes on from, so the job's second pass begins at rows whose state nobody keeps and the prompt does not end it (Model::undoes_whole).
        // Its 256 rows are more than the window undoes by length and no more than twice the 128 a pass beside it takes, and the prompt's one row picks few enough experts to pay beside it.
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, seqs, 64, 3, false, 0, nullptr, 0, false);
        server::Scheduler& sched = *on_heap;
        // The scheduler joins the prompt by price, so each stage's price is given as the pass's rows: with no fixed cost the choice counts in rows, where this prompt joins, however slowly the first one ran.
        sched.stage_ms = [](size_t, const server::PassWork& w) { return double(w.decode_rows + w.chunk_rows()); };
        const size_t kept = placed.model->kv_block_tokens(), whole = placed.model->prefill_batch() / kept * kept;
        std::mutex m;
        std::condition_variable cv;
        size_t first = 0, second = 0;   // the job's passes that ended with a whole batch, cut to blocks, and those that ended with the rows after it
        std::shared_ptr<server::Request> reply;
        bool chosen = false, joined = false, begun = false;   // the scheduler has chosen for the reply's prompt, that choice is to join it, and the prompt's pass has ended
        size_t sent_at = 0, begun_at = 0;     // the third card's waves as the prompt was sent and as its pass ended
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            const std::lock_guard<std::mutex> lk(m);
            first += t.from.at(0) == kept && t.rows.at(0) == whole, second += t.from.at(0) == kept + whole && t.rows.at(0) == 256;
            if (reply && !begun && t.requests.at(0) == reply.get()) begun = true, begun_at = cards[2]->waves;
            cv.notify_all();
        };
        sched.on_enter = [&](uint64_t, const server::EnterAsk&, const server::Enter& e) {
            const std::lock_guard<std::mutex> lk(m);
            if (reply && !chosen) chosen = true, joined = e.joins == 1;
            cv.notify_all();
        };
        // The prompt is sent as the job's second pass begins at the first card, once its first has ended, since both could be undone whole.
        // That step stands until the reply's pass goes in there and the next one until that pass has ended, so the reply runs before the job's third card whenever each thread gets a processor (docs/TESTS.md, arch-deepseek4).
        cards[0]->on_held = [&] {
            const size_t step = cards[0]->held_steps, sends = cards[0]->lets_at;
            if (!sends || step < sends || step > sends + 1) return;
            std::unique_lock<std::mutex> lk(m);
            const std::chrono::minutes most(1);
            if (step > sends) return void(cv.wait_for(lk, most, [&] { return begun || !joined; }));
            if (!cv.wait_for(lk, most, [&] { return first > 0; })) return;
            sent_at = cards[2]->waves;
            reply = sched.submit(prompt_of(7, 1, V), params({{}, 200}));
            cv.wait_for(lk, most, [&] { return chosen; });
        };
        size_t stops = 0;
        std::thread runner([&] { sched.run(); });
        server::ServiceRecord::Shares shares;
        try {
            const std::vector<uint32_t> turn = prompt_of(5, kept + 5, V);
            const auto chat = sched.submit(turn, params({{}, 2}));
            std::vector<uint32_t> next = turn;
            for (const uint32_t id : ids_of(drain(*chat))) next.push_back(id);
            const std::vector<uint32_t> more = prompt_of(3, kept + whole + 256 - next.size(), V);
            next.insert(next.end(), more.begin(), more.end());
            const size_t jobs = sched.stats().reprefills;
            // The card's step after those of the job's first pass is its second's.
            cards[0]->lets_at = cards[0]->held_steps + whole / rows * (L / 4) + 1;
            sched.follow(chat, next, true);
            within_a_minute([&] { const std::lock_guard<std::mutex> lk(m); return reply != nullptr; }, what + ": the job's second pass was never read");
            within_a_minute([&] { const std::lock_guard<std::mutex> lk(m); return chosen; }, what + ": the scheduler never chose for the reply's prompt");
            {
                const std::lock_guard<std::mutex> lk(m);
                require(joined, what + ": the scheduler let the prompt wait behind the job's pass");
            }
            server::Request::Token t;
            require(reply->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id, what + ": the reply gave no token");
            {
                const std::lock_guard<std::mutex> lk(m);
                require(begun && begun_at == sent_at, what + ": the job reached its third card before the reply began");
            }
            within_a_minute([&] { return sched.stats().reprefills > jobs; }, what + ": the job never ended");
            shares = sched.stats().service.shares, stops = sched.stats().job_stops;
            collect(*reply);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        std::cout << "arch-deepseek4: " << what << ": " << shares.stages << " stages kept the replies' share, the last " << shares.last << ", and " << stops << " of the job's passes stopped\n";
        require(first == 1, what + ": the job's first pass was not a whole batch of " + std::to_string(whole) + " rows");
        require(second == 1, what + ": the job's second pass was not the 256 rows after it");
        require(!stops, what + ": a pass whose undo loses rows was stopped");
        if (!shares.stages) failed += "\n  " + what + ": its third stage did not keep the replies' share";
        ++checks;
    }
    // Sends each prompt from the first held step an idle job begins on `card` once the reply before it has ended, and lets that step go on once the scheduler has chosen for the prompt.
    // The job's waves behind a prompt are then counted by the steps and passes themselves, and not by when a thread that watches them gets a processor (docs/TESTS.md, arch-deepseek4).
    struct FromJobStep {
        server::Scheduler& sched;
        SlowHeld& card;
        std::vector<std::pair<std::vector<uint32_t>, server::SampleParams>> asks;
        std::mutex m;
        std::condition_variable cv;
        std::vector<std::shared_ptr<server::Request>> sent;
        std::vector<size_t> at, stopped, ended;   // the card's waves as each prompt was sent, and those from there to the next pass's first held step after the job's stop and to its reply's last token
        size_t chosen = 0;                        // the prompts the scheduler has chosen for
        bool armed = false;                       // the job is asked for
        FromJobStep(server::Scheduler& s, SlowHeld& c) : sched(s), card(c) {
            card.on_held = [this] {
                std::unique_lock<std::mutex> lk(m);
                if (stopped.size() < sent.size() && sched.stats().job_stops > stopped.size()) stopped.push_back(card.waves - at.back());
                if (!armed || ended.size() < sent.size() || sent.size() == asks.size()) return;
                at.push_back(card.waves);
                sent.push_back(sched.submit(asks[sent.size()].first, asks[sent.size()].second));
                cv.wait_for(lk, std::chrono::minutes(1), [&] { return chosen == sent.size(); });
            };
            sched.on_enter = [this](uint64_t, const server::EnterAsk&, const server::Enter&) {
                { const std::lock_guard<std::mutex> lk(m); chosen = sent.size(); }
                cv.notify_all();
            };
        }
        void arm() {
            const std::lock_guard<std::mutex> lk(m);
            armed = true;
        }
        // Called with every pass that retires.
        void retired(const server::Scheduler::Retired& t) {
            const std::lock_guard<std::mutex> lk(m);
            for (size_t e = 0; ended.size() < sent.size() && e < t.requests.size(); ++e)
                if (t.requests[e] == sent.back().get() && t.from[e] + t.rows[e] + 1 >= t.requests[e]->prompt_tokens() + (size_t)asks[ended.size()].second.max_tokens) ended.push_back(card.waves - at.back());
        }
        // The reply of prompt `i`, once it is sent; none where `over` holds before that.
        std::shared_ptr<server::Request> reply(size_t i, const std::function<bool()>& over, const std::string& what) {
            std::shared_ptr<server::Request> r;
            within_a_minute([&] {
                const bool done = over();
                const std::lock_guard<std::mutex> lk(m);
                if (sent.size() > i) r = sent[i];
                return r || done;
            }, what + ": the job was not read");
            return r;
        }
    };
    // An idle job's held pass ends at its next layer for a prompt that cannot join it, twice: each prompt is read first, the job after them, from row 0 or the state its conversation kept, and the replies are those of their prompts alone.
    if (held_case(4)) for (const size_t kept : {size_t(0), size_t(256)}) {
        const std::string what = "prompts behind an idle job's held pass from row " + std::to_string(kept);
        const std::vector<Req> asks{{prompt_of(7, 200, V), 4}, {prompt_of(8, 200, V), 4}};
        infer::PlacedModel placed = made(13 << 20, 64, 2, 1, 2);
        cards[0]->step_ms = 0, cards[0]->plan = {8, 6}, cards[0]->reply_ms = 4, cards[0]->columns = 1, cards[0]->layers = cards[0]->ended = L;
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, seqs, 64, 2, false, 0, nullptr, 0, false);
        server::Scheduler& sched = *on_heap;
        FromJobStep from(sched, *cards[0]);
        for (const Req& r : asks) from.asks.push_back({r.prompt, params(r)});
        std::mutex m;
        std::vector<std::pair<size_t, size_t>> retired;   // the first row and the rows of each pass that ended
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            from.retired(t);
            const std::lock_guard<std::mutex> lk(m);
            retired.push_back({t.from.at(0), std::accumulate(t.rows.begin(), t.rows.end(), size_t(0))});
        };
        std::thread runner([&] { sched.run(); });
        std::vector<Reply> got;
        std::vector<std::pair<size_t, size_t>> read;
        server::Scheduler::Stats stats;
        const size_t rows = kept ? 128 : 256;
        try {
            const std::vector<uint32_t> turn = prompt_of(5, kept + 5, V);
            const auto chat = sched.submit(turn, params({{}, 2}));
            std::vector<uint32_t> next = turn;
            for (const uint32_t id : ids_of(drain(*chat))) next.push_back(id);
            const std::vector<uint32_t> more = prompt_of(3, kept + rows - next.size(), V);
            next.insert(next.end(), more.begin(), more.end());
            const size_t jobs = sched.stats().reprefills;
            size_t before;
            {
                const std::lock_guard<std::mutex> lk(m);
                before = retired.size();
            }
            from.arm();
            sched.follow(chat, next, true);
            for (size_t i = 0; i < asks.size(); ++i) {
                const auto sent = from.reply(i, [&] { return sched.stats().reprefills > jobs; }, what);
                require(sent != nullptr, what + ": the job ended before prompt " + std::to_string(i) + " was sent");
                got.push_back(drain(*sent));
            }
            within_a_minute([&] { return sched.stats().reprefills > jobs; }, what + ": the job never ended");
            stats = sched.stats();
            const std::lock_guard<std::mutex> lk(m);
            read.assign(retired.begin() + (std::ptrdiff_t)before, retired.end());
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        for (size_t i = 0; i < asks.size(); ++i) require(ids_of(got[i]) == ids_of(alone(asks[i])), what + ": reply " + std::to_string(i) + " is another than alone");
        // The order the prompts and the job were read in, and what the job read once nothing waited.
        std::vector<std::pair<size_t, size_t>> large;
        for (const auto& r : read)
            if (r.second >= 128) large.push_back(r);
        const std::vector<size_t>& late = from.stopped;
        const std::string said = std::to_string(stats.job_stops) + " stops of " + std::to_string(stats.job_stop_rows) + " rows, " + std::to_string(late.empty() ? 0 : late[0]) + " and " + std::to_string(late.size() < 2 ? 0 : late[1]) + " waves after each prompt came, " + std::to_string(from.chosen) + " prompts chosen for";
        std::cout << "arch-deepseek4: " << what << ": " << said << "\n";
        // A layer is eight rounds of six waves, and each prompt was chosen for as one began, so the job reads that layer and no other.
        if (stats.job_stops != 2 || large.size() != 3 || large[0].second != 200 || large[1].second != 200 || from.chosen != 2 || late != std::vector<size_t>{48, 48}) failed += "\n  " + what + ": " + said + ", " + std::to_string(large.size()) + " long passes";
        else if (large[2] != std::pair{kept, rows} || stats.job_stop_rows != 2 * rows) failed += "\n  " + what + ": the job read " + std::to_string(large[2].second) + " rows from " + std::to_string(large[2].first);
        ++checks;
    }
    // A chat that comes while an idle job is read has its prompt and its whole reply to itself, wherever the job is on a layer split, so the reply keeps the speed it has alone.
    if (held_case(4)) for (const size_t stages : {size_t(1), size_t(2)}) {
        const size_t kept = 256, rows = 128;
        const std::string what = std::string("a chat that comes while an idle job is read") + (stages > 1 ? " on the last of two devices" : "");
        const Req ask{prompt_of(7, 3, V), 12};
        infer::PlacedModel placed = made(13 << 20, 64, 2, stages, 2);
        for (const auto& d : cards) d->step_ms = 0, d->plan = {8, 6}, d->reply_ms = 4, d->columns = 1, d->layers = d->ended = L / stages;
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, seqs, 64, 2, false, 0, nullptr, 0, false);
        server::Scheduler& sched = *on_heap;
        FromJobStep from(sched, *cards.back());
        from.asks.push_back({ask.prompt, params(ask)});
        sched.on_retire = [&](const server::Scheduler::Retired& t) { from.retired(t); };
        std::thread runner([&] { sched.run(); });
        Reply got;
        server::Scheduler::Stats stats;
        try {
            const std::vector<uint32_t> turn = prompt_of(5, kept + 2, V);
            const auto chat = sched.submit(turn, params({{}, 2}));
            std::vector<uint32_t> next = turn;
            for (const uint32_t id : ids_of(drain(*chat))) next.push_back(id);
            const std::vector<uint32_t> more = prompt_of(3, kept + rows - next.size(), V);
            next.insert(next.end(), more.begin(), more.end());
            const size_t done = sched.stats().reprefills;
            from.arm();
            sched.follow(chat, next, true);
            const auto sent = from.reply(0, [&] { return sched.stats().reprefills > done; }, what);
            require(sent != nullptr, what + ": the job ended before the chat was sent");
            got = drain(*sent);
            within_a_minute([&] { return sched.stats().reprefills > done; }, what + ": the job never ended");
            stats = sched.stats();
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        require(ids_of(got) == ids_of(alone(ask)), what + ": the reply is another than alone");
        const std::string said = std::to_string(from.ended.empty() ? 0 : from.ended[0]) + " of the job's waves ran until the reply's end, " + std::to_string(from.chosen) + " chats were chosen for, and " + std::to_string(stats.job_stops) + " of its passes stopped";
        std::cout << "arch-deepseek4: " << what << ": " << said << "\n";
        // A layer is eight rounds of six waves, and the chat was chosen for as one began, so the job reads that layer and no other until the last token is drawn.
        if (!stats.job_stops || stats.job_stops > stages || from.chosen != 1 || from.ended != std::vector<size_t>{48}) failed += "\n  " + what + ": " + said;
        ++checks;
    }
    // A pass asked to end computes no stage on the host in the round that asked it: its undo would throw that work away while the prompt waits (Scheduler::take_back).
    // The scheduler stands in the round that finds the job's first slice due on the host, its second recording on the first card, until a chat has come, so that round admits the chat and asks both to end.
    if (held_case(4)) {
        const std::string what = "an idle job's slice due on the host as a chat comes";
        const Req ask{prompt_of(7, 3, V), 4};
        infer::PlacedModel placed = made(13 << 19, 16, 3, 3, 2);
        for (const auto& d : cards) d->step_ms = 0;
        cards[2]->host = true;
        const size_t slice = placed.model->prefill_batch() / 64 * 64;   // the whole blocks a pass holds, as a job's slices are cut
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, seqs, 64, 3, false, 0, nullptr, 0, false);
        server::Scheduler& sched = *on_heap;
        std::array<size_t, 3> first{}, each{};   // the held steps on each card of the first prompt, a slice and a ubatch long so its slice is kept, and of a slice
        std::atomic<bool> armed{false};          // set once the chat's turn has ended, as its job is asked for
        std::mutex m;
        std::condition_variable cv;
        enum Phase { waits, due, came, acted } phase = waits;   // the slice is due on the host, the chat has come, and the round that saw both has ended
        bool second = false;                     // the second slice records on the first card
        size_t before = 0, on_host = 0;          // the host's held steps as the slice stood due, and those of that round
        uint64_t last = 0;                       // the newer slice's place in formation order
        size_t stopped = 0;                      // the job's passes stopped before any newer pass formed; the job may read on behind the chat's prompt, and end again for its reply
        std::string seen;                        // the passes in flight at the last round, for a failure
        const auto to = [&](Phase p) {
            { const std::lock_guard<std::mutex> lk(m); phase = p; }
            cv.notify_all();
        };
        // The second slice stays in its first step on the first card until that round has ended, and the first one leaves the second card only once the second is there.
        cards[0]->on_held = [&] {
            if (!armed || cards[0]->held_steps <= first[0] + each[0]) return;
            std::unique_lock<std::mutex> lk(m);
            second = true;
            cv.notify_all();
            cv.wait(lk, [&] { return phase == acted; });
        };
        cards[1]->on_held = [&] {
            if (!armed) return;
            std::unique_lock<std::mutex> lk(m);
            cv.wait(lk, [&] { return second || phase == acted; });
        };
        sched.on_flights = [&](const std::vector<server::Flight>& flights) {
            if (!armed) return;
            const size_t stops = sched.stats().job_stops;
            std::unique_lock<std::mutex> lk(m);
            if (phase == acted && !stopped && std::any_of(flights.begin(), flights.end(), [&](const server::Flight& f) { return f.live && f.formed > last; })) stopped = stops;
            if (phase == came) {
                on_host = cards[2]->held_steps - before;
                phase = acted;
                cv.notify_all();
            }
            if (phase != waits) return;
            bool on_the_host = false, behind = false;
            seen.clear();
            for (const server::Flight& f : flights) {
                if (!f.live) continue;
                last = std::max(last, f.formed);
                on_the_host |= f.ran == 2 && !f.recording, behind |= !f.ran && f.recording;
                seen += " " + std::to_string(f.ran) + (f.recording ? " recording," : " done,");
            }
            if (!on_the_host || !behind) return;
            before = cards[2]->held_steps;
            phase = due;
            cv.notify_all();
            cv.wait(lk, [&] { return phase != due; });
        };
        std::thread runner([&] { sched.run(); });
        Reply got;
        server::Scheduler::Stats stats;
        try {
            const std::vector<uint32_t> turn = prompt_of(5, slice + ubatch, V);
            const auto chat = sched.submit(turn, params({{}, 1}));
            std::vector<uint32_t> next = turn;
            for (const uint32_t id : ids_of(drain(*chat))) next.push_back(id);
            for (size_t i = 0; i < 3; ++i) first[i] = cards[i]->held_steps, each[i] = first[i] * slice / (slice + ubatch);
            const std::vector<uint32_t> more = prompt_of(3, 3 * slice + slice / 2 + 1 - next.size(), V);
            next.insert(next.end(), more.begin(), more.end());
            const size_t reread = sched.stats().reprefills;
            armed = true;
            sched.follow(chat, next, true);
            {
                std::unique_lock<std::mutex> lk(m);
                require(cv.wait_for(lk, std::chrono::minutes(1), [&] { return phase == due; }), what + ": the first slice never stood due on the host beside the second, stages done by the passes last seen:" + seen);
            }
            const auto asked = sched.submit(ask.prompt, params(ask));
            to(came);
            got = drain(*asked);
            within_a_minute([&] { return sched.stats().reprefills > reread; }, what + ": the job never ended");
            stats = sched.stats();
        } catch (...) {
            to(acted);
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        require(ids_of(got) == ids_of(alone(ask)), what + ": the reply is another than alone");
        const std::string said = std::to_string(on_host) + " held steps on the host after the asking, " + std::to_string(each[2]) + " a slice, and " + std::to_string(stopped) + " of the job's passes stopped before the chat's formed, " + std::to_string(stats.job_stops) + " in all";
        std::cout << "arch-deepseek4: " << what << ": " << said << "\n";
        if (on_host || !each[2] || stopped != 2) failed += "\n  " + what + ": " + said;
        ++checks;
    }
    // Prompts that come behind a held prompts' pass wait, join it or have it end at its next layer, whichever costs all of them least by the prices this server measured (server::enter).
    // The prompts behind are sent while the pass stands in its first layer, and it goes on once the scheduler has chosen for all of them, so no choice depends on the machine's speed.
    if (held_case(5)) {
        const size_t wide = 64;   // the ubatch, which a joining pass is no wider than
        enum class Does { wait, join, stop };
        struct Priced {
            const char* name;
            double fixed_ms, row_ms;   // as planted, and as the server learns them
            size_t learnt, rows, behind, tokens;   // rows 0: as many as leave a pass one row short of the first prompt's and these
            Does does;
            size_t held = 16;   // the ubatches a pass holds
            size_t ahead = 1, first = 96;   // the prompts of the pass that may end, and the rows of each; one of more rows than a pass holds is read in two, the second with those that waited
            bool each = false;   // the prompts behind come one after every stop, and the first loses less than fixed_ms before the last of these
        };
        for (const Priced& c : {Priced{"no price yet", 60000, 1, 1, 96, 1, 4, Does::wait}, Priced{"three prompts behind it", 60000, 1, 2, 96, 3, 4, Does::stop},
                                Priced{"rows that cost more than a pass", 60000, 1000, 2, 96, 1, 1, Does::wait}, Priced{"such rows, which its reply would slow", 60000, 1000, 2, 96, 1, 4, Does::stop},
                                Priced{"more rows than a pass holds", 60000, 1, 2, 0, 1, 4, Does::wait, 4}, Priced{"a prompt after every stop", 1000, 0.01, 2, 96, 7, 4, Does::stop, 16, 1, 96, true},
                                Priced{"one behind three, whose replies it would slow", 60000, 500, 2, 96, 1, 4, Does::stop, 16, 3}, Priced{"one behind three of one token", 60000, 500, 2, 96, 1, 1, Does::wait, 16, 3},
                                Priced{"a short one behind a whole pass", 1000, 100, 2, 16, 1, 4, Does::join, 4, 1, 256},
                                Priced{"a short one behind a slice, which it would hold back", 60000, 10, 2, 16, 1, 4, Does::wait, 4, 1, 800}}) {
            const std::string what = std::string("a held prompt and ") + c.name;
            infer::PlacedModel placed = made(13 << 20, wide, 2, 1, 0, 8, 0, c.held);
            cards[0]->step_ms = 0, cards[0]->plan = {8, 6}, cards[0]->reply_ms = 4, cards[0]->columns = 1, cards[0]->layers = cards[0]->ended = L;
            const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, 8, wide, 2, false, 0, nullptr, 0, false);
            server::Scheduler& sched = *on_heap;
            sched.stage_ms = [&](size_t, const server::PassWork& w) { return w.chunks.empty() ? 1.0 : c.fixed_ms + c.row_ms * double(w.chunk_rows()); };
            const size_t most = placed.model->pass_rows();
            std::vector<Req> asks;
            for (size_t i = 0; i < c.ahead; ++i) asks.push_back({prompt_of(uint32_t(3 + i), c.first, V), int(c.tokens)});
            for (size_t i = 0; i < c.behind; ++i) asks.push_back({prompt_of(uint32_t(11 + i), c.rows ? c.rows : most - 95, V), int(c.tokens)});
            std::mutex m;
            std::condition_variable cv;
            bool armed = false;      // the prompts measured alone are done
            size_t passes_let = 0;   // the prompts' passes let go on, each after a stop but the first
            size_t stood = 0;        // those that came to a step of their first layer
            uint64_t last = 0;       // the pass last chosen for, by its place in formation order
            size_t behind = 0;       // the prompts sent that no pass has read yet, which the choice waits for
            std::vector<std::shared_ptr<server::Request>> sent;
            std::vector<double> lost;             // what the pass's prompts had lost, its own age included, as each choice counted it
            size_t read_first = 0, read_rows = 0;   // the prompts that ended in the first pass in which any did, and the rows of its first
            size_t passes = 0, pass_rows = 0;       // the passes read to their end up to that one, and their rows
            cards[0]->on_held = [&] {
                std::unique_lock<std::mutex> lk(m);
                const size_t turn = sched.stats().prompt_stops + 1;
                if (armed && c.each && stood < turn) {
                    // Every pass runs a quarter of its fixed cost at least before the next prompt is sent, so a fifth stop is one too many on any machine.
                    lk.unlock();
                    std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(c.fixed_ms / 4));
                    lk.lock();
                }
                if (armed) stood = std::max(stood, turn);
                cv.wait(lk, [&] { return !armed || passes_let > sched.stats().prompt_stops; });
            };
            sched.on_enter = [&](uint64_t pass, const server::EnterAsk& ask, const server::Enter& choice) {
                const std::lock_guard<std::mutex> lk(m);
                if (!armed || pass <= last || !behind || (ask.behind.size() != behind && !choice.stop)) return;   // a stop chosen for the first of them is one for all, which the next pass reads
                last = pass, behind = 0, ++passes_let;
                lost.push_back(ask.lost_ms);
                cv.notify_all();
            };
            sched.on_retire = [&](const server::Scheduler::Retired& t) {
                const std::lock_guard<std::mutex> lk(m);
                if (armed && !read_rows) ++passes, pass_rows += std::accumulate(t.rows.begin(), t.rows.end(), size_t(0));
                for (size_t e = 0; armed && !read_rows && e < t.requests.size(); ++e)
                    if (t.from[e] < t.requests[e]->prompt_tokens() && t.from[e] + t.rows[e] == t.requests[e]->prompt_tokens()) ++read_first;
                if (read_first && !read_rows) read_rows = t.requests[0]->prompt_tokens();
            };
            std::thread runner([&] { sched.run(); });
            std::vector<Reply> got;
            size_t stops = 0;
            try {
                for (size_t i = 0; i < c.learnt; ++i) collect(*sched.submit(prompt_of(uint32_t(30 + i), i ? 208 : 80, V), params({{}, 1})));
                require(sched.stats().prompt_stops == 0, what + ": a prompt read alone was stopped");
                // A reply ends for its client before the scheduler has let its request go, and only a server without one waits for prompts on their way.
                within_a_minute([&] { return sched.stats().active == 0; }, what + ": the prompts read alone never left");
                within_a_minute([&] { return prices_measured(sched, c.learnt); }, what + ": the prompts read alone were never measured");
                require(prompts_priced(sched) == (c.learnt > 1), what + ": " + std::to_string(c.learnt) + " sizes measured do not give the prices they should");
                cards[0]->plan = {c.each ? size_t(33) : size_t(8), 6};
                {
                    const server::Scheduler::Coming one_pass(sched, server::Request::Clock::now() - std::chrono::minutes(1));
                    const std::lock_guard<std::mutex> lk(m);
                    for (size_t i = 0; i < c.ahead; ++i) sent.push_back(sched.submit(asks[i].prompt, params(asks[i])));
                    armed = true;
                }
                const auto now = [&](const auto& what_is) { const std::lock_guard<std::mutex> lk(m); return what_is(); };
                for (size_t turn = 1; sent.size() < asks.size(); ++turn) {
                    // The next comes once this one's stop has put them in one pass, and none where the pass went on to its end.
                    within_a_minute([&] { return now([&] { return stood >= turn || read_first > 0; }); }, what + ": it never stood in its first layer");
                    if (now([&] { return stood < turn; })) break;
                    {
                        const std::lock_guard<std::mutex> lk(m);
                        const size_t n = c.each ? 1 : c.behind;
                        behind = n;
                        for (size_t i = 0; i < n; ++i) sent.push_back(sched.submit(asks[sent.size()].prompt, params(asks[sent.size()])));
                    }
                    within_a_minute([&] { return now([&] { return passes_let >= turn; }); }, what + ": the scheduler never chose for the prompts behind it");
                }
                {
                    const std::lock_guard<std::mutex> lk(m);
                    passes_let = asks.size() + 1;   // nothing more is sent, so every later pass goes on
                }
                cv.notify_all();
                for (const auto& r : sent) got.push_back(collect(*r));
                stops = sched.stats().prompt_stops;
            } catch (...) {
                {
                    const std::lock_guard<std::mutex> lk(m);
                    armed = false;
                }
                cv.notify_all();
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
            for (size_t i = 0; i < got.size(); ++i) same(alone(asks[i]), got[i], what + ", request " + std::to_string(i));
            const std::string said = std::to_string(stops) + " stops for " + std::to_string(got.size() - c.ahead) + " prompts behind, " + std::to_string(read_first) + " prompts read first, of " + std::to_string(read_rows) + " rows, after " + std::to_string(passes) + " passes of " + std::to_string(pass_rows) + " rows";
            std::cout << "arch-deepseek4: " << what << ": " << said << "\n";
            const size_t with = c.does == Does::stop ? c.each ? stops : c.behind : c.first > most ? c.behind : 0;
            bool right = (c.does == Does::stop) == (stops > 0) && stops <= (c.each ? got.size() - c.ahead : 1);
            right = right && (c.does == Does::join ? read_first == c.behind && read_rows == c.rows : read_first == c.ahead + with);
            // Stops never give the first prompt its token later than one pass of all the prompts sent at once would, and the time it lost to them.
            size_t all = 0;
            for (const Req& r : asks) all += r.prompt.size();
            if (c.does == Does::stop) right = right && passes == 1 && pass_rows <= all;
            // Every stop puts one more prompt into the pass at least, and none is chosen once its prompts have lost a pass's fixed cost.
            for (size_t i = 0; i < std::min(stops, lost.size()); ++i) right = right && lost[i] < server::kStopLoss * c.fixed_ms && (!i || lost[i] > lost[i - 1]);
            if (!right) failed += "\n  " + what + ": " + said + ", the first having lost " + std::to_string(lost.empty() ? 0.0 : lost[std::min(std::max<size_t>(stops, 1), lost.size()) - 1]) + " ms as the last stop was chosen";
            ++checks;
        }
    }
    // An expert that comes late beside the rule that ends a held pass for the prompts behind it (issue 3035): the fault comes once that pass was asked to end, or before, so its prompt is read again alone.
    // Every reply is its reply alone, the fault ends nobody, and a pass read alone does not end for prompts that the next could not read with it.
    if (held_case(4)) for (const bool lone : {false, true}) {
        const std::string what = lone ? "prompts behind one read alone after its expert came late" : "an expert that comes late as its pass is asked to end";
        infer::PlacedModel placed = made(13 << 20, 64, 2, 1, 0, 8, 0, 16);
        const std::shared_ptr<SlowHeld> card = cards[0];
        card->step_ms = 0, card->plan = {8, 6}, card->reply_ms = 4, card->columns = 1, card->layers = card->ended = L;
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, 8, 64, 2, false, 0, nullptr, 0, false);
        server::Scheduler& sched = *on_heap;
        sched.stage_ms = [](size_t, const server::PassWork& w) { return w.chunks.empty() ? 1.0 : 60000 + double(w.chunk_rows()); };
        std::vector<Req> asks;
        for (const uint32_t seed : {3, 11, 12, 13, 14}) asks.push_back({prompt_of(seed, 96, V), 4});
        if (!lone) asks.pop_back();
        std::mutex m;
        std::condition_variable cv;
        bool armed = false, planted = false, stood = false, let = false;   // `stood`: the pass the others come behind is in its first layer, until `let`
        size_t chosen = 0;                                                 // the stops the scheduler chose
        card->on_held = [&] {
            std::unique_lock<std::mutex> lk(m);
            if (!armed || let) return;
            if (lone && !planted) card->fault() = 1, planted = true;
            if (card->fault()) return;
            stood = true;
            cv.wait(lk, [&] { return let; });
        };
        sched.on_enter = [&](uint64_t, const server::EnterAsk&, const server::Enter& choice) {
            const std::lock_guard<std::mutex> lk(m);
            if (!armed || !choice.stop) return;
            ++chosen;
            if (!planted) card->fault() = 1, planted = true;
            let = true;
            cv.notify_all();
        };
        const auto now = [&](const bool& flag) { const std::lock_guard<std::mutex> lk(m); return flag; };
        const auto go = [&] {
            const std::lock_guard<std::mutex> lk(m);
            armed = false, let = true;
            cv.notify_all();
        };
        std::thread runner([&] { sched.run(); });
        std::vector<Reply> got;
        size_t stops = 0;
        try {
            for (const size_t rows : {80, 208}) collect(*sched.submit(prompt_of(rows == 80 ? 30 : 31, rows, V), params({{}, 1})));
            within_a_minute([&] { return sched.stats().active == 0 && prices_measured(sched, 2); }, what + ": the prompts read alone were never measured");
            require(prompts_priced(sched), what + ": two sizes measured give no price");
            {
                const std::lock_guard<std::mutex> lk(m);
                armed = true;
            }
            std::vector<std::shared_ptr<server::Request>> sent{sched.submit(asks[0].prompt, params(asks[0]))};
            within_a_minute([&] { return now(stood); }, what + ": the first never stood in its first layer");
            for (size_t i = 1; i < 4; ++i) sent.push_back(sched.submit(asks[i].prompt, params(asks[i])));
            if (lone) {
                // The round that admits the three asks whether the pass ends, and the last prompt, sent once they are in, is admitted in a later one, so the pass is let go on only after that choice.
                within_a_minute([&] { return now(let) || sched.stats().active == 4; }, what + ": the three were never admitted behind it");
                sent.push_back(sched.submit(asks[4].prompt, params(asks[4])));
                within_a_minute([&] { return now(let) || sched.stats().active == 5; }, what + ": the last was never admitted behind it");
                go();
            } else within_a_minute([&] { return now(planted); }, what + ": the pass was never asked to end");
            for (const auto& r : sent) got.push_back(collect(*r));
            stops = sched.stats().prompt_stops;
        } catch (...) {
            go();
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        for (size_t i = 0; i < got.size(); ++i) same(alone(asks[i]), got[i], what + ", request " + std::to_string(i));
        const std::string said = std::to_string(chosen) + " stops chosen, " + std::to_string(stops) + " passes stopped and " + std::to_string(card->faults()) + " faults";
        std::cout << "arch-deepseek4: " << what << ": " << said << "\n";
        if (card->faults() != 1 || card->fault() || (chosen > 0) == lone || stops > chosen) failed += "\n  " + what + ": " + said;
        ++checks;
    }
    // An idle server's first prompt waits for one received before it was submitted, and one pass reads both; it waits as long as the older of the two has been underway and no longer, and for none received later (Scheduler::gather).
    // Nor does it wait where no sequence is free for another; one submitted in the round that lets the last request go waits as well (issue 3479).
    enum class Other { sent, longer, never, later, full, leaving };
    if (held_case(4)) for (const Other other : {Other::sent, Other::longer, Other::never, Other::later, Other::full, Other::leaving}) {
        const std::string what = std::string("a prompt beside one ") + (other == Other::sent ? "on its way" : other == Other::longer ? "on its way for longer" : other == Other::never ? "that never comes" : other == Other::later ? "received later" : other == Other::full ? "no sequence is free for" : "on its way, sent as the last request leaves");
        infer::PlacedModel placed = made(13 << 19, 64, 2, 1);
        const size_t rows = placed.model->prefill_batch() / 4;
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, other == Other::full ? 1 : seqs, 64, 2, false, 0, nullptr, 0, false);
        server::Scheduler& sched = *on_heap;
        using Clock = server::Request::Clock;
        size_t first = 0;   // the prompts of the first pass
        Clock::time_point read_at{};   // when it had read them, before the server writes a line, whose file may hold its thread
        std::optional<server::Scheduler::Coming> coming;
        std::vector<std::shared_ptr<server::Request>> sent;
        const std::shared_ptr<server::Request> last = other == Other::leaving ? sched.submit(prompt_of(9, rows, V), params({{}, 1})) : nullptr;   // its one pass is the last before the prompts
        std::atomic<bool> leaves{false};   // that pass has retired and the first prompt is submitted, both on the scheduler's thread
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            if (last && !leaves) {
                coming.emplace(sched, Clock::now() - std::chrono::seconds(20));
                sent.push_back(sched.submit(prompt_of(5, rows, V), params({{}, 2})));
                leaves = true;
                return;
            }
            if (!first) first = t.requests.size(), read_at = Clock::now();
        };
        const auto took = other == Other::never ? std::chrono::milliseconds(50) : std::chrono::milliseconds(20000);
        const Clock::time_point begin = Clock::now(), received = begin - took;
        if (!last) {
            coming.emplace(sched, other == Other::later ? begin + std::chrono::hours(1) : received);
            sent.push_back(sched.submit(prompt_of(5, rows, V), params({{}, 2}), std::numeric_limits<size_t>::max(), 0, other == Other::longer ? Clock::now() : received));
        }
        std::thread runner([&] { sched.run(); });
        try {
            if (last) within_a_minute([&] { return leaves.load(); }, what + ": the last request's pass never retired");
            if (other == Other::sent || other == Other::longer || last) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                sent.push_back(sched.submit(prompt_of(3, rows, V), params({{}, 2})));
                coming.reset();
            }
            for (const auto& r : sent) collect(*r);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        const double waited = std::chrono::duration<double>(read_at - begin).count();
        std::cout << "arch-deepseek4: " << what << ": " << first << " prompts in the first pass, read after " << waited << " s\n";
        if (first != sent.size() || waited > 15) failed += "\n  " + what + ": " + std::to_string(first) + " prompts in the first pass, read after " + std::to_string(waited) + " s";
        ++checks;
    }
    // A paused reply waits for no prompt on its way: it resumes in the round that lets the replies before it go, though a prompt came in that round.
    if (held_case(4)) {
        const std::string what = "a paused reply and a prompt sent as the replies before it leave";
        using Clock = server::Request::Clock;
        const std::vector<Req> asks{{prompt_of(5, 5, V)}, {prompt_of(3, 500, V), 500}, {prompt_of(9, 6, V)}};
        infer::PlacedModel placed = made(size_t(13) << 23, 16, 1, 1, 0, 4, 0, 64);
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, seqs, 64, 1, false, 0, nullptr, 0, false);
        server::Scheduler& sched = *on_heap;
        std::vector<std::shared_ptr<server::Request>> sent;
        for (const Req& a : asks) sent.push_back(sched.submit(a.prompt, params(a)));
        std::shared_ptr<server::Request> late;
        std::optional<server::Scheduler::Coming> coming;
        Clock::time_point left{};
        double waited = 0;
        std::atomic<bool> resumed{false};
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            if (!late) {
                if (!sched.stats().pauses) return;
                coming.emplace(sched, Clock::now() - std::chrono::seconds(20));
                late = sched.submit(prompt_of(7, 6, V), params({{}, 2}));
                sent[0]->cancel(), sent[1]->cancel();
                left = Clock::now();
            } else if (!resumed && std::find(t.requests.begin(), t.requests.end(), sent[2].get()) != t.requests.end()) {
                waited = std::chrono::duration<double>(Clock::now() - left).count();
                resumed = true;
            }
        };
        std::thread runner([&] { sched.run(); });
        try {
            within_a_minute([&] { return resumed.load(); }, what + ": it never resumed");
            coming.reset();
            sent[2]->cancel();
            collect(*late);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        std::cout << "arch-deepseek4: " << what << ": resumed after " << waited << " s\n";
        if (waited > 15) failed += "\n  " + what + ": resumed after " + std::to_string(waited) + " s";
        ++checks;
    }
    // Replies in passes that hold a card longer than a layer of the prompt does, so many over two devices that some always wait at each: the prompt is read while they run, and they take no more of a card within its stages than their share.
    // They keep to the passes of its round until its last slice has left the last card, and once it is read their passes run on both cards at once.
    if (held_case(6)) for (const auto& [stages, prompt] : {std::pair<size_t, size_t>{2, 720}, {2, 208}, {1, 720}}) {
        const std::string what = "a prompt of " + std::to_string(prompt) + " rows beside replies slower than its layers over " + std::to_string(stages) + (stages > 1 ? " devices" : " device");
        const size_t in_flight = stages > 1 ? 9 : 0, running = stages > 1 ? 7 : 4;   // 0: what a server of one device keeps
        const size_t each = 28, soon = 10;   // a reply's tokens, and those of each from the prompt's sending by which it is read over two devices; the rest show the passes after it
        const Req late{prompt_of(3, prompt, V), 2};
        std::vector<Req> asks;
        for (uint32_t i = 0; i < running; ++i) asks.push_back({prompt_of(5 + i, 5, V), each});
        std::vector<Reply> want, got(asks.size());
        double alone_s = 0;
        const auto placed_as = [&] {
            infer::PlacedModel placed = made(13 << 19, 64, in_flight ? in_flight : 2, stages, 0, 8);
            for (const auto& d : cards) d->short_rows = 8, d->step_ms = 10, d->reply_ms = 60, d->columns = 1, d->layers = d->ended = L / stages;
            return placed;
        };
        {
            infer::PlacedModel placed = placed_as();
            const auto sent = std::chrono::steady_clock::now();
            want.push_back(replies(*placed.model, tok, {late}, in_flight)[0]);
            alone_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - sent).count();
        }
        for (const Req& r : asks) want.push_back(alone(r));
        infer::PlacedModel placed = placed_as();
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, 8, 64, in_flight, false, 0, nullptr, 0, false);
        server::Scheduler& sched = *on_heap;
        // The scheduler's thread's, read once it has ended: the replies' tokens before the prompt was sent, which follow from how many of them the first pass found, then until it was read and after it.
        std::atomic<bool> asked{false};
        size_t before = 0, until = 0, after = 0;
        size_t first_passes = 0, beside_passes = 0, beside_tokens = 0;   // the replies' passes from its sending until its first slice, and theirs and their tokens from there until it was read
        SlowHeld::Log log;
        for (const auto& d : cards) d->log = &log;
        SlowHeld::Clock::time_point read_at{};
        bool whole = false, begun_read = false;
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            size_t tokens = 0;
            for (size_t e = 0; e < t.requests.size(); ++e) {
                tokens += t.requests[e]->prompt_tokens() != prompt;
                begun_read = begun_read || t.requests[e]->prompt_tokens() == prompt;
            }
            if (begun_read && !whole && tokens) ++beside_passes, beside_tokens += tokens;
            else if (asked && !begun_read && tokens) ++first_passes;
            for (size_t e = 0; e < t.requests.size(); ++e) {
                if (t.requests[e]->prompt_tokens() != prompt) ++(whole ? after : asked ? until : before);
                else if (!whole && t.from[e] + t.rows[e] >= prompt) whole = true, read_at = SlowHeld::Clock::now();
            }
        };
        std::thread runner([&] { sched.run(); });
        Reply read;
        try {
            std::vector<std::shared_ptr<server::Request>> sent;
            for (const Req& r : asks) sent.push_back(sched.submit(r.prompt, params(r)));
            // Five tokens each, after which their passes are priced: before that a server packs them by the decode columns alone.
            for (size_t i = 0; i < 5 * asks.size(); ++i) {
                server::Request::Token t;
                require(sent[i % asks.size()]->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id, what + ": a reply gave no token");
                got[i % asks.size()].push_back(t);
            }
            for (const auto& d : cards) d->meets = true;
            const auto begun = std::chrono::steady_clock::now();
            asked = true;
            read = collect(*sched.submit(late.prompt, params(late)));
            std::cout << "arch-deepseek4: " << what << ": read in " << std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count() << " s against " << alone_s << " alone\n";
            for (size_t i = 0; i < asks.size(); ++i) {
                const Reply rest = collect(*sent[i]);
                got[i].insert(got[i].end(), rest.begin(), rest.end());
            }
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        same(want[0], read, what);
        for (size_t i = 0; i < asks.size(); ++i) same(want[1 + i], got[i], what + ", reply " + std::to_string(i));
        std::cout << "arch-deepseek4: " << what << ": " << before << " replies' tokens before it was sent, " << until << " until it was read and " << after << " after\n";
        if (stages > 1 && until > soon * running) failed += "\n  " + what + ": it was read " + std::to_string(until) + " of the replies' tokens after it was sent, over " + std::to_string(soon * running);
        // The plan of one card and its 4 stages (docs/TESTS.md): 4 passes until the first slice, 7 from there, and one more for each stage that stood.
        const size_t to_first = 4 + cards[0]->stood_first, to_read = 7 + std::min<size_t>(cards[0]->stood_for, 3);
        std::cout << "arch-deepseek4: " << what << ": " << first_passes << " replies' passes from its sending until its first slice with " << cards[0]->stood_first << " stood for, and " << beside_passes << " from there until it was read with " << cards[0]->stood_for << " stood for\n";
        if (stages == 1 && first_passes > to_first) failed += "\n  " + what + ": its first slice came " + std::to_string(first_passes) + " of the replies' passes after it was sent, over " + std::to_string(to_first);
        if (stages == 1 && beside_passes > to_read) failed += "\n  " + what + ": it was read " + std::to_string(beside_passes) + " of the replies' passes after its first slice, over " + std::to_string(to_read);
        // A pass costs these cards the same whatever its rows, so the replies share one beside the prompt, however few columns a decode kernel reads a weight for.
        std::cout << "arch-deepseek4: " << what << ": " << beside_tokens << " replies' tokens in " << beside_passes << " passes between its slices\n";
        if (stages > 1 && beside_tokens < 2 * beside_passes) failed += "\n  " + what + ": the replies went in " + std::to_string(beside_passes) + " passes of " + std::to_string(beside_tokens) + " tokens between its slices";
        SlowHeld::Clock::time_point left_first{};
        for (const auto& step : log.ran)
            if (step.held && step.card == cards[0].get()) left_first = std::max(left_first, step.ended);
        size_t tail_steps = 0, tail_rows = 0;
        for (const auto& step : log.ran)
            if (!step.held && step.card == cards[0].get() && step.begun > left_first && step.begun < read_at) ++tail_steps, tail_rows += step.rows;
        std::cout << "arch-deepseek4: " << what << ": " << tail_rows << " replies' rows in " << tail_steps << " steps on the first card from its last slice's end there until it was read\n";
        if (stages > 1 && (!tail_steps || 4 * tail_rows < 3 * running * tail_steps)) failed += "\n  " + what + ": the replies went in steps of " + std::to_string(tail_rows) + " rows in " + std::to_string(tail_steps) + " once it had left the first card";
        double busy = 0;
        SlowHeld::Clock::time_point last = read_at;
        for (const auto& step : log.ran)
            if (step.begun > read_at) busy += std::chrono::duration<double>(step.ended - step.begun).count(), last = std::max(last, step.ended);
        const double took = std::chrono::duration<double>(last - read_at).count();
        std::cout << "arch-deepseek4: " << what << ": after it the replies' steps took " << busy << " s of the cards in " << took << " s\n";
        if (stages > 1 && took > 0.75 * busy) failed += "\n  " + what + ": after it the replies' passes ran one after the other, " + std::to_string(busy) + " s of steps in " + std::to_string(took) + " s";
        for (size_t s = 0; s < stages; ++s) {
            const SlowHeld& d = *cards[s];
            const std::string held = "the replies held card " + std::to_string(s) + " for " + std::to_string(d.other_ms) + " ms within the prompt's " + std::to_string(d.prompt_stages) + " stages, at most " + std::to_string(d.longest_ms) + " ms at once, and it " + std::to_string(d.own_ms) + " ms and " + std::to_string(d.stood_ms) + " ms more until one of their passes came, none to " + std::to_string(d.unmet) + ", a waiting one refused " + std::to_string(d.refused) + " times, " + std::to_string(d.kept_back) + " past its share";
            std::cout << "arch-deepseek4: " << what << ": " << held << "\n";
            // A stage lets its first pass in at once, and each after it once the prompt had as long as the one before.
            if (d.other_ms > 1.1 * d.own_ms + d.prompt_stages * d.longest_ms || !d.longest_ms || d.unmet || d.kept_back) failed += "\n  " + what + ": " + held;
        }
        ++checks;
    }
    // Prompts that wait together beside replies are read in one held pass where their rows fit in one, as without replies, and not in a pass each, which would pull the same experts again.
    if (held_case(6)) for (const size_t stages : {1, 2}) {
        const std::string what = "three prompts sent in one moment beside replies over " + std::to_string(stages) + (stages > 1 ? " devices" : " device");
        const size_t in_flight = stages > 1 ? 6 : 0;   // 0: what a server of one device keeps
        const std::vector<Req> late{{prompt_of(3, 20, V), 4}, {prompt_of(4, 21, V), 4}, {prompt_of(7, 23, V), 4}}, asks{{prompt_of(5, 5, V), 40}, {prompt_of(6, 5, V), 40}};
        std::vector<Reply> want, got;
        for (const auto* reqs : {&asks, &late})
            for (const Req& r : *reqs) want.push_back(alone(r));
        infer::PlacedModel placed = made(size_t(1) << 30, ubatch, in_flight ? in_flight : 2, stages, 0, 8);
        for (const auto& d : cards) d->short_rows = 8, d->step_ms = 2, d->reply_ms = 4, d->columns = 1, d->layers = d->ended = L / stages;
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, 8, ubatch, in_flight, false, 0, nullptr, 0, false);
        server::Scheduler& sched = *on_heap;
        // The scheduler's thread stands in a retirement while the three are sent, so one round sees them all.
        std::atomic<int> gate{0};   // 1 asked, 2 standing, 3 sent
        size_t read_passes = 0, read_rows = 0;
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            size_t rows = 0;
            for (size_t e = 0; e < t.requests.size(); ++e)
                if (t.requests[e]->prompt_tokens() >= 20 && t.from[e] < t.requests[e]->prompt_tokens()) rows += t.rows[e];
            read_passes += rows > 0, read_rows += rows;
            int asked = 1;
            if (!gate.compare_exchange_strong(asked, 2)) return;
            within_a_minute([&] { return gate.load() == 3; }, what + ": they were not sent");
        };
        std::thread runner([&] { sched.run(); });
        try {
            std::vector<std::shared_ptr<server::Request>> sent;
            for (const Req& r : asks) sent.push_back(sched.submit(r.prompt, params(r)));
            got.resize(asks.size());
            // Five tokens each, after which their passes are priced.
            for (size_t i = 0; i < 5 * asks.size(); ++i) {
                server::Request::Token t;
                require(sent[i % asks.size()]->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id, what + ": a reply gave no token");
                got[i % asks.size()].push_back(t);
            }
            gate = 1;
            within_a_minute([&] { return gate.load() == 2; }, what + ": no pass retired");
            for (const Req& r : late) sent.push_back(sched.submit(r.prompt, params(r)));
            gate = 3;
            got.resize(sent.size());
            for (size_t i = sent.size(); i-- > 0;) {
                const Reply rest = collect(*sent[i]);
                got[i].insert(got[i].end(), rest.begin(), rest.end());
            }
        } catch (...) {
            gate = 3;
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        for (size_t i = 0; i < want.size(); ++i) same(want[i], got[i], what + ", request " + std::to_string(i));
        std::cout << "arch-deepseek4: " << what << ": " << read_rows << " rows read in " << read_passes << " passes\n";
        if (read_passes != 1) failed += "\n  " + what + ": they were read in " + std::to_string(read_passes) + " passes, not one";
        ++checks;
    }
    // Four short prompts in one moment on one device: those that come while the first is read wait for its end and share the next pass, as a pass each beside it would pull the same experts again.
    if (held_case(6)) {
        const std::string what = "four short prompts sent in one moment";
        const std::vector<Req> asks{{prompt_of(3, 12, V), 4}, {prompt_of(4, 13, V), 4}, {prompt_of(5, 14, V), 4}, {prompt_of(7, 15, V), 4}};
        infer::PlacedModel placed = made(13 << 19, 64, 2, 1, 0, 8);
        for (const auto& d : cards) d->short_rows = 8, d->step_ms = 4, d->reply_ms = 4, d->columns = 1, d->layers = d->ended = L;
        const auto on_heap = std::make_unique<server::Scheduler>(*placed.model, tok, 8, 64, 0, false, 0, nullptr, 0, false);
        server::Scheduler& sched = *on_heap;
        size_t read_passes = 0;
        sched.on_retire = [&](const server::Scheduler::Retired& t) {
            bool reads = false;
            for (size_t e = 0; e < t.requests.size(); ++e) reads = reads || t.from[e] < t.requests[e]->prompt_tokens();
            read_passes += reads;
        };
        std::thread runner([&] { sched.run(); });
        std::vector<Reply> got(asks.size());
        try {
            std::vector<std::shared_ptr<server::Request>> sent;
            for (const Req& r : asks) sent.push_back(sched.submit(r.prompt, params(r)));
            for (size_t i = 0; i < sent.size(); ++i) got[i] = collect(*sent[i]);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        for (size_t i = 0; i < asks.size(); ++i) same(alone(asks[i]), got[i], what + ", request " + std::to_string(i));
        std::cout << "arch-deepseek4: " << what << ": " << read_passes << " passes read them\n";
        if (read_passes > 2) failed += "\n  " + what + ": " + std::to_string(read_passes) + " passes read them, more than two";
        ++checks;
    }
    require(failed.empty(), "a prompt or a reply waits for a held one:" + failed);
    if (!run_part) std::cout << "arch-deepseek4: short prompts sent beside a 256-row held prompt at any of two or four stages are read before it, with their replies alone, and either side can be cancelled\n";
}

// A SlowHeld that applies every lend to its layers' lists and, before each slotted step, fills the slots the layer lists with NaN, as pulls of other experts would leave them, so rows in a slot some layer still lists are lost.
struct RoomCache : SlowHeld {
    std::map<uint32_t, std::vector<uint32_t>> lists;   // by pool tag, the slots its layer lists
    std::set<const void*> stacks;                      // the slot stacks the steps ran over
    std::set<uint32_t> out;                            // the pool's slots no layer lists
    size_t rooms = 0, back = 0, slots = 0;             // the lends that took slots from every list, the returns of them and the most slots out
    size_t waiting = 0;                                // the slotted steps of no held pass while slots are out, after the held pass's last step here
    size_t held_open = 0;                              // the layers a held pass has still to end here
    size_t from_slots = 0, crossed = 0;                // the gathers for a head and the copies whose source lies in a slot stack
    enum Kind { room_taken, layer_opened, layer_closed, room_returned };
    Kind fail = room_taken;                            // the kind of expert_lend that throws before recording anything
    size_t fails = 0, failed = 0;                      // how many of that kind throw from now on, and how many have
    std::function<void(const backend::MoeStep&)> on_step;   // called as a slotted step comes
    // Six blocks whatever the budget, which bounds the rows a pass holds and may so be less than a block a sequence.
    std::unique_ptr<backend::BlockKVStorage> kv_alloc(size_t layers, size_t heads, size_t dim, size_t, backend::KVType k, backend::KVType v, const std::vector<size_t>& auxiliary,
                                                 const std::vector<backend::AuxiliaryPool>& pools, const std::vector<backend::KVShape>& shapes) override {
        return SlowHeld::kv_alloc(layers, heads, dim, 6 * kv_layout().block_tokens, k, v, auxiliary, pools, shapes);
    }
    void clear() { rooms = back = slots = waiting = from_slots = crossed = 0; }
    size_t widest = 0;                                 // the bytes of the largest buffer the device made
    backend::BufferPtr alloc(size_t bytes, backend::Memory where = backend::Memory::device) override {
        if (where == backend::Memory::device) widest = std::max(widest, bytes);
        return SlowHeld::alloc(bytes, where);
    }
    void moe_step(const backend::MoeStep& m, backend::Slice h, backend::Slice y, size_t nin, size_t rows, backend::RowRuns runs, backend::Dtype dtype) override {
        if (m.slots) {
            if (on_step) on_step(m);
            const backend::ExpertSlots& c = *m.slots;
            if (!lists.count(c.tag))
                for (size_t v = 0; v < c.usable(); ++v) lists[c.tag].push_back(uint32_t(c.home(v)));
            require(lists[c.tag].size() == c.usable(), "a step's view is not the list its device was given");
            waiting += m.held == backend::HeldStep::none && !out.empty() && !held_open;
            if (m.held == backend::HeldStep::last && held_open) --held_open;
            for (const auto& stack : c.stack) {
                stacks.insert(stack.dst);
                for (const uint32_t s : lists[c.tag]) std::memset((uint8_t*)stack.dst->host_ptr() + s * stack.stride, 0xff, stack.stride);
            }
        }
        SlowHeld::moe_step(m, h, y, nin, rows, runs, dtype);
    }
    // A lend by where its slots go: out of every list, back from there, or into the list of the layer it is called for, which it makes longer.
    Kind kind_of(const backend::ExpertSlots& c, const backend::ExpertLend& d) const {
        const auto listed = [&](uint32_t s) { return std::any_of(d.lists.begin(), d.lists.end(), [&](const backend::ExpertLend::List& l) { return std::binary_search(l.slots.begin(), l.slots.end(), s); }); };
        if (!listed(d.slots.at(0))) return room_taken;
        if (out.count(d.slots.at(0))) return room_returned;
        const auto own = std::find_if(d.lists.begin(), d.lists.end(), [&](const backend::ExpertLend::List& l) { return l.tag == c.tag; });
        return own != d.lists.end() && own->slots.size() > (lists.count(c.tag) ? lists.at(c.tag).size() : c.dealt.size()) ? layer_opened : layer_closed;
    }
    void expert_lend(const backend::ExpertSlots& c, const backend::ExpertLend& d) override {
        if (fails && kind_of(c, d) == fail) {
            --fails, ++failed;
            throw std::runtime_error("a planted expert_lend failure");
        }
        d.words(c);
        for (const backend::ExpertLend::List& l : d.lists) lists[l.tag] = l.slots;
        const size_t before = out.size();
        for (const uint32_t s : d.slots) {
            const bool listed = std::any_of(d.lists.begin(), d.lists.end(), [&](const backend::ExpertLend::List& l) { return std::binary_search(l.slots.begin(), l.slots.end(), s); });
            if (listed) out.erase(s);
            else out.insert(s);
        }
        rooms += out.size() > before, back += out.size() < before;
        if (out.size() > before) held_open = c.pool_layers();
        slots = std::max(slots, out.size());
    }
    void gather_rows(backend::Slice dst, backend::CSlice src, size_t width, const uint32_t* rows, size_t count) override {
        from_slots += stacks.count(src.buffer);
        SlowHeld::gather_rows(dst, src, width, rows, count);
    }
    void copy(backend::Buffer& dst, size_t dst_off, const backend::Buffer& src, size_t src_off, size_t bytes) override {
        crossed += stacks.count(&src);
        SlowHeld::copy(dst, dst_off, src, src_off, bytes);
    }
};

// A held pass over the host tier keeps its rows in expert slots its devices lend, which the device's counts and the tier's prove, and gives the bits of every expert resident (docs/TESTS.md, arch-deepseek4).
void held_room(const std::string& path) {
    const gguf::GGUFModel file = gguf::read_gguf(path);
    const infer::ModelWeights w = infer::gguf_weights(file);
    const bpe::Tokenizer tok(file);
    const size_t V = golden["vocab_size"], L = golden["n_layers"], X = golden["n_routed_experts"], ubatch = 4, held = 48, room = size_t(1) << 30;
    size_t expert_bytes = 0;
    for (const auto& t : w.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / X;
    struct Run {
        std::vector<std::shared_ptr<RoomCache>> cards;
        std::unique_ptr<infer::LoadedModel> loaded;
    };
    infer::ModelOptions options;
    options.dtype = backend::Dtype::f32;
    options.kv_k = options.kv_v = backend::KVType::f32;
    options.kv_tokens = held;
    options.state_slots = 3;
    // A load whose slots hold every expert, or one short of it a layer, whose passes hold `held` rows in slots every card lends.
    const auto load = [&](size_t n, bool lends, size_t rounds = 1, size_t kv = 0) {
        Run r;
        options.kv_tokens = kv ? kv : held;
        std::vector<backend::BackendPtr> devices;
        infer::PlacementRequest request;
        for (size_t i = 0; i < n; ++i) {
            r.cards.push_back(std::make_shared<RoomCache>());
            r.cards.back()->room = room, r.cards.back()->step_ms = 0;
            devices.push_back(r.cards.back());
            request.names.push_back(std::string(1, char('a' + i)));
            request.shares.push_back(1);
        }
        request.dtype = backend::Dtype::f32;
        request.ubatch = (int)ubatch;
        request.cpu_moe = -1;
        request.expert_cache = lends ? L * (X - 1) * expert_bytes : size_t(1) << 28;
        if (rounds > 1) request.rounds = rounds;
        request.slots = 3;
        request.decode_rows = 3;
        r.loaded = infer::load_model(path, devices, request, options, {}, infer::LoadMode::mapped);
        require(!lends || ((!kv ? r.loaded->model->prefill_batch() == held : r.loaded->model->prefill_batch() >= held) && r.loaded->plan.find("in expert slots of " + std::to_string(n) + " devices") != std::string::npos), "the placement lends no slots on " + std::to_string(n) + " devices:\n" + r.loaded->plan);
        return r;
    };
    // Whether the last pass on each card had its rows in slots: `passes` rooms a card, all back, read there by the crossing or the head.
    const auto lent = [&](const Run& r, size_t passes, const std::string& what) {
        for (size_t d = 0; d < r.cards.size(); ++d) {
            const RoomCache& c = *r.cards[d];
            require(c.rooms == passes && c.back == passes && c.out.empty() && c.slots, what + ": card " + std::to_string(d) + " lent " + std::to_string(c.rooms) + " rooms and got " + std::to_string(c.back) + " back, not " + std::to_string(passes));
            require(d + 1 < r.cards.size() ? c.crossed > 0 : c.from_slots > 0, what + ": no row left card " + std::to_string(d) + " from a lent slot");
        }
    };
    const auto ids_of = [&](uint32_t seed, size_t n) { return prompt_of(seed, n, uint32_t(V)); };
    // A server reads a prompt of 40 rows in one pass alone, and beside replies, whose experts need the slots its rows would take, in narrower ones; it gives the same reply both ways.
    {
        const Run r = load(1, true, 1, 96);
        r.cards[0]->reply_ms = 2;
        // The device's part of the picks: each step of replies picks every expert, so they need more slots than the pool has.
        r.cards[0]->on_step = [](const backend::MoeStep& m) {
            if (m.held != backend::HeldStep::none || !m.slots->picks.buffer) return;
            const size_t n = m.slots->n_expert;
            backend::ExpertTier::Rows of[1 + backend::kExpertTurns];
            for (backend::ExpertTier::Rows& row : of) row = {uint32_t(n * backend::ExpertTier::kPick), 1};
            m.slots->tier->tell(m.slots->tier_layer, (uint64_t(2) << backend::kExpertTurns) - 1, of);
            uint32_t* const table = (uint32_t*)const_cast<void*>(m.slots->picks.buffer->host_ptr()) + m.slots->picks.offset;
            for (size_t at = 0; at < backend::ExpertSlots::answers_at(n); ++at) count_picks(table[at], backend::ExpertTier::kPick);
        };
        const Req late{prompt_of(3, 40, uint32_t(V)), 4};
        size_t widest[2] = {0, 0};
        Reply read[2];
        for (const bool beside : {false, true}) {
            server::Scheduler sched(*r.loaded->model, tok, 3, 64, 2, false, 0, nullptr, 0, false);
            // The scheduler's thread stands in the first retirement that has seen a decoded row of both replies until the prompt is sent, so it is read beside them however slow this thread is.
            std::atomic<bool> sent{!beside};
            std::set<const server::Request*> replying;
            sched.on_retire = [&, beside](const server::Scheduler::Retired& t) {
                for (size_t e = 0; e < t.requests.size(); ++e) {
                    if (t.extent[e] > 1) widest[beside] = std::max(widest[beside], t.rows[e]);
                    if (t.from[e] >= t.requests[e]->prompt_tokens()) replying.insert(&*t.requests[e]);
                }
                if (replying.size() == 2) within_a_minute([&] { return sent.load(); }, "the prompt beside two replies was not sent");
            };
            std::thread runner([&] { sched.run(); });
            try {
                std::vector<std::shared_ptr<server::Request>> running;
                for (uint32_t i = 0; beside && i < 2; ++i) {
                    server::SampleParams p = params_of({{}, 20});
                    p.ignore_eos = true;
                    running.push_back(sched.submit(prompt_of(5 + i, 5, uint32_t(V)), p));
                }
                for (const auto& q : running) {
                    server::Request::Token t;
                    require(q->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id, "a reply beside a prompt in lent slots gave no token");
                }
                server::SampleParams p = params_of(late);
                p.ignore_eos = true;
                const auto prompt = sched.submit(late.prompt, p);
                sent = true;
                read[beside] = collect(*prompt);
                for (const auto& q : running) collect(*q);
            } catch (...) {
                sent = true;
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
        }
        const std::string said = "a prompt of 40 rows was read in passes of up to " + std::to_string(widest[0]) + " rows alone and " + std::to_string(widest[1]) + " beside two replies";
        std::cout << "arch-deepseek4: " << said << "\n";
        require(widest[0] == 40 && widest[1] <= ubatch + 1, said);
        same(read[0], read[1], "a prompt read in lent slots beside two replies");
        ++checks;
        // Nor does a prompt's pass beside a reply end for one that waits where the next pass beside it cannot read both (Scheduler::enters).
        const std::string what = "two prompts of a ubatch beside a reply that needs every slot";
        server::Scheduler sched(*r.loaded->model, tok, 3, 64, 2, false, 0, nullptr, 0, false);
        sched.stage_ms = [](size_t, const server::PassWork& w) { return w.chunks.empty() ? 1.0 : 60000 + double(w.chunk_rows()); };
        std::atomic<size_t> beside{0};   // the rows a pass takes beside the reply
        sched.on_retire = [&](const server::Scheduler::Retired&) { beside = r.loaded->model->pass_rows(); };
        std::thread runner([&] { sched.run(); });
        size_t stops = 0;
        try {
            const auto ask = [&](uint32_t seed, size_t rows, int cap) {
                server::SampleParams p = params_of({{}, cap});
                p.ignore_eos = true;
                return sched.submit(prompt_of(seed, rows, uint32_t(V)), p);
            };
            for (const size_t rows : {8, 24}) collect(*ask(uint32_t(rows), rows, 1));
            within_a_minute([&] { return prices_measured(sched, 2); }, what + ": the prompts read alone were never measured");
            require(prompts_priced(sched), what + ": two sizes measured give no price");
            r.cards[0]->short_rows = ubatch - 1, r.cards[0]->step_ms = 150;
            const auto reply = ask(5, 1, 60);
            server::Request::Token t;
            for (size_t i = 0; i < 3; ++i) require(reply->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id, what + ": the reply gave no token");
            require(beside == ubatch && r.loaded->model->prefill_batch() >= 2 * ubatch, what + ": a pass takes " + std::to_string(beside) + " rows");
            const size_t steps = r.cards[0]->chunk_steps;
            const auto first = ask(6, ubatch, 2);
            within_a_minute([&] { return r.cards[0]->chunk_steps > steps; }, what + ": the first was never read");
            const auto second = ask(7, ubatch, 2);
            collect(*first), collect(*second);
            stops = sched.stats().prompt_stops;
            require(stops || reply->finish().empty(), what + ": the reply ended before the prompts did");
            reply->cancel();
            collect(*reply);
        } catch (...) {
            sched.stop();
            runner.join();
            throw;
        }
        sched.stop();
        runner.join();
        r.cards[0]->short_rows = 0, r.cards[0]->step_ms = 0;
        std::cout << "arch-deepseek4: " << what << ": " << stops << " stops\n";
        require(!stops, what + ": the first one's pass stopped, though the next reads one of them");
        ++checks;
    }
    // A prompt that ends inside a ubatch, then decode steps.
    const auto reply = [&](const Run& r, size_t n) {
        const std::vector<uint32_t> ids = ids_of(3, held);
        for (const auto& c : r.cards) c->clear();
        std::vector<float> out = r.loaded->model->prefill(std::vector<uint32_t>(ids.begin(), ids.begin() + std::ptrdiff_t(n)));
        for (size_t i = n; i < held; ++i) {
            const float* row = r.loaded->model->step(&ids[i], 1);
            out.insert(out.end(), row, row + V);
        }
        r.loaded->model->reset();
        return out;
    };
    // Two sequences' prompts in one pass, every row's logits wanted, so the head reads rows of every piece.
    const auto both = [&](const Run& r) {
        infer::Model& m = *r.loaded->model;
        const std::vector<uint32_t> a = ids_of(5, 22), b = ids_of(7, 19);
        for (const auto& c : r.cards) c->clear();
        infer::Sequence s = m.make_sequence(), t = m.make_sequence();
        infer::ExecContext ctx;
        infer::BatchEntry e[2] = {{&s, a.data(), a.size(), true}, {&t, b.data(), b.size(), true}};
        for (infer::BatchEntry& x : e) x.every_logits = true, x.extent = x.n;
        m.forward(ctx, e, 2);
        std::vector<float> out;
        for (size_t i = 0; i < a.size() + b.size(); ++i) out.insert(out.end(), ctx.logits(i), ctx.logits(i) + V);
        return out;
    };
    const auto equal = [&](const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float)); };
    const Run whole = load(1, false);
    const std::vector<float> want_both = both(whole);
    std::map<size_t, std::vector<float>> want;
    for (const size_t n : {size_t(7), size_t(20), size_t(41), size_t(44)}) want[n] = reply(whole, n);
    require(!whole.cards[0]->rooms, "a load with every expert in slots lent some");
    size_t slots = 0;
    for (const size_t n : {size_t(1), size_t(2)}) {
        const std::string on = " on " + std::to_string(n) + " cards";
        const Run r = load(n, true);
        for (const auto& [rows, bits] : want) {
            const std::string what = "a " + std::to_string(rows) + "-row prompt" + on;
            require(equal(reply(r, rows), bits), what + " whose rows lie in lent slots does not give the bits of every expert resident");
            lent(r, 1, what);
            slots = std::max(slots, r.cards[0]->slots);
        }
        const std::string what = "two prompts in a pass, every row's logits wanted," + on;
        require(equal(both(r), want_both), what + " do not give the bits of every expert resident");
        lent(r, 1, what);
    }
    // Two stage rounds give each card two stages, whose rows take a room each and cross back to a card that has had its room returned.
    {
        const Run r = load(2, true, 2);
        require(r.loaded->model->stage_count() == 4, "two rounds over two cards are " + std::to_string(r.loaded->model->stage_count()) + " stages, not 4");
        for (const auto& [rows, bits] : want) {
            const std::string what = "a " + std::to_string(rows) + "-row prompt in two rounds over two cards";
            require(equal(reply(r, rows), bits), what + " whose rows lie in lent slots does not give the bits of every expert resident");
            lent(r, 2, what);
        }
    }
    // Whether every lent slot is back in its layer's list.
    const auto all_back = [&](const Run& r) {
        return std::all_of(r.cards.begin(), r.cards.end(), [&](const auto& c) {
            return c->out.empty() && c->rooms == c->back && std::all_of(c->lists.begin(), c->lists.end(), [&](const auto& l) { return l.second.size() == X - 1; });
        });
    };
    // Between two groups a chunk's stage takes every pass that waits, and a held one's the next only once it had the device as long as the last: here for nothing since a pass of 5 ms.
    for (const bool holds : {false, true}) {
        const Run r = load(1, holds);
        infer::Model& m = *r.loaded->model;
        RoomCache& card = *r.cards[0];
        const std::vector<uint32_t> a = ids_of(5, holds ? 41 : ubatch);
        infer::Sequence s = m.make_sequence();
        infer::ExecContext ctx;
        m.reserve_passes(ctx, 1, holds ? held : ubatch, 1);
        infer::BatchEntry x{&s, a.data(), a.size(), true};
        x.extent = x.n;
        m.begin_pass(ctx, 0, &x, 1, 0);
        m.prepare_pass_stage(ctx, 0, 0);
        require(!m.record_pass_stage(ctx, 0, 0, 1) && m.pass_held(ctx, 0) == holds, "a group ended its stage, or its pass is not the kind asked for");
        card.reply_ms = 5;
        size_t let = 0;
        const infer::Model::Between between{[] { return true; }, [] { return size_t(0); }, [&] { ++let, card.charge(5), card.submit(); }, 0.5};
        for (size_t i = 0; i < 3; ++i) m.pass_between(ctx, 0, between);
        card.reply_ms = 0;
        require(let == (holds ? 1u : 3u), std::string(holds ? "a held pass's" : "a chunk's") + " stage took " + std::to_string(let) + " of three passes that waited");
        m.abort_pass(ctx, 0);
    }
    // A held pass aborted with a stage partly recorded, its first or one after a committed stage, returns its slots, and the next pass has its room and its bits.
    for (const size_t stage : {size_t(0), size_t(1)}) {
        const std::string what = "a held pass aborted after the first layer group of stage " + std::to_string(stage);
        const Run r = load(2, true);
        infer::Model& m = *r.loaded->model;
        const std::vector<uint32_t> a = ids_of(5, 41);
        infer::Sequence s = m.make_sequence();
        infer::ExecContext ctx;
        m.reserve_passes(ctx, 1, held, 1);
        infer::BatchEntry x{&s, a.data(), a.size(), true};
        x.extent = x.n;
        m.begin_pass(ctx, 0, &x, 1, 0);
        if (stage) m.run_pass_stage(ctx, 0, 0);
        m.prepare_pass_stage(ctx, 0, stage);
        require(!m.record_pass_stage(ctx, 0, stage, 1), what + ": the group ended its stage");
        require(!r.cards[stage]->out.empty(), what + ": no slot was out");
        m.abort_pass(ctx, 0);
        for (const auto& c : r.cards) {
            require(c->out.empty() && c->rooms == c->back, what + " left slots out");
            for (const auto& [tag, list] : c->lists) require(list.size() == X - 1, what + " left layer " + std::to_string(tag) + " with " + std::to_string(list.size()) + " slots");
        }
        require(equal(reply(r, 41), want[41]), what + ": the next pass does not give the bits of every expert resident");
        lent(r, 1, what + ", the next pass");
    }
    // A reply's pass formed while the held pass's thread takes and gives back its room: the lookup ids it starts reading touch none of the rows the thread lays, which ThreadSanitizer holds (docs/TESTS.md, arch-deepseek4).
    {
        const std::string what = "a held pass recorded while a reply's pass is formed";
        const Run r = load(2, true);
        infer::Model& m = *r.loaded->model;
        const std::vector<uint32_t> a = ids_of(3, held), b = ids_of(7, 1);
        infer::ExecContext ctx;
        m.reserve_passes(ctx, 2, held, 2, 1);
        require(m.apart_rows(ctx) > 0, what + ": no second scratch set");
        for (size_t round = 0; round < 8; ++round) {
            infer::Sequence s = m.make_sequence(), t = m.make_sequence();
            infer::BatchEntry x{&s, a.data(), 41, true}, y{&t, b.data(), 1, true};
            x.extent = x.n;
            m.begin_pass(ctx, 0, &x, 1, 0);
            for (size_t stage = 0; stage < m.stage_count(); ++stage) {
                m.prepare_pass_stage(ctx, 0, stage);
                std::exception_ptr failed;
                std::thread recorder([&] {
                    try { m.record_pass_stage(ctx, 0, stage); } catch (...) { failed = std::current_exception(); }
                });
                try { m.begin_pass(ctx, 1, &y, 1, 1, true); } catch (...) { recorder.join(); throw; }
                recorder.join();
                if (failed) std::rethrow_exception(failed);
                m.abort_pass(ctx, 1);
                m.commit_pass_stage(ctx, 0);
            }
            require(!std::memcmp(m.pass_logits(ctx, 0, 0), want[41].data(), V * sizeof(float)), what + " does not give the bits of every expert resident");
            m.end_pass(ctx, 0);
        }
        require(r.cards[0]->rooms >= 8 && all_back(r), what + ": a card kept or never lent its slots");
    }
    // A room the device refuses to take or to give back fails its pass, and the next pass has its room and its bits.
    for (const size_t n : {size_t(1), size_t(2)})
        for (size_t card = 0; card < n; ++card)
            for (const bool lasting : {false, true})
            for (const RoomCache::Kind kind : {RoomCache::room_taken, RoomCache::layer_opened, RoomCache::layer_closed, RoomCache::room_returned}) {
                // A lasting fault refuses every such call until its pass has ended, so a return stays undone and the next pass, a reply's step, takes the slots back itself.
                const bool undone = lasting && kind >= RoomCache::layer_closed;
                static const char* const kKinds[] = {"lend of a room", "open of a layer", "close of a layer", "return of a room"};
                const std::string what = std::string(lasting ? "a lasting failed " : "a failed ") + kKinds[kind] + " on card " + std::to_string(card) + " of " + std::to_string(n);
                const Run r = load(n, true);
                r.cards[card]->fail = kind, r.cards[card]->fails = lasting ? 1000 : 1;
                bool threw = false;
                try {
                    reply(r, 41);
                } catch (const std::runtime_error& e) {
                    threw = std::string(e.what()).find("planted expert_lend") != std::string::npos;
                }
                require(threw && r.cards[card]->failed > size_t(undone), what + " did not fail its pass, or not its return after it");
                r.cards[card]->fails = 0;
                for (const auto& c : r.cards) {
                    if (undone && c == r.cards[card]) continue;
                    require(c->out.empty(), what + " left slots out after its pass failed");
                    for (const auto& [tag, list] : c->lists) require(list.size() == X - 1, what + " left layer " + std::to_string(tag) + " with " + std::to_string(list.size()) + " slots");
                }
                if (undone) {
                    require(!all_back(r), what + " left nothing to take back");
                    const uint32_t one = ids_of(7, 1)[0];
                    infer::Model &m = *r.loaded->model, &w = *whole.loaded->model;
                    m.reset(), w.reset();
                    const float* got = m.step(&one, 1);
                    require(all_back(r), what + " kept slots lent past the next reply's step");
                    require(!std::memcmp(got, w.step(&one, 1), V * sizeof(float)), what + ": the next reply's step does not give the bits of every expert resident");
                    m.reset(), w.reset();
                }
                require(equal(reply(r, 41), want[41]), what + ": the next pass does not give the bits of every expert resident");
                if (!undone) lent(r, 1, what + ", the next pass");
                for (const auto& c : r.cards) {
                    require(c->out.empty(), what + " left slots out after the next pass");
                    for (const auto& [tag, list] : c->lists) require(list.size() == X - 1, what + " left layer " + std::to_string(tag) + " with " + std::to_string(list.size()) + " slots after the next pass");
                }
            }
    // A held pass fails inside an open layer: the next pass on the card, a reply's or a held one that waits for its scratch set, has the slots back before the failed one's undo.
    for (const bool reply : {false, true}) {
        const std::string what = std::string("a held pass that failed in an open layer before a ") + (reply ? "reply" : "held pass");
        const Run r = load(2, true);
        infer::Model& m = *r.loaded->model;
        RoomCache& c = *r.cards[0];
        const std::vector<uint32_t> a = ids_of(5, 22), b = ids_of(7, reply ? 1 : 19);
        infer::Sequence s = m.make_sequence(), t = m.make_sequence();
        infer::ExecContext ctx;
        m.reserve_passes(ctx, 2, held, 2, reply ? 1 : 0);
        infer::BatchEntry x{&s, a.data(), a.size(), true}, y{&t, b.data(), b.size(), true};
        x.extent = x.n, y.extent = y.n, y.reply = reply;
        m.begin_pass(ctx, 0, &x, 1, 0);
        m.begin_pass(ctx, 1, &y, 1, 1, reply);
        std::atomic<bool> begun{false}, coming{false}, failed{false};
        const auto until = [](const std::atomic<bool>& flag) {
            for (const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10); !flag && std::chrono::steady_clock::now() < end;) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        };
        c.on_step = [&](const backend::MoeStep& step) {
            if (step.held == backend::HeldStep::none || failed) return;
            begun = true;
            if (!reply) {
                until(coming);
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            failed = true;
            throw std::runtime_error("a planted step failure");
        };
        m.prepare_pass_stage(ctx, 0, 0);
        std::string second;
        const auto next = [&] {
            try { m.run_pass_stage(ctx, 1, 0); } catch (const std::exception& e) { second = e.what(); }
        };
        std::thread other;
        if (!reply) other = std::thread([&] {
            until(begun);
            coming = true;
            next();
        });
        bool threw = false;
        try { m.record_pass_stage(ctx, 0, 0); } catch (const std::exception&) { threw = true; }
        if (other.joinable()) other.join();
        c.on_step = nullptr;
        const bool out = !all_back(r);
        if (reply) next();
        const bool back = all_back(r);
        m.abort_pass(ctx, 0);
        require(threw && failed, what + " did not fail");
        require(second.empty(), what + " fails that one too: " + second);
        require(out, what + " had no slot out");
        require(!reply || back, what + " kept slots lent past the reply's stage");
        m.run_pass_stage(ctx, 1, 1);
        m.end_pass(ctx, 1);
        require(all_back(r), what + " left slots out");
    }
    // A server's held prompt that fails inside an open layer ends its request with every slot back, no held pass coming after it, and the server goes on.
    for (const size_t n : {size_t(1), size_t(2)})
        for (size_t card = 0; card < n; ++card) {
            const std::string what = "a server's held prompt that failed on card " + std::to_string(card) + " of " + std::to_string(n);
            const Run r = load(n, true);
            std::atomic<bool> failed{false};
            r.cards[card]->on_step = [&](const backend::MoeStep& step) {
                if (step.held != backend::HeldStep::none && !failed.exchange(true)) throw std::runtime_error("a planted step failure");
            };
            const Req q{ids_of(3, 22), 1};
            server::SampleParams greedy = params_of(q);
            greedy.ignore_eos = true;
            server::Scheduler sched(*r.loaded->model, tok, 1, 64, 1, false, 0, nullptr, 0, false);
            std::thread runner([&] { sched.run(); });
            std::string error;
            bool back = false;
            Reply after;
            try {
                const auto request = sched.submit(q.prompt, greedy);
                collect(*request, true);
                back = r.cards[card]->rooms == 1 && all_back(r);
                error = request->error();
                after = collect(*sched.submit(q.prompt, greedy));
            } catch (...) {
                sched.stop();
                runner.join();
                throw;
            }
            sched.stop();
            runner.join();
            require(failed && error.find("a planted step failure") != std::string::npos, what + " did not end its request with the error: " + error);
            require(back, what + " left slots out as its request ended");
            same(replies(*whole.loaded->model, tok, {q}, 1)[0], after, what + ", the next request");
        }
    // A reply decodes over two cards while a held prompt's rows wait in the first card's slots, then a second prompt's, until the test runs that prompt's second stage.
    // So the reply's steps pull into every slot still listed there, with no timing in it.
    {
        const std::vector<uint32_t> chat = ids_of(9, 10), prompts[2] = {ids_of(3, 41), ids_of(5, 22)};
        const auto pass = [&](infer::Model& m, infer::ExecContext& ctx, size_t slot, infer::Sequence& q, const uint32_t* ids, size_t n, bool step) {
            infer::BatchEntry e{&q, ids, n, true};
            e.extent = step ? 1 : n, e.reply = step;
            m.begin_pass(ctx, slot, &e, 1, slot, step);
        };
        const auto row = [&](infer::Model& m, infer::ExecContext& ctx, size_t slot) {
            const float* at = m.pass_logits(ctx, slot, 0);
            const std::vector<float> out(at, at + V);
            m.end_pass(ctx, slot);
            return out;
        };
        const auto run = [&](const Run& r, bool beside) {
            infer::Model& m = *r.loaded->model;
            // Alone each pass ends before the next begins, in the one slot a single device takes.
            const size_t stages = m.stage_count(), side = beside ? 1 : 0;
            infer::ExecContext ctx;
            m.reserve_passes(ctx, 1 + side, held, 1 + side, side);
            infer::Sequence q = m.make_sequence();
            std::vector<std::vector<float>> out;
            const auto step = [&](size_t i, size_t n) {
                pass(m, ctx, side, q, &chat[i], n, beside && n == 1);
                for (size_t s = 0; s < stages; ++s) m.run_pass_stage(ctx, side, s);
                out.push_back(row(m, ctx, side));
            };
            step(0, 4);
            size_t at = 4;
            for (const std::vector<uint32_t>& ids : prompts) {
                infer::Sequence t = m.make_sequence();
                pass(m, ctx, 0, t, ids.data(), ids.size(), false);
                m.run_pass_stage(ctx, 0, 0);
                if (beside) {
                    RoomCache& c = *r.cards[0];
                    require(!c.out.empty() && !c.held_open, "a held prompt's rows do not wait in the first card's slots after its stage there");
                    const size_t before = c.waiting;
                    for (size_t k = 0; k < 3; ++k) step(at++, 1);
                    require(c.waiting > before && !c.out.empty(), "no reply step ran on the first card while a prompt's rows waited in its slots");
                }
                for (size_t s = 1; s < stages; ++s) m.run_pass_stage(ctx, 0, s);
                out.push_back(row(m, ctx, 0));
                if (!beside)
                    for (size_t k = 0; k < 3; ++k) step(at++, 1);
            }
            if (beside) require(all_back(r), "prompts whose rows waited beside a reply left slots out");
            return out;
        };
        const std::vector<std::vector<float>> want_rows = run(whole, false), got_rows = run(load(2, true), true);
        // Alone a prompt's row comes before the three steps that run beside it on two cards.
        const size_t order[9] = {0, 2, 3, 4, 1, 6, 7, 8, 5};
        require(want_rows.size() == 9 && got_rows.size() == 9, "a prompt or a step beside waiting rows gave no logits");
        for (size_t i = 0; i < 9; ++i) require(equal(got_rows[i], want_rows[order[i]]), "output " + std::to_string(i) + " of a reply beside a prompt's waiting rows does not have the bits of every expert resident");
    }
    // The same through the server, two held prompts and a reply over two cards, the second slow; which steps fall beside waiting rows is the threads' timing here, so only the bits and the rooms are held.
    const std::vector<Req> reqs{{ids_of(9, 4), 12}, {ids_of(3, 12), 1}, {ids_of(5, 12), 1}};
    std::vector<Reply> alone, got(reqs.size());
    for (const Req& q : reqs) alone.push_back(replies(*whole.loaded->model, tok, {q}, 1)[0]);
    const Run r = load(2, true);
    r.cards[0]->short_rows = r.cards[1]->short_rows = ubatch, r.cards[1]->step_ms = 40;
    server::Scheduler sched(*r.loaded->model, tok, reqs.size(), 64, 3, false, 0, nullptr, 0, false);
    std::thread runner([&] { sched.run(); });
    try {
        std::vector<std::shared_ptr<server::Request>> sent;
        const auto send = [&](const Req& q) {
            server::SampleParams p = params_of(q);
            p.ignore_eos = true;
            sent.push_back(sched.submit(q.prompt, p));
        };
        send(reqs[0]);
        server::Request::Token t;
        require(sent[0]->next(t, server::Request::Clock::now() + std::chrono::seconds(60)) == server::Request::Next::id, "the reply beside held prompts gave no token");
        got[0].push_back(t);
        send(reqs[1]);
        within_a_minute([&] { return r.cards[1]->held_steps > 0; }, "the first held prompt never came to the second card");
        send(reqs[2]);
        for (size_t i = 0; i < sent.size(); ++i) {
            const Reply rest = collect(*sent[i]);
            got[i].insert(got[i].end(), rest.begin(), rest.end());
        }
    } catch (...) {
        sched.stop();
        runner.join();
        throw;
    }
    sched.stop();
    runner.join();
    for (size_t i = 0; i < reqs.size(); ++i) same(alone[i], got[i], "request " + std::to_string(i) + " beside held prompts in lent slots");
    require(r.cards[0]->rooms == 2 && r.cards[0]->back == 2 && r.cards[1]->back == 2, "the held prompts did not keep their rows in lent slots");
    std::cout << "arch-deepseek4: prompts of 7 to 44 rows keep their rows in up to " << slots << " lent slots on one and two cards, alone, in one pass, after a failed lend and beside a reply, with the bits of every expert resident\n";
}

// A server's widest pass, a held prompt with a row a decoding request, keeps its rows in the lent slots at every count of held rows the placement lends for, so its arena is a ubatch's and those rows'.
void held_beside(const std::string& path) {
    const gguf::GGUFModel file = gguf::read_gguf(path);
    const infer::ModelWeights w = infer::gguf_weights(file);
    const size_t L = golden["n_layers"], X = golden["n_routed_experts"], ubatch = 4, room = size_t(1) << 30;
    size_t expert_bytes = 0;
    for (const auto& t : w.tensors)
        if (t.name.rfind("blk.0.", 0) == 0 && t.name.find("_exps") != std::string::npos) expert_bytes += t.bytes / X;
    const auto load = [&](size_t held, size_t replies, std::shared_ptr<RoomCache>& card) {
        card = std::make_shared<RoomCache>();
        card->room = room, card->step_ms = 0;
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        options.kv_k = options.kv_v = backend::KVType::f32;
        options.kv_tokens = held;
        options.state_slots = 1;
        infer::PlacementRequest request;
        request.names = {"a"};
        request.dtype = backend::Dtype::f32;
        request.ubatch = (int)ubatch;
        request.cpu_moe = -1;
        request.expert_cache = L * (X - 1) * expert_bytes;
        request.slots = 1;
        request.decode_rows = replies;
        return infer::load_model(path, {card}, request, options, {}, infer::LoadMode::mapped);
    };
    const auto lends = [](const infer::LoadedModel& m) { return m.plan.find("in expert slots of 1 devices") != std::string::npos; };
    for (const size_t replies : {size_t(0), size_t(1), size_t(4), size_t(9)}) {
        size_t most = 0, lent = 0;
        for (size_t held = 2 * ubatch; held <= 248; held += ubatch) {
            std::shared_ptr<RoomCache> card;
            const auto loaded = load(held, replies, card);
            if (!lends(*loaded)) continue;
            ++lent;
            infer::Model& m = *loaded->model;
            const auto arena = [&](size_t rows) {
                card->widest = 0;
                infer::ExecContext ctx;
                m.reserve_passes(ctx, 1, rows, 1);
                return card->widest;
            };
            most = m.prefill_batch();
            const size_t base = arena(ubatch + std::max<size_t>(1, replies)), full = arena(most + replies);
            require(full <= base, "a pass of " + std::to_string(most) + " held rows with " + std::to_string(replies) + " replies makes an arena of " + std::to_string(full) +
                                      " bytes where its plan counts " + std::to_string(base));
        }
        require(lent > 2 && most < 248, "no count of held rows is the most the slots lend for");
        std::cout << "arch-deepseek4: a server's pass of up to " << most << " held rows and " << replies << " replies keeps a ubatch's arena\n";
    }
}

// The scheduler drafting with DSpark over stages forced apart on ThreadedCpus, a pass a stage in flight, gives each request's ids and log-probabilities alone on one CPU without drafts, bit for bit.
// Four requests run the recording locks under the stages' threads, and a chunked prompt beside two drafting ones records their replies between its groups, required on the two-CPU cut (docs/TESTS.md, arch-deepseek4).
void dspark_served(const std::string& trunk, const gguf::GGUFModel& joined, const infer::ModelWeights& jw) {
    constexpr size_t draft_max = 3, seqs = 4;
    const bpe::Tokenizer tok(joined);
    const uint32_t V = uint32_t(golden["vocab_size"]);
    struct Case { const char* name; std::vector<Req> reqs; int ubatch; };
    const std::vector<Case> cases{
        {"four requests at once", {{prompt_of(2, 20, V), 24}, {prompt_of(3, 12, V), 24, "", 0.8f, 5}, {prompt_of(4, 30, V), 24}, {prompt_of(5, 17, V), 24, "", 0.8f, 7}}, 0},
        {"a 150-token prompt chunked at 16 rows beside two drafting requests", {{prompt_of(2, 20, V), 40}, {prompt_of(3, 12, V), 40, "", 0.8f, 5}, {prompt_of(6, 150, V), 8}}, 16}};
    infer::ModelOptions options;
    options.dtype = backend::Dtype::f32;
    options.kv_k = options.kv_v = backend::KVType::f32;
    options.kv_tokens = 1024;
    options.state_slots = seqs;
    std::vector<std::vector<Reply>> alone;
    for (const Case& c : cases) {
        alone.emplace_back();
        for (const Req& r : c.reqs) {
            std::vector<backend::BackendPtr> one{backend::make_cpu_backend()};
            one.back()->set_threads(1);
            infer::PlacementRequest request;
            request.dtype = backend::Dtype::f32;
            auto plain = infer::load_model(trunk, std::move(one), request, options, {}, infer::LoadMode::mapped);
            alone.back().push_back(replies(*plain->model, tok, {r}, 1).back());
        }
    }
    options.mark_slots = server::draft_marks(seqs, 16);
    options.mark_rows = draft_max + 1;
    const std::vector<Forced> apart{{"stages 0-1 on the first of two CPUs", 2, 1, {0, 0, 1, 1, 1, 1, 1, 1}, {0, 0, 1}},
                                    {"a stage on each of three CPUs", 3, 1, {0, 0, 0, 1, 1, 1, 2, 2}, {0, 1, 2}},
                                    {"stages 0-1 on the middle of three CPUs", 3, 1, {0, 0, 0, 1, 1, 1, 2, 2}, {1, 1, 2}}};
    for (const Forced& f : apart) {
        for (size_t k = 0; k < cases.size(); ++k) {
            const Case& c = cases[k];
            std::vector<std::shared_ptr<ThreadedCpu>> cpus;
            auto model = forced_model(jw, f, options, true, &cpus);
            for (auto& cpu : cpus) cpu->table_rows = V, cpu->table_width = size_t(golden["dim"]);
            if (c.ubatch) model->set_ubatch(c.ubatch);
            infer::spec::Embedded proposer(*model);
            server::Scheduler::Stats stats;
            const std::vector<Reply> together = replies(*model, tok, c.reqs, f.devices, &proposer, draft_max, &stats);
            for (size_t i = 0; i < c.reqs.size(); ++i) same(alone[k][i], together[i], "served with " + f.name + ", " + c.name + ", request " + std::to_string(i));
            const size_t fed = std::accumulate(stats.drafted.begin(), stats.drafted.end(), size_t(0)), kept = std::accumulate(stats.kept.begin(), stats.kept.end(), size_t(0));
            require(fed > 0 && kept > 0, "served with " + f.name + ", " + c.name + ": " + std::to_string(fed) + " drafts fed and " + std::to_string(kept) + " kept");
            // Stage 0 between the embedding's device and the head's holds no table: the embedding's device gathers its rows, which cross to it (Model::draft_record).
            const size_t first = size_t(f.stages[0]);
            if (first != size_t(f.mixers.front()) && first != size_t(f.mixers.back())) {
                require(cpus[first]->looked == 0, "served with " + f.name + ", " + c.name + ": stage 0's middle CPU gathered " + std::to_string(cpus[first]->looked.load()) + " embedding rows");
                require(cpus[size_t(f.mixers.front())]->looked > 0, "served with " + f.name + ", " + c.name + ": the embedding's CPU gathered no rows");
            }
            if (c.ubatch && f.devices == 2) require(stats.urgent_taken > 0, "served with " + f.name + ", " + c.name + ": no reply recorded between the chunk's groups in " + std::to_string(stats.paces) + " paces");
            std::cout << "arch-deepseek4: DSpark served with " << f.name << " at " << f.devices << " passes, " << c.name << ", gave each request's ids and log-probabilities alone without drafts, "
                      << kept << " of " << fed << " drafts kept" << std::endl;
        }
    }
}

// Counts the rows of the matmuls of main_proj's shape, the first matmul of a pass's drafter context rows (Architecture::draft_rows) and the trunk's of that shape, on a CPU recorded on its own stage thread.
struct ContextCpu : ThreadedCpu {
    std::atomic<size_t>* rows = nullptr;
    size_t nin = 0, nout = 0;
    void matmul(backend::WeightView w, backend::CSlice x, backend::Slice y, size_t in, size_t out, size_t n, backend::RowRuns runs = {},
                backend::Dtype dtype = backend::Dtype::f16) override {
        if (in == nin && out == nout) *rows += n;
        ThreadedCpu::matmul(w, x, y, in, out, n, runs, dtype);
    }
};

// A prompt's slices that end more than the window before its end or its kept state leave DSpark's context rows out (ModelPlan::draft_window), over stages apart on stage threads.
// The drafts after it, and after a retract to its kept state, are those of the same prompt in one pass bit for bit (docs/TESTS.md, arch-deepseek4).
void dspark_window(const gguf::GGUFModel& joined, size_t taps, size_t B) {
    // The fixture's context of 256 cannot hold a state kept a window and two slices in and a window and two slices before a prompt's end.
    gguf::GGUFModel longer = joined;
    put(longer, P + "context_length", scalar(gguf::V_UINT32, 1024));
    const infer::ModelWeights jw = infer::gguf_weights(longer);
    const size_t V = golden["vocab_size"], W = golden["window_size"], E = golden["dim"], L = 198, ubatch = 16;
    const std::vector<uint64_t> wide = wholes(field(golden.root, "sequence"));
    // The golden's ids again and again, as long as a kept state a window and more before the end needs.
    std::vector<uint32_t> text;
    for (size_t i = 0; text.size() < 4 * W + 4 * ubatch; ++i) text.push_back(uint32_t(wide[i % wide.size()]));
    require(wide.size() > L + 1 && L > W + 2 * ubatch, "the golden sequence is long enough for slices before the window");
    std::atomic<size_t> rows{0};
    const auto build = [&](bool drafter) {
        std::vector<backend::BackendPtr> devices;
        for (size_t i = 0; i < 3; ++i) {
            auto cpu = std::make_shared<ContextCpu>();
            cpu->rows = &rows;
            cpu->nin = taps * E;
            cpu->nout = E;
            devices.push_back(cpu);
        }
        infer::Placement placement;
        placement.mixer_device = placement.ffn_device = {0, 0, 0, 1, 1, 1, 2, 2};
        placement.output_device = 2;
        if (drafter) placement.draft_device = {0, 1, 2};
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        options.kv_k = options.kv_v = backend::KVType::f32;
        options.checkpoint_slots = 2;
        return std::make_unique<infer::Model>(jw, infer::plan_model(jw, drafter), std::move(devices), placement, options);
    };
    const auto same = [](const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float)); };
    // Prefill `n` tokens in slices of `slice`, keeping the state at `at` and retracting to it where given, then a step and a block of drafts.
    // The rows counted are the drafter's: the trunk's rows of that shape, the same however a prompt is sliced, are counted without the drafter and taken off.
    const auto run = [&](size_t n, size_t slice, size_t at, std::vector<float>& logits) {
        const std::vector<uint32_t> prompt(text.begin(), text.begin() + std::ptrdiff_t(n));
        rows = 0;
        build(false)->prefill(prompt);
        const size_t trunk = rows;
        std::unique_ptr<infer::Model> model = build(true);
        model->set_ubatch(int(slice));
        rows = 0;
        model->prefill(prompt, at);
        const size_t counted = rows - trunk;
        const size_t end = at ? at : n;
        if (at) require(model->retract(at) == at, "a retract reaches the kept state at " + std::to_string(at));
        model->step(&text[end], 1);
        std::vector<uint32_t> out;
        model->draft(text[end + 1], B, out);
        require(out.size() == B, "a block of drafts after the prompt");
        logits.clear();
        for (size_t j = 0; j < B; ++j) logits.insert(logits.end(), model->draft_logits(j), model->draft_logits(j) + V);
        return std::make_pair(counted, out);
    };
    std::vector<float> want, got;
    const auto one = run(L, L, 0, want);
    require(one.first == L, "a prompt in one pass computes the context rows of all its " + std::to_string(L) + " rows, " + std::to_string(one.first) + " counted");
    const auto sliced = run(L, ubatch, 0, got);
    std::cout << "arch-deepseek4: DSpark's context rows of a " << L << "-token prompt in slices of " << ubatch << ": " << sliced.first << " computed, window " << W << "\n";
    require(sliced.first >= W && sliced.first < W + ubatch, "slices of " + std::to_string(ubatch) + " compute the context rows of the window's slices alone, " + std::to_string(sliced.first));
    require(sliced.second == one.second && same(got, want), "slices that leave out the context rows before the window give one pass's drafts and draft logits");
    // A whole-block state past a window and two slices, and a prompt ending a window and two slices after it, so slices before each window leave their rows out.
    const size_t bt = build(true)->kv_block_tokens(), keep = (W + 2 * ubatch + bt - 1) / bt * bt, n = keep + W + 2 * ubatch;
    require(n + 1 < text.size(), "the prompt's text holds the kept state's prompt");
    const auto kept_one = run(keep, keep, 0, want);
    const auto kept = run(n, ubatch, keep, got);
    std::cout << "arch-deepseek4: DSpark with a state kept at " << keep << " of " << n << " tokens (blocks of " << bt << "): " << kept.first << " context rows computed for two windows of " << W << "\n";
    require(kept.first >= 2 * W && kept.first < 2 * W + 2 * ubatch, "slices before the windows of the kept state and the end leave their context rows out, " + std::to_string(kept.first));
    require(kept.second == kept_one.second && same(got, want), "a retract to the kept state gives the drafts and draft logits of its prefix in one pass");
}

// A CPU backend counting the rows of the head's products.
struct HeadRows : ThreadedCpu {
    size_t rows = 0;
    void matmul_logits(backend::WeightView w, backend::CSlice x, backend::Slice y, size_t in, size_t out, size_t n, backend::RowRuns runs = {}, backend::Dtype dtype = backend::Dtype::f16, float cap = 0.0f) override {
        rows += n;
        ThreadedCpu::matmul_logits(w, x, y, in, out, n, runs, dtype, cap);
    }
};

// Chains of k drafts run DSpark's head over k rows a sequence (DraftStep::drafts), and their drafts are the first k of each sequence's whole block, of one sequence or two together.
void dspark_head(const infer::ModelWeights& jw, size_t B) {
    const std::vector<uint64_t> wide = wholes(field(golden.root, "sequence"));
    const std::vector<uint32_t> text(wide.begin(), wide.end());
    auto cpu = std::make_shared<HeadRows>();
    infer::ModelOptions options;
    options.dtype = backend::Dtype::f32;
    options.kv_k = options.kv_v = backend::KVType::f32;
    options.kv_tokens = 4 * text.size();
    options.state_slots = 2;
    infer::Model model(jw, infer::plan_model(jw, true), std::vector<backend::BackendPtr>{cpu}, infer::Placement{}, options);
    const size_t ends[2] = {text.size() - 1, text.size() / 2};
    infer::Sequence seqs[2] = {model.make_sequence(), model.make_sequence()};
    std::vector<uint32_t> whole[2], out[2];
    infer::Model::DraftAsk asks[2];
    for (size_t i = 0; i < 2; ++i) {
        model.prefill(seqs[i], std::vector<uint32_t>(text.begin(), text.begin() + ends[i]));
        model.draft(seqs[i], text[ends[i]], B, whole[i]);
        require(whole[i].size() == B, "a whole block of drafts");
        asks[i] = {&seqs[i], text[ends[i]], 0, &out[i]};
    }
    require(whole[0] != whole[1], "two sequences whose drafts tell them apart");
    // The chains' lengths: one sequence at every one, both at each pair, so the longer's rows are the head's whichever ask is the longer.
    for (size_t first = 1; first <= B; ++first)
        for (size_t second = 0; second <= B; ++second) {
            const size_t k[2] = {first, second}, R = second ? 2 : 1, longest = std::max(first, second);
            const std::string what = "chains of " + std::to_string(first) + " and " + std::to_string(second) + " drafts";
            cpu->rows = 0;
            for (size_t i = 0; i < R; ++i) out[i].clear(), asks[i].k = k[i];
            model.draft(asks, R);
            require(cpu->rows == R * longest, what + " run the head over " + std::to_string(cpu->rows) + " rows");
            for (size_t i = 0; i < R; ++i) require(out[i].size() == k[i] && std::equal(out[i].begin(), out[i].end(), whole[i].begin()), what + " give other drafts than the whole block's first");
        }
}

// A group of two CPUs with the drafter cuts a prompt pass as a device group does: the cut parts write the whole pass's taps, so the context rows and the drafter's window rings are the same state bytes (tests/cut_passes.hpp).
void dspark_cut(const gguf::GGUFModel& joined) {
    gguf::GGUFModel longer = joined;
    put(longer, P + "context_length", scalar(gguf::V_UINT32, 2048));
    const infer::ModelWeights jw = infer::gguf_weights(longer);
    std::vector<std::shared_ptr<BesideCpu>> one;
    auto model = beside_groups(jw, size_t(config_of(longer).n_layer), 1, one);
    check_cut_passes(*model, one[0]->below, one[0]->sends, 512, 1024);
    std::cout << "arch-deepseek4: with the DSpark drafter a pass cut in two parts gives the whole pass's logits, KV and state bytes and decode on a group of two CPUs\n";
}

// A model with a drafter starts no second run, with its experts in part in a file alone too, and its fit keeps no room for one (Model::plan_again).
void dspark_runs_once(const std::string& trunk, const std::string& sidecar, const infer::ModelWeights& jw) {
    infer::PlacementRequest request;
    request.names = {"a"};
    request.dtype = backend::Dtype::f32;
    request.cpu_moe = -1;
    request.expert_cache = one_short(jw);
    request.expert_host = 1;
    infer::ModelOptions options;
    options.dtype = backend::Dtype::f32;
    options.state_slots = 3;
    const auto card = std::make_shared<SecondCache>();
    card->room = size_t(1) << 30;
    const auto loaded = infer::load_model(trunk, {card}, request, options, {}, infer::LoadMode::mapped, sidecar);
    require(loaded->drafter == infer::spec::DrafterKind::mtp, "the sidecar pairs as the trunk's drafter stages");
    const uint32_t ids[] = {1, 2, 3, 4};
    loaded->model->prefill(std::vector<uint32_t>(ids, ids + 2));
    for (size_t i = 2; i < 4; ++i) loaded->model->step(&ids[i], 1);
    require(card->own && !card->again, "a model with a drafter ran " + std::to_string(card->again) + " steps of a second run");
    const infer::ModelPlan plan = infer::plan_model(jw, true);
    infer::Footprint fp = infer::fit_footprint(jw, infer::device_held_plan(plan, request), options, request);
    infer::reserve_slot(fp, jw, plan, request);
    require(fp.widths.expert_cache && !fp.again_rows, "the fit of a model with a drafter keeps room for a second run");
}

// The trunk's file with its drafter sidecar's stages joined, as a load reads them.
gguf::GGUFModel with_drafter(const std::string& trunk, const std::string& sidecar) {
    gguf::GGUFModel joined = gguf::read_gguf(trunk), side = gguf::read_gguf(sidecar);
    require(infer::spec::pair(joined, trunk, side, sidecar) == infer::spec::DrafterKind::mtp, "the dflash sidecar pairs as the trunk's drafter stages");
    infer::spec::join_blocks(joined, std::move(side));
    return joined;
}

// A drafter's arena adds to the trunk's the slots it makes or widens, its window ids and the head's rows it stages its own in, and no more, and its window ids share no byte with the experts' rows, which may still run as they are written.
void drafter_arena(const infer::ModelPlan& trunk, const infer::ModelPlan& drafted) {
    const size_t n = 256;
    const infer::ArenaRows rows{n, n, n, n};
    size_t added = drafted.slots.at(infer::deepseek4::window_ids);
    for (size_t s = 0; s < drafted.slots.size(); ++s) added += drafted.slots[s] - std::min(drafted.slots[s], s < trunk.slots.size() ? trunk.slots[s] : 0);
    for (size_t s : trunk.head_slots)
        if (!std::binary_search(drafted.head_slots.begin(), drafted.head_slots.end(), s)) added += trunk.slots[s];
    const size_t most = infer::arena_floats(trunk, rows) + n * added, takes = infer::arena_floats(drafted, rows);
    require(takes <= most, "a drafter's arena of " + std::to_string(n) + " rows takes " + std::to_string(takes) + " floats, past the trunk's and its own slots' " + std::to_string(most));
    std::vector<size_t> at;
    infer::arena_offsets(drafted, rows, 64, at);
    const auto end = [&](size_t s) { return at[s] + n * drafted.slots[s] * sizeof(float); };
    for (size_t s : {size_t(infer::deepseek4::gates), size_t(infer::deepseek4::ups), size_t(infer::deepseek4::acts)})
        require(end(s) <= at[infer::deepseek4::window_ids] || end(infer::deepseek4::window_ids) <= at[s], "a drafter's window ids lie over slot " + std::to_string(s) + " of the experts' rows");
}

// DSpark on the tiny trunk and sidecar against DeepSeek's forward_spec, a block of drafts after each token, ids to a row whose top two logits lie within twice the bound and logits within 2e-5 (docs/TESTS.md, arch-deepseek4).
// Two layer cuts, a tensor group and stages forced apart from the head give the one CPU's or the group's drafts and draft logits bit for bit, the group the reference's by the same rule.
void dspark(const std::string& trunk, const std::string& sidecar) {
    const jmini::Value& d = field(golden.root, "dspark");
    const size_t V = golden["vocab_size"], B = size_t(field(field(d, "args"), "dspark_block_size").num);
    const std::vector<uint64_t> wide = wholes(field(golden.root, "sequence"));
    const std::vector<uint32_t> sequence(wide.begin(), wide.end());
    double most = 0, group_most = 0;
    size_t drafts = 0, rows = 0, ties = 0, split_rows = 0, group_drafts = 0;
    std::string where, group_where;
    const auto widest = [](double& top, std::string& at, const float* got, const jmini::Value& row, size_t n, size_t prefill, size_t position, size_t j) {
        for (size_t v = 0; v < n; ++v) {
            const double e = std::fabs(double(got[v]) - row.asArray()[v].num);
            if (e > top) top = e, at = "draft " + std::to_string(j) + " after position " + std::to_string(position) + " of the " + std::to_string(prefill) + "-token prefill";
        }
    };
    const std::vector<std::vector<int>> cuts{{}, {2, 6}, {5, 3}};
    const std::vector<std::string> firsts{"", "layers 0-1,", "layers 0-4,"};
    std::vector<std::string> plans(cuts.size());
    gguf::GGUFModel joined = with_drafter(trunk, sidecar);
    gguf::map_payload(joined);
    const infer::ModelWeights jw = infer::gguf_weights(joined);
    drafter_arena(infer::plan_model(jw), infer::plan_model(jw, true));
    dspark_runs_once(trunk, sidecar, jw);
    const std::vector<Forced> forced{{"stages 0-1 on the first of two CPUs", 2, 1, {0, 0, 1, 1, 1, 1, 1, 1}, {0, 0, 1}},
                                     {"every stage on the first of two CPUs", 2, 1, {0, 0, 0, 0, 1, 1, 1, 1}, {0, 0, 0}},
                                     {"a stage on each of three CPUs", 3, 1, {0, 0, 0, 1, 1, 1, 2, 2}, {0, 1, 2}},
                                     {"stages back and forth over three CPUs", 3, 1, {0, 0, 1, 1, 1, 2, 2, 2}, {1, 0, 1}},
                                     {"every stage on the first of two groups of two", 4, 2, {0, 0, 0, 0, 2, 2, 2, 2}, {0, 0, 0}},
                                     {"stage 1 on the first of two groups of two", 4, 2, {0, 0, 0, 2, 2, 2, 2, 2}, {2, 0, 2}}};
    size_t forced_rows = 0;
    for (const jmini::Value& c : field(d, "cases").asArray()) {
        const size_t prefill = whole(field(c, "prefill"));
        std::vector<std::unique_ptr<infer::LoadedModel>> loaded;
        for (size_t k = 0; k < cuts.size(); ++k) {
            infer::PlacementRequest request;
            request.dtype = backend::Dtype::f32;
            request.shares = cuts[k];
            if (!cuts[k].empty()) request.names = {"cpu", "cpu"};
            infer::ModelOptions options;
            options.dtype = backend::Dtype::f32;
            options.kv_k = options.kv_v = backend::KVType::f32;
            std::vector<backend::BackendPtr> devices;
            for (size_t i = 0; i < std::max<size_t>(1, cuts[k].size()); ++i) {
                devices.push_back(backend::make_cpu_backend());
                devices.back()->set_threads(1);
            }
            loaded.push_back(infer::load_model(trunk, std::move(devices), request, options, {}, infer::LoadMode::mapped, sidecar));
            require(loaded.back()->drafter == infer::spec::DrafterKind::mtp, "the dflash sidecar pairs as the trunk's drafter stages");
            plans[k] = loaded.back()->plan;
            require(plans[k].find(firsts[k]) != std::string::npos, "the cut gives the first CPU " + firsts[k]);
            loaded.back()->model->set_ubatch(int(prefill));
            loaded.back()->model->prefill(std::vector<uint32_t>(sequence.begin(), sequence.begin() + std::ptrdiff_t(prefill)));
        }
        std::unique_ptr<infer::LoadedModel> grouped;
        {
            infer::PlacementRequest request;
            request.dtype = backend::Dtype::f32;
            request.names = {"cpu", "cpu"};
            request.width = 2;
            infer::ModelOptions options;
            options.dtype = backend::Dtype::f32;
            options.kv_k = options.kv_v = backend::KVType::f32;
            std::vector<backend::BackendPtr> devices;
            for (size_t i = 0; i < 2; ++i) {
                devices.push_back(backend::make_cpu_backend());
                devices.back()->set_threads(1);
            }
            grouped = infer::load_model(trunk, std::move(devices), request, options, {}, infer::LoadMode::mapped, sidecar);
            grouped->model->set_ubatch(int(prefill));
            grouped->model->prefill(std::vector<uint32_t>(sequence.begin(), sequence.begin() + std::ptrdiff_t(prefill)));
        }
        std::vector<std::unique_ptr<infer::Model>> apart;
        for (const Forced& f : forced) {
            apart.push_back(forced_model(jw, f));
            apart.back()->set_ubatch(int(prefill));
            apart.back()->prefill(std::vector<uint32_t>(sequence.begin(), sequence.begin() + std::ptrdiff_t(prefill)));
        }
        infer::Model& model = *loaded[0]->model;
        for (const jmini::Value& r : field(c, "drafts").asArray()) {
            const size_t position = whole(field(r, "position"));
            model.step(&sequence[position], 1);
            std::vector<uint32_t> out;
            model.draft(uint32_t(whole(field(r, "last"))), B, out);
            for (size_t k = 1; k < loaded.size(); ++k) {
                infer::Model& split = *loaded[k]->model;
                split.step(&sequence[position], 1);
                std::vector<uint32_t> got;
                split.draft(uint32_t(whole(field(r, "last"))), B, got);
                require(got == out, "two CPUs (" + firsts[k] + ") draft the one CPU's ids at position " + std::to_string(position));
                for (size_t j = 0; j < B; ++j)
                    require(std::memcmp(split.draft_logits(j), model.draft_logits(j), V * sizeof(float)) == 0, "two CPUs (" + firsts[k] + ") give the one CPU's draft logits");
                split_rows += B;
            }
            const std::vector<uint64_t> want = wholes(field(r, "drafts"));
            const auto& margins = field(r, "margins").asArray();
            const jmini::Value* logits = r.get("logits");
            std::vector<uint32_t> group_out;
            grouped->model->step(&sequence[position], 1);
            grouped->model->draft(uint32_t(whole(field(r, "last"))), B, group_out);
            for (size_t k = 0; k < forced.size(); ++k) {
                infer::Model& to = forced[k].width > 1 ? *grouped->model : model;
                const std::vector<uint32_t>& expect = forced[k].width > 1 ? group_out : out;
                apart[k]->step(&sequence[position], 1);
                std::vector<uint32_t> got;
                apart[k]->draft(uint32_t(whole(field(r, "last"))), B, got);
                const std::string on = forced[k].name + " (" + (forced[k].width > 1 ? "a group's" : "one CPU's") + ")";
                require(got == expect, on + " drafts the same ids at position " + std::to_string(position));
                for (size_t j = 0; j < expect.size(); ++j)
                    require(std::memcmp(apart[k]->draft_logits(j), to.draft_logits(j), V * sizeof(float)) == 0, on + " gives the same draft logits at position " + std::to_string(position));
                forced_rows += expect.size();
            }
            for (size_t j = 0; j < B && margins[j].num >= 4e-5; ++j) {
                require(j < group_out.size() && group_out[j] == want[j], "a group of two CPUs drafts the reference's draft " + std::to_string(j) + " at position " + std::to_string(position));
                if (logits) {
                    widest(group_most, group_where, grouped->model->draft_logits(j), logits->asArray()[j], V, prefill, position, j);
                }
                ++group_drafts;
            }
            require(out.size() == B, "a block of " + std::to_string(B) + " drafts at position " + std::to_string(position));
            for (size_t j = 0; j < B; ++j) {
                if (logits) {
                    widest(most, where, model.draft_logits(j), logits->asArray()[j], V, prefill, position, j);
                    ++rows;
                }
                if (margins[j].num < 4e-5) {
                    ++ties;
                    break;
                }
                require(out[j] == want[j], "draft " + std::to_string(j) + " at position " + std::to_string(position) + " is the reference's");
                ++drafts;
            }
        }
    }
    std::cout << "arch-deepseek4: DSpark gave the reference's " << drafts << " drafts (" << ties << " blocks cut at a tie under 4e-5), " << rows
              << " draft rows' logits within " << most << " (bound 2e-5)\n";
    std::cout << "arch-deepseek4: DSpark on two CPUs cut after layer 1 and after layer 4 gave the one CPU's drafts and " << split_rows << " draft rows' logits bit for bit\n";
    std::cout << "arch-deepseek4: DSpark on a group of two CPUs gave the reference's " << group_drafts << " drafts, draft logits within " << group_most << " (bound 2e-5)\n";
    std::cout << "arch-deepseek4: DSpark with stages apart from the head over two and three CPUs and two groups of two gave the head's drafts and " << forced_rows
              << " draft rows' logits bit for bit\n";
    // A miss names its draft row and the least margins of the drafter's window and block codings in the reference (tests/data/deepseek41_dspark.json).
    const jmini::Value& margins = field(d, "format_margins");
    const std::string coded = "; the reference's window rows sit at least " + std::to_string(field(margins, "window").num) + " and its block rows " +
                              std::to_string(field(margins, "block").num) + " code spacings from a rounding point";
    require(most <= 2e-5, "the DSpark draft logits within 2e-5 of the reference's, " + std::to_string(most) + " at " + where + coded);
    require(group_most <= 2e-5, "a group's DSpark draft logits within 2e-5 of the reference's, " + std::to_string(group_most) + " at " + group_where + coded);
    dspark_served(trunk, joined, jw);
    dspark_head(jw, B);
    dspark_window(joined, field(field(d, "args"), "dspark_target_layer_ids").asArray().size(), B);
    dspark_cut(joined);
}

// DFly2 on two CPUs with layers 0-5 on the first: stage 0 runs there beside target layer 5, stages 1 and 2 and the correction on the head's beside layers 6 and 7.
void dfly2_split(const std::string& trunk, const std::string& sidecar) {
    const std::vector<uint64_t> wide = wholes(field(golden.root, "sequence"));
    const std::vector<uint32_t> sequence(wide.begin(), wide.end());
    const size_t V = golden["vocab_size"], B = 5, prefill = 40;
    std::vector<std::unique_ptr<infer::LoadedModel>> loaded;
    // The third run puts every routed layer's experts on a CPU placed before two devices (--cpu-moe), which moves each device's index up one, the stages' too.
    for (int run = 0; run < 3; ++run) {
        const std::vector<int> cut = run ? std::vector<int>{6, 2} : std::vector<int>{};
        infer::PlacementRequest request;
        request.dtype = backend::Dtype::f32;
        request.shares = cut;
        if (!cut.empty()) request.names = {"cpu", "cpu"};
        if (run == 2) request.cpu_moe = -1;
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        options.kv_k = options.kv_v = backend::KVType::f32;
        std::vector<backend::BackendPtr> devices;
        for (size_t i = 0; i < std::max<size_t>(1, cut.size()); ++i) {
            if (run == 2) devices.push_back(std::make_shared<ThreadedCpu>());
            else devices.push_back(backend::make_cpu_backend());
            devices.back()->set_threads(1);
        }
        loaded.push_back(infer::load_model(trunk, std::move(devices), request, options, {}, infer::LoadMode::mapped, sidecar));
        loaded.back()->model->set_ubatch(int(prefill));
        loaded.back()->model->prefill(std::vector<uint32_t>(sequence.begin(), sequence.begin() + std::ptrdiff_t(prefill)));
    }
    for (size_t k = 1; k < loaded.size(); ++k) {
        const std::string& plan = loaded[k]->plan;
        require(plan.find("layers 0-5 and drafter stages 0, ") != std::string::npos && plan.find("layers 6-7 and drafter stages 1,2, ") != std::string::npos,
                "DFly2's stage 0 goes beside target layer 5 on the first CPU and stages 1 and 2 to the head's: " + plan);
    }
    // A group of two CPUs refuses the sidecar at load, before a pass could print a token (ModelPlan::draft_groups).
    {
        infer::PlacementRequest request;
        request.dtype = backend::Dtype::f32;
        request.names = {"cpu", "cpu"};
        request.width = 2;
        infer::ModelOptions options;
        options.dtype = backend::Dtype::f32;
        options.kv_k = options.kv_v = backend::KVType::f32;
        std::vector<backend::BackendPtr> devices;
        for (size_t i = 0; i < 2; ++i) devices.push_back(backend::make_cpu_backend());
        std::string what;
        try {
            infer::load_model(trunk, std::move(devices), request, options, {}, infer::LoadMode::mapped, sidecar);
        } catch (const std::runtime_error& e) {
            what = e.what();
        }
        require(what.find("a tensor width of 2 does not run this model's drafter") != std::string::npos, "a group of two CPUs refuses the DFly2 sidecar at load: " + what);
    }
    infer::Model &one = *loaded[0]->model, &two = *loaded[1]->model, &moe = *loaded[2]->model;
    size_t rows = 0;
    for (size_t position = prefill; position < prefill + 12 && position + 1 < sequence.size(); ++position) {
        std::vector<uint32_t> want, got, host;
        one.step(&sequence[position], 1);
        two.step(&sequence[position], 1);
        moe.step(&sequence[position], 1);
        one.draft(sequence[position + 1], B, want);
        two.draft(sequence[position + 1], B, got);
        moe.draft(sequence[position + 1], B, host);
        require(want.size() == B && got == want, "DFly2 on two CPUs drafts the one CPU's ids at position " + std::to_string(position));
        require(host == want, "DFly2 on two devices with the experts on the CPU drafts the one CPU's ids at position " + std::to_string(position));
        for (size_t j = 0; j < B; ++j) {
            require(std::memcmp(two.draft_logits(j), one.draft_logits(j), V * sizeof(float)) == 0, "DFly2 on two CPUs gives the one CPU's draft logits at position " + std::to_string(position));
            require(std::memcmp(moe.draft_logits(j), one.draft_logits(j), V * sizeof(float)) == 0,
                    "DFly2 on two devices with the experts on the CPU gives the one CPU's draft logits at position " + std::to_string(position));
        }
        rows += B;
    }
    std::cout << "arch-deepseek4: DFly2 on two CPUs with stage 0 beside layer 5 on the first, and on two devices with the experts on the CPU, gave the one CPU's drafts and " << rows
              << " draft rows' logits bit for bit, and a group of two CPUs refused it at load\n";
}

// tools/dfly2_reference.py's filled(): exact F32 values from an integer hash, so the paired cases' state is written here as the reference reads it.
float filled(uint64_t salt, uint64_t k, int shift) {
    return float(std::ldexp(double((k + salt * 1000003) * 2654435761ull % 2001), -shift) - std::ldexp(1000.0, -shift));
}

// DFly2's draft logits against the reference's runtime-shaped cases (tests/data/deepseek41_dfly2.json, paired): 128 tokens on one CPU, saved to the host, the drafter's inputs written over the copy, restored and drafted.
// The copy's layout is the tiny trunk's (docs/SPECULATIVE.md, section 12): layer 5's pool in the third block range, and in the state layers 5 to 7's rings of 2 x window rows, then the carried row and its picks.
void dfly2(const std::string& path, const std::string& trunk, const std::string& sidecar) {
    const jmini::Value root = parse_file(path);
    const jmini::Value& a = field(root, "args");
    const size_t D = whole(field(a, "head_dim")), E = whole(field(a, "hidden")), V = whole(field(a, "vocab")), A = whole(field(a, "block")), B = A - 1;
    const size_t T = whole(field(a, "picks")), stages = whole(field(a, "layers")), H = whole(field(a, "hc")), W = 128, P = 128, ring = 2 * W;
    // Layers 0 to 4's state precedes layer 5's ring; three u32 of Engram's token tail follow the carried picks.
    const size_t before = 57600, carry = before + stages * ring * D, state_floats = carry + H * E + stages * T + 3;
    infer::PlacementRequest request;
    request.dtype = backend::Dtype::f32;
    infer::ModelOptions options;
    options.dtype = backend::Dtype::f32;
    options.kv_k = options.kv_v = backend::KVType::f32;
    options.kv_k_given = options.kv_v_given = true;
    options.checkpoint_slots = 2;
    // The live copy's block, the restored copy's and the one its draft block reads into.
    options.kv_tokens = 3 * W;
    std::vector<backend::BackendPtr> devices;
    devices.push_back(backend::make_cpu_backend());
    devices.back()->set_threads(1);
    std::unique_ptr<infer::LoadedModel> loaded = infer::load_model(trunk, std::move(devices), request, options, {}, infer::LoadMode::mapped, sidecar);
    require(loaded->drafter == infer::spec::DrafterKind::mtp, "the DFly2 sidecar pairs as the trunk's drafter stages");
    infer::Model& model = *loaded->model;
    const gguf::GGUFModel joined = with_drafter(trunk, sidecar);
    const infer::ModelWeights jw = infer::gguf_weights(joined);
    drafter_arena(infer::plan_model(jw), infer::plan_model(jw, true));
    std::vector<uint32_t> ids(W);
    for (size_t i = 0; i < W; ++i) ids[i] = uint32_t((i * 37 + 11) % 97 + 1);
    model.set_ubatch(int(W));
    infer::Sequence seq = model.make_sequence();
    infer::ExecContext ctx;
    infer::BatchEntry keep{&seq, ids.data(), ids.size(), false};
    keep.extent = ids.size();
    keep.keep = true;
    model.forward(ctx, &keep, 1);
    double most = 0;
    std::string where;
    size_t drafts = 0, rows = 0, ties = 0;
    const auto& cases = field(root, "paired").asArray();
    for (const jmini::Value& c : cases) {
        const uint64_t salt = whole(field(c, "salt"));
        const int shift = int(whole(field(c, "shift")));
        const std::string name = "paired case of salt " + std::to_string(salt);
        infer::HostHistory h;
        model.save_host(seq, W, h, std::numeric_limits<size_t>::max());
        const std::vector<infer::HostRange> blocks = model.host_ranges(h, 0, W), state = model.host_state_ranges(h);
        std::string sizes;
        for (const infer::HostRange& r : blocks) sizes += " " + std::to_string(r.bytes);
        require(blocks.size() == 3 && blocks[2].device == 0 && blocks[2].bytes == P * 2 * D * sizeof(float), "the copy's third block range is layer 5's pool of 128 rows of 2 x head_dim, not" + sizes);
        require(state.size() == 1 && state[0].device == 0 && state[0].bytes == state_floats * sizeof(float),
                "the copy's state is layers 0 to 7's, the carried row and picks and the token tail, " + std::to_string(state_floats * sizeof(float)) + " bytes, not " +
                    std::to_string(state.empty() ? 0 : state[0].bytes));
        // The CPU backend's copy is done when save_host returns, so its slabs (Model::kHostSlab apart) are read and written in place.
        const size_t slab = size_t(64) << 20;
        const auto byte = [&](size_t at) { return (uint8_t*)const_cast<void*>(h.slabs[0][at / slab]->host_ptr()) + at % slab; };
        const auto put = [&](size_t at, const void* from) {
            for (size_t i = 0; i < sizeof(float); ++i) *byte(at + i) = ((const uint8_t*)from)[i];
        };
        const auto get = [&](size_t at) {
            uint32_t v = 0;
            for (size_t i = 0; i < sizeof(v); ++i) ((uint8_t*)&v)[i] = *byte(at + i);
            return v;
        };
        // What the forward carried: the normed row in each of its H copies, and each stage's 16 picks of row 127 distinct and inside the 128 entries.
        for (size_t q = E; q < H * E; ++q)
            require(get(state[0].offset + (carry + q) * sizeof(float)) == get(state[0].offset + (carry + q % E) * sizeof(float)), "the carried row's copies are equal");
        for (size_t st = 0; st < stages; ++st) {
            std::set<uint32_t> seen;
            for (size_t j = 0; j < T; ++j) seen.insert(get(state[0].offset + (carry + H * E + st * T + j) * sizeof(float)));
            require(seen.size() == T && *seen.rbegin() < P, "stage " + std::to_string(st) + "'s carried picks are 16 distinct entries of the 128");
        }
        const auto value = [&](size_t at, uint64_t s, uint64_t k) {
            const float v = filled(s, k, shift);
            put(at, &v);
        };
        for (size_t p = 0; p < P; ++p)
            for (size_t k = 0; k < 2 * D; ++k) value(blocks[2].offset + (p * 2 * D + k) * sizeof(float), salt + 3, p * 2 * D + k);
        for (size_t st = 0; st < stages; ++st)
            for (size_t p = 0; p < W; ++p)
                for (size_t k = 0; k < D; ++k) value(state[0].offset + (before + st * ring * D + (p % ring) * D + k) * sizeof(float), salt + st, p * D + k);
        for (size_t q = 0; q < H * E; ++q) value(state[0].offset + (carry + q) * sizeof(float), salt + 4, q % E);
        const auto& picks = field(c, "picks").asArray();
        for (size_t st = 0; st < stages; ++st)
            for (size_t j = 0; j < T; ++j) {
                const double v = picks[st].asArray()[j].num;
                const uint32_t id = v < 0 ? UINT32_MAX : uint32_t(v);
                put(state[0].offset + (carry + H * E + st * T + j) * sizeof(float), &id);
            }
        infer::Sequence r = model.restore_host(h);
        std::vector<uint32_t> out;
        model.draft(r, uint32_t(whole(field(c, "anchor"))), B, out);
        require(out.size() == B, "a DFly2 block of " + std::to_string(B) + " drafts in the " + name);
        const std::vector<uint64_t> want = wholes(field(c, "drafts"));
        const auto& margins = field(c, "margins").asArray();
        const auto& logits = field(c, "logits").asArray();
        for (size_t j = 0; j < B; ++j) {
            const float* got = model.draft_logits(j);
            for (size_t v = 0; v < V; ++v) {
                const double e = std::fabs(double(got[v]) - logits[j + 1].asArray()[v].num);
                if (e > most || std::isnan(e)) most = e, where = "draft " + std::to_string(j) + " of the " + name;
            }
            ++rows;
        }
        for (size_t j = 0; j < B; ++j) {
            if (margins[j].num < 4e-5) {
                ++ties;
                break;
            }
            require(out[j] == want[j], "DFly2 draft " + std::to_string(j) + " of the " + name + " is the reference's");
            ++drafts;
        }
        model.reset(r);
        model.release_host(h);
    }
    std::cout << "arch-deepseek4: DFly2 gave the reference's " << drafts << " drafts in " << cases.size() << " runtime-shaped cases (" << ties << " cut at a tie under 4e-5), "
              << rows << " draft rows' logits within " << most << " (bound 2e-5, headroom " << 2e-5 / std::max(most, 1e-300) << "x)\n";
    require(most <= 2e-5, "the DFly2 draft logits within 2e-5 of the reference's, " + std::to_string(most) + " at " + where);
}

// A target and a sidecar paired from their headers alone, the real DeepSeek-V4.1-Flash and its DFly2 sidecar where the suite names them (tests/deepseek4.py, real_pair).
void pair_files(const std::string& target, const std::string& sidecar) {
    gguf::GGUFModel model = gguf::read_gguf(target), side = gguf::read_gguf(sidecar);
    require(infer::spec::pair(model, target, side, sidecar) == infer::spec::DrafterKind::mtp, "the sidecar pairs as the target's drafter stages");
    std::cout << "arch-deepseek4: " << sidecar << " pairs with " << target << " as its drafter stages\n";
}

int main(int argc, char** argv) {
    std::cout << std::unitbuf;   // a run ended at its limit names the last case it finished
    try {
        if (argc == 5 && (std::string(argv[2]) == "--held" || std::string(argv[2]) == "--gguf")) {
            const size_t parts = std::string(argv[2]) == "--held" ? kHeldParts : kFileParts;
            run_part = std::stoul(argv[4]);
            if (run_part < 1 || run_part > parts) throw std::runtime_error(std::string(argv[2]) + " FILE PART takes a part from 1 to " + std::to_string(parts));
            --argc;
        }
        const std::string mode = argc == 5 ? argv[2] : "";
        const bool fly = mode == "--dfly2";
        if (argc != 2 && !(argc == 4 && (std::string(argv[2]) == "--gguf" || std::string(argv[2]) == "--held" || std::string(argv[2]) == "--held-strict" || std::string(argv[2]) == "--groups" || std::string(argv[2]) == "--held-room")) && !(argc == 5 && (mode == "--dspark" || mode == "--dfly2-split" || mode == "--pair" || fly)))
            throw std::runtime_error("usage: llmx-arch-deepseek4-test tests/data/deepseek41_reference.json [--gguf FILE | --held FILE | --held-strict FILE | --groups FILE | --held-room FILE | --dfly2-split TRUNK SIDECAR | --pair TARGET SIDECAR], DSPARK.json --dspark TRUNK SIDECAR, or DFLY2.json --dfly2 TRUNK SIDECAR");
        if (!fly) read_golden(argv[1]);
        if (fly) {
            dfly2(argv[1], argv[3], argv[4]);
        } else if (mode == "--pair") {
            pair_files(argv[3], argv[4]);
        } else if (mode == "--dfly2-split") {
            dfly2_split(argv[3], argv[4]);
        } else if (argc == 5) {
            dspark(argv[3], argv[4]);
        } else if (argc == 4 && std::string(argv[2]) == "--groups") {
            groups(argv[3], 2);
            groups(argv[3], 4);
            // The file's own reference, whose golden is argv[1], at every width its four output groups allow.
            for (size_t width : {size_t(1), size_t(2), size_t(4)}) {
                forward_records(argv[3], width);
                prefill_then_decode(argv[3], width);
            }
            held_group(argv[3], 4);
            group_lend_refused(argv[3], 4);
        } else if (argc == 4 && std::string(argv[2]) == "--held-room") {
            held_room(argv[3]);
        } else if (argc == 4 && std::string(argv[2]) == "--held-strict") {
            SlowHeld::strict = true;
            joiner_beside_held(argv[3]);
        } else if (argc == 4 && std::string(argv[2]) == "--held") {
            if (held_case(1)) held_steps(argv[3]);
            if (held_case(1)) held_lend(argv[3]);
            if (held_case(1)) held_lend_staged(argv[3]);
            if (held_case(1)) for (size_t rounds : {size_t(1), size_t(2)}) held_crossing(argv[3], rounds), held_crossing(argv[3], rounds, 5), held_two_slices(argv[3], rounds), held_two_slices(argv[3], rounds, 5);
            if (held_case(1)) held_group(argv[3], 2);
            if (held_case(1)) group_lend_refused(argv[3], 2);
            if (held_case(1)) held_group_crossing(argv[3], 2), held_group_crossing(argv[3], 2, 5);
            if (held_case(1)) held_late_join(argv[3]);
            if (held_case(1)) replies_beside(argv[3]);
            joiner_beside_held(argv[3]);
            if (held_case(6)) held_room(argv[3]);
            if (held_case(6)) held_beside(argv[3]);
            print_part("held", kHeldParts);
        } else if (argc == 4) {
            if (file_case(1)) same_file(argv[3]);
            if (file_case(1)) forward_records(argv[3]);
            if (file_case(1)) forward_records(argv[3], 2);
            if (file_case(1)) groups(argv[3], 2);
            if (file_case(1)) slices(argv[3]);
            if (file_case(1)) split_cuts(argv[3]);
            if (file_case(1)) cut_two_stages(argv[3]);
            if (file_case(2)) cut_one_group(argv[3], false);
            if (file_case(3)) cut_one_group(argv[3], true);
            if (file_case(4)) {
                const CutFile f(argv[3]);
                split_engram(f.w, f.L);
            }
            if (file_case(4)) prefill_then_decode(argv[3]);
            if (file_case(4)) native_cache(argv[3]);
            if (file_case(4)) server_follow(argv[3]);
            if (file_case(4)) server_losses(argv[3]);
            if (file_case(3)) second_run(argv[3]);
            if (file_case(3)) second_run_rows(argv[3]);
            if (file_case(2)) prompts_cross_wide(argv[3]);
            if (file_case(3)) context_takes_no_slots(argv[3]);
            if (file_case(2)) rollback(argv[3]);
            if (file_case(2)) short_context(argv[3]);
            if (file_case(2)) early_reads(argv[3]);
            if (file_case(2)) literal_load(argv[3], std::filesystem::path(argv[1]).parent_path());
            print_part("gguf", kFileParts);
        } else {
            removed_keys();
            literal_text(std::filesystem::path(argv[1]).parent_path());
            held_values();
            rules();
            tensors();
            layouts();
            plan();
            footprint();
            positions();
            expert_cache_room();
            guesses_across_devices();
            route_heads_priced();
            guesses_past_whole_layers();
            guesses_beside_held_rows();
            norm_product();
            position_tables();
            named();
            device_ops();
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "arch-deepseek4: " << checks << " checks passed" << std::endl;
    return 0;
}
