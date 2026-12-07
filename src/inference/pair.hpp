#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "format/gguf.hpp"
#include "model/arch/metadata.hpp"
#include "model/arch/registry.hpp"

// A drafter file beside a model (docs/SPECULATIVE.md, step 6): the one check that it pairs with its target, on the two files' headers before any byte is read, and the joining of a drafter block to the target it pairs with.

namespace infer {
namespace spec {

// What a drafter file is for its target: its MTP blocks, a sidecar kept under `dflash.*` names, or a model drafting by its own forward pass.
// The first two are joined to the target and draft as its embedded drafter (docs/src/inference-pair.md).
enum class DrafterKind { mtp, joined, model };

namespace detail {

// A value as a refusal names it: a number or a string as it is, an array by its length.
inline std::string shown(const gguf::MetaValue* v) {
    if (!v) return "none";
    switch (v->vtype) {
        case gguf::V_STRING: return "'" + v->s + "'";
        case gguf::V_ARRAY: return std::to_string(v->arr.size()) + " entries";
        case gguf::V_INT8: case gguf::V_INT16: case gguf::V_INT32: case gguf::V_INT64: return std::to_string(v->i);
        case gguf::V_BOOL: return v->b ? "true" : "false";
        case gguf::V_FLOAT32: case gguf::V_FLOAT64: return "a real";
        default: return std::to_string(v->u);
    }
}

inline bool same(const gguf::MetaValue* a, const gguf::MetaValue* b) {
    return a && b ? gguf::detail::equal_value(*a, *b) : a == b;
}

// Whether a token type is a whole-token special, control (3) or user-defined (4), which the tokenizer reads alike (tokenizer/tokenizer.hpp).
inline bool special(const gguf::MetaValue& e) {
    const uint64_t v = e.vtype == gguf::V_INT8 || e.vtype == gguf::V_INT16 || e.vtype == gguf::V_INT32 || e.vtype == gguf::V_INT64 ? uint64_t(e.i) : e.u;
    return v == 3 || v == 4;
}

// The first entry at which two arrays of one length differ to pairing, or their length when they match; token types may differ between the two kinds of special.
inline size_t first_difference(const std::string& key, const gguf::MetaValue& a, const gguf::MetaValue& b) {
    size_t i = 0;
    while (i < a.arr.size() && (gguf::detail::equal_value(a.arr[i], b.arr[i]) || (key == "tokenizer.ggml.token_type" && special(a.arr[i]) && special(b.arr[i])))) ++i;
    return i;
}

inline std::string architecture(const gguf::GGUFModel& m) {
    const auto* a = m.find("general.architecture");
    return a && a->vtype == gguf::V_STRING ? a->s : std::string();
}

} // namespace detail

// The kind of drafter the file `drafter` (from `drafter_path`) is for the model `target` (from `target_path`), or a refusal naming both files and what differs; every kind shares the target's tokenizer.
// A file of the target's architecture whose tensors all sit in blocks past the target's layers is its MTP blocks, its metadata the target's but for the block counts and per-block arrays; any other file is a draft model.
inline DrafterKind pair(const gguf::GGUFModel& target, const std::string& target_path, gguf::GGUFModel& drafter, const std::string& drafter_path) {
    const auto refuse = [&](const std::string& what) {
        return std::runtime_error("inference: the drafter " + drafter_path + " does not pair with " + target_path + ": " + what);
    };
    // Two arrays of one length are refused at the first entry that differs, any other values by both values.
    const auto differs = [&](const std::string& key, const gguf::MetaValue* t, const gguf::MetaValue* d) {
        if (t && d && t->vtype == gguf::V_ARRAY && d->vtype == gguf::V_ARRAY && t->arr.size() == d->arr.size()) {
            const size_t i = detail::first_difference(key, *t, *d);
            if (i < t->arr.size())
                return refuse(key + " entry " + std::to_string(i) + " is " + detail::shown(&d->arr[i]) + " where the model has " + detail::shown(&t->arr[i]));
        }
        return refuse(key + " is " + detail::shown(d) + " where the model has " + detail::shown(t));
    };
    for (const char* key : {"tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges",
                            "tokenizer.ggml.eos_token_id"}) {
        const auto *t = target.find(key), *d = drafter.find(key);
        if (detail::same(t, d)) continue;
        // Token types that differ only between control and user-defined specials pair, as the target's tokenizer reads both drafter and model.
        if (t && d && t->vtype == gguf::V_ARRAY && d->vtype == gguf::V_ARRAY && t->arr.size() == d->arr.size() &&
            detail::first_difference(key, *t, *d) == t->arr.size())
            continue;
        throw differs(key, t, d);
    }
    const ArchEntry& entry = architecture_of(target);
    // The target's hook sees every drafter file, so a sidecar of another layout is rewritten into the target's blocks by the module that reads it; a file it does not recognise it leaves as it is.
    if (entry.normalize_drafter) entry.normalize_drafter(target, drafter);
    const std::string prefix = std::string(entry.name) + ".";
    const int blocks = metadata::integer(target, prefix + "block_count");
    const int nextn = metadata::count(target, prefix + "nextn_predict_layers", 0);
    const int layers = blocks - nextn;
    const std::string kind = detail::architecture(drafter);

    // A sidecar the hook kept under its namespace drafts beside whatever drafter the file carries, which then stays unplanned.
    bool namespaced = kind == entry.name && !drafter.tensors.empty();
    for (const auto& t : drafter.tensors) namespaced = namespaced && !t.name.compare(0, 7, "dflash.");
    if (namespaced) return DrafterKind::joined;
    bool blocks_only = !drafter.tensors.empty();
    for (const auto& t : drafter.tensors) {
        const auto b = gguf::block_of(t.name);
        if (!b || *b < size_t(layers)) blocks_only = false;
    }
    if (kind == entry.name && blocks_only) {
        const int extra = metadata::count(drafter, prefix + "nextn_predict_layers", 0);
        if (!extra) throw refuse(prefix + "nextn_predict_layers is 0, so its blocks are not MTP blocks");
        if (nextn) throw refuse("the model carries an MTP block of its own (" + prefix + "nextn_predict_layers " + std::to_string(nextn) + ")");
        const int total = metadata::integer(drafter, prefix + "block_count");
        if (total != blocks + extra)
            throw refuse(prefix + "block_count is " + std::to_string(total) + " where the model's " + std::to_string(blocks) + " layers and " +
                         std::to_string(extra) + " MTP block make " + std::to_string(blocks + extra));
        for (const auto& t : drafter.tensors)
            if (*gguf::block_of(t.name) >= size_t(total)) throw refuse("tensor " + t.name + " is past its " + std::to_string(total) + " blocks");
        // Every key under the prefix the same in both, but the counts, the per-block arrays the MTP blocks extend and the drafter's own keys under `nextn.`.
        const auto check = [&](const std::string& key) {
            if (key.compare(0, prefix.size(), prefix) || key == prefix + "block_count" || key == prefix + "nextn_predict_layers" ||
                !key.compare(0, prefix.size() + 6, prefix + "nextn."))
                return;
            const auto *t = target.find(key), *d = drafter.find(key);
            if (detail::same(t, d)) return;
            if (t && d && t->vtype == gguf::V_ARRAY && d->vtype == gguf::V_ARRAY && t->arr.size() == size_t(blocks) && d->arr.size() == size_t(total)) {
                bool prefix_equal = true;
                for (size_t i = 0; i < t->arr.size(); ++i) prefix_equal = prefix_equal && gguf::detail::equal_value(t->arr[i], d->arr[i]);
                if (prefix_equal) return;
            }
            throw differs(key, t, d);
        };
        for (const auto& kv : target.kv) check(kv.first);
        for (const auto& kv : drafter.kv) check(kv.first);
        return DrafterKind::mtp;
    }
    try {
        architecture_of(drafter);
    } catch (const std::runtime_error&) {
        throw refuse("its architecture '" + kind + "' is not one llmx runs, nor a drafter's blocks of the model's '" + std::string(entry.name) + "'");
    }
    return DrafterKind::model;
}

// The MTP blocks or namespaced sidecar of `drafter`, which pair with `target`, joined to it as if its file carried them (docs/src/inference-pair.md).
inline void join_blocks(gguf::GGUFModel& target, gguf::GGUFModel&& drafter) {
    const std::string prefix = std::string(architecture_of(target).name) + ".";
    for (const auto& kv : drafter.kv) {
        if (kv.first.compare(0, prefix.size(), prefix)) continue;
        bool replaced = false;
        for (auto& own : target.kv)
            if (own.first == kv.first) {
                own.second = kv.second;
                replaced = true;
            }
        if (!replaced) target.kv.push_back(kv);
    }
    gguf::append(target, std::move(drafter));
}

} // namespace spec
} // namespace infer
