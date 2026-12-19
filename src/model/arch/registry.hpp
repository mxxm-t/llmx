#pragma once
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

#include "format/gguf.hpp"
#include "format/weight_scales.hpp"
#include "model/weights.hpp"
#include "model/architecture.hpp"
#include "model/arch/qwen3.hpp"
#include "model/arch/qwen35.hpp"
#include "model/arch/qwen4exp.hpp"
#include "model/arch/deepseek4/model.hpp"
#include "model/arch/inkling2/model.hpp"
#include "model/arch/sensenova_loop.hpp"
#include "model/arch/minimax_m3.hpp"
#include "model/arch/nemochonk/model.hpp"
#include "model/arch/deepseek41_vision.hpp"
#include "model/arch/inkling2_vision.hpp"
#include "model/arch/pixtral_vision.hpp"
#include "model/arch/qwen3vl_vision.hpp"
#include "model/encoder.hpp"

// The architectures llmx runs, by the name a file gives: the one place such a name is read and accepted, and the one step from a file's metadata to its architecture.

namespace infer {

// A general.architecture value and the reader of its files, which reads the configuration under the name's prefix.
struct ArchEntry {
    const char* name;
    std::shared_ptr<const Architecture> (*read)(const gguf::GGUFModel&, const std::string& prefix, const rope::Request&);
    backend::Dtype dtype;
    // A drafter file's header adaptation into the target's blocks, called by the pairing owner after tokenizer equality for every drafter file; a file the hook does not recognise is left as it is, and null preserves the ordinary contract.
    void (*normalize_drafter)(const gguf::GGUFModel& target, gguf::GGUFModel& side) = nullptr;
    // The table that reads a Hugging Face directory of the architecture (model/arch/hf_config.hpp), or null for one llmx reads only from GGUF.
    const hf::Table& (*hf_table)() = nullptr;
    // Whether the module computes `attention.sliding_window`; a file carrying the key for another module is refused rather than read with full attention.
    bool windowed = false;
};

// GGUF has no source dtype; these are architecture defaults, not declarations inferred from weight storage.
inline const ArchEntry kArchitectures[] = {
    {"qwen3", qwen3::open_dense, backend::Dtype::bf16, nullptr, qwen3::hf_table},
    {"qwen3moe", qwen3::open_routed, backend::Dtype::bf16},
    {"qwen35", qwen35::open_dense, backend::Dtype::bf16, dflash::normalize_beside, qwen35::hf_table},
    {"qwen35moe", qwen35::open_routed, backend::Dtype::bf16, dflash::normalize_beside},
    {"qwen4exp", qwen4exp::open, backend::Dtype::bf16, qwen4exp::normalize_drafter, qwen4exp::hf_table},
    {"deepseek41", deepseek4::open_v41, backend::Dtype::bf16, deepseek4::normalize_drafter, nullptr, true},
    {"minimax-m3", minimax_m3::open, backend::Dtype::bf16},
    {"inkling2_loop", inkling2::open, backend::Dtype::bf16, inkling2::normalize_drafter, nullptr, true},
    {"sensenova_loop", sensenova_loop::open, backend::Dtype::bf16},
    {"nemochonk", nemochonk::open, backend::Dtype::bf16},
};

// The entry a file's general.architecture names; a file without the key is read as qwen3, since the tests' fixtures write none.
inline const ArchEntry& architecture_of(const gguf::GGUFModel& m) {
    const auto* a = m.find("general.architecture");
    const std::string name = a ? (a->vtype == gguf::V_STRING ? a->s : std::string()) : "qwen3";
    for (const ArchEntry& e : kArchitectures)
        if (name == e.name) return e;
    throw std::runtime_error("inference: unsupported metadata general.architecture");
}

// The entry whose table reads a Hugging Face config.json of `model_type`; a type no module has a table for is refused by name.
inline const ArchEntry& hf_architecture(const std::string& model_type) {
    for (const ArchEntry& e : kArchitectures)
        if (e.hf_table && model_type == e.hf_table().model_type) return e;
    throw std::runtime_error("inference: no Hugging Face reader for model_type " + model_type);
}

// A GGUF model's weights: its architecture, whose configuration is read once with the command line's rope request, and a view of every tensor, whose data is null while the tensor's file is not mapped (gguf::map_payload).
// A tensor table whose storage count does not match its tensors, with a rank above four, or an offset or extent outside the payload is refused, which includes a payload its owner released; read_gguf has refused duplicate names already.
inline ModelWeights gguf_weights(const gguf::GGUFModel& m, const rope::Request& request = {}) {
    const ArchEntry& entry = architecture_of(m);
    const std::string prefix = std::string(entry.name) + ".";
    if (!entry.windowed && m.find(prefix + "attention.sliding_window")) throw std::runtime_error("inference: unsupported metadata " + prefix + "attention.sliding_window");
    ModelWeights w;
    w.arch = entry.read(m, prefix, request);
    w.declared_dtype = entry.dtype;
    if (m.offsets.size() != m.tensors.size())
        throw std::runtime_error("inference: tensor storage count mismatch");
    w.tensors.reserve(m.tensors.size());
    const auto scales = gguf::weight_scales(m);
    for (size_t i = 0; i < m.tensors.size(); i++) {
        const auto& t = m.tensors[i];
        if (t.ne.size() > 4)
            throw std::runtime_error("inference: invalid tensor rank " + t.name);
        const uint64_t bytes = t.data_size();
        // A composite's bytes are made at load (format/hf_quant.hpp), so only its parts lie in the payload.
        if (!m.composites.count(i) && (m.offsets[i] % gguf::value_alignment(t.type) || m.offsets[i] > m.payload_size() || bytes > m.payload_size() - m.offsets[i]))
            throw std::runtime_error("inference: invalid tensor storage " + t.name);
        w.tensors.push_back({t.name, t.ne, t.type, m.tensor_data(i), (size_t)bytes});
        w.tensors.back().scale = scales[i];
    }
    return w;
}

// The weights are views into the model, so a temporary model, const or not, would leave them dangling.
ModelWeights gguf_weights(const gguf::GGUFModel&&, const rope::Request& = {}) = delete;

// A vision encoder llmx runs, by the general.architecture and clip.projector_type an mmproj file gives, and the reader of its files (docs/VISION.md, section 9).
struct VisionEntry {
    const char* architecture;
    const char* projector;
    std::shared_ptr<const VisionArchitecture> (*read)(const gguf::GGUFModel&);
    backend::Dtype dtype;
};

inline const VisionEntry kVisionEncoders[] = {
    {"clip", "qwen3vl_merger", qwen3vl_vision::open, backend::Dtype::bf16},
    {"clip", "deepseek41v", deepseek41_vision::open, backend::Dtype::bf16},
    {"clip", "inkling2v", inkling2_vision::open, backend::Dtype::bf16},
    {"clip", "pixtral", pixtral_vision::open, backend::Dtype::bf16},
};

// The entry an mmproj file names; another architecture or projector is refused by name.
inline const VisionEntry& vision_of(const gguf::GGUFModel& m) {
    const auto* a = m.find("general.architecture");
    // Some converters write the projector under clip.vision.
    const auto* p = m.find("clip.projector_type") ? m.find("clip.projector_type") : m.find("clip.vision.projector_type");
    const std::string arch = a && a->vtype == gguf::V_STRING ? a->s : std::string();
    const std::string projector = p && p->vtype == gguf::V_STRING ? p->s : std::string();
    for (const VisionEntry& e : kVisionEncoders)
        if (arch == e.architecture && projector == e.projector) return e;
    if (arch != "clip") throw std::runtime_error("inference: unsupported vision encoder general.architecture");
    throw std::runtime_error("inference: unsupported vision encoder clip.projector_type");
}

// An mmproj file's encoder module and a view of every tensor, whose data is null while the file is not mapped.
struct VisionWeights {
    std::shared_ptr<const VisionArchitecture> arch;
    std::vector<TensorView> tensors;
    backend::Dtype declared_dtype = backend::Dtype::bf16;
};

inline VisionWeights vision_weights(const gguf::GGUFModel& m) {
    const VisionEntry& entry = vision_of(m);
    gguf::weight_scales(m, false);
    VisionWeights w;
    w.arch = entry.read(m);
    w.declared_dtype = entry.dtype;
    if (m.offsets.size() != m.tensors.size()) throw std::runtime_error("inference: tensor storage count mismatch");
    for (size_t i = 0; i < m.tensors.size(); ++i) {
        const auto& t = m.tensors[i];
        if (t.ne.size() > 4) throw std::runtime_error("inference: invalid tensor rank " + t.name);
        const uint64_t bytes = t.data_size();
        if (m.offsets[i] % alignof(float) || m.offsets[i] > m.payload_size() || bytes > m.payload_size() - m.offsets[i])
            throw std::runtime_error("inference: invalid tensor storage " + t.name);
        w.tensors.push_back({t.name, t.ne, t.type, m.tensor_data(i), (size_t)bytes});
    }
    return w;
}

// The weights are views into the model, so a temporary model, const or not, would leave them dangling.
VisionWeights vision_weights(const gguf::GGUFModel&&) = delete;

// The shape of the model llmx bench times without a file.
struct SyntheticShape {
    int n_layer, n_embd, n_ff, n_head, n_head_kv, head_dim, n_vocab;
    uint32_t seed;
};

// That model with random weights, Q8_0 matrices and F32 norms, written as a file of the first entry, qwen3, which names it.
inline gguf::GGUFModel synthetic_model(const SyntheticShape& s) {
    return qwen3::synthetic_model(kArchitectures[0].name, s.n_layer, s.n_embd, s.n_ff, s.n_head, s.n_head_kv, s.head_dim, s.n_vocab, s.seed);
}

} // namespace infer
