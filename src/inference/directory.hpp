#pragma once
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/json.hpp"
#include "format/gguf.hpp"
#include "format/hf_quant.hpp"
#include "format/safetensors.hpp"
#include "format/weight_scales.hpp"
#include "model/arch/registry.hpp"
#include "tokenizer/hf_tokenizer.hpp"

// A Hugging Face model directory read as the GGUF file its converter writes would read: the tensors under the architecture's names, its metadata and its tokenizer keys.
// The tensors keep the directory's types; the loader widens 16-bit vectors to F32, as the converter stores them (`detail::widened_on_load`, inference/load.hpp).

namespace infer {

// Whether `path` names a directory, which the loader reads as a Hugging Face model.
inline bool is_model_directory(const std::string& path) {
    std::error_code ec;
    return std::filesystem::is_directory(std::filesystem::u8path(path), ec);
}

// The files of a directory its metadata is read from, in a fixed order, those present.
inline std::vector<std::string> directory_metadata_files(const std::string& dir) {
    const std::filesystem::path root = std::filesystem::u8path(dir), tokenizer = bpe::hf::tokenizer_folder(dir);
    std::vector<std::string> files;
    for (const std::filesystem::path& p : {root / "config.json", tokenizer / "tokenizer.json", tokenizer / "tokenizer_config.json", tokenizer / "chat_template.jinja", root / "model.safetensors.index.json"})
        if (std::filesystem::exists(p)) files.push_back(p.u8string());
    return files;
}

// Every file whose bytes the weights of the model at `path`, read as `read`, are: the path, or a directory's metadata files, and each file the reader found tensors in.
// A first shard of metadata alone is the same bytes for models whose tensors differ, so a disk tier's identity takes them all (server::DiskTier).
inline std::vector<std::string> model_files(const std::string& path, const gguf::GGUFModel& read) {
    std::vector<std::string> files = is_model_directory(path) ? directory_metadata_files(path) : std::vector<std::string>{path};
    for (const auto& segment : read.segments)
        if (std::find(files.begin(), files.end(), segment.path) == files.end()) files.push_back(segment.path);
    return files;
}

// `files`, where given, takes the directory's model_files before hf_quant and join_parts drop any tensor.
inline gguf::GGUFModel read_directory(const std::string& dir, std::vector<std::string>* files = nullptr) {
    const std::filesystem::path config_path = std::filesystem::u8path(dir) / "config.json";
    std::ifstream stream(config_path, std::ios::binary);
    if (!stream) throw std::runtime_error("cannot open file: " + config_path.u8string());
    jmini::Value config = jmini::parse(std::string((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>()));
    const jmini::Value* type = config.isObject() ? config.get("model_type") : nullptr;
    if (!type || !type->isString()) throw std::runtime_error("config.json gives no model_type");
    const std::string model_type = type->str;
    const ArchEntry& entry = hf_architecture(model_type);
    gguf::GGUFModel m = safetensors::read_directory(dir);
    if (files) *files = model_files(dir, m);
    // Parts stored apart are one tensor before any rule reads them; hf_quant owns quantization_config, which goes before the architecture's table reads the rest.
    hf::join_parts(entry.hf_table(), m);
    const auto quantization = std::find_if(config.obj.begin(), config.obj.end(), [](const auto& item) { return item.first == "quantization_config"; });
    hf_quant::apply(quantization == config.obj.end() ? nullptr : &quantization->second, m);
    if (quantization != config.obj.end()) config.obj.erase(quantization);
    hf::apply(entry.hf_table(), entry.name, config, m);
    // hf::apply has held vocab_size to the embedding's rows; the token ids are read beside it.
    const jmini::Value& keys = hf::keys_of(entry.hf_table(), config);
    const uint64_t rows = uint64_t(keys.get("vocab_size")->num);
    for (auto& item : bpe::hf::read_keys(dir, keys, rows)) m.kv.push_back(std::move(item));
    return m;
}

// The model at `path`: a GGUF file, the first of a shard set, or a Hugging Face directory, each F8_E4M3 weight with its scale grid (format/weight_scales.hpp).
// `files`, where given, takes the files whose bytes its weights are (model_files), read before any tensor is dropped.
inline gguf::GGUFModel read_model(const std::string& path, std::vector<std::string>* files = nullptr) {
    if (is_model_directory(path)) return read_directory(path, files);
    gguf::GGUFModel m = gguf::read_gguf(path);
    if (files) *files = model_files(path, m);
    gguf::fp8_grids(m);
    return m;
}

} // namespace infer
