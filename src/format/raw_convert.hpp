#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/json.hpp"
#include "format/gguf.hpp"
#include "format/weight_scales.hpp"
#include "format/output_file.hpp"
#include "quant/quant.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

// Conversion between a model as raw F32 tensors and a GGUF file: model.json names the model and each tensor with its shape, model.bin holds their floats in that order.
namespace format {

// The tensors model.json describes, each to be written as `type`.
inline std::vector<gguf::TensorInfo> raw_tensors(const jmini::Value& root, uint32_t type) {
    std::vector<gguf::TensorInfo> out;
    const jmini::Value* tensors = root.get("tensors");
    if (!tensors || !tensors->isArray())
        throw std::runtime_error("model.json: missing \"tensors\" array");
    for (const auto& t : tensors->asArray()) {
        gguf::TensorInfo jt;
        jt.type = type;
        const jmini::Value* name = t.get("name");
        if (!name || !name->isString())
            throw std::runtime_error("model.json: tensor missing \"name\" string");
        jt.name = name->asString();
        const jmini::Value* shape = t.get("shape");
        if (!shape || !shape->isArray())
            throw std::runtime_error("model.json: tensor missing \"shape\" array: " + jt.name);
        if (shape->asArray().empty() || shape->asArray().size() > 4)
            throw std::runtime_error("model.json: tensor rank must be between 1 and 4: " + jt.name);
        for (const auto& d : shape->asArray()) {
            if (!d.isNumber())
                throw std::runtime_error("model.json: shape dim is not a number: " + jt.name);
            const double v = d.asNumber();
            // JSON numbers are doubles; stay within their consecutive integer range.
            if (!std::isfinite(v) || v < 1 || v > 9007199254740991.0 || std::floor(v) != v)
                throw std::runtime_error("model.json: dimension must be an integer from 1 to 2^53-1: " + jt.name);
            jt.ne.push_back(uint64_t(v));
        }
        out.push_back(std::move(jt));
    }
    return out;
}

// The GGML type a quantize type name selects, or none for any other name: q8_0 and q4_0 are the only types quantize writes.
inline std::optional<uint32_t> quant_type_of(const std::string& name) {
    if (name == "q8_0") return quant::GGML_TYPE_Q8_0;
    if (name == "q4_0") return quant::GGML_TYPE_Q4_0;
    return std::nullopt;
}

// GGUF's general.file_type for a model whose matrices are all `type`.
inline uint32_t file_type_of(uint32_t type) {
    if (type == quant::GGML_TYPE_Q8_0) return 7;   // MOSTLY_Q8_0
    if (type == quant::GGML_TYPE_Q4_0) return 2;   // MOSTLY_Q4_0
    throw std::runtime_error("quantize: no file type for this quant type");
}

// Write the model model.json and model.bin describe as a GGUF file whose tensors are all `type`; returns the tensor count.
inline size_t quantize_raw(const std::string& json_path, const std::string& bin_path, const std::string& out_path, uint32_t type) {
    const quant::QuantType* qt = quant::Registry::instance().get(type);
    if (!qt || !qt->quantize) throw std::runtime_error("quantize: unsupported quant type");
    std::ifstream jf(std::filesystem::u8path(json_path));
    if (!jf) throw std::runtime_error("cannot open " + json_path);
    std::stringstream jss;
    jss << jf.rdbuf();
    jmini::Value root = jmini::parse(jss.str());
    gguf::GGUFModel m;
    m.files = {json_path, bin_path};
    m.tensors = raw_tensors(root, type);
    uint64_t need = 0;
    uint64_t output_size = 0;
    for (const auto& t : m.tensors) {
        need = gguf::checked_add(need, gguf::checked_multiply(t.n_elements(), sizeof(float)));
        output_size = gguf::checked_add(gguf::aligned_size(output_size, alignof(float)), t.data_size());
    }
    std::vector<float> values;
    if (need / sizeof(float) > values.max_size() ||
        need > uint64_t(std::numeric_limits<std::streamsize>::max()) ||
        output_size > m.blob.max_size())
        throw std::runtime_error("model.json: tensor storage exceeds allocation or stream limit");

    std::ifstream bf(std::filesystem::u8path(bin_path), std::ios::binary);
    if (!bf) throw std::runtime_error("cannot open " + bin_path);
    bf.exceptions(std::ios::failbit | std::ios::badbit);
    bf.seekg(0, std::ios::end);
    const std::streamoff sz = bf.tellg();
    if (sz < 0) throw std::runtime_error("cannot determine model.bin size");
    if (uint64_t(sz) != need)
        throw std::runtime_error("model.bin size does not match model.json tensor shapes");
    bf.seekg(0, std::ios::beg);
    values.resize(size_t(need / sizeof(float)));
    if (need) bf.read(reinterpret_cast<char*>(values.data()), std::streamsize(need));
    const float* fptr = values.data();
    m.blob.reserve(size_t(output_size));

    const jmini::Value* name = root.get("name");
    gguf::MetaValue mv_name; mv_name.vtype = gguf::V_STRING; mv_name.s = (name && name->isString()) ? name->asString() : "custom";
    gguf::MetaValue mv_arch; mv_arch.vtype = gguf::V_STRING; mv_arch.s = "custom";
    gguf::MetaValue mv_qver; mv_qver.vtype = gguf::V_UINT32; mv_qver.u = 2;   // quantization_version
    gguf::MetaValue mv_ft;   mv_ft.vtype = gguf::V_UINT32; mv_ft.u = file_type_of(type);
    m.kv.emplace_back("general.name", mv_name);
    m.kv.emplace_back("general.architecture", mv_arch);
    m.kv.emplace_back("general.quantization_version", mv_qver);
    m.kv.emplace_back("general.file_type", mv_ft);

    for (const auto& t : m.tensors) {
        const size_t nblocks = size_t(t.n_elements() / qt->block_size);
        std::vector<uint8_t> q(size_t(t.data_size()));
        qt->quantize(fptr, q.data(), nblocks);
        fptr += size_t(t.n_elements());
        m.add_tensor_data(q);
    }
    gguf::write_gguf(m, out_path);
    return m.tensors.size();
}

// Write a GGUF file's tensors as raw F32, the model.json and model.bin that quantize_raw reads.
inline void dequantize_to_raw(const std::string& in_path, const std::string& out_json, const std::string& out_bin) {
    const auto output_path = [](const std::string& path) {
        std::error_code ec;
        auto resolved = std::filesystem::absolute(std::filesystem::u8path(path), ec);
        if (!ec) resolved = std::filesystem::weakly_canonical(resolved, ec);
        if (ec) throw std::runtime_error("cannot resolve output " + path + ": filesystem error " + std::to_string(ec.value()));
        return resolved;
    };
    const auto json_path = output_path(out_json), bin_path = output_path(out_bin);
    bool same_name = json_path == bin_path;
#if defined(_WIN32)
    same_name = CompareStringOrdinal(json_path.c_str(), -1, bin_path.c_str(), -1, TRUE) == CSTR_EQUAL;
#endif
    std::error_code ec;
    if (same_name || std::filesystem::equivalent(json_path, bin_path, ec))
        throw std::runtime_error("raw outputs must be different files: " + out_json + " and " + out_bin);
    gguf::GGUFModel m = gguf::read_gguf(in_path);
    const auto scales = gguf::weight_scales(m);
    for (size_t i = 0; i < scales.size(); ++i) {
        if (!scales[i]) continue;
        const auto& weight = m.tensors[i];
        const auto& scale = m.tensors[*scales[i]];
        const uint64_t count = scale.n_elements(), experts = weight.ne.size() == 3 ? weight.ne[2] : 1;
        if (scale.type != quant::GGML_TYPE_F32 || scale.ne.empty() || !count || (count != 1 && count != experts))
            throw std::runtime_error("dequantize: incompatible weight scale " + weight.name);
    }
    for (const auto& t : m.tensors) {
        const quant::QuantType* qt = quant::Registry::instance().get(t.type);
        if (t.type != quant::GGML_TYPE_F32 && (!qt || !qt->dequantize))
            throw std::runtime_error("unsupported tensor type in dequantize: " + t.name);
    }
    gguf::map_payload(m);
    std::stringstream js;
    js << "{\n";
    js << "  \"name\": " << jmini::quote(in_path) << ",\n";
    js << "  \"tensors\": [\n";
    for (size_t i = 0; i < m.tensors.size(); i++) {
        const auto& t = m.tensors[i];
        js << "    {\"name\": " << jmini::quote(t.name) << ", \"shape\": [";
        for (size_t d = 0; d < t.ne.size(); d++) {
            if (d) js << ", ";
            js << t.ne[d];
        }
        js << "]}";
        if (i + 1 < m.tensors.size()) js << ",";
        js << "\n";
    }
    js << "  ]\n}\n";

    std::vector<uint8_t> out;
    for (size_t i = 0; i < m.tensors.size(); i++) {
        const auto& t = m.tensors[i];
        const size_t n = (size_t)t.n_elements();
        if (!n) continue;
        const uint8_t* raw = m.tensor_data(i);
        std::vector<float> f(n);
        if (t.type == quant::GGML_TYPE_F32) {
            std::memcpy(f.data(), raw, n * 4);
        } else {
            const quant::QuantType* qt = quant::Registry::instance().get(t.type);
            qt->dequantize(raw, f.data(), n / qt->block_size);
        }
        if (scales[i]) {
            const size_t count = size_t(m.tensors[*scales[i]].n_elements());
            const uint8_t* values = m.tensor_data(*scales[i]);
            const size_t per = n / count;
            for (size_t j = 0; j < n; ++j) {
                float scale;
                std::memcpy(&scale, values + (j / per) * sizeof(float), sizeof(float));
                f[j] *= scale;
            }
        }
        out.resize(out.size() + n * 4);
        std::memcpy(out.data() + (out.size() - n * 4), f.data(), n * 4);
    }

    OutputFile json(out_json, std::ios::out, m.files), bin(out_bin, std::ios::binary, m.files);
    json.write([&](std::ostream& os) { os << js.str(); });
    bin.write([&](std::ostream& os) {
        if (!out.empty()) os.write((const char*)out.data(), (std::streamsize)out.size());
    });
    // Both files are complete before either replaces its destination. Separate renames are not a pair transaction.
    json.publish();
    // An initially absent name can alias the first file on a case-insensitive filesystem.
    if (std::filesystem::equivalent(json_path, bin_path, ec))
        throw std::runtime_error("raw outputs must be different files: " + out_json + " and " + out_bin);
    bin.publish();
}

} // namespace format
