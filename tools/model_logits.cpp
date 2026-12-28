// Full-vocabulary captures for the quantization plan's device-versus-CPU gate: every prompt position in batched and per-token execution, then 64 argmax steps after one prefill.
// With a tensor width the devices form tensor groups of that many (docs/TENSOR-SPLIT.md), each listed device a backend of its own, so `cpu,cpu` is a group of two CPU backends, which the command line's listed-once rule does not form.
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <string>
#include <vector>
#include "backends/devices.hpp"
#include "core/build_id.hpp"
#include "core/args.hpp"
#include "core/json.hpp"
#include "core/list.hpp"
#include "inference/load.hpp"
#include "slot_check.hpp"

template <class T>
static T integer(const char* value, T minimum, const char* name) {
    const std::string s(value);
    T n = 0;
    const auto parsed = std::from_chars(s.data(), s.data() + s.size(), n);
    if (parsed.ec != std::errc{} || parsed.ptr != s.data() + s.size() || n < minimum)
        throw std::runtime_error(std::string(name) + " is not an integer in range");
    return n;
}

static int capture(int argc, const char* const* argv) {
    if (argc < 8 || argc > 13) {
        std::cerr << "usage: llmx-model-logits MODEL IDS OUTPUT_PREFIX DEVICE CACHE UBATCH CPU_EXPERTS [SHARES [TENSOR_WIDTH [DTYPE [SLOTS [EXPERT_CACHE]]]]]\n"
                  << "  CACHE: f16 or f32; UBATCH: positive; CPU_EXPERTS: -1 for all, otherwise a count; six CPU threads\n"
                  << "  SHARES: comma-separated whole-number layer proportions, one per device or group; omitted or - uses automatic placement\n"
                  << "  TENSOR_WIDTH: devices each layer is split across, 1 by default; above 1 a device may be listed more than once\n"
                  << "  DTYPE: activation precision, auto (the default), f16, bf16, f32 or int8\n"
                  << "  SLOTS: a table file; every expert in a device slot is compared with the model's file\n"
                  << "  EXPERT_CACHE: device bytes for slots of the CPU_EXPERTS layers' experts\n";
        return 2;
    }
    try {
        const std::string cache(argv[5]), prefix(argv[3]);
        if (cache != "f16" && cache != "f32") throw std::runtime_error("CACHE must be f16 or f32");
        infer::PlacementRequest request;
        request.width = argc > 9 ? (size_t)integer(argv[9], 1, "TENSOR_WIDTH") : 1;
        if (request.width > 1)
            for (const auto& d : core::comma_list(argv[4])) request.names.push_back(backend::canonical_device(d));
        else
            request.names = backend::device_specs(argv[4]);
        request.ubatch = integer(argv[6], 1, "UBATCH");
        request.cpu_moe = integer(argv[7], -1, "CPU_EXPERTS");
        if (argc > 8 && std::string(argv[8]) != "-")
            for (const auto& share : core::comma_list(argv[8])) request.shares.push_back(integer(share.c_str(), 0, "SHARES"));
        if (argc > 10 && std::string(argv[10]) != "auto") {
            for (backend::Dtype d : {backend::Dtype::f16, backend::Dtype::bf16, backend::Dtype::f32, backend::Dtype::int8})
                if (argv[10] == std::string(backend::dtype_name(d))) request.dtype = d;
            if (!request.dtype) throw std::runtime_error("DTYPE must be auto, f16, bf16, f32 or int8");
        }
        if (argc > 12) request.expert_cache = integer(argv[12], size_t(1), "EXPERT_CACHE");
        std::ifstream input(std::filesystem::u8path(argv[2]));
        if (!input) throw std::runtime_error("cannot read token IDs");
        std::vector<uint32_t> ids;
        uint64_t value;
        while (input >> value) {
            if (value > UINT32_MAX) throw std::runtime_error("token ID exceeds uint32");
            ids.push_back((uint32_t)value);
        }
        if (!input.eof() || ids.size() < 2) throw std::runtime_error("expected at least two whole token IDs");
        infer::ModelOptions options;
        options.kv_k = options.kv_v = cache == "f16" ? backend::KVType::f16 : backend::KVType::f32;
        options.kv_tokens = ids.size() + 64;
        const auto loaded = infer::load_model(argv[1], backend::make_backends(request.names, false, request.width), request, options);
        std::cerr << loaded->plan;
        auto& model = *loaded->model;
        model.set_threads(6);
        const size_t vocab = model.n_vocab();
        for (uint32_t id : ids) if (id >= vocab) throw std::runtime_error("token ID outside vocabulary");
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "captures need IEEE binary32");
        auto output = [&](const char* phase) {
            std::ofstream file(std::filesystem::u8path(prefix + "." + phase + ".bin"), std::ios::binary);
            file.exceptions(std::ios::badbit | std::ios::failbit);
            return file;
        };
        auto save = [&](std::ofstream& file, const float* row) {
            for (size_t i = 0; i < vocab; ++i) if (!std::isfinite(row[i])) throw std::runtime_error("nonfinite captured logit");
            file.write(reinterpret_cast<const char*>(row), (std::streamsize)(vocab * sizeof(float)));
        };
        auto batched = output("batched");
        size_t rows = 0;
        model.score(ids, [&](size_t pos, const float* row) {
            if (pos != rows++) throw std::runtime_error("score positions out of order");
            save(batched, row);
        });
        if (rows != ids.size()) throw std::runtime_error("score positions missing");
        batched.close();
        const auto batched_paths = model.take_matrix_paths();
        model.reset();
        auto decode = output("decode");
        for (uint32_t id : ids) save(decode, model.step((int)id));
        decode.close();
        const auto decode_paths = model.take_matrix_paths();
        model.reset();
        auto greedy = output("greedy");
        auto logits = model.prefill(ids);
        std::vector<uint32_t> reply;
        for (size_t i = 0; i < 64; ++i) {
            save(greedy, logits.data());
            const uint32_t next = (uint32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
            reply.push_back(next);
            if (i + 1 < 64) {
                const float* p = model.step((int)next);
                logits.assign(p, p + vocab);
            }
        }
        greedy.close();
        const auto greedy_paths = model.take_matrix_paths();
        slot_check::Counts slots;
        if (argc > 11) slots = slot_check::run(model, loaded->file.files, argv[11], std::cerr);
        const auto* arch = loaded->file.find("general.architecture");
        std::cout << "{\"version\":" << jmini::quote(build_id::version()) << ",\"architecture\":" << jmini::quote(arch ? arch->s : "") << ",\"vocab\":" << vocab << ",\"tokens\":[";
        for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
        std::set<uint32_t> types;
        for (const auto& tensor : loaded->file.tensors) types.insert(tensor.type);
        std::cout << "],\"storage_types\":[";
        bool comma = false;
        for (uint32_t type : types) { std::cout << (comma ? "," : "") << type; comma = true; }
        std::cout << "],\"greedy\":[";
        for (size_t i = 0; i < reply.size(); ++i) std::cout << (i ? "," : "") << reply[i];
        std::cout << "],\"dtype\":" << jmini::quote(backend::dtype_name(loaded->dtype.effective)) << ",\"matrix_paths\":{";
        const auto paths = [](const char* phase, const std::vector<std::vector<std::string>>& devices) {
            std::cout << jmini::quote(phase) << ":[";
            for (size_t i = 0; i < devices.size(); ++i) {
                std::cout << (i ? "," : "") << "[";
                for (size_t j = 0; j < devices[i].size(); ++j) std::cout << (j ? "," : "") << jmini::quote(devices[i][j]);
                std::cout << "]";
            }
            std::cout << "]";
        };
        paths("batched", batched_paths); std::cout << ",";
        paths("decode", decode_paths); std::cout << ",";
        paths("greedy", greedy_paths);
        std::cout << "}";
        if (argc > 11) std::cout << ",\"slots\":{\"compared\":" << slots.compared() << ",\"loaded\":" << slots.loaded << ",\"landed\":" << slots.landed << ",\"wrong\":" << slots.wrong << "}";
        std::cout << "}\n";
        if (slots.wrong) throw std::runtime_error("an expert in a device slot differs from the file");
        if (argc > 11 && !slots.compared()) throw std::runtime_error("no expert slot to compare");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "model-logits: " << error.what() << '\n';
        return 1;
    }
}

int main(int argc, char** argv) {
    const core::Utf8Args utf8_args(argc, argv);
    return capture(argc, argv);
}
