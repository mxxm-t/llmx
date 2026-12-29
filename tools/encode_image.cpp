// llmx-encode-image MMPROJ IMAGE OUT: an image's rows from a vision encoder's mmproj file, written as F32, with its grid, tokens and encode time printed as one JSON line (docs/VISION.md, section 8, step 3).
// With --repeat N the image is encoded N times more and each time is printed; with --profile, on one Vulkan device, one more encode's device time per kernel (docs/VISION.md, section 10).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/devices.hpp"
#include "config.hpp"
#if LLMX_HAS_BACKEND_VULKAN
#include "backends/vulkan/vulkan_backend.hpp"
#endif
#include "core/args.hpp"
#include "core/json.hpp"
#include "format/gguf.hpp"
#include "image/image.hpp"
#include "inference/media.hpp"
#include "model/arch/registry.hpp"
#include "model/encoder.hpp"
#include "model/place.hpp"

namespace {

int usage(const std::string& why) {
    std::cerr << "usage: llmx-encode-image MMPROJ IMAGE OUT [--device D] [--threads N] [--dtype auto|f32|f16|bf16] [--image-max-tokens N] [--text MODEL] [--repeat N] [--profile]\n"
              << "error: " << why << "\n";
    return 2;
}

uint64_t positive(const std::string& flag, const std::string& v) {
    size_t used = 0;
    unsigned long long n = 0;
    try {
        n = std::stoull(v, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    if (used != v.size() || !n || v[0] == '-' || v[0] == '+') throw std::invalid_argument(flag + " needs a positive whole number");
    return n;
}

}  // namespace

int main(int argc, char** argv) {
    const core::Utf8Args utf8_args(argc, argv);
    std::vector<std::string> positional;
    std::string device = "cpu", dtype = "auto", text;
    int threads = 0;
    std::optional<uint64_t> max_tokens;
    uint64_t repeat = 0;
    bool profile = false;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            const auto value = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
                return argv[++i];
            };
            if (a == "--device") device = value();
            else if (a == "--threads") threads = int(positive(a, value()));
            else if (a == "--dtype") dtype = value();
            else if (a == "--image-max-tokens") max_tokens = positive(a, value());
            else if (a == "--text") text = value();
            else if (a == "--repeat") repeat = positive(a, value());
            else if (a == "--profile") profile = true;
            else if (a.size() > 1 && a[0] == '-') throw std::invalid_argument("unknown flag " + a);
            else positional.push_back(a);
        }
        if (positional.size() != 3) throw std::invalid_argument("three files are needed");
    } catch (const std::invalid_argument& e) {
        return usage(e.what());
    }
    try {
        const gguf::GGUFModel file = gguf::read_gguf(positional[0]);
        const infer::VisionWeights weights = infer::vision_weights(file);
        std::vector<backend::BackendPtr> backends = backend::make_backends(backend::device_specs(device), profile, 1);
        if (backends.size() != 1) throw std::runtime_error("--device: the encoder runs on one device");
        if (profile && device.rfind("vulkan:", 0) != 0) throw std::runtime_error("--profile times one Vulkan device's kernels");
        if (threads) backends[0]->set_threads(threads);
        std::optional<backend::Dtype> requested;
        if (dtype == "f32") requested = backend::Dtype::f32;
        else if (dtype == "f16") requested = backend::Dtype::f16;
        else if (dtype == "bf16") requested = backend::Dtype::bf16;
        else if (dtype != "auto") throw std::invalid_argument("--dtype takes auto, f32, f16 or bf16");
        const infer::DtypePlan plan = infer::resolve_dtype(weights.declared_dtype, backends, {device}, requested);
        // An encoder whose block holds rows of the text embedding reads them from the text model's file, whose header alone is read.
        const std::optional<gguf::GGUFModel> text_file = text.empty() ? std::nullopt : std::optional<gguf::GGUFModel>(gguf::read_gguf(text));
        const std::unique_ptr<infer::Vision> vision = infer::open_encoder(positional[0], *backends[0], plan.effective, max_tokens, text_file ? &*text_file : nullptr);
        infer::VisionEncoder& encoder = *vision->encoder;
        std::ifstream in(positional[1], std::ios::binary);
        if (!in) throw std::runtime_error("cannot open " + positional[1]);
        const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const infer::PreparedImage read = infer::prepare_image(*vision, bytes);
        const auto t0 = std::chrono::steady_clock::now();
        const image::Prepared prepared = image::patches(*read.resized, vision->params);
        const auto t1 = std::chrono::steady_clock::now();
        const std::vector<float> rows = encoder.encode(prepared);
        const auto t2 = std::chrono::steady_clock::now();
        // Encodes after the first, whose time holds the kernels' first builds and the scratch's growth.
        std::vector<double> again;
        for (uint64_t i = 0; i < repeat; ++i) {
            const auto a = std::chrono::steady_clock::now();
            encoder.encode(prepared);
            again.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
        }
        std::ofstream out(positional[2], std::ios::binary);
        out.write(reinterpret_cast<const char*>(rows.data()), std::streamsize(rows.size() * sizeof(float)));
        if (!out) throw std::runtime_error("cannot write " + positional[2]);
        const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        std::cout << "{\"grid\":[" << prepared.grid_h << "," << prepared.grid_w << "],\"tokens\":" << encoder.architecture().tokens(prepared.grid_h, prepared.grid_w)
                  << ",\"width\":" << encoder.plan().out_width << ",\"dtype\":" << jmini::quote(backend::dtype_name(plan.effective))
                  << ",\"prepare_ms\":" << jmini::number(float(read.resize_ms + ms(t0, t1))) << ",\"encode_ms\":" << jmini::number(float(ms(t1, t2)));
        if (!again.empty()) {
            std::cout << ",\"again_ms\":[";
            for (size_t i = 0; i < again.size(); ++i) std::cout << (i ? "," : "") << jmini::number(float(again[i]));
            std::cout << "]";
        }
        std::cout << "}\n";
#if LLMX_HAS_BACKEND_VULKAN
        if (profile) {
            backends[0]->kernel_times();
            encoder.encode(prepared);
            const backend::Backend::KernelTimes reading = backends[0]->kernel_times();
            auto times = reading.kernels;
            std::sort(times.begin(), times.end(), [](const auto& x, const auto& y) { return x.second > y.second; });
            double total = 0.0;
            for (const auto& t : times) total += t.second;
            std::cout << "profile: " << total << " ms of device time over " << reading.dispatches << " dispatches sampled\n";
            for (const auto& t : times) std::cout << "profile:   " << t.first << " " << t.second << " ms (" << (total > 0.0 ? 100.0 * t.second / total : 0.0) << "%)\n";
        }
#endif
    } catch (const std::exception& e) {
        std::cerr << "llmx-encode-image: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
