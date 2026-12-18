#include <algorithm>
#include <chrono>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>
#include "core/args.hpp"
#ifdef LLMX_COMPARE_REFERENCE
#include "llama.h"
#else
#include "inference/load.hpp"
#endif
using Clock = std::chrono::steady_clock;
int main(int argc, char ** argv) {
    const core::Utf8Args utf8_args(argc, argv);
    int threads = 6;
    if (argc == 5 && std::string_view(argv[3]) == "--threads") {
        const std::string_view value(argv[4]);
        const auto result = std::from_chars(value.data(), value.data() + value.size(), threads);
        if (result.ec != std::errc{} || result.ptr != value.data() + value.size() ||
            threads < 1 || threads > 64) {
            std::cerr << "--threads must be an integer from 1 to 64\n";
            return 2;
        }
    } else if (argc != 3) {
        std::cerr << "usage: compare-cpu MODEL.gguf TOKEN_IDS.txt [--threads N]\n"
                  << "  --threads: 1-64, default 6 (both prefill and decode)\n";
        return 2;
    }
    std::ifstream input(argv[2]);
    std::vector<uint32_t> ids;
    uint32_t id;
    while (input >> id) ids.push_back(id);
    if (ids.size() != 247) throw std::runtime_error("expected 247 pinned HF tokens");
    const size_t np = ids.size() - 32;
    std::vector<uint32_t> prompt(ids.begin(), ids.begin() + np);
#ifdef LLMX_COMPARE_REFERENCE
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = (uint32_t)np;
    cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv = cp.op_offload = false;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 4;
    const size_t nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<llama_token> ref_ids(ids.begin(), ids.end());
#else
    infer::ModelOptions options;
    options.kv_k = options.kv_v = backend::KVType::f32;
    infer::PlacementRequest request;
    request.names = {"cpu"};
    request.ubatch = 128;
    const auto loaded = infer::load_model(argv[1], {backend::make_cpu_backend()}, request, options);
    infer::Model& model = *loaded->model;
    model.set_threads(threads);
#endif
    for (int run = 0; run < 2; ++run) {
#ifdef LLMX_COMPARE_REFERENCE
        llama_memory_clear(llama_get_memory(ctx), true);
#else
        model.reset();
#endif
        const auto start = Clock::now();
#ifdef LLMX_COMPARE_REFERENCE
        if (llama_decode(ctx, llama_batch_get_one(ref_ids.data(), (int32_t)np))) return 5;
        llama_synchronize(ctx);
#else
        auto logits = model.prefill(prompt);
#endif
        const auto pp_end = Clock::now();
        for (size_t i = np; i < ids.size(); ++i) {
#ifdef LLMX_COMPARE_REFERENCE
            if (llama_decode(ctx, llama_batch_get_one(&ref_ids[i], 1))) return 6;
            llama_synchronize(ctx);
#else
            const float* p = model.step(ids[i]);
            logits.assign(p, p + model.n_vocab());
#endif
        }
        const auto tg_end = Clock::now();
#ifdef LLMX_COMPARE_REFERENCE
        const float * values = llama_get_logits_ith(ctx, -1);
#else
        const float * values = logits.data();
        const size_t nv = logits.size();
#endif
        double sum = 0;
        for (size_t i = 0; i < nv; ++i) {
            if (!std::isfinite(values[i])) return 7;
            sum += values[i];
        }
        std::cout << std::setprecision(10) << "{\"run\":" << run
                  << ",\"threads\":" << threads
                  << ",\"pp_tokens\":" << np << ",\"tg_tokens\":32,\"pp_ms\":"
                  << std::chrono::duration<double,std::milli>(pp_end-start).count()
                  << ",\"tg_ms\":" << std::chrono::duration<double,std::milli>(tg_end-pp_end).count()
                  << ",\"top1\":" << (std::max_element(values,values+nv)-values)
                  << ",\"logit_sum\":" << sum << "}" << std::endl;
    }
#ifdef LLMX_COMPARE_REFERENCE
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
#endif
}
