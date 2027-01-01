#pragma once
// The GPU core's witnesses shared by the GPU backends' tests: each type's builds by their launches, each output against a double sum over the twin, a call's column or row its bits alone, and the fused delta step.
// A test passes its own types, classes, wave width, launches reader and require, so each keeps its own reporting.
#include "backends/backend.hpp"
#include "backends/device_profile.hpp"
#include "backends/kernel_plan.hpp"
#include "backends/gpu/kernels/shapes.h"
#include "core/bf16.hpp"
#include "core/cpus.hpp"
#include "core/fp16.hpp"
#include "core/job_threads.hpp"
#include "format/weight_scales.hpp"
#include "model/kv_cache.hpp"
#include "quant/fp4.hpp"
#include "quant/quant.hpp"
#include "quant/types.hpp"
#include "row_classes.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace twin_checks {

using backend::Backend;
using backend::Buffer;
using backend::DeviceCaps;
using backend::DeviceProfile;
using backend::BufferPtr;
using backend::Dtype;
using backend::GateMixItem;
using backend::KVType;
using backend::KVView;
using backend::MatrixPaths;
using backend::Projection;
using backend::NormGate;
using backend::RowRun;
using backend::RowRuns;
using backend::WeightView;
using backend::dtype_name;

// A failed check's report, and the kernels a backend launched since it was last asked, by name and count.
using Require = std::function<void(bool, const std::string&)>;
using Launches = std::function<std::map<std::string, size_t>(Backend&)>;

// A fast path, a row of an op's plan table: calls inside its box and at its edges, which its rule id (rule_id) witnesses, and calls just past each edge, which leave it for another row or the twin.
// `kernels` are the row's own kernels whose compiled code rocm-isa reads, held to each property in `isa`: prefetch-stop, prefetch, no-spill, no-spill-gfx906-dot, no-spill-gfx906-columns, no-vector-spill, block-512 or assembled.
struct FastPath {
    gpu_plan::Op op;
    uint8_t rule;
    std::vector<gpu_plan::Call> inside, outside;
    const char* kernels;
    const char* isa;
    const char* group = nullptr;   // the test that holds a row whose twin needs a collective, which plan_twins cannot form on one backend
};
inline std::string rule_id(gpu_plan::Op op, uint8_t rule) { return std::string(gpu_plan::kOpNames[(size_t)op]) + ":" + std::to_string(rule); }
// Every row of the backends' plan tables (src/backends/gpu/kernel_table.hpp), in table order; the table and this list change together.
inline const std::vector<FastPath>& fast_paths() {
    using gpu_plan::Op;
    constexpr int A = gpu_plan::kAnyType, F32 = (int)quant::GGML_TYPE_F32, BF16 = (int)quant::GGML_TYPE_BF16, Q8 = (int)quant::GGML_TYPE_Q8_0, Q4K = (int)quant::GGML_TYPE_Q4_K, Q51 = (int)quant::GGML_TYPE_Q5_1, Q5K = (int)quant::GGML_TYPE_Q5_K, IQ2XXS = (int)quant::GGML_TYPE_IQ2_XXS, IQ2S = (int)quant::GGML_TYPE_IQ2_S, IQ3S = (int)quant::GGML_TYPE_IQ3_S, Q6K = (int)quant::GGML_TYPE_Q6_K;
    constexpr uint16_t I8 = gpu_plan::kInt8, TS = gpu_plan::kTypedShared, IJ = gpu_plan::kInject, FP4 = gpu_plan::kFp4Keys, MO = gpu_plan::kManyOutputs, FO = gpu_plan::kFewOutputs, FI = gpu_plan::kFills, LG = gpu_plan::kLong, SR = gpu_plan::kStandInReach;
    constexpr uint32_t WS = gpu_plan::kWholeSum;
    constexpr uint8_t LT8 = gpu_plan::kLayoutLt8, CQ8 = gpu_plan::kCopyQ8T, CB = gpu_plan::kCopyBF16, EX = gpu_plan::kLayoutExp80, DN = gpu_plan::kLayoutExp20, P4 = gpu_plan::kLayoutQ4Pair;
    const auto c = [](int t0, int t1, int t2, unsigned long long rows, unsigned long long nin, unsigned long long nout, unsigned long long cols = 1, uint32_t flags = 0, uint8_t layout = 0) {
        return gpu_plan::Call{{t0, t1, t2}, rows, nin, nout, cols, flags, layout};
    };
    constexpr uint16_t TR = gpu_plan::kTwoRowOutputs, FS = gpu_plan::kFourStepRow, FR = gpu_plan::kFourRowOutputs;
    constexpr int MX = (int)quant::GGML_TYPE_MXFP4, F16 = (int)quant::GGML_TYPE_F16, F8 = (int)quant::GGML_TYPE_F8_E4M3;
    constexpr uint16_t CU = gpu_plan::kColumnsUpto;
    constexpr uint32_t CM = gpu_plan::kCombine, CS = gpu_plan::kConvStore, SH = gpu_plan::kShortRow, SC = gpu_plan::kSlotsCover;
    constexpr uint32_t HW = gpu_plan::kHalfWave, WT = gpu_plan::kWideTwin, PU = gpu_plan::kPastUnits, OR = gpu_plan::kOwnRouter, SM = gpu_plan::kSoftmax;
    static const std::vector<FastPath> rows = {
        {Op::rows_place, 0, {c(Q4K, A, A, 1, 4096, 4096), c(Q4K, A, A, 1, 4096, 12288)}, {c(Q4K, A, A, 1, 4096, 12289), c(Q8, A, A, 1, 4096, 4096)}, "", ""},
        {Op::rows_place, 1, {c(Q8, A, A, 1, 512, 7680, 1, MO)}, {c(Q8, A, A, 1, 544, 7680, 1, MO), c(Q8, A, A, 1, 512, 7680)}, "", ""},
        {Op::rows_place, 2, {c(Q8, A, A, 1, 4096, 480, 1, FO), c(Q8, A, A, 1, 4128, 480, 1, FO), c(Q8, A, A, 1, 12288, 480, 1, FO)}, {c(Q8, A, A, 1, 4064, 480, 1, FO), c(Q8, A, A, 1, 4096, 480)}, "", ""},
        {Op::rows_staged, 0, {c(F32, A, A, 512, 2048, 1), c(F32, A, A, 192, 2048, 16), c(F32, A, A, 12, 2048, 256)}, {c(F32, A, A, 513, 2048, 1), c(F32, A, A, 193, 2048, 16), c(F32, A, A, 13, 2048, 256), c(F32, A, A, 512, 2047, 1), c(F32, A, A, 512, 2049, 1)}, "", ""},
        {Op::rows_staged, 1, {c(F32, A, A, 256, 2048, 256)}, {c(F32, A, A, 255, 2048, 256), c(F32, A, A, 256, 2304, 256)}, "", ""},
        {Op::rows_staged, 2, {c(F32, A, A, 160, 2048, 512)}, {c(F32, A, A, 159, 2048, 512), c(F32, A, A, 160, 2049, 512)}, "", ""},
        {Op::rows_staged, 3, {c(BF16, A, A, 64, 256, 12), c(BF16, A, A, 64, 640, 12), c(BF16, A, A, 64, 1152, 4096), c(BF16, A, A, 4096, 2304, 4096)}, {c(BF16, A, A, 64, 255, 12), c(BF16, A, A, 64, 256, 11), c(F32, A, A, 64, 256, 12)}, "", ""},
        {Op::rows_staged, 4, {c(BF16, A, A, 64, 2048, 1), c(BF16, A, A, 64, 2048, 11)}, {c(BF16, A, A, 64, 2048, 12), c(BF16, A, A, 64, 2304, 11)}, "", ""},
        {Op::rows_staged, 5, {c(F32, A, A, 65, 2560, 512), c(F32, A, A, 128, 2560, 512)},
         {c(F32, A, A, 64, 2560, 512), c(F32, A, A, 128, 2559, 512), c(F32, A, A, 128, 2561, 512), c(F32, A, A, 128, 2560, 511), c(F32, A, A, 128, 2560, 513)}, "", ""},
        {Op::prompt_tile, 0, {c(Q4K, A, A, 64, 2048, 4096, 1, I8), c(Q4K, A, A, 64, 256, 4096, 1, I8), c(Q4K, A, A, 256, 2048, 4096, 1, I8)}, {c(Q4K, A, A, 63, 2048, 4096, 1, I8), c(Q4K, A, A, 64, 2048, 4096, 2, I8)}, "llmx_q4_k_tile8_gfx906", "assembled"},
        {Op::prompt_tile, 1, {c(Q4K, A, A, 128, 2048, 1024, 1, I8), c(Q4K, A, A, 128, 2048, 4095, 1, I8), c(Q4K, A, A, 128, 256, 1024, 1, I8), c(Q4K, A, A, 512, 2048, 2048, 1, I8)}, {c(Q4K, A, A, 127, 2048, 1024, 1, I8)}, "llmx_q4_k_tile8_gfx906", "assembled"},
        {Op::prompt_tile, 2, {c(Q4K, A, A, 128, 2048, 1023, 1, I8), c(Q4K, A, A, 1023, 2048, 64, 1, I8), c(Q4K, A, A, 128, 256, 1023, 1, I8), c(Q4K, A, A, 1023, 256, 64, 1, I8)}, {c(Q4K, A, A, 127, 2048, 64, 1, I8), c(Q4K, A, A, 1024, 2048, 64, 1, I8)}, "llmx_q4_k_tile8_gfx906", "assembled"},
        {Op::prompt_tile, 3, {c(Q4K, A, A, 1024, 5120, 4096, 1, I8), c(Q4K, A, A, 16, 2049, 4096, 1, I8), c(Q4K, A, A, 512, 2304, 4096, 1, I8), c(Q4K, A, A, 1024, 4096, 8192, 1, I8)}, {c(Q4K, A, A, 15, 5120, 4096, 1, I8), c(Q4K, A, A, 1025, 5120, 4096, 1, I8), c(Q4K, A, A, 1024, 5121, 4096, 1, I8), c(Q4K, A, A, 1024, 4096, 8193, 1, I8)}, "llmx_q4_k_tile8_gfx906", "assembled"},
        {Op::prompt_tile, 4, {c(Q4K, A, A, 512, 2048, 64, 1, I8, LT8), c(Q4K, A, A, 512, 2048, 2048, 1, I8, LT8)}, {c(Q4K, A, A, 15, 2048, 64, 1, I8, LT8), c(Q4K, A, A, 15, 2048, 1024, 1, I8, LT8), c(Q4K, A, A, 513, 2048, 64, 1, I8, LT8), c(Q4K, A, A, 512, 2049, 64, 1, I8, LT8), c(Q4K, A, A, 512, 2048, 64, 1, I8)}, "llmx_q4_kt_tile8_gfx906", "assembled"},
        {Op::prompt_tile, 5, {c(Q4K, A, A, 513, 2048, 1024, 1, I8, LT8), c(Q4K, A, A, 8191, 2048, 1024, 1, I8, LT8), c(Q4K, A, A, 513, 2048, 2048, 1, I8, LT8)}, {c(Q4K, A, A, 8192, 2048, 1024, 1, I8, LT8), c(Q4K, A, A, 513, 2048, 1023, 1, I8, LT8)}, "llmx_q4_kt_tile8_gfx906", "assembled"},
        {Op::prompt_tile, 6, {c(Q4K, A, A, 2048, 2048, 8192), c(Q4K, A, A, 16, 256, 64), c(Q4K, A, A, 1, 256, 64, 3)}, {c(Q4K, A, A, 2048, 2048, 8192, 1, I8), c(Q8, A, A, 2048, 2048, 8192)}, "llmx_q4_k_tile16_mat", ""},
        {Op::prompt_tile, 7, {c(Q8, A, A, 64, 256, 128, 1, I8, CQ8), c(Q8, A, A, 512, 2048, 2048, 2, I8, CQ8)}, {c(Q8, A, A, 63, 256, 128, 1, I8, CQ8), c(Q8, A, A, 64, 224, 128, 1, I8, CQ8), c(Q8, A, A, 64, 256, 127, 1, I8, CQ8), c(Q8, A, A, 64, 256, 128, 1, I8)}, "llmx_q8_0_tile8_gfx906", "assembled"},
        {Op::prompt_tile, 8, {c(Q8, A, A, 2048, 2048, 8192), c(Q8, A, A, 16, 32, 64), c(Q8, A, A, 1, 32, 64, 3)}, {c(Q8, A, A, 2048, 2048, 8192, 1, I8), c(Q4K, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_q8_0_tile16_mat", ""},
        {Op::prompt_tile, 9, {c(Q8, A, A, 2048, 4096, 12288), c(Q8, A, A, 16, 256, 64), c(Q8, A, A, 520, 4096, 1024)}, {c(Q8, A, A, 2048, 4096, 12288, 1, I8), c(Q4K, A, A, 2048, 4096, 12288)}, "llmx_q8_0_tile16_mma llmx_q8_0_tile16_mma_tall", ""},
        {Op::prompt_tile, 10, {c(Q4K, A, A, 2048, 4096, 12288), c(Q4K, A, A, 16, 256, 64), c(Q4K, A, A, 1, 256, 64, 3), c(Q4K, A, A, 520, 4096, 1000)}, {c(Q4K, A, A, 2048, 4096, 12288, 1, I8), c(Q8, A, A, 2048, 4096, 12288)}, "llmx_q4_k_tile16_mma", ""},
        {Op::prompt_tile, 11, {c((int)quant::GGML_TYPE_Q6_K, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_Q6_K, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_Q6_K, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_Q6_K, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_q6_k_tile16_mat", ""},
        {Op::prompt_tile, 12, {c(Q6K, A, A, 2048, 12288, 4096), c(Q6K, A, A, 16, 256, 64), c(Q6K, A, A, 520, 4096, 1024), c(Q6K, A, A, 16, 256, 96)}, {c(Q6K, A, A, 2048, 12288, 4096, 1, I8), c(Q4K, A, A, 2048, 4096, 12288, 1, I8)}, "llmx_q6_k_tile16_mma", ""},
        {Op::prompt_tile, 13, {c((int)quant::GGML_TYPE_Q5_K, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_Q5_K, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_Q5_K, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_Q5_K, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_q5_k_tile16_mat", ""},
        {Op::prompt_tile, 14, {c((int)quant::GGML_TYPE_Q4_0, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_Q4_0, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_Q4_0, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_Q4_0, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_q4_0_tile16_mat", ""},
        {Op::prompt_tile, 15, {c((int)quant::GGML_TYPE_Q4_1, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_Q4_1, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_Q4_1, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_Q4_1, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_q4_1_tile16_mat", ""},
        {Op::prompt_tile, 16, {c((int)quant::GGML_TYPE_Q5_0, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_Q5_0, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_Q5_0, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_Q5_0, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_q5_0_tile16_mat", ""},
        {Op::prompt_tile, 17, {c((int)quant::GGML_TYPE_Q5_1, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_Q5_1, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_Q5_1, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_Q5_1, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_q5_1_tile16_mat", ""},
        {Op::prompt_tile, 18, {c((int)quant::GGML_TYPE_IQ4_NL, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_IQ4_NL, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_IQ4_NL, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_IQ4_NL, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_iq4_nl_tile16_mat", ""},
        {Op::prompt_tile, 19, {c((int)quant::GGML_TYPE_Q3_K, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_Q3_K, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_Q3_K, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_Q3_K, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_q3_k_tile16_mat", ""},
        {Op::prompt_tile, 20, {c((int)quant::GGML_TYPE_Q2_K, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_Q2_K, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_Q2_K, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_Q2_K, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_q2_k_tile16_mat", ""},
        {Op::prompt_tile, 21, {c((int)quant::GGML_TYPE_IQ4_XS, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_IQ4_XS, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_IQ4_XS, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_IQ4_XS, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_iq4_xs_tile16_mat", ""},
        {Op::prompt_tile, 22, {c((int)quant::GGML_TYPE_IQ2_XXS, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_IQ2_XXS, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_IQ2_XXS, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_IQ2_XXS, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_iq2_xxs_tile16_mat", ""},
        {Op::prompt_tile, 23, {c((int)quant::GGML_TYPE_IQ2_XS, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_IQ2_XS, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_IQ2_XS, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_IQ2_XS, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_iq2_xs_tile16_mat", ""},
        {Op::prompt_tile, 24, {c((int)quant::GGML_TYPE_IQ3_S, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_IQ3_S, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_IQ3_S, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_IQ3_S, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_iq3_s_tile16_mat", ""},
        {Op::prompt_tile, 25, {c((int)quant::GGML_TYPE_IQ2_S, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_IQ2_S, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_IQ2_S, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_IQ2_S, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_iq2_s_tile16_mat", ""},
        {Op::prompt_tile, 26, {c((int)quant::GGML_TYPE_IQ3_XXS, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_IQ3_XXS, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_IQ3_XXS, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_IQ3_XXS, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_iq3_xxs_tile16_mat", ""},
        {Op::prompt_tile, 27, {c((int)quant::GGML_TYPE_IQ1_S, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_IQ1_S, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_IQ1_S, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_IQ1_S, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_iq1_s_tile16_mat", ""},
        {Op::prompt_tile, 28, {c((int)quant::GGML_TYPE_IQ1_M, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_IQ1_M, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_IQ1_M, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_IQ1_M, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_iq1_m_tile16_mat", ""},
        {Op::prompt_tile, 29, {c((int)quant::GGML_TYPE_Q1_0, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_Q1_0, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_Q1_0, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_Q1_0, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_q1_0_tile16_mat", ""},
        {Op::prompt_tile, 30, {c((int)quant::GGML_TYPE_Q2_0, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_Q2_0, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_Q2_0, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_Q2_0, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_q2_0_tile16_mat", ""},
        {Op::prompt_tile, 31, {c((int)quant::GGML_TYPE_NVFP4, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_NVFP4, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_NVFP4, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_NVFP4, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_nvfp4_tile16_mat", ""},
        {Op::prompt_tile, 32, {c((int)quant::GGML_TYPE_MXFP4, A, A, 2048, 2048, 8192), c((int)quant::GGML_TYPE_MXFP4, A, A, 16, 256, 64), c((int)quant::GGML_TYPE_MXFP4, A, A, 1, 256, 64, 3)}, {c((int)quant::GGML_TYPE_MXFP4, A, A, 2048, 2048, 8192, 1, I8)}, "llmx_mxfp4_tile16_mat", ""},
        {Op::repack, 0, {c(Q4K, A, A, 8, 1024, 1, 1, I8, LT8), c(Q4K, A, A, 8, 4096, 1, 1, I8, LT8)}, {c(Q4K, A, A, 8, 1024, 1, 1, 0, LT8), c(Q4K, A, A, 12, 1024, 1, 1, I8, LT8), c(Q4K, A, A, 8, 1536, 1, 1, I8, LT8)}, "", ""},
        {Op::repack, 1, {c(F32, A, A, 1, 2048, 1, 1, I8, CB), c(F32, A, A, 256, 2048, 1, 1, I8, CB)}, {c(F32, A, A, 2, 2048, 1, 1, I8, CB), c(F32, A, A, 1, 2047, 1, 1, I8, CB), c(F32, A, A, 1, 2048, 1, 1, 0, CB)}, "", ""},
        {Op::repack, 2, {c(Q8, A, A, 128, 256, 1, 1, I8, CQ8), c(Q8, A, A, 2048, 2048, 1, 1, I8, CQ8)}, {c(Q8, A, A, 64, 256, 1, 1, I8, CQ8), c(Q8, A, A, 192, 256, 1, 1, I8, CQ8), c(Q8, A, A, 128, 224, 1, 1, I8, CQ8), c(Q8, A, A, 128, 256, 1, 1, 0, CQ8)}, "", ""},
        {Op::moe_route, 0, {c(F32, F32, A, 1, 2048, 256, 1, 0, CB)}, {c(F32, F32, A, 1, 2048, 256)}, "", ""},
        {Op::moe_route, 1, {c(F32, F32, A, 1, 2048, 256)}, {c(F32, F32, A, 2, 2048, 256), c(F32, F32, A, 1, 2048, 255), c(BF16, F32, A, 1, 2048, 256)}, "", ""},
        {Op::moe_up, 0, {c(Q8, Q8, Q8, 1, 2048, 512, 1, I8)}, {c(Q8, Q8, Q8, 1, 2048, 512), c(Q8, Q8, Q8, 1, 4096, 512, 1, I8), c(Q8, Q8, Q4K, 1, 2048, 512, 1, I8)}, "", ""},
        {Op::moe_up, 1, {c(Q8, Q8, Q8, 1, 2560, 640, 10, I8, EX), c(Q8, Q8, Q8, 51, 2560, 640, 10, I8, EX)}, {c(Q8, Q8, Q8, 52, 2560, 640, 10, I8, EX), c(Q8, Q8, Q8, 1, 2560, 640, 10, I8)}, "llmx_exp80_up", "no-spill-gfx906-dot"},
        {Op::moe_down, 0, {c(Q4K, A, A, 1, 256, 2048, 8, I8 | TS)}, {c(Q4K, A, A, 1, 256, 2048, 9, I8 | TS), c(Q4K, A, A, 1, 512, 2048, 8, I8 | TS), c(Q4K, A, A, 1, 256, 2048, 8, I8), c(Q4K, A, A, 1, 256, 2016, 8, I8 | TS)}, "", ""},
        {Op::moe_down, 1, {c(Q6K, A, A, 1, 256, 2048, 8, I8 | TS)}, {c(Q6K, A, A, 1, 256, 2048, 9, I8 | TS), c(Q6K, A, A, 1, 256, 2048, 8, I8), c(Q6K, A, A, 1, 256, 2016, 8, I8 | TS)}, "", ""},
        {Op::moe_down, 2, {c(Q8, A, A, 1, 256, 2048, 8, I8), c(Q8, A, A, 1, 64, 2048, 1, I8)}, {c(Q8, A, A, 1, 256, 2048, 8, I8 | TS), c(Q8, A, A, 1, 256, 2048, 9, I8), c(Q8, A, A, 1, 257, 2048, 8, I8)}, "", ""},
        {Op::moe_down, 3, {c(Q8, A, A, 1, 640, 2560, 10, I8), c(Q8, A, A, 5, 640, 2560, 10, I8)}, {c(Q8, A, A, 1, 640, 2560, 10), c(Q8, A, A, 1, 640, 2560, 10, I8 | TS), c(Q8, A, A, 1, 640, 2560, 9, I8), c(Q8, A, A, 1, 608, 2560, 10, I8), c(Q8, A, A, 1, 640, 2559, 10, I8), c(Q4K, A, A, 1, 640, 2560, 10, I8)}, "llmx_moe_step_down_q8_0_640", "no-spill-gfx906-dot"},
        {Op::moe_down, 4, {c(Q8, Q8, A, 4, 640, 2560, 10, I8, DN)}, {c(Q8, Q8, A, 4, 640, 2560, 10, I8), c(Q8, Q8, A, 4, 640, 2560, 9, I8, DN)}, "llmx_exp20_down", "no-spill-gfx906-dot"},
        {Op::moe_grouped, 0, {c(Q8, Q8, F32, 2, 2048, 256, 1, I8), c(Q8, Q8, F32, 65, 2048, 256, 1, I8)}, {c(Q8, Q8, F32, 1, 2048, 256, 1, I8), c(Q8, Q8, F32, 2, 2048, 257, 1, I8), c(Q8, Q8, F32, 2, 2048, 256)}, "", ""},
        // The fused step: a Q8_0 step at one row and at the box's corners, and a Q4_K step with Q6_K downs and a Q4_K shared expert at two rows, at 64 experts.
        {Op::moe_step, 0, {c(Q8, Q8, Q8, 1, 2048, 512, 8, I8), c(Q4K, Q6K, Q4K, 2, 2048, 512, 8, I8), c(Q4K, Q6K, Q4K, 2, 2048, 512, 8), c(Q8, Q8, Q8, 1, 2560, 640, 10, I8), c(Q8, Q8, Q8, 1, 256, 64, 1, I8)},
         {c(Q8, Q8, Q8, 1, 2816, 512, 8, I8), c(Q8, Q8, Q8, 1, 2080, 512, 8, I8), c(Q8, Q8, Q8, 1, 2048, 672, 8, I8), c(Q8, Q8, Q8, 1, 2048, 528, 8, I8), c(Q8, Q8, Q8, 1, 2048, 512, 11, I8)}, "", ""},
        {Op::moe_step, 1, {c(MX, MX, Q8, 1, 5120, 1152, 6, I8), c(MX, MX, Q8, 1, 3072, 640, 1, I8)},
         {c(MX, MX, Q8, 2, 5120, 1152, 6, I8), c(MX, MX, Q8, 1, 5120, 1152, 6), c(MX, MX, Q8, 1, 5120, 1152, 7, I8), c(MX, MX, Q8, 1, 5120, 2432, 6, I8), c(MX, MX, Q8, 1, 5248, 1152, 6, I8), c(MX, MX, Q4K, 1, 5120, 1152, 6, I8), c(MX, Q4K, Q8, 1, 5120, 1152, 6, I8)},
         "", ""},
        {Op::attention_tile, 0, {c(A, A, A, 1, 128, 1), c(A, A, A, 1, 256, 1)}, {c(A, A, A, 1, 64, 1), c(A, A, A, 1, 512, 1)}, "", ""},
        {Op::attention_tile, 1, {c(A, A, A, 1, 256, 1)}, {c(A, A, A, 1, 128, 1), c(A, A, A, 1, 512, 1)}, "llmx_attention_tile256_gfx906", "assembled"},
        {Op::hyper_mix, 0, {c(Q8, A, A, 4, 2048, 256, 16, IJ | I8), c(Q8, A, A, 4, 1664, 192, 128, IJ | I8), c(Q8, A, A, 4, 2048, 256, 128, IJ | I8)}, {c(Q8, A, A, 4, 2048, 256, 15, IJ | I8), c(Q8, A, A, 4, 2048, 256, 129, IJ | I8), c(Q8, A, A, 4, 1696, 192, 16, IJ | I8), c(Q8, A, A, 4, 2048, 240, 16, IJ | I8), c(Q8, A, A, 5, 2048, 256, 16, IJ | I8), c(Q8, A, A, 4, 2048, 256, 16, IJ)}, "llmx_hc_wide_prep llmx_hc_wide_down llmx_hc_wide_up_mix", "no-spill"},
        {Op::hyper_mix, 1, {c(Q8, A, A, 4, 2048, 256, 2, IJ | I8), c(Q8, A, A, 4, 2048, 256, 15, IJ | I8)}, {c(Q8, A, A, 4, 2048, 256, 1, IJ | I8), c(Q8, A, A, 4, 2048, 257, 2, IJ | I8), c(Q8, A, A, 4, 2048, 256, 2, IJ)}, "llmx_hc_mix_q8c", "prefetch-stop no-vector-spill"},
        {Op::hyper_mix, 2, {c(Q8, A, A, 4, 2048, 256, 1, IJ | I8)}, {c(Q8, A, A, 4, 2048, 256, 1, I8), c(Q8, A, A, 4, 2048, 257, 1, IJ | I8), c(Q8, A, A, 4, 2049, 256, 1, IJ | I8), c(Q8, A, A, 4, 2048, 256, 1, IJ)}, "llmx_hc_mix_q8", "prefetch-stop no-spill"},
        {Op::hyper_mix, 3, {c(Q8, A, A, 4, 2048, 256, 1, I8), c(Q8, A, A, 2, 512, 64, 1, IJ | I8)}, {c(Q8, A, A, 4, 2048, 256, 2, I8), c(Q8, A, A, 4, 2048, 256, 1), c(Q4K, A, A, 4, 2048, 256, 1, I8)}, "", ""},
        {Op::hyper_mix, 4, {c(Q8, A, A, 4, 2048, 256, 2, I8), c(Q8, A, A, 4, 2048, 256, 8, I8), c(Q8, A, A, 2, 512, 64, 4, IJ | I8)}, {c(Q8, A, A, 4, 2048, 256, 9, I8), c(Q8, A, A, 4, 2048, 256, 2), c(Q4K, A, A, 4, 2048, 256, 2, I8)}, "", ""},
        {Op::hyper_mix, 5, {c(Q4K, A, A, 4, 2048, 256, 1, I8), c(Q4K, A, A, 4, 2048, 256, 1, IJ | I8)}, {c(Q4K, A, A, 4, 2048, 256, 2, I8), c(Q4K, A, A, 4, 2048, 256, 1)}, "", ""},
        {Op::hyper_mix, 6, {c(Q4K, A, A, 4, 2048, 256, 2, I8), c(Q4K, A, A, 4, 2048, 256, 8, IJ | I8)}, {c(Q4K, A, A, 4, 2048, 256, 9, I8), c(Q4K, A, A, 4, 2048, 256, 2)}, "", ""},
        {Op::hyper_join, 0, {c(Q8, A, A, 4, 2048, 256, 1, IJ | I8)}, {c(Q8, A, A, 4, 1824, 256, 1, IJ | I8), c(Q8, A, A, 4, 2048, 256, 2, IJ | I8), c(Q8, A, A, 4, 2048, 256, 1, IJ)}, "llmx_hc_join_q8", "prefetch-stop no-spill"},
        {Op::hyper_join, 1, {c(Q4K, A, A, 4, 2048, 256, 1, I8)}, {c(Q4K, A, A, 4, 2304, 256, 1, I8), c(Q4K, A, A, 4, 2048, 256, 2, I8), c(Q4K, A, A, 4, 2048, 256, 1), c(Q4K, A, A, 2, 2048, 256, 1, I8)}, "", ""},
        {Op::hyper_step, 0, {c(F32, A, A, 4, 5120, 24, 1)}, {c(F32, A, A, 4, 5120, 24, 2), c(F32, A, A, 4, 2560, 24, 1), c(F32, A, A, 2, 5120, 8, 1), c(BF16, A, A, 4, 5120, 24, 1)}, "llmx_hc_step", ""},
        // A select_kv call's columns are the views its rows are split over (plan_twins::select), a count the harness sets: the backend always asks with one column, and these rows have no columns box.
        {Op::select_kv, 0, {c(A, A, A, 16, 1028, 1, 1, FI), c(A, A, A, 16, 5120, 1, 1, FI | LG), c(A, A, A, 16, 1028, 1, 2, FI)}, {c(A, A, A, 16, 1028, 1), c(A, A, A, 16, 5120, 1, 1, LG), c(A, A, A, 16, 256, 1, 1, FI)}, "", ""},
        {Op::select_kv, 1, {c(A, A, A, 16, 5120, 1, 1, FI | LG), c(A, A, A, 16, 5120, 1, 2, FI | LG)}, {c(A, A, A, 16, 5120, 1)}, "", ""},
        {Op::index_scores, 0, {c(A, A, A, 1, 128, 1, 1, FP4 | FI)}, {c(A, A, A, 1, 64, 1, 1, FP4 | FI), c(A, A, A, 1, 128, 1, 1, FI), c(A, A, A, 1, 128, 1, 1, FP4)}, "", ""},
        {Op::index_scores, 1, {c(A, A, A, 1, 128, 1, 1, FI), c(A, A, A, 1, 64, 1, 1, FP4 | FI)}, {c(A, A, A, 1, 128, 1, 1, FP4 | FI), c(A, A, A, 1, 128, 1)}, "", ""},
        {Op::index_scores, 2, {c(A, A, A, 1, 128, 32, 1, FP4), c(A, A, A, 4, 128, 32, 1, FP4)}, {c(A, A, A, 1, 128, 32, 1, FP4 | FI), c(A, A, A, 1, 128, 16, 1, FP4), c(A, A, A, 1, 64, 32, 1, FP4), c(A, A, A, 1, 128, 32, 1)}, "", ""},
        {Op::dense_columns, 0, {c(Q8, A, A, 16, 1024, 256, 25), c(Q8, A, A, 16, 1024, 1024, 25), c(Q8, A, A, 16, 1024, 3072, 25), c(Q8, A, A, 16, 1024, 3072, 48)}, {c(Q8, A, A, 16, 1024, 1024, 16), c(Q8, A, A, 16, 1024, 1024, 24), c(Q4K, A, A, 16, 1024, 1024, 25)}, "", ""},
        {Op::dense_group, 0, {c(BF16, A, A, 1, 2048, 2048)}, {c(BF16, A, A, 2, 2048, 2048), c(F32, A, A, 1, 2048, 2048)}, "", ""},
        {Op::attention_lanes, 0, {c(A, A, A, 1, 1, 1)}, {}, "llmx_attention_rel_lanes_g3_wide llmx_attention_rel_lanes_g4_wide", "prefetch block-512"},
        {Op::prompt_stand_in, 0, {c(A, A, A, 1, 1, 1, 1, SR)}, {c(A, A, A, 1, 1, 1)}, "", ""},
        {Op::routed_rows, 0, {c(Q8, A, A, 8, 256, 2048), c(Q8, A, A, 32, 256, 2048), c(Q8, A, A, 72, 256, 2048), c(Q8, A, A, 120, 256, 2048)}, {c(Q8, A, A, 8, 224, 2048), c(Q8, A, A, 8, 288, 2048), c(Q8, A, A, 8, 256, 2047), c(Q8, A, A, 8, 256, 2049), c(Q4K, A, A, 8, 256, 2048), c(Q8, A, A, 8, 256, 2048, 1, I8), c(Q8, A, A, 8, 256, 2048, 1, CM)}, "llmx_q8_0_routed16_short", "no-spill-gfx906-dot"},
        {Op::kv_scores, 0, {c(A, A, A, 32, 128, 1), c(A, A, A, 32, 64, 1)}, {c(A, A, A, 31, 128, 1), c(A, A, A, 32, 129, 1)}, "", ""},
        {Op::attention_tile, 2, {c(A, A, A, 20, 128, 20, 1), c(A, A, A, 20, 128, 20, 3)}, {c(A, A, A, 20, 128, 20, 4), c(A, A, A, 20, 64, 20, 1), c(A, A, A, 20, 256, 20, 1)}, "", ""},
        {Op::attention_tile, 3, {c(A, A, A, 20, 128, 20, 6), c(A, A, A, 20, 128, 20, 3), c(A, A, A, 20, 128, 20, 1)}, {c(A, A, A, 20, 128, 20, 7), c(A, A, A, 20, 64, 20, 3), c(A, A, A, 20, 256, 20, 3)}, "", ""},
        {Op::attention_tile, 4, {c(A, A, A, 10, 128, 10, 13), c(A, A, A, 14, 128, 20, 200)}, {c(A, A, A, 15, 128, 20, 200), c(A, A, A, 10, 64, 10, 13), c(A, A, A, 10, 256, 10, 13)}, "", ""},
        {Op::attention_tile, 5, {c(A, A, A, 20, 128, 20, 12), c(A, A, A, 20, 128, 20, 7)}, {c(A, A, A, 20, 128, 20, 13), c(A, A, A, 20, 64, 20, 7), c(A, A, A, 20, 256, 20, 7)}, "", ""},
        {Op::attention_tile, 6, {c(A, A, A, 20, 128, 10, 13), c(A, A, A, 20, 128, 16, 200)}, {c(A, A, A, 20, 128, 17, 200), c(A, A, A, 20, 64, 10, 13), c(A, A, A, 20, 256, 10, 13)}, "", ""},
        {Op::attention_tile, 7, {c(A, A, A, 20, 128, 20, 13), c(A, A, A, 20, 128, 20, 200)}, {c(A, A, A, 20, 64, 20, 13), c(A, A, A, 20, 256, 20, 13)}, "", ""},
        {Op::attention_tile, 8, {c(A, A, A, 20, 256, 10, 1), c(A, A, A, 20, 256, 14, 200)}, {c(A, A, A, 20, 256, 15, 200), c(A, A, A, 20, 128, 10, 13), c(A, A, A, 20, 512, 10, 1)}, "", ""},
        {Op::attention_tile, 9, {c(A, A, A, 20, 256, 20, 1)}, {c(A, A, A, 20, 128, 20, 1), c(A, A, A, 20, 512, 20, 1)}, "", ""},
        {Op::sparse_rows, 0, {c(A, A, A, 8, 32, 128), c(A, A, A, 16, 8, 128)}, {c(A, A, A, 7, 32, 128), c(A, A, A, 8, 33, 128)}, "", ""},
        {Op::sparse_rows, 1, {c(A, A, A, 1, 64, 128, 32), c(A, A, A, 7, 64, 128, 32)}, {c(A, A, A, 8, 64, 128, 32), c(A, A, A, 1, 64, 128, 64)}, "", ""},
        {Op::sparse_rows, 2, {c(A, A, A, 2, 64, 128, 16)}, {c(A, A, A, 8, 64, 128, 16), c(A, A, A, 2, 64, 128, 2)}, "", ""},
        {Op::sparse_rows, 3, {c(A, A, A, 1, 64, 128, 8)}, {c(A, A, A, 1, 64, 128, 2), c(A, A, A, 8, 64, 128, 8)}, "", ""},
        {Op::sparse_rows, 4, {c(A, A, A, 1, 64, 128, 4)}, {c(A, A, A, 1, 64, 128, 2), c(A, A, A, 8, 64, 128, 4)}, "", ""},
        {Op::sparse_values, 0, {c(A, A, A, 6, 64, 128, 16, FI)}, {c(A, A, A, 6, 64, 128, 8, FI), c(A, A, A, 8, 64, 128, 16, FI)}, "", ""},
        {Op::sparse_values, 1, {c(A, A, A, 2, 64, 128, 16)}, {c(A, A, A, 2, 64, 128, 32), c(A, A, A, 8, 64, 128, 16)}, "", ""},
        {Op::sparse_values, 2, {c(A, A, A, 1, 64, 128, 8)}, {c(A, A, A, 1, 64, 128, 2), c(A, A, A, 8, 64, 128, 8)}, "", ""},
        {Op::sparse_values, 3, {c(A, A, A, 1, 64, 128, 4)}, {c(A, A, A, 1, 64, 128, 2), c(A, A, A, 8, 64, 128, 4)}, "", ""},
        {Op::sparse_vec, 0, {c(A, A, A, 128, 256, 256, 8, FI)}, {c(A, A, A, 128, 256, 257, 8, FI), c(A, A, A, 128, 256, 256, 8), c(A, A, A, 128, 128, 256, 8, FI)}, "", ""},
        {Op::sparse_vec, 1, {c(A, A, A, 32, 256, 256, 4, FI)}, {c(A, A, A, 32, 256, 257, 4, FI), c(A, A, A, 32, 256, 256, 4), c(A, A, A, 32, 256, 256, 8, FI)}, "", ""},
        {Op::sparse_vec, 2, {c(A, A, A, 16, 256, 256, 2, FI)}, {c(A, A, A, 16, 256, 257, 2, FI), c(A, A, A, 16, 256, 256, 2)}, "", ""},
        {Op::sparse_vec, 3, {c(A, A, A, 1, 256, 256, 1, FI)}, {c(A, A, A, 1, 256, 257, 1, FI), c(A, A, A, 1, 256, 256, 1), c(A, A, A, 1, 128, 256, 1, FI)}, "", ""},
        {Op::sparse_vec, 4, {c(A, A, A, 16, 128, 256, 4), c(A, A, A, 16, 256, 256, 4), c(A, A, A, 16, 128, 256, 4, FI)}, {c(A, A, A, 16, 128, 256, 2), c(A, A, A, 16, 64, 256, 4), c(A, A, A, 16, 256, 256, 4, FI)}, "", ""},
        {Op::rows_place, 3, {c(Q8, A, A, 1, 544, 7680, 1, MO), c(Q8, A, A, 1, 1024, 15360, 1, MO), c(Q8, A, A, 1, 1536, 7680, 1, MO), c(Q8, A, A, 1, 2080, 7680, 1, MO), c(Q8, A, A, 1, 2560, 7680, 1, MO)},
         {c(Q8, A, A, 1, 1568, 7680, 1, MO), c(Q8, A, A, 1, 2592, 7680, 1, MO), c(Q8, A, A, 1, 1024, 7680), c(Q8, A, A, 1, 512, 7680, 1, MO)}, "", ""},
        {Op::rows_half, 0, {c(Q8, A, A, 1, 1088, 256, 1, I8), c(Q8, A, A, 1, 3072, 256, 1, I8), c(Q8, A, A, 1, 4096, 256, 1, I8), c(Q8, A, A, 1, 5120, 256, 1, I8), c(Q8, A, A, 1, 6144, 256, 1, I8), c(Q8, A, A, 1, 7168, 256, 1, I8), c(Q8, A, A, 1, 8192, 4096, 1, I8 | TR | FS), c(Q8, A, A, 1, 9216, 256, 1, I8 | FS)},
         {c(Q8, A, A, 1, 1024, 256, 1, I8), c(Q8, A, A, 1, 9280, 256, 1, I8 | FS), c(Q8, A, A, 1, 4096, 256)}, "", ""},
        {Op::rows_half, 1, {c(Q8, A, A, 1, 576, 256, 1, I8), c(Q8, A, A, 1, 1024, 256, 1, I8), c(Q8, A, A, 1, 1536, 256, 1, I8), c(Q8, A, A, 1, 2048, 256, 1, I8), c(Q8, A, A, 1, 2560, 256, 1, I8)}, {c(Q8, A, A, 1, 512, 256, 1, I8), c(Q8, A, A, 1, 2624, 256, 1, I8)}, "", ""},
        {Op::rows_half, 2, {c(Q8, A, A, 1, 64, 256, 1, I8), c(Q8, A, A, 1, 512, 4096, 1, I8 | TR)}, {c(Q8, A, A, 1, 576, 256, 1, I8), c(Q8, A, A, 1, 512, 256)}, "", ""},
        {Op::rows_steps, 0, {c(Q8, A, A, 1, 64, 4096, 1, I8 | TR), c(Q8, A, A, 1, 512, 4096, 1, I8 | TR)}, {c(Q8, A, A, 1, 1024, 4096, 1, I8 | TR), c(Q8, A, A, 1, 512, 2048, 1, I8)}, "", ""},
        {Op::rows_steps, 1, {c(Q8, A, A, 1, 1024, 4096, 1, I8 | TR)}, {c(Q8, A, A, 1, 2048, 4096, 1, I8 | TR), c(Q8, A, A, 1, 1024, 2048, 1, I8)}, "", ""},
        {Op::rows_steps, 2, {c(Q8, A, A, 1, 9280, 4096, 1, I8 | TR | FS), c(Q8, A, A, 1, 10240, 4096, 1, I8 | TR | FS)}, {c(Q8, A, A, 1, 10240, 4096, 1, I8 | TR), c(Q8, A, A, 1, 10240, 2048, 1, I8 | FS)}, "", ""},
        {Op::rows_steps, 3, {c(Q8, A, A, 1, 4096, 4096, 1, I8 | TR)}, {c(Q8, A, A, 1, 4096, 2048, 1, I8), c(Q8, A, A, 1, 4096, 4096, 1, TR)}, "", ""},
        {Op::rows_steps, 4, {c(Q8, A, A, 1, 512, 256, 1, I8)}, {c(Q8, A, A, 1, 1024, 256, 1, I8), c(Q8, A, A, 1, 512, 256)}, "", ""},
        {Op::rows_steps, 5, {c(Q8, A, A, 1, 1024, 256, 1, I8), c(Q8, A, A, 1, 1024, 2048, 1, I8)}, {c(Q8, A, A, 1, 2048, 256, 1, I8), c(Q8, A, A, 1, 1024, 4096, 1, I8 | TR)}, "", ""},
        {Op::rows_place, 4, {c(MX, A, A, 1, 512, 4096, 1, I8), c(MX, A, A, 1, 2048, 4096, 1, I8), c(MX, A, A, 1, 8192, 4096, 1, I8)},
         {c(MX, A, A, 1, 384, 4096, 1, I8), c(MX, A, A, 1, 576, 4096, 1, I8), c(MX, A, A, 1, 8320, 4096, 1, I8), c(MX, A, A, 1, 2048, 4096)}, "", ""},
        {Op::routed_rows, 1, {c(MX, A, A, 8, 512, 512, 1, I8), c(MX, A, A, 8, 2048, 512, 1, I8)}, {c(MX, A, A, 8, 576, 512, 1, I8), c(MX, A, A, 8, 8320, 512, 1, I8), c(MX, A, A, 8, 2048, 512)}, "", ""},
        {Op::rows_columns, 0, {c(Q8, A, A, 1, 1024, 256, 9, I8), c(Q8, A, A, 1, 1024, 256, 12, I8), c(Q8, A, A, 1, 1024, 256, 13, I8), c(Q8, A, A, 1, 1024, 256, 14, I8), c(Q8, A, A, 1, 1024, 16384, 15, I8 | FR)},
         {c(Q8, A, A, 1, 1024, 256, 8, I8), c(Q8, A, A, 1, 1024, 256, 16, I8), c(Q8, A, A, 1, 1056, 256, 9, I8), c(Q8, A, A, 1, 1024, 256, 9)}, "", ""},
        {Op::rows_columns, 1, {c(Q8, A, A, 1, 2560, 16384, 5, I8 | FR), c(Q8, A, A, 1, 6144, 2560, 5, I8 | FR)}, {c(Q8, A, A, 1, 2560, 16384, 3, I8 | FR), c(Q8, A, A, 1, 2560, 16384, 4, I8 | FR), c(Q8, A, A, 1, 2560, 16384, 6, I8 | FR), c(Q8, A, A, 1, 2496, 16384, 5, I8 | FR), c(Q8, A, A, 1, 2624, 16384, 5, I8 | FR), c(Q8, A, A, 1, 2560, 16384, 5, FR), c(Q8, A, A, 1, 2560, 16384, 5, I8), c(Q8, A, A, 1, 6080, 2560, 5, I8 | FR), c(Q8, A, A, 1, 6208, 2560, 5, I8 | FR), c(Q8, A, A, 1, 6144, 2559, 5, I8 | FR), c(Q8, A, A, 1, 6144, 2561, 5, I8 | FR)}, "llmx_q8_0_half8_5_r4", "no-spill-gfx906-dot"},
        {Op::rows_columns, 2, {c(Q8, A, A, 1, 1024, 16384, 2, I8 | FR), c(Q8, A, A, 1, 1024, 16384, 4, I8 | FR), c(Q8, A, A, 1, 1024, 16384, 8, I8 | FR), c(Q8, A, A, 1, 1024, 16384, 16, I8 | FR)},
         {c(Q8, A, A, 1, 1024, 16384, 1, I8 | FR), c(Q8, A, A, 1, 1024, 16384, 4, I8), c(Q8, A, A, 1, 1056, 16384, 16, I8 | FR)}, "", ""},
        {Op::rows_columns, 3, {c(Q8, A, A, 1, 1056, 16384, 2, I8 | FR), c(Q8, A, A, 1, 1056, 16384, 4, I8 | FR), c(Q8, A, A, 1, 1056, 16384, 8, I8 | FR)},
         {c(Q8, A, A, 1, 1056, 16384, 9, I8 | FR), c(Q8, A, A, 1, 1056, 16384, 4, I8), c(Q8, A, A, 1, 1024, 16384, 2, I8 | FR)}, "", ""},
        {Op::rows_columns, 4, {c(Q8, A, A, 1, 1024, 16384, 2, FR), c(Q8, A, A, 1, 1024, 16384, 4, FR), c(Q8, A, A, 1, 1056, 16384, 8, FR)}, {c(Q8, A, A, 1, 1024, 16384, 9, FR), c(Q8, A, A, 1, 1024, 16384, 4), c(Q4K, A, A, 1, 1024, 16384, 4, FR)}, "llmx_q8_0_rows16_2_r4 llmx_q8_0_rows16_4_r4 llmx_q8_0_rows16_8_r4", "no-spill-gfx906-dot"},
        {Op::rows_columns, 5, {c(Q8, A, A, 1, 1024, 16384, 9, FR), c(Q8, A, A, 1, 1024, 16384, 16, FR)},
         {c(Q8, A, A, 1, 1024, 16384, 8, FR), c(Q8, A, A, 1, 1024, 16384, 17, FR), c(Q8, A, A, 1, 1024, 16384, 9), c(Q8, A, A, 1, 1024, 16384, 9, FR | I8)}, "", ""},
        {Op::rows_columns, 6, {c(Q4K, A, A, 1, 768, 2048, 3), c(Q4K, A, A, 1, 768, 2048, 8), c(Q4K, A, A, 1, 4096, 2048, 4), c(Q4K, A, A, 1, 2048, 4096, 5),
                               c(Q4K, A, A, 1, 4864, 4096, 7), c(Q4K, A, A, 1, 5120, 2048, 4), c(Q4K, A, A, 1, 5120, 2048, 6), c(Q4K, A, A, 1, 5120, 2048, 8)},
         {c(Q4K, A, A, 1, 2048, 2047, 4), c(Q4K, A, A, 1, 2048, 4096, 2), c(Q4K, A, A, 1, 2048, 4096, 9), c(Q4K, A, A, 1, 512, 4096, 4), c(Q4K, A, A, 1, 5376, 4096, 4), c(Q4K, A, A, 1, 2048, 4096, 4, I8)}, "llmx_q4_k_columns16_4 llmx_q4_k_columns16_8", "no-spill-gfx906-columns"},
        {Op::rows_columns, 7, {c(Q6K, A, A, 1, 768, 512, 3), c(Q6K, A, A, 1, 768, 512, 8), c(Q6K, A, A, 1, 2048, 512, 4), c(Q6K, A, A, 1, 2048, 512, 5),
                               c(Q6K, A, A, 1, 4864, 512, 7), c(Q6K, A, A, 1, 5120, 512, 4), c(Q6K, A, A, 1, 5120, 512, 6), c(Q6K, A, A, 1, 5120, 512, 8)},
         {c(Q6K, A, A, 1, 2048, 511, 4), c(Q6K, A, A, 1, 2048, 512, 2), c(Q6K, A, A, 1, 2048, 512, 9), c(Q6K, A, A, 1, 512, 512, 4), c(Q6K, A, A, 1, 5376, 512, 4), c(Q6K, A, A, 1, 2048, 512, 4, I8)}, "llmx_q6_k_columns16_4 llmx_q6_k_columns16_8", "no-spill-gfx906-columns"},
        {Op::exact_columns, 0, {c(F32, A, A, 2, 2560, 512, 1, CU), c(F32, A, A, 4, 2560, 512, 1, CU), c(F32, A, A, 33, 2560, 512, 1, CU)},
         {c(F32, A, A, 1, 2560, 512, 1, CU), c(F32, A, A, 2, 2560, 512), c(F32, A, A, 2, 1ull << 31, 512, 1, CU), c(Q8, A, A, 2, 2560, 512, 1, CU)}, "", ""},
        {Op::exact_columns, 1, {c(BF16, A, A, 2, 2560, 512, 1, CU), c(BF16, A, A, 4, 2560, 512, 1, CU), c(BF16, A, A, 33, 2560, 512, 1, CU)},
         {c(BF16, A, A, 1, 2560, 512, 1, CU), c(BF16, A, A, 2, 2560, 512), c(BF16, A, A, 2, 1ull << 31, 512, 1, CU), c(Q8, A, A, 2, 2560, 512, 1, CU)}, "", ""},
        {Op::exact_columns, 2, {c(F16, A, A, 2, 2560, 512, 1, CU), c(F16, A, A, 4, 2560, 512, 1, CU), c(F16, A, A, 33, 2560, 512, 1, CU)},
         {c(F16, A, A, 1, 2560, 512, 1, CU), c(F16, A, A, 2, 2560, 512), c(F16, A, A, 2, 1ull << 31, 512, 1, CU), c(Q8, A, A, 2, 2560, 512, 1, CU)}, "", ""},
        {Op::exact_columns, 3, {c(F8, A, A, 2, 2560, 512, 1, CU), c(F8, A, A, 4, 2560, 512, 1, CU), c(F8, A, A, 33, 2560, 512, 1, CU)},
         {c(F8, A, A, 1, 2560, 512, 1, CU), c(F8, A, A, 2, 2560, 512), c(F8, A, A, 2, 1ull << 31, 512, 1, CU), c(Q8, A, A, 2, 2560, 512, 1, CU)}, "", ""},
        {Op::dense_group, 1, {c(F32, A, A, 2, 2560, 512, 1, CU), c(F32, A, A, 4, 2560, 512, 1, CU), c(F32, A, A, 33, 2560, 512, 1, CU)},
         {c(F32, A, A, 1, 2560, 512, 1, CU), c(F32, A, A, 2, 2560, 512), c(F32, A, A, 2, 1ull << 31, 512, 1, CU), c(F8, A, A, 2, 2560, 512, 1, CU), c(F32, A, A, 4, 2560, 512, 4, CU)}, "", ""},
        {Op::dense_group, 2, {c(BF16, A, A, 2, 2560, 512, 1, CU), c(BF16, A, A, 4, 2560, 512, 1, CU), c(BF16, A, A, 33, 2560, 512, 1, CU)},
         {c(BF16, A, A, 1, 2560, 512, 1, CU), c(BF16, A, A, 2, 2560, 512), c(BF16, A, A, 2, 1ull << 31, 512, 1, CU), c(F8, A, A, 2, 2560, 512, 1, CU)}, "", ""},
        {Op::dense_group, 3, {c(F16, A, A, 2, 2560, 512, 1, CU), c(F16, A, A, 4, 2560, 512, 1, CU), c(F16, A, A, 33, 2560, 512, 1, CU)},
         {c(F16, A, A, 1, 2560, 512, 1, CU), c(F16, A, A, 2, 2560, 512), c(F16, A, A, 2, 1ull << 31, 512, 1, CU), c(F8, A, A, 2, 2560, 512, 1, CU)}, "", ""},
        {Op::dense_group, 4, {c(F32, A, A, 1, 2048, 512, 2), c(F32, A, A, 1, 2048, 512, 6), c(F32, A, A, 8, 2560, 512, 4, CU)},
         {c(F32, A, A, 1, 2048, 512, 1), c(F32, A, A, 1, 2048, 512, 7), c(F32, A, A, 9, 2048, 512, 2), c(F32, A, A, 4, 2560, 512, 2, CU), c(BF16, A, A, 1, 2048, 512, 2)}, "", ""},
        {Op::routed_tile, 0, {c(Q4K, A, A, 4096, 2048, 512, 2), c(Q4K, A, A, 520, 512, 2048), c(Q4K, A, A, 1024, 256, 64, 2), c(Q4K, A, A, 256, 256, 64)}, {c(Q4K, A, A, 4096, 2048, 512, 2, I8), c(Q8, A, A, 4096, 2048, 512, 2)}, "llmx_q4_k_routed_tile16_mat", ""},
        {Op::routed_rows, 2, {c(Q8, A, A, 8, 1024, 1024, 1, MO), c(Q8, A, A, 8, 1536, 1024, 1, MO), c(Q8, A, A, 8, 2560, 1024, 1, MO)},
         {c(Q8, A, A, 8, 1600, 1024, 1, MO), c(Q8, A, A, 8, 1024, 1024), c(Q8, A, A, 8, 1024, 1024, 1, MO | I8), c(Q8, A, A, 8, 1024, 1024, 1, MO | CM)}, "", ""},
        {Op::routed_rows, 3, {c(Q8, A, A, 8, 64, 512, 1, I8 | SH), c(Q8, A, A, 8, 512, 512, 1, I8 | SH)},
         {c(Q8, A, A, 8, 512, 512, 1, I8), c(Q8, A, A, 8, 544, 512, 1, I8 | SH), c(Q8, A, A, 8, 512, 512, 1, SH), c(Q8, A, A, 8, 512, 512, 1, I8 | SH | CM)}, "", ""},
        {Op::routed_rows, 4, {c(Q8, A, A, 8, 1024, 1024, 1, MO | CM), c(Q8, A, A, 8, 1536, 1024, 1, MO | CM), c(Q8, A, A, 8, 2560, 1024, 1, MO | CM)},
         {c(Q8, A, A, 8, 1600, 1024, 1, MO | CM), c(Q8, A, A, 8, 1024, 1024, 1, CM), c(Q8, A, A, 8, 1024, 1024, 1, MO | CM | CS)}, "", ""},
        {Op::routed_rows, 5, {c(Q8, A, A, 8, 64, 512, 1, I8 | CM | SH), c(Q8, A, A, 8, 1024, 512, 1, I8 | CM | SH)},
         {c(Q8, A, A, 8, 1088, 512, 1, I8 | CM | SH), c(Q8, A, A, 8, 1056, 512, 1, I8 | CM | SH), c(Q8, A, A, 8, 1024, 512, 1, I8 | CM | CS | SH), c(Q8, A, A, 8, 1024, 512, 1, CM | SH)}, "", ""},
        {Op::routed_rows, 6, {c(Q8, A, A, 8, 1024, 2304, 1, MO | CM | CS), c(Q8, A, A, 8, 1536, 2304, 1, MO | CM | CS), c(Q8, A, A, 8, 2560, 2304, 1, MO | CM | CS)},
         {c(Q8, A, A, 8, 1600, 2304, 1, MO | CM | CS), c(Q8, A, A, 8, 1024, 2304, 1, CM | CS), c(Q8, A, A, 8, 1024, 2304, 1, MO | CS)}, "", ""},
        {Op::routed_rows, 7, {c(Q8, A, A, 8, 512, 2304, 1, I8 | CM | CS | SH), c(Q8, A, A, 8, 1024, 2304, 1, I8 | CM | CS | SH)},
         {c(Q8, A, A, 8, 1088, 2304, 1, I8 | CM | CS | SH), c(Q8, A, A, 8, 1056, 2304, 1, I8 | CM | CS | SH), c(Q8, A, A, 8, 1024, 2304, 1, I8 | CS | SH)}, "", ""},
        {Op::routed_rows, 8, {c(Q8, Q8, A, 6, 2048, 512, 2)},
         {c(Q8, Q8, A, 6, 2016, 512, 2), c(Q8, Q8, A, 6, 2048, 511, 2), c(Q8, Q8, A, 6, 2048, 512, 1), c(Q8, Q8, A, 6, 2048, 512, 2, I8), c(Q8, Q8, A, 6, 2048, 512, 2, CM)}, "", ""},
        {Op::conv_rows, 0, {c(Q8, A, A, 1, 256, 128), c(Q8, A, A, 1, 288, 128, 1, I8)}, {c(Q4K, A, A, 1, 256, 128), c(Q8, A, A, 1, 256, 128, 2)}, "", ""},
        {Op::routed_glu, 0, {c(Q8, Q8, A, 8, 1280, 2304, 1, I8), c(Q8, Q8, A, 8, 2304, 2304, 1, I8), c(Q8, Q8, A, 8, 3072, 2304, 1, I8)},
         {c(Q8, Q8, A, 8, 3136, 2304, 1, I8), c(Q8, Q8, A, 8, 1312, 2304, 1, I8), c(Q8, Q4K, A, 8, 1280, 2304, 1, I8)}, "", ""},
        {Op::routed_glu, 1, {c(Q8, Q8, A, 8, 1280, 2304, 1, MO), c(Q8, Q8, A, 8, 2304, 2304, 1, MO)},
         {c(Q8, Q8, A, 8, 1024, 2304, 1, MO), c(Q8, Q8, A, 8, 1600, 2304, 1, MO), c(Q8, Q8, A, 8, 1280, 2304), c(Q8, Q4K, A, 8, 1280, 2304, 1, MO)}, "", ""},
        {Op::route_step, 0, {c(F32, A, A, 1, 2048, 256, 8), c(F32, A, A, 1, 1024, 512, 10)}, {c(F32, A, A, 2, 2048, 256, 8), c(F32, A, A, 1, 2048, 513, 8), c(F32, A, A, 1, 2048, 256, 0), c(Q8, A, A, 1, 2048, 256, 8)}, "", ""},
        {Op::route_step, 1, {c(BF16, A, A, 1, 2048, 256, 8), c(BF16, A, A, 1, 1024, 512, 10)}, {c(BF16, A, A, 2, 2048, 256, 8), c(BF16, A, A, 1, 2048, 513, 8), c(BF16, A, A, 1, 2048, 256, 257)}, "", ""},
        {Op::route_step, 2, {c(F32, A, A, 1, 3072, 512, 10, 0, CB), c(F32, A, A, 1, 1024, 257, 8, 0, CB)}, {c(F32, A, A, 2, 3072, 512, 10, 0, CB), c(F32, A, A, 1, 3072, 513, 10, 0, CB), c(BF16, A, A, 1, 3072, 512, 10, 0, CB)}, "", ""},
        {Op::route_step, 3, {c(F32, A, A, 1, 2048, 256, 8, SM), c(F32, A, A, 1, 1024, 512, 32, SM)}, {c(F32, A, A, 2, 2048, 256, 8, SM), c(F32, A, A, 1, 2048, 257, 8, SM), c(F32, A, A, 1, 2048, 576, 8, SM), c(F32, A, A, 1, 2048, 256, 33, SM)}, "", ""},
        {Op::route_step, 4, {c(BF16, A, A, 1, 2048, 256, 8, SM), c(BF16, A, A, 1, 1024, 64, 1, SM)}, {c(BF16, A, A, 2, 2048, 256, 8, SM), c(BF16, A, A, 1, 2048, 257, 8, SM), c(BF16, A, A, 1, 2048, 256, 33, SM)}, "", ""},
        {Op::expert_slots, 0, {c(Q8, A, A, 1, 2560, 320, 10, I8 | SC), c(Q8, A, A, 3, 2560, 320, 10, I8 | SC), c(Q4K, A, A, 1, 2048, 512, 8, SC)}, {c(Q8, A, A, 1, 2560, 320, 10, I8)}, "", ""},
        {Op::norm_rows, 0, {c(A, A, A, 1, 2048, 1, 1, FI), c(A, A, A, 1, 8192, 1, 1, FI | I8)}, {c(A, A, A, 1, 2048, 1), c(A, A, A, 1, 8224, 1, 1, FI)}, "", ""},
        {Op::clip_rows, 0, {c(A, A, A, 1, 128, 24, 1, FI), c(A, A, A, 1, 32, 8, 1, FI)}, {c(A, A, A, 1, 256, 24, 1, FI), c(A, A, A, 1, 128, 24)}, "", ""},
        {Op::query_mix_rows, 0, {c(A, A, A, 1, 2304, 1, 1, FI), c(A, A, A, 1, 256, 2, 1, FI), c(A, A, A, 1, 1024, 3, 1, FI), c(A, A, A, 1, 2304, 4, 1, FI), c(A, A, A, 1, 64, 5, 1, FI)},
         {c(A, A, A, 1, 2304, 6, 1, FI), c(A, A, A, 1, 2336, 3, 1, FI), c(A, A, A, 1, 2304, 3)}, "", ""},
        {Op::query_mix_few, 0, {c(A, A, A, 1, 2304, 4), c(A, A, A, 1, 64, 1)}, {c(A, A, A, 1, 2304, 5)}, "", ""},
        {Op::delta_rule, 0, {c(A, A, A, 1, 128, 1), c(A, A, A, 2, 128, 8)}, {c(A, A, A, 1, 128, 9)}, "", ""},
        {Op::delta_step, 0, {c(A, A, A, 32, 128, 128), c(A, A, A, 1024, 128, 128)}, {c(A, A, A, 2049, 128, 128), c(A, A, A, 32, 64, 128), c(A, A, A, 32, 128, 64), c(A, A, A, 32, 128, 128, 2), c(A, A, A, 32, 128, 128, 1, PU)}, "", ""},
        {Op::delta_step, 1, {c(A, A, A, 1, 128, 128, 2, FI), c(A, A, A, 1, 128, 64, 8, FI)}, {c(A, A, A, 1, 128, 128, 2), c(A, A, A, 1, 128, 80, 2, FI), c(A, A, A, 1, 128, 32, 2, FI), c(A, A, A, 1, 128, 128, 9, FI)}, "", ""},
        {Op::delta_step, 2, {c(A, A, A, 64, 128, 128, 1, PU), c(A, A, A, 1024, 128, 128, 1, PU)}, {c(A, A, A, 2049, 128, 128, 1, PU), c(A, A, A, 64, 64, 128, 1, PU), c(A, A, A, 64, 128, 128), c(A, A, A, 64, 128, 128, 2, PU)}, "", ""},
        {Op::moe_combine, 0, {c(A, A, A, 8, 1, 2048), c(A, A, A, 2, 1, 4)}, {c(A, A, A, 8, 1, 2046), c(A, A, A, 2, 1, 6)}, "", ""},
        {Op::route_rows, 0, {c(A, A, A, 1, 1, 256, 8), c(A, A, A, 37, 1, 64, 1), c(A, A, A, 4, 1, 512, 32)}, {c(A, A, A, 1, 1, 257, 8), c(A, A, A, 1, 1, 576, 8), c(A, A, A, 1, 1, 256, 33), c(A, A, A, 1, 1, 32, 1)}, "llmx_moe_route_keys", ""},
        {Op::hyper_entry, 0, {c(Q8, A, A, 4, 2560, 320, 1, I8), c(Q8, A, A, 4, 1280, 256, 1, IJ | I8)}, {c(Q8, A, A, 4, 2560, 320, 2, I8), c(Q8, A, A, 4, 2560, 320, 1), c(Q4K, A, A, 4, 2560, 320, 1, I8)}, "", ""},
        {Op::hyper_entry, 1, {c(Q8, A, A, 4, 2560, 320, 2, I8), c(Q8, A, A, 4, 1280, 256, 8, IJ | I8)}, {c(Q8, A, A, 4, 2560, 320, 9, I8), c(Q8, A, A, 4, 2560, 320, 1, I8), c(Q8, A, A, 4, 2560, 320, 2)}, "", ""},
        {Op::gate_mix, 0, {c(F32, A, A, 1, 256, 64), c(F32, A, A, 3, 1280, 64)}, {c(F32, A, A, 4, 256, 64), c(F32, A, A, 1, 256, 64, 2), c(F32, A, A, 1, 256, 32), c(Q8, A, A, 1, 256, 64)}, "", ""},
        {Op::query_norm, 0, {c(A, A, A, 1, 2304, 1, 3), c(A, A, A, 1, 256, 6, 1), c(A, A, A, 2, 2304, 3, 3)}, {c(A, A, A, 1, 2336, 3, 3), c(A, A, A, 1, 2304, 7, 3)}, "", ""},
        {Op::normed_product, 0, {c(F32, A, A, 1, 4608, 64, 1), c(F32, A, A, 8, 4608, 64, 3), c(F32, A, A, 2, 512, 40, 2)}, {c(F32, A, A, 9, 4608, 64, 1), c(F32, A, A, 1, 8704, 64, 1), c(Q8, A, A, 1, 4608, 64, 1), c(F32, A, A, 1, 4608, 64, 4)}, "", ""},
        {Op::rope_kv, 0, {c(A, A, A, 1, 128, 10), c(A, A, A, 7, 128, 40), c(A, A, A, 3, 256, 6)}, {c(A, A, A, 1, 512, 10)}, "", ""},
        {Op::rope_kv_aux, 0, {c(A, A, A, 1, 256, 128, 128), c(A, A, A, 3, 256, 0, 0), c(A, A, A, 2, 128, 64, 0)}, {c(A, A, A, 1, 512, 128, 128), c(A, A, A, 1, 256, 512, 0), c(A, A, A, 1, 256, 128, 512)}, "", ""},
        {Op::conv_ring, 0, {c(A, A, A, 1, 1024, 0, 1, WS), c(A, A, A, 2, 1032, 0, 1, WS)}, {c(A, A, A, 1, 1024, 2, 1, WS), c(A, A, A, 1, 1024, 0)}, "", "", "backend-rocm conv_sums"},
        {Op::conv_ring, 1, {c(A, A, A, 1, 1024, 2), c(A, A, A, 1, 2048, 4)}, {c(A, A, A, 2, 1024, 2), c(A, A, A, 1, 1024, 2, 2)}, "", ""},
        {Op::conv_ring, 2, {c(A, A, A, 128, 256, 0), c(A, A, A, 300, 1024, 0, 2), c(A, A, A, 513, 96, 0)}, {c(A, A, A, 127, 256, 0), c(A, A, A, 128, 256, 0, 1, WS)}, "", ""},
        {Op::group_sum, 0, {c(A, A, A, 32, 4096, 0, 2), c(A, A, A, 512, 5120, 0, 4)}, {c(A, A, A, 32, 4096, 0, 1), c(A, A, A, 512, 5120, 0, 1)}, "", "", "backend-rocm striped_sums"},
        {Op::tile_mix, 0, {c(F32, A, A, 64, 64, 2048, 3), c(F32, A, A, 16, 32, 256, 1), c(F32, A, A, 300, 64, 1024, 1)}, {c(F32, A, A, 64, 16, 2048, 3), c(Q8, A, A, 64, 64, 2048, 3), c(F32, A, A, 64, 64, 2048, 0)}, "", ""},
        {Op::rows_pair, 0, {c(Q8, A, A, 1, 1088, 256, 2, I8), c(Q8, A, A, 1, 3072, 256, 2, I8), c(Q8, A, A, 1, 4096, 256, 2, I8), c(Q8, A, A, 1, 5120, 256, 2, I8), c(Q8, A, A, 1, 6144, 256, 2, I8), c(Q8, A, A, 1, 7168, 256, 2, I8), c(Q8, A, A, 1, 8192, 256, 2, I8), c(Q8, A, A, 1, 9216, 256, 2, I8)},
         {c(Q8, A, A, 1, 1024, 256, 2, I8), c(Q8, A, A, 1, 9280, 256, 2, I8), c(Q8, A, A, 1, 1056, 256, 2, I8), c(Q8, A, A, 1, 2048, 640, 5, I8)}, "", ""},
        {Op::rows_pair, 1, {c(Q8, A, A, 1, 576, 256, 2, I8), c(Q8, A, A, 1, 1536, 256, 2, I8), c(Q8, A, A, 1, 2048, 256, 2, I8), c(Q8, A, A, 1, 2560, 256, 2, I8)}, {c(Q8, A, A, 1, 512, 256, 2, I8), c(Q8, A, A, 1, 608, 256, 2, I8)}, "", ""},
        {Op::rows_pair, 2, {c(Q8, A, A, 1, 1088, 640, 3, I8), c(Q8, A, A, 1, 3072, 640, 4, I8), c(Q8, A, A, 1, 4096, 640, 3, I8), c(Q8, A, A, 1, 5120, 640, 4, I8), c(Q8, A, A, 1, 6144, 640, 3, I8), c(Q8, A, A, 1, 7168, 640, 4, I8), c(Q8, A, A, 1, 8192, 640, 3, I8), c(Q8, A, A, 1, 9216, 640, 4, I8)},
         {c(Q8, A, A, 1, 1024, 640, 3, I8), c(Q8, A, A, 1, 9280, 640, 4, I8), c(Q8, A, A, 1, 2048, 640, 3)}, "", ""},
        {Op::rows_pair, 3, {c(Q8, A, A, 1, 576, 640, 3, I8), c(Q8, A, A, 1, 1536, 640, 4, I8), c(Q8, A, A, 1, 2048, 640, 3, I8), c(Q8, A, A, 1, 2560, 640, 4, I8)}, {c(Q8, A, A, 1, 512, 640, 3, I8), c(Q8, A, A, 1, 608, 640, 4, I8)}, "", ""},
        {Op::rows_pair, 4, {c(Q8, A, A, 1, 2048, 256, 2), c(Q8, A, A, 1, 544, 7680, 2), c(Q8, A, A, 1, 1536, 7680, 2), c(Q8, A, A, 1, 2560, 7680, 2)}, {c(Q8, A, A, 1, 2048, 256, 3), c(Q8, A, A, 1, 2048, 640, 4)}, "", ""},
        {Op::rows_pair, 5, {c(Q8, A, A, 1, 2048, 256, 2), c(Q8, A, A, 1, 544, 7680, 2), c(Q8, A, A, 1, 1536, 7680, 2), c(Q8, A, A, 1, 2560, 7680, 2)}, {c(Q8, A, A, 1, 2048, 256, 3), c(Q8, A, A, 1, 2048, 640, 4)}, "", ""},
        // BF16 decode columns, outputs for 60 compute units, which plan_twins scales to the device's.
        {Op::bf16_columns, 0, {c(BF16, A, A, 1, 2048, 3840, 1, HW), c(BF16, A, A, 8, 2048, 3840, 2, HW)}, {c(BF16, A, A, 9, 2048, 3840, 1, HW), c(BF16, A, A, 1, 2048, 3840)}, "", ""},
        {Op::bf16_columns, 1, {c(BF16, A, A, 1, 2048, 1024), c(BF16, A, A, 8, 2048, 1536, 3)}, {c(BF16, A, A, 9, 2048, 1024), c(F16, A, A, 1, 2048, 1024)}, "", ""},
        {Op::bf16_columns, 2, {c(BF16, A, A, 9, 2048, 512, 1, WT), c(BF16, A, A, 16, 2048, 3840, 2, WT)}, {c(BF16, A, A, 17, 2048, 512, 1, WT), c(BF16, A, A, 16, 2048, 1920)}, "", ""},
        {Op::bf16_columns, 3, {c(BF16, A, A, 17, 2048, 512, 1, WT), c(BF16, A, A, 32, 2048, 512, 1, WT)}, {c(BF16, A, A, 33, 2048, 512, 1, WT), c(BF16, A, A, 32, 2048, 1920)}, "", ""},
        {Op::bf16_columns, 4, {c(BF16, A, A, 16, 2048, 1920), c(BF16, A, A, 9, 2048, 1920)}, {c(BF16, A, A, 8, 2048, 1920), c(BF16, A, A, 16, 2048, 512, 1, WT)}, "", ""},
        {Op::bf16_columns, 5, {c(BF16, A, A, 32, 2048, 1920), c(BF16, A, A, 17, 2048, 3840)}, {c(BF16, A, A, 33, 2048, 1920), c(BF16, A, A, 32, 2048, 512, 1, WT)}, "", ""},
        {Op::rows_push, 0, {c(Q8, A, A, 1, 1088, 256, 3, I8), c(Q8, A, A, 1, 3072, 256, 4, I8), c(Q8, A, A, 1, 4096, 256, 3, I8), c(Q8, A, A, 1, 5120, 256, 4, I8), c(Q8, A, A, 1, 6144, 256, 3, I8), c(Q8, A, A, 1, 7168, 256, 4, I8), c(Q8, A, A, 1, 8192, 256, 3, I8), c(Q8, A, A, 1, 9216, 256, 4, I8)},
         {c(Q8, A, A, 1, 1024, 256, 3, I8), c(Q8, A, A, 1, 9280, 256, 4, I8), c(Q8, A, A, 1, 5120, 256, 1, I8), c(Q8, A, A, 1, 5120, 256, 3)}, "", "", "backend-rocm held_push"},
        {Op::rel_tile, 0, {c(A, A, A, 1, 3, 1)}, {c(A, A, A, 1, 0, 1), c(A, A, A, 1, 1, 1), c(A, A, A, 1, 2, 1), c(A, A, A, 1, 4, 1), c(A, A, A, 1, 6, 1)}, "", ""},
        {Op::group_norm, 0, {c(A, A, A, 8, 1024, 4, 1, FI), c(A, A, A, 16, 2048, 4, 1, FI)}, {c(A, A, A, 1, 2048, 4, 1, FI), c(A, A, A, 7, 2048, 4, 1, FI), c(A, A, A, 8, 128, 32, 1, FI), c(A, A, A, 8, 2560, 4, 1, FI), c(A, A, A, 8, 1026, 4, 1, FI), c(A, A, A, 8, 2048, 4, 1)}, "", ""},
        {Op::stream_mix, 0, {c(A, A, A, 8, 256, 4, 1, FI), c(A, A, A, 16, 2048, 4, 1, FI)}, {c(A, A, A, 1, 2048, 4, 1, FI), c(A, A, A, 7, 2048, 4, 1, FI), c(A, A, A, 65536, 2048, 4, 1, FI), c(A, A, A, 8, 258, 4, 1, FI), c(A, A, A, 8, 2048, 4, 1)}, "", ""},
        {Op::stream_inject, 0, {c(A, A, A, 8, 256, 4, 1, FI), c(A, A, A, 16, 2048, 4, 1, FI)}, {c(A, A, A, 1, 2048, 4, 1, FI), c(A, A, A, 7, 2048, 4, 1, FI), c(A, A, A, 65536, 2048, 4, 1, FI), c(A, A, A, 8, 258, 4, 1, FI), c(A, A, A, 8, 2048, 4, 1)}, "", ""},
        {Op::delta_product_step, 0, {c(A, A, A, 1, 128, 64), c(A, A, A, 3, 128, 64, 3), c(A, A, A, 8, 128, 64, 8)}, {c(A, A, A, 1, 128, 64, 9), c(A, A, A, 1, 128, 128), c(A, A, A, 1, 64, 64)}, "llmx_delta_product_step", ""},
        {Op::hyper_expand, 0, {c(A, A, A, 1, 3072, 3), c(A, A, A, 37, 257, 3)}, {c(A, A, A, 1, 3072, 2), c(A, A, A, 1, 3072, 4), c(A, A, A, 65536, 1, 3)}, "llmx_hc_expand3", ""},
        {Op::hyper_norm, 0, {c(A, A, A, 8, 3072, 3), c(A, A, A, 65, 3840, 4), c(A, A, A, 8, 1, 3)}, {c(A, A, A, 7, 3072, 3), c(A, A, A, 8, 3872, 3)}, "llmx_hc_collapse_norm", ""},
        {Op::repack, 3, {c(Q8, Q8, A, 512, 2560, 640, 10, I8, EX)},
         {c(Q8, Q8, A, 511, 2560, 640, 10, I8, EX), c(Q8, Q8, A, 512, 2560, 640, 9, I8, EX), c(Q8, Q4K, A, 512, 2560, 640, 10, I8, EX)}, "", ""},
        {Op::moe_up, 2, {c(Q4K, Q8, Q8, 1, 2560, 640, 10, I8), c(Q4K, Q8, Q8, 5, 2560, 640, 10, I8)}, {c(Q4K, Q8, Q8, 1, 2560, 640, 9, I8), c(Q4K, Q8, Q8, 1, 2560, 640, 11, I8), c(Q4K, Q8, Q8, 1, 1280, 640, 10, I8), c(Q4K, Q8, Q8, 1, 2560, 320, 10, I8), c(Q4K, Q8, Q8, 1, 2560, 640, 10), c(Q4K, Q8, Q8, 1, 2560, 640, 10, I8 | TS)}, "llmx_moe_step_up_q4_k_640", "no-spill-gfx906-dot"},
        {Op::routed_rows, 9, {c(Q8, Q8, A, 20, 2560, 1280, 2, I8, EX), c(Q8, Q8, A, 1030, 2560, 1280, 2, I8, EX), c(Q8, Q8, A, 2050, 2560, 1280, 2, I8, EX)},
         {c(Q8, Q8, A, 20, 2560, 1280, 1, I8, EX), c(Q8, Q8, A, 20, 2560, 1280, 2, 0, EX)}, "", ""},
        {Op::routed_tile, 1, {c(Q8, Q8, A, 1280, 2560, 1280, 2, I8, EX)},
         {c(Q8, Q8, A, 1280, 2560, 640, 2, I8, EX), c(Q8, Q8, A, 1280, 2560, 1280, 2, I8)}, "", ""},
        {Op::repack, 4, {c(Q8, A, A, 512, 640, 2560, 10, I8, DN)}, {c(Q8, A, A, 512, 640, 2560, 9, I8, DN), c(Q8, A, A, 511, 640, 2560, 10, I8, DN)}, "", ""},
        {Op::moe_up, 3, {c(Q4K, Q8, Q8, 1, 2560, 640, 10, I8, P4), c(Q4K, Q8, Q8, 63, 2560, 640, 10, I8, P4)}, {c(Q4K, Q8, Q8, 64, 2560, 640, 10, I8, P4), c(Q4K, Q8, Q8, 1, 2560, 640, 10, I8), c(Q4K, Q8, Q8, 1, 2560, 640, 10, 0, P4)}, "llmx_q4pair_up", "no-spill-gfx906-dot"},
        {Op::routed_rows, 10, {c(Q8, A, A, 510, 640, 2560, 1, I8, DN), c(Q8, A, A, 520, 640, 2560, 1, I8, DN), c(Q8, A, A, 1030, 640, 2560, 1, I8, DN), c(Q8, A, A, 2050, 640, 2560, 1, I8, DN)},
         {c(Q8, A, A, 520, 640, 2560, 2, I8, DN), c(Q8, A, A, 520, 640, 2560, 1, 0, DN)}, "", ""},
        {Op::routed_tile, 2, {c(Q8, A, A, 1280, 640, 2560, 1, I8, DN)}, {c(Q8, A, A, 1280, 640, 1280, 1, I8, DN)}, "", ""},
        {Op::routed_glu, 2, {c(Q8, Q8, A, 10, 2560, 1280, 1, I8, EX), c(Q8, Q8, A, 510, 2560, 1280, 1, I8, EX)},
         {c(Q8, Q8, A, 513, 2560, 1280, 1, I8, EX), c(Q8, Q8, A, 10, 2560, 1280, 1, I8)}, "", ""},
        {Op::repack, 5, {c(Q4K, Q4K, A, 512, 2560, 640, 10, I8, P4)},
         {c(Q4K, Q4K, A, 511, 2560, 640, 10, I8, P4), c(Q4K, Q8, A, 512, 2560, 640, 10, I8, P4), c(Q4K, Q4K, A, 512, 2560, 640, 9, I8, P4)}, "", ""},
        {Op::moe_down, 5, {c(Q51, Q8, A, 1, 640, 2560, 10, I8), c(Q51, Q8, A, 5, 640, 2560, 10, I8)}, {c(Q51, Q8, A, 1, 640, 2560, 9, I8), c(Q51, Q8, A, 1, 320, 2560, 10, I8), c(Q51, Q8, A, 1, 640, 1280, 10, I8), c(Q51, Q8, A, 1, 640, 2560, 10), c(Q51, Q8, A, 1, 640, 2560, 10, I8 | TS), c(Q51, Q8, A, 1, 640, 2560, 11, I8)}, "llmx_moe_step_down_q5_1_640", "no-spill-gfx906-dot"},
        {Op::routed_rows, 11, {c(Q4K, Q4K, A, 20, 2560, 1280, 2, I8, P4), c(Q4K, Q4K, A, 640, 2560, 1280, 2, I8, P4), c(Q4K, Q4K, A, 1030, 2560, 1280, 2, I8, P4), c(Q4K, Q4K, A, 2050, 2560, 1280, 2, I8, P4)},
         {c(Q4K, Q4K, A, 20, 2560, 1280, 1, I8, P4), c(Q4K, Q4K, A, 20, 2560, 1280, 2, I8)}, "", ""},
        {Op::routed_tile, 3, {c(Q4K, Q4K, A, 1280, 2560, 1280, 2, I8, P4)},
         {c(Q4K, Q4K, A, 1280, 2560, 640, 2, I8, P4), c(Q4K, Q4K, A, 1280, 2560, 1280, 2, I8)}, "", ""},
        {Op::moe_up, 4, {c(MX, Q8, Q8, 1, 5120, 1152, 6, I8), c(MX, Q8, Q8, 1, 3072, 640, 1, I8)}, {c(MX, Q8, Q8, 2, 5120, 1152, 6, I8), c(MX, Q8, Q8, 1, 5120, 1152, 7, I8), c(MX, Q8, Q8, 1, 5248, 1152, 6, I8), c(MX, Q8, Q8, 1, 5120, 1152, 6)}, "llmx_moe_step_up_mxfp4", "no-spill-gfx906-dot"},
        {Op::moe_down, 6, {c(MX, Q8, A, 1, 1152, 5120, 6, I8), c(MX, Q8, A, 1, 640, 3072, 1, I8)}, {c(MX, Q8, A, 2, 1152, 5120, 6, I8), c(MX, Q8, A, 1, 1152, 5120, 7, I8), c(MX, Q8, A, 1, 2432, 5120, 6, I8), c(MX, Q8, A, 1, 1152, 5120, 6)}, "llmx_moe_step_down_mxfp4", "no-spill-gfx906-dot"},
        {Op::moe_down, 7, {c(Q4K, A, A, 1, 256, 2048, 8, TS), c(Q4K, A, A, 40, 256, 2048, 10, TS)}, {c(Q4K, A, A, 1, 256, 2048, 8, I8 | TS), c(Q4K, A, A, 1, 512, 2048, 8, TS), c(Q4K, A, A, 1, 256, 2048, 8), c(Q4K, A, A, 1, 256, 2016, 8, TS)}, "llmx_moe_step_down1_q4_k16", "no-spill-gfx906-dot"},
        {Op::moe_down, 8, {c(Q5K, A, A, 1, 256, 2048, 8, TS), c(Q5K, A, A, 40, 256, 2048, 10, TS)}, {c(Q5K, A, A, 1, 256, 2048, 8, I8 | TS), c(Q5K, A, A, 1, 512, 2048, 8, TS), c(Q5K, A, A, 1, 256, 2048, 8), c(Q5K, A, A, 1, 256, 2016, 8, TS)}, "llmx_moe_step_down1_q5_k16", "no-spill-gfx906-dot"},
        {Op::moe_down, 9, {c(Q6K, Q6K, A, 1, 512, 2048, 8, TS), c(Q6K, Q6K, A, 4, 512, 256, 10, TS)},
         {c(Q6K, Q6K, A, 1, 512, 2048, 8, I8 | TS), c(Q6K, Q6K, A, 1, 256, 2048, 8, TS), c(Q6K, Q6K, A, 1, 768, 2048, 8, TS),
          c(Q6K, Q8, A, 1, 512, 2048, 8, TS), c(Q6K, Q6K, A, 1, 512, 2048, 8), c(Q6K, Q6K, A, 1, 512, 2048, 11, TS)}, "llmx_moe_step_down_q6_k16_512", "no-spill-gfx906-dot"},
        {Op::moe_up, 5, {c(Q8, Q8, Q8, 1, 2048, 512, 8), c(Q8, Q8, Q8, 39, 2048, 256, 8)}, {c(Q8, Q8, Q8, 1, 2048, 512, 8, I8), c(Q8, Q8, Q8, 1, 2560, 512, 8), c(Q4K, Q8, Q8, 1, 2048, 512, 8)}, "llmx_moe_step_up_q8_0_walk4", "no-spill-gfx906-dot"},
        {Op::moe_down, 10, {c(Q8, Q8, A, 1, 256, 2048, 8), c(Q8, Q8, A, 39, 128, 2048, 10)}, {c(Q8, Q8, A, 1, 256, 2048, 8, I8), c(Q8, Q8, A, 1, 256, 2048, 11), c(Q4K, Q8, A, 1, 256, 2048, 8)}, "llmx_moe_step_down_q8_0_walk1_short", "no-spill-gfx906-dot"},
        {Op::moe_down, 11, {c(Q8, Q8, A, 1, 512, 2048, 8), c(Q8, Q8, A, 39, 320, 2048, 10)}, {c(Q8, Q8, A, 1, 512, 2048, 8, I8), c(Q8, Q8, A, 1, 640, 2048, 8), c(Q8, Q8, A, 1, 512, 2048, 11)}, "llmx_moe_step_down_q8_0_walk1", "no-spill-gfx906-dot"},
        {Op::moe_up, 6, {c(IQ2XXS, Q5K, Q5K, 1, 2048, 512, 8, I8), c(IQ2XXS, Q5K, Q5K, 1, 2048, 512, 10, I8)},
         {c(IQ2XXS, Q5K, Q5K, 2, 2048, 512, 8, I8), c(IQ2XXS, Q5K, Q5K, 1, 2048, 512, 11, I8), c(IQ2XXS, Q5K, Q5K, 1, 1024, 512, 8, I8), c(IQ2XXS, Q5K, Q5K, 1, 2048, 256, 8, I8), c(IQ2XXS, Q8, Q8, 1, 2048, 512, 8, I8), c(IQ2XXS, Q5K, Q5K, 1, 2048, 512, 8)}, "llmx_moe_step_up_iq2_xxs_q5_k", ""},
        {Op::moe_down, 12, {c(IQ2S, Q6K, A, 1, 512, 2048, 8, I8), c(IQ2S, Q6K, A, 1, 512, 2048, 10, I8)},
         {c(IQ2S, Q6K, A, 2, 512, 2048, 8, I8), c(IQ2S, Q6K, A, 1, 512, 2048, 11, I8), c(IQ2S, Q6K, A, 1, 256, 2048, 8, I8), c(IQ2S, Q6K, A, 1, 512, 1024, 8, I8), c(IQ2S, Q8, A, 1, 512, 2048, 8, I8), c(IQ2S, Q6K, A, 1, 512, 2048, 8)}, "llmx_moe_step_down_iq2_s_q6_k", ""},
        {Op::moe_down, 13, {c(IQ3S, Q6K, A, 1, 512, 2048, 8, I8), c(IQ3S, Q6K, A, 1, 512, 2048, 10, I8)},
         {c(IQ3S, Q6K, A, 2, 512, 2048, 8, I8), c(IQ3S, Q6K, A, 1, 512, 2048, 11, I8), c(IQ3S, Q6K, A, 1, 256, 2048, 8, I8), c(IQ3S, Q6K, A, 1, 512, 1024, 8, I8), c(IQ3S, Q8, A, 1, 512, 2048, 8, I8), c(IQ3S, Q6K, A, 1, 512, 2048, 8)}, "llmx_moe_step_down_iq3_s_q6_k", ""},
        {Op::routed_tile, 4, {c(Q51, A, A, 256, 512, 128, 2, I8), c(Q51, A, A, 512, 256, 128, 1, I8)},
         {c(Q51, A, A, 256, 512, 128, 2), c(Q4K, A, A, 256, 512, 128, 2, I8)}, "llmx_q5_1_routed_stream16", ""},
        {Op::repack, 6, {c(MX, A, A, 16, 768, 640, 0, I8, gpu_plan::kLayoutMxfp4Planar4), c(MX, A, A, 16, 1024, 768, 0, I8, gpu_plan::kLayoutMxfp4Planar4)},
         {c(MX, A, A, 1, 768, 640, 0, I8, gpu_plan::kLayoutMxfp4Planar4), c(MX, A, A, 16, 768, 642, 0, I8, gpu_plan::kLayoutMxfp4Planar4), c(MX, A, A, 16, 768, 640, 4, I8, gpu_plan::kLayoutMxfp4Planar4), c(MX, A, A, 16, 768, 640, 0, 0, gpu_plan::kLayoutMxfp4Planar4)}, "", ""},
        {Op::repack, 7, {c(F32, A, A, 512, 3072, 1, 1, OR, CB), c(F32, A, A, 257, 1024, 1, 1, I8 | OR, CB)}, {c(F32, A, A, 256, 3072, 1, 1, OR, CB), c(F32, A, A, 513, 3072, 1, 1, OR, CB), c(BF16, A, A, 512, 3072, 1, 1, OR, CB), c(F32, A, A, 512, 2560, 1, 1, I8, CB)}, "", ""},
        {Op::routed_rows, 12, {c(MX, A, A, 8, 768, 640, 1, I8, gpu_plan::kLayoutMxfp4Planar4), c(MX, A, A, 8, 1024, 768, 2, I8, gpu_plan::kLayoutMxfp4Planar4)},
         {c(MX, A, A, 8, 576, 640, 1, I8, gpu_plan::kLayoutMxfp4Planar4), c(MX, A, A, 8, 768, 640, 1, 0, gpu_plan::kLayoutMxfp4Planar4)}, "llmx_mxfp4p_quad_routed8 llmx_mxfp4p_quad_g2 llmx_mxfp4p_quad_g4", "no-spill-gfx906-dot"},
        {Op::routed_tile, 5, {c(MX, A, A, 512, 768, 640, 1, I8, gpu_plan::kLayoutMxfp4Planar4), c(MX, A, A, 512, 1024, 768, 2, I8, gpu_plan::kLayoutMxfp4Planar4)},
         {c(MX, A, A, 512, 768, 640, 1, 0, gpu_plan::kLayoutMxfp4Planar4), c(MX, A, A, 512, 768, 640, 3, I8, gpu_plan::kLayoutMxfp4Planar4)},
         "llmx_mxfp4p_routed_tile8 llmx_mxfp4p_routed_stream32_8 llmx_mxfp4p_routed_stream16_8 llmx_mxfp4p_routed_stream8", "no-vector-spill"},
        {Op::routed_tile, 6, {c((int)quant::GGML_TYPE_Q5_K, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_Q5_K, A, A, 256, 256, 64)}, {c((int)quant::GGML_TYPE_Q5_K, A, A, 4096, 2048, 512, 2, I8)}, "llmx_q5_k_routed_tile16_mat", ""},
        {Op::routed_tile, 7, {c((int)quant::GGML_TYPE_Q6_K, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_Q6_K, A, A, 256, 256, 64)}, {c((int)quant::GGML_TYPE_Q6_K, A, A, 4096, 2048, 512, 2, I8)}, "llmx_q6_k_routed_tile16_mat", ""},
        {Op::routed_tile, 8, {c((int)quant::GGML_TYPE_Q4_0, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_Q4_0, A, A, 1024, 256, 64)}, {c((int)quant::GGML_TYPE_Q4_0, A, A, 4096, 2048, 512, 2, I8)}, "llmx_q4_0_routed_tile16_mat", ""},
        {Op::routed_tile, 9, {c((int)quant::GGML_TYPE_Q4_1, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_Q4_1, A, A, 1024, 256, 64)}, {c((int)quant::GGML_TYPE_Q4_1, A, A, 4096, 2048, 512, 2, I8)}, "llmx_q4_1_routed_tile16_mat", ""},
        {Op::routed_tile, 10, {c((int)quant::GGML_TYPE_Q5_0, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_Q5_0, A, A, 256, 256, 64)}, {c((int)quant::GGML_TYPE_Q5_0, A, A, 4096, 2048, 512, 2, I8)}, "llmx_q5_0_routed_tile16_mat", ""},
        {Op::routed_tile, 11, {c((int)quant::GGML_TYPE_Q5_1, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_Q5_1, A, A, 256, 256, 64)}, {c((int)quant::GGML_TYPE_Q5_1, A, A, 4096, 2048, 512, 2, I8)}, "llmx_q5_1_routed_tile16_mat", ""},
        {Op::routed_tile, 12, {c((int)quant::GGML_TYPE_IQ4_NL, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_IQ4_NL, A, A, 256, 256, 64)}, {c((int)quant::GGML_TYPE_IQ4_NL, A, A, 4096, 2048, 512, 2, I8)}, "llmx_iq4_nl_routed_tile16_mat", ""},
        {Op::routed_tile, 13, {c((int)quant::GGML_TYPE_Q3_K, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_Q3_K, A, A, 256, 256, 64)}, {c((int)quant::GGML_TYPE_Q3_K, A, A, 4096, 2048, 512, 2, I8)}, "llmx_q3_k_routed_tile16_mat", ""},
        {Op::routed_tile, 14, {c((int)quant::GGML_TYPE_Q2_K, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_Q2_K, A, A, 256, 256, 64)}, {c((int)quant::GGML_TYPE_Q2_K, A, A, 4096, 2048, 512, 2, I8)}, "llmx_q2_k_routed_tile16_mat", ""},
        {Op::routed_tile, 15, {c((int)quant::GGML_TYPE_IQ4_XS, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_IQ4_XS, A, A, 256, 256, 64)}, {c((int)quant::GGML_TYPE_IQ4_XS, A, A, 4096, 2048, 512, 2, I8)}, "llmx_iq4_xs_routed_tile16_mat", ""},
        {Op::routed_tile, 16, {c((int)quant::GGML_TYPE_IQ2_XXS, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_IQ2_XXS, A, A, 256, 256, 64)}, {c((int)quant::GGML_TYPE_IQ2_XXS, A, A, 4096, 2048, 512, 2, I8)}, "llmx_iq2_xxs_routed_tile16_mat", ""},
        {Op::routed_tile, 17, {c((int)quant::GGML_TYPE_IQ2_XS, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_IQ2_XS, A, A, 256, 256, 64)}, {c((int)quant::GGML_TYPE_IQ2_XS, A, A, 4096, 2048, 512, 2, I8)}, "llmx_iq2_xs_routed_tile16_mat", ""},
        {Op::routed_tile, 18, {c((int)quant::GGML_TYPE_IQ3_S, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_IQ3_S, A, A, 256, 256, 64)}, {c((int)quant::GGML_TYPE_IQ3_S, A, A, 4096, 2048, 512, 2, I8)}, "llmx_iq3_s_routed_tile16_mat", ""},
        {Op::routed_tile, 19, {c((int)quant::GGML_TYPE_IQ2_S, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_IQ2_S, A, A, 256, 256, 64)}, {c((int)quant::GGML_TYPE_IQ2_S, A, A, 4096, 2048, 512, 2, I8)}, "llmx_iq2_s_routed_tile16_mat", ""},
        {Op::routed_tile, 20, {c((int)quant::GGML_TYPE_IQ3_XXS, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_IQ3_XXS, A, A, 256, 256, 64)}, {c((int)quant::GGML_TYPE_IQ3_XXS, A, A, 4096, 2048, 512, 2, I8)}, "llmx_iq3_xxs_routed_tile16_mat", ""},
        {Op::routed_tile, 21, {c((int)quant::GGML_TYPE_IQ1_S, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_IQ1_S, A, A, 256, 256, 64)}, {c((int)quant::GGML_TYPE_IQ1_S, A, A, 4096, 2048, 512, 2, I8)}, "llmx_iq1_s_routed_tile16_mat", ""},
        {Op::routed_tile, 22, {c((int)quant::GGML_TYPE_IQ1_M, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_IQ1_M, A, A, 256, 256, 64)}, {c((int)quant::GGML_TYPE_IQ1_M, A, A, 4096, 2048, 512, 2, I8)}, "llmx_iq1_m_routed_tile16_mat", ""},
        {Op::routed_tile, 23, {c((int)quant::GGML_TYPE_Q1_0, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_Q1_0, A, A, 256, 256, 64)}, {c((int)quant::GGML_TYPE_Q1_0, A, A, 4096, 2048, 512, 2, I8)}, "llmx_q1_0_routed_tile16_mat", ""},
        {Op::routed_tile, 24, {c((int)quant::GGML_TYPE_Q2_0, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_Q2_0, A, A, 256, 256, 64)}, {c((int)quant::GGML_TYPE_Q2_0, A, A, 4096, 2048, 512, 2, I8)}, "llmx_q2_0_routed_tile16_mat", ""},
        {Op::routed_tile, 25, {c((int)quant::GGML_TYPE_NVFP4, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_NVFP4, A, A, 256, 256, 64)}, {c((int)quant::GGML_TYPE_NVFP4, A, A, 4096, 2048, 512, 2, I8)}, "llmx_nvfp4_routed_tile16_mat", ""},
        {Op::routed_tile, 26, {c((int)quant::GGML_TYPE_MXFP4, A, A, 4096, 2048, 512, 2), c((int)quant::GGML_TYPE_MXFP4, A, A, 256, 256, 64)}, {c((int)quant::GGML_TYPE_MXFP4, A, A, 4096, 2048, 512, 2, I8)}, "llmx_mxfp4_routed_tile16_mat", ""},
        {Op::routed_tile, 27, {c(Q8, A, A, 4096, 2048, 512, 2), c(Q8, A, A, 520, 512, 2048), c(Q8, A, A, 256, 2080, 200, 2), c(Q8, A, A, 256, 256, 64)}, {c(Q8, A, A, 4096, 2048, 512, 2, I8), c(Q4K, A, A, 4096, 2048, 512, 2)}, "llmx_q8_0_routed_tile16_mat", ""},
    };
    return rows;
}
// The plan's answer were every row live (row_of, a backend's test hook) holds each fast path's inside calls under its rule id, and gives its outside calls to a listed row of the op or to the family; returns the calls asked.
// The list, fast_paths or a backend's own, holds each op's rows in order from 0, so a table row added without a line shows where a call past a listed edge lands on it.
inline size_t plan_edges(gpu_plan::Choice (*row_of)(gpu_plan::Op, const gpu_plan::Call&), const gpu_plan::Row* (*row_at)(gpu_plan::Op, uint8_t), const Require& require, const std::vector<FastPath>& paths = fast_paths()) {
    size_t asked = 0, listed[(size_t)gpu_plan::Op::kOps] = {};
    for (const FastPath& f : paths) require(f.rule == listed[(size_t)f.op]++, rule_id(f.op, f.rule) + ": the list holds the op's rows in order from 0");
    for (const FastPath& f : paths) {
        const std::string id = rule_id(f.op, f.rule);
        // A call inside the box that an earlier row takes were every row live is this row's where the backend lacks a need of the earlier row's alone, as attention_tile:9's off gfx906.
        const gpu_plan::Row* own = row_at(f.op, f.rule);
        for (const gpu_plan::Call& in : f.inside) {
            const uint8_t rule = row_of(f.op, in).rule;
            const gpu_plan::Row* earlier = rule < f.rule ? row_at(f.op, rule) : nullptr;
            require(rule == f.rule || (own && earlier && (earlier->needs & ~own->needs) && gpu_plan::holds(*own, in)), id + " holds a call inside its box");
        }
        for (const gpu_plan::Call& out : f.outside) {
            const uint8_t rule = row_of(f.op, out).rule;
            require(rule != f.rule && (rule == 0xff || rule < listed[(size_t)f.op]), id + " leaves a call past its edge to a listed row or the family");
            // Where an earlier row needing a module or wave width takes the call, the box itself is asked, since a backend without that need gives the call to it.
            const gpu_plan::Row* earlier = rule < f.rule ? row_at(f.op, rule) : nullptr;
            require(!own || !earlier || !earlier->needs || !gpu_plan::holds(*own, out), id + " does not hold a call past its edge");
        }
        asked += f.inside.size() + f.outside.size();
    }
    for (size_t op = 0; op < (size_t)gpu_plan::Op::kOps; ++op) {
        require(listed[op] > 0 || !row_at((gpu_plan::Op)op, 0), std::string(gpu_plan::kOpNames[op]) + ": the op's rows are listed");
        require(!row_at((gpu_plan::Op)op, (uint8_t)listed[op]), rule_id((gpu_plan::Op)op, (uint8_t)listed[op]) + ": the plan's table ends where the list does, so every row has its line");
    }
    return asked;
}

// Every value within 1e-4 * (1 + |reference|) of the CPU's, the bound the device tests hold F32 ops to; the first value outside it is printed.
inline bool f32_close(const std::vector<float>& got, const std::vector<float>& want) {
    bool ok = got.size() == want.size();
    size_t bad = 0;
    for (size_t i = 0; ok && i < got.size(); ++i) ok = std::fabs(got[i] - want[i]) <= 1e-4f * (1.0f + std::fabs(want[i])), bad = i;
    if (!ok && got.size() == want.size()) std::fprintf(stderr, "  value %zu: %.9g against %.9g\n", bad, got[bad], want[bad]);
    return ok;
}
inline bool same(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0; }
// Threads beside the calling one for the host references, whose sums would otherwise hold a test on one core.
// Only the test's main thread runs jobs on it, since a pool takes one job at a time.
inline core::JobThreads& reference_threads() {
    static core::JobThreads pool(size_t(std::max(core::automatic_threads(), 1) - 1));
    return pool;
}
// call(i) for every output i below n of a host reference, each summed alone in its own order, over reference_threads.
// A thread takes a range of neighbouring outputs, since one output is less work than taking an index under the pool's lock.
template <typename Call>
inline void reference_outputs(size_t n, const Call& call) {
    const size_t parts = std::min(n, 4 * (reference_threads().threads() + 1));
    reference_threads().run(parts, [&](size_t p) {
        for (size_t i = n * p / parts, end = n * (p + 1) / parts; i < end; ++i) call(i);
    });
}

// Double sums of the CPU's decoded weights wd over x, columns of nout, and beside each the sum of |w*x| that bounds an F32 reduction's rounding.
struct DoubleSums {
    std::vector<double> sum, mag;
};
inline DoubleSums double_sums(const std::vector<float>& wd, const std::vector<float>& x, size_t nin, size_t nout) {
    const size_t n = x.size() / nin * nout;
    DoubleSums d{std::vector<double>(n), std::vector<double>(n)};
    reference_outputs(n, [&](size_t i) {
        const size_t r = i / nout, o = i % nout;
        double sum = 0, mag = 0;
        for (size_t j = 0; j < nin; ++j) {
            const double p = double(wd[o * nin + j]) * x[r * nin + j];
            sum += p;
            mag += std::fabs(p);
        }
        d.sum[i] = sum, d.mag[i] = mag;
    });
    return d;
}

// An exact product against the double sums, within 16 F32 epsilons of the sum of |w*x|: each backend reduces in its own order, and the bound covers that rounding however the terms cancel.
inline bool exact_close(const std::vector<float>& got, const DoubleSums& d) {
    bool ok = got.size() == d.sum.size();
    for (size_t i = 0; ok && i < got.size(); ++i) {
        const double bound = 16 * double(FLT_EPSILON) * d.mag[i];
        ok = std::fabs(got[i] - d.sum[i]) <= bound + 1e-30;
        if (!ok) std::fprintf(stderr, "  value %zu: %.9g against %.9g, bound %.3g\n", i, got[i], d.sum[i], bound);
    }
    return ok;
}

inline std::vector<float> read(Backend& b, const Buffer& buf, size_t n, size_t off = 0) {
    std::vector<float> v(n);
    b.read(buf, off * sizeof(float), v.data(), n * sizeof(float));
    return v;
}

// A Q8_0 matrix of `rows` rows `nin` wide: each block's scale and values from the seed, every value in range.
inline std::vector<uint8_t> q8_matrix(size_t nin, size_t rows, uint32_t seed) {
    std::vector<uint8_t> m;
    const std::vector<float> scale = row_classes::values(rows * nin / 32, seed, 0.05f), v = row_classes::values(rows * nin, seed + 1, 127.0f);
    for (size_t b = 0; b < rows * nin / 32; ++b) {
        const uint16_t d = f32_to_f16(scale[b]);
        m.push_back(uint8_t(d));
        m.push_back(uint8_t(d >> 8));
        for (size_t j = 0; j < 32; ++j) m.push_back(uint8_t(int8_t(std::max(-127.0f, std::min(127.0f, std::round(v[b * 32 + j]))))));
    }
    return m;
}

// Rows of `type` from seeded bytes, every f16 or bf16 field set to a finite scale, so each value is defined and finite.
inline std::vector<uint8_t> typed_matrix(uint32_t type, size_t nin, size_t rows, uint32_t seed) {
    std::vector<uint8_t> m(quant::row_bytes(type, nin, rows));
    uint32_t r = seed * 2654435761u + 1;
    for (uint8_t& v : m) {
        r = r * 1664525u + 1013904223u;
        v = uint8_t(r >> 24);
    }
    const quant::StorageType& st = *quant::storage_type(type);
    const std::vector<float> scale = row_classes::values(m.size() / st.type_size * 2, seed + 7, 0.02f);
    const auto put = [&](size_t at, uint16_t h) {
        m[at] = uint8_t(h);
        m[at + 1] = uint8_t(h >> 8);
    };
    std::vector<size_t> halves;
    if (type == quant::GGML_TYPE_Q4_K || type == quant::GGML_TYPE_Q5_K || type == quant::GGML_TYPE_Q5_1 || type == quant::GGML_TYPE_Q4_1) halves = {0, 2};
    if (type == quant::GGML_TYPE_Q8_0 || type == quant::GGML_TYPE_Q5_0 || type == quant::GGML_TYPE_IQ4_NL || type == quant::GGML_TYPE_Q4_0) halves = {0};
    if (type == quant::GGML_TYPE_Q6_K) halves = {208};
    if (type == quant::GGML_TYPE_Q2_K) halves = {80, 82};
    if (type == quant::GGML_TYPE_Q3_K) halves = {108};
    if (type == quant::GGML_TYPE_TQ1_0) halves = {52};
    if (type == quant::GGML_TYPE_TQ2_0) halves = {64};
    if (type == quant::GGML_TYPE_IQ1_S || type == quant::GGML_TYPE_Q1_0 || type == quant::GGML_TYPE_Q2_0) halves = {0};
    if (type == quant::GGML_TYPE_IQ4_XS || type == quant::GGML_TYPE_IQ2_XXS || type == quant::GGML_TYPE_IQ2_XS || type == quant::GGML_TYPE_IQ2_S || type == quant::GGML_TYPE_IQ3_XXS || type == quant::GGML_TYPE_IQ3_S) halves = {0};
    for (size_t b = 0, i = 0; b < m.size() / st.type_size; ++b)
        for (size_t h : halves) put(b * st.type_size + h, f32_to_f16(scale[i++]));
    // IQ1_M's binary16 scale is the high nibbles of its four scale words, which take a finite scale's nibbles.
    if (type == quant::GGML_TYPE_IQ1_M)
        for (size_t b = 0, i = 0; b < m.size() / st.type_size; ++b, ++i) {
            const uint16_t h = f32_to_f16(scale[i]);
            for (size_t k = 0; k < 4; ++k) m[b * st.type_size + 49 + 2 * k] = uint8_t((m[b * st.type_size + 49 + 2 * k] & 15) | (((h >> (4 * k)) & 15) << 4));
        }
    // MXFP4's E8M0 scale byte at 2^-10 to 2^-6, as the raw-block fixtures' ordinary blocks take it.
    if (type == quant::GGML_TYPE_MXFP4)
        for (size_t b = 0; b < m.size() / st.type_size; ++b) m[b * st.type_size] = uint8_t(118 + m[b * st.type_size] % 5);
    if (type == quant::GGML_TYPE_F16) {
        const std::vector<float> v = row_classes::values(nin * rows, seed + 9);
        for (size_t i = 0; i < v.size(); ++i) put(2 * i, f32_to_f16(v[i]));
    }
    if (type == quant::GGML_TYPE_BF16) {
        const std::vector<float> v = row_classes::values(nin * rows, seed + 9);
        for (size_t i = 0; i < v.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &v[i], 4);
            put(2 * i, uint16_t(u >> 16));
        }
    }
    return m;
}

// The table's types beside F32 without twins, which take their exact product in every class.
inline bool exact_only(uint32_t type) {
    return type == quant::GGML_TYPE_BF16 || type == quant::GGML_TYPE_F16 ||
           type == quant::GGML_TYPE_TQ1_0 || type == quant::GGML_TYPE_TQ2_0;
}

// Flash-Next's projection shapes, input by output, that a type's rows fill whole: the K-quants' 256-value blocks the 2560- and 6144-wide rows, the 32-value types the 640-wide expert down rows too.
inline std::vector<std::array<size_t, 2>> flash_shapes(uint32_t type) {
    const size_t all[][2] = {{2560, 640}, {640, 2560}, {2560, 320}, {2560, 512}, {6144, 2560}};
    const uint64_t block = quant::storage_type(type)->block_size;
    std::vector<std::array<size_t, 2>> out;
    for (const auto& sh : all)
        if (sh[0] % block == 0) out.push_back({sh[0], sh[1]});
    return out;
}

// The exact column build a call of `rows` takes on a wave of `wave` lanes (product_core.hpp, exact_columns): the few-row build up to its block's rows, 8 on wave32 and 16 on wave64, then the many-row build.
inline std::string cols_build(size_t rows, size_t wave, const std::string& type) { return "llmx_matmul_cols_" + std::string(rows <= (wave == 32 ? 8u : 16u) ? "few_" : "many_") + type; }

// Each given exact type's product over several rows must give each output the bits of its row alone through the one-row build, plain and added, at each side of a block's outputs and rows.
// The widths give lanes chains of unequal length (2561, 2080), lanes without one (100), the hyper-connection maps' 10240 and F32 rows off the vector loads' alignment (2561).
inline void exact_rows(Backend& g, DeviceProfile& profile, size_t wave, const std::vector<uint32_t>& kinds, const Launches& launches, const Require& require, bool staged_bf16 = false) {
    const size_t nouts[] = {1, 13, 512}, nrows[] = {2, 3, 4, 5, 7, 8, 9, 12, 16, 17, 33};
    const size_t keep = profile.exact_cols_upto;
    for (uint32_t type : kinds) {
        const std::string name = quant::storage_type(type)->name;
        const size_t block = quant::storage_type(type)->block_size;
        std::string tname = name;
        for (char& ch : tname) ch = char(std::tolower(ch));
        // The column types take one launch of the few-row or the many-row build (cols_build) up to the profile's exact_cols_upto rows, and a group of three projections one launch for all three.
        // They run at the device's exact_cols_upto, the counts past it on the row block (4 and 5 stand at the default's edge), at 1, every count on the row block, and at 33, every count on the column builds.
        const bool cols = type == quant::GGML_TYPE_F32 || type == quant::GGML_TYPE_BF16 || type == quant::GGML_TYPE_F16;
        const auto on_cols = [&](size_t n) { return cols && profile.exact_on_columns(n); };
        const auto build = [&](size_t n, size_t nin, size_t nout) { return on_cols(n) ? cols_build(n, wave, tname) : (staged_bf16 && type == quant::GGML_TYPE_BF16 && nin >= 256 && nout >= 12 ? "llmx_matmul_rows_staged_bf16" : "llmx_matmul_rows_" + tname); };
        const std::vector<size_t> widths = block == 1 ? std::vector<size_t>{2560, 2561, 100, 10240} : block == 32 ? std::vector<size_t>{2560, 2080} : std::vector<size_t>{2560};
        std::vector<std::array<size_t, 2>> shapes;
        for (size_t nin : widths)
            for (size_t nout : nouts) shapes.push_back({nin, nout});
        if (block == 1) shapes.push_back({2048, 256});
        for (const auto& [nin, nout] : shapes) {
            const std::vector<size_t> counts = nin == 2048 ? std::vector<size_t>{13, 14, 15, 16} : std::vector<size_t>(std::begin(nrows), std::end(nrows));
            std::vector<uint8_t> w;
            if (type == quant::GGML_TYPE_F32) {
                const std::vector<float> v = row_classes::values(nin * nout, uint32_t(nout + 3));
                w.resize(v.size() * 4);
                std::memcpy(w.data(), v.data(), w.size());
            } else {
                w = typed_matrix(type, nin, nout, uint32_t(type * 13 + nout));
                if (type == quant::GGML_TYPE_Q8_0)
                    for (size_t b = 0; b < w.size() / 34; ++b) {
                        const uint16_t h = f32_to_f16(0.01f + 0.001f * float(b % 7));
                        w[b * 34] = uint8_t(h), w[b * 34 + 1] = uint8_t(h >> 8);
                    }
            }
            const std::vector<float> x = row_classes::values(nin * 33, uint32_t(nout + 11)), y0 = row_classes::values(nout * 33, uint32_t(nout + 17));
            auto wb = g.adopt(w.data(), w.size()), xb = g.adopt(x.data(), x.size() * 4), yb = g.alloc(nout * 33 * 4), y1 = g.alloc(nout * 4), yg = g.alloc(nout * 33 * 3 * 4);
            for (size_t upto : cols ? std::vector<size_t>{keep, 1, 33} : std::vector<size_t>{keep})
            for (size_t n : counts)
                for (int add = 0; add < 2; ++add) {
                    profile.exact_cols_upto = upto;
                    const std::string at = name + " " + std::to_string(nin) + "->" + std::to_string(nout) + " over " + std::to_string(n) + " rows" + (add ? ", added" : "") + (cols ? ", columns up to " + std::to_string(upto) : "");
                    g.write(*yb, 0, y0.data(), y0.size() * 4);
                    launches(g);
                    if (add) g.matmul_add({type, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, nout, n, {}, Dtype::f32);
                    else g.matmul({type, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, nout, n, {}, Dtype::f32);
                    const auto ran = launches(g);
                    const std::string want_build = build(n, nin, nout);
                    require(ran.count(want_build) == 1, "a " + at + " exact product takes " + want_build);
                    require(!on_cols(n) || ran.at(want_build) == 1, "a " + at + " exact product takes one launch of " + want_build);
                    const std::vector<float> all = read(g, *yb, nout * 33);
                    bool ok = std::memcmp(all.data() + n * nout, y0.data() + n * nout, (33 - n) * nout * 4) == 0;
                    for (size_t r = 0; r < n && ok; ++r) {
                        g.write(*y1, 0, y0.data() + r * nout, nout * 4);
                        if (add) g.matmul_add({type, {wb.get(), 0}}, {xb.get(), r * nin}, {y1.get(), 0}, nin, nout, 1, {}, Dtype::f32);
                        else g.matmul({type, {wb.get(), 0}}, {xb.get(), r * nin}, {y1.get(), 0}, nin, nout, 1, {}, Dtype::f32);
                        ok = std::memcmp(read(g, *y1, nout).data(), all.data() + r * nout, nout * 4) == 0;
                    }
                    require(ok, "every row of a " + at + " exact product is the row alone, bit for bit, and nothing past it is written");
                    if (!add && on_cols(n)) {
                        const WeightView wt{type, {wb.get(), 0}};
                        launches(g);
                        g.matmul_group({{wt, {yg.get(), 0}, nout}, {wt, {yg.get(), nout * n}, nout}, {wt, {yg.get(), 2 * nout * n}, nout}}, {xb.get(), 0}, nin, n, {}, Dtype::f32);
                        const auto grouped = launches(g);
                        require(grouped.count(want_build) && grouped.at(want_build) == 1, "a group of three " + at + " exact products takes one launch of " + want_build);
                        const std::vector<float> three = read(g, *yg, nout * n * 3);
                        for (size_t m = 0; m < 3; ++m)
                            require(std::memcmp(three.data() + m * nout * n, all.data(), nout * n * 4) == 0, "each projection of a group of three " + at + " exact products has its own product's bits");
                    }
                }
            profile.exact_cols_upto = keep;
        }
    }
}

// The twin's rule as docs/STATUS.md gives it, on the host, at L levels: a block's scale and its values, 32767 for block-int16 and 127 for block-int8.
inline void twin_rule(const float* x, float& d, int16_t* q, float L) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
    if (amax == 0.0f) {
        d = 0.0f;
        for (int j = 0; j < 32; ++j) q[j] = 0;
        return;
    }
    int e = 0;
    std::frexp(amax, &e);
    const int s = (amax >= 0x1p-100f && amax <= 0x1p100f) ? 0 : 1 - e;
    const float an = std::ldexp(amax, s);
    const float k = L / an;
    for (int j = 0; j < 32; ++j) {
        const float r = std::ldexp(x[j], s) * k;
        const float t = std::min(std::floor(std::fabs(r) + 0.5f), L);
        q[j] = (int16_t)(r < 0.0f ? -t : t);
    }
    d = std::ldexp(an / L, -s);
}

// Eight values' integer dot of quarter t of an MXFP4 block with its twin values, the weights doubled, and the block's half scale.
inline int mxfp4_quarter(const uint8_t* block, const int16_t* q, size_t t) {
    int s = 0;
    for (size_t j = 8 * t; j < 8 * t + 8; ++j) s += quant::FP4_VALUES[j < 16 ? block[1 + j] & 15 : block[1 + j - 16] >> 4] * q[j];
    return s;
}
inline float mxfp4_half(const uint8_t* block) {
    const uint32_t bits = block[0] <= 1 ? 0x00200000u << block[0] : uint32_t(block[0] - 1) << 23;
    float ds;
    std::memcpy(&ds, &bits, 4);
    return ds;
}
// One MXFP4 decode row on the host in the order every MXFP4 row kernel keeps: four units a block of eight values, unit u's terms chained in accumulator u % W.
// W is the power of two covering the units, at most the wave, and the accumulators are summed by the xor tree from W / 2.
inline float mxfp4_row_host(const uint8_t* row, const std::vector<float>& d, const int16_t* q, size_t blocks, unsigned wave) {
    unsigned W = 1;
    while (W < wave && W < blocks * 4) W *= 2;
    std::vector<float> acc(W, 0.0f);
    for (size_t u = 0; u < blocks * 4; ++u) {
        const size_t b = u / 4;
        const uint8_t* block = row + b * 17;
        acc[u % W] = std::fmaf(d[b], mxfp4_half(block) * float(mxfp4_quarter(block, q + b * 32, u % 4)), acc[u % W]);
    }
    for (unsigned m = W / 2; m; m /= 2) {
        std::vector<float> next(W);
        for (unsigned l = 0; l < W; ++l) next[l] = acc[l] + acc[l ^ m];
        acc = next;
    }
    return acc[0];
}
// The same row in the routed prompt tile's order, one chain of whole blocks.
inline float mxfp4_tile_host(const uint8_t* row, const std::vector<float>& d, const int16_t* q, size_t blocks) {
    float acc = 0.0f;
    for (size_t b = 0; b < blocks; ++b) {
        int s = 0;
        for (size_t t = 0; t < 4; ++t) s += mxfp4_quarter(row + b * 17, q + b * 32, t);
        acc = std::fmaf(d[b], mxfp4_half(row + b * 17) * float(s), acc);
    }
    return acc;
}

// A Q8_0 row of `nin` values whose block b holds value 1 at position j and scale 1, zero elsewhere: its product reads the twin's value d q at (b, j) alone.
inline std::vector<uint8_t> one_hot_q8(size_t nin, size_t b, size_t j) {
    std::vector<uint8_t> row(nin / 32 * 34, 0);
    const uint16_t one = 0x3c00;
    row[b * 34] = uint8_t(one);
    row[b * 34 + 1] = uint8_t(one >> 8);
    row[b * 34 + 2 + j] = 1;
    return row;
}

// A block's min for its sub-block: Q4_K's and Q5_K's dmin times the 6-bit min as the format packs them, Q4_1's and Q5_1's min, Q2_K's dmin times the larger 4-bit min of the sub-block's halves.
// Q6_K, Q3_K, Q4_0, Q5_0, IQ4_NL, IQ4_XS, the IQ1, IQ2 and IQ3 types, Q1_0, Q2_0 and MXFP4 have none.
inline float k_min(uint32_t type, const uint8_t* block, int sub) {
    if (type == quant::GGML_TYPE_Q6_K || type == quant::GGML_TYPE_Q3_K || type == quant::GGML_TYPE_Q4_0 || type == quant::GGML_TYPE_Q5_0 || type == quant::GGML_TYPE_IQ4_NL || type == quant::GGML_TYPE_IQ4_XS ||
        type == quant::GGML_TYPE_IQ2_XXS || type == quant::GGML_TYPE_IQ2_XS || type == quant::GGML_TYPE_IQ2_S || type == quant::GGML_TYPE_IQ3_XXS || type == quant::GGML_TYPE_IQ3_S || type == quant::GGML_TYPE_IQ1_S || type == quant::GGML_TYPE_IQ1_M || type == quant::GGML_TYPE_Q1_0 || type == quant::GGML_TYPE_Q2_0 || type == quant::GGML_TYPE_MXFP4 ||
        type == quant::GGML_TYPE_NVFP4)
        return 0.0f;
    if (type == quant::GGML_TYPE_Q2_K) return f16_to_f32(uint16_t(block[82] | (block[83] << 8))) * float(std::max(block[2 * sub] >> 4, block[2 * sub + 1] >> 4));
    if (type == quant::GGML_TYPE_Q5_1 || type == quant::GGML_TYPE_Q4_1) return f16_to_f32(uint16_t(block[2] | (block[3] << 8)));
    const uint8_t* q = block + 4;
    const int m = sub < 4 ? q[sub + 4] & 63 : (q[sub + 4] >> 4) | ((q[sub] >> 6) << 4);
    return f16_to_f32(uint16_t(block[2] | (block[3] << 8))) * float(m);
}

// Rows `rows` of a twin product y against double sums of the CPU's decoded weights over the twin of x by its rule, each output within 1e-6 of its magnitude, each min counted apart since a sub-block's term subtracts it.
// Each row's twin is taken once and each output summed in block order on its own index, so the sums are those of one output at a time.
inline bool twin_close(uint32_t type, const std::vector<uint8_t>& w, const std::vector<float>& wd, const std::vector<float>& x, size_t nin, size_t nout,
                       const std::vector<size_t>& rows, float L, const std::vector<float>& y) {
    const quant::StorageType& st = *quant::storage_type(type);
    std::vector<double> xv(nin);
    std::vector<char> ok(nout);
    for (size_t r : rows) {
        float d;
        int16_t q[32];
        for (size_t b = 0; b < nin / 32; ++b) {
            twin_rule(x.data() + r * nin + b * 32, d, q, L);
            for (size_t j = 0; j < 32; ++j) xv[b * 32 + j] = double(d) * q[j];
        }
        reference_outputs(nout, [&](size_t o) {
            double sum = 0, mag = 0;
            for (size_t b = 0; b < nin / 32; ++b) {
                const float dm = k_min(type, w.data() + (o * nin + b * 32) / st.block_size * st.type_size, int(b % (st.block_size / 32)));
                for (size_t j = 0; j < 32; ++j) {
                    const double v = xv[b * 32 + j], wv = wd[o * nin + b * 32 + j];
                    sum += wv * v;
                    mag += (std::fabs(wv) + 2 * std::fabs(double(dm))) * std::fabs(v);
                }
            }
            ok[o] = std::fabs(y[r * nout + o] - sum) <= 1e-6 * mag + 1e-30;
        });
        if (std::find(ok.begin(), ok.end(), 0) != ok.end()) return false;
    }
    return true;
}

// Whether a one-column 8-bit MXFP4 row of nin values runs the quad rows' builds on a wave of W lanes: gpu_shape::quad_rows at the 32-lane cluster a 64-lane wave gives rows of 16 blocks or more.
inline bool quad_build(uint32_t type, Dtype dt, size_t nin, size_t W) { return type == quant::GGML_TYPE_MXFP4 && dt == Dtype::int8 && W == 64 && gpu_shape::quad_rows(32, nin / 32); }
// Whether a one-column 8-bit Q4_K call of nout rows of nin values runs the in-place build: the regime table's q4_k_place rows.
inline bool place_build(uint32_t type, Dtype dt, size_t nin, size_t nout) { return type == quant::GGML_TYPE_Q4_K && dt == Dtype::int8 && nin * nout <= gpu_plan::kPlaceValues; }
// Whether a 16-bit Q4_K or Q6_K launch of n columns runs a build of a fixed cluster where its rows_columns row is live: 3 to 8 columns of 768 to 5120 inputs, from 2048 outputs for Q4_K and 512 for Q6_K.
inline bool fixed_build(uint32_t type, Dtype dt, size_t nin, size_t nout, size_t n, const std::vector<std::string>& live) {
    const bool q4 = type == quant::GGML_TYPE_Q4_K;
    if ((!q4 && type != quant::GGML_TYPE_Q6_K) || dt != Dtype::f16 || std::find(live.begin(), live.end(), q4 ? "rows_columns:6" : "rows_columns:7") == live.end()) return false;
    return n >= 3 && n <= 8 && nin >= 768 && nin <= 5120 && nout >= (q4 ? 2048 : 512);
}
// The table's spans are inclusive at both ends, and a span of one field does not read another.
static_assert(gpu_plan::within({2, 4}, 2) && gpu_plan::within({2, 4}, 4) && !gpu_plan::within({2, 4}, 1) && !gpu_plan::within({2, 4}, 5));

// Whether row_form takes the quarter form for a Q4_0, Q4_1, Q5_0 or Q5_1 row of nin values on a wave of W lanes: in the F16 class where four lanes a block fill the cluster's steps fuller than one, never in the int8 class.
inline bool quarter_form(uint32_t type, size_t nin, size_t W, bool int8) {
    if (int8 || (type != quant::GGML_TYPE_Q4_0 && type != quant::GGML_TYPE_Q4_1 && type != quant::GGML_TYPE_Q5_0 && type != quant::GGML_TYPE_Q5_1)) return false;
    const size_t blocks = nin / 32;
    const auto span = [W](size_t units) {
        size_t cl = 1;
        while (cl < W && cl < units) cl *= 2;
        return (units + cl - 1) / cl * cl;
    };
    return 4 * blocks * span(blocks) > blocks * span(4 * blocks);
}

// Widths whose rows take every lane cluster a type's rule gives (kernels/int16_k_rows.h, k_rows): lane units below the wave, at the Q4_K and Q5_K cap, above it and not a multiple of the cluster.
// The 32-value twin types' also lie each side of the lane form's switches on a 64-lane wave (one lane at 1024 and 2048, quarter at 1056 and 2080); 64- and 128-value types take one and three blocks, and 37 outputs no block's rows divide.
inline std::vector<std::array<size_t, 2>> cluster_shapes(uint32_t type) {
    const size_t b = quant::storage_type(type)->block_size;
    const std::vector<size_t> widths = b == 256 ? std::vector<size_t>{256, 512, 768, 1024, 4096}
                                       : b == 32 ? std::vector<size_t>{32, 64, 96, 640, 1024, 1056, 2048, 2080, 4096}
                                                 : std::vector<size_t>{b, 3 * b, 640, 1024, 2048, 4096};
    std::vector<std::array<size_t, 2>> out;
    for (size_t nin : widths) out.push_back({nin, 37});
    return out;
}

// The twin products of the given types at Flash-Next's shapes in the given classes, extents on both sides of each crossover, each output against a double sum over the twin.
// The backend's launches name the build or tile that ran, and a row of a call is the row alone or in another call of its class, every generated column of up to 64; the cluster widths (cluster_shapes) take the generated rows alone.
inline void twin_types(Backend& g, Backend& c, const std::vector<uint32_t>& kinds, const std::vector<Dtype>& dtypes, size_t wave, const Launches& launches,
                       const std::function<std::string(uint32_t, Dtype, size_t, size_t, size_t)>& tall, const Require& require) {
    const size_t cols[] = {1, 2, 3, 5, 8, 9, 16, 17, 33}, extents[] = {2, 33, 64, 65, 320};
    const std::vector<std::string> live = g.take_kernel_paths().live;
    for (uint32_t type : kinds) {
        std::string tname = quant::storage_type(type)->name;
        for (char& ch : tname) ch = char(std::tolower(ch));
        std::vector<std::array<size_t, 2>> shapes = flash_shapes(type);
        const size_t flash = shapes.size();
        for (const auto& sh : cluster_shapes(type)) shapes.push_back(sh);
        if (type == quant::GGML_TYPE_Q4_0 || type == quant::GGML_TYPE_Q4_1 || type == quant::GGML_TYPE_Q5_0 || type == quant::GGML_TYPE_Q5_1) {
            size_t quarter = 0;
            for (const auto& sh : shapes) quarter += quarter_form(type, sh[0], wave, false);
            require(quarter > 0 && quarter < shapes.size(), tname + "'s widths take both lane forms in the F16 class");
        }
        for (size_t si = 0; si < shapes.size(); ++si) {
            const auto& sh = shapes[si];
            const size_t nin = sh[0], nout = sh[1], nmax = 320;
            const std::string at = tname + " " + std::to_string(nin) + "->" + std::to_string(nout);
            const std::vector<uint8_t> w = typed_matrix(type, nin, nout, uint32_t(type * 17 + nin + nout));
            const std::vector<float> x = row_classes::values(nin * nmax, uint32_t(nin + 11));
            // The CPU's decoded rows, the embedding of every row.
            std::vector<uint32_t> ids(nout);
            for (size_t i = 0; i < nout; ++i) ids[i] = uint32_t(i);
            auto cw = c.adopt(w.data(), w.size()), ce = c.alloc(nout * nin * 4);
            c.embed({ce.get(), 0}, {type, {cw.get(), 0}}, nin, nout, ids.data(), nout);
            const std::vector<float> wd = read(c, *ce, nout * nin);
            auto wb = g.adopt(w.data(), w.size()), xb = g.adopt(x.data(), x.size() * 4), yb = g.alloc(nout * nmax * 4), y1 = g.alloc(nout * nmax * 4);
            for (Dtype dt : dtypes) {
                const std::string form = dt == Dtype::int8 ? "8" : "16", cls = at + ", " + dtype_name(dt);
                const float L = dt == Dtype::int8 ? 127.0f : 32767.0f;
                const auto run = [&](size_t n, size_t extent, Buffer& y, size_t x0) {
                    const RowRun rr{n, extent};
                    launches(g);
                    MatrixPaths paths;
                    g.swap_matrix_paths(paths);
                    g.matmul({type, {wb.get(), 0}}, {xb.get(), x0 * nin}, {&y, 0}, nin, nout, n, {&rr, 1}, dt);
                    g.swap_matrix_paths(paths);
                    require(paths.take() == std::vector<std::string>{dt == Dtype::int8 ? "block-int8" : "block-int16"}, "a " + cls + " product records its twin's path");
                    std::map<std::string, size_t> mine;
                    for (const auto& [k, v] : launches(g))
                        if (k.rfind("llmx_" + tname, 0) == 0 || k.rfind("llmx_matmul", 0) == 0 || k.rfind("llmx_q8_0", 0) == 0) mine[k] = v;
                    return mine;
                };
                const auto check = [&](const std::vector<float>& y, size_t n, const std::string& what) {
                    require(twin_close(type, w, wd, x, nin, nout, {0, n / 2, n - 1}, L, y), what + " within 1e-6 of a double sum over the twin");
                };
                // Generated rows: each build by the columns a launch takes, sixteen at most, and each column the column alone.
                for (size_t n : cols) {
                    std::map<std::string, size_t> want;
                    for (size_t left = n; left; left -= std::min<size_t>(left, 16)) {
                        const size_t m = std::min<size_t>(left, 16), b = m <= 1 ? 1 : m <= 2 ? 2 : m <= 4 ? 4 : m <= 8 ? 8 : 16;
                        ++want[b == 1 && quad_build(type, dt, nin, wave) ? "llmx_mxfp4_quad_rows8_1" : b == 1 && place_build(type, dt, nin, nout) ? "llmx_q4_k_place8_1" : fixed_build(type, dt, nin, nout, m, live) ? "llmx_" + tname + "_columns16_" + std::to_string(b) : "llmx_" + tname + (quarter_form(type, nin, wave, dt == Dtype::int8) ? "_quarter" : "") + "_rows" + form + "_" + std::to_string(b)];
                    }
                    const std::string what = "a " + cls + " call of " + std::to_string(n) + " generated rows";
                    require(run(n, 1, *yb, 0) == want, what + " runs its row builds alone");
                    const std::vector<float> all = read(g, *yb, nout * n);
                    check(all, n, what);
                }
                // Every column of 1 to 64 generated rows, as one run and as one run a row as a decode pass of n sequences gives them, is the column alone, bit for bit.
                {
                    const size_t most = 64;
                    std::vector<float> one(most * nout);
                    for (size_t r = 0; r < most; ++r) {
                        run(1, 1, *y1, r);
                        g.read(*y1, 0, one.data() + r * nout, nout * 4);
                    }
                    bool alone = true;
                    for (size_t n = 1; n <= most; ++n) {
                        run(n, 1, *yb, 0);
                        alone = alone && std::memcmp(read(g, *yb, nout * n).data(), one.data(), nout * n * 4) == 0;
                        std::vector<RowRun> each(n);
                        for (size_t r = 0; r < n; ++r) each[r] = {r + 1, 1};
                        g.matmul({type, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, nout, n, {each.data(), n}, dt);
                        alone = alone && std::memcmp(read(g, *yb, nout * n).data(), one.data(), nout * n * 4) == 0;
                    }
                    require(alone, "a " + cls + " call of 1 to 64 generated rows: every column is the column alone, bit for bit, as one run and as one run a row");
                }
                // Prompt rows: the tile, and the first rows of a prompt the same bits in a call of fewer of its rows.
                for (size_t e : extents) {
                    if (si >= flash) break;
                    const std::string what = "a " + cls + " prompt of " + std::to_string(e) + " rows";
                    const std::map<std::string, size_t> ran = run(e, e, *yb, 0);
                    const std::string tile = "llmx_" + tname + "_tile" + form + tall(type, dt, nin, nout, e);
                    std::string names;
                    for (const auto& r : ran) names += " " + r.first;
                    require(ran.size() == 1 && ran.begin()->first == tile, what + " runs " + tile + " alone, ran" + names);
                    const std::vector<float> all = read(g, *yb, nout * e);
                    check(all, e, what);
                    const size_t part = (e + 1) / 2;
                    run(part, e, *y1, 0);
                    require(std::memcmp(read(g, *y1, nout * part).data(), all.data(), nout * part * 4) == 0, what + ": its first " + std::to_string(part) + " rows in a call of their own, bit for bit");
                }
            }
        }
        // Q4_K's one-column 8-bit edge: a call of kPlaceValues weights takes the in-place build, one row more takes rows8_1, and the shared rows keep the same bits.
        if (type == quant::GGML_TYPE_Q4_K && std::find(dtypes.begin(), dtypes.end(), Dtype::int8) != dtypes.end()) {
            const size_t nin = 4096, edge = size_t(gpu_plan::kPlaceValues / nin);
            require(place_build(type, Dtype::int8, nin, edge) && !place_build(type, Dtype::int8, nin, edge + 1), "Q4_K's place rule ends at kPlaceValues");
            const std::vector<uint8_t> w = typed_matrix(type, nin, edge + 1, 4099);
            const std::vector<float> x = row_classes::values(nin, 4097);
            auto wb = g.adopt(w.data(), w.size()), xb = g.adopt(x.data(), x.size() * 4), y0 = g.alloc(edge * 4), y1 = g.alloc((edge + 1) * 4);
            const RowRun rr{1, 1};
            const auto ran = [&](size_t nout, Buffer& y) {
                launches(g);
                g.matmul({type, {wb.get(), 0}}, {xb.get(), 0}, {&y, 0}, nin, nout, 1, {&rr, 1}, Dtype::int8);
                std::map<std::string, size_t> mine;
                for (const auto& [k, v] : launches(g))
                    if (k.rfind("llmx_q4_k", 0) == 0) mine[k] = v;
                return mine;
            };
            require(ran(edge, *y0) == std::map<std::string, size_t>{{"llmx_q4_k_place8_1", 1}}, "a Q4_K int8 column of " + std::to_string(edge) + "x4096 runs llmx_q4_k_place8_1 alone");
            require(ran(edge + 1, *y1) == std::map<std::string, size_t>{{"llmx_q4_k_rows8_1", 1}}, "a Q4_K int8 column of " + std::to_string(edge + 1) + "x4096 runs llmx_q4_k_rows8_1 alone");
            require(std::memcmp(read(g, *y0, edge).data(), read(g, *y1, edge).data(), edge * 4) == 0, "Q4_K's in-place and k_rows one-column builds give the same bits across the edge");
        }
    }
}

// A class's Q8_0 products, f16 on the block-int16 twin and int8 on the block-int8 one, against the twin's rule and a double oracle on the twin.
// Every decode column must be the column alone, and a prompt row the same bits in any call.
inline void twin_products(Backend& g, const DeviceCaps& caps, Dtype dt, const Launches& launches, const Require& require) {
    const float L = dt == Dtype::int8 ? 127.0f : 32767.0f;
    const std::string form = dt == Dtype::int8 ? "8-bit" : "16-bit";
    // Twin: blocks of ordinary, tiny, huge, tied and zero values, read through one-hot rows on both kernels.
    const size_t nin = 32 * 6;
    std::vector<float> x = row_classes::values(nin * 2, 31);
    for (size_t j = 0; j < 32; ++j) {
        x[32 + j] *= 1e-35f;              // a block whose scale needs the power of two
        x[64 + j] *= 1e35f;               // and one whose largest value would overflow its reciprocal's product
        x[96 + j] = 0.0f;                 // a block of zeros
        x[128 + j] = j == 0 ? L : (float)j + 0.5f;   // exact halves: ties away from zero
    }
    x[160] = -L;
    x[161] = -0.5f;
    std::vector<uint8_t> w;
    for (size_t o = 0; o < nin; ++o) {
        const std::vector<uint8_t> row = one_hot_q8(nin, o / 32, o % 32);
        w.insert(w.end(), row.begin(), row.end());
    }
    auto wb = g.adopt(w.data(), w.size()), xb = g.adopt(x.data(), x.size() * 4), yb = g.alloc(nin * 2 * 4);
    bool rule = true;
    for (size_t extent : {size_t(1), size_t(2)}) {
        const RowRun run[1] = {{2, extent}};
        g.matmul({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, nin, 2, {run, 1}, dt);
        const std::vector<float> y = read(g, *yb, nin * 2);
        for (size_t r = 0; r < 2; ++r)
            for (size_t b = 0; b < nin / 32; ++b) {
                float d;
                int16_t q[32];
                twin_rule(x.data() + r * nin + b * 32, d, q, L);
                for (size_t j = 0; j < 32; ++j) {
                    const float want = d * (float)q[j];
                    rule = rule && std::memcmp(&y[r * nin + b * 32 + j], &want, 4) == 0;
                }
            }
    }
    require(rule, "the " + form + " twin is its rule, through the row kernel and the tile");
    // Products against a double oracle on the twin, rows 4096 wide, generated and prompt rows.
    const size_t width = 4096, nout = 40, rows = 21;
    const std::vector<uint8_t> m = q8_matrix(width, nout, 33);
    const std::vector<float> xs = row_classes::values(width * rows, 34);
    auto mb = g.adopt(m.data(), m.size()), xsb = g.adopt(xs.data(), xs.size() * 4), ys = g.alloc(nout * rows * 4);
    std::vector<std::vector<float>> twin_d(rows, std::vector<float>(width / 32));
    std::vector<std::vector<int16_t>> twin_q(rows, std::vector<int16_t>(width));
    for (size_t r = 0; r < rows; ++r)
        for (size_t b = 0; b < width / 32; ++b) twin_rule(xs.data() + r * width + b * 32, twin_d[r][b], twin_q[r].data() + b * 32, L);
    for (size_t extent : {size_t(1), size_t(2)}) {
        const RowRun run[1] = {{rows, extent}};
        g.matmul({quant::GGML_TYPE_Q8_0, {mb.get(), 0}}, {xsb.get(), 0}, {ys.get(), 0}, width, nout, rows, {run, 1}, dt);
        const std::vector<float> y = read(g, *ys, nout * rows);
        bool close_ok = true;
        for (size_t r = 0; r < rows; ++r)
            for (size_t o = 0; o < nout; ++o) {
                double sum = 0.0, mag = 0.0;
                for (size_t b = 0; b < width / 32; ++b) {
                    const uint8_t* block = m.data() + (o * (width / 32) + b) * 34;
                    const double dw = f16_to_f32((uint16_t)(block[0] | block[1] << 8));
                    long isum = 0;
                    for (size_t j = 0; j < 32; ++j) isum += (long)(int8_t)block[2 + j] * twin_q[r][b * 32 + j];
                    sum += dw * twin_d[r][b] * (double)isum;
                    mag += std::fabs(dw * twin_d[r][b] * (double)isum);
                }
                close_ok = close_ok && std::fabs(y[r * nout + o] - sum) <= 1e-6 * mag + 1e-30;
            }
        require(close_ok, std::string("the ") + (extent == 1 ? "row kernel" : "tile") + " within 1e-6 of a double sum over the " + form + " twin");
    }
    // A group of three projections of one X in one tile call, its inner dimension split for a prompt of 21 rows, each projection within 1e-6 of the double sum over the twin.
    {
        const size_t outs[3] = {40, 104, 64};
        std::vector<std::vector<uint8_t>> gm;
        std::vector<BufferPtr> gw, gy;
        for (size_t p = 0; p < 3; ++p) {
            gm.push_back(q8_matrix(width, outs[p], 81 + (uint32_t)p));
            gw.push_back(g.adopt(gm[p].data(), gm[p].size()));
            gy.push_back(g.alloc(outs[p] * rows * 4));
        }
        const RowRun run[1] = {{rows, size_t(21)}};
        g.matmul_group({Projection({quant::GGML_TYPE_Q8_0, {gw[0].get(), 0}}, {gy[0].get(), 0}, outs[0]),
                        Projection({quant::GGML_TYPE_Q8_0, {gw[1].get(), 0}}, {gy[1].get(), 0}, outs[1]),
                        Projection({quant::GGML_TYPE_Q8_0, {gw[2].get(), 0}}, {gy[2].get(), 0}, outs[2])},
                       {xsb.get(), 0}, width, rows, {run, 1}, dt);
        bool group_ok = true;
        for (size_t p = 0; p < 3; ++p) {
            const std::vector<float> y = read(g, *gy[p], outs[p] * rows);
            for (size_t r = 0; r < rows; ++r)
                for (size_t o = 0; o < outs[p]; ++o) {
                    double sum = 0.0, mag = 0.0;
                    for (size_t b = 0; b < width / 32; ++b) {
                        const uint8_t* block = gm[p].data() + (o * (width / 32) + b) * 34;
                        const double dw = f16_to_f32((uint16_t)(block[0] | block[1] << 8));
                        long isum = 0;
                        for (size_t j = 0; j < 32; ++j) isum += (long)(int8_t)block[2 + j] * twin_q[r][b * 32 + j];
                        sum += dw * twin_d[r][b] * (double)isum;
                        mag += std::fabs(dw * twin_d[r][b] * (double)isum);
                    }
                    group_ok = group_ok && std::fabs(y[r * outs[p] + o] - sum) <= 1e-6 * mag + 1e-30;
                }
        }
        require(group_ok, form + ": a group of three projections in one split tile call within 1e-6 of a double sum over the twin");
    }
    auto y1 = g.alloc(nout * 4);
    // Every decode column of 1 to 64 generated rows, up to four launches of 16, is the column alone, bit for bit.
    // The residual add and a group of three projections are held so at counts either side of each launch's edge.
    {
        // 37 outputs, which neither two nor four divides, so each build's last wave or block holds rows past the end, which it must not store.
        const size_t cols = 64, dn = 37;
        bool alone = true, added = true, grouped = true;
        for (size_t w : {size_t(4096), size_t(1280), size_t(1312)}) {
            const std::vector<uint8_t> mw = q8_matrix(w, dn, 61);
            const std::vector<float> xw = row_classes::values(w * cols, 62), base = row_classes::values(dn * cols, 63);
            auto mwb = g.adopt(mw.data(), mw.size()), xwb = g.adopt(xw.data(), xw.size() * 4);
            auto yw = g.alloc(dn * cols * 4), ya = g.alloc(dn * cols * 4), yb = g.alloc(dn * cols * 4), yc = g.alloc(dn * cols * 4);
            const WeightView wv{quant::GGML_TYPE_Q8_0, {mwb.get(), 0}};
            std::vector<std::vector<float>> one(cols), one_added(cols);
            for (size_t r = 0; r < cols; ++r) {
                const RowRun run[1] = {{1, 1}};
                g.matmul(wv, {xwb.get(), r * w}, {y1.get(), 0}, w, dn, 1, {run, 1}, dt);
                one[r] = read(g, *y1, dn);
                g.write(*y1, 0, base.data() + r * dn, dn * 4);
                g.matmul_add(wv, {xwb.get(), r * w}, {y1.get(), 0}, w, dn, 1, {run, 1}, dt);
                one_added[r] = read(g, *y1, dn);
            }
            for (size_t n = 1; n <= cols; ++n) {
                const RowRun run[1] = {{n, 1}};
                g.matmul(wv, {xwb.get(), 0}, {yw.get(), 0}, w, dn, n, {run, 1}, dt);
                const std::vector<float> y = read(g, *yw, dn * n);
                for (size_t r = 0; r < n; ++r) alone = alone && std::memcmp(y.data() + r * dn, one[r].data(), dn * 4) == 0;
                // The same rows as n sequences' runs of one generated row each, as a decode pass of n sequences gives them.
                std::vector<RowRun> each(n);
                for (size_t r = 0; r < n; ++r) each[r] = {r + 1, 1};
                g.matmul(wv, {xwb.get(), 0}, {yw.get(), 0}, w, dn, n, {each.data(), n}, dt);
                const std::vector<float> ys = read(g, *yw, dn * n);
                for (size_t r = 0; r < n; ++r) alone = alone && std::memcmp(ys.data() + r * dn, one[r].data(), dn * 4) == 0;
            }
            for (size_t n : {size_t(1), size_t(2), size_t(3), size_t(15), size_t(16), size_t(17), size_t(31), size_t(32), size_t(33), size_t(48), size_t(49), size_t(63), size_t(64)}) {
                const RowRun run[1] = {{n, 1}};
                g.write(*ya, 0, base.data(), dn * n * 4);
                g.matmul_add(wv, {xwb.get(), 0}, {ya.get(), 0}, w, dn, n, {run, 1}, dt);
                const std::vector<float> y = read(g, *ya, dn * n);
                for (size_t r = 0; r < n; ++r) added = added && std::memcmp(y.data() + r * dn, one_added[r].data(), dn * 4) == 0;
                g.matmul_group({Projection(wv, {yw.get(), 0}, dn), Projection(wv, {yb.get(), 0}, dn), Projection(wv, {yc.get(), 0}, dn)},
                               {xwb.get(), 0}, w, n, {run, 1}, dt);
                for (BufferPtr* out : {&yw, &yb, &yc}) {
                    const std::vector<float> yg = read(g, **out, dn * n);
                    for (size_t r = 0; r < n; ++r) grouped = grouped && std::memcmp(yg.data() + r * dn, one[r].data(), dn * 4) == 0;
                }
            }
        }
        require(alone, form + ": every decode column of 1 to 64 generated rows is the column alone, bit for bit, as one run and as one run a row, rows 4096, 1280 and 1312 wide (41 blocks, the int8 class's quarter layout)");
        require(added, form + ": every decode column of the residual add at 1 to 64 rows is the column alone, bit for bit");
        require(grouped, form + ": every decode column of a group of three projections at 1 to 64 rows is the column alone, bit for bit");
    }
    // A row gives the same bits whatever rows a wave the call's output count takes: the first 37 rows of one matrix in calls of 37 to 16384 outputs, at 1 to 16 columns in one launch, 1280 wide and 1312 (the int8 quarter layout).
    {
        const size_t big = 16384, head = 37, cols = 16;
        bool same = true;
        for (size_t w : {size_t(1280), size_t(1312)}) {
            const std::vector<uint8_t> mw = q8_matrix(w, big, 67);
            const std::vector<float> xw = row_classes::values(w * cols, 68);
            auto mwb = g.adopt(mw.data(), mw.size()), xwb = g.adopt(xw.data(), xw.size() * 4), yw = g.alloc(big * cols * 4);
            const WeightView wv{quant::GGML_TYPE_Q8_0, {mwb.get(), 0}};
            for (size_t n = 1; n <= cols; ++n) {
                const RowRun run[1] = {{n, 1}};
                std::vector<float> first;
                for (size_t nout : {head, size_t(1024), size_t(2048), size_t(3072), size_t(4096), size_t(6144), size_t(8192), size_t(12288), big}) {
                    g.matmul(wv, {xwb.get(), 0}, {yw.get(), 0}, w, nout, n, {run, 1}, dt);
                    const std::vector<float> y = read(g, *yw, nout * n);
                    std::vector<float> rows;
                    for (size_t r = 0; r < n; ++r) rows.insert(rows.end(), y.begin() + r * nout, y.begin() + r * nout + head);
                    if (first.empty()) first = rows;
                    same = same && std::memcmp(rows.data(), first.data(), rows.size() * 4) == 0;
                }
            }
        }
        require(same, form + ": a decode row gives the same bits in calls of 37 to 16384 outputs, whatever rows a wave they take, at 1 to 16 columns");
    }
    // A decode group of three different projections in one launch gives each projection's own call, bit for bit; 1248 wide takes the int8 quarter layout.
    {
        const size_t outs[3] = {41, 104, 63};
        bool group_ok = true;
        for (size_t w : {size_t(1280), size_t(1248)}) {
            const std::vector<float> xw = row_classes::values(w * 17, 91);
            auto xwb = g.adopt(xw.data(), xw.size() * 4);
            std::vector<std::vector<uint8_t>> gm;
            std::vector<BufferPtr> gw, gy, ys;
            for (size_t p = 0; p < 3; ++p) {
                gm.push_back(q8_matrix(w, outs[p], 92 + (uint32_t)p));
                gw.push_back(g.adopt(gm[p].data(), gm[p].size()));
                gy.push_back(g.alloc(outs[p] * 17 * 4));
                ys.push_back(g.alloc(outs[p] * 17 * 4));
            }
            for (size_t n : {size_t(1), size_t(2), size_t(17)}) {
                const RowRun run[1] = {{n, 1}};
                for (size_t p = 0; p < 3; ++p) g.matmul({quant::GGML_TYPE_Q8_0, {gw[p].get(), 0}}, {xwb.get(), 0}, {ys[p].get(), 0}, w, outs[p], n, {run, 1}, dt);
                g.matmul_group({Projection({quant::GGML_TYPE_Q8_0, {gw[0].get(), 0}}, {gy[0].get(), 0}, outs[0]),
                                Projection({quant::GGML_TYPE_Q8_0, {gw[1].get(), 0}}, {gy[1].get(), 0}, outs[1]),
                                Projection({quant::GGML_TYPE_Q8_0, {gw[2].get(), 0}}, {gy[2].get(), 0}, outs[2])},
                               {xwb.get(), 0}, w, n, {run, 1}, dt);
                for (size_t p = 0; p < 3; ++p) {
                    const std::vector<float> a = read(g, *gy[p], outs[p] * n), b = read(g, *ys[p], outs[p] * n);
                    group_ok = group_ok && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
                }
            }
        }
        require(group_ok, form + ": a decode group of three different projections in one launch is each projection's own call, bit for bit, at 1, 2 and 17 rows");
    }
    // DeepSeek-V4.1's query and window projections, 1280 and 512 rows, and a third of 1024, as two and three projections of one decode call on rows across the step rule's edges.
    // At one column the three take two rows a wave where the two take one, and each projection is its own call at 1 and 2 columns; a prompt's tile splits by the call's outputs, so a prompt group is not held to it.
    {
        const size_t outs[3] = {1280, 512, 1024};
        bool group_ok = true;
        for (size_t w : {size_t(1280), size_t(5120), size_t(6144)}) {
            const std::vector<float> xw = row_classes::values(w * 17, 93);
            auto xwb = g.adopt(xw.data(), xw.size() * 4);
            std::vector<BufferPtr> gw, gy, ys;
            for (size_t p = 0; p < 3; ++p) {
                const std::vector<uint8_t> m = q8_matrix(w, outs[p], 94 + (uint32_t)p);
                gw.push_back(g.adopt(m.data(), m.size()));
                gy.push_back(g.alloc(outs[p] * 17 * 4));
                ys.push_back(g.alloc(outs[p] * 17 * 4));
            }
            const auto proj = [&](size_t p, const BufferPtr& y) { return Projection({quant::GGML_TYPE_Q8_0, {gw[p].get(), 0}}, {y.get(), 0}, outs[p]); };
            for (size_t nproj : {size_t(2), size_t(3)})
                for (const auto& [n, extent] : std::vector<std::pair<size_t, size_t>>{{1, 1}, {2, 1}}) {
                    const RowRun run[1] = {{n, extent}};
                    for (size_t p = 0; p < nproj; ++p) g.matmul({quant::GGML_TYPE_Q8_0, {gw[p].get(), 0}}, {xwb.get(), 0}, {ys[p].get(), 0}, w, outs[p], n, {run, 1}, dt);
                    if (nproj == 2) g.matmul_group({proj(0, gy[0]), proj(1, gy[1])}, {xwb.get(), 0}, w, n, {run, 1}, dt);
                    else g.matmul_group({proj(0, gy[0]), proj(1, gy[1]), proj(2, gy[2])}, {xwb.get(), 0}, w, n, {run, 1}, dt);
                    for (size_t p = 0; p < nproj; ++p) {
                        const std::vector<float> a = read(g, *gy[p], outs[p] * n), b = read(g, *ys[p], outs[p] * n);
                        group_ok = group_ok && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
                    }
                }
        }
        require(group_ok, form + ": groups of 1280 and 512 rows, and of a third of 1024, are each projection's own call, bit for bit, at 1 and 2 columns");
    }
    // A prompt row gives the same bits in calls of 1 to 21 rows and of 63 to 65, 128 and 130, which cross the tile's 64 rows, over 100 outputs, which end inside its 64.
    {
        const size_t pn = 130, po = 100;
        const std::vector<uint8_t> mp = q8_matrix(width, po, 71);
        const std::vector<float> xp = row_classes::values(width * pn, 72);
        auto mpb = g.adopt(mp.data(), mp.size()), xpb = g.adopt(xp.data(), xp.size() * 4), yp = g.alloc(po * pn * 4), yp1 = g.alloc(po * 4);
        const WeightView wv{quant::GGML_TYPE_Q8_0, {mpb.get(), 0}};
        std::vector<std::vector<float>> alone(pn);
        for (size_t r = 0; r < pn; ++r) {
            const RowRun run[1] = {{1, 2}};
            g.matmul(wv, {xpb.get(), r * width}, {yp1.get(), 0}, width, po, 1, {run, 1}, dt);
            alone[r] = read(g, *yp1, po);
        }
        bool tiled = true;
        std::vector<size_t> counts;
        for (size_t n = 1; n <= 21; ++n) counts.push_back(n);
        for (size_t n : {size_t(63), size_t(64), size_t(65), size_t(128), size_t(130)}) counts.push_back(n);
        for (size_t n : counts) {
            const RowRun run[1] = {{n, 2}};
            g.matmul(wv, {xpb.get(), 0}, {yp.get(), 0}, width, po, n, {run, 1}, dt);
            const std::vector<float> y = read(g, *yp, po * n);
            for (size_t r = 0; r < n; ++r) tiled = tiled && std::memcmp(y.data() + r * po, alone[r].data(), po * 4) == 0;
        }
        require(tiled, form + ": a prompt row gives the same bits in calls of 1 to 130 rows across the tile's edges");
    }
    // A matrix of an odd number of blocks, 65 outputs of 3 blocks adopted alone, so its last block starts on a word and the tile's last word load of it runs past the matrix: each prompt row the bits of that row alone.
    {
        const size_t sw = 96, so = 65, sn = 70;
        const std::vector<uint8_t> ms = q8_matrix(sw, so, 73);
        const std::vector<float> xs = row_classes::values(sw * sn, 74);
        auto msb = g.adopt(ms.data(), ms.size()), xsb2 = g.adopt(xs.data(), xs.size() * 4), ysn = g.alloc(so * sn * 4), ys1 = g.alloc(so * 4);
        const WeightView wv{quant::GGML_TYPE_Q8_0, {msb.get(), 0}};
        bool edge = true;
        const RowRun all[1] = {{sn, 2}};
        g.matmul(wv, {xsb2.get(), 0}, {ysn.get(), 0}, sw, so, sn, {all, 1}, dt);
        const std::vector<float> y = read(g, *ysn, so * sn);
        for (size_t r = 0; r < sn; ++r) {
            const RowRun run[1] = {{1, 2}};
            g.matmul(wv, {xsb2.get(), r * sw}, {ys1.get(), 0}, sw, so, 1, {run, 1}, dt);
            edge = edge && std::memcmp(y.data() + r * so, read(g, *ys1, so).data(), so * 4) == 0;
        }
        // The same matrix with room after it in its buffer gives the same bits, so the load past its end reads nothing that reaches a sum.
        std::vector<uint8_t> roomy = ms;
        roomy.resize(ms.size() + 64, 0xa5);
        auto rb = g.adopt(roomy.data(), roomy.size());
        g.matmul({quant::GGML_TYPE_Q8_0, {rb.get(), 0}}, {xsb2.get(), 0}, {ysn.get(), 0}, sw, so, sn, {all, 1}, dt);
        edge = edge && std::memcmp(read(g, *ysn, so * sn).data(), y.data(), so * sn * 4) == 0;
        require(edge, form + ": a prompt row of a matrix whose last block ends inside a word gives the bits of that row alone and of the matrix with room after it");
    }
    // The tall build gives the 64-output build's bits, a whole matrix against slices of the same inner split (docs/src/backends-gpu.md).
    // The split and the build follow the device's units and profile, so a shape counts only where whole and slice split alike, and one shape must set the tall build against the 64-output one.
    const DeviceProfile prof = backend::profile_for(caps);
    const auto tiles_of = [](size_t rows) { return (std::min<size_t>(rows, 512) + 63) / 64; };
    const auto kper_of = [&](size_t n, size_t tw, size_t tr) { return backend::split_blocks(prof, caps, (n + 63) / 64 * tiles_of(tr), tw / 32); };
    const auto tall_of = [&](size_t n, size_t tw, size_t tr) {
        return backend::tile_rows_for(caps, prof, 64, 64, 128, n, tiles_of(tr), tw, dt == Dtype::int8 ? prof.qtile_tall_from_8bit : prof.qtile_tall_from, dt == Dtype::int8) == 128;
    };
    const auto meets = [&](const std::array<size_t, 4>& s) { return kper_of(s[2], s[0], s[1]) == kper_of(s[3], s[0], s[1]) && tall_of(s[2], s[0], s[1]) != tall_of(s[3], s[0], s[1]); };
    std::vector<std::array<size_t, 4>> shapes = {{512, 70, 3940, 100}, {512, 70, 3000, 100}, {4096, 520, 5860, 3840}, {4128, 520, 5860, 3840}, {4096, 70, 3776, 3072}};
    // The fixed shapes meet that only on some numbers of compute units, so where none does, each width adds the first slice and whole, both ending inside a tile, that meet it on this device.
    for (const std::array<size_t, 2> base : {std::array<size_t, 2>{512, 70}, {4096, 520}}) {
        if (std::any_of(shapes.begin(), shapes.end(), meets)) break;
        size_t tall = 2;
        while (tall <= 8192 && !tall_of(tall * 128 - 28, base[0], base[1])) ++tall;
        for (size_t ms = 1; ms < tall && tall <= 8192 && !meets(shapes.back()); ++ms)
            for (size_t m = tall; m < tall + 64 && !meets(shapes.back()); ++m)
                if (meets({base[0], base[1], m * 128 - 28, ms * 128 - 28})) shapes.push_back({base[0], base[1], m * 128 - 28, ms * 128 - 28});
    }
    bool tall_met = false;
    // The tall build is a generic one: where a matrix-unit tile takes the call (gfx12) it keeps the 64-output grid, so this check runs on the generic kernels.
    g.generic_kernels(true);
    for (const std::array<size_t, 4>& shape : shapes) {
        const size_t tw = shape[0], tr = shape[1], tn = shape[2], slice = shape[3];
        if (kper_of(tn, tw, tr) != kper_of(slice, tw, tr)) continue;
        tall_met = tall_met || tall_of(tn, tw, tr) != tall_of(slice, tw, tr);
        const std::vector<uint8_t> mt = q8_matrix(tw, tn, 91);
        const std::vector<float> xt = row_classes::values(tw * tr, 92);
        const size_t row_bytes = tw / 32 * 34;
        auto mtb = g.adopt(mt.data(), mt.size()), xtb = g.adopt(xt.data(), xt.size() * 4), yt = g.alloc(tn * tr * 4), ys = g.alloc(slice * tr * 4);
        const RowRun run[1] = {{tr, tr}};
        launches(g);
        g.matmul({quant::GGML_TYPE_Q8_0, {mtb.get(), 0}}, {xtb.get(), 0}, {yt.get(), 0}, tw, tn, tr, {run, 1}, dt);
        // The profile's rule, not the kernel table, says which build runs, so a class that should take the tall build fails here without it.
        // A CUDA device from sm_80 runs the 16-bit tile of either height as byte planes on its tensor cores, the same grid and bits.
        const std::map<std::string, size_t> ran = launches(g);
        const bool planes = dt != Dtype::int8 && (ran.count("llmx_q8_0_tile16_mma") || ran.count("llmx_q8_0_tile16_mma_tall"));
        const std::string tall_build = dt == Dtype::int8 ? "llmx_q8_0_tile8_tall" : planes ? "llmx_q8_0_tile16_mma_tall" : "llmx_q8_0_tile16_tall";
        require((ran.count(tall_build) > 0) == tall_of(tn, tw, tr), form + ": a " + std::to_string(tn) + "-output matrix " + std::to_string(tw) + " wide takes " + tall_build + " exactly where the profile's rule sets it");
        const std::vector<float> whole = read(g, *yt, tn * tr);
        bool same = true;
        for (size_t first : {size_t(0), tn - slice}) {
            const std::vector<uint8_t> part(mt.begin() + first * row_bytes, mt.begin() + (first + slice) * row_bytes);
            auto pb = g.adopt(part.data(), part.size());
            g.matmul({quant::GGML_TYPE_Q8_0, {pb.get(), 0}}, {xtb.get(), 0}, {ys.get(), 0}, tw, slice, tr, {run, 1}, dt);
            const std::vector<float> y = read(g, *ys, slice * tr);
            for (size_t r = 0; r < tr; ++r) same = same && std::memcmp(y.data() + r * slice, whole.data() + r * tn + first, slice * 4) == 0;
        }
        require(same, form + ": the tall tile's outputs are the 64-output tile's bits, at the matrix's start and at its end inside a partial tile");
    }
    g.generic_kernels(false);
    require(tall_met, form + ": a shape of one inner split sets the tall tile against the 64-output tile on this device");
    // The twin's layout: a prompt's rows block-major, padded to an odd multiple of 4 rows, give the bits of the same rows laid row after row, which a call of more regions than the layout holds takes.
    // Row counts either side of each padding step (4, 12, 20) and of a 64-row tile, final tiles cut short, the tall build at 261 and 520 rows, and runs of both kernels side by side, a prompt's region after a row kernel's.
    for (const size_t lw : {size_t(512), size_t(4096)}) {
        const size_t lo = lw == 512 ? 200 : 5860;
        const std::vector<uint8_t> ml = q8_matrix(lw, lo, 95);
        auto mlb = g.adopt(ml.data(), ml.size());
        const WeightView wl{quant::GGML_TYPE_Q8_0, {mlb.get(), 0}};
        const std::vector<size_t> counts = lw == 512 ? std::vector<size_t>{1, 4, 5, 12, 13, 20, 21, 63, 64, 65, 70, 129} : std::vector<size_t>{261, 520};
        bool flat = true, mixed = true;
        for (const size_t n : counts) {
            // xa: the prompt's n rows and 8 more; xo: 3 generated rows, 2 more and a prompt of 5; xm: xo's first 3, the prompt's n, then xo's other 7.
            const std::vector<float> xa = row_classes::values(lw * (n + 8), 96 + (uint32_t)n), xo = row_classes::values(lw * 10, 97);
            std::vector<float> xm(xo.begin(), xo.begin() + 3 * lw);
            xm.insert(xm.end(), xa.begin(), xa.begin() + n * lw);
            xm.insert(xm.end(), xo.begin() + 3 * lw, xo.end());
            auto xab = g.adopt(xa.data(), xa.size() * 4), xob = g.adopt(xo.data(), xo.size() * 4), xmb = g.adopt(xm.data(), xm.size() * 4);
            auto ya = g.alloc(lo * (n + 8) * 4), ym = g.alloc(lo * (n + 10) * 4), yo = g.alloc(lo * 5 * 4);
            const RowRun alone[1] = {{n, n}};
            g.matmul(wl, {xab.get(), 0}, {ya.get(), 0}, lw, lo, n, {alone, 1}, dt);
            const std::vector<float> a = read(g, *ya, lo * n);
            // Nine regions: the prompt, then single rows of the row kernel and the tile in turn.
            std::vector<RowRun> nine = {{n, n}};
            for (size_t i = 1; i <= 8; ++i) nine.push_back({n + i, i % 2 ? size_t(1) : size_t(3)});
            g.matmul(wl, {xab.get(), 0}, {ya.get(), 0}, lw, lo, n + 8, {nine.data(), nine.size()}, dt);
            flat = flat && std::memcmp(read(g, *ya, lo * n).data(), a.data(), lo * n * 4) == 0;
            const RowRun four_runs[4] = {{3, 1}, {3 + n, n}, {5 + n, 1}, {10 + n, 7}};
            g.matmul(wl, {xmb.get(), 0}, {ym.get(), 0}, lw, lo, n + 10, {four_runs, 4}, dt);
            const std::vector<float> m4 = read(g, *ym, lo * (n + 10));
            mixed = mixed && std::memcmp(m4.data() + 3 * lo, a.data(), lo * n * 4) == 0;
            // Two prompts side by side, which share a tile call where their splits match, give each prompt's bits alone.
            const RowRun two[2] = {{n, n}, {n + 8, 8}};
            g.matmul(wl, {xab.get(), 0}, {ya.get(), 0}, lw, lo, n + 8, {two, 2}, dt);
            const std::vector<float> a2 = read(g, *ya, lo * (n + 8));
            const RowRun eight[1] = {{8, 8}};
            g.matmul(wl, {xab.get(), n * lw}, {ym.get(), 0}, lw, lo, 8, {eight, 1}, dt);
            mixed = mixed && std::memcmp(a2.data(), a.data(), lo * n * 4) == 0 && std::memcmp(a2.data() + n * lo, read(g, *ym, lo * 8).data(), lo * 8 * 4) == 0;
            // Each other run alone gives its rows' bits.
            struct Part { size_t row, rows, extent, at; };
            for (const Part p : {Part{0, 3, 1, 0}, Part{3, 2, 1, 3 + n}, Part{5, 5, 7, 5 + n}}) {
                const RowRun run[1] = {{p.rows, p.extent}};
                g.matmul(wl, {xob.get(), p.row * lw}, {yo.get(), 0}, lw, lo, p.rows, {run, 1}, dt);
                mixed = mixed && std::memcmp(read(g, *yo, lo * p.rows).data(), m4.data() + p.at * lo, lo * p.rows * 4) == 0;
            }
        }
        require(flat, form + ": a prompt's rows read block-major give the bits of the same rows read row after row, rows " + std::to_string(lw) + " wide");
        require(mixed, form + ": runs of the row kernel and the tile side by side give each run's bits alone, rows " + std::to_string(lw) + " wide");
    }
    // Every pair of extents of one class: the same bits through a Q8_0 product in this class.
    std::vector<std::vector<float>> out;
    const size_t four = 4;
    for (size_t e : row_classes::kExtents) {
        const RowRun run[1] = {{four, e}};
        g.matmul({quant::GGML_TYPE_Q8_0, {mb.get(), 0}}, {xsb.get(), 0}, {ys.get(), 0}, width, nout, four, {run, 1}, dt);
        out.push_back(read(g, *ys, nout * four));
    }
    require(row_classes::same_within_classes(g, out, "a Q8_0 product, " + form) > 0, "the row-class check compared pairs, " + form);
}


// llmx_delta_step_row against llmx_delta_step, bit for bit: one-row views run alone, which take the row kernel on 64-lane waves, and again beside views of two rows, which send the launch to the twin.
// It covers the tensor-width 2 and 4 shards, forms 0 to 3, 1 to 64 views of distinct rows, fresh and held histories, in place and to another slot, and which kernel ran; 64 views leave no room for a two-row view and are held to the base's ops.
inline void delta_step_row_bits(Backend& g, const DeviceCaps& caps, const Launches& launches, const Require& require) {
    using namespace backend;
    const auto same = [](const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0; };
    struct Shape {
        size_t hk, hv, nin;
    };
    const size_t kd = 128, vd = 128, hist[5] = {1, 2, 3, 100, 7};
    const auto times = [](const std::map<std::string, size_t>& m, const char* k) { const auto it = m.find(k); return it == m.end() ? size_t(0) : it->second; };
    size_t cases = 0, row_launches = 0, twin_launches = 0;
    for (const Shape& sp : {Shape{4, 12, 640}, Shape{8, 24, 2560}}) {
        const StateShape sh{sp.hk, sp.hv, kd, vd};
        const size_t C = sh.channels(), V = sp.hv * vd, E = sp.nin, F = sh.slot_floats();
        const std::vector<uint8_t> wqkv = q8_matrix(E, C, 401), wgate = q8_matrix(E, V, 402), wa8 = q8_matrix(E, sp.hv, 412), wb8 = q8_matrix(E, sp.hv, 413);
        const std::vector<float> wa = row_classes::values(sp.hv * E, 404, 0.02f), wb = row_classes::values(sp.hv * E, 405, 0.02f);
        std::vector<uint16_t> wa16(wa.size());
        for (size_t i = 0; i < wa.size(); ++i) wa16[i] = f32_to_bf16(wa[i]);
        std::vector<float> a = row_classes::values(sp.hv, 406, 1.0f), dt = row_classes::values(sp.hv, 407, 0.5f), nw = row_classes::values(vd, 408, 1.0f), cw = row_classes::values(C * kConvTaps, 409, 0.5f);
        for (float& v : a) v = -std::fabs(v) - 0.05f;
        auto qb = g.adopt(wqkv.data(), wqkv.size()), gb = g.adopt(wgate.data(), wgate.size()), ab = g.adopt(wa.data(), wa.size() * 4), bb = g.adopt(wb.data(), wb.size() * 4), ab8 = g.adopt(wa8.data(), wa8.size()),
             bb8 = g.adopt(wb8.data(), wb8.size()), ab16 = g.adopt(wa16.data(), wa16.size() * 2), ap = g.adopt(a.data(), a.size() * 4), db = g.adopt(dt.data(), dt.size() * 4), nb = g.adopt(nw.data(), nw.size() * 4),
             cb = g.adopt(cw.data(), cw.size() * 4);
        for (const size_t n : {size_t(1), size_t(2), size_t(4), size_t(8), size_t(64)})
            for (int form = 0; form < 4; ++form)
                for (const bool fresh : {true, false})
                    for (const bool in_place : {true, false}) {
                        // The fewest two-row views beside the n that fill half the compute units, as delta_holds asks of a launch of several rows a view; none where 64 views leave no room.
                        size_t extra = 1;
                        while (2 * (n + extra) * sp.hv < caps.compute_units) ++extra;
                        if (n + extra > 64) extra = 0;
                        const size_t total = n + extra, rows = n + 2 * extra, slots = 2 * total;
                        const bool q8 = form == 1 || form == 2, bf = form == 3;
                        const Dtype dt_ = form == 1 ? Dtype::f32 : form == 2 ? Dtype::int8 : Dtype::f16;
                        const NormGate ng = form % 2 ? NormGate::silu : NormGate::sigmoid;
                        const std::string at = std::to_string(sp.hv) + "/" + std::to_string(sp.hk) + " heads, " + std::to_string(n) + " views, form " + std::to_string(form) + (fresh ? ", fresh" : ", held") +
                                               (in_place ? ", in place" : ", two slots");
                        const std::vector<float> mixed = row_classes::values(rows * E, 420 + (uint32_t)n, 1.0f), state = row_classes::values(slots * F, 410, 0.1f);
                        auto mb = g.adopt(mixed.data(), mixed.size() * 4);
                        struct Arm {
                            std::unique_ptr<StateStorage> st;
                            BufferPtr raw, conv, gate, ab, out;
                        };
                        Arm arm[2];
                        std::map<std::string, size_t> ran[2];
                        for (int k = 0; k < 2; ++k) {
                            // Arm 0 is the one-row views alone; arm 1 the same views with the two-row views after them, or the base's ops where there are none.
                            const size_t nv = k ? total : n, nr = k ? rows : n;
                            arm[k] = Arm{g.state_alloc(1, slots, sh), g.alloc(rows * C * 4), g.alloc(rows * C * 4), g.alloc(rows * V * 4), g.alloc(2 * rows * sp.hv * 4), g.alloc(rows * V * 4)};
                            g.write(arm[k].st->layer(0), 0, state.data(), state.size() * 4);
                            std::vector<StateView> views;
                            std::vector<RowRun> runs;
                            for (size_t v = 0; v < nv; ++v) views.push_back(StateView{arm[k].st.get(), v, in_place ? v : total + v, v < n ? fresh ? 0 : hist[v % 5] : 2, v < n ? size_t(1) : size_t(2)});
                            for (size_t r = 0; r < nr; ++r) runs.push_back(RowRun{r + 1, 1});
                            const DeltaStep d{Projection{{quant::GGML_TYPE_Q8_0, {qb.get(), 0}}, {arm[k].raw.get(), 0}, C},
                                              Projection{{quant::GGML_TYPE_Q8_0, {gb.get(), 0}}, {arm[k].gate.get(), 0}, V},
                                              Projection{{q8 ? quant::GGML_TYPE_Q8_0 : bf ? quant::GGML_TYPE_BF16 : quant::GGML_TYPE_F32, {q8 ? ab8.get() : bf ? ab16.get() : ab.get(), 0}}, {arm[k].ab.get(), 0}, sp.hv},
                                              Projection{{q8 ? quant::GGML_TYPE_Q8_0 : quant::GGML_TYPE_F32, {q8 ? bb8.get() : bb.get(), 0}}, {arm[k].ab.get(), rows * sp.hv}, sp.hv},
                                              {cb.get(), 0}, {ap.get(), 0}, {db.get(), 0}, {nb.get(), 0}, {arm[k].conv.get(), 0}, {arm[k].out.get(), 0}, 1e-6f, ng};
                            launches(g);
                            if (k && !extra) g.Backend::delta_step(d, {mb.get(), 0}, E, nr, 0, views.data(), nv, RowRuns{runs.data(), nr}, dt_);
                            else g.delta_step(d, {mb.get(), 0}, E, nr, 0, views.data(), nv, RowRuns{runs.data(), nr}, dt_);
                            ran[k] = launches(g);
                        }
                        const bool row = caps.subgroup_size == 64;
                        // Views whose whole heads pass the compute units take the build of two blocks a unit (delta_row_two).
                        const bool two = n * sp.hv > caps.compute_units;
                        const char* rk = two ? "llmx_delta_step_row_occ2" : "llmx_delta_step_row";
                        const char* other = two ? "llmx_delta_step_row" : "llmx_delta_step_row_occ2";
                        require(times(ran[0], rk) == (row ? 1u : 0u) && !times(ran[0], other) && times(ran[0], "llmx_delta_step") == (row ? 0u : 1u),
                                std::string(row ? (two ? "views of one row past the compute units are one llmx_delta_step_row_occ2 launch, " : "views of one row are one llmx_delta_step_row launch, ") : "a device without 64-lane waves runs llmx_delta_step, ") + at);
                        require(!times(ran[1], "llmx_delta_step_row") && !times(ran[1], "llmx_delta_step_row_occ2") && times(ran[1], "llmx_delta_step") == (extra ? 1u : 0u), "a launch with a view of two rows is one llmx_delta_step launch, " + at);
                        require(same(read(g, *arm[0].raw, n * C), read(g, *arm[1].raw, n * C)) && same(read(g, *arm[0].gate, n * V), read(g, *arm[1].gate, n * V)), "the qkv and gate rows are the twin's, " + at);
                        require(same(read(g, *arm[0].ab, n * sp.hv), read(g, *arm[1].ab, n * sp.hv)) && same(read(g, *arm[0].ab, n * sp.hv, rows * sp.hv), read(g, *arm[1].ab, n * sp.hv, rows * sp.hv)),
                                "alpha and beta are the twin's, " + at);
                        require(same(read(g, *arm[0].out, n * V), read(g, *arm[1].out, n * V)), "the output is the twin's, " + at);
                        bool st = same(read(g, arm[0].st->layer(0), n * F), read(g, arm[1].st->layer(0), n * F));
                        if (!in_place) st = st && same(read(g, arm[0].st->layer(0), n * F, total * F), read(g, arm[1].st->layer(0), n * F, total * F));
                        require(st, "the views' state slots are the twin's, " + at);
                        ++cases, row_launches += times(ran[0], rk), twin_launches += times(ran[1], "llmx_delta_step");
                    }
    }
    std::printf("delta_step_row_bits: %zu cases compared, %zu llmx_delta_step_row launches, %zu llmx_delta_step launches beside them\n", cases, row_launches, twin_launches);
    std::fflush(stdout);
}

// delta_step of a linear-attention layer against the base calls (Backend::delta_step), bit for bit in every slot both write but the conv, both state slots and the output product.
// It covers the tensor-width shard shapes and other head widths, 1 to 8 rows a view over histories of 0, 1, 2 and 100, one view and three, f32, f16 and int8, F32, Q8_0 and BF16 with F32 alpha and beta, generated rows, and which launches ran.
inline void delta_step_bits(Backend& g, const DeviceCaps& caps, const Launches& launches, const Require& require) {
    using namespace backend;
    const auto same = [](const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0; };
    // Requires the base's bits, and where they differ says at which value first, the step's against the base's.
    const auto equal = [&](const std::vector<float>& base, const std::vector<float>& step, const std::string& what) {
        size_t n = 0;
        while (n < std::min(base.size(), step.size()) && std::memcmp(&base[n], &step[n], sizeof(float)) == 0) ++n;
        const bool ok = same(base, step);
        require(ok, ok ? what : what + "; value " + std::to_string(n) + " of " + std::to_string(base.size()) + " differs first, " + std::to_string(step[n]) + " against " + std::to_string(base[n]));
    };
    const auto throws = [](const std::function<void()>& f) {
        try {
            f();
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    struct Shape {
        size_t hk, hv, kd, vd, nin;
    };
    const Shape shapes[] = {{16, 48, 128, 128, 2560}, {8, 24, 128, 128, 2560}, {8, 16, 128, 128, 2048}, {4, 12, 128, 128, 640}, {2, 6, 128, 128, 640}, {4, 4, 64, 64, 512},
                            {2, 6, 128, 64, 512},     {2, 4, 96, 128, 512},     {3, 6, 4, 4, 256},    {1, 2, 36, 8, 256},   {2, 4, 132, 64, 256},
                            {2, 4, 64, 130, 256},     {2, 4, 64, 66, 256}};
    // Each case is its views' (rows, history) pairs; the last view of a case of several reads slot 0 and writes slot 2, as a verify does.
    const std::vector<std::vector<std::pair<size_t, size_t>>> cases = {{{1, 100}}, {{1, 0}}, {{2, 1}}, {{3, 2}}, {{4, 100}}, {{5, 0}}, {{8, 100}}, {{9, 100}},
                                                                     {{1, 100}, {8, 2}, {3, 0}}, {{6, 1}, {7, 100}, {2, 2}}, {{1, 0}, {1, 0}, {1, 0}}};
    for (const Shape& sp : shapes) {
        const StateShape sh{sp.hk, sp.hv, sp.kd, sp.vd};
        const size_t C = sh.channels(), V = sp.hv * sp.vd, E = sp.nin, slots = 6;
        const bool width = sp.kd <= 128 && sp.kd % 4 == 0 && sp.vd <= 128 && sp.vd % 4 == 0;
        // The base refuses K heads past 128 itself, so a step at that width is refused either way.
        const bool base_runs = sp.kd <= 128;
        const std::vector<uint8_t> wqkv = q8_matrix(E, C, 301), wgate = q8_matrix(E, V, 302), wout = q8_matrix(V % 32 ? 32 : V, 64, 303);
        const std::vector<float> wa = row_classes::values(sp.hv * E, 304, 0.02f), wb = row_classes::values(sp.hv * E, 305, 0.02f);
        const std::vector<uint8_t> wa8 = q8_matrix(E, sp.hv, 312), wb8 = q8_matrix(E, sp.hv, 313);
        std::vector<uint16_t> wa16(wa.size());
        for (size_t i = 0; i < wa.size(); ++i) wa16[i] = f32_to_bf16(wa[i]);
        std::vector<float> a = row_classes::values(sp.hv, 306, 1.0f), dt = row_classes::values(sp.hv, 307, 0.5f), nw = row_classes::values(sp.vd, 308, 1.0f),
                           cw = row_classes::values(C * kConvTaps, 309, 0.5f), state = row_classes::values(slots * sh.slot_floats(), 310, 0.1f);
        for (float& v : a) v = -std::fabs(v) - 0.05f;
        auto qb = g.adopt(wqkv.data(), wqkv.size()), gb = g.adopt(wgate.data(), wgate.size()), ob = g.adopt(wout.data(), wout.size());
        auto ab = g.adopt(wa.data(), wa.size() * 4), bb = g.adopt(wb.data(), wb.size() * 4), ab8 = g.adopt(wa8.data(), wa8.size()), bb8 = g.adopt(wb8.data(), wb8.size()), ab16 = g.adopt(wa16.data(), wa16.size() * 2), ap = g.adopt(a.data(), a.size() * 4), db = g.adopt(dt.data(), dt.size() * 4),
             nb = g.adopt(nw.data(), nw.size() * 4), cb = g.adopt(cw.data(), cw.size() * 4);
        const std::string shape = std::to_string(sp.hv) + "/" + std::to_string(sp.hk) + " heads " + std::to_string(sp.kd) + "x" + std::to_string(sp.vd) + ", " + std::to_string(E) + " wide";
        for (const auto& views_at : cases)
            for (const NormGate ng : {NormGate::sigmoid, NormGate::silu})
            for (Dtype dt_ : {Dtype::f32, Dtype::f16, Dtype::int8})
                for (int form = 0; form < 4; ++form) {
                const bool q8 = form == 1 || form == 2, gen = form == 2, bf = form == 3;
                size_t rows = 0;
                for (const auto& [nq, len] : views_at) rows += nq;
                std::string at = shape + ", rows";
                for (const auto& [nq, len] : views_at) at += " " + std::to_string(nq) + "@" + std::to_string(len);
                at += std::string(", ") + dtype_name(dt_) + (q8 ? gen ? ", Q8_0 alpha as generated rows" : ", Q8_0 alpha" : bf ? ", BF16 alpha and F32 beta" : "") + (ng == NormGate::silu ? ", SiLU gate" : ", sigmoid gate");
                const std::vector<float> mixed = row_classes::values(rows * E, 311 + (uint32_t)rows, 1.0f);
                auto mb = g.adopt(mixed.data(), mixed.size() * 4);
                struct Arm {
                    std::unique_ptr<StateStorage> st;
                    BufferPtr raw, conv, gate, ab, out, y;
                };
                Arm arm[2];
                std::vector<StateView> views[2];
                DeltaStep step[2];
                for (int k = 0; k < 2; ++k) {
                    arm[k] = Arm{g.state_alloc(1, slots, sh), g.alloc(rows * C * 4), g.alloc(rows * C * 4), g.alloc(rows * V * 4), g.alloc(2 * rows * sp.hv * 4),
                                 g.alloc(rows * V * 4), g.alloc(rows * 64 * 4)};
                    g.write(arm[k].st->layer(0), 0, state.data(), state.size() * 4);
                    size_t v = 0;
                    for (const auto& [nq, len] : views_at) {
                        const bool verify = views_at.size() > 1 && v + 1 == views_at.size();
                        views[k].push_back(StateView{arm[k].st.get(), verify ? 0 : v + 1, verify ? 5 : v + 1, len, nq});
                        ++v;
                    }
                    const Slice alpha{arm[k].ab.get(), 0}, beta{arm[k].ab.get(), rows * sp.hv};
                    step[k] = DeltaStep{Projection{{quant::GGML_TYPE_Q8_0, {qb.get(), 0}}, {arm[k].raw.get(), 0}, C},
                                        Projection{{quant::GGML_TYPE_Q8_0, {gb.get(), 0}}, {arm[k].gate.get(), 0}, V},
                                        Projection{{q8 ? quant::GGML_TYPE_Q8_0 : bf ? quant::GGML_TYPE_BF16 : quant::GGML_TYPE_F32, {q8 ? ab8.get() : bf ? ab16.get() : ab.get(), 0}}, alpha, sp.hv},
                                        Projection{{q8 ? quant::GGML_TYPE_Q8_0 : quant::GGML_TYPE_F32, {q8 ? bb8.get() : bb.get(), 0}}, beta, sp.hv},
                                        {cb.get(), 0}, {ap.get(), 0}, {db.get(), 0}, {nb.get(), 0}, {arm[k].conv.get(), 0}, {arm[k].out.get(), 0}, 1e-6f, ng};
                }
                // A run a view, its extent the view's history and rows, as a decode step or a verify gives them.
                std::vector<RowRun> runs;
                for (const auto& [nq, len] : views_at) runs.push_back(RowRun{(runs.empty() ? 0 : runs.back().end) + nq, len + nq});
                if (gen) {
                    runs.clear();
                    for (size_t r = 0; r < rows; ++r) runs.push_back(RowRun{r + 1, 1});
                }
                const RowRuns rr{runs.data(), runs.size()};
                const auto call = [&](int k) {
                    if (k == 0) g.Backend::delta_step(step[0], {mb.get(), 0}, E, rows, 0, views[0].data(), views[0].size(), rr, dt_);
                    else g.delta_step(step[1], {mb.get(), 0}, E, rows, 0, views[1].data(), views[1].size(), rr, dt_);
                    if (V % 32 == 0) g.matmul({quant::GGML_TYPE_Q8_0, {ob.get(), 0}}, {arm[k].out.get(), 0}, {arm[k].y.get(), 0}, V, 64, rows, rr, dt_);
                };
                launches(g);
                if (!base_runs) {
                    require(throws([&] { call(1); }), "a step past the base's K heads is refused, " + at);
                    launches(g);
                    continue;
                }
                call(0);
                const auto base = launches(g);
                call(1);
                const auto fused = launches(g);
                bool holds = width && views_at.size() <= 64;
                for (const auto& [nq, len] : views_at) holds = holds && nq <= 8;
                // Views of one row each at 128 wide heads take the row kernel on 64-lane waves (backend_core.hpp delta_row), every other step the twin.
                const bool row = rows == views_at.size() && sp.kd == 128 && sp.vd == 128 && caps.subgroup_size == 64;
                // Alpha and beta of every type and class take the fused step, read from the base's products where it has no order of its own for them (row_ops_core.hpp delta_form).
                // Views of several rows take llmx_delta_step where one block a (view, V head) fills half the compute units, or llmx_delta_step_split (V split in 32-column blocks) where that reaches half the compute units.
                const bool split = holds && rows > views_at.size() && sp.vd >= 64 && sp.vd % 32 == 0 && 2 * views_at.size() * sp.hv < caps.compute_units &&
                                   2 * views_at.size() * sp.hv * (sp.vd / 32) >= caps.compute_units && views_at.size() * (sp.hk + sp.hv) <= 4096;
                if (rows > views_at.size() && 2 * views_at.size() * sp.hv < caps.compute_units && !split) holds = false;
                require(!base.count("llmx_delta_step") && !base.count("llmx_delta_step_split"), "the base's delta_step launches no fused kernel, " + at);
                const bool occ2 = row && views_at.size() * sp.hv > caps.compute_units;
                require(fused.count("llmx_delta_step") + fused.count("llmx_delta_step_row") + fused.count("llmx_delta_step_row_occ2") + fused.count("llmx_delta_step_split") == (holds ? 1u : 0u), std::string(holds ? "delta_step is one fused launch, " : "a step outside the limits runs the base's ops, ") + at);
                require(fused.count("llmx_delta_step_row") == (holds && row && !occ2 ? 1u : 0u) && fused.count("llmx_delta_step_row_occ2") == (holds && occ2 ? 1u : 0u),
                        std::string(holds && row ? "one-row views at 128 wide heads take llmx_delta_step_row, or llmx_delta_step_row_occ2 where their heads pass the compute units, " : "a step outside the row kernel's shape does not launch it, ") + at);
                require(fused.count("llmx_delta_step_split") == (holds && split ? 1u : 0u), std::string(holds && split ? "multi-row steps under half the compute units at vd >= 64 take llmx_delta_step_split, " : "a step outside the split kernel's shape does not launch it, ") + at);
                if (holds) require(!fused.count("llmx_gated_delta_rule_short") && !fused.count("llmx_causal_conv_silu") && !fused.count("llmx_gated_rms_norm"), "the fused step runs no chain op, " + at);
                equal(read(g, *arm[0].raw, rows * C), read(g, *arm[1].raw, rows * C), "the qkv rows are the base's, " + at);
                equal(read(g, *arm[0].gate, rows * V), read(g, *arm[1].gate, rows * V), "the gate rows are the base's, " + at);
                equal(read(g, *arm[0].ab, 2 * rows * sp.hv), read(g, *arm[1].ab, 2 * rows * sp.hv), "alpha and beta are the base's, " + at);
                equal(read(g, *arm[0].out, rows * V), read(g, *arm[1].out, rows * V), "the output is the base's, " + at);
                equal(read(g, *arm[0].y, rows * 64), read(g, *arm[1].y, rows * 64), "the product of the output is the base's, " + at);
                equal(read(g, arm[0].st->layer(0), state.size()), read(g, arm[1].st->layer(0), state.size()), "every state slot is the base's, " + at);
            }
        // A step of 65 views runs the base's ops.
        if (!width) continue;
        const size_t rows = 65;
        const std::vector<float> mixed = row_classes::values(rows * E, 399, 1.0f);
        auto mb = g.adopt(mixed.data(), mixed.size() * 4);
        auto st = g.state_alloc(1, 2 * rows, sh);
        auto raw = g.alloc(rows * C * 4), conv = g.alloc(rows * C * 4), gate = g.alloc(rows * V * 4), abo = g.alloc(2 * rows * sp.hv * 4), out = g.alloc(rows * V * 4);
        std::vector<StateView> many;
        std::vector<RowRun> each;
        for (size_t v = 0; v < rows; ++v) many.push_back(StateView{st.get(), v, v, 3, 1}), each.push_back(RowRun{v + 1, 4});
        const DeltaStep d{Projection{{quant::GGML_TYPE_Q8_0, {qb.get(), 0}}, {raw.get(), 0}, C}, Projection{{quant::GGML_TYPE_Q8_0, {gb.get(), 0}}, {gate.get(), 0}, V},
                          Projection{{quant::GGML_TYPE_F32, {ab.get(), 0}}, {abo.get(), 0}, sp.hv}, Projection{{quant::GGML_TYPE_F32, {bb.get(), 0}}, {abo.get(), rows * sp.hv}, sp.hv},
                          {cb.get(), 0}, {ap.get(), 0}, {db.get(), 0}, {nb.get(), 0}, {conv.get(), 0}, {out.get(), 0}, 1e-6f, NormGate::silu};
        launches(g);
        g.delta_step(d, {mb.get(), 0}, E, rows, 0, many.data(), rows, RowRuns{each.data(), rows}, Dtype::int8);
        const auto ran = launches(g);
        require(!ran.count("llmx_delta_step") && !ran.count("llmx_delta_step_row") && !ran.count("llmx_delta_step_row_occ2") && !ran.count("llmx_delta_step_split"), "a step of 65 views runs the base's ops, " + shape);
    }
    delta_step_row_bits(g, caps, launches, require);
}

// The witnesses that read the device's caps and profile: the F16 half tile, the Q8_0 and MXFP4 decode rows against the host's order, and a decode call's columns each its column alone.
// A test passes its device's caps and profile, its launches reader and its require.
struct Bits {
    DeviceCaps caps;
    std::function<DeviceProfile&(Backend&)> profile_of;
    Launches launches;
    Require require;

    void exact_close(const std::vector<float>& got, const DoubleSums& d, const std::string& what) const { require(twin_checks::exact_close(got, d), what); }

    // An int8 prompt row holding a value binary16 rounds to infinity meets the F32 bound on its own inputs, and every other row of the call keeps its f16 bits (docs/PRECISION.md, section 5).
    void half_range(Backend& g, bool bf16_tile) {
        const size_t cu = std::max<size_t>(1, caps.compute_units), tall_rows = std::max<size_t>(2, (cu + 5) / 6) * 64;
        struct Shape { int type; const char* tile; size_t nin, nout, rows; };
        std::vector<Shape> shapes = {{quant::GGML_TYPE_F16, "llmx_f16_tile", 96, 65, 130}, {quant::GGML_TYPE_F16, "llmx_f16_tile_tall", 64, 641, tall_rows}, {quant::GGML_TYPE_F8_E4M3, "llmx_f8_e4m3_tile", 256, 65, 130}};
        if (bf16_tile) shapes.push_back({quant::GGML_TYPE_BF16, "llmx_bf16_tile", 96, 65, 130});
        // A model's width: one F32 chain over 2560 inputs behind a product past the range leaves the bound.
        for (size_t i = 0, n = shapes.size(); i < n; ++i) shapes.push_back(shapes[i]), shapes.back().nin = 2560;
        for (const Shape& s : shapes) {
            const bool f8 = s.type == quant::GGML_TYPE_F8_E4M3;
            const size_t nin = s.nin, nout = s.nout, bytes = f8 ? 1 : 2;
            std::vector<uint8_t> w(nin * nout * bytes);
            std::vector<float> wf(nin * nout), grid(nout * nin / 128 + 1);
            const std::vector<float> wv = row_classes::values(wf.size(), 77u, 0.05f);
            for (size_t i = 0; i < grid.size(); ++i) grid[i] = 0.01f * float(1 + i % 7);
            for (size_t i = 0; i < wf.size(); ++i) {
                if (f8) {
                    const unsigned code = i % 5 ? unsigned(i * 37 % 0x70) | unsigned(i % 2) << 7 : 0u, e = code >> 3 & 15, m = code & 7;
                    const float v = e ? std::ldexp(1.0f + float(m) / 8, int(e) - 7) : std::ldexp(float(m), -9);
                    w[i] = uint8_t(code), wf[i] = (code & 0x80 ? -v : v) * grid[i / nin * (nin / 128) + i % nin / 128];
                    continue;
                }
                const bool brain = s.type == quant::GGML_TYPE_BF16;
                const float v = i % 5 ? wv[i] : 0.0f;
                const uint16_t h = brain ? f32_to_bf16(v) : f32_to_f16(v);
                w[2 * i] = uint8_t(h), w[2 * i + 1] = uint8_t(h >> 8), wf[i] = brain ? bf16_to_f32(h) : f16_to_f32(h);
            }
            const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
            const std::vector<std::pair<size_t, std::vector<float>>> ends = {{1, {65504.0f}}, {4, {65519.0f}}, {9, {65520.0f}}, {17, {-1e5f}}, {33, {1e30f}}, {63, {65504.0f, 65519.0f, -65520.0f, 1e5f, 1e30f}},
                                                                             {64, {inf}}, {70, {-inf}}, {71, {nan}}, {s.rows - 1, {-65520.0f}}};
            std::vector<float> x = row_classes::values(nin * s.rows, 91u);
            std::vector<char> past(s.rows), special(s.rows);
            for (const auto& e : ends)
                for (size_t i = 0; i < e.second.size(); ++i) {
                    const float v = e.second[i];
                    x[e.first * nin + (e.first * 7 + i * 11) % nin] = v;
                    if (!(std::fabs(v) < 65520.0f)) past[e.first] = 1;
                    if (!std::isfinite(v)) special[e.first] = 1;
                }
            auto wb = g.adopt(w.data(), w.size()), xb = g.adopt(x.data(), x.size() * 4), fb = g.adopt(grid.data(), grid.size() * 4), yb = g.alloc(nout * s.rows * 4);
            WeightView wt{(uint32_t)s.type, {wb.get(), 0}};
            if (f8) wt.scales = {fb.get(), 0}, wt.scale_count = nout * nin / 128;
            const std::string at = std::string(s.tile) + " over " + std::to_string(s.rows) + " rows of " + std::to_string(nin);
            const auto run = [&](Dtype dt) {
                g.matmul(wt, {xb.get(), 0}, {yb.get(), 0}, nin, nout, s.rows, {}, dt);
                return read(g, *yb, nout * s.rows);
            };
            launches(g);
            const std::vector<float> got = run(Dtype::int8);
            require(launches(g).count(s.tile) == 1, at + ": the int8 prompt takes the half tile");
            const std::vector<float> half = run(Dtype::f16), full = run(Dtype::f32);
            const std::vector<float> y0 = row_classes::values(got.size(), 13u);
            g.write(*yb, 0, y0.data(), y0.size() * 4);
            g.matmul_add(wt, {xb.get(), 0}, {yb.get(), 0}, nin, nout, s.rows, {}, Dtype::int8);
            const std::vector<float> added = read(g, *yb, got.size());
            for (size_t r = 0; r < s.rows; ++r) {
                const std::string row = at + ", row " + std::to_string(r);
                const auto begin = got.begin() + std::ptrdiff_t(r * nout);
                const std::vector<float> mine(begin, begin + std::ptrdiff_t(nout));
                if (!past[r]) {
                    require(std::memcmp(mine.data(), &half[r * nout], nout * 4) == 0, row + " in binary16's range keeps its f16 bits");
                } else if (special[r]) {
                    bool same = true;
                    for (size_t o = 0; o < nout; ++o) same = same && (std::isnan(mine[o]) ? std::isnan(full[r * nout + o]) : mine[o] == full[r * nout + o]);
                    require(same, row + " with an infinity or a NaN gives the F32 product's kinds");
                    continue;
                } else {
                    const std::vector<float> xr(x.begin() + std::ptrdiff_t(r * nin), x.begin() + std::ptrdiff_t((r + 1) * nin));
                    const DoubleSums want = double_sums(wf, xr, nin, nout);
                    exact_close(mine, want, row + " past binary16's range against the double sum on F32 inputs");
                    g.matmul(wt, {xb.get(), r * nin}, {yb.get(), 0}, nin, nout, 1, {}, Dtype::int8);
                    exact_close(read(g, *yb, nout), want, row + " alone, on the row path");
                }
                bool sums = true;
                for (size_t o = r * nout; o < (r + 1) * nout; ++o) sums = sums && added[o] == y0[o] + got[o];
                require(sums, row + " of an added call adds the plain outputs");
            }
        }
    }

    // Prompt tiles for 16-bit weights: outputs stay within the F32 bound of double sums over binary16 inputs.
    // Without bf16_tile, BF16 keeps exact rows by default and uses wide_tile only under relaxed numerics.
    void half_tile(Backend& g, bool bf16_tile, bool relaxed = false) {
        tile_edges(g, bf16_tile, relaxed);
        bf16_class(g, bf16_tile, relaxed);
        const size_t R = 130;
        for (const bool bf16 : {false, true})
        for (size_t nin : {size_t(32), size_t(96), size_t(2560)})
            for (size_t nout : {size_t(1), size_t(63), size_t(64), size_t(65), size_t(130)}) {
                const std::string shape = std::string(bf16 ? "BF16 " : "F16 ") + std::to_string(nin) + "->" + std::to_string(nout);
                const std::string tile = bf16 ? "llmx_bf16_tile" : "llmx_f16_tile";
                std::vector<uint8_t> w(nin * nout * 2);
                std::vector<float> wf(nin * nout);
                const std::vector<float> wv = row_classes::values(nin * nout, uint32_t(nin + nout), 0.05f);
                for (size_t i = 0; i < wf.size(); ++i) {
                    uint16_t h = bf16 ? f32_to_bf16(i % 83 == 7 ? wv[i] * 1e-30f : i % 79 == 11 ? wv[i] * 1e6f : wv[i]) : f32_to_f16(wv[i]);   // BF16 weights below and above binary16's range
                    if (i % 97 == 3) h = uint16_t(1 + i % (bf16 ? 127 : 1023));   // subnormal weights
                    if (i % 89 == 5) h = i % 2 ? 0x8000 : 0x0000;
                    w[2 * i] = uint8_t(h), w[2 * i + 1] = uint8_t(h >> 8);
                    wf[i] = bf16 ? bf16_to_f32(h) : f16_to_f32(h);
                }
                std::vector<float> x = row_classes::values(nin * R, uint32_t(nin + 3 * nout));
                for (size_t i = 0; i < x.size(); i += 53) x[i] = (i % 2 ? -3e-6f : 4e-7f) * float(1 + i % 5);   // inputs rounding to binary16 subnormals
                std::vector<float> xh(x.size());
                for (size_t i = 0; i < x.size(); ++i) xh[i] = f16_to_f32(f32_to_f16(x[i]));
                const DoubleSums want = double_sums(wf, xh, nin, nout);
                auto wb = g.adopt(w.data(), w.size()), xb = g.adopt(x.data(), x.size() * 4), yb = g.alloc(nout * R * 4), y1 = g.alloc(nout * R * 4);
                const WeightView wt{bf16 ? quant::GGML_TYPE_BF16 : quant::GGML_TYPE_F16, {wb.get(), 0}};
                if (bf16 && !bf16_tile) {
                    launches(g);
                    g.matmul(wt, {xb.get(), 0}, {yb.get(), 0}, nin, nout, 64, {}, Dtype::f16);
                    const auto ran = launches(g);
                    if (relaxed) {
                        require(ran.count("llmx_bf16_tile_wide") == 1, "a " + shape + " prompt takes the wide tile under relaxed numerics where the module has no BF16 tile");
                    } else {
                        require(!ran.count("llmx_bf16_tile_wide") && (ran.count(exact_kernel_name(g, true, 64)) == 1 || ran.count("llmx_matmul_rows_staged_bf16") == 1),
                                "a " + shape + " prompt keeps the exact rows under default numerics where the module has no BF16 tile");
                        const std::vector<float> got = read(g, *yb, nout * 64);
                        g.matmul(wt, {xb.get(), 0}, {y1.get(), 0}, nin, nout, 64, {}, Dtype::f32);
                        require(std::memcmp(read(g, *y1, nout * 64).data(), got.data(), nout * 64 * 4) == 0,
                                "a " + shape + " prompt under default numerics has the bits of its F32 call");
                    }
                    continue;
                }
                for (size_t rows : {size_t(2), size_t(63), size_t(64), size_t(65), size_t(R - 3)}) {
                    const std::string at = shape + " over " + std::to_string(rows) + " rows";
                    launches(g);
                    g.matmul(wt, {xb.get(), 0}, {yb.get(), 0}, nin, nout, rows, {}, Dtype::f16);
                    require(launches(g).count(tile) == 1, "a " + at + " prompt takes the half tile");
                    const std::vector<float> all = read(g, *yb, nout * rows);
                    const DoubleSums part{std::vector<double>(want.sum.begin(), want.sum.begin() + std::ptrdiff_t(nout * rows)),
                                          std::vector<double>(want.mag.begin(), want.mag.begin() + std::ptrdiff_t(nout * rows))};
                    exact_close(all, part, "a " + at + " half tile against the double sum on binary16 inputs");
                    g.matmul(wt, {xb.get(), 0}, {y1.get(), 0}, nin, nout, rows + 1, {}, Dtype::f16);
                    require(std::memcmp(read(g, *y1, nout * rows).data(), all.data(), nout * rows * 4) == 0, "a " + at + " half tile row keeps its bits in a call of one row more");
                    const std::vector<float> y0 = row_classes::values(nout * rows, uint32_t(rows + nout));
                    std::vector<float> sum(y0.size());
                    for (size_t i = 0; i < y0.size(); ++i) sum[i] = y0[i] + all[i];
                    g.write(*y1, 0, y0.data(), y0.size() * 4);
                    g.matmul_add(wt, {xb.get(), 0}, {y1.get(), 0}, nin, nout, rows, {}, Dtype::f16);
                    require(std::memcmp(read(g, *y1, nout * rows).data(), sum.data(), nout * rows * 4) == 0, "a " + at + " added half tile adds the plain outputs");
                    // Three decode columns, then a prompt: the columns take the exact product's bits, the prompt the half tile's.
                    const RowRun runs[2] = {{3, 1}, {rows + 3, 64}};
                    const size_t n = rows + 3;
                    launches(g);
                    g.matmul(wt, {xb.get(), 0}, {yb.get(), 0}, nin, nout, n, {runs, 2}, Dtype::f16);
                    const auto ran = launches(g);
                    require(ran.count(tile) == 1 && ran.count(exact_kernel_name(g, bf16, 3)) == 1, "a " + at + " call of decode columns and a prompt takes the exact product of three columns and the half tile");
                    const std::vector<float> mixed = read(g, *yb, nout * n);
                    g.matmul(wt, {xb.get(), 0}, {y1.get(), 0}, nin, nout, 3, {}, Dtype::f32);
                    require(std::memcmp(read(g, *y1, nout * 3).data(), mixed.data(), nout * 3 * 4) == 0, "a " + at + " call's decode columns have the exact product's bits");
                    g.matmul(wt, {xb.get(), 3 * nin}, {y1.get(), 0}, nin, nout, rows, {}, Dtype::f16);
                    require(std::memcmp(read(g, *y1, nout * rows).data(), mixed.data() + 3 * nout, nout * rows * 4) == 0, "a " + at + " call's prompt rows have the half tile's bits");
                }
            }
        // F16 prompt tile crossover (llmx_f16_tile against llmx_f16_tile_tall): same rows across the tall threshold give equal bits for plain and added products, and nout <= 64 stays on the 64-output tile.
        {
            const size_t cu = std::max<size_t>(1, caps.compute_units);
            const size_t nin = 64, nout = 641;   // 6 tall output tiles (641 % 128 == 1)
            const size_t tall_ox = (nout + 127) / 128;
            const size_t rt_above = (cu + tall_ox - 1) / tall_ox;
            const size_t rows_above = rt_above * 64;
            const size_t rows_below = rt_above > 1 ? (rt_above - 1) * 64 : 2;
            const bool split_boundary = rt_above > 1;
            std::vector<uint8_t> w(nin * nout * 2);
            std::vector<float> wf(nin * nout);
            const std::vector<float> wv = row_classes::values(nin * nout, 311u, 0.05f);
            for (size_t i = 0; i < wf.size(); ++i) {
                uint16_t h = f32_to_f16(wv[i]);
                if (i % 97 == 3) h = uint16_t(1 + i % 1023);
                if (i % 89 == 5) h = i % 2 ? 0x8000 : 0x0000;
                w[2 * i] = uint8_t(h), w[2 * i + 1] = uint8_t(h >> 8);
                wf[i] = f16_to_f32(h);
            }
            const std::vector<float> x = row_classes::values(nin * rows_above, 313u);
            std::vector<float> xh(x.size());
            for (size_t i = 0; i < x.size(); ++i) xh[i] = f16_to_f32(f32_to_f16(x[i]));
            const DoubleSums want = double_sums(wf, xh, nin, nout);
            auto wb = g.adopt(w.data(), w.size()), xb = g.adopt(x.data(), x.size() * 4);
            auto yb = g.alloc(nout * rows_above * 4), yt = g.alloc(nout * rows_above * 4);
            const WeightView wt{quant::GGML_TYPE_F16, {wb.get(), 0}};
            launches(g);
            g.matmul(wt, {xb.get(), 0}, {yt.get(), 0}, nin, nout, rows_above, {}, Dtype::f16);
            const auto ran_above = launches(g);
            require(ran_above.count("llmx_f16_tile_tall") == 1 && !ran_above.count("llmx_f16_tile"), "an F16 prompt at or above the tall grid threshold takes llmx_f16_tile_tall");
            const std::vector<float> tall_out = read(g, *yt, nout * rows_above);
            exact_close(tall_out, want, "F16 tall prompt tile against the double sum on binary16 inputs");
            if (split_boundary) {
                launches(g);
                g.matmul(wt, {xb.get(), 0}, {yb.get(), 0}, nin, nout, rows_below, {}, Dtype::f16);
                const auto ran_below = launches(g);
                require(ran_below.count("llmx_f16_tile") == 1 && !ran_below.count("llmx_f16_tile_tall"), "an F16 prompt below the tall grid threshold takes llmx_f16_tile");
                const std::vector<float> short_out = read(g, *yb, nout * rows_below);
                require(std::memcmp(short_out.data(), tall_out.data(), nout * rows_below * 4) == 0, "F16 tall prompt tile matches llmx_f16_tile bit for bit across the crossover");
                const std::vector<float> y0 = row_classes::values(nout * rows_above, 317u);
                g.write(*yb, 0, y0.data(), nout * rows_below * 4);
                g.write(*yt, 0, y0.data(), nout * rows_above * 4);
                g.matmul_add(wt, {xb.get(), 0}, {yb.get(), 0}, nin, nout, rows_below, {}, Dtype::f16);
                g.matmul_add(wt, {xb.get(), 0}, {yt.get(), 0}, nin, nout, rows_above, {}, Dtype::f16);
                require(std::memcmp(read(g, *yb, nout * rows_below).data(), read(g, *yt, nout * rows_below).data(), nout * rows_below * 4) == 0,
                        "F16 tall added prompt tile matches llmx_f16_tile bit for bit across the crossover");
            }
            // nout <= 64 stays on llmx_f16_tile even when row_tiles >= compute_units.
            launches(g);
            g.matmul(wt, {xb.get(), 0}, {yb.get(), 0}, nin, 64, rows_above, {}, Dtype::f16);
            const auto ran_narrow = launches(g);
            require(ran_narrow.count("llmx_f16_tile") == 1 && !ran_narrow.count("llmx_f16_tile_tall"), "an F16 prompt with nout <= 64 keeps llmx_f16_tile");
        }
    }

    // F32 and BF16 weights' prompt tile (half_product, the wide kind, BF16's without a tensor-core tile): outputs within the F32 bound of the unrounded double sum, past every tile edge and on split inner widths.
    // A row keeps its bits in a call of one row more where the split stays the same, and added outputs are within the F32 bound of the plain outputs added.
    void wide_tile(Backend& g) {
        const size_t R = 130;
        for (const bool bf16 : {false, true})
        for (size_t nin : {size_t(32), size_t(96), size_t(4608)})
            for (size_t nout : {size_t(1), size_t(63), size_t(64), size_t(65), size_t(130)}) {
                const std::string shape = std::string(bf16 ? "BF16 " : "F32 ") + std::to_string(nin) + "->" + std::to_string(nout);
                const std::string tile = bf16 ? "llmx_bf16_tile_wide" : "llmx_f32_tile";
                std::vector<float> wf = row_classes::values(nin * nout, uint32_t(nin + nout), 0.05f);
                for (size_t i = 3; i < wf.size(); i += 89) wf[i] = i % 2 ? -0.0f : 1e-40f;   // signed zeros and subnormal weights
                std::vector<uint8_t> wh(bf16 ? nin * nout * 2 : 0);
                for (size_t i = 0; i < wh.size() / 2; ++i) {
                    const uint16_t h = f32_to_bf16(i % 79 == 11 ? wf[i] * 1e30f : wf[i]);   // BF16 weights past binary16's range
                    wh[2 * i] = uint8_t(h), wh[2 * i + 1] = uint8_t(h >> 8);
                    wf[i] = bf16_to_f32(h);
                }
                std::vector<float> x = row_classes::values(nin * R, uint32_t(nin + 3 * nout));
                const DoubleSums want = double_sums(wf, x, nin, nout);
                auto wb = bf16 ? g.adopt(wh.data(), wh.size()) : g.adopt(wf.data(), wf.size() * 4), xb = g.adopt(x.data(), x.size() * 4), yb = g.alloc(nout * R * 4), y1 = g.alloc(nout * R * 4);
                WeightView wt{bf16 ? quant::GGML_TYPE_BF16 : quant::GGML_TYPE_F32, {wb.get(), 0}};
                wt.wide = true;
                const WeightView plain{quant::GGML_TYPE_F32, {wb.get(), 0}};
                for (size_t rows : {size_t(2), size_t(63), size_t(64), size_t(65), size_t(R - 3)}) {
                    const std::string at = shape + " over " + std::to_string(rows) + " rows";
                    // A plain F32 weight keeps F32 exact bits; a BF16 weight keeps exact bits under default numerics and takes llmx_bf16_tile_wide only under relaxed numerics.
                    if (!bf16) {
                        g.matmul(plain, {xb.get(), 0}, {y1.get(), 0}, nin, nout, rows, {}, Dtype::f32);
                        launches(g);
                        g.matmul(plain, {xb.get(), 0}, {yb.get(), 0}, nin, nout, rows, {}, Dtype::f16);
                        require(!launches(g).count("llmx_f32_tile"), "a " + at + " prompt of a plain F32 weight takes no wide tile");
                        require(std::memcmp(read(g, *yb, nout * rows).data(), read(g, *y1, nout * rows).data(), nout * rows * 4) == 0, "a " + at + " plain F32 prompt has the F32 class's bits");
                    } else {
                        g.relaxed_numerics(false);
                        g.matmul(wt, {xb.get(), 0}, {y1.get(), 0}, nin, nout, rows, {}, Dtype::f32);
                        launches(g);
                        g.matmul(wt, {xb.get(), 0}, {yb.get(), 0}, nin, nout, rows, {}, Dtype::f16);
                        require(!launches(g).count("llmx_bf16_tile_wide"), "a " + at + " BF16 prompt takes no wide tile under default numerics");
                        require(std::memcmp(read(g, *yb, nout * rows).data(), read(g, *y1, nout * rows).data(), nout * rows * 4) == 0, "a " + at + " BF16 prompt under default numerics has the F32 class's bits");
                        g.relaxed_numerics(true);
                    }
                    launches(g);
                    g.matmul(wt, {xb.get(), 0}, {yb.get(), 0}, nin, nout, rows, {}, Dtype::f16);
                    require(launches(g).count(tile) == 1, "a " + at + " prompt takes the wide tile");
                    const std::vector<float> all = read(g, *yb, nout * rows);
                    const DoubleSums part{std::vector<double>(want.sum.begin(), want.sum.begin() + std::ptrdiff_t(nout * rows)),
                                          std::vector<double>(want.mag.begin(), want.mag.begin() + std::ptrdiff_t(nout * rows))};
                    exact_close(all, part, "a " + at + " wide tile against the double sum");
                    if ((rows + 63) / 64 == (rows + 64) / 64) {
                        g.matmul(wt, {xb.get(), 0}, {y1.get(), 0}, nin, nout, rows + 1, {}, Dtype::f16);
                        require(std::memcmp(read(g, *y1, nout * rows).data(), all.data(), nout * rows * 4) == 0, "a " + at + " wide tile row keeps its bits in a call of one row more");
                    }
                    // A prompt's one-row tail takes the wide tile on its run's split, with the bits of its row in the prompt's call.
                    const RowRun run[1] = {{rows, rows}}, tail[1] = {{1, rows}};
                    g.matmul(wt, {xb.get(), 0}, {yb.get(), 0}, nin, nout, rows, {run, 1}, Dtype::f16);
                    launches(g);
                    g.matmul(wt, {xb.get(), (rows - 1) * nin}, {y1.get(), 0}, nin, nout, 1, {tail, 1}, Dtype::f16);
                    require(launches(g).count(tile) == 1, "a " + at + " prompt's one-row tail takes the wide tile");
                    require(std::memcmp(read(g, *y1, nout).data(), read(g, *yb, nout * rows).data() + (rows - 1) * nout, nout * 4) == 0, "a " + at + " prompt's one-row tail has its row's bits");
                    // The same at extents on both sides of the row builds' edge (DeviceProfile::prompt_rows_below), the tail being the last row of a two-row run.
                    for (size_t e : {size_t(2), size_t(8), size_t(9)}) {
                        if (rows != 2) break;
                        const RowRun two[1] = {{2, e}}, last[1] = {{1, e}};
                        g.matmul(wt, {xb.get(), 0}, {yb.get(), 0}, nin, nout, 2, {two, 1}, Dtype::f16);
                        g.matmul(wt, {xb.get(), nin}, {y1.get(), 0}, nin, nout, 1, {last, 1}, Dtype::f16);
                        require(std::memcmp(read(g, *y1, nout).data(), read(g, *yb, 2 * nout).data() + nout, nout * 4) == 0,
                                "a " + at + " prompt's one-row tail at extent " + std::to_string(e) + " has its row's bits");
                    }
                    const std::vector<float> y0 = row_classes::values(nout * rows, uint32_t(rows + nout));
                    DoubleSums added = part;
                    for (size_t i = 0; i < y0.size(); ++i) added.sum[i] += y0[i], added.mag[i] += std::fabs(y0[i]);
                    g.write(*y1, 0, y0.data(), y0.size() * 4);
                    g.matmul_add(wt, {xb.get(), 0}, {y1.get(), 0}, nin, nout, rows, {}, Dtype::f16);
                    exact_close(read(g, *y1, nout * rows), added, "a " + at + " added wide tile against the double sum");
                }
            }
        g.relaxed_numerics(false);
    }

    // The exact product of F16 or BF16 rows that skip the tile: the column build where the device profile puts the count on the columns (DeviceProfile::exact_on_columns, which the backend asks too), else the row block.
    std::string exact_kernel_name(Backend& g, bool bf16, size_t rows) {
        const std::string type = bf16 ? "bf16" : "f16";
        return profile_of(g).exact_on_columns(rows) ? cols_build(rows, caps.subgroup_size, type) : "llmx_matmul_rows_" + type;
    }

    // At bf16 a BF16 weight's prompt takes the BF16 tile where the module has it: outputs within the F32 bound of the double sum over BF16-rounded inputs past binary16's range, a row's bits in any row count, the path bf16-mma.
    // F16 weights, which have no BF16 tile, have their F32 call's bits at bf16, and BF16 weights where the module has none keep exact rows by default and take the wide tile only under relaxed numerics.
    void bf16_class(Backend& g, bool bf16_tile, bool relaxed = false) {
        const size_t R = 70, cu = caps.compute_units, half = (5 * cu + 1) / 2;
        // The twin columns take the wide build under one 16-output block a compute unit and, at two tiles, from 3 to 4 for one projection or 3 to 5 for a group (product_core.hpp, brain_columns).
        const auto wide_at = [cu](size_t blocks, size_t rows, size_t parts) { return blocks < cu || (rows <= 16 && blocks >= 3 * cu && blocks < (parts > 1 ? 5 : 4) * cu); };
        // The one-tile columns take their half-width build from over 3 up to 6 blocks a compute unit (product_core.hpp, brain_columns).
        const auto one_tile = [cu](size_t blocks) { return std::string(blocks > 3 * cu && blocks <= 6 * cu ? "llmx_bf16_cols1_half" : "llmx_bf16_cols1"); };
        for (const bool bf16 : {true, false})
            for (size_t nin : {size_t(32), size_t(96), size_t(2560)})
                for (size_t nout : {size_t(1), size_t(64), size_t(65), size_t(130), 16 * cu - 16, 16 * cu - 15, 16 * half - 16, 16 * half - 15, 48 * cu - 16, 48 * cu - 15, size_t(4100), 64 * cu - 16, 64 * cu - 15}) {
                    // The pairs sit at the twin columns' wide edges, and 1, 65 and 130 outputs leave the one-tile columns' last 16-output block part full.
                    if (nout > 130 && nin == 2560) continue;
                    const std::string shape = std::string(bf16 ? "BF16 " : "F16 ") + std::to_string(nin) + "->" + std::to_string(nout) + " at bf16";
                    const bool tiled = bf16 && bf16_tile;
                    std::vector<uint8_t> w(nin * nout * 2);
                    std::vector<float> wf(nin * nout);
                    const std::vector<float> wv = row_classes::values(nin * nout, uint32_t(5 * nin + nout), 0.05f);
                    for (size_t i = 0; i < wf.size(); ++i) {
                        uint16_t h = bf16 ? f32_to_bf16(i % 83 == 7 ? wv[i] * 1e-30f : i % 79 == 11 ? wv[i] * 1e6f : wv[i]) : f32_to_f16(wv[i]);
                        if (i % 89 == 5) h = i % 2 ? 0x8000 : 0x0000;
                        w[2 * i] = uint8_t(h), w[2 * i + 1] = uint8_t(h >> 8);
                        wf[i] = bf16 ? bf16_to_f32(h) : f16_to_f32(h);
                    }
                    std::vector<float> x = row_classes::values(nin * R, uint32_t(nin + 7 * nout));
                    for (size_t i = 0; i < x.size(); i += 61) x[i] *= i % 2 ? 3e5f : 1e-9f;   // inputs past binary16's range at both ends, which BF16 keeps
                    std::vector<float> xb16(x.size());
                    for (size_t i = 0; i < x.size(); ++i) xb16[i] = bf16_to_f32(f32_to_bf16(x[i]));
                    const DoubleSums want = double_sums(wf, xb16, nin, nout);
                    auto wb = g.adopt(w.data(), w.size()), xb = g.adopt(x.data(), x.size() * 4), yb = g.alloc(nout * R * 4), y1 = g.alloc(nout * R * 4);
                    const WeightView wt{bf16 ? quant::GGML_TYPE_BF16 : quant::GGML_TYPE_F16, {wb.get(), 0}};
                    for (size_t rows : {size_t(1), size_t(2), size_t(3), size_t(4), size_t(5), size_t(6), size_t(7), size_t(8), size_t(9), size_t(17), size_t(32), size_t(33), size_t(64), size_t(65)}) {
                        const std::string at = shape + " over " + std::to_string(rows) + " rows";
                        launches(g);
                        MatrixPaths paths;
                        g.swap_matrix_paths(paths);
                        g.matmul(wt, {xb.get(), 0}, {yb.get(), 0}, nin, nout, rows, {}, Dtype::bf16);
                        g.swap_matrix_paths(paths);
                        const auto ran = launches(g);
                        const std::vector<float> all = read(g, *yb, nout * rows);
                        // A call of one row takes the one-tile decode columns on F32 X, alone, which have the tile's bits.
                        const std::string prompt = rows == 1 ? one_tile((nout + 15) / 16) : "llmx_bf16_tile_bf16";
                        require(ran.count(prompt) == (tiled ? 1u : 0u) && (rows > 1 || !tiled || ran.size() == 1) && !ran.count("llmx_bf16_tile") && !ran.count("llmx_f16_tile"),
                                "a " + at + " prompt takes " + (rows == 1 ? "the one-tile decode columns alone" : "the BF16 tile") + " only for BF16 weights where the module has it");
                        const bool wide_standin = bf16 && !tiled && rows > 1 && relaxed;
                        require(ran.count("llmx_bf16_tile_wide") == (wide_standin ? 1u : 0u), "a " + at + " prompt takes the wide tile for BF16 weights only under relaxed numerics where the module has no BF16 tile");
                        require(paths.take() == std::vector<std::string>{tiled ? "bf16-mma" : "f32"}, "a " + at + " prompt records the path it took");
                        if (wide_standin) continue;
                        if (!tiled) {
                            g.matmul(wt, {xb.get(), 0}, {y1.get(), 0}, nin, nout, rows, {}, Dtype::f32);
                            require(std::memcmp(read(g, *y1, nout * rows).data(), all.data(), nout * rows * 4) == 0, "a " + at + " prompt has the bits of its F32 call");
                            continue;
                        }
                        const DoubleSums part{std::vector<double>(want.sum.begin(), want.sum.begin() + std::ptrdiff_t(nout * rows)),
                                              std::vector<double>(want.mag.begin(), want.mag.begin() + std::ptrdiff_t(nout * rows))};
                        exact_close(all, part, "a " + at + " BF16 tile against the double sum on BF16 inputs");
                        g.matmul(wt, {xb.get(), 0}, {y1.get(), 0}, nin, nout, rows + 1, {}, Dtype::bf16);
                        require(std::memcmp(read(g, *y1, nout * rows).data(), all.data(), nout * rows * 4) == 0, "a " + at + " BF16 tile row keeps its bits in a call of one row more");
                        // Decode columns at bf16 have the BF16 tile's bits of the same rows, alone and ahead of a prompt, so a row's output does not depend on its sequence's phase.
                        const RowRun cols[1] = {{rows, 1}};
                        launches(g);
                        g.matmul(wt, {xb.get(), 0}, {y1.get(), 0}, nin, nout, rows, {cols, 1}, Dtype::bf16);
                        const auto took = launches(g);
                        const size_t blocks = (nout + 15) / 16;
                        const std::string wide = wide_at(blocks, rows, 1) ? "_wide" : "";
                        const std::string kernel = rows <= 8 ? one_tile(blocks) : rows <= 16 ? "llmx_bf16_cols2" + wide : rows <= 32 ? "llmx_bf16_cols4" + wide : "llmx_bf16_tile_bf16";
                        require(took.count(kernel) == 1 && took.size() == (rows > 8 && rows <= 32 ? 2u : 1u), "a " + at + " call of decode columns takes " + kernel + (rows <= 8 ? " on F32 X" : rows <= 32 ? " over the BF16 twin" : ""));
                        require(std::memcmp(read(g, *y1, nout * rows).data(), all.data(), nout * rows * 4) == 0, "a " + at + " call of decode columns has the BF16 tile's bits");
                        const RowRun mixed[2] = {{rows, 1}, {rows + 1, 64}};
                        g.matmul(wt, {xb.get(), 0}, {y1.get(), 0}, nin, nout, rows + 1, {mixed, 2}, Dtype::bf16);
                        require(std::memcmp(read(g, *y1, nout * rows).data(), all.data(), nout * rows * 4) == 0, "a " + at + " call's decode columns ahead of a prompt row have the BF16 tile's bits");
                        // A group of projections of one X, as q, k and v take, has each one's bits of its own call, so a decode row's output does not depend on how many rows share its step.
                        // Up to 8 rows a pair or a triple, as gate and up or q, k and v, is one one-tile launch and nothing else; up to 32 one wide launch where its blocks together take the wide build, else a launch of each projection's own build.
                        for (const size_t parts : {size_t(2), size_t(3)}) {
                            auto y2 = g.alloc(nout * rows * 4), y3 = g.alloc(nout * rows * 4), y4 = g.alloc(nout * rows * 4);
                            launches(g);
                            if (parts == 2)
                                g.matmul_group({Projection{wt, {y2.get(), 0}, nout}, Projection{wt, {y3.get(), 0}, nout}}, {xb.get(), 0}, nin, rows, {cols, 1}, Dtype::bf16);
                            else
                                g.matmul_group({Projection{wt, {y2.get(), 0}, nout}, Projection{wt, {y3.get(), 0}, nout}, Projection{wt, {y4.get(), 0}, nout}}, {xb.get(), 0}, nin, rows, {cols, 1}, Dtype::bf16);
                            const auto grouped = launches(g);
                            const std::string base = rows <= 16 ? "llmx_bf16_cols2" : "llmx_bf16_cols4";
                            const bool one = rows <= 8 || (rows <= 32 && wide_at(parts * blocks, rows, parts));
                            const std::string group_kernel = rows <= 8 ? one_tile(parts * blocks) : one ? base + "_wide" : kernel;
                            const auto counted = grouped.find(group_kernel);
                            const size_t want_launches = one ? 1 : parts;
                            require(rows > 32 || (counted != grouped.end() && counted->second == want_launches && (rows > 8 || grouped.size() == 1)),
                                    "a " + at + " group call of " + std::to_string(parts) + " decode column projections takes " + group_kernel + " in " + std::to_string(want_launches) + " launches" +
                                        (rows <= 8 ? " and nothing else" : ""));
                            bool same = std::memcmp(read(g, *y2, nout * rows).data(), all.data(), nout * rows * 4) == 0 && std::memcmp(read(g, *y3, nout * rows).data(), all.data(), nout * rows * 4) == 0;
                            if (parts == 3) same = same && std::memcmp(read(g, *y4, nout * rows).data(), all.data(), nout * rows * 4) == 0;
                            require(same, "a " + at + " group call of " + std::to_string(parts) + " decode column projections has the BF16 tile's bits in each projection");
                        }
                        // The decode columns are rows of bf16_columns, which the record names, and --kernels generic takes the BF16 tile a projection with the same bits (docs/CUDA.md, BF16 decode columns).
                        (void)g.take_kernel_paths();
                        g.matmul(wt, {xb.get(), 0}, {y1.get(), 0}, nin, nout, rows, {cols, 1}, Dtype::bf16);
                        const auto record = g.take_kernel_paths().launches;
                        const int row = rows <= 8 ? (kernel == "llmx_bf16_cols1" ? 1 : 0) : (rows <= 16 ? 2 : 3) + (wide.empty() ? 2 : 0);
                        const std::string named = "bf16_columns:" + std::to_string(row) + " " + kernel;
                        require(rows > 32 ? record.empty() : record.size() == 1 && record.count(named), "a " + at + " call of decode columns is recorded " + (rows > 32 ? "under no row" : "as " + named));
                        g.generic_kernels(true);
                        const auto only_tile = [&](size_t tiles) {
                            size_t other = 0;
                            const auto ran = launches(g);
                            for (const auto& [k, n] : ran) other += k == "llmx_bf16_tile_bf16" || k == "llmx_twin_bf16" ? 0 : n;
                            return ran.count("llmx_bf16_tile_bf16") && ran.at("llmx_bf16_tile_bf16") == tiles && other == 0;
                        };
                        launches(g);
                        g.matmul(wt, {xb.get(), 0}, {y1.get(), 0}, nin, nout, rows, {cols, 1}, Dtype::bf16);
                        require(only_tile(1), "a " + at + " call of decode columns under --kernels generic takes the BF16 tile alone");
                        require(std::memcmp(read(g, *y1, nout * rows).data(), all.data(), nout * rows * 4) == 0, "a " + at + " call of decode columns under --kernels generic has the BF16 tile's bits");
                        for (const size_t parts : {size_t(2), size_t(3)}) {
                            auto y2 = g.alloc(nout * rows * 4), y3 = g.alloc(nout * rows * 4), y4 = g.alloc(nout * rows * 4);
                            launches(g);
                            if (parts == 2)
                                g.matmul_group({Projection{wt, {y2.get(), 0}, nout}, Projection{wt, {y3.get(), 0}, nout}}, {xb.get(), 0}, nin, rows, {cols, 1}, Dtype::bf16);
                            else
                                g.matmul_group({Projection{wt, {y2.get(), 0}, nout}, Projection{wt, {y3.get(), 0}, nout}, Projection{wt, {y4.get(), 0}, nout}}, {xb.get(), 0}, nin, rows, {cols, 1}, Dtype::bf16);
                            require(only_tile(parts), "a " + at + " group call of " + std::to_string(parts) + " decode column projections under --kernels generic takes the BF16 tile a projection");
                            bool same = std::memcmp(read(g, *y2, nout * rows).data(), all.data(), nout * rows * 4) == 0 && std::memcmp(read(g, *y3, nout * rows).data(), all.data(), nout * rows * 4) == 0;
                            if (parts == 3) same = same && std::memcmp(read(g, *y4, nout * rows).data(), all.data(), nout * rows * 4) == 0;
                            require(same, "a " + at + " group call of " + std::to_string(parts) + " decode column projections under --kernels generic has the BF16 tile's bits in each");
                        }
                        g.generic_kernels(false);
                        const RowRun tail[1] = {{1, rows}};
                        launches(g);
                        g.matmul(wt, {xb.get(), (rows - 1) * nin}, {y1.get(), 0}, nin, nout, 1, {tail, 1}, Dtype::bf16);
                        // A run of extent 1 is a prompt of one row, which takes the one-tile decode columns as its call without runs does.
                        const auto tail_ran = launches(g);
                        require(tail_ran.count(prompt) == 1 && (rows > 1 || tail_ran.size() == 1), "a " + at + " prompt's one-row tail takes " + (rows == 1 ? "the one-tile decode columns alone" : "the BF16 tile"));
                        require(std::memcmp(read(g, *y1, nout).data(), all.data() + (rows - 1) * nout, nout * 4) == 0, "a " + at + " prompt's one-row tail has its row's bits");
                    }
                }
    }

    // The half tile's dispatch edges (product_core.hpp, product): one launch where nin is a multiple of 32, the call has two rows or more and the weights and inputs sit on 16 bytes, the exact rows otherwise with the bits of the same call at F32.
    // Offsets count floats, so 1, 2 and 4 are 4, 8 and 16 bytes; a tile call at an offset has the bits of the aligned call, and a call whose runs are all decode columns takes no tile.
    void tile_edges(Backend& g, bool bf16_tile, bool relaxed = false) {
        const size_t nout = 65, maxin = 64, maxrows = 64;
        struct Edge { size_t nin, rows, xo, wo, yo; bool add; std::vector<RowRun> runs; bool tile; };
        const std::vector<Edge> edges = {
            {32, 2, 0, 0, 0, false, {}, true}, {64, 2, 0, 0, 0, false, {}, true}, {31, 2, 0, 0, 0, false, {}, false}, {33, 2, 0, 0, 0, false, {}, false},
            {33, 64, 0, 0, 0, false, {}, false}, {32, 1, 0, 0, 0, false, {}, false}, {32, 2, 1, 0, 0, false, {}, false}, {32, 2, 2, 0, 0, false, {}, false},
            {32, 2, 4, 0, 0, false, {}, true}, {32, 2, 0, 1, 0, false, {}, false}, {32, 2, 0, 2, 0, false, {}, false}, {32, 2, 0, 4, 0, false, {}, true},
            {32, 2, 0, 0, 1, false, {}, true}, {33, 2, 0, 0, 0, true, {}, false}, {32, 2, 1, 0, 0, true, {}, false}, {32, 2, 0, 0, 0, false, {{2, 1}}, false},
        };
        for (const bool bf16 : {false, true}) {
            const bool wide = bf16 && !bf16_tile && relaxed, has = !bf16 || bf16_tile || relaxed;   // BF16 without the TF32 tile takes the wide tile only under relaxed numerics
            const std::string tile = wide ? "llmx_bf16_tile_wide" : bf16 ? "llmx_bf16_tile" : "llmx_f16_tile";
            const auto exact_kernel = [&](size_t rows) { return exact_kernel_name(g, bf16, rows); };
            const std::string half_path = wide ? "f32" : bf16 ? "f16-mma" : "f16";
            const std::vector<float> wv = row_classes::values(maxin * nout, 77u, 0.05f), x = row_classes::values(maxin * maxrows, 78u), y0 = row_classes::values(nout * maxrows, 79u);
            std::vector<uint8_t> w(wv.size() * 2);
            for (size_t i = 0; i < wv.size(); ++i) {
                const uint16_t h = bf16 ? f32_to_bf16(wv[i]) : f32_to_f16(wv[i]);
                w[2 * i] = uint8_t(h), w[2 * i + 1] = uint8_t(h >> 8);
            }
            auto wb = g.alloc(w.size() + 16), xb = g.alloc((x.size() + 4) * 4);
            auto yb = g.alloc((y0.size() + 4) * 4), yf = g.alloc((y0.size() + 4) * 4);
            std::vector<float> aligned;
            for (const Edge& e : edges) {
                const std::string at = std::string(bf16 ? "BF16 " : "F16 ") + std::to_string(e.nin) + "->" + std::to_string(nout) + " over " + std::to_string(e.rows) + " rows, offsets " + std::to_string(e.xo) +
                                       "/" + std::to_string(e.wo) + "/" + std::to_string(e.yo) + (e.add ? ", added" : "") + (e.runs.empty() ? "" : ", decode columns");
                g.write(*wb, e.wo * 4, w.data(), w.size());
                g.write(*xb, e.xo * 4, x.data(), x.size() * 4);
                const WeightView wt{bf16 ? quant::GGML_TYPE_BF16 : quant::GGML_TYPE_F16, {wb.get(), e.wo}};
                const backend::RowRuns runs{e.runs.data(), e.runs.size()};
                const auto call = [&](Buffer& y, Dtype dt) {
                    g.write(y, e.yo * 4, y0.data(), nout * e.rows * 4);
                    if (e.add) g.matmul_add(wt, {xb.get(), e.xo}, {&y, e.yo}, e.nin, nout, e.rows, runs, dt);
                    else g.matmul(wt, {xb.get(), e.xo}, {&y, e.yo}, e.nin, nout, e.rows, runs, dt);
                };
                launches(g);
                MatrixPaths paths;
                g.swap_matrix_paths(paths);
                call(*yb, Dtype::f16);
                g.swap_matrix_paths(paths);
                const auto ran = launches(g);
                const auto count = [&](const std::string& k) { const auto it = ran.find(k); return it == ran.end() ? size_t(0) : it->second; };
                const bool tiled = e.tile && has;
                require(count(tile) == (tiled ? 1u : 0u), "a " + at + (tiled ? " prompt takes the half tile once" : " prompt takes no half tile"));
                require(e.rows < 2 || tiled || count(exact_kernel(e.rows)) == 1, "a " + at + " prompt takes the exact product once");
                require(paths.take() == (tiled ? std::vector<std::string>{half_path} : std::vector<std::string>{"f32"}), "a " + at + " prompt records the path it took");
                const std::vector<float> got = read(g, *yb, e.yo + nout * e.rows);
                if (tiled) {
                    if (e.nin != 32) continue;
                    if (aligned.empty()) aligned.assign(got.begin(), got.end());
                    require(std::memcmp(got.data() + e.yo, aligned.data(), nout * e.rows * 4) == 0, "a " + at + " half tile has the bits of the aligned call");
                    continue;
                }
                call(*yf, Dtype::f32);
                require(std::memcmp(read(g, *yf, e.yo + nout * e.rows).data() + e.yo, got.data() + e.yo, nout * e.rows * 4) == 0, "a " + at + " prompt has the bits of its F32 call");
            }
            // A one-row tile run after decode columns: the columns take the exact rows, the row the half tile.
            const RowRun mixed[2] = {{3, 1}, {4, 64}};
            g.write(*wb, 0, w.data(), w.size());
            g.write(*xb, 0, x.data(), x.size() * 4);
            launches(g);
            MatrixPaths paths;
            g.swap_matrix_paths(paths);
            g.matmul({bf16 ? quant::GGML_TYPE_BF16 : quant::GGML_TYPE_F16, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, 32, nout, 4, {mixed, 2}, Dtype::f16);
            g.swap_matrix_paths(paths);
            const auto ran = launches(g);
            const auto count = [&](const std::string& k) { const auto it = ran.find(k); return it == ran.end() ? size_t(0) : it->second; };
            const std::string at = std::string(bf16 ? "a BF16" : "an F16") + " call of three decode columns and a one-row prompt";
            require(count(tile) == (has ? 1u : 0u) && count(exact_kernel(3)) == 1, at + " takes the exact product of its columns once and the half tile once where the module has it");
            require(paths.take() == (has && !wide ? std::vector<std::string>{"f32", half_path} : std::vector<std::string>{"f32"}), at + " records both paths");
            // The prompt row alone, as a chunk's one-row tail: its path follows its run's extent, never the call's rows, so it has the bits it has beside the columns.
            const std::vector<float> beside = read(g, *yb, 4 * nout);
            const RowRun tail[1] = {{1, 64}};
            launches(g);
            g.matmul({bf16 ? quant::GGML_TYPE_BF16 : quant::GGML_TYPE_F16, {wb.get(), 0}}, {xb.get(), 3 * 32}, {yf.get(), 0}, 32, nout, 1, {tail, 1}, Dtype::f16);
            const std::string alone = std::string(bf16 ? "a BF16" : "an F16") + " one-row tail of a prompt";
            require(launches(g).count(tile) == (has ? 1u : 0u), alone + " takes the half tile where the module has it");
            require(std::memcmp(read(g, *yf, nout).data(), beside.data() + 3 * nout, nout * 4) == 0, alone + " has the bits of its row in a wider call");
        }
    }

    // The one-column Q8_0 decode row of one wave of W lanes, on the host, in the kernels' order, then the xor tree from W / 2.
    // The half-block layout (int8 twin, an even block count) takes two lanes a block, each lane's half-block dots scaled in block order, and the quarter layout four lanes a block.
    float q8_row_host(const uint8_t* row, const std::vector<float>& d, const std::vector<int16_t>& q, size_t blocks, bool half, unsigned W) {
        std::vector<float> acc(W, 0.0f);
        const size_t parts = half ? 2 : 4, per = 32 / parts;
        for (size_t u = 0; u < blocks * parts; ++u) {
            const size_t b = u / parts, p = u % parts;
            const uint8_t* block = row + b * 34;
            int s = 0;
            for (size_t j = p * per; j < (p + 1) * per; ++j) s += int(int8_t(block[2 + j])) * q[b * 32 + j];
            const float dw = f16_to_f32(uint16_t(block[0] | block[1] << 8)), dd = dw * d[b];
            float& a = acc[half ? (b % (W / 2)) * 2 + p : u % W];
            a = std::fmaf(dd, float(s), a);
        }
        for (unsigned m = W / 2; m; m /= 2) {
            std::vector<float> next(W);
            for (unsigned l = 0; l < W; ++l) next[l] = acc[l] + acc[l ^ m];
            acc = next;
        }
        return acc[0];
    }

    // Each one-column Q8_0 decode build against the host's one-row build bit for bit, the paired build (two rows a wave, rows of at most 16 blocks) among them, whose idle half the one-row tree adds as +0.
    // The rows pin the zero's sign: all-zero weights, a negative scale against a zero integer dot (dw * xd = -0), and lanes whose partials cancel to an exact zero from nonzero terms.
    void q8_decode_bits(Backend& g) {
        const unsigned W = caps.subgroup_size;
        const size_t nout = 33;
        DeviceProfile& profile = profile_of(g);
        const uint32_t keep = profile.q8_decode_two_rows_from;
        const size_t four = profile.q8_decode_four_steps_from;
        // Row widths reach the step rule's edges (63 to 65, 254 to 257 blocks), the held rule's (32 to 34, 286 to 290), its five- and six-span step (160 to 162) and step tails.
        // Output counts reach both edges of the two-row rule at both profiles' values.
        for (size_t blocks0 : {size_t(8), size_t(16), size_t(18), size_t(20), size_t(24), size_t(32), size_t(33), size_t(34), size_t(40), size_t(63), size_t(64), size_t(65), size_t(80), size_t(96),
                               size_t(128), size_t(136), size_t(160), size_t(162), size_t(191), size_t(192), size_t(193), size_t(254), size_t(255), size_t(256), size_t(257), size_t(286), size_t(288), size_t(290)}) {
            const size_t nin = blocks0 * 32;
            const size_t blocks = nin / 32;
            std::vector<uint8_t> w = q8_matrix(nin, nout, uint32_t(nin + 5));
            const auto set_scale = [&](size_t o, size_t b, float s) {
                const uint16_t h = f32_to_f16(s);
                w[(o * blocks + b) * 34] = uint8_t(h), w[(o * blocks + b) * 34 + 1] = uint8_t(h >> 8);
            };
            for (size_t b = 0; b < blocks; ++b) {
                std::memset(&w[(0 * blocks + b) * 34], 0, 34);          // row 0: all zero
                std::memset(&w[(1 * blocks + b) * 34 + 2], 0, 32);      // row 1: values zero under negative scales
                set_scale(1, b, -0.25f - 0.01f * float(b));
                if (b % 2) {
                    // Row 2: each odd block the even block before it negated, so on a block-periodic twin a lane's partial cancels its partner's exactly.
                    std::memcpy(&w[(2 * blocks + b) * 34], &w[(2 * blocks + b - 1) * 34], 34);
                    for (size_t j = 0; j < 32; ++j) w[(2 * blocks + b) * 34 + 2 + j] = uint8_t(-int8_t(w[(2 * blocks + b) * 34 + 2 + j]));
                }
            }
            const std::vector<float> rnd = row_classes::values(nin, uint32_t(nin + 6));
            std::vector<float> periodic(nin);
            for (size_t i = 0; i < nin; ++i) periodic[i] = rnd[i % 32];
            // Rows past the special ones repeat the first 33, so a call of many outputs holds them too.
            const size_t nmax = 4097;
            const std::vector<uint8_t> first = w;
            for (size_t o = nout; o < nmax; ++o) w.insert(w.end(), first.begin() + (o % nout) * blocks * 34, first.begin() + (o % nout + 1) * blocks * 34);
            auto wb = g.adopt(w.data(), w.size()), yb = g.alloc(nmax * 4);
            const std::vector<float>* inputs[] = {&rnd, &periodic};
            for (const std::vector<float>* xv : inputs) {
                auto xb = g.adopt(xv->data(), nin * 4);
                for (Dtype dt : {Dtype::f16, Dtype::int8}) {
                    const bool half = dt == Dtype::int8 && blocks % 2 == 0;
                    const float L = dt == Dtype::int8 ? 127.0f : 32767.0f;
                    std::vector<float> d(blocks);
                    std::vector<int16_t> q(nin);
                    for (size_t b = 0; b < blocks; ++b) twin_rule(xv->data() + b * 32, d[b], q.data() + b * 32, L);
                    for (const auto& [from, n] : std::vector<std::pair<uint32_t, size_t>>{{2560, 1}, {2560, 2}, {2560, nout}, {2560, 2559}, {2560, 2560}, {2560, 4097}, {4096, 4095}, {4096, 4096}}) {
                        if (dt == Dtype::f16 && from == 4096) continue;
                        const RowRun rr{1, 1};
                        profile.q8_decode_two_rows_from = from;
                        launches(g);
                        g.matmul({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, n, 1, {&rr, 1}, dt);
                        profile.q8_decode_two_rows_from = keep;
                        const std::vector<float> y = read(g, *yb, n);
                        std::string ran;
                        for (const auto& [k, v] : launches(g))
                            if (k.rfind("llmx_q8_0", 0) == 0) ran += k;
                        // A row of two to nine spans of blocks, five on a 32-lane wave, takes one row a wave with all its steps loaded at once, whatever the outputs.
                        // Other half-block rows run one row a wave for few outputs and two for many, paired up to 16 blocks a row, and under two spans one step a load, two rows a wave from the profile's four-step width four.
                        const bool narrow = blocks < W;
                        const size_t spans = (blocks + W / 2 - 1) / (W / 2);
                        // With the dot module a 16-bit row walks a short input at many outputs and gives a long input of few outputs a wave a row (rows_launch).
                        const size_t units = caps.compute_units;
                        const std::string rows16 = !caps.integer_dot                                                         ? "llmx_q8_0_rows16_1"
                                                   : nin <= 512 && n / 4 >= size_t(profile.row_walk_waves_per_cu) * units ? "llmx_q8_0_rows16_1_walk1"
                                                   : nin >= 4096 && n <= 8 * units                                         ? "llmx_q8_0_rows16_1_single"
                                                                                                                           : "llmx_q8_0_rows16_1";
                        const std::string want = !half                   ? (dt == Dtype::int8 ? std::string("llmx_q8_0_rows8_1") : rows16)
                                                 : W == 64 && blocks <= 16 ? "llmx_q8_0_half8_1p"
                                                 : spans >= 2 && spans <= (W == 64 ? 9u : 5u) ? "llmx_q8_0_half8_1h" + std::to_string(spans)
                                                 : n < from              ? (narrow ? "llmx_q8_0_half8_1s1" : "llmx_q8_0_half8_1")
                                                 : narrow                ? "llmx_q8_0_half8_1r2s1"
                                                 : blocks >= four        ? "llmx_q8_0_half8_1r2s4"
                                                                         : "llmx_q8_0_half8_1r2";
                        const std::string what = "a Q8_0 decode row " + std::to_string(nin) + " wide, " + std::to_string(n) + " outputs from " + std::to_string(from) + ", " + dtype_name(dt) +
                                                 (xv == &periodic ? ", periodic twin" : "");
                        require(ran == want, what + " runs " + want + " (ran " + ran + ")");
                        bool ok = true;
                        for (size_t o = 0; o < n; ++o) {
                            const float h = q8_row_host(w.data() + o * blocks * 34, d, q, blocks, half, W);
                            ok = ok && std::memcmp(&h, &y[o], 4) == 0;
                        }
                        require(ok, what + ": every row the one-row build's bits");
                        bool zero = true;
                        for (size_t o = 0; o < std::min<size_t>(n, 2); ++o) zero = zero && y[o] == 0.0f && !std::signbit(y[o]);
                        require(zero, what + ": the zero rows are +0");
                        if (xv == &periodic && n > 2 && blocks % 2 == 0) require(y[2] == 0.0f && !std::signbit(y[2]), what + ": the cancelling row is +0");
                    }
                }
            }
        }
    }

    // A Q8_0 decode call of 2 to 128 columns at int8 or 2 to 8 at block-int16 against each column computed alone, bit for bit, by the build it names, over rows of 1024 values (one block step a lane) and 2560 (several).
    // The build each column count and output count takes is listed in docs/TESTS.md (backend-rocm).
    void q8_columns_bits_at(Backend& g, size_t nin) {
        const auto live = g.take_kernel_paths().live;
        const bool exact = std::find(live.begin(), live.end(), "rows_columns:1") != live.end();
        const uint32_t waves = profile_of(g).row_four_waves_per_cu, waves_narrow = profile_of(g).row_four_waves_narrow;
        const size_t edge = size_t(4) * waves * caps.compute_units, edge_narrow = size_t(4) * waves_narrow * caps.compute_units;
        // The rule is rows_a_cluster at a whole subgroup and a cap of four.
        require(rows_a_cluster(caps, edge - 1, caps.subgroup_size, 4, waves) < 4 && rows_a_cluster(caps, edge, caps.subgroup_size, 4, waves) == 4,
                "rows_a_cluster at a whole subgroup takes four rows from row_build's edge on and fewer one row below it");
        require(rows_a_cluster(caps, edge_narrow - 1, caps.subgroup_size, 4, waves_narrow) < 4 && rows_a_cluster(caps, edge_narrow, caps.subgroup_size, 4, waves_narrow) == 4,
                "rows_a_cluster at a whole subgroup takes four rows from row_build's narrow edge on and fewer one row below it");
        const size_t big = nin == 6144 ? 2561 : std::max<size_t>({edge + 1, edge_narrow, 4097});
        const size_t most = nin == 6144 ? 8 : 128;
        const std::vector<uint8_t> w = q8_matrix(nin, big, 27);
        auto wb = g.adopt(w.data(), w.size());
        const std::vector<float> x = row_classes::values(nin * most, 28);
        std::vector<BufferPtr> xs;
        for (size_t c = 0; c < most; ++c) xs.push_back(g.adopt(x.data() + c * nin, nin * 4));
        // The output past a call's columns holds a sentinel, which the build's padding columns must not overwrite.
        const std::vector<float> fill(big * most, -12345.0f);
        auto xb = g.adopt(x.data(), x.size() * 4), yb = g.alloc(big * most * 4);
        // One call's Q8_0 kernels by name, its output past its columns, and every column against the one-column call.
        const auto call = [&](size_t n, size_t cols, const std::string& what, Dtype dtype = Dtype::int8) {
            const RowRun rr{cols, 1};
            g.write(*yb, 0, fill.data(), n * most * 4);
            launches(g);
            (void)g.take_kernel_paths();
            g.matmul({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, n, cols, {&rr, 1}, dtype);
            std::map<std::string, size_t> ran;
            for (const auto& [k, v] : launches(g))
                if (k.rfind("llmx_q8_0", 0) == 0) ran[k] = v;
            if (dtype == Dtype::f16) {
                const auto record = g.take_kernel_paths();
                const bool four = n >= edge;
                const std::string name = "llmx_q8_0_rows16_" + std::to_string(cols <= 2 ? 2 : cols <= 4 ? 4 : 8) + (four ? "_r4" : "");
                require(ran.size() == 1 && ran.count(name) && ran.at(name) == 1, what + ": runs " + name);
                require(four ? record.launches == std::map<std::string, size_t>{{"rows_columns:4 " + name, 1}} : record.launches.empty(),
                        what + ": four-row rule at the output threshold");
            }
            const std::vector<float> y = read(g, *yb, n * most);
            require(std::memcmp(y.data() + n * cols, fill.data(), n * (most - cols) * 4) == 0, what + ": the output past its columns unchanged");
            if (dtype == Dtype::f16 && n >= edge) {
                g.generic_kernels(true);
                g.write(*yb, 0, fill.data(), n * most * 4);
                launches(g);
                g.matmul({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, n, cols, {&rr, 1}, dtype);
                const auto generic = launches(g);
                g.generic_kernels(false);
                const std::string name = "llmx_q8_0_rows16_" + std::to_string(cols <= 2 ? 2 : cols <= 4 ? 4 : 8);
                require(generic.count(name) && generic.at(name) == 1, what + ": generic two-row product");
                const auto ref = read(g, *yb, n * most);
                require(std::memcmp(y.data(), ref.data(), y.size() * 4) == 0, what + ": matches the two-row product");
            }
            bool ok = true;
            for (size_t c = 0; c < cols; ++c) {
                const RowRun one{1, 1};
                g.matmul({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xs[c].get(), 0}, {yb.get(), 0}, nin, n, 1, {&one, 1}, dtype);
                const std::vector<float> y1 = read(g, *yb, n);
                ok = ok && std::memcmp(y1.data(), y.data() + c * n, n * 4) == 0;
            }
            require(ok, what + ": every column the one-column call's bits");
            return ran;
        };
        if (nin == 6144) {
            for (size_t n : {2559, 2560, 2561}) {
                const auto ran = call(n, 5, "Q8_0 five columns with 6144 inputs and " + std::to_string(n) + " outputs");
                const bool five = exact && n == 2560 && n >= edge;
                const std::string name = five ? "llmx_q8_0_half8_5_r4" : n >= edge ? "llmx_q8_0_half8_8_r4" : "llmx_q8_0_half8_8";
                require(ran.size() == 1 && ran.count(name) && ran.at(name) == 1, "Q8_0 output projection runs " + name);
            }
            return;
        }
        for (size_t n : {edge - 1, edge, edge + 1})
            for (size_t cols = 2; cols <= 8; ++cols)
                call(n, cols, "Q8_0 block-int16 at " + std::to_string(cols) + " columns and " + std::to_string(n) + " outputs", Dtype::f16);
        // A wide block-int16 product must keep the original two-row build available.
        for (const size_t n : {edge - 1, edge, edge + 1}) {
            for (size_t cols = 9; cols <= 16; ++cols) {
                if (n != edge && cols != 9 && cols != 16) continue;
                const RowRun run{cols, 1};
                const auto wide = [&](bool generic) {
                    const bool split = !generic && caps.subgroup_size == 64 && n >= edge;
                    const std::string name = split ? "llmx_q8_0_rows16_16_r4" : "llmx_q8_0_rows16_16";
                    g.generic_kernels(generic);
                    g.write(*yb, 0, fill.data(), (n * cols + 1) * 4);
                    launches(g);
                    (void)g.take_kernel_paths();
                    g.matmul({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, n, cols, {&run, 1}, Dtype::f16);
                    const auto ran = launches(g);
                    const auto record = g.take_kernel_paths();
                    require(ran.count(name) && ran.at(name) == 1, "Q8_0 wide decode runs " + name);
                    require(split ? record.launches == std::map<std::string, size_t>{{"rows_columns:5 " + name, 1}} : record.launches.empty(), "Q8_0 wide plan row");
                    auto y = read(g, *yb, n * cols + 1);
                    require(y.back() == fill.front(), "Q8_0 wide output guard");
                    return y;
                };
                const auto ordinary = wide(true);
                const auto selected = wide(false);
                require(std::memcmp(ordinary.data(), selected.data(), ordinary.size() * 4) == 0, "Q8_0 wide decode matches its two-row twin");
            }
        }
        std::vector<size_t> counts = {size_t(33), edge - 1, edge};
        if (edge_narrow != edge) {
            counts.push_back(edge_narrow - 1);
            if (edge_narrow != big) counts.push_back(edge_narrow);
        }
        counts.push_back(big);
        for (const size_t n : counts) {
            const std::string r4 = n >= edge ? "_r4" : "", r4_narrow = n >= edge_narrow ? "_r4" : "";
            for (size_t cols = 2; cols <= 16; ++cols) {
                if (cols > 8 && cols < 16 && n != big) continue;
                const std::string what = "a Q8_0 int8 decode call of " + std::to_string(cols) + " columns, " + std::to_string(n) + " outputs";
                std::string ran;
                for (const auto& [k, v] : call(n, cols, what)) ran += k;
                // 9 and 10 columns take the 11-column build (docs/STATUS-2026-11.md, ROCm wide decode columns).
                const size_t build = cols <= 2 ? 2 : cols <= 4 ? 4 : cols <= 8 ? 8 : std::max<size_t>(cols, 11);
                const bool four = build == 2 || build == 4 || build == 8 || build == 16;
                const bool short_four = exact && nin == 2560 && cols == 5 && n >= edge;
                const std::string want = "llmx_q8_0_half8_" + std::to_string(short_four ? cols : build) + (four ? (build <= 4 ? r4_narrow : r4) : "");
                require(ran == want, what + " runs " + want + " (ran " + ran + ")");
            }
            // Past 16 columns one launch takes every 16-column chunk, a last chunk of 9 to 15 columns inside it, and 1 to 8 columns left over their own build.
            for (const size_t cols : std::initializer_list<size_t>{17, 24, 25, 31, 32, 33, 48, 64, 100, 127, 128}) {
                const std::string what = "a Q8_0 int8 decode call of " + std::to_string(cols) + " columns, " + std::to_string(n) + " outputs";
                std::map<std::string, size_t> ran = call(n, cols, what);
                const size_t tail = cols % 16;
                const bool one = cols / 16 > 1 || tail > 8;
                const std::string wide = "llmx_q8_0_half8_16y" + r4, chunk = "llmx_q8_0_half8_16" + r4;
                size_t total = 0;
                for (const auto& kv : ran) total += kv.second;
                const size_t want = 1 + (tail > 0 && tail <= 8);
                require(ran[wide] == (one ? 1u : 0u) && ran[chunk] == (one ? 0u : 1u) && total == want,
                        what + " runs " + (one ? wide : chunk) + " once and " + std::to_string(want) + " launches in all");
            }
        }
    }

    void q8_columns_bits(Backend& g) {
        q8_columns_bits_at(g, 1024);
        q8_columns_bits_at(g, 2560);
        q8_columns_bits_at(g, 6144);
    }

    // Every MXFP4 decode build against the host's row bit for bit in both twins: dense rows of 1 to 16 columns, routed entries and the grouped builds of 2, 4 and 8.
    // The widths take 4 to 1040 units a row, on both sides of 32 and 64, with DeepSeek-V4.1-Flash's 2304 and 5120, a 65-block row, and the quad rows' edges: 15 to 18 and 20 blocks, 256 blocks (the staging loop's two passes) and 260.
    void mxfp4_decode_bits(Backend& g) {
        const unsigned wave = caps.subgroup_size;
        const uint32_t T = quant::GGML_TYPE_MXFP4;
        const size_t nout = 40, ne = 4, cols = 16, K = 2;
        size_t quad_runs = 0;
        for (size_t nin : {size_t(32), size_t(224), size_t(256), size_t(288), size_t(480), size_t(512), size_t(544), size_t(576), size_t(640), size_t(2080), size_t(2304), size_t(5120), size_t(8192), size_t(8320)}) {
            const size_t blocks = nin / 32, rowb = blocks * 17;
            // 64 experts of rows, so the routed calls over 64 have them all; the entries pick among the first 4.
            const std::vector<uint8_t> w = typed_matrix(T, nin, nout * 64, uint32_t(nin + 3));
            const std::vector<float> x = row_classes::values(nin * cols, uint32_t(nin + 4));
            std::vector<uint32_t> ids(cols * K);
            for (size_t c = 0; c < cols; ++c)
                for (size_t k = 0; k < K; ++k) ids[c * K + k] = uint32_t((c + 3 * k) % ne);
            const std::vector<float> wts(cols * K, 0.5f);
            auto wb = g.adopt(w.data(), w.size()), xb = g.adopt(x.data(), x.size() * 4), ib = g.adopt(ids.data(), ids.size() * 4), tb = g.adopt(wts.data(), wts.size() * 4);
            auto yb = g.alloc(nout * ne * cols * 4);
            for (Dtype dt : {Dtype::f16, Dtype::int8}) {
                const float L = dt == Dtype::int8 ? 127.0f : 32767.0f;
                std::vector<std::vector<float>> d(cols, std::vector<float>(blocks));
                std::vector<std::vector<int16_t>> q(cols, std::vector<int16_t>(nin));
                for (size_t c = 0; c < cols; ++c)
                    for (size_t b = 0; b < blocks; ++b) twin_rule(x.data() + c * nin + b * 32, d[c][b], q[c].data() + b * 32, L);
                const std::string tw = dt == Dtype::int8 ? "8" : "16", at = std::to_string(nin) + " wide, " + dtype_name(dt);
                const auto bits = [&](const std::vector<float>& y, const std::vector<std::pair<size_t, size_t>>& rc, const std::string& what) {
                    bool ok = true;
                    for (size_t i = 0; ok && i < rc.size(); ++i) {
                        const float h = mxfp4_row_host(w.data() + rc[i].first * rowb, d[rc[i].second], q[rc[i].second].data(), blocks, wave);
                        ok = std::memcmp(&h, &y[i], 4) == 0;
                        if (!ok) std::fprintf(stderr, "  output %zu: %.9g against %.9g\n", i, y[i], h);
                    }
                    require(ok, what + ": every output the host row's bits");
                };
                // A one-column 8-bit call takes MXFP4's quad rows exactly where the shared rule gives them at the 32-lane cluster a 64-lane wave gives rows of 16 blocks or more (twin_checks.hpp, quad_build).
                const bool quad = twin_checks::quad_build(quant::GGML_TYPE_MXFP4, dt, nin, wave);
                const auto ran = [&](const std::string& build, const std::string& quad_build, const std::string& what, bool one_column) {
                    const auto l = launches(g);
                    const bool takes = one_column && quad;
                    require(l.count(takes ? quad_build : build) > 0, what + " runs " + (takes ? quad_build : build));
                    require(l.count(takes ? build : quad_build) == 0, what + " does not run " + (takes ? build : quad_build));
                    quad_runs += takes;
                };
                for (size_t n : {size_t(1), size_t(2), size_t(3), size_t(5), size_t(9), size_t(16)}) {
                    const RowRun rr{n, 1};
                    launches(g);
                    g.matmul({T, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, nout * ne, n, {&rr, 1}, dt);
                    const std::string what = "MXFP4 decode rows " + at + ", " + std::to_string(n) + " columns";
                    ran("llmx_mxfp4_rows" + tw + "_" + std::to_string(n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : 16), "llmx_mxfp4_quad_rows8_1", what, n == 1);
                    std::vector<std::pair<size_t, size_t>> rc;
                    for (size_t c = 0; c < n; ++c)
                        for (size_t o = 0; o < nout * ne; ++o) rc.push_back({o, c});
                    bits(read(g, *yb, nout * ne * n), rc, what);
                }
                // 64 experts keep the entries below the grouped builds' break-even; over 4 the average entries an expert pick g2, g4 and g8.
                const std::pair<size_t, size_t> cases[] = {{64, 1}, {64, 6}, {4, 1}, {4, 6}, {4, 16}};
                for (const auto& [n_expert, n] : cases) {
                    const RowRun rr{n, 1};
                    const Backend::Routing routing{{ib.get(), 0}, {tb.get(), 0}, K, n_expert};
                    launches(g);
                    g.matmul_experts({Projection{{T, {wb.get(), 0}}, {yb.get(), 0}, nout}}, {xb.get(), 0}, nin, n, routing, {&rr, 1}, dt);
                    const size_t avg = n * K / std::min(n_expert, n * K);
                    const std::string build = "llmx_mxfp4_routed" + tw + (n_expert == 64 ? "" : avg <= 2 ? "_g2" : avg <= 4 ? "_g4" : "_g8");
                    const std::string what = "MXFP4 routed decode " + at + ", " + std::to_string(n) + " columns over " + std::to_string(n_expert) + " experts";
                    ran(build, "llmx_mxfp4_quad_routed8", what, n_expert == 64);
                    std::vector<std::pair<size_t, size_t>> rc;
                    for (size_t e = 0; e < n * K; ++e)
                        for (size_t o = 0; o < nout; ++o) rc.push_back({ids[e] * nout + o, e / K});
                    bits(read(g, *yb, nout * n * K), rc, what);
                }
            }
        }
        require(wave != 64 || quad_runs > 0, "MXFP4 decode takes the quad rows on a 64-lane wave");
    }
};
// A diagnostics backend's kernel_times after an F32 product and an output head's names every kernel its launches name, the head's with " head" after it, and counts them all.
// Each time is at least 0 and their sum is positive, since an event timer may give 0 for a launch shorter than its resolution, unless the reading is coarse, whose short kernels read wrong; a backend made without diagnostics times nothing.
inline void kernel_times(Backend& timed, Backend& plain, const Launches& launches, const Require& require) {
    const size_t nin = 1024, nout = 256, rows = 4;
    std::vector<float> w(nin * nout), x(nin * rows);
    for (size_t i = 0; i < w.size(); ++i) w[i] = float(int(i % 13) - 6) / 8.0f;
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 7) - 3) / 4.0f;
    for (Backend* b : {&timed, &plain}) {
        const BufferPtr wb = b->adopt(w.data(), w.size() * sizeof(float)), xb = b->adopt(x.data(), x.size() * sizeof(float));
        const BufferPtr yb = b->alloc(nout * rows * sizeof(float), backend::Memory::device);
        b->sync();
        (void)b->kernel_times();
        (void)launches(*b);
        std::map<std::string, size_t> ran;
        for (const bool head : {false, true}) {
            if (head) b->matmul_logits({quant::GGML_TYPE_F32, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, nout, rows, {}, Dtype::f32);
            else b->matmul({quant::GGML_TYPE_F32, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, nout, rows, {}, Dtype::f32);
            for (const auto& [name, count] : launches(*b)) ran[name + (head ? " head" : "")] += count;
        }
        const Backend::KernelTimes t = b->kernel_times();
        if (b == &plain) {
            require(t.kernels.empty() && t.dispatches == 0 && t.gaps.empty(), "a backend made without diagnostics times no kernels");
            continue;
        }
        size_t launched = 0;
        double total = 0.0;
        std::string named;
        for (const auto& [name, count] : ran) {
            launched += count;
            const auto it = std::find_if(t.kernels.begin(), t.kernels.end(), [&](const auto& k) { return k.first == name; });
            require(it != t.kernels.end() && (t.coarse || it->second >= 0.0), "kernel_times names " + name + " with a time of at least 0");
            if (it != t.kernels.end()) total += it->second;
            named += " " + name;
        }
        require(t.coarse || total > 0.0, "kernel_times gives the launches of" + named + " a positive time in all: " + std::to_string(total) + " ms");
        require(!ran.empty() && t.dispatches == launched, "kernel_times counts the " + std::to_string(launched) + " launches of" + named + ": " + std::to_string(t.dispatches));
    }
}

// A host 1 ms behind its device between each timed op's start event and its launch shows as idle, not as op time, at a chunk of one op and at the profile's chunk.
// A coarse reading (KernelTimes::coarse) is held to the idle alone, since its few-microsecond ops read wrong.
inline void host_stall(Backend& timed, const std::function<DeviceProfile&(Backend&)>& profile, const std::function<void(Backend&, std::chrono::microseconds)>& delay,
                       const Require& require) {
    const size_t n = 1024, ops = 6;
    const std::vector<float> x(n, 1.0f);
    const BufferPtr xb = timed.adopt(x.data(), n * sizeof(float));
    DeviceProfile& p = profile(timed);
    const uint32_t chunk = p.dispatch_chunk;
    const auto run = [&](uint32_t at, std::chrono::microseconds stall) {
        p.dispatch_chunk = at;
        timed.sync();
        (void)timed.kernel_times();
        delay(timed, stall);
        for (size_t i = 0; i < ops; ++i) timed.add({xb.get(), 0}, {xb.get(), 0}, n);
        Backend::KernelTimes t = timed.kernel_times();
        delay(timed, std::chrono::microseconds(0));
        p.dispatch_chunk = chunk;
        double ms = 0, idle = 0;
        for (const auto& k : t.kernels) ms += k.second;
        for (double g : t.gaps) idle += g;
        return std::make_tuple(ms, idle, t.coarse);
    };
    (void)run(1, std::chrono::microseconds(0));
    for (const uint32_t at : {uint32_t(1), chunk}) {
        const auto [ms, idle, coarse] = run(at, std::chrono::microseconds(1000));
        std::printf("  host stall of 1 ms an op at a chunk of %u: %.3f ms of op time%s, %.3f ms idle over %zu ops\n", at, ms, coarse ? " (coarse, not held)" : "", idle, ops);
        require(coarse || ms < 0.5 * ops, "a host stall before each launch at a chunk of " + std::to_string(at) + " is not op time: " + std::to_string(ms) + " ms over " + std::to_string(ops) + " ops");
        if (at == 1) require(idle >= 0.9 * (ops - 1), "a host stall before each flush is idle between the ops: " + std::to_string(idle) + " ms");
    }
}

// Buffers dropped on the timing backend and on another backend of its device are freed, and host memory written, while the timing backend issues long flushes, its host slowed by `delay`, and nothing hangs.
// A free, a stream synchronise or a copy into host memory that waited behind a flush's closed gate would never return, so a watchdog ends the process after a minute.
inline void gated_drop(Backend& timed, Backend& other, const std::function<void(Backend&, std::chrono::microseconds)>& delay, const Require& require) {
    const size_t n = 1024, rounds = 8, ops = 96;
    const std::vector<float> x(n, 1.0f);
    const BufferPtr xb = timed.adopt(x.data(), n * sizeof(float));
    std::atomic<bool> done{false};
    std::thread watchdog([&] {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (!done && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (done) return;
        std::printf("gated_drop: a buffer dropped or host memory written while a timing backend's flush was open hung the process: FAIL\n");
        std::fflush(stdout);
        std::_Exit(1);
    });
    size_t dropped = 0;
    for (Backend* owner : {&timed, &other}) {
        timed.sync();
        (void)timed.kernel_times();
        delay(timed, std::chrono::microseconds(500));
        for (size_t r = 0; r < rounds; ++r) {
            (void)owner->alloc(n * sizeof(float), backend::Memory::device);
            (void)owner->submit();
            ++dropped;
            for (size_t i = 0; i < ops; ++i) timed.add({xb.get(), 0}, {xb.get(), 0}, n);
        }
        delay(timed, std::chrono::microseconds(0));
        timed.sync();
        owner->sync();
        (void)timed.kernel_times();
    }
    // Each round's word, written into host-visible memory between the adds, lands in order with them.
    const BufferPtr words = timed.alloc(rounds * sizeof(uint32_t), backend::Memory::host_visible);
    delay(timed, std::chrono::microseconds(500));
    for (uint32_t r = 0; r < rounds; ++r) {
        for (size_t i = 0; i < ops; ++i) timed.add({xb.get(), 0}, {xb.get(), 0}, n);
        const uint32_t word = 0x5a5a0000u + r;
        timed.write(*words, r * sizeof(uint32_t), &word, sizeof word);
    }
    delay(timed, std::chrono::microseconds(0));
    std::vector<uint32_t> got(rounds);
    timed.read(*words, 0, got.data(), rounds * sizeof(uint32_t));
    (void)timed.kernel_times();
    done = true;
    watchdog.join();
    require(dropped == 2 * rounds, "buffers dropped during a timing backend's open flushes are freed without a hang");
    for (uint32_t r = 0; r < rounds; ++r) require(got[r] == 0x5a5a0000u + r, "a word written into host-visible memory during a timing backend's open flushes lands: round " + std::to_string(r));
}

// NVFP4 under its tensor's F32 scales at MiniMax-M3.1-Flash's expert width: the F32 class on the exact family (kernels/f32_fp8_rows.h, ExactNVFP4), the f16 and int8 classes on the twins, one factor a projection.
// Embeddings are the CPU's rows bit for bit, F32 products the F32 product of those rows bit for bit, twin products within twin_close's bound, and a routed entry its expert's one-row product in its class.
inline void nvfp4_scales(Backend& g, Backend& c, const Launches& launches, const char* prompt_tile16, const Require& require) {
    const uint32_t T = quant::GGML_TYPE_NVFP4;
    const size_t nin = 3072, nout = 96, ne = 4, K = 2, cols = 5;
    // Every scale byte occurs, 0, 127 and those with the top bit among them, since the seeded bytes fill each block's four scales.
    const std::vector<uint8_t> w = typed_matrix(T, nin, ne * nout, 61);
    const std::vector<float> factors = {0.0123457f, 3.14159274f, 1.0f, -0.70710677f}, one = {0.0123457f};
    const std::vector<float> x = row_classes::values(nin * cols, 67);
    const size_t eb = quant::row_bytes(T, nin, nout);
    auto gw = g.adopt(w.data(), w.size()), gs = g.adopt(factors.data(), ne * 4), g1 = g.adopt(one.data(), 4), gx = g.adopt(x.data(), x.size() * 4);
    auto cw = c.adopt(w.data(), w.size()), cs = c.adopt(factors.data(), ne * 4);
    std::vector<uint32_t> every(nout);
    for (size_t i = 0; i < nout; ++i) every[i] = uint32_t(i);
    std::vector<std::vector<float>> rows(ne);
    std::map<std::string, size_t> ran;
    const auto note = [&] {
        for (const auto& [name, n] : launches(g)) ran[name] += n;
    };
    note();
    ran.clear();
    for (size_t e = 0; e < ne; ++e) {
        const std::string at = "NVFP4 expert " + std::to_string(e) + " under factor " + std::to_string(factors[e]);
        const std::vector<uint8_t> we(w.begin() + e * eb, w.begin() + (e + 1) * eb);
        const WeightView cv{T, {cw.get(), e * eb / 4}, {cs.get(), e}, 1}, gv{T, {gw.get(), e * eb / 4}, {gs.get(), e}, 1};
        auto ce = c.alloc(nout * nin * 4), ge = g.alloc(nout * nin * 4);
        c.embed({ce.get(), 0}, cv, nin, nout, every.data(), nout);
        g.embed({ge.get(), 0}, gv, nin, nout, every.data(), nout);
        note();
        rows[e] = read(c, *ce, nout * nin);
        require(!std::memcmp(rows[e].data(), read(g, *ge, nout * nin).data(), nout * nin * 4), "a scaled " + at + " embedding gives the CPU's rows, bit for bit");
        auto fw = g.adopt(rows[e].data(), nout * nin * 4), want = g.alloc(nout * cols * 4), got = g.alloc(nout * cols * 4);
        for (size_t n : {size_t(1), cols}) {
            g.matmul({quant::GGML_TYPE_F32, {fw.get(), 0}}, {gx.get(), 0}, {want.get(), 0}, nin, nout, n, {}, Dtype::f32);
            const std::vector<float> f = read(g, *want, nout * n);
            for (Dtype dt : {Dtype::f32, Dtype::f16, Dtype::int8}) {
                note();
                g.matmul(gv, {gx.get(), 0}, {got.get(), 0}, nin, nout, n, {}, dt);
                note();
                const std::vector<float> y = read(g, *got, nout * n);
                if (dt == Dtype::f32) {
                    require(!std::memcmp(f.data(), y.data(), nout * n * 4), "a scaled " + at + " product of " + std::to_string(n) + " rows in f32 is the F32 product of its decoded rows, bit for bit");
                    continue;
                }
                std::vector<size_t> every(n);
                for (size_t r = 0; r < n; ++r) every[r] = r;
                bool ok = twin_close(T, we, rows[e], x, nin, nout, every, dt == Dtype::int8 ? 127.0f : 32767.0f, y);
                require(ok, "a scaled " + at + " product of " + std::to_string(n) + " rows in " + dtype_name(dt) + " is within 1e-6 of a double sum over the twin of its decoded rows");
                // A group of two scaled projections takes one joint twin call (matmul_group), each under its factor.
                auto g2 = g.alloc(nout * n * 4);
                note();
                g.matmul_group({Projection(gv, {got.get(), 0}, nout), Projection(gv, {g2.get(), 0}, nout)}, {gx.get(), 0}, nin, n, {}, dt);
                note();
                for (const auto* out : {got.get(), g2.get()}) {
                    const std::vector<float> yg = read(g, *out, nout * n);
                    ok = twin_close(T, we, rows[e], x, nin, nout, every, dt == Dtype::int8 ? 127.0f : 32767.0f, yg);
                    require(ok, "a group of two scaled " + at + " projections of " + std::to_string(n) + " rows in " + dtype_name(dt) + " is within the twin bound in each");
                }
            }
        }
    }
    std::vector<uint32_t> ids(cols * K);
    for (size_t r = 0; r < cols; ++r)
        for (size_t k = 0; k < K; ++k) ids[r * K + k] = uint32_t((r + 3 * k) % ne);
    const std::vector<float> wts(cols * K, 0.5f);
    auto gi = g.adopt(ids.data(), ids.size() * 4), gt = g.adopt(wts.data(), wts.size() * 4), gy = g.alloc(cols * K * nout * 4), gd = g.alloc(nout * 4);
    const Backend::Routing routing{{gi.get(), 0}, {gt.get(), 0}, K, ne};
    for (size_t count : {ne, size_t(1)}) {
        const std::string at = count == 1 ? "one factor" : "a factor an expert";
        g.matmul_experts({Projection{{T, {gw.get(), 0}, {count == 1 ? g1.get() : gs.get(), 0}, count}, {gy.get(), 0}, nout}}, {gx.get(), 0}, nin, cols, routing, {}, Dtype::f16);
        note();
        const std::vector<float> y = read(g, *gy, cols * K * nout);
        for (size_t e = 0; e < cols * K; ++e) {
            const size_t id = ids[e];
            g.matmul({T, {gw.get(), id * eb / 4}, {count == 1 ? g1.get() : gs.get(), count == 1 ? 0 : id}, 1}, {gx.get(), e / K * nin}, {gd.get(), 0}, nin, nout, 1, {}, count == 1 ? Dtype::f16 : Dtype::f32);
            require(!std::memcmp(y.data() + e * nout, read(g, *gd, nout).data(), nout * 4), "routed NVFP4 entry " + std::to_string(e) + " under " + at + " is its expert's one-row product in its class, bit for bit");
        }
    }
    // A stack of gate and up rows a factor an expert, as Inkling 2 stores ffn_gate_up_exps: each run is a window of its expert matrix under that expert's factor (Op::expert_window).
    {
        const std::vector<uint8_t> s = typed_matrix(T, nin, ne * 2 * nout, 73);
        auto sw = g.adopt(s.data(), s.size()), gu = g.alloc(cols * K * nout * 4), uu = g.alloc(cols * K * nout * 4);
        Projection gate{{T, {sw.get(), 0}, {gs.get(), 0}, ne}, {gu.get(), 0}, nout}, up = gate;
        gate.pitch = up.pitch = 2 * nout;
        up.first = nout, up.out = {uu.get(), 0};
        bool windowed = true;
        try {
            g.matmul_experts({gate, up}, {gx.get(), 0}, nin, cols, routing, {}, Dtype::f32);
        } catch (const std::exception&) {
            windowed = false;
        }
        require(windowed, "a routed window over NVFP4 matrices with a factor an expert is taken, as the CPU takes it");
        for (size_t e = 0; windowed && e < cols * K; ++e)
            for (const auto& [out, first] : {std::pair{gu.get(), size_t(0)}, std::pair{uu.get(), nout}}) {
                const size_t id = ids[e];
                g.matmul({T, {sw.get(), (id * 2 * eb + quant::row_bytes(T, nin, first)) / 4}, {gs.get(), id}, 1}, {gx.get(), e / K * nin}, {gd.get(), 0}, nin, nout, 1, {}, Dtype::f32);
                require(!std::memcmp(read(g, *out, cols * K * nout).data() + e * nout, read(g, *gd, nout).data(), nout * 4),
                        "routed NVFP4 entry " + std::to_string(e) + " over rows " + std::to_string(first) + " of its stack is its window's one-row product under its expert's factor, bit for bit");
            }
    }
    bool refused = false;
    try {
        const std::vector<uint8_t> q = typed_matrix(quant::GGML_TYPE_Q8_0, nin, nout, 71);
        auto qw = g.adopt(q.data(), q.size());
        g.matmul({quant::GGML_TYPE_Q8_0, {qw.get(), 0}, {g1.get(), 0}, 1}, {gx.get(), 0}, {gd.get(), 0}, nin, nout, 1, {}, Dtype::f32);
    } catch (const std::exception&) {
        refused = true;
    }
    require(refused, "weight scales on a Q8_0 matrix are refused, as the CPU refuses them");
    for (const char* k : {"llmx_gather_nvfp4", "llmx_matmul_nvfp4", "llmx_matmul_rows_nvfp4", "llmx_routed_nvfp4", "llmx_nvfp4_rows16_1", "llmx_nvfp4_rows8_1", prompt_tile16, "llmx_nvfp4_tile8"})
        require(ran.count(k) > 0, std::string("the NVFP4 checks ran ") + k);
    bool routed_twin = false;
    for (const auto& [name, n] : ran) routed_twin = routed_twin || (n && name.rfind("llmx_nvfp4_routed", 0) == 0);
    require(routed_twin, "the NVFP4 checks ran a routed twin build");
}

// F8_E4M3 under its scale grid through the exact family (kernels/f32_fp8_rows.h, ExactF8) at row shifts 0 and 7, against the CPU embedding and the F32 product of its rows (docs/TESTS.md).
// builds says whether the module has F8_E4M3's column builds, which CUDA's alone has.
inline void fp8_grids(Backend& g, Backend& c, DeviceProfile& profile, bool builds, const Launches& launches, const Require& require) {
    const uint32_t T = quant::GGML_TYPE_F8_E4M3;
    const size_t nin = 1024, nout = 200, ne = 3, K = 2, cols = 5;
    const auto codes = [](size_t n, size_t seed) {
        std::vector<uint8_t> w(n);
        for (size_t i = 0; i < n; ++i) {
            const uint8_t b = uint8_t(i * 37 + i / 1024 * 11 + i / 7 + seed * 101);
            w[i] = (b & 0x7F) == 0x7F ? 0x3F : b;
        }
        return w;
    };
    const auto grid = [](size_t n, size_t seed) {
        std::vector<float> s(n);
        for (size_t i = 0; i < n; ++i) s[i] = std::ldexp(float(int((i + seed) % 7) - 3) * 0.75f + 0.5f, -int(i % 5) - 6);
        return s;
    };
    std::map<std::string, size_t> ran;
    const auto note = [&] {
        for (const auto& [name, n] : launches(g)) ran[name] += n;
    };
    note();
    ran.clear();
    {
        std::vector<uint8_t> all(3 * 256);
        for (size_t i = 0; i < all.size(); ++i) all[i] = uint8_t(i);
        const std::vector<float> sc = {1.0f, -std::ldexp(1.0f, -7)};
        const uint32_t ids[] = {2, 0, 1, 3};
        auto gw = g.adopt(all.data(), all.size()), gs = g.adopt(sc.data(), 8), cw = c.adopt(all.data(), all.size()), cs = c.adopt(sc.data(), 8);
        auto ge = g.alloc(4 * 256 * 4), ce = c.alloc(4 * 256 * 4);
        c.embed({ce.get(), 0}, {T, {cw.get(), 0}, {cs.get(), 0}, 2, 7}, 256, 3, ids, 4);
        g.embed({ge.get(), 0}, {T, {gw.get(), 0}, {gs.get(), 0}, 2, 7}, 256, 3, ids, 4);
        note();
        require(!std::memcmp(read(c, *ce, 4 * 256).data(), read(g, *ge, 4 * 256).data(), 4 * 256 * 4), "an F8_E4M3 embedding of every code under its grid gives the CPU's rows, bit for bit");
    }
    const std::vector<float> x = row_classes::values(nin * cols, 73);
    auto gx = g.adopt(x.data(), x.size() * 4), cx = c.adopt(x.data(), x.size() * 4);
    std::vector<uint32_t> every(nout);
    for (size_t i = 0; i < nout; ++i) every[i] = uint32_t(i);
    for (unsigned shift : {0u, 7u}) {
        const size_t per = gguf::fp8_grid_count(nin, nout, shift, 1);
        const std::vector<uint8_t> w = codes(ne * nout * nin, shift);
        const std::vector<float> sc = grid(ne * per, shift);
        auto gw = g.adopt(w.data(), w.size()), gs = g.adopt(sc.data(), sc.size() * 4), cw = c.adopt(w.data(), w.size()), cs = c.adopt(sc.data(), sc.size() * 4);
        const std::string at = "F8_E4M3 at row shift " + std::to_string(shift);
        const WeightView gv{T, {gw.get(), 0}, {gs.get(), 0}, per, shift}, cv{T, {cw.get(), 0}, {cs.get(), 0}, per, shift};
        auto ce = c.alloc(nout * nin * 4), ge = g.alloc(nout * nin * 4);
        c.embed({ce.get(), 0}, cv, nin, nout, every.data(), nout);
        g.embed({ge.get(), 0}, gv, nin, nout, every.data(), nout);
        note();
        const std::vector<float> rows = read(c, *ce, nout * nin);
        require(!std::memcmp(rows.data(), read(g, *ge, nout * nin).data(), nout * nin * 4), "an " + at + " embedding gives the CPU's rows, bit for bit");
        auto fw = g.adopt(rows.data(), nout * nin * 4), want = g.alloc(nout * cols * 4), got = g.alloc(nout * cols * 4), cy = c.alloc(nout * cols * 4);
        for (size_t n : {size_t(1), cols}) {
            g.matmul({quant::GGML_TYPE_F32, {fw.get(), 0}}, {gx.get(), 0}, {want.get(), 0}, nin, nout, n, {}, Dtype::f32);
            const std::vector<float> f = read(g, *want, nout * n);
            c.matmul(cv, {cx.get(), 0}, {cy.get(), 0}, nin, nout, n, {}, Dtype::f32);
            const std::vector<float> cf = read(c, *cy, nout * n);
            double worst = 0.0;
            for (size_t r = 0; r < n; ++r)
                for (size_t o = 0; o < nout; ++o) {
                    double size = 0.0;
                    for (size_t k = 0; k < nin; ++k) size += std::fabs(double(rows[o * nin + k]) * x[r * nin + k]);
                    worst = std::max(worst, std::fabs(double(f[r * nout + o]) - cf[r * nout + o]) / (16.0 * FLT_EPSILON * size + 1e-30));
                }
            require(worst <= 1.0, "an " + at + " product of " + std::to_string(n) + " rows is within 16 eps of the CPU's, ratio " + std::to_string(worst));
            c.matmul(cv, {cx.get(), 0}, {cy.get(), 0}, nin, nout, n, {}, Dtype::f16);
            const std::vector<float> ch = read(c, *cy, nout * n);
            for (Dtype dt : {Dtype::f32, Dtype::f16, Dtype::int8}) {
                note();
                g.matmul(gv, {gx.get(), 0}, {got.get(), 0}, nin, nout, n, {}, dt);
                const auto took = launches(g);
                for (const auto& [name, k] : took) ran[name] += k;
                const bool tile = n > 1 && dt != Dtype::f32;
                require((took.count("llmx_f8_e4m3_tile") > 0) == tile, "an " + at + " product of " + std::to_string(n) + " rows in " + dtype_name(dt) + (tile ? " takes" : " does not take") + " the half tile");
                const std::vector<float> y = read(g, *got, nout * n);
                if (!tile) {
                    require(!std::memcmp(f.data(), y.data(), nout * n * 4), "an " + at + " product of " + std::to_string(n) + " rows in " + dtype_name(dt) + " is the F32 product of its decoded rows, bit for bit");
                    continue;
                }
                // The half tile's terms, exact binary16 codes times binary16 inputs, are the CPU's f16 terms, summed in another order.
                double worst = 0.0;
                for (size_t r = 0; r < n; ++r)
                    for (size_t o = 0; o < nout; ++o) {
                        double size = 0.0;
                        for (size_t k = 0; k < nin; ++k) size += std::fabs(double(rows[o * nin + k]) * f16_to_f32(f32_to_f16(x[r * nin + k])));
                        worst = std::max(worst, std::fabs(double(y[r * nout + o]) - ch[r * nout + o]) / (16.0 * FLT_EPSILON * size + 1e-30));
                    }
                require(worst <= 1.0, "an " + at + " half tile of " + std::to_string(n) + " rows in " + dtype_name(dt) + " is within 16 eps of the CPU's f16 product, ratio " + std::to_string(worst));
            }
        }
        // Every count of 1 to 16 rows, from 2 on by the row block and no other kernel of the type, gives each row the bits of the F32 product of its decoded weights.
        {
            const size_t keep = profile.exact_cols_upto;
            profile.exact_cols_upto = 1;
            const std::vector<float> xr = row_classes::values(nin * 16, 79);
            auto gxr = g.adopt(xr.data(), xr.size() * 4), fr = g.alloc(nout * 16 * 4), yr = g.alloc(nout * 16 * 4);
            for (size_t n = 1; n <= 16; ++n) {
                g.matmul({quant::GGML_TYPE_F32, {fw.get(), 0}}, {gxr.get(), 0}, {fr.get(), 0}, nin, nout, n, {}, Dtype::f32);
                note();
                g.matmul(gv, {gxr.get(), 0}, {yr.get(), 0}, nin, nout, n, {}, Dtype::f32);
                size_t blocks = 0, others = 0;
                for (const auto& [name, k] : launches(g)) (name == "llmx_matmul_rows_f8_e4m3" ? blocks : others) += name.find("f8_e4m3") != std::string::npos ? k : 0;
                require(n == 1 || (blocks == 1 && !others), "an " + at + " exact product of " + std::to_string(n) + " rows is one launch of llmx_matmul_rows_f8_e4m3 and no other F8_E4M3 kernel");
                require(!std::memcmp(read(g, *fr, nout * n).data(), read(g, *yr, nout * n).data(), nout * n * 4), "an " + at + " exact product of " + std::to_string(n) + " rows takes its scale grid, bit for bit");
            }
            profile.exact_cols_upto = keep;
        }
        // Decode columns, rows given as runs of extent 1, take the exact product in every class: the column builds where the profile sends the rows there and the module has them, the row block elsewhere.
        // The second shape has a whole step past the batch of four, a tail of 128 inputs and an odd output count; an X off the vector loads' alignment takes the one-row loads.
        const std::vector<float> xc = row_classes::values(1408 * 4 + 1, 91);
        auto gxc = g.adopt(xc.data(), xc.size() * 4), one = g.alloc(nout * 4);
        for (const auto& [cin, co] : {std::array<size_t, 2>{nin, nout}, std::array<size_t, 2>{1408, 13}})
            for (size_t off : {size_t(0), size_t(1)}) {
                const size_t cper = gguf::fp8_grid_count(cin, co, shift, 1);
                const WeightView v{T, {gw.get(), 0}, {gs.get(), 0}, cper, shift};
                for (size_t n : {size_t(2), size_t(3), size_t(4)}) {
                    std::vector<float> rows1(co * n);
                    for (size_t r = 0; r < n; ++r) {
                        g.matmul(v, {gxc.get(), off + r * cin}, {one.get(), 0}, cin, co, 1, {}, Dtype::f32);
                        const std::vector<float> y1 = read(g, *one, co);
                        std::copy(y1.begin(), y1.end(), rows1.begin() + r * co);
                    }
                    std::vector<RowRun> runs(n);
                    for (size_t r = 0; r < n; ++r) runs[r] = {r + 1, 1};
                    const std::string build = builds && profile.exact_on_columns(n) ? n == 2 ? "llmx_matmul_cols_few_f8_e4m3" : "llmx_matmul_cols_many_f8_e4m3" : "llmx_matmul_rows_f8_e4m3";
                    for (Dtype dt : {Dtype::f32, Dtype::f16, Dtype::int8}) {
                        note();
                        g.matmul(v, {gxc.get(), off}, {got.get(), 0}, cin, co, n, {runs.data(), n}, dt);
                        const auto took = launches(g);
                        for (const auto& [name, k] : took) ran[name] += k;
                        const std::string what = at + ", " + std::to_string(n) + " decode columns of " + std::to_string(cin) + " inputs by " + std::to_string(co) + " outputs at X offset " + std::to_string(off) + " in " + dtype_name(dt);
                        size_t others = 0;
                        for (const auto& [name, k] : took) others += name.find("f8_e4m3") != std::string::npos && name != build ? k : 0;
                        require(took.count(build) > 0 && !others, what + " run " + build + " and no other F8_E4M3 kernel");
                        require(!std::memcmp(rows1.data(), read(g, *got, co * n).data(), co * n * 4), what + " give each row its one-row product, bit for bit");
                    }
                }
            }
        std::vector<uint32_t> ids(cols * K);
        for (size_t r = 0; r < cols; ++r)
            for (size_t k = 0; k < K; ++k) ids[r * K + k] = uint32_t((r + 2 * k) % ne);
        const std::vector<float> wts(cols * K, 0.5f);
        auto gi = g.adopt(ids.data(), ids.size() * 4), gt = g.adopt(wts.data(), wts.size() * 4), gy = g.alloc(cols * K * nout * 4), gd = g.alloc(nout * 4);
        const Backend::Routing routing{{gi.get(), 0}, {gt.get(), 0}, K, ne};
        g.matmul_experts({Projection{{T, {gw.get(), 0}, {gs.get(), 0}, ne * per, shift}, {gy.get(), 0}, nout}}, {gx.get(), 0}, nin, cols, routing, {}, Dtype::f16);
        note();
        const std::vector<float> y = read(g, *gy, cols * K * nout);
        const size_t eb = nout * nin;
        for (size_t e = 0; e < cols * K; ++e) {
            const size_t id = ids[e];
            g.matmul({T, {gw.get(), id * eb / 4}, {gs.get(), id * per}, per, shift}, {gx.get(), e / K * nin}, {gd.get(), 0}, nin, nout, 1, {}, Dtype::f32);
            require(!std::memcmp(y.data() + e * nout, read(g, *gd, nout).data(), nout * 4), "routed " + at + " entry " + std::to_string(e) + " is its expert's one-row product, bit for bit");
        }
        const auto refused = [&](const WeightView& v) {
            try {
                g.matmul(v, {gx.get(), 0}, {gd.get(), 0}, nin, nout, 1, {}, Dtype::f32);
            } catch (const std::exception&) {
                return true;
            }
            return false;
        };
        require(refused({T, {gw.get(), 0}, {gs.get(), 0}, per - 1, shift}) && refused({T, {gw.get(), 0}, {gs.get(), 0}, per, shift ? 6u : 1u}) && refused({T, {gw.get(), 0}}),
                "an " + at + " matrix with a grid of another count or row shift, or none, is refused, as the CPU refuses it");
    }
    // Where the column builds take every exact call of two rows or more (the profile's exact_cols_upto), the row block has no call here.
    const bool blocked = !builds || !profile.exact_on_columns(cols);
    for (const char* k : {"llmx_gather_f8_e4m3", "llmx_matmul_f8_e4m3", "llmx_routed_f8_e4m3", "llmx_f8_e4m3_tile"}) require(ran.count(k) > 0, std::string("the F8_E4M3 checks ran ") + k);
    require((ran.count("llmx_matmul_rows_f8_e4m3") > 0) == blocked, std::string("the F8_E4M3 checks ") + (blocked ? "ran" : "did not run") + " llmx_matmul_rows_f8_e4m3");
}

// The twins producers write beside their outputs, once a product has read one in the class: a product of a norm's or silu_mul's output gives the bits of the same product of a copy of it, whose twin the product makes itself.
// The launches show the producer's twin build ran and its product made none, a write into the output or a product into it drops the twin, a twin of the other class is not read, and the output is the plain build's, bit for bit.
inline void producer_twins(Backend& g, const DeviceCaps& caps, Dtype dt, const Launches& launches, const Require& require) {
    const std::string form = dt == Dtype::int8 ? "8-bit" : "16-bit";
    const Dtype other = dt == Dtype::int8 ? Dtype::f16 : Dtype::int8;
    const std::string mine = dt == Dtype::int8 ? "_twin8" : "_twin16", theirs = dt == Dtype::int8 ? "_twin16" : "_twin8", own = dt == Dtype::int8 ? "llmx_twin8" : "llmx_twin16";
    const size_t nout = 40;
    bool norms = true, silus = true, dropped = true, parts = true;
    // The producer builds that wrote a twin of this class or the other since the last call, and the twins products made (llmx_twin*), those of this class apart.
    struct Seen {
        size_t mine = 0, theirs = 0, built = 0, own = 0;
    };
    const auto seen = [&] {
        Seen s;
        for (const auto& [k, v] : launches(g))
            if (k.rfind("llmx_twin", 0) == 0) s.built += v, s.own += k.rfind(own, 0) == 0 ? v : 0;
            else if (k.find(mine) != std::string::npos) s.mine += v;
            else if (k.find(theirs) != std::string::npos) s.theirs += v;
        return s;
    };
    const auto counts = [](const Seen& p, const Seen& c) {
        return " (the producer's twin builds " + std::to_string(p.mine) + ", of the other class " + std::to_string(p.theirs) + ", its product's twins " + std::to_string(p.built) + ", the copy's " + std::to_string(c.built) + ")";
    };
    // A product in each class first, this one last, so the producers write its twins.
    {
        const std::vector<uint8_t> m = q8_matrix(1024, nout, 90);
        const std::vector<float> x = row_classes::values(1024, 90);
        auto mb = g.adopt(m.data(), m.size()), xb = g.adopt(x.data(), x.size() * 4), y = g.alloc(nout * 4);
        for (const Dtype d : {other, dt}) g.matmul({quant::GGML_TYPE_Q8_0, {mb.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, 1024, nout, 1, {}, d);
    }
    // Rows of 1024, 4096 and 5120 take the held builds of 16 and 32 values a thread, 9216 the plain one, and a stride past n writes no twin; 1568 runs four parts of 13, 13, 13 and 10 twin blocks.
    struct Case { size_t n, rows, stride, extent; };
    for (const Case cs : {Case{4096, 1, 4096, 1}, Case{4096, 3, 4096, 3}, Case{5120, 2, 5120, 1}, Case{9216, 2, 9216, 2}, Case{1024, 2, 1024, 2}, Case{1568, 1, 1568, 1}, Case{1568, 2, 1568, 2}, Case{4096, 2, 4200, 1}}) {
        const size_t n = cs.n, rows = cs.rows, stride = cs.stride;
        const std::string at = form + ": " + std::to_string(rows) + " rows of " + std::to_string(n) + (stride != n ? " " + std::to_string(stride) + " apart" : "");
        const bool writes = stride == n && n <= 32 * 256;
        const std::vector<float> x = row_classes::values(rows * stride, 91), w = row_classes::values(n, 92), up = row_classes::values(rows * stride, 93);
        const std::vector<uint8_t> m = q8_matrix(n, nout, 94);
        auto xb = g.adopt(x.data(), x.size() * 4), wb = g.adopt(w.data(), w.size() * 4), ub = g.adopt(up.data(), up.size() * 4), mb = g.adopt(m.data(), m.size());
        auto ob = g.alloc(rows * stride * 4), cb = g.alloc(rows * n * 4), y = g.alloc(nout * rows * 4), yc = g.alloc(nout * rows * 4);
        const WeightView wv{quant::GGML_TYPE_Q8_0, {mb.get(), 0}};
        const RowRun run[1] = {{rows, cs.extent}};
        // The copy is dense, so the product of a strided output reads row 0 alone.
        const size_t prows = stride == n ? rows : 1;
        const RowRun prun[1] = {{prows, prows == 1 ? size_t(1) : cs.extent}};
        launches(g);
        g.rms_norm_rows({ob.get(), 0}, {xb.get(), 0}, {wb.get(), 0}, rows, n, stride, 1e-6f, {run, 1});
        g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, n, nout, prows, {prun, 1}, dt);
        Seen p = seen();
        g.copy(*cb, 0, *ob, 0, prows * n * 4);
        g.matmul(wv, {cb.get(), 0}, {yc.get(), 0}, n, nout, prows, {prun, 1}, dt);
        Seen c = seen();
        norms = norms && same(read(g, *y, nout * prows), read(g, *yc, nout * prows));
        require(p.mine == size_t(writes) && !p.theirs && p.built == size_t(!writes) && c.built == 1,
                at + ": rms_norm_rows " + (writes ? "writes the twin its product reads" : "writes no twin and its product makes one") + ", and a product of its copy makes its own" + counts(p, c));
        if (stride != n) continue;
        // In place the norm runs one part a row, out of place several (rms_norm_rows): the values and the twin a product reads are the same bits.
        g.copy(*cb, 0, *xb, 0, rows * n * 4);
        launches(g);
        g.rms_norm_rows({cb.get(), 0}, {cb.get(), 0}, {wb.get(), 0}, rows, n, n, 1e-6f, {run, 1});
        g.matmul(wv, {cb.get(), 0}, {yc.get(), 0}, n, nout, rows, {run, 1}, dt);
        p = seen();
        parts = parts && same(read(g, *ob, rows * n), read(g, *cb, rows * n)) && same(read(g, *y, nout * rows), read(g, *yc, nout * rows));
        require(p.mine == size_t(writes) && p.built == size_t(!writes), at + ": rms_norm_rows in place " + (writes ? "writes the twin its product reads" : "writes no twin") + counts(p, p));
        launches(g);
        g.silu_mul({ob.get(), 0}, {xb.get(), 0}, {ub.get(), 0}, rows * n, {}, {run, 1});
        g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, n, nout, rows, {run, 1}, dt);
        p = seen();
        g.copy(*cb, 0, *ob, 0, rows * n * 4);
        g.matmul(wv, {cb.get(), 0}, {yc.get(), 0}, n, nout, rows, {run, 1}, dt);
        c = seen();
        silus = silus && same(read(g, *y, nout * rows), read(g, *yc, nout * rows));
        require(p.mine == 1 && !p.theirs && !p.built && c.built == 1, at + ": silu_mul writes the twin its product reads, and a product of its copy makes its own" + counts(p, c));
        // A write into the norm's output: the product reads the written values and makes their twin.
        g.rms_norm_rows({ob.get(), 0}, {xb.get(), 0}, {wb.get(), 0}, rows, n, stride, 1e-6f);
        g.write(*ob, 0, up.data(), rows * n * 4);
        launches(g);
        g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, n, nout, rows, {run, 1}, dt);
        p = seen();
        g.matmul(wv, {ub.get(), 0}, {yc.get(), 0}, n, nout, rows, {run, 1}, dt);
        dropped = dropped && same(read(g, *y, nout * rows), read(g, *yc, nout * rows)) && p.built == 1;
        // A product into the norm's output, then a product of it.
        if (n >= nout * rows) {
            g.rms_norm_rows({ob.get(), 0}, {xb.get(), 0}, {wb.get(), 0}, rows, n, stride, 1e-6f);
            g.matmul(wv, {ob.get(), 0}, {ob.get(), 0}, n, nout, 1, {}, dt);
            launches(g);
            g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, n, nout, rows, {run, 1}, dt);
            p = seen();
            g.copy(*cb, 0, *ob, 0, rows * n * 4);
            g.matmul(wv, {cb.get(), 0}, {yc.get(), 0}, n, nout, rows, {run, 1}, dt);
            dropped = dropped && same(read(g, *y, nout * rows), read(g, *yc, nout * rows)) && p.built == 1;
        }
    }
    // The producers write the twin as the product's runs lay it out (TwinMap): runs of both kernels side by side, and the same output read by a product of other runs, which makes its own.
    // Q4_K and Q6_K tiles read the half sums, which a producer writes only after a tiled product that read them (want_sums_), so a tiled product of the type primes each producer and its product reads the twin exactly where the layouts match.
    for (const uint32_t type : {quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q6_K}) {
        const size_t n = 4096, rows = 13;
        const RowRun mixed[3] = {{3, 1}, {10, 7}, {13, 1}}, prompt[1] = {{13, 13}};
        const RowRun nine[9] = {{5, 5}, {6, 1}, {7, 3}, {8, 1}, {9, 3}, {10, 1}, {11, 3}, {12, 1}, {13, 3}};
        const std::vector<float> x = row_classes::values(rows * n, 95), w = row_classes::values(n, 96), up = row_classes::values(rows * n, 97);
        const std::vector<uint8_t> m = typed_matrix(type, n, nout, 98);
        auto xb = g.adopt(x.data(), x.size() * 4), wb = g.adopt(w.data(), w.size() * 4), ub = g.adopt(up.data(), up.size() * 4), mb = g.adopt(m.data(), m.size());
        auto ob = g.alloc(rows * n * 4), cb = g.alloc(rows * n * 4), y = g.alloc(nout * rows * 4), yc = g.alloc(nout * rows * 4);
        const WeightView wv{type, {mb.get(), 0}};
        const RowRuns layouts[4][2] = {{{mixed, 3}, {mixed, 3}}, {{mixed, 3}, {prompt, 1}}, {{prompt, 1}, {prompt, 1}}, {{nine, 9}, {nine, 9}}};
        const char* names[4] = {"mixed runs", "mixed runs read as a prompt", "a prompt", "nine regions"};
        for (size_t l = 0; l < 4; ++l) {
            const RowRuns produced = layouts[l][0], read_as = layouts[l][1];
            const bool reads = produced.runs == read_as.runs;
            const std::string at = form + ": " + quant::storage_type(type)->name + " over " + names[l];
            for (const bool norm : {true, false}) {
                g.matmul(wv, {xb.get(), 0}, {yc.get(), 0}, n, nout, rows, {prompt, 1}, dt);
                launches(g);
                if (norm) g.rms_norm_rows({ob.get(), 0}, {xb.get(), 0}, {wb.get(), 0}, rows, n, n, 1e-6f, produced);
                else g.silu_mul({ob.get(), 0}, {xb.get(), 0}, {ub.get(), 0}, rows * n, {}, produced);
                g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, n, nout, rows, read_as, dt);
                const Seen p = seen();
                g.copy(*cb, 0, *ob, 0, rows * n * 4);
                g.matmul(wv, {cb.get(), 0}, {yc.get(), 0}, n, nout, rows, read_as, dt);
                const Seen c = seen();
                (norm ? norms : silus) = (norm ? norms : silus) && same(read(g, *y, nout * rows), read(g, *yc, nout * rows));
                require(p.mine == 1 && !p.theirs && p.built == size_t(!reads) && c.built == 1,
                        at + ": " + (norm ? "rms_norm_rows" : "silu_mul") + " writes a twin, which its product " + (reads ? "reads" : "does not read") + counts(p, c));
            }
        }
    }
    // A twin of the other class is not read: after a product in that class the producer writes its twin, and a product in this class makes one of its own class, with the bits of a product of a copy.
    {
        const size_t n = 4096, rows = 2;
        const std::vector<float> x = row_classes::values(rows * n, 99), w = row_classes::values(n, 100), up = row_classes::values(rows * n, 101);
        const std::vector<uint8_t> m = q8_matrix(n, nout, 102);
        auto xb = g.adopt(x.data(), x.size() * 4), wb = g.adopt(w.data(), w.size() * 4), ub = g.adopt(up.data(), up.size() * 4), mb = g.adopt(m.data(), m.size());
        auto ob = g.alloc(rows * n * 4), cb = g.alloc(rows * n * 4), y = g.alloc(nout * rows * 4), yc = g.alloc(nout * rows * 4);
        const WeightView wv{quant::GGML_TYPE_Q8_0, {mb.get(), 0}};
        // The runs lay the twin out as the product reads it, so only the class keeps the product from reading it.
        const RowRun run[1] = {{rows, 1}};
        for (const bool norm : {true, false}) {
            g.matmul(wv, {xb.get(), 0}, {y.get(), 0}, n, nout, 1, {}, other);
            launches(g);
            if (norm) g.rms_norm_rows({ob.get(), 0}, {xb.get(), 0}, {wb.get(), 0}, rows, n, n, 1e-6f, {run, 1});
            else g.silu_mul({ob.get(), 0}, {xb.get(), 0}, {ub.get(), 0}, rows * n, {}, {run, 1});
            g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, n, nout, rows, {run, 1}, dt);
            const Seen p = seen();
            g.copy(*cb, 0, *ob, 0, rows * n * 4);
            g.matmul(wv, {cb.get(), 0}, {yc.get(), 0}, n, nout, rows, {run, 1}, dt);
            const Seen c = seen();
            require(same(read(g, *y, nout * rows), read(g, *yc, nout * rows)) && p.theirs == 1 && !p.mine && p.built == 1 && p.own == 1 && c.own == 1,
                    form + ": " + (norm ? "rms_norm_rows" : "silu_mul") + " after a product of the other class writes that class's twin, which a product of this class does not read" + counts(p, c));
        }
    }
    // A producer's output is the plain build's, bit for bit: into host-visible memory, where it writes no twin (twin_out), and into device memory, where it writes one; rows of 1024 and 5120 and the 64-thread build's crossover.
    for (const auto& [n, rows] : {std::pair<size_t, size_t>{1024, 2}, {5120, 2}, {1024, 4 * std::max<size_t>(1, caps.compute_units)}}) {
        const std::vector<float> x = row_classes::values(rows * n, 103), w = row_classes::values(n, 104), up = row_classes::values(rows * n, 105);
        const std::vector<uint8_t> m = q8_matrix(n, nout, 106);
        auto xb = g.adopt(x.data(), x.size() * 4), wb = g.adopt(w.data(), w.size() * 4), ub = g.adopt(up.data(), up.size() * 4), mb = g.adopt(m.data(), m.size());
        auto host = g.alloc(rows * n * 4, backend::Memory::host_visible), dev = g.alloc(rows * n * 4), y = g.alloc(nout * 4);
        const std::string at = form + ": " + std::to_string(rows) + " rows of " + std::to_string(n);
        g.matmul({quant::GGML_TYPE_Q8_0, {mb.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, n, nout, 1, {}, dt);
        const auto build = [](const std::map<std::string, size_t>& l) { return l.size() == 1 && l.begin()->second == 1 ? l.begin()->first : std::string("not one launch"); };
        for (const bool norm : {true, false}) {
            const auto run = [&](Buffer& out) {
                launches(g);
                if (norm) g.rms_norm_rows({&out, 0}, {xb.get(), 0}, {wb.get(), 0}, rows, n, n, 1e-6f);
                else g.silu_mul({&out, 0}, {xb.get(), 0}, {ub.get(), 0}, rows * n, {}, {});
                return build(launches(g));
            };
            const std::string plain = run(*host), twin = run(*dev);
            require(plain.find("_twin") == std::string::npos && plain.rfind("llmx_", 0) == 0 && twin.find(mine) != std::string::npos && same(read(g, *host, rows * n), read(g, *dev, rows * n)),
                    at + ": " + (norm ? "rms_norm_rows" : "silu_mul") + " gives the plain build's output, " + plain + " into host-visible memory, with " + twin + " writing the twin");
        }
    }
    require(norms, form + ": a product of rms_norm_rows' output gives the bits of a product of its copy");
    require(parts, form + ": rms_norm_rows in parts gives the bits and twin of one part a row");
    require(silus, form + ": a product of silu_mul's output gives the bits of a product of its copy");
    require(dropped, form + ": a write or a product into a producer's output drops its twin, and the product makes its own");
}

// group_rms_norm takes four values a thread where its operands lie on 16 bytes and one a thread at an offset of one float: both give the same output and twin, at dims 256, 1024 and 2560, generated rows and runs of both kernels.
inline void group_norm_four(Backend& g, Dtype dt, const Require& require) {
    const std::string form = dt == Dtype::int8 ? "8-bit" : "16-bit";
    const size_t rows = 13, nout = 24;
    const RowRun decode[1] = {{rows, 1}}, mixed[3] = {{3, 1}, {10, 7}, {13, 1}};
    for (const auto& [groups, dim] : {std::pair<size_t, size_t>{4, 256}, {1, 1024}, {4, 2048}, {1, 2560}}) {
        const size_t width = groups * dim, n = rows * width;
        const std::vector<uint8_t> m = q8_matrix(width, nout, 141);
        std::vector<float> a = row_classes::values(n + 1, 142), w = row_classes::values(width + 1, 143);
        a[3] = 1e30f, a[40] = 1e-30f;   // a huge and a tiny value beside ordinary ones
        for (size_t i = 64; i < 96; ++i) a[i + 1] = 0.0f;   // a zero block at the offset form's input
        auto mb = g.adopt(m.data(), m.size()), ab = g.adopt(a.data(), a.size() * 4), wb = g.adopt(w.data(), w.size() * 4);
        auto o0 = g.alloc(n * 4), o1 = g.alloc((n + 1) * 4), y0 = g.alloc(nout * rows * 4), y1 = g.alloc(nout * rows * 4);
        const WeightView wv{quant::GGML_TYPE_Q8_0, {mb.get(), 0}};
        auto a0 = g.alloc(n * 4), w0 = g.alloc(width * 4);
        g.copy(*a0, 0, *ab, 4, n * 4);
        g.copy(*w0, 0, *wb, 4, width * 4);
        g.matmul(wv, {a0.get(), 0}, {y0.get(), 0}, width, nout, 1, {}, dt);
        for (const RowRuns runs : {RowRuns{decode, 1}, RowRuns{mixed, 3}}) {
            g.group_rms_norm({o0.get(), 0}, {a0.get(), 0}, {w0.get(), 0}, rows, groups, dim, 1e-6f, runs);
            g.matmul(wv, {o0.get(), 0}, {y0.get(), 0}, width, nout, rows, runs, dt);
            g.group_rms_norm({o1.get(), 1}, {ab.get(), 1}, {wb.get(), 1}, rows, groups, dim, 1e-6f, runs);
            g.matmul(wv, {o1.get(), 1}, {y1.get(), 0}, width, nout, rows, runs, dt);
            const std::string at = std::to_string(groups) + "x" + std::to_string(dim) + (runs.n == 1 ? ", generated rows" : ", runs of both kernels");
            require(same(read(g, *o0, n), read(g, *o1, n, 1)), form + ": group_rms_norm on 16 bytes is not its output at an offset of one float, " + at);
            require(same(read(g, *y0, nout * rows), read(g, *y1, nout * rows)), form + ": a product of group_rms_norm's output on 16 bytes is not its product at an offset of one float, " + at);
        }
    }
    // mix_streams and inject_streams take float4 where operands lie on 16 bytes and scalar loads at a one-float offset: both give the same output and twin.
    for (const size_t dim : {size_t(256), size_t(2048)}) {
        const size_t streams = 4, width = streams * dim, n = rows * width, nb = rows * dim, ng = rows * streams;
        const std::vector<uint8_t> m = q8_matrix(dim, nout, 144);
        std::vector<float> a = row_classes::values(n + 1, 145), gts = row_classes::values(n + 1, 146);
        std::vector<float> blk = row_classes::values(nb + 1, 147), ig = row_classes::values(ng + 1, 148);
        auto mb = g.adopt(m.data(), m.size()), ab = g.adopt(a.data(), a.size() * 4), gb = g.adopt(gts.data(), gts.size() * 4);
        auto blkb = g.adopt(blk.data(), blk.size() * 4), igb = g.adopt(ig.data(), ig.size() * 4);
        auto a0 = g.alloc(n * 4), g0 = g.alloc(n * 4), blk0 = g.alloc(nb * 4), ig0 = g.alloc(ng * 4);
        g.copy(*a0, 0, *ab, 4, n * 4);
        g.copy(*g0, 0, *gb, 4, n * 4);
        g.copy(*blk0, 0, *blkb, 4, nb * 4);
        g.copy(*ig0, 0, *igb, 4, ng * 4);
        auto mo0 = g.alloc(nb * 4), mo1 = g.alloc((nb + 1) * 4), y0 = g.alloc(nout * rows * 4), y1 = g.alloc(nout * rows * 4);
        const WeightView wv{quant::GGML_TYPE_Q8_0, {mb.get(), 0}};
        g.matmul(wv, {blk0.get(), 0}, {y0.get(), 0}, dim, nout, 1, {}, dt);
        for (const RowRuns runs : {RowRuns{decode, 1}, RowRuns{mixed, 3}}) {
            g.mix_streams({mo0.get(), 0}, {a0.get(), 0}, {g0.get(), 0}, rows, streams, dim, runs);
            g.matmul(wv, {mo0.get(), 0}, {y0.get(), 0}, dim, nout, rows, runs, dt);
            g.mix_streams({mo1.get(), 1}, {ab.get(), 1}, {gb.get(), 1}, rows, streams, dim, runs);
            g.matmul(wv, {mo1.get(), 1}, {y1.get(), 0}, dim, nout, rows, runs, dt);
            const std::string at = "4x" + std::to_string(dim) + (runs.n == 1 ? ", generated rows" : ", runs of both kernels");
            require(same(read(g, *mo0, nb), read(g, *mo1, nb, 1)), form + ": mix_streams on 16 bytes is not its output at an offset of one float, " + at);
            require(same(read(g, *y0, nout * rows), read(g, *y1, nout * rows)), form + ": a product of mix_streams' output on 16 bytes is not its product at an offset of one float, " + at);
        }
        auto io0 = g.alloc(n * 4), io1 = g.alloc((n + 1) * 4);
        g.copy(*io0, 0, *a0, 0, n * 4);
        g.copy(*io1, 4, *a0, 0, n * 4);
        g.inject_streams({io0.get(), 0}, {blk0.get(), 0}, {ig0.get(), 0}, rows, streams, dim);
        g.inject_streams({io1.get(), 1}, {blkb.get(), 1}, {igb.get(), 1}, rows, streams, dim);
        require(same(read(g, *io0, n), read(g, *io1, n, 1)), form + ": inject_streams on 16 bytes is not its output at an offset of one float, 4x" + std::to_string(dim));
    }
}

// The stream and gate ops write their outputs' twins as the other producers do: a product of the output launches no twin build and gives the bits of the same product of a copy, over generated rows and over runs of both kernels.
// The kept twin of a product's input survives an exact product beside it and goes once anything writes that input or the twin's buffer grows.
inline void stream_twins(Backend& g, Dtype dt, const Launches& launches, const Require& require) {
    const std::string form = dt == Dtype::int8 ? "8-bit" : "16-bit";
    const size_t nin = 1024, nout = 40, rows = 13;
    const std::vector<uint8_t> m = q8_matrix(nin, nout, 131);
    const std::vector<float> a = row_classes::values(rows * 4 * nin, 132), b = row_classes::values(rows * 4 * nin, 133), w = row_classes::values(nin, 134);
    auto mb = g.adopt(m.data(), m.size()), ab = g.adopt(a.data(), a.size() * 4), bb = g.adopt(b.data(), b.size() * 4), wb = g.adopt(w.data(), w.size() * 4);
    auto ob = g.alloc(rows * nin * 4), cb = g.alloc(rows * nin * 4), y = g.alloc(nout * rows * 4), yc = g.alloc(nout * rows * 4);
    const WeightView wv{quant::GGML_TYPE_Q8_0, {mb.get(), 0}};
    const auto twins = [&] {
        size_t n = 0;
        for (const auto& [k, v] : launches(g))
            if (k.rfind("llmx_twin", 0) == 0) n += v;
        return n;
    };
    // The product of ob, then of its copy: the same bits, and the first builds no twin when `kept`.
    const auto product_of = [&](RowRuns runs, size_t n, bool kept, const std::string& what) {
        launches(g);
        g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, nin, nout, n, runs, dt);
        const size_t built = twins();
        g.copy(*cb, 0, *ob, 0, n * nin * 4);
        g.matmul(wv, {cb.get(), 0}, {yc.get(), 0}, nin, nout, n, runs, dt);
        require(same(read(g, *y, nout * n), read(g, *yc, nout * n)), form + ": " + what + " gives the bits of a product of its copy");
        require((built == 0) == kept, form + ": " + what + (kept ? " reads the kept twin" : " builds its twin"));
    };
    const RowRun decode[1] = {{rows, 1}}, mixed[3] = {{3, 1}, {10, 7}, {13, 1}};
    // A product in the class first, so the producers write its twins.
    g.matmul(wv, {ab.get(), 0}, {y.get(), 0}, nin, nout, 1, {}, dt);
    for (const RowRuns runs : {RowRuns{decode, 1}, RowRuns{mixed, 3}}) {
        const std::string at = runs.n == 1 ? "generated rows" : "runs of both kernels";
        g.sigmoid_mul({ob.get(), 0}, {ab.get(), 0}, {bb.get(), 0}, rows, 8, 128, nin, 128, runs);
        product_of(runs, rows, true, "a product of sigmoid_mul's output, " + at);
        g.gated_rms_norm({ob.get(), 0}, {ab.get(), 0}, {bb.get(), 0}, {wb.get(), 0}, rows, 8, 128, 1e-6f, runs, NormGate::silu);
        product_of(runs, rows, true, "a product of gated_rms_norm's output, " + at);
        g.group_rms_norm({ob.get(), 0}, {ab.get(), 0}, {wb.get(), 0}, rows, 4, 256, 1e-6f, runs);
        product_of(runs, rows, true, "a product of group_rms_norm's output, " + at);
        g.silu_scaled({ob.get(), 0}, {ab.get(), 0}, rows, nin, 0.75f, runs);
        product_of(runs, rows, true, "a product of silu_scaled's output, " + at);
        g.mix_streams({ob.get(), 0}, {ab.get(), 0}, {bb.get(), 0}, rows, 4, nin, runs);
        product_of(runs, rows, true, "a product of mix_streams' output, " + at);
        g.tanh_gate_mix({{{ob.get(), 0}, {ab.get(), 0}, {ab.get(), nin}, {bb.get(), 0}, {bb.get(), rows * nin}, {wb.get(), 0}}}, rows, nin, nin, 2 * nin, 2 * nin, runs, 1e-6f);
        product_of(runs, rows, true, "a product of tanh_gate_mix's normed output, " + at);
    }
    // Over a prompt run, a mix computing F32 products that ask for the wide tile takes f32_tile's mix build, one launch for both products and the mix.
    {
        const RowRun prompt[1] = {{rows, rows}};
        const std::vector<float> gwv = row_classes::values(nin * 32, 136), gxv = row_classes::values(rows * 32, 137);
        auto gw = g.adopt(gwv.data(), gwv.size() * 4), gx = g.adopt(gxv.data(), gxv.size() * 4), gfg = g.alloc(2 * rows * nin * 4);
        GateMixItem it{{ob.get(), 0}, {ab.get(), 0}, {ab.get(), nin}, {gfg.get(), 0}, {gfg.get(), rows * nin}, {wb.get(), 0}};
        it.forget = Projection{{quant::GGML_TYPE_F32, {gw.get(), 0}}, {gfg.get(), 0}, nin}, it.forget.in = {gx.get(), 0};
        it.gain = Projection{{quant::GGML_TYPE_F32, {gw.get(), 0}}, {gfg.get(), rows * nin}, nin}, it.gain.in = {gx.get(), 0};
        it.rank = 32;
        launches(g);
        g.tanh_gate_mix({it}, rows, nin, nin, 2 * nin, 2 * nin, {prompt, 1}, 1e-6f);
        require(!launches(g).count("llmx_f32_tile_mix"), form + ": a gate mix whose F32 products ask for no wide tile takes no llmx_f32_tile_mix");
        it.forget.weight.wide = it.gain.weight.wide = true;
        launches(g);
        g.tanh_gate_mix({it}, rows, nin, nin, 2 * nin, 2 * nin, {prompt, 1}, 1e-6f);
        require(launches(g).count("llmx_f32_tile_mix") == 1, form + ": a gate mix computing its F32 products over a prompt run takes llmx_f32_tile_mix");
    }
    // A product's own twin is kept beside an exact product of the same input, and dropped by an exact product into it, a write into it or a grown twin buffer.
    const std::vector<float> wf = row_classes::values(nin * 8, 135);
    auto fb = g.adopt(wf.data(), wf.size() * 4), fy = g.alloc(8 * rows * 4);
    const WeightView fv{quant::GGML_TYPE_F32, {fb.get(), 0}};
    const RowRuns one{decode, 1};
    g.silu_scaled({ob.get(), 0}, {ab.get(), 0}, rows, nin, 1.0f, {});
    g.copy(*cb, 0, *ob, 0, rows * nin * 4);
    g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, nin, nout, rows, one, dt);
    g.matmul(fv, {ob.get(), 0}, {fy.get(), 0}, nin, 8, rows, one, dt);
    product_of(one, rows, true, "a product after an exact product of its input");
    g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, nin, nout, rows, one, dt);
    g.matmul(fv, {ab.get(), 0}, {ob.get(), 0}, nin, 8, 1, {}, dt);
    product_of(one, rows, false, "a product after an exact product into its input");
    g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, nin, nout, rows, one, dt);
    g.write(*ob, 0, b.data(), nin * 4);
    product_of(one, rows, false, "a product after a write into its input");
    g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, nin, nout, rows, one, dt);
    // Two twins are kept, the newer first: another twin, grown or a producer's, leaves this one, a third drops the older, and a copy or an exact product forgets one only where it writes its input.
    auto big = g.adopt(a.data(), a.size() * 4), sb = g.alloc(rows * nin * 4);
    g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, nin, nout, rows, one, dt);
    g.matmul(wv, {big.get(), 0}, {fy.get(), 0}, nin, 1, rows * 4, {}, dt);
    product_of(one, rows, true, "a product after a larger twin grew the other slot");
    g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, nin, nout, rows, one, dt);
    g.silu_mul({sb.get(), 0}, {ab.get(), 0}, {bb.get(), 0}, rows * nin, {}, one);
    product_of(one, rows, true, "a product after another producer's twin");
    g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, nin, nout, rows, one, dt);
    g.matmul(wv, {ab.get(), 0}, {fy.get(), 0}, nin, 1, 1, {}, dt);
    g.matmul(wv, {big.get(), 0}, {fy.get(), 0}, nin, 1, rows * 4, {}, dt);
    product_of(one, rows, false, "a product after two other twins");
    g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, nin, nout, rows, one, dt);
    g.copy(*sb, 0, *ab, 0, nin * 4);
    product_of(one, rows, true, "a product after a copy elsewhere");
    g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, nin, nout, rows, one, dt);
    g.copy(*ob, 4, *ab, 0, nin * 4);
    product_of(one, rows, false, "a product after a copy into its input");
    g.matmul(wv, {ab.get(), 0}, {fy.get(), 0}, nin, 1, 1, {}, dt);
    g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, nin, nout, rows, one, dt);
    g.silu_mul({sb.get(), 0}, {ab.get(), 0}, {bb.get(), 0}, rows * nin, {}, one);
    g.matmul(fv, {ab.get(), 0}, {ob.get(), 0}, nin, 8, 1, {}, dt);
    product_of(one, rows, false, "a product after an exact product into the older twin's input");
    group_norm_four(g, dt, require);
}

// A sum a ring convolution reads runs, on a collective joined for them, as llmx_conv_ring_sum or llmx_conv_ring_mix4 from its first call, else as llmx_group_sum and llmx_conv_ring, with the same bits (docs/TESTS.md).
struct ConvSumCase {
    size_t C, K;
    backend::ConvResidual from;
    backend::ConvPost post;
    bool apart, reversed, mix;
};
inline void conv_sums(const std::vector<Backend*>& members, const Launches& launches, const Require& require) {
    const size_t W = members.size();
    // A partial final block (1032) and a full one (1024); one tap, whose product is the whole sum, beside four; the residual given or none; both post steps; source and destination slots apart; the members in reverse.
    using backend::ConvPost, backend::ConvResidual;
    const ConvSumCase cases[] = {{1032, 4, ConvResidual::input, ConvPost::none, false, false, false}, {1032, 1, ConvResidual::none, ConvPost::none, false, false, false},
                                 {1032, 4, ConvResidual::none, ConvPost::none, true, true, false}, {1024, 4, ConvResidual::given, ConvPost::l2_clip, true, false, false},
                                 {1024, 1, ConvResidual::input, ConvPost::rms_norm, false, true, false}, {1024, 4, ConvResidual::input, ConvPost::none, false, false, true}};
    for (const ConvSumCase& k : cases) {
    std::vector<Backend*> d = members;
    if (k.reversed) std::reverse(d.begin(), d.end());
    const size_t C = k.C, K = k.K, R = 5, off = 3;
    const std::vector<float> taps = row_classes::values(C * K, 81), out0 = row_classes::values(2 * C, 82), given = row_classes::values(2 * C, 83), norm_w = row_classes::values(C, 84);
    const std::vector<float> queries = row_classes::values(2 * C / 4, 85);
    for (size_t rows : {size_t(1), size_t(2)})
        for (bool acc : {true, false}) {
            if ((acc && k.post != ConvPost::none) || (k.mix && rows > 1)) continue;
            std::vector<std::vector<float>> got;
            // Round 0 joins for no ring convolution, round 1 for ring convolutions and round 2 for them under --kernels generic.
            for (size_t round = 0; round < 3; ++round) {
                for (size_t m = 0; m < W; ++m) d[m]->generic_kernels(round == 2);
                std::unique_ptr<backend::Collective> c = d[0]->join(d, 2, C, round != 0);
                require(c != nullptr, "the devices joined no collective");
                if (!c) return;
                std::vector<std::unique_ptr<backend::StateStorage>> st;
                std::vector<BufferPtr> tb, ob, gb, nb, qb, mb;
                for (size_t m = 0; m < W; ++m) {
                    qb.push_back(d[m]->adopt(queries.data(), queries.size() * 4));
                    mb.push_back(d[m]->alloc(queries.size() * 4));
                    st.push_back(d[m]->state_alloc(1, 2, backend::StateShape{}, {off + R * C}));
                    gb.push_back(d[m]->adopt(given.data(), rows * C * 4));
                    nb.push_back(d[m]->adopt(norm_w.data(), C * 4));
                    tb.push_back(d[m]->adopt(taps.data(), taps.size() * 4));
                    ob.push_back(d[m]->adopt(out0.data(), rows * C * 4));
                }
                for (size_t len = 0; len < 7; len += rows) {
                    for (size_t m = 0; m < W; ++m) {
                        std::vector<float> p = row_classes::values(rows * C, 90 + 7 * m + len);
                        // Every member's -0 at these channels sums to -0, which one tap must keep as the product, not as +0 plus it.
                        for (size_t i : {size_t(5), size_t(600), C - 2}) p[i] = -0.0f;
                        d[m]->write(*c->partial(m).buffer, c->partial(m).offset * 4, p.data(), rows * C * 4);
                        (void)launches(*d[m]), (void)d[m]->take_kernel_paths();
                    }
                    c->sum_in_place(rows, C);
                    for (size_t m = 0; m < W; ++m) {
                        backend::DepthwiseConv a;
                        a.w = {tb[m].get(), 0}, a.channels = C, a.taps = K, a.residual_from = backend::ConvResidual::input, a.divisor = std::sqrt(5.0f);
                        a.history = backend::ConvHistory::ring, a.ring_offset = off, a.ring_rows = R, a.accumulate = acc;
                        a.residual_from = k.from;
                        if (k.from == ConvResidual::given) a.residual = {gb[m].get(), 0};
                        if (k.post != ConvPost::none) a.post = k.post, a.post_heads = C / 128, a.post_limit = k.post == ConvPost::l2_clip ? 3.0f : 1e-6f;
                        if (k.post == ConvPost::rms_norm) a.post_w = {nb[m].get(), 0};
                        const backend::StateView v{st[m].get(), 0, k.apart ? 1u : 0u, len, rows};
                        if (k.mix) d[m]->depthwise_conv({{{ob[m].get(), 0}, backend::CSlice(c->partial(m)), a}}, 0, &v, 1, backend::RowMix{backend::QueryMixRows{{mb[m].get(), 0}, {ob[m].get(), 0}, {qb[m].get(), 0}, 4, 2}, C / 4, C, 1e-6f});
                        else d[m]->depthwise_conv({ob[m].get(), 0}, backend::CSlice(c->partial(m)), a, 0, &v, 1);
                    }
                    for (size_t m = 0; m < W; ++m) {
                        const std::map<std::string, size_t> l = launches(*d[m]);
                        const backend::KernelPaths record = d[m]->take_kernel_paths();
                        const std::string at = " on member " + std::to_string(m) + " of " + std::to_string(W) + " (rows " + std::to_string(rows) + ", length " + std::to_string(len) + (acc ? ", added" : "") + ", case C " + std::to_string(C) + " K " + std::to_string(K) + ")";
                        const std::string fast = k.mix ? "llmx_conv_ring_mix4" : "llmx_conv_ring_sum", row = k.mix ? "conv_ring:1" : "conv_ring:0";
                        const bool apart = l.count("llmx_group_sum") && !l.count("llmx_conv_ring_sum") && (k.mix ? l.count(round == 2 ? "llmx_conv_ring" : "llmx_conv_ring_mix4") : l.count("llmx_conv_ring"));
                        if (round == 1) {
                            require(l.count(fast) && l.at(fast) == 1 && !l.count("llmx_group_sum") && !l.count("llmx_conv_ring") && (k.mix || !l.count("llmx_conv_ring_mix4")), "a sum joined for ring convolutions runs in its convolution" + at);
                            require(record.took.count(row) && record.took.at(row) == 1 && record.launches.count(row + " " + fast) && record.launches.at(row + " " + fast) == 1, "a joined sum's convolution is " + row + " in the record" + at);
                        } else if (round == 2) {
                            require(apart && !l.count("llmx_conv_ring_mix4") && record.live.empty() && record.took.empty() && record.launches.empty(), "under --kernels generic a sum is its own launch before llmx_conv_ring, with no row" + at);
                        } else {
                            require(apart && !record.took.count("conv_ring:0"), "a sum joined for no ring convolution is its own launch before the convolution, not conv_ring:0" + at);
                        }
                        std::vector<float> all = read(*d[m], *c->partial(m).buffer, rows * C);
                        const std::vector<float> o = read(*d[m], *ob[m], rows * C);
                        all.insert(all.end(), o.begin(), o.end());
                        if (k.mix) {
                            const std::vector<float> mo = read(*d[m], *mb[m], queries.size());
                            all.insert(all.end(), mo.begin(), mo.end());
                        }
                        if (round) require(std::memcmp(all.data(), got[len / rows * W + m].data(), all.size() * 4) == 0, "a sum in its convolution keeps the separate launches' bits" + at);
                        else got.push_back(all);
                    }
                }
                // A wait on the group with every member's sum held issues them all first, one llmx_group_sum a member.
                if (round == 1) {
                    c->sum_in_place(rows, C);
                    c->wait(0);
                    for (size_t m = 0; m < W; ++m) {
                        const std::map<std::string, size_t> l = launches(*d[m]);
                        require(l.count("llmx_group_sum") && l.at("llmx_group_sum") == 1, "a wait issues every member's held sum on member " + std::to_string(m));
                    }
                }
                for (size_t m = 0; m < W; ++m) d[m]->sync(), d[m]->generic_kernels(false);
            }
        }
    }
    std::printf("a sum in place then a ring convolution at width %zu runs as llmx_conv_ring_sum from the first call on a collective joined for ring convolutions, and the mix after it as llmx_conv_ring_mix4, with the separate launches' bits, which --kernels generic runs\n", W);
}

// Gated sparse attention against sparse_attention + sigmoid_mul: bit-identical output and kept activation twin, with zero llmx_sigmoid_mul launches when split-merged.
inline void gated_sparse_attention_bits(Backend& g, const Launches& take, const Require& require) {
    std::string launches, bits, twin;   // the cases each part failed in
    for (int head_dim : {128, 256})
        for (size_t rows : {size_t(1), size_t(3)})
            // Splits of 256 slots: 2, 1, 6 full ones, and 9 of which the last 3 hold no selected id.
            for (size_t stride : {size_t(300), size_t(64), size_t(1536), size_t(2304)}) {
                const int n_head = 8, n_head_kv = 1;
                const size_t qw = (size_t)n_head * (size_t)head_dim, kvw = (size_t)n_head_kv * (size_t)head_dim, hist = 1541;
                const std::vector<float> kh = row_classes::values(hist * kvw, 71), vh = row_classes::values(hist * kvw, 72);
                const std::vector<float> qv = row_classes::values(rows * qw, 73), raw = row_classes::values(rows * 2 * qw, 74, 2.0f);
                const std::vector<float> w_out = row_classes::values(16 * qw, 75);
                std::vector<uint8_t> wq8(quant::row_bytes(quant::GGML_TYPE_Q8_0, qw, 16));
                quant::quantize_row_q8_0(w_out.data(), wq8.data(), qw * 16 / 32);
                std::vector<uint32_t> ids(rows * stride, 0xffffffffu);
                for (size_t r = 0; r < rows; ++r)
                    for (size_t i = 0; i < std::min(stride, hist - 5); ++i) ids[r * stride + i] = (uint32_t)i;
                auto st = g.kv_alloc(1, (size_t)n_head_kv, (size_t)head_dim, 2048, KVType::f16, KVType::f16);
                infer::BlockPool pool;
                pool.configure(st->max_blocks());
                infer::KVSequence seq(&pool, g.kv_layout().block_tokens);
                seq.prepare(hist);
                const KVView init = seq.view(st.get());
                auto khb = g.adopt(kh.data(), kh.size() * 4), vhb = g.adopt(vh.data(), vh.size() * 4);
                g.kv_write(0, &init, 1, {khb.get(), 0}, {vhb.get(), 0});
                seq.commit();
                seq.prepare(rows);
                const KVView view = seq.view(st.get());
                auto qb = g.adopt(qv.data(), qv.size() * 4), ib = g.adopt(ids.data(), ids.size() * 4), rawb = g.adopt(raw.data(), raw.size() * 4);
                auto ob1 = g.alloc(rows * qw * 4), ob2 = g.alloc(rows * qw * 4), yb1 = g.alloc(rows * 16 * 4), yb2 = g.alloc(rows * 16 * 4);
                auto wb = g.adopt(wq8.data(), wq8.size());
                const WeightView wv{quant::GGML_TYPE_Q8_0, {wb.get(), 0}};
                const Backend::OutputGate gate{{rawb.get(), (size_t)head_dim}, rows, 2 * qw, 2 * (size_t)head_dim, {}};

                g.sparse_attention({qb.get(), 0}, 0, &view, 1, {ib.get(), 0}, stride, {ob1.get(), 0}, n_head, n_head_kv, head_dim);
                g.sigmoid_mul({ob1.get(), 0}, {ob1.get(), 0}, gate.gate, rows, (size_t)n_head, (size_t)head_dim, gate.stride, gate.head_stride);
                g.matmul(wv, {ob1.get(), 0}, {yb1.get(), 0}, qw, 16, rows, {}, Dtype::int8);

                take(g);
                g.gated_sparse_attention({qb.get(), 0}, 0, &view, 1, {ib.get(), 0}, stride, {ob2.get(), 0}, n_head, n_head_kv, head_dim, gate);
                const auto ran = take(g);
                g.matmul(wv, {ob2.get(), 0}, {yb2.get(), 0}, qw, 16, rows, {}, Dtype::int8);
                const auto after = take(g);

                const std::string mk = head_dim == 256 ? "llmx_sparse_attention_vec_merge256_gated" : "llmx_sparse_attention_vec_merge_gated";
                const std::string at = " [" + std::to_string(head_dim) + " wide, " + std::to_string(rows) + " rows, stride " + std::to_string(stride) + "]";
                if (stride > 256 && !(ran.count(mk) && ran.at(mk) == 1 && !ran.count("llmx_sigmoid_mul") && !after.count("llmx_twin8"))) launches += at;
                if (!same(read(g, *ob1, rows * qw), read(g, *ob2, rows * qw))) bits += at;
                if (!same(read(g, *yb1, rows * 16), read(g, *yb2, rows * 16))) twin += at;
                seq.abort();
            }
    require(launches.empty(), "gated_sparse_attention merges and gates its splits in one launch and keeps the int8 twin" + launches);
    require(bits.empty(), "gated_sparse_attention matches sparse_attention + sigmoid_mul bit for bit" + bits);
    require(twin.empty(), "gated_sparse_attention's kept int8 twin gives the products of one formed later bit for bit" + twin);
}

} // namespace twin_checks
