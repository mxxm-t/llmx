#include <string>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include "group_sums.hpp"
#include "backends/cpu/cpu_backend.hpp"
#include "quantizers.hpp"
#include "row_classes.hpp"
#include "moe_step.hpp"
#include "plan_twins.hpp"

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// The CPU's kernel plan rows (cpu_backend.hpp, kPromptRows, kGroupRows and kStepRows) in table order, with calls each holds and leaves (twin_checks::plan_edges).
// A prompt call's rows are its columns, a group's columns its projections, and a step's outputs its feed-forward width, its columns its picks and its types the experts', their down's and the shared expert's.
static const std::vector<twin_checks::FastPath>& cpu_fast_paths() {
    using gpu_plan::Op;
    constexpr int Q8 = (int)quant::GGML_TYPE_Q8_0, Q4K = (int)quant::GGML_TYPE_Q4_K, Q5K = (int)quant::GGML_TYPE_Q5_K, Q6K = (int)quant::GGML_TYPE_Q6_K;
    const auto c = [](int type, unsigned long long rows, unsigned long long nin, unsigned long long nout, unsigned long long cols = 1, int down = gpu_plan::kAnyType, int shared = gpu_plan::kAnyType) {
        return gpu_plan::Call{{type, down, shared}, rows, nin, nout, cols};
    };
    static const std::vector<twin_checks::FastPath> rows = {
        {Op::prompt_tile, 0, {c(Q4K, 16, 4096, 64), c(Q4K, 33, 4352, 48)}, {c(Q4K, 7, 4096, 64), c(Q6K, 16, 4096, 64)}, "", ""},
        {Op::prompt_tile, 1, {c(Q5K, 16, 4096, 64), c(Q5K, 24, 4608, 40)}, {c(Q5K, 7, 4096, 64)}, "", ""},
        {Op::dense_group, 0, {c(Q4K, 1, 256, 96, 2), c(Q6K, 1, 512, 64, 2)}, {c(Q4K, 1, 256, 96, 1)}, "", ""},
        {Op::moe_step, 0, {c(Q8, 1, 256, 64, 8, Q8, Q8), c(Q4K, 2, 256, 256, 8, Q6K, Q4K)}, {}, "", ""},
    };
    return rows;
}
static const gpu_plan::Row* cpu_row_at(gpu_plan::Op op, uint8_t rule) { return backend::CpuBackend::row_at(op, rule); }
static const char* cpu_kernel_name(uint16_t kernel) { return backend::CpuBackend::kernel_name(kernel); }
static std::map<std::string, size_t> cpu_launches(backend::Backend& b) { return static_cast<backend::CpuBackend&>(b).kernel_launches(); }
// The row that holds a call were every row live.
static gpu_plan::Choice cpu_row_of(gpu_plan::Op op, const gpu_plan::Call& c) {
    for (uint8_t i = 0; const gpu_plan::Row* r = cpu_row_at(op, i); ++i)
        if (gpu_plan::holds(*r, c)) return {r->pick, i};
    return {};
}

// The record names every CPU row by default and none under the generic switch, the plan's edges hold, and each row gives its generic twin's bits where it runs (tests/plan_twins.hpp); returns the calls asked at the edges.
static size_t check_kernel_plan() {
    backend::CpuBackend cpu;
    cpu.set_threads(4);
    const twin_checks::Require req = [](bool ok, const std::string& what) { require(ok, what.c_str()); };
    const std::vector<std::string> rows = {"prompt_tile:0", "prompt_tile:1", "dense_group:0", "moe_step:0"};
    require(cpu.take_kernel_paths().live == rows, "the CPU's record names its plan rows by default");
    cpu.generic_kernels(true);
    require(cpu.take_kernel_paths().live.empty(), "the CPU's record names no row under the generic switch");
    cpu.generic_kernels(false);
    const size_t asked = twin_checks::plan_edges(cpu_row_of, cpu_row_at, req, cpu_fast_paths());
    backend::DeviceProfile profile;
    plan_twins::check(cpu, {cpu_row_at, cpu_kernel_name, cpu_launches, backend::DeviceCaps{}, profile, &cpu_fast_paths(), backend::Dtype::f16}, req);
    return asked;
}

// The CPU collective of a tensor group (docs/TENSOR-SPLIT.md, section 4.3): at widths 2, 3, 4, 5, 8 and 16 and 1 and 6 workers every member's residual gains the members' partial rows summed in member order, the oracle's float bits.
// A CPU backend that says it is not the CPU, as a device sharing the host's memory would, and the collective's refusals are checked too.
struct NotCpu : backend::CpuBackend {
    bool is_cpu() const override { return false; }
};

static size_t check_collective() {
    size_t count = 0;
    const size_t reserved = 41, width = 19;
    for (size_t W : {size_t(2), size_t(3), size_t(4), size_t(5), size_t(8), backend::kMaxTensorWidth})
        for (int threads : {1, 6}) {
            std::vector<std::unique_ptr<backend::CpuBackend>> cpus;
            std::vector<backend::Backend*> members;
            for (size_t m = 0; m < W; ++m) {
                cpus.push_back(std::make_unique<backend::CpuBackend>());
                cpus.back()->set_threads(threads);
                members.push_back(cpus.back().get());
            }
            std::unique_ptr<backend::Collective> sum = cpus[0]->join(members, reserved, width);
            require(sum != nullptr, "the CPU has no collective");
            for (size_t rows = 0; rows <= reserved; rows += rows < 3 ? 1 : 7) {
                const size_t n = rows * width, offset = 5;
                std::vector<std::vector<float>> x(W, std::vector<float>(n + offset));
                std::vector<backend::BufferPtr> xb;
                std::vector<backend::Slice> xs;
                std::vector<float> start(n);
                for (size_t i = 0; i < n; ++i) start[i] = float(int((i * 2654435761u + rows) % 2001) - 1000) / 7.0f;
                for (size_t m = 0; m < W; ++m) {
                    std::copy(start.begin(), start.end(), x[m].begin() + (std::ptrdiff_t)offset);
                    xb.push_back(cpus[m]->adopt(x[m].data(), x[m].size() * sizeof(float)));
                    xs.push_back({xb.back().get(), offset});
                    float* p = (float*)sum->partial(m).buffer->host_ptr();
                    for (size_t i = 0; i < n; ++i) p[i] = float(int((i * 40503u + m * 977u + rows) % 4099) - 2049) * 1e-3f * float(1 + m * 1000);
                }
                std::vector<float> want(start);
                for (size_t i = 0; i < n; ++i) {
                    float s = ((const float*)sum->partial(0).buffer->host_ptr())[i];
                    for (size_t m = 1; m < W; ++m) s += ((const float*)sum->partial(m).buffer->host_ptr())[i];
                    want[i] += s;
                }
                sum->sum_into(xs, rows, width);
                for (size_t m = 0; m < W; ++m)
                    require(std::equal(want.begin(), want.end(), x[m].begin() + (std::ptrdiff_t)offset, [](float a, float b) { return std::memcmp(&a, &b, sizeof a) == 0; }), "a member's residual is not the sum in member order");
                count += n * W;
                // Summed in place, every partial becomes that sum, at the width made for and a narrower one.
                for (size_t narrow : {width, width - 7}) {
                    const size_t k = rows * narrow;
                    std::vector<float> all(k);
                    for (size_t i = 0; i < k; ++i) {
                        float s = ((const float*)sum->partial(0).buffer->host_ptr())[i];
                        for (size_t m = 1; m < W; ++m) s += ((const float*)sum->partial(m).buffer->host_ptr())[i];
                        all[i] = s;
                    }
                    sum->sum_in_place(rows, narrow);
                    for (size_t m = 0; m < W; ++m)
                        require(k == 0 || std::memcmp(all.data(), sum->partial(m).buffer->host_ptr(), k * sizeof(float)) == 0, "a member's partial rows summed in place are not the sum in member order");
                    count += k * W;
                }
            }
            // A pass cut in two parts (Collective::send): lane 0's rows from 0 summed in place, lane 1's from row 17 added to residuals, sent and finished interleaved.
            {
                const size_t cut = 17, n = reserved * width;
                std::vector<float> all(n), start(n - cut * width, 0.5f);
                for (size_t m = 0; m < W; ++m) {
                    float* p = (float*)sum->partial(m).buffer->host_ptr();
                    for (size_t i = 0; i < n; ++i) p[i] = float(int((i * 7919u + m * 31u) % 3001) - 1500) * 1e-2f;
                }
                for (size_t i = 0; i < n; ++i) {
                    float s = ((const float*)sum->partial(0).buffer->host_ptr())[i];
                    for (size_t m = 1; m < W; ++m) s += ((const float*)sum->partial(m).buffer->host_ptr())[i];
                    all[i] = s;
                }
                std::vector<std::vector<float>> x(W, start);
                std::vector<backend::BufferPtr> xb;
                std::vector<backend::Slice> xs;
                for (size_t m = 0; m < W; ++m) {
                    xb.push_back(cpus[m]->adopt(x[m].data(), x[m].size() * sizeof(float)));
                    xs.push_back({xb.back().get(), 0});
                }
                sum->send(0, 0, cut, width, nullptr);
                sum->send(1, cut, reserved - cut, width, &xs);
                sum->finish(0, 0, cut, width);
                sum->finish(1, cut, reserved - cut, width);
                for (size_t m = 0; m < W; ++m) {
                    require(std::memcmp(all.data(), sum->partial(m).buffer->host_ptr(), cut * width * sizeof(float)) == 0, "a lane's rows summed in place are not the sum in member order");
                    for (size_t i = cut * width; i < n; ++i) {
                        const float want = 0.5f + all[i];
                        require(std::memcmp(&want, &x[m][i - cut * width], sizeof(float)) == 0, "a lane's rows added to a residual are not the sum in member order");
                    }
                }
                count += n * W;
            }
            // A lane's sum narrower than the collective starts where a full width one of its rows does, and leaves every other value alone.
            {
                const size_t cut = 17, narrow = width - 4, rows = reserved - cut, first = cut * width, k = rows * narrow, n = reserved * width;
                std::vector<std::vector<float>> want(W, std::vector<float>(n));
                for (size_t m = 0; m < W; ++m) {
                    float* p = (float*)sum->partial(m).buffer->host_ptr();
                    for (size_t i = 0; i < n; ++i) want[m][i] = p[i] = float(int((i * 6007u + m * 131u) % 2003) - 1000) * 1e-2f;
                }
                for (size_t i = first; i < first + k; ++i) {
                    float s = want[0][i];
                    for (size_t m = 1; m < W; ++m) s += want[m][i];
                    for (size_t m = 0; m < W; ++m) want[m][i] = s;
                }
                sum->send(1, cut, rows, narrow, nullptr);
                sum->finish(1, cut, rows, narrow);
                for (size_t m = 0; m < W; ++m)
                    require(std::memcmp(want[m].data(), sum->partial(m).buffer->host_ptr(), n * sizeof(float)) == 0, "a lane's narrower sum did not start at its own rows");
                count += k * W;
            }
            count += group_sums::latent_join(members, uint32_t(W) * 977u, [](bool ok, const std::string& what) { require(ok, what.c_str()); });
            auto refused = [&](const std::function<void()>& f) {
                try { f(); } catch (const std::exception&) { return true; }
                return false;
            };
            std::vector<float> small(reserved * width);
            const backend::BufferPtr sb = cpus[0]->adopt(small.data(), small.size() * sizeof(float));
            std::vector<backend::Slice> xs(W, backend::Slice{sb.get(), 0});
            require(refused([&] { std::vector<backend::Slice> fewer(xs.begin(), xs.end() - 1); sum->sum_into(fewer, 1, width); }), "a sum of fewer members was taken");
            require(refused([&] { sum->sum_into(xs, reserved + 1, width); }), "a sum past the reserved rows was taken");
            require(refused([&] { sum->sum_into(xs, 1, width + 1); }), "a sum of another width was taken");
            require(refused([&] { sum->sum_in_place(reserved, width + 1); }), "a sum in place past the reserved rows was taken");
            require(refused([&] { sum->send(2, 0, 1, width, nullptr); }), "a sum of a third lane was taken");
            require(refused([&] { sum->send(0, reserved, 1, width, nullptr); }), "a lane's sum past the reserved rows was taken");
            require(refused([&] { std::vector<backend::Slice> past(W, backend::Slice{sb.get(), 1}); sum->sum_into(past, reserved, width); }), "a sum past a residual's storage was taken");
            std::vector<backend::Backend*> reversed(members.rbegin(), members.rend());
            require(refused([&] { cpus[0]->join(reversed, 1, 1); }), "a collective joined by a member not first was made");
            NotCpu other;
            std::vector<backend::Backend*> mixed = members;
            mixed.back() = &other;
            require(refused([&] { cpus[0]->join(mixed, 1, 1); }), "a CPU collective over a backend not the CPU was made");
            // The oracle the device collectives are held to, signed zeros, tails and offsets included, at the widths no device here runs.
            if (W >= 5) count += group_sums::check(members, *cpus[0]->join(members, 64, 97), 97, {1, 3, 64}, uint32_t(W * 31 + threads), [](bool ok, const std::string& what) { require(ok, what.c_str()); });
        }
    return count;
}

// Every column of the prompt's three-, two- and one-column dots against one oracle: FMAs per lane over segments of 512 values, each segment added to its lane's total, the totals added in order, then the tail's FMAs in order.
// A prompt row lands in any of the three by its place in the batch, so all must give the oracle's bits; the target is built without contraction, so a tail the kernel leaves to the compiler fails here.
static size_t check_prefill_reduction() {
    size_t count = 0;
    for (size_t n : std::array<size_t, 19>{0,1,2,7,8,9,15,16,17,31,32,33,127,128,129,1023,1024,1025,2048}) {
        for (size_t offset = 0; offset < 8; ++offset) {
            const size_t stride = n + 13;
            std::vector<float> rows(4 * stride + 8), inputs(3 * stride + 8);
            for (size_t i = 0; i < rows.size(); ++i)
                rows[i] = float(int((i * 1471 + 7) % 65521) - 32760) / 317.0f;
            for (size_t i = 0; i < inputs.size(); ++i)
                inputs[i] = float(int((i * 769 + 23) % 32749) - 16374) / 523.0f;
            const float* r = rows.data() + offset;
            const float* x = inputs.data() + offset;
            float three[12], two[8], one[12];
            backend::CpuBackend::dot_f32_x4x3(r, stride, x, x + stride, x + 2 * stride, n, three, three + 4, three + 8);
            backend::CpuBackend::dot_f32_x4x2(r, stride, x, x + stride, n, two, two + 4);
            for (size_t c = 0; c < 3; ++c) backend::CpuBackend::dot_f32_x4(r, stride, x + c * stride, n, one + c * 4);
            for (size_t c = 0; c < 3; ++c) for (size_t k = 0; k < 4; ++k) {
                float lanes[8] = {};
                size_t j = 0;
                while (j + 8 <= n) {
                    float segment[8] = {};
                    for (const size_t end = std::min(n / 8 * 8, j + 512); j < end; j += 8)
                        for (size_t lane = 0; lane < 8; ++lane)
                            segment[lane] = std::fma(r[k * stride + j + lane], x[c * stride + j + lane], segment[lane]);
                    for (size_t lane = 0; lane < 8; ++lane) lanes[lane] += segment[lane];
                }
                float v = lanes[0];
                for (size_t lane = 1; lane < 8; ++lane) v += lanes[lane];
                for (; j < n; ++j) v = std::fma(r[k * stride + j], x[c * stride + j], v);
                require(std::memcmp(&v, &three[c * 4 + k], sizeof(float)) == 0,
                        "a column of the three-column prompt dot differs from the ordered FMA oracle");
                require(c == 2 || std::memcmp(&v, &two[c * 4 + k], sizeof(float)) == 0,
                        "a column of the two-column prompt dot differs from the ordered FMA oracle");
                require(std::memcmp(&v, &one[c * 4 + k], sizeof(float)) == 0,
                        "the one-column prompt dot differs from the ordered FMA oracle");
                count += c == 2 ? 2 : 3;
            }
        }
    }
    return count;
}

// A zero-weight lane holds the block peak; a one-hot weight reads a much smaller original activation, which quantizing the inputs would change.
static size_t check_q8_inputs(backend::CpuBackend& cpu) {
    constexpr size_t columns = 3, rows = 65;
    constexpr int codes[] = {-128, -127, -1, 0, 1, 127};
    size_t count = 0;
    for (int threads : {1, 3}) for (size_t nin : {size_t(32), size_t(96), size_t(288)}) {
        cpu.set_threads(threads);
        const size_t bytes = nin / 32 * 34;
        std::vector<uint8_t> w(rows * bytes);
        std::vector<float> x(columns * nin), y(columns * rows + 2), z(y.size());
        const auto wb = cpu.adopt(w.data(), w.size()), xb = cpu.adopt(x.data(), x.size() * sizeof(float));
        const auto yb = cpu.adopt(y.data(), y.size() * sizeof(float)), zb = cpu.adopt(z.data(), z.size() * sizeof(float));
        const std::array<uint32_t, columns> ids{};
        const std::array<float, columns> gains{1, 1, 1};
        const auto ib = cpu.adopt(ids.data(), sizeof(ids)), gb = cpu.adopt(gains.data(), sizeof(gains));
        const backend::Backend::Routing routing{{ib.get(), 0}, {gb.get(), 0}, 1, 1};
        const backend::RowRun decode[] = {{columns, 1}}, prompt[] = {{columns, columns}}, mixed[] = {{1, 1}, {columns, columns}};
        for (uint16_t h : {uint16_t(0x3800), uint16_t(0xb800), uint16_t(0x2400)}) for (size_t lane = 0; lane < nin; ++lane) {
            std::fill(w.begin(), w.end(), uint8_t(0));
            for (size_t o = 0; o < rows; ++o) {
                for (size_t b = 0; b < nin / 32; ++b) {
                    w[o * bytes + b * 34] = uint8_t(h);
                    w[o * bytes + b * 34 + 1] = uint8_t(h >> 8);
                }
                w[o * bytes + lane / 32 * 34 + 2 + lane % 32] = uint8_t(codes[o % 6]);
            }
            std::fill(x.begin(), x.end(), 0.0f);
            for (size_t c = 0; c < columns; ++c) {
                x[c * nin + lane] = float(c + 1) / 65536.0f;
                x[c * nin + lane / 32 * 32 + (lane + 1) % 32] = c % 2 ? -1.0f : 1.0f;
            }
            auto reset = [&](float initial) {
                std::fill(y.begin(), y.end(), initial); std::fill(z.begin(), z.end(), initial);
                y.front() = y.back() = z.front() = z.back() = 12345.0f;
            };
            auto check = [&](const std::vector<float>& out, float initial) {
                require(out.front() == 12345.0f && out.back() == 12345.0f, "Q8 original-input output guard changed");
                for (size_t c = 0; c < columns; ++c) for (size_t o = 0; o < rows; ++o) {
                    const float expected = initial + f16_to_f32(h) * float(codes[o % 6]) * x[c * nin + lane];
                    require(out[1 + c * rows + o] == expected, "Q8 product rounded its original F32 activation");
                    ++count;
                }
            };
            reset(0);
            for (size_t c = 0; c < columns; ++c)
                cpu.matmul({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), c * nin}, {yb.get(), 1 + c * rows}, nin, rows, 1);
            check(y, 0);
            for (const backend::RowRuns runs : {backend::RowRuns{decode, 1}, {prompt, 1}, {mixed, 2}}) {
                reset(0);
                cpu.matmul_group({{{quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {yb.get(), 1}, rows},
                                  {{quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {zb.get(), 1}, rows}}, {xb.get(), 0}, nin, columns, runs);
                check(y, 0); check(z, 0);
                reset(0);
                cpu.matmul_experts({{{quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {yb.get(), 1}, rows}}, {xb.get(), 0}, nin, columns, routing, runs);
                check(y, 0);
                reset(1);
                cpu.matmul_add({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 1}, nin, rows, columns, runs);
                check(y, 1);
                cpu.matmul_experts_add({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), 0}, {zb.get(), 1}, nin, rows, columns, routing, runs);
                check(z, 1);
            }
        }
    }
    return count;
}

static size_t check_q8_scales(backend::CpuBackend& cpu) {
    size_t count = 0;
    std::array<uint8_t, 34> row{};
    std::array<float, 32> x{};
    // The CPU backend adopts the caller's pointer rather than copying, so one handle per array stays valid while the sweep rewrites them in place.
    float actual = 0.0f;
    const auto row_buf = cpu.adopt(row.data(), row.size());
    const auto x_buf = cpu.adopt(x.data(), x.size() * sizeof(float));
    const auto out_buf = cpu.adopt(&actual, sizeof(float));
    for (unsigned h = 0; h < 65536; ++h) {
        if ((h & 0x7c00) == 0x7c00) continue;
        row[0] = uint8_t(h);
        row[1] = uint8_t(h >> 8);
        const size_t lane = h % x.size();
        x[lane] = 1.0f;
        for (int q : {-128, -1, 0, 127}) {
            std::fill(row.begin() + 2, row.end(), uint8_t(q));
            // A one-hot input makes every finite f16 scale times int8 exact in f32, independently of the SIMD reduction order.
            const float expected = f16_to_f32(uint16_t(h)) * float(q);
            actual = 0.0f;
            cpu.matmul({quant::GGML_TYPE_Q8_0, {row_buf.get(), 0}}, {x_buf.get(), 0},
                       {out_buf.get(), 0}, quant::Q8_0_BLOCK, 1, 1, {}, backend::Dtype::f32);
            require(std::isfinite(actual) && actual == expected, "Q8 scale or signed weight differs");
            ++count;
        }
        x[lane] = 0.0f;
    }
    return count;
}

struct Matrix {
    uint32_t type;
    size_t rows;
    std::vector<float> weights;
    std::vector<uint8_t> packed;
    std::vector<float> separate, grouped;

    const uint8_t* data() const {
        return type == quant::GGML_TYPE_F32
            ? reinterpret_cast<const uint8_t*>(weights.data()) : packed.data();
    }
    size_t bytes() const {
        return type == quant::GGML_TYPE_F32 ? weights.size() * sizeof(float) : packed.size();
    }

    Matrix(uint32_t t, size_t n, size_t width, size_t batch) : type(t), rows(n) {
        weights.resize(rows * width);
        for (size_t i = 0; i < weights.size(); ++i)
            weights[i] = float(int((i * 37 + 13) % 257) - 128) / 128.0f;
        if (type != quant::GGML_TYPE_F32) {
            const auto* q = quant::Registry::instance().get(type);
            const size_t blocks = weights.size() / q->block_size;
            packed.resize(blocks * q->type_size);
            if (const auto quantize = testq::quantizer(type)) quantize(weights.data(), packed.data(), blocks);
            else if (type == quant::GGML_TYPE_MXFP4) packed = testq::mxfp4_matrix(weights.size(), 71);
            // The weights are multiples of 1/128, which BF16 holds exactly; the scales below are for blocks of more than one value.
            else if (type == quant::GGML_TYPE_BF16)
                for (size_t i = 0; i < weights.size(); ++i) {
                    const uint16_t b = f32_to_bf16(weights[i]);
                    std::memcpy(packed.data() + 2 * i, &b, sizeof(b));
                }
            else {
                for (size_t i = 0; i < packed.size(); ++i)
                    packed[i] = uint8_t(i * 73 + 19);
                for (size_t b = 0; b < blocks; ++b) {
                    uint8_t* p = packed.data() + b * q->type_size;
                    // Finite binary-power scales, including f16 subnormals.
                    const uint16_t scale = b % 3 == 0 ? 1 : 0x2000;
                    const size_t offset = type == quant::GGML_TYPE_Q6_K ? 208 : 0;
                    std::memcpy(p + offset, &scale, sizeof(scale));
                    if (type != quant::GGML_TYPE_Q6_K)
                        std::memcpy(p + 2, &scale, sizeof(scale));
                }
            }
            q->dequantize(packed.data(), weights.data(), blocks);
        }
        separate.assign(rows * batch + 2, 123456.0f);
        grouped = separate;
    }

    // Adopted once per matrix; the fixture outlives the handle.
    backend::BufferPtr buffer(backend::CpuBackend& cpu) {
        if (!handle) handle = cpu.adopt(data(), bytes());
        return handle;
    }
    backend::Projection projection(backend::CpuBackend& cpu) {
        return {{type, {buffer(cpu).get(), 0}}, {out_buffer(cpu).get(), 1}, rows};
    }
    backend::BufferPtr out_buffer(backend::CpuBackend& cpu) {
        if (!out_handle) out_handle = cpu.adopt(grouped.data(), grouped.size() * sizeof(float));
        return out_handle;
    }
    backend::BufferPtr sep_buffer(backend::CpuBackend& cpu) {
        if (!sep_handle) sep_handle = cpu.adopt(separate.data(), separate.size() * sizeof(float));
        return sep_handle;
    }
    backend::BufferPtr out_handle, sep_handle;
    backend::BufferPtr handle;
};

static size_t check(backend::CpuBackend& cpu, std::array<uint32_t, 3> types,
                    size_t width, size_t rows, size_t batch) {
    std::array<Matrix, 3> matrices = {
        Matrix(types[0], rows, width, batch),
        Matrix(types[1], rows + 2, width, batch),
        Matrix(types[2], rows + 4, width, batch)};
    std::vector<float> x(width * batch);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = float(int((i * 19 + 7) % 101) - 50) / 32.0f;
    const auto original = x;
    const auto x_buf = cpu.adopt(x.data(), x.size() * sizeof(float));
    for (auto& m : matrices)
        cpu.matmul({m.type, {m.buffer(cpu).get(), 0}}, {x_buf.get(), 0},
                   {m.sep_buffer(cpu).get(), 1}, width, m.rows, batch, {}, backend::Dtype::f32);
    cpu.matmul_group({matrices[0].projection(cpu), matrices[1].projection(cpu),
                      matrices[2].projection(cpu)}, {x_buf.get(), 0}, width, batch, {}, backend::Dtype::f32);
    require(x == original, "grouped matmul modified activations");
    size_t count = 0;
    for (const auto& m : matrices) {
        require(std::memcmp(m.separate.data(), m.grouped.data(), m.grouped.size() * sizeof(float)) == 0,
                "grouped output differs from separate calls or overwrote a sentinel");
        require(m.grouped.front() == 123456.0f && m.grouped.back() == 123456.0f,
                "output boundary overwritten");
        for (size_t b = 0; b < batch; ++b) {
            for (size_t o = 0; o < m.rows; ++o) {
                double expected = 0, magnitude = 0;
                for (size_t i = 0; i < width; ++i) {
                    const double product = double(m.weights[o * width + i]) * x[b * width + i];
                    expected += product;
                    magnitude += std::abs(product);
                }
                const float actual = m.grouped[1 + b * m.rows + o];
                require(std::isfinite(actual) && std::abs(actual - expected) <= 2e-6 * (1 + magnitude),
                        "output differs from double-precision dot oracle");
                ++count;
            }
        }
    }
    auto& first = matrices[0];
    std::fill(first.grouped.begin() + 1, first.grouped.end() - 1, 123456.0f);
    cpu.matmul_group({first.projection(cpu)}, {x_buf.get(), 0}, width, batch, {}, backend::Dtype::f32);
    require(first.grouped == first.separate, "single-projection fallback differs");
    return count;
}

// Activation magnitude sweep: the ordinary cases keep x within about +-1.6, which let a kernel that gave Inf and NaN on large inputs pass, since a fused dot sums q*x before the block scale and can overflow first.
// The oracle bound is relative to magnitude, so extreme scales are testable here without loosening anything.
static size_t check_magnitudes(backend::CpuBackend& cpu) {
    size_t values = 0;
    for (float mag : {1e-30f, 1e-8f, 1.0f, 1e8f, 1e30f, 1e36f}) {
        for (uint32_t type : {quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_0,
                              quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_Q4_K,
                              quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K,
                              quant::GGML_TYPE_F32}) {
            const size_t width = type == quant::GGML_TYPE_F32 ? 37 : 256;
            Matrix m(type, 17, width, 1);
            std::vector<float> x(width);
            const auto x_buf = cpu.adopt(x.data(), x.size() * sizeof(float));
            // Sign matters as much as magnitude: a mixed-sign pattern lets the inner sum cancel and never reach the overflow window, so same-sign inputs maximise sum(q*x) instead.
            for (size_t i = 0; i < width; ++i)
                x[i] = mag >= 1e30f ? mag
                     : mag * float(int((i * 19 + 7) % 101) - 50) / 50.0f;
            cpu.matmul({m.type, {m.buffer(cpu).get(), 0}}, {x_buf.get(), 0},
                   {m.sep_buffer(cpu).get(), 1}, width, m.rows, 1, {}, backend::Dtype::f32);
            for (size_t o = 0; o < m.rows; ++o) {
                double expected = 0, magnitude = 0;
                for (size_t i = 0; i < width; ++i) {
                    const double product = double(m.weights[o * width + i]) * x[i];
                    expected += product;
                    magnitude += std::abs(product);
                }
                // Only meaningful where the true answer is representable: at extreme magnitudes some rows genuinely exceed FLT_MAX, and infinity for those is correct.
                // The interesting rows are those whose result fits while the kernel's intermediate sum(q*x) does not, the overflow this sweep exists to catch.
                if (!(std::abs(expected) <= 3.0e38)) continue;
                const float actual = m.separate[1 + o];
                require(std::isfinite(actual),
                        ("nonfinite output where the exact result fits: type " +
                         std::to_string(type) + " mag " +
                         std::to_string(mag)).c_str());
                require(std::abs(actual - expected) <= 2e-6 * (1 + magnitude),
                        "magnitude sweep differs from double-precision dot oracle");
                ++values;
            }
        }
    }
    return values;
}

// Rows of a batch carry their own positions.
// Three rows at positions that are neither consecutive nor ordered, two heads each read at a padded stride and written contiguously, against a double-precision norm-then-rotate reference reading the same table at the row's own position.
static size_t check_row_positions(backend::CpuBackend& cpu) {
    const size_t rows = 3, heads = 2, half = 4, head_dim = 2 * half;
    const size_t stride = heads * head_dim + 3, table = 12;
    const uint32_t pos[rows] = {5, 2, 9};
    std::vector<float> x(rows * stride), w(head_dim), cs(table * half), sn(table * half);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(int((i * 37 + 11) % 97) - 48) / 17.0f;
    for (size_t i = 0; i < head_dim; ++i) w[i] = 0.5f + 0.125f * float(i);
    for (size_t p = 0; p < table; ++p)
        for (size_t i = 0; i < half; ++i) {
            const double f = std::pow(10000.0, -2.0 * double(i) / double(head_dim));
            cs[p * half + i] = float(std::cos(double(p) * f));
            sn[p * half + i] = float(std::sin(double(p) * f));
        }
    const std::vector<float> in = x;
    const auto x_buf = cpu.adopt(x.data(), x.size() * sizeof(float));
    const auto w_buf = cpu.adopt(w.data(), w.size() * sizeof(float));
    const auto c_buf = cpu.adopt(cs.data(), cs.size() * sizeof(float));
    const auto s_buf = cpu.adopt(sn.data(), sn.size() * sizeof(float));
    std::vector<float> out(rows * heads * head_dim);
    const auto o_buf = cpu.adopt(out.data(), out.size() * sizeof(float));
    cpu.norm_rope_partial({o_buf.get(), 0}, {x_buf.get(), 0}, rows, stride, head_dim, heads, head_dim, head_dim, {w_buf.get(), 0}, 1e-6f,
                          {c_buf.get(), 0}, {s_buf.get(), 0}, pos, backend::RopeForm{});
    size_t count = 0;
    for (size_t r = 0; r < rows; ++r)
        for (size_t h = 0; h < heads; ++h) {
            const float* src = in.data() + r * stride + h * head_dim;
            double ss = 0.0;
            for (size_t i = 0; i < head_dim; ++i) ss += double(src[i]) * src[i];
            const double inv = 1.0 / std::sqrt(ss / double(head_dim) + 1e-6);
            for (size_t i = 0; i < half; ++i) {
                const double a = src[i] * inv * w[i], b = src[i + half] * inv * w[i + half];
                const double c = cs[pos[r] * half + i], s = sn[pos[r] * half + i];
                const double want[2] = {a * c - b * s, a * s + b * c};
                const float* got = out.data() + (r * heads + h) * head_dim;
                for (int k = 0; k < 2; ++k) {
                    const double g = got[k ? i + half : i];
                    require(std::fabs(g - want[k]) <= 1e-5 * (1.0 + std::fabs(want[k])),
                            "norm_rope_partial differs from the per-position reference");
                    ++count;
                }
            }
        }
    return count;
}

// Rows picked out of order, one of them twice, land in pick order; a row beyond the source is refused before anything is written.
static size_t check_gather(backend::CpuBackend& cpu) {
    const size_t width = 7, n = 5;
    std::vector<float> src(n * width), dst(4 * width, -1.0f);
    for (size_t i = 0; i < src.size(); ++i) src[i] = float(i) * 0.25f;
    const uint32_t pick[4] = {4, 1, 1, 0};
    const auto s = cpu.adopt(src.data(), src.size() * sizeof(float));
    const auto d = cpu.adopt(dst.data(), dst.size() * sizeof(float));
    cpu.gather_rows({d.get(), 0}, {s.get(), 0}, width, pick, 4);
    size_t count = 0;
    for (size_t i = 0; i < 4; ++i)
        for (size_t j = 0; j < width; ++j) {
            require(dst[i * width + j] == src[pick[i] * width + j], "gathered row differs");
            ++count;
        }
    const uint32_t beyond[1] = {5};
    bool rejected = false;
    try { cpu.gather_rows({d.get(), 0}, {s.get(), 0}, width, beyond, 1); }
    catch (const std::runtime_error&) { rejected = true; }
    require(rejected && dst[0] == src[4 * width], "row beyond the source was gathered");
    return count;
}

// Every pair of extents of one class gives the same bits through each dtype's matrix products and shared attention (row_classes::check).
static size_t check_row_classes(backend::CpuBackend& cpu) {
    return row_classes::check(cpu,
                              {quant::GGML_TYPE_F32, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_Q4_K,
                               quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_MXFP4},
                              [](uint32_t type, size_t nin, size_t rows, uint32_t) {
                                  const Matrix m(type, rows, nin, 1);
                                  return std::vector<uint8_t>(m.data(), m.data() + m.bytes());
                              });
}

// The CPU's routed step (moe_step, its decode step or the base op) against the calls the three architectures made before it, written out in the test: each type combination, decode rows and a prompt, every output bit for bit.
static size_t check_moe_step(backend::CpuBackend& cpu, const moe::Matrix& matrix) {
    const moe::Shape shapes[] = {{256, 16, 4, 64, moe::kFlash, true}, {256, 16, 4, 256, moe::k35b, false}, {256, 16, 4, 64, moe::k30b, false}};
    size_t values = 0;
    for (const moe::Shape& s : shapes) {
        const moe::Weights w = moe::weights(cpu, s, matrix, 71);
        for (size_t rows : {size_t(1), size_t(3), size_t(5)}) {
            const std::vector<float> h = moe::inputs(rows, s.E, 72), y0 = moe::residual(rows, s.E, 73);
            const std::vector<backend::RowRun> prompt = {{rows, rows}};
            for (const auto& runs : {moe::decode_runs(rows), prompt})
                for (backend::Dtype dtype : {backend::Dtype::f32, backend::Dtype::f16}) {
                    std::string what;
                    const size_t n = moe::same(moe::run(cpu, w, h, y0, rows, runs, dtype, moe::How::op), moe::run(cpu, w, h, y0, rows, runs, dtype, moe::How::calls), what);
                    require(n != 0, ("the routed step's " + what + " differ from the calls it replaced").c_str());
                    values += n;
                }
        }
    }
    return values;
}

// The CPU backend counting its routed products through matmul_experts, which the base step calls and CpuBackend's decode step does not.
struct StepWitness : backend::CpuBackend {
    size_t routed = 0;
    void matmul_experts(std::initializer_list<backend::Projection> projections, backend::CSlice x, size_t nin, size_t rows, const Routing& routing,
                        backend::RowRuns runs = {}, backend::Dtype dtype = backend::Dtype::f16) override {
        ++routed;
        backend::CpuBackend::matmul_experts(projections, x, nin, rows, routing, runs, dtype);
    }
};

// CpuBackend::moe_step's decode step against the base step (Backend::moe_step), every output bit for bit, on 1 and 4 threads and 1 to 4 and 8 rows.
// Steps of decode rows at f16 must take it whatever their weight types and every other step the base, which the witness's routed products tell apart.
static size_t check_moe_decode_step(const moe::Matrix& matrix) {
    const uint32_t f32 = quant::GGML_TYPE_F32, q4k = quant::GGML_TYPE_Q4_K, q6k = quant::GGML_TYPE_Q6_K, q8 = quant::GGML_TYPE_Q8_0, mx = quant::GGML_TYPE_MXFP4;
    const uint32_t q51 = quant::GGML_TYPE_Q5_1, q50 = quant::GGML_TYPE_Q5_0, q5k = quant::GGML_TYPE_Q5_K, bf16 = quant::GGML_TYPE_BF16;
    const backend::RouteRule::Score softplus = backend::RouteRule::Score::sqrt_softplus, sigmoid = backend::RouteRule::Score::sigmoid;
    struct Case { moe::Shape s; bool decode; const char* what; };
    const Case cases[] = {
        {{256, 16, 4, 256, {q4k, q6k, q4k, q6k}, false}, true, "Q4_K and Q6_K with a gated shared expert"},
        {{256, 16, 4, 256, {q4k, q6k, 0, 0}, true}, true, "Q4_K and Q6_K without a shared expert"},
        {{256, 16, 4, 64, {mx, mx, mx, mx}, false}, true, "MXFP4 with a gated shared expert"},
        {{256, 16, 4, 256, {q6k, q4k, q4k, mx}, true, 7.0f}, true, "mixed types under a SwiGLU limit"},
        {{256, 16, 4, 256, {q4k, q6k, q6k, q4k}, false, 0.0f, f32, f32, false}, true, "a shared expert without a row gate"},
        {{256, 16, 4, 64, {mx, mx, mx, mx}, false, 7.0f, f32, f32, false, softplus}, true, "DeepSeek's step: MXFP4, an ungated shared expert, a limit and sqrt_softplus routing with a bias"},
        {{256, 16, 4, 64, {mx, mx, mx, mx}, false, 7.0f, f32, f32, false, sigmoid, backend::GluForm::quick_gelu}, true,
         "MiniMax's step: sigmoid routing with a bias, scaled by 2 and normalized, quick_gelu under a limit, an ungated shared expert"},
        {{256, 16, 4, 64, {f32, f32, f32, f32}, false, 7.0f, f32, f32, false, sigmoid, backend::GluForm::quick_gelu}, true,
         "MiniMax's step on F32 experts"},
        {{256, 16, 4, 64, {mx, mx, 0, 0}, false, 0.0f, q8}, true, "a quantized router"},
        {{256, 16, 4, 256, {q4k, q6k, q4k, q6k}, false, 0.0f, f32, q8}, true, "a quantized row gate"},
        {{256, 16, 4, 64, {f32, f32, f32, f32}, false}, true, "F32 experts"},
        {{256, 16, 4, 64, {q8, q8, 0, 0}, true}, true, "Q8_0 experts, which have no packed dot"},
        {{256, 16, 4, 256, {q4k, q6k, q8, q8}, false}, true, "a Q8_0 shared expert"},
        {{256, 16, 4, 64, moe::kFlash, true}, true, "Qwen3.8-Flash-Next's step: a Q5_1 down and a Q8_0 shared expert"},
        {{256, 16, 4, 256, {q8, q8, q8, q8}, false, 0.0f, f32, q8}, true, "Qwen3.6-35B-A3B Q8_0's step, its row gate Q8_0"},
        {{256, 16, 4, 256, {q4k, q5k, q8, q8}, false}, true, "a Q5_K down beside a Q8_0 shared expert"},
        {{256, 16, 4, 64, {mx, mx, bf16, bf16}, false, 7.0f, bf16, f32, false, softplus}, true, "DeepSeek's step with a BF16 router and shared expert"},
        {{256, 16, 4, 64, {q51, q50, q51, q51}, false, 0.0f, q50, q51}, true, "Q5_0 and Q5_1 everywhere, whose dense Q5_0 rows have no row dot"},
    };
    StepWitness cpu;
    size_t values = 0;
    for (const Case& c : cases) {
        const moe::Weights w = moe::weights(cpu, c.s, matrix, 91);
        for (int threads : {1, 4}) {
            cpu.set_threads(threads);
            for (size_t rows : {size_t(1), size_t(2), size_t(3), size_t(4), size_t(8)}) {
                const std::vector<float> h = moe::inputs(rows, c.s.E, 92), y0 = moe::residual(rows, c.s.E, 93);
                const std::vector<backend::RowRun> none, prompt = {{rows, 512}}, mixed = {{1, 1}, {rows, 512}};
                std::vector<std::pair<const std::vector<backend::RowRun>*, bool>> runs = {{&prompt, false}};
                runs.push_back({&none, rows == 1});
                const std::vector<backend::RowRun> decode = moe::decode_runs(rows);
                runs.push_back({&decode, true});
                if (rows > 1) runs.push_back({&mixed, false});
                for (const auto& [r, decode_rows] : runs)
                    for (backend::Dtype dtype : {backend::Dtype::f32, backend::Dtype::f16}) {
                        cpu.routed = 0;
                        const moe::Out op = moe::run(cpu, w, h, y0, rows, *r, dtype, moe::How::op);
                        const bool took = cpu.routed == 0, want = c.decode && decode_rows && dtype == backend::Dtype::f16;
                        require(took == want, (std::string("the CPU's routed step on ") + c.what + (want ? " left decode rows to the base" : " took the decode step")).c_str());
                        std::string what;
                        const size_t n = moe::same(op, moe::run(cpu, w, h, y0, rows, *r, dtype, moe::How::base), what);
                        require(n != 0, (std::string("the CPU's routed step on ") + c.what + " gave other " + what + " than the base step").c_str());
                        values += n;
                    }
            }
        }
    }
    return values;
}

// Expert stacks adopted with their file (Backend::adopt_file) over zeros in memory: the CPU's routed step and products read the picked experts from the file, so every output has the bits of the stacks held in memory.
// The stacks lie at offsets that are no multiple of a page, and the step takes the decode step, the base and the prompt products on 1 and 4 threads.
static size_t check_experts_from_file(const moe::Matrix& matrix) {
    const uint32_t q4k = quant::GGML_TYPE_Q4_K, q6k = quant::GGML_TYPE_Q6_K, mx = quant::GGML_TYPE_MXFP4, f32 = quant::GGML_TYPE_F32;
    const moe::Shape shapes[] = {{256, 16, 4, 64, {mx, mx, mx, mx}, false, 7.0f, f32, f32, false, backend::RouteRule::Score::sqrt_softplus}, {256, 16, 4, 256, {q4k, q6k, q4k, q6k}, false}};
    const std::filesystem::path path = std::filesystem::temp_directory_path() / ("llmx-experts-from-file-" + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())) + ".bin");
    backend::CpuBackend cpu;
    size_t values = 0;
    for (const moe::Shape& s : shapes) {
        const moe::Weights w = moe::weights(cpu, s, matrix, 95);
        uint64_t at[3] = {};
        {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out.write("0123456789abc", 13);
            uint64_t offset = 13;
            const backend::BufferPtr* stacks[3] = {&w.gate, &w.up, &w.down};
            for (size_t k = 0; k < 3; ++k) {
                at[k] = offset;
                out.write((const char*)(*stacks[k])->host_ptr(), std::streamsize((*stacks[k])->size()));
                offset += (*stacks[k])->size();
            }
            require(bool(out), "the experts' file was not written");
        }
        {
            const auto file = std::make_shared<const format::FileReader>(path.string());
            std::vector<uint8_t> zeros(std::max({w.gate->size(), w.up->size(), w.down->size()}), 0);
            moe::Weights read = w;
            read.gate = cpu.adopt_file(zeros.data(), w.gate->size(), file, at[0]);
            read.up = cpu.adopt_file(zeros.data(), w.up->size(), file, at[1]);
            read.down = cpu.adopt_file(zeros.data(), w.down->size(), file, at[2]);
            for (int threads : {1, 4}) {
                cpu.set_threads(threads);
                for (size_t rows = 1; rows <= 3; ++rows) {
                    const std::vector<float> h = moe::inputs(rows, s.E, 96), y0 = moe::residual(rows, s.E, 97);
                    const std::vector<backend::RowRun> prompt = {{rows, 512}}, decode = moe::decode_runs(rows);
                    for (const auto* runs : {&decode, &prompt})
                        for (backend::Dtype dtype : {backend::Dtype::f32, backend::Dtype::f16}) {
                            std::string what;
                            const size_t n = moe::same(moe::run(cpu, read, h, y0, rows, *runs, dtype, moe::How::op), moe::run(cpu, w, h, y0, rows, *runs, dtype, moe::How::op), what);
                            require(n != 0, ("experts read from their file gave other " + what + " than the stacks in memory").c_str());
                            values += n;
                        }
                }
            }
        }
        std::filesystem::remove(path);
    }
    return values;
}

// Expert row windows (Projection::first, pitch) of a Q8_0 stack adopted with its file and ending the file: each window, the last expert's at the matrix end included, reads only its rows.
// Experts 0 and 3 of four are picked, so the read skips a gap, and every output has the bits of the same window over the stack in memory.
static size_t check_expert_windows_from_file() {
    const size_t nin = 64, pitch = 8, n_expert = 4, k = 2, rows = 2;
    const uint32_t q8 = quant::GGML_TYPE_Q8_0;
    const size_t rb = quant::row_bytes(q8, nin);
    std::vector<uint8_t> w(n_expert * pitch * rb);
    uint32_t seed = 11;
    for (size_t i = 0; i < w.size(); ++i) { seed = seed * 1664525u + 1013904223u; w[i] = uint8_t(seed >> 24); }
    for (size_t b = 0; b < w.size(); b += 34) { w[b] = 0x00; w[b + 1] = 0x20; }   // a finite half scale for every block
    const std::filesystem::path path = std::filesystem::temp_directory_path() / ("llmx-expert-windows-" + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())) + ".bin");
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write("0123456", 7);
        out.write((const char*)w.data(), std::streamsize(w.size()));
        require(bool(out), "the expert windows' file was not written");
    }
    backend::CpuBackend cpu;
    size_t values = 0;
    {
        const auto file = std::make_shared<const format::FileReader>(path.string());
        std::vector<uint8_t> zeros(w.size(), 0);
        const auto held = cpu.adopt(w.data(), w.size()), read = cpu.adopt_file(zeros.data(), w.size(), file, 7);
        std::vector<float> x(rows * nin), ids_f(rows * k), wts(rows * k, 1.0f);
        for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i * 37 % 61) - 30) / 16.0f;
        const uint32_t picks[4] = {0, 3, 3, 0};
        for (size_t i = 0; i < rows * k; ++i) std::memcpy(&ids_f[i], &picks[i], 4);
        const auto xb = cpu.adopt(x.data(), x.size() * sizeof(float)), ib = cpu.adopt(ids_f.data(), ids_f.size() * sizeof(float));
        const auto wtb = cpu.adopt(wts.data(), wts.size() * sizeof(float));
        const backend::Backend::Routing routing{{ib.get(), 0}, {wtb.get(), 0}, k, n_expert};
        for (const auto& [first, nout] : {std::pair<size_t, size_t>{5, 3}, {2, 3}, {0, 8}})
            for (int threads : {1, 4}) {
                cpu.set_threads(threads);
                const std::vector<backend::RowRun> prompt = {{rows, 512}}, decode = moe::decode_runs(rows);
                for (const auto* runs : {&decode, &prompt})
                    for (backend::Dtype dtype : {backend::Dtype::f32, backend::Dtype::f16}) {
                        std::vector<float> y[2];
                        for (size_t a = 0; a < 2; ++a) {
                            y[a].assign(rows * k * nout, 0.0f);
                            const auto yb = cpu.adopt(y[a].data(), y[a].size() * sizeof(float));
                            backend::Projection p({q8, {(a ? read : held).get(), 0}}, {yb.get(), 0}, nout);
                            p.first = first;
                            p.pitch = pitch;
                            cpu.matmul_experts({p}, {xb.get(), 0}, nin, rows, routing, {runs->data(), runs->size()}, dtype);
                            cpu.sync();
                        }
                        require(std::memcmp(y[0].data(), y[1].data(), y[0].size() * sizeof(float)) == 0, "an expert row window read from its file differs from the window held in memory");
                        values += y[0].size();
                    }
            }
    }
    std::filesystem::remove(path);
    return values;
}

// Routed prompt entries of the types without packed prompt dots (MXFP4, Q5_1) take float products, and unit columns give each weight as the registry's decoder writes it over every finite scale byte.
// Each entry has the bits of its expert's plain prompt product of that entry alone.
static size_t check_float_routed_prompts(backend::CpuBackend& cpu) {
    const size_t nin = 256, nout = 11, n_expert = 3, k = 2, rows = 13;
    uint32_t seed = 7;
    auto byte = [&] { seed = seed * 1664525u + 1013904223u; return uint8_t(seed >> 24); };
    size_t checks = 0;
    for (uint32_t type : {quant::GGML_TYPE_MXFP4, quant::GGML_TYPE_Q5_1}) {
        const quant::QuantType* qt = quant::Registry::instance().get(type);
        const size_t rb = quant::row_bytes(type, nin), nb = nin / qt->block_size;
        std::vector<uint8_t> w(n_expert * nout * rb);
        for (auto& b : w) b = byte();
        for (size_t i = 0; i < w.size() / qt->type_size; ++i) {
            uint8_t* blk = w.data() + i * qt->type_size;
            if (type == quant::GGML_TYPE_MXFP4) blk[0] = uint8_t(i % 253);   // every scale byte that keeps all codes finite
            else { blk[1] = uint8_t(0x30 | (blk[1] & 0x8f)); blk[3] = uint8_t(0x30 | (blk[3] & 0x8f)); }   // finite half scales and minimums of either sign
        }
        const auto wb = cpu.adopt(w.data(), w.size());
        for (backend::Dtype dtype : {backend::Dtype::f32, backend::Dtype::f16}) {
            // Unit columns through the plain prompt product: column j of row o is weight (o, j).
            std::vector<float> unit(nin * nin, 0.0f), y(nin * n_expert * nout), ref(nin);
            for (size_t j = 0; j < nin; ++j) unit[j * nin + j] = 1.0f;
            const auto ub = cpu.adopt(unit.data(), unit.size() * sizeof(float)), yb = cpu.adopt(y.data(), y.size() * sizeof(float));
            const backend::RowRun one[1] = {{nin, nin}};
            cpu.matmul({type, {wb.get(), 0}}, {ub.get(), 0}, {yb.get(), 0}, nin, n_expert * nout, nin, {one, 1}, dtype);
            cpu.sync();
            for (size_t o = 0; o < n_expert * nout; ++o) {
                qt->dequantize(w.data() + o * rb, ref.data(), nb);
                for (size_t j = 0; j < nin; ++j)
                    require(y[j * n_expert * nout + o] == ref[j] || (std::isnan(ref[j]) && std::isnan(y[j * n_expert * nout + o])), "a float prompt product read another weight than the decoder's");
                ++checks;
            }
            // Routed entries: three tokens per expert or more, against each entry alone.
            std::vector<float> x(rows * nin), ids_f(rows * k), wts(rows * k, 1.0f), out(rows * k * nout), alone(nout);
            for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(byte()) - 128) / 64.0f;
            for (size_t r = 0; r < rows; ++r)
                for (size_t j = 0; j < k; ++j) { const uint32_t e = uint32_t((r + j) % n_expert); std::memcpy(&ids_f[r * k + j], &e, 4); }
            const auto xb = cpu.adopt(x.data(), x.size() * sizeof(float)), ib = cpu.adopt(ids_f.data(), ids_f.size() * sizeof(float));
            const auto wtb = cpu.adopt(wts.data(), wts.size() * sizeof(float)), ob = cpu.adopt(out.data(), out.size() * sizeof(float));
            const auto ab = cpu.adopt(alone.data(), alone.size() * sizeof(float));
            const backend::RowRun prompt[1] = {{rows, rows}};
            const backend::Backend::Routing routing{{ib.get(), 0}, {wtb.get(), 0}, k, n_expert};
            cpu.matmul_experts({backend::Projection({type, {wb.get(), 0}}, {ob.get(), 0}, nout)}, {xb.get(), 0}, nin, rows, routing, {prompt, 1}, dtype);
            cpu.sync();
            for (size_t i = 0; i < rows * k; ++i) {
                uint32_t e;
                std::memcpy(&e, &ids_f[i], 4);
                const backend::RowRun two[1] = {{1, 2}};
                cpu.matmul({type, {wb.get(), (e * nout * rb) / sizeof(float)}}, {xb.get(), (i / k) * nin}, {ab.get(), 0}, nin, nout, 1, {two, 1}, dtype);
                cpu.sync();
                require(std::memcmp(alone.data(), out.data() + i * nout, nout * sizeof(float)) == 0, "a routed float prompt entry differs from its expert's product of it alone");
                ++checks;
            }
        }
    }
    // Q5_1's d * q is exact for every finite half scale and code, so a compiler fusing the decoder's d * q + m gives the same bits as this unfused build.
    for (uint32_t h = 0; h < 0x10000; ++h) {
        const float d = f16_to_f32(uint16_t(h));
        if (!std::isfinite(d)) continue;
        for (int q = 0; q < 32; ++q) require(std::fma(d, float(q), -(d * float(q))) == 0.0f, "a Q5_1 scale times a code rounded");
    }
    return checks;
}

// Routed decode entries of the types row_dot widens (no decode dot of their own, or none at the dtype) against the registry decoder's floats summed in double in index order and rounded once, as one row's dot is.
// 19 rows an expert reach the eight-row stretches and their remainder, at one and four generated rows over 1 to 16 threads; a NaN result need only be NaN, since its payload follows the compiler's operand order.
static size_t check_widened_routed_decode(backend::CpuBackend& cpu) {
    const size_t nin = 256, nout = 19, n_expert = 3, k = 2;
    uint32_t seed = 11;
    auto byte = [&] { seed = seed * 1664525u + 1013904223u; return uint8_t(seed >> 24); };
    size_t checks = 0;
    const backend::Dtype f32 = backend::Dtype::f32, f16 = backend::Dtype::f16;
    const std::pair<uint32_t, backend::Dtype> cases[] = {{quant::GGML_TYPE_Q5_1, f16}, {quant::GGML_TYPE_Q5_0, f16}, {quant::GGML_TYPE_Q2_K, f16}, {quant::GGML_TYPE_Q3_K, f16},
                                                         {quant::GGML_TYPE_Q4_0, f32}, {quant::GGML_TYPE_Q4_1, f32}, {quant::GGML_TYPE_MXFP4, f32}, {quant::GGML_TYPE_Q5_1, f32}};
    for (const auto& [type, dtype] : cases) {
        // Q5_1 at f16 has a decode dot of its own (q8_dots.hpp), so its entries have the bits of their expert's one-column product.
        const bool own_dot = type == quant::GGML_TYPE_Q5_1 && dtype == f16;
        const quant::QuantType* qt = quant::Registry::instance().get(type);
        const size_t rb = quant::row_bytes(type, nin), nb = nin / qt->block_size;
        std::vector<uint8_t> w(n_expert * nout * rb);
        for (auto& b : w) b = byte();
        const auto wb = cpu.adopt(w.data(), w.size());
        std::vector<float> dq(n_expert * nout * nin);
        for (size_t o = 0; o < n_expert * nout; ++o) qt->dequantize(w.data() + o * rb, dq.data() + o * nin, nb);
        for (size_t rows : {size_t(1), size_t(4)})
            for (int threads : {1, 3, 16}) {
                cpu.set_threads(threads);
                std::vector<float> x(rows * nin), ids_f(rows * k), wts(rows * k, 1.0f), out(rows * k * nout, 0.0f);
                for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(byte()) - 128) / 64.0f;
                for (size_t r = 0; r < rows; ++r)
                    for (size_t j = 0; j < k; ++j) { const uint32_t e = uint32_t((r + j) % n_expert); std::memcpy(&ids_f[r * k + j], &e, 4); }
                const auto xb = cpu.adopt(x.data(), x.size() * sizeof(float)), ib = cpu.adopt(ids_f.data(), ids_f.size() * sizeof(float));
                const auto wtb = cpu.adopt(wts.data(), wts.size() * sizeof(float)), ob = cpu.adopt(out.data(), out.size() * sizeof(float));
                const std::vector<backend::RowRun> runs = moe::decode_runs(rows);
                const backend::Backend::Routing routing{{ib.get(), 0}, {wtb.get(), 0}, k, n_expert};
                cpu.matmul_experts({backend::Projection({type, {wb.get(), 0}}, {ob.get(), 0}, nout)}, {xb.get(), 0}, nin, rows, routing, {runs.data(), runs.size()}, dtype);
                cpu.sync();
                for (size_t i = 0; i < rows * k; ++i) {
                    uint32_t e;
                    std::memcpy(&e, &ids_f[i], 4);
                    std::vector<float> alone(own_dot ? nout : 0);
                    if (own_dot) {
                        const auto ab = cpu.adopt(alone.data(), alone.size() * sizeof(float));
                        cpu.matmul({type, {wb.get(), (e * nout * rb) / sizeof(float)}}, {xb.get(), (i / k) * nin}, {ab.get(), 0}, nin, nout, 1, {}, dtype);
                        cpu.sync();
                    }
                    for (size_t o = 0; o < nout; ++o) {
                        const float* row = dq.data() + (e * nout + o) * nin;
                        double s = 0.0;
                        for (size_t j = 0; j < nin; ++j) s += (double)row[j] * (double)x[(i / k) * nin + j];
                        const float want = own_dot ? alone[o] : (float)s, got = out[i * nout + o];
                        require(std::memcmp(&want, &got, 4) == 0 || (std::isnan(want) && std::isnan(got)),
                                own_dot ? "a routed Q5_1 decode row differs from its expert's one-column product" : "a widened routed decode row differs from its double sum in index order");
                        ++checks;
                    }
                }
            }
    }
    cpu.set_threads(1);
    return checks;
}

// The CPU half of backend-vulkan's no-candidate routing check (backend.hpp route_experts): NaN scores give kNoExpert with weight 0, one finite score among -inf that expert, then the others by id.
// The routed gate-up and down calls leave an entry without an expert unwritten and add nothing for it, on two decode rows and on a 70-row prompt, every second row without candidates.
size_t check_route_edges(backend::CpuBackend& cpu) {
    const size_t n_expert = 8, k = 4, nin = 256, nout = 64;
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    const uint32_t none = 0xffffffffu;   // backend::Backend::kNoExpert
    uint32_t seed = 31;
    auto next = [&] {
        seed = seed * 1664525u + 1013904223u;
        return float(int(seed >> 9) % 2001 - 1000) / 400.0f;
    };
    size_t checks = 0;
    {
        const size_t rows = 3;
        std::vector<float> scores(rows * n_expert, nan);
        for (size_t e = 0; e < n_expert; ++e) scores[n_expert + e] = e == 5 ? 1.0f : -inf;
        for (size_t e = 0; e < n_expert; ++e) scores[2 * n_expert + e] = e == 3 ? nan : 0.25f * (float)e;
        std::vector<float> ids_w(rows * k), w(rows * k);
        const auto sb = cpu.adopt(scores.data(), scores.size() * sizeof(float));
        const auto ib = cpu.adopt(ids_w.data(), ids_w.size() * sizeof(float)), wb = cpu.adopt(w.data(), w.size() * sizeof(float));
        cpu.route_experts({sb.get(), 0}, rows, n_expert, k, backend::RouteRule::softmax(true), {ib.get(), 0}, {wb.get(), 0});
        std::vector<uint32_t> ids(rows * k);
        std::vector<float> got(rows * k);
        cpu.read(*ib, 0, ids.data(), ids.size() * sizeof(uint32_t));
        cpu.read(*wb, 0, got.data(), got.size() * sizeof(float));
        const std::vector<uint32_t> want_ids = {none, none, none, none, 5, 0, 1, 2, none, none, none, none};
        const std::vector<float> want_w = {0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (size_t i = 0; i < rows * k; ++i) {
            require(ids[i] == want_ids[i], "routing a row with no candidate gave another id than the defined one");
            require(std::memcmp(&got[i], &want_w[i], sizeof(float)) == 0, "routing a row with no candidate gave another weight than the defined one");
        }
        ++checks;
    }
    {
        // A probability below FLT_MIN counts as 0, so the experts at gaps of 90, 95 and 100 tie and go by lower id, while the one at 87 stays above FLT_MIN and keeps its place.
        const std::vector<float> scores = {0.0f, -100.0f, -95.0f, -90.0f, -200.0f, -87.0f, -200.0f, -200.0f};
        std::vector<float> ids_w(k), w(k);
        const auto sb = cpu.adopt(scores.data(), scores.size() * sizeof(float));
        const auto ib = cpu.adopt(ids_w.data(), ids_w.size() * sizeof(float)), wb = cpu.adopt(w.data(), w.size() * sizeof(float));
        cpu.route_experts({sb.get(), 0}, 1, n_expert, k, backend::RouteRule::softmax(true), {ib.get(), 0}, {wb.get(), 0});
        std::vector<uint32_t> ids(k);
        std::vector<float> got(k);
        cpu.read(*ib, 0, ids.data(), ids.size() * sizeof(uint32_t));
        cpu.read(*wb, 0, got.data(), got.size() * sizeof(float));
        const std::vector<uint32_t> want_ids = {0, 5, 1, 2};
        for (size_t j = 0; j < k; ++j) require(ids[j] == want_ids[j], "routing ordered probabilities below FLT_MIN by value rather than counting them as 0");
        require(got[0] == 1.0f && got[2] == 0.0f && got[3] == 0.0f && !std::signbit(got[2]) && !std::signbit(got[3]),
                "routing gave a probability below FLT_MIN another weight than 0");
        require(std::fabs(got[1] - std::exp(-87.0f)) <= 1e-4f * std::exp(-87.0f), "routing changed the weight of a probability above FLT_MIN");
        ++checks;
    }
    std::vector<float> wf(n_expert * nout * nin);
    for (float& v : wf) v = next();
    std::vector<uint8_t> w8(n_expert * nout * (nin / 32) * quant::Q8_0_TYPESIZE);
    for (size_t r = 0; r < n_expert * nout; ++r) quant::quantize_row_q8_0(wf.data() + r * nin, w8.data() + r * (nin / 32) * quant::Q8_0_TYPESIZE, nin / 32);
    const auto eb = cpu.adopt(w8.data(), w8.size());
    for (const size_t rows : {size_t(2), size_t(70)}) {
        const size_t entries = rows * k;
        const std::vector<backend::RowRun> prompt{{rows, 512}};
        const backend::RowRuns runs = rows > 2 ? backend::RowRuns{prompt.data(), prompt.size()} : backend::RowRuns{};
        std::vector<float> scores(rows * n_expert), x(rows * nin), x2(entries * nin), y(rows * nout), g(entries * nout, 7.0f), ids_w(entries), w(entries);
        for (float& v : scores) v = next();
        for (size_t r = 0; r < rows; r += 2) scores[r * n_expert] = nan;
        for (float& v : x) v = next();
        for (float& v : x2) v = next();
        for (float& v : y) v = next();
        const std::vector<float> y0 = y;
        const auto sb = cpu.adopt(scores.data(), scores.size() * sizeof(float)), xb = cpu.adopt(x.data(), x.size() * sizeof(float));
        const auto x2b = cpu.adopt(x2.data(), x2.size() * sizeof(float)), yb = cpu.adopt(y.data(), y.size() * sizeof(float));
        const auto gb = cpu.adopt(g.data(), g.size() * sizeof(float));
        const auto ib = cpu.adopt(ids_w.data(), ids_w.size() * sizeof(float)), wb = cpu.adopt(w.data(), w.size() * sizeof(float));
        cpu.route_experts({sb.get(), 0}, rows, n_expert, k, backend::RouteRule::softmax(true), {ib.get(), 0}, {wb.get(), 0});
        const backend::Backend::Routing routing{{ib.get(), 0}, {wb.get(), 0}, k, n_expert};
        cpu.matmul_experts({{{quant::GGML_TYPE_Q8_0, {eb.get(), 0}}, {gb.get(), 0}, nout}}, {xb.get(), 0}, nin, rows, routing, runs);
        cpu.matmul_experts_add({quant::GGML_TYPE_Q8_0, {eb.get(), 0}}, {x2b.get(), 0}, {yb.get(), 0}, nin, nout, rows, routing, runs);
        std::vector<float> gout(entries * nout), yout(rows * nout);
        cpu.read(*gb, 0, gout.data(), gout.size() * sizeof(float));
        cpu.read(*yb, 0, yout.data(), yout.size() * sizeof(float));
        for (size_t r = 0; r < rows; r += 2) {
            for (size_t i = r * k * nout; i < (r + 1) * k * nout; ++i) require(gout[i] == 7.0f, "a routed product wrote the rows of an entry without an expert");
            for (size_t o = 0; o < nout; ++o)
                require(std::memcmp(&yout[r * nout + o], &y0[r * nout + o], sizeof(float)) == 0, "a routed sum added to a row without candidates");
        }
        for (size_t r = 1; r < rows; r += 2)
            for (size_t o = 0; o < nout; ++o) require(std::isfinite(yout[r * nout + o]), "a routed sum beside a row without candidates is not finite");
        ++checks;
    }
    return checks;
}

// Backend::busy_ms on the CPU: copies hold it a positive time below the host's wall time around them, and a submission whose host slept 50 ms before its first op is held for its op alone.
static size_t check_busy(backend::CpuBackend& cpu) {
    const size_t big = (size_t)64 << 20;
    const backend::BufferPtr from = cpu.alloc(big, backend::Memory::device), to = cpu.alloc(big, backend::Memory::device);
    const backend::Ticket before = cpu.submit();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 4; ++i) cpu.copy(*to, 0, *from, 0, big);
    const backend::Ticket ran = cpu.submit();
    const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), held = cpu.busy_ms(before, ran);
    require(held > 0 && held <= wall, "CPU copies were not held a positive time within their wall time");
    require(cpu.busy_ms(ran, before) < 0 && cpu.busy_ms(ran, ran + 1) < 0, "CPU busy_ms answered for tickets out of order or not yet submitted");
    const auto t1 = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    cpu.copy(*to, 0, *from, 0, 4096);
    const backend::Ticket late = cpu.submit();
    const double waited = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count(), late_ms = cpu.busy_ms(ran, late);
    require(waited >= 50 && late_ms >= 0 && late_ms < 10, "a CPU submission's busy time counted the host's 50 ms before its first op");
    return 3;
}

// The CPU's ring of 256 busy times (cpu_backend.hpp, kBusy) read by another thread: no answer from the slot the next submit writes, and a reader's slot rewritten after its read, with no synchronization between them, is no data race.
static size_t check_busy_ring(backend::CpuBackend& cpu) {
    const backend::BufferPtr from = cpu.alloc(4096, backend::Memory::device), to = cpu.alloc(4096, backend::Memory::device);
    for (int i = 0; i < 300; ++i) {
        cpu.copy(*to, 0, *from, 0, 4096);
        cpu.submit();
    }
    const backend::Ticket last = cpu.last_ticket();
    std::atomic<bool> read{false};
    double ms = -1.0;
    std::thread reader([&] {
        ms = cpu.busy_ms(last - 254, last);
        read.store(true, std::memory_order_relaxed);
    });
    while (!read.load(std::memory_order_relaxed)) std::this_thread::yield();
    cpu.submit();
    cpu.submit();
    reader.join();
    require(ms >= 0, "CPU busy_ms refused the oldest kept ticket on a reading thread");
    require(cpu.busy_ms(last - 253, last + 2) < 0, "CPU busy_ms answered from the ring slot the next submit writes");
    require(cpu.busy_ms(last - 252, last + 2) >= 0, "CPU busy_ms refused the oldest ticket its ring keeps");
    require(cpu.busy_ms(last - 254, last + 2) < 0, "CPU busy_ms answered from a ring slot rewritten since");
    return 4;
}

int main() {
    try {
        backend::CpuBackend cpu;
        cpu.set_threads(1);
        const size_t inputs = check_q8_inputs(cpu);
        const size_t classes = check_row_classes(cpu);
        // These checks request F32 for exact float dots; tests/q8_dots.cpp covers quantized activations.
        const size_t gathered = check_gather(cpu);
        const size_t positions = check_row_positions(cpu);
        const size_t scales = check_q8_scales(cpu);
        const size_t reductions = check_prefill_reduction();
        const size_t magnitudes = check_magnitudes(cpu);
        const size_t summed = check_collective();
        const size_t routed = check_route_edges(cpu);
        const size_t float_routed = check_float_routed_prompts(cpu);
        const size_t widened_routed = check_widened_routed_decode(cpu);
        const size_t busy = check_busy(cpu) + check_busy_ring(cpu);
        const size_t plan_edges = check_kernel_plan();
        const moe::Matrix matrix = [](uint32_t type, size_t nin, size_t rows, uint32_t seed) {
            (void)seed;
            const Matrix m(type, rows, nin, 1);
            return std::vector<uint8_t>(m.data(), m.data() + m.bytes());
        };
        const size_t steps = check_moe_step(cpu, matrix), step_classes = moe::check_row_classes(cpu, matrix);
        const size_t decode_steps = check_moe_decode_step(matrix);
        const size_t from_file = check_experts_from_file(matrix), windows = check_expert_windows_from_file();
        size_t values = 0, cases = 0;
        for (int threads : {1, 2, 6}) {
            cpu.set_threads(threads);
            cpu.matmul_group({}, {}, 0, 1, {}, backend::Dtype::f32);
            for (size_t rows : {size_t(7), size_t(47), size_t(48), size_t(65)}) {
                for (size_t batch : {size_t(0), size_t(1), size_t(2), size_t(3), size_t(4)}) {
                    for (uint32_t type : {quant::GGML_TYPE_F32, quant::GGML_TYPE_Q8_0,
                            quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_Q4_K,
                            quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K}) {
                        values += check(cpu, {type, type, type}, type == quant::GGML_TYPE_F32 ? 37 : 256,
                                        rows, batch);
                        ++cases;
                    }
                    values += check(cpu, {quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_F32, quant::GGML_TYPE_Q4_K},
                                    256, rows, batch);
                    ++cases;
                    values += check(cpu, {quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_Q4_K},
                                    256, rows, batch);
                    ++cases;
                }
            }
        }
        // An unknown quant type must be rejected, with real storage behind the projection so the type is what fails.
        std::vector<uint8_t> scratch(65 * 256, 0);
        const auto storage = cpu.adopt(scratch.data(), scratch.size());
        std::vector<float> sink(67, 0.0f);
        bool rejected = false;
        try {
            const auto sink_buf = cpu.adopt(sink.data(), sink.size() * sizeof(float));
            cpu.matmul_group({{{9999, {storage.get(), 0}}, {sink_buf.get(), 0}, 65},
                              {{9999, {storage.get(), 0}}, {sink_buf.get(), 0}, 67}},
                             {}, 256, 1, {}, backend::Dtype::f32);
        } catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "invalid quant type was not rejected on caller");
        // A projection without storage is rejected before anything reads it.
        rejected = false;
        try {
            const auto sink2 = cpu.adopt(sink.data(), sink.size() * sizeof(float));
            cpu.matmul_group({{{quant::GGML_TYPE_Q8_0, {}}, {sink2.get(), 0}, 65},
                              {{quant::GGML_TYPE_Q8_0, {}}, {sink2.get(), 0}, 67}},
                             {}, 256, 1, {}, backend::Dtype::f32);
        } catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "projection without storage was accepted");
        std::cout << "grouped projections: " << cases << " cases, " << values
                  << " outputs checked against separate calls and double dots; "
                  << inputs << " Q8 products on original inputs; " << summed << " collective sums in member order; " << routed << " routing edge cases; " << float_routed << " float routed prompt rows and entries; " << widened_routed << " routed decode rows against their double sums or one-column products; " << busy << " busy times; "
                  << steps << " routed step outputs equal to the calls it replaced; " << decode_steps << " CPU routed step outputs equal to the base step's; " << from_file << " routed outputs of experts read from their file and " << windows << " of expert row windows read from it equal to those held in memory; " << step_classes << " pairs of extents of one class with the same bits through the routed step; "
                  << classes << " pairs of extents of one class with the same bits; "
                  << scales << " exact finite Q8 scale/weight cases; "
                  << reductions << " ordered prefill reductions; "
                  << magnitudes << " magnitude-sweep outputs; "
                  << positions << " per-position norm+RoPE outputs; "
                  << gathered << " gathered values; " << plan_edges << " calls at the kernel plan's edges\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
