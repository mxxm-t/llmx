#pragma once
// The routed step (Backend::moe_step) in tests: a CPU backend counting the steps a model takes, a step's weights, inputs and outputs, run through a backend's op or its base sequence, and a device cache's need from reply rows.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <typeinfo>
#include <vector>
#include "backends/backend.hpp"
#include "backends/cpu/cpu_backend.hpp"
#include "backends/expert_tier.hpp"
#include "format/file_reader.hpp"
#include "format/read_queue.hpp"
#include "quant/quant.hpp"
#include "row_classes.hpp"

namespace moe {

// A CPU backend counting routed steps and the routed ops a model calls outside one, which every routed layer leaves to its step.
struct CountingCpu : backend::CpuBackend {
    size_t steps = 0, outside = 0;
    bool inside = false;
    CountingCpu() { set_threads(1); }
    void moe_step(const backend::MoeStep& m, backend::Slice h, backend::Slice y, size_t nin, size_t rows, backend::RowRuns runs = {},
                  backend::Dtype dtype = backend::Dtype::f16) override {
        ++steps;
        inside = true;
        try {
            backend::CpuBackend::moe_step(m, h, y, nin, rows, runs, dtype);
        } catch (...) {
            inside = false;
            throw;
        }
        inside = false;
    }
    void route_experts(backend::CSlice scores, size_t rows, size_t n_expert, size_t k, const backend::RouteRule& rule, backend::Slice ids, backend::Slice weights) override {
        outside += inside ? 0 : 1;
        backend::CpuBackend::route_experts(scores, rows, n_expert, k, rule, ids, weights);
    }
    void matmul_experts(std::initializer_list<backend::Projection> projections, backend::CSlice x, size_t nin, size_t rows, const Routing& routing,
                        backend::RowRuns runs = {}, backend::Dtype dtype = backend::Dtype::f16) override {
        outside += inside ? 0 : 1;
        backend::CpuBackend::matmul_experts(projections, x, nin, rows, routing, runs, dtype);
    }
    void matmul_experts_add(backend::WeightView weight, backend::CSlice x, backend::Slice y, size_t nin, size_t nout, size_t rows,
                            const Routing& routing, backend::RowRuns runs = {}, backend::Dtype dtype = backend::Dtype::f16, const backend::Buffer* from = nullptr) override {
        outside += inside ? 0 : 1;
        backend::CpuBackend::matmul_experts_add(weight, x, y, nin, nout, rows, routing, runs, dtype, from);
    }
};

// A routed layer's types: the experts' gate and up, their down, and the shared expert's gate and up and down, sh_gate 0 for a layer without one.
struct Types { uint32_t gate, down, sh_gate, sh_down; };
// The routed layers of Qwen3.8-Flash-Next UD-Q4_K_XL, Qwen3.6-35B-A3B Q4_K_M and Qwen3-30B-A3B Q8_0, the combinations a device may fuse.
const Types kFlash{quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q8_0};
const Types k35b{quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q6_K};
const Types k30b{quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q8_0, 0, 0};

// A step's widths: the residual E, experts, picks a token, an expert's hidden rows (the shared expert's too), and whether y starts from a zero row.
// Then its SwiGLU limit, the router's type, the shared expert's row gate type, whether it has one, the routing's score (sqrt_softplus as DeepSeek's and sigmoid as MiniMax's, each with a bias and its scale), and the GLU's form.
struct Shape {
    size_t E, n_expert, k, ff;
    Types t;
    bool zero;
    float limit = 0.0f;
    uint32_t router = quant::GGML_TYPE_F32, row_gate = quant::GGML_TYPE_F32;
    bool gated = true;
    backend::RouteRule::Score score = backend::RouteRule::Score::softmax;
    backend::GluForm form = backend::GluForm::silu;
};

using Matrix = std::function<std::vector<uint8_t>(uint32_t type, size_t nin, size_t rows, uint32_t seed)>;

// A copy of host data in the backend's own storage, since the CPU adopts memory in place.
inline backend::BufferPtr copy_in(backend::Backend& b, const void* data, size_t bytes) {
    backend::BufferPtr buf = b.alloc(bytes, backend::Memory::device);
    b.write(*buf, 0, data, bytes);
    return buf;
}

struct Weights {
    Shape s;
    backend::BufferPtr router, gate, up, down, sh_gate, sh_up, sh_down, row_gate, zero, bias;
};

inline Weights weights(backend::Backend& b, const Shape& s, const Matrix& matrix, uint32_t seed) {
    auto put = [&](uint32_t type, size_t nin, size_t rows, uint32_t salt) {
        const std::vector<uint8_t> w = matrix(type, nin, rows, seed * 16 + salt);
        return copy_in(b, w.data(), w.size());
    };
    Weights w{s, put(s.router, s.E, s.n_expert, 1), put(s.t.gate, s.E, s.n_expert * s.ff, 2), put(s.t.gate, s.E, s.n_expert * s.ff, 3),
              put(s.t.down, s.ff, s.n_expert * s.E, 4), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    if (s.t.sh_gate) {
        w.sh_gate = put(s.t.sh_gate, s.E, s.ff, 5);
        w.sh_up = put(s.t.sh_gate, s.E, s.ff, 6);
        w.sh_down = put(s.t.sh_down, s.ff, s.E, 7);
        if (s.gated) w.row_gate = put(s.row_gate, s.E, 1, 8);
    }
    const std::vector<float> zeros(s.E, 0.0f);
    w.zero = copy_in(b, zeros.data(), zeros.size() * sizeof(float));
    std::vector<float> bias(s.n_expert);
    for (size_t e = 0; e < s.n_expert; ++e) bias[e] = 0.125f * float(int(e % 5) - 2);
    if (s.score != backend::RouteRule::Score::softmax) w.bias = copy_in(b, bias.data(), bias.size() * sizeof(float));
    return w;
}

// Rows of h, row i by i mod 6: random, zero, scaled by 1000 so later picks' weights underflow to 0, by 1e-30 and by 1e-20, whose products are subnormal, and one NaN value, which routes nowhere.
inline std::vector<float> inputs(size_t rows, size_t E, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> h(rows * E);
    for (size_t r = 0; r < rows; ++r)
        for (size_t i = 0; i < E; ++i) {
            const float v = d(rng);
            const size_t kind = r % 6;
            h[r * E + i] = kind == 1 ? 0.0f : kind == 2 ? v * 1000.0f : kind == 3 ? v * 1e-30f : kind == 4 ? v * 1e-20f : v;
        }
    for (size_t r = 5; r < rows; r += 6) h[r * E] = std::numeric_limits<float>::quiet_NaN();
    return h;
}

// The residual a step joins, with some values -0 so a sum's sign of zero shows.
inline std::vector<float> residual(size_t rows, size_t E, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> y(rows * E);
    for (size_t i = 0; i < y.size(); ++i) y[i] = i % 7 == 3 ? -0.0f : d(rng);
    return y;
}

struct Out {
    std::vector<float> y, scores, weights, g, u, act, row_gate;
    std::vector<uint32_t> ids;
};

// How a step runs: the backend's op, the base op's sequence, the calls the routed layers made before the op, written out, or the op with the shared expert's outputs a row of gap after the routed ones.
enum class How { op, base, calls, apart };

// One step over `rows` rows of h, every output buffer starting as the same NaN pattern, so rows left unwritten compare too.
inline Out run(backend::Backend& b, const Weights& w, const std::vector<float>& h, const std::vector<float>& y0, size_t rows,
               const std::vector<backend::RowRun>& runs, backend::Dtype dtype, How how) {
    const Shape& s = w.s;
    const bool shared = s.t.sh_gate != 0;
    const size_t gap = how == How::apart ? rows * s.ff : 0, slot = rows * (s.k * s.ff + (shared ? s.ff : 0)) + gap;
    auto poisoned = [&](size_t n) {
        const std::vector<uint32_t> bits(n, 0x7fc0beefu);
        return copy_in(b, bits.data(), n * sizeof(float));
    };
    const backend::BufferPtr hb = copy_in(b, h.data(), rows * s.E * sizeof(float)), yb = copy_in(b, y0.data(), rows * s.E * sizeof(float));
    const backend::BufferPtr scores = poisoned(rows * s.n_expert), ids = poisoned(rows * s.k), wts = poisoned(rows * s.k), sg = poisoned(rows);
    const backend::BufferPtr g = poisoned(slot), u = poisoned(slot), act = poisoned(slot);
    const size_t routed = rows * s.k * s.ff, after = routed + gap;
    std::vector<backend::RowRun> scratch;
    const backend::MoeShared sh{{{s.t.sh_gate, {w.sh_gate.get(), 0}}, {g.get(), after}, s.ff},
                                {{s.t.sh_gate, {w.sh_up.get(), 0}}, {u.get(), after}, s.ff},
                                {s.t.sh_down, {w.sh_down.get(), 0}}, {act.get(), after},
                                {{s.row_gate, {w.row_gate.get(), 0}}, {sg.get(), 0}, 1}, {s.limit, s.form}};
    const backend::RouteRule rule = s.score == backend::RouteRule::Score::sqrt_softplus ? backend::RouteRule::sqrt_softplus({w.bias.get(), 0}, 1.5f, true)
                                    : s.score == backend::RouteRule::Score::sigmoid       ? backend::RouteRule::sigmoid({w.bias.get(), 0}, 2.0f, true)
                                                                                          : backend::RouteRule::softmax(true);
    const backend::MoeStep m{{{s.router, {w.router.get(), 0}}, {scores.get(), 0}, s.n_expert}, s.k, rule,
                             {ids.get(), 0}, {wts.get(), 0}, {{s.t.gate, {w.gate.get(), 0}}, {g.get(), 0}, s.ff},
                             {{s.t.gate, {w.up.get(), 0}}, {u.get(), 0}, s.ff}, {s.t.down, {w.down.get(), 0}},
                             {act.get(), 0}, shared ? &sh : nullptr, s.zero ? w.zero.get() : nullptr, &scratch, {s.limit, s.form}};
    const backend::RowRuns rr{runs.data(), runs.size()};
    if (how == How::base) b.Backend::moe_step(m, {hb.get(), 0}, {yb.get(), 0}, s.E, rows, rr, dtype);
    else if (how == How::op || how == How::apart) b.moe_step(m, {hb.get(), 0}, {yb.get(), 0}, s.E, rows, rr, dtype);
    else {
        // Today's calls of the three architectures written out, as they ran before the op existed: the residual cleared, the router in F32, the routing, the experts' SwiGLU and weighted down, then the shared expert's gate, SwiGLU, scale and down.
        const backend::CSlice h0{hb.get(), 0};
        const backend::Slice y{yb.get(), 0};
        if (m.zero) {
            b.copy(*yb, 0, *m.zero, 0, s.E * sizeof(float));
            for (size_t done = 1; done < rows;) {
                const size_t count = std::min(done, rows - done);
                b.copy(*yb, done * s.E * sizeof(float), *yb, 0, count * s.E * sizeof(float));
                done += count;
            }
        }
        b.matmul(m.router.weight, h0, m.router.out, s.E, s.n_expert, rows, rr, backend::Dtype::f32);
        b.route_experts(m.router.out, rows, s.n_expert, s.k, rule, m.ids, m.weights);
        const backend::Backend::Routing routing{m.ids, m.weights, s.k, s.n_expert};
        b.matmul_experts({m.gate, m.up}, h0, s.E, rows, routing, rr, dtype);
        b.silu_mul(m.act, m.gate.out, m.up.out, routed, {s.limit, s.form});
        b.matmul_experts_add(m.down, m.act, y, s.ff, s.E, rows, routing, rr, dtype);
        if (shared) {
            if (w.row_gate) b.matmul(sh.row_gate.weight, h0, sh.row_gate.out, s.E, 1, rows, rr, dtype);
            b.matmul_group({sh.gate, sh.up}, h0, s.E, rows, rr, dtype);
            b.silu_mul(sh.act, sh.gate.out, sh.up.out, rows * s.ff, {s.limit, s.form}, rr);
            if (w.row_gate) b.sigmoid_mul(sh.act, sh.act, sh.row_gate.out, rows, s.ff, 1, 1, 0, rr);
            b.matmul_add(sh.down, sh.act, y, s.ff, s.E, rows, rr, dtype);
        }
    }
    Out o;
    auto read = [&](const backend::BufferPtr& buf, size_t n) {
        std::vector<float> v(n);
        b.read(*buf, 0, v.data(), n * sizeof(float));
        return v;
    };
    o.y = read(yb, rows * s.E);
    o.scores = read(scores, rows * s.n_expert);
    o.weights = read(wts, rows * s.k);
    o.g = read(g, slot);
    o.u = read(u, slot);
    o.act = read(act, slot);
    o.row_gate = read(sg, rows);
    o.ids.resize(rows * s.k);
    b.read(*ids, 0, o.ids.data(), o.ids.size() * sizeof(uint32_t));
    // An entry of kNoExpert has no activation that any step reads, so its values go back to the poison: the base's GLU of the poison may flip its NaN's sign.
    const uint32_t poison = 0x7fc0beefu;
    for (size_t e = 0; e < o.ids.size(); ++e)
        if (o.ids[e] == backend::Backend::kNoExpert)
            for (size_t i = 0; i < s.ff; ++i) std::memcpy(&o.act[e * s.ff + i], &poison, sizeof(poison));
    return o;
}

// The decode runs of `rows` generated tokens, one run of extent 1 each.
inline std::vector<backend::RowRun> decode_runs(size_t rows) {
    std::vector<backend::RowRun> runs;
    for (size_t i = 0; i < rows; ++i) runs.push_back({i + 1, 1});
    return runs;
}

// Whether two steps' outputs are the same bits, naming the first that differs in `what`; returns the values compared.
inline size_t same(const Out& a, const Out& b, std::string& what) {
    auto eq = [&](const void* x, const void* y, size_t bytes, const char* name) {
        if (std::memcmp(x, y, bytes) == 0) return true;
        what = name;
        return false;
    };
    if (!eq(a.y.data(), b.y.data(), a.y.size() * 4, "y") || !eq(a.scores.data(), b.scores.data(), a.scores.size() * 4, "scores") ||
        !eq(a.ids.data(), b.ids.data(), a.ids.size() * 4, "ids") || !eq(a.weights.data(), b.weights.data(), a.weights.size() * 4, "weights") ||
        !eq(a.g.data(), b.g.data(), a.g.size() * 4, "gate rows") || !eq(a.u.data(), b.u.data(), a.u.size() * 4, "up rows") ||
        !eq(a.act.data(), b.act.data(), a.act.size() * 4, "activations") || !eq(a.row_gate.data(), b.row_gate.data(), a.row_gate.size() * 4, "row gates"))
        return 0;
    return a.y.size() + a.scores.size() + a.ids.size() + a.weights.size() + a.g.size() + a.u.size() + a.act.size() + a.row_gate.size();
}

// Every pair of extents one class holds gives the same bits through the routed step, four rows each, every type combination, f16 and int8 where the backend runs it: a generated token's step is fused where the device fuses it.
inline size_t check_row_classes(backend::Backend& b, const Matrix& matrix) {
    const Shape shapes[] = {{256, 64, 2, 64, kFlash, true}, {256, 64, 2, 256, k35b, false}, {256, 64, 2, 64, k30b, false}};
    std::vector<backend::Dtype> dtypes = {backend::Dtype::f16};
    const std::vector<backend::Dtype> native = b.native_dtypes();
    if (std::find(native.begin(), native.end(), backend::Dtype::int8) != native.end()) dtypes.push_back(backend::Dtype::int8);
    const size_t rows = 4;
    size_t pairs = 0;
    for (const Shape& s : shapes) {
        const Weights w = weights(b, s, matrix, 61);
        const std::vector<float> h = inputs(rows, s.E, 62), y0 = residual(rows, s.E, 63);
        for (backend::Dtype dtype : dtypes) {
            std::vector<std::vector<float>> out;
            for (size_t e : row_classes::kExtents) {
                const std::vector<backend::RowRun> runs = {{rows, e}};
                const Out o = run(b, w, h, y0, rows, runs, dtype, How::op);
                std::vector<float> v = o.y;
                v.insert(v.end(), o.weights.begin(), o.weights.end());
                v.insert(v.end(), o.act.begin(), o.act.end());
                out.push_back(v);
            }
            pairs += row_classes::same_within_classes(b, out, std::string(backend::dtype_name(dtype)) + " a routed step");
        }
    }
    return pairs;
}

// A cached step of a layer whose slots lie scattered on both sides of gpu_shape::kGroupExperts in a pool, open or closed too (Backend::expert_lend), gives the bits of a pool of its own and of every expert on the device.
// `kernels` gives the names of the matrix kernels that ran since its last call.
inline size_t check_pool_steps(backend::Backend& g, const Matrix& matrix, const std::function<std::set<std::string>()>& kernels, const std::function<void(bool, const std::string&)>& require) {
    if (!g.caches_experts()) return 0;
    const size_t nin = 512, ff = 128, ne = 32, k = 4, most = 128, view = 12, pool = 1100, open = 28;
    // Ascending, as a view's list is.
    const uint32_t scattered[view] = {0, 7, 500, 1000, 1022, 1023, 1024, 1025, 1040, 1077, 1098, 1099};
    std::vector<backend::Dtype> dtypes = {backend::Dtype::f16};
    const std::vector<backend::Dtype> native = g.native_dtypes();
    if (std::find(native.begin(), native.end(), backend::Dtype::int8) != native.end()) dtypes.push_back(backend::Dtype::int8);
    const std::vector<float> h = inputs(most, nin, 191);
    // Router rows of one scale, so that a prompt's rows pick every expert.
    std::vector<float> scores_w(ne * nin);
    std::mt19937 rng(192);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    for (float& v : scores_w) v = uniform(rng);
    auto hb = g.adopt(h.data(), h.size() * 4), rb = g.adopt(scores_w.data(), scores_w.size() * 4);
    // The held prompt's rows are others, so that an entry a later step loses does not keep the right values from it.
    const std::vector<float> before = inputs(most, nin, 196);
    auto pb = g.adopt(before.data(), before.size() * 4);
    size_t values = 0;
    enum Home { device, own, shared, lent, closed };
    for (const uint32_t type : {quant::GGML_TYPE_MXFP4, quant::GGML_TYPE_Q8_0}) {
        const size_t stride[3] = {quant::row_bytes(type, nin, ff), quant::row_bytes(type, nin, ff), quant::row_bytes(type, ff, nin)};
        const std::vector<uint8_t> host[3] = {matrix(type, nin, ne * ff, 193), matrix(type, nin, ne * ff, 194), matrix(type, ff, ne * nin, 195)};
        for (const backend::Dtype dtype : dtypes)
            // Reply rows alone, one, few and enough to group, then a prompt.
            for (const backend::RowRun run : {backend::RowRun{1, 1}, backend::RowRun{3, 1}, backend::RowRun{16, 1}, backend::RowRun{most, most}}) {
                const size_t rows = run.end;
                std::vector<float> want;
                std::set<std::string> ran[5];
                for (const Home home : {device, own, shared, lent, closed}) {
                    if (home == lent && run.extent == 1) continue;   // reply rows run no open layer
                    const size_t slots_n = home == device ? ne : home == own ? view : pool;
                    const size_t held = home == closed ? most : rows;   // a closed layer ran a prompt while it was open
                    backend::BufferPtr at[3], scores = g.alloc(held * ne * 4), ids = g.alloc(held * k * 4), weights = g.alloc(held * k * 4), gate = g.alloc(held * k * ff * 4), up = g.alloc(held * k * ff * 4),
                                      act = g.alloc(held * k * ff * 4), y = g.alloc(held * nin * 4);
                    backend::ExpertSlots slots;
                    slots.slots = slots_n, slots.view = view, slots.n_expert = ne, slots.tag = 1, slots.pool_at = backend::ExpertSlots::layer_words(ne);
                    for (int i = 0; i < 3; ++i) {
                        at[i] = g.alloc(slots_n * stride[i]);
                        if (home == device) g.write(*at[i], 0, host[i].data(), host[i].size());
                        slots.stack[i] = {at[i].get(), host[i].data(), stride[i]};
                    }
                    // The pool holds another layer's state first.
                    std::vector<uint32_t> empty = slots.fresh();
                    if (home >= shared) std::copy(scattered, scattered + view, empty.begin() + slots.list_at());
                    const size_t first = slots.pool_at;
                    empty.insert(empty.begin(), first, 0);
                    const backend::BufferPtr state = g.alloc(empty.size() * 4);
                    g.write(*state, 0, empty.data(), empty.size() * 4);
                    slots.state = {state.get(), first}, slots.state_owner = state;
                    backend::ExpertLend lend;
                    if (home >= lent) {
                        for (uint32_t s = 5; lend.slots.size() < open - view; s += 67) lend.slots.push_back(s);
                        std::vector<uint32_t> list(scattered, scattered + view);
                        list.insert(list.end(), lend.slots.begin(), lend.slots.end());
                        std::sort(list.begin(), list.end());
                        lend.lists.push_back({slots.tag, list});
                        slots.view = open;
                        g.expert_lend(slots, lend);
                    }
                    std::vector<backend::RowRun> scratch;
                    const std::vector<float> zero(held * nin, 0.0f);
                    g.write(*y, 0, zero.data(), zero.size() * 4);
                    const backend::MoeStep m{backend::Projection{{quant::GGML_TYPE_F32, {rb.get(), 0}}, {scores.get(), 0}, ne}, k, backend::RouteRule::softmax(true), {ids.get(), 0}, {weights.get(), 0},
                                             backend::Projection{{type, {at[0].get(), 0}}, {gate.get(), 0}, ff}, backend::Projection{{type, {at[1].get(), 0}}, {up.get(), 0}, ff}, {type, {at[2].get(), 0}},
                                             {act.get(), 0}, nullptr, nullptr, &scratch, {}, nullptr, home == device ? nullptr : &slots};
                    if (home == closed) {
                        // The held prompt's last step, then its close as Model::lend_layer records it: the list is short again and the experts in the slots given back stay in the layer's map.
                        const backend::RowRun prompt{most, most};
                        g.moe_step(m, {pb.get(), 0}, {y.get(), 0}, nin, most, {&prompt, 1}, dtype);
                        lend.lists[0].slots.assign(scattered, scattered + view);
                        lend.need.words.assign(ne, 0);
                        slots.view = view;
                        g.expert_lend(slots, lend);
                        g.write(*y, 0, zero.data(), zero.size() * 4);   // a step adds to y
                        std::vector<uint32_t> map(ne);
                        g.read(*state, (first + 1) * 4, map.data(), map.size() * 4);
                        require(size_t(ne - std::count(map.begin(), map.end(), 0u)) > view, "a closed layer keeps more experts on the card than its list has slots");
                    }
                    (void)kernels();
                    g.moe_step(m, {hb.get(), 0}, {y.get(), 0}, nin, rows, {&run, 1}, dtype);
                    std::vector<float> got(rows * nin);
                    std::vector<uint32_t> picks(rows * k);
                    g.read(*y, 0, got.data(), got.size() * 4);
                    g.read(*ids, 0, picks.data(), picks.size() * 4);
                    ran[home] = kernels();
                    const std::string what = std::string(quant::storage_type(type)->name) + " " + backend::dtype_name(dtype) + ", " + std::to_string(rows) + (run.extent > 1 ? " prompt" : " reply") + " rows" +
                                             (home == device ? ", every expert on the device" : home == own ? ", a pool of the layer's own" : ", a pool of " + std::to_string(pool) + " slots" + (home == lent ? ", the layer open" : home == closed ? ", the layer closed after a prompt" : ""));
                    if (home == device) {
                        want = got;
                        if (rows == most) require(std::set<uint32_t>(picks.begin(), picks.end()).size() > view, what + ": the rows pick more experts than the view holds, so a round reuses slots");
                    } else {
                        require(std::memcmp(got.data(), want.data(), got.size() * 4) == 0, what + ": the bits of the step with every expert on the device");
                        values += got.size();
                    }
                    require(!ran[home].empty(), what + ": the matrix kernels that ran are named");
                    const auto same_kernels = [&](Home other) {
                        std::string names;
                        for (const std::string& name : ran[home]) names += " " + name;
                        names += ", there";
                        for (const std::string& name : ran[other]) names += " " + name;
                        require(ran[home] == ran[other], what + ": runs" + names);
                    };
                    if (home == shared) same_kernels(own);
                    // A prompt's rounds may take tiles of another width than one call over every expert, but tiles.
                    const auto tiles = [&](Home at) { return std::any_of(ran[at].begin(), ran[at].end(), [](const std::string& name) { return name.find("tile") != std::string::npos; }); };
                    if (home != shared && home != device && run.extent > 1) require(tiles(home) && tiles(device), what + ": a prompt runs no tile kernel");
                    g.sync();
                }
            }
    }
    return values;
}

// One pool's entries grouped from the same ids for 20 experts, again for them, then for 12: a kept grouping serves the call whose table it is and no other, by the launches `groupings` counts since its last call and by the bits.
// Every output is made first and read last, since a backend may forget its grouping when it makes a buffer.
inline void check_group_views(backend::Backend& g, const Matrix& matrix, const std::function<size_t()>& groupings, const std::function<void(bool, const std::string&)>& require) {
    const size_t nin = 512, nout = 64, slots = 1100, rows = 128, experts = 8;
    const uint32_t type = quant::GGML_TYPE_Q8_0, held[experts] = {1099, 3, 1024, 1023, 7, 1050, 500, 1000};
    std::vector<uint32_t> own(rows), ids(rows);
    for (size_t r = 0; r < rows; ++r) own[r] = uint32_t(r * 5 % experts), ids[r] = held[own[r]];
    const std::vector<uint8_t> w = matrix(type, nin, slots * nout, 197);
    const std::vector<float> x = inputs(rows, nin, 198);
    const auto wb = g.adopt(w.data(), w.size()), xb = g.adopt(x.data(), x.size() * 4), ib = g.adopt(ids.data(), rows * 4), ob = g.adopt(own.data(), rows * 4), ib2 = g.adopt(ids.data(), rows * 4), ob2 = g.adopt(own.data(), rows * 4);
    backend::BufferPtr out[4];
    for (auto& y : out) y = g.alloc(rows * nout * 4);
    const auto call = [&](size_t n, const backend::BufferPtr& i, const backend::BufferPtr& o, size_t of) {
        const backend::RowRun run{rows, 16384};
        g.matmul_experts({{{type, {wb.get(), 0}}, {out[n].get(), 0}, nout}}, {xb.get(), 0}, nin, rows, {{i.get(), 0}, {}, 1, slots, {o.get(), 0}, of, experts}, {&run, 1}, backend::Dtype::f16);
        return groupings();
    };
    // The first call, from ids of its own, sizes the backend's scratch.
    call(0, ib2, ob2, 12);
    const size_t wide = call(1, ib, ob, 20), again = call(2, ib, ob, 20), narrow = call(3, ib, ob, 12);
    require(wide == 1 && again == 0 && narrow == 1, "entries grouped for 20, 20 and 12 experts launch " + std::to_string(wide) + ", " + std::to_string(again) + " and " + std::to_string(narrow) + " groupings, not 1, 0 and 1");
    std::vector<float> got[4];
    for (size_t n = 0; n < 4; ++n) got[n].resize(rows * nout), g.read(*out[n], 0, got[n].data(), rows * nout * 4);
    for (size_t n = 1; n < 4; ++n) require(std::memcmp(got[n].data(), got[0].data(), rows * nout * 4) == 0, "call " + std::to_string(n) + " over one pool's entries, grouped for " + (n < 3 ? "20" : "12") + " experts, gives other bits than a grouping of its own");
}

// Removes an expert's stack files at its end. Declared before the readers and the queue, which keeps a reader of each path open while it lives (format::ReadQueue), since Windows removes no open file.
struct RemoveStacks {
    const std::filesystem::path (&paths)[3];
    ~RemoveStacks() {
        for (const auto& path : paths) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

// Holds a backend's copies of slots back until the handle goes (vulkan_hold_saves), or gives null where it cannot.
using HoldSaves = std::function<std::shared_ptr<void>()>;

// Need from a step's reply rows under a full host tier (ExpertRing::source, llmx_expert_mark, llmx_expert_wave): prompt steps fill the tier, and later ones, whose waves reuse ring halves the reader wrote, push no expert out.
// With `backs` the device copies the slots its waves give away back into the tier's frames, and `swaps` more steps each give all 8 slots away (docs/TESTS.md).
inline void reply_need(backend::Backend& g, const Matrix& matrix, const std::function<void(bool, const std::string&)>& require, const std::string& who, bool backs, size_t ff = 128, size_t swaps = 0, const HoldSaves& hold = {}) {
    const size_t nin = 512, ne = 64, k = 4, few = 8, rows = 2, frames = 8, cols = 10;
    const uint32_t q8 = quant::GGML_TYPE_Q8_0;
    // Input column c picks the experts of picks[c], a row reading column c alone, so each step names its own pull set.
    const uint32_t picks[cols][4] = {{8, 9, 10, 11}, {12, 13, 14, 15}, {16, 17, 18, 19}, {20, 21, 22, 23}, {24, 25, 26, 27}, {28, 29, 30, 31},
                                     {32, 33, 34, 35}, {35, 36, 37, 38}, {40, 41, 42, 43}, {43, 44, 45, 46}};
    std::vector<float> router(ne * nin, 0.0f), zero(nin, 0.0f), rgw(nin, 0.01f);
    for (size_t c = 0; c < cols; ++c) {
        for (size_t e = 0; e < ne; ++e) router[e * nin + c] = -4.0f;
        for (size_t i = 0; i < 4; ++i) router[picks[c][i] * nin + c] = 4.0f + 0.25f * float(i);
    }
    auto rb = g.adopt(router.data(), router.size() * 4), gb = g.adopt(rgw.data(), nin * 4), zb = g.adopt(zero.data(), nin * 4);
    const size_t stride[3] = {quant::row_bytes(q8, nin, ff), quant::row_bytes(q8, nin, ff), quant::row_bytes(q8, ff, nin)};
    std::vector<uint8_t> host[3];
    std::filesystem::path paths[3];
    const RemoveStacks removed{paths};
    std::unique_ptr<format::FileReader> files[3];
    backend::ExpertSlots slots;
    backend::ExpertSlots::RingCounts counts;
    slots.slots = few;
    slots.n_expert = ne;
    slots.cover = 0.9;
    slots.counts = &counts;
    backend::BufferPtr dst[3];
    for (int i = 0; i < 3; ++i) {
        host[i] = i < 2 ? matrix(q8, nin, ne * ff, 181 + (uint32_t)i) : matrix(q8, ff, ne * nin, 183);
        paths[i] = std::filesystem::temp_directory_path() / ("llmx-" + who + "-reply-need-" + std::to_string(i) + ".bin");
        std::ofstream(paths[i], std::ios::binary).write((const char*)host[i].data(), (std::streamsize)host[i].size());
        files[i] = std::make_unique<format::FileReader>(paths[i].string());
        dst[i] = g.alloc(few * stride[i]);
        slots.stack[i].dst = dst[i].get();
        slots.stack[i].host = host[i].data();
        slots.stack[i].stride = stride[i];
        slots.stack[i].file = files[i].get();
    }
    // The slots start with experts 56 to 63, which no row picks.
    std::vector<uint32_t> words = slots.fresh(), cards(few);
    for (size_t at = 0; at < few; ++at) {
        const uint32_t e = uint32_t(ne - few + at);
        words[1 + e] = (uint32_t)at + 1;
        words[slots.owner_at() + at] = e + 1;
        cards[at] = e;
        for (int i = 0; i < 3; ++i) g.write(*dst[i], at * stride[i], host[i].data() + e * stride[i], stride[i]);
    }
    // The state's counts begin where a tier made late would find them, the last expert's about to wrap.
    std::vector<uint32_t> picked(backend::ExpertSlots::turn_words(ne), 7);
    for (size_t at = picks[9][3]; at < picked.size(); at += ne) picked[at] = 0xffffffffu;
    std::copy(picked.begin(), picked.end(), words.begin() + (std::ptrdiff_t)slots.picks_at());
    backend::BufferPtr table = g.alloc(picked.size() * 4, backend::Memory::host_coherent);
    uint32_t* const heard = (uint32_t*)const_cast<void*>(table->host_ptr());
    std::copy(picked.begin(), picked.end(), heard);
    slots.picks = {table.get(), 0};
    backend::BufferPtr state = g.alloc(words.size() * 4);
    g.write(*state, 0, words.data(), words.size() * 4);
    slots.state = {state.get(), 0};
    slots.state_owner = state;
    const size_t frame = backend::ExpertTier::whole_pages(slots.shape().end);
    format::ReadQueue reads;
    backend::ExpertTier tier(frame, frames, 0, [=] { return std::optional<size_t>(frames * frame); }, reads);
    slots.tier = &tier;
    slots.tier_layer = tier.add_layer(ne, few, slots.shape(), cards, {}, ~size_t(0), {}, k);
    tier.heard_from(slots.tier_layer, heard);
    // The prompts that end here without a reply rank what they picked below what a running request did, on a fresh server as after a reply of 1000 rows that has ended.
    // Without copy back that reply, which pulls nothing, leaves a mean that has not yet seen the new pulls, so the first row after it fills no frame (expert-tier's silent_rows_fade_alike).
    if (backs) {
        backend::ExpertTier::Turn chat;
        tier.start_turn(chat);
        backend::ExpertTier::Rows of[1 + backend::kExpertTurns];
        of[chat.row()].replies = 1000;
        tier.tell(slots.tier_layer, uint64_t(1) << chat.row(), of);
    }
    // The tier's registrar is this device's by the load's call, or one of another kind, whose frames no pull reads in place and no wave copies back into.
    if (backs) g.ready_frames(slots);
    else tier.registrar(typeid(tier), [](void*, size_t) { return std::shared_ptr<void>(); });
    const std::vector<uint8_t> sg = matrix(q8, nin, ff, 186), su = matrix(q8, nin, ff, 187), sd = matrix(q8, ff, nin, 188);
    auto sgb = g.adopt(sg.data(), sg.size()), sub = g.adopt(su.data(), su.size()), sdb = g.adopt(sd.data(), sd.size());
    backend::BufferPtr scores = g.alloc(rows * ne * 4), ids = g.alloc(rows * k * 4), weights = g.alloc(rows * k * 4), gate = g.alloc(rows * k * ff * 4), up = g.alloc(rows * k * ff * 4),
              act = g.alloc(rows * k * ff * 4), sgate = g.alloc(rows * ff * 4), sup = g.alloc(rows * ff * 4), sact = g.alloc(rows * ff * 4), rg = g.alloc(rows * 4), y = g.alloc(rows * nin * 4);
    std::vector<backend::RowRun> scratch;
    backend::MoeShared sh{backend::Projection{{q8, {sgb.get(), 0}}, {sgate.get(), 0}, ff}, backend::Projection{{q8, {sub.get(), 0}}, {sup.get(), 0}, ff}, {q8, {sdb.get(), 0}}, {sact.get(), 0},
                 backend::Projection{{quant::GGML_TYPE_F32, {gb.get(), 0}}, {rg.get(), 0}, 1}};
    backend::MoeStep m{backend::Projection{{quant::GGML_TYPE_F32, {rb.get(), 0}}, {scores.get(), 0}, ne}, k, backend::RouteRule::softmax(true), {ids.get(), 0}, {weights.get(), 0},
              backend::Projection{{q8, {dst[0].get(), 0}}, {gate.get(), 0}, ff}, backend::Projection{{q8, {dst[1].get(), 0}}, {up.get(), 0}, ff}, {q8, {dst[2].get(), 0}}, {act.get(), 0}, &sh, zb.get(), &scratch};
    m.slots = &slots;
    backend::ExpertTier::Counts was = tier.counts();
    // The requests of the last step's rows, one for both of a prompt step's, and those of the step before, which end as the next step starts: what they picked is then needed less than what a running one did.
    backend::ExpertTier::Turn asks[2], before[2];
    // One step of row 0 reading column c0 and row 1 column c1, row `reply` (or none) a reply's; the tier's fills, passes and evictions for its pulls it adds.
    const auto run = [&](size_t c0, size_t c1, int reply, const std::string& what) {
        std::vector<float> h(rows * nin, 0.0f);
        h[c0] = 1.0f, h[nin + c1] = 1.0f;
        auto hb = g.adopt(h.data(), h.size() * 4);
        for (int r = 0; r < 2; ++r) before[r].end(), before[r] = std::move(asks[r]), asks[r] = backend::ExpertTier::Turn();
        for (int r = 0; r < (reply < 0 ? 1 : 2); ++r) tier.start_turn(asks[r]);
        const uint32_t of[2] = {asks[0].row(), reply < 0 ? asks[0].row() : asks[1].row()};
        const backend::RowRun runs[2] = {{1, reply == 0 ? 1u : 9u, reply == 0, 0, false, of[0]}, {2, reply == 1 ? 1u : 9u, reply == 1, 0, false, of[1]}};
        g.moe_step(m, {hb.get(), 0}, {y.get(), 0}, nin, rows, {runs, 2}, backend::Dtype::f16);
        std::vector<float> out(rows * nin);
        g.read(*y, 0, out.data(), out.size() * 4);
        g.sync();
        for (int r = 0; r < 2; ++r)
            for (uint32_t e : picks[r ? c1 : c0]) picked[of[r] * ne + e] += backend::ExpertTier::kPick;
        require(std::equal(picked.begin(), picked.end(), heard), what + ": the host's table does not hold every row's picks");
        const backend::ExpertTier::Counts n = tier.counts();
        const uint64_t d[3] = {n.fills - was.fills, n.passed - was.passed, n.evicted - was.evicted};
        was = n;
        if (!swaps) std::cout << who << ": reply need, " << what << ": " << d[0] << " filled, " << d[1] << " passed, " << d[2] << " evicted\n";
        return std::vector<uint64_t>{d[0], d[1], d[2]};
    };
    const auto holds = [&](const uint32_t (&set)[4]) {
        size_t n = 0;
        for (uint32_t e : set) n += tier.holds(slots.tier_layer, e) != nullptr;
        return n;
    };
    require(run(0, 1, -1, "prompt step 1") == std::vector<uint64_t>{8, 0, 0}, "a prompt step's 8 pulls do not fill the empty tier's 8 frames");
    if (!backs) {
        require(run(2, 3, -1, "prompt step 2") == std::vector<uint64_t>{0, 8, 0}, "a prompt step's pulls push experts out of a full tier");
        require(run(4, 5, -1, "prompt step 3") == std::vector<uint64_t>{0, 8, 0}, "a prompt step whose wave reuses a ring half pushes experts out of a full tier: an old second word read as need");
        require(run(6, 7, 1, "mixed step, prompt row first") == std::vector<uint64_t>{4, 3, 4}, "a mixed step does not fill exactly its reply row's 4 picks, by need, prompt row first");
        require(holds(picks[7]) == 4 && holds({32, 33, 34, 32}) == 0, "the expert a prompt row and a reply row both pick gains no need, or one only a prompt row picks does, prompt row first");
        require(run(8, 9, 0, "mixed step, reply row first") == std::vector<uint64_t>{4, 3, 4}, "a mixed step does not fill exactly its reply row's 4 picks, by need, reply row first");
        require(holds(picks[8]) == 4 && holds({44, 45, 46, 44}) == 0, "the expert a reply row and a prompt row both pick gains no need, or one only a prompt row picks does, reply row first");
    } else {
        // A leaver is offered a registered frame alone, so the steps wait for the 8 registrations the first one asked for.
        for (int i = 0; i < 10000 && tier.counts().pinned < frames; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        require(tier.counts().pinned == frames, "copy back: the device did not register the tier's 8 frames");
        // Every expert the tier holds, each with its file's bytes and none twice, as the experts a frame may hold after a step.
        const auto held = [&](const std::string& what, const std::vector<uint32_t>& sure, const std::vector<uint32_t>& may) {
            size_t n = 0;
            for (uint32_t e = 0; e < ne; ++e) {
                const uint8_t* f = tier.holds(slots.tier_layer, e);
                const bool in = std::find(sure.begin(), sure.end(), e) != sure.end();
                require(f || !in, "copy back, " + what + ": the tier holds no copy of expert " + std::to_string(e) + ", which left a slot last");
                if (!f) continue;
                ++n;
                require(in || std::find(may.begin(), may.end(), e) != may.end(), "copy back, " + what + ": the tier holds expert " + std::to_string(e) + ", needed less than one that left");
                const backend::ExpertShape shape = slots.shape();
                for (int i = 0; i < 3; ++i) require(std::memcmp(f + shape.at[i], host[i].data() + e * stride[i], stride[i]) == 0, "copy back, " + what + ": a frame's bytes are not its expert's");
            }
            require(n == frames, "copy back, " + what + ": the tier holds " + std::to_string(n) + " experts in 8 frames");
        };
        const auto from = [](uint32_t first, uint32_t end) {
            std::vector<uint32_t> v;
            for (; first < end; ++first) v.push_back(first);
            return v;
        };
        // Step 2's leavers are in frames already; from step 3 on each leaver takes the frame of an expert picked longer ago.
        require(run(2, 3, -1, "copy back, prompt step 2") == std::vector<uint64_t>{0, 8, 0}, "copy back: a prompt step whose slots give away experts the tier holds changes the tier");
        held("prompt step 2", from(8, 16), {});
        require(run(4, 5, -1, "copy back, prompt step 3") == std::vector<uint64_t>{0, 8, 8}, "copy back: the 8 experts a prompt step's pulls push off the slots do not take the frames of the 8 picked longer ago");
        held("prompt step 3", from(16, 24), {});
        // A mixed step's 7 pulls push 7 experts off the slots, and each that a request still running picked takes a frame; one that only ended requests picked, below `running`, is needed as little as the frames' and may or may not.
        const auto owners = [&] {
            std::vector<uint32_t> v(few);
            g.read(*state, slots.owner_at() * 4, v.data(), few * 4);
            g.sync();
            return v;
        };
        const auto mixed = [&](size_t c0, size_t c1, int reply, uint32_t running, size_t least, const std::string& what) {
            std::vector<uint32_t> old = owners(), may, left, sure;
            for (uint32_t e = 0; e < ne; ++e)
                if (tier.holds(slots.tier_layer, e)) may.push_back(e);
            const std::vector<uint64_t> did = run(c0, c1, reply, "copy back, " + what);
            const std::vector<uint32_t> now = owners();
            for (uint32_t o : old)
                if (o && std::find(now.begin(), now.end(), o) == now.end()) left.push_back(o - 1);
            for (uint32_t e : left) (e >= running ? sure : may).push_back(e);
            require(left.size() == 7 && sure.size() >= least, "copy back, " + what + ": " + std::to_string(left.size()) + " experts left the slots, not 7, or " + std::to_string(sure.size()) + " of a running request");
            require(did[0] == 0 && did[1] == 7 && did[2] >= sure.size() && did[2] <= 7, "copy back: the experts of running requests that a mixed step's pulls push off the slots do not each take a frame, " + what);
            held(what, sure, may);
        };
        mixed(6, 7, 1, 24, 7, "mixed step, prompt row first");
        mixed(8, 9, 0, 32, 6, "mixed step, reply row first");
        const backend::ExpertTier::Counts n = tier.counts();
        require(n.kept + n.unneeded + n.unregistered + n.ruled + n.busy + n.outranked + n.lost == n.left && n.unregistered == 0 && n.lost == 0 && n.stranded == 0, "copy back: a leaver is not counted once, or one found no registered frame");
        // The same steps behind copies of all 8 slots, eight times over, that outlast the wave's reads, so the device writes the ticket behind them and the pull waits there.
        // A pull that went on early leaves its new experts in those copies.
        const auto behind_copies = [&] {
            constexpr size_t kTimes = 8;
            const backend::ExpertShape shape = slots.shape();
            core::HostPages memory(kTimes * few * frame);
            const std::shared_ptr<void> pin = g.pin_frame(memory.data(), memory.size());
            require(pin != nullptr, "copy back: memory for the copies was not registered");
            std::vector<uint32_t> which(few);
            std::vector<uint8_t*> to(few);
            const std::vector<const backend::ExpertShape*> shapes(few, &shape);
            for (size_t s = 0; s < few; ++s) which[s] = uint32_t(s);
            std::vector<uint8_t> want[3];
            for (int i = 0; i < 3; ++i) want[i].resize(few * stride[i]);
            const uint64_t before = counts.behind_backs, saved = tier.counts().kept;
            uint64_t due = 0;   // steps with a leaver copied back
            // The leavers a wave chose to copy back, counted as it takes its frames, where `kept` waits for their release.
            const auto chosen = [&] {
                const backend::ExpertTier::Counts c = tier.counts();
                return c.left - c.unneeded - c.unregistered - c.ruled - c.busy - c.outranked;
            };
            for (size_t i = 0; i < 24; ++i) {
                for (int s = 0; s < 3; ++s) g.read(*dst[s], 0, want[s].data(), want[s].size());
                std::memset(memory.data(), 0x11, memory.size());
                const backend::Ticket at = g.submit();
                g.wait(at);
                // Where a check or call throws, the copies end before their frames go; the gate, declared later, has opened by then.
                const std::unique_ptr<backend::Backend, void (*)(backend::Backend*)> drained(&g, [](backend::Backend* b) {
                    try {
                        b->wait_expert_slots();
                    } catch (...) {
                    }
                });
                std::shared_ptr<void> gate = hold();
                require(gate != nullptr, "copy back: the copies of the slots cannot be held");
                for (size_t t = 0; t < kTimes; ++t) {
                    for (size_t s = 0; s < few; ++s) to[s] = memory.data() + (t * few + s) * frame;
                    require(g.queue_expert_slots(slots, which.data(), to.data(), shapes.data(), few, at), "copy back: copies of the slots before a step were refused");
                }
                const size_t c = i % 3 * 2;
                const uint64_t was_behind = counts.behind_backs, was_chosen = chosen();
                {
                    // The copies stay held until the wave has queued its word behind them, and 10 ms more, in which a pull that does not wait overwrites slots they have yet to read.
                    std::atomic<bool> over{false}, untouched{false};
                    std::thread opener([&, gate = std::move(gate)]() mutable {
                        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                        while (!over && counts.behind_backs == was_behind && std::chrono::steady_clock::now() < end) std::this_thread::sleep_for(std::chrono::microseconds(50));
                        if (!over) std::this_thread::sleep_for(std::chrono::milliseconds(10));
                        untouched = memory.data()[0] == 0x11 && !std::memcmp(memory.data(), memory.data() + 1, memory.size() - 1);
                        gate.reset();
                    });
                    const std::unique_ptr<std::thread, void (*)(std::thread*)> joined(&opener, [](std::thread* t) { if (t->joinable()) t->join(); });
                    const std::unique_ptr<std::atomic<bool>, void (*)(std::atomic<bool>*)> ended(&over, [](std::atomic<bool>* o) { *o = true; });
                    run(c, c + 1, -1, "copy back, swap " + std::to_string(i + 1) + " behind other copies");
                    over = true;
                    opener.join();
                    require(untouched, "copy back: copies of the slots ran while they were held, swap " + std::to_string(i + 1));
                }
                g.wait_expert_slots();
                const bool waited = counts.behind_backs != was_behind;
                const uint64_t copied = chosen() - was_chosen;
                due += copied != 0;
                require(waited || !copied, "copy back: a pull took slots whose copies back were held, without a word to wait for, swap " + std::to_string(i + 1));
                if (!waited && !copied) continue;   // no leaver took a frame, so the pull had nothing to wait for
                for (size_t t = 0; t < kTimes; ++t)
                    for (size_t s = 0; s < few; ++s)
                        for (int k = 0; k < 3; ++k)
                            require(std::memcmp(memory.data() + (t * few + s) * frame + shape.at[k], want[k].data() + s * stride[k], stride[k]) == 0, "copy back: a pull overwrote slot " + std::to_string(s) + " before its copies had ended, swap " + std::to_string(i + 1));
            }
            held("swaps behind other copies", {}, from(8, 40));
            const uint64_t behind = counts.behind_backs - before;
            std::cout << who << ": " << behind << " of 24 pulls waited on the device for a word behind copies back held until then, " << due << " had some, " << tier.counts().kept - saved << " experts saved by them\n";
            require(behind != 0, "copy back: no pull waited on the device for its copies back");
        };
        // Three sets of 8 in turn. A pull waits as long as the copies of its 8 leavers take; one that misses their word is refused, and the step throws.
        const auto began = std::chrono::steady_clock::now();
        for (size_t i = 0; i < swaps; ++i) {
            const size_t c = i % 3 * 2;
            run(c, c + 1, -1, "copy back, swap " + std::to_string(i + 1));
        }
        if (swaps) {
            held("swaps", {}, from(8, 40));
            const uint64_t kept = tier.counts().kept - n.kept;
            require(kept >= swaps, "copy back: the swaps' pulls waited for " + std::to_string(kept) + " copies alone");
            std::cout << who << ": " << swaps << " pulls saw the word behind " << kept << " copies of " << slots.shape().bytes << " bytes, "
                      << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count() / double(swaps) << " ms a step\n";
            behind_copies();
        }
    }
}

inline void check_reply_need(backend::Backend& g, const Matrix& matrix, const std::function<void(bool, const std::string&)>& require, const std::string& who, bool copies_back = false, const HoldSaves& hold = {}) {
    if (!g.caches_experts()) return;
    reply_need(g, matrix, require, who, false);
    if (!copies_back) return;
    reply_need(g, matrix, require, who, true);
    if (hold) reply_need(g, matrix, require, who, true, 1024, 48, hold);
}

// A read that fails before a pool's second layer has run: the step throws at its next read, and after it each expert either layer maps has its own bytes in its slot and every step the bits of the experts all on the device.
// Both layers start with their load's experts mapped, with and without a host tier, and with a close queued behind the failed read, after which every slot is empty (docs/src/backends-expert_ring.md).
inline void check_pool_fault(backend::Backend& g, const Matrix& matrix, const std::function<void(bool, const std::string&)>& require, const std::string& who) {
    if (!g.caches_experts()) return;
    const size_t nin = 512, ne = 32, k = 4, ff = 128, few = 8, cols = 5, layer = backend::ExpertSlots::layer_words(ne);
    const uint32_t q8 = quant::GGML_TYPE_Q8_0;
    // Input column c picks the experts of picks[c], of which the load gives 0 to 7 a slot; the last column picks some whose slots the ones before may have taken.
    const uint32_t picks[cols][4] = {{8, 9, 10, 11}, {0, 1, 8, 9}, {2, 3, 10, 11}, {4, 5, 12, 13}, {0, 1, 2, 3}};
    std::vector<float> router(ne * nin, 0.0f);
    for (size_t c = 0; c < cols; ++c) {
        for (size_t e = 0; e < ne; ++e) router[e * nin + c] = -4.0f;
        for (size_t i = 0; i < k; ++i) router[picks[c][i] * nin + c] = 4.0f + 0.25f * float(i);
    }
    const auto rb = g.adopt(router.data(), router.size() * 4);
    const size_t stride[3] = {quant::row_bytes(q8, nin, ff), quant::row_bytes(q8, nin, ff), quant::row_bytes(q8, ff, nin)};
    // Each layer's weights are its own; its file holds them all, and the cut file only the experts the load gives slots, so a pull from it fails.
    std::vector<uint8_t> host[2][3];
    std::filesystem::path paths[2][2][3];
    std::unique_ptr<format::FileReader> files[2][2][3];
    backend::BufferPtr whole[2][3];
    const std::string run_id = std::to_string(std::random_device()());   // two backends' runs at once share no file
    for (size_t l = 0; l < 2; ++l)
        for (int i = 0; i < 3; ++i) {
            const uint32_t seed = 201 + uint32_t(3 * l) + uint32_t(i);
            host[l][i] = i < 2 ? matrix(q8, nin, ne * ff, seed) : matrix(q8, ff, ne * nin, seed);
            for (size_t cut = 0; cut < 2; ++cut) {
                paths[l][cut][i] = std::filesystem::temp_directory_path() / ("llmx-" + who + "-pool-fault-" + run_id + "-" + std::to_string(l) + std::to_string(cut) + std::to_string(i) + ".bin");
                std::ofstream(paths[l][cut][i], std::ios::binary).write((const char*)host[l][i].data(), (std::streamsize)((cut ? few : ne) * stride[i]));
                files[l][cut][i] = std::make_unique<format::FileReader>(paths[l][cut][i].string());
            }
            whole[l][i] = g.alloc(host[l][i].size());
            g.write(*whole[l][i], 0, host[l][i].data(), host[l][i].size());
        }
    for (const int arm : {0, 1, 2}) {
        const bool tiered = arm > 0, closes = arm > 1;
        const std::string at = std::string("after a failed read") + (tiered ? " under a host tier" : "") + (closes ? " with a close behind it" : "");
        backend::BufferPtr dst[3];
        for (int i = 0; i < 3; ++i) dst[i] = g.alloc(2 * few * stride[i]);
        backend::ExpertSlots slots[2];
        std::vector<uint32_t> words;
        for (uint32_t l = 0; l < 2; ++l) {
            backend::ExpertSlots& c = slots[l];
            c.slots = 2 * few, c.view = few, c.tag = l, c.pool_at = (2 - l) * layer, c.n_expert = ne;
            for (int i = 0; i < 3; ++i) c.stack[i].dst = dst[i].get(), c.stack[i].host = host[l][i].data(), c.stack[i].stride = stride[i], c.stack[i].file = files[l][l == 0][i].get();
            for (uint32_t e = 0; e < few; ++e) c.dealt.push_back(l * uint32_t(few) + e);
            const std::vector<uint32_t> fresh = c.fresh();
            if (!l) words = fresh;
            std::copy(fresh.begin(), fresh.begin() + (std::ptrdiff_t)layer, words.begin() + (std::ptrdiff_t)(l * layer));
            for (uint32_t e = 0; e < few; ++e) {
                const uint32_t s = fresh[c.list_at() + e];
                words[l * layer + 1 + e] = s + 1, words[2 * layer + s] = l << 16 | (e + 1);
                for (int i = 0; i < 3; ++i) g.write(*dst[i], s * stride[i], host[l][i].data() + e * stride[i], stride[i]);
            }
        }
        const backend::BufferPtr state = g.alloc(words.size() * 4);
        g.write(*state, 0, words.data(), words.size() * 4);
        const size_t frame = backend::ExpertTier::whole_pages(slots[0].shape().end);
        format::ReadQueue reads;
        backend::ExpertTier tier(frame, few, 0, [=] { return std::optional<size_t>(few * frame); }, reads);
        std::vector<uint32_t> cards(few);
        for (uint32_t e = 0; e < few; ++e) cards[e] = e;
        for (uint32_t l = 0; l < 2; ++l) {
            slots[l].state = {state.get(), l * layer}, slots[l].state_owner = state;
            if (tiered) slots[l].tier = &tier, slots[l].tier_layer = tier.add_layer(ne, few, slots[l].shape(), cards, {}, 0, slots[l].dealt);
        }
        // One generated row of layer l reading column c, from its slots or from the experts all on the device.
        const auto run = [&](size_t l, size_t c, bool cached, const std::function<void()>& behind = {}) {
            const backend::BufferPtr* w = cached ? dst : whole[l];
            backend::BufferPtr scores = g.alloc(ne * 4), ids = g.alloc(k * 4), weights = g.alloc(k * 4), gate = g.alloc(k * ff * 4), up = g.alloc(k * ff * 4), act = g.alloc(k * ff * 4), y = g.alloc(nin * 4);
            std::vector<float> h(nin, 0.0f), out(nin, 0.0f);
            h[c] = 1.0f;
            const auto hb = g.adopt(h.data(), h.size() * 4);
            g.write(*y, 0, out.data(), out.size() * 4);
            std::vector<backend::RowRun> scratch;
            const backend::MoeStep m{backend::Projection{{quant::GGML_TYPE_F32, {rb.get(), 0}}, {scores.get(), 0}, ne}, k, backend::RouteRule::softmax(true), {ids.get(), 0}, {weights.get(), 0},
                                     backend::Projection{{q8, {w[0].get(), 0}}, {gate.get(), 0}, ff}, backend::Projection{{q8, {w[1].get(), 0}}, {up.get(), 0}, ff}, {q8, {w[2].get(), 0}},
                                     {act.get(), 0}, nullptr, nullptr, &scratch, {}, nullptr, cached ? &slots[l] : nullptr};
            const backend::RowRun one{1, 1, true};
            g.moe_step(m, {hb.get(), 0}, {y.get(), 0}, nin, 1, {&one, 1}, backend::Dtype::f16);
            if (behind) behind();
            g.read(*y, 0, out.data(), out.size() * 4);
            g.sync();
            return out;
        };
        // The slots the first layer takes from the second and gives back, as Model::move_slots records either.
        const auto move = [&](bool open) {
            const uint64_t serial = tier.serial(slots[0].tier_layer);
            backend::ExpertLend d;
            for (const auto& m : open ? tier.lend_to(1, slots[0].tier_layer, few / 2, k) : tier.give_back(1, slots[0].tier_layer, false, true)) d.slots.push_back(m.slot);
            require(d.slots.size() == few / 2, "a pool's first layer does not move the slots a check needs");
            for (uint32_t l = 0; l < 2; ++l) d.lists.push_back({l, tier.list(slots[l].tier_layer)}), slots[l].view = d.lists[l].slots.size();
            if (!open) d.need = tier.needs(slots[0].tier_layer), d.serial = serial;
            g.expert_lend(slots[0], d);
        };
        if (closes) move(true);
        std::string fault;
        try {
            run(0, 0, true, closes ? std::function<void()>([&] { move(false); }) : std::function<void()>());
        } catch (const std::exception& e) {
            fault = e.what();
        }
        require(fault.find("found its experts unread") != std::string::npos, "a step whose experts' file is cut short does not throw at its next read");
        if (closes) {
            g.read(*state, 0, words.data(), words.size() * 4);
            for (size_t u = 0; u < 2 * few; ++u) require(words[2 * layer + u] == 0, "slot " + std::to_string(u) + " keeps an owner " + at);
            for (size_t l = 0; l < 2; ++l)
                for (uint32_t e = 0; e < ne; ++e) require(words[l * layer + 1 + e] == 0 && !tier.seated(slots[l].tier_layer, e), "layer " + std::to_string(l) + "'s expert " + std::to_string(e) + " keeps a slot " + at);
        }
        for (int i = 0; i < 3; ++i) slots[0].stack[i].file = files[0][0][i].get();
        const auto step = [&](size_t l, size_t c) {
            const std::string what = "layer " + std::to_string(l) + "'s step on column " + std::to_string(c) + " " + at;
            const std::vector<float> want = run(l, c, false), got = run(l, c, true);
            require(std::memcmp(got.data(), want.data(), got.size() * 4) == 0, what + ": not the bits of the experts all on the device");
            g.read(*state, 0, words.data(), words.size() * 4);
            for (size_t j = 0; j < 2; ++j)
                for (uint32_t e = 0; e < ne; ++e) {
                    const uint32_t s = words[j * layer + 1 + e];
                    if (!s) continue;
                    bool own = s <= 2 * few && words[2 * layer + s - 1] == (uint32_t(j) << 16 | (e + 1));
                    for (int i = 0; i < 3 && own; ++i) {
                        std::vector<uint8_t> bytes(stride[i]);
                        g.read(*dst[i], (s - 1) * stride[i], bytes.data(), stride[i]);
                        own = std::memcmp(bytes.data(), host[j][i].data() + e * stride[i], stride[i]) == 0;
                    }
                    require(own, what + ": layer " + std::to_string(j) + "'s expert " + std::to_string(e) + " is mapped to a slot of another expert");
                }
        };
        for (size_t c = 1; c < cols; ++c) step(1, c);
        step(0, 0), step(0, 1);
    }
    for (auto& of : files)
        for (auto& set : of)
            for (auto& f : set) f.reset();
    for (auto& of : paths)
        for (auto& set : of)
            for (auto& p : set) std::filesystem::remove(p);
}

} // namespace moe
