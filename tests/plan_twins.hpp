#pragma once
// The bit twin of the kernel plan (src/backends/kernel_plan.hpp): every row of the family's bits runs its listed calls (twin_checks.hpp, fast_paths) by default and under the generic switch, and both give the same bits.
// A row counts only where the record (take_kernel_paths) names it and every kernel it launches and the generic arm launches none of them, so a call that missed its kernel and a kernel picked beside the plan both fail here.
#include "attention_tiles.hpp"
#include "backends/backend.hpp"
#include "backends/gpu/gpu_backend.hpp"
#include "backends/kernel_plan.hpp"
#include "backends/kv_storage.hpp"
#include "core/bf16.hpp"
#include "format/weight_scales.hpp"
#include "kernel_record.hpp"
#include "model/kv_cache.hpp"
#include "quant/types.hpp"
#include "row_classes.hpp"
#include "twin_checks.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>
namespace plan_twins {
using backend::Backend;
using backend::BufferPtr;
using backend::CSlice;
using backend::Dtype;
using backend::GateMixItem;
using backend::KVType;
using backend::KVView;
using backend::ModelFormat;
using backend::MoeShared;
using backend::MoeStep;
using backend::Projection;
using backend::RowRun;
using backend::Slice;
using backend::StateShape;
using backend::StateView;
using backend::WeightView;
using gpu_plan::Call;
using gpu_plan::Op;
using twin_checks::read;
using Floats = std::vector<float>;
using Bytes = std::vector<uint8_t>;

// What a backend's test gives beside its backend, whose plan record it reads through take_kernel_paths: the plan's rows, a row's kernel names, the kernels run since last asked, and the device's numbers.
struct Hooks {
    const gpu_plan::Row* (*row)(Op, uint8_t);
    const char* (*kernel)(uint16_t);
    std::map<std::string, size_t> (*launches)(Backend&);
    backend::DeviceCaps caps;
    backend::DeviceProfile& profile;   // the backend's own, which a runner may set for its call and restores
    const std::vector<twin_checks::FastPath>* paths = nullptr;   // the backend's own list where its tables are not backend_core's (twin_checks::fast_paths)
    Dtype decode = Dtype::int8;   // a decode group's and step's dtype: int8 on a GPU, f16 on the CPU, whose decode dots run at f16
};

inline void append(Floats& to, const Floats& v) { to.insert(to.end(), v.begin(), v.end()); }
// A seeded matrix of any type, its 32-bit floats those of row_classes::values.
inline Bytes matrix(uint32_t type, size_t nin, size_t rows, uint32_t seed) {
    if (type == quant::GGML_TYPE_Q8_0) return twin_checks::q8_matrix(nin, rows, seed);
    if (type != quant::GGML_TYPE_F32) return twin_checks::typed_matrix(type, nin, rows, seed);
    const Floats v = row_classes::values(nin * rows, seed);
    Bytes b(v.size() * 4);
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}
inline BufferPtr held(Backend& g, const Bytes& b) {
    BufferPtr p = g.alloc(b.size());
    g.write(*p, 0, b.data(), b.size());
    return p;
}
inline BufferPtr held(Backend& g, const Floats& v) {
    BufferPtr p = g.alloc(v.size() * 4);
    g.write(*p, 0, v.data(), v.size() * 4);
    return p;
}

// One product of a weight of `type`, its rows one run of `extent`, after the repack a load asks for where `mark`.
// Its outputs hold a value no product gives before the call, so an output a kernel leaves unwritten differs from its twin's.
inline Floats product(Backend& g, uint32_t type, size_t nin, size_t nout, size_t rows, size_t extent, Dtype dt, bool mark) {
    const BufferPtr w = held(g, matrix(type, nin, nout, 501)), x = held(g, row_classes::values(nin * rows, 502)), y = held(g, Floats(nout * rows, -1.2345e30f));
    const WeightView weight{type, {w.get(), 0}};
    if (mark) (void)g.repack_matrix(weight, nin, nout), g.sync();
    const RowRun run[1] = {{rows, extent}};
    g.matmul(weight, {x.get(), 0}, {y.get(), 0}, nin, nout, rows, {run, 1}, dt);
    return read(g, *y, nout * rows);
}
// One column's group of Q8_0 projections on two own inputs, `nout` summed rows in equal parts: two calls one an input, three a run of four and one, four two runs of four (Backend::matmul_group).
inline Floats pairs(Backend& g, size_t nin, size_t nout, size_t calls, Dtype dt) {
    const uint32_t q8 = quant::GGML_TYPE_Q8_0;
    const size_t n = calls == 2 ? 2 : calls == 3 ? 5 : 8, rows = nout / n, bytes = quant::row_bytes(q8, nin, rows);
    if (calls < 2 || calls > 4 || rows * n != nout || bytes % 4) return {};
    const BufferPtr w = held(g, matrix(q8, nin, nout, 531)), x = held(g, row_classes::values(2 * nin, 532)), y = g.alloc(nout * 4);
    const auto p = [&](size_t i, size_t in) {
        Projection q{{q8, {w.get(), i * bytes / 4}}, {y.get(), i * rows}, rows};
        q.in = {x.get(), in * nin};
        return q;
    };
    const RowRun run[1] = {{1, 1}};
    if (calls == 2) g.matmul_group({p(0, 0), p(1, 1)}, {x.get(), 0}, nin, 1, {run, 1}, dt);
    else if (calls == 3) g.matmul_group({p(0, 0), p(1, 0), p(2, 0), p(3, 0), p(4, 1)}, {x.get(), 0}, nin, 1, {run, 1}, dt);
    else g.matmul_group({p(0, 0), p(1, 0), p(2, 0), p(3, 0), p(4, 1), p(5, 1), p(6, 1), p(7, 1)}, {x.get(), 0}, nin, 1, {run, 1}, dt);
    return read(g, *y, nout);
}
// Fill the whole expert stack on the device. Repeat 16 different experts so
// testing the real dimensions needs only one small upload per projection.
inline BufferPtr expert_stack(Backend& g, uint32_t type, size_t nin, size_t nout, uint32_t seed) {
    const Bytes slab = matrix(type, nin, nout * 16, seed);
    const size_t bytes = slab.size() * 32;
    const BufferPtr w = g.alloc(bytes);
    g.write(*w, 0, slab.data(), slab.size());
    for (size_t count = slab.size(); count < bytes; count *= 2) g.copy(*w, count, *w, 0, count);
    return w;
}

// A decode MoE step of `rows` rows, `k` picks of `ne` experts under an F32 router and row gate, marked as a load marks them where `mark`: every output the step keeps.
// The router favours 24 experts of the first row by steps of 0.17; MXFP4 experts wider than 2560 have no row gate and a clamp of each act's own, as DeepSeek-V4.1's layers.
inline Floats step(Backend& g, uint32_t up, uint32_t down, uint32_t shared, size_t rows, size_t nin, size_t ff, size_t k, size_t ne, bool mark, Dtype dt = Dtype::int8, bool pair = false, bool stripe = false, int shared_down_type = gpu_plan::kAnyType) {
    const size_t few = 24, entries = rows * k;
    const bool gated = up != quant::GGML_TYPE_MXFP4 || nin <= 2560;
    // Without a type of its own the shared down is Q8_0 beside a Q8_0 shared gate and up, and of the routed down's type beside any other.
    const uint32_t f32 = quant::GGML_TYPE_F32, shared_down = shared_down_type != gpu_plan::kAnyType ? uint32_t(shared_down_type) : shared == quant::GGML_TYPE_Q8_0 ? shared : down;
    const auto exact = [](double d) { return bf16_to_f32(f32_to_bf16(float(d))); };
    const Floats h = row_classes::values(rows * nin, 511);
    double hh = 0;
    for (size_t i = 0; i < nin; ++i) hh += double(h[i]) * h[i];
    Floats router(ne * nin), gate_row = row_classes::values(nin, 512, 0.01f);
    for (float& v : gate_row) v = exact(v);
    for (size_t e = 0; e < ne; ++e)
        for (size_t i = 0; i < nin; ++i) router[e * nin + i] = exact(h[i] * (e < few ? 1.0 + 0.17 * double((e * 7) % few) : -10.0) / hh);
    const BufferPtr hb = held(g, h), zero = held(g, Floats(rows * nin, 0.0f)), rb = held(g, router), gb = held(g, gate_row);
    const auto stack = [&](uint32_t t, size_t in, size_t out, uint32_t seed) {
        return pair ? expert_stack(g, t, in, out, seed) : held(g, matrix(t, in, out * ne, seed));
    };
    const BufferPtr wg = stack(up, nin, ff, 513), wu = stack(up, nin, ff, 514), wd = stack(down, ff, nin, 515);
    if (pair) (void)g.repack_experts({up, {wg.get(), 0}}, {up, {wu.get(), 0}}, nin, ff, ne, k);
    const BufferPtr sg = held(g, matrix(shared, nin, ff, 516)), su = held(g, matrix(shared, nin, ff, 517)), sd = held(g, matrix(shared_down, ff, nin, 518));
    if (stripe) (void)g.repack_experts({down, {wd.get(), 0}}, {}, ff, nin, ne, k);
    if (mark) (void)g.repack_matrix({f32, {rb.get(), 0}}, nin, ne), (void)g.repack_matrix({f32, {gb.get(), 0}}, nin, 1);
    g.sync();
    // The shared expert's outputs sit right after the routed ones, as a model lays them out, which Vulkan's fused step needs.
    const size_t routed = entries * ff, slots = (entries + rows) * ff * 4;
    const BufferPtr scores = g.alloc(rows * ne * 4), ids = g.alloc(entries * 4), weights = g.alloc(entries * 4), gate = g.alloc(slots), upo = g.alloc(slots), act = g.alloc(slots);
    const BufferPtr rg = g.alloc(rows * 4), y = g.alloc(rows * nin * 4);
    std::vector<RowRun> scratch, runs;
    for (size_t r = 0; r < rows; ++r) runs.push_back({r + 1, 1});
    MoeShared sh{Projection{{shared, {sg.get(), 0}}, {gate.get(), routed}, ff}, Projection{{shared, {su.get(), 0}}, {upo.get(), routed}, ff}, {shared_down, {sd.get(), 0}}, {act.get(), routed}, gated ? Projection{{f32, {gb.get(), 0}}, {rg.get(), 0}, 1} : Projection{}};
    MoeStep st{Projection{{f32, {rb.get(), 0}}, {scores.get(), 0}, ne}, k, backend::RouteRule::softmax(true), {ids.get(), 0}, {weights.get(), 0},
                     Projection{{up, {wg.get(), 0}}, {gate.get(), 0}, ff}, Projection{{up, {wu.get(), 0}}, {upo.get(), 0}, ff}, {down, {wd.get(), 0}}, {act.get(), 0}, &sh, zero.get(), &scratch};
    if (!gated) st.glu.limit = 0.5f, sh.glu.limit = 0.25f;
    g.moe_step(st, {hb.get(), 0}, {y.get(), 0}, nin, rows, {runs.data(), runs.size()}, dt);
    Floats all = read(g, *y, rows * nin);
    append(all, read(g, *scores, rows * ne)), append(all, read(g, *ids, entries)), append(all, read(g, *weights, entries));
    if (gated) append(all, read(g, *rg, rows));
    // The Q4_K pair also computes the shared Q8_0 expert. Compare its act before the down product rounds it to INT8.
    if (pair && up == quant::GGML_TYPE_Q4_K) append(all, read(g, *act, rows * ff, routed));
    return all;
}
// A hyper-connection mix of `cols` generated rows of down and up matrices of `type`, with inject gates where `gated`, after an inject the backend may still hold where `inject`: the streams and every output but the gates.
inline Floats hyper(Backend& g, uint32_t type, size_t streams, size_t dim, size_t low, size_t cols, bool gated, bool inject) {
    const size_t width = streams * dim;
    const BufferPtr down = held(g, matrix(type, width, low, 521)), up = held(g, matrix(type, low, width, 522)), norm = held(g, row_classes::values(width, 523)), inj = held(g, row_classes::values(streams * width, 524));
    const BufferPtr x = held(g, row_classes::values(cols * width, 525)), block = held(g, row_classes::values(cols * dim, 526)), by = held(g, row_classes::values(cols * streams, 527));
    const BufferPtr out = g.alloc(cols * dim * 4), normed = g.alloc(cols * width * 4), lowb = g.alloc(cols * low * 4), gates = g.alloc(cols * width * 4), injg = g.alloc(cols * streams * 4);
    const Backend::HyperMix m{{norm.get(), 0}, {type, {down.get(), 0}}, {type, {up.get(), 0}}, gated ? WeightView{quant::GGML_TYPE_F32, {inj.get(), 0}} : WeightView{}, {normed.get(), 0}, {lowb.get(), 0}, {gates.get(), 0}, gated ? Slice{injg.get(), 0} : Slice{}};
    const RowRun run[1] = {{cols, 1}};
    g.sync();
    if (inject) g.inject_streams({x.get(), 0}, {block.get(), 0}, {by.get(), 0}, cols, streams, dim);
    g.hyper_mix({out.get(), 0}, {x.get(), 0}, m, cols, streams, dim, low, 1e-6f, {run, 1}, Dtype::int8);
    Floats all = read(g, *out, cols * dim);
    append(all, read(g, *x, cols * width)), append(all, read(g, *normed, cols * width)), append(all, read(g, *lowb, cols * low));
    if (gated) append(all, read(g, *injg, cols * streams));
    return all;
}
// One generated row's step between two hyper-connection sublayers: the streams' expansion, the F32 mixes product of the streams it leaves, and the coefficients with the collapsed row.
inline Floats hyper_step(Backend& g, size_t streams, size_t dim, size_t rows) {
    const size_t width = streams * dim, mix = (streams + 2) * streams;
    Floats combs = row_classes::values(rows * streams * streams, 545, 0.2f);
    for (float& v : combs) v = std::fabs(v) + 0.1f;
    const BufferPtr w = held(g, row_classes::values(mix * width, 541, 0.01f)), f = held(g, row_classes::values(rows * dim, 542, 0.8f)), scale = held(g, Floats{0.4f, 0.7f, 0.9f}), base = held(g, row_classes::values(mix, 543, 0.2f)),
                    norm = held(g, row_classes::values(dim, 544));
    const BufferPtr x = held(g, row_classes::values(rows * width, 546, 1.5f)), comb = held(g, combs), post = held(g, row_classes::values(rows * streams, 547, 0.5f)), pre = held(g, Floats(rows * streams, 0.5f));
    const BufferPtr mixes = g.alloc(rows * mix * 4), next = g.alloc(rows * streams * 4), out = g.alloc(rows * dim * 4);
    const RowRun run[1] = {{rows, 1}};
    g.sync();
    g.hc_expand({x.get(), 0}, {f.get(), 0}, {x.get(), 0}, {post.get(), 0}, {comb.get(), 0}, rows, streams, dim, backend::CombOrder::source_dest);
    g.matmul({quant::GGML_TYPE_F32, {w.get(), 0}}, {x.get(), 0}, {mixes.get(), 0}, width, mix, rows, {run, 1}, Dtype::f32);
    g.hc_coeffs_collapse({pre.get(), 0}, {post.get(), 0}, {comb.get(), 0}, {mixes.get(), 0}, {x.get(), 0}, {scale.get(), 0}, {base.get(), 0}, 1e-6f, 20, {out.get(), 0}, {next.get(), 0}, {norm.get(), 0}, rows, streams, dim, 1e-6f);
    Floats all = read(g, *out, rows * dim);
    append(all, read(g, *x, rows * width)), append(all, read(g, *mixes, rows * mix));
    for (const BufferPtr& b : {pre, post, next}) append(all, read(g, *b, rows * streams));
    append(all, read(g, *comb, rows * streams * streams));
    return all;
}
// The ids select_kv picks for `rows` rows of 4 heads of `dim` values after `count` groups of 4 keys in all, a budget of 512 positions, the rows split evenly over `views` views of their own keys.
// More than one view takes the batched selection (run_batch), one the single view's.
inline Floats select(Backend& g, size_t rows, size_t dim, size_t count, size_t views = 1) {
    const size_t heads = 4, nq = rows / views, tokens = count * 4 - nq, bt = g.kv_layout().block_tokens, blocks = (tokens + nq + bt - 1) / bt;
    const auto st = g.kv_alloc(1, 1, 4, views * blocks * bt, KVType::f32, KVType::f32, {dim}, {{4, dim}});
    std::vector<int32_t> map(views * blocks);
    for (size_t i = 0; i < map.size(); ++i) map[i] = int32_t(i);
    const BufferPtr kv = held(g, Floats(views * (tokens + nq) * 4, 0.0f)), keys = held(g, row_classes::values(views * (tokens + nq) * dim, 531)), q = held(g, row_classes::values(views * nq * heads * dim, 532));
    const BufferPtr unit = held(g, Floats(dim, 1.0f)), cos = held(g, Floats((tokens + nq) * 2, 1.0f)), sin = held(g, Floats((tokens + nq) * 2, 0.0f));
    const size_t width = 512 + 3;
    const BufferPtr ids = held(g, Floats(views * nq * width, 0.0f));
    std::vector<KVView> all, before, last;
    for (size_t v = 0; v < views; ++v) {
        const int32_t* m = map.data() + v * blocks;
        all.push_back({st.get(), m, blocks, 0, tokens + nq}), before.push_back({st.get(), m, blocks, 0, tokens}), last.push_back({st.get(), m, blocks, tokens, nq});
    }
    g.kv_write(0, all.data(), views, {kv.get(), 0}, {kv.get(), 0}, {keys.get(), 0});
    const Backend::IndexArgs args{heads, dim, 4, 4, 512, 1e-6f};
    g.pool_kv(0, before.data(), views, args, {unit.get(), 0}, {cos.get(), 0}, {sin.get(), 0});
    g.select_kv({q.get(), 0}, 0, last.data(), views, {ids.get(), 0}, args, {unit.get(), 0}, {cos.get(), 0}, {sin.get(), 0});
    return read(g, *ids, views * nq * width);
}
// Sparse attention with a sink of the call's rows over 1024 F32 rows `nout` wide, without and with a place bias, at the first head count of `nin` to 8 `nin` by 32, then 16 to 1024, giving the call's numbers; empty where none does.
// From 8 rows the tile pair takes any count; below them the scores ask the heads sparse_few_heads gives by compute units and the values the least of those and 16, two columns a lane where sparse_few_two says (backend_core.hpp).
inline Floats sink(Backend& g, const Hooks& h, Op op, const Call& c) {
    const size_t rows = c.rows, dim = c.nout, kv_rows = 1024, wide = 16, most = 16, least = 2, per_unit = 3, wide_rows = 8;
    size_t k = 0, heads = c.nin;
    for (size_t at = c.nin; !k && at <= 8 * c.nin; at += 32)
        for (const size_t n : {16, 64, 128, 256, 512, 1024}) {
            const size_t th = backend::sparse_few_heads(h.caps, rows, at, n, dim, wide, most, least), want = std::min(th, most);
            const bool two = backend::sparse_few_two(h.caps, rows, at, dim, wide, want, most, per_unit);
            if (rows >= wide_rows ? op == Op::sparse_rows : op == Op::sparse_rows ? th == c.cols : want == c.cols && two == ((c.flags & gpu_plan::kFills) != 0)) {
                k = n, heads = at;
                break;
            }
        }
    if (!k) return {};
    const BufferPtr kv = held(g, row_classes::values(kv_rows * dim, 581)), q = held(g, row_classes::values(rows * heads * dim, 582)), sk = held(g, row_classes::values(heads, 583));
    const BufferPtr bias = held(g, row_classes::values(heads * kv_rows, 584)), out = g.alloc(rows * heads * dim * 4);
    std::vector<uint32_t> ids(rows * k);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t((i % k * 389 + i / k) % kv_rows);
    Bytes b(ids.size() * 4);
    std::memcpy(b.data(), ids.data(), b.size());
    const BufferPtr ib = held(g, b);
    Floats all;
    for (const bool terms : {false, true}) {
        Backend::SinkTerms t{};
        if (terms) t.place_bias = {bias.get(), 0};
        g.sparse_attention_sink({out.get(), 0}, {q.get(), 0}, {kv.get(), 0}, {ib.get(), 0}, {sk.get(), 0}, rows, heads, dim, kv_rows, k, 0.125f, 0, nullptr, 0, {}, 0, ModelFormat::f32, ModelFormat::f32, t);
        append(all, read(g, *out, rows * heads * dim));
    }
    return all;
}
// Sparse decode attention of `rows` rows of `heads` heads over 2 KV heads `dim` wide after 8 positions an id of sides `kt` and `vt`, `stride` ids a row, phased on `phased`.
// With `with_first`, also runs `KVView::first = 64` so grouped `_first` builds match the generic one-head twin.
inline Floats sparse_vec(Backend& g, size_t rows, size_t dim, bool phased, backend::DeviceProfile& profile, size_t heads = 16, KVType kt = KVType::f16, KVType vt = KVType::f16, bool with_first = false, size_t stride = 256) {
    const size_t kv = 2, length = 8 * stride, total = length + rows, bt = g.kv_layout().block_tokens;
    std::vector<int32_t> map(backend::blocks_for(total, bt));
    for (size_t i = 0; i < map.size(); ++i) map[i] = int32_t(i);
    const auto st = g.kv_alloc(1, kv, dim, map.size() * bt, kt, vt);
    const BufferPtr kb = held(g, row_classes::values(total * kv * dim, 591)), vb = held(g, row_classes::values(total * kv * dim, 592)), q = held(g, row_classes::values(rows * heads * dim, 593));
    std::vector<uint32_t> ids(rows * stride);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t(i % stride * 8 + i / stride % 8);
    Bytes b(ids.size() * 4);
    std::memcpy(b.data(), ids.data(), b.size());
    const BufferPtr ib = held(g, b), out = g.alloc(rows * heads * dim * 4);
    const KVView all{st.get(), map.data(), map.size(), 0, total}, view{st.get(), map.data(), map.size(), length, rows};
    g.kv_write(0, &all, 1, {kb.get(), 0}, {vb.get(), 0});
    const bool keep = profile.sparse_phased;
    profile.sparse_phased = phased;
    g.sparse_attention({q.get(), 0}, 0, &view, 1, {ib.get(), 0}, stride, {out.get(), 0}, int(heads), int(kv), int(dim));
    Floats res = read(g, *out, rows * heads * dim);
    if (with_first) {
        KVView fv = view;
        fv.first = 64;
        g.sparse_attention({q.get(), 0}, 0, &fv, 1, {ib.get(), 0}, stride, {out.get(), 0}, int(heads), int(kv), int(dim));
        append(res, read(g, *out, rows * heads * dim));
    }
    profile.sparse_phased = keep;
    return res;
}
// Scores of 640 rows over 2048 pooled keys of `dim` values, F32 or packed in FP4, 4 heads.
inline Floats scores(Backend& g, size_t dim, bool fp4, bool fills = true, size_t req_rows = 1, size_t req_heads = 4) {
    const size_t ratio = 4, entry = 24, tokens = fills ? 8192 : 2048, n = tokens / ratio;
    const size_t rows = fills ? 640 : req_rows, heads = fills ? 4 : req_heads, bt = g.kv_layout().block_tokens, blocks = (tokens + bt - 1) / bt;
    const ModelFormat format = fp4 ? ModelFormat::fp4_power : ModelFormat::f32;
    const size_t words = backend::format_words(format, dim), width = entry + words;
    const auto st = g.kv_alloc(1, 0, 0, tokens, KVType::f32, KVType::f32, {0}, {{ratio, width}});
    std::vector<int32_t> map(blocks);
    for (size_t i = 0; i < blocks; ++i) map[i] = int32_t(i);
    const Floats values = row_classes::values(n * dim, 541);
    Floats pooled(n * width, 0.0f);
    for (size_t i = 0; i < n && !fp4; ++i) std::copy(values.begin() + i * dim, values.begin() + (i + 1) * dim, pooled.begin() + i * width + entry);
    const BufferPtr keys = held(g, values), pool = held(g, pooled), q = held(g, row_classes::values(rows * heads * dim, 542)), w = held(g, row_classes::values(rows * heads, 543)), o = g.alloc(rows * n * 4);
    if (fp4) {
        g.model_format_pack({pool.get(), entry}, width, {keys.get(), 0}, n, dim, format);
        g.model_format_qdq({q.get(), 0}, rows * heads * dim, format);
    }
    const KVView all{st.get(), map.data(), map.size(), 0, tokens}, last{st.get(), map.data(), map.size(), tokens - rows, rows};
    KVView last_first = last;
    last_first.first = ratio;
    g.pool_write(0, &all, 1, {pool.get(), 0});
    g.indexer_scores({o.get(), 0}, {q.get(), 0}, 0, &last, 1, {w.get(), 0}, 0.375f, heads, dim, format, n);
    Floats out = read(g, *o, rows * n);
    if (!fills) {
        const size_t bk = 2, bs = 64;
        std::vector<uint32_t> cids(rows * bk);
        for (size_t r = 0; r < rows; ++r) cids[r * bk] = 0u, cids[r * bk + 1] = uint32_t((r + 3) % (n / bs));
        const BufferPtr cb = g.adopt(cids.data(), cids.size() * 4);
        g.indexer_scores({o.get(), 0}, {q.get(), 0}, 0, &last, 1, {w.get(), 0}, 0.375f, heads, dim, format, n, {cb.get(), 0}, bk, bs);
        append(out, read(g, *o, rows * n));
    }
    g.indexer_scores({o.get(), 0}, {q.get(), 0}, 0, &last_first, 1, {w.get(), 0}, 0.375f, heads, dim, format, n);
    append(out, read(g, *o, rows * n));
    return out;
}
// A group of `count` projections of one input, 2 to 6, of `nout` and then 128 outputs, in one matmul_group call.
inline Floats group(Backend& g, uint32_t type, size_t nin, size_t nout, size_t rows, Dtype dt, size_t count) {
    BufferPtr w[6], y[6];
    for (size_t i = 0; i < count; ++i) w[i] = held(g, matrix(type, nin, i ? 128 : nout, uint32_t(551 + i))), y[i] = g.alloc((i ? 128 : nout) * rows * 4);
    const BufferPtr x = held(g, row_classes::values(nin * rows, 558));
    const auto p = [&](size_t i) { return Projection{{type, {w[i].get(), 0}}, {y[i].get(), 0}, i ? size_t(128) : nout}; };
    const CSlice in{x.get(), 0};
    if (count == 2) g.matmul_group({p(0), p(1)}, in, nin, rows, {}, dt);
    else if (count == 3) g.matmul_group({p(0), p(1), p(2)}, in, nin, rows, {}, dt);
    else if (count == 4) g.matmul_group({p(0), p(1), p(2), p(3)}, in, nin, rows, {}, dt);
    else if (count == 5) g.matmul_group({p(0), p(1), p(2), p(3), p(4)}, in, nin, rows, {}, dt);
    else g.matmul_group({p(0), p(1), p(2), p(3), p(4), p(5)}, in, nin, rows, {}, dt);
    Floats all;
    for (size_t i = 0; i < count; ++i) append(all, read(g, *y[i], (i ? 128 : nout) * rows));
    return all;
}
// A BF16 decode call at bf16 of `cols` equal projections, one product or one group, its outputs given for 60 compute units and scaled to the device's in whole 16-output blocks.
inline Floats bf16_cols(Backend& g, size_t rows, size_t nin, size_t nout, size_t cols, size_t compute_units) {
    const uint32_t t = quant::GGML_TYPE_BF16;
    const size_t each = std::max<size_t>(1, nout / cols / 16 * compute_units / 60) * 16;
    if (cols == 1) return product(g, t, nin, each, rows, 1, Dtype::bf16, false);
    const BufferPtr w = held(g, matrix(t, nin, each, 571)), x = held(g, row_classes::values(nin * rows, 572)), y = g.alloc(cols * each * rows * 4);
    const WeightView weight{t, {w.get(), 0}};
    const RowRun run[1] = {{rows, 1}};
    const Projection p0{weight, {y.get(), 0}, each}, p1{weight, {y.get(), each * rows}, each}, p2{weight, {y.get(), 2 * each * rows}, each};
    if (cols == 2) g.matmul_group({p0, p1}, {x.get(), 0}, nin, rows, {run, 1}, Dtype::bf16);
    else g.matmul_group({p0, p1, p2}, {x.get(), 0}, nin, rows, {run, 1}, Dtype::bf16);
    return read(g, *y, cols * each * rows);
}
// The exact product of `rows` input rows of F8_E4M3 codes without NaN under a grid of row shift 0.
inline Floats f8_product(Backend& g, size_t nin, size_t nout, size_t rows) {
    Bytes w = twin_checks::typed_matrix(quant::GGML_TYPE_F8_E4M3, nin, nout, 521);
    for (uint8_t& b : w) b = (b & 0x7F) == 0x7F ? 0x3F : b;
    const size_t scales = gguf::fp8_grid_count(nin, nout, 0, 1);
    const BufferPtr wb = held(g, w), s = held(g, row_classes::values(scales, 522, 0.02f)), x = held(g, row_classes::values(nin * rows, 523)), y = g.alloc(nout * rows * 4);
    g.matmul({quant::GGML_TYPE_F8_E4M3, {wb.get(), 0}, {s.get(), 0}, scales, 0}, {x.get(), 0}, {y.get(), 0}, nin, nout, rows, {}, Dtype::f32);
    return read(g, *y, nout * rows);
}
// A column row's call, its rows inside the profile's exact_cols_upto where it states kColumnsUpto: the bound rises to the call's rows for it, as exact_rows raises it, so the many-row build runs on a profile that stops at 4.
template <class F>
Floats within_columns(const Hooks& h, const Call& c, F&& f) {
    const size_t keep = h.profile.exact_cols_upto;
    if (c.flags & gpu_plan::kColumnsUpto) h.profile.exact_cols_upto = std::max<size_t>(keep, c.rows);
    Floats v = f();
    h.profile.exact_cols_upto = keep;
    return v;
}
// Four projections of one decode row, each a quarter of `nout` rows, in one group.
inline Floats quarters(Backend& g, uint32_t type, size_t nin, size_t nout) {
    const size_t q = nout / 4;
    BufferPtr w[4], y[4];
    for (uint32_t i = 0; i < 4; ++i) w[i] = held(g, matrix(type, nin, q, 581 + i)), y[i] = g.alloc(q * 4);
    const BufferPtr x = held(g, row_classes::values(nin, 585));
    const auto p = [&](int i) { return Projection{{type, {w[i].get(), 0}}, {y[i].get(), 0}, q}; };
    g.matmul_group({p(0), p(1), p(2), p(3)}, {x.get(), 0}, nin, 1, {}, Dtype::int8);
    Floats all;
    for (const BufferPtr& b : y) append(all, read(g, *b, q));
    return all;
}
// The weighted sum of one row's product through `k` experts of `ne` (k where 0) at `dt`, added to a row of values.
inline Floats experts_sum(Backend& g, uint32_t type, size_t nin, size_t nout, size_t k, size_t ne = 0, Dtype dt = Dtype::f16) {
    if (!ne) ne = k;
    std::vector<uint32_t> picks(k);
    for (size_t i = 0; i < k; ++i) picks[i] = uint32_t(k - 1 - i);
    const BufferPtr w = held(g, matrix(type, nin, nout * ne, 571)), x = held(g, row_classes::values(nin * k, 572)), by = held(g, row_classes::values(k, 573)), z = held(g, row_classes::values(nout, 574));
    const BufferPtr ids = g.alloc(k * 4), y = g.alloc(nout * 4);
    g.write(*ids, 0, picks.data(), k * 4);
    const RowRun run[1] = {{1, 1}};
    g.matmul_experts_add({type, {w.get(), 0}}, {x.get(), 0}, {y.get(), 0}, nin, nout, 1, {{ids.get(), 0}, {by.get(), 0}, k, ne}, {run, 1}, dt, z.get());
    return read(g, *y, nout);
}
// A prompt's `entries` picks, eight a row where they divide, over experts of uneven shares: `cols` projections of the rows, or with one the weighted sum added to the rows' values.
inline Floats experts_prompt(Backend& g, uint32_t type, size_t nin, size_t nout, size_t entries, size_t cols, size_t n_expert = 24, Dtype dt = Dtype::f16) {
    const size_t k = entries % 8 ? 1 : 8, rows = entries / k;
    std::vector<uint32_t> picks(entries);
    for (size_t r = 0; r < rows; ++r)
        for (size_t j = 0; j < k; ++j) picks[r * k + j] = uint32_t((j * 3 + (r % 7 < 4 ? 0 : r % 3)) % n_expert);
    const BufferPtr w = held(g, matrix(type, nin, nout * n_expert, 581)), w2 = held(g, matrix(type, nin, nout * n_expert, 585)), x = held(g, row_classes::values(nin * (cols > 1 ? rows : entries), 582)), by = held(g, row_classes::values(entries, 583));
    const BufferPtr ids = g.alloc(entries * 4);
    g.write(*ids, 0, picks.data(), entries * 4);
    const RowRun run[1] = {{rows, rows}};
    const Backend::Routing routing{{ids.get(), 0}, {by.get(), 0}, k, n_expert};
    if (cols == 1) {
        const BufferPtr y = held(g, row_classes::values(nout * rows, 584));
        g.matmul_experts_add({type, {w.get(), 0}}, {x.get(), 0}, {y.get(), 0}, nin, nout, rows, routing, {run, 1}, dt);
        return read(g, *y, nout * rows);
    }
    const BufferPtr ya = g.alloc(entries * nout * 4), yb = g.alloc(entries * nout * 4);
    g.matmul_experts({{{type, {w.get(), 0}}, {ya.get(), 0}, nout}, {{type, {w2.get(), 0}}, {yb.get(), 0}, nout}}, {x.get(), 0}, nin, rows, routing, {run, 1}, dt);
    Floats all = read(g, *ya, entries * nout);
    append(all, read(g, *yb, entries * nout));
    return all;
}
// One row's product through `k` experts of `ne` at `dt`, each pick's outputs.
inline Floats experts(Backend& g, uint32_t type, size_t nin, size_t nout, size_t k, size_t ne, Dtype dt) {
    std::vector<uint32_t> picks(k);
    for (size_t i = 0; i < k; ++i) picks[i] = uint32_t(k - 1 - i);
    const BufferPtr w = held(g, matrix(type, nin, nout * ne, 581)), x = held(g, row_classes::values(nin, 582)), ids = g.alloc(k * 4), y = g.alloc(nout * k * 4);
    g.write(*ids, 0, picks.data(), k * 4);
    const RowRun run[1] = {{1, 1}};
    g.matmul_experts({{{type, {w.get(), 0}}, {y.get(), 0}, nout}}, {x.get(), 0}, nin, 1, {{ids.get(), 0}, {}, k, ne}, {run, 1}, dt);
    return read(g, *y, nout * k);
}
// A decode MoE step of one row without a shared expert: 8 picks of 16 Q8_0 experts of `ff` rows under a sigmoid F32 router, the act a capped SiLU.
struct Routed {
    BufferPtr h, router, bias, gate_w, up_w, down_w, zero, scores, ids, weights, gate, up, act, y;
    std::vector<RowRun> scratch;
    MoeStep m{};
};
inline std::unique_ptr<Routed> routed_step(Backend& g, size_t nin, size_t ff) {
    const size_t ne = 16, k = 8;
    const uint32_t q8 = quant::GGML_TYPE_Q8_0;
    auto s = std::make_unique<Routed>();
    s->h = held(g, row_classes::values(nin, 541)), s->router = held(g, row_classes::values(ne * nin, 542)), s->bias = held(g, row_classes::values(ne, 543)), s->zero = held(g, Floats(nin, 0.0f));
    s->gate_w = held(g, matrix(q8, nin, ne * ff, 544)), s->up_w = held(g, matrix(q8, nin, ne * ff, 545)), s->down_w = held(g, matrix(q8, ff, ne * nin, 546));
    s->scores = g.alloc(ne * 4), s->ids = g.alloc(k * 4), s->weights = g.alloc(k * 4), s->gate = g.alloc(k * ff * 4), s->up = g.alloc(k * ff * 4), s->act = g.alloc(k * ff * 4), s->y = g.alloc(nin * 4);
    s->m = MoeStep{Projection{{quant::GGML_TYPE_F32, {s->router.get(), 0}}, {s->scores.get(), 0}, ne}, k, backend::RouteRule::sigmoid({s->bias.get(), 0}, 8.0f, true, 1e-20f), {s->ids.get(), 0},
                   {s->weights.get(), 0}, Projection{{q8, {s->gate_w.get(), 0}}, {s->gate.get(), 0}, ff}, Projection{{q8, {s->up_w.get(), 0}}, {s->up.get(), 0}, ff}, {q8, {s->down_w.get(), 0}},
                   {s->act.get(), 0}, nullptr, s->zero.get(), &s->scratch, {4.0f, backend::GluForm::softcap, 25.0f}};
    return s;
}
// That step at `dt`: its act and its output.
inline Floats glu_step(Backend& g, size_t nin, size_t ff, Dtype dt) {
    const std::unique_ptr<Routed> s = routed_step(g, nin, ff);
    const RowRun one[1] = {{1, 1}};
    g.moe_step(s->m, {s->h.get(), 0}, {s->y.get(), 0}, nin, 1, {one, 1}, dt);
    Floats all = read(g, *s->act, 8 * ff);
    append(all, read(g, *s->y, nin));
    return all;
}
// A one-row ring convolution of `channels` read from an empty ring, whose input `x` the product `from` forms, its output added to a row of values: the output, x and the ring.
inline Floats conv(Backend& g, size_t channels, backend::Slice x, const backend::ConvProduct& from) {
    const size_t K = 4, R = 5, off = 3;
    const BufferPtr taps = held(g, row_classes::values(channels * K, 551)), o = held(g, row_classes::values(channels, 552));
    const std::unique_ptr<backend::StateStorage> st = g.state_alloc(1, 1, backend::StateShape{}, {off + R * channels});
    backend::DepthwiseConv d;
    d.w = {taps.get(), 0}, d.channels = channels, d.taps = K, d.residual_from = backend::ConvResidual::input, d.divisor = 2.0f;
    d.history = backend::ConvHistory::ring, d.ring_offset = off, d.ring_rows = R, d.accumulate = true;
    const backend::StateView v{st.get(), 0, 0, 0, 1};
    g.depthwise_conv({{{o.get(), 0}, x, d, from}}, 0, &v, 1);
    Floats all = read(g, *o, channels);
    append(all, read(g, *x.buffer, channels, x.offset)), append(all, read(g, st->layer(0), st->layer(0).size() / 4));
    return all;
}
// A ring convolution of `views` views of `rows` rows of C channels after 2 rows of history, or of one row with the query mix of its 4 items by `queries` queries after it: the outputs, the mix and the state.
inline Floats ring_conv(Backend& g, size_t rows, size_t C, size_t queries, size_t views) {
    const size_t K = 4, R = 5, off = 3, n = rows * views, dim = C / 4;
    const BufferPtr taps = held(g, row_classes::values(C * K, 591)), x = held(g, row_classes::values(n * C, 592)), o = held(g, row_classes::values(n * C, 593));
    const BufferPtr q = held(g, row_classes::values(std::max<size_t>(1, queries * dim), 594)), m = g.alloc(std::max<size_t>(1, queries * dim) * 4);
    const std::unique_ptr<backend::StateStorage> st = g.state_alloc(1, views, backend::StateShape{}, {off + R * C});
    backend::DepthwiseConv d;
    d.w = {taps.get(), 0}, d.channels = C, d.taps = K, d.residual_from = backend::ConvResidual::input, d.divisor = 2.0f;
    d.history = backend::ConvHistory::ring, d.ring_offset = off, d.ring_rows = R;
    std::vector<StateView> v;
    for (size_t i = 0; i < views; ++i) v.push_back({st.get(), i, i, 2, rows});
    if (queries) g.depthwise_conv({{{o.get(), 0}, {x.get(), 0}, d}}, 0, v.data(), views, backend::RowMix{backend::QueryMixRows{{m.get(), 0}, {o.get(), 0}, {q.get(), 0}, 4, queries}, dim, C, 1e-6f});
    else g.depthwise_conv({o.get(), 0}, {x.get(), 0}, d, 0, v.data(), views);
    Floats all = read(g, *o, n * C);
    if (queries) append(all, read(g, *m, queries * dim));
    append(all, read(g, st->layer(0), st->layer(0).size() / 4));
    return all;
}
// The convolution of a Q8_0 product of 128 outputs at `dt`.
inline Floats conv_product(Backend& g, size_t nin, Dtype dt) {
    const BufferPtr w = held(g, matrix(quant::GGML_TYPE_Q8_0, nin, 128, 561)), x = held(g, row_classes::values(nin, 562)), y = g.alloc(128 * 4);
    return conv(g, 128, {y.get(), 0}, {{quant::GGML_TYPE_Q8_0, {w.get(), 0}}, {x.get(), 0}, {y.get(), 0}, nin, {}, dt});
}
// The convolution of routed_step's output at `dt`.
inline Floats conv_step(Backend& g, size_t ff, size_t nin, Dtype dt) {
    const std::unique_ptr<Routed> s = routed_step(g, nin, ff);
    const RowRun one[1] = {{1, 1}};
    backend::ConvProduct p;
    p.y = {s->y.get(), 0}, p.nin = nin, p.runs = {one, 1}, p.dtype = dt, p.step = &s->m, p.h = {s->h.get(), 0};
    return conv(g, nin, p.y, p);
}
// One row's router of `type` over `ne` experts picking `k` by sigmoid or softmax: the scores, the picks and their weights.
inline Floats route(Backend& g, uint32_t type, size_t nin, size_t ne, size_t k, bool mark = false, bool soft = false) {
    Bytes raw = matrix(type, nin, ne, 571);
    // A marked F32 router holds BF16 values, so its copy is exact.
    if (mark)
        for (size_t i = 0; i + 4 <= raw.size(); i += 4) raw[i] = raw[i + 1] = 0;
    const BufferPtr router = g.alloc(raw.size());
    g.write(*router, 0, raw.data(), raw.size());
    if (mark) (void)g.repack_matrix({type, {router.get(), 0}}, nin, ne, backend::MatrixReader::router), g.sync();
    const BufferPtr bias = held(g, row_classes::values(ne, 572)), h = held(g, row_classes::values(nin, 573));
    const BufferPtr scores = g.alloc(ne * 4), ids = g.alloc(k * 4), weights = g.alloc(k * 4);
    MoeStep m{};
    m.router = Projection{{type, {router.get(), 0}}, {scores.get(), 0}, ne}, m.k = k, m.rule = soft ? backend::RouteRule::softmax(true) : backend::RouteRule::sigmoid({bias.get(), 0}, 8.0f, true, 1e-20f);
    m.ids = {ids.get(), 0}, m.weights = {weights.get(), 0};
    const RowRun one[1] = {{1, 1}};
    g.moe_router(m, {h.get(), 0}, nin, 1, {one, 1});
    Floats all = read(g, *scores, ne);
    append(all, read(g, *ids, k)), append(all, read(g, *weights, k));
    return all;
}
// Softmax routing of `rows` rows of ne experts, k picks, normalized: the ids' bits, then the weights.
inline Floats routes(Backend& g, size_t rows, size_t ne, size_t k) {
    const BufferPtr scores = held(g, row_classes::values(rows * ne, 574)), ids = g.alloc(rows * k * 4), weights = g.alloc(rows * k * 4);
    g.route_experts({scores.get(), 0}, rows, ne, k, backend::RouteRule::softmax(true), {ids.get(), 0}, {weights.get(), 0});
    Floats all = read(g, *ids, rows * k);
    append(all, read(g, *weights, rows * k));
    return all;
}
// An expert cache's int8 step of `rows` rows under step()'s routing, 10 picks among the first 24 of 512 experts: `loaded` of the 24 in its 24 slots, expected to find every pick in one at `cover` (ExpertSlots::cover).
inline Floats slots_step(Backend& g, size_t rows, size_t loaded, double cover) {
    const size_t nin = 2560, ne = 512, k = 10, ff = 320, few = 24, entries = rows * k;
    const uint32_t q8 = quant::GGML_TYPE_Q8_0, f32 = quant::GGML_TYPE_F32;
    const Floats h = row_classes::values(rows * nin, 591);
    double hh = 0;
    for (size_t i = 0; i < nin; ++i) hh += double(h[i]) * h[i];
    Floats router(ne * nin);
    for (size_t e = 0; e < ne; ++e)
        for (size_t i = 0; i < nin; ++i) router[e * nin + i] = float(h[i] * (e < few ? 1.0 + 0.17 * double((e * 7) % few) : -10.0) / hh);
    backend::ExpertSlots slots;
    slots.slots = few, slots.n_expert = ne, slots.cover = cover;
    const size_t stride[3] = {quant::row_bytes(q8, nin, ff), quant::row_bytes(q8, nin, ff), quant::row_bytes(q8, ff, nin)};
    Bytes host[3];
    BufferPtr dst[3];
    std::vector<uint32_t> words = slots.fresh();
    for (int i = 0; i < 3; ++i) {
        const Bytes m = i < 2 ? matrix(q8, nin, few * ff, 592 + uint32_t(i)) : matrix(q8, ff, few * nin, 594);
        host[i].assign(ne * stride[i], 0);
        std::memcpy(host[i].data(), m.data(), m.size());
        dst[i] = g.alloc(few * stride[i]);
        slots.stack[i].dst = dst[i].get(), slots.stack[i].host = host[i].data(), slots.stack[i].stride = stride[i];
    }
    for (size_t e = 0; e < loaded; ++e) {
        const size_t at = few - 1 - e;
        words[1 + e] = uint32_t(at) + 1, words[slots.owner_at() + at] = uint32_t(e) + 1;
        for (int i = 0; i < 3; ++i) g.write(*dst[i], at * stride[i], host[i].data() + e * stride[i], stride[i]);
    }
    const BufferPtr state = g.alloc(words.size() * 4);
    g.write(*state, 0, words.data(), words.size() * 4);
    slots.state = {state.get(), 0}, slots.state_owner = state;
    const BufferPtr hb = held(g, h), zero = held(g, Floats(nin, 0.0f)), rb = held(g, router), gb = held(g, row_classes::values(nin, 595, 0.01f));
    const BufferPtr sg = held(g, matrix(q8, nin, ff, 596)), su = held(g, matrix(q8, nin, ff, 597)), sd = held(g, matrix(q8, ff, nin, 598));
    const BufferPtr scores = g.alloc(rows * ne * 4), ids = g.alloc(entries * 4), weights = g.alloc(entries * 4), gate = g.alloc(entries * ff * 4), up = g.alloc(entries * ff * 4), act = g.alloc(entries * ff * 4);
    const BufferPtr sgate = g.alloc(rows * ff * 4), sup = g.alloc(rows * ff * 4), sact = g.alloc(rows * ff * 4), rg = g.alloc(rows * 4), y = g.alloc(rows * nin * 4);
    std::vector<RowRun> scratch;
    const RowRun decode[1] = {{rows, 1}};
    MoeShared sh{Projection{{q8, {sg.get(), 0}}, {sgate.get(), 0}, ff}, Projection{{q8, {su.get(), 0}}, {sup.get(), 0}, ff}, {q8, {sd.get(), 0}}, {sact.get(), 0}, Projection{{f32, {gb.get(), 0}}, {rg.get(), 0}, 1}};
    MoeStep m{Projection{{f32, {rb.get(), 0}}, {scores.get(), 0}, ne}, k, backend::RouteRule::softmax(true), {ids.get(), 0}, {weights.get(), 0},
              Projection{{q8, {dst[0].get(), 0}}, {gate.get(), 0}, ff}, Projection{{q8, {dst[1].get(), 0}}, {up.get(), 0}, ff}, {q8, {dst[2].get(), 0}}, {act.get(), 0}, &sh, zero.get(), &scratch};
    m.slots = &slots;
    g.moe_step(m, {hb.get(), 0}, {y.get(), 0}, nin, rows, {decode, 1}, Dtype::int8);
    return read(g, *y, rows * nin);
}
// The cache side a call names as its first or second type, F32 or F16, an f16 side where it names none.
inline backend::KVType cache_side(int type) { return type == int(quant::GGML_TYPE_F32) ? backend::KVType::f32 : backend::KVType::f16; }
// Eight query heads over two kv heads of `dim` values, 300 prompt rows after 200 tokens of an f16 cache, or of an untyped 128-wide call the rows whose blocks of 16 are c.cols a compute unit.
// A call that names its cache sides, Vulkan's rows, runs at --dtype int8 exactly where it wants kInt8, and one that wants kFills with 32 query heads over 8 kv heads, whose paired workgroups fill every device.
inline Floats attention(Backend& g, const Call& c, size_t compute_units, size_t wave, const backend::DeviceProfile& profile) {
    // The rows stop at 32768, whose tables fit one slot of the argument ring, as those of 51200 on 128 compute units do not.
    const size_t hist = 200, dim = c.nin, rows = c.types[0] == gpu_plan::kAnyType && dim == 128 ? std::min<size_t>(32768, 16 * std::max<size_t>(1, c.cols * compute_units / 8)) : 300;
    const bool typed = c.types[0] != gpu_plan::kAnyType, fills = c.flags & gpu_plan::kFills;
    const int heads = fills ? 32 : 8, kv = heads / 4;
    // Parts of 16 or 32 rows for a call whose rows or outputs give fewer than two small blocks to one of twice the rows (kAttentionRows), each of a prompt long enough for the tile.
    // 256-wide heads have such a row on 32-lane waves alone, by their blocks of 32 rows (kAttentionWideShare); on 64 lanes the call keeps its one long prompt.
    const bool wide = dim == 256 && wave == 32 && c.nout <= gpu_shape::kAttentionWideShare;
    if (!typed && (wide || (dim == 128 && (c.rows < 20 || c.nout < 20)))) {
        const size_t each = !wide && c.rows < 20 ? 16 : 32, n = std::max<size_t>(1, rows / each), after = 40;
        return attention_tiles::run_views(g, row_classes::values(n * each * heads * dim, 561, 4.0f), row_classes::values(n * (after + each) * kv * dim, 562), row_classes::values(n * (after + each) * kv * dim, 563),
                                          std::vector<attention_tiles::Prompt>(n, {after, each, profile.attention_tile_rows}), heads, kv, int(dim));
    }
    if (typed && !(c.flags & gpu_plan::kInt8)) g.set_run_dtype(Dtype::f16, true);
    const Floats out = attention_tiles::run(g, row_classes::values(rows * heads * dim, 561, 4.0f), row_classes::values((hist + rows) * kv * dim, 562), row_classes::values((hist + rows) * kv * dim, 563),
                                            hist, rows, heads, kv, int(dim), false, cache_side(c.types[0]), cache_side(c.types[1]), true);
    g.set_run_dtype(Dtype::int8, true);
    return out;
}
// One decode row of `cols` query heads a kv head over two kv heads of `nin` values, at --dtype int8 where it wants kInt8; with kFills after the profile's attention_group_from tokens, else after 64.
inline Floats attention_group(Backend& g, const Call& c, const backend::DeviceProfile& profile) {
    const size_t hist = c.flags & gpu_plan::kFills ? std::max<size_t>(1, profile.attention_group_from) : 64, dim = c.nin;
    if (hist > 65536) return {};
    const int heads = int(2 * c.cols);
    if (!(c.flags & gpu_plan::kInt8)) g.set_run_dtype(Dtype::f16, true);
    const Floats out = attention_tiles::run(g, row_classes::values(heads * dim, 564, 4.0f), row_classes::values((hist + 1) * 2 * dim, 565), row_classes::values((hist + 1) * 2 * dim, 566),
                                            hist, 1, heads, 2, int(dim), false, cache_side(c.types[0]), cache_side(c.types[1]), true);
    g.set_run_dtype(Dtype::int8, true);
    return out;
}

// Norms of `rows` rows of n values: one writing no twin, its rows padded, then one after a 16-bit and one after an int8 product, each read by a product of that class: every output.
inline Floats norms(Backend& g, size_t rows, size_t n) {
    const uint32_t q8 = quant::GGML_TYPE_Q8_0;
    const size_t nout = 64;
    const BufferPtr x = held(g, row_classes::values(rows * (n + 32), 581)), w = held(g, row_classes::values(n, 582)), m = held(g, matrix(q8, n, nout, 583));
    const BufferPtr y = g.alloc(rows * (n + 32) * 4), p = g.alloc(rows * nout * 4);
    const WeightView weight{q8, {m.get(), 0}};
    g.rms_norm_rows({y.get(), 0}, {x.get(), 0}, {w.get(), 0}, rows, n, n + 32, 1e-6f);
    Floats all = read(g, *y, rows * (n + 32));
    const RowRun prompt[1] = {{rows, rows}};
    for (const Dtype dt : {Dtype::f16, Dtype::int8})
        for (const backend::RowRuns runs : {backend::RowRuns{}, backend::RowRuns{prompt, 1}}) {
            g.matmul(weight, {x.get(), 0}, {p.get(), 0}, n, nout, rows, runs, dt);
            g.rms_norm_rows({y.get(), 0}, {x.get(), 0}, {w.get(), 0}, rows, n, n, 1e-6f, runs);
            g.matmul(weight, {y.get(), 0}, {p.get(), 0}, n, nout, rows, runs, dt);
            append(all, read(g, *y, rows * n)), append(all, read(g, *p, rows * nout));
        }
    return all;
}
// A clip of `rows` rows of `heads` heads of dim values at half the first head's length.
inline Floats clips(Backend& g, size_t rows, size_t dim, size_t heads) {
    const Floats v = row_classes::values(rows * heads * dim, 591);
    double ss = 0;
    for (size_t i = 0; i < dim; ++i) ss += double(v[i]) * v[i];
    const BufferPtr x = held(g, v);
    g.l2_clip({backend::ClipRows{{x.get(), 0}, {}, {}, heads, dim, heads * dim, float(0.5 * std::sqrt(ss))}}, rows);
    return read(g, *x, rows * heads * dim);
}
// A query mix of one item of n held rows of dim values by two queries over `rows` rows.
inline Floats mixes(Backend& g, size_t rows, size_t dim, size_t n) {
    const size_t nq = 2;
    const BufferPtr src = held(g, row_classes::values(rows * n * dim, 601)), q = held(g, row_classes::values(nq * dim, 602)), out = g.alloc(rows * nq * dim * 4);
    g.query_mix({backend::QueryMixRows{{out.get(), 0}, {src.get(), 0}, {q.get(), 0}, n, nq}}, rows, dim, n * dim, 1e-6f);
    return read(g, *out, rows * nq * dim);
}
// A normed query mix of one item of n held rows of dim values by nq queries over `rows` rows, each query normed against its own weight, after a product at f16 and at int8 sets the twin class.
// It returns the planes and a product of each query's plane at the first row.
inline Floats normed_mixes(Backend& g, size_t rows, size_t dim, size_t n, size_t nq) {
    const uint32_t q8 = quant::GGML_TYPE_Q8_0;
    const size_t nout = 64;
    const BufferPtr src = held(g, row_classes::values(rows * n * dim, 611)), q = held(g, row_classes::values(nq * dim, 612)), norm = held(g, row_classes::values(nq * dim, 613));
    const BufferPtr w = held(g, matrix(q8, dim, nout, 614)), out = g.alloc(rows * nq * dim * 4), p = g.alloc(nq * nout * 4);
    Floats all;
    for (const Dtype dt : {Dtype::f16, Dtype::int8}) {
        g.matmul({q8, {w.get(), 0}}, {src.get(), 0}, {p.get(), 0}, dim, nout, 1, {}, dt);
        backend::QueryMixRows m{{out.get(), 0}, {src.get(), 0}, {q.get(), 0}, n, nq};
        for (size_t i = 0; i < nq; ++i) m.norm[i] = {norm.get(), i * dim};
        m.norm_eps = 1e-5f;
        g.query_mix({m}, rows, dim, n * dim, 1e-6f);
        for (size_t i = 0; i < nq; ++i) g.matmul({q8, {w.get(), 0}}, {out.get(), i * dim}, {p.get(), i * nout}, dim, nout, 1, {}, dt);
        append(all, read(g, *out, rows * nq * dim)), append(all, read(g, *p, nq * nout));
    }
    return all;
}
// A wide single-slice grouped RMS norm over `rows` rows of `groups` groups of `dim` values, standalone and with a following product at f16 and int8 for the kept twin.
inline Floats group_norms(Backend& g, size_t rows, size_t dim, size_t groups) {
    const uint32_t q8 = quant::GGML_TYPE_Q8_0;
    const size_t width = groups * dim, n = rows * width, nout = 32;
    const BufferPtr x = held(g, row_classes::values(n, 631)), w = held(g, row_classes::values(width, 632)), m = held(g, matrix(q8, width, nout, 633));
    const BufferPtr d = g.alloc(n * 4), y = g.alloc(rows * nout * 4);
    const WeightView wv{q8, {m.get(), 0}};
    g.group_rms_norm({d.get(), 0}, {x.get(), 0}, {w.get(), 0}, rows, groups, dim, 1e-6f);
    Floats all = read(g, *d, n);
    for (const Dtype dt : {Dtype::f16, Dtype::int8}) {
        g.matmul(wv, {x.get(), 0}, {y.get(), 0}, width, nout, 1, {}, dt);
        g.group_rms_norm({d.get(), 0}, {x.get(), 0}, {w.get(), 0}, rows, groups, dim, 1e-6f);
        g.matmul(wv, {d.get(), 0}, {y.get(), 0}, width, nout, rows, {}, dt);
        append(all, read(g, *d, n)), append(all, read(g, *y, rows * nout));
    }
    return all;
}
// A multi-row stream mix over `rows` rows of `streams` streams of `dim` values, with a following product at f16 and int8 for the kept twin.
inline Floats stream_mixes(Backend& g, size_t rows, size_t dim, size_t streams) {
    const uint32_t q8 = quant::GGML_TYPE_Q8_0;
    const size_t n = rows * streams * dim, out_n = rows * dim, nout = 32;
    const BufferPtr x = held(g, row_classes::values(n, 634)), gt = held(g, row_classes::values(n, 635)), m = held(g, matrix(q8, dim, nout, 636));
    const BufferPtr d = g.alloc(out_n * 4), y = g.alloc(rows * nout * 4);
    const WeightView wv{q8, {m.get(), 0}};
    Floats all;
    for (const Dtype dt : {Dtype::f16, Dtype::int8}) {
        g.matmul(wv, {x.get(), 0}, {y.get(), 0}, dim, nout, 1, {}, dt);
        g.mix_streams({d.get(), 0}, {x.get(), 0}, {gt.get(), 0}, rows, streams, dim);
        g.matmul(wv, {d.get(), 0}, {y.get(), 0}, dim, nout, rows, {}, dt);
        append(all, read(g, *d, out_n)), append(all, read(g, *y, rows * nout));
    }
    return all;
}
// A multi-row stream injection over `rows` rows of `streams` streams of `dim` values.
inline Floats stream_injects(Backend& g, size_t rows, size_t dim, size_t streams) {
    const size_t n = rows * streams * dim;
    const BufferPtr d = held(g, row_classes::values(n, 637)), b = held(g, row_classes::values(rows * dim, 638)), gt = held(g, row_classes::values(rows * streams, 639));
    g.inject_streams({d.get(), 0}, {b.get(), 0}, {gt.get(), 0}, rows, streams, dim);
    return read(g, *d, n);
}
// The expansion of `rows` rows of `streams` streams of `dim` values, in both orders of the mix, weights a row and shared, apart and in place.
inline Floats stream_expands(Backend& g, size_t rows, size_t dim, size_t streams) {
    const size_t n = rows * streams * dim;
    const BufferPtr x = held(g, row_classes::values(n, 644)), f = held(g, row_classes::values(rows * dim, 645)), post = held(g, row_classes::values(rows * streams, 646)), comb = held(g, row_classes::values(rows * streams * streams, 647));
    const BufferPtr d = g.alloc(n * 4);
    Floats all;
    for (const auto order : {backend::CombOrder::source_dest, backend::CombOrder::dest_source})
        for (const auto weights : {backend::HcWeights::per_row, backend::HcWeights::shared}) {
            g.hc_expand({d.get(), 0}, {f.get(), 0}, {x.get(), 0}, {post.get(), 0}, {comb.get(), 0}, rows, streams, dim, order, weights);
            append(all, read(g, *d, n));
        }
    g.hc_expand({x.get(), 0}, {f.get(), 0}, {x.get(), 0}, {post.get(), 0}, {comb.get(), 0}, rows, streams, dim, backend::CombOrder::dest_source);
    append(all, read(g, *x, n));
    return all;
}
// The collapse and norm of `rows` rows of `streams` streams of `dim` values, weights a row and shared, with a following product at f16 and int8 for the kept twin where the row is whole blocks.
inline Floats stream_norms(Backend& g, size_t rows, size_t dim, size_t streams) {
    const uint32_t q8 = quant::GGML_TYPE_Q8_0;
    const size_t n = rows * dim, nout = 32;
    const BufferPtr x = held(g, row_classes::values(n * streams, 648)), pre = held(g, row_classes::values(rows * streams, 649)), w = held(g, row_classes::values(dim, 650));
    const BufferPtr d = g.alloc(n * 4), y = g.alloc(rows * nout * 4), m = dim % 32 ? nullptr : held(g, matrix(q8, dim, nout, 660));
    Floats all;
    for (const auto weights : {backend::HcWeights::per_row, backend::HcWeights::shared})
        for (const Dtype dt : {Dtype::f16, Dtype::int8}) {
            if (m) g.matmul({q8, {m.get(), 0}}, {x.get(), 0}, {y.get(), 0}, dim, nout, 1, {}, dt);
            g.hc_collapse_norm({d.get(), 0}, {x.get(), 0}, {pre.get(), 0}, {w.get(), 0}, rows, streams, dim, 1e-6f, weights);
            append(all, read(g, *d, n));
            if (!m) continue;
            g.matmul({q8, {m.get(), 0}}, {d.get(), 0}, {y.get(), 0}, dim, nout, rows, {}, dt);
            append(all, read(g, *y, rows * nout));
        }
    return all;
}
// Grouped norms of `rows` prompt rows of two groups of nin / 2 values into F32 products of nout outputs, `items` of them in one list call: the products.
inline Floats norm_products(Backend& g, size_t rows, size_t nin, size_t nout, size_t items) {
    const BufferPtr x = held(g, row_classes::values(items * rows * nin, 641)), w = held(g, row_classes::values(nin * nout, 642)), nw = held(g, row_classes::values(nin, 643));
    const BufferPtr d = g.alloc(items * rows * nin * 4), y = g.alloc(items * rows * nout * 4);
    std::vector<backend::NormRows> its;
    for (size_t i = 0; i < items; ++i) its.push_back(backend::NormRows{{d.get(), i * rows * nin}, {x.get(), i * rows * nin}, {}, {{quant::GGML_TYPE_F32, {w.get(), 0}}, {y.get(), i * rows * nout}, nout, Dtype::f16}});
    g.group_rms_norm(its.data(), items, {nw.get(), 0}, rows, 2, nin / 2, 1e-6f);
    return read(g, *y, items * rows * nout);
}
// The norm-ropes of `rows` rows after 5 positions with the KV write into an f16 cache, q of `heads` - 2 heads and k of 2 heads `dim` wide: q, k and the rows' cache bytes.
// With `partial`, q of 4 heads read at twice its width, one k head, 2 indexer heads `iq` wide where iq is not 0 and auxiliary rows `aux` wide, rotating 64 values, the indexer heads and auxiliary rows too.
inline Floats rope_writes(Backend& g, size_t rows, size_t dim, size_t heads, bool partial, size_t iq, size_t aux) {
    const size_t length = 5, bt = g.kv_layout().block_tokens, n_head = partial ? 4 : heads - 2, n_kv = partial ? 1 : 2, n_iq = iq ? 2 : 0, half = partial ? 32 : dim / 2;
    std::vector<int32_t> map(backend::blocks_for(length + rows, bt));
    for (size_t i = 0; i < map.size(); ++i) map[i] = int32_t(i);
    const auto st = aux ? g.kv_alloc(1, n_kv, dim, map.size() * bt, KVType::f16, KVType::f16, {aux}, {backend::AuxiliaryPool{4, aux}}) : g.kv_alloc(1, n_kv, dim, map.size() * bt, KVType::f16, KVType::f16);
    const KVView view{st.get(), map.data(), map.size(), length, rows};
    std::vector<uint32_t> pos(rows);
    for (size_t r = 0; r < rows; ++r) pos[r] = uint32_t(length + r);
    const size_t qw = n_head * dim, kvw = n_kv * dim;
    const BufferPtr src = held(g, row_classes::values(rows * qw * (partial ? 2 : 1), 651, 3.0f)), q = partial ? g.alloc(rows * qw * 4) : src, k = held(g, row_classes::values(rows * kvw, 652, 3.0f));
    const BufferPtr v = held(g, row_classes::values(rows * kvw, 653)), nw = held(g, row_classes::values(std::max(dim, iq), 654)), ix = held(g, row_classes::values(std::max<size_t>(1, rows * n_iq * iq), 655, 3.0f));
    const BufferPtr cos = held(g, row_classes::values((length + rows) * half, 656)), sin = held(g, row_classes::values((length + rows) * half, 657)), ax = held(g, row_classes::values(std::max<size_t>(1, rows * aux), 658));
    if (partial) {
        const Backend::NormRopeKvAux a{{q.get(), 0}, {src.get(), 0}, 2 * qw, 2 * dim, n_head, dim, {nw.get(), 0}, {k.get(), 0}, {v.get(), 0}, n_kv, {nw.get(), 0},
                                       n_iq ? Slice{ix.get(), 0} : Slice{}, n_iq, iq, n_iq ? CSlice{nw.get(), 0} : CSlice{}, aux ? CSlice{ax.get(), 0} : CSlice{}, 2 * half, 1e-6f,
                                       {cos.get(), 0}, {sin.get(), 0}, pos.data(), backend::RopeStreams{}};
        g.norm_rope_kv_aux(a, rows, 0, &view, 1);
    } else {
        g.norm_rope_kv({q.get(), 0}, qw, n_head, {nw.get(), 0}, {k.get(), 0}, {v.get(), 0}, kvw, n_kv, {nw.get(), 0}, {{cos.get(), 0}, {sin.get(), 0}, half, pos.data(), 1e-6f}, rows, 0, &view, 1);
    }
    Floats all = read(g, *q, rows * qw);
    append(all, read(g, *k, rows * kvw));
    if (n_iq) append(all, read(g, *ix, rows * n_iq * iq));
    // The cache's bytes of the rows written alone, as the kernels place them, since the rest of a block holds what its memory held.
    const auto* bs = dynamic_cast<const backend::BlockKVStorage*>(st.get());
    if (!bs) return {};
    const size_t side = bs->k_block_bytes(0) / (n_kv * bt * dim);
    for (const backend::Buffer* buf : {bs->k_buffer(0).get(), bs->v_buffer(0).get(), aux ? bs->auxiliary_buffer(0).get() : nullptr}) {
        if (!buf) continue;
        Bytes b(buf->size());
        g.read(*buf, 0, b.data(), b.size());
        const bool a = aux && buf == bs->auxiliary_buffer(0).get();
        for (size_t r = 0; r < rows; ++r) {
            const size_t blk = size_t(map[(length + r) / bt]), slot = (length + r) % bt;
            for (size_t h = 0; h < (a ? 1 : n_kv); ++h) {
                const size_t at = a ? (blk * (bs->auxiliary_block_bytes(0) / 4) + slot * aux) * 4 : ((blk * n_kv + h) * bt + slot) * dim * side, n = a ? aux * 4 : dim * side;
                Floats f((n + 3) / 4, 0.0f);
                std::memcpy(f.data(), b.data() + at, n);
                append(all, f);
            }
        }
    }
    return all;
}
// Gate mix items with their down steps at one row, n items of width E at rank 64, one mixed in place and more normed into one out, after a product at f16 and at int8 sets the twin class: low rows, outs and the outs' products.
inline Floats gates(Backend& g, size_t n, size_t E) {
    const uint32_t q8 = quant::GGML_TYPE_Q8_0, f32 = quant::GGML_TYPE_F32;
    const size_t R = 64, nout = 64;
    const bool normed = n > 1;
    const RowRun run[1] = {{1, 1}};
    const BufferPtr m = held(g, row_classes::values(n * E, 631)), down = held(g, row_classes::values(n * 2 * E * R, 632, 0.01f)), fw = held(g, row_classes::values(n * E * R, 633, 0.1f));
    const BufferPtr gw = held(g, row_classes::values(n * E * R, 634, 0.1f)), norm = held(g, row_classes::values(n * E, 635)), ones = held(g, Floats(2 * E, 1.0f)), w = held(g, matrix(q8, E, nout, 636));
    const BufferPtr scratch = g.alloc(2 * E * 4), low = g.alloc(n * R * 4), fg = g.alloc(2 * n * E * 4), out = g.alloc(n * E * 4), p = g.alloc(n * nout * 4);
    Floats all;
    for (const Dtype dt : {Dtype::f16, Dtype::int8}) {
        const BufferPtr h = held(g, row_classes::values(n * E, 630));
        g.matmul({q8, {w.get(), 0}}, {m.get(), 0}, {p.get(), 0}, E, nout, 1, {run, 1}, dt);
        std::vector<GateMixItem> its;
        for (size_t i = 0; i < n; ++i) {
            const Slice o = normed ? Slice{out.get(), i * E} : Slice{h.get(), i * E};
            const CSlice hs = normed ? CSlice{h.get(), i * E} : CSlice(o);
            GateMixItem it{o, hs, {m.get(), i * E}, {fg.get(), 2 * i * E}, {fg.get(), (2 * i + 1) * E}, normed ? CSlice{norm.get(), i * E} : CSlice{}};
            it.forget = Projection{{f32, {fw.get(), i * E * R}}, {fg.get(), 2 * i * E}, E}, it.forget.in = {low.get(), i * R};
            it.gain = Projection{{f32, {gw.get(), i * E * R}}, {fg.get(), (2 * i + 1) * E}, E}, it.gain.in = {low.get(), i * R};
            it.rank = R, it.dtype = dt;
            it.down = backend::NormRows{{scratch.get(), 0}, hs, {{m.get(), i * E}, 1, E, E}, {{f32, {down.get(), i * 2 * E * R}}, {low.get(), i * R}, R, dt}};
            it.down_w = {ones.get(), 0};
            its.push_back(it);
        }
        if (normed) g.tanh_gate_mix({its[0], its[1], its[2]}, 1, E, E, E, E, {run, 1}, 1e-6f);
        else g.tanh_gate_mix({its[0]}, 1, E, E, E, E, {run, 1}, 1e-6f);
        for (size_t i = 0; normed && i < n; ++i) g.matmul({q8, {w.get(), 0}}, {out.get(), i * E}, {p.get(), i * nout}, E, nout, 1, {run, 1}, dt);
        append(all, read(g, *low, n * R)), append(all, read(g, normed ? *out : *h, n * E));
        if (normed) append(all, read(g, *p, n * nout));
    }
    return all;
}
// A gate mix of `rows` prompt rows, n items of width E with wide F32 forget and gain of rank R, one mixed in place or more normed into one out, at f16 and int8.
// It returns the outs and the normed outs' products.
inline Floats tile_mixes(Backend& g, size_t rows, size_t R, size_t E, size_t n) {
    const uint32_t q8 = quant::GGML_TYPE_Q8_0, f32 = quant::GGML_TYPE_F32;
    const size_t nout = 64, plane = rows * E;
    const bool normed = n > 1;
    const RowRun run[1] = {{rows, rows}};
    const BufferPtr m = held(g, row_classes::values(n * plane, 641)), low = held(g, row_classes::values(n * rows * R, 642)), fw = held(g, row_classes::values(n * E * R, 643, 0.1f));
    const BufferPtr gw = held(g, row_classes::values(n * E * R, 644, 0.1f)), norm = held(g, row_classes::values(n * E, 645)), w = held(g, matrix(q8, E, nout, 646));
    const BufferPtr fg = g.alloc(2 * n * plane * 4), out = g.alloc(n * plane * 4), p = g.alloc(n * rows * nout * 4);
    Floats all;
    for (const Dtype dt : {Dtype::f16, Dtype::int8}) {
        const BufferPtr h = held(g, row_classes::values(n * plane, 640));
        g.matmul({q8, {w.get(), 0}}, {m.get(), 0}, {p.get(), 0}, E, nout, rows, {run, 1}, dt);
        std::vector<GateMixItem> its;
        for (size_t i = 0; i < n; ++i) {
            const Slice o = normed ? Slice{out.get(), i * plane} : Slice{h.get(), i * plane};
            const CSlice hs = normed ? CSlice{h.get(), i * plane} : CSlice(o);
            GateMixItem it{o, hs, {m.get(), i * plane}, {fg.get(), 2 * i * plane}, {fg.get(), (2 * i + 1) * plane}, normed ? CSlice{norm.get(), i * E} : CSlice{}};
            it.forget = Projection{{f32, {fw.get(), i * E * R}}, {fg.get(), 2 * i * plane}, E}, it.forget.in = {low.get(), i * rows * R};
            it.gain = Projection{{f32, {gw.get(), i * E * R}}, {fg.get(), (2 * i + 1) * plane}, E}, it.gain.in = {low.get(), i * rows * R};
            it.forget.weight.wide = it.gain.weight.wide = true;
            it.rank = R, it.dtype = dt;
            its.push_back(it);
        }
        if (normed) g.tanh_gate_mix({its[0], its[1], its[2]}, rows, E, E, E, E, {run, 1}, 1e-6f);
        else g.tanh_gate_mix({its[0]}, rows, E, E, E, E, {run, 1}, 1e-6f);
        for (size_t i = 0; normed && i < n; ++i) g.matmul({q8, {w.get(), 0}}, {out.get(), i * plane}, {p.get(), i * rows * nout}, E, nout, rows, {run, 1}, dt);
        append(all, read(g, normed ? *out : *h, n * plane));
        if (normed) append(all, read(g, *p, n * rows * nout));
    }
    return all;
}
// The relative prompt tile at `ratio` query heads a kv head, two kv heads 128 wide with 16 relative values and a sink: 300 rows, 45 after them whose last tile is short, a 64-row window, and 16384 positions.
// `shift` floats move the output off its buffer's start, which an output off 16 bytes needs, and with `bad` the first three cases alone run, token `at` holding it in its keys and values.
inline Floats rel_tiles(Backend& g, size_t ratio, size_t shift = 0, size_t at = 0, float bad = 0.0f) {
    if (!ratio) return {};
    const size_t D = 128, R = 16, kv = 2, heads = kv * ratio, QD = heads * D, KD = kv * D, ring = 16384;
    const std::unique_ptr<backend::StateStorage> store = g.state_alloc(1, 1, StateShape{}, {ring * 2 * KD});
    const std::unique_ptr<backend::KVStorage> pool = g.kv_alloc(1, 0, 0, (ring + 127) / 64 * 64, KVType::f32, KVType::f32, {0}, {{1, 2 * KD}});
    std::vector<int32_t> blocks;
    for (size_t b = 0; b < pool->max_blocks(); ++b) blocks.push_back(int32_t(b));
    struct Case {
        size_t hist, n, window, extent;
    };
    Floats all;
    for (const Case& c : {Case{0, 300, 0, 200}, Case{300, 45, 0, 1024}, Case{0, 200, 64, 64}, Case{0, 16384, 0, 1024}}) {
        const size_t all_rows = c.hist + c.n;
        if (bad != 0.0f && all_rows == ring) continue;
        Floats keys = row_classes::values(all_rows * KD, 651), vals = row_classes::values(all_rows * KD, 652);
        if (!std::isfinite(bad) && at < all_rows)
            for (size_t e = 0; e < KD; ++e) keys[at * KD + e] = vals[at * KD + e] = e & 1 ? -bad : bad;
        const BufferPtr q = held(g, row_classes::values(all_rows * QD, 650)), k = held(g, keys), v = held(g, vals);
        const BufferPtr rel = held(g, row_classes::values(all_rows * heads * R, 653)), table = held(g, row_classes::values(R * c.extent, 654, 0.1f)),
                        sink = held(g, row_classes::values(all_rows * heads, 655));
        const BufferPtr out = g.alloc((all_rows * QD + shift) * 4);
        // A ring needs a window, so the calls without one read the pool, as a full-attention layer does; a history goes to the pool through a prompt call of its own first.
        const auto call = [&](size_t length, size_t n, size_t at) {
            const RowRun runs[1] = {{n, n}};
            const StateView view{store.get(), 0, 0, length, n};
            KVView w{pool.get(), blocks.data(), blocks.size(), length, n};
            w.extent = n;
            g.attention_rel_sink({out.get(), at * QD + shift}, {q.get(), at * QD}, {k.get(), at * KD}, {v.get(), at * KD}, {rel.get(), at * heads * R}, {table.get(), 0},
                                 {sink.get(), at * heads}, heads, kv, D, R, c.extent, c.window, 1.0f / std::sqrt(float(D)), 0, c.window ? &view : nullptr, c.window ? nullptr : &w, 1, 0,
                                 c.window ? ring : 0, {runs, 1});
        };
        if (c.hist) call(0, c.hist, 0);
        call(c.hist, c.n, c.hist);
        append(all, read(g, *out, (c.hist + c.n) * QD + shift));
    }
    return all;
}
// What an inf or NaN token breaks of the relative tile's rows that do not see it: rows before it, and rows a 64-row window has left it behind; empty where it breaks none and reaches its own row.
inline std::string rel_unseen(Backend& g, size_t ratio) {
    const size_t QD = 2 * ratio * 128;
    const Floats clean = rel_tiles(g, ratio, 0, 0, 1.0f);
    for (const size_t at : {size_t(37), size_t(150), size_t(320)})
        for (const float bad : {INFINITY, std::nanf("")}) {
            const Floats got = rel_tiles(g, ratio, 0, at, bad);
            size_t row = 0;
            for (const auto& [rows, window] : {std::pair<size_t, size_t>{300, 0}, {345, 0}, {200, 64}}) {
                bool own = at >= rows;
                for (size_t r = 0; r < rows; ++r, ++row) {
                    const bool sees = r >= at && (!window || r < at + window);
                    if (!sees && std::memcmp(&got[row * QD], &clean[row * QD], QD * 4)) return "row " + std::to_string(r) + " of " + std::to_string(rows) + " changes with token " + std::to_string(at) + " that it does not see";
                    if (r == at) own = std::any_of(&got[row * QD], &got[row * QD] + QD, [](float x) { return !std::isfinite(x); });
                }
                if (!own) return "token " + std::to_string(at) + " does not reach its own row of " + std::to_string(rows);
            }
        }
    return "";
}
// The gated delta rule over `views` views of nq rows each at 8 V heads of dv values over 4 K heads of 128, from a held state: the outputs, then the state, and a 3-step delta product where the backend supports it.
inline Floats rules(Backend& g, size_t views, size_t nq, size_t dv) {
    auto one = [&](size_t steps, float floor) {
        const StateShape sh{4, 8, 128, dv, steps};
        const size_t rows = views * nq;
        auto st = g.state_alloc(1, views, sh);
        const Floats s0 = row_classes::values(views * sh.slot_floats(), 611 + uint32_t(steps), 0.1f), dt = row_classes::values(2 * sh.v_heads, 614 + uint32_t(steps), 0.1f);
        g.write(st->layer(0), 0, s0.data(), s0.size() * 4);
        const BufferPtr u = held(g, row_classes::values(rows * sh.channels(), 612 + uint32_t(steps), 0.5f)),
                        ab = held(g, row_classes::values(rows * (1 + steps) * sh.v_heads, 613 + uint32_t(steps))), a = held(g, dt);
        const BufferPtr out = g.alloc(rows * sh.v_heads * dv * 4);
        std::vector<StateView> vs;
        for (size_t v = 0; v < views; ++v) vs.push_back(StateView{st.get(), v, v, 5, nq});
        g.gated_delta_rule({out.get(), 0}, {u.get(), 0}, {ab.get(), 0}, {ab.get(), rows * sh.v_heads}, {a.get(), 0}, {a.get(), sh.v_heads}, 0, vs.data(), views, floor);
        Floats r = read(g, *out, rows * sh.v_heads * dv);
        append(r, read(g, st->layer(0), s0.size()));
        return r;
    };
    Floats all = one(1, -std::numeric_limits<float>::infinity());
    if (g.implements(backend::Op::delta_product)) append(all, one(3, -3.0f));
    return all;
}
// A fused delta step of `views` views of nq rows each at hk K heads of kd and hv V heads of vd, Q8_0 projections and F32 alpha and beta: the output, then the state.
inline Floats deltas(Backend& g, size_t views, size_t nq, size_t hk, size_t hv, size_t kd, size_t vd) {
    const StateShape sh{hk, hv, kd, vd};
    const size_t rows = views * nq, C = sh.channels(), V = hv * vd, E = 256;
    auto st = g.state_alloc(1, views, sh);
    const Floats s0 = row_classes::values(views * sh.slot_floats(), 621, 0.1f);
    g.write(st->layer(0), 0, s0.data(), s0.size() * 4);
    Floats a = row_classes::values(hv, 626, 1.0f);
    for (float& v : a) v = -std::fabs(v) - 0.05f;
    const BufferPtr qkv = held(g, matrix(quant::GGML_TYPE_Q8_0, E, C, 622)), gate = held(g, matrix(quant::GGML_TYPE_Q8_0, E, V, 623)), al = held(g, row_classes::values(hv * E, 624, 0.02f)),
                    be = held(g, row_classes::values(hv * E, 625, 0.02f)), ap = held(g, a), dt = held(g, row_classes::values(hv, 627, 0.5f)), nw = held(g, row_classes::values(vd, 628, 1.0f)),
                    cw = held(g, row_classes::values(C * 4, 629, 0.5f)), x = held(g, row_classes::values(rows * E, 630, 1.0f));
    const BufferPtr raw = g.alloc(rows * C * 4), conv = g.alloc(rows * C * 4), gt = g.alloc(rows * V * 4), abo = g.alloc(2 * rows * hv * 4), out = g.alloc(rows * V * 4);
    const backend::DeltaStep d{Projection{{quant::GGML_TYPE_Q8_0, {qkv.get(), 0}}, {raw.get(), 0}, C}, Projection{{quant::GGML_TYPE_Q8_0, {gate.get(), 0}}, {gt.get(), 0}, V},
                               Projection{{quant::GGML_TYPE_F32, {al.get(), 0}}, {abo.get(), 0}, hv}, Projection{{quant::GGML_TYPE_F32, {be.get(), 0}}, {abo.get(), rows * hv}, hv},
                               {cw.get(), 0}, {ap.get(), 0}, {dt.get(), 0}, {nw.get(), 0}, {conv.get(), 0}, {out.get(), 0}, 1e-6f, backend::NormGate::silu};
    std::vector<StateView> vs;
    std::vector<RowRun> runs;
    for (size_t v = 0; v < views; ++v) vs.push_back(StateView{st.get(), v, v, 3, nq}), runs.push_back(RowRun{(v + 1) * nq, 3 + nq});
    g.delta_step(d, {x.get(), 0}, E, rows, 0, vs.data(), views, backend::RowRuns{runs.data(), views}, Dtype::int8);
    Floats all = read(g, *out, rows * V);
    append(all, read(g, st->layer(0), s0.size()));
    return all;
}
// A delta step whose products already ran, `views` views at 6 heads of kd by vd, the first of nq rows and each next of 3 fewer down to 1: fresh and held states, one to four steps, in place and into another slot, with a floor that binds.
// The output, a product that reads its twin right after the step, at int8 or at f16, then the state.
inline Floats product_steps(Backend& g, size_t views, size_t nq, size_t kd, size_t vd) {
    Floats all;
    uint32_t seed = 670;
    const auto view_rows = [&](size_t v) { return nq > 3 * v ? nq - 3 * v : size_t(1); };
    size_t rows = 0;
    for (size_t v = 0; v < views; ++v) rows += view_rows(v);
    for (const size_t steps : {size_t(1), size_t(2), size_t(3), size_t(4)})
        for (const size_t length : {size_t(0), size_t(1), size_t(2), size_t(7)}) {
            const StateShape sh{6, 6, kd, vd, steps};
            const size_t H = 6, C = sh.channels(), V = H * vd;
            seed += 10;
            auto st = g.state_alloc(1, 2 * views, sh);
            const Floats s0 = row_classes::values(2 * views * sh.slot_floats(), seed, 0.1f);
            g.write(st->layer(0), 0, s0.data(), s0.size() * 4);
            const BufferPtr raw = held(g, row_classes::values(rows * C, seed + 1, 0.5f)), gate = held(g, row_classes::values(rows * V, seed + 2)), al = held(g, row_classes::values(rows * H, seed + 3)),
                            be = held(g, row_classes::values(rows * steps * H, seed + 4)), ap = held(g, row_classes::values(2 * H, seed + 5, 0.5f)), nw = held(g, row_classes::values(V, seed + 6)),
                            cw = held(g, row_classes::values(C * 4, seed + 7, 0.5f));
            const BufferPtr conv = g.alloc(rows * C * 4), out = g.alloc(rows * V * 4);
            // A first product sets the kind of twin the step leaves, and an allocation after the step would drop that twin.
            const BufferPtr reads = held(g, matrix(quant::GGML_TYPE_Q8_0, V, 32, seed + 8)), y = g.alloc(rows * 32 * 4);
            const Dtype dt = steps == 3 ? Dtype::f16 : Dtype::int8;
            g.matmul({quant::GGML_TYPE_Q8_0, {reads.get(), 0}}, {gate.get(), 0}, {y.get(), 0}, V, 32, rows, {}, dt);
            const backend::DeltaStep d{{{}, {raw.get(), 0}, C}, {{}, {gate.get(), 0}, V}, {{}, {al.get(), 0}, H}, {{}, {be.get(), 0}, steps * H}, {cw.get(), 0}, {ap.get(), 0}, {ap.get(), H},
                                       {nw.get(), 0}, {conv.get(), 0}, {out.get(), 0}, 1e-6f, backend::NormGate::silu_first, length == 7 ? -0.5f : -std::numeric_limits<float>::infinity(), true};
            std::vector<StateView> vs;
            std::vector<RowRun> runs;
            for (size_t v = 0, end = 0; v < views; ++v) {
                const size_t n = view_rows(v);
                vs.push_back(StateView{st.get(), v, length == 2 ? v + views : v, length, n}), runs.push_back(RowRun{end += n, length + n});
            }
            g.delta_step(d, {raw.get(), 0}, C, rows, 0, vs.data(), views, backend::RowRuns{runs.data(), views}, Dtype::int8);
            g.matmul({quant::GGML_TYPE_Q8_0, {reads.get(), 0}}, {out.get(), 0}, {y.get(), 0}, V, 32, rows, backend::RowRuns{runs.data(), views}, dt);
            append(all, read(g, *out, rows * V));
            append(all, read(g, *y, rows * 32));
            append(all, read(g, st->layer(0), s0.size()));
        }
    return all;
}

// The down stack runs once per expert pick. Cover both short and long groups on the tile call.
inline Floats expert_down(Backend& g, Op op, const Call& c) {
    constexpr uint32_t q8 = quant::GGML_TYPE_Q8_0;
    constexpr size_t nin = 640, nout = 2560, ne = 512, picks = 10;
    if (op == Op::moe_down) return step(g, q8, q8, q8, c.rows, nout, nin, picks, ne, false, Dtype::int8, true, true);
    const size_t entries = op == Op::repack ? picks : c.rows, rows = entries / picks;
    const BufferPtr w = expert_stack(g, q8, nin, nout, 551), x = held(g, row_classes::values(entries * nin, 552));
    const BufferPtr y = held(g, Floats(rows * nout, 0.125f)), ids = g.alloc(entries * 4);
    const BufferPtr weight = held(g, row_classes::values(entries, 553));
    std::vector<uint32_t> index(entries);
    for (size_t i = 0; i < entries; ++i) index[i] = uint32_t((ne - 1 + i % picks + (i / picks) % 12) % ne);
    g.write(*ids, 0, index.data(), entries * 4);
    const Backend::Routing routing{{ids.get(), 0}, {weight.get(), 0}, picks, ne};
    const WeightView stack{q8, {w.get(), 0}};
    (void)g.repack_experts(stack, {}, nin, nout, ne, picks);
    const RowRun run{rows, rows};
    g.matmul_experts_add(stack, {x.get(), 0}, {y.get(), 0}, nin, nout, rows, routing, {&run, op == Op::routed_tile ? size_t(1) : size_t(0)}, Dtype::int8, nullptr);
    return read(g, *y, rows * nout);
}

// Row calls cover single and grouped readers. A prompt also exercises the stream and tile readers.
inline Floats expert_pair(Backend& g, Op op, const Call& c) {
    constexpr uint32_t q8 = quant::GGML_TYPE_Q8_0;
    constexpr size_t nin = 2560, ff = 640, ne = 512, picks = 10;
    const uint32_t type = uint32_t(c.types[0]);
    const uint32_t down = type == q8 ? q8 : quant::GGML_TYPE_Q5_1;
    if (op == Op::moe_up) return step(g, type, down, q8, c.rows, nin, ff, picks, ne, false, Dtype::int8, true);
    const size_t entries = op == Op::repack ? picks : c.rows, rows = entries / picks;
    const BufferPtr wg = expert_stack(g, type, nin, ff, 561), wu = expert_stack(g, type, nin, ff, 562);
    const BufferPtr x = held(g, row_classes::values(rows * nin, 563)), ids = g.alloc(entries * 4);
    const BufferPtr gate = g.alloc(entries * ff * 4), up = g.alloc(entries * ff * 4);
    std::vector<uint32_t> index(entries);
    // At 128 rows the initial pattern gives expert 8 exactly 108 picks.
    for (size_t i = 0; i < entries; ++i) index[i] = uint32_t((ne - 1 + i % picks + (i / picks) % 12) % ne);
    // Move 66 of those picks into groups of 1, 32, 16 and 17 for Q4_K.
    // Weights repeat every 16 experts, so choose weights absent from the row.
    if (type == quant::GGML_TYPE_Q4_K && op == Op::routed_tile && rows == 128) {
        size_t first = 0, second = 0;
        for (size_t i = 0; i < entries; ++i) {
            if (index[i] != 8) continue;
            if ((i / picks) % 12 < 5) {
                if (++first <= 33) index[i] = first == 1 ? 29 : 30;
            } else if (++second <= 33) index[i] = second <= 16 ? 34 : 35;
        }
    }
    g.write(*ids, 0, index.data(), entries * 4);
    const Backend::Routing routing{{ids.get(), 0}, {}, picks, ne};
    MoeStep m{};
    m.k = picks;
    m.gate = Projection{{type, {wg.get(), 0}}, {gate.get(), 0}, ff};
    m.up = Projection{{type, {wu.get(), 0}}, {up.get(), 0}, ff};
    (void)g.repack_experts(m.gate.weight, m.up.weight, nin, ff, ne, picks);
    if (op == Op::routed_glu) {
        const BufferPtr act = g.alloc(entries * ff * 4);
        m.act = {act.get(), 0};
        g.moe_act(m, {x.get(), 0}, nin, rows, routing, {}, Dtype::int8);
        return read(g, *act, entries * ff);
    }
    const RowRun run{rows, rows};
    g.matmul_experts({m.gate, m.up}, {x.get(), 0}, nin, rows, routing, {&run, op == Op::routed_tile ? size_t(1) : size_t(0)}, Dtype::int8);
    Floats all = read(g, *gate, entries * ff);
    append(all, read(g, *up, entries * ff));
    return all;
}

// A listed call run through the backend's own op; empty where no real call has its numbers: a quantized width that is not whole blocks, or a prompt the 8-bit tiles leave to the rows or split.
inline Floats run(Backend& g, Op op, const Call& c, const Hooks& h) {
    if (c.layout == gpu_plan::kLayoutExp80 || c.layout == gpu_plan::kLayoutQ4Pair) return expert_pair(g, op, c);
    if (c.layout == gpu_plan::kLayoutExp20) return expert_down(g, op, c);
    if (c.layout == gpu_plan::kLayoutMxfp4Planar4) {
        constexpr uint32_t mx = quant::GGML_TYPE_MXFP4;
        const size_t nin = c.nin, nout = c.nout, ne = op == Op::repack ? c.rows : 16, picks = 4;
        const Bytes raw = matrix(mx, nin, ne * nout, 571);
        const BufferPtr w = g.alloc(raw.size());
        g.write(*w, 0, raw.data(), raw.size());
        const WeightView stack{mx, {w.get(), 0}};
        (void)g.repack_experts(stack, {}, nin, nout, ne, 0);
        Floats all;
        // Decode rows take the one-entry reader at 4 entries of the 16 experts, groups of two at 12 and groups of four at 48.
        for (const size_t rows : op == Op::routed_rows ? std::vector<size_t>{1, 3, 12} : std::vector<size_t>{op == Op::repack ? size_t(1) : size_t(64)}) {
            const size_t entries = rows * picks;
            const BufferPtr x = held(g, row_classes::values(rows * nin, 572));
            const BufferPtr y = g.alloc(entries * nout * 4), ids = g.alloc(entries * 4);
            const BufferPtr weight = held(g, Floats(entries, 0.25f));
            std::vector<uint32_t> index(entries);
            for (size_t i = 0; i < entries; ++i) index[i] = uint32_t((i * 7 + (i / picks) * 3) % ne);
            g.write(*ids, 0, index.data(), entries * 4);
            const Backend::Routing routing{{ids.get(), 0}, {weight.get(), 0}, picks, ne};
            const RowRun run{rows, op == Op::routed_tile ? rows : size_t(1)};
            const Projection pr{stack, {y.get(), 0}, nout};
            g.matmul_experts({pr}, {x.get(), 0}, nin, rows, routing, {&run, 1}, Dtype::int8);
            append(all, read(g, *y, entries * nout));
        }
        return all;
    }
    const uint32_t t = uint32_t(c.types[0]);
    const bool marked = c.layout != 0;
    const size_t rows = c.rows, nin = c.nin, nout = c.nout, compute_units = h.caps.compute_units;
    const auto splits = [&] { return backend::split_blocks(h.profile, h.caps, (nout + 63) / 64 * ((std::min<size_t>(rows, 512) + 63) / 64), nin / 32) < nin / 32; };
    switch (op) {
        case Op::rows_place: {
            const size_t outs = c.flags & (gpu_plan::kManyOutputs | gpu_plan::kFewOutputs) ? nout * compute_units / 60 : nout;
            // A Q8_0 row is a 16-bit row unless it wants the int8 flag, which no ROCm or CUDA row of the op does.
            Floats all = product(g, t, nin, outs, 1, 1, t == quant::GGML_TYPE_Q8_0 && !(c.flags & gpu_plan::kInt8) ? Dtype::f16 : Dtype::int8, false);
            // Q4_K's rows also as four projections, whose pair build is asked before their two launches (rows_pair).
            if (t == quant::GGML_TYPE_Q4_K) append(all, quarters(g, t, nin, outs));
            return all;
        }
        // A case with the bf16 flag runs at --dtype bf16, and one with kFills, Vulkan's tile rows, as one prompt of the rows.
        // Its outputs of 128 or more grow until the 128-square tiles give every compute unit one, as the backend's wide_tile_fits asks.
        case Op::rows_staged: {
            const bool fills = c.flags & gpu_plan::kFills;
            const size_t outs = fills && nout >= 128 ? std::max(nout, 128 * ((compute_units + (rows + 127) / 128 - 1) / ((rows + 127) / 128))) : nout;
            return product(g, t, nin, outs, rows, fills ? rows : 1, c.flags & gpu_plan::kBF16 ? Dtype::bf16 : Dtype::f32, false);
        }
        case Op::prompt_tile: {
            // A row of the 8-bit tiles wants the int8 flag; the matrix tile's row is the 16-bit tile's and takes a split call too.
            const bool int8 = c.flags & gpu_plan::kInt8;
            return nin % 256 || rows < 16 || (int8 && splits()) ? Floats{} : product(g, t, nin, nout, rows, rows, int8 ? Dtype::int8 : Dtype::f16, marked);
        }
        case Op::repack: {
            if (t == quant::GGML_TYPE_F32 && rows > gpu_plan::kRouteBF16Experts) return route(g, t, nin, rows, 10, true);
            if (t == quant::GGML_TYPE_F32) return step(g, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q8_0, 1, nin, 64, 8, 256, true);
            if (t == quant::GGML_TYPE_Q8_0) return product(g, t, nin, rows, 64, 64, Dtype::int8, true);
            // Each reader of the records: one to sixteen columns and a prompt, each on a matrix of its own marked as a load marks it.
            Floats all;
            for (const size_t cols : {1, 2, 4, 8, 16, 64}) append(all, product(g, t, nin, rows, cols, cols == 64 ? cols : 1, Dtype::int8, true));
            return all;
        }
        case Op::moe_route: return step(g, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q8_0, rows, nin, 64, 8, nout, marked);
        case Op::moe_up:
            if (t == quant::GGML_TYPE_Q4_K) return step(g, t, quant::GGML_TYPE_Q5_1, uint32_t(c.types[1]), rows, nin, nout, c.cols, 64, false);
            if (t == quant::GGML_TYPE_MXFP4) return step(g, t, t, uint32_t(c.types[1]), rows, nin, nout, c.cols, 32, false);
            // A step takes the pair rows only together: IQ2_XXS gate and up, an IQ2_S or IQ3_S down, and a shared expert of Q5_K gate and up and a Q6_K down.
            if (t == quant::GGML_TYPE_IQ2_XXS && c.types[1] == int(quant::GGML_TYPE_Q5_K)) return step(g, t, quant::GGML_TYPE_IQ2_S, quant::GGML_TYPE_Q5_K, rows, nin, nout, c.cols, 64, false, Dtype::int8, false, false, quant::GGML_TYPE_Q6_K);
            // Enough experts that the step stays below the grouped products, as for the down.
            return step(g, t, t, uint32_t(c.types[1]), rows, nin, nout, 8, rows * 8 < 64 ? 64 : 512, false, c.flags & gpu_plan::kInt8 ? Dtype::int8 : Dtype::f16);
        case Op::moe_down:
            if (t == quant::GGML_TYPE_Q5_1) return step(g, quant::GGML_TYPE_Q4_K, t, uint32_t(c.types[1]), rows, nout, nin, c.cols, 64, false);
            if (t == quant::GGML_TYPE_MXFP4) return step(g, t, t, uint32_t(c.types[1]), rows, nout, nin, c.cols, 32, false);
            if ((t == quant::GGML_TYPE_IQ2_S || t == quant::GGML_TYPE_IQ3_S) && c.types[1] == int(quant::GGML_TYPE_Q6_K)) return step(g, quant::GGML_TYPE_IQ2_XXS, t, quant::GGML_TYPE_Q5_K, rows, nout, nin, c.cols, 64, false, Dtype::int8, false, false, c.types[1]);
            // Keep the entries below the expert count or the grouped products bypass the fused down.
            return step(g, t, t, t, rows, nout, nin, c.cols, rows * c.cols < 64 ? 64 : 512, false, c.flags & gpu_plan::kInt8 ? Dtype::int8 : Dtype::f16);
        case Op::moe_grouped: {
            // The route's build over the BF16 copies of a marked router of 256 experts and its row gate runs too.
            Floats all = step(g, t, t, uint32_t(c.types[1]), rows, nin, nout, 8, 64, false);
            append(all, step(g, t, t, uint32_t(c.types[1]), rows, nin, nout, 8, gpu_plan::kRouteBF16Experts, true));
            return all;
        }
        case Op::attention_tile: return attention(g, c, compute_units, h.caps.subgroup_size, h.profile);
        case Op::attention_group: return attention_group(g, c, h.profile);
        case Op::hyper_mix: return nout % 32 ? Floats{} : hyper(g, t, rows, nin, nout, c.cols, c.flags & gpu_plan::kInject, false);
        case Op::hyper_join: return hyper(g, t, rows, nin, nout, c.cols, c.flags & gpu_plan::kInject, true);
        case Op::hyper_step: return t != quant::GGML_TYPE_F32 || nout != (rows + 2) * rows ? Floats{} : hyper_step(g, rows, nin, c.cols);
        case Op::select_kv: return select(g, rows, 128, nin, c.cols);
        case Op::kv_scores: return select(g, rows, nin, 1028);
        case Op::sparse_rows:
        case Op::sparse_values: return sink(g, h, op, c);
        // The heads a block that fill the units follow the compute units, so the call's rows scale with them as rows_place's outputs do, rounded to the nearest.
        // A call that names its cache sides, Vulkan's rows, is `cols` heads a KV head over a cache of those sides, in rows enough that a workgroup of `cols` heads gives every compute unit one.
        case Op::sparse_vec:
            if (c.types[0] != gpu_plan::kAnyType) return sparse_vec(g, (compute_units + 1) / 2, nin, h.profile.sparse_phased, h.profile, 2 * c.cols, cache_side(c.types[0]), cache_side(c.types[1]), true, nout);
            return sparse_vec(g, std::max<size_t>(1, (rows * compute_units + 30) / 60), nin, (c.flags & gpu_plan::kFills) != 0, h.profile);
        case Op::index_scores: return scores(g, nin, (c.flags & gpu_plan::kFp4Keys) != 0, (c.flags & gpu_plan::kFills) != 0, rows, nout);
        // A call's columns are one int8 product's input rows at its width and outputs, whose outputs pick the 16-column build or its four-row form (kFourRowOutputs), so both chunked kernels run over the row's calls.
        // Past two chunks the outputs grow to the four-row build's waves a compute unit (rows_a_cluster), so a device of any width launches that build too.
        case Op::dense_columns: return product(g, t, nin, c.cols > 32 ? std::max<size_t>(nout, 4 * h.profile.row_four_waves_per_cu * compute_units) : nout, c.cols, 1, Dtype::int8, false);
        // Past one row, a group of exact projections at f32 that the column rows take in one launch.
        case Op::dense_group: {
            const size_t count = std::max<size_t>(2, c.cols);
            return rows == 1 ? group(g, t, nin, nout, 1, h.decode, count) : within_columns(h, c, [&] { return group(g, t, nin, nout, rows, Dtype::f32, count); });
        }
        case Op::exact_columns:
            return within_columns(h, c, [&] { return t == quant::GGML_TYPE_F8_E4M3 ? f8_product(g, nin, nout, rows) : product(g, t, nin, nout, rows, 1, Dtype::f32, false); });
        // An int8 row's experts are 8 of 64, which the grouped builds leave to a launch an entry; many outputs scale with the compute units as rows_place's.
        // A walk or a short int8 row runs a product alone, a row that adds and rows 0 and 1 a weighted sum (matmul_experts_add), and a row whose sum a convolution reads a whole step with its convolution.
        case Op::routed_rows: {
            const bool int8 = c.flags & gpu_plan::kInt8;
            const Dtype dt = int8 ? Dtype::int8 : Dtype::f16;
            const size_t outs = c.flags & gpu_plan::kManyOutputs ? nout * compute_units / 60 : nout, ne = int8 ? 64 : rows;
            // A pair splits the outputs between gate and up. Six entries over four experts use the two-entry group.
            if (c.cols == 2) return experts_prompt(g, t, nin, nout / 2, rows, 2, 4);
            // At 24 experts, 32, 72 and 120 entries reach groups of two, four and eight.
            if (rows > 24) return experts_prompt(g, t, nin, nout, rows, 1);
            if (c.flags & gpu_plan::kConvStore) return conv_step(g, nin, nout, dt);
            if (c.flags & (gpu_plan::kManyOutputs | gpu_plan::kShortRow) && !(c.flags & gpu_plan::kCombine)) return experts(g, t, nin, outs, rows, ne, dt);
            return experts_sum(g, t, nin, outs, rows, ne, dt);
        }
        case Op::conv_rows: return conv_product(g, nin, c.flags & gpu_plan::kInt8 ? Dtype::int8 : Dtype::f16);
        // The call's outputs are the gate's and the up's rows.
        case Op::routed_glu: return glu_step(g, nin, nout / 2, c.flags & gpu_plan::kInt8 ? Dtype::int8 : Dtype::f16);
        case Op::route_step: return route(g, t, nin, nout, c.cols, marked, (c.flags & gpu_plan::kSoftmax) != 0);
        // A cache expected to find every pick serves a step from its slots and gives back one with half its experts in them; the lookup needs the fused step's 64-lane wave.
        case Op::expert_slots: {
            if (h.caps.subgroup_size != 64) return {};
            if (!(c.flags & gpu_plan::kSlotsCover)) return slots_step(g, rows, 24, 0.9);
            Floats all = slots_step(g, rows, 24, 1.0);
            append(all, slots_step(g, rows, 12, 1.0));
            return all;
        }
        // A one-column int8 half-block row wants whole pairs of blocks, and on one backend a held push is its held product alone.
        case Op::rows_half:
        case Op::rows_push:
        case Op::rows_steps: return nin % 64 ? Floats{} : product(g, t, nin, nout, 1, 1, Dtype::int8, false);
        case Op::rows_columns: return product(g, t, nin, nout, c.cols, 1, c.flags & gpu_plan::kInt8 ? Dtype::int8 : c.flags & gpu_plan::kBF16 ? Dtype::bf16 : Dtype::f16, false);
        case Op::routed_tile: return nin % 256 ? Floats{} : experts_prompt(g, t, nin, nout, rows, c.cols, 24, c.flags & gpu_plan::kInt8 ? Dtype::int8 : Dtype::f16);
        // A call that fills the device (kFills) runs four rows a compute unit for a norm, 512 rows for a clip and a row a compute unit for a query mix.
        case Op::norm_rows: return norms(g, c.flags & gpu_plan::kFills ? 4 * compute_units : rows, nin);
        case Op::clip_rows: return clips(g, c.flags & gpu_plan::kFills ? 512 : rows, nin, nout);
        case Op::query_mix_rows:
        case Op::query_mix_few: return mixes(g, c.flags & gpu_plan::kFills ? compute_units : rows, nin, nout);
        // A Q4_K routed down at f16, which no walk build takes, so its parts join the row in the combine.
        case Op::moe_combine: return experts_sum(g, quant::GGML_TYPE_Q4_K, 256, nout, rows);
        case Op::route_rows: return routes(g, rows, nout, c.cols);
        // The entry's rows mix after a held inject: one row folds it, several issue it first, and the twin issues it alone and mixes a row at a time.
        case Op::hyper_entry: return hyper(g, t, rows, nin, nout, c.cols, c.flags & gpu_plan::kInject, true);
        // Three items lie one after another for their norms; one mixes in place.
        case Op::gate_mix: return rows == 1 || rows == 3 ? gates(g, rows, nin) : Floats{};
        case Op::query_norm: return normed_mixes(g, rows, nin, nout, c.cols);
        case Op::normed_product: return norm_products(g, rows, nin, nout, c.cols);
        case Op::rows_pair: return pairs(g, nin, nout, c.cols, c.flags & gpu_plan::kInt8 ? Dtype::int8 : Dtype::f16);
        case Op::tile_mix: return c.cols == 1 || c.cols == 3 ? tile_mixes(g, rows, nin, nout, c.cols) : Floats{};
        case Op::rel_tile: return rel_tiles(g, nin);
        case Op::group_norm: return group_norms(g, (c.flags & gpu_plan::kFills) && nin > 1024 ? std::max(rows, (4 * compute_units + nout - 1) / nout) : rows, nin, nout);
        case Op::stream_mix: return stream_mixes(g, rows, nin, nout);
        case Op::stream_inject: return stream_injects(g, rows, nin, nout);
        case Op::delta_product_step: return product_steps(g, rows, c.cols, nin, nout);
        case Op::hyper_expand: return stream_expands(g, rows, nin, nout);
        case Op::hyper_norm: return stream_norms(g, rows, nin, nout);
        case Op::rope_kv: return nout > 2 ? rope_writes(g, rows, nin, nout, false, 0, 0) : Floats{};
        case Op::rope_kv_aux: return nin >= 64 && (!nout || nout >= 64) ? rope_writes(g, rows, nin, 0, true, nout, c.cols) : Floats{};
        case Op::conv_ring: return ring_conv(g, rows, nin, nout, c.cols);
        // A backend without the BF16 tile has no bf16 call to run.
        case Op::bf16_columns: return g.emulates_dtype(Dtype::bf16) ? bf16_cols(g, rows, nin, nout, c.cols, compute_units) : Floats{};
        case Op::delta_rule: return rules(g, rows, nout, nin);
        // The CPU's decode step, its types the experts', their down's and the shared expert's.
        case Op::moe_step: return step(g, t, uint32_t(c.types[1]), uint32_t(c.types[2]), rows, nin, nout, c.cols, t == quant::GGML_TYPE_MXFP4 ? 32 : 64, false, c.flags & gpu_plan::kInt8 ? h.decode : Dtype::f16);
        // A step that fills the device by its V split (kFills) runs one view at a quarter of the compute units' V heads, whose whole heads fill less than half of them; any other runs 16 heads a view.
        // Its views' blocks pass the compute units where the call says kPastUnits and stay within them where it does not.
        case Op::delta_step: {
            if (c.flags & gpu_plan::kFills) return deltas(g, 1, c.cols, 1, std::max<size_t>(1, (compute_units + 3) / 4), nin, nout);
            const size_t asked = std::max<size_t>(1, rows / 16), units = compute_units / 16;
            return deltas(g, c.flags & gpu_plan::kPastUnits ? std::max(asked, units + 1) : std::max<size_t>(1, std::min(asked, units)), c.cols, 16, 16, nin, nout);
        }
        default: return {};
    }
}

// Rows whose call launches one of its kernels by outputs, rows, spans, next twin or view offset: chunked dense_columns, MXFP4 routed, Q8_0 column, exact column, held half-block, held norm, gate mix, delta_rule, index_scores and sparse_vec.
inline const std::set<std::string> kOneKernelACall = {"dense_columns:0", "routed_rows:12", "rows_columns:0", "rows_columns:1", "rows_columns:2", "rows_columns:3", "rows_columns:4", "rows_columns:6", "rows_columns:7", "rows_half:0", "rows_half:1", "exact_columns:0", "exact_columns:1", "exact_columns:2", "exact_columns:3", "dense_group:1", "dense_group:2", "dense_group:3", "norm_rows:0", "gate_mix:0", "rows_pair:0", "rows_pair:1", "rows_pair:2", "rows_pair:3", "rows_pair:4", "rows_pair:5", "delta_rule:0", "index_scores:0", "sparse_vec:0", "sparse_vec:1", "sparse_vec:2", "sparse_vec:3", "sparse_vec:4", "sparse_vec:5", "sparse_vec:6", "sparse_vec:7"};

// The ops of the rows a fused step holds, which a call reaches only inside a moe_step row, so that row's launches include theirs.
inline const std::set<std::string> kStepInner = {"moe_route", "moe_up", "moe_down", "moe_grouped", "expert_slots"};

// Each row the record counts as having taken a call launched one of its kernels under its rule id, and at least as often as it counts, so a choice asked as a probe and left, or asked twice for one launch, is never counted.
// A row of kOneKernelACall is held to its kernels' launches together, any other to its most-launched kernel with that kernel's _terms build, since each of its calls launches every kernel it takes, with a term or without.
inline void counted_ran(const std::map<std::string, size_t>& rules, const std::map<std::string, size_t>& paths, const twin_checks::Require& require, const std::string& what) {
    const std::string terms = "_terms";
    for (const auto& [id, n] : rules) {
        const bool one_of = kOneKernelACall.count(id) != 0, step = id.rfind("moe_step:", 0) == 0;
        std::map<std::string, size_t> forms;   // launches by kernel, a _terms build's beside its kernel's
        for (auto at = paths.begin(); at != paths.end(); ++at) {
            const size_t space = at->first.find(' ');
            const std::string row = at->first.substr(0, space);
            if (space == std::string::npos || (row != id && !(step && kStepInner.count(row.substr(0, row.find(':')))))) continue;
            std::string k = at->first.substr(space + 1);
            if (k.size() > terms.size() && k.compare(k.size() - terms.size(), terms.size(), terms) == 0) k.resize(k.size() - terms.size());
            forms[k] += at->second;
        }
        size_t most = 0;
        for (const auto& form : forms) most = one_of ? most + form.second : std::max(most, form.second);
        require(most != 0, what + ": " + id + " counts " + std::to_string(n) + " calls but launched none of its kernels");
        require(n <= most, what + ": " + id + " counts " + std::to_string(n) + " calls but launched " + (one_of ? "its kernels " : "no kernel of its own more than ") + std::to_string(most) + " times");
    }
}

// The row of an op's table the plan picks for a call under a backend's live rows, as gpu_plan::plan asks it, or 0xff for the family.
inline uint8_t pick(const Hooks& h, Op op, const std::set<std::string>& live, const Call& c) {
    for (uint8_t i = 0; i < gpu_plan::kRuleRows; ++i) {
        const gpu_plan::Row* r = h.row(op, i);
        if (!r) break;
        if (live.count(twin_checks::rule_id(op, i)) && gpu_plan::holds(*r, c)) return i;
    }
    return 0xff;
}

// Holds each row of the family's bits to its twin under the record's live rows: a live row runs each of its own kernels where the plan picks it for an inside call, and a row not live launches none of them.
// A live row an earlier live row takes every inside call of is printed as shadowed, and the earlier row must take those calls.
inline void check(Backend& g, const Hooks& h, const twin_checks::Require& require) {
    size_t rows = 0, ran = 0, calls = 0, formless = 0, others = 0;
    std::set<std::string> kernels;
    std::string idle, shadowed;
    g.generic_kernels(false);
    std::set<std::string> live;
    for (const std::string& r : g.take_kernel_paths().live) live.insert(r);
    g.set_run_dtype(Dtype::int8, true);
    for (const twin_checks::FastPath& f : h.paths ? *h.paths : twin_checks::fast_paths()) {
        const std::string id = twin_checks::rule_id(f.op, f.rule);
        const gpu_plan::Row* row = h.row(f.op, f.rule);
        require(row != nullptr, id + ": a listed row is the plan's");
        if (!row) continue;
        if (row->tier != gpu_plan::Tier::bits) {
            ++others;
            continue;
        }
        ++rows;
        // The row's own kernels by name, those it launches under its choice and its build where the backend has it.
        std::set<std::string> named;
        for (int i = 0; i < row->own && i < gpu_plan::kLaunchSlots; ++i)
            if (const char* k = h.kernel(row->need_kernels[i])) named.insert(k);
        if (const char* k = h.kernel(row->built)) named.insert(k);
        const bool is_live = live.count(id) != 0;
        // A row whose twin needs a collective is held by the group test it names; on one backend no call takes it and none of its kernels launch, by default or under the generic switch.
        if (f.group) {
            for (const Call& c : f.inside)
                for (const bool generic : {false, true}) {
                    const std::string at = id + " at " + std::to_string(c.rows) + " x " + std::to_string(c.nin) + (generic ? " under the generic switch" : " by default");
                    g.generic_kernels(generic);
                    (void)g.take_kernel_paths(), (void)h.launches(g);
                    (void)run(g, f.op, c, h);
                    const backend::KernelPaths record = g.take_kernel_paths();
                    const std::map<std::string, size_t> launched = h.launches(g);
                    kernel_record::whole(record, launched, require, at);
                    require(!record.took.count(id), at + ": a row held by a group test takes no call of one backend");
                    for (const std::string& k : named) require(!launched.count(k), at + ": one backend launches none of the row's kernels, not " + k);
                }
            g.generic_kernels(false);
            std::printf("plan twin %s: held by %s\n", id.c_str(), f.group);
            continue;
        }
        // A live row the plan picks for none of its inside calls is shadowed by the earlier live row it picks first.
        bool picked = false;
        std::string by;
        for (const Call& c : f.inside) {
            const uint8_t p = pick(h, f.op, live, c);
            picked = picked || p == f.rule;
            if (p != f.rule && p != 0xff && by.empty()) by = twin_checks::rule_id(f.op, p);
        }
        const bool shadow = is_live && !picked && !by.empty(), must = is_live && !shadow;
        std::set<std::string> own;
        size_t run_here = 0, formless_here = 0;   // the inside calls the plan picks the row for that ran here, and the calls without a real form
        for (const Call& c : f.inside) {
            const std::string at = id + " at " + std::to_string(c.rows) + " x " + std::to_string(c.nin) + " -> " + std::to_string(c.nout) + ", " + std::to_string(c.cols) + " columns";
            const uint8_t p = pick(h, f.op, live, c);
            const auto arm = [&](bool generic, backend::KernelPaths& record, std::map<std::string, size_t>& launched) {
                g.generic_kernels(generic);
                (void)g.take_kernel_paths(), (void)h.launches(g);
                const Floats v = run(g, f.op, c, h);
                record = g.take_kernel_paths();
                launched = h.launches(g);
                kernel_record::whole(record, launched, require, at);
                return v;
            };
            backend::KernelPaths record[2];
            std::map<std::string, size_t> launched[2];
            const Floats fast = arm(false, record[0], launched[0]);
            if (fast.empty()) {
                ++formless_here;
                continue;
            }
            const Floats twin = arm(true, record[1], launched[1]);
            ++calls;
            run_here += p == f.rule;
            std::set<std::string> under_rows;   // the kernels the default arm launched under some row
            for (const auto& [l, n] : record[0].launches) {
                const size_t space = l.find(' ');
                if (n && space != std::string::npos) under_rows.insert(l.substr(space + 1));
                if (n && l.rfind(id + " ", 0) == 0) own.insert(l.substr(id.size() + 1));
                // A kernel a fused step's row names may launch under the row inside the step that picked it.
                if (n && f.op == Op::moe_step && space != std::string::npos && kStepInner.count(l.substr(0, l.find(':'))) && named.count(l.substr(space + 1))) own.insert(l.substr(space + 1));
            }
            if (is_live && p == f.rule) require(record[0].took.count(id) != 0, at + ": the row takes the call by default");
            if (is_live && p != f.rule && p != 0xff) require(record[0].took.count(twin_checks::rule_id(f.op, p)) != 0, at + ": the row shadowing it, " + twin_checks::rule_id(f.op, p) + ", takes the call by default");
            counted_ran(record[0].took, record[0].launches, require, at);
            // The call counts the row of its op the plan picks under the live rows, which is another row where this one is not live or is shadowed, and no other row of its op.
            // A routed call that adds its entries and that no live row takes runs as its product, which asks the op without the add, and moe_combine (walk_combine), so it may count the product's row.
            const std::string op_rows = id.substr(0, id.find(':') + 1), picked_id = p == 0xff ? std::string() : twin_checks::rule_id(f.op, p);
            Call product = c;
            product.flags &= ~uint32_t(gpu_plan::kCombine | gpu_plan::kConvStore);
            // An 8-bit routed call of fewer blocks than a wave has lanes asks as a short row, which a listed call does not say, since it hangs on the device.
            const bool short_row = (c.flags & gpu_plan::kInt8) && (c.nin + 31) / 32 < h.caps.subgroup_size;
            if (short_row) product.flags |= gpu_plan::kShortRow;
            // Where the listed row is not live its matrix holds the file's rows, whatever layout the listed call names.
            product.layout = 0;
            // A listed call with entries enough to group by expert runs the grouped readers, whose launch of llmx_moe_group tells, and counts no single-entry row.
            const bool single = short_row && !launched[0].count("llmx_moe_group");
            const uint8_t q = f.op == Op::routed_rows && p == 0xff && (single || (c.flags & gpu_plan::kCombine)) ? pick(h, f.op, live, product) : 0xff;
            const std::string product_id = q == 0xff ? std::string() : twin_checks::rule_id(f.op, q);
            for (const auto& [r, n] : record[0].took) require(r == picked_id || r == product_id || r.rfind(op_rows, 0) != 0, at + ": the call counts " + r + " beside the row the plan picks");
            if (!is_live) {
                require(!record[0].took.count(id), at + ": a row not live here takes no call");
                for (const std::string& k : named) require(!launched[0].count(k) || under_rows.count(k), at + ": a row not live here launches none of its kernels by default, not " + k);
            }
            require(record[1].live.empty() && record[1].took.empty(), at + ": no row is live or takes a call under the generic switch");
            for (const auto& [l, n] : record[1].launches) require(false, at + ": no launch records a row under the generic switch, not " + l);
            for (const std::string& k : named) require(!launched[1].count(k), at + ": the generic switch launches none of the row's kernels, not " + k);
            // Two views or more take the batched selection (run_batch), which scores every view in one launch where single views would launch one each.
            if (f.op == Op::select_kv && c.cols > 1)
                for (const auto& l : launched) {
                    const auto n = l.find("llmx_kv_index_scores");
                    require(n != l.end() && n->second == 1, at + ": the batched selection scores " + std::to_string(c.cols) + " views in one llmx_kv_index_scores launch, ran " + std::to_string(n == l.end() ? 0 : n->second));
                }
            size_t first = 0;
            while (first < fast.size() && first < twin.size() && std::memcmp(&fast[first], &twin[first], 4) == 0) ++first;
            require(first == fast.size() && first == twin.size(), at + ": the row gives its twin's bits; value " + std::to_string(first) + " of " + std::to_string(fast.size()) + " differs first");
        }
        formless += formless_here;
        std::string names;
        for (const std::string& k : own) names += " " + k;
        require(!must || run_here > 0, id + " is live, so an inside call the plan picks it for runs here: " + std::to_string(formless_here) + " of " + std::to_string(f.inside.size()) + " without a real form");
        // A row naming a producer's two builds, K and K_x8 that also writes the 8-bit twin, launches the one the backend's twin state picks, which an earlier 8-bit reader sets and no call does.
        const auto builds = [&](const std::set<std::string>& s) {
            std::set<std::string> b;
            for (const std::string& k : s) {
                const bool x8 = k.size() > 3 && k.compare(k.size() - 3, 3, "_x8") == 0 && named.count(k.substr(0, k.size() - 3));
                b.insert(x8 ? k.substr(0, k.size() - 3) : k);
            }
            return b;
        };
        require(!must || run_here == 0 || builds(own) == builds(named), id + " launches each of its " + std::to_string(builds(named).size()) + " kernels, ran" + names);
        if (own.empty()) idle += " " + id;
        else ++ran;
        if (shadow) shadowed += " " + id;
        const std::string state = !is_live ? " not live here" : shadow ? " shadowed by " + by : names.empty() ? " live, ran none of its kernels" : names;
        std::printf("plan twin %s:%s%s\n", id.c_str(), state.c_str(), formless_here ? (", " + std::to_string(formless_here) + " of " + std::to_string(f.inside.size()) + " calls without a real form").c_str() : "");
        kernels.insert(own.begin(), own.end());
    }
    g.generic_kernels(false);
    g.set_run_dtype(Dtype::f16, true);
    std::printf("plan twins: %zu of the %zu rows of the family's bits ran, %zu live here, %zu kernels, over %zu calls, with %zu more without a real form, each held to the generic path's bits; %zu rows of another order have their own budgets%s%s%s%s\n", ran, rows, live.size(), kernels.size(), calls, formless, others,
                idle.empty() ? "" : "; not run here:", idle.c_str(), shadowed.empty() ? "" : "; shadowed:", shadowed.c_str());
}
}  // namespace plan_twins
