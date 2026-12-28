#pragma once
#include "backends/cpu/cpu_backend.hpp"

// The routed products, members of CpuBackend: the router, the products grouped by expert, the fused step, and the reads of experts from their files.

namespace backend {

inline void CpuBackend::route_experts(CSlice scores_s, size_t rows, size_t n_expert, size_t k, const RouteRule& rule,
                   Slice ids_s, Slice weights_s) {
    if (!k || k > n_expert) throw std::runtime_error("backend: routing selects no expert or more than exist");
    if (k > 256) throw std::runtime_error("backend: more than 256 experts per token");
    if (rule.score != RouteRule::Score::softmax) return route_biased(scores_s, rows, n_expert, k, rule, ids_s, weights_s);
    const bool normalize = rule.softmax_only("backend");
    if (!rows) return;
    span(*scores_s.buffer, scores_s.offset * sizeof(float), size_mul(rows, n_expert) * sizeof(float));
    span(*ids_s.buffer, ids_s.offset * sizeof(float), size_mul(rows, k) * sizeof(float));
    span(*weights_s.buffer, weights_s.offset * sizeof(float), size_mul(rows, k) * sizeof(float));
    const float* scores = at(scores_s);
    float* ids = at(ids_s);
    float* weights = at(weights_s);
    spread(rows, [&](size_t r) {
        const float* s = scores + r * n_expert;
        std::vector<float> p(s, s + n_expert);
        float top = p[0];
        for (size_t e = 1; e < n_expert; ++e) top = std::max(top, p[e]);
        float sum = 0.0f;
        for (float& v : p) { v = std::exp(v - top); sum += v; }
        // Probabilities that are not finite make every one NaN, which no pick takes.
        if (std::isnan(sum)) {
            for (size_t j = 0; j < k; ++j) {
                std::memcpy(ids + r * k + j, &kNoExpert, sizeof(kNoExpert));
                weights[r * k + j] = 0.0f;
            }
            return;
        }
        // A probability below FLT_MIN counts as 0 (backend.hpp kNoExpert), so every device orders the same picks.
        for (float& v : p) {
            v /= sum;
            if (v < std::numeric_limits<float>::min()) v = 0.0f;
        }
        // Probabilities are never negative, so a taken expert is marked below every candidate.
        float chosen[256], total = 0.0f;
        for (size_t j = 0; j < k; ++j) {
            size_t best = 0;
            for (size_t e = 1; e < n_expert; ++e)
                if (p[e] > p[best]) best = e;
            chosen[j] = p[best];
            total += p[best];
            const uint32_t id = (uint32_t)best;
            std::memcpy(ids + r * k + j, &id, sizeof(id));
            p[best] = -1.0f;
        }
        for (size_t j = 0; j < k; ++j) weights[r * k + j] = normalize ? chosen[j] / (total + rule.eps) : chosen[j];
    });
}

inline void CpuBackend::route_biased(CSlice scores_s, size_t rows, size_t n_expert, size_t k, const RouteRule& rule, Slice ids_s, Slice weights_s) {
    if (!std::isfinite(rule.scale)) throw std::runtime_error("backend: a routing scale that is not finite");
    if (!rows) return;
    span(*scores_s.buffer, scores_s.offset * sizeof(float), size_mul(rows, n_expert) * sizeof(float));
    span(*ids_s.buffer, ids_s.offset * sizeof(float), size_mul(rows, k) * sizeof(float));
    span(*weights_s.buffer, weights_s.offset * sizeof(float), size_mul(rows, k) * sizeof(float));
    if (rule.bias.buffer) span(*rule.bias.buffer, rule.bias.offset * sizeof(float), (size_mul(rows - 1, rule.bias_stride) + n_expert) * sizeof(float));
    const float* scores = at(scores_s);
    const float* biases = rule.bias.buffer ? at(rule.bias) : nullptr;
    float* ids = at(ids_s);
    float* weights = at(weights_s);
    const bool sigmoid = rule.score == RouteRule::Score::sigmoid;
    spread(rows, [&](size_t r) {
        const float* x = scores + r * n_expert;
        const float* bias = biases ? biases + r * rule.bias_stride : nullptr;
        std::vector<float> s(n_expert), b(n_expert);
        std::vector<char> taken(n_expert, 0);
        bool finite = true;
        for (size_t e = 0; e < n_expert; ++e) {
            s[e] = sigmoid ? sigmoid_of(x[e]) : RouteRule::sqrt_softplus_of(x[e]);
            b[e] = bias ? (rule.logit_bias ? x[e] : s[e]) + bias[e] : s[e];
            finite = finite && std::isfinite(b[e]);
        }
        if (!finite) {
            for (size_t j = 0; j < k; ++j) {
                std::memcpy(ids + r * k + j, &kNoExpert, sizeof(kNoExpert));
                weights[r * k + j] = 0.0f;
            }
            return;
        }
        float chosen[256], total = 0.0f;
        for (size_t j = 0; j < k; ++j) {
            size_t best = n_expert;
            for (size_t e = 0; e < n_expert; ++e)
                if (!taken[e] && (best == n_expert || b[e] > b[best])) best = e;
            taken[best] = 1;
            chosen[j] = s[best];
            total += s[best];
            const uint32_t id = (uint32_t)best;
            std::memcpy(ids + r * k + j, &id, sizeof(id));
        }
        const bool divide = rule.normalize && (sigmoid || k > 1);
        const float sum = total + rule.eps;
        for (size_t j = 0; j < k; ++j) weights[r * k + j] = (divide ? chosen[j] / sum : chosen[j]) * rule.scale;
    });
}

inline void CpuBackend::matmul_experts(std::initializer_list<Projection> projections, CSlice X_s, size_t nin,
                    size_t nrows, const Routing& routing, RowRuns runs, Dtype dtype) {
    for (const Projection& p : projections) {
        weight_scales(p.weight, routing.n_expert);
        check_window(p.first, p.rows, p.pitch, p.weight.type == quant::GGML_TYPE_F8_E4M3);
    }
    const size_t entries = size_mul(nrows, routing.k);
    if (!entries) return;
    const Grouping g = group_by_expert(routing, entries);
    span(*X_s.buffer, X_s.offset * sizeof(float), size_mul(nrows, nin) * sizeof(float));
    const std::vector<char> decode = decode_rows(nrows, runs);
    // Every projection of the call reads the same rows, quantized once for all of them.
    const float* X = dtype_input(X_s, size_mul(nrows, nin), dtype);
    xq8_.reset(X, nrows, nin);
    for (const Projection& p : projections) {
        if (!p.weight.data.buffer) throw std::runtime_error("backend: projection without storage");
        span(*p.out.buffer, p.out.offset * sizeof(float), size_mul(entries, p.rows) * sizeof(float));
        expert_products(p.weight, routing.n_expert, X, nrows, routing.k, routing.k, at(p.out), nin, p.rows, g, decode, dtype, p.first, p.pitch);
    }
}

inline void CpuBackend::matmul_experts_add(WeightView weight, CSlice X_s, Slice Y_s, size_t nin, size_t nout,
                        size_t nrows, const Routing& routing, RowRuns runs, Dtype dtype, const Buffer* from) {
    if (from) repeat_row(Y_s, *from, nrows, nout);
    weight_scales(weight, routing.n_expert);
    const size_t k = routing.k, entries = size_mul(nrows, k);
    if (!entries) return;
    const Grouping g = group_by_expert(routing, entries);
    span(*X_s.buffer, X_s.offset * sizeof(float), size_mul(entries, nin) * sizeof(float));
    span(*Y_s.buffer, Y_s.offset * sizeof(float), size_mul(nrows, nout) * sizeof(float));
    span(*routing.weights.buffer, routing.weights.offset * sizeof(float), entries * sizeof(float));
    expert_out_.resize(size_mul(entries, nout));
    const float* X = dtype_input(X_s, size_mul(entries, nin), dtype);
    xq8_.reset(X, entries, nin);
    expert_products(weight, routing.n_expert, X, entries, 1, k, expert_out_.data(), nin, nout, g,
                    decode_rows(nrows, runs), dtype);
    const float* w = at(routing.weights);
    float* Y = at(Y_s);
    std::vector<uint32_t> ids(entries);
    std::memcpy(ids.data(), at(routing.ids), entries * sizeof(uint32_t));
    spread(nrows, [&](size_t r) {
        for (size_t o = 0; o < nout; ++o) {
            float s = 0.0f;
            // A slot without an expert adds nothing (route_experts).
            for (size_t j = 0; j < k; ++j)
                if (ids[r * k + j] != kNoExpert) s += w[r * k + j] * expert_out_[(r * k + j) * nout + o];
            Y[r * nout + o] += s;
        }
    });
}

inline void CpuBackend::moe_step(const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs, Dtype dtype) {
    const gpu_plan::Call call{{(int)m.gate.weight.type, (int)m.down.type, m.shared ? (int)m.shared->gate.weight.type : kAnyT}, rows, nin, m.gate.rows, m.k};
    const gpu_plan::Choice fused = decode_step(m, nin, rows, runs, dtype) ? take(gpu_plan::Op::moe_step, kStepRows, call) : gpu_plan::Choice{};
    if (fused.rule == 0xff) return Backend::moe_step(m, h, y, nin, rows, runs, dtype);
    moe_input(m, h, nin, rows, runs);
    const MoeShared* s = m.shared;
    check_glu(m.glu);
    if (s) check_glu(s->glu);
    for (const Projection* p : {&m.gate, &m.up}) check_window(p->first, p->rows, p->pitch, p->weight.type == quant::GGML_TYPE_F8_E4M3);
    const size_t E = m.router.rows, k = m.k, ff = m.gate.rows, entries = size_mul(rows, k), sff = s ? s->gate.rows : 0;
    const bool gated = s && s->row_gate.weight.data.buffer;
    validate_float_slice(h, size_mul(rows, nin));
    validate_float_slice(y, size_mul(rows, nin));
    validate_float_slice(m.router.out, size_mul(rows, E));
    for (CSlice o : {CSlice(m.gate.out), CSlice(m.up.out), CSlice(m.act)}) validate_float_slice(o, size_mul(entries, ff));
    if (s) for (CSlice o : {CSlice(s->gate.out), CSlice(s->up.out), CSlice(s->act)}) validate_float_slice(o, size_mul(rows, sff));
    if (gated) validate_float_slice(s->row_gate.out, rows);
    // Each product's row dot: the router's at f32, as moe_router asks, and a dense product of scaled storage through its own op.
    const auto dense = [&](const WeightView& w, size_t width, Dtype d) {
        return weight_scales(w) ? RowDot::none : decode_dot(w.type, width, d, false);
    };
    const RowDot rk = dense(m.router.weight, nin, Dtype::f32), gk = decode_dot(m.gate.weight.type, nin, dtype, true),
                 uk = decode_dot(m.up.weight.type, nin, dtype, true), dk = decode_dot(m.down.type, ff, dtype, true);
    const RowDot sgk = s ? dense(s->gate.weight, nin, dtype) : RowDot::none, suk = s ? dense(s->up.weight, nin, dtype) : RowDot::none,
                 sdk = s ? dense(s->down, sff, dtype) : RowDot::none, rgk = gated ? dense(s->row_gate.weight, nin, dtype) : RowDot::none;
    // Routed scales, one per expert or one for the stack, as expert_products reads them.
    const float *gsc = weight_scales(m.gate.weight, E), *usc = weight_scales(m.up.weight, E), *dsc = weight_scales(m.down, E);
    const size_t gss = m.gate.weight.scale_count == 1 ? 0 : 1, uss = m.up.weight.scale_count == 1 ? 0 : 1, dss = m.down.scale_count == 1 ? 0 : 1;
    if (m.zero) repeat_row(y, *m.zero, rows, nin);
    const float* X = at(h);
    float* Y = at(y);
    if (rk == RowDot::none) matmul(m.router.weight, h, m.router.out, nin, E, rows, runs, Dtype::f32);
    if (gated && rgk == RowDot::none) matmul(s->row_gate.weight, h, s->row_gate.out, nin, 1, rows, runs, dtype);
    if (s && sgk == RowDot::none) matmul(s->gate.weight, h, s->gate.out, nin, sff, rows, runs, dtype);
    if (s && suk == RowDot::none) matmul(s->up.weight, h, s->up.out, nin, sff, rows, runs, dtype);
    bool any_q8 = false, any_row = false;
    for (RowDot d : {rk, gk, uk, dk, sgk, suk, sdk, rgk}) {
        any_q8 = any_q8 || d == RowDot::q8;
        any_row = any_row || d == RowDot::row;
    }
    if (any_row) record_matrix_path(MatrixPath::f32);
    if (any_q8) record_matrix_path(MatrixPath::block_int16);
    if (gk == RowDot::q8 || uk == RowDot::q8 || sgk == RowDot::q8 || suk == RowDot::q8 || rgk == RowDot::q8) {
        xq8_.reset(X, rows, nin);
        prepare_x();
    }
    // Row w of a product against activation row c, of x in float or xq quantized.
    const auto dot = [&](RowDot d, uint32_t type, const uint8_t* w, const q8::Activations& xq, const float* x, size_t width, size_t c, const float* sc) {
        return d == RowDot::q8 ? q8::dot(type, w, xq, c) : row_dot(type, w, x + c * width, width, sc);
    };
    const Mat router = mat(m.router.weight, nin, E, 1), sgate = s ? mat(s->gate.weight, nin, sff, 1) : Mat{}, sup = s ? mat(s->up.weight, nin, sff, 1) : Mat{};
    const Mat rgate = gated ? mat(s->row_gate.weight, nin, 1, 1) : Mat{};
    // (1) the router's rows and the shared expert's gate, up and row gate.
    const size_t RR = 8, SR = 32, router_tasks = rk == RowDot::none ? 0 : (E + RR - 1) / RR, shared_tasks = s ? (2 * sff + SR - 1) / SR : 0;
    float* scores = at(m.router.out);
    float *sg = s ? at(s->gate.out) : nullptr, *su = s ? at(s->up.out) : nullptr, *rg = gated ? at(s->row_gate.out) : nullptr;
    tasks(router_tasks + shared_tasks + (gated && rgk != RowDot::none ? 1 : 0), [&](size_t t) {
        if (t < router_tasks) {
            for (size_t o = t * RR; o < std::min(E, t * RR + RR); ++o)
                for (size_t c = 0; c < rows; ++c) scores[c * E + o] = row_dot(router.type, router.data + o * router.row_bytes, X + c * nin, nin);
        } else if (t < router_tasks + shared_tasks) {
            const size_t a = (t - router_tasks) * SR;
            for (size_t r = a; r < std::min(2 * sff, a + SR); ++r) {
                const Mat& w = r < sff ? sgate : sup;
                const RowDot d = r < sff ? sgk : suk;
                if (d == RowDot::none) continue;
                const size_t o = r < sff ? r : r - sff;
                float* out = r < sff ? sg : su;
                for (size_t c = 0; c < rows; ++c) out[c * sff + o] = dot(d, w.type, w.data + o * w.row_bytes, xq8_, X, nin, c, nullptr);
            }
        } else {
            for (size_t c = 0; c < rows; ++c) rg[c] = dot(rgk, rgate.type, rgate.data, xq8_, X, nin, c, nullptr);
        }
    });
    route_experts(m.router.out, rows, E, k, m.rule, m.ids, m.weights);
    std::vector<uint32_t> ids(entries);
    std::memcpy(ids.data(), at(m.ids), entries * sizeof(uint32_t));
    const float* wts = at(m.weights);
    step_entries_.clear();
    for (size_t i = 0; i < entries; ++i) {
        if (ids[i] == kNoExpert) continue;
        if (ids[i] >= E) throw std::runtime_error("backend: routed expert out of range");
        step_entries_.push_back((uint32_t)i);
    }
    // (2) the routed gate and up rows of every entry with their SiLU, and the shared expert's SiLU under its row gate.
    Mat gate = mat(m.gate.weight, nin, ff, E, m.gate.first, m.gate.pitch), up = mat(m.up.weight, nin, ff, E, m.up.first, m.up.pitch), down = mat(m.down, ff, nin, E);
    {
        std::vector<char> used(E, 0);
        for (uint32_t i : step_entries_) used[ids[i]] = 1;
        read_experts({&gate, &up, &down}, used);
    }
    float *gout = at(m.gate.out), *uout = at(m.up.out), *act = at(m.act), *sact = s ? at(s->act) : nullptr;
    const size_t GR = 32, per_entry = (ff + GR - 1) / GR, gate_tasks = step_entries_.size() * per_entry;
    tasks(gate_tasks + (s ? rows : 0), [&](size_t t) {
        if (t < gate_tasks) {
            const size_t i = step_entries_[t / per_entry], e = ids[i], o0 = (t % per_entry) * GR, o1 = std::min(ff, o0 + GR);
            const float *ge = gsc ? gsc + e * gss : nullptr, *ue = usc ? usc + e * uss : nullptr;
            products(gk == RowDot::q8, gate, e, o0, o1, xq8_, X, nin, i / k, ge, gout + i * ff);
            products(uk == RowDot::q8, up, e, o0, o1, xq8_, X, nin, i / k, ue, uout + i * ff);
            for (size_t o = o0; o < o1; ++o) act[i * ff + o] = swiglu(gout[i * ff + o], uout[i * ff + o], m.glu);
            return;
        }
        const size_t c = t - gate_tasks;
        for (size_t o = 0; o < sff; ++o) {
            const size_t at_o = c * sff + o;
            sact[at_o] = swiglu(sg[at_o], su[at_o], s->glu);
            if (gated) sact[at_o] = sigmoid_gate(sact[at_o], rg[c]);
        }
    });
    if (dk == RowDot::q8) {
        act_q8_.reset(act, entries, ff);
        prepare_q8(act_q8_);
    }
    const bool shared_in = s && sdk != RowDot::none;
    const Mat sdown = shared_in ? mat(s->down, sff, nin, 1) : Mat{};
    if (sdk == RowDot::q8) {
        shared_q8_.reset(sact, rows, sff);
        prepare_q8(shared_q8_);
    }
    // (3) the down products, a task a picked expert's DR rows for all its entries, so each row is read once; then each output's routed products summed in slot order and added, then the shared one.
    const size_t DR = 128, per_down = (nin + DR - 1) / DR;
    size_t picked = 0;
    step_expert_of_.assign(E, kNoExpert);
    for (uint32_t i : step_entries_) {
        uint32_t& slot = step_expert_of_[ids[i]];
        if (slot == kNoExpert) {
            if (step_experts_.size() <= picked) step_experts_.emplace_back();
            step_experts_[picked].e = ids[i];
            step_experts_[picked].entries.clear();
            slot = (uint32_t)picked++;
        }
        step_experts_[slot].entries.push_back(i);
    }
    step_products_.resize(size_mul(entries + (shared_in ? rows : 0), nin));
    float* P = step_products_.data();
    float* PS = P + entries * nin;
    const size_t routed_tasks = picked * per_down;
    tasks(routed_tasks + (shared_in ? per_down : 0), [&](size_t t) {
        const size_t o0 = (t % per_down) * DR, o1 = std::min(nin, o0 + DR);
        if (t < routed_tasks) {
            const StepExpert& pick = step_experts_[t / per_down];
            for (uint32_t i : pick.entries) products(dk == RowDot::q8, down, pick.e, o0, o1, act_q8_, act, ff, i, dsc ? dsc + pick.e * dss : nullptr, P + i * nin);
            return;
        }
        for (size_t r = 0; r < rows; ++r) products(sdk == RowDot::q8, sdown, 0, o0, o1, shared_q8_, sact, sff, r, nullptr, PS + r * nin);
    });
    if (step_sum_.size() < nin) step_sum_.resize(nin);
    float* S = step_sum_.data();
    for (size_t r = 0; r < rows; ++r) {
        std::fill_n(S, nin, 0.0f);
        for (size_t j = 0; j < k; ++j) {
            const size_t i = r * k + j;
            if (ids[i] == kNoExpert) continue;
            const float w = wts[i], *p = P + i * nin;
            for (size_t o = 0; o < nin; ++o) S[o] += w * p[o];
        }
        float* yr = Y + r * nin;
        for (size_t o = 0; o < nin; ++o) yr[o] += S[o];
        if (shared_in)
            for (size_t o = 0; o < nin; ++o) yr[o] += PS[r * nin + o];
    }
    if (s && !shared_in) matmul_add(s->down, s->act, y, sff, nin, rows, runs, dtype);
    ran(gpu_plan::Op::moe_step, fused);
}

inline void CpuBackend::products(bool quantized, const Mat& w, size_t e, size_t o0, size_t o1, const q8::Activations& xq, const float* x, size_t width, size_t c, const float* sc, float* out) {
    const uint8_t* base = w.matrix(e);
    if (!quantized) return row_dots(w.type, base + o0 * w.row_bytes, w.row_bytes, o1 - o0, x + c * width, width, sc, out + o0);
    for (size_t o = o0; o < o1; ++o) out[o] = q8::dot(w.type, base + o * w.row_bytes, xq, c);
}

inline CpuBackend::Mat CpuBackend::mat(const WeightView& w, size_t nin, size_t rows, size_t count, size_t first, size_t pitch) {
    Mat m{w.type, nullptr, quant::row_bytes(w.type, nin), 0};
    m.stride = size_mul(pitch ? pitch : rows, m.row_bytes);
    m.bytes = size_mul(rows, m.row_bytes);
    span(*w.data.buffer, w.data.offset * sizeof(float), size_mul(count, m.stride));
    m.data = (const uint8_t*)bytes_at(w.data) + first * m.row_bytes;
    if (const auto* b = dynamic_cast<const CpuBuffer*>(w.data.buffer); b && b->file()) {
        m.file = b->file();
        m.file_at = b->file_offset() + w.data.offset * sizeof(float) + first * m.row_bytes;
    }
    return m;
}

inline void CpuBackend::check_window(size_t first, size_t rows, size_t pitch, bool fp8) {
    if (!first && !pitch) return;
    if (fp8 || first > pitch || rows > pitch - first) throw std::runtime_error("backend: an expert row window outside its matrix, or over an F8_E4M3 grid");
}

inline void CpuBackend::read_experts(std::initializer_list<Mat*> stacks, const std::vector<char>& used) {
    const size_t picked = (size_t)std::count(used.begin(), used.end(), char(1));
    size_t bytes = 0;
    for (const Mat* m : stacks) if (m->file) bytes += size_mul(picked, m->bytes);
    if (!bytes || bytes > kExpertsRead) return;
    struct Piece { const Mat* m; uint64_t from; uint8_t* to; size_t n; };
    std::vector<Piece> pieces;
    size_t k = 0;
    for (Mat* m : stacks) {
        std::vector<uint8_t>& staging = staged_[k++];
        if (!m->file) continue;
        if (staging.size() < picked * m->bytes) staging.resize(picked * m->bytes);
        m->read.assign(used.size(), nullptr);
        uint8_t* to = staging.data();
        for (size_t e = 0; e < used.size(); ++e) {
            if (!used[e]) continue;
            m->read[e] = to;
            for (size_t o = 0; o < m->bytes; o += ExpertSlots::kPiece)
                pieces.push_back({m, m->file_at + e * m->stride + o, to + o, std::min(ExpertSlots::kPiece, m->bytes - o)});
            to += m->bytes;
        }
    }
    tasks(pieces.size(), [&](size_t t) {
        const Piece& p = pieces[t];
        if (p.m->file->read(p.from, p.to, p.n) != p.n) throw std::runtime_error("backend: short read of an expert from " + p.m->file->path());
    });
}

inline bool CpuBackend::decode_step(const MoeStep& m, size_t nin, size_t rows, RowRuns runs, Dtype dtype) const {
    if (dtype != Dtype::f16 || !rows || !m.k || m.slots || !m.plain()) return false;
    bool decode = true;
    each_run(rows, runs, [&](size_t, size_t, bool d) { decode = decode && d; });
    const auto routed = [&](const WeightView& w, size_t width) { return w.data.buffer && decode_dot(w.type, width, dtype, true) != RowDot::none; };
    if (!decode || !m.router.weight.data.buffer || m.up.rows != m.gate.rows) return false;
    if (!routed(m.gate.weight, nin) || !routed(m.up.weight, nin) || !routed(m.down, m.gate.rows)) return false;
    const MoeShared* s = m.shared;
    if (!s) return true;
    if (s->row_gate.weight.data.buffer && s->row_gate.rows != 1) return false;
    return s->up.rows == s->gate.rows && s->gate.weight.data.buffer && s->up.weight.data.buffer && s->down.data.buffer;
}

inline void CpuBackend::check_glu(const Glu& glu) {
    const float limit = glu.limit, up_limit = glu.up_limit;
    const GluForm form = glu.form;
    if (!(limit >= 0.0f) || !std::isfinite(limit)) throw std::runtime_error("backend: a SwiGLU limit that is negative or not finite");
    if (form == GluForm::softcap ? !(limit > 0.0f) || !(up_limit > 0.0f) || !std::isfinite(up_limit) : up_limit != 0.0f)
        throw std::runtime_error("backend: a GLU softcap needs two positive finite caps, and only that form takes an up limit");
}

inline float CpuBackend::swiglu(float g, float u, const Glu& glu) {
    const float limit = glu.limit, up_limit = glu.up_limit;
    const GluForm form = glu.form;
    if (form == GluForm::softcap) return std::tanh(g / limit) * limit * sigmoid_of(g) * (std::tanh(u / up_limit) * up_limit);
    if (limit > 0.0f) {
        u = u < -limit ? -limit : u > limit ? limit : u;
        g = g > limit ? limit : g;
    }
    if (form == GluForm::quick_gelu) return (u + 1.0f) * (g * sigmoid_of(1.702f * g));
    return silu_of(g) * u;
}

inline CpuBackend::Grouping CpuBackend::group_by_expert(const Routing& routing, size_t entries) const {
    span(*routing.ids.buffer, routing.ids.offset * sizeof(float), entries * sizeof(float));
    const float* raw = at(routing.ids);
    Grouping g;
    g.start.assign(routing.n_expert + 1, 0);
    std::vector<uint32_t> ids(entries);
    std::memcpy(ids.data(), raw, entries * sizeof(uint32_t));
    for (uint32_t id : ids) {
        if (id == kNoExpert) continue;
        if (id >= routing.n_expert) throw std::runtime_error("backend: routed expert out of range");
        ++g.start[id + 1];
    }
    for (size_t e = 0; e < routing.n_expert; ++e) g.start[e + 1] += g.start[e];
    g.order.resize(g.start[routing.n_expert]);
    std::vector<size_t> next(g.start.begin(), g.start.end() - 1);
    for (size_t i = 0; i < entries; ++i)
        if (ids[i] != kNoExpert) g.order[next[ids[i]]++] = (uint32_t)i;
    return g;
}

inline void CpuBackend::expert_products(WeightView weight, size_t n_expert, const float* X, size_t xrows, size_t per, size_t k,
                     float* out, size_t nin, size_t nout, const Grouping& g, const std::vector<char>& decode, Dtype dtype, size_t window, size_t pitch) {
    const uint32_t type = weight.type;
    const bool fp8 = type == quant::GGML_TYPE_F8_E4M3;
    const float* scales = fp8 ? fp8_scales(weight, nin, nout, n_expert) : weight_scales(weight, n_expert);
    // Each expert's scales: its NVFP4 one, or its F8_E4M3 grid.
    const size_t scale_stride = fp8 ? weight.scale_count / n_expert : weight.scale_count == 1 ? 0 : 1;
    Mat stack = mat(weight, nin, nout, n_expert, window, pitch);
    const size_t row_bytes = stack.row_bytes;
    if (stack.file) {
        std::vector<char> used(n_expert, 0);
        for (size_t e = 0; e < n_expert; ++e) used[e] = g.start[e + 1] > g.start[e];
        read_experts({&stack}, used);
    }
    if (fp8) X = fp8_input(X, size_mul(xrows, nin), dtype);
    const bool q8 = decode_dot(type, nin, dtype, true) == RowDot::q8;
    // MXFP4 and Q5_1 prompts retain original activations, as the plain prompt product does.
    const bool prompt_q8 = q8 && type != quant::GGML_TYPE_MXFP4 && type != quant::GGML_TYPE_Q5_1;
    if (q8 && (prompt_q8 || std::find(decode.begin(), decode.end(), char(1)) != decode.end())) {
        if (xq8_.src != X || xq8_.rows != xrows || xq8_.nin != nin) xq8_.reset(X, xrows, nin);
        prepare_x();
    }
    std::vector<uint32_t> single, expert_of;
    std::vector<size_t> first(n_expert + 1, 0);
    expert_rows_.clear();
    expert_outs_.clear();
    for (size_t e = 0; e < n_expert; ++e) {
        first[e] = expert_rows_.size();
        for (size_t c = g.start[e]; c < g.start[e + 1]; ++c) {
            const uint32_t i = g.order[c];
            if (decode[i / k]) {
                single.push_back(i);
                expert_of.push_back((uint32_t)e);
            } else if (prompt_q8) {
                expert_rows_.push_back(i / per);
                expert_outs_.push_back(out + (size_t)i * nout);
            }
        }
    }
    first[n_expert] = expert_rows_.size();
    if (!single.empty()) {
        if (nout) record_matrix_path(q8 ? MatrixPath::block_int16 : dtype == Dtype::bf16 ? MatrixPath::bf16 : MatrixPath::f32);
        split_rows(single.size() * nout, [&](size_t r0, size_t r1) {
            std::vector<float> wide(fp8 ? nin : 0);
            for (size_t r = r0; r < r1; ++r) {
                const size_t s = r / nout, o = r - s * nout, i = single[s];
                const uint8_t* w = stack.matrix(expert_of[s]) + o * row_bytes;
                if (!q8 && !fp8) {
                    // The entry's rows of this range at once, so row_dots widens them together.
                    const size_t n = std::min(r1, (s + 1) * nout) - r;
                    row_dots(type, w, row_bytes, n, X + (i / per) * nin, nin, scales ? scales + expert_of[s] * scale_stride : nullptr, out + i * nout + o);
                    r += n - 1;
                    continue;
                }
                if (fp8) {
                    fp8_widen(w, wide.data(), nin);
                    const float* g = scales + expert_of[s] * scale_stride + (o >> weight.scale_shift) * (nin / quant::F8_E4M3_SCALE_INPUTS);
                    out[i * nout + o] = fp8_dot(wide.data(), X + (i / per) * nin, nin, g);
                    continue;
                }
                out[i * nout + o] = q8::dot(type, w, xq8_, i / per);
            }
        });
    }
    if (prompt_q8) {
        // Stretches of an expert's rows, handed out as workers free up, since experts carry different numbers of entries.
        const size_t R = 16, per_expert = (nout + R - 1) / R;
        std::vector<uint32_t> busy;
        for (size_t e = 0; e < n_expert; ++e)
            if (first[e + 1] > first[e]) busy.push_back((uint32_t)e);
        const size_t tasks = busy.size() * per_expert;
        if (!tasks) return;
        record_matrix_path(MatrixPath::block_int16);
        std::atomic<size_t> next{0};
        auto work = [&](int) {
            for (size_t t = next.fetch_add(1); t < tasks; t = next.fetch_add(1)) {
                const size_t e = busy[t / per_expert], o0 = (t % per_expert) * R, o1 = std::min(nout, o0 + R);
                q8::dot_block(type, stack.matrix(e) + o0 * row_bytes, row_bytes, o1 - o0, xq8_, expert_rows_.data() + first[e],
                              first[e + 1] - first[e], expert_outs_.data() + first[e], o0);
            }
        };
        held();
        if (threads_ <= 1 || (first[n_expert] * nout) < (size_t)threads_ * 64) work(0);
        else run_parallel(work);
        return;
    }
    // Float products: each expert's prompt entries read in place through the plain prompt product's row blocks, stretches of every expert's rows in one dispatch.
    std::vector<uint32_t> batch, busy;
    first.assign(n_expert + 1, 0);
    for (size_t e = 0; e < n_expert; ++e) {
        first[e] = batch.size();
        for (size_t c = g.start[e]; c < g.start[e + 1]; ++c)
            if (!decode[g.order[c] / k]) batch.push_back(g.order[c]);
        if (batch.size() > first[e]) busy.push_back((uint32_t)e);
    }
    first[n_expert] = batch.size();
    if (busy.empty() || !nout) return;
    if (type != quant::GGML_TYPE_F32 && !quant::Registry::instance().get(type)->dequantize) throw std::runtime_error("backend: no dequantizer for tensor type");
    record_matrix_path(dtype == Dtype::bf16 ? MatrixPath::bf16 : MatrixPath::f32);
    const quant::QuantType* qt = type == quant::GGML_TYPE_F32 ? nullptr : quant::Registry::instance().get(type);
    const size_t R = 8 * DOT_ROWS, per_expert = (nout + R - 1) / R, tasks = busy.size() * per_expert;
    std::atomic<size_t> next{0};
    auto work = [&](int w) {
        for (size_t t = next.fetch_add(1); t < tasks; t = next.fetch_add(1)) {
            const size_t e = busy[t / per_expert], o0 = (t % per_expert) * R, o1 = std::min(nout, o0 + R);
            const uint32_t* b = batch.data() + first[e];
            if (fp8) fp8_rows(w, stack.matrix(e), nin, o0, o1, scales + e * scale_stride, weight.scale_shift, first[e + 1] - first[e],
                              [&](size_t c) { return X + (b[c] / per) * nin; }, [&](size_t c) { return out + (size_t)b[c] * nout; });
            else float_rows(w, type, qt, stack.matrix(e), row_bytes, nin, o0, o1, scales ? scales + e * scale_stride : nullptr, first[e + 1] - first[e],
                            [&](size_t c) { return X + (b[c] / per) * nin; }, [&](size_t c) { return out + (size_t)b[c] * nout; });
        }
    };
    // No small-work cutoff as prompt_q8 has: one entry still widens its expert's whole matrix, which outweighs waking the pool (docs/src/backends-cpu.md).
    held();
    if (threads_ <= 1) work(0);
    else run_parallel(work);
}

} // namespace backend
