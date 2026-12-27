#pragma once
#include "backends/cpu/cpu_backend.hpp"

// The ops on rows of activations, members of CpuBackend: embedding, picks, norms, rotary embedding, activations, gates, mixes and convolutions.

namespace backend {

inline void CpuBackend::embed(Slice dst_s, WeightView weight, size_t nin,
           size_t nrows, const uint32_t* ids, size_t count) {
    embed_rows(at(dst_s), weight, nin, nrows, ids, count);
}

inline void CpuBackend::embed_rows(float* dst, WeightView weight, size_t nin, size_t nrows, const uint32_t* ids, size_t count) {
    const float* scales = weight.type == quant::GGML_TYPE_F8_E4M3 ? fp8_scales(weight, nin, nrows) : weight_scales(weight);
    const uint32_t type = weight.type;
    const uint8_t* rows = (const uint8_t*)bytes_at(weight.data);
    const quant::QuantType* qt = type == quant::GGML_TYPE_F32
                               ? nullptr : quant::Registry::instance().get(type);
    if (type != quant::GGML_TYPE_F32 && (!qt || !qt->dequantize))
        throw std::runtime_error("backend: unsupported embedding type");
    const size_t stride = quant::row_bytes(type, nin);
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] >= nrows) {
            std::fill_n(dst + i * nin, nin, 0.0f);
            continue;
        }
        const uint8_t* row = rows + (size_t)ids[i] * stride;
        if (qt) qt->dequantize(row, dst + i * nin, nin / qt->block_size);
        else std::memcpy(dst + i * nin, row, nin * sizeof(float));
        // An F8_E4M3 row takes its grid row's scale for each 128 inputs, NVFP4 its one scale.
        const float* g = type == quant::GGML_TYPE_F8_E4M3 ? scales + (size_t(ids[i]) >> weight.scale_shift) * (nin / quant::F8_E4M3_SCALE_INPUTS) : scales;
        if (scales)
            for (size_t j = 0; j < nin; ++j) dst[i * nin + j] *= g[type == quant::GGML_TYPE_F8_E4M3 ? j / quant::F8_E4M3_SCALE_INPUTS : 0];
    }
}

inline void CpuBackend::embed_ids(Slice dst_s, WeightView weight, size_t nin, size_t nrows, CSlice ids_s, size_t count) {
    weight_scales(weight);
    if (!count) return;
    span(*ids_s.buffer, ids_s.offset * sizeof(float), size_mul(count, sizeof(float)));
    span(*dst_s.buffer, dst_s.offset * sizeof(float), size_mul(size_mul(count, nin), sizeof(float)));
    const float* slots = at(ids_s);
    float* dst = at(dst_s);
    for (size_t i = 0; i < count; ++i) {
        uint32_t id;
        std::memcpy(&id, slots + i, sizeof(id));
        if (id < nrows) embed(Slice{dst_s.buffer, dst_s.offset + i * nin}, weight, nin, nrows, &id, 1);
        else std::fill(dst + i * nin, dst + (i + 1) * nin, 0.0f);
    }
}

inline void CpuBackend::argmax_rows(Slice ids_s, CSlice logits_s, size_t rows, size_t n, CSlice after, size_t skip) {
    if (!op_checks::argmax_rows(kRefusals, ids_s, logits_s, rows, n, after)) return;
    const float* logits = at(logits_s);
    const float* prior = after.buffer ? at(after) : nullptr;
    float* ids = at(ids_s);
    for (size_t r = 0; r < rows; ++r) {
        const float* row = logits + r * n;
        const size_t first = skip == 0 ? 1 : 0;
        uint32_t best = (uint32_t)first;
        bool nan = first < n && std::isnan(row[first]);
        for (size_t i = first + 1; i < n; ++i) {
            if (i == skip) continue;
            nan = nan || std::isnan(row[i]);
            if (row[i] > row[best]) best = (uint32_t)i;
        }
        if (first >= n || nan || !std::isfinite(row[best])) best = (uint32_t)n;
        if (prior) {
            uint32_t before;
            std::memcpy(&before, prior + r, sizeof(before));
            if (before >= n) best = (uint32_t)n;
        }
        std::memcpy(ids + r, &best, sizeof(best));
    }
}

inline void CpuBackend::argmax_part(Slice cands_s, CSlice logits_s, size_t rows, size_t n, size_t first, size_t slot, size_t slots, size_t skip) {
    const size_t own = part_skip(skip, first, n);
    if (!op_checks::argmax_part(kRefusals, cands_s, logits_s, rows, n, first, slot, slots, own)) return;
    const float* logits = at(logits_s);
    float* cands = at(cands_s);
    for (size_t r = 0; r < rows; ++r) {
        const float* row = logits + r * n;
        size_t best = own == 0 ? 1 : 0;
        bool bad = std::isnan(row[best]);
        for (size_t i = best + 1; i < n; ++i) {
            if (i == own) continue;
            bad = bad || std::isnan(row[i]);
            if (row[i] > row[best]) best = i;
        }
        float* out = cands + r * slots * 3;
        std::fill(out, out + slots * 3, 0.0f);
        out[slot * 3] = row[best];
        out[slot * 3 + 1] = float(first + best);
        out[slot * 3 + 2] = bad || row[best] == INFINITY ? 1.0f : 0.0f;
    }
}

inline void CpuBackend::argmax_pick(Slice ids_s, CSlice cands_s, size_t rows, size_t slots, size_t n, CSlice after) {
    if (!op_checks::argmax_pick(kRefusals, ids_s, cands_s, rows, slots, n, after)) return;
    const float* cands = at(cands_s);
    const float* prior = after.buffer ? at(after) : nullptr;
    float* ids = at(ids_s);
    for (size_t r = 0; r < rows; ++r) {
        const float* row = cands + r * slots * 3;
        size_t best = 0;
        bool bad = false;
        for (size_t s = 0; s < slots; ++s) {
            bad = bad || row[s * 3 + 2] != 0.0f;
            if (row[s * 3] > row[best * 3]) best = s;
        }
        uint32_t id = (uint32_t)row[best * 3 + 1];
        if (bad || !std::isfinite(row[best * 3])) id = (uint32_t)n;
        if (prior) {
            uint32_t before;
            std::memcpy(&before, prior + r, sizeof(before));
            if (before >= n) id = (uint32_t)n;
        }
        std::memcpy(ids + r, &id, sizeof(id));
    }
}

template <size_t Accs>
inline void CpuBackend::rms_norm_raw(float* dst, const float* src, const float* w, size_t n, float eps) {
    const float s = dot_raw<Accs>(src, src, n);
    float r = 1.0f / std::sqrt(s / (float)n + eps);
    __m256 rv = _mm256_set1_ps(r);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(src + i);
        __m256 wv = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(x, _mm256_mul_ps(rv, wv)));
    }
    for (; i < n; i++) dst[i] = src[i] * (r * w[i]);
}

inline void CpuBackend::rope_raw(float* x, const float* cos, const float* sin, int half) const {
    int i = 0;
    for (; i + 8 <= half; i += 8) {
        __m256 xa = _mm256_loadu_ps(x + i);
        __m256 xb = _mm256_loadu_ps(x + i + half);
        __m256 c = _mm256_loadu_ps(cos + i);
        __m256 s = _mm256_loadu_ps(sin + i);
        __m256 na = _mm256_fnmadd_ps(xb, s, _mm256_mul_ps(xa, c));
        __m256 nb = _mm256_fmadd_ps(xa, s, _mm256_mul_ps(xb, c));
        _mm256_storeu_ps(x + i, na);
        _mm256_storeu_ps(x + i + half, nb);
    }
    // The tail's multiply-adds are the body's, explicit, so a pair rotates alike in both whatever the compiler contracts.
    for (; i < half; i++) {
        int a = i, b = i + half;
        float xa = x[a], xb = x[b];
        x[a] = std::fma(-xb, sin[i], xa * cos[i]);
        x[b] = std::fma(xa, sin[i], xb * cos[i]);
    }
}

inline void CpuBackend::rms_norm_rows(Slice dst_s, CSlice src_s, CSlice w_s,
                   size_t rows, size_t n, size_t stride, float eps, RowRuns) {
    float* dst = at(dst_s);
    const float* src = at(src_s);
    const float* w = at(w_s);
    spread(rows, [&](size_t r) {
        rms_norm_raw(dst + r * stride, src + r * stride, w, n, eps);
    });
}

inline void CpuBackend::norm_rope_partial(Slice dst_s, CSlice src_s, size_t rows, size_t src_stride, size_t src_head_stride,
                       size_t heads, size_t head_dim, size_t rope_dim, CSlice w_s, float eps,
                       CSlice cos_s, CSlice sin_s, const uint32_t* pos, const RopeForm& form, RopeStreams streams) {
    if (!heads || !head_dim || !rope_dim || rope_dim % 2 || rope_dim > head_dim || form.offset > head_dim - rope_dim)
        throw std::runtime_error("backend: invalid partial rope dimensions");
    if (rows && !pos) throw std::runtime_error("backend: partial rope without positions");
    const size_t half = rope_dim / 2;
    if (!streams.count || (streams.count > 1 && !streams.of)) throw std::runtime_error("backend: invalid rope streams");
    // Only the gathering path holds a row's angles on the stack; one stream with a weight rotates any width, as it always has.
    if ((streams.count > 1 || !w_s.buffer || !form.plain()) && half > kRopeHalfMax)
        throw std::runtime_error("backend: a rope gathered from streams or without a norm rotates at most " + std::to_string(kRopeHalfMax) + " pairs");
    if (streams.count > 1)
        for (size_t j = 0; j < half; ++j)
            if (streams.of[j] >= streams.count) throw std::runtime_error("backend: a rope frequency names a stream past the row's streams");
    if (!rows) return;
    const size_t width = size_mul(heads, head_dim);
    span(*dst_s.buffer, dst_s.offset * sizeof(float), size_mul(size_mul(rows, width), sizeof(float)));
    const size_t last = size_add(size_add(size_mul(rows - 1, src_stride), size_mul(heads - 1, src_head_stride)), head_dim);
    span(*src_s.buffer, src_s.offset * sizeof(float), size_mul(last, sizeof(float)));
    if (w_s.buffer) span(*w_s.buffer, w_s.offset * sizeof(float), size_mul(head_dim, sizeof(float)));
    const size_t npos = size_mul(rows, streams.count);
    const size_t table = size_mul(size_add(*std::max_element(pos, pos + npos), 1), half * sizeof(float));
    span(*cos_s.buffer, cos_s.offset * sizeof(float), table);
    span(*sin_s.buffer, sin_s.offset * sizeof(float), table);
    float* dst = at(dst_s);
    const float* src = at(src_s);
    if ((const float*)dst == src && (src_stride != width || src_head_stride != head_dim))
        throw std::runtime_error("backend: partial rope in place over heads that are not contiguous");
    if (streams.count == 1 && w_s.buffer && form.plain()) {
        norm_rope_raw(dst, width, src, src_stride, src_head_stride, rows, heads, head_dim, half,
                      at(w_s), eps, at(cos_s), at(sin_s), pos);
        return;
    }
    // Each row's angles gathered from its streams' table rows, then the same rotation; the norm only where a weight is given.
    const float* w = w_s.buffer ? at(w_s) : nullptr;
    const float* cos = at(cos_s);
    const float* sin = at(sin_s);
    spread(rows, [&](size_t r) {
        float c[kRopeHalfMax], s[kRopeHalfMax];
        const uint32_t* p = pos + r * streams.count;
        for (size_t j = 0; j < half; ++j) {
            const size_t k = streams.count > 1 ? streams.of[j] : 0;
            c[j] = cos[(size_t)p[k] * half + j];
            s[j] = sin[(size_t)p[k] * half + j];
        }
        for (size_t h = 0; h < heads; h++) {
            float* head = dst + r * width + h * head_dim;
            const float* from = src + r * src_stride + h * src_head_stride;
            if (w) rms_norm_raw(head, from, w, head_dim, eps);
            else if (head != from) std::memmove(head, from, head_dim * sizeof(float));
            if (form.plain()) rope_raw(head, c, s, (int)half);
            else rope_form_raw(head + form.offset, c, s, half, form);
        }
    });
}

inline void CpuBackend::rope_form_raw(float* x, const float* cos, const float* sin, size_t half, const RopeForm& form) {
    for (size_t j = 0; j < half; ++j) {
        const size_t a = form.adjacent ? 2 * j : j, b = form.adjacent ? 2 * j + 1 : j + half;
        const float xa = x[a], xb = x[b], sn = form.inverse ? -sin[j] : sin[j];
        x[a] = std::fma(-xb, sn, xa * cos[j]);
        x[b] = std::fma(xa, sn, xb * cos[j]);
    }
}

inline void CpuBackend::norm_rope_raw(float* dst, size_t dst_stride, const float* src, size_t src_stride, size_t src_head_stride,
                   size_t rows, size_t heads, size_t head_dim, size_t half, const float* w, float eps,
                   const float* cos, const float* sin, const uint32_t* pos) {
    spread(rows, [&](size_t r) {
        const float* c = cos + (size_t)pos[r] * half;
        const float* s = sin + (size_t)pos[r] * half;
        for (size_t h = 0; h < heads; h++) {
            float* head = dst + r * dst_stride + h * head_dim;
            rms_norm_raw(head, src + r * src_stride + h * src_head_stride, w, head_dim, eps);
            rope_raw(head, c, s, (int)half);
        }
    });
}

inline void CpuBackend::gather_rows(Slice dst_s, CSlice src_s, size_t width,
                 const uint32_t* rows, size_t count) {
    if (!op_checks::gather_rows(kRefusals, dst_s, src_s, width, rows, count)) return;
    float* dst = at(dst_s);
    const float* src = at(src_s);
    for (size_t i = 0; i < count; ++i) std::memcpy(dst + i * width, src + size_t(rows[i]) * width, width * sizeof(float));
}

inline void CpuBackend::layer_norm_rows(Slice dst_s, CSlice src_s, CSlice w_s, CSlice b_s, size_t rows, size_t n, size_t stride, float eps) {
    if (!op_checks::layer_norm_rows(kRefusals, dst_s, src_s, w_s, b_s, rows, n, stride, eps)) return;
    float* dst = at(dst_s);
    const float* src = at(src_s);
    const float* w = at(w_s);
    const float* b = at(b_s);
    // The row's statistics in double, in element order, so a row's bits are its own whatever the threads.
    spread(rows, [&](size_t r) {
        const float* x = src + r * stride;
        double mean = 0.0, var = 0.0;
        for (size_t i = 0; i < n; ++i) mean += x[i];
        mean /= double(n);
        for (size_t i = 0; i < n; ++i) var += (x[i] - mean) * (x[i] - mean);
        const double inv = 1.0 / std::sqrt(var / double(n) + double(eps));
        float* y = dst + r * stride;
        for (size_t i = 0; i < n; ++i) y[i] = float((x[i] - mean) * inv * w[i] + b[i]);
    });
}

inline void CpuBackend::gelu(Slice dst_s, CSlice src_s, size_t n, GeluForm form) {
    span(*dst_s.buffer, dst_s.offset * sizeof(float), size_mul(n, sizeof(float)));
    span(*src_s.buffer, src_s.offset * sizeof(float), size_mul(n, sizeof(float)));
    float* dst = at(dst_s);
    const float* src = at(src_s);
    chunk(n, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; i++) dst[i] = gelu_of(src[i], form);
    });
}

inline void CpuBackend::add_bias(Slice dst_s, CSlice bias_s, size_t rows, size_t width, CSlice scale_s) {
    span(*dst_s.buffer, dst_s.offset * sizeof(float), size_mul(size_mul(rows, width), sizeof(float)));
    span(*bias_s.buffer, bias_s.offset * sizeof(float), size_mul(width, sizeof(float)));
    if (scale_s.buffer) span(*scale_s.buffer, scale_s.offset * sizeof(float), size_mul(width, sizeof(float)));
    float* dst = at(dst_s);
    const float* bias = at(bias_s);
    const float* scale = scale_s.buffer ? at(scale_s) : nullptr;
    spread(rows, [&](size_t r) {
        float* y = dst + r * width;
        if (scale)
            for (size_t i = 0; i < width; ++i) y[i] = (y[i] + bias[i]) * scale[i];
        else
            for (size_t i = 0; i < width; ++i) y[i] += bias[i];
    });
}

inline void CpuBackend::column_softplus(Slice dst_s, CSlice src_s, size_t rows, size_t width, bool join) {
    if (!rows || !width) throw std::runtime_error("cpu: invalid column softplus dimensions");
    span(*dst_s.buffer, dst_s.offset * sizeof(float), size_mul(width, sizeof(float)));
    span(*src_s.buffer, src_s.offset * sizeof(float), size_mul(size_mul(rows, width), sizeof(float)));
    float* dst = at(dst_s);
    const float* src = at(src_s);
    if (!join) std::fill_n(dst, width, 0.0f);
    for (size_t i = 0; i < rows * width; ++i) dst[i % width] += std::max(src[i], 0.0f) + std::log1p(std::exp(-std::fabs(src[i])));
}

inline void CpuBackend::mix_rows(Slice dst_s, CSlice table_s, size_t width, size_t table_rows, const uint32_t* idx, const float* weight, size_t rows,
              size_t taps) {
    if (!op_checks::mix_rows(kRefusals, dst_s, table_s, width, table_rows, idx, weight, rows, taps)) return;
    float* dst = at(dst_s);
    const float* table = at(table_s);
    spread(rows, [&](size_t r) {
        float* y = dst + r * width;
        for (size_t i = 0; i < width; ++i) {
            float acc = 0.0f;
            for (size_t k = 0; k < taps; ++k) acc = std::fma(weight[r * taps + k], table[(size_t)idx[r * taps + k] * width + i], acc);
            y[i] += acc;
        }
    });
}

inline void CpuBackend::silu_mul(Slice dst_s, CSlice gate_s, CSlice up_s, size_t n, Glu glu, RowRuns) {
    check_glu(glu);
    float* dst = at(dst_s);
    const float* gate = at(gate_s);
    const float* up = at(up_s);
    if (glu.limit > 0.0f) {
        for (const CSlice& s : {CSlice(dst_s), gate_s, up_s}) span(*s.buffer, s.offset * sizeof(float), size_mul(n, sizeof(float)));
        chunk(n, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; i++) dst[i] = swiglu(gate[i], up[i], glu);
        });
        return;
    }
    const Glu plain{0.0f, glu.form, 0.0f};
    chunk(n, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; i++) dst[i] = swiglu(gate[i], up[i], plain);
    });
}

inline void CpuBackend::softcap(Slice x_s, size_t n, float cap) {
    if (!op_checks::softcap(kRefusals, x_s, n, cap)) return;
    float* x = at(x_s);
    chunk(n, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; i++) x[i] = std::tanh(x[i] / cap) * cap;
    });
}

inline void CpuBackend::clamped_relu_sq(Slice dst_s, CSlice src_s, size_t n, float cap) {
    if (!op_checks::clamped_relu_sq(kRefusals, dst_s, src_s, n, cap)) return;
    float* dst = at(dst_s);
    const float* src = at(src_s);
    chunk(n, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; i++) {
            const float t = cap * tanh_exact(src[i] / cap), c = t < 0.0f ? 0.0f : t;
            dst[i] = c * c;
        }
    });
}

inline float CpuBackend::gelu_of(float x, GeluForm form) {
    const double d = x;
    if (form == GeluForm::erf) return float(0.5 * d * (1.0 + std::erf(d * 0.70710678118654752440)));
    return float(0.5 * d * (1.0 + std::tanh(0.79788456080286535588 * (d + 0.044715 * d * d * d))));
}

inline float CpuBackend::decay_of(float g) {
    const float d = std::exp(g);
    return d < std::numeric_limits<float>::min() ? 0.0f : d;
}

inline void CpuBackend::group_rms_norm_items(const NormRows* items, size_t n, CSlice w, size_t rows, size_t groups, size_t dim, float eps, RowRuns runs) {
    for (size_t i = 0; i < n; ++i) norm_one(items[i].dst, items[i].src, w, rows, groups, dim, eps, runs, items[i].from, items[i].into);
}

inline void CpuBackend::norm_one(Slice dst_s, CSlice src_s, CSlice w_s, size_t rows, size_t groups, size_t dim, float eps, RowRuns runs, const NormSource& from,
              const NormProduct& into) {
    if (!groups || !dim || !std::isfinite(eps) || eps <= 0.0f)
        throw std::runtime_error("backend: invalid grouped RMS norm dimensions or epsilon");
    if (!rows) return;
    const size_t width = size_mul(groups, dim), count = size_mul(rows, width);
    const NormSource f = from.resolve(src_s, groups, width);
    if (f.split > groups || f.stride < size_mul(f.split, dim) || f.rest_stride < size_mul(groups - f.split, dim))
        throw std::runtime_error("backend: invalid grouped RMS norm sources");
    const bool flat = f.contiguous(src_s, groups, width);
    // Each source's extent, rows stride floats apart, and whether dst is exactly it.
    const size_t an = f.split ? size_mul(rows - 1, f.stride) + f.split * dim : 0;
    const size_t bn = f.split < groups ? size_mul(rows - 1, f.rest_stride) + (groups - f.split) * dim : 0;
    validate_float_slice(dst_s, count);
    if (an) validate_float_slice(src_s, an);
    if (bn) validate_float_slice(f.rest, bn);
    validate_float_slice(w_s, width);
    const CSlice dst = dst_s;
    if ((an && overlaps(dst, count, src_s, an) && !(flat && same_slice(dst, count, src_s, count))) || (bn && !flat && overlaps(dst, count, f.rest, bn)))
        throw std::runtime_error("backend: grouped RMS norm output must be disjoint or exactly in place");
    if (overlaps(dst, count, w_s, width))
        throw std::runtime_error("backend: grouped RMS norm output overlaps its weights");
    float* out = at(dst_s);
    const float* x = an ? at(src_s) : nullptr;
    const float* y = bn ? at(f.rest) : nullptr;
    const float* w = at(w_s);
    spread(rows, [&](size_t r) {
        for (size_t g = 0; g < groups; ++g) {
            const float* in = g < f.split ? x + r * f.stride + g * dim : y + r * f.rest_stride + (g - f.split) * dim;
            rms_norm_raw(out + r * width + g * dim, in, w + g * dim, dim, eps);
        }
    });
    norm_product(dst, into, rows, width, runs);
}

inline void CpuBackend::silu_scaled(Slice dst_s, CSlice src_s, size_t rows, size_t width, float scale, RowRuns runs) {
    const size_t count = op_checks::silu_scaled(kRefusals, dst_s, src_s, rows, width, scale, runs);
    if (!count) return;
    float* out = at(dst_s);
    const float* x = at(src_s);
    chunk(count, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) out[i] = silu_of(x[i] * scale);
    });
}

inline void CpuBackend::unit_rows(Slice dst_s, Slice norms_s, CSlice src_s, size_t rows, size_t n, float gain, float eps, RowScale mode) {
    if (!op_checks::unit_rows(kRefusals, dst_s, norms_s, src_s, rows, n)) return;
    float* dst = at(dst_s);
    const float* src = at(src_s);
    float* norms = norms_s.buffer ? at(norms_s) : nullptr;
    spread(rows, [&](size_t r) {
        const float* x = src + r * n;
        float* y = dst + r * n;
        float scale = gain;
        if (mode != RowScale::none) {
            double sum = 0.0;
            for (size_t i = 0; i < n; ++i) sum += double(x[i]) * double(x[i]);
            const float norm = std::sqrt(std::max(float(mode == RowScale::rms ? sum / double(n) : sum), std::numeric_limits<float>::min()));
            if (norms) norms[r] = norm;
            scale = gain / (norm + eps);
        }
        for (size_t i = 0; i < n; ++i) y[i] = x[i] * scale;
    });
}

inline void CpuBackend::sigmoid_gate_rows(Slice msg_s, CSlice q_s, CSlice s_s, CSlice v_s, CSlice bias_s, CSlice scale_s, size_t rows, size_t width, const uint32_t* q_rows,
                   const uint32_t* from) {
    if (!op_checks::sigmoid_gate_rows(kRefusals, msg_s, q_s, s_s, v_s, bias_s, scale_s, rows, width, q_rows, from)) return;
    float* msg = at(msg_s);
    const float *q = at(q_s), *sv = at(s_s), *v = at(v_s), *bias = at(bias_s), *scale = at(scale_s);
    for (size_t r = 0; r < rows; ++r) {
        float* y = msg + r * width;
        if (from[r] == UINT32_MAX) {
            std::fill(y, y + width, 0.0f);
            continue;
        }
        const float *qr = q + size_t(q_rows[r]) * width, *sr = sv + size_t(from[r]) * width, *vr = v + size_t(from[r]) * width, g = scale[q_rows[r]];
        for (size_t i = 0; i < width; ++i) y[i] = vr[i] / (1.0f + std::exp(-(qr[i] + sr[i] + bias[i]))) * g;
    }
}

inline void CpuBackend::tap_weighted_rows(Slice dst_s, CSlice src_s, size_t width, const uint32_t* idx, size_t rows, size_t taps, CSlice base_s, CSlice coeff_s, size_t coeff_stride,
                       size_t group, bool accumulate) {
    size_t src_rows;
    if (!op_checks::tap_weighted_rows(kRefusals, dst_s, src_s, width, idx, rows, taps, base_s, coeff_s, coeff_stride, group, src_rows)) return;
    float* dst = at(dst_s);
    const float *src = src_rows ? at(src_s) : nullptr, *base = at(base_s), *coeff = at(coeff_s);
    const size_t G = width / group;
    // The taps sum in order before the row adds into dst, as the convolution's own output then a residual add would.
    spread(rows, [&](size_t r) {
        float* y = dst + r * width;
        const uint32_t* from = idx + r * taps;
        const float* a = coeff + r * coeff_stride;
        for (size_t c = 0; c < width; ++c) {
            float sum = 0.0f;
            for (size_t t = 0; t < taps; ++t)
                if (from[t] != UINT32_MAX) sum += (base[t * width + c] + a[t * G + c / group]) * src[size_t(from[t]) * width + c];
            y[c] = accumulate ? y[c] + sum : sum;
        }
    });
}

inline void CpuBackend::chain_pick(Slice next_s, CSlice score_s, CSlice cand_s, size_t seqs, size_t steps, size_t k) {
    if (!op_checks::chain_pick(kRefusals, next_s, score_s, cand_s, seqs, steps, k)) return;
    float* next = at(next_s);
    const float *score = at(score_s), *cand = at(cand_s);
    // Only the rows the walk reads are refused over a NaN; a step's other rows may never have been scored.
    const auto best = [&](const float* row) {
        refuse_nan(row, k, "a chain pick");
        size_t j = 0;
        for (size_t c = 1; c < k; ++c)
            if (row[c] > row[j]) j = c;
        return j;
    };
    for (size_t i = 0; i < seqs; ++i) {
        size_t j = best(score + i * k * k);
        for (size_t t = 0; t < steps; ++t) {
            put_u32(next, t * seqs + i, u32_at(cand, (t * seqs + i) * k + j));
            if (t + 1 < steps) j = best(score + ((t + 1) * seqs + i) * k * k + j * k);
        }
    }
}

inline void CpuBackend::signed_sqrt_gate(Slice dst_s, CSlice key_s, CSlice query_s, CSlice value_s,
                      size_t rows, size_t groups, size_t dim, RowRuns runs, ZeroSign zero) {
    if (!op_checks::signed_sqrt_gate(kRefusals, dst_s, key_s, query_s, value_s, rows, groups, dim, runs)) return;
    const size_t width = groups * dim;
    float* out = at(dst_s);
    const float* key = at(key_s);
    const float* query = at(query_s);
    const float* value = at(value_s);
    const float sqrt_dim = std::sqrt(float(dim));
    spread(rows, [&](size_t r) {
        for (size_t g = 0; g < groups; ++g) {
            const size_t offset = r * width + g * dim;
            const float score = dot_raw<8>(key + offset, query + offset, dim) / sqrt_dim;
            const float magnitude = std::max(std::fabs(score), 1e-6f);
            const float at_zero = zero == ZeroSign::kept ? std::copysign(1.0f, score) : 0.0f;
            const float sign = score > 0.0f ? 1.0f : score < 0.0f ? -1.0f : score == 0.0f ? at_zero : score;
            const float gate = sigmoid_of(sign * std::sqrt(magnitude));
            for (size_t d = 0; d < dim; ++d) out[offset + d] = value[r * dim + d] * gate;
        }
    });
}

inline void CpuBackend::gated_rms_norm(Slice dst_s, CSlice x_s, CSlice z_s, CSlice w_s, size_t rows, size_t heads, size_t dim, float eps,
                    RowRuns, NormGate gate) {
    if (!op_checks::gated_rms_norm(kRefusals, dst_s, x_s, z_s, w_s, rows, heads, dim, gate)) return;
    float* dst = at(dst_s);
    const float* x = at(x_s);
    const float* z = at(z_s);
    const float* w = at(w_s);
    spread(rows, [&](size_t r) {
        for (size_t h = 0; h < heads; ++h) {
            const size_t o = (r * heads + h) * dim;
            if (gate == NormGate::silu_first) {
                for (size_t i = 0; i < dim; ++i) dst[o + i] = x[o + i] * silu_of(z[o + i]);
                rms_norm_raw(dst + o, dst + o, w + h * dim, dim, eps);
                continue;
            }
            rms_norm_raw(dst + o, x + o, w, dim, eps);
            if (gate == NormGate::silu) {
                for (size_t i = 0; i < dim; ++i) dst[o + i] = dst[o + i] * silu_of(z[o + i]);
            } else {
                for (size_t i = 0; i < dim; ++i) dst[o + i] = dst[o + i] * sigmoid_of(z[o + i]);
            }
        }
    });
}

inline void CpuBackend::sigmoid_mul(Slice dst_s, CSlice x_s, CSlice gate_s, size_t rows, size_t heads, size_t dim,
                 size_t gate_stride, size_t gate_head_stride, RowRuns) {
    if (!op_checks::sigmoid_mul(kRefusals, dst_s, x_s, gate_s, rows, heads, dim, gate_stride, gate_head_stride)) return;
    const size_t width = heads * dim;
    float* dst = at(dst_s);
    const float* x = at(x_s);
    const float* gate = at(gate_s);
    spread(rows, [&](size_t r) {
        for (size_t h = 0; h < heads; ++h) {
            const float* g = gate + r * gate_stride + h * gate_head_stride;
            const size_t o = r * width + h * dim;
            for (size_t d = 0; d < dim; ++d) dst[o + d] = sigmoid_gate(x[o + d], g[d]);
        }
    });
}

inline void CpuBackend::tanh_gate_add(Slice dst_s, CSlice x_s, CSlice y_s, CSlice gate_s, size_t rows, size_t heads, size_t dim, size_t gate_stride) {
    if (!op_checks::tanh_gate_add(kRefusals, dst_s, x_s, y_s, gate_s, rows, heads, dim, gate_stride)) return;
    const size_t width = heads * dim;
    float* dst = at(dst_s);
    const float* x = at(x_s);
    const float* y = at(y_s);
    const float* gate = at(gate_s);
    spread(rows, [&](size_t r) {
        for (size_t h = 0; h < heads; ++h) {
            const float t = tanh_exact(gate[r * gate_stride + h]);
            const size_t o = r * width + h * dim;
            for (size_t d = 0; d < dim; ++d) dst[o + d] = x[o + d] + t * y[o + d];
        }
    });
}

inline void CpuBackend::l2_clip(std::initializer_list<ClipRows> items, size_t rows, RowRuns) {
    if (items.size() > kClipItems) throw std::runtime_error("backend: invalid l2 clip dimensions");
    for (const ClipRows& item : items) {
        const size_t width = size_mul(item.heads, item.dim);
        if (!item.heads || !item.dim || item.stride < width) throw std::runtime_error("backend: invalid l2 clip dimensions");
    }
    if (!rows) return;
    for (const ClipRows& item : items) clip_rows(item, rows);
}

inline void CpuBackend::clip_rows(const ClipRows& item, size_t rows) {
    const size_t heads = item.heads, dim = item.dim, stride = item.stride, width = size_mul(heads, dim);
    const float threshold = item.threshold;
    span(*item.x.buffer, item.x.offset * sizeof(float), size_mul(size_add(size_mul(rows - 1, stride), width), sizeof(float)));
    if (item.scale.buffer) span(*item.scale.buffer, item.scale.offset * sizeof(float), size_mul(width, sizeof(float)));
    if (item.row_scale.buffer) span(*item.row_scale.buffer, item.row_scale.offset * sizeof(float), size_mul(rows, sizeof(float)));
    float* x = at(item.x);
    const float* scale = item.scale.buffer ? at(item.scale) : nullptr;
    const float* row_scale = item.row_scale.buffer ? at(item.row_scale) : nullptr;
    spread(rows, [&](size_t r) {
        for (size_t h = 0; h < heads; ++h) {
            float* v = x + r * stride + h * dim;
            if (scale)
                for (size_t d = 0; d < dim; ++d) v[d] *= scale[h * dim + d];
            double ss = 0.0;
            for (size_t d = 0; d < dim; ++d) ss += double(v[d]) * double(v[d]);
            const float c = std::min(1.0f, threshold / (float(std::sqrt(ss)) + 1e-6f));
            for (size_t d = 0; d < dim; ++d) v[d] *= c;
            if (row_scale)
                for (size_t d = 0; d < dim; ++d) v[d] *= row_scale[r];
        }
    });
}

inline void CpuBackend::query_mix(std::initializer_list<QueryMixRows> items, size_t rows, size_t dim, size_t stride, float eps, RowRuns) {
    if (!items.size() || items.size() > kQueryMixItems) throw std::runtime_error("backend: invalid query mix dimensions");
    for (const QueryMixRows& it : items) {
        if (it.norm[0].buffer && (it.nq > kQueryMixNorms || !it.norm[it.nq - 1].buffer)) throw std::runtime_error("backend: a normed query mix without a norm for each query");
        mix_queries(it.out, it.src, it.queries, rows, it.n, it.nq, dim, stride, eps);
        for (size_t q = 0; it.norm[0].buffer && q < it.nq; ++q)
            rms_norm_rows(Slice{it.out.buffer, it.out.offset + q * dim}, Slice{it.out.buffer, it.out.offset + q * dim}, it.norm[q], rows, dim, it.nq * dim, it.norm_eps, {});
    }
}

inline void CpuBackend::mix_queries(Slice out_s, CSlice src_s, CSlice q_s, size_t rows, size_t n, size_t nq, size_t dim, size_t stride, float eps) {
    constexpr size_t kItems = 16;
    if (!n || n > kItems || !nq || !dim || stride < size_mul(n, dim)) throw std::runtime_error("backend: invalid query mix dimensions");
    if (!rows) return;
    span(*out_s.buffer, out_s.offset * sizeof(float), size_mul(size_mul(rows, size_mul(nq, dim)), sizeof(float)));
    span(*src_s.buffer, src_s.offset * sizeof(float), size_mul(size_add(size_mul(rows - 1, stride), size_mul(n, dim)), sizeof(float)));
    span(*q_s.buffer, q_s.offset * sizeof(float), size_mul(size_mul(nq, dim), sizeof(float)));
    float* out = at(out_s);
    const float* src = at(src_s);
    const float* queries = at(q_s);
    const double root = std::sqrt(double(dim));
    spread(rows, [&](size_t r) {
        const float* row = src + r * stride;
        float inv[kItems];
        for (size_t i = 0; i < n; ++i) {
            double ss = 0.0;
            for (size_t d = 0; d < dim; ++d) ss += double(row[i * dim + d]) * double(row[i * dim + d]);
            inv[i] = float(1.0 / std::sqrt(ss / double(dim) + double(eps)));
        }
        for (size_t q = 0; q < nq; ++q) {
            const float* qv = queries + q * dim;
            double p[kItems], top = -std::numeric_limits<double>::infinity(), total = 0.0;
            for (size_t i = 0; i < n; ++i) {
                double dot = 0.0;
                for (size_t d = 0; d < dim; ++d) dot += double(qv[d]) * double(row[i * dim + d] * inv[i]);
                p[i] = dot / root;
                top = std::max(top, p[i]);
            }
            for (size_t i = 0; i < n; ++i) total += (p[i] = std::exp(p[i] - top));
            float* o = out + (r * nq + q) * dim;
            for (size_t d = 0; d < dim; ++d) {
                double acc = 0.0;
                for (size_t i = 0; i < n; ++i) acc += p[i] * double(row[i * dim + d] * inv[i]);
                o[d] = float(acc / total);
            }
        }
    });
}

inline void CpuBackend::gate_mix(Slice out_s, CSlice h_s, CSlice m_s, CSlice f_s, CSlice g_s, size_t rows, size_t width, size_t out_stride, size_t h_stride, size_t m_stride, MixForm form,
              RowRuns runs, CSlice norm, float eps) {
    const bool lerp = form == MixForm::sigmoid_lerp;
    const auto strided = [&](size_t stride) { return size_mul(size_add(size_mul(rows - 1, stride), width), sizeof(float)); };
    const size_t packed = size_mul(size_mul(rows, width), sizeof(float));
    span(*out_s.buffer, out_s.offset * sizeof(float), strided(out_stride));
    span(*h_s.buffer, h_s.offset * sizeof(float), strided(h_stride));
    span(*m_s.buffer, m_s.offset * sizeof(float), strided(m_stride));
    span(*f_s.buffer, f_s.offset * sizeof(float), packed);
    if (!lerp) span(*g_s.buffer, g_s.offset * sizeof(float), packed);
    float* out = at(out_s);
    const float *h = at(h_s), *m = at(m_s), *f = at(f_s), *g = lerp ? nullptr : at(g_s);
    spread(rows, [&](size_t r) {
        for (size_t d = 0; d < width; ++d) {
            const size_t i = r * width + d;
            // The interpolation rounds as the pin graph does: the difference, its product with the gate, then the sum.
            if (lerp) out[r * out_stride + d] = m[r * m_stride + d] + sigmoid_of(f[i]) * (h[r * h_stride + d] - m[r * m_stride + d]);
            else out[r * out_stride + d] = (1.0f - std::tanh(f[i])) * h[r * h_stride + d] + std::tanh(g[i]) * m[r * m_stride + d];
        }
    });
    if (norm.buffer) rms_norm_rows(out_s, out_s, norm, rows, width, out_stride, eps, runs);
}

inline void CpuBackend::copy_rows(Slice dst_s, size_t dst_stride, CSlice src_s, size_t src_stride, size_t rows, size_t width, bool add) {
    if (!op_checks::copy_rows(kRefusals, dst_s, dst_stride, src_s, src_stride, rows, width)) return;
    float* dst = at(dst_s);
    const float* src = at(src_s);
    spread(rows, [&](size_t r) {
        float* d = dst + r * dst_stride;
        const float* s = src + r * src_stride;
        if (add)
            for (size_t i = 0; i < width; ++i) d[i] += s[i];
        else
            std::memmove(d, s, width * sizeof(float));
    });
}

inline void CpuBackend::conv_one(Slice out_s, CSlice x_s, const DepthwiseConv& a, size_t layer, const StateView* views, size_t n_views) {
    const size_t C = a.channels, T = a.taps;
    const bool dynamic = a.dyn.buffer != nullptr, ring = a.history == ConvHistory::ring, given = a.residual_from == ConvResidual::given;
    if (!C || !T || !a.dilation || !(a.divisor > 0.0f) || !std::isfinite(a.divisor) || given != (a.residual.buffer != nullptr) ||
        (dynamic && (!a.dyn_heads || C % a.dyn_heads || a.dyn_stride < size_mul(a.dyn_heads, T))))
        throw std::runtime_error("backend: invalid depthwise convolution dimensions");
    const size_t H = size_mul(T - 1, a.dilation);
    if (ring && (!a.ring_rows || a.ring_rows < H)) throw std::runtime_error("backend: depthwise convolution ring shorter than its history");
    const size_t rows = check_state_views(views, n_views, layer);
    if (!rows) return;
    const size_t count = size_mul(rows, C), wcount = size_mul(C, T);
    const size_t dcount = dynamic ? size_add(size_mul(rows - 1, a.dyn_stride), size_mul(a.dyn_heads, T)) : 0;
    const size_t os = a.out_stride ? a.out_stride : C, oext = size_add(size_mul(rows - 1, os), C);
    const bool strided = os != C || a.accumulate;
    if (os < C) throw std::runtime_error("backend: depthwise convolution output rows overlap");
    validate_float_slice(out_s, oext);
    validate_float_slice(x_s, count);
    validate_float_slice(a.w, wcount);
    if (given) validate_float_slice(a.residual, count);
    if (dynamic) validate_float_slice(a.dyn, dcount);
    const CSlice outc = out_s;
    if ((overlaps(outc, oext, x_s, count) && (strided || !same_slice(outc, count, x_s, count))) ||
        (given && overlaps(outc, oext, a.residual, count) && (strided || !same_slice(outc, count, a.residual, count))))
        throw std::runtime_error("backend: depthwise convolution output must be disjoint or exactly its input or residual");
    if (overlaps(outc, oext, a.w, wcount) || (dynamic && overlaps(outc, oext, a.dyn, dcount)))
        throw std::runtime_error("backend: depthwise convolution output overlaps its taps");
    std::vector<size_t> first(n_views);
    for (size_t i = 0; i < n_views; ++i) {
        if (i) first[i] = first[i - 1] + views[i - 1].nq;
        StateStorage& storage = *views[i].storage;
        const size_t base = ring ? a.ring_offset : storage.shape().slot_floats();
        if (storage.slot_floats(layer) < size_add(base, size_mul(ring ? a.ring_rows : H, C)))
            throw std::runtime_error("backend: depthwise convolution history outside the state slot");
        Buffer& state = storage.layer(layer);
        if (!dynamic_cast<CpuBuffer*>(&state)) throw std::runtime_error("backend: state storage does not belong to the CPU backend");
        span(state, 0, size_mul(storage.slots(), storage.slot_bytes(layer)));
        const CSlice state_slice{&state, 0};
        const size_t state_count = state.size() / sizeof(float);
        if (overlaps(state_slice, state_count, outc, oext) || overlaps(state_slice, state_count, x_s, count) || overlaps(state_slice, state_count, a.w, wcount) ||
            (given && overlaps(state_slice, state_count, a.residual, count)) || (dynamic && overlaps(state_slice, state_count, a.dyn, dcount)))
            throw std::runtime_error("backend: depthwise convolution operands overlap the state layer");
    }
    const float* x = at(x_s);
    const float* w = at(a.w);
    const float* dyn = dynamic ? at(a.dyn) : nullptr;
    const float* residual = given ? at(a.residual) : nullptr;
    float* out = at(out_s);
    const size_t block = 64, blocks = (C + block - 1) / block, group = dynamic ? C / a.dyn_heads : C, R = a.ring_rows, dil = a.dilation;
    spread(size_mul(n_views, blocks), [&](size_t t) {
        const StateView& v = views[t / blocks];
        const size_t c0 = (t % blocks) * block, B = std::min(block, C - c0);
        const size_t base = ring ? a.ring_offset : v.storage->shape().slot_floats();
        const float* src = state_slot(*v.storage, layer, v.src) + base;
        float* dst = state_slot(*v.storage, layer, v.dst) + base;
        if (ring && v.src != v.dst)
            for (size_t r = 0; r < R; ++r) std::copy(src + r * C + c0, src + r * C + c0 + B, dst + r * C + c0);
        // win holds position p's raw row at p % H; positions before 0 are never read.
        std::vector<float> win(size_mul(H, B)), zero(B);
        std::vector<const float*> tap_rows(T);
        for (size_t j = 1; j <= H && j <= v.length; ++j) {
            const size_t p = v.length - j;
            const float* row = ring ? dst + (p % R) * C : src + (H - j) * C;
            std::copy(row + c0, row + c0 + B, win.begin() + (p % H) * B);
        }
        for (size_t b = 0; b < v.nq; ++b) {
            const size_t g = first[t / blocks] + b, pos = v.length + b;
            const float* dr = dynamic ? dyn + g * a.dyn_stride : nullptr;
            const bool keep = ring && b + R >= v.nq;
            // Each tap's samples for the block: the current row, a window row, or zeros before position 0.
            for (size_t k = 0; k < T; ++k) {
                const size_t lag = (T - 1 - k) * dil;
                tap_rows[k] = !lag ? x + g * C + c0 : pos >= lag ? win.data() + ((pos - lag) % H) * B : zero.data();
            }
            for (size_t cc = 0; cc < B; ++cc) {
                const size_t c = c0 + cc, index = g * C + c;
                const float now = x[index];
                const float* wc = w + c * T;
                const float* dc = dynamic ? dr + (c / group) * T : nullptr;
                float acc = 0.0f;
                for (size_t k = 0; k < T; ++k) {
                    const float sample = tap_rows[k][cc];
                    const float wk = dynamic ? wc[k] + dc[T - 1 - k] : wc[k];
                    acc = k ? std::fma(wk, sample, acc) : wk * sample;
                }
                if (H) win[(pos % H) * B + cc] = now;
                if (keep) dst[(pos % R) * C + c] = now;
                const float y = a.act == ConvAct::silu ? silu_of(acc) : acc;
                const float sum = a.residual_from == ConvResidual::input ? now + y : given ? residual[index] + y : y;
                const float v = a.divisor == 1.0f ? sum : sum / a.divisor;
                float& ov = out[g * os + c];
                ov = a.accumulate ? ov + v : v;
            }
        }
        // A tail keeps the last H positions, oldest first, zero before position 0.
        if (!ring)
            for (size_t j = 0; j < H; ++j) {
                const size_t total = v.length + v.nq;
                float* row = dst + j * C + c0;
                if (total >= H - j) std::copy(win.begin() + ((total - (H - j)) % H) * B, win.begin() + ((total - (H - j)) % H) * B + B, row);
                else std::fill(row, row + B, 0.0f);
            }
    });
}

inline void CpuBackend::causal_conv_silu(Slice out_s, CSlice x_s, CSlice w_s, size_t layer, const StateView* views, size_t n_views) {
    const size_t rows = check_state_views(views, n_views, layer);
    if (!rows) return;
    const StateShape& shape = views[0].storage->shape();
    const size_t C = shape.channels(), T = kConvTaps, carried = size_mul(shape.v_heads, shape.matrix_floats());
    const size_t bytes = size_mul(size_mul(rows, C), sizeof(float));
    span(*out_s.buffer, out_s.offset * sizeof(float), bytes);
    span(*x_s.buffer, x_s.offset * sizeof(float), bytes);
    span(*w_s.buffer, w_s.offset * sizeof(float), size_mul(size_mul(C, T), sizeof(float)));
    float* out = at(out_s);
    const float* x = at(x_s);
    const float* w = at(w_s);
    std::vector<size_t> first(n_views);
    std::vector<const float*> srcs(n_views);
    std::vector<float*> dsts(n_views);
    for (size_t i = 0; i < n_views; ++i) {
        if (i) first[i] = first[i - 1] + views[i - 1].nq;
        srcs[i] = state_slot(*views[i].storage, layer, views[i].src) + carried;
        dsts[i] = state_slot(*views[i].storage, layer, views[i].dst) + carried;
    }
    const auto task = [&](size_t t) {
        const size_t vi = t / C, c = t % C;
        const StateView& v = views[vi];
        const float* src = srcs[vi];
        float* dst = dsts[vi];
        float win[kConvTaps - 1];
        for (size_t j = 0; j + 1 < T; ++j) win[j] = v.length + j >= T - 1 ? src[j * C + c] : 0.0f;
        const float* wc = w + c * T;
        for (size_t b = 0; b < v.nq; ++b) {
            const size_t row = (first[vi] + b) * C + c;
            const float now = x[row];
            float acc = wc[0] * win[0];
            for (size_t j = 1; j + 1 < T; ++j) acc = std::fma(wc[j], win[j], acc);
            acc = std::fma(wc[T - 1], now, acc);
            out[row] = silu_of(acc);
            for (size_t j = 0; j + 2 < T; ++j) win[j] = win[j + 1];
            win[T - 2] = now;
        }
        for (size_t j = 0; j + 1 < T; ++j) dst[j * C + c] = win[j];
    };
    const size_t tasks = n_views * C;
    const size_t nt = (size_t)std::max(threads_, 1);
    held();
    if (nt <= 1 || rows * C < ((size_t)1 << 15)) {
        for (size_t t = 0; t < tasks; ++t) task(t);
        return;
    }
    const size_t per = (tasks + nt - 1) / nt;
    run_parallel([&](int wk) {
        for (size_t t = (size_t)wk * per, e = std::min(tasks, t + per); t < e; ++t) task(t);
    });
}

inline void CpuBackend::add(Slice dst_s, CSlice src_s, size_t n) {
    float* dst = at(dst_s);
    const float* src = at(src_s);
    chunk(n, [&](size_t begin, size_t end) {
        size_t i = begin;
        for (; i + 8 <= end; i += 8)
            _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i),
                                                    _mm256_loadu_ps(src + i)));
        for (; i < end; i++) dst[i] += src[i];
    });
}

} // namespace backend
