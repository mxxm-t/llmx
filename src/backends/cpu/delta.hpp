#pragma once
#include "backends/cpu/cpu_backend.hpp"

// The gated delta rule, members of CpuBackend: the prologue over the rows and the step of each head's state.

namespace backend {

inline void CpuBackend::gated_delta_rule(Slice out_s, CSlice qkv_s, CSlice alpha_s, CSlice b_s, CSlice a_s, CSlice dt_bias_s,
                      size_t layer, const StateView* views, size_t n_views,
                      float decay_floor) {
    const size_t rows = check_state_views(views, n_views, layer);
    if (!rows) return;
    const size_t steps = views[0].storage->shape().steps;
    if (!steps) throw std::runtime_error("backend: a delta rule of no steps");
    if (steps == 1 && decay_floor == -std::numeric_limits<float>::infinity())
        delta_rows<false>(out_s, qkv_s, alpha_s, b_s, a_s, dt_bias_s, layer, views, n_views, rows, decay_floor);
    else
        delta_rows<true>(out_s, qkv_s, alpha_s, b_s, a_s, dt_bias_s, layer, views, n_views, rows, decay_floor);
}

template <bool kProduct>
inline void CpuBackend::delta_rows(Slice out_s, CSlice qkv_s, CSlice alpha_s, CSlice b_s, CSlice a_s, CSlice dt_bias_s,
                size_t layer, const StateView* views, size_t n_views, size_t rows, float decay_floor) {
    const StateShape& shape = views[0].storage->shape();
    const size_t Hk = shape.k_heads, Hv = shape.v_heads, Dk = shape.k_dim, Dv = shape.v_dim, C = shape.channels(), R = kProduct ? shape.steps : 1;
    // A row's normed q and its R keys, then its R x Hv betas and Hv decays.
    const size_t qk = size_mul(Hk, Dk), matrix = shape.matrix_floats(), nstride = size_mul(1 + R, qk), gstride = size_mul(1 + R, Hv);
    span(*out_s.buffer, out_s.offset * sizeof(float), size_mul(size_mul(rows, Hv * Dv), sizeof(float)));
    span(*qkv_s.buffer, qkv_s.offset * sizeof(float), size_mul(size_mul(rows, C), sizeof(float)));
    span(*alpha_s.buffer, alpha_s.offset * sizeof(float), size_mul(size_mul(rows, Hv), sizeof(float)));
    span(*b_s.buffer, b_s.offset * sizeof(float), size_mul(size_mul(rows, size_mul(R, Hv)), sizeof(float)));
    for (const CSlice* g : {&a_s, &dt_bias_s}) span(*g->buffer, g->offset * sizeof(float), Hv * sizeof(float));
    float* out = at(out_s);
    const float* qkv = at(qkv_s);
    const float* alpha = at(alpha_s);
    const float* b = at(b_s);
    const float* a = at(a_s);
    const float* dt_bias = at(dt_bias_s);
    normed_.resize(size_mul(rows, nstride));
    gates_.resize(size_mul(rows, gstride));
    const float scale = (float)(1.0 / std::sqrt((double)Dk));
    spread(rows, [&](size_t r) {
        for (size_t h = 0; h < (1 + R) * Hk; ++h) {
            const float* in = qkv + r * C + h * Dk;
            float* n = normed_.data() + r * nstride + h * Dk;
            float s = 0.0f;
            for (size_t i = 0; i < Dk; ++i) s = std::fma(in[i], in[i], s);
            const float inv = 1.0f / std::sqrt(s + kL2NormEps);
            for (size_t i = 0; i < Dk; ++i) n[i] = h < Hk ? in[i] * inv * scale : in[i] * inv;
        }
        for (size_t j = 0; j < Hv; ++j) {
            for (size_t st = 0; st < R; ++st) gates_[r * gstride + st * Hv + j] = sigmoid_of(b[r * R * Hv + st * Hv + j]);
            const float g = a[j] * softplus_of(alpha[r * Hv + j] + dt_bias[j]);
            gates_[r * gstride + R * Hv + j] = decay_of(kProduct ? std::max(g, decay_floor) : g);
        }
    });
    std::vector<size_t> first(n_views);
    std::vector<const float*> srcs(n_views);
    std::vector<float*> dsts(n_views);
    for (size_t i = 0; i < n_views; ++i) {
        if (i) first[i] = first[i - 1] + views[i - 1].nq;
        srcs[i] = state_slot(*views[i].storage, layer, views[i].src);
        dsts[i] = state_slot(*views[i].storage, layer, views[i].dst);
    }
    parallel_for((int)(n_views * Hv), [&](int t) {
        const size_t vi = (size_t)t / Hv, j = (size_t)t % Hv, kh = j % Hk, r0 = first[vi];
        const StateView& v = views[vi];
        float* S = dsts[vi] + j * matrix;
        if (!v.length) std::fill(S, S + matrix, 0.0f);
        else if (v.src != v.dst) std::memcpy(S, srcs[vi] + j * matrix, matrix * sizeof(float));
        const float* normed = normed_.data() + r0 * nstride;
        const float* beta = gates_.data() + r0 * gstride + j;
        delta_rule_head<kProduct>(S, Dk, Dv, v.nq, normed + kh * Dk, normed + qk + kh * Dk, nstride, qkv + r0 * C + (1 + R) * qk + j * Dv, C, beta, beta + R * Hv,
                        gstride, out + r0 * Hv * Dv + j * Dv, Hv * Dv, R, qk, Hv * Dv, Hv);
    });
}

template <bool kProduct>
inline void CpuBackend::delta_rule_head(float* S, size_t Dk, size_t Dv, size_t n, const float* qn, const float* kn, size_t normed_stride,
                            const float* v, size_t v_stride, const float* betas, const float* decays, size_t gate_stride,
                            float* out, size_t out_stride, size_t product_steps, size_t k_step, size_t v_step, size_t beta_step) {
    const size_t steps = kProduct ? product_steps : 1;
    size_t c = 0;
    for (; c + 32 <= Dv; c += 32) {
        for (size_t st = 0; st < n * steps; ++st) {
            const size_t t = st / steps, j = st % steps;
            const float* q = qn + t * normed_stride;
            const float* k = kn + t * normed_stride + j * k_step;
            const __m256 decay = _mm256_set1_ps(j ? 1.0f : decays[t * gate_stride]), beta = _mm256_set1_ps(betas[t * gate_stride + j * beta_step]);
            __m256 m[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            for (size_t i = 0; i < Dk; ++i) {
                float* row = S + i * Dv + c;
                const __m256 ki = _mm256_set1_ps(k[i]);
                for (int u = 0; u < 4; ++u) {
                    const __m256 s = _mm256_mul_ps(_mm256_loadu_ps(row + 8 * u), decay);
                    _mm256_storeu_ps(row + 8 * u, s);
                    m[u] = _mm256_fmadd_ps(s, ki, m[u]);
                }
            }
            __m256 d[4], o[4];
            for (int u = 0; u < 4; ++u) {
                d[u] = _mm256_mul_ps(beta, _mm256_sub_ps(_mm256_loadu_ps(v + t * v_stride + j * v_step + c + 8 * u), m[u]));
                o[u] = _mm256_setzero_ps();
            }
            for (size_t i = 0; i < Dk; ++i) {
                float* row = S + i * Dv + c;
                const __m256 ki = _mm256_set1_ps(k[i]), qi = _mm256_set1_ps(q[i]);
                for (int u = 0; u < 4; ++u) {
                    const __m256 s = _mm256_fmadd_ps(ki, d[u], _mm256_loadu_ps(row + 8 * u));
                    _mm256_storeu_ps(row + 8 * u, s);
                    o[u] = _mm256_fmadd_ps(s, qi, o[u]);
                }
            }
            if (j + 1 == steps)
                for (int u = 0; u < 4; ++u) _mm256_storeu_ps(out + t * out_stride + c + 8 * u, o[u]);
        }
    }
    for (; c + 8 <= Dv; c += 8) {
        for (size_t st = 0; st < n * steps; ++st) {
            const size_t t = st / steps, j = st % steps;
            const float* q = qn + t * normed_stride;
            const float* k = kn + t * normed_stride + j * k_step;
            const __m256 decay = _mm256_set1_ps(j ? 1.0f : decays[t * gate_stride]), beta = _mm256_set1_ps(betas[t * gate_stride + j * beta_step]);
            __m256 m = _mm256_setzero_ps();
            for (size_t i = 0; i < Dk; ++i) {
                const __m256 s = _mm256_mul_ps(_mm256_loadu_ps(S + i * Dv + c), decay);
                _mm256_storeu_ps(S + i * Dv + c, s);
                m = _mm256_fmadd_ps(s, _mm256_set1_ps(k[i]), m);
            }
            const __m256 d = _mm256_mul_ps(beta, _mm256_sub_ps(_mm256_loadu_ps(v + t * v_stride + j * v_step + c), m));
            __m256 o = _mm256_setzero_ps();
            for (size_t i = 0; i < Dk; ++i) {
                const __m256 s = _mm256_fmadd_ps(_mm256_set1_ps(k[i]), d, _mm256_loadu_ps(S + i * Dv + c));
                _mm256_storeu_ps(S + i * Dv + c, s);
                o = _mm256_fmadd_ps(s, _mm256_set1_ps(q[i]), o);
            }
            if (j + 1 == steps) _mm256_storeu_ps(out + t * out_stride + c, o);
        }
    }
    for (; c < Dv; ++c) {
        for (size_t st = 0; st < n * steps; ++st) {
            const size_t t = st / steps, j = st % steps;
            const float* q = qn + t * normed_stride;
            const float* k = kn + t * normed_stride + j * k_step;
            const float decay = j ? 1.0f : decays[t * gate_stride], beta = betas[t * gate_stride + j * beta_step];
            float m = 0.0f;
            for (size_t i = 0; i < Dk; ++i) {
                const float s = S[i * Dv + c] * decay;
                S[i * Dv + c] = s;
                m = std::fma(s, k[i], m);
            }
            const float d = beta * (v[t * v_stride + j * v_step + c] - m);
            float o = 0.0f;
            for (size_t i = 0; i < Dk; ++i) {
                const float s = std::fma(k[i], d, S[i * Dv + c]);
                S[i * Dv + c] = s;
                o = std::fma(s, q[i], o);
            }
            if (j + 1 == steps) out[t * out_stride + c] = o;
        }
    }
}

} // namespace backend
