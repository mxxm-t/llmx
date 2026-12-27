#pragma once
#include "backends/cpu/cpu_backend.hpp"

// The ops over a row's residual streams, members of CpuBackend: their mixes, and the hyper-connection coefficients, collapse and expansion.

namespace backend {

inline void CpuBackend::mix_streams(Slice dst_s, CSlice src_s, CSlice gate_s, size_t rows, size_t streams, size_t dim,
                 RowRuns runs) {
    if (!op_checks::mix_streams(kRefusals, dst_s, src_s, gate_s, rows, streams, dim, runs)) return;
    const size_t width = streams * dim;
    float* out = at(dst_s);
    const float* x = at(src_s);
    const float* gate = at(gate_s);
    spread(rows, [&](size_t r) {
        for (size_t d = 0; d < dim; ++d) {
            float sum = 0.0f;
            for (size_t s = 0; s < streams; ++s) {
                const size_t i = r * width + s * dim + d;
                sum += sigmoid_of(gate[i]) * x[i];
            }
            out[r * dim + d] = sum / float(streams);
        }
    });
}

inline void CpuBackend::inject_streams(Slice dst_s, CSlice block_s, CSlice gate_s, size_t rows, size_t streams, size_t dim) {
    if (!op_checks::inject_streams(kRefusals, dst_s, block_s, gate_s, rows, streams, dim)) return;
    const size_t width = streams * dim;
    float* residual = at(dst_s);
    const float* block = at(block_s);
    const float* gate = at(gate_s);
    spread(rows, [&](size_t r) {
        for (size_t s = 0; s < streams; ++s) {
            const float weight = 2.0f * sigmoid_of(gate[r * streams + s] / float(streams));
            for (size_t d = 0; d < dim; ++d)
                residual[r * width + s * dim + d] += block[r * dim + d] * weight;
        }
    });
}

inline void CpuBackend::hc_coeffs(Slice pre_s, Slice post_s, Slice comb_s, CSlice mixes_s, CSlice stream_s, CSlice scale_s, CSlice base_s,
               size_t rows, size_t hc, size_t dim, float norm_eps, float eps, size_t iters) {
    if (!op_checks::hc_coeffs(kRefusals, pre_s, post_s, comb_s, mixes_s, stream_s, scale_s, base_s, rows, hc, dim, norm_eps, eps, iters)) return;
    const size_t mix = (hc + 2) * hc, width = hc * dim;
    float* pre = at(pre_s);
    float* post = at(post_s);
    float* comb = at(comb_s);
    const float* mixes = at(mixes_s);
    const float* x = at(stream_s);
    const float* scale = at(scale_s);
    const float* base = at(base_s);
    spread(rows, [&](size_t r) {
        const float* xr = x + r * width;
        const float rs = 1.0f / std::sqrt(dot_raw<8>(xr, xr, width) / float(width) + norm_eps);
        const float* m = mixes + r * mix;
        for (size_t k = 0; k < hc; ++k) {
            pre[r * hc + k] = sigmoid_of(std::fma(m[k] * rs, scale[0], base[k])) + eps;
            post[r * hc + k] = 2.0f * sigmoid_of(std::fma(m[hc + k] * rs, scale[1], base[hc + k]));
        }
        float* c = comb + r * hc * hc;
        for (size_t i = 0; i < hc; ++i) {
            float peak = -std::numeric_limits<float>::infinity();
            for (size_t j = 0; j < hc; ++j) {
                c[i * hc + j] = std::fma(m[2 * hc + i * hc + j] * rs, scale[2], base[2 * hc + i * hc + j]);
                peak = std::fmax(peak, c[i * hc + j]);
            }
            float sum = 0.0f;
            for (size_t j = 0; j < hc; ++j) sum += c[i * hc + j] = std::exp(c[i * hc + j] - peak);
            for (size_t j = 0; j < hc; ++j) c[i * hc + j] = c[i * hc + j] / sum + eps;
        }
        for (size_t round = 0; round < iters; ++round) {
            if (round) {
                for (size_t i = 0; i < hc; ++i) {
                    float sum = 0.0f;
                    for (size_t j = 0; j < hc; ++j) sum += c[i * hc + j];
                    for (size_t j = 0; j < hc; ++j) c[i * hc + j] /= sum + eps;
                }
            }
            for (size_t j = 0; j < hc; ++j) {
                float sum = 0.0f;
                for (size_t i = 0; i < hc; ++i) sum += c[i * hc + j];
                for (size_t i = 0; i < hc; ++i) c[i * hc + j] /= sum + eps;
            }
        }
    });
}

inline void CpuBackend::hc_collapse_norm(Slice dst_s, CSlice stream_s, CSlice pre_s, CSlice w_s, size_t rows, size_t hc, size_t dim, float eps, HcWeights weights) {
    if (!op_checks::hc_collapse_norm(kRefusals, dst_s, stream_s, pre_s, w_s, rows, hc, dim, eps, weights)) return;
    const size_t width = hc * dim, own = weights == HcWeights::per_row ? hc : 0;
    float* out = at(dst_s);
    const float* x = at(stream_s);
    const float* pre = at(pre_s);
    const float* w = at(w_s);
    spread(rows, [&](size_t r) {
        float* u = out + r * dim;
        const float* xr = x + r * width;
        const float* p = pre + r * own;
        for (size_t d = 0; d < dim; ++d) {
            float sum = p[0] * xr[d];
            for (size_t k = 1; k < hc; ++k) sum = std::fma(p[k], xr[k * dim + d], sum);
            u[d] = sum;
        }
        rms_norm_raw<8>(u, u, w, dim, eps);
    });
}

inline void CpuBackend::hc_expand(Slice dst_s, CSlice f_s, CSlice stream_s, CSlice post_s, CSlice comb_s, size_t rows, size_t hc, size_t dim,
               CombOrder order, HcWeights weights) {
    if (!op_checks::hc_expand(kRefusals, dst_s, f_s, stream_s, post_s, comb_s, rows, hc, dim, weights)) return;
    const size_t width = hc * dim, own = weights == HcWeights::per_row ? hc : 0;
    float* out = at(dst_s);
    const float* f = at(f_s);
    const float* x = at(stream_s);
    const float* post = at(post_s);
    const float* comb = at(comb_s);
    const size_t js = order == CombOrder::source_dest ? hc : 1, ks = order == CombOrder::source_dest ? 1 : hc;
    spread(rows, [&](size_t r) {
        // Every new stream reads every old one, so a row in place is built aside first.
        thread_local std::vector<float> row;
        row.resize(width);
        const float* xr = x + r * width;
        const float* c = comb + r * own * hc;
        for (size_t k = 0; k < hc; ++k)
            for (size_t d = 0; d < dim; ++d) {
                float sum = c[k * ks] * xr[d];
                for (size_t j = 1; j < hc; ++j) sum = std::fma(c[j * js + k * ks], xr[j * dim + d], sum);
                row[k * dim + d] = std::fma(post[r * own + k], f[r * dim + d], sum);
            }
        std::copy(row.begin(), row.end(), out + r * width);
    });
}

} // namespace backend
