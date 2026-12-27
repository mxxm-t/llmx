#pragma once
#include "backends/cpu/cpu_backend.hpp"

// The matrix products of dense and grouped calls, members of CpuBackend: their path by weight type and dtype, the scales a weight brings, and the inputs rounded or quantized once a call.

namespace backend {

inline void CpuBackend::matmul_add(WeightView weight, CSlice X_s, Slice Y_s,
                size_t nin, size_t nout, size_t nbatch, RowRuns runs, Dtype dtype) {
    weight_scales(weight);
    const size_t bytes = nout * nbatch * sizeof(float);
    if (!add_scratch_ || add_scratch_bytes_ < bytes) {
        add_scratch_ = alloc(bytes, Memory::device);
        add_scratch_bytes_ = bytes;
    }
    matmul(weight, X_s, {add_scratch_.get(), 0}, nin, nout, nbatch, runs, dtype);
    add(Y_s, {add_scratch_.get(), 0}, nout * nbatch);
}

inline void CpuBackend::matmul(WeightView weight, CSlice X_s, Slice Y_s,
            size_t nin, size_t nout, size_t nbatch, RowRuns runs, Dtype dtype) {
    const float* scales = weight_scales(weight);
    const uint32_t type = weight.type;
    const uint8_t* data = (const uint8_t*)bytes_at(weight.data);
    const float* X = dtype_input(X_s, size_mul(nbatch, nin), dtype);
    float* Y = at(Y_s);
    if (type == quant::GGML_TYPE_F8_E4M3) fp8_scales(weight, nin, nout);
    each_run(nbatch, runs, [&](size_t first, size_t count, bool decode) {
        matmul_raw(type, data, X + first * nin, Y + first * nout, nin, nout, count, decode, dtype, scales, weight.scale_shift);
    });
}

template <typename Fn>
inline void CpuBackend::each_run(size_t nbatch, RowRuns runs, const Fn& each) {
    if (!nbatch) return;
    if (!runs.n) { each(0, nbatch, nbatch == 1); return; }
    for_each_run(nbatch, runs, [](const RowRun& r) { return r.extent <= 1; }, each);
}

inline void CpuBackend::matvec_q8x(uint32_t type, const uint8_t* data, const float* X, float* Y, size_t nin, size_t nout, size_t ncols) {
    xq8_.reset(X, ncols, nin);
    prepare_x();
    if (ncols && nout) record_matrix_path(MatrixPath::block_int16);
    const size_t rb = quant::row_bytes(type, nin);
    split_rows(ncols * nout, [&](size_t r0, size_t r1) {
        for (size_t r = r0; r < r1; ++r) {
            const size_t c = r / nout, o = r - c * nout;
            Y[r] = q8::dot(type, data + o * rb, xq8_, c);
        }
    });
}

inline void CpuBackend::matmul_q8_prompt(uint32_t type, const uint8_t* data, const float* X, float* Y, size_t nin, size_t nout, size_t ncols) {
    xq8_.reset(X, ncols, nin);
    prepare_x();
    const gpu_plan::Choice pairs = ncols && nout ? take(gpu_plan::Op::prompt_tile, kPromptRows, {{(int)type, kAnyT, kAnyT}, ncols, nin, nout}) : gpu_plan::Choice{};
    const bool paired = pairs.rule != 0xff;
    if (paired) prompt_pairs_.reset(xq8_.x16, ncols);
    if (ncols && nout) record_matrix_path(MatrixPath::block_int16);
    const size_t rb = quant::row_bytes(type, nin), R = 16, tasks = (nout + R - 1) / R;
    prompt_rows_.resize(ncols);
    prompt_outs_.resize(ncols);
    for (size_t c = 0; c < ncols; ++c) {
        prompt_rows_[c] = c;
        prompt_outs_[c] = Y + c * nout;
    }
    std::atomic<size_t> next{0};
    auto work = [&](int) {
        for (size_t t = next.fetch_add(1); t < tasks; t = next.fetch_add(1)) {
            const size_t o0 = t * R, o1 = std::min(nout, o0 + R);
            if (paired && type == quant::GGML_TYPE_Q4_K)
                q8::prompt_pairs<false>(data + o0 * rb, rb, o1 - o0, prompt_pairs_, prompt_outs_.data(), o0);
            else if (paired)
                q8::prompt_pairs<true>(data + o0 * rb, rb, o1 - o0, prompt_pairs_, prompt_outs_.data(), o0);
            else
                q8::dot_block(type, data + o0 * rb, rb, o1 - o0, xq8_, prompt_rows_.data(), ncols, prompt_outs_.data(), o0);
        }
    };
    held();
    if (threads_ <= 1 || tasks < 2) work(0);
    else run_parallel(work);
    if (paired) ran(gpu_plan::Op::prompt_tile, pairs);
}

inline void CpuBackend::matmul_raw(uint32_t type, const uint8_t* data, const float* X, float* Y,
                size_t nin, size_t nout, size_t nbatch, bool decode, Dtype dtype, const float* scales, unsigned shift) {
    if (type == quant::GGML_TYPE_F8_E4M3) {
        // Every row count takes the same row dots, so a row computes the same however it is batched.
        if (nbatch && nout) record_matrix_path(dtype == Dtype::f32 ? MatrixPath::f32 : dtype == Dtype::bf16 ? MatrixPath::bf16 : MatrixPath::f16);
        const float* xs = fp8_input(X, nbatch * nin, dtype);
        const int nt = threads_;
        const size_t chunk = (nout + (size_t)std::max(nt, 1) - 1) / (size_t)std::max(nt, 1);
        const auto rows = [&](int w, size_t o0, size_t o1) {
            fp8_rows(w, data, nin, o0, o1, scales, shift, nbatch, [&](size_t c) { return xs + c * nin; }, [&](size_t c) { return Y + c * nout; });
        };
        held();
        if (nt <= 1 || nout < (size_t)nt * 4) { rows(0, 0, nout); return; }
        run_parallel([&](int w) {
            const size_t o0 = std::min(nout, (size_t)w * chunk), o1 = std::min(nout, o0 + chunk);
            if (o0 < o1) rows(w, o0, o1);
        });
        return;
    }
    const RowDot kind = decode ? decode_dot(type, nin, dtype, false) : RowDot::none;
    if (kind == RowDot::q8) {
        matvec_q8x(type, data, X, Y, nin, nout, nbatch);
        return;
    }
    // Wide K-quant rows use prompt dots to avoid the dequantized working set (docs/src/backends-cpu.md).
    // The choice follows the matrix alone, so a prompt's row computes the same however it is batched.
    if (!decode && quantized_dots(type, nin, dtype) && is_kquant(type) && nin >= kPromptDotsFrom) {
        matmul_q8_prompt(type, data, X, Y, nin, nout, nbatch);
        return;
    }
    if (nbatch && nout) record_matrix_path(dtype == Dtype::bf16 ? MatrixPath::bf16 : MatrixPath::f32);
    const size_t rowbytes = quant::row_bytes(type, nin);
    const bool f32 = type == quant::GGML_TYPE_F32;
    const bool float_type = f32 || type == quant::GGML_TYPE_F16 || type == quant::GGML_TYPE_BF16;
    // A decode row of a type with a float row dot takes it with no dequantized scratch, streaming each resident row once; prefill keeps the fused kernels that reuse weights across batch columns.
    // Float storage splits its rows as the batched float path below does, from DOT_ROWS rows per worker in whole DOT_ROWS chunks.
    if (kind == RowDot::row) {
        const auto dots = [&](size_t o0, size_t o1) {
            for (size_t o = o0; o < o1; ++o)
                for (size_t c = 0; c < nbatch; ++c)
                    Y[c * nout + o] = row_dot(type, data + o * rowbytes, X + c * nin, nin);
        };
        if (float_type) split_rows(nout, dots, DOT_ROWS, DOT_ROWS);
        else split_rows(nout, dots);
        return;
    }
    if (decode && nbatch > 1) {
        for (size_t c = 0; c < nbatch; ++c) matmul_raw(type, data, X + c * nin, Y + c * nout, nin, nout, 1, true, dtype, scales);
        return;
    }
    const quant::QuantType* qt = f32 ? nullptr : quant::Registry::instance().get(type);
    if (!f32 && !qt->dequantize) throw std::runtime_error("backend: no dequantizer for tensor type");
    const size_t RB = (size_t)DOT_ROWS;
    auto do_rows = [&](int w, size_t o0, size_t o1) {
        float_rows(w, type, qt, data, rowbytes, nin, o0, o1, scales, nbatch, [&](size_t b) { return X + b * nin; }, [&](size_t b) { return Y + b * nout; });
    };
    const int nt = threads_;
    held();
    if (nt <= 1 || nout < (size_t)nt * 4) { do_rows(0, 0, nout); return; }
    const size_t per = (nout + (size_t)nt - 1) / (size_t)nt;
    const size_t chunk = (per + RB - 1) / RB * RB;
    run_parallel([&](int w) {
        const size_t s = (size_t)w * chunk;
        const size_t e = std::min(nout, s + chunk);
        if (s < e) do_rows(w, s, e);
    });
}

template <class XF, class YF>
inline void CpuBackend::float_rows(int w, uint32_t type, const quant::QuantType* qt, const uint8_t* data, size_t rowbytes, size_t nin, size_t o0, size_t o1,
                const float* scales, size_t ncols, const XF& x, const YF& y) {
    const bool f32 = type == quant::GGML_TYPE_F32;
    const size_t RB = (size_t)DOT_ROWS, nblocks = f32 ? 0 : nin / qt->block_size;
    std::vector<float>& buf = rowbuf_[(size_t)w];
    if (!f32 && buf.size() < RB * nin) buf.assign(RB * nin, 0.0f);
    for (size_t o = o0; o < o1; o += RB) {
        const size_t nr = std::min(RB, o1 - o);
        const float* r = f32 ? (const float*)(data + o * rowbytes) : buf.data();
        if (!f32) widen_rows(type, qt, data + o * rowbytes, rowbytes, nin, nblocks, nr, scales, buf.data());
        size_t b = 0;
        // Three activation columns at a time where the row block is full, so weight loads amortise across all three.
        for (; b + 3 <= ncols && nr == RB; b += 3)
            dot_f32_x4x3(r, nin, x(b), x(b + 1), x(b + 2), nin, y(b) + o, y(b + 1) + o, y(b + 2) + o);
        for (; b + 2 <= ncols && nr == RB; b += 2) dot_f32_x4x2(r, nin, x(b), x(b + 1), nin, y(b) + o, y(b + 1) + o);
        for (; b < ncols; b++) {
            size_t k = 0;
            for (; k + 4 <= nr; k += 4) dot_f32_x4(r + k * nin, nin, x(b), nin, y(b) + o + k);
            for (; k < nr; k++) y(b)[o + k] = dot_f32(r + k * nin, x(b), nin);
        }
    }
}

inline void CpuBackend::matmul_group(std::initializer_list<Projection> projections,
                  CSlice X_s, size_t nin, size_t nbatch, RowRuns runs, Dtype dtype) {
    for (const auto& p : projections) {
        if (!p.weight.data.buffer) throw std::runtime_error("backend: projection without storage");
        weight_scales(p.weight);
    }
    bool decode = nbatch > 0;
    each_run(nbatch, runs, [&](size_t, size_t, bool d) { decode = decode && d; });
    bool q8 = decode && !own_inputs(projections);
    for (const auto& p : projections) q8 = q8 && !p.weight.scales.buffer && quantized_dots(p.weight.type, nin, dtype);
    const gpu_plan::Choice group = q8 ? take(gpu_plan::Op::dense_group, kGroupRows, {{kAnyT, kAnyT, kAnyT}, nbatch, nin, 1, projections.size()}) : gpu_plan::Choice{};
    if (group.rule == 0xff) { Backend::matmul_group(projections, X_s, nin, nbatch, runs, dtype); return; }
    // One quantized X for every projection, and one pool dispatch over all their rows.
    xq8_.reset(at(X_s), nbatch, nin);
    for (const auto& p : projections) {
        prepare_x();
        if (p.rows) record_matrix_path(MatrixPath::block_int16);
    }
    struct Part { uint32_t type; const uint8_t* data; float* out; size_t rows, row_bytes, first; };
    std::vector<Part> parts;
    size_t total = 0;
    for (const auto& p : projections) {
        parts.push_back({p.weight.type, (const uint8_t*)bytes_at(p.weight.data), at(p.out), p.rows, quant::row_bytes(p.weight.type, nin), total});
        total += nbatch * p.rows;
    }
    split_rows(total, [&](size_t r0, size_t r1) {
        for (const Part& p : parts) {
            const size_t lo = std::max(r0, p.first), hi = std::min(r1, p.first + nbatch * p.rows);
            for (size_t r = lo; r < hi; ++r) {
                const size_t c = (r - p.first) / p.rows, o = (r - p.first) - c * p.rows;
                p.out[c * p.rows + o] = q8::dot(p.type, p.data + o * p.row_bytes, xq8_, c);
            }
        }
    });
    ran(gpu_plan::Op::dense_group, group);
}

inline void CpuBackend::matmul_at_ids(Slice out_s, CSlice x_s, CSlice w_s, size_t w_stride, WeightView head, size_t width, size_t nrows, CSlice ids_s, size_t groups, size_t k,
                   size_t per, CSlice add_s, size_t add_stride) {
    if (!op_checks::matmul_at_ids(kRefusals, out_s, x_s, w_s, w_stride, width, nrows, ids_s, groups, k, per, add_s, add_stride)) return;
    float* out = at(out_s);
    const float *x = at(x_s), *w0 = at(w_s), *ids = at(ids_s), *add = add_s.buffer ? at(add_s) : nullptr;
    std::vector<float> rows(size_mul(size_mul(groups, k), width));
    std::vector<uint32_t> picked(groups * k);
    for (size_t i = 0; i < groups * k; ++i) picked[i] = u32_at(ids, i);
    embed_rows(rows.data(), head, width, nrows, picked.data(), groups * k);
    spread(groups, [&](size_t g) {
        const float* w = w0 + g * w_stride;
        for (size_t j = 0; j < per; ++j)
            for (size_t c = 0; c < k; ++c) {
                const float* xr = x + (g * per + j) * width;
                const float* hr = rows.data() + (g * k + c) * width;
                const uint32_t id = picked[g * k + c];
                double sum = 0.0;
                for (size_t e = 0; e < width; ++e) sum += double(xr[e]) * double(w[e]) * double(hr[e]);
                if (add && id < nrows) sum += double(add[g * add_stride + id]);
                out[(g * k + j) * k + c] = id < nrows ? float(sum) : -std::numeric_limits<float>::infinity();
            }
    });
}

inline const float* CpuBackend::weight_scales(WeightView weight, size_t experts) {
    const bool fp8 = weight.type == quant::GGML_TYPE_F8_E4M3;
    if (!weight.scales.buffer) {
        if (weight.scale_count || weight.scales.offset)
            throw std::runtime_error("backend: weight scale count without storage");
        if (fp8) throw std::runtime_error("backend: F8_E4M3 weights need their scale grid");
        return nullptr;
    }
    if (weight.type != quant::GGML_TYPE_NVFP4 && !fp8)
        throw std::runtime_error("backend: weight scales require NVFP4 or F8_E4M3 storage");
    if (fp8 ? (weight.scale_shift != 0 && weight.scale_shift != 7) || weight.scale_count % experts : weight.scale_count != 1 && weight.scale_count != experts)
        throw std::runtime_error("backend: weight scale count differs from its matrices");
    if (!weight.scale_count)
        throw std::runtime_error("backend: weight scales have no values");
    span(*weight.scales.buffer, size_mul(weight.scales.offset, sizeof(float)), size_mul(weight.scale_count, sizeof(float)));
    return at(weight.scales);
}

inline const float* CpuBackend::fp8_scales(WeightView weight, size_t nin, size_t nout, size_t experts) {
    const float* grid = weight_scales(weight, experts);
    const size_t count = gguf::fp8_grid_count(nin, nout, weight.scale_shift, experts);
    if (!count || weight.scale_count != count)
        throw std::runtime_error("backend: F8_E4M3 scale grid does not match its matrices");
    return grid;
}

inline const float* CpuBackend::fp8_input(const float* x, size_t n, Dtype dtype) {
    if (dtype != Dtype::f16) return x;
    fp8_x_.resize(n);
    for (size_t i = 0; i < n; ++i) fp8_x_[i] = f16_to_f32(f32_to_f16(x[i]));
    return fp8_x_.data();
}

template <class XF, class YF>
inline void CpuBackend::fp8_rows(int w, const uint8_t* data, size_t nin, size_t o0, size_t o1, const float* grid, unsigned shift, size_t ncols, const XF& x, const YF& y) {
    constexpr size_t K = quant::F8_E4M3_SCALE_INPUTS, RB = (size_t)DOT_ROWS;
    std::vector<float>& buf = rowbuf_[(size_t)w];
    if (buf.size() < RB * nin) buf.assign(RB * nin, 0.0f);
    const size_t cols = nin / K;
    std::vector<float> sums(ncols * RB);
    float part[3][RB];
    for (size_t o = o0; o < o1; o += RB) {
        const size_t nr = std::min(RB, o1 - o);
        for (size_t k = 0; k < RB; ++k) {
            if (k < nr) fp8_widen(data + (o + k) * nin, buf.data() + k * nin, nin);
            else std::fill_n(buf.data() + k * nin, nin, 0.0f);
        }
        std::fill(sums.begin(), sums.end(), 0.0f);
        for (size_t b = 0; b < cols; ++b) {
            const float* r = buf.data() + b * K;
            const auto add = [&](size_t c, size_t j) {
                for (size_t k = 0; k < nr; ++k) sums[c * RB + k] = std::fma(part[j][k], grid[((o + k) >> shift) * cols + b], sums[c * RB + k]);
            };
            size_t c = 0;
            for (; c + 3 <= ncols; c += 3) {
                dot_f32_x4x3(r, nin, x(c) + b * K, x(c + 1) + b * K, x(c + 2) + b * K, K, part[0], part[1], part[2]);
                add(c, 0), add(c + 1, 1), add(c + 2, 2);
            }
            for (; c + 2 <= ncols; c += 2) {
                dot_f32_x4x2(r, nin, x(c) + b * K, x(c + 1) + b * K, K, part[0], part[1]);
                add(c, 0), add(c + 1, 1);
            }
            for (; c < ncols; ++c) {
                dot_f32_x4(r, nin, x(c) + b * K, K, part[0]);
                add(c, 0);
            }
        }
        for (size_t c = 0; c < ncols; ++c)
            for (size_t k = 0; k < nr; ++k) y(c)[o + k] = sums[c * RB + k];
    }
}

inline void CpuBackend::validate_float_slice(CSlice slice, size_t count) {
    if (!slice.buffer) throw std::runtime_error("backend: operand without storage");
    span(*slice.buffer, size_mul(slice.offset, sizeof(float)), size_mul(count, sizeof(float)));
}

inline const float* CpuBackend::dtype_input(CSlice input, size_t n, Dtype dtype) {
    const float* x = at(input);
    if (dtype != Dtype::bf16) return x;
    span(*input.buffer, size_mul(input.offset, sizeof(float)), size_mul(n, sizeof(float)));
    dtype_x_.resize(n);
    for (size_t i = 0; i < n; ++i) dtype_x_[i] = bf16_to_f32(f32_to_bf16(x[i]));
    return dtype_x_.data();
}

inline CpuBackend::RowDot CpuBackend::decode_dot(uint32_t type, size_t nin, Dtype dtype, bool routed) const {
    if (type == quant::GGML_TYPE_F8_E4M3) return RowDot::none;
    if (quantized_dots(type, nin, dtype)) return RowDot::q8;
    if (routed) return RowDot::row;
    return widened(type, nullptr) ? RowDot::none : RowDot::row;
}

inline void CpuBackend::prepare_q8(q8::Activations& a) {
    a.prepare([this, &a](size_t rows, const auto& fn) {
        const size_t nt = (size_t)std::max(threads_, 1);
        held();
        if (nt <= 1 || rows * a.nin < nt * 16384) { fn(size_t(0), rows); return; }
        const size_t chunk = (rows + nt - 1) / nt;
        run_parallel([&](int w) {
            const size_t r0 = std::min(rows, (size_t)w * chunk), r1 = std::min(rows, r0 + chunk);
            if (r0 < r1) fn(r0, r1);
        });
    });
}

inline std::vector<char> CpuBackend::decode_rows(size_t nrows, RowRuns runs) {
    std::vector<char> decode(nrows, 0);
    each_run(nrows, runs, [&](size_t first, size_t count, bool d) {
        for (size_t r = first; r < first + count; ++r) decode[r] = d;
    });
    return decode;
}

} // namespace backend
