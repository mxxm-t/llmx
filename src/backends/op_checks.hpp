#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>

#include "backends/backend.hpp"

// What an op's contract asks of a call, one function an op, which every backend runs before it records or computes anything (docs/src/backends-op_checks.md).
// Each returns the floats the op writes, 0 where the call has nothing to do, unless its comment names another answer, and refuses in the words of the backend that calls it.
namespace backend::op_checks {

// A backend's words where the backends' differ, joined only when a call is refused.
struct Refusals {
    std::string_view prefix;
    // Before the row copy's sizes and the caps.
    std::string_view shared = prefix;
    // Whether an operand past its allocation is refused by the op's name rather than by span.
    bool names_op = false;
    std::string_view ids = "argmax over no ids or more than 32 bits name", taps = "a row mix without its taps", table = "a row mix names a row past its table";
};

inline std::runtime_error refusal(std::string_view prefix, std::string_view text) { return std::runtime_error(std::string(prefix) + std::string(text)); }

// An operand of `count` floats, which `held` holds to its allocation.
struct Held {
    CSlice slice;
    size_t count;
};

inline void held(const Refusals& r, std::string_view op, std::initializer_list<Held> operands) {
    for (const Held& o : operands) {
        if (!o.slice.buffer) throw refusal(r.prefix, "operand without storage");
        if (!r.names_op) {
            span(*o.slice.buffer, size_mul(o.slice.offset, sizeof(float)), size_mul(o.count, sizeof(float)));
            continue;
        }
        const size_t floats = o.slice.buffer->size() / sizeof(float);
        if (o.slice.offset > floats) throw refusal(r.prefix, "operand outside the allocation");
        if (o.count > floats - o.slice.offset) throw refusal(r.prefix, std::string(op) + " operand outside its allocation");
    }
}

// The floats from the first of `rows` rows to the end of the last, `width` wide and `stride` apart.
inline size_t reach(size_t rows, size_t stride, size_t width) { return size_add(size_mul(rows - 1, stride), width); }

inline bool same_place(CSlice a, CSlice b) { return a.buffer == b.buffer && a.offset == b.offset; }

inline size_t copy_rows(const Refusals& r, CSlice dst, size_t dst_stride, CSlice src, size_t src_stride, size_t rows, size_t width) {
    if (!width || width > UINT32_MAX || dst_stride < width || src_stride < width) throw refusal(r.shared, "invalid row copy dimensions");
    if (!rows) return 0;
    const size_t n = reach(rows, dst_stride, width);
    held(r, "row copy", {{dst, n}, {src, reach(rows, src_stride, width)}});
    return n;
}

inline size_t clamped_relu_sq(const Refusals& r, CSlice dst, CSlice src, size_t n, float cap) {
    if (!(cap > 0.0f) || !std::isfinite(cap)) throw refusal(r.shared, "a clamp that is not positive and finite");
    if (n) held(r, "clamped squared ReLU", {{dst, n}, {src, n}});
    if (overlaps(dst, n, src, n) && !same_place(dst, src)) throw refusal(r.prefix, "clamped squared ReLU output must be disjoint or exactly in place");
    return n;
}

inline size_t softcap(const Refusals& r, CSlice x, size_t n, float cap) {
    if (!(cap > 0.0f) || !std::isfinite(cap)) throw refusal(r.shared, "a softcap that is not positive and finite");
    if (n) held(r, "softcap", {{x, n}});
    return n;
}

inline size_t argmax_rows(const Refusals& r, CSlice ids, CSlice logits, size_t rows, size_t n, CSlice after) {
    if (!rows) return 0;
    if (!n || n >= UINT32_MAX) throw refusal(r.prefix, r.ids);
    held(r, "argmax_rows", {{ids, rows}, {logits, size_mul(rows, n)}});
    if (after.buffer) held(r, "argmax_rows", {{after, rows}});
    return rows;
}

// `own` is the place of the skipped id among the call's n (part_skip).
inline size_t argmax_part(const Refusals& r, CSlice cands, CSlice logits, size_t rows, size_t n, size_t first, size_t slot, size_t slots, size_t own) {
    if (!rows) return 0;
    if (!n || slot >= slots || first + n > kExactIds || (n == 1 && own == 0))
        throw refusal(r.prefix, "argmax_part over no ids, ids a float does not hold, or a slot past its row");
    const size_t written = size_mul(size_mul(rows, slots), 3);
    held(r, "argmax_part", {{cands, written}, {logits, size_mul(rows, n)}});
    return written;
}

inline size_t argmax_pick(const Refusals& r, CSlice ids, CSlice cands, size_t rows, size_t slots, size_t n, CSlice after) {
    if (!rows) return 0;
    if (!slots || n > kExactIds) throw refusal(r.prefix, "argmax_pick over no candidates or ids a float does not hold");
    held(r, "argmax_pick", {{ids, rows}, {cands, size_mul(size_mul(rows, slots), 3)}});
    if (after.buffer) held(r, "argmax_pick", {{after, rows}});
    return rows;
}

inline size_t mix_rows(const Refusals& r, CSlice dst, CSlice table, size_t width, size_t table_rows, const uint32_t* idx, const float* weight, size_t rows, size_t taps) {
    if (!width || !taps) throw refusal(r.prefix, "invalid row mix dimensions");
    if (!rows) return 0;
    const size_t picks = size_mul(rows, taps), n = size_mul(rows, width);
    if (!idx || !weight) throw refusal(r.prefix, r.taps);
    for (size_t i = 0; i < picks; ++i)
        if (idx[i] >= table_rows) throw refusal(r.prefix, r.table);
    held(r, "row mix", {{dst, n}, {table, size_mul(table_rows, width)}});
    return n;
}

inline size_t gated_rms_norm(const Refusals& r, CSlice dst, CSlice x, CSlice z, CSlice w, size_t rows, size_t heads, size_t dim, NormGate gate) {
    if (!heads || !dim) throw refusal(r.prefix, "invalid gated norm dimensions");
    const size_t width = size_mul(heads, dim), n = size_mul(rows, width);
    held(r, "gated norm", {{dst, n}, {x, n}, {z, n}, {w, gate == NormGate::silu_first ? width : dim}});
    return n;
}

inline size_t sigmoid_mul(const Refusals& r, CSlice dst, CSlice x, CSlice gate, size_t rows, size_t heads, size_t dim, size_t gate_stride, size_t gate_head_stride) {
    if (!heads || !dim) throw refusal(r.prefix, "invalid sigmoid gate dimensions");
    if (!rows) return 0;
    const size_t n = size_mul(rows, size_mul(heads, dim));
    held(r, "sigmoid gate", {{dst, n}, {x, n}, {gate, reach(rows, gate_stride, reach(heads, gate_head_stride, dim))}});
    return n;
}

inline size_t tanh_gate_add(const Refusals& r, CSlice dst, CSlice x, CSlice y, CSlice gate, size_t rows, size_t heads, size_t dim, size_t gate_stride) {
    if (!heads || !dim || gate_stride < heads) throw refusal(r.prefix, "invalid tanh gate dimensions");
    if (!rows) return 0;
    const size_t n = size_mul(rows, size_mul(heads, dim));
    held(r, "tanh gate", {{dst, n}, {x, n}, {y, n}, {gate, reach(rows, gate_stride, heads)}});
    return n;
}

inline size_t silu_scaled(const Refusals& r, CSlice dst, CSlice src, size_t rows, size_t width, float scale, RowRuns runs) {
    if (!width || !std::isfinite(scale)) throw refusal(r.prefix, "invalid scaled SiLU dimensions or scale");
    if (!rows) return 0;
    check_runs(rows, runs);
    const size_t n = size_mul(rows, width);
    held(r, "scaled SiLU", {{dst, n}, {src, n}});
    if (overlaps(dst, n, src, n) && !same_place(dst, src)) throw refusal(r.prefix, "scaled SiLU output must be disjoint or exactly in place");
    return n;
}

inline size_t mix_streams(const Refusals& r, CSlice dst, CSlice src, CSlice gate, size_t rows, size_t streams, size_t dim, RowRuns runs) {
    if (!streams || !dim) throw refusal(r.prefix, "invalid stream mix dimensions");
    if (!rows) return 0;
    check_runs(rows, runs);
    const size_t n = size_mul(rows, size_mul(streams, dim)), written = size_mul(rows, dim);
    held(r, "stream mix", {{dst, written}, {src, n}, {gate, n}});
    if (overlaps(dst, written, src, n) || overlaps(dst, written, gate, n)) throw refusal(r.prefix, "stream mix output must be disjoint from its inputs");
    return written;
}

inline size_t inject_streams(const Refusals& r, CSlice dst, CSlice block, CSlice gate, size_t rows, size_t streams, size_t dim) {
    if (!streams || !dim) throw refusal(r.prefix, "invalid stream injection dimensions");
    if (!rows) return 0;
    const size_t n = size_mul(rows, size_mul(streams, dim)), bn = size_mul(rows, dim), gn = size_mul(rows, streams);
    held(r, "stream injection", {{dst, n}, {block, bn}, {gate, gn}});
    if (overlaps(dst, n, block, bn) || overlaps(dst, n, gate, gn) || overlaps(block, bn, gate, gn)) throw refusal(r.prefix, "stream injection operands must be disjoint");
    return n;
}

inline size_t signed_sqrt_gate(const Refusals& r, CSlice dst, CSlice key, CSlice query, CSlice value, size_t rows, size_t groups, size_t dim, RowRuns runs) {
    if (!groups || !dim) throw refusal(r.prefix, "invalid signed square-root gate dimensions");
    if (!rows) return 0;
    check_runs(rows, runs);
    const size_t n = size_mul(rows, size_mul(groups, dim)), vn = size_mul(rows, dim);
    held(r, "signed square-root gate", {{dst, n}, {key, n}, {query, n}, {value, vn}});
    if (overlaps(dst, n, key, n) || overlaps(dst, n, query, n) || overlaps(dst, n, value, vn)) throw refusal(r.prefix, "signed square-root gate output must be disjoint from its inputs");
    return n;
}

// `f` is a row of `dim` for each row, `post` a value a stream and `comb` a hc x hc matrix a row.
inline size_t hc_expand(const Refusals& r, CSlice dst, CSlice f, CSlice stream, CSlice post, CSlice comb, size_t rows, size_t hc, size_t dim, HcWeights weights) {
    if (!hc || !dim) throw refusal(r.prefix, "invalid mHC expansion dimensions");
    if (!rows) return 0;
    const size_t n = size_mul(rows, size_mul(hc, dim)), fn = size_mul(rows, dim), pn = size_mul(weights == HcWeights::shared ? 1 : rows, hc), cn = size_mul(pn, hc);
    held(r, "mHC expansion", {{dst, n}, {f, fn}, {stream, n}, {post, pn}, {comb, cn}});
    if ((!same_place(dst, stream) && overlaps(dst, n, stream, n)) || overlaps(dst, n, f, fn) || overlaps(dst, n, post, pn) || overlaps(dst, n, comb, cn))
        throw refusal(r.prefix, "mHC expansion output must be disjoint or exactly the stream");
    return n;
}

// `mixes` and `base` hold hc + 2 rows of hc a row of the call and once.
inline size_t hc_coeffs(const Refusals& r, CSlice pre, CSlice post, CSlice comb, CSlice mixes, CSlice stream, CSlice scale, CSlice base, size_t rows, size_t hc, size_t dim,
                        float norm_eps, float eps, size_t iters) {
    if (!hc || !dim || !iters || !std::isfinite(norm_eps) || norm_eps < 0.0f || !std::isfinite(eps) || eps < 0.0f) throw refusal(r.prefix, "invalid mHC coefficient dimensions or epsilon");
    if (!rows) return 0;
    const size_t mix = size_mul(size_add(hc, 2), hc), n = size_mul(rows, hc), nc = size_mul(n, hc), mn = size_mul(rows, mix), xn = size_mul(rows, size_mul(hc, dim));
    held(r, "mHC coefficient", {{pre, n}, {post, n}, {comb, nc}, {mixes, mn}, {stream, xn}, {scale, 3}, {base, mix}});
    for (const Held& o : {Held{pre, n}, Held{post, n}, Held{comb, nc}})
        for (const Held& in : {Held{mixes, mn}, Held{stream, xn}, Held{scale, 3}, Held{base, mix}})
            if (overlaps(o.slice, o.count, in.slice, in.count)) throw refusal(r.prefix, "mHC coefficient outputs overlap their inputs");
    if (overlaps(pre, n, post, n) || overlaps(pre, n, comb, nc) || overlaps(post, n, comb, nc)) throw refusal(r.prefix, "mHC coefficient outputs must be disjoint");
    return n;
}

inline size_t hc_collapse_norm(const Refusals& r, CSlice dst, CSlice stream, CSlice pre, CSlice w, size_t rows, size_t hc, size_t dim, float eps, HcWeights weights) {
    if (!hc || !dim || !std::isfinite(eps) || eps <= 0.0f) throw refusal(r.prefix, "invalid mHC collapse dimensions or epsilon");
    if (!rows) return 0;
    const size_t n = size_mul(rows, dim), xn = size_mul(rows, size_mul(hc, dim)), pn = size_mul(weights == HcWeights::shared ? 1 : rows, hc);
    held(r, "mHC collapse", {{dst, n}, {stream, xn}, {pre, pn}, {w, dim}});
    if (overlaps(dst, n, stream, xn) || overlaps(dst, n, pre, pn) || overlaps(dst, n, w, dim)) throw refusal(r.prefix, "mHC collapse output must be disjoint from its inputs");
    return n;
}

inline size_t unit_rows(const Refusals& r, CSlice dst, CSlice norms, CSlice src, size_t rows, size_t n) {
    if (!n) throw refusal(r.prefix, "unit rows of no width");
    if (!rows) return 0;
    const size_t written = size_mul(rows, n);
    held(r, "unit rows", {{dst, written}, {src, written}});
    if (norms.buffer) held(r, "unit rows", {{norms, rows}});
    return written;
}

// `src_rows` is set to the rows of `src` the taps reach, 0 where every tap names none.
inline size_t tap_weighted_rows(const Refusals& r, CSlice dst, CSlice src, size_t width, const uint32_t* idx, size_t rows, size_t taps, CSlice base, CSlice coeff, size_t coeff_stride,
                                size_t group, size_t& src_rows) {
    src_rows = 0;
    if (!width || !taps || !group || width % group || coeff_stride < size_mul(taps, width / group)) throw refusal(r.prefix, "invalid tap weighted rows dimensions");
    if (!rows) return 0;
    if (!idx) throw refusal(r.prefix, "tap weighted rows without their taps' rows");
    const size_t picks = size_mul(rows, taps), n = size_mul(rows, width);
    for (size_t i = 0; i < picks; ++i)
        if (idx[i] != UINT32_MAX) src_rows = std::max(src_rows, size_t(idx[i]) + 1);
    held(r, "tap weighted rows", {{dst, n}, {base, size_mul(taps, width)}, {coeff, reach(rows, coeff_stride, size_mul(taps, width / group))}});
    if (!src_rows) return n;
    const size_t sn = size_mul(src_rows, width);
    held(r, "tap weighted rows", {{src, sn}});
    if (overlaps(dst, n, src, sn)) throw refusal(r.prefix, "tap weighted rows into their own source");
    return n;
}

// The rows are checked here, since a kernel cannot refuse them.
inline size_t gather_rows(const Refusals& r, CSlice dst, CSlice src, size_t width, const uint32_t* rows, size_t count) {
    if (count && !rows) throw refusal(r.prefix, "gather without rows");
    if (!count || !width) return 0;
    const size_t n = size_mul(count, width);
    held(r, "gather", {{dst, n}});
    held(r, "gather", {{src, size_mul(size_add(*std::max_element(rows, rows + count), 1), width)}});
    return n;
}

inline size_t layer_norm_rows(const Refusals& r, CSlice dst, CSlice src, CSlice w, CSlice b, size_t rows, size_t n, size_t stride, float eps) {
    if (!n || stride < n || !std::isfinite(eps) || eps < 0.0f) throw refusal(r.prefix, "invalid layer norm dimensions");
    if (!rows) return 0;
    const size_t last = reach(rows, stride, n);
    held(r, "layer norm", {{dst, last}, {src, last}, {w, n}, {b, n}});
    return last;
}

inline size_t model_format_qdq(const Refusals& r, CSlice x, size_t count, ModelFormat format) {
    if (format == ModelFormat::f32) throw refusal(r.prefix, "f32 is no model format");
    if (count % format_block_values(format)) throw refusal(r.prefix, "a model format's values are not whole blocks");
    if (count) held(r, "model format", {{x, count}});
    return count;
}

inline size_t model_format_pack(const Refusals& r, CSlice out, size_t stride, CSlice x, size_t rows, size_t dim, ModelFormat format) {
    if (format == ModelFormat::f32) throw refusal(r.prefix, "f32 is no packed model format");
    const size_t words = format_words(format, dim);
    if (stride < words) throw refusal(r.prefix, "packed rows closer than a row's words");
    if (!rows || !dim) return 0;
    const size_t n = reach(rows, stride, words), xn = size_mul(rows, dim);
    held(r, "packed model format", {{out, n}, {x, xn}});
    if (overlaps(out, n, x, xn)) throw refusal(r.prefix, "packed model format output must be disjoint from its input");
    return n;
}

// The operands of topk_rows and candidate_blocks: `picks` ids a row from its n scores and its length.
inline size_t selection(const Refusals& r, CSlice ids, CSlice scores, CSlice lens, size_t rows, size_t n, size_t picks) {
    if (!rows || !picks) return 0;
    const size_t written = size_mul(rows, picks), sn = size_mul(rows, n);
    held(r, "selection", {{ids, written}, {scores, sn}, {lens, rows}});
    if (overlaps(ids, written, scores, sn) || overlaps(ids, written, lens, rows)) throw refusal(r.prefix, "selection output must be disjoint from its inputs");
    return written;
}

inline size_t topk_rows(const Refusals& r, CSlice ids, CSlice scores, CSlice lens, size_t rows, size_t n, size_t k, uint32_t offset) {
    if (k > n || n >= UINT32_MAX || size_t(offset) + n >= UINT32_MAX) throw refusal(r.prefix, "invalid top-k rows dimensions");
    return selection(r, ids, scores, lens, rows, n, k);
}

inline size_t candidate_blocks(const Refusals& r, CSlice blocks, CSlice scores, CSlice lens, size_t rows, size_t n, size_t block_size, size_t k) {
    if (!block_size || !n || n >= UINT32_MAX) throw refusal(r.prefix, "invalid candidate block dimensions");
    return selection(r, blocks, scores, lens, rows, n, k);
}

inline size_t compress_pool(const Refusals& r, CSlice out, CSlice kv, CSlice score, CSlice w, size_t groups, size_t ratio, size_t dim, float eps) {
    if (!ratio || !dim || !std::isfinite(eps) || eps <= 0.0f) throw refusal(r.prefix, "invalid compressor pooling dimensions or epsilon");
    if (!groups) return 0;
    const size_t n = size_mul(groups, dim), in = size_mul(size_mul(groups, ratio), dim);
    held(r, "compressor pooling", {{out, n}, {kv, in}, {score, in}, {w, dim}});
    if (overlaps(out, n, kv, in) || overlaps(out, n, score, in) || overlaps(out, n, w, dim)) throw refusal(r.prefix, "compressor pooling output must be disjoint from its inputs");
    return n;
}

inline size_t sigmoid_gate_rows(const Refusals& r, CSlice msg, CSlice q, CSlice s, CSlice v, CSlice bias, CSlice scale, size_t rows, size_t width, const uint32_t* q_rows, const uint32_t* from) {
    if (!width) throw refusal(r.prefix, "code messages of no width");
    if (!rows) return 0;
    if (!q_rows || !from) throw refusal(r.prefix, "code messages without their rows");
    size_t qn = 0, fn = 0;
    for (size_t i = 0; i < rows; ++i) {
        if (from[i] == UINT32_MAX) continue;
        qn = std::max(qn, size_t(q_rows[i]) + 1);
        fn = std::max(fn, size_t(from[i]) + 1);
    }
    const size_t n = size_mul(rows, width), read = size_mul(fn, width);
    held(r, "code messages", {{msg, n}, {bias, width}, {q, size_mul(qn, width)}, {scale, qn}, {s, read}, {v, read}});
    return n;
}

inline size_t matmul_at_ids(const Refusals& r, CSlice out, CSlice x, CSlice w, size_t w_stride, size_t width, size_t nrows, CSlice ids, size_t groups, size_t k, size_t per, CSlice add,
                            size_t add_stride) {
    if (!width || !k || !per || per > k || (w_stride && w_stride < width)) throw refusal(r.prefix, "invalid grouped row dot dimensions");
    if (!groups) return 0;
    const size_t picks = size_mul(groups, k), n = size_mul(picks, k);
    held(r, "grouped row dot", {{out, n}, {x, size_mul(size_mul(groups, per), width)}, {w, reach(groups, w_stride, width)}, {ids, picks}});
    if (add.buffer) held(r, "grouped row dot", {{add, reach(groups, add_stride, nrows)}});
    return n;
}

// Whether a convolution is the tail subset the device kernels take: SiLU, a given residual, packed rows and out apart from x.
// Refuses a call of that subset without its residual, weights or dimensions.
inline bool tail_conv(const Refusals& r, CSlice out, CSlice x, const DepthwiseConv& a) {
    if (a.history != ConvHistory::tail || a.act != ConvAct::silu || a.residual_from != ConvResidual::given || a.divisor != 1.0f || a.dyn.buffer || a.out_stride || a.accumulate ||
        same_place(out, x))
        return false;
    if (!a.residual.buffer || !a.w.buffer) throw std::runtime_error("backend: depthwise_conv without its residual or weights");
    if (!a.channels || !a.taps || !a.dilation) throw refusal(r.prefix, "invalid dilated conv dimensions");
    return true;
}

// The floats of sparse_attention_sink's operands, 0 for a term the call leaves out, and its tail rows; all 0 where the call has no rows.
struct SparseFloats {
    size_t out = 0, kv = 0, ids = 0, entries = 0, bias = 0, gate = 0, tail = 0, tail_rows = 0;
};

// The rows a row of sparse_attention_sink may name in the device kernels.
inline constexpr size_t kSparseRowsMost = 1024;

// `most` is the rows a row may name, which the CPU leaves open.
inline SparseFloats sparse_attention_sink(const Refusals& r, size_t rows, size_t heads, size_t dim, size_t kv_rows, size_t k, float scale, size_t n_views, CSlice entry_ids, size_t entry_k,
                                          ModelFormat kv_format, const Backend::SinkTerms& terms, size_t most = kSparseRowsMost) {
    if (!heads || !dim || !std::isfinite(scale)) throw refusal(r.prefix, "invalid sparse attention dimensions or scale");
    if (!n_views && (entry_k || entry_ids.buffer)) throw refusal(r.prefix, "sparse attention entries without views");
    if (size_add(k, entry_k) > most) throw refusal(r.prefix, "sparse attention names at most " + std::to_string(most) + " rows a row");
    if (!rows) return {};
    if (terms.tail_rows && !terms.tail.buffer) throw refusal(r.prefix, "sparse attention tail rows without their buffer");
    if (terms.gate_form != Backend::GateForm::identity && !terms.gate.buffer) throw refusal(r.prefix, "sparse attention gate form without its gate");
    SparseFloats n;
    n.out = size_mul(rows, size_mul(heads, dim)), n.kv = size_mul(kv_rows, format_words(kv_format, dim)), n.ids = size_mul(rows, k);
    n.entries = entry_ids.buffer ? size_mul(rows, entry_k) : 0, n.bias = terms.place_bias.buffer ? size_mul(heads, k) : 0, n.gate = terms.gate.buffer ? size_mul(rows, heads) : 0;
    n.tail_rows = terms.tail.buffer ? terms.tail_rows : 0, n.tail = size_mul(n.tail_rows, dim);
    return n;
}

// The sink op's operands, for a call whose sizes sparse_attention_sink took; a backend holds the sizes to its kernels' word offsets between the two.
inline void sparse_sink_operands(const Refusals& r, const SparseFloats& n, CSlice out, CSlice q, CSlice kv, CSlice ids, CSlice sink, size_t heads, CSlice entry_ids, const Backend::SinkTerms& terms) {
    const Held always[] = {{q, n.out}, {kv, n.kv}, {sink, heads}}, given[] = {{entry_ids, n.entries}, {terms.place_bias, n.bias}, {terms.gate, n.gate}, {terms.tail, n.tail}};
    held(r, "sparse attention", {{out, n.out}, always[0], always[1], always[2]});
    if (!terms.host_ids) held(r, "sparse attention", {{ids, n.ids}});
    bool over = !terms.host_ids && overlaps(out, n.out, ids, n.ids);
    for (const Held& o : always) over = over || overlaps(out, n.out, o.slice, o.count);
    for (const Held& o : given) {
        if (o.count) held(r, "sparse attention", {o});
        over = over || overlaps(out, n.out, o.slice, o.count);
    }
    if (over) throw refusal(r.prefix, "sparse attention output must be disjoint from its inputs");
}

// sparse_attention's sizes and views, returning the call's rows, 0 without views; `head_fits` says whether the backend's kernels take a head this wide.
inline size_t sparse_attention(const Refusals& r, const KVView* views, size_t n_views, size_t id_stride, int n_head, int n_head_kv, int head_dim, size_t groups, size_t block_size,
                               bool head_fits = true) {
    if (!id_stride || n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv || head_dim <= 0 || !groups || size_t(n_head_kv) % groups || !block_size || !head_fits)
        throw refusal(r.prefix, "invalid sparse attention dimensions");
    if (n_views && !views) throw refusal(r.prefix, "sparse attention without views");
    size_t rows = 0;
    for (size_t i = 0; i < n_views; ++i) {
        if (!views[i].nq) throw refusal(r.prefix, "invalid sparse attention dimensions");
        rows = size_add(rows, views[i].nq);
    }
    return rows;
}

// The shift by which the device kernels split a slot into its block and the position in it, a row's slots staying below 2^31; the CPU divides and takes any block size.
inline unsigned sparse_block_shift(const Refusals& r, size_t id_stride, size_t block_size) {
    if (!block_size || (block_size & (block_size - 1))) throw refusal(r.prefix, "sparse attention blocks of a size that is not a power of two");
    unsigned shift = 0;
    while ((size_t(1) << shift) < block_size) ++shift;
    if (shift > 16 || id_stride > size_t(INT32_MAX) >> shift) throw refusal(r.prefix, "invalid sparse attention dimensions");
    return shift;
}

// sparse_attention's operands: `n` floats of queries and of output, and `n_ids` ids.
inline void sparse_attention_operands(const Refusals& r, CSlice out, CSlice q, size_t n, CSlice ids, size_t n_ids) {
    held(r, "sparse attention", {{q, n}, {ids, n_ids}, {out, n}});
    if (overlaps(out, n, q, n) || overlaps(out, n, ids, n_ids)) throw refusal(r.prefix, "sparse attention output overlaps an input");
}

// `layer` holds the buffers of the cache layer a sparse attention reads, null where the layer has none.
inline void sparse_attention_cache(const Refusals& r, CSlice out, std::initializer_list<const Buffer*> layer) {
    for (const Buffer* b : layer)
        if (out.buffer == b) throw refusal(r.prefix, "sparse attention output overlaps KV storage");
}

inline size_t chain_pick(const Refusals& r, CSlice next, CSlice score, CSlice cand, size_t seqs, size_t steps, size_t k) {
    if (!k) throw refusal(r.prefix, "a chain over no candidates");
    if (!seqs || !steps) return 0;
    const size_t n = size_mul(steps, seqs);
    held(r, "chain pick", {{next, n}, {score, size_mul(n, size_mul(k, k))}, {cand, size_mul(n, k)}});
    return n;
}

} // namespace backend::op_checks
