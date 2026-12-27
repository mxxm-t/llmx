#pragma once
// Calls every backend refuses (backends/op_checks.hpp), sent to it before anything is recorded: backend-errors runs them on the CPU, gpu-core on its fake device, backend-rocm and backend-vulkan on theirs.
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/backend.hpp"
#include "backends/op_checks.hpp"

namespace op_refusals {

// Sends every call to `b` and returns how many it refused as asked, throwing on the first other answer; the calls of no rows that must return are not counted.
// `words` are the backend's own, spelled by the test that calls it.
inline size_t check(backend::Backend& b, const backend::op_checks::Refusals& words) {
    using backend::CSlice;
    using backend::Slice;
    const size_t N = 64;
    const backend::BufferPtr mem = b.alloc(4 * N * sizeof(float));
    size_t calls = 0;
    const auto refused = [&](const std::function<void()>& call, const std::string& text) {
        std::string why = "not refused";
        try { call(); } catch (const std::runtime_error& e) { why = e.what(); }
        if (why != text) throw std::runtime_error("\"" + text + "\" was \"" + why + "\"");
        ++calls;
    };
    const auto at = [&](size_t offset) { return Slice{mem.get(), offset}; };
    // Each operand has a quarter of the allocation; `past` begins 4 floats before its end.
    const Slice o = at(0), p = at(N), q = at(2 * N), r = at(3 * N), past = at(4 * N - 4), none{};
    const std::string prefix(words.prefix), shared(words.shared);
    const auto outside = [&](const std::string& op) { return words.names_op ? prefix + op + " operand outside its allocation" : std::string("backend: buffer range outside the allocation"); };
    const backend::RowRun shorter{1, 1};

    refused([&] { b.copy_rows(o, 3, p, 4, 2, 4, false); }, shared + "invalid row copy dimensions");
    refused([&] { b.copy_rows(o, 4, past, 4, 2, 4, false); }, outside("row copy"));
    refused([&] { b.softcap(o, 4, 0.0f); }, shared + "a softcap that is not positive and finite");
    refused([&] { b.softcap(past, 5, 1.0f); }, outside("softcap"));
    refused([&] { b.clamped_relu_sq(o, p, 4, INFINITY); }, shared + "a clamp that is not positive and finite");
    refused([&] { b.clamped_relu_sq(o, at(1), 4, 1.0f); }, prefix + "clamped squared ReLU output must be disjoint or exactly in place");

    refused([&] { b.argmax_rows(o, p, 1, 0); }, prefix + std::string(words.ids));
    refused([&] { b.argmax_rows(o, past, 1, 5); }, outside("argmax_rows"));
    refused([&] { b.argmax_rows(o, p, 1, 4, CSlice(at(4 * N))); }, outside("argmax_rows"));
    refused([&] { b.argmax_part(o, p, 1, 4, 0, 2, 2); }, prefix + "argmax_part over no ids, ids a float does not hold, or a slot past its row");
    refused([&] { b.argmax_part(past, p, 1, 4, 0, 0, 2); }, outside("argmax_part"));
    refused([&] { b.argmax_pick(o, p, 1, 0, 4); }, prefix + "argmax_pick over no candidates or ids a float does not hold");
    refused([&] { b.argmax_pick(o, past, 1, 2, 4); }, outside("argmax_pick"));

    const uint32_t rows[2] = {0, 4};
    const float weights[2] = {1.0f, 1.0f};
    refused([&] { b.mix_rows(o, p, 4, 4, rows, weights, 1, 0); }, prefix + "invalid row mix dimensions");
    refused([&] { b.mix_rows(o, p, 4, 4, rows, nullptr, 1, 2); }, prefix + std::string(words.taps));
    refused([&] { b.mix_rows(o, p, 4, 4, rows, weights, 1, 2); }, prefix + std::string(words.table));
    refused([&] { b.mix_rows(o, past, 4, 5, rows, weights, 1, 2); }, outside("row mix"));

    refused([&] { b.gated_rms_norm(o, p, q, r, 1, 0, 4, 1e-6f); }, prefix + "invalid gated norm dimensions");
    refused([&] { b.gated_rms_norm(o, p, q, past, 1, 1, 8, 1e-6f); }, outside("gated norm"));
    refused([&] { b.sigmoid_mul(o, p, q, 1, 0, 4, 4, 4); }, prefix + "invalid sigmoid gate dimensions");
    refused([&] { b.sigmoid_mul(o, p, past, 2, 1, 4, 4, 4); }, outside("sigmoid gate"));

    refused([&] { b.silu_scaled(o, p, 1, 4, NAN); }, prefix + "invalid scaled SiLU dimensions or scale");
    refused([&] { b.silu_scaled(o, at(1), 1, 4, 1.0f); }, prefix + "scaled SiLU output must be disjoint or exactly in place");
    refused([&] { b.silu_scaled(o, none, 1, 4, 1.0f); }, prefix + "operand without storage");
    refused([&] { b.mix_streams(o, p, q, 1, 0, 4); }, prefix + "invalid stream mix dimensions");
    refused([&] { b.mix_streams(o, past, q, 1, 2, 4); }, outside("stream mix"));
    refused([&] { b.mix_streams(p, p, q, 1, 2, 4); }, prefix + "stream mix output must be disjoint from its inputs");
    refused([&] { b.inject_streams(o, p, q, 1, 2, 0); }, prefix + "invalid stream injection dimensions");
    refused([&] { b.inject_streams(o, p, p, 1, 2, 4); }, prefix + "stream injection operands must be disjoint");
    refused([&] { b.signed_sqrt_gate(o, p, q, r, 1, 0, 4); }, prefix + "invalid signed square-root gate dimensions");
    refused([&] { b.signed_sqrt_gate(o, p, q, o, 1, 2, 4); }, prefix + "signed square-root gate output must be disjoint from its inputs");
    refused([&] { b.hc_expand(o, p, q, r, r, 1, 0, 1); }, prefix + "invalid mHC expansion dimensions");
    refused([&] { b.hc_expand(o, p, at(1), r, r, 1, 2, 4); }, prefix + "mHC expansion output must be disjoint or exactly the stream");
    refused([&] { b.hc_coeffs(o, at(4), at(8), p, q, r, at(3 * N + 8), 1, 2, 0, 0.0f, 0.0f, 1); }, prefix + "invalid mHC coefficient dimensions or epsilon");
    refused([&] { b.hc_coeffs(o, at(4), at(8), past, q, r, at(3 * N + 8), 1, 2, 4, 0.0f, 0.0f, 1); }, outside("mHC coefficient"));
    refused([&] { b.hc_coeffs(o, at(4), at(8), p, o, r, at(3 * N + 8), 1, 2, 4, 0.0f, 0.0f, 1); }, prefix + "mHC coefficient outputs overlap their inputs");
    refused([&] { b.hc_coeffs(o, at(1), at(8), p, q, r, at(3 * N + 8), 1, 2, 4, 0.0f, 0.0f, 1); }, prefix + "mHC coefficient outputs must be disjoint");
    refused([&] { b.hc_collapse_norm(o, p, q, r, 1, 2, 4, 0.0f); }, prefix + "invalid mHC collapse dimensions or epsilon");
    refused([&] { b.hc_collapse_norm(o, past, q, r, 1, 2, 4, 1e-6f); }, outside("mHC collapse"));
    refused([&] { b.hc_collapse_norm(o, o, q, r, 1, 2, 4, 1e-6f); }, prefix + "mHC collapse output must be disjoint from its inputs");
    refused([&] { b.unit_rows(o, none, p, 1, 0, 1.0f, 0.0f, backend::RowScale::none); }, prefix + "unit rows of no width");
    refused([&] { b.unit_rows(o, past, p, 5, 2, 1.0f, 0.0f, backend::RowScale::none); }, outside("unit rows"));
    refused([&] { b.tap_weighted_rows(o, p, 4, rows, 1, 2, q, r, 1, 4, false); }, prefix + "invalid tap weighted rows dimensions");
    refused([&] { b.tap_weighted_rows(o, p, 4, nullptr, 1, 2, q, r, 2, 4, false); }, prefix + "tap weighted rows without their taps' rows");
    refused([&] { b.tap_weighted_rows(o, past, 4, rows, 1, 2, q, r, 2, 4, false); }, outside("tap weighted rows"));
    refused([&] { b.tap_weighted_rows(o, o, 4, rows, 1, 2, q, r, 2, 4, false); }, prefix + "tap weighted rows into their own source");

    refused([&] { b.gather_rows(o, p, 4, nullptr, 1); }, prefix + "gather without rows");
    refused([&] { b.gather_rows(o, past, 4, rows, 2); }, outside("gather"));
    refused([&] { b.gather_rows(past, p, 4, rows, 2); }, outside("gather"));
    refused([&] { b.layer_norm_rows(o, p, q, r, 1, 4, 3, 1e-6f); }, prefix + "invalid layer norm dimensions");
    for (float eps : {-1.0f, NAN, INFINITY}) refused([&] { b.layer_norm_rows(o, p, q, r, 1, 4, 4, eps); }, prefix + "invalid layer norm dimensions");
    refused([&] { b.layer_norm_rows(o, past, q, r, 2, 4, 4, 1e-6f); }, outside("layer norm"));
    refused([&] { b.model_format_qdq(o, 128, backend::ModelFormat::f32); }, prefix + "f32 is no model format");
    refused([&] { b.model_format_qdq(o, 1, backend::ModelFormat::fp4_power); }, prefix + "a model format's values are not whole blocks");
    refused([&] { b.model_format_qdq(past, 128, backend::ModelFormat::fp8_power); }, outside("model format"));
    refused([&] { b.model_format_pack(o, 128, p, 1, 128, backend::ModelFormat::f32); }, prefix + "f32 is no packed model format");
    refused([&] { b.model_format_pack(o, 1, p, 1, 128, backend::ModelFormat::fp8_power); }, prefix + "packed rows closer than a row's words");
    refused([&] { b.model_format_pack(o, 128, past, 1, 128, backend::ModelFormat::fp8_power); }, outside("packed model format"));
    refused([&] { b.model_format_pack(o, 128, o, 1, 128, backend::ModelFormat::fp8_power); }, prefix + "packed model format output must be disjoint from its input");
    refused([&] { b.topk_rows(o, p, q, 1, 4, 5, 0); }, prefix + "invalid top-k rows dimensions");
    refused([&] { b.topk_rows(o, past, q, 1, 8, 2, 0); }, outside("selection"));
    refused([&] { b.topk_rows(o, o, q, 1, 4, 2, 0); }, prefix + "selection output must be disjoint from its inputs");
    refused([&] { b.candidate_blocks(o, p, q, 1, 4, 0, 1); }, prefix + "invalid candidate block dimensions");
    refused([&] { b.candidate_blocks(o, p, past, 5, 4, 2, 1); }, outside("selection"));
    refused([&] { b.candidate_blocks(o, p, o, 1, 4, 2, 1); }, prefix + "selection output must be disjoint from its inputs");
    refused([&] { b.compress_pool(o, p, q, r, 1, 2, 4, 0.0f); }, prefix + "invalid compressor pooling dimensions or epsilon");
    refused([&] { b.compress_pool(o, past, q, r, 1, 2, 4, 1e-6f); }, outside("compressor pooling"));
    refused([&] { b.compress_pool(o, p, o, r, 1, 2, 4, 1e-6f); }, prefix + "compressor pooling output must be disjoint from its inputs");
    refused([&] { b.sigmoid_gate_rows(o, p, q, r, p, q, 1, 0, rows, rows); }, prefix + "code messages of no width");
    refused([&] { b.sigmoid_gate_rows(o, p, q, r, p, q, 1, 4, rows, nullptr); }, prefix + "code messages without their rows");
    refused([&] { b.sigmoid_gate_rows(o, past, q, r, p, q, 2, 4, rows, rows); }, outside("code messages"));
    refused([&] { b.matmul_at_ids(o, p, q, 4, {}, 4, 8, r, 1, 2, 3, {}, 0); }, prefix + "invalid grouped row dot dimensions");
    refused([&] { b.matmul_at_ids(o, past, q, 4, {}, 4, 8, r, 1, 2, 2, {}, 0); }, outside("grouped row dot"));
    refused([&] { b.matmul_at_ids(o, p, q, 4, {}, 4, 8, r, 1, 2, 2, past, 8); }, outside("grouped row dot"));
    refused([&] { b.chain_pick(o, p, q, 1, 2, 0); }, prefix + "a chain over no candidates");
    refused([&] { b.chain_pick(o, past, q, 1, 2, 2); }, outside("chain pick"));

    refused([&] { b.tanh_gate_mix({{o, p, q, r, r}}, 1, 0, 0, 0, 0); }, shared + "invalid gate mix dimensions");
    refused([&] { b.tanh_gate_mix({{o, p, q, r, r}}, 2, 4, 4, 3, 4); }, shared + "invalid gate mix dimensions");
    using Terms = backend::Backend::SinkTerms;
    const auto sparse = [&](size_t heads, float scale, size_t entry_k, const Terms& terms, size_t k = 1, size_t n_rows = 1) {
        const auto f32 = backend::ModelFormat::f32;
        b.sparse_attention_sink(o, p, q, r, r, n_rows, heads, 4, 2, k, scale, 0, nullptr, 0, {}, entry_k, f32, f32, terms);
    };
    Terms tail{}, gate{};
    tail.tail_rows = 1, gate.gate_form = backend::Backend::GateForm::tanh;
    refused([&] { sparse(0, 1.0f, 0, {}); }, prefix + "invalid sparse attention dimensions or scale");
    refused([&] { sparse(1, NAN, 0, {}); }, prefix + "invalid sparse attention dimensions or scale");
    refused([&] { sparse(1, 1.0f, 1, {}); }, prefix + "sparse attention entries without views");
    // The device kernels name at most 1024 rows a row; the CPU has no such limit and refuses the ids past their allocation.
    refused([&] { sparse(1, 1.0f, 0, {}, 1025); }, prefix == "backend: " ? outside("sparse attention") : prefix + "sparse attention names at most 1024 rows a row");
    refused([&] { sparse(1, 1.0f, 0, tail); }, prefix + "sparse attention tail rows without their buffer");
    refused([&] { sparse(1, 1.0f, 0, gate); }, prefix + "sparse attention gate form without its gate");
    // Without rows nothing reads the tail or the gate, so their missing buffers are no fault on any backend, while bad dimensions still are.
    const auto returns = [](const std::function<void()>& call, const std::string& what) {
        try { call(); } catch (const std::runtime_error& e) { throw std::runtime_error(what + " was refused: " + e.what()); }
    };
    returns([&] { sparse(1, 1.0f, 0, {}, 1, 0); }, "sparse attention of no rows");
    returns([&] { sparse(1, 1.0f, 0, tail, 1, 0); }, "sparse attention of no rows with tail rows without their buffer");
    returns([&] { sparse(1, 1.0f, 0, gate, 1, 0); }, "sparse attention of no rows with a gate form without its gate");
    refused([&] { sparse(0, 1.0f, 0, {}, 1, 0); }, prefix + "invalid sparse attention dimensions or scale");

    // Runs that end before the call's rows are refused by the runs' own check on every backend.
    const auto runs_refused = [&](const std::function<void()>& call, const char* op) {
        try { call(); } catch (const std::runtime_error&) { ++calls; return; }
        throw std::runtime_error(std::string(op) + " took runs that end before its rows");
    };
    runs_refused([&] { b.silu_scaled(o, p, 2, 4, 1.0f, {&shorter, 1}); }, "silu_scaled");
    runs_refused([&] { b.mix_streams(o, p, q, 2, 2, 4, {&shorter, 1}); }, "mix_streams");
    runs_refused([&] { b.signed_sqrt_gate(o, p, q, r, 2, 2, 4, {&shorter, 1}); }, "signed_sqrt_gate");
    return calls;
}

} // namespace op_refusals
