#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "backends/backend.hpp"
#include "format/gguf.hpp"
#include "model/arch/dflash.hpp"
#include "model/arch/metadata.hpp"
#include "model/architecture.hpp"
#include "model/weights.hpp"

// The parts of a DFly2 drafter (docs/SPECULATIVE.md, section 12) that do not depend on its target's attention: the sidecar's shared checks, its fusion, and what a correction pass does around its attention.
// The target's module gives the stages, the correction's attention and the arena's slots.
namespace infer::dfly2 {

// The roles every DFly2 drafter has, from an id its target gives; the target's own follow at role_count.
enum Role : uint16_t {
    fusion_proj, fusion_enorm, fusion_hnorm, fusion_gate, final_norm, hidden_norm, embed_norm, ffn_gate, ffn_up, ffn_down, block_gate, gate_bias, rel_bias, block_sinks,
    role_count
};

// The keys a DFly2 sidecar states about its own block, refused unless non-causal, drafting past the anchor, and reading its cached rows (`reads` names them) and picks from the same target layers.
inline void check_sidecar(const gguf::GGUFModel& side, const std::string& reads) {
    const auto refuse = [](const std::string& text) { return std::runtime_error("inference: DFly2 sidecar " + text); };
    if (metadata::boolean(side, "dflash.attention.causal", true)) throw refuse("must attend over its block non-causally");
    if (metadata::boolean(side, "dflash.sample_from_anchor", true)) throw refuse("must draft past its anchor, the block's first row");
    if (metadata::counts(side, "dflash.target_kv_layers") != metadata::counts(side, "dflash.target_index_layers"))
        throw refuse("must read each stage's " + reads + " and picks from one target layer");
}

// Length `axis` of the sidecar's tensor `name`.
inline uint64_t width(const TensorIndex& tensors, const std::string& name, size_t axis) {
    const TensorView& v = tensors.view(tensors.at(name));
    if (v.shape.size() <= axis || !v.shape[axis]) throw std::runtime_error("inference: the DFly2 tensor " + name + " has no such axis");
    return v.shape[axis];
}

// The correction's own widths: its feed-forward's, and the places its two biases hold.
struct Widths { uint64_t ff, places; };

// add(id, kind, name, in, out) for each shared role from id `base`: the fusion under `first`, the final norm and the correction under `last`, for blocks of A rows E wide whose correction reads `heads` heads.
template <class Add>
Widths plan_roles(const TensorIndex& tensors, uint16_t base, const std::string& first, const std::string& last, uint64_t E, uint64_t heads, size_t A, Add&& add) {
    const uint64_t F = width(tensors, last + "corr.ffn_gate.weight", 1), S = width(tensors, last + "corr.block_rel_bias.weight", 0);
    if (S < A) throw std::runtime_error("inference: the DFly2 block is wider than its correction's place bias");
    if (width(tensors, last + "corr.block_gate_bias.weight", 0) != S) throw std::runtime_error("inference: the DFly2 correction's gate bias and place bias differ in places");
    const auto role = [&](Role r, RoleKind kind, const std::string& name, uint64_t in, uint64_t out = 1) { add(uint16_t(base + r), kind, name, in, out); };
    role(fusion_proj, RoleKind::matrix, first + "fusion.eh_proj.weight", 2 * E, E);
    role(fusion_enorm, RoleKind::norm, first + "fusion.enorm.weight", E);
    role(fusion_hnorm, RoleKind::norm, first + "fusion.hnorm.weight", E);
    role(fusion_gate, RoleKind::norm, first + "fusion.gate.weight", E);
    role(final_norm, RoleKind::norm, last + "output_norm.weight", E);
    role(hidden_norm, RoleKind::norm, last + "corr.hidden_norm.weight", E);
    role(embed_norm, RoleKind::norm, last + "corr.embed_norm.weight", E);
    role(ffn_gate, RoleKind::matrix, last + "corr.ffn_gate.weight", 2 * E, F);
    role(ffn_up, RoleKind::matrix, last + "corr.ffn_up.weight", 2 * E, F);
    role(ffn_down, RoleKind::matrix, last + "corr.ffn_down.weight", F, E);
    role(block_gate, RoleKind::matrix, last + "corr.block_gate.weight", 2 * E, heads);
    role(gate_bias, RoleKind::table, last + "corr.block_gate_bias.weight", S, heads);
    role(rel_bias, RoleKind::table, last + "corr.block_rel_bias.weight", S, heads);
    role(block_sinks, RoleKind::norm, last + "corr.block_sinks.weight", heads);
    return {F, S};
}

// The anchors' rows of `table` and each sequence's carried normed row, side by side and normed in `cat`, through eh_proj into `out`; `staged` holds the two before.
// A carried row is `carried` floats: its normed row, then from float `residual` each stage's T picks, copied here into all A of the sequence's rows of that stage's plane `planes`.
inline void fuse(const DraftStep& s, const Step& x, const Weight* w, const Weight& table, size_t planes, size_t stages, size_t T, size_t A, size_t residual, size_t carried,
                 backend::Slice staged, backend::Slice cat, backend::Slice out, float eps) {
    const size_t E = table.nin, R = s.rows;
    s.b.embed_ids(staged, table.operand(), E, table.nout, s.id, R);
    for (size_t i = 0; i < R; ++i) {
        const size_t from = s.prev.offset + size_t(s.prev_rows[i]) * carried;
        s.b.copy(*staged.buffer, (staged.offset + (R + i) * E) * sizeof(float), *s.prev.buffer, from * sizeof(float), E * sizeof(float));
        for (size_t st = 0; st < stages; ++st) {
            const backend::Slice plane = x.plane(planes, st, T);
            for (size_t k = 0; k < A; ++k)
                s.b.copy(*plane.buffer, (plane.offset + (i * A + k) * T) * sizeof(float), *s.prev.buffer, (from + residual + st * T) * sizeof(float), T * sizeof(float));
        }
    }
    for (size_t i = 0; i < R; ++i) s.indices[2 * i] = uint32_t(i), s.indices[2 * i + 1] = uint32_t(R + i);
    s.b.gather_rows(cat, staged, E, s.indices, 2 * R);
    const backend::Slice carry{cat.buffer, cat.offset + E};
    s.b.rms_norm_rows(cat, cat, w[fusion_enorm].slice(), R, E, 2 * E, eps);
    s.b.rms_norm_rows(carry, carry, w[fusion_hnorm].slice(), R, E, 2 * E, eps);
    const backend::RowRun lead{R, 1};
    const Weight& proj = w[fusion_proj];
    s.b.matmul(proj.operand(), cat, out, proj.nin, proj.nout, R, {&lead, 1}, s.dtype);
}

// The rows of `table` for each block row's previous token in correction pass j: the anchor for rows 0 and 1 and for those past row j + 1, else draft k - 2, which pass k - 2 picked right after the anchors' ids.
inline void previous_rows(const DraftStep& s, const Weight& table, size_t j, size_t A, backend::Slice ids, backend::Slice out) {
    const size_t R = s.rows, n = R * A;
    for (size_t i = 0; i < R; ++i)
        for (size_t k = 0; k < A; ++k) s.indices[i * A + k] = k < 2 || k > j + 1 ? uint32_t(i) : uint32_t((k - 1) * R + i);
    s.b.gather_rows(ids, s.id, 1, s.indices, n);
    s.b.embed_ids(out, table.operand(), table.nin, table.nout, ids, n);
}

// The block read's gate before its tanh, [rows][heads] in `gates`: its projection of `cat` plus the bias of the row's place in the block, moved to places x heads right after the gates first.
inline void block_gates(const DraftStep& s, const Step& x, const Weight* w, backend::CSlice cat, backend::Slice gates, size_t A) {
    const Weight& gate = w[block_gate];
    const size_t H = gate.nout, S = w[gate_bias].nin;
    const backend::Slice bias{gates.buffer, gates.offset + x.rows * H};
    s.b.matmul(gate.operand(), cat, gates, gate.nin, H, x.rows, x.runs, s.dtype);
    for (size_t k = 0; k < A; ++k)
        for (size_t h = 0; h < H; ++h) s.indices[k * H + h] = uint32_t(h * S + k);
    s.b.gather_rows(bias, w[gate_bias].slice(), 1, s.indices, A * H);
    s.b.add_bias(gates, bias, s.rows, A * H);
}

// Draft j of each sequence: the target's head over its corrected row j + 1 of `rows`, gathered into `picked`, and the largest logit's id, after draft j - 1's.
inline void pick(const DraftStep& s, const Weight& head, size_t j, size_t A, backend::CSlice rows, backend::Slice picked) {
    const size_t R = s.rows, E = head.nin, V = head.nout;
    for (size_t i = 0; i < R; ++i) s.indices[i] = uint32_t(i * A + j + 1);
    s.b.gather_rows(picked, rows, E, s.indices, R);
    const backend::RowRun lead{R, 1};
    const backend::Slice logits{s.logits.buffer, s.logits.offset + j * R * V};
    s.b.matmul_logits(head.operand(), picked, logits, E, V, R, {&lead, 1}, s.dtype);
    s.b.argmax_rows({s.next.buffer, s.next.offset + j * R}, logits, R, V, j ? backend::CSlice{s.next.buffer, s.next.offset + (j - 1) * R} : s.id);
}

} // namespace infer::dfly2
