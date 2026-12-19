#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/backend.hpp"
#include "format/gguf.hpp"
#include "image/image.hpp"
#include "model/arch/metadata.hpp"
#include "model/encoder.hpp"
#include "model/weights.hpp"

// The Pixtral vision tower of Mistral 5, read from an mmproj GGUF whose projector is pixtral (docs/NEMOCHONK.md, section 8).

namespace infer::pixtral_vision {

struct Config {
    size_t width = 0, mlp = 0, blocks = 0, heads = 0, patch = 0, merge = 0, out = 0, image_size = 0;
    float eps = 1e-5f;
    double theta = 10000.0;
    float mean[3] = {0, 0, 0}, std[3] = {0, 0, 0};
};

inline Config read_config(const gguf::GGUFModel& m) {
    using namespace metadata;
    Config c;
    c.width = size_t(integer(m, "clip.vision.embedding_length"));
    c.mlp = size_t(integer(m, "clip.vision.feed_forward_length"));
    c.blocks = size_t(integer(m, "clip.vision.block_count"));
    c.heads = size_t(integer(m, "clip.vision.attention.head_count"));
    c.patch = size_t(integer(m, "clip.vision.patch_size"));
    c.merge = size_t(integer(m, "clip.vision.spatial_merge_size"));
    c.out = size_t(integer(m, "clip.vision.projection_dim"));
    c.image_size = size_t(integer(m, "clip.vision.image_size"));
    c.eps = float(real(m, "clip.vision.attention.layer_norm_epsilon", 1e-5f));
    c.theta = real(m, "clip.rope.freq_base", 0.0f);
    three_floats(m, "clip.vision.image_mean", c.mean);
    three_floats(m, "clip.vision.image_std", c.std);
    if (!boolean(m, "clip.use_silu", false)) throw std::runtime_error("inference: unsupported metadata clip.use_silu (the SwiGLU feed-forward is required)");
    if (!c.width || !c.mlp || !c.blocks || !c.heads || !c.patch || !c.out || !(c.theta > 0)) throw std::runtime_error("inference: invalid pixtral metadata");
    if (c.merge != 2) throw std::runtime_error("inference: unsupported metadata clip.vision.spatial_merge_size (only 2 is supported)");
    if (c.image_size < c.patch * c.merge || c.image_size % (c.patch * c.merge))
        throw std::runtime_error("inference: unsupported metadata clip.vision.image_size (whole cells of patch * merge pixels are required)");
    if (c.width % c.heads || (c.width / c.heads) % 4) throw std::runtime_error("inference: unsupported vision head width (a multiple of 4 is required)");
    if ((c.width / c.heads) / 2 > 128) throw std::runtime_error("inference: unsupported vision head width (at most 256)");
    return c;
}

// The roles, by id: the patch embedding and its norm, each block's nine, the merger's norm and matrix, the adapter's two layers and the two marker rows of the text embedding.
enum : uint16_t { patch_w, pre_ln, kBlockBase };
inline constexpr uint16_t kPerBlock = 9;
enum : uint16_t { ln1_w, q_w, k_w, v_w, out_w, ln2_w, gate_w, up_w, down_w };
enum : uint16_t { merge_ln, merge_w, mm1_w, mm2_w, img_break, img_end, kTail };

// The arena's slots, the floats one patch takes in each; the tail reuses s_h, s_qkv and s_mlp once the blocks are done.
enum : size_t { s_pixels, s_x, s_h, s_qkv, s_attn, s_mlp, s_out, kSlots };
enum : size_t { t_cos, t_sin, kTables };

inline const char* const kBreak = "[IMG_BREAK]";
inline const char* const kEnd = "[IMG_END]";
inline const char* const kTextEmbedding = "token_embd.weight";

class Module final : public VisionArchitecture {
public:
    explicit Module(Config c) : c_(c) {}

    // The longest side within image_size, or, with N tokens, within the largest whole cells whose square block of rows fits N.
    image::Params preprocess(std::optional<uint64_t> max_tokens) const override {
        image::Params p;
        p.patch = uint32_t(c_.patch);
        p.merge = uint32_t(c_.merge);
        for (int i = 0; i < 3; ++i) {
            p.mean[i] = c_.mean[i];
            p.std[i] = c_.std[i];
        }
        p.fit = image::Fit::longest_side;
        p.matte = image::Matte::white;
        p.max_side = uint32_t(c_.image_size);
        if (max_tokens) {
            const uint64_t most = rows_of(cells());
            if (*max_tokens < kSmallestBlock)
                throw std::runtime_error("vision: an image takes at least " + std::to_string(kSmallestBlock) + " tokens, not " + std::to_string(*max_tokens));
            if (*max_tokens > most) throw std::runtime_error("vision: an image takes at most " + std::to_string(most) + " tokens, not " + std::to_string(*max_tokens));
            uint64_t n = 1;
            while (rows_of(n + 1) <= *max_tokens) ++n;
            p.max_side = uint32_t(n * cell());
        }
        return p;
    }
    // A square image at the longest side gives the most rows: n rows of n tokens and their break.
    uint64_t max_tokens(const image::Params& p) const override { return rows_of(p.max_side / cell()); }
    uint64_t min_tokens(const image::Params&) const override { return kSmallestBlock; }
    size_t tokens(uint32_t grid_h, uint32_t grid_w) const override { return size_t(grid_h / c_.merge) * (grid_w / c_.merge + 1); }
    EncodeBound bound(const image::Params& p) const override {
        const size_t n = p.max_side / cell(), T = n * n, K = c_.merge * c_.merge;
        EncodeBound b;
        b.patches = K * T;
        b.arena_patches = arena(b.patches, size_t(rows_of(n)));
        const size_t crossing = size_t(std::sqrt(double(kPieceProducts) / double(2 * c_.width)));
        b.attention_rows = std::max(attention_rows(std::min(b.patches, crossing), c_.width), attention_rows(std::min(b.patches, crossing + 1), c_.width));
        return b;
    }
    VisionPositions positions() const override { return VisionPositions::text; }
    ImageTokenTexts token_texts() const override { return {"", "[IMG]", ""}; }
    TextRows text_rows() const override { return {kTextEmbedding, {kBreak, kEnd}, c_.out}; }

    EncoderPlan plan(const TensorIndex& tensors) const override {
        const size_t D = c_.width, F = c_.mlp, in = c_.patch * c_.patch * 3, K = c_.merge * c_.merge, O = c_.out;
        const TensorView& pe = tensors.view(tensors.at("v.patch_embd.weight"));
        if (pe.shape.size() != 4 || pe.shape[0] != c_.patch || pe.shape[1] != c_.patch || pe.shape[2] != 3 || pe.shape[3] != D)
            throw std::runtime_error("inference: incompatible tensor layout v.patch_embd.weight");
        EncoderPlan p;
        const auto role = [&](uint16_t id, const std::string& name, RoleKind kind, uint64_t rin, uint64_t rout) {
            p.roles.push_back(Role{id, Part::embed, kind, name, "", rin, rout});
        };
        role(patch_w, "v.patch_embd.weight", RoleKind::matrix, in, D);
        role(pre_ln, "v.pre_ln.weight", RoleKind::norm, D, 1);
        for (size_t l = 0; l < c_.blocks; ++l) {
            const uint16_t b = uint16_t(kBlockBase + l * kPerBlock);
            const std::string n = "v.blk." + std::to_string(l) + ".";
            role(b + ln1_w, n + "ln1.weight", RoleKind::norm, D, 1);
            role(b + q_w, n + "attn_q.weight", RoleKind::matrix, D, D);
            role(b + k_w, n + "attn_k.weight", RoleKind::matrix, D, D);
            role(b + v_w, n + "attn_v.weight", RoleKind::matrix, D, D);
            role(b + out_w, n + "attn_out.weight", RoleKind::matrix, D, D);
            role(b + ln2_w, n + "ln2.weight", RoleKind::norm, D, 1);
            role(b + gate_w, n + "ffn_gate.weight", RoleKind::matrix, D, F);
            role(b + up_w, n + "ffn_up.weight", RoleKind::matrix, D, F);
            role(b + down_w, n + "ffn_down.weight", RoleKind::matrix, F, D);
        }
        const uint16_t t = tail();
        role(t + merge_ln, "mm.input_norm.weight", RoleKind::norm, D, 1);
        role(t + merge_w, "mm.patch_merger.weight", RoleKind::matrix, K * D, D);
        role(t + mm1_w, "mm.1.weight", RoleKind::matrix, D, O);
        role(t + mm2_w, "mm.2.weight", RoleKind::matrix, O, O);
        role(t + img_break, text_row_name(kTextEmbedding, kBreak), RoleKind::norm, O, 1);
        role(t + img_end, text_row_name(kTextEmbedding, kEnd), RoleKind::norm, O, 1);
        // torch's unfold lays a token's inputs out channel by channel, d * 4 + k; regrouped, they are its 4 patch rows, which the merge-block order of the patches lays one after another.
        p.regrouped = {Regroup{uint16_t(t + merge_w), K}};
        p.role_ids = size_t(t + kTail);
        p.ops = {backend::Op::gelu, backend::Op::rope_streams, backend::Op::rope_forms, backend::Op::attention_full};
        p.slots.assign(kSlots, 0);
        p.slots[s_pixels] = in;
        p.slots[s_x] = p.slots[s_h] = p.slots[s_attn] = D;
        p.slots[s_qkv] = 3 * D;
        p.slots[s_mlp] = 2 * F;
        p.slots[s_out] = (O + 1) / 2;
        p.input_slot = s_pixels;
        p.output_slot = s_out;
        p.heads = c_.heads;
        p.head_dim = D / c_.heads;
        p.out_width = O;
        p.tables.assign(kTables, 0);
        p.tables[t_cos] = p.tables[t_sin] = max_side() * (p.head_dim / 2);
        return p;
    }

    // Pair j of a head turns by the patch's row times f[2j] for j < head_dim / 4 and by its column times f[2(j - head_dim / 4) + 1] after, f[i] = theta^(-2i / head_dim), in double.
    void fill_tables(std::vector<std::vector<float>>& t) const override {
        const size_t hd = c_.width / c_.heads, half = hd / 2, quarter = hd / 4, rows = t[t_cos].size() / half;
        for (size_t p = 0; p < rows; ++p)
            for (size_t j = 0; j < half; ++j) {
                const size_t i = j < quarter ? 2 * j : 2 * (j - quarter) + 1;
                const double a = double(p) * (1.0 / std::pow(c_.theta, double(2 * i) / double(hd)));
                t[t_cos][p * half + j] = float(std::cos(a));
                t[t_sin][p * half + j] = float(std::sin(a));
            }
    }

    // The patches come in merge-block order, so patch k is (by * 2 + iy, bx * 2 + ix) of block (by, bx); the block's rows are each token row's tokens and a break, the last an end.
    EncodeInputs inputs(uint32_t gh, uint32_t gw) const override {
        const size_t M = c_.merge;
        if (gh > max_side() || gw > max_side()) throw std::runtime_error("inference: an image grid past the rope table");
        if (!gh || !gw || gh % M || gw % M) throw std::runtime_error("inference: a pixtral grid of no whole merge blocks");
        const size_t n = size_t(gh) * gw, h = gh / M, w = gw / M, T = h * w;
        EncodeInputs in;
        in.arena_patches = arena(n, tokens(gh, gw));
        in.positions.resize(2 * n);
        for (size_t by = 0, k = 0; by < h; ++by)
            for (size_t bx = 0; bx < w; ++bx)
                for (size_t iy = 0; iy < M; ++iy)
                    for (size_t ix = 0; ix < M; ++ix, ++k) {
                        in.positions[2 * k] = uint32_t(by * M + iy);
                        in.positions[2 * k + 1] = uint32_t(bx * M + ix);
                    }
        for (size_t ty = 0; ty < h; ++ty) {
            for (size_t tx = 0; tx < w; ++tx) in.layout.push_back(uint32_t(ty * w + tx));
            in.layout.push_back(uint32_t(ty + 1 < h ? T : T + 1));
        }
        return in;
    }

    // The patch embedding, then each block as its projections, its attention in runs of query rows, and the rest, then the merger and the adapter.
    size_t pieces(size_t patches) const override { return 2 + c_.blocks * (2 + attention_runs(patches, c_.width)); }

    void encode(const EncodeStep& s, size_t piece) const override {
        backend::Backend& b = s.b;
        const size_t D = c_.width, F = c_.mlp, n = s.patches;
        const backend::RowRun run{n, n};
        const backend::RowRuns runs{&run, 1};
        const Weight* w = s.w;
        const size_t per_block = 2 + attention_runs(n, D);
        if (piece == 0) {
            b.matmul(w[patch_w].operand(), s.slot(s_pixels), s.slot(s_h), c_.patch * c_.patch * 3, D, n, runs, s.dtype);
            b.rms_norm_rows(s.slot(s_x), s.slot(s_h), w[pre_ln].slice(), n, D, D, c_.eps);
            return;
        }
        if (piece == pieces(n) - 1) {
            adapter(s);
            return;
        }
        const size_t l = (piece - 1) / per_block, part = (piece - 1) % per_block;
        const Weight* lw = w + kBlockBase + l * kPerBlock;
        const backend::Slice qkv = s.slot(s_qkv), q = qkv, k = at(qkv, n * D), v = at(qkv, 2 * n * D);
        if (part == 0) {
            b.rms_norm_rows(s.slot(s_h), s.slot(s_x), lw[ln1_w].slice(), n, D, D, c_.eps);
            b.matmul_group({{lw[q_w].operand(), q, D}, {lw[k_w].operand(), k, D}, {lw[v_w].operand(), v, D}}, s.slot(s_h), D, n, runs, s.dtype);
            bias_rope_kv(s, q, k, v, {}, {}, {}, n, D, c_.heads, {s.tables[t_cos].get(), 0}, {s.tables[t_sin].get(), 0}, backend::RopeForm{true});
            return;
        }
        if (part + 1 < per_block) {
            attention_run(s, q, s.slot(s_attn), n, part - 1, D, c_.heads);
            return;
        }
        b.matmul_add(lw[out_w].operand(), s.slot(s_attn), s.slot(s_x), D, D, n, runs, s.dtype);
        b.rms_norm_rows(s.slot(s_h), s.slot(s_x), lw[ln2_w].slice(), n, D, D, c_.eps);
        const backend::Slice gate = s.slot(s_mlp), up = at(gate, n * F);
        b.matmul_group({{lw[gate_w].operand(), gate, F}, {lw[up_w].operand(), up, F}}, s.slot(s_h), D, n, runs, s.dtype);
        b.silu_mul(gate, gate, up, n * F, {}, runs);
        b.matmul_add(lw[down_w].operand(), gate, s.slot(s_x), F, D, n, runs, s.dtype);
    }

private:
    // A one-token image: its row and the end.
    static constexpr uint64_t kSmallestBlock = 2;

    // The merger's norm over every patch, its matrix over each token's 4 patch rows, the adapter's two layers with the tanh GELU between, then the block laid out with the breaks and the end.
    void adapter(const EncodeStep& s) const {
        backend::Backend& b = s.b;
        const size_t D = c_.width, K = c_.merge * c_.merge, O = c_.out, n = s.patches, T = n / K;
        const EncodeInputs& in = *s.inputs;
        const backend::RowRun run{T, T};
        const backend::RowRuns runs{&run, 1};
        const Weight* t = s.w + tail();
        const backend::Slice merged = s.slot(s_x), m1 = s.slot(s_qkv), m2 = s.slot(s_mlp);
        b.rms_norm_rows(s.slot(s_h), s.slot(s_x), t[merge_ln].slice(), n, D, D, c_.eps);
        b.matmul(t[merge_w].operand(), s.slot(s_h), merged, K * D, D, T, runs, s.dtype);
        b.matmul(t[mm1_w].operand(), merged, m1, D, O, T, runs, s.dtype);
        b.gelu(m1, m1, T * O, backend::GeluForm::tanh);
        b.matmul(t[mm2_w].operand(), m1, m2, O, O, T, runs, s.dtype);
        for (size_t i = 0; i < 2; ++i)
            b.copy(*m2.buffer, (m2.offset + (T + i) * O) * sizeof(float), *t[img_break + i].data, 0, O * sizeof(float));
        b.gather_rows(s.slot(s_out), m2, O, in.layout.data(), in.layout.size());
    }

    // The arena's patch rows for n patches and a block of `rows`: mm.1's in s_qkv, mm.2's and the markers in s_mlp and the block in s_out, each in patch rows of its slot.
    size_t arena(size_t n, size_t rows) const {
        const size_t T = n / (c_.merge * c_.merge), O = c_.out;
        const auto over = [](size_t floats, size_t per) { return (floats + per - 1) / per; };
        return std::max({n, over(T * O, 3 * c_.width), over((T + 2) * O, 2 * c_.mlp), over(rows * O, (O + 1) / 2)});
    }
    size_t cell() const { return c_.patch * c_.merge; }
    size_t cells() const { return c_.image_size / cell(); }
    static uint64_t rows_of(uint64_t n) { return n * (n + 1); }
    uint16_t tail() const { return uint16_t(kBlockBase + c_.blocks * kPerBlock); }
    // The longest grid side, in patches, the image size allows.
    size_t max_side() const { return c_.image_size / c_.patch; }
    static backend::Slice at(backend::Slice s, size_t floats) { return {s.buffer, s.offset + floats}; }

    Config c_;
};

inline std::shared_ptr<const VisionArchitecture> open(const gguf::GGUFModel& m) { return std::make_shared<Module>(read_config(m)); }

}  // namespace infer::pixtral_vision
