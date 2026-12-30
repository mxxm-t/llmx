#pragma once
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "quant/types.hpp"
#include "backends/backend.hpp"
#include "model/weights.hpp"
#include "model/architecture.hpp"

// How a model splits over a tensor group (docs/TENSOR-SPLIT.md, section 4.2): each member's spans of a role's rows or columns from its declaration (Role::shard), the checks a width must pass, the bytes a member holds and its heads.
// It is the one owner of these, whatever the backend.

namespace infer::shard {

// A run of a role's axis, in rows or columns.
struct Span {
    uint64_t begin = 0, count = 0;
};

// A run of a tensor's bytes a member holds: `bytes` from offset `from` in the tensor, at offset `to` in the member's packed copy.
// A `zero` run is `bytes` of zeros at `to`, a covered row that is another member's.
struct Run {
    size_t from = 0, bytes = 0, to = 0;
    bool zero = false;
};

// A member's part of one tile of a section: the rows or columns it owns, and the run it holds, which covers them (ShardSection::align).
struct Part {
    Span own, cover;
};

// The length of a role's axis: its rows, an expert stack's over every expert, or its columns, a vector's elements.
inline uint64_t extent(const Role& role) { return role.shard.axis == Axis::columns ? role.in : role.out * (role.experts ? role.experts : 1); }

// The units of `section` member `member` of `width` takes, the first and the count, or nothing where the width neither divides the units nor, where the section allows it, is a multiple of them or leaves every member one.
inline std::optional<Span> take(const ShardSection& section, size_t width, size_t member) {
    if (section.units % width == 0) {
        const uint64_t count = section.units / width;
        return Span{member * count, count};
    }
    if (section.replicate && section.units && width % section.units == 0) return Span{member / (width / section.units), 1};
    if (section.uneven && section.units > width) {
        const uint64_t base = section.units / width, extra = section.units % width;
        return Span{member * base + std::min<uint64_t>(member, extra), base + (member < extra ? 1 : 0)};
    }
    return std::nullopt;
}

// The refusal of a width that does not split a section of `role`.
inline std::runtime_error indivisible(const Role& role, const ShardSection& section, size_t width) {
    const std::string at = "inference: a tensor width of " + std::to_string(width);
    if (section.uneven) return std::runtime_error(at + " is more than the " + std::to_string(section.units) + " " + section.what + " of " + role.name);
    return std::runtime_error(at + " does not divide the " + std::to_string(section.units) + " " + section.what + " of " + role.name +
                              (section.replicate ? ", nor is a multiple of them" : ""));
}

// Member `member`'s parts of `role` at `width`, one a tile of each section in order along the axis: what it owns and the run it holds, the two the same but under an alignment, where the run is widened to whole runs of `align` inside its tile.
// A declaration whose sections do not cover the axis is the architecture's error; a width that does not split a section is refused by name.
inline std::vector<Part> parts(const Role& role, size_t width, size_t member) {
    if (!width || member >= width) throw std::logic_error("shard: member " + std::to_string(member) + " of a group of " + std::to_string(width));
    if (role.shard.axis == Axis::none || width == 1) return {Part{Span{0, extent(role)}, Span{0, extent(role)}}};
    std::vector<Part> out;
    uint64_t at = 0;
    for (const ShardSection& s : role.shard.sections) {
        const std::optional<Span> units = take(s, width, member);
        if (!units) throw indivisible(role, s, width);
        const uint64_t tile = s.units * s.unit, lo = units->begin * s.unit, hi = lo + units->count * s.unit, a = s.align ? s.align : 1;
        const uint64_t from = lo / a * a, to = std::min(tile, (hi + a - 1) / a * a);
        for (uint64_t t = 0; t < s.tiles; ++t) out.push_back(Part{Span{at + t * tile + lo, hi - lo}, Span{at + t * tile + from, to - from}});
        at += s.tiles * tile;
    }
    if (at != extent(role)) throw std::logic_error("shard: the sections of " + role.name + " cover " + std::to_string(at) + " of its " + std::to_string(extent(role)));
    return out;
}

// Member `member`'s spans of `role` at `width`, the runs of the axis it holds, in order with adjacent spans joined: the whole axis at width 1 or for a role whose axis is none.
inline std::vector<Span> spans(const Role& role, size_t width, size_t member) {
    std::vector<Span> out;
    for (const Part& p : parts(role, width, member)) {
        if (!out.empty() && out.back().begin + out.back().count == p.cover.begin) out.back().count += p.cover.count;
        else out.push_back(p.cover);
    }
    return out;
}

// Whether a model of `plan` over `views` splits at `width`: each role's tensor by its declaration, every section by its units, and on the column axis every member's span on whole blocks of its storage type, refused by name otherwise.
// A state layer's saved row the width does not divide, an embedded drafter's block as a layer's, and a drafter that runs on no group (ModelPlan::draft_groups) are refused likewise.
inline void check_plan(const ModelPlan& plan, const std::vector<TensorView>& views, size_t width) {
    if (!width) throw std::logic_error("shard: a group of no members");
    if (width == 1) return;
    // A group's members each run their shards of the layers' split roles, so layers that split none have nothing for a group to share.
    bool split = false;
    for (const LayerPlan& layer : plan.layers)
        for (const Role& role : layer.roles) split = split || role.shard.axis != Axis::none;
    if (!split) throw std::runtime_error("inference: a tensor width of " + std::to_string(width) + " needs layers that split a role over the group, and this model's split none");
    // A part that splits no role is summed by nobody (part_split), so a layer whose part joins its rows after the sum, or whose feed-forward part multiplies by a matrix, would lose them.
    for (size_t l = 0; l < plan.layers.size(); ++l) {
        const LayerPlan& layer = plan.layers[l];
        for (const infer::Part part : {infer::Part::mixer, infer::Part::ffn}) {
            const bool writes = std::any_of(layer.roles.begin(), layer.roles.end(), [&](const Role& r) {
                return r.part == part && (layer.partial(part) || (part == infer::Part::ffn && r.tensor && (r.kind == RoleKind::matrix || r.kind == RoleKind::experts)));
            });
            if (writes && !part_split(layer, part))
                throw std::runtime_error("inference: a tensor width of " + std::to_string(width) + " needs layer " + std::to_string(l) + " to split a role of its " + (part == infer::Part::mixer ? "mixer" : "feed-forward part"));
        }
    }
    if (plan.drafter && !plan.draft_groups) throw std::runtime_error("inference: a tensor width of " + std::to_string(width) + " does not run this model's drafter");
    auto each = [&](const std::vector<Role>& roles) {
        for (const Role& role : roles) {
            if (!role.tensor || role.shard.axis == Axis::none) continue;
            const quant::StorageType* type = quant::storage_type(views[*role.tensor].type);
            if (!type) throw std::runtime_error("quant: unsupported tensor type " + std::to_string(views[*role.tensor].type));
            for (size_t m = 0; m < width; ++m)
                for (const Span& s : spans(role, width, m))
                    if (role.shard.axis == Axis::columns && (s.begin % type->block_size || s.count % type->block_size))
                        throw std::runtime_error("inference: a tensor width of " + std::to_string(width) + " splits " + role.name + " off whole " + type->name + " blocks");
        }
    };
    each(plan.pass);
    for (size_t l = 0; l < plan.layers.size(); ++l) {
        each(plan.layers[l].roles);
        // Saved rows follow their producer: sharded inputs shrink, replicated inputs stay whole (saved).
        for (const Saved& v : plan.layers[l].saved)
            if (!v.replicated && v.width % width)
                throw std::runtime_error("inference: a tensor width of " + std::to_string(width) + " does not divide the " + std::to_string(v.width) +
                                         " floats layer " + std::to_string(l) + " saves a row for a mark");
    }
    if (plan.drafter) each(plan.drafter->roles);
    // A drafter that sums nothing runs whole on every member, its KV layers at their whole shape; one whose layers split, sum and have a KV shape of their own has no group parts yet.
    if (plan.drafter && plan.draft_kv.heads && plan.draft_sums && !drafts_whole(plan))
        throw std::runtime_error("inference: a tensor width of " + std::to_string(width) + " needs the drafter's tensor group parts, and this drafter's KV layers have a shape of their own (docs/SPECULATIVE.md, section 11)");
}

// A member's copy of a role's tensor, described without listing a run a row (docs/src/model-shard.md): the row axis's parts or the column axis's spans of a row.
struct Held {
    Axis axis = Axis::none;
    size_t bytes = 0;          // the packed copy's size
    size_t row = 0;            // a tensor row's bytes
    size_t packed_row = 0;     // column axis: the bytes a row packs
    size_t rows = 0;           // column axis: the tensor's rows
    std::vector<Part> parts;   // row axis, in rows
    std::vector<Run> columns;  // column axis: a row's spans as runs within one row
};

// Member `member` of `width`'s copy of `role`'s tensor `t`.
// A role over a run of rows (Role::first_row) holds its run's rows, and its member's share of them, as a row shard does.
inline Held held(const Role& role, const TensorView& t, size_t width, size_t member) {
    Held h;
    if (role.tensor_rows && role.shard.axis == Axis::columns) throw std::logic_error("shard: a run of rows split by columns " + role.name);
    if (!role.tensor_rows && (role.shard.axis == Axis::none || width == 1)) {
        h.bytes = t.bytes;
        return h;
    }
    h.axis = role.tensor_rows ? Axis::rows : role.shard.axis;
    const size_t nin = t.shape.empty() ? 0 : size_t(t.shape[0]);
    h.row = quant::row_bytes(t.type, nin);
    if (h.axis == Axis::rows) {
        h.parts = parts(role, width, member);
        // A part's rows count the run's `out` rows of each expert one after another; in the tensor expert e's run starts at row e * tensor_rows + first_row.
        const auto at = [&](uint64_t r) { return role.tensor_rows ? r / role.out * role.tensor_rows + role.first_row + r % role.out : r; };
        for (Part& p : h.parts) {
            if (role.tensor_rows && (p.cover.begin % role.out + p.cover.count > role.out || p.own.begin % role.out + p.own.count > role.out))
                throw std::logic_error("shard: a part of " + role.name + " crosses an expert's run");
            p.own.begin = at(p.own.begin);
            p.cover.begin = at(p.cover.begin);
        }
        for (const Part& p : h.parts) h.bytes = backend::size_add(h.bytes, backend::size_mul(size_t(p.cover.count), h.row));
        return h;
    }
    for (const Span& s : spans(role, width, member)) {
        const size_t n = quant::row_bytes(t.type, size_t(s.count));
        h.columns.push_back(Run{quant::row_bytes(t.type, size_t(s.begin)), n, h.packed_row});
        h.packed_row = backend::size_add(h.packed_row, n);
    }
    h.rows = h.row ? t.bytes / h.row : 0;
    h.bytes = backend::size_mul(h.rows, h.packed_row);
    return h;
}

// The file runs of `h` that meet the tensor's bytes [lo, hi), cut to that range, in the tensor's order and joined where they follow one another in the tensor and in the copy: f(Run) for each.
template <class F>
inline void file_runs(const Held& h, size_t lo, size_t hi, F f) {
    Run open{0, 0, 0, false};
    auto add = [&](size_t from, size_t bytes, size_t to) {
        const size_t a = std::max(from, lo), b = std::min(from + bytes, hi);
        if (a >= b) return;
        if (open.bytes && open.from + open.bytes == a && open.to + open.bytes == to + (a - from)) {
            open.bytes += b - a;
            return;
        }
        if (open.bytes) f(open);
        open = Run{a, b - a, to + (a - from), false};
    };
    if (h.axis == Axis::none) {
        add(0, h.bytes, 0);
    } else if (h.axis == Axis::rows) {
        size_t base = 0;
        for (const Part& p : h.parts) {
            add(size_t(p.own.begin) * h.row, size_t(p.own.count) * h.row, base + size_t(p.own.begin - p.cover.begin) * h.row);
            base += size_t(p.cover.count) * h.row;
        }
    } else if (h.row) {
        for (size_t r = lo / h.row; r < h.rows && r * h.row < hi; ++r)
            for (const Run& c : h.columns) add(r * h.row + c.from, c.bytes, r * h.packed_row + c.to);
    }
    if (open.bytes) f(open);
}

// The whole rows of a column shard of one span within the tensor's bytes [lo, hi): `rows` runs of `bytes`, `stride` apart from offset `from` in the tensor and one after another from `to` in the copy.
// No rows for any other shard, whose runs file_runs gives.
struct RowBlock {
    size_t from = 0, to = 0, bytes = 0, stride = 0, rows = 0;
};
inline RowBlock whole_rows(const Held& h, size_t lo, size_t hi) {
    if (h.axis != Axis::columns || h.columns.size() != 1 || !h.columns[0].bytes) return {};
    const size_t first = (lo + h.row - 1) / h.row, last = std::min(hi / h.row, h.rows);
    if (first >= last) return {};
    const Run& c = h.columns[0];
    return {first * h.row + c.from, first * h.packed_row + c.to, c.bytes, h.row, last - first};
}

// The zero runs of `h`, the rows it covers on the row axis and another member owns, at their places in the copy: f(Run) for each.
template <class F>
inline void zero_runs(const Held& h, F f) {
    if (h.axis != Axis::rows) return;
    size_t base = 0;
    for (const Part& p : h.parts) {
        const size_t before = size_t(p.own.begin - p.cover.begin) * h.row, after = size_t(p.cover.begin + p.cover.count - p.own.begin - p.own.count) * h.row;
        if (before) f(Run{0, before, base, true});
        if (after) f(Run{0, after, base + before + size_t(p.own.count) * h.row, true});
        base += size_t(p.cover.count) * h.row;
    }
}

// Whether two copies hold the same bytes of one tensor, so one buffer serves both.
inline bool same(const Held& a, const Held& b) {
    const auto span = [](const Span& x, const Span& y) { return x.begin == y.begin && x.count == y.count; };
    const auto part = [&](const Part& x, const Part& y) { return span(x.own, y.own) && span(x.cover, y.cover); };
    const auto run = [](const Run& x, const Run& y) { return x.from == y.from && x.bytes == y.bytes && x.to == y.to && x.zero == y.zero; };
    return a.axis == b.axis && a.bytes == b.bytes && a.row == b.row && a.packed_row == b.packed_row && a.rows == b.rows &&
           std::equal(a.parts.begin(), a.parts.end(), b.parts.begin(), b.parts.end(), part) &&
           std::equal(a.columns.begin(), a.columns.end(), b.columns.begin(), b.columns.end(), run);
}

// A member's packed copy of a tensor whose bytes are at `src`, into `dst`, which holds h.bytes.
inline void pack(const Held& h, const uint8_t* src, uint8_t* dst) {
    file_runs(h, 0, SIZE_MAX, [&](const Run& r) { std::memcpy(dst + r.to, src + r.from, r.bytes); });
    zero_runs(h, [&](const Run& r) { std::memset(dst + r.to, 0, r.bytes); });
}

// The part of an F8_E4M3 weight's scale grid (format/weight_scales.hpp) beside a member's copy `h` of the weight `t`, so the copy reads its grid at its own rows and inputs: the grid rows and 128-input columns over what it holds.
// Each held row run must start on a grid row and end on one or at its expert's last row, runs after it too, and a column run must be whole 128-input blocks, or the split is refused.
inline Held grid(const Held& h, const TensorView& t, unsigned shift) {
    const auto refuse = [&]() { return std::runtime_error("inference: F8_E4M3 tensor " + t.name + " is split off its scale grid's blocks"); };
    const uint64_t block = uint64_t(1) << shift, out = t.shape.size() >= 2 ? t.shape[1] : 1, per = ((out - 1) >> shift) + 1;
    const size_t cols = size_t(t.shape.at(0) / quant::F8_E4M3_SCALE_INPUTS), width = cols * sizeof(float);
    Held g;
    g.axis = h.axis;
    g.row = width;
    if (h.axis == Axis::rows) {
        for (size_t i = 0; i < h.parts.size(); ++i) {
            const Span c = h.parts[i].cover;
            const uint64_t first = c.begin, last = c.begin + c.count - 1;
            const bool whole = c.count % block == 0 || (i + 1 == h.parts.size() && (last + 1) % out == 0);
            if (!c.count || (first % out) % block || !whole || (first / out != last / out && out % block)) throw refuse();
            const uint64_t a = first / out * per + (first % out >> shift), b = last / out * per + (last % out >> shift);
            g.parts.push_back(Part{Span{a, b - a + 1}, Span{a, b - a + 1}});
            g.bytes = backend::size_add(g.bytes, backend::size_mul(size_t(b - a + 1), width));
        }
        return g;
    }
    for (const Run& r : h.columns) {
        if (r.from % quant::F8_E4M3_SCALE_INPUTS || r.bytes % quant::F8_E4M3_SCALE_INPUTS) throw refuse();
        g.columns.push_back(Run{r.from / quant::F8_E4M3_SCALE_INPUTS * sizeof(float), r.bytes / quant::F8_E4M3_SCALE_INPUTS * sizeof(float),
                                r.to / quant::F8_E4M3_SCALE_INPUTS * sizeof(float)});
    }
    g.packed_row = h.packed_row / quant::F8_E4M3_SCALE_INPUTS * sizeof(float);
    g.rows = size_t(h.rows / out * per);
    g.bytes = backend::size_mul(g.rows, g.packed_row);
    return g;
}

// The rows or columns of `role` member `member` of `width` holds along its axis, an expert stack's rows those of one expert.
inline uint64_t share(const Role& role, size_t width, size_t member) {
    uint64_t n = 0;
    for (const Span& s : spans(role, width, member)) n += s.count;
    return role.shard.axis == Axis::rows && role.experts ? n / role.experts : n;
}

// The shape of a member's copy of `role`'s tensor `t`, the fastest dimension first.
inline std::vector<uint64_t> shape(const Role& role, const TensorView& t, size_t width, size_t member) {
    std::vector<uint64_t> out = t.shape;
    if (role.tensor_rows && role.kind != RoleKind::experts && out.size() >= 2) out[1] = role.out;
    if (role.shard.axis == Axis::none || width == 1) return out;
    out.at(role.shard.axis == Axis::columns ? 0 : 1) = share(role, width, member);
    return out;
}

// The outputs a member of `width` computes of `role`'s matrix.
inline size_t outputs(const Role& role, size_t width, size_t member) {
    return size_t(width > 1 && role.shard.axis == Axis::rows ? share(role, width, member) : role.out);
}

// Adds the calls of more than three matrices that a plan's layers and drafter name to `widths`, at a member's outputs (backend::PassWidths::product_groups); a named matrix the layer has no role for is refused.
inline void take_groups(backend::PassWidths& widths, const ModelPlan& plan, size_t width, size_t member) {
    const auto take = [&](const LayerPlan& layer) {
        for (const std::vector<uint16_t>& ids : layer.product_groups) {
            backend::PassWidths::Group g;
            for (const Role& role : layer.roles)
                if (std::find(ids.begin(), ids.end(), role.id) != ids.end()) g.in = size_t(role.in), g.out.push_back(outputs(role, width, member));
            if (g.out.size() != ids.size()) throw std::runtime_error("placement: a layer names a product call with a matrix it has no role for");
            widths.take(std::move(g));
        }
    };
    for (const LayerPlan& layer : plan.layers) take(layer);
    if (plan.drafter) take(*plan.drafter);
}

// The KV heads a member of `width` keeps: its share, or one where KV heads are replicated over members.
inline size_t kv_heads(const ModelPlan& plan, size_t width) { return kv_share(plan.kv_heads, width); }

// The floats of a layer's pooled row a member of `width` keeps: its share of the row's KV heads, or the whole row where it names none.
inline size_t pool_width(const LayerPlan& layer, size_t width) {
    if (!layer.kv_pool_heads || width == 1) return layer.kv_pool_width;
    return layer.kv_pool_width / layer.kv_pool_heads * kv_share(layer.kv_pool_heads, width);
}

// The recurrent state a member of `width` keeps: its share of the K and V heads, each head as wide as on one device.
inline backend::StateShape state(const ModelPlan& plan, size_t width) {
    backend::StateShape s = plan.state;
    s.k_heads /= width;
    s.v_heads /= width;
    return s;
}

// The rows a state layer saves for a mark (LayerPlan::saved): replicated rows stay whole, and a member holds its share of every other row.
inline Saved saved(const Saved& v, size_t width) {
    if (v.replicated) return v;
    if (v.width % width) throw std::logic_error("shard: a saved row of " + std::to_string(v.width) + " floats over a group of " + std::to_string(width));
    return Saved{v.slot, v.width / width, v.plane};
}

// The floats a row of a state layer saves for a mark on a member of `width`.
inline size_t saved_floats(const LayerPlan& layer, size_t width) {
    size_t n = 0;
    for (const Saved& v : layer.saved) n = backend::size_add(n, saved(v, width).width);
    return n;
}

} // namespace infer::shard
