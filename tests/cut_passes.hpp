#pragma once
// A pass a tensor group cuts in two parts (Model::cut_row) against the same pass recorded whole, for the model tests of each architecture that runs on a group.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cpu/cpu_backend.hpp"
#include "model/runtime.hpp"

// Every byte of a sequence's history on the devices, its KV blocks and its state, through a whole copy to host memory.
inline std::vector<uint8_t> history_bytes(infer::Model& model, infer::Sequence& seq) {
    infer::HostHistory host;
    model.save_host(seq, seq.length(), host, std::numeric_limits<size_t>::max());
    model.wait_host(host);
    const size_t slab = (size_t)64 << 20;
    std::vector<uint8_t> out;
    for (const auto& ranges : {model.host_ranges(host, 0, seq.length()), model.host_state_ranges(host)})
        for (const infer::HostRange& r : ranges)
            for (size_t at = r.offset; at < r.offset + r.bytes; ++at) out.push_back(((const uint8_t*)host.slabs[r.device][at / slab]->host_ptr())[at % slab]);
    model.release_host(host);
    return out;
}

// How a BesideCpu group takes the sum with the next entry norm (Collective::sum_norm): from `from` rows, every second fused request refused where `refuse_odd` is set.
// A fused sum fills each member's residual with NaN until the next sum_norm puts it back, so a read of the residual before the gather shows in the logits.
struct Striping {
    size_t from = std::numeric_limits<size_t>::max();
    bool refuse_odd = false;
    size_t asked = 0, norms = 0, gathers = 0, refused = 0;
    std::vector<std::vector<float>> held;
    std::vector<backend::Slice> where;
};

// A CPU backend whose collectives say a lane sum of fewer than `below` floats copies beside the work, so a group of them cuts its prompt passes as a device group does, counting the lane sums the cut parts send.
struct BesideCpu : backend::CpuBackend {
    std::shared_ptr<size_t> sends = std::make_shared<size_t>(0);
    std::shared_ptr<size_t> below = std::make_shared<size_t>(std::numeric_limits<size_t>::max());
    std::shared_ptr<Striping> striping = std::make_shared<Striping>();

    std::unique_ptr<backend::Collective> join(const std::vector<backend::Backend*>& members, size_t rows, size_t width, bool conv_reads = false) override {
        struct Beside final : backend::Collective {
            std::unique_ptr<backend::Collective> inner;
            std::shared_ptr<size_t> sends, below;
            std::shared_ptr<Striping> striping;
            std::vector<backend::Backend*> members;
            // The whole rows on the CPU, the residual then poisoned as a device member's holds only its stripe.
            bool sum_norm(const std::vector<backend::Slice>& residual, size_t rows, size_t width, const backend::EntryNorm& e) override {
                Striping& s = *striping;
                if (rows < s.from) return false;
                if (!e.gather && s.refuse_odd && ++s.asked % 2 == 0) {
                    ++s.refused;
                    return false;
                }
                for (size_t m = 0; m < s.held.size(); ++m) members[m]->write(*s.where[m].buffer, s.where[m].offset * sizeof(float), s.held[m].data(), s.held[m].size() * sizeof(float));
                s.held.clear();
                s.where.clear();
                inner->sum_into(residual, rows, width);
                if (e.gather) {
                    ++s.gathers;
                    return true;
                }
                ++s.norms;
                const size_t n = rows * width;
                const std::vector<float> nan(n, std::numeric_limits<float>::quiet_NaN());
                for (size_t m = 0; m < members.size(); ++m) {
                    members[m]->rms_norm_rows(e.dst[m], residual[m], e.w[m], rows, width, width, e.eps, e.runs);
                    s.held.emplace_back(n);
                    s.where.push_back(residual[m]);
                    members[m]->read(*residual[m].buffer, residual[m].offset * sizeof(float), s.held.back().data(), n * sizeof(float));
                    members[m]->write(*residual[m].buffer, residual[m].offset * sizeof(float), nan.data(), n * sizeof(float));
                }
                return true;
            }
            backend::Slice partial(size_t member) override { return inner->partial(member); }
            void sum_into(const std::vector<backend::Slice>& residual, size_t rows, size_t width) override { inner->sum_into(residual, rows, width); }
            void sum_in_place(size_t rows, size_t width, const backend::MixShape* next) override { inner->sum_in_place(rows, width, next); }
            void send(size_t lane, size_t base, size_t rows, size_t width, const std::vector<backend::Slice>* residual) override {
                ++*sends;
                inner->send(lane, base, rows, width, residual);
            }
            void finish(size_t lane, size_t base, size_t rows, size_t width) override { inner->finish(lane, base, rows, width); }
            bool copies_beside(size_t floats) const override { return floats < *below; }
        };
        auto result = std::make_unique<Beside>();
        result->inner = CpuBackend::join(members, rows, width, conv_reads);
        result->sends = sends;
        result->below = below;
        result->striping = striping;
        result->members = members;
        return result;
    }
};

// A pass a group model cuts, ending at token `end` from no history and after 37, against the same rows beside a one-token entry of another sequence: logits, KV and state bytes and the decode after.
// Where `below` is BesideCpu's bound the second arm records whole and two sequences are cut inside the second entry and at their boundary, else both arms cut; given `sends`, each cut arm must send and each whole arm not.
inline void check_cut_passes(infer::Model& model, const std::shared_ptr<size_t>& below = {}, const std::shared_ptr<size_t>& sends = {}, size_t first = 128, size_t end = 256) {
    // A state model needs two state slots, and a routed one shapes whose smaller part exceeds Model::kRoutedWholeRows, so that they cut.
    const size_t bound = below ? *below : 0;
    const auto whole = [&](bool on) {
        if (below) *below = on ? 0 : bound;
    };
    const auto counted = [&](infer::ExecContext& x, const infer::BatchEntry* e, size_t entries, bool cut, const std::string& shape) {
        const size_t before = sends ? *sends : 0;
        model.forward(x, e, entries);
        if (sends && below && (*sends > before) != cut) throw std::runtime_error(std::string(cut ? "a pass that should be cut was recorded whole" : "a pass recorded whole sent a cut part's sums") + shape);
    };
    const size_t V = model.n_vocab();
    std::vector<uint32_t> ids(std::max(2 * first + 128, end + 1));
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t((i * 2654435761u >> 7) % V);
    for (size_t history : {size_t(0), size_t(37)}) {
        const size_t n = end - history;
        const std::string after = " after a history of " + std::to_string(history);
        std::vector<float> logits(n * V), decode(V);
        std::vector<uint8_t> bytes;
        for (bool cut : {true, false}) {
            infer::Sequence a = model.make_sequence(), other = model.make_sequence();
            infer::ExecContext x;
            if (history) {
                const infer::BatchEntry h{&a, ids.data(), history, false};
                model.forward(x, &h, 1);
            }
            const uint32_t lone = ids[299];
            infer::BatchEntry e[2] = {{&a, ids.data() + history, n, true}, {&other, &lone, 1, false}};
            e[0].every_logits = true;
            e[0].keep = model.keeps_state();
            whole(!cut);
            counted(x, e, cut ? 1 : 2, cut, after);
            whole(false);
            for (size_t r = 0; r < n; ++r) {
                if (cut) std::memcpy(logits.data() + r * V, x.logits(r), V * sizeof(float));
                else if (std::memcmp(logits.data() + r * V, x.logits(r), V * sizeof(float))) throw std::runtime_error("a pass cut in two parts gives another logits row " + std::to_string(r) + after);
            }
            if (cut) bytes = history_bytes(model, a);
            else if (bytes != history_bytes(model, a)) throw std::runtime_error("a pass cut in two parts leaves other KV or state bytes" + after);
            const uint32_t next = ids[history + n];
            const infer::BatchEntry d{&a, &next, 1, true};
            model.forward(x, &d, 1);
            if (cut) std::memcpy(decode.data(), x.logits(0), V * sizeof(float));
            else if (std::memcmp(decode.data(), x.logits(0), V * sizeof(float))) throw std::runtime_error("the decode after a pass cut in two parts differs" + after);
            model.reset(a);
            model.reset(other);
        }
    }
    if (!below) return;
    // Both sequences end on whole KV blocks, since the host copy that compares the bytes takes whole blocks, and the pass's cut falls 64 rows into the second or at their boundary.
    // A model whose state rings outgrow 128 rows passes a `first` that fills them, the second sequence as long or 128 rows longer, since a slot is never cleared and the bytes compare all of it.
    for (const size_t second : {first + 128, first}) {
        const size_t rows = first + second;
        const std::string shape = " of two sequences of " + std::to_string(first) + " and " + std::to_string(second) + " rows";
        std::vector<float> logits(rows * V);
        std::vector<uint8_t> bytes[2];
        for (bool cut : {true, false}) {
            infer::Sequence a = model.make_sequence(), b = model.make_sequence();
            infer::ExecContext x;
            infer::BatchEntry e[2] = {{&a, ids.data(), first, true}, {&b, ids.data() + first, second, true}};
            for (infer::BatchEntry& entry : e) {
                entry.every_logits = true;
                entry.keep = model.keeps_state();
            }
            whole(!cut);
            counted(x, e, 2, cut, shape);
            whole(false);
            for (size_t r = 0; r < rows; ++r) {
                if (cut) std::memcpy(logits.data() + r * V, x.logits(r), V * sizeof(float));
                else if (std::memcmp(logits.data() + r * V, x.logits(r), V * sizeof(float))) throw std::runtime_error("a pass cut in two parts gives another logits row " + std::to_string(r) + shape);
            }
            infer::Sequence* seqs[2] = {&a, &b};
            for (size_t k = 0; k < 2; ++k) {
                if (cut) bytes[k] = history_bytes(model, *seqs[k]);
                else if (bytes[k] != history_bytes(model, *seqs[k])) throw std::runtime_error("a pass cut in two parts leaves other KV or state bytes" + shape);
            }
            model.reset(a);
            model.reset(b);
        }
    }
}

// A fork's first pass cut inside its entry, its first part reading the source's checkpoint and its second the fork's own state, against the pass whole: logits, both histories' KV and state bytes, the decode after.
// The caller may pick `history` and `rows` so a window ring wraps in the pass; `below` and `sends` are BesideCpu's, and the cut arm must send while the whole arm and the source's pass send nothing.
inline void check_cut_fork(infer::Model& model, const std::shared_ptr<size_t>& below, const std::shared_ptr<size_t>& sends, size_t history, size_t rows) {
    const size_t bound = *below, V = model.n_vocab();
    std::vector<uint32_t> ids(history + rows + 1);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t((i * 2654435761u >> 7) % V);
    const std::string shape = " on a fork of " + std::to_string(history) + " tokens and a pass of " + std::to_string(rows) + " rows";
    std::vector<float> logits(rows * V), decode(V);
    std::vector<uint8_t> bytes, source;
    for (bool cut : {true, false}) {
        infer::Sequence a = model.make_sequence();
        infer::ExecContext x;
        *below = 0;
        infer::BatchEntry h{&a, ids.data(), history, false};
        h.keep = model.keeps_state();
        model.forward(x, &h, 1);
        infer::Sequence b = model.fork(a, history);
        *below = cut ? bound : 0;
        *sends = 0;
        infer::BatchEntry e{&b, ids.data() + history, rows, true};
        e.every_logits = true;
        e.keep = h.keep;
        model.forward(x, &e, 1);
        *below = bound;
        if ((*sends > 0) != cut) throw std::runtime_error(std::string(cut ? "a pass that should be cut was recorded whole" : "a pass recorded whole sent a cut part's sums") + shape);
        for (size_t r = 0; r < rows; ++r) {
            if (cut) std::memcpy(logits.data() + r * V, x.logits(r), V * sizeof(float));
            else if (std::memcmp(logits.data() + r * V, x.logits(r), V * sizeof(float))) throw std::runtime_error("a pass cut in two parts gives another logits row " + std::to_string(r) + shape);
        }
        if (cut) {
            bytes = history_bytes(model, b);
            source = history_bytes(model, a);
        } else if (bytes != history_bytes(model, b) || source != history_bytes(model, a)) {
            throw std::runtime_error("a pass cut in two parts leaves other KV or state bytes in the fork or its source" + shape);
        }
        const infer::BatchEntry d{&b, &ids[history + rows], 1, true};
        model.forward(x, &d, 1);
        if (cut) std::memcpy(decode.data(), x.logits(0), V * sizeof(float));
        else if (std::memcmp(decode.data(), x.logits(0), V * sizeof(float))) throw std::runtime_error("the decode after a pass cut in two parts differs" + shape);
        model.reset(b);
        model.reset(a);
    }
}

// A prompt read in one pass that keeps its state after two of its rows (BatchEntry::keep_rows, bound_rows), against a pass ended at each, at `ubatch` and at one whose parts of a held pass end beside the kept rows.
// Compared are the last logits, both kept histories' KV and state bytes, the decode after and the end read again from each; `before` reads a history first; the first kept row fills a ring of two blocks, whose unwritten rows are any.
inline void check_kept_inside(infer::Model& model, int ubatch = 512, const std::function<size_t(infer::Sequence&)>& before = {}) {
    const size_t bt = model.kv_block_tokens(), V = model.n_vocab(), at = 2 * bt, n = 3 * bt + bt / 2;
    std::vector<uint32_t> ids(n + 1);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t((i * 2654435761u >> 7) % V);
    if (!model.keeps_inside()) throw std::runtime_error("a model of one device a stage takes no kept state inside a pass");
    std::vector<uint8_t> want;
    for (int arm = 0; arm < 4; ++arm) {
        const bool once = arm % 2;
        model.set_ubatch(arm < 2 ? ubatch : int(bt / 2 + 3));
        infer::Sequence s = model.make_sequence(), at_bound = model.make_sequence();
        const size_t from = before ? before(s) : 0;
        infer::ExecContext x;
        std::vector<uint8_t> got;
        const auto add = [&](const void* from, size_t bytes) { got.insert(got.end(), (const uint8_t*)from, (const uint8_t*)from + bytes); };
        const auto pass = [&](infer::Sequence& q, size_t first, size_t to, size_t keep, size_t bound) {
            infer::BatchEntry e{&q, ids.data() + first, to - first, to >= n};
            e.extent = to > n ? 1 : n;
            e.keep = keep > 0;
            e.keep_rows = keep;
            e.bound_rows = bound;
            model.forward(x, &e, 1);
            if (to >= n) add(x.logits(0), V * sizeof(float));
        };
        if (once) {
            pass(s, from, n, 3 * bt - from, at - from);
            if (model.boundary(s) != std::optional<size_t>(at)) throw std::runtime_error("a pass kept no second state at its row");
            at_bound = model.fork(s, at);
            model.drop_boundary(s);
        } else {
            pass(s, from, at, at - from, 0);
            at_bound = model.fork(s, at);
            pass(s, at, 3 * bt, 3 * bt - at, 0);
            pass(s, 3 * bt, n, 0, 0);
        }
        if (model.checkpoint(s) != std::optional<size_t>(3 * bt)) throw std::runtime_error("a pass kept no state at its row");
        infer::Sequence at_keep = model.fork(s, 3 * bt);
        for (infer::Sequence* q : {&at_bound, &at_keep}) {
            const std::vector<uint8_t> bytes = history_bytes(model, *q);
            add(bytes.data(), bytes.size());
        }
        pass(s, n, n + 1, 0, 0);
        model.reset(s);
        pass(at_keep, 3 * bt, n, 0, 0);
        model.reset(at_keep);
        pass(at_bound, at, n, 0, 0);
        model.reset(at_bound);
        if (!once) want = got;
        else if (want != got) throw std::runtime_error("a prompt that keeps its states inside one pass differs from passes ended at them, at ubatch " + std::to_string(arm < 2 ? ubatch : int(bt / 2 + 3)));
    }
    model.set_ubatch(ubatch);
}

// Sums fused with the next entry norm (Striping): a whole pass of `rows` rows gives the bits without them, fusing `fused` sums and gathering once, also with every second request refused, and a cut 256-row pass fuses none.
// The pass follows 256 - `rows` tokens recorded the same way, so the history ends on whole KV blocks; every arm checks the pass's logits, KV and state bytes and the decode after.
inline void check_striped_passes(infer::Model& model, BesideCpu& first, size_t rows, size_t fused) {
    Striping& st = *first.striping;
    const size_t V = model.n_vocab(), bound = *first.below, history = 256 - rows;
    std::vector<uint32_t> ids(257);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t((i * 2654435761u >> 9) % V);
    std::vector<float> logits(rows * V), decode(V);
    std::vector<uint8_t> bytes;
    for (int arm : {0, 1, 2}) {
        const std::string what = arm == 0 ? "" : arm == 1 ? " with the sums fused with the entry norms" : " with every second fused sum refused";
        *first.below = 0;
        st = Striping{};
        st.from = arm ? 1 : std::numeric_limits<size_t>::max();
        st.refuse_odd = arm == 2;
        infer::Sequence a = model.make_sequence();
        infer::ExecContext x;
        if (history) {
            const infer::BatchEntry h{&a, ids.data(), history, false};
            model.forward(x, &h, 1);
            st.norms = st.gathers = st.refused = st.asked = 0;
        }
        infer::BatchEntry e{&a, ids.data() + history, rows, true};
        e.every_logits = true;
        e.keep = model.keeps_state();
        model.forward(x, &e, 1);
        if (arm == 1 && (st.norms != fused || st.gathers != 1))
            throw std::runtime_error("a pass of " + std::to_string(rows) + " rows fused " + std::to_string(st.norms) + " sums and gathered " + std::to_string(st.gathers) + " times, not " + std::to_string(fused) + " and once");
        if (arm == 2 && (!st.refused || !st.norms || st.gathers < 2)) throw std::runtime_error("a pass with refused fused sums did not fuse, refuse and gather again");
        if (!st.held.empty()) throw std::runtime_error("a pass left its residuals striped" + what);
        for (size_t r = 0; r < rows; ++r) {
            if (!arm) std::memcpy(logits.data() + r * V, x.logits(r), V * sizeof(float));
            else if (std::memcmp(logits.data() + r * V, x.logits(r), V * sizeof(float))) throw std::runtime_error("logits row " + std::to_string(r) + " differs" + what);
        }
        if (!arm) bytes = history_bytes(model, a);
        else if (bytes != history_bytes(model, a)) throw std::runtime_error("other KV or state bytes" + what);
        const infer::BatchEntry d{&a, &ids[256], 1, true};
        model.forward(x, &d, 1);
        if (!arm) std::memcpy(decode.data(), x.logits(0), V * sizeof(float));
        else if (std::memcmp(decode.data(), x.logits(0), V * sizeof(float))) throw std::runtime_error("the decode after a pass differs" + what);
        model.reset(a);
    }
    // A cut pass sends its parts' sums and fuses none.
    *first.below = std::numeric_limits<size_t>::max();
    *first.sends = 0;
    st = Striping{};
    st.from = 1;
    {
        infer::Sequence a = model.make_sequence();
        infer::ExecContext x;
        infer::BatchEntry e{&a, ids.data(), 256, true};
        model.forward(x, &e, 1);
        if (!*first.sends || st.norms || st.gathers) throw std::runtime_error("a pass of 256 rows was not cut, or a cut pass fused its sums with the entry norms");
        model.reset(a);
    }
    st = Striping{};
    *first.below = bound;
}
