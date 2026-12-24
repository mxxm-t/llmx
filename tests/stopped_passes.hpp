#pragma once

#include "model/runtime.hpp"

#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

// The rows of `ids` from `at` on read in one pass whose first stage is recorded a layer a call: whole, then stopped before each of its layers in turn, undone and read again to the same logits (Model::Between::stop).
// A stop asked after the last layer finds a whole pass, which counts; the rows before `at` come from a pass that kept its state there, and `give` gives a sequence the images it lacks.
inline void stopped_between_layers(infer::Model& m, const std::vector<uint32_t>& ids, size_t at, const std::string& what, const std::function<void(infer::Sequence&)>& give = {}) {
    const auto require = [&](bool ok, const std::string& why) {
        if (!ok) throw std::runtime_error(what + ": " + why);
    };
    const size_t V = m.n_vocab(), n = ids.size() - at;
    infer::ExecContext ctx, before;
    m.reserve_passes(ctx, 1, n, 1);
    // One pass, its first stage asked to stop before layer `stop`; whether it stopped, else its logits in `out`.
    size_t calls = 0;
    std::vector<float> out(V);
    const auto read = [&](infer::Sequence& s, size_t stop) {
        if (give) give(s);
        infer::BatchEntry e{&s, ids.data() + at, n, true};
        e.extent = ids.size();
        m.begin_pass(ctx, 0, &e, 1, 0);
        require(m.undoes_whole(ctx, 0), "the pass would lose rows read before it");
        size_t asked = 0;
        infer::Model::Between between{[] { return false; }, [] { return SIZE_MAX; }, [] {}, 0.5};
        between.stop = [&] { return asked++ == stop; };
        m.prepare_pass_stage(ctx, 0, 0);
        try {
            while (!m.record_pass_stage(ctx, 0, 0, 1, &between)) {}
        } catch (const infer::Model::PassStopped&) {
            require(m.abort_pass(ctx, 0).empty() && !s.in_flight() && s.length() == at, "the stopped pass left its history at " + std::to_string(s.length()) + " rows");
            return true;
        }
        calls = asked;
        m.commit_pass_stage(ctx, 0);
        for (size_t stage = 1; stage < m.stage_count(); ++stage) m.run_pass_stage(ctx, 0, stage);
        std::memcpy(out.data(), m.pass_logits(ctx, 0, 0), V * sizeof(float));
        m.end_pass(ctx, 0);
        return false;
    };
    const auto begun = [&] {
        infer::Sequence s = m.make_sequence();
        if (at) {
            infer::BatchEntry head{&s, ids.data(), at, false};
            head.keep = true, head.extent = ids.size();
            m.forward(before, &head, 1);
        }
        return s;
    };
    infer::Sequence whole = begun();
    require(!read(whole, SIZE_MAX), "a pass stopped unasked");
    m.reset(whole);
    const std::vector<float> want = out;
    const size_t layers = calls;
    require(layers == m.stage_layers(0) && layers > 1, "its first stage took " + std::to_string(layers) + " calls");
    for (size_t stop = 0; stop <= layers; ++stop) {
        infer::Sequence s = begun();
        require(read(s, stop) == (stop < layers), "asked to stop before layer " + std::to_string(stop) + " of " + std::to_string(layers) + ", it did otherwise");
        if (stop < layers) read(s, SIZE_MAX);
        require(s.length() == ids.size() && !std::memcmp(out.data(), want.data(), V * sizeof(float)), "read again after a stop before layer " + std::to_string(stop) + " it gives other logits");
        m.reset(s);
    }
}
