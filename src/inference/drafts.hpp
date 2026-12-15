#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "inference/load.hpp"
#include "inference/spec.hpp"

namespace infer::spec {

// What a command drafts with (docs/src/inference-drafts.md): the proposer, none for off, the file's embedded drafter, a drafter file beside the model, and the most drafts a verify feeds after the last pick.
struct Drafts {
    std::unique_ptr<Proposer> proposer;
    bool embedded = false;
    std::string file;   // a drafter file beside the model
    bool lookup_first = false;   // lookup stands ahead of the model drafter, which drafts where the reply's own history does not
    std::vector<std::string> sources;   // the sources as given, off as none
    size_t draft_max = 3;
    std::unique_ptr<LoadedModel> beside;   // a draft model the file was, loaded as a model of its own

    // The rows of a verify a mark must save, none without a proposer.
    size_t mark_rows() const { return proposer || embedded || !file.empty() ? verify_rows(draft_max) : 0; }
    // The logits rows a pass of the one sequence keeps: a verify's, or the one row a step reads.
    size_t logit_rows() const { return std::max<size_t>(1, mark_rows()); }
    // The load of one sequence that drafts so: a verify's logits rows and its mark, and the embedded drafter or the drafter file, beside argmax draws.
    LoadShape shape() const {
        LoadShape s;
        s.logit_rows = logit_rows();
        s.mark_rows = mark_rows();
        s.drafter = embedded;
        s.drafter_file = file;
        s.argmax_passes = true;
        return s;
    }

    // The proposer over what the model was loaded with: its embedded drafter or the MTP blocks the drafter file held, or the draft model the file was, which `open` opens beside the model for the shape given.
    // A `server` takes no draft model, which drafts on its own history.
    void attach(const LoadedModel& loaded, bool server, const std::function<std::unique_ptr<LoadedModel>(const LoadShape&)>& open = {}) {
        if (loaded.drafter == DrafterKind::mtp || loaded.drafter == DrafterKind::joined) embedded = true;
        if (embedded) {
            proposer = std::make_unique<Embedded>(*loaded.model, lookup_first);
            return;
        }
        if (loaded.drafter != DrafterKind::model) return;
        if (server)
            throw std::runtime_error("serve: " + file + " is a draft model, which drafts in generate and chat; the server drafts with lookup, embedded, or MTP blocks in a file beside the model");
        // A draft model that keeps a recurrent state keeps one where its drafts begin, so each draft goes back there (DraftModel); it shares the model's devices, so the two take turns on one queue a device.
        LoadShape shape;
        shape.logit_rows = kVerifyRows;
        shape.checkpoints = 1;
        beside = open(shape);
        proposer = std::make_unique<DraftModel>(*beside->model, loaded.tok ? loaded.tok->eos_id : -1, lookup_first);
    }

    // A request's drafting over the history it continues, or nothing without a proposer.
    std::unique_ptr<Drafting> drafting(const std::vector<uint32_t>& history) const {
        if (!proposer) return nullptr;
        auto d = std::make_unique<Drafting>();
        d->proposer = proposer.get();
        d->draft_max = draft_max;
        d->history = history;
        return d;
    }
};

} // namespace infer::spec
