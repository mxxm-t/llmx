#pragma once
// The server's one image encode at a time (docs/VISION.md, section 10): its pieces queued on the first stage's thread and its rows once landed.
// It knows its owner only as a key; the cache says who begins, gives way and takes the rows (Cache::encode_piece).
#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include "model/runtime.hpp"

namespace server {

class Request;

// An image's encode as the scheduler runs it: `piece` records the next of its `pieces` on the first stage's thread, never under a hold.
// `rows` never waits: null until the last piece's work has retired, then the image's rows.
struct ImageSteps {
    std::function<void()> piece;
    std::function<std::shared_ptr<const std::vector<float>>()> rows;
    size_t pieces = 0;
};

class ImageEncoder {
public:
    // What one step of the owner's encode came to: waiting on a queued piece or its rows, pieces queued, a piece's failure, or the rows landed.
    // A failed or landed encode has ended, and the encoder is free.
    struct Step {
        enum Kind { waits, queued, failed, landed } kind = waits;
        std::string error;
        std::shared_ptr<const std::vector<float>> rows;
    };
    // The pieces of an encode run and in all and when it began, 0 of 0 where the encoder is not the asker's.
    struct Progress {
        size_t done = 0, total = 0;
        std::chrono::steady_clock::time_point began{};
    };

    // The request whose encode runs, null while the encoder is free.
    const Request* owner() const { return owner_; }
    // Begins `owner`'s encode of `steps`; the encoder is free.
    void begin(const Request* owner, ImageSteps steps) {
        e_ = std::make_shared<Encoding>();
        e_->steps = std::move(steps);
        owner_ = owner;
        began_ = std::chrono::steady_clock::now();
    }
    // The owner's next step: its next piece queued through `defer` (more while `more` says so) once the last has run, or its rows once landed.
    Step step(const std::function<bool()>& more, const infer::Model::Defer& defer) {
        Encoding& e = *e_;
        Step s;
        {
            std::lock_guard<std::mutex> lk(e.m);
            if (!e.error.empty()) s = Step{Step::failed, e.error, nullptr};
        }
        if (s.kind == Step::failed) {
            drop(owner_);
            return s;
        }
        if (e.queued < e.steps.pieces) {
            if (e.queued > e.ran.load()) return s;
            do queue_piece(defer);
            while (e.queued < e.steps.pieces && more());
            s.kind = Step::queued;
            return s;
        }
        if (!landed(e)) return s;
        s = Step{Step::landed, {}, std::move(e.rows)};
        drop(owner_);
        return s;
    }
    // Whether r's encode has nothing to do until a piece it queued has run or its rows have landed, so the round need not wake for r.
    bool waits(const Request* r) {
        if (owner_ != r) return false;
        Encoding& e = *e_;
        {
            std::lock_guard<std::mutex> lk(e.m);
            if (!e.error.empty()) return false;
        }
        return e.queued > e.ran.load() || (e.queued == e.steps.pieces && !landed(e));
    }
    // While an encode's last piece has run and its rows are still on the device, when the round looks again: nothing reports their landing, and a millisecond is a small part of any image's encode.
    std::optional<std::chrono::steady_clock::time_point> bound() {
        if (!e_ || e_->queued < e_->steps.pieces || e_->ran.load() < e_->steps.pieces || landed(*e_)) return std::nullopt;
        return std::chrono::steady_clock::now() + std::chrono::milliseconds(1);
    }
    // Ends r's encode at a piece boundary, as r ends, gives way or its sequence is replaced: its pieces still queued run nothing.
    void drop(const Request* r) {
        if (owner_ != r) return;
        e_->dropped.store(true);
        e_.reset();
        owner_ = nullptr;
    }
    Progress progress(const Request* r) const { return owner_ == r ? Progress{e_->ran.load(), e_->steps.pieces, began_} : Progress{}; }

private:
    // The encode, shared with its pieces queued on the first stage's thread: its steps, the pieces queued (the scheduler's) and run, its rows once landed, and a piece's failure.
    struct Encoding {
        ImageSteps steps;
        size_t queued = 0;
        std::atomic<size_t> ran{0};
        std::atomic<bool> dropped{false};
        std::shared_ptr<const std::vector<float>> rows;
        std::mutex m;
        std::string error;   // under m
    };
    std::shared_ptr<Encoding> e_;
    const Request* owner_ = nullptr;
    std::chrono::steady_clock::time_point began_{};

    // The first stage records the embedding, so its thread runs the pieces, behind the passes formed before and ahead of those formed after; with no thread for it the piece runs here.
    // A piece of an encode dropped or failed runs nothing, and every piece counts as run, so nothing waits on it.
    void queue_piece(const infer::Model::Defer& defer) {
        ++e_->queued;
        std::shared_ptr<Encoding> held = e_;
        auto run = [held] {
            Encoding& x = *held;
            bool skip = x.dropped.load();
            if (!skip) {
                std::lock_guard<std::mutex> lk(x.m);
                skip = !x.error.empty();
            }
            if (!skip) {
                try {
                    x.steps.piece();
                } catch (const std::exception& err) {
                    std::lock_guard<std::mutex> lk(x.m);
                    x.error = err.what();
                }
            }
            ++x.ran;
        };
        if (defer) defer(infer::Model::StageItem{0, std::move(run)});
        else run();
    }
    // Whether the encode's rows have landed in host memory, taken once its last piece's work has retired.
    static bool landed(Encoding& e) {
        if (!e.rows && e.ran.load() == e.steps.pieces) e.rows = e.steps.rows();
        return e.rows != nullptr;
    }
};

} // namespace server
