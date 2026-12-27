#pragma once
#include "server/cache.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

// A request's images, members of server::Cache that cache.hpp includes after the class: the waiting image's encode, the images a sequence is given, and the rows kept of an image's last block.

namespace server {

inline void Cache::give_lost_media(Request& r) {
    const size_t held = r.media_next_ ? model_.media_held(r.seq_) : 0;
    if (held >= r.media_next_) return;
    encoder_.drop(&r);
    r.media_next_ = held;
    try {
        give_ready_media(r);
    } catch (const std::exception& e) {
        not_restored(r, "an image a pass undone took back could not be given again", e);
    }
}

inline bool Cache::encode_piece(Request& r, const std::function<bool()>& more) {
    const Request* o = encoder_.owner();
    if (o && o != &r) {
        if (r.job_ || !o->job_) return false;
        encoder_.drop(o);
    }
    try {
        if (!encoder_.owner()) encoder_.begin(&r, r.encode_(r.media_next_));
        ImageEncoder::Step s = encoder_.step(more, defer_);
        if (s.kind == ImageEncoder::Step::waits) return false;
        if (s.kind == ImageEncoder::Step::failed) throw std::runtime_error(s.error);
        if (s.kind == ImageEncoder::Step::landed) {
            r.media_[r.media_next_].encoded = std::move(s.rows);
            give_ready_media(r);
        }
    } catch (const std::exception& e) {
        encoder_.drop(&r);
        not_restored(r, "an image's encode failed", e);
    }
    return true;
}

inline void Cache::give_media(Request& r) {
    encoder_.drop(&r);
    r.media_next_ = 0;
    give_ready_media(r);
}

inline void Cache::give_ready_media(Request& r) {
    for (; r.media_next_ < r.media_.size(); ++r.media_next_) {
        infer::MediaRun run = r.media_[r.media_next_];
        if (run.encoded && !run.from) keep_tail(r.cache_state_.tails, run);
        else if (run.first + run.rows > r.seq_.length() && !run.encoded && !kept_tail(r, run, r.seq_.length())) return;
        model_.add_media(r.seq_, std::move(run));
        r.media_[r.media_next_].encoded.reset();
    }
}

inline void Cache::keep_tail(std::vector<ImageTail>& tails, const infer::MediaRun& run) const {
    if (run.digest == std::array<uint8_t, 32>{} || !run.rows) return;
    const size_t bt = model_.kv_block_tokens(), end = run.first + run.rows, block = end / bt * bt;
    const size_t from = block > run.first ? block - run.first : 0;
    if (from == run.rows) return;
    for (const ImageTail& t : tails)
        if (t.digest == run.digest && t.rows == run.rows && t.from <= from) return;
    const size_t width = run.encoded->size() / run.rows;
    tails.push_back(ImageTail{run.digest, run.rows, from, std::make_shared<const std::vector<float>>(run.encoded->begin() + (std::ptrdiff_t)(from * width), run.encoded->end())});
}

inline bool Cache::kept_tail(const Request& r, infer::MediaRun& run, size_t read) {
    if (read <= run.first || run.digest == std::array<uint8_t, 32>{}) return false;
    for (const ImageTail& t : r.cache_state_.tails)
        if (t.digest == run.digest && t.rows == run.rows && run.first + t.from <= read) {
            run.encoded = t.encoded;
            run.from = t.from;
            return true;
        }
    return false;
}

inline std::vector<ImageTail> Cache::tails_below(const std::vector<ImageTail>& from, const std::vector<infer::MediaRun>& media, size_t length) {
    std::vector<ImageTail> out;
    for (const ImageTail& t : from)
        for (const infer::MediaRun& m : media)
            if (m.digest == t.digest && m.rows == t.rows && m.first < length) {
                out.push_back(t);
                break;
            }
    return out;
}

} // namespace server
