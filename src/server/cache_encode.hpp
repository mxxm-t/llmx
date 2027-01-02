#pragma once
#include "server/cache.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <new>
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

inline bool Cache::encode_piece(Request& r, const std::vector<std::shared_ptr<Request>>& active, const std::function<bool()>& more) {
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
        // Rows that land while a loss stands may be spoilt, so no request is given them and none are kept: the encode begins again once the next round has settled the loss (drop_unchecked).
        if (s.kind == ImageEncoder::Step::landed && rows_lost()) return true;
        if (s.kind == ImageEncoder::Step::landed) {
            const infer::MediaRun image = r.media_[r.media_next_];
            r.media_[r.media_next_].encoded = s.rows;
            // The sequence refuses rows that are not the image's, so what is kept and shared has passed it.
            give_ready_media(r);
            if (has_digest(image) && s.rows->size() * sizeof(float) <= copies_cap())
                landed_.push_back(Picture{0, image.digest, image.rows, s.rows, false, std::filesystem::file_time_type::clock::now()});
            // Equal pictures of one request, or of several together, are encoded once, with a host tier or without.
            for (const auto& q : active) {
                for (size_t i = q->media_next_; i < q->media_.size(); ++i)
                    if (!q->media_[i].encoded && same_picture(q->media_[i], image)) q->media_[i].encoded = s.rows;
                if (!q->seq_.in_flight()) give_rows_at_hand(*q);
            }
        }
    } catch (const std::exception& e) {
        encoder_.drop(&r);
        not_restored(r, "an image's encode failed", e);
    }
    return true;
}

inline void Cache::give_rows_at_hand(Request& r) {
    if (r.media_next_ == r.media_.size() || encoder_.owner() == &r || !r.finish_pending_.empty()) return;
    try {
        give_ready_media(r);
    } catch (const std::exception& e) {
        not_restored(r, "an image's rows kept in memory could not be given", e);
    }
}

inline void Cache::keep_landed() {
    try {
        const auto end = landed_.begin() + (std::ptrdiff_t)landed_before_;
        std::vector<Picture> now(std::make_move_iterator(landed_.begin()), std::make_move_iterator(end));
        landed_.erase(landed_.begin(), end);
        landed_before_ = landed_.size();
        for (Picture& p : now) keep_picture(std::move(p));
    } catch (const std::bad_alloc&) {
        // A picture not kept is encoded again, so no request fails for it.
        core::note("server: a picture's rows were not kept, the host having no memory for the entry");
    }
}

inline void Cache::keep_picture(Picture p) {
    const size_t bytes = p.bytes();
    if (!model_.host_admits(bytes, true)) return;
    std::lock_guard<std::mutex> lk(m_);
    for (const Picture& q : pictures_)
        if (q.digest == p.digest && q.rows == p.rows) return;
    if (!host_room_for(bytes, rank(p))) return;
    p.id = ++donor_ids_;
    pictures_.push_back(std::move(p));
    host_held_ += bytes;
    host_tails_ += bytes;
    // The rows are no slab, so idle slabs past what the tier's limit now leaves them go back.
    const size_t limit = copy_limit();
    if (model_.host_allocated() <= limit) return;
    if (defer_) model_.trim_host(limit, defer_);
    else model_.trim_host(limit);
}

inline bool Cache::take_picture(infer::MediaRun& run) {
    const auto take = [&](auto& from) {
        for (Picture& p : from) {
            if (p.digest != run.digest || p.rows != run.rows) continue;
            p.back = true;
            p.used = std::filesystem::file_time_type::clock::now();
            run.encoded = p.encoded;
            core::note("server: an image of %zu rows takes them from host memory", run.rows);
            return true;
        }
        return false;
    };
    return take(pictures_) || take(landed_);
}

inline void Cache::give_media(Request& r) {
    encoder_.drop(&r);
    r.media_next_ = 0;
    give_ready_media(r);
}

inline void Cache::give_ready_media(Request& r) {
    for (; r.media_next_ < r.media_.size(); ++r.media_next_) {
        infer::MediaRun run = r.media_[r.media_next_];
        if (run.first + run.rows > r.seq_.length() && !run.encoded && !kept_tail(r, run, r.seq_.length()) && !take_picture(run)) return;
        if (run.encoded && !run.from) keep_tail(r.cache_state_.tails, run);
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
