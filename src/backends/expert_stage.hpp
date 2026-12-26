#pragma once
// The copies of guessed experts to a device ahead of their step, which the expert ring's reader makes (docs/src/backends-expert_stage.md).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

#include "backends/backend.hpp"
#include "backends/expert_tier.hpp"

namespace backend {

// Two staging buffers of one expert each, the copy in flight and the guess it is for; its ring's reader makes every call but give, and settle only while the reader is idle.
class ExpertStage {
public:
    static constexpr size_t kRows = 8;                 // the most rows of a step that is guessed for
    static constexpr size_t kPiece = size_t(1) << 20;  // bytes of a copy call, the most a demand copy finds before it on the link

    // The newest guess for the ring's layers, from the tier's planner to the ring's reader; both hold it, so either may go first.
    class Mail {
    public:
        // Takes the place of a guess not yet taken, whose hold ends here; an empty one only ends it.
        void give(ExpertTier::Guess g) {
            {
                std::lock_guard<std::mutex> lock(m_);
                if (open_) std::swap(guess_, g);
            }
            came_.notify_one();
        }
        void close() {
            ExpertTier::Guess last;
            std::lock_guard<std::mutex> lock(m_);
            open_ = false, std::swap(guess_, last);
        }

    private:
        friend class ExpertStage;
        std::mutex m_;
        std::condition_variable came_;
        ExpertTier::Guess guess_;
        bool open_ = true;
    };

    // `word` is a 64-bit word of `words` that the device writes and the host reads, for this stage alone.
    ExpertStage(Backend& b, size_t bytes, Buffer& words, size_t word, size_t piece = kPiece) : b_(b), piece_(piece), words_(words), word_(word), mail_(std::make_shared<Mail>()) {
        for (BufferPtr& s : stage_) s = b.alloc(bytes, Memory::device);
    }
    ~ExpertStage() { mail_->close(); }
    ExpertStage(const ExpertStage&) = delete;
    ExpertStage& operator=(const ExpertStage&) = delete;

    const std::shared_ptr<Mail>& mail() const { return mail_; }
    // The buffer the step of ring half `half` reads: the pull of a half's last wave ends before the next wave of the half is waited for, so its buffer is free by then.
    const Buffer& buffer(size_t half) const { return *stage_[half]; }

    // While the reader waits for pass `pass`'s first wave at `layer`, in ring half `half`: sends the next piece of the guess for that step, and returns false where there was none to send.
    // `after` is the done ticket of the last pull that read the staging buffers, which land() is given.
    bool send(const ExpertTier& tier, uint32_t layer, uint64_t pass, size_t half, size_t bytes, Ticket after, ExpertSlots::RingCounts* counts) {
        if (!landed()) return false;
        const bool sending = guess_.is_for(tier, layer, pass);
        ExpertTier::Guess next;
        {
            std::lock_guard<std::mutex> lock(mail_->m_);
            if (mail_->guess_.is_for(tier, layer, pass)) std::swap(next, mail_->guess_);
        }
        if (!sending && !next) return false;
        if (next && (!sending || next.expert() != guess_.expert())) {
            if (sending && counts) {
                counts->ahead_wrong.fetch_add(there_ != 0, std::memory_order_relaxed);
                counts->ahead_unused.fetch_add(there_, std::memory_order_relaxed);
            }
            guess_ = std::move(next), bytes_ = std::min(bytes, stage_[half]->size()), sent_ = there_ = 0, half_ = half, refused_ = false;
            if (counts) counts->ahead.fetch_add(1, std::memory_order_relaxed);
        }
        if (sent_ == bytes_ || refused_ || guess_.late()) return false;
        const Backend::Piece piece{guess_.frame() + sent_, stage_[half_].get(), sent_, std::min(piece_, bytes_ - sent_), guess_.hold()};
        if (!b_.land(&piece, 1, after, words_, word_, value_ + 1)) {
            // Nothing was issued, so the guess ends with what has landed of it.
            refused_ = true;
            if (counts) counts->ahead_refused.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        flying_ = ++value_, sent_ += piece.bytes;
        return true;
    }
    // A turn of the reader's wait, begun at `since`, with nothing to send: a wave comes within milliseconds and its pulls hold the device, so only a longer wait sleeps, which a new guess ends.
    void pause(std::chrono::steady_clock::time_point since) {
        if (flying_ || std::chrono::steady_clock::now() - since < std::chrono::milliseconds(5)) return std::this_thread::yield();
        std::unique_lock<std::mutex> lock(mail_->m_);
        mail_->came_.wait_for(lock, std::chrono::microseconds(50));
    }
    // At the step's first wave, no more of the guess is sent: `take(frame, there, sent)` gives how many of its bytes a pull uses, those there by now, or those sent where the pull runs behind a later land(), as calls end in their order.
    template <class Take>
    void meet(const ExpertTier& tier, uint32_t layer, uint64_t pass, ExpertSlots::RingCounts* counts, Take&& take) {
        if (over_ || !guess_.is_for(tier, layer, pass)) return;
        landed();
        const size_t used = sent_ && !refused_ ? take(guess_.frame(), there_, sent_) : there_ ? take(guess_.frame(), there_, there_) : 0;
        if (counts) {
            (used ? used == bytes_ ? counts->ahead_whole : counts->ahead_part : counts->ahead_wrong).fetch_add(there_ || used, std::memory_order_relaxed);
            (used ? counts->ahead_used : counts->ahead_unused).fetch_add(used ? used : there_, std::memory_order_relaxed);
            counts->ahead_late.fetch_add(sent_ - std::max(there_, used), std::memory_order_relaxed);
        }
        over_ = true, landed();
    }
    // Waits for the piece in flight and lets every guess go, for a reader that is idle or has ended; a failed copy's word comes only once somebody looks after the copies (Backend::copies_go_on).
    void settle() {
        mail_->give({});
        while (!landed()) b_.copies_go_on(), std::this_thread::yield();
        guess_ = {}, over_ = false;
    }

private:
    // Whether no piece is in flight; the frame of a guess that is over goes once none is.
    bool landed() {
        if (const uint64_t w = flying_ ? word() : 0; flying_ && (w & ~Backend::kLandFailed) == flying_) {
            // A failed copy leaves nothing of the guess to use and no more of it to send.
            const bool failed = w & Backend::kLandFailed;
            flying_ = 0, there_ = failed ? 0 : sent_, refused_ = refused_ || failed;
        }
        if (!flying_ && over_) guess_ = {}, over_ = false;
        return !flying_;
    }

    uint64_t word() const { return reinterpret_cast<const std::atomic<uint64_t>*>((const uint8_t*)words_.host_ptr() + word_)->load(std::memory_order_acquire); }

    Backend& b_;
    const size_t piece_;
    BufferPtr stage_[2];
    Buffer& words_;
    const size_t word_;
    std::shared_ptr<Mail> mail_;
    ExpertTier::Guess guess_;          // being sent, or over and held until its last piece lands
    size_t bytes_ = 0, sent_ = 0, there_ = 0, half_ = 0;
    uint64_t value_ = 0, flying_ = 0;  // the last word's value, never used twice, and the one in flight or 0
    bool refused_ = false;             // a piece of guess_ was not taken, so no more of it goes
    bool over_ = false;
};

}  // namespace backend
