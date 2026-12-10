#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
#include <functional>

#include "tokenizer/tokenizer.hpp"
#include "inference/sampler.hpp"

// Where a reply ends, decided once for generate and the server's scheduler: an end token, a stop text or the limit.

namespace infer {

// One reply's end: each drawn token is taken here, and the token a reply ends on is never fed on any path.
// The stop texts are searched in a window of the decoded text bounded by the longest stop less one byte, since no stop lies whole in what was already searched.
class Reply {
public:
    enum class End { none, eos, stop, length };

    // `tail` is the window a reply this one continues left (Reply::tail), so a stop text reads on across the two.
    Reply(const bpe::Tokenizer& tok, const Sampling& s, std::string tail = {})
        : tok_(tok), stops_(s.stop), limit_(s.max_tokens), window_(std::move(tail)) {
        for (const std::string& t : stops_) longest_ = std::max(longest_, t.size());
        trim();
    }

    // How `id`, drawn after `count` tokens of the reply, ends it, checked in the order eos, stop text, limit; the caller keeps the token unless it is the end token.
    // `emit` gets the token's text, and no text is decoded where neither it nor a stop text needs it.
    End take(uint32_t id, size_t count, const std::function<void(const std::string&)>& emit = {}) {
        if (tok_.is_eos(id)) return End::eos;
        if (emit || longest_) {
            const std::string text = tok_.decode({ id });
            if (emit) emit(text);
            if (longest_) {
                window_ += text;
                for (const std::string& t : stops_)
                    if (!t.empty() && window_.find(t) != std::string::npos) return End::stop;
                trim();
            }
        }
        return (long long)count + 1 >= (long long)limit_ ? End::length : End::none;
    }

    const std::string& tail() const { return window_; }

private:
    void trim() {
        const size_t keep = longest_ ? longest_ - 1 : 0;
        if (window_.size() > keep) window_.erase(0, window_.size() - keep);
    }

    const bpe::Tokenizer& tok_;
    std::vector<std::string> stops_;
    int limit_;
    size_t longest_ = 0;
    std::string window_;
};

} // namespace infer
