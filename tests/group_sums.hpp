#pragma once
// A tensor group's sums held to one oracle by each backend's collective test (backend-rocm, backend-vulkan), so their collectives give the same bytes on the same inputs.
// The oracle adds as shaders/sum_rows.comp adds: t = p0, t += p1, ..., then residual += t, or residual = t in place; signed zeros, tails and offsets included.
#include "backends/backend.hpp"

#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace group_sums {

// An API entry replaced until the end of a scope, so a case that throws leaves the real entry to the cases after it.
template <class F>
struct Replaced {
    F& slot;
    const F real;
    Replaced(F& entry, F with) : slot(entry), real(entry) { slot = with; }
    ~Replaced() { slot = real; }
    Replaced(const Replaced&) = delete;
    Replaced& operator=(const Replaced&) = delete;
};

struct Case {
    std::vector<std::vector<float>> partial;   // per member
    std::vector<float> start;                  // the residual before the sum
};

// Whole sixteenths and both zeros, each member placing +0 and -0 at its own strides, so the oracle meets -0 + -0, -0 + +0 and x + -x in every member order.
inline Case make(size_t W, size_t n, uint32_t seed) {
    Case c;
    c.partial.assign(W, std::vector<float>(n));
    c.start.resize(n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t m = 0; m < W; ++m) {
            seed = seed * 1664525u + 1013904223u;
            const size_t r = (i + 3 * m) % 7;
            c.partial[m][i] = r == 0 ? 0.0f : r == 1 ? -0.0f : r == 2 && m ? -c.partial[0][i] : float(int(seed >> 16) % 2001 - 1000) / 16.0f;
        }
        seed = seed * 1664525u + 1013904223u;
        c.start[i] = i % 5 == 0 ? -0.0f : i % 5 == 1 ? 0.0f : float(int(seed >> 8) % 4001 - 2000) / 16.0f;
    }
    return c;
}

inline std::vector<float> oracle(const Case& c, bool replace) {
    std::vector<float> out(c.start.size());
    for (size_t i = 0; i < out.size(); ++i) {
        float t = c.partial[0][i];
        for (size_t m = 1; m < c.partial.size(); ++m) t += c.partial[m][i];
        out[i] = replace ? t : c.start[i] + t;
    }
    return out;
}

// sum_into on residuals at an aligned and an unaligned offset, then sum_in_place, at each of `counts` rows of `width`; each member's bytes must be the oracle's.
inline size_t check(const std::vector<backend::Backend*>& group, backend::Collective& c, size_t width, const std::vector<size_t>& counts, uint32_t seed,
                    const std::function<void(bool, const std::string&)>& require) {
    const size_t W = group.size();
    size_t checks = 0;
    for (size_t offset : {size_t(0), size_t(7)})
        for (size_t rows : counts) {
            const size_t n = rows * width;
            const Case k = make(W, n, seed++);
            std::vector<backend::BufferPtr> x;
            std::vector<backend::Slice> xs;
            for (size_t m = 0; m < W; ++m) {
                x.push_back(group[m]->alloc((n + offset) * sizeof(float)));
                group[m]->write(*x.back(), offset * sizeof(float), k.start.data(), n * sizeof(float));
                const backend::Slice p = c.partial(m);
                group[m]->write(*p.buffer, p.offset * sizeof(float), k.partial[m].data(), n * sizeof(float));
                xs.push_back({x.back().get(), offset});
            }
            c.sum_into(xs, rows, width);
            const std::vector<float> into = oracle(k, false), in_place = oracle(k, true);
            for (size_t m = 0; m < W; ++m) {
                group[m]->submit();
                std::vector<float> got(n);
                group[m]->read(*x[m], offset * sizeof(float), got.data(), n * sizeof(float));
                require(std::memcmp(got.data(), into.data(), n * sizeof(float)) == 0, "a member's residual is not the oracle's sum in member order");
            }
            for (size_t m = 0; m < W; ++m) {
                const backend::Slice p = c.partial(m);
                group[m]->write(*p.buffer, p.offset * sizeof(float), k.partial[m].data(), n * sizeof(float));
            }
            c.sum_in_place(rows, width);
            for (size_t m = 0; m < W; ++m) {
                group[m]->submit();
                std::vector<float> got(n);
                const backend::Slice p = c.partial(m);
                group[m]->read(*p.buffer, p.offset * sizeof(float), got.data(), n * sizeof(float));
                require(std::memcmp(got.data(), in_place.data(), n * sizeof(float)) == 0, "a member's partial rows summed in place are not the oracle's sum in member order");
            }
            checks += 2;
        }
    return checks;
}

// A group of fresh backends whose order was asked for sums past the largest size timed: a join of fewer rows, whose halving lies above the order's, times nothing again, and a sum past that size is exact to its last float.
// `launches` takes the kernels a backend launched since it was last asked.
inline void past_timed(const std::vector<backend::Backend*>& fresh, uint32_t seed, const std::function<size_t(backend::Backend&)>& launches, const std::function<void(bool, const std::string&)>& require) {
    constexpr size_t kWidth = 5120, kAsked = 8264, kNarrowed = 2120, kPast = 3277;   // halvings of 2066 and 2120 rows, and 16778240 floats against the 16777216 timed at most
    const std::vector<size_t> order = fresh[0]->member_order(fresh, fresh.size(), kAsked, kWidth);
    std::vector<backend::Backend*> group;
    for (size_t k : order) group.push_back(fresh[k]);
    (void)launches(*group[0]);
    const std::unique_ptr<backend::Collective> narrowed = group[0]->join(group, kNarrowed, kWidth);
    const size_t ran = launches(*group[0]);
    require(ran <= 8, "a join of fewer rows than its group's order covered launched " + std::to_string(ran) + " kernels, more than arm its staging, so it timed its sums again");
    const std::unique_ptr<backend::Collective> past = group[0]->join(group, kAsked, kWidth);
    check(group, *past, kWidth, {kPast}, seed, require);
}

// A group whose order was timed and whose host then refuses the pinned memory of a full pass's staging: the join does not throw and its sums are exact.
// `refuse` turns the refusal of large pinned allocations on and off.
inline std::unique_ptr<backend::Collective> refused_staging(const std::vector<backend::Backend*>& fresh, uint32_t seed, const std::function<void(bool)>& refuse,
                                                            const std::function<void(bool, const std::string&)>& require) {
    constexpr size_t kWidth = 5120, kAsked = 8264;
    (void)fresh[0]->member_order(fresh, fresh.size(), kAsked, kWidth);
    std::unique_ptr<backend::Collective> c;
    std::string why;
    refuse(true);
    try {
        c = fresh[0]->join(fresh, kAsked, kWidth);
    } catch (const std::exception& e) {
        why = e.what();
    }
    refuse(false);
    require(c != nullptr, "a join whose host refuses its staging threw: " + why);
    if (c) check(fresh, *c, kWidth, {1, 64}, seed, require);
    return c;
}

} // namespace group_sums
