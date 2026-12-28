#pragma once
// A tensor group's sums held to one oracle by each backend's collective test (backend-rocm, backend-vulkan), so their collectives give the same bytes on the same inputs.
// The oracle adds as shaders/sum_rows.comp adds: t = p0, t += p1, ..., then residual += t, or residual = t in place; signed zeros, tails and offsets included.
#include "backends/backend.hpp"
#include "quant/types.hpp"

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
    // A sum that gave up tells it only when asked, so a wrong member asks once every member is done.
    const auto equal = [&](const std::vector<float>& got, const std::vector<float>& want, const char* what) {
        const bool ok = std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0;
        if (!ok) c.wait(0);
        require(ok, ok || !c.gave_up() ? std::string(what) : std::string(what) + ", and the collective tells that a sum gave up");
    };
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
                equal(got, into, "a member's residual is not the oracle's sum in member order");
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
                equal(got, in_place, "a member's partial rows summed in place are not the oracle's sum in member order");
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

// An expert layer's joined sum: rows of E and then L floats summed narrower than the collective was made, whole and as a second lane, then the L normed and raised by matmul_add into the E already there.
// Each member's bytes must be the oracle's sum, and after the raise those of the product written apart and added.
inline size_t latent_join(const std::vector<backend::Backend*>& group, uint32_t seed, const std::function<void(bool, const std::string&)>& require) {
    const size_t W = group.size(), E = 128, L = 48, S = E + L, made = S + 8;
    const std::unique_ptr<backend::Collective> sum = group[0]->join(group, 64, made);
    require(sum != nullptr, "the group joined no collective");
    if (!sum) return 0;
    std::vector<float> w(E * L), norm(L);
    for (size_t i = 0; i < w.size(); ++i) w[i] = float(int(i * 2654435761u >> 16) % 2001 - 1000) / 1024.0f;
    for (size_t i = 0; i < L; ++i) norm[i] = 0.5f + float(i % 9) / 8.0f;
    size_t checks = 0;
    for (const uint32_t type : {uint32_t(quant::GGML_TYPE_F32), uint32_t(quant::GGML_TYPE_BF16)})
        for (const auto& [base, rows] : {std::pair<size_t, size_t>{0, 1}, {0, 40}, {40, 1}, {40, 24}}) {
            std::vector<uint16_t> half(w.size());
            for (size_t i = 0; i < w.size(); ++i) {
                uint32_t bits;
                std::memcpy(&bits, &w[i], sizeof bits);
                half[i] = uint16_t(bits >> 16);
            }
            const void* packed = type == quant::GGML_TYPE_F32 ? (const void*)w.data() : (const void*)half.data();
            const size_t packed_bytes = type == quant::GGML_TYPE_F32 ? w.size() * sizeof(float) : half.size() * sizeof(uint16_t), n = rows * S;
            const Case k = make(W, n, seed++);
            for (size_t m = 0; m < W; ++m) {
                const backend::Slice p = sum->partial(m);
                group[m]->write(*p.buffer, (p.offset + base * made) * sizeof(float), k.partial[m].data(), n * sizeof(float));
            }
            if (base) {
                sum->send(1, base, rows, S, nullptr);
                sum->finish(1, base, rows, S);
            } else {
                sum->sum_in_place(rows, S);
            }
            const std::vector<float> want = oracle(k, true);
            for (size_t m = 0; m < W; ++m) {
                backend::Backend& b = *group[m];
                b.submit();
                const backend::Slice p = sum->partial(m), at{p.buffer, p.offset + base * made}, latent{p.buffer, at.offset + rows * E};
                std::vector<float> got(n), apart(rows * E), raised(rows * E);
                b.read(*at.buffer, at.offset * sizeof(float), got.data(), n * sizeof(float));
                require(std::memcmp(got.data(), want.data(), n * sizeof(float)) == 0, "a sum narrower than its collective is not the oracle's");
                const backend::BufferPtr wb = b.alloc_weight(packed_bytes), nb = b.alloc(L * sizeof(float)), copy = b.alloc(n * sizeof(float)), u = b.alloc(rows * E * sizeof(float));
                b.write(*wb, 0, packed, packed_bytes);
                b.write(*nb, 0, norm.data(), L * sizeof(float));
                b.write(*copy, 0, want.data(), n * sizeof(float));
                const backend::WeightView up{type, {wb.get(), 0}};
                const backend::Slice twin{copy.get(), rows * E};
                b.rms_norm_rows(twin, twin, {nb.get(), 0}, rows, L, L, 1e-5f);
                b.matmul(up, twin, {u.get(), 0}, L, E, rows);
                b.add({u.get(), 0}, {copy.get(), 0}, rows * E);
                b.rms_norm_rows(latent, latent, {nb.get(), 0}, rows, L, L, 1e-5f);
                b.matmul_add(up, latent, at, L, E, rows);
                b.submit();
                b.read(*u, 0, apart.data(), rows * E * sizeof(float));
                b.read(*at.buffer, at.offset * sizeof(float), raised.data(), rows * E * sizeof(float));
                require(std::memcmp(raised.data(), apart.data(), rows * E * sizeof(float)) == 0, "a latent raised into the partial rows is not the product added to them");
                ++checks;
            }
        }
    return checks;
}

} // namespace group_sums
