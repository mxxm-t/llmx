// infer::sample against expectations taken from the definitions rather than from the code: greedy is the argmax, the penalty divides a seen nonnegative score and multiplies a negative one, top-k keeps the k best.
// Frequencies are held to three binomial standard deviations from fixed seeds, and every draw, with the generator's state after it, to a slow reference that sorts all scores but a masked one and sums the softmax in id order.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <random>
#include <thread>

#include "backends/cpu/cpu_backend.hpp"
#include "inference/sampler.hpp"
#include "inference/spec.hpp"
#include "server/policy.hpp"
#include "server/service_record.hpp"

namespace {

size_t checks = 0;

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

const std::vector<uint32_t> no_history;
constexpr int draws = 10000;

uint32_t greedy(const std::vector<float>& logits, float penalty = 1.0f,
                const std::vector<uint32_t>& gen = no_history, int64_t masked = -1) {
    infer::RNG rng;
    return infer::sample(logits.data(), logits.size(), 0.0f, 40, 0.95f, penalty, gen, rng, masked);
}

std::vector<int> counts(const std::vector<float>& logits, float temp, int top_k, float top_p,
                        uint64_t seed, int64_t masked = -1) {
    infer::RNG rng;
    rng.seed(seed);
    std::vector<int> n(logits.size(), 0);
    for (int i = 0; i < draws; i++) {
        const uint32_t id = infer::sample(logits.data(), logits.size(), temp, top_k, top_p, 1.0f, no_history, rng, masked);
        if (id >= logits.size())
            throw std::runtime_error("sampled id " + std::to_string(id) + " is out of range");
        n[id]++;
    }
    return n;
}

// The softmax of logits / temp over the `kept` tokens, zero for the rest.
std::vector<double> softmax(const std::vector<float>& logits, double temp,
                            const std::vector<uint32_t>& kept) {
    std::vector<double> p(logits.size(), 0.0);
    double sum = 0.0;
    for (uint32_t id : kept) sum += p[id] = std::exp(logits[id] / temp);
    for (double& v : p) v /= sum;
    return p;
}

std::vector<uint32_t> every(const std::vector<float>& logits) {
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < (uint32_t)logits.size(); i++) ids.push_back(i);
    return ids;
}

// Empty when each count is within three standard deviations of draws * p, else the first token that is not.
// A probability of zero or one has no spread, so that token must be drawn never or every time.
std::string misfit(const std::vector<int>& n, const std::vector<double>& p) {
    for (size_t i = 0; i < n.size(); i++) {
        const double mean = draws * p[i];
        const double bound = 3.0 * std::sqrt(draws * p[i] * (1.0 - p[i]));
        if (std::fabs(n[i] - mean) > bound) {
            char buf[128];
            std::snprintf(buf, sizeof buf, "token %zu drawn %d times, expected %.1f +- %.1f", i,
                          n[i], mean, bound);
            return buf;
        }
    }
    return {};
}

void fits(const std::string& name, const std::vector<int>& n, const std::vector<double>& p) {
    const std::string why = misfit(n, p);
    require(why.empty(), name + ": " + why);
}

void temperature_zero() {
    require(greedy({0.5f, 2.0f, -1.0f, 1.5f}) == 1, "temperature 0 missed the largest score");
    require(greedy({-2.0f, -0.5f, -1.0f}) == 1, "temperature 0 missed the largest negative score");
    require(greedy({1.0f, 3.0f, 0.0f, 3.0f}) == 1, "a tie did not take the lowest id");
    require(greedy({3.0f, 3.0f, 3.0f}) == 0, "an all-equal row did not take id 0");
}

// Penalty 2 takes the leader 3 to 1.5 and the leader -1 to -2, so a runner-up just either side of those values pins the factor.
void penalty() {
    const std::vector<uint32_t> seen = {0};
    require(greedy({3.0f, 1.6f, 0.0f}, 2.0f, seen) == 1, "a seen positive leader was not divided");
    require(greedy({3.0f, 1.4f, 0.0f}, 2.0f, seen) == 0, "a seen positive leader lost more than the penalty");
    require(greedy({-1.0f, -1.9f, -3.0f}, 2.0f, seen) == 1, "a seen negative leader was not multiplied");
    require(greedy({-1.0f, -2.1f, -3.0f}, 2.0f, seen) == 0, "a seen negative leader lost more than the penalty");
    require(greedy({3.0f, 1.4f, 0.0f}, 2.0f, {0, 0, 0}) == 0, "a token seen three times was penalized more than once");
    require(greedy({3.0f, 1.6f, 0.0f}, 1.0f, seen) == 0, "penalty 1 changed a score");
    require(greedy({3.0f, 1.6f, 0.0f}, 2.0f, no_history) == 0, "an empty history penalized a token");

    infer::RNG rng;
    const std::vector<float> row = {3.0f, 1.6f, 0.0f};
    require(infer::sample(row.data(), row.size(), 1.0f, 1, 1.0f, 2.0f, seen, rng) == 1,
            "the sampling path ranked the unpenalized score");
}

void top_k() {
    // The three best are ids 1, 6 and 3, and the fourth, id 4, is close enough that keeping one too many shows.
    const std::vector<float> logits = {0.2f, 1.5f, -0.3f, 1.1f, 0.9f, -1.0f, 1.3f, 0.0f};
    for (float temp : {0.5f, 1.0f, 4.0f, 100.0f}) {
        char name[48];
        std::snprintf(name, sizeof name, "top_k 1 at temperature %g", temp);
        fits(name, counts(logits, temp, 1, 1.0f, 2), softmax(logits, 1.0, {1}));
    }
    // At temperature 2 almost half the full softmax lies outside the three best.
    fits("top_k 3", counts(logits, 2.0f, 3, 1.0f, 3), softmax(logits, 2.0, {1, 6, 3}));
}

void top_p() {
    const std::vector<float> logits = {0.0f, 1.2f, -1.0f, 1.7f, -0.5f};
    const std::vector<double> full = softmax(logits, 1.0, every(logits));
    require(full[3] < 0.65 && 0.65 < full[3] + full[1], "top_p 0.65 does not fall between the first two");
    fits("top_p 0.65", counts(logits, 1.0f, 0, 0.65f, 4), softmax(logits, 1.0, {3, 1}));
    // At temperature 2 the first two hold only 0.636, so top_p 0.7 keeps three; a nucleus measured before the temperature would keep two.
    const std::vector<double> warm = softmax(logits, 2.0, every(logits));
    require(warm[3] + warm[1] < 0.7 && 0.7 < warm[3] + warm[1] + warm[0], "top_p 0.7 does not fall between the second and third at temperature 2");
    fits("top_p 0.7 at temperature 2", counts(logits, 2.0f, 0, 0.7f, 5), softmax(logits, 2.0, {3, 1, 0}));
    // Within the two best the first holds 0.622, so top_p 0.6 keeps it alone; a nucleus measured over the whole row would keep both.
    fits("top_k 2 with top_p 0.6", counts(logits, 1.0f, 2, 0.6f, 6), softmax(logits, 1.0, {3}));
}

void temperature() {
    const std::vector<float> logits = {1.0f, 0.0f, 2.0f, 0.5f, -0.5f};
    const std::vector<uint32_t> ids = every(logits);
    // Seed 0 is the state every unseeded run samples from, so its draws are held to the bound too.
    fits("temperature 1", counts(logits, 1.0f, 0, 1.0f, 0), softmax(logits, 1.0, ids));
    const std::vector<int> half = counts(logits, 0.5f, 0, 1.0f, 1);
    fits("temperature 0.5", half, softmax(logits, 0.5, ids));
    require(!misfit(half, softmax(logits, 0.25, ids)).empty(),
            "the bound cannot tell temperature 0.5 from the temperature applied twice");
    require(!misfit(half, softmax(logits, 1.0, ids)).empty(),
            "the bound cannot tell temperature 0.5 from an ignored temperature");
}

std::vector<uint32_t> sequence(infer::RNG rng) {
    const std::vector<float> logits = {1.0f, 0.0f, 2.0f, 0.5f, -0.5f};
    std::vector<uint32_t> ids;
    for (int i = 0; i < 1000; i++)
        ids.push_back(infer::sample(logits.data(), logits.size(), 1.0f, 0, 1.0f, 1.0f, no_history, rng));
    return ids;
}

infer::RNG seeded(uint64_t seed) {
    infer::RNG rng;
    rng.seed(seed);
    return rng;
}

void seeds() {
    require(sequence(seeded(42)) == sequence(seeded(42)), "seed 42 did not repeat its sequence");
    require(sequence(seeded(42)) != sequence(seeded(43)), "seeds 42 and 43 drew the same sequence");
    require(sequence(seeded(0)) == sequence(infer::RNG{}), "seed 0 moved the default state");
}

// A masked id, the end of text under ignore_eos, does not exist for the draw: greedy takes the best of the rest, the penalty cannot bring it back, top-k and top-p count only the other tokens, and a draw follows their softmax.
void masked() {
    const std::vector<float> row = {0.5f, 2.0f, -1.0f, 1.5f};
    require(greedy(row, 1.0f, no_history, 1) == 3, "greedy took the masked leader");
    require(greedy(row, 1.0f, no_history, 0) == 1, "masking another id moved greedy");
    require(greedy(row, 1.0f, no_history, 4) == 1, "an id past the row masked a token");
    // Penalty 2 would take a seen leader of 3 to 1.5, above the rest; masked, it stays below them.
    require(greedy({3.0f, -5.0f, -6.0f}, 2.0f, {0}, 0) == 1, "the penalty brought a masked token back");
    // Beside scores that are all negative infinity a masked id 0 is still not given, greedy or drawn on every path: nothing ranked, a top-k's kept set with and without a nucleus, and a nucleus over the whole row.
    const float inf = std::numeric_limits<float>::infinity();
    require(greedy({1.0f, -inf, -inf}, 1.0f, no_history, 0) == 1, "greedy gave a masked id 0 over negative infinities");
    for (int top_k : {0, 1})
        for (float top_p : {1.0f, 0.95f}) {
            char name[96];
            std::snprintf(name, sizeof name, "a draw at top_k %d and top_p %g gave a masked id 0 over negative infinities", top_k, top_p);
            require(counts({1.0f, -inf, -inf}, 1.0f, top_k, top_p, 12, 0)[0] == 0, name);
        }

    const std::vector<float> logits = {1.0f, 0.0f, 2.0f, 0.5f, -0.5f};
    fits("temperature 1 with the leader masked", counts(logits, 1.0f, 0, 1.0f, 7, 2), softmax(logits, 1.0, {0, 1, 3, 4}));
    require(counts(logits, 1.0f, 0, 1.0f, 8, 5) == counts(logits, 1.0f, 0, 1.0f, 8), "an id past the row changed the draws");
    // With the best, id 1, masked, top_k 3 keeps the next three.
    const std::vector<float> wide = {0.2f, 1.5f, -0.3f, 1.1f, 0.9f, -1.0f, 1.3f, 0.0f};
    fits("top_k 3 with the leader masked", counts(wide, 2.0f, 3, 1.0f, 9, 1), softmax(wide, 2.0, {6, 3, 4}));
    // Without id 3 the first of the rest holds 0.627, so top_p 0.7 keeps two; a nucleus that counted the masked id's 0.508 would keep id 1 alone.
    const std::vector<float> nucleus = {0.0f, 1.2f, -1.0f, 1.7f, -0.5f};
    fits("top_p 0.7 with the leader masked", counts(nucleus, 1.0f, 0, 0.7f, 10, 3), softmax(nucleus, 1.0, {1, 0}));
    // A row holding only the masked id still gives a token.
    fits("a row of the masked id alone", counts({7.0f}, 1.0f, 0, 1.0f, 11, 0), {1.0});

    // The settings' overload masks the end id the caller names only with ignore_eos.
    infer::Sampling s;
    s.temp = 0.0f;
    infer::RNG rng;
    require(infer::sample(row.data(), row.size(), s, 1, no_history, rng) == 1, "the end id was masked without ignore_eos");
    s.ignore_eos = true;
    require(infer::sample(row.data(), row.size(), s, 1, no_history, rng) == 3, "ignore_eos drew the end id");
    require(infer::sample(row.data(), row.size(), s, -1, no_history, rng) == 1, "ignore_eos masked a token of a model without an end id");
}

// What infer::sample refuses the row with, or "" where it draws; a refusal must leave the generator as it was.
std::string refusal(const std::vector<float>& row, float temp, int top_k, float top_p, float penalty, int64_t masked) {
    infer::RNG rng = seeded(5);
    const uint64_t before = rng.s;
    try {
        infer::sample(row.data(), row.size(), temp, top_k, top_p, penalty, {0}, rng, masked);
    } catch (const std::runtime_error& e) {
        require(rng.s == before, "a refused row moved the generator");
        return e.what();
    }
    return "";
}

// A row that holds a NaN, or whose largest score is not finite, is refused by name on every path of a draw, wherever the score stands; the masked id is no part of the row (issue 3332).
void unusable_rows() {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    struct Path { float temp; int top_k; float top_p, penalty; };
    const Path paths[] = {{0.0f, 40, 0.95f, 1.0f}, {0.0f, 40, 0.95f, 1.5f}, {0.8f, 40, 0.95f, 1.0f}, {0.8f, 0, 1.0f, 1.0f}, {0.8f, 0, 0.9f, 1.0f}, {0.8f, 3, 1.0f, 1.5f}};
    for (const Path& p : paths)
        for (size_t n : {size_t(1), size_t(2), size_t(15), size_t(16), size_t(17), size_t(33), size_t(48), size_t(1003)}) {
            const auto holds = [&](const std::vector<float>& row, int64_t masked, const char* want, const std::string& what) {
                const std::string got = refusal(row, p.temp, p.top_k, p.top_p, p.penalty, masked);
                if (*want ? got.find(want) == std::string::npos : !got.empty())
                    require(false, what + " of " + std::to_string(n) + " at temperature " + std::to_string(p.temp) + ", top_k " + std::to_string(p.top_k) + ", masked " +
                                       std::to_string(masked) + ": \"" + got + "\", not \"" + want + "\"");
                ++checks;
            };
            std::vector<float> plain(n);
            for (size_t i = 0; i < n; ++i) plain[i] = (float)(i % 7) * 0.5f - 1.0f;
            holds(plain, -1, "", "a finite row");
            for (size_t at : {size_t(0), size_t(1), size_t(7), size_t(8), size_t(15), size_t(16), n / 2, n - 1}) {
                if (at >= n) continue;
                const std::string where = " at id " + std::to_string(at) + " in a row";
                std::vector<float> row = plain;
                for (float v : {nan, -nan}) {
                    row[at] = v;
                    holds(row, -1, "hold a NaN", "a NaN" + where);
                    // The masked id is passed over whatever its score, as a device's argmax passes over it, but for a row of one id, which masks nothing.
                    holds(row, (int64_t)at, n > 1 ? "" : "hold a NaN", "a masked NaN" + where);
                    if (n > 2) holds(row, (int64_t)(at ? at - 1 : 1), "hold a NaN", "a NaN beside the masked id" + where);
                }
                row[at] = inf;
                holds(row, -1, "largest logit is infinite", "an infinity" + where);
                row[at] = -inf;
                holds(row, -1, n > 1 ? "" : "no logit is finite", "a negative infinity" + where);
                // One finite score alone is drawn from; where it is the masked one the row keeps its rule, the first id taking part.
                std::vector<float> one(n, -inf);
                one[at] = 0.5f;
                holds(one, -1, "", "the one finite score" + where);
                holds(one, (int64_t)at, "", "the one finite score, masked," + where);
                if (n > 1 && p.temp <= 0.0f) require(greedy(one, p.penalty, no_history, (int64_t)at) == (at ? 0u : 1u), "a row whose one finite score is masked did not give the first id taking part");
            }
            for (int64_t masked : {int64_t(-1), int64_t(0)}) {
                holds(std::vector<float>(n, nan), masked, "hold a NaN", "a row of NaN");
                holds(std::vector<float>(n, -inf), masked, "no logit is finite", "a row of negative infinity");
            }
        }
}

// infer::sample as its definition reads, slowly: every token but a masked one ranked by a full sort on score and then id, the kept tokens' softmax summed in id order, and with top-p the nucleus summed and walked best first.
// Its draws pin the ranking, the tie rule, the walk order and the generator's use; its sums follow the definition's order too, though no draw shows the order of a sum.
uint32_t reference(const std::vector<float>& logits, float temp, int top_k, float top_p, float penalty,
                   const std::vector<uint32_t>& gen, infer::RNG& rng, int64_t masked) {
    const size_t n = logits.size();
    std::vector<float> s = logits;
    if (penalty != 1.0f)
        for (uint32_t id : gen) s[id] = logits[id] > 0.0f ? logits[id] / penalty : logits[id] * penalty;
    std::vector<uint32_t> order;
    for (uint32_t i = 0; i < (uint32_t)n; i++)
        if (n < 2 || (int64_t)i != masked) order.push_back(i);
    std::sort(order.begin(), order.end(),
              [&](uint32_t a, uint32_t b) { return s[a] > s[b] || (s[a] == s[b] && a < b); });
    if (temp <= 0.0f) return order[0];

    const size_t m = order.size();
    const size_t keep = (top_k > 0 && (size_t)top_k < m) ? (size_t)top_k : m;
    const float best = s[order[0]];
    const auto weight = [&](uint32_t id) { return std::exp((s[id] - best) / temp); };
    std::vector<uint32_t> kept(order.begin(), order.begin() + (std::ptrdiff_t)keep);
    std::sort(kept.begin(), kept.end());
    double sum = 0.0;
    for (uint32_t id : kept) sum += weight(id);
    const float r = rng.unit();
    if (top_p >= 1.0f) {
        const double target = r * sum;
        double acc = 0.0;
        for (uint32_t id : kept)
            if (target < (acc += weight(id))) return id;
        return order[0];
    }
    const double goal = top_p * sum;
    double nucleus_weight = 0.0;
    size_t nucleus = 0;
    do {
        nucleus_weight += weight(order[nucleus]);
        nucleus++;
    } while (nucleus < keep && nucleus_weight < goal);
    const double target = r * nucleus_weight;
    double acc = 0.0;
    for (size_t i = 0; i < nucleus; i++)
        if (target < (acc += weight(order[i]))) return order[i];
    return order[0];
}

// n scores from a seed: with `levels` they take that many values a quarter apart, so ties are everywhere and fall across every cut, and a zero is -0 or +0 at random.
// Without, they spread as a model's do, with one in 200 far ahead.
std::vector<float> scores(size_t n, int levels, uint64_t seed) {
    infer::RNG rng = seeded(seed);
    std::vector<float> s(n);
    for (float& v : s) {
        if (levels) {
            v = (float)(rng.next() % (uint64_t)levels) * 0.25f - 1.0f;
            if (v == 0.0f && rng.next() % 2) v = -0.0f;
        } else {
            v = (rng.unit() + rng.unit() + rng.unit() - 1.5f) * 4.0f;
            if (rng.next() % 200 == 0) v += 12.0f;
        }
    }
    return s;
}

// `steps` draws of infer::sample and of the reference, each from its own copy of one seeded state and with the history growing by each draw, must be the same tokens and leave the same state.
void agrees(const std::vector<float>& logits, float temp, int top_k, float top_p, float penalty, uint64_t seed,
            int steps, int64_t masked) {
    infer::RNG fast = seeded(seed), slow = seeded(seed);
    std::vector<uint32_t> gen;
    for (int i = 0; i < steps; i++) {
        const uint32_t got = infer::sample(logits.data(), logits.size(), temp, top_k, top_p, penalty, gen, fast, masked);
        const uint32_t want = reference(logits, temp, top_k, top_p, penalty, gen, slow, masked);
        if (got != want || fast.s != slow.s) {
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "%zu scores, temperature %g, top_k %d, top_p %g, penalty %g, masked %lld, seed %llu, draw %d: token %u, the reference's %u",
                          logits.size(), temp, top_k, top_p, penalty, (long long)masked, (unsigned long long)seed, i, got, want);
            require(false, buf);
        }
        ++checks;
        gen.push_back(got);
    }
}

// The id greedy takes from a row: the best score, the lowest id on a tie.
int64_t leader(const std::vector<float>& logits) {
    return std::max_element(logits.begin(), logits.end()) - logits.begin();
}

void against_reference() {
    const float temps[] = {0.0f, 0.2f, 0.8f, 1.5f};
    const float top_ps[] = {0.1f, 0.95f, 1.0f};
    const float penalties[] = {1.0f, 1.1f};
    uint64_t seed = 1;
    // Half the cells mask the row's leader, as ignore_eos masks a likely end of text, so the next best leads and every path passes over an id.
    // Each top-k, temperature and top-p masks under one penalty and not under the other, which penalty alternating, so both penalties draw with and without a mask.
    const auto grid = [&](const std::vector<float>& logits, std::initializer_list<int> top_ks, int steps) {
        for (int top_k : top_ks)
            for (float temp : temps)
                for (float top_p : top_ps)
                    for (float penalty : penalties) {
                        agrees(logits, temp, top_k, top_p, penalty, seed, steps, (seed >> 1) % 2 ? -1 : leader(logits));
                        seed++;
                    }
    };
    // Five levels put the zeros, of both signs, first, so the top-k cut falls among them.
    for (int levels : {5, 12, 0})
        for (uint64_t row = 0; row < 2; row++) grid(scores(1000, levels, 100 * row + (uint64_t)levels), {0, 1, 40, 1000}, 12);
    // The sampler ranks a nucleus with a heap only to 512 tokens and a top-k set only to 4096, so on 40000 a flat nucleus grows through the selections past the heap, and a top-k of 5000 is selected from every key.
    for (int levels : {5, 0}) grid(scores(40000, levels, 7 + (uint64_t)levels), {0, 40, 5000, 40000}, 3);
}

// The greedy scan as one scalar loop: from the first id taking part, the leader is replaced only by a larger score, passing over the masked id.
// So a NaN leads only from the first id, a row with nothing above negative infinity gives that id, and a tie keeps the lower id.
size_t scalar_greedy(const std::vector<float>& s, int64_t masked) {
    const size_t n = s.size();
    const size_t skip = (masked >= 0 && (uint64_t)masked < n && n > 1) ? (size_t)masked : n;
    size_t best = skip == 0 ? 1 : 0;
    for (size_t i = best + 1; i < n; i++)
        if (s[i] > s[best] && i != skip) best = i;
    return best;
}

// The vectorized scans against scalar ones on rows whose sizes are not multiples of the vector width: greedy against the loop above, and a top-k's kept set and its order against a full sort of every key.
// Rows take ties on few levels, both zeros, NaN of both signs and negative infinity, placed at random and at the lane edges: the first id, the last lane of a block and the scalar tail.
void vector_scans() {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    std::mt19937 rng(20261101u);
    const auto pick = [&](size_t n) { return (size_t)(rng() % n); };
    const auto greedy_case = [&](const std::vector<float>& row, int64_t masked, const std::string& what) {
        const size_t n = row.size(), got = infer::detail::argmax(row.data(), n, (masked >= 0 && (uint64_t)masked < n && n > 1) ? (size_t)masked : n);
        const size_t want = scalar_greedy(row, masked);
        if (got != want)
            require(false, what + ": " + std::to_string(row.size()) + " scores, masked " + std::to_string(masked) + ": greedy gave " +
                               std::to_string(got) + ", the scalar scan " + std::to_string(want));
        ++checks;
    };

    // Leaders at the edges of the blocks the scan reads: two sets of eight lanes from id 1 (id 2 past a masked id 0), then the tail.
    for (size_t n : {17u, 18u, 31u, 32u, 33u, 34u, 35u, 49u, 50u, 63u, 64u, 65u, 66u, 1003u})
        for (int64_t masked : {-1, 0, 1}) {
            const size_t start = masked == 0 ? 2 : 1;
            const size_t blocks = (n - start) / 16;
            std::vector<size_t> edges = {0, 1, start, n - 1, n - 2};
            if (blocks) {
                edges.push_back(start + 7);
                edges.push_back(start + 8);
                edges.push_back(start + 15);
                edges.push_back(start + 16 * blocks - 1);
                edges.push_back(start + 16 * blocks);
            }
            for (size_t at : edges) {
                if (at >= n) continue;
                std::vector<float> row(n, -1.0f);
                row[at] = 2.0f;
                greedy_case(row, masked, "a leader at id " + std::to_string(at));
                // A tie at a lower id in another lane keeps the lower id.
                std::vector<float> tie = row;
                tie[at > 0 ? at - 1 : 0] = 2.0f;
                if (at + 9 < n) tie[at + 9] = 2.0f;
                greedy_case(tie, masked, "a tie beside id " + std::to_string(at));
                // A NaN or an infinity at the edge, beside a finite leader elsewhere.
                for (float v : {nan, -nan, inf, -inf}) {
                    std::vector<float> odd(n, 0.5f);
                    odd[pick(n)] = 1.5f;
                    odd[at] = v;
                    greedy_case(odd, masked, "an edge value at id " + std::to_string(at));
                }
                // A row of negative infinity and NaN alone gives the first id taking part.
                std::vector<float> empty(n, -inf);
                empty[at] = nan;
                greedy_case(empty, masked, "a row without a finite score, NaN at " + std::to_string(at));
            }
        }

    // Random rows: few levels with both zeros, so ties fall across lanes, and a NaN or infinity now and then.
    for (int t = 0; t < 4000; t++) {
        const size_t n = 1 + pick(t < 3000 ? 140 : 5000);
        const int levels = 1 + (int)pick(6);
        std::vector<float> row(n);
        for (float& v : row) {
            v = (float)(int)pick((size_t)levels) * 0.25f - 0.5f;
            if (v == 0.0f && rng() % 2) v = -0.0f;
            const unsigned odd = rng() % 64;
            if (odd == 0) v = nan;
            else if (odd == 1) v = -inf;
            else if (odd == 2 && t % 3 == 0) v = inf;
        }
        const int64_t masked = t % 4 == 0 ? -1 : t % 4 == 1 ? 0 : t % 4 == 2 ? (int64_t)pick(n) : (int64_t)scalar_greedy(row, -1);
        greedy_case(row, masked, "a random row");

        // The top-k's kept set, ranked: the best k keys of every id but the masked one, NaN ranked by its bits as rank_key ranks it.
        const size_t skip = (masked >= 0 && (uint64_t)masked < n && n > 1) ? (size_t)masked : n;
        const size_t m = skip < n ? n - 1 : n;
        const size_t k = 1 + pick(std::min<size_t>(m, t % 2 ? 8 : 300));
        if (k >= m) continue;
        std::vector<uint64_t> keys;
        for (size_t i = 0; i < n; i++)
            if (i != skip) keys.push_back(infer::detail::rank_key(row[i], (uint32_t)i));
        std::sort(keys.begin(), keys.end(), std::greater<uint64_t>());
        infer::detail::Ranking ranking(row.data(), n, skip, k);
        for (size_t i = 0; i < k; i++)
            if (ranking.id(i) != infer::detail::key_id(keys[i]))
                require(false, "a top-k of " + std::to_string(k) + " over " + std::to_string(n) + " scores ranked id " +
                                   std::to_string(ranking.id(i)) + " at place " + std::to_string(i) + ", the full sort id " +
                                   std::to_string(infer::detail::key_id(keys[i])));
        ++checks;
    }
}

}  // namespace

// infer::accept against the loop without drafts written out here: row i sampled after the picks before it, one draw a row, the reply ending at an end token or the limit, and the drafts deciding only where sampling stops.
// Rows of twelve scores on five levels, so greedy meets ties; drafts are the loop's own picks with one replaced at a random place, or a random id, with an end token and a limit falling at every row.
void acceptance() {
    std::mt19937 gen_rows(20261001u);
    const size_t n = 12;
    const infer::Sampling settings[] = {
        [] { infer::Sampling s; s.temp = 0; return s; }(),
        [] { infer::Sampling s; s.temp = 0.9f; s.top_k = 0; s.top_p = 0.9f; return s; }(),
        [] { infer::Sampling s; s.temp = 1.3f; s.top_k = 5; s.top_p = 1; s.penalty = 1.4f; return s; }(),
    };
    for (int trial = 0; trial < 3000; ++trial) {
        const infer::Sampling& s = settings[trial % 3];
        const size_t k = 1 + (size_t)trial % 8;
        std::vector<float> rows((k + 1) * n);
        for (float& v : rows) v = (float)(gen_rows() % 5);
        const int32_t end = trial % 4 == 0 ? (int32_t)(gen_rows() % n) : -1;
        const size_t limit = 1 + gen_rows() % (k + 3);
        const uint64_t seed = 1 + (uint64_t)trial;
        // The loop without drafts over these rows, which also gives the drafts it would keep.
        std::vector<uint32_t> gen0{(uint32_t)(trial % n)}, picks;
        infer::RNG r0;
        r0.seed(seed);
        for (size_t i = 0; i <= k; ++i) {
            const uint32_t y = infer::sample(rows.data() + i * n, n, s, end, gen0, r0);
            picks.push_back(y);
            if (end >= 0 && y == (uint32_t)end) break;
            gen0.push_back(y);
            if (gen0.size() - 1 >= limit) break;
        }
        std::vector<uint32_t> drafts(picks.begin(), picks.end());
        drafts.resize(k, 0);
        const size_t miss = gen_rows() % (k + 2);
        if (miss < k) drafts[miss] = (drafts[miss] + 1 + (uint32_t)(gen_rows() % (n - 1))) % (uint32_t)n;
        // Where the loop without drafts stops: the first pick that ends the reply or differs from its draft, or row k.
        size_t want_rows = 0;
        for (size_t i = 0; i < picks.size(); ++i) {
            want_rows = i + 1;
            const bool ended = (end >= 0 && picks[i] == (uint32_t)end) || i + 1 >= limit;
            if (ended || i == k || picks[i] != drafts[i]) break;
        }
        std::vector<uint32_t> gen{(uint32_t)(trial % n)};
        infer::RNG r;
        r.seed(seed);
        const infer::Accepted a = infer::accept(rows.data(), n, drafts.data(), k, s, end, gen, r, [&](uint32_t id) {
            if (end >= 0 && id == (uint32_t)end) return false;
            gen.push_back(id);
            return gen.size() - 1 < limit;
        });
        require(a.rows == want_rows && a.last == picks[want_rows - 1], "accept stopped at another row than the loop without drafts, trial " + std::to_string(trial));
        // The draws are the loop's: replaying its first want_rows rows leaves the generator where accept left it.
        std::vector<uint32_t> gen1{(uint32_t)(trial % n)};
        infer::RNG r1;
        r1.seed(seed);
        for (size_t i = 0; i < want_rows; ++i) {
            const uint32_t y = infer::sample(rows.data() + i * n, n, s, end, gen1, r1);
            if (!(end >= 0 && y == (uint32_t)end)) gen1.push_back(y);
        }
        require(r1.s == r.s && gen1 == gen, "accept drew otherwise than the loop without drafts, trial " + std::to_string(trial));
    }
}

bool close_to(double a, double b, double tolerance = 1e-12) { return std::fabs(a - b) <= tolerance; }

// spec::Acceptance, the one acceptance average: from 2, each empty verify moves it an eighth of the way to 0, so ten still leave it at half a draft or more and the eleventh rests the request.
// 16 tokens stepped then end the rest, a verify keeping three moves the average back above the break-even, and its counts by draft position keep a prefix of each verify.
void acceptance_rest() {
    infer::spec::Acceptance a;
    for (int i = 0; i < 10; ++i) {
        a.verified(0, 3);
        require(!a.resting() && infer::spec::draft_length(3, 100, 100, 3, SIZE_MAX, a) == 3, "the acceptance rested after " + std::to_string(i + 1) + " empty verifies");
    }
    a.verified(0, 3);
    require(a.resting() && infer::spec::draft_length(3, 100, 100, 3, SIZE_MAX, a) == 0, "eleven empty verifies did not rest the request");
    for (int i = 0; i < 15; ++i) a.stepped();
    require(a.resting(), "the rest ended before 16 tokens");
    a.stepped();
    require(!a.resting() && infer::spec::draft_length(3, 100, 100, 3, SIZE_MAX, a) == 3, "16 tokens did not end the rest");
    require(infer::spec::draft_length(3, 100, 100, 2, SIZE_MAX, a) == 2 && infer::spec::draft_length(3, 100, 100, 0, SIZE_MAX, a) == 0 && infer::spec::draft_length(3, 100, 100, 3, 1, a) == 1, "a draft past the decode columns its pass leaves or the block its drafter gives");
    a.verified(3, 3);
    require(!a.resting(), "a verify keeping three left the average below the break-even");
    a.verified(0, 1);
    a.verified(1, 4);
    require(!a.resting(), "the average forgot the verify that kept three");
    require(a.drafted() == std::vector<size_t>({14, 13, 13, 1}) && a.kept() == std::vector<size_t>({2, 1, 1, 0}) && a.reached() == std::vector<size_t>({14, 2, 1, 0}),
            "the drafts fed and kept by position are not the verifies' counts");
    // The chance of keeping the drafts up to a position: each position's share over the verifies that reached it, weighed with four at the prior's, which is weighed with four at the last reached position's, one half for the first draft.
    // Position 0 was reached by all 14 verifies, 1 by the two that kept a draft (the 12th and the 14th), 2 by the 12th, and 3 by none, which goes on at position 2's chance; each verify weighs 0.99 of the next.
    infer::spec::Acceptance prior;
    prior.verified(1, 2);
    const double f = 0.99, w12 = f * f;
    double all = 0;
    for (int t = 0; t < 14; ++t) all += std::pow(f, 13 - t);
    const double c0 = (w12 + 1 + 4 * ((1 + 4 * 0.5) / (1 + 4))) / (all + 4), c1 = (w12 + 4 * ((0 + 4 * c0) / (1 + 4))) / (w12 + 1 + 4),
                 c2 = (w12 + 4 * c1) / (w12 + 4);
    require(close_to(a.keeps(0, prior), c0) && close_to(a.keeps(1, prior), c0 * c1) && close_to(a.keeps(2, prior), c0 * c1 * c2) &&
                close_to(a.keeps(5, prior), c0 * c1 * c2 * c2 * c2 * c2),
            "a position's chance of being kept is not the product of the reached verifies' shares weighed with the prior's");
    const infer::spec::Acceptance none;
    require(close_to(none.keeps(0, none), 0.5) && close_to(none.keeps(5, none), 0.5), "a record of no verifies does not keep its first draft at one half and the rest whenever it is");
}

// The pass price (spec::PassTimes, spec::draft_depths), on passes that cost 34 ms and 10 ms a row and chains of 4 ms a step and 1 ms a chain.
void pass_price() {
    infer::spec::PassTimes t;
    for (int i = 0; i < 20; ++i) t.pass(1, 44);
    require(!t.cost().known, "passes of one width priced a row");
    // A width's first pass is not taken and the next two are taken as their lesser, so each new width runs three times.
    t.pass(4, 74);
    t.pass(8, 114);
    require(!t.cost().known, "the first passes of two new widths were taken");
    t.pass(4, 90);
    t.pass(8, 114);
    require(!t.cost().known, "the second passes of two new widths were taken alone");
    t.pass(4, 74);
    t.pass(8, 130);
    for (int i = 0; i < 20; ++i) t.chain(3, 1 + i % 3, 3 * (4.0 + (1 + i % 3)));
    const infer::spec::PassCost c = t.cost();
    require(c.known && close_to(c.base_ms, 34, 1e-6) && close_to(c.row_ms, 10, 1e-6) && close_to(c.step_ms, 4, 1e-6) && close_to(c.step_row_ms, 1, 1e-6),
            "the measured price is not the passes' and the chains' lines");
    // Passes of one width long enough forget the spread, so the price is measured again.
    for (int i = 0; i < 1000; ++i) t.pass(8, 114);
    require(!t.cost().known, "a thousand passes of one width kept their price");

    std::vector<size_t> takes;
    // One decoder that keeps most drafts takes three: 1 + 2.4 tokens in 44 + 30 + 3 x 5 ms beats one in 44.
    infer::spec::draft_depths(c, 1, {{0.8, 0.8, 0.8}}, takes);
    require(takes == std::vector<size_t>({3}), "a lone decoder that keeps most drafts took " + std::to_string(takes[0]));
    // A decoder that keeps few drafts takes none: their rows cost more than they give.
    infer::spec::draft_depths(c, 1, {{0.1, 0.1, 0.1}}, takes);
    require(takes == std::vector<size_t>({0}), "a decoder that keeps few drafts drafted");
    // Eight decoders: 8 tokens in 114 ms, which three drafts kept at one half each do not pay for, so none drafts.
    infer::spec::draft_depths(c, 8, std::vector<std::vector<double>>(8, {0.5, 0.5, 0.5}), takes);
    require(takes == std::vector<size_t>(8, 0), "eight decoders drafted where their rows cost more than they give");
    // Beside one that keeps few drafts, two that keep most draft, and the depth is the one most tokens a millisecond give, within each request's cap.
    infer::spec::draft_depths(c, 3, {{0.9, 0.9}, {0.1, 0.1, 0.1}, {0.99, 0.99, 0.99}}, takes);
    require(takes == std::vector<size_t>({2, 0, 3}), "the depth did not follow the requests that pay for their rows");
    // A price not known, or rows that cost nothing, give every request its cap, unless every pass measured had the rows the caps give, when the pass drafts nothing, so another width is measured.
    infer::spec::draft_depths(infer::spec::PassCost{}, 8, {{0.1}, {0.1, 0.1}}, takes);
    require(takes == std::vector<size_t>({1, 2}), "a price not known held drafts back");
    infer::spec::PassCost seen;
    seen.seen_rows = 4;
    infer::spec::draft_depths(seen, 1, {{0.9, 0.9, 0.9}}, takes);
    require(takes == std::vector<size_t>({0}), "passes all of the capped width did not measure one without drafts");
    seen.seen_rows = 1;
    infer::spec::draft_depths(seen, 1, {{0.9, 0.9, 0.9}}, takes);
    require(takes == std::vector<size_t>({3}), "passes all without drafts did not measure one with them");
    for (int i = 0; i < 20; ++i) t.pass(8, 114);
    require(!t.cost().known && close_to(t.cost().seen_rows, 8, 1e-3), "passes of one width do not give that width as the rows seen");
}

// DraftPolicy's per-width cells fall to a faster round at once and rise 1/8 toward a slower one clamped at kOutlier, so an early stall does not price out a paying drafter.
void round_price() {
    infer::spec::DraftPolicy p;
    for (double ms : {11.5, 19.1, 17.3, 17.0}) p.observe(1, 0, 0, ms, true);
    for (double ms : {43.7, 119.6, 44.2, 27.4}) p.observe(8, 7, 1, ms);
    infer::spec::Record r;
    for (int i = 0; i < 8; ++i) r.proposer.verified(2, 7);
    // At plain 17.0 ms and verify 27.4 ms (break-even 0.61), keeping 2 drafts pays.
    require(p.plan_one(r, 7, true) > 0, "an early 119.6 ms stall priced out a paying verify that settled at 27.4 ms");
    // A single 400 ms stall moves 27.4 only 1/8 toward 2*27.4 (~30.8 ms), so keeping 2 drafts still pays.
    p.observe(8, 7, 1, 400.0);
    require(p.plan_one(r, 7, true) > 0, "a clamped 400 ms stall priced out a paying verify");
    // Dropping plain to 8.5 ms raises break-even to ~2.62, so keeping 2 drafts no longer pays.
    p.observe(1, 0, 0, 8.5, true);
    require(p.plan_one(r, 7, true) == 0 && r.proposer.resting(), "a faster plain step did not drop plain cost at once");
}

// A step-chained coupled drafter (MTP, block == 1/SIZE_MAX) interpolates below its narrowest measured verify width so k=1 pays when k=3 does not.
void coupled_step_chain() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(1, 0, 0, 44.0, true);
    for (int i = 0; i < 3; ++i) p.observe(4, 3, 1, 88.5);
    infer::spec::Record r;
    for (int i = 0; i < 8; ++i) r.proposer.verified(1, 3);
    r.proposer.paid();
    require(p.plan_one(r, 3, true, true) == 1, "step-chained coupled drafter failed to drop to k=1");
}

// Until a source's rounds are priced it verifies at most kLearn (7) drafts, and two verifies of that width price them.
void unknown_depth() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(1, 0, 0, 8.3, true);
    infer::spec::Record r;
    const size_t k = p.plan_one(r, 63, false);
    require(k >= 1 && k <= infer::spec::DraftPolicy::kLearn, "an unpriced request took " + std::to_string(k) + " of 63 drafts");
    for (int i = 0; i < 2; ++i) p.observe(1 + k, 0, 0, 22.4);
    for (int i = 0; i < 4; ++i) r.proposer.verified(0, k);
    require(p.plan_one(r, 63, false) == 0, "two verifies of " + std::to_string(k) + " drafts left the rounds unpriced");
    // A chained proposer still runs unpriced learning rounds when only unchained lookup widths were observed.
    infer::spec::Record ch;
    for (int i = 0; i < 4; ++i) ch.proposer.verified(0, k);
    const size_t ck = p.plan_one(ch, 63, true);
    require(ck >= 1 && ck <= infer::spec::DraftPolicy::kLearn, "a chained proposer with no chain observations was priced from lookup passes alone");
}

// Where a draft row costs a plain step, a fresh record explores kExplore drafts and rests after kPriced empty verifies.
void explore_depth() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(1, 0, 0, 1.0, true);
    for (int i = 0; i < 3; ++i) p.observe(8, 0, 0, 8.0), p.observe(16, 0, 0, 16.0);
    infer::spec::Record r;
    const size_t k = p.plan_one(r, 63, false);
    require(k >= 1 && k <= infer::spec::DraftPolicy::kExplore, "a fresh record took " + std::to_string(k) + " of 63 drafts whose rows cost a plain step each");
    for (size_t i = 0; i < infer::spec::DraftPolicy::kPriced; ++i) r.proposer.verified(0, k);
    require(p.plan_one(r, 63, false) == 0, "a record whose verifies kept nothing still drafted where rows cost a plain step each");
}

// One verify width measured caps reach at twice that width rather than extrapolating to the full cap.
void widest_depth() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(1, 0, 0, 8.3, true);
    for (int i = 0; i < 3; ++i) p.observe(8, 0, 0, 9.0);
    infer::spec::Record r;
    for (int i = 0; i < 20; ++i) r.proposer.verified(7, 7);
    const size_t k = p.plan_one(r, 63, false);
    require(k >= 7 && k <= 14, "a request with verifies of 7 drafts measured took " + std::to_string(k) + " of 63");
}

// A request alone on Qwen4-35B-A3B Q8_0 int8 over two MI50s: a plain step 8.3 ms, verifies of 8 to 64 rows 22.4 to 84 ms.
void alone_price() {
    // The milliseconds of a pass of `rows`, linear between the widths measured.
    const auto ms = [](size_t rows) {
        static constexpr double at[][2] = {{1, 8.3}, {2, 12.2}, {8, 22.4}, {16, 36.0}, {32, 57.0}, {64, 84.0}};
        size_t i = 1;
        while (at[i][0] < (double)rows) ++i;
        return at[i - 1][1] + (at[i][1] - at[i - 1][1]) * ((double)rows - at[i - 1][0]) / (at[i][0] - at[i - 1][0]);
    };
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 20; ++i) p.observe(1, 0, 0, ms(1), true);
    for (int i = 0; i < 3; ++i)
        for (size_t rows : {8, 16, 32, 64}) p.observe(rows, 0, 0, ms(rows));
    // Verifies keeping 0 to 7 drafts: 61, 15, 9, 6, 2, 2, 1 and 1 of them.
    infer::spec::Record r;
    const size_t counts[] = {61, 15, 9, 6, 2, 2, 1, 1};
    for (size_t kept = 0; kept < 8; ++kept)
        for (size_t i = 0; i < counts[kept]; ++i) r.proposer.verified(kept, 63);
    infer::spec::Record good = r;
    const auto rate = [&](const infer::spec::Record& rec, size_t k) {
        double tokens = 1;
        for (size_t j = 0; j < k; ++j) tokens += rec.proposer.keeps(j);
        return tokens / ms(1 + k);
    };
    // A width not measured yet may be tried, and each is measured as it is taken until the depth settles.
    size_t depth = p.plan_one(r, 63, false), last = 64;
    for (int i = 0; i < 16 && depth && depth != last; ++i) {
        for (int j = 0; j < 2; ++j) p.observe(1 + depth, 0, 0, ms(1 + depth));
        last = depth;
        depth = p.plan_one(r, 63, false);
    }
    require(depth < 63 && rate(r, depth) >= rate(r, 0), "a request alone took " + std::to_string(depth) + " of 63 drafts, slower than a plain step");
    // Drafts kept nine times in ten pay for their rows, so the request still drafts, and no slower than a plain step.
    for (int i = 0; i < 200; ++i) good.proposer.verified(i % 10 ? 63 : 0, 63);
    const size_t k = p.plan_one(good, 63, false);
    require(k > 0 && rate(good, k) >= rate(good, 0), "a request alone that keeps most drafts took " + std::to_string(k) + " of 63 drafts");
}

// Paying probes after rest must wake MTP and DFlash2, while wide lookup probes stay capped at kLearn.
void wakeup_after_unpaid() {
    // 1. MTP k=3 at 16k-32k: plain 7.5 ms, 4-row verify 16.1 ms (break-even 1.15).
    {
        infer::spec::DraftPolicy p;
        for (int i = 0; i < 4; ++i) p.observe(1, 0, 0, 7.5, true);
        for (int i = 0; i < 3; ++i) p.observe(4, 3, 1, 16.1);
        infer::spec::Record r;
        r.proposer.verified(0, 3);
        r.proposer.verified(0, 3);
        require(p.plan_one(r, 3, true) == 0 && r.proposer.resting(), "two empty MTP verifies did not rest");
        while (r.proposer.resting()) r.proposer.stepped();
        require(r.proposer.probing(), "MTP did not enter probing after rest");
        for (size_t i = 0; i < 2; ++i) {
            const size_t k = p.plan_one(r, 3, true);
            require(k == 3, "MTP probe took " + std::to_string(k));
            r.proposer.verified(2, 3);
        }
        require(p.plan_one(r, 3, true) > 0 && !r.proposer.resting(), "MTP failed to wake after two paying probes (2/3 each)");
    }
    // 2. DFlash2 k=7: plain 7.4 ms, 8-row verify 24.1 ms (break-even 2.26).
    {
        infer::spec::DraftPolicy p;
        for (int i = 0; i < 4; ++i) p.observe(1, 0, 0, 7.4, true);
        for (int i = 0; i < 3; ++i) p.observe(8, 7, 1, 24.1);
        infer::spec::Record r;
        r.proposer.verified(0, 7);
        r.proposer.verified(0, 7);
        require(p.plan_one(r, 7, true) == 0 && r.proposer.resting(), "two empty DFlash2 verifies did not rest");
        while (r.proposer.resting()) r.proposer.stepped();
        require(r.proposer.probing(), "DFlash2 did not enter probing after rest");
        for (size_t i = 0; i < 2; ++i) {
            const size_t k = p.plan_one(r, 7, true);
            require(k == 7, "DFlash2 probe took " + std::to_string(k));
            r.proposer.verified(4, 7);
        }
        require(p.plan_one(r, 7, true) > 0 && !r.proposer.resting(), "DFlash2 failed to wake after two paying probes (4/7 each)");
    }
    // 3. Wide lookup (cap 63) after measuring 8 and 16 rows and resting: post-rest probe stays at most kLearn (7).
    {
        infer::spec::DraftPolicy p;
        for (int i = 0; i < 4; ++i) p.observe(1, 0, 0, 7.5, true);
        for (int i = 0; i < 3; ++i) p.observe(8, 0, 0, 18.0), p.observe(16, 0, 0, 30.0);
        infer::spec::Record r;
        r.proposer.verified(0, 7);
        r.proposer.verified(0, 7);
        require(p.plan_one(r, 63, false) == 0 && r.proposer.resting(), "two empty lookup verifies did not rest");
        while (r.proposer.resting()) r.proposer.stepped();
        require(r.proposer.probing(), "lookup did not enter probing after rest");
        const size_t pk = p.plan_one(r, 63, false);
        require(pk >= 1 && pk <= infer::spec::DraftPolicy::kLearn, "post-rest wide lookup probe took " + std::to_string(pk) + " drafts");
    }
}

// What a draft that other requests' record makes look deep may cost a request that keeps none: its first verifies are short and double as they are kept whole, and probes that do not pay rest long enough to take a small share of the time.
void cautious_drafts() {
    infer::spec::DraftPolicy p;
    std::vector<double> ms(130);
    for (size_t r = 1; r < ms.size(); ++r) ms[r] = r <= 2 ? 9.0 : 25.0 + (double)r;
    for (int i = 0; i < 4; ++i) p.observe(2, 0, 0, ms[2], true);
    infer::spec::Acceptance copies;
    for (int i = 0; i < 40; ++i) copies.verified(63, 63);
    infer::spec::Record a, b;
    std::vector<size_t> takes;
    std::vector<std::vector<double>> keeps;
    const auto next = [&] { p.plan(2, {{&a, &copies, 63, false}, {&b, &copies, 63, false}}, takes, keeps, 0.0, &ms); };
    for (const size_t want : {7, 14, 28, 56, 63}) {
        next();
        require(takes[0] == want, "a request keeping every draft took " + std::to_string(takes[0]) + " drafts, not " + std::to_string(want));
        a.proposer.verified(takes[0], takes[0]);
        const size_t rows = 2 + takes[0] + takes[1];
        for (int i = 0; i < 2; ++i) p.observe(rows, 0, 0, ms[rows], false, 2);
    }
    require(takes[1] == 7, "a request with no verify of its own took " + std::to_string(takes[1]) + " drafts on other requests' record");
    a.proposer.verified(0, 63);
    next();
    require(takes[0] <= 7, "a request took " + std::to_string(takes[0]) + " drafts after a verify that kept none");
    infer::spec::DraftPolicy alone;
    for (int i = 0; i < 4; ++i) alone.observe(1, 0, 0, 7.5, true);
    for (int i = 0; i < 3; ++i) alone.observe(8, 0, 0, 18.0), alone.observe(16, 0, 0, 30.0);
    for (const bool paid : {false, true}) {
        infer::spec::Record r;
        if (paid) r.proposer.paid();
        for (int i = 0; i < 2; ++i) r.proposer.verified(0, 7);
        // Paid or not, a source rests the span first (paid_probe_rest, lone_cold_rest).
        require(alone.plan_one(r, 63, false) == 0 && r.proposer.resting(15) && !r.proposer.resting(16), "two empty verifies of twice a plain step's time rested a source that had " + std::string(paid ? "paid" : "never paid") + " other than the span of 16");
    }
}

// A request of eight that rested drafts again after two probes it keeps whole, where the server's other requests keep theirs: its few verifies are weighed with that record rather than with an even chance.
// The rest before those probes is short there, since the drafts are likely to pay.
void rested_among_keepers() {
    infer::spec::DraftPolicy p;
    const double plain = 18.0;
    for (int i = 0; i < 4; ++i) p.observe(8, 0, 0, plain, true, 8);
    for (int i = 0; i < 6; ++i)
        for (size_t k : {2, 8, 16}) p.observe(8 + k, 0, 0, plain + 1.0 + 1.35 * (double)k, false, 8);
    infer::spec::Acceptance keepers;
    for (int i = 0; i < 100; ++i) keepers.verified(i % 20 ? 2 : 0, 2);
    std::vector<infer::spec::Record> rs(8);
    for (auto& r : rs)
        for (int i = 0; i < 20; ++i) r.proposer.verified(2, 2);
    for (int i = 0; i < 40; ++i) rs[0].proposer.verified(0, 2);
    rs[0].proposer.stepped(1000);
    std::vector<infer::spec::DraftPolicy::Ask> asks;
    for (auto& r : rs) asks.push_back({&r, &keepers, 2, false});
    std::vector<size_t> takes;
    std::vector<std::vector<double>> keeps;
    p.plan(8, asks, takes, keeps);
    require(takes[0] == 0 && takes[1] > 0 && rs[0].proposer.resting(), "a request that kept nothing of its last forty verifies drafted " + std::to_string(takes[0]) + " beside requests that keep theirs");
    require(!rs[0].proposer.resting(64), "a request beside others that keep 19 of 20 drafts rests more than 64 tokens");
    rs[0].proposer.stepped(1000);
    for (int i = 0; i < 2; ++i) {
        p.plan(8, asks, takes, keeps);
        rs[0].proposer.verified(takes[0], takes[0]);
    }
    p.plan(8, asks, takes, keeps);
    require(takes[0] > 0, "a request that kept both probes after its rest drafts nothing beside requests that keep theirs");
}

// Where passes are fed, a plain pass that was not is no plain price, and what it took past the fed pass is the next verify's, so drafts that cost four requests more than they give are left out.
// A pass held for a draft that did not come is a verify that kept nothing: it rests the source, and counts as a try and as no draft fed.
void unfed_is_the_drafts_cost() {
    infer::spec::Acceptance some;
    for (int i = 0; i < 40; ++i) some.verified(i % 5 < 3 ? 1 : 0, 2);
    const auto takes_with = [&](double unfed_ms) {
        infer::spec::DraftPolicy p;
        for (int i = 0; i < 4; ++i) p.observe(4, 0, 0, 27.0, true, 4);
        for (int i = 0; i < 6; ++i)
            for (size_t k : {2, 4}) {
                if (unfed_ms > 0) p.unfed(4, unfed_ms);
                p.observe(4 + k, 0, 0, 28.0 + 0.3 * (double)k, false, 4);
            }
        infer::spec::Record r;
        r.proposer = some;
        std::vector<infer::spec::DraftPolicy::Ask> asks{{&r, &some, 2, false}};
        std::vector<size_t> takes;
        std::vector<std::vector<double>> keeps;
        p.plan(4, asks, takes, keeps);
        return takes[0];
    };
    require(takes_with(0.0) > 0, "drafts that keep 0.6 a verify of 1.6 ms past four requests' plain pass of 27 ms were left out");
    require(takes_with(31.0) == 0, "drafts that keep 0.6 a verify were taken where each verify follows an unfed plain pass of 4 ms more than the fed one");
    infer::spec::Acceptance a;
    size_t misses = 0;
    while (!a.resting() && misses < 100) a.missed(), ++misses;
    require(misses < 20 && a.tries() == misses && a.drafted().empty(), "a source that gave no draft in " + std::to_string(misses) + " held passes does not rest, or counts drafts fed");
}

// A verify is priced by what verifies took past the plain passes of as many decoders, never as a plain pass of as many rows, so drafts that cost eight requests more than they give are left out.
void verify_apart_from_plain() {
    for (const bool pays : {false, true}) {
        infer::spec::DraftPolicy p;
        const auto plain = [](size_t decoders) { return 6.0 + 1.5 * (double)decoders; };
        for (int i = 0; i < 4; ++i)
            for (size_t d = 2; d <= 16; ++d) p.observe(d, 0, 0, plain(d), true, d);
        const double extra = pays ? 2.0 : 20.0;
        for (int i = 0; i < 4; ++i)
            for (size_t k : {2, 4}) p.observe(8 + k, 0, 0, plain(8) + extra + 0.5 * (double)k, false, 8);
        infer::spec::Acceptance prior;
        for (int i = 0; i < 40; ++i) prior.verified(i % 4 ? 2 : 1, 2);
        std::vector<infer::spec::Record> rs(2);
        for (auto& r : rs)
            for (int i = 0; i < 4; ++i) r.proposer.verified(2, 2);
        std::vector<size_t> takes;
        std::vector<std::vector<double>> keeps;
        p.plan(8, {{&rs[0], &prior, 2, false}, {&rs[1], &prior, 2, false}}, takes, keeps);
        const size_t drafts = takes[0] + takes[1];
        require((drafts > 0) == pays, "eight requests whose verify takes " + std::to_string(extra) + " ms past a plain pass drafted " + std::to_string(drafts));
    }
}

// A block drafter's chains, which take about as long at any depth, are priced by chains, and an autoregressive drafter's by chains times steps.
// Eight requests keep 9 of 10 drafts, a plain pass is 40 ms and a draft row 3.3 ms; chains of depth 1 to 5 take 29 to 45 ms, which pay as one chain and not as five steps of the depth-one chain's mean step.
void block_chain_price() {
    for (const bool block : {true, false}) {
        infer::spec::DraftPolicy p;
        for (int i = 0; i < 4; ++i) p.observe(8, 0, 0, 40.0, true, 8);
        for (int i = 0; i < 6; ++i)
            for (size_t d : {16, 32, 40}) p.observe(8 + d, 0, 0, 40.0 + 3.3 * (double)d, false, 8);
        for (int i = 0; i < 6; ++i)
            for (size_t k = 1; k <= 5; ++k) p.observe(0, k, 8, 25.0 + 4.0 * (double)k);
        infer::spec::Acceptance prior;
        for (int i = 0; i < 100; ++i) prior.verified(i % 10 ? 5 : 0, 5);
        std::vector<infer::spec::Record> rs(8);
        std::vector<infer::spec::DraftPolicy::Ask> asks;
        for (auto& r : rs) {
            for (int i = 0; i < 40; ++i) r.proposer.verified(i % 10 ? 5 : 0, 5);
            asks.push_back({&r, &prior, 5, true, !block});
        }
        std::vector<size_t> takes;
        std::vector<std::vector<double>> keeps;
        p.plan(8, asks, takes, keeps);
        size_t drafts = 0;
        for (size_t t : takes) drafts += t;
        require(block ? drafts == 40 : drafts == 0, std::string(block ? "a block drafter's" : "an autoregressive drafter's") + " eight chains drafted " + std::to_string(drafts));
    }
}

// Only actual verifies count toward the totals in generate and health, and a width probe runs but does not train the chooser.
// A new history bucket learns from a shorter one without having run any of the shorter one's drafts.
void draft_totals() {
    using namespace infer::spec;
    Record r;
    LongDraft d;
    std::vector<size_t> fed, kept;
    d.verified(r, 3, 2, 42, true);
    const double chance = r.proposer.keeps(1);
    r.proposer.measuring(true);
    d.verified(r, 2, 1, 42, true);
    r.tally(Source::proposer, fed, kept);
    require(fed == std::vector<size_t>({2, 1}) && kept == fed, "the proposer's width probe was missing from draft totals");
    require(r.proposer.tries() == 1 && r.proposer.keeps(1) == chance, "a width probe changed the proposer's chances or tries");

    r.drafted = Source::lookup;
    d.verified(r, 2, 2, 42, true);
    for (size_t b = 1; b < kMatchBuckets; ++b) {
        r.seed(b);
        require(r.lookup[b].tries() == 1 && r.lookup[b].keeps(1) == r.lookup[0].keeps(1), "a longer match lost the shorter match's estimate");
        require(r.lookup[b].drafted().empty(), "a longer match reported drafts that only the shorter match verified");
    }
    r.bucket = 3;
    r.drafting().measuring(true);
    d.verified(r, 1, 3, 42, true);
    r.seed(3);
    r.tally(Source::lookup, fed, kept);
    require(fed == std::vector<size_t>({2, 2, 1}) && kept == std::vector<size_t>({1, 0, 0}), "history draft totals counted borrowed drafts or lost the probe");
    require(r.lookup[3].reached() == std::vector<size_t>({1, 0, 0}), "the first miss of the probe reached later drafts");

    Record fresh;
    fresh.lookup[1].measuring(true);
    fresh.lookup[1].verified(1, 3);
    fresh.seed(2);
    require(!fresh.lookup[2].learned() && fresh.lookup[2].drafted().empty(), "a width probe seeded a longer match");
    fresh.lookup[0].verified(2, 2);
    fresh.seed(1);
    require(fresh.lookup[1].keeps(1) == fresh.lookup[0].keeps(1) && fresh.lookup[1].tries() == 1, "an earlier probe blocked the seed");
    require(fresh.lookup[1].kept() == std::vector<size_t>({1, 0, 0}) && fresh.lookup[1].reached() == std::vector<size_t>({1, 1, 0}) &&
            fresh.lookup[1].drafted() == std::vector<size_t>({1, 1, 1}), "seeding a bucket replaced its own probe counts");
}

// A drafter whose wide verifies do not pay probes a narrower width before resting, unless it kept nothing or already paid.
void narrow_probe() {
    const auto ms = [](size_t rows) { return rows <= 4 ? 10.0 + 3.0 * (double)rows : 22.0 + 3.5 * (double)(rows - 4); };
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 8; ++i) p.observe(1, 0, 0, 10.0, true);
    for (int i = 0; i < 3; ++i) p.observe(8, 7, 1, ms(8));
    infer::spec::Record none;
    for (int i = 0; i < 20; ++i) none.proposer.verified(0, 7);
    infer::spec::Record r;
    const size_t kept[] = {0, 1, 2, 3, 0, 1, 2, 3, 4, 5};
    for (int i = 0; i < 10; ++i)
        for (size_t n : kept) r.proposer.verified(n, 7);
    require(p.plan_one(none, 7, true) == 0, "a record whose verifies kept nothing probed a narrower width");
    size_t k = p.plan_one(r, 7, true);
    require(k >= 1 && k < 7 && !r.proposer.resting(), "a record whose verifies of 7 drafts do not pay took " + std::to_string(k) + " drafts and did not measure a narrower width");
    const size_t tries = r.proposer.tries(), fed = r.proposer.drafted()[0], kept_first = r.proposer.kept()[0];
    const double chance = r.proposer.keeps(0);
    r.proposer.verified(0, k);
    require(r.proposer.tries() == tries && r.proposer.keeps(0) == chance && !r.proposer.resting(), "a narrow probe changed the chooser's estimate");
    require(r.proposer.drafted()[0] == fed + 1 && r.proposer.kept()[0] == kept_first, "the failed narrow probe was not counted once");
    for (int i = 0; i < 2; ++i) p.observe(1 + k, k, 1, ms(1 + k));
    k = p.plan_one(r, 7, true);
    // The line from the plain step to that 22 ms verify prices 2 drafts at 18 ms, so 2 is measured once at 19 ms before the 3 that pay.
    require(k == 2 && !r.proposer.resting(), "a record with verifies of 3 drafts measured at 22 ms took " + std::to_string(k) + " drafts where the line favours 2, unmeasured");
    r.proposer.verified(0, k);
    for (int i = 0; i < 2; ++i) p.observe(1 + k, k, 1, ms(1 + k));
    k = p.plan_one(r, 7, true);
    require(k == 3 && !r.proposer.resting(), "a record with verifies of 2 and 3 drafts measured at 19 and 22 ms took " + std::to_string(k) + " drafts, not the 3 that pay");
    r.proposer.verified(3, 3);
    require(r.proposer.tries() == tries + 1 && r.proposer.drafted()[0] == fed + 3, "two probes and a paid verify should count as three verifies and one pricing sample");
    infer::spec::DraftPolicy wide;
    for (int i = 0; i < 8; ++i) wide.observe(1, 0, 0, 10.0, true);
    for (int i = 0; i < 3; ++i) wide.observe(8, 7, 1, ms(8));
    k = wide.plan_one(r, 7, true);
    require(k == 0 && r.proposer.resting(), "a record that has paid took " + std::to_string(k) + " drafts where its verifies of 7 do not pay, rather than rest");
}

// A source that paid until now rests the span, and once the probes after that rest do not pay either it rests long enough that its probes take a small share of the time, as one that never paid does.
// Flash-Next Q8_0 MTP with four requests on offset passes of one: plain 5.9 ms, 3 and 4 rows 12.5 and 15.0, chains of 2 and 3 steps 2.8 and 4.2, so a probe's two drafts cost 9.4 ms past a plain pass and its rest is about 159 tokens.
void paid_probe_rest() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(1, 0, 0, 5.9, true);
    for (int i = 0; i < 3; ++i) p.observe(3, 0, 0, 12.5), p.observe(4, 0, 0, 15.0), p.observe(0, 2, 1, 2.8), p.observe(0, 3, 1, 4.2);
    infer::spec::Record r;
    for (int i = 0; i < 5; ++i) r.proposer.verified(3, 3);
    require(p.plan_one(r, 3, true) == 3 && r.proposer.has_paid(), "a record that kept every draft of five verifies did not pay");
    for (int i = 0; i < 30; ++i) r.proposer.verified(i % 2 ? 0 : 2, 3);
    require(p.plan_one(r, 3, true) == 0 && r.proposer.resting(), "a record that keeps half its first drafts and none of its third drafted where its verifies do not pay");
    size_t rest = 0;
    while (r.proposer.resting()) r.proposer.stepped(), ++rest;
    require(rest == 16 && r.proposer.probing(), "a record that paid until now rests " + std::to_string(rest) + " tokens, not the span of 16, before its probes");
    for (int i = 0; i < 2; ++i) {
        const size_t probe = p.plan_one(r, 3, true);
        require(probe > 0, "a record whose rest ended took no probe");
        r.proposer.verified(0, probe);
    }
    require(p.plan_one(r, 3, true) == 0 && r.proposer.resting(), "a record whose probes after a rest kept nothing drafted");
    rest = 0;
    while (r.proposer.resting()) r.proposer.stepped(), ++rest;
    require(rest >= 100, "a record whose probes after a rest did not pay rests " + std::to_string(rest) + " tokens where two probes of 9.4 ms past a 5.9 ms plain pass take 2% of the time at about 159");
}

// A request that does not pay beside a source whose record keeps 9 of 10 drafts rests the whole probe share where drafts kept at that record would not pay either.
// Qwen3.6-27B Q8_0 with eight requests over two MI50s: plain 35 ms, verifies of 8 and 16 drafts 63.6 and 97 ms, so one request's two probe drafts cost 8.35 ms and its rest is about 190 tokens.
void dear_drafts_rest() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(8, 0, 0, 35.0, true, 8);
    for (int i = 0; i < 6; ++i) p.observe(16, 0, 0, 63.6, false, 8), p.observe(24, 0, 0, 97.0, false, 8);
    infer::spec::Acceptance keepers;
    for (int i = 0; i < 100; ++i) keepers.verified(i % 10 ? 2 : 0, 2);
    infer::spec::Record r;
    for (int i = 0; i < 20; ++i) r.proposer.verified(0, 2);
    std::vector<infer::spec::DraftPolicy::Ask> asks{{&r, &keepers, 2, false}};
    std::vector<size_t> takes;
    std::vector<std::vector<double>> keeps;
    p.plan(8, asks, takes, keeps);
    size_t rest = 0;
    while (r.proposer.resting()) r.proposer.stepped(), ++rest;
    require(takes[0] == 0 && rest >= 150, "a request that keeps none of its drafts took " + std::to_string(takes[0]) + " and rests " + std::to_string(rest) + " tokens where drafts kept at its source's record would not pay either");
}

// A lone block drafter whose verifies were measured only at its full width verifies a narrower width once where the line from its plain step says it pays better, so its deeper drafts that are seldom kept get a measured price.
// Qwen3.8-27B Q8_0 with DFlash2 on two MI50s: a plain step of 21 ms, a verify of 5 drafts 33 ms and its chain 7.4 ms, where drafts kept at about 0.8, 0.5, 0.2, 0.2 and 0.1 pay best at 4.
void lone_narrow_price() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(1, 0, 0, 21.0, true);
    for (int i = 0; i < 3; ++i) p.observe(6, 0, 0, 33.0), p.observe(0, 5, 1, 7.4);
    infer::spec::Record r;
    const size_t kept[] = {0, 1, 2, 3, 5, 1, 2, 0, 1, 4};
    for (int i = 0; i < 4; ++i)
        for (size_t n : kept) r.proposer.verified(n, 5);
    const size_t k = p.plan_one(r, 5, true);
    require(k >= 1 && k < 5, "a lone block drafter priced only at 5 drafts took " + std::to_string(k) + " where the line from the plain step says fewer pay better");
}

// A lone source whose second draft missed through a hard stretch, and which the plan then fed one draft a verify, takes the second again once that stretch's verifies have aged.
// Qwen4-35B-A3B Q8_0 with MTP over two MI50s at tensor width 2 (issue 1458): a plain step of 7.3 ms and verifies of 1 and 2 drafts 9.5 and 12.3 ms, so a second draft pays once kept by about 0.6 of the verifies that kept the first.
void lone_unfed_depth() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(1, 0, 0, 7.3, true);
    for (int i = 0; i < 3; ++i) p.observe(2, 0, 0, 9.5), p.observe(3, 0, 0, 12.3);
    infer::spec::Record r;
    for (int i = 0; i < 8; ++i) r.proposer.verified(1, 2);
    require(p.plan_one(r, 2, false) == 1, "a lone source that kept none of 8 second drafts took two");
    for (int i = 0; i < 128; ++i) r.proposer.verified(1, 1);
    const size_t k = p.plan_one(r, 2, false);
    require(k == 2, "a lone source whose 8 missed second drafts were followed by 128 verifies of one kept draft took " + std::to_string(k) + ", holding those misses as its second draft's chance");
}

// A lone source whose first two verifies kept nothing rests the span and then probes, as one that paid does, so a short reply whose text turns copyable drafts again within it (issue 1548).
// Qwen3.8-Flash-Next UD-Q4_K_XL with MTP over four MI50s: a plain step of 17.0 ms and a verify of 4 drafts with its chain 45.6 ms, whose two probes 2 percent would rest about 170 tokens.
void lone_cold_rest() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(1, 0, 0, 17.0, true);
    for (int i = 0; i < 2; ++i) p.observe(5, 4, 1, 45.6);
    infer::spec::Record r;
    for (int i = 0; i < 2; ++i) r.proposer.verified(0, 4);
    require(p.plan_one(r, 4, true) == 0 && r.proposer.resting(), "two empty first verifies of 4 drafts did not rest a lone source");
    size_t rest = 0;
    while (r.proposer.resting()) r.proposer.stepped(), ++rest;
    require(rest == 16 && r.proposer.probing(), "a lone source whose first two verifies kept nothing rests " + std::to_string(rest) + " tokens, not the span of 16, before its probes");
    for (int i = 0; i < 2; ++i) {
        const size_t probe = p.plan_one(r, 4, true);
        require(probe > 0, "a lone source whose first rest ended took no probe");
        r.proposer.verified(0, probe);
    }
    require(p.plan_one(r, 4, true) == 0 && r.proposer.resting(), "a lone source whose probes after its first rest kept nothing drafted");
    rest = 0;
    while (r.proposer.resting()) r.proposer.stepped(), ++rest;
    require(rest >= 100, "a lone source whose probes after its first rest kept nothing rests " + std::to_string(rest) + " tokens, not its probe share");
}

// A lone source whose probes after the span kept nothing, and whose two probes cost more than five plain steps, still drafts again within 512 tokens, the span's bound, though its probes then take more than 2% of the time.
// A plain step of 1 ms and verifies of 8 and 16 rows at 40 and 80 ms put two probe drafts at about 11 ms past it, which 2% would rest about 1100 tokens.
void lone_rest_bound() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(1, 0, 0, 1.0, true);
    for (int i = 0; i < 3; ++i) p.observe(8, 0, 0, 40.0), p.observe(16, 0, 0, 80.0);
    infer::spec::Record r;
    for (int i = 0; i < 2; ++i) r.proposer.verified(0, 7);
    require(p.plan_one(r, 63, false) == 0 && r.proposer.resting(), "two empty verifies of dear probes did not rest a lone source");
    size_t rest = 0;
    while (r.proposer.resting()) r.proposer.stepped();
    for (int i = 0; i < 2; ++i) r.proposer.verified(0, p.plan_one(r, 63, false));
    require(p.plan_one(r, 63, false) == 0 && r.proposer.resting(), "empty probes after the span did not rest a lone source");
    while (r.proposer.resting()) r.proposer.stepped(), ++rest;
    require(rest >= 256 && rest <= 512 && r.proposer.probing(), "a lone source whose probes cost about 11 plain steps rests " + std::to_string(rest) + " tokens, not 256 to 512 before its probes");
}

// A block drafter's probe pays its chain's cost a chain, and probes take at most half a percent of the time, however long the rest that gives.
// Qwen3.8-27B Q8_0 DFlash2 with eight requests over two MI50s at tensor width 2 (l25-tq27): plain 38.4 ms, verifies 4.1 ms and 3.3 a draft past it, a chain 4.06 ms and 4.96 a chain, so two probes of 19.7 ms rest about 1640 tokens.
void probe_chain_rest() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(8, 0, 0, 38.4, true, 8);
    for (int i = 0; i < 6; ++i) p.observe(16, 0, 0, 38.4 + 4.1 + 3.3 * 8, false, 8), p.observe(24, 0, 0, 38.4 + 4.1 + 3.3 * 16, false, 8);
    for (int i = 0; i < 4; ++i)
        for (size_t chains : {1, 2, 4}) p.observe(0, 5, chains, 4.06 + 4.96 * (double)chains);
    infer::spec::Record r;
    for (int i = 0; i < 20; ++i) r.proposer.verified(0, 5);
    std::vector<infer::spec::DraftPolicy::Ask> asks{{&r, nullptr, 5, true}};
    std::vector<size_t> takes;
    std::vector<std::vector<double>> keeps;
    p.plan(8, asks, takes, keeps);
    size_t rest = 0;
    while (r.proposer.resting()) r.proposer.stepped(), ++rest;
    require(takes[0] == 0 && rest >= 1400, "a block drafter that keeps nothing among eight requests took " + std::to_string(takes[0]) + " drafts and rests " + std::to_string(rest) + " tokens where probes of 19.7 ms past a 38.4 ms pass take half a percent at about 1640");
}

// Drafts whose verifies keep less than the plan's chances promised stop within a few passes, however long a record made those chances, and drafts that keep what was promised go on.
// Qwen3.8-27B Q8_0 DFlash2 with four chat requests over two MI50s at tensor width 2 (l30-p130): plain 27.8 ms, a verify of 20 drafts 93.2 ms and a block chain 18.7 ms, so five drafts a request pay from about 3.1 kept.
void kept_below_promise() {
    for (const size_t kept : {2, 5}) {
        infer::spec::DraftPolicy p;
        const auto verify_ms = [](size_t drafts) { return 27.8 + 2.8 + 3.13 * (double)drafts; };
        for (int i = 0; i < 4; ++i) p.observe(4, 0, 0, 27.8, true, 4);
        for (int i = 0; i < 4; ++i) p.observe(8, 0, 0, verify_ms(4), false, 4), p.observe(24, 0, 0, verify_ms(20), false, 4);
        for (int i = 0; i < 4; ++i)
            for (size_t chains : {1, 2, 4}) p.observe(0, 5, chains, 2.7 + 4.0 * (double)chains);
        infer::spec::Acceptance tally;
        for (int i = 0; i < 40; ++i) tally.verified(5, 5);
        std::vector<infer::spec::Record> rs(4);
        for (auto& r : rs)
            for (int i = 0; i < 10; ++i) r.proposer.verified(5, 5);
        std::vector<infer::spec::DraftPolicy::Ask> asks;
        for (auto& r : rs) asks.push_back({&r, &tally, 5, true, false});
        std::vector<size_t> takes;
        std::vector<std::vector<double>> keeps;
        size_t passes = 0;
        for (; passes < 32; ++passes) {
            p.plan(4, asks, takes, keeps);
            size_t drafts = 0;
            for (size_t t : takes) drafts += t;
            if (!drafts) break;
            for (size_t i = 0; i < rs.size(); ++i) {
                rs[i].verified(std::min(kept, takes[i]), takes[i]);
                tally.verified(std::min(kept, takes[i]), takes[i]);
            }
            p.observe(4 + drafts, 0, 0, verify_ms(drafts), false, 4);
            p.observe(0, 5, 4, 18.7);
        }
        if (kept < 5) require(passes > 0 && passes <= 4, "four requests that keep 2 of 5 drafts where 3.1 pay drafted " + std::to_string(passes) + " passes on a record that kept every draft");
        else require(passes == 32, "four requests that keep every draft stopped after " + std::to_string(passes) + " passes");
    }
}

// A plain price learned from slow first passes is measured again while drafts are taken, and a lower plain pass is taken at once, so drafts that pay only against the stale price stop.
// Flash-Next Q8_0 MTP with four requests (strata cells 5 and 10): plain passes learned at 39.1 ms and cost 34.5, a verify of four drafts 49 ms and of eight 57.
void stale_plain_price() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(4, 0, 0, 39.1, true, 4);
    for (int i = 0; i < 3; ++i) p.observe(8, 0, 0, 49.0, false, 4), p.observe(12, 0, 0, 57.0, false, 4);
    std::vector<infer::spec::Record> rs(4);
    for (auto& r : rs)
        for (int i = 0; i < 30; ++i) r.proposer.verified(i % 5 < 2 ? 1 : 0, 1);
    std::vector<infer::spec::DraftPolicy::Ask> asks;
    for (auto& r : rs) asks.push_back({&r, nullptr, 1, false});
    std::vector<size_t> takes;
    std::vector<std::vector<double>> keeps;
    const auto drafts = [&]() {
        p.plan(4, asks, takes, keeps, 0.0, nullptr, false, 0.0, true);
        size_t n = 0;
        for (size_t t : takes) n += t;
        return n;
    };
    require(drafts() == 4, "four requests keeping two of five drafts did not draft against a 39.1 ms plain price");
    size_t pass = 0;
    for (; pass < 64 && drafts(); ++pass) p.observe(8, 0, 0, 49.0, false, 4);
    require(pass < 64, "a plain price was not measured again in 64 passes that drafted");
    p.observe(4, 0, 0, 34.5, true, 4);
    for (int i = 0; i < 16; ++i) p.observe(8, 0, 0, 49.0, false, 4);
    require(drafts() == 0, "drafts that pay only against a stale plain price of 39.1 ms were taken after a plain pass of 34.5");
}

// Prompts waiting for their first pass are delayed by every millisecond a verify adds, so the price weighs each as a request that a plain pass would serve.
// Qwen3.8-27B Q8_0 DFlash2 over two MI50s at tensor width 2 as two of eight chat requests decode (l22-p27): plain 25.57 ms, 32.17 ms and 2.19 a row, a block chain 9.56 ms.
void waiting_prompts_price() {
    infer::spec::PassCost c;
    c.known = c.block = true;
    c.base_ms = 32.17, c.row_ms = 2.191, c.step_ms = 9.56, c.plain_ms = 25.57;
    const std::vector<std::vector<double>> keeps(2, {0.95, 0.90, 0.86, 0.81, 0.77});
    const std::vector<uint8_t> chained(2, 1);
    std::vector<size_t> takes;
    infer::spec::draft_depths(c, 2, keeps, takes, &chained);
    require(takes == std::vector<size_t>({5, 5}), "two requests alone that keep most drafts did not take their cap");
    infer::spec::draft_depths(c, 2, keeps, takes, &chained, 6);
    require(takes == std::vector<size_t>({0, 0}), "two requests drafted where their verify delays six waiting prompts by more than their drafts give");
}

// A rest the price gives in a pass of eight requests ends once a pass has fewer, so the last requests of a batch draft again, and a lone request's rest and one for kept drafts below break-even run their length.
void rest_ends_with_fewer_requests() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(8, 0, 0, 35.0, true, 8);
    for (int i = 0; i < 6; ++i) p.observe(16, 0, 0, 63.6, false, 8), p.observe(24, 0, 0, 97.0, false, 8);
    infer::spec::Acceptance keepers;
    for (int i = 0; i < 100; ++i) keepers.verified(i % 10 ? 2 : 0, 2);
    infer::spec::Record r;
    for (int i = 0; i < 20; ++i) r.proposer.verified(0, 2);
    std::vector<infer::spec::DraftPolicy::Ask> asks{{&r, &keepers, 2, false}};
    std::vector<size_t> takes;
    std::vector<std::vector<double>> keeps;
    p.plan(8, asks, takes, keeps);
    require(takes[0] == 0 && r.proposer.resting(), "a request that does not pay among eight did not rest");
    r.requests(8, 6);
    require(r.proposer.resting(), "a rest priced at eight requests ended in a pass of eight");
    r.requests(7);
    require(!r.proposer.resting() && !r.proposer.probing(), "a rest priced at eight requests did not end in a pass of seven, or ended into probes");
    infer::spec::Record w;
    for (int i = 0; i < 20; ++i) w.proposer.verified(0, 2);
    asks[0].record = &w;
    p.plan(4, asks, takes, keeps, 0.0, nullptr, false, 0.0, false, 4);
    w.requests(8);
    require(w.proposer.resting(), "a rest priced at four decoders and four waiting prompts ended in a pass of eight requests");
    w.requests(7);
    require(!w.proposer.resting(), "a rest priced at four decoders and four waiting prompts did not end in a pass of seven requests");
    infer::spec::Record low;
    for (int i = 0; i < 20; ++i) low.proposer.verified(0, 2);
    require(low.proposer.resting(), "kept drafts below break-even did not rest");
    low.requests(1);
    require(low.proposer.resting(), "a rest for kept drafts below break-even ended with the request count");
}

// A narrow verify cell from one decoder must not underprice wider multi-decoder verifies when extra has only one draft width.
void narrow_overlay_does_not_underprice_wide() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(1, 0, 0, 7.0, true, 1);
    for (int i = 0; i < 4; ++i) p.observe(3, 0, 0, 10.3, false, 1);
    for (int i = 0; i < 4; ++i) p.observe(4, 0, 0, 11.9, true, 4);
    for (int i = 0; i < 4; ++i) p.observe(0, 2, 1, 1.8);
    // Overlay has only the 3-row single-request verify cell; widths 4..12 are unmeasured (0).
    std::vector<double> overlay(13, 0.0);
    overlay[3] = 10.3;
    infer::spec::Acceptance prior;
    for (int i = 0; i < 40; ++i) prior.verified(2, 2);
    std::vector<infer::spec::Record> rs(2);
    for (auto& r : rs)
        for (int i = 0; i < 10; ++i) r.proposer.verified(2, 2);
    std::vector<size_t> takes;
    std::vector<std::vector<double>> keeps;
    p.plan(4, {{&rs[0], &prior, 2, true, true}, {&rs[1], &prior, 2, true, true}}, takes, keeps, 0.0, &overlay, false, 11.9, true, 4);
    require(takes[0] == 0 && takes[1] == 0, "two decoders with four waiting prompts drafted [" + std::to_string(takes[0]) + "," + std::to_string(takes[1]) + "] from a 3-row overlay cell");
}

// Lowering one concurrency's plain price must shift only that concurrency's verify extra, never another concurrency's.
void plain_drop_does_not_shift_other_decoders() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(1, 0, 0, 7.0, true, 1);
    for (int i = 0; i < 4; ++i) p.observe(3, 0, 0, 9.0, false, 1);
    for (int i = 0; i < 4; ++i) p.observe(0, 1, 1, 0.8);
    // Two decoders observe slow plain passes first (20 ms) with zero verifies, then drop to 10 ms.
    for (int i = 0; i < 4; ++i) p.observe(2, 0, 0, 20.0, true, 2);
    p.observe(2, 0, 0, 10.0, true, 2);
    for (int i = 0; i < 4; ++i) p.observe(8, 0, 0, 17.0, true, 8);
    infer::spec::Acceptance prior;
    for (int i = 0; i < 40; ++i) prior.verified(2, 2);
    std::vector<infer::spec::Record> rs(8);
    std::vector<infer::spec::DraftPolicy::Ask> asks;
    for (auto& r : rs) {
        for (int i = 0; i < 10; ++i) r.proposer.verified(2, 2);
        asks.push_back({&r, &prior, 2, true, true});
    }
    std::vector<size_t> takes;
    std::vector<std::vector<double>> keeps;
    p.plan(8, asks, takes, keeps, 0.0, nullptr, false, 0.0, true, 0);
    size_t sum = 0;
    for (size_t t : takes) sum += t;
    require(sum > 0, "eight high-acceptance decoders drafted 0 after an unrelated 2-decoder plain drop shifted extra");
}

// A rest priced while prompts waited ends once fewer prompts wait even if total requests stay equal, keeping its acceptance intact.
void waiting_rest_ends_when_prompts_finish() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(2, 0, 0, 8.7, true, 2);
    for (int i = 0; i < 4; ++i) p.observe(4, 0, 0, 13.0, false, 2), p.observe(6, 0, 0, 17.5, false, 2);
    infer::spec::Acceptance prior;
    for (int i = 0; i < 40; ++i) prior.verified(2, 2);
    infer::spec::Record r;
    for (int i = 0; i < 10; ++i) r.proposer.verified(2, 2);
    const double kept_before = r.proposer.keeps(0, prior);
    std::vector<size_t> takes;
    std::vector<std::vector<double>> keeps;
    p.plan(2, {{&r, &prior, 2, false}}, takes, keeps, 0.0, nullptr, false, 0.0, true, 6);
    require(takes[0] == 0 && r.proposer.resting(), "two decoders with six waiting prompts did not rest");
    r.requests(8, 6);
    require(r.proposer.resting(), "waiting rest ended while six prompts still waited");
    r.requests(8, 0);
    require(!r.proposer.resting() && !r.proposer.probing(), "waiting rest did not end once waiting prompts finished");
    require(std::fabs(r.proposer.keeps(0, prior) - kept_before) < 1e-9, "waiting rest wiped request acceptance");
}

// The first chain at a new width pays one-time launch costs and must not bend the chain line on its own.
// Mixing a narrow in-kernel verify (5 drafts, +10.4 ms) with a wider past-knee verify (10 drafts, +36.15 ms) must not invent a negative intercept and steepen slope into pricing out wider high-acceptance verifies.
void cross_knee_extra_does_not_steepen_slope() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(1, 0, 0, 20.7, true, 1), p.observe(2, 0, 0, 24.5, true, 2), p.observe(4, 0, 0, 28.2, true, 4);
    for (int i = 0; i < 6; ++i) p.observe(6, 0, 0, 31.1, false, 1);
    for (int i = 0; i < 3; ++i) p.observe(12, 0, 0, 60.6, false, 2);
    // Cold first verify at dec=4 (graph capture stall) must not poison shared extra_ either.
    p.observe(20, 0, 0, 140.0, false, 4);
    for (int i = 0; i < 3; ++i) p.observe(0, 5, 4, 24.0);
    infer::spec::Acceptance prior;
    for (int i = 0; i < 40; ++i) prior.verified(4, 5);
    std::vector<infer::spec::Record> rs(4);
    std::vector<infer::spec::DraftPolicy::Ask> asks;
    for (size_t i = 0; i < 4; ++i) {
        for (int j = 0; j < 6; ++j) rs[i].proposer.verified(i < 3 ? 5 : 1, 5);
        asks.push_back({&rs[i], &prior, 5, true, false});
    }
    std::vector<size_t> takes;
    std::vector<std::vector<double>> keeps;
    p.plan(4, asks, takes, keeps);
    const size_t total = takes[0] + takes[1] + takes[2] + takes[3];
    require(total >= 15, "cross-knee extra fit steepened slope and dropped 4-request drafts to " + std::to_string(total));
}

void first_chain_at_new_width_skipped() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(8, 0, 0, 17.0, true, 8);
    for (int i = 0; i < 4; ++i) p.observe(12, 0, 0, 23.0, false, 8), p.observe(16, 0, 0, 29.0, false, 8);
    for (int i = 0; i < 4; ++i) p.observe(0, 1, 1, 0.85);
    // One cold first 8-chain spikes to 6.0 ms; steady-state 8-chains cost 1.8 ms.
    p.observe(0, 1, 8, 6.0);
    infer::spec::Acceptance prior;
    for (int i = 0; i < 40; ++i) prior.verified(2, 2);
    std::vector<infer::spec::Record> rs(8);
    std::vector<infer::spec::DraftPolicy::Ask> asks;
    for (auto& r : rs) {
        for (int i = 0; i < 10; ++i) r.proposer.verified(2, 2);
        asks.push_back({&r, &prior, 2, true, true});
    }
    std::vector<size_t> takes;
    std::vector<std::vector<double>> keeps;
    p.plan(8, asks, takes, keeps, 0.0, nullptr, false, 0.0, true, 0);
    size_t sum = 0;
    for (size_t t : takes) sum += t;
    require(sum > 0, "one cold first 8-request chain stopped eight high-acceptance decoders from drafting");
}

// A width priced from its first slow passes is measured again once the plan has left it for a while, so its price follows what it costs now.
// Flash-Next Q8_0 MTP's profile arm: 4 rows learned at 39.1 ms from slow first passes and never taken again at 2 drafts, while they cost 34.5 and 3 drafts pay there.
void stale_width_price() {
    const auto ms = [](size_t rows) { return rows == 1 ? 18.4 : rows == 2 ? 24.0 : rows == 3 ? 30.2 : 34.5; };
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(1, 0, 0, ms(1), true);
    for (int i = 0; i < 3; ++i) p.observe(2, 0, 0, ms(2)), p.observe(3, 0, 0, ms(3));
    for (int i = 0; i < 5; ++i) p.observe(4, 0, 0, 39.1);
    // Of 18 verifies of 3 drafts, 14 keep the first, 10 the second and 9 the third: chances 0.78, 0.56 and 0.50.
    const size_t kept[] = {3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 1, 1, 1, 1, 0, 0, 0, 0};
    infer::spec::Record r;
    for (size_t n : kept) r.proposer.verified(n, 3);
    require(p.plan_one(r, 3, false) == 2, "4 rows priced at 39.1 ms did not leave 2 drafts the best");
    size_t round = 0, k = 2;
    for (; round < 100 && k < 3; ++round) {
        k = p.plan_one(r, 3, false);
        if (k) p.observe(1 + k, 0, 0, ms(1 + k));
        if (k) r.proposer.verified(std::min(k, kept[round % 18]), k);
    }
    require(k == 3 && p.plan_one(r, 3, false) == 3, "4 rows that cost 34.5 ms where they were priced at 39.1 were not taken again in 100 rounds");
}

// A narrower verify cell stalled above a wider one must not price the wider cell cheaper and lock onto 0-kept deeper drafts (issue 1817).
void stalled_narrow_cell_does_not_lock_wide() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(1, 0, 0, 6.0, true);
    for (int i = 0; i < 3; ++i) p.observe(8, 7, 1, 11.5);
    p.observe(2, 1, 1, 10.0);
    p.observe(2, 1, 1, 10.0);
    p.observe(3, 2, 1, 11.8);
    p.observe(3, 2, 1, 11.8);
    p.observe(4, 3, 1, 12.5);
    p.observe(4, 3, 1, 12.5);
    infer::spec::Record r;
    for (size_t i = 0; i < 114; ++i) r.proposer.verified(i % 19 == 0 ? 3 : i % 3 == 0 ? 2 : i % 4 != 3 ? 1 : 0, 7);
    r.proposer.paid();
    const size_t k = p.plan_one(r, 23, true, true);
    require(k > 0 && k <= 3, "stalled narrow cell locked step-chained drafter onto k=" + std::to_string(k) + " despite 0 kept past depth 3");
}

// Host-contention spikes on the active verify width must not drift its cell price upward until it loses to an unspiked wider width or rests (issue 1817).
void cell_median_resists_contention_spikes() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(1, 0, 0, 7.0, true);
    for (int i = 0; i < 3; ++i) p.observe(4, 3, 1, 11.8);
    // 2 drafts (3 rows) normally costs 10.2 ms, with occasional +10 ms host-contention spikes (2 of every 5 steps).
    p.observe(3, 2, 1, 10.2);
    for (int i = 0; i < 20; ++i) p.observe(3, 2, 1, (i % 5 == 1 || i % 5 == 3) ? 20.4 : 10.2);
    infer::spec::Record r;
    for (size_t i = 0; i < 114; ++i) r.proposer.verified(i % 19 == 0 ? 3 : i % 3 == 0 ? 2 : i % 4 != 3 ? 1 : 0, 3);
    r.proposer.paid();
    const size_t k = p.plan_one(r, 23, true, true);
    require(k == 2, "contention spikes drifted 3-row cell price so policy picked k=" + std::to_string(k) + " instead of 2");
}

// A step-chained drafter learns at kStepLearn (3) and probes at kExplore (2), not kLearn (7), and confirms a single-sample stalled explore cell before resting (issue 1817).
void step_chained_learns_and_probes_narrow() {
    infer::spec::DraftPolicy p;
    for (int i = 0; i < 4; ++i) p.observe(1, 0, 0, 6.0, true);
    infer::spec::Record r0;
    const size_t k0 = p.plan_one(r0, 23, true, true);
    require(k0 == 3, "step-chained initial learning took " + std::to_string(k0) + ", want 3");
    // A single startup spike on kExplore (seen==2, 1 recorded sample) must take one confirming verify rather than resting a paying drafter.
    p.observe(3, 2, 1, 20.0);
    p.observe(3, 2, 1, 20.0);
    r0.proposer.verified(2, 2);
    r0.proposer.verified(1, 2);
    const size_t kc = p.plan_one(r0, 23, true, true);
    require(kc == infer::spec::DraftPolicy::kExplore && !r0.proposer.resting(), "single startup spike on explore cell rested paying drafter (k=" + std::to_string(kc) + ")");
    // Confirming verify records the true latency (9.5 ms), so the lower-median recovers immediately.
    p.observe(3, 2, 1, 9.5);
    r0.proposer.verified(2, 2);
    const size_t kr = p.plan_one(r0, 23, true, true);
    require(kr >= 2 && !r0.proposer.resting(), "confirmed explore cell did not recover after second sample (k=" + std::to_string(kr) + ")");
    // After an unpaid rest, step-chained MTP probes at kExplore (2), not kLearn (7).
    infer::spec::Record r2;
    r2.proposer.verified(0, 2);
    r2.proposer.verified(0, 2);
    p.plan_one(r2, 23, true, true);
    while (r2.proposer.resting()) r2.proposer.stepped();
    require(r2.proposer.probing(), "step-chained record did not enter probing after rest");
    const size_t pk = p.plan_one(r2, 23, true, true);
    require(pk == infer::spec::DraftPolicy::kExplore, "step-chained post-rest probe took " + std::to_string(pk) + ", want kExplore");
}

// Production's passes on Qwen3.8-Flash-Next UD-Q4_K_XL int8, ROCm 2x2 (docs/STATUS-2026-11.md, Draft price outliers): 1 to 4 rows took 16.07, 22.03, 26.86 and 30.19 ms, a server's first pass 487 ms and one stall 273 ms.
// The first pass is not taken and the stall is bounded, so the line keeps a row's cost, and a line clamped at a slope of 0 does not give every request its cap where the table prices the widths.
void outlier_passes() {
    const double ms[] = {0, 16.07, 22.03, 26.86, 30.19};
    infer::spec::PassTimes t;
    t.pass(1, 487.0);
    for (int round = 0; round < 12; ++round)
        for (size_t rows = 1; rows <= 4; ++rows) t.pass(rows, round == 6 && rows == 2 ? 273.0 : ms[rows]);
    const infer::spec::PassCost c = t.cost();
    require(c.known && c.row_ms > 3 && c.base_ms < 16, "a first pass of 487 ms and a stall of 273 ms left the line at " + std::to_string(c.base_ms) + " ms and " + std::to_string(c.row_ms) + " ms a row");
    infer::spec::PassCost clamped;
    clamped.known = true;
    clamped.base_ms = 30;
    clamped.rows_ms = {0, ms[1], ms[2], ms[3], ms[4]};
    std::vector<size_t> takes;
    infer::spec::draft_depths(clamped, 1, {{0.3, 0.1, 0.05}}, takes);
    require(takes[0] == 0, "a line clamped at a slope of 0 took " + std::to_string(takes[0]) + " drafts that the table's widths do not pay for");
}

// Whether band 0's cell of `rows` decode rows is priced, as a pass is reconciled only then (ServiceRecord::decode_price).
bool priced(const server::PriceTable& t, size_t rows) {
    const auto it = t.decode.find({0, rows});
    return it != t.decode.end() && it->second.ms > 0;
}

// The pass cost as the scheduler gives it to the depth rule (Scheduler::propose): passes of each of `widths`, `rounds` times, taking `ms` of stage time at band 0 and `host_ms` more of the server's.
// The table prices its band's widths through PassTimes::server_ms and the line the rest; `band` is the band read.
infer::spec::PassCost table_cost(const std::function<double(size_t)>& ms, const std::vector<size_t>& widths, size_t most, double host_ms = 0, size_t band = 0, int rounds = 10) {
    server::PriceTable table;
    infer::spec::PassTimes t;
    for (int round = 0; round < rounds; ++round)
        for (size_t rows : widths) {
            server::PassWork w;
            w.decode(rows, 0);
            const double cell = priced(table, rows) ? table.decode_curve(0, rows)[rows] : 0.0;
            table.observe(w, ms(rows));
            t.pass(rows, ms(rows) + host_ms);
            if (cell > 0) t.reconcile(cell, ms(rows) + host_ms);
        }
    infer::spec::PassCost c = t.cost();
    c.rows_ms = table.decode_curve(band, most);
    for (double& x : c.rows_ms) x = t.server_ms(x);
    return c;
}

std::vector<size_t> widths_from(size_t first, size_t last, size_t skip_from = 0, size_t skip_to = 0) {
    std::vector<size_t> w;
    for (size_t r = first; r <= last; ++r)
        if (r < skip_from || r > skip_to) w.push_back(r);
    return w;
}

// A pass cost with a step, as production's Qwen3.8-Flash-Next 2x2 measured it at 128k tokens: 2.4 ms a row to 7 rows, then 10 ms more from 8 (docs/STATUS.md).
// A line through those passes prices 7 rows too dear and 9 too cheap; the price table's cells put the depth before the step, where it gives the most tokens a millisecond.
void stepped_price() {
    const double host = 1.5;
    const auto ms = [](size_t rows) { return 12.0 + 2.4 * (double)rows + (rows >= 8 ? 10.0 : 0.0); };
    const infer::spec::PassCost c = table_cost(ms, widths_from(1, 20), 20, host);
    require(c.known, "passes of 1 to 20 rows did not give a price");
    require(close_to(c.rows_ms[5], ms(5) + host, 1e-6) && close_to(c.rows_ms[9], ms(9) + host, 1e-6), "the table's stage times were not brought to the server's time");
    // Kept given the ones before at 0.95 to the 8th draft and 0.9 after: six drafts (7 rows) give the most tokens a millisecond at the stepped cost, nine at the line.
    std::vector<double> keeps(16);
    double chance = 1;
    for (size_t j = 0; j < keeps.size(); ++j) chance *= j < 8 ? 0.95 : 0.9, keeps[j] = chance;
    size_t best = 0;
    double rate = 1 / (ms(1) + host);
    for (size_t k = 1; k <= keeps.size(); ++k) {
        double tokens = 1;
        for (size_t j = 0; j < k; ++j) tokens += keeps[j];
        if (tokens / (ms(k + 1) + host) > rate) rate = tokens / (ms(k + 1) + host), best = k;
    }
    require(best == 6, "the stepped cost's best depth is not six");
    std::vector<size_t> takes;
    infer::spec::draft_depths(c, 1, {keeps}, takes);
    require(takes[0] == best, "the depth was " + std::to_string(takes[0]) + " where the measured passes give the most tokens a millisecond at six");
    infer::spec::PassCost line = c;
    line.rows_ms.clear();
    std::vector<size_t> on_line;
    infer::spec::draft_depths(line, 1, {keeps}, on_line);
    require(on_line[0] == 9, "the line's depth was " + std::to_string(on_line[0]) + ", not nine");
    // A band the table has not measured is priced by the line, so a reply crossing into a deeper band is not priced at a shallower band's cells.
    const infer::spec::PassCost deeper = table_cost(ms, widths_from(1, 20), 20, host, 1);
    infer::spec::draft_depths(deeper, 1, {keeps}, takes);
    require(takes == on_line, "an unmeasured band gave depth " + std::to_string(takes[0]) + " against " + std::to_string(on_line[0]) + " on the line");
    // Widths the table has not measured: between measured cells the line through them, never the nearest cell's price, and past the last measured the line.
    const infer::spec::PassCost gap = table_cost(ms, widths_from(1, 12, 7, 9), 16, host);
    const double between = ms(6) + host + (ms(10) - ms(6)) * 2.0 / 4.0;
    require(close_to(gap.rows_ms[8], between, 1e-6) && !close_to(infer::spec::pass_ms(gap, 8), ms(6) + host, 0.5) && !close_to(infer::spec::pass_ms(gap, 8), ms(10) + host, 0.5),
            "8 rows between measured 6 and 10 were priced " + std::to_string(infer::spec::pass_ms(gap, 8)) + ", not " + std::to_string(between));
    require(close_to(infer::spec::pass_ms(gap, 14), gap.rows_ms[12] + 2.4 * 2, 1e-9), "14 rows past the measured cells were not priced from 12 rows' price on the slope of 11 and 12 rows");
    // A line below the table's last width: past it a pass costs that width's price and the line's slope more, never less, so a draft there never looks free.
    infer::spec::PassCost low;
    low.known = true;
    low.base_ms = 1;
    low.row_ms = 0.5;
    low.rows_ms = {0, 0, 0, 30, 32, 40};
    require(close_to(infer::spec::pass_ms(low, 7), 41, 1e-12) && infer::spec::pass_ms(low, 6) > infer::spec::pass_ms(low, 5), "past the last measured width the price fell to the line");
    require(close_to(infer::spec::pass_ms(low, 2), 29.5, 1e-12) && close_to(infer::spec::pass_ms(low, 4), 32, 1e-12), "before the first measured width the price was not continued from it");
    // An unpriced width between two priced ones is priced on the line through them, never as free, so the depth rule does not take a draft there for nothing.
    infer::spec::PassCost holed;
    holed.known = true;
    holed.base_ms = 1;
    holed.row_ms = 0.5;
    holed.rows_ms = {0, 10, 0, 0, 40};
    require(close_to(infer::spec::pass_ms(holed, 2), 20, 1e-12) && close_to(infer::spec::pass_ms(holed, 3), 30, 1e-12),
            "2 and 3 rows between priced 1 and 4 were priced " + std::to_string(infer::spec::pass_ms(holed, 2)) + " and " + std::to_string(infer::spec::pass_ms(holed, 3)) + ", not 20 and 30");
    infer::spec::draft_depths(holed, 1, {{0.1}}, takes);
    require(takes[0] == 0, "a draft keeping 0.1 of a token was taken where its row doubles the pass's price");
}

// A server's stages as the scheduler prices a pass of generated rows (Scheduler::propose): each stage's price table, and the pass's server time reconciled against the price it was formed with.
struct Stages {
    std::vector<server::PriceTable> tables;
    infer::spec::PassTimes times;
    explicit Stages(size_t n) : tables(n) {}
    std::vector<double> curve(size_t most, size_t passes) const {
        std::vector<std::vector<double>> c;
        for (const auto& t : tables) c.push_back(t.decode_curve(0, most));
        return server::ServiceRecord::combine(c, passes);
    }
    // A pass of `rows` rows whose stage s takes `stage_ms(s, rows)` and the server `host_ms` more, with `passes` in rotation: a pass retires every stages' sum over the passes, never sooner than the slowest stage.
    void run(size_t rows, const std::function<double(size_t, size_t)>& stage_ms, size_t passes, double host_ms) {
        const double price = priced(tables[0], rows) ? curve(rows, passes)[rows] : 0.0;
        double slowest = 0, sum = 0;
        for (size_t s = 0; s < tables.size(); ++s) {
            server::PassWork w;
            w.decode(rows, 0);
            tables[s].observe(w, stage_ms(s, rows));
            slowest = std::max(slowest, stage_ms(s, rows));
            sum += stage_ms(s, rows);
        }
        const double took = std::max(slowest, sum / (double)passes) + host_ms;
        times.pass(rows, took);
        if (price > 0) times.reconcile(price, took);
    }
    infer::spec::PassCost cost(size_t most, size_t passes) const {
        infer::spec::PassCost c = times.cost();
        c.rows_ms = curve(most, passes);
        for (double& x : c.rows_ms) x = times.server_ms(x);
        return c;
    }
};

// A pass alone on two stages costs both in turn, and passes filling them the slowest (ServiceRecord::combine); past a stage's widest cell its two widest's slope goes on.
void lone_pass_two_stages() {
    server::PriceTable a, b;
    for (int round = 0; round < 3; ++round)
        for (size_t rows = 1; rows <= 4; ++rows) {
            server::PassWork w;
            w.decode(rows, 0);
            a.observe(w, 12.0 + (double)rows);
            if (rows != 3) b.observe(w, 13.0 + 1.5 * (double)rows);
        }
    const std::vector<std::vector<double>> c = {a.decode_curve(0, 5), b.decode_curve(0, 5)};
    const std::vector<double> alone = server::ServiceRecord::combine(c, 1), full = server::ServiceRecord::combine(c, 2);
    require(close_to(alone[2], 14.0 + 16.0, 1e-12) && close_to(full[2], 16.0, 1e-12),
            "a pass of 2 rows on two stages was priced " + std::to_string(alone[2]) + " alone and " + std::to_string(full[2]) + " beside another, not 30 and 16");
    require(close_to(alone[3], 15.0 + 17.5, 1e-12), "3 rows, priced at one stage by the line through 2 and 4, were priced " + std::to_string(alone[3]) + " alone, not 32.5");
    require(close_to(alone[5], 17.0 + 20.5, 1e-12) && close_to(full[5], 20.5, 1e-12) && alone[0] == 0, "5 rows, past each stage's widest cell, were not priced on the slope of its two widest");
}

// The server time past a pass's price is the host's, whether one pass or one a stage is in rotation, since each pass is reconciled against the price it was formed with.
// Against the slowest stage alone the offset carries the other stage's time while one pass runs, so the case tells the two apart.
void rotation_offset() {
    const double host = 1.5;
    const auto ms = [](size_t s, size_t rows) { return s ? 13.0 + 1.5 * (double)rows : 12.0 + 2.0 * (double)rows; };
    Stages st(2);
    infer::spec::PassTimes slowest;
    for (int i = 0; i < 400; ++i) {
        const size_t rows = 1 + (size_t)(i % 8), passes = i % 2 ? 2 : 1;
        double old = 0;
        for (const auto& t : st.tables) old = std::max(old, t.decode_curve(0, rows)[rows]);
        st.run(rows, ms, passes, host);
        const double took = std::max(std::max(ms(0, rows), ms(1, rows)), (ms(0, rows) + ms(1, rows)) / (double)passes) + host;
        if (old > 0) slowest.reconcile(old, took);
    }
    const double offset = st.times.server_ms(40.0) - 40.0;
    require(close_to(offset, host, 1e-9), "passes alternating 1 and 2 in rotation left " + std::to_string(offset) + " ms past their price, not the host's " + std::to_string(host));
    require(std::fabs(slowest.server_ms(40.0) - 40.0 - host) > 5, "the slowest stage's price left the host's offset too, so the case does not tell the prices apart");
}

// Production's case (docs/STATUS-2026-11.md, Draft price at depth): a lone reply verified 22 drafts every pass on two stages, the narrower widths' cells left at old stalls' prices and the plain pass's at an old dear one.
// Aged cells are priced as widths not measured, the plain width ages so a plain pass measures it again, and an aged cell's price starts again at the lesser of its next two measures, so the depth is the one the stages' costs give.
void aged_cells() {
    const double host = 1.0;
    const auto ms = [](size_t, size_t rows) { return 10.0 + 2.0 * (double)rows; };
    Stages st(2);
    for (int round = 0; round < 3; ++round)
        for (size_t rows = 1; rows <= 23; ++rows) st.run(rows, ms, 1, host);
    // Old stalls: twice, every narrower width at a price far past its cost, the plain one at 2.3 times its cost, while 23 rows kept their price.
    for (int round = 0; round < 2; ++round)
        for (size_t rows = 1; rows <= 22; ++rows) {
            for (auto& t : st.tables) {
                server::PassWork w;
                w.decode(rows, 0);
                t.observe(w, rows == 1 ? 2.3 * ms(0, rows) : 5000.0);
            }
            st.run(23, ms, 1, host);
        }
    std::vector<double> keeps(22);
    double chance = 1;
    for (double& k : keeps) chance *= 0.75, k = chance;
    std::vector<size_t> takes;
    infer::spec::draft_depths(st.cost(23, 1), 1, {keeps}, takes);
    // Each stall moves its cell's mean as twice the mean would (spec::kOutlier), so the stale cells take 4 drafts, not production's 22.
    require(takes[0] == 4, "stale cells took " + std::to_string(takes[0]) + " drafts, not the 4 their bounded stalls give (production's took 22)");
    for (uint64_t i = 0; i < server::kPriceHorizon; ++i) st.run(23, ms, 1, host);
    require(st.tables[0].decode_aged(0, 1) && st.tables[0].decode_aged(0, 10) && !st.tables[0].decode_aged(0, 23), "cells not measured for the horizon's passes did not age");
    require(st.curve(23, 1)[10] == 0, "an aged cell was priced");
    st.run(1, ms, 1, host);
    require(st.tables[1].decode_aged(0, 1), "one plain pass after its cell aged priced it alone");
    st.run(1, ms, 1, host);
    require(!st.tables[1].decode_aged(0, 1) && close_to(st.curve(23, 1)[1], 2 * ms(0, 1), 1e-9),
            "two plain passes after their cell aged priced it at " + std::to_string(st.curve(23, 1)[1]) + ", not their measure");
    require(close_to(st.curve(23, 1)[10], 2 * ms(0, 10), 1e-9), "a width between fresh cells was not priced on the line through them");
    size_t best = 0;
    double rate = 1 / (2 * ms(0, 1) + host), tokens = 1;
    for (size_t k = 1; k <= keeps.size(); ++k) {
        tokens += keeps[k - 1];
        if (tokens / (2 * ms(0, k + 1) + host) > rate) rate = tokens / (2 * ms(0, k + 1) + host), best = k;
    }
    infer::spec::draft_depths(st.cost(23, 1), 1, {keeps}, takes);
    require(best < 22 && takes[0] == best, "fresh prices took " + std::to_string(takes[0]) + " drafts, where the stages' costs give " + std::to_string(best));
    // No width is read dearer than the cheapest fresh wider cell.
    server::PriceTable t;
    for (int round = 0; round < 3; ++round)
        for (const auto& [rows, x] : std::vector<std::pair<size_t, double>>{{2, 30}, {5, 50}, {8, 40}}) {
            server::PassWork w;
            w.decode(rows, 0);
            t.observe(w, x);
        }
    const std::vector<double> c = t.decode_curve(0, 8);
    require(c[5] == 40 && c[4] == 40 && close_to(c[3], 30 + 20.0 / 3, 1e-9) && c[7] == 40, "a width was read dearer than a fresh wider cell");
}

// A verify width's first priced measure stalled on every stage, a host cache job running beside it (docs/STATUS-2026-12.md, Flash-Next serve price lockout).
// Taken alone it priced drafting out until the cell aged, so a cell is priced from the lesser of two measures and drafts resume within a few passes.
void stalled_first_price() {
    const double host = 1.0;
    const auto ms = [](size_t, size_t rows) { return 2.4 + 0.3 * (double)(rows - 1); };
    std::vector<double> keeps(8);
    double chance = 1;
    for (double& k : keeps) chance *= 0.8, k = chance;
    Stages st(2);
    for (int i = 0; i < 3; ++i) st.run(1, ms, 1, host);
    std::vector<size_t> seen(keeps.size() + 2, 0);
    size_t plain = 0;
    for (int pass = 0; pass < 40; ++pass) {
        std::vector<size_t> takes;
        infer::spec::draft_depths(st.cost(keeps.size() + 1, 1), 1, {keeps}, takes);
        const size_t rows = 1 + takes[0];
        // Each verify width's second measure, the first its cell is priced from, stalls at six times its cost.
        const bool stall = rows > 1 && ++seen[rows] == 2;
        st.run(rows, [&](size_t s, size_t r) { return (stall ? 6.0 : 1.0) * ms(s, r); }, 1, host);
        if (pass >= 10) plain += rows == 1;
    }
    require(plain <= 3, std::to_string(plain) + " of 30 passes after the stalls ran plain, where the stages' costs draft in every one");
}

// Inverted widest cells do not price the widths past them flat, which would take the widest depth (docs/SERVER.md, The price table).
void inverted_widest() {
    const double host = 1.0;
    const auto ms = [](size_t, size_t rows) { return rows == 7 ? 20.0 : 10.0 + 2.0 * (double)rows; };
    Stages st(1);
    for (int round = 0; round < 3; ++round)
        for (size_t rows = 1; rows <= 7; ++rows) st.run(rows, ms, 1, host);
    const std::vector<double> c = st.tables[0].decode_curve(0, 12);
    const double slope = (20.0 - 12.0) / 6.0;
    require(close_to(c[10], 20.0 + 3 * slope, 1e-9), "10 rows past inverted widest cells were priced " + std::to_string(c[10]) + ", not on the narrowest to widest slope");
    std::vector<double> keeps(11);
    double chance = 1;
    for (double& k : keeps) chance *= 0.75, k = chance;
    std::vector<size_t> takes;
    infer::spec::draft_depths(st.cost(12, 1), 1, {keeps}, takes);
    require(takes[0] < keeps.size(), "inverted widest cells took the widest depth, " + std::to_string(takes[0]) + " drafts");
    server::PriceTable t;
    for (int round = 0; round < 3; ++round)
        for (const auto& [rows, x] : std::vector<std::pair<size_t, double>>{{2, 30}, {5, 40}, {8, 25}}) {
            server::PassWork w;
            w.decode(rows, 0);
            t.observe(w, x);
        }
    const std::vector<double> d = t.decode_curve(0, 12);
    require(d[8] == 25 && d[9] == 0 && d[12] == 0, "widths past cells with no rising slope were priced, not left to the line");
}

// A decode cell's first measure pays its width's one-time costs, as a kernel build made on first use did for 2 rows on an MI50 (docs/STATUS.md): 1 to 4 rows cost 49, 55, 92 and 97 ms, the first 2-row pass 96.
// That pass alone must not price 2 rows, which would move a request kept at 0.6 and 0.3 from one draft to two and keep it from ever measuring 2 rows again; the next two 2-row passes price them at the lesser.
void first_measure() {
    const auto ms = [](size_t rows) { return rows == 1 ? 49.0 : rows == 2 ? 55.0 : rows == 3 ? 92.0 : 97.0; };
    const std::vector<std::vector<double>> keeps = {{0.6, 0.3, 0.15}};
    server::PriceTable table;
    infer::spec::PassTimes t;
    const auto run = [&](size_t rows, double took) {
        server::PassWork w;
        w.decode(rows, 0);
        const double cell = priced(table, rows) ? table.decode_curve(0, rows)[rows] : 0.0;
        table.observe(w, took);
        t.pass(rows, took);
        if (cell > 0) t.reconcile(cell, took);
    };
    const auto cost = [&] {
        infer::spec::PassCost c = t.cost();
        c.rows_ms = table.decode_curve(0, 4);
        for (double& x : c.rows_ms) x = t.server_ms(x);
        return c;
    };
    for (int round = 0; round < 10; ++round)
        for (size_t rows : {1, 3, 4}) run(rows, ms(rows));
    run(2, 96.0);
    std::vector<size_t> takes;
    infer::spec::draft_depths(cost(), 1, keeps, takes);
    require(takes[0] == 1, "one dear first 2-row pass moved the depth to " + std::to_string(takes[0]) + " drafts, where 1 to 4 rows at 49, 55, 92 and 97 ms give one");
    run(2, ms(2));
    require(!priced(table, 2), "a second 2-row pass priced 2 rows alone");
    run(2, 70.0);
    const infer::spec::PassCost c = cost();
    require(close_to(c.rows_ms[2], ms(2), 1e-6), "a second and third 2-row pass priced 2 rows at " + std::to_string(c.rows_ms[2]) + ", not the lesser of their 55 and 70 ms");
}

// Cheaper passes never draft shallower at equal chances: every width cheaper by one factor keeps the depth, and a cheaper row at the same fixed cost never lowers it.
// A cheaper fixed cost alone may lower it, since the drafts then pay back less of it; that is the price's point, not a fault.
void cheaper_not_shallower() {
    infer::RNG rng;
    rng.seed(7);
    const auto unit = [&]() { return (double)(rng.next() >> 11) / 9007199254740992.0; };
    const auto depth = [](const std::function<double(size_t)>& ms, const std::vector<double>& keeps) {
        std::vector<size_t> takes;
        infer::spec::draft_depths(table_cost(ms, widths_from(1, 24), 24), 1, {keeps}, takes);
        return takes[0];
    };
    for (int trial = 0; trial < 200; ++trial) {
        const double base = 5 + 30 * unit(), row = 0.5 + 4 * unit(), jump = 15 * unit();
        const size_t at = 2 + (size_t)(unit() * 20);
        const double scale = 0.5 + 0.45 * unit(), cheaper_row = row * unit();
        const auto ms = [&](size_t r) { return base + row * (double)r + (r >= at ? jump : 0.0); };
        std::vector<double> keeps(23);
        double chance = 1;
        const double a = 0.5 + 0.5 * unit(), b = 0.5 + 0.5 * unit();
        for (size_t j = 0; j < keeps.size(); ++j) chance *= j < 8 ? a : b, keeps[j] = chance;
        const size_t before = depth(ms, keeps), scaled = depth([&](size_t r) { return scale * ms(r); }, keeps);
        const size_t line = depth([&](size_t r) { return base + row * (double)r; }, keeps), cheaper = depth([&](size_t r) { return base + cheaper_row * (double)r; }, keeps);
        require(scaled == before && cheaper >= line, "cheaper passes drafted shallower: depth " + std::to_string(before) + " and " + std::to_string(scaled) + " with every width " +
                                                         std::to_string(scale) + " as dear, " + std::to_string(line) + " and " + std::to_string(cheaper) + " with a row " +
                                                         std::to_string(cheaper_row) + " ms in place of " + std::to_string(row));
    }
}

// A draft position's chance follows the verifies that reached it, a draft's depth censoring what it says of later positions (docs/SPECULATIVE.md, section 3).
// As production met it at --draft-max 63: the first verifies fed 63 drafts and missed within three, and later ones fed eight and kept them; the deep misses say nothing of position 9, so a request keeping its eight drafts is priced deeper.
void censored_depth() {
    infer::spec::Acceptance prior, own;
    for (int i = 0; i < 80; ++i) prior.verified((size_t)(i % 3), 63);
    for (int i = 0; i < 2000; ++i) prior.verified(i % 50 ? 8 : 7, 8);
    for (int i = 0; i < 200; ++i) own.verified(i % 50 ? 8 : 7, 8);
    std::vector<double> keeps(63);
    for (size_t j = 0; j < keeps.size(); ++j) keeps[j] = own.keeps(j, prior);
    infer::spec::PassCost c;
    c.known = true;
    c.base_ms = 16.7;
    c.row_ms = 3.3;
    std::vector<size_t> takes;
    infer::spec::draft_depths(c, 1, {keeps}, takes);
    require(takes[0] > 15, "a request keeping its eight drafts was held at " + std::to_string(takes[0]) + " by deep verifies that missed early");
    // A request whose drafts fall away, kept given the ones before at 0.9, 0.5 and 0.2 over verifies of three, still stops within them: a position no verify reached goes on at about 0.2, not above it.
    infer::spec::Acceptance falling;
    for (int i = 0; i < 1000; ++i) falling.verified(i % 100 < 10 ? 0 : i % 100 < 55 ? 1 : i % 100 < 91 ? 2 : 3, 3);
    for (size_t j = 0; j < keeps.size(); ++j) keeps[j] = falling.keeps(j, falling);
    // About the last hundred verifies count, and each hundred ends with the nine that kept three, so position 2's 0.2 reads as 0.239.
    require(keeps[3] < keeps[2] * 0.25, "a position past the measured ones was priced above the last measured chance");
    infer::spec::draft_depths(c, 1, {keeps}, takes);
    require(takes[0] >= 1 && takes[0] <= 3, "a request whose drafts fall away took " + std::to_string(takes[0]));
}

// A frontier set by a few early verifies relaxes (docs/SPECULATIVE.md, section 3): five verifies kept 20 drafts and missed the 21st, then 400 fed 20 and kept them all.
// Nothing feeds position 21 again, so only forgetting the early verifies moves it: its chance must come back to within 5 percent of position 20's times the conditional measured before it.
void frontier_relaxes() {
    infer::spec::Acceptance tally;
    for (int i = 0; i < 5; ++i) tally.verified(20, 21);
    for (int i = 0; i < 400; ++i) tally.verified(20, 20);
    const infer::spec::Acceptance none;
    const double at19 = none.keeps(18, tally), at20 = none.keeps(19, tally), at21 = none.keeps(20, tally);
    require(at21 >= 0.95 * at20 * (at20 / at19), "position 21 stayed at " + std::to_string(at21 / at20) + " of position 20 after 400 verifies kept every draft up to it");
}

// Verifies in a loop at a price of `base_ms` and `row_ms` a row: each feeds the depth draft_depths takes and keeps each draft by `truth`, its chance given the ones before.
// It starts after the verifies `before` gives as (kept, fed), and gives the depth each verify fed.
std::vector<size_t> closed_loop(const std::vector<double>& truth, size_t verifies, uint64_t seed, const std::vector<std::pair<size_t, size_t>>& before,
                                double base_ms = 16.7, double row_ms = 3.3) {
    infer::spec::Acceptance own, server;
    for (const auto& b : before) own.verified(b.first, b.second), server.verified(b.first, b.second);
    infer::spec::PassCost c;
    c.known = true;
    c.base_ms = base_ms;
    c.row_ms = row_ms;
    infer::RNG rng = seeded(seed);
    std::vector<std::vector<double>> keeps(1, std::vector<double>(truth.size()));
    std::vector<size_t> takes, fed;
    for (size_t v = 0; v < verifies; ++v) {
        for (size_t j = 0; j < truth.size(); ++j) keeps[0][j] = own.keeps(j, server);
        infer::spec::draft_depths(c, 1, keeps, takes);
        size_t kept = 0;
        while (kept < takes[0] && rng.unit() < truth[kept]) ++kept;
        own.verified(kept, takes[0]);
        server.verified(kept, takes[0]);
        fed.push_back(takes[0]);
    }
    return fed;
}

// The frontier over eight seeds: kept at 0.99 everywhere, the depth passes 21 within 400 verifies (301 to 343 measured).
// With position 21 truly kept at 0.2, at most 40 of 2000 verifies feed it (12 to 17 measured).
void frontier_loop() {
    const std::vector<std::pair<size_t, size_t>> early(5, {20, 21});
    std::vector<double> truth(infer::spec::kVerifyRows - 1, 0.99);
    for (uint64_t seed = 1; seed <= 8; ++seed) {
        const std::vector<size_t> fed = closed_loop(truth, 400, seed, early);
        require(std::any_of(fed.begin(), fed.end(), [](size_t k) { return k > 21; }), "a depth kept at 0.99 everywhere stayed within 21 for 400 verifies after five early misses at 21");
    }
    truth[20] = 0.2;
    for (uint64_t seed = 1; seed <= 8; ++seed) {
        const std::vector<size_t> fed = closed_loop(truth, 2000, seed, early);
        const size_t feeding = (size_t)std::count_if(fed.begin(), fed.end(), [](size_t k) { return k > 20; });
        require(feeding <= 40, std::to_string(feeding) + " of 2000 verifies fed position 21, which is kept at 0.2");
    }
}

// The depth that gives the most tokens a millisecond at the price, where position j is kept with the product of truth up to j.
size_t best_depth(const std::vector<double>& truth, double base_ms, double row_ms) {
    double chance = 1, tokens = 1, best = 1 / (base_ms + row_ms);
    size_t depth = 0;
    for (size_t k = 1; k <= truth.size(); ++k) {
        chance *= truth[k - 1];
        tokens += chance;
        const double rate = tokens / (base_ms + row_ms * (double)(k + 1));
        if (rate > best) best = rate, depth = k;
    }
    return depth;
}

// On code edits a draft that survived to a position is usually inside a long copy, so the chance of keeping it given the ones before rises with depth: 0.8 at the first, 0.99 from the 20th.
// At a price where 63 drafts give the most tokens a millisecond, the depth opens to 63 from a fresh start and, after 300 verifies that missed within three, within 200 verifies (60 to 128 measured), and stays there.
void rising_loop() {
    std::vector<double> truth(infer::spec::kVerifyRows - 1);
    for (size_t j = 0; j < truth.size(); ++j) truth[j] = 0.8 + 0.19 * (double)std::min<size_t>(j, 19) / 19.0;
    const double base = 30, row = 0.1;
    require(best_depth(truth, base, row) == 63, "the rising profile's best depth at its price is not 63");
    std::vector<std::pair<size_t, size_t>> shorts;
    for (int i = 0; i < 300; ++i) shorts.push_back({(size_t)(i % 3), 3});
    for (int start = 0; start < 2; ++start)
        for (uint64_t seed = 1; seed <= 4; ++seed) {
            const std::vector<size_t> fed = closed_loop(truth, 1000, seed, start ? shorts : std::vector<std::pair<size_t, size_t>>{}, base, row);
            const size_t first = (size_t)(std::find_if(fed.begin(), fed.end(), [](size_t k) { return k >= 63; }) - fed.begin());
            const size_t deep = (size_t)std::count_if(fed.begin() + 500, fed.end(), [](size_t k) { return k >= 63; });
            require(first <= (start ? 200u : 0u) && deep >= 475, "a rising profile opened to 63 at verify " + std::to_string(first) + " and held it in " + std::to_string(deep) + " of the last 500");
        }
}

// Each bucket prices from its own verifies, at censored_depth's price: 0.97 a position (32+ on production's reruns) stays within 26 in 9 of 10 verifies.
// 0.998 a position (its verbatim copies) takes 60 or more in two of three (225 of 300 on the worst seed measured).
void bucket_depths() {
    const std::vector<double> mixed(infer::spec::kVerifyRows - 1, 0.97), copies(infer::spec::kVerifyRows - 1, 0.998);
    for (uint64_t seed = 1; seed <= 4; ++seed) {
        const std::vector<size_t> a = closed_loop(mixed, 600, seed, {}), b = closed_loop(copies, 600, seed, {});
        const size_t a_shallow = (size_t)std::count_if(a.begin() + 300, a.end(), [](size_t k) { return k <= 26; });
        const size_t b_deep = (size_t)std::count_if(b.begin() + 300, b.end(), [](size_t k) { return k >= 60; });
        require(a_shallow >= 270 && b_deep >= 200, "of the last 300 verifies, " + std::to_string(a_shallow) + " at 0.97 a position stayed within 26 and " + std::to_string(b_deep) + " at 0.998 took 60 or more");
    }
}

// The additive penalties of the compatible APIs, subtracted from a seen token's score before the temperature: presence once however often the token was seen, frequency once for each time.
infer::Sampling settings(float temp, int top_k, float top_p) {
    infer::Sampling s;
    s.temp = temp;
    s.top_k = top_k;
    s.top_p = top_p;
    return s;
}

uint32_t pick(const std::vector<float>& logits, const infer::Sampling& s, const std::vector<uint32_t>& gen = no_history, uint64_t seed = 1) {
    infer::RNG rng;
    rng.seed(seed);
    return infer::sample(logits.data(), logits.size(), s, -1, gen, rng);
}

std::vector<int> counts_of(const std::vector<float>& logits, const infer::Sampling& s, const std::vector<uint32_t>& gen, uint64_t seed) {
    infer::RNG rng;
    rng.seed(seed);
    std::vector<int> n(logits.size(), 0);
    for (int i = 0; i < draws; i++) n[infer::sample(logits.data(), logits.size(), s, -1, gen, rng)]++;
    return n;
}

void additive_penalties() {
    const std::vector<float> row = {3.0f, 2.5f, 0.0f};
    infer::Sampling s = settings(0.0f, 40, 1.0f);
    s.presence_penalty = 0.6f;
    require(pick(row, s, {0}) == 1, "a presence penalty did not lower a seen leader");
    require(pick(row, s, {0, 0, 0}) == 1, "a presence penalty of 0.6 on a token seen three times did not lower it");
    s.presence_penalty = 0.4f;
    require(pick(row, s, {0, 0, 0}) == 0, "a presence penalty was taken once for each time the token was seen");
    require(pick(row, s, {}) == 0, "a presence penalty lowered a token not seen");
    s.presence_penalty = 0.0f;
    s.frequency_penalty = 0.2f;
    require(pick(row, s, {0, 0, 0}) == 1, "a frequency penalty of 0.2 on a token seen three times did not take 0.6");
    require(pick(row, s, {0}) == 0, "a frequency penalty of 0.2 on a token seen once took more than 0.2");
    s.frequency_penalty = 0.1f;
    require(pick(row, s, {0, 0, 0}) == 0, "a frequency penalty took more than once for each time");
    // A negative penalty favors a seen token.
    s.frequency_penalty = 0.0f;
    s.presence_penalty = -1.0f;
    require(pick({1.0f, 1.5f, 0.0f}, s, {0}) == 0, "a negative presence penalty did not raise a seen token");
    // It is subtracted from the score before the temperature, and beside the repetition penalty, which is applied first: 3 / 2 - 0.4 is 1.1 against 1.5.
    s = settings(0.0f, 40, 1.0f);
    s.penalty = 2.0f;
    s.presence_penalty = 0.4f;
    require(pick({3.0f, 1.2f, 0.0f}, s, {0}) == 1, "the additive penalty was not taken from the repetition-penalized score");
    require(pick({3.0f, 1.0f, 0.0f}, s, {0}) == 0, "the additive penalty took more than its amount");
    // Drawn at temperature 2, the scores 0 and 1 with a presence penalty of 1 on the second are the softmax of 0 and 0.
    const std::vector<float> pair = {0.0f, 1.0f};
    s = settings(2.0f, 0, 1.0f);
    s.presence_penalty = 1.0f;
    fits("a presence penalty before the temperature", counts_of(pair, s, {1}, 9), {0.5, 0.5});
    // Neutral values are no penalty: the draws and the generator's state are those of the call without the three.
    for (uint64_t seed = 1; seed < 40; seed++) {
        infer::RNG a = seeded(seed), b = seeded(seed);
        const std::vector<float> logits = scores(300, 0, seed);
        const std::vector<uint32_t> gen = {1, 2, 2, 7};
        infer::Sampling n = settings(0.8f, 40, 0.95f);
        n.penalty = 1.2f;
        const uint32_t x = infer::sample(logits.data(), logits.size(), n, -1, gen, a);
        const uint32_t y = infer::sample(logits.data(), logits.size(), 0.8f, 40, 0.95f, 1.2f, gen, b, -1);
        require(x == y && a.s == b.s, "neutral additive penalties and min_p changed a draw");
    }
}

// min_p keeps the tokens whose probability, at the temperature, is at least min_p times the likeliest token's, after top-k and top-p.
void min_p() {
    const std::vector<float> logits = {0.0f, 1.2f, -1.0f, 1.7f, -0.5f};
    infer::Sampling s = settings(1.0f, 0, 1.0f);
    // Against the likeliest, id 3, the others weigh 0.607, 0.183, 0.111 and 0.067 at temperature 1.
    s.min_p = 0.5f;
    fits("min_p 0.5", counts_of(logits, s, no_history, 11), softmax(logits, 1.0, {3, 1}));
    s.min_p = 0.15f;
    fits("min_p 0.15", counts_of(logits, s, no_history, 12), softmax(logits, 1.0, {3, 1, 0}));
    // At temperature 2 the weights are their square roots, 0.78, 0.43, 0.33 and 0.26, so the same 0.4 keeps three where temperature 1 keeps two.
    s = settings(2.0f, 0, 1.0f);
    s.min_p = 0.4f;
    fits("min_p 0.4 at temperature 2", counts_of(logits, s, no_history, 13), softmax(logits, 2.0, {3, 1, 0}));
    s = settings(1.0f, 0, 1.0f);
    s.min_p = 0.4f;
    fits("min_p 0.4 at temperature 1", counts_of(logits, s, no_history, 14), softmax(logits, 1.0, {3, 1}));
    // After top-k and top-p: top_k 2 with min_p 0.15 keeps the two best; a nucleus of 0.65 keeps two and min_p 0.7 cuts the second.
    s = settings(1.0f, 2, 1.0f);
    s.min_p = 0.15f;
    fits("top_k 2 with min_p 0.15", counts_of(logits, s, no_history, 15), softmax(logits, 1.0, {3, 1}));
    s = settings(1.0f, 0, 0.65f);
    s.min_p = 0.7f;
    fits("top_p 0.65 with min_p 0.7", counts_of(logits, s, no_history, 16), softmax(logits, 1.0, {3}));
    // min_p 1 keeps the likeliest token alone, whatever the temperature, and a tie keeps both.
    s = settings(5.0f, 40, 0.95f);
    s.min_p = 1.0f;
    for (uint64_t seed = 1; seed < 20; seed++) require(pick(logits, s, no_history, seed) == 3, "min_p 1 drew a token below the likeliest");
    fits("min_p 1 on a tie", counts_of({2.0f, 2.0f, 1.0f}, s, no_history, 17), {0.5, 0.5, 0.0});
    // A masked leader leaves the next best as the likeliest.
    infer::RNG rng = seeded(3);
    s = settings(1.0f, 0, 1.0f);
    s.min_p = 1.0f;
    s.ignore_eos = true;
    for (int i = 0; i < 20; i++) require(infer::sample(logits.data(), logits.size(), s, 3, no_history, rng) == 1, "min_p ranked the masked token");
}

// A history draft whose match opens a bucket no verify has reached starts from the next shorter bucket's record (spec::Record::seed, through spec::lookup_first), so a verbatim copy drafts at that bucket's depth from its first verify.
// A bucket with verifies of its own keeps them.
void seeded_bucket() {
    infer::spec::Record own, server;
    for (int i = 0; i < 300; ++i) {
        own.lookup[2].verified(i % 50 ? 63 : 62, 63);
        server.lookup[2].verified(i % 50 ? 63 : 62, 63);
    }
    own.lookup[1].verified(0, 3);
    std::vector<uint32_t> history(200);
    for (size_t i = 0; i < history.size(); ++i) history[i] = (uint32_t)(1000 + i);
    history.insert(history.end(), history.begin(), history.begin() + 150);
    std::vector<uint32_t> out;
    const size_t k = infer::spec::lookup_first(own, 63, 1000, 1000, 63, history, out);
    require(k == 63 && own.drafted == infer::spec::Source::lookup && own.bucket == 3, "a copy of 150 tokens drafted " + std::to_string(k) + " in bucket " + std::to_string(own.bucket));
    server.seed(3);
    std::vector<double> keeps(63);
    for (size_t j = 0; j < keeps.size(); ++j) keeps[j] = own.lookup[3].keeps(j, server.lookup[3]);
    infer::spec::PassCost c;
    c.known = true;
    c.base_ms = 16.7;
    c.row_ms = 3.3;
    std::vector<size_t> takes;
    infer::spec::draft_depths(c, 1, {keeps}, takes);
    require(takes[0] == 63, "a copy's first verify in a fresh bucket took " + std::to_string(takes[0]) + " drafts beside a shorter bucket's 63");
    own.seed(1);
    require(own.lookup[1].drafted().size() == 3 && own.lookup[1].kept()[0] == 0, "a bucket with a verify of its own was seeded over");
}

// A device whose submissions read as retired only when the test opens it, each held 3 ms by its timestamps.
struct HeldDevice : backend::CpuBackend {
    std::atomic<bool> open{true};
    bool done(backend::Ticket) noexcept override { return open.load(); }
    double busy_ms(backend::Ticket, backend::Ticket) override { return 3.0; }
};

// A stage seen retired late is measured from its device's time, and a pass's later stage waits for its earlier one, whose end it starts from (ServiceRecord::measure).
void device_stage_end() {
    using Clock = std::chrono::steady_clock;
    HeldDevice d0, d1;
    server::ServiceRecord record(2);
    server::PassWork w;
    w.decode(1, 0);
    const auto post = [&](uint64_t pass, size_t s, backend::Backend* b, backend::Ticket t) {
        const Clock::time_point now = Clock::now();
        record.post({pass, s, w, 0.0, now, now, 0.0, 0.0, b, t - 1, t});
    };
    const auto measured = [&](size_t s, uint64_t n) {
        for (int i = 0; i < 2000 && record.snapshot().stages[s].passes < n; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return record.snapshot().stages[s].passes;
    };
    post(1, 0, &d0, 1);
    post(1, 1, &d1, 1);
    require(measured(1, 1) == 1, "the first pass's stages were not measured");
    d0.open = false;
    post(2, 0, &d0, 2);
    post(2, 1, &d1, 2);
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    require(record.snapshot().stages[1].passes == 1, "a pass's last stage was measured before its first");
    d0.open = true;
    require(measured(1, 2) == 2, "the second pass's last stage was not measured");
    const auto snap = record.snapshot();
    const double s0 = snap.stages[0].recent.back().measured_ms, s1 = snap.stages[1].recent.back().measured_ms;
    require(s0 >= 3.0 && s0 < 30.0, "a stage seen retired 60 ms late measured " + std::to_string(s0) + " ms, not its device's 3");
    require(s1 >= 3.0 && s1 < 30.0, "the stage after it measured " + std::to_string(s1) + " ms from its upstream's poll");
}

// On a split that is not pipelined a stage's device works after its host did: a stage of 20 ms of recording whose device then ends 30 ms later is measured to that end, not at the longer of the two (ServiceRecord::to_end).
void stage_to_end() {
    using Clock = std::chrono::steady_clock;
    for (const bool to_end : {false, true}) {
        HeldDevice d;
        d.open = false;
        server::ServiceRecord record(1);
        record.to_end = to_end;
        server::PassWork w;
        w.decode(1, 0);
        const Clock::time_point now = Clock::now();
        record.post({1, 0, w, 0.0, now - std::chrono::milliseconds(20), now, 0.0, 0.0, &d, 0, 1});
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        d.open = true;
        for (int i = 0; i < 2000 && !record.snapshot().stages[0].passes; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const auto stage = record.snapshot().stages[0];
        require(stage.passes == 1, "the stage was not measured");
        const double ms = stage.recent.back().measured_ms;
        require(to_end ? ms >= 50.0 : ms >= 20.0 && ms < 30.0, "a stage of 20 ms recorded and 30 ms more on its device measured " + std::to_string(ms) + " ms" + (to_end ? " to its end" : ""));
    }
}

// A device whose submissions read as retired at once, each ticket's work 10 ms by its timestamps.
struct TimedDevice : backend::CpuBackend {
    bool done(backend::Ticket) noexcept override { return true; }
    double busy_ms(backend::Ticket a, backend::Ticket b) override { return 10.0 * (double)(b - a); }
};

// A replies' pass recorded between a chunk's groups retires inside the chunk's stage: the chunk is still measured at its groups' device time, not at what is left after that pass (ServiceRecord::measure).
void stage_cut_in() {
    using Clock = std::chrono::steady_clock;
    TimedDevice d;
    server::ServiceRecord record(1);
    server::PassWork reply, chunk;
    reply.decode(1, 0);
    chunk.chunk(0, 64, 0);
    const auto measured = [&](uint64_t n) {
        for (int i = 0; i < 2000 && record.snapshot().stages[0].passes < n; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return record.snapshot().stages[0].passes;
    };
    const Clock::time_point now = Clock::now();
    // The chunk's recording began 40 ms ago and the reply's 10 ms ago; the reply, posted between the chunk's groups, is seen first.
    record.post({2, 0, reply, 0.0, now - std::chrono::milliseconds(10), now, 0.0, 0.0, &d, 3, 4});
    require(measured(1) == 1, "the reply's stage was not measured");
    // The chunk is posted late; its recording ends at the stamp it was given, so the host delay stays out of its time.
    std::this_thread::sleep_for(std::chrono::milliseconds(35));
    record.post({1, 0, chunk, 0.0, now - std::chrono::milliseconds(40), now, 0.0, 0.0, &d, 2, 6, {{2, 3}, {4, 6}}});
    require(measured(2) == 2, "the chunk's stage was not measured");
    const auto snap = record.snapshot();
    const double reply_ms = snap.stages[0].recent.front().measured_ms, chunk_ms = snap.stages[0].recent.back().measured_ms;
    require(reply_ms >= 10.0 && reply_ms < 30.0, "the reply's stage measured " + std::to_string(reply_ms) + " ms, not its device's 10");
    require(chunk_ms >= 30.0 && chunk_ms < 60.0, "a chunk's stage with a reply retired inside it measured " + std::to_string(chunk_ms) + " ms, not its groups' 30");
}

// A device that keeps no time for the work up to its fourth ticket, as a ring of tickets does once later work took its slots.
struct ForgetfulDevice : TimedDevice {
    double busy_ms(backend::Ticket a, backend::Ticket b) override { return a < 4 ? -1.0 : TimedDevice::busy_ms(a, b); }
};

// A stage in groups with one group's time gone has no device time: it is reported to its end, from its recording's start where a pass was let into it, and that one is priced by nothing (ServiceRecord::measure).
// The price of the others leaves out the waits inside their time, and none that ended while the pass before still ran.
void stage_group_lost() {
    using Clock = std::chrono::steady_clock;
    enum class Case { Alone, Behind, LetIn };
    std::string wrong;
    for (const Case c : {Case::Alone, Case::Behind, Case::LetIn}) {
        ForgetfulDevice d;
        server::ServiceRecord record(1);
        server::PassWork reply, chunk;
        reply.decode(1, 0);
        chunk.chunk(0, 64, 0);
        const auto measured = [&](uint64_t n) {
            for (int i = 0; i < 2000 && record.snapshot().stages[0].passes < n; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return record.snapshot().stages[0].passes;
        };
        // The chunk's recording began 60 ms ago and took 40, of which 35 waited on lookup rows.
        const Clock::time_point now = Clock::now(), begun = now - std::chrono::milliseconds(60), recorded = now - std::chrono::milliseconds(20);
        if (c != Case::Alone) {
            // The reply's 10 ms end as the chunk's recording does where it ran before the chunk, and now where it was let in.
            const Clock::time_point end = c == Case::Behind ? recorded : now;
            record.post({2, 0, reply, 0.0, end - std::chrono::milliseconds(10), end, 0.0, 0.0, &d, 4, 5});
            require(measured(1) == 1, "the reply's stage was not measured");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        // Groups of 10 ms, whose time is gone, and of 20 ms.
        record.post({1, 0, chunk, 50.0, begun, recorded, 35.0, 0.0, &d, 3, 7, {{3, 4}, {5, 7}}, nullptr, 0, c != Case::LetIn});
        const uint64_t passes = c == Case::Alone ? 1 : 2;
        require(measured(passes) == passes, "the chunk's stage was not measured");
        const auto stage = record.snapshot().stages[0];
        const double ms = stage.recent.back().measured_ms, least = c == Case::Behind ? 25.0 : 65.0;
        const bool unpriced = stage.prices.chunks.empty();
        const double price = unpriced ? -1.0 : stage.prices.chunks.begin()->second.last_ms;
        const double waited = c == Case::Alone ? 35.0 : 0.0;
        const bool price_ok = c == Case::LetIn ? unpriced : !unpriced && std::abs(ms - waited - price) < 0.01;
        const uint64_t predicted = c == Case::LetIn ? 0 : 1;
        if (ms >= least && price_ok && stage.predicted == predicted) continue;
        wrong += std::string(wrong.empty() ? "" : "; ") + "a chunk's stage with a group's time gone, " + (c == Case::Alone ? "alone" : c == Case::Behind ? "behind a reply" : "a reply let in") + ", was reported at " +
                 std::to_string(ms) + " ms, not at " + std::to_string(least) + " and more, priced at " + std::to_string(price) + " and compared with " + std::to_string(stage.predicted) + " predictions";
    }
    require(wrong.empty(), wrong);
}

// A stage's recording that waited on lookup rows is priced without the wait, which a read from a file stretched, while the time reported keeps it (ServiceRecord::measure).
void price_without_waits() {
    using Clock = std::chrono::steady_clock;
    HeldDevice d;
    server::ServiceRecord record(1);
    server::PassWork w;
    w.decode(1, 0);
    const Clock::time_point now = Clock::now();
    record.post({1, 0, w, 0.0, now - std::chrono::milliseconds(40), now, 35.0, 0.0, &d, 0, 1});
    for (int i = 0; i < 2000 && record.snapshot().stages[0].passes < 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const auto snap = record.snapshot();
    const double whole = snap.stages[0].recent.back().measured_ms, price = snap.stages[0].prices.decode.at({0, 1}).last_ms;
    require(whole >= 40.0, "a stage that waited 35 of its 40 ms on lookup rows reported " + std::to_string(whole) + " ms, not its whole time");
    require(price >= 3.0 && price < 15.0, "a stage that waited 35 of its 40 ms on lookup rows was priced at " + std::to_string(price) + " ms, not its 5 without the wait");
}

int main() {
    try {
        temperature_zero();
        penalty();
        additive_penalties();
        min_p();
        top_k();
        top_p();
        temperature();
        seeds();
        masked();
        unusable_rows();
        against_reference();
        vector_scans();
        acceptance();
        acceptance_rest();
        round_price();
        coupled_step_chain();
        unknown_depth();
        explore_depth();
        widest_depth();
        alone_price();
        wakeup_after_unpaid();
        cautious_drafts();
        verify_apart_from_plain();
        block_chain_price();
        rested_among_keepers();
        unfed_is_the_drafts_cost();
        draft_totals();
        narrow_probe();
        paid_probe_rest();
        dear_drafts_rest();
        probe_chain_rest();
        lone_rest_bound();
        lone_cold_rest();
        lone_narrow_price();
        lone_unfed_depth();
        stale_plain_price();
        kept_below_promise();
        waiting_prompts_price();
        rest_ends_with_fewer_requests();
        narrow_overlay_does_not_underprice_wide();
        plain_drop_does_not_shift_other_decoders();
        waiting_rest_ends_when_prompts_finish();
        first_chain_at_new_width_skipped();
        cross_knee_extra_does_not_steepen_slope();
        stale_width_price();
        stalled_narrow_cell_does_not_lock_wide();
        cell_median_resists_contention_spikes();
        step_chained_learns_and_probes_narrow();
        pass_price();
        censored_depth();
        outlier_passes();
        stepped_price();
        first_measure();
        lone_pass_two_stages();
        rotation_offset();
        aged_cells();
        stalled_first_price();
        price_without_waits();
        inverted_widest();
        cheaper_not_shallower();
        frontier_relaxes();
        frontier_loop();
        rising_loop();
        bucket_depths();
        seeded_bucket();
        device_stage_end();
        stage_to_end();
        stage_cut_in();
        stage_group_lost();
        std::cout << "sampler: " << checks << " checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
