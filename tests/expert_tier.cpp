// backend::ExpertTier through ExpertRing::Copy: a later pull of a kept expert reads no file bytes, a hot expert outranks a newer cold one, and a device that pins frames reads them in place.
// A shrink frees only frames nothing holds, the load's warm frames serve a first pull, and the load warms the routing profile's most picked, the cards' own only with room past every other.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <future>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <new>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <set>
#include <string>
#include <thread>
#include <typeinfo>
#include <vector>

#include "backends/cpu/cpu_backend.hpp"
#include "backends/expert_ring.hpp"
#include "backends/expert_tier.hpp"
#include "core/job_threads.hpp"
#include "format/file_reader.hpp"
#include "count_picks.hpp"
#include "cut_reads.hpp"

// Whether this thread's allocations fail, for the calls that must end a pass with no memory left.
thread_local bool no_memory = false;
// Called once by this thread's next allocation, so a check can stop a call where it holds a lock.
thread_local const std::function<void()>* at_allocation = nullptr;
void* operator new(std::size_t n) {
    if (at_allocation) (*std::exchange(at_allocation, nullptr))();
    if (void* const p = no_memory ? nullptr : std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
// std::stable_sort takes its buffer by this one and gives it to the delete below, so an address check needs both from malloc.
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return no_memory ? nullptr : std::malloc(n ? n : 1); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

int checks = 0;

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

using Ring = backend::ExpertRing;
// The source of a step of `rows` rows of one prompt.
Ring::Source source(const backend::ExpertSlots& c, size_t rows, backend::HeldStep held = backend::HeldStep::none, uint64_t pass = 0, const backend::ExpertShare& share = {}) { return Ring::source(c, rows, Ring::adds_of(rows, {}), held, pass, share); }

// One wave's copy from its begin to its end, with no other beside it.
size_t copy_wave(const Ring::Source& s, uint32_t* pairs, size_t n, uint8_t* const ring[3], size_t base, core::JobThreads& pool, Ring::Held& held, Ring::Paths& paths, Ring::Landing* landing = nullptr) {
    Ring::Links links;
    Ring::Copy c(s, pairs, n, ring, base, pool, held, links, landing);
    c.begin();
    c.rest();
    return c.end(paths);
}

// Picks before a check starts, by expert, of `rows` rows in all, the rest of them the last expert's: a layer's needs are shares of its picks, so layers of as many rows compare by the rows that picked an expert.
std::vector<double> of_rows(std::vector<double> before, double rows = 64) {
    before.back() += rows - std::accumulate(before.begin(), before.end(), 0.0);
    return before;
}

// The counts a tier hears, a base before it since its planner reads them until the tier has gone.
struct Heard {
    std::vector<std::vector<uint32_t>> picked;
};
// The tier with each layer's table of picks, as its card would keep it (ExpertSlots::picks): a wave a test takes itself is a step of one more row of the shared request picking each of its experts.
struct Tier : Heard, backend::ExpertTier {
    using backend::ExpertTier::ExpertTier;
    uint32_t add_layer(size_t n_expert, size_t slots, const backend::ExpertShape& shape, const std::vector<uint32_t>& cards, const std::vector<double>& before, size_t pool = ~size_t(0), const std::vector<uint32_t>& dealt = {}, size_t members = 1) {
        const uint32_t l = backend::ExpertTier::add_layer(n_expert, slots, shape, cards, {}, pool, dealt, 1, members);
        picked.emplace_back(backend::ExpertSlots::turn_words(n_expert), 0u);
        heard_from(l, picked.back().data());
        // `before`: the rows that picked each expert before the test starts.
        for (size_t e = 0; e < before.size(); ++e) add(l, 0, uint32_t(e), before[e], false);
        if (!before.empty()) needs(l);
        return l;
    }
    // `rows` rows of request `row` picked expert `e`, a reply's unless `reply` is false, told as their step is recorded and then counted.
    void add(uint32_t layer, uint32_t row, uint32_t e, double rows, bool reply = true) {
        Rows of[1 + backend::kExpertTurns];
        const uint32_t adds = uint32_t(std::lround(rows * kPick));
        of[row] = {adds, reply ? uint64_t(std::lround(rows)) : 0};
        if (adds) tell(layer, uint64_t(1) << row, of);
        std::vector<uint32_t>& p = picked.at(layer);
        count_picks(p.at(row * (p.size() / (1 + backend::kExpertTurns) / 2) + e), adds);
    }
    // Whether every slot of `layer`'s list holds an expert the layer finds there, as the ring reads it.
    bool full(uint32_t layer) { return recorded(layer, {}).full; }
    // A reply's step of `layer` picked `experts`, one a row and place.
    void count(uint32_t layer, std::initializer_list<uint32_t> experts) {
        for (uint32_t e : experts) add(layer, 0, e, 1);
    }
    void pick(uint32_t layer, const uint32_t* pairs, size_t n) {
        for (size_t p = 0; p < n; ++p) add(layer, 0, pairs[2 * p] & 0xffffu, 1, pairs[2 * p + 1] != 0);
    }
    void take(uint32_t layer, const uint32_t* pairs, size_t n, Use* uses, const backend::ExpertWave& wave = {}) {
        // A group's picks are its first member's, as the tier hears its steps.
        if (!wave.share.member) pick(layer, pairs, n);
        backend::ExpertTier::take(layer, pairs, n, uses, wave);
    }
};

constexpr size_t kExperts = 16;
constexpr size_t kStride[3] = {4096, 4096, 8192};

// Writes a check's file and refuses one that is not whole, as on a full disk, where a read past what was written would fail in its place.
void write_file(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write((const char*)bytes.data(), (std::streamsize)bytes.size());
    out.close();
    if (!out) throw std::runtime_error("cannot write the whole of " + path.u8string());
}

// The file: two regions of three stacks of kExperts experts each, the second holding other bytes, so a pull whose source points at it shows whether the file was read.
struct Fixture {
    std::filesystem::path path;
    std::vector<uint8_t> bytes;
    std::shared_ptr<const format::FileReader> file;   // open for as long as any tier may still read ahead from it
    uint64_t at(int region, int i) const {
        uint64_t a = uint64_t(region) * kExperts * (kStride[0] + kStride[1] + kStride[2]);
        for (int j = 0; j < i; ++j) a += kExperts * kStride[j];
        return a;
    }
    uint8_t byte(int region, int i, size_t e, size_t k) const { return bytes[at(region, i) + e * kStride[i] + k]; }
    // The three stacks of expert e in region 0, in a contiguous frame.
    bool same(const uint8_t* frame, size_t e) const {
        for (int i = 0; i < 3; ++i) {
            if (std::memcmp(frame, bytes.data() + at(0, i) + e * kStride[i], kStride[i])) return false;
            frame += kStride[i];
        }
        return true;
    }
};

Fixture make_file(const std::filesystem::path& dir, const char* name = "experts.bin", int regions = 2) {
    Fixture f;
    f.path = dir / name;
    f.bytes.resize(size_t(regions) * kExperts * (kStride[0] + kStride[1] + kStride[2]));
    uint32_t x = 20261217;
    for (uint8_t& b : f.bytes) x = x * 1664525u + 1013904223u, b = uint8_t(x >> 24);
    write_file(f.path, f.bytes);
    f.file = std::make_shared<const format::FileReader>(f.path.u8string());
    return f;
}

// A wave's pulls as the exchange holds them, each pair's second word 1 where a reply's row picked the expert (ExpertRing).
struct Wave {
    std::vector<uint32_t> pairs;
    explicit Wave(std::initializer_list<std::pair<uint32_t, uint32_t>> pulls, bool reply = true) {
        for (const auto& [slot, e] : pulls) pairs.push_back(slot << 16 | e), pairs.push_back(reply ? 1u : 0u);
    }
    size_t n() const { return pairs.size() / 2; }
};

// Whether `dev`'s pulls read the tier's frames in place, asked of the tier's registrar as the GPU backend's cached step asks it.
bool place(Tier& tier, backend::Backend& dev) {
    return tier.registrar(typeid(dev), [&dev](void* memory, size_t bytes) { return dev.pin_frame(memory, bytes); });
}

struct Reader {
    const Fixture& f;
    const format::FileReader& file;
    Tier* tier;
    backend::Backend* back = nullptr;  // the device whose pull reads pinned frames in place, or none
    size_t base = 0;                   // the ring entry of a wave's first pull
    core::JobThreads pool{2};
    backend::ExpertSlots::RingCounts counts;
    std::vector<uint8_t> ring[3];
    Ring::Held held;
    Ring::Paths paths;
    uint64_t pulls = 0;             // pulls of the waves that succeeded
    std::vector<uint32_t> words;    // the last wave's entry words
    Reader(const Fixture& fx, Tier* t) : f(fx), file(*fx.file), tier(t) {
        for (int i = 0; i < 3; ++i) ring[i].assign((Ring::kMaxHalf + 8) * kStride[i], 0);
    }
    Ring::Source source(int region, bool one_row, uint32_t layer = 0, uint64_t pass = 0, bool last = false) {
        Ring::Source s{};
        s.shape = kStride;
        for (int i = 0; i < 3; ++i) s.file[i] = &file, s.file_at[i] = f.at(region, i);
        s.tier = tier, s.tier_layer = layer, s.one_row = one_row && !pass, s.reply = one_row && !pass, s.pass = pass, s.held = pass != 0, s.close = last, s.counts = &counts, s.place = back && tier && place(*tier, *back);
        return s;
    }
    // Copies a wave with the file's experts at `region`, of held pass `pass` at `layer` or of none; the pulls served from host memory.
    size_t copy(Wave w, int region, bool one_row = true, uint32_t layer = 0, uint64_t pass = 0, bool last = false, const backend::ExpertShare& share = {}) {
        Ring::Source s = source(region, one_row, layer, pass, last);
        s.share = share;
        // A group is one step to the tier, whose clock and picks its first member gives.
        if (tier && !share.member) tier->tick(Tier::kPick), tier->pick(layer, w.pairs.data(), w.n());
        uint8_t* const to[3] = {ring[0].data(), ring[1].data(), ring[2].data()};
        const size_t host = copy_wave(s, w.pairs.data(), w.n(), to, base, pool, held, paths);
        pulls += w.n();
        words.clear();
        for (size_t p = 0; p < w.n(); ++p) words.push_back(w.pairs[2 * p + 1]);
        return host;
    }
    // The same as member m of a tensor group.
    size_t part(const Wave& w, int region, const backend::ExpertShare& share, bool one_row = true) { return copy(w, region, one_row, 0, 0, false, share); }
    // Whether pull p of the wave holds expert e's bytes of `region` in its ring entry.
    bool holds(size_t p, size_t e, int region) const {
        for (int i = 0; i < 3; ++i)
            for (size_t k = 0; k < kStride[i]; k += 509)
                if (ring[i][(base + p) * kStride[i] + k] != f.byte(region, i, e, k)) return false;
        return true;
    }
    // Whether pull p's entry word names the frame that holds expert e with its bytes of region 0.
    bool in_frame(size_t p, uint32_t e) const {
        const uint8_t* const at = tier->holds(0, e);
        if (!at || words[p] != (Ring::kInFrame | uint32_t(size_t(at - tier->data()) / tier->pitch()))) return false;
        return f.same(at, e);
    }
    bool ring_empty() const {
        for (int i = 0; i < 3; ++i)
            if (std::any_of(ring[i].begin(), ring[i].end(), [](uint8_t b) { return b != 0; })) return false;
        return true;
    }
    bool counted() const { return paths.in_frame + paths.no_frame + paths.late + paths.unpinned + paths.no_place == pulls; }
    // Starts the counts and ring entries over, as for a reader that has copied nothing.
    void clear() {
        for (auto& r : ring) std::fill(r.begin(), r.end(), uint8_t(0));
        paths = {}, pulls = 0;
    }
};

// The queue the tiers read through, but for a test that counts on its own.
format::ReadQueue& reads() {
    static format::ReadQueue q;
    return q;
}
size_t frame() { return Tier::whole_pages(kStride[0] + kStride[1] + kStride[2]); }

// With room for 4 experts, a second use of each kept expert reads no file bytes: its source pointing at other bytes still gives the first read's.
void reuse_reads_no_file(const Fixture& f) {
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, reads());
    tier.add_layer(kExperts, 0, kStride, {}, {});
    Reader r(f, &tier);
    const Wave first{{0, 3}, {1, 5}, {2, 7}, {3, 9}};
    require(r.copy(first, 0) == 0, "a first read was served from host memory");
    for (size_t p = 0; p < first.n(); ++p) require(r.holds(p, first.pairs[2 * p] & 0xffff, 0), "a first read did not copy its expert");
    require(tier.counts().fills == 4 && tier.counts().used == 4, "the tier did not keep what it read");
    const Wave again{{4, 9}, {5, 3}, {6, 7}, {7, 5}};
    require(r.copy(again, 1) == 4, "a kept expert's second pull was not served from host memory");
    for (size_t p = 0; p < again.n(); ++p) require(r.holds(p, again.pairs[2 * p] & 0xffff, 0), "a kept expert's second pull read the file");
    // Past its room a cold expert is read alone, and the plain reader with no tier reads the file every time.
    require(r.copy(Wave{{8, 11}}, 1) == 0 && r.holds(0, 11, 1) && !tier.holds(0, 11), "a cold expert past the room took a frame");
    Reader plain(f, nullptr);
    require(plain.copy(first, 1) == 0 && plain.holds(0, 3, 1), "the reader without a tier did not read the file");
}

// Of the experts no card holds the frames go to those more rows picked, and one picked as often as those there takes none; a card's expert that is picked often keeps its frame too, since no wave copies it back when it leaves its card.
void hot_outranks_cold(const Fixture& f) {
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, reads());
    tier.add_layer(kExperts, 0, kStride, {}, {});
    Reader r(f, &tier);
    r.copy(Wave{{0, 0}}, 0), r.copy(Wave{{1, 1}}, 0), r.copy(Wave{{2, 2}}, 0), r.copy(Wave{{3, 3}}, 0);
    for (int i = 0; i < 3; ++i) r.copy(Wave{{0, 0}}, 1);
    for (uint32_t e = 4; e < 10; ++e) r.copy(Wave{{e, e}}, 0);
    require(tier.holds(0, 0), "the hot expert went for newer cold ones");
    require(tier.holds(0, 1) && tier.holds(0, 2) && tier.holds(0, 3) && tier.counts().evicted == 0, "an expert one row picked took the frame of another one row picked");
    r.copy(Wave{{9, 9}}, 0);
    require(tier.holds(0, 9) && tier.holds(0, 0) && tier.counts().evicted == 1, "an expert a second row picked took no frame of one picked once");

    Tier card(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(2 * frame()); }, reads());
    card.add_layer(kExperts, 2, kStride, {}, {});
    const auto pull = [&](uint32_t slot, uint32_t e) {
        const Wave w{{slot, e}};
        Tier::Use use[1];
        card.tick(Tier::kPick);
        card.take(0, w.pairs.data(), 1, use);
        card.done(use, 1, true);
    };
    for (int i = 0; i < 4; ++i) pull(0, 6);
    pull(1, 7);
    require(card.holds(0, 6) && card.holds(0, 7), "the tier did not keep its first two experts");
    pull(1, 8), pull(1, 8);
    require(card.holds(0, 6) && !card.holds(0, 7) && card.holds(0, 8), "the hot expert a card has held through its slots' pulls lost its frame to a lower need");
}

// The kernel's flags of the mapping that holds `p` from /proc/self/smaps, with a space at each end; empty where there is no such mapping or no such file.
std::string mapping_flags(const void* p) {
    std::ifstream in("/proc/self/smaps");
    std::string line;
    bool inside = false;
    while (std::getline(in, line)) {
        unsigned long long first = 0, last = 0;
        if (line.find(':') == std::string::npos || line.find(':') > line.find(' ')) inside = std::sscanf(line.c_str(), "%llx-%llx", &first, &last) == 2 && uintptr_t(p) >= first && uintptr_t(p) < last;
        else if (inside && !line.compare(0, 8, "VmFlags:")) return line.substr(8) + " ";
    }
    return {};
}

// No commit of a frame asks the kernel for large pages, a commit after a shrink gave the memory back neither, and a frame still starts a 2 MiB block.
void frames_ask_no_large_pages() {
    if (!std::ifstream("/sys/kernel/mm/transparent_hugepage/enabled")) return;
    constexpr size_t kLarge = size_t(2) << 20, bytes = 2 * kLarge + kLarge / 2;
    const size_t stride[3] = {bytes, 4096, 4096};
    size_t room = 16 * bytes;
    Tier tier(bytes + 8192, kExperts, 8 * bytes, [&] { return std::optional<size_t>(room); }, reads());
    tier.add_layer(kExperts, 1, stride, {}, {});
    for (int round = 0; round < 2; ++round) {
        uint8_t* const at = tier.warm(0, 3);
        require(at && uintptr_t(at) % kLarge == 0, "a warm frame does not start a 2 MiB block");
        const std::string flags = mapping_flags(at);
        require(!flags.empty(), "the kernel does not tell a committed frame's flags");
        require(flags.find(" hg ") == std::string::npos, "a committed frame asked for large pages");
        std::memset(at, 1, bytes);
        const std::optional<size_t> large = tier.large_page_bytes();
        require(large && *large % kLarge == 0 && *large <= 2 * kLarge, "a frame's large pages reach past its whole blocks");
        room = 0;
        tier.refresh(true);
        require(tier.counts().held == 0 && tier.large_page_bytes() == size_t(0), "a shrink kept a frame's large pages");
        room = 16 * bytes;
        tier.refresh(true);
    }
}

// An expert's need is every row that picked it, on a card's hits and a prompt's rows too: the tier adds what its layer's count grew by at each wave, however late it reads it, and across the count's wrap at 2^32.
void need_counts_every_pick() {
    const auto pull = [](Tier& t, uint32_t slot, uint32_t e, bool reply) {
        const Wave w({{slot, e}}, reply);
        Tier::Use u[1];
        t.tick(Tier::kPick);
        t.take(0, w.pairs.data(), 1, u);
        t.done(u, 1, true);
        return u[0].frame != nullptr;
    };
    {
        // Two frames: 6 is picked on its card with no pull of its own, 7 is only pulled, twice.
        Tier t(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(2 * frame()); }, reads());
        t.add_layer(kExperts, 0, kStride, {}, {});
        pull(t, 0, 6, true), pull(t, 1, 7, true), pull(t, 1, 7, true);
        count_picks(t.picked[0][6], 5 * Tier::kPick);
        require(pull(t, 1, 8, true) == false && t.holds(0, 6) && t.holds(0, 7), "an expert one row picked took the frame of one more rows picked");
        pull(t, 1, 8, true), pull(t, 1, 8, true);
        require(t.holds(0, 6) && !t.holds(0, 7) && t.holds(0, 8), "an expert its card serves lost its frame to one fewer rows picked");
        // A prompt's rows count as a reply's do, with no wave between.
        count_picks(t.picked[0][9], 20 * Tier::kPick);
        require(pull(t, 0, 9, true) && t.holds(0, 9) && t.holds(0, 6), "a prompt's picks gave no need, or the least needed expert did not go");
    }
    {
        // A count about to wrap, heard from its value at the start, and one read as it stood before.
        Tier t(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(frame()); }, reads());
        t.add_layer(kExperts, 0, kStride, {}, {});
        t.picked[0][3] = 0xfffffffeu, t.picked[0][4] = 100;
        t.heard_from(0, t.picked[0].data());
        pull(t, 0, 4, true), pull(t, 0, 4, true);
        require(t.holds(0, 4), "a first pull took no free frame");
        count_picks(t.picked[0][3], 4 * Tier::kPick);
        require(pull(t, 0, 3, true) && t.holds(0, 3) && !t.holds(0, 4), "the picks of a count past its wrap were lost, or its start counted");
        count_picks(t.picked[0][3], 0u - 2 * Tier::kPick);
        const Wave other{{0, 5}};
        Tier::Use u[1];
        t.take(0, other.pairs.data(), 1, u), t.done(u, 1, true);
        count_picks(t.picked[0][3], 2 * Tier::kPick);
        require(!pull(t, 0, 4, true) && t.holds(0, 3), "a count read as it stood before took need away");
    }
}

// A step both its device and the planner see counts each pick once, by the device's count, whether the plan or the step's wave hears it first.
void device_alone_counts_picks() {
    for (const bool planned_first : {true, false}) {
        Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, reads());
        tier.add_layer(kExperts, 2, kStride, {}, {});
        std::vector<float> router(kExperts * kExperts, 0.0f);
        for (size_t e = 0; e < kExperts; ++e) router[e * kExperts + e] = 1;
        tier.router(0, router, kExperts, {});
        const auto pass = tier.begin_pass(1, false);
        std::vector<float> h(kExperts, 0.0f);
        h[5] = 1;
        tier.count(0, {5});
        const auto plan = [&] { tier.plan(0, h.data(), 1, kExperts, 1, 1), tier.settle(); };
        const Wave w({{0, 5}}, true);
        Tier::Use u[1];
        if (planned_first) plan();
        tier.backend::ExpertTier::take(0, w.pairs.data(), 1, u), tier.done(u, 1, true);
        if (!planned_first) plan();
        // One row picked it and none anything else, so it is all of that request's need, beside the chance that the next one's are those; a second count of the row would leave a request open.
        const backend::ExpertNeed need = tier.needs(0);
        require(need.open.empty() && std::fabs(need.words[5] / double(1u << 29) - 1 - 1 / Tier::kLength) < 1e-6, "a pick its device counted was counted again by the tier");
    }
}

// A tier of one layer whose requests' steps a check records and counts by hand.
struct Asked {
    Tier t;
    explicit Asked(size_t frames, const std::vector<double>& chances = {}, size_t slots = 2) : t(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [frames] { return std::optional<size_t>(frames * frame()); }, reads()) {
        t.backend::ExpertTier::add_layer(kExperts, slots, kStride, {}, chances);
        t.picked.emplace_back(backend::ExpertSlots::turn_words(kExperts), 0u);
        t.heard_from(0, t.picked[0].data());
    }
    Tier::Turn start() {
        Tier::Turn turn;
        t.start_turn(turn);
        return turn;
    }
    // An end net's answer to `turn`'s prompt, by expert the rows of a reply it stands for, `all` together: told as the prompt's last step is recorded, then stored by the device.
    void tell_answer(const Tier::Turn& turn, double all) {
        Tier::Rows of[1 + backend::kExpertTurns];
        of[turn.row()].asks = true, of[turn.row()].answer = all;
        t.tell(0, uint64_t(1) << turn.row(), of);
    }
    void store_answer(const Tier::Turn& turn, std::initializer_list<std::pair<uint32_t, uint32_t>> by, bool whole = true) {
        for (const auto& [e, rows] : by) count_picks(t.picked[0][backend::ExpertSlots::answers_at(kExperts) + turn.row() * kExperts + e], rows * Tier::kPick);
        count_picks(t.picked[0][backend::ExpertSlots::whole_at(kExperts) + turn.row()], whole, std::memory_order_release);
    }
    void step(const Tier::Turn& turn, uint32_t e, uint32_t rows = 1, bool reply = true) { t.tick(rows * Tier::kPick), t.add(0, turn.row(), e, rows, reply); }
    // A wave of expert `e` whose rows picked nothing the table does not say, into a slot the pool does not have, so no card holds it after, and whether it has a frame then.
    bool pull(uint32_t e) {
        const Wave w({{99, e}});
        Tier::Use u[1];
        t.backend::ExpertTier::take(0, w.pairs.data(), 1, u), t.done(u, 1, true);
        return t.holds(0, e) != nullptr;
    }
    // Each expert's need in picks a row, as the card finds it at a close with the counts it then has.
    std::vector<double> needs(const backend::ExpertNeed& need, double live) const {
        std::vector<double> out;
        for (uint32_t e = 0; e < kExperts; ++e) {
            uint32_t n = need.words[e];
            for (const auto& o : need.open) n += o.weight * t.picked[0][o.turn * kExperts + e];
            out.push_back(double(int32_t(n)) / double(1u << 30) * live);
        }
        return out;
    }
    std::vector<double> needs(double live) { return needs(t.needs(0), live); }
};

bool is_near(double a, double b) { return std::fabs(a - b) < 1e-4; }

// A running request's need for an expert is its share of the request's picks, so a long request weighs no more than one just started.
// An ended one's leaves, and what is left is the chance that a request picks the expert, over the rows of replies between two ends.
void ended_request_leaves() {
    Asked s(2);
    Tier::Turn a = s.start();
    s.step(a, 1, 180), s.step(a, 2, 120), s.pull(1), s.pull(2);
    require(s.t.holds(0, 1) && s.t.holds(0, 2), "a request's experts took no free frames");
    Tier::Turn b = s.start();
    require(a.row() && b.row() && a.row() != b.row(), "two live requests share a row of picks");
    s.step(b, 5), s.step(b, 6, 9);
    require(!s.pull(5) && s.t.holds(0, 1) && s.t.holds(0, 2), "an expert a tenth of a request's picks chose took the frame of one two fifths of another's did");
    std::vector<double> n = s.needs(3);
    require(is_near(n[1], 0.6 + 1.0 / 310) && is_near(n[2], 0.4 + 1.0 / 310) && is_near(n[5], 0.1 + 1.0 / 310) && is_near(n[6], 0.9 + 1.0 / 310) && is_near(n[7], 0), "two running requests' needs are not their shares, but " + std::to_string(n[1]) + " and " + std::to_string(n[6]));
    a.end();
    // It is the one request that ended, after 310 rows of the two replies, so with the 150 at the start another comes once in 230 rows, and picks what this one or the one still running picked.
    n = s.needs(2);
    require(is_near(n[1], 0.5 / 230) && is_near(n[2], 0.5 / 230) && is_near(n[5], 0.1 + 0.5 / 230) && is_near(n[7], 0), "an ended request left a need of " + std::to_string(n[1]));
    require(s.pull(5), "an ended request's experts keep a live request's off the host");
    // The next history gets the row free longest, one never used, and what a late step counted for the ended request is nobody's.
    Tier::Turn c = s.start();
    require(c.row() != a.row() && c.row() != b.row() && s.t.counts().turns == 3 && s.t.counts().turns_on == 0, "a request took a row in use, or the one freed last");
    count_picks(s.t.picked[0][a.row() * kExperts + 9], 5000 * Tier::kPick);
    // The first history goes on: its picks weigh again as they did, and the late ones do not.
    const uint32_t was = a.row();
    s.t.start_turn(a);
    n = s.needs(4);
    require(a.row() == was && s.t.counts().turns_on == 1 && is_near(n[1], 0.6 + 0.5 / 230) && is_near(n[9], 0), "a history that goes on finds not its picks but a need of " + std::to_string(n[1]) + ", or a late step's picks of an ended request rank an expert");
    // Its second end counts the expert picked since then alone, so of the three ended requests with rows one picked expert 1, one 3 and one 5.
    s.step(a, 3, 100), a.end(), b.end(), c.end();
    n = s.needs(1);
    require(n[3] > 0.002 && is_near(n[1], n[3]) && is_near(n[5], n[3]) && is_near(n[9], 0), "an ended request's experts do not join what every request starts from");
    // The same history without its association is a new request: no picks of its own, only what every request starts from.
    a = Tier::Turn{};
    s.t.start_turn(a);
    const std::vector<double> fresh = s.needs(2);
    require(s.t.counts().turns_on == 1, "a new history went on with an ended request's picks");
    for (uint32_t e = 0; e < kExperts; ++e) require(is_near(fresh[e], n[e]), "a new history needs expert " + std::to_string(e) + " by " + std::to_string(fresh[e]) + " and not by what every request starts from, " + std::to_string(n[e]));
}

// Counted together, the picks of all requests rank the experts and halve over kHalfLife tokens: a request's end takes nothing from them, and a new one has no row of its own.
void requests_counted_together() {
    Asked s(2);
    s.t.count_together();
    Tier::Turn a = s.start(), b = s.start();
    require(!a.row() && !b.row(), "a request counted together with the others has a row of its own");
    s.step(a, 1, 180), s.step(a, 2, 120), s.pull(1), s.pull(2);
    s.step(b, 5, 5), s.step(b, 6, 9);
    require(!s.pull(5) && s.t.holds(0, 1) && s.t.holds(0, 2), "an expert picked five times took the frame of one picked more often");
    a.end();
    const double rows = double(1u << 30) / Tier::kPick;
    const auto near_rows = [](double got, double want) { return std::fabs(got - want) < 0.05; };
    std::vector<double> n = s.needs(rows);
    const double later = std::exp2(-14 / Tier::kHalfLife);
    require(near_rows(n[1], 180 * later) && near_rows(n[2], 120 * later) && near_rows(n[5], 5) && near_rows(n[6], 9) && near_rows(n[7], 0), "the picks counted together are not each expert's, " + std::to_string(n[1]) + " and " + std::to_string(n[5]));
    require(!s.pull(6), "a request's end took its picks from those counted together");
    s.step(b, 3, uint32_t(Tier::kHalfLife));
    n = s.needs(rows);
    require(near_rows(n[1], 90 * later) && near_rows(n[3], Tier::kHalfLife), "the picks counted together do not halve over a half-life: " + std::to_string(n[1]));
    require(s.pull(3) && s.t.holds(0, 1) && !s.t.holds(0, 2), "the most picked expert took no frame, or not the least picked one's");
    // A layer put back to its homes keeps the count, the picks no wave has read yet with it.
    s.step(b, 7, 40), s.t.reseat(0, {});
    n = s.needs(rows);
    require(near_rows(n[7], 40) && n[3] > 4000, "a layer put back to its homes lost picks counted together: " + std::to_string(n[7]) + " and " + std::to_string(n[3]));
}

// Counted together, a pull that copies nothing back asks for room by its expert's picks: a forecast's chance above every need held takes no frame and cancels no read ahead for it.
void shared_pull_asks_by_picks(const Fixture& f) {
    const auto named = [](uint32_t e, float p) {
        std::vector<float> out(kExperts, 0.0f);
        out[e] = p;
        return out;
    };
    Asked s(1);
    s.t.count_together();
    Tier::Turn a = s.start();
    s.step(a, 3, 90), s.step(a, 1, 10);
    require(s.pull(1), "the first expert took no free frame");
    s.t.begin_pass(1, false), s.t.foresee(0, {1}, {{7, named(2, 0.9f)}});
    require(!s.pull(2) && s.t.holds(0, 1), "a pull took a frame by its forecast's chance, not by its picks");

    // The queue's three read-ahead threads are each held in a read's end, so the read ahead stays queued.
    format::ReadQueue q(1, 1, format::ReadQueue::kPiece, true, 3);
    Tier tier(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(frame()); }, q);
    tier.add_layer(kExperts, 2, kStride, {}, {});
    tier.add_layer(kExperts, 2, kStride, {}, {});
    tier.count_together();
    Reader r(f, &tier);
    const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    tier.source(0, file, at);
    std::promise<void> go;
    std::vector<uint8_t> one(3 * 64);
    const std::shared_future<void> gone = go.get_future().share();
    format::ReadQueue::Id held[3];
    for (size_t i = 0; i < 3; ++i) held[i] = q.submit(format::ReadQueue::Class::forecast, r.file, 64 * i, one.data() + 64 * i, 64, [gone](bool) { gone.wait(); });
    tier.tick(2 * 100 * Tier::kPick), tier.begin_pass(1, false);
    // Layer 1 has no source, so its forecast starts no read.
    tier.foresee(0, {1}, {{7, named(1, 0.5f)}}), tier.foresee(1, {1}, {{7, named(2, 0.9f)}});
    const bool queued = tier.counts().ahead_reads == 1 && tier.counts().used == 1;
    Tier::Use u[1];
    const Wave w({{0, 2}});
    tier.take(1, w.pairs.data(), 1, u), tier.done(u, 1, true);
    const bool kept = !u[0].frame && q.counts().dropped == 0 && tier.counts().used == 1;
    go.set_value();
    for (const format::ReadQueue::Id id : held) q.wait(id);
    tier.settle();
    require(queued, "the forecast's expert was not queued to be read ahead into the tier's one frame");
    require(kept, "a pull picked once cancelled a read ahead by its forecast's chance, not by its picks");
}

// The next request's chance counts a running one's picks as its end will: an expert the chat picked once in 300 rows keeps its frame from one a profile alone likes, since the chat's next message reads its rows again.
void running_request_counts() {
    std::vector<double> chances(kExperts, 0.0);
    chances[3] = 1;
    Asked s(2, chances);
    Tier::Turn a = s.start();
    s.step(a, 1), s.step(a, 2, 300), s.pull(1), s.pull(2);
    require(s.t.holds(0, 1) && s.t.holds(0, 2), "a request's experts took no free frames");
    const std::vector<double> n = s.needs(2);
    // Half of the chance is the profile's and half this request's, over the 301 rows since the start.
    require(is_near(n[1], 1.5 / 301) && is_near(n[3], 0.5 / 301), "a running request's rare expert has a need of " + std::to_string(n[1]) + " and the profile's one of " + std::to_string(n[3]));
    require(!s.pull(3) && s.t.holds(0, 1), "an expert the profile alone likes took the frame of one the chat picked");
    // Its end changes nothing for the next one but that its own share goes.
    a.end();
    const std::vector<double> after = s.needs(1);
    require(std::fabs(after[1] - after[3]) < 1e-6, "an ended request does not count as it did while it ran");
    // Of two that run either may end first, so each counts half as much.
    Asked t(2, chances);
    Tier::Turn b = t.start(), c = t.start();
    t.step(b, 1, 10), t.step(c, 2, 10);
    const std::vector<double> two = t.needs(3);
    require(is_near(two[1], 1 + 2.0 / 150 / 4) && is_near(two[2], two[1]) && is_near(two[3], 2.0 / 150 / 2), "two running requests' picks count as " + std::to_string(two[1]) + " and the profile's as " + std::to_string(two[3]));
}

// A history's next request starts with a quarter of its last one's picks and with no expert counted as picked, and so does each other that goes on from it, while it runs too.
void next_request_carries() {
    Asked s(4);
    Tier::Turn a = s.start();
    s.step(a, 1, 300), s.step(a, 2, 100);
    Tier::Turn b = a.past();
    require(!b.live() && b.picked() && !b.row(), "a running request gives no picks, or its own row");
    a.end();
    Tier::Turn c = a.past(), d = a.past();
    double ends = 1;
    for (Tier::Turn* t : {&b, &c, &d}) {
        s.t.start_turn(*t);
        // A quarter of 400 picks beside 100 of its own, and the next request's chance, in which expert 5 counts as picked by this one and expert 1 only by the first.
        s.step(*t, 5, 100);
        const std::vector<double> n = s.needs(2);
        const double first = n[1] - 0.375, own = n[5] - 0.5;
        require(first > 1e-4 && first < 0.01 && std::fabs(own / first - ends) < 1e-3, "what a request picked and what it carried have needs of " + std::to_string(n[5]) + " and " + std::to_string(n[1]));
        ++ends;
        require(std::fabs((n[1] - n[2]) - 0.25) < 1e-4, "a request carries its history's picks at other shares");
        t->end();
    }
    require(s.t.counts().turns_on == 3 && b.row() != c.row() && c.row() == a.row() && d.row() != c.row(), "three requests that go on from one do not each have a row");
    // Four ended: the first picked 1 and 2, the others 5 alone, so what they only carried counts as picked once.
    const std::vector<double> left = s.needs(1);
    require(left[1] > 0 && std::fabs(left[5] / left[1] - 3) < 1e-3, "what a request carried counts as picked by it: " + std::to_string(left[5] / left[1]));
}

// A request's end takes no memory, so its row comes back where none is left, and a look at a running one's picks leaves the ranking to follow them.
void turns_without_memory() {
    Asked s(4);
    Tier::Turn a = s.start();
    s.step(a, 1, 2);
    no_memory = true;
    a.end();
    no_memory = false;
    require(a.picked(), "a request that ended without memory kept no picks");
    std::vector<Tier::Turn> all(backend::kExpertTurns);
    for (Tier::Turn& t : all) s.t.start_turn(t), require(t.row(), "a request's end without memory lost its row");
    for (const bool looked : {false, true}) {
        Asked o(1);
        Tier::Turn r = o.start();
        o.step(r, 1, 10), o.pull(1), o.step(r, 2, 100);
        const Tier::Turn copy = looked ? r.past() : Tier::Turn{};
        require(o.pull(2) && !o.t.holds(0, 1), std::string("a request's newest picks do not rank its experts") + (looked ? " once another took a copy of them" : ""));
    }
}

// Another request comes as often as one ends, whatever it ran: the rows of replies between two ends, averaged, are the rows until the next one's picks.
void ends_time_the_next_request() {
    {
        // The first prompt alone of a fresh server is one sample beside the 150 rows at the start, so what it picked ranks below what a running request picks as rarely as once in 50.
        Asked s(4);
        Tier::Turn p = s.start();
        s.step(p, 1, 100, false), p.end(), p = s.start();
        s.step(p, 5, 1, false), s.step(p, 6, 49, false);
        const std::vector<double> n = s.needs(2);
        require(is_near(n[1], 0.5 / 75) && is_near(n[5], 1.0 / 50 + 0.5 / 75), "one prompt alone on a fresh server leaves what it picked a need of " + std::to_string(n[1]));
    }
    {
        // Prompts alone, each read in one step, whose every one picks expert 1: that ranks above what one row in 512 of a running one picks.
        Asked s(1);
        for (int i = 0; i < 100; ++i) {
            Tier::Turn p = s.start();
            s.step(p, 1, 100, false);
        }
        require(s.pull(1), "an ended request's expert took no free frame");
        Tier::Turn p = s.start();
        s.step(p, 5, 1, false), s.step(p, 6, 511, false);
        const std::vector<double> n = s.needs(2);
        require(is_near(n[1], 7.0 / 8) && is_near(n[5], 1.0 / 512 + 1.0 / 8), "where every request is a prompt alone, what each of them picks has a need of " + std::to_string(n[1]));
        require(!s.pull(5) && s.t.holds(0, 1), "one row's pick of a prompt took the frame of an expert every prompt picks");
    }
    {
        // A prompt ends at every tenth row of a chat beside it, then none does: what the prompts pick fades with the rows since the last.
        Asked s(4);
        Tier::Turn b = s.start();
        for (int i = 0; i < 100; ++i) {
            s.step(b, 5, 10);
            Tier::Turn p = s.start();
            s.step(p, 1, 100, false);
        }
        std::vector<double> n = s.needs(2);
        require(is_near(n[1], 0.1 * 7 / 8) && is_near(n[5], 1 + 0.1 / 8), "a prompt in ten rows of a chat leaves what it picks a need of " + std::to_string(n[1]));
        s.step(b, 5, 200), n = s.needs(2);
        require(is_near(n[1], 7.0 / 8 / 200), "200 rows after the last prompt what it picked has a need of " + std::to_string(n[1]));
    }
    {
        // A chat that ends after ten rows, behind a hundred prompts alone, brings the mean to ten rows' eighth, and the next request is as near until more rows pass without one.
        Asked s(4);
        for (int i = 0; i < 100; ++i) {
            Tier::Turn p = s.start();
            s.step(p, 1, 100, false);
        }
        Tier::Turn b = s.start();
        s.step(b, 1, 10), b.end();
        const Tier::Turn c = s.start();
        s.step(c, 5);
        std::vector<double> n = s.needs(2);
        require(is_near(n[1], 7.0 / 8 / 1.25), "a chat's end behind a hundred prompts leaves a need of " + std::to_string(n[1]));
        s.step(c, 5, 49), n = s.needs(2);
        require(is_near(n[1], 7.0 / 8 / 50), "a hundred prompts still rank high 50 rows after the last end, a need of " + std::to_string(n[1]));
    }
    // Eight replies of one row that end together count as eight one after another: a row a request.
    for (const bool together : {true, false}) {
        Asked s(4);
        std::vector<Tier::Turn> t;
        for (int i = 0; i < 160; ++i) {
            t.push_back(s.start()), s.step(t.back(), 1);
            if (!together || i % 8 == 7) t.clear();
        }
        const double n = s.needs(1)[1];
        require(is_near(n, 1), std::string("replies of a row, eight at a time, ") + (together ? "ending together" : "one after another") + " leave a need of " + std::to_string(n));
    }
    {
        // Two chats of 100 rows beside each other end every 100 rounds each, so another request comes every 50; one still in its prompt ends none of them.
        Asked s(4);
        for (int i = 0; i < 20; ++i) {
            Tier::Turn a = s.start(), b = s.start();
            s.step(a, 1, 50), s.step(b, 1, 100), a.end();
            a = s.start(), s.step(a, 1, 50), b.end();
        }
        const Tier::Turn a = s.start(), b = s.start(), p = s.start();
        s.step(p, 7, 95, false), s.step(p, 8, 5, false), s.step(a, 5), s.step(b, 5);
        const std::vector<double> n = s.needs(4);
        const double mean = 2 * 7.0 / 8 / n[1], own = (n[5] - 2) / 2;
        require(mean > 60 && mean < 120, "two chats beside each other and a prompt expect another request's rows " + std::to_string(mean) + " apart");
        require(is_near(n[7], 0.95 + own) && is_near(n[8], 0.05 + own) && n[8] > n[1], "a new question beside two replies loses what it picks to what every ended request picked, a need of " + std::to_string(n[8]) + " against " + std::to_string(n[1]));
    }
}

// Before any request a tier ranks by the profile's chances over a reply's rows; an ended request joins them as one more, and a layer put back to its homes starts from the profile again.
void profile_starts_needs() {
    std::vector<double> chance(kExperts, 0.0);
    chance[1] = 1, chance[2] = 0.5;
    Asked s(4, chance);
    std::vector<double> n = s.needs(1);
    require(is_near(n[1], 1 / Tier::kLength) && is_near(n[2], 0.5 / Tier::kLength) && is_near(n[3], 0), "a profile's chances are not the needs at the load");
    Tier::Turn a = s.start();
    s.step(a, 3, 50), a.end();
    n = s.needs(1);
    require(is_near(n[1], 0.5 / 100) && is_near(n[2], 0.25 / 100) && is_near(n[3], 0.5 / 100), "an ended request does not count as one beside the profile");
    s.t.reseat(0, {});
    n = s.needs(1);
    require(is_near(n[1], 1 / Tier::kLength) && is_near(n[3], 0), "the needs of a layer put back to its load keep old picks");
    // The rows of replies before it was put back are not among those since the last end.
    a = s.start(), s.step(a, 3, 200);
    s.t.reseat(0, {});
    n = s.needs(2);
    require(is_near(n[1], 1 / Tier::kLength), "a layer put back to its load counts the rows before, a need of " + std::to_string(n[1]));
}

// The requests past the rows share row 0: an equal part of its picks leaves with each that ends, and the rest with the last request of all.
void shared_row_fades() {
    Asked s(4);
    std::vector<Tier::Turn> live;
    for (uint32_t i = 0; i < backend::kExpertTurns; ++i) live.push_back(s.start());
    std::vector<bool> rows(1 + backend::kExpertTurns);
    for (const Tier::Turn& t : live) rows[t.row()] = true;
    require(!rows[0] && std::count(rows.begin(), rows.end(), true) == std::ptrdiff_t(backend::kExpertTurns) && s.t.counts().turns_shared == 0, "the requests that have rows do not have one each");
    Tier::Turn x = s.start(), y = s.start();
    require(x.row() == 0 && y.row() == 0 && s.t.counts().turns_shared == 2 && s.t.counts().turns == backend::kExpertTurns + 2, "a request past the rows of picks does not share row 0, or is not counted");
    s.step(x, 3, 60), s.step(y, 4, 20), s.step(live[0], 5, 100);
    const double all = backend::kExpertTurns + 2;
    std::vector<double> n = s.needs(all + 1);
    require(is_near(n[3], 1.5 + 2.0 / 180) && is_near(n[4], 0.5 + 2.0 / 180) && is_near(n[5], 1 + 1.0 / 180), "the shared row does not weigh as its two requests, but " + std::to_string(n[3]) + " and " + std::to_string(n[4]));
    x.end();
    n = s.needs(all);
    require(is_near(n[3], 0.75 + 1.0 / 165) && is_near(n[4], 0.25 + 1.0 / 165), "a shared request left all its picks, or took the others', a need of " + std::to_string(n[3]));
    // What left took its rows along, so the next picks of the one that stays weigh against its own half alone.
    s.step(y, 4, 40);
    n = s.needs(all);
    require(is_near(n[3], 0.375 + 1.0 / 165) && is_near(n[4], 0.625 + 1.0 / 165), "an ended shared request's rows still weigh against new picks, a need of " + std::to_string(n[4]));
    y.end();
    // With its last request row 0 no longer runs: its experts are those an ended request picked, and its two requests ended after 180 and 40 rows of replies, with the 150 at the start 370 in three.
    n = s.needs(all - 1);
    require(is_near(n[3], 0.5 * 3.0 / 370) && is_near(n[4], n[3]) && is_near(n[7], 0), "the shared row runs on after its last request, a need of " + std::to_string(n[3]));
    live.clear();
    n = s.needs(1);
    require(is_near(n[3], 0.5 / (370.0 / 4)) && is_near(n[5], n[3]), "the shared picks did not join what every request starts from with the last request");
    // A turn may outlive its tier.
    Tier::Turn late;
    {
        Asked gone(2);
        late = gone.start();
    }
}

// An end net's answer weighs as picks of its own request, from the prompt's last step to the request's end, and no longer: it is no pick, so neither the next request nor the history that goes on starts from it.
void answer_joins_its_request() {
    Asked s(4);
    Tier::Turn a = s.start(), b = s.start();
    // A prompt of 16 rows of picks, then an answer of 48 rows: the counts plus the weight times the net, as the replay that chose the weight ranks.
    s.step(a, 1, 16, false), s.step(b, 6, 10), s.needs(3);
    s.tell_answer(a, 48);
    // A close between the step and its answer, or while the device stores that, already weighs what the answer adds in all.
    const backend::ExpertNeed before = s.t.needs(0);
    s.store_answer(a, {{2, 36}}, false);
    const backend::ExpertNeed amid = s.t.needs(0);
    s.store_answer(a, {{3, 12}});
    const std::vector<double> early = s.needs(before, 3), half = s.needs(amid, 3), n = s.needs(3);
    require(before.open.size() == 2 && amid.open.size() == 2 && is_near(n[1], 0.25 + 0.5 / 150) && is_near(n[2], 0.5625) && is_near(n[3], 0.1875) && is_near(n[6], 1 + 0.5 / 150), "an answer does not weigh as picks of its own request, but as " + std::to_string(n[2]) + " and " + std::to_string(n[3]));
    for (size_t e = 0; e < kExperts; ++e) require(is_near(early[e], n[e]) && is_near(half[e], n[e]), "a close before an answer was heard needs expert " + std::to_string(e) + " by " + std::to_string(early[e]) + " and amid it by " + std::to_string(half[e]) + ", not " + std::to_string(n[e]));
    // Its answer in all is known once heard, so rows told less than they came to leave no request open.
    require(s.t.needs(0).open.empty(), "a request whose answer was heard still has rows to be heard");
    s.step(a, 2, 64);
    require(is_near(s.needs(3)[2], 100.0 / 128 + 1.0 / 150), "a reply's own picks do not join its answer's");
    a.end();
    const std::vector<double> gone = s.needs(2);
    require(is_near(gone[3], 0) && is_near(gone[1], 0.5 / 112) && is_near(gone[1], gone[2]), "an expert only an answer named keeps a need of " + std::to_string(gone[3]) + " past its request, or counts as picked there");
    // The history goes on with a quarter of its picks alone, 16 and 64 rows, then with the second prompt's answer alone.
    s.t.start_turn(a);
    std::vector<double> on = s.needs(3);
    require(s.t.counts().turns_on == 1 && is_near(on[3], 0) && is_near(on[2] - on[1], 48.0 / 80), "a history goes on with its last answer, a need of " + std::to_string(on[2]));
    s.step(a, 1, 16, false), s.tell_answer(a, 32), s.store_answer(a, {{4, 32}});
    on = s.needs(3);
    require(is_near(on[4], 32.0 / 68) && is_near(on[3], 0), "a second answer does not weigh as its own rows, but as " + std::to_string(on[4]));
    // An answer that comes to more than it was told stays open until it is whole: 16 rows told as 8, of which a close hears 12, weigh 4 of 68 + 12 for the expert named last.
    s.tell_answer(a, 8), s.store_answer(a, {{5, 12}}, false);
    const backend::ExpertNeed more = s.t.needs(0);
    s.store_answer(a, {{7, 4}});
    require(more.open.size() == 2 && is_near(s.needs(more, 3)[7], 4.0 / 80), "what an answer adds past what it was told is lost to a close amid it, a need of " + std::to_string(s.needs(more, 3)[7]));
    // A request that goes on with this one while it runs starts from its picks without its answers.
    const std::vector<double> alone = s.needs(3);
    Tier::Turn c = a.past();
    s.t.start_turn(c);
    const std::vector<double> both = s.needs(4);
    require(is_near(both[4], alone[4]) && is_near(both[5], alone[5]) && both[2] > alone[2] + 0.1, "a request that goes on with a running one starts from its answers too, a need of " + std::to_string(both[4]) + " against " + std::to_string(alone[4]));
}

// A request that ends before its answer was stored whole leaves no row to be heard: nothing runs on it, so a close beside a running request opens none for it.
void ended_request_awaits_no_answer() {
    for (const uint32_t stored : {0, 36, 48}) {
        Asked s(4);
        Tier::Turn a = s.start(), b = s.start();
        s.step(a, 1, 16, false), s.step(b, 6, 10), s.needs(3);
        s.tell_answer(a, 48);
        if (stored) s.store_answer(a, {{2, stored}}, stored == 48);
        require(s.t.needs(0).open.empty() == (stored == 48), "a running request's answer is open once whole, or not before");
        a.end();
        const size_t open = s.t.needs(0).open.size();
        require(!open, "a request that ended with " + std::to_string(stored) + " of 48 rows of its answer stored leaves " + std::to_string(open) + " rows to be heard");
    }
}

// An end net's counts of a history's prompts lie by the request's row, so only the request that goes on with the row itself finds them; one that takes the picks to another row starts its counts anew.
void net_counts_follow_the_row() {
    Asked s(4);
    Tier::Turn a = s.start();
    s.step(a, 1, 16, false), a.net.joined = 80;
    Tier::Turn beside = a.past();
    a.end();
    Tier::Turn first = a.past(), second = a.past();
    s.t.start_turn(beside), s.t.start_turn(first), s.t.start_turn(second);
    require(s.t.counts().turns_on == 3, "three requests that go on with one history did not all take its picks");
    require(first.row() == a.row() && first.net.joined == 80 && first.net.from == 80, "a history that goes on with its row starts its net's counts anew");
    require(beside.row() != a.row() && !beside.net.joined && second.row() != a.row() && !second.net.joined, "a request on another row goes on with counts that are not there");
}

// Two prompts are recorded before the card counts either: the needs of a close hold what each request's picks will then be, whichever is counted and heard first.
void open_requests_need_alike() {
    std::vector<double> want;
    for (const int first : {0, 1, 2, 3}) {
        Asked s(4);
        Tier::Turn turn[2] = {s.start(), s.start()};
        // The first reads 1024 rows of a prompt that adds 32 a row, all of expert 1; the second 16 rows at 256, half of expert 1 and half of 2; both have 3 picks heard of before.
        s.step(turn[0], 4, 3), s.step(turn[1], 5, 3);
        s.needs(3);
        Tier::Rows of[1 + backend::kExpertTurns];
        of[turn[0].row()].adds = 1024 * 32, of[turn[1].row()].adds = 16 * 256;
        s.t.tell(0, uint64_t(1) << turn[0].row() | uint64_t(1) << turn[1].row(), of);
        const auto count = [&](int i) {
            uint32_t* const row = s.t.picked[0].data() + turn[i].row() * kExperts;
            if (i) count_picks(row[1], 8 * 256), count_picks(row[2], 8 * 256);
            else count_picks(row[1], 1024 * 32);
        };
        if (first < 2) count(first);
        if (first == 2) count(0), count(1);
        const backend::ExpertNeed need = s.t.needs(0);
        require(need.open.size() == (first == 3 ? 2u : first == 2 ? 0u : 1u), "a close names " + std::to_string(need.open.size()) + " requests open");
        if (first < 2) count(1 - first);
        if (first == 3) count(0), count(1);
        const std::vector<double> n = s.needs(need, 3);
        if (want.empty()) want = n, require(is_near(n[1], 32.0 / 35 + 2.0 / 7 + 1.0 / 150) && is_near(n[2], 2.0 / 7) && is_near(n[4], 3.0 / 35 + 1.0 / 150) && is_near(n[5], 3.0 / 7 + 1.0 / 150), "a close's needs are not the shares of the picks its requests will have, but " + std::to_string(n[1]));
        // A pick no wave has heard yet adds its share alone, and the chance that the next request makes it too, half of one in 150 rows, once it is heard.
        for (size_t e = 0; e < kExperts; ++e) require(std::fabs(n[e] - want[e]) < 1.0 / Tier::kLength + 1e-4, "a close's need of expert " + std::to_string(e) + " is " + std::to_string(n[e]) + " with the picks heard in another order, against " + std::to_string(want[e]));
    }
}

// Where no slot is copied back, a card's expert is read from its frame only after the card has let it go, so its frame goes before one of an expert the card does not hold and picks less.
void card_expert_needs_less() {
    Asked s(2);
    const auto pull = [&](uint32_t slot, uint32_t e) {
        const Wave w({{slot, e}});
        Tier::Use u[1];
        s.t.backend::ExpertTier::take(0, w.pairs.data(), 1, u), s.t.done(u, 1, true);
    };
    Tier::Turn a = s.start();
    // Expert 1 stays in slot 0 while 2 and 3 pass through slot 1; 2 is picked half as often as 1.
    s.step(a, 1, 8), pull(0, 1), s.step(a, 2, 4), pull(1, 2);
    require(s.t.holds(0, 1) && s.t.holds(0, 2), "the first experts took no free frames");
    s.step(a, 3, 3), pull(1, 3);
    require(!s.t.holds(0, 1) && s.t.holds(0, 2) && s.t.holds(0, 3), "a card's expert kept its frame from one that is read from there sooner");
    const std::vector<double> n = s.needs(2);
    require(is_near(n[1], 8.0 / 15 + 1.0 / 150) && is_near(n[2], 4.0 / 15 + 1.0 / 150), "a close's needs leave out what the card holds");
}

// Once the layer's waves cease to copy back, a card's expert ranks by what it needs after its card lets it go, though no pick was heard since: one still needed most of all keeps its frame.
void card_expert_ranks_as_copies_cease() {
    Asked s(2);
    const auto wave = [&](uint32_t slot, uint32_t e, size_t n, bool backs) {
        const Wave w({{slot, e}});
        Tier::Use u[1];
        backend::ExpertWave how;
        how.backs = backs;
        s.t.backend::ExpertTier::take(0, w.pairs.data(), n, u, how);
        if (n) s.t.done(u, n, true);
    };
    const Tier::Turn a = s.start();
    s.step(a, 1, 8, false), wave(0, 1, 1, true), s.step(a, 2, 1, false), wave(1, 2, 1, true);
    require(s.t.holds(0, 1) && s.t.holds(0, 2), "the first experts took no free frames beside copies back");
    s.step(a, 3, 3, false), wave(0, 0, 0, true), wave(1, 3, 1, false);
    require(s.t.holds(0, 1) && !s.t.holds(0, 2) && s.t.holds(0, 3), "a card's expert ranked by a need from before the copies back ceased");
}

// How long a card keeps an expert follows a reply's pulls a row, so a prompt read between two replies, which pulls nothing row by row, leaves a card's expert its frame.
void prompt_turns_no_slots() {
    Asked s(2);
    const Tier::Turn a = s.start(), b = s.start();
    const auto row = [&](uint32_t slot, uint32_t e) {
        const Wave w({{slot, e}});
        Tier::Use u[1];
        s.step(a, e), s.t.backend::ExpertTier::take(0, w.pairs.data(), 1, u), s.t.done(u, 1, true);
    };
    // Each row of the reply pulls, so an expert stays for two rows: expert 1, picked in most of them, is read again before 2 is.
    for (int i = 0; i < 5; ++i) row(0, 1);
    row(1, 2);
    s.step(b, 9, 64, false);
    for (int i = 0; i < 4; ++i) row(1, 3);
    require(s.t.holds(0, 1) && !s.t.holds(0, 2) && s.t.holds(0, 3), "a prompt's rows took the frame of a card's expert that is read again first");
}

// A reply whose card has every expert it picks pulls nothing for so many rows that the mean of pulls falls to 0: the needs stay numbers, and the frame that goes is still the least needed one's.
void long_reply_without_pulls() {
    Asked s(2);
    const Tier::Turn a = s.start();
    Tier::Use u[1];
    s.step(a, 2), s.pull(2);
    const Wave in5({{0, 5}});
    s.t.backend::ExpertTier::take(0, in5.pairs.data(), 1, u), s.t.done(u, 1, true);
    require(s.t.holds(0, 2) && s.t.holds(0, 5), "the first experts took no free frames");
    s.step(a, 3, 40000);
    s.t.backend::ExpertTier::take(0, nullptr, 0, u);
    require(s.pull(3) && s.t.holds(0, 2) && !s.t.holds(0, 5), "after a long reply without pulls a card's expert no row picked kept its frame over a needed one's");
}

// Rows without a pull weigh the same in the mean of pulls whether one wave tells of all of them or each has its own, so the reply after them has its experts in frames as soon either way.
void silent_rows_fade_alike() {
    const auto rows_to_a_frame = [](uint32_t silent, uint32_t a_wave) {
        Asked s(4, {}, 8);
        const auto wave = [&](uint32_t slot, uint32_t e) {
            const Wave w({{slot, e}});
            Tier::Use u[1];
            s.t.backend::ExpertTier::take(0, w.pairs.data(), 1, u), s.t.done(u, 1, true);
        };
        {
            const Tier::Turn a = s.start();
            for (uint32_t e = 0; e < 4; ++e) s.step(a, e, 1, false), wave(e, e);
            Tier::Use none[1];
            for (uint32_t i = 0; i < silent; i += a_wave) s.step(a, 0, a_wave), s.t.backend::ExpertTier::take(0, nullptr, 0, none);
        }
        // Each row of the next reply pulls one of 12 experts in turn.
        const Tier::Turn b = s.start();
        for (uint32_t i = 0; i < 1000; ++i) {
            const uint32_t e = 4 + i % 12;
            s.step(b, e), wave(i % 8, e);
            if (s.t.holds(0, e)) return i + 1;
        }
        return 0u;
    };
    const uint32_t each = rows_to_a_frame(1000, 1), once = rows_to_a_frame(1000, 1000);
    require(each && once == each, "after 1000 rows without a pull a reply's expert has a frame at row " + std::to_string(once) + " where one wave told of them, at row " + std::to_string(each) + " where each had its own");
}

// Memory taken and returned within two seconds is a swing once it comes a second time, until two periods have passed without two as large; a peak alone, memory taken for good and one returned later are none.
void swing_returns() {
    using namespace std::chrono_literals;
    backend::HostSwing s;
    backend::HostSwing::Time now{1h};
    const auto read = [&](std::initializer_list<size_t> open, std::chrono::milliseconds apart = 250ms) {
        for (const size_t n : open) s.read(n, n, now += apart);
    };
    read({100, 100, 60, 60, 60, 60, 60, 60, 60, 60, 60});
    require(s.bytes() == 0, "memory taken for good counts as a swing");
    read({10, 30, 60, 59, 60, 58, 60});
    require(s.bytes() == 2, "another use's one peak counts as a swing, or two takes do not");
    read({50, 58, 60});
    require(s.bytes() == 10, "a swing is not the second largest of what was taken and returned");
    read({20, 60, 20, 60}, 3000ms);
    require(s.bytes() == 10, "readings more than two seconds apart are taken for neighbours");
    for (auto end = now + 2 * backend::HostSwing::kPeriod; now < end;) read({60, 57});
    require(s.bytes() == 3, "a swing that has not come back for two periods is kept");
    read({60});
    now += 5h;
    read({60, 60});
    require(s.bytes() == 0, "a swing outlives hours without a reading");
    // One peak, hours of steady memory, then one new take: the peak has aged with its period and does not make the new one the second.
    s = {};
    read({100, 60, 100});
    for (auto end = now + 3 * backend::HostSwing::kPeriod; now < end;) read({100}, 1000ms);
    read({60, 100});
    require(s.bytes() == 0, "a take of periods ago counts beside a new one as if both were of now");
    // The tier's own frames, made before their bytes arrive: the open memory is known to lie between two bounds, and no take is seen inside them.
    s = {};
    for (int i = 0; i < 4; ++i) s.read(100, 100, now += 250ms), s.read(60, 100, now += 250ms), s.read(60, 140, now += 250ms);
    require(s.bytes() == 0, "frames still to be filled count as another use's take");
}

// The tier's own growth is no swing and does not pass its room: a machine's free memory falls as a frame's bytes arrive, after the frame was made.
void growth_is_no_swing(const Fixture& f) {
    const Tier* held = nullptr;
    const size_t total = 14 * frame();
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 4 * frame(), [&] { return std::optional<size_t>(total - (held ? held->counts().filled * frame() : 0)); }, reads());
    held = &tier;
    tier.add_layer(kExperts, 64, kStride, {}, {});
    const auto read = [&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        tier.refresh();
    };
    read();
    for (uint32_t at = 0; at < 9; at += 3) {
        const Wave wave{{at, at}, {at + 1, at + 1}, {at + 2, at + 2}};
        Tier::Use uses[3];
        tier.take(0, wave.pairs.data(), 3, uses);
        require(uses[0].fill && uses[2].fill, "a tier with room gave a pull no frame to fill");
        read();
        require(tier.counts().filled == at && tier.counts().budget <= 10 * frame(), "frames whose bytes are still to come let the tier grow past its room, to " + std::to_string(tier.counts().budget / frame()) + " frames");
        tier.done(uses, 3, true);
        read();
    }
    const Tier::Counts c = tier.counts();
    require(c.held == 9 && c.filled == 9 && !c.swing && !c.dropped, "a tier that grew alone counts " + std::to_string(c.swing) + " bytes as another use's");
}

// Memory the host's other uses take and return pass after pass costs the tier frames twice, as a peak that never comes again costs once: it leaves that much more free from then on, and no expert goes at the passes after.
void swing_moves_no_expert(const Fixture& f) {
    size_t other = 0;
    const Tier* held = nullptr;
    const size_t total = 14 * frame();
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 4 * frame(), [&] { return std::optional<size_t>(total - std::min(total, other + (held ? held->counts().held * frame() : 0))); }, reads());
    held = &tier;
    tier.add_layer(kExperts, 64, kStride, {}, {});
    Reader r(f, &tier);
    const auto pull = [&] {
        for (uint32_t e = 0; e < 10; ++e) r.copy(Wave{{e, e}}, 0);
    };
    const auto read = [&](size_t frames) {
        other = frames * frame();
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        tier.refresh();
    };
    pull();
    require(tier.counts().held == 10, "the tier did not take its room");
    read(0);
    for (int pass = 0; pass < 3; ++pass) {
        read(2);
        const Tier::Counts c = tier.counts();
        require(c.dropped == (pass ? 4 : 2) && c.held == 8 && c.swing == (pass > 1 ? 2 * frame() : 0), ("pass " + std::to_string(pass) + " left " + std::to_string(c.held) + " experts after " + std::to_string(c.dropped) + " given back").c_str());
        read(0);
        pull();
    }
    // A swing past the reserve is left free in its place.
    read(6), read(0), read(6), read(0), read(6);
    require(tier.counts().reserve == 6 * frame() && total - other - tier.counts().held * frame() >= 6 * frame(), "a tier whose host takes more than the reserve at once leaves only the reserve");
}

// Only bytes that arrived take a frame's memory: a failed fill of a fresh frame leaves it still to be filled, its next fill counts it, and a failed refill of a filled one changes nothing.
void failed_fill_takes_nothing() {
    const Tier* held = nullptr;
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [&] { return std::optional<size_t>(3 * frame() - (held ? held->counts().filled * frame() : 0)); }, reads());
    held = &tier;
    tier.add_layer(kExperts, 0, kStride, {}, {});
    const auto fill = [&](std::initializer_list<uint32_t> experts, bool ok) {
        Wave wave{};
        for (const uint32_t e : experts) wave.pairs.insert(wave.pairs.end(), {e << 16 | e, 1u});
        std::vector<Tier::Use> uses(wave.n());
        tier.take(0, wave.pairs.data(), wave.n(), uses.data());
        const bool filled = std::all_of(uses.begin(), uses.end(), [](const Tier::Use& u) { return u.fill; });
        tier.done(uses.data(), wave.n(), ok);
        return filled;
    };
    const auto counts = [&](size_t filled) { return tier.counts().filled == filled && tier.counts().held == 3; };
    require(fill({0, 1, 2}, false) && counts(0), "a failed fill counts its fresh frames as filled");
    require(fill({3, 4}, true) && counts(2) && fill({5}, true) && counts(3), "a freed frame's next fill does not count it");
    // Its need rises with each pull until it takes a frame of the others.
    int pulls = 0;
    while (!fill({6}, false) && pulls < 16) ++pulls;
    require(pulls < 16 && counts(3), "a failed refill counts a frame's memory as given back");
}

// Another use's first allocation, larger than the reserve and made between two readings while a wave holds every frame: the tier takes nothing more and gives back what the reserve lacks once the wave ends.
void cold_take_beside_pins() {
    size_t other = 0;
    const Tier* held = nullptr;
    const size_t total = 14 * frame();
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 4 * frame(), [&] { return std::optional<size_t>(total - std::min(total, other + (held ? held->counts().filled * frame() : 0))); }, reads());
    held = &tier;
    tier.add_layer(kExperts, 64, kStride, {}, {});
    Wave wave{}, late{{12, 12}, {13, 13}};
    for (uint32_t e = 0; e < 10; ++e) wave.pairs.insert(wave.pairs.end(), {e << 16 | e, 1u});
    tier.refresh(true);
    Tier::Use uses[10], more[2];
    tier.take(0, wave.pairs.data(), 10, uses);
    tier.done(uses, 10, true);
    require(tier.counts().held == 10 && tier.counts().filled == 10, "the tier did not take its room");
    tier.take(0, wave.pairs.data(), 10, uses);
    other = 5 * frame();
    tier.refresh(true);
    tier.take(0, late.pairs.data(), 2, more);
    require(!more[0].fill && !more[1].fill && tier.counts().held == 10 && !tier.counts().dropped, "a tier past its room took a frame, or gave back one a wave holds");
    tier.done(more, 2, true);
    tier.done(uses, 10, true);
    // The free memory is read as none where the allocation went past it, so the second reading sees what the first gave back.
    tier.refresh(true), tier.refresh(true);
    require(tier.counts().held == 5 && total - other - tier.counts().held * frame() == 4 * frame(), "the reserve is not whole again after the wave, with " + std::to_string(tier.counts().held) + " frames held");
}

// A shrink gives back every frame nothing holds and keeps the one a wave is copying from.
void shrink_frees_idle(const Fixture& f) {
    std::optional<size_t> room = (100 + 4) * frame();
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 100 * frame(), [&] { return room; }, reads());
    tier.add_layer(kExperts, 64, kStride, {}, {});
    Reader r(f, &tier);
    r.copy(Wave{{0, 0}, {1, 1}, {2, 2}, {3, 3}}, 0);
    require(tier.counts().held == 4, "the tier did not take its room");
    const Wave hold{{4, 2}};
    Tier::Use uses[1];
    tier.take(0, hold.pairs.data(), 1, uses);
    require(uses[0].frame && !uses[0].fill, "a kept expert's pull was not given its frame");
    room = 0;
    tier.refresh(true);
    require(tier.counts().held == 1 && tier.holds(0, 2) && tier.counts().dropped == 3, "a shrink freed a frame in use or kept idle ones");
    tier.done(uses, 1, true);
    tier.refresh(true);
    require(tier.counts().held == 0 && !tier.holds(0, 2), "a shrink kept a frame nothing holds");
    require(r.copy(Wave{{5, 2}}, 1) == 0 && r.holds(0, 2, 1), "a tier with no room served a pull");
}

// The load fills warm frames inside the budget and none past it, and the first pull of a warmed expert reads no file bytes; a tier of no frames serves nothing.
void warm_serves_first_pull(const Fixture& f) {
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(3 * frame()); }, reads());
    tier.add_layer(kExperts, 0, kStride, {}, {});
    for (uint32_t e = 0; e < 4; ++e) {
        uint8_t* to = tier.warm(0, e);
        require((to != nullptr) == (e < 3), "a warm frame was refused inside the budget or given past it");
        for (int i = 0, off = 0; to && i < 3; off += int(kStride[i]), ++i) std::memcpy(to + off, f.bytes.data() + f.at(0, i) + e * kStride[i], kStride[i]);
    }
    require(tier.counts().warmed == 3 && tier.holds(0, 2) && !tier.holds(0, 3) && tier.holds(0, 2) + frame() <= tier.data() + tier.size() && tier.frame() == frame(), "the tier does not hold what the load filled");
    require(size_t(tier.holds(0, 2)) % (size_t(2) << 20) == 0 && tier.pitch() % (size_t(2) << 20) == 0 && tier.pitch() >= tier.frame() && tier.counts().held == 3, "a frame does not start a 2 MiB block of its own");
    Reader r(f, &tier);
    require(r.copy(Wave{{0, 0}, {1, 1}, {2, 2}}, 1) == 3 && r.holds(0, 0, 0) && r.holds(2, 2, 0), "a warmed expert's first pull read the file");
    // Past the warm budget an expert is read from the file, and takes a warm frame once more rows picked it than that frame's.
    require(r.copy(Wave{{3, 3}}, 1) == 0 && r.holds(0, 3, 1) && tier.counts().evicted == 0, "an expert past the warm budget was served, or took a frame of one picked as often");
    require(r.copy(Wave{{3, 3}}, 1) == 0 && tier.counts().fills == 1 && tier.counts().evicted == 1, "an expert past the warm budget did not take the frame of one picked less");

    Tier none(kStride[0] + kStride[1] + kStride[2], 0, 0, [] { return std::optional<size_t>(64 * frame()); }, reads());
    none.add_layer(kExperts, 64, kStride, {}, {});
    Reader n(f, &none);
    require(!none.warm(0, 1) && n.copy(Wave{{0, 1}, {1, 2}}, 1) == 0 && n.holds(1, 2, 1) && none.counts().held == 0 && none.counts().passed == 2, "a tier of no frames kept or served a pull");
}

// Where not every expert fits, the load warms the routing profile's most picked experts of every layer up to the budget, none a card starts with and none the profile never picked.
// With `every` it warms those too and then the cards' own, most picked first, so a card's expert a prompt pushes out of its slot is still in memory.
void warm_ranked_takes_profile_top() {
    std::vector<double> a(kExperts, 0.0), b(kExperts, 0.0);
    a[1] = 0.30, a[5] = 0.20, a[7] = 0.05, b[2] = 0.25, b[9] = 0.10, b[11] = 0.02;
    Tier tier(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, reads());
    tier.add_layer(kExperts, 2, kStride, {1}, a);
    tier.add_layer(kExperts, 2, kStride, {}, b);
    require(tier.warm_ranked(false) == 4 && tier.counts().warmed == 4, "the load did not warm as many experts as the budget holds");
    require(tier.holds(1, 2) && tier.holds(0, 5) && tier.holds(1, 9) && tier.holds(0, 7) && !tier.holds(0, 1) && !tier.holds(1, 11), "the load warmed other than the profile's most picked experts without a card");

    Tier roomy(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(64 * frame()); }, reads());
    roomy.add_layer(kExperts, 2, kStride, {1}, a);
    roomy.add_layer(kExperts, 2, kStride, {}, b);
    require(roomy.warm_ranked(false) == 5 && !roomy.holds(0, 0) && !roomy.holds(0, 1), "the load warmed an expert the profile never picked, or a card's");
    require(roomy.warm_ranked(true) == 2 * kExperts - 5 && roomy.counts().warmed == 2 * kExperts && roomy.holds(0, 1), "with every expert, the load did not warm each one, a card's too");

    Tier tight(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>((2 * kExperts - 1) * frame()); }, reads());
    tight.add_layer(kExperts, 2, kStride, {5, 1}, a);
    tight.add_layer(kExperts, 2, kStride, {}, b);
    require(tight.warm_ranked(true) == 2 * kExperts - 1 && tight.holds(0, 1) && !tight.holds(0, 5) && tight.holds(0, 0) && tight.holds(1, 15), "short of one frame, the load did not leave out the cards' least picked expert");

    // The edges of the room: frames for the experts without a card and no more warm none of the cards', and one frame fewer, which the load does not call with `every`, warms the profile's picks alone.
    Tier exact(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>((2 * kExperts - 2) * frame()); }, reads());
    exact.add_layer(kExperts, 2, kStride, {5, 1}, a);
    exact.add_layer(kExperts, 2, kStride, {}, b);
    require(exact.warm_ranked(true) == 2 * kExperts - 2 && !exact.holds(0, 1) && !exact.holds(0, 5) && exact.holds(0, 0) && exact.holds(1, 15), "with frames for the experts without a card alone, the load warmed a card's or left one of the others out");
    Tier under(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>((2 * kExperts - 3) * frame()); }, reads());
    under.add_layer(kExperts, 2, kStride, {5, 1}, a);
    under.add_layer(kExperts, 2, kStride, {}, b);
    require(under.warm_ranked(false) == 4 && under.holds(0, 7) && under.holds(1, 2) && under.holds(1, 9) && under.holds(1, 11) && !under.holds(0, 1) && !under.holds(0, 5), "short of the experts without a card, the load warmed other than the profile's picks among them");
}

// Each stack of a frame's expert starts as far into a page as it does in its file, so a read around the cache lands in place.
void frames_in_step(const Fixture& f) {
    constexpr uint64_t kLead[3] = {1312, 2080, 32};
    backend::ExpertSlots c;
    Ring::Source s{};
    Reader file(f, nullptr);
    for (int i = 0; i < 3; ++i) s.file[i] = &file.file, s.file_at[i] = f.at(0, i) + kLead[i], c.stack[i].stride = kStride[i], c.stack[i].file = s.file[i], c.stack[i].file_at = s.file_at[i];
    const backend::ExpertShape shape = s.shape = c.shape();
    const size_t bytes = Tier::whole_pages(shape.end);
    Tier tier(shape.end, kExperts, 0, [=] { return std::optional<size_t>(4 * bytes); }, reads());
    tier.add_layer(kExperts, 8, shape, {}, {});
    Reader r(f, &tier);
    s.tier = &tier, s.one_row = true, s.reply = true, s.counts = &r.counts;
    tier.tick(Tier::kPick);
    Wave w{{0, 3}, {1, 6}};
    uint8_t* const to[3] = {r.ring[0].data(), r.ring[1].data(), r.ring[2].data()};
    require(copy_wave(s, Wave(w).pairs.data(), w.n(), to, 0, r.pool, r.held, r.paths) == 0 && tier.holds(0, 3) && tier.holds(0, 6), "a wave did not fill its experts' frames");
    for (const uint32_t e : {3u, 6u}) {
        const uint8_t* const at = tier.holds(0, e);
        for (int i = 0; i < 3; ++i) {
            const uint8_t* const stack = at + shape.at[i];
            require(size_t(stack - tier.data()) % core::page_size() == kLead[i], "a stack of a frame's expert is not in step with its file offset");
            require(std::equal(stack, stack + kStride[i], f.bytes.begin() + (std::ptrdiff_t)(f.at(0, i) + kLead[i] + e * kStride[i])), "a frame in step does not hold its expert's bytes");
        }
    }
    require(copy_wave(s, Wave(w).pairs.data(), w.n(), to, 0, r.pool, r.held, r.paths) == 2 && r.ring[2][kStride[2] + 5] == f.bytes[f.at(0, 2) + kLead[2] + 6 * kStride[2] + 5], "a frame in step did not serve its expert");
    // A stack whose stored expert is not whole pages has its experts at several phases, so it takes none and follows the stack before it.
    c.stack[1].stride = kStride[1] + 16;
    const backend::ExpertShape odd = c.shape();
    require(c.one_phase(0) && !c.one_phase(1) && c.one_phase(2) && odd.at[0] == kLead[0] && odd.at[1] == kLead[0] + kStride[0] && odd.at[2] % core::page_size() == kLead[2],
            "a stack whose experts lie at several page phases took one, or moved the others");
}

constexpr size_t kBytes = kStride[0] + kStride[1] + kStride[2];

void warm_from(const Fixture& f, Tier& t, uint32_t layer, uint32_t e) {
    uint8_t* to = t.warm(layer, e);
    for (int i = 0, off = 0; i < 3; off += int(kStride[i]), ++i) std::memcpy(to + off, f.bytes.data() + f.at(0, i) + e * kStride[i], kStride[i]);
}
bool is_expert(const Fixture& f, const uint8_t* p, size_t e) {
    for (int i = 0, off = 0; i < 3; off += int(kStride[i]), ++i)
        for (size_t k = 0; k < kStride[i]; k += 509)
            if (p[off + k] != f.byte(0, i, e, k)) return false;
    return true;
}

// A prompt's pull takes a free frame and pushes no expert out of the tier, a card resident's neither, while a reply's takes the least needed one's.
void prompt_displaces_none(const Fixture& f) {
    Tier t(kBytes, kExperts, 0, [] { return std::optional<size_t>(2 * frame()); }, reads());
    t.add_layer(kExperts, 4, kStride, {6, 7, 8, 9}, {});
    warm_from(f, t, 0, 6), warm_from(f, t, 0, 7);
    Tier::Use u[1];
    const Wave none({{0xffff, 2}}, false), reply({{0xffff, 2}});
    for (int i = 0; i < 6; ++i) {
        t.take(0, none.pairs.data(), 1, u);
        require(!u[0].frame, "a prompt's pull took a frame from an expert of the tier");
        t.done(u, 1, true);
    }
    require(t.holds(0, 6) && t.holds(0, 7) && !t.holds(0, 2) && t.counts().evicted == 0, "a prompt's pull pushed an expert out of the tier");
    t.take(0, reply.pairs.data(), 1, u);
    require(u[0].frame && u[0].fill && t.counts().evicted == 1, "a reply's pull did not take the frame of a card resident the card holds");
    t.done(u, 1, true);
}

// The tier's record of which expert each card slot holds starts with the load's cards, follows each pull into its slot, a prompt's too, and goes back to the slots' experts or empty with reseat.
void slot_record_follows_cards() {
    Tier t(kBytes, kExperts, 0, [] { return std::optional<size_t>(0); }, reads());
    t.add_layer(kExperts, 2, kStride, {3, 5}, {});
    require(t.seated(0, 3) == 0u && t.seated(0, 5) == 0u && !t.seated(0, 1), "the record did not start with the load's cards");
    Tier::Use u[1];
    const Wave into0({{0, 1}}), into1({{1, 2}}, false), stray({{0xffff, 4}});
    t.take(0, into0.pairs.data(), 1, u);
    t.done(u, 1, true);
    require(t.seated(0, 1) == 1u && !t.seated(0, 3) && t.seated(0, 5) == 1u, "a pull into a slot did not take the record from the expert the slot held");
    t.take(0, into1.pairs.data(), 1, u);
    t.done(u, 1, true);
    require(t.seated(0, 2) == 1u && !t.seated(0, 5) && t.seated(0, 1) == 2u, "a prompt's pull into a slot was not recorded at its layer's pull count");
    t.take(0, stray.pairs.data(), 1, u);
    t.done(u, 1, true);
    require(!t.seated(0, 4) && t.seated(0, 1) == 3u && t.seated(0, 2) == 2u, "a pull with no slot changed the record, or was not counted");
    t.reseat(0, {3, 5});
    require(t.seated(0, 3) == 0u && t.seated(0, 5) == 0u && !t.seated(0, 1) && !t.seated(0, 2), "reseat did not put the record back to the slots' experts");
    t.reseat(0, {});
    for (uint32_t e = 0; e < kExperts; ++e) require(!t.seated(0, e), "an emptied layer's record still names an expert on a card");
}

// A slot's expert replaced and pulled back, both ways through the record, then moved by a held pass that ends: the slot keeps what its wave put there, so no rollback takes the record back.
void slot_record_after_rollback() {
    Tier t(kBytes, kExperts, 0, [] { return std::optional<size_t>(0); }, reads());
    t.add_layer(kExperts, 2, kStride, {3, 5}, {});
    Tier::Use u[1];
    const Wave to_b({{0, 1}}), back_a({{0, 3}}), held({{1, 7}});
    t.take(0, to_b.pairs.data(), 1, u);
    t.done(u, 1, true);
    t.take(0, back_a.pairs.data(), 1, u);
    t.done(u, 1, true);
    require(t.seated(0, 3) == 1u && !t.seated(0, 1) && t.seated(0, 5) == 2u, "a slot's expert replaced and pulled back did not leave the record naming it from its return");
    t.take(0, held.pairs.data(), 1, u, {9});
    t.done(u, 1, true);
    t.end_holds(9);
    require(t.seated(0, 7) == 1u && !t.seated(0, 5) && t.seated(0, 3) == 2u, "a held pass that ended took back the record of the slot its wave moved");
}

// What the rows of a cached step add, from the runs of its call in either order (RowRun::reply), never from their extents: each row its own prompt's or reply's and its own request's, however many the step has.
// A step reads first where a row continues a reply.
void adds_from_runs() {
    using R = backend::RowRun;
    using Adds = Ring::Adds;
    constexpr uint32_t one = backend::ExpertTier::kPick, reply = one | Adds::kReplyBit;
    const auto of = [](const std::vector<R>& runs) { return Ring::adds_of(runs.empty() ? 1 : runs.back().end, {runs.data(), runs.size()}); };
    using W = std::vector<uint32_t>;
    const uint32_t three = backend::ExpertTier::prompt_pick(3);
    const Adds mixed = of({{3, 3, false}, {4, 1, true}}), switched = of({{1, 1, true}, {2, 1, true}, {5, 4, false}});
    require(mixed.reply && mixed.rows == W{three, three, three, reply} && mixed.all == 3 * three + one && switched.reply && switched.rows == W{reply, reply, three, three, three}, "a mixed step does not read first, or marks other rows than its reply's, in one of its run orders");
    const Adds replies = of({{1, 1, true}, {3, 1, true}}), prompt = of({{1, 1, false}}), none = of({});
    require(replies.reply && replies.rows.empty() && replies.word == reply && replies.all == 3 * one, "a step of replies alone does not read first, or not every row adds alike");
    require(!prompt.reply && prompt.word == one && !none.reply && none.word == one && none.rows.empty(), "a one-token prompt's step, or one without runs, reads as a reply's");
    // A kernel finds entry j's row by the high word of a product, which must be the division's at both ends of a row, up to the last entry it is exact for.
    for (uint64_t k = 1; k <= 64; ++k)
        for (const uint64_t row : {uint64_t(1), uint64_t(2), uint64_t(3), uint64_t(4095), (uint64_t(1) << 31) / k / k})
            for (const uint64_t j : {row * k - 1, row * k}) require(j * k >= uint64_t(1) << 31 || (2 * j * Adds::by_row(k)) >> 32 == j / k, "entry " + std::to_string(j) + " of rows of " + std::to_string(k) + " has another row by the factor than by the division");
    // Every request the tier counts apart in one step, each with two rows of a prompt and one of a reply.
    std::vector<R> runs;
    for (uint32_t r = 0; r <= backend::kExpertTurns; ++r) runs.push_back({3 * r + 2, 9, false, 4, false, r}), runs.push_back({3 * r + 3, 1, true, 0, false, r});
    const Adds all = of(runs);
    require(all.rows.size() == 3 * runs.size() / 2 && all.turns == ~uint64_t(0), "a step of every request leaves some out");
    for (uint32_t r = 0; r <= backend::kExpertTurns; ++r)
        require(all.rows[3 * r] == (one / 2 | r << Adds::kTurnAt) && all.rows[3 * r + 1] == all.rows[3 * r] && all.rows[3 * r + 2] == (reply | r << Adds::kTurnAt), "a row of request " + std::to_string(r) + " adds to another's picks");
    for (const uint32_t r : {31u, 32u, backend::kExpertTurns}) {
        const Adds a = of({{2, 1, true, 0, false, r}});
        require(a.rows.empty() && a.word == (reply | r << Adds::kTurnAt) && a.turns == uint64_t(1) << r, "a step of request " + std::to_string(r) + " alone names another");
    }
    // Two prompts end in one step beside one that goes on: the one with a set asks its layer's net.
    const Adds asks = of({{2, 9, false, 9, false, 1, 0, false, true}, {4, 9, false, 2, true, 2, 0, false, true}, {5, 9, false, 1, true, 40}});
    require(asks.asks == W{2}, "a step does not say who asks a net");
    bool refused = false;
    try {
        of({{1, 1, true, 0, false, backend::kExpertTurns + 1}});
    } catch (const std::logic_error&) {
        refused = true;
    }
    require(refused, "a request past the rows of picks is taken for another");
}

// Each link's busy time is the time at least one transfer was on it: a wave's file reads count on the disk link, the tier's and the wave's own, its copies from memory on the card's copy link, and a wave of both is counted as mixed.
void links_count_busy_time(const Fixture& f) {
    core::LinkClock c;
    const auto began = std::chrono::steady_clock::now();
    c.enter(), c.enter();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    c.leave();
    require(c.busy_ns() >= 5000000 && c.peak() == 2 && c.uses() == 2, "a link with two transfers at once did not count their time once");
    c.leave();
    const std::chrono::nanoseconds passed = std::chrono::steady_clock::now() - began;
    const uint64_t busy = c.busy_ns();
    require(c.sum_ns() > busy && c.sum_ns() <= 2 * busy, "a link's summed time is not its transfers' own times added");
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    require(c.busy_ns() == busy && busy <= uint64_t(passed.count()), "an idle link counted time");

    format::ReadQueue q;
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, q);
    tier.add_layer(kExperts, 64, kStride, {}, {});
    Reader r(f, &tier);
    const auto ns = [](const std::atomic<uint64_t>& v) { return v.load(); };
    require(r.copy(Wave{{0, 3}, {1, 5}}, 0) == 0, "a first read was served from host memory");
    const uint64_t disk = ns(r.counts.disk_ns);
    require(disk > 0 && q.link().busy_ns() > 0 && q.link().uses() == 6 && q.link().peak() >= 1 && ns(r.counts.mixed) == 0, "a wave's file reads were not counted on the disk link");
    require(r.copy(Wave{{2, 5}, {3, 3}}, 1) == 2, "a kept expert's second pull was not served from host memory");
    require(ns(r.counts.disk_ns) == disk && q.link().uses() == 6 && ns(r.counts.copy_ns) > 0 && ns(r.counts.mixed) == 0, "a wave served from memory counted on the disk link, or not on its card's copy link");
    require(r.copy(Wave{{4, 3}, {5, 7}}, 0) == 1 && ns(r.counts.mixed) == 1 && ns(r.counts.disk_ns) > disk && q.link().uses() == 9, "a wave of a kept expert and a file read was not counted as mixed");
    // A prompt's pull is the queue's too: it fills a frame while one is free, and past that it displaces nothing.
    require(r.copy(Wave({{6, 9}}, false), 0, false) == 0 && r.holds(0, 9, 0) && tier.holds(0, 9) && tier.counts().used == 4 && q.link().uses() == 12, "a prompt wave's read did not go through the queue into the free frame");
    require(r.copy(Wave({{7, 11}}, false), 0, false) == 0 && r.holds(0, 11, 0) && !tier.holds(0, 11) && tier.counts().evicted == 0 && q.link().uses() == 15, "a prompt's pull took a needed expert's frame");
}

void held_layer_reads_once(const Fixture& f) {
    Tier tier(kStride[0] + kStride[1] + kStride[2], 3 * kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, reads());
    for (int l = 0; l < 3; ++l) tier.add_layer(kExperts, l ? 2 : 0, kStride, {}, {});
    Reader r(f, &tier);
    // Decode pulls of layer 0 fill the four frames.
    for (uint32_t e = 0; e < 4; ++e) r.copy(Wave{{e % 2, e}}, 0);
    require(tier.counts().used == 4 && tier.holds(0, 0) && tier.holds(0, 3), "decode pulls did not fill the tier");
    // A held layer of two slots runs experts 1 and 2, then 3 over 1's slot, then 1 again: the last pull's source points at other bytes, so it shows the frame served it.
    require(r.copy(Wave{{{0, 1}, {1, 2}}, false}, 0, false, 1, 1) == 0 && tier.holds(1, 1) && tier.holds(1, 2), "a held pull got no frame on a tier full of higher needs");
    r.copy(Wave{{{0, 3}}, false}, 0, false, 1, 1);
    require(r.copy(Wave{{{0, 1}}, false}, 1, false, 1, 1) == 1 && r.holds(0, 1, 0), "an expert of a held layer was read from its file twice");
    Tier::Counts c = tier.counts();
    require(c.held_reads == 3 && c.held_hits == 1 && c.held_passed == 0, "a held layer's reads and hits were not counted");
    require(c.held_ns > 0 && c.held_disk_ns > 0 && c.held_disk_ns <= c.held_ns, "a held layer's time and its disk reads' were not counted");
    // A one-row tail of a held step keeps the prompt's policy.
    r.copy(Wave{{{1, 4}}, false}, 0, true, 1, 1);
    require(tier.holds(1, 1) && tier.holds(1, 2) && tier.holds(1, 3) && tier.holds(1, 4), "a held step's one-row tail got no frame");
    // With every frame kept, the layer's next expert is read without one: trading a kept expert for it saves no read.
    require(r.copy(Wave{{{0, 5}}, false}, 0, false, 1, 1) == 0 && !tier.holds(1, 5) && tier.counts().held_passed == 1 && tier.counts().held_reads == 5, "a held pull took a frame its own layer keeps");
    // Closed, the layer's frames go first to the next held layer.
    tier.close(1, 1);
    require(r.copy(Wave{{{0, 7}, {1, 8}}, false}, 0, false, 2, 1) == 0 && tier.holds(2, 7) && tier.holds(2, 8) && tier.counts().used == 4, "a closed layer's frames did not go to the next held layer");
    // A pass that ends before its layer's last step, cancelled or faulted, ends its holds itself: a decode pull then ranks against those frames by need again.
    tier.end_holds(1);
    for (const uint32_t e : {9u, 9u, 10u, 10u}) r.copy(Wave{{0, e}}, 0);
    require(tier.holds(0, 10) && !(tier.holds(2, 7) && tier.holds(2, 8)), "a held layer outlived its pass");
}

// A hold belongs to a pass and a layer: two passes at two layers, and one pass at two layers, each keep their frames until their own close or their pass's end, and a wave of no pass closes nothing.
void held_layers_by_pass(const Fixture& f) {
    Tier tier(kStride[0] + kStride[1] + kStride[2], 4 * kExperts, 0, [] { return std::optional<size_t>(5 * frame()); }, reads());
    for (int l = 0; l < 5; ++l) tier.add_layer(kExperts, 2, kStride, {}, {});
    Reader r(f, &tier);
    const auto kept = [&] { return tier.holds(1, 1) && tier.holds(1, 2) && tier.holds(2, 3) && tier.holds(2, 4); };
    // A decode pull's frame of a layer to come, then pass 1 at layer 1 and pass 2 at layer 2 fill the tier.
    r.copy(Wave{{0, 0}}, 0, true, 4);
    r.copy(Wave{{{0, 1}, {1, 2}}, false}, 0, false, 1, 1);
    r.copy(Wave{{{0, 3}, {1, 4}}, false}, 0, false, 2, 2);
    require(tier.holds(4, 0) && kept() && tier.counts().used == 5, "two held passes did not fill the tier");
    // Pass 1 comes to layer 2 while it still holds layer 1, so layer 2 is its early layer: its miss takes no frame of a layer in use, and passes.
    require(r.copy(Wave{{{0, 5}}, false}, 0, false, 2, 1) == 0 && !tier.holds(2, 5) && tier.holds(4, 0) && kept() && tier.counts().held_passed == 1, "a pass's early layer took a frame of a layer in use");
    // A wave of no pass between two held steps closes nothing, and gets no kept frame.
    r.copy(Wave{{1, 9}}, 0);
    require(kept(), "a wave of no pass closed another pass's layer");
    // Pass 1's running layer takes the frame that is not kept, whatever its need, and with every frame kept its next miss passes.
    require(r.copy(Wave{{{0, 6}}, false}, 0, false, 1, 1) == 0 && tier.holds(1, 6) && kept(), "a held layer's miss took a kept frame, or none");
    require(r.copy(Wave{{{1, 7}}, false}, 0, false, 1, 1) == 0 && !tier.holds(1, 7) && kept() && tier.holds(1, 6) && tier.counts().held_passed == 2, "a miss on a tier of kept frames pushed one out");
    // Pass 1 closes layer 1 and pass 2 layer 2: layer 1 is closed, and layer 2 stays kept for pass 1.
    // A close by pass 2 of layer 1, which it does not hold, closes nothing.
    tier.close(2, 1);
    require(kept(), "a close by a pass that does not hold the layer closed it");
    tier.close(1, 1);
    tier.close(2, 2);
    require(r.copy(Wave{{{0, 7}, {1, 8}}, false}, 0, false, 3, 2) == 0 && tier.holds(3, 7) && tier.holds(3, 8) && tier.holds(2, 3) && tier.holds(2, 4), "a pass's close took the layer from the other pass that holds it");
    // Pass 1 ends, cancelled: its layer 2 closes, and pass 2's layer 3 stays kept.
    tier.end_holds(1);
    require(r.copy(Wave{{{0, 9}, {1, 10}}, false}, 0, false, 3, 2) == 0 && r.copy(Wave{{{0, 11}}, false}, 0, false, 3, 2) == 0 && tier.holds(3, 7) && tier.holds(3, 8) && tier.holds(3, 9) && tier.holds(3, 10) && tier.holds(3, 11),
            "an ended pass's frames did not go to the held layer");
    require(r.copy(Wave{{{1, 12}}, false}, 0, false, 3, 2) == 0 && !tier.holds(3, 12) && tier.holds(3, 7) && tier.holds(3, 11), "a pass's end let go another pass's frames");
    // A pass that holds nothing ends nothing, and after the last pass ended a decode pull takes a frame by its need.
    tier.end_holds(7);
    require(r.copy(Wave{{{0, 13}}, false}, 0, false, 3, 2) == 0 && !tier.holds(3, 13), "the end of a pass without holds closed a layer");
    tier.end_holds(2);
    r.copy(Wave{{0, 13}}, 0);
    require(tier.holds(0, 13), "a layer stayed kept after its last pass ended");
}

// A reply's wave between two held steps leaves the layer kept: its decode pull finds no frame to take.
void held_survives_unheld_wave(const Fixture& f) {
    Tier tier(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(2 * frame()); }, reads());
    for (int l = 0; l < 2; ++l) tier.add_layer(kExperts, 2, kStride, {}, {});
    Reader r(f, &tier);
    r.copy(Wave{{{0, 1}, {1, 2}}, false}, 0, false, 1, 1);
    r.copy(Wave{{0, 3}}, 0);
    require(tier.holds(1, 1) && tier.holds(1, 2) && !tier.holds(0, 3), "a wave of no pass let go a held layer's frames");
}

// A pass's early layer is an ordinary one once the pass closes its earlier layer: its miss then takes a frame of a layer in use, which an early miss leaves.
void early_layer_turns_ordinary(const Fixture& f) {
    Tier tier(kStride[0] + kStride[1] + kStride[2], 3 * kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, reads());
    for (int l = 0; l < 4; ++l) tier.add_layer(kExperts, 2, kStride, {}, {});
    Reader r(f, &tier);
    r.copy(Wave{{0, 0}}, 0, true, 3);
    r.copy(Wave{{{0, 1}, {1, 2}}, false}, 0, false, 1, 1);
    // Early, layer 2 takes the fresh frame and then passes, the decode pull's frame left alone.
    r.copy(Wave{{{0, 3}}, false}, 0, false, 2, 1);
    r.copy(Wave{{{1, 4}}, false}, 0, false, 2, 1);
    require(tier.holds(2, 3) && !tier.holds(2, 4) && tier.holds(3, 0) && tier.counts().held_passed == 1, "an early layer took a frame of a layer in use");
    // Layer 1 closed, layer 2 is the pass's running layer: two misses take the closed layer's frames, and the third the decode pull's.
    tier.close(1, 1);
    r.copy(Wave{{{0, 4}, {1, 5}}, false}, 0, false, 2, 1);
    require(tier.holds(2, 4) && tier.holds(2, 5) && tier.holds(3, 0), "a closed layer's frames did not go first");
    r.copy(Wave{{{0, 6}}, false}, 0, false, 2, 1);
    require(tier.holds(2, 6) && !tier.holds(3, 0) && tier.counts().held_passed == 1, "a layer stayed early after its pass closed the earlier one");
    tier.end_holds(1);
}

// A layer is behind the held passes only where every one of them has passed it: a second pass at a layer the first one closed makes its frames ones to keep, until that pass closes it too.
void behind_every_pass(const Fixture& f) {
    Tier tier(kStride[0] + kStride[1] + kStride[2], 3 * kExperts, 0, [] { return std::optional<size_t>(6 * frame()); }, reads());
    for (int l = 0; l < 3; ++l) tier.add_layer(kExperts, 2, kStride, {}, {});
    Reader r(f, &tier);
    const auto of_layer_0 = [&] { return (tier.holds(0, 0) ? 1 : 0) + (tier.holds(0, 1) ? 1 : 0) + (tier.holds(0, 9) ? 1 : 0); };
    // Pass 1 leaves layer 0 closed with three frames, holds layer 1 and fills the tier from its early layer 2, whose next miss takes a closed frame.
    r.copy(Wave{{{0, 0}, {1, 1}}, false}, 0, false, 0, 1);
    r.copy(Wave{{{0, 9}}, false}, 0, false, 0, 1);
    tier.close(1, 0);
    r.copy(Wave{{{0, 2}}, false}, 0, false, 1, 1);
    r.copy(Wave{{{0, 3}, {1, 4}}, false}, 0, false, 2, 1);
    r.copy(Wave{{{0, 5}}, false}, 0, false, 2, 1);
    require(tier.holds(2, 5) && of_layer_0() == 2 && tier.counts().held_passed == 0, "an early layer took no closed layer's frame");
    // Pass 2 comes to layer 0: its miss takes no frame of its own layer, which trades one read for another, and pass 1's early miss finds no layer behind both.
    r.copy(Wave{{{0, 8}}, false}, 0, false, 0, 2);
    require(!tier.holds(0, 8) && of_layer_0() == 2 && tier.counts().held_passed == 1, "a held layer's miss took a frame of its own layer");
    r.copy(Wave{{{0, 6}}, false}, 0, false, 2, 1);
    require(!tier.holds(2, 6) && of_layer_0() == 2 && tier.counts().held_passed == 2, "an early layer took a frame of a layer another pass came back to");
    // Pass 2 closes layer 0, and the early miss takes its frames again.
    tier.close(2, 0);
    r.copy(Wave{{{0, 6}}, false}, 0, false, 2, 1);
    require(tier.holds(2, 6) && tier.counts().held_passed == 2, "a layer closed again gave an early layer no frame");
    tier.end_holds(1);
}

// The prompt's stream (docs/src/backends-expert_tier.md, The prompt's stream): layers whose experts 0 and 1 start in their two slots and whose later experts are the more needed.
struct Streamed {
    Tier tier;
    Reader r;
    Streamed(const Fixture& f, size_t n_layers, size_t frames, const std::vector<uint32_t>& sourced, uint64_t short_by = 0, bool ranked = true)
        : tier(kStride[0] + kStride[1] + kStride[2], n_layers * kExperts, 0, [frames] { return std::optional<size_t>(frames * frame()); }, reads()), r(f, &tier) {
        std::vector<double> need(kExperts);
        for (size_t e = 0; e < kExperts; ++e) need[e] = ranked ? double(e + 1) / 1000 : 0;
        for (size_t l = 0; l < n_layers; ++l) tier.add_layer(kExperts, 2, kStride, {0, 1}, need);
        const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
        // `short_by`: how far the file ends before the last expert's last stack does.
        const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), short_by ? f.bytes.size() + short_by - kExperts * kStride[2] : f.at(0, 2)};
        for (const uint32_t l : sourced) tier.source(l, file, at);
    }
    // The experts of `layer` in frames from expert `from` on.
    size_t in(uint32_t layer, uint32_t from = 0) const {
        size_t n = 0;
        for (uint32_t e = from; e < kExperts; ++e) n += tier.holds(layer, e) != nullptr;
        return n;
    }
    Tier::Counts counts() const { return tier.counts(); }
    // Until the stream has nothing queued, at most 10 s.
    void settle() const {
        for (int i = 0; i < 100000 && tier.counts().streaming; ++i) std::this_thread::sleep_for(std::chrono::microseconds(100));
        require(!tier.counts().streaming, "the stream did not end");
    }
};

// A held pass's first two layers are read before its first wave and one layer more as it comes to each, and its pulls read no file.
void stream_reads_next_layer(const Fixture& f) {
    Streamed s(f, 4, 4 * kExperts, {0, 1, 2, 3});
    s.tier.expect(1);
    s.settle();
    require(s.in(0) == kExperts - 2 && s.in(1) == kExperts - 2 && !s.tier.holds(0, 0) && !s.tier.holds(1, 1) && s.in(2) == 0, "a held pass's first two layers were not read ahead, or a third was");
    require(s.r.copy(Wave{{{0, 5}, {1, 9}}, false}, 1, false, 0, 1, true) == 2 && s.r.holds(0, 5, 0) && s.r.holds(1, 9, 0), "a pull of an expert the stream read went to the file");
    s.tier.close(1, 0);
    s.settle();
    require(s.in(2) == 0, "the stream read past the layer after the pass's");
    s.r.copy(Wave{{{0, 7}}, false}, 1, false, 1, 1, true);
    s.settle();
    require(s.in(2) == kExperts - 2 && s.in(3) == 0, "a pass at a layer had the next one unread");
    const Tier::Counts c = s.counts();
    require(c.stream_reads == 3 * (kExperts - 2) && c.stream_used == 3 && c.stream_unused == kExperts - 4 && c.held_reads == 0, "the stream's reads were miscounted");
    // Its end leaves the frames to their need, and nothing more is read.
    s.tier.end_holds(1);
    s.settle();
    require(s.counts().stream_unused == 3 * (kExperts - 2) - 3 && s.in(3) == 0, "an ended pass's unused reads were not counted, or its stream went on");
}

// The stream reads by need, leaves a nearer layer's frames alone, and gives them to a running layer's pull or a reply's before either reads past the tier.
void stream_gives_way(const Fixture& f) {
    {
        Streamed s(f, 3, 8, {0, 1, 2});
        s.tier.expect(1);
        s.settle();
        require(s.in(0) == 8 && s.in(0, 8) == 8 && s.in(1) == 0, "the stream did not go by need, or a later layer took a nearer one's frames");
    }
    // Five frames past layer 0's: layer 1's five most needed.
    Streamed s(f, 3, kExperts - 2 + 5, {0, 1, 2});
    s.tier.expect(1);
    s.settle();
    require(s.in(0) == kExperts - 2 && s.in(1) == 5 && s.in(1, 11) == 5, "the stream did not fill the frames the nearer layer left");
    // Expert 0 leaves its slot, and its pull takes the least needed of the farthest layer.
    s.r.copy(Wave{{{0, 2}}, false}, 0, false, 0, 1);
    s.r.copy(Wave{{{1, 0}}, false}, 0, false, 0, 1);
    s.settle();
    require(s.tier.holds(0, 0) && s.in(1) == 4 && !s.tier.holds(1, 11) && s.counts().held_passed == 0 && s.counts().stream_taken == 1, "a running layer's pull read past the tier beside the stream's frames");
    // A reply's pull of a need below every frame's does the same, and the stream does not take the frame back.
    s.r.copy(Wave{{0, 2}}, 0, true, 2);
    s.settle();
    require(s.tier.holds(2, 2) && s.in(1) == 3 && !s.tier.holds(1, 12) && s.counts().passed == 0 && s.counts().stream_taken == 2, "a reply's pull read past the tier beside the stream's frames, or lost its own to the stream");
}

// While experts of the running layer have no frame, the stream leaves it the room, a free frame included.
void stream_leaves_running_room(const Fixture& f) {
    // Layer 0 has no source, so its fifteen experts outside a frame or a slot stay with its pulls.
    Streamed s(f, 3, kExperts, {1, 2});
    s.r.copy(Wave{{{0, 2}}, false}, 0, false, 0, 1);
    s.settle();
    require(s.in(0) == 1 && s.in(1) == 1 && s.tier.holds(1, 15), "the stream took frames the running layer's pulls need");
    // At the layer's last step only its own waves' experts are still to come.
    s.r.copy(Wave{{{0, 3}}, false}, 0, false, 0, 1, true);
    s.settle();
    require(s.in(0) == 2 && s.in(1) == kExperts - 2, "the stream did not go on at the running layer's last step");
}

// Two passes far apart: the stream of the one ahead takes the frames behind both, or those farthest from either, and none the other comes to as soon.
void stream_between_two_passes(const Fixture& f) {
    for (const uint32_t from : {0u, 6u}) {
        Streamed s(f, 7, 10, {4, 6});
        for (uint32_t e = 12; e < kExperts; ++e) s.r.copy(Wave{{0, e}}, 0, true, from), s.r.copy(Wave{{0, e}}, 0, true, 2);
        require(s.in(from) == 4 && s.in(2) == 4, "decode pulls did not fill two layers");
        s.r.copy(Wave{{{0, 2}}, false}, 0, false, 1, 2, true);
        s.r.copy(Wave{{{0, 2}}, false}, 0, false, 3, 1, true);
        s.settle();
        require(s.in(4) == 4 && s.in(from) == 0 && s.in(2) == 4, "a stream took a frame another pass comes to as soon, or left one behind both or farther off");
        // The frames taken from a layer still to come are read again as the pass gets there, and counted.
        require(s.counts().held_again == 0, "a first read counted as one again");
        s.tier.close(1, 3);
        s.r.copy(Wave{{{0, 15}}, false}, 0, false, 4, 1, true);
        s.tier.close(1, 4);
        s.r.copy(Wave{{{0, 9}}, false}, 0, false, 5, 1, true);
        s.settle();
        require((s.counts().held_again > 0) == (from == 6), "an expert let go before its layer and read again was not counted");
    }
}

// As many of a layer's least needed experts as the last layer left unused take a free frame only.
void stream_tail_takes_free_frames(const Fixture& f) {
    Streamed s(f, 3, 2 * (kExperts - 2), {0, 1, 2});
    s.tier.expect(1);
    s.settle();
    s.r.copy(Wave{{{0, 5}, {1, 9}}, false}, 0, false, 0, 1, true);
    s.tier.close(1, 0);
    s.r.copy(Wave{{{0, 5}}, false}, 0, false, 1, 1, true);
    s.settle();
    require(s.counts().stream_unused == kExperts - 4 && s.in(2) == 2 && s.in(2, 14) == 2 && s.in(0) == kExperts - 4, "the stream took a frame for an expert its last layer says goes unused");
}

// A read that fails is not tried again: its pull reads the expert, and every other expert is read once.
void stream_skips_failed_read(const Fixture& f) {
    Streamed s(f, 2, 2 * kExperts, {1}, 1);
    s.r.copy(Wave{{{0, 2}}, false}, 0, false, 0, 1, true);
    s.settle();
    require(s.in(1) == kExperts - 3 && !s.tier.holds(1, 15) && s.counts().stream_reads == kExperts - 2 && s.counts().stream_dropped == 1, "a failed read of the stream was tried again, or stopped it");
    require(s.counts().filled + 1 == s.counts().held, "a frame whose read ahead failed counts as filled");
    // Another pass's hold at the layer changes nothing of that, nor does the first one's end.
    s.r.copy(Wave{{{0, 3}}, false}, 0, false, 0, 2, true);
    s.tier.end_holds(1);
    s.settle();
    require(s.counts().stream_reads == kExperts - 2, "a second pass at the layer, or the first one's end, read the failed expert again");
    require(s.r.copy(Wave{{{0, 15}}, false}, 0, false, 1, 2) == 0 && s.r.holds(0, 15, 0) && s.tier.holds(1, 15), "a pull of an expert the stream failed to read got no bytes");
}

// A pass that ends drops its stream and no other's: another at the layer keeps the frames, and a wave that joined a read gets its bytes.
void stream_ends_with_its_pass(const Fixture& f) {
    {
        Streamed s(f, 3, 3 * kExperts, {0, 1, 2});
        s.tier.expect(1), s.tier.expect(2);
        s.settle();
        s.tier.end_holds(1);
        require(s.counts().stream_unused == 0 && s.r.copy(Wave{{{0, 9}}, false}, 1, false, 0, 2) == 1 && s.r.holds(0, 9, 0), "a pass's end let go what the stream read for another");
    }
    for (int i = 0; i < 40; ++i) {
        Streamed s(f, 3, 3 * kExperts, {0, 1, 2});
        s.tier.expect(1), s.tier.expect(2);
        auto wave = std::async(std::launch::async, [&] { s.r.copy(Wave{{{0, 12}, {1, 3}}, false}, 0, false, 1, 2); });
        s.tier.end_holds(1);
        wave.get();
        require(s.r.holds(0, 12, 0) && s.r.holds(1, 3, 0), "a wave that joined an ended pass's stream got other bytes");
        // Every second tier goes with the stream under way.
        if (i % 2) continue;
        s.tier.end_holds(2);
        s.settle();
        const Tier::Counts c = s.counts();
        require(c.stream_reads == c.stream_used + c.stream_unused + c.stream_dropped + c.stream_taken, "a read of the stream was not accounted for");
    }
}

// The calls that end a prompt pass allocate nothing they need: with no memory left a pass still leaves flight, its reads under way run on, and the next pass's pulls get their bytes.
void pass_ends_without_memory(const Fixture& f) {
    for (int i = 0; i < 20; ++i) {
        Streamed s(f, 3, 20, {0, 1, 2});
        s.tier.begin_pass(1, true), s.tier.begin_pass(2, true);
        s.tier.expect(1);
        if (i % 2) s.settle();
        s.tier.wave_queued(1), s.tier.wave_queued(2);
        s.tier.expect(2);
        no_memory = true;
        s.tier.end_holds(1), s.tier.wave_filled(1, 0), s.tier.end_pass(2), s.tier.wave_filled(2, 0);
        no_memory = false;
        s.settle();
        const Tier::Counts c = s.counts();
        require(c.flights == 0 && c.stream_reads == c.stream_used + c.stream_unused + c.stream_dropped + c.stream_taken, "a pass that ended with no memory left stayed in flight, or lost a read of the stream");
        require(s.r.copy(Wave{{{0, 9}}, false}, 0, false, 0, 3) <= 1 && s.r.holds(0, 9, 0), "a pull after a pass ended with no memory left got other bytes");
        s.settle();
    }
}

// A cached step's source: a held step carries its pass and closes with its last step, a short prompt's carries its pass and holds nothing, and a held step without a pass is refused.
void step_names_its_pass() {
    const backend::ExpertSlots c;
    const Ring::Source none = source(c, 1), open = source(c, 1, backend::HeldStep::open, 5), last = source(c, 1, backend::HeldStep::last, 5);
    const Ring::Source prompt = source(c, 1, backend::HeldStep::none, 5);
    require(!none.pass && !none.held && !none.close && none.one_row, "a step of no pass was held");
    require(prompt.pass == 5 && !prompt.held && !prompt.close && prompt.one_row, "a short prompt's step did not carry its pass, or was held");
    require(open.pass == 5 && open.held && !open.close && !open.one_row && last.pass == 5 && last.held && last.close && !last.one_row, "a held step did not carry its pass, or its last step did not close");
    const auto refused = [&](backend::HeldStep held, uint64_t pass) {
        try {
            source(c, 1, held, pass);
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    require(refused(backend::HeldStep::open, 0) && refused(backend::HeldStep::last, 0), "a held step without its pass was taken");
}

// A backend whose wait for a wave's ticket stands until it is let go, so a wave stays in the ring's queue.
struct GateBackend final : backend::CpuBackend {
    std::atomic<bool> shut{false};
    void wait(backend::Ticket) noexcept override {
        while (shut.load(std::memory_order_acquire)) std::this_thread::yield();
    }
};

// A tiered layer's step runs the picks its slots hold first wherever every slot holds an expert, by the tier's record: from the load, not while a lend or a fault left one empty, and again once waves have filled it.
void plan_follows_the_tier(const Fixture&) {
    GateBackend dev;
    Ring ring(dev, Ring::kHalf, kStride);
    Tier t(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, reads());
    const uint32_t A = t.add_layer(kExperts, 2, kStride, {0, 1}, {}, 0), B = t.add_layer(kExperts, 3, kStride, {0, 1, 2}, {}, 0, {2, 3, 4});
    backend::ExpertSlots c;
    c.n_expert = kExperts, c.slots = 5, c.view = 3, c.tier = &t, c.tier_layer = B;
    const auto held = [&](bool want, const char* what) {
        const Ring::Plan got = ring.plan(kExperts, c, source(c, kExperts)), as = Ring::plan(kExperts, kExperts, 3, Ring::kHalf, want, false);
        require(got.held == want && got.rounds == as.rounds && got.waves == as.waves, what);
    };
    const auto pull = [&](const Wave& w) {
        std::vector<Tier::Use> u(w.n());
        t.take(B, w.pairs.data(), w.n(), u.data(), {0, false, false, false, t.serial(B)});
        t.done(u.data(), w.n(), false);
    };
    held(true, "slots full from the load did not run their own picks first");
    const std::vector<Tier::Lend> lent = t.lend_to(1, A, 2, 1);
    require(lent.size() == 2 && t.give_back(1, A).size() == 2, "the open layer did not borrow and return two slots");
    held(false, "a layer whose lent slots came back empty was planned as full");
    pull(Wave({{lent[0].slot, 3}}, false));
    held(false, "a layer with one slot still empty was planned as full");
    pull(Wave({{lent[1].slot, 4}}, false));
    held(true, "a layer whose returned slots filled again was not planned as full");
    t.reseat(B, {});
    held(false, "a layer a fault emptied was planned as full");
    pull(Wave({{2, 0}, {3, 1}, {4, 2}}, false));
    held(true, "a layer that filled again after a fault was not planned as full");
}

// A step's rounds hold every expert it may pull, and none comes after the others' waves have brought them all, which would run waves and products for nothing.
void plan_has_no_empty_round(const Fixture&) {
    for (const size_t half : {size_t(3), Ring::kHalf, size_t(64)})
        for (size_t n = 1; n <= 96; ++n)
            for (size_t slots = 1; slots <= n; ++slots)
                for (const size_t entries : {size_t(1), n / 2 + 1, 4 * n})
                    for (const bool full : {false, true})
                        for (const bool leaves : {false, true}) {
                            const Ring::Plan p = Ring::plan(entries, n, slots, half, full, leaves);
                            const size_t pulls = std::min(entries, p.held ? n - slots : n), round = std::min(slots, p.waves * half);
                            const std::string what = std::to_string(p.rounds) + " rounds of " + std::to_string(p.waves) + " waves for " + std::to_string(pulls) + " experts over " + std::to_string(slots) + " slots";
                            require(p.rounds * round >= pulls, "a step's plan does not cover its experts: " + what);
                            require((p.rounds - 1) * round < pulls, "a step's plan ends in a round that has nothing to pull: " + what);
                        }
}

// A layer's view of its pool's slots: a step's rounds and waves come from the slots the layer may use now, and a view of 0 is the whole pool.
void plan_takes_view(const Fixture&) {
    GateBackend dev;
    Ring ring(dev, Ring::kHalf, kStride);
    backend::ExpertSlots c;
    c.n_expert = 384, c.slots = 1327;
    for (const size_t view : {size_t(133), size_t(384)})
        for (const size_t entries : {size_t(6), size_t(24), size_t(4096 * 6)})
            for (const bool full : {false, true}) {
                const bool leaves = entries > 6;
                c.view = view, c.full = full;
                Ring::Source src{};
                src.leaves = leaves;
                const Ring::Plan got = ring.plan(entries, c, src), want = Ring::plan(entries, 384, view, Ring::kHalf, full, leaves);
                require(got.rounds == want.rounds && got.waves == want.waves && got.held == want.held, "a step's plan did not come from the layer's view");
                require(ring.one_round(entries, c) == (got.rounds == 1 && !got.held), "the ring answered for one round what a step's plan does not");
            }
    c.view = 0, c.slots = 133, c.full = false;
    const Ring::Plan whole = ring.plan(4096 * 6, c, {}), want = Ring::plan(4096 * 6, 384, 133, Ring::kHalf, false, false);
    require(whole.rounds == want.rounds && whole.rounds == 3 && whole.waves == want.waves, "a view of 0 did not plan over the whole pool");
    Ring::Source leaving{};
    leaving.leaves = true;
    const Ring::Plan ends = ring.plan(4096 * 6, c, leaving), few = ring.plan(6, c, leaving);
    require(ends.rounds == 4 && ends.waves == 96 / Ring::kHalf && !ends.held, "a prompt's last step did not share its pulls evenly over one round more");
    require(few.rounds == 1 && few.waves == 1, "a prompt's last step of one round took more");
    c.view = 384, c.slots = 1327;
    require(ring.plan(4096 * 6, c, {}).rounds == 1, "a 4096-row step over a 384-slot view took more than one round");
    // A lend lists slots anywhere in the pool, so a view past its base's end is a step's, and only one past the pool or the experts is refused.
    const backend::BufferPtr gate = static_cast<backend::Backend&>(dev).alloc(16);
    backend::MoeStep m{};
    m.router.rows = 384, m.slots = &c, m.gate.weight.data = {gate.get(), 0};
    for (size_t i = 0; i < 3; ++i) c.stack[i].stride = kStride[i];
    const auto refused = [&] {
        try {
            Ring::check_step(m, "");
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    c.dealt.assign(1, 1200);
    require(!refused(), "a lent view longer than the layer's own slots was refused");
    c.view = 385;
    require(refused(), "a view past the layer's experts was taken");
    // An expert without a gate has two stacks, and one with a gate three.
    c.view = 384, c.stack[2].stride = 0;
    require(refused(), "a step with a gate took slots of two stacks");
    m.gate.weight.data = {};
    require(!refused(), "a step without a gate was refused its two stacks");
    c.stack[2].stride = kStride[2];
    require(refused(), "a step without a gate took slots of three stacks");
    // Layers with slots of their own are pooled by the strides of the stacks they have, and one of 0 bytes is refused.
    const auto pools = [](std::vector<size_t> stride) {
        try {
            return backend::pool_layers({{0, 3, 8, stride}, {1, 3, 8, stride}}, size_t(1) << 20).size();
        } catch (const std::logic_error&) {
            return size_t(0);
        }
    };
    require(pools({64, 64}) == 1 && pools({64, 64, 64}) == 1, "two layers of equal experts have not one pool");
    require(pools({64, 64, 0}) == 0, "a stack of 0 bytes an expert was given a pool");
}

// A closing layer's most needed experts move from the slots it gives back into its own: their pairs read no file and count as no pull, and the next lend ranks that layer's slots last until the reader has the wave.
void close_keeps_needed_experts(const Fixture& f) {
    Tier t(kStride[0] + kStride[1] + kStride[2], 4 * kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, reads());
    std::vector<double> a(kExperts, 0.0), b(kExperts, 0.0), c(kExperts, 0.0);
    a[0] = 0.1, a[1] = 0.6, b[2] = 0.3, b[3] = 0.4, b[4] = 0.5;
    const uint32_t A = t.add_layer(kExperts, 2, kStride, {0, 1}, a, 0), B = t.add_layer(kExperts, 3, kStride, {2, 3, 4}, b, 0, {2, 3, 4}), C = t.add_layer(kExperts, 1, kStride, {5}, c, 0, {5});
    using V = std::vector<uint32_t>;
    const auto wave = [&](uint32_t layer, V pairs, uint64_t serial) {
        std::vector<Tier::Use> uses(pairs.size() / 2);
        t.take(layer, pairs.data(), uses.size(), uses.data(), {0, false, false, false, serial});
        t.done(uses.data(), uses.size(), true);
        return uses;
    };
    const V at_load = t.needs(A).words;
    t.add(A, 0, 7, 3), t.add(A, 0, 8, 5);
    const V heard = t.needs(A).words;
    require(at_load[1] > at_load[0] && heard[8] > heard[7] && heard[7] > heard[1] && heard[1] > heard[0], "the needs of a close do not follow the picks");
    const auto lent = t.lend_to(1, A, 2, 1);
    require(lent.size() == 2 && lent[0].layer == B && lent[1].layer == B, "the open layer borrowed other slots");
    const uint32_t x = lent[0].slot, y = lent[1].slot;
    wave(A, {x << 16 | 7, 1, y << 16 | 8, 1}, t.serial(A));
    require(t.seated(A, 7) && t.seated(A, 8), "the borrower's experts are not in the lent slots");
    const uint64_t before = t.serial(A);
    const auto pulls = t.counts();
    require(t.give_back(1, A).size() == 2 && !t.seated(A, 8), "the close did not give the slots back");
    // Expert 8 moves over expert 0 in slot 0, by a wave the reader has not seen: A's slots are lent after the others'.
    t.move_queued(A);
    const auto next = t.lend_to(2, C, 2, 1);
    require(next.size() == 2 && std::none_of(next.begin(), next.end(), [&](const auto& d) { return d.layer == A; }), "a lend took a slot whose expert the tier does not know yet");
    t.give_back(2, C);
    const auto uses = wave(A, {0u << 16 | 8, Tier::kInSlot | y}, before);
    t.move_filled(A);
    const auto n = t.counts();
    require(!uses[0].frame && !uses[0].fill && !uses[0].joined && t.seated(A, 8) && !t.seated(A, 0) && !t.seated(A, 7), "the kept expert is not in its layer's slot, or the one it replaced still is");
    require(n.stayed == 1 && n.stayed_moved == 0 && n.passed == pulls.passed && n.fills == pulls.fills && n.hits == pulls.hits, "an expert that moved between slots counts as a pull");
    // A later lend that did take the slot leaves the expert there unnamed, and is counted.
    const uint64_t late = t.serial(A);
    require(t.lend_to(3, C, 5, 1).size() == 3 && t.list(A) == V{0}, "the lender kept another slot than its most needed expert's");
    wave(A, {1u << 16 | 9, Tier::kInSlot | y}, late);
    require(!t.seated(A, 9) && t.counts().stayed_moved == 1 && t.counts().moved_pulls == 0, "a move into a slot lent since named its expert there");
    t.give_back(3, C);
    // The ring's reader takes no byte for such a pair and leaves its word to the device.
    Reader r(f, &t);
    Ring::Source s = r.source(0, true, A);
    s.serial = t.serial(A), s.moves = true;
    uint8_t* const to[3] = {r.ring[0].data(), r.ring[1].data(), r.ring[2].data()};
    uint32_t pair[2] = {1u << 16 | 10, Tier::kInSlot | 4};
    const std::vector<uint8_t> was(r.ring[0].begin(), r.ring[0].end());
    copy_wave(s, pair, 1, to, 0, r.pool, r.held, r.paths);
    require(pair[1] == (Tier::kInSlot | 4) && std::equal(was.begin(), was.end(), r.ring[0].begin()) && !r.paths.no_frame && !r.paths.in_frame && t.seated(A, 10), "a pair that names a slot was read from the host");
    r.held.release();
}

// A held pass's open layer borrows from layers no held pass has still to run before it borrows from one ahead, whose experts the same prompt would read again.
void open_layer_spares_layers_ahead(const Fixture&) {
    Tier t(kStride[0] + kStride[1] + kStride[2], 3 * kExperts, 0, [] { return std::optional<size_t>(3 * frame()); }, reads());
    std::vector<double> a(kExperts, 0.0), c(kExperts, 0.0);
    a[0] = 0.5, a[1] = 0.4, c[0] = 0.2, c[1] = 0.1;
    const uint32_t A = t.add_layer(kExperts, 2, kStride, {0, 1}, a, 0, {0, 1}), B = t.add_layer(kExperts, 1, kStride, {0}, {}, 0, {2}), C = t.add_layer(kExperts, 2, kStride, {0, 1}, c, 0, {3, 4});
    const auto took = [&](uint64_t pass, uint32_t layer) {
        const std::vector<Tier::Lend> l = t.lend_to(pass, layer, 1, 1);
        t.undo_lend(pass, layer);
        return l.size() == 1 ? std::optional<std::pair<uint32_t, uint32_t>>({l[0].layer, l[0].expert}) : std::nullopt;
    };
    using At = std::pair<uint32_t, uint32_t>;
    require(took(9, B) == At{C, 1}, "with no prompt held an open layer did not borrow the least needed resident");
    t.expect(1);
    require(took(1, B) == At{A, 1}, "an open layer borrowed from a layer its own pass has still to run while a layer behind it had a slot to lend");
    require(took(1, A) == At{C, 1}, "a pass's first layer did not borrow the least needed resident of the layers ahead");
    t.expect(2);
    require(took(1, B) == At{C, 1}, "a layer another held pass has still to run counted as behind");
}

// Return a borrowed slot with an expert of the borrower still in it.
void return_with_resident(Tier& t, uint32_t borrower, uint32_t slot, uint32_t expert) {
    const auto first = t.lend_to(1, borrower, 1, 1);
    require(first.size() == 1 && first[0].slot == slot, "wrong initial loan");
    uint32_t pair[2] = {(slot << 16) | expert, 1};
    Tier::Use use{};
    t.take(borrower, pair, 1, &use, {0, true, false, false, t.serial(borrower)});
    t.done(&use, 1, false);
    t.give_back(1, borrower, false, true);
    require(t.seated(borrower, expert).has_value(), "resident lost on return");
}

// A slot returned to A still holds C's expert. Both B and C should spare it.
void open_layer_spares_resident_ahead(bool opening) {
    Tier t(kStride[0] + kStride[1] + kStride[2], 3 * kExperts, 0, [] { return std::optional<size_t>(0); }, reads());
    std::vector<double> a(kExperts, 0.0), c(kExperts, 0.0);
    // C's one pull below still leaves C2 colder than A1.
    a[0] = 1, a[1] = 8, a[2] = 12, c[0] = 12, c[1] = 10;
    const uint32_t A = t.add_layer(kExperts, 3, kStride, {0, 1, 2}, a, 0, {0, 1, 2});
    const uint32_t B = t.add_layer(kExperts, 1, kStride, {0}, {}, 0, {3});
    const uint32_t C = t.add_layer(kExperts, 2, kStride, {0, 1}, c, 0, {4, 5});
    return_with_resident(t, C, 0, 2);
    const auto age = t.seated(C, 2);
    require(age && t.list(A) == std::vector<uint32_t>{0, 1, 2}, "the slot did not return to A with C's expert");

    const auto cold = t.lend_to(9, B, 1, 1);
    require(cold.size() == 1 && cold[0].slot == 0 && cold[0].owner == C && cold[0].layer == A, "B did not borrow the coldest resident without a held prompt");
    t.undo_lend(9, B);
    require(t.seated(C, 2) == age, "undo did not restore C's resident with its original age");
    t.expect(2);
    const auto next = t.lend_to(2, B, 1, 1);
    if (!opening) {
        require(next.size() == 1 && next[0].slot == 1 && next[0].owner == A && t.seated(C, 2),
                "B evicted C's upcoming expert from A's slot while A could lend its own resident");
        return;
    }
    t.undo_lend(2, B);
    require(t.seated(C, 2) == age, "undo before C opened lost its resident");
    const auto own = t.lend_to(2, C, 1, 1);
    require(own.size() == 1 && own[0].slot == 1 && own[0].owner == A && t.seated(C, 2),
            "C evicted its own resident from A's slot on opening");
}

// A's expert in C's list should go before C's colder expert once A is past.
void open_layer_lends_passed_resident() {
    Tier t(kStride[0] + kStride[1] + kStride[2], 3 * kExperts, 0, [] { return std::optional<size_t>(0); }, reads());
    std::vector<double> a(kExperts, 0.0), c(kExperts, 0.0);
    a[0] = 5, a[1] = 8, c[0] = 100, c[1] = 2, c[2] = 1;
    const uint32_t A = t.add_layer(kExperts, 1, kStride, {0}, a, 0, {0});
    const uint32_t B = t.add_layer(kExperts, 1, kStride, {0}, {}, 0, {1});
    const uint32_t C = t.add_layer(kExperts, 3, kStride, {0, 1, 2}, c, 0, {2, 3, 4});
    return_with_resident(t, A, 4, 1);
    const auto cold = t.lend_to(9, B, 1, 1);
    require(cold.size() == 1 && cold[0].slot == 3 && cold[0].owner == C, "C's colder resident did not go first");
    t.undo_lend(9, B);
    t.expect(2);
    const auto next = t.lend_to(2, B, 1, 1);
    require(next.size() == 1 && next[0].slot == 4 && next[0].layer == C && next[0].owner == A && t.seated(C, 1),
            "B evicted C's upcoming expert instead of A's passed resident in C's slot");
}

// An open layer borrows its pool's empty slots first, then other layers' residents by least need above each lender's floor, never an open layer's or another pool's nor a lender's last slot, and gives them back empty at its last holder.
void open_layer_lends_by_need(const Fixture&) {
    Tier t(kStride[0] + kStride[1] + kStride[2], 4 * kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, reads());
    std::vector<double> b(kExperts, 0.0), c(kExperts, 0.0), d(kExperts, 0.0);
    b[0] = 0.5, b[1] = 0.1, b[2] = 0.3, c[0] = 0.2, c[1] = 0.05;
    const uint32_t A = t.add_layer(kExperts, 2, kStride, {0, 1}, {}, 0), B = t.add_layer(kExperts, 3, kStride, {0, 1, 2}, of_rows(b), 0, {2, 3, 4});
    const uint32_t C = t.add_layer(kExperts, 3, kStride, {0, 1}, of_rows(c), 0, {5, 6, 7}), D = t.add_layer(kExperts, 2, kStride, {0, 1}, d, 1);
    using V = std::vector<uint32_t>;
    const auto same = [](const std::vector<Tier::Lend>& got, const std::vector<Tier::Lend>& want) {
        if (got.size() != want.size()) return false;
        for (size_t i = 0; i < got.size(); ++i)
            if (got[i].slot != want[i].slot || got[i].layer != want[i].layer || got[i].expert != want[i].expert) return false;
        return true;
    };
    const uint32_t none = Tier::kNoExpert;
    require(same(t.lend_to(1, A, 3, 1), {{7, C, none}, {6, C, 1}, {3, B, 1}}), "an open layer did not borrow the empty slot first, then the least needed residents above each lender's floor");
    require(t.list(A) == V{0, 1, 3, 6, 7} && t.list(B) == V{2, 4} && t.list(C) == V{5} && t.list(D) == V{0, 1}, "the lists did not follow the lend");
    require(t.lend_to(2, A, 3, 1).empty() && t.lend_to(1, A, 3, 1).empty() && t.list(A).size() == 5, "a second holder of an open layer borrowed again");
    require(t.lend_to(3, B, 5, 0).empty() && t.counts().short_lends == 1 && t.list(C) == V{5}, "a layer borrowed from an open layer or another pool, took a lender's last slot, or a short lend was not counted");
    require(t.give_back(3, B).empty() && t.list(B) == V{2, 4} && t.list(C) == V{5}, "a layer that borrowed nothing gave slots back");
    require(t.give_back(1, A).empty() && t.list(A).size() == 5, "an open layer gave its slots back before its last holder left");
    require(same(t.give_back(2, A), {{7, C, none}, {6, C, none}, {3, B, none}}) && t.list(A) == V{0, 1} && t.list(B) == V{2, 3, 4} && t.list(C) == V{5, 6, 7}, "the last holder did not give every slot back to its lender");
    // C records a wave over its slots 6 and 7, then slot 6 goes to A and back before the reader takes the wave: the device's lends emptied 6 after the wave and left 7, so only 6's pull is dropped.
    const uint64_t recorded = t.serial(C);
    require(same(t.lend_to(4, A, 2, 0), {{3, B, none}, {6, C, none}}) && same(t.give_back(4, A), {{3, B, none}, {6, C, none}}), "a slot given back did not come back empty");
    const Wave late({{6, 1}, {7, 2}}, false);
    Tier::Use u[2];
    t.take(C, late.pairs.data(), late.n(), u, {0, false, false, false, recorded});
    t.done(u, 2, false);
    const Tier::Counts n = t.counts();
    require(n.opens == 2 && n.lent == 5 && n.returned == 5 && n.moved_pulls == 1 && n.moved_by_layer.size() == 4 && n.moved_by_layer[C] == 1, "the lends, returns or a late wave's pull of a moved slot were not counted by layer");
    // An open the device never recorded is taken back: an occupied and an empty lender get their slots back with the expert and its since, the serial still moves, and it counts as failed only.
    const Tier::Counts k = t.counts();
    const uint64_t s0 = t.serial(A);
    // The late wave's pick counts for C's expert 2, so a hit on each other resident keeps those ahead of it.
    const uint32_t hits[4] = {0, 0, 2, 0};
    t.pick(B, hits, 2), t.pick(C, hits, 1);
    const std::vector<Tier::Lend> lent = t.lend_to(5, A, 3, 0);
    require(same(lent, {{3, B, none}, {6, C, none}, {7, C, 2}}), "a wave recorded before its slot moved named its expert in the moved slot, or lost its pull into a slot its layer kept");
    t.undo_lend(5, A);
    const Tier::Counts u2 = t.counts();
    require(t.list(A) == V{0, 1} && t.list(B) == V{2, 3, 4} && t.list(C) == V{5, 6, 7} && t.list(D) == V{0, 1} && t.opened(5).empty() && t.serial(A) == s0 + 2,
            "a taken back open did not give its slots back to their lenders, kept its holder or did not move the serial");
    require(u2.opens == k.opens && u2.lent == k.lent && u2.returned == k.returned && u2.short_lends == k.short_lends && u2.failed_opens == 1, "a taken back open was counted as opened, lent, returned or short, or not as failed");
    const std::vector<Tier::Lend> again = t.lend_to(6, A, 3, 0);
    bool kept = same(again, lent);
    for (size_t i = 0; kept && i < again.size(); ++i) kept = again[i].since == lent[i].since;
    require(kept && t.counts().opens == k.opens + 1, "the next open after a taken back one did not find each lender's expert, owner and since as they were");
    require(same(t.give_back(6, A), {{3, B, none}, {6, C, none}, {7, C, none}}), "the open after a taken back one did not give its slots back");
    // A short open taken back takes its short lend back too.
    require(t.lend_to(7, A, 10, 0).size() == 4 && t.counts().short_lends == k.short_lends + 1, "an open that found fewer slots than it asked for was not counted short");
    t.undo_lend(7, A);
    require(t.counts().short_lends == k.short_lends && t.counts().failed_opens == 2 && t.list(A) == V{0, 1} && t.list(B) == V{2, 3, 4} && t.list(C) == V{5, 6, 7}, "a short open taken back stayed counted short or kept its slots");
    // Taking back an open over two lenders, one of which opened since and borrowed, and restoring a give-back, allocate nothing, so a handler of bad_alloc can run them.
    require(same(t.lend_to(8, A, 2, 0), {{3, B, none}, {6, C, none}}) && same(t.lend_to(9, B, 1, 0), {{7, C, none}}), "the interleaved opens did not borrow as planned");
    bool undone = true;
    no_memory = true;
    try {
        t.undo_lend(8, A);
    } catch (const std::bad_alloc&) {
        undone = false;
    }
    no_memory = false;
    require(undone && t.list(A) == V{0, 1} && t.list(B) == V{2, 3, 4, 7} && t.list(C) == V{5, 6} && t.opened(8).empty() && t.opened(9) == V{B}, "taking back an open allocated, or did not give both lenders their slots");
    require(same(t.give_back(9, B), {{7, C, none}}) && t.list(C) == V{5, 6, 7}, "the interleaved open did not give its slot back");
    require(t.lend_to(10, A, 3, 0).size() == 3, "an open layer did not borrow three slots");
    std::vector<Tier::Lend> back = t.give_back(10, A);
    const uint64_t returned = t.counts().returned;
    no_memory = true;
    try {
        t.restore(10, A, std::move(back));
    } catch (const std::bad_alloc&) {
        undone = false;
    }
    no_memory = false;
    require(undone && t.list(A).size() == 5 && t.opened(10) == V{A} && t.counts().returned == returned - 3, "restoring a give-back allocated, or did not hold the slots open again");
    require(t.give_back(10, A).size() == 3, "the restored open did not give its slots back");
    // Ended passes' lends are nobody's: a layer two of them and a living pass had open stays open for the living one, and one that the device refuses to take back is owed until a later return.
    require(!t.owed() && t.lend_to(11, A, 3, 0).size() == 3 && t.lend_to(12, A, 3, 0).empty() && t.lend_to(13, A, 3, 0).empty(), "a layer three passes opened borrowed more than once, or a return was owed before any pass ended");
    t.disown(11), t.disown(13);
    require(t.owed() && t.opened(11).empty() && t.opened(Tier::kEnded) == V{A, A} && t.give_back(Tier::kEnded, A).empty() && t.owed() && t.give_back(Tier::kEnded, A).empty() && !t.owed() && t.opened(12) == V{A} && t.list(A).size() == 5,
            "two ended passes' holds were not returned one by one, or took a living pass's slots");
    t.disown(12);
    std::vector<Tier::Lend> refused = t.give_back(Tier::kEnded, A);
    require(refused.size() == 3 && !t.owed(), "the last ended holder did not give the layer's slots back");
    t.restore(Tier::kEnded, A, std::move(refused));
    require(t.owed() && t.opened(Tier::kEnded) == V{A} && t.give_back(Tier::kEnded, A).size() == 3 && !t.owed() && t.list(A) == V{0, 1}, "a refused return was not owed again, or did not come back later");
}

// A close beside other holders, rooms and failures: only its last holder returns slots, a room over a kept expert's slot leaves nothing named there, and a return the device refused after the moves keeps them.
void close_beside_others(const Fixture&) {
    using V = std::vector<uint32_t>;
    const auto take = [](Tier& t, uint32_t layer, V pairs, uint64_t serial) {
        std::vector<Tier::Use> uses(pairs.size() / 2);
        t.take(layer, pairs.data(), uses.size(), uses.data(), {0, true, false, false, serial});
        t.done(uses.data(), uses.size(), false);
    };
    std::vector<double> a(kExperts, 0.0), b(kExperts, 0.0);
    a[0] = 0.2, a[1] = 0.6, b[2] = 0.3, b[3] = 0.4, b[4] = 0.5;
    // Slots 0 and 5 are A's and 1 to 4 B's, of which A borrows 1 and 2; the tier has no frame, so each expert that leaves is counted.
    const auto open = [&](Tier& t, uint32_t& A, uint32_t& B) {
        A = t.add_layer(kExperts, 2, kStride, {0, 1}, a, 0, {0, 5}), B = t.add_layer(kExperts, 4, kStride, {2, 3, 4, 5}, b, 0, {1, 2, 3, 4});
        require(t.lend_to(1, A, 2, 1).size() == 2, "the open layer borrowed nothing");
        const V list = t.list(A);
        V lent;
        for (const uint32_t s : list)
            if (s != 0 && s != 5) lent.push_back(s);
        take(t, A, {lent[0] << 16 | 7, 1, lent[1] << 16 | 8, 1}, t.serial(A));
        return lent;
    };
    const auto none = [] { return std::optional<size_t>(0); };
    const size_t bytes = kStride[0] + kStride[1] + kStride[2];
    uint32_t A = 0, B = 0;
    {
        Tier t(bytes, 2 * kExperts, 0, none, reads());
        open(t, A, B);
        require(t.lend_to(2, A, 2, 1).empty(), "a second holder borrowed slots of its own");
        const uint64_t before = t.serial(A);
        require(t.give_back(1, A).empty() && t.serial(A) == before && t.seated(A, 7) && t.seated(A, 8) && t.list(A).size() == 4, "a layer another pass holds lost its slots at the first pass's close");
        require(t.give_back(2, A).size() == 2 && t.serial(A) > before && !t.seated(A, 7), "the last holder's close returned nothing");
    }
    {
        // Slot 5, where expert 7 moves, goes to a pass's rows before the reader has the wave.
        Tier t(bytes, 2 * kExperts, 0, none, reads());
        const V lent = open(t, A, B);
        const uint64_t before = t.serial(A);
        t.give_back(1, A), t.move_queued(A);
        require(t.lend_room(2, A, 1, 1).size() == 1 && t.list(A) == V{0}, "the room did not take the pool's last slot");
        const uint64_t left = t.counts().left;
        take(t, A, {5u << 16 | 7, Tier::kInSlot | lent[0]}, before);
        t.move_filled(A);
        require(!t.seated(A, 7) && t.counts().stayed_moved == 1 && t.counts().left == left, "a close's wave named its expert in a slot a pass's rows lie in, or copied those rows back");
        require(t.give_back(2, A, true).size() == 1 && t.list(A) == V{0, 5} && !t.seated(A, 7) && !t.seated(A, 1), "the room's slot came back with an expert");
        take(t, A, {5u << 16 | 9, 1}, t.serial(A));
        require(t.seated(A, 9) && t.counts().left == left, "a pull into the room's returned slot copied an expert back");
    }
    {
        // The same room is taken back before the reader has the wave: the expert it replaced on the device is not found there.
        Tier t(bytes, 2 * kExperts, 0, none, reads());
        const V lent = open(t, A, B);
        const uint64_t before = t.serial(A);
        t.give_back(1, A), t.move_queued(A);
        require(t.lend_room(2, A, 1, 1).size() == 1, "the room did not take the pool's last slot");
        t.undo_lend(2, A, true);
        take(t, A, {5u << 16 | 7, Tier::kInSlot | lent[0]}, before);
        t.move_filled(A);
        require(!t.seated(A, 1) && t.list(A) == V{0, 5}, "a room taken back put an expert the close had replaced in its slot again");
    }
    {
        // The device ran the moves but not the return, so the layer is open again with its experts where they went.
        Tier t(bytes, 2 * kExperts, 0, none, reads());
        const V lent = open(t, A, B);
        const uint64_t before = t.serial(A);
        t.move_queued(A);
        t.restore(1, A, t.give_back(1, A));
        take(t, A, {0u << 16 | 8, Tier::kInSlot | lent[1]}, before);
        t.move_filled(A);
        const uint64_t left = t.counts().left;
        require(t.seated(A, 8) && !t.seated(A, 0) && t.list(A).size() == 4 && !t.full(A), "a return that failed after the moves lost the kept expert, its open slots or their being empty");
        take(t, A, {lent[1] << 16 | 9, 1}, t.serial(A));
        require(t.seated(A, 9) && t.seated(A, 8) && t.counts().left == left, "a pull into a slot the close had emptied let the kept expert go");
        require(t.give_back(1, A).size() == 2 && t.seated(A, 8) && !t.seated(A, 9) && t.list(A) == V{0, 5}, "the restored open did not give its slots back, or lost the kept expert");
    }
}

// A pass's own close leaves its layer's experts in the slots it returns (give_back's `stay`): they count as on the card until something takes their slot, and each way a slot changes hands leaves the record right.
void close_leaves_experts(const Fixture&) {
    using V = std::vector<uint32_t>;
    std::vector<double> a(kExperts, 0.0), b(kExperts, 0.0);
    a[0] = 0.2, a[1] = 0.6, b[2] = 0.3, b[3] = 0.4, b[4] = 0.5;
    const auto none = [] { return std::optional<size_t>(0); };
    // Slots 0 and 5 are A's and 1 to 4 B's, of which A borrows 1 and 4 and pulls its experts 7 and 8 there; the tier has no frame, so each expert that leaves is counted.
    struct Pool {
        Tier t;
        uint32_t A = 0, B = 0;
        void take(uint32_t layer, V pairs, uint64_t serial) {
            std::vector<Tier::Use> uses(pairs.size() / 2);
            t.take(layer, pairs.data(), uses.size(), uses.data(), {0, true, false, false, serial});
            t.done(uses.data(), uses.size(), false);
        }
    };
    const auto opened = [&] {
        auto p = std::unique_ptr<Pool>(new Pool{Tier(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, none, reads())});
        p->A = p->t.add_layer(kExperts, 2, kStride, {0, 1}, a, 0, {0, 5}), p->B = p->t.add_layer(kExperts, 4, kStride, {2, 3, 4, 5}, b, 0, {1, 2, 3, 4});
        require(p->t.lend_to(1, p->A, 2, 1).size() == 2 && p->t.list(p->A) == V{0, 1, 4, 5}, "the open layer did not borrow slots 1 and 4");
        p->take(p->A, {1u << 16 | 7, 1, 4u << 16 | 8, 1}, p->t.serial(p->A));
        return p;
    };
    {
        // A pull of the lender takes one of them, which is offered a frame then and not before.
        const auto p = opened();
        Tier& t = p->t;
        const uint64_t left = t.counts().left, before = t.serial(p->A);
        require(t.give_back(1, p->A, false, true).size() == 2 && t.serial(p->A) > before && t.list(p->A) == V{0, 5} && t.list(p->B) == V{1, 2, 3, 4}, "the close did not return its slots");
        require(t.seated(p->A, 7) && t.seated(p->A, 8) && !t.full(p->B) && t.counts().left == left, "an expert that stayed does not count as on the card, or its slot as the lender's own");
        p->take(p->B, {1u << 16 | 5, 1}, t.serial(p->B));
        require(!t.seated(p->A, 7) && t.seated(p->A, 8) && t.seated(p->B, 5) && t.counts().left == left + 1, "the lender's pull left the expert whose slot it took on the card, or offered it no frame");
        // The layer opens again for all but one of the lender's slots, so over the one its own expert stayed in, and an open the device refused puts that expert back.
        const std::vector<Tier::Lend> again = t.lend_to(2, p->A, 3, 1);
        require(again.size() == 3 && again[2].slot == 4 && again[2].owner == p->A && again[2].expert == 8 && again[2].layer == p->B && !t.seated(p->A, 8), "a lend of a slot with another layer's expert does not name it");
        t.undo_lend(2, p->A);
        require(t.seated(p->A, 8) && t.seated(p->B, 5) && t.list(p->A) == V{0, 5}, "an open taken back lost the expert that had stayed");
        // The model puts the layer's slots back as the load filled them: no expert of it stays anywhere else.
        t.reseat(p->A, {0, 1});
        require(!t.seated(p->A, 8) && t.seated(p->A, 0) && t.seated(p->A, 1), "a layer put back to its homes still finds an expert in another's slot");
    }
    {
        // A pass's rows take the pool's last slots, one with an expert that stayed.
        const auto p = opened();
        Tier& t = p->t;
        t.give_back(1, p->A, false, true);
        const uint64_t left = t.counts().left;
        require(t.lend_room(2, p->A, 2, 1).size() == 2 && !t.seated(p->A, 8) && t.seated(p->A, 7), "rows over a slot left the expert that had stayed there on the card");
        require(t.give_back(2, p->A, true).size() == 2 && !t.seated(p->A, 8), "the rows' slot came back with an expert");
        p->take(p->B, {4u << 16 | 9, 1}, t.serial(p->B));
        require(t.seated(p->B, 9) && t.counts().left == left, "a pull into the rows' slot copied an expert back");
    }
    {
        // A wave of the closing layer the reader has not heard fills a slot after its return: the device has the expert there, and so has the record.
        const auto p = opened();
        Tier& t = p->t;
        const uint64_t before = t.serial(p->A);
        t.give_back(1, p->A, false, true);
        p->take(p->A, {4u << 16 | 9, 1}, before);
        require(t.seated(p->A, 9) && !t.seated(p->A, 8) && t.counts().moved_pulls == 0, "a wave heard after the close did not leave its expert on the card");
    }
    {
        // The device never recorded the return, so the layer has its slots again, with what they held.
        const auto p = opened();
        Tier& t = p->t;
        t.restore(1, p->A, t.give_back(1, p->A, false, true));
        require(t.seated(p->A, 7) && t.seated(p->A, 8) && t.list(p->A) == V{0, 1, 4, 5} && t.full(p->A), "a refused return lost the experts in the slots");
        require(t.give_back(1, p->A, false, true).size() == 2 && t.seated(p->A, 7) && t.list(p->A) == V{0, 5}, "the restored open did not give its slots back");
    }
    {
        // The close moves expert 8 from slot 4 over expert 0, then an open is refused: the emptied slot does not name 8 again.
        const auto p = opened();
        Tier& t = p->t;
        const uint64_t before = t.serial(p->A);
        t.give_back(1, p->A, false, true);
        const std::vector<Tier::Lend> again = t.lend_to(2, p->A, 3, 1);
        require(again.size() == 3 && again[2].slot == 4, "the layer did not open again over the slot expert 8 left");
        p->take(p->A, {0u << 16 | 8, Tier::kInSlot | 4}, before);
        t.undo_lend(2, p->A);
        require(t.seated(p->A, 8) && !t.seated(p->A, 0), "the kept expert is not on the card");
        p->take(p->B, {4u << 16 | 9, 1}, t.serial(p->B));
        require(t.seated(p->A, 8) && t.seated(p->B, 9), "a pull into the slot the kept expert had left took it off the card");
    }
    {
        // The close moves expert 8 out of slot 4 once a pass's rows were given that slot, and the device refuses the rows: the slot does not name 8 again.
        const auto p = opened();
        Tier& t = p->t;
        const uint64_t before = t.serial(p->A);
        t.give_back(1, p->A, false, true);
        require(t.lend_room(2, p->A, 2, 1).size() == 2, "the room did not take the pool's last slots");
        p->take(p->A, {0u << 16 | 8, Tier::kInSlot | 4}, before);
        t.undo_lend(2, p->A, true);
        p->take(p->B, {4u << 16 | 9, 1}, t.serial(p->B));
        require(t.seated(p->A, 8) && t.seated(p->B, 9), "a room taken back named the kept expert in the slot it had left, so a pull there took it off the card");
    }
    {
        // The first layer closes while another opens: an empty slot, which has no expert's layer, still goes before a slot with an expert.
        Tier t(kStride[0] + kStride[1] + kStride[2], 4 * kExperts, 0, none, reads());
        const uint32_t first = t.add_layer(kExperts, 1, kStride, {0}, a, 0, {0}), open = t.add_layer(kExperts, 1, kStride, {1}, a, 0, {1});
        t.add_layer(kExperts, 2, kStride, {2, 3}, b, 0, {2, 3});
        t.reseat(t.add_layer(kExperts, 2, kStride, {4, 5}, b, 0, {4, 5}), {4});
        t.move_queued(first);
        const std::vector<Tier::Lend> lent = t.lend_to(1, open, 1, 1);
        t.move_filled(first);
        require(lent.size() == 1 && lent[0].slot == 5, "an open took a slot with an expert before an empty one while the pool's first layer closed");
    }
}

// The slots a held pass's rows may take beside replies: those whose expert no reply is expected to pick before their misses turn the pool over, and all where no reply runs.
void replies_keep_needed_slots() {
    const auto spare = [](std::initializer_list<uint32_t> rows, bool reply) {
        Asked s(4, {}, 6);
        Tier::Turn a = s.start();
        uint32_t e = 0;
        for (const uint32_t n : rows) s.step(a, e++, n, reply);
        const size_t during = s.t.spare_slots(0);
        a.end();
        require(s.t.spare_slots(0) == 6, "an ended reply still keeps slots from a prompt's rows");
        return during;
    };
    require(Asked(4, {}, 6).t.spare_slots(0) == 6, "a pool no request uses keeps slots from a prompt's rows");
    require(spare({20, 20, 20, 20, 20, 20, 20, 20}, false) == 6, "a prompt alone keeps slots from its own rows");
    require(spare({90, 10}, true) == 4, "a reply of two experts needs other than two slots");
    {
        Asked s(4, {}, 6);
        Tier::Turn reply = s.start(), prompt = s.start();
        s.step(reply, 1, 90), s.step(reply, 2, 10);
        for (uint32_t e = 3; e < 11; ++e) s.step(prompt, e, 20, false);
        require(s.t.spare_slots(0) == 4, "a prompt beside a reply keeps slots from its own rows");
    }
    require(spare({20, 20, 20, 20, 20, 20, 1, 1, 1, 1}, true) == 0, "a reply that needs every slot lends some");
    require(spare({100, 100, 100, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, true) == 3, "a reply keeps the slots its misses turn over before their next pick");
}

// A held pass's rows take a pool's last slots out of every layer's list, and nothing pulled there before or after names an expert the rows overwrote: a later pull into such a slot copies nothing back.
void room_names_nothing(const Fixture&) {
    Tier t(kStride[0] + kStride[1] + kStride[2], 4 * kExperts, 0, [] { return std::optional<size_t>(0); }, reads());
    // It has no frame, so every expert that leaves a slot by a pull is counted as it leaves.
    // Two layers dealt a pool of seven slots in turn: A has 0, 2, 4 and 6, B 1, 3 and 5.
    const std::vector<std::vector<uint32_t>> dealt = backend::deal_slots({4, 3}, 1);
    const uint32_t A = t.add_layer(kExperts, 4, kStride, {0, 1, 2, 3}, {}, 0, dealt[0]), B = t.add_layer(kExperts, 3, kStride, {0, 1, 2}, {}, 0, dealt[1]);
    using V = std::vector<uint32_t>;
    require(t.list(A) == V{0, 2, 4, 6} && t.list(B) == V{1, 3, 5} && t.seated(B, 2) && t.seated(A, 3), "a pool's slots were not dealt to its layers in turn");
    // A pull of `e` into pool slot `s` by a wave recorded at `serial`: whether an expert left the slot by it, to be copied back.
    const auto pull = [&](uint32_t layer, uint32_t s, uint32_t e, uint64_t serial) {
        const Wave w({{s, e}}, true);
        Tier::Use u[1];
        const Tier::Counts before = t.counts();
        t.take(layer, w.pairs.data(), w.n(), u, {0, true, false, false, serial});
        const bool left = t.counts().left > before.left;
        t.done(u, 1, false);
        return left;
    };
    require(pull(A, 0, 8, t.serial(A)) && t.seated(A, 8) && !t.seated(A, 0), "a pull into a taken slot let no expert leave it");
    require(t.lend_room(1, A, 6, 1).empty() && t.lend_room(1, A, 3, 3).empty() && t.lend_room(1, A, 8, 1).empty() && t.serial(A) == 0, "a room took a layer's last slot, went under the floor or past the pool, or moved a slot when refused");
    const auto bar = t.room_bar(A, 6, 1);
    require(bar && !bar->open && bar->layer == B && !t.room_bar(A, 3, 1), "a refused room does not name the layer that would keep too few slots, or a fitting one names any");
    const uint64_t recorded = t.serial(A);
    const std::vector<Tier::Lend> room = t.lend_room(1, A, 3, 1);
    require(room.size() == 3 && t.room_of(B) == std::optional<uint64_t>(1) && t.room_of(A) != std::optional<uint64_t>(2) && t.list(A) == V{0, 2} && t.list(B) == V{1, 3}, "the pool's last three slots did not leave their layers");
    require(!t.seated(A, 2) && !t.seated(A, 3) && !t.seated(B, 2) && t.seated(B, 1), "an expert in the room is still found on its card, or one outside it is not");
    require(t.counts().rooms == 1 && t.counts().room_slots == 3 && t.counts().room_experts == 3 && !t.counts().room_hot, "the room's slots, or the experts it took off the card, are not counted");
    require(t.lend_room(2, B, 1, 1).empty(), "a second pass took a room that is out");
    require(t.lend_to(1, B, 8, 1).size() == 1 && t.list(B) == V{1, 2, 3}, "an open layer beside the room did not borrow what is left of the pool");
    require(t.give_back(1, B).size() == 1, "the open layer did not give back beside the room");
    // The reader comes to a wave recorded before the lend only now; the rows lie over its expert.
    pull(B, 5, 4, recorded);
    require(!t.seated(B, 4), "a wave recorded before the lend seated its expert in the room");
    require(t.give_back(2, A, true).empty() && t.give_back(1, A, true).size() == 3 && t.room_of(A) != std::optional<uint64_t>(1) && t.list(A) == V{0, 2, 4, 6} && t.list(B) == V{1, 3, 5}, "the room did not come back to its layers");
    require(!pull(A, 4, 5, t.serial(A)) && !pull(A, 6, 6, t.serial(A)) && !pull(B, 5, 6, t.serial(B)), "a pull into a slot that held a pass's rows copies them back as an expert's bytes");
    require(t.seated(A, 5) && t.seated(B, 6), "a pull into a slot back from the room did not seat its expert");
    // A lend the device never recorded leaves every slot, name and expert as it was.
    const uint64_t s0 = t.serial(A), opens = t.counts().opens;
    require(t.lend_room(3, B, 2, 1).size() == 2, "the room was not lent again");
    t.undo_lend(3, B, true);
    require(t.room_of(B) != std::optional<uint64_t>(3) && t.seated(A, 6) && t.seated(B, 6) && t.serial(A) == s0 + 2 && t.counts().opens == opens && t.list(A) == V{0, 2, 4, 6}, "a lend taken back did not put the room's experts back");
    require(pull(A, 6, 7, t.serial(A)), "an expert put back in its slot does not leave it by the next pull");
    // Nor does a return it never recorded.
    require(t.lend_room(4, A, 2, 1).size() == 2, "the room was not lent a third time");
    std::vector<Tier::Lend> back = t.give_back(4, A, true);
    t.restore(4, A, std::move(back), true);
    require(t.room_of(A) == std::optional<uint64_t>(4) && t.list(A) == V{0, 2, 4} && t.give_back(4, A, true).size() == 2 && t.list(A) == V{0, 2, 4, 6}, "a return taken back did not hold the room again");
    require(t.lend_room(5, B, 2, 1).size() == 2, "the room was not lent for a pass that ends early");
    t.disown(5);
    require(t.owed() && t.room_of(A) == std::optional<uint64_t>(Tier::kEnded) && t.give_back(Tier::kEnded, A, true).size() == 2 && !t.owed() && !t.room_of(A), "an ended pass's room was not nobody's, or did not come back");
    // Of the experts a room takes, those needed more than one that a choice by need would take in their place are counted, and an open layer that has one of the slots is named.
    Tier w(kStride[0] + kStride[1] + kStride[2], 4 * kExperts, 0, [] { return std::optional<size_t>(0); }, reads());
    const uint32_t C = w.add_layer(kExperts, 4, kStride, {0, 1, 2, 3}, {0.1, 0.2, 0.3, 0.9}, 0, dealt[0]), D = w.add_layer(kExperts, 3, kStride, {0, 1, 2}, {0.4, 0.5, 0.05}, 0, dealt[1]);
    require(w.lend_to(1, D, 0, 1).empty() && w.lend_room(2, C, 3, 1).empty() && w.room_bar(C, 3, 1) && w.room_bar(C, 3, 1)->layer == D && w.room_bar(C, 3, 1)->open, "a room under an open layer's slot does not name the layer");
    w.give_back(1, D);
    require(w.lend_room(3, C, 3, 1).size() == 3 && w.counts().room_experts == 3 && w.counts().room_hot == 2, "a room that takes experts needed .3, .05 and .9 where .05, .1 and .2 were the least needed does not count two");
}

// Layers of unequal slot counts, as a routing profile gives them, each lend a share of a pool's last slots near their own, and none goes under the floor before all are at it.
void uneven_layers_lend_room(const Fixture&) {
    const std::vector<size_t> counts = {3, 9, 2, 6};
    const size_t total = 20, floor = 2;
    const auto room = [&](size_t n, bool deal) {
        Tier t(kStride[0] + kStride[1] + kStride[2], 4 * kExperts, 0, [] { return std::optional<size_t>(0); }, reads());
        const std::vector<std::vector<uint32_t>> dealt = backend::deal_slots(counts, floor);
        std::vector<std::vector<uint32_t>> ranges;
        for (size_t l = 0, at = 0; l < counts.size(); ++l) {
            ranges.emplace_back();
            for (size_t s = 0; s < counts[l]; ++s) ranges.back().push_back(uint32_t(at++));
            t.add_layer(kExperts, counts[l], kStride, {}, {}, 0, deal ? dealt[l] : ranges[l]);
        }
        const size_t got = t.lend_room(1, 0, n, floor).size();
        std::vector<size_t> left;
        for (uint32_t l = 0; l < counts.size(); ++l) left.push_back(t.list(l).size());
        return std::make_pair(got, left);
    };
    const size_t spare = total - floor * counts.size();
    for (size_t n = 1; n <= spare; ++n) {
        const auto [got, left] = room(n, true);
        require(got == n, "a pool of unequal layers refused a room its layers have above their floor");
        for (size_t l = 0; l < counts.size(); ++l) {
            const double share = double(n) * double(counts[l] - floor) / double(spare), gave = double(counts[l] - left[l]);
            require(left[l] >= floor && std::abs(gave - share) < 1.5, "a layer lent far more or less than its share of the pool");
        }
    }
    require(room(spare + 1, true).first == 0, "a room took a layer under its floor");
    require(room(5, false).first == 0, "slots left in ranges a layer lent as if they were dealt");
}

// A step reaches its ring while another thread holds the tier's lock, as the planner and the readers do: only a fault of a tensor group's member has news for the ring there.
void ring_waits_for_no_tier(const Fixture&) {
    GateBackend dev;
    Tier t(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, reads());
    const uint32_t A = t.add_layer(kExperts, 2, kStride, {0, 1}, {}, 0);
    backend::ExpertSlots c;
    c.n_expert = kExperts, c.slots = 2, c.tier = &t, c.tier_layer = A;
    backend::BufferPtr state = dev.alloc((backend::ExpertSlots::layer_words(kExperts) + 2 * c.slots) * sizeof(uint32_t), backend::Memory::host_coherent);
    c.state = {state.get(), 0}, c.state_owner = state;
    for (int i = 0; i < 3; ++i) c.stack[i].stride = kStride[i];
    const std::vector<uint32_t> fresh = c.fresh();
    std::copy(fresh.begin(), fresh.end(), (uint32_t*)const_cast<void*>(state->host_ptr()));
    std::unique_ptr<Ring> ring = std::make_unique<Ring>(dev, Ring::kHalf, kStride);
    Ring::of(ring, dev, c, "");
    std::promise<void> held, go;
    const std::function<void()> stop = [&] { held.set_value(), go.get_future().wait(); };
    // The copy of a layer's list is allocated under the tier's lock.
    std::thread holder([&] { at_allocation = &stop, t.list(A); });
    held.get_future().wait();
    std::future<void> step = std::async(std::launch::async, [&] { Ring::of(ring, dev, c, ""); });
    const bool came = step.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    go.set_value(), holder.join(), step.get();
    require(came, "a step waited for the tier's lock to reach its ring");
}

// A fault while a layer is open empties every slot and keeps each layer's list as its tier has it, so the device lists what the host's views plan over and the borrower gives back over its lent list.
void fault_keeps_lent_lists(const Fixture&) {
    GateBackend dev;
    Tier t(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, reads());
    const uint32_t A = t.add_layer(kExperts, 2, kStride, {0, 1}, {}, 0), B = t.add_layer(kExperts, 3, kStride, {0, 1, 2}, {}, 0, {2, 3, 4});
    const size_t layer = backend::ExpertSlots::layer_words(kExperts), slots = 5;
    backend::BufferPtr state = dev.alloc((2 * layer + 2 * slots) * sizeof(uint32_t), backend::Memory::host_coherent);
    uint32_t* const w = (uint32_t*)const_cast<void*>(state->host_ptr());
    backend::ExpertSlots c[2];
    for (uint32_t j = 0; j < 2; ++j) {
        c[j].n_expert = kExperts, c[j].slots = slots, c[j].view = j ? 3 : 2, c[j].dealt = j ? std::vector<uint32_t>{2, 3, 4} : std::vector<uint32_t>{}, c[j].tag = j, c[j].pool_at = (2 - j) * layer;
        c[j].state = {state.get(), j * layer}, c[j].state_owner = state, c[j].tier = &t, c[j].tier_layer = j ? B : A;
        for (int i = 0; i < 3; ++i) c[j].stack[i].stride = kStride[i];
        const std::vector<uint32_t> fresh = c[j].fresh();
        std::copy(fresh.begin(), fresh.begin() + (std::ptrdiff_t)layer, w + j * layer);
    }
    std::unique_ptr<Ring> ring = std::make_unique<Ring>(dev, Ring::kHalf, kStride);
    Ring::of(ring, dev, c[0], "");
    Ring::of(ring, dev, c[1], "");
    // A opens over B's slot 3, as its lend writes the lists, B's expert 0 comes into its slot 4, and then a pull faults.
    using V = std::vector<uint32_t>;
    const uint32_t none = Tier::kNoExpert;
    require(t.lend_to(1, A, 1, 1).size() == 1 && t.list(B) == V{2, 4}, "A borrowed no slot of B");
    Tier::Use u[1];
    const Wave in4({{4, 0}});
    t.take(B, in4.pairs.data(), 1, u);
    t.done(u, 1, false);
    for (uint32_t j = 0; j < 2; ++j) {
        const std::vector<uint32_t> list = t.list(c[j].tier_layer);
        c[j].view = list.size();
        for (size_t i = 0; i < kExperts; ++i) w[j * layer + c[j].list_at() + i] = i < list.size() ? list[i] : 0;
        w[j * layer + 1 + 1] = 1 + list[0];
    }
    uint32_t* const x = (uint32_t*)const_cast<void*>(ring->exchange_buffer().host_ptr());
    x[Ring::kFault] = 1;
    bool threw = false;
    try { Ring::raise(ring, dev, ""); } catch (const std::runtime_error&) { threw = true; }
    require(threw, "a fault was not raised");
    bool kept = true, empty = true;
    for (uint32_t j = 0; j < 2; ++j) {
        const std::vector<uint32_t> list = t.list(c[j].tier_layer);
        for (size_t i = 0; i < kExperts; ++i) kept = kept && w[j * layer + c[j].list_at() + i] == (i < list.size() ? list[i] : 0u), empty = empty && w[j * layer + 1 + i] == 0;
    }
    for (size_t s = 0; s < 2 * slots; ++s) empty = empty && w[2 * layer + s] == 0;
    require(kept, "a fault listed a layer's slots from its base, not the lists of its open lend");
    require(empty, "a fault left a map entry or an owner");
    require(t.give_back(1, A).size() == 1 && t.list(A) == V{0, 1} && t.list(B) == V{2, 3, 4}, "the borrower did not give its slot back to its lender after the fault");
    // The first refill after the fault puts B's expert 1 in slot 2; a new lend then keeps it as B's floor and takes slots 3 and 4 empty, as the fault let expert 0 go from 4.
    const Wave in2({{2, 1}});
    t.take(B, in2.pairs.data(), 1, u);
    t.done(u, 1, false);
    const std::vector<Tier::Lend> again = t.lend_to(2, A, 2, 1);
    require(again.size() == 2 && again[0].slot == 3 && again[0].expert == none && again[1].slot == 4 && again[1].expert == none && again[0].layer == B && again[1].layer == B,
            "a lend after the fault and its refill named an expert the fault let go, or did not keep the refilled one");
    std::vector<uint32_t> all = t.list(A);
    for (const uint32_t s : t.list(B)) all.push_back(s);
    std::sort(all.begin(), all.end());
    require(all == V{0, 1, 2, 3, 4} && t.list(B) == V{2}, "the lists after the re-lend share a slot or miss one");
    require(t.give_back(2, A).size() == 2 && t.list(A) == V{0, 1} && t.list(B) == V{2, 3, 4}, "the re-lend did not give its slots back");
}

// The first layer has not run. The second layer faults, then the write that should clear a stale map also fails.
void fault_during_reset(const Fixture&) {
    struct FailsOnce final : backend::CpuBackend {
        bool fail = false;
        void write(backend::Buffer& dst, size_t off, const void* src, size_t bytes) override {
            if (fail) {
                fail = false;
                throw std::runtime_error("test: state write failed");
            }
            backend::CpuBackend::write(dst, off, src, bytes);
        }
    } dev;
    const size_t layer = backend::ExpertSlots::layer_words(kExperts);
    backend::ExpertSlots c;
    c.n_expert = kExperts, c.slots = 2, c.view = 1, c.dealt = {1}, c.tag = 1, c.pool_at = layer;
    for (int i = 0; i < 3; ++i) c.stack[i].stride = kStride[i];
    backend::BufferPtr state = dev.alloc((layer + c.words()) * sizeof(uint32_t), backend::Memory::host_coherent);
    c.state = {state.get(), layer}, c.state_owner = state;
    uint32_t* const w = (uint32_t*)const_cast<void*>(state->host_ptr());
    std::memset(w, 0, state->size());
    w[1] = 1, w[layer + 1] = 2, w[layer + c.list_at()] = 1;
    w[2 * layer] = 1, w[2 * layer + 1] = (1u << 16) | 1u;
    std::unique_ptr<Ring> ring = std::make_unique<Ring>(dev, Ring::kHalf, kStride);
    Ring::of(ring, dev, c, "");
    ((uint32_t*)const_cast<void*>(ring->exchange_buffer().host_ptr()))[Ring::kFault] = 1;
    dev.fail = true;
    bool threw = false;
    try { Ring::raise(ring, dev, ""); } catch (const std::runtime_error&) { threw = true; }
    require(threw && !dev.fail && w[layer + 1] == 2, "did not interrupt the first state write");
    // Recovery may report the original fault again. No successful call may return a stale map.
    try { Ring::of(ring, dev, c, ""); } catch (const std::runtime_error&) { Ring::of(ring, dev, c, ""); }
    require(!w[1] && !w[layer + 1] && !w[2 * layer] && !w[2 * layer + 1], "the ring accepted a pool whose reset failed");
}

// A ring's fault whose recovery fails at the second of two pools, the first one emptied: the ring serves no step until a later try has emptied both.
void fault_between_pools(const Fixture&) {
    struct FailsAt final : backend::CpuBackend {
        int left = 0;   // the write that throws, counted down, 0 for none
        void write(backend::Buffer& dst, size_t off, const void* src, size_t bytes) override {
            if (left && !--left) throw std::runtime_error("test: state write failed");
            backend::CpuBackend::write(dst, off, src, bytes);
        }
    } dev;
    backend::ExpertSlots c[2];
    backend::BufferPtr state[2];
    uint32_t* w[2];
    std::unique_ptr<Ring> ring;
    for (int l = 0; l < 2; ++l) {
        c[l].n_expert = kExperts, c[l].slots = 2;
        for (int i = 0; i < 3; ++i) c[l].stack[i].stride = kStride[i];
        state[l] = dev.alloc(c[l].words() * sizeof(uint32_t), backend::Memory::host_coherent);
        c[l].state = {state[l].get(), 0}, c[l].state_owner = state[l];
        w[l] = (uint32_t*)const_cast<void*>(state[l]->host_ptr());
        std::memset(w[l], 0, state[l]->size());
        // Expert 0 is mapped to slot 1, which names it.
        w[l][1] = 2, w[l][c[l].owner_at() + 1] = 1;
        Ring::of(ring, dev, c[l], "");
    }
    ((uint32_t*)const_cast<void*>(ring->exchange_buffer().host_ptr()))[Ring::kFault] = 1;
    dev.left = 4;   // a pool takes three writes: its maps, its layer's words, its owners
    bool threw = false;
    try { Ring::raise(ring, dev, ""); } catch (const std::runtime_error&) { threw = true; }
    require(threw && !dev.left && !w[0][1] && w[1][1] == 2, "the recovery did not stop at the second pool's state");
    // The next step may report the fault again; no step may be served over a map the recovery left.
    try { Ring::of(ring, dev, c[1], ""); } catch (const std::runtime_error&) { Ring::of(ring, dev, c[1], ""); }
    for (int l = 0; l < 2; ++l) require(!w[l][1] && !w[l][c[l].owner_at() + 1], "the ring served a step over a state its recovery had not emptied");
}

// A ring's fault whose recovery fails as it clears the device's copy of the exchange: the ring stays faulted and serves no step until a later try has emptied the layer's slots.
void fault_at_told(const Fixture&) {
    struct Lands final : backend::CpuBackend {
        const backend::Buffer* told = nullptr;   // the buffer whose next write throws
        bool lands() const override { return true; }
        void write(backend::Buffer& dst, size_t off, const void* src, size_t bytes) override {
            if (&dst == told) told = nullptr, throw std::runtime_error("test: write of the exchange's copy failed");
            backend::CpuBackend::write(dst, off, src, bytes);
        }
        uint32_t* late = nullptr;   // the word of a pull that faults as the device next drains
        void sync() noexcept override {
            backend::CpuBackend::sync();
            if (late) *std::exchange(late, nullptr) = 1;
        }
    } dev;
    backend::ExpertSlots c;
    c.n_expert = kExperts, c.slots = 2;
    for (int i = 0; i < 3; ++i) c.stack[i].stride = kStride[i];
    const backend::BufferPtr state = dev.alloc(c.words() * sizeof(uint32_t), backend::Memory::host_coherent);
    c.state = {state.get(), 0}, c.state_owner = state;
    uint32_t* const w = (uint32_t*)const_cast<void*>(state->host_ptr());
    std::memset(w, 0, state->size());
    // Expert 0 is mapped to slot 1, which names it.
    w[1] = 2, w[c.owner_at() + 1] = 1;
    std::unique_ptr<Ring> ring;
    Ring::of(ring, dev, c, "");
    const backend::Buffer* const told = ring->reads_landed(1).told;
    require(told != nullptr, "a ring of a backend that lands has no copy of the exchange");
    ((uint32_t*)const_cast<void*>(ring->exchange_buffer().host_ptr()))[Ring::kFault] = 1;
    require(dev.faults() == 1, "a fault that stands in the ring's header is not counted before it is thrown");
    dev.told = told;
    bool threw = false;
    try { Ring::raise(ring, dev, ""); } catch (const std::runtime_error&) { threw = true; }
    require(dev.faults() == 1, "a fault is no longer counted once it was thrown");
    require(threw && !dev.told && w[1] == 2, "the recovery did not stop at the write of the exchange's copy");
    require(ring->faulted(), "a recovery that failed at the exchange's copy forgot the fault, with slots still naming experts that never came");
    // The next step may report the fault again; no step may be served over the map the recovery left.
    try { Ring::of(ring, dev, c, ""); } catch (const std::runtime_error&) { Ring::of(ring, dev, c, ""); }
    require(!w[1] && !w[c.owner_at() + 1] && !ring->faulted(), "the ring served a step over a state its recovery had not emptied");
    const uint64_t met = dev.faults();
    ((uint32_t*)const_cast<void*>(ring->exchange_buffer().host_ptr()))[Ring::kUnplaced] = 1;
    require(dev.faults() == met + 1, "a ring emptied after a fault does not count the next one");
    try { Ring::of(ring, dev, c, ""); } catch (const std::runtime_error&) {}
    // A pull still in flight faults as the ring is drained to be made again for a wider expert.
    w[1] = 2, w[c.owner_at() + 1] = 1;
    dev.late = (uint32_t*)const_cast<void*>(ring->exchange_buffer().host_ptr()) + Ring::kFault;
    for (int i = 0; i < 3; ++i) c.stack[i].stride = 2 * kStride[i];
    threw = false;
    try { Ring::of(ring, dev, c, ""); } catch (const std::runtime_error&) { threw = true; }
    require(!dev.late && threw && dev.faults() == met + 2, "a fault met as the ring is made again for a wider expert is lost, with " + std::to_string(dev.faults() - met) + " of 2 counted");
    Ring::of(ring, dev, c, "");
    require(!w[1] && !ring->faulted(), "the wider ring serves a step over slots that name experts that never came");
    ring.reset();
    require(dev.faults() == met + 2, "a ring that is gone is still read for its faults, or its own are forgotten");
}

// A fault before a pool's second layer has run empties that layer's map and record too, so an expert its first wave then pulls shares no slot with one the load gave it.
void fault_empties_unserved_layer(const Fixture&) {
    GateBackend dev;
    Tier t(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, reads());
    const uint32_t A = t.add_layer(kExperts, 2, kStride, {0, 1}, {}, 0), B = t.add_layer(kExperts, 3, kStride, {0, 1, 2}, {}, 0, {2, 3, 4});
    const size_t layer = backend::ExpertSlots::layer_words(kExperts), slots = 5;
    backend::ExpertSlots c[2];
    c[0].n_expert = kExperts, c[0].slots = slots, c[0].pool_at = 2 * layer;
    backend::BufferPtr state = dev.alloc(c[0].words() * sizeof(uint32_t), backend::Memory::host_coherent);
    uint32_t* const w = (uint32_t*)const_cast<void*>(state->host_ptr());
    std::memset(w, 0, state->size());
    std::vector<uint32_t> held(slots);   // the expert whose bytes each slot has
    for (uint32_t j = 0; j < 2; ++j) {
        c[j].n_expert = kExperts, c[j].slots = slots, c[j].view = j ? 3 : 2, c[j].dealt = j ? std::vector<uint32_t>{2, 3, 4} : std::vector<uint32_t>{}, c[j].tag = j, c[j].pool_at = (2 - j) * layer;
        c[j].state = {state.get(), j * layer}, c[j].state_owner = state, c[j].tier = &t, c[j].tier_layer = j ? B : A;
        for (int i = 0; i < 3; ++i) c[j].stack[i].stride = kStride[i];
        const std::vector<uint32_t> fresh = c[j].fresh();
        std::copy(fresh.begin(), fresh.begin() + (std::ptrdiff_t)layer, w + j * layer);
        for (uint32_t e = 0; e < c[j].view; ++e) {
            const uint32_t s = uint32_t(c[j].home(e));
            w[j * layer + 1 + e] = s + 1, w[2 * layer + s] = j << 16 | (e + 1), held[s] = e;
        }
    }
    std::unique_ptr<Ring> ring = std::make_unique<Ring>(dev, Ring::kHalf, kStride);
    Ring::of(ring, dev, c[0], "");
    ((uint32_t*)const_cast<void*>(ring->exchange_buffer().host_ptr()))[Ring::kFault] = 1;
    bool threw = false;
    try { Ring::raise(ring, dev, ""); } catch (const std::runtime_error&) { threw = true; }
    require(threw, "a fault before the second layer ran was not raised");
    // B's first wave pulls the last expert as the device does: into the first slot of its list without an owner, whose former owner leaves the map.
    uint32_t* const b = w + layer;
    const uint32_t e = uint32_t(kExperts) - 1;
    uint32_t s = b[c[1].list_at()];
    for (size_t i = 0; i < c[1].view; ++i)
        if (!w[2 * layer + b[c[1].list_at() + i]]) { s = b[c[1].list_at() + i]; break; }
    if (const uint32_t owner = w[2 * layer + s]) b[owner & 0xffffu] = 0;
    b[1 + e] = s + 1, w[2 * layer + s] = 1u << 16 | (e + 1), held[s] = e;
    for (uint32_t v = 0; v < kExperts; ++v) require(!b[1 + v] || held[b[1 + v] - 1] == v, "after a fault an expert of a layer that had not run computes with another expert's weights");
    require(!t.full(B) && !t.seated(B, 0) && !t.seated(B, 2), "after a fault the tier's record still has a layer that had not run in its slots");
    require(t.list(B) == std::vector<uint32_t>{2, 3, 4} && std::equal(b + c[1].list_at(), b + c[1].list_at() + 3, t.list(B).begin()), "a fault changed the slots of a layer that had not run");
}

// A fault between a room's lend and its undo: the slots go back empty, so no expert's bytes are read from one.
void fault_empties_lent_room(const Fixture&) {
    for (const bool faulted : {false, true}) {
        Tier t(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, reads());
        const uint32_t A = t.add_layer(kExperts, 2, kStride, {0, 1}, {}, 0), B = t.add_layer(kExperts, 3, kStride, {0, 1, 2}, {}, 0, {2, 3, 4});
        require(t.lend_room(1, A, 2, 1).size() == 2 && !t.seated(B, 1) && !t.seated(B, 2), "the room took no slot of the second layer");
        const uint64_t before = t.serial(A);
        if (faulted) {
            t.empty_pool(A);
            // A wave recorded between the lend and the fault, which comes to the tier behind both.
            Tier::Use u[2];
            const Wave late({{3, 5}, {4, 6}});
            t.take(B, late.pairs.data(), late.n(), u, {0, false, false, false, before});
            t.done(u, late.n(), true);
            require(!t.seated(B, 5) && !t.seated(B, 6), "a wave recorded before a fault named experts in slots lent to a room");
        }
        t.undo_lend(1, A, true);
        for (uint32_t e = 5; e < 7; ++e) require(!t.seated(B, e), "a room's lend taken back after a fault put back an expert of a wave from before it");
        require(t.list(B) == std::vector<uint32_t>{2, 3, 4} && t.seated(B, 1).has_value() == !faulted && t.seated(B, 2).has_value() == !faulted, faulted ? "a room's lend taken back after a fault put back an expert whose bytes are gone" : "a room's lend taken back did not put its experts back");
    }
}

// A fault lets a layer go from every slot it wrote, one already back with its lender included, so the bytes that never came are not copied back for it.
void fault_forgets_returned_slot(const Fixture&) {
    Tier t(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, reads());
    const uint32_t A = t.add_layer(kExperts, 2, kStride, {0, 1}, {}, 0), B = t.add_layer(kExperts, 3, kStride, {0, 1, 2}, {}, 0, {2, 3, 4});
    const auto left_by = [&](uint32_t layer, uint32_t slot, uint32_t e) {
        const uint64_t before = t.counts().left;
        Tier::Use u[1];
        t.take(layer, Wave({{slot, e}}, false).pairs.data(), 1, u, {0, true});
        t.done(u, 1, false);
        return t.counts().left - before;
    };
    for (const bool faulted : {false, true}) {
        const uint32_t slot = t.lend_to(1, A, 1, 1).at(0).slot;
        left_by(A, slot, 9);
        t.give_back(1, A);
        if (faulted) t.empty_pool(A);
        require(left_by(B, slot, 5 + faulted) == !faulted, faulted ? "a fault left a returned slot naming the expert whose bytes never came" : "a returned slot's expert did not leave with the slot's next pull");
    }
}

// A member of a group faults while another member's wave is still to run: that wave comes to the tier behind the emptying, as its group's first, and names nothing, since the member's own slots go at its next step.
// With `leaves` the pull that takes such a slot next is looked at: no expert leaves from it, as the faulted member's slot never held its bytes.
void group_fault_outdates_waves(const Fixture& f, bool leaves) {
    GateBackend dev[2];
    Tier t(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(0); }, reads());
    t.add_layer(kExperts, 2, kStride, {0, 1}, {}, ~size_t(0), {}, 2);
    format::FileReader file(f.path.u8string());
    backend::ExpertSlots::RingCounts counts[2];
    backend::ExpertSlots c[2];
    backend::BufferPtr state[2];
    std::unique_ptr<Ring> ring[2];
    for (size_t m = 0; m < 2; ++m) {
        c[m].n_expert = kExperts, c[m].slots = 2, c[m].tier = &t, c[m].tier_layer = 0, c[m].counts = &counts[m];
        state[m] = dev[m].alloc((backend::ExpertSlots::layer_words(kExperts) + 2 * c[m].slots) * sizeof(uint32_t), backend::Memory::host_coherent);
        c[m].state = {state[m].get(), 0}, c[m].state_owner = state[m];
        for (int i = 0; i < 3; ++i) c[m].stack[i].stride = kStride[i], c[m].stack[i].file = &file, c[m].stack[i].file_at = f.at(0, i);
        const std::vector<uint32_t> fresh = c[m].fresh();
        std::copy(fresh.begin(), fresh.end(), (uint32_t*)const_cast<void*>(state[m]->host_ptr()));
        Ring::of(ring[m], dev[m], c[m], "");
    }
    require(t.full(0), "the layer did not start with an expert in every slot");
    dev[1].shut.store(true, std::memory_order_release);
    const uint64_t seq = ring[1]->next();
    uint32_t* const w = (uint32_t*)const_cast<void*>(ring[1]->exchange_buffer().host_ptr()) + ring[1]->half_at(seq);
    const Wave late({{0, 5}, {1, 6}});
    std::copy(late.pairs.begin(), late.pairs.end(), w + Ring::kPairs);
    w[Ring::kPulls] = uint32_t(late.n()), w[Ring::kTag] = uint32_t(seq);
    Ring::Source s = source(c[1], 1, backend::HeldStep::none, 0, {1, 0, 1, 2});
    ring[1]->request(dev[1].submit(), seq, s);
    ((uint32_t*)const_cast<void*>(ring[0]->exchange_buffer().host_ptr()))[Ring::kFault] = 1;
    bool threw = false;
    try { Ring::of(ring[0], dev[0], c[0], ""); } catch (const std::runtime_error&) { threw = true; }
    const bool waits = counts[1].pulled == 0, emptied = !t.full(0) && !t.seated(0, 0) && !t.seated(0, 1);
    dev[1].shut.store(false, std::memory_order_release);
    ring[1]->drain();
    require(threw && waits && emptied && counts[1].pulled == late.n(), "the other member's wave did not run behind the emptying of the faulted one");
    Ring::of(ring[1], dev[1], c[1], "");
    for (const backend::BufferPtr& s : state)
        for (size_t e = 0; e < kExperts; ++e) require(!((const uint32_t*)s->host_ptr())[1 + e], "a card still maps an expert after its group's fault");
    if (!leaves) require(!t.seated(0, 5) && !t.seated(0, 6) && !t.full(0), "a wave recorded before its group's fault named experts that no card holds");
    const uint64_t left = t.counts().left;
    const Wave next({{0, 9}});
    for (const uint32_t m : {1u, 0u}) {
        Tier::Use u[1];
        t.take(0, next.pairs.data(), 1, u, {0, true, false, false, t.serial(0), false, {2, 0, m, 2}});
        t.done(u, 1, true);
    }
    require(t.counts().left == left, "an expert left from a slot that a member's fault had emptied, whose bytes that member never had");
    require(t.seated(0, 9) && !t.full(0), "a wave recorded after the fault did not name its expert");
}

// Three layers of two slots on a tier of two frames, read through a ring whose reader a gate can hold, so a wave stays queued.
struct HeldRing {
    const Fixture& f;
    GateBackend dev;
    const Tier* made = nullptr;
    // Two frames in all: a room that stays while they fill would grow the tier at the ring's next look, a quarter of a second on in a slow run.
    Tier tier{kStride[0] + kStride[1] + kStride[2], 3 * kExperts, 0, [this] { return std::optional<size_t>(2 * frame() - (made ? made->counts().filled * frame() : 0)); }, reads()};
    format::FileReader file;
    backend::ExpertSlots::RingCounts counts;
    bool held = true;      // whether the passes hold their layers
    uint64_t past = 0;     // added to where the file is read, so a wave past its end fails
    uint64_t begun = 0;    // the last pass begun
    Ring ring{dev, Ring::kHalf, kStride};
    explicit HeldRing(const Fixture& fx) : f(fx), file(fx.path.u8string()) {
        made = &tier;
        for (int l = 0; l < 3; ++l) tier.add_layer(kExperts, 2, kStride, {}, {});
    }
    // A wave of `pass` at `layer` handed to the reader, of a step that closes the layer or not, as the step's last wave or not.
    void wave(uint32_t layer, uint64_t pass, bool close, bool last, std::initializer_list<std::pair<uint32_t, uint32_t>> pulls) {
        uint32_t* const x = (uint32_t*)const_cast<void*>(ring.exchange_buffer().host_ptr());
        Ring::Source s{};
        s.shape = kStride;
        for (int i = 0; i < 3; ++i) s.file[i] = &file, s.file_at[i] = f.at(0, i) + past;
        s.tier = &tier, s.tier_layer = layer, s.pass = pass, s.held = pass && held, s.close = close, s.one_row = !pass, s.reply = !pass, s.counts = &counts;
        if (pass > begun) tier.begin_pass(begun = pass, true);
        const uint64_t seq = ring.next();
        uint32_t* const w = x + ring.half_at(seq);
        // The device writes a half again behind the pull that waited for the half's last ticket.
        while (seq > 2 && reinterpret_cast<const std::atomic<uint32_t>*>(w + Ring::kTicket)->load(std::memory_order_acquire) < seq - 2) std::this_thread::yield();
        size_t n = 0;
        for (const auto& [slot, e] : pulls) w[Ring::kPairs + 2 * n] = slot << 16 | e, w[Ring::kPairs + 2 * n + 1] = pass ? 0u : 1u, ++n;
        w[Ring::kPulls] = uint32_t(n), w[Ring::kTag] = uint32_t(seq);
        tier.tick(Tier::kPick);
        ring.request(dev.submit(), seq, s, last);
    }
    // Whether a decode pull of layer 0's expert e, which the last row picked, gets a frame, which it does unless both are kept.
    bool decode(uint32_t e) {
        tier.count(0, {e});
        wave(0, 0, false, true, {{0, e}});
        ring.drain();
        return tier.holds(0, e);
    }
};

// The ring's reader closes a pass's hold after the last wave of the layer's last step and no earlier, and a wave of a pass that ended while it was queued holds nothing.
void ring_closes_and_ends_holds(const Fixture& f) {
    HeldRing h(f);
    h.wave(1, 1, false, true, {{0, 1}, {1, 2}});
    require(!h.decode(3) && h.tier.holds(1, 1) && h.tier.holds(1, 2), "a held wave through the ring kept no frames");
    // The layer's last step in two waves: the first closes nothing, the second closes the pass's hold.
    h.wave(1, 1, true, false, {{0, 1}});
    require(!h.decode(3), "the reader closed a layer before its last step's last wave");
    h.wave(1, 1, true, true, {{1, 2}});
    require(h.decode(3), "the reader did not close a pass's hold after its last step's last wave");
    // Pass 2 holds layer 2 and ends, cancelled, with a wave of its own still queued: filled later, that wave opens no hold.
    h.wave(2, 2, false, true, {{0, 4}, {1, 5}});
    require(!h.decode(6) && h.tier.holds(2, 4) && h.tier.holds(2, 5), "a second pass kept no frames");
    h.dev.shut.store(true, std::memory_order_release);
    h.wave(2, 2, false, true, {{0, 4}, {1, 5}});
    h.tier.end_holds(2);
    h.dev.shut.store(false, std::memory_order_release);
    h.ring.drain();
    require(h.decode(6), "a late wave of an ended pass held its layer again");
    // With no held wave left in the ring the ended pass is forgotten, and its end with none queued remembers nothing: the number holds again.
    h.wave(2, 2, false, true, {{0, 4}, {1, 5}});
    require(!h.decode(7) && h.tier.holds(2, 4) && h.tier.holds(2, 5), "an ended pass stayed remembered with no wave left");
    h.tier.end_holds(2);
    h.wave(2, 2, false, true, {{0, 4}, {1, 5}});
    require(!h.decode(7), "a pass ended with no wave queued stayed remembered");
    h.tier.end_holds(2);
    h.ring.drain();
    require(h.tier.counts().flights == 1, "a pass between two waves was forgotten before its end");
    h.tier.end_pass(1);
    require(h.tier.counts().flights == 0, "a flight outlived the waves the ring filled");
}

// Once a pull has faulted the reader takes no wave until the cache starts over: a slot may lack its expert's bytes, and a wave that takes it would copy them back.
void faulted_ring_takes_no_wave(const Fixture& f) {
    HeldRing h(f);
    uint32_t* const x = (uint32_t*)const_cast<void*>(h.ring.exchange_buffer().host_ptr());
    x[Ring::kFault] = 1;
    h.wave(0, 0, false, true, {{0, 1}});
    h.ring.drain();
    const uint64_t* const ticket = (const uint64_t*)(x + h.ring.half_at(1) + Ring::kTicket);
    require(!h.tier.seated(0, 1) && !h.tier.holds(0, 1) && h.counts.pulled == 0, "a wave after a fault was taken");
    require(*ticket == (uint64_t(1) | backend::Backend::kLandFailed), "a wave after a fault left its pull waiting, or without a fault of its own");
    h.ring.reset();
    require(h.decode(1), "a ring that started over takes no wave");
}

// A drain ends the looks for records whose step never came: what is written at their address later is another owner's, so the reader never reads it, nor names their tier.
void drain_ends_looks(const Fixture& f) {
    HeldRing h(f);
    alignas(64) uint64_t line[2][gpu_shape::kGuessWords] = {};
    h.tier.begin_pass(1, true);
    h.ring.look({line[0], &h.tier, 0, 1, 1, 1});
    h.ring.drain();
    reinterpret_cast<std::atomic<uint64_t>*>(line[0] + gpu_shape::kGuessStamp)->store(1, std::memory_order_release);
    // A look of a pass that is over ends as unread, behind every look asked for before it.
    h.tier.begin_pass(2, true);
    h.tier.end_pass(2);
    h.ring.look({line[1], &h.tier, 0, 1, 2, 1});
    while (!h.tier.counts().told_unread) std::this_thread::yield();
    const auto c = h.tier.counts();
    require(c.told_lines + c.told_wrong == 0 && c.told_unread == 1, "a look outlived the ring's drain");
    h.tier.end_pass(1);
    h.ring.drain();
}

// Two held passes at one layer: the first rolls back before its last step, and the second keeps the layer's frames until its own last step's last wave closes it.
void rolled_back_pass_leaves_other_hold(const Fixture& f) {
    HeldRing h(f);
    h.wave(1, 1, false, true, {{0, 1}, {1, 2}});
    h.wave(1, 2, false, true, {{0, 1}, {1, 2}});
    require(!h.decode(3) && h.tier.holds(1, 1) && h.tier.holds(1, 2), "two held passes at a layer kept no frames");
    h.tier.end_holds(1);
    require(!h.decode(3) && h.tier.holds(1, 1) && h.tier.holds(1, 2), "a pass that rolled back took another pass's hold with it");
    h.wave(1, 2, true, true, {{0, 1}});
    require(h.decode(3), "the last wave of the pass left at the layer did not close it");
    h.ring.drain();
    h.tier.end_pass(2);
    require(h.tier.counts().flights == 0, "a flight outlived the waves the ring filled");
}

// One pass ends with two waves queued while another holds a layer: the ended pass's late waves hold nothing and are counted, and the other keeps its frames.
// The ended pass is forgotten when its own last wave fills while the other's stays queued.
void ended_pass_by_its_own_waves(const Fixture& f) {
    Tier tier(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(2 * frame()); }, reads());
    for (int l = 0; l < 2; ++l) tier.add_layer(kExperts, 2, kStride, {}, {});
    Reader r(f, &tier);
    tier.begin_pass(1, true), tier.begin_pass(2, true);
    tier.wave_queued(1);
    tier.wave_queued(1);
    tier.wave_queued(2);
    r.copy(Wave{{{0, 1}, {1, 2}}, false}, 0, false, 1, 2);
    tier.end_holds(1);
    const uint64_t reads0 = tier.counts().held_reads;
    r.copy(Wave{{{0, 4}}, false}, 0, false, 0, 1);
    require(tier.counts().held_reads == reads0 && tier.counts().held_late == 1, "a late wave of an ended pass was held, or not counted");
    r.copy(Wave{{0, 3}}, 0);
    require(!tier.holds(0, 3) && tier.holds(1, 1) && tier.holds(1, 2), "a pass's end let go another pass's frames");
    // Pass 1's first wave fills and its second is still late; once that one fills too, with pass 2's still queued, pass 1's flight is gone, since its pass records no wave after its end.
    tier.wave_filled(1, 0);
    r.copy(Wave{{{0, 4}}, false}, 0, false, 0, 1);
    require(tier.counts().held_reads == reads0 && tier.counts().held_late == 2 && tier.counts().flights == 2, "an ended pass was forgotten at the first of its two waves");
    tier.wave_filled(1, 0);
    require(tier.counts().flights == 1 && tier.holds(1, 1) && tier.holds(1, 2), "an ended pass stayed remembered after its own last wave, or took another pass's frames");
    tier.wave_filled(2, 1);
    tier.end_holds(2);
    require(tier.counts().flights == 0, "a flight outlived its pass's last wave");
}


// A device whose submissions retire once the test opens them: a wave's reader starts after the device has gone on, or its ticket retires only behind the reader's fill, as HIP on Windows gives it.
struct GateDevice final : backend::CpuBackend {
    std::atomic<bool> open{false};
    void wait(backend::Ticket) noexcept override {
        while (!open) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    bool done(backend::Ticket) noexcept override { return open; }
};

// A wave that takes nothing writes its own ticket, so the device may fill the same half with the wave two after it before the reader comes to the empty one.
// Its reader counts the empty wave and leaves the later wave's pulls and ticket alone, whether that wave has written its tag yet or not (issues 2089 and 2048).
void empty_wave_leaves_reused_half(const Fixture& f) {
    for (const bool later_tagged : {false, true}) {
        GateDevice dev;
        format::FileReader file(f.path.u8string());
        Ring ring(dev, Ring::kHalf, kStride);
        backend::ExpertSlots::RingCounts counts;
        Ring::Source s{};
        s.shape = kStride;
        for (int i = 0; i < 3; ++i) s.file[i] = &file, s.file_at[i] = f.at(0, i);
        s.counts = &counts;
        uint32_t* const x = (uint32_t*)const_cast<void*>(ring.exchange_buffer().host_ptr());
        const uint64_t seq = ring.next();
        ring.next();
        uint32_t* const w = x + ring.half_at(seq);
        auto* const tag = reinterpret_cast<std::atomic<uint32_t>*>(w + Ring::kTag);
        auto* const ticket = reinterpret_cast<std::atomic<uint64_t>*>(w + Ring::kTicket);
        ring.request(dev.submit(), seq, s);
        // What the device wrote by then: the empty wave with its tag and its own ticket, then the pull and count of the wave two after it, whose tag comes last.
        w[Ring::kPulls] = 0;
        tag->store(uint32_t(seq), std::memory_order_release);
        ticket->store(seq, std::memory_order_release);
        w[Ring::kPairs] = 0u << 16 | 3u, w[Ring::kPairs + 1] = 0xffffffffu;
        reinterpret_cast<std::atomic<uint32_t>*>(w + Ring::kPulls)->store(1, std::memory_order_release);
        if (later_tagged) tag->store(uint32_t(seq + 2), std::memory_order_release);
        dev.open = true;
        ring.drain();
        const std::string at = later_tagged ? "with the later wave's tag written" : "before the later wave's tag";
        require(counts.pulled == 0 && w[Ring::kPairs + 1] == 0xffffffffu && ticket->load() == seq, "the reader of an empty wave read the pulls of the wave two after it, " + at);
        require(counts.waves == 1, "the reader of an empty wave did not count it, " + at);
    }
}

// The reader fills such a device's wave from the wave's tag, before the ticket retires, and gives a wave whose ticket retires with no tag a failed ticket.
void late_ticket_fills(const Fixture& f) {
    GateDevice dev;
    format::FileReader file(f.path.u8string());
    Ring ring(dev, Ring::kHalf, kStride);
    Ring::Source s{};
    s.shape = kStride;
    for (int i = 0; i < 3; ++i) s.file[i] = &file, s.file_at[i] = f.at(0, i);
    s.by_tag = true;
    uint32_t* const x = (uint32_t*)const_cast<void*>(ring.exchange_buffer().host_ptr());
    const auto ticket = [&](uint64_t seq) { return reinterpret_cast<const std::atomic<uint64_t>*>(x + ring.half_at(seq))->load(std::memory_order_acquire); };
    const uint64_t seq = ring.next();
    uint32_t* const w = x + ring.half_at(seq);
    ring.request(dev.submit(), seq, s);
    w[Ring::kPairs] = 0u << 16 | 3u, w[Ring::kPulls] = 1;
    reinterpret_cast<std::atomic<uint32_t>*>(w + Ring::kTag)->store(uint32_t(seq), std::memory_order_release);
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (ticket(seq) != seq && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const bool in_time = ticket(seq) == seq;
    dev.open = true;
    ring.drain();
    require(in_time, "the reader waited for a ticket that retires only behind its own fill");
    const uint64_t failed = ring.next();
    ring.request(dev.submit(), failed, s);
    ring.drain();
    require(ticket(failed) > failed, "a wave whose ticket retired with no tag left its pull waiting, or was filled");
}

// A device that reads the tier's frames in place (Backend::pin_frame): the registrations it made and dropped, and whether every one went while its frame's memory still held bytes.
struct Pins {
    std::mutex registry;  // held by a registration and by a drop once its wait is over, as the GPU backend's process-wide registrations are
    std::atomic<int> entered{0}, made{0}, dropped{0}, waiting{0};  // registrations begun, made and dropped, and the drops that wait
    std::atomic<bool> whole{true}, late{false};
    std::atomic<const std::atomic<bool>*> until{nullptr};  // a drop waits up to 5 s for it, as one that waits on the devices' streams, and is late if it never came
    std::atomic<const std::atomic<bool>*> hold{nullptr};   // a registration waits up to 5 s for it, so the pulls of its wave are copied first
    std::atomic<bool> refuse{false}, raise{false};
};
struct PinDevice : backend::CpuBackend {
    Pins pins;
    std::atomic<bool> behind{false};  // its submissions have not run yet, so a wait for one goes on
    void wait(backend::Ticket) noexcept override {
        while (behind) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::shared_ptr<void> pin_frame(void* memory, size_t bytes) override {
        ++pins.entered;
        if (const std::atomic<bool>* h = pins.hold.load())
            for (int i = 0; i < 5000 && !h->load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (pins.raise) throw std::runtime_error("a registration failed");
        if (pins.refuse) return nullptr;
        const std::lock_guard<std::mutex> lock(pins.registry);
        ++pins.made;
        Pins* const p = &pins;
        return std::shared_ptr<void>(memory, [p, bytes](void* m) {
            if (const std::atomic<bool>* u = p->until.load()) {
                ++p->waiting;
                for (int i = 0; i < 5000 && !u->load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                if (!u->load()) p->late = true;
                --p->waiting;
            }
            const std::lock_guard<std::mutex> held(p->registry);
            ++p->dropped;
            if (std::none_of((const uint8_t*)m, (const uint8_t*)m + bytes, [](uint8_t b) { return b != 0; })) p->whole = false;
        });
    }
};

// A device of another kind than PinDevice, whose registrations the tier must never take once a PinDevice is its registrar.
struct OtherDevice final : backend::CpuBackend {
    std::atomic<int> entered{0};
    std::shared_ptr<void> pin_frame(void* memory, size_t) override {
        ++entered;
        return std::shared_ptr<void>(memory, [](void*) {});
    }
};

// The tier's counts once its thread beside the reader has answered every registration asked of it, waiting up to 10 s.
Tier::Counts asked(const Tier& tier) {
    for (int i = 0; i < 10000 && tier.counts().asking; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return tier.counts();
}
// The tier's counts once its thread beside the reader has given back what a shrink let go, waiting up to 10 s.
Tier::Counts drained(const Tier& tier) {
    for (int i = 0; i < 10000 && tier.counts().leaving; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return tier.counts();
}


// A device whose registration of the frames it is asked for, in turn from 1, refuses those `refuse` names (Backend::pin_frame).
struct PickyDevice final : backend::CpuBackend {
    std::atomic<int> calls{0};
    std::vector<int> refuse;
    std::shared_ptr<void> pin_frame(void* memory, size_t) override {
        const int n = ++calls;
        if (std::find(refuse.begin(), refuse.end(), n) != refuse.end()) return nullptr;
        return std::shared_ptr<void>(memory, [](void*) {});
    }
};
// The tier's counts once `n` registrations were made or refused, waiting up to 10 s.
Tier::Counts answered(const Tier& tier, uint64_t n) {
    for (int i = 0; i < 10000 && tier.counts().pinned + tier.counts().refused < n; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return tier.counts();
}
void copy_in(const Fixture& f, uint8_t* to, size_t e) {
    for (int i = 0, off = 0; i < 3; off += int(kStride[i]), ++i) std::memcpy(to + off, f.bytes.data() + f.at(0, i) + e * kStride[i], kStride[i]);
}

// A device whose slots are host memory, which copies a slot back at the offsets it is given.
struct SlotDevice final : backend::CpuBackend {
    std::vector<uint8_t> slots[3];
    std::shared_ptr<void> pin_frame(void* memory, size_t) override {
        return std::shared_ptr<void>(memory, [](void*) {});
    }
    bool queue_expert_slots(const backend::ExpertSlots&, const uint32_t* from, uint8_t* const* dst, const backend::ExpertShape* const* shapes, size_t n, backend::Ticket) override {
        for (size_t p = 0; p < n; ++p)
            for (int i = 0; i < 3; ++i) std::memcpy(dst[p] + shapes[p]->at[i], slots[i].data() + from[p] * kStride[i], kStride[i]);
        return true;
    }
};

// A slot that moves to an open layer or back keeps the name of the expert whose bytes it holds until a pull overwrites it.
// That expert is then copied back by its own layer's need into its own layer's frame layout, unless a slot or a frame holds it already.
void moved_slot_keeps_its_expert(const Fixture& f) {
    // The borrower's frames start each stack where the strides end, the lender's 64 bytes in, as files at other page phases lay them.
    const backend::ExpertShape plain(kStride), shifted(kStride, {}, {64, backend::ExpertShape::kAny, backend::ExpertShape::kAny});
    std::vector<double> warm(kExperts, 0.0), lender(kExperts, 0.0), borrower(kExperts, 0.0);
    warm[4] = 1, warm[5] = 1.5, warm[6] = 2, warm[7] = 2.5, warm[8] = 2.75, warm[9] = 9;
    lender[0] = 3, lender[1] = 5, lender[2] = 4, borrower[9] = 0.5;
    Tier t(shifted.end, 3 * kExperts, 0, [&] { return std::optional<size_t>(5 * Tier::whole_pages(shifted.end)); }, reads());
    // Slots 0 and 1 are A's, 2 to 4 are B's with its experts 0, 1 and 2; a layer with no slot in the pool holds the frames.
    const uint32_t A = t.add_layer(kExperts, 2, plain, {0, 1}, of_rows(borrower), 0), B = t.add_layer(kExperts, 3, shifted, {0, 1, 2}, of_rows(lender), 0, {2, 3, 4}), W = t.add_layer(kExperts, 1, plain, {}, of_rows(warm), 1);
    for (uint32_t e = 4; e < 9; ++e) copy_in(f, t.warm(W, e), e);
    SlotDevice dev;
    require(place(t, dev) && answered(t, 5).pinned == 5, "the device did not register the load's frames");
    const auto stack = [&](int region, int i, size_t e) { return f.bytes.data() + f.at(region, i) + e * kStride[i]; };
    const auto put = [&](uint32_t slot, int region, size_t e) {
        for (int i = 0; i < 3; ++i) std::memcpy(dev.slots[i].data() + slot * kStride[i], stack(region, i, e), kStride[i]);
    };
    for (int i = 0; i < 3; ++i) dev.slots[i].resize(5 * kStride[i]);
    put(0, 0, 0), put(1, 0, 1), put(2, 1, 0), put(3, 1, 1), put(4, 1, 2);
    const auto kept = [&](uint32_t layer, const backend::ExpertShape& shape, int region, uint32_t e) {
        const uint8_t* at = t.holds(layer, e);
        for (int i = 0; at && i < 3; ++i)
            if (std::memcmp(at + shape.at[i], stack(region, i, e), kStride[i])) return false;
        return at != nullptr;
    };
    const backend::ExpertSlots none;
    // A's experts lie in the file's region 0 and B's in 1; the pull lands in its slot behind the copy back.
    const auto pull = [&](uint32_t layer, uint32_t slot, uint32_t e, uint64_t serial) {
        Reader r(f, &t);
        const int region = layer == B;
        Ring::Source s = r.source(region, true, layer);
        s.shape = region ? shifted : plain, s.back = &dev, s.slots = &none, s.serial = serial;
        uint8_t* const to[3] = {r.ring[0].data(), r.ring[1].data(), r.ring[2].data()};
        copy_wave(s, Wave({{slot, e}}, false).pairs.data(), 1, to, 0, r.pool, r.held, r.paths);
        put(slot, region, e);
        r.held.release();
    };
    const uint64_t before = t.serial(B);
    require(t.lend_to(1, A, 1, 0).at(0).slot == 2 && !t.seated(B, 0), "the least needed expert's slot was not lent, or its expert still counts as on the card");
    require(!t.holds(B, 0) && t.counts().left == 0, "a lend alone let an expert go or copied it");
    pull(A, 2, 9, t.serial(A));
    require(t.counts().left == 1 && t.counts().kept == 1, "the lender's expert in a lent slot was not offered a frame when a pull took the slot");
    require(kept(B, shifted, 1, 0) && !t.holds(A, 0), "a lent slot's expert was kept under the borrower, or not at its own layer's offsets");
    // The slot goes back holding A's expert 9, needed less than every frame, so B's pull offers it a frame and finds none: it is counted, as A's.
    require(t.give_back(1, A).size() == 1 && !t.seated(A, 9), "a returned slot still counts its borrower's expert as on the card");
    pull(B, 2, 5, t.serial(B));
    require(t.counts().left == 2 && t.counts().outranked == 1 && t.counts().unregistered == 0 && t.seated(B, 5), "the borrower's expert in a returned slot was not offered a frame by its need");
    // A wave of B recorded before its slot moved still writes the slot on the device, so its expert is the one the next pull overwrites; B's expert 5 leaves at that wave.
    require(t.lend_to(2, A, 1, 0).at(0).slot == 2, "the least needed slot was not lent again");
    pull(B, 2, 6, before);
    require(t.counts().moved_pulls == 1 && !t.seated(B, 6) && t.counts().left == 3, "a wave recorded before the lend named its expert as on the card, or took no expert's bytes");
    pull(A, 2, 10, t.serial(A));
    require(t.counts().left == 4, "the expert a late wave wrote into a moved slot was not offered a frame when it was overwritten");
    t.give_back(2, A);
    // B's expert 2 leaves with its slot 4 and comes into slot 3 again before slot 4 is overwritten, so nothing is copied for it.
    require(t.lend_to(3, A, 2, 0).size() == 2 && t.list(B).size() == 1, "two slots were not lent");
    const uint32_t stays = t.list(B)[0];
    require(stays == 3, "the lender did not keep its most needed expert's slot");
    pull(B, 3, 2, t.serial(B));
    const uint64_t left = t.counts().left;
    pull(A, 4, 11, t.serial(A));
    require(left == 5 && t.counts().left == left && t.seated(B, 2), "an expert another slot holds was copied back from the slot it was lent in");
}

// A close's copies back: of the experts that lose their slots only one the tier would keep is copied to a frame, with its own bytes, also where the reader comes to the borrower's last pull after the slots went back.
void close_copies_needed_experts(const Fixture& f) {
    std::vector<double> warm(kExperts, 0.0), lender(kExperts, 0.0), borrower(kExperts, 0.0), coming(kExperts, 0.0);
    warm[4] = 1, warm[5] = 1.5, warm[6] = 2, warm[7] = 2.5, coming[8] = 0.1;
    lender[0] = 3, lender[1] = 5, lender[2] = 4, borrower[0] = 0.5, borrower[1] = 3.5;
    Tier t(kStride[0] + kStride[1] + kStride[2], 3 * kExperts, 0, [&] { return std::optional<size_t>(5 * frame()); }, reads());
    const uint32_t A = t.add_layer(kExperts, 2, kStride, {0, 1}, of_rows(borrower), 0), B = t.add_layer(kExperts, 3, kStride, {0, 1, 2}, of_rows(lender), 0, {2, 3, 4}), W = t.add_layer(kExperts, 1, kStride, {}, of_rows(warm), 1), H = t.add_layer(kExperts, 1, kStride, {}, of_rows(coming), 1);
    for (uint32_t e = 4; e < 8; ++e) copy_in(f, t.warm(W, e), e);
    copy_in(f, t.warm(H, 8), 8);
    SlotDevice dev;
    require(place(t, dev) && answered(t, 5).pinned == 5, "the device did not register the load's frames");
    const auto stack = [&](int region, int i, size_t e) { return f.bytes.data() + f.at(region, i) + e * kStride[i]; };
    const auto put = [&](uint32_t slot, int region, size_t e) {
        for (int i = 0; i < 3; ++i) std::memcpy(dev.slots[i].data() + slot * kStride[i], stack(region, i, e), kStride[i]);
    };
    for (int i = 0; i < 3; ++i) dev.slots[i].resize(5 * kStride[i]);
    put(0, 0, 0), put(1, 0, 1), put(2, 1, 0), put(3, 1, 1), put(4, 1, 2);
    const auto kept = [&](uint32_t layer, int region, uint32_t e) {
        const uint8_t* at = t.holds(layer, e);
        for (int i = 0; at && i < 3; ++i)
            if (std::memcmp(at + backend::ExpertShape(kStride).at[i], stack(region, i, e), kStride[i])) return false;
        return at != nullptr;
    };
    const backend::ExpertSlots none;
    const auto wave = [&](std::vector<uint32_t> pairs, uint64_t serial, bool moves) {
        Reader r(f, &t);
        Ring::Source s = r.source(0, true, A);
        s.shape = backend::ExpertShape(kStride), s.back = &dev, s.slots = &none, s.serial = serial, s.moves = moves;
        uint8_t* const to[3] = {r.ring[0].data(), r.ring[1].data(), r.ring[2].data()};
        const std::vector<uint32_t> asked = pairs;
        copy_wave(s, pairs.data(), pairs.size() / 2, to, 0, r.pool, r.held, r.paths);
        for (size_t p = 0; p < asked.size(); p += 2) put(asked[p] >> 16, 0, asked[p] & 0xffffu);
        r.held.release();
    };
    // A held pass keeps an expert of a coming layer, needed less than any that leaves: its frame is no leaver's, so it says nothing of what the tier would keep (0xffff is no slot, and the base's take counts no pick).
    const uint32_t held[2] = {0xffffu << 16 | 8, 1};
    Tier::Use use[1];
    t.backend::ExpertTier::take(H, held, 1, use, {9, true, true, false, 0});
    t.done(use, 1, true);
    require(t.lend_to(1, A, 2, 1).size() == 2 && t.list(A) == std::vector<uint32_t>{0, 1, 2, 4}, "the open layer did not borrow the two least needed slots");
    const uint64_t open = t.serial(A);
    wave({2u << 16 | 9, 1}, open, false);
    require(kept(B, 1, 0), "the lender's first expert was not copied back as its slot was taken");
    require(t.give_back(1, A).size() == 2, "the close did not give the slots back");
    // The reader sees the borrower's last pull only now, and then the close's wave, in the order the device ran them.
    wave({4u << 16 | 10, 1}, open, false);
    require(kept(B, 1, 2) && !t.seated(A, 10), "a pull read after its slot went back let the lender's expert go without its copy, or seated its own");
    const Tier::Counts n = t.counts();
    wave({0u << 16 | 9, Tier::kInSlot | 2, 1u << 16 | 10, Tier::kInSlot | 4}, open, true);
    const Tier::Counts c = t.counts();
    require(t.seated(A, 9) && t.seated(A, 10) && !t.seated(A, 0) && !t.seated(A, 1) && c.stayed == 2 && c.stayed_moved == 0 && c.left == n.left + 2, "a close's wave did not move the borrower's experts into its own slots");
    require(kept(A, 0, 1) && c.stayed_backs == 1 && c.stayed_bytes == kStride[0] + kStride[1] + kStride[2], "a needed expert a close replaced is not in host memory with its bytes, or is not counted");
    require(!t.holds(A, 0) && c.stayed_dropped == 1 && c.kept == n.kept + 1, "a close waited for the copy of an expert needed less than all the tier keeps");
    require(t.holds(H, 8), "the held pass lost its expert");
    // The returned slots still hold the bytes of experts the layer keeps in its own, which leave nothing to copy.
    wave({2u << 16 | 11, 1, 4u << 16 | 12, 1}, open, false);
    require(t.counts().left == c.left, "an expert its close moved was copied back from the slot it left");
}

// An expert a wave takes a slot from is offered only a frame the registrar holds as registered, the least needed of those below its need, which a cheaper frame not registered does not displace; with none it is let go and counted.
// The offered frame is pinned and filling from take until release, past done: a shrink keeps it, a pull of its expert meets no hit, and a lost copy gives it back only at release.
void leaver_takes_registered_frame(const Fixture& f) {
    // Three frames holding experts 6, 7 and 8, needed 4, 2 and 1, with 8's registration refused; two slots holding 0, needed 3, and 1.
    std::vector<double> needs(kExperts, 0.0);
    needs[0] = 3, needs[6] = 4, needs[7] = 2, needs[8] = 1;
    // A reserve of 100 frames above room for 3, so a room of 0 asks every frame back.
    std::optional<size_t> room = 103 * frame();
    const auto make = [&](PickyDevice& dev, std::vector<int> refuse) {
        auto t = std::make_unique<Tier>(kBytes, kExperts, 100 * frame(), [&] { return room; }, reads());
        t->add_layer(kExperts, 2, kStride, {0, 1}, needs);
        warm_from(f, *t, 0, 6), warm_from(f, *t, 0, 7), warm_from(f, *t, 0, 8);
        dev.refuse = std::move(refuse);
        require(place(*t, dev) && answered(*t, 3).pinned == 3 - dev.refuse.size(), "the frames the load filled were not answered by the registrar");
        return t;
    };
    const Wave in9({{0, 9}}, false), again0{{1, 0}};
    Tier::Use u[1], v[1];
    {
        PickyDevice dev;
        auto t = make(dev, {3});
        uint8_t* const of7 = const_cast<uint8_t*>(t->holds(0, 7));
        uint8_t* const of8 = const_cast<uint8_t*>(t->holds(0, 8));
        t->take(0, in9.pairs.data(), 1, u, {0, true});
        require(u[0].back == of7 && !t->holds(0, 7) && t->holds(0, 8) == of8 && t->pinned(of7) == Tier::Pinned::yes, "a leaver was not offered the least needed registered frame, or a cheaper unregistered one was taken");
        // A shrink while the copy is in flight gives back every frame but the one the leaver fills.
        room = 0;
        t->refresh(true);
        require(drained(*t).held == 1 && !t->holds(0, 6) && !t->holds(0, 8), "a shrink kept a frame nothing uses, or took the frame a copy back fills");
        copy_in(f, u[0].back, 0);
        t->done(u, 1, true);
        require(drained(*t).held == 1 && !t->holds(0, 0), "a copied-back frame was given back, or served its expert, before the pull's ticket was behind it");
        t->take(0, again0.pairs.data(), 1, v);
        require(!v[0].frame && t->counts().hits == 0 && t->counts().met_filling == 1, "a pull hit a frame whose copy back may still be in flight, or was not counted as meeting it filling");
        t->done(v, 1, true);
        t->release(&u[0].back, 1);
        require(t->holds(0, 0) == of7 && is_expert(f, of7, 0), "a released copy back did not keep its expert");
        const Tier::Counts c = t->counts();
        require(c.left == 1 && c.kept == 1 && c.unregistered == 0, "the leaver's copy back was not counted kept");
        t->refresh(true);
        require(drained(*t).held == 0, "a shrink kept a released copy back");
    }
    {
        // With every frame below its need unregistered, the leaver is let go and counted; with no copy back it is offered nothing and not counted.
        room = 103 * frame();
        PickyDevice dev;
        auto t = make(dev, {2, 3});
        t->take(0, in9.pairs.data(), 1, u, {0, true});
        require(!u[0].back && t->holds(0, 7) && t->holds(0, 8), "a leaver was offered a frame the registrar does not hold as registered");
        t->done(u, 1, true);
        Tier::Counts c = t->counts();
        require(c.left == 1 && c.kept == 0 && c.unregistered == 1, "a leaver with no registered frame was not counted");
        t->take(0, Wave({{0, 10}}, false).pairs.data(), 1, u, {0, false});
        require(!u[0].back && t->counts().left == 1 && t->counts().unregistered == 1, "a wave that copies no slot back offered or counted a leaver");
        t->done(u, 1, true);
    }
    // A group's leaver serves once every member's part is released, and not at all where one member lost its part.
    for (const bool loses : {false, true}) {
        room = 103 * frame();
        PickyDevice dev;
        auto t = make(dev, {3});
        Tier::Use g[3][1];
        for (uint32_t m = 0; m < 3; ++m) t->take(0, in9.pairs.data(), 1, g[m], {0, true, false, false, ~uint64_t(0), false, {1, 0, m, 3}});
        require(g[0][0].back && g[0][0].back == g[1][0].back && g[1][0].back == g[2][0].back, "a group's members were not given one frame for the expert that leaves");
        copy_in(f, g[0][0].back, 0);
        g[1][0].lost = loses;
        for (uint32_t m = 0; m < 3; ++m) {
            require(!t->holds(0, 0) && t->counts().kept + t->counts().lost == 0, "an expert served, or its frame went, before every member's part of it was released");
            t->done(g[m], 1, true), t->release(&g[m][0].back, 1);
        }
        const Tier::Counts c = t->counts();
        require((t->holds(0, 0) != nullptr) != loses && c.left == 1 && c.kept == !loses && c.lost == loses, "a group's copy back was not one expert kept or lost");
        room = 0;
        t->refresh(true);
        require(drained(*t).held == 0, "a group's copy back left a pin");
    }
    // A group of which one member copies nothing back, whichever comes first: a frame offered before the tier knew of it is lost with its last member and no later wave offers one.
    const Wave in10 = Wave({{3, 10}}, false);
    for (const uint32_t cannot : {0u, 1u}) {
        room = 103 * frame();
        PickyDevice dev;
        auto t = make(dev, {3});
        Tier::Use g[2][1];
        for (uint32_t m = 0; m < 2; ++m) t->take(0, in9.pairs.data(), 1, g[m], {0, m != cannot, false, false, ~uint64_t(0), false, {1, 0, m, 2}});
        require((g[0][0].back != nullptr) == (cannot != 0) && g[0][0].back == g[1][0].back, "a group's first member that copies nothing back asked for a frame, or one that does was given none");
        for (uint32_t m = 0; m < 2; ++m) {
            uint8_t* const back = g[m][0].back;
            g[m][0].lost = back && m == cannot;
            t->done(g[m], 1, true);
            if (back) t->release(&back, 1);
        }
        require(!t->holds(0, 0) && t->counts().kept == 0 && t->counts().lost == cannot, "an expert served without the part of a member that copies nothing back");
        const uint64_t left = t->counts().lost;
        for (uint32_t m = 0; m < 2; ++m) t->take(0, in10.pairs.data(), 1, g[m], {0, m != cannot, false, false, ~uint64_t(0), false, {2, 0, m, 2}});
        require(!g[0][0].back && !g[1][0].back, "a group known to have a member that copies nothing back was offered a frame");
        for (uint32_t m = 0; m < 2; ++m) t->done(g[m], 1, true);
        room = 0;
        t->refresh(true);
        require(t->counts().lost == left && drained(*t).held == 0, "a group with a member that copies nothing back left a pin");
    }
    {
        // A member that never comes to a wave gives no part of its leaver: the frame is lost once that member comes to a later one.
        room = 103 * frame();
        PickyDevice dev;
        auto t = make(dev, {3});
        Tier::Use g[2][1];
        t->take(0, in9.pairs.data(), 1, g[0], {0, true, false, false, ~uint64_t(0), false, {1, 0, 0, 2}});
        uint8_t* const back = g[0][0].back;
        require(back != nullptr, "a group's first member was given no frame for the expert that leaves");
        t->done(g[0], 1, true), t->release(&back, 1);
        require(!t->holds(0, 0) && t->counts().lost == 0, "an expert served, or its frame went, with a member still to come");
        for (uint32_t m = 0; m < 2; ++m) t->take(0, in10.pairs.data(), 1, g[m], {0, true, false, false, ~uint64_t(0), false, {2, 0, m, 2}});
        require(!t->holds(0, 0) && t->counts().lost == 1, "an expert served without the part of a member that never came");
        for (uint32_t m = 0; m < 2; ++m) {
            uint8_t* const next = g[m][0].back;
            t->done(g[m], 1, true);
            if (next) t->release(&next, 1);
        }
        room = 0;
        t->refresh(true);
        require(drained(*t).held == 0, "a member that never came left a pin");
    }
    {
        // A lost copy back keeps its frame pinned to the release, since a piece queued before the loss may still write it, and then gives it back with no hit on its bytes.
        room = 103 * frame();
        PickyDevice dev;
        auto t = make(dev, {3});
        t->take(0, in9.pairs.data(), 1, u, {0, true});
        require(u[0].back != nullptr, "a leaver with a registered frame below its need was not offered it");
        u[0].lost = true;
        t->done(u, 1, true);
        room = 0;
        t->refresh(true);
        require(drained(*t).held == 1 && !t->holds(0, 0), "a lost copy back's frame went before its release, or kept its expert");
        t->release(&u[0].back, 1);
        const Tier::Counts c = t->counts();
        require(!t->holds(0, 0) && c.kept == 0 && c.left == 1 && c.lost == 1, "a lost copy back kept its frame or was not counted");
        t->refresh(true);
        require(drained(*t).held == 0, "a lost copy back's frame stayed after its release");
    }
}

// A tier of one or two layers of two slots whose frames `dev` registers, for waves that copy slots back.
struct BackTier {
    const Fixture& f;
    PickyDevice dev;
    Tier t;
    Tier::Use u[2];
    BackTier(const Fixture& fx, size_t frames, const std::vector<uint32_t>& cards, const std::vector<double>& need, std::initializer_list<std::pair<uint32_t, uint32_t>> warm, int layers = 1)
        : f(fx), t(kBytes, 2 * kExperts, 0, [=] { return std::optional<size_t>(frames * frame()); }, reads()) {
        for (int l = 0; l < layers; ++l) t.add_layer(kExperts, cards.size(), kStride, cards, need);
        for (const auto& [l, e] : warm) warm_from(f, t, l, e);
        require(place(t, dev) && answered(t, warm.size()).pinned == warm.size(), "the frames the load filled were not registered");
    }
    // One wave that copies slots back, run to its release.
    void wave(uint32_t layer, const Wave& w, uint64_t pass = 0, bool held = false, bool last = false) {
        t.take(layer, w.pairs.data(), w.n(), u, {pass, true, held, last});
        t.done(u, w.n(), true);
        for (size_t p = 0; p < w.n(); ++p)
            if (u[p].back) t.release(&u[p].back, 1);
    }
};

// A device whose copy engine fills the frames of a wave's leavers: a copy that fails after it was taken leaves the frame's old bytes and says so to copies_failed alone, as the pull's ticket behind it comes all the same.
struct BackDevice final : backend::CpuBackend {
    std::vector<uint8_t> slot;  // what the slot copied back holds, an expert's stacks at their frame offsets
    bool fails = false;
    std::atomic<bool> failed{false};
    std::shared_ptr<void> pin_frame(void* memory, size_t) override { return std::shared_ptr<void>(memory, [](void*) {}); }
    bool queue_expert_slots(const backend::ExpertSlots&, const uint32_t*, uint8_t* const* dst, const backend::ExpertShape* const*, size_t n, backend::Ticket) override {
        for (size_t p = 0; p < n && !fails; ++p) std::memcpy(dst[p], slot.data(), slot.size());
        return true;
    }
    bool ticket_expert_slots(const backend::Buffer& words, size_t at, uint64_t value) override {
        failed = fails;
        reinterpret_cast<std::atomic<uint64_t>*>((uint8_t*)const_cast<void*>(words.host_ptr()) + at)->store(value, std::memory_order_release);
        return true;
    }
    void wait_expert_slots() override {
        if (failed) throw std::runtime_error("a copy back failed");
    }
    bool copies_failed() override { return failed; }
};

// A copy back that fails after its wave took it: the ring asks before it lets the half's frames go, at the half's next wave and at a drain, so no pull is served the frame, while one that landed keeps its expert.
void late_failed_copy_back(const Fixture& f) {
    for (const bool fails : {false, true})
        for (const bool drained_only : {false, true}) {
            const std::string at = std::string(fails ? "a failed copy back" : "a copy back that landed") + (drained_only ? ", drained" : ", at its half's next wave");
            BackDevice dev;
            dev.slot.resize(frame()), dev.fails = fails;
            copy_in(f, dev.slot.data(), 0);
            // One registered frame, holding 7, needed less than 0, which slot 0 gives up for 9.
            std::vector<double> need(kExperts, 0.0);
            need[0] = 3, need[7] = 2;
            Tier t(kBytes, kExperts, 0, [] { return std::optional<size_t>(frame()); }, reads());
            t.add_layer(kExperts, 2, kStride, {0, 1}, need);
            warm_from(f, t, 0, 7);
            require(place(t, dev) && answered(t, 1).pinned == 1, "the frame the load filled was not registered");
            const uint8_t* const of7 = t.holds(0, 7);
            format::FileReader file(f.path.u8string());
            Ring ring(dev, Ring::kHalf, kStride);
            const backend::ExpertSlots slots;
            Ring::Source s{};
            s.shape = kStride;
            for (int i = 0; i < 3; ++i) s.file[i] = &file, s.file_at[i] = f.at(0, i);
            s.tier = &t, s.back = &dev, s.slots = &slots, s.place = true;
            uint32_t* const x = (uint32_t*)const_cast<void*>(ring.exchange_buffer().host_ptr());
            const auto wave = [&](uint64_t seq, uint32_t pulls) {
                uint32_t* const w = x + ring.half_at(seq);
                w[Ring::kPulls] = pulls, w[Ring::kPairs] = 0u << 16 | 9u, w[Ring::kPairs + 1] = 1;
                reinterpret_cast<std::atomic<uint32_t>*>(w + Ring::kTag)->store(uint32_t(seq), std::memory_order_release);
                ring.request(dev.submit(), seq, s);
            };
            const uint64_t first = ring.next();
            wave(first, 1);
            const auto* const ticket = reinterpret_cast<const std::atomic<uint64_t>*>(x + ring.half_at(first));
            for (int i = 0; i < 10000 && !ticket->load(std::memory_order_acquire); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            require(ticket->load() == first && t.counts().left == 1 && !t.holds(0, 0) && !t.holds(0, 7), at + ": the wave did not queue its leaver, or its frame served an expert under the copy");
            if (!drained_only) ring.next(), wave(ring.next(), 0);
            ring.drain();
            const Tier::Counts c = t.counts();
            if (fails) require(!t.holds(0, 0) && c.kept == 0 && c.stranded == 1, at + ": its expert counts as good in host memory");
            else require(t.holds(0, 0) == of7 && is_expert(f, of7, 0) && c.kept == 1 && c.stranded == 0 && c.back_syncs == uint64_t(drained_only), at + ": its expert was not kept, or the host waited for it");
        }
}

// A group of which one card copies no slot back: the member that comes first queues its part, and the other, given the same frame, leaves its part out, so the frame does not serve the expert that left.
void group_card_without_copies(const Fixture& f) {
    for (const bool both : {true, false}) {
        const std::string at = both ? "a group whose cards all copy back" : "a group with a card that copies nothing back";
        BackDevice dev;
        dev.slot.resize(frame());
        copy_in(f, dev.slot.data(), 0);
        // One registered frame, holding 7, needed less than 0, which slot 0 gives up for 9.
        std::vector<double> need(kExperts, 0.0);
        need[0] = 3, need[7] = 2;
        Tier t(kBytes, kExperts, 0, [] { return std::optional<size_t>(frame()); }, reads());
        t.add_layer(kExperts, 2, kStride, {0, 1}, need);
        warm_from(f, t, 0, 7);
        require(place(t, dev) && answered(t, 1).pinned == 1, "the frame the load filled was not registered");
        format::FileReader file(f.path.u8string());
        const backend::ExpertSlots slots;
        struct Member {
            Ring::Source s{};
            Wave w{{0, 9}};
            std::vector<uint8_t> entries[3];
            core::JobThreads pool{0};
            Ring::Links links;
            Ring::Held held;
            Ring::Paths paths;
            std::unique_ptr<Ring::Copy> copy;
        } m[2];
        for (uint32_t i = 0; i < 2; ++i) {
            Ring::Source& s = m[i].s;
            s.shape = kStride, s.tier = &t, s.slots = &slots, s.place = true, s.share = {1, 0, i, 2};
            s.back = i || both ? &dev : nullptr;
            uint8_t* to[3];
            for (int k = 0; k < 3; ++k) s.file[k] = &file, s.file_at[k] = f.at(0, k), m[i].entries[k].assign(kStride[k], 0), to[k] = m[i].entries[k].data();
            m[i].copy = std::make_unique<Ring::Copy>(s, m[i].w.pairs.data(), 1, to, 0, m[i].pool, m[i].held, m[i].links, nullptr);
        }
        m[1].copy->begin();
        require(m[1].held.backs && t.counts().left == 1, at + ": the first member queued no copy back");
        m[0].copy->begin();
        require(m[0].held.backs == both, at + ": a member's copies back do not follow its card");
        for (const uint32_t i : {1u, 0u}) m[i].copy->rest(), m[i].copy->end(m[i].paths);
        for (const Member& one : m)
            for (int k = 0; k < 3; ++k) require(std::equal(one.entries[k].begin(), one.entries[k].end(), f.bytes.begin() + std::ptrdiff_t(f.at(0, k) + 9 * kStride[k])), at + ": a member got other bytes than its pull's");
        m[1].held.release();
        require(!t.holds(0, 0), at + ": the expert that left served before every member's release");
        m[0].held.release();
        const Tier::Counts c = t.counts();
        require((t.holds(0, 0) != nullptr) == both && c.kept == uint64_t(both) && c.lost == uint64_t(!both), at + ": the expert that left was kept with a part missing, or lost with every part there");
    }
}

// Where a wave copies slots back the tier keeps one copy of an expert: a pull takes no other expert's frame, and a leaver takes that of an expert also on a card, the surest to stay there, before any one copy.
void one_copy(const Fixture& f) {
    {
        // Frames of 0, also in slot 0, and 7; slots 0 and 1 hold 0 and 1.
        std::vector<double> need(kExperts, 0.0);
        need[0] = 5, need[1] = 3, need[7] = 2, need[9] = 6;
        BackTier b(f, 2, {0, 1}, need, {{0, 0}, {0, 7}});
        require(b.t.counts().seated == 1, "a frame whose expert is on a card was not counted");
        b.wave(0, Wave{{1, 9}});
        require(!b.u[0].frame && b.u[0].back && b.t.holds(0, 1) && b.t.holds(0, 7) && !b.t.holds(0, 0) && b.t.counts().seated == 0, "a reply's read took a frame, or its leaver not the frame of the expert on a card");
        b.wave(0, Wave{{0, 7}});
        require(b.u[0].frame && !b.u[0].fill && b.u[0].back && b.t.holds(0, 0) && b.t.holds(0, 7) && b.t.counts().seated == 1, "a pull from a frame was not served from it, or its leaver was not kept");
        b.wave(0, Wave{{1, 1}});
        require(!b.u[0].frame && b.t.holds(0, 0) && b.t.holds(0, 9) && !b.t.holds(0, 7), "the frame of the expert that came to a card from it did not go first");
    }
    {
        // Slots hold 0 to 3 and frames 2, 3 and 9: 0 has no need, and 1 more than 2.
        std::vector<double> need(kExperts, 1.0);
        need[0] = 0, need[1] = 3, need[3] = 5, need[4] = 4, need[9] = 4;
        BackTier b(f, 3, {0, 1, 2, 3}, need, {{0, 2}, {0, 3}, {0, 9}});
        b.wave(0, Wave{{0, 4}});
        require(b.u[0].back && b.t.holds(0, 0) && b.t.holds(0, 3) && b.t.holds(0, 9) && !b.t.holds(0, 2), "a leaver of no need did not take the less needed of two frames as sure to stay on their card");
        b.wave(0, Wave{{1, 9}});
        require(b.u[0].back && b.t.holds(0, 1) && b.t.holds(0, 0) && b.t.holds(0, 9) && !b.t.holds(0, 3), "a leaver took a one copy while an expert on a card had a frame");
        b.wave(0, Wave{{0, 5}});
        require(b.u[0].back && b.t.holds(0, 4) && b.t.holds(0, 1) && b.t.holds(0, 0) && !b.t.holds(0, 9), "the frame of the expert on a card did not go first");
        b.wave(0, Wave{{2, 6}});
        require(b.u[0].back && b.t.holds(0, 2) && b.t.holds(0, 4) && b.t.holds(0, 1) && !b.t.holds(0, 0), "the least needed one copy did not go first");
    }
    {
        // A leaver needed less than every one copy takes the frame of an expert on a card, and with none is let go: one of no need is counted apart.
        std::vector<double> need(kExperts, 0.0);
        need[1] = 1, need[7] = 4;
        BackTier b(f, 2, {0, 1, 2}, need, {{0, 1}, {0, 7}});
        b.wave(0, Wave{{0, 9}});
        require(b.u[0].back && b.t.holds(0, 0) && b.t.holds(0, 7) && !b.t.holds(0, 1), "a leaver needed less than every one copy was let go beside a second copy");
        b.wave(0, Wave({{1, 10}}, false));
        require(b.u[0].back && b.t.holds(0, 1) && b.t.holds(0, 7) && !b.t.holds(0, 0), "a leaver did not take the frame of a one copy needed less");
        b.wave(0, Wave({{2, 11}}, false));
        require(!b.u[0].back && b.t.holds(0, 1) && b.t.holds(0, 7) && b.t.counts().unneeded == 1 && b.t.counts().unregistered == 0, "a leaver of no need took a one copy's frame, or was not counted");
    }
    {
        // A frame no expert has costs none its place, so a reply's read fills it, and counts as a second copy once it holds the bytes.
        BackTier b(f, 2, {0, 1}, std::vector<double>(kExperts, 0.0), {{0, 7}});
        const Wave w{{0, 9}};
        b.t.take(0, w.pairs.data(), 1, b.u, {0, true});
        require(b.u[0].frame && b.u[0].fill && b.t.counts().seated == 0, "a reply's read left a frame no expert has empty, or it counted as a copy while filling");
        b.t.done(b.u, 1, true);
        require(b.t.holds(0, 9) && b.t.counts().seated == 1 && b.t.counts().evicted == 0, "a filled frame of an expert on a card was not counted");
    }
    {
        // A held pass's frames, also on a card, stay with it: a reply's leaver takes the one copy needed less.
        std::vector<double> need(kExperts, 0.0);
        need[7] = 0.5;
        BackTier b(f, 3, {5, 6}, need, {{0, 7}}, 2);
        b.wave(1, Wave({{0, 2}, {1, 3}}, false), 1, true);
        require(answered(b.t, 3).pinned == 3 && b.t.counts().seated == 2, "a held pass's fills were not registered");
        b.wave(0, Wave{{0, 9}});
        b.wave(0, Wave{{0, 10}});
        require(b.u[0].back && b.t.holds(0, 9) && b.t.holds(1, 2) && b.t.holds(1, 3) && !b.t.holds(0, 7), "a leaver took a frame a held pass keeps");
    }
}

// The load gives the registrar before it fills any frame (Backend::ready_frames), so each frame it fills after that is registered with no pull asking.
// The second is filled once the first is answered, when the tier's thread has looked at every frame and sleeps.
void load_registers_after(const Fixture& f) {
    PickyDevice dev;
    Tier t(kBytes, kExperts, 0, [] { return std::optional<size_t>(2 * frame()); }, reads());
    t.add_layer(kExperts, 2, kStride, {0, 1}, {});
    require(place(t, dev), "the device did not become the tier's registrar");
    for (const uint32_t e : {7u, 8u}) {
        warm_from(f, t, 0, e);
        require(answered(t, e - 6).pinned == e - 6, "a frame filled after the registrar was given waits for a pull to be registered");
    }
}

// A leaver offered no frame is counted by its cause: every frame's expert is needed more, or the frame that would have done is held by a wave; and where the devices refuse every frame the pulls keep what they read.
void leaver_causes(const Fixture& f) {
    std::vector<double> need(kExperts, 0.0);
    need[0] = 1, need[1] = 1, need[7] = 4, need[8] = 4;
    const Wave in9{{0, 9}}, in7{{1, 7}};
    BackTier b(f, 2, {0, 1}, need, {{0, 7}, {0, 8}});
    b.wave(0, in9);
    require(!b.u[0].back && b.t.counts().outranked == 1 && b.t.counts().unregistered == 0, "a leaver needed less than every frame's expert was not counted so");
    b.wave(0, in7);
    require(!b.u[0].back && b.t.counts().busy == 1 && b.t.counts().outranked == 1, "a leaver whose one frame its own wave reads was not counted so");
    const Tier::Counts c = b.t.counts();
    require(c.left == 2 && c.kept + c.lost + c.unregistered + c.ruled + c.busy + c.outranked + c.unneeded == c.left, "the leavers' causes do not add up");

    PickyDevice dev;
    dev.refuse = {1, 2};
    need[8] = 0.5;
    Tier t(kBytes, kExperts, 0, [] { return std::optional<size_t>(2 * frame()); }, reads());
    t.add_layer(kExperts, 2, kStride, {0, 1}, need);
    warm_from(f, t, 0, 7), warm_from(f, t, 0, 8);
    require(place(t, dev) && answered(t, 2).refused == 2, "the device did not refuse both frames");
    Tier::Use u[1];
    t.take(0, in9.pairs.data(), 1, u, {0, true});
    require(u[0].frame && u[0].fill && !u[0].back && t.counts().left == 0 && t.holds(0, 7) && !t.holds(0, 8), "a reply's read left the frames of a device that refuses them all to the load's experts");
    t.done(u, 1, true);
    require(t.holds(0, 9), "a refused frame did not keep what a reply read");
}

// A prompt pass's leaver takes frames only of layers every prompt pass in flight has gone past, until each has ended and its waves are filled: a pass may still pull at the layer it is at.
void prompt_leaves_layers_ahead(const Fixture& f) {
    std::vector<double> need(kExperts, 5.0);
    need[8] = 2, need[9] = 3;
    // One pass alone: its leavers in a layer's first wave leave the layer's own frames to its next wave.
    BackTier own(f, 2, {0, 1}, need, {{0, 8}, {0, 9}});
    own.t.begin_pass(1, true), own.t.wave_queued(1);
    own.wave(0, Wave({{0, 4}, {1, 5}}, false), 1);
    own.wave(0, Wave({{0, 8}, {1, 9}}, false), 1);
    require(own.t.counts().hits == 2 && own.t.counts().passed == 2, "a prompt's leavers took the frames of experts its next wave of the layer pulled");

    // An expert the pass has on the card needs no frame of its own, so its layer's leavers take that one alone.
    BackTier spent(f, 2, {0, 1}, need, {{0, 8}, {0, 9}});
    spent.t.begin_pass(1, true), spent.t.wave_queued(1);
    spent.wave(0, Wave({{0, 8}}, false), 1);
    require(!spent.u[0].back && spent.t.counts().ruled == 1, "a prompt's leaver took the frame its own wave reads");
    spent.wave(0, Wave({{1, 4}}, false), 1);
    require(spent.u[0].back && spent.t.holds(0, 1) && spent.t.holds(0, 9) && !spent.t.holds(0, 8), "a prompt's leaver did not take the frame of its layer's expert the pass has on the card");

    BackTier b(f, 2, {0, 1}, need, {{0, 9}, {1, 8}}, 3);
    // Pass 1 is at layer 2, 2 at layer 1, and 3 has a wave no reader has taken.
    for (const uint64_t pass : {1, 2, 3}) b.t.begin_pass(pass, true), b.t.wave_queued(pass);
    b.t.wave_filled(1, 2), b.t.wave_filled(2, 1);
    require(b.t.counts().flights == 3, "a prompt pass between two waves was forgotten");
    b.wave(2, Wave({{0, 4}}, false), 1);
    require(!b.u[0].back && b.t.counts().ruled == 1, "a prompt's leaver took a frame before every pass had gone past a layer, or was not counted");
    b.t.end_holds(3);
    b.wave(2, Wave({{1, 5}}, false), 1);
    require(!b.u[0].back && b.t.counts().ruled == 2, "a stopped pass with a wave in a ring stopped limiting a prompt's leavers");
    b.t.wave_filled(3, 0);
    require(b.t.counts().flights == 2, "a stopped pass outlived its last wave");
    b.wave(2, Wave({{0, 6}}, false), 1);
    require(b.u[0].back && b.t.holds(2, 4) && b.t.holds(1, 8) && !b.t.holds(0, 9), "a prompt's leaver took the frame of the layer another pass is at, or not that of one every pass has gone past");
    b.t.end_pass(2);
    b.wave(2, Wave({{1, 7}}, false), 1);
    require(b.u[0].back && b.t.holds(2, 5) && !b.t.holds(1, 8) && b.t.counts().ruled == 2, "an ended pass still limited a prompt's leavers");
    b.t.end_pass(1);
    require(b.t.counts().flights == 0 && b.t.counts().held_reads == 0, "a prompt pass outlived its end, or held a frame");
}

// A held pass that comes to a layer again takes frames behind it for its leavers whatever their need, and keeps them until it closes the layer; its last step's leavers go by need, as does one of no need.
void held_pass_keeps_its_leavers(const Fixture& f) {
    std::vector<double> need(kExperts, 5.0);
    need[0] = 1, need[2] = 0, need[6] = 2;
    BackTier b(f, 3, {0, 1}, need, {{0, 6}, {0, 7}, {1, 8}}, 2);
    b.wave(1, Wave({{0, 4}}, false), 1, true);
    require(b.u[0].fill && b.u[0].back && b.t.holds(1, 0) && b.t.holds(1, 8) && !b.t.holds(0, 7), "a held pass's leaver, which its next step pulls again, did not take the frame of a layer behind it");
    b.wave(0, Wave{{1, 9}});
    require(!b.u[0].back && b.t.counts().ruled == 1 && b.t.holds(1, 0), "a reply's leaver took a frame a held pass keeps for its leaver");
    b.t.close(1, 1);
    b.wave(0, Wave{{0, 10}, {1, 11}});
    require(b.u[1].back && b.t.holds(0, 9) && !b.t.holds(1, 0), "a held pass's leaver kept its frame past the layer's close");

    BackTier last(f, 3, {0, 1}, need, {{0, 6}, {0, 7}, {1, 8}}, 2);
    last.wave(1, Wave({{0, 4}}, false), 1, true, true);
    require(!last.u[0].back && last.t.holds(0, 7), "a leaver of a held pass's last step took the frame of an expert needed more");
    BackTier none(f, 3, {2, 1}, need, {{0, 6}, {0, 7}, {1, 8}}, 2);
    none.wave(1, Wave({{0, 4}}, false), 1, true);
    require(!none.u[0].back && none.t.holds(0, 7) && none.t.counts().ruled + none.t.counts().busy + none.t.counts().unneeded == 1, "a held pass's leaver of no need took a frame");
}

// What a step's rows add to their picks, by the rows their prompt runs, neither the step's nor a reused prefix, each prompt of a step by its own; and whether its slots start a reply (ExpertRing::source).
void prompt_rows_weigh(const Fixture&) {
    backend::ExpertSlots c;
    c.n_expert = kExperts, c.slots = 2;
    using backend::HeldStep;
    const auto adds = [&](const std::vector<backend::RowRun>& runs) { return Ring::adds_of(runs.back().end, {runs.data(), runs.size()}); };
    const auto of = [&](const std::vector<backend::RowRun>& runs, HeldStep held = HeldStep::none) { return Ring::source(c, runs.back().end, adds(runs), held, held == HeldStep::none ? 0 : 1); };
    const uint32_t one = Tier::kPick;
    for (const size_t step : {size_t(64), size_t(1024)})
        require(adds({{step, 4096, false, 4096}}).word == one / 64, "a long prompt's row does not weigh by its prompt's rows alone");
    require(adds({{64, 17200, false, 256}}).word == one / 16 && adds({{64, 17200}}).word == one / 8, "a new turn's row weighs by the prefix it reuses");
    const std::vector<backend::RowRun> three{{1, 1, true}, {65, 4096, false, 4096}, {129, 256, false, 256, true}};
    const std::vector<uint32_t> mixed = adds(three).rows;
    require(mixed.size() == 129 && mixed[0] == (one | Ring::Adds::kReplyBit) && mixed[1] == one / 64 && mixed[64] == one / 64 && mixed[65] == one / 16 && of(three).leaves, "a step's prompts do not each weigh by their own rows beside a reply's");
    // The last 16 rows of the prompt that ends weigh as its reply's will and continue none; a shorter prompt's all do, and each of a step's prompts has its own.
    require(mixed[112] == one / 16 && mixed[113] == one && mixed[128] == one && adds(three).all == uint64_t(one) * 17 + one / 64 * 64 + one / 16 * 48, "a prompt's last rows do not weigh as its reply's");
    require(adds({{9, 9, false, 9, true}}).word == one && adds({{9, 9, false, 9, true}}).rows.empty() && adds({{64, 256, false, 256}}).word == one / 16, "a prompt of few rows does not weigh as its reply's rows, or one that goes on does");
    std::vector<backend::RowRun> ten;
    for (size_t i = 0; i < 10; ++i) ten.push_back({(i + 1) * 64, 64, false, 64, true, uint32_t(i)});
    const std::vector<uint32_t> each = adds(ten).rows;
    for (size_t i = 0; i < each.size(); ++i) require(each[i] == ((i % 64 < 48 ? one / 8 : one) | uint32_t(i / 64) << Ring::Adds::kTurnAt), "one of ten prompts that end in a step lost its last rows' weight or its request");
    require(of({{64, 64, false, 64, true}}, HeldStep::last).leaves && !of({{64, 128, false, 128}}, HeldStep::last).leaves && !of({{2, 1, true}}).leaves, "a step but one that ends a prompt leaves its slots to a reply, or that one does not");
    for (const size_t rows : {size_t(1), size_t(131072), size_t(131073), size_t(1) << 22}) require(Tier::prompt_pick(rows) >= 1 && std::abs(double(Tier::prompt_pick(rows)) - Tier::kPick / std::sqrt(double(rows))) <= 0.5, "a prompt's row is not rounded to nearest");
}

// A short prompt through the ring keeps no frames, and its flight goes as it ends: run, stopped with a wave still queued, or with a wave whose read failed; a held pass that ends without its layer's close leaves no frame kept.
void prompt_pass_ends(const Fixture& f) {
    HeldRing h(f);
    h.held = false;
    h.wave(1, 1, false, true, {{0, 1}, {1, 2}});
    require(h.decode(3) && h.tier.counts().held_reads == 0, "a short prompt's wave kept its frames");
    h.wave(2, 1, false, true, {{0, 1}});
    h.ring.drain();
    require(h.tier.counts().flights == 1, "a short prompt was forgotten between its layers");
    h.tier.end_pass(1);
    require(h.tier.counts().flights == 0, "a short prompt outlived its end");
    h.dev.shut.store(true, std::memory_order_release);
    h.wave(1, 2, false, true, {{0, 4}});
    h.tier.end_holds(2);
    require(h.tier.counts().flights == 1, "a stopped prompt was forgotten with a wave in the ring");
    h.dev.shut.store(false, std::memory_order_release);
    h.ring.drain();
    require(h.tier.counts().flights == 0 && h.tier.counts().held_late == 0, "a stopped prompt outlived its last wave, or was counted as held");
    h.past = uint64_t(1) << 40;
    h.wave(1, 3, false, true, {{0, 5}});
    h.tier.end_pass(3);
    h.ring.drain();
    require(h.tier.counts().flights == 0, "a prompt whose wave failed outlived it");
    h.ring.reset();   // the failure faulted the ring, which takes no wave until it starts over
    h.past = 0, h.held = true;
    h.wave(2, 4, false, true, {{0, 6}, {1, 7}});
    require(!h.decode(8), "a held pass kept no frames");
    h.tier.end_pass(4);
    require(h.tier.counts().flights == 0 && h.decode(8), "a held pass that ended kept a layer nothing closed");
}

// A tier layer has one ring reader: the device that first takes its waves keeps it, and another's is refused.
void one_reader_a_layer() {
    Tier t(kBytes, kExperts, 0, [] { return std::optional<size_t>(0); }, reads());
    for (int l = 0; l < 2; ++l) t.add_layer(kExperts, 2, kStride, {}, {});
    const int a = 0, b = 0;
    t.bind(0, &a), t.bind(0, &a), t.bind(1, &b);
    bool refused = false;
    try {
        t.bind(0, &b);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    require(refused, "a second device's ring was let read a layer another reads");
}

// A registrar whose `make` throws as the tier keeps it reads nothing in place and counts the step, and a later step's registrar still starts.
void registrar_counts_a_throw() {
    std::optional<size_t> room = 8 * frame();
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [&] { return room; }, reads());
    struct Throws {
        Throws() = default;
        Throws(const Throws&) { throw std::runtime_error("a maker the tier cannot keep"); }
        std::shared_ptr<void> operator()(void*, size_t) const { return nullptr; }
    };
    const Throws bad;
    require(!tier.registrar(typeid(PinDevice), bad) && tier.counts().unstarted == 1 && tier.counts().other_kind == 0,
            "a registrar whose maker threw read frames in place, or the step was not counted as unstarted");
    require(tier.registrar(typeid(PinDevice), [](void*, size_t) { return std::shared_ptr<void>(); }) && tier.counts().unstarted == 1,
            "a registrar after one that threw did not start, or counted its step as unstarted");
}

// A pull of an expert in a frame the device pinned copies nothing: its entry word names the frame, which stays held past the wave until released, and a second card's pull of it registers nothing.
// A shrink keeps every held frame and drops a released frame's registration before its memory; a refused or throwing registration is copied to its ring entry and not asked again, and a short read of a held fill leaves nothing held.
void device_reads_frames_in_place(const Fixture& f) {
    PinDevice dev, card;
    std::optional<size_t> room = (100 + 8) * frame();
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 100 * frame(), [&] { return room; }, reads());
    tier.add_layer(kExperts, 64, kStride, {}, {});
    Reader r(f, &tier), r2(f, &tier);
    r.back = &dev, r2.back = &card, r.base = 4;
    std::atomic<bool> go{false};
    dev.pins.hold = &go;
    require(r.copy(Wave{{0, 3}, {1, 5}}, 0) == 0 && r.holds(0, 3, 0) && r.holds(1, 5, 0) && r.held.frames.empty() && r.paths.late == 2 && r.counted(),
            "a pull of a frame whose registration was only asked for was not copied to its ring entry, or not counted late");
    go = true;
    require(asked(tier).pinned == 2 && dev.pins.made == 2, "the thread beside the reader did not register the frames asked for");
    r.clear();
    require(r.copy(Wave{{0, 3}, {1, 5}}, 0) == 2 && r.in_frame(0, 3) && r.in_frame(1, 5), "a wave's reads did not land in the frames its entry words name");
    require(r.ring_empty() && dev.pins.made == 2 && tier.counts().pinned == 2 && r.held.tier == &tier && r.held.frames.size() == 2 && r.paths.in_frame == 2 && r.counted(),
            "a pull of a pinned frame was copied to the ring, its frame registered again, or not held past the wave");
    go = false;
    require(r2.copy(Wave{{2, 5}, {3, 7}}, 0) == 1 && r2.in_frame(0, 5) && r2.holds(1, 7, 0) && r2.paths.in_frame == 1 && r2.paths.late == 1, "a second card's pull of a pinned frame was copied");
    go = true;
    require(asked(tier).pinned == 3 && dev.pins.made == 3 && card.pins.made == 0, "a second card's pull of a pinned frame registered it again, or the registrar of the first device did not serve it");
    dev.pins.hold = nullptr;
    r2.held.release();
    r2.clear();
    require(r2.copy(Wave{{2, 5}, {3, 7}}, 0) == 2 && r2.in_frame(0, 5) && r2.in_frame(1, 7) && r2.ring_empty() && r2.paths.in_frame == 2, "a second card's pulls of pinned frames were copied");
    // A device of another kind sharing the tier is refused by its registrar and counted: it registers nothing and copies its pulls through the ring.
    OtherDevice other;
    Reader r4(f, &tier);
    r4.back = &other;
    require(r4.copy(Wave{{4, 5}}, 0) == 1 && r4.holds(0, 5, 0) && r4.words[0] == 0 && r4.paths.no_place == 1 && r4.counted() && r4.held.frames.empty(), "a device of another kind read a frame in place");
    require(other.entered == 0 && tier.counts().other_kind == 1 && tier.counts().pinned == 3, "a device of another kind registered a frame, or its refusal was not counted");
    room = 0;
    tier.refresh(true);
    require(tier.counts().held == 3 && dev.pins.dropped + card.pins.dropped == 0, "a shrink took a frame a device was still to read in place");
    // Nor does a pull past the shrink reuse a frame a device still reads: with no room it reads the file into its entry.
    Reader r3(f, &tier);
    r3.back = &dev;
    require(r3.copy(Wave{{8, 9}}, 0) == 0 && r3.paths.no_frame == 1 && r3.holds(0, 9, 0) && tier.holds(0, 3) && tier.holds(0, 5) && tier.holds(0, 7) && !tier.holds(0, 9) && tier.counts().held == 3,
            "a pull past a shrink took a frame a device was still to read in place");
    r.held.release();
    tier.refresh(true);
    require(drained(tier).held == 2 && dev.pins.dropped == 1 && !tier.holds(0, 3) && tier.holds(0, 5) && r.held.frames.empty(), "a released frame stayed, or one another card holds went");
    r2.held.release();
    tier.refresh(true);
    require(drained(tier).held == 0 && dev.pins.dropped == 3 && dev.pins.whole, "a frame's registration did not go before its memory");

    room = (100 + 8) * frame();
    tier.refresh(true);
    dev.pins.refuse = true;
    require(r.copy(Wave{{4, 9}}, 0) == 0 && r.words[0] == 4 && r.holds(0, 9, 0) && r.held.frames.empty() && r.paths.late + r.paths.unpinned == 1 && asked(tier).refused == 1,
            "a pull of a frame the device refused was not copied to its ring entry");
    dev.pins.refuse = false;
    require(r.copy(Wave{{5, 9}}, 1) == 1 && r.words[0] == 4 && r.holds(0, 9, 0) && dev.pins.made == 3 && r.paths.late + r.paths.unpinned == 2 && r.paths.unpinned >= 1 && r.held.frames.empty(),
            "a refused frame was asked for again, or its pull not counted refused");
    dev.pins.raise = true;
    require(r.copy(Wave{{6, 11}}, 0) == 0 && r.holds(0, 11, 0) && asked(tier).refused == 2 && r.held.frames.empty() && r.counted(), "a registration that threw was not taken as a refusal");
    dev.pins.raise = false;

    // A short read of a frame the device pinned fails the wave, which holds nothing, and the frame goes back with no pin left.
    Ring::Source s = r.source(0, true);
    s.file_at[2] = f.bytes.size();
    Wave w{{7, 13}};
    Ring::Held held;
    Ring::Paths paths;
    uint8_t* const to[3] = {r.ring[0].data(), r.ring[1].data(), r.ring[2].data()};
    bool threw = false;
    tier.tick(Tier::kPick);
    try {
        copy_wave(s, w.pairs.data(), w.n(), to, 0, r.pool, held, paths);
    } catch (const std::exception&) {
        threw = true;
    }
    require(threw && held.frames.empty() && !tier.holds(0, 13) && asked(tier).pinned == 4 && dev.pins.made == 4, "a short read of a pinned frame did not fail, or left its frame held");
    room = 0;
    tier.refresh(true);
    require(drained(tier).held == 0 && dev.pins.made == dev.pins.dropped && dev.pins.whole, "a failed fill's frame kept a pin, or its registration outlived its memory");

    // A device that reads no frame in place counts each pull with a frame as no_place, and a pull with no frame or no tier as no_frame.
    room = (100 + 8) * frame();
    tier.refresh(true);
    Reader plain(f, &tier), none(f, nullptr);
    plain.copy(Wave{{0, 1}, {1, 2}}, 0);
    none.copy(Wave{{0, 1}}, 0);
    room = 0;
    tier.refresh(true);
    plain.copy(Wave{{2, 4}}, 0);
    require(plain.paths.no_place == 2 && plain.paths.no_frame == 1 && plain.counted() && none.paths.no_frame == 1 && none.counted() && plain.held.frames.empty(), "a pull was counted on another path than the one it took");
}

// A registration's drop may wait on the devices' streams, which may wait on the reader's next ticket.
// The reader neither drops nor makes a registration: a shrink leaves the drop and a new frame's registration to the thread beside it, so the reader's next take runs, also after the tier's first registration threw.
void drop_waits_beside_the_reader(const Fixture& f) {
    PinDevice dev;
    std::optional<size_t> room = (100 + 8) * frame();
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 100 * frame(), [&] { return room; }, reads());
    tier.add_layer(kExperts, 64, kStride, {}, {});
    Reader r(f, &tier);
    r.back = &dev, r.base = 4;
    dev.pins.raise = true;
    require(r.copy(Wave{{6, 11}}, 0) == 0 && r.holds(0, 11, 0) && asked(tier).refused == 1 && r.held.frames.empty(), "a tier's first registration that threw was not taken as a refusal");
    dev.pins.raise = false;
    r.copy(Wave{{0, 3}}, 0);
    require(asked(tier).pinned == 1 && r.copy(Wave{{0, 3}}, 0) == 1 && r.in_frame(0, 3) && dev.pins.made == 1, "a wave's read did not land in the frame its device pinned");
    r.held.release();
    const uint8_t* const going = tier.holds(0, 3);
    std::atomic<bool> taken{false};
    dev.pins.until = &taken;
    room = 0;
    tier.refresh(true);
    room = (100 + 8) * frame();
    tier.refresh(true);
    r.copy(Wave{{1, 5}}, 1);
    // The frame whose drop still waits is in no list a fill takes from, so the queue holds at most an ask and a drop a frame.
    require(tier.counts().leaving == 1 && tier.holds(0, 5) && tier.holds(0, 5) != going, "a shrink's frame was committed again while its drop waited");
    taken = true;
    require(drained(tier).held == 1 && asked(tier).pinned == 2 && dev.pins.dropped == 1 && dev.pins.made == 2 && dev.pins.whole,
            "a shrink's frame did not go, its memory went before its registration, or the next frame was not registered after it");
    require(!dev.pins.late, "a registration's drop held the reader up: it, or the next frame's registration behind it, ran on the reader's thread or under the tier's mutex");

    // A frame a shrink lets go while its registration is still queued is not registered: its drop gives the memory back alone.
    std::atomic<bool> go{false};
    dev.pins.hold = &go;
    r.copy(Wave{{2, 7}}, 0);
    for (int i = 0; i < 5000 && dev.pins.entered < 4; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    r.copy(Wave{{3, 9}}, 0);
    r.held.release();
    room = 0;
    tier.refresh(true);
    go = true;
    const Tier::Counts c = drained(tier);
    require(c.held == 0 && c.pinned == 3 && dev.pins.made == 3 && dev.pins.dropped == 3 && dev.pins.whole, "a frame let go while its registration was queued was registered, or a registration outlived its memory");
    dev.pins.hold = nullptr;
}

// The registrar's device outlives every registration made through it: the tier drops them as it goes, before its memory, as the runtime declares its tier after its devices.
void registrar_outlives_tier(const Fixture& f) {
    PinDevice dev;
    {
        std::optional<size_t> room = (100 + 8) * frame();
        Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 100 * frame(), [&] { return room; }, reads());
        tier.add_layer(kExperts, 64, kStride, {}, {});
        Reader r(f, &tier);
        r.back = &dev;
        r.copy(Wave{{0, 3}, {1, 5}}, 0);
        require(asked(tier).pinned == 2 && r.copy(Wave{{0, 3}, {1, 5}}, 0) == 2 && r.in_frame(0, 3) && r.in_frame(1, 5), "the registrar's device did not read its frames in place");
        r.held.release();
        require(dev.pins.dropped == 0, "a registration went while its tier lived");
    }
    require(dev.pins.made == 2 && dev.pins.dropped == 2 && dev.pins.whole, "a tier left a registration behind it, or dropped one after its memory");
}

// The ring's reader holds the frames a wave's pull reads in place until it fills the same half again, after the wave whose ticket follows that pull on the stream, and at drain.
// A wider layer replaces the ring while its last waves' frames are held, and the old ring lets them go first; the ring's counts take every pull on one path.
void ring_holds_frames_a_half(const Fixture& f) {
    PinDevice dev;
    std::optional<size_t> room = (100 + 8) * frame();
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 100 * frame(), [&] { return room; }, reads());
    tier.add_layer(kExperts, 64, kStride, {}, {});
    format::FileReader file(f.path.u8string());
    backend::ExpertSlots::RingCounts counts;
    std::unique_ptr<Ring> ring = std::make_unique<Ring>(dev, Ring::kHalf, kStride);
    Ring::Source s{};
    s.shape = kStride;
    for (int i = 0; i < 3; ++i) s.file[i] = &file, s.file_at[i] = f.at(0, i);
    s.tier = &tier, s.one_row = true, s.counts = &counts, s.place = place(tier, dev);
    const auto shrunk = [&] {
        room = 0;
        tier.refresh(true);
        const size_t held = drained(tier).held;
        room = (100 + 8) * frame();
        tier.refresh(true);
        return held;
    };
    // A wave as the device leaves it in its half, then the reader's fill, waited for by its ticket; `before` takes the frames held once the reader had 20 ms while the device had not run the wave.
    const auto wave = [&](std::initializer_list<std::pair<uint32_t, uint32_t>> pulls, size_t* before = nullptr) -> const uint32_t* {
        uint32_t* const x = (uint32_t*)const_cast<void*>(ring->exchange_buffer().host_ptr());
        const uint64_t seq = ring->next();
        uint32_t* const w = x + ring->half_at(seq);
        size_t n = 0;
        for (const auto& [slot, e] : pulls) w[Ring::kPairs + 2 * n++] = slot << 16 | e;
        w[Ring::kPulls] = uint32_t(n), w[Ring::kTag] = uint32_t(seq);
        tier.tick(Tier::kPick);
        dev.behind = before != nullptr;
        ring->request(dev.submit(), seq, s);
        if (before) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            *before = shrunk();
            dev.behind = false;
        }
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (reinterpret_cast<const std::atomic<uint64_t>*>(w)->load(std::memory_order_acquire) != seq)
            if (std::chrono::steady_clock::now() > until) throw std::runtime_error("the ring's reader did not fill a wave");
        return w;
    };
    // Registers a wave's frames before the ring's wave, through fills of their own outside the ring and the thread beside the reader, and holds them in `ahead` until released.
    Ring::Held ahead;
    core::JobThreads pool{2};
    std::vector<uint8_t> scratch[3];
    for (int i = 0; i < 3; ++i) scratch[i].assign(Ring::kMaxHalf * kStride[i], 0);
    const auto pin_ahead = [&](std::initializer_list<std::pair<uint32_t, uint32_t>> pulls) {
        uint8_t* const to[3] = {scratch[0].data(), scratch[1].data(), scratch[2].data()};
        Ring::Paths paths;
        for (int pass = 0; pass < 2; ++pass) {
            Wave w(pulls);
            tier.tick(Tier::kPick);
            copy_wave(s, w.pairs.data(), w.n(), to, 0, pool, ahead, paths);
            asked(tier);
        }
        require(paths.in_frame >= pulls.size() && paths.in_frame + paths.late == 2 * pulls.size(), "a wave's frames were not registered ahead of it");
    };
    pin_ahead({{0, 3}, {1, 5}});
    const uint32_t* const w1 = wave({{0, 3}, {1, 5}});
    ahead.release();
    require((w1[Ring::kPairs + 1] & Ring::kInFrame) && (w1[Ring::kPairs + 3] & Ring::kInFrame), "the ring's reader did not leave its wave's frames to be read in place");
    require(shrunk() == 2, "the frames of a wave were let go before its pull");
    pin_ahead({{2, 7}});
    wave({{2, 7}});
    ahead.release();
    require(shrunk() == 3, "the other half's wave let go the frames of the first");
    size_t before = 0;
    pin_ahead({{3, 9}});
    wave({{3, 9}}, &before);
    ahead.release();
    require(before == 4, "the reader let go a half's frames before the device had run the half's next wave");
    require(shrunk() == 2 && tier.holds(0, 7) && tier.holds(0, 9) && dev.pins.dropped == 2 && dev.pins.whole, "the next fill of a half did not let go the frames of its last wave, and only those");
    require(counts.pulled == 4 && counts.in_frame == 4 && counts.no_frame + counts.late + counts.unpinned + counts.no_place == 0, "the ring did not count its pulls as read in place");
    backend::ExpertSlots wider;
    for (int i = 0; i < 3; ++i) wider.stack[i].stride = 2 * kStride[i];
    Ring::of(ring, dev, wider, "");
    require(shrunk() == 0 && dev.pins.made == dev.pins.dropped, "a ring replaced while its pulls' frames were held kept them");
    pin_ahead({{4, 11}});
    wave({{4, 11}});
    ahead.release();
    require(shrunk() == 1, "the new ring did not hold its wave's frame");
    ring->drain();
    require(shrunk() == 0, "a drained ring kept frames");
}

// A card whose slots are host memory, for the randomized check: a copy back runs with the pull behind it, or as it is waited for, and reads the slot as it is then.
struct TwinDevice final : backend::CpuBackend {
    static constexpr size_t kBytes = kStride[0] + kStride[1] + kStride[2];
    struct Back {
        const uint8_t* from;
        uint8_t* to;
        size_t bytes;
    };
    std::vector<uint8_t> slots;  // by slot an expert's stacks one after another
    std::vector<Back> backs;
    bool refuse = false;         // the copies back asked for are not queued
    uint8_t* at(size_t slot, int i) { return slots.data() + slot * kBytes + (i > 0 ? kStride[0] : 0) + (i > 1 ? kStride[1] : 0); }
    std::shared_ptr<void> pin_frame(void* memory, size_t) override { return std::shared_ptr<void>(memory, [](void*) {}); }
    bool queue_expert_slots(const backend::ExpertSlots&, const uint32_t* from, uint8_t* const* dst, const backend::ExpertShape* const* shapes, size_t n, backend::Ticket) override {
        for (size_t p = 0; !refuse && p < n; ++p)
            for (int i = 0; i < 3; ++i) backs.push_back({at(from[p], i), dst[p] + shapes[p]->at[i], kStride[i]});
        return !refuse;
    }
    void wait_expert_slots() override {
        for (const Back& b : backs) std::memcpy(b.to, b.from, b.bytes);
        backs.clear();
    }
};

// What the randomized check's sequences came to, so that a list of seeds that never reaches a case fails.
struct Reached {
    uint64_t waves = 0, crossed = 0, wiped = 0, moved = 0, backs = 0, lost = 0, joined = 0, cancelled = 0, faults = 0, undone = 0, restored = 0, rooms = 0, orphans = 0, shrunk = 0, twos = 0, in_frame = 0;
};

// The queue the randomized check reads through, which takes the file it is given, where the check slows and fails the reads.
format::ReadQueue& through_file() {
    static format::ReadQueue q(format::ReadQueue::kDemand, format::ReadQueue::kPrompt, format::ReadQueue::kPiece, false);
    return q;
}

// One tier under a random sequence of steps, moves of slots, refusals, cancelled passes, failed and slow reads and a changing host budget, drawn from `seed`.
// The host records steps, lends, returns and rows ahead of the card, which runs them in that order, so waves recorded before a slot moved are taken after it (`expert-tier-random` in docs/TESTS.md).
class Twin {
public:
    static constexpr uint32_t kLayers = 3;

private:
    static constexpr uint32_t kSlots = 9, kNone = ~uint32_t(0);
    static constexpr uint64_t kNoRead = ~uint64_t(0);
    struct Op {
        enum Kind { step, moves, lend, rows } kind;
        uint32_t layer = 0;
        uint64_t serial = 0, pass = 0;
        bool last = false, empties = false;
        std::vector<uint32_t> slots = {};          // those a lend or return moves, a close's pulls leave or a pass's rows overwrite
        std::vector<std::vector<uint32_t>> lists = {};  // every layer's slots behind a lend or return
    };
    struct Pass {
        uint64_t id;
        std::shared_ptr<const void> follow;
        uint32_t layer = 0, steps = 0;
        bool come = false, open = false;
        std::vector<uint32_t> room = {};
    };
    struct Holder {
        uint32_t layer = kNone, expert = kNone;
        bool mapped = false;   // the card's map of the layer finds the expert there
        bool crossed = false;  // the pull that filled the slot was recorded before the slot last moved, so the tier does not name it
    };

    // The file, whose reads wait while the disk is slow and fail for one expert.
    Fixture f;
    std::mutex disk_;
    std::condition_variable turn_;
    bool slow_ = false;
    size_t waiting_ = 0;           // the reads a slow disk holds
    uint64_t bad_ = kNoRead;  // the failing expert, by its layer and number

    std::mt19937_64 rng_;
    Reached& got_;
    TwinDevice dev_;
    size_t frames_, others_ = 0;                  // the host's room in frames, and what other uses take of it
    std::atomic<const Tier*> live_{nullptr};
    std::unique_ptr<Tier> t;
    const bool pins_;                             // the card reads registered frames in place and copies slots back
    std::array<backend::ExpertShape, kLayers> shape_;
    std::array<Holder, kSlots> card_;
    std::vector<std::vector<uint32_t>> lists_;    // by layer its slots as the card has them
    std::set<uint32_t> room_;                     // the slots out of every list, by the host's record
    std::deque<Op> ops_;
    std::vector<Pass> passes_;
    uint64_t last_pass_ = 0, pulls_ = 0, joined_ = 0;
    core::JobThreads pool_{2};
    std::vector<uint8_t> ring_[3];
    Ring::Held held_[2];
    std::ostringstream trace_;

    uint32_t below(size_t n) { return uint32_t(rng_() % n); }
    bool one_in(uint32_t n) { return below(n) == 0; }
    template <class V>
    void shuffle(V& v) {
        for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[below(i)]);
    }
    template <class... A>
    void say(const A&... a) {
        ((trace_ << a), ...);
        trace_ << "\n";
    }
    static void hold(bool ok, const std::string& what) {
        if (!ok) throw std::logic_error(what);
    }
    static std::string name(uint32_t layer, uint32_t e) { return "expert " + std::to_string(e) + " of layer " + std::to_string(layer); }

    // Whether `at(i)` gives the stacks of the layer's expert `e` as the file has them.
    template <class At>
    bool whole(uint32_t layer, uint32_t e, const At& at) const {
        for (int i = 0; i < 3; ++i)
            if (std::memcmp(at(i), f.bytes.data() + f.at(int(layer), i) + e * kStride[i], kStride[i])) return false;
        return true;
    }
    std::vector<std::vector<uint32_t>> lists() const {
        std::vector<std::vector<uint32_t>> out;
        for (uint32_t l = 0; l < kLayers; ++l) out.push_back(t->list(l));
        return out;
    }
    static std::vector<uint32_t> slots_of(const std::vector<Tier::Lend>& moved) {
        std::vector<uint32_t> out;
        for (const Tier::Lend& d : moved) out.push_back(d.slot);
        return out;
    }

    void disk(bool slow, uint64_t bad) {
        std::lock_guard<std::mutex> lock(disk_);
        slow_ = slow, bad_ = bad;
        turn_.notify_all();
    }
    // Waits until nothing moves by itself: the registrations and the frames given back are done, and every read ahead has ended or, with a slow disk, as many wait there as the queue begins.
    void quiet() {
        const auto still = [&] {
            const Tier::Counts n = t->counts();
            if (n.asking || n.leaving) return false;
            if (!slow_) return !n.streaming;
            size_t parts = 0;
            const auto [slots, frames, spare] = t->snapshot(0);
            for (const auto& F : frames) parts += F.parts;
            std::lock_guard<std::mutex> lock(disk_);
            return waiting_ == std::min(parts, format::ReadQueue::kForecast);
        };
        for (int i = 0;; ++i) {
            if (still()) return;
            hold(i < 20000, "a read ahead, a registration or a frame given back did not end in 20 s");
            if (i < 200) std::this_thread::yield();
            else std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    void record_lend(const std::vector<uint32_t>& slots, bool empties) {
        Op op{Op::lend};
        op.slots = slots, op.empties = empties, op.lists = lists();
        ops_.push_back(std::move(op));
    }
    void record_step(uint32_t layer, uint64_t pass, bool last) {
        Op op{Op::step};
        op.layer = layer, op.pass = pass, op.last = last, op.serial = t->serial(layer);
        if (pass) t->wave_queued(pass);
        ops_.push_back(std::move(op));
        say("record step of layer ", layer, " pass ", pass, last ? " last" : "", " serial ", ops_.back().serial);
    }
    void record_rows(const std::vector<uint32_t>& slots) {
        Op op{Op::rows};
        op.slots = slots;
        ops_.push_back(std::move(op));
    }
    // A lend the device takes, or refuses, which undoes it, at times once the card ran a step meanwhile.
    std::vector<uint32_t> lend(uint64_t pass, uint32_t layer, bool room, size_t n) {
        const std::vector<uint32_t> slots = slots_of(room ? t->lend_room(pass, layer, n, 1) : t->lend_to(pass, layer, n, 1));
        if (slots.empty()) return slots;
        say(room ? "room" : "lend", " to pass ", pass, " layer ", layer, " slots ", join(slots));
        if (one_in(6)) {
            if (one_in(2)) run_one(false);
            t->undo_lend(pass, layer, room);
            ++got_.undone, say("undone");
            return {};
        }
        if (room) room_.insert(slots.begin(), slots.end()), ++got_.rooms;
        record_lend(slots, true);
        return slots;
    }
    // Pass `pass` leaves the layer or gives its room back; a return the device refuses is restored and asked for again.
    void give(uint64_t pass, uint32_t layer, bool room, bool stay) {
        const uint64_t serial = t->serial(layer);
        std::vector<Tier::Lend> back = t->give_back(pass, layer, room, stay);
        if (back.empty()) return;
        if (one_in(6)) {
            if (one_in(2)) run_one(false);
            t->restore(pass, layer, std::move(back), room);
            ++got_.restored, say("return restored");
            back = t->give_back(pass, layer, room, stay);
            hold(!back.empty(), "a restored return had no slots to give back");
        }
        const std::vector<uint32_t> slots = slots_of(back);
        say(room ? "room" : "layer", " ", layer, " back from pass ", pass, stay ? " staying" : "", " slots ", join(slots));
        if (room)
            for (const uint32_t s : slots) room_.erase(s);
        if (stay) {
            Op op{Op::moves};
            op.layer = layer, op.serial = serial, op.slots = slots;
            t->move_queued(layer);
            ops_.push_back(std::move(op));
        }
        record_lend(slots, !stay);
    }
    static std::string join(const std::vector<uint32_t>& v) {
        std::string s;
        for (const uint32_t x : v) s += (s.empty() ? "" : ",") + std::to_string(x);
        return s;
    }

    // The slots pulls may take and the experts they may bring, as the card chooses them.
    using Pairs = std::vector<uint32_t>;
    Pairs draw(uint32_t layer, std::vector<uint32_t>& slots, std::vector<uint32_t>& experts, size_t most, bool reply) {
        Pairs pairs;
        for (size_t n = std::min({size_t(1 + below(most)), slots.size(), experts.size()}); n > 0; --n) {
            pairs.push_back(slots.back() << 16 | experts.back()), pairs.push_back(reply || one_in(3) ? 1u : 0u);
            slots.pop_back(), experts.pop_back();
        }
        say("  pulls of layer ", layer, ": ", spell(pairs));
        return pairs;
    }
    static std::string spell(const Pairs& p) {
        std::string s;
        for (size_t i = 0; i < p.size(); i += 2) s += " " + std::to_string(p[i] & 0xffff) + (p[i + 1] & Tier::kInSlot ? " from slot " + std::to_string(p[i + 1] & 0xffff) : "") + " to slot " + std::to_string(p[i] >> 16);
        return s;
    }
    Ring::Source source(const Op& op) {
        Ring::Source s{};
        s.shape = shape_[op.layer];
        for (int i = 0; i < 3; ++i) s.file[i] = f.file.get(), s.file_at[i] = f.at(int(op.layer), i);
        s.tier = t.get(), s.tier_layer = op.layer, s.pass = op.pass, s.held = op.pass != 0, s.close = op.last, s.one_row = s.reply = !op.pass && op.kind == Op::step;
        s.place = pins_ && place(*t, dev_), s.back = pins_ ? &dev_ : nullptr, s.slots = &none_, s.serial = op.serial, s.moves = op.kind == Op::moves;
        return s;
    }
    // What a wave about to be taken joins, and what it finds of the slots it takes.
    void look(const Op& op, const Pairs& pairs) {
        const auto [slots, frames, spare] = t->snapshot(op.layer);
        for (size_t p = 0; p < pairs.size(); p += 2) {
            const uint32_t e = pairs[p] & 0xffff, s = pairs[p] >> 16;
            if (!(pairs[p + 1] & Tier::kInSlot)) {
                ++pulls_;
                for (const auto& F : frames) joined_ += F.used && F.layer == op.layer && F.expert == e && F.parts;
            }
            card_[s].crossed = slots[s].moved > op.serial;
            got_.crossed += card_[s].crossed, got_.wiped += slots[s].wiped > op.serial;
        }
    }
    // The card's pulls of a wave whose reader is done: each expert's bytes from where its word says, into its slot.
    void pull(const Op& op, const Pairs& asked, const Pairs& words) {
        dev_.wait_expert_slots();
        for (size_t p = 0; p < asked.size(); p += 2) {
            const uint32_t e = asked[p] & 0xffff, s = asked[p] >> 16, w = words[p + 1];
            const bool moves = asked[p + 1] & Tier::kInSlot;
            for (int i = 0; i < 3; ++i) {
                const uint8_t* const from = moves ? dev_.at(w & ~Tier::kInSlot, i) : w & Ring::kInFrame ? t->at(w & ~Ring::kInFrame) + shape_[op.layer].at[i] : ring_[i].data() + w * kStride[i];
                std::memcpy(dev_.at(s, i), from, kStride[i]);
            }
            got_.in_frame += !moves && (w & Ring::kInFrame), got_.moved += moves;
            if (moves) card_[w & ~Tier::kInSlot] = {};
            card_[s] = {op.layer, e, true, card_[s].crossed};
            hold(whole(op.layer, e, [&](int i) { return dev_.at(s, i); }), "a pull brought other bytes than the file's for " + name(op.layer, e) + " into slot " + std::to_string(s));
        }
    }
    // The waves of one step, the second begun while the first still reads; false where a read failed, which ends both.
    bool waves(const Op& op, std::vector<Pairs> asked) {
        for (Ring::Held& h : held_) drop(h);
        const Ring::Source s = source(op);
        std::vector<Pairs> words = asked;
        uint8_t* const to[3] = {ring_[0].data(), ring_[1].data(), ring_[2].data()};
        Ring::Links links;
        Ring::Paths paths;
        const uint64_t bad = bad_;
        // No read ends while the waves begin, so what each joins is told beforehand.
        disk(true, bad);
        try {
            std::deque<Ring::Copy> copies;
            for (size_t w = 0; w < asked.size(); ++w) {
                ++got_.waves, look(op, asked[w]);
                t->tick(Tier::kPick);
                if (op.kind == Op::step) t->pick(op.layer, asked[w].data(), asked[w].size() / 2);
                copies.emplace_back(s, words[w].data(), words[w].size() / 2, to, w * kSlots, pool_, held_[w], links, nullptr);
                copies.back().begin(w > 0);
            }
            if (copies.size() > 1) copies[0].beside(copies[1]), ++got_.twos;
            disk(false, bad);
            for (size_t w = 0; w < asked.size(); ++w) copies[w].rest(), copies[w].end(paths), pull(op, asked[w], words[w]);
        } catch (const std::runtime_error&) {
            hold(bad != kNoRead, "a wave failed with no failing read");
            return false;
        }
        return true;
    }
    void drop(Ring::Held& h) {
        dev_.wait_expert_slots();
        h.release();
    }

    // Runs the oldest thing the card has still to do; without `fails` no read fails in it.
    void run_one(bool fails = true) {
        if (ops_.empty()) return;
        const Op op = std::move(ops_.front());
        ops_.pop_front();
        if (op.kind == Op::lend) {
            for (const uint32_t s : op.slots)
                if (op.empties) card_[s].mapped = false;
            lists_ = op.lists;
            return;
        }
        if (op.kind == Op::rows) {
            for (const uint32_t s : op.slots) {
                card_[s] = {};
                for (size_t k = 0; k < TwinDevice::kBytes; k += 64) dev_.slots[s * TwinDevice::kBytes + k] ^= uint8_t(1 + below(255));
            }
            return;
        }
        quiet();
        const bool slow = slow_;
        disk(slow, fails && one_in(12) ? uint64_t(op.layer) << 32 | below(kExperts) : kNoRead);
        dev_.refuse = one_in(8);
        std::vector<Pairs> asked;
        std::vector<uint32_t> slots = lists_[op.layer];
        say("run ", op.kind == Op::moves ? "a close's moves" : "a step", " of layer ", op.layer, " pass ", op.pass, " serial ", op.serial, slow ? " slow" : "", bad_ != kNoRead ? " a read fails" : "", dev_.refuse ? " copies back refused" : "");
        if (op.kind == Op::moves) {
            // Experts of the layer in the slots it returns move over those it keeps.
            Pairs pairs;
            const auto returned = [&](uint32_t s) { return std::find(op.slots.begin(), op.slots.end(), s) != op.slots.end(); };
            slots.erase(std::remove_if(slots.begin(), slots.end(), returned), slots.end());
            shuffle(slots);
            for (const uint32_t s : op.slots)
                if (card_[s].mapped && card_[s].layer == op.layer && !slots.empty() && !one_in(3)) pairs.push_back(slots.back() << 16 | card_[s].expert), pairs.push_back(Tier::kInSlot | s), slots.pop_back();
            if (!pairs.empty()) asked.push_back(std::move(pairs)), say("  moves", spell(asked.back()));
        } else {
            std::vector<uint32_t> absent;
            for (uint32_t e = 0; e < kExperts; ++e)
                if (std::none_of(card_.begin(), card_.end(), [&](const Holder& h) { return h.mapped && h.layer == op.layer && h.expert == e; })) absent.push_back(e);
            shuffle(slots), shuffle(absent);
            if (!one_in(10)) asked.push_back(draw(op.layer, slots, absent, 4, !op.pass));
            if (!asked.empty() && !slots.empty() && one_in(3)) asked.push_back(draw(op.layer, slots, absent, 4, !op.pass));
        }
        const bool ran = asked.empty() || waves(op, asked);
        if (asked.empty() && op.pass) t->come(op.pass, op.layer);
        if (op.kind == Op::moves) t->move_filled(op.layer);
        if (op.pass) t->wave_filled(op.pass, op.layer);
        if (ran && op.pass && op.last) t->close(op.pass, op.layer);
        disk(false, kNoRead);
        if (!ran) fault();
        quiet();
        disk(slow, kNoRead);
        if (one_in(2))
            for (Ring::Held& h : held_) drop(h);
    }
    // A failed read empties the pool: the passes under way end, no wave still recorded runs, and every slot starts over with no expert.
    void fault() {
        ++got_.faults, say("fault");
        for (Ring::Held& h : held_) drop(h);
        while (!passes_.empty()) cancel(passes_.size() - 1);
        for (const Op& op : ops_) {
            if (op.kind == Op::lend) lists_ = op.lists;
            if (op.kind == Op::moves) t->move_filled(op.layer);
            if (op.pass) t->wave_filled(op.pass, op.layer);
        }
        ops_.clear();
        t->empty_pool(0);
        card_ = {};
        for (uint8_t& b : dev_.slots) b ^= 0x5a;
    }

    void cancel(size_t p) {
        Pass gone = std::move(passes_[p]);
        passes_.erase(passes_.begin() + std::ptrdiff_t(p));
        got_.cancelled += t->counts().streaming != 0;
        t->end_holds(gone.id), t->disown(gone.id);
        got_.orphans += t->owed();
        say("cancel pass ", gone.id);
    }
    // What ended passes had lent comes back with the next work recorded.
    void take_back() {
        for (const uint32_t l : t->opened(Tier::kEnded)) give(Tier::kEnded, l, false, false);
        if (t->room_of(0) == std::optional<uint64_t>(Tier::kEnded)) give(Tier::kEnded, 0, true, false);
        hold(!t->owed(), "an ended pass's lends are still out once they were given back");
    }
    // A held pass goes on by one step of its path: into a layer, a step there, or out of it and to the next.
    void advance(size_t at) {
        const uint64_t id = passes_[at].id;
        Pass& p = passes_[at];
        if (!p.come) {
            p.come = true, p.steps = 1 + below(3), p.open = !one_in(3);
            if (p.open) {
                const uint32_t layer = p.layer;
                lend(id, layer, false, 1 + below(5));
                // An open that borrowed nothing or was undone may have left the pass a holder or not; the tier knows.
                const std::vector<uint32_t> open = t->opened(id);
                p.open = std::find(open.begin(), open.end(), layer) != open.end();
            }
            return;
        }
        if (p.steps) {
            if (!p.room.empty()) record_rows(p.room);
            record_step(p.layer, id, --p.steps == 0);
            return;
        }
        if (p.open) give(id, p.layer, false, !one_in(3));
        p.open = p.come = false;
        if (++p.layer < kLayers) return;
        if (!p.room.empty()) give(id, 0, true, false);
        t->end_pass(id);
        say("end pass ", id);
        passes_.erase(passes_.begin() + std::ptrdiff_t(at));
    }
    void begin() {
        Pass p{++last_pass_, t->begin_pass(last_pass_, true)};
        say("begin pass ", p.id);
        if (one_in(2)) {
            p.room = lend(p.id, 0, true, 1 + below(3));
            if (!p.room.empty()) record_rows(p.room);
        }
        passes_.push_back(std::move(p));
    }

    void step() {
        const uint32_t what = below(100);
        if (what < 22) record_step(below(kLayers), 0, false);
        else if (what < 29 && passes_.size() < 2) begin();
        else if (what < 54 && !passes_.empty()) advance(below(passes_.size()));
        else if (what < 57 && !passes_.empty()) cancel(below(passes_.size()));
        else if (what < 61) take_back();
        else if (what < 64) {
            others_ = one_in(2) ? 0 : below(frames_ + 1), t->refresh(true);
            say("other uses take ", others_, " frames");
            quiet();
            const Tier::Counts n = t->counts();
            const auto [slots, frames, spare] = t->snapshot(0);
            hold(n.held * n.frame <= n.budget || std::none_of(frames.begin(), frames.end(), [](const auto& F) { return F.used && !F.pins && !F.filling; }), "after a shrink the tier holds more than its budget and a frame it could give back");
            ++got_.shrunk;
        } else if (what < 71) {
            quiet();
            disk(!slow_, kNoRead);
            say(slow_ ? "the disk is slow" : "the disk is fast");
        } else if (what < 74) {
            for (Ring::Held& h : held_) drop(h);
        } else if (what < 77) {
            while (!ops_.empty()) run_one();
        } else run_one();
        while (ops_.size() > 8) run_one();
    }

    // Holds the tier's record against itself, the card's slots, the frames and the file.
    void check() {
        quiet();
        const auto [slots, frames, spare] = t->snapshot(0);
        // Every slot is in one list or in the room.
        std::vector<int> owners(kSlots, 0);
        for (const uint32_t s : room_) ++owners[s];
        const std::vector<std::vector<uint32_t>> own = lists();
        for (const std::vector<uint32_t>& l : own) {
            hold(std::is_sorted(l.begin(), l.end()), "a layer's list is not ascending");
            for (const uint32_t s : l) ++owners.at(s);
        }
        for (uint32_t s = 0; s < kSlots; ++s) hold(owners[s] == 1, "slot " + std::to_string(s) + " has " + std::to_string(owners[s]) + " owners");
        // A slot whose record names an expert holds its bytes, and no expert has two.
        std::set<std::pair<uint32_t, uint32_t>> seated;
        for (uint32_t s = 0; s < kSlots; ++s) {
            const auto& S = slots[s];
            hold(!S.seated || S.expert != Tier::kNoExpert, "slot " + std::to_string(s) + " is seated and names nothing");
            if (S.expert == Tier::kNoExpert) continue;
            hold(whole(S.layer, S.expert, [&](int i) { return dev_.at(s, i); }), "slot " + std::to_string(s) + " does not hold the bytes of the expert its record names, " + name(S.layer, S.expert));
            if (S.seated) hold(seated.insert({S.layer, S.expert}).second, name(S.layer, S.expert) + " is seated in two slots");
        }
        for (uint32_t l = 0; l < kLayers; ++l)
            for (uint32_t e = 0; e < kExperts; ++e) hold(t->seated(l, e).has_value() == (seated.count({l, e}) != 0), "the layer's record and the slots' differ over whether a slot holds " + name(l, e));
        // With nothing left for the card to run, its lists and maps are the tier's.
        if (ops_.empty()) {
            hold(lists_ == own, "the card's lists are not the tier's");
            for (uint32_t s = 0; s < kSlots; ++s) {
                const auto& S = slots[s];
                const Holder& h = card_[s];
                hold(!S.seated || (h.mapped && h.layer == S.layer && h.expert == S.expert), "the tier finds " + name(S.layer, S.expert) + " in slot " + std::to_string(s) + ", where the card does not");
                hold(!h.mapped || S.seated || h.crossed, "the card finds " + name(h.layer, h.expert) + " in slot " + std::to_string(s) + ", which the tier does not know");
            }
        }
        // Every frame is used or free, once, and pinned as often as a wave the card reads from holds it.
        const Tier::Counts n = t->counts();
        std::vector<int> pins(frames.size(), 0);
        for (const Ring::Held& h : held_)
            for (const uint8_t* p : h.frames) ++pins.at(t->index(p));
        std::set<std::pair<uint32_t, uint32_t>> kept;
        size_t used = 0;
        for (size_t g = 0; g < frames.size(); ++g) {
            const auto& F = frames[g];
            const bool free = std::count(spare.begin(), spare.end(), g) != 0;
            hold(std::count(spare.begin(), spare.end(), g) <= 1 && !(F.used && free), "frame " + std::to_string(g) + " is free twice, or free and used");
            if (!F.used) continue;
            ++used;
            hold(int(F.pins) == pins[g], "frame " + std::to_string(g) + " has " + std::to_string(F.pins) + " pins where the card's waves hold " + std::to_string(pins[g]));
            hold(kept.insert({F.layer, F.expert}).second, name(F.layer, F.expert) + " has two frames");
            hold(F.filling == (F.parts || F.back), "frame " + std::to_string(g) + " is filling with nothing under way, or the other way round");
            const uint8_t* const at = t->holds(F.layer, F.expert);
            hold(at == (F.filling ? nullptr : t->at(g)), "the layer's record names another frame for " + name(F.layer, F.expert));
            if (at) hold(whole(F.layer, F.expert, [&](int i) { return at + shape_[F.layer].at[i]; }), "frame " + std::to_string(g) + " does not hold the bytes of " + name(F.layer, F.expert));
        }
        for (uint32_t l = 0; l < kLayers; ++l)
            for (uint32_t e = 0; e < kExperts; ++e) hold(!t->holds(l, e) || kept.count({l, e}), name(l, e) + " is found in a frame that is not its own");
        hold(n.used == used && n.held == used + spare.size(), "the tier counts " + std::to_string(n.held) + " frames held and " + std::to_string(n.used) + " used where it has " + std::to_string(used + spare.size()) + " and " + std::to_string(used));
        hold(n.filled <= n.held, "more frames have their bytes than the tier holds");
        hold(n.hits + n.fills + n.passed + n.met_filling + joined_ == pulls_, "of " + std::to_string(pulls_) + " pulls " + std::to_string(n.hits) + " were hits, " + std::to_string(n.fills) + " fills, " + std::to_string(n.passed) + " passed, " + std::to_string(n.met_filling) + " met a fill and " + std::to_string(joined_) + " joined a read");
    }

    // Ends every pass, gives everything back and holds that nothing is left held, lent or counted open.
    void finish() {
        disk(false, kNoRead);
        while (!passes_.empty()) cancel(passes_.size() - 1);
        take_back();
        while (!ops_.empty()) run_one(false);
        for (Ring::Held& h : held_) drop(h);
        check();
        const Tier::Counts n = t->counts();
        hold(!n.flights && !n.streaming, "passes that ended are still in flight, or their reads");
        hold(n.lent + n.room_slots == n.returned, std::to_string(n.lent + n.room_slots) + " slots were lent and " + std::to_string(n.returned) + " returned");
        const auto [slots, frames, spare] = t->snapshot(0);
        for (const auto& F : frames) hold(!F.used || (!F.pins && !F.filling && !F.kept), "a frame is still held once every pass has ended");
        got_.backs += n.kept, got_.lost += n.lost, got_.joined += joined_;
    }

    const backend::ExpertSlots none_;

public:
    Twin(const Fixture& whole, uint64_t seed, Reached& got) : f(whole), rng_(seed), got_(got), frames_(6 + seed % 5 * 6), pins_(seed % 4 != 0) {
        auto file = std::make_shared<format::FileReader>(f.path.u8string());
        file->fault = [this](uint64_t offset, size_t bytes) -> unsigned long {
            std::unique_lock<std::mutex> lock(disk_);
            ++waiting_;
            turn_.wait(lock, [this] { return !slow_; });
            --waiting_;
            for (int i = 0; bad_ != kNoRead && i < 3; ++i)
                if (const uint64_t at = f.at(int(bad_ >> 32), i) + (bad_ & 0xffff) * kStride[i]; offset < at + kStride[i] && at < offset + bytes) return 5;
            return 0;
        };
        f.file = file;
        for (int i = 0; i < 3; ++i) ring_[i].resize(2 * kSlots * kStride[i]);
        // The second layer's file lays its stacks at another phase, so its frames start elsewhere.
        const size_t any = backend::ExpertShape::kAny;
        shape_ = {backend::ExpertShape(kStride), backend::ExpertShape(kStride, {}, {64, any, any}), backend::ExpertShape(kStride)};
        const size_t frame = Tier::whole_pages(shape_[1].end);
        // A shrink takes up to the reserve at a time.
        const auto room = [this, frame]() -> std::optional<size_t> {
            const Tier* const tier = live_;
            const size_t taken = others_ + (tier ? tier->counts().filled : 0), all = frames_ + 3;
            return (all - std::min(all, taken)) * frame;
        };
        t = std::make_unique<Tier>(shape_[1].end, size_t(kLayers) * kExperts, 3 * frame, room, through_file());
        live_ = t.get();
        dev_.slots.resize(kSlots * TwinDevice::kBytes);
        for (uint32_t l = 0; l < kLayers; ++l) {
            t->add_layer(kExperts, 3, shape_[l], {0, 1, 2}, {}, 0, {l, l + 3, l + 6});
            const format::FileReader* files[backend::ExpertShape::kMost]{};
            uint64_t at[backend::ExpertShape::kMost]{};
            for (int i = 0; i < 3; ++i) files[i] = f.file.get(), at[i] = f.at(int(l), i);
            t->source(l, files, at);
            for (uint32_t e = 0; e < 3; ++e) {
                card_[l + 3 * e] = {l, e, true, false};
                for (int i = 0; i < 3; ++i) std::memcpy(dev_.at(l + 3 * e, i), f.bytes.data() + f.at(int(l), i) + e * kStride[i], kStride[i]);
            }
        }
        lists_ = lists();
    }
    ~Twin() { disk(false, kNoRead); }
    // Runs `steps` steps, the record held after each; a breach is told with its step and the steps before it.
    void run(size_t steps) {
        size_t at = 0;
        try {
            check();
            for (; at < steps; ++at) step(), check();
            finish();
        } catch (const std::exception& e) {
            std::string last = trace_.str();
            if (last.size() > 3000) last = last.substr(last.find('\n', last.size() - 3000) + 1);
            throw std::runtime_error("at step " + std::to_string(at) + ": " + e.what() + "\nThe last steps:\n" + last);
        }
        ++checks;
    }
};

// Runs a sequence of `steps` steps for each seed; `every`: together they must reach every case.
void random_sequences(const std::filesystem::path& dir, const std::vector<uint64_t>& seeds, size_t steps, bool every) {
    const Fixture f = make_file(dir, "random.bin", int(Twin::kLayers));
    Reached got;
    for (const uint64_t seed : seeds) {
        try {
            Twin(f, seed, got).run(steps);
        } catch (const std::exception& e) {
            throw std::runtime_error("random sequence of seed " + std::to_string(seed) + " " + e.what() + "Run it again with: llmx-expert-tier-test DIRECTORY random " + std::to_string(seed) + " 1 " + std::to_string(steps));
        }
    }
    const std::pair<const char*, uint64_t> cases[] = {{"waves", got.waves}, {"waves begun beside another", got.twos}, {"pulls into slots moved since their wave was recorded", got.crossed}, {"pulls into slots given to rows since", got.wiped}, {"moves of a close", got.moved}, {"pulls that read a frame in place", got.in_frame},
        {"copies back kept", got.backs}, {"copies back lost", got.lost}, {"joined reads", got.joined}, {"passes cancelled over their reads", got.cancelled}, {"faults", got.faults}, {"lends undone", got.undone}, {"returns restored", got.restored}, {"rooms", got.rooms}, {"passes ended with slots out", got.orphans}, {"budgets", got.shrunk}};
    std::cout << "expert tier: " << seeds.size() << " random sequences of " << steps << " steps:";
    for (const auto& [what, n] : cases) std::cout << " " << n << " " << what << ";";
    std::cout << "\n";
    for (const auto& [what, n] : cases) require(!every || n, std::string("the random sequences reached no case of: ") + what);
}
// The seeds a build runs: the first ones, and those that found a fault.
std::vector<uint64_t> kept_seeds() {
    std::vector<uint64_t> seeds(60);
    std::iota(seeds.begin(), seeds.end(), uint64_t(1));
    seeds.insert(seeds.end(), {364, 581});
    return seeds;
}

}  // namespace

// A forecast from a step's router input reads the next layer's named experts into frames beside the pass, leaving one a card holds, and the pull that then picks one reads no file bytes; a second source's experts join.
void forecast_reads_ahead(const Fixture& f) {
    struct Names final : backend::ExpertPredictor {
        void forecast(uint32_t, uint32_t to, const float*, size_t, size_t, size_t, float* p, size_t) override {
            if (to == 1) p[12] = 1.0f;
        }
    };
    format::ReadQueue q;
    Tier tier(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(8 * frame()); }, q);
    tier.add_layer(kExperts, 2, kStride, {}, {});
    tier.add_layer(kExperts, 2, kStride, {5}, {});
    Reader r(f, &tier);
    const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    tier.source(1, file, at);
    require(tier.wants_router(1), "a layer without a router did not ask for one");
    std::vector<float> router(kExperts * 4, 0.0f);
    router[3 * 4 + 0] = 1.0f, router[5 * 4 + 1] = 1.0f, router[7 * 4 + 2] = 0.5f, router[9 * 4 + 3] = 0.25f;
    tier.router(1, router, 4, {});
    const float h[4] = {4, 3, 2, 1};
    const auto follow = tier.begin_pass(1, false);
    // Before any forecast is measured router-ahead's experts are named at a half; each step of the layer whose router picks them raises the measured share until all are read.
    tier.plan(0, h, 1, 4, 4, 1);
    tier.settle();
    require(tier.counts().ahead_reads >= 1 && tier.counts().picked[0] == 0, "an unmeasured forecast read nothing ahead");
    for (int i = 0; i < 8; ++i) tier.plan(0, h, 1, 4, 4, 1), tier.plan(1, h, 1, 4, 4, 1);
    tier.settle();
    Tier::Counts c = tier.counts();
    require(c.picked[0] > 0.5f && c.forecasts == 17 && c.told >= 4 && c.ahead_reads == 3, "router-ahead did not name the router's first experts or read those off the cards");
    require(tier.holds(1, 3) && tier.holds(1, 7) && tier.holds(1, 9) && !tier.holds(1, 5) && !tier.holds(0, 3), "the reads ahead are not the forecast's experts of the next layer");
    require(r.copy(Wave{{1, 3}}, 1, true, 1) == 1 && r.holds(0, 3, 0), "a pull of an expert read ahead read the file again");
    c = tier.counts();
    require(c.ahead_used == 1 && c.misses == 1 && c.foretold == 1 && c.fills == 0, "the pull of a forecast expert was not counted as one");
    tier.predictor(std::make_unique<Names>());
    tier.plan(0, h, 1, 4, 4, 1);
    tier.settle();
    require(tier.holds(1, 12) && tier.counts().ahead_reads == 4, "a second forecast source's expert was not read ahead");
    // The pass's own call: the planner thread waits for the rows and plans, and the pass returns at once.
    bool waited = false;
    tier.ahead([&] { waited = true; }, 1, 0, h, 1, 4, 4);
    tier.settle();
    require(waited && tier.counts().forecasts == 19, "the planner did not wait for a step's rows and forecast from them");
}

// A step of 8 picks over 3 slots runs in waves, and its forecast of the next token names the same 8, so both want the 5 free frames.
// Whether the forecast comes before its two waves or while the first or the second reads, 5 experts are held and a pull reads its expert only where no frame holds it.
void step_and_its_forecast_share_frames(const Fixture& f) {
    for (int during = 0; during < 3; ++during) {
        format::ReadQueue q;
        Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(5 * frame()); }, q);
        tier.add_layer(kExperts, 3, kStride, {0, 1, 2}, {});
        Reader r(f, &tier);
        const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
        const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
        tier.source(0, file, at);
        std::vector<float> router(kExperts, 0.0f);
        for (size_t e = 0; e < 8; ++e) router[e] = float(8 - e);
        tier.router(0, router, 1, {});
        const float h = 1;
        const auto follow = tier.begin_pass(1, false);
        const Wave waves[2] = {Wave{{0, 3}, {1, 4}, {2, 5}}, Wave{{0, 6}, {1, 7}}};
        // The device reads the frames in place, so none a wave uses is let go before the step ends.
        Tier::Use u[2][3];
        for (int w = 0; w < 3; ++w) {
            if (w) tier.take(0, waves[w - 1].pairs.data(), waves[w - 1].n(), u[w - 1], {1, true});
            if (w == during) tier.plan(0, &h, 1, 1, 8, 1), tier.settle();
        }
        for (int w = 0; w < 2; ++w) tier.done(u[w], waves[w].n(), true);
        const Tier::Counts c = tier.counts();
        const std::string when = " with the forecast " + (during ? "during wave " + std::to_string(during) : "before the waves");
        require(c.fills == uint64_t(during == 0 ? 0 : during == 1 ? 3 : 5), "the waves did not take the frames that were free" + when);
        require(c.used == 5 && c.hits + c.fills + c.passed == 5, "five frames did not hold five experts, or a pull was counted twice" + when);
        // Only a forecast during the first wave reads more than the 5 pulled: 2 experts that just left their slots, into the frames the second wave then lacks.
        require(c.ahead_reads + c.fills + c.passed == uint64_t(during == 1 ? 7 : 5), "an expert was read while a frame or a slot held it" + when);
    }
}

// A long step is forecast from kAheadRows of its rows, spread from its first to its last: an expert more of them name is the surer, no share is measured and no next token forecast, and frames of the layers ahead stay.
void some_rows_forecast_a_step(const Fixture& f) {
    require(Tier::spread(3) == std::vector<uint32_t>({0, 1, 2}) && Tier::spread(Tier::kAheadRows).back() == Tier::kAheadRows - 1, "a short step was not read whole");
    const std::vector<uint32_t> at = Tier::spread(744);
    require(at.size() == Tier::kAheadRows && at.front() == 0 && at.back() == 743 && std::adjacent_find(at.begin(), at.end(), [](uint32_t a, uint32_t b) { return b < a + 49 || b > a + 50; }) == at.end(), "a long step's rows were not spread evenly");
    // With one frame to spare only the expert most of the rows name is read.
    for (const size_t spare : {size_t(2), size_t(1)}) {
        format::ReadQueue q;
        Tier tier(kStride[0] + kStride[1] + kStride[2], 3 * kExperts, 0, [spare] { return std::optional<size_t>((2 + spare) * frame()); }, q);
        for (int l = 0; l < 3; ++l) tier.add_layer(kExperts, 2, kStride, {}, {});
        Reader r(f, &tier);
        const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
        const uint64_t from[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
        tier.source(1, file, from), tier.source(2, file, from);
        std::vector<float> router(kExperts * 2, 0.0f);
        router[5 * 2] = 1.0f, router[3 * 2 + 1] = 1.0f;
        tier.router(0, router, 2, {}), tier.router(1, router, 2, {});
        warm_from(f, tier, 2, 7), warm_from(f, tier, 2, 8);
        const auto pass = tier.begin_pass(1, true);
        // Three of the rows read name expert 5 and one names 3.
        const float h[8] = {0, 1, 1, 0, 1, 0, 1, 0};
        tier.plan(0, h, 4, 2, 1, 1, 400);
        tier.settle();
        Tier::Counts c = tier.counts();
        require(tier.holds(1, 5) && !tier.holds(1, 3) == (spare == 1) && c.ahead_reads == spare && c.ahead_full == 2 - spare && tier.holds(2, 7) && tier.holds(2, 8), "a long step's named experts were not read ahead, or took the frames of a layer the pass comes to");
        require(c.told == 2, "a long step's rows forecast a next token");
        tier.plan(1, h, 4, 2, 1, 1, 400);
        tier.settle();
        require(tier.counts().picked[0] == 0 && tier.holds(1, 5), "some of a step's rows measured a share, or dropped a read its other rows may pull");
    }
}

// The share of a long step's names is learned by how many of the rows read name an expert, from the picks the layer's device counts once the pass is past the layer; a held pass's next step adds its names to the last one's.
void rows_naming_an_expert_weigh(const Fixture& f) {
    const float h[8] = {0, 1, 1, 0, 1, 0, 1, 0}, first[8] = {1, 0, 1, 0, 1, 0, 1, 0}, second[8] = {0, 1, 0, 1, 0, 1, 0, 1};
    std::vector<float> router(kExperts * 2, 0.0f);
    router[5 * 2] = 1.0f, router[3 * 2 + 1] = 1.0f;
    std::vector<uint32_t> picks(backend::ExpertSlots::turn_words(kExperts), 0);
    const auto run = [&](size_t frames, auto&& body) {
        format::ReadQueue q;
        Tier tier(kStride[0] + kStride[1] + kStride[2], 3 * kExperts, 0, [frames] { return std::optional<size_t>(frames * frame()); }, q);
        for (int l = 0; l < 3; ++l) tier.add_layer(kExperts, 2, kStride, {}, {});
        Reader r(f, &tier);
        const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
        const uint64_t from[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
        tier.source(1, file, from);
        tier.router(0, router, 2, {}), tier.router(1, router, 2, {});
        tier.heard_from(1, picks.data());
        body(tier);
    };
    // Three rows name expert 5, which every step picks, and one names 3, which none does; an end net's answer to each prompt expects both.
    run(3, [&](Tier& tier) {
        for (uint64_t pass = 1; pass <= 60; ++pass) {
            const auto held = tier.begin_pass(pass, true);
            tier.plan(0, h, 4, 2, 1, pass, 400);
            tier.settle();
            count_picks(picks[5], 7);
            for (const uint32_t e : {3u, 5u}) count_picks(picks[backend::ExpertSlots::answers_at(kExperts) + e], 11);
            tier.come(pass, 1), tier.come(pass, 2);
        }
        const Tier::Counts c = tier.counts();
        require(c.by_rows[2].named > 50 && c.by_rows[2].picked > 0.99 * c.by_rows[2].named && c.by_rows[0].named > 50 && c.by_rows[0].picked == 0, "the names of a long step were not measured by how many of its rows named them");
        require(std::abs(c.some_picked[0] - 0.5f) < 0.05f && c.picked[0] == 0, "a long step's names joined the share of whole steps, or not their own");
    });
    run(1, [&](Tier& tier) {
        const auto held = tier.begin_pass(1, true);
        tier.plan(0, first, 4, 2, 1, 1, 400, true);
        tier.settle();
        tier.plan(0, second, 4, 2, 1, 1, 400);
        tier.settle();
        require(tier.holds(1, 5) && !tier.holds(1, 3) && tier.counts().ahead_full == 1, "a pass's second step at a layer ended the names of its first");
    });
    // The first of two steps at the next layer, and a last step of few rows, leave the reads the other steps named; the last step at the nearer layer ends those that none there named again.
    for (const size_t rows : {size_t(4), size_t(1)})
        for (int steps = 1; steps <= 4; ++steps) {
            format::ReadQueue q(1, 1, format::ReadQueue::kPiece, true, 3);
            Tier tier(kStride[0] + kStride[1] + kStride[2], 3 * kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, q);
            for (int l = 0; l < 3; ++l) tier.add_layer(kExperts, 2, kStride, {}, {});
            Reader r(f, &tier);
            const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
            const uint64_t from[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
            tier.source(2, file, from);
            tier.router(0, router, 2, {}), tier.router(1, router, 2, {}), tier.router(2, router, 2, {});
            // The queue's three read-ahead threads are each held in a read's end, so what a step names stays queued until all have planned.
            std::promise<void> go;
            std::vector<uint8_t> one(3 * 64);
            const std::shared_future<void> gone = go.get_future().share();
            std::vector<format::ReadQueue::Id> held_reads;
            for (size_t i = 0; i < 3; ++i) held_reads.push_back(q.submit(format::ReadQueue::Class::forecast, r.file, 64 * i, one.data() + 64 * i, 64, [gone](bool) { gone.wait(); }));
            const auto held = tier.begin_pass(1, true);
            tier.plan(0, first, 4, 2, 1, 1, 400, true);
            if (steps > 1) tier.plan(0, second, rows, 2, 1, 1, rows == 4 ? 400 : 0);
            if (steps > 2) tier.plan(1, first, 4, 2, 1, 1, 400, true);
            if (steps > 3) tier.plan(1, first, 4, 2, 1, 1, 400);
            go.set_value();
            for (const format::ReadQueue::Id id : held_reads) q.wait(id);
            tier.settle();
            require(tier.holds(2, 5) && (tier.holds(2, 3) != nullptr) == (steps == 2 || steps == 3), "after " + std::to_string(steps) + " steps of a held pass, its last one at a layer of " + std::to_string(rows) + " rows, the reads its steps named were not the ones there");
        }
}

// A read ahead answers to its probability alone: names that no pull used do not hold back the next likely one, and a router's own share falls until its names are refused.
void reads_ahead_by_probability(const Fixture& f) {
    struct Next final : backend::ExpertPredictor {
        uint32_t e = 0;
        void forecast(uint32_t, uint32_t to, const float*, size_t, size_t, size_t, float* p, size_t) override {
            if (to == 1 && e < kExperts) p[e] = 1.0f;
        }
    };
    format::ReadQueue q;
    Tier tier(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(16 * frame()); }, q);
    tier.add_layer(kExperts, 2, kStride, {}, {});
    tier.add_layer(kExperts, 2, kStride, {}, {});
    Reader r(f, &tier);
    const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    tier.source(1, file, at);
    auto next = std::make_unique<Next>();
    Next* const names = next.get();
    tier.predictor(std::move(next));
    const float h[4] = {4, 3, 2, 1};
    tier.begin_pass(1, false);
    for (uint32_t e = 0; e < 10; ++e) {
        names->e = e;
        tier.tick(2 * Tier::kPick);
        tier.plan(0, h, 1, 4, 1, 1);
        tier.settle();
    }
    require(tier.counts().ahead_reads == 10 && tier.holds(1, 9), "a certain name was not read ahead for the use of those before it");
    // Layer 0's rows name expert 11 of layer 1 by its router, whose own rows pick expert 10, so the share measured for the router's names falls.
    names->e = kExperts;
    std::vector<float> router(kExperts * 4, 0.0f);
    router[11 * 4 + 0] = 1.0f, router[10 * 4 + 3] = 1.0f;
    tier.router(1, router, 4, {});
    const float own[4] = {1, 2, 3, 4};
    for (int i = 0; i < 40; ++i) tier.tick(2 * Tier::kPick), tier.plan(0, h, 1, 4, 1, 1), tier.plan(1, own, 1, 4, 1, 1), tier.settle();
    const Tier::Counts before = tier.counts();
    require(before.picked[0] < 0.1f, "the share of names that no step picks did not fall");
    // With a pull in every piece's time such a share saves nothing.
    q.expect_pulls(1.0);
    tier.tick(2 * Tier::kPick), tier.plan(0, h, 1, 4, 1, 1), tier.settle();
    require(tier.counts().ahead_reads == before.ahead_reads, "a name of a source whose names are not picked was read ahead");
}

// Of two layers named one layer ahead one picks its names always and the other, named three times as often, never: each layer's chance is its own, so the first's names are read where only a chance above a half saves time.
void chance_follows_layer(const Fixture& f) {
    format::ReadQueue q;
    Tier tier(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(8 * frame()); }, q);
    for (int l = 0; l < 4; ++l) tier.add_layer(kExperts, 2, kStride, {}, {});
    Reader r(f, &tier);
    const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    tier.source(1, file, at), tier.source(3, file, at);
    std::vector<float> wrong(kExperts * 4, 0.0f), right(kExperts * 4, 0.0f);
    wrong[11 * 4 + 0] = 1.0f, wrong[10 * 4 + 3] = 1.0f, wrong[5 * 4 + 2] = 1.0f;
    right[11 * 4 + 0] = 1.0f, right[5 * 4 + 2] = 1.0f;
    tier.router(1, wrong, 4, {}), tier.router(3, right, 4, {});
    const float h[4] = {8, 0, 0, 0}, own[4] = {0, 0, 0, 8}, later[4] = {0, 0, 8, 0};
    const auto follow = tier.begin_pass(1, false);
    for (int i = 0; i < 40; ++i) {
        tier.tick(4 * Tier::kPick);
        for (int j = 0; j < 3; ++j) tier.plan(0, h, 1, 4, 1, 1), tier.plan(1, own, 1, 4, 1, 1);
        tier.plan(2, h, 1, 4, 1, 1), tier.plan(3, h, 1, 4, 1, 1), tier.settle();
    }
    // With a pull in every piece's time a read has to be likelier than not.
    q.expect_pulls(1.0);
    tier.plan(2, later, 1, 4, 1, 1), tier.settle();
    require(tier.holds(3, 5), "a layer that picks its names had the chance of one that does not");
    tier.plan(0, later, 1, 4, 1, 1), tier.settle();
    require(!tier.holds(1, 5), "a layer that never picks its names had the chance of one that does");
}

// Of a forecast's names the first of a row is picked and the second never, so the first's chance rises and the second's falls: where one frame may be taken, a later forecast's first name gets it, though its second has the lower number.
void chance_follows_place(const Fixture& f) {
    Tier tier(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(3 * frame()); }, reads());
    // A frame for each of the two experts the layer picks at every step, and one more.
    tier.add_layer(kExperts, 2, kStride, {}, {});
    tier.add_layer(kExperts, 2, kStride, {}, {});
    Reader r(f, &tier);
    const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    tier.source(1, file, at);
    std::vector<float> router(kExperts * 4, 0.0f);
    router[11 * 4 + 0] = 1.0f, router[10 * 4 + 0] = 0.5f;  // the forecast's names, 11 before 10
    router[11 * 4 + 1] = 1.0f, router[12 * 4 + 1] = 0.5f;  // the layer's own picks
    router[5 * 4 + 2] = 1.0f, router[4 * 4 + 2] = 0.5f;    // the later forecast's names, 5 before 4
    tier.router(1, router, 4, {});
    const float h[4] = {8, 0, 0, 0}, own[4] = {0, 8, 0, 0}, later[4] = {0, 0, 8, 0};
    const auto follow = tier.begin_pass(1, false);
    for (int i = 0; i < 80; ++i) tier.tick(2 * Tier::kPick), tier.plan(0, h, 1, 4, 2, 1), tier.plan(1, own, 1, 4, 2, 1), tier.settle();
    require(std::abs(tier.counts().picked[0] - 0.5f) < 0.05f, "half the names were picked, but their distance's share is " + std::to_string(tier.counts().picked[0]));
    tier.tick(2 * Tier::kPick), tier.plan(0, later, 1, 4, 2, 1), tier.settle();
    require(tier.holds(1, 5) && !tier.holds(1, 4), "a forecast's names were not read by the share of their places");
}

// Layers may hold different counts of experts, so no source hands on the places of another layer's forecast: a build with an address check fails where one does.
void places_fit_their_layer() {
    constexpr size_t wide = 8 * kExperts;
    Tier tier(kStride[0] + kStride[1] + kStride[2], wide + kExperts, 0, [] { return std::optional<size_t>(16 * frame()); }, reads());
    tier.add_layer(wide, 2, kStride, {}, {});
    tier.add_layer(kExperts, 2, kStride, {}, {});
    std::vector<float> router(kExperts * 4, 0.0f);
    router[3 * 4 + 0] = 1.0f;
    tier.router(1, router, 4, {});
    const float h[4] = {8, 0, 0, 0};
    const auto pass = tier.begin_pass(1, false);
    for (uint32_t layer = 0; layer < 2; ++layer) tier.tick(Tier::kPick), tier.plan(layer, h, 1, 4, 1, 1), tier.settle();
    require(tier.counts().forecasts == 2, "a step of a layer with another count of experts was not forecast");
}

// A decode pull that finds every frame taken by reads ahead not yet started cancels the least needed one below its need, so its next pull has the frame.
void higher_need_cancels_read_ahead(const Fixture& f) {
    format::ReadQueue q(1, 1, format::ReadQueue::kPiece, true, 3);
    Tier tier(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(frame()); }, q);
    tier.add_layer(kExperts, 0, kStride, {}, {});
    tier.add_layer(kExperts, 2, kStride, {}, {});
    Reader r(f, &tier);
    const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    tier.source(0, file, at), tier.source(1, file, at);
    std::vector<float> router(kExperts * 4, 0.0f);
    router[3 * 4 + 0] = 1.0f;
    tier.router(1, router, 4, {});
    const float h[4] = {4, 3, 2, 1};
    // The queue's three read-ahead threads are each held in a read's end, so the read ahead stays queued.
    std::promise<void> go;
    std::vector<uint8_t> one(3 * 64);
    const std::shared_future<void> gone = go.get_future().share();
    format::ReadQueue::Id held[3];
    for (size_t i = 0; i < 3; ++i) held[i] = q.submit(format::ReadQueue::Class::forecast, r.file, 64 * i, one.data() + 64 * i, 64, [gone](bool) { gone.wait(); });
    tier.begin_pass(1, false);
    tier.plan(0, h, 1, 4, 1, 1);
    require(tier.counts().ahead_reads == 1 && tier.counts().used == 1, "the forecast's expert was not queued to be read ahead into the tier's one frame");
    Tier::Use u[1];
    const Wave in2{{0, 2}};
    tier.take(0, in2.pairs.data(), 1, u);
    require(!u[0].frame, "a pull was given a frame a read ahead holds");
    tier.done(u, 1, true);
    require(q.counts().dropped == kStride[0] + kStride[1] + kStride[2] && tier.counts().used == 0, "a read ahead below the pull's need was not cancelled, or kept its frame");
    tier.take(0, in2.pairs.data(), 1, u);
    require(u[0].frame && u[0].fill, "the pull after a cancelled read ahead did not get its frame");
    tier.done(u, 1, false);
    go.set_value();
    for (const format::ReadQueue::Id id : held) q.wait(id);
}

// A read ahead goes by what it saves: one of a small chance is read while no pull waits for the disk, and not once pulls come in every piece's time; a likely one is read all the same, and one queued is dropped where that came later.
void reads_ahead_by_saving(const Fixture& f) {
    format::ReadQueue q(format::ReadQueue::kDemand, format::ReadQueue::kPrompt, format::ReadQueue::kPiece, true, 1);
    Tier tier(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(16 * frame()); }, q);
    for (int l = 0; l < 3; ++l) tier.add_layer(kExperts, 2, kStride, {}, {});
    Reader r(f, &tier);
    const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    tier.source(2, file, at);
    tier.begin_pass(1, false);
    const auto name = [&](uint32_t e, float p) {
        std::vector<float> all(kExperts, 0.0f);
        all[e] = p;
        tier.foresee(2, {1}, {{0, all}});
    };
    name(3, 0.1f);
    tier.settle();
    require(tier.counts().ahead_reads == 1 && tier.holds(2, 3), "a read ahead that holds up no pull was refused for its small chance");
    std::promise<void> go;
    const std::shared_future<void> gone = go.get_future().share();
    std::vector<uint8_t> one(64);
    const format::ReadQueue::Id held = q.submit(format::ReadQueue::Class::forecast, r.file, 0, one.data(), 64, [gone](bool) { gone.wait(); });
    name(4, 0.3f);
    require(tier.counts().ahead_reads == 2, "a read ahead was not queued");
    q.expect_pulls(1.0);
    tier.come(1, 0);
    require(tier.counts().ahead_cut == 1 && !tier.holds(2, 4), "a queued read ahead that would no longer save time kept its frame");
    name(5, 0.3f);
    require(tier.counts().ahead_reads == 2 && tier.counts().ahead_vain == 1, "a read ahead was begun against the pulls it would hold up");
    go.set_value();
    q.wait(held);
    name(6, 0.9f);
    tier.settle();
    require(tier.counts().ahead_reads == 3 && tier.holds(2, 6), "a likely read ahead was refused");
}
// Whether the tier's registrar, `dev`, has registered the frame of `layer`'s expert `e`, which a guess for it asks for where the load's sweep has passed it.
bool registered(Tier& tier, backend::Backend& dev, uint32_t layer, uint32_t e) {
    if (!place(tier, dev)) return false;
    asked(tier);
    const uint8_t* const at = tier.holds(layer, e);
    if (at && tier.pinned(at) != Tier::Pinned::yes) {
        tier.begin_pass(~uint64_t(0), false);
        (void)tier.guess(layer, e, ~uint64_t(0), 1), asked(tier);
        tier.end_pass(~uint64_t(0));
    }
    return at && tier.pinned(at) == Tier::Pinned::yes;
}

// A guess holds a frame only where it is ready and pinned and its expert is off the card, and moves no slot, need or count of a pull.
// While it is held no demand, held pass or shrink takes the frame, and it goes at the hold's end, however the guess ends.
void guess_holds_ready_frame(const Fixture& f) {
    PinDevice dev;
    std::optional<size_t> room = (100 + 4) * frame();
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 100 * frame(), [&] { return room; }, reads());
    tier.add_layer(kExperts, 2, kStride, {5}, {});
    Reader r(f, &tier);
    Ring::Source s{};
    for (int i = 0; i < 3; ++i) s.file[i] = &r.file, s.file_at[i] = f.at(0, i);
    s.shape = kStride, s.tier = &tier, s.one_row = true, s.counts = &r.counts;
    tier.source(0, s.file, s.file_at);
    uint8_t* const to[3] = {r.ring[0].data(), r.ring[1].data(), r.ring[2].data()};
    const auto pull = [&](uint32_t slot, uint32_t e, uint64_t pass = 0) {
        Wave w{{slot, e}};
        Ring::Source q = s;
        q.pass = pass, q.one_row = !pass;
        tier.tick(Tier::kPick);
        copy_wave(q, w.pairs.data(), 1, to, 0, r.pool, r.held, r.paths);
        r.held.release();
        asked(tier);
    };
    warm_from(f, tier, 0, 3);
    tier.begin_pass(1, false);
    require(!tier.guess(0, 3, 1, 1) && tier.counts().guess_unpinned == 1, "a guess held a frame no device has pinned");
    require(!tier.guess(0, 9, 1, 1) && !tier.guess(0, 5, 1, 1) && tier.counts().guess_absent == 1 && tier.counts().guess_resident == 1, "a guess held an expert without a frame, or one on the card");
    s.place = place(tier, dev);
    require(s.place && registered(tier, dev, 0, 3), "a frame was not registered");
    pull(0, 3), pull(0, 4), pull(1, 6);
    const Tier::Counts before = tier.counts();
    require(tier.holds(0, 4) && !tier.guess(0, 4, 1, 1), "an expert the wave put in a slot was guessed");
    pull(0, 7);
    // Expert 4 has left its slot and keeps its frame.
    const uint32_t kept = 4;
    const Tier::Counts was = tier.counts();
    Tier::Guess g = tier.guess(0, kept, 1, 2);
    require(g && g.expert() == kept && g.layer() == 0 && g.pass() == 1 && g.rank() == 2 && is_expert(f, g.frame(), kept), "a ready pinned frame was not held, or it holds other bytes");
    const Tier::Counts now = tier.counts();
    require(now.guesses == before.guesses + 1 && now.hits == was.hits && now.misses == was.misses && now.fills == was.fills && now.ahead_used == was.ahead_used && now.evicted == was.evicted, "a guess counted as a pull");
    for (uint32_t e = 8; e < 16; ++e) pull(e & 1, e), pull(e & 1, e, 77);
    tier.end_holds(77);
    room = 0;
    tier.refresh(true);
    require(tier.holds(0, kept) == g.frame() && is_expert(f, g.frame(), kept) && drained(tier).held == 1, "a held frame was given away or shrunk");
    Tier::Guess moved = std::move(g);
    require(!g && moved, "a moved guess held its frame twice");
    // A copy that failed and may still run keeps the frame's pin and bytes past the guess and a shrink (Backend::Piece::hold).
    std::shared_ptr<void> hold = moved.hold();
    const uint8_t* const read = moved.frame();
    drained(tier);
    const int dropped = dev.pins.dropped;
    moved = {};
    tier.refresh(true);
    require(!tier.holds(0, kept) && drained(tier).held == 0 && dev.pins.dropped == dropped && is_expert(f, read, kept), "a frame a failed copy may read was unpinned or its memory given back");
    hold.reset();
    require(dev.pins.dropped == dropped + 1 && dev.pins.whole, "a guess that ended kept its frame");
    // A guess is for one pass's step of its layer: that pass's coming there makes a held one late, and no later one is held for it.
    room = (100 + 4) * frame();
    tier.refresh(true);
    warm_from(f, tier, 0, 11);
    require(registered(tier, dev, 0, 11), "a frame was not pinned");
    tier.begin_pass(2, false);
    const Tier::Guess next = tier.guess(0, 11, 2, 1);
    tier.come(1, 0);
    require(next && !next.late() && !tier.guess(0, 11, 1, 1) && tier.counts().guess_late == 1, "a guess was held for a pass that has come to the layer, or another pass's was late");
    tier.come(2, 0);
    require(next.late(), "a guess outlived the first wave of its step");
    tier.begin_pass(3, false);
    const Tier::Guess last = tier.guess(0, 11, 3, 1);
    tier.end_pass(3);
    require(last && last.late(), "a guess outlived its pass");
}

// A router's copy is in BF16 only where that holds every weight, and a product's bits are those of the weights widened, an odd length and signed zeros too.
void router_copy_keeps_bits() {
    const size_t nin = 77, nout = 9;
    std::vector<float> w(nout * nin), h(nin);
    for (size_t i = 0; i < w.size(); ++i) w[i] = bf16_to_f32(uint16_t((i * 40503u) & 0xbfffu));
    w[5] = -0.0f, w[6] = bf16_to_f32(1);
    for (size_t i = 0; i < nin; ++i) h[i] = std::sin(float(i) * 1.7f) * 3.1f;
    const Tier::Router half(w);
    // The sum over the F32 weights in the product's order: its lanes, their tail, then the lanes together.
    const auto sum = [&](const std::vector<float>& a, size_t e) {
        float acc[16] = {}, v[8];
        for (size_t i = 0; i < nin / 16 * 16; ++i) acc[i % 16] = std::fma(a[e * nin + i], h[i], acc[i % 16]);
        for (size_t j = 0; j < 8; ++j) v[j] = acc[j] + acc[j + 8];
        float s = (v[0] + v[4]) + (v[1] + v[5]) + (v[2] + v[6]) + (v[3] + v[7]);
        for (size_t i = nin / 16 * 16; i < nin; ++i) s += a[e * nin + i] * h[i];
        return s;
    };
    const auto equal = [&](const Tier::Router& r, const std::vector<float>& a) {
        std::vector<float> got(nout);
        r.products(h.data(), nin, got.data());
        for (size_t e = 0; e < nout; ++e) {
            const float want = sum(a, e);
            if (std::memcmp(&got[e], &want, sizeof want)) return false;
        }
        return r.size() == a.size();
    };
    require(half.halved() && equal(half, w), "a router of BF16 weights was not kept in BF16, or its products changed");
    w[40] = std::nextafter(w[40], 9.0f);
    const Tier::Router full(w);
    require(!full.halved() && equal(full, w), "a router with one weight past BF16 was rounded");
}

// The planner guesses the next layer's best expert off the card in as many of the forecast's first as the layer's Rank allows, ranked as the layer's own router ranks: the rows times the layers' norm weights' ratio, its score and its bias.
void guess_follows_router(const Fixture& f) {
    PinDevice dev;
    std::optional<size_t> room = (100 + 64) * frame();
    Tier tier(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 100 * frame(), [&] { return room; }, reads());
    tier.add_layer(kExperts, 2, kStride, {}, {});
    tier.add_layer(kExperts, 2, kStride, {5}, {});
    Reader r(f, &tier);
    const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    tier.source(1, file, at);
    for (uint32_t e = 0; e < kExperts; ++e) warm_from(f, tier, 1, e);
    require(registered(tier, dev, 1, 0), "a frame was not registered");
    // Without norms the first input leads and picks expert 1; the ratio turns the second input up, where 5 leads, then 2 by its bias, then 4.
    std::vector<float> gate(kExperts * 2, 0.0f), bias(kExperts, 0.0f);
    gate[2 * 1] = 9, gate[2 * 5 + 1] = 3, gate[2 * 4 + 1] = 2, gate[2 * 2 + 1] = 1.9f, bias[2] = 1;
    const auto half = [](float x) { return x / 2; };
    tier.router(0, std::vector<float>(kExperts * 2, 0.0f), 2, {{2, 0.5f}, {}, half});
    tier.router(1, gate, 2, {{0.2f, 2}, bias, half, 2});
    std::vector<uint32_t> got;
    const auto follow = tier.begin_pass(1, false);
    const float h[2] = {1, 1};
    tier.plan(0, h, 1, 2, 2, 1);
    require(tier.counts().guesses == 0, "a layer nothing copies for was guessed");
    tier.guesses_to(1, [&](Tier::Guess g) { got.push_back(g.expert()); });
    tier.plan(0, h, 1, 2, 2, 1);
    require(got == std::vector<uint32_t>{2}, "the guess was not the best expert off the card by the layer's own rule");
    const float rows[4] = {1, 1, 1, 1};
    tier.plan(0, rows, 2, 2, 2, 1);
    require(got.size() == 1, "a step of several rows was guessed");
    // Expert 2 has come to the card: 4 is the forecast's third, past the two the layer may guess.
    tier.reseat(1, {5, 2});
    tier.plan(0, h, 1, 2, 2, 1);
    require(got.size() == 1, "an expert past the ranks a layer may guess was guessed");
    tier.reseat(1, {5});
    // The guess and the forecast of its step share one ranking, of which the forecast names as many experts as the step picks: one of layer 1, and the one layer 0 picked for its next token.
    const uint64_t told = tier.counts().told;
    tier.plan(0, h, 1, 2, 1, 1);
    require(tier.counts().told == told + 2 && got.size() == 2 && got.back() == 2, "a ranking shared with a guess named another number of experts than the step picks");
    // A receiver that throws ends its guess, hold and all, and the next guess comes as before.
    tier.guesses_to(1, [](Tier::Guess) { throw std::runtime_error("no room"); });
    tier.plan(0, h, 1, 2, 2, 1);
    require(tier.counts().guess_failed == 1 && tier.counts().guesses == 3, "a receiver's throw left the planner, or was not counted");
    tier.guesses_to(1, {});
    tier.plan(0, h, 1, 2, 2, 1);
    require(got.size() == 2, "a guess came after its layer's copies ended");
    got.clear();
    room = 0;
    tier.refresh(true);
    require(drained(tier).held == 0, "a guess whose receiver threw kept its frame from a shrink");
}

// A planner behind the pass guesses from the newest step whose rows have come, before it goes on with an older one's forecasts, and passes over the steps in between.
void newest_step_guessed_first(const Fixture& f) {
    struct Hold final : backend::ExpertPredictor {
        std::promise<void> entered, resume;
        bool held = false;
        void forecast(uint32_t from, uint32_t to, const float*, size_t, size_t, size_t, float*, size_t) override {
            if (held || from != 0 || to != 1) return;
            held = true, entered.set_value(), resume.get_future().wait();
        }
    };
    PinDevice dev;
    Tier tier(kStride[0] + kStride[1] + kStride[2], 5, 0, [] { return std::optional<size_t>(64 * frame()); }, reads());
    for (int l = 0; l < 5; ++l) tier.add_layer(kExperts, 2, kStride, {}, {});
    std::vector<std::pair<uint32_t, uint64_t>> got;
    std::vector<float> gate(kExperts, 0.0f);
    gate[3] = 1;
    for (uint32_t l = 0; l < 5; ++l) {
        warm_from(f, tier, l, 3);
        require(registered(tier, dev, l, 3), "a frame was not registered");
        tier.router(l, gate, 1, {{1.0f}, {}, [](float x) { return x; }, 1});
        tier.guesses_to(l, [&](Tier::Guess g) { got.push_back({g.layer(), g.pass()}); });
    }
    auto owned = std::make_unique<Hold>();
    Hold& hold = *owned;
    std::future<void> entered = hold.entered.get_future();
    tier.predictor(std::move(owned));
    // Layer 3's step is another pass's, so the guess from it is for that one.
    tier.begin_pass(1, false), tier.begin_pass(2, false);
    const float h[1] = {1};
    tier.ahead([] {}, 1, 0, h, 1, 1, 1);
    entered.wait();
    // Layer 3's rows never say they are there, so its step is guessed from only once it is waited for.
    for (uint32_t l = 1; l < 3; ++l) tier.ahead([] {}, 1, l, h, 1, 1, 1, [] { return true; });
    tier.ahead([] {}, 2, 3, h, 1, 1, 1, [] { return false; });
    hold.resume.set_value();
    tier.settle();
    const std::vector<std::pair<uint32_t, uint64_t>> want = {{1, 1}, {3, 1}, {4, 2}};
    require(got == want, "the newest step whose rows had come was not guessed from first, or an older one after it");
    require(tier.counts().guess_passed == 1 && tier.counts().guesses == 3, "a step passed over for a newer one was not counted");
    for (uint32_t l = 0; l < 5; ++l) tier.guesses_to(l, {});
}

// Two requests' passes in flight at once, the later one ahead at layer 1: a guess is for the pass whose rows it comes from, and ends as that pass comes to the layer, whatever the other does.
void guesses_follow_their_pass(const Fixture& f) {
    PinDevice dev;
    Tier tier(kStride[0] + kStride[1] + kStride[2], 5, 0, [] { return std::optional<size_t>(64 * frame()); }, reads());
    std::vector<float> gate(kExperts, 0.0f);
    gate[3] = 1;
    std::vector<Tier::Guess> got;
    for (uint32_t l = 0; l < 2; ++l) {
        tier.add_layer(kExperts, 2, kStride, {}, {});
        warm_from(f, tier, l, 3);
        require(registered(tier, dev, l, 3), "a frame was not registered");
        tier.router(l, gate, 1, {{1.0f}, {}, [](float x) { return x; }, 1});
    }
    tier.guesses_to(1, [&](Tier::Guess g) { got.push_back(std::move(g)); });
    const float h[1] = {1};
    const uint64_t a = 1, b = 2;
    tier.begin_pass(a, false), tier.begin_pass(b, false);
    tier.come(a, 0), tier.come(b, 0);
    tier.come(b, 1);
    tier.plan(0, h, 1, 1, 1, b);
    require(got.empty(), "a guess was made for a pass that has come to the layer");
    tier.plan(0, h, 1, 1, 1, a);
    require(got.size() == 1 && got[0].is_for(tier, 1, a) && !got[0].late(), "a guess was for the other request's step, or ended with it");
    tier.come(a, 1);
    require(got[0].late(), "a guess outlived its own pass's coming to the layer");
    got.clear();
    tier.end_pass(a), tier.end_pass(b);
    require(!tier.counts().flights, "a reply's pass stayed in flight after its end");
    tier.guesses_to(1, {});
}

// A step's forecast covers the next layers that have a tier: one whose experts are all on a card neither ends it nor takes a place.
void forecast_covers_tiered_layers() {
    const std::vector<bool> tiers{true, false, true, true, false, false, true, true, true};
    const auto covered = [&](size_t from) { return backend::ExpertTier::covered(from, tiers.size(), [&](size_t l) { return tiers[l]; }); };
    require(covered(0) == std::vector<size_t>{2, 3, 6, 7}, "a layer with no tier behind a step's ended its forecast or took a place in it");
    require(covered(3) == std::vector<size_t>{6, 7, 8}, "two layers with no tier ended a step's forecast");
    require(covered(8).empty(), "the last layer forecasts none");
}
// A record as a device's step `from` of `layer` writes it: the stamp cleared, the words, then the stamp.
void write_record(std::atomic<uint64_t>* line, uint64_t from, uint32_t target, const std::vector<uint32_t>& ids, size_t distance = 1, size_t rows = 1, const std::vector<std::vector<uint32_t>>& own = {}) {
    uint64_t w[8] = {0, 0, ~0ull, ~0ull, 0, 0, 0, 0};
    for (size_t i = 0; i < ids.size(); ++i) w[2 + i / 4] = (w[2 + i / 4] & ~(0xffffull << i % 4 * 16)) | uint64_t(ids[i]) << i % 4 * 16;
    w[6] = ids.size() | rows << 8 | distance << 16 | uint64_t(target) << 32, w[7] = from;
    line[0].exchange(0);
    for (size_t i = 1; i < 8; ++i) line[i].store(w[i], std::memory_order_release);
    for (size_t r = 0; r < own.size(); ++r)
        for (size_t j = 0; j < 2; ++j) {
            uint64_t word = 0;
            for (size_t i = 0; i < 4; ++i) word |= uint64_t(own[r].size() > 4 * j + i ? own[r][4 * j + i] : 0xffffu) << i * 16;
            line[8 + 2 * r + j].store(word, std::memory_order_release);
        }
    line[0].store(from, std::memory_order_release);
}
// A reader takes a record whole or not at all, also while the next step's is written over it, and takes none of another step's.
void record_is_one_steps() {
    alignas(64) std::atomic<uint64_t> line[gpu_shape::kGuessWords]{};
    const uint64_t* const at = reinterpret_cast<const uint64_t*>(line);
    require(!backend::ExpertRecord::read(at, 0) && !backend::ExpertRecord::read(at, 1), "a line nothing wrote was read as a record");
    write_record(line, 7, 3, {4, 5, 6, 300, 8}, 2, 3);
    const auto r = backend::ExpertRecord::read(at, 7);
    require(r && r->from() == 7 && r->target() == 3 && r->distance() == 2 && r->rows() == 3 && r->n() == 5 && r->id(3) == 300 && r->id(4) == 8, "a record's words were not what was written");
    require(!backend::ExpertRecord::read(at, 6) && !backend::ExpertRecord::read(at, 8), "another step's record was taken");
    line[0].store(0);
    require(!backend::ExpertRecord::read(at, 7), "a record being written was taken");
    constexpr uint64_t kSteps = 200000;
    std::atomic<uint64_t> now{1};
    std::thread writer([&] {
        for (uint64_t s = 1; s <= kSteps; ++s) now.store(s, std::memory_order_relaxed), write_record(line, s, uint32_t(s % 97), {uint32_t(s % 384)});
    });
    uint64_t taken = 0, mixed = 0;
    for (uint64_t s = 0; s < kSteps;) {
        s = now.load(std::memory_order_relaxed);
        if (const auto got = backend::ExpertRecord::read(at, s)) ++taken, mixed += got->target() != s % 97 || got->id(0) != s % 384 || got->word[7] != s;
    }
    writer.join();
    require(backend::ExpertRecord::read(at, kSteps) && !mixed, "words of two steps' records were taken for one's");
    (void)taken;
}
// The records of a device give the planner what its own router products give it: the same names, shares and reads, for one row and for several, the step's picks from their list; and a record that comes after its step counts as late.
void records_forecast_as_rows(const Fixture& f) {
    std::vector<float> router(kExperts * 4, 0.0f);
    router[3 * 4 + 0] = 1.0f, router[5 * 4 + 1] = 1.0f, router[7 * 4 + 2] = 0.5f, router[9 * 4 + 3] = 0.25f;
    const auto picks = [&](const float* h, size_t rows) {
        std::vector<std::vector<uint32_t>> out(rows);
        for (size_t r = 0; r < rows; ++r) {
            std::vector<std::pair<float, uint32_t>> order;
            for (uint32_t e = 0; e < kExperts; ++e) order.push_back({-(router[e * 4] * h[r * 4] + router[e * 4 + 1] * h[r * 4 + 1] + router[e * 4 + 2] * h[r * 4 + 2] + router[e * 4 + 3] * h[r * 4 + 3]), e});
            std::sort(order.begin(), order.end());
            for (size_t i = 0; i < 4; ++i) out[r].push_back(order[i].second);
        }
        return out;
    };
    for (const size_t rows : {size_t(1), size_t(2)}) {
        const float h[8] = {4, 3, 2, 1, 1, 0, 0, 9};
        Tier::Counts got[2];
        std::vector<bool> held[2];
        for (int device = 0; device < 2; ++device) {
            format::ReadQueue q;
            Tier tier(kStride[0] + kStride[1] + kStride[2], 3 * kExperts, 0, [] { return std::optional<size_t>(12 * frame()); }, q);
            for (int l = 0; l < 3; ++l) tier.add_layer(kExperts, 2, kStride, {}, {});
            Reader r(f, &tier);
            const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
            const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
            for (uint32_t l = 0; l < 3; ++l) tier.source(l, file, at), tier.router(l, router, 4, {});
            const auto mine = picks(h, rows);
            std::vector<uint32_t> all;
            for (const auto& row : mine) all.insert(all.end(), row.begin(), row.end());
            alignas(64) std::atomic<uint64_t> line[2][gpu_shape::kGuessWords]{};
            uint64_t jobs = 0;  // the planner's, each awaited, so that the steps' forecasts and picks come in one order
            const auto step = [&](uint64_t pass, uint32_t layer) {
                if (!device) return tier.plan(layer, h, rows, 4, 4, pass);
                std::vector<Tier::Line> lines;
                for (uint32_t to = layer + 1; to < 3; ++to) {
                    write_record(line[to - layer - 1], pass, to, mine[0], to - layer, rows, rows > 1 ? mine : std::vector<std::vector<uint32_t>>{});
                    lines.push_back({to, reinterpret_cast<const uint64_t*>(line[to - layer - 1])});
                }
                if (!lines.empty()) tier.ahead_told([] {}, [] { return true; }, [] { return true; }, pass, layer, lines, 4);
                require(tier.lend(layer), "the picks' buffer was not lent");
                tier.ahead_own([] {}, [] { return true; }, pass, layer, all.data(), rows, 4);
                jobs += 1 + !lines.empty();
                while (tier.counts().plans < jobs) std::this_thread::yield();
            };
            uint64_t pass = 0;
            for (; pass < 6; ++pass) {
                const auto follow = tier.begin_pass(pass + 1, false, pass ? std::vector<uint64_t>{pass} : std::vector<uint64_t>{});
                for (uint32_t l = 0; l < 3; ++l) step(pass + 1, l);
                tier.end_pass(pass + 1);
                tier.settle();
            }
            got[device] = tier.counts();
            for (uint32_t l = 0; l < 3; ++l)
                for (uint32_t e = 0; e < kExperts; ++e) held[device].push_back(tier.holds(l, e));
            if (!device) continue;
            require(got[1].told_plans == 12 && !got[1].told_lost && !got[1].product_ns, "the planner made products for a step a device forecast, or lost a record");
            // One whose step has come is late, and one that was never written is lost.
            const auto follow = tier.begin_pass(++pass, false);
            tier.come(pass, 1);
            step(pass, 0);
            Tier::Counts c = tier.counts();
            require(c.timely[1].named - c.timely[1].in_time == got[1].timely[1].named - got[1].timely[1].in_time + std::set<uint32_t>(all.begin(), all.end()).size() && c.timely[2].in_time > got[1].timely[2].in_time, "a record read after its step had come did not count as late");
            tier.ahead_told([] {}, [] { return true; }, [] { return true; }, pass + 1, 0, {{1, reinterpret_cast<const uint64_t*>(line[0])}}, 4);
            while (tier.counts().plans < jobs + 1) std::this_thread::yield();
            require(tier.counts().told_lost == 1, "a record of another pass was taken");
        }
        require(got[0].told == got[1].told && got[0].ahead_reads == got[1].ahead_reads && held[0] == held[1] && got[0].timely[1].in_time == got[1].timely[1].in_time, "a device's records gave other names or reads than the host's products");
        for (size_t d = 0; d < 2; ++d) require(got[0].picked[d] == got[1].picked[d], "a device's records measured another share");
        require(got[0].next_share == got[1].next_share && got[0].product_ns, "a device's picks measured another share of the next token's names");
    }
}
// A device's record gives its target's receiver the first expert that can be held of those a guess may take; one of another step, layer or expert count gives nothing.
// A second record for the step keeps the first's guess while it still names that expert, and else gives its own.
void record_makes_guess(const Fixture& f) {
    PinDevice dev;
    std::optional<size_t> room = (100 + 64) * frame();
    Tier tier(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 100 * frame(), [&] { return room; }, reads());
    for (int l = 0; l < 3; ++l) tier.add_layer(kExperts, 2, kStride, l == 2 ? std::vector<uint32_t>{5} : std::vector<uint32_t>{}, {});
    Reader r(f, &tier);
    const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    tier.source(2, file, at);
    for (uint32_t e = 0; e < kExperts; ++e) warm_from(f, tier, 2, e);
    require(registered(tier, dev, 2, 0), "a frame was not registered");
    std::vector<std::pair<uint32_t, uint64_t>> got;
    tier.guesses_to(2, [&](Tier::Guess g) { got.push_back({g.expert(), g.pass()}); });
    alignas(64) std::atomic<uint64_t> line[gpu_shape::kGuessWords]{};
    const auto tell = [&](uint32_t layer, uint64_t from, uint64_t claimed, uint32_t target, const std::vector<uint32_t>& ids, size_t distance, size_t most, size_t rows = 1) {
        write_record(line, from, target, ids, distance, rows);
        return tier.foretell(*backend::ExpertRecord::read(reinterpret_cast<const uint64_t*>(line), from), layer, claimed, most);
    };
    tier.begin_pass(1, false), tier.begin_pass(2, false), tier.begin_pass(3, false);
    require(tell(0, 1, 1, 2, {5, 3, 4}, 2, 5) && got == std::vector<std::pair<uint32_t, uint64_t>>{{3, 1}}, "a record did not give its first expert off the card");
    require(tell(1, 1, 1, 2, {4, 3}, 1, 5) && got.size() == 1 && tier.counts().told_kept == 1, "a later record that still names the guessed expert replaced it");
    require(tell(1, 1, 1, 2, {6, 7}, 1, 5) && got.size() == 2 && got.back().first == 6, "a later record without the guessed expert did not replace it");
    const uint64_t wrong = tier.counts().told_wrong;
    require(!tell(1, 1, 2, 2, {6}, 1, 5) && !tell(1, 1, 1, 1, {6}, 1, 5) && !tell(1, 1, 1, 2, {uint32_t(kExperts)}, 1, 5) && !tell(2, 1, 1, 2, {6}, 0, 5) && !tell(2, 1, 1, 3, {6}, 1, 5) && !tell(1, 1, 1, 2, {6}, 1, 5, 9),
            "a record of another pass, layer, expert or row count was taken");
    require(tier.counts().told_wrong == wrong + 6 && got.size() == 2, "a refused record was not counted, or guessed");
    require(tell(1, 2, 2, 2, {5, 3}, 1, 1) && got.size() == 2, "an expert past those a guess may take was guessed");
    require(!tier.over(2, 2), "a layer its pass has not come to was over");
    tier.come(2, 2);
    require(tier.over(2, 2) && tell(1, 2, 2, 2, {}, 1, 5) && got.size() == 2, "a record without experts gave a guess");
    tier.guesses_to(2, [](Tier::Guess) { throw std::runtime_error("no room"); });
    require(tell(1, 3, 3, 2, {3}, 1, 5) && tier.counts().guess_failed == 1, "a receiver's throw left the reader, or was not counted");
    tier.guesses_to(2, {});
}

// A device whose copies beside its other work land one at a time when the test says so, and whose tickets from `gate` on retire when it says so.
struct LandBackend : PinDevice {
    struct Flight {
        std::vector<Piece> pieces;
        std::atomic<uint64_t>* word;
        uint64_t value;
    };
    std::mutex m;
    std::deque<Flight> flying;
    std::vector<uint64_t> values;
    bool refuse = false;
    std::atomic<bool> lost{false};   // the copy under way failed, which its word says only once somebody looks after the copies, as on a GPU
    std::atomic<uint64_t> given{0}, retired{0};
    bool lands() const override { return true; }
    bool copies_go_on() override {
        if (lost.exchange(false)) arrive(true);
        return false;
    }
    bool land(const Piece* pieces, size_t n, backend::Ticket after, backend::Buffer& words, size_t word_off, uint64_t value) override {
        if (!done(after)) return false;
        std::lock_guard<std::mutex> lock(m);
        if (refuse) return false;
        flying.push_back({std::vector<Piece>(pieces, pieces + n), reinterpret_cast<std::atomic<uint64_t>*>((uint8_t*)const_cast<void*>(words.host_ptr()) + word_off), value});
        values.push_back(value);
        return true;
    }
    size_t sent() {
        std::lock_guard<std::mutex> lock(m);
        return values.size();
    }
    bool idle() {
        std::lock_guard<std::mutex> lock(m);
        return flying.empty();
    }
    // The oldest copy under way lands, or fails with the device.
    void arrive(bool failed = false) {
        std::lock_guard<std::mutex> lock(m);
        if (flying.empty()) throw std::runtime_error("no copy was under way");
        if (failed) refuse = true;
        else for (const Piece& p : flying.front().pieces) std::memcpy((uint8_t*)const_cast<void*>(p.dst->host_ptr()) + p.dst_off, p.from, p.bytes);
        flying.front().word->store(flying.front().value | (failed ? kLandFailed : 0), std::memory_order_release);
        flying.pop_front();
    }
    backend::Ticket submit() override { return ++given; }
    bool done(backend::Ticket t) noexcept override { return retired.load() >= t; }
    void wait(backend::Ticket t) noexcept override {
        while (!done(t)) std::this_thread::yield();
    }
};

// The stage sends a guess for the step waited for in pieces, one under way at a time; at the step's wave the landed ones count, the one under way does not and keeps the frame until it lands.
void stage_counts_what_landed(const Fixture& f) {
    using Stage = backend::ExpertStage;
    LandBackend dev;
    const size_t bytes = kStride[0] + kStride[1] + kStride[2], piece = 4096;
    std::optional<size_t> room = (100 + 8) * frame();
    Tier tier(bytes, 2 * kExperts, 100 * frame(), [&] { return room; }, reads());
    tier.add_layer(kExperts, 2, kStride, {}, {});
    Reader r(f, &tier);
    const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    tier.source(0, file, at);
    for (uint32_t e = 3; e < 6; ++e) {
        warm_from(f, tier, 0, e);
        require(registered(tier, dev, 0, e), "a frame was not pinned");
    }
    backend::BufferPtr words = dev.alloc(64, backend::Memory::host_coherent);
    std::memset(const_cast<void*>(words->host_ptr()), 0, 64);
    backend::ExpertSlots::RingCounts n;
    Stage stage(dev, bytes, *words, 32, piece);
    for (uint64_t pass = 1; pass <= 8; ++pass) tier.begin_pass(pass, false);
    const auto send = [&](uint64_t step) { return stage.send(tier, 0, step, step & 1, bytes, 0, &n); };
    const auto meet = [&](uint64_t step, bool pulls) {
        size_t there = 0;
        tier.come(step, 0);
        stage.meet(tier, 0, step, &n, [&](const uint8_t* frame, size_t landed, size_t) { return there = landed, pulls && frame ? landed : 0; });
        return there;
    };
    require(!send(1), "a piece was sent without a guess");
    stage.mail()->give(tier.guess(0, 3, 1, 1));
    require(!send(2) && dev.sent() == 0, "a guess was sent for another step than its own");
    require(send(1) && !send(1) && dev.sent() == 1, "a piece was not sent, or a second one beside it");
    dev.arrive();
    require(send(1), "no second piece followed the first");
    dev.arrive();
    require(send(1) && meet(1, true) == 2 * piece, "a step did not get the pieces that had landed, and only those");
    const uint8_t* const staged = (const uint8_t*)stage.buffer(1).host_ptr();
    require(std::equal(staged, staged + 2 * piece, tier.holds(0, 3)), "the landed pieces are not the expert's first bytes");
    require(n.ahead == 1 && n.ahead_part == 1 && n.ahead_used == 2 * piece && n.ahead_late == piece && n.ahead_unused == 0, "a guess used in part was not counted so");
    require(meet(1, true) == 0, "a guess met its step twice before its last piece landed");
    // The frame stays while a piece reads it, though its step is over and nothing else holds it.
    room = 0;
    tier.refresh(true);
    require(tier.holds(0, 3) && !tier.holds(0, 4), "a frame went while a copy read it, or one nothing holds stayed");
    dev.arrive();
    require(meet(1, true) == 0 && n.ahead_part == 1, "a guess met its step twice");
    require(!send(2), "a piece was sent without a guess");
    tier.refresh(true);
    require(!tier.holds(0, 3) && drained(tier).held == 0 && dev.pins.whole, "a frame stayed held after its last piece landed");
    room = (100 + 8) * frame();
    tier.refresh(true);
    for (uint32_t e = 3; e < 6; ++e) warm_from(f, tier, 0, e), require(registered(tier, dev, 0, e), "a frame was not registered");
    // A wrong guess stops at the wave; the next step's guess waits for its last piece, and a whole copy counts as one.
    stage.mail()->give(tier.guess(0, 4, 2, 1));
    require(send(2), "a guess's first piece was not sent");
    dev.arrive();
    require(send(2) && meet(2, false) == piece && !send(2) && n.ahead_wrong == 1 && n.ahead_unused == piece, "a wrong guess went on after its step's wave, or was not counted");
    stage.mail()->give(tier.guess(0, 5, 3, 1));
    require(!send(3), "a new guess was sent beside a wrong one's last piece");
    dev.arrive();
    size_t sent = 0;
    for (; send(3); ++sent) dev.arrive();
    require(sent == bytes / piece && meet(3, true) == bytes && n.ahead_whole == 1, "a guess copied whole was not used whole");
    require(std::equal(staged, staged + bytes, tier.holds(0, 5)), "a whole copy is not the expert's bytes");
    // A newer guess for the step waited for ends the one being sent once its piece has landed, whose bytes were for nothing.
    stage.mail()->give(tier.guess(0, 5, 4, 2));
    require(send(4), "a guess's first piece was not sent");
    stage.mail()->give(tier.guess(0, 4, 4, 1));
    require(!send(4), "a newer guess was sent beside the older one's piece");
    dev.arrive();
    const uint64_t unused4 = n.ahead_unused, wrong4 = n.ahead_wrong;
    // A refused copy ends its guess with what had landed, and is not tried again.
    require(send(4) && n.ahead_unused == unused4 + piece && n.ahead_wrong == wrong4 + 1, "a guess's first piece was not sent");
    dev.arrive();
    dev.refuse = true;
    require(!send(4) && !send(4) && n.ahead_refused == 1, "a refused copy was tried again");
    dev.refuse = false;
    require(!send(4) && meet(4, true) == piece && n.ahead_whole == 1 && n.ahead_part == 2, "a guess cut short by a refusal did not count what had landed as a part");
    // A copy that fails takes the pieces before it along, so no byte of the guess counts as there.
    stage.mail()->give(tier.guess(0, 5, 5, 1));
    require(send(5), "a guess's first piece was not sent");
    dev.arrive();
    require(send(5), "no second piece followed the first");
    dev.arrive(true);
    dev.refuse = false;
    const uint64_t whole = n.ahead_whole, part = n.ahead_part;
    require(!send(5) && meet(5, true) == 0 && n.ahead_whole == whole && n.ahead_part == part, "a failed copy's guess was used or went on");
    require(std::adjacent_find(dev.values.begin(), dev.values.end(), std::greater_equal<uint64_t>()) == dev.values.end(), "a word's value was used twice");
    // A newer guess of another expert stops the copy under way after its piece and goes out from its first byte; one of the same expert changes nothing.
    const uint64_t begun = n.ahead, wrong = n.ahead_wrong, unused = n.ahead_unused;
    stage.mail()->give(tier.guess(0, 4, 6, 1));
    require(send(6), "a guess's first piece was not sent");
    stage.mail()->give(tier.guess(0, 4, 6, 1));
    dev.arrive();
    require(send(6) && n.ahead == begun + 1, "the same guess given again began its copy anew");
    stage.mail()->give(tier.guess(0, 5, 6, 1));
    require(!send(6), "a newer guess was sent beside the one it replaces");
    dev.arrive();
    for (sent = 0; send(6); ++sent) dev.arrive();
    const uint8_t* const newer = (const uint8_t*)stage.buffer(0).host_ptr();
    require(sent == bytes / piece && n.ahead == begun + 2 && n.ahead_wrong == wrong + 1 && n.ahead_unused == unused + 2 * piece, "a guess a newer one replaced went on, or its bytes were not counted as wrong");
    require(meet(6, true) == bytes && std::equal(newer, newer + bytes, tier.holds(0, 5)), "a newer guess's bytes are not its expert's");
    // Settling waits for the piece under way and lets go of what is held and what is in the mail.
    stage.mail()->give(tier.guess(0, 4, 7, 1));
    require(send(7), "a guess's first piece was not sent");
    stage.mail()->give(tier.guess(0, 5, 8, 1));
    std::thread later([&] { std::this_thread::sleep_for(std::chrono::milliseconds(20)), dev.arrive(); });
    stage.settle();
    later.join();
    room = 0;
    tier.refresh(true);
    require(drained(tier).held == 0 && dev.pins.whole, "a settled stage held a frame");
    // The ring settles its stage once its reader has ended, so settling itself looks after a copy that failed.
    room = (100 + 8) * frame();
    tier.refresh(true);
    warm_from(f, tier, 0, 3);
    require(registered(tier, dev, 0, 3), "a frame was not registered");
    tier.begin_pass(9, false);
    stage.mail()->give(tier.guess(0, 3, 9, 1));
    require(send(9), "a guess's first piece was not sent");
    dev.lost = true;
    std::atomic<bool> settled{false};
    std::thread settles([&] { stage.settle(), settled = true; });
    for (int i = 0; i < 5000 && !settled; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const bool alone = settled;
    if (!alone) dev.copies_go_on();
    settles.join();
    require(alone, "a stage whose last copy failed never settles");
}

// A ring over a device that copies ahead, with a tier of two layers whose second one's experts 0 to 3 are in registered frames, each stack where its file's page phase `lead` puts it; layer 1's router picks expert 2.
struct GuessRing {
    LandBackend dev;
    std::optional<size_t> room = (100 + 64) * 2 * frame();
    format::FileReader reader;
    backend::ExpertSlots::RingCounts counts;
    backend::ExpertSlots c;
    backend::ExpertShape shape;
    size_t span = 0;  // from the first stack's start to the last one's end
    backend::BufferPtr state;
    std::unique_ptr<Tier> tier;
    std::unique_ptr<Ring> ring;
    bool by_tag = false;
    GuessRing(const Fixture& f, const size_t (&lead)[3]) : reader(f.path.u8string()) {
        const format::FileReader* const file[3] = {&reader, &reader, &reader};
        uint64_t at[3];
        for (int i = 0; i < 3; ++i) at[i] = f.at(0, i) + lead[i], c.stack[i].stride = kStride[i], c.stack[i].file = &reader, c.stack[i].file_at = at[i];
        c.slots = 4, c.n_expert = kExperts, c.tier_layer = 1, c.counts = &counts;
        shape = c.shape(), span = shape.at[2] + kStride[2] - shape.at[0];
        tier = std::make_unique<Tier>(shape.end, 2 * kExperts, 100 * frame(), [this] { return room; }, reads());
        for (int l = 0; l < 2; ++l) tier->add_layer(kExperts, 4, shape, {}, {});
        tier->source(1, file, at);
        c.tier = tier.get();
        for (uint32_t e = 0; e < 4; ++e) {
            uint8_t* const to = tier->warm(1, e);
            for (int i = 0; i < 3; ++i) std::memcpy(to + shape.at[i], f.bytes.data() + at[i] + e * kStride[i], kStride[i]);
        }
        require(registered(*tier, dev, 1, 2) && registered(*tier, dev, 1, 3), "a frame was not registered");
        std::vector<float> gate(kExperts, 0.0f);
        gate[2] = 1;
        for (uint32_t l = 0; l < 2; ++l) tier->router(l, gate, 1, {{1.0f}, {}, [](float x) { return x; }, 1});
        state = dev.alloc(c.words() * sizeof(uint32_t), backend::Memory::device);
        c.state = {state.get(), 0}, c.state_owner = state;
        Ring::of(ring, dev, c, "test: ");
    }
    template <class So>
    static void soon(So&& so, const char* what) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (!so())
            if (std::chrono::steady_clock::now() > until) throw std::runtime_error(what);
            else std::this_thread::yield();
    }
    uint64_t pass = 0;
    // A pass begins, whose layer 0 is planned from.
    void plan() {
        const float h[1] = {1};
        tier->begin_pass(++pass, false);
        tier->plan(0, h, 1, 1, 1, pass);
    }
    uint32_t* half(uint64_t seq) { return (uint32_t*)const_cast<void*>(ring->exchange_buffer().host_ptr()) + ring->half_at(seq); }
    static uint64_t ticket(const uint32_t* w) { return reinterpret_cast<const std::atomic<uint64_t>*>(w)->load(std::memory_order_acquire); }
    uint32_t entry(uint32_t e) const { return Ring::kInFrame | uint32_t(tier->index(tier->holds(1, e))); }
    // A step of layer 1 up to its guess: layer 0's rows are forecast and the wave is requested behind a pull not yet ended; its seq and its submission.
    std::pair<uint64_t, backend::Ticket> begin(size_t rows) {
        const size_t before = dev.sent();
        const backend::Ticket pull = dev.submit();
        ring->pulled(pull);
        plan();
        Ring::Source s = source(c, rows, backend::HeldStep::none, pass);
        s.place = place(*tier, dev), s.by_tag = by_tag;
        const uint64_t seq = ring->next();
        const backend::Ticket t = dev.submit();
        ring->request(t, seq, s);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        require(dev.sent() == before, "a guess was copied beside the pull before it");
        dev.retired = pull;
        soon([&] { return dev.sent() == before + 1; }, "the ring's reader sent no guess while it waited");
        dev.arrive();
        return {seq, t};
    }
    // The whole step, whose wave asks for `expert`: its entry word and its half's staged units as the reader leaves them.
    std::pair<uint32_t, uint32_t> step(uint32_t expert, size_t rows = 1) {
        const auto [seq, t] = begin(rows);
        uint32_t* const w = half(seq);
        w[Ring::kPairs] = expert, w[Ring::kPulls] = 1;
        reinterpret_cast<std::atomic<uint32_t>*>(w + Ring::kTag)->store(uint32_t(seq), std::memory_order_release);
        // A ticket by tag retires only once the reader has filled the wave.
        if (!by_tag) dev.retired = t;
        const uint64_t want = seq;
        soon([&] { return ticket(w) == want; }, "the ring's reader did not fill a wave");
        dev.retired = t;
        const auto* const staged = (const uint8_t*)ring->stage(seq)->host_ptr();
        for (int i = 0; i < 3; ++i)
            require(std::equal(staged + shape.at[i] - shape.at[0], staged + shape.at[i] - shape.at[0] + kStride[i], tier->holds(1, 2) + shape.at[i]), "the staging buffer does not hold the guessed expert's stacks as far apart as its frame");
        return {w[Ring::kPairs + 1], w[Ring::staged(ring->half())]};
    }
};

constexpr size_t kNoLead[3] = {0, 0, 0}, kGapLead[3] = {48, 2048, 1024};

// The planner's guess goes out while the reader waits for its step's wave, after the pull before it, and the wave's pull of that expert names the staged bytes.
// With `gaps` the stacks lie at page phases of their own, so the staging buffer holds the pages between them too and still takes the whole expert.
void ring_copies_guess_ahead(const Fixture& f, bool gaps) {
    GuessRing g(f, gaps ? kGapLead : kNoLead);
    require(gaps == (g.span > kStride[0] + kStride[1] + kStride[2]), "the stacks' phases did not leave the gaps the test needs");
    const auto right = g.step(2);
    require(right.first == (g.entry(2) | Ring::kInStage) && right.second == g.span / 16 && g.counts.ahead_whole == 1 && g.counts.ahead_used == g.span, "the pull of a guessed expert did not name its staged bytes, or not all of them");
    g.tier->reseat(1, {});
    const auto wrong = g.step(3);
    require(wrong.first == g.entry(3) && g.counts.ahead_wrong == 1 && g.counts.ahead_unused == g.span, "a pull of another expert than the guessed one named the staged bytes");
    g.tier->reseat(1, {});
    require(g.step(2, 8).first == (g.entry(2) | Ring::kInStage) && g.counts.ahead_whole == 2, "a guess for a step of 8 rows was not copied ahead");
    // The tier goes with a guess in the mail, then the ring; and a ring that goes first leaves the tier's planner a receiver that takes nothing.
    g.plan();
    g.ring->drain();
    g.plan();
    g.tier.reset();
    require(g.dev.pins.dropped == g.dev.pins.made && g.dev.pins.whole, "a guess outlived its tier");
    g.ring.reset();
}

// A tensor group's member asks for no guess, since its part of a stack is not the frame's first bytes: with half of the gate, or of the down matrix, its ring has no stage.
void group_takes_no_guess(const Fixture& f) {
    for (const size_t cut : {size_t(3), size_t(0), size_t(2)}) {
        GuessRing g(f, kNoLead);
        g.ring.reset();
        if (cut < 3) g.c.stack[cut].part = {kStride[cut], kStride[cut] / 2, kStride[cut] / 2, kStride[cut]}, g.c.stack[cut].stride = kStride[cut] / 2;
        require(g.c.shape().whole() == (cut == 3), "a member's part of an expert counted as the whole, or the whole as a part");
        Ring::of(g.ring, g.dev, g.c, "test: ");
        require((g.ring->stage(0) != nullptr) == (cut == 3), "a member's ring asked for guesses, or a whole layer's did not");
    }
}

// A wave that lands its frames while the stage holds part of its guessed expert: the landing takes what the stage has not, from the edge of the pull's own chunk on, and the pull the rest, so the slot is whole.
// With `flying` the guess's second piece is still under way at the wave and counts, since the landing's word comes behind it; with `refuse` the landing is refused and the pull reads the frame past the bytes that are there.
void landing_joins_part_of_a_guess(const std::filesystem::path& dir, bool flying, bool refuse) {
    constexpr size_t kWide[3] = {576 << 10, (832 << 10) + 4096, 1 << 20};
    constexpr size_t kPiece = backend::ExpertStage::kPiece, kWhole = kWide[0] + kWide[1] + kWide[2];
    static_assert(kWhole > 2 * kPiece && 2 * kPiece > kWide[0] + kWide[1] && kPiece > kWide[0], "a guess whose first two pieces end inside its second and third stacks");
    std::vector<uint8_t> bytes(2 * kWhole);
    uint32_t x = 7;
    for (uint8_t& b : bytes) x = x * 1664525u + 1013904223u, b = uint8_t(x >> 24);
    const std::filesystem::path path = dir / "wide.bin";
    write_file(path, bytes);
    const uint64_t at[3] = {0, 2 * kWide[0], 2 * (kWide[0] + kWide[1])};
    LandBackend dev;
    format::FileReader file(path.u8string());
    const format::FileReader* const files[3] = {&file, &file, &file};
    backend::ExpertSlots::RingCounts counts;
    backend::ExpertSlots c;
    backend::BufferPtr dst[3];
    for (int i = 0; i < 3; ++i) {
        dst[i] = static_cast<backend::Backend&>(dev).alloc(2 * kWide[i]);
        c.stack[i].dst = dst[i].get(), c.stack[i].stride = kWide[i], c.stack[i].file = &file, c.stack[i].file_at = at[i];
    }
    c.slots = 2, c.n_expert = 2, c.tier_layer = 1, c.counts = &counts;
    const backend::ExpertShape shape = c.shape();
    Tier tier(shape.end, 4, 0, [] { return std::optional<size_t>(size_t(64) << 20); }, reads());
    for (int l = 0; l < 2; ++l) tier.add_layer(2, 2, shape, {}, {});
    tier.source(1, files, at);
    c.tier = &tier;
    uint8_t* const frame = tier.warm(1, 1);
    for (int i = 0; i < 3; ++i) std::memcpy(frame + shape.at[i], bytes.data() + at[i] + kWide[i], kWide[i]);
    require(registered(tier, dev, 1, 1), "a frame was not registered");
    for (uint32_t l = 0; l < 2; ++l) tier.router(l, {0.0f, 1.0f}, 1, {{1.0f}, {}, [](float v) { return v; }, 1});
    const backend::BufferPtr state = dev.alloc(c.words() * sizeof(uint32_t), backend::Memory::device);
    c.state = {state.get(), 0}, c.state_owner = state;
    std::unique_ptr<Ring> ring;
    Ring::of(ring, dev, c, "test: ");
    const float h[1] = {1};
    tier.begin_pass(1, false);
    tier.plan(0, h, 1, 1, 1, 1);
    Ring::Source s = source(c, 1, backend::HeldStep::none, 1);
    s.place = place(tier, dev);
    const uint64_t seq = ring->next();
    const backend::Ticket t = dev.submit();
    ring->request(t, seq, s, true, true);
    GuessRing::soon([&] { return dev.sent() == 1; }, "the ring's reader sent no guess while it waited");
    dev.arrive();
    GuessRing::soon([&] { return dev.sent() == 2; }, "a guess's second piece did not follow its first");
    if (!flying) {
        dev.arrive();
        GuessRing::soon([&] { return dev.sent() == 3; }, "a guess's last piece did not follow its second");
    }
    // Every piece of the guess is sent by now but where one is still flying; a refusal from here on is the landing's.
    if (refuse) {
        std::lock_guard<std::mutex> lock(dev.m);
        dev.refuse = true;
    }
    uint32_t* const w = (uint32_t*)const_cast<void*>(ring->exchange_buffer().host_ptr()) + ring->half_at(seq);
    w[Ring::kPairs] = 1, w[Ring::kPulls] = 1;
    reinterpret_cast<std::atomic<uint32_t>*>(w + Ring::kTag)->store(uint32_t(seq), std::memory_order_release);
    const size_t before = dev.sent();
    dev.retired = t;
    const auto ticket = [&] { return GuessRing::ticket(w); };
    if (refuse) GuessRing::soon([&] { return ticket() == seq; }, "a refused landing left its wave without a ticket");
    else GuessRing::soon([&] { return dev.sent() == before + 1; }, "the wave's frame was not landed");
    size_t landed = 0;
    if (!refuse) {
        std::lock_guard<std::mutex> lock(dev.m);
        // The words, read from the exchange, are none of the expert's bytes.
        const uint8_t* const own = (const uint8_t*)ring->exchange_buffer().host_ptr();
        for (const auto& p : dev.flying.back().pieces) landed += (const uint8_t*)p.from >= own && (const uint8_t*)p.from < own + ring->exchange_buffer().size() ? 0 : p.bytes;
    }
    require(refuse || ticket() != seq, "a wave's ticket came before its landing");
    while (!dev.idle()) dev.arrive();
    GuessRing::soon([&] { return ticket() == seq; }, "a landing's word is not its wave's ticket");
    // The device's pull, chunk by chunk (kernels/f32_expert_ring.h, llmx_expert_pull).
    const uint32_t entry = w[Ring::kPairs + 1];
    const size_t staged = size_t(w[Ring::staged(ring->half())]) * 16;
    size_t from_stage = 0;
    for (int i = 0; i < 3 && entry != Ring::kLanded; ++i)
        for (size_t first = 0; first < kWide[i]; first += Ring::kChunk) {
            const size_t last = std::min(first + Ring::kChunk, kWide[i]), in = shape.at[i] - shape.at[0];
            const bool there = (entry & Ring::kInStage) && in + last <= staged;
            if (!there && !(entry & Ring::kInFrame)) continue;
            from_stage += there ? last - first : 0;
            std::memcpy((uint8_t*)const_cast<void*>(dst[i]->host_ptr()) + first, there ? (const uint8_t*)ring->stage(seq)->host_ptr() + in + first : frame + shape.at[i] + first, last - first);
        }
    for (int i = 0; i < 3; ++i) require(!std::memcmp(dst[i]->host_ptr(), bytes.data() + at[i] + kWide[i], kWide[i]), "a slot taken from the stage and a landing together does not hold its expert");
    require((entry & Ring::kInStage) && bool(entry & Ring::kInFrame) == refuse, "a partly staged pull named the wrong path for its rest");
    if (refuse) require(staged >= (flying ? 1 : 2) * kPiece && from_stage + Ring::kChunk > staged && from_stage <= staged, "a refused landing's pull did not take from the stage what had landed there");
    else if (flying) require(landed + from_stage == kWhole && from_stage > kPiece && landed > 0, "a landing beside a flying piece copied the stage's bytes again, or left some out");
    ring->drain();
}

// A wave that waits for a read ahead it joined lands its other frames meanwhile, and of the joined expert each stack that is whole while a later one is read.
// With `fails` the last stack's read fails, and the frame is held until the copies of the stacks before it have ended.
void joined_read_lands_by_stack(const std::filesystem::path& dir, bool fails) {
    struct Waited final : LandBackend {
        std::atomic<bool> waits{false};
        void wait_landings() noexcept override {
            waits = true;
            while (!idle()) std::this_thread::yield();
        }
    };
    constexpr size_t kWide = 1 << 20;
    std::vector<uint8_t> bytes(9 * kWide);
    uint32_t x = 11;
    for (uint8_t& b : bytes) x = x * 1664525u + 1013904223u, b = uint8_t(x >> 24);
    const std::filesystem::path path = dir / "joined.bin";
    write_file(path, bytes);
    const uint64_t at[3] = {0, 3 * kWide, 6 * kWide};
    // Swap the first two stacks on the failed read so a retry that leaves either one behind gives the wrong bytes.
    const uint64_t ahead[3] = {fails ? at[1] : at[0], fails ? at[0] : at[1], fails ? bytes.size() : at[2]};
    size_t by_stack = 0;
    for (int run = 0; run < 200 && !by_stack; ++run) {
        Waited dev;
        format::ReadQueue q(1, 1, format::ReadQueue::kPiece, true, 1);
        format::FileReader file(path.u8string());
        const format::FileReader* const files[3] = {&file, &file, &file};
        backend::ExpertSlots::RingCounts counts;
        backend::ExpertSlots c;
        backend::BufferPtr dst[3];
        for (int i = 0; i < 3; ++i) {
            dst[i] = static_cast<backend::Backend&>(dev).alloc(3 * kWide);
            c.stack[i].dst = dst[i].get(), c.stack[i].stride = kWide, c.stack[i].file = &file, c.stack[i].file_at = at[i];
        }
        c.slots = 3, c.n_expert = 3, c.tier_layer = 1, c.counts = &counts;
        const backend::ExpertShape shape = c.shape();
        Tier tier(shape.end, 2, 0, [] { return std::optional<size_t>(size_t(64) << 20); }, q);
        for (int l = 0; l < 2; ++l) tier.add_layer(3, 3, shape, {}, {});
        tier.source(1, files, ahead);
        c.tier = &tier;
        uint8_t* const frame = tier.warm(1, 1);
        for (int i = 0; i < 3; ++i) std::memcpy(frame + shape.at[i], bytes.data() + at[i] + kWide, kWide);
        require(registered(tier, dev, 1, 1), "a frame was not registered");
        const backend::BufferPtr state = dev.alloc(c.words() * sizeof(uint32_t), backend::Memory::device);
        c.state = {state.get(), 0}, c.state_owner = state;
        std::unique_ptr<Ring> ring;
        Ring::of(ring, dev, c, "test: ");
        // Each class's one thread is held in a read's end, so the read ahead of expert 2 is still whole ahead of it as the wave comes.
        std::promise<void> go;
        const std::shared_future<void> gone = go.get_future().share();
        std::vector<uint8_t> one(128);
        std::atomic<int> held{0};
        q.submit(format::ReadQueue::Class::forecast, file, 0, one.data(), 64, [gone, &held](bool) { ++held, gone.wait(); });
        GuessRing::soon([&] { return held == 1; }, "a read's end did not run");
        const auto pass = tier.begin_pass(1, false);
        tier.foresee(1, {1}, {{7, {0.0f, 0.0f, 1.0f}}});
        q.submit(format::ReadQueue::Class::demand, file, 64, one.data() + 64, 64, [gone, &held](bool) { ++held, gone.wait(); });
        GuessRing::soon([&] { return held == 2; }, "a read's end did not run");
        Ring::Source s = source(c, 1, backend::HeldStep::none, 1);
        s.place = place(tier, dev);
        const uint64_t seq = ring->next();
        const backend::Ticket t = dev.submit();
        ring->request(t, seq, s, true, true);
        uint32_t* const w = (uint32_t*)const_cast<void*>(ring->exchange_buffer().host_ptr()) + ring->half_at(seq);
        w[Ring::kPairs] = 1, w[Ring::kPairs + 2] = 2 | 1 << 16, w[Ring::kPulls] = 2;
        reinterpret_cast<std::atomic<uint32_t>*>(w + Ring::kTag)->store(uint32_t(seq), std::memory_order_release);
        dev.retired = t;
        try {
            GuessRing::soon([&] { return dev.sent() == 3; }, "a wave's frames did not land while it waited for a read ahead it joined");
            // A frame still being registered as its read ends is copied instead of landed (RingCounts::late), so the reads go on once both frames are registered.
            GuessRing::soon([&] { return tier.pinned(tier.data()) == Tier::Pinned::yes && tier.pinned(tier.data() + tier.pitch()) == Tier::Pinned::yes; }, "the read ahead's frame was not registered while its reads were held");
        } catch (...) {
            go.set_value();
            throw;
        }
        go.set_value();
        std::string fault;
        if (fails) {
            GuessRing::soon([&] { return dev.waits || counts.landed == 1; }, "a wave whose joined read failed did not end");
            if (counts.land_early > 3 && !dev.waits) fault = "a frame was given up while copies of it were under way";
            if (dev.waits && !dev.idle() && tier.warm(0, 0)) fault = "a frame was free while copies of it were under way";
        }
        // A failed wave ends too, with a ticket above its own.
        while (GuessRing::ticket(w) < seq)
            if (!dev.idle()) dev.arrive();
        ring->drain();
        require(fault.empty(), fault);
        require(GuessRing::ticket(w) == seq, "a failed read ahead failed the whole wave");
        require(tier.counts().ahead_joined == 1 && (fails ? counts.landed + counts.in_frame == 1 : counts.landed == 2), "the wave did not join the read ahead, or did not land its experts");
        require(tier.counts().ahead_failed == uint64_t(fails), "a read ahead that failed was not counted");
        require(counts.kept == 1 && tier.counts().hits == 1, "a pull that waited for a read ahead was counted as served from host memory");
        const uint32_t entry = w[Ring::kPairs + 3];
        require(entry == (fails ? (seq & 1) * ring->half() + 1 : Ring::kLanded), "the joined pull named the wrong source");
        for (int i = 0; i < 3; ++i) {
            require(!std::memcmp(dst[i]->host_ptr(), bytes.data() + at[i] + kWide, kWide), "the first slot does not hold its expert");
            const auto* const retry = fails ? (const uint8_t*)ring->entries(i).host_ptr() + entry * kWide : (const uint8_t*)dst[i]->host_ptr() + kWide;
            require(!std::memcmp(retry, bytes.data() + at[i] + 2 * kWide, kWide), "the joined pull did not supply the whole expert");
        }
        by_stack += counts.land_early - 3;
    }
    require(by_stack, "no stack of a joined read ahead landed before the whole expert was read");
}

// On a device whose ticket retires only behind the pull that waits for the reader, the wait that sends a guess ends on the half's tag, and on an empty wave's own ticket.
void guess_wait_ends_on_tag(const Fixture& f) {
    GuessRing g(f, kNoLead);
    g.by_tag = true;
    require(g.step(2).first == (g.entry(2) | Ring::kInStage), "a guess under a late ticket was not copied ahead");
    g.tier->reseat(1, {});
    const auto [seq, t] = g.begin(1);
    const uint64_t waves = g.counts.waves;
    reinterpret_cast<std::atomic<uint64_t>*>(g.half(seq))->store(seq, std::memory_order_release);
    GuessRing::soon([&] { return g.counts.waves == waves + 1; }, "the wait that sends a guess did not end on an empty wave's own ticket");
    g.dev.retired = t;
    g.ring->drain();
    g.ring.reset();
}

// A layer's rows buffer is lent to one forecast at a time: while the planner has yet to read a step's rows the layer's next step is not forecast and counts as busy, and a forecast dropped unread gives its buffer back.
void forecast_rows_lent() {
    struct Probe final : backend::ExpertPredictor {
        std::promise<void> entered, resume;
        std::vector<uint32_t> seen;
        void forecast(uint32_t, uint32_t, const float*, size_t, size_t, size_t, float*, size_t) override {}
        void forecast_next(uint32_t layer, const float*, size_t, size_t, size_t, float*, size_t) override {
            if (seen.empty()) entered.set_value(), resume.get_future().wait();
            seen.push_back(layer);
        }
    };
    Tier t(4096, 1, 0, [] { return std::optional<size_t>(size_t(1) << 20); }, reads());
    const size_t stride[3] = {256, 256, 256};
    for (size_t l = 0; l < Tier::kBacklog + 2; ++l) t.add_layer(8, 1, stride, {}, {});
    auto owned = std::make_unique<Probe>();
    Probe& probe = *owned;
    std::future<void> entered = probe.entered.get_future();
    t.predictor(std::move(owned));
    float rows[1] = {11};
    // The checks while the planner waits are kept until it is let go, since a throw there would leave it waiting.
    const bool first = t.lend(0);
    t.ahead([] {}, 1, 0, rows, 1, 1, 1);
    entered.wait();
    const bool refused = !t.lend(0) && t.counts().lent_busy == 1;
    bool others = true;
    for (uint32_t l = 1; l <= Tier::kBacklog + 1; ++l) {
        others = others && t.lend(l);
        t.ahead([] {}, 1, l, rows, 1, 1, 1);
    }
    const bool dropped = t.counts().stale == 1 && t.lend(1);
    probe.resume.set_value();
    t.settle();
    require(first && others, "a layer's rows buffer was not lent to its first forecast");
    require(refused, "a layer's rows buffer was lent again while the planner had yet to read it");
    require(dropped, "a forecast dropped unread kept its layer's rows buffer lent");
    require(probe.seen.size() == Tier::kBacklog + 1 && t.lend(0), "the planner's forecast did not give its layer's rows buffer back");
}

// A step is forecast only where that can serve: not while every expert is on a card or in host memory, but once one is in its file alone again, or where the planner guesses experts of the next layer for a copy ahead.
void forecast_only_where_it_serves(const Fixture& f) {
    std::optional<size_t> room = (100 + 64) * frame();
    Tier tier(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 100 * frame(), [&] { return room; }, reads());
    for (int l = 0; l < 2; ++l) tier.add_layer(kExperts, 2, kStride, {3}, {});
    const auto lent = [&](uint32_t layer) {
        if (!tier.lend(layer)) return false;
        const float h[4] = {4, 3, 2, 1};
        tier.ahead([] {}, 1, layer, h, 1, 4, 4);
        tier.settle();
        return true;
    };
    for (uint32_t l = 0; l < 2; ++l)
        for (uint32_t e = 0; e < kExperts; ++e) {
            if (e == 3) continue;
            require(lent(0), "a step was not forecast while an expert was in its file alone");
            warm_from(f, tier, l, e);
        }
    require(!lent(0) && !lent(1) && tier.counts().lent_busy == 0, "a step was forecast with every expert on a card or in host memory");
    tier.reseat(1, {});
    require(lent(0) && lent(1), "a step was not forecast once an expert had left the card for its file alone");
    warm_from(f, tier, 1, 3);
    require(!lent(0) && !lent(1), "a step was forecast with every expert on a card or in host memory again");
    // The planner's guess for the next layer comes from the same rows, and the last layer has none after it.
    tier.router(1, std::vector<float>(kExperts * 4, 0.0f), 4, {{}, {}, nullptr, 1});
    tier.guesses_to(1, [](Tier::Guess) {});
    require(lent(0) && !lent(1), "a step whose next layer is guessed was not forecast, or one with none after it was");
    tier.guesses_to(1, {});
    require(!lent(0), "a step was forecast for a layer nothing copies for any more");
    room = 90 * frame();
    tier.refresh(true);
    require(tier.counts().filled < 2 * kExperts - 1 && lent(0), "a tier that gave frames back forecast no step");
}

// Names one expert of layer 1 at a probability of the test's.
struct OneName final : backend::ExpertPredictor {
    uint32_t e = 0;
    float q = 0;
    void forecast(uint32_t, uint32_t to, const float*, size_t, size_t, size_t, float* p, size_t) override {
        if (to == 1) p[e] = q;
    }
};

// A forecast's probability is weighed as the picks it would have brought: an expert picked at an eighth of 800 tokens gives its frame to one forecast at a half and not to one forecast at a tenth.
// A forecast below an expert's own picks leaves its need as it is, and one above keeps its frame until its step.
void forecast_weighs_as_picks(const Fixture& f) {
    format::ReadQueue q(format::ReadQueue::kDemand, format::ReadQueue::kPrompt, format::ReadQueue::kPiece, true, 16);
    Tier tier(kStride[0] + kStride[1] + kStride[2], 1, 0, [] { return std::optional<size_t>(4 * frame()); }, q);
    tier.add_layer(kExperts, 2, kStride, {}, {});
    tier.add_layer(kExperts, 2, kStride, {0}, {});
    std::vector<float> router(kExperts * kExperts, 0.0f);
    for (size_t e = 0; e < kExperts; ++e) router[e * kExperts + e] = 1;
    tier.router(1, router, kExperts, {});
    warm_from(f, tier, 1, 3);
    // Two passes in flight that never come to layer 1, so what each forecast for it counts until its next forecast or its step there.
    tier.begin_pass(1, false), tier.begin_pass(2, false);
    const auto step = [&](uint32_t layer, uint32_t e, uint64_t pass = 1) {
        std::vector<float> h(kExperts, 0.0f);
        h[e] = 1;
        tier.count(layer, {e});
        tier.plan(layer, h.data(), 1, kExperts, 1, pass);
        tier.settle();
    };
    // Without a source nothing is read ahead, so these tokens only count picks.
    for (int t = 0; t < 800; ++t) tier.tick(2 * Tier::kPick), step(1, t % 8 ? 0 : 3);
    Reader r(f, &tier);
    const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    tier.source(1, file, at);
    auto owned = std::make_unique<OneName>();
    OneName& name = *owned;
    tier.predictor(std::move(owned));
    const auto forecast = [&](uint32_t e, float p, uint64_t pass) { name.e = e, name.q = p, step(0, 0, pass); };
    forecast(9, 0.1f, 2);
    require(tier.holds(1, 3) && tier.counts().ahead_reads == 0, "a forecast at a tenth took the frame of an expert picked at an eighth of the tokens");
    forecast(3, 0.01f, 1), forecast(9, 0.1f, 2);
    require(tier.holds(1, 3) && tier.counts().ahead_reads == 0, "a low forecast lowered its expert's need");
    forecast(3, 0.9f, 1), forecast(9, 0.5f, 2);
    require(tier.holds(1, 3) && tier.counts().ahead_reads == 0, "a forecast expert lost its frame to a less probable one");
    step(1, 0);
    forecast(9, 0.5f, 2);
    require(tier.holds(1, 9) && !tier.holds(1, 3) && tier.counts().ahead_reads == 1, "a forecast at a half did not outweigh an eighth of the tokens' picks");
}

// A frame read ahead that no pull has used ranks by its need like any other: a likelier forecast takes it, not the frame of an expert picked more often than either is likely.
void unread_frame_ranks_by_need(const Fixture& f) {
    format::ReadQueue q(format::ReadQueue::kDemand, format::ReadQueue::kPrompt, format::ReadQueue::kPiece, true, 16);
    Tier tier(kStride[0] + kStride[1] + kStride[2], 16, 0, [] { return std::optional<size_t>(16 * frame()); }, q);
    std::vector<float> router(kExperts * kExperts, 0.0f);
    for (size_t e = 0; e < kExperts; ++e) router[e * kExperts + e] = 1;
    for (uint32_t l = 0; l < 3; ++l) tier.add_layer(kExperts, 2, kStride, {}, {});
    for (uint32_t l = 1; l < 3; ++l) tier.router(l, router, kExperts, {});
    for (uint32_t e = 0; e < 15; ++e) warm_from(f, tier, 1 + e / 8, e % 8);
    tier.begin_pass(1, false), tier.begin_pass(2, false);
    const auto step = [&](uint32_t layer, uint32_t e, uint64_t pass) {
        std::vector<float> h(kExperts, 0.0f);
        h[e] = 1;
        tier.count(layer, {e});
        tier.plan(layer, h.data(), 1, kExperts, 1, pass);
        tier.settle();
    };
    // Without a source nothing is read ahead, so these tokens only count picks, about an eighth and a seventh of them an expert.
    for (uint32_t t = 0; t < 700; ++t) tier.tick(Tier::kPick), step(1, t % 8, 1), step(2, t % 7, 1);
    Reader r(f, &tier);
    const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    tier.source(1, file, at);
    auto owned = std::make_unique<OneName>();
    OneName& name = *owned;
    tier.predictor(std::move(owned));
    name.e = 9, name.q = 0.03f, step(0, 0, 1);
    require(tier.holds(1, 9) && tier.counts().ahead_reads == 1, "a forecast was not read into the free frame");
    name.e = 10, name.q = 0.08f, step(0, 0, 2);
    require(tier.holds(1, 10) && !tier.holds(1, 9) && tier.counts().ahead_outbid == 1, "a frame read ahead kept its place before a likelier forecast");
    for (uint32_t e = 0; e < 15; ++e) require(tier.holds(1 + e / 8, e % 8), "a forecast took the frame of an expert picked more often than it is likely");
}

// At its layer's step a read ahead of an expert the step picked keeps its frame until the pull, so the forecasts made from that step take those of experts picked far more often; one the step did not pick goes first.
void picked_read_ahead_waits_for_its_pull(const Fixture& f, bool picked) {
    struct Name final : backend::ExpertPredictor {
        uint32_t layer = 0, e = 0;
        void forecast(uint32_t, uint32_t to, const float*, size_t, size_t, size_t, float* p, size_t) override {
            if (to == layer) p[e] = 0.9f;
        }
    };
    format::ReadQueue q(format::ReadQueue::kDemand, format::ReadQueue::kPrompt, format::ReadQueue::kPiece, true, 16);
    Tier tier(kStride[0] + kStride[1] + kStride[2], 16, 0, [] { return std::optional<size_t>(16 * frame()); }, q);
    std::vector<float> router(kExperts * kExperts, 0.0f);
    for (size_t e = 0; e < kExperts; ++e) router[e * kExperts + e] = 1;
    for (uint32_t l = 0; l < 3; ++l) tier.add_layer(kExperts, 2, kStride, {}, {});
    for (uint32_t l = 1; l < 3; ++l) tier.router(l, router, kExperts, {});
    for (uint32_t e = 0; e < 15; ++e) warm_from(f, tier, 1 + e / 8, e % 8);
    tier.begin_pass(1, false);
    const auto step = [&](uint32_t layer, uint32_t e) {
        std::vector<float> h(kExperts, 0.0f);
        h[e] = 1;
        tier.count(layer, {e});
        tier.plan(layer, h.data(), 1, kExperts, 1, 1);
        tier.settle();
    };
    // Without a source nothing is read ahead, so these tokens only count picks.
    for (uint32_t t = 0; t < 700; ++t) tier.tick(Tier::kPick), step(1, t % 8), step(2, t % 7);
    Reader r(f, &tier);
    const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    tier.source(1, file, at), tier.source(2, file, at);
    auto owned = std::make_unique<Name>();
    Name& name = *owned;
    tier.predictor(std::move(owned));
    // Expert 6 is what the routers name from these rows, and both layers hold it.
    name.layer = 1, name.e = 9, step(0, 6);
    require(tier.holds(1, 9) && tier.counts().ahead_reads == 1 && tier.counts().evicted == 0, "a likely forecast was not read into the free frame");
    // Layer 1's step comes and its own forecast reads expert 10 of layer 2, before the pull of what layer 1 picked.
    name.layer = 2, name.e = 10, step(1, picked ? 9 : 6);
    require(tier.holds(2, 10) && (tier.holds(1, 9) != nullptr) == picked, picked ? "a read ahead that its step picked lost its frame before its pull" : "a read ahead that its step did not pick kept its frame");
}

// Where waves copy slots back, a forecast's read takes the frame of an expert also on a card before any one copy, however needed, a one copy only below its own need, and none of a layer a prompt pass comes to.
void forecast_takes_second_copy_first(const Fixture& f) {
    format::ReadQueue q(format::ReadQueue::kDemand, format::ReadQueue::kPrompt, format::ReadQueue::kPiece, true, 32);
    Tier tier(kStride[0] + kStride[1] + kStride[2], 2, 0, [] { return std::optional<size_t>(4 * frame()); }, q);
    tier.add_layer(kExperts, 2, kStride, {}, {});
    tier.add_layer(kExperts, 2, kStride, {0}, {});
    std::vector<float> router(kExperts * kExperts, 0.0f);
    for (size_t e = 0; e < kExperts; ++e) router[e * kExperts + e] = 1;
    tier.router(1, router, kExperts, {});
    warm_from(f, tier, 1, 0), warm_from(f, tier, 1, 3);
    Tier::Use none[1];
    tier.take(1, nullptr, 0, none, {0, true});
    tier.begin_pass(1, false), tier.begin_pass(2, false);
    const auto step = [&](uint32_t layer, uint32_t e, uint64_t pass = 1) {
        std::vector<float> h(kExperts, 0.0f);
        h[e] = 1;
        tier.count(layer, {e});
        tier.plan(layer, h.data(), 1, kExperts, 1, pass);
        tier.settle();
    };
    for (int t = 0; t < 800; ++t) tier.tick(2 * Tier::kPick), step(1, t % 8 ? 0 : 3);
    Reader r(f, &tier);
    const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    tier.source(1, file, at);
    auto owned = std::make_unique<OneName>();
    OneName& name = *owned;
    tier.predictor(std::move(owned));
    const auto forecast = [&](uint32_t e, float p, uint64_t pass) { name.e = e, name.q = p, step(0, 0, pass); };
    tier.begin_pass(7, true), tier.wave_queued(7);
    forecast(9, 0.1f, 1);
    require(tier.holds(1, 0) && tier.holds(1, 3) && tier.counts().ahead_reads == 0 && tier.counts().ahead_full == 1, "a forecast's read took a frame of a layer a prompt pass comes to");
    tier.wave_filled(7, 0), tier.end_pass(7);
    forecast(9, 0.1f, 1);
    require(tier.holds(1, 9) && tier.holds(1, 3) && !tier.holds(1, 0) && tier.counts().ahead_reads == 1, "a forecast's read did not take the frame of the expert on a card first");
    forecast(10, 0.1f, 2);
    require(tier.holds(1, 3) && tier.counts().ahead_reads == 1 && tier.counts().ahead_full == 2, "a forecast at a tenth took a one copy picked at an eighth of the tokens");
    forecast(10, 0.12f, 2);
    require(tier.holds(1, 10) && tier.holds(1, 3) && !tier.holds(1, 9), "a more probable forecast did not take the least needed frame");
    // The read ahead of 9 went unused, so a reply's pull of 0, which it pushed out, counts against it, once.
    const auto pull = [&](uint32_t e, uint32_t reply) {
        uint32_t pairs[2] = {1u << 16 | e, reply};
        Tier::Use u[1];
        tier.take(1, pairs, 1, u, {0, true});
        tier.done(u, 1, true);
        for (uint8_t* b : {u[0].back})
            if (b) tier.release(&b, 1);
        return tier.counts().ahead_regret;
    };
    require(pull(0, 0) == 0 && pull(0, 1) == 1 && pull(0, 1) == 1, "a pull of an expert that an unused read ahead pushed out was not counted once");
}

// A layer's step ends the forecasts made for it: a read ahead of an expert it did not pick is dropped before its pieces start, and its frame is free again.
void step_ends_its_forecasts(const Fixture& f) {
    format::ReadQueue q(1, 1, format::ReadQueue::kPiece, true, 2);
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, q);
    tier.add_layer(kExperts, 2, kStride, {}, {});
    tier.add_layer(kExperts, 2, kStride, {0}, {});
    tier.router(1, std::vector<float>(kExperts, 0.0f), 1, {});
    Reader r(f, &tier);
    const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    tier.source(1, file, at);
    auto owned = std::make_unique<OneName>();
    owned->e = 9, owned->q = 1.0f;
    tier.predictor(std::move(owned));
    // Both threads of the reads ahead are held in a read's end, so the forecast's read stays queued.
    std::promise<void> go;
    std::vector<uint8_t> one(2 * 64);
    const std::shared_future<void> gone = go.get_future().share();
    format::ReadQueue::Id held[2];
    for (size_t i = 0; i < 2; ++i) held[i] = q.submit(format::ReadQueue::Class::forecast, r.file, 64 * i, one.data() + 64 * i, 64, [gone](bool) { gone.wait(); });
    const float h[1] = {1};
    tier.begin_pass(1, false);
    tier.plan(0, h, 1, 1, 1, 1);
    const bool queued = tier.counts().ahead_reads == 1 && tier.counts().used == 1;
    // Layer 1's router picks expert 0, which its card holds.
    tier.plan(1, h, 1, 1, 1, 1);
    const bool dropped = q.counts().dropped == kStride[0] + kStride[1] + kStride[2] && tier.counts().used == 0;
    go.set_value();
    for (const format::ReadQueue::Id id : held) q.wait(id);
    tier.settle();
    require(queued, "a certain forecast's expert was not queued to be read ahead");
    require(dropped, "a read ahead of an expert its step did not pick went on");
}

// A forecast's sources are joined before a read is given up: an expert that one source names no more and another names in its place keeps its read, whichever source comes first.
void sources_join_before_a_cancel(const Fixture& f, bool first) {
    struct Turn final : backend::ExpertPredictor {
        bool named = false;
        void forecast(uint32_t, uint32_t to, const float*, size_t, size_t, size_t, float* p, size_t) override {
            if (to == 1 && named) p[9] = 1.0f;
        }
    };
    format::ReadQueue q(1, 1, format::ReadQueue::kPiece, true, 2);
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, q);
    for (int l = 0; l < 2; ++l) tier.add_layer(kExperts, 2, kStride, {0}, {});
    Reader r(f, &tier);
    const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    tier.source(1, file, at);
    Turn* turn[2];
    for (Turn*& t : turn) {
        auto owned = std::make_unique<Turn>();
        t = owned.get();
        tier.predictor(std::move(owned));
    }
    std::promise<void> go;
    std::vector<uint8_t> one(2 * 64);
    const std::shared_future<void> gone = go.get_future().share();
    format::ReadQueue::Id held[2];
    for (size_t i = 0; i < 2; ++i) held[i] = q.submit(format::ReadQueue::Class::forecast, r.file, 64 * i, one.data() + 64 * i, 64, [gone](bool) { gone.wait(); });
    const float h[1] = {1};
    const auto follow = tier.begin_pass(1, false);
    turn[!first]->named = true;
    tier.plan(0, h, 1, 1, 1, 1);
    const bool queued = tier.counts().ahead_reads == 1;
    turn[!first]->named = false, turn[first]->named = true;
    tier.plan(0, h, 1, 1, 1, 1);
    const bool kept = !q.counts().dropped && tier.counts().ahead_reads == 1;
    go.set_value();
    for (const format::ReadQueue::Id id : held) q.wait(id);
    tier.settle();
    require(queued, "a certain forecast's expert was not queued to be read ahead");
    require(kept && tier.holds(1, 9), "an expert that another source of the same forecast names lost its read");
}

// An expert named again while its cancelled read still ends is read ahead after all, wherever in the read the cancel fell.
void named_again_while_cancelled(const Fixture& f) {
    format::ReadQueue q(1, 1, 256, true, 2);
    const std::vector<float> none(kExperts, 0.0f);
    std::vector<float> p = none;
    p[9] = 1;
    size_t lost = 0, again = 0;
    uint64_t bytes = 0, vain = 0;
    for (uint64_t pass = 1; pass <= 400; ++pass) {
        Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, q);
        for (int l = 0; l < 2; ++l) tier.add_layer(kExperts, 2, kStride, {0}, {});
        Reader r(f, &tier);
        const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
        const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
        tier.source(1, file, at);
        const auto follow = tier.begin_pass(pass, false);
        tier.foresee(1, {pass}, {{7, p}});
        // Half of the passes drop the name once the first stack and some of the second have landed.
        const uint64_t until = pass % 2 ? 0 : bytes + kStride[0] + 256;
        for (uint64_t i = 0; i < pass % 40; ++i) std::this_thread::yield();
        while (q.counts().bytes[size_t(format::ReadQueue::Class::forecast)] < until) {}
        tier.foresee(1, {pass}, {{7, none}});
        tier.foresee(1, {pass}, {{7, p}});
        tier.settle();
        bytes = q.counts().bytes[size_t(format::ReadQueue::Class::forecast)];
        if (const uint8_t* saved = tier.holds(1, 9)) require(f.same(saved, 9), "an expert named again has the wrong bytes");
        else ++lost;
        again += tier.counts().ahead_again, vain += tier.counts().landed_vain;
    }
    // A stack that had landed is not read again, so only the pieces of a stack given up part way are read twice.
    const format::ReadQueue::Counts n = q.counts();
    const uint64_t whole = 400 * uint64_t(kStride[0] + kStride[1] + kStride[2]), read = n.bytes[size_t(format::ReadQueue::Class::forecast)];
    vain += n.vain;
    require(again && read == whole + vain, "a read begun again read a stack that had landed: " + std::to_string(read) + " bytes for " + std::to_string(whole) + " and " + std::to_string(vain) + " in vain, " + std::to_string(again) + " begun again");
    require(!lost, "an expert named again as its cancelled read ended was not read in " + std::to_string(lost) + " of 400 passes");
}

// A read ahead that is cancelled has pushed an expert out in vain: a pull that reads that one again counts it, and a later forecast in the same frame is not charged with it.
void cancelled_read_settles_what_it_pushed_out(const Fixture& f) {
    format::ReadQueue q(1, 1, format::ReadQueue::kPiece, true, 2);
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(1 * frame()); }, q);
    for (int l = 0; l < 2; ++l) tier.add_layer(kExperts, 2, kStride, {0}, {});
    Reader r(f, &tier);
    const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    tier.source(1, file, at);
    const auto follow = tier.begin_pass(1, false);
    r.copy(Wave{{1, 5}}, 0, true, 1);
    require(tier.holds(1, 5), "a reply's pull kept no frame");
    std::promise<void> go;
    std::vector<uint8_t> one(2 * 64);
    const std::shared_future<void> gone = go.get_future().share();
    format::ReadQueue::Id held[2];
    for (size_t i = 0; i < 2; ++i) held[i] = q.submit(format::ReadQueue::Class::forecast, r.file, 64 * i, one.data() + 64 * i, 64, [gone](bool) { gone.wait(); });
    const float h[1] = {1};
    const auto next = tier.begin_pass(2, false, {1});
    std::vector<float> p(kExperts, 0.0f);
    // The layer's one step so far picked expert 5 for certain, so only a step more lets a name outrank it.
    tier.tick(Tier::kPick);
    tier.plan(1, h, 1, 1, 1, 1);
    p[9] = 1;
    tier.foresee(1, {2}, {{7, p}});
    const bool pushed = tier.counts().ahead_reads == 1 && !tier.holds(1, 5);
    tier.foresee(1, {2}, {{7, std::vector<float>(kExperts, 0.0f)}});
    go.set_value();
    for (const format::ReadQueue::Id id : held) q.wait(id);
    tier.settle();
    require(pushed, "a certain name did not take the frame of a less needed expert");
    require(tier.counts().ahead_cut == 1 && !tier.counts().ahead_regret, "a read ahead nothing names went on");
    r.copy(Wave{{1, 5}}, 0, true, 1);
    require(tier.counts().ahead_regret == 1, "an expert that a cancelled read pushed out was read again uncounted");
}

// What is forecast for the next token of a pass goes to every pass that goes on from it, whatever steps other requests take in between, and ends once no reply of it is still to go on.
// A read ahead that no name keeps any more is cancelled, which is what the frames in use show, since the queue's threads are held.
void next_names_follow_their_replies(const Fixture& f) {
    format::ReadQueue q(1, 1, format::ReadQueue::kPiece, true, 2);
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, q);
    for (int l = 0; l < 2; ++l) tier.add_layer(kExperts, 2, kStride, {0}, {});
    tier.router(1, std::vector<float>(kExperts, 0.0f), 1, {});
    Reader r(f, &tier);
    const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    tier.source(1, file, at);
    std::promise<void> go;
    std::vector<uint8_t> one(2 * 64);
    const std::shared_future<void> gone = go.get_future().share();
    format::ReadQueue::Id held[2];
    for (size_t i = 0; i < 2; ++i) held[i] = q.submit(format::ReadQueue::Class::forecast, r.file, 64 * i, one.data() + 64 * i, 64, [gone](bool) { gone.wait(); });
    std::string failed;
    const auto reads = [&](size_t n, const char* what) {
        if (failed.empty() && tier.counts().used != n) failed = what;
    };
    const auto next = [&](uint64_t pass) {
        std::vector<float> p(kExperts, 0.0f);
        p[9] = 1;
        tier.foresee(1, {pass, true}, {{7, p}});
    };
    // Layer 1's step of a pass, whose router picks expert 0, which its card holds.
    const float h[1] = {1};
    const auto step = [&](uint64_t pass) { tier.come(pass, 1), tier.plan(1, h, 1, 1, 1, pass), tier.end_pass(pass); };
    std::shared_ptr<const Tier::Follow> x = tier.begin_pass(1, false), y = x;
    next(1), reads(1, "a name for the next token was not read ahead");
    tier.begin_pass(2, false), step(2), reads(1, "another request's step ended the names of a pass's next token");
    tier.end_pass(1), reads(1, "a pass's end ended the names of its next token");
    // The two replies of pass 1 part: x goes on in pass 3 and y later in pass 4.
    x = tier.begin_pass(3, false, {1});
    step(3), reads(1, "the names ended with the first of two replies that part");
    y = tier.begin_pass(4, false, {1}), reads(1, "the names ended as the last reply went on");
    step(4), reads(0, "the names outlived the step of the last pass that went on");
    next(3), reads(1, "a name for the next token of a parted reply was not read ahead");
    x.reset(), reads(0, "the names outlived the one reply that could go on");
    const uint64_t late = tier.counts().told_late;
    next(3), reads(0, "an ended reply's next token was read for");
    if (failed.empty() && tier.counts().told_late != late + 1) failed = "a name for no step was not counted";
    // Pass 5 begins before the planner has forecast from pass 4, so the names go straight to it.
    y = tier.begin_pass(5, false, {4});
    next(4), reads(1, "names made after the next pass began did not reach it");
    step(5), reads(0, "late names outlived their step");
    y = tier.begin_pass(6, false, {5}), next(6), reads(1, "a name of the last pass was not read ahead");
    tier.end_holds(6), reads(0, "a cancelled pass's names for its next token went on");
    go.set_value();
    for (const format::ReadQueue::Id id : held) q.wait(id);
    tier.settle();
    require(failed.empty(), failed);
}

// Three layers whose last two a route head forecasts, none of their experts on a card, with frames for `frames` experts.
struct Headed {
    Streamed s;
    std::vector<float> o = std::vector<float>(kExperts);
    Headed(const Fixture& f, size_t frames, bool ranked = false) : s(f, 3, frames, {0, 1, 2}, 0, ranked) {
        for (uint32_t l = 0; l < 3; ++l) s.tier.reseat(l, {});
    }
    // The head's logits of `layer` for pass `pass`: those named, and no other expert.
    void name(uint32_t layer, uint64_t pass, std::initializer_list<std::pair<uint32_t, float>> named, bool joined = false) {
        std::fill(o.begin(), o.end(), -20.0f);
        for (const auto& [e, v] : named) o[e] = v;
        require(s.tier.lend_head(layer), "a layer's logits buffer was not lent");
        s.tier.ahead_head([] {}, pass, layer, o.data(), joined);
        s.tier.settle();
    }
    // A pull of one expert by a wave of `pass`, and whether a frame served it.
    bool pull(uint32_t layer, uint64_t pass, uint32_t e, bool reply = true) {
        const Wave w({{0, e}}, reply);
        Tier::Use u[1];
        s.tier.tick(Tier::kPick);
        s.tier.take(layer, w.pairs.data(), 1, u, {pass});
        while (s.tier.await(u, 1, [] { return false; })) {}
        const bool there = u[0].frame && !u[0].fill;
        s.tier.done(u, 1, true);
        s.tier.reseat(layer, {});
        return there;
    }
};

// A route head's logits of a coming step read its likely experts from the file, for a reply's row and a prompt's rows, with one logits buffer lent at a time and none read for a step already come.
void route_head_reads_ahead(const Fixture& f) {
    for (const bool prompt : {false, true}) {
        Headed h(f, 8);
        Tier& tier = h.s.tier;
        const auto one = tier.begin_pass(1, prompt), two = tier.begin_pass(2, prompt);
        h.name(1, 1, {{3, 20.0f}, {5, 20.0f}}, prompt);
        Tier::Counts c = tier.counts();
        require(c.head_forecasts == 1 && c.head_reads == 2 && c.ahead_reads == 2 && c.head_late == 0, "a route head's two named experts were not read ahead");
        require(tier.holds(1, 3) && tier.holds(1, 5) && !tier.holds(1, 4) && !tier.holds(0, 3), "a route head's reads ahead are not its layer's named experts");
        require(h.pull(1, 1, 3, !prompt) && tier.counts().head_used == 1, "the step's pull did not use the route head's read");
        require(!h.pull(1, 1, 4, !prompt), "an expert the head had not named was in a frame");
        const uint64_t* const served = (c = tier.counts()).head_served[prompt];
        require(served[0] == 1 && served[1] == 0 && served[2] == 0 && served[3] == 1, "what served the pulls of named and other experts was not counted");
        require(tier.lend_head(1) && tier.lend_head(1, true), "the planner did not give the logits buffer back, or a held pass's last step had none of its own");
        require(!tier.lend_head(1) && tier.counts().head_busy == 1, "a logits buffer was lent twice");
        // The pass comes to the layer before the logits do.
        tier.ahead_head([&] { tier.come(2, 1); }, 2, 1, h.o.data(), prompt);
        tier.settle();
        require(tier.counts().head_late == 1 && tier.counts().head_reads == 2, "a route head's logits after their step were read ahead for");
    }
}

// For a pass the prompt's stream serves a route head orders the stream and starts no read of its own.
void route_head_orders_stream(const Fixture& f) {
    Headed h(f, 1, true);
    Tier& tier = h.s.tier;
    const auto follow = tier.begin_pass(7, true);
    // The one frame is taken by a pull until the names are there; by need alone the last expert would be the stream's first.
    const Wave w{{0, 0}};
    Tier::Use u[1];
    tier.take(0, w.pairs.data(), 1, u, {7});
    tier.expect(7);
    h.name(0, 7, {{2, 20.0f}}, true);
    require(tier.counts().head_late == 1, "a layer the pass had come to took names");
    h.name(1, 7, {{2, 20.0f}}, true);
    const Tier::Counts c = tier.counts();
    require(c.head_streamed == 1 && c.head_reads == 0 && c.ahead_reads == 0, "a route head read ahead itself for a pass the prompt's stream serves");
    tier.done(u, 1, true);
    tier.close(7, 0);
    h.s.settle();
    require(tier.holds(1, 2) && !tier.holds(1, kExperts - 1), "the stream did not read first what the route head named");
}

// Two passes past a route head's layer before either comes to the layer it forecasts keep their own names there until their own steps, whichever comes first, and an ended pass's names go with it.
void route_head_two_passes(const Fixture& f) {
    for (const bool overtaken : {false, true}) {
        const std::string what = overtaken ? "a pass that overtook another" : "the first of two passes";
        Headed h(f, 3);
        Tier& tier = h.s.tier;
        const auto one = tier.begin_pass(1, false), two = tier.begin_pass(2, false);
        h.name(1, 1, {{3, 20.0f}}), h.name(1, 2, {{5, 20.0f}});
        const uint64_t first = overtaken ? 2 : 1, second = 3 - first;
        const uint32_t names[3] = {0, 3, 5};
        require(h.pull(1, first, names[first]), what + " did not find the expert named for it");
        tier.come(first, 2);
        // The step of the first is over; another layer's pulls want every frame the tier has.
        for (uint32_t i = 0; i < 6; ++i) h.pull(0, 0, 9 + i % 3);
        require(tier.holds(1, names[second]) != nullptr, what + " ended the wait of the other's expert with its own step");
        require(h.pull(1, second, names[second]), "the later pass did not find the expert named for it");
        tier.come(second, 2);
        const Tier::Counts c = tier.counts();
        require(c.head_served[0][0] == 2 && c.head_used == 2 && c.head_served[0][3] == 0, "the two passes' pulls were not served by their own names");
        const auto three = tier.begin_pass(3, false);
        h.name(1, 3, {{7, 20.0f}});
        require(tier.holds(1, 7) != nullptr, "a third pass's name was not read ahead");
        tier.end_holds(3);
        for (uint32_t i = 0; i < 6; ++i) h.pull(0, 0, 9 + i % 3);
        require(!tier.holds(1, 7), "an ended pass's name still kept its frame");
    }
}

// A device whose copies back land late: each reads its slot only when its wave lands, and its frame is spoiled until then.
struct LateDevice final : backend::CpuBackend {
    struct Back {
        uint32_t slot;
        uint8_t* to;
    };
    std::vector<uint8_t> slots[3];
    std::vector<Back> asked;  // the last wave's
    std::shared_ptr<void> pin_frame(void* memory, size_t) override {
        return std::shared_ptr<void>(memory, [](void*) {});
    }
    bool queue_expert_slots(const backend::ExpertSlots&, const uint32_t* from, uint8_t* const* dst, const backend::ExpertShape* const*, size_t n, backend::Ticket) override {
        for (size_t p = 0; p < n; ++p) std::memset(dst[p], 0xC3, backend::ExpertShape(kStride).end), asked.push_back({from[p], dst[p]});
        return true;
    }
};

// Random waves of two layers that lend each other slots of one pool, up to three open at once, whose copies back land late and in order (issue 2286).
// Every pull, every frame the tier gives out and every slot is compared whole with the file, so a frame given out before its copy landed, or a copy under another expert's name, fails.
void late_copies_back_hold_the_file(const Fixture& f) {
    constexpr uint32_t kSlots = 10, kNone = ~0u;
    const backend::ExpertShape shape(kStride);
    uint32_t x = 20261227;
    const auto next = [&x] { return x = x * 1664525u + 1013904223u, x >> 8; };
    Tier t(shape.end, 2 * kExperts, 0, [] { return std::optional<size_t>(9 * frame()); }, reads());
    const std::vector<double> even(kExperts, 1.0);
    t.add_layer(kExperts, 5, shape, {}, of_rows(even), 0, {0, 1, 2, 3, 4}), t.add_layer(kExperts, 5, shape, {}, of_rows(even), 0, {5, 6, 7, 8, 9});
    LateDevice dev;
    require(place(t, dev), "the late device registers no frames");
    for (int i = 0; i < 3; ++i) dev.slots[i].resize(kSlots * kStride[i]);
    const auto right = [&](const uint8_t* p, uint32_t l, uint32_t e, int i) { return !std::memcmp(p, f.bytes.data() + f.at(int(l), i) + e * kStride[i], kStride[i]); };
    struct Fill {
        uint32_t slot, layer, expert;
    };
    struct Open {
        std::unique_ptr<Reader> r;
        std::vector<LateDevice::Back> backs;
        std::vector<Fill> fills;
    };
    std::deque<Open> open;
    std::vector<std::unique_ptr<Reader>> idle;  // of the waves that landed, for the next: a new one a wave costs its threads and 1 MB of ring
    std::vector<Fill> in(kSlots, Fill{kNone, 0, 0});  // what each slot holds on the device
    const backend::ExpertSlots none;
    std::vector<uint8_t> backed(2 * kExperts, 0);     // the experts whose frame a copy back filled
    uint64_t landed = 0, beside = 0, again = 0, moved = 0, pass = 0;
    const auto frames_right = [&] {
        for (uint32_t l = 0; l < 2; ++l)
            for (uint32_t e = 0; e < kExperts; ++e)
                if (const uint8_t* const at = t.holds(l, e))
                    for (int i = 0; i < 3; ++i) require(right(at + shape.at[i], l, e, i), "a frame was given out without its expert's bytes, with " + std::to_string(open.size()) + " waves open");
    };
    const auto land = [&] {
        Open& o = open.front();
        for (const LateDevice::Back& b : o.backs)
            for (int i = 0; i < 3; ++i) std::memcpy(b.to + shape.at[i], dev.slots[i].data() + b.slot * kStride[i], kStride[i]);
        for (const LateDevice::Back& b : o.backs) backed[in[b.slot].layer * kExperts + in[b.slot].expert] = 1;
        for (size_t p = 0; p < o.fills.size(); ++p) {
            for (int i = 0; i < 3; ++i) std::memcpy(dev.slots[i].data() + o.fills[p].slot * kStride[i], o.r->ring[i].data() + p * kStride[i], kStride[i]);
            in[o.fills[p].slot] = o.fills[p];
        }
        landed += o.backs.size(), beside += open.size() > 1 ? o.backs.size() : 0;
        o.r->held.release();
        idle.push_back(std::move(o.r));
        open.pop_front();
        frames_right();
    };
    const auto wave = [&](uint32_t l) {
        Open o;
        std::vector<uint32_t> pairs;
        const std::vector<uint32_t> list = t.list(l);
        for (size_t p = 0, n = 1 + next() % 2; p < n; ++p) {
            const uint32_t s = list[next() % list.size()], e = next() % kExperts;
            const auto taken = [&](const Fill& q) { return q.slot == s || (q.layer == l && q.expert == e); };
            // A slot or an expert of a wave still open is no later wave's to take, as on the device.
            if (t.seated(l, e) || std::any_of(o.fills.begin(), o.fills.end(), taken) || std::any_of(open.begin(), open.end(), [&](const Open& w) { return std::any_of(w.fills.begin(), w.fills.end(), taken); })) continue;
            o.fills.push_back({s, l, e}), pairs.push_back(s << 16 | e), pairs.push_back(1);
            again += backed[l * kExperts + e] && t.holds(l, e), moved += in[s].slot != kNone && in[s].layer != l;
        }
        if (o.fills.empty()) return;
        if (idle.empty()) idle.push_back(std::make_unique<Reader>(f, &t));
        o.r = std::move(idle.back()), idle.pop_back();
        for (int i = 0; i < 3; ++i) std::memset(o.r->ring[i].data(), 0x5A, o.fills.size() * kStride[i]);
        for (const Fill& q : o.fills)
            if (!t.holds(l, q.expert)) backed[l * kExperts + q.expert] = 0;
        t.tick(Tier::kPick), t.pick(l, pairs.data(), o.fills.size());
        Ring::Source s = o.r->source(int(l), true, l);
        s.shape = shape, s.back = &dev, s.slots = &none, s.serial = t.serial(l);
        uint8_t* const to[3] = {o.r->ring[0].data(), o.r->ring[1].data(), o.r->ring[2].data()};
        dev.asked.clear();
        copy_wave(s, pairs.data(), o.fills.size(), to, 0, o.r->pool, o.r->held, o.r->paths);
        for (size_t p = 0; p < o.fills.size(); ++p)
            for (int i = 0; i < 3; ++i) require(right(to[i] + p * kStride[i], l, o.fills[p].expert, i), "a pull beside a late copy back brought other bytes");
        o.backs = dev.asked;
        open.push_back(std::move(o));
        frames_right();
    };
    for (int step = 0; step < 3000; ++step) {
        if (const uint32_t l = next() % 2; next() % 8 == 0 && !t.lend_to(++pass, l, 2, 2).empty()) {
            for (int w = 0; w < 3; ++w) wave(next() % 4 ? l : 1 - l);
            t.give_back(pass, l);
        } else wave(l);
        while (open.size() > next() % 4) land();
    }
    while (!open.empty()) land();
    for (const Fill& q : in)
        for (int i = 0; q.slot != kNone && i < 3; ++i) require(right(dev.slots[i].data() + q.slot * kStride[i], q.layer, q.expert, i), "a slot does not hold its expert's bytes");
    require(landed > 100 && beside > 50 && again > 20 && moved > 20, "the late copies back did not take every path: " + std::to_string(landed) + " landed, " + std::to_string(beside) + " beside an open wave, " + std::to_string(again) + " pulls of their frames, " + std::to_string(moved) + " pulls into another layer's slot");
    std::cout << "expert tier: " << landed << " late copies back, " << beside << " of them beside an open wave, " << again << " pulls from their frames, " << moved << " pulls into another layer's slot\n";
}

// Random waves of three layers in two pools over few frames, of replies and of held prompts whose stream reads ahead, with lends and returns between them and every read cut short (issue 2498).
// A device model copies each pull's bytes where its entry word says, at once or, from a frame, as late as the frame is released, and every byte of each slot is compared with the file as it lands and as a later wave reads it.
void random_slots_hold_the_file(const std::filesystem::path& dir) {
    constexpr size_t kLayers = 3, kOf = 12, kSlots = 5, kStart = 1312, stride[3] = {12288, 8192, 20480};
    constexpr size_t kLayer = kOf * (stride[0] + stride[1] + stride[2]);
    std::vector<uint8_t> bytes(kStart + kLayers * kLayer + 700);
    uint32_t x = 20261226;
    const auto next = [&x] { return x = x * 1664525u + 1013904223u, x >> 8; };
    for (uint8_t& b : bytes) b = uint8_t(next());
    const std::filesystem::path path = dir / "random-experts.bin";
    write_file(path, bytes);
    const auto at = [&](size_t l, int i) { return kStart + l * kLayer + kOf * (i > 0 ? stride[0] : 0) + kOf * (i > 1 ? stride[1] : 0); };
    std::unique_ptr<format::FileReader> file;
    try {
        file = std::make_unique<format::FileReader>(path.u8string(), true);
    } catch (const format::DirectUnavailable&) {
        file = std::make_unique<format::FileReader>(path.u8string());
    }
    CutReads cut(*file);
    const size_t phase[3] = {kStart, kStart, kStart};
    const backend::ExpertShape shape(stride, {}, phase);
    format::ReadQueue queue(4, 8, 2 * std::max(file->granule(), core::page_size()), false);
    const size_t most = 9 * Tier::whole_pages(shape.end);
    core::JobThreads pool{3};
    uint64_t in_frame = 0, in_ring = 0, late = 0;
    const auto right = [&](const uint8_t* p, uint32_t l, uint32_t e, int i) { return !std::memcmp(p, bytes.data() + at(l, i) + e * stride[i], stride[i]); };
    for (const bool in_place : {false, true}) {
        Tier tier{shape.end, kLayers * kOf, 0, [most] { return std::optional<size_t>(most); }, queue};
        const format::FileReader* const files[3] = {file.get(), file.get(), file.get()};
        for (uint32_t l = 0; l < kLayers; ++l) {
            tier.add_layer(kOf, kSlots, shape, {}, {}, l == 2 ? 0 : ~size_t(0));
            const uint64_t from[3] = {at(l, 0), at(l, 1), at(l, 2)};
            tier.source(l, files, from);
        }
        struct Reading {
            uint8_t* frame;
            uint32_t layer, expert;
        };
        std::vector<Reading> reading;  // the frames a device still reads
        const auto land = [&](size_t left) {
            while (reading.size() > left) {
                const Reading r = reading[next() % reading.size()];
                for (int i = 0; i < 3; ++i) require(right(r.frame + shape.at[i], r.layer, r.expert, i), "a frame lost its expert's bytes while a device read it");
                reading.erase(std::find_if(reading.begin(), reading.end(), [&](const Reading& o) { return o.frame == r.frame && o.layer == r.layer && o.expert == r.expert; }));
                tier.release(&r.frame, 1), ++late;
            }
        };
        std::vector<uint8_t> ring[3];
        for (int i = 0; i < 3; ++i) ring[i].resize(4 * stride[i]);
        uint8_t* const to[3] = {ring[0].data(), ring[1].data(), ring[2].data()};
        uint64_t pass = 0;
        const auto wave = [&](uint32_t l, uint64_t held, bool last) {
            Ring::Source s{};
            s.shape = shape, s.tier = &tier, s.tier_layer = l, s.pass = held, s.held = held != 0, s.close = last, s.one_row = s.reply = !held, s.serial = tier.serial(l);
            s.place = in_place && tier.registrar(typeid(int), [](void*, size_t) { return std::make_shared<int>(0); });
            for (int i = 0; i < 3; ++i) s.file[i] = file.get(), s.file_at[i] = at(l, i);
            std::vector<uint32_t> pairs, experts;
            for (size_t p = 0, n = 1 + next() % 4; p < n; ++p) {
                const uint32_t e = next() % kOf;
                if (std::find(experts.begin(), experts.end(), e) != experts.end()) continue;
                experts.push_back(e), pairs.push_back(uint32_t(experts.size() - 1) << 16 | e), pairs.push_back(held ? 0u : 1u);
            }
            for (int i = 0; i < 3; ++i) std::memset(ring[i].data(), 0x5A, ring[i].size());
            Ring::Held kept;
            Ring::Paths paths;
            copy_wave(s, pairs.data(), experts.size(), to, 0, pool, kept, paths);
            for (size_t p = 0; p < experts.size(); ++p) {
                const uint32_t word = pairs[2 * p + 1];
                const bool frame = (word & Ring::kInFrame) != 0;
                uint8_t* const f = frame ? tier.at(word & ~Ring::kInFrame) : nullptr;
                for (int i = 0; i < 3; ++i) require(right(frame ? f + shape.at[i] : to[i] + word * stride[i], l, experts[p], i), "a wave's pull was published without its expert's bytes");
                const auto came = tier.came(l, p, experts[p]);
                require(came && *came != Tier::Came::load && *came != Tier::Came::slot, "the tier does not say where a pull's bytes came from");
                if (frame) reading.push_back({f, l, experts[p]}), ++in_frame;
                else ++in_ring;
            }
            kept.frames.clear();
        };
        for (int step = 0; step < 400; ++step) {
            if (next() % 3) {
                wave(next() % kLayers, 0, false);
            } else {
                tier.begin_pass(++pass, true);
                tier.expect(pass);
                std::vector<uint32_t> lent;
                for (uint32_t l = 0; l < kLayers; ++l) {
                    if (next() % 2 && !tier.lend_to(pass, l, 2, 1).empty()) lent.push_back(l);
                    for (size_t w = 0, n = 1 + next() % 3; w < n; ++w) wave(l, pass, w + 1 == n);
                    tier.close(pass, l);
                    if (next() % 4 == 0) wave(next() % kLayers, 0, false);
                    land(3);
                }
                for (const uint32_t l : lent) tier.give_back(pass, l);
                tier.end_pass(pass);
            }
            land(next() % 4);
        }
        land(0);
        // What stayed in the tier is whole too.
        for (uint32_t l = 0; l < kLayers; ++l)
            for (uint32_t e = 0; e < kOf; ++e)
                if (const uint8_t* const f = tier.holds(l, e))
                    for (int i = 0; i < 3; ++i) require(right(f + shape.at[i], l, e, i), "a frame of the tier does not hold its expert's bytes");
    }
    require(cut.cuts > 1000 && in_ring && in_frame && late, "the random waves did not take every path: " + std::to_string(cut.cuts) + " cuts, " + std::to_string(in_ring) + " pulls from the ring, " + std::to_string(in_frame) + " in frames, " + std::to_string(late) + " released late");
    // The pull with no tier, from the host's own reads.
    format::FileReader plain(path.u8string());
    CutReads some(plain);
    Ring::Source s{};
    s.shape = shape;
    for (int i = 0; i < 3; ++i) s.file[i] = &plain, s.file_at[i] = at(1, i);
    std::vector<uint8_t> got(stride[2]);
    for (int round = 0; round < 8; ++round)
        for (int i = 0; i < 3; ++i)
            for (size_t e = 0; e < kOf; ++e) {
                Ring::copy_expert(s, size_t(i), e, 0, got.data(), stride[i]);
                require(right(got.data(), 1, uint32_t(e), i), "an expert read in cut pieces is not its file's bytes");
            }
    require(some.cuts > 100, "copy_expert's reads were not cut short");
    std::cout << "expert tier: random waves read " << (file->direct() ? "around the file cache on a granule of " + std::to_string(file->granule()) + " bytes" : "through the file cache") << "\n";
}

// A group's members' shares of one expert (backend::ExpertShape): a down matrix cut by columns and a gate and an up cut by rows, at widths 1, 2 and 4, against the bytes picked one by one.
void shares_cover_an_expert() {
    using backend::ExpertShape;
    constexpr size_t kRows = 40, kRow = 1224, kUp = 9792, kGate = 4896;
    const size_t whole[3] = {kGate, kUp, kRows * kRow};
    std::vector<uint8_t> stored[3];
    for (int i = 0; i < 3; ++i) {
        stored[i].resize(2 * whole[i]);
        for (size_t b = 0; b < stored[i].size(); ++b) stored[i][b] = uint8_t(b * 31 + b / 251 + size_t(i));
    }
    core::JobThreads pool{2};
    for (const size_t width : {size_t(1), size_t(2), size_t(4)}) {
        for (size_t m = 0; m < width; ++m) {
            backend::ExpertSlots c;
            c.n_expert = 2;
            for (int i = 0; i < 3; ++i) {
                const size_t share = whole[i] / width;
                c.stack[i].host = stored[i].data(), c.stack[i].stride = share;
                if (width > 1) c.stack[i].part = i < 2 ? ExpertShape::Part{whole[i], m * share, share, share} : ExpertShape::Part{whole[i], m * (kRow / width), kRow / width, kRow};
            }
            const ExpertShape s = c.shape();
            require(s.stacks == 3 && s.bytes == (whole[0] + whole[1] + whole[2]) / width && s.at[0] == 0 && s.stored().bytes == whole[0] + whole[1] + whole[2], "a member's share has other bytes than its part of the expert");
            for (int i = 0; i < 3; ++i) require(s.at[i] % 16 == 0 && s.at[i] == s.stored().at[i] && s.at[i] + whole[i] <= (i < 2 ? s.at[i + 1] : s.end) && s.end == s.stored().end, "the stored stacks overlap in the frame, start off its alignment or lie elsewhere for a member");
            require(width == 1 ? s.one_run(2) : !s.one_run(2) && s.one_run(0) && s.one_run(1), "a share is one run where its bytes are not, or several where they are");
            const auto byte = [&](int i, size_t e, size_t at) {
                const size_t col = kRow / width;
                return stored[i][e * whole[i] + (i < 2 ? m * s.stride[i] + at : at / col * kRow + m * col + at % col)];
            };
            const Ring::Source two = source(c, 2);
            // Pieces that start and end inside a run.
            for (int i = 0; i < 3; ++i)
                for (const size_t len : {size_t(0), size_t(1), size_t(305), size_t(306), size_t(307), size_t(1000), s.stride[i]})
                    for (const size_t from : {size_t(0), size_t(305), size_t(306), size_t(307), size_t(917), s.stride[i]}) {
                        const size_t at = std::min(from, s.stride[i] - len);
                        std::vector<uint8_t> got(len);
                        Ring::copy_expert(two, size_t(i), 1, at, got.data(), len);
                        bool same = true;
                        for (size_t b = 0; b < len; ++b) same = same && got[b] == byte(i, 1, at + b);
                        require(same, "a piece of a member's share is not its bytes of the expert");
                    }
            std::vector<uint8_t> ring[3];
            uint8_t* to[3];
            for (int i = 0; i < 3; ++i) ring[i].assign(2 * s.stride[i], 0), to[i] = ring[i].data();
            Wave w({{0, 1}, {1, 0}});
            Ring::Held held;
            Ring::Paths paths;
            copy_wave(two, w.pairs.data(), w.n(), to, 0, pool, held, paths);
            bool same = true;
            for (int i = 0; i < 3; ++i)
                for (size_t b = 0; b < s.stride[i]; ++b) same = same && to[i][b] == byte(i, 1, b) && to[i][s.stride[i] + b] == byte(i, 0, b);
            require(same, "a wave did not fill the ring with a member's shares");
        }
    }
    const auto refused = [](ExpertShape::Part p) {
        try {
            (void)ExpertShape({64, 64, 64}, {{}, {}, p}, {ExpertShape::kAny, ExpertShape::kAny, ExpertShape::kAny});
            return false;
        } catch (const std::runtime_error&) {
            return true;
        }
    };
    require(!refused({128, 32, 32, 64}) && refused({128, 0, 0, 64}) && refused({128, 0, 24, 64}) && refused({128, 0, 32, 16}) && refused({128, 33, 32, 64}) && refused({128, SIZE_MAX, 32, 64}) &&
                refused({SIZE_MAX, 32, 32, SIZE_MAX}), "a part outside its expert was taken, or a sound one refused");
    const ExpertShape two({64, 40, 0});
    require(two.stacks == 2 && two.at[1] == 64 && two.bytes == 104 && two.end == 112, "an expert without a third stack counts it");
    size_t calls = 0;
    const auto count = [&](size_t, size_t, size_t) { ++calls; };
    two.runs(0, 64, 0, count), two.runs(1, 0, 0, count);
    const auto outside = [&](size_t i, size_t pos, size_t len) {
        try {
            two.runs(i, pos, len, count);
            return false;
        } catch (const std::runtime_error&) {
            return true;
        }
    };
    require(calls == 0 && outside(2, 0, 0) && outside(0, 65, 0) && outside(0, 1, 64) && outside(1, 8, SIZE_MAX - 4) && !outside(1, 40, 0) && calls == 0, "a stack's runs called for no bytes, or took bytes outside its entry");
}

// A queued copy of LandDevice, which sends a few bytes a turn.
struct backend::Backend::Behind {
    Piece piece;
    size_t sent = 0;
    bool cut = false;
    bool wants() const { return !cut && sent < piece.bytes; }
};

// A PinDevice that lands (Backend::land), after `look` has seen the exchange: at once, or with `slow` on a thread that much later, where `late` counts the copies that found `over` true.
// A copy back runs as it is queued, and its word comes only where `words` is set.
struct LandDevice final : backend::CpuBackend {
    PinDevice pins;
    bool refuse = false, words = false, runs_later = false;  // runs_later: a submission has not retired as the reader asks, so a wave shows by its tag alone
    bool done(backend::Ticket) noexcept override { return !runs_later; }
    size_t calls = 0, landed = 0, backs = 0;
    std::chrono::milliseconds slow{0};
    std::atomic<size_t> late{0};
    std::function<void()> look;
    std::function<bool()> over;
    std::shared_future<void> last;  // the slow copies run one after another, as an engine's do
    ~LandDevice() { ended(); }
    void ended() {
        if (last.valid()) last.wait();
        last = {};
    }
    // The words looked at until wait_landings, with their values: one set back below its value before then reads as a call still under way, so the next is refused (GpuBackend::land).
    std::map<const void*, uint64_t> looked;
    void wait_landings() noexcept override { ended(), looked.clear(); }
    std::shared_ptr<void> pin_frame(void* memory, size_t bytes) override { return pins.pin_frame(memory, bytes); }
    bool engine = true;
    bool lands() const override { return engine; }
    bool runs = true;   // the engine takes pieces of several runs
    bool lands_runs(size_t run, size_t pitch, size_t n) const override { return engine && runs && n > 1 && run <= pitch; }
    // Bytes [at, at + len) of a piece, of whole runs where it has several.
    void bring(const Piece& p, size_t at, size_t len) const {
        if (p.runs() > 1 && (!runs || at % p.run || len % p.run)) throw std::runtime_error("a copy of a part of a run, or of runs the engine does not take");
        for (size_t in = 0; in < len; in += p.runs() > 1 ? p.run : len)
            std::memcpy((uint8_t*)const_cast<void*>(p.dst->host_ptr()) + p.dst_off + at + in, (const uint8_t*)p.from + (p.runs() > 1 ? (at + in) / p.run * p.pitch : at), p.runs() > 1 ? p.run : len);
    }
    std::function<bool()> beside;   // copies_go_on's answer, for a test that calls copy_wave itself
    std::function<void()> before_queue;   // runs as a copy is asked for, before it stands in the queue
    // The ring's idle reader asks for copies too, so while a ring stands the two are set and the queue is looked at under its lock.
    void hooks(std::function<void()> queue, std::function<bool()> answer) {
        const std::lock_guard<std::mutex> lock(queue_m);
        before_queue = std::move(queue), beside = std::move(answer);
    }
    bool sends() {
        const std::lock_guard<std::mutex> lock(queue_m);
        return std::any_of(queued.begin(), queued.end(), [](const BehindPtr& b) { return b->wants(); });
    }
    void forget() {
        const std::lock_guard<std::mutex> lock(queue_m);
        queued.clear();
    }
    // The queued copies: a turn sends up to 24 bytes, or a run, of the first one left, no more than `most` in all, and none of one that was cut.
    std::vector<backend::Backend::BehindPtr> queued;
    std::atomic<size_t> most{SIZE_MAX}, sent{0}, asked{0};
    std::mutex queue_m;
    bool turn() {
        const std::lock_guard<std::mutex> lock(queue_m);
        for (const auto& b : queued) {
            const size_t run = b->piece.runs() > 1 ? b->piece.run : 1;
            const size_t n = std::min({b->wants() ? b->piece.bytes - b->sent : 0, std::max(size_t(24), run), most - sent}) / run * run;
            if (!n) continue;
            bring(b->piece, b->sent, n);
            b->sent += n, sent += n;
            if (!b->wants()) b->piece.hold = nullptr;
            return true;
        }
        return false;
    }
    BehindPtr copy_behind(const Piece* p, size_t n, backend::Ticket, bool) override {
        if (n != 1 || !p->hold || (p->runs() > 1 && !runs)) throw std::runtime_error("a queued copy names more than one stack, or a frame without its registration");
        std::unique_lock<std::mutex> lock(queue_m);
        if (const auto first = before_queue) lock.unlock(), first(), lock.lock();
        ++asked;
        return queued.emplace_back(new Behind{*p});
    }
    void copy_cut(const BehindPtr& b) override {
        const std::lock_guard<std::mutex> lock(queue_m);
        b->cut = true, b->piece.hold = nullptr;
    }
    BehindAt copy_at(const BehindPtr& b) override {
        const std::lock_guard<std::mutex> lock(queue_m);
        return {b->sent == b->piece.bytes ? BehindAt::State::landed : b->cut ? BehindAt::State::cut : BehindAt::State::waiting, b->sent, b->sent};
    }
    bool copies_go_on() override {
        const bool more = turn();
        std::unique_lock<std::mutex> lock(queue_m);
        const auto answer = beside;
        lock.unlock();
        return (answer && answer()) || more;
    }
    size_t bytes = 0;   // of land()'s pieces, without the words' below
    // The pieces that copied a wave's words, each read from the buffer its call's ticket stands in, and the last one.
    size_t tolds = 0;
    Piece told{};
    bool land(const Piece* p, size_t n, backend::Ticket, backend::Buffer& to, size_t at, uint64_t value) override {
        ++calls;
        if (look) look();
        if (refuse) return false;
        const uint8_t* const own = (const uint8_t*)to.host_ptr();
        for (size_t i = 0; i < n; ++i) {
            if (!p[i].hold) throw std::runtime_error("a landing names a frame without its registration");
            if ((const uint8_t*)p[i].from < own || (const uint8_t*)p[i].from >= own + to.size()) bytes += p[i].bytes, ++landed;
            else if (i + 1 != n) throw std::runtime_error("a wave's words are copied before the last of its pieces");
            else told = p[i], ++tolds;
        }
        std::atomic<uint64_t>* const word = reinterpret_cast<std::atomic<uint64_t>*>((uint8_t*)const_cast<void*>(to.host_ptr()) + at);
        const auto copy = [this, pieces = std::vector<Piece>(p, p + n), word, value] {
            if (slow.count()) std::this_thread::sleep_for(slow);
            if (over && over()) ++late;
            for (const Piece& q : pieces) bring(q, 0, q.bytes);
            word->store(value, std::memory_order_release);
        };
        const auto was = looked.find(word);
        if (was != looked.end() && word->load(std::memory_order_acquire) < was->second) return false;
        looked[word] = value;
        if (slow.count()) last = std::async(std::launch::async, [copy, before = last] {
            if (before.valid()) before.wait();
            copy();
        }).share();
        else copy();
        return true;
    }
    bool queue_expert_slots(const backend::ExpertSlots& c, const uint32_t* slots, uint8_t* const* dst, const backend::ExpertShape* const* shapes, size_t n, backend::Ticket) override {
        const backend::ExpertShape own = c.shape();
        for (size_t p = 0; p < n; ++p, ++backs)
            for (size_t i = 0; i < own.stacks; ++i)
                own.runs(i, 0, own.stride[i], [&](size_t from, size_t in, size_t m) { std::memcpy(dst[p] + shapes[p]->at[i] + from, (const uint8_t*)c.stack[i].dst->host_ptr() + slots[p] * own.stride[i] + in, m); });
        return true;
    }
    bool ticket_expert_slots(const backend::Buffer& to, size_t at, uint64_t value) override {
        if (words) reinterpret_cast<std::atomic<uint64_t>*>((uint8_t*)const_cast<void*>(to.host_ptr()) + at)->store(value, std::memory_order_release);
        return words;
    }
};

// The ring's reader hands a wave's registered frames to Backend::land, whose word is the ticket, and leaves them to the pull in place where products still read the slots, a slot is copied back or the device refuses, each counted.
void ring_lands_frames(const Fixture& f) {
    constexpr size_t kSlots = 12;
    LandDevice dev;
    std::atomic<bool> landing{false};
    std::vector<uint8_t> spare(64);
    format::ReadQueue q(1, 1);
    std::optional<size_t> room = 108 * frame();
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 100 * frame(), [&] { return room; }, q);
    tier.add_layer(kExperts, 64, kStride, {}, {});
    format::FileReader file(f.path.u8string());
    // Holds the one thread the waves' reads run on until a landing is asked for, 10 s at most, so a wave's reads never end before its frames in memory are looked at.
    const auto hold = [&] {
        landing = false;
        q.submit(format::ReadQueue::Class::prompt, file, 0, spare.data(), spare.size(), [&](bool) {
            for (int i = 0; i < 10000 && !landing; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        });
    };
    backend::ExpertSlots::RingCounts counts;
    backend::ExpertSlots slots;
    slots.slots = kSlots, slots.n_expert = kExperts;
    backend::BufferPtr dst[3];
    Ring::Source s{};
    s.shape = kStride;
    for (int i = 0; i < 3; ++i) {
        dst[i] = static_cast<backend::Backend&>(dev).alloc(kSlots * kStride[i]);
        slots.stack[i].dst = dst[i].get(), slots.stack[i].stride = kStride[i];
        s.file[i] = &file, s.file_at[i] = f.at(0, i);
    }
    s.tier = &tier, s.one_row = true, s.counts = &counts, s.place = place(tier, dev), s.slots = &slots;
    Ring ring(dev, Ring::kHalf, kStride);
    uint32_t* const x = (uint32_t*)const_cast<void*>(ring.exchange_buffer().host_ptr());
    const auto in_slot = [&](size_t slot, size_t e) {
        for (int i = 0; i < 3; ++i)
            if (std::memcmp((const uint8_t*)dst[i]->host_ptr() + slot * kStride[i], f.bytes.data() + f.at(0, i) + e * kStride[i], kStride[i])) return false;
        return true;
    };
    bool whole = true;  // every landed pull's bytes were in its slot as its wave's ticket came
    bool worded = true;  // and its half's words in device memory, which no other wave's copy touches
    // With `pull` the pulls landing left are copied as the device's kernel would; a wave that `fails` has its ticket marked (Backend::kLandFailed).
    const auto wave = [&](std::initializer_list<std::pair<uint32_t, uint32_t>> pulls, bool land, bool pull = false, bool fails = false) -> uint32_t* {
        const uint64_t seq = ring.next();
        uint32_t* const w = x + ring.half_at(seq);
        size_t n = 0;
        const size_t tolds = dev.tolds;
        for (const auto& [slot, e] : pulls) w[Ring::kPairs + 2 * n] = slot << 16 | e, w[Ring::kPairs + 2 * n++ + 1] = 1;
        w[Ring::kPulls] = uint32_t(n), w[Ring::kTag] = uint32_t(seq);
        tier.tick(Tier::kPick);
        ring.request(dev.submit(), seq, s, true, land);
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (reinterpret_cast<const std::atomic<uint64_t>*>(w)->load(std::memory_order_acquire) != (seq | (fails ? backend::Backend::kLandFailed : 0)))
            if (std::chrono::steady_clock::now() > until) throw std::runtime_error("the ring's reader did not fill a wave");
        for (size_t p = 0; p < n; ++p) whole = whole && (w[Ring::kPairs + 2 * p + 1] != Ring::kLanded || in_slot(w[Ring::kPairs + 2 * p] >> 16, w[Ring::kPairs + 2 * p] & 0xffff));
        bool landed = false;
        for (size_t p = 0; p < n; ++p) landed = landed || w[Ring::kPairs + 2 * p + 1] == Ring::kLanded;
        const size_t words = (Ring::staged(ring.half()) + 1 - Ring::kPulls) * sizeof(uint32_t);
        worded = worded && dev.tolds == tolds + landed && (!landed || (dev.told.bytes == words && dev.told.dst_off == (ring.half_at(seq) + Ring::kPulls) * sizeof(uint32_t) &&
                                                                       !std::memcmp((const uint8_t*)dev.told.dst->host_ptr() + dev.told.dst_off, w + Ring::kPulls, words)));
        for (size_t p = 0; p < n && pull; ++p) {
            const uint32_t at = w[Ring::kPairs + 2 * p + 1], slot = w[Ring::kPairs + 2 * p] >> 16;
            for (int i = 0; i < 3 && at != Ring::kLanded; ++i)
                std::memcpy((uint8_t*)const_cast<void*>(dst[i]->host_ptr()) + slot * kStride[i], at & Ring::kInFrame ? tier.data() + (at & ~Ring::kInFrame) * tier.pitch() + s.shape.at[i] : (const uint8_t*)ring.entries(i).host_ptr() + at * kStride[i], kStride[i]);
        }
        ring.drain();
        asked(tier);
        return w;
    };
    const auto in_frame = [](const uint32_t* w, size_t p) { return (w[Ring::kPairs + 2 * p + 1] & Ring::kInFrame) && w[Ring::kPairs + 2 * p + 1] != Ring::kLanded; };
    // The first pulls register the frames of 3, 5 and 7, which some later wave then finds registered.
    wave({{0, 3}, {1, 5}, {2, 7}}, false);
    const uint64_t early = counts.in_frame;
    require(dev.calls == 0 && counts.landed == 0 && counts.land_order == early, "a wave whose slots products still read was landed, or its pulls were not counted");
    uint64_t told = 0;
    dev.look = [&] { told = counts.landed; };
    const uint32_t* w = wave({{4, 3}, {5, 5}}, true);
    require(told == 2, "a wave's ticket could come before its counts");
    require(dev.calls == 1 && dev.landed == 6 && counts.landed == 2 && in_slot(4, 3) && in_slot(5, 5), "a wave's registered frames were not landed whole in their slots");
    require(dev.tolds == 1 && worded, "a landed wave's words were not in device memory as its ticket came");
    require(w[Ring::kPairs + 1] == Ring::kLanded && w[Ring::kPairs + 3] == Ring::kLanded && counts.in_frame == early, "a landed pull was left to the device's pull too, or counted on two paths");
    // A pull with no registered frame beside one that has: its ring entry is whole before the landing's word can let the pull go.
    dev.pins.pins.refuse = true;
    bool entry = false;
    dev.look = [&] {
        landing = true;
        const uint32_t* const h = x + ring.half_at(3);
        const uint32_t at = h[Ring::kPairs + 3];
        entry = !(at & Ring::kInFrame) && h[Ring::kPairs + 1] == Ring::kLanded && !std::memcmp((const uint8_t*)ring.entries(0).host_ptr() + at * kStride[0], f.bytes.data() + f.at(0, 0) + 9 * kStride[0], kStride[0]);
    };
    hold();
    wave({{6, 7}, {7, 9}}, true);
    require(entry && dev.calls == 5 && counts.land_early == 3 && counts.landed == 3 && in_slot(6, 7) && !in_slot(7, 9) && counts.late + counts.unpinned >= 1, "a frame in memory did not land while its wave read another expert, or the ticket came before the ring entry was filled");
    dev.look = nullptr, dev.refuse = true;
    w = wave({{8, 3}, {9, 5}}, true);
    require(dev.calls == 6 && counts.landed == 3 && counts.land_refused == 2 && in_frame(w, 0) && in_frame(w, 1) && !in_slot(8, 3), "a refused landing did not leave its pulls to be read in place, or was not counted");
    dev.refuse = false, dev.engine = false;
    w = wave({{8, 3}, {9, 5}}, true);
    require(dev.calls == 6 && counts.land_engine == 2 && in_frame(w, 0) && in_frame(w, 1), "a device without a copy engine was asked to land, or its pulls were not left to it and counted");
    dev.engine = true;
    // With room for no further frame expert 11 is read past the tier, so as it leaves slot 4 it is copied back, and nothing may be written over it before.
    room = 100 * frame();
    tier.refresh(true);
    s.back = &dev;
    dev.pins.pins.refuse = false;
    wave({{4, 11}}, true);
    const size_t calls = dev.calls;
    w = wave({{4, 5}}, true);
    require(tier.holds(0, 11) && dev.calls == calls && counts.land_back == 1 && counts.landed == 3 && in_frame(w, 0), "a wave with a copy back was landed over the slot it copies, or was not counted");
    // Once the word of its copy back has come a wave lands over that slot: expert 12 is on the card alone, so it is copied back as 5 takes its slot, and it lands from that frame after.
    dev.words = true;
    wave({{4, 12}}, false, true);
    const uint32_t twelve[2] = {12, 1};
    tier.pick(0, twelve, 1);  // needed more than 11, whose frame it takes
    const size_t back = dev.backs;
    whole = true, dev.slow = std::chrono::milliseconds(50);
    wave({{4, 5}}, true, true);
    dev.ended(), dev.slow = {};
    require(whole, "the ticket of a landed wave with a copy back came before its bytes");
    require(dev.backs == back + 1 && counts.land_back == 1 && counts.landed == 4 && in_slot(4, 5), "a wave whose copy back has ended was not landed");
    wave({{4, 12}}, true, true);
    require(counts.landed == 5 && in_slot(4, 12), "an expert copied back before a landing over its slot came back with other bytes");
    require(whole, "a landed pull's bytes were not in its slot as the ticket came");
    require(worded, "a landed wave's words were not in device memory as its ticket came, or a wave left to the pull copied its own");
    // The ring starts over from seq 1 with its words zeroed, and the first wave of each half lands again.
    s.back = nullptr;
    ring.reset();
    for (const uint32_t slot : {6u, 7u}) {
        const uint64_t had = counts.landed;
        wave({{slot, 12}}, true, true);
        require(counts.landed == had + 1 && in_slot(slot, 12) && worded, "a wave after the ring started over was not landed, or its words were not");
    }
#if !defined(_WIN32)
    // A wave whose file is cut short under its reader fails while a frame in memory is landing: it gives the frame back, and then its ticket, only once that copy has ended.
    // Windows cuts no file that is open.
    const uint64_t before_cut = counts.landed;
    const std::filesystem::path cut = f.path.parent_path() / "experts-cut.bin";
    std::filesystem::copy_file(f.path, cut, std::filesystem::copy_options::overwrite_existing);
    {
        format::FileReader part(cut.u8string());
        std::filesystem::resize_file(cut, f.at(0, 2));
        s.file[2] = &part, s.back = nullptr;
        dev.slow = std::chrono::milliseconds(50);
        const size_t begun = counts.land_early;
        const uint32_t* const half = x + ring.half_at(ring.next());
        ring.next();
        const uint32_t kept = tier.holds(0, 3) ? 3 : tier.holds(0, 5) ? 5 : 7;
        // With no room left a shrink takes every frame nothing holds.
        room = 0;
        dev.over = [half, kept, &tier] {
            tier.refresh(true);
            return !tier.holds(0, kept) || reinterpret_cast<const std::atomic<uint64_t>*>(half)->load(std::memory_order_acquire) >= backend::Backend::kLandFailed;
        };
        dev.look = [&] { landing = true; };
        hold();
        wave({{10, kept}, {11, 13}}, true, false, true);
        dev.ended();
        dev.look = nullptr;
        require(counts.land_early >= begun + 3 && counts.landed == before_cut, "no frame in memory was landing as its wave failed");
        require(dev.late == 0, "a failed wave gave its frame back or its ticket while a copy it began still ran");
    }
    std::filesystem::remove(cut);
#endif
}

// The picks a second run of a pass made at a layer (ExpertTier::again) name that layer's experts for the pass itself, under a source and a measured share of their own.
void second_run_names(const Fixture& f) {
    format::ReadQueue q;
    Tier tier(kStride[0] + kStride[1] + kStride[2], 3 * kExperts, 0, [] { return std::optional<size_t>(12 * frame()); }, q);
    for (int l = 0; l < 3; ++l) tier.add_layer(kExperts, 2, kStride, {}, {});
    Reader r(f, &tier);
    const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    for (uint32_t l = 0; l < 3; ++l) tier.source(l, file, at);
    alignas(64) std::atomic<uint64_t> line[gpu_shape::kGuessWords]{};
    const auto again = [&](uint64_t pass, uint32_t layer, const std::vector<uint32_t>& ids, size_t distance = 0, uint64_t of = 0) {
        write_record(line, of ? of : pass, layer, ids, distance);
        return tier.again(*backend::ExpertRecord::read(reinterpret_cast<const uint64_t*>(line), of ? of : pass), layer, pass);
    };
    const std::vector<uint32_t> own{1, 3};
    const auto step = [&](uint64_t pass, uint32_t layer) {
        const uint64_t before = tier.counts().plans;
        require(tier.lend(layer), "the picks' buffer was not lent");
        tier.ahead_own([] {}, [] { return true; }, pass, layer, own.data(), 1, 2);
        while (tier.counts().plans == before) std::this_thread::yield();
    };
    auto follow = tier.begin_pass(1, false);
    require(again(1, 1, {1, 2}), "the picks of the pass's second run were refused");
    tier.settle();
    Tier::Counts c = tier.counts();
    require(c.again_lines == 1 && c.timely[Tier::kAgain].named == 2 && c.timely[Tier::kAgain].in_time == 2 && !c.timely[0].named && !c.timely[1].named, "a second run's names were counted as another distance's, or late");
    require(tier.holds(1, 1) && tier.holds(1, 2) && !tier.holds(1, 3), "a second run's names were not read ahead");
    require(!again(1, 1, {1, 2}, 1) && !again(1, 1, {1, 2}, 0, 2) && !again(1, 1, {1, uint32_t(kExperts)}) && tier.counts().told_wrong == 3, "a record that is no second run's of the pass was taken");
    // Its first place is always picked and its second never, which the shares of its own kind learn: the second alone soon starts no read.
    for (uint64_t pass = 1; pass < 200; ++pass) {
        if (pass > 1) follow = tier.begin_pass(pass, false, {pass - 1}), require(again(pass, 1, {1, 2}), "a later pass's record was refused");
        step(pass, 1);
        tier.end_pass(pass);
    }
    tier.settle();
    c = tier.counts();
    require(c.again_picked[0] > 0.9f && c.again_picked[1] < 0.1f, "the places of a second run's picks did not learn their own shares: " + std::to_string(c.again_picked[0]) + " and " + std::to_string(c.again_picked[1]));
    // A step that has come takes no name.
    follow = tier.begin_pass(200, false, {199});
    tier.come(200, 1);
    require(again(200, 1, {1, 2}), "a sound record that is late was refused");
    c = tier.counts();
    require(c.timely[Tier::kAgain].named - c.timely[Tier::kAgain].in_time == 2, "a second run's names for a step that had come were not counted late");
}

// Waits for a joined use's read to end; whether its bytes came.
bool joined_came(Tier& tier, Tier::Use& u) {
    while (tier.await(&u, 1, [] { return false; })) {}
    return u.frame && !u.failed;
}

// A ring whose reads run on a queue the test holds back: one read of each class at a time, the first behind the gate `shut` closes.
struct Overlap {
    const Fixture& f;
    LandDevice dev;
    format::ReadQueue q;
    Tier tier;
    const format::FileReader& file;
    backend::ExpertSlots::RingCounts counts;
    backend::ExpertSlots slots;
    backend::BufferPtr dst[3];
    Ring::Source s{};
    Ring ring;
    uint32_t* const x;
    std::mutex m;
    std::condition_variable cv;
    bool holding[format::ReadQueue::kClasses] = {}, held[format::ReadQueue::kClasses] = {};
    std::vector<std::pair<format::ReadQueue::Id, std::vector<uint8_t>>> holds;   // each held read with its bytes
    Overlap(const Fixture& fx, size_t n_slots, size_t frames, size_t half, size_t demand = 1, size_t prompt = 1) : f(fx), q(demand, prompt, format::ReadQueue::kPiece, true, 1), tier(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [frames] { return std::optional<size_t>(frames * frame()); }, q), file(*fx.file), ring(dev, half, kStride), x((uint32_t*)const_cast<void*>(ring.exchange_buffer().host_ptr())) {
        dev.words = true;
        tier.add_layer(kExperts, n_slots, kStride, {}, {});
        slots.slots = n_slots, slots.n_expert = kExperts;
        s.shape = kStride;
        for (int i = 0; i < 3; ++i) {
            dst[i] = static_cast<backend::Backend&>(dev).alloc(n_slots * kStride[i]);
            slots.stack[i].dst = dst[i].get(), slots.stack[i].stride = kStride[i];
            s.file[i] = &file, s.file_at[i] = f.at(0, i);
        }
        s.tier = &tier, s.one_row = s.reply = true, s.counts = &counts, s.slots = &slots;
    }
    ~Overlap() {
        for (size_t c = 0; c < format::ReadQueue::kClasses; ++c) let((format::ReadQueue::Class)c);
        for (const auto& h : holds) q.wait(h.first);
        try {
            ring.drain();
        } catch (const std::exception&) {
        }
        // A copy left over by a failed check holds a registration of the tier's.
        dev.forget();
    }
    // Holds the thread of class `c` with a read whose `done` waits for let.
    void hold(format::ReadQueue::Class c) {
        queue_hold(c);
        std::unique_lock<std::mutex> lock(m);
        if (!cv.wait_for(lock, std::chrono::seconds(30), [&] { return held[size_t(c)]; })) throw std::runtime_error("the queue took no read of a class");
    }
    // The same without waiting for it, where reads of a higher class go first.
    void queue_hold(format::ReadQueue::Class c) {
        const size_t i = size_t(c);
        std::vector<uint8_t> bytes(64);
        uint8_t* const to = bytes.data();
        {
            std::lock_guard<std::mutex> lock(m);
            holding[i] = true, held[i] = false;
        }
        const format::ReadQueue::Id id = q.submit(c, file, 0, to, 64, [this, i](bool) {
            std::unique_lock<std::mutex> in(m);
            held[i] = true;
            cv.notify_all();
            cv.wait(in, [&] { return !holding[i]; });
        });
        holds.emplace_back(id, std::move(bytes));
    }
    void let(format::ReadQueue::Class c) {
        {
            std::lock_guard<std::mutex> lock(m);
            holding[size_t(c)] = false;
        }
        cv.notify_all();
    }
    uint32_t* half(uint64_t seq) { return x + ring.half_at(seq); }
    uint64_t ticket(uint64_t seq) { return reinterpret_cast<const std::atomic<uint64_t>*>(half(seq) + Ring::kTicket)->load(std::memory_order_acquire); }
    // The device's part of wave `seq`: its pulls, then its tag; `nothing` writes the ticket of a wave that took none.
    void gives(uint64_t seq, const std::vector<std::pair<uint32_t, uint32_t>>& pulls, bool nothing = false) {
        uint32_t* const w = half(seq);
        size_t n = 0;
        for (const auto& [slot, e] : pulls) w[Ring::kPairs + 2 * n] = slot << 16 | e, w[Ring::kPairs + 2 * n++ + 1] = s.reply ? 1 : 0;
        w[Ring::kPulls] = uint32_t(n);
        if (nothing) reinterpret_cast<std::atomic<uint64_t>*>(w + Ring::kTicket)->store(seq, std::memory_order_release);
        reinterpret_cast<std::atomic<uint32_t>*>(w + Ring::kTag)->store(uint32_t(seq), std::memory_order_release);
    }
    // A wave the device has run by the time the reader comes to it.
    uint64_t wave(const std::vector<std::pair<uint32_t, uint32_t>>& pulls, bool last, bool land = true, bool nothing = false) {
        const uint64_t seq = ring.next();
        gives(seq, pulls, nothing);
        ring.request(dev.submit(), seq, s, last, land);
        return seq;
    }
    bool in_slot(size_t slot, size_t e) const {
        for (int i = 0; i < 3; ++i)
            if (std::memcmp((const uint8_t*)dst[i]->host_ptr() + slot * kStride[i], f.bytes.data() + f.at(0, i) + e * kStride[i], kStride[i])) return false;
        return true;
    }
    // The device's pull of wave `seq`, which waits for its ticket: each pull not landed copied from its frame or its entry.
    void pull(uint64_t seq) {
        until([&] { return (ticket(seq) & ~backend::Backend::kLandFailed) >= seq; }, "a wave's ticket");
        const uint32_t* const w = half(seq);
        for (size_t p = 0; p < w[Ring::kPulls]; ++p) {
            const uint32_t at = w[Ring::kPairs + 2 * p + 1], slot = w[Ring::kPairs + 2 * p] >> 16;
            for (int i = 0; i < 3 && at != Ring::kLanded; ++i)
                std::memcpy((uint8_t*)const_cast<void*>(dst[i]->host_ptr()) + slot * kStride[i], at & Ring::kInFrame ? tier.data() + (at & ~Ring::kInFrame) * tier.pitch() + s.shape.at[i] : (const uint8_t*)ring.entries(i).host_ptr() + at * kStride[i], kStride[i]);
        }
    }
    template <class Is>
    static void until(Is&& is, const std::string& what) {
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (!is()) {
            if (std::chrono::steady_clock::now() > end) throw std::runtime_error("the ring's reader came to no end of " + what);
            std::this_thread::yield();
        }
    }
};

using ReadClass = format::ReadQueue::Class;

// While a wave still reads the reader takes the step's next one and queues its reads, behind every read a card waits for; they are raised as the first ends, whose ticket waits for none of them.
void waves_overlap(const Fixture& f) {
    Overlap o(f, 12, 8, Ring::kHalf);
    o.hold(ReadClass::demand);
    const uint64_t g = o.wave({{0, 1}, {1, 2}}, false), h = o.wave({{2, 3}, {3, 4}}, true);
    Overlap::until([&] { return o.counts.waves == 2; }, "a second wave beside one that reads");
    Overlap::until([&] { return o.tier.counts().fills == 4; }, "the second wave's frames");
    require(o.ticket(g) == 0 && o.ticket(h) == 0, "a wave had its ticket before its reads ended");
    // A prompt's read of another card, queued after them, goes before the second wave's; it holds the one place they could take.
    o.queue_hold(ReadClass::prompt);
    o.let(ReadClass::demand);
    Overlap::until([&] { return o.ticket(g) == g; }, "the first wave");
    // Raised to a reply's class the second wave's reads run while the prompt's still holds its place.
    Overlap::until([&] { return o.ticket(h) == h; }, "the second wave, whose reads were not raised");
    o.let(ReadClass::prompt);
    o.pull(g), o.pull(h);
    require(o.in_slot(0, 1) && o.in_slot(1, 2) && o.in_slot(2, 3) && o.in_slot(3, 4), "two waves at once left other bytes in their slots");
    const format::ReadQueue::Counts n = o.q.counts();
    require(n.started[size_t(ReadClass::demand)] == 13 && o.counts.pulled == 4, "the second wave's reads began before the card waited for them");
    // A step's last wave has none beside it, though the device shows the next step's.
    o.ring.drain();
    o.hold(ReadClass::demand);
    o.wave({{4, 5}}, true);
    const uint64_t later = o.wave({{5, 6}}, true);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    require(o.counts.waves == 3 && o.ticket(later) != later, "a wave of the next step began while a step's last one read");
    o.let(ReadClass::demand);
    o.ring.drain();
}

// A wave whose misses are all reads ahead under way still reads, so the next one begins beside it, and the reads it joins itself rank with its own.
void joined_wave_has_one_beside(const Fixture& f) {
    Overlap o(f, 2, 32, Ring::kHalf);
    const format::FileReader* const file[3] = {&o.file, &o.file, &o.file};
    const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
    o.tier.source(0, file, at);
    o.s.pass = 1, o.s.held = true, o.s.one_row = o.s.reply = false;
    o.hold(ReadClass::prompt);
    o.hold(ReadClass::forecast);
    o.tier.expect(1);
    const size_t reads = o.tier.counts().streaming;
    require(reads != 0, "the pass read nothing ahead");
    const uint64_t g = o.wave({{0, 14}, {1, 15}}, false), h = o.wave({{0, 12}, {1, 13}}, true);
    Overlap::until([&] { return o.counts.waves == 2; }, "a second wave beside one that joined its reads");
    require(o.tier.counts().stream_joined >= 2 && o.ticket(g) == 0, "a wave read what was under way for it");
    o.let(ReadClass::prompt);
    Overlap::until([&] { return o.ticket(g) == g && o.ticket(h) == h; }, "waves of joined reads");
    o.let(ReadClass::forecast);
    o.tier.end_holds(1);
}

// Joined reads that ended before the wave asks for them are news once, each use whole or failed as its read was, and then none is joined.
void ended_joins_are_news_once(const Fixture& f) {
    for (const bool more : {true, false}) {
        Overlap o(f, 2, 32, Ring::kHalf);
        // The last expert's last stack lies past the file's end.
        const format::FileReader* const file[3] = {&o.file, &o.file, &o.file};
        const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.bytes.size() + 1 - kExperts * kStride[2]};
        o.tier.source(0, file, at);
        o.hold(ReadClass::prompt);
        o.hold(ReadClass::forecast);
        o.tier.expect(1);
        const Wave w{{{0, uint32_t(kExperts - 2)}, {1, uint32_t(kExperts - 1)}}, false};
        Tier::Use uses[2];
        o.tier.take(0, w.pairs.data(), 2, uses, {1, false, true});
        require(uses[0].joined && uses[1].joined, "a pull did not join the read ahead under way for it");
        o.let(ReadClass::prompt);
        o.let(ReadClass::forecast);
        Overlap::until([&] { return o.tier.landed(uses[0]) && o.tier.landed(uses[1]); }, "the joined reads");
        const auto go_on = [&] { return more; };
        require(o.tier.await(uses, 2, go_on), "joined reads that had ended were no news");
        require(!uses[0].joined && !uses[0].failed && !uses[1].joined && uses[1].failed, "an ended read left its use joined, or its failure untold");
        require(!o.tier.await(uses, 2, go_on), "a joined read was news twice");
        o.tier.give_up(uses[1]);
        o.tier.done(uses, 2, true);
        o.tier.end_holds(1);
    }
}

// The stream's reads a wave begun behind another joined rank `next`, until a member whose card waits for the wave comes to it and raises them to its wave's class: a prompt's, or a reply's.
void group_raises_joined_reads(const Fixture& f) {
    for (const auto& [held, members] : {std::pair{true, 2u}, {false, 2u}, {true, 1u}, {false, 1u}}) {
        Overlap o(f, 2, 32, Ring::kHalf);
        const format::FileReader* const file[3] = {&o.file, &o.file, &o.file};
        const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
        o.tier.source(0, file, at);
        for (const ReadClass c : {ReadClass::forecast, ReadClass::prompt, ReadClass::demand}) o.hold(c);
        o.tier.expect(1);
        const Wave w({{0, 14}, {1, 15}}, !held);
        Tier::Use uses[2][2];
        for (uint32_t m = 0; m < members; ++m) {
            backend::ExpertWave wave;
            wave.pass = held, wave.holds = held, wave.behind = m == 0, wave.share = {1, 0, m, members};
            o.tier.take(0, w.pairs.data(), w.n(), uses[m], wave);
            require(uses[m][0].joined && uses[m][1].joined, "a member did not join the stream's reads");
        }
        for (const ReadClass c : {ReadClass::demand, ReadClass::prompt, ReadClass::forecast}) o.let(c);
        for (uint32_t m = 0; m < members; ++m) {
            for (Tier::Use& u : uses[m]) require(joined_came(o.tier, u), "a read of the stream a member joined failed");
            o.tier.done(uses[m], w.n(), true);
        }
        const format::ReadQueue::Counts n = o.q.counts();
        const size_t next = size_t(ReadClass::next), own = size_t(held ? ReadClass::prompt : ReadClass::demand);
        if (members == 1) require(n.started[next] == 6 && n.started[own] == 1, "the reads a wave behind another joined ran in another class than `next`");
        else require(n.started[own] == 7 && n.started[next] == 0, "the reads a card waits for ran in the class of a wave behind it");
        o.tier.end_holds(1);
    }
}

// While a wave reads, the next one's experts in memory go to their slots by copies nobody waits for; once the card waits for it only the bytes they have not sent land, and a wave that fails leaves none that still sends.
void next_wave_lands_beside_a_read(const Fixture& f) {
    const size_t both = 2 * (kStride[0] + kStride[1] + kStride[2]);
    for (const size_t most : {SIZE_MAX, size_t(50), size_t(0)})
        for (const bool fails : {false, true}) {
            Overlap o(f, 12, 8, Ring::kHalf);
            o.s.place = place(o.tier, o.dev);
            for (int i = 0; i < 2; ++i) {
                o.pull(o.wave({{0, 3}, {1, 4}}, true));
                o.ring.drain();
                asked(o.tier);
            }
            o.dev.most = most;
            o.hold(ReadClass::demand);
            const uint64_t g = o.wave({{4, 1}}, false), h = o.wave({{2, 3}, {3, 4}}, true);
            const size_t sent = std::min(most, both);
            Overlap::until([&] { return o.counts.waves == 4 && o.dev.asked == 6 && o.dev.sent == sent; }, "the next wave's queued copies");
            require(o.ticket(g) < g && o.ticket(h) < h, "a wave had its ticket while the read before it was held");
            require(most != SIZE_MAX || (o.in_slot(2, 3) && o.in_slot(3, 4)), "the next wave's experts in memory were not in their slots while the wave before it read");
            const size_t before = o.dev.bytes;
            if (fails) reinterpret_cast<std::atomic<uint32_t>*>(o.x + Ring::kFault)->store(1);
            o.dev.most = SIZE_MAX;
            // The turns go on until the card waits for the wave, so what they send is read once it has.
            asked(o.tier);
            o.let(ReadClass::demand);
            if (fails) {
                Overlap::until([&] { return o.ticket(h) == (h | backend::Backend::kLandFailed); }, "a wave beside one that failed");
                require(!o.dev.sends(), "a wave that failed left a copy that still sends");
                continue;
            }
            o.pull(g), o.pull(h);
            o.ring.drain();
            require(o.in_slot(4, 1) && o.in_slot(2, 3) && o.in_slot(3, 4), "queued copies left other bytes in their slots");
            require(!o.dev.sends(), "a wave ended with a copy that still sends");
            // The wave that read lands its one expert, and the other only what its queued copies had not sent.
            const size_t rest = o.dev.bytes - before - both / 2, left = both - o.dev.sent;
            require(rest == left, "bytes a queued copy had sent landed again, or some never did");
        }
}

// A wave begun beside another queues nothing into its slots while its own copies back read them, and once the card waits for it only the bytes left land, here from the middle of the gate or, with `down`, of the down matrix.
// Of `members` above 1 the slots are number `member`'s of a tensor group: rows of the gate and the up matrix, one run each, and columns of the down matrix, a run a row, which queue, land and give the word's copy their bytes as well.
void queued_landing_waits_for_backs(const Fixture& f, size_t members, size_t member, bool down) {
    using backend::ExpertShape;
    constexpr size_t kRow = 120, kRows = 68;   // of the stored down matrix, so that no 4 KiB ends with a run
    const size_t run = members != 2 ? kRow / members : member ? 30 : 90;   // uneven at 2, where the first part is past 4 KiB
    Overlap o(f, 12, 8, Ring::kHalf);
    o.s.place = place(o.tier, o.dev);
    for (int i = 0; i < 2; ++i) {
        o.pull(o.wave({{0, 3}}, true));
        o.ring.drain();
        asked(o.tier);
    }
    size_t stride[3], from[3];
    ExpertShape::Part part[3];
    for (int i = 0; i < 3; ++i) {
        const bool columns = i == 2 && members > 1;
        stride[i] = columns ? kRows * run : kStride[i] / members, from[i] = !columns ? member * stride[i] : member ? kRow - (members - member) * run : 0;
        part[i] = columns ? ExpertShape::Part{kStride[i], from[i], run, kRow} : ExpertShape::Part{kStride[i], from[i], stride[i], kStride[i]};
        if (members > 1) o.slots.stack[i].stride = stride[i], o.slots.stack[i].part = part[i];
    }
    if (members > 1) o.s.shape = ExpertShape(stride, part, {ExpertShape::kAny, ExpertShape::kAny, ExpertShape::kAny});
    const backend::BufferPtr words = static_cast<backend::Backend&>(o.dev).alloc((Ring::Landing::kWords + 1) * sizeof(uint64_t));
    auto* const word = reinterpret_cast<std::atomic<uint64_t>*>((uint8_t*)const_cast<void*>(words->host_ptr()) + Ring::Landing::kWords * sizeof(uint64_t));
    word->store(0);
    Ring::Held held;
    held.backs = true, held.words = words.get(), held.back_at = Ring::Landing::kWords * sizeof(uint64_t), held.seq = 7;
    Tier::Use u{};
    u.frame = const_cast<uint8_t*>(o.tier.holds(0, 3));
    uint32_t pair[2] = {5u << 16 | 3, Ring::kInFrame | uint32_t(o.tier.index(u.frame))};
    const size_t some = down ? stride[0] + stride[1] + 3 * run : 10;
    o.dev.most = some;
    const size_t before = o.dev.bytes;
    const uint64_t queued = o.counts.land_queued, ahead = o.counts.land_ahead;
    {
        Ring::Landing landing(o.dev, o.s, pair, 0, 7, true, *words, 0, true);
        landing.behind(held);
        require(!landing.early(0, 0, u) && o.dev.asked == 0, "a wave queued a copy into a slot its copy back still reads");
        word->store(7);
        for (size_t i = 0; i < 3; ++i) require(landing.early(0, i, u) && landing.early(0, i, u), "a stack in memory did not queue once the copies back had ended");
        require(o.dev.asked == 3 && o.dev.bytes == before, "a stack queued twice, or landed while nobody waits for it");
        while (landing.go_on()) {}
        require(o.counts.land_queued == queued && o.counts.land_ahead == ahead, "a queued copy was counted before the card waited for its wave");
        landing.front();
        require(o.counts.land_queued == queued + stride[0] + stride[1] + stride[2] && o.counts.land_ahead == ahead + some, "the bytes queued, and those of them sent before the card waited, were not counted");
        o.dev.most = SIZE_MAX;
        for (size_t i = 0; i < 3; ++i) require(landing.early(0, i, u), "a stack did not land once the card waited");
        require(!o.dev.turn() && o.dev.sent == some && o.dev.bytes - before == stride[0] + stride[1] + stride[2] - some, "the bytes a queued copy had not sent did not land alone");
        Ring::Paths paths;
        paths.in_frame = 1;
        const backend::BufferPtr told = static_cast<backend::Backend&>(o.dev).alloc(sizeof(uint64_t));
        require(landing.finish(pair, 1, *words, Ring::Landing::kWords * sizeof(uint64_t), {word, told.get(), 0, sizeof(uint64_t), words}, paths, [] {}) && pair[1] == Ring::kLanded, "a wave whose stacks had all landed did not write its ticket");
        require(*static_cast<const uint64_t*>(told->host_ptr()) == 7, "a member's landed wave left the device's copy of its words behind");
    }
    for (int i = 0; i < 3; ++i)
        for (size_t at = 0; at < stride[i]; at += part[i].run)
            require(!std::memcmp((const uint8_t*)o.dst[i]->host_ptr() + 5 * stride[i] + at, f.bytes.data() + f.at(0, i) + 3 * kStride[i] + from[i] + at / part[i].run * part[i].pitch, part[i].run), "a queued copy or the word's left other bytes than the card's part in its slot");
}

// A part of several runs on an engine that takes none stays with the device's pull, counted by that reason, and nothing of its wave queues or lands early.
void runs_without_an_engine_stay_in_place(const Fixture& f) {
    using backend::ExpertShape;
    Overlap o(f, 12, 8, Ring::kHalf);
    o.s.place = place(o.tier, o.dev);
    o.dev.runs = false;
    for (int i = 0; i < 2; ++i) {
        o.pull(o.wave({{0, 3}}, true));
        o.ring.drain();
        asked(o.tier);
    }
    const size_t stride[3] = {kStride[0] / 2, kStride[1] / 2, kStride[2] / 2};
    const ExpertShape::Part part[3] = {{kStride[0], 0, stride[0], kStride[0]}, {kStride[1], 0, stride[1], kStride[1]}, {kStride[2], 64, 64, 128}};
    o.s.shape = ExpertShape(stride, part, {ExpertShape::kAny, ExpertShape::kAny, ExpertShape::kAny});
    const backend::BufferPtr words = static_cast<backend::Backend&>(o.dev).alloc((Ring::Landing::kWords + 1) * sizeof(uint64_t));
    Tier::Use u{};
    u.frame = const_cast<uint8_t*>(o.tier.holds(0, 3));
    const uint32_t in = Ring::kInFrame | uint32_t(o.tier.index(u.frame));
    uint32_t pair[2] = {5u << 16 | 3, in};
    const size_t calls = o.dev.calls;
    const uint64_t before = o.counts.land_runs;
    Ring::Landing landing(o.dev, o.s, pair, 0, 7, Ring::lands_for(o.dev, o.s, true), *words, 0, true);
    Ring::Paths paths;
    paths.in_frame = 1;
    require(!landing.takes() && !landing.early(0, 0, u) && !landing.finish(pair, 1, *words, Ring::Landing::kWords * sizeof(uint64_t), {words->host_ptr(), words.get(), 0, sizeof(uint64_t), words}, paths, [] {}) && pair[1] == in && paths.in_frame == 1, "a part no engine takes was landed or left its frame");
    require(o.dev.calls == calls && !o.dev.asked && o.counts.land_runs == before + 1 && !o.counts.land_order, "a part no engine takes was not counted by its reason");
}

// The reader looks at the next wave for as long as it may queue a stack, though nothing is queued as the first look comes: its copies back end late, or its own reads do, while the one read before it is held.
// Its last read also ends between a look at the empty queue and the question whether more comes, with the stacks its reads brought still on their way into the queue as that look begins.
void next_wave_is_looked_at_while_a_read_is_held(const Fixture& f) {
    enum class Late { backs, reads, look };
    for (const Late late : {Late::backs, Late::reads, Late::look}) {
        const bool backs = late == Late::backs, races = late == Late::look;
        const int places = races ? 8 : 4;   // of the class of a wave's reads behind another
        Overlap o(f, 12, 8, Ring::kHalf, 3, places);
        o.s.place = place(o.tier, o.dev);
        for (int i = 0; i < 2; ++i) {
            o.pull(o.wave({{0, 3}}, true));
            o.ring.drain();
            asked(o.tier);
        }
        const backend::BufferPtr words = static_cast<backend::Backend&>(o.dev).alloc((2 * Ring::Landing::kWords + 1) * sizeof(uint64_t));
        constexpr size_t kAt = 2 * Ring::Landing::kWords * sizeof(uint64_t);
        auto* const word = reinterpret_cast<std::atomic<uint64_t>*>((uint8_t*)const_cast<void*>(words->host_ptr()) + kAt);
        word->store(0);
        Ring::Held held[2];
        if (backs) held[1].backs = true, held[1].words = words.get(), held[1].back_at = kAt, held[1].seq = 9;
        uint32_t pairs[2][2] = {{4u << 16 | 1, 1}, {5u << 16 | (backs ? 3u : 2u), 1}};
        uint8_t* to[3];
        for (int i = 0; i < 3; ++i) to[i] = (uint8_t*)const_cast<void*>(o.ring.entries(i).host_ptr());
        core::JobThreads pool(1);
        Ring::Links links;
        Ring::Paths paths[2];
        // The last read of a wave stays for its ticket, so a wave that reads sends two of its three stacks.
        const size_t want = kStride[0] + kStride[1] + (backs ? kStride[2] : 0);
        // All reads of the first wave are under way, the one that lands first held in its landing; the next wave's stand behind held ones that would take every place of their class.
        std::atomic<bool> held_read{true};
        o.dev.look = [&] { while (held_read) std::this_thread::sleep_for(std::chrono::milliseconds(1)); };
        // Fewer would let one through as the first wave's reads leave their places, before its frame is registered.
        if (!backs) o.hold(ReadClass::next);
        for (int i = 1; !backs && i < places; ++i) o.queue_hold(ReadClass::next);
        // The first wave's reads wait until its frame is registered, else they would end with nothing to land.
        for (int i = 0; i < 3; ++i) o.hold(ReadClass::demand);
        bool came = false;
        std::atomic<bool> queueing{false}, seen{false};
        {
            Ring::Landing before(o.dev, o.s, pairs[0], 0, 8, true, *words, 0), after(o.dev, o.s, pairs[1], 0, 9, true, *words, Ring::Landing::kWords * sizeof(uint64_t), true);
            before.behind(held[0]), after.behind(held[1]);
            Ring::Copy g(o.s, pairs[0], 1, to, 0, pool, held[0], links, &before), h(o.s, pairs[1], 1, to, 1, pool, held[1], links, &after);
            g.begin();
            asked(o.tier);
            g.rest(), h.begin(true), g.beside(h);
            if (races) {
                const auto queues = [&] {
                    Overlap::until([&] { return !h.reading(); }, "the end of the next wave's reads");
                    queueing = true;
                    Overlap::until([&] { return seen.load(); }, "a look at the empty queue");
                };
                // This thread's turn has found the queue empty, and its answer comes only once the last stack is queued.
                o.dev.hooks(queues, [&, waits = std::this_thread::get_id()] {
                    if (std::this_thread::get_id() != waits || !queueing || seen.exchange(true)) return false;
                    Overlap::until([&] { return o.dev.asked == 2; }, "the next wave's last stack in the queue");
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    return false;
                });
            }
            // Not before rest, which would wait for the landing held in `look`.
            o.let(ReadClass::demand);
            std::thread later([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                asked(o.tier);  // the frames being filled are registered before their reads end
                word->store(9);
                if (!backs) o.let(ReadClass::next);
                const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                while (!(came = o.dev.sent >= want) && std::chrono::steady_clock::now() < end) std::this_thread::yield();
                held_read = false;
            });
            g.end(paths[0]);
            later.join();
            h.rest(), h.end(paths[1]);
        }
        for (Ring::Held& x : held) x.backs = false, x.release();
        o.dev.hooks(nullptr, nullptr);
        require(came, backs ? "the next wave's experts in memory waited for a read of another wave after their slots were free" :
                      races ? "a stack queued after a look at the empty queue waited for a read of another wave" : "what the next wave read waited for a read of another wave");
    }
}

// Where the first of two open waves fails, in its last read or by the device's fault, the second fails too, each with its ticket only once its own reads have ended, and the frames go back.
void failure_ends_both_waves(const Fixture& f) {
    for (const bool cut : {false, true}) {
#if defined(_WIN32)
        if (cut) continue;  // Windows cuts no file that is open
#endif
        std::atomic<bool> waits{false};
        Overlap o(f, 12, 8, Ring::kHalf);
        const std::filesystem::path path = f.path.parent_path() / "experts-short.bin";
        std::filesystem::copy_file(f.path, path, std::filesystem::copy_options::overwrite_existing);
        format::FileReader part(path.u8string());
        o.hold(ReadClass::demand);
        const format::FileReader* const whole = o.s.file[2];
        if (cut) o.s.file[2] = &part;
        // The reader asks what may go on beside the first wave's reads once it waits for them, past its look at the fault.
        o.dev.hooks(nullptr, [&] { return (waits = waits || (o.counts.waves == 2 && o.tier.counts().fills == 4)), false; });
        const uint64_t g = o.wave({{0, 1}, {1, 2}}, false);
        o.s.file[2] = whole;
        const uint64_t h = o.wave({{2, 3}, {3, 4}}, true);
        Overlap::until([&] { return o.counts.waves == 2 && o.tier.counts().fills == 4; }, "two open waves");
        if (cut) std::filesystem::resize_file(path, f.at(0, 2));
        Overlap::until([&] { return waits.load(); }, "the first wave's wait for its reads");
        // The first wave's bytes are right, so it ends whole.
        if (!cut) reinterpret_cast<std::atomic<uint32_t>*>(o.x + Ring::kFault)->store(1);
        require(o.ticket(g) == 0 && o.ticket(h) == 0, "a wave had its ticket while its reads were held");
        o.let(ReadClass::demand);
        o.ring.drain();
        require(o.ticket(g) == (cut ? g | backend::Backend::kLandFailed : g) && o.counts.pulled == (cut ? 0u : 2u), "the first of two open waves ended otherwise than its reads");
        o.dev.hooks(nullptr, nullptr);
        require(o.ticket(h) == (h | backend::Backend::kLandFailed), "a wave ended whole beside one that failed");
        for (uint32_t e = cut ? 1 : 3; e < 5; ++e) require(!o.tier.holds(0, e), "a failed wave's frame stayed in its tier");
        o.ring.reset();
        const uint64_t next = o.wave({{0, 5}}, true);
        o.pull(next);
        require(o.in_slot(0, 5), "a ring that started over after two open waves fills no slot");
    }
    std::filesystem::remove(f.path.parent_path() / "experts-short.bin");
}

// The queue refuses a second wave's second read, past its file's end, while its first is queued and the wave before it reads: the first ends whole, and the second fails once its own read has ended.
void refused_read_fails_its_wave(const Fixture& f) {
    Overlap o(f, 12, 8, Ring::kHalf);
    o.hold(ReadClass::demand);
    const uint64_t g = o.wave({{0, 1}}, false);
    o.s.file_at[1] = f.bytes.size();
    const uint64_t h = o.wave({{1, 2}}, true);
    Overlap::until([&] { return o.counts.waves == 2; }, "a second wave");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    require(o.ticket(g) == 0 && o.ticket(h) == 0, "a wave with a refused read had its ticket while its first read was queued");
    o.let(ReadClass::demand);
    o.ring.drain();
    require(o.ticket(g) == g && o.ticket(h) == (h | backend::Backend::kLandFailed) && o.counts.pulled == 1, "a refused read failed the wave before its own, or not its own");
    o.pull(g);
    require(o.in_slot(0, 1) && !o.tier.holds(0, 2), "the wave before a failed one left other bytes, or the failed one kept its frame");
}

// A wave that took nothing beside one that reads: it has nothing to end, and its ticket, the device's own, stays.
void empty_wave_beside_a_read(const Fixture& f) {
    Overlap o(f, 12, 8, Ring::kHalf);
    o.hold(ReadClass::demand);
    const uint64_t g = o.wave({{0, 1}}, false), h = o.wave({}, true, true, true);
    Overlap::until([&] { return o.counts.waves == 2; }, "an empty wave beside one that reads");
    require(o.ticket(g) == 0 && o.ticket(h) == h, "an empty wave's ticket was written over");
    o.let(ReadClass::demand);
    o.ring.drain();
    require(o.ticket(g) == g && o.ticket(h) == h && o.counts.pulled == 1, "an empty wave changed the one before it");
}

// Two cards' rings over one tier and one queue, or with `members` a group's cards at one layer, step through waves that take every slot of the step before, and every slot holds its expert's bytes (docs/TESTS.md, expert-tier).
void overlapped_waves_evict(const Fixture& f, size_t members = 1) {
    using backend::ExpertShape;
    const bool group = members > 1;
    const size_t cards = group ? members : 2;
    constexpr size_t kSlots = 8, kHalf = 2, kRow = 256;
    for (const size_t frames : {size_t(0), size_t(6), size_t(20)}) {
        LandDevice devs[4];  // before the tier, which gives its registrations back to them as it ends
        format::ReadQueue q(2, 2, 4096, true, 1);
        Tier tier(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [frames] { return std::optional<size_t>(frames * frame()); }, q);
        for (int l = 0; l < (group ? 1 : 2); ++l) tier.add_layer(kExperts, kSlots, kStride, {}, {});
        std::atomic<size_t> wrong{0}, failed{0}, pulled{0};
        const auto card = [&](uint32_t me) {
            const uint32_t layer = group ? 0 : me;
            LandDevice& dev = devs[me];
            dev.words = dev.runs_later = true, dev.slow = std::chrono::milliseconds(me ? 0 : 1);
            format::FileReader file(f.path.u8string());
            backend::ExpertSlots::RingCounts counts;
            backend::ExpertSlots slots;
            slots.slots = kSlots, slots.n_expert = kExperts;
            backend::BufferPtr dst[3];
            Ring::Source s{};
            size_t stride[3], entry[3];
            ExpertShape::Part part[3];
            for (int i = 0; i < 3; ++i) {
                entry[i] = stride[i] = kStride[i] / members;
                const size_t run = i < 2 ? stride[i] : kRow / members;
                part[i] = {kStride[i], me % members * run, run, i < 2 ? stride[i] : kRow};
            }
            s.shape = group ? ExpertShape(stride, part, {ExpertShape::kAny, ExpertShape::kAny, ExpertShape::kAny}) : ExpertShape(kStride);
            for (int i = 0; i < 3; ++i) {
                dst[i] = static_cast<backend::Backend&>(dev).alloc(kSlots * stride[i]);
                slots.stack[i].dst = dst[i].get(), slots.stack[i].stride = stride[i], slots.stack[i].part = group ? part[i] : ExpertShape::Part{};
                s.file[i] = &file, s.file_at[i] = f.at(0, i);
            }
            s.tier = &tier, s.tier_layer = layer, s.one_row = s.reply = true, s.counts = &counts, s.slots = &slots, s.back = &dev, s.place = frames && place(tier, dev);
            Ring ring(dev, kHalf, entry);
            uint32_t* const x = (uint32_t*)const_cast<void*>(ring.exchange_buffer().host_ptr());
            // The device's stream: every wave and pull in the order they are recorded, beside the thread that records them.
            for (size_t step = 0; step < 12; ++step) {
                std::vector<std::function<void()>> stream;
                if (group) s.share = {step + 1, 0, me, uint32_t(members)};
                if (group && !me && step == 6) s.back = nullptr;
                size_t given = 0;
                // One step takes experts 0 to 7 and the next 8 to 15, each at a slot that turns with the step.
                const auto of = [&](size_t k) { return std::pair<uint32_t, uint32_t>(uint32_t((k + step) % kSlots), uint32_t(k + step % 2 * kSlots)); };
                Ring::run({1, kSlots / kHalf}, [&](bool land, bool last) {
                    const uint64_t seq = ring.next();
                    const size_t from = given;
                    given += kHalf;
                    stream.push_back([&, seq, from] {
                        uint32_t* const w = x + ring.half_at(seq);
                        for (size_t p = 0; p < kHalf; ++p) {
                            const auto [slot, e] = of(from + p);
                            w[Ring::kPairs + 2 * p] = slot << 16 | e, w[Ring::kPairs + 2 * p + 1] = 1;
                        }
                        w[Ring::kPulls] = uint32_t(kHalf);
                        reinterpret_cast<std::atomic<uint32_t>*>(w + Ring::kTag)->store(uint32_t(seq), std::memory_order_release);
                    });
                    s.by_tag = true;
                    ring.request(dev.submit(), seq, s, last, land);
                    return seq;
                }, [&](uint64_t seq) {
                    stream.push_back([&, seq] {
                        uint32_t* const w = x + ring.half_at(seq);
                        const auto* const ticket = reinterpret_cast<const std::atomic<uint64_t>*>(w + Ring::kTicket);
                        Overlap::until([&] { return (ticket->load(std::memory_order_acquire) & ~backend::Backend::kLandFailed) >= seq; }, "a step's wave");
                        failed += ticket->load() != seq;
                        for (size_t p = 0; p < kHalf; ++p) {
                            const uint32_t at = w[Ring::kPairs + 2 * p + 1], slot = w[Ring::kPairs + 2 * p] >> 16;
                            for (int i = 0; i < 3 && at != Ring::kLanded; ++i) {
                                uint8_t* const to = (uint8_t*)const_cast<void*>(dst[i]->host_ptr()) + slot * stride[i];
                                const uint8_t* const stored = at & Ring::kInFrame ? tier.data() + (at & ~Ring::kInFrame) * tier.pitch() + s.shape.at[i] : nullptr;
                                if (stored) s.shape.runs(i, 0, stride[i], [&](size_t from, size_t in, size_t n) { std::memcpy(to + in, stored + from, n); });
                                else std::memcpy(to, (const uint8_t*)ring.entries(i).host_ptr() + at * stride[i], stride[i]);
                            }
                        }
                    });
                }, [](size_t, bool) {}, [] {}, [] { return false; }, [] { return size_t(0); });
                for (const auto& op : stream) op();
                for (size_t k = 0; k < kSlots; ++k)
                    for (int i = 0; i < 3; ++i) {
                        const auto [slot, e] = of(k);
                        const uint8_t *const has = (const uint8_t*)dst[i]->host_ptr() + slot * stride[i], *const stored = f.bytes.data() + f.at(0, i) + e * kStride[i];
                        s.shape.runs(i, 0, stride[i], [&](size_t from, size_t in, size_t n) { wrong += std::memcmp(has + in, stored + from, n) != 0; });
                    }
            }
            ring.drain();
            dev.ended();  // its last copy gives up its hold on the frames before the tier frees them
            pulled += counts.pulled;
        };
        std::vector<std::future<void>> others;
        for (size_t m = 1; m < cards; ++m) others.push_back(std::async(std::launch::async, [&, m] { card(uint32_t(m)); }));
        card(0);
        for (std::future<void>& other : others) other.get();
        const std::string at = " with " + std::to_string(frames) + " frames" + (group ? " at width " + std::to_string(members) : "");
        require(failed == 0 && pulled == cards * 12 * kSlots, "a wave of an evicting step failed" + at);
        require(wrong == 0, "a slot does not hold its expert's bytes after a step of overlapped waves" + at);
        for (uint32_t l = 0; l < (group ? 1u : 2u); ++l)
            for (uint32_t e = 0; e < kExperts; ++e)
                if (const uint8_t* const at_e = tier.holds(l, e))
                    for (int i = 0, off = 0; i < 3; off += int(kStride[i]), ++i) wrong += std::memcmp(at_e + off, f.bytes.data() + f.at(0, i) + e * kStride[i], kStride[i]) != 0;
        require(wrong == 0, "a kept frame holds other bytes than its expert's" + at);
    }
}

// A pull that waits for another member's read still reads until that member's wave is done, so the ring begins the next wave beside it on every member.
void group_join_still_reads() {
    for (const uint32_t members : {2u, 4u}) {
        Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(8 * frame()); }, reads());
        tier.add_layer(kExperts, 4, kStride, {}, {});
        const Wave w({{0, 3}});
        Tier::Use uses[4][1];
        for (uint32_t m = 0; m < members; ++m) tier.take(0, w.pairs.data(), 1, uses[m], {0, false, false, false, ~uint64_t(0), false, {1, 0, m, members}});
        for (uint32_t m = 1; m < members; ++m) require(uses[m][0].joined && !tier.landed(uses[m][0]), "a member's joined pull had landed while another's read ran");
        tier.done(uses[0], 1, true);
        for (uint32_t m = 1; m < members; ++m) require(tier.landed(uses[m][0]) && joined_came(tier, uses[m][0]), "a member's joined pull still read after the read ended");
        for (uint32_t m = 1; m < members; ++m) tier.done(uses[m], 1, true);
    }
}

// A group's wave is one demand and one read an expert, whichever member comes first: the others get its bytes with their sources pointing at other ones.
// It holds for experts that earn a frame, that the tier has, that are held for a pass, and that earn none, which use the frames set aside.
void group_reads_once(const Fixture& f) {
    for (const uint32_t members : {2u, 4u}) {
        Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(8 * frame()); }, reads());
        tier.add_layer(kExperts, 64, kStride, {}, {});
        require(tier.set_aside(4) == 4, "the frames of a group's pulls were not set aside");
        std::vector<std::unique_ptr<Reader>> r;
        for (uint32_t m = 0; m < members; ++m) r.push_back(std::make_unique<Reader>(f, &tier));
        const auto wave = [&](const Wave& w, const Wave& turned, uint64_t step, uint32_t number, uint32_t first, bool one_row) {
            for (uint32_t i = 0; i < members; ++i) {
                const uint32_t m = (first + i) % members;
                const Wave& own = i & 1 ? turned : w;
                r[m]->part(own, i != 0, {step, number, m, members}, one_row);
                for (size_t p = 0; p < own.n(); ++p) require(r[m]->holds(p, own.pairs[2 * p] & 0xffff, 0), "a member of a group read an expert again, or got another");
            }
        };
        wave(Wave({{0, 3}, {1, 5}}), Wave({{1, 5}, {0, 3}}), 1, 0, 0, true);
        const Tier::Counts one = tier.counts();
        require(one.fills == 2 && one.hits == 0 && one.used == 2, "a group's wave was not one demand");
        wave(Wave({{2, 7}, {3, 9}}), Wave({{3, 9}, {2, 7}}), 1, 1, members - 1, true);
        // A prompt's pulls past the free frames earn none: the experts are read once into frames set aside, which are free again after the wave.
        wave(Wave({{4, 1}, {5, 2}, {6, 4}, {7, 6}}, false), Wave({{7, 6}, {6, 4}, {5, 2}, {4, 1}}, false), 2, 0, 1, false);
        const Tier::Counts two = tier.counts();
        require(two.fills == 4 && two.used == 4 && !tier.holds(0, 1), "a prompt's pull of a group kept a frame");
        wave(Wave({{0, 8}, {1, 10}, {2, 11}, {3, 12}}, false), Wave({{0, 8}, {1, 10}, {2, 11}, {3, 12}}, false), 3, 0, 0, false);
        require(tier.set_aside(0) == 4 && !tier.holds(0, 8), "a frame set aside did not come back");
    }
}

// A group's members on threads of their own, as their readers are: every member gets every wave's bytes, and the file is read once an expert that no frame holds.
void group_readers_race(const Fixture& f) {
    constexpr uint32_t kGroup = 4;
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(7 * frame()); }, reads());
    tier.add_layer(kExperts, 4, kStride, {}, {});
    require(tier.set_aside(4) == 4, "the frames of a group's pulls were not set aside");
    std::atomic<int> wrong{0};
    std::vector<std::thread> threads;
    std::vector<std::unique_ptr<Reader>> r;
    for (uint32_t m = 0; m < kGroup; ++m) r.push_back(std::make_unique<Reader>(f, &tier));
    for (uint32_t m = 0; m < kGroup; ++m)
        threads.emplace_back([&, m] {
            uint32_t x = 7;
            for (uint32_t step = 1; step <= 200; ++step) {
                x = x * 1664525u + 1013904223u;
                const uint32_t a = x >> 28, b = (a + 1 + (x >> 20 & 7)) % kExperts;
                const Wave w({{x >> 10 & 1, a}, {2 + (x >> 11 & 1), b}}, step & 1);
                try {
                    r[m]->part(w, 0, {step, 0, m, kGroup}, step & 1);
                    if (!r[m]->holds(0, a, 0) || !r[m]->holds(1, b, 0)) ++wrong;
                } catch (const std::exception&) {
                    ++wrong;
                }
            }
        });
    for (std::thread& t : threads) t.join();
    require(!wrong, "a member of a racing group got other bytes");
    require(tier.set_aside(0) == 4, "a racing group left a frame set aside in use");
    const Tier::Counts c = tier.counts();
    require(c.fills + c.passed + c.hits == 400, "a racing group asked for an expert more than once a wave");
}

// A member that is first at a later wave joins the frame another member is still filling for an earlier one, so the expert is read once; outside a group such a pull reads the file itself.
void group_joins_a_filling_frame() {
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, reads());
    tier.add_layer(kExperts, 4, kStride, {}, {});
    const Wave early({{0, 3}}), late({{1, 3}});
    const auto take = [&](const Wave& w, uint64_t step, uint32_t member, Tier::Use& u) {
        backend::ExpertWave wave;
        wave.share = {step, 0, member, 2};
        tier.take(0, w.pairs.data(), w.n(), &u, wave);
    };
    Tier::Use fills, follows, joins, last, alone;
    const Wave third({{0, 4}});
    take(early, 1, 0, fills), take(early, 1, 1, follows), take(late, 2, 1, joins);
    require(fills.fill && follows.frame == fills.frame && follows.joined && !follows.fill, "a member did not wait for the frame the first of its wave fills");
    require(!fills.waited && follows.waited, "a member that joined the read of the first of its wave is not told as waiting for it");
    require(joins.frame == fills.frame && joins.joined && !joins.fill && tier.counts().met_filling == 0, "a later wave's first member did not join the frame another member is filling");
    tier.take(0, early.pairs.data(), 1, &alone);
    require(!alone.frame && tier.counts().met_filling == 1, "a pull outside the group joined a member's read");
    require(!tier.counts().apart, "a group's pulls that share a frame, or a pull outside it, counted as read by every member");
    {
        Tier none(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(0); }, reads());
        none.add_layer(kExperts, 4, kStride, {}, {});
        Tier::Use u[2];
        for (uint32_t m = 0; m < 2; ++m) none.take(0, early.pairs.data(), 1, &u[m], {0, false, false, false, ~uint64_t(0), false, {1, 0, m, 2}});
        require(!u[0].frame && !u[1].frame && none.counts().apart == 1, "a group's pull without a frame counted " + std::to_string(none.counts().apart) + " times as read by every member");
        for (const Tier::Use& each : u) none.done(&each, 1, true);
    }
    tier.done(&alone, 1, true), tier.done(&fills, 1, true);
    require(joined_came(tier, follows) && joined_came(tier, joins), "a joined read did not land");
    tier.done(&follows, 1, true), tier.done(&joins, 1, true);
    take(late, 2, 0, last);
    require(last.frame == fills.frame && !last.fill && !last.joined, "the wave's other member did not find the frame filled");
    require(joins.waited && !last.waited, "a member that found the frame filled is told as waiting for the read its first member joined");
    tier.done(&last, 1, true);
    require(tier.counts().fills == 1 && tier.counts().used == 1 && tier.counts().held == 1, "a joined frame was read again or lost");
    // A member that comes after the read of the first of its wave has ended waits for nothing.
    Tier::Use starts, late_one;
    take(third, 3, 0, starts);
    tier.done(&starts, 1, true);
    take(third, 3, 1, late_one);
    require(starts.fill && late_one.frame == starts.frame && !late_one.fill && !late_one.joined && !late_one.waited, "a member that came after the read of the first of its wave is told as waiting for it");
    tier.done(&late_one, 1, true);
}

// A read that fails on the member that came first loses the frame for all: the others read the file themselves, and the expert is in no frame after.
void group_read_fails(const Fixture& f) {
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, reads());
    tier.add_layer(kExperts, 64, kStride, {}, {});
    Reader a(f, &tier), b(f, &tier);
    const Wave w{{0, 3}};
    bool threw = false;
    try {
        a.part(w, 9, {1, 0, 0, 2});
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw && b.part(w, 1, {1, 0, 1, 2}) == 0 && b.holds(0, 3, 1) && !tier.holds(0, 3), "a failed read of a group's first member reached another, or its frame stayed");
    require(tier.counts().used == 0 && b.copy(w, 0) == 0 && b.holds(0, 3, 0), "the frame of a failed read was not free again");
}

// A member that comes to a wave after the read its first member joined failed gets no frame and joins nothing, so it reads the expert from the file itself, whether or not the first has let the frame go.
void group_joined_read_fails(const Fixture& f) {
    for (const bool ring : {false, true})
        for (const uint32_t members : {2u, 4u})
            for (const bool gone : {true, false}) {
                Overlap o(f, 2, 32, Ring::kHalf);
                // The last expert's last stack lies past the end of the file the tier reads ahead from, and where it belongs for the members' own reads.
                const format::FileReader* const file[3] = {&o.file, &o.file, &o.file};
                const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.bytes.size() + 1 - kExperts * kStride[2]};
                o.tier.source(0, file, at);
                o.hold(ReadClass::prompt);
                o.hold(ReadClass::forecast);
                o.tier.expect(1);
                const uint32_t whole = kExperts - 2, bad = kExperts - 1;
                const Wave w{{{0, whole}, {1, bad}}, false};
                const auto wave = [&](uint32_t m) { return backend::ExpertWave{1, false, true, false, ~uint64_t(0), false, {1, 0, m, members}}; };
                Tier::Use first[2];
                o.tier.take(0, w.pairs.data(), 2, first, wave(0));
                require(first[0].joined && first[1].joined, "a group's first member did not join the reads ahead under way for it");
                o.let(ReadClass::prompt);
                o.let(ReadClass::forecast);
                require(joined_came(o.tier, first[0]) && !joined_came(o.tier, first[1]) && first[1].failed, "the read past the file's end did not fail, or another did");
                if (gone) o.tier.give_up(first[1]);
                for (uint32_t m = 1; m < members; ++m) {
                    if (ring) {
                        Reader b(f, &o.tier);
                        b.copy(w, 1, false, 0, 1, false, {1, 0, m, members});
                        for (int i = 0; i < 3; ++i) require(!std::memcmp(b.ring[i].data(), first[0].frame + o.s.shape.at[i], kStride[i]), "a member that came after a read ended got other bytes than its frame's");
                        require(b.holds(1, bad, 1), "a member that came after a failed read got other bytes than its own file's");
                        continue;
                    }
                    Tier::Use u[2];
                    o.tier.take(0, w.pairs.data(), 2, u, wave(m));
                    require(u[0].frame == first[0].frame && !u[0].joined, "a member that came after a read ended did not get its frame, or waits for it");
                    require(!u[1].frame && !u[1].fill && !u[1].joined, "a member that came after a failed read still waits for it");
                    require(!o.tier.await(u, 2, [] { return false; }), "a member that came after a failed read has news to wait for");
                    o.tier.done(u, 2, true);
                }
                if (!gone) o.tier.give_up(first[1]);
                o.tier.done(first, 2, true);
                require(!o.tier.holds(0, bad) && o.tier.counts().came_late == members - 1, "the frame of a failed read serves, or a member that came after it was not counted");
                o.tier.end_holds(1);
            }
}

// The same where the read was cancelled: a group's first member joins a read ahead that no name keeps any more while its last piece still runs, which only some of the passes meet.
void group_joined_read_cancelled(const Fixture& f) {
    format::ReadQueue q(1, 1, 256, true, 2);
    const std::vector<float> none(kExperts, 0.0f);
    std::vector<float> p = none;
    p[9] = 1;
    const Wave w({{0, 9}});
    size_t met = 0;
    for (uint64_t pass = 1; pass <= 4000 && met < 8; ++pass) {
        Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, q);
        for (int l = 0; l < 2; ++l) tier.add_layer(kExperts, 2, kStride, {0}, {});
        Reader r(f, &tier);
        const format::FileReader* const file[3] = {&r.file, &r.file, &r.file};
        const uint64_t at[3] = {f.at(0, 0), f.at(0, 1), f.at(0, 2)};
        tier.source(1, file, at);
        const auto follow = tier.begin_pass(pass, false);
        tier.foresee(1, {pass}, {{7, p}});
        for (uint64_t i = 0; i < pass % 40; ++i) std::this_thread::yield();
        tier.foresee(1, {pass}, {{7, none}});
        Tier::Use u[2];
        const auto take = [&](uint32_t m) { tier.take(1, w.pairs.data(), 1, &u[m], {0, false, false, false, ~uint64_t(0), false, {1, 0, m, 2}}); };
        take(0);
        if (u[0].joined && !joined_came(tier, u[0])) {
            ++met;
            tier.give_up(u[0]);
            take(1);
            require(!u[1].frame && !u[1].fill && !u[1].joined, "a member that came after a cancelled read still waits for it");
            require(!tier.await(&u[1], 1, [] { return false; }), "a member that came after a cancelled read has news to wait for");
            tier.done(&u[0], 1, true);
        } else {
            take(1);
            tier.done(&u[0], 1, true);
            require(joined_came(tier, u[1]), "a member did not get the frame of a read that ended whole");
        }
        tier.done(&u[1], 1, true);
        tier.settle();
    }
    require(met, "no pass joined a read that was being cancelled, so the case was not exercised");
}

// A frame waits for the group's last member, whatever the budget does, and one that never comes to a wave lets go at the next it comes to.
// Members that pull other experts in one wave, or repeat one pull for another, are refused.
void group_waits_for_its_last(const Fixture& f) {
    std::optional<size_t> room = (100 + 4) * frame();
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 100 * frame(), [&] { return room; }, reads());
    tier.add_layer(kExperts, 64, kStride, {}, {});
    Reader a(f, &tier), b(f, &tier);
    a.part(Wave({{0, 3}}), 0, {1, 0, 0, 2});
    a.part(Wave({{1, 5}}), 0, {1, 1, 0, 2});
    room = 0;
    tier.refresh(true);
    require(tier.holds(0, 3) && tier.holds(0, 5), "a shrink took a frame a group's member had yet to read");
    require(b.part(Wave({{1, 5}}), 1, {1, 1, 1, 2}) == 1 && b.holds(0, 5, 0), "a member that passed a wave by did not get the next one's frame");
    tier.refresh(true);
    require(!tier.holds(0, 3) && !tier.holds(0, 5) && tier.counts().held == 0, "a wave a member never came to kept its frame");
    room = (100 + 4) * frame();
    tier.refresh(true);
    a.part(Wave({{0, 7}}), 0, {2, 0, 0, 2});
    bool threw = false;
    try {
        b.part(Wave({{0, 8}}), 0, {2, 0, 1, 2});
    } catch (const std::runtime_error&) {
        threw = true;
    }
    room = 0;
    tier.refresh(true);
    require(threw && tier.counts().held == 0, "members of a group pulled other experts in one wave, or the refusal kept a frame");
    room = (100 + 4) * frame();
    tier.refresh(true);
    a.part(Wave({{0, 7}, {1, 8}}), 0, {3, 0, 0, 2});
    threw = false;
    try {
        b.part(Wave({{0, 7}, {0, 7}}), 0, {3, 0, 1, 2});
    } catch (const std::runtime_error&) {
        threw = true;
    }
    room = 0;
    tier.refresh(true);
    require(threw && tier.counts().held == 0, "a member's repeated pull stood for another pull of the group's wave, or the refusal kept a frame");
}

// A held pass's waves of a group's two members keep one frame an expert for the pass in the layer they share.
// The pass's end, after a fault too, lets each go once: a decode pull ranks against them again, and the next pass's waves of both members take them.
void group_held_ends_once(const Fixture& f) {
    Tier tier(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(2 * frame()); }, reads());
    // Layer 0 has no card slots, so its decode pulls rank by their whole need, above the held layer's experts.
    for (int l = 0; l < 2; ++l) tier.add_layer(kExperts, l ? 2 : 0, kStride, {}, {});
    Reader a(f, &tier), b(f, &tier), r(f, &tier);
    const auto both = [&](const Wave& w, uint64_t pass, uint64_t step) {
        a.copy(w, 0, false, 1, pass, false, {step, 0, 0, 2});
        b.copy(w, 0, false, 1, pass, false, {step, 0, 1, 2});
        for (size_t p = 0; p < w.n(); ++p) require(a.holds(p, w.pairs[2 * p] & 0xffff, 0) && b.holds(p, w.pairs[2 * p] & 0xffff, 0), "a member of a held group's wave got another expert");
    };
    both(Wave({{0, 1}, {1, 2}}, false), 1, 1);
    require(tier.holds(1, 1) && tier.holds(1, 2) && tier.counts().used == 2 && tier.counts().held_reads == 2, "a held group's wave took other than one frame an expert");
    r.copy(Wave{{0, 3}}, 0);
    require(!tier.holds(0, 3) && tier.holds(1, 1) && tier.holds(1, 2), "a decode pull took a frame a held group pass keeps");
    tier.end_holds(1);
    r.copy(Wave{{0, 3}, {1, 6}}, 0);
    require(tier.holds(0, 3) && tier.holds(0, 6), "a held group pass's end left its frames kept");
    both(Wave({{0, 4}, {1, 5}}, false), 2, 2);
    require(tier.holds(1, 4) && tier.holds(1, 5), "the next held group pass found a frame its ended pass still pinned");
    tier.end_holds(2);
}

// The prompt's stream reads an expert once for a whole group: members on threads of their own join its reads or find its frames, whichever comes first, and their own sources point at other bytes.
void group_joins_the_stream(const Fixture& f) {
    for (int i = 0; i < 40; ++i) {
        Streamed s(f, 3, 3 * kExperts, {0, 1, 2});
        Reader b(f, &s.tier);
        s.tier.expect(1);
        for (const uint32_t l : {0u, 1u}) {
            const Wave w({{0, uint32_t(kExperts - 1)}, {1, 3}}, false);
            auto other = std::async(std::launch::async, [&] { b.copy(w, 1, false, l, 1, true, {l + 1, 0, 1, 2}); });
            s.r.copy(w, 1, false, l, 1, true, {l + 1, 0, 0, 2});
            other.get();
            for (size_t p = 0; p < 2; ++p) require(s.r.holds(p, w.pairs[2 * p] & 0xffff, 0) && b.holds(p, w.pairs[2 * p] & 0xffff, 0), "a member's pull beside the stream got other bytes than the stream read");
        }
        s.tier.end_holds(1);
        s.settle();
        const Tier::Counts c = s.counts();
        require(c.held_reads == 0 && c.stream_used == 4 && c.stream_reads == c.stream_used + c.stream_unused + c.stream_dropped + c.stream_taken, "a group's pulls read again what the stream reads, or a read was not accounted for");
    }
}

// A group's cards of one kind read a frame in place through the tier's one registration, and it stays until the last of them lets it go.
void group_reads_in_place(const Fixture& f) {
    PinDevice dev[2];
    std::optional<size_t> room = (100 + 4) * frame();
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 100 * frame(), [&] { return room; }, reads());
    tier.add_layer(kExperts, 64, kStride, {}, {});
    Reader a(f, &tier), b(f, &tier);
    a.back = &dev[0], b.back = &dev[1];
    a.part(Wave({{0, 3}}), 0, {1, 0, 0, 2}), b.part(Wave({{0, 3}}), 1, {1, 0, 1, 2});
    a.held.release(), b.held.release();
    for (int i = 0; i < 5000 && tier.counts().pinned < 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    a.part(Wave({{0, 3}}), 1, {2, 0, 0, 2}), b.part(Wave({{0, 3}}), 1, {2, 0, 1, 2});
    require(a.in_frame(0, 3) && b.in_frame(0, 3) && dev[0].pins.made + dev[1].pins.made == 1, "a group's members did not read one registered frame in place");
    room = 0;
    a.held.release();
    tier.refresh(true);
    require(tier.holds(0, 3), "a shrink took a frame a member still read in place");
    b.held.release();
    tier.refresh(true);
    require(!tier.holds(0, 3), "a released frame of a group stayed");
}

// A group's members read from the file at widths 2 and 4: a gate and an up cut by rows, a down cut by columns in runs of 306 bytes at width 4.
// The first member's wave reads each stack whole into the frame, from which every member copies its runs; a second wave is served from the frames, and without a tier each member reads its own.
void group_frames_from_file(const std::filesystem::path& dir) {
    using backend::ExpertShape;
    constexpr size_t kRow = 1224, kWhole[3] = {4896, 9792, 40 * kRow}, kN = 8;
    std::vector<uint8_t> bytes(kN * (kWhole[0] + kWhole[1] + kWhole[2]));
    uint32_t x = 20261222;
    for (uint8_t& b : bytes) x = x * 1664525u + 1013904223u, b = uint8_t(x >> 24);
    const std::filesystem::path path = dir / "group.bin";
    std::ofstream(path, std::ios::binary).write((const char*)bytes.data(), (std::streamsize)bytes.size());
    format::FileReader file(path.u8string());
    const uint64_t first[3] = {0, kN * kWhole[0], kN * (kWhole[0] + kWhole[1])};
    core::JobThreads pool{2};
    for (const size_t width : {size_t(2), size_t(4)}) {
        std::vector<backend::ExpertSlots> c(width);
        std::vector<ExpertShape> shares;
        for (size_t m = 0; m < width; ++m) {
            c[m].n_expert = kN;
            for (size_t i = 0; i < 3; ++i) {
                const size_t share = kWhole[i] / width, col = kRow / width;
                c[m].stack[i].stride = share, c[m].stack[i].file = &file, c[m].stack[i].file_at = first[i];
                c[m].stack[i].part = i < 2 ? ExpertShape::Part{kWhole[i], m * share, share, share} : ExpertShape::Part{kWhole[i], m * col, col, kRow};
            }
            shares.push_back(c[m].shape());
        }
        const auto byte = [&](size_t m, size_t i, size_t e, size_t k) {
            const size_t col = kRow / width;
            return bytes[first[i] + e * kWhole[i] + (i < 2 ? m * shares[m].stride[i] + k : k / col * kRow + m * col + k % col)];
        };
        const auto holds = [&](size_t m, const std::vector<uint8_t> (&ring)[3], size_t p, size_t e) {
            bool same = true;
            for (size_t i = 0; i < 3; ++i)
                for (size_t k = 0; k < shares[m].stride[i]; ++k) same = same && ring[i][p * shares[m].stride[i] + k] == byte(m, i, e, k);
            return same;
        };
        const ExpertShape stored = shares[0].stored();
        Tier tier(stored.end, kN, 0, [&] { return std::optional<size_t>(8 * Tier::whole_pages(stored.end)); }, reads());
        tier.add_layer(kN, 2, stored, {}, {});
        const auto wave = [&](const Wave& w, uint64_t step, backend::ExpertSlots* const* members, bool tiered) {
            for (size_t m = 0; m < width; ++m) {
                backend::ExpertSlots& cm = *members[m];
                cm.tier = tiered ? &tier : nullptr;
                Ring::Source s = source(cm, 1, backend::HeldStep::none, 0, {step, 0, uint32_t(m), uint32_t(width)});
                std::vector<uint8_t> ring[3];
                uint8_t* to[3];
                for (size_t i = 0; i < 3; ++i) ring[i].assign(Ring::kMaxHalf * shares[m].stride[i], 0), to[i] = ring[i].data();
                Wave copy = w;
                Ring::Held held;
                Ring::Paths paths;
                copy_wave(s, copy.pairs.data(), copy.n(), to, 0, pool, held, paths);
                for (size_t p = 0; p < w.n(); ++p) require(holds(m, ring, p, w.pairs[2 * p] & 0xffff), "a member's entry from the file is not its share of the expert");
            }
        };
        std::vector<backend::ExpertSlots*> members;
        for (backend::ExpertSlots& cm : c) members.push_back(&cm);
        wave(Wave({{0, 3}, {1, 6}}), 1, members.data(), true);
        const Tier::Counts one = tier.counts();
        require(one.fills == 2 && one.hits == 0, "a group's wave from the file was not one demand an expert");
        wave(Wave({{0, 6}, {1, 3}}), 2, members.data(), true);
        require(tier.counts().fills == 2 && tier.counts().hits == one.hits + 2, "a group's second wave of the same experts read the file again");
        wave(Wave({{0, 5}}), 3, members.data(), false);
        // Pieces of the down share that start and end inside its runs, read alone from the file.
        for (size_t m = 0; m < width; ++m) {
            c[m].tier = nullptr;
            const Ring::Source s = source(c[m], 2);
            for (const size_t at : {size_t(0), size_t(100), size_t(305), size_t(306), size_t(611)})
                for (const size_t len : {size_t(1), size_t(206), size_t(306), size_t(307), size_t(3 * 306 + 50)}) {
                    const size_t from = std::min(at, shares[m].stride[2] - len);
                    std::vector<uint8_t> got(len);
                    Ring::copy_expert(s, 2, 7, from, got.data(), len);
                    bool same = true;
                    for (size_t k = 0; k < len; ++k) same = same && got[k] == byte(m, 2, 7, from + k);
                    require(same, "a piece of a member's down share read from the file is not its bytes");
                }
        }
    }
}

// While a wave waits for the disk the copies nobody waits for yet go on: its read stands behind others that end only once three turns were asked for.
void disk_wait_goes_on(const Fixture& f) {
    LandDevice dev;
    format::ReadQueue queue(1, 1);
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 4 * frame(), [] { return std::optional<size_t>(4 * frame()); }, queue);
    tier.add_layer(kExperts, 4, kStride, {}, {});
    format::FileReader file(f.path.u8string());
    Ring::Source s{};
    s.shape = kStride, s.tier = &tier, s.reply = true;
    for (int i = 0; i < 3; ++i) s.file[i] = &file, s.file_at[i] = f.at(0, i);
    std::vector<uint8_t> ring[3], first(16);
    uint8_t* to[3];
    for (int i = 0; i < 3; ++i) ring[i].resize(kStride[i]), to[i] = ring[i].data();
    std::atomic<int> turns{0};
    dev.beside = [&] { return ++turns < 3; };
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    const format::ReadQueue::Id before = queue.submit(format::ReadQueue::Class::demand, file, 0, first.data(), first.size(), [&](bool) {
        while (turns < 3 && std::chrono::steady_clock::now() < until) std::this_thread::yield();
    });
    uint32_t pair[2] = {5, 1};
    core::JobThreads pool(1);
    Ring::Held held;
    Ring::Paths paths;
    const backend::BufferPtr words = static_cast<backend::Backend&>(dev).alloc(Ring::Landing::kWords * sizeof(uint64_t));
    {
        Ring::Landing landing(dev, s, pair, 0, 1, true, *words, 0);
        copy_wave(s, pair, 1, to, 0, pool, held, paths, &landing);
    }
    queue.wait(before);
    held.release();
    require(turns >= 3, "the copies nobody waits for stood still while a wave waited for the disk");
    require(!std::memcmp(ring[0].data(), f.bytes.data() + f.at(0, 0) + 5 * kStride[0], kStride[0]), "a wave that let copies go on read other bytes");
}

// A case names itself as it starts, so a run that is cut says where it stood.
#define CASE(...) (std::cout << "expert tier: " #__VA_ARGS__ << std::endl, __VA_ARGS__)

// The tier's needs, forecasts, streams, held passes, open layers, closes and faults.
void tier_cases(const Fixture& f) {
    CASE(shares_cover_an_expert());
    CASE(reuse_reads_no_file(f));
    CASE(hot_outranks_cold(f));
    CASE(need_counts_every_pick());
    CASE(device_alone_counts_picks());
    CASE(shrink_frees_idle(f));
    CASE(running_request_counts());
    CASE(requests_counted_together());
    CASE(shared_pull_asks_by_picks(f));
    CASE(next_request_carries());
    CASE(turns_without_memory());
    CASE(ended_request_leaves());
    CASE(ends_time_the_next_request());
    CASE(profile_starts_needs());
    CASE(shared_row_fades());
    CASE(answer_joins_its_request());
    CASE(ended_request_awaits_no_answer());
    CASE(net_counts_follow_the_row());
    CASE(open_requests_need_alike());
    CASE(card_expert_needs_less());
    CASE(card_expert_ranks_as_copies_cease());
    CASE(prompt_turns_no_slots());
    CASE(long_reply_without_pulls());
    CASE(silent_rows_fade_alike());
    CASE(swing_returns());
    CASE(growth_is_no_swing(f));
    CASE(swing_moves_no_expert(f));
    CASE(failed_fill_takes_nothing());
    CASE(cold_take_beside_pins());
    CASE(frames_ask_no_large_pages());
    CASE(warm_serves_first_pull(f));
    CASE(warm_ranked_takes_profile_top());
    CASE(forecast_reads_ahead(f));
    CASE(step_and_its_forecast_share_frames(f));
    CASE(records_forecast_as_rows(f));
    CASE(some_rows_forecast_a_step(f));
    CASE(rows_naming_an_expert_weigh(f));
    CASE(reads_ahead_by_saving(f));
    CASE(forecast_rows_lent());
    CASE(forecast_only_where_it_serves(f));
    CASE(reads_ahead_by_probability(f));
    CASE(chance_follows_place(f));
    CASE(chance_follows_layer(f));
    CASE(places_fit_their_layer());
    for (const bool picked : {true, false}) CASE(picked_read_ahead_waits_for_its_pull(f, picked));
    CASE(higher_need_cancels_read_ahead(f));
    CASE(forecast_weighs_as_picks(f));
    CASE(unread_frame_ranks_by_need(f));
    CASE(forecast_takes_second_copy_first(f));
    CASE(step_ends_its_forecasts(f));
    CASE(next_names_follow_their_replies(f));
    CASE(route_head_reads_ahead(f));
    CASE(route_head_orders_stream(f));
    CASE(route_head_two_passes(f));
    for (bool first : {false, true}) CASE(sources_join_before_a_cancel(f, first));
    CASE(cancelled_read_settles_what_it_pushed_out(f));
    CASE(named_again_while_cancelled(f));
    CASE(frames_in_step(f));
    CASE(prompt_displaces_none(f));
    CASE(slot_record_follows_cards());
    CASE(slot_record_after_rollback());
    CASE(adds_from_runs());
    CASE(links_count_busy_time(f));
    CASE(held_layer_reads_once(f));
    CASE(held_layers_by_pass(f));
    CASE(held_survives_unheld_wave(f));
    CASE(early_layer_turns_ordinary(f));
    CASE(behind_every_pass(f));
    CASE(stream_reads_next_layer(f));
    CASE(stream_gives_way(f));
    CASE(stream_leaves_running_room(f));
    CASE(stream_between_two_passes(f));
    CASE(stream_tail_takes_free_frames(f));
    CASE(stream_skips_failed_read(f));
    CASE(stream_ends_with_its_pass(f));
    CASE(pass_ends_without_memory(f));
    CASE(step_names_its_pass());
    CASE(plan_has_no_empty_round(f));
    CASE(plan_takes_view(f));
    CASE(plan_follows_the_tier(f));
    CASE(open_layer_lends_by_need(f));
    CASE(open_layer_spares_layers_ahead(f));
    CASE(open_layer_spares_resident_ahead(false));
    CASE(open_layer_spares_resident_ahead(true));
    CASE(open_layer_lends_passed_resident());
    CASE(close_keeps_needed_experts(f));
    CASE(close_copies_needed_experts(f));
    CASE(close_beside_others(f));
    CASE(close_leaves_experts(f));
    CASE(replies_keep_needed_slots());
    CASE(room_names_nothing(f));
    CASE(uneven_layers_lend_room(f));
    CASE(fault_keeps_lent_lists(f));
    CASE(ring_waits_for_no_tier(f));
    CASE(fault_forgets_returned_slot(f));
    for (bool leaves : {false, true}) CASE(group_fault_outdates_waves(f, leaves));
    CASE(fault_at_told(f));
    CASE(fault_empties_unserved_layer(f));
    CASE(fault_empties_lent_room(f));
    CASE(fault_during_reset(f));
    CASE(fault_between_pools(f));
    CASE(drain_ends_looks(f));
    CASE(faulted_ring_takes_no_wave(f));
    CASE(ring_closes_and_ends_holds(f));
    CASE(rolled_back_pass_leaves_other_hold(f));
}

// Many random waves, which read the most from the disk.
void wave_cases(const std::filesystem::path& dir, const Fixture& f) {
    CASE(random_slots_hold_the_file(dir));
    CASE(late_copies_back_hold_the_file(f));
}

// The ring and the device beside the tier: tickets, landings, registered frames, copies back and guesses.
void ring_cases(const std::filesystem::path& dir, const Fixture& f) {
    CASE(ended_pass_by_its_own_waves(f));
    CASE(empty_wave_leaves_reused_half(f));
    CASE(late_ticket_fills(f));
    CASE(device_reads_frames_in_place(f));
    CASE(registrar_counts_a_throw());
    CASE(drop_waits_beside_the_reader(f));
    CASE(registrar_outlives_tier(f));
    CASE(ring_holds_frames_a_half(f));
    CASE(disk_wait_goes_on(f));
    CASE(ring_lands_frames(f));
    CASE(waves_overlap(f));
    CASE(joined_wave_has_one_beside(f));
    CASE(ended_joins_are_news_once(f));
    CASE(group_raises_joined_reads(f));
    CASE(next_wave_lands_beside_a_read(f));
    for (const size_t members : {1, 2, 4})
        for (size_t m = 0; m < members; ++m)
            for (const bool down : {false, true}) CASE(queued_landing_waits_for_backs(f, members, m, down));
    CASE(runs_without_an_engine_stay_in_place(f));
    CASE(next_wave_is_looked_at_while_a_read_is_held(f));
    CASE(failure_ends_both_waves(f));
    CASE(refused_read_fails_its_wave(f));
    CASE(empty_wave_beside_a_read(f));
    CASE(overlapped_waves_evict(f));
    for (const size_t members : {size_t(2), size_t(4)}) CASE(overlapped_waves_evict(f, members));
    CASE(group_join_still_reads());
    CASE(leaver_takes_registered_frame(f));
    CASE(late_failed_copy_back(f));
    CASE(group_card_without_copies(f));
    CASE(one_copy(f));
    CASE(load_registers_after(f));
    CASE(leaver_causes(f));
    CASE(prompt_leaves_layers_ahead(f));
    CASE(held_pass_keeps_its_leavers(f));
    CASE(prompt_rows_weigh(f));
    CASE(prompt_pass_ends(f));
    CASE(one_reader_a_layer());
    CASE(moved_slot_keeps_its_expert(f));
    CASE(guess_holds_ready_frame(f));
    CASE(router_copy_keeps_bits());
    CASE(stage_counts_what_landed(f));
    CASE(ring_copies_guess_ahead(f, false));
    CASE(ring_copies_guess_ahead(f, true));
    CASE(group_takes_no_guess(f));
    for (const bool flying : {true, false})
        for (const bool refuse : {false, true}) CASE(landing_joins_part_of_a_guess(dir, flying, refuse));
    for (const bool fails : {false, true}) CASE(joined_read_lands_by_stack(dir, fails));
    CASE(guess_wait_ends_on_tag(f));
    CASE(guess_follows_router(f));
    CASE(newest_step_guessed_first(f));
    CASE(guesses_follow_their_pass(f));
    CASE(forecast_covers_tiered_layers());
    CASE(record_is_one_steps());
    CASE(record_makes_guess(f));
    CASE(second_run_names(f));
    CASE(group_reads_once(f));
    CASE(group_joins_a_filling_frame());
    CASE(group_read_fails(f));
    CASE(group_joined_read_fails(f));
    CASE(group_joined_read_cancelled(f));
    CASE(group_waits_for_its_last(f));
    CASE(group_held_ends_once(f));
    CASE(group_joins_the_stream(f));
    CASE(group_reads_in_place(f));
    CASE(group_readers_race(f));
    CASE(group_frames_from_file(dir));
}

int main(int argc, char** argv) {
    try {
        const std::string part = argc > 2 ? argv[2] : "";
        const bool all = argc == 2, random = part == "random";
        if (!all && !(argc == 3 && (part == "tier" || part == "waves" || part == "ring")) && !(random && (argc == 3 || argc == 6))) throw std::runtime_error("usage: llmx-expert-tier-test DIRECTORY [tier | waves | ring | random [FIRST_SEED SEEDS STEPS]]");
        const std::filesystem::path dir = std::filesystem::u8path(argv[1]);
        std::filesystem::create_directories(dir);
        if (random) {
            std::vector<uint64_t> seeds = kept_seeds();
            if (argc == 6) seeds.resize(std::stoull(argv[4])), std::iota(seeds.begin(), seeds.end(), std::stoull(argv[3]));
            random_sequences(dir, seeds, argc == 6 ? std::stoull(argv[5]) : 400, argc == 3);
            return 0;
        }
        const Fixture f = make_file(dir);
        if (all || part == "tier") tier_cases(f);
        if (all || part == "waves") wave_cases(dir, f);
        if (all || part == "ring") ring_cases(dir, f);
        std::cout << "expert tier: " << checks << " checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "expert tier: " << e.what() << "\n";
        return 1;
    }
}
