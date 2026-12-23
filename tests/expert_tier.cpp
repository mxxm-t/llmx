// backend::ExpertTier through ExpertRing::copy_wave: a later pull of a kept expert reads no file bytes, a hot expert outranks a newer cold one, and a device that pins frames reads them in place.
// A shrink frees only frames nothing holds, the load's warm frames serve a first pull, and the load warms the routing profile's most picked, the cards' own only with room past every other.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <cstdlib>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <typeinfo>
#include <vector>

#include "backends/cpu/cpu_backend.hpp"
#include "backends/expert_ring.hpp"
#include "backends/expert_tier.hpp"
#include "core/job_threads.hpp"
#include "format/file_reader.hpp"

// Whether this thread's allocations fail, for the calls that must end a pass with no memory left.
thread_local bool no_memory = false;
void* operator new(std::size_t n) {
    if (void* const p = no_memory ? nullptr : std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

int checks = 0;

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

using Ring = backend::ExpertRing;
// The tier with each layer's table of picks, as its card would keep it (ExpertSlots::picks): a wave a test takes itself has one row more pick each of its experts, a prompt's or a reply's.
struct Tier : backend::ExpertTier {
    using backend::ExpertTier::ExpertTier;
    std::vector<std::vector<uint32_t>> picked;
    uint32_t add_layer(size_t n_expert, size_t slots, const backend::ExpertShape& shape, const std::vector<uint32_t>& cards, const std::vector<double>& seed, size_t pool = ~size_t(0), const std::vector<uint32_t>& dealt = {}) {
        const uint32_t l = backend::ExpertTier::add_layer(n_expert, slots, shape, cards, seed, pool, dealt);
        picked.emplace_back(n_expert, 0u);
        heard_from(l, picked.back().data());
        return l;
    }
    void pick(uint32_t layer, const uint32_t* pairs, size_t n) {
        for (size_t p = 0; p < n; ++p) picked.at(layer).at(pairs[2 * p] & 0xffffu) += kPick;
    }
    void take(uint32_t layer, const uint32_t* pairs, size_t n, Use* uses, const backend::ExpertWave& wave = {}) {
        pick(layer, pairs, n);
        backend::ExpertTier::take(layer, pairs, n, uses, wave);
    }
};

constexpr size_t kExperts = 16;
constexpr size_t kStride[3] = {4096, 4096, 8192};

// The file: two regions of three stacks of kExperts experts each, the second holding other bytes, so a pull whose source points at it shows whether the file was read.
struct Fixture {
    std::filesystem::path path;
    std::vector<uint8_t> bytes;
    uint64_t at(int region, int i) const {
        uint64_t a = uint64_t(region) * kExperts * (kStride[0] + kStride[1] + kStride[2]);
        for (int j = 0; j < i; ++j) a += kExperts * kStride[j];
        return a;
    }
    uint8_t byte(int region, int i, size_t e, size_t k) const { return bytes[at(region, i) + e * kStride[i] + k]; }
};

Fixture make_file(const std::filesystem::path& dir) {
    Fixture f;
    f.path = dir / "experts.bin";
    f.bytes.resize(2 * kExperts * (kStride[0] + kStride[1] + kStride[2]));
    uint32_t x = 20261217;
    for (uint8_t& b : f.bytes) x = x * 1664525u + 1013904223u, b = uint8_t(x >> 24);
    std::ofstream(f.path, std::ios::binary).write((const char*)f.bytes.data(), (std::streamsize)f.bytes.size());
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
    format::FileReader file;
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
    Reader(const Fixture& fx, Tier* t) : f(fx), file(fx.path.u8string()), tier(t) {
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
    size_t copy(Wave w, int region, bool one_row = true, uint32_t layer = 0, uint64_t pass = 0, bool last = false) {
        const Ring::Source s = source(region, one_row, layer, pass, last);
        if (tier) tier->tick(Tier::kPick), tier->pick(layer, w.pairs.data(), w.n());
        uint8_t* const to[3] = {ring[0].data(), ring[1].data(), ring[2].data()};
        const size_t host = Ring::copy_wave(s, w.pairs.data(), w.n(), to, base, pool, held, paths);
        pulls += w.n();
        words.clear();
        for (size_t p = 0; p < w.n(); ++p) words.push_back(w.pairs[2 * p + 1]);
        return host;
    }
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
        for (int i = 0, off = 0; i < 3; off += int(kStride[i]), ++i)
            if (!std::equal(at + off, at + off + kStride[i], f.bytes.begin() + (std::ptrdiff_t)(f.at(0, i) + e * kStride[i]))) return false;
        return true;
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
    tier.add_layer(kExperts, 64, kStride, {}, {});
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

// Eviction by decayed pulls keeps the hot expert over newer cold ones, which take the stalest cold one's frame.
// A card resident ranks by its need like any other, since no wave copies it back when it leaves its card.
void hot_outranks_cold(const Fixture& f) {
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, reads());
    tier.add_layer(kExperts, 64, kStride, {}, {});
    Reader r(f, &tier);
    r.copy(Wave{{0, 0}}, 0), r.copy(Wave{{1, 1}}, 0), r.copy(Wave{{2, 2}}, 0), r.copy(Wave{{3, 3}}, 0);
    for (int i = 0; i < 3; ++i) r.copy(Wave{{0, 0}}, 1);
    for (uint32_t e = 4; e < 10; ++e) r.copy(Wave{{e, e}}, 0);
    require(tier.holds(0, 0), "the hot expert went for newer cold ones");
    require(tier.holds(0, 9) && !tier.holds(0, 1) && tier.counts().evicted == 6, "a newer cold expert did not take the stalest cold one's frame");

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
    pull(1, 8);
    require(card.holds(0, 6) && !card.holds(0, 7) && card.holds(0, 8), "the hot expert a card has held through its slots' pulls lost its frame to a lower need");
}

// The kernel's flags of the mapping that starts at `p` from /proc/self/smaps, with a space at each end; empty where there is no such mapping or no such file.
std::string mapping_flags(const void* p) {
    std::ifstream in("/proc/self/smaps");
    std::string line, start;
    { std::ostringstream s; s << std::hex << std::setw(8) << std::setfill('0') << uintptr_t(p) << '-'; start = s.str(); }
    bool inside = false;
    while (std::getline(in, line)) {
        if (line.find(':') == std::string::npos || line.find(':') > line.find(' ')) inside = !line.compare(0, start.size(), start);
        else if (inside && !line.compare(0, 8, "VmFlags:")) return line.substr(8) + " ";
    }
    return {};
}

// Each commit of a frame asks for large pages for the frame's own mapping, a commit after a shrink gave the memory back too, and what they hold is whole blocks inside the frame.
void frames_ask_large_pages() {
    if (!std::ifstream("/sys/kernel/mm/transparent_hugepage/enabled")) return;
    constexpr size_t kLarge = size_t(2) << 20, bytes = 2 * kLarge + kLarge / 2;
    const size_t stride[3] = {bytes, 4096, 4096};
    size_t room = 16 * bytes;
    Tier tier(bytes + 8192, kExperts, 8 * bytes, [&] { return std::optional<size_t>(room); }, reads());
    tier.add_layer(kExperts, 1, stride, {}, {});
    for (int round = 0; round < 2; ++round) {
        uint8_t* const at = tier.warm(0, 3);
        require(at && uintptr_t(at) % kLarge == 0, "a warm frame does not start a 2 MiB block");
        require(mapping_flags(at).find(" hg ") != std::string::npos, "a committed frame did not ask for large pages");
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
        t.add_layer(kExperts, 2, kStride, {}, {});
        pull(t, 0, 6, true), pull(t, 1, 7, true), pull(t, 1, 7, true);
        t.picked[0][6] += 5 * Tier::kPick;
        require(pull(t, 1, 8, true) == false && t.holds(0, 6) && t.holds(0, 7), "an expert one row picked took the frame of one more rows picked");
        pull(t, 1, 8, true), pull(t, 1, 8, true);
        require(t.holds(0, 6) && !t.holds(0, 7) && t.holds(0, 8), "an expert its card serves lost its frame to one fewer rows picked");
        // A prompt's rows count as a reply's do, with no wave between.
        t.picked[0][9] += 20 * Tier::kPick;
        require(pull(t, 0, 9, true) && t.holds(0, 9) && t.holds(0, 6), "a prompt's picks gave no need, or the least needed expert did not go");
    }
    {
        // A count about to wrap, heard from its value at the start, and one read as it stood before.
        Tier t(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(frame()); }, reads());
        t.add_layer(kExperts, 2, kStride, {}, {});
        t.picked[0][3] = 0xfffffffeu, t.picked[0][4] = 100;
        t.heard_from(0, t.picked[0].data());
        pull(t, 0, 4, true), pull(t, 0, 4, true);
        require(t.holds(0, 4), "a first pull took no free frame");
        t.picked[0][3] += 4 * Tier::kPick;
        require(pull(t, 0, 3, true) && t.holds(0, 3) && !t.holds(0, 4), "the picks of a count past its wrap were lost, or its start counted");
        t.picked[0][3] -= 2 * Tier::kPick;
        const Wave other{{0, 5}};
        Tier::Use u[1];
        t.take(0, other.pairs.data(), 1, u), t.done(u, 1, true);
        t.picked[0][3] += 2 * Tier::kPick;
        require(!pull(t, 0, 4, true) && t.holds(0, 3), "a count read as it stood before took need away");
    }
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
    tier.add_layer(kExperts, 64, kStride, {}, {});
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
    tier.add_layer(kExperts, 64, kStride, {}, {});
    for (uint32_t e = 0; e < 4; ++e) {
        uint8_t* to = tier.warm(0, e);
        require((to != nullptr) == (e < 3), "a warm frame was refused inside the budget or given past it");
        for (int i = 0, off = 0; to && i < 3; off += int(kStride[i]), ++i) std::memcpy(to + off, f.bytes.data() + f.at(0, i) + e * kStride[i], kStride[i]);
    }
    require(tier.counts().warmed == 3 && tier.holds(0, 2) && !tier.holds(0, 3) && tier.holds(0, 2) + frame() <= tier.data() + tier.size() && tier.frame() == frame(), "the tier does not hold what the load filled");
    require(size_t(tier.holds(0, 2)) % (size_t(2) << 20) == 0 && tier.pitch() % (size_t(2) << 20) == 0 && tier.pitch() >= tier.frame() && tier.counts().held == 3, "a frame does not start a 2 MiB block of its own");
    Reader r(f, &tier);
    require(r.copy(Wave{{0, 0}, {1, 1}, {2, 2}}, 1) == 3 && r.holds(0, 0, 0) && r.holds(2, 2, 0), "a warmed expert's first pull read the file");
    // Past the warm budget an expert is read from the file, and its newer pull outranks the warm frames' older ones of the same count.
    require(r.copy(Wave{{3, 3}}, 1) == 0 && r.holds(0, 3, 1) && tier.counts().fills == 1 && tier.counts().evicted == 1, "an expert past the warm budget was served, or did not take the stalest frame");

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
    require(Ring::copy_wave(s, Wave(w).pairs.data(), w.n(), to, 0, r.pool, r.held, r.paths) == 0 && tier.holds(0, 3) && tier.holds(0, 6), "a wave did not fill its experts' frames");
    for (const uint32_t e : {3u, 6u}) {
        const uint8_t* const at = tier.holds(0, e);
        for (int i = 0; i < 3; ++i) {
            const uint8_t* const stack = at + shape.at[i];
            require(size_t(stack - tier.data()) % core::page_size() == kLead[i], "a stack of a frame's expert is not in step with its file offset");
            require(std::equal(stack, stack + kStride[i], f.bytes.begin() + (std::ptrdiff_t)(f.at(0, i) + kLead[i] + e * kStride[i])), "a frame in step does not hold its expert's bytes");
        }
    }
    require(Ring::copy_wave(s, Wave(w).pairs.data(), w.n(), to, 0, r.pool, r.held, r.paths) == 2 && r.ring[2][kStride[2] + 5] == f.bytes[f.at(0, 2) + kLead[2] + 6 * kStride[2] + 5], "a frame in step did not serve its expert");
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

// A cached step reads first where a run of it continues a reply, from the runs of its call in either order (RowRun::reply), never from their extents, and its mark gives need to the entries of its reply rows alone.
void reply_from_runs() {
    backend::ExpertSlots c;
    backend::ExpertSlots::RingCounts counts;
    c.counts = &counts;
    using R = backend::RowRun;
    const R mixed[2] = {{3, 3, false}, {4, 1, true}}, switched[3] = {{1, 1, true}, {2, 1, true}, {5, 4, false}}, replies[2] = {{1, 1, true}, {3, 1, true}}, one_prompt[1] = {{1, 1, false}};
    const R many[10] = {{1, 1, true}, {2, 2, false}, {3, 1, true}, {4, 2, false}, {5, 1, true}, {6, 2, false}, {7, 1, true}, {8, 2, false}, {9, 1, true}, {10, 2, false}};
    // Two entries a row; each stretch's end in entries and whether it continues replies.
    const auto is = [&](const R* runs, size_t n, bool reply, std::vector<std::pair<uint32_t, bool>> stretches) {
        const Ring::Source s = Ring::source(c, runs ? runs[n - 1].end : 1, {runs, n}, 2);
        bool ok = s.reply == reply && s.stretches.n == stretches.size();
        for (size_t i = 0; ok && i < stretches.size(); ++i) ok = s.stretches.end[i] == stretches[i].first && bool(s.stretches.reply >> i & 1) == stretches[i].second;
        return ok;
    };
    require(is(mixed, 2, true, {{6, false}, {8, true}}) && is(switched, 3, true, {{4, true}, {10, false}}), "a mixed step does not read first, or marks other entries than its reply rows', in one of its run orders");
    require(is(replies, 2, true, {{6, true}}), "a step of replies alone does not read first and mark every entry");
    require(is(one_prompt, 1, false, {{2, false}}) && is(nullptr, 0, false, {{2, false}}), "a one-token prompt's step, or one without runs, reads as a reply's");
    require(counts.reply_cut.load() == 0 && is(many, 10, true, {{2, true}, {4, false}, {6, true}, {8, false}, {10, true}, {12, false}, {14, true}, {20, false}}) && counts.reply_cut.load() == 1,
            "a step of more stretches than the mark takes is not counted, or loses its first ones");
}

// Each link's busy time is the time at least one transfer was on it: a wave's file reads count on the disk link, the tier's and the wave's own, its copies from memory on the card's copy link, and a wave of both is counted as mixed.
void links_count_busy_time(const Fixture& f) {
    core::LinkClock c;
    c.enter(), c.enter();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    c.leave();
    require(c.busy_ns() >= 5000000 && c.peak() == 2 && c.uses() == 2, "a link with two transfers at once did not count their time once");
    c.leave();
    const uint64_t busy = c.busy_ns();
    require(c.sum_ns() > busy && c.sum_ns() <= 2 * busy, "a link's summed time is not its transfers' own times added");
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    require(c.busy_ns() == busy && busy < 2 * 5000000 + 50000000, "an idle link counted time");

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
    for (int l = 0; l < 3; ++l) tier.add_layer(kExperts, 2, kStride, {}, {});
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
    for (const uint32_t e : {9u, 10u, 11u}) r.copy(Wave{{0, e}}, 0);
    require(tier.holds(0, 11) && !(tier.holds(2, 7) && tier.holds(2, 8)), "a held layer outlived its pass");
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
    Streamed(const Fixture& f, size_t n_layers, size_t frames, const std::vector<uint32_t>& sourced, uint64_t short_by = 0)
        : tier(kStride[0] + kStride[1] + kStride[2], n_layers * kExperts, 0, [frames] { return std::optional<size_t>(frames * frame()); }, reads()), r(f, &tier) {
        std::vector<double> need(kExperts);
        for (size_t e = 0; e < kExperts; ++e) need[e] = double(e + 1) / 1000;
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
    const Ring::Source none = Ring::source(c, 1, {}, 1), open = Ring::source(c, 1, {}, 1, backend::HeldStep::open, 5), last = Ring::source(c, 1, {}, 1, backend::HeldStep::last, 5);
    const Ring::Source prompt = Ring::source(c, 1, {}, 1, backend::HeldStep::none, 5);
    require(!none.pass && !none.held && !none.close && none.one_row, "a step of no pass was held");
    require(prompt.pass == 5 && !prompt.held && !prompt.close && prompt.one_row, "a short prompt's step did not carry its pass, or was held");
    require(open.pass == 5 && open.held && !open.close && !open.one_row && last.pass == 5 && last.held && last.close && !last.one_row, "a held step did not carry its pass, or its last step did not close");
    const auto refused = [&](backend::HeldStep held, uint64_t pass) {
        try {
            Ring::source(c, 1, {}, 1, held, pass);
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
        const Ring::Plan got = ring.plan(kExperts, c, Ring::source(c, kExperts, {}, 1)), as = Ring::plan(kExperts, kExperts, 3, Ring::kHalf, want, false);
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
    backend::MoeStep m{};
    m.router.rows = 384, m.slots = &c;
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
    // The card adds its count of picks to a need's word modulo 2^32, so what the host has heard comes off it.
    const V at_load = t.needs(A);
    t.picked[A][7] = 3 * Tier::kPick, t.picked[A][8] = 5 * Tier::kPick;
    const V heard = t.needs(A);
    require(at_load[1] > at_load[0] && uint32_t(heard[8] + t.picked[A][8]) >= 5 * Tier::kPick - 1 && uint32_t(heard[8] + t.picked[A][8]) > uint32_t(heard[7] + t.picked[A][7]) && heard[8] + 5 * Tier::kPick <= 5 * Tier::kPick + 1, "a need's word and the card's picks do not give the expert's need");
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
    Ring::copy_wave(s, pair, 1, to, 0, r.pool, r.held, r.paths);
    require(pair[1] == (Tier::kInSlot | 4) && std::equal(was.begin(), was.end(), r.ring[0].begin()) && !r.paths.no_frame && !r.paths.in_frame && t.seated(A, 10), "a pair that names a slot was read from the host");
    r.held.release();
}

// An open layer borrows its pool's empty slots first, then other layers' residents by least need above each lender's floor, never an open layer's or another pool's nor a lender's last slot, and gives them back empty at its last holder.
void open_layer_lends_by_need(const Fixture&) {
    Tier t(kStride[0] + kStride[1] + kStride[2], 4 * kExperts, 0, [] { return std::optional<size_t>(4 * frame()); }, reads());
    std::vector<double> b(kExperts, 0.0), c(kExperts, 0.0), d(kExperts, 0.0);
    b[0] = 0.5, b[1] = 0.1, b[2] = 0.3, c[0] = 0.2, c[1] = 0.05;
    const uint32_t A = t.add_layer(kExperts, 2, kStride, {0, 1}, {}, 0), B = t.add_layer(kExperts, 3, kStride, {0, 1, 2}, b, 0, {2, 3, 4});
    const uint32_t C = t.add_layer(kExperts, 3, kStride, {0, 1}, c, 0, {5, 6, 7}), D = t.add_layer(kExperts, 2, kStride, {0, 1}, d, 1);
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
        if (faulted) t.empty_pool(A);
        t.undo_lend(1, A, true);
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

// Three layers of two slots on a tier of two frames, read through a ring whose reader a gate can hold, so a wave stays queued.
struct HeldRing {
    const Fixture& f;
    GateBackend dev;
    Tier tier{kStride[0] + kStride[1] + kStride[2], 3 * kExperts, 0, [] { return std::optional<size_t>(2 * frame()); }, reads()};
    format::FileReader file;
    backend::ExpertSlots::RingCounts counts;
    bool held = true;      // whether the passes hold their layers
    uint64_t past = 0;     // added to where the file is read, so a wave past its end fails
    Ring ring{dev, Ring::kHalf, kStride};
    explicit HeldRing(const Fixture& fx) : f(fx), file(fx.path.u8string()) {
        for (int l = 0; l < 3; ++l) tier.add_layer(kExperts, 2, kStride, {}, {});
    }
    // A wave of `pass` at `layer` handed to the reader, of a step that closes the layer or not, as the step's last wave or not.
    void wave(uint32_t layer, uint64_t pass, bool close, bool last, std::initializer_list<std::pair<uint32_t, uint32_t>> pulls) {
        uint32_t* const x = (uint32_t*)const_cast<void*>(ring.exchange_buffer().host_ptr());
        Ring::Source s{};
        s.shape = kStride;
        for (int i = 0; i < 3; ++i) s.file[i] = &file, s.file_at[i] = f.at(0, i) + past;
        s.tier = &tier, s.tier_layer = layer, s.pass = pass, s.held = pass && held, s.close = close, s.one_row = !pass, s.reply = !pass, s.counts = &counts;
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
    // Whether a decode pull of layer 0's expert e, which more rows pick than any other, gets a frame, which it does unless both are kept.
    bool decode(uint32_t e) {
        tier.picked[0][e] += 100;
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
struct PinDevice final : backend::CpuBackend {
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
bool is_expert(const Fixture& f, const uint8_t* p, size_t e) {
    for (int i = 0, off = 0; i < 3; off += int(kStride[i]), ++i)
        for (size_t k = 0; k < kStride[i]; k += 509)
            if (p[off + k] != f.byte(0, i, e, k)) return false;
    return true;
}

// A device whose slots are host memory, which copies a slot back at the offsets it is given.
struct SlotDevice final : backend::CpuBackend {
    std::vector<uint8_t> slots[3];
    std::shared_ptr<void> pin_frame(void* memory, size_t) override {
        return std::shared_ptr<void>(memory, [](void*) {});
    }
    bool queue_expert_slots(const backend::ExpertSlots&, const uint32_t* from, uint8_t* const* dst, const backend::ExpertShape* const* shapes, size_t n) override {
        for (size_t p = 0; p < n; ++p)
            for (int i = 0; i < 3; ++i) std::memcpy(dst[p] + shapes[p]->at[i], slots[i].data() + from[p] * kStride[i], kStride[i]);
        return true;
    }
};

// A slot that moves to an open layer or back keeps the name of the expert whose bytes it holds until a pull overwrites it.
// That expert is then copied back by its own layer's need into its own layer's frame layout, unless a slot or a frame holds it already.
void moved_slot_keeps_its_expert(const Fixture& f) {
    // The borrower's frames start each stack where the strides end, the lender's 64 bytes in, as files at other page phases lay them.
    const backend::ExpertShape plain(kStride), shifted(kStride, {}, 64, {backend::ExpertShape::kAny, backend::ExpertShape::kAny, backend::ExpertShape::kAny});
    std::vector<double> warm(kExperts, 0.0), lender(kExperts, 0.0), borrower(kExperts, 0.0);
    warm[4] = 1, warm[5] = 1.5, warm[6] = 2, warm[7] = 2.5, warm[8] = 2.75, warm[9] = 9;
    lender[0] = 3, lender[1] = 5, lender[2] = 4, borrower[9] = 0.5;
    Tier t(shifted.end, 3 * kExperts, 0, [&] { return std::optional<size_t>(5 * Tier::whole_pages(shifted.end)); }, reads());
    // Slots 0 and 1 are A's, 2 to 4 are B's with its experts 0, 1 and 2; a layer with no slot in the pool holds the frames.
    const uint32_t A = t.add_layer(kExperts, 2, plain, {0, 1}, borrower, 0), B = t.add_layer(kExperts, 3, shifted, {0, 1, 2}, lender, 0, {2, 3, 4}), W = t.add_layer(kExperts, 1, plain, {}, warm, 1);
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
        Ring::copy_wave(s, Wave({{slot, e}}, false).pairs.data(), 1, to, 0, r.pool, r.held, r.paths);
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
    const uint32_t A = t.add_layer(kExperts, 2, kStride, {0, 1}, borrower, 0), B = t.add_layer(kExperts, 3, kStride, {0, 1, 2}, lender, 0, {2, 3, 4}), W = t.add_layer(kExperts, 1, kStride, {}, warm, 1), H = t.add_layer(kExperts, 1, kStride, {}, coming, 1);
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
        Ring::copy_wave(s, pairs.data(), pairs.size() / 2, to, 0, r.pool, r.held, r.paths);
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
    own.t.wave_queued(1);
    own.wave(0, Wave({{0, 4}, {1, 5}}, false), 1);
    own.wave(0, Wave({{0, 8}, {1, 9}}, false), 1);
    require(own.t.counts().hits == 2 && own.t.counts().passed == 2, "a prompt's leavers took the frames of experts its next wave of the layer pulled");

    // An expert the pass has on the card needs no frame of its own, so its layer's leavers take that one alone.
    BackTier spent(f, 2, {0, 1}, need, {{0, 8}, {0, 9}});
    spent.t.wave_queued(1);
    spent.wave(0, Wave({{0, 8}}, false), 1);
    require(!spent.u[0].back && spent.t.counts().ruled == 1, "a prompt's leaver took the frame its own wave reads");
    spent.wave(0, Wave({{1, 4}}, false), 1);
    require(spent.u[0].back && spent.t.holds(0, 1) && spent.t.holds(0, 9) && !spent.t.holds(0, 8), "a prompt's leaver did not take the frame of its layer's expert the pass has on the card");

    BackTier b(f, 2, {0, 1}, need, {{0, 9}, {1, 8}}, 3);
    // Pass 1 is at layer 2, 2 at layer 1, and 3 has a wave no reader has taken.
    for (const uint64_t pass : {1, 2, 3}) b.t.wave_queued(pass);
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
    const auto of = [&](std::vector<backend::RowRun> runs, HeldStep held = HeldStep::none) { return Ring::source(c, runs.back().end, {runs.data(), runs.size()}, 6, held, held == HeldStep::none ? 0 : 1); };
    const uint32_t one = Tier::kPick;
    for (const size_t step : {size_t(64), size_t(1024)})
        require(of({{step, 4096, false, 4096}}).stretches.pick[0] == one / 64, "a long prompt's row does not weigh by its prompt's rows alone");
    require(of({{64, 17200, false, 256}}).stretches.pick[0] == one / 16 && of({{64, 17200}}).stretches.pick[0] == one / 8, "a new turn's row weighs by the prefix it reuses");
    const Ring::Source mixed = of({{1, 1, true}, {65, 4096, false, 4096}, {129, 256, false, 256, true}});
    require(mixed.stretches.n == 3 && mixed.stretches.pick[0] == one && mixed.stretches.pick[1] == one / 64 && mixed.stretches.pick[2] == one / 16 && mixed.leaves, "a step's prompts do not each weigh by their own rows beside a reply's");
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
        Ring::copy_wave(s, w.pairs.data(), w.n(), to, 0, r.pool, held, paths);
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
// The reader neither drops nor makes a registration: a shrink leaves the drop to a giver and a new frame's registration to the thread beside it, so the reader's next take runs, also after the tier's first registration threw.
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

// A drop that waits long holds up neither the drops of later shrinks nor a registration, and its own frame stays out of use until it ends.
void slow_drop_holds_no_other(const Fixture& f) {
    PinDevice dev;
    std::optional<size_t> room = (100 + 8) * frame();
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 100 * frame(), [&] { return room; }, reads());
    tier.add_layer(kExperts, 64, kStride, {}, {});
    Reader r(f, &tier);
    r.back = &dev, r.base = 4;
    const auto shrink = [&] {
        r.held.release();
        room = 0;
        tier.refresh(true);
        room = (100 + 8) * frame();
        tier.refresh(true);
    };
    r.copy(Wave{{0, 3}}, 0);
    require(asked(tier).pinned == 1, "a frame asked for was not registered");
    const uint8_t* const slow = tier.holds(0, 3);
    std::atomic<bool> end{false};
    dev.pins.until = &end;
    shrink();
    for (int i = 0; i < 5000 && !dev.pins.waiting; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    dev.pins.until = nullptr;
    r.copy(Wave{{1, 5}, {2, 7}}, 0);
    for (int i = 0; i < 2000 && tier.counts().pinned < 3; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(tier.counts().pinned == 3 && dev.pins.waiting == 1, "a registration waited for another frame's slow drop");
    require(tier.holds(0, 5) != slow && tier.holds(0, 7) != slow, "a frame whose drop waits was used again");
    shrink();
    for (int i = 0; i < 2000 && tier.counts().leaving > 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const Tier::Counts c = tier.counts();
    require(c.leaving == 1 && c.held == 1 && dev.pins.dropped == 2 && dev.pins.waiting == 1, "a later shrink's drops waited for an earlier slow one");
    end = true;
    require(drained(tier).held == 0 && dev.pins.dropped == 3 && dev.pins.whole && !dev.pins.late, "a slow drop did not end, or a frame's memory went before its registration");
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
            Ring::copy_wave(s, w.pairs.data(), w.n(), to, 0, pool, ahead, paths);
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

}  // namespace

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
        size_t begin = 0;
        for (size_t m = 0; m < width; ++m) {
            backend::ExpertSlots c;
            c.n_expert = 2, c.frame_at = begin;
            for (int i = 0; i < 3; ++i) {
                const size_t share = whole[i] / width;
                c.stack[i].host = stored[i].data(), c.stack[i].stride = share;
                if (width > 1) c.stack[i].part = i < 2 ? ExpertShape::Part{whole[i], m * share, share, share} : ExpertShape::Part{whole[i], m * (kRow / width), kRow / width, kRow};
            }
            const ExpertShape s = c.shape();
            require(s.stacks == 3 && s.bytes == (whole[0] + whole[1] + whole[2]) / width && s.at[0] == begin, "a member's share has other bytes than its part of the expert");
            for (int i = 0; i < 3; ++i) require(s.at[i] % 16 == 0 && s.at[i] + s.stride[i] <= (i < 2 ? s.at[i + 1] : s.end), "a member's stacks overlap in the frame or start off its alignment");
            require(width == 1 ? s.one_run(2) : !s.one_run(2) && s.one_run(0) && s.one_run(1), "a share is one run where its bytes are not, or several where they are");
            begin = s.end;
            const auto byte = [&](int i, size_t e, size_t at) {
                const size_t col = kRow / width;
                return stored[i][e * whole[i] + (i < 2 ? m * s.stride[i] + at : at / col * kRow + m * col + at % col)];
            };
            const Ring::Source source = Ring::source(c, 2, {}, 1);
            // Pieces that start and end inside a run.
            for (int i = 0; i < 3; ++i)
                for (const size_t len : {size_t(0), size_t(1), size_t(305), size_t(306), size_t(307), size_t(1000), s.stride[i]})
                    for (const size_t from : {size_t(0), size_t(305), size_t(306), size_t(307), size_t(917), s.stride[i]}) {
                        const size_t at = std::min(from, s.stride[i] - len);
                        std::vector<uint8_t> got(len);
                        Ring::copy_expert(source, size_t(i), 1, at, got.data(), len);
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
            Ring::copy_wave(source, w.pairs.data(), w.n(), to, 0, pool, held, paths);
            bool same = true;
            for (int i = 0; i < 3; ++i)
                for (size_t b = 0; b < s.stride[i]; ++b) same = same && to[i][b] == byte(i, 1, b) && to[i][s.stride[i] + b] == byte(i, 0, b);
            require(same, "a wave did not fill the ring with a member's shares");
        }
    }
    const auto refused = [](ExpertShape::Part p, size_t begin) {
        try {
            (void)ExpertShape({64, 64, 64}, {{}, {}, p}, begin, {ExpertShape::kAny, ExpertShape::kAny, ExpertShape::kAny});
            return false;
        } catch (const std::runtime_error&) {
            return true;
        }
    };
    require(!refused({128, 32, 32, 64}, 16) && refused({128, 0, 0, 64}, 0) && refused({128, 0, 24, 64}, 0) && refused({128, 0, 32, 16}, 0) && refused({128, 33, 32, 64}, 0) && refused({128, 0, 32, 32}, 8) &&
                refused({128, SIZE_MAX, 32, 64}, 0) && refused({SIZE_MAX, 32, 32, SIZE_MAX}, 0) && refused({128, 0, 64, 64}, SIZE_MAX - 63), "a part outside its expert was taken, or a sound one refused");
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

// A PinDevice that lands (Backend::land), after `look` has seen the exchange: at once, or with `slow` on a thread that much later, where `late` counts the copies that found `over` true.
// A copy back runs as it is queued, and its word comes only where `words` is set.
struct LandDevice final : backend::CpuBackend {
    PinDevice pins;
    bool refuse = false, words = false;
    size_t calls = 0, landed = 0, backs = 0;
    std::chrono::milliseconds slow{0};
    std::atomic<size_t> late{0};
    std::function<void()> look;
    std::function<bool()> over;
    std::vector<std::thread> running;
    ~LandDevice() { ended(); }
    void ended() {
        for (std::thread& t : running) t.join();
        running.clear();
    }
    // The words looked at until wait_landings, with their values: one set back below its value before then reads as a call still under way, so the next is refused (GpuBackend::land).
    std::map<const void*, uint64_t> looked;
    void wait_landings() noexcept override { ended(), looked.clear(); }
    std::shared_ptr<void> pin_frame(void* memory, size_t bytes) override { return pins.pin_frame(memory, bytes); }
    bool lands() const override { return true; }
    bool land(const Piece* p, size_t n, backend::Ticket, backend::Buffer& to, size_t at, uint64_t value) override {
        ++calls;
        if (look) look();
        if (refuse) return false;
        for (size_t i = 0; i < n; ++i, ++landed)
            if (!p[i].hold) throw std::runtime_error("a landing names a frame without its registration");
        std::atomic<uint64_t>* const word = reinterpret_cast<std::atomic<uint64_t>*>((uint8_t*)const_cast<void*>(to.host_ptr()) + at);
        const auto copy = [this, pieces = std::vector<Piece>(p, p + n), word, value] {
            if (slow.count()) std::this_thread::sleep_for(slow);
            if (over && over()) ++late;
            for (const Piece& q : pieces) std::memcpy((uint8_t*)const_cast<void*>(q.dst->host_ptr()) + q.dst_off, q.from, q.bytes);
            word->store(value, std::memory_order_release);
        };
        const auto was = looked.find(word);
        if (was != looked.end() && word->load(std::memory_order_acquire) < was->second) return false;
        looked[word] = value;
        if (slow.count()) running.emplace_back(copy);
        else copy();
        return true;
    }
    bool queue_expert_slots(const backend::ExpertSlots& c, const uint32_t* slots, uint8_t* const* dst, const backend::ExpertShape* const* shapes, size_t n) override {
        for (size_t p = 0; p < n; ++p, ++backs)
            for (size_t i = 0; i < shapes[p]->stacks; ++i) std::memcpy(dst[p] + shapes[p]->at[i], (const uint8_t*)c.stack[i].dst->host_ptr() + slots[p] * shapes[p]->stride[i], shapes[p]->stride[i]);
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
    std::optional<size_t> room = 108 * frame();
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 100 * frame(), [&] { return room; }, reads());
    tier.add_layer(kExperts, 64, kStride, {}, {});
    format::FileReader file(f.path.u8string());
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
    // With `pull` the pulls landing left are copied as the device's kernel would; a wave that `fails` has its ticket marked (Backend::kLandFailed).
    const auto wave = [&](std::initializer_list<std::pair<uint32_t, uint32_t>> pulls, bool land, bool pull = false, bool fails = false) -> uint32_t* {
        const uint64_t seq = ring.next();
        uint32_t* const w = x + ring.half_at(seq);
        size_t n = 0;
        for (const auto& [slot, e] : pulls) w[Ring::kPairs + 2 * n] = slot << 16 | e, w[Ring::kPairs + 2 * n++ + 1] = 1;
        w[Ring::kPulls] = uint32_t(n), w[Ring::kTag] = uint32_t(seq);
        tier.tick(1);
        ring.request(dev.submit(), seq, s, true, land);
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (reinterpret_cast<const std::atomic<uint64_t>*>(w)->load(std::memory_order_acquire) != (seq | (fails ? backend::Backend::kLandFailed : 0)))
            if (std::chrono::steady_clock::now() > until) throw std::runtime_error("the ring's reader did not fill a wave");
        for (size_t p = 0; p < n; ++p) whole = whole && (w[Ring::kPairs + 2 * p + 1] != Ring::kLanded || in_slot(w[Ring::kPairs + 2 * p] >> 16, w[Ring::kPairs + 2 * p] & 0xffff));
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
    require(w[Ring::kPairs + 1] == Ring::kLanded && w[Ring::kPairs + 3] == Ring::kLanded && counts.in_frame == early, "a landed pull was left to the device's pull too, or counted on two paths");
    // A pull with no registered frame beside one that has: its ring entry is whole before the landing's word can let the pull go.
    dev.pins.pins.refuse = true;
    bool entry = false;
    dev.look = [&] {
        const uint32_t* const h = x + ring.half_at(3);
        const uint32_t at = h[Ring::kPairs + 3];
        entry = !(at & Ring::kInFrame) && h[Ring::kPairs + 1] == Ring::kLanded && !std::memcmp((const uint8_t*)ring.entries(0).host_ptr() + at * kStride[0], f.bytes.data() + f.at(0, 0) + 9 * kStride[0], kStride[0]);
    };
    wave({{6, 7}, {7, 9}}, true);
    require(entry && dev.calls == 5 && counts.land_early == 3 && counts.landed == 3 && in_slot(6, 7) && !in_slot(7, 9) && counts.late + counts.unpinned >= 1, "a frame in memory did not land while its wave read another expert, or the ticket came before the ring entry was filled");
    dev.look = nullptr, dev.refuse = true;
    w = wave({{8, 3}, {9, 5}}, true);
    require(dev.calls == 6 && counts.landed == 3 && counts.land_refused == 2 && in_frame(w, 0) && in_frame(w, 1) && !in_slot(8, 3), "a refused landing did not leave its pulls to be read in place, or was not counted");
    dev.refuse = false;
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
    const uint32_t twelve = 12;
    tier.pick(0, &twelve, 1);  // needed more than 11, whose frame it takes
    const size_t back = dev.backs;
    whole = true, dev.slow = std::chrono::milliseconds(50);
    wave({{4, 5}}, true, true);
    dev.ended(), dev.slow = {};
    require(whole, "the ticket of a landed wave with a copy back came before its bytes");
    require(dev.backs == back + 1 && counts.land_back == 1 && counts.landed == 4 && in_slot(4, 5), "a wave whose copy back has ended was not landed");
    wave({{4, 12}}, true, true);
    require(counts.landed == 5 && in_slot(4, 12), "an expert copied back before a landing over its slot came back with other bytes");
    require(whole, "a landed pull's bytes were not in its slot as the ticket came");
    // The ring starts over from seq 1 with its words zeroed, and the first wave of each half lands again.
    s.back = nullptr;
    ring.reset();
    for (const uint32_t slot : {6u, 7u}) {
        const uint64_t had = counts.landed;
        wave({{slot, 12}}, true, true);
        require(counts.landed == had + 1 && in_slot(slot, 12), "a wave after the ring started over was not landed");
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
        wave({{10, kept}, {11, 13}}, true, false, true);
        dev.ended();
        require(counts.land_early >= begun + 3 && counts.landed == before_cut, "no frame in memory was landing as its wave failed");
        require(dev.late == 0, "a failed wave gave its frame back or its ticket while a copy it began still ran");
    }
    std::filesystem::remove(cut);
#endif
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: llmx-expert-tier-test DIRECTORY");
        const std::filesystem::path dir = std::filesystem::u8path(argv[1]);
        std::filesystem::create_directories(dir);
        const Fixture f = make_file(dir);
        shares_cover_an_expert();
        reuse_reads_no_file(f);
        hot_outranks_cold(f);
        need_counts_every_pick();
        shrink_frees_idle(f);
        swing_returns();
        growth_is_no_swing(f);
        swing_moves_no_expert(f);
        failed_fill_takes_nothing();
        cold_take_beside_pins();
        frames_ask_large_pages();
        warm_serves_first_pull(f);
        warm_ranked_takes_profile_top();
        frames_in_step(f);
        prompt_displaces_none(f);
        slot_record_follows_cards();
        reply_from_runs();
        links_count_busy_time(f);
        held_layer_reads_once(f);
        held_layers_by_pass(f);
        held_survives_unheld_wave(f);
        early_layer_turns_ordinary(f);
        behind_every_pass(f);
        stream_reads_next_layer(f);
        stream_gives_way(f);
        stream_leaves_running_room(f);
        stream_between_two_passes(f);
        stream_tail_takes_free_frames(f);
        stream_skips_failed_read(f);
        stream_ends_with_its_pass(f);
        pass_ends_without_memory(f);
        step_names_its_pass();
        plan_takes_view(f);
        plan_follows_the_tier(f);
        open_layer_lends_by_need(f);
        close_keeps_needed_experts(f);
        close_copies_needed_experts(f);
        close_beside_others(f);
        room_names_nothing(f);
        uneven_layers_lend_room(f);
        fault_keeps_lent_lists(f);
        fault_forgets_returned_slot(f);
        fault_empties_unserved_layer(f);
        fault_empties_lent_room(f);
        fault_during_reset(f);
        fault_between_pools(f);
        faulted_ring_takes_no_wave(f);
        ring_closes_and_ends_holds(f);
        rolled_back_pass_leaves_other_hold(f);
        ended_pass_by_its_own_waves(f);
        empty_wave_leaves_reused_half(f);
        late_ticket_fills(f);
        device_reads_frames_in_place(f);
        registrar_counts_a_throw();
        drop_waits_beside_the_reader(f);
        slow_drop_holds_no_other(f);
        registrar_outlives_tier(f);
        ring_holds_frames_a_half(f);
        ring_lands_frames(f);
        leaver_takes_registered_frame(f);
        one_copy(f);
        load_registers_after(f);
        leaver_causes(f);
        prompt_leaves_layers_ahead(f);
        held_pass_keeps_its_leavers(f);
        prompt_rows_weigh(f);
        prompt_pass_ends(f);
        one_reader_a_layer();
        moved_slot_keeps_its_expert(f);
        std::cout << "expert tier: " << checks << " checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "expert tier: " << e.what() << "\n";
        return 1;
    }
}
