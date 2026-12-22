// backend::ExpertTier through ExpertRing::copy_wave: a later pull of a kept expert reads no file bytes, and a hot expert outranks a newer cold one.
// A shrink frees only frames nothing holds, the load's warm frames serve a first pull, and the load warms the routing profile's most picked, the cards' own only with room past every other.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "backends/cpu/cpu_backend.hpp"
#include "backends/expert_ring.hpp"
#include "backends/expert_tier.hpp"
#include "core/job_threads.hpp"
#include "format/file_reader.hpp"

namespace {

int checks = 0;

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

using Ring = backend::ExpertRing;
using Tier = backend::ExpertTier;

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

struct Wave {
    std::vector<uint32_t> pairs;
    explicit Wave(std::initializer_list<std::pair<uint32_t, uint32_t>> pulls) {
        for (const auto& [slot, e] : pulls) pairs.push_back(slot << 16 | e), pairs.push_back(0);
    }
    size_t n() const { return pairs.size() / 2; }
};

struct Reader {
    const Fixture& f;
    format::FileReader file;
    Tier* tier;
    core::JobThreads pool{2};
    std::vector<uint8_t> ring[3];
    Reader(const Fixture& fx, Tier* t) : f(fx), file(fx.path.u8string()), tier(t) {
        for (int i = 0; i < 3; ++i) ring[i].assign(Ring::kMaxHalf * kStride[i], 0);
    }
    // Copies a wave with the file's experts at `region`; the pulls served from host memory.
    size_t copy(const Wave& w, int region, bool one_row = true) {
        Ring::Source s{};
        for (int i = 0; i < 3; ++i) s.stride[i] = kStride[i], s.file[i] = &file, s.file_at[i] = f.at(region, i);
        s.tier = tier, s.tier_layer = 0, s.one_row = one_row;
        if (tier) tier->tick(1);
        uint8_t* const to[3] = {ring[0].data(), ring[1].data(), ring[2].data()};
        return Ring::copy_wave(s, w.pairs.data(), w.n(), to, 0, pool);
    }
    // Whether pull p of the wave holds expert e's bytes of `region`.
    bool holds(size_t p, size_t e, int region) const {
        for (int i = 0; i < 3; ++i)
            for (size_t k = 0; k < kStride[i]; k += 509)
                if (ring[i][p * kStride[i] + k] != f.byte(region, i, e, k)) return false;
        return true;
    }
};

size_t frame() { return (kStride[0] + kStride[1] + kStride[2] + core::page_size() - 1) / core::page_size() * core::page_size(); }

// With room for 4 experts, a second use of each kept expert reads no file bytes: its source pointing at other bytes still gives the first read's.
void reuse_reads_no_file(const Fixture& f) {
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(4 * frame()); });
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
// An expert that outlived its layer's slots' worth of pulls on a card goes first, since the card holds it.
void hot_outranks_cold(const Fixture& f) {
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(4 * frame()); });
    tier.add_layer(kExperts, 64, kStride, {}, {});
    Reader r(f, &tier);
    r.copy(Wave{{0, 0}}, 0), r.copy(Wave{{1, 1}}, 0), r.copy(Wave{{2, 2}}, 0), r.copy(Wave{{3, 3}}, 0);
    for (int i = 0; i < 3; ++i) r.copy(Wave{{0, 0}}, 1);
    for (uint32_t e = 4; e < 10; ++e) r.copy(Wave{{e, e}}, 0);
    require(tier.holds(0, 0), "the hot expert went for newer cold ones");
    require(tier.holds(0, 9) && !tier.holds(0, 1) && tier.counts().evicted == 6, "a newer cold expert did not take the stalest cold one's frame");

    Tier card(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(2 * frame()); });
    card.add_layer(kExperts, 2, kStride, {}, {});
    Reader c(f, &card);
    for (int i = 0; i < 4; ++i) c.copy(Wave{{0, 6}}, 0);
    c.copy(Wave{{1, 7}}, 0);
    require(card.holds(0, 6) && card.holds(0, 7), "the tier did not keep its first two experts");
    c.copy(Wave{{1, 8}}, 0);
    require(!card.holds(0, 6) && card.holds(0, 7) && card.holds(0, 8), "the hot expert a card has held through its slots' pulls kept its frame over a newcomer");
}

// A shrink gives back every frame nothing holds and keeps the one a wave is copying from.
void shrink_frees_idle(const Fixture& f) {
    std::optional<size_t> room = (100 + 4) * frame();
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 100 * frame(), [&] { return room; });
    tier.add_layer(kExperts, 64, kStride, {}, {});
    Reader r(f, &tier);
    r.copy(Wave{{0, 0}, {1, 1}, {2, 2}, {3, 3}}, 0);
    require(tier.counts().held == 4, "the tier did not take its room");
    const Wave hold{{4, 2}};
    Tier::Use uses[1];
    tier.take(0, hold.pairs.data(), 1, true, uses);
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
    Tier tier(kStride[0] + kStride[1] + kStride[2], kExperts, 0, [] { return std::optional<size_t>(3 * frame()); });
    tier.add_layer(kExperts, 64, kStride, {}, {});
    for (uint32_t e = 0; e < 4; ++e) {
        uint8_t* to = tier.warm(0, e);
        require((to != nullptr) == (e < 3), "a warm frame was refused inside the budget or given past it");
        for (int i = 0, off = 0; to && i < 3; off += int(kStride[i]), ++i) std::memcpy(to + off, f.bytes.data() + f.at(0, i) + e * kStride[i], kStride[i]);
    }
    require(tier.counts().warmed == 3 && tier.holds(0, 2) && !tier.holds(0, 3) && tier.holds(0, 2) + frame() <= tier.data() + tier.size(), "the tier does not hold what the load filled");
    Reader r(f, &tier);
    require(r.copy(Wave{{0, 0}, {1, 1}, {2, 2}}, 1) == 3 && r.holds(0, 0, 0) && r.holds(2, 2, 0), "a warmed expert's first pull read the file");
    // Past the warm budget an expert is read from the file, and its newer pull outranks the warm frames' older ones of the same count.
    require(r.copy(Wave{{3, 3}}, 1) == 0 && r.holds(0, 3, 1) && tier.counts().fills == 1 && tier.counts().evicted == 1, "an expert past the warm budget was served, or did not take the stalest frame");

    Tier none(kStride[0] + kStride[1] + kStride[2], 0, 0, [] { return std::optional<size_t>(64 * frame()); });
    none.add_layer(kExperts, 64, kStride, {}, {});
    Reader n(f, &none);
    require(!none.warm(0, 1) && n.copy(Wave{{0, 1}, {1, 2}}, 1) == 0 && n.holds(1, 2, 1) && none.counts().held == 0 && none.counts().passed == 2, "a tier of no frames kept or served a pull");
}

// Where not every expert fits, the load warms the routing profile's most picked experts of every layer up to the budget, none a card starts with and none the profile never picked.
// With `every` it warms those too and then the cards' own, most picked first, so a card's expert a prompt pushes out of its slot is still in memory.
void warm_ranked_takes_profile_top() {
    std::vector<double> a(kExperts, 0.0), b(kExperts, 0.0);
    a[1] = 0.30, a[5] = 0.20, a[7] = 0.05, b[2] = 0.25, b[9] = 0.10, b[11] = 0.02;
    Tier tier(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(4 * frame()); });
    tier.add_layer(kExperts, 2, kStride, {1}, a);
    tier.add_layer(kExperts, 2, kStride, {}, b);
    require(tier.warm_ranked(false) == 4 && tier.counts().warmed == 4, "the load did not warm as many experts as the budget holds");
    require(tier.holds(1, 2) && tier.holds(0, 5) && tier.holds(1, 9) && tier.holds(0, 7) && !tier.holds(0, 1) && !tier.holds(1, 11), "the load warmed other than the profile's most picked experts without a card");

    Tier roomy(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>(64 * frame()); });
    roomy.add_layer(kExperts, 2, kStride, {1}, a);
    roomy.add_layer(kExperts, 2, kStride, {}, b);
    require(roomy.warm_ranked(false) == 5 && !roomy.holds(0, 0) && !roomy.holds(0, 1), "the load warmed an expert the profile never picked, or a card's");
    require(roomy.warm_ranked(true) == 2 * kExperts - 5 && roomy.counts().warmed == 2 * kExperts && roomy.holds(0, 1), "with every expert, the load did not warm each one, a card's too");

    Tier tight(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>((2 * kExperts - 1) * frame()); });
    tight.add_layer(kExperts, 2, kStride, {5, 1}, a);
    tight.add_layer(kExperts, 2, kStride, {}, b);
    require(tight.warm_ranked(true) == 2 * kExperts - 1 && tight.holds(0, 1) && !tight.holds(0, 5) && tight.holds(0, 0) && tight.holds(1, 15), "short of one frame, the load did not leave out the cards' least picked expert");

    // The edges of the room: frames for the experts without a card and no more warm none of the cards', and one frame fewer, which the load does not call with `every`, warms the profile's picks alone.
    Tier exact(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>((2 * kExperts - 2) * frame()); });
    exact.add_layer(kExperts, 2, kStride, {5, 1}, a);
    exact.add_layer(kExperts, 2, kStride, {}, b);
    require(exact.warm_ranked(true) == 2 * kExperts - 2 && !exact.holds(0, 1) && !exact.holds(0, 5) && exact.holds(0, 0) && exact.holds(1, 15), "with frames for the experts without a card alone, the load warmed a card's or left one of the others out");
    Tier under(kStride[0] + kStride[1] + kStride[2], 2 * kExperts, 0, [] { return std::optional<size_t>((2 * kExperts - 3) * frame()); });
    under.add_layer(kExperts, 2, kStride, {5, 1}, a);
    under.add_layer(kExperts, 2, kStride, {}, b);
    require(under.warm_ranked(false) == 4 && under.holds(0, 7) && under.holds(1, 2) && under.holds(1, 9) && under.holds(1, 11) && !under.holds(0, 1) && !under.holds(0, 5), "short of the experts without a card, the load warmed other than the profile's picks among them");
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
        for (int i = 0; i < 3; ++i) s.stride[i] = kStride[i], s.file[i] = &file, s.file_at[i] = f.at(0, i);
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
    for (int i = 0; i < 3; ++i) s.stride[i] = kStride[i], s.file[i] = &file, s.file_at[i] = f.at(0, i);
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


// A ring's fault whose recovery fails at the second of two layers' states: the ring serves no step until a later try has emptied both.
void fault_during_reset() {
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
    dev.left = 2;
    bool threw = false;
    try { Ring::raise(ring, dev, ""); } catch (const std::runtime_error&) { threw = true; }
    require(threw && !dev.left && !w[0][1] && w[1][1] == 2, "the recovery did not stop at the second layer's state");
    // The next step may report the fault again; no step may be served over a map the recovery left.
    try { Ring::of(ring, dev, c[1], ""); } catch (const std::runtime_error&) { Ring::of(ring, dev, c[1], ""); }
    for (int l = 0; l < 2; ++l) require(!w[l][1] && !w[l][c[l].owner_at() + 1], "the ring served a step over a state its recovery had not emptied");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: llmx-expert-tier-test DIRECTORY");
        const std::filesystem::path dir = std::filesystem::u8path(argv[1]);
        std::filesystem::create_directories(dir);
        const Fixture f = make_file(dir);
        reuse_reads_no_file(f);
        hot_outranks_cold(f);
        shrink_frees_idle(f);
        warm_serves_first_pull(f);
        warm_ranked_takes_profile_top();
        empty_wave_leaves_reused_half(f);
        late_ticket_fills(f);
        fault_during_reset();
        std::cout << "expert tier: " << checks << " checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "expert tier: " << e.what() << "\n";
        return 1;
    }
}
