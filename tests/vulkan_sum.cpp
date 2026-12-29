// Include the implementation to drive a tensor group's sum kernel (sum_rows) on one device, at every source count up to the widest group.
#include "backends/vulkan/vulkan_backend.cpp"
#include "group_sums.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <new>

namespace {
thread_local int allocation_countdown = -1;   // this thread's allocation of that number is refused, once
}
void* operator new(std::size_t size) {
    if (allocation_countdown > 0 && --allocation_countdown == 0) {
        allocation_countdown = -1;
        throw std::bad_alloc();
    }
    if (void* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
#if defined(__GNUC__) && !defined(__clang__)
// GCC takes the free below for a mismatch with operator new, though the replaced new above allocates with malloc.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace backend {
namespace {
struct VulkanSumTest {
    // Whether the collective has sums recorded that no close has taken, whether the next close of the group takes them, and whether it has told of a sum given up.
    static bool recorded(Collective& c) { return !static_cast<VulkanCollective&>(c).runs_.empty(); }
    static bool listed(Collective& c) {
        const auto& open = static_cast<VulkanCollective&>(c).submitter_->open_batches;
        return std::find(open.begin(), open.end(), &c) != open.end();
    }
    static bool told(Collective& c) { return static_cast<VulkanCollective&>(c).gave_up_; }
    static bool device_clock(VulkanBackend& b) { return b.dev_->device_clock; }
    // Whether a collective takes both, which it does only over devices of one kind and driver.
    static bool alike(VulkanBackend& a, VulkanBackend& b) { return a.dev_->caps.device == b.dev_->caps.device && a.dev_->caps.driver == b.dev_->caps.driver; }
    static VkDescriptorBufferInfo bind(VulkanBackend& b, Buffer& buffer, size_t offset) { return b.bind(CSlice{&buffer, offset}); }
    static void dispatch(VulkanBackend& b, KernelId id, std::initializer_list<Binding> buffers, const void* push, size_t bytes, uint32_t groups) {
        b.dispatch(id, buffers, push, bytes, groups);
    }
    // The tagged route forced on below `limit` floats where the join left it off; the limit the route takes, which the join's own size switch may have set, zero where a member lacks what it needs.
    static size_t tag(Collective& c, size_t limit) {
        auto& v = static_cast<VulkanCollective&>(c);
        v.tag(limit);
        return v.tagged_limit_;
    }
    static size_t tagged_sums(Collective& c) { return static_cast<VulkanCollective&>(c).tagged_sums_; }
    // A queue-thread failure on the member's submitter, given out at the next hand-over.
    static void inject(VulkanBackend& b) {
        b.submitter()->run({[] { throw std::runtime_error("vulkan-sum: injected queue failure"); }, [] {}}, false);
        b.submitter()->drain();
    }
    // What summed() does after a sum that failed part way: the collective released and its semaphores made again.
    static void release(Collective& c) {
        auto& v = static_cast<VulkanCollective&>(c);
        v.release();
        v.make_semaphores();
    }
    // A stand-in called before each queue call of every collective, null for none.
    static void probe(VkResult (*p)(const VulkanBackend&, bool receivers)) { VulkanCollective::queue_probe_ = p; }
    static size_t host_signals() { return VulkanCollective::host_signals_.load(); }
    static VkSemaphore receive_timeline(Collective& c, size_t t) { return static_cast<VulkanCollective&>(c).rtimeline_.at(t); }
    static Ticket last(VulkanBackend& b) { return b.tickets_.last(); }
    static uint64_t closed(Collective& c) { return static_cast<VulkanCollective&>(c).received_; }
    static constexpr uint32_t kFirstChunk = VulkanBackend::kFirstChunk;
    static Ticket taken(Collective& c, size_t member) { return static_cast<VulkanCollective&>(c).taken_.at(member); }
    // The group's open batches closed without a caller and the close's job run, its failure left for the next hand-over.
    static void close(VulkanBackend& b) {
        b.close_batches(false);
        b.submitter()->drain();
    }
    // The same handed to the queue thread without waiting for the job, and the wait for it.
    static void hand_over(VulkanBackend& b) { b.close_batches(false); }
    static void drain(VulkanBackend& b) { b.submitter()->drain(); }
    static constexpr uint32_t kSlots = VulkanBackend::kRing;
    static constexpr size_t kReceivers = VulkanCollective::kReceivers;
    // Whether member t's receivers of the collective's last closed batch have signalled, waiting up to `ns`.
    static bool received(Collective& c, size_t t, uint64_t ns) {
        auto& v = static_cast<VulkanCollective&>(c);
        const Device& d = *v.members_[t]->device();
        VkSemaphoreWaitInfo wi{};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1;
        wi.pSemaphores = &v.rtimeline_[t];
        wi.pValues = &v.received_;
        return d.fn.vkWaitSemaphores(d.device, &wi, ns) == VK_SUCCESS;
    }
    // A timeline on the member's device that its next submission waits on at 1, until open_gate signals it.
    static VkSemaphore gate(VulkanBackend& b) {
        VkSemaphore s = VulkanCollective::semaphore(*b.device());
        b.wait_on(s, 1);
        return s;
    }
    static void open_gate(VulkanBackend& b, VkSemaphore s) {
        VkSemaphoreSignalInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
        si.semaphore = s;
        si.value = 1;
        b.device()->fn.vkSignalSemaphore(b.device()->device, &si);
    }
    static void destroy(VulkanBackend& b, VkSemaphore s) { b.device()->fn.vkDestroySemaphore(b.device()->device, s, nullptr); }
};
} // namespace
} // namespace backend

namespace {

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

// The flagged sum's members simulated on one device, a member's dispatches recorded one after another: each member's control words, its inboxes one region per sender, its partials one row per epoch, residual, kept and gathered share.
// A tagged group (keep 8, mode 16) has groups of C slots of three floats, its rows in each sender's region past the float rows at a stride of kSlots slots whatever n is.
struct FlagGroup {
    static constexpr uint32_t C = 256, kLong = 25000000, kShort = 2500;   // floats or slots a group; caps in device ticks, a second and 100 us at the 25 MHz the slowest clock seen ticks at
    static constexpr uint32_t kSlots = 2816, kCanary = 0x7fc0dead;   // tagged slots a row, enough for 8192 floats; the words past n in residual and kept
    backend::VulkanBackend& b;
    size_t W, n, offset, E;
    bool tag;
    uint32_t G, Gc;
    size_t tag_at, inbox;   // floats of one sender's region: a flag word every 16 floats per group, 8 rows of n, then from tag_at 8 tagged rows
    std::vector<backend::BufferPtr> ctl, in, part, res, kept, gathered;

    static uint32_t groups(size_t n, bool tag) { return uint32_t(((tag ? (n + 2) / 3 : n) + C - 1) / C); }
    FlagGroup(backend::VulkanBackend& b, size_t W, size_t n, size_t offset, size_t E, uint32_t base, bool tag = false)
        : b(b), W(W), n(n), offset(offset), E(E), tag(tag), G(groups(n, tag)), Gc(uint32_t((G + W - 1) / W)), tag_at((size_t(G) * 16 + 8 * n + 63) / 64 * 64),
          inbox(tag_at + (tag ? 32 * size_t(kSlots) : 0)) {
        const std::vector<uint32_t> fill(W * inbox, base), canary(4, kCanary);
        std::vector<uint32_t> words(16 * (size_t(G) + 2), 0);
        for (uint32_t g = 0; g < G; ++g) words[16 * (g + 1)] = words[16 * (g + 1) + 1] = base;
        for (size_t m = 0; m < W; ++m) {
            ctl.push_back(b.alloc(words.size() * sizeof(uint32_t), backend::Memory::device));
            b.write(*ctl.back(), 0, words.data(), words.size() * sizeof(uint32_t));
            in.push_back(b.alloc(fill.size() * sizeof(uint32_t), backend::Memory::device));
            b.write(*in.back(), 0, fill.data(), fill.size() * sizeof(uint32_t));
            part.push_back(b.alloc(E * n * sizeof(float), backend::Memory::device));
            res.push_back(b.alloc((n + offset + 4) * sizeof(float), backend::Memory::device));
            b.write(*res.back(), (n + offset) * sizeof(float), canary.data(), 4 * sizeof(uint32_t));
            kept.push_back(b.alloc((n + 4) * sizeof(float), backend::Memory::device));
            b.write(*kept.back(), n * sizeof(float), canary.data(), 4 * sizeof(uint32_t));
            gathered.push_back(b.alloc(n * sizeof(float), backend::Memory::device));
        }
    }
    // Later epochs of a tagged batch at another n, at most the constructed one, over the same buffers, whose tagged rows keep their stride.
    void resize(size_t to) {
        n = to;
        G = groups(n, tag);
    }
    uint32_t lo(size_t m) const { return std::min<uint32_t>(G, uint32_t(m) * Gc); }
    uint32_t hi(size_t m) const { return std::min<uint32_t>(G, uint32_t(m + 1) * Gc); }
    // Sender m's rows of epoch row `el` (or its gathered share) for groups [g0, g1).
    void push(size_t m, uint32_t epoch, uint32_t mode, uint32_t lag, uint32_t gen, size_t el, bool from_gathered, uint32_t g0, uint32_t g1, uint32_t cap = kLong) {
        if (g0 >= g1) return;
        const uint32_t pc[13] = {uint32_t(n), epoch, uint32_t(m), uint32_t(W), G, C, Gc, g0, lag, cap, mode, gen, kSlots};
        const size_t t = tag ? tag_at : 0;
        auto peer = [&](size_t k, size_t at) { return backend::VulkanSumTest::bind(b, *in[k < W && k != m ? k : (m + 1) % W], (k < W && k != m ? m : 0) * inbox + at); };
        backend::VulkanSumTest::dispatch(b, backend::K_FLAG_PUSH,
            {from_gathered ? backend::VulkanSumTest::bind(b, *gathered[m], 0) : backend::VulkanSumTest::bind(b, *part[m], el * n), backend::VulkanSumTest::bind(b, *ctl[m], 0),
             peer(0, t), peer(1, t), peer(2, t), peer(3, t), peer(4, t), peer(5, t), peer(6, t), peer(7, t), peer(8, t), peer(9, t), peer(10, t), peer(11, t), peer(12, t),
             peer(13, t), peer(14, t), peer(15, t)},
            pc, sizeof(pc), g1 - g0);
    }
    // Receiver m for the one epoch base + 1 over groups [g0, g1), owning [own_lo, own_hi).
    void recv(size_t m, uint32_t base, uint32_t keep, uint32_t gen, size_t el, uint32_t g0, uint32_t g1, uint32_t own_lo, uint32_t own_hi, uint32_t cap = kLong) {
        if (g0 >= g1) return;
        const uint32_t pc[15] = {uint32_t(n), base, 1u, uint32_t(m), uint32_t(W), G, C, Gc, g0, own_lo, own_hi, cap, keep, gen, kSlots};
        const size_t t = tag ? tag_at : 0;
        auto inbox_of = [&](size_t k, size_t at) { return backend::VulkanSumTest::bind(b, *in[m], (k < W ? k : 0) * inbox + at); };
        backend::VulkanSumTest::dispatch(b, backend::K_FLAG_RECV,
            {backend::VulkanSumTest::bind(b, *res[m], offset), backend::VulkanSumTest::bind(b, *kept[m], 0), backend::VulkanSumTest::bind(b, *part[m], el * n),
             backend::VulkanSumTest::bind(b, *ctl[m], 0), backend::VulkanSumTest::bind(b, *gathered[m], 0),
             inbox_of(0, t), inbox_of(1, t), inbox_of(2, t), inbox_of(3, t), inbox_of(4, t), inbox_of(5, t), inbox_of(6, t), inbox_of(7, t), inbox_of(8, t), inbox_of(9, t),
             inbox_of(10, t), inbox_of(11, t), inbox_of(12, t), inbox_of(13, t), inbox_of(14, t), inbox_of(15, t)},
            pc, sizeof(pc), g1 - g0);
    }
    // One epoch's whole sum on every member: the mesh sends every group to every peer, the two-shot sends each group to its share's owner, which sums it and gathers it back.
    // The ack wait (mode 8) starts at the second epoch, since here the receiver that rebases the ack runs after the senders rather than beside them.
    void epoch(uint32_t e, size_t el, bool two_shot, uint32_t keep, uint32_t gen) {
        const uint32_t wait = el ? 8u : 0u, scatter = two_shot ? 4u : 0u;
        if (tag) {
            for (size_t m = 0; m < W; ++m) push(m, e, 16u | wait, 4, gen, el, false, 0, G);
            for (size_t m = 0; m < W; ++m) recv(m, e - 1, keep | 8u, gen, el, 0, G, 0, G);
            return;
        }
        for (size_t m = 0; m < W; ++m) push(m, e, scatter | 1u | wait, 4, gen, el, false, 0, G);
        for (size_t m = 0; m < W; ++m) push(m, e, scatter | 2u, 4, gen, el, false, 0, G);
        if (!two_shot) {
            for (size_t m = 0; m < W; ++m) recv(m, e - 1, keep, gen, el, 0, G, 0, G);
            return;
        }
        for (size_t m = 0; m < W; ++m) recv(m, e - 1, keep | 4u, gen, el, lo(m), hi(m), lo(m), hi(m));
        for (size_t m = 0; m < W; ++m) push(m, e, 1u | 8u, 0, gen, el, true, lo(m), hi(m));
        for (size_t m = 0; m < W; ++m) push(m, e, 2u, 0, gen, el, true, lo(m), hi(m));
        for (size_t m = 0; m < W; ++m) {
            recv(m, e - 1, keep, gen, el, 0, lo(m), lo(m), hi(m));
            recv(m, e - 1, keep, gen, el, hi(m), G, lo(m), hi(m));
        }
    }
    std::vector<uint32_t> words(const backend::BufferPtr& buffer, size_t at, size_t count) {
        b.submit();
        std::vector<uint32_t> got(count);
        b.read(*buffer, at * sizeof(uint32_t), got.data(), count * sizeof(uint32_t));
        return got;
    }
};

// The flagged sum (shaders/flag_push.comp, flag_recv.comp) over E epochs, its 8 inbox rows wrapping, mesh and two-shot, added and written over with the sum kept, each member's residual the oracle's bits after every epoch's add in turn.
// A base 8 below the 32-bit wrap carries the epochs across it, which their signed comparisons hold.
size_t check_flagged(backend::VulkanBackend& b) {
    size_t checks = 0;
    uint32_t seed = 101, gen = 1;
    const size_t E = 20;
    for (size_t W : {size_t(2), size_t(3), size_t(4), size_t(5), size_t(8), backend::kMaxTensorWidth})
        for (size_t n : {size_t(1), size_t(255), size_t(256), size_t(257), size_t(1000), size_t(5000)})
            for (size_t offset : {size_t(0), size_t(7)})
                for (int mode = 0; mode < 4; ++mode) {
                    const bool replace = mode & 1, two_shot = mode & 2;
                    const uint32_t keep = replace ? 3u : 0u, base = offset ? 0xfffffff8u : 8u;
                    FlagGroup f(b, W, n, offset, E, base);
                    std::vector<group_sums::Case> cases;
                    for (size_t el = 0; el < E; ++el) {
                        cases.push_back(group_sums::make(W, n, seed++));
                        for (size_t m = 0; m < W; ++m) b.write(*f.part[m], el * n * sizeof(float), cases.back().partial[m].data(), n * sizeof(float));
                    }
                    for (size_t m = 0; m < W; ++m) b.write(*f.res[m], offset * sizeof(float), cases[0].start.data(), n * sizeof(float));
                    for (size_t el = 0; el < E; ++el) f.epoch(base + uint32_t(el) + 1, el, two_shot, keep, gen);
                    std::vector<float> want = cases[0].start;
                    for (size_t el = 0; el < E; ++el) {
                        group_sums::Case k = cases[el];
                        k.start = want;
                        want = group_sums::oracle(k, replace);
                    }
                    const std::vector<float> sum = group_sums::oracle(cases[E - 1], true);
                    for (size_t m = 0; m < W; ++m) {
                        const std::vector<uint32_t> got = f.words(f.res[m], offset, n);
                        require(!std::memcmp(got.data(), want.data(), n * sizeof(float)), "a flagged sum is not the oracle's in member order");
                        if (keep) {
                            const std::vector<uint32_t> k = f.words(f.kept[m], 0, n);
                            require(!std::memcmp(k.data(), sum.data(), n * sizeof(float)), "a flagged sum's kept rows are not the oracle's");
                        }
                        require(f.words(f.ctl[m], 0, 3) == std::vector<uint32_t>{0, 0, 0}, "a flagged sum that completed recorded an abort or a timeout");
                        checks += 1 + (keep ? 1 : 0);
                    }
                    ++gen;
                }
    return checks;
}

// A missing flag, a stale row and an aborted batch: a timeout aborts its batch and writes nothing, an aborted member's later stores and flags are skipped, and the next batch, at a fresh base and generation, sums exactly.
size_t check_flag_faults(backend::VulkanBackend& b) {
    const size_t W = 3, n = 1000, E = 20;
    const uint32_t base = 8, gen = 1;
    FlagGroup f(b, W, n, 0, E, base);
    std::vector<group_sums::Case> cases;
    for (size_t el = 0; el < E; ++el) {
        cases.push_back(group_sums::make(W, n, uint32_t(900 + el)));
        for (size_t m = 0; m < W; ++m) b.write(*f.part[m], el * n * sizeof(float), cases.back().partial[m].data(), n * sizeof(float));
    }
    for (size_t m = 0; m < W; ++m) b.write(*f.res[m], 0, cases[0].start.data(), n * sizeof(float));
    std::vector<uint32_t> start(n);
    std::memcpy(start.data(), cases[0].start.data(), n * sizeof(float));
    // Members 0 and 1 publish epoch 9, member 2 never does: receiver 0 times out.
    for (size_t m = 0; m < 2; ++m) f.push(m, base + 1, 1u, 4, gen, 0, false, 0, f.G);
    for (size_t m = 0; m < 2; ++m) f.push(m, base + 1, 2u, 4, gen, 0, false, 0, f.G);
    f.recv(0, base, 0, gen, 0, 0, f.G, 0, f.G, FlagGroup::kShort);
    std::vector<uint32_t> c = f.words(f.ctl[0], 0, 17);
    require(c[0] == gen && c[2] >= 1, "a receiver missing a flag did not abort its batch");
    require(c[16] == base, "a receiver that timed out acked the epoch");
    require(f.words(f.res[0], 0, n) == start, "a receiver that timed out wrote its residual");
    // Member 0's batch is aborted, so its next epoch's rows and flags are not stored.
    f.push(0, base + 2, 1u, 4, gen, 1, false, 0, f.G);
    f.push(0, base + 2, 2u, 4, gen, 1, false, 0, f.G);
    require(f.words(f.in[1], 0, 1)[0] == base + 1, "an aborted member published a flag");
    require(f.words(f.in[1], size_t(f.G) * 16 + ((base + 2) & 7) * n, n) == std::vector<uint32_t>(n, base), "an aborted member stored rows");
    // Receiver 1 at epoch 17 finds epoch 9's flags on the same row and must not take them.
    f.recv(1, base + 8, 0, gen, 0, 0, f.G, 0, f.G, FlagGroup::kShort);
    require(f.words(f.ctl[1], 0, 1)[0] == gen, "a receiver took a stale row's flag as its epoch's");
    require(f.words(f.res[1], 0, n) == start, "a receiver wrote a stale row's sum");
    // The next batch, at base 32 and generation 2, past every epoch the aborted one issued, sums exactly despite the abort word batch 1 left.
    const uint32_t next = 32;
    for (size_t m = 0; m < W; ++m) b.write(*f.res[m], 0, cases[0].start.data(), n * sizeof(float));
    for (size_t el = 0; el < E; ++el) f.epoch(next + uint32_t(el) + 1, el, false, 0, gen + 1);
    std::vector<float> want = cases[0].start;
    for (size_t el = 0; el < E; ++el) {
        group_sums::Case k = cases[el];
        k.start = want;
        want = group_sums::oracle(k, false);
    }
    for (size_t m = 0; m < W; ++m) {
        const std::vector<uint32_t> got = f.words(f.res[m], 0, n);
        require(!std::memcmp(got.data(), want.data(), n * sizeof(float)), "the batch after an aborted one is not the oracle's sum");
    }
    return 7 + W;
}

std::vector<float> oracle_run(const std::vector<group_sums::Case>& cases, size_t from, size_t to, std::vector<float> start, bool replace) {
    for (size_t el = from; el < to; ++el) {
        group_sums::Case k = cases[el];
        k.start = start;
        start = group_sums::oracle(k, replace);
    }
    return start;
}

// The tagged mesh sum (flag_push mode 16, flag_recv keep 8) over 20 epochs, its 8 tagged rows wrapping, from base 8 and across the 32-bit wrap, added and written over with the sum kept, each residual the oracle's bits.
// It holds the words past n in residual and kept, and the float rows' flag words, which a tagged sum never writes, unchanged.
size_t check_tagged(backend::VulkanBackend& b) {
    size_t checks = 0;
    uint32_t seed = 5001, gen = 1;
    const size_t E = 20;
    const std::vector<uint32_t> canary(4, FlagGroup::kCanary);
    for (size_t W : {size_t(2), size_t(3), size_t(4), size_t(5), size_t(8), backend::kMaxTensorWidth})
        for (size_t n : {1, 2, 3, 4, 255, 256, 257, 766, 767, 768, 769, 770, 8192})
            for (size_t offset : {size_t(0), size_t(7)})
                for (bool replace : {false, true}) {
                    const uint32_t keep = replace ? 3u : 0u, base = offset ? 0xfffffff8u : 8u;
                    FlagGroup f(b, W, n, offset, E, base, true);
                    std::vector<group_sums::Case> cases;
                    for (size_t el = 0; el < E; ++el) {
                        cases.push_back(group_sums::make(W, n, seed++));
                        for (size_t m = 0; m < W; ++m) b.write(*f.part[m], el * n * sizeof(float), cases.back().partial[m].data(), n * sizeof(float));
                    }
                    for (size_t m = 0; m < W; ++m) b.write(*f.res[m], offset * sizeof(float), cases[0].start.data(), n * sizeof(float));
                    for (size_t el = 0; el < E; ++el) f.epoch(base + uint32_t(el) + 1, el, false, keep, gen);
                    const std::vector<float> want = oracle_run(cases, 0, E, cases[0].start, replace), sum = group_sums::oracle(cases[E - 1], true);
                    for (size_t m = 0; m < W; ++m) {
                        const std::vector<uint32_t> got = f.words(f.res[m], offset, n + 4);
                        require(!std::memcmp(got.data(), want.data(), n * sizeof(float)), "a tagged sum is not the oracle's in member order");
                        require(std::vector<uint32_t>(got.begin() + n, got.end()) == canary, "a tagged sum wrote its residual past n");
                        if (keep) {
                            const std::vector<uint32_t> k = f.words(f.kept[m], 0, n + 4);
                            require(!std::memcmp(k.data(), sum.data(), n * sizeof(float)), "a tagged sum's kept rows are not the oracle's");
                            require(std::vector<uint32_t>(k.begin() + n, k.end()) == canary, "a tagged sum wrote its kept rows past n");
                        }
                        require(f.words(f.ctl[m], 0, 3) == std::vector<uint32_t>{0, 0, 0}, "a tagged sum that completed recorded an abort or a timeout");
                        for (size_t k = 0; k < W; ++k)
                            for (uint32_t g = 0; g < f.G; ++g)
                                require(f.words(f.in[m], k * f.inbox + 16 * g, 1)[0] == base, "a tagged sum wrote a float row's flag word");
                        checks += 1 + (keep ? 1 : 0);
                    }
                    ++gen;
                }
    return checks;
}

// A silent peer or own sender, an aborted sender, a missing slot, a slot an epoch behind or ahead, another n on the same rows, a fault in one of three groups and the next batch.
// A wait that times out or finds its row overwritten aborts its batch and writes neither residual, kept rows nor ack; a slot ahead of its epoch aborts at once rather than at the cap.
size_t check_tagged_faults(backend::VulkanBackend& b) {
    const size_t W = 3, n = 766, E = 20;   // 256 slots, one group, so an abort leaves every word of the residual
    const uint32_t base = 8;
    uint32_t gen = 1;
    size_t checks = 0;
    std::vector<group_sums::Case> cases;
    for (size_t el = 0; el < E; ++el) cases.push_back(group_sums::make(W, n, uint32_t(7000 + el)));
    auto group = [&](uint32_t start_base) {
        auto f = std::make_unique<FlagGroup>(b, W, n, 0, E, start_base, true);
        for (size_t el = 0; el < E; ++el)
            for (size_t m = 0; m < W; ++m) b.write(*f->part[m], el * n * sizeof(float), cases[el].partial[m].data(), n * sizeof(float));
        for (size_t m = 0; m < W; ++m) {
            b.write(*f->res[m], 0, cases[0].start.data(), n * sizeof(float));
            b.write(*f->kept[m], 0, cases[0].start.data(), n * sizeof(float));
        }
        return f;
    };
    std::vector<uint32_t> start(n), slot(4);
    std::memcpy(start.data(), cases[0].start.data(), n * sizeof(float));
    const size_t row = (FlagGroup::kSlots * 4) * ((base + 1) & 7);   // floats into a tagged region of epoch base + 1's row
    auto untouched = [&](FlagGroup& f, size_t m, const char* what) {
        const std::vector<uint32_t> c = f.words(f.ctl[m], 0, 17);
        require(c[0] == gen && c[2] == 1 && c[16] == base, what);
        require(f.words(f.res[m], 0, n) == start, "a tagged receiver that aborted wrote its residual");
        require(f.words(f.kept[m], 0, n) == start, "a tagged receiver that aborted wrote its kept rows");
        checks += 2;
    };
    {
        // Members 0 and 1 send epoch 9, member 2 never does: receiver 0 times out, and its aborted batch stores neither slots nor its own rows' epoch at epoch 10.
        auto f = group(base);
        for (size_t m = 0; m < 2; ++m) f->push(m, base + 1, 16u, 4, gen, 0, false, 0, f->G);
        f->recv(0, base, 3u | 8u, gen, 0, 0, f->G, 0, f->G, FlagGroup::kShort);
        untouched(*f, 0, "a tagged receiver missing a peer did not abort once, or acked");
        f->push(0, base + 2, 16u, 4, gen, 1, false, 0, f->G);
        const size_t row2 = (FlagGroup::kSlots * 4) * ((base + 2) & 7);
        require(f->words(f->in[1], f->tag_at + row2, 4) == std::vector<uint32_t>(4, base), "an aborted member stored tagged slots");
        require(f->words(f->ctl[0], 17, 1)[0] == base + 1, "an aborted member published its own rows' epoch");
        checks += 2;
    }
    // Every member sends epoch 9, then one slot of member 1's rows at receiver 0 is set to another epoch: missing (base), behind (e - 8) and ahead (e + 8).
    for (uint32_t tagged_as : {base, base + 1 - 8, base + 1 + 8}) {
        ++gen;
        auto f = group(base);
        for (size_t m = 0; m < W; ++m) f->push(m, base + 1, 16u, 4, gen, 0, false, 0, f->G);
        const size_t at = 1 * f->inbox + f->tag_at + row + 4 * 200;
        slot = f->words(f->in[0], at, 4);
        slot[3] = tagged_as;
        b.write(*f->in[0], at * sizeof(uint32_t), slot.data(), slot.size() * sizeof(uint32_t));
        const bool ahead = tagged_as == base + 1 + 8;
        const auto t0 = std::chrono::steady_clock::now();
        f->recv(0, base, 3u | 8u, gen, 0, 0, f->G, 0, f->G, ahead ? 0xf0000000u : FlagGroup::kShort);
        f->words(f->ctl[0], 0, 1);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        untouched(*f, 0, "a tagged receiver took a slot of another epoch, or acked");
        if (ahead) require(s < 0.5, "a tagged receiver waited out its cap on an overwritten slot");
        checks += ahead;
    }
    {
        // Seven epochs at 766 floats, seven at 257 and six at 766 again on the same rows, whose tags stay where they were, so slots 86 and up hold epochs older than the row's.
        ++gen;
        auto f = group(base);
        std::vector<float> want = cases[0].start;
        size_t el = 0;
        for (const auto& [width, count] : {std::pair<size_t, size_t>{766, 7}, {257, 7}, {766, 6}}) {
            f->words(f->ctl[0], 0, 1);
            f->resize(width);
            std::vector<group_sums::Case> phase;
            std::vector<float> head(want.begin(), want.begin() + width);
            for (size_t i = 0; i < count; ++i) {
                phase.push_back(group_sums::make(W, width, uint32_t(7100 + el + i)));
                for (size_t m = 0; m < W; ++m) b.write(*f->part[m], (el + i) * width * sizeof(float), phase.back().partial[m].data(), width * sizeof(float));
            }
            for (size_t i = 0; i < count; ++i, ++el) f->epoch(base + uint32_t(el) + 1, el, false, 0, gen);
            head = oracle_run(phase, 0, count, head, false);
            std::copy(head.begin(), head.end(), want.begin());
        }
        for (size_t m = 0; m < W; ++m) {
            const std::vector<uint32_t> got = f->words(f->res[m], 0, n);
            require(!std::memcmp(got.data(), want.data(), n * sizeof(float)), "a tagged sum after another n on the same rows is not the oracle's");
        }
        checks += W;
    }
    {
        // Members 1 and 2 send epoch 9, receiver 0's own member never does: it times out at its own rows.
        ++gen;
        auto f = group(base);
        for (size_t m = 1; m < W; ++m) f->push(m, base + 1, 16u, 4, gen, 0, false, 0, f->G);
        f->recv(0, base, 3u | 8u, gen, 0, 0, f->G, 0, f->G, FlagGroup::kShort);
        untouched(*f, 0, "a tagged receiver missing its own rows did not abort once, or acked");
    }
    {
        // Three groups at 2000 floats, one slot of group 2 never sent: group 2 aborts and writes none of its floats, whatever the other groups do.
        ++gen;
        const size_t wide = 2000;
        FlagGroup f(b, W, wide, 0, 1, base, true);
        const group_sums::Case k = group_sums::make(W, wide, 7300);
        for (size_t m = 0; m < W; ++m) {
            b.write(*f.part[m], 0, k.partial[m].data(), wide * sizeof(float));
            b.write(*f.res[m], 0, k.start.data(), wide * sizeof(float));
        }
        for (size_t m = 0; m < W; ++m) f.push(m, base + 1, 16u, 4, gen, 0, false, 0, f.G);
        const size_t at = 1 * f.inbox + f.tag_at + row + 4 * 600;
        slot = f.words(f.in[0], at, 4);
        slot[3] = base;
        b.write(*f.in[0], at * sizeof(uint32_t), slot.data(), slot.size() * sizeof(uint32_t));
        f.recv(0, base, 8u, gen, 0, 0, f.G, 0, f.G, FlagGroup::kShort);
        const std::vector<uint32_t> c = f.words(f.ctl[0], 0, 16 * 4);
        require(f.G == 3 && c[0] == gen && c[2] >= 1 && c[16 * 3] == base, "a tagged group missing a slot did not abort, or acked");
        std::vector<uint32_t> tail(wide - 1536);
        std::memcpy(tail.data(), k.start.data() + 1536, tail.size() * sizeof(float));
        require(f.words(f.res[0], 1536, wide - 1536) == tail, "a tagged group that aborted wrote its residual");
        checks += 2;
    }
    {
        // After an aborted batch, the next one at base 40 and generation gen + 1 sums exactly despite the abort word.
        auto f = group(base);
        ++gen;
        for (size_t m = 0; m < 2; ++m) f->push(m, base + 1, 16u, 4, gen, 0, false, 0, f->G);
        f->recv(0, base, 8u, gen, 0, 0, f->G, 0, f->G, FlagGroup::kShort);
        for (size_t m = 0; m < W; ++m) b.write(*f->res[m], 0, cases[0].start.data(), n * sizeof(float));
        const uint32_t next = 40;
        ++gen;
        for (size_t el = 0; el < E; ++el) f->epoch(next + uint32_t(el) + 1, el, false, 0, gen);
        const std::vector<float> want = oracle_run(cases, 0, E, cases[0].start, false);
        for (size_t m = 0; m < W; ++m) {
            const std::vector<uint32_t> got = f->words(f->res[m], 0, n);
            require(!std::memcmp(got.data(), want.data(), n * sizeof(float)), "the tagged batch after an aborted one is not the oracle's sum");
        }
        checks += W;
    }
    return checks;
}

// Every source count from 1 to backend::kMaxTensorWidth, a buffer a source, added into a residual, written over it and kept, each the oracle's bits (tests/group_sums.hpp).
// Written over its first source, as a sum in place is, the sum is read before it is written.
size_t check_sources(backend::VulkanBackend& b) {
    using backend::CSlice;
    using backend::Slice;
    size_t checks = 0;
    uint32_t seed = 7;
    for (size_t W = 1; W <= backend::kMaxTensorWidth; ++W)
        for (size_t n : {size_t(1), size_t(255), size_t(256), size_t(257), size_t(1000)})
            for (size_t offset : {size_t(0), size_t(7)})
                for (int mode = 0; mode < 4; ++mode) {
                    const bool replace = mode & 1, keep = mode & 2;
                    const group_sums::Case k = group_sums::make(W, n, seed++);
                    std::vector<backend::BufferPtr> src;
                    std::vector<CSlice> sources;
                    for (size_t m = 0; m < W; ++m) {
                        src.push_back(b.alloc(n * sizeof(float), backend::Memory::device));
                        b.write(*src.back(), 0, k.partial[m].data(), n * sizeof(float));
                        sources.push_back({src.back().get(), 0});
                    }
                    const backend::BufferPtr x = b.alloc((n + offset) * sizeof(float), backend::Memory::device), kept = b.alloc(n * sizeof(float), backend::Memory::device);
                    b.write(*x, offset * sizeof(float), k.start.data(), n * sizeof(float));
                    const Slice kept_rows{kept.get(), 0};
                    b.sum_rows(Slice{x.get(), offset}, sources.data(), W, n, keep ? &kept_rows : nullptr, replace);
                    b.submit();
                    std::vector<float> got(n);
                    b.read(*x, offset * sizeof(float), got.data(), n * sizeof(float));
                    const std::vector<float> want = group_sums::oracle(k, replace), sum = group_sums::oracle(k, true);
                    require(!std::memcmp(got.data(), want.data(), n * sizeof(float)), "a sum of sources is not the oracle's in member order");
                    if (keep) {
                        b.read(*kept, 0, got.data(), n * sizeof(float));
                        require(!std::memcmp(got.data(), sum.data(), n * sizeof(float)), "a kept sum is not the oracle's in member order");
                    }
                    checks += 1 + keep;
                }
    // In place over source 0: each member's own rows are its residual and its first source.
    for (size_t W : {size_t(2), size_t(5), backend::kMaxTensorWidth}) {
        const size_t n = 1000;
        const group_sums::Case k = group_sums::make(W, n, seed++);
        std::vector<backend::BufferPtr> src;
        std::vector<CSlice> sources;
        for (size_t m = 0; m < W; ++m) {
            src.push_back(b.alloc(n * sizeof(float), backend::Memory::device));
            b.write(*src.back(), 0, k.partial[m].data(), n * sizeof(float));
            sources.push_back({src.back().get(), 0});
        }
        b.sum_rows(Slice{src[0].get(), 0}, sources.data(), W, n, nullptr, true);
        b.submit();
        std::vector<float> got(n);
        b.read(*src[0], 0, got.data(), n * sizeof(float));
        const std::vector<float> want = group_sums::oracle(k, true);
        require(!std::memcmp(got.data(), want.data(), n * sizeof(float)), "a sum written over its first source is not the oracle's");
        ++checks;
    }
    bool refused = false;
    try {
        std::vector<CSlice> many(backend::kMaxTensorWidth + 1);
        const backend::BufferPtr x = b.alloc(sizeof(float), backend::Memory::device);
        b.sum_rows(Slice{x.get(), 0}, many.data(), many.size(), 1, nullptr);
    } catch (const std::logic_error&) {
        refused = true;
    }
    require(refused, "a sum of more sources than the widest group was taken");
    return checks + 1;
}

// The tagged route of VulkanCollective over 2 and 4 devices: group_sums::check's sums in place go by it below the limit and by sync files past it, then 128 sums in place in one batch of mixed n, every eighth past the limit.
// Each member's rows must be the oracle's bits in member order, and the route's count must show which sums it took.
size_t check_route(const std::vector<std::unique_ptr<backend::VulkanBackend>>& devices) {
    constexpr size_t asked = 3072, rows = 16384;
    size_t checks = 0;
    for (size_t W : {size_t(2), size_t(4)}) {
        if (devices.size() < W) continue;
        std::vector<backend::Backend*> group;
        for (size_t m = 0; m < W; ++m) group.push_back(devices[m].get());
        auto c = devices[0]->join(group, rows, 1);
        require(c != nullptr, "no Vulkan collective over devices that share memory");
        const size_t limit = backend::VulkanSumTest::tag(*c, asked);
        if (!limit) {
            std::cout << "vulkan-sum: no tagged route over " << W << " devices, a member lacking a receive queue, a clock or uncached memory\n";
            return checks;
        }
        checks += group_sums::check(group, *c, 1, {1, 3, 766, limit, limit + 1}, uint32_t(9000 + W), [](bool ok, const std::string& what) { require(ok, what.c_str()); });
        const size_t before = backend::VulkanSumTest::tagged_sums(*c);
        require(before == 16, "the tagged route did not take every sum into a residual and in place below its limit, or took one past it");
        const group_sums::Case k = group_sums::make(W, rows, uint32_t(9100 + W));
        std::vector<std::vector<float>> want = k.partial;
        for (size_t m = 0; m < W; ++m) {
            const backend::Slice p = c->partial(m);
            group[m]->write(*p.buffer, p.offset * sizeof(float), k.partial[m].data(), rows * sizeof(float));
        }
        const size_t ns[4] = {1, 766, 3, limit};
        size_t past = 0;
        for (size_t i = 0; i < 128; ++i) {
            const size_t n = i % 8 == 7 ? limit + 1 : ns[i % 4];
            past += n > limit;
            c->sum_in_place(n, 1);
            for (size_t j = 0; j < n; ++j) {
                float t = want[0][j];
                for (size_t m = 1; m < W; ++m) t += want[m][j];
                for (size_t m = 0; m < W; ++m) want[m][j] = t;
            }
        }
        for (size_t m = 0; m < W; ++m) {
            group[m]->submit();
            std::vector<float> got(rows);
            const backend::Slice p = c->partial(m);
            group[m]->read(*p.buffer, p.offset * sizeof(float), got.data(), rows * sizeof(float));
            require(!std::memcmp(got.data(), want[m].data(), rows * sizeof(float)), "a batch of tagged sums in place is not the oracle's in member order");
            ++checks;
        }
        require(backend::VulkanSumTest::tagged_sums(*c) == before + 128 - past, "the tagged route's count is not the batch's sums below its limit");
        std::cout << "vulkan-sum: " << W << " devices, " << backend::VulkanSumTest::tagged_sums(*c) << " sums by the tagged route, " << 4 + past << " past it by sync files\n";
    }
    return checks;
}

// Member 0's recorded commands, read from its device's function table: 'B' a barrier with its first memory barrier's accesses (none for an execution-only one), 'D' a dispatch, 'C' a copy.
struct Recorded {
    char kind;
    VkAccessFlags src, dst;
};
std::vector<Recorded> recorded;
PFN_vkCmdPipelineBarrier real_barrier;
PFN_vkCmdDispatch real_dispatch;
PFN_vkCmdCopyBuffer real_copy;
void VKAPI_PTR record_barrier(VkCommandBuffer c, VkPipelineStageFlags s, VkPipelineStageFlags d, VkDependencyFlags f, uint32_t mn, const VkMemoryBarrier* m, uint32_t bn,
                              const VkBufferMemoryBarrier* b, uint32_t in, const VkImageMemoryBarrier* i) {
    recorded.push_back({'B', mn ? m[0].srcAccessMask : 0u, mn ? m[0].dstAccessMask : 0u});
    real_barrier(c, s, d, f, mn, m, bn, b, in, i);
}
void VKAPI_PTR record_dispatch(VkCommandBuffer c, uint32_t x, uint32_t y, uint32_t z) {
    recorded.push_back({'D', 0, 0});
    real_dispatch(c, x, y, z);
}
void VKAPI_PTR record_copy(VkCommandBuffer c, VkBuffer s, VkBuffer d, uint32_t n, const VkBufferCopy* r) {
    recorded.push_back({'C', 0, 0});
    real_copy(c, s, d, n, r);
}

// A tagged sum's barriers on member 0, between the rows' writer (a dispatch, or a copy where `copied`), the sender, the gate and a dispatch reading the rows.
// On RADV only the write-back barrier between sender and gate, elsewhere one making shader writes visible; after a dispatch the sender follows by execution order alone where `weak_before`, after a copy by a full barrier.
void require_barriers(bool copied, bool radv, bool weak_before) {
    std::vector<size_t> cmds;
    for (size_t i = 0; i < recorded.size(); ++i)
        if (recorded[i].kind != 'B') cmds.push_back(i);
    require(cmds.size() >= 4, "a tagged sum between a writer and a reader did not record four commands on member 0");
    auto between = [&](size_t a) {
        std::vector<Recorded> b;
        for (size_t i = cmds[a] + 1; i < cmds[a + 1]; ++i) b.push_back(recorded[i]);
        return b;
    };
    const std::vector<Recorded> before = between(0), middle = between(1), after = between(2);
    require(recorded[cmds[0]].kind == (copied ? 'C' : 'D'), "the rows' writer is not the first command recorded");
    const auto shows = [](const std::vector<Recorded>& b) {
        return std::any_of(b.begin(), b.end(), [](const Recorded& r) { return (r.src & VK_ACCESS_SHADER_WRITE_BIT) && (r.dst & VK_ACCESS_SHADER_READ_BIT); });
    };
    if (radv) require(middle.size() == 1 && middle[0].src == VK_ACCESS_SHADER_WRITE_BIT && middle[0].dst == 0, "the sender and the gate are not separated by the write-back barrier alone");
    else require(shows(middle), "off RADV the sender and the gate are not separated by a barrier making shader writes visible");
    const bool visible = shows(after);
    require(visible, "a dispatch reading the rows after a tagged sum is not behind a barrier making shader writes visible");
    if (copied) {
        const bool full = std::any_of(before.begin(), before.end(), [](const Recorded& r) { return (r.src & VK_ACCESS_TRANSFER_WRITE_BIT) && (r.dst & VK_ACCESS_SHADER_READ_BIT); });
        require(full, "a sender after a copy into its rows is not behind a barrier making the copy visible");
    } else {
        if (radv) require(before.size() == 1, "a sender after a dispatch writing its rows is not behind exactly one barrier");
        else require(shows(before), "off RADV a sender after a dispatch writing its rows is not behind a barrier making shader writes visible");
        if (weak_before) require(before[0].src == 0 && before[0].dst == 0, "a sender after a dispatch writing its rows is behind a memory barrier rather than execution order");
    }
}

// Tagged sums over two members between a writer of each member's rows, a dispatch or a copy by turns, and a dispatch reading them, ordered and then unordered: member 0's barriers as require_barriers holds them.
// Ordered, each epoch's read is the oracle's sum; the reader leaves the rows in the cache of the units it ran on, so a reader behind too weak a barrier would see the last epoch's rows.
size_t check_tagged_barriers(const std::vector<std::unique_ptr<backend::VulkanBackend>>& devices) {
    constexpr size_t rows = 4096, limit = 3072, n = 3072, E = 32;
    if (devices.size() < 2) {
        std::cout << "vulkan-sum: skip a tagged sum's barriers, fewer than two devices\n";
        return 0;
    }
    std::vector<backend::Backend*> group{devices[0].get(), devices[1].get()};
    // The rows outlive the collective, whose teardown waits for the members' queued work.
    std::vector<group_sums::Case> cases;
    std::vector<backend::BufferPtr> src, out;
    auto c = devices[0]->join(group, rows, 1);
    require(c != nullptr, "no Vulkan collective over devices that share memory");
    if (!backend::VulkanSumTest::tag(*c, limit)) {
        std::cout << "vulkan-sum: skip a tagged sum's barriers, a member lacking a receive queue, a clock or uncached memory\n";
        return 0;
    }
    for (size_t el = 0; el < E; ++el) cases.push_back(group_sums::make(2, n, uint32_t(9500 + el)));
    for (size_t m = 0; m < 2; ++m) {
        src.push_back(group[m]->alloc(E * n * sizeof(float)));
        out.push_back(group[m]->alloc(E * n * sizeof(float)));
        for (size_t el = 0; el < E; ++el) group[m]->write(*src[m], el * n * sizeof(float), cases[el].partial[m].data(), n * sizeof(float));
        group[m]->submit();
    }
    backend::Fn& fn = devices[0]->device()->fn;
    const backend::Fn saved = fn;
    real_barrier = saved.vkCmdPipelineBarrier;
    real_dispatch = saved.vkCmdDispatch;
    real_copy = saved.vkCmdCopyBuffer;
    fn.vkCmdPipelineBarrier = record_barrier;
    fn.vkCmdDispatch = record_dispatch;
    fn.vkCmdCopyBuffer = record_copy;
    const bool matched = devices[0]->device()->matched_barriers, on_radv = devices[0]->device()->radv;
    const auto restore = [&] {
        fn = saved;
        for (size_t m = 0; m < 2; ++m) {
            devices[m]->device()->radv = on_radv;
            group[m]->unordered(false);
        }
    };
    size_t checks = 0;
    try {
        // On RADV the barriers other drivers take run as well, the members' driver flag cleared.
        for (int arm = 0; arm < (on_radv ? 4 : 2); ++arm) {
            const bool radv = on_radv && arm < 2;
            const int unordered = arm % 2;
            for (size_t m = 0; m < 2; ++m) devices[m]->device()->radv = radv;
            for (backend::Backend* d : group) d->unordered(unordered != 0);
            for (size_t el = 0; el < E; ++el) {
                const bool copied = el % 2 == 1;
                recorded.clear();
                for (size_t m = 0; m < 2; ++m) {
                    const backend::Slice p = c->partial(m);
                    if (copied) {
                        group[m]->copy(*p.buffer, p.offset * sizeof(float), *src[m], el * n * sizeof(float), n * sizeof(float));
                    } else {
                        const backend::CSlice s{src[m].get(), el * n};
                        devices[m]->sum_rows(p, &s, 1, n, nullptr, true);
                    }
                }
                c->sum_in_place(n, 1);
                for (size_t m = 0; m < 2; ++m) {
                    const backend::CSlice p = c->partial(m);
                    devices[m]->sum_rows(backend::Slice{out[m].get(), el * n}, &p, 1, n, nullptr, true);
                }
                require_barriers(copied, radv, radv && (matched || unordered));
                for (backend::Backend* d : group) d->submit();
                ++checks;
            }
            for (backend::Backend* d : group) d->unordered(false);
            if (unordered) continue;
            for (size_t m = 0; m < 2; ++m) {
                std::vector<float> got(E * n);
                group[m]->read(*out[m], 0, got.data(), got.size() * sizeof(float));
                for (size_t el = 0; el < E; ++el) {
                    std::vector<float> want(n);
                    for (size_t j = 0; j < n; ++j) want[j] = cases[el].partial[0][j] + cases[el].partial[1][j];
                    require(!std::memcmp(got.data() + el * n, want.data(), n * sizeof(float)), "a dispatch reading the rows after a tagged sum did not read the oracle's sum");
                    ++checks;
                }
            }
        }
    } catch (...) {
        restore();
        throw;
    }
    restore();
    std::cout << "vulkan-sum: " << checks << " checks of a tagged sum's barriers and reads behind them, " << (matched ? "matched" : "full") << " barriers" << (on_radv ? ", RADV's and other drivers'" : "") << "\n";
    return checks;
}

// Two tagged groups sharing a member, {0, 1} and {1, 2}: 6 sums of each with both batches open and the first member's flush alone submitting them, then 12 alternating, ordered and then unordered.
// A flush that closed one group would leave the other's senders without receivers, and alternating sums whose receivers queued by group would wait on each other, both until the cap aborts.
size_t check_shared(const std::vector<std::unique_ptr<backend::VulkanBackend>>& devices) {
    constexpr size_t limit = 3072, rows = 4096;
    if (devices.size() < 3) {
        std::cout << "vulkan-sum: skip two tagged groups sharing a member, fewer than three devices\n";
        return 0;
    }
    std::vector<backend::Backend*> ga{devices[0].get(), devices[1].get()}, gb{devices[1].get(), devices[2].get()};
    auto a = devices[0]->join(ga, rows, 1);
    auto b = devices[1]->join(gb, rows, 1);
    require(a && b, "no Vulkan collectives over devices that share memory");
    if (!backend::VulkanSumTest::tag(*a, limit) || !backend::VulkanSumTest::tag(*b, limit)) {
        std::cout << "vulkan-sum: skip two tagged groups sharing a member, a member lacking a receive queue, a clock or uncached memory\n";
        return 0;
    }
    size_t checks = 0;
    for (int unordered = 0; unordered < 2; ++unordered) {
        const group_sums::Case ka = group_sums::make(2, rows, uint32_t(9200 + unordered)), kb = group_sums::make(2, rows, uint32_t(9300 + unordered));
        std::vector<std::vector<float>> wa = ka.partial, wb = kb.partial;
        for (size_t m = 0; m < 2; ++m) {
            const backend::Slice pa = a->partial(m), pb = b->partial(m);
            ga[m]->write(*pa.buffer, pa.offset * sizeof(float), ka.partial[m].data(), rows * sizeof(float));
            gb[m]->write(*pb.buffer, pb.offset * sizeof(float), kb.partial[m].data(), rows * sizeof(float));
        }
        for (backend::Backend* d : {ga[0], ga[1], gb[1]}) d->unordered(unordered != 0);
        const size_t ns[3] = {766, 3, limit};
        for (size_t i = 0; i < 24; ++i) {
            const size_t n = ns[i % 3];
            const bool second = i < 12 ? i >= 6 : i % 2 != 0;
            (second ? b : a)->sum_in_place(n, 1);
            std::vector<std::vector<float>>& w = second ? wb : wa;
            for (size_t j = 0; j < n; ++j) w[0][j] = w[1][j] = w[0][j] + w[1][j];
        }
        for (backend::Backend* d : {ga[0], ga[1], gb[1]}) d->unordered(false);
        devices[0]->submit();
        for (size_t m = 0; m < 2; ++m) {
            std::vector<float> got(rows);
            const backend::Slice pa = a->partial(m), pb = b->partial(m);
            ga[m]->read(*pa.buffer, pa.offset * sizeof(float), got.data(), rows * sizeof(float));
            require(!std::memcmp(got.data(), wa[m].data(), rows * sizeof(float)), "a tagged group beside another sharing its member is not the oracle's");
            gb[m]->read(*pb.buffer, pb.offset * sizeof(float), got.data(), rows * sizeof(float));
            require(!std::memcmp(got.data(), wb[m].data(), rows * sizeof(float)), "a tagged group sharing a member with an open one is not the oracle's");
            checks += 2;
        }
    }
    require(backend::VulkanSumTest::tagged_sums(*a) == 24 && backend::VulkanSumTest::tagged_sums(*b) == 24, "the tagged route did not take the shared groups' sums");
    return checks;
}

// Collectives over groups that share members route each device through one queue thread while any of them lives and give it back with the last; a group over two live groups' queue threads is refused routing nobody.
// Then a fresh group sums by sync files, so the queues work alone again.
size_t check_routes(const std::vector<std::unique_ptr<backend::VulkanBackend>>& devices) {
    constexpr size_t rows = 256;
    if (devices.size() < 3) {
        std::cout << "vulkan-sum: skip groups sharing members giving their queues back, fewer than three devices\n";
        return 0;
    }
    backend::VulkanBackend *d0 = devices[0].get(), *d1 = devices[1].get(), *d2 = devices[2].get();
    size_t checks = 0;
    {
        auto a = d0->join({d0, d1}, rows, 1);
        auto b = d1->join({d1, d2}, rows, 1);
        require(a && b, "no Vulkan collectives over devices that share memory");
        require(d0->submitter() && d0->submitter() == d1->submitter() && d1->submitter() == d2->submitter(), "groups sharing a member are not on one queue thread");
        a.reset();
        require(!d0->submitter() && d1->submitter() && d2->submitter(), "a group gone did not give back the member no other group holds, or gave back a shared one");
        b.reset();
        require(!d1->submitter() && !d2->submitter(), "the last group over its members did not give their queue calls back");
        checks += 3;
    }
    {
        auto a = d0->join({d0, d1}, rows, 1);
        auto b = d2->join({d2, d1}, rows, 1);
        require(a && b && d2->submitter() == d0->submitter(), "a group whose first member is fresh did not take its other member's queue thread");
        ++checks;
        if (devices.size() >= 4) {
            backend::VulkanBackend* d3 = devices[3].get();
            b.reset();
            auto c = d2->join({d2, d3}, rows, 1);
            const auto s0 = d0->submitter(), s2 = d2->submitter();
            bool refused = false;
            try {
                auto x = d1->join({d1, d2}, rows, 1);
            } catch (const std::runtime_error&) {
                refused = true;
            }
            require(refused && d0->submitter() == s0 && d1->submitter() == s0 && d2->submitter() == s2 && d3->submitter() == s2, "a group over two groups' queue threads was not refused, or the refusal moved a member");
            ++checks;
        }
    }
    require(!d0->submitter() && !d1->submitter() && !d2->submitter() && (devices.size() < 4 || !devices[3]->submitter()), "groups gone left a member on a queue thread");
    auto c = d0->join({d0, d1}, rows, 1);
    std::vector<backend::Backend*> group{d0, d1};
    checks += group_sums::check(group, *c, 1, {1, 255}, 9400u, [](bool ok, const std::string& what) { require(ok, what.c_str()); });
    return checks + 1;
}

// A construction that throws part way through making the tagged route: one member's command pool refused, every pool and receive timeline made is destroyed, the members get their queue calls back, and a later group over them sums.
int pools_made = 0, pools_gone = 0, timelines_made = 0, timelines_gone = 0;
VkResult VKAPI_PTR refuse_pool(VkDevice, const VkCommandPoolCreateInfo*, const VkAllocationCallbacks*, VkCommandPool*) { return VK_ERROR_OUT_OF_DEVICE_MEMORY; }
PFN_vkCreateCommandPool real_create_pool;
PFN_vkDestroyCommandPool real_destroy_pool;
PFN_vkCreateSemaphore real_create_semaphore;
PFN_vkDestroySemaphore real_destroy_semaphore;
VkResult VKAPI_PTR count_pool(VkDevice d, const VkCommandPoolCreateInfo* i, const VkAllocationCallbacks* a, VkCommandPool* p) {
    const VkResult r = real_create_pool(d, i, a, p);
    pools_made += r == VK_SUCCESS;
    return r;
}
void VKAPI_PTR uncount_pool(VkDevice d, VkCommandPool p, const VkAllocationCallbacks* a) {
    pools_gone += p != VK_NULL_HANDLE;
    real_destroy_pool(d, p, a);
}
VkResult VKAPI_PTR count_semaphore(VkDevice d, const VkSemaphoreCreateInfo* i, const VkAllocationCallbacks* a, VkSemaphore* s) {
    const VkResult r = real_create_semaphore(d, i, a, s);
    timelines_made += r == VK_SUCCESS;
    return r;
}
void VKAPI_PTR uncount_semaphore(VkDevice d, VkSemaphore s, const VkAllocationCallbacks* a) {
    timelines_gone += s != VK_NULL_HANDLE;
    real_destroy_semaphore(d, s, a);
}

size_t check_tag_throws(const std::vector<std::unique_ptr<backend::VulkanBackend>>& devices) {
    constexpr size_t rows = 4096, limit = 3072;
    if (devices.size() < 2) {
        std::cout << "vulkan-sum: skip a construction throwing in the tagged route, fewer than two devices\n";
        return 0;
    }
    backend::VulkanBackend *d0 = devices[0].get(), *d1 = devices[1].get();
    for (backend::VulkanBackend* d : {d0, d1}) {
        const backend::Device& v = *d->device();
        if (!v.receive_queue || !v.device_clock || !v.uncached_memory || !(v.timestamp_ns > 0)) {
            std::cout << "vulkan-sum: skip a construction throwing in the tagged route, a member lacking a receive queue, a clock or uncached memory\n";
            return 0;
        }
    }
    backend::Fn saved[2] = {d0->device()->fn, d1->device()->fn};
    real_create_pool = saved[0].vkCreateCommandPool;
    real_destroy_pool = saved[0].vkDestroyCommandPool;
    real_create_semaphore = saved[0].vkCreateSemaphore;
    real_destroy_semaphore = saved[0].vkDestroySemaphore;
    for (backend::VulkanBackend* d : {d0, d1}) {
        backend::Fn& fn = d->device()->fn;
        fn.vkCreateCommandPool = d == d1 ? refuse_pool : count_pool;
        fn.vkDestroyCommandPool = uncount_pool;
        fn.vkCreateSemaphore = count_semaphore;
        fn.vkDestroySemaphore = uncount_semaphore;
    }
    bool threw = false;
    try {
        backend::VulkanCollective c({d0, d1}, rows, 1, limit);
    } catch (const std::exception&) {
        threw = true;
    }
    d0->device()->fn = saved[0];
    d1->device()->fn = saved[1];
    require(threw, "a refused command pool did not fail the collective's construction");
    require(pools_made == 1 && pools_gone == pools_made, "a construction that threw left a receive command pool");
    require(timelines_made > 0 && timelines_gone == timelines_made, "a construction that threw left a semaphore");
    require(!d0->submitter() && !d1->submitter(), "a construction that threw left its members on its queue thread");
    auto c = d0->join({d0, d1}, rows, 1);
    std::vector<backend::Backend*> group{d0, d1};
    require(c && backend::VulkanSumTest::tag(*c, limit), "no tagged collective after a construction that threw");
    const size_t checks = group_sums::check(group, *c, 1, {3, 766}, 9500u, [](bool ok, const std::string& what) { require(ok, what.c_str()); });
    return checks + 4;
}

bool injected(backend::VulkanBackend& d) {
    try {
        d.submit();
    } catch (const std::exception& e) {
        return std::strstr(e.what(), "injected") != nullptr;
    }
    return false;
}

// A queue-thread failure while a tagged batch is open is kept by a wait and by a group's teardown for the next hand-over, and a member alone after it still works.
// A sum failing part way closes the group's whole open batch, so a group sharing its member does not wait out the cap behind its pushes.
size_t check_teardown_faults(const std::vector<std::unique_ptr<backend::VulkanBackend>>& devices) {
    constexpr size_t asked = 3072, rows = 16384;
    if (devices.size() < 3) {
        std::cout << "vulkan-sum: skip teardown faults of two tagged groups sharing a member, fewer than three devices\n";
        return 0;
    }
    backend::VulkanBackend *d0 = devices[0].get(), *d1 = devices[1].get(), *d2 = devices[2].get();
    size_t checks = 0;
    for (int teardown = 0; teardown < 2; ++teardown) {
        auto a = d0->join({d0, d1}, rows, 1);
        auto b = d1->join({d1, d2}, rows, 1);
        require(a && b, "no Vulkan collectives over devices that share memory");
        if (!backend::VulkanSumTest::tag(*a, asked) || !backend::VulkanSumTest::tag(*b, asked)) {
            std::cout << "vulkan-sum: skip teardown faults of two tagged groups sharing a member, a member lacking a receive queue, a clock or uncached memory\n";
            return 0;
        }
        a->sum_in_place(766, 1);
        backend::VulkanSumTest::inject(*d0);
        if (teardown) a.reset();
        else a->wait(0);
        require(injected(teardown ? *d1 : *d0), teardown ? "a tagged group's teardown lost a queue-thread failure" : "a wait closing a tagged batch lost a queue-thread failure");
        ++checks;
        if (teardown) {
            const float one = 1.0f;
            float got = 0.0f;
            backend::BufferPtr x = d0->alloc(2 * sizeof(float), backend::Memory::device);
            d0->write(*x, 0, &one, sizeof(float));
            d0->copy(*x, sizeof(float), *x, 0, sizeof(float));
            d0->read(*x, sizeof(float), &got, sizeof(float));
            require(got == one, "a member alone after its group's teardown with a failure does not work");
            ++checks;
        }
    }
    auto a = d0->join({d0, d1}, rows, 1);
    auto b = d1->join({d1, d2}, rows, 1);
    std::vector<backend::Backend*> ga{d0, d1}, gb{d1, d2};
    const size_t limit = a && b ? backend::VulkanSumTest::tag(*a, asked) : 0;
    require(limit && limit < rows && backend::VulkanSumTest::tag(*b, asked), "no tagged collectives after a queue-thread failure");
    const group_sums::Case ka = group_sums::make(2, rows, 9600u), kb = group_sums::make(2, rows, 9700u);
    std::vector<std::vector<float>> wa = ka.partial, wb = kb.partial;
    for (size_t m = 0; m < 2; ++m) {
        const backend::Slice pa = a->partial(m), pb = b->partial(m);
        ga[m]->write(*pa.buffer, pa.offset * sizeof(float), ka.partial[m].data(), rows * sizeof(float));
        gb[m]->write(*pb.buffer, pb.offset * sizeof(float), kb.partial[m].data(), rows * sizeof(float));
    }
    const auto add = [](std::vector<std::vector<float>>& w, size_t n) {
        for (size_t j = 0; j < n; ++j) w[0][j] = w[1][j] = w[0][j] + w[1][j];
    };
    a->sum_in_place(766, 1);
    add(wa, 766);
    b->sum_in_place(766, 1);
    add(wb, 766);
    const auto start = std::chrono::steady_clock::now();
    backend::VulkanSumTest::release(*a);
    std::vector<float> got(rows);
    for (size_t m = 0; m < 2; ++m) {
        const backend::Slice pb = b->partial(m);
        gb[m]->read(*pb.buffer, pb.offset * sizeof(float), got.data(), rows * sizeof(float));
        require(!std::memcmp(got.data(), wb[m].data(), rows * sizeof(float)), "a tagged group beside one whose sum failed is not the oracle's");
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    require(ms < 500.0, "a sum failing part way left its tagged pushes on a shared member to wait out the cap");
    a->sum_in_place(limit + 1, 1);
    add(wa, limit + 1);
    a->sum_in_place(766, 1);
    add(wa, 766);
    d0->submit();
    for (size_t m = 0; m < 2; ++m) {
        const backend::Slice pa = a->partial(m);
        ga[m]->read(*pa.buffer, pa.offset * sizeof(float), got.data(), rows * sizeof(float));
        require(!std::memcmp(got.data(), wa[m].data(), rows * sizeof(float)), "a tagged group after its failed sum is undone is not the oracle's");
    }
    require(backend::VulkanSumTest::tagged_sums(*a) == 2 && backend::VulkanSumTest::tagged_sums(*b) == 1, "the tagged route did not take the sums beside a failed one, or took the one past its limit");
    return checks + 5;
}

// The queue probes' settings: the backend whose call fails and whether that is a receivers' call, and the most calls seen at once.
const backend::VulkanBackend* probe_fails = nullptr;
bool probe_receivers = false;
std::atomic<int> probe_inside{0}, probe_most{0};

VkResult fail_one(const backend::VulkanBackend& b, bool receivers) {
    return &b == probe_fails && receivers == probe_receivers ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_SUCCESS;
}
// Each call held up to 200 ms for a second one beside it.
VkResult overlap(const backend::VulkanBackend&, bool) {
    const int now = ++probe_inside;
    int most = probe_most.load();
    while (now > most && !probe_most.compare_exchange_weak(most, now)) {}
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
    while (probe_most.load() < 2 && std::chrono::steady_clock::now() < end) std::this_thread::yield();
    --probe_inside;
    return VK_SUCCESS;
}

bool given_out(backend::VulkanBackend& d) {
    try {
        d.submit();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

// `first` and up to three more devices like it.
// A check that holds a queue at a gate opens its own: from then on Mesa submits that queue's work from another thread, so a later close's receivers may reach the kernel before their senders (docs/src/backends-vulkan.md).
std::vector<std::unique_ptr<backend::VulkanBackend>> open_alike(std::unique_ptr<backend::VulkanBackend> first) {
    std::vector<std::unique_ptr<backend::VulkanBackend>> devices;
    devices.push_back(std::move(first));
    for (int i = 1; i < 4; ++i) {
        try {
            auto next = std::make_unique<backend::VulkanBackend>(i);
            if (!backend::VulkanSumTest::alike(*devices[0], *next)) continue;   // such as a processor's own graphics beside the cards
            devices.push_back(std::move(next));
        } catch (const std::exception&) {
            break;
        }
    }
    return devices;
}

// A close of two tagged groups sharing a member makes its three members' queue calls side by side.
// A close failing on one member leaves the others' queued submissions made, and gives up receivers only where none reached the queue.
size_t check_submit_faults(size_t found) {
    constexpr size_t limit = 3072, rows = 4096;
    std::vector<std::unique_ptr<backend::VulkanBackend>> devices;
    if (found >= 3) devices = open_alike(std::make_unique<backend::VulkanBackend>(0));
    if (devices.size() < 3) {
        std::cout << "vulkan-sum: skip a close's queue calls of two tagged groups sharing a member, fewer than three devices\n";
        return 0;
    }
    backend::VulkanBackend *d0 = devices[0].get(), *d1 = devices[1].get(), *d2 = devices[2].get();
    using T = backend::VulkanSumTest;
    std::string missed;
    size_t checks = 0;
    const auto expect = [&](bool ok, const char* what) {
        if (!ok) missed += std::string(missed.empty() ? "" : "; ") + what;
        ++checks;
    };
    for (int step = 0; step < 3; ++step) {
        auto a = d0->join({d0, d1}, rows, 1);
        auto b = d1->join({d1, d2}, rows, 1);
        require(a && b, "no Vulkan collectives over devices that share memory");
        if (!T::tag(*a, limit) || !T::tag(*b, limit)) {
            std::cout << "vulkan-sum: skip a close's queue calls of two tagged groups sharing a member, a member lacking a receive queue, a clock or uncached memory\n";
            return checks;
        }
        a->sum_in_place(766, 1);
        b->sum_in_place(766, 1);
        VkSemaphore gate = VK_NULL_HANDLE;
        if (step == 0) {
            probe_most = 0;
            T::probe(overlap);
            T::close(*d0);
            T::probe(nullptr);
            expect(probe_most.load() >= 2, "a close of two tagged groups sharing a member made its members' queue calls one after another");
            expect(!given_out(*d0), "a close of two tagged groups sharing a member failed");
        } else {
            if (step == 2) gate = T::gate(*d1);
            const size_t signals = T::host_signals();
            probe_fails = d1;
            probe_receivers = step == 2;
            T::probe(fail_one);
            T::close(*d0);
            T::probe(nullptr);
            if (step == 1) {
                expect(!d0->lost(T::taken(*a, 0)) && !d2->lost(T::taken(*b, 1)), "a close failing on one member recorded the others' queued submissions lost");
                expect(d1->lost(T::taken(*a, 1)), "a close failing on one member did not record its submission lost");
            } else {
                // The first group's second member and both of the second group's never reached a receive queue, so three are given up from the host.
                expect(T::host_signals() - signals == 3, "a failed close gave up from the host receivers already on their receive queue");
                const bool early = T::received(*a, 0, 0);
                T::open_gate(*d1, gate);
                expect(!early, "a failed close signalled receivers from the host while their submission was pending");
                expect(T::received(*a, 0, 3000000000ull), "receivers submitted before a failed close never signalled");
            }
            expect(given_out(*d0), "a failed close lost its failure");
        }
        a.reset();
        b.reset();
        if (gate) T::destroy(*d1, gate);
    }
    require(missed.empty(), missed.c_str());
    return checks;
}

// Host signals of the watched receive timeline, and those that came before the batch below theirs had signalled.
VkSemaphore watched = VK_NULL_HANDLE;
PFN_vkSignalSemaphore real_signal;
PFN_vkGetSemaphoreCounterValue real_counter;
std::atomic<size_t> signals_seen{0}, signals_early{0};
VkResult VKAPI_PTR watch_signal(VkDevice d, const VkSemaphoreSignalInfo* si) {
    uint64_t at = 0;
    if (si->semaphore == watched) {
        ++signals_seen;
        if (real_counter(d, watched, &at) != VK_SUCCESS || at + 1 < si->value) ++signals_early;
    }
    return real_signal(d, si);
}

// A close that fails at a member's receive queue while the batch before it still runs there signals that member's timeline only after that batch has.
size_t check_pending_give_up(size_t found) {
    constexpr size_t limit = 3072, rows = 4096;
    std::vector<std::unique_ptr<backend::VulkanBackend>> devices;
    if (found >= 2) devices = open_alike(std::make_unique<backend::VulkanBackend>(0));
    if (devices.size() < 2 || devices[0]->device()->exchange_host) {
        std::cout << "vulkan-sum: skip a batch given up behind a pending one, no two devices with receive queues of their own\n";
        return 0;
    }
    using T = backend::VulkanSumTest;
    backend::VulkanBackend *d0 = devices[0].get(), *d1 = devices[1].get();
    auto c = d0->join({d0, d1}, rows, 1);
    require(c != nullptr, "no Vulkan collective over devices that share memory");
    if (!T::tag(*c, limit)) {
        std::cout << "vulkan-sum: skip a batch given up behind a pending one, a member lacking a receive queue, a clock or uncached memory\n";
        return 0;
    }
    // Member 1's first batch waits at a gate, so member 0's receivers of it spin to their bound.
    const VkSemaphore gate = T::gate(*d1);
    c->sum_in_place(766, 1);
    T::close(*d0);
    c->sum_in_place(766, 1);
    const backend::Fn saved = d0->device()->fn;
    real_signal = saved.vkSignalSemaphore;
    real_counter = saved.vkGetSemaphoreCounterValue;
    watched = T::receive_timeline(*c, 0);
    signals_seen = signals_early = 0;
    d0->device()->fn.vkSignalSemaphore = watch_signal;
    probe_fails = d0;
    probe_receivers = true;
    T::probe(fail_one);
    T::close(*d0);
    T::probe(nullptr);
    d0->device()->fn = saved;
    T::open_gate(*d1, gate);
    const bool told = given_out(*d0);
    c.reset();
    T::destroy(*d1, gate);
    require(signals_seen == 1, "a close failing at member 0's receive queue did not signal its timeline from the host once");
    require(!signals_early, "a batch given up signalled its receive timeline while the batch before it was pending");
    require(told, "a close failing behind a pending batch lost its failure");
    return 3;
}

VkResult VKAPI_PTR begin_fails(VkCommandBuffer, const VkCommandBufferBeginInfo*) { return VK_ERROR_OUT_OF_HOST_MEMORY; }

// A tagged sum whose recording throws, at member 1's push after member 0's or at its add into the residual, leaves the senders it recorded to their batch's close and the members' chunk flush on.
size_t check_record_throws(const std::vector<std::unique_ptr<backend::VulkanBackend>>& devices) {
    constexpr size_t limit = 3072, rows = 766;
    if (devices.size() < 2 || devices[0]->device()->exchange_host) {
        std::cout << "vulkan-sum: skip a tagged sum whose recording throws, no two devices with receive queues of their own\n";
        return 0;
    }
    using T = backend::VulkanSumTest;
    backend::VulkanBackend* d[2] = {devices[0].get(), devices[1].get()};
    std::string missed;
    size_t checks = 0;
    for (const bool push : {true, false}) {
        auto c = d[0]->join({d[0], d[1]}, rows, 1);
        require(c != nullptr, "no Vulkan collective over devices that share memory");
        if (!T::tag(*c, limit)) {
            std::cout << "vulkan-sum: skip a tagged sum whose recording throws, a member lacking a receive queue, a clock or uncached memory\n";
            return checks;
        }
        const std::string at = push ? "a throw at member 1's push" : "a throw at member 1's add";
        const auto expect = [&](bool ok, const char* what) {
            if (!ok) missed += (missed.empty() ? "" : "; ") + at + " " + what;
            ++checks;
        };
        std::vector<backend::BufferPtr> residual;
        const std::vector<float> ones(rows, 1.0f);
        for (size_t m = 0; m < 2; ++m) {
            const backend::Slice p = c->partial(m);
            residual.push_back(d[m]->alloc(rows * sizeof(float), backend::Memory::device));
            d[m]->write(*p.buffer, p.offset * sizeof(float), ones.data(), rows * sizeof(float));
            d[m]->write(*residual[m], 0, ones.data(), rows * sizeof(float));
        }
        for (size_t m = 0; m < 2; ++m) d[m]->sync();
        // Member 1's stream holds nothing yet, so its push begins a command buffer, which fails; its add takes a residual that starts past its buffer.
        const backend::Fn saved = d[1]->device()->fn;
        if (push) d[1]->device()->fn.vkBeginCommandBuffer = begin_fails;
        const uint64_t closed = T::closed(*c);
        bool threw = false;
        try {
            c->sum_into({backend::Slice{residual[0].get(), 0}, backend::Slice{residual[1].get(), push ? 0 : 2 * rows}}, rows, 1);
        } catch (const std::exception&) {
            threw = true;
        }
        d[1]->device()->fn = saved;
        expect(threw, "was lost");
        expect(!d[0]->defer_chunk && !d[1]->defer_chunk, "left a member's chunk flush off");
        d[0]->defer_chunk = d[1]->defer_chunk = false;
        (void)d[0]->submit();
        d[0]->submitter()->drain();
        expect(T::closed(*c) == closed + 1, "let member 0's senders be submitted without their batch's close");
        for (size_t m = 0; m < 2; ++m) d[m]->sync();
        // Member 1 sent nothing after a failed push, so member 0's receivers give up; before a failed add every row was sent.
        expect(c->gave_up() == push, push ? "is not told by the collective" : "gave up a sum whose rows were all sent");
        c.reset();
    }
    require(missed.empty(), missed.c_str());
    return checks;
}

// Host memory refused at each allocation in turn of a tagged sum's recording, and of its batch's close, until one passes with none refused.
// Sums recorded stay with a batch the next close takes, or are told as given up; a refused close that took nothing loses no sum, and the sum after any refusal is right.
size_t check_out_of_memory(const std::vector<std::unique_ptr<backend::VulkanBackend>>& devices) {
    constexpr size_t limit = 3072, rows = 766;
    if (devices.size() < 2 || devices[0]->device()->exchange_host) {
        std::cout << "vulkan-sum: skip a tagged sum without host memory, no two devices with receive queues of their own\n";
        return 0;
    }
    using T = backend::VulkanSumTest;
    backend::VulkanBackend* d[2] = {devices[0].get(), devices[1].get()};
    std::string missed;
    size_t checks = 0;
    for (const bool closing : {false, true}) {
        const std::string at = closing ? "a close without host memory " : "a sum without host memory ";
        const auto expect = [&](bool ok, const char* what) {
            if (!ok && missed.find(at + what) == std::string::npos) missed += (missed.empty() ? "" : "; ") + at + what;
            ++checks;
        };
        std::unique_ptr<backend::Collective> c;
        const std::vector<float> ones(rows, 1.0f);
        const auto fill = [&] {
            for (size_t m = 0; m < 2; ++m) {
                const backend::Slice p = c->partial(m);
                d[m]->write(*p.buffer, p.offset * sizeof(float), ones.data(), rows * sizeof(float));
            }
            for (size_t m = 0; m < 2; ++m) d[m]->sync();
        };
        const auto summed = [&] {
            std::vector<float> got(rows);
            for (size_t m = 0; m < 2; ++m) {
                const backend::Slice p = c->partial(m);
                d[m]->read(*p.buffer, p.offset * sizeof(float), got.data(), rows * sizeof(float));
                if (std::any_of(got.begin(), got.end(), [](float x) { return x != 2.0f; })) return false;
            }
            return true;
        };
        const auto finish = [&] {
            (void)d[0]->submit();
            (void)d[1]->submit();
            for (size_t m = 0; m < 2; ++m) d[m]->sync();
        };
        size_t kept = 0, given_up = 0;
        bool refused = true;
        for (int n = 1; refused; ++n) {
            require(n < 1000, "a tagged sum or its close allocates without end");
            if (!c) {
                c = d[0]->join({d[0], d[1]}, rows, 1);
                require(c != nullptr, "no Vulkan collective over devices that share memory");
                if (!T::tag(*c, limit)) {
                    std::cout << "vulkan-sum: skip a tagged sum without host memory, a member lacking a receive queue, a clock or uncached memory\n";
                    return checks;
                }
            }
            fill();
            if (closing) c->sum_in_place(rows, 1);
            refused = false;
            allocation_countdown = n;
            try {
                if (closing) T::close(*d[0]);
                else c->sum_in_place(rows, 1);
            } catch (const std::bad_alloc&) {
                refused = true;
            }
            allocation_countdown = -1;
            expect(!d[0]->defer_chunk && !d[1]->defer_chunk, "left a member's chunk flush off");
            expect(!T::recorded(*c) || T::listed(*c), "left sums that no close takes");
            const bool whole = closing && refused && T::listed(*c) && !T::told(*c);
            if (closing && refused) expect(whole || T::told(*c), "lost its sums and told nobody");
            if (!closing && refused && !T::recorded(*c)) c->sum_in_place(rows, 1);
            finish();
            const bool lost = c->gave_up();
            if (!refused || whole) expect(!lost && summed(), "was followed by a sum that is not the oracle's");
            kept += refused && !lost;
            given_up += refused && lost;
            if (!lost) continue;
            // The group's sums go by fences from here on.
            fill();
            c->sum_in_place(rows, 1);
            finish();
            expect(summed(), "was followed by a fenced sum that is not the oracle's");
            c.reset();
        }
        expect(kept > 0, "never kept its sums");
        std::cout << "vulkan-sum: of " << kept + given_up << " refusals " << (closing ? "in a close " : "in a sum ") << kept << " lost nothing and " << given_up << " were given up\n";
        c.reset();
    }
    require(missed.empty(), missed.c_str());
    return checks;
}

const backend::VulkanBackend* probe_frees = nullptr;   // the member whose receivers' call the gap probe stands before

// The gap a probe holds open on the queue thread, before the probed member's receivers' call, until the recording thread leaves it or 200 ms have passed, a fifth of a give-up.
enum { kGapAhead, kGapStands, kGapLeft };
std::atomic<int> gap{kGapLeft};

VkResult stand_in_gap(const backend::VulkanBackend& b, bool receivers) {
    int ahead = kGapAhead, stands = kGapStands;
    if (!receivers || &b != probe_frees || !gap.compare_exchange_strong(ahead, kGapStands)) return VK_SUCCESS;
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
    while (gap.load() == kGapStands && std::chrono::steady_clock::now() < end) std::this_thread::yield();
    gap.compare_exchange_strong(stands, kGapLeft);
    return VK_SUCCESS;
}

// What gives memory back in the gap: an idle buffer dropped by the member or by a second backend on its card, or a retired one freed as a slot opens.
// Or an outgrown slot: one opened that retired before the close or in the gap, or a receivers' one recorded.
enum { kDroppedBuffer, kDroppedBeside, kRetiredBuffer, kGrownSlot, kGrownSlotLate, kGrownReceivers, kGapRoutes };

// Each route on either member leaves the sums right and in time; only a slot retired in the gap and the next batch's receivers wait for the gap's end (docs/src/backends-vulkan.md, Dropped buffers).
// Each opens its devices anew, since the receivers wait for memory given back only where their own call maps some, as RADV's first on a queue does.
size_t check_gap_routes(size_t found) {
    constexpr size_t rows = 766, grown = 8192;
    if (found < 2) {
        std::cout << "vulkan-sum: skip the recording thread beside a close's queue calls, fewer than two devices\n";
        return 0;
    }
    using T = backend::VulkanSumTest;
    size_t checks = 0;
    for (int route = 0; route < kGapRoutes; ++route)
        for (size_t at = 0; at < 2; ++at) {
            const std::string where = " (route " + std::to_string(route) + ", member " + std::to_string(at) + ")";
            const auto expect = [&](bool ok, const char* what) {
                require(ok, (what + where).c_str());
                ++checks;
            };
            const auto first = std::make_unique<backend::VulkanBackend>(0), second = std::make_unique<backend::VulkanBackend>(1);
            backend::VulkanBackend* d[2] = {first.get(), second.get()};
            backend::VulkanBackend& b = *d[at];
            const std::shared_ptr<backend::Device>& dev = b.device();
            // A backend of no group on the member's card, as a second model or a drafter there is.
            const auto beside = route == kDroppedBeside ? std::make_unique<backend::VulkanBackend>(int(at)) : nullptr;
            const std::shared_ptr<backend::Device>& dropper = beside ? beside->device() : dev;
            if (dev->exchange_host) {
                std::cout << "vulkan-sum: skip the recording thread beside a close's queue calls, a host exchange's receivers running in the members' own streams\n";
                return checks;
            }
            auto c = d[0]->join({d[0], d[1]}, rows, 1);
            require(c != nullptr, "no Vulkan collective over devices that share memory");
            if (!T::tag(*c, 3072)) {
                std::cout << "vulkan-sum: skip the recording thread beside a close's queue calls, a member lacking a receive queue, a clock or uncached memory\n";
                return checks;
            }
            auto from = std::make_unique<backend::VulkanBuffer>(dev, 4096, false), to = std::make_unique<backend::VulkanBuffer>(dev, 4096, false);
            // Every receivers' slot outgrown, by batches whose sums alternate their size and so take a run each.
            for (size_t i = 0; route == kGrownReceivers && i < T::kReceivers; ++i) {
                for (size_t e = 0; e < 256; ++e) c->sum_in_place(1 + e % 2, 1);
                T::close(*d[0]);
            }
            const group_sums::Case k = group_sums::make(2, rows, 9900u + unsigned(2 * route + at));
            for (size_t m = 0; m < 2; ++m) {
                const backend::Slice p = c->partial(m);
                d[m]->write(*p.buffer, p.offset * sizeof(float), k.partial[m].data(), rows * sizeof(float));
                d[m]->sync();
            }
            // The slot opened after the sum's outgrown, with the ring's others between; a late one waits for the gate opened in the gap.
            const bool slot = route == kGrownSlot || route == kGrownSlotLate;
            VkSemaphore gate = VK_NULL_HANDLE;
            backend::Ticket last = 0;
            if (route == kGrownSlotLate) gate = T::gate(b);
            for (uint32_t i = 0; slot && i + 1 < T::kSlots; ++i) {
                for (size_t j = 0; j < (i ? 1 : grown); ++j) b.copy(*to, 0, *from, 0, 4);
                last = b.submit();
            }
            if (route == kGrownSlot) b.sync();
            // A mark the late route's main submission writes first, where the host reads it as it runs.
            const auto mark = std::make_unique<backend::VulkanBuffer>(dev, 4096, true, true);
            static_cast<uint32_t*>(mark->mapped())[1] = 1;
            const auto ran = [&] { return *static_cast<const volatile uint32_t*>(mark->mapped()) == 1; };
            if (route == kGrownSlotLate) b.copy(*mark, 0, *mark, 4, 4);
            c->sum_in_place(rows, 1);
            const backend::TicketLedger* ledger = dropper->tickets;
            auto dropped = std::make_unique<backend::VulkanBuffer>(dropper, 4096, false);
            if (route == kRetiredBuffer) {
                // Kept for a ticket of a ledger of its own, which the backend's has long passed.
                backend::TicketLedger ahead;
                ahead.take();
                dev->watch(&ahead);
                dropped.reset();
                dev->watch(ledger);
                require(dev->holds_graves(), "the buffer to free in the gap was freed before it");
            }
            // The late route's gap stands before every receivers' call, as no close submits receivers ahead of a main submission.
            // One there would hold the gated submission back, since amdgpu runs a user of imported memory after the users already submitted (docs/src/backends-vulkan.md, Dropped buffers).
            probe_frees = route == kGrownSlotLate ? d[0] : &b;
            gap = kGapAhead;
            T::probe(stand_in_gap);
            T::hand_over(*d[0]);
            const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (gap.load() == kGapAhead && std::chrono::steady_clock::now() < end) std::this_thread::yield();
            const bool stood = gap.load() != kGapAhead;
            if (gate) {
                T::open_gate(b, gate);
                b.wait(last);
                // The driver submits what the gate held on a thread of its own, and only a submission before the reset can hold it up.
                while (!ran() && std::chrono::steady_clock::now() < end) std::this_thread::yield();
            }
            if (route == kDroppedBuffer || route == kDroppedBeside) {
                // Without a ledger the drop counts as one of an idle device, which frees at once.
                dropper->watch(nullptr);
                dropped.reset();
                dropper->watch(ledger);
            } else if (route == kGrownReceivers) {
                c->sum_in_place(rows, 1);
                T::hand_over(*d[0]);
            } else {
                b.copy(*to, 0, *from, 0, 4);
            }
            const bool kept = dropper->holds_graves();
            const bool outlasted = gap.exchange(kGapLeft) == kGapLeft;
            T::drain(*d[0]);
            T::probe(nullptr);
            c->wait(0);
            expect(stood, "the queue thread never reached the gap");
            if (gate) expect(ran(), "the main submission behind the gate never ran");
            expect(!c->gave_up(), "memory given back between a tagged batch's main submissions and its receivers' held the receivers until the sum gave up");
            if (route == kDroppedBuffer || route == kDroppedBeside || route == kRetiredBuffer) expect(kept, "a buffer was freed between a tagged batch's submissions");
            if (route == kGrownSlotLate || route == kGrownReceivers) expect(outlasted, "an outgrown command buffer was reset between a tagged batch's submissions");
            else expect(!outlasted, "the recording thread waited for a close's queue calls without need");
            std::vector<float> got(rows), want(rows);
            for (size_t j = 0; j < rows; ++j) {
                want[j] = k.partial[0][j] + k.partial[1][j];
                if (route == kGrownReceivers) want[j] += want[j];
            }
            for (size_t m = 0; m < 2; ++m) {
                const backend::Slice p = c->partial(m);
                d[m]->read(*p.buffer, p.offset * sizeof(float), got.data(), rows * sizeof(float));
                expect(!std::memcmp(got.data(), want.data(), rows * sizeof(float)), "a tagged sum beside memory given back is not the oracle's");
                d[m]->sync();
            }
            if (beside) beside->sync();
            expect(!dropper->holds_graves(), "a buffer kept through a tagged batch's submissions was never given back");
            if (gate) T::destroy(b, gate);
        }
    return checks;
}

} // namespace

// A tagged sum into a residual recorded after every count of dispatches up to the short first chunk of an idle device, so that chunk ends at each of the sum's own: no submission carries its senders without closing its batch.
// Senders submitted alone hold their gates until a later close, and memory given back in between holds the receivers behind them (docs/src/backends-vulkan.md, Dropped buffers).
size_t check_first_chunk(const std::vector<std::unique_ptr<backend::VulkanBackend>>& devices) {
    constexpr size_t rows = 766;
    using T = backend::VulkanSumTest;
    if (devices.size() < 2) {
        std::cout << "vulkan-sum: skip a tagged sum at the end of a first chunk, fewer than two devices\n";
        return 0;
    }
    backend::VulkanBackend* d[2] = {devices[0].get(), devices[1].get()};
    auto c = d[0]->join({d[0], d[1]}, rows, 1);
    require(c != nullptr, "no Vulkan collective over devices that share memory");
    if (!T::tag(*c, 3072)) {
        std::cout << "vulkan-sum: skip a tagged sum at the end of a first chunk, a member lacking a receive queue, a clock or uncached memory\n";
        return 0;
    }
    std::string missed;
    size_t checks = 0;
    for (uint32_t before = 0; before < T::kFirstChunk; ++before) {
        const group_sums::Case k = group_sums::make(2, rows, 9950u + before);
        std::vector<backend::BufferPtr> residual, idle;
        const std::vector<float> zeros(rows);
        for (size_t m = 0; m < 2; ++m) {
            const backend::Slice p = c->partial(m);
            residual.push_back(d[m]->alloc(rows * sizeof(float), backend::Memory::device));
            idle.push_back(d[m]->alloc(rows * sizeof(float), backend::Memory::device));
            d[m]->write(*p.buffer, p.offset * sizeof(float), k.partial[m].data(), rows * sizeof(float));
            d[m]->write(*residual[m], 0, k.start.data(), rows * sizeof(float));
            d[m]->write(*idle[m], 0, zeros.data(), rows * sizeof(float));
        }
        for (size_t m = 0; m < 2; ++m) d[m]->sync();
        for (size_t m = 0; m < 2; ++m)
            for (uint32_t i = 0; i < before; ++i) d[m]->add(backend::Slice{residual[m].get(), 0}, backend::CSlice{idle[m].get(), 0}, rows);
        const backend::Ticket last[2] = {T::last(*d[0]), T::last(*d[1])};
        const uint64_t closed = T::closed(*c);
        c->sum_into({backend::Slice{residual[0].get(), 0}, backend::Slice{residual[1].get(), 0}}, rows, 1);
        if ((T::last(*d[0]) != last[0] || T::last(*d[1]) != last[1]) && T::closed(*c) == closed)
            missed += (missed.empty() ? "a tagged sum's senders were submitted without their receivers after dispatches: " : ", ") + std::to_string(before);
        T::close(*d[0]);
        for (size_t m = 0; m < 2; ++m) {
            std::vector<float> got(rows);
            d[m]->read(*residual[m], 0, got.data(), rows * sizeof(float));
            for (size_t j = 0; j < rows; ++j) require(got[j] == k.start[j] + k.partial[0][j] + k.partial[1][j], "a tagged sum at the end of a first chunk is not the oracle's");
        }
        require(!c->gave_up(), "a tagged sum at the end of a first chunk gave up");
        checks += 4;
    }
    require(T::tagged_sums(*c) == T::kFirstChunk, "the tagged route did not take the sums at the end of a first chunk");
    require(missed.empty(), missed.c_str());
    return checks;
}

// With Mesa's submit thread on for every queue a close's receivers may reach the kernel before their senders, so a group of dma-buf rows sums by fences and says why.
size_t check_submit_thread(size_t found) {
    static constexpr const char* kVariable = "MESA_VK_ENABLE_SUBMIT_THREAD";
    std::vector<std::unique_ptr<backend::VulkanBackend>> devices;
#if defined(_WIN32)
    (void)found;
#else
    if (found >= 2 && !std::getenv(kVariable)) {
        // Mesa reads the variable as it creates a device.
        struct Threads {
            Threads() { setenv(kVariable, "1", 1); }
            ~Threads() { unsetenv(kVariable); }
        } threads;
        devices = open_alike(std::make_unique<backend::VulkanBackend>(0));
    }
#endif
    if (devices.size() < 2 || devices[0]->device()->exchange_host || !devices[0]->device()->receive_queue) {
        std::cout << "vulkan-sum: skip the sums under Mesa's submit thread, no two devices with receive queues of their own, or the variable is set already\n";
        return 0;
    }
    struct Notes {
        std::vector<std::string> seen{};
        core::LiveLine line = core::hold_live_line([this](const std::string& note) { seen.push_back(note); });
        ~Notes() { core::hold_live_line(std::move(line)); }
    } notes;
    const std::vector<backend::Backend*> group{devices[0].get(), devices[1].get()};
    const std::unique_ptr<backend::Collective> c = devices[0]->join(group, 4096, 1);
    require(c != nullptr, "no Vulkan collective over devices that share memory");
    const size_t checks = group_sums::check(group, *c, 1, {1, 3, 766, 3072, 4096}, 9700u, [](bool ok, const std::string& what) { require(ok, ("under Mesa's submit thread " + what).c_str()); });
    require(!c->gave_up() && backend::VulkanSumTest::tagged_sums(*c) == 0, "a sum took the tagged route under Mesa's submit thread");
    require(notes.seen.size() == 1 && notes.seen[0].find(kVariable) != std::string::npos, "the sums' way under Mesa's submit thread is not one note that names the variable");
    return checks;
}

// A member without a capability the tagged route needs leaves the group's sums to the fences, and one note names the device and what it lacks, with and without a host exchange (issue 1186).
size_t check_tag_refusal(const std::vector<std::unique_ptr<backend::VulkanBackend>>& devices) {
    if (devices.size() < 2) {
        std::cout << "vulkan-sum: skip the notes of a refused tagged route, fewer than two devices\n";
        return 0;
    }
    backend::VulkanBackend *d0 = devices[0].get(), *d1 = devices[1].get();
    backend::Device& v = *d1->device();
    struct Restore {
        backend::Device& v;
        VkQueue queue = v.receive_queue;
        bool clock = v.device_clock, uncached = v.uncached_memory;
        double period = v.timestamp_ns;
        std::vector<std::string> notes{};
        core::LiveLine line = core::hold_live_line([this](const std::string& note) { notes.push_back(note); });
        void capabilities() {
            v.receive_queue = queue, v.device_clock = clock, v.uncached_memory = uncached, v.timestamp_ns = period;
        }
        ~Restore() {
            capabilities();
            core::hold_live_line(std::move(line));
        }
    } was{v};
    const auto refused = [&](std::initializer_list<const char*> lacks) {
        was.notes.clear();
        const std::unique_ptr<backend::Collective> c = d0->join({d0, d1}, 4096, 1);
        was.capabilities();
        require(c != nullptr, "a member without a tagged route's capability joined no collective");
        c->sum_in_place(4, 1);
        c->wait(0);
        require(backend::VulkanSumTest::tagged_sums(*c) == 0, "a sum took the tagged route without what it needs");
        require(was.notes.size() == 1 && was.notes[0].find(v.caps.device) != std::string::npos, "a refused tagged route is not one note that names the device");
        for (const char* what : lacks) require(was.notes[0].find(what) != std::string::npos, ("the note of a refused tagged route does not name the " + std::string(what) + ": " + was.notes[0]).c_str());
    };
    size_t checks = 4;
    if (!d0->device()->exchange_host) {
        v.receive_queue = VK_NULL_HANDLE;
        refused({"receive queue"});
        ++checks;
    }
    v.device_clock = false;
    refused({"device clock"});
    v.uncached_memory = false;
    refused({"uncached memory"});
    v.timestamp_ns = 0;
    refused({"timestamps"});
    v.device_clock = v.uncached_memory = false;
    refused({"device clock", "uncached memory"});
    return checks;
}

int main() {
    // A lost device aborts, so each check's line is written as it finishes.
    std::cout << std::unitbuf;
    try {
        auto owner = std::make_unique<backend::VulkanBackend>(0);
        const size_t checks = check_sources(*owner);
        std::cout << "vulkan-sum: " << checks << " sums of 1 to " << backend::kMaxTensorWidth << " sources in member order\n";
        if (!backend::VulkanSumTest::device_clock(*owner)) {
            std::cout << "vulkan-sum: no flagged sums, the device's shaders reading no clock\n";
            return 0;
        }
        const size_t flagged = check_flagged(*owner), faults = check_flag_faults(*owner);
        std::cout << "vulkan-sum: " << flagged << " flagged sums of 2 to " << backend::kMaxTensorWidth << " members over 20 epochs, " << faults << " fault checks\n";
        const size_t tagged = check_tagged(*owner), tagged_faults = check_tagged_faults(*owner);
        std::cout << "vulkan-sum: " << tagged << " tagged sums of 2 to " << backend::kMaxTensorWidth << " members over 20 epochs, " << tagged_faults << " fault checks\n";
        const auto devices = open_alike(std::move(owner));
        const size_t routed = check_route(devices);
        std::cout << "vulkan-sum: " << routed << " collective checks over " << devices.size() << " devices\n";
        check_tagged_barriers(devices);
        const size_t shared = check_shared(devices);
        std::cout << "vulkan-sum: " << shared << " checks of two tagged groups sharing a member, ordered and unordered\n";
        const size_t routes = check_routes(devices), thrown = check_tag_throws(devices);
        std::cout << "vulkan-sum: " << routes << " checks of groups sharing members giving their queues back, " << thrown << " of a construction throwing in the tagged route\n";
        const size_t teardown = check_teardown_faults(devices);
        std::cout << "vulkan-sum: " << teardown << " checks of a queue-thread failure and a failed sum beside an open tagged batch\n";
        const size_t freed = check_gap_routes(devices.size());
        std::cout << "vulkan-sum: " << freed << " checks of memory given back between a tagged batch's submissions\n";
        const size_t chunked = check_first_chunk(devices);
        std::cout << "vulkan-sum: " << chunked << " checks of a tagged sum at the end of an idle device's first chunk\n";
        const size_t submit = check_submit_faults(devices.size());
        std::cout << "vulkan-sum: " << submit << " checks of a close's queue calls side by side and failing on one member\n";
        const size_t behind = check_pending_give_up(devices.size());
        std::cout << "vulkan-sum: " << behind << " checks of a batch given up behind a pending one\n";
        const size_t threaded = check_submit_thread(devices.size());
        std::cout << "vulkan-sum: " << threaded << " sums under Mesa's submit thread\n";
        const size_t broken = check_record_throws(devices);
        std::cout << "vulkan-sum: " << broken << " checks of a tagged sum whose recording throws\n";
        const size_t starved = check_out_of_memory(devices);
        std::cout << "vulkan-sum: " << starved << " checks of a tagged sum and its close without host memory\n";
        const size_t refusals = check_tag_refusal(devices);
        std::cout << "vulkan-sum: " << refusals << " checks of the note a refused tagged route leaves\n";
        return 0;
    } catch (const backend::VulkanUnavailable& e) {
        std::cerr << e.what() << '\n';
        return 77;
    } catch (const std::exception& e) {
        std::cerr << "vulkan-sum: " << e.what() << '\n';
        return 1;
    }
}
