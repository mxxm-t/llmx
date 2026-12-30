// rocm-watches: QueueWatches over a model of ROCr's list of watches and of HIP's streams and queue pools, so it needs no runtime and no device.
#include "backends/gpu/fences.hpp"
#include "backends/rocm/rocm_runtime.hpp"

#include <deque>
#include <functional>
#include <iostream>
#include <map>

using namespace backend;

namespace {

struct Signal { std::atomic<int64_t> value; int event; };
struct Watch { Signal* s; int64_t at; bool equal; hsa_amd_signal_handler run; void* arg; };

// The list as ROCr's event thread keeps it: scanned from the front, the last watch moving into the place of one that ends, new ones appended after a scan.
class Runtime {
public:
    static inline Runtime* now = nullptr;
    std::atomic<bool> held{false};    // the thread runs nothing
    std::atomic<size_t> queues{0};
    std::atomic<size_t> waits{0};     // the HIP calls that wait on a stream: synchronises, ends of streams and frees
    static inline thread_local int device = 0;   // HIP's current one
    int refuse = 0;                   // the HIP call from here on that fails, counted from 1
    size_t shared = 0;                // writes of a stream over bytes another's unfinished work writes, or outside the block
    std::function<void()> copying;    // runs as a copy is queued

    // `fills` as HIP 7.14 takes queues, a new one for every stream until a pool has four; before, a stream took one no other stream has first.
    explicit Runtime(bool fills = false) : fills_(fills) {
        now = this;
        fn_.hsa_signal_create = [](hsa_signal_value_t v, uint32_t, const hsa_agent_t*, hsa_signal_t* s) { s->handle = (uint64_t)now->signal(v, 0); return HSA_STATUS_SUCCESS; };
        fn_.hsa_signal_destroy = [](hsa_signal_t) { return HSA_STATUS_SUCCESS; };
        fn_.hsa_signal_store_relaxed = [](hsa_signal_t s, hsa_signal_value_t v) { ((Signal*)s.handle)->value = v; };
        fn_.hsa_amd_signal_async_handler = [](hsa_signal_t s, hsa_signal_condition_t, hsa_signal_value_t v, hsa_amd_signal_handler run, void* arg) {
            now->add({(Signal*)s.handle, v, true, run, arg});
            return HSA_STATUS_SUCCESS;
        };
        hip_.hipGetDevice = [](int* d) { return *d = device, hipSuccess; };
        hip_.hipMalloc = [](void** p, size_t bytes) { return now->call([=] { now->block_.assign(bytes, 0), *p = now->block_.data(); }); };
        hip_.hipFree = [](void*) { return ++now->waits, hipSuccess; };
        hip_.hipStreamCreateWithPriority = [](hipStream_t* s, unsigned, int priority) { return now->call([=] { *s = (hipStream_t)now->create(device, priority); }); };
        hip_.hipStreamDestroy = [](hipStream_t s) { return ++now->waits, now->close(s), hipSuccess; };
        hip_.hipStreamSynchronize = [](hipStream_t s) { return ++now->waits, now->call([=] { now->writes_.erase(s); }); };
        hip_.hipMemsetAsync = [](void* to, int, size_t bytes, hipStream_t s) { return now->call([=] { now->kernel(s), now->write(to, bytes, s); }); };
        hip_.hipMemcpyAsync = [](void* to, const void*, size_t bytes, hipMemcpyKind, hipStream_t s) { return now->call([=] { now->copy(bytes), now->write(to, bytes, s); if (now->copying) now->copying(); }); };
        thread_ = std::thread([this] {
            for (; !end_; std::this_thread::sleep_for(std::chrono::microseconds(20))) scan();
        });
    }
    ~Runtime() { end_ = true, thread_.join(); }

    HsaFn& fn() { return fn_; }
    const HipFn& hip() const { return hip_; }
    // A signal HIP watches until it ends, as each launch of a graph has one.
    Signal* passing() {
        Signal* s = signal(1, 0);
        add({s, 0, true, [](hsa_signal_value_t, void*) { return false; }, nullptr});
        return s;
    }
    void* create(int d, int priority) { return new Stream{{d, priority}, -1}; }
    // A stream's kernel, whose first takes a hardware queue of the stream's device and priority, a new one where HIP makes one; a device's first brings ROCr's own queue too.
    void kernel(void* stream) {
        Stream& s = *(Stream*)stream;
        std::lock_guard<std::mutex> lock(pools_m_);
        if (s.queue >= 0) return;
        if (devices_.insert(s.pool.first).second) queue();
        std::vector<int>& pool = pools_[s.pool];
        size_t q = 0;
        for (size_t i = 0; i < pool.size(); ++i) if (pool[i] < pool[q]) q = i;
        if (pool.size() < 4 && (pool.empty() || pool[q] || fills_)) q = pool.size(), pool.push_back(0), queue();
        ++pool[q], s.queue = (int)q;
    }
    void* stream(int d, int priority) {
        void* s = create(d, priority);
        kernel(s);
        return s;
    }
    // A copy on the current device, whose first past 16 KiB brings the queue of a runtime without a copy engine.
    void copy(size_t bytes) {
        std::lock_guard<std::mutex> lock(pools_m_);
        if (bytes > 16 << 10 && copied_.insert(device).second) queue();
    }
    void close(void* stream) {
        const Stream* s = (Stream*)stream;
        std::lock_guard<std::mutex> lock(pools_m_);
        if (s->queue >= 0) --pools_[s->pool][s->queue];
        delete s;
    }
    // Watches of one event next to each other once the thread took every new one.
    size_t neighbours() {
        const std::vector<int> e = events();
        size_t n = 0;
        for (size_t i = 1; i < e.size(); ++i) n += e[i] == 1 && e[i - 1] == 1;
        return n;
    }
    size_t size() { return events().size(); }
    // Until the thread took every new watch.
    void taken() { for (const size_t from = scans_; scans_ < from + 3;) std::this_thread::sleep_for(std::chrono::microseconds(20)); }

private:
    struct Stream { std::pair<int, int> pool; int queue; };
    template <class F> hipError_t call(F f) {
        if (refuse && !--refuse) return hipErrorOutOfMemory;
        return f(), hipSuccess;
    }
    void write(void* to, size_t bytes, void* stream) {
        const size_t at = (char*)to - block_.data(), end = at + bytes;
        shared += end > block_.size();
        for (const auto& [s, ranges] : writes_)
            for (const auto& [from, until] : ranges) shared += s != stream && at < until && from < end;
        writes_[stream].push_back({at, end});
    }
    // A signal with the event `event`, or one of its own at 0.
    Signal* signal(int64_t v, int event) {
        std::lock_guard<std::mutex> lock(signals_m_);
        signals_.emplace_back();
        signals_.back().value = v, signals_.back().event = event ? event : ++events_;
        return &signals_.back();
    }
    // A hardware queue, whose two watches share the event of every queue's.
    void queue() {
        for (int i = 0; i < 2; ++i) add({signal(0, 1), 0, false, [](hsa_signal_value_t, void*) { return true; }, nullptr});
        ++queues;
    }
    std::vector<int> events() {
        taken();
        std::lock_guard<std::mutex> lock(m_);
        std::vector<int> v;
        for (const Watch& w : list_) v.push_back(w.s->event);
        return v;
    }
    void add(const Watch& w) {
        std::lock_guard<std::mutex> lock(m_);
        fresh_.push_back(w);
    }
    void scan() {
        if (held) return;
        std::lock_guard<std::mutex> lock(m_);
        for (size_t i = 0; i < list_.size(); ++i) {
            const Watch w = list_[i];
            if ((w.s->value == w.at) != w.equal || w.run(w.s->value, w.arg)) continue;
            list_[i--] = list_.back();
            list_.pop_back();
        }
        list_.insert(list_.end(), fresh_.begin(), fresh_.end());
        fresh_.clear();
        ++scans_;
    }
    const bool fills_;
    HsaFn fn_;
    HipFn hip_;
    std::vector<char> block_;
    std::map<void*, std::vector<std::pair<size_t, size_t>>> writes_;   // of streams not waited for
    std::mutex m_, pools_m_, signals_m_;
    std::deque<Signal> signals_;
    std::vector<Watch> list_, fresh_;
    std::set<int> devices_, copied_;
    std::map<std::pair<int, int>, std::vector<int>> pools_;
    std::atomic<size_t> scans_{0};
    std::atomic<bool> end_{false};
    int events_ = 1;
    std::thread thread_;
};

// Launches of which `n` are in flight at once, ending in order.
struct Launches {
    Runtime& r;
    std::deque<Signal*> flying;
    Launches(Runtime& runtime, size_t n) : r(runtime) { while (flying.size() < n) flying.push_back(r.passing()); }
    void turn(size_t times) {
        for (; times-- && !flying.empty(); r.taken()) flying.front()->value = 0, flying.pop_front(), flying.push_back(r.passing());
    }
};

int failures = 0;
void require(bool ok, const std::string& what) {
    std::cout << (ok ? "PASS " : "FAIL ") << what << "\n";
    failures += !ok;
}

void open(Runtime& r, QueueWatches& w, int device, int priority) {
    Runtime::device = device;
    w.open(r.hip(), priority);
}

}

int main() {
    {
        Runtime r;
        (void)r.stream(0, 0);
        require(r.neighbours() > 0, "queues made without places have their watches next to each other");
    }
    for (const bool fills : {false, true}) {
        size_t beside = 0, made = 0, shared = 0;
        for (int round = 0; round < 40; ++round) {
            Runtime r(fills);
            QueueWatches w(&r.fn());
            std::atomic<int> ready{0};
            std::vector<std::thread> threads;
            for (int t = 0; t < 8; ++t) threads.emplace_back([&, t] {
                ++ready;
                while (ready < 8) {}
                open(r, w, t / 2, -(t % 2));
            });
            for (std::thread& t : threads) t.join();
            beside += r.neighbours(), made += r.queues, shared += r.shared;
        }
        require(made == 40 * 4 * (2 * 4 + 2) && beside == 0, "four devices opened at once at two priorities make every queue and leave no queue's watches together (" + std::to_string(made) + " queues made, " + std::to_string(beside) + " pairs of watches together)");
        require(!shared, "the streams that make them write bytes of their own (" + std::to_string(shared) + " writes over another's)");
        // Every stream a backend, a group and HIP make later, with none to 64 launches in flight.
        for (const size_t n : {0, 1, 4, 5, 16, 64}) {
            Runtime r(fills);
            QueueWatches w(&r.fn());
            for (int device = 0; device < 2; ++device) open(r, w, device, 0);
            const size_t before = r.queues;
            (void)r.stream(0, 0), (void)r.stream(1, 0);
            Launches l(r, n);
            l.turn(2 * n);
            for (int i = 0; i < 4; ++i) (void)r.stream(i % 2, 0), Runtime::device = i % 2, r.copy(1 << 20), l.turn(3);
            void* s = r.stream(0, 0);
            r.close(s), (void)r.stream(0, 0);
            l.turn(2 * n);
            require(r.queues == before && r.neighbours() == 0, "streams made with " + std::to_string(n) + " launches in flight bring no queue, and every queue's watches stay apart");
        }
    }
    {
        Runtime r;
        QueueWatches w(&r.fn());
        Launches l(r, 4);
        r.copying = [&] { l.turn(4); };
        open(r, w, 0, 0);
        l.turn(8);
        require(r.neighbours() == 0, "queues made with four signals passing through the list have their watches apart");
        const size_t first = r.size();
        for (int i = 0; i < 200; ++i) open(r, w, 0, 0);
        require(r.size() == first, "200 more opens of a device register nothing");
    }
    // One block, four streams with a kernel each, a copy and four waits.
    for (int step = 1; step <= 14; ++step) {
        Runtime r;
        QueueWatches w(&r.fn());
        r.refuse = step;
        open(r, w, 0, 0);
        const size_t first = r.queues;
        open(r, w, 0, 0);
        const size_t queues = r.queues, size = r.size();
        open(r, w, 0, 0);
        require(!r.refuse && (first < 6) == (step <= 10) && queues == 6 && r.neighbours() == 0 && r.size() == size, "an open whose HIP call " + std::to_string(step) + " fails is made good by the next, and the one after does nothing (" + std::to_string(first) + " queues, then " + std::to_string(queues) + ")");
    }
    {
        Runtime r;
        QueueWatches w(&r.fn());
        r.held = true;
        const auto t0 = std::chrono::steady_clock::now();
        open(r, w, 0, 0);
        const auto t1 = std::chrono::steady_clock::now();
        for (int i = 1; i < 4; ++i) open(r, w, i, 0);
        const auto t2 = std::chrono::steady_clock::now();
        r.held = false;
        const size_t left = r.size();
        open(r, w, 4, 0);
        require(t1 - t0 < std::chrono::seconds(3) && t2 - t1 < std::chrono::milliseconds(500), "a runtime that runs no watch is waited for once");
        require(r.size() == left && r.queues == 6, "and gets no further watch or queue once it runs again");
    }
    // Another backend's trial for a copy stream holds the gate fence while its streams wait, and a call that waits on a stream could then hold the lock the trial needs (issue 3566).
    {
        Runtime r;
        QueueWatches w(&r.fn());
        gate_fence().gate_enter();
        std::thread opener([&] { open(r, w, 0, 0); });
        while (r.queues < 6) std::this_thread::yield();   // the copy's queue is the last one made
        std::this_thread::sleep_for(std::chrono::milliseconds(200));   // for the waits to come where nothing keeps them out
        const size_t early = r.waits;
        gate_fence().gate_leave();
        opener.join();
        require(!early && r.waits == 9, "an open waits on no stream while the gate fence is held, and ends its streams once it is let go (" + std::to_string(early) + " of " + std::to_string(r.waits) + " calls came early)");
    }
    {
        Runtime r;
        r.fn().hsa_amd_signal_async_handler = nullptr;
        QueueWatches w(&r.fn()), none(nullptr);
        open(r, w, 0, 0), open(r, none, 1, 0);
        require(r.size() == 0, "without the runtime or its call nothing is registered or made early");
    }
    std::cout << (failures ? "rocm-watches: FAIL\n" : "rocm-watches: PASS\n");
    return failures ? 1 : 0;
}
