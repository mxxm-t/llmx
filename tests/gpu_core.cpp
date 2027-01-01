// gpu-core: the shared GPU host core (gpu/backend_core.hpp) over a fake Api backed by host memory, with no device (docs/TESTS.md).
#include "backends/devices.hpp"
#include "backends/gpu/backend_core.hpp"
#include "kernel_record.hpp"
#include "model/arch/dflash.hpp"
#include "model/arch/qwen4exp.hpp"
#include "model/arch/registry.hpp"
#include "model/layer_split.hpp"
#include "model/place.hpp"
#include "op_refusals.hpp"
#include "server/api.hpp"
#include "tiny_qwen35.hpp"
#include "twin_checks.hpp"
#if defined(__linux__)
#include "backends/rocm/kfd_holds.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace backend {
namespace {

// A group sum's launch as the fake saw it: the kernel, its blocks, its stream and its packed arguments.
struct GroupLaunch {
    std::string name;
    unsigned blocks = 0;
    int* stream = nullptr;
    std::vector<uint8_t> args;
    unsigned threads = 0, rows = 0;   // its block's threads and its blocks down, a prompt tile's blocks of rows
    unsigned deep = 1;                // its blocks in the third dimension
};

// What the fake has handed out and not yet taken back, each kind counted, and calls a test makes fail.
struct FakeState {
    std::atomic<long> memory{0}, mallocs{0}, host{0}, streams{0}, events{0}, modules{0}, launches{0}, runs{0};
    std::atomic<long> event_queries{0}, event_syncs{0}, not_ready_left{0};
    std::atomic<size_t> refuse_from{SIZE_MAX}, refused{0};   // a device allocation of so many bytes finds no memory, and how many did
    std::atomic<bool> refuse_malloc{false}, refuse_elapsed{false}, refuse_launch{false}, no_binary{false}, no_tile{false};
    std::atomic<const char*> refuse_kernel{nullptr};   // the launches of this kernel are refused
    // Pinned blocks of one ring's slot size placed end to end in one arena, as a driver may place them, and a copy refused if it spans two, as CUDA refuses it.
    bool pinned_end_to_end = false;
    size_t pinned_block = size_t(1) << 20;
    std::vector<uint8_t> arena;
    size_t arena_used = 0;
    std::atomic<long> spanning{0};   // copies refused for spanning two of those blocks
    std::atomic<uint64_t*> waited_word{nullptr};   // the word of the last wait_word, and the value it waited for
    std::atomic<uint64_t> waited_value{0};
    // While non-zero, host_device_pointer maps host memory this many bytes away, as HIP may, and host_words counts word ops given the host address of such memory.
    std::atomic<uintptr_t> mirror{0};
    std::atomic<long> host_words{0};
    bool first_wait_closed = false;
    std::atomic<long> waits_behind{0};   // deferred mode: word waits issued while their stream still held earlier work
    std::atomic<int*> dead{nullptr};   // a stream whose events report a device error, a member whose card is gone
    std::atomic<long> devices{0};   // devices asked for, a backend's first call
    std::optional<DeviceUse> other_use;   // what a device says of other processes on it, nothing until a test plants an answer
    int units = 4;   // the compute units of a device made now
    unsigned wave = 32;   // the lanes of a wave of a device made now
    std::string device = "fake", driver = "fake 1";   // the name and driver of a device made now
    std::atomic<unsigned> host_copy_groups{0};   // the groups of the last llmx_copy_host
    std::atomic<int*> copy_stream{nullptr};   // the stream of the last copy
    std::atomic<long> copies_left{-1};   // copies taken before every later one is refused, none refused below 0
    // A stream's synchronise refused, with a copy engine's signals neither taken nor read, a word store refused, and host memory without a device address.
    std::atomic<bool> refuse_sync{false}, unmapped{false};
    std::atomic<long> refused_syncs{0};
    std::atomic<size_t> device_total{0}, device_bytes{0};   // a device's memory, 1 GiB free whatever is allocated while 0, and the bytes allocated on it
    std::atomic<int*> parked{nullptr};   // deferred mode: a stream whose operations stay in its queue
    std::atomic<int64_t> stopped{-1};     // the ms the driver says it kept the queues stopped, -1 where it does not say
    std::atomic<bool> halted{false};              // deferred mode: no queue runs, as while a driver stops them all
    std::atomic<uint32_t> dead_engines{0}, slow_engines{0};   // deferred mode, by engine id: a copy engine takes copies and ends none, or ends each kSlowCopy after the one before
    static constexpr std::chrono::milliseconds kSlowCopy{3500};
    std::atomic<bool> stop_at_copy{false};   // the next copy an engine takes finds every queue stopped
    std::atomic<int*> stalled{nullptr};   // a stream whose events a query reads as not yet reached
    double now = 0;   // the time in milliseconds an event is recorded at, which a test moves
    std::function<void()> elapsed;   // while set, called once before the next pair of events is read
    std::vector<std::pair<int*, int*>> stream_waits;   // (waiting stream, the waited event's stream), the recording thread's
    bool recording = false, watching = false;
    int sums_met = 0, sums_lost = 0;   // the group-sum launches that still meet their peers, and those after them whose kernel gives up, setting its member's status word
    // While set, each module made now holds this grid guard: the fault word's address and the timeout.
    bool guarded = false;
    bool across = false;   // while set, each module made now says that it takes a dense decode attention's splits in y
    alignas(8) uint64_t guard[2] = {};
    bool q51_stream = false;   // the loaded module offers one Q5_1 stream through sixteen entries
    std::vector<GroupLaunch> groups;   // the group sums launched while recording
    std::vector<GroupLaunch> watched;  // every launch while watching
    std::function<void(const std::string&)> launched;   // while set, told each kernel launched alone, on the launching thread
    std::mutex issued_m;   // held to add to `issued`, as two threads may launch at once; it is read only where no other thread launches
    std::vector<std::string> issued;   // each kernel as the stream would run it, eager or in a run: its name and argument bytes
    bool held = false;       // deferred events are not reached until some thread synchronises on one
    size_t held_at = 0;      // issued's size at that synchronise
    // Group sum parts launched, and runs built while a sum of sum_width parts had some but not all of them on their streams, as a CUDA build that waits for its stream would deadlock there.
    size_t sum_width = 0;
    long sum_parts = 0, built_open = 0;
    std::atomic<int> unregistering{0};   // host_unregister calls that wait for `unregister_holds` to clear
    std::atomic<bool> unregister_holds{false};
    std::atomic<bool> starving{false};   // a thread that issued a copy gets no memory until it is fed (starved)
    std::atomic<long> pinned_calls{0};   // every host_malloc, host_free, host_register and host_unregister call
    std::mutex functions_m;
    std::map<int, std::set<std::string>> functions;   // each device's functions, whose names' storage is their handles
    std::atomic<long> foreign{0};   // copies and copy kernels handed memory the Api neither allocated nor registered (plain host memory)
    std::atomic<long> signal_fills{0};   // fills as long as a group member's signal block
    std::mutex ranges_m;
    std::map<uintptr_t, size_t> ranges;   // the Api's allocations and registrations, by start
    // While `counts`, mem_info gives what device memory leaves of its GiB, a free counted only `late` readings after it; under ranges_m.
    // A buffer under 2 MiB takes and gives back nothing, as one placed beside another in pages both share.
    std::atomic<bool> counts{false};
    size_t used = 0;
    std::map<uintptr_t, size_t> sizes;
    std::vector<std::pair<size_t, long>> uncounted;   // bytes, and the readings that still miss them
    long late = 0;
    // While `packs`, buffers of 4 bytes and of 1 MiB + 4 are placed and counted as HIP does on an MI50: the small ones in pages of 4 KiB of one block of 2 MiB, each large one in a block of its own.
    // Another process then takes (or, below 0, gives back) `neighbour` bytes before each reading.
    bool packs = false;
    size_t page = 0;   // what device_page says
    long long neighbour = 0, drift = 0;
    std::vector<uint8_t> blocks;
    std::map<uintptr_t, size_t> packed;   // the block each such buffer lies in, under ranges_m
    std::atomic<bool> slow_malloc{false};   // the next device allocation takes 200 ms, longer than Graves::kCountedWithin
    std::atomic<bool> peers{false};   // whether the devices reach each other's memory
    std::atomic<long> readings{0};
    std::atomic<int> hold_reading{0};   // 1 holds the next reading at its start, which sets 2 and goes on at 0
    // The execs a launch is taken for. A destroy frees its exec and takes the address off after that, as HIP 7 does, so an exec built in between at the freed address goes off with it.
    std::mutex execs_m;
    std::set<void*> execs;
    void* freed_exec = nullptr;                  // the address a held destroy has freed and not yet taken off, which the next build is given
    std::atomic<bool> hold_destroy{false};       // the next destroy stops between its two steps until this is cleared, 10 s at most
    std::atomic<bool> destroy_held{false};       // whether one is stopped there
    bool keep_destroyed = false;                 // a destroyed exec's memory stays, in `destroyed`, so a second destroy of it is seen
    std::set<void*> destroyed;
    long destroyed_twice = 0;
    int starve_at = 0;                           // this many run launches from now the thread's allocation `starve_nth` fails, or for 0 the next event record is refused
    long starve_nth = 0;
    bool refuse_event = false;
    bool refuse_upload = false;                  // the next build makes its exec and then fails, as a CUDA upload may
    // While set, a stream of one device is refused a word of a pinned block another device made, as an NVIDIA driver from 615 may refuse it (docs/CUDA.md, Stream words); registered memory is taken.
    std::atomic<bool> blocks_bound{false};
    std::map<uintptr_t, std::pair<size_t, int>> pinned;   // host_malloc's blocks by start, their bytes and the device that was current
    std::map<const int*, int> stream_device;
    // Deferred mode: each stream runs its operations in order from a queue, later, on the pump; a word wait not yet met parks its stream.
    std::atomic<bool> deferred{false};
    std::mutex queue_m;
    std::map<int*, std::deque<std::function<bool()>>> queues;   // an operation returns false while it cannot run yet
    // While set, the device's word stores are kept back, the stream moving on past them, until release_words applies them in order.
    std::atomic<bool> hold_words{false};
    std::atomic<long> kernel_words{0};   // write_word's stores
    std::atomic<bool> engines{true};   // a device made now has a copy engine for land(), as HSA gives one on Linux
    std::atomic<long> signals{0}, engine_copies{0}, engines_held{0};
    std::atomic<bool> late_signals{false};   // while set, a deferred engine keeps back the last count of each signal, as a device's word may be seen before the count of the copy that brought it
    std::atomic<long> signal_reads{0};   // the looks at a signal's count
    std::atomic<long> frees_at{0};       // the look, by that count, that lets the parked stream go on
    std::atomic<long> marked_reads{0};   // those of the threads that set marked_thread
    std::atomic<long> ended_reads{0};    // those at a signal already destroyed
    std::atomic<bool> slow_release{false};   // giving a copy engine back takes 20 ms, long enough for another thread to come to a lock held meanwhile
    std::atomic<bool> fail_copy{false};   // the next engine copy fails after it was taken, which leaves its signal below 0 for good, as HSA reports it
    std::atomic<bool> held_up{false};              // no stream of the greatest priority runs beside a waiting one
    std::atomic<bool> refuse_high{false};          // the runtime refuses such a stream with an error
    std::atomic<size_t> high_waits{0};                      // the waiting streams the last stream of the greatest priority was chosen clear of
    std::atomic<int*> high_apart{nullptr}, high{nullptr};   // the ring's stream it was to run beside, and itself
    // While `gated`, the calls that may wait on a stream (a free, a stream's end or its synchronise) are counted, since a group's flush holds both fences then.
    std::atomic<bool> gated{false};
    std::atomic<long> past_gate{0};
    std::function<void()> destroying;   // runs once, at the next stream's end
    std::function<void()> choosing;     // runs once, as a stream of the greatest priority is asked for next
    std::atomic<bool> refuse_copy_kernel{false};   // the launches of a ring without an engine refused
    std::atomic<long> kernel_copies{0};   // the copies such a ring launched
    std::atomic<bool> fail_rows{false};   // the next copy of runs fails after it was taken
    std::atomic<int> rows_left{-1};       // the copies of runs taken before one is refused, -1 for all
    int rows_queue = 0;                   // the queue of the engine they run on
    std::atomic<bool> refuse_engine{false}, shared_engine{false};   // every engine copy refused, and engines another backend holds too
    std::vector<std::unique_ptr<int>> waiting_queues;             // of each engine copy that waits for signals, under ranges_m
    std::map<uint64_t, std::unique_ptr<int>> engine_queues;   // each device's copy engine as a stream's queue, by its agent, under ranges_m
    std::vector<std::pair<uint64_t*, uint64_t>> held_words;
};
FakeState fake;
thread_local int current_device = 0;   // the calling thread's, as set_device left it
thread_local long failing = 0;         // the thread's allocation this many from now fails, 0 for none
thread_local bool marked_thread = false;   // the thread's looks at a signal's count are told apart (marked_reads)
thread_local bool starved = false;     // no memory for this thread (operator new), which a starving fake sets from a copy's issue to its word's

void add_range(const void* p, size_t bytes) {
    std::lock_guard<std::mutex> lock(fake.ranges_m);
    fake.ranges[(uintptr_t)p] = bytes ? bytes : 1;
}
size_t drop_range(const void* p) {
    std::lock_guard<std::mutex> lock(fake.ranges_m);
    const auto it = fake.ranges.find((uintptr_t)p);
    if (it == fake.ranges.end()) return 0;
    const size_t bytes = it->second;
    fake.ranges.erase(it);
    return bytes;
}
// What a device allocation takes of the fake's memory, in the units a backend assumes where its readings tell none.
size_t device_units(size_t bytes) { return AllocationUnits().rounded(bytes); }
// Whether [p, p + bytes) lies in one of the Api's allocations or registrations.
bool api_memory(const void* p, size_t bytes) {
    std::lock_guard<std::mutex> lock(fake.ranges_m);
    auto it = fake.ranges.upper_bound((uintptr_t)p);
    if (it == fake.ranges.begin()) return false;
    --it;
    return (uintptr_t)p + bytes <= it->first + it->second;
}

// Whether a stream takes a wait or a write of `word` (blocks_bound).
bool takes_word(const int* stream, const void* word) {
    if (!fake.blocks_bound) return true;
    std::lock_guard<std::mutex> lock(fake.ranges_m);
    auto it = fake.pinned.upper_bound((uintptr_t)word);
    if (it == fake.pinned.begin()) return true;
    --it;
    return (uintptr_t)word >= it->first + it->second.first || it->second.second == fake.stream_device[stream];
}

// The host address a word op reaches: a mirrored device address maps back, and the host address of mirrored memory, which no device sees, is counted.
void* word_host(void* word) {
    const uintptr_t m = fake.mirror.load();
    if (!m) return word;
    std::lock_guard<std::mutex> lock(fake.ranges_m);
    const auto pinned = [](uintptr_t p) {
        auto it = fake.pinned.upper_bound(p);
        if (it == fake.pinned.begin()) return false;
        --it;
        return p < it->first + it->second.first;
    };
    if (pinned((uintptr_t)word - m)) return (uint8_t*)word - m;
    if (pinned((uintptr_t)word)) ++fake.host_words;
    return word;
}

// Runs each deferred stream's front operations while they can run; returns whether any ran.
bool pump() {
    std::lock_guard<std::mutex> lock(fake.queue_m);
    if (fake.halted) return false;
    bool any = false;
    for (bool ran = true; ran;) {
        ran = false;
        for (auto& [s, q] : fake.queues)
            while (!q.empty() && s != fake.parked && q.front()()) {
                q.pop_front();
                ran = any = true;
            }
    }
    return any;
}
void enqueue(int* s, std::function<bool()> op) {
    {
        std::lock_guard<std::mutex> lock(fake.queue_m);
        fake.queues[s].push_back(std::move(op));
    }
    pump();
}
bool queue_empty(int* s) {
    std::lock_guard<std::mutex> lock(fake.queue_m);
    auto it = fake.queues.find(s);
    return it == fake.queues.end() || it->second.empty();
}
// Applies the word stores kept back, in order, and stops keeping them.
void release_words() {
    std::lock_guard<std::mutex> lock(fake.queue_m);
    for (auto& [w, v] : fake.held_words) reinterpret_cast<std::atomic<uint64_t>*>(w)->store(v, std::memory_order_release);
    fake.held_words.clear();
    fake.hold_words = false;
}
// Stops keeping word stores back, those already kept staying kept until release_words.
void stop_holding_words() {
    std::lock_guard<std::mutex> lock(fake.queue_m);
    fake.hold_words = false;
}
size_t held_word_count() {
    std::lock_guard<std::mutex> lock(fake.queue_m);
    return fake.held_words.size();
}
// Loops on the pump until `ready` holds, as a host thread blocked on the device; false after 10 s.
template <typename Ready>
bool pump_until(Ready ready) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!ready()) {
        if (!pump()) std::this_thread::yield();
        if (std::chrono::steady_clock::now() > end) return false;
    }
    return true;
}

struct FakeDevice {
    int index = 0;
    std::string arch = "fake9";
    DeviceCaps caps;
    std::string pci_bus = "0000:00:00.0", pci_root;
    size_t lanes_resident = 1024;
    DeviceProfile profile;
};

struct FakeEvent {
    const int device = current_device;   // the one it was made on
    std::atomic<bool> recorded{false};
    std::atomic<int*> stream{nullptr};
    std::atomic<uint64_t> recordings{0}, reached{0};   // deferred mode: records made and the last one its stream ran
    double at = 0;   // the fake's time when it was recorded
    bool done() const { return reached.load() >= recordings.load(); }
};

std::string issued(const char* name, const void* args, size_t size) {
    return std::string(name) + "|" + std::string((const char*)args, size);
}

constexpr size_t kBlock = size_t(2) << 20;
// Gives back a place `packs` gave; false for other memory.
bool packed_drop(const void* p) {
    std::lock_guard<std::mutex> lock(fake.ranges_m);
    return fake.packed.erase((uintptr_t)p) != 0;
}
// A place as `packs` gives one, null for a buffer of another size.
void* packed_place(size_t bytes) {
    if (!fake.packs || (bytes != 4 && bytes != AllocationUnits::kLargeFrom + 4)) return nullptr;
    std::lock_guard<std::mutex> lock(fake.ranges_m);
    if (fake.blocks.empty()) fake.blocks.resize(6 * kBlock);
    const uintptr_t base = ((uintptr_t)fake.blocks.data() + kBlock - 1) / kBlock * kBlock;
    for (size_t i = bytes == 4 ? 0 : 1; i < (bytes == 4 ? size_t(512) : size_t(5)); ++i)
        if (const uintptr_t p = base + i * (bytes == 4 ? size_t(4096) : kBlock); fake.packed.emplace(p, bytes == 4 ? 0 : i).second) return (void*)p;
    return nullptr;
}
size_t packed_bytes() {
    std::set<size_t> held;
    std::lock_guard<std::mutex> lock(fake.ranges_m);
    for (const auto& [p, block] : fake.packed) held.insert(block);
    return held.size() * kBlock;
}
struct FakeApi {
    using Error = int;
    using Stream = int*;
    using Event = FakeEvent*;
    using Module = int*;
    using Function = const char*;
    using CopyKind = int;
    using Device = FakeDevice;
    // While the fake `counts`, 0.5 ms pass with each reading of its memory and none beside them, so a wait's end is a number of readings on a host of any speed.
    // It starts an hour ahead, so a wait on a condition until such a time ends by the condition.
    struct Clock {
        using time_point = std::chrono::steady_clock::time_point;
        static time_point now() {
            static const time_point start = std::chrono::steady_clock::now() + std::chrono::hours(1);
            return fake.counts ? start + std::chrono::microseconds(500) * fake.readings.load() : std::chrono::steady_clock::now();
        }
    };
    static constexpr Error kSuccess = 0, kFailed = 6, kNotReady = 1, kPeerAlreadyEnabled = 2, kNoBinary = 4, kOutOfMemory = 5;
    static bool no_binary(Error e) { return e == kNoBinary; }
    static constexpr int kRefused = 3, kOtherDevice = 7;
    static constexpr CopyKind kToHost = 0, kToDevice = 0, kAnyCopy = 0;
    static constexpr const char* name = "fake";
    static constexpr bool copy_sums = false, registered_coherent = true, lands = true;
    static inline bool copies_held = false;   // set by the check that plays the runtime of a gfx906 device under Linux
    static constexpr size_t kKernelCopy = 16 << 10;
    static bool holds_copies(const Device&) { return copies_held; }
    static inline bool early_copies = false;   // set by the check that plays HIP on Windows, whose copies pass a wait
    static uint32_t link_rate(const Device&) { return 24000; }
    static constexpr bool shared_block_cap = false, frames_in_place = true;
    // A range locked for every device at the host's own address, as HSA gives it.
    static bool lock_host(void*, size_t) { return true; }
    static void unlock_host(void*) {}
    static constexpr bool dot4_everywhere = false;
    static constexpr bool partial_expert_caches = true;
    static constexpr bool batched_events = false;
    static inline bool counts_others = true;   // cleared by the check that plays HIP on Windows, whose free memory leaves other processes out
    static inline bool early_stamps = false;   // set by the check that plays HIP on Windows
    static inline bool crossing_words = true;   // cleared by the check that plays HIP's Windows handoff
    static inline bool build_runs_first = false;   // set by the check that plays CUDA's group flush
    static constexpr bool seen_args = false;
    static inline const std::string prefix = "fake: ";
    static constexpr const char* arch_option = "FAKE_ARCHS";
    static constexpr const unsigned char f32_image[1] = {1}, int16_image[1] = {2}, tile_image[1] = {3};
    static constexpr const unsigned char* f32_module = f32_image;
    static constexpr const unsigned char* int16_module = int16_image;
    static inline bool address_only = false;
    static inline bool unread = false;   // allocations and fills leave the memory as it is, for calls whose values no check reads
    static inline const unsigned char* int16_dot_module = nullptr;
    static constexpr const unsigned char* wave64_module = nullptr;
    static constexpr const unsigned char* route_module = nullptr;
    static constexpr const unsigned char* step_pair_module = nullptr;
    static constexpr const unsigned char* columns_module = int16_image;
    // A set with the tile's code object alone, so a test can refuse it, and the set's own while a test names one.
    struct KernelSet : NoKernelSet {
        static constexpr const unsigned char* tile_module = tile_image;
        static inline const unsigned char* set_module = nullptr;
        // A prompt tile's call as its launch's arguments hold it: each projection's outputs and first block, and the rows.
        template <class B>
        static auto tile_call(const std::vector<uint8_t>& args) {
            typename B::TileCall c{};
            if (args.size() >= sizeof(c)) std::memcpy(&c, args.data(), sizeof(c));
            return c;
        }
    };

    static Device device(int index) {
        ++fake.devices;
        FakeDevice d;
        d.index = index;
        d.pci_bus = "0000:0" + std::to_string(index) + ":00.0";
        d.caps.subgroup_size = fake.wave;
        d.caps.integer_dot = int16_dot_module != nullptr;
        d.caps.compute_units = fake.units;
        d.caps.shared_bytes = 48 << 10;
        d.caps.device = fake.device;
        d.caps.driver = fake.driver;
        return d;
    }
    static void check(Error e, const char* what) {
        if (e != kSuccess) throw std::runtime_error(prefix + what + " failed with " + error_name(e));
    }
    static const char* error_name(Error e) { return e == kRefused ? "REFUSED" : e == kNotReady ? "NOT_READY" : e == kOtherDevice ? "OTHER_DEVICE" : "ERROR"; }
    static Error set_device(int index) {
        current_device = index;
        return kSuccess;
    }
    // Zeroes memory; Linux takes a large block's whole pages back and gives zero pages at their next use, so a buffer no check fills takes neither memory nor time.
    static void clear(void* dst, size_t bytes) {
#if defined(__linux__)
        const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE), at = (uintptr_t)dst, from = (at + page - 1) / page * page, to = (at + bytes) / page * page;
        if (bytes >= kPaged && madvise((void*)from, to - from, MADV_DONTNEED) == 0) {
            std::memset(dst, 0, from - at);
            std::memset((void*)to, 0, at + bytes - to);
            return;
        }
#endif
        std::memset(dst, 0, bytes);
    }
    // calloc's memory, without the pass over a large block that calloc makes once its size has been freed before.
    static void* zeroed(size_t bytes) {
#if defined(__linux__)
        if (bytes >= kPaged) {
            void* const p = std::malloc(bytes);
            if (p) clear(p, bytes);
            return p;
        }
#endif
        return std::calloc(1, bytes);
    }
    // New memory as a driver hands it out again, not zero: ones in every byte of a small block and in the first and last 4 KiB of a large one, so a clear left out or cut short is seen.
    static void* used(size_t bytes) {
        auto* const p = static_cast<uint8_t*>(zeroed(bytes));
        const size_t end = bytes < kPaged ? bytes : 4096;
        if (p) std::memset(p, 1, end), std::memset(p + bytes - end, 1, end);
        return p;
    }
    static constexpr size_t kPaged = size_t(1) << 20;   // a large block, whose pages clear() gives back
    static Error malloc(void** p, size_t bytes) {
        if (fake.refuse_malloc) return kRefused;
        if (bytes >= fake.refuse_from) return ++fake.refused, kOutOfMemory;
        // The large, shape-only stack in the pack selection check never runs a payload.
        if (address_only) bytes = 4;
        if (fake.slow_malloc.exchange(false)) std::this_thread::sleep_for(std::chrono::milliseconds(200));
        if (fake.counts) {
            std::lock_guard<std::mutex> lock(fake.ranges_m);
            if (fake.used + bytes > size_t(1) << 30) return kOutOfMemory;
        }
        *p = packed_place(bytes);
        if (!*p) *p = unread ? std::malloc(bytes ? bytes : 1) : used(bytes ? bytes : 1);
        add_range(*p, bytes);
        fake.device_bytes += device_units(bytes ? bytes : 1);
        if (fake.counts) {
            std::lock_guard<std::mutex> lock(fake.ranges_m);
            fake.used += fake.sizes[(uintptr_t)*p] = bytes >= size_t(2) << 20 ? bytes : 0;
        }
        ++fake.memory;
        ++fake.mallocs;
        return kSuccess;
    }
    static Error malloc_uncached(void** p, size_t bytes) { return malloc(p, bytes); }
    static unsigned* flush_word(const Device&) { return nullptr; }
    static size_t device_page() { return fake.page; }
    static void may_wait() { fake.past_gate += fake.gated.load(); }
    static Error free(void* p) {
        may_wait();
        fake.device_bytes -= device_units(drop_range(p));
        if (fake.counts) {
            std::lock_guard<std::mutex> lock(fake.ranges_m);
            if (const auto at = fake.sizes.find((uintptr_t)p); at != fake.sizes.end()) fake.uncounted.push_back({at->second, fake.late}), fake.sizes.erase(at);
        }
        if (!packed_drop(p)) std::free(p);
        --fake.memory;
        return kSuccess;
    }
    static constexpr size_t kPinnedBlock = size_t(1) << 20;   // the argument ring's slot (kArgBytes)
    static bool in_arena(const void* p) {
        return !fake.arena.empty() && (const uint8_t*)p >= fake.arena.data() && (const uint8_t*)p < fake.arena.data() + fake.arena.size();
    }
    static Error host_malloc(void** p, size_t bytes, bool) {
        if (fake.pinned_end_to_end && bytes == fake.pinned_block && fake.arena_used + bytes <= fake.arena.size()) {
            *p = fake.arena.data() + fake.arena_used;
            fake.arena_used += bytes;
            ++fake.host;
            ++fake.pinned_calls;
            return kSuccess;
        }
        *p = used(bytes ? bytes : 1);
        add_range(*p, bytes);
        {
            std::lock_guard<std::mutex> lock(fake.ranges_m);
            fake.pinned[(uintptr_t)*p] = {bytes, current_device};
        }
        ++fake.host;
        ++fake.pinned_calls;
        return kSuccess;
    }
    static Error host_free(void* p) {
        may_wait();
        ++fake.pinned_calls;
        if (!in_arena(p)) {
            drop_range(p);
            {
                std::lock_guard<std::mutex> lock(fake.ranges_m);
                fake.pinned.erase((uintptr_t)p);
            }
            std::free(p);
        }
        --fake.host;
        return kSuccess;
    }
    static Error host_device_pointer(void** device, void* host) {
        *device = (uint8_t*)host + fake.mirror.load();
        return fake.unmapped ? kRefused : kSuccess;
    }
    static Error host_register(void* p, size_t bytes) {
        ++fake.pinned_calls;
        add_range(p, bytes);
        return kSuccess;
    }
    static Error host_unregister(void* p) {
        ++fake.pinned_calls;
        ++fake.unregistering;
        while (fake.unregister_holds) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        --fake.unregistering;
        drop_range(p);
        return kSuccess;
    }
    static bool reachable(const void* dst, const void* src, size_t bytes) {
        const bool ok = !bytes || ((in_arena(src) || api_memory(src, bytes)) && (in_arena(dst) || api_memory(dst, bytes)));
        if (!ok) ++fake.foreign;
        return ok;
    }
    static Error mem_info(size_t* free, size_t* total) {
        const size_t sized = fake.device_total, live = fake.device_bytes;
        *free = !sized ? size_t(1) << 30 : sized > live ? sized - live : 0;
        *total = sized ? sized : size_t(2) << 30;
        ++fake.readings;
        if (fake.packs) *free = size_t((long long)(*free - packed_bytes()) - (fake.drift += fake.neighbour));
        if (int asked = 1; fake.hold_reading.compare_exchange_strong(asked, 2))
            while (fake.hold_reading) std::this_thread::yield();
        if (!fake.counts) return kSuccess;
        std::lock_guard<std::mutex> lock(fake.ranges_m);
        for (auto at = fake.uncounted.begin(); at != fake.uncounted.end();)
            if (at->second-- <= 0) fake.used -= at->first, at = fake.uncounted.erase(at);
            else ++at;
        *free -= fake.used;
        return kSuccess;
    }
    // The fake's own calls find memory; where the fake starves, their caller finds none from there on.
    struct Fed {
        const bool look, was = starved;   // a look at a signal leaves the caller as it was
        explicit Fed(bool look = false) : look(look) { starved = false; }
        ~Fed() { starved = look ? was : fake.starving.load(); }
    };
    // The fake's stream runs every call at once, so a copy is done when it returns, except in deferred mode, where the stream's queue runs it later.
    static Error copy_async(void* dst, const void* src, size_t bytes, CopyKind, Stream s) {
        const Fed fed;
        fake.copy_stream = s;
        if (fake.copies_left >= 0 && fake.copies_left-- == 0) return fake.copies_left = 0, kRefused;
        if (bytes && in_arena(src) && ((const uint8_t*)src - fake.arena.data()) / fake.pinned_block != ((const uint8_t*)src + bytes - 1 - fake.arena.data()) / fake.pinned_block) {
            ++fake.spanning;
            return kRefused;
        }
        if (fake.deferred) {
            reachable(dst, src, bytes);
            if (early_copies) std::memmove(dst, src, bytes);
            else enqueue(s, [=] { std::memmove(dst, src, bytes); return true; });
            return kSuccess;
        }
        std::memmove(dst, src, bytes);
        return kSuccess;
    }
    static CopyEngine copy_engine(const Device& d, bool to_host, uint32_t, bool) {
        if (!fake.engines) return {uint64_t(d.index) + 1, 1, 0, to_host, false};
        ++fake.engines_held;
        return {uint64_t(d.index) + 1, 1, to_host ? 1u : 2u, to_host, fake.shared_engine};
    }
    static void engine_release(const CopyEngine& e) {
        if (fake.slow_release) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        fake.engines_held -= e.id != 0;
    }
    // The engine's copies run in order on its queue, each taking 1 from its signal once done.
    // One that waits for signals is handed to the engine by the runtime's host side, so what is issued behind it, another such copy too, may come first: it has a queue of its own, behind the copies the engine had.
    static Error engine_copy(const CopyEngine& e, void* dst, const void* src, size_t bytes, uint64_t signal, const uint64_t* after = nullptr, size_t n = 0) {
        const Fed fed;
        int* q = nullptr;
        {
            std::lock_guard<std::mutex> lock(fake.ranges_m);
            auto& owned = fake.engine_queues[e.device * 4 + e.id];
            if (!owned) owned = std::make_unique<int>(0);
            q = owned.get();
        }
        if (fake.refuse_engine) return kRefused;
        if (n && fake.deferred) {
            auto before = std::make_shared<std::atomic<bool>>(false);
            enqueue(q, [before] { return before->store(true), true; });
            {
                std::lock_guard<std::mutex> lock(fake.ranges_m);
                q = fake.waiting_queues.emplace_back(std::make_unique<int>(0)).get();
            }
            enqueue(q, [before] { return before->load(); });
        }
        for (size_t i = 0; i < n; ++i) enqueue(q, [g = reinterpret_cast<const std::atomic<int64_t>*>(after[i])] { return !g->load(); });
        if (fake.fail_copy.exchange(false)) {
            // A failed copy moves nothing.
            auto* const g = reinterpret_cast<std::atomic<int64_t>*>(signal);
            if (fake.deferred) enqueue(q, [g] { return g->store(-1), true; });
            else g->store(-1);
            return kSuccess;
        }
        if (bytes == sizeof(uint64_t)) dst = word_host(dst);   // a call's word, at the address the device sees
        const Error r = copy_async(dst, src, bytes, 0, q);
        if (r != kSuccess) return r;
        ++fake.engine_copies;
        if (fake.stop_at_copy.exchange(false)) fake.halted = true;
        starved = false;   // copy_async's own Fed starved this thread; the fake's queue still takes memory
        auto* const g = reinterpret_cast<std::atomic<int64_t>*>(signal);
        if (fake.deferred) enqueue(q, [g, id = e.id, at_front = std::chrono::steady_clock::time_point()]() mutable {
            if (fake.refuse_sync || (fake.dead_engines & id) || (fake.late_signals && g->load() == 1)) return false;
            if (fake.slow_engines & id) {
                const auto now = std::chrono::steady_clock::now();
                if (at_front == std::chrono::steady_clock::time_point()) at_front = now;
                if (now - at_front < fake.kSlowCopy) return false;
            }
            return g->fetch_sub(1), true;
        });
        else g->fetch_sub(1);
        return kSuccess;
    }
    // The runs go on an engine of the runtime's choice, a queue of their own here.
    static Error engine_copy_rows(const CopyEngine&, void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t run, size_t rows, uint64_t signal) {
        const Fed fed;
        if (dst_pitch % 4 || src_pitch % 4 || (uintptr_t)dst % 4 + run > dst_pitch || (uintptr_t)src % 4 + run > src_pitch) return kRefused;
        if (fake.rows_left == 0) return kRefused;
        if (fake.rows_left > 0) --fake.rows_left;
        starved = false;
        auto* const g = reinterpret_cast<std::atomic<int64_t>*>(signal);
        const bool fails = fake.fail_rows.exchange(false);
        const auto copy = [=] {
            if (fails) return g->store(-1), true;
            for (size_t r = 0; r < rows; ++r) std::memcpy((uint8_t*)dst + r * dst_pitch, (const uint8_t*)src + r * src_pitch, run);
            return g->fetch_sub(1), true;
        };
        if (fake.deferred) enqueue(&fake.rows_queue, copy);
        else copy();
        return kSuccess;
    }
    static void signal_take(uint64_t s, int64_t n) { reinterpret_cast<std::atomic<int64_t>*>(s)->fetch_sub(n); }
    static Error signal_create(uint64_t* s) {
        *s = (uint64_t)new std::atomic<int64_t>(0);
        ++fake.signals;
        return kSuccess;
    }
    static int64_t* signal_word(uint64_t s) { return reinterpret_cast<int64_t*>(s); }
    // A destroyed signal keeps its memory and a count no signal has, so that a later look at it is seen (ended_reads).
    static constexpr int64_t kEnded = INT64_MIN;
    static void signal_destroy(uint64_t s) {
        static std::mutex m;
        static std::vector<std::unique_ptr<std::atomic<int64_t>>> ended;
        auto* const g = reinterpret_cast<std::atomic<int64_t>*>(s);
        g->store(kEnded);
        const std::lock_guard<std::mutex> lock(m);
        ended.emplace_back(g);
        --fake.signals;
    }
    static void signal_set(uint64_t s, int64_t v) { reinterpret_cast<std::atomic<int64_t>*>(s)->store(v, std::memory_order_relaxed); }
    // A host that reads a signal gives the device's queues a turn, as a device runs beside it.
    static int64_t signal_value(uint64_t s) {
        const Fed fed(true);
        if (fake.refuse_sync) ++fake.refused_syncs;
        else if (fake.deferred) pump();
        if (++fake.signal_reads == fake.frees_at) fake.parked = nullptr;
        if (marked_thread) ++fake.marked_reads;
        const int64_t v = reinterpret_cast<std::atomic<int64_t>*>(s)->load(std::memory_order_acquire);
        return v == kEnded ? ++fake.ended_reads, 0 : v;
    }
    static Error zero_async(void* dst, size_t bytes, Stream s) {
        if (unread) return kSuccess;
        if (!api_memory(dst, bytes)) return ++fake.foreign, kSuccess;
        fake.signal_fills += bytes == kGroupSignalBytes;
        if (fake.deferred) {
            enqueue(s, [=] { clear(dst, bytes); return true; });
            return kSuccess;
        }
        clear(dst, bytes);
        return kSuccess;
    }
    static Error stream_create(Stream* s) {
        *s = new int(0);
        {
            std::lock_guard<std::mutex> lock(fake.ranges_m);
            fake.stream_device[*s] = current_device;
        }
        ++fake.streams;
        return kSuccess;
    }
    static Error stream_create_high(Stream* s, const std::vector<Stream>& waits, Stream apart) {
        if (fake.choosing) std::exchange(fake.choosing, nullptr)();
        if (fake.held_up || std::count(waits.begin(), waits.end(), nullptr)) return kNotReady;
        if (fake.refuse_high) return kRefused;
        const Error e = stream_create(s);
        fake.high_waits = waits.size(), fake.high_apart = apart, fake.high = *s;
        return e;
    }
    static Error stream_destroy(Stream s) {
        may_wait();
        if (fake.destroying) std::exchange(fake.destroying, nullptr)();
        {
            std::lock_guard<std::mutex> lock(fake.ranges_m);
            fake.stream_device.erase(s);
        }
        delete s;
        --fake.streams;
        return kSuccess;
    }
    static void before_host_poll(Stream) {}   // Launches need no further call to progress.
    static Error stream_sync(Stream s) {
        may_wait();
        const Fed fed;
        if (fake.refuse_sync) return ++fake.refused_syncs, kRefused;
        if (fake.deferred && !pump_until([&] { return queue_empty(s); })) return kRefused;
        return kSuccess;
    }
    static Error stream_wait_event(Stream s, Event e) {
        fake.stream_waits.push_back({s, e->stream.load()});
        if (fake.deferred) {
            const uint64_t r = e->recordings.load();
            enqueue(s, [=] { return e->reached.load() >= r; });
        }
        return kSuccess;
    }
    static Error wait_word(Stream s, void* word, uint64_t value) {
        word = word_host(word);
        if (!takes_word(s, word)) return kRefused;
        if (fake.deferred) {
            if (!queue_empty(s)) ++fake.waits_behind;
            // CUDA's comparison, which wraps: the word less the value, read as signed, is not negative.
            enqueue(s, [=] { return int64_t(reinterpret_cast<std::atomic<uint64_t>*>(word)->load(std::memory_order_acquire) - value) >= 0; });
            return kSuccess;
        }
        if (!fake.waited_word.load()) fake.first_wait_closed = *(uint64_t*)word < value;
        fake.waited_word = (uint64_t*)word;
        fake.waited_value = value;
        return kSuccess;
    }
    static Error write_word(Stream s, void* word, uint64_t value) {
        const Fed fed;
        ++fake.kernel_words;
        word = word_host(word);
        if (!takes_word(s, word)) return kRefused;
        if (fake.deferred) {
            // Runs under the queue lock, which release_words takes too.
            enqueue(s, [=] {
                if (fake.hold_words) fake.held_words.push_back({(uint64_t*)word, value});
                else reinterpret_cast<std::atomic<uint64_t>*>(word)->store(value, std::memory_order_release);
                return true;
            });
            return kSuccess;
        }
        *(uint64_t*)word = value;
        return kSuccess;
    }
    static Error event_create(Event* e, bool) {
        *e = new FakeEvent;
        ++fake.events;
        return kSuccess;
    }
    static Error event_destroy(Event e) {
        delete e;
        --fake.events;
        return kSuccess;
    }
    static Error event_record(Event e, Stream s) {
        if (fake.refuse_event) {
            fake.refuse_event = false;
            return kRefused;
        }
        {
            // As HIP and CUDA refuse an event on a stream of a device it was not made on.
            std::lock_guard<std::mutex> lock(fake.ranges_m);
            if (e->device != fake.stream_device[s]) return kOtherDevice;
        }
        e->recorded = true;
        e->stream = s;
        e->at = fake.now;
        if (fake.deferred) {
            const uint64_t r = ++e->recordings;
            enqueue(s, [=] {
                if (fake.held) return false;
                if (e->reached.load() < r) e->reached = r;
                return true;
            });
        } else {
            e->reached = e->recordings.load();
        }
        return kSuccess;
    }
    static Error event_query(Event e) {
        ++fake.event_queries;
        if (e->stream && e->stream == fake.dead) return kRefused;
        if (e->stream && e->stream == fake.stalled) return kNotReady;
        for (long n = fake.not_ready_left.load(); n > 0; ) {
            if (fake.not_ready_left.compare_exchange_weak(n, n - 1)) return kNotReady;
        }
        if (fake.deferred) pump();
        return e->done() ? kSuccess : kNotReady;
    }
    static Error event_sync(Event e) {
        ++fake.event_syncs;
        if (e->stream && e->stream == fake.dead) return kRefused;
        if (fake.held) fake.held_at = fake.issued.size(), fake.held = false;
        if (fake.deferred && !pump_until([&] { return e->done(); })) return kRefused;
        return kSuccess;
    }
    static Error event_elapsed(float* ms, Event from, Event to) {
        if (fake.elapsed) std::exchange(fake.elapsed, nullptr)();
        *ms = float(to->at - from->at);
        return fake.refuse_elapsed ? kRefused : kSuccess;
    }
    static Error module_load(Module* m, const void* image) {
        if (!image) return kRefused;
        if (fake.no_binary || (fake.no_tile && image == tile_image)) return kNoBinary;
        *m = new int(current_device);
        ++fake.modules;
        return kSuccess;
    }
    static Error module_unload(Module m) {
        delete m;
        --fake.modules;
        return kSuccess;
    }
    static inline const char* missing = nullptr;
    // Set by the check that plays one kind of module whole: whether it lacks a kernel, in place of the rules below, and the kernels its last backend found.
    static inline bool (*lacks)(const std::string&) = nullptr;
    static inline std::set<std::string> found;
    // Its modules lack the K-quants' tall tensor-core tiles, as HIP's do (GPU_IMMA8 in kernels/port.h).
    // A function is its name's copy for its module's device, and as under HIP only a thread whose current device is that one may launch it or build a run of it.
    static Error module_function(Function* f, Module m, const char* name) {
        if (missing && !std::strcmp(missing, name)) return kNoBinary;
        if (!fake.q51_stream && !std::strcmp(name, "llmx_q5_1_routed_stream16")) return kRefused;
        if (lacks ? lacks(name) : std::strstr(name, "_k_tile8_tall") || std::strstr(name, "_k_tile8_square")) return kRefused;
        if (lacks) found.insert(name);
        std::lock_guard<std::mutex> lock(fake.functions_m);
        *f = fake.functions[*m].insert(name).first->c_str();
        return kSuccess;
    }
    static bool elsewhere(Function f) {
        std::lock_guard<std::mutex> lock(fake.functions_m);
        const std::set<std::string>& own = fake.functions[current_device];
        const auto it = own.find(f);
        return it == own.end() || it->c_str() != f;
    }
    // The fake modules hold no device global but the grid guard and the order of splits, and those only while a check asks for them.
    static Error module_global(void** at, size_t* bytes, Module, const char* name) {
        if (fake.across && !std::strcmp(name, "llmx_splits_across")) return kSuccess;
        if (!fake.guarded || std::strcmp(name, "llmx_grid_guard")) return kNoBinary;
        *at = fake.guard;
        *bytes = sizeof fake.guard;
        return kSuccess;
    }
    static Error function_local_bytes(int* v, Function) {
        *v = 0;
        return kSuccess;
    }
    static Error occupancy(int* blocks, Function, unsigned, size_t) {
        *blocks = 4;
        return kSuccess;
    }
    static Error launch(Function f, unsigned gx, unsigned gy, unsigned gz, unsigned threads, unsigned, Stream s, void* args, size_t size) {
        if (gy > 65535) return kRefused;   // as CUDA refuses a grid higher than that, and HIP one over 65536
        const char* const refused = fake.refuse_kernel;
        if (fake.refuse_launch || (refused && std::string(f) == refused) || elsewhere(f)) return kRefused;
        ++fake.launches;
        // The copy kernel moves its bytes in the stream's order, from device-reachable memory only (Args: destination, source, bytes).
        if (std::string(f) == "llmx_copy_host") fake.host_copy_groups = gx;
        if ((std::string(f) == "llmx_copy" && size == 24) || std::string(f) == "llmx_copy_host") {
            void* d;
            const void* src;
            unsigned long long n;
            std::memcpy(&d, (const uint8_t*)args, 8);
            std::memcpy(&src, (const uint8_t*)args + 8, 8);
            std::memcpy(&n, (const uint8_t*)args + 16, 8);
            if (fake.deferred) {
                reachable(d, src, (size_t)n);
                enqueue(s, [=] { std::memmove(d, src, (size_t)n); return true; });
            } else {
                std::memmove(d, src, (size_t)n);
            }
        }
        // A copy of a ring without an engine: its bytes, then the count of its call (Args: destination, source, bytes, turns, count, value, last).
        if (std::string(f) == "llmx_copy_beside") {
            if (fake.refuse_copy_kernel) return kRefused;
            struct {
                void* dst;
                const void* src;
                unsigned long long bytes;
                unsigned* turns;
                std::atomic<int64_t>* left;
                long long value;
                unsigned last;
            } a;
            std::memcpy(&a, args, size);
            reachable(a.bytes == 8 ? word_host(a.dst) : a.dst, a.src, (size_t)a.bytes);
            fake.copy_stream = s, ++fake.kernel_copies;
            const auto run = [a, gx] {
                if (fake.refuse_sync || (fake.late_signals && a.value == 0)) return false;
                std::memmove(a.bytes == 8 ? word_host(a.dst) : a.dst, a.src, (size_t)a.bytes);
                *a.turns += gx;
                if (*a.turns == a.last) a.left->store(a.value, std::memory_order_release);
                return true;
            };
            if (fake.deferred) enqueue(s, run);
            else run();
        }
        // A wave of the expert ring that takes nothing: its tag, then its own ticket in its half (Args: state, half, three words, seq), as a close's does (state, half, two lists and the needs, ring, seq).
        if (const bool keep = std::string(f) == "llmx_expert_keep"; keep || std::string(f) == "llmx_expert_wave") {
            uint32_t* w;
            uint64_t seq;
            std::memcpy(&w, (const uint8_t*)args + 8, 8);
            std::memcpy(&seq, (const uint8_t*)args + (keep ? 64 : 32), 8);
            const auto run = [=] {
                reinterpret_cast<std::atomic<uint32_t>*>(w + ExpertRing::kTag)->store(uint32_t(seq), std::memory_order_release);
                reinterpret_cast<std::atomic<uint64_t>*>(w + ExpertRing::kTicket)->store(seq, std::memory_order_release);
                return true;
            };
            if (fake.deferred) enqueue(s, run);
            else run();
        }
        {
            const std::lock_guard<std::mutex> lock(fake.issued_m);
            fake.issued.push_back(issued(f, args, size));
        }
        const std::string name = f;
        if (fake.recording && (name == "llmx_group_sum" || name == "llmx_group_shares" || name == "llmx_group_chain"))
            fake.groups.push_back({name, gx, s, std::vector<uint8_t>((uint8_t*)args, (uint8_t*)args + size)});
        if (fake.sums_lost && (name == "llmx_group_sum" || name == "llmx_group_shares" || name == "llmx_group_chain") && --fake.sums_met < 0) {
            const GroupPeers* p;
            int rank;
            std::memcpy(&p, (const uint8_t*)args, 8);
            std::memcpy(&rank, (const uint8_t*)args + 44, 4);
            host_store(&p->status[rank], 1u);
            --fake.sums_lost;
        }
        if (fake.watching) fake.watched.push_back({name, gx, s, std::vector<uint8_t>((uint8_t*)args, (uint8_t*)args + size), threads, gy, gz});
        if (fake.launched) fake.launched(name);
        if (fake.sum_width && (name == "llmx_group_sum" || name == "llmx_group_shares" || name == "llmx_group_chain" || name == "llmx_group_take")) ++fake.sum_parts;
        return kSuccess;
    }
    // Runs as the core builds them: each exec keeps its kernels' names and argument bytes, as a graph keeps its nodes.
    static constexpr bool kRunGraphs = true;
    static constexpr size_t kStreamPackets = 16384;
    struct RunNode {
        Function f;
        unsigned gx, gy, gz, threads, shared;
        const void* args;
        size_t size;
    };
    static Error run_build(void** exec, const RunNode* nodes, size_t n) {
        for (size_t i = 0; i < n; ++i)
            if (elsewhere(nodes[i].f)) return kRefused;
        std::vector<std::string> kernels;
        for (size_t i = 0; i < n; ++i) kernels.push_back(issued(nodes[i].f, nodes[i].args, nodes[i].size));
        {
            std::lock_guard<std::mutex> lock(fake.execs_m);
            auto* run = fake.freed_exec ? (std::vector<std::string>*)std::exchange(fake.freed_exec, nullptr) : new std::vector<std::string>;
            *run = std::move(kernels);
            fake.execs.insert(run);
            *exec = run;
        }
        ++fake.runs;
        if (fake.sum_width && fake.sum_parts % (long)fake.sum_width) ++fake.built_open;
        return std::exchange(fake.refuse_upload, false) ? kRefused : kSuccess;
    }
    static Error run_launch(void* exec, Stream) {
        {
            std::lock_guard<std::mutex> lock(fake.execs_m);
            if (!fake.execs.count(exec)) return kRefused;
        }
        {
            const std::lock_guard<std::mutex> lock(fake.issued_m);
            for (const std::string& k : *(std::vector<std::string>*)exec) fake.issued.push_back(k);
        }
        if (fake.starve_at && !--fake.starve_at) {
            failing = fake.starve_nth;
            fake.refuse_event = !fake.starve_nth;
        }
        return kSuccess;
    }
    static Error run_destroy(void* exec) {
        if (fake.hold_destroy) {
            {
                std::lock_guard<std::mutex> lock(fake.execs_m);
                fake.freed_exec = exec;
            }
            fake.destroy_held = true;
            for (const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10); fake.hold_destroy && std::chrono::steady_clock::now() < end;) std::this_thread::yield();
            std::lock_guard<std::mutex> lock(fake.execs_m);
            fake.execs.erase(exec);
            if (fake.freed_exec) delete (std::vector<std::string>*)std::exchange(fake.freed_exec, nullptr);
            fake.destroy_held = false;
        } else {
            std::lock_guard<std::mutex> lock(fake.execs_m);
            fake.execs.erase(exec);
            if (!fake.keep_destroyed) delete (std::vector<std::string>*)exec;
            else if (!fake.destroyed.insert(exec).second) ++fake.destroyed_twice;
        }
        --fake.runs;
        return kSuccess;
    }
    static Error can_access_peer(int* can, int, int) {
        *can = fake.peers;
        return kSuccess;
    }
    static Error enable_peer_access(int) { return kSuccess; }
    static Error disable_peer_access(int) { return kSuccess; }
    static Error wall_clock_khz(int* khz, int) {
        *khz = 1000000;
        return kSuccess;
    }
    static std::optional<DeviceUse> other_use(const Device&) { return fake.other_use; }
    struct Holds {
        explicit Holds(const Device&) {}
        std::optional<HeldQueues::Reading> read() {
            const int64_t ms = fake.stopped;
            return ms < 0 ? std::nullopt : std::optional<HeldQueues::Reading>({(uint64_t)ms, "because a test says so"});
        }
    };
};


// A group sum's arguments as GpuCollective::launch packs them (kernels/f32_group.h, llmx_group_sum).
struct SumArgs {
    const GroupPeers* peers = nullptr;
    unsigned long long n = 0, cap = 0, timeout = 0, tick = 0;
    int members = 0, rank = 0, flags = 0;
};
SumArgs sum_args(const GroupLaunch& l) {
    if (l.args.size() != 72) throw std::logic_error("a group sum's arguments of " + std::to_string(l.args.size()) + " bytes, not 72");
    SumArgs a;
    const uint8_t* b = l.args.data();
    std::memcpy(&a.peers, b, 8);
    std::memcpy(&a.n, b + 24, 8);
    std::memcpy(&a.cap, b + 32, 8);
    std::memcpy(&a.members, b + 40, 4);
    std::memcpy(&a.rank, b + 44, 4);
    std::memcpy(&a.flags, b + 48, 4);
    std::memcpy(&a.timeout, b + 56, 8);
    std::memcpy(&a.tick, b + 64, 8);
    return a;
}

// The kernel's GroupSignal (kernels/group.h) as far as the port reads it.
struct PortSignal {
    unsigned epoch[32];
    unsigned abort;
    unsigned done[32][16];
};
static_assert(offsetof(PortSignal, done) == 132 && sizeof(PortSignal) <= kGroupSignalBytes, "kernels/group.h, GroupSignal");

// The device's wall clock for the port, at the fake's rate times a speed-up.
struct PortClock {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    double per_ns = 1.0;
    unsigned long long now() const { return (unsigned long long)(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() * per_ns); }
};

// A CPU port of a member's block 0 at a meeting (kernels/f32.gpu group_meet, kernels/group.h group_stop and group_failed): it tells and waits for every peer, and where it gives up sets every abort word and its status word.
// `killed` is the test's watchdog, which ends a wait the kernel would never end and leaves the words as they were; returns the clock's ticks at the end.
unsigned long long port_member(const GroupPeers* p, int members, int rank, unsigned long long timeout, unsigned long long tick, const PortClock& clock, const std::atomic<bool>& killed) {
    PortSignal* self = (PortSignal*)p->signal[rank];
    const unsigned epoch = 1;
    const unsigned long long deadline = timeout ? clock.now() + timeout : ~0ull;
    for (int j = 0; j < members; ++j)
        if (j != rank) host_store(&((PortSignal*)p->signal[j])->done[0][rank], epoch);
    bool failed = false;
    for (int j = 0; j < members && !failed; ++j) {
        if (j == rank) continue;
        unsigned long long next = clock.now() + tick;
        while (host_load(&self->done[0][j]) != epoch) {
            if (killed) return clock.now();
            if (host_load(&self->abort)) {
                failed = true;
                break;
            }
            const unsigned long long now = clock.now();
            if (now < next) continue;
            next = now + tick;
            if (now > deadline || host_load(p->cancel)) {
                failed = true;
                break;
            }
        }
    }
    if (failed) {
        for (int k = 0; k < members; ++k) host_store(&((PortSignal*)p->signal[k])->abort, 1u);
        host_store(&p->status[rank], 1u);
    }
    return clock.now();
}

// The kernel a sum of this form launches.
const char* form_kernel(GpuSumForm f) { return f == GpuSumForm::one_shot ? "llmx_group_sum" : f == GpuSumForm::shares ? "llmx_group_shares" : "llmx_group_chain"; }

std::unique_ptr<GpuBackend<FakeApi>> make_core(int index = 0, bool timing = false) {
    return std::make_unique<GpuBackend<FakeApi>>(index, timing);
}

// Members 0 to W - 1 of fake backends, one a device index.
struct FakeGroup {
    std::vector<std::unique_ptr<GpuBackend<FakeApi>>> cards;
    std::vector<GpuBackend<FakeApi>*> members;
    explicit FakeGroup(size_t W, bool timing = false) {
        for (size_t m = 0; m < W; ++m) {
            cards.push_back(std::make_unique<GpuBackend<FakeApi>>((int)m, timing));
            members.push_back(cards.back().get());
        }
    }
};

// The notes written while it lives.
struct Noted {
    std::vector<std::string> lines;
    core::LiveLine before = core::hold_live_line([this](const std::string& line) { lines.push_back(line); });
    ~Noted() { core::hold_live_line(std::move(before)); }
    bool has(const std::string& text) const {
        return std::any_of(lines.begin(), lines.end(), [&](const std::string& l) { return l.find(text) != std::string::npos; });
    }
    std::string all() const {
        std::string s;
        for (const std::string& l : lines) s += "\n  " + l;
        return s.empty() ? "no line" : s;
    }
};

// The launches of one sum in place of n floats, the members submissions included, since a sum held under runs launches at its groups flush.
std::vector<GroupLaunch> recorded_sum(GpuCollective<FakeApi>& c, const FakeGroup& g, size_t n) {
    fake.groups.clear();
    fake.recording = true;
    c.sum_in_place(1, n);
    for (GpuBackend<FakeApi>* b : g.members) (void)b->submit();
    fake.recording = false;
    return fake.groups;
}

// make() with a runtime call of another thread planted behind the first of the W launches of `part`, the members' parts of one sum: a free, or a stream's wait.
struct Planted {
    size_t parts = 0;
    bool ran = false, early = false;   // whether the call ran, and whether it did before every member's part was out
};
Planted planted(const std::string& part, size_t W, bool frees, const std::function<void()>& make) {
    std::atomic<size_t> parts{0};
    std::atomic<bool> ran{false}, early{false};
    std::thread call;
    fake.launched = [&](const std::string& name) {
        if (name != part || ++parts != 1) return;
        call = std::thread([&] {
            const Fenced fenced(frees);
            ran = true, early = parts < W;
            // On a device the call ends once its streams do, so not before the last part is out; the bound ends a run that lost the sum.
            const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
            while (parts < W && std::chrono::steady_clock::now() < until) std::this_thread::yield();
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(100));   // the call is at its fence by now
    };
    make();
    fake.launched = nullptr;
    if (call.joinable()) call.join();
    return {parts, ran, early};
}

} // namespace
std::vector<uint8_t> pattern(size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n);
    uint32_t x = seed * 2654435761u + 1;
    for (uint8_t& c : v) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        c = (uint8_t)(x >> 24);
    }
    return v;
}
bool all_zero(const void* p, size_t n) {
    const uint8_t* b = (const uint8_t*)p;
    return b && std::all_of(b, b + n, [](uint8_t c) { return c == 0; });
}

// The plain host cache: Memory::host buffers are process memory the backend moves through a pinned ring, on a device that runs beside the host (deferred mode).
template <typename Require>
void host_ring_checks(Require& require) {
    fake.deferred = true;
    std::atomic<bool> stop{false}, finished{false};
    std::thread device([&] {
        while (!stop)
            if (!pump()) std::this_thread::sleep_for(std::chrono::microseconds(20));
    });
    std::thread watchdog([&] {
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(120);
        while (!finished) {
            if (std::chrono::steady_clock::now() > end) {
                std::printf("FAIL the plain host buffer checks, a drop with copies queued and the destructor return within 120 s\n");
                std::fflush(stdout);
                std::_Exit(1);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    });
    const long host_before = fake.host, memory_before = fake.memory;
    try {
        // A runtime whose own copies pass the stream's wait for the ring's word: each round's bytes, a small and a large size of them, still reach the card, a second buffer there and plain memory again, on both streams.
        FakeApi::early_copies = true;
        for (const size_t bytes : {size_t(4096), size_t(3) << 20}) {
            auto early = make_core();
            Backend& b = *early;
            const int rounds = 12;
            const size_t much = size_t(16) << 20;
            BufferPtr busy = b.alloc(much, Memory::host), moved = b.alloc(much, Memory::host), from = b.alloc(bytes, Memory::host), dev = b.alloc(bytes, Memory::device), next = b.alloc(bytes, Memory::device), back = b.alloc(rounds * bytes, Memory::host);
            for (int beside = 0; beside < 2; ++beside) {
                int old = 0;
                for (int r = 0; r < rounds; ++r) {
                    const std::vector<uint8_t> now = pattern(bytes, 100 * beside + r + 2);
                    b.write(*from, 0, now.data(), bytes);
                    // The two rings run apart, so the main ring's write lands before a window whose copy reads it.
                    if (beside) b.sync(), b.begin_beside();
                    // Keeps the stream's ring thread from the slot while the device goes on.
                    b.copy(*moved, 0, *busy, 0, much);
                    b.copy(*dev, 0, *from, 0, bytes);
                    b.copy(*next, 0, *dev, 0, bytes);
                    b.copy(*back, r * bytes, *next, 0, bytes);
                    b.wait(beside ? b.submit_beside() : b.submit());
                    old += std::memcmp((const uint8_t*)back->host_ptr() + r * bytes, now.data(), bytes) != 0;
                }
                require(old == 0, std::to_string(old) + " of " + std::to_string(rounds) + " copies of " + std::to_string(bytes) + " bytes through the host ring " + (beside ? "beside" : "on the main stream") + " brought old bytes where the runtime's own copies pass a wait");
            }
            // Ends that overlap in one device buffer, moved up and down, by a part of the length and by one that does not divide it.
            for (const size_t shift : {bytes / 4, bytes / 3})
                for (const bool up : {true, false}) {
                    std::vector<uint8_t> all = pattern(bytes + shift, 7), got(all.size());
                    BufferPtr one = b.alloc(all.size(), Memory::device);
                    b.write(*one, 0, all.data(), all.size());
                    b.sync();
                    const long before = fake.launches;
                    b.copy(*one, up ? shift : 0, *one, up ? 0 : shift, bytes);
                    b.sync();
                    const long pieces = fake.launches - before;
                    b.read(*one, 0, got.data(), got.size());
                    std::memmove(all.data() + (up ? shift : 0), all.data() + (up ? 0 : shift), bytes);
                    require(got == all && pieces == long((bytes + shift - 1) / shift), "a copy of " + std::to_string(bytes) + " bytes onto itself " + std::to_string(shift) + (up ? " up" : " down") + " moves them whole in kernels of pieces that do not overlap: " + std::to_string(pieces));
                }
        }
        // A grid guard's deadline there comes and goes in the stream's order too, and its reading waits for the work ahead of it.
        {
            add_range(fake.guard, sizeof fake.guard);
            fake.guarded = true;
            auto guarded = make_core();
            fake.guarded = false;
            GpuBackend<FakeApi>& g = *guarded;
            BufferPtr word = g.alloc(sizeof(uint64_t), Memory::host_coherent);
            uint64_t* const at = (uint64_t*)word->host_ptr();
            host_store(at, uint64_t{0});
            const uint64_t armed = g.grid_timeout();
            require(armed != 0, "a device that does not say whether it is shared holds a grid deadline from its start");
            // The stream stands at the word, and the second submission takes the deadline away behind it.
            g.wait_word(*word, 0, 1);
            g.submit();
            g.device_shared(false);
            g.wait_word(*word, 0, 1);
            g.submit();
            require(fake.guard[1] == armed, "a grid deadline stays while the work ahead of its change waits, where the runtime's own copies pass the stream's waits");
            std::thread release([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                host_store(at, uint64_t{1});
            });
            const uint64_t left = g.grid_timeout();
            release.join();
            require(left == 0, "the reading of a grid deadline waits for the change ahead of it: " + std::to_string(left));
        }
        drop_range(fake.guard);
        FakeApi::early_copies = false;
        auto core_p = make_core();
        GpuBackend<FakeApi>& core = *core_p;
        Backend& b = core;
        const size_t S = kHostSlotBytes, R = kRingSlots;
        const auto ring_slots = [&] {
            std::lock_guard<std::mutex> lock(fake.ranges_m);
            return (size_t)std::count_if(fake.pinned.begin(), fake.pinned.end(), [&](const auto& block) { return block.second.first == S; });
        };
        require(ring_slots() == 0, "a backend that has moved no plain host memory pins no ring slot, not " + std::to_string(ring_slots()));
        b.ready_plain();
        require(ring_slots() == 2 * R, "ready_plain pins both rings' slots, not " + std::to_string(ring_slots()));
        b.ready_plain();
        require(ring_slots() == 2 * R, "a second ready_plain pins nothing");
        const long pinned = fake.pinned_calls, foreign = fake.foreign;

        // A fresh plain buffer reads as zeros, through its pointer and through the backend.
        const size_t small = 3 * (size_t(1) << 20) + 5;
        const std::vector<uint8_t> a = pattern(small, 1);
        BufferPtr d = b.alloc(small, Memory::device);
        b.write(*d, 0, a.data(), small);
        {
            BufferPtr h = b.alloc(small, Memory::host);
            require(h->host_ptr() && all_zero(h->host_ptr(), small), "a fresh Memory::host buffer reads as zeros through host_ptr()");
            std::vector<uint8_t> back(small, 0xEE);
            b.read(*h, 0, back.data(), small);
            require(all_zero(back.data(), small), "a fresh Memory::host buffer reads as zeros through read()");

            // A device-to-host copy's ticket never reads done before its bytes are in the plain buffer, on the main stream and beside it.
            BufferPtr h2 = b.alloc(small, Memory::host);
            for (int beside = 0; beside < 2; ++beside) {
                BufferPtr& dst = beside ? h2 : h;
                const std::string where = beside ? " beside" : " on the main stream";
                fake.hold_words = true;
                if (beside) b.begin_beside();
                b.copy(*dst, 0, *d, 0, small);
                const Ticket t = beside ? b.submit_beside() : b.submit();
                bool early = false;
                const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
                while (std::chrono::steady_clock::now() < end) {
                    if (b.done(t) && std::memcmp(dst->host_ptr(), a.data(), small) != 0) early = true;
                    std::this_thread::yield();
                }
                release_words();
                b.wait(t);
                require(!early, "a device-to-host copy's ticket" + where + " never reads done before its bytes are in the plain buffer, the device's word stores held back");
                require(std::memcmp(dst->host_ptr(), a.data(), small) == 0, "the plain buffer" + where + " holds the copied bytes once its ticket is waited on");
            }
        }
        // A plain buffer made after one that held data still reads as zeros.
        BufferPtr again = b.alloc(small, Memory::host);
        require(all_zero(again->host_ptr(), small), "a Memory::host buffer made after a dropped one that held data reads as zeros");

        // Round trips through more data than the ring holds, in pieces that cross its slots, are bit-exact.
        const size_t big = (2 * R + 1) * S + 12345;
        const std::vector<uint8_t> src = pattern(big, 7);
        BufferPtr d1 = b.alloc(big, Memory::device), d2 = b.alloc(big, Memory::device), h = b.alloc(big, Memory::host);
        b.write(*d1, 0, src.data(), big);
        b.begin_beside();
        for (size_t off = 0, piece = S + 4097; off < big; off += piece) b.copy(*h, off, *d1, off, std::min(piece, big - off));
        b.wait(b.submit_beside());
        require(std::memcmp(h->host_ptr(), src.data(), big) == 0, "a device-to-host copy of " + std::to_string(big) + " bytes, " + std::to_string(2 * R + 1) + " ring slots and more, lands bit-exact in a plain buffer");
        for (size_t off = 0, piece = 2 * S - 123; off < big; off += piece) b.copy(*d2, off, *h, off, std::min(piece, big - off));
        b.submit();
        std::vector<uint8_t> back(big);
        b.read(*d2, 0, back.data(), big);
        require(back == src, "a device-to-plain-to-device round trip of " + std::to_string(big) + " bytes is bit-exact");
        const std::vector<uint8_t> other = pattern(big, 9);
        b.write(*h, 0, other.data(), big);
        b.read(*h, 0, back.data(), big);
        require(back == other, "a write of " + std::to_string(big) + " bytes into a plain buffer reads back bit-exact");
        BufferPtr h3 = b.alloc(S + 77, Memory::host);
        b.copy(*h3, 3, *h, 5, S + 70);
        b.read(*h3, 3, back.data(), S + 70);
        require(std::memcmp(back.data(), other.data() + 5, S + 70) == 0, "a copy between two plain buffers at odd offsets is bit-exact");

        // A refused launch drops the ring's word stores held after it; the ring settles them, so that copy lands and later copies go on.
        {
            BufferPtr hv = b.alloc(small, Memory::host), hw = b.alloc(small, Memory::host), f = b.alloc(4096, Memory::device), d3 = b.alloc(small, Memory::device);
            b.copy(*hv, 0, *d, 0, small);
            b.add({f.get(), 0}, {f.get(), 0}, 1024);
            fake.refuse_launch = true;
            bool refused = false;
            try {
                (void)b.submit();
            } catch (const std::exception&) {
                refused = true;
            }
            fake.refuse_launch = false;
            b.copy(*hw, 0, *d1, 0, small);
            b.wait(b.submit());
            b.copy(*d3, 0, *hw, 0, small);
            b.submit();
            std::vector<uint8_t> got(small);
            b.read(*d3, 0, got.data(), small);
            require(refused && std::memcmp(hv->host_ptr(), a.data(), small) == 0 && std::memcmp(got.data(), src.data(), small) == 0,
                    "after a refused launch the copy into a plain buffer before it lands and a later device-to-plain-to-device round trip is bit-exact");
        }
        // A main stream copy from a plain buffer is not held behind a save beside it into another, the device's word stores held back.
        {
            BufferPtr ha = b.alloc(small, Memory::host), hb = b.alloc(small, Memory::host), d3 = b.alloc(small, Memory::device);
            b.write(*hb, 0, a.data(), small);
            fake.hold_words = true;
            b.begin_beside();
            b.copy(*ha, 0, *d1, 0, small);
            const Ticket tb = b.submit_beside();
            b.copy(*d3, 0, *hb, 0, small);
            const Ticket t = b.submit();
            bool passed = false;
            const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
            while (!passed && std::chrono::steady_clock::now() < end) {
                passed = b.done(t);
                std::this_thread::yield();
            }
            const bool save_open = !b.done(tb);
            release_words();
            b.wait(tb);
            std::vector<uint8_t> got(small);
            b.read(*d3, 0, got.data(), small);
            require(passed && save_open && got == a && std::memcmp(ha->host_ptr(), src.data(), small) == 0,
                    "a main stream copy from a plain buffer finishes within 300 ms while a save beside it into another waits on its held word");
        }
#if defined(_WIN32)
        // The ring's threads see a word the device writes late within a millisecond or so, not a timer tick of 15.6 ms: 20 saves whose words come 1 ms after the host looks for them.
        // The process runs at high priority meanwhile, or a machine busy with a build delays every thread by more than a tick.
        {
            const DWORD priority = GetPriorityClass(GetCurrentProcess());
            SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
            BufferPtr hl = b.alloc(4096, Memory::host);
            std::vector<double> late;
            for (int i = 0; i < 20; ++i) {
                fake.hold_words = true;
                b.begin_beside();
                b.copy(*hl, 0, *d, 0, 4096);
                const Ticket tb = b.submit_beside();
                const auto from = std::chrono::steady_clock::now();
                while (std::chrono::steady_clock::now() < from + std::chrono::milliseconds(1) || !held_word_count()) std::this_thread::yield();
                const auto at = std::chrono::steady_clock::now();
                release_words();
                while (!b.done(tb)) std::this_thread::yield();
                late.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - at).count());
            }
            SetPriorityClass(GetCurrentProcess(), priority);
            std::sort(late.begin(), late.end());
            require(late[10] < 6.0, "the host ring sees a late device word within 6 ms at the median of 20, " + std::to_string(late[10]) + " ms");
        }
#endif
        // A main stream copy from the plain buffer a save beside it fills, after wait_device on the save, reads the saved bytes.
        {
            BufferPtr hc = b.alloc(small, Memory::host), d3 = b.alloc(small, Memory::device);
            fake.hold_words = true;
            b.begin_beside();
            b.copy(*hc, 0, *d, 0, small);
            const Ticket tb = b.submit_beside();
            b.wait_device(tb);
            b.copy(*d3, 0, *hc, 0, small);
            const Ticket t = b.submit();
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            release_words();
            b.wait(t);
            std::vector<uint8_t> got(small);
            b.read(*d3, 0, got.data(), small);
            require(got == a, "a main stream copy from a plain buffer after wait_device on the save beside that fills it reads the saved bytes");
        }
        // A beside ticket covers a write into a plain buffer queued on the main ring before its window, as the host cache writes a token tail into the slab it saves.
        {
            const size_t tail = 64;
            const std::vector<uint8_t> t_bytes = pattern(tail, 7);
            BufferPtr hx = b.alloc(small, Memory::host), hs = b.alloc(small + tail, Memory::host);
            fake.hold_words = true;
            b.copy(*hx, 0, *d, 0, small);
            b.write(*hs, small, t_bytes.data(), tail);
            b.begin_beside();
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (held_word_count() == 0 && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            stop_holding_words();
            b.copy(*hs, 0, *d, 0, small);
            const Ticket tb = b.submit_beside();
            bool early = false;
            const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
            while (!early && std::chrono::steady_clock::now() < end) {
                early = b.done(tb);
                std::this_thread::yield();
            }
            const bool saved = std::memcmp(hs->host_ptr(), a.data(), small) == 0;
            release_words();
            b.wait(tb);
            require(!early && saved && std::memcmp(hs->host_ptr(), a.data(), small) == 0 && std::memcmp((const uint8_t*)hs->host_ptr() + small, t_bytes.data(), tail) == 0,
                    "a beside ticket reads done only once a write into a plain buffer queued on the main ring before its window has landed");
        }

        // A plain buffer dropped with its copies queued returns.
        {
            BufferPtr q = b.alloc(3 * S, Memory::host);
            b.begin_beside();
            b.copy(*q, 0, *d1, 0, 3 * S);
            b.submit_beside();
        }
        require(true, "a plain buffer dropped with its copies queued returns");
        require(fake.pinned_calls == pinned, "after ready_plain no pinned allocation, free, registration or unregistration happens across plain buffers made, copied and dropped: " + std::to_string(fake.pinned_calls - pinned) + " calls");
        require(fake.foreign == foreign, "no device copy or copy kernel is handed plain memory: " + std::to_string(fake.foreign - foreign) + " handed");
        // The destructor returns with copies into a plain buffer still queued.
        b.begin_beside();
        b.copy(*h, 0, *d1, 0, 2 * S);
        b.submit_beside();

        // A backend not asked to be ready pins a ring's slots at the first copy that takes the ring, and its bytes land.
        {
            const size_t before = ring_slots();
            auto late_p = make_core();
            Backend& late = *late_p;
            BufferPtr on = late.alloc(small, Memory::device), plain = late.alloc(small, Memory::host);
            late.write(*on, 0, a.data(), small);
            require(ring_slots() == before, "a plain buffer's allocation pins no ring slot");
            late.copy(*plain, 0, *on, 0, small);
            late.wait(late.submit());
            require(ring_slots() == before + R && std::memcmp(plain->host_ptr(), a.data(), small) == 0, "the first copy to plain memory pins its own ring's slots and lands");
        }
    } catch (const std::exception& e) {
        require(false, std::string("the plain host buffer checks run without throwing: ") + e.what());
    }
    require(true, "the backend's destructor returns with copies into a plain buffer queued");
    require(fake.host == host_before && fake.memory == memory_before, "every pinned and device allocation is released with the backend");
    stop = true;
    device.join();
    finished = true;
    watchdog.join();
    fake.deferred = false;
}

// Copies nobody waits for yet (Backend::copy_behind): two pieces under way at most, needed ones before guesses, a wave's landing before both, and what a raise, a cut, a refusal, a failure and the backend's end leave.
template <typename Require>
void behind_checks(Require require) {
    using S = Backend::BehindAt::State;
    constexpr size_t kPiece = CopyRing<FakeApi>::kPiece, kPage = 4096, kSlot = 3 * kPiece + 100, kSlots = 4;
    std::vector<uint8_t> memory(kSlots * kSlot + 2 * kPage);
    for (size_t i = 0; i < memory.size(); ++i) memory[i] = uint8_t(i * 7 + i / 251);
    uint8_t* const frame = memory.data() + kPage;
    fake.deferred = true;
    struct Rig {
        BackendPtr core = make_core();
        uint8_t* at;
        BufferPtr frame, stage, words;
        Rig(uint8_t* m, size_t n) : at(m), frame(core->wrap_host(m, n)), stage(core->alloc(n, Memory::device)), words(core->alloc(64, Memory::host_coherent)) { core->sync(); }
        Backend::Piece slot(size_t i, size_t bytes) const { return {at + i * kSlot, stage.get(), i * kSlot, bytes, frame}; }
        Backend::BehindPtr behind(size_t i, bool needed) {
            const Backend::Piece p = slot(i, kSlot);
            return core->copy_behind(&p, 1, 0, needed);
        }
        bool land(size_t i, uint64_t value) {
            const Backend::Piece p = slot(i, 16);
            return core->land(&p, 1, 0, *words, 8, value);
        }
        uint64_t word() const { return reinterpret_cast<const std::atomic<uint64_t>*>((const uint8_t*)words->host_ptr() + 8)->load(std::memory_order_acquire); }
        const uint8_t* staged(size_t i) const { return (const uint8_t*)static_cast<const GpuBuffer<FakeApi>&>(*stage).data() + i * kSlot; }
        bool is(const Backend::BehindPtr& b, S state, size_t sent, size_t there) {
            const Backend::BehindAt a = core->copy_at(b);
            return a.state == state && a.sent == sent && a.there == there;
        }
        bool until(const Backend::BehindPtr& b, S state) {
            return pump_until([&] { return core->copy_at(b).state == state; });
        }
        // The engine takes copies and ends none until `go`.
        void park() {
            (void)land(0, ++last);
            (void)pump_until([&] { return word() == last; });
            core->wait_landings();
            fake.parked = fake.copy_stream.load();
        }
        void go() { fake.parked = nullptr; }
        uint64_t last = 0;
    };
    {
        Rig r(frame, kSlots * kSlot);
        r.park();
        const auto guess = r.behind(0, false), needed = r.behind(1, true), raised = r.behind(2, false);
        require(guess && needed && raised, "a copy nobody waits for was refused");
        require(r.is(guess, S::going, 2 * kPiece, 0) && r.is(needed, S::waiting, 0, 0), "more than two pieces are under way, or fewer");
        require(r.core->copies_go_on(), "a turn says no copy is left where three are");
        r.core->copy_needed(raised);
        const long copies = fake.engine_copies;
        r.go();
        require(r.until(needed, S::landed), "a needed copy does not land");
        require(r.core->copy_at(guess).sent == 2 * kPiece, "a guess went on before a needed copy");
        bool ahead = true;
        require(pump_until([&] {
            const size_t sent = r.core->copy_at(guess).sent;
            const Backend::BehindAt now = r.core->copy_at(raised);
            ahead = ahead && (sent == 2 * kPiece || now.sent == kSlot);
            return now.state == S::landed;
        }) && ahead, "a guess raised to needed did not go before the guess asked first");
        require(r.until(guess, S::landed) && r.is(guess, S::landed, kSlot, kSlot), "a guess does not land");
        require(fake.engine_copies == copies + 10, "three copies of 4 pieces, two sent before, took another number of copies");
        for (size_t i = 0; i < 3; ++i) require(!std::memcmp(r.staged(i), frame + i * kSlot, kSlot), "a copy nobody waited for brought other bytes");
        const auto record = r.core->take_kernel_paths().lands;
        require(record.count("behind") && record.at("behind") == 12, "the pieces were not counted");
    }
    // A wave's landing finds at most two pieces before it, holds guesses back and lets needed copies on.
    {
        Rig r(frame, kSlots * kSlot);
        r.park();
        require(r.land(3, ++r.last), "a landing is taken");
        const auto guess = r.behind(0, false);
        require(r.is(guess, S::waiting, 0, 0), "a guess went while a wave's landing was under way");
        const auto needed = r.behind(1, true);
        require(r.is(needed, S::going, 2 * kPiece, 0), "a needed copy waited for a wave's landing");
        require(r.is(guess, S::waiting, 0, 0), "a guess went beside a needed copy");
        r.go();
        require(r.until(guess, S::landed) && r.core->copy_at(needed).state == S::landed && r.word() == r.last, "a copy or a landing does not end");
        // The bytes sent before a landing are there once its word is.
        r.park();
        const auto late = r.behind(2, true);
        const size_t sent = r.core->copy_at(late).sent;
        require(sent == 2 * kPiece && r.land(3, ++r.last), "a landing behind two pieces is taken");
        std::memset(const_cast<uint8_t*>(r.staged(2)), 0, kSlot);
        r.go();
        require(pump_until([&] { return r.word() == r.last; }) && !std::memcmp(r.staged(2), frame + 2 * kSlot, sent), "a landing's word came before the bytes sent ahead of it");
        // A step's results do not wait for a copy nobody waits for.
        r.core->wait_landings();
        r.core->copy_cut(late);
    }
    // A cut one issues no more, says `going` until its pieces landed, and then lets go what it touched.
    {
        Rig r(frame, kSlots * kSlot);
        r.park();
        auto cut = r.behind(0, false);
        const auto unsent = r.behind(1, false);
        BufferPtr stage = std::move(r.stage);
        const std::weak_ptr<Buffer> gone = stage;
        r.core->copy_cut(cut), r.core->copy_cut(unsent), r.core->copy_cut(nullptr);
        require(r.is(cut, S::going, 2 * kPiece, 0) && r.is(unsent, S::cut, 0, 0), "a cut copy with pieces under way says it ended, or one with none that it did not");
        stage.reset();
        require(!gone.expired(), "a destination went while a piece was under way to it");
        r.go();
        require(r.until(cut, S::cut) && r.is(cut, S::cut, 2 * kPiece, 2 * kPiece), "a cut copy issued more or does not end");
        require(gone.expired(), "a cut copy keeps its destination");
        require(r.core->copy_at(nullptr).state == S::cut, "no copy does not read as cut");
    }
    // A look with no memory to spare lets nothing go and fails nothing, and the next one takes what ended.
    {
        Rig r(frame, kSlots * kSlot);
        r.park();
        const auto cut = r.behind(0, false), live = r.behind(1, true);
        r.core->copy_cut(live), r.core->copy_cut(cut);
        const auto unsent = r.behind(2, true);
        require(r.land(3, ++r.last), "a landing behind a cut copy is taken");
        const auto starve = [&](const char* what) {
            bool threw = false;
            starved = true;
            try {
                r.core->copy_cut(unsent), r.core->copies_go_on(), r.core->copy_at(cut);
            } catch (const std::bad_alloc&) {
                threw = true;
            }
            starved = false;
            require(!threw, what);
        };
        starve("a look asked for memory to let a cut copy go");
        r.go();
        require(pump_until([&] { return r.word() == r.last; }), "a landing behind two pieces does not end");
        starve("a look asked for memory to let the ended copies go");
        const std::weak_ptr<Buffer> stage = r.stage;
        r.stage = nullptr;
        require(r.until(cut, S::cut) && r.is(unsent, S::cut, 0, 0) && pump_until([&] { return !r.core->copies_go_on(); }), "a cut copy does not end after a look without memory");
        r.core->wait_landings();
        require(stage.expired(), "a look without memory kept a destination for good");
        r.core->raise(r.core->submit());
    }
    // What land() refuses is refused, a piece the ring refuses cuts its copy, and a failed one fails the backend.
    {
        Rig r(frame, kSlots * kSlot);
        Backend::Piece p = r.slot(0, kSlot);
        p.hold = nullptr;
        const Backend::Piece whole = r.slot(0, kSlot);
        require(!r.core->copy_behind(&p, 1, 0, true) && !r.core->copy_behind(&whole, 0, 0, true) && !r.core->copy_behind(&whole, 1, 1000, true), "a piece without a hold, no piece or a ticket not handed out was taken");
        fake.refuse_engine = true;
        const auto refused = r.behind(0, true);
        fake.refuse_engine = false;
        require(refused && r.is(refused, S::cut, 0, 0) && r.behind(1, true), "a refused piece does not cut its copy, or fails the backend");
        r.core->wait_landings();
        r.park();
        auto first = r.behind(2, true), second = r.behind(3, true);
        const std::weak_ptr<Buffer> stage = r.stage;
        fake.fail_copy = true;
        r.go();
        require(r.until(second, S::failed) || r.core->copy_at(second).state == S::landed, "a copy behind a failed one does not end");
        bool threw = false;
        try {
            r.core->raise(r.core->submit());
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw && !r.behind(0, true), "a failed copy nobody waited for did not fail the backend");
        require(r.core->copy_at(first).state == S::failed || r.core->copy_at(second).state == S::failed, "neither copy says it failed");
        first = second = nullptr, r.stage = nullptr;
        r.core->wait_landings();
        require(!stage.expired(), "a failed device let a copy's destination go, which another copy may still write");
        r.core = nullptr;
        require(stage.expired(), "a backend that went keeps a failed copy's destination");
        fake.fail_copy = false;
    }
    // The backend's end waits for the pieces under way and drops the rest.
    const long signals = fake.signals;   // a failed backend's stay
    Backend::BehindPtr left;
    {
        Rig r(frame, kSlots * kSlot);
        left = r.behind(0, false);
    }
    left = nullptr;
    require(fake.signals == signals, "a copy nobody waited for kept a signal past its backend");
    // A backend that goes with its expert ring, whose idle reader sends such a copy's pieces, closes the copies only once that reader has ended.
    {
        std::vector<uint8_t> much(64 * kPiece + kPage, 0x5c);
        uint8_t* const from = (uint8_t*)(((uintptr_t)much.data() + kPage - 1) & ~uintptr_t(kPage - 1));
        const long ended = fake.ended_reads;
        {
            auto core = make_core();
            const BufferPtr host = core->wrap_host(from, 64 * kPiece), to = core->alloc(64 * kPiece, Memory::device);
            core->sync();
            const Backend::Piece piece{from, to.get(), 0, 64 * kPiece, host};
            // The first pieces stay under way until the backend goes, so the rest are still queued then.
            fake.late_signals = true;
            left = core->copy_behind(&piece, 1, 0, false);
            // Made after the copy, the ring's reader finds pieces to send from its start.
            core->ready_frames(ExpertSlots{});
            const long reads = fake.signal_reads;
            require(left && pump_until([&] { return fake.signal_reads > reads + 20; }), "the expert ring's reader looks after no copy nobody waits for");
            fake.slow_release = true, fake.late_signals = false;
        }
        fake.slow_release = false;
        require(fake.ended_reads == ended, "the expert ring's reader read " + std::to_string(fake.ended_reads - ended) + " signals of a copy after they were destroyed");
        left = nullptr;
    }
    // Threads that queue, raise, cut and look while another lands and waits.
    {
        Rig r(frame, kSlots * kSlot);
        std::atomic<int> wrong{0};
        std::thread beside([&] {
            for (int i = 0; i < 200; ++i) {
                const auto a = r.behind(0, false), b = r.behind(1, i % 2 == 0);
                if (i % 3 == 0) r.core->copy_needed(a);
                if (i % 3 == 1) r.core->copy_cut(a);
                wrong += !pump_until([&] { const S s = r.core->copy_at(a).state; return s == S::landed || s == S::cut; });
                wrong += !r.until(b, S::landed);
            }
        });
        for (uint64_t v = 1; v <= 400; ++v) wrong += !r.land(3, v) || !pump_until([&] { return r.word() == v; });
        beside.join();
        require(!wrong, "copies nobody waits for beside landings do not end");
    }
    fake.deferred = false;
    std::cout << "  copies nobody waits for: order, depth, raise, cut, refusal, failure and end\n";
}

// Copies beside the device's work (Backend::land): what is refused before anything is issued, the word after the last piece, and a failure after the first piece, drained and not.
// Without a copy engine, or with one that refuses the first copy at load, the device refuses every call and keeps nothing for it.
template <typename Require>
void land_checks(Require require) {
    constexpr size_t kPage = 4096, kBytes = 4 * kPage;
    std::vector<uint8_t> memory(kBytes + 2 * kPage);
    for (size_t i = 0; i < memory.size(); ++i) memory[i] = uint8_t(i * 7 + i / 251);
    uint8_t* const frame = memory.data() + kPage;
    long streams = fake.streams, signals = fake.signals;
    fake.deferred = true;
    // One device, its frame registered as wrap_host leaves it, a staging buffer of the frame's size and two words.
    struct Rig {
        BackendPtr core = make_core();
        BufferPtr frame, stage, words;
        Rig(uint8_t* m, size_t n) : frame(core->wrap_host(m, n)), stage(core->alloc(n, Memory::device)), words(core->alloc(64, Memory::host_coherent)) { core->sync(); }
        Backend::Piece piece(const uint8_t* from, size_t to, size_t n) const { return {from, stage.get(), to, n, frame}; }
        bool land(const std::vector<Backend::Piece>& p, uint64_t value, size_t at = 8, Ticket after = 0) { return core->land(p.data(), p.size(), after, *words, at, value); }
        uint64_t word(size_t at = 8) const { return reinterpret_cast<const std::atomic<uint64_t>*>((const uint8_t*)words->host_ptr() + at)->load(std::memory_order_acquire); }
        const uint8_t* staged() const { return (const uint8_t*)static_cast<const GpuBuffer<FakeApi>&>(*stage).data(); }
        bool throws() {
            try {
                core->raise(core->submit());
            } catch (const std::runtime_error&) {
                return true;
            }
            return false;
        }
    };
    constexpr uint64_t kFailed = Backend::kLandFailed;
    {
        const long foreign = fake.foreign;
        Rig r(frame, kBytes);
        require(fake.foreign == foreign, "the first copy at load leaves the ring's own values");
    }
    {
        const long signals_before = fake.signals, held = fake.engines_held;
        long hosts[2] = {};
        for (const bool named : {false, true}) {
            const long host = fake.host;
            fake.engines = named, fake.refuse_engine = named, fake.refuse_copy_kernel = true;
            Rig r(frame, kBytes);
            fake.engines = true, fake.refuse_engine = false, fake.refuse_copy_kernel = false;
            hosts[named] = fake.host - host;
            const std::string why = named ? "a device whose engine and copy kernel refused their first copy " : "a device without a copy engine whose copy kernel was refused ";
            require(!r.core->lands() && !r.land({r.piece(frame, 0, 16)}, 1) && r.word() == 0, why + "took a landing");
            const auto record = r.core->take_kernel_paths().lands;
            require(record.size() == 1 && record.count("unsupported") && record.at("unsupported") == 1, why + "did not count the refusal");
            require(fake.signals == signals_before && fake.engines_held == held, why + "kept a signal or its hold");
        }
        require(hosts[0] == hosts[1], "an engine that refused its first copy kept host memory");
        {
            fake.engines = false, fake.held_up = true;
            Rig r(frame, kBytes);
            fake.engines = true, fake.held_up = false;
            require(!r.core->lands() && !r.land({r.piece(frame, 0, 16)}, 1) && r.word() == 0, "a device with no stream clear of the waiting ones took a landing");
            const auto record = r.core->take_kernel_paths().lands;
            require(record.size() == 1 && record.count("held_up") && record.at("held_up") == 1, "a landing with no stream clear of the waiting ones was not counted as held_up");
        }
        {
            // A group's sums take one more stream a member, and the runtime refuses the landings' new one: each member's ring is shut and a line names the error.
            fake.engines = false;
            FakeGroup g(2);
            const bool before = g.members[0]->lands() && g.members[1]->lands();
            size_t told = 0;
            core::LiveLine shown = core::hold_live_line([&](const std::string& line) { told += line.find("the stream for copies to the device was refused with REFUSED") != std::string::npos && line.find("in place") != std::string::npos; });
            fake.refuse_high = true;
            { const GpuCollective<FakeApi> c(g.members, 1, 1027, {GroupTransport::peer_writes}); }
            fake.refuse_high = false, fake.engines = true;
            core::hold_live_line(std::move(shown));
            require(before && !g.members[0]->lands() && !g.members[1]->lands(), "a ring whose new stream was refused stays open");
            require(told == 2, "a copy ring shut by a refused stream says so once a member, not " + std::to_string(told) + " times");
        }
        // Without an engine, or with one that refuses its first copy, a kernel on the ring's own stream lands the call and is counted.
        for (const bool named : {false, true}) {
            fake.engines = named, fake.refuse_engine = named;
            Rig r(frame, kBytes);
            const long copies = fake.kernel_copies;
            const bool came = r.land({r.piece(frame, 0, kBytes)}, 1) && pump_until([&] { return r.word() == 1; });
            fake.engines = true, fake.refuse_engine = false;
            require(came && !std::memcmp(r.staged(), frame, kBytes) && fake.kernel_copies == copies + 2, "a piece and its word do not land by the copy kernel");
            const auto record = r.core->take_kernel_paths().lands;
            require(record.count("by_kernel") && record.at("by_kernel") == 1 && record.count("landed") && record.at("landed") == 1, "a landing by the copy kernel was not counted");
        }
        require(fake.signals == signals_before && fake.engines_held == held, "a ring that copies by a kernel kept a signal or an engine");
        // A copy kernel stores the count its copy leaves, so a call whose next launch was refused ends at the copies never taken, whether its first copy ended before the refusal or after it.
        for (const bool before : {false, true}) {
            const bool deferred = fake.deferred.exchange(false);
            fake.engines = false;
            const FakeDevice device{};
            void *from = nullptr, *to = nullptr;
            const FakeApi::Function kernel = [] {
                std::lock_guard<std::mutex> lock(fake.functions_m);
                return fake.functions[current_device].insert("llmx_copy_beside").first->c_str();
            }();
            FakeApi::Stream work = nullptr;
            CopyRing<FakeApi> ring;
            require(!FakeApi::stream_create(&work) && ring.open(device, false, kernel, {work}) && !FakeApi::host_malloc(&from, 64, true) && !FakeApi::malloc(&to, 64), "a ring without an engine does not open");
            fake.deferred = true;
            typename CopyRing<FakeApi>::Call call;
            bool taken = ring.take(call, 3) && !ring.copy(call, to, from, 32);
            fake.refuse_copy_kernel = true;
            taken = taken && ring.copy(call, to, from, 32);
            fake.refuse_copy_kernel = false;
            if (before) (void)FakeApi::stream_sync(fake.copy_stream);
            ring.skip(call);
            require(taken, "a ring did not take a copy or took one whose launch was refused");
            (void)FakeApi::stream_sync(fake.copy_stream);
            require(ring.done(call) && ring.ended(std::chrono::milliseconds(0)), "a call whose second launch was refused does not end with its first copy");
            ring.give(call);
            const long made = fake.signals;
            typename CopyRing<FakeApi>::Call next;
            taken = ring.take(next, 1) && !ring.done(next) && !ring.copy(next, to, from, 32);
            (void)FakeApi::stream_sync(fake.copy_stream);
            require(taken && ring.done(next) && fake.signals == made, "the signal of a call cut short does not serve the next one");
            ring.give(next);
            // A ring moved clear of one more waiting stream copies on as before; with none clear of it the ring is shut and says why.
            const long open = fake.streams;
            ring.move({});
            taken = ring.take(next, 1) && !ring.copy(next, to, from, 32) && !FakeApi::stream_sync(fake.copy_stream);
            require(taken && ring.done(next) && fake.streams == open && !ring.held_up(), "a ring that moved to another stream does not copy, or kept the one before");
            ring.give(next);
            fake.held_up = true;
            ring.move({});
            fake.held_up = false;
            require(!ring && ring.held_up() && fake.streams == open - 1, "a ring with no stream clear of the waiting ones stays open");
            ring.close(true);
            (void)FakeApi::host_free(from), (void)FakeApi::free(to), (void)FakeApi::stream_destroy(work);
            fake.engines = true, fake.deferred = deferred;
        }
        require(fake.signals == signals_before && fake.engines_held == held, "a ring closed after a refused launch kept a signal or an engine");
        fake.shared_engine = true;
        {
            Rig r(frame, kBytes);
            require(r.land({r.piece(frame, 0, 16)}, 1) && pump_until([&] { return r.word() == 1; }), "a piece on a shared engine does not land");
            const auto record = r.core->take_kernel_paths().lands;
            require(record.count("engine_shared") && record.at("engine_shared") == 1, "a call on an engine another backend holds was not counted");
        }
        fake.shared_engine = false;
        require(fake.engines_held == held, "a backend kept its engine past its end");
    }
    // A piece may read the buffer its call's word stands in, which no registration covers, and nothing past that buffer or in another one.
    {
        Rig r(frame, kBytes);
        const BufferPtr other = r.core->alloc(64, Memory::host_coherent);
        uint8_t* const own = (uint8_t*)const_cast<void*>(r.words->host_ptr());
        for (size_t i = 16; i < 64; ++i) own[i] = uint8_t(3 * i);
        const auto read = [&](const void* from, size_t n) { return Backend::Piece{from, r.stage.get(), 32, n, r.words}; };
        require(r.land({r.piece(frame, 0, 16), read(own + 20, 44)}, 1) && pump_until([&] { return r.word() == 1; }), "a piece that reads the buffer of its call's word does not land");
        require(!std::memcmp(r.staged(), frame, 16) && !std::memcmp(r.staged() + 32, own + 20, 44), "a piece from the buffer of its call's word left other bytes");
        require(!r.land({read(own + 20, 48)}, 2) && !r.land({read(other->host_ptr(), 16)}, 2) && r.word() == 1, "a piece past the buffer of its call's word, or in another pinned one, was taken");
    }
    // A word comes by a copy, never a kernel; with every slot under way a call is refused as room and asks the Api for no memory, since the device may wait for that call and the memory for the device.
    {
        Rig r(frame, kBytes);
        BufferPtr many = r.core->alloc(8 * 1100, Memory::host_coherent);
        const long kernels = fake.kernel_words;
        require(r.land({r.piece(frame, 0, 16)}, 1) && r.word() == 1 && fake.kernel_words == kernels, "a landing's word was stored by a kernel");
        r.core->sync();
        fake.parked = fake.copy_stream.load();
        const Backend::Piece one = r.piece(frame, 0, 16);
        const long pinned = fake.pinned_calls;
        bool taken = true;
        for (size_t i = 0; i < 512 && taken; ++i) taken = r.core->land(&one, 1, 0, *many, 8 * i, 1);
        require(taken, "512 calls under way were not all taken");
        size_t refused = 0;
        for (size_t i = 512; i < 1100; ++i) refused += !r.core->land(&one, 1, 0, *many, 8 * i, 1);
        require(fake.pinned_calls == pinned, "a call asked for host memory while the device may wait for its word");
        require(refused == 588 && fake.kernel_words == kernels, "calls without a slot were taken, or a kernel stored a word");
        // A copy nobody waits for yet stays queued until a slot is free again, since a full ring is over at the next call's end.
        const Backend::BehindPtr later = r.core->copy_behind(&one, 1, 0, true);
        require(later && r.core->copy_at(later).state == Backend::BehindAt::State::waiting, "a queued copy that found no slot does not stay queued");
        fake.parked = nullptr;
        const auto* const w = reinterpret_cast<const std::atomic<uint64_t>*>(many->host_ptr());
        const size_t landed = 512;
        require(pump_until([&] { return std::all_of(w, w + landed, [](const std::atomic<uint64_t>& x) { return x.load() == 1; }); }), "a word under way does not come");
        require(later && pump_until([&] { return r.core->copy_at(later).state == Backend::BehindAt::State::landed; }), "a queued copy that found no slot does not go once one is free");
        size_t room = 0;
        for (const auto& [k, n] : r.core->take_kernel_paths().lands)
            if (k == "room") room = n;
        require(room == 588, "the record does not count the calls without room");
        // The slots of words that came are free again, for as many calls once more.
        fake.parked = fake.copy_stream.load();
        for (size_t i = 0; i < 512 && taken; ++i) taken = r.core->land(&one, 1, 0, *many, 8 * i, 2);
        fake.parked = nullptr;
        require(taken && fake.pinned_calls == pinned, "the slots of words that came were not used again");
        require(pump_until([&] { return std::all_of(w, w + 512, [](const std::atomic<uint64_t>& x) { return x.load() == 2; }); }), "a word under way does not come");
    }
    {
        Rig r(frame, kBytes), other(frame, kBytes);
        require(r.core->lands(), "a device whose Api copies beside its kernels lands");
        fake.copy_stream = nullptr;
        const auto refused = [&](Backend::Piece p, size_t at = 8, uint64_t value = 1) { return !r.land({p}, value, at) && !r.land({r.piece(frame, 0, kPage), p}, value, at); };
        require(refused(r.piece(frame + kBytes - 16, 0, 17)) && refused(r.piece(frame - 1, 0, 16)) && refused(r.piece(memory.data(), 0, 16)), "a piece not wholly inside one registration is refused");
        require(refused(r.piece(frame, kBytes - 16, 32)) && refused(r.piece(frame, ~size_t(0) - 7, 16)) && refused(r.piece(frame, 0, ~size_t(0) - 7)) && refused(r.piece(frame, 0, 0)), "a piece past its buffer, or without bytes, is refused");
        require(refused({frame, other.stage.get(), 0, 16, r.frame}) && refused({frame, r.words.get(), 0, 16, r.frame}) && refused({frame, nullptr, 0, 16, r.frame}), "a piece into another device's memory, host memory or none is refused");
        BufferPtr weight = r.core->alloc_weight(kPage), plain = r.core->alloc(64, Memory::host), cached = r.core->alloc(64, Memory::host_visible);
        require(refused({frame, weight.get(), 0, 16, r.frame}), "a piece into a weight's storage is refused");
        require(refused({frame, r.stage.get(), 0, 16, nullptr}), "a piece without a hold on its registration is refused");
        Backend::Piece one = r.piece(frame, 0, kPage);
        require(!r.land({one}, 1, 4) && !r.land({one}, 1, 64) && !r.land({one}, 1, 60) && !r.land({one}, kFailed) && !r.land({}, 1), "a word off its alignment or past its buffer, a value with the failure's bit and a call without pieces are refused");
        require(!r.core->land(&one, 1, 0, *other.words, 8, 1) && !r.core->land(&one, 1, 0, *plain, 8, 1) && !r.core->land(&one, 1, 0, *cached, 8, 1) && !r.core->land(&one, 1, 0, *r.stage, 8, 1), "a word outside this device's host-coherent memory is refused");
        fake.unmapped = true;
        require(!r.land({one}, 1), "a registration without an address on the device is refused");
        fake.unmapped = false;
        fake.copies_left = 0;
        require(!r.land({one}, 1), "a first copy the runtime turns down is a refusal");
        fake.copies_left = -1;
        require(r.word() == 0 && !r.throws(), "a refused call gave a word or failed the device");
        fake.copy_stream = nullptr;
        require(!r.land({one}, 0) && !fake.copy_stream.load(), "a value the word holds already was taken");
        // Pieces in the frame's middle, out of order in the buffer, with the word after the last.
        require(r.land({r.piece(frame + 100, 0, 50)}, 1) && r.word() == 1, "a piece inside a frame lands");
        int* const stream = fake.copy_stream;
        r.core->copy(*r.stage, 1024, *r.stage, 0, 16);
        r.core->sync();
        require(stream && fake.copy_stream != stream, "land() copies on a stream of its own");
        // A destination is refused until the last submission that touched it is done.
        fake.parked = fake.copy_stream.load();
        r.core->copy(*r.stage, 1024, *r.stage, 0, 16);
        const Ticket t = r.core->submit();
        const auto lands = [&] {
            std::string got;
            for (const auto& [k, n] : r.core->take_kernel_paths().lands) got += k + ":" + std::to_string(n) + " ";
            return got;
        };
        const std::string before = lands();
        require(before == "call:9 copy:1 landed:1 piece:25 value:1 ", "the record does not count each refusal by its reason: " + before);
        require(!r.land({r.piece(frame, 0, 16)}, 5, 24, t) && !r.land({r.piece(frame, 0, 16)}, 5, 24, t + 1) && r.word(24) == 0, "a call with a ticket not done or not handed out was taken");
        fake.parked = nullptr;
        r.core->wait(t);
        require(r.land({r.piece(frame, 0, 16)}, 5, 24, t) && pump_until([&] { return r.word(24) == 5; }), "a call after its ticket was done was refused");
        require(!r.land({r.piece(frame, 0, 16)}, 4, 24) && r.word(24) == 5, "a value below the word's was taken");
        fake.parked = stream;
        require(r.land({r.piece(frame + kPage, 2 * kPage, kPage), r.piece(frame + 3 * kPage, 0, 100)}, 2) && r.land({r.piece(frame, kPage, 16)}, 1, 16), "a call beside one under way is taken");
        r.core->sync();
        require(!r.land({r.piece(frame, 0, 16)}, 3), "a word whose call is under way was taken for another");
        const std::string after = lands();
        require(after == "after:2 landed:3 value:1 word:1 ", "the record does not count the calls since its last reading by outcome: " + after);
        require(r.word() == 1 && r.word(16) == 0, "a word came before its copies, or the device's work waited for them");
        fake.parked = nullptr;
        require(pump_until([&] { return r.word(16) == 1; }) && r.word() == 2, "a word does not come");
        require(!std::memcmp(r.staged() + 2 * kPage, frame + kPage, kPage) && !std::memcmp(r.staged(), frame + 3 * kPage, 100) && !std::memcmp(r.staged() + kPage, frame, 16), "the pieces are not the frame's bytes");
        // Another device's copies read the same registration, which stays until its last view goes.
        r.frame.reset(), one.hold.reset();
        require(other.land({other.piece(frame, 0, kBytes)}, 1) && other.word() == 1 && !std::memcmp(other.staged(), frame, kBytes), "a frame registered through another device does not land");
        other.frame.reset();
        require(!other.land({{frame, other.stage.get(), 0, 16, other.stage}}, 2), "a frame whose registration went is refused");
    }
    // A word that came serves the next call at once, though the count of the copy that brought it is still to come.
    {
        Rig r(frame, kBytes);
        fake.late_signals = true;
        require(r.land({r.piece(frame, 0, 16)}, 1) && r.word() == 1, "a word whose copy is not counted yet does not come");
        const bool taken = r.land({r.piece(frame + kPage, 0, 16)}, 2);
        fake.late_signals = false;
        require(taken && pump_until([&] { return r.word() == 2; }) && !std::memcmp(r.staged(), frame + kPage, 16), "a word that came was refused to the next call until its copy was counted");
    }
    // The owner of a word puts a later value over one that came: the next call still takes the word, and a failure leaves the later value there.
    {
        Rig r(frame, kBytes);
        auto* const word = reinterpret_cast<std::atomic<uint64_t>*>((uint8_t*)const_cast<void*>(r.words->host_ptr()) + 8);
        for (uint64_t v = 1; v < 9; v += 2) {
            require(r.land({r.piece(frame, 0, 16)}, v) && pump_until([&] { return r.word() == v; }), "a word its owner had moved on was refused to the next call");
            word->store(v + 1);
        }
        const Backend::Piece one = r.piece(frame, 0, 16);
        fake.copies_left = 1;
        require(r.land({one, one}, 1, 16) && r.word(16) == (1 | kFailed) && r.word() == 8, "a failure wrote over a later value of a word that had come");
        fake.copies_left = -1;
    }
    // So does the device's failure where nothing looked at the call since its word came, before its copies are counted.
    {
        Rig r(frame, kBytes);
        r.core->sync();
        fake.late_signals = true;
        require(r.land({r.piece(frame, 0, 16)}, 1) && pump_until([&] { return r.word() == 1; }), "a piece lands");
        reinterpret_cast<std::atomic<uint64_t>*>((uint8_t*)const_cast<void*>(r.words->host_ptr()) + 8)->store(2);
        r.core->copy(*r.stage, 1024, *r.stage, 0, 16);
        const Ticket t = r.core->submit();
        fake.dead = fake.copy_stream.load();
        (void)r.core->done(t), r.core->wait(t);
        fake.dead = nullptr, fake.late_signals = false;
        require(r.word() == 2 && r.throws(), "the device's failure wrote over a later value of a word that had come");
    }
    // Once wait_landings returns, a word may start over from 0, as the expert ring's does.
    {
        Rig r(frame, kBytes);
        auto* const word = reinterpret_cast<std::atomic<uint64_t>*>((uint8_t*)const_cast<void*>(r.words->host_ptr()) + 8);
        require(r.land({r.piece(frame, 0, 16)}, 7), "a piece lands");
        r.core->wait_landings();
        require(r.word() == 7, "wait_landings returned before a call's word came");
        word->store(0);
        require(r.land({r.piece(frame + kPage, 0, 16)}, 1) && pump_until([&] { return r.word() == 1; }) && !std::memcmp(r.staged(), frame + kPage, 16), "a word set back to 0 was refused to the next call");
        r.core->wait_landings();
        word->store(0);
        const Backend::Piece one = r.piece(frame, 0, 16);
        fake.copies_left = 1;
        require(r.land({one, one}, 1, 16) && r.word(16) == (1 | kFailed) && r.word() == 0, "a failure marked a word that had started over");
        fake.copies_left = -1;
    }
    // A copy that fails after it was taken: the words behind it and of the calls queued after it come, and the results that rest on them throw.
    // Its slot and signals are never used again, so they stay with the process.
    {
        const long signals_before = fake.signals;
        {
            Rig r(frame, kBytes);
            fake.parked = fake.copy_stream.load(), fake.fail_copy = true;
            bool ok = true;
            for (size_t at = 8; at < 32; at += 8) ok = ok && r.land({r.piece(frame, 0, 16)}, 1, at);
            require(ok, "a copy that fails late was refused");
            const auto start = std::chrono::steady_clock::now();
            fake.parked = nullptr;
            r.core->wait_landings();
            require(std::chrono::steady_clock::now() - start < std::chrono::seconds(5), "a copy that failed was found only as one that never ends");
            for (size_t at = 8; at < 32; at += 8) require((r.word(at) & ~kFailed) == 1, "wait_landings returned before a call behind a failed copy had its word");
            require(r.throws() && !r.land({r.piece(frame, 0, 16)}, 2), "a copy that failed after it was taken was not noticed");
            require(pump_until([&] { return r.word(8) == 1 && r.word(16) == 1 && r.word(24) == 1; }), "the copies behind a failed one never run");
        }
        signals += fake.signals - signals_before;
    }
    // A wait ends with the calls made before it, though another thread's call made meanwhile is still open.
    {
        Rig r(frame, kBytes);
        require(r.land({r.piece(frame, 0, 16)}, 1) && r.word() == 1, "a piece lands");
        int* const engine = fake.copy_stream;
        fake.parked = engine;
        require(r.land({r.piece(frame, 0, 16)}, 2), "a call under way");
        std::atomic<bool> returned{false}, open{false};
        const long reads = fake.signal_reads;
        std::thread waiter([&] { r.core->wait_landings(), returned = true; });
        // The wait looks at a signal only after it noted the last call before it, and this thread looks at none.
        const bool waits = pump_until([&] { return fake.signal_reads > reads; }) && !returned;
        enqueue(engine, [&] { return open.load(); });
        const bool taken = r.land({r.piece(frame + kPage, kPage, 16)}, 1, 16);
        fake.parked = nullptr;
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!returned && std::chrono::steady_clock::now() < end) std::this_thread::yield();
        const bool ended = returned, first = r.word() == 2, second = r.word(16) == 0;
        open = true;
        waiter.join();
        require(waits && taken && first && second, "the wait returned before its call ended, or the call made meanwhile was refused or not held");
        require(ended, "wait_landings waited for a call made after it");
        require(pump_until([&] { return r.word(16) == 1; }) && !r.throws(), "the call made during a wait does not come");
    }
    // Copies that never end: the wait for them ends too, with the word marked and the device failed.
    {
        Rig r(frame, kBytes);
        require(r.land({r.piece(frame, 0, 16)}, 1) && r.word() == 1, "a piece lands");
        // With no ring back to host memory nothing shows that the device runs, so the limit is the one by the wall clock, shortened here from 120 s.
        const auto limit = std::exchange(backend::CopyRing<FakeApi>::silent_limit, std::chrono::seconds(10));
        // The first call's copies end after 3 s, all but the count of its last, which holds back the second's: the limit starts over where a copy ended, not only where a call did.
        const auto start = std::chrono::steady_clock::now();
        enqueue(fake.copy_stream, [start] { return std::chrono::steady_clock::now() - start > std::chrono::seconds(3); });
        fake.late_signals = true;
        require(r.land({r.piece(frame, 0, 16)}, 2) && r.land({r.piece(frame, 0, 16)}, 2, 16), "a call under way");
        r.core->wait_landings();
        const auto took = std::chrono::steady_clock::now() - start;
        require(r.word() == 2 && r.word(16) == (2 | kFailed) && r.throws(), "a copy that never ends did not fail the device");
        require(took > std::chrono::seconds(12), "copies that still ended were taken for ones that never end");
        fake.late_signals = false;
        backend::CopyRing<FakeApi>::silent_limit = limit;
    }
    // Piece three or the word's first copy fails: the pieces before it end first, then the word says so, and the word can serve no other call by mistake.
    for (const bool by_word : {false, true}) {
        Rig r(frame, kBytes);
        require(r.land({r.piece(frame, 0, 16)}, 1) && r.word() == 1, "a piece lands");
        const Backend::Piece one = r.piece(frame, 0, kPage), two = r.piece(frame + kPage, kPage, kPage);
        fake.copies_left = by_word ? 3 : 2;
        require(r.land({one, two, one}, 2), "a call that issued a copy reports a refusal");
        fake.copies_left = -1;
        require(r.word() == (2 | kFailed) && !std::memcmp(r.staged(), frame, 2 * kPage), "a failed call's word came before the copies under way had ended, or without its mark");
        require(!r.land({one}, 3) && r.word() == (2 | kFailed), "a failed device took another call");
        require(r.throws() && r.throws(), "a failed copy does not throw at each later read");
        require(r.core->pin_frame(nullptr, 0) == nullptr && registrations().held.count(frame) == 1, "a drained failure gave up a registration");
    }
    // The copies cannot be drained: the call before it fails too, and what they touch outlives the caller's handles until the backend goes.
    for (const bool elsewhere : {false, true}) {
        const long host = fake.host, memory_before = fake.memory;
        {
            Rig r(frame, kBytes);
            require(r.land({r.piece(frame, 0, 16)}, 1), "a piece lands");
            int* const stream = fake.copy_stream;
            fake.parked = stream;
            require(r.land({r.piece(frame, 0, kPage)}, 2), "a call under way");
            const std::weak_ptr<Buffer> stage = r.stage, words = r.words;
            if (elsewhere) {
                // The device fails under a submission: the word of a copy under way comes all the same, so nobody waits for ever.
                r.core->sync();
                r.core->copy(*r.stage, 1024, *r.stage, 0, 16);
                const Ticket t = r.core->submit();
                fake.dead = fake.copy_stream.load();
                (void)r.core->done(t), r.core->wait(t);
                fake.dead = nullptr;
            } else {
                fake.copies_left = 1, fake.refuse_sync = true;
                require(r.land({r.piece(frame, 0, 16), r.piece(frame, 16, 16)}, 1, 16) && r.word(16) == (1 | kFailed), "an undrained failure gives no word");
                fake.copies_left = -1, fake.refuse_sync = false;
            }
            require(r.word() == (2 | kFailed), "a call under way when the device failed gets no word");
            r.stage.reset(), r.words.reset(), r.frame.reset();
            require(!stage.expired() && !words.expired() && registrations().held.count(frame) && api_memory(frame, kBytes), "memory a copy may still touch was let go");
            fake.parked = nullptr;
            require(r.throws(), "a failed device does not throw");
        }
        require(fake.host == host && fake.memory == memory_before && !registrations().held.count(frame), "a backend that failed keeps memory");
    }
    // Two pieces of one frame fail undrained: that frame and what its registration keeps stay until the backend goes, and the frame below it, which no copy reads, is unregistered once.
    {
        const std::weak_ptr<int> backing = [&] {
            Rig r(frame, 2 * kPage);
            const BufferPtr upper = r.core->wrap_host(frame + 2 * kPage, 2 * kPage);
            auto pages = std::make_shared<int>(0);
            const std::weak_ptr<int> kept = pages;
            auto hold = std::make_shared<std::pair<std::shared_ptr<int>, BufferPtr>>(std::move(pages), upper);
            const auto piece = [&](size_t at) { return Backend::Piece{frame + 2 * kPage + at, r.stage.get(), at, 16, hold}; };
            fake.copies_left = 2, fake.refuse_sync = true;
            require(r.land({piece(0), piece(kPage), piece(16)}, 1) && r.word() == (1 | kFailed), "an undrained failure gives no word");
            fake.copies_left = -1, fake.refuse_sync = false;
            hold.reset();
            require(!kept.expired(), "the memory under a registration a failed copy may read was let go");
            require(registrations().held.count(frame) == 1, "a failure gave up a registration no copy reads");
            const long calls = fake.pinned_calls;
            r.frame.reset(), r.core->sync();
            require(!registrations().held.count(frame) && fake.pinned_calls == calls + 1, "the frame below a failed copy's was not unregistered once");
            require(registrations().held.count(frame + 2 * kPage) == 1, "a failed copy's registration went before the backend");
            return kept;
        }();
        require(backing.expired() && !registrations().held.count(frame + 2 * kPage), "a backend that went keeps a failed copy's memory");
    }
    // No memory is asked for once a copy runs: a call that fails after its first piece, with another under way, still gives both words.
    {
        Rig r(frame, kBytes);
        require(r.land({r.piece(frame, 0, 16)}, 1), "a piece lands");
        fake.parked = fake.copy_stream.load();
        require(r.land({r.piece(frame, 0, kPage)}, 2), "a call under way");
        const std::vector<Backend::Piece> two{r.piece(frame, 0, 16), r.piece(frame, 16, 16)};
        bool threw = false, taken = false;
        fake.starving = true;
        try {
            taken = r.land(two, 1, 16);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        fake.starving = false, starved = false;
        require(!threw, "land() asked for memory with a copy under way");
        require(taken, "a call beside one under way is taken");
        fake.parked = nullptr;
        require(pump_until([&] { return r.word(16) == 1; }) && r.word() == 2, "a word does not come");
    }
    // One thread lets each word's buffer go as soon as its word is there, while another's calls look at the calls under way.
    {
        Rig r(frame, kBytes);
        std::atomic<bool> stop{false};
        std::atomic<int> missed{0};
        std::thread beside([&] {
            const Backend::Piece one = r.piece(frame, kPage, 16);
            for (uint64_t v = 1; !stop; ++v) {
                missed += !r.core->land(&one, 1, 0, *r.words, 16, v);
                while (r.word(16) != v) pump();
            }
        });
        const Backend::Piece one = r.piece(frame, 0, 16);
        for (int i = 0; i < 2000; ++i) {
            const BufferPtr words = r.core->alloc(64, Memory::host_coherent);
            missed += !r.core->land(&one, 1, 0, *words, 0, 1);
            const auto* const word = reinterpret_cast<const std::atomic<uint64_t>*>(words->host_ptr());
            while (word->load(std::memory_order_acquire) != 1) pump();
        }
        stop = true;
        beside.join();
        require(!missed, "two threads' calls were not all taken");
    }
    // A call fails undrained while the word of the call before it comes: that word keeps its value, also where its owner let the buffer go the moment it came.
    // The wait for copies that never end takes a second, so few rounds spread the delays.
    const int rounds = 10;
    for (int round = 0; round < rounds; ++round) {
        const bool drop = round % 2;
        Rig r(frame, kBytes);
        require(r.land({r.piece(frame, 0, 16)}, 1), "a piece lands");
        int* const stream = fake.copy_stream.load();
        fake.parked = stream;
        require(r.land(std::vector<Backend::Piece>(32768, r.piece(frame, 0, 16)), 2), "a call under way");
        Buffer& words = *r.words;
        auto* const word = reinterpret_cast<std::atomic<uint64_t>*>((uint8_t*)const_cast<void*>(words.host_ptr()) + 8);
        const long refused = fake.refused_syncs;
        // The device stores the word of the call under way while the failure is handled, a little later each round.
        std::thread device([&, held = drop ? std::move(r.words) : BufferPtr()]() mutable {
            while (fake.refused_syncs == refused) std::this_thread::yield();
            for (volatile int i = 0; i < round * (160000 / rounds); ++i) {}
            word->store(2, std::memory_order_release);
            held.reset();
        });
        const Backend::Piece one = r.piece(frame, 0, 16);
        const Backend::Piece two[2] = {one, one};
        fake.copies_left = 1, fake.refuse_sync = true;
        require(r.core->land(two, 2, 0, words, 16, 1), "a call that issued a copy reports a refusal");
        fake.copies_left = -1, fake.refuse_sync = false;
        device.join();
        if (!drop) require(word->load() == 2, "a failure overwrote a word that had come");
        fake.parked = nullptr;
        require(pump_until([&] { return queue_empty(stream); }), "the copies under way do not end");
    }
    // A driver stops every queue of the process as a backend's first copy is under way, past the limits: the start waits it out and says once what it waits for.
    {
        const std::string stop = "its driver keeps its queues stopped";
        Noted noted;
        bool landed = false;
        std::string why;
        fake.stop_at_copy = true;
        std::thread driver([] {
            while (!fake.halted) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::this_thread::sleep_for(std::chrono::seconds(13)), fake.halted = false;
        });
        try {
            Rig r(frame, kBytes);
            landed = !fake.halted && r.land({r.piece(frame, 0, 16)}, 1) && pump_until([&] { return r.word() == 1; });
        } catch (const std::exception& e) {
            why = e.what();
        }
        driver.join();
        require(landed, "a stop of the device's queues that ended by itself ended the start, or its copies: " + why);
        require(std::count_if(noted.lines.begin(), noted.lines.end(), [&](const std::string& l) { return l.find(stop) != std::string::npos; }) == 1, "a long stop at the start is not told once:" + noted.all());
    }
    // An engine that ends no copy while the device's stream runs is told as a dead one, whose slots and signal stay as its copy may still run.
    {
        const long signals_before = fake.signals, streams_before = fake.streams, held = fake.engines_held;
        Noted noted;
        std::string why;
        fake.dead_engines = ~0u;
        const auto start = std::chrono::steady_clock::now();
        try {
            Rig r(frame, kBytes);
        } catch (const std::exception& e) {
            why = e.what();
        }
        const auto took = std::chrono::steady_clock::now() - start;
        fake.dead_engines = 0;
        pump();
        require(why.find("did not end while the device ran other work for 10 s") != std::string::npos, "a dead copy engine is not told at the start: " + why);
        require(took > std::chrono::seconds(10) && took < std::chrono::seconds(60), "a dead copy engine is told too early or too late");
        require(noted.lines.empty(), "a dead copy engine is taken for a stop:" + noted.all());
        signals += fake.signals - signals_before, streams += fake.streams - streams_before, fake.engines_held = held;
    }
    // A device that runs nothing at all ends the start at its limit, shortened here from 120 s, with a text of its own that is told before the throw.
    {
        const long signals_before = fake.signals, streams_before = fake.streams, held = fake.engines_held;
        const std::string silent = "the device ran nothing for 3 s at the start";
        const auto limit = std::exchange(backend::CopyRing<FakeApi>::silent_limit, std::chrono::seconds(3));
        Noted noted;
        std::string why;
        fake.stop_at_copy = true;
        try {
            Rig r(frame, kBytes);
        } catch (const std::exception& e) {
            why = e.what();
        }
        backend::CopyRing<FakeApi>::silent_limit = limit;
        fake.halted = false;
        pump();
        require(why.find(silent) != std::string::npos, "a device that runs nothing is not told at the start's limit: " + why);
        require(noted.lines.size() == 1 && noted.lines[0].find(silent) != std::string::npos, "a device that runs nothing is not told once before the start ends:" + noted.all());
        signals += fake.signals - signals_before, streams += fake.streams - streams_before, fake.engines_held = held;
    }
    // A backend that goes with copies under way ends them first.
    {
        Rig r(frame, kBytes);
        require(r.land({r.piece(frame, 0, kBytes)}, 1), "a piece lands");
    }
    require(fake.streams == streams && fake.signals == signals, "a landing stream or signal outlived its backend");
    fake.deferred = false;
}

// A copy back that fails after its call was taken: the ticket behind it comes, and copies_failed and the host's wait tell it for the backend's life.
// Its slots and signals stay with the process, counted while no other backend lives, whose thread frees what was dropped before at any time.
template <typename Require>
void copy_back_checks(Require require) {
    {
        // Landings on an engine and copies back by a kernel, as where the engine refuses that direction: the stream beside is made first, so it is among those that wait.
        BackendPtr own = make_core();
        format::ReadQueue reads;
        ExpertTier tier(4096, 1, 0, [] { return std::optional<size_t>(size_t(1) << 30); }, reads);
        ExpertSlots c;
        c.tier = &tier, c.tier_layer = tier.add_layer(1, 1, c.shape(), {}, {});
        fake.refuse_engine = true, fake.high_waits = 0;
        own->ready_frames(c);
        fake.refuse_engine = false;
        require(own->lands() && fake.high_waits == 2 && !fake.high_apart.load(), "copies back by a kernel beside an engine's landings were not kept clear of both streams that wait");
    }
    for (const bool engines : {true, false}) {
        fake.engines = engines;
        const long signals = fake.signals, host = fake.host;
        BackendPtr own = make_core();
        format::ReadQueue reads;
        ExpertTier tier(4096, 1, 0, [] { return std::optional<size_t>(size_t(1) << 30); }, reads);
        tier.add_layer(1, 1, ExpertShape({64, 0, 0}), {}, {});
        const size_t stride = 256;
        std::vector<uint8_t> frame(4 * stride, 0xee);
        FakeApi::check(FakeApi::host_register(frame.data(), frame.size()), "host_register");   // as a tier's frames are
        const std::shared_ptr<void> held(frame.data(), [](void* p) { (void)FakeApi::host_unregister(p); });
        BufferPtr dst = own->alloc(stride, Memory::device), words = own->alloc(sizeof(uint64_t), Memory::host_coherent);
        const auto word = [&] { return reinterpret_cast<const std::atomic<uint64_t>*>(words->host_ptr())->load(); };
        ExpertSlots c;
        c.slots = 1, c.tier = &tier, c.stack[0].dst = dst.get(), c.stack[0].stride = stride;
        c.tier_layer = tier.add_layer(1, 1, c.shape(), {}, {});
        const size_t alone = fake.high_waits;
        own->ready_frames(c);
        require(engines || (alone == 1 && fake.high_waits == 2 && fake.high_apart && fake.high_apart != fake.high), "the copies back by a kernel were not asked for a stream beside the landings' and clear of both streams that wait");
        own->wait(own->submit());
        const uint32_t slot = 0;
        uint8_t* const to = frame.data();
        const ExpertShape shape = c.shape();
        const ExpertShape* const as = &shape;
        const auto wave = [&](uint64_t seq) { return own->queue_expert_slots(c, &slot, &to, &as, 1, own->last_ticket()) && own->ticket_expert_slots(*words, 0, seq); };
        fake.deferred = true;
        bool came = wave(1) && pump_until([&] { return word() == 1; });
        require(came && !own->copies_failed(), "a copy back that landed is told as failed");
        // Each ticket's call waits for the copies of the one before, so their last signals come back to the ring too.
        long made = 0;
        for (uint64_t seq = 2; seq < 100; ++seq) {
            came = came && wave(seq);
            came = came && pump_until([&] { return word() == seq; });
            if (seq == 10) made = fake.signals;
        }
        require(came && fake.signals == made, "copies back keep a signal of each wave");
        // A copy kernel fails only with its device, so a copy that fails after it was taken is an engine's.
        if (!engines) {
            const auto record = own->take_kernel_paths().lands;
            require(record.count("by_kernel") && record.at("by_kernel") == 2 * 99, "the copies back by a kernel and the calls of their words were not counted");
            dst.reset(), words.reset(), own.reset();
            fake.deferred = false;
            require(fake.signals == signals && fake.host == host, "a ring that copies by a kernel kept its slots or signals");
            continue;
        }
        frame.assign(frame.size(), 0xee);
        int* const queue = fake.copy_stream;
        fake.parked = queue, fake.fail_copy = true;
        require(wave(100), "a copy back that fails late was refused");
        fake.parked = nullptr;
        bool waited = false, threw = false;
        try {
            own->wait_expert_slots();
        } catch (const std::runtime_error&) {
            waited = true;
        }
        require((word() & ~Backend::kLandFailed) == 100 && frame[0] == 0xee, "the ticket behind a copy that failed late did not come, or the copy moved bytes");
        require(pump_until([&] { return word() == 100; }), "the copies behind one that failed late never run");
        require(!wave(101) && word() != 101, "copies back were taken after one failed");
        try {
            own->raise(own->submit());
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(waited && own->copies_failed() && own->copies_failed() && threw, "a copy back that failed late is not told, or left its device sound");
        dst.reset(), words.reset(), own.reset();
        fake.deferred = false;
        require(fake.signals > signals && fake.host == host + 1, "a failed copy's slots or signals went with the backend");
        fake.signals = signals, fake.host = host;
    }
    fake.engines = true;
}

// A copy ring that closes or changes its stream keeps every call that may wait on a stream out of a group's flush, as any free does (issue 3158).
template <typename Require>
void ring_fence_checks(Require require) {
    using Ring = CopyRing<FakeApi>;
    const FakeApi::Device device = FakeApi::device(0);
    const FakeApi::Function kernel = [] {
        std::lock_guard<std::mutex> lock(fake.functions_m);
        return fake.functions[current_device].insert("llmx_copy_beside").first->c_str();
    }();
    FakeApi::Stream work = nullptr;
    require(!FakeApi::stream_create(&work), "a stream of the device's own");
    const long host = fake.host, memory = fake.memory, streams = fake.streams, signals = fake.signals;
    const auto keeps_out = [&](const std::string& what, const std::function<void()>& act) {
        fake.past_gate = 0;
        std::atomic<bool> done{false};
        sum_fence().gate_enter(), gate_fence().gate_enter();
        fake.gated = true;
        std::thread other([&] { act(), done = true; });
        std::this_thread::sleep_for(std::chrono::milliseconds(100));   // the call is at its fence by now
        const bool early = done;
        fake.gated = false;
        gate_fence().gate_leave(), sum_fence().gate_leave();
        other.join();
        require(!early && !fake.past_gate, what + " waits for a group's flush under way (" + std::to_string(fake.past_gate) + " calls went past it)");
    };
    {
        Ring ring;
        fake.engines = true, fake.refuse_engine = true;
        keeps_out("a ring whose engine refuses its first copy", [&] { require(!ring.open(device, false, work), "a refused engine opened a ring"); });
        fake.refuse_engine = false;
    }
    fake.engines = false;
    {
        Ring ring;
        fake.refuse_copy_kernel = true;
        keeps_out("a ring whose copy kernel is refused", [&] { require(!ring.open(device, false, kernel, {work}), "a refused kernel opened a ring"); });
        fake.refuse_copy_kernel = false;
    }
    {
        Ring ring;
        require(ring.open(device, false, kernel, {work}), "a ring without an engine opens");
        keeps_out("a ring that moves to another stream", [&] { ring.move({}); });
        require((bool)ring, "a ring that moved is open");
        fake.held_up = true;
        keeps_out("a ring that finds no stream to move to", [&] { ring.move({}); });
        fake.held_up = false;
        require(!ring && ring.held_up(), "a ring with no stream clear of the waits is shut");
    }
    fake.engines = true;
    require(fake.host == host && fake.memory == memory && fake.streams == streams && fake.signals == signals, "a ring that closed kept memory, a stream or a signal");
    (void)FakeApi::stream_destroy(work);
}

// A ring that closes leaves no call listed, so a look after it reads no signal that went (issue 3167).
template <typename Require>
void closed_ring_checks(Require require) {
    constexpr size_t kPage = 4096, kBytes = 2 * CopyRing<FakeApi>::kPiece;
    std::vector<uint8_t> memory(kBytes + 2 * kPage, 7);
    uint8_t* const at = memory.data() + kPage;
    fake.deferred = true;
    // The backend goes with a guess under way, which ends while the ring is waited for or, `never`, does not; the look is the expert reader's, which runs until its ring stops.
    for (const bool never : {false, true}) {
        BackendPtr core = make_core();
        Backend* const b = core.get();
        BufferPtr frame = core->wrap_host(at, kBytes), stage = core->alloc(kBytes, Memory::device), words = core->alloc(64, Memory::host_coherent);
        core->sync();
        const Backend::Piece first{at, stage.get(), 0, 16, frame}, all{at, stage.get(), 0, kBytes, frame};
        require(core->land(&first, 1, 0, *words, 8, 1) && pump_until([&] { return reinterpret_cast<const std::atomic<uint64_t>*>((const uint8_t*)words->host_ptr() + 8)->load() == 1; }), "a piece lands");
        core->wait_landings();
        int* const engine = fake.copy_stream;
        fake.parked = engine;
        const Backend::BehindPtr guess = core->copy_behind(&all, 1, 0, false);
        require(guess && guess->under_way, "a guess is under way");
        const long ended = fake.ended_reads;
        bool looked = false, left = true;
        fake.destroying = [&] { left = b->copies_go_on(), looked = true; };
        // The look before the wait reads a few signals, so the tenth is one of the wait's own, however slow the host is.
        if (!never) fake.frees_at = fake.signal_reads + 10;
        core.reset();
        const std::string when = never ? "a copy that never ended: " : "a copy that ended while the ring was waited for: ";
        require(looked && !left && fake.ended_reads == ended, when + "a look after the ring closed read " + std::to_string(fake.ended_reads - ended) + " destroyed signals, or found a copy listed");
        require(guess->look().state == (never ? Backend::BehindAt::State::failed : Backend::BehindAt::State::landed), when + "its state was not told");
        fake.parked = nullptr;
        require(pump_until([&] { return queue_empty(engine); }), when + "the engine's queue does not empty");
    }
    // A ring that finds no stream to move to closes after a call another thread made while the move waited for those before it.
    {
        fake.engines = false;
        BackendPtr core = make_core();
        BufferPtr frame = core->wrap_host(at, kBytes), stage = core->alloc(kBytes, Memory::device), words = core->alloc(64, Memory::host_coherent);
        core->sync();
        const Backend::Piece one{at, stage.get(), 0, 16, frame};
        const auto word = [&](size_t i) { return reinterpret_cast<const std::atomic<uint64_t>*>((const uint8_t*)words->host_ptr() + i)->load(); };
        format::ReadQueue reads_queue;
        ExpertTier tier(4096, 1, 0, [] { return std::optional<size_t>(size_t(1) << 30); }, reads_queue);
        ExpertSlots c;
        c.tier = &tier, c.tier_layer = tier.add_layer(1, 1, c.shape(), {}, {});
        require(core->land(&one, 1, 0, *words, 8, 1) && pump_until([&] { return word(8) == 1; }), "a piece lands by the kernel");
        core->wait_landings();
        int* const ring = fake.copy_stream;
        std::atomic<bool> open{false};
        fake.parked = ring;
        require(core->land(&one, 1, 0, *words, 8, 2), "a call under way");
        const long ended = fake.ended_reads;
        fake.held_up = true;
        const long reads = fake.signal_reads;
        std::thread mover([&] { core->ready_frames(c); });
        require(pump_until([&] { return fake.signal_reads > reads; }), "the move waits for the call under way");
        enqueue(ring, [&] { return open.load(); });
        require(core->land(&one, 1, 0, *words, 16, 1), "a call made meanwhile is taken");
        fake.parked = nullptr;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));   // the move holds the calls and waits for the ring by now
        open = true;
        mover.join();
        const bool left = core->copies_go_on();
        require(!left && fake.ended_reads == ended, "a look after the ring found no stream read " + std::to_string(fake.ended_reads - ended) + " destroyed signals");
        require(word(8) == 2 && word(16) == 1, "a call made before the ring closed did not land");
        fake.held_up = false, fake.engines = true;
        core.reset();
    }
    fake.deferred = false;
}

// Copies of a running backend while the driver stops every queue of the process, or while a copy engine is dead: the first is waited out, the second told by the copies the other direction's engine still ends.
template <typename Require>
void quiet_copy_checks(Require require) {
    using std::chrono::seconds;
    using Clock = std::chrono::steady_clock;
    constexpr size_t kPage = 4096, kStride = 256;
    constexpr uint32_t kBack = 1, kThere = 2;   // the ids FakeApi::copy_engine gives
    constexpr uint64_t kFailed = Backend::kLandFailed;
    const std::string dead = "while the device ran other copies", silent = "within the longest wait for a stopped device", stop = "keeps the device's queues stopped";
    std::vector<uint8_t> memory(4 * kPage);
    for (size_t i = 0; i < memory.size(); ++i) memory[i] = uint8_t(i * 7 + i / 251);
    // A backend with a ring a direction, one word of the landings, one of the copies back.
    struct Both {
        BackendPtr core = make_core();
        format::ReadQueue reads;
        ExpertTier tier{4096, 1, 0, [] { return std::optional<size_t>(size_t(1) << 30); }, reads};
        std::vector<uint8_t> back = std::vector<uint8_t>(4 * kStride, 0xee);
        std::shared_ptr<void> held;
        BufferPtr frame, stage, slot, words;
        ExpertSlots c;
        Both(uint8_t* m, size_t n) {
            FakeApi::check(FakeApi::host_register(back.data(), back.size()), "host_register");
            held = std::shared_ptr<void>(back.data(), [](void* p) { (void)FakeApi::host_unregister(p); });
            frame = core->wrap_host(m, n), stage = core->alloc(n, Memory::device), slot = core->alloc(kStride, Memory::device), words = core->alloc(64, Memory::host_coherent);
            c.slots = 1, c.tier = &tier, c.stack[0].dst = slot.get(), c.stack[0].stride = kStride;
            c.tier_layer = tier.add_layer(1, 1, c.shape(), {}, {});
            core->ready_frames(c);
            core->sync();
        }
        ~Both() { words.reset(), slot.reset(), stage.reset(), frame.reset(), core.reset(); }
        bool land(const uint8_t* from, size_t pieces, uint64_t value, size_t at = 8) {
            const std::vector<Backend::Piece> p(pieces, Backend::Piece{from, stage.get(), 0, 16, frame});
            return core->land(p.data(), p.size(), 0, *words, at, value);
        }
        // Behind no ticket, as land() asks: the last one may be a submission another thread just made, which has not ended.
        bool copy_back(uint64_t value, size_t word_at = 16) {
            const uint32_t at = 0;
            uint8_t* const to = back.data();
            const ExpertShape shape = c.shape();
            const ExpertShape* const as = &shape;
            return core->queue_expert_slots(c, &at, &to, &as, 1, 0) && core->ticket_expert_slots(*words, word_at, value);
        }
        uint64_t word(size_t at) const { return reinterpret_cast<const std::atomic<uint64_t>*>((const uint8_t*)words->host_ptr() + at)->load(std::memory_order_acquire); }
        // Why the device is taken for failed, or nothing.
        std::string why() {
            try {
                core->raise(core->submit());
            } catch (const std::runtime_error& e) {
                return e.what();
            }
            return {};
        }
        void wait() {
            core->wait_landings();
            try {
                core->wait_expert_slots();
            } catch (const std::runtime_error&) {}
        }
        // Looks at the copies as the expert ring's reader does, for `how_long`.
        void look(Clock::duration how_long) {
            for (const auto end = Clock::now() + how_long; Clock::now() < end; std::this_thread::sleep_for(std::chrono::milliseconds(1))) core->copies_go_on();
        }
    };
    const auto has = [](const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; };
    fake.deferred = true;
    // The calls a stop is asked for at least, however long the sleeps between them: a backend that took each for a copy that ended would count at most 100 ms for it and fail past 10 s.
    constexpr size_t kEnough = 130;
    // Every queue stops for 13 s under a landing or a copy back: nothing fails, its word comes, and one line says what is waited for.
    // Another thread asks for calls the other way all the while, as the expert ring's reader does, copies back or landings of runs (CopyRing::copy_rows): a call that is made shows no device that runs, whichever signal counts its copies.
    for (const uint32_t under : {kThere, kBack}) {
        const std::string where = under == kThere ? "a stop of 13 s under a landing" : "a stop of 13 s under a copy back";
        Both r(memory.data(), memory.size());
        BufferPtr many = r.core->alloc(CopyRing<FakeApi>::kCalls * sizeof(uint64_t), Memory::host_coherent);
        const Backend::Piece runs{memory.data(), r.stage.get(), 0, 16, r.frame, 4, 8};
        // A slow machine's sleeps last this long too.
        const std::chrono::milliseconds pause(under == kThere ? 80 : 150);
        size_t calls = 0;
        Clock::duration longest{};
        Noted noted;
        fake.halted = true;
        const bool taken = under == kThere ? r.land(memory.data(), 1, 1) : r.copy_back(1);
        bool asked = true;
        const auto start = Clock::now();
        std::thread driver([&] {
            const auto end = start + seconds(13);
            try {
                // Two calls each or one, so all of them fit CopyRing::kCalls.
                for (; asked && (Clock::now() < end || calls < kEnough); ++calls) {
                    const auto t = Clock::now();
                    asked = under == kThere ? r.copy_back(calls + 1) : r.core->land(&runs, 1, 0, *many, sizeof(uint64_t) * calls, 1);
                    longest = std::max(longest, Clock::now() - t);
                    std::this_thread::sleep_for(pause);
                }
            } catch (const std::exception&) {
                asked = false;
            }
            std::this_thread::sleep_until(end), fake.halted = false;
        });
        r.wait();
        const std::string why = r.why();
        driver.join();
        const auto ms = [](Clock::duration d) { return std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(d).count()) + " ms"; };
        require(taken && why.empty(), where + " failed the device: " + why);
        require(asked && calls >= kEnough, where + " refused a call the other way: " + std::to_string(calls) + " in " + ms(Clock::now() - start) + ", the longest of them " + ms(longest));
        const auto* const words = reinterpret_cast<const std::atomic<uint64_t>*>(many->host_ptr());
        require(under == kThere || pump_until([&] { return std::all_of(words, words + calls, [](const auto& w) { return w.load() == 1; }); }), where + " kept the word of a landing of runs");
        require(r.word(under == kThere ? 8 : 16) == 1, where + " kept its word");
        require(std::count_if(noted.lines.begin(), noted.lines.end(), [&](const std::string& l) { return has(l, stop); }) == 1, where + " is not told once:" + noted.all());
        require(r.land(memory.data(), 1, 1000) && r.copy_back(1000) && pump_until([&] { return r.word(8) == 1000 && r.word(16) == 1000; }) && r.why().empty(), where + " left a direction that copies no more");
    }
    // One engine ends nothing while the other still copies: told after 10 s of that, as a dead one and not as a stop.
    for (const uint32_t id : {kThere, kBack}) {
        const long signals = fake.signals, host = fake.host;
        const std::string where = "a dead engine " + std::to_string(id);
        {
            Both r(memory.data(), memory.size());
            Noted noted;
            fake.dead_engines = id;
            const auto start = Clock::now();
            const bool taken = id == kThere ? r.land(memory.data(), 1, 1) : r.copy_back(1);
            // The reader's looks alone find a dead engine under a landing, with no host in a wait that looks too.
            if (id == kThere)
                while (!(r.word(8) & kFailed) && Clock::now() - start < seconds(60)) r.look(std::chrono::milliseconds(20));
            r.wait();
            const auto took = Clock::now() - start;
            const std::string why = r.why();
            require(taken && has(why, dead), where + " is not told as one: " + why);
            require(took > seconds(10) && took < seconds(60), where + " is told too early or too late");
            require(!noted.has(stop), where + " is taken for a stop:" + noted.all());
            // The engine lives again before the backend goes, so every copy ends and nothing has to stay.
            fake.dead_engines = 0;
            pump();
        }
        require(fake.signals == signals && fake.host == host, where + " that lived again kept a signal or a slot past its backend");
    }
    // The runs of a queued copy never end while both rings' own engines do: they count on a signal of their own, and stand still like any other copy.
    {
        Both r(memory.data(), memory.size());
        const Backend::Piece runs{memory.data(), r.stage.get(), 0, 16, r.frame, 4, 8};
        fake.parked = &fake.rows_queue;
        const auto start = Clock::now();
        const Backend::BehindPtr b = r.core->copy_behind(&runs, 1, 0, true);
        while (b && r.core->copy_at(b).state != Backend::BehindAt::State::failed && Clock::now() - start < seconds(60)) r.look(std::chrono::milliseconds(20));
        const auto took = Clock::now() - start;
        const std::string why = r.why();
        require(b && has(why, dead), "runs that never end are not told as a dead engine: " + why);
        require(took > seconds(10) && took < seconds(60), "runs that never end are told too early or too late");
        fake.parked = nullptr;
        require(pump_until([&] { return queue_empty(&fake.rows_queue); }), "the runs did not end after all");
    }
    // Neither engine ends a copy, so nothing shows whether the device runs: told at the limit by the wall clock, shortened here from 120 s, with a text that claims neither.
    {
        const long signals = fake.signals, host = fake.host;
        const auto limit = std::exchange(backend::CopyRing<FakeApi>::silent_limit, seconds(3));
        {
            Both r(memory.data(), memory.size());
            fake.dead_engines = kThere | kBack;
            const auto start = Clock::now();
            const bool taken = r.land(memory.data(), 1, 1);
            r.wait();
            const auto took = Clock::now() - start;
            const std::string why = r.why();
            require(taken && has(why, silent) && !has(why, dead), "two dead engines are not told at the limit by the wall clock: " + why);
            require(took > seconds(3) && took < seconds(9), "two dead engines are told too early or too late");
            fake.dead_engines = 0;
            pump();
        }
        backend::CopyRing<FakeApi>::silent_limit = limit;
        require(fake.signals == signals && fake.host == host, "two dead engines that lived again kept a signal or a slot past their backend");
    }
    // A landing of five copies of 3.5 s each goes on for longer than the limit while the other engine runs: each copy that ends starts the limit over.
    {
        Both r(memory.data(), memory.size());
        fake.slow_engines = kThere;
        const auto start = Clock::now();
        const bool taken = r.land(memory.data(), 4, 1);
        r.wait();
        const auto took = Clock::now() - start;
        fake.slow_engines = 0;
        const std::string why = r.why();
        require(taken && why.empty() && r.word(8) == 1, "a long landing that moved was given up: " + why);
        require(took > seconds(16), "the long landing was none");
    }
    // A copy that shows whether the device runs is under way as a landing puts its word's value beside it, which comes unchanged, and the results wait for none of it.
    {
        Both r(memory.data(), memory.size());
        fake.dead_engines = kBack;
        int* const there = [&] {
            std::lock_guard<std::mutex> lock(fake.ranges_m);
            return fake.engine_queues.at(4 + kThere).get();   // the first device's (FakeApi::engine_copy)
        }();
        fake.parked = there;
        const bool taken = r.copy_back(1);
        const long copies = fake.engine_copies;
        const auto end = Clock::now() + seconds(8);
        std::string early;
        while (early.empty() && fake.engine_copies == copies && Clock::now() < end) early = r.why(), std::this_thread::sleep_for(std::chrono::milliseconds(1));
        early += r.why();
        const bool shown = fake.engine_copies == copies + 1 && !queue_empty(there);
        const bool landed = r.land(memory.data(), 1, 0x1234567);
        fake.parked = nullptr;
        const bool came = pump_until([&] { return r.word(8) != 0; });
        require(taken && shown && early.empty(), "no copy went the other way to show whether the device runs: " + early);
        require(landed && came && r.word(8) == 0x1234567, "a landing beside a copy that shows whether the device runs got another value");
        fake.dead_engines = 0;
        r.wait();
        require(r.why().empty() && r.word(16) == 1, "a copy back that went on after 1 s failed the device");
    }
    // A backend that goes with such a copy under way ends it first and leaves no signal or slot.
    {
        const long signals = fake.signals, host = fake.host;
        std::thread driver;
        bool taken = false, shown = false;
        {
            Both r(memory.data(), memory.size());
            fake.halted = true;
            taken = r.land(memory.data(), 1, 1);
            const long copies = fake.engine_copies;
            for (const auto end = Clock::now() + seconds(8); fake.engine_copies == copies && Clock::now() < end;) r.look(std::chrono::milliseconds(1));
            shown = fake.engine_copies == copies + 1;
            driver = std::thread([] { std::this_thread::sleep_for(std::chrono::milliseconds(300)), fake.halted = false; });
        }
        driver.join();
        require(taken && shown, "no copy went back to show whether the device runs");
        require(fake.signals == signals && fake.host == host, "a copy that shows whether the device runs kept a signal or a slot past its backend");
    }
    // A ring that copies by the kernel moves to another stream while a stop of 13 s holds a call another thread made meanwhile: the move waits the stop out.
    {
        fake.engines = false;
        BackendPtr core = make_core();
        BufferPtr frame = core->wrap_host(memory.data(), memory.size()), stage = core->alloc(4096, Memory::device), words = core->alloc(64, Memory::host_coherent);
        core->sync();
        const Backend::Piece one{memory.data(), stage.get(), 0, 16, frame};
        const auto word = [&](size_t i) { return reinterpret_cast<const std::atomic<uint64_t>*>((const uint8_t*)words->host_ptr() + i)->load(); };
        format::ReadQueue reads_queue;
        ExpertTier tier(4096, 1, 0, [] { return std::optional<size_t>(size_t(1) << 30); }, reads_queue);
        ExpertSlots c;
        c.tier = &tier, c.tier_layer = tier.add_layer(1, 1, c.shape(), {}, {});
        bool taken = core->land(&one, 1, 0, *words, 8, 1) && pump_until([&] { return word(8) == 1; });
        core->wait_landings();
        int* const ring = fake.copy_stream;
        std::atomic<bool> open{false};
        fake.parked = ring;
        taken = taken && core->land(&one, 1, 0, *words, 8, 2);
        // The mover's own looks are counted, as the expert ring's reader looks at the copies before the move has begun.
        const long reads = fake.marked_reads;
        std::string why;
        std::thread mover([&] {
            marked_thread = true;
            try {
                core->ready_frames(c);
            } catch (const std::exception& e) {
                why = e.what();
            }
        });
        taken = pump_until([&] { return fake.marked_reads > reads; }) && taken;
        enqueue(ring, [&] { return open.load(); });
        taken = core->land(&one, 1, 0, *words, 16, 1) && taken;
        fake.parked = nullptr;
        taken = pump_until([&] { return word(8) == 2; }) && taken;   // the calls the move knew of have ended, so it waits for the ring's last copy
        fake.halted = true;
        taken = !queue_empty(ring) && taken, open = true;   // the look takes the queues' lock, so no queue runs past it
        std::this_thread::sleep_for(seconds(13)), fake.halted = false;
        mover.join();
        try {
            core->raise(core->submit());
        } catch (const std::exception& e) {
            why += e.what();
        }
        require(taken && why.empty() && pump_until([&] { return word(8) == 2 && word(16) == 1; }), "a stop of 13 s ended the move of a ring to another stream: " + why);
        core.reset();
        fake.engines = true;
    }
    // A thread that joins a backend to a group, whose stream has both rings of the backend move where a kernel copies.
    struct Join {
        std::unique_ptr<GpuBackend<FakeApi>> peer = make_core(1);
        int* const peers = fake.copy_stream;   // the stream of the peer's own ring, whose opening copies on it
        std::atomic<bool> done{false};
        std::string why;
        std::thread mover;
        explicit Join(Both& r) : mover([this, &r] {
            marked_thread = true;
            try {
                const GpuCollective<FakeApi> group({static_cast<GpuBackend<FakeApi>*>(r.core.get()), peer.get()}, 16, 520, {GroupTransport::peer_writes});
            } catch (const std::exception& e) {
                why = e.what();
            }
            done = true;
        }) {}
        ~Join() { mover.join(); }
        bool ends(seconds within) const {
            for (const auto end = Clock::now() + within; !done && Clock::now() < end;) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return done;
        }
    };
    // So many looks of the mover that it waits for the parked call, past its looks at a ring with none.
    const auto waits = [](long reads) { return pump_until([reads] { return fake.marked_reads > reads + 50; }); };
    fake.engines = false;
    // A call made as a move waits never ends: it is told by the copies back, which show that the device runs, and not by the wall clock, shortened here from 120 s to 20 s.
    {
        std::string why;
        bool taken = false, ended = false;
        Clock::duration took{};
        const auto limit = std::exchange(backend::CopyRing<FakeApi>::silent_limit, seconds(20));
        {
            Both r(memory.data(), memory.size());
            taken = r.land(memory.data(), 1, 1), r.wait();
            int* const there = fake.copy_stream;
            std::atomic<bool> lives{false};
            fake.parked = there;
            taken = r.land(memory.data(), 1, 2) && taken;
            const long reads = fake.marked_reads;
            {
                Join join(r);
                taken = waits(reads) && taken;
                enqueue(there, [&lives] { return lives.load(); });
                taken = r.land(memory.data(), 1, 1, 24) && taken;
                const auto start = Clock::now();
                fake.parked = nullptr;
                ended = join.ends(seconds(60)), took = Clock::now() - start;
                if (ended) why = join.why;
                lives = true, pump();
            }
        }
        backend::CopyRing<FakeApi>::silent_limit = limit;
        require(taken && ended && has(why, dead), "a call made as its ring moves, whose copy never ends, is not told by the copies the other way: " + why);
        require(took > seconds(10) && took < seconds(16), "a dead copy under a ring that moves is told too early or too late");
    }
    // Copies asked for without a pause for 3 s while a ring that moves waits for a call: none is held up, the move turns each away and counts it, and it ends once the call does.
    for (const bool back : {false, true}) {
        const std::string what = back ? "copies back" : "landings";
        std::atomic<bool> lives{false};
        Both r(memory.data(), memory.size());
        const auto go = [&](uint64_t value, size_t at) { return back ? r.copy_back(value, at) : r.land(memory.data(), 1, value, at); };
        bool taken = go(1, 24);
        r.wait();
        int* const ring = fake.copy_stream;
        fake.parked = ring;
        taken = go(2, 24) && taken;
        (void)r.core->take_kernel_paths();
        const long reads = fake.marked_reads;
        std::string why;
        Clock::duration longest{};
        uint64_t value = 1;
        size_t asked = 0, away = 0;
        bool turns = false, ended = false;
        const auto counted = [&] {
            const auto lands = r.core->take_kernel_paths().lands;
            const auto n = lands.find("moving");
            return n == lands.end() ? size_t(0) : size_t(n->second);
        };
        const auto ask = [&] {
            const auto from = Clock::now();
            (void)go(value++, 40);
            longest = std::max<Clock::duration>(longest, Clock::now() - from);
        };
        {
            Join join(r);
            taken = waits(reads) && taken;
            enqueue(ring, [&lives] { return lives.load(); });
            taken = go(1, 32) && taken;
            fake.parked = nullptr;
            // The move turns calls away once it has seen the one that lives, for which it needs the lock that calls without a pause hardly leave it.
            for (const auto end = Clock::now() + seconds(10); !turns && Clock::now() < end; std::this_thread::sleep_for(std::chrono::milliseconds(1))) ask(), turns = counted() != 0;
            for (const auto end = Clock::now() + seconds(3); Clock::now() < end; ++asked) ask();
            away = counted();
            lives = true;
            for (const auto end = Clock::now() + seconds(20); !join.done && Clock::now() < end;) ask();
            ended = join.done;
        }
        taken = pump_until([&] { return go(value, 48); }) && pump_until([&] { return r.word(48) == value; }) && taken;
        why = r.why();
        require(taken && ended && why.empty(), what + " asked for without a pause keep their ring from moving, or it copies no more: " + why);
        require(longest < std::chrono::milliseconds(1500), what + " are held up while their ring moves");
        require(turns && asked && away == asked, what + " a moving ring turned away are not counted: " + std::to_string(away) + " of " + std::to_string(asked));
    }
    // The copies back stand still as the ring to the device moves: it moves at once, though its short copies, of 50 ms here, are what shows that the device runs.
    {
        Both r(memory.data(), memory.size());
        bool taken = r.land(memory.data(), 1, 1);
        r.wait();
        int* const there = fake.copy_stream;
        taken = r.copy_back(1) && taken;
        r.wait();
        int* const back = fake.copy_stream;
        std::atomic<bool> lives{false}, stop{false};
        enqueue(back, [&lives] { return lives.load(); });
        taken = r.copy_back(2) && taken;
        fake.parked = there;
        // Whoever reads results looks at both directions, where the expert ring's reader looks at the copies back only once a landing stands still.
        std::string why;
        for (const auto end = Clock::now() + seconds(5); why.empty() && fake.copy_stream != there && Clock::now() < end; std::this_thread::sleep_for(std::chrono::milliseconds(1))) why = r.why();
        const bool shown = fake.copy_stream == there && !queue_empty(there);
        const long reads = fake.marked_reads;
        bool moved = false;
        {
            Join join(r);
            taken = waits(reads) && taken;
            std::thread slow([&] {
                while (!stop) {
                    fake.parked = there, std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    fake.parked = nullptr, std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            });
            const auto now_on = [&] {
                int* const s = fake.copy_stream;
                return s != there && s != back && s != join.peers;
            };
            for (const auto end = Clock::now() + seconds(5); !(moved = now_on()) && Clock::now() < end;) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            stop = true, slow.join(), lives = true, pump();
            if (join.ends(seconds(20))) why += join.why;
        }
        why += r.why();
        require(taken && shown, "no short copy to the device is under way as its ring moves beside copies back that stand still: " + why);
        require(moved, "the ring to the device moves only after the copies back that stand still: " + why);
        require(why.empty() && r.word(16) == 2, "copies back that went on after a move failed the device: " + why);
    }
    fake.engines = true;
    fake.deferred = false;
}

// Three threads that each hold what another wants all end: a graves thread's wait for a ticket, a ring that moves with its mutex held, and the flush of a group with a timing member, which holds the sum fence.
// Threads that hang cannot be joined, so the program ends there, as a failure; this check is therefore the last.
template <typename Require>
void lock_order_checks(Require require) {
    fake.engines = false;
    {
        FakeGroup g(2);
        const auto timed = make_core(2, true);
        const std::vector<GpuBackend<FakeApi>*> timing = {timed.get()};
        GpuBackend<FakeApi>& b = *g.members[0];
        format::ReadQueue reads;
        ExpertTier tier(4096, 1, 0, [] { return std::optional<size_t>(size_t(1) << 30); }, reads);
        ExpertSlots c;
        c.tier = &tier, c.tier_layer = tier.add_layer(1, 1, c.shape(), {}, {});
        b.ready_frames(c);   // a wait looks at the copies only from here on
        BufferPtr dropped = b.alloc(64 * sizeof(float), Memory::device);
        b.sync();
        fake.not_ready_left = LONG_MAX;   // the device works until this is 0
        const long before = fake.event_queries;
        b.add({dropped.get(), 0}, {dropped.get(), 0}, 64);
        dropped.reset();
        (void)b.submit();
        std::atomic<bool> stands{false}, chose{false}, flushed{false}, moved{false};
        std::string threw;
        std::thread flush;
        // The first ring moves as its backend joins a group; this runs with the ring's mutex held.
        fake.choosing = [&] {
            const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(20);
            // The graves thread asks for its ticket every 30 us or so until its look at the copies wants the mutex.
            for (long asked = -1; !stands && std::chrono::steady_clock::now() < end;) {
                const long now = fake.event_queries;
                stands = now == asked && now > before + 1000;
                asked = now;
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
            flush = std::thread([&] {
                const GroupFlush<FakeApi> fence(timing, true);
                flushed = true;
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(200));   // the flush holds the sum fence by now
            fake.not_ready_left = 0;
            chose = true;
        };
        std::thread mover([&] {
            try {
                GpuCollective<FakeApi> joined(g.members, 1, 64, {GroupTransport::peer_writes});
            } catch (const std::exception& e) {
                threw = e.what();
            }
            moved = true;
        });
        const auto until = [](const std::atomic<bool>& a, int s) {
            const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(s);
            while (!a && std::chrono::steady_clock::now() < end) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return a.load();
        };
        const bool ready = until(chose, 25);
        const bool ended = ready && until(flushed, 5) && until(moved, 5);
        require(ready && stands, "a ring that moves beside a graves thread's wait: the ring did not move, or the wait never came to look at the copies, so nothing was checked");
        require(ended, std::string("a graves thread's wait, a ring that moves and a timing group's flush hold each other up: the flush ") + (flushed ? "ended" : "hangs") + ", the move " + (moved ? "ended" : "hangs"));
        if (!ended) {
            std::fflush(stdout);
            std::_Exit(1);
        }
        mover.join(), flush.join();
        require(threw.empty() && b.lands(), "a ring that moved beside a wait and a flush is shut" + (threw.empty() ? "" : ": " + threw));
    }
    fake.engines = true;
}

// Backend::busy_ms while the event slots go round: a time read from slots a later submission took is no answer, and device_ms still counts every ticket.
template <typename Require>
void kept_times_checks(Require& require) {
    // A submission of `ms` whose predecessor still runs as it starts, so it is timed from that one's end event.
    const auto behind = [](GpuBackend<FakeApi>& b, double ms) {
        const Ticket t = b.last_ticket() + 1;
        if (t > kEvents) b.wait(t - kEvents + 1);   // so neither record nor fold asks an event, and start() alone sees the one below
        fake.not_ready_left = 1;
        fake.now += ms;
        (void)b.submit();
        fake.not_ready_left = 0;
    };
    {
        auto core = make_core();
        GpuBackend<FakeApi>& b = *core;
        (void)b.submit();
        behind(b, 2);
        behind(b, 4);
        require(b.busy_ms(1, 3) == 6, "two submissions behind running ones are timed from the end of the one before: " + std::to_string(b.busy_ms(1, 3)));
        while (b.last_ticket() < kEvents - 1) (void)b.submit();
        require(b.busy_ms(1, 3) == 6, "the oldest kept range still answers: " + std::to_string(b.busy_ms(1, 3)));
        fake.elapsed = [&] {
            for (int i = 0; i < 4; ++i) behind(b, 500);
        };
        const double torn = b.busy_ms(1, 3);
        fake.elapsed = nullptr;
        require(b.last_ticket() == kEvents + 3, "four submissions went out while the times were read");
        require(torn < 0, "times whose slots were taken while they were read are no answer: " + std::to_string(torn));
    }
    {
        auto core = make_core();
        GpuBackend<FakeApi>& b = *core;
        (void)b.submit();
        behind(b, 2);
        while (b.last_ticket() < kEvents) (void)b.submit();
        require(b.busy_ms(1, 2) < 0, "a range whose first start is in the slot the next submission writes is no answer: " + std::to_string(b.busy_ms(1, 2)));
        require(b.busy_ms(2, 3) >= 0, "the range after it is kept");
    }
    {
        auto core = make_core();
        GpuBackend<FakeApi>& b = *core;
        (void)b.submit();
        (void)b.device_ms();
        (void)b.submit();
        for (size_t i = 0; i < kEvents + 476; ++i) behind(b, 1);
        const double all = b.device_ms();
        require(all == double(kEvents + 476), "device_ms counts every ticket since its last reading, the oldest kept one too: " + std::to_string(all));
    }
}

// The fault a ring throws names what caused it: a refused read with its file and the system's error, a pull whose wait ended first, or picks that outnumbered the slots.
template <typename Require>
void expert_fault_checks(Require& require) {
    const std::string path = "gpu_core_expert_fault.tmp";
    try {
        auto core = make_core();
        Backend& b = *core;
        const size_t entry[3] = {16, 16, 16};
        std::unique_ptr<ExpertRing> ring = std::make_unique<ExpertRing>(b, ExpertRing::kHalf, entry);
        uint32_t* const xchg = (uint32_t*)const_cast<void*>(ring->exchange_buffer().host_ptr());
        const auto raised = [&] {
            try {
                ExpertRing::raise(ring, b, "gpu-core: ");
            } catch (const std::exception& e) {
                return std::string(e.what());
            }
            return std::string("nothing");
        };
        std::ofstream(path, std::ios::binary) << std::string(3 * 16, 'x');
        format::FileReader file(path);
        file.fault = [](uint64_t, size_t) { return 5ul; };
        ExpertRing::Source s{};
        s.shape = ExpertShape({16, 16, 16});
        for (int i = 0; i < 3; ++i) s.file[i] = &file;
        uint32_t* const w = xchg + ring->half_at(1);
        w[ExpertRing::kPulls] = 1, w[ExpertRing::kTag] = 1;
        ring->request(b.submit(), 1, s);
        ring->drain();
        const std::string read = raised();
        require(read.find("a wave having failed: cannot read file: " + path + ": 16 bytes at offset 0: ") != std::string::npos && read.find("(error 5)") != std::string::npos, "a refused read's fault does not give its file and the system's error: " + read);
        xchg[ExpertRing::kFault] = 1;
        const std::string early = raised();
        require(early.find("its wait having ended before the host had read them") != std::string::npos, "a pull that faulted alone is not told apart from a failed read: " + early);
        xchg[ExpertRing::kUnplaced] = 1;
        const std::string most = raised();
        require(most.find("gpu-core: a step's experts outnumbered what its slots took; ") != std::string::npos, "picks that outnumber the slots are not named: " + most);
        require(raised() == "nothing", "a ring that started over still throws");
    } catch (const std::exception& e) {
        require(false, std::string("the expert fault checks run without throwing: ") + e.what());
    }
    std::remove(path.c_str());
}

// Pieces of several runs (Backend::Piece::run), a group member's columns of a stored matrix, land and queue in whole runs, their word behind every byte and none copied outside them.
template <typename Require>
void run_piece_checks(Require require) {
    using S = Backend::BehindAt::State;
    constexpr size_t kPitch = 1530, kRows = 6000, kPage = 4096, kWhole = 5000, kFrame = (kPitch * kRows + kWhole + kPage) / kPage * kPage;
    std::vector<uint8_t> memory(kFrame + 2 * kPage);
    for (size_t i = 0; i < memory.size(); ++i) memory[i] = uint8_t(i * 7 + i / 251);
    uint8_t* const frame = (uint8_t*)(((uintptr_t)memory.data() + kPage - 1) & ~uintptr_t(kPage - 1));
    fake.deferred = true;
    for (const size_t run : {size_t(374), size_t(391), size_t(1020)}) {
        const BackendPtr core = make_core();
        const BufferPtr host = core->wrap_host(frame, kFrame), slot = core->alloc(kWhole / 16 * 16 + run * kRows + 32, Memory::device), words = core->alloc(64, Memory::host_coherent);
        core->sync();
        const auto* const at = (const uint8_t*)static_cast<const GpuBuffer<FakeApi>&>(*slot).data();
        const auto word = [&] { return reinterpret_cast<const std::atomic<uint64_t>*>((const uint8_t*)words->host_ptr() + 8)->load(std::memory_order_acquire); };
        const size_t from = kPitch - run, to = kWhole / 16 * 16 + 16, bytes = run * kRows;   // the last member's
        const Backend::Piece whole{frame + kPitch * kRows, slot.get(), 0, kWhole / 16 * 16, host}, rows{frame + from, slot.get(), to, bytes, host, run, kPitch};
        // The first `n` bytes of the runs are there and the next byte is not.
        const auto there = [&](size_t n) {
            bool same = true;
            for (size_t r = 0; r * run < n; ++r) same = same && !std::memcmp(at + to + r * run, frame + from + r * kPitch, run);
            return same;
        };
        const auto clear = [&] { std::memset(const_cast<uint8_t*>(at), 0xee, slot->size()); };
        require(core->lands_runs(run, kPitch, kRows) && !core->lands_runs(run, kPitch + 1, 2), "a device whose engine copies runs refuses a member's, or takes ones whose pitches make no whole words");
        const auto refused = [&](Backend::Piece p) { return !core->land(&p, 1, 0, *words, 8, 1) && !core->copy_behind(&p, 1, 0, false); };
        Backend::Piece bad = rows;
        bad.bytes -= 1;
        require(refused(bad), "a piece of runs and part of one was taken");
        bad.bytes = run + run / 2;
        require(refused(bad), "a run and part of a second were taken as one stretch");
        bad = rows, bad.from = frame + kFrame - kPitch * (kRows - 1) - run + 1;
        require(refused(bad), "runs whose last lies past the registration were taken");
        fake.rows_left = 0;
        require(!core->land(&rows, 1, 0, *words, 8, 1) && word() == 0, "runs the engine refuses gave a word");
        fake.rows_left = -1;
        clear();
        const Backend::Piece both[2] = {rows, whole};
        fake.parked = &fake.rows_queue;
        require(core->land(both, 2, 0, *words, 8, 1), "a whole piece and one of runs are refused");
        for (int i = 0; i < 50; ++i) pump();
        require(word() == 0, "a word came before the runs of its call");
        fake.parked = nullptr;
        require(pump_until([&] { return word() == 1; }) && there(bytes) && !std::memcmp(at, whole.from, whole.bytes) && at[whole.bytes] == 0xee && at[to - 1] == 0xee && at[to + bytes] == 0xee, "a word came before every byte of its call, or a byte beside them moved");
        core->wait_landings();
        // Two pieces under way, cut: what they took is whole runs, and the rest lands alone.
        clear();
        fake.parked = &fake.rows_queue;
        const auto b = core->copy_behind(&rows, 1, 0, false);
        require(b != nullptr, "a queued copy of runs is refused");
        const size_t sent = core->copy_at(b).sent;
        require(sent && sent < bytes && sent % run == 0 && sent <= 2 * CopyRing<FakeApi>::kPiece, "a queued copy of runs sends part of a run, or more than two pieces at once");
        core->copy_cut(b);
        fake.parked = nullptr;
        require(pump_until([&] { return core->copy_at(b).state == S::cut; }) && core->copy_at(b).there == sent && there(sent) && at[to + sent] == 0xee, "a cut copy of runs left other bytes than it says");
        Backend::Piece rest = rows;
        rest.from = frame + from + sent / run * kPitch, rest.dst_off += sent, rest.bytes -= sent;
        require(core->land(&rest, 1, 0, *words, 8, 2) && pump_until([&] { return word() == 2; }) && there(bytes) && at[to + bytes] == 0xee, "the runs a cut copy left do not land behind it");
        core->wait_landings();
        // Refused after the first copy of its runs was taken: its memory is free only once that copy ended, and the runs then land alone.
        clear();
        fake.parked = &fake.rows_queue, fake.rows_left = 1;
        const auto part = core->copy_behind(&rows, 1, 0, false);
        for (int i = 0; i < 50; ++i) pump();
        const bool held = part && core->copy_at(part).state == S::going && !queue_empty(&fake.rows_queue) && at[to] == 0xee;
        fake.rows_left = -1, fake.parked = nullptr;
        require(held, "a queued copy of runs refused part way says its memory is free while a copy of it may still run");
        require(part && pump_until([&] { return core->copy_at(part).state == S::cut; }) && !core->copy_at(part).sent && !core->copy_at(part).there && queue_empty(&fake.rows_queue) && there(1), "a queued copy of runs refused part way does not end as cut, with what was taken over");
        require(core->land(&rows, 1, 0, *words, 8, 3) && pump_until([&] { return word() == 3; }) && there(bytes) && at[to + bytes] == 0xee, "runs refused part way do not land behind it");
        core->wait_landings();
        // Not cut it takes every run.
        clear();
        const auto c = core->copy_behind(&rows, 1, 0, true);
        require(c && pump_until([&] { return core->copy_at(c).state == S::landed; }) && core->copy_at(c).there == bytes && there(bytes) && at[to + bytes] == 0xee && at[to - 1] == 0xee, "a queued copy of runs does not land whole");
    }
    fake.deferred = false;
}

// Copies of runs a pitch apart (CopyRing::copy_rows), which end in no order with the ring's others: the word behind them comes after every byte, also past a sweep between and beside a later call's runs.
// A refused one leaves the engine free, one that failed lets nothing behind it, and no byte outside the runs moves.
template <typename Require>
void copy_rows_checks(Require require) {
    const long signals = fake.signals;
    const FakeDevice device{};
    FakeApi::Stream work = nullptr;
    require(!FakeApi::stream_create(&work), "a stream of the device's own");
    constexpr size_t kRows = 9;
    using Ring = CopyRing<FakeApi>;
    for (const size_t pitch : {size_t(24), size_t(30), size_t(45)}) {
        for (const size_t run : {size_t(4), size_t(7), size_t(11)}) {
            const size_t from = pitch - run;   // the last member's runs, which end at their pitch
            std::vector<uint8_t> src(run * kRows), want(pitch * kRows + 16, 0xee), dst = want;
            for (size_t i = 0; i < src.size(); ++i) src[i] = uint8_t(i * 7 + 1);
            for (size_t r = 0; r < kRows; ++r) std::memcpy(want.data() + from + r * pitch, src.data() + r * run, run);
            fake.deferred = false;
            Ring ring;
            require(ring.open(device, true, work) && ring.takes_rows(pitch, run, kRows), "a ring on an engine takes no copies of runs");
            require(!ring.takes_rows(7, 7, 2) && !ring.takes_rows(7, 7, 3) && ring.takes_rows(7, 7, 4) && ring.takes_rows(6, 6, 2) && ring.takes_rows(8, 4, 1), "a ring takes runs whose pitches no split of so few makes whole words, or refuses ones it can");
            fake.deferred = true;
            void* mem = nullptr;
            (void)FakeApi::host_malloc(&mem, 64, true);
            auto* const word = (std::atomic<uint64_t>*)mem;
            word[0] = word[1] = 0;
            typename Ring::Call a, b, c, w;
            fake.parked = &fake.rows_queue;
            bool ok = ring.take(a, 0, Ring::row_copies(pitch, run, kRows)) && !ring.copy_rows(a, dst.data() + from, pitch, src.data(), run, run, kRows);
            ok = ok && ring.take(b, 1) && !ring.word(b, word, 1);
            for (int i = 0; i < 50; ++i) pump();
            require(ok && word[0] == 0 && !ring.done(a) && !ring.done(b), "a word came before the runs it stands behind");
            fake.parked = nullptr;
            require(pump_until([&] { return word[0] == 1; }) && dst == want, "the runs behind a word are not all there, or a byte beside them moved");
            require(pump_until([&] { return ring.done(a) && ring.done(b); }), "a call of runs does not end");
            ring.give(a), ring.give(b);
            // Two words behind one call's runs and a copy without one: the copy goes at once, and neither word comes before the runs nor the second before the first.
            word[0] = word[1] = 0;
            uint64_t moved = 0, seven = 7;
            typename Ring::Call d, e;
            fake.parked = &fake.rows_queue;
            ok = ring.take(a, 0, Ring::row_copies(pitch, run, kRows)) && !ring.copy_rows(a, dst.data() + from, pitch, src.data(), run, run, kRows);
            ok = ok && ring.take(b, 1) && !ring.word(b, word, 1);
            int* const first = fake.waiting_queues.back().get();
            ok = ok && ring.take(d, 1) && !ring.word(d, word + 1, 2) && ring.take(e, 1) && !ring.copy(e, &moved, &seven, 7);
            for (int i = 0; i < 50; ++i) pump();
            require(ok && moved == 7 && ring.done(e), "a copy without a word waits for the runs of an earlier call");
            require(word[0] == 0 && word[1] == 0, "the second word behind runs came before them");
            fake.parked = first;
            require(pump_until([&] { return ring.done(a); }), "a call of runs waits for the words behind it");
            for (int i = 0; i < 50; ++i) pump();
            require(word[1] == 0, "a word came before the one issued before it");
            fake.parked = nullptr;
            require(pump_until([&] { return word[0] == 1 && word[1] == 2 && ring.done(b) && ring.done(d); }), "a word behind another does not come");
            ring.give(a), ring.give(b), ring.give(d), ring.give(e);
            // The second wave's word is queued behind its runs, whose call is swept before the word's copy began; a third wave's runs then take no signal the word still reads.
            int* const engine = fake.engine_queues[(uint64_t(device.index) + 1) * 4 + 1].get();
            fake.parked = engine;
            ok = ring.take(a, 0, Ring::row_copies(pitch, run, kRows)) && !ring.copy_rows(a, dst.data() + from, pitch, src.data(), run, run, kRows) && ring.take(b, 1) && !ring.word(b, word, 2);
            require(ok && pump_until([&] { return ring.done(a); }), "a call of runs waits for the word behind it");
            ring.give(a);
            fake.parked = &fake.rows_queue;
            ok = ring.take(c, 0, Ring::row_copies(pitch, run, kRows)) && !ring.copy_rows(c, dst.data() + from, pitch, src.data(), run, run, kRows);
            require(ok && pump_until([&] { return word[0] == 2; }), "a word waits for the runs of a later call");
            // With no word behind them the runs' signal serves again.
            fake.parked = nullptr;
            require(pump_until([&] { return ring.done(b) && ring.done(c); }), "a later call of runs does not end");
            ring.give(b), ring.give(c);
            const long made = fake.signals;
            for (int i = 0; i < 20; ++i) {
                ok = ok && ring.take(a, 0, Ring::row_copies(pitch, run, kRows)) && !ring.copy_rows(a, dst.data() + from, pitch, src.data(), run, run, kRows) && pump_until([&] { return ring.done(a); });
                ring.give(a);
            }
            require(ok && fake.signals == made, "runs with no word behind them keep their signal");
            // A refused copy, the first or the last, leaves the next word free to come.
            for (const int left : {0, int(Ring::row_copies(pitch, run, kRows)) - 1}) {
                long kept = 0;
                for (int i = 0; i < 3; ++i) {
                    fake.rows_left = left;
                    ok = ring.take(a, 0, Ring::row_copies(pitch, run, kRows)) && ring.copy_rows(a, dst.data() + from, pitch, src.data(), run, run, kRows);
                    fake.rows_left = -1;
                    ring.skip(a);
                    word[1] = 0;
                    ok = ok && ring.take(w, 1) && !ring.word(w, word + 1, 5) && pump_until([&] { return word[1] == 5 && ring.done(w) && ring.done(a); });
                    require(ok && !ring.failed(), "a refused copy of runs holds the engine");
                    ring.give(a), ring.give(w);
                    if (!i) kept = fake.signals;
                }
                require(fake.signals == kept, "a refused copy of runs keeps its signal");
            }
            fake.fail_rows = true;
            ok = ring.take(a, 1, Ring::row_copies(pitch, run, kRows)) && !ring.copy_rows(a, dst.data() + from, pitch, src.data(), run, run, kRows) && pump_until([&] { return ring.failed(); });
            require(ok && ring.word(a, word, 9) && word[0] == 2 && !ring.take(b, 1), "a word was put behind runs that failed");
            ring.skip(a);
            (void)pump_until([&] { return queue_empty(&fake.rows_queue); });
            ring.close(true);
            (void)FakeApi::host_free(mem);
        }
    }
    // The engine takes the first copy of runs as the ring opens and then fails it: the ring takes no runs, and its other copies and words come.
    for (const bool deferred : {false, true}) {
        const long held = fake.engines_held;
        fake.deferred = deferred, fake.fail_rows = true;
        Ring ring;
        require(ring.open(device, true, work) && !fake.fail_rows, "a ring whose first copy of runs fails does not open");
        require(!ring.takes_rows(8, 4, 2) && fake.engines_held == held + 1, "a ring whose first copy of runs failed takes runs, or holds no engine or two");
        void* mem = nullptr;
        (void)FakeApi::host_malloc(&mem, 64, true);
        auto* const word = (std::atomic<uint64_t>*)mem;
        word[0] = 0;
        const uint8_t src[7] = {1, 2, 3, 4, 5, 6, 7};
        uint8_t dst[7] = {};
        typename Ring::Call c;
        const bool ok = ring.take(c, 2) && !ring.copy(c, dst, src, sizeof(src)) && !ring.word(c, word, 3) && pump_until([&] { return ring.done(c); });
        require(ok && !ring.failed() && word[0] == 3 && !std::memcmp(dst, src, sizeof(src)), "a ring whose first copy of runs failed takes no other copy");
        if (ok) ring.give(c);
        ring.close(true);
        (void)FakeApi::host_free(mem);
        require(fake.engines_held == held, "a ring whose first copy of runs failed keeps an engine");
    }
    fake.deferred = false;
    (void)FakeApi::stream_destroy(work);
    require(fake.signals == signals, "a ring of runs kept a signal");
}

// A wave that failed releases the stream that waits for its ticket, under a ticket the pull refuses, and faults the ring, which then takes no wave until it starts over.
template <typename Require>
void expert_ring_checks(Require& require) {
    fake.deferred = true;
    try {
        auto core = make_core();
        Backend& b = *core;
        const size_t entry[3] = {16, 16, 16};
        ExpertRing ring(b, ExpertRing::kHalf, entry);
        uint32_t* const xchg = (uint32_t*)const_cast<void*>(ring.exchange_buffer().host_ptr());
        const std::vector<uint8_t> experts(3 * 16, 7);
        ExpertSlots::RingCounts counts;
        ExpertRing::Source good{};
        good.counts = &counts;
        good.shape = ExpertShape({16, 16, 16});
        for (int i = 0; i < 3; ++i) good.at[i] = experts.data();
        ExpertRing::Source unread = good;
        const std::string path = "gpu_core_expert_ring.tmp";
        std::ofstream(path, std::ios::binary) << "short";
        auto file = std::make_unique<format::FileReader>(path);
        for (int i = 0; i < 3; ++i) unread.file[i] = file.get();
        FakeApi::Stream stream;
        FakeApi::check(FakeApi::stream_create(&stream), "stream_create");
        const auto ticket = [&](uint64_t seq) { return reinterpret_cast<std::atomic<uint64_t>*>(xchg + ring.half_at(seq) + ExpertRing::kTicket); };
        // A word of a wave as the device writes it, whole, while the reader may look at its half.
        const auto put = [](uint32_t* w, uint32_t value) { reinterpret_cast<std::atomic<uint32_t>*>(w)->store(value, std::memory_order_release); };
        // One wave of `n` pulls whose half reads `tag` once its submission retired; whether the stream that waits for its ticket went on.
        const auto wave = [&](uint64_t seq, uint64_t tag, uint32_t n, ExpertRing::Source s) {
            uint32_t* const w = xchg + ring.half_at(seq);
            put(w + ExpertRing::kPulls, n);
            put(w + ExpertRing::kTag, uint32_t(tag));
            FakeApi::check(FakeApi::wait_word(stream, ticket(seq), seq), "wait_word");
            ring.request(b.submit(), seq, s);
            ring.drain();
            pump();
            const bool on = queue_empty(stream);
            if (!on) ticket(seq)->store(seq), pump();
            return on;
        };
        const auto refused = [&](uint64_t seq) { return ticket(seq)->load() > seq; };
        // Once wave `failed` has faulted the ring: a wave that took nothing leaves the fault, and one with a pull on the same half gets no copy, whose clean ticket could reach a pull already past its wait.
        const auto takes_no_wave = [&](uint64_t failed, const std::string& after) {
            require(ring.faulted(), after + " faults the ring before any pull runs");
            const uint64_t copied = counts.pulled;
            ticket(failed + 2)->store(failed + 2);
            require(wave(failed + 2, failed + 2, 0, good) && ring.faulted(), after + " stays a fault behind a wave that took nothing");
            require(wave(failed + 4, failed + 4, 1, good) && refused(failed + 4) && counts.pulled == copied, after + " keeps the ring from taking a later wave of its half");
            ring.reset();
            require(wave(1, 1, 1, good) && ticket(1)->load() == 1 && counts.pulled == copied + 1 && !ring.faulted(), "a ring that started over after " + after + " takes waves again");
            ring.reset();
        };
        require(wave(1, 1, 1, good) && ticket(1)->load() == 1, "a wave the reader filled releases its pull with the wave's number as its ticket");
        require(wave(3, 1, 1, good) && refused(3), "a half still tagged with the wave before it releases its pull with a failed ticket");
        takes_no_wave(3, "a wave that never ran");
        require(wave(1, 0, 0, good) && refused(1), "a wave that never tagged its half releases its pull with a failed ticket");
        ring.reset();
        require(wave(1, 1, 1, unread) && refused(1), "a wave whose experts cannot be read releases its pull with a failed ticket");
        takes_no_wave(1, "a wave whose experts cannot be read");
        ticket(1)->store(1);   // a wave of no pulls wrote its own ticket and the device has since filled the half with the wave two after it
        require(wave(1, 3, 1, good) && ticket(1)->load() == 1 && !ring.faulted(), "a half a later wave has tagged is left to that wave");
        ring.reset();
        // The reader sends the later pieces of a copy nobody waits for while no wave comes; the test looks at the bytes alone, as every call would send some.
        {
            constexpr size_t kBytes = 5 * CopyRing<FakeApi>::kPiece;
            std::vector<uint8_t> memory(kBytes + 4096, 0x5c);
            uint8_t* const from = (uint8_t*)(((uintptr_t)memory.data() + 4095) & ~uintptr_t(4095));
            const BufferPtr host = b.wrap_host(from, kBytes), to = b.alloc(kBytes, Memory::device);
            b.sync();
            // The copy's last byte, read under the lock the fake's copies run under.
            const auto last = [at = (const uint8_t*)static_cast<const GpuBuffer<FakeApi>&>(*to).data() + kBytes - 1] {
                std::lock_guard<std::mutex> lock(fake.queue_m);
                return *at;
            };
            const Backend::Piece piece{from, to.get(), 0, kBytes, host};
            require(b.copy_behind(&piece, 1, 0, false) != nullptr, "a copy nobody waits for was refused");
            require(wave(1, 1, 1, good), "a wave beside a copy nobody waits for does not end");
            for (int i = 0; i < 2000 && last() != 0x5c; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            require(last() == 0x5c, "a copy nobody waits for stops after its first pieces while no wave comes");
            ring.reset();
        }
        // Steps in the order run records them, played by a device whose times between two waves the test takes itself: only those with no products between count as copying, behind a pull that copied, or as empty.
        ExpertRing::Source timed = good;
        timed.by_tag = true;
        using Clock = std::chrono::steady_clock;
        const auto step = [&](const ExpertRing::Plan& p, const std::vector<uint32_t>& pulls, const std::string& what) {
            struct Op { char kind; size_t wave; };
            std::vector<Op> ops;
            std::vector<uint64_t> seqs;
            counts.clear();
            // The fake retires a submission when its event is asked, and a wave retires after its tag, so its event reads as not ready while the step runs.
            fake.not_ready_left = LONG_MAX;
            const auto began = Clock::now();
            ExpertRing::run(p, [&](bool land, bool last) {
                ops.push_back({'w', seqs.size()});
                seqs.push_back(ring.next());
                ring.request(b.submit(), seqs.back(), timed, last, land);
                return uint64_t(seqs.size() - 1);
            }, [&](uint64_t w) { ops.push_back({'p', size_t(w)}); }, [&](size_t, bool) {}, [&] { ops.push_back({'x', 0}); }, [] { return false; }, [] { return size_t(0); });
            const auto rest = [](int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); };
            uint64_t copying = 0, empty = 0, left = 0, ran = 0;
            bool products = false;
            Clock::time_point last{};
            for (const Op& op : ops) {
                const uint64_t seq = op.kind == 'x' ? 0 : seqs[op.wave];
                if (op.kind == 'x') {
                    products = true;
                    rest(20);
                } else if (op.kind == 'p') {
                    if (!pulls[op.wave]) continue;
                    while (ticket(seq)->load() < seq) std::this_thread::yield();
                    ran += pulls[op.wave];
                    rest(4);
                } else {
                    rest(4);
                    uint32_t* const w = xchg + ring.half_at(seq);
                    put(w + ExpertRing::kPulls, pulls[op.wave]);
                    const auto now = Clock::now();
                    if (!pulls[op.wave]) ticket(seq)->store(seq);
                    put(w + ExpertRing::kTag, uint32_t(seq));
                    // The reader counts its wait before this ends, and began it after the last wave's tag was written, so it is no longer than from there to here however late the reader runs.
                    while (counts.waves.load() <= op.wave) std::this_thread::yield();
                    const uint64_t took = op.wave ? uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - last).count()) : 0;
                    if (products) left += ran;
                    else (ran ? copying : empty) += took;
                    last = now, products = false, ran = 0;
                }
            }
            left += ran;
            ring.drain();
            fake.not_ready_left = 0;
            const uint64_t wall = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - began).count());
            const auto within = [](uint64_t counted, uint64_t took) { return took ? counted > 0 && counted <= took : counted == 0; };
            require(within(counts.pull_wait_ns, copying), what + ": the waits counted behind pulls are not within the time from wave to wave with pulls alone between");
            require(within(counts.empty_wait_ns, empty), what + ": the waits counted as empty are not within the time from wave to wave with nothing between");
            require(counts.rest_pulled == left, what + ": " + std::to_string(counts.rest_pulled) + " experts left over, not the " + std::to_string(left) + " whose copies ran beside products");
            require(counts.after_ns > 0 && counts.wait_ns + counts.read_ns + counts.after_ns <= wall, what + ": the reader's waits, reads and time after them exceed the time that passed");
        };
        step({1, 5, false}, {1, 1, 0, 2, 1}, "a round of 5 waves");
        step({1, 1, false}, {2}, "one wave");
        step({2, 2, false}, {1, 1, 1, 1}, "2 rounds of 2 waves");
        step({3, 1, false}, {1, 2, 1}, "3 rounds of 1 wave");
        step({2, 3, false}, {1, 0, 0, 1, 0, 1}, "2 rounds of 3 waves, some empty");
        step({1, 3, true}, {1, 1, 1}, "a round behind the held experts' products");
        FakeApi::check(FakeApi::stream_destroy(stream), "stream_destroy");
        file.reset();
        std::remove(path.c_str());
    } catch (const std::exception& e) {
        require(false, std::string("the expert ring checks run without throwing: ") + e.what());
    }
    fake.deferred = false;
}

} // namespace backend

// Every allocation of the test, so a thread can be left without memory (starved).
void* operator new(size_t n) {
    const bool fails = backend::starved || (backend::failing && !--backend::failing);
    if (void* p = fails ? nullptr : std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

using namespace backend;

// A call struct holding a device pointer, and one that says it holds none, as TwinMap does.
struct SeenPtrs {
    const float* p;
    unsigned n;
};
struct SeenPlain : NoPointers {
    unsigned n;
};

// llmx_expert_gather's shared memory on the host: every word a block reads is one it wrote, and each output byte is its run's, for a member's column runs and rows and for runs of every length and offset near a word's edge.
bool gather_reads_what_it_wrote() {
    using gpu_shape::GatherBlock;
    using gpu_shape::kGatherBytes;
    const auto byte = [](uint64_t at) { return uint8_t((at * 2654435761u) >> 13); };
    const auto check = [&](unsigned run, uint64_t pitch, uint64_t from, unsigned rows) {
        const unsigned stride = run * rows / 16 * 16;
        for (unsigned first = 0; first < stride; first += kGatherBytes) {
            const unsigned bytes = std::min(stride - first, kGatherBytes), r0 = first / run, skip = first - r0 * run;
            const GatherBlock g{run, skip, bytes, pitch, from + r0 * pitch + skip};
            const unsigned runs = (skip + bytes + run - 1) / run, words = kGatherBytes / 4 + 8 * gpu_shape::kGatherRuns + 4;
            std::vector<uint32_t> held(words);
            std::vector<char> wrote(words, 0);
            for (unsigned r = 0; r < runs; ++r)
                for (unsigned b = 0; b < 16 * g.held(r); ++b) {
                    const unsigned a = g.first(r) * 16 + b;
                    if (a / 4 >= words) return false;
                    held[a / 4] |= uint32_t(byte(g.source(r) / 16 * 16 + b)) << 8 * (a % 4), wrote[a / 4] = 1;
                }
            const auto four = [&](unsigned r, unsigned in, unsigned need, uint32_t& v) {
                const unsigned a = g.lies(r, in), hi = g.reach(a, need);
                if (hi >= words || !wrote[a / 4] || !wrote[hi]) return false;
                v = uint32_t((uint64_t(held[hi]) << 32 | held[a / 4]) >> 8 * (a % 4));
                return true;
            };
            for (unsigned b = 0, r = 0; b < bytes; b += 4) {
                while (b >= g.ends(r)) ++r;
                const unsigned left = g.ends(r) - b;
                uint32_t v = 0, next = 0;
                if (!four(r, b - g.begins(r), std::min(left, 4u), v)) return false;
                if (left < 4) {
                    if (!four(r + 1, 0, 4 - left, next)) return false;
                    v = (v & ((1u << 8 * left) - 1)) | next << 8 * left;
                }
                for (unsigned k = 0; k < 4; ++k) {
                    const uint64_t in = uint64_t(first) + b + k;
                    if (uint8_t(v >> 8 * k) != byte(from + in / run * pitch + in % run)) return false;
                }
            }
        }
        return true;
    };
    bool same = check(306, 1224, 918, 40) && check(612, 1224, 612, 40);
    for (unsigned run = 80; same && run < 101; ++run)
        for (unsigned at = 0; same && at < 16; ++at) same = check(run, 4 * run, at, 400);
    return same;
}

// The device tests' host references hand ranges of neighbouring outputs to the threads (twin_checks::reference_outputs), so no other thread takes the second output while the first is held.
void reference_ranges(const twin_checks::Require& require) {
    for (const size_t n : {size_t(0), size_t(1), 4 * (twin_checks::reference_threads().threads() + 1) + 1, size_t(32768)}) {
        std::vector<int> calls(n);
        std::atomic<bool> second{false};
        bool beside = false;
        twin_checks::reference_outputs(n, [&](size_t i) {
            ++calls[i];
            if (i == 1) second = true;
            const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
            while (i == 0 && n == 32768 && !second && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            if (i == 0) beside = second;
        });
        require(size_t(std::count(calls.begin(), calls.end(), 1)) == n, "the host references take each of " + std::to_string(n) + " outputs once");
        if (n == 32768) require(!beside, "no thread takes the second of " + std::to_string(n) + " host reference outputs while another holds the first");
    }
}

int main(int argc, char** argv) {
    // An error nothing catches ends the run with a line of its own.
    std::set_terminate([] {
        try {
            if (const std::exception_ptr e = std::current_exception()) std::rethrow_exception(e);
            std::printf("FAIL the run was ended without an error\n");
        } catch (const std::exception& e) {
            std::printf("FAIL an error ended the run: %s\n", e.what());
        } catch (...) {
            std::printf("FAIL an error of no text ended the run\n");
        }
        std::fflush(stdout);
        std::abort();
    });
    int failures = 0;
    auto require = [&](bool ok, const std::string& what) {
        std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
        if (!ok) ++failures;
    };
    // Neither call runs between the parts of a sum of W timing members. The first make() gives every kernel its first launch, which no gate holds; `gated` says the parts leave behind their members' gates.
    const auto sum_kept_whole = [&](const std::string& what, const std::string& part, size_t W, const std::function<void()>& make, bool gated = true) {
        make();
        for (const bool frees : {true, false}) {
            fake.waited_word = nullptr;
            const Planted p = planted(part, W, frees, make);
            const std::string where = what + " on " + std::to_string(W) + " timing members with a " + (frees ? "free" : "stream's wait") + " of another thread behind the first part: ";
            require(p.parts == W && p.ran, where + std::to_string(p.parts) + " launches of " + part + (p.ran ? "" : ", and the call never ran"));
            require(!gated || fake.waited_word.load(), where + "no launch waited behind a gate");
            require(!p.early, where + "the call ran before every member's part was out, so the first part would wait for its peers until it gives up");
        }
    };
    const auto none_outside = [&] { require(!fake.foreign, "every fill, and every copy a stream takes later, lies in the Api's memory: " + std::to_string(fake.foreign) + " outside"); };
    // `host-ring` runs the plain host cache's checks alone (CTest gpu-core-host-ring) and `copies` those of the copies beside the streams (gpu-core-copies); with no argument the rest run.
    if (argc > 1 && std::string(argv[1]) == "host-ring") {
        host_ring_checks(require);
        none_outside();
        return failures ? 1 : 0;
    }
    if (argc > 1 && std::string(argv[1]) == "copies") {
        land_checks(require);
        behind_checks(require);
        copy_back_checks(require);
        quiet_copy_checks(require);
        none_outside();
        ring_fence_checks(require);
        closed_ring_checks(require);
        lock_order_checks(require);
        copy_rows_checks(require);
        run_piece_checks(require);
        return failures ? 1 : 0;
    }
    reference_ranges(require);
    // The allocation units a device is opened with, alone on it and beside another process that takes or gives back memory between the readings of free memory; first by a figure that counts this process alone.
    struct Opened { size_t page; long long neighbour; };
    for (const auto& [page, neighbour] : {Opened{0, 0}, Opened{kBlock, 0}, Opened{kBlock, 16ll << 20}, Opened{kBlock, 8ll << 20}, Opened{kBlock, 256ll << 10}, Opened{kBlock, -(16ll << 20)}}) {
        fake.packs = true, fake.page = page, fake.neighbour = neighbour, fake.drift = 0;
        const auto core = make_core();
        fake.packs = false, fake.page = 0;
        const size_t small = core->allocation_bytes(4), large = core->allocation_bytes(AllocationUnits::kLargeFrom + 4);
        require(small == size_t(32) << 10 && large == kBlock, "units of 32 KiB and 2 MiB with another process taking " + std::to_string(neighbour) + " bytes a reading, pages of " + std::to_string(page) + ": " + std::to_string(small) + " and " + std::to_string(large));
    }
    // A new buffer reads as zeros to its last byte, over memory the fake hands out used, at sizes around a page, the fake's large block and an allocation unit.
    {
        const auto core = make_core();
        for (const Memory where : {Memory::device, Memory::host_visible, Memory::host_coherent})
            for (const size_t bytes : {size_t(4), size_t(8), size_t(4096), size_t(4100), FakeApi::kPaged - 4, FakeApi::kPaged, kBlock + 12}) {
                void* raw = nullptr;
                FakeApi::check(where == Memory::device ? FakeApi::malloc(&raw, bytes) : FakeApi::host_malloc(&raw, bytes, where == Memory::host_coherent), "malloc");
                const bool dirty = static_cast<const uint8_t*>(raw)[0] && static_cast<const uint8_t*>(raw)[bytes - 1];
                FakeApi::check(where == Memory::device ? FakeApi::free(raw) : FakeApi::host_free(raw), "free");
                const BufferPtr fresh = core->alloc(bytes, where);
                core->sync();
                const auto* const at = static_cast<const uint8_t*>(as_gpu<FakeApi>(*fresh).data());
                const size_t zeros = size_t(std::find_if(at, at + bytes, [](uint8_t v) { return v != 0; }) - at);
                require(dirty && zeros == bytes, std::string(where == Memory::device ? "a device" : where == Memory::host_visible ? "a pinned" : "a coherent") + " buffer of " + std::to_string(bytes) + " bytes over used memory reads as zeros: " + std::to_string(zeros));
            }
    }
    expert_ring_checks(require);
    expert_fault_checks(require);
    kept_times_checks(require);
    // Which of three matrices alike a load repacks under a budget, a digit each.
    const auto repacked = [](GpuBackend<FakeApi>& core, size_t budget, uint32_t type, size_t nin, size_t rows) {
        core.set_repack_budget(budget);
        std::string took;
        for (int i = 0; i < 3; ++i) {
            const BufferPtr w = core.alloc(quant::row_bytes(type, nin, rows), Memory::device);
            took += core.repack_matrix({type, {w.get(), 0}}, nin, rows) ? '1' : '0';
        }
        return took;
    };
    // Who else uses a device is the driver's answer, until a test plants its own.
    {
        auto core = make_core();
        require(!core->other_use(), "a device whose driver does not say who uses it says nothing");
        fake.other_use = DeviceUse{1, "llmx pid 4711", 4096};
        const auto told = core->other_use();
        require(told && told->processes == 1 && told->names == "llmx pid 4711" && told->bytes == 4096, "a device passes on its driver's answer");
        core->device_shared(false);
        require(core->other_use() && !core->other_use()->processes, "a planted answer takes the place of the driver's");
        fake.other_use.reset();
    }
    // A tensor group beside another process is refused before a backend makes its first call to any device, and opens them all once the other has ended.
    {
        int busy = 0;
        const auto open = [&](int readings) {
            busy = readings;
            const std::vector<ClosedDevice> devices = {{"no such file 0", [](bool) { return DeviceUse{}; }}, {"no such file 1", [&](bool) { return busy && busy-- ? DeviceUse{1, "llmx pid 4711", 4096} : DeviceUse{}; }}};
            return open_devices(devices, {"rocm:0", "rocm:1"}, 2, [](const std::string& spec) -> BackendPtr { return make_core(spec.back() - '0'); }, std::chrono::milliseconds(0));
        };
        const long devices = fake.devices, streams = fake.streams, mallocs = fake.mallocs, launches = fake.launches;
        std::string refused;
        try {
            (void)open(-1);
        } catch (const std::runtime_error& e) {
            refused = e.what();
        }
        require(refused.find("rocm:1 is shared with another process (llmx pid 4711") != std::string::npos, "a tensor group beside another process is refused");
        require(fake.devices == devices && fake.streams == streams && fake.mallocs == mallocs && fake.launches == launches, "a refused tensor group has made no call to a device");
        require(open(3).size() == 2 && fake.devices == devices + 2, "a tensor group opens its devices once the other process has ended");
    }
    // Q4_K matrices repacked under a load's repack budget while the stream still holds the packs, so no replaced rows are free yet.
    {
        const unsigned saved_wave = fake.wave;
        const int saved_units = fake.units;
        fake.wave = 64, fake.units = 64;
        FakeApi::KernelSet::set_module = FakeApi::int16_image;
        fake.deferred = true;
        constexpr size_t rows = 1408, nin = 4096, packed_bytes = rows * nin / 256 * 148;
        constexpr uint32_t type = quant::GGML_TYPE_Q4_K;
        const auto whole = [&](const Buffer& w) { return as_gpu<FakeApi>(w).layout == gpu_plan::kLayoutLt8 && w.size() == packed_bytes; };
        // Room for one pack beside the peak and not for two, then room to spare, where no pack may wait for the one before it.
        for (const bool tight : {true, false}) {
            auto core = make_core();
            core->set_run_dtype(Dtype::int8, true);
            const auto made = [&] { return core->alloc(quant::row_bytes(type, nin, rows), Memory::device); };
            const auto marked = [&](Buffer& w) { return core->repack_matrix({type, {&w, 0}}, nin, rows); };
            fake.watched.clear();
            fake.watching = true;
            auto spare = made();
            marked(*spare);
            core->wait(core->submit());
            fake.watching = false;
            int* const stream = fake.watched.empty() ? nullptr : fake.watched.back().stream;
            require(stream && whole(*spare), "Q4_K rows are repacked with memory to spare");
            BufferPtr three[3] = {made(), made(), made()};
            core->wait(core->submit());
            core->set_repack_budget(size_t(1) << 40);
            (void)core->memory_available();
            const size_t pack = core->allocation_bytes(packed_bytes);
            if (tight) fake.device_total = fake.device_bytes + 2 * pack + core->memory_kept(0) + pack / 2;
            fake.parked = stream;
            std::atomic<bool> packed{false}, let_go{false};
            std::thread runs([&] {
                for (int i = 0; i < (tight ? 20 : 300) && !packed; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
                let_go = !packed;
                fake.parked = nullptr;
                pump();
            });
            for (const BufferPtr& w : three) {
                marked(*w);
                std::this_thread::sleep_for(std::chrono::milliseconds(20));   // the backend's thread takes the replaced rows to free them
            }
            packed = true;
            runs.join();
            core->wait(core->submit());
            fake.device_total = 0;
            const int n = whole(*three[0]) + whole(*three[1]) + whole(*three[2]);
            require(n == 3, std::string(tight ? "with room for one pack at a time" : "with room for every pack") + " all three Q4_K matrices are repacked: " + std::to_string(n));
            if (!tight) require(!let_go, "a pack whose memory is free waits for no pack before it");
        }
        fake.deferred = false;
        // The budget counts what a repack takes beside the file's rows, at a height whose records need one more allocation unit, and each new budget counts from nothing.
        {
            constexpr size_t tall = 1792, records = tall * nin / 256 * 148;
            auto core = make_core();
            core->set_run_dtype(Dtype::int8, true);
            const size_t extra = core->allocation_bytes(records) - core->allocation_bytes(quant::row_bytes(type, nin, tall));
            require(extra > 0 && extra < records, "a Q4_K repack of 1792 rows takes " + std::to_string(extra) + " bytes beside the file's rows");
            for (const auto& [budget, want] : std::vector<std::pair<size_t, std::string>>{{2 * extra, "110"}, {2 * extra - 1, "100"}, {extra, "100"}, {extra - 1, "000"}, {0, "000"}, {SIZE_MAX, "111"}}) {
                const std::string took = repacked(*core, budget, type, nin, tall);
                require(took == want, "a repack budget of " + (budget == SIZE_MAX ? std::string("no end") : std::to_string(budget) + " bytes") + " repacks " + took + " of three Q4_K matrices, " + want + " expected");
            }
        }
        // A pack refused for memory keeps the file's rows and gives its part of the budget back.
        {
            auto core = make_core();
            core->set_run_dtype(Dtype::int8, true);
            constexpr size_t tall = 1792;
            const BufferPtr w = core->alloc(quant::row_bytes(type, nin, tall), Memory::device);
            core->sync();
            const auto marked = [&] { return core->repack_matrix({type, {w.get(), 0}}, nin, tall); };
            core->set_repack_budget(core->allocation_bytes(tall * nin / 256 * 148) - core->allocation_bytes(w->size()));
            fake.device_total = fake.device_bytes + core->allocation_bytes(4);
            const bool cramped = marked();
            fake.device_total = 0;
            require(!cramped && !as_gpu<FakeApi>(*w).layout, "a Q4_K matrix keeps the file's rows on a device with no room for its pack");
            require(marked(), "a pack refused for memory leaves the budget to the next one");
        }
        FakeApi::KernelSet::set_module = nullptr;
        fake.wave = saved_wave, fake.units = saved_units;
    }
    {
        // Before any group maps its members' memory the driver's figure is taken as it stands, one that never gets the memory just dropped included, as under WDDM.
        fake.counts = true;
        {
            auto gpu = make_core();
            Backend& b = *gpu;
            constexpr size_t kBytes = size_t(64) << 20;
            b.sync();
            const size_t none = b.memory_available().value_or(0);
            BufferPtr held = b.alloc(kBytes, Memory::device);
            fake.late = 1000000;
            held.reset();
            b.sync();
            const long asks = fake.readings;
            require(b.memory_available().value_or(0) == none - kBytes && fake.readings - asks < 10, "with no memory mapped by a peer a reading after a drop waits for nothing");
        }
        std::lock_guard<std::mutex> lock(fake.ranges_m);
        fake.counts = false, fake.late = 0, fake.used = 0;
        fake.sizes.clear(), fake.uncounted.clear();
    }
    // llmx_hc_mix_q8c's grid and teams at 4 roles, 64 down and 64 up blocks and 3 resident blocks a compute unit (gpu_shape::hc_q8_grid, hc_q8_teams): one team at 3 and 4 columns however wide the card, two from 5 on.
    const unsigned hc_cols[6] = {2, 3, 4, 5, 8, 15}, hc_units[3] = {60, 64, 128};
    const unsigned hc_want[3][6] = {{96, 112, 96, 128, 128, 128}, {96, 112, 128, 128, 128, 184}, {96, 112, 128, 144, 192, 184}};
    for (size_t u = 0; u < 3; ++u)
        for (size_t c = 0; c < 6; ++c) {
            const unsigned grid = (unsigned)gpu_shape::hc_q8_grid(hc_cols[c], 4, 64, 64, 3 * hc_units[u], hc_units[u]);
            const bool teams = gpu_shape::hc_q8_teams(hc_cols[c], grid, 64, 64);
            require(grid == hc_want[u][c] && teams == (hc_cols[c] >= 5), "llmx_hc_mix_q8c takes " + std::to_string(grid) + " blocks on " + (teams ? "two teams" : "one team") + " for " + std::to_string(hc_cols[c]) + " columns and " +
                                                                            std::to_string(hc_units[u]) + " compute units");
        }
    require(!gpu_shape::hc_q8_teams(5, 104, 64, 64) && gpu_shape::hc_q8_grid(5, 4, 64, 64, 120, 60) == 104, "5 columns keep one team where two teams' blocks are not resident");
    // 4 x 576 at a low rank of 64 has 16 down and 18 up blocks, so a team is 18 blocks: 36 resident blocks hold two teams and 35 hold one.
    for (const unsigned held : {35u, 36u}) {
        const unsigned grid = (unsigned)gpu_shape::hc_q8_grid(5, 4, 16, 18, held, 12);
        require(grid == held && gpu_shape::hc_q8_teams(5, grid, 16, 18) == (held == 36), "two teams each hold every up block where those outnumber the down blocks, " + std::to_string(held) + " resident blocks");
    }
    // The exact row block counts units in 32 bits: rows_launch takes 2^30 - 1 inputs, outputs or rows and refuses 2^30 by its own rule, not by the range check, over buffers that hold the call.
    {
        auto core = make_core();
        Backend& b = *core;
        core->profile().exact_cols_upto = 1;
        FakeApi::address_only = true;
        std::vector<std::unique_ptr<GpuBuffer<FakeApi>>> held;
        for (int i = 0; i < 3; ++i) held.push_back(std::make_unique<GpuBuffer<FakeApi>>(size_t(8) << 30, false, std::make_shared<Graves<FakeApi>>()));
        FakeApi::address_only = false;
        const char* const names[3] = {"inputs", "outputs", "rows"};
        fake.watching = true;
        for (int dim = 0; dim < 3; ++dim)
            for (const size_t n : {(size_t(1) << 30) - 1, size_t(1) << 30}) {
                size_t shape[3] = {1, 1, 2};
                shape[dim] = n;
                fake.watched.clear();
                std::string said;
                try {
                    b.matmul({quant::GGML_TYPE_F32, {held[0].get(), 0}}, {held[1].get(), 0}, {held[2].get(), 0}, shape[0], shape[1], shape[2], {}, Dtype::f32);
                    b.wait(b.submit());
                } catch (const std::exception& e) {
                    said = e.what();
                }
                const bool over = n >> 30;
                const size_t launches = std::count_if(fake.watched.begin(), fake.watched.end(), [](const auto& k) { return k.name == "llmx_matmul_rows_f32"; });
                // 2^30 - 1 rows pass the rule and meet the fake device's limit on a grid's height.
                require((said.find("fewer than 2^30 inputs, outputs and rows") != std::string::npos) == over && launches == (over || dim == 2 ? 0u : 1u),
                        "an exact product of " + std::to_string(n) + " " + names[dim] + " is " + (over ? "refused by its width" : "not refused by its width") + ": " + std::to_string(launches) + " launches, \"" + said + "\"");
            }
        fake.watching = false;
        fake.watched.clear();
    }
    // The dot module alone supplies all readers of the packed pair. The fake launch records the pointer without reading the matrix.
    {
        const unsigned saved_wave = fake.wave;
        fake.wave = 64;
        FakeApi::int16_dot_module = FakeApi::int16_image;
        auto gpu = make_core();
        Backend& b = *gpu;
        b.set_run_dtype(Dtype::int8, true);
        constexpr size_t width = 2560, rows = 640 * 512;
        // Construct the view directly so Backend::alloc does not enqueue a zero fill of the logical size.
        FakeApi::address_only = true;
        GpuBuffer<FakeApi> w(quant::row_bytes(quant::GGML_TYPE_Q8_0, width, rows), false, std::make_shared<Graves<FakeApi>>());
        GpuBuffer<FakeApi> u(w.size(), false, std::make_shared<Graves<FakeApi>>());
        FakeApi::address_only = false;
        const WeightView up{quant::GGML_TYPE_Q8_0, {&u, 0}};
        const WeightView gate{quant::GGML_TYPE_Q8_0, {&w, 0}};
        for (bool generic : {true, false}) {
            b.generic_kernels(generic);
            require(!b.repack_matrix(gate, width, rows), generic ? "generic leaves an expert-shaped matrix in file order" : "a dense matrix cannot take an expert layout");
        }
        const auto pack = [&](WeightView second, size_t experts = 512, size_t picks = 10) {
            return b.repack_experts(gate, second, width, 640, experts, picks);
        };
        b.generic_kernels(true);
        require(!pack(up), "generic leaves an expert pair in file order");
        b.generic_kernels(false);
        const auto live = b.take_kernel_paths().live;
        for (const char* row : {"repack:3", "moe_up:1", "moe_down:3", "routed_rows:9", "routed_glu:2", "routed_tile:1"})
            require(std::find(live.begin(), live.end(), row) != live.end(), std::string("dot module alone supplies ") + row);
        b.set_run_dtype(Dtype::f16, true);
        require(!pack(up), "only int8 may pack this expert pair");
        b.set_run_dtype(Dtype::int8, false);
        require(!pack(up), "disabled copies leave both stacks in file order");
        b.set_run_dtype(Dtype::int8, true);
        require(!pack(gate) && !pack(up, 511) && !pack(up, 512, 9), "aliases and other expert counts stay in file order");
        auto other = up;
        other.type = quant::GGML_TYPE_Q4_K;
        require(!pack(other), "a mixed pair stays in file order");
        other = up;
        other.data.offset = 1;
        require(!pack(other) && !w.layout && !w.pending && !u.layout && !u.pending, "a partial view leaves both stacks in file order");
        for (auto name : {"llmx_exp80_pack", "llmx_exp80_stream", "llmx_exp80_tile", "llmx_exp80_glu",
                          "llmx_exp80_g2", "llmx_exp80_g4", "llmx_exp80_g8", "llmx_exp80_up"}) {
            FakeApi::missing = name;
            auto core = make_core();
            core->set_run_dtype(Dtype::int8, true);
            require(!core->repack_experts(gate, up, width, 640, 512, 10) && !w.layout && !w.pending && !u.layout && !u.pending,
                    "a missing build prevents both Q8_0 packs");
        }
        FakeApi::missing = nullptr;
        fake.watched.clear();
        fake.watching = true;
        require(pack(up), "the whole pair takes the expert layout");
        b.wait(b.submit());
        fake.watching = false;
        const auto packs = [&]() {
            size_t launches = 0;
            for (const auto& k : fake.watched) launches += k.name == "llmx_exp80_pack";
            return launches;
        };
        require(packs() == 2 && w.layout && w.layout == u.layout && !pack(up), "both stacks packed once");
        // On a streamed upload the up stack can finish before the gate.
        // Leave the first word of each stack for a real write into the fake allocation.
        FakeApi::address_only = true;
        GpuBuffer<FakeApi> g2(w.size(), false, std::make_shared<Graves<FakeApi>>());
        GpuBuffer<FakeApi> u2(w.size(), false, std::make_shared<Graves<FakeApi>>());
        FakeApi::address_only = false;
        const unsigned word = 0;
        for (auto* stack : {&g2, &u2}) {
            stack->tracks = true;
            stack->note_write(sizeof(word), stack->size() - sizeof(word));
        }
        fake.watched.clear();
        fake.watching = true;
        require(b.repack_experts({gate.type, {&g2, 0}}, {up.type, {&u2, 0}}, width, 640, 512, 10) &&
                packs() == 0 && !g2.layout && !u2.layout && g2.pending && u2.pending, "both packs wait for complete stacks");
        b.write(u2, 0, &word, sizeof(word));
        b.wait(b.submit());
        require(packs() == 1 && !g2.layout && g2.pending && u2.layout == u.layout && !u2.pending, "only the up stack is ready");
        b.write(g2, 0, &word, sizeof(word));
        b.wait(b.submit());
        fake.watching = false;
        require(packs() == 2 && g2.layout == w.layout && !g2.pending && u2.layout == u.layout, "both stacks finish in the selected layout");
        FakeApi::address_only = true;
        GpuBuffer<FakeApi> dw(w.size(), false, std::make_shared<Graves<FakeApi>>());
        FakeApi::address_only = false;
        const WeightView down{gate.type, {&dw, 0}};
        const auto pack_down = [&](Backend& device) { return device.repack_experts(down, {}, 640, 2560, 512, 10); };
        b.generic_kernels(true);
        require(!pack_down(b), "generic leaves an expert down stack in file order");
        b.generic_kernels(false);
        for (auto name : {"llmx_exp20_tile", "llmx_exp20_g8", "llmx_exp20_row", "llmx_exp20_down"}) {
            FakeApi::missing = name;
            auto core = make_core();
            core->set_run_dtype(Dtype::int8, true);
            require(!pack_down(*core) && !dw.layout && !dw.pending, "a missing reader prevents the down repack");
        }
        FakeApi::missing = nullptr;
        dw.tracks = true;
        dw.note_write(sizeof(word), dw.size() - sizeof(word));
        require(pack_down(b) && !pack_down(b) && !dw.layout && dw.pending, "down repack waits for complete bytes and rejects duplicates");
        b.write(dw, 0, &word, sizeof(word));
        b.wait(b.submit());
        require(dw.layout && !dw.pending && !pack_down(b), "the routed down stack packs once");

        FakeApi::address_only = true;
        constexpr uint32_t q4 = quant::GGML_TYPE_Q4_K;
        GpuBuffer<FakeApi> g4(quant::row_bytes(q4, width, rows), false, std::make_shared<Graves<FakeApi>>());
        GpuBuffer<FakeApi> u4(g4.size(), false, std::make_shared<Graves<FakeApi>>());
        FakeApi::address_only = false;
        const auto pack_q4 = [&](Backend& device, size_t n = 512, size_t k = 10) {
            return device.repack_experts({q4, {&g4, 0}}, {q4, {&u4, 0}}, width, 640, n, k);
        };
        b.generic_kernels(true);
        require(!pack_q4(b), "generic leaves Q4_K experts in file order");
        b.generic_kernels(false);
        require(!pack_q4(b, 511) && !pack_q4(b, 512, 9), "only whole Q4_K stacks of the selected shape are packed");
        for (auto name : {"llmx_q4pair_pack", "llmx_q4pair_row", "llmx_q4pair_g2", "llmx_q4pair_g4", "llmx_q4pair_g8",
                          "llmx_q4pair_stream", "llmx_q4pair_mid", "llmx_q4pair_tile", "llmx_q4pair_up"}) {
            FakeApi::missing = name;
            auto core = make_core();
            core->set_run_dtype(Dtype::int8, true);
            require(!pack_q4(*core) && !g4.layout && !g4.pending && !u4.layout && !u4.pending, "a missing build prevents both Q4_K packs");
        }
        FakeApi::missing = nullptr;
        fake.watched.clear();
        fake.watching = true;
        require(pack_q4(b) && !pack_q4(b), "each Q4_K expert stack is packed just once");
        b.wait(b.submit());
        fake.watching = false;
        size_t stripes = 0;
        for (const auto& k : fake.watched) stripes += k.name == "llmx_q4pair_pack";
        require(stripes == 2 && g4.layout && g4.layout == u4.layout && g4.layout != w.layout && g4.layout != dw.layout,
                "the Q4_K gate and up stacks have a distinct layout from both Q8_0 layouts");
        // The base operations must still read the resident layouts if the outer step is not selected.
        const auto mixed = [&](size_t n, bool base) {
            constexpr size_t ne = 512, k = 10, ff = 640;
            const size_t routed = n * k * ff, slots = (routed + n * ff) * sizeof(float);
            const auto dense = [&](size_t in, size_t out) { return b.alloc(quant::row_bytes(gate.type, in, out)); };
            const auto input = b.alloc(n * width * 4), zero = b.alloc(n * width * 4), y = b.alloc(n * width * 4);
            const auto rb = b.alloc(ne * width * 4), gb = b.alloc(width * 4), rg = b.alloc(n * 4);
            const auto sg = dense(width, ff), su = dense(width, ff), sd = dense(ff, width);
            const auto scores = b.alloc(ne * n * 4), ids = b.alloc(n * k * 4), weights = b.alloc(n * k * 4);
            const auto go = b.alloc(slots), uo = b.alloc(slots), act = b.alloc(slots);
            const auto f32 = quant::GGML_TYPE_F32;
            std::vector<RowRun> runs, scratch;
            for (size_t r = 0; r < n; ++r) runs.push_back({r + 1, 1});
            MoeShared sh{Projection{{gate.type, {sg.get(), 0}}, {go.get(), routed}, ff},
                         Projection{{gate.type, {su.get(), 0}}, {uo.get(), routed}, ff},
                         {gate.type, {sd.get(), 0}}, {act.get(), routed}, Projection{{f32, {gb.get(), 0}}, {rg.get(), 0}, 1}, {}};
            const MoeStep m{Projection{{f32, {rb.get(), 0}}, {scores.get(), 0}, ne}, k, RouteRule::softmax(true), {ids.get(), 0}, {weights.get(), 0},
                            Projection{{q4, {&g4, 0}}, {go.get(), 0}, ff}, Projection{{q4, {&u4, 0}}, {uo.get(), 0}, ff},
                            down, {act.get(), 0}, &sh, zero.get(), &scratch, {}};
            b.sync();
            (void)b.take_kernel_paths();
            if (base) b.Backend::moe_step(m, {input.get(), 0}, {y.get(), 0}, width, n, {runs.data(), runs.size()}, Dtype::int8);
            else b.moe_step(m, {input.get(), 0}, {y.get(), 0}, width, n, {runs.data(), runs.size()}, Dtype::int8);
            b.sync();
            const auto seen = b.take_kernel_paths();
            const bool fused = !base && n <= 63;
            require(bool(seen.took.count("moe_step:0")) == fused, "the outer rule owns only fused steps");
            bool pair = false, stripe = false, pair_up = false, stripe_down = false;
            for (const auto& entry : seen.launches) {
                pair |= entry.first.find(" llmx_q4pair_") != std::string::npos;
                stripe |= entry.first.find(" llmx_exp20_") != std::string::npos;
                pair_up |= entry.first.find(" llmx_q4pair_up") != std::string::npos;
                stripe_down |= entry.first.find(" llmx_exp20_down") != std::string::npos;
            }
            require(pair && stripe && pair_up == fused && stripe_down == fused, "both readers use the resident layout on each step path");
        };
        for (size_t n : {1u, 5u, 52u, 63u, 64u}) {
            mixed(n, false);
            if (n <= 63) mixed(n, true);
        }
        const size_t size = quant::row_bytes(gate.type, 640, 2560);
        auto shared_down = b.alloc(size, Memory::device);
        const WeightView shared_view{gate.type, {shared_down.get(), 0}};
        require(b.resident_bytes(gate.type, 640, 2560, size, true, true) == b.allocation_bytes(size), "ordinary down matrices have no extra copy");
        require(!b.repack_matrix(shared_view, 640, 2560) && !as_gpu<FakeApi>(*shared_down).layout, "a dense matrix sharing the down shape stays in file order");
        fake.watched.clear();
        FakeApi::int16_dot_module = nullptr;
        fake.wave = saved_wave;
    }
    // A load copies an F32 router only where a launch reads the copy: a fused step's of 256 experts 2048 wide at int8, and a router of its own of 257 to 512 experts.
    {
        const unsigned saved_wave = fake.wave;
        fake.wave = 64;
        for (const auto& [dtype, wave, dot] : std::vector<std::tuple<Dtype, unsigned, bool>>{{Dtype::int8, 64, true}, {Dtype::f16, 64, true}, {Dtype::int8, 32, true}, {Dtype::int8, 64, false}}) {
            fake.wave = wave;
            FakeApi::int16_dot_module = dot ? FakeApi::int16_image : nullptr;
            const auto core = make_core();
            core->set_run_dtype(dtype, true);
            const auto copied = [&](size_t nin, size_t experts, MatrixReader reader = MatrixReader::product) {
                const uint32_t f32 = quant::GGML_TYPE_F32;
                const size_t bytes = quant::row_bytes(f32, nin, experts);
                const BufferPtr router = core->alloc(bytes, Memory::device);
                const bool priced = core->resident_bytes(f32, nin, experts, bytes, true, true, reader) != core->allocation_bytes(bytes);
                const bool made = core->repack_matrix({f32, {router.get(), 0}}, nin, experts, reader);
                require(priced == made, "a fit prices a router's copy exactly where a load makes it");
                return made;
            };
            require(copied(2048, 256) == (dtype == Dtype::int8 && wave == 64 && dot), "a step's router of 256 experts 2048 wide has a copy at int8 and 64-lane waves with the dot module alone");
            require(copied(2048, 1) == (dtype == Dtype::int8 && wave == 64 && dot), "a step's row gate 2048 wide has a copy at int8 and 64-lane waves with the dot module alone");
            require(!copied(2560, 512) && !copied(2560, 257), "a step's router past 256 experts has no copy, which no launch would read");
            require(copied(3072, 512, MatrixReader::router) && copied(2560, 257, MatrixReader::router), "a router of its own past 256 experts has the copy its one launch reads");
            require(!copied(3072, 256, MatrixReader::router) && !copied(3072, 513, MatrixReader::router), "a router of its own has no copy outside its launch's experts");
            if (dtype == Dtype::int8 && wave == 64 && dot) {
                const size_t copy = core->allocation_bytes(size_t(2) * 2048 * 256);
                const std::string two = repacked(*core, 2 * copy, quant::GGML_TYPE_F32, 2048, 256), one = repacked(*core, 2 * copy - 1, quant::GGML_TYPE_F32, 2048, 256);
                require(two == "110" && one == "100", "a repack budget counts a router's copy whole: " + two + " under two copies, " + one + " under a byte less");
                core->set_repack_budget(SIZE_MAX);
            }
            static_cast<Backend&>(*core).generic_kernels(true);
            require(!copied(3072, 512, MatrixReader::router), "no copy where the launch that reads it is off");
        }
        FakeApi::int16_dot_module = nullptr;
        fake.wave = saved_wave;
    }
    // The plan's fast paths hold their boxes to the edge, asked of the core's own tables with no device (twin_checks.hpp, fast_paths).
    require(twin_checks::plan_edges(row_of, row_at, require) > 0, "the plan's fast paths hold their boxes to the edge");
    {
        // Both Q8_0 repacks can hold 512 by 2560. Resolve the load's use before matching the shape.
        gpu_plan::Row pair[] = {*row_at(gpu_plan::Op::repack, 2), *row_at(gpu_plan::Op::repack, 3)};
        const gpu_plan::Call call{{quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q8_0, gpu_plan::kAnyType}, 512, 2560, 640, 10, gpu_plan::kInt8};
        require(gpu_plan::repack(pair, 3, call, true).pick == gpu_plan::Pick::expert_repack &&
                gpu_plan::repack(pair, 3, call, false).pick == gpu_plan::Pick::q8_tile_copy &&
                gpu_plan::repack(pair, 1, call, true).pick == gpu_plan::Pick::family, "a dense copy cannot hide or replace a missing expert reader");
    }
    {
        // The planar fours' box: whole MXFP4 stacks of 512 to 4096 inputs offered alone, and none past either edge, of odd rows or with a step's picks.
        gpu_plan::Row planar[] = {*row_at(gpu_plan::Op::repack, 6)};
        const auto packs = [&](size_t experts, size_t nin, size_t nout, size_t picks) {
            const gpu_plan::Call call{{quant::GGML_TYPE_MXFP4, gpu_plan::kAnyType, gpu_plan::kAnyType}, experts, nin, nout, picks, gpu_plan::kInt8};
            return gpu_plan::repack(planar, 1, call, true).pick == gpu_plan::Pick::mxfp4_planar_repack;
        };
        require(packs(8, 512, 640, 0) && packs(8, 4096, 640, 0) && packs(2, 512, 4, 0) && packs(2, 4096, 4, 0) && !packs(8, 384, 640, 0) && !packs(8, 4224, 640, 0) &&
                !packs(8, 576, 640, 0) && !packs(8, 512, 642, 0) && !packs(1, 512, 640, 0) && !packs(8, 4096, 640, 2), "the planar fours take whole stacks of 512 to 4096 inputs alone");
    }
    // The bad calls every backend refuses (op_refusals.hpp), none of which reaches the device.
    {
        std::string why;
        try { op_refusals::check(*make_core(), {"fake: "}); } catch (const std::exception& e) { why = e.what(); }
        require(why.empty(), "the bad calls every backend checks are refused by the core in its own words" + (why.empty() ? why : ": " + why));
    }
    // Packing rows of no values launches nothing, whatever stride keeps the empty rows apart.
    {
        auto core_p = make_core();
        Backend& b = *core_p;
        const BufferPtr mem = b.alloc(64 * sizeof(float));
        b.wait(b.submit());
        fake.watched.clear();
        fake.watching = true;
        b.model_format_pack({mem.get(), 0}, 1, {mem.get(), 32}, 2, 0, ModelFormat::fp8_power);
        b.wait(b.submit());
        fake.watching = false;
        require(fake.watched.empty(), "packing rows of no values launches nothing");
    }
    // The fused mHC launch reads its norm weight beside the coefficients' writes, so a weight over their last float is refused and one right after it runs.
    {
        auto core_p = make_core();
        Backend& b = *core_p;
        const BufferPtr mem = b.alloc(256 * sizeof(float));
        const auto at = [&](size_t offset) { return Slice{mem.get(), offset}; };
        const auto refusal = [&](size_t w) -> std::string {
            try { b.hc_coeffs_collapse(at(0), at(4), at(8), at(64), at(128), at(192), at(200), 1e-6f, 1, at(240), at(220), at(w), 1, 2, 4, 1e-6f); }
            catch (const std::exception& e) { return e.what(); }
            return "";
        };
        require(refusal(11) == "fake: mHC coefficient outputs overlap their inputs", "a norm weight over the coefficients the fused mHC launch writes is refused");
        require(refusal(12).empty(), "the fused mHC launch takes a norm weight right after the coefficients");
    }
    // A table of 64 rows fits a rule id and one of 65 does not (gpu_plan::sound, kRuleRows).
    {
        constexpr gpu_plan::Row most[gpu_plan::kRuleRows] = {}, over[gpu_plan::kRuleRows + 1] = {};
        gpu_plan::Row edge[1] = {};
        auto& row = edge[0];
        row.need_kernels[gpu_plan::kLaunchSlots - 1] = 1;
        row.need_kernels[gpu_plan::kLaunchSlots] = 2;
        row.built = 3;
        require(gpu_plan::sound(edge) && gpu_plan::launches(row, 0) == gpu_plan::kLaunchSlots - 1 &&
                gpu_plan::launches(row, 1) == -1 && gpu_plan::launches(row, 2) == gpu_plan::kLaunchSlots,
                "a dependency does not share the optional launch counter");
        ++row.own;
        require(!gpu_plan::sound(edge) && gpu_plan::launches(row, 1) == -1, "a row cannot claim the optional launch counter");
        require(gpu_plan::sound(most) && !gpu_plan::sound(over), "a plan table holds up to 64 rows, each with a rule id of its own");
    }
    // Why no row decided a launch: kernel 4 is in no row, 5 only in a row that is not live, 6 in that row and in a live one; a kernel a row needs beside its own is not launched by it.
    {
        gpu_plan::Row off{}, on{};
        off.need_kernels[0] = 5 + 1, off.need_kernels[1] = 6 + 1, off.own = 2;
        on.need_kernels[0] = 6 + 1, on.need_kernels[1] = 7 + 1, on.own = 1;
        uint64_t live[(size_t)gpu_plan::Op::kOps] = {};
        live[1] = 1;
        const auto planted = [&](size_t id) -> const gpu_plan::Row* { return id == 0 ? &off : id == gpu_plan::kRuleRows ? &on : nullptr; };
        KernelPaths p;
        size_t counts[8] = {0, 0, 0, 0, 1, 2, 3, 4};
        gpu_plan::record_unplanned(p, live, counts, planted, [](size_t k) { return "k" + std::to_string(k); });
        require(p.unplanned == decltype(p.unplanned){{"no_row k4", 1}, {"row_off k5", 2}, {"row_passed k6", 3}, {"no_row k7", 4}}, "a launch no row decided is recorded behind the reason: no row launches it, its rows are off, or a live one was passed by");
        require(std::all_of(std::begin(counts), std::end(counts), [](size_t n) { return !n; }), "reading the record starts its counts again");
    }
    // A ring takes the engine the fewest are on, its owner's other ring's last, and one it shared, or took while the runtime called every engine busy, is free again once every ring on it let go.
    {
        CopyEngines held;
        CopyEngine a, b, c, d, other;
        a.device = b.device = c.device = d.device = 1, other.device = 2;
        held.take(a, 0b110, 0b110), held.take(b, 0b110, 0b110), held.take(c, 0b110, 0b110), held.take(other, 0b110, 0b110);
        require(a.id == 0b100 && b.id == 0b010 && !a.shared && !b.shared && other.id == 0b100 && !other.shared, "two rings of a device are not on two engines, or another device's ring counts there");
        require(c.id == 0b100 && c.shared, "a ring past the last free engine does not share the highest");
        held.release(a), held.take(d, 0b110, 0b110);
        require(d.shared, "an engine counts as free while a ring that shared it is still on it");
        held.release(c), held.release(d), held.take(a, 0b110, 0b110);
        require(a.id == 0b100 && !a.shared, "an engine every ring let go still counts as shared");
        CopyEngine none;
        none.device = 1, held.take(none, 0, 0), held.release(none);
        require(!none.id && !none.shared, "a device with no engine gave one");
        // Two owners with a ring each way, in either order of opening: no owner has both its rings on one engine.
        for (const bool in_turn : {false, true}) {
            CopyEngines both;
            CopyEngine ring[2][2];
            for (int i = 0; i < 4; ++i) {
                const int owner = in_turn ? i / 2 : i % 2, way = in_turn ? i % 2 : i / 2;
                CopyEngine& e = ring[owner][way];
                e.device = 1, both.take(e, 0b110, 0b110, way ? ring[owner][0].id : 0);
            }
            require(ring[0][0].id != ring[0][1].id && ring[1][0].id != ring[1][1].id && ring[1][1].shared, "an owner's copies back stand on the engine of its landings beside another owner's rings");
        }
        CopyEngines few;
        CopyEngine e[4];
        for (CopyEngine& x : e) x.device = 1, few.take(x, 0b110, 0b110);
        require(e[2].id == 0b100 && e[3].id == 0b010, "a fourth ring is not on the engine the fewest are on");
        CopyEngine only;
        only.device = 3, few.take(only, 0b010, 0b010, 0b010);
        require(only.id == 0b010, "a device with one engine gave its owner's second ring none");
        // The runtime calls the engine no ring holds busy as the ring back opens: it is taken all the same, and between two unheld ones the idle one is.
        CopyEngines moment;
        CopyEngine there, back, first;
        there.device = back.device = 1, first.device = 2;
        moment.take(there, 0b110, 0b110), moment.take(back, 0b110, 0b100, there.id), moment.take(first, 0b110, 0b010);
        require(there.id == 0b100 && back.id == 0b010 && !back.shared, "a ring back shares its owner's landing engine since the free one was busy as it opened");
        require(first.id == 0b010, "a ring takes a busy engine where an idle one is as free of rings");
    }
    // An unregistration waits for its device's streams: meanwhile another address registers, and the same address registers only after it.
    {
        std::vector<char> a(64), b(64);
        bool ok = register_host<FakeApi>(a.data(), a.size());
        fake.unregister_holds = true;
        std::thread drop([&] { unregister_host<FakeApi>(a.data()); });
        while (!fake.unregistering) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::atomic<bool> other{false}, again{false};
        std::thread beside([&] { other = register_host<FakeApi>(b.data(), b.size()); });
        for (int i = 0; i < 2000 && !other; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::thread same([&] { again = register_host<FakeApi>(a.data(), a.size()); });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        ok = ok && other && !again;
        fake.unregister_holds = false;
        drop.join(), beside.join(), same.join();
        ok = ok && again;
        unregister_host<FakeApi>(a.data()), unregister_host<FakeApi>(b.data());
        require(ok, "a registration waits for an unregistration of its own address and for no other");
    }
    // A held launch's argument bytes are the same whatever memory the Args was made in, the gaps alignment leaves included, since a run's key is those bytes (Runs).
    {
        alignas(Args) unsigned char m0[sizeof(Args)], m1[sizeof(Args)];
        std::memset(m0, 0xA5, sizeof m0);
        std::memset(m1, 0x5A, sizeof m1);
        const float* p = nullptr;
        const Args* a0 = new (m0) Args(p, 7, p, 3ull);
        const Args* a1 = new (m1) Args(p, 7, p, 3ull);
        require(a0->size == 32 && a1->size == 32 && std::memcmp(a0->bytes, a1->bytes, a0->size) == 0, "a launch's arguments are the same bytes wherever they were made, the gap after an int before a pointer zeroed");
    }
    // The spans a launch names in its seen slots: each allocation an argument word falls in once, by its base, a view inside another by its own base, nothing for other words, and a refusal past the slots (docs/TESTS.md).
    {
        Allocations seen;
        alignas(8) static unsigned char mem[4096];
        seen.add(mem, 1024);
        seen.add(mem + 1024, 1024);
        seen.add(mem + 1536, 256);
        const uint64_t words[6] = {(uint64_t)(uintptr_t)(mem + 8), (uint64_t)(uintptr_t)(mem + 1023), 7, (uint64_t)(uintptr_t)(mem + 1600), (uint64_t)(uintptr_t)(mem + 1100), (uint64_t)(uintptr_t)(mem + 3000)};
        void* out[4];
        seen.name((const uint8_t*)words, sizeof words, out, 4);
        require(out[0] == mem && out[1] == mem + 1536 && out[2] == mem + 1024 && !out[3], "a launch names each allocation its argument words fall in once, a view by its own base, and nothing for other words");
        seen.drop(mem + 1536);
        seen.name((const uint8_t*)words, sizeof words, out, 4);
        require(out[0] == mem && out[1] == mem + 1024 && !out[2], "a dropped span is no longer named");
        bool refused = false;
        try { seen.name((const uint8_t*)words, sizeof words, out, 1); } catch (const std::logic_error&) { refused = true; }
        require(refused, "arguments naming more allocations than the slots are refused");
    }
    // Only a call with a struct holding device pointers takes the seen slots: scalars, pointers and a struct saying it holds none do not.
    {
        const float* x = nullptr;
        require(!Args(1u, x, 2.0f).named && !Args(SeenPlain{{}, 3}, x).named && Args(x, SeenPtrs{x, 4}).named && Args(SeenPlain{{}, 3}, SeenPtrs{x, 4}).named, "the seen slots go only to calls passing a struct of device pointers");
    }
    {
        // An R9700 under HIP reads a prompt in passes of 2048 rows alone, and a stage of a split keeps the model's pass; a device without a row keeps the model's pass (docs/DEVICE-TUNING.md, The R9700's ROCm prompt pass).
        const size_t plain = make_core()->prompt_rows(1, 1);
        fake.device = "AMD Radeon AI PRO R9700 gfx1201", fake.driver = "HIP 70253021";
        auto core_p = make_core();
        fake.device = "fake", fake.driver = "fake 1";
        const Backend& b = *core_p;
        require(plain == 0 && b.prompt_rows(1, 1) == 2048 && b.prompt_rows(2, 1) == 2048 && b.prompt_rows(1, 2) <= 512,
                "an R9700 under HIP takes 2048 prompt rows a pass alone and the model's pass as a stage of a split");
        DeviceCaps r9700;
        r9700.device = "AMD Radeon AI PRO R9700 gfx1201", r9700.driver = "HIP 70253021";
        require(profile_for(r9700).gated_shared_from == 257, "the R9700's HIP row keeps gated shared attention from 257 positions beside its prompt rows");
    }
    {
        // profile_for takes the first row that matches, so an earlier row whose device and driver a later row's contain leaves the later row unreachable.
        size_t n = 0;
        const TunedDevice* t = tuned_devices(n);
        bool shadowed = false;
        for (size_t i = 0; i < n; ++i)
            for (size_t j = i + 1; j < n; ++j)
                shadowed = shadowed || (std::string(t[j].device).find(t[i].device) != std::string::npos && std::string(t[j].driver).find(t[i].driver) != std::string::npos);
        require(n > 0 && !shadowed, "no row of tuned_devices is shadowed by an earlier row whose device and driver it contains");
    }
    {
        auto core_p = make_core();
        GpuBackend<FakeApi>& core = *core_p;
        Backend& b = core;
        require(b.identity() == "fake fake; fake 1", "identity names the backend, the device and its driver: " + b.identity());
        b.relaxed_numerics(true);
        require(b.identity() == "fake fake; fake 1; relaxed numerics", "identity names --numerics relaxed, whose sums differ: " + b.identity());
        b.relaxed_numerics(false);
        require(fake.modules == 3, "the f32, int16 and tile modules load and a missing dot module is refused, not fatal");

        // A buffer written and read back, then a ticket for the work before it.
        std::vector<float> in(4096), out(4096, -1.0f);
        for (size_t i = 0; i < in.size(); ++i) in[i] = (float)i * 0.5f - 7.0f;
        BufferPtr buf = b.alloc(in.size() * sizeof(float), Memory::device);
        b.write(*buf, 0, in.data(), in.size() * sizeof(float));
        b.read(*buf, 0, out.data(), out.size() * sizeof(float));
        require(std::memcmp(in.data(), out.data(), in.size() * sizeof(float)) == 0, "16 KiB written to a device buffer reads back the same");
        BufferPtr other = b.alloc(1024 * sizeof(float), Memory::device);
        b.copy(*other, 0, *buf, 512 * sizeof(float), 1024 * sizeof(float));
        std::vector<float> part(1024);
        b.read(*other, 0, part.data(), part.size() * sizeof(float));
        require(std::memcmp(part.data(), in.data() + 512, part.size() * sizeof(float)) == 0, "a copy between buffers at an offset moves those bytes");
        {
            // The expert ring's ticket is written through the device's address of host memory, which HIP may map away from the host's.
            fake.mirror = uintptr_t(1) << 40;
            BufferPtr words = b.alloc(4 * sizeof(uint64_t), Memory::host_coherent);
            require(!b.ticket_expert_slots(*words, 2 * sizeof(uint64_t), 77), "a ticket is taken before the load opened the copies back");
            format::ReadQueue reads;
            ExpertTier tier(4096, 1, 0, [] { return std::optional<size_t>(size_t(1) << 30); }, reads);
            ExpertSlots tiered;
            tiered.tier = &tier, tiered.tier_layer = tier.add_layer(1, 1, tiered.shape(), {}, {});
            b.ready_frames(tiered);
            const long host_words = fake.host_words;
            require(b.ticket_expert_slots(*words, 2 * sizeof(uint64_t), 77), "a device takes an expert ring ticket");
            b.wait_expert_slots();
            fake.mirror = 0;
            require(fake.host_words == host_words, "an expert ring ticket is written through the device's address of host memory, not the host's");
            require(static_cast<const uint64_t*>(words->host_ptr())[2] == 77, "an expert ring ticket lands in its word, read at the host's address");
        }
        {
            // Two slots of one pool hold experts of layers whose frames start their stacks at different bytes, and one call copies each at its own layer's.
            const size_t stride[3] = {64, 32, 96};
            const ExpertShape packed(stride), shifted(stride, {}, {64, ExpertShape::kAny, ExpertShape::kAny});
            backend::ExpertSlots c;
            c.slots = 2, c.n_expert = 2;
            BufferPtr dst[3];
            std::vector<uint8_t> stack[3];
            for (size_t i = 0; i < 3; ++i) {
                for (size_t k = 0; k < 2 * stride[i]; ++k) stack[i].push_back(uint8_t(31 * i + k + 1));
                dst[i] = b.alloc(stack[i].size());
                b.write(*dst[i], 0, stack[i].data(), stack[i].size());
                c.stack[i].dst = dst[i].get(), c.stack[i].stride = stride[i];
            }
            b.wait(b.submit());
            std::vector<uint8_t> frame[2] = {std::vector<uint8_t>(packed.end), std::vector<uint8_t>(shifted.end)};
            const uint32_t slots[2] = {1, 0};
            uint8_t* const to[2] = {frame[0].data(), frame[1].data()};
            const ExpertShape* const shapes[2] = {&packed, &shifted};
            require(b.queue_expert_slots(c, slots, to, shapes, 2, b.last_ticket()), "a device queues the copies of two slots");
            b.wait_expert_slots();
            bool same = true;
            for (size_t p = 0; p < 2; ++p)
                for (size_t i = 0; i < 3; ++i) same = same && std::memcmp(to[p] + shapes[p]->at[i], stack[i].data() + slots[p] * stride[i], stride[i]) == 0;
            require(same, "a slot's stacks are copied back at the offsets of the layer whose expert it holds");
        }
        const auto t = b.submit();
        b.wait(t);
        require(b.done(t), "a ticket waited on is done");

        // A copy back names the submission that ends the slots' last writes: refused while it runs, since the engine reads past the device's cache, and right after it, each stack at its offset in the frame.
        {
            const size_t stride = 256, slots = 3;
            std::vector<uint8_t> bytes(stride * slots), frame(4 * stride, 0xee);
            for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = uint8_t(i * 7 + 3);
            BufferPtr dst[2] = {b.alloc(bytes.size(), Memory::device), b.alloc(bytes.size(), Memory::device)};
            ExpertSlots c;
            c.slots = slots;
            for (int i = 0; i < 2; ++i) b.write(*dst[i], 0, bytes.data(), bytes.size()), c.stack[i].dst = dst[i].get(), c.stack[i].stride = stride;
            b.wait(b.submit());
            const uint32_t slot = 2;
            uint8_t* const to = frame.data();
            const ExpertShape shape = c.shape();
            const ExpertShape* const as = &shape;
            bool refused = false;
            try {
                (void)b.queue_expert_slots(c, &slot, &to, &as, 1, b.last_ticket() + 1);
            } catch (const std::logic_error&) {
                refused = true;
            }
            require(refused && std::count(frame.begin(), frame.end(), 0xee) == (ptrdiff_t)frame.size(), "a slot is copied back before the submission that filled it ended");
            require(b.queue_expert_slots(c, &slot, &to, &as, 1, b.last_ticket()), "a slot is copied back after its submission");
            b.wait_expert_slots();
            for (int i = 0; i < 2; ++i) require(!std::memcmp(frame.data() + shape.at[i], bytes.data() + slot * stride, stride), "a slot copied back lands at its stack's offset in the frame");
        }

        // Copies between begin_beside and submit_beside run on a stream of their own, and their ticket stands apart from the main stream's.
        {
            BufferPtr host = b.alloc(1024 * sizeof(float), Memory::host_visible);
            b.copy(*host, 0, *buf, 0, 1024 * sizeof(float));
            const auto main_ticket = b.submit();
            int* const main_stream = fake.copy_stream;
            const long streams = fake.streams;
            b.begin_beside();
            b.copy(*host, 0, *buf, 512 * sizeof(float), 1024 * sizeof(float));
            const auto side_ticket = b.submit_beside();
            require(fake.copy_stream != main_stream && fake.streams == streams + 1, "copies between begin_beside and submit_beside run on a second stream, made once");
            int* const side_stream = fake.copy_stream;
            const auto waited = [&](int* waiting, int* on) { return std::find(fake.stream_waits.begin(), fake.stream_waits.end(), std::make_pair(waiting, on)) != fake.stream_waits.end(); };
            fake.stream_waits.clear();
            b.begin_beside();
            require(waited(side_stream, main_stream), "the beside stream waits on the device for the main stream's work recorded before begin_beside");
            b.copy(*host, 0, *buf, 0, 1024 * sizeof(float));
            const auto again = b.submit_beside();
            require(fake.streams == streams + 1 && again == side_ticket + 1 && side_ticket == main_ticket + 1, "the beside stream's tickets number with the main stream's, on one stream");
            fake.stalled = side_stream;
            require(!b.done(again), "a beside ticket whose copies still run is not done");
            fake.stream_waits.clear();
            b.copy(*other, 0, *buf, 0, 1024 * sizeof(float));
            b.wait_device(again);
            const auto after = b.submit();
            require(fake.copy_stream == main_stream && after == again + 1, "work after a beside submission runs on the main stream");
            require(waited(main_stream, side_stream), "work after wait_device waits on the device for the beside ticket");
            b.wait(after);
            require(b.done(after) && !b.done(again), "waiting on the main stream's later ticket does not retire a beside ticket still running");
            fake.stalled = nullptr;
            require(b.done(side_ticket) && b.done(again) && b.done(after), "every ticket is done once both streams have reached it");
            require(b.runs_beside(), "a GPU backend runs copies beside its work");
            b.begin_beside();
            b.copy(*host, 0, *buf, 0, 1024 * sizeof(float));
            const auto last = b.submit_beside();
            b.sync();
            require(last > after && b.done(last), "a sync retires the beside stream too");
            std::vector<float> got(1024);
            b.read(*host, 0, got.data(), got.size() * sizeof(float));
            require(std::memcmp(got.data(), in.data(), got.size() * sizeof(float)) == 0, "what a beside copy wrote reads back");
        }

        // A device buffer takes its bytes from the commit a load holds and a host one leaves the hold as it is; only Windows holds any (issue 2956).
        {
            core::CommitHold& hold = core::commit_hold();
            const size_t bytes = size_t(4) << 20, takes = core::device_commit(bytes), whole = size_t(64) << 20, held = hold.hold(whole);
            require(held == (core::commit_room() ? whole : 0), "a load's commit is held where the system states a room: " + std::to_string(held));
            const auto graves = std::make_shared<Graves<FakeApi>>();
            const GpuBuffer<FakeApi> on_host(bytes, true, graves);
            require(hold.held() == held, "a host buffer leaves the commit hold at " + std::to_string(hold.held()) + " of " + std::to_string(held));
            const GpuBuffer<FakeApi> on_device(bytes, false, graves);
            const size_t gave = held - hold.held();
            require(held ? gave >= takes && gave < takes + (size_t(64) << 10) : !gave, "a device buffer of " + std::to_string(bytes) + " bytes takes " + std::to_string(gave) + " from the commit hold");
            hold.drop();
        }

        // The time a driver kept the queues stopped is read as the backend opens and by its watch, and one line of the process tells of it once it is long enough.
        {
            std::mutex said_m;
            std::vector<std::string> said;
            core::LiveLine shown = core::hold_live_line([&](const std::string& line) {
                std::lock_guard<std::mutex> lock(said_m);
                said.push_back(line);
            });
            const std::optional<uint64_t> silent = make_core()->held_queues.ms();
            fake.stopped = (int64_t)HeldQueues::kTold - 1;
            std::optional<uint64_t> first, later, second;
            size_t quiet = 1;
            {
                const auto a = make_core(), c = make_core();
                first = a->held_queues.ms();
                {
                    std::lock_guard<std::mutex> lock(said_m);
                    quiet = said.size();
                }
                fake.stopped = 354;
                for (const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(20); std::chrono::steady_clock::now() < until && (a->held_queues.ms() != 354u || c->held_queues.ms() != 354u);)
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                later = a->held_queues.ms(), second = c->held_queues.ms();
            }
            fake.stopped = -1;
            core::hold_live_line(std::move(shown));
            require(!silent, "a driver that does not say how long it stopped the queues is not read as 0");
            require(first == HeldQueues::kTold - 1 && !quiet, "a short stop is counted and not told");
            require(later == 354u && second == 354u, "the watch takes a driver's later count, on every device");
            require(said.size() == 1 && said[0].find("queues stopped for 354 ms in all so far, the last time because a test says so;") != std::string::npos, "a long stop is told once a process, with its time and cause: " + std::to_string(said.size()) + " lines");
        }
#if defined(__linux__)
        // KfdHolds over a pipe of events and a directory as the driver has them: the process's pid comes from the first stop, another event or process names nothing, and a count that is not there is not 0.
        {
            char dir[] = "/tmp/llmx-kfd-XXXXXX";
            int ends[2] = {-1, -1};
            require(mkdtemp(dir) && pipe(ends) == 0 && fcntl(ends[0], F_SETFL, O_NONBLOCK) == 0, "the driver's stand-in could not be made");
            const std::string at = dir, stats = at + "/4711/stats_5593";
            std::filesystem::create_directories(stats);
            std::ofstream(stats + "/evicted_ms") << "354\n";
            const auto send = [&](const std::string& s) { require(write(ends[1], s.data(), s.size()) == (ssize_t)s.size(), "an event could not be sent"); };
            {
                KfdHolds holds(ends[0], 5593, at + "/", 0);
                const auto none = holds.read();
                send("a 12 -4712 15d9 R\n");
                const auto other = holds.read();
                send("9 13 -4711 15d9 1\na 14 -4711 15d9 R\n9 15 -4712 15d9 2\n");
                const auto stopped = holds.read();
                send("9 16 -4711 15d9 2\n");
                const auto moved = holds.read();
                std::filesystem::remove(stats + "/evicted_ms");
                const auto gone = holds.read();
                require(none && !none->ms && other && !other->ms, "a process the driver never stopped was not read as 0 ms");
                require(stopped && stopped->ms == 354 && stopped->why && std::strstr(stopped->why, "host memory"), "the driver's count and cause of this process were not read");
                require(moved && moved->why && std::strstr(moved->why, "buffers of its own"), "a later stop's cause was not read");
                require(!gone, "a count that is not there was read");
            }
            close(ends[1]);
            std::filesystem::remove_all(at);
            require(!KfdHolds(-1, 5593, at + "/", 0).read(), "a process without a pid or events was read");
        }
#endif

        // A wait past its limit goes on: one line names the device and the ticket and comes again as the wait has doubled, any thread reads that it lasts, and its end is told.
        {
            std::mutex said_m;
            std::vector<std::string> said;
            core::LiveLine shown = core::hold_live_line([&](const std::string& line) {
                std::lock_guard<std::mutex> lock(said_m);
                said.push_back(line);
            });
            const auto lines = [&] {
                std::lock_guard<std::mutex> lock(said_m);
                return said;
            };
            // At the limit a device has, which no thread held up on a loaded host reaches.
            b.copy(*other, 0, *buf, 0, 1024 * sizeof(float));
            b.wait(b.submit());
            const bool quiet = lines().empty() && b.long_waits.seconds() == 0;
            b.long_waits.limit = std::chrono::milliseconds(20);
            b.copy(*other, 0, *buf, 0, 1024 * sizeof(float));
            fake.stalled = fake.copy_stream.load();
            const auto stuck = b.submit();
            // Two threads wait for it, and one of them writes the lines.
            std::atomic<int> ended{0};
            std::thread waiters[2];
            for (std::thread& w : waiters) w = std::thread([&] { b.wait(stuck), ++ended; });
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(20);
            while (lines().size() < 3 && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            const std::vector<std::string> during = lines();
            const double lasted = b.long_waits.seconds();
            const int early = ended;
            fake.stalled = nullptr;
            for (std::thread& w : waiters) w.join();
            const std::vector<std::string> after = lines();
            const double left = b.long_waits.seconds();
            core::hold_live_line(std::move(shown));
            b.long_waits.limit = backend::LongWaits::kLimit;
            const std::string name = "fake:0: the wait for submission " + std::to_string(stuck) + " ";
            require(quiet, "a wait within its limit says nothing");
            require(during.size() >= 3 && !early, "a wait past its limit goes on and says so again");
            for (const std::string& line : during) require(line.rfind(name + "has not ended after ", 0) == 0, "a long wait's line names the device and the ticket: " + line);
            // Looks at 20, 40 and 80 ms or later; two tellers would have written 3 lines by 40 ms.
            require(lasted >= 0.08, "a long wait is told as it has doubled, by one of its waiters, and any thread reads how long it has lasted");
            require(left == 0, "a wait that ended is not read as lasting");
            require(std::any_of(after.begin(), after.end(), [&](const std::string& line) { return line.rfind(name + "ended after ", 0) == 0; }), "a long wait's end is told");
        }

        // A refused allocation is an error that names the backend and the call.
        fake.refuse_malloc = true;
        bool named = false;
        try {
            BufferPtr big = b.alloc(size_t(64) << 20, Memory::device);
        } catch (const std::exception& e) {
            const std::string w = e.what();
            named = w.find("fake: ") == 0 && w.find("REFUSED") != std::string::npos;
            std::printf("  refused: %s\n", e.what());
        }
        fake.refuse_malloc = false;
        require(named, "a refused allocation throws with the backend's prefix and the driver's reason");
        // One refused for want of memory also gives its size and the device's reading, and says where that reading leaves out what other programs hold.
        for (const bool counts : {true, false}) {
            FakeApi::counts_others = counts;
            fake.refuse_from = 0;
            std::string said;
            try {
                BufferPtr big = b.alloc(size_t(64) << 20, Memory::device);
            } catch (const std::bad_alloc& e) {
                said = e.what();
            }
            fake.refuse_from = SIZE_MAX;
            std::printf("  full: %s\n", said.c_str());
            require(said.find("fake: ") == 0 && said.find("67108864 bytes") != std::string::npos && said.find("1073741824 of 2147483648 bytes free") != std::string::npos,
                    "an allocation a full device refuses names its size and the device's free memory");
            require((said.find("other programs") != std::string::npos) == !counts, "and says so only where the reading leaves out what other programs hold");
        }
        FakeApi::counts_others = true;
        b.add({buf.get(), 0}, {buf.get(), 0}, 1024);
        require(b.kernel_times().kernels.empty(), "a backend made without diagnostics times nothing");
    }
    {
        // A diagnostics backend times each kernel, copy and fill it issues, read once.
        fake.waited_word = nullptr;
        auto timed_p = make_core(0, true);
        GpuBackend<FakeApi>& timed = *timed_p;
        Backend& b = timed;
        BufferPtr buf = b.alloc(4096 * sizeof(float), Memory::device);
        std::vector<float> in(4096, 1.0f);
        b.write(*buf, 0, in.data(), in.size() * sizeof(float));
        b.add({buf.get(), 0}, {buf.get(), 0}, 1024);
        BufferPtr other = b.alloc(1024 * sizeof(float), Memory::device);
        b.copy(*other, 0, *buf, 0, 1024 * sizeof(float));
        b.read(*buf, 0, in.data(), 1024 * sizeof(float));
        const Backend::KernelTimes t = b.kernel_times();
        std::string names;
        for (const auto& k : t.kernels) names += " " + k.first;
        require(names == " copy fill llmx_add readback upload" && t.dispatches == 1 && t.gaps.size() == 5 && t.unresolved == 0,
                "a diagnostics backend times its fills, upload, kernel, device copy and readback apart:" + names);
        // The flush that issues a kernel for the first time waits behind no word, since a first launch behind a closed gate can hang (docs/src/backends-gpu.md).
        require(!fake.waited_word.load(), "a diagnostics backend's flush with a kernel's first launch waits behind no gate word");
        // Every later flush waits behind a word the host sets once the flush has issued every op, so the host's time to issue them is idle before the first (docs/src/backends-gpu.md).
        b.add({buf.get(), 0}, {buf.get(), 0}, 1024);
        (void)b.submit();
        require(fake.first_wait_closed, "the timing gate is closed when the first gated flush issues its wait");
        uint64_t* const gate = fake.waited_word;
        require(gate && *gate >= fake.waited_value && fake.waited_value > 0, "a diagnostics backend's flush waits behind its gate word and releases it");
        fake.refuse_launch = true;
        bool refused = false;
        try {
            b.add({buf.get(), 0}, {buf.get(), 0}, 1024);
            (void)b.submit();
        } catch (const std::exception&) {
            refused = true;
        }
        fake.refuse_launch = false;
        require(refused && gate && fake.waited_word == gate && *gate >= fake.waited_value, "a flush whose launch is refused releases its gate word");
        (void)b.kernel_times();
        // A reading times its first 4096 ops and counts the rest, so a section past the cap says how much of it went untimed.
        for (size_t i = 0; i < 4100; ++i) b.add({buf.get(), 0}, {buf.get(), 0}, 1024);
        const Backend::KernelTimes capped = b.kernel_times();
        require(capped.ops == 4096 && capped.untimed == 4 && capped.dispatches == 4096, "a reading past the cap times 4096 ops and counts the rest: " + std::to_string(capped.untimed));
        require(b.kernel_times().untimed == 0, "the next reading counts its own ops past the cap");
        require(b.kernel_times().kernels.empty(), "a reading starts the next interval empty");
        b.add({buf.get(), 0}, {buf.get(), 0}, 1024);
        fake.refuse_elapsed = true;
        const Backend::KernelTimes lost = b.kernel_times();
        fake.refuse_elapsed = false;
        require(lost.kernels.empty() && lost.dispatches == 0 && lost.unresolved == 1, "an op whose events give no time is counted as unresolved, not timed");
        // It times each kernel, so a run it sees again still launches one kernel at a time.
        for (int pass = 0; pass < 3; ++pass) {
            for (int k = 0; k < 32; ++k) b.add({buf.get(), 0}, {buf.get(), 0}, 1024);
            b.wait(b.submit());
        }
        (void)b.kernel_times();
        require(timed.take_runs() == std::pair<size_t, size_t>{0, 0}, "a diagnostics backend launches no runs");
        // Where an event recorded behind running work may carry an early time (Api::early_stamps), a flush waits for the flush before it, so its start events are recorded on a stream with nothing ahead of the gate.
        timed.profile().dispatch_chunk = 1;
        long behind[2];
        for (const bool early : {false, true}) {
            FakeApi::early_stamps = early;
            fake.deferred = true;
            fake.waits_behind = 0;
            for (int k = 0; k < 8; ++k) b.add({buf.get(), 0}, {buf.get(), 0}, 1024);
            behind[early] = fake.waits_behind;
            require(b.kernel_times().coarse == early, "a reading says its short ops are not measured where events are stamped early, and only there");
            fake.deferred = false;
        }
        FakeApi::early_stamps = false;
        require(behind[0] > 0 && behind[1] == 0, "a timing flush waits for the one before it where events are stamped early, and only there: " + std::to_string(behind[0]) + " and " + std::to_string(behind[1]) + " of 8 gates behind running work");
    }
    // Copies between host and device memory where the runtime holds a copy back on the host until the work before it ends: a kernel makes those behind unfinished work, the runtime the others.
    {
        FakeApi::copies_held = true;
        fake.deferred = true;
        {
            auto core = make_core();
            Backend& b = *core;
            const size_t big = 32 << 10, small = 16 << 10;
            BufferPtr dev = b.alloc(big, Memory::device), host = b.alloc(big, Memory::host_visible);
            std::vector<uint8_t> bytes(big);
            for (size_t i = 0; i < big; ++i) bytes[i] = uint8_t(i * 7 + (i >> 8));
            // The groups of the kernel that made the copy, 0 for the runtime's.
            const auto copied = [&](Buffer& to, Buffer& from, size_t n) {
                fake.host_copy_groups = 0;
                b.copy(to, 0, from, 0, n);
                const Ticket t = b.submit();
                return std::pair<unsigned, Ticket>{fake.host_copy_groups, t};
            };
            const auto idle = [&](Buffer& to, Buffer& from, size_t n) { b.sync(); const auto r = copied(to, from, n); b.wait(r.second); return r.first; };
            const auto behind = [&](Buffer& to, Buffer& from, size_t n) { b.sync(); b.add({dev.get(), 0}, {dev.get(), 0}, 8); const auto r = copied(to, from, n); b.wait(r.second); return r.first; };
            b.write(*host, 0, bytes.data(), big);
            require(idle(*dev, *host, big) == 0 && idle(*host, *dev, big) == 0, "a host copy on an idle stream is the runtime's");
            int* const stream = fake.copy_stream;
            const unsigned out = 24, in = 48;   // 1 and 2 a GB/s of link_rate
            std::memset(const_cast<void*>(host->host_ptr()), 0, big);
            const unsigned back = behind(*host, *dev, big);
            require(back == out && std::memcmp(host->host_ptr(), bytes.data(), big) == 0, "a copy to the host behind a kernel of its submission is the kernel's, with the device's bytes");
            b.write(*dev, 0, std::vector<uint8_t>(big).data(), big);
            const unsigned up = behind(*dev, *host, big);
            require(up == in, "a copy from the host behind work takes the groups of its direction");
            std::vector<uint8_t> read(big);
            fake.host_copy_groups = 0;
            b.add({dev.get(), 0}, {dev.get(), 0}, 8);
            b.read(*dev, 0, read.data(), big);
            require(fake.host_copy_groups == out, "a read behind work is the kernel's");
            require(behind(*host, *dev, small) == 0, "a copy up to the size the runtime copies by its own kernel stays with it");
            b.sync();
            // An earlier submission that has not ended counts as work ahead too, and one that ended does not.
            std::atomic<bool> go{false};
            enqueue(stream, [&] { return go.load(); });
            b.add({dev.get(), 0}, {dev.get(), 0}, 8);
            (void)b.submit();
            const auto late = copied(*host, *dev, big);
            // Every copy on the stream beside is the engine's, since a kernel would wait for room among the main stream's kernels.
            fake.host_copy_groups = 0;
            b.begin_beside();
            b.copy(*dev, 0, *host, 0, big);
            b.copy(*host, 0, *dev, 0, big);
            const Ticket beside = b.submit_beside();
            const unsigned side = fake.host_copy_groups;
            go = true;
            (void)pump();
            b.wait(late.second);
            b.wait(beside);
            require(late.first == out, "a host copy behind an unfinished submission is the kernel's");
            require(side == 0, "a host copy on the stream beside, the second behind the first too, is the runtime's");
            require(idle(*host, *dev, big) == 0, "a host copy behind a finished submission is the runtime's");
            FakeApi::copies_held = false;
            auto queued = make_core();
            fake.host_copy_groups = 0;
            BufferPtr from = queued->alloc(big, Memory::device), to = queued->alloc(big, Memory::host_visible);
            queued->add({from.get(), 0}, {from.get(), 0}, 8);
            queued->copy(*to, 0, *from, 0, big);
            queued->sync();
            require(fake.host_copy_groups == 0, "a runtime that queues its copies makes every one");
        }
        fake.deferred = false;
    }
    // Every member's launch of one sum: the form its size takes, the same blocks and arguments apart from the member's own, within the kernel's maxima, and a deadline on every sum.
    {
        const size_t rows = 32, width = 520;   // timed sizes 16640, 8320 and 4160, the rows halved down to kTimedFloor
        const GroupTransport t = GroupTransport::peer_writes;
        const std::map<size_t, GpuSumPick> forms{{4160, {t, GpuSumForm::shares}}, {8320, {t, GpuSumForm::chain}}, {16640, {t, GpuSumForm::wrap}}};
        const std::vector<size_t> sizes{1, 3, 4, 5, 255, 1023, 1024, 1025, 1027, kTimedFloor - 1, kTimedFloor, kTimedFloor + 1, 4159, 4160, 4161, 4163, 8319, 8320, 8321, 12345, 16639, 16640};
        std::string same, maxima, deadline, probe;
        size_t sums = 0;
        for (size_t W = 2; W <= kGroupMembers; ++W) {
            FakeGroup g(W);
            {
                GpuCollective<FakeApi> c(g.members, rows, width, {t});
                c.use(forms);
                for (size_t n : sizes) {
                    const std::vector<GroupLaunch> got = recorded_sum(c, g, n);
                    ++sums;
                    auto at = forms.upper_bound(n);
                    const GpuSumForm f = at == forms.begin() ? GpuSumForm::one_shot : (--at)->second.form;
                    const std::string where = "width " + std::to_string(W) + ", " + std::to_string(n) + " floats: ";
                    if (got.size() != W) {
                        if (same.empty()) same = where + std::to_string(got.size()) + " launches";
                        continue;
                    }
                    const SumArgs a0 = sum_args(got[0]);
                    for (size_t m = 0; m < W; ++m) {
                        const SumArgs a = sum_args(got[m]);
                        const bool wrap = (a.flags & 8) != 0;
                        if (same.empty() && (got[m].name != form_kernel(f) || wrap != (f == GpuSumForm::wrap) || got[m].blocks != got[0].blocks || a.n != n || a.cap != a0.cap || a.members != (int)W ||
                                             a.rank != (int)m || a.flags != a0.flags || !(a.flags & 2) || a.timeout != a0.timeout || a.tick != a0.tick))
                            same = where + "member " + std::to_string(m) + " launched " + got[m].name + " on " + std::to_string(got[m].blocks) + " blocks, rank " + std::to_string(a.rank) + ", flags " + std::to_string(a.flags);
                        // The one-shot and the shares take at most a block a multiprocessor, the fake device's 4.
                        const size_t most = f == GpuSumForm::one_shot || f == GpuSumForm::shares ? 4 : 2 * kChainBlocks;
                        const bool even = (f != GpuSumForm::chain && f != GpuSumForm::wrap) || got[m].blocks % 2 == 0;
                        if (maxima.empty() && (got[m].blocks < 1 || got[m].blocks > most || !even)) maxima = where + std::to_string(got[m].blocks) + " blocks of " + got[m].name;
                        if (deadline.empty() && (!a.tick || a.timeout < 1000 * a.tick))
                            deadline = where + "member " + std::to_string(m) + "'s sum waits " + std::to_string(a.timeout) + " ticks at most, " + std::to_string(a.tick) + " a millisecond";
                    }
                }
            }
            {
                GpuCollective<FakeApi> c(g.members, 1, 1027, {GroupTransport::peer_writes}, true);
                for (const GroupLaunch& l : recorded_sum(c, g, 1027)) {
                    const SumArgs a = sum_args(l);
                    if (probe.empty() && a.timeout != kProbeTimeoutMs * a.tick) probe = "width " + std::to_string(W) + ": a probe sum waits " + std::to_string(a.timeout) + " ticks";
                }
            }
        }
        require(same.empty(), "every member's launch of " + std::to_string(sums) + " sums at widths 2 to 16, below, at and around each size where the form changes, takes that form with the same kernel, blocks, size, staging, flags and deadline, apart from its rank" +
                                  (same.empty() ? "" : ": " + same));
        require(maxima.empty(), "every sum's blocks are within the kernel's: a block a multiprocessor for the one-shot and the shares, an even number up to 32 for the chain" + (maxima.empty() ? "" : ": " + maxima));
        require(deadline.empty(), "every serving sum gives up after at least a second of its device's clock, so a member whose peer's card is gone does not wait for ever" + (deadline.empty() ? "" : ": " + deadline));
        require(probe.empty(), "a probe sum gives up after kProbeTimeoutMs" + (probe.empty() ? "" : ": " + probe));
    }

    // A group's probe on a host that stops between the members' launches, which says nothing of the devices, and on devices that never see a peer.
    // The first member's kernel gives up by the clock once its peer's launch comes past its bound; a sum both members meet in is made in member order.
    {
        const auto probed = [](int pauses, bool blind) {
            FakeGroup g(2);
            int tries = 0;
            std::chrono::steady_clock::time_point first;
            fake.groups.clear();
            fake.recording = true;
            fake.launched = [&](const std::string&) {
                if (fake.groups.empty()) return;
                if (fake.groups.size() == 1) {
                    ++tries;
                    first = std::chrono::steady_clock::now();
                    if (pauses-- > 0) std::this_thread::sleep_for(std::chrono::milliseconds(kProbeTimeoutMs + 100));
                    return;
                }
                const SumArgs a = sum_args(fake.groups[0]);
                if (blind || std::chrono::steady_clock::now() - first > std::chrono::milliseconds(kProbeTimeoutMs)) {
                    host_store(&a.peers->status[0], 1u);
                } else {
                    float* rows[2];
                    for (int m = 0; m < 2; ++m) std::memcpy(&rows[m], fake.groups[m].args.data() + 8, 8);
                    for (size_t i = 0; i < a.n; ++i) rows[0][i] = rows[1][i] = rows[0][i] + rows[1][i];
                }
                fake.groups.clear();
            };
            const std::string why = group_probe<FakeApi>(g.members, {0, 1}, GroupTransport::host_writes);
            fake.launched = nullptr;
            fake.recording = false;
            fake.groups.clear();
            return std::pair<std::string, int>{why, tries};
        };
        const auto check = [&](const char* what, int pauses, bool blind, const std::string& says, int least, int most) {
            const auto [why, tries] = probed(pauses, blind);
            require((says.empty() ? why.empty() : why.find(says) != std::string::npos) && tries >= least && tries <= most,
                    std::string("a group's probe, ") + what + ": " + std::to_string(tries) + " sums, " + (why.empty() ? "passed" : why));
        };
        check("a host in time", 0, false, "", 1, 3);
        check("one late launch", 1, false, "", 2, 3);
        check("devices that see no peer", 0, true, "gave up waiting for its peers", 1, 3);
        check("devices that see no peer after a late launch", 1, true, "gave up waiting for its peers", 2, 3);
        check("a host late every time", 1000, false, "could not be told", 3, 3);
    }

    // A sum that gives up while a group times its forms ends the timing alone: no member's later call throws a fault of sums that held nobody's values.
    // The first sum of the first form, and one of a later form with only its second member's kernel giving up.
    for (const auto& [met, lost] : {std::pair<int, int>{0, 2}, std::pair<int, int>{31, 1}}) {
        FakeGroup g(2);
        const long blocks = fake.signal_fills;
        GpuCollective<FakeApi> c(g.members, 16, 520, {GroupTransport::peer_writes});
        require(fake.signal_fills - blocks == (long)g.members.size(), "a group over peer writes clears each member's signal block whole: " + std::to_string(fake.signal_fills - blocks) + " of " + std::to_string(g.members.size()));
        std::map<size_t, GpuSumPick> forms;
        fake.sums_met = met;
        fake.sums_lost = lost;
        bool threw = false;
        const auto call = [&](const auto& f) { try { f(); } catch (const std::exception&) { threw = true; } };
        call([&] { (void)c.time_forms(forms, 0); });
        require(!fake.sums_lost && !c.fast(), "a timing whose sum gave up after " + std::to_string(met) + " launches left the collective on its fast path");
        for (GpuBackend<FakeApi>* b : g.members) call([&] { b->raise(0); });
        fake.sums_met = fake.sums_lost = 0;
        require(!threw, "a sum that gave up in a group's timing after " + std::to_string(met) + " launches threw past it");
    }
    // One sum that gives up has the group timed once more, which keeps it on its fast sums; a second one ends the timing with an error, which leaves the group on pulls (fall_to_pulls), and no pick of either stays.
    for (const int lost : {2, 4}) {
        FakeGroup g(2);
        GroupPath path;
        std::string times;
        std::unique_ptr<GpuCollective<FakeApi>> c;
        int made = 0;
        bool threw = false;
        fake.sums_met = 0;
        fake.sums_lost = lost;
        try {
            c = timed_collective<FakeApi>(path, {0, 1}, [&] { return ++made, std::make_unique<GpuCollective<FakeApi>>(g.members, 16, 520, std::vector<GroupTransport>{GroupTransport::peer_writes}); }, times);
        } catch (const std::exception&) {
            threw = true;
        }
        fake.sums_lost = 0;
        require(made == 2 && threw == (lost == 4), "a group whose timing gave up " + std::to_string(lost / 2) + " times was timed " + std::to_string(made) + " times and " + (threw ? "failed" : "passed"));
        require(threw ? !c && path.forms.empty() : c->fast() && !path.forms.empty() && !times.empty(), "a group timed twice kept other picks than its last timing gave");
    }
    {
        // A launch refused while a group is timed is no late member: the timing ends with an error at once, never a second time.
        FakeGroup g(2);
        GroupPath path;
        std::string times;
        int made = 0;
        bool threw = false;
        try {
            (void)timed_collective<FakeApi>(path, {0, 1}, [&] {
                auto c = std::make_unique<GpuCollective<FakeApi>>(g.members, 16, 520, std::vector<GroupTransport>{GroupTransport::peer_writes});
                ++made;
                fake.refuse_launch = true;
                return c;
            }, times);
        } catch (const std::exception&) {
            threw = true;
        }
        fake.refuse_launch = false;
        require(threw && made == 1, "a group whose launch was refused as it was timed was timed " + std::to_string(made) + " times and " + (threw ? "failed" : "passed"));
    }

    // The blocks of a cut pass's lane sum beside its members' work: 8 at four or more members where it adds to the residual, else 4, each lane on every member.
    // The sum's own blocks and the device's units are past both counts, so the cap is what each launch shows.
    {
        const size_t rows = 256, width = 5120, half = rows / 2;
        fake.units = 64;
        std::string counts, streams;
        size_t sums = 0;
        for (const size_t W : {2, 3, 4, 5, 8}) {
            FakeGroup g(W);
            GpuCollective<FakeApi> c(g.members, rows, width, {GroupTransport::peer_writes});
            c.use({{kTimedFloor, {GroupTransport::peer_writes, GpuSumForm::shares}}});
            std::vector<std::shared_ptr<Buffer>> x;
            for (size_t m = 0; m < W; ++m) x.push_back(g.members[m]->alloc(rows * width * sizeof(float), Memory::device));
            const auto recorded = [&](const auto& sum) {
                fake.groups.clear();
                fake.recording = true;
                sum();
                for (GpuBackend<FakeApi>* b : g.members) (void)b->submit();
                fake.recording = false;
                return fake.groups;
            };
            // Wide submissions (past kRunRows, runs_on() false) still hold kernel-form sums until flush/submit, avoiding per-sum flushes.
            {
                const size_t wide_rows = 16;
                for (GpuBackend<FakeApi>* m : g.members) {
                    const uint32_t ids[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
                    BufferPtr ew = m->alloc(width * 16 * sizeof(float), Memory::device);
                    BufferPtr eo = m->alloc(wide_rows * width * sizeof(float), Memory::device);
                    m->embed(Slice{eo.get(), 0}, WeightView{quant::GGML_TYPE_F32, {ew.get(), 0}}, width, 16, ids, wide_rows);
                }
                fake.groups.clear();
                fake.recording = true;
                c.sum_in_place(wide_rows, width);
                const size_t before_submit = fake.groups.size();
                for (GpuBackend<FakeApi>* m : g.members) (void)m->submit();
                const size_t after_submit = fake.groups.size();
                fake.recording = false;
                require(before_submit == 0 && after_submit > 0, "a wide non-timing kernel-form sum stays held until submit: before=" +
                                                                    std::to_string(before_submit) + " after=" + std::to_string(after_submit));
            }
            const std::vector<GroupLaunch> whole = recorded([&] { c.sum_in_place(half, width); });
            for (const bool added : {false, true})
                for (const size_t lane : {0, 1}) {
                    std::vector<Slice> r;
                    for (size_t m = 0; m < W; ++m) r.push_back({x[m].get(), lane * half * width});
                    const std::vector<GroupLaunch> got = recorded([&] { c.send(lane, lane * half, half, width, added ? &r : nullptr); });
                    c.finish(lane, lane * half, half, width);
                    ++sums;
                    const unsigned want = added && W >= 4 ? 8 : 4;
                    const std::string where = "width " + std::to_string(W) + (added ? ", into the residual" : ", in place") + ", lane " + std::to_string(lane) + ": ";
                    if (counts.empty() && (got.size() != W || whole.size() != W)) counts = where + std::to_string(got.size()) + " launches";
                    for (size_t m = 0; m < got.size() && got.size() == W && whole.size() == W; ++m) {
                        const SumArgs a = sum_args(got[m]);
                        if (counts.empty() && (got[m].name != "llmx_group_shares" || got[m].blocks != want || whole[m].blocks <= 8 || (a.flags & 64) != (added ? 64 : 0) || (a.flags & 1) != (added ? 0 : 1)))
                            counts = where + "member " + std::to_string(m) + " launched " + got[m].name + " on " + std::to_string(got[m].blocks) + " blocks, not " + std::to_string(want) + ", flags " + std::to_string(a.flags) +
                                     ", a whole sum on " + std::to_string(whole[m].blocks);
                        if (streams.empty() && got[m].stream == whole[m].stream) streams = where + "member " + std::to_string(m) + "'s sum is on its own stream";
                    }
                }
        }
        fake.units = 4;
        require(counts.empty(), "each of " + std::to_string(sums) + " lane sums takes 8 blocks where it adds to the residual at four or more members, and 4 in place and at two or three" + (counts.empty() ? "" : ": " + counts));
        require(streams.empty(), "every lane sum is beside its member's stream" + (streams.empty() ? "" : ": " + streams));
    }

    // A member whose card is gone: the others' waits, ported to CPU threads, end at their deadline or where the host learns of its device error, each live member's status word set and none left spinning.
    for (const bool host_error : {false, true}) {
        const size_t W = 4, dead = 2;
        FakeGroup g(W);
        const std::string what = host_error ? "where the gone member's ticket reports a device error, " : "where nothing reports the gone member, ";
        Noted noted;
        GpuCollective<FakeApi> c(g.members, 1, 1027, {GroupTransport::peer_writes});
        const std::vector<GroupLaunch> launched = recorded_sum(c, g, 1027);
        std::vector<SumArgs> args;
        for (const GroupLaunch& l : launched) args.push_back(sum_args(l));
        if (args.size() != W) {
            require(false, what + "a sum launches on every member");
            continue;
        }
        if (host_error) fake.dead = launched[dead].stream;
        // At the host's error the clock runs at real time, so only the cancel word can end the waits before the watchdog; else a thousand times faster, so the deadline passes within it.
        PortClock clock;
        clock.per_ns = (host_error ? 1.0 : 1000.0) * 1e6 / 1e6;   // the fake's 1 GHz clock
        std::atomic<bool> killed{false};
        std::atomic<int> ended{0};
        std::vector<unsigned long long> end(W, 0);
        std::vector<std::thread> threads;
        for (size_t r = 0; r < W; ++r)
            if (r != dead)
                threads.emplace_back([&, r] {
                    end[r] = port_member(args[r].peers, (int)W, (int)r, args[r].timeout, args[r].tick, clock, killed);
                    ++ended;
                });
        if (host_error) c.wait(0);
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (ended < (int)W - 1 && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const bool alone = ended == (int)W - 1;
        killed = true;
        for (std::thread& t : threads) t.join();
        bool status = true;
        unsigned long long first = ~0ull;
        for (size_t r = 0; r < W; ++r) {
            if ((host_load(&args[0].peers->status[r]) != 0) != (r != dead)) status = false;
            if (r != dead) first = std::min(first, end[r]);
        }
        c.wait(0);
        require(alone, what + "every live member's wait ends by itself within 5 s, none left spinning");
        require(status, what + "every live member's status word is set and the gone member's is not");
        require(!c.fast(), what + "the collective takes the conservative path for its later sums");
        if (!host_error) require(alone && first >= args[0].timeout, "no member gives up before its sum's deadline");
        // The line names the members that waited, not the one that never came.
        const std::string waited = g.members[0]->ordinal() + ", " + g.members[1]->ordinal() + ", " + g.members[3]->ordinal() + " gave up waiting for their peers in a tensor group's sum";
        require(noted.has(host_error ? "a tensor group's sum was cancelled since a member's launch or device failed" : waited),
                what + "the line tells the lost sum and the members that waited: " + noted.all());
        fake.dead = nullptr;
        // Told by the collective for good, however often it is asked, and thrown by no member; a member whose device failed throws that error alone.
        require(c.gave_up() && c.gave_up(), what + "the collective tells the sum that was lost, each time it is asked");
        bool as_told = true;
        for (size_t m = 0; m < W; ++m) {
            bool threw = false;
            try {
                g.members[m]->raise(0);
            } catch (const std::exception&) {
                threw = true;
            }
            as_told = as_told && threw == (host_error && m == dead);
        }
        require(as_told, what + "a lost sum throws on no member, and a device error on its own member alone");
    }
    {
        // A mixed round, decode rows on both sides of a prompt the tile kernel answers: the per-row kernel and its merge launch over the decode rows alone, named by the row list they read.
        auto core_p = make_core();
        GpuBackend<FakeApi>& core = *core_p;
        Backend& b = core;
        const int n_head = 4, n_head_kv = 2, dim = 128;
        const size_t prompt = 40, rows = prompt + 2, qfloats = rows * n_head * dim;
        std::unique_ptr<KVStorage> kv = b.kv_alloc(1, n_head_kv, dim, 4 * kBlockTokens, KVType::f16, KVType::f16, {}, {}, {});
        const int32_t first[1] = {0}, middle[1] = {1}, last[2] = {2, 3};
        BufferPtr q = b.alloc(qfloats * sizeof(float), Memory::device), o = b.alloc(qfloats * sizeof(float), Memory::device);
        // The views as written, then as attended: each row's history ends at its own position.
        KVView wr[3] = {{kv.get(), first, 1, 0, 11}, {kv.get(), middle, 1, 0, prompt, prompt}, {kv.get(), last, 2, 0, 101}};
        BufferPtr fill = b.alloc((11 + prompt + 101) * n_head_kv * dim * sizeof(float), Memory::device);
        b.kv_write(0, wr, 3, {fill.get(), 0}, {fill.get(), 0}, {});
        const KVView at[3] = {{kv.get(), first, 1, 10, 1}, {kv.get(), middle, 1, 0, prompt, prompt}, {kv.get(), last, 2, 100, 1}};
        fake.watched.clear();
        fake.watching = true;
        b.attention({q.get(), 0}, 0, at, 3, {o.get(), 0}, n_head, n_head_kv, dim);
        b.wait(b.submit());
        fake.watching = false;
        const GroupLaunch* vec = nullptr;
        const GroupLaunch* merge = nullptr;
        std::string names;
        for (const GroupLaunch& l : fake.watched) {
            names += " " + l.name;
            if (l.name == "llmx_attention_vec") vec = &l;
            if (l.name == "llmx_attention_vec_merge") merge = &l;
        }
        const unsigned pairs = 2 * n_head;
        bool listed = false;
        if (vec && merge && vec->args.size() >= 64 && merge->args.size() >= 24) {
            const int32_t *vrows = nullptr, *mrows = nullptr;
            std::memcpy(&vrows, vec->args.data() + 56, sizeof(vrows));
            std::memcpy(&mrows, merge->args.data() + 16, sizeof(mrows));
            listed = vrows && vrows == mrows && vrows[0] == 0 && vrows[1] == (int32_t)prompt + 1;
        }
        require(vec && merge && merge->blocks == pairs && vec->blocks > pairs && vec->blocks % pairs == 0,
                "a mixed round's per-row attention launches over its 2 decode rows' 8 (row, head) pairs and their splits, not the prompt's 40 rows:" + names +
                    (vec ? " vec " + std::to_string(vec->blocks) : "") + (merge ? " merge " + std::to_string(merge->blocks) : ""));
        require(listed, "the per-row kernel and its merge read one list of the call's decode rows, 0 and 41");
    }
    {
        // Runs (docs/src/backends-gpu.md, runs): a pass's kernels from kMinRun in a row launch as one exec, built once for its kernels, grids and argument bytes.
        auto core_p = make_core();
        GpuBackend<FakeApi>& core = *core_p;
        Backend& b = core;
        BufferPtr x = b.alloc(4096 * sizeof(float), Memory::device), y = b.alloc(4096 * sizeof(float), Memory::device);
        b.wait(b.submit());
        // A gather of ids the host passes (pass_arg), then `adds` adds of n floats, then a submission.
        auto pass = [&](uint32_t id, size_t n, int adds) {
            const uint32_t ids[2] = {id, 1};
            fake.issued.clear();
            b.gather_rows(Slice{x.get(), 0}, CSlice{y.get(), 0}, 4, ids, 2);
            for (int k = 0; k < adds; ++k) b.add(Slice{x.get(), 0}, CSlice{y.get(), 0}, n);
            b.wait(b.submit());
            return fake.issued;
        };
        const std::vector<std::string> first = pass(0, 64, 30);
        const auto r1 = core.take_runs();
        const std::vector<std::string> second = pass(3, 64, 30);
        const auto r2 = core.take_runs();
        const std::vector<std::string> third = pass(5, 64, 30);
        const auto r3 = core.take_runs();
        require(first.size() == 31 && first[0].find("llmx_gather|") == 0 && first[1].find("llmx_add|") == 0, "a pass's kernels run in the order held, the gather and then the adds");
        require(r1.first == 0 && r2.first == 1 && r2.second == 1 && r3.first == 1 && r3.second == 0,
                "a run seen for the first time launches its kernels one at a time, the second time builds its exec and the third launches it again: " + std::to_string(r1.first) + "/" +
                    std::to_string(r2.first) + "/" + std::to_string(r3.first) + " runs, " + std::to_string(r2.second) + "/" + std::to_string(r3.second) + " built");
        require(first == second && second == third, "the ids sit at the same device place each pass, so the kernels and their arguments repeat whichever way they launch");
        pass(0, 128, 30);
        const auto r4 = core.take_runs();
        pass(0, 128, 30);
        require(r4.first == 0 && core.take_runs().second == 1, "a run whose grid differs is a run of its own, built the second time it is seen");
        pass(0, 64, 6);
        require(core.take_runs().first == 0 && fake.issued.size() == 7, "kernels fewer than kMinRun in a row launch one at a time");
        // A submission holding a product of more than kRunRows (8) rows, as a prompt's do, launches its kernels one at a time however often it repeats, so no build lands in a prompt's timed pass; one of 8 rows or of one keeps its runs.
        // The product comes before kFirstChunk kernels are held, since a first chunk flushed before the submission widens has launched as runs.
        {
            BufferPtr w = b.alloc(64 * 64 * sizeof(float), Memory::device);
            const WeightView wv{quant::GGML_TYPE_F32, {w.get(), 0}};
            auto product = [&](size_t rows) {
                fake.issued.clear();
                for (int k = 0; k < 4; ++k) b.add(Slice{x.get(), 0}, CSlice{y.get(), 0}, 64);
                b.matmul(wv, CSlice{y.get(), 0}, Slice{x.get(), 0}, 64, 8, rows, {}, Dtype::f32);
                for (int k = 0; k < 46; ++k) b.add(Slice{x.get(), 0}, CSlice{y.get(), 0}, 64);
                b.wait(b.submit());
                return fake.issued;
            };
            (void)core.take_runs();
            const size_t over = 9;
            const std::vector<std::string> wide = product(over);
            for (int k = 0; k < 3; ++k) require(product(over) == wide, "a wide submission issues the same kernels and arguments each time");
            const auto prompt = core.take_runs();
            require(prompt.first == 0 && prompt.second == 0,
                    "a submission of a product over 9 rows launches no runs and builds none: " + std::to_string(prompt.first) + " runs, " + std::to_string(prompt.second) + " built");
            for (size_t rows : {size_t(8), size_t(1)}) {
                for (int k = 0; k < 4; ++k) (void)product(rows);
                const auto decode = core.take_runs();
                require(decode.first > 0 && decode.second > 0, "a submission of a product over " + std::to_string(rows) + " rows launches and builds its runs: " +
                                                                   std::to_string(decode.first) + " runs, " + std::to_string(decode.second) + " built");
            }
            // A prompt's embedding widens its submission before the first chunk flushes, so the kernels after it launch no runs.
            const uint32_t ids[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
            for (int k = 0; k < 4; ++k) {
                b.embed(Slice{x.get(), 0}, wv, 64, 64, ids, 9);
                for (int j = 0; j < 30; ++j) b.add(Slice{x.get(), 0}, CSlice{y.get(), 0}, 64);
                b.wait(b.submit());
            }
            const auto embedded = core.take_runs();
            require(embedded.first == 0 && embedded.second == 0, "a submission opened by an embedding of 9 rows launches no runs and builds none: " + std::to_string(embedded.first) + " runs, " +
                                                                     std::to_string(embedded.second) + " built");
            // An embedding's ids are not its pass's rows: a decode row gathers several where a model keeps streams or hashed heads a row, and the product after it names the rows.
            const uint32_t many[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
            for (int k = 0; k < 4; ++k) {
                b.embed(Slice{x.get(), 0}, wv, 64, 64, many, 16);
                b.matmul(wv, CSlice{y.get(), 0}, Slice{x.get(), 0}, 64, 8, 1, {}, Dtype::f32);
                for (int j = 0; j < 30; ++j) b.add(Slice{x.get(), 0}, CSlice{y.get(), 0}, 64);
                b.wait(b.submit());
            }
            const auto streams = core.take_runs();
            require(streams.first > 0 && streams.second > 0, "a submission of an embedding of 16 ids and a product over 1 row launches and builds its runs: " + std::to_string(streams.first) + " runs, " +
                                                                 std::to_string(streams.second) + " built");
        }
        // A kernel whose arguments follow the decode position (a top-k over the pooled groups seen so far) launches alone, so the runs either side of it repeat from pass to pass.
        auto decode = [&](size_t visible) {
            for (int k = 0; k < 48; ++k) b.add(Slice{x.get(), 0}, CSlice{y.get(), 0}, 64);
            b.topk_rows(Slice{x.get(), 2048}, CSlice{y.get(), 0}, CSlice{y.get(), 1024}, 1, visible, 4, 0);
            for (int k = 0; k < 20; ++k) b.add(Slice{x.get(), 0}, CSlice{y.get(), 0}, 64);
            b.wait(b.submit());
        };
        (void)core.take_runs();
        for (size_t visible = 16; visible < 19; ++visible) decode(visible);
        // Each pass is cut into 3 runs, kFirstChunk adds and then the adds either side of the top-k, each seen on the first pass, built on the second and launched again on the third: 6 runs, 3 built.
        const auto positions = core.take_runs();
        require(positions.first == 6 && positions.second == 3, "the runs around a positional kernel build on the second pass and launch again on the third: " + std::to_string(positions.first) + " runs, " +
                                                                    std::to_string(positions.second) + " built");
        // A sparse attention whose named rows grow toward its top-k launches alone while they grow and joins the runs around it once they hold.
        auto attend = [&](size_t named) {
            for (int k = 0; k < 48; ++k) b.add(Slice{x.get(), 0}, CSlice{y.get(), 0}, 32);
            b.sparse_attention_sink(Slice{x.get(), 0}, CSlice{y.get(), 0}, CSlice{y.get(), 1024}, CSlice{y.get(), 2048}, CSlice{y.get(), 3072}, 1, 1, 64, 8, named, 0.125f, 0,
                                    nullptr, 0, CSlice{}, 0, ModelFormat::f32, ModelFormat::f32);
            for (int k = 0; k < 20; ++k) b.add(Slice{x.get(), 0}, CSlice{y.get(), 0}, 32);
            b.wait(b.submit());
        };
        // The first call sizes the scratch, whose growth would split the passes after it.
        attend(8);
        (void)core.take_runs();
        for (size_t named : {4, 5, 6, 6, 6, 6}) attend(named);
        // The sizing call saw the 3 runs of a growing pass (kFirstChunk adds, then the adds either side), so they build on the first of the 3 growing passes and launch on each (9 runs, 3 built).
        // Once the rows hold, the first chunk launches on each of the 3 passes and the rest of the pass is one run, seen, built, then launched (5 runs, 1 built): 14 runs, 4 built.
        const auto growing = core.take_runs();
        require(growing.first == 14 && growing.second == 4, "the runs around a growing sparse attention repeat while it grows, and the whole pass repeats once it holds: " +
                                                               std::to_string(growing.first) + " runs, " + std::to_string(growing.second) + " built");
        // Under graph runs, a non-overlapping device-to-device copy inside a kernel sequence runs on llmx_copy so it stays in the run; an overlapping self-copy stays on copy_async.
        {
            std::vector<float> src_v(256), dst_v(256, -1.0f);
            for (size_t i = 0; i < src_v.size(); ++i) src_v[i] = (float)i * 0.25f + 3.0f;
            BufferPtr sb = b.alloc(src_v.size() * sizeof(float), Memory::device);
            BufferPtr db = b.alloc(src_v.size() * sizeof(float), Memory::device);
            b.write(*sb, 0, src_v.data(), src_v.size() * sizeof(float));
            b.wait(b.submit());
            auto copy_pass = [&] {
                fake.issued.clear();
                for (int k = 0; k < 10; ++k) b.add(Slice{x.get(), 0}, CSlice{y.get(), 0}, 64);
                b.copy(*db, 0, *sb, 0, src_v.size() * sizeof(float));
                for (int k = 0; k < 10; ++k) b.add(Slice{x.get(), 0}, CSlice{y.get(), 0}, 64);
                b.wait(b.submit());
            };
            (void)core.take_runs();
            copy_pass();
            const auto c1 = core.take_runs();
            copy_pass();
            const auto c2 = core.take_runs();
            copy_pass();
            const auto c3 = core.take_runs();
            const bool saw_copy = std::any_of(fake.issued.begin(), fake.issued.end(), [](const std::string& s) { return s.find("llmx_copy|") == 0; });
            b.read(*db, 0, dst_v.data(), dst_v.size() * sizeof(float));
            require(c1.first == 0 && c2.first == 1 && c2.second == 1 && c3.first == 1 && c3.second == 0 && saw_copy,
                    "a non-overlapping D2D copy inside a decode run launches as llmx_copy without splitting the run");
            require(std::memcmp(src_v.data(), dst_v.data(), src_v.size() * sizeof(float)) == 0, "the in-run llmx_copy moves the exact bytes");
            // Overlapping self-copy falls back to copy_async and moves bytes cleanly.
            std::vector<float> ov = src_v, want = src_v;
            std::memmove((uint8_t*)want.data() + 16, want.data(), 64);
            b.write(*sb, 0, ov.data(), ov.size() * sizeof(float));
            b.wait(b.submit());
            fake.issued.clear();
            for (int k = 0; k < 10; ++k) b.add(Slice{x.get(), 0}, CSlice{y.get(), 0}, 64);
            b.copy(*sb, 16, *sb, 0, 64);
            for (int k = 0; k < 10; ++k) b.add(Slice{x.get(), 0}, CSlice{y.get(), 0}, 64);
            b.wait(b.submit());
            const bool saw_ov_copy = std::any_of(fake.issued.begin(), fake.issued.end(), [](const std::string& s) { return s.find("llmx_copy|") == 0; });
            b.read(*sb, 0, ov.data(), ov.size() * sizeof(float));
            require(!saw_ov_copy && std::memcmp(ov.data(), want.data(), ov.size() * sizeof(float)) == 0,
                    "an overlapping D2D self-copy stays on copy_async and moves the exact bytes");
        }
    }
    {
        // Execs the runtime refuses, and builds beside a destroy (docs/src/backends-gpu.md, Runs), on a cache of their own, since a full one builds nothing while it destroys what it evicts.
        auto core_p = make_core();
        GpuBackend<FakeApi>& core = *core_p;
        Backend& b = core;
        BufferPtr x = b.alloc(4096 * sizeof(float), Memory::device), y = b.alloc(4096 * sizeof(float), Memory::device);
        b.wait(b.submit());
        auto pass = [&](size_t n) {
            fake.issued.clear();
            for (int k = 0; k < 31; ++k) b.add(Slice{x.get(), 0}, CSlice{y.get(), 0}, n);
            b.wait(b.submit());
            return fake.issued;
        };
        const long before = fake.runs;
        const std::vector<std::string> first = pass(64);
        pass(64);
        // Submits, and waits until the graves thread has destroyed the execs dropped before.
        const auto settle = [&] {
            b.wait(b.submit());
            (void)b.memory_available();
        };
        // An exec the runtime refuses to launch fails its pass alone: it leaves the cache, so the run builds again.
        {
            {
                std::lock_guard<std::mutex> lock(fake.execs_m);
                fake.execs.clear();
            }
            const auto runs = [&](size_t n) {
                try {
                    pass(n);
                    return true;
                } catch (const std::runtime_error&) {
                    return false;
                }
            };
            const bool refused = !runs(64);
            (void)core.take_runs();
            const bool again = runs(64);
            const auto built = core.take_runs();
            require(refused && again && built.second == 1, "a run whose exec was refused builds a new one at its next pass, " + std::to_string(built.second) + " built");
            require(fake.issued == first, "the run issues the same kernels from its new exec");
            // A build that fails once it has its exec, as where a CUDA upload is refused, leaves the exec to the graves and its run to build again.
            runs(192);
            settle();
            const long kept = fake.runs;
            fake.refuse_upload = true;
            const bool failed = !runs(192);
            settle();
            const long left = fake.runs;
            (void)core.take_runs();
            const bool later = runs(192);
            require(failed && left == kept && later && core.take_runs().second == 1,
                    "a failed build's exec is destroyed and its run builds at the next pass: " + std::to_string(left - kept) + " execs left behind");
        }
        // HIP takes a destroyed exec's address off its list after freeing it, so no build runs beside a destroy: the run launches one kernel at a time without waiting, and builds at a later pass.
        {
            settle();
            fake.hold_destroy = true;
            for (size_t n = 200; fake.runs <= before + 64 && n < 400; ++n)
                for (int k = 0; k < 2; ++k) pass(n);
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!fake.destroy_held && std::chrono::steady_clock::now() < until) std::this_thread::yield();
            require(fake.destroy_held, "an exec past the kRuns kept is destroyed");
            (void)core.take_runs();
            (void)core.take_kernel_paths();
            const auto from = std::chrono::steady_clock::now();
            const std::vector<std::string> one = pass(500), two = pass(500);
            const auto beside = core.take_runs();
            const auto fell = core.take_kernel_paths().fallbacks;
            const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
            fake.hold_destroy = false;
            settle();   // the execs evicted behind it are destroyed too
            bool same = one == two;
            try {
                for (int k = 0; k < 2; ++k) same &= pass(500) == one;
            } catch (const std::runtime_error&) {
                same = false;
            }
            const auto after = core.take_runs();
            require(same, "a run seen during a destroy issues the same kernels during and after it");
            require(beside.second == 0 && took < 5, "no exec is built beside a destroy and the pass does not wait for it: " + std::to_string(beside.second) + " built");
            require(fell == std::map<std::string, size_t>{{"run_build", 1}}, "the run left unbuilt beside the destroy is counted as a fallback");
            require(after.first == 2 && after.second == 1, "the run builds once the destroy is over: " + std::to_string(after.first) + " runs, " + std::to_string(after.second) + " built");
        }
        // A destroy that meets a build waits in the graves for the next ticket, so the graves thread never waits for a build.
        {
            settle();
            const long live = fake.runs;
            long held = 0;
            std::atomic<bool> settled{false};
            {
                std::shared_lock<std::shared_mutex> build(exec_destroy<FakeApi>());   // a build in flight on another thread
                for (size_t n = 600; fake.runs <= live + 64 && n < 800; ++n)
                    for (int k = 0; k < 2; ++k) pass(n);
                held = fake.runs;
                std::thread t([&] {
                    settle();
                    settled = true;
                });
                const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (!settled && std::chrono::steady_clock::now() < until) std::this_thread::yield();
                const bool waited = !settled;
                build.unlock();
                t.join();
                require(!waited, "the graves thread does not wait for a build: a destroy that meets one gives way");
            }
            settle();
            require(held > live + 64 && fake.runs < held, "execs whose destroys met a build are destroyed at the next ticket: " + std::to_string(held) + " live during the build, " + std::to_string(fake.runs) + " after");
        }
    }
    {
        // A ticket that retires nine execs without memory for their graves, or whose event is refused: the submission throws, and each exec is still destroyed exactly once.
        auto core_p = make_core();
        GpuBackend<FakeApi>& core = *core_p;
        Backend& b = core;
        BufferPtr x = b.alloc(4096 * sizeof(float), Memory::device), y = b.alloc(4096 * sizeof(float), Memory::device);
        b.wait(b.submit());
        const long before = fake.runs;
        size_t n = 0;
        // Nine runs in one submission, each of adds of its own size from `first` on, an overlapping copy between them.
        const auto record = [&](size_t first) {
            for (size_t r = 0; r < 9; ++r) {
                b.copy(*x, 16, *x, 0, 64);
                for (int k = 0; k < 30; ++k) b.add(Slice{x.get(), 0}, CSlice{y.get(), 0}, first + r);
            }
        };
        const auto settle = [&] {
            b.wait(b.submit());
            (void)b.memory_available();
        };
        for (; n < 72; n += 9)
            for (int twice = 0; twice < 2; ++twice) {
                record(1 + n);
                settle();
            }
        require(fake.runs == before + 64, "eight submissions of nine runs fill the cache, " + std::to_string(fake.runs - before) + " execs");
        fake.keep_destroyed = true;
        bool whole = false;
        // Submits nine new runs, the thread's allocation `nth` after the last launch failing, or for 0 the ticket's event refused, and gives whether that threw.
        const auto turn = [&](long nth) {
            record(1 + n);
            settle();
            // Armed before the recording, which issues the first runs as it goes.
            fake.starve_at = 9;
            fake.starve_nth = nth;
            bool threw = false;
            record(1 + n);
            try {
                (void)b.submit();
            } catch (const std::exception&) {
                threw = true;
            }
            whole = failing && !threw;
            failing = 0;
            require(!fake.starve_at, "the submission launches its nine runs");
            fake.starve_at = 0;
            settle();
            settle();
            n += 9;
            return threw;
        };
        int refused = 0;
        for (long nth = 1; nth < 64 && !whole; ++nth) refused += turn(nth);
        const bool all = whole, event = turn(0);
        const long twice = fake.destroyed_twice, left = fake.runs - before;
        fake.keep_destroyed = false;
        for (void* exec : fake.destroyed) delete (std::vector<std::string>*)exec;
        fake.destroyed.clear();
        fake.destroyed_twice = 0;
        require(all && refused > 0, "a submission without memory for its execs' graves throws, and one with room for them does not, " + std::to_string(refused) + " refused");
        require(event, "a submission whose ticket's event is refused throws");
        require(!twice && left == 64, "execs retired by a ticket without memory are destroyed exactly once: " + std::to_string(twice) + " destroyed twice, " + std::to_string(left) + " of 64 left");
    }
    // A group's flush of a held sum issues each member's work in turn, building a member's runs between its launches, as HIP does.
    // Where runs build first (Api::build_runs_first, CUDA, whose build waits for its stream), it builds every member's runs before any member launches.
    for (const bool first : {false, true}) {
        FakeApi::build_runs_first = first;
        FakeGroup g(2);
        GpuCollective<FakeApi> c(g.members, 1, 1027, {GroupTransport::peer_writes});
        std::vector<BufferPtr> xs, ys;
        for (GpuBackend<FakeApi>* m : g.members) {
            Backend& b = *m;
            xs.push_back(b.alloc(4096 * sizeof(float), Memory::device));
            ys.push_back(b.alloc(4096 * sizeof(float), Memory::device));
            b.wait(b.submit());
            (void)m->take_runs();
        }
        // The held sum, then on each member an overlapping self-copy, which ends a run, and a run of 10 adds after it in the same flush.
        auto pass = [&] {
            c.sum_in_place(1, 1027);
            for (size_t m = 0; m < 2; ++m) {
                Backend& b = *g.members[m];
                b.copy(*xs[m], 16, *xs[m], 0, 64);
                for (int k = 0; k < 10; ++k) b.add(Slice{ys[m].get(), 0}, CSlice{xs[m].get(), 0}, 64);
            }
            for (GpuBackend<FakeApi>* m : g.members) {
                Backend& b = *m;
                b.wait(b.submit());
            }
        };
        fake.sum_width = 2;
        fake.sum_parts = fake.built_open = 0;
        for (int p = 0; p < 3; ++p) pass();
        const long parts = fake.sum_parts, open = fake.built_open;
        fake.sum_width = 0;
        FakeApi::build_runs_first = false;
        const auto r0 = g.members[0]->take_runs(), r1 = g.members[1]->take_runs();
        // In turn, member 0 builds its run with its own part of the sum launched and member 1's not yet.
        require(parts == 6 && r0.second == 1 && r1.second == 1 && r0.first == 2 && r1.first == 2 && open == (first ? 0 : 1),
                std::string("a group's flush of a held sum ") + (first ? "builds each member's run after the sum before any member's part of it launches: " : "issues each member's work in turn: ") +
                    std::to_string(parts) + " parts launched, " + std::to_string(r0.second) + "/" + std::to_string(r1.second) + " runs built, " + std::to_string(r0.first) + "/" +
                    std::to_string(r1.first) + " launched, " + std::to_string(open) + " built with the sum part-launched");
    }
    // A pass of fewer runs than the cache keeps builds every one of them the second time, whatever their hashes: 60 runs a pass, no two passes of the 32 the same.
    {
        constexpr size_t kPasses = 32, kEach = 60;
        std::string lost;
        for (size_t p = 0; p < kPasses; ++p) {
            auto core_p = make_core();
            GpuBackend<FakeApi>& core = *core_p;
            Backend& b = core;
            BufferPtr x = b.alloc(4096 * sizeof(float), Memory::device), y = b.alloc(4096 * sizeof(float), Memory::device);
            b.wait(b.submit());
            auto pass = [&] {
                for (size_t r = 1; r <= kEach; ++r) {
                    for (int k = 0; k < 8; ++k) b.add(Slice{x.get(), 0}, CSlice{y.get(), 0}, 2 * (p * kEach + r));
                    b.wait(b.submit());
                }
                return core.take_runs();
            };
            const auto first = pass(), second = pass(), third = pass();
            if (lost.empty() && !(first.first == 0 && second.second == kEach && third.first == kEach && third.second == 0))
                lost = ": pass " + std::to_string(p) + " launched " + std::to_string(first.first) + "/" + std::to_string(second.first) + "/" + std::to_string(third.first) + " runs and built " +
                       std::to_string(second.second) + "/" + std::to_string(third.second);
        }
        require(lost.empty(), "each of the " + std::to_string(kEach) + " runs of " + std::to_string(kPasses) + " passes builds the second time it is seen and launches the third" + lost);
    }
    for (int fill = 0; fill < 2; ++fill) {
        // The run cache: a cycle of more runs than kRuns, then (fill) a decode after a prompt that filled it.
        auto core_p = make_core();
        GpuBackend<FakeApi>& core = *core_p;
        Backend& b = core;
        BufferPtr x = b.alloc(4096 * sizeof(float), Memory::device), y = b.alloc(4096 * sizeof(float), Memory::device);
        b.wait(b.submit());
        // As above: a gather, then 30 adds of n floats, the first chunk's 7 one at a time and the other 23 a run.
        // Read before a run is built; an exec takes one of the device's 2 MiB pages.
        const size_t kept = core.memory_kept(0), page = size_t(2) << 20;
        auto pass = [&](size_t n) {
            const uint32_t ids[2] = {0, 1};
            b.gather_rows(Slice{x.get(), 0}, CSlice{y.get(), 0}, 4, ids, 2);
            for (int k = 0; k < 30; ++k) b.add(Slice{x.get(), 0}, CSlice{y.get(), 0}, n);
            b.wait(b.submit());
        };
        if (fill) {
            for (size_t n = 1; n <= 64; ++n) {
                for (int twice = 0; twice < 2; ++twice) pass(n * 32);
                require(core.memory_kept(0) + n * page == kept, "the backend keeps memory free for the execs still to come alone, as the device's free memory lacks the " + std::to_string(n) +
                                                                    " built: " + std::to_string(core.memory_kept(0)) + " bytes of " + std::to_string(kept));
            }
            (void)core.take_runs();
            for (int k = 0; k < 4; ++k) pass(101 * 32);
            const auto decode = core.take_runs();
            require(decode.first == 3 && decode.second == 1, "runs issued one kernel at a time age the execs a prompt left in a full cache, so a decode's run builds the second time it is seen: " +
                                                                 std::to_string(decode.first) + " runs, " + std::to_string(decode.second) + " built");
            continue;
        }
        auto cycle = [&] {
            for (size_t n = 1; n <= 100; ++n) pass(n * 32);
        };
        cycle();
        cycle();
        b.sync();
        (void)b.memory_available();
        require(fake.runs <= 64, "the execs kept are bounded by kRuns, the least recently launched freed once their work is done: " + std::to_string(fake.runs.load()));
        (void)core.take_runs();
        cycle();
        const auto steady = core.take_runs();
        require(steady.first == 64 && steady.second == 0, "a cycle of more runs than kRuns keeps the execs it has and builds nothing more: " + std::to_string(steady.first) +
                                                              " runs, " + std::to_string(steady.second) + " built");
        require(core.memory_kept(0) + 64 * page == kept, "a full run cache keeps no memory free for execs: " + std::to_string(core.memory_kept(0)) + " bytes of " + std::to_string(kept));
        for (int k = 0; k < 128; ++k) pass(32);
        (void)core.take_runs();
        for (int twice = 0; twice < 2; ++twice) pass(101 * 32);
        const auto aged = core.take_runs();
        require(aged.first == 1 && aged.second == 1, "a run back sooner than the least recently launched exec was builds in its place");
    }
    for (const size_t cycle_runs : {size_t(128), size_t(129), size_t(150), size_t(256), size_t(257), size_t(1000)}) {
        // A cycle of more runs than the cache keeps, as a prompt's slices cut at each group sum issue: the execs kept stay and none is built again each cycle.
        auto core_p = make_core();
        GpuBackend<FakeApi>& core = *core_p;
        Backend& b = core;
        BufferPtr x = b.alloc(4096 * sizeof(float), Memory::device), y = b.alloc(4096 * sizeof(float), Memory::device);
        b.wait(b.submit());
        auto pass = [&](size_t n) {
            const uint32_t ids[2] = {0, 1};
            b.gather_rows(Slice{x.get(), 0}, CSlice{y.get(), 0}, 4, ids, 2);
            for (int k = 0; k < 30; ++k) b.add(Slice{x.get(), 0}, CSlice{y.get(), 0}, n);
            b.wait(b.submit());
            (void)b.memory_available();   // waits out the destroys of the execs evicted before, so no build is left out beside one
        };
        // Each pass of a cycle is one run of its own, told apart by its adds' size; shift gives a second cycle of other runs.
        auto cycle = [&](size_t shift) {
            for (size_t n = 1; n <= cycle_runs; ++n) pass(n * 4 - shift);
        };
        for (int warm = 0; warm < 3; ++warm) cycle(0);
        (void)core.take_runs();
        cycle(0);
        const auto steady = core.take_runs();
        const std::string at = std::to_string(cycle_runs) + " runs a cycle: " + std::to_string(steady.first) + " launched, " + std::to_string(steady.second) + " built";
        require(steady.first == 64 && steady.second == 0, "a cycle keeps kRuns execs and builds none again, " + at);
        // A decode between two prompts: the second decode finds its exec, and the prompt between builds nothing.
        for (int k = 0; k < 4; ++k) pass(4093);
        (void)core.take_runs();
        cycle(0);
        const auto prompt = core.take_runs();
        for (int k = 0; k < 4; ++k) pass(4093);
        const auto decode = core.take_runs();
        require(prompt.second == 0 && decode.first == 4 && decode.second == 0, "a prompt after a decode builds nothing and the next decode finds its exec, " + std::to_string(cycle_runs) + " runs a cycle: " +
                                                                                   std::to_string(prompt.second) + " built in the prompt, " + std::to_string(decode.first) + " launched and " +
                                                                                   std::to_string(decode.second) + " built in the decode");
        // A cycle of other runs, as a new cut gives: it builds once, at most kRuns execs, and then keeps them.
        for (int warm = 0; warm < 3; ++warm) cycle(2);
        const auto moved = core.take_runs();
        cycle(2);
        const auto settled = core.take_runs();
        require(moved.second <= 64 && settled.first == 64 && settled.second == 0, "a cycle of other runs builds at most kRuns execs once, " + std::to_string(cycle_runs) + " runs a cycle: " +
                                                                                     std::to_string(moved.second) + " built, then " + std::to_string(settled.first) + " launched and " +
                                                                                     std::to_string(settled.second) + " built");
    }
    {
        // Pass values past the first block in one submission, with a record between: the block grows, values taken before stay where their kernels read them (pass_arg).
        auto core_p = make_core();
        GpuBackend<FakeApi>& core = *core_p;
        Backend& b = core;
        constexpr size_t kIds = 65535, kSets = 6;   // 1.5 MiB of ids, past the first block of 1 MiB, each gather one launch of kGridY ids
        BufferPtr x = b.alloc(kIds * sizeof(float), Memory::device), y = b.alloc(kIds * sizeof(float), Memory::device);
        b.wait(b.submit());
        std::vector<std::vector<uint32_t>> sets(kSets, std::vector<uint32_t>(kIds));
        for (size_t s = 0; s < kSets; ++s)
            for (size_t i = 0; i < kIds; ++i) sets[s][i] = uint32_t((i * (2 * s + 1) + s) % kIds);   // a permutation of the rows each, every set its own
        // Each gather's ids as its kernel would read them, from the device place its arguments name.
        auto read = [&](const std::string& k) {
            const size_t at = std::strlen("llmx_gather|") + 2 * sizeof(void*);
            const uint32_t* ids = nullptr;
            std::memcpy(&ids, k.data() + at, sizeof(ids));
            return std::vector<uint32_t>(ids, ids + kIds);
        };
        auto pass = [&](bool& exact) {
            fake.issued.clear();
            for (size_t s = 0; s < kSets; ++s) {
                b.gather_rows(Slice{x.get(), 0}, CSlice{y.get(), 0}, 1, sets[s].data(), kIds);
                if (s == 2) b.sync();
            }
            b.sync();
            exact = fake.issued.size() == kSets;
            for (size_t s = 0; exact && s < kSets; ++s) exact = read(fake.issued[s]) == sets[s];
            const std::vector<std::string> issued = fake.issued;
            b.wait(b.submit());
            return issued;
        };
        // Growth is counted in allocations made, since the graves thread frees the outgrown block whenever it runs; the live count is read only once it has.
        const long before = fake.memory, made = fake.mallocs;
        bool exact1 = false, exact2 = false, exact3 = false;
        pass(exact1);
        const long grown = fake.mallocs;
        const std::vector<std::string> second = pass(exact2);
        b.sync();
        (void)b.memory_available();
        const long kept = fake.memory;
        const std::vector<std::string> third = pass(exact3);
        b.sync();
        (void)b.memory_available();
        require(exact1 && exact2 && exact3, "every gather reads its own ids, those taken before the block grew and after, across a record within the submission");
        require(grown == made + 1, "pass values past the first block grow it");
        require(second == third && fake.mallocs == grown, "the next passes take the grown block from its start, at the same places, and grow nothing more");
        require(kept == before && fake.memory == before, "the block a growth replaced is freed once its submission's work is done, so the grown one is the only one left");
    }
    {
        // A driver that counts freed memory some readings late, as once peers map it: a reading after sync has it all, one after a new allocation what is left, and memory another process took ends the wait.
        fake.peers = true;
        require(group_access<FakeApi>({0, 1}, nullptr).empty(), "the fake device's peers map its memory");
        fake.peers = false;
        fake.counts = true;
        {
            auto gpu = make_core();
            Backend& b = *gpu;
            constexpr size_t kBytes = size_t(64) << 20;
            b.sync();
            const size_t none = b.memory_available().value_or(0);
            BufferPtr held = b.alloc(kBytes, Memory::device);
            b.sync();
            const size_t one = b.memory_available().value_or(0);
            fake.late = 20;
            held.reset();
            b.sync();
            const size_t back = b.memory_available().value_or(0);
            require(one + kBytes == none && back == none, "a reading after sync has the memory just dropped, though the driver counts it 20 readings late");
            // A weight, whose bytes the pass-memory peak leaves out, as it does a repack's side copies.
            const std::vector<uint8_t> file(kBytes);
            held = b.adopt(file.data(), kBytes);
            held.reset();
            b.sync();
            require(b.memory_available().value_or(0) == none, "a weight just dropped is in the reading after sync");
            held = b.alloc(kBytes, Memory::device);
            held.reset();
            b.sync();
            fake.slow_malloc = true;
            held = b.adopt(file.data(), kBytes / 2);
            const long asks = fake.readings;
            require(b.memory_available().value_or(0) == none - kBytes / 2 && fake.readings - asks < 100, "a weight made after a drop is not waited for");
            held.reset();
            b.sync();
            (void)b.memory_available();
            for (const size_t bytes : {size_t(1) << 20, (size_t(1) << 20) + 4, (size_t(2) << 20) - 4}) {
                held = b.alloc(bytes, Memory::device);
                held.reset();
                b.sync();
                const long shared = fake.readings;
                require(b.memory_available().value_or(0) == none && fake.readings - shared < 10, "a reading after a drop of " + std::to_string(bytes) + " bytes, which shares its pages with another buffer, waits for nothing");
            }
            held = b.alloc(kBytes, Memory::device);
            held.reset();
            b.sync();
            BufferPtr next = b.alloc(kBytes / 2, Memory::device);
            const long read = fake.readings;
            require(b.memory_available().value_or(0) == none - kBytes / 2 && fake.readings - read < 100, "a reading after a drop and a new allocation has what both leave, without a wait to its end");
            next.reset();
            b.sync();
            (void)b.memory_available();
            // An allocation as large as the drop, made between the graves thread's two looks, at what was allocated and at the driver's figure, is taken off once.
            held = b.alloc(kBytes, Memory::device);
            fake.hold_reading = 1;
            held.reset();
            b.sync();
            for (int i = 0; i < 5000 && fake.hold_reading != 2; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            const bool between = fake.hold_reading == 2;
            fake.slow_malloc = true;
            next = b.alloc(kBytes, Memory::device);
            fake.hold_reading = 0;
            require(between && b.memory_available().value_or(0) == none - kBytes, "a reading has the memory just dropped where an allocation was made while the drop's own reading ran");
            next.reset();
            b.sync();
            (void)b.memory_available();
            next = b.alloc(kBytes / 2, Memory::device);
            const long live = fake.memory;
            next.reset();
            b.sync();
            // Another process takes memory only once the drop is freed, so the figure waited for is the one before it did.
            for (int i = 0; i < 5000 && fake.memory == live; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            {
                std::lock_guard<std::mutex> lock(fake.ranges_m);
                fake.used += kBytes;
            }
            std::vector<std::string> said;
            core::verbose_notes(true);
            core::LiveLine shown = core::hold_live_line([&](const std::string& line) { said.push_back(line); });
            const auto t0 = std::chrono::steady_clock::now();
            const size_t other = b.memory_available().value_or(0);
            const auto took = std::chrono::steady_clock::now() - t0;
            core::hold_live_line(std::move(shown));
            core::verbose_notes(false);
            require(other == none - kBytes && took < std::chrono::seconds(5), "memory another process took meanwhile ends the wait with the driver's figure");
            require(said.size() == 1 && said[0].find("does not count 64.0 MiB") != std::string::npos, "under --verbose a wait that ran out says so once, with the bytes it missed: " + (said.empty() ? "nothing" : said[0]));
            // A full card: what a drop gave back is refused until the driver counts it.
            const size_t rest = b.memory_available().value_or(0) - kBytes * 3 / 2;
            {
                std::lock_guard<std::mutex> lock(fake.ranges_m);
                fake.used += rest;
            }
            held = b.alloc(kBytes, Memory::device);
            held.reset();
            b.sync();
            try {
                held = b.alloc(kBytes, Memory::device);
            } catch (const std::bad_alloc&) {
            }
            require(held != nullptr, "an allocation refused while the driver still counts memory just dropped is made once it does");
            const long asked = fake.readings;
            bool refused = false;
            try {
                (void)b.alloc(kBytes, Memory::device);
            } catch (const std::bad_alloc&) {
                refused = true;
            }
            require(refused && fake.readings == asked + 1, "an allocation refused with nothing dropped before it throws after the one reading its message states, without a wait for the driver");
            fake.used -= rest + kBytes, fake.late = 0;
        }
        fake.counts = false, fake.used = 0, fake.sizes.clear(), fake.uncounted.clear();
    }
    {
        // Pass values over a submission whose argument ring moves to its next slot, the slots placed end to end: a slot is its own pinned block, and one copy never spans two (pass_arg).
        fake.pinned_end_to_end = true;
        fake.arena.assign(4 * FakeApi::kPinnedBlock, 0);
        fake.arena_used = 0;
        fake.spanning = 0;
        {
            auto core_p = make_core();
            GpuBackend<FakeApi>& core = *core_p;
            Backend& b = core;
            constexpr size_t kIds = 64, kSets = 3, kRounds = 6000;   // 256 bytes a set, a ring take each, so a slot fills exactly between two sets of one submission
            require(fake.arena_used == 4 * FakeApi::kPinnedBlock, "the argument ring's four slots sit end to end in the arena");
            BufferPtr x = b.alloc(kIds * sizeof(float), Memory::device), y = b.alloc(kIds * sizeof(float), Memory::device);
            b.wait(b.submit());
            auto read = [&](const std::string& k) {
                const size_t at = std::strlen("llmx_gather|") + 2 * sizeof(void*);
                const uint32_t* ids = nullptr;
                std::memcpy(&ids, k.data() + at, sizeof(ids));
                return std::vector<uint32_t>(ids, ids + kIds);
            };
            bool exact = true;
            std::string error;
            try {
                for (size_t r = 0; r < kRounds; ++r) {
                    std::vector<std::vector<uint32_t>> sets(kSets, std::vector<uint32_t>(kIds));
                    for (size_t s = 0; s < kSets; ++s)
                        for (size_t i = 0; i < kIds; ++i) sets[s][i] = uint32_t((i + r * kSets + s) % kIds);
                    fake.issued.clear();
                    for (size_t s = 0; s < kSets; ++s) b.gather_rows(Slice{x.get(), 0}, CSlice{y.get(), 0}, 1, sets[s].data(), kIds);
                    b.sync();
                    exact = exact && fake.issued.size() == kSets;
                    for (size_t s = 0; exact && s < kSets; ++s) exact = read(fake.issued[s]) == sets[s];
                    b.wait(b.submit());
                }
            } catch (const std::exception& e) {
                error = e.what();
            }
            require(error.empty() && fake.spanning == 0, "no pass copy spans two pinned blocks placed end to end: " + std::to_string(fake.spanning) + " refused " + error);
            require(exact, "every gather reads its own ids across the argument ring's slots");
            require(fake.arena_used == 4 * FakeApi::kPinnedBlock && kRounds * kSets * 256 > 4 * FakeApi::kPinnedBlock, "the sets pass every slot boundary of the ring");
        }
        fake.pinned_end_to_end = false;
        fake.arena.clear();
    }
    // Sets wider than a slot of the argument ring go through the staging ring, up to more than the whole of it, and so does a list its kernel reads in place where a slot holds it (pass_arg, arg).
    // Each ring's slots sit end to end in turn, so a copy joined over two of them is refused.
    for (const size_t block : {FakeApi::kPinnedBlock, kStageBytes}) {
        const bool staged = block == kStageBytes;
        fake.pinned_end_to_end = true;
        fake.pinned_block = block;
        fake.arena.assign(4 * block, 0);
        fake.arena_used = 0;
        fake.spanning = 0;
        {
            auto core_p = make_core();
            GpuBackend<FakeApi>& core = *core_p;
            Backend& b = core;
            require(fake.arena_used == 4 * block, "a ring's four slots sit end to end in the arena");
            const size_t slot = block / sizeof(uint32_t), kRows = 64, kNarrow = 100, kGrid = 65535;
            const std::vector<size_t> sets = staged ? std::vector<size_t>{slot, slot + 1, 4 * slot + 7} : std::vector<size_t>{slot, slot + 1, 2 * slot, 5 * slot + 7};
            BufferPtr x = b.alloc(sets.back() * sizeof(float), Memory::device), y = b.alloc(kRows * sizeof(float), Memory::device);
            // Ids that differ from slot to slot, so a piece at another's place shows.
            auto ids_of = [&](size_t n, size_t seed) {
                std::vector<uint32_t> ids(n);
                for (size_t i = 0; i < n; ++i) ids[i] = uint32_t((i * 7 + i / slot + seed) % kRows);
                return ids;
            };
            // The list a launch's arguments name behind `before` pointers.
            auto listed = [&](const std::string& k, const char* name, size_t before) {
                const uint32_t* ids = nullptr;
                const size_t at = std::strlen(name) + 1 + before * sizeof(void*);
                if (k.rfind(std::string(name) + "|", 0) == 0) std::memcpy(&ids, k.data() + at, sizeof(ids));
                return ids;
            };
            for (const size_t wide : sets) {
                const std::string what = std::to_string(wide) + " ids";
                const std::vector<uint32_t> head = ids_of(kNarrow, 1), body = ids_of(wide, 2), tail = ids_of(kNarrow, 3);
                std::string error;
                const uint32_t *h = nullptr, *w = nullptr, *t = nullptr, *again = nullptr;
                bool exact = false;
                const Ticket before = b.submit();
                Ticket inside = before;
                b.wait(before);
                fake.issued.clear();
                try {
                    for (const auto* set : {&head, &body, &tail, &body}) b.gather_rows(Slice{x.get(), 0}, CSlice{y.get(), 0}, 1, set->data(), set->size());
                    inside = b.last_ticket();   // before sync(), which records one of its own
                    b.sync();
                    const size_t launches = (wide + kGrid - 1) / kGrid;
                    if (fake.issued.size() == 2 + 2 * launches) {
                        h = listed(fake.issued[0], "llmx_gather", 2), w = listed(fake.issued[1], "llmx_gather", 2);
                        t = listed(fake.issued[1 + launches], "llmx_gather", 2), again = listed(fake.issued[2 + launches], "llmx_gather", 2);
                        exact = h && w && t && std::equal(head.begin(), head.end(), h) && std::equal(body.begin(), body.end(), w) && std::equal(tail.begin(), tail.end(), t);
                    }
                    b.wait(b.submit());
                } catch (const std::exception& e) {
                    error = e.what();
                }
                require(error.empty() && fake.spanning == 0, "a gather of " + what + " is taken, no copy spanning two pinned blocks: " + std::to_string(fake.spanning) + " refused " + error);
                require(exact, "a gather of " + what + " and the narrow ones beside it read their own ids");
                require(again == w, "a second gather of the same " + what + " in the submission reads the first's copy");
                // A ticket recorded inside the pass is a slot taken again, which waits for the device: here the first slot of the wide list, once.
                const bool wraps = staged && wide > 4 * slot;
                require(error.empty() && inside == before + (wraps ? 1 : 0), "a gather of " + what + (wraps ? " comes round to its own slots" : " waits for no slot") + ": " + std::to_string(inside - before) + " tickets inside");
            }
            if (!staged) {
                constexpr size_t kTaps = 8, kTapRows = 40000;
                const std::vector<uint32_t> taps = ids_of(kTapRows * kTaps, 4);
                std::string error;
                bool exact = false;
                fake.issued.clear();
                try {
                    b.tap_weighted_rows(Slice{x.get(), 0}, CSlice{y.get(), 0}, 1, taps.data(), kTapRows, kTaps, CSlice{y.get(), 0}, CSlice{x.get(), kTapRows}, kTaps, 1, false);
                    b.sync();
                    const uint32_t* read = fake.issued.size() == 1 ? listed(fake.issued[0], "llmx_tap_weighted_rows", 4) : nullptr;
                    exact = read && std::equal(taps.begin(), taps.end(), read);
                    b.wait(b.submit());
                } catch (const std::exception& e) {
                    error = e.what();
                }
                require(error.empty() && exact, "a tap sum whose list is wider than a slot reads its own taps: " + error);
            }
        }
        fake.pinned_end_to_end = false;
        fake.pinned_block = FakeApi::kPinnedBlock;
        fake.arena.clear();
    }
    {
        // Kernels whose grid height is a row each take more rows than a launch holds in parts, each naming its own rows (launch_rows).
        auto core_p = make_core();
        Backend& b = *core_p;
        constexpr size_t kGrid = 65535, kMost = 2 * kGrid + 3, kWidth = 2, kTaps = 3;
        BufferPtr x = b.alloc(kMost * kWidth * sizeof(float), Memory::device), y = b.alloc(kMost * kTaps * sizeof(float), Memory::device);
        const std::vector<uint32_t> ids(kMost * kTaps, 0);
        const std::vector<float> weights(kMost * kTaps, 1.0f);
        b.wait(b.submit());
        const Slice out{x.get(), 0};
        const CSlice in{y.get(), 0};
        // Each kernel's pointers in the order it takes them, with the bytes a row moves each by.
        struct Case {
            const char* name;
            std::vector<size_t> steps;
            std::function<void(size_t)> call;
        };
        const std::vector<Case> cases{
            {"llmx_gather", {kWidth * 4, 0, 4}, [&](size_t rows) { b.gather_rows(out, in, kWidth, ids.data(), rows); }},
            {"llmx_mix_rows", {kWidth * 4, 0, kTaps * 4, kTaps * 4}, [&](size_t rows) { b.mix_rows(out, in, kWidth, 1, ids.data(), weights.data(), rows, kTaps); }},
            {"llmx_sigmoid_gate_rows", {kWidth * 4, 0, 0, 0, 0, 0}, [&](size_t rows) { b.sigmoid_gate_rows(out, in, in, in, in, in, rows, kWidth, ids.data(), ids.data()); }},
            {"llmx_tap_weighted_rows", {kWidth * 4, 0, 0, kTaps * 4, kTaps * 4}, [&](size_t rows) { b.tap_weighted_rows(out, in, kWidth, ids.data(), rows, kTaps, in, in, kTaps, kWidth, false); }},
        };
        for (const Case& c : cases)
            for (const size_t rows : {kGrid, kGrid + 1, kMost}) {
                const std::string what = std::string(c.name) + " of " + std::to_string(rows) + " rows";
                std::string error, heights;
                fake.watched.clear();
                fake.watching = true;
                try {
                    c.call(rows);
                    b.sync();
                } catch (const std::exception& e) {
                    error = e.what();
                }
                fake.watching = false;
                const size_t parts = (rows + kGrid - 1) / kGrid;
                bool own = error.empty() && fake.watched.size() == parts;
                for (size_t p = 0; p < fake.watched.size(); ++p) {
                    const GroupLaunch& l = fake.watched[p];
                    heights += " " + std::to_string(l.rows);
                    // A part past its own rows would write past the output, so its height is held too.
                    own = own && l.name == c.name && l.rows == std::min(kGrid, rows - p * kGrid);
                    for (size_t i = 0; own && i < c.steps.size(); ++i) {
                        const uint8_t *first = nullptr, *here = nullptr;
                        std::memcpy(&first, fake.watched[0].args.data() + i * sizeof(void*), sizeof(first));
                        std::memcpy(&here, l.args.data() + i * sizeof(void*), sizeof(here));
                        own = here == first + p * kGrid * c.steps[i];
                    }
                }
                require(own, what + " runs in " + std::to_string(parts) + " launches, each of its own rows alone, heights:" + heights + " " + error);
                try {
                    b.wait(b.submit());
                } catch (const std::exception&) {
                }
            }
    }
    {
        // The routed products' launches past a grid's height, a group or an entry a row: each part names its own first one in the argument `first` and nothing else of it differs.
        struct Case {
            const char* name;   // a kernel the case launches
            unsigned wave;
            Dtype dtype;
            uint32_t type;
            size_t nin, nout, experts, k, chunk;   // chunk: the entries of one expert a group holds, 0 where a launch counts entries
            bool prompt;
        };
        constexpr size_t kGrid = 65535;
        constexpr uint32_t q8 = quant::GGML_TYPE_Q8_0;
        const std::vector<Case> cases{
            {"llmx_q4_k_routed_tile16_mat", 32, Dtype::f16, quant::GGML_TYPE_Q4_K, 256, 64, 8, 8, 64, true},
            {"llmx_q8_0_routed_tile16", 64, Dtype::f16, q8, 64, 64, 8, 8, 64, true},
            {"llmx_q8_0_routed_tile8", 64, Dtype::int8, q8, 64, 64, 8, 8, 64, true},
            {"llmx_q8_0_routed_half8_g8", 64, Dtype::int8, q8, 64, 8, 8, 8, 8, false},
            {"llmx_exp20_row", 64, Dtype::int8, q8, 640, 2560, 512, 1, 0, false},
            // An entry of 64 inputs is 2 blocks, an even count below the wave's 64 lanes, which kRoutedRows gives the half-block build in single steps at every height.
            {"llmx_q8_0_routed_half8s1", 64, Dtype::int8, q8, 64, 8, 2048, 1, 0, false},
            {"llmx_routed_f32", 64, Dtype::f32, quant::GGML_TYPE_F32, 64, 8, 8, 1, 0, false},
        };
        const unsigned saved_wave = fake.wave;
        FakeApi::int16_dot_module = FakeApi::int16_image;
        for (const Case& c : cases) {
            fake.wave = c.wave;
            auto core_p = make_core();
            Backend& b = *core_p;
            b.set_run_dtype(c.dtype, true);
            // Only its address is read, so a buffer has its logical size and no memory.
            const auto shape = [](size_t bytes) {
                FakeApi::address_only = true;
                auto buffer = std::make_unique<GpuBuffer<FakeApi>>(bytes, false, std::make_shared<Graves<FakeApi>>());
                FakeApi::address_only = false;
                return buffer;
            };
            const auto w = shape(quant::row_bytes(c.type, c.nin, c.nout * c.experts));
            const WeightView view{c.type, {w.get(), 0}};
            const bool down = !std::strcmp(c.name, "llmx_exp20_row");
            if (down) {
                require(b.repack_experts(view, {}, c.nin, c.nout, c.experts, 10), "the down stack of the routed cut packs");
                b.wait(b.submit());
            }
            // Two launches of 64-entry groups already take 4.2 million entries, so those stop there.
            for (const size_t height : c.prompt ? std::vector<size_t>{kGrid, kGrid + 1} : std::vector<size_t>{kGrid, kGrid + 1, 2 * kGrid + 3}) {
                const size_t entries = c.chunk ? c.chunk * height - c.experts * (c.chunk - 1) : height, rows = entries / c.k;
                const auto x = shape(entries * c.nin * sizeof(float)), y = shape(entries * c.nout * sizeof(float)), ids = shape(entries * sizeof(float));
                Backend::Routing routing{{ids.get(), 0}, {ids.get(), 0}, c.k, c.experts};
                // The packed down stack has 512 experts, which a grouped build takes; more experts than a grouping counts leave each entry its own row.
                if (down) routing.own = {ids.get(), 0}, routing.experts = routing.most = 2048;
                const RowRun run{rows, c.prompt ? rows : 1};
                std::string error, heights;
                (void)core_p->take_kernel_paths(), (void)core_p->take_launches();
                fake.watched.clear();
                fake.watching = true;
                try {
                    b.matmul_experts({{view, {y.get(), 0}, c.nout}}, {x.get(), 0}, c.nin, rows, routing, {&run, 1}, c.dtype);
                    b.sync();
                } catch (const std::exception& e) {
                    error = e.what();
                }
                fake.watching = false;
                // A routed product no plan row decides is in the record by its kernel, beside those a row launched.
                const KernelPaths record = core_p->take_kernel_paths();
                kernel_record::whole(record, core_p->take_launches(), require, c.name);
                if (!std::strcmp(c.name, "llmx_q8_0_routed_tile8")) require(record.launches.empty() && !record.unplanned.empty(), "the routed Q8_0 tile, which no plan row names, is in the record as a launch no row decided");
                std::map<std::string, std::vector<const GroupLaunch*>> builds;
                for (const GroupLaunch& l : fake.watched)
                    if (l.rows > 1) builds[l.name];
                for (const GroupLaunch& l : fake.watched)
                    if (const auto at = builds.find(l.name); at != builds.end()) at->second.push_back(&l);
                const size_t parts = (height + kGrid - 1) / kGrid;
                bool cut = error.empty() && builds.count(c.name), first = cut;
                for (const auto& [name, launches] : builds) {
                    heights += " " + name;
                    cut = cut && launches.size() == parts;
                    size_t place = SIZE_MAX;
                    for (size_t p = 0; p < launches.size(); ++p) {
                        const GroupLaunch &l = *launches[p], &from = *launches[0];
                        heights += " " + std::to_string(l.rows);
                        cut = cut && l.rows == std::min(kGrid, height - std::min(height, p * kGrid)) && l.blocks == from.blocks && l.threads == from.threads && l.args.size() == from.args.size();
                        size_t moved = 0;
                        for (size_t i = 0; cut && i < l.args.size(); i += 8) {
                            uint64_t here = 0, there = 0;
                            const size_t n = std::min<size_t>(8, l.args.size() - i);
                            std::memcpy(&here, l.args.data() + i, n), std::memcpy(&there, from.args.data() + i, n);
                            if (here == there) continue;
                            ++moved;
                            if (place == SIZE_MAX) place = i;
                            first = first && place == i && there == 0 && here == p * kGrid;
                        }
                        first = first && moved == (p ? 1 : 0);
                    }
                }
                const std::string what = std::string(c.name) + " at a height of " + std::to_string(height);
                require(cut, what + " runs in " + std::to_string(parts) + " launches a build:" + heights + " " + error);
                require(first, what + " names each launch's own first row alone");
                try {
                    b.wait(b.submit());
                } catch (const std::exception&) {
                }
            }
        }
        {
            // An exact product cut in parts writes only its own outputs, so the twin of its input stays.
            fake.wave = 64;
            auto core_p = make_core();
            Backend& b = *core_p;
            constexpr size_t entries = kGrid + 1, nin = 64, nout = 8, experts = 8;
            BufferPtr w = b.alloc(quant::row_bytes(q8, nin, nout * experts), Memory::device), f = b.alloc(nin * nout * experts * sizeof(float), Memory::device);
            BufferPtr x = b.alloc(entries * nin * sizeof(float), Memory::device), y = b.alloc(entries * nout * sizeof(float), Memory::device);
            BufferPtr ids = b.alloc(entries * sizeof(float), Memory::device);
            const Backend::Routing routing{{ids.get(), 0}, {ids.get(), 0}, 1, experts};
            const RowRun run{entries, 1};
            // The scratch is made before the first pass, as a placed model's is, since an allocation inside a call drops the kept twins.
            backend::PassWidths widths;
            widths.rows = entries, widths.routed = 1, widths.expert_in = nin, widths.expert_out = nout;
            b.reserve_scratch(widths);
            fake.watched.clear();
            fake.watching = true;
            for (const bool exact : {false, true, false})
                b.matmul_experts({{{exact ? quant::GGML_TYPE_F32 : q8, {exact ? f.get() : w.get(), 0}}, {y.get(), 0}, nout}}, {x.get(), 0}, nin, entries, routing, {&run, 1}, Dtype::int8);
            b.wait(b.submit());
            fake.watching = false;
            const auto count = [](const char* part) {
                return std::count_if(fake.watched.begin(), fake.watched.end(), [&](const GroupLaunch& l) { return l.name.find(part) != std::string::npos; });
            };
            require(count("llmx_routed_f32") == 2 && count("llmx_twin") == 1,
                    "a cut exact product keeps its input's twin: " + std::to_string(count("llmx_routed_f32")) + " exact launches, " + std::to_string(count("llmx_twin")) + " twins");
        }
        FakeApi::int16_dot_module = nullptr;
        fake.wave = saved_wave;
    }
    require(fake.runs == 0, "every run's exec is freed with the backend");
    require(fake.memory == 0 && fake.host == 0, "every device and host allocation is freed with the backend");
    require(fake.streams == 0 && fake.events == 0 && fake.modules == 0 && fake.signals == 0, "every stream, event, module and signal is released with the backend");
    {
        // A card of the same device and driver at another index and PCI address computes the same bits, so a kept disk cache is adopted whichever card a member lands on.
        auto first = make_core(0), second = make_core(1);
        require(second->identity() == first->identity(), "another index of the same device gives the same identity: " + second->identity());
    }
    {
        // A handoff's counts are written and waited for by both devices' streams, so they lie where either device's streams take them.
        auto sender = make_core(0), reader = make_core(1);
        constexpr size_t kBytes = 64;
        BufferPtr from = sender->alloc(kBytes, Memory::host_visible), to = reader->alloc(kBytes, Memory::device);
        fake.blocks_bound = true;
        std::string error;
        bool same = true;
        std::unique_ptr<Handoff> h;
        try {
            h = sender->handoff({reader.get()});
            same = !h->by_events();
            for (int round = 1; round <= 3; ++round) {
                h->begin();
                const std::vector<uint8_t> sent(kBytes, (uint8_t)round);
                sender->write(*from, 0, sent.data(), kBytes);
                h->sent();
                h->take(0, *to, 0, *from, 0, kBytes);
                h->taken(0);
                std::vector<uint8_t> got(kBytes);
                reader->read(*to, 0, got.data(), kBytes);
                same = same && got == sent;
            }
        } catch (const std::exception& e) {
            error = e.what();
        }
        fake.blocks_bound = false;
        require(error.empty() && same, "a handoff orders by counters that its sender and reader streams both take where a driver binds a small pinned block to the device that made it: " + error);
    }
    {
        // Where stream word waits do not hold another device's stream, as HIP's on Windows, a handoff still serves its reader, ordered by events: each side's stream waits for the other's event, and no word is waited for or written.
        auto sender = make_core(0), reader = make_core(1);
        // A tensor group's sums wait on words, so the same fact refuses a group.
        const std::vector<Backend*> pair = {sender.get(), reader.get()};
        const auto group_refused = [&] {
            try {
                sender->member_order(pair, 2, 1, 16);
            } catch (const std::runtime_error&) {
                return true;
            }
            return false;
        };
        constexpr size_t kBytes = 64;
        BufferPtr from = sender->alloc(kBytes, Memory::host_visible), to = reader->alloc(kBytes, Memory::device);
        FakeApi::crossing_words = false;
        const bool group_off = group_refused();
        const int events = fake.events;
        bool same = true, crossed = false, cleared = false, lost = false, kept = false;
        std::string error;
        try {
            std::unique_ptr<Handoff> h = sender->handoff({reader.get()});
            same = h && h->serves(0) && h->by_events();
            fake.waited_word = nullptr;
            for (int round = 1; same && round <= 3; ++round) {
                fake.stream_waits.clear();
                h->begin();
                const std::vector<uint8_t> sent(kBytes, (uint8_t)round);
                sender->write(*from, 0, sent.data(), kBytes);
                h->sent();
                h->take(0, *to, 0, *from, 0, kBytes);
                h->taken(0);
                std::vector<uint8_t> got(kBytes);
                reader->read(*to, 0, got.data(), kBytes);
                same = got == sent;
                crossed = crossed || std::any_of(fake.stream_waits.begin(), fake.stream_waits.end(), [](const std::pair<int*, int*>& w) { return w.first != w.second; });
            }
            // A query that fails says nothing of the take, so the handoff is not clear and the reader keeps the failure.
            cleared = h->clear();
            fake.dead = fake.stream_waits.front().second;
            lost = !h->clear();
            fake.dead = nullptr;
            try {
                reader->submit();
            } catch (const std::runtime_error&) {
                kept = true;
            }
        } catch (const std::exception& e) {
            error = e.what();
        }
        const bool no_words = fake.waited_word.load() == nullptr, freed = fake.events == events;
        FakeApi::crossing_words = true;
        require(error.empty() && same && crossed && no_words && freed, "a handoff where stream word waits do not cross devices serves its reader by events on both streams, says so, and frees them: " + error);
        require(cleared && lost && kept, std::string("a handoff ordered by events is clear once its takes are done, and not where the query of one fails, which its reader's next call throws: ") + (cleared ? "clear " : "") + (lost ? "lost " : "") + (kept ? "kept" : ""));
        require(group_off && !group_refused(), "a tensor group is refused exactly where stream word waits do not cross devices");
    }
    // The pick of a member order names a time only where the group was timed.
    require(order_times(1.25, 2.5, 8) == "1.250 ms of sums of 8 floats in all against 2.500 as listed", "a timed pick names both times: " + order_times(1.25, 2.5, 8));
    require(order_times(1.25, kUntimed, 8) == "1.250 ms of sums of 8 floats in all against an untimed group as listed", "a listing that was not timed has no time beside the pick's: " + order_times(1.25, kUntimed, 8));
    require(order_times(kUntimed, kUntimed, 8) == "sums of 8 floats not timed", "an order that was not timed names no time: " + order_times(kUntimed, kUntimed, 8));
    require(gather_reads_what_it_wrote(), "every word a block of the expert gather reads is one it wrote, and each byte is its run's");
    // The rows a group's sums are timed at first: a pass's own up to kTimedCeiling floats, past it their first halving under it, and one row where a row alone is wider.
    require(timed_rows(512, 5120) == 512 && timed_rows(kTimedCeiling / 4096, 4096) == kTimedCeiling / 4096, "sums up to the ceiling are timed at the pass's rows");
    require(timed_rows(2048, 5120) == 2048 && timed_rows(2048, 8192) == 2048, "a pass of 2048 rows is timed at its own size up to a width of 8192");
    require(timed_rows(32768, 5120) == 2048 && timed_rows(32768, 4096) == 4096 && timed_rows(5000, 5120) == 2500, "sums past the ceiling are timed at the first halving of the pass's rows under it");
    require(timed_rows(8, kTimedCeiling + 1) == 1 && timed_rows(8, 0) == 8 && timed_rows(0, 5120) == 0, "a row wider than the ceiling is timed alone, and rows of no floats stay as they are");
    // The duel that keeps a wrap, pulls or copies: host copies need 0.7 of the best kernel form's median, the wrap 0.9, since a pass also makes host copies wait on host events their timing does not see.
    require(!duel_keeps(GpuSumForm::pulls, 0.8, 1.0) && !duel_keeps(GpuSumForm::pulls, 1.0, 1.0) && !duel_keeps(GpuSumForm::copies, 0.75, 1.0), "pulls and copies that win a duel by less than the host margin are not kept");
    require(duel_keeps(GpuSumForm::pulls, 0.6, 1.0) && duel_keeps(GpuSumForm::copies, 0.7, 1.0), "pulls and copies that win a duel by more than the host margin are kept");
    require(duel_keeps(GpuSumForm::wrap, 0.85, 1.0) && !duel_keeps(GpuSumForm::wrap, 0.95, 1.0), "the wrap keeps its own margin");
    require(dueled(GpuSumForm::pulls) && dueled(GpuSumForm::copies) && dueled(GpuSumForm::wrap) && !dueled(GpuSumForm::shares) && !dueled(GpuSumForm::one_shot) && !dueled(GpuSumForm::chain), "only the wrap, pulls and copies are dueled");
    // The prompt tile by width, cache types and the module of llmx_attention_tile256_gfx906, which a device of another target or xnack mode refuses, on 32- and 64-lane waves; invalid heads launch nothing.
    for (const unsigned wave : {32u, 64u}) {
        for (const bool refused : {false, true}) {
            fake.no_tile = refused;
            fake.wave = wave;
            {
                auto core_p = make_core();
                GpuBackend<FakeApi>& core = *core_p;
                Backend& b = core;
                auto tile = [&](int dim, KVType kt, KVType vt, int heads_kv, int n_head = 4, size_t views = 1, size_t rows = 40) {
                    const int32_t block[2] = {0, 1};
                    std::unique_ptr<KVStorage> kv = b.kv_alloc(1, 2, dim, 2 * kBlockTokens, kt, vt, {}, {}, {});
                    BufferPtr q = b.alloc(views * rows * n_head * dim * sizeof(float), Memory::device), o = b.alloc(views * rows * n_head * dim * sizeof(float), Memory::device);
                    // The extent of a prompt read in parts, which takes the tile whatever rows a part has.
                    const KVView view = {kv.get(), block, (rows + kBlockTokens - 1) / kBlockTokens, 0, rows, std::max<size_t>(rows, 40)};
                    const std::vector<KVView> all(views, view);
                    b.kv_write(0, &view, 1, {q.get(), 0}, {q.get(), 0}, {});
                    b.wait(b.submit());
                    fake.watched.clear();
                    fake.watching = true;
                    std::string threw;
                    try {
                        b.attention({q.get(), 0}, 0, all.data(), views, {o.get(), 0}, n_head, heads_kv, dim);
                    } catch (const std::exception& e) {
                        threw = e.what();
                    }
                    b.wait(b.submit());
                    fake.watching = false;
                    std::string names = threw.empty() ? "" : "threw";
                    for (const GroupLaunch& l : fake.watched) names += l.name + " ";
                    return names;
                };
                const std::string at = (refused ? " where its module does not load" : " where its module loads") + std::string(wave == 32 ? " on 32-lane waves" : " on 64-lane waves");
                auto takes = [&](const std::string& got, const std::string& want) { require(got == want, "a prompt takes " + want + at + ": " + got); };
                takes(tile(256, KVType::f16, KVType::f16, 2), refused ? "llmx_attention_tile256_h " : "llmx_attention_tile256_gfx906 ");
                // On 32-lane waves the 256-wide halves tile holds 64 rows a block, and 32 where that makes at most 14 blocks to 10 of 64 (gpu_shape::kAttentionWideShare); 64-lane waves hold 32 a block in one build.
                if (refused) {
                    struct Wide { size_t views, rows; bool mid; unsigned blocks32, blocks64; };
                    for (const Wide& w : {Wide{1, 40, false, 4, 8}, Wide{1, 32, true, 4, 4}, Wide{1, 64, false, 4, 8}, Wide{1, 96, false, 8, 12}, Wide{4, 32, true, 16, 16}}) {
                        takes(tile(256, KVType::f16, KVType::f16, 2, 4, w.views, w.rows), wave == 32 && w.mid ? "llmx_attention_tile256_h_mid " : "llmx_attention_tile256_h ");
                        require(fake.watched.size() == 1 && fake.watched[0].blocks == (wave == 32 ? w.blocks32 : w.blocks64) && fake.watched[0].threads == 256,
                                std::to_string(w.views) + " 256-wide f16 views of " + std::to_string(w.rows) + " rows and 4 heads launch " + std::to_string(wave == 32 ? w.blocks32 : w.blocks64) + " blocks of 256 threads" + at);
                    }
                }
                // 40 rows of 4 heads are 12 blocks of 16 rows, the most the build of 16 rows takes on 4 units of 64 lanes or 2 of 32 and that of 32 rows on 1 of 32; past them come the 32 rows a block of 64-lane waves and the 64 of 32-lane ones.
                struct Want { unsigned units; int heads; const char* build; unsigned blocks; };
                const std::vector<Want> wants = wave == 32 ? std::vector<Want>{{2, 4, "llmx_attention_tile_h_few ", 12}, {1, 4, "llmx_attention_tile_h_mid ", 8}, {1, 8, "llmx_attention_tile_h ", 8}}
                                                           : std::vector<Want>{{4, 4, "llmx_attention_tile_h_few ", 12}, {3, 4, "llmx_attention_tile_h ", 8}};
                const unsigned want_threads = wave == 32 ? 128 : 256;
                for (const Want& w : wants) {
                    core.caps().compute_units = w.units;
                    takes(tile(128, KVType::f16, KVType::f16, 2, w.heads), w.build);
                    require(fake.watched.size() == 1 && fake.watched[0].blocks == w.blocks && fake.watched[0].threads == want_threads,
                            "a 128-wide f16 prompt of 40 rows and " + std::to_string(w.heads) + " heads on " + std::to_string(w.units) + " units launches " + std::to_string(w.blocks) + " blocks of " + std::to_string(want_threads) + " threads" + at);
                }
                // Many views fill one unit, so there the smaller build runs where it makes hardly more blocks: 16 views of 16 rows make as many of any size, of 32 rows as many of 32 as of 64, and of 48 half again as many of 16 as of 32.
                struct Views { size_t views, rows; const char* on32; unsigned blocks32; const char* on64; unsigned blocks64; };
                for (const Views& v : {Views{16, 16, "llmx_attention_tile_h_few ", 64, "llmx_attention_tile_h_few ", 64}, Views{16, 32, "llmx_attention_tile_h_mid ", 64, "llmx_attention_tile_h ", 64},
                                       Views{16, 48, "llmx_attention_tile_h ", 64, "llmx_attention_tile_h ", 128}, Views{4, 96, "llmx_attention_tile_h_mid ", 48, "llmx_attention_tile_h ", 48}}) {
                    core.caps().compute_units = 1;
                    takes(tile(128, KVType::f16, KVType::f16, 2, 4, v.views, v.rows), wave == 32 ? v.on32 : v.on64);
                    require(fake.watched.size() == 1 && fake.watched[0].blocks == (wave == 32 ? v.blocks32 : v.blocks64), std::to_string(v.views) + " views of " + std::to_string(v.rows) + " rows launch " + std::to_string(wave == 32 ? v.blocks32 : v.blocks64) + " blocks" + at);
                }
                core.caps().compute_units = fake.units;
                // At the device's own 4 units the 12 blocks of 40 rows are within both limits, so either wave runs the build of 16 rows.
                const char* const exact = "llmx_attention_tile_h_few ";
                // The matrix tile needs the profile's switch and --numerics relaxed together, and holds 64 rows a block of 256 threads.
                b.relaxed_numerics(true);
                takes(tile(128, KVType::f16, KVType::f16, 2), exact);
                const std::string wide = tile(256, KVType::f16, KVType::f16, 2);
                require(wide.find("_mma") == std::string::npos, "a 256-wide prompt takes no matrix tile without the profile's switch" + at + ": " + wide);
                b.relaxed_numerics(false);
                core.profile().attention_matrix = true;
                b.relaxed_numerics(true);
                takes(tile(128, KVType::f16, KVType::f16, 2), "llmx_attention_tile_mma ");
                require(fake.watched.size() == 1 && fake.watched[0].blocks == 4 && fake.watched[0].threads == 256, "the matrix tile takes 40 rows of 4 heads in 4 blocks of 256 threads" + at);
                takes(tile(128, KVType::f32, KVType::f16, 2), "llmx_attention_tile ");
                // Heads 256 wide take the matrix tile of their own at any number of rows, the assembly's device included.
                for (const size_t rows : {size_t(32), size_t(40), size_t(96)}) {
                    takes(tile(256, KVType::f16, KVType::f16, 2, 4, 1, rows), "llmx_attention_tile256_mma ");
                    require(fake.watched.size() == 1 && fake.watched[0].blocks == (rows + 63) / 64 * 4 && fake.watched[0].threads == 256, "the 256-wide matrix tile takes " + std::to_string(rows) + " rows of 4 heads in blocks of 64 rows and 256 threads" + at);
                }
                takes(tile(256, KVType::f32, KVType::f16, 2), "llmx_attention_tile256 ");
                b.relaxed_numerics(false);
                takes(tile(128, KVType::f16, KVType::f16, 2), exact);
                takes(tile(256, KVType::f16, KVType::f16, 2), wide);
                takes(tile(256, KVType::f32, KVType::f32, 2), "llmx_attention_tile256 ");
                takes(tile(256, KVType::f16, KVType::f32, 2), "llmx_attention_tile256 ");
                takes(tile(256, KVType::f32, KVType::f16, 2), "llmx_attention_tile256 ");
                takes(tile(256, KVType::f16, KVType::f16, 0), "threw");
                takes(tile(256, KVType::f16, KVType::f16, 3), "threw");
                takes(tile(256, KVType::f16, KVType::f16, 8), "threw");
            }
            fake.no_tile = false;
            fake.wave = 32;
        }
    }
    {
        // The norm's, the clip's and the query mixes' faster builds are rows of the kernel plan: a launch records its row, and --kernels generic launches the generic kernel and no row (docs/src/backends-gpu.md, Kernel selection).
        auto core_p = make_core();
        GpuBackend<FakeApi>& core = *core_p;
        Backend& b = core;
        const size_t cu = size_t(fake.units), wide = 8192;
        BufferPtr x = b.alloc(64 * wide * sizeof(float), Memory::device), y = b.alloc(64 * wide * sizeof(float), Memory::device), w = b.alloc(wide * sizeof(float), Memory::device);
        const auto ran = [&](bool generic, const std::function<void()>& op) {
            b.generic_kernels(generic);
            b.wait(b.submit());
            (void)core.take_kernel_paths().launches;
            fake.watched.clear();
            fake.watching = true;
            std::string got;
            try {
                op();
                b.wait(b.submit());
            } catch (const std::exception& e) {
                got = std::string("threw ") + e.what() + " ";
            }
            fake.watching = false;
            for (const GroupLaunch& l : fake.watched) got += l.name + " ";
            for (const auto& [p, n] : core.take_kernel_paths().launches) got += "[" + p + "] ";
            return got;
        };
        const auto takes = [&](const std::string& what, const std::function<void()>& op, const std::string& row, const std::string& fast, const std::string& generic) {
            const std::string f = ran(false, op), g = ran(true, op);
            require(f.find("[" + row + " " + fast + "]") != std::string::npos, what + " takes " + fast + " under " + row + ": " + f);
            require(g.find(generic + " ") != std::string::npos && g.find(fast + " ") == std::string::npos && g.find('[') == std::string::npos, what + " under --kernels generic takes " + generic + " and no row: " + g);
        };
        const auto norm = [&](size_t rows, size_t n) { return [&b, &x, &y, &w, rows, n] { b.rms_norm_rows({y.get(), 0}, {x.get(), 0}, {w.get(), 0}, rows, n, n, 1e-6f); }; };
        // A product that read an int8 twin makes the norm write one, and four rows a compute unit take the 64-thread build.
        BufferPtr q8 = b.alloc(quant::row_bytes(quant::GGML_TYPE_Q8_0, 256, 64), Memory::device);
        b.matmul(WeightView{quant::GGML_TYPE_Q8_0, {q8.get(), 0}}, CSlice{x.get(), 0}, Slice{y.get(), 0}, 256, 64, 1, {}, Dtype::int8);
        takes("a norm of four rows a compute unit writing a twin", norm(4 * cu, 256), "norm_rows:0", "llmx_rms_norm_row64_twin8", "llmx_rms_norm_16_twin8");
        const auto clip = [&](size_t rows) { return [&b, &x, rows] { b.l2_clip({ClipRows{{x.get(), 0}, {}, {}, 24, 128, 24 * 128, 1.0f}}, rows); }; };
        takes("a clip of 128 rows of 24 heads of 128", clip(128), "clip_rows:0", "llmx_l2_clip_lanes", "llmx_l2_clip");
        const auto mix = [&](size_t rows) { return [&b, &x, &y, &w, rows] { b.query_mix({QueryMixRows{{y.get(), 0}, {x.get(), 0}, {w.get(), 0}, 3, 1}}, rows, 256, 3 * 256, 1e-6f); }; };
        takes("a query mix of 3 items over a row a compute unit", mix(cu), "query_mix_rows:0", "llmx_query_mix_rows3", "llmx_query_mix");
        takes("a query mix of 3 items over one row", mix(1), "query_mix_few:0", "llmx_query_mix4", "llmx_query_mix");
        // A normed mix of one held row is one launch, and --kernels generic runs the mix and then a norm a query.
        const auto normed = [&b, &x, &y, &w] {
            QueryMixRows m{{y.get(), 0}, {x.get(), 0}, {w.get(), 0}, 3, 3};
            for (size_t q = 0; q < 3; ++q) m.norm[q] = {w.get(), 0};
            m.norm_eps = 1e-5f;
            b.query_mix({m}, 1, 256, 3 * 256, 1e-6f);
        };
        takes("a normed query mix of 3 items by 3 queries over one row", normed, "query_norm:0", "llmx_query_mix_norm", "llmx_query_mix");
        // A grouped norm of one row into an F32 product is one launch, and --kernels generic runs the norm and then the product.
        BufferPtr fw = b.alloc(512 * 64 * sizeof(float), Memory::device), fy = b.alloc(64 * sizeof(float), Memory::device);
        const auto normed_product = [&b, &x, &y, &w, &fw, &fy] {
            b.group_rms_norm({y.get(), 0}, {x.get(), 0}, {w.get(), 0}, 1, 2, 256, 1e-6f, {}, {}, {WeightView{quant::GGML_TYPE_F32, {fw.get(), 0}}, {fy.get(), 0}, 64, Dtype::f16});
        };
        takes("a grouped norm of one row into an F32 product", normed_product, "normed_product:0", "llmx_matmul_normed_f32", "llmx_group_rms_norm");
        // A gate mix over a prompt run whose F32 forget and gain ask for the wide tile is one launch of both products and the mix, and --kernels generic runs the wide tile's products and then the mix.
        BufferPtr mix_rows = b.alloc(5 * 16 * 256 * sizeof(float), Memory::device), mix_w = b.alloc(2 * 256 * 64 * sizeof(float), Memory::device), mix_low = b.alloc(16 * 64 * sizeof(float), Memory::device);
        const auto tile_mix = [&b, &w, &mix_rows, &mix_w, &mix_low](bool normed) {
            return [&b, &w, &mix_rows, &mix_w, &mix_low, normed] {
                const size_t E = 256, R = 64, rows = 16, plane = rows * E;
                const RowRun run{rows, rows};
                GateMixItem it{{mix_rows.get(), 0}, {mix_rows.get(), plane}, {mix_rows.get(), 2 * plane}, {mix_rows.get(), 3 * plane}, {mix_rows.get(), 4 * plane}, normed ? CSlice{w.get(), 0} : CSlice{}};
                it.forget = Projection{{quant::GGML_TYPE_F32, {mix_w.get(), 0}}, {mix_rows.get(), 3 * plane}, E}, it.forget.in = {mix_low.get(), 0};
                it.gain = Projection{{quant::GGML_TYPE_F32, {mix_w.get(), E * R}}, {mix_rows.get(), 4 * plane}, E}, it.gain.in = {mix_low.get(), 0};
                it.forget.weight.wide = it.gain.weight.wide = true;
                it.rank = R, it.dtype = Dtype::f16;
                b.tanh_gate_mix({it}, rows, E, E, E, E, {&run, 1}, 1e-6f);
            };
        };
        takes("a gate mix of 16 prompt rows of 256 whose F32 products ask for the wide tile", tile_mix(false), "tile_mix:0", "llmx_f32_tile_mix", "llmx_f32_tile");
        takes("a normed gate mix of 16 prompt rows of 256 whose F32 products ask for the wide tile", tile_mix(true), "tile_mix:0", "llmx_f32_tile_mix", "llmx_f32_tile");
        // The norms and rotary positions of q and k with the KV write are one launch, and --kernels generic runs the norm-ropes and then the write.
        const uint32_t rope_pos[2] = {3, 4};
        const int32_t rope_block[1] = {0};
        std::unique_ptr<KVStorage> rope_kv = b.kv_alloc(1, 2, 128, kBlockTokens, KVType::f16, KVType::f16, {}, {}, {}), rope_kv1 = b.kv_alloc(1, 1, 256, kBlockTokens, KVType::f16, KVType::f16, {}, {}, {});
        const KVView rope_view{rope_kv.get(), rope_block, 1, 0, 2}, rope_view1{rope_kv1.get(), rope_block, 1, 0, 2};
        const auto rope = [&] {
            const Backend::RopeArgs r{{w.get(), 0}, {w.get(), 4096}, 64, rope_pos, 1e-6f};
            b.norm_rope_kv({x.get(), 0}, 512, 4, {w.get(), 0}, {y.get(), 0}, {y.get(), 4096}, 256, 2, {w.get(), 0}, r, 2, 0, &rope_view, 1);
        };
        takes("a norm-rope of 2 rows of q and k heads of 128 with the KV write", rope, "rope_kv:0", "llmx_norm_rope_kv", "llmx_norm_rope");
        const auto rope_aux = [&] {
            const Backend::NormRopeKvAux a{{y.get(), 0}, {x.get(), 0}, 2048, 512, 4, 256, {w.get(), 0}, {y.get(), 8192}, {y.get(), 16384}, 1, {w.get(), 0},
                                           {y.get(), 24576}, 2, 128, {w.get(), 0}, {}, 64, 1e-6f, {w.get(), 0}, {w.get(), 4096}, rope_pos, RopeStreams{}};
            b.norm_rope_kv_aux(a, 2, 0, &rope_view1, 1);
        };
        takes("a partial norm-rope of 2 strided rows of q heads of 256 with k, the KV write and 2 indexer heads of 128", rope_aux, "rope_kv_aux:0", "llmx_norm_rope_kv_aux", "llmx_norm_rope");
        // A delta rule of one view of 4 rows takes the short build, and a fused step of one view of 2 rows at one V head of 128, whose whole head gives too few blocks, the V split.
        const StateShape sh{1, 1, 128, 128};
        const size_t E = 256, C = sh.channels(), V = sh.v_heads * sh.v_dim;
        auto st = b.state_alloc(1, 2, sh);
        BufferPtr wqkv = b.alloc(quant::row_bytes(quant::GGML_TYPE_Q8_0, E, C), Memory::device), wgate = b.alloc(quant::row_bytes(quant::GGML_TYPE_Q8_0, E, V), Memory::device);
        const auto rule = [&](size_t nq) {
            return [&, nq] {
                const StateView view{st.get(), 0, 0, 5, nq};
                b.gated_delta_rule({y.get(), 0}, {x.get(), 0}, {w.get(), 0}, {w.get(), 64}, {w.get(), 128}, {w.get(), 192}, 0, &view, 1);
            };
        };
        takes("a delta rule of one view of 4 rows", rule(4), "delta_rule:0", "llmx_gated_delta_rule_short", "llmx_gated_delta_rule");
        const auto step = [&](size_t nq) {
            return [&, nq] {
                const DeltaStep d{Projection{{quant::GGML_TYPE_Q8_0, {wqkv.get(), 0}}, {y.get(), 0}, C}, Projection{{quant::GGML_TYPE_Q8_0, {wgate.get(), 0}}, {y.get(), 8 * C}, V},
                                  Projection{{quant::GGML_TYPE_F32, {w.get(), 0}}, {y.get(), 8 * (C + V)}, 1}, Projection{{quant::GGML_TYPE_F32, {w.get(), E}}, {y.get(), 8 * (C + V) + 8}, 1},
                                  {w.get(), 2 * E}, {w.get(), 4 * E}, {w.get(), 4 * E + 1}, {w.get(), 4 * E + 2}, {y.get(), 16 * (C + V)}, {y.get(), 24 * (C + V)}, 1e-6f, NormGate::silu};
                const StateView view{st.get(), 0, 1, 3, nq};
                const RowRun run{nq, 3 + nq};
                b.delta_step(d, {x.get(), 0}, E, nq, 0, &view, 1, RowRuns{&run, 1}, Dtype::int8);
            };
        };
        takes("a delta step of one view of 2 rows at one V head of 128", step(2), "delta_step:1", "llmx_delta_step_split", "llmx_delta_step");
        // A step that names no matrix and does not say its products ran is refused by the core and by the base, before any launch.
        for (const bool base : {false, true}) {
            const DeltaStep d{Projection{{}, {y.get(), 0}, C}, Projection{{}, {y.get(), 8 * C}, V}, Projection{{}, {y.get(), 8 * (C + V)}, 1}, Projection{{}, {y.get(), 8 * (C + V) + 8}, 1},
                              {w.get(), 2 * E}, {w.get(), 4 * E}, {w.get(), 4 * E + 1}, {w.get(), 4 * E + 2}, {y.get(), 16 * (C + V)}, {y.get(), 24 * (C + V)}, 1e-6f, NormGate::silu};
            const StateView view{st.get(), 0, 1, 3, 1};
            const RowRun run{1, 4};
            std::string said;
            try {
                if (base) b.Backend::delta_step(d, {x.get(), 0}, E, 1, 0, &view, 1, RowRuns{&run, 1}, Dtype::int8);
                else b.delta_step(d, {x.get(), 0}, E, 1, 0, &view, 1, RowRuns{&run, 1}, Dtype::int8);
            } catch (const std::runtime_error& e) { said = e.what(); }
            require(said == "backend: a delta step without a product's matrix", "a delta step without its matrices is refused: " + said);
        }
        // A Q4_K routed down at f16, which no walk build takes, joins its 2 entries' parts to the row four outputs a thread.
        BufferPtr q4 = b.alloc(2 * quant::row_bytes(quant::GGML_TYPE_Q4_K, 256, 64), Memory::device), ids = b.alloc(64, Memory::device);
        const auto combine = [&] {
            const RowRun run{1, 1};
            b.matmul_experts_add({quant::GGML_TYPE_Q4_K, {q4.get(), 0}}, {x.get(), 0}, {y.get(), 0}, 256, 64, 1, {{ids.get(), 0}, {w.get(), 0}, 2, 2}, {&run, 1}, Dtype::f16, nullptr);
        };
        takes("a combine of 2 entries of 64 outputs", combine, "moe_combine:0", "llmx_moe_combine4", "llmx_moe_combine");
        // A ring convolution of a view of 128 rows runs in parts, and one of one row of 4 items of 256 channels runs the query mix after it in its launch; --kernels generic runs llmx_conv_ring and then the mix.
        auto ring = b.state_alloc(1, 1, StateShape{}, {3 + 5 * 1024});
        const auto conv = [&](size_t rows, size_t C, bool mixed) {
            return [&, rows, C, mixed] {
                DepthwiseConv a;
                a.w = {w.get(), 0}, a.channels = C, a.taps = 4, a.residual_from = ConvResidual::input, a.divisor = 2.0f;
                a.history = ConvHistory::ring, a.ring_offset = 3, a.ring_rows = 5;
                const StateView view{ring.get(), 0, 0, 2, rows};
                if (mixed) b.depthwise_conv({{{y.get(), 0}, {x.get(), 0}, a}}, 0, &view, 1, RowMix{QueryMixRows{{y.get(), 8 * C}, {y.get(), 0}, {w.get(), 4 * C}, 4, 2}, C / 4, C, 1e-6f});
                else b.depthwise_conv({y.get(), 0}, {x.get(), 0}, a, 0, &view, 1);
            };
        };
        takes("a ring convolution of a view of 128 rows of 256 channels", conv(128, 256, false), "conv_ring:2", "llmx_conv_ring_parts", "llmx_conv_ring");
        takes("a ring convolution of one row of 1024 channels and the mix of 4 items after it", conv(1, 1024, true), "conv_ring:1", "llmx_conv_ring_mix4", "llmx_query_mix");
        // BF16 decode columns at bf16 are rows of bf16_columns, by input rows and 16-output blocks a compute unit, and --kernels generic launches the BF16 tile a projection (docs/CUDA.md, BF16 decode columns).
        BufferPtr bw = b.alloc(quant::row_bytes(quant::GGML_TYPE_BF16, 256, 64 * cu), Memory::device);
        const auto cols = [&](size_t rows, size_t nout, size_t parts) {
            return [&b, &bw, &x, &y, rows, nout, parts] {
                const WeightView wt{quant::GGML_TYPE_BF16, {bw.get(), 0}};
                const RowRun runs[1] = {{rows, 1}};
                const Projection p0{wt, {y.get(), 0}, nout}, p1{wt, {y.get(), rows * nout}, nout}, p2{wt, {y.get(), 2 * rows * nout}, nout};
                if (parts == 1) b.matmul(wt, {x.get(), 0}, {y.get(), 0}, 256, nout, rows, {runs, 1}, Dtype::bf16);
                else if (parts == 2) b.matmul_group({p0, p1}, {x.get(), 0}, 256, rows, {runs, 1}, Dtype::bf16);
                else b.matmul_group({p0, p1, p2}, {x.get(), 0}, 256, rows, {runs, 1}, Dtype::bf16);
            };
        };
        takes("a BF16 decode row of 4 blocks a compute unit", cols(1, 64 * cu, 1), "bf16_columns:0", "llmx_bf16_cols1_half", "llmx_bf16_tile_bf16");
        takes("a BF16 decode row of a block a compute unit", cols(1, 16 * cu, 1), "bf16_columns:1", "llmx_bf16_cols1", "llmx_bf16_tile_bf16");
        takes("a group of 3 BF16 decode rows of a block a compute unit each", cols(1, 16 * cu, 3), "bf16_columns:1", "llmx_bf16_cols1", "llmx_bf16_tile_bf16");
        takes("16 BF16 decode rows of one block", cols(16, 16, 1), "bf16_columns:2", "llmx_bf16_cols2_wide", "llmx_bf16_tile_bf16");
        takes("a group of 2 projections of 16 BF16 decode rows of one block each", cols(16, 16, 2), "bf16_columns:2", "llmx_bf16_cols2_wide", "llmx_bf16_tile_bf16");
        takes("32 BF16 decode rows of one block", cols(32, 16, 1), "bf16_columns:3", "llmx_bf16_cols4_wide", "llmx_bf16_tile_bf16");
        takes("16 BF16 decode rows of 2 blocks a compute unit", cols(16, 32 * cu, 1), "bf16_columns:4", "llmx_bf16_cols2", "llmx_bf16_tile_bf16");
        takes("32 BF16 decode rows of 2 blocks a compute unit", cols(32, 32 * cu, 1), "bf16_columns:5", "llmx_bf16_cols4", "llmx_bf16_tile_bf16");
    }
    {
        // A sum in place whose row a ring convolution reads next runs, on a collective joined for ring convolutions, in that convolution's launch under conv_ring:0 from the first round on, alone or with the mix after it.
        // --kernels generic, or a collective joined for none, never holds the sum, so llmx_group_sum runs and then llmx_conv_ring with no row, or, joined for none, the mix in its launch under conv_ring:1.
        const size_t C = 1024;
        for (const bool mixed : {false, true})
            for (const int arm : {0, 1, 2, 3}) {
                const bool generic = arm == 1, told = arm != 2, timing = arm == 3;
                FakeGroup g(2, timing);
                GpuCollective<FakeApi> c(g.members, 1, C, {GroupTransport::peer_writes}, false, std::nullopt, false, told);
                std::vector<std::unique_ptr<StateStorage>> st;
                std::vector<BufferPtr> taps, out;
                for (Backend* m : std::vector<Backend*>(g.members.begin(), g.members.end())) {
                    m->generic_kernels(generic);
                    st.push_back(m->state_alloc(1, 1, StateShape{}, {3 + 5 * C}));
                    taps.push_back(m->alloc(8 * C * sizeof(float), Memory::device));
                    out.push_back(m->alloc(4 * C * sizeof(float), Memory::device));
                }
                for (GpuBackend<FakeApi>* m : g.members) (void)m->take_kernel_paths();
                const auto round = [&] {
                    fake.watched.clear();
                    fake.watching = true;
                    c.sum_in_place(1, C);
                    for (size_t m = 0; m < 2; ++m) {
                        DepthwiseConv a;
                        a.w = {taps[m].get(), 0}, a.channels = C, a.taps = 4, a.residual_from = ConvResidual::input, a.divisor = 2.0f;
                        a.history = ConvHistory::ring, a.ring_offset = 3, a.ring_rows = 5;
                        const StateView view{st[m].get(), 0, 0, 2, 1};
                        const ConvRows item{{out[m].get(), 0}, CSlice(c.partial(m)), a};
                        Backend& b = *g.members[m];
                        if (mixed) b.depthwise_conv({item}, 0, &view, 1, RowMix{QueryMixRows{{out[m].get(), 2 * C}, {out[m].get(), 0}, {taps[m].get(), 4 * C}, 4, 2}, C / 4, C, 1e-6f});
                        else b.depthwise_conv({item}, 0, &view, 1);
                    }
                    for (GpuBackend<FakeApi>* m : g.members) (void)m->submit();
                    fake.watching = false;
                    std::string got;
                    for (const GroupLaunch& l : fake.watched) got += l.name + " ";
                    for (GpuBackend<FakeApi>* m : g.members)
                        for (const auto& [p, n] : m->take_kernel_paths().launches) got += "[" + p + " " + std::to_string(n) + "] ";
                    return got;
                };
                const std::string first = round(), got = round();
                const std::string fast = mixed ? "llmx_conv_ring_mix4" : "llmx_conv_ring_sum", row = mixed ? "conv_ring:1" : "conv_ring:0", what = mixed ? "a whole sum, a ring convolution and its mix" : "a whole sum and a ring convolution";
                require(first == got, what + " of two members take one path in the first round and the next: " + first + "| " + got);
                size_t records = 0;
                for (size_t at = got.find("[" + row + " " + fast + " 1]"); at != std::string::npos; at = got.find("[" + row + " " + fast + " 1]", at + 1)) ++records;
                if (told && !generic) require(records == 2 && got.find("llmx_group_sum ") == std::string::npos && got.find("llmx_conv_ring ") == std::string::npos, what + " of two members, joined for ring convolutions, take " + fast + " under " + row + " on each: " + got);
                else if (mixed && !generic) require(records == 2 && got.find("llmx_group_sum ") != std::string::npos && got.find("llmx_conv_ring ") == std::string::npos, what + " of two members joined for no ring convolution take llmx_group_sum and then " + fast + " under " + row + " on each: " + got);
                else require(got.find("llmx_group_sum ") != std::string::npos && got.find("llmx_conv_ring ") != std::string::npos && got.find(fast + " ") == std::string::npos && got.find('[') == std::string::npos,
                             what + " of two members " + (generic ? "under --kernels generic" : "joined for no ring convolution") + " take llmx_group_sum and llmx_conv_ring and no row: " + got);
                if (timing) sum_kept_whole(what, fast, 2, [&] { (void)round(); });
            }
    }
    {
        // A striped sum with the next entry norm over a fake collective of two members is one launch a member under group_sum:0, llmx_group_sum_norm8 for an 8-bit twin and llmx_group_sum_norm16 for a 16-bit one.
        // --kernels generic refuses it, so the caller's chain runs, and no member launches either build.
        const size_t rows = 32, width = 4096;
        for (const Dtype dt : {Dtype::f16, Dtype::int8})
            for (const int arm : {0, 1, 2}) {
                const bool generic = arm == 1, timing = arm == 2;
                FakeGroup g(2, timing);
                GpuCollective<FakeApi> c(g.members, rows, width, {GroupTransport::peer_writes});
                std::vector<BufferPtr> held;
                std::vector<Slice> x;
                EntryNorm e;
                const RowRun run[1] = {{rows, rows}};
                e.eps = 1e-6f, e.runs = {run, 1}, e.dtype = dt;
                for (GpuBackend<FakeApi>* m : g.members) {
                    m->profile().striped_norm_from[0] = 1;
                    static_cast<Backend*>(m)->generic_kernels(generic);
                    for (const size_t floats : {rows * width, width, rows * width}) held.push_back(m->alloc(floats * sizeof(float), Memory::device));
                    x.push_back({held[held.size() - 3].get(), 0});
                    e.w.push_back({held[held.size() - 2].get(), 0});
                    e.dst.push_back({held.back().get(), 0});
                }
                held.push_back(g.members[0]->alloc(quant::row_bytes(quant::GGML_TYPE_Q8_0, width, 40), Memory::device));
                e.readers = {{quant::GGML_TYPE_Q8_0, {held.back().get(), 0}}};
                for (GpuBackend<FakeApi>* m : g.members) (void)m->take_kernel_paths();
                fake.watched.clear();
                fake.watching = true;
                bool taken = false;
                const auto make = [&] {
                    taken = c.sum_norm(x, rows, width, e);
                    for (GpuBackend<FakeApi>* m : g.members) (void)m->submit();
                };
                make();
                fake.watching = false;
                std::string got;
                for (const GroupLaunch& l : fake.watched) got += l.name + " ";
                size_t records = 0;
                const std::string fast = dt == Dtype::int8 ? "llmx_group_sum_norm8" : "llmx_group_sum_norm16", what = std::string(dt == Dtype::int8 ? "an 8-bit" : "a 16-bit") + " striped sum with its norm of two members";
                for (GpuBackend<FakeApi>* m : g.members) {
                    const KernelPaths record = m->take_kernel_paths();
                    for (const auto& [p, n] : record.launches) got += "[" + p + " " + std::to_string(n) + "] ";
                    records += record.took.count("group_sum:0") && record.took.at("group_sum:0") == 1 && record.launches.count("group_sum:0 " + fast) && record.launches.at("group_sum:0 " + fast) == 1;
                    static_cast<Backend*>(m)->generic_kernels(false);
                }
                if (!generic) require(taken && records == 2, what + " takes " + fast + " under group_sum:0 on each: " + got);
                else require(!taken && got.find("llmx_group_sum_norm") == std::string::npos && got.find('[') == std::string::npos, what + " under --kernels generic is refused, with no row and no launch of either build: " + got);
                if (timing) sum_kept_whole(what, fast, 2, make);
            }
    }
    {
        // The hyper-connection mix's generic builds and the Q4_K join are rows of the kernel plan on a 64-lane wave at int8: a launch records its row, and --kernels generic runs the chain they replace and no row.
        // On a width of whole 1280-wide groups the entry rule mixes: its fusions are rows and --kernels generic runs llmx_hc_entry_row, the rule's one-row build, a row at a time.
        fake.wave = 64, fake.units = 64;
        auto core_p = make_core();
        fake.wave = 32, fake.units = 4;
        GpuBackend<FakeApi>& core = *core_p;
        Backend& b = core;
        const size_t streams = 4, wide = 1280, low = 256, cols = 4;
        const auto buf = [&](size_t bytes) { return b.alloc(bytes, Memory::device); };
        BufferPtr x = buf(cols * streams * wide * 4), out = buf(cols * wide * 4), norm = buf(streams * wide * 4), normed = buf(cols * streams * wide * 4), lowb = buf(cols * low * 4);
        BufferPtr gates = buf(cols * streams * wide * 4), blk = buf(wide * 4);
        const auto ran = [&](bool generic, uint32_t type, size_t rows, bool join, size_t dim = 512) {
            const size_t width = streams * dim;
            BufferPtr down = buf(quant::row_bytes(type, width, low)), up = buf(quant::row_bytes(type, low, width));
            const Backend::HyperMix m{{norm.get(), 0}, {type, {down.get(), 0}}, {type, {up.get(), 0}}, {}, {normed.get(), 0}, {lowb.get(), 0}, {gates.get(), 0}, {}};
            const RowRun run{rows, 1};
            b.generic_kernels(generic);
            b.wait(b.submit());
            (void)core.take_kernel_paths().launches;
            fake.watched.clear();
            fake.watching = true;
            if (join) b.inject_streams({x.get(), 0}, {blk.get(), 0}, {gates.get(), 0}, 1, streams, dim);
            b.hyper_mix({out.get(), 0}, {x.get(), 0}, m, rows, streams, dim, low, 1e-6f, {&run, 1}, Dtype::int8);
            b.wait(b.submit());
            fake.watching = false;
            std::string got;
            for (const GroupLaunch& l : fake.watched) got += l.name + " ";
            for (const auto& [p, n] : core.take_kernel_paths().launches) got += "[" + p + "] ";
            return got;
        };
        const auto takes = [&](const std::string& what, uint32_t type, size_t rows, const std::string& row, const std::string& fast, bool join = false) {
            const std::string f = ran(false, type, rows, join), g = ran(true, type, rows, join);
            require(f.find("[" + row + " " + fast + "]") != std::string::npos, what + " takes " + fast + " under " + row + ": " + f);
            require(!g.empty() && g.find("llmx_hc_") == std::string::npos && g.find('[') == std::string::npos, what + " under --kernels generic runs the chain and no row: " + g);
        };
        takes("a Q8_0 mix of one row without inject gates", quant::GGML_TYPE_Q8_0, 1, "hyper_mix:3", "llmx_hc_mix");
        takes("a Q8_0 mix of 4 rows without inject gates", quant::GGML_TYPE_Q8_0, cols, "hyper_mix:4", "llmx_hc_mix8");
        takes("a Q4_K mix of one row", quant::GGML_TYPE_Q4_K, 1, "hyper_mix:5", "llmx_hc_mix_q4_k");
        takes("a Q4_K mix of 4 rows", quant::GGML_TYPE_Q4_K, cols, "hyper_mix:6", "llmx_hc_mix8_q4_k");
        // A generated row's inject held as the pending join, then a Q4_K mix of one row at a dim the mix before it set, is one join launch.
        takes("a held inject and a Q4_K mix of one row", quant::GGML_TYPE_Q4_K, 1, "hyper_join:1", "llmx_hc_join_q4_k", true);
        // The entry's twins: a held inject issued alone and then the one-row build, and the one-row build a row at a time.
        const auto entry = [&](const std::string& what, size_t rows, bool join, const std::string& row, const std::string& fast, const std::string& twin) {
            const std::string f = ran(false, quant::GGML_TYPE_Q8_0, rows, join, wide), g = ran(true, quant::GGML_TYPE_Q8_0, rows, join, wide);
            require(f.find("[" + row + " " + fast + "]") != std::string::npos, what + " takes " + fast + " under " + row + ": " + f);
            require(g.rfind(twin, 0) == 0 && g.size() == twin.size(), what + " under --kernels generic runs " + twin + "and no row: " + g);
        };
        entry("a held inject and a Q8_0 entry mix of one row", 1, true, "hyper_entry:0", "llmx_hc_entry", "llmx_inject_streams llmx_hc_entry_row ");
        entry("a Q8_0 entry mix of 4 rows", cols, false, "hyper_entry:1", "llmx_hc_entry_rows", "llmx_hc_entry_row llmx_hc_entry_row llmx_hc_entry_row llmx_hc_entry_row ");
        const std::string alone = ran(false, quant::GGML_TYPE_Q8_0, 1, false, wide);
        require(alone == "llmx_hc_entry_row " && ran(true, quant::GGML_TYPE_Q8_0, 1, false, wide) == alone, "a Q8_0 entry mix of one row runs llmx_hc_entry_row with no row in both modes: " + alone);
    }
    {
        // A held inject and the mix after it: the first call of a backend takes the path of every later one, a pair's sum is held only for a mix that takes it, and a mix of fewer rows or of another shape than the inject issues it whole.
        const size_t streams = 4, low = 256;
        struct Mixer {
            Backend& b;
            size_t dim, streams, low;
            BufferPtr x, blk, gate, out, norm, normed, lowb, gates, injg, inj;
            Mixer(Backend& b, size_t dim, size_t streams, size_t low, size_t rows) : b(b), dim(dim), streams(streams), low(low) {
                const auto buf = [&](size_t floats) { return b.alloc(floats * sizeof(float), Memory::device); };
                x = buf(rows * streams * dim), blk = buf(rows * dim), gate = buf(rows * streams), out = buf(rows * dim), norm = buf(streams * dim), normed = buf(rows * streams * dim);
                lowb = buf(rows * low), gates = buf(rows * streams * dim), injg = buf(rows * streams), inj = buf(streams * streams * dim);
            }
            // Injects `block`, `rows` rows, and mixes the same rows under `runs` with weights of `type`, made by `weights` before the round.
            using Weights = std::pair<BufferPtr, BufferPtr>;
            Weights weights(uint32_t type) const { return {b.alloc(quant::row_bytes(type, streams * dim, low), Memory::device), b.alloc(quant::row_bytes(type, low, streams * dim), Memory::device)}; }
            void round(uint32_t type, const Weights& w, CSlice block, size_t rows, const std::vector<RowRun>& runs) const {
                b.inject_streams({x.get(), 0}, block, {gate.get(), 0}, rows, streams, dim);
                mix(type, w, rows, runs);
            }
            void mix(uint32_t type, const Weights& w, size_t rows, const std::vector<RowRun>& runs) const {
                const Backend::HyperMix m{{norm.get(), 0}, {type, {w.first.get(), 0}}, {type, {w.second.get(), 0}}, {quant::GGML_TYPE_F32, {inj.get(), 0}}, {normed.get(), 0}, {lowb.get(), 0}, {gates.get(), 0}, {injg.get(), 0}};
                b.hyper_mix({out.get(), 0}, {x.get(), 0}, m, rows, streams, dim, low, 1e-6f, {runs.data(), runs.size()}, Dtype::int8);
            }
        };
        const auto launched = [&](const std::vector<GpuBackend<FakeApi>*>& on, auto&& round) {
            // Issued, not watched: a chain of kMinRun kernels seen before launches as a run, which a watch does not see.
            const size_t from = fake.issued.size();
            round();
            for (GpuBackend<FakeApi>* m : on) (void)m->submit();
            std::string got;
            for (size_t i = from; i < fake.issued.size(); ++i) got += fake.issued[i].substr(0, fake.issued[i].find('|')) + " ";
            return got;
        };
        const auto has = [](const std::string& got, const std::string& name) { return (" " + got).find(" " + name + " ") != std::string::npos; };
        fake.wave = 64, fake.units = 64;
        for (const auto& [type, rows, fast] : {std::tuple<uint32_t, size_t, const char*>{quant::GGML_TYPE_Q8_0, 1, "llmx_hc_join_q8"}, {quant::GGML_TYPE_Q8_0, 4, "llmx_hc_mix_q8c"}, {quant::GGML_TYPE_Q4_K, 1, "llmx_hc_join_q4_k"}}) {
            auto core = make_core();
            const Mixer x(*core, 2048, streams, low, rows);
            const Mixer::Weights w = x.weights(type);
            const auto round = [&] { return launched({core.get()}, [&] { x.round(type, w, {x.blk.get(), 0}, rows, {{rows, 1}}); }); };
            const std::string first = round(), next = round(), what = std::to_string(rows) + " generated rows' inject and mix of 4 x 2048";
            require(first == next && first == std::string(fast) + " ", what + " are one " + fast + " from a backend's first call on: " + first + "| " + next);
        }
        {
            // One generated row before three prompt rows on a width of whole 1280-wide groups, whose Q8_0 mix goes by class: its first call is one row of the four the inject holds.
            auto core = make_core();
            const Mixer x(*core, 1280, streams, low, 4);
            const Mixer::Weights k = x.weights(quant::GGML_TYPE_Q4_K), q = x.weights(quant::GGML_TYPE_Q8_0);
            x.round(quant::GGML_TYPE_Q4_K, k, {x.blk.get(), 0}, 1, {{1, 1}});
            (void)core->submit();
            const std::string got = launched({core.get()}, [&] { x.round(quant::GGML_TYPE_Q8_0, q, {x.blk.get(), 0}, 4, {{1, 1}, {4, 3}}); });
            require(got.rfind("llmx_inject_streams", 0) == 0 && !has(got, "llmx_hc_entry"), "a mix of one row of the 4 an inject holds runs after the whole inject: " + got);
        }
        for (const size_t dim : {size_t(2560), size_t(1280)}) {
            // The row as eight streams of half the width: the mix reads the same floats, but the inject's block and gate are of another shape.
            auto core = make_core();
            const Mixer x(*core, dim, streams, low, 1);
            const Mixer::Weights q = x.weights(quant::GGML_TYPE_Q8_0);
            const std::string got = launched({core.get()}, [&] {
                core->inject_streams({x.x.get(), 0}, {x.blk.get(), 0}, {x.gates.get(), 0}, 1, 2 * streams, dim / 2);
                x.mix(quant::GGML_TYPE_Q8_0, q, 1, {{1, 1}});
            });
            require(got.rfind("llmx_inject_streams", 0) == 0 && !has(got, "llmx_hc_entry"), "a mix of 4 x " + std::to_string(dim) + " runs after a held inject of 8 streams of half the width: " + got);
        }
        for (const auto& [type, dim, fast] : {std::tuple<uint32_t, size_t, const char*>{quant::GGML_TYPE_Q8_0, 1280, "llmx_hc_entry"}, {quant::GGML_TYPE_Q4_K, 2048, "llmx_hc_join_q4_k"}, {quant::GGML_TYPE_Q6_K, 1280, nullptr}}) {
            FakeGroup g(2);
            GpuCollective<FakeApi> c(g.members, 1, dim, {GroupTransport::peer_writes});
            std::vector<Mixer> x;
            std::vector<std::array<Mixer::Weights, 2>> w;
            for (GpuBackend<FakeApi>* m : g.members) {
                x.emplace_back(*m, dim, streams, low, 1);
                w.push_back({x.back().weights(type), x.back().weights(quant::GGML_TYPE_Q8_0)});
            }
            // A layer whose mix is of type `t`, its sum in place first.
            const auto layer = [&](uint32_t t, size_t set, bool told = true) {
                return launched(g.members, [&] {
                    const MixShape next{t, t, quant::GGML_TYPE_F32, streams, dim, low, 1e-6f, Dtype::int8};
                    c.sum_in_place(1, dim, told ? &next : nullptr);
                    for (size_t m = 0; m < 2; ++m) x[m].round(t, w[m][set], CSlice(c.partial(m)), 1, {{1, 1}});
                });
            };
            const std::string first = layer(type, 0);
            // The other layer's mix takes its sum on a width of whole 1280-wide groups, whatever this one's does.
            if (dim == 1280) (void)layer(quant::GGML_TYPE_Q8_0, 1);
            const std::string next = layer(type, 0), what = "a pair's sum before a mix of type " + std::to_string(type) + " of 4 x " + std::to_string(dim);
            if (fast) require(first == next, what + " takes one path in the first round and the next: " + first + "| " + next);
            if (fast) require(has(next, fast) && has(next, "llmx_group_push") && !has(next, "llmx_group_sum") && !has(next, "llmx_group_take") && !has(next, "llmx_inject_streams"), what + " runs in " + fast + ": " + next);
            else require(has(next, "llmx_group_sum") && !has(next, "llmx_group_push") && !has(next, "llmx_group_take"), what + ", which takes no sum, is one llmx_group_sum: " + next);
            // A sum no mix is named for is whole, and so is one under --kernels generic, whose mix never takes it.
            const std::string untold = layer(type, 0, false);
            for (Backend* m : std::vector<Backend*>(g.members.begin(), g.members.end())) m->generic_kernels(true);
            const std::string generic = layer(type, 0);
            for (const std::string& got : {untold, generic}) require(has(got, "llmx_group_sum") && !has(got, "llmx_group_push") && !has(got, "llmx_group_take"), what + " not told of it or under --kernels generic is one llmx_group_sum: " + got);
        }
        {
            // A refused launch that takes a held sum after its push went out: the peer has its rows, nobody waited, and the line says so.
            constexpr size_t dim = 1280;
            FakeGroup g(2);
            GpuCollective<FakeApi> c(g.members, 1, dim, {GroupTransport::peer_writes});
            std::vector<Mixer> x;
            for (GpuBackend<FakeApi>* m : g.members) x.emplace_back(*m, dim, streams, low, 1);
            const Mixer::Weights w[2] = {x[0].weights(quant::GGML_TYPE_Q8_0), x[1].weights(quant::GGML_TYPE_Q8_0)};
            const MixShape next{quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_F32, streams, dim, low, 1e-6f, Dtype::int8};
            Noted noted;
            const size_t from = fake.issued.size();
            bool threw[2] = {false, false};
            c.sum_in_place(1, dim, &next);
            for (size_t m = 0; m < 2; ++m) {
                fake.refuse_kernel = m ? nullptr : "llmx_hc_entry";
                try {
                    x[m].round(quant::GGML_TYPE_Q8_0, w[m], CSlice(c.partial(m)), 1, {{1, 1}});
                    (void)g.members[m]->submit();
                } catch (const std::exception&) {
                    threw[m] = true;
                }
            }
            fake.refuse_kernel = nullptr;
            c.wait(0);
            size_t pushes = 0;
            for (size_t i = from; i < fake.issued.size(); ++i) pushes += fake.issued[i].rfind("llmx_group_push", 0) == 0;
            require(threw[0] && !threw[1] && pushes == 2, "a refused llmx_hc_entry throws on its member alone, after both members' pushes: " + std::to_string(pushes) + " pushes");
            require(c.gave_up() && !c.fast(), "a sum whose take was refused is told by its collective, whose later sums are conservative");
            require(noted.has("a launch on " + g.members[0]->ordinal() + " that takes a tensor group's sum failed") && !noted.has("gave up waiting"),
                    "a refused take is told as a failed launch, not as a wait that ran out: " + noted.all());
        }
        fake.wave = 32, fake.units = 4;
    }
    {
        // Where a device's modules hold the matrix unit's Q8_0 16-bit tile and the byte-plane tiles, the launch is the kernel of the row the plan took, prompt_tile:8.
        auto core_p = make_core();
        GpuBackend<FakeApi>& core = *core_p;
        Backend& b = core;
        const size_t n = 1024, rows = 64;
        BufferPtr w = b.alloc(quant::row_bytes(quant::GGML_TYPE_Q8_0, n, n), Memory::device), x = b.alloc(rows * n * 4, Memory::device), y = b.alloc(rows * n * 4, Memory::device);
        const RowRun run{rows, rows};
        (void)core.take_kernel_paths();
        b.matmul({quant::GGML_TYPE_Q8_0, {w.get(), 0}}, {x.get(), 0}, {y.get(), 0}, n, n, rows, {&run, 1}, Dtype::f16);
        b.wait(b.submit());
        std::string got;
        for (const auto& [p, k] : core.take_kernel_paths().launches) got += "[" + p + "] ";
        require(got.find("[prompt_tile:8 llmx_q8_0_tile16_mat]") != std::string::npos, "a Q8_0 16-bit prompt tile launches the kernel of the row that took it: " + got);
    }
    // Prompts of 32 rows join into one split tile call; where the device refuses the larger buffer for its parts the call runs in turns through the one it has, with the whole call's kernel (issue 3701).
    // The K-quants' square build, which CUDA's modules alone have, takes 128 rows a workgroup, so its turns are multiples of 128.
    for (const uint32_t type : {quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_F32, quant::GGML_TYPE_Q4_K}) {
        const bool wide = type == quant::GGML_TYPE_F32, square = type == quant::GGML_TYPE_Q4_K;
        fake.wave = square ? 32 : 64, fake.units = 64;
        const std::string name = wide ? "F32 on the wide tile: " : square ? "Q4_K on the 128-row build: " : "Q8_0 at int8: ";
        const size_t nin = 4096, nout = square ? 8192 : 2048, rows = 800, least = square ? 128 : 64;
        std::vector<RowRun> prompts;
        for (size_t end = 32; end <= rows; end += 32) prompts.push_back({end, 32});
        struct Bench {
            std::unique_ptr<GpuBackend<FakeApi>> core;
            BufferPtr w, x, y;
            Backend& b() { return *core; }
        };
        const auto bench = [&] {
            if (square) FakeApi::lacks = [](const std::string& n) { return n.find("_tile16_mat") != std::string::npos; };
            Bench s{make_core(), nullptr, nullptr, nullptr};
            FakeApi::lacks = nullptr;
            Backend& b = *s.core;
            s.w = b.alloc(quant::row_bytes(type, nin, nout), Memory::device), s.x = b.alloc(rows * nin * 4, Memory::device), s.y = b.alloc(rows * nout * 4, Memory::device);
            return s;
        };
        size_t reduces = 0;
        const auto run = [&](Bench& s, size_t n) {
            Backend& b = *s.core;
            (void)s.core->take_launches();
            backend::WeightView w{type, {s.w.get(), 0}};
            w.wide = wide;
            b.matmul(w, {s.x.get(), 0}, {s.y.get(), 0}, nin, nout, n, {prompts.data(), n / 32}, wide ? Dtype::f16 : Dtype::int8);
            b.wait(b.submit());
            // Every launch, since no plan row decides a split tile and the record by rows leaves it out.
            const auto ran = s.core->take_launches();
            std::string tiles;
            reduces = 0;
            for (const auto& [p, k] : ran) {
                if (p.find("llmx_tile_reduce") != std::string::npos) reduces += k;
                else if (p.find("tile") != std::string::npos) tiles += p + " ";
            }
            return tiles;
        };
        Bench kept = bench();
        BufferPtr other = kept.b().alloc(size_t(4) << 20, Memory::device);
        run(kept, 128);
        require(reduces == 1, name + "a split call whose parts fit is one launch and one reduce: " + std::to_string(reduces));
        fake.refuse_from = size_t(32) << 20, fake.refused = 0;
        std::string turned, again, failed;
        size_t turns = 0, first = 0, asked = 0;
        try {
            turned = run(kept, rows), turns = reduces, first = fake.refused;
            // The first call may drop smaller scratch as it grows its own, whose free is worth one more asking; the call after that frees nothing.
            (void)kept.b().memory_available();
            (void)run(kept, rows);
            (void)kept.b().memory_available();
            asked = fake.refused;
            again = run(kept, rows);
        } catch (const std::exception& e) {
            failed = e.what();
        }
        require(failed.empty() && turns == 7, name + "a split call the device has no larger buffer for runs in turns of the 128 rows it has: " + std::to_string(turns) + " turns, " + failed);
        require(first && fake.refused == asked, name + "a refused size is not asked for in every call: " + std::to_string(asked) + " refusals, then " + std::to_string(fake.refused.load()));
        // Memory freed on the device is worth one more try, and a call that fits is whole again.
        fake.refuse_from = SIZE_MAX;
        other.reset();
        kept.b().wait(kept.b().submit());
        (void)kept.b().memory_available();
        const std::string whole = run(kept, rows);
        require(reduces == 1, name + "a call takes its larger buffer once memory was freed: " + std::to_string(reduces) + " turns");
        require((whole.find("_square") != std::string::npos) == square, name + "the build of the type's module takes the call: " + whole);
        require(!whole.empty() && turned == whole && again == whole, name + "every turn launches the whole call's kernel: " + turned + "against " + whole);
        // A buffer smaller than one turn grows to one where the device grants that and refuses the whole.
        Bench none = bench();
        fake.refuse_from = size_t(32) << 20;
        std::string one;
        failed.clear();
        try {
            one = run(none, rows);
        } catch (const std::exception& e) {
            failed = e.what();
        }
        require(failed.empty() && reduces == (rows + least - 1) / least && one == whole, name + "a split call with room for one turn alone runs " + std::to_string(least) + " rows at a time: " + std::to_string(reduces) + " turns of " + one + failed);
        // Without room for one turn the refusal stays the call's error, and the backend goes on.
        fake.refuse_from = SIZE_MAX;
        Bench bare = bench();
        fake.refuse_from = size_t(1) << 20;
        bool told = false;
        try {
            (void)run(bare, 64);
        } catch (const AllocationRefused&) {
            told = true;
        }
        fake.refuse_from = SIZE_MAX;
        require(told, name + "a call of which not one turn fits is refused as the allocation is");
        (void)run(bare, 64);
        require(reduces == 1, name + "a call runs after one that was refused");
        fake.wave = 32, fake.units = 4;
    }
    {
        // Gate mix items with their down steps at one row are a row of the kernel plan on a 64-lane wave: a launch records it, and --kernels generic runs the downs, products and mix apart.
        fake.wave = 64, fake.units = 64;
        auto core_p = make_core();
        fake.wave = 32, fake.units = 4;
        GpuBackend<FakeApi>& core = *core_p;
        Backend& b = core;
        const size_t E = 256, R = 64;
        const auto buf = [&](size_t bytes) { return b.alloc(bytes, Memory::device); };
        BufferPtr h = buf(3 * E * 4), m = buf(3 * E * 4), down = buf(3 * 2 * E * R * 4), fw = buf(3 * E * R * 4), gw = buf(3 * E * R * 4), norm = buf(3 * E * 4), ones = buf(2 * E * 4);
        BufferPtr scratch = buf(2 * E * 4), low = buf(3 * R * 4), fg = buf(6 * E * 4), out = buf(3 * E * 4), q8 = buf(quant::row_bytes(quant::GGML_TYPE_Q8_0, E, 64)), y = buf(64 * 4);
        const auto item = [&](size_t i, bool normed) {
            const Slice o = normed ? Slice{out.get(), i * E} : Slice{h.get(), i * E};
            const CSlice hs = normed ? CSlice{h.get(), i * E} : CSlice(o);
            GateMixItem it{o, hs, {m.get(), i * E}, {fg.get(), 2 * i * E}, {fg.get(), (2 * i + 1) * E}, normed ? CSlice{norm.get(), i * E} : CSlice{}};
            it.forget = Projection{{quant::GGML_TYPE_F32, {fw.get(), i * E * R}}, {fg.get(), 2 * i * E}, E}, it.forget.in = {low.get(), i * R};
            it.gain = Projection{{quant::GGML_TYPE_F32, {gw.get(), i * E * R}}, {fg.get(), (2 * i + 1) * E}, E}, it.gain.in = {low.get(), i * R};
            it.rank = R, it.dtype = Dtype::int8;
            it.down = NormRows{{scratch.get(), 0}, hs, {{m.get(), i * E}, 1, E, E}, {{quant::GGML_TYPE_F32, {down.get(), i * 2 * E * R}}, {low.get(), i * R}, R, Dtype::int8}};
            it.down_w = {ones.get(), 0};
            return it;
        };
        const RowRun run{1, 1};
        const auto ran = [&](bool generic, size_t n) {
            b.generic_kernels(generic);
            // A product that read an int8 twin makes a normed out write one.
            b.matmul(WeightView{quant::GGML_TYPE_Q8_0, {q8.get(), 0}}, CSlice{out.get(), 0}, Slice{y.get(), 0}, E, 64, 1, {&run, 1}, Dtype::int8);
            b.wait(b.submit());
            (void)core.take_kernel_paths().launches;
            fake.watched.clear();
            fake.watching = true;
            if (n == 1) b.tanh_gate_mix({item(0, false)}, 1, E, E, E, E, {&run, 1}, 1e-6f);
            else b.tanh_gate_mix({item(0, true), item(1, true), item(2, true)}, 1, E, E, E, E, {&run, 1}, 1e-6f);
            b.wait(b.submit());
            fake.watching = false;
            std::string got;
            for (const GroupLaunch& l : fake.watched) got += l.name + " ";
            for (const auto& [p, c] : core.take_kernel_paths().launches) got += "[" + p + "] ";
            return got;
        };
        const auto takes = [&](const std::string& what, size_t n, const std::string& fast) {
            const std::string f = ran(false, n), g = ran(true, n);
            require(f.find("[gate_mix:0 " + fast + "]") != std::string::npos, what + " takes " + fast + " under gate_mix:0: " + f);
            require(!g.empty() && g.find("llmx_normed_gate_mix") == std::string::npos && g.find('[') == std::string::npos, what + " under --kernels generic runs the chain and no row: " + g);
        };
        takes("a gate mix item with its down step mixed in place", 1, "llmx_normed_gate_mix");
        takes("three normed gate mix items with their down steps after an int8 product", 3, "llmx_normed_gate_mix_twin8");
    }
    for (const unsigned wave : {64u, 32u}) {
        // Two calls of one column's group are a pair launch and three or four a list launch under a rows_pair row on a 64-lane wave, and --kernels generic launches each call's own product and no row.
        // A 32-lane wave runs no walk, so its two 16-bit calls take the plain pair under the row that holds no walk pairs.
        fake.wave = wave, fake.units = 64;
        auto core_p = make_core();
        fake.wave = 32, fake.units = 4;
        GpuBackend<FakeApi>& core = *core_p;
        Backend& b = core;
        const size_t nin = 2048, rows = 64, wq = quant::row_bytes(quant::GGML_TYPE_Q8_0, nin, rows) / sizeof(float);
        BufferPtr w = b.alloc(8 * wq * sizeof(float), Memory::device), x = b.alloc(2 * nin * sizeof(float), Memory::device), y = b.alloc(8 * rows * sizeof(float), Memory::device);
        const auto p = [&](size_t i, size_t in) {
            Projection q{{quant::GGML_TYPE_Q8_0, {w.get(), i * wq}}, {y.get(), i * rows}, rows};
            q.in = {x.get(), in * nin};
            return q;
        };
        const RowRun run{1, 1};
        // An odd block count takes whole blocks. Check it and both ends of each held half-block build.
        static_assert(kHeldSpans == 9 && kHeldSpans32 == 5, "check all 24 wave64 and 12 wave32 held row cases");
        const size_t span = wave / 2, most = wave == 64 ? kHeldSpans : kHeldSpans32;
        for (size_t steps = 2; steps <= most; ++steps) {
            for (size_t blocks : {(steps - 1) * span + 1, (steps - 1) * span + 2, steps * span}) {
                const size_t width = blocks * 32;
                const auto weights = b.alloc(quant::row_bytes(quant::GGML_TYPE_Q8_0, width, rows), Memory::device);
                const auto input = b.alloc(width * sizeof(float), Memory::device);
                fake.watched.clear();
                fake.watching = true;
                b.matmul(WeightView{quant::GGML_TYPE_Q8_0, {weights.get(), 0}}, CSlice{input.get(), 0}, Slice{y.get(), 0}, width, rows, 1, {&run, 1}, Dtype::int8);
                b.wait(b.submit());
                fake.watching = false;
                const std::string kernel = blocks % 2 ? "llmx_q8_0_rows8_1" : "llmx_q8_0_half8_1h" + std::to_string(steps);
                std::string got;
                for (const auto& launch : fake.watched)
                    if (launch.name.find("llmx_q8_0_") == 0) got += " " + launch.name;
                if (got.empty()) for (const auto& launch : fake.watched) got += " " + launch.name;
                require(got == " " + kernel, std::to_string(wave) + " lanes, " + std::to_string(blocks) + " Q8_0 blocks expect " + kernel + ", recorded" + got);
            }
        }
        const auto ran = [&](bool generic, size_t calls, Dtype dt) {
            b.generic_kernels(generic);
            b.wait(b.submit());
            (void)core.take_kernel_paths().launches;
            fake.watched.clear();
            fake.watching = true;
            if (calls == 2) b.matmul_group({p(0, 0), p(1, 1)}, {x.get(), 0}, nin, 1, {&run, 1}, dt);
            else if (calls == 3) b.matmul_group({p(0, 0), p(1, 0), p(2, 0), p(3, 0), p(4, 1)}, {x.get(), 0}, nin, 1, {&run, 1}, dt);
            else b.matmul_group({p(0, 0), p(1, 0), p(2, 0), p(3, 0), p(4, 1), p(5, 1), p(6, 1), p(7, 1)}, {x.get(), 0}, nin, 1, {&run, 1}, dt);
            b.wait(b.submit());
            fake.watching = false;
            std::string got;
            for (const GroupLaunch& l : fake.watched) got += l.name + " ";
            for (const auto& [path, n] : core.take_kernel_paths().launches) got += "[" + path + "] ";
            return got;
        };
        const auto takes = [&](const std::string& what, size_t calls, Dtype dt, const std::string& row, const std::string& fast, const std::string& generic) {
            const std::string f = ran(false, calls, dt), g = ran(true, calls, dt);
            require(f.find("[" + row + " " + fast + "]") != std::string::npos, what + " takes " + fast + " under " + row + ": " + f);
            require(g.find(generic + " ") != std::string::npos && g.find("_pair") == std::string::npos && g.find("_list") == std::string::npos && g.find('[') == std::string::npos,
                    what + " under --kernels generic takes " + generic + " and no row: " + g);
        };
        if (wave == 32) {
            takes("two 16-bit calls of 2048 of a group on a 32-lane wave", 2, Dtype::f16, "rows_pair:5", "llmx_q8_0_rows16_1_pair", "llmx_q8_0_rows16_1");
            continue;
        }
        takes("two int8 calls of 2048 of a group", 2, Dtype::int8, "rows_pair:0", "llmx_q8_0_half8_1h2_pair", "llmx_q8_0_half8_1");
        takes("three int8 calls of 2048 of a group", 3, Dtype::int8, "rows_pair:2", "llmx_q8_0_half8_1h2_list", "llmx_q8_0_half8_1");
        takes("four int8 calls of 2048 of a group", 4, Dtype::int8, "rows_pair:2", "llmx_q8_0_half8_1h2_list", "llmx_q8_0_half8_1");
        takes("two 16-bit calls of 2048 of a group", 2, Dtype::f16, "rows_pair:4", "llmx_q8_0_rows16_1_pair", "llmx_q8_0_rows16_1");
    }
    {
        // The 16-bit Q8_0 prompt tile's workgroups hold every output of every projection whichever build runs: 64 outputs each on the byte planes' and the generic tile, 128 on the tall builds and the gfx12 matrix tile.
        // The module lacks the matrix unit's build, as CUDA's do, or the byte planes' and with them their plan row, as HIP's do.
        const size_t nin = 512, rows = 40, outs[3] = {1024, 192, 40};
        const auto ran = [&](const char* lacks, unsigned units, size_t nproj, bool generic) {
            fake.wave = 32, fake.units = units;
            FakeApi::missing = lacks;
            auto core = make_core();
            FakeApi::missing = nullptr;
            fake.units = 4;
            Backend& b = *core;
            b.generic_kernels(generic);
            const BufferPtr w = b.alloc(quant::row_bytes(quant::GGML_TYPE_Q8_0, nin, outs[0]), Memory::device), x = b.alloc(rows * nin * sizeof(float), Memory::device);
            std::vector<BufferPtr> y;
            std::vector<Projection> p;
            for (size_t i = 0; i < 3; ++i) {
                y.push_back(b.alloc(rows * outs[i] * sizeof(float), Memory::device));
                p.push_back(Projection{{quant::GGML_TYPE_Q8_0, {w.get(), 0}}, {y[i].get(), 0}, outs[i]});
            }
            const RowRun run{rows, rows};
            b.wait(b.submit());
            fake.watched.clear();
            fake.watching = true;
            if (nproj == 1) b.matmul_group({p[0]}, {x.get(), 0}, nin, rows, {&run, 1}, Dtype::f16);
            else b.matmul_group({p[0], p[1], p[2]}, {x.get(), 0}, nin, rows, {&run, 1}, Dtype::f16);
            b.wait(b.submit());
            fake.watching = false;
            std::string got;
            for (const GroupLaunch& l : fake.watched)
                if (l.name.find("_tile16") != std::string::npos) got += l.name + " x " + std::to_string(l.blocks) + " ";
            return got;
        };
        const auto takes = [&](const std::string& what, const char* lacks, unsigned units, bool generic, const std::string& kernel, size_t per) {
            for (const size_t nproj : {size_t(1), size_t(3)}) {
                size_t groups = 0;
                for (size_t i = 0; i < nproj; ++i) groups += (outs[i] + per - 1) / per;
                const std::string got = ran(lacks, units, nproj, generic), want = kernel + " x " + std::to_string(groups) + " ";
                require(got == want, what + " of " + std::to_string(nproj) + " projections launches " + want + "for its outputs, not " + got);
            }
        };
        const char* const cuda = "llmx_q8_0_tile16_mat";
        const char* const hip = "llmx_q8_0_tile16_mma";
        takes("a 16-bit Q8_0 prompt on byte planes under the tall fill", cuda, 82, false, "llmx_q8_0_tile16_mma", 64);
        takes("a 16-bit Q8_0 prompt on byte planes past the tall fill", cuda, 4, false, "llmx_q8_0_tile16_mma_tall", 128);
        takes("a 16-bit Q8_0 prompt on the matrix unit", hip, 82, false, "llmx_q8_0_tile16_mat", 128);
        takes("a 16-bit Q8_0 prompt in a module of both", nullptr, 82, false, "llmx_q8_0_tile16_mat", 128);
        takes("a 16-bit Q8_0 prompt under --kernels generic below the tall fill", cuda, 82, true, "llmx_q8_0_tile16", 64);
        takes("a 16-bit Q8_0 prompt under --kernels generic past the tall fill", cuda, 4, true, "llmx_q8_0_tile16_tall", 128);
    }
    {
        // Every prompt tile's launch holds each output and row its call names, for every weight type, class and module, at the outputs and rows a block of that kernel writes (kernels/int16.gpu).
        // The grids stand here beside the kernels' own, the longest name first, so a launch counted for another build's block fails, and so does a prompt tile of the module that no call launched; the gfx906 set's tiles are in none of these.
        struct Grid { const char* ends; size_t outs, rows; };
        static constexpr Grid grids[] = {{"_tile16_mma_tall", 128, 64}, {"q8_0_tile16_mat", 128, 64}, {"_tile16_mat", 64, 64}, {"_tile16_mma", 64, 64}, {"_tile8_square", 128, 128}, {"_tile16_tall", 128, 64},
                        {"_tile8_tall", 128, 64}, {"_f16_tile_tall", 128, 64}, {"_tile16", 64, 64}, {"_tile8", 64, 64}, {"_bf16_tile_bf16", 64, 64}, {"_bf16_tile_wide", 64, 64}, {"_tile", 64, 64}};
        const auto grid_of = [&](const std::string& n) -> const Grid* {
            for (const Grid& g : grids)
                if (const size_t l = std::strlen(g.ends); n.size() > l && !n.compare(n.size() - l, l, g.ends)) return &g;
            return nullptr;
        };
        const size_t shapes[3][3] = {{40, 0, 0}, {1000, 0, 0}, {1024, 192, 40}};
        size_t tiles = 0;
        const auto has = [](const std::string& n, const char* part) { return n.find(part) != std::string::npos; };
        struct Kind { const char* name; bool (*lacks)(const std::string&); };
        static constexpr auto tensor = [](const std::string& n) { return n.find("_tile16_mma") != std::string::npos || n.find("_k_tile8_tall") != std::string::npos || n.find("_k_tile8_square") != std::string::npos || n == "llmx_bf16_tile" || n == "llmx_bf16_tile_bf16"; };
        static constexpr auto matrix = [](const std::string& n) { return n.find("_tile16_mat") != std::string::npos; };
        const Kind kinds[] = {{"CUDA", [](const std::string& n) { return matrix(n); }}, {"HIP", [](const std::string& n) { return tensor(n) || matrix(n); }}, {"gfx12", [](const std::string& n) { return tensor(n); }}};
        for (const Kind& kind : kinds) {
            std::set<std::string> ran;
            FakeApi::found.clear();
            for (const unsigned units : {4u, 82u}) {
                fake.wave = 32, fake.units = units;
                FakeApi::lacks = kind.lacks;
                auto core = make_core();
                FakeApi::lacks = nullptr;
                Backend& b = *core;
                for (uint32_t type = 0; type < 64; ++type) {
                    if (!b.supports_type(type)) continue;
                    for (const Dtype dtype : {Dtype::f16, Dtype::bf16, Dtype::int8})
                        for (const size_t nin : {size_t(512), size_t(4096)})
                            for (const auto& outs : shapes)
                                for (const size_t rows : {size_t(33), size_t(200)})
                                    for (const int mode : {0, 1, 2}) {   // the default, --kernels generic and --numerics relaxed
                                        b.generic_kernels(mode == 1), b.relaxed_numerics(mode == 2);
                                        FakeApi::unread = true;
                                        const BufferPtr w = b.alloc(quant::row_bytes(type, nin) * 1024, Memory::device), x = b.alloc(rows * nin * sizeof(float), Memory::device);
                                        const BufferPtr f = b.alloc(1024 * nin / 128 * sizeof(float), Memory::device);
                                        std::vector<BufferPtr> y;
                                        std::vector<Projection> p;
                                        size_t asked = 0;
                                        for (const size_t n : outs) {
                                            if (!n) continue;
                                            y.push_back(b.alloc(rows * n * sizeof(float), Memory::device));
                                            WeightView v{type, {w.get(), 0}};
                                            if (type == quant::GGML_TYPE_NVFP4) v.scales = {f.get(), 0}, v.scale_count = 1;
                                            if (type == quant::GGML_TYPE_F8_E4M3) v.scales = {f.get(), 0}, v.scale_count = n * nin / 128;
                                            v.wide = true;
                                            p.push_back(Projection{v, {y.back().get(), 0}, n});
                                            asked += n;
                                        }
                                        const RowRun run{rows, rows};
                                        b.wait(b.submit());
                                        FakeApi::unread = false;
                                        fake.watched.clear();
                                        fake.watching = true;
                                        if (p.size() == 1) b.matmul_group({p[0]}, {x.get(), 0}, nin, rows, {&run, 1}, dtype);
                                        else b.matmul_group({p[0], p[1], p[2]}, {x.get(), 0}, nin, rows, {&run, 1}, dtype);
                                        b.wait(b.submit());
                                        fake.watching = false;
                                        size_t held = 0;
                                        for (const GroupLaunch& l : fake.watched) {
                                            const Grid* g = l.name.find("_tile") == std::string::npos || l.name.find("_tile_reduce") != std::string::npos ? nullptr : grid_of(l.name);
                                            if (!g) {
                                                require(l.name.find("_tile") == std::string::npos || l.name.find("_tile_reduce") != std::string::npos, "the prompt tile " + l.name + " has no grid here");
                                                continue;
                                            }
                                            const auto c = FakeApi::KernelSet::tile_call<GpuBackend<FakeApi>>(l.args);
                                            size_t blocks = 0;
                                            bool starts = c.nproj > 0 && c.nproj <= p.size();
                                            for (unsigned i = 0; starts && i < c.nproj; ++i) starts = c.start[i] == blocks, blocks += (size_t(c.nout[i]) + g->outs - 1) / g->outs;
                                            for (unsigned i = 0; i < c.nproj && i < p.size(); ++i) held += size_t(c.nout[i]);
                                            require(starts && l.blocks == blocks && c.nrows == rows && l.rows == (rows + g->rows - 1) / g->rows,
                                                    l.name + " of " + std::to_string(c.nproj) + " projections, " + std::to_string(outs[0]) + " outputs first, and " + std::to_string(rows) + " rows launches " + std::to_string(blocks) + " blocks by " +
                                                        std::to_string((rows + g->rows - 1) / g->rows) + ", not " + std::to_string(l.blocks) + " by " + std::to_string(l.rows));
                                            ran.insert(l.name);
                                            ++tiles;
                                        }
                                        require(!held || held == asked, "the prompt tiles of type " + std::to_string(type) + " hold " + std::to_string(held) + " of the call's " + std::to_string(asked) + " outputs");
                                    }
                }
            }
            // Not a plain prompt product's: the routed tiles, other ops' and packs, the lt8 tile, which only a repacked matrix takes, and BF16's stand-in beside the BF16 tile it stands in for.
            const auto other = [&](const std::string& k) {
                for (const char* part : {"_routed_", "_attention_", "_scores_", "_sparse_", "_pack_", "_q4_kt_"})
                    if (has(k, part)) return true;
                return has(k, "_bf16_tile_wide") && FakeApi::found.count("llmx_bf16_tile");
            };
            for (const std::string& k : FakeApi::found)
                if (grid_of(k) && !other(k)) require(ran.count(k) != 0, "a call launches the " + std::string(kind.name) + " module's prompt tile " + k);
        }
        fake.units = 4;
        std::printf("prompt tile grids: %zu launches\n", tiles);
    }
    {
        // No runtime call of another thread that waits on a stream runs between the members' launches of one sum on timing backends: it would wait for the launched part, which waits for a part whose launch waits for the call.
        // A sum on the members' streams, by each kernel form, and a lane's beside them.
        const size_t n = 5120;
        for (const auto& [form, part] : std::vector<std::pair<GpuSumForm, std::string>>{{GpuSumForm::one_shot, "llmx_group_sum"}, {GpuSumForm::shares, "llmx_group_shares"}, {GpuSumForm::wrap, "llmx_group_chain"}}) {
            FakeGroup g(2, true);
            GpuCollective<FakeApi> c(g.members, 2, n, {GroupTransport::peer_writes}, false, GpuSumPick{GroupTransport::peer_writes, form});
            const auto submit = [&] { for (GpuBackend<FakeApi>* m : g.members) (void)m->submit(); };
            sum_kept_whole("a sum in place", part, 2, [&] { c.sum_in_place(1, n), submit(); });
            sum_kept_whole("a lane's sum", part, 2, [&] { c.send(1, 1, 1, n, nullptr), c.finish(1, 1, 1, n), submit(); }, false);
        }
        // Members that do not time hold no gate: a free still waits for every part, and a stream's wait runs at once.
        FakeGroup plain(2);
        GpuCollective<FakeApi> c(plain.members, 1, n, {GroupTransport::peer_writes});
        for (const bool frees : {true, false}) {
            const Planted p = planted("llmx_group_sum", 2, frees, [&] { (void)recorded_sum(c, plain, n); });
            require(p.parts == 2 && p.ran && p.early == !frees, std::string("a ") + (frees ? "free" : "stream's wait") + " behind the first part of a sum of members that do not time ran " + (p.early ? "before" : "after") + " the last part");
        }
        // A sum whose second launch is refused leaves both fences, so a free after it runs.
        FakeGroup g(2, true);
        GpuCollective<FakeApi> refused(g.members, 1, n, {GroupTransport::peer_writes});
        const auto sum = [&] {
            refused.sum_in_place(1, n);
            for (GpuBackend<FakeApi>* m : g.members) (void)m->submit();
        };
        sum();
        fake.launched = [](const std::string& name) { if (name == "llmx_group_sum") fake.refuse_launch = true; };
        bool threw = false;
        try {
            sum();
        } catch (const std::exception&) {
            threw = true;
        }
        fake.launched = nullptr, fake.refuse_launch = false;
        require(threw, "a sum whose second launch is refused throws");
        std::atomic<bool> freed{false};
        std::thread after([&] {
            const Fenced fenced;
            freed = true;
        });
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!freed && std::chrono::steady_clock::now() < until) std::this_thread::yield();
        if (!freed) {
            std::fprintf(stderr, "FAIL: a free after a sum whose second launch was refused never ran, so a fence is still held\n");
            std::_Exit(1);
        }
        after.join();
    }
    {
        // In a group the profile's held builds push, a one-shot sum of the rows a held int8 Q8_0 launch wrote last is its walking build under rows_push:0 on every member.
        // A lane's sum of the second row after a held product of the first launches the held build and its own sum, no build that pushes; under --kernels generic both run apart with no row.
        fake.wave = 64, fake.units = 64;
        const size_t nin = 1536, nout = 5120;
        const auto ran = [&](bool generic, bool lane, size_t W = 3, bool timing = false) {
            FakeGroup g(W, timing);
            for (GpuBackend<FakeApi>* m : g.members) m->profile().held_push_members = (uint32_t)W;
            GpuCollective<FakeApi> c(g.members, 2, nout, {GroupTransport::peer_writes}, false, GpuSumPick{GroupTransport::peer_writes, GpuSumForm::one_shot});
            std::vector<BufferPtr> bufs;
            for (GpuBackend<FakeApi>* m : g.members) {
                static_cast<Backend*>(m)->generic_kernels(generic);
                bufs.push_back(m->alloc(quant::row_bytes(quant::GGML_TYPE_Q8_0, nin, nout), Memory::device));
                bufs.push_back(m->alloc(nin * sizeof(float), Memory::device));
                (void)m->take_kernel_paths();
            }
            fake.watched.clear();
            fake.watching = true;
            const auto make = [&] {
                for (size_t m = 0; m < W; ++m) static_cast<Backend*>(g.members[m])->matmul({quant::GGML_TYPE_Q8_0, {bufs[2 * m].get(), 0}}, {bufs[2 * m + 1].get(), 0}, c.partial(m), nin, nout, 1, {}, Dtype::int8);
                if (lane) c.send(1, 1, 1, nout, nullptr), c.finish(1, 1, 1, nout);
                else c.sum_in_place(1, nout);
                for (GpuBackend<FakeApi>* m : g.members) (void)m->submit();
            };
            make();
            fake.watching = false;
            std::set<std::string> launched;
            std::string got;
            for (const GroupLaunch& l : fake.watched) launched.insert(l.name), got += l.name + " ";
            std::vector<std::map<std::string, size_t>> records;
            for (GpuBackend<FakeApi>* m : g.members) {
                const KernelPaths record = m->take_kernel_paths();
                records.push_back(record.launches);
                for (const auto& [p, n] : record.launches) {
                    got += "[" + p + " " + std::to_string(n) + "] ";
                    require(launched.count(p.substr(p.find(' ') + 1)), "a record names a row's launch of a kernel that launched, not " + p);
                }
                static_cast<Backend*>(m)->generic_kernels(false);
            }
            if (timing) sum_kept_whole("a sum its members' held product launches walk", "llmx_q8_0_half8_1h2w", W, make);
            return std::make_pair(records, got);
        };
        for (const bool lane : {false, true}) {
            const std::string fast = lane ? "llmx_q8_0_half8_1h2" : "llmx_q8_0_half8_1h2w", row = lane ? "rows_half:0" : "rows_push:0";
            const std::string what = lane ? "a lane's sum of the second row after a held product of the first" : "a sum after a held product";
            const auto [records, got] = ran(false, lane);
            size_t members = 0;
            for (const auto& r : records) members += r.size() == 1 && r.count(row + " " + fast) && r.at(row + " " + fast) == 1;
            require(members == 3 && (got.find("llmx_group_sum ") != std::string::npos) == lane && got.find("llmx_group_take ") == std::string::npos && got.find("1h2p") == std::string::npos,
                    what + " of three members takes " + fast + " under " + row + " alone on each: " + got);
            const auto [plain, gen] = ran(true, lane);
            require(gen.find("llmx_group_sum ") != std::string::npos && gen.find("1h2p") == std::string::npos && gen.find("1h2w") == std::string::npos && gen.find('[') == std::string::npos,
                    what + " of three members under --kernels generic takes the product and llmx_group_sum and no row: " + gen);
        }
        for (const size_t W : {3, 4}) (void)ran(false, false, W, true);
        fake.wave = 32, fake.units = 4;
    }
    // A call of more than three matrices of one input splits each as its own call would and keeps the parts of all that split alike at once, within the scratch the widths priced (issue 4341).
    fake.units = 60;
    for (const auto& [nin, outs, rows] : std::vector<std::tuple<size_t, std::vector<size_t>, size_t>>{{2048, {2048, 2048, 512, 512}, 64}, {4096, {1024, 1024, 1024, 1024}, 2048}}) {
        backend::PassWidths widths;
        widths.rows = rows;
        widths.take({nin, outs});
        auto core = make_core();
        Backend& b = *core;
        b.reserve_scratch(widths);
        BufferPtr x = b.alloc(rows * nin * sizeof(float), Memory::device);
        std::vector<BufferPtr> held;
        std::vector<Projection> group;
        for (const size_t n : outs) {
            held.push_back(b.alloc(quant::row_bytes(quant::GGML_TYPE_Q8_0, nin, n), Memory::device));
            held.push_back(b.alloc(rows * n * sizeof(float), Memory::device));
            Projection p;
            p.weight = WeightView{quant::GGML_TYPE_Q8_0, {held[held.size() - 2].get(), 0}};
            p.out = Slice{held.back().get(), 0};
            p.rows = n;
            group.push_back(p);
        }
        b.sync();
        const RowRun run{rows, rows};
        const long made = fake.mallocs;
        b.matmul_group({group[0], group[1], group[2], group[3]}, CSlice{x.get(), 0}, nin, rows, {&run, 1}, Dtype::int8);
        b.sync();
        require(fake.mallocs == made, "a call of four matrices of " + std::to_string(nin) + " inputs over " + std::to_string(rows) + " prompt rows makes no buffer past the priced scratch: " +
                                          std::to_string(fake.mallocs - made) + " made");
    }
    fake.units = 4;
    // A Qwen4Exp MTP block's projection runs a row for every residual stream at the extent of the pass's own rows (Qwen4Exp::draft_input); a device of 60 compute units splits it.
    fake.units = 60;
    for (const auto& [split, rows] : std::vector<std::pair<bool, size_t>>{{false, 256}, {false, 2048}, {true, 256}, {true, 2048}}) {
        constexpr size_t E = 2560, H = 4;
        infer::qwen4exp::Config c;
        c.n_layer = 2, c.n_nextn = 1, c.n_embd = int(E), c.n_expert = 2, c.n_expert_used = 1, c.n_ff_exp = 640, c.n_ff_shexp = 640;
        c.n_head = 16, c.n_head_kv = 2, c.head_dim = 128, c.rope_dim = 32, c.context_length = 1024;
        c.k_heads = 16, c.v_heads = 32, c.k_dim = 64, c.v_dim = 64, c.layers = {infer::qwen4exp::linear_attention, infer::qwen4exp::linear_attention}, c.compress_ratios = {0, 0};
        c.rope_sections = {16, 0, 0, 0}, c.rope_theta = 10000.0f, c.indexer_n_heads = 1, c.indexer_head_dim = 128, c.indexer_budget = 4, c.indexer_compress_ratio = 2;
        c.hc_count = int(H), c.hc_low_rank = 320;
        const std::vector<infer::TensorView> views{{"token_embd.weight", {E, 8}}, {"blk.2.nextn.eh_proj.weight", {split ? E : 2 * E, E}}};
        const infer::TensorIndex tensors(views);
        const infer::qwen4exp::Qwen4Exp arch(c, 8);
        infer::ModelPlan plan = arch.plan(tensors);
        arch.plan_drafter(tensors, plan);
        infer::Footprint fp;
        fp.widths = plan.widths;
        fp.widths.context = 1024;
        auto core = make_core();
        Backend& b = *core;
        b.reserve_scratch(infer::pass_widths(fp, rows, 1, true, 0));
        const size_t nin = split ? E : 2 * E;
        BufferPtr w = b.alloc(quant::row_bytes(quant::GGML_TYPE_Q8_0, nin, E), Memory::device), x = b.alloc(rows * H * nin * sizeof(float), Memory::device), y = b.alloc(rows * H * E * sizeof(float), Memory::device);
        b.sync();
        const RowRun run{rows * H, rows};
        const long made = fake.mallocs;
        b.matmul(WeightView{quant::GGML_TYPE_Q8_0, {w.get(), 0}}, CSlice{x.get(), 0}, Slice{y.get(), 0}, nin, E, rows * H, {&run, 1}, Dtype::int8);
        b.sync();
        require(fake.mallocs == made, std::string("the MTP projection of ") + (split ? "one half" : "both halves") + " over every residual stream of " + std::to_string(rows) + " prompt rows makes no buffer past the reserved scratch: " +
                                          std::to_string(fake.mallocs - made) + " made");
    }
    fake.units = 4;
    // A DSpine or DFlash2 drafter's candidates' head rows (matmul_at_ids) lie in scratch its fit priced, for as many sequences as the load's shape drafts at once; more take turns in it (issue 3715).
    static_assert(gpu_plan::dot_rows_bytes(100, size_t(1) << 20) == gpu_plan::kDotRowsBytes && gpu_plan::dot_rows_bytes(3, gpu_plan::kDotRowsBytes + 4) == gpu_plan::kDotRowsBytes + 4,
                  "a launch gathers at most kDotRowsBytes, or one sequence's rows where they are more");
    const gguf::GGUFModel drafting = tiny35::tiny_dspine();
    const infer::ModelWeights drafting_weights = infer::gguf_weights(drafting);
    infer::LoadShape command;
    command.logit_rows = command.mark_rows = 8;
    const auto serving = [](size_t requests, size_t devices) { return server::load_shape(requests, 0, devices, 8, 0, {}); };
    struct Drafted {
        std::string by;
        infer::LoadShape shape;
        size_t groups, turns;
    };
    const std::vector<Drafted> drafted{{"a command", command, 1, 1}, {"a server of 8 on one device", serving(8, 1), 8, 1}, {"a server of 32 on one device", serving(32, 1), 32, 1},
                                       {"a server of 4 on one device", serving(4, 1), 10, 3}, {"a server of 8 on two devices", serving(8, 2), 10, 2}};
    for (const infer::dflash::Kind kind : {infer::dflash::Kind::dspine, infer::dflash::Kind::dflash2}) {
        const bool spine = kind == infer::dflash::Kind::dspine;
        constexpr size_t E = 1024, S = 256, K = 32, V = 300;
        infer::dflash::Config d;
        d.kind = kind, d.layers = 1, d.block = 8, d.window = 64, d.top_k = int(K), d.causal = {spine}, d.windowed = {true}, d.taps = {0};
        d.heads = 8, d.kv_heads = 8, d.head_dim = 128, d.ff = 2048;
        if (!spine) d.conv_taps = 4, d.conv_group = 8, d.selector_rank = int(S);
        const std::vector<infer::TensorView> views{{"dflash.dspine_codebook.weight", {64, V}}, {"dflash.dspine_gate.bias", {64}}};
        const infer::TensorIndex tensors(views);
        infer::ModelPlan wide;
        wide.vocab = V, wide.kv_heads = 8, wide.head_dim = 128;
        wide.slots.resize(9);
        const infer::dflash::Drafter drafter{d, 0, 100, 101, 0, 9, E, 0};
        drafter.plan(tensors, wide);
        // The tiny model's plan with this drafter's widths, so the sequences come from the shape as a load's do.
        infer::ModelPlan plan = infer::plan_model(drafting_weights, true);
        plan.widths = wide.widths;
        const size_t width = spine ? E : S;
        for (const Drafted& c : drafted) {
            infer::PlacementRequest request;
            request.decode_rows = c.shape.decode_rows, request.draft_rows = c.shape.draft_rows, request.slots = c.shape.slots, request.logit_rows = c.shape.logit_rows;
            infer::ModelOptions options;
            options.kv_tokens = 1024, options.state_slots = std::max<size_t>(1, c.shape.decode_rows), options.mark_slots = c.shape.mark_slots, options.mark_rows = c.shape.mark_rows;
            const infer::Footprint fp = infer::fit_footprint(drafting_weights, plan, options, request);
            const size_t groups = c.groups;
            auto core = make_core();
            Backend& b = *core;
            b.reserve_scratch(infer::pass_widths(fp, infer::fitted_rows(request), request.logit_rows, true, infer::reply_rows(request)));
            const auto floats = [&](size_t n) { return b.alloc(n * sizeof(float), Memory::device); };
            BufferPtr head = floats(V * width), x = floats(groups * width), w = floats(groups * width), ids = floats(groups * K), out = floats(groups * K * K);
            b.sync();
            const long made = fake.mallocs;
            const size_t from = fake.issued.size();
            b.matmul_at_ids({out.get(), 0}, {x.get(), 0}, {w.get(), 0}, width, {quant::GGML_TYPE_F32, {head.get(), 0}}, width, V, {ids.get(), 0}, groups, K, 1, {}, 0);
            b.sync();
            size_t ran = 0;
            for (size_t i = from; i < fake.issued.size(); ++i) ran += fake.issued[i].substr(0, fake.issued[i].find('|')) == "llmx_matmul_at_ids";
            const std::string what = std::string(spine ? "a DSpine" : "a DFlash2") + " drafter's scores of " + std::to_string(groups) + " sequences for " + c.by;
            require(fake.mallocs == made, what + " make no buffer past the priced scratch: " + std::to_string(fake.mallocs - made) + " made");
            require(ran == c.turns, what + " take " + std::to_string(c.turns) + " launches: " + std::to_string(ran));
        }
    }
    // A module with the Q5_1 stream through sixteen takes both ranges in one launch.
    // The other modules still launch each range once.
    for (int mode : {0, 1, 2}) {
        const bool offered = mode != 0, generic = mode == 2;
        fake.wave = 64;
        fake.q51_stream = offered;
        auto core = make_core();
        Backend& b = *core;
        b.generic_kernels(generic);
        const size_t rows = 128, experts = 4, nin = 640, nout = 128;
        BufferPtr w = b.alloc(quant::row_bytes(quant::GGML_TYPE_Q5_1, nin, nout) * experts, Memory::device);
        BufferPtr x = b.alloc(rows * nin * sizeof(float), Memory::device);
        BufferPtr y = b.alloc(rows * nout * sizeof(float), Memory::device);
        BufferPtr ids = b.alloc(rows * sizeof(unsigned), Memory::device);
        BufferPtr weights = b.alloc(rows * sizeof(float), Memory::device);
        const WeightView view{quant::GGML_TYPE_Q5_1, {w.get(), 0}};
        const Backend::Routing routing{{ids.get(), 0}, {weights.get(), 0}, 1, experts};
        fake.watched.clear();
        fake.watching = true;
        const RowRun prompt{rows, rows};
        b.matmul_experts({{view, {y.get(), 0}, nout}}, {x.get(), 0}, nin, rows, routing, {&prompt, 1}, Dtype::int8);
        b.wait(b.submit());
        fake.watching = false;
        const auto count = [](const char* name) {
            return std::count_if(fake.watched.begin(), fake.watched.end(), [&](const GroupLaunch& l) { return l.name == name; });
        };
        const int combined = offered && !generic ? 1 : 0;
        require(count("llmx_q5_1_routed_stream16") == combined && count("llmx_q5_1_routed_stream8") == 1 - combined &&
                    count("llmx_q5_1_routed_stream16_8") == 1 - combined,
                generic ? "generic Q5_1 keeps both streams on a device with the combined entry" : offered ? "one Q5_1 stream covers both group ranges" : "Q5_1 keeps both streams without a combined entry");
        fake.q51_stream = false;
        fake.wave = 32;
    }

    // Consecutive routed matmuls on unchanged ids (e.g. gate+up, silu_mul, down) reuse moe_tab_ and launch llmx_moe_group once; writing ids invalidates it.
    {
        auto core_p = make_core();
        GpuBackend<FakeApi>& core = *core_p;
        Backend& b = core;
        const size_t rows = 128, n_expert = 4, k = 2, entries = rows * k, nin = 256, ff = 128;
        const size_t w_gu_bytes = quant::row_bytes(quant::GGML_TYPE_Q8_0, nin, ff) * n_expert;
        const size_t w_dn_bytes = quant::row_bytes(quant::GGML_TYPE_Q8_0, ff, nin) * n_expert;
        BufferPtr x = b.alloc(rows * nin * sizeof(float), Memory::device);
        BufferPtr gate_y = b.alloc(entries * ff * sizeof(float), Memory::device);
        BufferPtr up_y = b.alloc(entries * ff * sizeof(float), Memory::device);
        BufferPtr act = b.alloc(entries * ff * sizeof(float), Memory::device);
        BufferPtr dn_y = b.alloc(entries * nin * sizeof(float), Memory::device);
        BufferPtr scores = b.alloc(rows * n_expert * sizeof(float), Memory::device);
        BufferPtr ids = b.alloc(entries * sizeof(unsigned), Memory::device);
        BufferPtr weights = b.alloc(entries * sizeof(float), Memory::device);
        BufferPtr w_gate = b.alloc(w_gu_bytes, Memory::device);
        BufferPtr w_up = b.alloc(w_gu_bytes, Memory::device);
        BufferPtr w_down = b.alloc(w_dn_bytes, Memory::device);
        const WeightView wg{quant::GGML_TYPE_Q8_0, {w_gate.get(), 0}};
        const WeightView wu{quant::GGML_TYPE_Q8_0, {w_up.get(), 0}};
        const WeightView wd{quant::GGML_TYPE_Q8_0, {w_down.get(), 0}};
        const Backend::Routing r_gu{{ids.get(), 0}, {weights.get(), 0}, k, n_expert};
        const Backend::Routing r_dn{{ids.get(), 0}, {weights.get(), 0}, 1, n_expert};
        auto count_group = [&]() {
            size_t n = 0;
            for (const GroupLaunch& l : fake.watched)
                if (l.name == "llmx_moe_group") ++n;
            return n;
        };
        fake.watched.clear();
        fake.watching = true;
        b.matmul_experts({{wg, {gate_y.get(), 0}, ff}, {wu, {up_y.get(), 0}, ff}}, {x.get(), 0}, nin, rows, r_gu, {}, Dtype::int8);
        b.silu_mul({gate_y.get(), 0}, {up_y.get(), 0}, {act.get(), 0}, entries * ff, Glu{}, {});
        b.matmul_experts({{wd, {dn_y.get(), 0}, nin}}, {act.get(), 0}, ff, entries, r_dn, {}, Dtype::int8);
        b.wait(b.submit());
        const size_t reused = count_group();
        require(reused == 1, "gate+up, silu_mul, down on unchanged ids must launch llmx_moe_group once, got " + std::to_string(reused));

        fake.watched.clear();
        b.route_experts({scores.get(), 0}, rows, n_expert, k, RouteRule::softmax(false), {ids.get(), 0}, {weights.get(), 0});
        b.matmul_experts({{wd, {dn_y.get(), 0}, nin}}, {act.get(), 0}, ff, entries, r_dn, {}, Dtype::int8);
        b.wait(b.submit());
        require(count_group() == 1, "route_experts writing ids must invalidate cached moe_tab_");

        fake.watched.clear();
        std::vector<unsigned> host_ids(entries, 0u);
        b.write(*ids, 0, host_ids.data(), entries * sizeof(unsigned));
        b.matmul_experts({{wd, {dn_y.get(), 0}, nin}}, {act.get(), 0}, ff, entries, r_dn, {}, Dtype::int8);
        b.wait(b.submit());
        fake.watching = false;
        require(count_group() == 1, "write() into ids must invalidate cached moe_tab_");
    }
    // A device whose architecture the build left out is refused with its architecture and the build option that adds it.
    fake.no_binary = true;
    std::string refusal;
    try {
        (void)make_core();
    } catch (const std::exception& e) {
        refusal = e.what();
        std::printf("  no code object: %s\n", e.what());
    }
    fake.no_binary = false;
    require(refusal.find("fake: ") == 0 && refusal.find("fake9") != std::string::npos && refusal.find("FAKE_ARCHS") != std::string::npos,
            "a device the modules hold no code object for is refused naming its architecture and the build option");
    // Wait polls event_query until the ticket is done and never synchronises, with or without an expert ring.
    {
        auto core_p = make_core();
        Backend& b = *core_p;
        fake.event_syncs = 0;
        fake.event_queries = 0;
        fake.not_ready_left = 3;
        b.wait(b.submit());
        require(fake.event_syncs.load() == 0 && fake.event_queries.load() == 4,
                "wait without an expert ring polls event_query until ready");
        fake.not_ready_left = 0;
        using us = std::chrono::microseconds;
        require(wait_nap(us(10), us(0)) == us(0) && wait_nap(us(400), us(0)) == us(kWaitNap) && wait_nap(us(160), us(0)) == us(20),
                "a wait yields at first and naps up to kWaitNap, an eighth of the time waited, with no wait to predict by");
        require(wait_nap(us(1000), us(5000)) == us(kWaitNap) && wait_nap(us(4800), us(5000)) == us(0) && wait_nap(us(5200), us(5000)) == us(0) && wait_nap(us(5400), us(5000)) == us(kWaitNap),
                "a wait yields within 1/16 of the last wait's length around its end and naps outside that window");

        const size_t nin = 32, ff = 32, ne = 2, slots = 2, k = 1, rows = 1;
        const size_t stride = quant::row_bytes(quant::GGML_TYPE_F32, nin, ff);
        std::vector<uint8_t> host_e(ne * stride, 0);
        ExpertSlots es{};
        es.n_expert = ne;
        es.slots = slots;
        BufferPtr state_b = b.alloc(es.words() * sizeof(uint32_t), Memory::device);
        BufferPtr dst_g = b.alloc(slots * stride, Memory::device);
        BufferPtr dst_u = b.alloc(slots * stride, Memory::device);
        BufferPtr dst_d = b.alloc(slots * stride, Memory::device);
        BufferPtr w_r = b.alloc(quant::row_bytes(quant::GGML_TYPE_F32, nin, ne), Memory::device);
        BufferPtr h_b = b.alloc(rows * nin * sizeof(float), Memory::device);
        BufferPtr y_b = b.alloc(rows * nin * sizeof(float), Memory::device);
        BufferPtr r_out = b.alloc(rows * ne * sizeof(float), Memory::device);
        BufferPtr g_out = b.alloc(rows * k * ff * sizeof(float), Memory::device);
        BufferPtr u_out = b.alloc(rows * k * ff * sizeof(float), Memory::device);
        BufferPtr act_b = b.alloc(rows * k * ff * sizeof(float), Memory::device);
        BufferPtr ids_b = b.alloc(rows * k * sizeof(uint32_t), Memory::device);
        BufferPtr wts_b = b.alloc(rows * k * sizeof(float), Memory::device);
        es.state_owner = state_b;
        es.state = {state_b.get(), 0};
        es.stack[0].dst = dst_g.get(); es.stack[0].host = host_e.data(); es.stack[0].stride = stride;
        es.stack[1].dst = dst_u.get(); es.stack[1].host = host_e.data(); es.stack[1].stride = stride;
        es.stack[2].dst = dst_d.get(); es.stack[2].host = host_e.data(); es.stack[2].stride = stride;
        std::vector<RowRun> scratch;
        MoeStep step{};
        step.router.weight = WeightView{quant::GGML_TYPE_F32, {w_r.get(), 0}};
        step.router.out = {r_out.get(), 0};
        step.router.rows = ne;
        step.gate.weight = WeightView{quant::GGML_TYPE_F32, {dst_g.get(), 0}};
        step.gate.out = {g_out.get(), 0};
        step.gate.rows = ff;
        step.up.weight = WeightView{quant::GGML_TYPE_F32, {dst_u.get(), 0}};
        step.up.out = {u_out.get(), 0};
        step.up.rows = ff;
        step.down = WeightView{quant::GGML_TYPE_F32, {dst_d.get(), 0}};
        step.act = {act_b.get(), 0};
        step.ids = {ids_b.get(), 0};
        step.weights = {wts_b.get(), 0};
        step.k = k;
        step.rule = RouteRule::softmax(false);
        step.slots = &es;
        step.scratch = &scratch;
        b.moe_step(step, {h_b.get(), 0}, {y_b.get(), 0}, nin, rows, {}, Dtype::f32);
        b.sync();

        fake.event_syncs = 0;
        fake.event_queries = 0;
        fake.not_ready_left = 3;
        b.wait(b.submit());
        require(fake.event_syncs.load() == 0 && fake.event_queries.load() == 4,
                "wait with an active expert ring polls event_query until ready");
        require(core_p->landed_fences() == 0, "a pull whose layer has no tier, which nothing lands for, has a fence");
        fake.not_ready_left = 0;
    }
    // A member's fence behind landed bytes is made on its own device, whichever device the calling thread used last, as a group's flush leaves the last member's.
    {
        FakeGroup g(2);
        for (int m = 0; m < 2; ++m) {
            GpuBackend<FakeApi>& own = *g.members[m];
            BufferPtr words = own.alloc(sizeof(uint64_t), Memory::host_coherent);
            const uint64_t landed = 1;
            *(uint64_t*)words->host_ptr() = landed;
            std::string refused;
            FakeApi::set_device(1 - m);
            try {
                own.wait_landed(*words, 0, landed);
                own.wait(own.submit());
            } catch (const std::exception& e) {
                refused = e.what();
            }
            require(refused.empty() && own.landed_fences() == 1, "member " + std::to_string(m) + "'s fence behind landed bytes was made on another device: " + refused);
        }
        FakeApi::set_device(0);
    }
    // A ring's fault, raised at the next read, empties the tier's record of the slots of every live state it served; a state whose buffer went, and one whose tier went before its buffer, are left alone.
    // Each pull that landings may serve has one fence behind its wait where an engine makes them, and none where the copy kernel does.
    for (const bool engine : {true, false}) {
        fake.engines = engine;
        auto core_p = make_core();
        fake.engines = true;
        const auto pulls = [] {
            std::lock_guard<std::mutex> lock(fake.ranges_m);
            return std::count_if(fake.issued.begin(), fake.issued.end(), [](const std::string& s) { return s.rfind("llmx_expert_pull", 0) == 0; });
        };
        const auto pulls_before = pulls();
        Backend& b = *core_p;
        const size_t nin = 32, ff = 32, ne = 2, slots = 2, rows = 1;
        const size_t stride = quant::row_bytes(quant::GGML_TYPE_F32, nin, ff), strides[3] = {stride, stride, stride};
        std::vector<uint8_t> host_e(ne * stride, 0);
        format::ReadQueue reads;
        const size_t frame = ExpertTier::whole_pages(ExpertShape(strides).end);
        const auto room = [=] { return std::optional<size_t>(4 * frame); };
        ExpertTier tier(frame, 4, 0, room, reads);
        auto gone = std::make_unique<ExpertTier>(frame, 4, 0, room, reads);
        BufferPtr dst = b.alloc(slots * stride, Memory::device), w_r = b.alloc(quant::row_bytes(quant::GGML_TYPE_F32, nin, ne), Memory::device);
        BufferPtr h_b = b.alloc(rows * nin * sizeof(float), Memory::device), y_b = b.alloc(rows * nin * sizeof(float), Memory::device);
        BufferPtr r_out = b.alloc(rows * ne * sizeof(float), Memory::device), g_out = b.alloc(rows * ff * sizeof(float), Memory::device);
        BufferPtr u_out = b.alloc(rows * ff * sizeof(float), Memory::device), act_b = b.alloc(rows * ff * sizeof(float), Memory::device);
        BufferPtr ids_b = b.alloc(rows * sizeof(uint32_t), Memory::device), wts_b = b.alloc(rows * sizeof(float), Memory::device);
        std::set<uintptr_t> before;
        {
            std::lock_guard<std::mutex> lock(fake.ranges_m);
            for (const auto& [at, block] : fake.pinned) before.insert(at);
        }
        // States 0 and 1 stay, 2's buffer goes, 3's tier goes while its buffer stays.
        ExpertSlots es[5]{};
        BufferPtr state[5];
        const auto serve = [&](int i) {
            ExpertTier& t = i == 3 ? *gone : tier;
            es[i].n_expert = ne, es[i].slots = slots;
            state[i] = b.alloc(es[i].words() * sizeof(uint32_t), Memory::device);
            es[i].state_owner = state[i], es[i].state = {state[i].get(), 0};
            for (int j = 0; j < 3; ++j) es[i].stack[j].dst = dst.get(), es[i].stack[j].host = host_e.data(), es[i].stack[j].stride = stride;
            es[i].tier = &t, es[i].tier_layer = t.add_layer(ne, slots, strides, {1, 0}, {});
            std::vector<RowRun> scratch;
            MoeStep step{};
            step.router.weight = WeightView{quant::GGML_TYPE_F32, {w_r.get(), 0}};
            step.router.out = {r_out.get(), 0};
            step.router.rows = ne;
            step.gate.weight = WeightView{quant::GGML_TYPE_F32, {dst.get(), 0}};
            step.gate.out = {g_out.get(), 0};
            step.gate.rows = ff;
            step.up.weight = WeightView{quant::GGML_TYPE_F32, {dst.get(), 0}};
            step.up.out = {u_out.get(), 0};
            step.up.rows = ff;
            step.down = WeightView{quant::GGML_TYPE_F32, {dst.get(), 0}};
            step.act = {act_b.get(), 0}, step.ids = {ids_b.get(), 0}, step.weights = {wts_b.get(), 0};
            step.k = 1;
            step.rule = RouteRule::softmax(false);
            step.slots = &es[i];
            step.scratch = &scratch;
            b.moe_step(step, {h_b.get(), 0}, {y_b.get(), 0}, nin, rows, {}, Dtype::f32);
            b.sync();
        };
        for (int i = 0; i < 4; ++i) serve(i);
        // A close whose lend the device refuses after its waves throws, with the waves read and the ring free, and the same close then runs whole: its wave, the pull and the lend.
        backend::ExpertLend close;
        const auto ran = [&](size_t from) {
            std::string names;
            for (size_t i = from; i < fake.issued.size(); ++i)
                for (const char* k : {"llmx_expert_keep", "llmx_expert_pull", "llmx_expert_lend"})
                    if (fake.issued[i].rfind(k, 0) == 0) names += std::string(k + 12) + " ";
            return names;
        };
        {
            close.slots = {1}, close.lists = {{0, {0}}}, close.need.words.assign(ne, 0), close.serial = tier.serial(0);
            size_t from = fake.issued.size();
            fake.refuse_kernel = "llmx_expert_lend";
            bool threw = false;
            try {
                b.expert_lend(es[0], close);
                (void)b.submit();
            } catch (const std::exception&) {
                threw = true;
            }
            fake.refuse_kernel = nullptr;
            require(threw && ran(from) == "keep pull ", "a close whose lend was refused did not throw after its waves: " + ran(from));
            b.sync();
            from = fake.issued.size();
            b.expert_lend(es[0], close);
            b.sync();
            require(ran(from) == "keep pull lend ", "a close after a refused one ran " + ran(from));
            require(tier.counts().stayed == 0, "a close's wave that took nothing moved an expert");
        }
        uint32_t* exchange = nullptr;
        {
            std::lock_guard<std::mutex> lock(fake.ranges_m);
            for (const auto& [at, block] : fake.pinned)
                if (!before.count(at) && block.first == ExpertRing::words(ExpertRing::kHalf) * sizeof(uint32_t)) {
                    require(!exchange, "the ring's exchange is not the one new host block of its size");
                    exchange = (uint32_t*)at;
                }
        }
        require(exchange != nullptr, "the cached steps made no ring exchange");
        const uint64_t pulled = uint64_t(pulls() - pulls_before);
        require(core_p->lands() && pulled >= 6 && core_p->landed_fences() == (engine ? pulled : 0), "the pulls of a ring that stages guesses, a close's two among them, do not each have one fence, or have one without an engine: " + std::to_string(core_p->landed_fences()) + " of " + std::to_string(pulled));
        state[2].reset();
        gone.reset();
        // A close that comes after a fault moves no expert and still records its lend, so the card's lists are the tier's; the fault is raised at the next read.
        const uint64_t met = b.faults();
        exchange[ExpertRing::kFault] = 1;
        require(b.faults() == met + 1, "a fault that stands on the device is not counted before a read meets it");
        // The server checks a pass's ticket on one thread while another records the device's next pass, so that check leaves the ring as it is (issue 3102).
        const size_t checked = fake.issued.size();
        std::string at_ticket;
        try { b.raise(b.last_ticket()); } catch (const std::exception& e) { at_ticket = e.what(); }
        require(at_ticket.empty() && exchange[ExpertRing::kFault] == 1 && ran(checked).empty(), "a check of a retired ticket emptied the ring of a device another thread may be recording on: " + at_ticket);
        const size_t faulted = fake.issued.size();
        b.expert_lend(es[0], close);
        (void)b.submit();
        require(ran(faulted) == "lend ", "a close after a fault ran " + ran(faulted));
        std::string fault;
        uint32_t word = 0;
        try {
            b.read(*state[0], 0, &word, sizeof(word));
        } catch (const std::exception& e) {
            fault = e.what();
        }
        require(fault.find("found its experts unread") != std::string::npos, "a ring's fault was not raised at the next read");
        b.raise(b.last_ticket());
        require(b.faults() == met + 1, "a fault that a read has thrown is counted " + std::to_string(b.faults() - met) + " times");
        require(b.clear_faults().empty(), "a ring with no fault standing gives the cause of one");
        exchange[ExpertRing::kFault] = 1;
        const std::string cause = b.clear_faults();
        require(cause.find("found its experts unread") != std::string::npos && b.faults() == met + 2 && b.clear_faults().empty(), "a ring emptied without a throw gives as the fault's cause: " + cause);
        for (uint32_t l = 0; l < 3; ++l)
            for (uint32_t e = 0; e < ne; ++e) require(l == 2 ? tier.seated(l, e) == 0u : !tier.seated(l, e), "a fault did not empty the record of a live state's slots, or emptied a gone state's");
        // A layer first served after the fault, in a pool that fault did not touch, keeps the experts its load seated.
        serve(4);
        for (uint32_t e = 0; e < ne; ++e) require(tier.seated(es[4].tier_layer, e) == 0u, "a fault emptied the slots of another pool's layer, first served after it");
    }
    // Packets in flight: behind a stream that reaches nothing the host issues at most half the runtime's ring and then waits on its oldest mark, with thousands of kernels queued, and issues the rest once the stream moves.
    {
        const size_t steps = 640, adds = 32, half = FakeApi::kStreamPackets / 2;
        fake.deferred = true;
        auto core_p = make_core();
        Backend& b = *core_p;
        BufferPtr x = b.alloc(64 * sizeof(float), Memory::device);
        b.sync();
        const size_t before = fake.issued.size();
        fake.held_at = 0;
        fake.held = true;
        for (size_t i = 0; i < steps; ++i) {
            for (size_t k = 0; k < adds; ++k) b.add({x.get(), 0}, {x.get(), 0}, 64);
            (void)b.submit();
        }
        b.sync();
        const size_t ahead = fake.held_at - before;
        std::printf("  packets in flight: the host waited %zu kernels ahead\n", fake.held_at ? ahead : 0);
        require(fake.held_at && ahead <= half && ahead >= half * 3 / 4, "a host " + std::to_string(steps * adds) + " kernels ahead of a stream that reaches nothing waits between three eighths and half of the ring ahead");
        require(fake.issued.size() - before == steps * adds, "every kernel is issued once the stream moves");
        core_p.reset();
        fake.held = false;
        fake.deferred = false;
    }
    // A pass of 128- or 256-wide heads prices the per-row kernel's turns and no chunk-kernel parts, so its attention scratch stops growing with the rows past the prompt tile (issue 2092); 64-wide heads keep every row's chunks.
    {
        auto core_p = make_core();
        Backend& b = *core_p;
        const auto attention = [&](size_t rows, size_t dim) {
            backend::PassWidths w;
            w.rows = rows, w.heads = 16, w.head_dim = dim, w.context = 4096;
            const size_t none = b.scratch_bytes(w);
            w.dense_attention = true;
            return b.scratch_bytes(w) - none;
        };
        const auto chunks = [](size_t rows, size_t dim) { return rows * 16 * 16 * (dim + 2) * sizeof(float); };
        for (const size_t dim : {size_t(128), size_t(256)})
            require(attention(2048, dim) == attention(512, dim) && attention(2048, dim) < chunks(512, dim),
                    "a 2048-row pass of " + std::to_string(dim) + "-wide heads prices the attention of a 512-row one, no chunk-kernel parts: " + std::to_string(attention(2048, dim)) + " bytes");
        require(attention(2048, 64) >= chunks(2048, 64), "a pass of 64-wide heads prices every row's chunks");
        backend::PassWidths tw;
        tw.rows = 2048, tw.heads = 16, tw.head_dim = 256, tw.context = 4096;
        const size_t plain = b.scratch_bytes(tw);
        tw.dense_attention = tw.attention_terms = true;
        require(b.scratch_bytes(tw) - plain >= chunks(2048, 256), "attention with terms still prices every row's 16 parts");
    }
    // A pass of tiled and short views, windowed or not and with replies or not, runs in the scratch reserve_scratch priced and allocates nothing more (issue 2092).
    for (const bool windowed : {false, true})
        for (const size_t replies : {size_t(0), size_t(40)}) {
            auto core_p = make_core();
            Backend& b = *core_p;
            const int n_head = 4, n_head_kv = 2, dim = 256;
            const size_t rows = 64 + 40, qfloats = rows * n_head * dim;
            std::unique_ptr<KVStorage> kv = b.kv_alloc(1, n_head_kv, dim, 4 * kBlockTokens, KVType::f16, KVType::f16, {}, {}, {});
            const int32_t ba[1] = {0}, bb[1] = {1}, bc[1] = {2};
            BufferPtr q = b.alloc(qfloats * sizeof(float), Memory::device), o = b.alloc(qfloats * sizeof(float), Memory::device);
            const KVView wr[3] = {{kv.get(), ba, 1, 0, 64}, {kv.get(), bb, 1, 0, 50}, {kv.get(), bc, 1, 0, 50}};
            BufferPtr fill = b.alloc((64 + 100) * n_head_kv * dim * sizeof(float), Memory::device);
            b.kv_write(0, wr, 3, {fill.get(), 0}, {fill.get(), 0}, {});
            KVView at[3] = {{kv.get(), ba, 1, 0, 64, 64}, {kv.get(), bb, 1, 30, 20, 20}, {kv.get(), bc, 1, 30, 20, 20}};
            if (windowed) at[1].window = at[2].window = 8;
            backend::PassWidths w;
            w.rows = rows, w.reply_rows = replies, w.heads = n_head, w.head_dim = dim, w.context = 64, w.dense_attention = true;
            b.reserve_scratch(w);
            const KVView one{kv.get(), bb, 1, 30, 1, 1};
            b.attention({q.get(), 0}, 0, &one, 1, {o.get(), 0}, n_head, n_head_kv, dim);
            b.wait(b.submit());
            const long made = fake.mallocs;
            b.attention({q.get(), 0}, 0, at, 3, {o.get(), 0}, n_head, n_head_kv, dim);
            b.wait(b.submit());
            require(fake.mallocs == made, std::string("tiled and short views") + (windowed ? " under a window" : "") + (replies ? " with replies" : "") + " allocate nothing past the priced scratch");
        }
    // A dense decode attention's grid (docs/src/backends-gpu.md): a module without the symbol takes every split in x, one with it takes the splits in y and the heads in z up to 2048 tokens, where a split is one chunk, and in x beyond.
    for (const bool across : {false, true}) {
        const size_t heads = 4, blocks = 5000 / kBlockTokens + 1;
        std::vector<int32_t> ids(blocks);
        std::iota(ids.begin(), ids.end(), 0);
        for (const size_t dim : {size_t(128), size_t(256)}) {
            // A backend a width: the partials' room a narrower width left holds one row of the wider, whose rows then take a launch each.
            fake.across = across;
            auto core_p = make_core();
            fake.across = false;
            Backend& b = *core_p;
            std::unique_ptr<KVStorage> kv = b.kv_alloc(1, 2, dim, blocks * kBlockTokens, KVType::f16, KVType::f16, {}, {}, {});
            BufferPtr q = b.alloc(2 * heads * dim * sizeof(float), Memory::device), o = b.alloc(2 * heads * dim * sizeof(float), Memory::device);
            // One row at the last position backs every block the views below read.
            BufferPtr row = b.alloc(2 * dim * sizeof(float), Memory::device);
            const KVView last{kv.get(), ids.data(), blocks, 4999, 1};
            b.kv_write(0, &last, 1, {row.get(), 0}, {row.get(), 0}, {});
            b.wait(b.submit());
            for (const size_t len : {size_t(20), size_t(2048), size_t(2049), size_t(5000)}) {
                const unsigned splits = (unsigned)std::min<size_t>(64, (len + 31) / 32), rows = 2, all = rows * (unsigned)heads;
                const size_t used = (len + kBlockTokens - 1) / kBlockTokens;
                const KVView at[2] = {{kv.get(), ids.data(), used, len - 1, 1}, {kv.get(), ids.data(), 1, 9, 1}};
                fake.watched.clear();
                fake.watching = true;
                b.attention({q.get(), 0}, 0, at, 2, {o.get(), 0}, (int)heads, 2, (int)dim);
                b.wait(b.submit());
                fake.watching = false;
                const std::array<unsigned, 3> want = !across ? std::array<unsigned, 3>{all * splits, 1, 1} : len > 2048 ? std::array<unsigned, 3>{all, splits, 1} : std::array<unsigned, 3>{1, splits, all};
                size_t found = 0, right = 0;
                for (const GroupLaunch& l : fake.watched)
                    if (l.name == (dim == 256 ? "llmx_attention_vec256" : "llmx_attention_vec")) ++found, right += std::array<unsigned, 3>{l.blocks, l.rows, l.deep} == want;
                require(found == 1 && right == 1, std::string("a module ") + (across ? "with" : "without") + " the splits in y launches " + std::to_string(len) + " tokens of " + std::to_string(dim) + "-wide heads as one grid of " +
                                                      std::to_string(want[0]) + " by " + std::to_string(want[1]) + " by " + std::to_string(want[2]));
            }
        }
    }
    none_outside();
    return failures ? 1 : 0;
}
