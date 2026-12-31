#pragma once
// The GPU backend's host core (docs/src/backends-gpu.md), a class template over a vendor's Api: one stream a device, every op an asynchronous launch on it, a ticket an event recorded on the stream.
// The host never waits inside a pass: it waits only where a caller asks for a ticket, a read, or a ring of host memory it reuses; each vendor's translation unit instantiates it once (rocm/rocm_backend.cpp, cuda/cuda_backend.cpp).
#include "backends/backend.hpp"
#include "backends/device_profile.hpp"
#include "backends/expert_ring.hpp"
#include "backends/gpu/copy_ring.hpp"
#include "backends/gpu/gpu_backend.hpp"
#include "backends/gpu/kernel_ids.hpp"
#include "backends/gpu/kernel_table.hpp"
#include "backends/kernel_plan.hpp"
#include "backends/gpu/kernels/shapes.h"
#include "backends/kv_storage.hpp"
#include "backends/op_checks.hpp"
#include "core/host_memory.hpp"
#include "core/job_threads.hpp"
#include "core/nap.hpp"
#include "core/notes.hpp"
#include "format/weight_scales.hpp"
#include "quant/model_formats.hpp"
#include "quant/types.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <iterator>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace backend {
namespace {

constexpr size_t kGridY = 65535;          // a launch's grid height: HIP refuses a gridDimY over 65536 and CUDA one over 65535
constexpr unsigned kGridTimeoutMs = 30000;  // how long a grid barrier waits before it opens and fails the backend (kernels/port.h, grid_check), the sums' timeout
constexpr size_t kSparsePhasedFill = 2;   // blocks a compute unit a phased sparse launch keeps before more heads share a block, twice that for 8 (docs/DEVICE-TUNING.md)
constexpr size_t kBlockTokens = 64;        // tokens a KV block holds
// kernels/f32_attention_tile.h reads a tile's tokens, 2048 / DIM and so 32 for a head 64 wide, from one block.
static_assert(kBlockTokens % 32 == 0, "a prompt tile reads one KV block");
constexpr size_t kRawIndexRows = 16, kRawIndexThreads = 256;   // llmx_raw_index_scores' rows a block and its threads (kernels/f32.gpu)
constexpr size_t kIndexTileRows = 16, kIndexTilePositions = 32, kIndexTileThreads = 128, kIndexTileFixed = 16 * 32 * 4;   // llmx_indexer_scores_tile's tile and its static shared bytes (kernels/f32.gpu)
// The few-row sparse pair's tile width and its heads a block, 16 at most and 2 at least: 2 heads of 16 lanes keep a block a wave of the narrowest devices (kernels/f32_sparse_scores.h, LLMX_SPARSE_FEW).
constexpr size_t kSparseFewWide = 16, kSparseFewMost = 16, kSparseFewLeast = 2;
constexpr size_t kSparseFewTwoPerUnit = 3;   // one-column blocks a compute unit from which the few-row values kernel takes two columns a lane (sparse_few_two)
constexpr size_t kEvents = 1024;           // tickets in flight before a submission waits for the oldest
constexpr int64_t kWaitSpin = 50, kWaitNap = 30, kWaitMargin = 150;   // us: a host wait's first yields, its longest nap, and the least half-width of the window around its predicted end (wait_nap)
constexpr size_t kArgBytes = size_t(1) << 20, kStageBytes = size_t(16) << 20;
constexpr size_t kGroupSignalBytes = 12288;  // a group member's signal block before its staging (kernels/group.h, GroupSignal)

} // namespace
} // namespace backend

#include "backends/gpu/host_words.hpp"

namespace backend {
namespace {

// What a tensor group's first member keeps of the group's probes: the fast transports whose probes passed, why the others failed, and each fast sum's transport and form by its size, timed for passes of up to `timed` floats (timed_rows).
struct GroupPath {
    std::vector<GroupTransport> transports;   // peer writes before host writes; none for the conservative path
    std::string why;
    bool copies = false;   // host writes also time copies, whose own probe passed
    size_t timed = 0;
    std::map<size_t, GpuSumPick> forms;   // from each timed size up, the pick that won there; below the least, the one-shot of that pick's transport
};

// A transport as one bit of a set of them.
inline unsigned transport_bit(GroupTransport t) { return 1u << (unsigned)t; }

template <class Api> class GpuCollective;
template <class Api> class GpuHandoff;

// A backend's device kernel set (AGENTS.md, Device kernel sets) as the core reaches it, Api::KernelSet: its code objects and its launches; this one is a backend without a set, whose work stays on the generic kernels.
struct NoKernelSet {
    static constexpr const unsigned char* tile_module = nullptr;
    static constexpr const unsigned char* set_module = nullptr;
    template <class B, class... A>
    static bool q4k_tile8(B&, A&&...) { return false; }
    template <class B, class... A>
    static bool q8_tile8(B&, A&&...) { return false; }
};

// A kernel's arguments by value, packed at their natural alignments as the kernel's argument segment lays them out, so a launch can be held and issued later.
// The base of a call struct holding no device pointers; any other struct argument holds some, and its kernel takes the seen slots (kernels/port.h, LLMX_SEEN).
struct NoPointers {};
template <class T>
constexpr bool holds_pointers = std::is_class_v<T> && !std::is_base_of_v<NoPointers, T>;

struct Args {
    static constexpr size_t kBytes = 1024;
    alignas(16) uint8_t bytes[kBytes];
    size_t size = 0;
    bool named = false;   // a struct argument holds device pointers, so the kernel takes the seen slots (kernels/port.h, LLMX_SEEN)
    template <class... A>
    explicit Args(const A&... a) { (put(a), ...); }
    template <class T>
    void put(const T& v) {
        static_assert(std::is_trivially_copyable_v<T>, "a kernel argument is copied by its bytes");
        named = named || holds_pointers<T>;
        const size_t at = (size + alignof(T) - 1) / alignof(T) * alignof(T);
        if (at + sizeof(T) > kBytes) throw std::logic_error("gpu: kernel arguments past their buffer");
        // The gap an alignment leaves is zeroed, since a run's key is its kernels' argument bytes (Runs) and stale bytes there made one run read as new.
        std::memset(bytes + size, 0, at - size);
        size = at;
        std::memcpy(bytes + size, &v, sizeof(T));
        size += sizeof(T);
    }
};

} // namespace
} // namespace backend

#include "backends/gpu/fences.hpp"
#include "backends/gpu/device_memory.hpp"
#include "backends/gpu/host_ring.hpp"

namespace backend {
namespace {

template <class Api>
const GpuBuffer<Api>& as_gpu(const Buffer& b) {
    const auto* r = dynamic_cast<const GpuBuffer<Api>*>(&b);
    if (!r) throw std::runtime_error(Api::prefix + "a buffer of another backend");
    return *r;
}

// KV blocks on the device, kept and grown by BlockKVStorage; an old buffer a growth copied from is dropped, its memory kept until the copies retire (Graves).
template <class Api>
class GpuKVStorage final : public BlockKVStorage {
public:
    GpuKVStorage(GpuBackend<Api>& owner, const std::vector<KVShape>& shapes, size_t max_tokens, KVType kt, KVType vt,
                  const std::vector<size_t>& auxiliary_widths, const std::vector<AuxiliaryPool>& auxiliary_pools);
private:
    std::vector<BufferPtr> alloc_values(const std::vector<size_t>& bytes, const std::vector<BufferPtr>& keys) override;
    void retire(const BufferPtr& old) override;
};

template <class Api>
class GpuBackend final : public Backend, public GpuTestHooks {
    friend typename Api::KernelSet;

public:
    // With `timing` (make_backend's diagnostics), flush times each kernel, copy and fill for kernel_times.
    GpuBackend(int index, bool timing) : dev_(Api::device(index)), timing_(timing) {
        graves_->tickets = &tickets_;
        long_waits.device = held_queues.device = ordinal();
        graves_->card = ordinal();
        Api::check(Api::set_device(index), "set_device");
        // The streams in the order docs/ROCM.md, Streams gives, so that each takes the hardware queue that order counts on.
        open_stream(stream_);
        if constexpr (Api::lands) (void)land_.ring.open(dev_, false, stream_);
        graves_->stream = stream_;
        graves_->flush = [this]() noexcept { flush_quiet(); };
        graves_->await = [this](Ticket t) noexcept { wait(t); };
        Api::check(Api::host_malloc((void**)&fault_, 5 * sizeof(uint64_t), true), "host_malloc");
        *fault_ = 0;
        timeouts_ = reinterpret_cast<uint64_t*>(fault_) + 1;
        timeouts_[0] = timeouts_[1] = 0;
        for (auto* set : {&events_, &starts_})
            for (auto& e : *set) Api::check(Api::event_create(&e, true), "event_create");
        // A device whose architecture the build left out finds no code object in the modules.
        const typename Api::Error loaded = Api::module_load(&module_, Api::f32_module);
        if (Api::no_binary(loaded))
            throw std::runtime_error(Api::prefix + "this build has no kernels for " + dev_.arch + ": rebuild with it in " + Api::arch_option + " (docs/BUILD.md)");
        Api::check(loaded, "module_load");
        Api::check(Api::module_load(&int16_module_, Api::int16_module), "module_load");
        // The dot module loads only where the build compiled it for this device: that is the capability flag, read from the code object rather than from the device's name.
        dev_.caps.integer_dot = Api::module_load(&dot_module_, Api::int16_dot_module) == Api::kSuccess;
        if (!dev_.caps.integer_dot) dot_module_ = nullptr;
        // The 64-lane module loads only where the build compiled it for this device (gfx12); elsewhere its kernels come from the f32 module.
        if (Api::module_load(&wave64_module_, Api::wave64_module) != Api::kSuccess) wave64_module_ = nullptr;
        // The 256-wide tile's assembly loads on gfx906 without xnack alone; every other device runs its twin, llmx_attention_tile256_h.
        if (Api::module_load(&tile_module_, Api::KernelSet::tile_module) != Api::kSuccess) tile_module_ = nullptr;
        // The gfx906 kernel set, which runs by default where it loads (--kernels generic keeps to the generic kernels), loads on gfx906 without xnack alone.
        if (Api::module_load(&set_module_, Api::KernelSet::set_module) != Api::kSuccess) set_module_ = nullptr;
        // The softmax router's builds, on every ROCm target and never on CUDA; after the modules above, so that they load where they did without it.
        if (Api::route_module) Api::check(Api::module_load(&route_module_, Api::route_module), "module_load");
        // The fused step's builds of two types, on gfx906 alone; after the modules above, for the same reason.
        if (Api::module_load(&step_pair_module_, Api::step_pair_module) != Api::kSuccess) step_pair_module_ = nullptr;
        // The row builds of a fixed cluster, which load where the dot module does; behind the others for the same reason.
        if (dot_module_ && Api::columns_module) Api::check(Api::module_load(&columns_module_, Api::columns_module), "module_load");
        grid_guards();
        void* across = nullptr;
        size_t across_bytes = 0;
        splits_across_ = Api::module_global(&across, &across_bytes, module_, "llmx_splits_across") == Api::kSuccess;
        dev_.profile = profile_for(dev_.caps);
        const auto module_of = [this](Home h) {
            return h == Home::f32 ? module_ : h == Home::int16 ? int16_module_ : h == Home::either ? (dot_module_ ? dot_module_ : int16_module_) : h == Home::dot ? dot_module_ :
                   h == Home::wave64 ? (wave64_module_ ? wave64_module_ : module_) : h == Home::tile ? tile_module_ : h == Home::route ? route_module_ : h == Home::step_pair ? step_pair_module_ : h == Home::columns ? columns_module_ : set_module_;
        };
        for (const KernelRow& r : kKernelRows) {
            const typename Api::Module m = module_of(r.home);
            if (!m || ((r.flags & kWave64) && dev_.caps.subgroup_size != 64) || ((r.flags & kDot4) && !dev_.caps.integer_dot && !Api::dot4_everywhere)) continue;
            const typename Api::Error found = Api::module_function(&kernels_[r.id], m, r.name);
            if (found != Api::kSuccess && (r.flags & kOptional)) {
                kernels_[r.id] = {};
                continue;
            }
            if (found != Api::kSuccess) Api::check(found, (std::string("module_function ") + r.name).c_str());
        }
        plan_rows();
        // Before the backend's own device memory: the runtime packs small allocations into a block, and one the pass block left part free hides them from the reading (docs/src/backends-gpu.md, Memory).
        probe_memory();
        for (size_t s = 0; s < kRingSlots; ++s) {
            args_.slots[s] = std::make_shared<GpuBuffer<Api>>(kArgBytes, true, graves_);
            stage_.slots[s] = std::make_shared<GpuBuffer<Api>>(kStageBytes, true, graves_);
        }
        if constexpr (Api::lands)
            if (!land_.ring) open_by_kernel(land_, false);
        if (Api::early_copies || Api::holds_copies(dev_))
            for (const bool to_host : {false, true}) copy_groups_[to_host] = CopyRing<Api>::copy_waves(Api::link_rate(dev_), to_host);
        host_ring_ = std::make_unique<HostRing<Api>>(graves_);
        beside_ring_ = std::make_unique<HostRing<Api>>(graves_);
        host_ring_->first = beside_ring_.get();
        if (timing_) {
            gate_ = std::make_shared<GpuBuffer<Api>>(sizeof(uint64_t), true, graves_, true);
            host_store(static_cast<uint64_t*>(as_gpu<Api>(*gate_).data()), uint64_t{0});
        }
        pass_.buffer = std::make_shared<GpuBuffer<Api>>(kArgBytes, false, graves_);
        // Unknown sharing keeps the deadline armed for good; a device that says is read again once a second (docs/src/backends-gpu.md, Grid barrier deadline).
        // A device shared from the start is said by whoever opened it (check_shared).
        const std::optional<DeviceUse> use = Api::other_use(dev_);
        share_ = !use || use->processes;
        if (share_) arm(true, false), Api::check(Api::stream_sync(stream_), "stream_sync");
        if (look_at_holds() || use)
            graves_->watch = [this, says = use.has_value()]() noexcept {
                look_at_holds();
                int was = share_.load(std::memory_order_relaxed);
                if (says && !(was & kShareInjected)) {
                    const std::optional<DeviceUse> now = Api::other_use(dev_);
                    share_.compare_exchange_strong(was, !now || now->processes, std::memory_order_relaxed);
                }
            };
        graves_->thread = std::thread([g = graves_.get(), index] { g->run(index); });
    }
    ~GpuBackend() override {
        try { flush(); } catch (const std::exception&) {}
        (void)Api::set_device(dev_.index);
        watch_copies();
        sync_stream<Api>(stream_);
        for (typename Api::Stream s : {host_stream_, beside_stream_, copy_stream_})
            if (s) sync_stream<Api>(s);
        // The streams may wait on words the ring's threads store, so it stops only once they drained.
        // The main ring's jobs may wait on the beside ring's, which drains first.
        if (beside_ring_) beside_ring_->stop();
        if (host_ring_) host_ring_->stop();
        // The expert ring's reader looks after the copies until it ends, so they close behind it.
        ring_.reset();
        for (Copies* c : {&land_, &back_}) {
            std::vector<Landing> gone;
            const std::lock_guard<std::mutex> lock(c->m);
            c->closed = true;
            if constexpr (Api::lands) {
                c->ring.leave_all(false);
                // A copy engine's copy that outlives its wait keeps the slots and signals it may still touch.
                const bool ended = c->ring.ended(std::chrono::seconds(1));
                if (!ended) core::note("%sa copy engine's copies failed or did not end within 1 s of the backend's end; their value slots and signals stay", Api::prefix.c_str());
                // A call is asked about by its signal, so none stays listed past the signals, and whoever still holds one is told how it ended.
                (void)sweep_copies(*c, gone);
                fail_copies(*c, !ended);
                c->ring.close(ended);
            }
        }
        for (auto* s : {&beside_stream_, &copy_stream_})
            if (*s) (void)Api::stream_destroy(*s), *s = nullptr;
        {
            std::lock_guard<std::mutex> lock(graves_->m);
            graves_->tickets = nullptr;
            graves_->stream = nullptr;
            graves_->beside = nullptr;
            graves_->flush = nullptr;
            graves_->await = nullptr;
            graves_->watch = nullptr;
            graves_->stop = true;
            graves_->wake.notify_all();
        }
        if (graves_->thread.joinable()) graves_->thread.join();
        parts_ = {};
        sparse_ = {};
        moe_out_ = {};
        step_twin_ = {};
        moe_tab_ = {};
        moe_group_ = {};
        hc_scratch_ = {};
        hc_part_ = {};
        twin_ = {};
        staged_ = {};
        partials_ = {};
        scores_ = {};
        topk_work_ = {};
        select_state_ = {};
        argmax_parts_ = {};
        args_ = {};
        stage_ = {};
        host_ring_.reset();
        beside_ring_.reset();
        pass_ = {};
        uploads_ = {};
        const Fenced fenced;
        if constexpr (Api::kRunGraphs) {
            for (const Run& r : runs_) destroy_run<Api>(r.exec);
            for (void* x : retired_runs_) destroy_run<Api>(x);
        }
        if (module_) (void)Api::module_unload(module_);
        if (int16_module_) (void)Api::module_unload(int16_module_);
        if (dot_module_) (void)Api::module_unload(dot_module_);
        if (wave64_module_) (void)Api::module_unload(wave64_module_);
        if (tile_module_) (void)Api::module_unload(tile_module_);
        if (set_module_) (void)Api::module_unload(set_module_);
        if (route_module_) (void)Api::module_unload(route_module_);
        if (step_pair_module_) (void)Api::module_unload(step_pair_module_);
        if (columns_module_) (void)Api::module_unload(columns_module_);
        for (auto e : events_) if (e) (void)Api::event_destroy(e);
        for (auto e : starts_) if (e) (void)Api::event_destroy(e);
        for (auto e : marks_) if (e) (void)Api::event_destroy(e);
        for (auto e : timed_events_) (void)Api::event_destroy(e);
        if (host_stream_) (void)Api::stream_destroy(host_stream_), host_stream_ = nullptr;
        if (fork_) (void)Api::event_destroy(fork_);
        if (landed_) (void)Api::event_destroy(landed_);
        if (stream_) (void)Api::stream_destroy(stream_), stream_ = nullptr;
        if (fault_) free_memory<Api>(fault_, Grave::host);
    }

    // The device and its driver, not the index or PCI address: cards of one device and driver give the same bits, so a history continues on whichever of them holds its member.
    // --numerics relaxed sums in another order, so its histories are its own.
    std::string identity() const override { return Api::name + std::string(" ") + dev_.caps.device + "; " + dev_.caps.driver + (relaxed_ ? "; relaxed numerics" : ""); }
    size_t prompt_rows(size_t width, size_t stages) const override {
        if (stages > 1 && dev_.profile.prompt_rows_staged) return dev_.profile.prompt_rows_staged;
        return width >= 4 && dev_.profile.prompt_rows_wide ? dev_.profile.prompt_rows_wide : dev_.profile.prompt_rows;
    }
    // A split of several stages cuts its own slices (SlicePeriods), so only a single stage names a wider pass.
    size_t prompt_rows_most(size_t, size_t stages) const override { return stages > 1 ? 0 : dev_.profile.prompt_rows_most; }
    // The card as the device list names it, for messages.
    std::string ordinal() const { return Api::name + std::string(":") + std::to_string(dev_.index); }
    std::string pci_root() const override { return dev_.pci_root; }
    void set_threads(int) override {}
    int threads_available() const override { return 0; }
    // The recorded graves are freed first, so a reading after sync() counts dropped memory as free.
    std::optional<size_t> memory_available() const override {
        graves_->settle();
        std::optional<size_t> free = memory_free();
        if (free) graves_->counted(*free);
        return free;
    }
    // The device's free memory as the driver counts it now, without waiting for dropped memory or for the count of memory just freed.
    std::optional<size_t> memory_free() const {
        size_t free = 0, total = 0;
        if (Api::set_device(dev_.index) != Api::kSuccess || Api::mem_info(&free, &total) != Api::kSuccess) return std::nullopt;
        return free;
    }
    std::optional<size_t> memory_total() const override {
        size_t free = 0, total = 0;
        if (Api::set_device(dev_.index) != Api::kSuccess || Api::mem_info(&free, &total) != Api::kSuccess) return std::nullopt;
        return total;
    }
    bool memory_counts_others() const override { return Api::counts_others; }
    // Each buffer as hipMalloc takes it (alloc_bytes), so a weight's fit counts its pages, a matrix a load repacks at its layout's bytes (repack_matrix).
    size_t resident_bytes(uint32_t type, size_t nin, size_t rows, size_t bytes, bool, bool repack = false, MatrixReader reader = MatrixReader::product) const override {
        const uint8_t id = repack ? layout_of(repack_layout(type, nin, rows, reader)) : 0;
        if (id == kCopyBF16) return size_add(alloc_bytes(bytes), alloc_bytes(size_mul(size_mul(nin, rows), 2)));
        if (id == kCopyQ8T) return size_add(alloc_bytes(bytes), alloc_bytes(bytes));
        return id ? alloc_bytes(layout_bytes(id, nin, rows)) : allocation_bytes(bytes);
    }
    // A plan's choice with its rule id, the op times kRuleRows plus the row's place plus one, 0 the family: a launch of the row's kernels names it (launch, rule_of).
    struct Ruled : gpu_plan::Choice {
        gpu_plan::RuleId id = 0;
    };
    // The repack table's row for a marked matrix of an int8 run that keeps copies, live where a live row of another table reads its layout (plan_rows); no row keeps the file's rows.
    // It counts nothing, as a fit's estimate asks it too: repack_matrix counts the row once it schedules the repack.
    gpu_plan::Choice repack_layout(uint32_t type, size_t nin, size_t rows, MatrixReader reader) const;
private:
    Dtype run_dtype_ = Dtype::f16;   // set_run_dtype's, which repack_layout reads
    bool copies_ = true;
    size_t repack_budget_ = SIZE_MAX, repack_used_ = 0;
public:
    // A load's repack of a whole product matrix in place, once its rows are whole: at once for a written matrix, or at the write that completes a streamed upload (wrote).
    // A host buffer or a matrix sharing its buffer keeps the file's rows, and so does a device out of memory at the pack.
    size_t repack_extra_bytes(uint8_t id, size_t nin, size_t rows, size_t file_bytes) const;
    size_t repack_peak_bytes(uint8_t id, size_t nin, size_t rows, size_t file_bytes) const;
    bool repack_matrix(WeightView weight, size_t nin, size_t rows, MatrixReader reader = MatrixReader::product) override;
    bool repack_experts(WeightView first, WeightView second, size_t nin, size_t rows, size_t experts, size_t picks) override;
    // The pack of a marked matrix's whole file rows on the same stream as their upload: the records go to fresh memory and take the buffer's place, the file's rows freed behind the pack.
    bool pack_matrix(GpuBuffer<Api>& b);
    // Whether the device has `peak` bytes beside what a pass keeps, always so for a load without a repack budget.
    bool headroom(size_t peak) {
        if (repack_budget_ == SIZE_MAX) return true;
        const auto fits = [&](const std::optional<size_t>& free) { return !free || *free >= size_add(peak, size_add(memory_kept(*free), graves_->peak_drop())); };
        // Dropped rows not freed yet can only make a device look short (Graves::made, peak_drop), so only one that does waits for them, and only one still short then waits for the driver's count.
        if (fits(memory_free())) return true;
        graves_->settle();
        return fits(memory_free()) || fits(memory_available());
    }
    // The BF16 copy of a marked F32 matrix beside its rows, on the stream after their upload, under a ticket of its own that exact_half reads before the flag; no host wait.
    bool copy_q8_tile(GpuBuffer<Api>& b, const Ruled& rule);
    const uint8_t* q8_tile_of(const WeightView& weight, size_t nin, size_t nout) const;
    bool copy_half(GpuBuffer<Api>& b, const Ruled& rule) {
        const size_t n = size_mul(b.layout_rows, b.layout_nin);
        try {
            Api::check(Api::set_device(dev_.index), "set_device");
            b.half = std::make_shared<GpuBuffer<Api>>(size_mul(n, 2), false, graves_, false, 0);
            b.half_flag = alloc(4, Memory::host_coherent);
        } catch (const DeviceOutOfMemory&) {
            b.half.reset(), b.half_flag.reset();
            return fell_back(Fallback::copy_memory, [&] { return std::to_string(b.layout_rows) + " x " + std::to_string(b.layout_nin) + " F32 matrix keeps no BF16 copy: no memory for it"; }), false;
        }
        launch(rule, kPackBF16Exact, (unsigned)((n + kThreads - 1) / kThreads), 1,
               Args((const unsigned*)b.data(), (unsigned short*)as_gpu<Api>(*b.half).data(), (unsigned long long)n, (unsigned*)as_gpu<Api>(*b.half_flag).device_ptr()));
        b.half_ticket = record();
        return true;
    }
    // A marked F32 matrix's BF16 copy once its pack's ticket is done and the flag read every value exact, else null; a value with low bits drops the copy for good.
    const uint8_t* exact_half(const WeightView& w) {
        if (w.type != quant::GGML_TYPE_F32 || !w.data.buffer || w.data.offset) return nullptr;
        GpuBuffer<Api>& b = const_cast<GpuBuffer<Api>&>(as_gpu<Api>(*w.data.buffer));
        if (!b.half) return nullptr;
        if (!b.half_exact) {
            if (!done(b.half_ticket)) return nullptr;
            b.half_exact = *(volatile const unsigned*)as_gpu<Api>(*b.half_flag).data() ? 2 : 1;
            b.half_flag.reset();
            if (b.half_exact == 2) b.half.reset();
        }
        return b.half ? (const uint8_t*)as_gpu<Api>(*b.half).data() : nullptr;
    }
    // A write's bytes counted toward a weight's whole rows; the write that completes a matrix marked for repack packs it.
    void wrote(const GpuBuffer<Api>& d, size_t off, size_t bytes) {
        GpuBuffer<Api>& b = const_cast<GpuBuffer<Api>&>(d);
        if (!b.tracks) return;
        b.note_write(off, bytes);
        if (b.pending && !b.tracks) pack_matrix(b);
    }
    size_t allocation_bytes(size_t bytes) const override { return alloc_bytes(bytes); }
    size_t scratch_bytes(const PassWidths& w) const override {
        size_t n = 0;
        for (size_t b : scratch_sizes(w)) n = size_add(n, alloc_bytes(b));
        return n;
    }
    // Each scratch buffer made at its priced size before the first pass, so no pass grows one and none waits in the graves beside its successor.
    void reserve_scratch(const PassWidths& w) override {
        const ScratchSizes z = scratch_sizes(w);
        for (size_t i = 0; i < z.size(); ++i) {
            BufferPtr& b = *scratch_buffer(i);
            if (z[i] && (!b || b->size() < z[i])) b = alloc(z[i], Memory::device);
        }
    }
    // The runtime's private scratch for the kernels that spill, a group's signal block, and the graph execs its runs have yet to build (runs).
    // The device's free memory lacks the built ones already.
    size_t memory_kept(size_t) const override { return size_add(size_add(driver_scratch_, alloc_bytes(kGroupSignalBytes)), Api::kRunGraphs ? (kRuns - runs_.size()) * kRunBytes : 0); }
    // Host-visible buffers are pinned host memory (GpuBuffer).
    bool visible_on_host() const override { return true; }
    std::unique_ptr<Collective> join(const std::vector<Backend*>& members, size_t rows, size_t width, bool conv_reads = false) override;
    std::vector<size_t> member_order(const std::vector<Backend*>& devices, size_t width, size_t rows, size_t summed) override;
    bool times_groups() const override { return true; }
    std::unique_ptr<Handoff> handoff(const std::vector<Backend*>& readers) override;
    // A member's partial rows beside two parity halves of a device slot a member for each transport its timed groups picked (GpuCollective<Api>), the staging or the slots pulls copy into, and two draw slots under peer writes.
    // Before any group of this device is timed, peer writes' alone.
    size_t collective_bytes_per_row(size_t members, size_t width) const override {
        if (!members) return 0;
        const unsigned by = summed_by_ ? summed_by_ : transport_bit(GroupTransport::peer_writes);
        size_t slots = 1;
        for (const GroupTransport t : {GroupTransport::peer_writes, GroupTransport::host_writes, GroupTransport::pulls})
            if (by & transport_bit(t)) slots += 2 * members + 2 * (t == GroupTransport::peer_writes);
        return size_mul(slots, size_mul(width, sizeof(float)));
    }
    bool supports_type(uint32_t type) const override { return type_kernels(type) != nullptr; }
    bool implements(Op op) const override {
        return op == Op::norm_rope_partial || op == Op::sigmoid_mul || op == Op::gated_rms_norm || op == Op::causal_conv_silu ||
               op == Op::gated_delta_rule || op == Op::routed_experts || op == Op::group_rms_norm || op == Op::silu_scaled || op == Op::mix_streams ||
               op == Op::inject_streams || op == Op::signed_sqrt_gate || op == Op::depthwise_conv || op == Op::select_kv || op == Op::sparse_attention || op == Op::argmax_rows || op == Op::embed_ids ||
               op == Op::hc_coeffs || op == Op::hc_collapse_norm || op == Op::hc_expand || op == Op::sparse_attention_sink || op == Op::topk_rows ||
               op == Op::candidate_blocks || op == Op::compress_pool || op == Op::indexer_scores || op == Op::model_format_qdq || op == Op::model_format_pack || op == Op::pool_write ||
               op == Op::sqrt_softplus_routing || op == Op::sigmoid_routing || op == Op::silu_mul_clamp || op == Op::rope_forms || op == Op::mix_rows || op == Op::layer_norm || op == Op::gelu || op == Op::add_bias || op == Op::column_softplus || op == Op::rope_streams ||
               op == Op::attention_full || op == Op::glu_quick_gelu || op == Op::raw_index_scores || op == Op::sparse_attention_blocks || op == Op::attention_window ||
               op == Op::unit_rows || op == Op::sigmoid_gate_rows || op == Op::matmul_at_ids || op == Op::chain_pick ||
               op == Op::copy_rows || op == Op::softcap || op == Op::glu_softcap || op == Op::expert_window || op == Op::l2_clip ||
               op == Op::query_mix || op == Op::tanh_gate_mix || op == Op::depthwise_conv_ring || op == Op::attention_rel_sink || op == Op::tap_weighted_rows || op == Op::attention_first ||
               op == Op::tanh_gate_add || op == Op::gate_mix_sigmoid_lerp || op == Op::delta_product || op == Op::norm_gate_first || op == Op::clamped_relu_sq ||
               op == Op::logit_bias_routing;
    }
    // A generated token is a class; a prompt's extent is classed by the tiles it reaches, product, routed and attention (docs/src/backends-gpu.md, batch invariance).
    size_t row_class(size_t extent) const override {
        if (extent == 1) return 1;
        constexpr size_t entries = sizeof(TwinKernels::tile_from) / sizeof(size_t);   // a type's tile extents, by role and width
        size_t routed = 0;   // the routed builds whose tile the extent reaches; their entries are ordered, so the count names the set
        for (const TypeKernels& t : kTypes)
            if (t.twin)
                for (const auto& role : t.twin->tile_from)
                    for (size_t from : role) routed += extent >= from;
        // A prompt on the row builds takes the split digit 0, which no extent on the tile has.
        return 2 + (extent >= dev_.profile.attention_tile_rows ? 1 : 0) + 2 * (routed + (entries * std::size(kTypes) + 1) * (on_rows(extent) ? 0 : split_tiles_of(extent)));
    }
    // Whether a run of this extent takes the decode row builds, a column each: a generated row, or a prompt shorter than the profile's crossover.
    bool on_rows(size_t extent) const { return extent == 1 || extent < dev_.profile.prompt_rows_below; }

    void ready_plain() override {
        Api::check(Api::set_device(dev_.index), "set_device");
        host_ring_->ready(), beside_ring_->ready();
    }
    // Where the profile holds the device's channel layout, a cache's values lie in one buffer, each layer's DeviceProfile::value_lead past its keys in the channel period; none otherwise.
    std::vector<BufferPtr> alloc_values(const std::vector<size_t>& bytes, const std::vector<BufferPtr>& keys) {
        const size_t period = value_room();
        size_t total = 0;
        for (size_t b : bytes) total = b ? size_add(total, size_add(b, period)) : total;
        if (!period || !total) return {};
        const auto whole = std::static_pointer_cast<GpuBuffer<Api>>(alloc(total, Memory::device));
        const uintptr_t base = address(*whole);
        std::vector<BufferPtr> parts(bytes.size());
        size_t at = 0;
        for (size_t l = 0; l < bytes.size(); ++l) {
            if (!bytes[l]) continue;
            at += (address(*keys[l]) % period + dev_.profile.value_lead() + period - (base + at) % period) % period;
            parts[l] = std::make_shared<GpuBuffer<Api>>(whole, at, bytes[l]);
            at += bytes[l];
        }
        return parts;
    }
    size_t value_room() const override { return dev_.profile.channel_period; }
    // HIP allocates on the calling thread's current device, and a backend may be called from several threads.
    BufferPtr alloc(size_t bytes, Memory where) override {
        // Plain memory takes no HIP call; the device moves it through the host ring (docs/src/backends-gpu.md, Plain host memory).
        if (where == Memory::host) {
            auto b = std::make_shared<GpuBuffer<Api>>(bytes);
            forget_twins();
            return b;
        }
        Api::check(Api::set_device(dev_.index), "set_device");
        const size_t tracked = (where == Memory::device && bytes) ? alloc_bytes(bytes) : 0;
        std::shared_ptr<GpuBuffer<Api>> b;
        try {
            b = std::make_shared<GpuBuffer<Api>>(bytes, where != Memory::device, graves_, where == Memory::host_coherent, tracked);
        } catch (const std::exception&) {
            // Dropped memory whose covering ticket is recorded goes back first, which waits for the whole stream, and is there once the driver counts it; a drop since the last ticket waits for the next.
            // Nothing is recorded here, since alloc may run beside the thread that records.
            const bool settled = graves_->settle();
            size_t free = 0;
            if (!graves_->counted(free) && !settled) throw;
            b = std::make_shared<GpuBuffer<Api>>(bytes, where != Memory::device, graves_, where == Memory::host_coherent, tracked);
        }
        forget_twins();
        if (!bytes) return b;
        // KV growth and the model read a fresh buffer as zeros.
        if (where != Memory::device) std::memset(b->data(), 0, bytes);
        else hold_fill(b->data(), bytes);
        return b;
    }
    // One registration serves every device's view of the memory; null where HIP refuses it, so the caller writes through staging.
    BufferPtr wrap_host(void* memory, size_t bytes) override {
        if (!memory || !bytes) return nullptr;
        Api::check(Api::set_device(dev_.index), "set_device");
        if (!register_host<Api>(memory, bytes)) return nullptr;
        void* device = nullptr;
        if (Api::host_device_pointer(&device, memory) != Api::kSuccess) {
            unregister_host<Api>(memory);
            return nullptr;
        }
        return std::make_shared<GpuBuffer<Api>>(memory, bytes, device, graves_);
    }
    // A weight's storage counts its writes until its rows are whole, so a repack marked before a streamed upload waits for them (repack_matrix).
    BufferPtr alloc_weight(size_t bytes) override {
        BufferPtr b = alloc(bytes, Memory::device);
        const_cast<GpuBuffer<Api>&>(as_gpu<Api>(*b)).tracks = bytes != 0;
        return b;
    }
    BufferPtr adopt(const void* src, size_t bytes) override {
        Api::check(Api::set_device(dev_.index), "set_device");
        auto b = std::make_shared<GpuBuffer<Api>>(bytes, false, graves_);
        write(*b, 0, src, bytes);
        return b;
    }

    // The work launched since the last ticket gets the next one; a slot is reused once its earlier ticket retires, which waits only when kEvents tickets are in flight.
    // A submission from the caller ends its calls' use of the pass values, so the next pass's values take the same places (pass_arg).
    Ticket submit() override;
    // submit without the failure check, for the paths that cannot throw it to anyone: sync and a collective's wait.
    // Every operation held so far is issued first, so a ticket covers only work on the stream.
    Ticket record();
    // Ticket t's busy time added to `sum`, none for a ticket of the beside stream; false where its events give no time.
    bool add_busy(Ticket t, double& sum);
    // Before ticket t takes its event slot, device_ms's count keeps the busy time of the oldest ticket whose events are still whole, t - kEvents + 1, whose start the slot's end event may be.
    void fold(Ticket t);
    // The open submission's start: with no wait before it and its device still running the previous ticket, it starts as that one ends, so that one's event times it (docs/src/backends-gpu.md).
    void start();
    double busy_ms(Ticket a, Ticket b) override;
    // The busy time (busy_ms) of the submissions recorded since the last reading, waiting for them; the first reading starts the count and gives 0.
    double device_ms() override;
    Ticket last_ticket() const noexcept override { return tickets_.last(); }
    HostTimes host_times() const override;
    // The ops timed since the last reading, the first kTimedOps of them, read after the stream drains.
    KernelTimes kernel_times() override;
    void wait(Ticket t) noexcept override;
    bool done(Ticket t) noexcept override;
    void sync() noexcept override;
    // The device's copies from here to submit_beside run on a stream of their own, after the work already recorded on the main stream (Backend::begin_beside).
    void begin_beside() override;
    Ticket submit_beside() override;
    bool runs_beside() const override { return true; }
    void wait_device(Ticket t) override;
    // Whether t is a ticket of the beside stream, whose retirement the ledger's watermark does not speak for.
    bool is_beside(Ticket t) const noexcept { return t && slot_ticket_[t % kEvents].load(std::memory_order_acquire) == t && beside_slot_[t % kEvents]; }
    // Results read in place after wait(t): the first failure the device reported throws, then an expert cache fault.
    void raise(Ticket t) override;
    std::string clear_faults() override { return ExpertRing::clear(ring_, *this); }

    void read(const Buffer& src_b, size_t off, void* dst, size_t bytes) override {
        const GpuBuffer<Api>& src = as_gpu<Api>(src_b);
        span(src, off, bytes);
        if (!bytes) return;
        if (src.host_ptr()) {
            sync();
            raise_results();
            std::memcpy(dst, (const uint8_t*)src.data() + off, bytes);
            return;
        }
        for (size_t done = 0; done < bytes;) {
            const size_t n = std::min(bytes - done, kStageBytes);
            void* st = stage_.take(*this, n);
            hold_copy(st, (const uint8_t*)src.data() + off + done, n, Api::kToHost, "readback", HostEnd::dst);
            wait(submit());
            raise_results();
            std::memcpy((uint8_t*)dst + done, st, n);
            done += n;
        }
    }
    void write(Buffer& dst_b, size_t off, const void* src, size_t bytes) override {
        const GpuBuffer<Api>& dst = as_gpu<Api>(dst_b);
        span(dst, off, bytes);
        dst.check_write();
        forget_twins();
        forget_sole((const float*)((const uint8_t*)dst.data() + off), (bytes + sizeof(float) - 1) / sizeof(float));
        // A plain buffer takes the bytes on the ring's threads, in queue order behind the copies into it already recorded.
        if (dst.plain()) {
            ring().check();
            close_slot();
            HostJob j;
            j.kind = HostJob::write;
            j.bytes.assign((const uint8_t*)src, (const uint8_t*)src + bytes);
            j.pieces.push_back({dst.plain_memory(), off, 0, bytes});
            ring().last = ring().push(std::move(j));
            return;
        }
        for (size_t done = 0; done < bytes;) {
            const size_t n = std::min(bytes - done, kStageBytes);
            void* st = stage_.take(*this, n);
            std::memcpy(st, (const uint8_t*)src + done, n);
            // HIP copies from the stage into host memory on the host once the stream has drained, as copy() notes, and behind a timing backend's closed gate never.
            if (dst.host_ptr()) {
                uint8_t* const to = (uint8_t*)dst.device_ptr() + off + done;
                if (Api::early_copies) hold_copy(to, st, n, Api::kToDevice, "upload", HostEnd::src);
                else launch(kCopy, copy_blocks(n), 1, Args(to, (const uint8_t*)st, (unsigned long long)n));
            } else {
                hold_copy((uint8_t*)dst.data() + off + done, st, n, Api::kToDevice, "upload", HostEnd::src);
            }
            done += n;
        }
        wrote(dst, off, bytes);
    }
    void copy(Buffer& dst_b, size_t dst_off, const Buffer& src_b, size_t src_off, size_t bytes) override {
        const GpuBuffer<Api>& dst = as_gpu<Api>(dst_b);
        const GpuBuffer<Api>& src = as_gpu<Api>(src_b);
        span(dst, dst_off, bytes);
        span(src, src_off, bytes);
        if (!bytes) return;
        dst.check_write();
        // A copy forgets a kept twin only where it writes the twin's input, so a zero row written elsewhere keeps it.
        const float* written = (const float*)((const uint8_t*)dst.data() + dst_off);
        const size_t floats = (bytes + sizeof(float) - 1) / sizeof(float);
        if (dst.plain() || src.plain()) return copy_plain(dst, dst_off, src, src_off, bytes, written, floats);
        // HIP copies between two host memories on the host once the stream has drained, which blocks the caller, so the device copies them in the stream instead.
        // Under graph runs, a non-overlapping device-to-device copy inside a kernel sequence runs on kCopy too so it stays in the run rather than splitting it.
        const bool both_host = src.host_ptr() && dst.host_ptr();
        const bool both_dev = !src.host_ptr() && !dst.host_ptr() && !dst.tracks;
        const bool overlap = &dst == &src && dst_off < src_off + bytes && src_off < dst_off + bytes;
        if (both_host || (both_dev && !beside_open_ && runs_on() && !ops_.empty() && ops_.back().kind == Held::kernel && !overlap)) {
            uint8_t* d = (uint8_t*)(both_host ? dst.device_ptr() : dst.data()) + dst_off;
            const uint8_t* s = (const uint8_t*)(both_host ? src.device_ptr() : src.data()) + src_off;
            if (!Api::early_copies || !both_host) return launch_writing({{written, floats}}, kCopy, copy_blocks(bytes), 1, Args(d, s, (unsigned long long)bytes));
            hold_copy(d, s, bytes, Api::kAnyCopy, "copy", HostEnd::src);
            return forget_written(written, floats);
        }
        // A copy with one end in host memory may run as a kernel (launch_copy), which reaches that end at its device address.
        const HostEnd end = dst.host_ptr() ? HostEnd::dst : src.host_ptr() ? HostEnd::src : HostEnd::none;
        const bool device_side = end != HostEnd::none && copy_groups_[0];
        hold_copy((uint8_t*)(device_side ? dst.device_ptr() : dst.data()) + dst_off, (const uint8_t*)(device_side ? src.device_ptr() : src.data()) + src_off, bytes, Api::kAnyCopy,
                  src.host_ptr() ? "upload" : dst.host_ptr() ? "readback" : "copy", end);
        forget_written(written, floats);
        wrote(dst, dst_off, bytes);
    }
    // A copy with a plain side: through the host ring to or from the device, on the ring's threads between two plain buffers, and on the caller's thread after a sync beside pinned memory, which nothing does in the steady state.
    void copy_plain(const GpuBuffer<Api>& dst, size_t dst_off, const GpuBuffer<Api>& src, size_t src_off, size_t bytes, const float* written, size_t floats) {
        HostRing<Api>& r = ring();
        if (dst.plain() && src.plain()) {
            r.check();
            close_slot();
            HostJob j;
            j.kind = HostJob::plain_copy;
            j.pieces.push_back({dst.plain_memory(), dst_off, 0, bytes});
            j.from = src.plain_memory();
            j.from_off = src_off;
            r.last = r.push(std::move(j));
        } else if (dst.host_ptr() && src.host_ptr()) {
            sync();
            raise_failed();
            std::memmove((uint8_t*)dst.data() + dst_off, (const uint8_t*)src.data() + src_off, bytes);
        } else if (dst.plain()) {
            ring_copy(true, dst, dst_off, (uint8_t*)src.data() + src_off, bytes);
        } else {
            ring_copy(false, src, src_off, (uint8_t*)dst.data() + dst_off, bytes);
            forget_written(written, floats);
        }
    }

    void matmul(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nbatch, RowRuns runs, Dtype dtype) override;
    // The output head's products, which kernel_times names with " head" after their kernel's.
    void matmul_logits(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nbatch, RowRuns runs, Dtype dtype, float cap) override;
    void matmul_add(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nbatch, RowRuns runs, Dtype dtype) override;
    // A group's projections as a range, so a run of them is a group too.
    struct Items {
        const Projection* first;
        size_t n;
        const Projection* begin() const { return first; }
        const Projection* end() const { return first + n; }
        size_t size() const { return n; }
    };
    // F32 projections of up to kGroupRows rows keeping one-row bits take one exact launch; other projections of own inputs (Projection::in) take one launch where inputs_list holds them.
    // Else each run of one input is a group of that input, until the rest of the group is one launch.
    void matmul_group(std::initializer_list<Projection> projections, CSlice X, size_t nin, size_t nbatch, RowRuns runs, Dtype dtype) override;
    static bool same_input(CSlice a, CSlice b) { return a.buffer == b.buffer && a.offset == b.offset; }
    // F32 projections that keep their one-row bits (f32_rows_exact), each of X or its own input, take one launch of the one-row product a row where dense_group's group_f32 row holds them, each output the bits of its own call.
    bool exact_group(Items projections, CSlice X, size_t nin, size_t nbatch, RowRuns runs, Dtype dtype);
    // One twin of X serves every projection of the group.
    void project_group(Items projections, CSlice X, size_t nin, size_t nbatch, RowRuns runs, Dtype dtype);
    // A group of two or three inputs at one generated column, each run of one input's projections cut into calls of at most three: two calls as one pair launch, three or four as one list launch, each call on its input's twin.
    // Two inputs' twins are found or built in the two slots, three must lie in kept twins, and each row keeps the bits of its own matmul; false where no pair or list build holds the group.
    bool inputs_list(Items projections, CSlice X, size_t nin, size_t nbatch, RowRuns runs, Dtype dtype);
    std::vector<Dtype> native_dtypes() const override { return {Dtype::f16, Dtype::f32, Dtype::int8}; }
    void set_repack_budget(size_t bytes) override { repack_budget_ = bytes; repack_used_ = 0; }
    bool set_run_dtype(Dtype dtype, bool copies) override {
        run_dtype_ = dtype, copies_ = copies;
        return copies && dtype == Dtype::int8 && kernels_[kRowsQ4KTile8] && kernels_[kPackQ4KTile8];
    }
    // An explicit bf16 takes BF16 weights' BF16 prompt tile where the module has it and F32 everywhere else, so auto never selects it (docs/PRECISION.md, section 2).
    bool emulates_dtype(Dtype dtype) const override { return dtype == Dtype::bf16 && kernels_[kBF16TileBF16]; }
    std::string dtype_path(Dtype dtype) const override {
        if (dtype == Dtype::f32) return "f32";
        if (dtype == Dtype::bf16) return "bf16 (BF16 tile inputs, decode columns), f32 (other products, routers)";
        // A half tile reads binary16 inputs; the types without twins take their exact products in every class but there, wider than asked, and say so.
        std::string exact = "F32 weights";
        for (const TypeKernels& t : kTypes)
            if (!t.twin && t.type != quant::GGML_TYPE_F32) exact += std::string(exact == "F32 weights" ? ", " : "/") + t.name;
        exact += exact == "F32 weights" ? "" : " rows";
        std::string twins;
        for (const TypeKernels& t : kTypes)
            if (t.twin) twins += std::string(twins.empty() ? "" : "/") + t.name;
        std::string halves;
        for (const TypeKernels& t : kTypes)
            if (t.half != kKernels && kernels_[t.half]) halves += std::string(halves.empty() ? "f16 (" : "/") + t.name;
        halves += halves.empty() ? "" : " tile inputs), ";
        const std::string form = dtype == Dtype::int8 ? "block-int8 (" : "block-int16 (";
        return halves + form + twins + (dev_.caps.integer_dot ? std::string(" rows, and tiles on the ") + (dtype == Dtype::int8 ? "8" : "16") + "-bit dot), f32 (" : " rows and tiles), f32 (") + exact + ")";
    }
    // A prompt's embedding widens its submission, so the first chunk, flushed before its first product, launches no runs either.
    void embed(Slice dst, WeightView weight, size_t nin, size_t nrows, const uint32_t* ids, size_t count) override;
    // embed's gather with the ids read where the device holds them; the kernel writes a zero row for an id of `nrows` or more.
    void embed_ids(Slice dst, WeightView weight, size_t nin, size_t nrows, CSlice ids, size_t count) override;
    // For each row of `n` logits the id of the largest (Backend::argmax_rows), in slices of the profile's argmax_slice ids merged a row; no ids is refused, as Vulkan refuses it.
    void argmax_rows(Slice ids, CSlice logits, size_t rows, size_t n, CSlice after = {}, size_t skip = SIZE_MAX) override;
    // argmax_rows' slices into partials, then a row's partials into its candidate (Backend::argmax_part).
    void argmax_part(Slice cands, CSlice logits, size_t rows, size_t n, size_t first, size_t slot, size_t slots, size_t skip = SIZE_MAX) override;
    void argmax_pick(Slice ids, CSlice cands, size_t rows, size_t slots, size_t n, CSlice after = {}) override;
    // A block a row's run of columns, its taps summed in order by fused multiply-adds as the CPU sums them, then added to the row.
    void mix_rows(Slice dst, CSlice table, size_t width, size_t table_rows, const uint32_t* idx, const float* weight, size_t rows, size_t taps) override;
    // Whether a layer norm or a gate-first norm of rows of n values runs on blocks of one wave, to the same bits (kernels/f32.gpu, llmx_layer_norm_rows_wave).
    bool wave_norm(size_t n) const { return !generic_ && n <= kThreads; }
    unsigned norm_threads(size_t n) const { return wave_norm(n) ? (unsigned)dev_.caps.subgroup_size : kThreads; }
    // The vision encoder's ops (docs/VISION.md, section 3): a block a row for the norm and the bias, a thread an element for gelu.
    void layer_norm_rows(Slice dst, CSlice src, CSlice w, CSlice b, size_t rows, size_t n, size_t stride, float eps) override;
    void gelu(Slice dst, CSlice src, size_t n, GeluForm form) override;
    void add_bias(Slice dst, CSlice bias, size_t rows, size_t width, CSlice scale = {}) override;
    void column_softplus(Slice dst, CSlice src, size_t rows, size_t width, bool join) override;
    // The elementwise row ops: a thread a float of a row, the grid's height stepping over rows (kernels/f32.gpu).
    void copy_rows(Slice dst, size_t dst_stride, CSlice src, size_t src_stride, size_t rows, size_t width, bool add) override;
    void clamped_relu_sq(Slice dst, CSlice src, size_t n, float cap) override;
    void softcap(Slice x, size_t n, float cap) override;
    // The host's copies of llmx_normed_gate_mix's item and call (kernels/f32_exact_rows.h, GateStep and GateSteps), field for field.
    struct GateStep {
        const float *h, *m, *d0, *d1;
        const unsigned char *down, *forget, *gain;
        float *low, *mix, *out;
        const float* norm;
        void* q;
        float* d;
        void* s;
    };
    struct GateSteps {
        GateStep it[3];
        const float* down_w;
        unsigned* bar;
        unsigned width, cols, split;
        float eps;
        int normed;
    };
    static_assert(sizeof(GateStep) == 112 && sizeof(GateSteps) == 376 && offsetof(GateSteps, normed) == 368, "GateSteps is the kernel's layout");
    // Items with down steps at one generated row as one launch of llmx_normed_gate_mix (kernels/f32_exact_rows.h) under gate_mix:0: F32 down, forget and gain weights of rank kGateRank and widths of 256 to 2304 in steps of 256.
    // Blocks of an item meet at grid barriers, so the grid is as many blocks as the compute units hold at one each; with norms the outputs lie one after another and keep one twin (docs/src/backends-gpu.md).
    bool gate_steps(std::initializer_list<GateMixItem> items, size_t rows, size_t width, RowRuns runs, float eps);
    // With norms, rows of up to 4096 values lying row after row and apart from every item's inputs take the held norm with the mix as its values, up to three items a launch whose outputs are adjacent (kernels/f32_row_ops.h, llmx_tanh_norm_16).
    // A sigmoid_lerp item runs unfused (llmx_tanh_gate_mix's lerp form, then rms_norm_rows).
    void tanh_gate_mix(std::initializer_list<GateMixItem> items, size_t rows, size_t width, size_t out_stride, size_t h_stride, size_t m_stride, RowRuns runs, float eps) override;
    // Items whose forget and gain are wide F32 weights of one input take f32_tile's mix build under tile_mix:0 on prompt runs the tile cannot split, without writing f or g; under --kernels generic the products and then the mix run.
    // Their norms then run in place in item order after every mix, so the k and v twins take the two slots as the held pair's do (kernels/int16.gpu, llmx_f32_tile_mix).
    bool mix_tile(std::initializer_list<GateMixItem> items, size_t rows, size_t width, size_t out_stride, size_t h_stride, size_t m_stride, RowRuns runs, float eps);
    // The host's copy of f32_tile's mix operands (kernels/int16_float_tiles.h, TileMix), field for field.
    struct TileMix {
        const float* h;
        const float* m;
        unsigned long long h_stride, m_stride;
    };
    static_assert(sizeof(TileMix) == 32 && offsetof(TileMix, m_stride) == 24, "TileMix is the kernel's layout");
    static constexpr size_t kHeldMixItems = 3;   // kernels/f32_row_ops.h, LLMX_NORM_MIX's items
    // One to three items of the held mix norm, their outputs one after another, as one launch, blockIdx.y the item, and one twin of all their rows kept, which a product of any one item's rows reads (find_twin).
    void held_mix(const GateMixItem* items, size_t n, size_t rows, size_t width, size_t h_stride, size_t m_stride, RowRuns runs, float eps);
    void gate_mix(Slice out, CSlice h, CSlice m, CSlice f, CSlice g, size_t rows, size_t width, size_t out_stride, size_t h_stride, size_t m_stride, MixForm form, RowRuns runs,
                  CSlice norm, float eps) override;
    // The host's copy of llmx_tanh_norm_16's mix argument (kernels/f32.gpu, GateMix), field for field.
    struct GateMix {
        const float* h;
        const float* m;
        const float* f;
        const float* g;
        unsigned long long h_stride, m_stride;
    };
    static_assert(sizeof(GateMix) == 48 && offsetof(GateMix, m_stride) == 40, "GateMix is the kernel's layout");
    // The host's copy of llmx_tanh_norm_16's item (kernels/f32_row_ops.h, GateNorm), field for field.
    struct GateNorm {
        float* dst;
        GateMix mx;
        const float* w;
        void* q;
        float* d;
        void* s;
    };
    static_assert(sizeof(GateNorm) == 88 && offsetof(GateNorm, s) == 80, "GateNorm is the kernel's layout");
    // Every item in one launch, a block a (row, head) of all the items' heads in order, or a segment of lanes a (row, head) where every head fits the lanes build and its blocks fill every compute unit (docs/src/backends-gpu.md).
    void l2_clip(std::initializer_list<ClipRows> items, size_t rows, RowRuns) override;
    // The host's copy of llmx_query_mix's argument (kernels/f32_row_ops.h, QueryMixArgs), field for field.
    struct QueryMixItem {
        float* out;
        const float* src;
        const float* queries;
        unsigned n, nq;
    };
    struct QueryMixArgs {
        QueryMixItem item[kQueryMixItems];
        unsigned long long stride;
        unsigned dim, count;
        float eps, norm_eps;
        void* tq;
        float* td;
        void* ts;
        int level;
        unsigned parts;
        const float* w[kQueryMixNorms];
    };
    static_assert(sizeof(QueryMixItem) == 32 && offsetof(QueryMixArgs, stride) == 32 * kQueryMixItems && offsetof(QueryMixArgs, eps) == 32 * kQueryMixItems + 16 &&
                      offsetof(QueryMixArgs, tq) == 32 * kQueryMixItems + 24 && offsetof(QueryMixArgs, parts) == 32 * kQueryMixItems + 52 && offsetof(QueryMixArgs, w) == 32 * kQueryMixItems + 56,
                  "QueryMixArgs is the kernel's layout");
    // Every item in one launch, a block a (row, query) of all the items' queries in order (kernels/f32.gpu).
    // A lone normed item of a held row is normed in its block with the twin a product reads next (llmx_query_mix_norm under query_norm:0), the planes of several queries one twin of parts; other normed items take rms_norm_rows after the mixes.
    void query_mix(std::initializer_list<QueryMixRows> items, size_t rows, size_t dim, size_t stride, float eps, RowRuns runs) override;
    // query_mix's checks and its kernel argument, each item's output and its floats in `written`, and the items' queries counted in `queries`.
    QueryMixArgs query_mix_args(std::initializer_list<QueryMixRows> items, size_t rows, size_t dim, size_t stride, float eps, std::pair<const void*, size_t>* written, size_t& queries);
    void gather_rows(Slice dst, CSlice src, size_t width, const uint32_t* rows, size_t count) override;
    void rms_norm_rows(Slice dst, CSlice src, CSlice w, size_t rows, size_t n, size_t stride, float eps, RowRuns runs) override;
    void norm_rope_partial(Slice dst, CSlice src, size_t rows, size_t src_stride, size_t src_head_stride, size_t heads, size_t head_dim,
                           size_t rope_dim, CSlice w, float eps, CSlice cos, CSlice sin, const uint32_t* pos, const RopeForm& form, RopeStreams streams) override;
    void sigmoid_mul(Slice dst, CSlice x, CSlice gate, size_t rows, size_t heads, size_t dim, size_t gate_stride, size_t gate_head_stride, RowRuns runs) override;
    void tanh_gate_add(Slice dst, CSlice x, CSlice y, CSlice gate, size_t rows, size_t heads, size_t dim, size_t gate_stride) override;
    void gated_rms_norm(Slice dst, CSlice x, CSlice z, CSlice w, size_t rows, size_t heads, size_t dim, float eps, RowRuns runs, NormGate gate) override;
    // The view count, then five words a view (first row, rows, history length, source slot, destination slot), as the state kernels read them.
    static std::vector<unsigned> state_table(const StateView* views, size_t n_views);
    // A block a (view, V head, 32 V columns), in the Vulkan shader's order (kernels/f32_streams.h, llmx_gated_delta_rule).
    void gated_delta_rule(Slice out, CSlice qkv, CSlice alpha, CSlice b, CSlice a, CSlice dt_bias, size_t layer, const StateView* views, size_t n_views,
                          float decay_floor = -std::numeric_limits<float>::infinity()) override;
    static size_t most_rows(const StateView* views, size_t n_views);
    // Rows a conv thread walks, a chunk of a view; at least the three a window holds, so only a view's first chunk reads the rows it carries in.
    static constexpr size_t kConvChunk = 16;
    void causal_conv_silu(Slice out, CSlice x, CSlice w, size_t layer, const StateView* views, size_t n_views) override;
    // A delta step whose products already ran, in one launch of llmx_delta_product_step where the plan's row and the state's shape hold it: every slot but conv the base's bits.
    bool product_step(const DeltaStep& d, size_t rows, size_t layer, const StateView* views, size_t n_views, RowRuns runs);
    // Where delta_holds, the products and then one launch of llmx_delta_step (docs/src/backends-gpu.md, delta_step), every slot but conv the base's bits.
    void delta_step(const DeltaStep& d, CSlice mixed, size_t nin, size_t rows, size_t layer, const StateView* views, size_t n_views, RowRuns runs = {},
                    Dtype dtype = Dtype::f16) override;
    static_assert(kConvTaps == 4, "llmx_delta_step's conv takes four taps");
    // Whether F32 products of `weight` over these rows take each row's one-row bits: no prompt row takes an F32 tile (product, half_product), whose alignment is assumed met.
    bool f32_rows_exact(const WeightView& weight, size_t nin, size_t rows, RowRuns runs, Dtype dtype) const;
    // How llmx_delta_step takes alpha and beta (kernels/f32_delta_step.h, DeltaStepArgs form): summed in-kernel in the order the base's products take, or, form 3, read from those products.
    // F32 rows that ask for no wide tile and the F32 class's Q8_0 rows take exact_sum, the int8 class's generated Q8_0 rows of an even block count the row kernel's half-block order, and every other type and class form 3.
    static int delta_form(const DeltaStep& d, size_t nin, size_t rows, RowRuns runs, Dtype dtype);
    // Whether a step has the shape llmx_delta_step holds (docs/src/backends-gpu.md, delta_step), with state rows on four-float boundaries.
    bool delta_holds(const DeltaStep& d, size_t nin, size_t rows, size_t layer, const StateView* views, size_t n_views, RowRuns runs, Dtype dtype) const;
    // A delta step's call: its (view, K head) pairs, K and V head widths and the most rows a view holds.
    // kFills says V blocks of 32 columns give half the compute units blocks where whole V heads do not, with a counter for every (view, head), and kPastUnits that whole V heads give more blocks than compute units.
    gpu_plan::Call delta_call(const StateShape& sh, const StateView* views, size_t n_views) const;
    // The Flash-Next stream ops (kernels/f32.gpu), plain F32 outputs whose products make their own twins; every refusal comes before any launch.
    // Items whose products all run the norm inside them go three a launch of llmx_matmul_normed_f32 under normed_product:0; the rest run as single calls, in order.
    void group_rms_norm_items(const NormRows* items, size_t n, CSlice w, size_t rows, size_t groups, size_t dim, float eps, RowRuns runs) override;
    // A grouped norm item checked against its shape: its pointers, source strides and extents.
    struct NormPlan {
        float* d = nullptr;
        const float *s = nullptr, *s2 = nullptr;
        CSlice rest;
        unsigned long long st = 0, st2 = 0;
        unsigned split = 0;
        size_t an = 0, bn = 0;
        bool in_place = false;
    };
    NormPlan norm_plan(const NormRows& it, CSlice w, size_t rows, size_t groups, size_t dim);
    // Whether item m's product runs the norm inside it beside items 0 to m - 1: up to kGroupRows rows that keep their one-row bits (f32_rows_exact), an F32 product the shared memory fits, item 0's nout and split.
    // Its y lies on the device apart from w, every other y and every source, since the launch reads them while it writes.
    bool norm_inside(const NormRows* items, const NormPlan* p, size_t m, CSlice w, size_t rows, size_t width, RowRuns runs);
    // Up to three items' products in one launch of llmx_matmul_normed_f32, blockIdx.y the item and blockIdx.z the row: every block forms its item's normed row in shared memory and leaves dst unwritten (kernels/f32.gpu).
    void normed_products(const Ruled& rule, const NormRows* items, const NormPlan* p, size_t n, CSlice w, size_t rows, size_t groups, size_t dim, float eps);
    // One item as the norm's own launch, then its product.
    void norm_rows(const NormRows& it, const NormPlan& p, CSlice w, size_t rows, size_t groups, size_t dim, float eps, RowRuns runs);
    void silu_scaled(Slice dst, CSlice src, size_t rows, size_t width, float scale, RowRuns runs) override;
    void mix_streams(Slice dst, CSlice src, CSlice gate, size_t rows, size_t streams, size_t dim, RowRuns runs) override;
    // The hyper-connection mix as persistent launches (kernels/int16_hc.h, llmx_hc_mix) for generated rows over 8-bit activations on a 64-lane wave, up to 8 columns a launch; the chain of ops otherwise.
    // A column gives the one-column launch's bits in any build, so verify rows mix as the decode row would; on a shape the entry fits, every generated row follows the entry rule (entry, entry_rows).
    void hyper_mix(Slice out, CSlice x, const HyperMix& m, size_t rows, size_t streams, size_t dim, size_t low_rank, float eps, RowRuns runs, Dtype dtype) override;
    // The kernel's argument, laid out as kernels/int16_hc.h's HcMix.
    struct HcMix {
        const float* x;
        const float* norm_w;
        const uint8_t* down;
        const float* inj;
        const uint8_t* up;
        float* normed;
        signed char* nq;
        float* nd;
        float* low;
        float* injg;
        float* gates;
        float* out;
        signed char* oq;
        float* od;
        float* rr;
        unsigned* bar;
        unsigned streams, dim, lowr, cols;
        float eps, scale;
        unsigned dcl, ucl;
    };
    static_assert(offsetof(HcMix, streams) == 16 * sizeof(void*) && sizeof(HcMix) == 16 * sizeof(void*) + 8 * 4, "HcMix mirrors the kernel's argument");
    // The joining mix's argument, laid out as kernels/int16_hc.h's HcJoin.
    struct HcJoin {
        HcMix m;
        const float* blk;
        const float* gin;
        float* xw;
        const void* peers;
        unsigned long long half_at, cap, timeout, tick;
        unsigned members, rank;
    };
    static_assert(offsetof(HcJoin, blk) == sizeof(HcMix) && offsetof(HcJoin, half_at) == sizeof(HcMix) + 4 * sizeof(void*) && sizeof(HcJoin) == sizeof(HcMix) + 4 * sizeof(void*) + 40, "HcJoin mirrors the kernel's argument");
    // The multi-column mix's argument, laid out as kernels/int16_hc.h's HcRows: the pending inject's block and gates and the streams it writes, null for none.
    struct HcRows {
        HcMix m;
        const float* blk;
        const float* gin;
        float* xw;
    };
    static_assert(offsetof(HcRows, blk) == sizeof(HcMix) && sizeof(HcRows) == sizeof(HcMix) + 3 * sizeof(void*), "HcRows mirrors the kernel's argument");
    // The part of hyper_mix's fit a loaded model fixes: 8-bit activations on a 64-lane wave, whole blocks and types the fused mixes read.
    bool hc_fits(const MixShape& s) const {
        const size_t width = s.streams * s.dim;
        return s.dtype == Dtype::int8 && dev_.caps.subgroup_size == 64 && s.streams && s.dim % 32 == 0 && s.low_rank && s.low_rank % 32 == 0 && s.low_rank <= 512 &&
               size_mul(width, gpu_shape::kHcQ8Rows) <= INT32_MAX && std::isfinite(s.eps) && s.eps > 0.0f && hc_rows(s.down, s.up, width, s.low_rank) &&
               (s.inject == MixShape::kNoInject || s.inject == quant::GGML_TYPE_F32);
    }
    // The plan's calls for a generated row's mix of this shape: its pending join (hyper_join) and, on the entry's shapes, the entry (hyper_entry).
    static gpu_plan::Call hc_call(const MixShape& s) {
        return {{(int)s.down, kAnyT, kAnyT}, s.streams, s.dim, s.low_rank, 1, (uint16_t)((s.inject != MixShape::kNoInject ? gpu_plan::kInject : 0) | (s.dtype == Dtype::int8 ? gpu_plan::kInt8 : 0))};
    }
    Ruled hc_join(const MixShape& s) const { return ask(gpu_plan::Op::hyper_join, kHcJoinRows, hc_call(s)); }
    // Whether a generated row's Q4_K mix that hc_fits holds runs its pending join: the row's clusters llmx_hc_join_q4_k reads and a resident grid.
    bool hc_joins_q4k(const MixShape& s, bool say = true) {
        if (s.down != quant::GGML_TYPE_Q4_K || hc_join(s).pick != gpu_plan::Pick::hc_join_q4k) return false;
        const TwinKernels& tk = *type_kernels(s.down)->twin;
        const unsigned blocks = (unsigned)((s.low_rank + 3) / 4 + (s.inject != MixShape::kNoInject ? s.streams : 0));
        return row_cluster(tk, s.streams * s.dim) == 32 && row_cluster(tk, s.low_rank) == 8 && s.low_rank / tk.block_values * tk.row_lanes <= 8 && blocks >= 4 && hc_resident(kHcJoinQ4K, blocks, say);
    }
    // Whether a generated row's mix of this shape takes a pair's pending take with the inject between them, so the collective holds that take (GpuCollective::sum_in_place).
    bool hc_takes_sum(const MixShape& s) {
        if (!hc_fits(s)) return false;
        if (s.down != quant::GGML_TYPE_Q8_0) return hc_joins_q4k(s, false) && hc_resident(kHcMixQ4K, (unsigned)((s.low_rank + 3) / 4 + (s.inject != MixShape::kNoInject ? s.streams : 0)), false);
        return ask(gpu_plan::Op::hyper_entry, kHcEntryPlan, hc_call(s)).pick == gpu_plan::Pick::hc_entry && entry_fits(s.streams, s.dim, s.low_rank, s.inject != MixShape::kNoInject, false);
    }
    // Whether the fused mix takes down and up rows of these types: both Q8_0, or both Q4_K in whole blocks with the up row's cluster on 16 lanes (kernels/int16_hc.h, hc_mix's lane_row).
    bool hc_rows(uint32_t down, uint32_t up, size_t width, size_t low) const;
    // The workgroups of build k the device holds at once: its occupancy a compute unit, read once into `per_cu`, times the units.
    size_t resident(int& per_cu, int k) {
        if (per_cu < 0) {
            // HIP finds the module's function through the calling thread's device, which another backend's call may have changed.
            Api::check(Api::set_device(dev_.index), "set_device");
            Api::check(Api::occupancy(&per_cu, kernels_[k], kThreads, 0), "occupancy");
        }
        return size_t(per_cu) * dev_.caps.compute_units;
    }
    // Whether a grid of the build is resident at once, which its barriers need; a grid past it is said once and runs the chain.
    // `say` counts and names a refusal, which a sum that only asks for the mix after it leaves to the mix.
    bool hc_resident(int k, unsigned grid, bool say = true);
    // The pending inject and the mix after it as one launch (kernels/int16_hc.h, llmx_hc_entry), on a shape whose grid of streams * dim / 1280 * low / 32 blocks is resident.
    // The scratch holds the two barrier counters first, zero between launches, then the down, square and inject partials.
    static constexpr size_t kEntryGroup = 1280;   // kernels/int16_hc.h, kEntGroup
    bool entry_fits(size_t streams, size_t dim, size_t low, bool inj, bool say = true);
    // A call of generated rows beside prompt runs, on a shape the entry fits: each stretch of one class mixes alone, the generated rows under the entry rule and the prompt runs by the chain.
    void mix_by_class(Slice out, CSlice x, const HyperMix& m, size_t streams, size_t dim, size_t low, float eps, RowRuns runs, Dtype dtype);
    static constexpr size_t kEntryArena = 7168;   // the floats of its LDS arena, kEntArena in kernels/int16_hc.h
    // The scratch of a launch of n rows: the two barrier counters, then each row's down, square and inject partials; both builds take kEntryColumns' size, so the buffer is made once.
    static size_t entry_need(size_t n, size_t streams, size_t dim, size_t low);
    void entry_scratch(size_t need);
    // Rows the inject already ran on, each with the one-row entry's bits: under hyper_entry:1 llmx_hc_entry_rows takes 2 to kEntryColumns rows a launch, as many as its arena holds, and llmx_hc_entry_row one otherwise.
    void entry_rows(Slice out, CSlice x, const HyperMix& m, size_t rows, size_t streams, size_t dim, size_t low, float eps, RowRuns runs, gpu_plan::Call ec);
    void entry(Slice out, CSlice x, const HyperMix& m, size_t streams, size_t dim, size_t low, float eps, RowRuns runs, const Ruled& rule);
    // The kernel's argument, laid out as kernels/int16_hc.h's HcEntry.
    struct HcEntry {
        float* x;
        const float* blk;
        const float* gin;
        const float* nw;
        const uint8_t* down;
        const uint8_t* up;
        const float* inj;
        float* part;
        float* low;
        float* injg;
        float* out;
        signed char* oq;
        float* od;
        unsigned* bar;
        const void* peers;
        unsigned long long half_at, cap, timeout, tick;
        unsigned streams, dim, lowr, members, rank, cols;
        float eps, scale;
    };
    static_assert(offsetof(HcEntry, half_at) == 15 * sizeof(void*) && offsetof(HcEntry, streams) == 15 * sizeof(void*) + 32 && offsetof(HcEntry, scale) == 15 * sizeof(void*) + 60,
                  "HcEntry mirrors the kernel's argument");
    // A one-shot sum's take, recorded by its collective after the push (collective_core.hpp, pushed): llmx_group_sum's arguments and the launch's blocks.
    struct TakeDesc {
        const void* peers;
        const float* own;
        float* out;
        unsigned long long n, cap, half_at, timeout, tick;
        int members, rank, flags;
        unsigned blocks;
        unsigned* status;   // the member's status word in the collective's host memory, set where the take's launch fails so its next sum turns conservative
        bool whole = false;   // the push is held too: the next ring convolution of `out` runs both (conv_ring), else the whole one-shot launches as llmx_group_sum
    };
    // The join held until the next operation, which issues it first, unless the mix after it takes it (entry): a sum's take, a generated row's inject, or the take and the inject of its sum.
    struct Pending {
        std::optional<TakeDesc> take;
        bool inject;
        float* dst;
        const float* block;
        const float* gate;
        unsigned streams, dim;
        unsigned rows = 1;   // an inject's rows; more than one only for the multi-column mix to fold (hyper_mix)
    };
    std::optional<Pending> pending_;
    // A take's slots are armed again only by the take, so a flush that drops a held take turns its collective conservative (flush).
    unsigned* take_status_ = nullptr;
    static constexpr unsigned kTakeRefused = 2;   // what that flush stores there, where a kernel that ran out of time stores 1; one that does so later overwrites it, and only the timeout is told
    void materialize() {
        issue_step();
        if (!pending_) return;
        const Pending p = *pending_;
        pending_.reset();
        if (p.take) {
            const TakeDesc& k = *p.take;
            // A whole sum goes to the stream as it is held, as its peers' do (GpuCollective::summed); one whose launch throws stays pending, so it is not lost to a peer that waits for it.
            flush_held_ = k.whole;
            take_status_ = k.status;
            try {
                launch(k.whole ? kGroupSum : kGroupTake, k.blocks, 1, Args(k.peers, k.own, k.out, k.n, k.cap, k.members, k.rank, k.flags, k.timeout, k.tick));
            } catch (...) {
                flush_held_ = false;
                if (k.whole) pending_ = p;
                throw;
            }
        }
        if (p.inject) launch_inject(p.dst, p.block, p.gate, p.rows, p.streams, p.dim);
    }
    // One stream injection launch: multi-row 16-byte aligned prompts take llmx_inject_streams_four via stream_inject:0, one-row decode keeps llmx_inject_streams.
    void launch_inject(float* d, const float* b, const float* g, size_t rows, size_t streams, size_t dim);
    // The collective's take, held as the pending join after every member's push went to its stream.
    void pend_take(const TakeDesc& k) {
        materialize();
        // A whole sum writes its rows wherever it runs, so no twin of them is kept past it.
        if (k.whole) forget_twins();
        pending_ = Pending{k, false, nullptr, nullptr, nullptr, 0, 0};
        opened_ = true;
    }
    // One generated row's expansion of its streams, and the F32 mixes product of the streams it leaves, held until hc_launch joins both with that row's coefficients and collapse (llmx_hc_step).
    // Any other operation issues them first, unchanged and in order (materialize); at most one of this and pending_ is held.
    struct HyperStep {
        Args expand;
        unsigned blocks;
        float* x;
        const float *f, *post, *comb;
        const uint8_t* fn = nullptr;   // the product's weight once it is held too, with its launch below
        float* mixes = nullptr;
        Args product{};
        Kernel exact = kKernels;
        unsigned outs = 0;
    };
    std::optional<HyperStep> step_;
    // What the held launches write was forgotten as they were held, so the twins kept since stay.
    void issue_step() {
        if (!step_) return;
        const HyperStep s = *step_;
        step_.reset();
        const auto kept = kept_;
        const auto mg = moe_group_;
        launch(kHcExpand, s.blocks, 1, s.expand);
        if (s.fn) launch(s.exact, s.outs, 1, s.product);
        kept_ = kept;
        moe_group_ = mg;
    }
    // The row that takes a step of `rows` rows whose mixes are a product of an F32 matrix of hc * dim by nout.
    Ruled step_rule(size_t hc, size_t dim, size_t nout, size_t rows) const { return ask(gpu_plan::Op::hyper_step, kHcStepRows, {{kF32T, kAnyT, kAnyT}, hc, dim, nout, rows}); }
    bool hold_expand(const Args& args, unsigned blocks, float* x, const float* f, const float* post, const float* comb, size_t rows, size_t hc, size_t dim);
    // A one-row F32 product of exactly the held expansion's streams joins it.
    bool hold_mixes(const WeightView& weight, const uint8_t* w, const float* x, float* y, size_t nin, size_t nout, const Args& args, Kernel k, unsigned blocks);
    // llmx_hc_step's chains and, after them, its grid's words, zero between launches; a fresh buffer is no kept twin's input.
    float* hc_part();
    BufferPtr hc_scratch_, hc_entry_scratch_, hc_part_, topk_work_;
    int hc_per_cu_[13] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    bool flush_held_ = false;   // the operation just held is a whole sum, flushed by hold at once
    int conv_sum_per_cu_ = -1, conv_mix_per_cu_ = -1, select_coop_per_cu_ = -1;
    void inject_streams(Slice dst, CSlice block, CSlice gate, size_t rows, size_t streams, size_t dim) override;
    void signed_sqrt_gate(Slice dst, CSlice key, CSlice query, CSlice value, size_t rows, size_t groups, size_t dim, RowRuns runs, ZeroSign zero) override;
    // The depthwise conv's tail, SiLU and given-residual subset: a thread a channel of a chunk of a view, chunks at least the history long so only a view's first chunk reads or leaves its carried rows (kernels/f32.gpu).
    void conv_one(Slice out, CSlice x, const DepthwiseConv& a, size_t layer, const StateView* views, size_t n_views) override;
    // The host's copy of llmx_conv_ring's argument (kernels/f32_conv_ring.h, ConvArgs), field for field.
    static constexpr size_t kConvItems = 2;
    static constexpr size_t kConvRaw = (256 + 3) * 16;   // as kernels/f32_conv_ring.h
    static constexpr size_t kConvPart = 8;                 // as kernels/f32_conv_ring.h
    struct ConvItem {
        float* o;
        const float* x;
        const float* w;
        const float* dyn;
        const float* res;
        unsigned long long ring, dyn_stride, out_stride;
        unsigned C, T, R, group, blocks;
        int silu, from, accumulate;
        float divisor;
        int kv_side;   // 0 none, 1 the KV write's k, 2 its v
        const float* post_w = nullptr;
        unsigned post = 0, post_dim = 0;
        float post_limit = 0.0f;
        int kv_half = 0;
    };
    struct ConvArgs {
        ConvItem item[kConvItems];
        float* st;
        const unsigned* tab;
        unsigned long long slot;
        unsigned n, cw;
        void* kc;
        void* vc;
        const int* kv_blocks;   // a view's KV block, then after kv_views of them its slot (kv_targets)
        unsigned bt, kv_views;
        unsigned parts, pad;  // nonzero: llmx_conv_ring_parts, a view's rows in parts of kConvPart on grid.z
    };
    static_assert(sizeof(ConvItem) == 128 && offsetof(ConvItem, C) == 64 && offsetof(ConvItem, divisor) == 96 && offsetof(ConvItem, kv_side) == 100 && offsetof(ConvItem, post) == 112 &&
                      offsetof(ConvItem, kv_half) == 124 && offsetof(ConvArgs, st) == 128 * kConvItems && offsetof(ConvArgs, kc) == 128 * kConvItems + 32 &&
                      offsetof(ConvArgs, parts) == 128 * kConvItems + 64 && sizeof(ConvArgs) == 128 * kConvItems + 72,
                  "ConvArgs is the kernel's layout");
    // Ring items that touch none of each other's writes, up to kConvItems, share one launch; any other list runs as the single calls in order.
    // A launch of one row a view takes its items' post steps and their KV writes where the heads allow (docs/src/backends-gpu.md, ring convolution items).
    ConvDone depthwise_conv_items(const ConvRows* items, size_t n, size_t layer, const StateView* views, size_t n_views, const ConvKv* kv) override;
    // One ring convolution of a row with no product or post step and the mix after it, in one launch where every mix item takes llmx_query_mix4 (conv_ring); otherwise the two calls.
    bool depthwise_conv_mix(const ConvRows* items, size_t n, size_t layer, const StateView* views, size_t n_views, const RowMix& then) override;
    // A one-row ring convolution with its input as residual and no other step, over one view that keeps its slot, runs in its product's store where that product takes a one-column Q8_0 row kernel.
    // Otherwise the list's products run as their own calls and the convolutions after them, as llmx_conv_ring computes them (kernels/int16.gpu, ConvCols); false then.
    bool conv_in_store(const ConvRows* items, size_t n, size_t rows, size_t layer, const StateView* views, size_t n_views);
    // The host's copy of llmx_conv_ring_sum's sum (kernels/f32_conv_ring.h, ConvSum).
    struct ConvSum {
        const void* p;
        unsigned long long n, cap, half_at, timeout, tick;
        int members, rank;
    };
    static_assert(sizeof(ConvSum) == 56 && offsetof(ConvSum, members) == 48, "ConvSum is the kernel's layout");
    // depthwise_conv over a ring, a block cw channels of an item (16 to kThreads by the longest view) and its lanes the view's rows (kernels/f32_conv_ring.h, llmx_conv_ring).
    // With `mix`, the query mix after it runs in the launch where its blocks fit the convolution's resident grid of kThreads-channel blocks (llmx_conv_ring_mix4); true then.
    bool conv_ring(const ConvRows* items, size_t n_items, size_t layer, const StateView* views, size_t n_views, bool posts, const ConvKv* kv = nullptr, const QueryMixArgs* mix = nullptr);
    // One ring convolution's checks and its launch item.
    ConvItem ring_item(const ConvRows& item, size_t rows, const StateStorage& ss, size_t layer);
    // The host's copy of attention_rel_sink's key operands (kernels/f32_attention_rel.h, RelKeys), field for field.
    struct RelKeys {
        const float* kn;
        const float* vn;
        const unsigned* tab;
        const float* st;
        const float* aux;
        unsigned long long slot, ring, block_floats;
        unsigned R, rows_floats, width, kd;
    };
    static_assert(sizeof(RelKeys) == 80 && offsetof(RelKeys, slot) == 40 && offsetof(RelKeys, kd) == 76, "RelKeys is the kernel's layout");
    // The host's copy of the tile's relative form (kernels/f32_attention_rel.h, RelTile), field for field.
    struct RelTile {
        RelKeys a;
        const float* rel;
        const float* table;
        const float* sink;
        unsigned NR, extent, window, tile_rows;
    };
    static_assert(sizeof(RelTile) == 120 && offsetof(RelTile, rel) == 80 && offsetof(RelTile, NR) == 104 && offsetof(RelTile, tile_rows) == 116, "RelTile is the kernel's layout");
    static constexpr size_t kRelTileValues = 16;   // kernels/f32_attention_rel.h, the most relative values a row the tile stages
    static constexpr size_t kRelScratchBytes = size_t(16) << 20;   // the most scratch one launch of the row kernel's key parts takes
    // The rows a launch of the row kernel takes at `parts` key parts a row: all of them in one part, else as many as kRelScratchBytes and the block counters hold.
    static size_t rel_slice_rows(size_t heads, size_t parts, size_t D);
    // A block a (row, query head) for the scores and values, then a launch storing the new [k|v] rows (kernels/f32_rel_sink.h, llmx_attention_rel_sink and llmx_rel_sink_store).
    // Without tile rows the row kernel also gates its output and writes the gated output's twin, and stores the new rows itself where no block reads a slot it writes.
    void attention_rel_sink(Slice out, Slice q, CSlice k_new, CSlice v_new, Slice rel, CSlice table, CSlice sink, size_t heads, size_t kv_heads, size_t D, size_t R,
                            size_t extent, size_t window, float scale, size_t layer, const StateView* rings, const KVView* pool, size_t n_views, size_t ring_offset,
                            size_t ring_rows, RowRuns runs = {}, const OutputGate& gate = {}, const RelClip& clip = {}) override;
    // DeepSeek-V4.1's layer ops (docs/DEEPSEEK4.md, section 4.2), a kernel each (kernels/f32.gpu); the pooled-row ops read the auxiliary plane through pooled_table.
    void hc_coeffs(Slice pre, Slice post, Slice comb, CSlice mixes, CSlice stream, CSlice scale, CSlice base, size_t rows, size_t hc, size_t dim, float norm_eps, float eps,
                   size_t iters) override;
    void hc_collapse_norm(Slice dst, CSlice stream, CSlice pre, CSlice w, size_t rows, size_t hc, size_t dim, float eps, HcWeights weights = HcWeights::per_row) override;
    void hc_coeffs_collapse(Slice pre, Slice post, Slice comb, CSlice mixes, CSlice stream, CSlice scale, CSlice base, float hc_eps, size_t iters, Slice dst, CSlice pre_in,
                            CSlice w, size_t rows, size_t hc, size_t dim, float eps) override;
    void hc_expand(Slice dst, CSlice f, CSlice stream, CSlice post, CSlice comb, size_t rows, size_t hc, size_t dim,
                   CombOrder order = CombOrder::source_dest, HcWeights weights = HcWeights::per_row) override;
    // qdq and pack are one kernel, a lane a value (kernels/f32_model_formats.h, llmx_model_format_qdq), writing values in place or each row's packed blocks to `out`.
    void model_format(float* out, size_t stride, CSlice x, size_t count, size_t dim, ModelFormat format);
    void model_format_qdq(Slice x, size_t count, ModelFormat format) override;
    void model_format_pack(Slice out, size_t stride, CSlice x, size_t rows, size_t dim, ModelFormat format) override;
    // topk_rows and candidate_blocks are one kernel, a row a block (kernels/f32_indexer.h, llmx_topk_rows).
    void topk_rows(Slice ids, CSlice scores, CSlice lens, size_t rows, size_t n, size_t k, uint32_t offset) override;
    // A DSpine drafter's ops, each a kernel of kernels/f32.gpu doing the CPU's arithmetic (Backend::unit_rows and the three after it).
    void unit_rows(Slice dst, Slice norms, CSlice src, size_t rows, size_t n, float gain, float eps, RowScale mode) override;
    void sigmoid_gate_rows(Slice msg, CSlice q, CSlice s, CSlice v, CSlice bias, CSlice scale, size_t rows, size_t width, const uint32_t* q_rows, const uint32_t* from) override;
    // The head rows gathered by the embedding's kernel into scratch, then a block a (candidate, group) sums each of the group's rows against its candidate.
    void matmul_at_ids(Slice out, CSlice x, CSlice w, size_t w_stride, WeightView head, size_t width, size_t nrows, CSlice ids, size_t groups, size_t k, size_t per,
                       CSlice add, size_t add_stride) override;
    void tap_weighted_rows(Slice dst, CSlice src, size_t width, const uint32_t* idx, size_t rows, size_t taps, CSlice base, CSlice coeff, size_t coeff_stride, size_t group,
                           bool accumulate) override;
    void chain_pick(Slice next, CSlice score, CSlice cand, size_t seqs, size_t steps, size_t k) override;
    void candidate_blocks(Slice blocks, CSlice scores, CSlice lens, size_t rows, size_t n, size_t block_size, size_t k) override;
    void compress_pool(Slice out, CSlice kv, CSlice score, CSlice w, size_t groups, size_t ratio, size_t dim, float eps) override;
    void sparse_attention_sink(Slice out, CSlice q, CSlice kv, CSlice ids, CSlice sink, size_t rows, size_t heads, size_t dim, size_t kv_rows, size_t k, float scale,
                               size_t layer, const KVView* views, size_t n_views, CSlice entry_ids, size_t entry_k, ModelFormat kv_format,
                               ModelFormat entry_format, const SinkTerms& terms = {}) override;
    void indexer_scores(Slice out, CSlice q, size_t layer, const KVView* views, size_t n_views, CSlice w, float w_scale, size_t heads, size_t dim, ModelFormat key_format,
                        size_t n, CSlice blocks, size_t block_k, size_t block_size, IndexForm form = IndexForm::weighted_relu) override;
    // indexer_scores' raw form over the token rows of the layer's auxiliary plane, kRawIndexRows rows by 4 heads and one block a block (kernels/f32_indexer.h, llmx_raw_index_scores).
    void raw_index_scores(Slice out, CSlice q, size_t layer, const KVView* views, size_t n_views, size_t heads, size_t dim, size_t n, size_t block_size);
    void pool_write(size_t layer, const KVView* views, size_t n_views, CSlice rows) override;
    // A GLU's kernel form (kernels/quant.h, glu_value), its caps checked.
    static int glu_form(const Glu& glu);
    void silu_mul(Slice dst, CSlice gate, CSlice up, size_t n, Glu glu, RowRuns runs) override;
    // A row a block of 64, its reductions in one tree of 64 pairs (kernels/f32_moe_route.h, llmx_moe_route), or a wave a row where kRouteKeyRows takes the call.
    void route_experts(CSlice scores, size_t rows, size_t n_expert, size_t k, const RouteRule& rule, Slice ids, Slice weights) override;
    void matmul_experts(std::initializer_list<Projection> projections, CSlice X, size_t nin, size_t nrows, const Routing& routing, RowRuns runs, Dtype dtype) override;
    // The slots' products land in scratch, then each row's weighted sum in slot order joins Y (kernels/f32_moe_route.h, llmx_moe_combine).
    void matmul_experts_add(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nrows, const Routing& routing, RowRuns runs, Dtype dtype,
                            const Buffer* from) override;
    // Each entry's product into moe_out_, an entry of no expert left as it was.
    void routed_parts(WeightView weight, CSlice X, size_t nin, size_t nout, size_t nrows, const Routing& routing, RowRuns runs, Dtype dtype);
    // moe_out_'s parts, each row's weighted sum in j order, joining Y.
    void combine_parts(Slice Y, size_t nout, size_t nrows, const Routing& routing, const Buffer* from = nullptr);
    // A routed down whose product the walk build would take adds its entries' weighted sum in the product's launch, up to kWalkEntries entries a row (kernels/int16_routed_kernels.h, q8_0_walk_combine).
    // Each entry keeps its one-column bits and the sum moe_combine's order, so the launch gives the two launches' bits; false leaves the call to them.
    bool walk_combine(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nrows, const Routing& routing, RowRuns runs, Dtype dtype, const Buffer* from);
    void moe_act(const MoeStep& m, CSlice h, size_t nin, size_t rows, const Routing& routing, RowRuns runs, Dtype dtype) override;
    void glu_products(const Projection& gate, const Projection& up, Slice act, Glu glu, CSlice X, size_t nin, size_t rows, RowRuns runs, Dtype dtype) override;
    // Gate and up products that both take the walk build at eight rows a wave, or in the int8 class the half-block build at most three steps a lane, form their GLU and flat twin in their launch (kernels/int16_routed_kernels.h, q8_0_walk_glu).
    // Routed, an entry is a row's pick, and dense the one row is the one entry of expert 0; each output keeps the bits of the products and silu_mul, and false leaves the act to them.
    bool walk_glu(const Projection& gate, const Projection& up, Slice act_s, const Glu& glu, CSlice h, size_t nin, size_t nrows, const Routing* routing, RowRuns runs, Dtype dtype);
    void add(Slice dst, CSlice src, size_t n) override;

    KVLayout kv_layout() const override { return {kBlockTokens}; }
    std::unique_ptr<BlockKVStorage> kv_alloc(size_t layers, size_t n_head_kv, size_t head_dim, size_t max_tokens, KVType k_type, KVType v_type,
                                        const std::vector<size_t>& auxiliary_widths, const std::vector<AuxiliaryPool>& auxiliary_pools,
                                        const std::vector<KVShape>& layer_shapes) override;
    void kv_write(size_t layer, const KVView* views, size_t n_views, CSlice k, CSlice v, CSlice auxiliary) override;
    // q and k normed and rotated and the KV write in one launch under rope_kv:0, where every head fits a block and k's and v's rows are dense; otherwise the ops one at a time.
    void norm_rope_kv(Slice q, size_t q_stride, size_t n_head, CSlice q_w, Slice k, CSlice v, size_t kv_stride, size_t n_head_kv, CSlice k_w,
                      const RopeArgs& rope, size_t rows, size_t layer, const KVView* views, size_t n_views) override;
    // Partial norm-rope on strided Q, dense K (with KV write and device-side auxiliary copy), and optional indexer Q heads in one launch under rope_kv_aux:0 (kernels/f32_row_ops.h, llmx_norm_rope_kv_aux).
    void norm_rope_kv_aux(const NormRopeKvAux& a, size_t rows, size_t layer, const KVView* views, size_t n_views) override;
    void attention(CSlice Q, size_t layer, const KVView* views, size_t n_views, Slice out, int n_head, int n_head_kv, int head_dim,
                   const AttentionTerms* terms = nullptr) override;
    // The gate rewrites the output and writes the twin a product reads, so the attention writes none of its own; attention with terms applies it in its final store.
    void gated_attention(CSlice Q, size_t layer, const KVView* views, size_t n_views, Slice out, int n_head, int n_head_kv, int head_dim, const OutputGate& g,
                         const AttentionTerms* terms = nullptr) override;
    // Rows of causal views below the tile rows, heads 256 wide, one rope stream and each gate beside its q head in raw, take a launch a row in row order once the call holds one row or a row reaches gated_shared_from.
    // The rule reads a row's own history, so a row has the same bits alone and beside others; views that take the tiles and every other call take the base's four calls.
    void gated_attention_layer(const GatedLayer& in, size_t layer, const KVView* views, size_t n_views, Slice out, int n_head, int n_head_kv, int head_dim, const OutputGate& g) override;
    // The shared gated row's parts a kv head, a part a compute unit, at most the 64 lanes its merge holds one in, and its scratch: the parts, then a slot a q head on a 64-byte boundary.
    size_t gated_shared_parts() const { return std::clamp<size_t>(dev_.caps.compute_units, 1, 64); }
    size_t gated_shared_slots(size_t heads) const { return (attention_parts_bytes(1, heads, gated_shared_parts(), 256) / sizeof(float) + 15) / 16 * 16; }
    size_t gated_shared_bytes(size_t heads) const { return size_mul(size_add(gated_shared_slots(heads), size_mul(heads, 256)), sizeof(float)); }
    // Returns whether it applied `gate`, which only attention with terms takes.
    bool attend(CSlice Q, size_t layer, const KVView* views, size_t n_views, Slice out, int n_head, int n_head_kv, int head_dim, bool twin, const AttentionTerms* terms = nullptr,
                const OutputGate* gate = nullptr);

    // The prompt tile a call of heads head_dim wide over storage s takes, its rows a block, its threads and the call's tiles, counted once it launches (attention_tiles).
    struct AttentionTileShape {
        Ruled rule;
        Kernel k;
        unsigned rows, threads;
        int tiles;
    };
    // Chooses the tile for the views in `wide`, five numbers each as attention_tiles takes them, and writes each view's first tile there.
    AttentionTileShape attention_tile_shape(int head_dim, int n_head, const GpuKVStorage<Api>& s, std::vector<int32_t>& wide) const;
    // The prompt tile over `nviews` descriptors {row0, nq, length, table offset, first tile}, pt.tiles tiles of pt.rows rows in all, causal or, at 64-wide heads, non-causal; attention and the dense rows of sparse attention share it.
    void attention_tiles(const AttentionTileShape& pt, const float* q, float* o, const void* kc, const void* vc, const int* tp, const int* wv, int nviews, int n_head, int n_head_kv, int kh,
                         int vh, float scale);

    // Attention with terms: every row on attention_terms (kernels/f32_attention_vec.h), heads 128 wide three query heads a block where a KV head's group divides by three, else one, and heads 256 wide one.
    // The gate and the twin and the shape by head groups and device are described in docs/src/backends-gpu.md (attention with terms).
    void attend_terms(const AttentionTerms& terms, const KVView* views, size_t n_views, const std::vector<int32_t>& ends, Slice out, const float* q, float* o, const void* kc, const void* vc,
                      const int* tp, const int* fp, const int* ep, const int* sp, size_t rows, int n_head, int n_head_kv, int head_dim, int kh, int vh, float scale, const OutputGate* gate);

    // Attention over each row's selection slots through the dense bodies' sparse builds, per-row for heads 128 and 256 wide and chunked otherwise.
    // A row's slots are its group's ids, each a power of two of positions (kernels/f32_attention_chunk.h, slot_token), and its splits follow the slots alone, never the call.
    void sparse_attention(CSlice Q, size_t layer, const KVView* views, size_t n_views, CSlice ids, size_t id_stride, Slice out, int n_head, int n_head_kv,
                          int head_dim, size_t groups, size_t block_size, size_t dense) override;
    void gated_sparse_attention(CSlice Q, size_t layer, const KVView* views, size_t n_views, CSlice ids, size_t id_stride, Slice out, int n_head, int n_head_kv,
                                int head_dim, const OutputGate& g, size_t groups, size_t block_size, size_t dense) override;
    // Returns whether it applied `g` (in the split merge, when every row takes the sparse split path with nsplit > 1).
    bool sparse_attend(CSlice Q, size_t layer, const KVView* views, size_t n_views, CSlice ids, size_t id_stride, Slice out, int n_head, int n_head_kv,
                       int head_dim, size_t groups, size_t block_size, size_t dense, const OutputGate* g);

    // The indexer in Vulkan's design: each view's groups pooled, then at most 16 rows at once scored and selected (docs/src/backends-gpu.md).
    void pool_kv(size_t layer, const KVView* views, size_t n_views, const IndexArgs& index, CSlice key_norm, CSlice cos, CSlice sin, const GroupPositions& positions) override;
    void select_kv(CSlice query, size_t layer, const KVView* views, size_t n_views, Slice ids, const IndexArgs& index, CSlice key_norm, CSlice cos, CSlice sin,
                   const GroupPositions& positions) override;

    DeviceProfile& profile() override { return dev_.profile; }
    DeviceCaps& caps() override { return dev_.caps; }
    uintptr_t address(const Buffer& buffer) override { return (uintptr_t)as_gpu<Api>(buffer).device_ptr(); }
    // The shared gated row's scratch for `heads` q heads as the last call left it: its address, 0 before any, its slots' address and its parts a kv head.
    std::array<size_t, 3> gated_shared_scratch(size_t heads) {
        const size_t base = parts_ ? (size_t)as_gpu<Api>(*parts_).data() : 0;
        return {base, base + gated_shared_slots(heads) * sizeof(float), gated_shared_parts()};
    }

    // The gate+up build for a grid: the wide shared build, two rows a wave and four steps a load, where the grid is resident at that build's occupancy, else the lean one.
    // A type's lean build is step_build of its twin's step_up and the wide build the next kernel (kernels/int16_moe_step.h, LLMX_STEP_UP_CN).
    auto step_up_kernel(int lean, unsigned c, size_t grid) {
        const auto l = step_build(static_cast<Kernel>(lean), c), wide = static_cast<Kernel>(l + 1);
        const int slot = lean >= kMoeStepUpQ4K16 ? (kMoeStepDownQ8 - kMoeStepUpQ4K) / 2 + (lean - kMoeStepUpQ4K16) / 2 : (lean - kMoeStepUpQ4K) / 2;
        return grid <= resident(step_up_per_cu_[c][slot], wide) ? wide : l;
    }
    // The device expert cache (ExpertSlots): the f32 module's mark, wave, pull and round kernels, and a ring a device whose reader fills the waves' misses (backends/expert_ring.hpp).
    bool caches_experts() override { return kernels_[kExpertWave] != nullptr; }
    // The host's copy of kernels/f32_expert_ring.h's ExpertStacks, field for field: each stack's ring entries and slots and its expert's 16-byte units, then the host tier's frames, a frame's units and each stack's first unit in its frame.
    struct ExpertStacks {
        const void* ring[3];
        void* dst[3];
        unsigned long long stride[3];
        const void* frames;
        unsigned long long frame, off[3];
        const void* stage;
        unsigned long long staged;
    };
    static_assert(sizeof(ExpertStacks) == 128 && offsetof(ExpertStacks, dst) == 24 && offsetof(ExpertStacks, stride) == 48 && offsetof(ExpertStacks, frames) == 72 && offsetof(ExpertStacks, off) == 88 && offsetof(ExpertStacks, stage) == 112,
                  "kernels/f32_expert_ring.h's ExpertStacks");
    static constexpr unsigned long long kExpertGathered = ~0ull;  // kernels/f32_expert_ring.h's, a stack whose frames llmx_expert_gather copies
    struct ExpertRuns {
        const void* frames;
        void* dst;
        unsigned long long frame, at;
        unsigned stride, run, pitch;
    };
    static_assert(sizeof(ExpertRuns) == 48 && offsetof(ExpertRuns, frame) == 16 && offsetof(ExpertRuns, at) == 24 && offsetof(ExpertRuns, stride) == 32 && offsetof(ExpertRuns, pitch) == 40, "kernels/f32_expert_ring.h's ExpertRuns");
    // Whether llmx_expert_gather joins stack i's part of a frame: several runs, or one off a 16-byte unit.
    static bool gathered(const ExpertShape& s, size_t i) { return s.stride[i] && (!s.one_run(i) || (s.at[i] + s.part[i].from) % 16); }
    // A layer's slots as a pull addresses them: the ring's entries and the slots by stack, the ring's exchange, and the chunks a pull copies.
    struct RingSlots {
        ExpertStacks st{};
        uint32_t* xchg = nullptr;
        size_t chunks = 0;
        // The pulls read `c`'s frames in place (in_frames).
        void read_frames(const ExpertSlots& c) {
            const ExpertShape shape = c.shape();
            static_assert(sizeof(st.off) / sizeof(st.off[0]) == ExpertShape::kMost, "a frame offset by stack");
            st.frames = c.tier->data(), st.frame = c.tier->pitch() / 16;
            for (size_t i = 0; i < shape.stacks; ++i) st.off[i] = gathered(shape, i) ? kExpertGathered : (shape.at[i] + shape.part[i].from) / 16;
        }
    };
    RingSlots ring_slots(ExpertRing& ring, const ExpertSlots& c);
    // The half's words in `told`, the ring's copy of the exchange in device memory, or null without one (ExpertRing::Landed).
    static const unsigned* near_half(const unsigned* xchg, const uint32_t* half, const Buffer* told);
    // A wave's pull behind its half's ticket, with the card's cache dropped where the wave may have `landed` bytes: `chunks` blocks an expert's stack for each of the half's `pairs`.
    // `told` is the ring's copy of the exchange in device memory, or null (ExpertRing::Landed).
    void launch_pull(unsigned* xchg, uint32_t* half, size_t pairs, unsigned chunks, const ExpertStacks& st, uint64_t seq, const unsigned* pulls, const Buffer* told, bool landed = false);
    // Wave `seq`'s pull, which reads a guessed expert's landed bytes from the half's staging buffer where the ring has one.
    void ring_pull(ExpertRing& ring, const ExpertSlots& c, const RingSlots& r, uint64_t seq);
    // A closing layer's most needed experts move from the slots it gives back into its own, before the lend that returns those (ExpertLend::need, whose words are in the state).
    void keep_experts(const ExpertSlots& c, const ExpertLend& d);
    // One block on the compute stream, which runs every wave, pull and round of the pool's layers.
    void expert_lend(const ExpertSlots& c, const ExpertLend& d) override;
    // A frame locked for every device at the host's own address, so one base and a frame's number reach every frame (kernels/f32_expert_ring.h, ExpertStacks).
    // The handle's drop waits for no stream, so the tier's pins alone keep a frame until no pull or copy may touch it.
    std::shared_ptr<void> pin_frame(void* memory, size_t bytes) override;
    // One engine call of each slot's stacks, off the step's thread; refused before the wave's submission `after` is done, since the engine reads past the device's cache, which holds a pull's bytes until then.
    bool queue_expert_slots(const ExpertSlots& c, const uint32_t* slots, uint8_t* const* dst, const ExpertShape* const* shapes, size_t n, Ticket after) override;
    // Whether this device's pulls read `c`'s tier frames in place: where a pull or llmx_expert_gather takes each stack's part and the tier's registrar pins them for this device's kind (pin_frame).
    // --kernels generic reads every pull from the ring, the twin.
    bool in_frames(const ExpertSlots& c);
    // Whether waves copy `c`'s slots back into frames: a group member's part of a stack in several runs takes a copy engine, whose loss is counted.
    bool copies_back(const ExpertSlots& c);
    // The engine for the copies back is opened once and where pulls read frames in place alone, so a backend with no tiered layer takes none; one that cannot open it copies nothing back.
    void ready_frames(const ExpertSlots& c) override;
    // The word is written through device_ptr(), the address the pull waits on, which may differ from the host's.
    bool ticket_expert_slots(const Buffer& words, size_t at, uint64_t value) override;
    void wait_expert_slots() override;
    // A copy that failed after it was taken is the backend's failure, latched here for its next check.
    bool copies_failed() override {
        if constexpr (!Api::lands) return false;
        else {
            {
                const std::lock_guard<std::mutex> lock(back_.m);
                if (!back_.lost && !back_.ring.failed()) return false;
            }
            return latch(Api::kFailed, "a copy beside the device's work"), true;
        }
    }
    bool lands() const override { return bool(land_.ring); }
    bool runs_again() const override { return true; }
    bool lands_runs(size_t run, size_t pitch, size_t n) const override { return land_.ring && land_.ring.takes_rows(run, pitch, n); }
    bool land(const Piece* pieces, size_t n, Ticket after, Buffer& words, size_t word_off, uint64_t value) override;
    void wait_landings() noexcept override;
    BehindPtr copy_behind(const Piece* pieces, size_t n, Ticket after, bool needed) override;
    void copy_needed(const BehindPtr& b) override;
    void copy_cut(const BehindPtr& b) override;
    BehindAt copy_at(const BehindPtr& b) override;
    bool copies_go_on() override;
    // The host's copy of the kernels' ExpertAdds (kernels/f32.gpu), field for field.
    struct ExpertAdds {
        const unsigned* rows;
        unsigned long long turns;
        unsigned word, by_row;
        unsigned* table;
    };
    static_assert(sizeof(ExpertAdds) == 32 && offsetof(ExpertAdds, turns) == 8 && offsetof(ExpertAdds, word) == 16 && offsetof(ExpertAdds, by_row) == 20 && offsetof(ExpertAdds, table) == 24);
    // What a step of layer `c` adds, of rows of `k` entries, as its first kernel reads it.
    ExpertAdds expert_adds(const ExpertSlots& c, const ExpertRing::Adds& a, size_t k);
    // Where a layer's steps store the picks they counted for the host (ExpertSlots::picks), as the device addresses it, or null.
    static unsigned* picks_table(const ExpertSlots& c);
    bool partial_expert_caches() const override { return Api::partial_expert_caches; }
    // A cached step: route, mark the picks, then rounds of waves and products in ExpertRing::run's order, each round's down products kept as parts until one combine in j order (docs/src/backends-gpu.md, expert cache).
    // `told` where the step already recorded its guesses, one that was given back.
    void cached_step(const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs, Dtype dtype, bool told = false);
    // The routed picks of a cache's step marked, then `go` runs the ring's waves, pulls and rounds (ExpertRing::run); a round leaves each entry's slot in expert_ids_.
    template <class Go>
    void ring_step(const MoeStep& m, size_t nin, size_t rows, RowRuns runs, Go&& go, bool told = false);
    // A second run's picks (MoeStep::again): each entry's slot, or none with weight 0, for the products, and the record of the picks, which the ring's reader hands the tier.
    const unsigned* seated(const MoeStep& m, size_t rows);
    // A second run's step in the base's ops, where no fused row takes it: the products of the entries in slots, joined as a cache's step joins its rounds'.
    void again_step(const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs, Dtype dtype);
    // A prompt's picks at the layer join its counts, the net answers at its half to be judged, and as it ends the net's answer joins the adds the step's last waves rank by and the counts of its request's answers.
    struct ExpertExpect {
        const float* net;
        const unsigned* ids;
        unsigned *seen, *state, *table;
        float* work;
        unsigned n_expert, hidden, k, flags, picks, answers, whole;
        float one;
        unsigned ask;
    };
    static_assert(offsetof(ExpertExpect, n_expert) == 6 * sizeof(void*) && sizeof(ExpertExpect) == 88, "ExpertExpect mirrors the kernel's argument");
    static_assert(ExpertNet::kMostExperts == gpu_shape::kExpectExperts && ExpertNet::kMostHidden == gpu_shape::kExpectHidden && ExpertNet::kShares == gpu_shape::kExpectShares && ExpertNet::kSumLanes == gpu_shape::kExpectSumLanes && ExpertNet::kAnswerLanes == gpu_shape::kExpectAnswerLanes, "the file's bounds and the launches' lanes are the kernels'");
    static_assert(2 * ExpertNet::kSets * gpu_shape::kExpectMost <= 1u << 28, "the answers of every set fit a flag word's adds");
    static_assert(unsigned(ExpertNet::Ask::half) == 1 && unsigned(ExpertNet::Ask::whole) == 2 && unsigned(ExpertNet::Ask::weighed) == 3, "the kernel's kAsk");
    void ask_net(const ExpertSlots& c, const unsigned* ids, unsigned* state, size_t k, RowRuns runs);
    bool asks_net() const override { return true; }
    // One row's picks pulled into slots in one round, each entry's slot for the fused kernels behind it.
    const unsigned* pull_slots(const MoeStep& m, size_t nin, RowRuns runs);
    // The guess kernel takes a BF16 router of whole eight-value steps, one stream or four; a refusal counts as guess_shape.
    bool takes_guess(const ExpertAhead& a, size_t nin) override;
    // The tests' bound on the guess's resident workgroups, below the device's own.
    void guess_cap(size_t cap) { guess_cap_ = cap; }
    struct ExpertGuess {
        const unsigned char* w;
        const float *x, *norm, *bias, *fn, *base, *scale;
        void* scratch;
        unsigned long long *line, from;
        unsigned nin, nout, rows, streams, rule, target, distance;
        float eps, mix_eps;
    };
    static_assert(offsetof(ExpertGuess, from) == 9 * sizeof(void*) && sizeof(ExpertGuess) == 120, "ExpertGuess mirrors the kernel's argument");
    // Records the guesses of the coming layers, the nearest first and each its own launch, since a grid that waits for its own blocks must be resident at once.
    // The tier's planner reads each record as it comes, and the ring's reader the nearest one's for a copy ahead.
    void foretell(ExpertRing& ring, const ExpertSlots& c, const CSlice& x, uint64_t pass, size_t nin, size_t rows, size_t k);
    // Records the guess of layer a.layer's experts from the residual x: the rows' scale and mix, then its router in fixed point, whose last block writes the record (docs/src/backends-gpu.md, expert cache).
    // One launch where its grid is resident at once, which its wait for the mix needs, else the mix as a launch of its own before it.
    bool foretell(const ExpertAhead& a, const ExpertSlots& c, const CSlice& x, uint64_t pass, size_t nin, size_t rows);
    // The tests' call for the guess alone, as a step of `c` records it.
    void guess_experts(const ExpertSlots& c, CSlice x, uint64_t pass, size_t nin, size_t rows);
    // Around a pass that records between two waves of a cached step (ExpertRing::finish): the step's round and parts change places with a pair that pass may write, and `bytes` of device memory keep the step's flags.
    const Buffer& set_round_aside(size_t bytes);
    void take_round_back();
    // A cache's step whose experts are all in slots needs no wave: one lookup after the route gives the fused kernels each pick's slot and the host a word, the step's number above its count of picks outside a slot.
    // The lookup: each entry's slot, or none, for the products, and the step's output saved for a step that is given back.
    const unsigned* look_slots(const Ruled& rule, const ExpertSlots& c, const unsigned* ids, size_t entries, size_t n_expert, const float* y, size_t width, size_t k, const ExpertRing::Adds& adds);
    // Whether the latest lookup found every pick in a slot, counted for the layer either way: the host reads the word from host memory once the device wrote it, with no call of the device.
    // A lookup that does not answer in kGridTimeoutMs fails the step.
    bool look_hit(const MoeStep& m, size_t entries, size_t rows, const ExpertRing::Adds& adds);
    // Whether a step of these runs asks the end net at all, at a prompt's half or its end.
    static bool net_asked(RowRuns runs);
    // The expert_slots row where a cache's step takes the lookup and the fused kernels: it states kSlotsCover where it expects every row's picks in slots kLookCover of the time (ExpertSlots::cover), since one that does not runs twice.
    // Several rows the expert-grouped kernels take keep the cache's step, since their group table holds experts and not slots, and so does a held step, whose waves keep and close its layer in the host's tier.
    Ruled lookup_step(const MoeStep& m, const Ruled& fused, size_t nin, size_t rows, RowRuns runs, Dtype dtype) const;
    // The fused step's row (kMoeStepRows) where it is live and fused_step or ungated_step holds the step, asked and not yet counted; `refused` takes their reason where they do not.
    Ruled fused_row(const MoeStep& m, CSlice h, size_t nin, size_t rows, RowRuns runs, Dtype dtype, const char*& refused) const;
    // Where the fused step's row takes a step, it is three launches (docs/src/backends-gpu.md): route with row gate and twin of h, every gate and up with their SiLU, the down with combine and shared down.
    // Each output keeps the bits of the base's ops (Backend::moe_step), which run every other step and every step under --kernels generic.
    void moe_step(const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs = {}, Dtype dtype = Dtype::f16) override;
    static constexpr size_t kRouteNormIn = 16 * kThreads;   // kernels/f32_route_step.h, the row route_step's input norm holds in shared memory
    // Whether a step has the shape the fused kernels hold (docs/src/backends-gpu.md, moe_step), h and every output in device memory.
    // One token row's router, a softmax one of whole groups of 64 experts, on a device of 64 or 32 lanes runs as one launch, its rows as exact_row gives them, a wave each, the last block out picking (kernels/f32_route_step.h).
    void moe_router(const MoeStep& m, Slice h, size_t nin, size_t rows, RowRuns runs) override;

    // The reasons a fused step gives for a step it has no kernel for (Fallback::fused_step).
    static constexpr const char *kWhyLayout = "a repacked matrix", *kWhyRule = "its routing rule or activation", *kWhyShape = "its shape", *kWhyRouter = "its router's or row gate's type", *kWhyTypes = "its experts' types",
                                *kWhyShared = "its shared expert's types at this dtype", *kWhyBuild = "a kernel this device has no build of", *kWhyHost = "an operand in host memory";
    // Why llmx_moe_step_up_mxfp4 and its down do not take one generated row's step of the step_ungated row's types and bounds, as fused_step says it; the router keeps its own launch, so its rule is free.
    const char* ungated_step(const MoeStep& m, CSlice h, size_t nin, RowRuns runs) const;
    // Why the fused step does not take a decode step its row holds, null where it takes it, and empty where a rule and not a missing kernel leaves the step to the base's products.
    const char* fused_step(const MoeStep& m, CSlice h, size_t nin, size_t rows, RowRuns runs, Dtype dtype) const;

    // The kernels launched since the last reading, by name, and their counts.
    // One pull over an exchange and stacks a test laid out (GpuExpertPull).
    void pull_experts(const GpuExpertPull& p);
    std::map<std::string, size_t> take_launches() override {
        std::map<std::string, size_t> m;
        for (size_t k = 0; k < kKernels; ++k)
            if (launched_[k]) m[kKernelRows[k].name] = launched_[k];
        std::fill(std::begin(launched_), std::end(launched_), size_t(0));
        return m;
    }
    // The widest grid of each kernel launched since the last reading, by name, and the most threads a block of it had.
    std::map<std::string, GpuGrid> take_grids() {
        std::map<std::string, GpuGrid> m;
        for (size_t k = 0; k < kKernels; ++k)
            if (grids_[k].blocks) m[kKernelRows[k].name] = grids_[k];
        std::fill(std::begin(grids_), std::end(grids_), GpuGrid{});
        return m;
    }
    // The kernel plan's record since the last reading (Backend::take_kernel_paths): the live rows, each row's calls and its launches by kernel ("hyper_mix:1 llmx_hc_mix_q8c"), each kind of fallback ("hc_resident") and land()'s calls by outcome.
    backend::KernelPaths take_kernel_paths() override {
        backend::KernelPaths p;
        gpu_plan::record_rows(p, live_, ruled_);
        for (size_t id = 0; id < std::size(row_launches_); ++id)
            for (size_t at = 0; at <= gpu_plan::kLaunchSlots; ++at) {
                if (!row_launches_[id][at]) continue;
                const gpu_plan::Row& r = *rule_row(id);
                p.launches[gpu_plan::rule_name(id / gpu_plan::kRuleRows, id % gpu_plan::kRuleRows) + " " + kKernelRows[(at < gpu_plan::kLaunchSlots ? r.need_kernels[at] : r.built) - 1].name] = row_launches_[id][at];
                row_launches_[id][at] = 0;
            }
        gpu_plan::record_unplanned(p, live_, unplanned_, rule_row, [](size_t k) { return kKernelRows[k].name; });
        for (size_t f = 0; f < std::size(fell_); ++f)
            if (fell_[f]) p.fallbacks[kFallbackNames[f]] = fell_[f], fell_[f] = 0;
        for (size_t k = 0; k < std::size(lands_); ++k)
            if (const size_t c = lands_[k].exchange(0, std::memory_order_relaxed)) p.lands[kLandNames[k]] = c;
        return p;
    }
    std::pair<size_t, size_t> take_runs() override {
        const std::pair<size_t, size_t> r{run_launches_, run_builds_};
        run_launches_ = run_builds_ = 0;
        return r;
    }
    void route_only(std::string build) override { route_only_ = std::move(build); }
    void planar_entries_alone(bool alone) { planar_entries_alone_ = alone; }
    // A timing backend sleeps this long between a timed op's start event and its launch: the tests' host that falls behind its device.
    void delay_launches(std::chrono::microseconds delay) override { delay_ = delay; }
    // Points each module's grid guard at fault_ with no deadline, before any kernel runs, so arm later changes only the timeout (kernels/port.h, GridGuard).
    // The modules of assembly have no grid barrier, and a module none of whose waits reads the guard has dropped it.
    void grid_guards() {
        struct Guard {
            unsigned* fault;
            unsigned long long timeout;
        };
        static_assert(sizeof(Guard) == 16 && offsetof(Guard, timeout) == 8, "the layout of GridGuard (kernels/port.h)");
        int khz = 0;
        Api::check(Api::wall_clock_khz(&khz, dev_.index), "wall_clock_khz");
        khz_ = (uint64_t)khz;
        timeouts_[0] = khz_ * kGridTimeoutMs;
        const Guard* const first = new (timeouts_ + 2) Guard{fault_, 0};
        for (const typename Api::Module m : {module_, int16_module_, dot_module_}) {
            void* at = nullptr;
            size_t bytes = 0;
            if (m && Api::module_global(&at, &bytes, m, "llmx_grid_guard") == Api::kSuccess && bytes == sizeof(Guard)) {
                guard_copy(at, first, sizeof(Guard), HostEnd::src);
                guards_.push_back(static_cast<char*>(at) + offsetof(Guard, timeout));
            }
        }
        Api::check(Api::stream_sync(stream_), "stream_sync");
    }
    // Copies the armed or the zero timeout into every guard on the stream, in order with the work around it; the host slots are not rewritten while a copy may read them.
    // A grid barrier already waiting when sharing starts keeps the timeout it read.
    void arm(bool on, bool say) {
        for (char* at : guards_) guard_copy(at, &timeouts_[on ? 0 : 1], sizeof(uint64_t), HostEnd::src);
        armed_ = on;
        if (say)
            core::note(on ? "%s%s is shared with another process: grid barriers end at a %u s deadline" : "%s%s is no longer shared: grid barriers wait without a deadline",
                         Api::prefix.c_str(), ordinal().c_str(), kGridTimeoutMs / 1000);
    }
    // Arms or disarms the guards where the last reading of sharing differs from what they hold.
    void follow_share() {
        const bool shared = share_.load(std::memory_order_relaxed) & 1;
        if (shared != armed_) arm(shared, true);
    }
    // The tests' deadline of `ms`, armed at once where the guards hold one.
    void barrier_timeout(unsigned ms) {
        flush();
        Api::check(Api::stream_sync(stream_), "stream_sync");
        timeouts_[0] = khz_ * ms;
        if (armed_) arm(true, false), Api::check(Api::stream_sync(stream_), "stream_sync");
    }
    // The tests' answer to whether the device is shared, which the watch no longer overwrites.
    void device_shared(bool shared) { share_.store(kShareInjected | (int)shared); }
    std::optional<DeviceUse> other_use() const override {
        const int answer = share_.load(std::memory_order_relaxed);
        return answer & kShareInjected ? DeviceUse{answer & 1, {}, 0} : Api::other_use(dev_);
    }
    // The timeout the first guard holds once the queued work and any change of sharing have run, 0 where the modules have no guard.
    // Holds the stream until the host stores `value` or more in the 64-bit word at word_off of host-coherent `words`.
    void wait_word(Buffer& words, size_t word_off, uint64_t value) { hold_wait((uint64_t*)((uint8_t*)as_gpu<Api>(words).device_ptr() + word_off), value); }
    void wait_landed(Buffer& words, size_t word_off, uint64_t value) { hold_landed((uint64_t*)((uint8_t*)as_gpu<Api>(words).device_ptr() + word_off), value); }
    // The fences recorded behind waits for landed bytes (hold_landed).
    uint64_t landed_fences() const { return landed_fences_; }
    uint64_t grid_timeout() {
        flush();
        Api::check(Api::set_device(dev_.index), "set_device");
        follow_share();
        if (!guards_.empty()) guard_copy(&timeouts_[2], guards_[0], sizeof(uint64_t), HostEnd::dst);
        Api::check(Api::stream_sync(stream_), "stream_sync");
        return guards_.empty() ? 0 : timeouts_[2];
    }
    // The last held row launch as its walk of a group of `members`, whose slots, signals and tile counters are the caller's (rocm_walk_alone); false where no walk serves it.
    bool walk_alone(const Buffer& peers, const Buffer& tiles, Slice rows, size_t n, int members, int rank, unsigned tile) {
        constexpr unsigned long long kTick = 100000, kTimeout = 1000 * kTick;   // wall-clock ticks, about 1 ms and 1 s at 100 MHz
        return push_rows(f32(rows), n, GroupTail{as_gpu<Api>(peers).data(), (unsigned*)as_gpu<Api>(tiles).data(), 0, n, members, rank, tile, 1u, f32(rows), kTimeout, kTick, kWalkTakers, 1});
    }
    // Marks the kept twin of the `values` floats at x as their only whole copy, which a striped norm leaves (forget_twins).
    void sole_twin(CSlice X, size_t values);

private:
    // Whether a row of n values takes lane_row: one chain a lane unit, on a cluster at most the chains a lane of 16 holds at the widest row max (step_chains).
    bool step_lanes(const TwinKernels& tk, size_t n, size_t max) const {
        const size_t units = max / tk.block_values * tk.row_lanes, chains = units > 32 ? 4 : units > 16 ? 2 : 1;
        return tk.row_lanes && tk.row_chains == 1 && n % tk.block_values == 0 && row_cluster(tk, n) <= 16 * chains;
    }
    // The chain count's build a lane_row row of n values takes, 0, 1 or 2 for one, two or four chains a lane: its routed cluster over 16 lanes (kernels/int16_hc.h, LLMX_STEP).
    unsigned step_chains(const TwinKernels& tk, size_t n) const {
        const unsigned cl = tk.row_lanes ? row_cluster(tk, n) : 0;
        return cl > 32 ? 2 : cl > 16 ? 1 : 0;
    }
    static constexpr unsigned kChunks = 16;   // a row's attention chunks at most (kernels/f32.gpu)
    static constexpr unsigned kNormThreads = 1024;   // the held norms' block (kernels/f32.gpu)
    static constexpr size_t kNormPart = 256;        // the values a held norm's part writes, where the measured gain levels off
    static constexpr size_t kRowsOut = 8, kRowsIn = 8;   // the blocked exact product's outputs and rows a block (kernels/f32.gpu)
    static constexpr size_t kTileOut = 64, kTileOutTall = 128, kTileRows = 64, kTileRowsTall = 128;   // the prompt tile's outputs, its tall build's, its rows and the K-quants' square build's (kernels/int16.gpu)
    static_assert(kTileRows == 64, "split_tiles_of counts the prompt tile's rows");
    static constexpr unsigned kStreamLanes = 64;   // a routed stream block's lanes, an output each, so its grid is the tile's (kernels/int16_routed.h, routed_stream)

    // Pinned host memory in slots, which copies read: a slot is taken again once the ticket that last read it retires.
    struct Ring {
        std::array<BufferPtr, kRingSlots> slots{};
        std::array<Ticket, kRingSlots> tags{};
        std::array<bool, kRingSlots> dirty{};   // read by work launched since the last submission
        size_t slot = 0, used = 0;
        // `bytes` are at most a slot's: arg(), pass_arg() and the staging calls cut what is wider.
        void* take(GpuBackend<Api>& b, size_t bytes) {
            const size_t cap = slots[0]->size();
            bytes = (bytes + 255) & ~size_t(255);
            if (used + bytes > cap) {
                // The next slot waits for the ticket that last covered its readers, and a slot read since the last submission has none yet, so only then does a wrap submit.
                // A stage never fills every slot, so a wrap is not a flush point (docs/src/backends-gpu.md, records).
                slot = (slot + 1) % kRingSlots;
                // Not submit(): a call may hold pass values it took before this wrap.
                if (dirty[slot]) {
                    b.raise_failed();
                    b.record();
                }
                b.wait(tags[slot]);
                used = 0;
            }
            void* p = (uint8_t*)as_gpu<Api>(*slots[slot]).data() + used;
            used += bytes;
            dirty[slot] = true;
            return p;
        }
        // Whether p, a take's start, begins its slot: each slot is its own pinned block, so nothing taken before continues into it, wherever the driver placed the blocks.
        bool starts_slot(const void* p) const { return p == as_gpu<Api>(*slots[slot]).data(); }
        void tag(Ticket t) {
            for (size_t i = 0; i < kRingSlots; ++i)
                if (dirty[i]) tags[i] = t;
            dirty = {};
        }
    };
    // A pass's values in device memory (pass_arg): their bytes, and where they sit until the caller's next submission.
    struct Upload {
        std::vector<uint8_t> bytes;
        const void* at = nullptr;
    };
    static constexpr size_t kUploads = 16;   // sets kept for a later layer to find: attention's, the KV write's, the positions, the conv and delta tables and the ids
    // pass_arg's device memory, taken in order from the start at each submission of the caller and written only by copies on the stream, so it is reused without a wait.
    struct PassBlock {
        BufferPtr buffer;
        std::vector<BufferPtr> outgrown;   // blocks a growth replaced, kept to the end of the submission, whose earlier calls still read them
        size_t used = 0;
        size_t copy = SIZE_MAX, copied = 0;   // the held copy of the sets since the last flush, its index in ops_, and the bytes it spans with their rounding
    };

    // A 32-bit kernel argument, refused past it.
    static unsigned u32(size_t v) {
        if (v > UINT32_MAX) throw std::runtime_error(Api::prefix + "a value past 32 bits");
        return (unsigned)v;
    }
    // An indexer call's views on one storage, checked as the CPU and Vulkan check them before any launch: their blocks in device memory, each view's first block and first row, and the group positions.
    struct IndexCall {
        GpuKVStorage<Api>* s = nullptr;
        float* aux = nullptr;
        const float *w = nullptr, *cs = nullptr, *sn = nullptr;
        const int* blocks = nullptr;
        const unsigned* gpos = nullptr;
        const unsigned char* of = nullptr;
        unsigned streams = 0;
        std::vector<size_t> first, row0, gpos_at;
        size_t rows = 0, longest = 0, max_rows = 0, rope_values = 0;
        unsigned long long block_floats = 0;
        unsigned rows_floats = 0;
    };
    // The groups a view's rows complete, counted from its first held position (pooled_groups).
    static size_t new_groups(const KVView& v, size_t c) { return pooled_groups(size_add(v.length, v.nq), v, c) - pooled_groups(v.length, v, c); }
    IndexCall index_call(size_t layer, const KVView* views, size_t n_views, const IndexArgs& index, CSlice key_norm, CSlice cos, CSlice sin, const GroupPositions& positions,
                         bool selecting);
    // The words of this API's refusals (backends/op_checks.hpp).
    static op_checks::Refusals refusals() { return {Api::prefix}; }
    // An operand of `count` floats, inside its allocation.
    static void floats(const CSlice& s, size_t count);
    void topk_select(Slice ids, CSlice scores, CSlice lens, size_t rows, size_t n, size_t stride, size_t picks, uint32_t offset, unsigned mode, size_t block_size, size_t items);
    // The pooled rows a call's rows read (kernels/f32_indexer.h, pooled_at): for each row the offset of its view's block ids in the table and its position plus one, then the ids.
    struct PooledTable {
        const float* aux = nullptr;
        const unsigned* rows = nullptr;
        unsigned tokens = 1, width = 0, rows_floats = 0;
        unsigned long long block_floats = 0;
    };
    // With `tokens` the table reads the layer's token rows, which are dim wide, in place of its pooled rows.
    PooledTable pooled_table(size_t layer, const KVView* views, size_t n_views, size_t rows, size_t dim, const char* op, bool tokens);
    // The groups every view's rows complete, pooled into their rows of the auxiliary blocks in one launch, a block a group (kernels/f32_kv_index.h, llmx_kv_index_pool).
    void pool_views(const IndexCall& c, const KVView* views, size_t n_views, const IndexArgs& index);
    static constexpr size_t kSelectRows = 16, kSelectSlice = 1024, kSelectRowWords = 5124, kSelectBarWords = 16, kSelectCoopMaxSlices = 32;   // a selection's rows at most and the wide/coop state layout (kernels/f32.gpu)

    // Each scratch buffer's bytes for a call, the one formula its grow site and scratch_bytes share (docs/src/backends-gpu.md, Scratch).
    static size_t attention_parts_bytes(size_t rows, size_t heads, size_t parts, size_t dim) {
        return size_mul(size_mul(size_mul(rows, heads), parts), size_mul(dim + 2, sizeof(float)));
    }
    // The per-row kernel's splits of a call whose longest row is `longest` positions, within the profile's limit for the head width.
    size_t attention_splits(size_t dim, size_t longest) const {
        const DeviceProfile& p = dev_.profile;
        const size_t chunk = std::max<size_t>(1, p.attention_split_chunk), most = dim == 256 ? p.attention_split_max_wide : p.attention_split_max;
        return std::min(most, std::max<size_t>(1, (longest + chunk - 1) / chunk));
    }
    // The rows a pass's per-row kernel takes at once, priced (scratch_sizes): its replies and one view short of the prompt tile; more take turns in that buffer (attend).
    size_t per_row_rows(size_t replies) const { return size_add(replies, std::max<size_t>(1, dev_.profile.attention_tile_rows) - 1); }
    // A sparse row's slots a split, doubled from the profile's until the splits fit a block.
    size_t sparse_split_ids(size_t slots) const {
        size_t ids_per = std::max<size_t>(1, dev_.profile.sparse_split_ids);
        while ((slots + ids_per - 1) / ids_per > kThreads) ids_per *= 2;
        return ids_per;
    }
    // The sink's scratch for a chunk of rows of at most 32 MiB: the scores by kept row and head, each tile's maxima, the kept rows and their two counts (kernels/f32.gpu).
    struct SinkLayout {
        size_t chunk, den_at, kept_at, counts_at, need;
    };
    static SinkLayout sink_layout(size_t rows, size_t named, size_t heads) {
        // A row's maxima a head of each tile of kSparseFewWide kept rows, the narrower pair's tile, since a call's last chunk may take that pair.
        const size_t dens = size_mul(heads, std::max<size_t>(1, (named + kSparseFewWide - 1) / kSparseFewWide));
        const size_t row_bytes = size_add(size_mul(size_add(size_mul(named, heads), dens), 4), size_mul(size_add(named, 1), 8));
        const size_t chunk = std::min(rows, std::max<size_t>(1, ((size_t)32 << 20) / row_bytes));
        const size_t pt_bytes = size_mul(size_mul(chunk, named), heads * 4), den_bytes = size_mul(chunk, dens * 4), kept_bytes = size_mul(size_mul(chunk, named), 8);
        const size_t den_at = pt_bytes, kept_at = (den_at + den_bytes + 7) / 8 * 8, counts_at = kept_at + kept_bytes;
        return {chunk, den_at, kept_at, counts_at, counts_at + size_mul(chunk, 8)};
    }
    // The hyper-connection mix's scratch: two barrier counters, each stream's root, the twin's scales and the twin, for a launch's columns.
    struct HcLayout {
        size_t cols, rr_at, nd_at, nq_at, need;
    };
    static HcLayout hc_layout(size_t cols, size_t streams, size_t width) {
        const size_t rr_at = 64, nd_at = rr_at + (cols * streams * sizeof(float) + 15) / 16 * 16,
                     nq_at = nd_at + (cols * width / 32 * sizeof(float) + 15) / 16 * 16;
        return {cols, rr_at, nd_at, nq_at, nq_at + cols * width * sizeof(short)};
    }
    static size_t moe_out_bytes(size_t entries, size_t width) { return size_mul(size_mul(entries, width), sizeof(float)); }
    // The fused moe_step's shared act twin: `rows` ff-value rows of int8, then their block scales from the half.
    static size_t step_twin_bytes(size_t rows, size_t ff, bool int8) { return (int8 ? 2 : 4) * std::max<size_t>(2048, size_mul(rows, ff)); }
    // A grouped call's table: its groups, its entries, and the places llmx_moe_places writes for each expert.
    static size_t moe_tab_bytes(size_t groups, size_t entries) { return size_mul(size_add(size_add(size_mul(4, groups), entries), 2 * (gpu_shape::kGroupExperts + 1)), sizeof(unsigned)); }
    static size_t tile_partials_bytes(size_t parts, size_t rows, size_t outputs) { return size_mul(size_mul(size_mul(parts, rows), outputs), sizeof(float)); }
    // The rows a split tile call launches at once: all of them where partials_ holds their parts or grows to, else, on a device that refuses the larger buffer, the whole workgroup rows (`least`) the kept one holds.
    // A refused size is asked for again only once memory was freed since; a call of which not one turn fits fails as the allocation does (docs/src/backends-gpu.md, split_turn).
    size_t split_turn(size_t parts, size_t rows, size_t outputs, size_t least) {
        const size_t row = tile_partials_bytes(parts, 1, outputs), need = size_mul(row, rows), held = partials_ ? partials_->size() : 0;
        if (held >= need) return rows;
        const size_t frees = graves_->free_rounds();
        if (need < partials_refused_ || frees != partials_refused_at_) {
            try {
                partials_ = alloc(need, Memory::device);
                if (need >= partials_refused_) partials_refused_ = SIZE_MAX;
                return rows;
            } catch (const DeviceOutOfMemory&) {
                partials_refused_ = need, partials_refused_at_ = frees;
            }
        }
        least = std::min(least, rows);
        const size_t turn = std::max(held / row / least * least, least);
        if (held < size_mul(row, least)) partials_ = alloc(size_mul(row, least), Memory::device);
        fell_back(Fallback::split_turns, [&] { return ordinal() + ": a split product of " + std::to_string(rows) + " rows runs " + std::to_string(turn) + " rows at a time: no memory for " + std::to_string(need) + " bytes of its parts"; });
        return turn;
    }
    static size_t score_rows(size_t rows, size_t groups) { return std::min(rows, std::max(kSelectRows, kScoreBytes / std::max<size_t>(1, size_mul(groups, sizeof(float))))); }
    // The indexer's scores of the rows one scoring launch takes, bounded by the call's longest view.
    static size_t select_score_bytes(size_t rows, size_t longest, size_t compression) {
        const size_t row_bytes = size_mul(longest / std::max<size_t>(1, compression), sizeof(float));
        return std::min(size_mul(rows, row_bytes), std::max(size_mul(kSelectRows, row_bytes), kScoreBytes));
    }
    static size_t select_state_bytes(size_t slices) { return size_mul(size_add(kSelectRows * (kSelectRowWords + kSelectBarWords), size_mul(size_mul(kSelectRows, slices), 2)), sizeof(uint32_t)); }
    size_t argmax_parts_bytes(size_t rows, size_t n) const {
        const size_t slice = std::max<size_t>(1, std::min(dev_.profile.argmax_slice, n));
        return size_mul(size_mul(rows, (n + slice - 1) / slice), 2 * sizeof(float));
    }
    // A twin of `blocks` blocks of 32 values: its codes, then a scale a block, then a block's two half sums (TwinPlanes).
    static size_t twin_bytes(size_t blocks, bool int8) { return size_add(size_add(size_mul(blocks, int8 ? 32 : 64), size_mul(blocks, sizeof(float))), size_mul(blocks, int8 ? 4 : 8)); }
    // Where a twin of `total` blocks lies from `base`, each plane indexed by twin block (TwinMap): the codes, the scales, and each block's two half sums as kernels/quant.h's twin_sums writes them.
    struct TwinPlanes {
        uint8_t* q;
        float* d;
        void* s;
    };
    static TwinPlanes twin_planes(uint8_t* base, size_t total, bool int8) {
        float* d = (float*)(base + size_mul(total, int8 ? 32 : 64));
        return {base, d, d + total};
    }
    // The scratch buffers in one order, and what passes of widths `w` grow each to.
    static constexpr size_t kScratchBuffers = 20;
    using ScratchSizes = std::array<size_t, kScratchBuffers>;
    BufferPtr* scratch_buffer(size_t i) {
        BufferPtr* const held[kScratchBuffers] = {&parts_, &sparse_, &moe_out_, &step_counter_, &step_twin_, &moe_tab_, &delta_counter_, &staged_,
                                                  &partials_, &scores_, &argmax_parts_, &select_state_, &hc_scratch_, &twin_[0], &twin_[1], &expert_ids_, &topk_work_, &parts_aside_, &ids_aside_, &dot_rows_};
        return held[i];
    }
    // The candidates a mode-0 selection of `rows` rows keeps between its chunks and their merge (topk_select), 0 where it runs a block a row.
    size_t topk_work_bytes(size_t rows, size_t items, size_t picks) const {
        const size_t chunk = dev_.profile.topk_chunk, chunks = chunk && picks && picks <= chunk ? items / chunk : 0;
        return chunks >= 2 ? size_mul(size_mul(rows, size_mul(chunks, picks)), sizeof(unsigned)) : 0;
    }
    ScratchSizes scratch_sizes(const PassWidths& w) const {
        ScratchSizes z{};
        const size_t R = w.rows, H = w.heads, D = w.head_dim;
        const bool vec = D == 128 || D == 256;
        if (!R) return z;
        size_t parts = 0;
        if (w.dense_attention && H) {
            // The chunk kernel runs only heads other than 128 and 256 wide; those take the per-row kernel in turns and the fused decode attention's one row of splits.
            if (vec) parts = std::max(attention_parts_bytes(std::min(R, per_row_rows(w.reply_rows)), H, attention_splits(D, w.context), D), attention_parts_bytes(1, H, dev_.profile.attention_split_max_wide, D));
            else parts = attention_parts_bytes(R, H, kChunks, D);
            // Attention with terms keeps every row's parts at once, at most 16 a row (attend_terms).
            if (w.attention_terms) parts = std::max(parts, attention_parts_bytes(R, H, 16, D));
            if (D == 256 && w.context >= dev_.profile.gated_shared_from) parts = std::max(parts, gated_shared_bytes(H));
        }
        if (w.sparse_ids && H) {
            const size_t ids_per = sparse_split_ids(w.sparse_ids);
            parts = std::max(parts, attention_parts_bytes(R, H, vec ? (w.sparse_ids + ids_per - 1) / ids_per : kChunks, D));
        }
        if (w.relative_attention && H) {
            const size_t most = gpu_shape::rel_parts(u32(std::min<size_t>(w.context, UINT32_MAX)));
            if (most > 1) parts = std::max(parts, attention_parts_bytes(std::min(R, rel_slice_rows(H, most, D)), H, most, D));
        }
        z[0] = parts;
        if (w.sparse_named && H) z[1] = sink_layout(R, w.sparse_named, H).need;
        const size_t entries = size_mul(R, w.routed);
        if (entries) {
            z[2] = moe_out_bytes(w.shared_ff && dot_module_ ? size_add(entries, R) : entries, w.expert_out);
            // The grouped builds take groups of 2 entries at the least, and every entry may be the one of its expert.
            z[5] = moe_tab_bytes(size_add(size_add((entries + 1) / 2, entries), (R + 7) / 8), entries);
            if (w.expert_cache) {
                const size_t apart = std::max(w.reply_rows, w.apart_rows), picks = size_mul(apart, w.routed);
                z[15] = size_mul(entries, sizeof(unsigned));
                z[17] = moe_out_bytes(w.shared_ff && dot_module_ ? size_add(picks, apart) : picks, w.expert_out);
                z[18] = size_mul(picks, sizeof(unsigned));
            }
        }
        if (w.shared_ff && dot_module_) {
            z[3] = 64;
            z[4] = step_twin_bytes(R, w.shared_ff, false);
        }
        z[6] = kDeltaCounters * sizeof(unsigned);
        z[7] = size_mul(size_mul(w.logit_rows, w.vocab), sizeof(float));
        // The drafter's product runs draft_products rows for each pass row and splits at the pass's own rows.
        const size_t draft_rows = size_mul(R, w.draft_products);
        size_t partials = std::max(split_partials_most(dev_.profile, dev_.caps, R, w.product_in, w.product_out, kTileOut),
                                   size_mul(w.draft_products, split_partials_most(dev_.profile, dev_.caps, R, w.draft_in, w.draft_out, kTileOut)));
        for (const PassWidths::Group& g : w.product_groups) partials = std::max(partials, split_partials_group(dev_.profile, dev_.caps, R, g.in, g.out, kTileOut));
        z[8] = tile_partials_bytes(1, 1, partials);
        if (w.index_compression) {
            const size_t scored = w.context / w.index_compression;
            z[9] = select_score_bytes(R, w.context, w.index_compression);
            if (scored >= std::min(dev_.profile.select_wide_from, dev_.profile.select_coop_from)) z[11] = select_state_bytes(std::max<size_t>((scored + kSelectSlice - 1) / kSelectSlice, kSelectCoopMaxSlices));
        }
        if (w.logit_rows && w.vocab > std::max<size_t>(1, dev_.profile.argmax_slice)) z[10] = argmax_parts_bytes(w.logit_rows, w.vocab);
        if (w.streams) z[12] = hc_layout(std::min(R, size_t(gpu_shape::kHcQ8Rows)), w.streams, w.mix_width).need;
        const size_t topk_items = w.topk_compression ? (w.context + w.topk_compression - 1) / w.topk_compression : w.topk_items;
        z[16] = topk_work_bytes(R, topk_items, w.topk_picks);
        // A drafter's candidates' head rows, of every sequence a chain drafts.
        if (w.dot_ids) z[19] = gpu_plan::dot_rows_bytes(w.dot_groups, size_mul(size_mul(w.dot_ids, w.dot_width), sizeof(float)));
        // A twin slot holds a product's rows, a prompt's padded to an odd multiple of 4 in each of the map's regions (twin_map), or a routed call's entries, at the 16-bit class's bytes.
        const size_t pad = TwinMap::kRegions * 7;
        z[13] = z[14] = twin_bytes(std::max({size_mul(size_add(R, pad), w.product_in / 32), size_mul(size_add(entries, pad), w.expert_in / 32), size_mul(size_add(draft_rows, pad), w.draft_in / 32)}), false);
        return z;
    }
    // The bytes hipMalloc takes for `bytes`, at the units probe_memory read: whole words, then its pages.
    size_t alloc_bytes(size_t bytes) const { return graves_->units.rounded((bytes + 3) & ~size_t(3)); }
    // The allocation units from fresh allocations, and the runtime's private scratch from the kernels' private bytes a lane, read once at construction.
    // Where the free figure also moves with other processes the allocations count by the pages they lie in (Api::device_page), else by the figure's fall.
    void probe_memory() {
        const auto taken = [&](size_t bytes, size_t n) -> size_t {
            const size_t page = Api::device_page();
            size_t before = 0, after = 0, total = 0, made = 0;
            std::vector<void*> p(n, nullptr);
            if (!page && Api::mem_info(&before, &total) != Api::kSuccess) return 0;
            while (made < n && Api::malloc(&p[made], bytes) == Api::kSuccess) ++made;
            const bool read = page || Api::mem_info(&after, &total) == Api::kSuccess;
            std::set<uintptr_t> pages;
            for (size_t i = 0; i < made; ++i) {
                if (page)
                    for (uintptr_t at = (uintptr_t)p[i] / page; at <= ((uintptr_t)p[i] + bytes - 1) / page; ++at) pages.insert(at);
                free_memory<Api>(p[i], Grave::device);
            }
            if (!read || made < n) return 0;
            return (page ? pages.size() * page : before - std::min(before, after)) / n;
        };
        if (const std::string moved = graves_->units.probe(taken); !moved.empty()) core::note_detail("%s: %s", ordinal().c_str(), moved.c_str());
        int most = 0;
        for (typename Api::Function k : kernels_) {
            int v = 0;
            if (k && Api::function_local_bytes(&v, k) == Api::kSuccess) most = std::max(most, v);
        }
        driver_scratch_ = most > 0 ? alloc_bytes(size_mul(size_mul((size_t)most, dev_.lanes_resident), std::max(1u, dev_.caps.compute_units))) : 0;
    }

    // Where a write's rows land: each row's KV block and token slot, read by the kernels from the pass block (pass_arg).
    struct KvTargets {
        GpuKVStorage<Api>* s = nullptr;
        size_t rows = 0;
        void* kc = nullptr;
        void* vc = nullptr;
        const int* blocks = nullptr;
        const int* slots = nullptr;
        int k_half = 0, v_half = 0;
    };
    KvTargets kv_targets(size_t layer, const KVView* views, size_t n_views);
    // Host values a kernel reads, copied into the argument ring.
    const void* arg(const void* src, size_t bytes);
    // Values a kernel reads, copied into device memory on the stream and found again by their bytes, so kernels do not read them over PCIe (docs/src/backends-gpu.md).
    // Each pass of the same calls puts them at the same places, so its kernels' arguments repeat and their runs launch again (runs).
    const void* pass_arg(const void* src, size_t bytes);
    static float* f32(Slice s) { return (float*)as_gpu<Api>(*s.buffer).data() + s.offset; }
    static const float* f32(CSlice s) { return (const float*)as_gpu<Api>(*s.buffer).data() + s.offset; }
    // A weight's scales on the device, null without them (check_weight admits them).
    static const float* scales(const WeightView& w) { return w.scales.buffer ? f32(w.scales) : nullptr; }
    // Whether every weight holds the file's rows, as bytes() reads them; a fused build that reads its weights through bytes() takes a call only where they all do.
    static bool file_rows(std::initializer_list<CSlice> weights) {
        return std::none_of(weights.begin(), weights.end(), [](const CSlice& w) { return w.buffer && as_gpu<Api>(*w.buffer).layout; });
    }
    static bool exp80(CSlice s) {
        return s.buffer && as_gpu<Api>(*s.buffer).layout == kLayoutExp80;
    }
    static bool exp20(CSlice s) {
        return s.buffer && as_gpu<Api>(*s.buffer).layout == kLayoutExp20;
    }
    static bool exp20_down(const Projection* p, size_t count, size_t nin, size_t per, size_t ne) {
        if (!count || !exp20(p->weight.data)) return false;
        if (count != 1 || nin != 640 || per != 1 || ne != 512 || p->weight.type != quant::GGML_TYPE_Q8_0 ||
            p->weight.data.offset || p->rows != 2560 || p->first || p->pitch)
            throw std::logic_error("exp20 requires a whole down stack");
        return true;
    }
    static uint8_t pair_layout(CSlice s) {
        const auto layout = s.buffer ? as_gpu<Api>(*s.buffer).layout : 0;
        return layout == kLayoutExp80 || layout == kLayoutQ4Pair ? (uint8_t)layout : 0;
    }
    static uint8_t expert_pair(const Projection* p, size_t count, size_t nin, size_t per, size_t ne) {
        uint8_t layout = 0;
        for (size_t j = 0; j < count && !layout; ++j) layout = pair_layout(p[j].weight.data);
        if (!layout) return 0;
        if (count != 2 || nin != 2560 || per != 10 || ne != 512) throw std::logic_error("packed experts require whole pairs");
        const uint32_t type = layout == kLayoutQ4Pair ? quant::GGML_TYPE_Q4_K : quant::GGML_TYPE_Q8_0;
        for (size_t j = 0; j < count; ++j)
            if (pair_layout(p[j].weight.data) != layout || p[j].weight.type != type || p[j].weight.data.offset ||
                p[j].rows != 640 || p[j].first || p[j].pitch) throw std::logic_error("incompatible packed expert stack");
        return layout;
    }
    static const uint8_t* bytes(CSlice s) {
        const GpuBuffer<Api>& b = as_gpu<Api>(*s.buffer);
        if (!file_rows({s})) throw std::logic_error(Api::prefix + "a read of a repacked matrix by a kernel that does not know its layout (" + layout_name(b.layout) + ")");
        return (const uint8_t*)b.data() + s.offset * sizeof(float);
    }
    // The weights the products and the embedding read: the types of kTypes, decoded exactly into F32 sums, in whole blocks.
    // A caller passing `experts` takes a scaled type's scales as the CPU's weight_scales admits them, one or one an expert, or a grid at row shift 0 or 7 (check_grid counts it); every other caller refuses scales.
    static const TypeKernels& check_weight(const WeightView& w, size_t nin, const char* what, size_t experts = 0);
    // A grid type's scales against `experts` matrices of `nout` rows, one scale per 128 inputs of every 2^shift rows, as the CPU's fp8_scales counts them.
    static void check_grid(const WeightView& w, size_t nin, size_t nout, size_t experts);
    // The scale arguments a scaled type's exact family takes after its others: a factor's pointer, or a grid's pointer and row shift; routed calls add the step between experts' scales.
    static void put_scales(Args& args, const TypeKernels& kinds, const WeightView& w, size_t experts = 0);
    GpuKVStorage<Api>& storage(const KVView& v) {
        auto* s = dynamic_cast<GpuKVStorage<Api>*>(v.storage);
        if (!s) throw std::runtime_error(Api::prefix + "a KV view of another backend");
        return *s;
    }
    // A product of a type with twins outside the F32 class reads the activations' twin; every other product reads the activations as they are.
    static bool integer(const WeightView& weight, Dtype dtype);
    // A routed call's projections share one kernel, so it takes the twins only when each of them would.
    static bool integer(const Projection* proj, size_t nproj, Dtype dtype);
    // A cap above 0 softcaps the outputs after the product, a host output in device memory before it is copied over (matmul_logits).
    void product(const WeightView& weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nbatch, bool accumulate, RowRuns runs, Dtype dtype,
                 float cap = 0.0f);
    // The tile a call's prompt rows take outside the F32 class, on whole steps of 32 values (half_product), or kKernels where they take none; a fit asks it too, so the launching product counts `row` (took).
    // That is the BF16 tile at bf16, the half tile at f16 and int8, else the type's wide tile on F32 inputs whose weight asks for it (WeightView::wide) or as the plan's stand-in row for a 16-bit tile the module lacks.
    Kernel prompt_tile(const TypeKernels& kinds, const WeightView& weight, const uint8_t* w, const float* x, size_t nin, size_t nbatch, RowRuns runs, Dtype dtype, gpu_plan::Choice* row = nullptr) const;
    // Whether a prompt of `extent` rows reaches the profile's stand_in_rows_from, below which the exact product is faster than the stand-in tile (kStandInRows); a call without runs counts as one prompt.
    uint16_t stand_in_reach(size_t extent) const { return extent >= dev_.profile.stand_in_rows_from ? gpu_plan::kStandInReach : 0; }
    // Use staged rows when the plan covers the product, otherwise use exact_rows.
    // Only the 2048-wide vector loads require aligned rows and 31-bit offsets.
    void rows_launch(const TypeKernels& kinds, const WeightView& weight, const uint8_t* w, const float* x, float* y, unsigned long long nin, unsigned long long nout, unsigned long long nrows, int add);
    // The exact_columns row that takes rows of an exact product on the type's column builds, asked and counted at the launch (exact_columns); past it a call, a prompt's among them, takes the 8-by-8 row block with the same bits.
    Ruled on_columns(const TypeKernels& kinds, size_t rows, size_t nin) const { return ask(gpu_plan::Op::exact_columns, kExactColRows, columns_call((int)kinds.type, rows, nin)); }
    // A column row's call: its rows say kColumnsUpto from two up to the profile's exact_cols_upto (DeviceProfile::exact_on_columns), which a row reads with its rows and width.
    gpu_plan::Call columns_call(int type, size_t rows, size_t nin) const { return {{type, kAnyT, kAnyT}, rows, nin, 1, 1, (uint16_t)(dev_.profile.exact_on_columns(rows) ? gpu_plan::kColumnsUpto : 0)}; }
    // Whether every row of an exact call the column rows hold reaches the column builds, as product and half_product choose: decode columns past any tile but the BF16 tile, whose bits they take, or rows of a call that takes none.
    bool all_columns(const TypeKernels& kinds, const WeightView& weight, const float* x, size_t nin, size_t nbatch, RowRuns runs, Dtype dtype) const;
    // A call's prompt runs on the type's half tile, which rounds the activations to binary16 and sums in F32, or its wide tile on F32 inputs, and its decode columns on the exact product, so a column keeps its bits in any call.
    // The wide tile splits the inner dimension by the run's extent, as the twins' tile does (tile), so adjacent runs share a launch only where their splits agree.
    void half_product(const TypeKernels& kinds, Kernel tile, const WeightView& weight, const uint8_t* w, const float* x, float* y, size_t nin, size_t nout, size_t nbatch, int add, RowRuns runs,
                      bool keep, const Ruled& stood, bool ranged);
    // `ranged` is int8's, whose inputs keep their range: a half tile forms the sums of a row binary16 cannot hold again from F32 inputs; at f16 that overflow is the dtype's own (docs/PRECISION.md, section 5).
    void tile_launch(const TypeKernels& kinds, Kernel tile, const WeightView& weight, const uint8_t* w, const float* x, float* y, size_t nin, size_t nout, size_t rows, int add, bool keep, bool ranged = false);
    // X's `rows` rows as the BF16 twin over `tiles` 8-row tiles (llmx_twin_bf16), made once and, where `keep`, kept for the next product of the same activations at the same tiles.
    const void* brain_twin(const float* x, size_t nin, size_t rows, unsigned tiles, bool keep);
    // The most rows llmx_bf16_cols takes, four 8-row tiles, and the threads of its builds' blocks (kernels/int16_float_tiles.h, kBf16ColsWarps and kBf16PipeWarps).
    static constexpr size_t kBF16ColsRows = 32;
    static constexpr unsigned kBF16ColsThreads = 512, kBF16PipeThreads = 32, kBF16TileThreads = 128;
    // A projection of a call: its weight rows, its output and their count.
    struct Proj {
        const uint8_t* w;
        float* y;
        size_t nout;
        const float* f = nullptr;   // the weight's F32 factor, NVFP4's
        const uint8_t* tile8 = nullptr;   // the rows' current Q4_K tile copy (tile8_of), null without one
        gpu_plan::RuleId tile8_rule = 0;   // the rule id of the repack row that wrote tile8, which its reads launch under
        const uint8_t* q8_tile = nullptr; // the rows' Q8_0 packed tile copy (q8_tile_of), null without one
    };
    // A repacked Q4_K matrix's lt8 records, null for the file's rows; a layout no build here reads, or a view other than the whole matrix, throws.
    const uint8_t* tile8_of(const WeightView& weight, size_t nin, size_t nout);
    // A projection of `weight`: a repacked matrix's records stand for its rows, read only by the int8 builds.
    Proj proj_of(const WeightView& weight, float* y, size_t nin, size_t nout, bool int8);
    // A BF16 decode call of `rows` rows over `blocks` 16-output blocks of `cols` projections, as the bf16_columns rows read it: one tile over 3 and up to 6 blocks a compute unit leaves the full build a second wave of a few blocks (kHalfWave).
    // Two or four tiles take the wide build under one block a compute unit and, at two tiles, from 3 to 4 (a group 3 to 5), where it timed faster (kWideTwin, docs/CUDA.md, BF16 decode columns).
    gpu_plan::Call bf16_call(size_t rows, size_t nin, unsigned long long nout, unsigned long long blocks, size_t cols) const;
    // X's `rows` rows for up to kTileProj projections of X on their bf16_columns row: a row of one tile or a wide row is one launch for all projections, a narrow row a launch a projection.
    // With no row, under --kernels generic, each projection takes the BF16 tile, whose bits the rows have.
    void brain_columns(const Proj* proj, size_t n, const float* x, bool keep, size_t nin, size_t rows, int add);
    // The host's copy of the grouped one-row F32 product's call (kernels/f32_exact_rows.h, ExactGroup), field for field.
    struct ExactGroup {
        const uint8_t* w[6];
        float* y[6];
        const float* x[6];
        unsigned long long nout[6];
    };
    static_assert(sizeof(ExactGroup) == 192 && offsetof(ExactGroup, x) == 96 && offsetof(ExactGroup, nout) == 144, "ExactGroup is the kernel's layout");
    // The host's copy of the normed products' items (kernels/f32_exact_rows.h, NormItems), field for field, and the widest row its shared memory holds.
    struct NormItems {
        const unsigned char* W[3];
        float* Y[3];
        const float *src0[3], *src1[3], *w;
        unsigned groups, dim, split;
        float eps;
        unsigned long long st[3], st2[3];
    };
    static_assert(sizeof(NormItems) == 168 && offsetof(NormItems, eps) == 116 && offsetof(NormItems, st2) == 144, "NormItems is the kernel's layout");
    static constexpr size_t kNormHeldSteps = 9;   // kernels/f32_exact_rows.h, llmx_matmul_normed_f32's held forms
    // The host's copy of the tile kernel's call (kernels/int16.gpu, TileCall), field for field.
    static constexpr size_t kTileProj = 6;   // kernels/int16.gpu, kTileProj
    struct TileCall {
        const uint8_t* w[kTileProj];
        float* y[kTileProj];
        unsigned long long nout[kTileProj];
        unsigned start[kTileProj];
        unsigned nproj, pad0;
        unsigned long long nin, nrows;
        int add;
        unsigned kper, parts, ranged;
        float* partials;
        unsigned xrow, xblock;
        const void* xs;
        const float* f[kTileProj];
    };
    static_assert(sizeof(TileCall) == 280 && offsetof(TileCall, nin) == 176 && offsetof(TileCall, ranged) == 204 && offsetof(TileCall, partials) == 208 && offsetof(TileCall, xblock) == 220 && offsetof(TileCall, xs) == 224 && offsetof(TileCall, f) == 232,
                  "TileCall is the kernel's layout");
    // The host's copy of a column call (kernels/f32_exact_rows.h, ColsCall), field for field.
    struct ColsCall {
        const uint8_t* w[3];
        float* y[3];
        unsigned long long nout[3];
        unsigned start[4];
    };
    static_assert(sizeof(ColsCall) == 88 && offsetof(ColsCall, nout) == 48 && offsetof(ColsCall, start) == 72, "ColsCall is the kernel's layout");
    struct GroupBF16Call {
        const uint8_t* w[6];
        float* y[6];
        unsigned long long nout[6];
        unsigned start[7];
        unsigned pad;
    };
    static_assert(sizeof(GroupBF16Call) == 176 && offsetof(GroupBF16Call, nout) == 96 && offsetof(GroupBF16Call, start) == 144, "GroupBF16Call is the kernel's layout");
    // The column builds' shapes (kernels/f32_exact_rows.h, LLMX_COLS), the few-row build's then the many-row build's: outputs and rows a wave, waves a block, and the most powers of two of waves that split a block's rows; wave32's, then wave64's.
    struct ColsShape {
        unsigned outputs, rows, waves, split;
    };
    static constexpr ColsShape kColsShapes[2][2] = {{{2, 2, 4, 2}, {4, 2, 8, 3}}, {{2, 4, 4, 2}, {1, 8, 4, 2}}};
    // A grid type's builds (kernels/f32_fp8_rows.h, f8_cols), which CUDA alone has: every wave of a block takes outputs, and the rows past a wave's take more blocks.
    static constexpr ColsShape kColsGridShapes[2] = {{2, 2, 8, 0}, {1, 4, 8, 0}};
    // Rows of X on a type's column builds for up to three projections of one input in one launch, each output the bits of its one-row product (kernels/f32_exact_rows.h, exact_cols), counted under the row that took them.
    // The few-row build takes calls up to its block's rows, the many-row build the rest; a block's waves split the rows by the fewest powers of two that hold them, the others taking more outputs.
    void exact_columns(const TypeKernels& kinds, const Ruled& rule, const Proj* proj, size_t n, const float* x, size_t nin, size_t nbatch, int add, const WeightView* scaled = nullptr);
    // The host's copy of a routed tile call's groups (kernels/int16.gpu, TileGroups), field for field.
    struct TileGroups {
        const unsigned* tab;
        unsigned long long order0, per, first;
        unsigned long long stride[3];
    };
    static_assert(sizeof(TileGroups) == 56 && offsetof(TileGroups, stride) == 32, "TileGroups is the kernel's layout");
    // The host's copy of the twin's layout (kernels/f32.gpu, TwinMap), field for field.
    struct TwinMap : NoPointers {
        static constexpr unsigned kRegions = 8;
        unsigned regions, blocks, shift, magic_lo, magic_hi;
        unsigned first[kRegions], base[kRegions], pad[kRegions];
        unsigned total;
        bool flat() const { return regions == 1 && !pad[0]; }
        // Two maps of every row row after row lie alike however their values divide into rows.
        bool operator==(const TwinMap& o) const { return flat() && o.flat() ? total == o.total : std::memcmp(this, &o, sizeof(TwinMap)) == 0; }
        // Where row b's block 0 lies, and the blocks from one row to the next and from one block to the next.
        void locate(size_t b, size_t& at, unsigned& row, unsigned& block) const {
            unsigned g = 0;
            for (unsigned i = 1; i < regions; ++i) g = b >= first[i] ? i : g;
            row = pad[g] ? 1 : blocks;
            block = pad[g] ? pad[g] : 1;
            at = base[g] + (b - first[g]) * row;
        }
    };
    static_assert(sizeof(TwinMap) == 120 && offsetof(TwinMap, pad) == 84 && offsetof(TwinMap, total) == 116, "TwinMap is the kernels' layout");
    // The twin's layout from each run's kernel: rows on the row builds (generated rows and short prompts) row after row, a tile prompt's rows block-major and padded to an odd multiple of 4 (docs/src/backends-gpu.md).
    // It moves where a value lies, never the value; without a prompt's run, or past the map's regions, every row lies row after row.
    TwinMap twin_map(RowRuns runs, size_t rows, size_t nin) const;
    // The host's copy of the row kernel's call (kernels/int16.gpu, RowCall), field for field.
    struct RowCall {
        const uint8_t* w[3];
        float* y[3];
        unsigned long long nout[3];
        unsigned long long start[2];   // projections 1 and 2; projection 0 starts at row 0
        unsigned long long total;
        unsigned nproj;
        unsigned cluster;
        const float* f[3];
    };
    // 128 bytes at most: at 136 ptxas held llmx_q6_k_rows16_8 to 128 registers on sm_86 and spilled (docs/src/backends-gpu.md).
    static_assert(sizeof(RowCall) == 128 && offsetof(RowCall, start) == 72 && offsetof(RowCall, nproj) == 96 && offsetof(RowCall, cluster) == 100 && offsetof(RowCall, f) == 104, "RowCall is the kernel's layout");
    struct RowList {
        RowCall c[kListCalls];
        const void* q[kListCalls];
        const float* dx[kListCalls];
        unsigned start[kListCalls - 1];
    };
    static_assert(sizeof(RowList) == 592 && offsetof(RowList, q) == 512 && offsetof(RowList, dx) == 544 && offsetof(RowList, start) == 576, "RowList is the kernel's layout");
    // The host's copy of the convolution a one-column row kernel's store runs (kernels/int16.gpu, ConvCols): its weights, the view's ring, the output row and the view's length.
    struct ConvStore {
        const float* w;
        float* ring;
        float* out;
        unsigned C, T, R, len;
        float divisor;
        int accumulate;
    };
    static_assert(sizeof(ConvStore) == 48 && offsetof(ConvStore, C) == 24 && offsetof(ConvStore, divisor) == 40, "ConvStore is the kernel's layout");
    // The convolution conv_in_store hands the next product, and whether a launch ran it.
    const ConvStore *conv_store_ = nullptr, *combine_store_ = nullptr;
    bool conv_stored_ = false;
    // The lanes a row takes in the row kernel: a wave for Q8_0, else the power of two covering the row's lane units (kernels/int16_decode.h, KRaw's Lane), at most the wave.
    // Q4_K and Q5_K take at most the profile's k45_row_lanes, as the Vulkan row plan has it; the width and type alone decide, so a row keeps its bits in every build.
    unsigned row_cluster(const TwinKernels& tk, size_t nin) const;
    // A row's lane form: in the F16 class the quarter form where its lane units fill the cluster's steps fuller than one lane a block, else one lane (docs/src/backends-gpu.md).
    // The int8 class takes one lane a block at every width, measured faster there; like row_cluster the form reads the row's width, type and class alone, so a dense row and a routed entry keep one order.
    const TwinKernels& row_form(const TwinKernels& tk, size_t nin, bool int8) const;
    // The host's copies of the routed calls (kernels/int16_routed.h, RoutedCall, and kernels/f32_exact_rows.h, RoutedExact), field for field.
    struct RoutedCall {
        RowCall c;
        unsigned long long stride[3];
        const unsigned* ids;
        unsigned long long first, per, n_expert;
    };
    static_assert(sizeof(RoutedCall) == 184 && offsetof(RoutedCall, ids) == 152 && offsetof(RoutedCall, n_expert) == 176, "RoutedCall is the kernel's layout");
    // The host's copy of llmx_l2_clip's argument (kernels/f32_row_ops.h, ClipArgs), field for field.
    struct ClipItem {
        float* x;
        const float* scale;
        const float* row_scale;
        unsigned long long stride;
        unsigned dim, heads;
        float threshold;
        unsigned pad;
    };
    struct ClipArgs {
        ClipItem item[kClipItems];
        unsigned n, pad;
    };
    static_assert(sizeof(ClipItem) == 48 && offsetof(ClipItem, threshold) == 40 && offsetof(ClipArgs, n) == 48 * kClipItems, "ClipArgs is the kernel's layout");
    // The exchange words the kernels and the reader share (ExpertRing): a half's 64-bit ticket first, so hold_wait reads it in place.
    static_assert(ExpertRing::kAlign % 2 == 0 && ExpertRing::kPairs % 2 == 0 && ExpertRing::kTicket == 0 && ExpertRing::kPulls == 2 && ExpertRing::kTag == 3 && kLandFailed == uint64_t(1) << gpu_shape::kExpertFailedBit,
                  "kernels/f32_expert_ring.h's llmx_expert_wave and llmx_expert_pull exchange words");
    // The host's copies of the fused moe_step's calls (kernels/f32_moe_step.h, MfRoute, and kernels/int16_moe_step.h, MfGateUpS and MfDown), field for field.
    // The host's copy of llmx_delta_step's argument (kernels/f32_delta_step.h, DeltaStepArgs), field for field.
    struct DeltaStepArgs {
        float* o;
        const float* x;
        const float* cw;
        const float* mixed;
        const uint8_t* wa;
        const uint8_t* wb;
        float* ao;
        float* bo;
        const float* a;
        const float* dt_bias;
        float* st;
        const unsigned* tab;
        const float* z;
        const float* nw;
        unsigned* counter;
        unsigned C, k_heads, v_heads, E;
        unsigned long long slot, carried;
        float scale, eps, neps;
        unsigned pad;
        void* tq;
        float* td;
        void* ts;
        int tlevel, major;
        TwinMap tm;
        unsigned kd, vd;
        const int8_t* xq;
        const float* xd;
        unsigned form, sig;
    };
    static_assert(offsetof(DeltaStepArgs, slot) == 136 && offsetof(DeltaStepArgs, tq) == 168 && offsetof(DeltaStepArgs, tm) == 200 && offsetof(DeltaStepArgs, kd) == 320 &&
                      offsetof(DeltaStepArgs, xq) == 328 && offsetof(DeltaStepArgs, form) == 344 && offsetof(DeltaStepArgs, sig) == 348 && sizeof(DeltaStepArgs) == 352,
                  "DeltaStepArgs is the kernel's layout");
    struct StepRoute {
        const uint8_t* w;
        const float* x;
        float* scores;
        unsigned long long nin, nout;
        const uint8_t* gw;
        float* rg;
        uint8_t* hq;
        float* hd;
        unsigned long long hblocks;
        unsigned* ids;
        float* weights;
        unsigned n_expert, k;
        int normalize;
        unsigned wide;   // h's twin at int16, the f16 class's, rather than int8
        unsigned* counter;
        unsigned rows, pad = 0;
    };
    static_assert(offsetof(StepRoute, rows) == 120 && offsetof(StepRoute, wide) == 108 && offsetof(StepRoute, gw) == 40 && offsetof(StepRoute, ids) == 80 && offsetof(StepRoute, n_expert) == 96 && offsetof(StepRoute, counter) == 112 && sizeof(StepRoute) == 128,
                  "StepRoute is the kernel's layout");
    static_assert(std::has_unique_object_representations_v<StepRoute>, "StepRoute has no padding, so its bytes in a run's key are all set");
    struct StepUp {
        RoutedCall rc;
        const uint8_t* q;
        const float* dx;
        unsigned long long nin;
        float* act;
        uint8_t* aq;
        float* ad;
        RowCall sc;
        const uint8_t* sq;
        const float* sdx;
        unsigned long long snin;
        float* sact;
        const float* rg;
        uint8_t* stq;
        float* std_;
        unsigned rows, typed;
    };
    static_assert(offsetof(StepUp, q) == 184 && offsetof(StepUp, act) == 208 && offsetof(StepUp, sc) == 232 && offsetof(StepUp, sq) == 360 && offsetof(StepUp, sact) == 384 &&
                      offsetof(StepUp, std_) == 408 && sizeof(StepUp) == 424,
                  "StepUp is the kernel's layout");
    struct StepUpGlu {
        StepUp s;
        float limit[2], up_limit[2];   // the routed act's, then the shared one's
        int form[2];
    };
    static_assert(offsetof(StepUpGlu, limit) == 424 && offsetof(StepUpGlu, up_limit) == 432 && offsetof(StepUpGlu, form) == 440 && sizeof(StepUpGlu) == 448, "StepUpGlu is the kernel's layout");
    struct StepDown {
        RoutedCall rc;
        const uint8_t* aq;
        const float* ad;
        unsigned long long nin;
        const float* weights;
        float* y;
        unsigned k, typed;
        RowCall sc;
        const uint8_t* sq;
        const float* sdx;
        unsigned long long snin;
        const float* y0;
        unsigned long long y0s;
    };
    static_assert(offsetof(StepDown, aq) == 184 && offsetof(StepDown, weights) == 208 && offsetof(StepDown, k) == 224 && offsetof(StepDown, sc) == 232 && offsetof(StepDown, sq) == 360 &&
                      offsetof(StepDown, y0) == 384 && sizeof(StepDown) == 400,
                  "StepDown is the kernel's layout");
    static_assert(std::has_unique_object_representations_v<StepDown>, "StepDown has no padding, so its bytes in a run's key are all set");
    struct StepRouteG {
        StepRoute r;
        unsigned* tab;
        unsigned* order;
        unsigned max_groups, chunk;
    };
    static_assert(offsetof(StepRouteG, tab) == 128 && offsetof(StepRouteG, order) == 136 && offsetof(StepRouteG, max_groups) == 144 && offsetof(StepRouteG, chunk) == 148 &&
                      sizeof(StepRouteG) == 152 && std::has_unique_object_representations_v<StepRouteG>,
                  "StepRouteG matches MfRouteG");
    struct StepUpG {
        const uint8_t* wg;
        const uint8_t* wu;
        const uint8_t* swg;
        const uint8_t* swu;
        const uint8_t* hq;
        const float* hd;
        const unsigned* tab;
        const unsigned* order;
        const float* rg;
        float* g_out;
        float* u_out;
        float* act;
        float* sg_out;
        float* su_out;
        float* sact;
        unsigned long long g_stride;
        unsigned long long u_stride;
        unsigned ff, k;
    };
    static_assert(offsetof(StepUpG, g_stride) == 120 && offsetof(StepUpG, u_stride) == 128 && offsetof(StepUpG, ff) == 136 && offsetof(StepUpG, k) == 140 &&
                      sizeof(StepUpG) == 144 && std::has_unique_object_representations_v<StepUpG>,
                  "StepUpG matches MfUpG");
    struct StepDownG {
        const uint8_t* wd;
        const uint8_t* swd;
        const float* act;
        const float* sact;
        const unsigned* tab;
        const unsigned* order;
        float* moe_out;
        float* sh_out;
        unsigned ff, nin;
    };
    static_assert(offsetof(StepDownG, ff) == 64 && offsetof(StepDownG, nin) == 68 && sizeof(StepDownG) == 72 && std::has_unique_object_representations_v<StepDownG>, "StepDownG matches MfDownG");
    struct RoutedExact {
        const unsigned* ids;
        unsigned long long first, per, n_expert, expert_bytes;
    };
    static_assert(sizeof(RoutedExact) == 40 && offsetof(RoutedExact, expert_bytes) == 32, "RoutedExact is the kernel's layout");
    // A routed call's `nrows` token rows, k entries each, in stretches by kernel: prompt rows from the role's `tile_from` on the routed tile, the rest on the row builds.
    // X holds a row a token, or for the down a row an entry.
    void routed_runs(const Projection* proj, size_t nproj, CSlice X, size_t nin, size_t nrows, const Routing& routing, bool down, RowRuns runs, Dtype dtype);
    // A routed projection's first row's byte offset in its expert's matrix and the matrices' stride, a window of `rows` rows from `first` in matrices of `pitch` rows when given.
    // A factor a projection or an expert scales whole matrices, so a window keeps it; an F8_E4M3 grid's scales follow rows and do not.
    std::pair<size_t, size_t> window(const Projection& p, size_t nin) const;
    // The stacks all in planar fours, which a window over a stack never is.
    bool mxfp4_planar(const Projection* proj, size_t nproj) const;
    // The routed row builds' call over the stacks of `proj`, `per` entries a twin row, from entry 0.
    RoutedCall routed_call(const Projection* proj, size_t nproj, size_t nin, const TwinKernels& rk, const unsigned* ids, size_t per, size_t n_expert) const;
    void routed(const Projection* proj, size_t nproj, CSlice X, size_t nin, size_t xrows, size_t entries, const Routing& routing, size_t per, Dtype dtype, bool tile);
    // Points twin_slot_ at the twin of x's `blocks` blocks under `map`, with its half sums where `sums` asks: true where a kept twin holds it, which becomes the newer, false where a fresh slot waits for its build.
    bool find_twin(const float* x, size_t blocks, bool int8, const TwinMap& map, bool sums, size_t need);
    // The twin of X's `rows` rows laid out by `map` (block-int8 for the int8 class), with its half sums where a tile reads it (`sums`), built unless a kept twin holds it.
    TwinPlanes twin_of(CSlice X, size_t rows, size_t nin, bool int8, TwinMap map, bool sums);
    // The half-block builds of up to 8 columns and k_rows address a column's twin by a 32-bit byte offset from the call's first column (kernels/int16.gpu); checked before any launch, for every integer call.
    // The check is conservative: it also refuses calls whose builds keep 64-bit offsets, whose twin would pass 4 GiB only at shapes no model has.
    static void twin_span(bool int8, size_t columns, size_t nin);
    // The row kernel's call for the group's projections from column `at`, their output rows one after another.
    RowCall row_call(const Proj* proj, size_t nproj, size_t at, const TwinKernels& rk, size_t nin) const;
    // The twin of X, then each run on its kernel: generated rows and prompts below the crossover on the row kernel, kColumns at a time, longer prompts' rows on the tile.
    // Without runs a call is one run, on the row kernel below the crossover and from it on the tile at a split of one column tile, an extent of the crossover itself.
    void product_twin(const TwinKernels& tk, const Proj* proj, size_t nproj, CSlice X, size_t nin, size_t nbatch, bool accumulate, RowRuns runs, bool int8, bool own);
    // The columns one row launch takes from column at, n left in the run: past kColumns the half-block build's every chunk in one launch, its chunk the grid's y (kernels/int16_row_kernels.h, llmx_q8_0_half8_16y).
    // A last chunk of 9 to 15 columns goes inside that launch and 1 to 8 keep their narrower build after it (docs/STATUS-2026-12.md, Dense Q8_0 past 16 columns in one launch).
    size_t chunk_columns(const TwinKernels& rk, int form, const TwinMap& map, size_t at, size_t n, size_t rows, Ruled& rule) const;
    // A row kernel build and the output rows a wave of it takes, R, so a twin load serves that many rows (kernels/int16.gpu).
    struct RowBuild {
        Kernel kernel;
        size_t rows;
        Ruled rule = {};   // the plan's choice where one picked the build (block_rows)
    };
    static constexpr Kernel kHeld[kHeldSpans - 1] = {kHalf8x1h2, kHalf8x1h3, kHalf8x1h4, kHalf8x1h5, kHalf8x1h6, kHalf8x1h7, kHalf8x1h8, kHalf8x1h9};
    static constexpr Kernel kHeldWalk[kHeldSpans - 1] = {kHalf8x1h2w, kHalf8x1h3w, kHalf8x1h4w, kHalf8x1h5w, kHalf8x1h6w, kHalf8x1h7w, kHalf8x1h8w, kHalf8x1h9w};
    static constexpr Kernel kHeldPair[kHeldSpans - 1] = {kHalf8x1h2Pair, kHalf8x1h3Pair, kHalf8x1h4Pair, kHalf8x1h5Pair, kHalf8x1h6Pair, kHalf8x1h7Pair, kHalf8x1h8Pair, kHalf8x1h9Pair};
    static constexpr Kernel kHeldList[kHeldSpans - 1] = {kHalf8x1h2List, kHalf8x1h3List, kHalf8x1h4List, kHalf8x1h5List, kHalf8x1h6List, kHalf8x1h7List, kHalf8x1h8List, kHalf8x1h9List};
    // The row build of a call of `rows` columns and `total` output rows, and the rows a block of it takes.
    std::pair<RowBuild, size_t> rows_build(const TwinKernels& rk, int form, size_t nin, size_t rows, size_t total);
    // One launch of a call's rows on the build its columns and rows take; push, a call of one projection, lets a held build's launch be held for its push (HeldPush).
    // Q4_K's 8-bit row builds on repacked matrices (`tiles`) take their lt8 twins with the same bits, one column on a 32-lane cluster the tile build, 8 rows a block.
    void rows_launch(const TwinKernels& rk, int form, const RowCall& c, size_t nin, size_t rows, const void* q, const float* d, unsigned long long ni, int add, bool push = false,
                     const Proj* tiles = nullptr, const Ruled& wide = {});
    // The pair build (two calls) or list build (three or four) of one column's `total` summed rows under the rows_pair row that takes them, and the rows a block of it takes; kKernels where no row does.
    // The summed rows' build picks the row's kernel: a held build's spans its pair or list (int16_row_kernels.h, LLMX_HELD_PAIR, LLMX_HELD_LIST), the 16-bit row and its walks their pairs (LLMX_PAIR).
    std::tuple<Kernel, size_t, Ruled> calls_build(const TwinKernels& rk, int form, size_t nin, size_t total, size_t calls);
    // Two to six projections of one column in one launch where their summed rows' build has a pair build (int16_row_kernels.h, LLMX_PAIR, LLMX_HELD_PAIR): the first `split` and the rest as two calls over the grid's y, the second on twin (qb, db).
    // Every row build keeps the one-row build's bits, so the summed rows choosing the build change no bits; false where no pair build holds the call.
    bool rows_pair(const TwinKernels& rk, int form, const Proj* proj, size_t nproj, size_t split, size_t at, size_t nin, size_t rows, const void* q, const float* d, const void* qb, const float* db,
                   unsigned long long ni, int add);
    // The output rows a block of a one-column or dense row launch takes, R rows a cluster, where MXFP4's one-column 8-bit builds become the quad rows' builds and gpu_shape::kQuadLanes lanes a row by gpu_shape::quad_rows.
    size_t block_rows(Kernel& k, size_t R, unsigned cluster, size_t nin, size_t rows, Ruled* rule = nullptr);
    // The output rows a block of a walk build takes: eight rows a wave where `rows` still give each compute unit row_walk_waves_per_cu waves, else four.
    size_t walk_rows(size_t rows) const { return (rows / 8 >= size_t(dev_.profile.row_walk_waves_per_cu) * dev_.caps.compute_units ? 8 : 4) * rows_per_block_; }
    // A decode row's output flags (kernel_plan.hpp): many where at four a wave they give each compute unit row_walk_waves_per_cu waves, few at 8 a compute unit or less.
    uint16_t outputs(size_t total) const;
    void generic_kernels(bool on) override { generic_ = on, plan_rows(); }
    void relaxed_numerics(bool on) override { relaxed_ = on, plan_rows(); }
    // Each table's live rows, a bit each, among those whose modules, wave size, profile and kernels this backend has: the rows of the family's bits unless --kernels generic, and the rows of another order under --numerics relaxed.
    // A repack row is live only where a live row of another table reads the layout it writes, so no load writes a layout nothing reads.
    void plan_rows() {
        const bool coop = dev_.profile.select_coop_from != ~size_t(0) && kernels_[kKvIndexSelectCoop] && resident(select_coop_per_cu_, kKvIndexSelectCoop) >= 2;
        uint32_t reads_layout = 0;
        tables([&](gpu_plan::Op op, const auto& rows) {
            uint64_t live = 0;
            for (size_t i = 0; i < std::size(rows); ++i) {
                const gpu_plan::Row& r = rows[i];
                bool ok = (r.tier == gpu_plan::Tier::bits ? !generic_ : relaxed_) && (!(r.needs & gpu_plan::kWave64) || dev_.caps.subgroup_size == 64) && (!(r.needs & gpu_plan::kWave32) || dev_.caps.subgroup_size == 32) && (!(r.needs & gpu_plan::kDotModule) || dot_module_) &&
                          (!(r.needs & gpu_plan::kTileModule) || tile_module_) && (!(r.needs & gpu_plan::kSetModule) || set_module_) && (!(r.needs & gpu_plan::kCoopSelect) || coop) && (!(r.needs & gpu_plan::kMatrixAttention) || dev_.profile.attention_matrix);
                for (const uint16_t k : r.need_kernels) ok = ok && (!k || kernels_[k - 1]);
                if (!ok) continue;
                live |= 1ull << i;
                if (op != gpu_plan::Op::repack) reads_layout |= 1u << r.layout;
            }
            live_[(size_t)op] = live;
        });
        uint64_t& repack = live_[(size_t)gpu_plan::Op::repack];
        for (size_t i = 0; i < std::size(kRepackRows); ++i)
            if (!(reads_layout >> kRepackRows[i].layout & 1)) repack &= ~(1ull << i);
    }
    template <size_t N>
    Ruled plan(gpu_plan::Op op, const gpu_plan::Row (&rows)[N], const gpu_plan::Call& c) const {
        return took(ask(op, rows, c));
    }
    // The row that would take a call, with its rule id, counted only once the call commits to it (took), so a probe that leaves it is never counted.
    template <size_t N>
    Ruled ask(gpu_plan::Op op, const gpu_plan::Row (&rows)[N], const gpu_plan::Call& c) const {
        return named(op, gpu_plan::plan(rows, live_[(size_t)op], c));
    }
    static Ruled named(gpu_plan::Op op, gpu_plan::Choice ch) { return {ch, ch.rule == 0xff ? gpu_plan::RuleId(0) : gpu_plan::RuleId((size_t)op * gpu_plan::kRuleRows + ch.rule + 1)}; }
    // Counts the row that took a call.
    Ruled took(const Ruled& r) const {
        if (r.id) ++ruled_[(r.id - 1) / gpu_plan::kRuleRows][(r.id - 1) % gpu_plan::kRuleRows];
        return r;
    }
    Ruled took(gpu_plan::Op op, gpu_plan::Choice ch) const { return took(named(op, ch)); }
    // The kinds of fallback no plan row chose, where a set, fused op or graph run that would take a call cannot; each kind's first says its line once, naming the set or op, the tensor type and the reason, and take_kernel_paths counts every one.
    // look_miss, an expert lookup that gives its step back, says no line: its row expects one in four steps at most, and the cache's look_back counts it too.
    enum class Fallback : uint8_t { set_row_major, set_wide, hc_resident, repack_memory, copy_memory, look_miss, conv_resident, pair_group, row_offset, guess_shape, guess_resident, expert_group, expert_rows_back, run_build, fused_step, split_turns, kKinds };
    static constexpr const char* kFallbackNames[] = {"set_row_major", "set_wide", "hc_resident", "repack_memory", "copy_memory", "look_miss", "conv_resident", "pair_group", "row_offset", "guess_shape", "guess_resident", "expert_group", "expert_rows_back", "run_build", "fused_step", "split_turns"};
    static_assert(std::size(kFallbackNames) == (size_t)Fallback::kKinds);
    // `line` gives the kind's line, which is built only the first time; a kind whose line is empty says none.
    template <class Line>
    void fell_back(Fallback f, const Line& line) {
        if (!(said_ >> (unsigned)f & 1))
            if (const std::string l = line(); !l.empty()) core::note("%s%s", std::string(Api::prefix).c_str(), l.c_str());
        said_ |= 1u << (unsigned)f;
        ++fell_[(size_t)f];
    }
    // Reply rows with the entries for a grouped build but more experts than one grouping counts, which run a build an entry with the same bits.
    void ungrouped(const Routing& routing) {
        fell_back(Fallback::expert_group, [&] { return "reply rows routed over " + std::to_string(routing.group_count()) + " experts run ungrouped, as a grouping counts at most " + std::to_string(gpu_shape::kGroupExperts); });
    }
    // The rule id a launch of kernel k records and k's place among its row's kernels: the choice the launch names where its row launches k, else 0 the family, which launches a row's kernels too.
    static std::pair<gpu_plan::RuleId, uint8_t> rule_of(Kernel k, const Ruled& r) {
        const int at = r.id ? gpu_plan::launches(*rule_row(r.id - 1), k) : -1;
        return at < 0 ? std::pair<gpu_plan::RuleId, uint8_t>{0, 0} : std::pair<gpu_plan::RuleId, uint8_t>{r.id, (uint8_t)at};
    }
    // The expert-grouped step's choice, which fused_step and moe_step both ask: the type of the experts' gate and down, of the shared expert's three and of the router and row gate where each group agrees.
    template <class Moe, class Shared>
    Ruled step_grouped(const Moe& m, const Shared& s, size_t rows, size_t nin, size_t ff, bool int8) const;
    // The weight type whose twin kernels tk are, found by its 16-bit tile, or kAnyT.
    static constexpr int twin_type(const TwinKernels& tk) {
        for (const TypeKernels& t : kTypes)
            if (t.twin && t.twin->tile[0] == tk.tile[0]) return (int)t.type;
        return kAnyT;
    }
    // The prompt tile's call as kPromptTileRows reads it: the rows, the width, the widest projection's outputs and the projections, at the class and layout the tile runs in.
    static gpu_plan::Call tile_call(int type, const Proj* proj, size_t nproj, size_t rows, size_t nin, bool int8, bool lt8);
    // Projections with Q4_K tile copies take the copy's build and the others the raw rows', a call for each kind at the whole group's split (`group_kper`), so a row keeps the group's parts and bits.
    void tile(const TwinKernels& tk, const Proj* proj, size_t nproj, const uint8_t* q, const float* d, const void* xs, unsigned xrow, unsigned xblock, size_t at, size_t rows, size_t tiles, size_t nin,
              int add, bool int8, bool own, size_t group_kper = 0);
    // Rows `ids` of a table through the type's gather kernel, ids on the device; an id of `nrows` or more gives a zero row.
    void gather(Kernel k, Slice dst, const void* table, size_t width, const unsigned* ids, size_t count, size_t nrows, const TypeKernels* kinds = nullptr, const WeightView* weight = nullptr);
    // Where a producer writes the twin of its output of `values` floats: once a product has read a twin, in that class, for an output of whole blocks in device memory.
    struct TwinOut {
        void* q = nullptr;
        float* d = nullptr;
        void* s = nullptr;
        bool int8 = false;
        TwinMap map{};
        size_t slot = 0;
    };
    // Its rows lie as `map` lays them out (TwinMap), the layout the product's own runs give; the twin takes the half sums too, flat or mapped, where the last tiled product read them.
    TwinOut twin_out(Slice dst, size_t values, const TwinMap& map);
    // The same at an explicit level, the class (1 block-int16, 2 block-int8) plus 4 for the half sums, 0 for none.
    TwinOut twin_out(Slice dst, size_t values, const TwinMap& map, int level);
    // A twin producer's build for `m`: the map-free one where every row lies row after row or no twin is written, the one reading the map otherwise (kernels/f32.gpu, _major).
    // The callers pass the map as the last argument only to the build that declares it.
    static Kernel twin_build(Kernel k, const TwinMap& m);
    // A row's mHC coefficients where pre is given and its collapse and norm with pre_in into dst where dst is given, in one launch whose roles run side by side (kernels/f32_hc.h, llmx_hc_coeffs_collapse).
    void hc_launch(const Slice* pre, Slice post, Slice comb, CSlice mixes, CSlice stream, CSlice scale, CSlice base, float hc_eps, size_t iters, const Slice* dst, CSlice pre_in,
                   CSlice w, size_t rows, size_t hc, size_t dim, float eps, HcWeights weights = HcWeights::per_row);
    void keep(const TwinOut& t, const float* x, size_t values);
    // A stream or gate op's twin of its `rows` rows `width` wide, written where a product reads one next and each row is whole blocks (kernels/f32.gpu, twin_at): where it goes, its level, its map and whether the map is read.
    struct StreamTwin {
        TwinOut t;
        void* q;
        float* d;
        void* s;
        int level, major;
        TwinMap map;
    };
    StreamTwin stream_twin(Slice dst, size_t rows, size_t width, RowRuns runs, bool whole = true);
    // A twin kept in its slot, which a product of the same activations reads instead of making its own; a launch or copy writing its input, any other launch, a write or an allocation forgets it.
    struct Kept {
        const float* x = nullptr;
        size_t values = 0;
        bool int8 = false;
        TwinMap map{};
        size_t slot = 0;
        bool sums = false;   // whether it holds the half sums a tile reads
        bool parts = false;  // whether whole blocks of it serve a product, as held_mix's row-after-row twin of several items does
        bool brain = false;   // whether it is the BF16 twin llmx_bf16_cols reads (brain_twin) rather than a block twin
        unsigned tiles = 0;   // the BF16 twin's 8-row tiles
    };
    // Whether kept twin k is the twin of x's `blocks` blocks under `map`, or holds them as whole blocks of a parts twin (held_mix's).
    static bool serves_whole(const Kept& k, const float* x, size_t blocks, bool int8, const TwinMap& map, bool sums);
    static bool serves_part(const Kept& k, const float* x, size_t blocks, bool int8, const TwinMap& map, bool sums);
    // Whether a kept twin serves x's `blocks` blocks, so twin_of builds none.
    bool twin_kept(const float* x, size_t blocks, bool int8, const TwinMap& map) const;
    // The one owner of forgetting kept twins: forget_written drops each whose input the `n` floats written at y meet, keeping the newer first, and forget_twins drops both.
    // Groups `ids` by the experts `by` names into `moe_tab_` once per unchanged key, so consecutive routed calls (e.g. gate+up then down) reuse the table.
    struct MoeGroupKey {
        const unsigned* ids = nullptr;
        const unsigned* by = nullptr;
        unsigned entries = 0, n_expert = 0, groups = 0, chunk = 0;
        const unsigned* tab = nullptr;
        size_t tab_floats = 0;
    };
    MoeGroupKey moe_group_{};
    unsigned* moe_group_tab(const unsigned* ids, const unsigned* by, unsigned entries, unsigned n_expert, unsigned groups, unsigned chunk);
    void forget_written(const float* y, size_t n);
    void forget_twins();
    // A sole twin is the only whole copy of its values, which a striped norm leaves as stripes (docs/TENSOR-SPLIT.md, section 4.3): only a write into them drops it, and a product missing it throws (find_twin).
    // sole_twin marks one; forget_sole releases it where the `n` floats at y meet its values.
    bool is_sole(const Kept& k) const { return k.x && k.x == sole_.x && k.values == sole_.values; }
    void forget_sole(const float* y, size_t n);
    // The slot a new twin goes into, the one not holding the newer kept twin unless the older is sole, grown to `need` bytes; a twin kept there is dropped, and the choice follows the op sequence alone.
    size_t take_twin_slot(size_t need);
    void keep_twin(const Kept& k);
    // A launch that writes only `writes`, an exact product's or a router's outputs: it keeps the twin a later product may read unless one of them meets its input.
    void launch_writing(std::initializer_list<std::pair<const void*, size_t>> writes, Kernel k, unsigned gx, unsigned gy, const Args& args, unsigned gz = 1, unsigned threads = kThreads,
                        unsigned shared = 0) {
        launch_writing(Ruled{}, writes, k, gx, gy, args, gz, threads, shared);
    }
    void launch_writing(const Ruled& rule, std::initializer_list<std::pair<const void*, size_t>> writes, Kernel k, unsigned gx, unsigned gy, const Args& args, unsigned gz = 1,
                        unsigned threads = kThreads, unsigned shared = 0) {
        const auto kept = kept_;
        const auto mg = moe_group_;
        launch(rule, k, gx, gy, args, gz, threads, shared);
        kept_ = kept;
        moe_group_ = mg;
        for (const auto& [y, n] : writes) forget_written((const float*)y, n);
    }
    void launch(Kernel k, unsigned gx, unsigned gy, const Args& args, unsigned gz = 1, unsigned threads = kThreads, unsigned shared = 0, bool alone = false) {
        launch(Ruled{}, k, gx, gy, args, gz, threads, shared, alone);
    }
    // The one cut of a grid's height, a row, entry or group each: part(at, height) for at most kGridY of `rows` from `at` on.
    template <class F>
    static void each_launch(size_t rows, const F& part) {
        for (size_t at = 0; at < rows; at += kGridY) part(at, (unsigned)std::min(kGridY, rows - at));
    }
    // A kernel launched so, under a plan's choice or none; args_of(at) names the operands from row `at` on.
    template <class F>
    void launch_rows(const Ruled& rule, Kernel k, unsigned gx, size_t rows, const F& args_of, unsigned threads = kThreads) {
        each_launch(rows, [&](size_t at, unsigned height) { launch(rule, k, gx, height, args_of(at), 1, threads); });
    }
    template <class F>
    void launch_rows(Kernel k, unsigned gx, size_t rows, const F& args_of) {
        launch_rows(Ruled{}, k, gx, rows, args_of);
    }
    // A launch under a plan's choice, which the record of the paths counts under its row where that row launches k (rule_of).
    void launch(const Ruled& rule, Kernel k, unsigned gx, unsigned gy, const Args& args, unsigned gz = 1, unsigned threads = kThreads, unsigned shared = 0, bool alone = false) {
        raise_failed();
        // Any kernel of the F32, 64-lane, tile and route modules may write a kept twin's input; the int16 modules' and the gfx906 set's are products, and the Q8_0 tile pack writes weights alone.
        if ((kKernelRows[k].home == Home::f32 || kKernelRows[k].home == Home::wave64 || kKernelRows[k].home == Home::tile || kKernelRows[k].home == Home::route) && k != kPackQ8Tile8) forget_twins();
        const auto by = rule_of(k, rule);
        issue(kernels_[k], gx, gy, gz, threads, args, kKernelRows[k].name, shared, alone || positional(k), by);
        count_launch(k, by.first);
        grids_[k] = {std::max(grids_[k].blocks, gx), std::max(grids_[k].threads, threads)};
    }
    // Counts a launch of kernel k by name, and once more where no plan row decided it (rule_of's 0).
    void count_launch(Kernel k, gpu_plan::RuleId rule = 0) {
        ++launched_[k];
        if (!rule) ++unplanned_[k];
    }
    // Kernels whose arguments or grid follow the decode position: a ring slot, the count of pooled groups or the first row an index pool writes, so no two tokens' runs share an exec (docs/src/backends-gpu.md, Runs).
    static constexpr bool positional(Kernel k) {
        return k == kCompressPool || k == kIndexerScores || k == kIndexerScoresTile || k == kIndexerScoresInt || k == kIndexerScoresIntRow || k == kTopkRows || k == kKvIndexPool ||
               k == kKvIndexScores || k == kKvIndexScoresTile || k == kKvIndexSelect || k == kKvIndexSelectWide || k == kKvIndexSelectCoop;
    }
    // A fused step's launch, which writes only the outputs moe_step forgets after it.
    void launch_step(const Ruled& rule, Kernel k, unsigned gx, unsigned gy, const Args& args, unsigned threads = kThreads, unsigned shared = 0) {
        raise_failed();
        const auto by = rule_of(k, rule);
        issue(kernels_[k], gx, gy, 1, threads, args, kKernelRows[k].name, shared, false, by);
        count_launch(k, by.first);
    }
    // A launch or copy refused as it is enqueued throws at once; the stream is still the caller's.
    void launch_check(typename Api::Error e, const char* what);
    // The first asynchronous failure, kept as the cause every later read or launch throws.
    void remember(typename Api::Error e, const char* where) noexcept;
    // remember without the words of the copies under way (land), for land() itself.
    void latch(typename Api::Error e, const char* where) noexcept;
    // Whether the device reported an asynchronous failure, which a collective's wait cancels its sum for.
    bool device_failed() noexcept;
    // A group sum that gave up throws nowhere: its collective tells it to whoever reads the rows (Collective::gave_up).
    // A grid barrier past its deadline (fault_) fails the backend for good, since its kernel left the barrier counters open.
    void raise_failed();
    // A group sum's kernel, launched without raise_failed: the collective checks every member before it launches any, so no member waits for a peer whose launch threw.
    // A stream `beside` the member's takes the launch at once rather than held with the member's operations.
    void group_launch(GpuSumForm form, unsigned blocks, const Args& args, typename Api::Stream beside = nullptr) {
        forget_twins();
        const Kernel k = form == GpuSumForm::chain || form == GpuSumForm::wrap ? kGroupChain : form == GpuSumForm::shares || form == GpuSumForm::draws ? kGroupShares : form == GpuSumForm::copies ? kGroupCopies : kGroupSum;
        count_launch(k);
        if (!beside) return issue(kernels_[k], blocks, 1, 1, kThreads, args, kKernelRows[k].name);
        Args a = args;
        launch_check(Api::launch(kernels_[k], blocks, 1, 1, kThreads, 0, beside, a.bytes, a.size), kKernelRows[k].name);
    }
    // A one-shot's push alone, whose take the collective then hands the member as its pending join (pend_take).
    void group_push(unsigned blocks, const Args& args) {
        issue(kernels_[kGroupPush], blocks, 1, 1, kThreads, args, kKernelRows[kGroupPush].name);
        count_launch(kGroupPush);
    }
    // The twin a striped norm into dst writes for the products that read it: the class their dtype gives, plus 4 where a prompt layout's tiled reader takes the half sums (twin_out).
    // 0 where it writes none: a reader takes the activations as they are and would read the stripes, a tiled reader needs half sums a flat map does not hold, or no runs give product_twin's map (collective_core.hpp, sum_norm).
    int sum_norm_twin(Slice dst, size_t rows, size_t width, RowRuns runs, const std::vector<WeightView>& readers, Dtype dtype) const {
        if (width % 32 || as_gpu<Api>(*dst.buffer).host_ptr() || readers.empty() || !runs.n) return 0;
        bool sums = false, tiles = false;
        for (const WeightView& r : readers) {
            if (!integer(r, dtype)) return 0;
            sums = sums || type_kernels(r.type)->twin->tile_sums;
        }
        for (size_t r = 0; r < runs.n; ++r) tiles = tiles || !on_rows(runs.runs[r].extent);
        const bool flat = twin_map(runs, rows, width).flat();
        if (sums && tiles && flat) return 0;
        return (dtype == Dtype::int8 ? 2 : 1) | (sums && !flat ? 4 : 0);
    }
    // A striped sum's kernel (kernels/f32_group.h, group_sum_norm) under `rule`, its twin at `level` (sum_norm_twin) appended to `args` and kept as the sole whole copy of dst's rows; a gather writes neither and names no row.
    void group_sum_norm(unsigned blocks, Args args, Slice dst, size_t rows, size_t width, RowRuns runs, int level, const Ruled& rule) {
        forget_twins();
        const size_t n = size_mul(rows, width);
        TwinOut t;
        if (dst.buffer) {
            forget_written(f32(dst), n);
            t = twin_out(dst, n, twin_map(runs, rows, width), level);
            if (!t.q) throw std::logic_error(Api::prefix + "a striped norm without a twin");
        }
        args.put(t.q);
        args.put(t.d);
        args.put(t.s);
        args.put(t.map);
        const Kernel k = t.int8 ? kGroupSumNorm8 : kGroupSumNorm16;
        const auto by = rule_of(k, rule);
        count_launch(k, by.first);
        issue(kernels_[k], blocks, 1, 1, kThreads, args, kKernelRows[k].name, 0, false, by);
        if (!dst.buffer) return;
        keep(t, f32(dst), n);
        sole_twin(CSlice(dst), n);
    }
    // The tail a walking held build takes after the held build's arguments (kernels/int16_rows.h, GroupTail).
    struct GroupTail {
        const void* peers;
        unsigned* tiles;
        unsigned long long half_at, cap;
        int members, rank;
        unsigned tile;
        unsigned spare;
        float* out;
        unsigned long long timeout, tick;
        unsigned takers;
        int replace;
    };
    static_assert(offsetof(GroupTail, half_at) == 16 && offsetof(GroupTail, tile) == 40 && offsetof(GroupTail, out) == 48 && offsetof(GroupTail, takers) == 72 && sizeof(GroupTail) == 80,
                  "GroupTail mirrors the kernel's argument");
    static_assert(std::has_unique_object_representations_v<GroupTail>, "GroupTail has no padding, so its bytes in a run's key are all set");
    // The last held Q8_0 row launch of one projection that replaces its rows, which a sum of exactly those rows may turn into its walking build (push_rows): its op, its place in kHeld and its call.
    struct HeldPush {
        size_t op, held;
        const float* y;
        unsigned long long n, nin;
    };
    std::optional<HeldPush> push_;
    static constexpr unsigned kWalkTakers = 2;   // blocks of a walk that only take the sum; 2 and 4 measured alike at 27B tw4 and 1 slower (docs/DEVICE-TUNING.md)
    // False unless the last held operation is the held row launch writing own's n rows and nothing else and rows_push takes the sum; that launch then becomes its walking build (kernels/int16_rows.h, q8_0_half_walk).
    // The walk pushes the rows as the tail says and takes the sum too, so the collective launches nothing more, and the record moves the held row's call and launch to the walk's row.
    bool push_rows(const float* own, size_t n, GroupTail t) {
        if (!push_ || pending_ || step_ || push_->op + 1 != ops_.size() || push_->y != own || push_->n != n) return false;
        if ((uint32_t)t.members < dev_.profile.held_push_members) return false;
        Held& op = ops_.back();
        if (op.at + op.size != op_bytes_.size()) return false;
        const Ruled r = ask(gpu_plan::Op::rows_push, kPushRows, {{kQ8T, kAnyT, kAnyT}, 1, push_->nin, n, (unsigned long long)t.members, gpu_plan::kInt8});
        if (r.pick != gpu_plan::Pick::q8_held_walk) return false;
        Args a;
        std::memcpy(a.bytes, op_bytes_.data() + op.at, op.size);
        a.size = op.size;
        a.put(t);
        op_bytes_.resize(op.at + a.size);
        std::memcpy(op_bytes_.data() + op.at, a.bytes, a.size);
        op.size = a.size;
        // A walk launches its takers before the held build's blocks.
        const Kernel k = kHeldWalk[push_->held];
        op.gx += t.takers;
        const auto drop = [](size_t& count) { count -= count != 0; };
        if (op.rule) drop(ruled_[(op.rule - 1) / gpu_plan::kRuleRows][(op.rule - 1) % gpu_plan::kRuleRows]), drop(row_launches_[op.rule - 1][op.slot]);
        if (!op.rule) drop(unplanned_[kHeld[push_->held]]);
        drop(launched_[kHeld[push_->held]]);
        const auto [rule, slot] = rule_of(k, took(r));
        op.f = kernels_[k], op.rule = rule, op.slot = slot;
        ++row_launches_[rule - 1][slot];
        op.name = kKernelRows[k].name;
        count_launch(k, rule);
        push_.reset();
        return true;
    }
    // A fast collective's staging armed at join (kernels/f32_group.h, llmx_group_arm).
    void group_arm(void* stage, size_t words) {
        const unsigned long long w = words;
        issue(kernels_[kGroupArm], (unsigned)std::min<size_t>(1024, (words + kThreads - 1) / kThreads), 1, 1, kThreads, Args(stage, w), "llmx_group_arm");
    }
    // The probe's check of this device's add against sanitized operands, np * np threads in one block (kernels/f32_group.h, llmx_group_add_check).
    void group_add_check(const Buffer& patterns, int np, Buffer& differ) {
        issue(kernels_[kGroupAddCheck], 1, 1, 1, (unsigned)(np * np), Args(f32(CSlice{&patterns, 0}), np, f32(Slice{&differ, 0})), "llmx_group_add_check");
    }

    // A stream operation held until the next flush, which issues them in order: a kernel with its packed arguments, a copy, a zero fill, or a wait for or write of a 64-bit word, `bytes` its value (docs/src/backends-gpu.md, records).
    struct Held {
        enum Kind : uint8_t { kernel, copy, fill, wait_word, write_word, wait_event, wait_peer, record } kind;
        typename Api::Function f;
        unsigned gx, gy, gz, threads;   // of a kernel; a copy holds its HostEnd in gx
        const char* name;
        size_t at, size;   // a kernel's argument bytes in op_bytes_
        void* dst;
        const void* src;
        size_t bytes;   // a copy's or fill's bytes, a wait's or write's value, a kernel's dynamic shared memory
        typename Api::CopyKind dir;
        bool head = false;   // a kernel of the output head's products (matmul_logits)
        bool alone = false;   // a kernel whose arguments carry a decode position, which a run never holds (positional)
        bool pass = false;    // a copy of pass values into places no earlier operation of the submission reads, which a flush under runs issues first (pass_arg)
        gpu_plan::RuleId rule = 0;     // a kernel's row (rule_of), its op times kRuleRows plus the row's place plus one, 0 the family; no part of a run's key
        uint8_t slot = 0;     // the kernel's place among the row's own (gpu_plan::launches)
    };
    void hold(const Held& op);
    // A flush to keep the device busy, which leaves the open host ring slot filling so it goes out whole.
    void flush_chunk();
    bool chunk_full() const { return ops_.size() >= dev_.profile.dispatch_chunk; }
    void issue(typename Api::Function f, unsigned gx, unsigned gy, unsigned gz, unsigned threads, const Args& args, const char* name, unsigned shared = 0, bool alone = false,
               std::pair<gpu_plan::RuleId, uint8_t> rule = {});
    // A copy named by what kernel_times calls it: an upload from host memory, a readback to it, or a copy on the device.
    // `end` is its end in pinned host memory, by which launch_copy may make it a kernel's.
    enum class HostEnd : unsigned { none, src, dst };
    static unsigned copy_blocks(size_t bytes) { return (unsigned)std::min<size_t>(1024, (bytes + 16 * kThreads - 1) / (16 * kThreads)); }   // of llmx_copy
    void hold_copy(void* dst, const void* src, size_t bytes, typename Api::CopyKind dir, const char* name, HostEnd end = HostEnd::none) {
        hold({Held::copy, nullptr, unsigned(end), 0, 0, 0, name, 0, 0, dst, src, bytes, dir});
    }
    // A copy between a grid guard and the words behind fault_, in the stream's order and never held, since arm runs inside a flush.
    void guard_copy(void* dst, const void* src, size_t bytes, HostEnd end) {
        launch_copy({Held::copy, nullptr, unsigned(end), 0, 0, 0, "grid_guard", 0, 0, dst, src, bytes, end == HostEnd::src ? Api::kToDevice : Api::kToHost}, stream_);
    }
    void hold_fill(void* dst, size_t bytes) { hold({Held::fill, nullptr, 0, 0, 0, 0, "zero_async", 0, 0, dst, nullptr, bytes, Api::kAnyCopy}); }
    // The stream waits until *word is at least `value`, or writes `value` there once the work before it is done.
    void hold_wait(uint64_t* word, uint64_t value) { hold({Held::wait_word, nullptr, 0, 0, 0, 0, "wait_word", 0, 0, word, nullptr, value, Api::kAnyCopy}); }
    // Whether a stream that waited for landed bytes must record an event of its own behind the wait and before the work that reads them, whichever stream it is.
    // A copy engine writes past the card's cache and the wait leaves the cache as it is, so the record drops the lines of the old bytes (docs/ROCM.md, Streams).
    bool fences_landed() const { return land_.ring.past_cache(); }
    // hold_wait for a word behind landed bytes that the work after it reads (ExpertRing::reads_landed).
    void hold_landed(uint64_t* word, uint64_t value) {
        if (!fences_landed()) return hold_wait(word, value);
        if (!landed_) {
            // An event belongs to the thread's current device, and a tensor group's flush leaves another member's current.
            Api::check(Api::set_device(dev_.index), "set_device");
            Api::check(Api::event_create(&landed_, false), "event_create");
        }
        hold_wait(word, value), hold_record(landed_), ++landed_fences_;
    }
    void hold_write(uint64_t* word, uint64_t value) { hold({Held::write_word, nullptr, 0, 0, 0, 0, "write_word", 0, 0, word, nullptr, value, Api::kAnyCopy}); }
    // The stream waits for the work before the event's last record when this is flushed, on another stream of this device.
    void hold_wait_event(typename Api::Event event) { hold({Held::wait_event, nullptr, 0, 0, 0, 0, "stream_wait_event", 0, 0, (void*)event, nullptr, 0, Api::kAnyCopy}); }
    // A handoff's marks where stream words do not cross devices: the stream waits for another device's event, as for a word, or records one once the work before it is done.
    void hold_wait_peer(typename Api::Event event) { hold({Held::wait_peer, nullptr, 0, 0, 0, 0, "wait_peer", 0, 0, (void*)event, nullptr, 0, Api::kAnyCopy}); }
    void hold_record(typename Api::Event event) { hold({Held::record, nullptr, 0, 0, 0, 0, "record", 0, 0, (void*)event, nullptr, 0, Api::kAnyCopy}); }
    // The next host ring slot, its use's wait held before the device touches it: the host's copy-out of its last use, or the host's fill of this one.
    void open_slot(bool to_plain);
    // The open slot's job goes to the host before its word is held, so a stream that reaches the word never waits on a job not yet queued.
    void close_slot();
    // A copy between a plain buffer and device-side memory in slot-sized pieces, which the ring's threads copy on the host.
    void ring_copy(bool to_plain, const GpuBuffer<Api>& plain, size_t plain_off, uint8_t* device, size_t bytes);
    // A refused launch drops the held operations after it: the ring words among them, and the open slot's, go to the stream behind what it took, so the ring's jobs end and later copies go on.
    void settle_ring(const std::vector<Held>& ops, size_t from) noexcept;
    // A slot towards the device is free again only after the wait for its fill.
    void settle_word(HostRing<Api>& r, typename Api::Stream s, void* word, uint64_t use);
    // Issues the held operations in order; one HIP refuses throws naming it, and those after it are dropped with it.
    // While some member of a tensor group holds a sum's kernels, a flush of any member issues every member's held operations in member order, so no device waits in a sum on a launch the host still holds.
    void flush();
    // flush for the callers that cannot throw: a held sum's launch that failed in it cancels the sum, which its collective tells (Collective::gave_up).
    void flush_quiet() noexcept;
    bool held_sums() const;
    // Whether a whole sum just held goes to its streams now: where its collective did not hold it, and on a backend that times once no member's is pending, so the members' parts leave together and short.
    bool whole_due() const;
    // Whether `ops` hold a kernel this backend has not issued before, which notes them all as issued.
    bool first_launch(const std::vector<Held>& ops);
    // Whether this submission launches its kernels in graph runs: a decode submission of a backend that does not time each kernel.
    bool runs_on() const { return Api::kRunGraphs && !timing_ && !wide(); }
    // A call of more rows than a decode step holds makes the submission a prompt's, which launches no runs.
    static constexpr size_t kRunRows = 8;
    void widen(size_t rows);
    // An embedding's ids are several a row where a model keeps streams or hashed heads, so more of them than kRunRows make the submission a prompt's only until a product or step names its rows.
    void gathered(size_t ids) { ids_ |= ids > kRunRows; }
    bool wide() const { return wide_ || (ids_ && !rows_); }
    void flush_own(bool own = true);
    // A peer in the group's flush keeps its pending take for its own next launch, which may fold it (llmx_hc_entry), unless the take is a whole sum, which goes with its peers'.
    // Puts the held operations in launch order, and where runs build first (Api::build_runs_first) finds or builds every run's exec, so no build comes after a launch of the same flush; a build that throws is thrown by launch_own.
    void ready_own(bool own);
    void launch_own();
    // Packets in flight (docs/src/backends-gpu.md, Packets in flight): the stream's packets are counted as issued, and every kMarkEvery of them an event marks how far the device has come.
    // A kernel is one packet and an event one; a copy, a fill or a word counts as kOpPackets, since the runtime may take several for it.
    static constexpr size_t kMarkEvery = 1024, kMarks = 16, kOpPackets = 4;
    std::array<typename Api::Event, kMarks> marks_{};
    std::array<uint64_t, kMarks> mark_at_{};   // packets_ when each mark was recorded
    uint64_t packets_ = 0, packets_done_ = 0, packets_marked_ = 0;   // issued, known done by a mark, and at the last mark
    size_t mark_first_ = 0, mark_next_ = 0;   // the oldest mark not known done and the next to record
    // Records a due mark, and with `wait` holds the host while more than half the runtime's ring is in flight, until the oldest marks are done; the device keeps thousands of packets queued throughout.
    void pace(bool wait);
    // A timing backend's i-th timing event of the reading interval, made the first time an interval reaches it and kept for the next.
    typename Api::Event timed_event(size_t i);
    // The stream every collective of this backend sends its lanes' sums on (`beside`) or its copies' copies on, made the first time one asks.
    // One of each a backend, however many collectives it joins, keeps a device at four hardware queues with HIP's null stream, one to each compute pipe, since two sums waiting on one pipe can starve each other (docs/src/backends-gpu.md).
    typename Api::Stream sum_stream(bool copies);
    // Runs (docs/src/backends-gpu.md, Runs): where a graph's kernel arguments live in device memory (Api::kRunGraphs), kMinRun or more held kernels in a row launch as one graph exec.
    // A run seen once before builds an exec kept among the kRuns last launched; a full cache admits one only if it came back sooner than its least recently launched exec.
    struct Run {
        std::vector<uint8_t> key;   // each kernel's function, grid, block, shared bytes and argument bytes, in order
        uint64_t hash;
        void* exec = nullptr;
        size_t launched = 0;   // run_calls_ at its last launch
    };
    static constexpr size_t kMinRun = 8, kRuns = 64, kSeen = 1024;   // from where a graph launch's fixed cost is repaid (docs/STATUS-2026-11.md, ROCm kernel arguments in device memory)
    static constexpr size_t kRunBytes = size_t(2) << 20;   // device memory HIP takes an exec, its arguments in a page of their own (measured on an MI50)
    std::list<Run> runs_;   // the most recently launched first
    std::unordered_multimap<uint64_t, typename std::list<Run>::iterator> run_index_;
    std::vector<uint8_t> run_key_;
    // Runs seen without an exec, by their key's hash: run_calls_ when last seen, the newest kSeen in the first map and the kSeen before them in the second, so runs of one pass never displace each other.
    std::unordered_map<uint64_t, size_t> run_seen_, run_seen_before_;
    size_t run_calls_ = 0;   // every run issued, as an exec or one kernel at a time
    std::vector<void*> retired_runs_;   // execs evicted since the last ticket
    // Takes an exec out of the cache, for the graves to destroy once the work recorded before the next ticket is done.
    void retire_run(typename std::list<Run>::iterator run);
    size_t run_launches_ = 0, run_builds_ = 0;   // since take_runs last read them
    // A run's held operations and exec, null where its kernels launch one at a time; ready_runs_ holds those ready_own readied for the flush, in order.
    struct ReadyRun {
        size_t from, to;
        void* exec;
    };
    std::vector<ReadyRun> ready_runs_;
    std::exception_ptr ready_failed_;
    // The end of the run of kernels that may start at ops[i], or i where none does.
    static size_t run_end(const std::vector<Held>& ops, size_t i);
    // The run that starts at ops[i], if one does: readied by ready_own where runs build first, else found or built here, between the launches before it and its own.
    bool run_at(const std::vector<Held>& ops, const std::vector<uint8_t>& bytes, size_t i, size_t& next, ReadyRun& r);
    void launch_one(const Held& op, std::vector<uint8_t>& bytes);
    void launch_copy(const Held& op, typename Api::Stream stream);
    // Whether work issued to the main stream before now may still be unfinished.
    bool behind_work() { return work_ahead_ || !done(compute_last_); }
    // The exec of the run of ops from `from` to `to`, found or built, or null where its kernels launch one at a time.
    void* find_run(const std::vector<Held>& ops, size_t from, size_t to, const std::vector<uint8_t>& bytes);
    template <class> friend class GpuCollective;
    template <class> friend class GpuHandoff;
    template <class> friend class GroupFlush;

    typename Api::Device dev_;
    std::shared_ptr<Graves<Api>> graves_ = std::make_shared<Graves<Api>>();   // before every buffer member, so it outlives them
    typename Api::Stream stream_ = nullptr;
    typename Api::Stream beside_stream_ = nullptr, copy_stream_ = nullptr;   // sum_stream's, null until a collective asks
    double launch_ms_ = 0;   // the host's time in flush's launches (host_times)
    typename Api::Module module_ = nullptr, int16_module_ = nullptr, dot_module_ = nullptr, wave64_module_ = nullptr, tile_module_ = nullptr, set_module_ = nullptr, route_module_ = nullptr, step_pair_module_ = nullptr, columns_module_ = nullptr;
    bool generic_ = false;   // --kernels generic: no row of the plan is live, so every op runs its type family on the file's rows
    uint64_t live_[(size_t)gpu_plan::Op::kOps] = {};  // each op's live rows, a bit a row (plan_rows)
    mutable size_t ruled_[(size_t)gpu_plan::Op::kOps][gpu_plan::kRuleRows] = {};  // the calls each row took since take_kernel_paths last read them
    size_t row_launches_[(size_t)gpu_plan::Op::kOps * gpu_plan::kRuleRows][gpu_plan::kLaunchSlots + 1] = {};  // the launches each row took since take_kernel_paths last read them, by the kernel's place among its own (gpu_plan::launches)
    bool relaxed_ = false;   // --numerics relaxed: the plan's rows of another order are live (kLaneRows, kStandInRows)
    unsigned said_ = 0;  // the fallback kinds already said, a bit each (fell_back)
    size_t fell_[(size_t)Fallback::kKinds] = {};  // the fallbacks of each kind since take_kernel_paths last read them
    BufferPtr parts_;  // attention's chunk partials, grown as calls need
    BufferPtr sparse_;  // sparse attention's scratch rows, grown as calls need
    std::vector<size_t> sparse_named_;   // each layer's rows named by its last sparse attention
    // Two twin slots, each the twin of a product's activations or of a producer's output, grown as calls need, so the routed act's twin leaves the mixed streams' for the shared expert (Vulkan's twins, at the count that pattern needs).
    std::array<BufferPtr, 2> twin_{};
    std::array<Kept, 2> kept_{};   // the newer first
    struct {
        const float* x = nullptr;
        size_t values = 0;
    } sole_;   // the values whose kept twin is their only whole copy (sole_twin)
    size_t twin_slot_ = 0;   // the slot of the twin the last product read
    BufferPtr moe_out_;   // a routed down projection's slots before they join the residual
    BufferPtr expert_ids_;  // a cached step's round: each entry's slot, or none
    BufferPtr ids_aside_, parts_aside_, flags_aside_;  // set_round_aside's pair, reserved at the rows of a pass let in (PassWidths::apart_rows), and the kept flags
    // The device's expert ring (cached_step, ExpertRing::of).
    std::unique_ptr<ExpertRing> ring_;
    BufferPtr look_hand_;      // the word a cache step's lookup answers in: the step's number above its count of picks outside a slot
    unsigned look_seq_ = 0;    // the latest such step
    BufferPtr look_y_;         // a one-row-form step's output before its products, which a step that is given back returns to
    std::atomic<int64_t> wait_us_{0};   // the last wait that did not end at its first query, which wait_nap takes as the next one's length
    std::atomic<bool> has_ring_{false};   // an expert ring runs, so a wait looks at its landings
    std::unique_ptr<HostRing<Api>> host_ring_, beside_ring_;   // move Memory::host buffers for the main stream and the beside window; their slots are pinned by ready_plain or the first such copy
    HostRing<Api>& ring() { return beside_open_ ? *beside_ring_ : *host_ring_; }
    bool keep_slot_ = false;   // a chunk flush leaves the open host ring slot filling
    BufferPtr delta_counter_;   // llmx_delta_step's (view, K head), llmx_delta_step_row's two a (view, K head) and llmx_attention_rel_sink's (row, head group) counters, zero between launches
    unsigned* block_counters() {
        if (!delta_counter_) {
            delta_counter_ = alloc(kDeltaCounters * sizeof(unsigned), Memory::device);
            hold_fill(as_gpu<Api>(*delta_counter_).data(), kDeltaCounters * sizeof(unsigned));
        }
        return (unsigned*)as_gpu<Api>(*delta_counter_).data();
    }
    BufferPtr terms_counter_;   // attention_terms' finished parts a (row, head group), zero between launches
    BufferPtr guess_scratch_;              // the guess kernel's sums and counts, zero between launches (foretell)
    size_t guess_cap_ = SIZE_MAX;          // the tests' bound on the guess's resident workgroups (guess_cap)
    int guess_per_cu_ = -1;                // the guess kernel's workgroups a compute unit holds, read once
    BufferPtr step_counter_, step_twin_;   // the fused launches' finished blocks (moe_step's route, moe_router), zero between launches, and the fused moe_step's shared act's twin
    unsigned* step_counter() {
        if (!step_counter_) {
            step_counter_ = alloc(4 * 64, Memory::device);
            hold_fill(as_gpu<Api>(*step_counter_).data(), 4 * 64);
        }
        return (unsigned*)as_gpu<Api>(*step_counter_).data();
    }
    // llmx_conv_ring_mix4's grid barrier, the last word of step_counter's, which no other launch takes.
    unsigned* conv_mix_bar() { return step_counter() + 15; }
    int step_up_per_cu_[3][(kMoeStepDownQ8 - kMoeStepUpQ4K) / 2 + (kMoeStepDownQ4K16 - kMoeStepUpQ4K16) / 2] = {{-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}, {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}, {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}};   // the wide gate+up builds' resident workgroups a compute unit, by chain count and one-chain lean build, found at their first step
    int reduce_per_cu_ = -1;   // the tile reduce's resident workgroups a compute unit, found at its first launch, which caps its grid
    BufferPtr moe_tab_;   // a grouped routed call's groups and entries (kernels/f32_moe_route.h, llmx_moe_group)
    int want_twin_ = 0;   // the class of the last twin a product read, 1 block-int16 and 2 block-int8, which producers write; 0 before any
    bool want_sums_ = true;   // whether the last product with prompt tiles read the half sums (TwinKernels::tile_sums), which producers then write
    BufferPtr staged_;   // a product bound for host memory, formed here first
    BufferPtr partials_;   // the parts of a split tile call, grown as calls need (split_turn)
    size_t partials_refused_ = SIZE_MAX, partials_refused_at_ = 0;   // the size of partials_ the device last refused, and Graves::free_rounds before it was asked
    BufferPtr scores_;   // the indexer's scores of 16 rows at most, grown as calls need
    BufferPtr dot_rows_;   // matmul_at_ids's gathered head rows, priced (scratch_sizes)
    BufferPtr argmax_parts_;   // argmax_rows' slice maxima and ids, grown as calls need
    BufferPtr select_state_;   // the wide selection's histograms and slice counts, zero between calls
    size_t driver_scratch_ = 0;   // the runtime's private scratch for the kernels that spill, taken at their first launch
    size_t rows_per_block_ = kThreads / dev_.caps.subgroup_size;   // the row kernel's output rows a block, a wave each
    std::array<typename Api::Function, kKernels> kernels_{};
    std::array<typename Api::Event, kEvents> events_{};
    std::array<std::atomic<uint32_t>, kEvents> syncing_{};   // per event slot, the threads in its synchronise (done, record)
    std::array<std::atomic<Ticket>, kEvents> slot_ticket_{};   // per event slot, the ticket recorded in it, 0 while record reuses it
    std::array<typename Api::Event, kEvents> starts_{};   // each ticket's first operation after its cross-device waits, timed against events_ (busy_ms)
    Ring args_, stage_;   // the argument ring and the staging ring
    PassBlock pass_;
    std::array<Upload, kUploads> uploads_{};
    size_t next_upload_ = 0;
    uint64_t landed_fences_ = 0;   // landed_fences
    TicketLedger tickets_;
    typename Api::Stream host_stream_ = nullptr;   // the stream of the copies between begin_beside and submit_beside, made at the first
    typename Api::Event landed_ = nullptr;           // recorded behind a wait for landed bytes, for its fence alone (hold_landed)
    typename Api::Event fork_ = nullptr;             // recorded on the main stream where a beside copy begins, which that stream's earlier work precedes
    bool beside_open_ = false, beside_opened_ = false;
    std::array<std::atomic<uint64_t>, kEvents> ring_seq_{};   // per event slot, the host ring job its ticket covers
    std::array<std::atomic<uint64_t>, kEvents> main_seq_{};   // per beside event slot, the main ring job queued before its window, which its ticket also covers
    uint64_t beside_main_seq_ = 0;                            // the main ring's last job when the open beside window began
    std::array<std::atomic<bool>, kEvents> beside_slot_{};   // per event slot, whether its ticket is on the beside stream; read by any thread that asks done()
    Ticket compute_last_ = 0, beside_last_ = 0;      // the last ticket of each stream
    bool opened_ = false;
    unsigned copy_groups_[2] = {};   // the groups of llmx_copy_host from the host and to it, 0 where the runtime queues every copy itself
    bool work_ahead_ = false;   // whether the main stream took an operation since its last ticket
    bool started_ = false;   // the open ticket's start event is recorded
    bool waited_ = false;    // the open ticket waits on another device before its first operation
    std::array<std::atomic<bool>, kEvents> chained_{};   // per event slot, its ticket starts at the previous ticket's end event rather than its own start (start); read by busy_ms on another thread
    bool reading_ = false;   // device_ms has been read, so record keeps the busy time of tickets whose events it reuses (fold)
    Ticket read_ = 0;   // the last ticket device_ms counted
    double folded_ms_ = 0;   // the busy time fold kept since that reading
    static constexpr size_t kFirstChunk = 32;
    bool beside_asked_ = false;   // asked_ of the main submission open across a beside window
    bool asked_ = false;   // the open submission asked at kFirstChunk held whether its device had nothing running
    bool wide_ = false;   // the open submission holds a product or step of more than one row, which launches no runs (docs/src/backends-gpu.md, Runs)
    bool ids_ = false, rows_ = false;   // an embedding gathered more ids than kRunRows; a product or step named the submission's rows (wide)
    const std::vector<GpuBackend<Api>*>* group_ = nullptr;   // the members of the collective whose sum this member last held, in order (flush)
    bool sum_held_ = false;   // a sum's kernels are held here and not yet issued
    bool group_flush_ = false;   // the group's flush is issuing the members' operations
    unsigned* sum_status_ = nullptr;   // the held sum's status word in its collective, set where its launch fails so the group turns conservative
    unsigned* sum_cancel_ = nullptr;   // the collective's cancel word, set there too so launched peers stop waiting
    size_t sum_end_ = 0;   // ops_ held up to the held sum's last launch on this member
    bool in_sum_ = false;   // the collective is holding one sum's launches on its members (hold)
    std::vector<Held> ops_;   // the stream operations held since the last flush
    std::vector<uint8_t> op_bytes_;   // their kernels' arguments
    const bool timing_;   // made for diagnostics, so flush times its kernels, copies and fills (kernel_times)
    bool head_ = false;   // on a timing backend, the products being issued are the output head's
    std::set<typename Api::Function> issued_;   // on a timing backend, the kernels a flush has issued (first_launch)
    struct TimedOp {
        const char* name;
        bool head, kernel;
    };
    // A reading times the first kTimedOps ops of its interval, each between a start and an end event, which bounds the events a long interval takes.
    static constexpr size_t kTimedOps = 4096;
    std::vector<TimedOp> timed_;   // the ops timed since the last reading
    size_t untimed_ = 0;   // the ops past kTimedOps since the last reading
    BufferPtr gate_;   // a timing backend's gate word in host memory, which each flush's stream waits on until the host sets it to gated_
    uint64_t gated_ = 0;
    std::vector<typename Api::Event> timed_events_;   // their start and end events, two an op
    size_t launched_[kKernels] = {};   // launches of each kernel since gpu_take_launches last read them
    size_t unplanned_[kKernels] = {};   // those no plan row decided, since take_kernel_paths last read them
    GpuGrid grids_[kKernels] = {};     // the widest grid and block of each kernel that launch() issued since rocm_take_grids last read them
    std::string route_only_;   // gpu_route_only's filter of the routed tile builds, empty for all of them
    bool planar_entries_alone_ = false;   // rocm_planar_entries_alone's: decode rows of planar fours never take the grouped readers
    std::chrono::microseconds delay_{0};   // delay_launches' sleep before each timed launch
    // A call of copies beside the streams (Copies) whose copies had not all ended at the last look: its word, value and buffer where it has one, held since its owner may let it go once the word is there, and what its copies touch.
    struct Landing {
        uint64_t* word = nullptr;   // null once a look saw it come, which leaves the slot and the signal in flight and the word to the next call
        uint64_t value = 0;
        std::shared_ptr<const void> words;
        std::vector<std::weak_ptr<const void>> on;
        typename CopyRing<Api>::Call copies{};
        size_t left = 0;         // how many of them had not ended at the last look
        uint64_t call = 0;       // its number among the calls, from 1
        bool whole = false;      // its word's copy was issued, so it ends by itself
        std::vector<std::shared_ptr<const void>> kept{};   // what a queued copy that ended touched, on its way out of the lock
        BehindPtr behind{};      // the queued copy it is a piece of, of `bytes` bytes and no word, else null
        size_t bytes = 0;
        bool witness = false;    // the ring's witness(), which nobody waits for
        // The word is at the value or past it, as its owner may put a later one there; the copies behind a word are their signals' to speak for.
        bool there() const { return !word || (host_load(word) & ~kLandFailed) >= value; }
    };
    enum class Land : uint8_t { landed, failed, unsupported, call, piece, after, word, value, closed, room, copy, engine_shared, by_kernel, behind, held_up, moving, kKinds };
    // One direction's copies beside the streams: the ring they go on and the calls whose copies had not all ended at the last look, land()'s in land_ and those of expert slots back to host memory in back_.
    struct Copies {
        CopyRing<Api> ring;
        std::mutex m;
        std::vector<Landing> calls;
        uint64_t made = 0;       // the calls that issued a copy
        std::chrono::steady_clock::time_point moved;   // when a copy was last seen to end, or a call was made with none under way
        std::chrono::steady_clock::time_point shown;   // when the device was last seen to run since, or `moved`
        std::chrono::steady_clock::duration ran{};     // for how long it was seen to since `moved`
        uint64_t seen = 0;                             // the other direction's `ends` at the last look
        std::atomic<uint64_t> ends{0};                 // the looks here that saw a copy end
        std::atomic<bool> asks{false};                 // whether none ended for so long that the other direction is to show whether the device runs
        std::vector<std::shared_ptr<const void>> stranded;   // room for all a call under way or a queued copy touches is made before its first copy
        bool closed = false;
        bool moving = false;     // the ring waits for its last calls to move to another stream (move_ring), so it takes none
        bool lost = false;       // a call was given up whose copies had not all ended well

        void go_on() { moved = shown = std::chrono::steady_clock::now(), ran = {}; }
        // A copy of the other direction ended since the last look, so the device ran; the time since counts for at most 100 ms, as a stop may lie in it.
        void show(uint64_t others) {
            if (others == seen) return;
            const auto now = std::chrono::steady_clock::now();
            ran += std::min<std::chrono::steady_clock::duration>(now - shown, std::chrono::milliseconds(100)), shown = now, seen = others;
        }
    };
    // This backend's streams whose work can wait for a copy beside them, or for work that does.
    std::vector<typename Api::Stream> waiting_streams() const {
        std::vector<typename Api::Stream> s{stream_};
        for (const auto x : {host_stream_, beside_stream_})
            if (x) s.push_back(x);
        return s;
    }
    // Why `land` has no ring to copy on.
    Land no_ring() const { return land_.ring.held_up() ? Land::held_up : Land::unsupported; }
    // The ring whose copies c's should not stand behind, which was given its stream first.
    const CopyRing<Api>* ring_beside(const Copies& c) const { return &c == &back_ ? &land_.ring : nullptr; }
    void open_by_kernel(Copies& c, bool to_host) {
        (void)c.ring.open(dev_, to_host, kernels_[kCopyBeside], waiting_streams(), ring_beside(c));
        note_held_up(c);
    }
    // After a stream was added to waiting_streams. Nothing waits with the lock held: a call made during the first round has its direction refuse more until the ring has moved, so the second finds none.
    void move_ring(Copies& c) {
        if (!c.ring.by_kernel()) return;
        struct Moving {
            Copies& c;
            ~Moving() {
                const std::lock_guard<std::mutex> lock(c.m);
                c.moving = false;
            }
        } const moving{c};
        wait_copies(c);
        std::vector<Landing> gone;
        std::unique_lock<std::mutex> lock(c.m, std::defer_lock);
        for (;; wait_copies(c, true)) {
            // The copies of a call given up may never end, so the failure is told and not waited for.
            raise_failed();
            lock.lock();
            // A call given up since has left the list too, and its copies may still run on the stream that would go.
            if (!sweep_copies(c, gone) && c.calls.empty() && !c.ring.failed() && !device_failed()) break;
            c.moving = true;
            lock.unlock(), gone.clear();
        }
        const typename Api::Error e = c.ring.move(waiting_streams(), ring_beside(c));
        if (!c.ring) c.ring.leave_all(false);
        note_held_up(c);
        if (e == Api::kSuccess || e == Api::kNotReady) return;
        const bool back = &c == &back_;
        core::note("%sthe stream for copies %s the device was refused with %s as the work took one more, so %s", Api::prefix.c_str(), back ? "from" : "to", Api::error_name(e),
                   back ? "experts that leave the device are not copied back to host memory" : "the kernels read experts from host memory in place");
    }
    void note_held_up(const Copies& c) {
        if (c.ring.held_up() && !std::exchange(noted_held_up_, true)) core::note("%severy stream for copies beside the work stands still while the work waits, so the kernels read experts from host memory in place", Api::prefix.c_str());
    }
    // The reader's most calls under way: two waves' early calls and last ones, a guess's piece and the queued copies' pieces.
    static_assert(CopyRing<Api>::kCalls > 2 * (ExpertRing::Landing::kWords + 1) + 1 + CopyRing<Api>::kUnderWay, "a landing could be refused for want of a slot");
    // One call of `copies` copies and `rows` copies of runs on back_, which `issue` queues, `l` holding its word where it has one; false with none queued where there is no room or the device failed.
    // A call that failed part way stays among the calls, so wait_expert_slots covers the copies that did go.
    template <class Issue>
    bool slot_call(Landing l, size_t copies, size_t rows, const Issue& issue) {
        std::vector<Landing> gone;
        const std::lock_guard<std::mutex> lock(back_.m);
        if (!back_.ring || back_.closed || device_failed() || sweep_copies(back_, gone)) return false;
        if (back_.moving) return lands_[(size_t)Land::moving].fetch_add(1, std::memory_order_relaxed), false;
        Api::check(Api::set_device(dev_.index), "set_device");
        back_.calls.reserve(back_.calls.size() + 1), room_to_strand(back_, 1);
        // back_ needs no bound of its calls: refused copies back only lose the experts they would have kept.
        if (!back_.ring.take(l.copies, copies, rows)) return false;
        const typename Api::Error e = issue(l.copies);
        if (e != Api::kSuccess) back_.ring.skip(l.copies);
        took(back_, std::move(l), true);
        if (back_.ring.shared()) lands_[(size_t)Land::engine_shared].fetch_add(1, std::memory_order_relaxed);
        if (back_.ring.by_kernel()) lands_[(size_t)Land::by_kernel].fetch_add(1, std::memory_order_relaxed);
        Api::check(e, "engine_copy");
        return true;
    }
    // With c.m held and room made: a call whose copies were issued, `whole` where it ends by itself.
    static void took(Copies& c, Landing&& l, bool whole) {
        if (c.calls.empty()) c.go_on();
        l.call = ++c.made, l.whole = whole, l.left = l.copies.copies + l.copies.rows;
        c.calls.push_back(std::move(l));
    }
    // With c.m held: moves the calls that ended, and what the queued copies that ended touched, to `gone`, which goes only after the lock as its buffers take the graves'.
    // Says why the backend is to fail, for latch(), or null: a copy failed, or none ended for kLandLimit of the device's running time or CopyRing::silent_limit by the wall clock.
    const char* sweep_copies(Copies& c, std::vector<Landing>& gone);
    static constexpr std::chrono::seconds kLandLimit{10};   // of the device's own running time: a bound on one copy, an array of one expert, past what any link takes (docs/src/backends-gpu.md)
    // Fails the backend where sweep_copies says so of either direction, and has a direction that copies nothing show whether the device runs where the other stands still; called with no lock.
    void watch_copies() noexcept;
    // Until every call made before has ended, or with `all` none is listed, a witness included, or the backend failed (watch_copies).
    void wait_copies(Copies& c, bool all = false) noexcept;
    // The device's results may be read: the calls whose words came have ended, no failure is latched and no expert pull faulted, or it throws.
    void raise_results();
    void raise_copies();
    // With c.m held and the failure latched, gives the calls whose words have not come theirs with kLandFailed, then lets the copies behind a failed one go on; what a copy that may still run touches is kept until the backend goes.
    void fail_copies(Copies& c, bool running) noexcept;
    // land() past the Api's own refusal.
    bool land_on(const Piece* pieces, size_t n, Ticket after, Buffer& words, size_t word_off, uint64_t value);
    // Why the pieces cannot be copied beside the work, or Land::landed with where each lies as the device sees it and what its copy touches, two of `on` a piece.
    Land parts_of(const Piece* pieces, size_t n, Ticket after, const GpuBuffer<Api>* words, std::vector<Behind::Part>& parts, std::vector<std::shared_ptr<const void>>& on);
    // With c.m held: the room in `stranded` for all that `more` things and the calls and copies there touch.
    static void room_to_strand(Copies& c, size_t more);
    // With c.m held and none of its calls under way: issues the ring's witness(), or nothing where there is no room, the ring is to move or it is refused.
    void send_witness(Copies& c) noexcept;
    // With land_.m held: issues the pieces of queued copies that have room, none while the ring is to move.
    void send_behind() noexcept;
    // Under land_.m: `change`, a look at the calls, then what has room; says whether a queued copy is left and gives `at` how `b` stands then.
    template <class Change>
    bool turn_behind(const Change& change, const Behind* b = nullptr, BehindAt* at = nullptr);
    std::atomic<uint64_t> noted_stop_{~uint64_t(0)};   // both directions' `ends` as a stop of the device's queues was last told, so each is told once
    bool noted_held_up_ = false;
    Copies land_, back_;   // land_'s ring open where the Api names a copy engine, back_'s at load by ready_frames before any step, so a step asks for it with no lock
    // What land() did with each call since take_kernel_paths last read it: landed, failed after its first copy, or refused by its reason.
    // Beside their outcome, engine_shared counts those of either direction on an engine another ring held as it was taken, by_kernel those a kernel copies for want of one, behind queued copies' pieces, moving either direction's refusals.
    static constexpr const char* kLandNames[] = {"landed", "failed", "unsupported", "call", "piece", "after", "word", "value", "closed", "room", "copy", "engine_shared", "by_kernel", "behind", "held_up", "moving"};
    static_assert(std::size(kLandNames) == (size_t)Land::kKinds);
    std::atomic<size_t> lands_[(size_t)Land::kKinds]{};
    std::mutex failed_mu_;
    std::string failed_;
    unsigned* fault_ = nullptr;   // host word a grid barrier past its deadline sets
    uint64_t* timeouts_ = nullptr;   // after fault_ in its allocation: [0] the armed grid barrier timeout in wall-clock ticks, [1] zero, the sources of arm's copies, [2] and [3] a guard's first value and then grid_timeout's reading
    uint64_t khz_ = 0;   // the device's wall clock
    bool splits_across_ = false;   // whether the f32 module takes a dense decode attention's launch as a grid with the splits in y (GPU_SPLITS_ACROSS, kernels/port.h)
    std::vector<char*> guards_;   // each module's llmx_grid_guard timeout on the device
    // Takes the driver's count of the time this process's queues were stopped, false where it gives none; the constructor's call comes before the Graves thread's.
    bool look_at_holds() noexcept {
        const auto r = holds_.read();
        if (r) held_queues.take(*r);
        return r.has_value();
    }
    typename Api::Holds holds_{dev_};
    static constexpr int kShareInjected = 2;   // share_'s bit for a test's answer, which the watch leaves alone
    std::atomic<int> share_{0};   // bit 0: the last reading of whether another process shares the device, which the Graves thread updates
    bool armed_ = false;   // whether the guards hold the deadline, as last copied on the stream
    std::map<std::vector<int>, GroupPath> group_paths_;   // per group of device indices led by this backend
    std::map<std::pair<std::vector<const Backend*>, size_t>, std::vector<size_t>> picks_;   // member_order's permutation by listing and width, asked once
    unsigned summed_by_ = 0;   // transport_bit of each transport a timed group of this device picked, which collective_bytes_per_row counts
    // The backends of this kind `members` names, this one first, with their device indices, refused as join refuses them.
    std::vector<GpuBackend<Api>*> group_of(const std::vector<Backend*>& members, std::vector<int>& ids);
    // This backend's path for the group of `ids`, probed and reported on stderr the first time the group is named.
    GroupPath& group_path(const std::vector<GpuBackend<Api>*>& group, const std::vector<int>& ids);
    // Records the transports `path` picks on every member of `group`, and reports the times its timing gave on stderr, where it gave any.
    static void timed_group(const std::vector<GpuBackend<Api>*>& group, const std::vector<int>& ids, const GroupPath& path, const std::string& times);
    // Makes `s` and runs an empty command on it, since a stream takes its hardware queue at its first command rather than when made.
    void open_stream(typename Api::Stream& s);
    // Destroys the stream the constructor makes where it is still open when it goes, which only a constructor that threw leaves, since the destructor's body closes it first.
    struct OpenStreams {
        GpuBackend* b;
        ~OpenStreams() {
            if (b->stream_) (void)Api::stream_destroy(b->stream_);
        }
    } open_streams_{this};
};

template <class Api>
GpuKVStorage<Api>::GpuKVStorage(GpuBackend<Api>& owner, const std::vector<KVShape>& shapes, size_t max_tokens, KVType kt, KVType vt,
                             const std::vector<size_t>& auxiliary_widths, const std::vector<AuxiliaryPool>& auxiliary_pools)
    : BlockKVStorage(owner, Api::name, kBlockTokens, shapes, max_tokens, kt, vt, auxiliary_widths, auxiliary_pools) {}

template <class Api>
std::vector<BufferPtr> GpuKVStorage<Api>::alloc_values(const std::vector<size_t>& bytes, const std::vector<BufferPtr>& keys) {
    std::vector<BufferPtr> parts = static_cast<GpuBackend<Api>&>(owner()).alloc_values(bytes, keys);
    return parts.empty() ? BlockKVStorage::alloc_values(bytes, keys) : parts;
}

// Dropping the old buffer is enough: its memory waits in the graves for the copies recorded before.
template <class Api>
void GpuKVStorage<Api>::retire(const BufferPtr&) {}

} // namespace
} // namespace backend

#include "backends/gpu/collective_core.hpp"
#include "backends/gpu/submit_core.hpp"
#include "backends/gpu/repack_core.hpp"
#include "backends/gpu/product_core.hpp"
#include "backends/gpu/row_ops_core.hpp"
#include "backends/gpu/hyper_core.hpp"
#include "backends/gpu/attention_core.hpp"
#include "backends/gpu/index_core.hpp"
#include "backends/gpu/expert_core.hpp"
