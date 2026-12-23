#pragma once
// The kernels use AVX2, FMA and F16C with no runtime check, so a build without them stops here with one error.
#if !defined(__AVX2__) || (!defined(_MSC_VER) && (!defined(__FMA__) || !defined(__F16C__)))
#error "the CPU backend needs AVX2, FMA and F16C: build with /arch:AVX2 on MSVC or -mavx2 -mfma -mf16c elsewhere (docs/BUILD.md)"
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <exception>
#include <limits>
#include <vector>
#include <atomic>

#include "backends/backend.hpp"
#include "backends/kernel_plan.hpp"
#include "core/bf16.hpp"
#include "backends/kv_storage.hpp"
#include "backends/cpu/prefill_placement.hpp"
#include "backends/cpu/q8_dots.hpp"
#include "core/cpus.hpp"
#include "core/fp16.hpp"
#include "core/host_memory.hpp"
#include "core/tanh.hpp"
#include "format/weight_scales.hpp"
#include "format/file_reader.hpp"
#include "quant/model_formats.hpp"
#include "quant/quant.hpp"

#include <immintrin.h>

namespace backend {

// Host storage: adopt borrows the caller's pointer to avoid duplicating weights; alloc owns its bytes.
// Owned bytes are the operating system's zero pages, so a buffer costs memory only where it is written: a KV cache backed whole at load takes address space until passes fill it.
class CpuBuffer final : public Buffer {
public:
    explicit CpuBuffer(size_t bytes) : owned_(bytes), size_(bytes) { ptr_ = owned_.data(); }
    CpuBuffer(const void* adopted, size_t bytes, std::shared_ptr<const format::FileReader> file = nullptr, uint64_t file_offset = 0)
        : size_(bytes), ptr_(const_cast<void*>(adopted)), file_(std::move(file)), file_offset_(file_offset) {}

    size_t size() const override { return size_; }
    const void* host_ptr() const override { return ptr_; }
    void* host_address() const { return ptr_; }
    // The file whose bytes at file_offset() are this buffer's, for a weight adopted with its file (Backend::adopt_file), else null.
    const format::FileReader* file() const override { return file_.get(); }
    uint64_t file_offset() const override { return file_offset_; }

private:
    core::HostPages owned_;
    size_t size_ = 0;
    void* ptr_ = nullptr;
    std::shared_ptr<const format::FileReader> file_;
    uint64_t file_offset_ = 0;
};

// KV block size selected by the screening in docs/KV-CACHE.md.
static const size_t KV_BLOCK_TOKENS = 128;

// KV blocks in host memory, kept and grown by BlockKVStorage (backends/kv_storage.hpp).
// Copies are eager, so a growth has no old buffer to keep, and each growth resolves the layers' host pointers once: attention walks the block table for every head of every query.
class CpuKVStorage final : public BlockKVStorage {
public:
    CpuKVStorage(Backend& owner, const std::vector<KVShape>& shapes, size_t max_tokens, KVType kt, KVType vt,
                 const std::vector<size_t>& auxiliary_widths, const std::vector<AuxiliaryPool>& auxiliary_pools)
        : BlockKVStorage(owner, "backend", KV_BLOCK_TOKENS, shapes, max_tokens, kt, vt, auxiliary_widths, auxiliary_pools),
          kp_(shapes.size(), nullptr), vp_(shapes.size(), nullptr) {}

    // Block `id` of a layer as bytes, and as the element type it holds; the caller checks the type and casts once per block.
    uint8_t* kraw(size_t layer, int32_t id) { return kp_[layer] + (size_t)id * k_block_bytes(layer); }
    uint8_t* vraw(size_t layer, int32_t id) { return vp_[layer] + (size_t)id * v_block_bytes(layer); }
    float* k(size_t layer, int32_t id) { return (float*)kraw(layer, id); }
    float* v(size_t layer, int32_t id) { return (float*)vraw(layer, id); }
    uint16_t* kh(size_t layer, int32_t id) { return (uint16_t*)kraw(layer, id); }
    uint16_t* vh(size_t layer, int32_t id) { return (uint16_t*)vraw(layer, id); }
    // The address of `token`'s auxiliary row of `layer` for `view`, the row kv_write stores, at the token's place among its block's token rows.
    float* auxiliary_row(size_t layer, const KVView& view, size_t token) const {
        const size_t bt = block_tokens();
        uint8_t* plane = (uint8_t*)static_cast<const CpuBuffer&>(*auxiliary_buffer(layer)).host_address();
        return (float*)(plane + (size_t)view.blocks[token / bt] * auxiliary_block_bytes(layer) + (token % bt) * auxiliary_width(layer) * sizeof(float));
    }
    // The one address of `group`'s pooled row of `layer` for `view` (BlockKVStorage::auxiliary_pool): in the block of the group's first token, after that block's token rows.
    // The owner allocates every block buffer, so the auxiliary plane is a CpuBuffer as the K and V planes after_growth checks are.
    float* pooled_row(size_t layer, const KVView& view, size_t group) const {
        const size_t tokens = auxiliary_pool(layer), token = size_mul(group, tokens), bt = block_tokens();
        uint8_t* plane = (uint8_t*)static_cast<const CpuBuffer&>(*auxiliary_buffer(layer)).host_address();
        return (float*)(plane + (size_t)view.blocks[token / bt] * auxiliary_block_bytes(layer) + auxiliary_rows_bytes(layer) +
                        (token % bt) / tokens * auxiliary_pool_width(layer) * sizeof(float));
    }

private:
    void retire(const BufferPtr&) override {}
    // The pointers are resolved into new tables and swapped in only once every one resolved.
    void after_growth(const std::vector<BufferPtr>& keys, const std::vector<BufferPtr>& values) override {
        std::vector<uint8_t*> kp(keys.size()), vp(values.size());
        for (size_t l = 0; l < keys.size(); ++l) {
            kp[l] = keys[l] ? host_bytes(*keys[l]) : nullptr;
            vp[l] = values[l] ? host_bytes(*values[l]) : nullptr;
        }
        kp_.swap(kp);
        vp_.swap(vp);
    }
    static uint8_t* host_bytes(Buffer& b) {
        auto* cpu = dynamic_cast<CpuBuffer*>(&b);
        if (!cpu) throw std::runtime_error("backend: KV storage needs host blocks");
        return (uint8_t*)cpu->host_address();
    }

    std::vector<uint8_t*> kp_, vp_;
};

// CPU implementation of the Backend interface.
// Uses AVX2 fused dequant+FMA for quantized matmuls with no scalar fallback; its scalar loops cover the tails of lengths that are not a multiple of 8.
class CpuBackend : public Backend {
public:
    // No worker starts here: the pool starts on the first dispatch that needs it, so a count set before any work costs no pool at the automatic size.
    CpuBackend() {
        threads_ = core::automatic_threads();
        rowbuf_.resize((size_t)threads_);
    }

    ~CpuBackend() override { stop_pool(); }

    std::vector<Dtype> native_dtypes() const override { return {Dtype::f16, Dtype::f32}; }
    bool emulates_dtype(Dtype dtype) const override { return dtype == Dtype::bf16; }
    std::string dtype_path(Dtype dtype) const override {
        if (dtype == Dtype::bf16) return "bf16 (matrix inputs), f32 (routers)";
        if (dtype == Dtype::f16)
            return "block-int16 (Q4/Q5/Q6/MXFP4 decode, wide K-quant and routed Q4/Q5/Q6 prompts), f16 (F8_E4M3), f32 (other products, routers)";
        return "f32";
    }

    bool supports_type(uint32_t type) const override { return quant::Registry::instance().get(type); }

    // A new count stops the running workers, and the next dispatch that needs workers starts them at that count.
    // The scratch is allocated before anything changes, so a failure leaves the backend as it was.
    void set_threads(int n) override {
        if (n == 0) return;
        int t = (n > 0) ? n : 1;
        if (t == threads_) return;
        if (prefill_active_) throw std::runtime_error("CPU threads cannot change during prefill");
        std::vector<std::vector<float>> rows((size_t)t);
        stop_pool();
        rowbuf_.swap(rows);
        threads_ = t;
    }

    int threads_available() const override { return threads_; }

    // Worker threads started over the backend's life, the calling thread not among them; tests read it to pin when the pool starts.
    size_t workers_started() const { return workers_started_; }

    // Weights on the host read the mapped file in place, so what counts against this is caches, activations and whatever a loader materializes.
    std::optional<size_t> memory_available() const override { return core::host_memory_available(); }
    bool memory_is_host() const override { return true; }
    // The host's own rule, a share of what it reports free (core::host_reserve), since the kernels' workspaces are not priced from the pass's widths there; host memory taken after the fit leaves it too (Model::save_host).
    size_t memory_kept(size_t free) const override { return core::host_reserve(free); }
    bool reads_in_place() const override { return true; }
    bool is_cpu() const override { return true; }
    // The same code on every x86 CPU of the AVX2 baseline, whatever its worker count, since every op is batch- and thread-invariant.
    std::string identity() const override { return "cpu"; }
    // A generated token takes the decode dots and every longer extent the prompt path, whose rows compute the same however they are batched (each_run).
    size_t row_class(size_t extent) const override { return extent <= 1 ? 1 : 2; }
    bool implements(Op) const override { return true; }

    // The kernel plan (backends/kernel_plan.hpp): each fast path is a row beside the generic op whose bits it gives, so --kernels generic turns it off and the record names it (docs/src/backends-cpu.md, Kernel plan).
    // A row's kernel is its id plus one; every row needs only the build's baseline, so each is live unless the generic switch is on.
    enum : uint16_t { kPromptPairsQ4K, kPromptPairsQ5K, kGroupDots, kStepThree, kCpuKernels };
    static constexpr const char* kCpuKernelNames[] = {"prompt_pairs_q4_k", "prompt_pairs_q5_k", "group_dots", "moe_step_three"};
    static_assert(std::size(kCpuKernelNames) == kCpuKernels);
    static constexpr int kAnyT = gpu_plan::kAnyType;
    // Q4_K and Q5_K prompt dots of 8 or more columns pair features across eight columns (q8::prompt_pairs), with dot_block's sums; a call's rows are its columns.
    static constexpr gpu_plan::Row kPromptRows[] = {
        {gpu_plan::Pick::prompt_pairs, {(int)quant::GGML_TYPE_Q4_K, kAnyT, kAnyT}, {kPromptPairsQ4K + 1}, 0, 0, 0, {8, ~0ull}},
        {gpu_plan::Pick::prompt_pairs, {(int)quant::GGML_TYPE_Q5_K, kAnyT, kAnyT}, {kPromptPairsQ5K + 1}, 0, 0, 0, {8, ~0ull}},
    };
    // Two or more decode projections on the decode dots in one pool dispatch over one quantized input, with the bits of each one's matmul; a call's columns are its projections.
    static constexpr gpu_plan::Row kGroupRows[] = {
        {gpu_plan::Pick::group_dots, {kAnyT, kAnyT, kAnyT}, {kGroupDots + 1}, 0, 0, 0, {}, {}, {}, {2, ~0ull}},
    };
    // A decode MoE step that decode_step takes, in three pool dispatches with the base step's bits.
    static constexpr gpu_plan::Row kStepRows[] = {
        {gpu_plan::Pick::step_three, {kAnyT, kAnyT, kAnyT}, {kStepThree + 1}, 0, 0, 0},
    };
    static_assert(gpu_plan::sound(kPromptRows) && gpu_plan::sound(kGroupRows) && gpu_plan::sound(kStepRows));
    // Every table with its op, the one list the plan, row_at and the record walk.
    template <class F>
    static void tables(F&& f) {
        f(gpu_plan::Op::prompt_tile, kPromptRows), f(gpu_plan::Op::dense_group, kGroupRows), f(gpu_plan::Op::moe_step, kStepRows);
    }
    // The row at a rule's place in an op's table, null past its end, and a kernel's name by its id plus one, null for none.
    static const gpu_plan::Row* row_at(gpu_plan::Op op, uint8_t rule) {
        const gpu_plan::Row* row = nullptr;
        tables([&](gpu_plan::Op o, const auto& rows) {
            if (o == op && rule < std::size(rows)) row = &rows[rule];
        });
        return row;
    }
    static const char* kernel_name(uint16_t kernel) { return kernel && kernel <= kCpuKernels ? kCpuKernelNames[kernel - 1] : nullptr; }
    void generic_kernels(bool on) override { generic_ = on; }
    // The record since the last reading (Backend::take_kernel_paths): the live rows, the calls each row took and each row's launches by kernel ("prompt_tile:0 prompt_pairs_q4_k").
    KernelPaths take_kernel_paths() override {
        KernelPaths p;
        tables([&](gpu_plan::Op op, const auto& rows) {
            for (uint8_t i = 0; i < std::size(rows); ++i) {
                const std::string id = std::string(gpu_plan::kOpNames[(size_t)op]) + ":" + std::to_string(i);
                if (!generic_) p.live.push_back(id);
                if (size_t& n = took_[(size_t)op][i]) p.took[id] = n, n = 0;
                if (size_t& n = row_launches_[(size_t)op][i]) p.launches[id + " " + kernel_name(row_at(op, i)->need_kernels[0])] = n, n = 0;
            }
        });
        return p;
    }
    // The runs of each kernel by name since the last call, which the plan twin reads beside the record (tests/plan_twins.hpp).
    std::map<std::string, size_t> kernel_launches() {
        std::map<std::string, size_t> m;
        for (uint16_t k = 0; k < kCpuKernels; ++k)
            if (launched_[k]) m[kCpuKernelNames[k]] = launched_[k], launched_[k] = 0;
        return m;
    }

    void run_prefill(const std::function<void()>& work) override {
        if (prefill_active_) throw std::runtime_error("Nested CPU prefill is unsupported");
        prefill_active_ = true;
        try {
            detail::PrefillPlacement placement(threads_);
            auto finish = [&](std::exception_ptr error) {
                if (placement.needs_restore()) {
                    try { run_parallel([&](int w) { placement.restore(w); }); }
                    catch (...) {
                        // A retry may repair scheduling, but cannot erase the checked failure.
                        auto cleanup_error = std::current_exception();
                        try { run_parallel([&](int w) { placement.restore(w); }); }
                        catch (...) {}
                        std::rethrow_exception(cleanup_error);
                    }
                }
                if (error) std::rethrow_exception(error);
            };
            try {
                if (placement.enabled())
                    run_parallel([&](int w) { placement.apply(w); });
            } catch (...) { finish(std::current_exception()); }
            if (placement.enabled() && !placement.applied()) finish(nullptr);
            try { work(); }
            catch (...) { finish(std::current_exception()); }
            finish(nullptr);
            prefill_active_ = false;
        } catch (...) {
            prefill_active_ = false;
            throw;
        }
    }

    // Run fn(0..threads_-1) across the pool: worker 0 is the calling thread, so a single-threaded backend never touches the pool at all.
    // The first dispatch at a count starts the pool (a failed start fails this dispatch before any participant runs, and the next tries again), and it blocks until every participant has returned, so the job is referenced, not copied.
    template <class F>
    void run_parallel(F&& fn) {
        held();
        if (threads_ <= 1) { fn(0); return; }
        if (pool_.empty()) start_pool();
        std::function<void(int)> job(std::ref(fn));   // ref -> no heap alloc
        {
            std::lock_guard<std::mutex> lk(m_);
            job_ = &job;
            job_entrants_ = false;
            pending_.store(threads_ - 1, std::memory_order_relaxed);
            epoch_++;
        }
        cv_work_.notify_all();
        std::exception_ptr error;
        try { fn(0); }
        catch (...) { error = std::current_exception(); }
        for (int i = 0; i < SPIN_LIMIT && pending_.load(std::memory_order_acquire); i++)
            _mm_pause();
        std::unique_lock<std::mutex> lk(m_);
        // Acquire, not relaxed: only the last worker takes the mutex to notify, so the waiter must acquire on pending_ itself to see a non-last worker's results.
        // This is the path after the spin budget ran out.
        cv_done_.wait(lk, [&] { return pending_.load(std::memory_order_acquire) == 0; });
        job_ = nullptr;
        if (!error) error = worker_error_;
        worker_error_ = nullptr;
        lk.unlock();
        // The borrowed callable must stay alive until all workers finish, including when the calling participant fails.
        if (error) std::rethrow_exception(error);
    }

    // Run fn, a loop over shared tasks that ignores its participant index, on the caller and whichever workers enter before the caller's own loop ends.
    // The dispatch waits for entrants only, so a worker still in the run queue never stalls it; the gate word holds the epoch, an open bit and the entrant count.
    template <class F>
    void run_entrants(F&& fn) {
        held();
        if (pool_.empty()) start_pool();
        std::function<void(int)> job(std::ref(fn));
        unsigned e;
        {
            std::lock_guard<std::mutex> lk(m_);
            job_ = &job;
            job_entrants_ = true;
            e = epoch_ + 1;
            gate_.store(uint64_t(e) << 32 | GATE_OPEN, std::memory_order_relaxed);
            epoch_++;
        }
        cv_work_.notify_all();
        std::exception_ptr error;
        try { fn(0); }
        catch (...) { error = std::current_exception(); }
        const uint64_t closed = uint64_t(e) << 32;
        gate_.fetch_and(~GATE_OPEN, std::memory_order_acq_rel);
        for (int i = 0; i < SPIN_LIMIT && gate_.load(std::memory_order_acquire) != closed; i++)
            _mm_pause();
        std::unique_lock<std::mutex> lk(m_);
        cv_done_.wait(lk, [&] { return gate_.load(std::memory_order_acquire) == closed; });
        job_ = nullptr;
        if (!error) error = worker_error_;
        worker_error_ = nullptr;
        lk.unlock();
        if (error) std::rethrow_exception(error);
    }

    void embed(Slice dst_s, WeightView weight, size_t nin,
               size_t nrows, const uint32_t* ids, size_t count) override {
        embed_rows(at(dst_s), weight, nin, nrows, ids, count);
    }

    // Rows `ids` of a table into host floats, a zero row for an id of nrows or more.
    void embed_rows(float* dst, WeightView weight, size_t nin, size_t nrows, const uint32_t* ids, size_t count) {
        const float* scales = weight.type == quant::GGML_TYPE_F8_E4M3 ? fp8_scales(weight, nin, nrows) : weight_scales(weight);
        const uint32_t type = weight.type;
        const uint8_t* rows = (const uint8_t*)bytes_at(weight.data);
        const quant::QuantType* qt = type == quant::GGML_TYPE_F32
                                   ? nullptr : quant::Registry::instance().get(type);
        if (type != quant::GGML_TYPE_F32 && (!qt || !qt->dequantize))
            throw std::runtime_error("backend: unsupported embedding type");
        const size_t stride = quant::row_bytes(type, nin);
        for (size_t i = 0; i < count; ++i) {
            if (ids[i] >= nrows) {
                std::fill_n(dst + i * nin, nin, 0.0f);
                continue;
            }
            const uint8_t* row = rows + (size_t)ids[i] * stride;
            if (qt) qt->dequantize(row, dst + i * nin, nin / qt->block_size);
            else std::memcpy(dst + i * nin, row, nin * sizeof(float));
            // An F8_E4M3 row takes its grid row's scale for each 128 inputs, NVFP4 its one scale.
            const float* g = type == quant::GGML_TYPE_F8_E4M3 ? scales + (size_t(ids[i]) >> weight.scale_shift) * (nin / quant::F8_E4M3_SCALE_INPUTS) : scales;
            if (scales)
                for (size_t j = 0; j < nin; ++j) dst[i * nin + j] *= g[type == quant::GGML_TYPE_F8_E4M3 ? j / quant::F8_E4M3_SCALE_INPUTS : 0];
        }
    }

    void embed_ids(Slice dst_s, WeightView weight, size_t nin, size_t nrows, CSlice ids_s, size_t count) override {
        weight_scales(weight);
        if (!count) return;
        span(*ids_s.buffer, ids_s.offset * sizeof(float), size_mul(count, sizeof(float)));
        span(*dst_s.buffer, dst_s.offset * sizeof(float), size_mul(size_mul(count, nin), sizeof(float)));
        const float* slots = at(ids_s);
        float* dst = at(dst_s);
        for (size_t i = 0; i < count; ++i) {
            uint32_t id;
            std::memcpy(&id, slots + i, sizeof(id));
            if (id < nrows) embed(Slice{dst_s.buffer, dst_s.offset + i * nin}, weight, nin, nrows, &id, 1);
            else std::fill(dst + i * nin, dst + (i + 1) * nin, 0.0f);
        }
    }

    void argmax_rows(Slice ids_s, CSlice logits_s, size_t rows, size_t n, CSlice after = {}, size_t skip = SIZE_MAX) override {
        if (!rows) return;
        if (n > UINT32_MAX) throw std::runtime_error("backend: argmax over more ids than 32 bits hold");
        span(*logits_s.buffer, logits_s.offset * sizeof(float), size_mul(size_mul(rows, n), sizeof(float)));
        span(*ids_s.buffer, ids_s.offset * sizeof(float), size_mul(rows, sizeof(float)));
        if (after.buffer) span(*after.buffer, after.offset * sizeof(float), size_mul(rows, sizeof(float)));
        const float* logits = at(logits_s);
        const float* prior = after.buffer ? at(after) : nullptr;
        float* ids = at(ids_s);
        for (size_t r = 0; r < rows; ++r) {
            const float* row = logits + r * n;
            const size_t first = skip == 0 ? 1 : 0;
            uint32_t best = (uint32_t)first;
            bool nan = first < n && std::isnan(row[first]);
            for (size_t i = first + 1; i < n; ++i) {
                if (i == skip) continue;
                nan = nan || std::isnan(row[i]);
                if (row[i] > row[best]) best = (uint32_t)i;
            }
            if (first >= n || nan || !std::isfinite(row[best])) best = (uint32_t)n;
            if (prior) {
                uint32_t before;
                std::memcpy(&before, prior + r, sizeof(before));
                if (before >= n) best = (uint32_t)n;
            }
            std::memcpy(ids + r, &best, sizeof(best));
        }
    }
    void argmax_part(Slice cands_s, CSlice logits_s, size_t rows, size_t n, size_t first, size_t slot, size_t slots, size_t skip = SIZE_MAX) override {
        if (!rows) return;
        const size_t own = part_skip(skip, first, n);
        if (!n || slot >= slots || first + n > kExactIds || (n == 1 && own == 0))
            throw std::runtime_error("backend: argmax_part over no ids, ids a float does not hold, or a slot past its row");
        span(*logits_s.buffer, logits_s.offset * sizeof(float), size_mul(size_mul(rows, n), sizeof(float)));
        span(*cands_s.buffer, cands_s.offset * sizeof(float), size_mul(size_mul(rows, slots), 3 * sizeof(float)));
        const float* logits = at(logits_s);
        float* cands = at(cands_s);
        for (size_t r = 0; r < rows; ++r) {
            const float* row = logits + r * n;
            size_t best = own == 0 ? 1 : 0;
            bool bad = std::isnan(row[best]);
            for (size_t i = best + 1; i < n; ++i) {
                if (i == own) continue;
                bad = bad || std::isnan(row[i]);
                if (row[i] > row[best]) best = i;
            }
            float* out = cands + r * slots * 3;
            std::fill(out, out + slots * 3, 0.0f);
            out[slot * 3] = row[best];
            out[slot * 3 + 1] = float(first + best);
            out[slot * 3 + 2] = bad || row[best] == INFINITY ? 1.0f : 0.0f;
        }
    }
    void argmax_pick(Slice ids_s, CSlice cands_s, size_t rows, size_t slots, size_t n, CSlice after = {}) override {
        if (!rows) return;
        if (!slots || n > kExactIds) throw std::runtime_error("backend: argmax_pick over no candidates or ids a float does not hold");
        span(*cands_s.buffer, cands_s.offset * sizeof(float), size_mul(size_mul(rows, slots), 3 * sizeof(float)));
        span(*ids_s.buffer, ids_s.offset * sizeof(float), size_mul(rows, sizeof(float)));
        if (after.buffer) span(*after.buffer, after.offset * sizeof(float), size_mul(rows, sizeof(float)));
        const float* cands = at(cands_s);
        const float* prior = after.buffer ? at(after) : nullptr;
        float* ids = at(ids_s);
        for (size_t r = 0; r < rows; ++r) {
            const float* row = cands + r * slots * 3;
            size_t best = 0;
            bool bad = false;
            for (size_t s = 0; s < slots; ++s) {
                bad = bad || row[s * 3 + 2] != 0.0f;
                if (row[s * 3] > row[best * 3]) best = s;
            }
            uint32_t id = (uint32_t)row[best * 3 + 1];
            if (bad || !std::isfinite(row[best * 3])) id = (uint32_t)n;
            if (prior) {
                uint32_t before;
                std::memcpy(&before, prior + r, sizeof(before));
                if (before >= n) id = (uint32_t)n;
            }
            std::memcpy(ids + r, &id, sizeof(id));
        }
    }

    // Host memory is host visible whatever was asked for.
    BufferPtr alloc(size_t bytes, Memory) override { return std::make_shared<CpuBuffer>(bytes); }

    BufferPtr adopt(const void* src, size_t bytes) override {
        if (!src && bytes) throw std::runtime_error("backend: adopting null storage");
        return std::make_shared<CpuBuffer>(src, bytes);
    }

    // Expert stacks read from their file read the picked experts at their offsets (read_experts); every other op reads src in place.
    BufferPtr adopt_file(const void* src, size_t bytes, std::shared_ptr<const format::FileReader> file, uint64_t offset) override {
        if (!src && bytes) throw std::runtime_error("backend: adopting null storage");
        return std::make_shared<CpuBuffer>(src, bytes, std::move(file), offset);
    }

    BufferPtr wrap_host(void* memory, size_t bytes) override { return memory ? std::make_shared<CpuBuffer>(memory, bytes) : nullptr; }

    // A tensor group of CPU backends in this process: each member's partial rows in its own host memory, and the sum read in member order on this backend's workers, every member's residual gaining the same sum.
    std::unique_ptr<Collective> join(const std::vector<Backend*>& members, size_t rows, size_t width, bool = false) override {
        if (members.empty() || members[0] != this) throw std::logic_error("backend: a collective is joined by its first member");
        for (Backend* m : members)
            if (!m || !m->is_cpu() || !dynamic_cast<CpuBackend*>(m)) throw std::runtime_error("backend: a CPU collective over a backend that is not the CPU");
        return std::make_unique<CpuCollective>(*this, members, rows, width);
    }
    // The member's partial rows.
    size_t collective_bytes_per_row(size_t, size_t width) const override { return size_mul(width, sizeof(float)); }

    // Eager: an op has completed by the time it returns, so there is never anything outstanding to wait for, and a ticket only counts.
    Ticket submit() override {
        const Ticket t = ticket_.load(std::memory_order_relaxed) + 1;
        const double ms = held_ ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - first_).count() : 0.0;
        busy_[t % kBusy].store(busy_[(t - 1) % kBusy].load(std::memory_order_relaxed) + ms, std::memory_order_release);
        held_ = false;
        ticket_.store(t, std::memory_order_release);
        return t;
    }
    void wait(Ticket) noexcept override {}
    // A submission's ops run at issue, so it holds the CPU from its first dispatch, write or copy (held) until submit; the host's waits on other devices come before that and stay outside it.
    // Ticket a's own slot is read, so a is kept only within kBusy - 2 of the last, short of the slot the next submit writes before its ticket shows (docs/src/backends-cpu.md).
    double busy_ms(Ticket a, Ticket b) override {
        const auto kept = [&] { const Ticket last = ticket_.load(std::memory_order_acquire); return a <= b && b <= last && last - a < kBusy - 1; };
        if (!kept()) return -1.0;
        const double ms = busy_[b % kBusy].load(std::memory_order_acquire) - busy_[a % kBusy].load(std::memory_order_acquire);
        return kept() ? ms : -1.0;
    }
    Ticket last_ticket() const noexcept override { return ticket_.load(std::memory_order_acquire); }
    void sync() noexcept override {}

    void read(const Buffer& src, size_t off, void* dst, size_t bytes) override {
        span(src, off, bytes);
        if (!bytes) return;
        std::memcpy(dst, (const uint8_t*)src.host_ptr() + off, bytes);
    }

    void write(Buffer& dst, size_t off, const void* src, size_t bytes) override {
        if (!src && bytes) throw std::runtime_error("backend: writing from null storage");
        span(dst, off, bytes);
        if (!bytes) return;
        held();
        std::memcpy((uint8_t*)host(dst) + off, src, bytes);
    }

    void copy(Buffer& dst, size_t dst_off, const Buffer& src, size_t src_off,
              size_t bytes) override {
        span(dst, dst_off, bytes);
        span(src, src_off, bytes);
        if (!bytes) return;
        held();
        std::memcpy((uint8_t*)host(dst) + dst_off,
                    (const uint8_t*)src.host_ptr() + src_off, bytes);
    }

    // The product lands in a scratch buffer kept across calls and is added to Y, so the arithmetic is the separate matmul and add exactly.
    void matmul_add(WeightView weight, CSlice X_s, Slice Y_s,
                    size_t nin, size_t nout, size_t nbatch, RowRuns runs = {}, Dtype dtype = Dtype::f16) override {
        weight_scales(weight);
        const size_t bytes = nout * nbatch * sizeof(float);
        if (!add_scratch_ || add_scratch_bytes_ < bytes) {
            add_scratch_ = alloc(bytes, Memory::device);
            add_scratch_bytes_ = bytes;
        }
        matmul(weight, X_s, {add_scratch_.get(), 0}, nin, nout, nbatch, runs, dtype);
        add(Y_s, {add_scratch_.get(), 0}, nout * nbatch);
    }
    BufferPtr add_scratch_;
    size_t add_scratch_bytes_ = 0;

    // With row runs a generated token (extent 1) takes the decode dots and a prompt's rows the batched path, so a row computes the same however it is batched, as on a device (backend.hpp RowRuns); without them a one-column call is decode.
    void matmul(WeightView weight, CSlice X_s, Slice Y_s,
                size_t nin, size_t nout, size_t nbatch, RowRuns runs = {}, Dtype dtype = Dtype::f16) override {
        const float* scales = weight_scales(weight);
        const uint32_t type = weight.type;
        const uint8_t* data = (const uint8_t*)bytes_at(weight.data);
        const float* X = dtype_input(X_s, size_mul(nbatch, nin), dtype);
        float* Y = at(Y_s);
        if (type == quant::GGML_TYPE_F8_E4M3) fp8_scales(weight, nin, nout);
        each_run(nbatch, runs, [&](size_t first, size_t count, bool decode) {
            matmul_raw(type, data, X + first * nin, Y + first * nout, nin, nout, count, decode, dtype, scales, weight.scale_shift);
        });
    }

    // Calls `each(first, count, decode)` over stretches of rows that take the same path.
    template <typename Fn>
    static void each_run(size_t nbatch, RowRuns runs, const Fn& each) {
        if (!nbatch) return;
        if (!runs.n) { each(0, nbatch, nbatch == 1); return; }
        for_each_run(nbatch, runs, [](const RowRun& r) { return r.extent <= 1; }, each);
    }

    // Decode columns of X against a quantized matrix through the 16-bit dots: every column quantized once, the rows of all of them split over the pool.
    void matvec_q8x(uint32_t type, const uint8_t* data, const float* X, float* Y, size_t nin, size_t nout, size_t ncols) {
        xq8_.reset(X, ncols, nin);
        prepare_x();
        if (ncols && nout) record_matrix_path(MatrixPath::block_int16);
        const size_t rb = quant::row_bytes(type, nin);
        split_rows(ncols * nout, [&](size_t r0, size_t r1) {
            for (size_t r = r0; r < r1; ++r) {
                const size_t c = r / nout, o = r - c * nout;
                Y[r] = q8::dot(type, data + o * rb, xq8_, c);
            }
        });
    }

    static constexpr size_t kPromptDotsFrom = 4096;   // the narrowest K-quant row a prompt meets through the prompt dots (matmul_raw)

    // A prompt's columns of X against a quantized matrix through the prompt dots (q8_dots.hpp dot_block): every column quantized once, 16-row stretches handed to workers as they free up, so a row's weights are unpacked once for all columns.
    void matmul_q8_prompt(uint32_t type, const uint8_t* data, const float* X, float* Y, size_t nin, size_t nout, size_t ncols) {
        xq8_.reset(X, ncols, nin);
        prepare_x();
        const gpu_plan::Choice pairs = ncols && nout ? take(gpu_plan::Op::prompt_tile, kPromptRows, {{(int)type, kAnyT, kAnyT}, ncols, nin, nout}) : gpu_plan::Choice{};
        const bool paired = pairs.rule != 0xff;
        if (paired) prompt_pairs_.reset(xq8_.x16, ncols);
        if (ncols && nout) record_matrix_path(MatrixPath::block_int16);
        const size_t rb = quant::row_bytes(type, nin), R = 16, tasks = (nout + R - 1) / R;
        prompt_rows_.resize(ncols);
        prompt_outs_.resize(ncols);
        for (size_t c = 0; c < ncols; ++c) {
            prompt_rows_[c] = c;
            prompt_outs_[c] = Y + c * nout;
        }
        std::atomic<size_t> next{0};
        auto work = [&](int) {
            for (size_t t = next.fetch_add(1); t < tasks; t = next.fetch_add(1)) {
                const size_t o0 = t * R, o1 = std::min(nout, o0 + R);
                if (paired && type == quant::GGML_TYPE_Q4_K)
                    q8::prompt_pairs<false>(data + o0 * rb, rb, o1 - o0, prompt_pairs_, prompt_outs_.data(), o0);
                else if (paired)
                    q8::prompt_pairs<true>(data + o0 * rb, rb, o1 - o0, prompt_pairs_, prompt_outs_.data(), o0);
                else
                    q8::dot_block(type, data + o0 * rb, rb, o1 - o0, xq8_, prompt_rows_.data(), ncols, prompt_outs_.data(), o0);
            }
        };
        held();
        if (threads_ <= 1 || tasks < 2) work(0);
        else run_parallel(work);
        if (paired) ran(gpu_plan::Op::prompt_tile, pairs);
    }

    // The matmul on host addresses, which an expert's matrix inside a stacked tensor needs; `decode` picks the decode dots, and otherwise a type with quantized dots takes the prompt dots and the rest the batched float path.
    void matmul_raw(uint32_t type, const uint8_t* data, const float* X, float* Y,
                    size_t nin, size_t nout, size_t nbatch, bool decode, Dtype dtype, const float* scales = nullptr, unsigned shift = 0) {
        if (type == quant::GGML_TYPE_F8_E4M3) {
            // Every row count takes the same row dots, so a row computes the same however it is batched.
            if (nbatch && nout) record_matrix_path(dtype == Dtype::f32 ? MatrixPath::f32 : dtype == Dtype::bf16 ? MatrixPath::bf16 : MatrixPath::f16);
            const float* xs = fp8_input(X, nbatch * nin, dtype);
            const int nt = threads_;
            const size_t chunk = (nout + (size_t)std::max(nt, 1) - 1) / (size_t)std::max(nt, 1);
            const auto rows = [&](int w, size_t o0, size_t o1) {
                fp8_rows(w, data, nin, o0, o1, scales, shift, nbatch, [&](size_t c) { return xs + c * nin; }, [&](size_t c) { return Y + c * nout; });
            };
            held();
            if (nt <= 1 || nout < (size_t)nt * 4) { rows(0, 0, nout); return; }
            run_parallel([&](int w) {
                const size_t o0 = std::min(nout, (size_t)w * chunk), o1 = std::min(nout, o0 + chunk);
                if (o0 < o1) rows(w, o0, o1);
            });
            return;
        }
        const RowDot kind = decode ? decode_dot(type, nin, dtype, false) : RowDot::none;
        if (kind == RowDot::q8) {
            matvec_q8x(type, data, X, Y, nin, nout, nbatch);
            return;
        }
        // Wide K-quant rows use prompt dots to avoid the dequantized working set (docs/src/backends-cpu.md).
        // The choice follows the matrix alone, so a prompt's row computes the same however it is batched.
        if (!decode && quantized_dots(type, nin, dtype) && is_kquant(type) && nin >= kPromptDotsFrom) {
            matmul_q8_prompt(type, data, X, Y, nin, nout, nbatch);
            return;
        }
        if (nbatch && nout) record_matrix_path(dtype == Dtype::bf16 ? MatrixPath::bf16 : MatrixPath::f32);
        const size_t rowbytes = quant::row_bytes(type, nin);
        const bool f32 = type == quant::GGML_TYPE_F32;
        const bool float_type = f32 || type == quant::GGML_TYPE_F16 || type == quant::GGML_TYPE_BF16;
        // A decode row of a type with a float row dot takes it with no dequantized scratch, streaming each resident row once; prefill keeps the fused kernels that reuse weights across batch columns.
        // Float storage splits its rows as the batched float path below does, from DOT_ROWS rows per worker in whole DOT_ROWS chunks.
        if (kind == RowDot::row) {
            const auto dots = [&](size_t o0, size_t o1) {
                for (size_t o = o0; o < o1; ++o)
                    for (size_t c = 0; c < nbatch; ++c)
                        Y[c * nout + o] = row_dot(type, data + o * rowbytes, X + c * nin, nin);
            };
            if (float_type) split_rows(nout, dots, DOT_ROWS, DOT_ROWS);
            else split_rows(nout, dots);
            return;
        }
        if (decode && nbatch > 1) {
            for (size_t c = 0; c < nbatch; ++c) matmul_raw(type, data, X + c * nin, Y + c * nout, nin, nout, 1, true, dtype, scales);
            return;
        }
        const quant::QuantType* qt = f32 ? nullptr : quant::Registry::instance().get(type);
        if (!f32 && !qt->dequantize) throw std::runtime_error("backend: no dequantizer for tensor type");
        const size_t RB = (size_t)DOT_ROWS;
        auto do_rows = [&](int w, size_t o0, size_t o1) {
            float_rows(w, type, qt, data, rowbytes, nin, o0, o1, scales, nbatch, [&](size_t b) { return X + b * nin; }, [&](size_t b) { return Y + b * nout; });
        };
        const int nt = threads_;
        held();
        if (nt <= 1 || nout < (size_t)nt * 4) { do_rows(0, 0, nout); return; }
        const size_t per = (nout + (size_t)nt - 1) / (size_t)nt;
        const size_t chunk = (per + RB - 1) / RB * RB;
        run_parallel([&](int w) {
            const size_t s = (size_t)w * chunk;
            const size_t e = std::min(nout, s + chunk);
            if (s < e) do_rows(w, s, e);
        });
    }

    // Rows o0..o1 of a matrix in float against columns x(b), written at y(b) + o: rows dequantized DOT_ROWS at a time into worker w's buffer, then each column's dots, so every column gets the same sums however many share the call.
    template <class XF, class YF>
    void float_rows(int w, uint32_t type, const quant::QuantType* qt, const uint8_t* data, size_t rowbytes, size_t nin, size_t o0, size_t o1,
                    const float* scales, size_t ncols, const XF& x, const YF& y) {
        const bool f32 = type == quant::GGML_TYPE_F32;
        const size_t RB = (size_t)DOT_ROWS, nblocks = f32 ? 0 : nin / qt->block_size;
        std::vector<float>& buf = rowbuf_[(size_t)w];
        if (!f32 && buf.size() < RB * nin) buf.assign(RB * nin, 0.0f);
        for (size_t o = o0; o < o1; o += RB) {
            const size_t nr = std::min(RB, o1 - o);
            const float* r = f32 ? (const float*)(data + o * rowbytes) : buf.data();
            if (!f32) widen_rows(type, qt, data + o * rowbytes, rowbytes, nin, nblocks, nr, scales, buf.data());
            size_t b = 0;
            // Three activation columns at a time where the row block is full, so weight loads amortise across all three.
            for (; b + 3 <= ncols && nr == RB; b += 3)
                dot_f32_x4x3(r, nin, x(b), x(b + 1), x(b + 2), nin, y(b) + o, y(b + 1) + o, y(b + 2) + o);
            for (; b + 2 <= ncols && nr == RB; b += 2) dot_f32_x4x2(r, nin, x(b), x(b + 1), nin, y(b) + o, y(b + 1) + o);
            for (; b < ncols; b++) {
                size_t k = 0;
                for (; k + 4 <= nr; k += 4) dot_f32_x4(r + k * nin, nin, x(b), nin, y(b) + o + k);
                for (; k < nr; k++) y(b)[o + k] = dot_f32(r + k * nin, x(b), nin);
            }
        }
    }

    // A row's weights widened to f32, MXFP4 and Q5_1 eight values per instruction with the scalar decoder's operations in its order, so every value keeps its bits.
    static void dequantize_row(uint32_t type, const quant::QuantType* qt, const uint8_t* src, float* dst, size_t nblocks) {
        if (type == quant::GGML_TYPE_Q5_1) {
            for (size_t b = 0; b < nblocks; ++b, src += quant::Q5_1_TYPESIZE, dst += quant::Q5_1_BLOCK) {
                const __m256 d = _mm256_set1_ps(f16_to_f32((uint16_t)(src[0] | ((uint16_t)src[1] << 8))));
                const __m256 m = _mm256_set1_ps(f16_to_f32((uint16_t)(src[2] | ((uint16_t)src[3] << 8))));
                const __m256i q = q8::codes_q5_1(src);
                const __m128i q0 = _mm256_castsi256_si128(q), q1 = _mm256_extracti128_si256(q, 1);
                const __m128i parts[4] = {q0, _mm_srli_si128(q0, 8), q1, _mm_srli_si128(q1, 8)};
                // A half scale times a 5-bit code has at most 16 significant bits, so d * q is exact and the decoder's d * q + m gives these bits whether a compiler fuses it or not.
                for (int i = 0; i < 4; ++i)
                    _mm256_storeu_ps(dst + 8 * i, _mm256_add_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(parts[i]))), m));
            }
            return;
        }
        if (type != quant::GGML_TYPE_MXFP4) { qt->dequantize(src, dst, nblocks); return; }
        const __m128i table = _mm_loadu_si128((const __m128i*)quant::MXFP4_VALUES), low = _mm_set1_epi8(15);
        for (size_t b = 0; b < nblocks; ++b, src += quant::MXFP4_TYPESIZE, dst += quant::MXFP4_BLOCK) {
            const __m256 scale = _mm256_set1_ps(quant::mxfp4_scale(src[0]));
            const __m128i q = _mm_loadu_si128((const __m128i*)(src + 1));
            const __m128i lo = _mm_shuffle_epi8(table, _mm_and_si128(q, low)), hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(q, 4), low));
            _mm256_storeu_ps(dst, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))));
            _mm256_storeu_ps(dst + 8, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))));
            _mm256_storeu_ps(dst + 16, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))));
            _mm256_storeu_ps(dst + 24, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))));
        }
    }

    void matmul_group(std::initializer_list<Projection> projections,
                      CSlice X_s, size_t nin, size_t nbatch, RowRuns runs = {}, Dtype dtype = Dtype::f16) override {
        for (const auto& p : projections) {
            if (!p.weight.data.buffer) throw std::runtime_error("backend: projection without storage");
            weight_scales(p.weight);
        }
        bool decode = nbatch > 0;
        each_run(nbatch, runs, [&](size_t, size_t, bool d) { decode = decode && d; });
        bool q8 = decode && !own_inputs(projections);
        for (const auto& p : projections) q8 = q8 && !p.weight.scales.buffer && quantized_dots(p.weight.type, nin, dtype);
        const gpu_plan::Choice group = q8 ? take(gpu_plan::Op::dense_group, kGroupRows, {{kAnyT, kAnyT, kAnyT}, nbatch, nin, 1, projections.size()}) : gpu_plan::Choice{};
        if (group.rule == 0xff) { Backend::matmul_group(projections, X_s, nin, nbatch, runs, dtype); return; }
        // One quantized X for every projection, and one pool dispatch over all their rows.
        xq8_.reset(at(X_s), nbatch, nin);
        for (const auto& p : projections) {
            prepare_x();
            if (p.rows) record_matrix_path(MatrixPath::block_int16);
        }
        struct Part { uint32_t type; const uint8_t* data; float* out; size_t rows, row_bytes, first; };
        std::vector<Part> parts;
        size_t total = 0;
        for (const auto& p : projections) {
            parts.push_back({p.weight.type, (const uint8_t*)bytes_at(p.weight.data), at(p.out), p.rows, quant::row_bytes(p.weight.type, nin), total});
            total += nbatch * p.rows;
        }
        split_rows(total, [&](size_t r0, size_t r1) {
            for (const Part& p : parts) {
                const size_t lo = std::max(r0, p.first), hi = std::min(r1, p.first + nbatch * p.rows);
                for (size_t r = lo; r < hi; ++r) {
                    const size_t c = (r - p.first) / p.rows, o = (r - p.first) - c * p.rows;
                    p.out[c * p.rows + o] = q8::dot(p.type, p.data + o * p.row_bytes, xq8_, c);
                }
            }
        });
        ran(gpu_plan::Op::dense_group, group);
    }

    // The row of an op's table that takes a call, counted as taken, or the family under the generic switch or where no row holds the call.
    template <size_t N>
    gpu_plan::Choice take(gpu_plan::Op op, const gpu_plan::Row (&rows)[N], const gpu_plan::Call& c) {
        const gpu_plan::Choice ch = gpu_plan::plan(rows, generic_ ? 0 : ~0ull, c);
        if (ch.rule != 0xff) ++took_[(size_t)op][ch.rule];
        return ch;
    }
    // Counts a run of the kernel of the row that took a call, where it ran.
    void ran(gpu_plan::Op op, const gpu_plan::Choice& ch) {
        const uint16_t k = row_at(op, ch.rule)->need_kernels[0];
        ++row_launches_[(size_t)op][ch.rule], ++launched_[k - 1];
    }
    bool generic_ = false;   // --kernels generic: no row is live
    size_t took_[(size_t)gpu_plan::Op::kOps][gpu_plan::kRuleRows] = {}, row_launches_[(size_t)gpu_plan::Op::kOps][gpu_plan::kRuleRows] = {}, launched_[kCpuKernels] = {};

    // Rows fused per activation load: the width dot_f32_x4 handles.
    static constexpr int DOT_ROWS = 4;
    // Values a four-row dot's lane chains run before they restart, their partials added to per-lane totals: one chain over a whole row of 20480 loses about five times what segments of 512 do (docs/src/backends-cpu.md).
    static constexpr size_t DOT_SEGMENT = 512;

    // A segment's accumulator added to its eight lane totals at t.
    static void add_lane(float* t, __m256 acc) { _mm256_store_ps(t, _mm256_add_ps(_mm256_load_ps(t), acc)); }
    // The last segment's accumulator added to its lane totals at t in a register and its eight lanes added in order through shuffles, so no accumulator is stored and read back.
    // Then the tail from i in explicit FMAs, so a column rounds alike in every four-row dot whatever the compiler contracts.
    static float total_then_tail(const float* t, __m256 acc, const float* row, const float* x, size_t i, size_t n) {
        acc = _mm256_add_ps(_mm256_load_ps(t), acc);
        const __m128 lo = _mm256_castps256_ps128(acc);
        const __m128 hi = _mm256_extractf128_ps(acc, 1);
        float v = _mm_cvtss_f32(lo);
        v += _mm_cvtss_f32(_mm_shuffle_ps(lo, lo, _MM_SHUFFLE(1, 1, 1, 1)));
        v += _mm_cvtss_f32(_mm_shuffle_ps(lo, lo, _MM_SHUFFLE(2, 2, 2, 2)));
        v += _mm_cvtss_f32(_mm_shuffle_ps(lo, lo, _MM_SHUFFLE(3, 3, 3, 3)));
        v += _mm_cvtss_f32(hi);
        v += _mm_cvtss_f32(_mm_shuffle_ps(hi, hi, _MM_SHUFFLE(1, 1, 1, 1)));
        v += _mm_cvtss_f32(_mm_shuffle_ps(hi, hi, _MM_SHUFFLE(2, 2, 2, 2)));
        v += _mm_cvtss_f32(_mm_shuffle_ps(hi, hi, _MM_SHUFFLE(3, 3, 3, 3)));
        for (size_t j = i; j < n; ++j) v = std::fma(row[j], x[j], v);
        return v;
    }

    // Four rows against three columns reuse seven loads across twelve FMAs, with twelve accumulators and three activation registers.
    static void dot_f32_x4x3(const float* r, size_t stride,
                             const float* xa, const float* xb, const float* xc,
                             size_t n, float* outa, float* outb, float* outc) {
        const float* r0 = r;
        const float* r1 = r + stride;
        const float* r2 = r + 2 * stride;
        const float* r3 = r + 3 * stride;
        alignas(32) float t[12 * 8] = {};
        const size_t whole = n / 8 * 8;
        size_t i = 0;
        __m256 a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3;
        for (;;) {
            a0 = a1 = a2 = a3 = b0 = b1 = b2 = b3 = c0 = c1 = c2 = c3 = _mm256_setzero_ps();
            for (const size_t end = std::min(whole, i + DOT_SEGMENT); i < end; i += 8) {
                const __m256 xv = _mm256_loadu_ps(xa + i);
                const __m256 yv = _mm256_loadu_ps(xb + i);
                const __m256 zv = _mm256_loadu_ps(xc + i);
                __m256 w = _mm256_loadu_ps(r0 + i);
                a0 = _mm256_fmadd_ps(w, xv, a0); b0 = _mm256_fmadd_ps(w, yv, b0); c0 = _mm256_fmadd_ps(w, zv, c0);
                w = _mm256_loadu_ps(r1 + i);
                a1 = _mm256_fmadd_ps(w, xv, a1); b1 = _mm256_fmadd_ps(w, yv, b1); c1 = _mm256_fmadd_ps(w, zv, c1);
                w = _mm256_loadu_ps(r2 + i);
                a2 = _mm256_fmadd_ps(w, xv, a2); b2 = _mm256_fmadd_ps(w, yv, b2); c2 = _mm256_fmadd_ps(w, zv, c2);
                w = _mm256_loadu_ps(r3 + i);
                a3 = _mm256_fmadd_ps(w, xv, a3); b3 = _mm256_fmadd_ps(w, yv, b3); c3 = _mm256_fmadd_ps(w, zv, c3);
            }
            if (i == whole) break;
            add_lane(t + 0, a0); add_lane(t + 8, a1); add_lane(t + 16, a2); add_lane(t + 24, a3); add_lane(t + 32, b0); add_lane(t + 40, b1); add_lane(t + 48, b2); add_lane(t + 56, b3); add_lane(t + 64, c0); add_lane(t + 72, c1); add_lane(t + 80, c2); add_lane(t + 88, c3);
        }
        outa[0] = total_then_tail(t, a0, r0, xa, i, n); outa[1] = total_then_tail(t + 8, a1, r1, xa, i, n);
        outa[2] = total_then_tail(t + 16, a2, r2, xa, i, n); outa[3] = total_then_tail(t + 24, a3, r3, xa, i, n);
        outb[0] = total_then_tail(t + 32, b0, r0, xb, i, n); outb[1] = total_then_tail(t + 40, b1, r1, xb, i, n);
        outb[2] = total_then_tail(t + 48, b2, r2, xb, i, n); outb[3] = total_then_tail(t + 56, b3, r3, xb, i, n);
        outc[0] = total_then_tail(t + 64, c0, r0, xc, i, n); outc[1] = total_then_tail(t + 72, c1, r1, xc, i, n);
        outc[2] = total_then_tail(t + 80, c2, r2, xc, i, n); outc[3] = total_then_tail(t + 88, c3, r3, xc, i, n);
    }

    // Four rows against two columns reuse six loads across eight FMAs, with eight accumulators and two activation registers.
    static void dot_f32_x4x2(const float* r, size_t stride,
                             const float* xa, const float* xb, size_t n,
                             float* outa, float* outb) {
        const float* r0 = r;
        const float* r1 = r + stride;
        const float* r2 = r + 2 * stride;
        const float* r3 = r + 3 * stride;
        alignas(32) float t[8 * 8] = {};
        const size_t whole = n / 8 * 8;
        size_t i = 0;
        __m256 a0, a1, a2, a3, b0, b1, b2, b3;
        for (;;) {
            a0 = a1 = a2 = a3 = b0 = b1 = b2 = b3 = _mm256_setzero_ps();
            for (const size_t end = std::min(whole, i + DOT_SEGMENT); i < end; i += 8) {
                const __m256 xv = _mm256_loadu_ps(xa + i);
                const __m256 yv = _mm256_loadu_ps(xb + i);
                __m256 w = _mm256_loadu_ps(r0 + i);
                a0 = _mm256_fmadd_ps(w, xv, a0); b0 = _mm256_fmadd_ps(w, yv, b0);
                w = _mm256_loadu_ps(r1 + i);
                a1 = _mm256_fmadd_ps(w, xv, a1); b1 = _mm256_fmadd_ps(w, yv, b1);
                w = _mm256_loadu_ps(r2 + i);
                a2 = _mm256_fmadd_ps(w, xv, a2); b2 = _mm256_fmadd_ps(w, yv, b2);
                w = _mm256_loadu_ps(r3 + i);
                a3 = _mm256_fmadd_ps(w, xv, a3); b3 = _mm256_fmadd_ps(w, yv, b3);
            }
            if (i == whole) break;
            add_lane(t + 0, a0); add_lane(t + 8, a1); add_lane(t + 16, a2); add_lane(t + 24, a3); add_lane(t + 32, b0); add_lane(t + 40, b1); add_lane(t + 48, b2); add_lane(t + 56, b3);
        }
        outa[0] = total_then_tail(t, a0, r0, xa, i, n); outa[1] = total_then_tail(t + 8, a1, r1, xa, i, n);
        outa[2] = total_then_tail(t + 16, a2, r2, xa, i, n); outa[3] = total_then_tail(t + 24, a3, r3, xa, i, n);
        outb[0] = total_then_tail(t + 32, b0, r0, xb, i, n); outb[1] = total_then_tail(t + 40, b1, r1, xb, i, n);
        outb[2] = total_then_tail(t + 48, b2, r2, xb, i, n); outb[3] = total_then_tail(t + 56, b3, r3, xb, i, n);
    }

    // Reuse one activation load across four weight rows, reducing loads per four FMAs from eight to five.
    static void dot_f32_x4(const float* r, size_t stride, const float* x,
                           size_t n, float* out) {
        const float* r0 = r;
        const float* r1 = r + stride;
        const float* r2 = r + 2 * stride;
        const float* r3 = r + 3 * stride;
        alignas(32) float t[4 * 8] = {};
        const size_t whole = n / 8 * 8;
        size_t i = 0;
        __m256 s0, s1, s2, s3;
        for (;;) {
            s0 = s1 = s2 = s3 = _mm256_setzero_ps();
            for (const size_t end = std::min(whole, i + DOT_SEGMENT); i < end; i += 8) {
                const __m256 xv = _mm256_loadu_ps(x + i);
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i), xv, s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i), xv, s1);
                s2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + i), xv, s2);
                s3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + i), xv, s3);
            }
            if (i == whole) break;
            add_lane(t + 0, s0); add_lane(t + 8, s1); add_lane(t + 16, s2); add_lane(t + 24, s3);
        }
        out[0] = total_then_tail(t, s0, r0, x, i, n); out[1] = total_then_tail(t + 8, s1, r1, x, i, n);
        out[2] = total_then_tail(t + 16, s2, r2, x, i, n); out[3] = total_then_tail(t + 24, s3, r3, x, i, n);
    }

    // Four independent accumulators hide FMA latency; changing the reduction order changes rounding.
    template<uint32_t Type>
    static float dot_float(const uint8_t* a, const float* b, size_t n) {
        const auto load = [&](size_t i) {
            if constexpr (Type == quant::GGML_TYPE_F32) return _mm256_loadu_ps((const float*)a + i);
            else if constexpr (Type == quant::GGML_TYPE_IQ4_NL || Type == quant::GGML_TYPE_IQ4_XS) {
                constexpr bool xs = Type == quant::GGML_TYPE_IQ4_XS;
                constexpr size_t block = xs ? quant::IQ4_XS_BLOCK : quant::IQ4_NL_BLOCK;
                constexpr size_t bytes = xs ? quant::IQ4_XS_TYPESIZE : quant::IQ4_NL_TYPESIZE;
                const uint8_t* w = a + (i / block) * bytes;
                const size_t offset = xs ? 8 + 16 * ((i % block) / 32) : 2;
                float d = f16_to_f32(uint16_t(w[0] | (uint16_t(w[1]) << 8)));
                if constexpr (xs) d *= float(quant::iq4_xs_scale(w, (i % block) / 32));
                const __m128i table = _mm_loadu_si128((const __m128i*)quant::IQ4_NL_VALUES);
                __m128i codes = _mm_loadl_epi64((const __m128i*)(w + offset + (i & 15)));
                if (i & 16) codes = _mm_srli_epi16(codes, 4);
                codes = _mm_shuffle_epi8(table, _mm_and_si128(codes, _mm_set1_epi8(15)));
                const __m256 scale = _mm256_set1_ps(d);
                return _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes)));
            } else {
                const __m128i h = _mm_loadu_si128((const __m128i*)(a + 2 * i));
                if constexpr (Type == quant::GGML_TYPE_BF16) return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
                else return _mm256_cvtph_ps(h);
            }
        };
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        size_t i = 0;
        for (; i + 32 <= n; i += 32) {
            s0 = _mm256_fmadd_ps(load(i +  0), _mm256_loadu_ps(b + i +  0), s0);
            s1 = _mm256_fmadd_ps(load(i +  8), _mm256_loadu_ps(b + i +  8), s1);
            s2 = _mm256_fmadd_ps(load(i + 16), _mm256_loadu_ps(b + i + 16), s2);
            s3 = _mm256_fmadd_ps(load(i + 24), _mm256_loadu_ps(b + i + 24), s3);
        }
        __m256 acc = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        for (; i + 8 <= n; i += 8)
            acc = _mm256_fmadd_ps(load(i), _mm256_loadu_ps(b + i), acc);
        float out = hsum256(acc);
        // IQ4 rows are whole blocks of 32 values (quant/types.hpp), so the eight-wide loop ends at n and only the float types have a tail.
        if constexpr (Type != quant::GGML_TYPE_IQ4_NL && Type != quant::GGML_TYPE_IQ4_XS) for (; i < n; i++) {
            float value;
            if constexpr (Type == quant::GGML_TYPE_F32) value = ((const float*)a)[i];
            else {
                uint16_t bits;
                std::memcpy(&bits, a + 2 * i, sizeof bits);
                if constexpr (Type == quant::GGML_TYPE_BF16) value = bf16_to_f32(bits);
                else value = f16_to_f32(bits);
            }
            out = std::fma(value, b[i], out);
        }
        return out;
    }

    static float dot_f32(const float* a, const float* b, size_t n) {
        return dot_float<quant::GGML_TYPE_F32>((const uint8_t*)a, b, n);
    }

    // CPU-only: a host callback across host threads has no device analogue, so this is not on the Backend interface.
    // The batched ops above are how the model gets parallelism; this stays public for the backend's own tests.
    void parallel_for(int n, const std::function<void(int)>& fn) {
        if (n <= 0) return;
        const int nt = std::min(threads_, n);
        held();
        if (nt <= 1) { for (int i = 0; i < n; i++) fn(i); return; }
        const int chunk = (n + nt - 1) / nt;
        run_parallel([&](int w) {
            const int start = w * chunk;
            const int end = std::min(n, start + chunk);
            for (int i = start; i < end; i++) fn(i);
        });
    }

    KVLayout kv_layout() const override { return {KV_BLOCK_TOKENS}; }

    std::unique_ptr<BlockKVStorage> kv_alloc(size_t layers, size_t n_head_kv, size_t head_dim,
                                        size_t max_tokens, KVType k_type = KVType::f32,
                                        KVType v_type = KVType::f32,
                                        const std::vector<size_t>& auxiliary_widths = {}, const std::vector<AuxiliaryPool>& auxiliary_pools = {},
                                        const std::vector<KVShape>& layer_shapes = {}) override {
        const std::vector<KVShape> shapes = BlockKVStorage::shapes("backend", layers, n_head_kv, head_dim, layer_shapes);
        if (shapes.empty() || std::any_of(shapes.begin(), shapes.end(), [](const KVShape& s) { return s.heads && !s.dim; }))
            throw std::runtime_error("backend: invalid KV storage shape");
        return std::make_unique<CpuKVStorage>(*this, shapes, max_tokens, k_type, v_type, auxiliary_widths, auxiliary_pools);
    }

    // A row of floats into a cache side of either type; f16 rounds to nearest, eight at a time through F16C.
    void kv_store(uint8_t* dst, KVType type, const float* src, size_t n) const {
        if (type == KVType::f32) { std::copy_n(src, n, (float*)dst); return; }
        uint16_t* d = (uint16_t*)dst;
        size_t i = 0;
        for (; i + 8 <= n; i += 8)
            _mm_storeu_si128((__m128i*)(d + i), _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
        for (; i < n; ++i) d[i] = f32_to_f16(src[i]);
    }
    // Replaces w[t - begin] by exp(w[t - begin] - top) over [begin, end) and returns their sum, each KV_BLOCK_TOKENS block of absolute positions summed from zero first (docs/PRECISION.md, Attention value sums).
    static float block_exp_sum(float* w, size_t begin, size_t end, float top) {
        float sum = 0.0f;
        for (size_t t0 = begin - begin % KV_BLOCK_TOKENS; t0 < end; t0 += KV_BLOCK_TOKENS) {
            float part = 0.0f;
            for (size_t t = std::max(t0, begin); t < std::min(t0 + KV_BLOCK_TOKENS, end); ++t) part += w[t - begin] = std::exp(w[t - begin] - top);
            sum += part;
        }
        return sum;
    }
    // dot(q, k) over an f16 key row.
    float dot_f32_f16(const float* q, const uint16_t* k, size_t n) const {
        float sum = 0.0f;
        size_t i = 0;
        __m256 acc = _mm256_setzero_ps();
        for (; i + 8 <= n; i += 8)
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(q + i),
                                  _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(k + i))), acc);
        float lanes[8];
        _mm256_storeu_ps(lanes, acc);
        for (float x : lanes) sum += x;
        for (; i < n; ++i) sum = std::fma(q[i], f16_to_f32(k[i]), sum);
        return sum;
    }

    void kv_write(size_t layer, const KVView* views, size_t n_views,
                  CSlice k_s, CSlice v_s, CSlice auxiliary = {}) override {
        if (n_views && !views) throw std::runtime_error("backend: KV write without views");
        size_t rows = 0;
        size_t heads = 0, dim = 0, aux_width = 0;
        for (size_t vi = 0; vi < n_views; ++vi) {
            CpuKVStorage& s = storage_of(views[vi]);
            s.validate_write_view(views[vi], layer);
            if (!vi) { heads = s.heads(layer); dim = s.dim(layer); aux_width = s.auxiliary_width(layer); }
            else if (!s.holds(layer, heads, dim) || s.auxiliary_width(layer) != aux_width)
                throw std::runtime_error("backend: KV views of different shapes");
            rows = size_add(rows, views[vi].nq);
        }
        if (n_views) {
            CpuKVStorage& first = storage_of(views[0]);
            const size_t kv_floats = size_mul(size_mul(rows, heads), dim);
            if (!k_s.buffer || !v_s.buffer) throw std::runtime_error("backend: operand without storage");
            span(*k_s.buffer, size_mul(k_s.offset, sizeof(float)), size_mul(kv_floats, sizeof(float)));
            span(*v_s.buffer, size_mul(v_s.offset, sizeof(float)), size_mul(kv_floats, sizeof(float)));
            first.validate_auxiliary(layer, auxiliary, rows);
            (void)at(k_s);
            (void)at(v_s);
            if (aux_width) (void)at(auxiliary);
            for (size_t vi = 0; vi < n_views; ++vi)
                storage_of(views[vi]).check_view(views[vi], layer, true);
            size_t row0 = 0;
            for (size_t vi = 0; vi < n_views; ++vi) {
                CpuKVStorage& s = storage_of(views[vi]);
                if (aux_width) {
                    const CSlice part{auxiliary.buffer, size_add(auxiliary.offset, size_mul(row0, aux_width))};
                    s.write_aux(layer, &views[vi], 1, part);
                }
                row0 += views[vi].nq;
            }
        } else if (auxiliary.buffer) {
            throw std::runtime_error("backend: auxiliary KV input supplied without views");
        }
        const float* k = at(k_s);
        const float* v = at(v_s);
        size_t row0 = 0;
        for (size_t vi = 0; vi < n_views; ++vi) {
            const KVView& view = views[vi];
            CpuKVStorage& s = storage_of(view);
            const size_t bt = KV_BLOCK_TOKENS;
            const size_t pos = view.length, batch = view.nq;
            for (size_t b = 0; b < batch; ++b) {
                const size_t t = pos + b;
                const int32_t id = view.blocks[t / bt];
                for (size_t h = 0; h < heads; ++h) {
                    const size_t in = ((row0 + b) * heads + h) * dim;
                    const size_t out = (h * bt + t % bt) * dim;
                    kv_store(s.kraw(layer, id) + out * kv_elem_bytes(s.k_type()), s.k_type(), k + in, dim);
                    kv_store(s.vraw(layer, id) + out * kv_elem_bytes(s.v_type()), s.v_type(), v + in, dim);
                }
            }
            row0 += batch;
        }
    }

    // The terms of call row `row`, head h added to its scaled scores over [begin, end), the last at distance 0, and max_score taken again over them; the sink's exp(sink - max_score) for the denominator, or 0.
    float add_terms(const AttentionTerms& terms, float* scores, size_t row, size_t h, size_t heads, size_t begin, size_t end, float& max_score) {
        if (terms.rank) {
            const float* rh = at(terms.rel) + (row * heads + h) * terms.rank;
            const float* table = at(terms.table);
            const size_t close_n = std::min(terms.extent, end - begin);
            thread_local std::vector<float> bias;
            bias.assign(close_n, 0.0f);
            for (size_t i = 0; i < terms.rank; ++i)
                for (size_t d = 0; d < close_n; ++d) bias[d] = std::fma(rh[i], table[i * terms.extent + d], bias[d]);
            for (size_t d = 0; d < close_n; ++d) scores[end - 1 - d] += bias[d];
            max_score = -std::numeric_limits<float>::infinity();
            for (size_t t = begin; t < end; ++t) max_score = std::max(max_score, scores[t]);
        }
        if (!terms.sink.buffer) return 0.0f;
        const float sink = at(terms.sink)[row * heads + h];
        max_score = std::max(max_score, sink);
        return std::exp(sink - max_score);
    }

    void check_terms(const AttentionTerms& terms, const KVView* views, size_t n_views, size_t heads) {
        const size_t rows = attention_terms_rows(terms, views, n_views);
        if (terms.rank) {
            validate_float_slice(terms.rel, size_mul(rows, size_mul(heads, terms.rank)));
            validate_float_slice(terms.table, size_mul(terms.rank, terms.extent));
        }
        if (terms.sink.buffer) validate_float_slice(terms.sink, size_mul(rows, heads));
    }

    // Blocks are walked in table order and every reduction keeps token order: one global softmax over the scores and per-lane value accumulation across block edges, so the arithmetic is that of a contiguous history.
    // Views are independent, so batching preserves each sequence's arithmetic; terms, where given, add their bias to the scores and their sink to the denominator before the sums.
    void attention(CSlice Q_s, size_t layer, const KVView* views, size_t n_views,
                   Slice out_s, int n_head, int n_head_kv, int head_dim, const AttentionTerms* terms = nullptr) override {
        if (n_views && !views) throw std::runtime_error("backend: attention without views");
        if (terms) check_terms(*terms, views, n_views, (size_t)n_head);
        const float* Q_all = at(Q_s);
        float* out_all = at(out_s);
        if (n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0 || head_dim <= 0)
            throw std::runtime_error("backend: invalid attention dimensions");
        const size_t q_stride = (size_t)n_head * head_dim;
        const size_t hd = (size_t)head_dim;
        const int ratio = n_head / n_head_kv;
        const float scale = 1.0f / std::sqrt((float)head_dim);
        size_t row0 = 0;
        for (size_t vi = 0; vi < n_views; ++vi) {
            const KVView& view = views[vi];
            if (!view.nq || view.nq > (size_t)std::numeric_limits<int>::max())
                throw std::runtime_error("backend: invalid attention dimensions");
            const int nbatch = (int)view.nq;
            const float* Q = Q_all + row0 * q_stride;
            float* out = out_all + row0 * q_stride;
            CpuKVStorage& s = storage_of(view);
            if (!s.holds(layer, (size_t)n_head_kv, (size_t)head_dim))
                throw std::runtime_error("backend: attention outside the KV view");
            s.check_view(view, layer, false);
            const size_t bt = KV_BLOCK_TOKENS;
            const size_t sequence = view.length + view.nq;
            attention_scores_.resize((size_t)n_head * sequence);
            parallel_for(n_head, [&](int h) {
                const size_t kvh = (size_t)(h / ratio);
                float* scores = attention_scores_.data() + (size_t)h * sequence;
                for (int b = 0; b < nbatch; ++b) {
                    const size_t own = view.length + (size_t)b + 1, end = view.causal ? own : sequence;
                    const size_t anchor = view.tail_window && !view.causal ? sequence : own, begin = std::max(view.first, view.window && anchor > view.window ? anchor - view.window : 0);
                    const float* q = Q + (size_t)b * q_stride + (size_t)h * hd;
                    float max_score = -std::numeric_limits<float>::infinity();
                    for (size_t t0 = begin - begin % bt; t0 < end; t0 += bt) {
                        const size_t n = std::min(bt, end - t0);
                        if (s.k_type() == KVType::f16) {
                            const uint16_t* kb = s.kh(layer, view.blocks[t0 / bt]) + kvh * bt * hd;
                            for (size_t j = t0 < begin ? begin - t0 : 0; j < n; ++j) {
                                scores[t0 + j] = dot_f32_f16(q, kb + j * hd, hd) * scale;
                                max_score = std::max(max_score, scores[t0 + j]);
                            }
                            continue;
                        }
                        const float* kb = s.k(layer, view.blocks[t0 / bt]) + kvh * bt * hd;
                        for (size_t j = t0 < begin ? begin - t0 : 0; j < n; ++j) {
                            scores[t0 + j] = dot_f32(q, kb + j * hd, hd) * scale;
                            max_score = std::max(max_score, scores[t0 + j]);
                        }
                    }
                    float sink = 0.0f;
                    if (terms) sink = add_terms(*terms, scores, row0 + (size_t)b, (size_t)h, (size_t)n_head, begin, end, max_score);
                    // Each sum below adds a cache block's terms from zero, then that partial to the total, so a small term meets at most its block's sum (docs/PRECISION.md, Attention value sums).
                    const float sum = block_exp_sum(scores + begin, begin, end, max_score) + sink;
                    float* dst = out + (size_t)b * q_stride + (size_t)h * hd;
                    // Normalize once; each lane then keeps sequence order while its partial sum stays in a register across KV rows.
                    for (size_t t = begin; t < end; ++t) scores[t] /= sum;
                    const auto vblock = [&](size_t t0) {
                        return s.v(layer, view.blocks[t0 / bt]) + kvh * bt * hd;
                    };
                    if (s.v_type() == KVType::f16) {
                        // Eight halves widened per load through F16C.
                        const auto vblock16 = [&](size_t t0) {
                            return s.vh(layer, view.blocks[t0 / bt]) + kvh * bt * hd;
                        };
                        size_t d = 0;
                        for (; d + 8 <= hd; d += 8) {
                            __m256 acc = _mm256_setzero_ps();
                            for (size_t t0 = begin - begin % bt; t0 < end; t0 += bt) {
                                const uint16_t* vb = vblock16(t0) + d;
                                const size_t n = std::min(bt, end - t0);
                                __m256 part = _mm256_setzero_ps();
                                for (size_t j = t0 < begin ? begin - t0 : 0; j < n; ++j)
                                    part = _mm256_add_ps(part, _mm256_mul_ps(_mm256_set1_ps(scores[t0 + j]),
                                                                             _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(vb + j * hd)))));
                                acc = _mm256_add_ps(acc, part);
                            }
                            _mm256_storeu_ps(dst + d, acc);
                        }
                        for (; d < hd; ++d) {
                            float acc = 0.0f;
                            for (size_t t0 = begin - begin % bt; t0 < end; t0 += bt) {
                                const uint16_t* vb = vblock16(t0) + d;
                                const size_t n = std::min(bt, end - t0);
                                float part = 0.0f;
                                for (size_t j = t0 < begin ? begin - t0 : 0; j < n; ++j) part = std::fma(scores[t0 + j], f16_to_f32(vb[j * hd]), part);
                                acc += part;
                            }
                            dst[d] = acc;
                        }
                        continue;
                    }
                    size_t d = 0;
                    for (; d + 32 <= hd; d += 32) {
                        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                        for (size_t t0 = begin - begin % bt; t0 < end; t0 += bt) {
                            const float* vb = vblock(t0) + d;
                            const size_t n = std::min(bt, end - t0);
                            __m256 p0 = _mm256_setzero_ps(), p1 = _mm256_setzero_ps();
                            __m256 p2 = _mm256_setzero_ps(), p3 = _mm256_setzero_ps();
                            for (size_t j = t0 < begin ? begin - t0 : 0; j < n; ++j) {
                                const float* v = vb + j * hd;
                                const __m256 sw = _mm256_set1_ps(scores[t0 + j]);
                                p0 = _mm256_add_ps(p0, _mm256_mul_ps(sw, _mm256_loadu_ps(v)));
                                p1 = _mm256_add_ps(p1, _mm256_mul_ps(sw, _mm256_loadu_ps(v + 8)));
                                p2 = _mm256_add_ps(p2, _mm256_mul_ps(sw, _mm256_loadu_ps(v + 16)));
                                p3 = _mm256_add_ps(p3, _mm256_mul_ps(sw, _mm256_loadu_ps(v + 24)));
                            }
                            a0 = _mm256_add_ps(a0, p0); a1 = _mm256_add_ps(a1, p1);
                            a2 = _mm256_add_ps(a2, p2); a3 = _mm256_add_ps(a3, p3);
                        }
                        _mm256_storeu_ps(dst + d, a0); _mm256_storeu_ps(dst + d + 8, a1);
                        _mm256_storeu_ps(dst + d + 16, a2); _mm256_storeu_ps(dst + d + 24, a3);
                    }
                    for (; d + 8 <= hd; d += 8) {
                        __m256 acc = _mm256_setzero_ps();
                        for (size_t t0 = begin - begin % bt; t0 < end; t0 += bt) {
                            const float* vb = vblock(t0) + d;
                            const size_t n = std::min(bt, end - t0);
                            __m256 part = _mm256_setzero_ps();
                            for (size_t j = t0 < begin ? begin - t0 : 0; j < n; ++j)
                                part = _mm256_add_ps(part, _mm256_mul_ps(_mm256_set1_ps(scores[t0 + j]),
                                                                         _mm256_loadu_ps(vb + j * hd)));
                            acc = _mm256_add_ps(acc, part);
                        }
                        _mm256_storeu_ps(dst + d, acc);
                    }
                    for (; d < hd; ++d) {
                        float acc = 0.0f;
                        for (size_t t0 = begin - begin % bt; t0 < end; t0 += bt) {
                            const float* vb = vblock(t0) + d;
                            const size_t n = std::min(bt, end - t0);
                            float part = 0.0f;
                            for (size_t j = t0 < begin ? begin - t0 : 0; j < n; ++j) part = std::fma(scores[t0 + j], vb[j * hd], part);
                            acc += part;
                        }
                        dst[d] = acc;
                    }
                }
            });
            row0 += view.nq;
        }
    }

    // Attend over the selected original KV rows, retaining the usual GQA mapping and cache storage types.
    void sparse_attention(CSlice Q_s, size_t layer, const KVView* views, size_t n_views,
                          CSlice ids_s, size_t id_stride, Slice out_s,
                          int n_head, int n_head_kv, int head_dim, size_t groups, size_t block_size, size_t /*dense*/ = 0) override {
        if (!n_views) return;
        if (!views) throw std::runtime_error("backend: sparse attention without views");
        if (!id_stride || n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv || head_dim <= 0 || !groups || (size_t)n_head_kv % groups || !block_size)
            throw std::runtime_error("backend: invalid sparse attention dimensions");
        const size_t hd = (size_t)head_dim;
        const size_t q_stride = size_mul((size_t)n_head, hd);
        const int ratio = n_head / n_head_kv;
        struct ViewPlan {
            CpuKVStorage* storage = nullptr;
            const KVView* view = nullptr;
            size_t row0 = 0;
        };
        std::vector<ViewPlan> plans;
        plans.reserve(n_views);
        size_t rows = 0;
        for (size_t vi = 0; vi < n_views; ++vi) {
            const KVView& view = views[vi];
            if (!view.nq) throw std::runtime_error("backend: invalid sparse attention dimensions");
            CpuKVStorage& storage = storage_of(view);
            if (!storage.holds(layer, (size_t)n_head_kv, hd))
                throw std::runtime_error("backend: sparse attention outside the KV view");
            storage.check_view(view, layer, false);
            plans.push_back({&storage, &view, rows});
            rows = size_add(rows, view.nq);
        }

        const size_t q_count = size_mul(rows, q_stride);
        const size_t row_ids = size_mul(groups, id_stride), slots = size_mul(id_stride, block_size), heads_a_group = (size_t)n_head_kv / groups;
        const size_t ids_count = size_mul(rows, row_ids);
        const size_t output_count = q_count;
        validate_float_slice(Q_s, q_count);
        validate_float_slice(ids_s, ids_count);
        validate_float_slice(CSlice(out_s), output_count);
        if (overlaps(CSlice(out_s), output_count, Q_s, q_count) ||
            overlaps(CSlice(out_s), output_count, ids_s, ids_count))
            throw std::runtime_error("backend: sparse attention output overlaps an input");
        for (const ViewPlan& plan : plans) {
            if (out_s.buffer == plan.storage->k_buffer(layer).get() ||
                out_s.buffer == plan.storage->v_buffer(layer).get() ||
                out_s.buffer == plan.storage->auxiliary_buffer(layer).get())
                throw std::runtime_error("backend: sparse attention output overlaps KV storage");
        }

        const float* query = at(Q_s);
        const float* ids = at(ids_s);
        float* output = at(out_s);
        attention_scores_.resize(size_mul((size_t)n_head, slots));
        const float scale = 1.0f / std::sqrt((float)hd);
        for (const ViewPlan& plan : plans) {
            const KVView& view = *plan.view;
            CpuKVStorage& storage = *plan.storage;
            const size_t bt = storage.block_tokens();
            parallel_for(n_head, [&](int h) {
                const size_t head = (size_t)h;
                const size_t kv_head = head / (size_t)ratio;
                float* scores = attention_scores_.data() + head * slots;
                for (size_t b = 0; b < view.nq; ++b) {
                    const size_t row = plan.row0 + b;
                    const size_t causal_end = size_add(view.length, b + 1);
                    const float* q = query + row * q_stride + head * hd;
                    const float* row_id = ids + row * row_ids + kv_head / heads_a_group * id_stride;
                    // Slot j = e * block_size + o is position o of the block id e names, or none at the causal end.
                    const auto id_at = [&](size_t e) {
                        uint32_t token_id;
                        std::memcpy(&token_id, row_id + e, sizeof(token_id));
                        return token_id;
                    };
                    float maximum = -std::numeric_limits<float>::infinity();
                    for (size_t e = 0, j = 0; e < id_stride; ++e)
                    for (size_t o = 0, first = id_at(e) == UINT32_MAX ? causal_end : (size_t)id_at(e) * block_size; o < block_size; ++o, ++j) {
                        const size_t token = first + o;
                        if (token >= causal_end || token < view.first) {
                            scores[j] = -std::numeric_limits<float>::infinity();
                            continue;
                        }
                        const int32_t block = view.blocks[token / bt];
                        const size_t in_block = token % bt;
                        float score;
                        if (storage.k_type() == KVType::f16) {
                            const uint16_t* k = storage.kh(layer, block) +
                                (kv_head * bt + in_block) * hd;
                            score = dot_f32_f16(q, k, hd) * scale;
                        } else {
                            const float* k = storage.k(layer, block) +
                                (kv_head * bt + in_block) * hd;
                            score = dot_f32(q, k, hd) * scale;
                        }
                        scores[j] = score;
                        maximum = std::max(maximum, score);
                    }

                    float denominator = 0.0f;
                    float* dst = output + row * q_stride + head * hd;
                    std::fill_n(dst, hd, 0.0f);
                    if (maximum == -std::numeric_limits<float>::infinity()) continue;
                    for (size_t e = 0, j = 0; e < id_stride; ++e)
                    for (size_t o = 0, first = id_at(e) == UINT32_MAX ? causal_end : (size_t)id_at(e) * block_size; o < block_size; ++o, ++j) {
                        const size_t token = first + o;
                        if (token >= causal_end || token < view.first) continue;
                        const float weight = std::exp(scores[j] - maximum);
                        denominator += weight;
                        const int32_t block = view.blocks[token / bt];
                        const size_t in_block = token % bt;
                        if (storage.v_type() == KVType::f16) {
                            const uint16_t* v = storage.vh(layer, block) +
                                (kv_head * bt + in_block) * hd;
                            for (size_t d = 0; d < hd; ++d)
                                dst[d] = std::fma(weight, f16_to_f32(v[d]), dst[d]);
                        } else {
                            const float* v = storage.v(layer, block) +
                                (kv_head * bt + in_block) * hd;
                            for (size_t d = 0; d < hd; ++d)
                                dst[d] = std::fma(weight, v[d], dst[d]);
                        }
                    }
                    for (size_t d = 0; d < hd; ++d) dst[d] /= denominator;
                }
            });
        }
    }

    // Select whole compressed groups by the positive indexer score, then keep the visible partial tail in causal order.
    // The complete groups `view`'s rows complete, pooled into their rows of the auxiliary blocks (BlockKVStorage::auxiliary_pool), each turning at the positions `pos` gives where given (GroupPositions).
    void pool_view(CpuKVStorage& storage, size_t layer, const KVView& view, const IndexArgs& args, const float* gamma, const float* cosine, const float* sine,
                   const uint32_t* pos = nullptr, RopeStreams streams = {}) {
        const size_t half = args.rope_dim / 2;
        const size_t c = args.compression, from = pooled_groups(view.length, view, c), groups = pooled_groups(size_add(view.length, view.nq), view, c);
        for (size_t group = from; group < groups; ++group) {
            const size_t first_token = view.first + size_mul(group, c);
            float* pooled = storage.pooled_row(layer, view, pooled_slot(group, view, c));
            std::fill(pooled, pooled + args.dim, 0.0f);
            for (size_t token = first_token; token < first_token + args.compression; ++token) {
                const float* raw = storage.auxiliary_row(layer, view, token);
                for (size_t d = 0; d < args.dim; ++d) pooled[d] += raw[d];
            }
            const float inv_group = 1.0f / (float)args.compression;
            for (size_t d = 0; d < args.dim; ++d) pooled[d] *= inv_group;
            float squares = 0.0f;
            for (size_t d = 0; d < args.dim; ++d)
                squares = std::fma(pooled[d], pooled[d], squares);
            const float inv_norm = 1.0f / std::sqrt(squares / (float)args.dim + args.eps);
            for (size_t d = 0; d < args.dim; ++d) pooled[d] = (pooled[d] * inv_norm) * gamma[d];

            const uint32_t* gp = pos ? pos + (group - from) * streams.count : nullptr;
            for (size_t i = 0; i < half; ++i) {
                const size_t row = gp ? gp[streams.count > 1 ? streams.of[i] : 0] : first_token;
                const float c = cosine[row * half + i], s = sine[row * half + i];
                const float a = pooled[i], b = pooled[i + half];
                pooled[i] = a * c - b * s;
                pooled[i + half] = b * c + a * s;
            }
        }
    }

    // Each view's offset into a call's group positions: the groups its rows complete, of the views before it.
    static std::vector<size_t> group_offsets(const KVView* views, size_t n_views, size_t compression, const GroupPositions& at) {
        std::vector<size_t> offsets(n_views, 0);
        if (!at.pos) return offsets;
        if (!at.streams.count || (at.streams.count > 1 && !at.streams.of)) throw std::runtime_error("backend: invalid group position streams");
        for (size_t vi = 1; vi < n_views; ++vi)
            offsets[vi] = offsets[vi - 1] + (pooled_groups(views[vi - 1].length + views[vi - 1].nq, views[vi - 1], compression) -
                                            pooled_groups(views[vi - 1].length, views[vi - 1], compression)) * at.streams.count;
        return offsets;
    }

    void pool_kv(size_t layer, const KVView* views, size_t n_views, const IndexArgs& args, CSlice key_norm_s, CSlice cos_s, CSlice sin_s,
                 const GroupPositions& positions = {}) override {
        if (!n_views) return;
        if (!views) throw std::runtime_error("backend: index pooling without views");
        if (!args.dim || !args.rope_dim || args.rope_dim > args.dim || (args.rope_dim & 1) || !args.compression || !std::isfinite(args.eps) || args.eps <= 0.0f)
            throw std::runtime_error("backend: invalid index pooling dimensions");
        size_t max_position = 0;
        for (size_t vi = 0; vi < n_views; ++vi) {
            CpuKVStorage& storage = storage_of(views[vi]);
            storage.check_view(views[vi], layer, false);
            if (storage.auxiliary_width(layer) != args.dim || storage.auxiliary_pool(layer) != args.compression)
                throw std::runtime_error("backend: index pooling differs from the rows and groups its auxiliary blocks keep");
            max_position = std::max(max_position, size_add(views[vi].length, views[vi].nq));
        }
        validate_float_slice(key_norm_s, args.dim);
        validate_float_slice(cos_s, size_mul(max_position, args.rope_dim / 2));
        validate_float_slice(sin_s, size_mul(max_position, args.rope_dim / 2));
        const std::vector<size_t> offsets = group_offsets(views, n_views, args.compression, positions);
        for (size_t vi = 0; vi < n_views; ++vi)
            pool_view(storage_of(views[vi]), layer, views[vi], args, at(key_norm_s), at(cos_s), at(sin_s),
                      positions.pos ? positions.pos + offsets[vi] : nullptr, positions.streams);
    }

    void select_kv(CSlice Q_s, size_t layer, const KVView* views, size_t n_views, Slice ids_s,
                   const IndexArgs& args, CSlice key_norm_s, CSlice cos_s, CSlice sin_s, const GroupPositions& positions = {}) override {
        if (!n_views) return;
        if (!views) throw std::runtime_error("backend: index selection without views");
        if (!args.heads || !args.dim || !args.rope_dim || args.rope_dim > args.dim || (args.rope_dim & 1) ||
            !args.compression || !args.budget || args.budget % args.compression ||
            !std::isfinite(args.eps) || args.eps <= 0.0f)
            throw std::runtime_error("backend: invalid index selection dimensions");

        const size_t row_width = size_mul(args.heads, args.dim);
        const size_t output_width = size_add(args.budget, args.compression - 1);
        const size_t half = args.rope_dim / 2;
        struct ViewPlan {
            CpuKVStorage* storage = nullptr;
            const KVView* view = nullptr;
            size_t first_row = 0, visible = 0, groups = 0;
        };
        std::vector<ViewPlan> plans;
        plans.reserve(n_views);
        size_t rows = 0, max_position = 0, max_groups = 0;
        for (size_t vi = 0; vi < n_views; ++vi) {
            const KVView& view = views[vi];
            ViewPlan plan;
            plan.storage = &storage_of(view);
            plan.view = &view;
            plan.first_row = rows;
            plan.visible = size_add(view.length, view.nq);
            if (plan.visible > UINT32_MAX)
                throw std::runtime_error("backend: index token position exceeds 32 bits");
            plan.groups = pooled_groups(plan.visible, view, args.compression);
            plan.storage->check_view(view, layer, false);
            if (plan.storage->heads(layer) == 0 || plan.storage->dim(layer) == 0 ||
                plan.storage->auxiliary_width(layer) != args.dim)
                throw std::runtime_error("backend: index selection auxiliary width differs from its key dimension");
            if (plan.storage->auxiliary_pool(layer) != args.compression)
                throw std::runtime_error("backend: index selection compression differs from the groups its auxiliary blocks pool");
            if (plan.visible) {
                const auto& auxiliary = plan.storage->auxiliary_buffer(layer);
                if (!auxiliary) throw std::runtime_error("backend: index selection without auxiliary key storage");
                span(*auxiliary, 0, auxiliary->size());
            }
            rows = size_add(rows, view.nq);
            max_position = std::max(max_position, plan.visible);
            max_groups = std::max(max_groups, plan.groups);
            plans.push_back(std::move(plan));
        }
        if (!rows) return;

        const size_t q_count = size_mul(rows, row_width);
        const size_t output_count = size_mul(rows, output_width);
        const size_t table_count = size_mul(max_position, half);
        if (!ids_s.buffer) throw std::runtime_error("backend: operand without storage");
        validate_float_slice(Q_s, q_count);
        validate_float_slice(key_norm_s, args.dim);
        validate_float_slice(cos_s, table_count);
        validate_float_slice(sin_s, table_count);
        span(*ids_s.buffer, size_mul(ids_s.offset, sizeof(float)), size_mul(output_count, sizeof(uint32_t)));
        if (overlaps(ids_s, output_count, Q_s, q_count) ||
            overlaps(ids_s, output_count, key_norm_s, args.dim) ||
            overlaps(ids_s, output_count, cos_s, table_count) ||
            overlaps(ids_s, output_count, sin_s, table_count))
            throw std::runtime_error("backend: index selection output overlaps an input");
        for (const ViewPlan& plan : plans) {
            if (!plan.visible) continue;
            if (ids_s.buffer == plan.storage->k_buffer(layer).get() ||
                ids_s.buffer == plan.storage->v_buffer(layer).get())
                throw std::runtime_error("backend: index selection output overlaps KV storage");
            const Buffer* auxiliary = plan.storage->auxiliary_buffer(layer).get();
            const size_t auxiliary_count = auxiliary->size() / sizeof(float);
            if (overlaps(ids_s, output_count, CSlice{auxiliary, 0}, auxiliary_count))
                throw std::runtime_error("backend: index selection output overlaps auxiliary keys");
        }

        const float* query = at(Q_s);
        const float* gamma = at(key_norm_s);
        const float* cosine = at(cos_s);
        const float* sine = at(sin_s);
        float* output = at(ids_s);
        struct RankedGroup { float score; size_t group; };
        std::vector<RankedGroup> ranked(max_groups);
        std::vector<size_t> selected(max_groups);
        const size_t group_budget = args.budget / args.compression;
        const float scale = 1.0f / std::sqrt((float)args.dim);
        for (size_t i = 0; i < output_count; ++i) {
            const uint32_t invalid = UINT32_MAX;
            std::memcpy(output + i, &invalid, sizeof(invalid));
        }

        const std::vector<size_t> offsets = group_offsets(views, n_views, args.compression, positions);
        for (ViewPlan& plan : plans) {
            const KVView& view = *plan.view;
            const auto pooled_row = [&](size_t group) { return plan.storage->pooled_row(layer, view, pooled_slot(group, view, args.compression)); };
            pool_view(*plan.storage, layer, view, args, gamma, cosine, sine, positions.pos ? positions.pos + offsets[size_t(&plan - plans.data())] : nullptr,
                      positions.streams);

            for (size_t query_row = 0; query_row < view.nq; ++query_row) {
                const size_t visible = view.length + query_row + 1;
                const size_t groups = pooled_groups(visible, view, args.compression);
                const size_t tail_start = view.first + groups * args.compression, tail = visible > tail_start ? visible - tail_start : 0;
                const size_t n_selected = std::min(group_budget, groups);
                const float* q = query + (plan.first_row + query_row) * row_width;
                for (size_t group = 0; group < groups; ++group) {
                    const float* key = pooled_row(group);
                    float total = 0.0f;
                    for (size_t h = 0; h < args.heads; ++h) {
                        const float* qh = q + h * args.dim;
                        float dot = 0.0f;
                        for (size_t d = 0; d < args.dim; ++d)
                            dot = std::fma(qh[d], key[d], dot);
                        total += std::max(dot, 0.0f);
                    }
                    const float score = total * scale;
                    ranked[group] = {score, group};
                }
                std::partial_sort(ranked.begin(), ranked.begin() + n_selected, ranked.begin() + groups,
                                  [](const RankedGroup& a, const RankedGroup& b) {
                                      if (std::isnan(a.score)) return std::isnan(b.score) && a.group < b.group;
                                      if (std::isnan(b.score)) return true;
                                      return a.score > b.score || (a.score == b.score && a.group < b.group);
                                  });
                for (size_t i = 0; i < n_selected; ++i) selected[i] = ranked[i].group;
                std::sort(selected.begin(), selected.begin() + n_selected);

                size_t out = (plan.first_row + query_row) * output_width;
                for (size_t i = 0; i < n_selected; ++i) {
                    const size_t first = view.first + selected[i] * args.compression;
                    for (size_t d = 0; d < args.compression; ++d) {
                        const uint32_t token = (uint32_t)(first + d);
                        std::memcpy(output + out++, &token, sizeof(token));
                    }
                }
                for (size_t d = 0; d < tail; ++d) {
                    const uint32_t token = (uint32_t)(tail_start + d);
                    std::memcpy(output + out++, &token, sizeof(token));
                }
            }
        }
    }

    // The dot of n floats in Accs accumulators of 8 lanes, 8 * Accs values a step and the last whole vectors one to each in turn, added in a pairwise tree, then across lanes and the tail in order.
    // One accumulator is the RMSNorm's order; 8 keep 20480 squares within about the error of an F32 tree sum (docs/src/backends-cpu.md).
    template <size_t Accs>
    static float dot_raw(const float* a, const float* b, size_t n) {
        static_assert(Accs && !(Accs & (Accs - 1)), "a power of two of accumulators");
        __m256 acc[Accs];
        for (size_t j = 0; j < Accs; ++j) acc[j] = _mm256_setzero_ps();
        size_t i = 0;
        for (; i + 8 * Accs <= n; i += 8 * Accs)
            for (size_t j = 0; j < Accs; ++j) acc[j] = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8 * j), _mm256_loadu_ps(b + i + 8 * j), acc[j]);
        for (size_t j = 0; i + 8 <= n; i += 8, ++j) acc[j] = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc[j]);
        for (size_t step = 1; step < Accs; step *= 2)
            for (size_t j = 0; j + step < Accs; j += 2 * step) acc[j] = _mm256_add_ps(acc[j], acc[j + step]);
        __m256 h = _mm256_hadd_ps(acc[0], acc[0]);
        h = _mm256_hadd_ps(h, h);
        float s = _mm256_cvtss_f32(h);
        s += _mm_cvtss_f32(_mm256_extractf128_ps(h, 1));
        for (; i < n; i++) s = std::fma(a[i], b[i], s);
        return s;
    }

    // The sum of squares, then a vectorized weighted scale.
    template <size_t Accs = 1>
    void rms_norm_raw(float* dst, const float* src, const float* w, size_t n, float eps) {
        const float s = dot_raw<Accs>(src, src, n);
        float r = 1.0f / std::sqrt(s / (float)n + eps);
        __m256 rv = _mm256_set1_ps(r);
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 x = _mm256_loadu_ps(src + i);
            __m256 wv = _mm256_loadu_ps(w + i);
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(x, _mm256_mul_ps(rv, wv)));
        }
        for (; i < n; i++) dst[i] = src[i] * (r * w[i]);
    }

    void rope_raw(float* x, const float* cos, const float* sin, int half) const {
        int i = 0;
        for (; i + 8 <= half; i += 8) {
            __m256 xa = _mm256_loadu_ps(x + i);
            __m256 xb = _mm256_loadu_ps(x + i + half);
            __m256 c = _mm256_loadu_ps(cos + i);
            __m256 s = _mm256_loadu_ps(sin + i);
            __m256 na = _mm256_fnmadd_ps(xb, s, _mm256_mul_ps(xa, c));
            __m256 nb = _mm256_fmadd_ps(xa, s, _mm256_mul_ps(xb, c));
            _mm256_storeu_ps(x + i, na);
            _mm256_storeu_ps(x + i + half, nb);
        }
        // The tail's multiply-adds are the body's, explicit, so a pair rotates alike in both whatever the compiler contracts.
        for (; i < half; i++) {
            int a = i, b = i + half;
            float xa = x[a], xb = x[b];
            x[a] = std::fma(-xb, sin[i], xa * cos[i]);
            x[b] = std::fma(xa, sin[i], xb * cos[i]);
        }
    }

    void rms_norm_rows(Slice dst_s, CSlice src_s, CSlice w_s,
                       size_t rows, size_t n, size_t stride, float eps, RowRuns = {}) override {
        float* dst = at(dst_s);
        const float* src = at(src_s);
        const float* w = at(w_s);
        spread(rows, [&](size_t r) {
            rms_norm_raw(dst + r * stride, src + r * stride, w, n, eps);
        });
    }

    void norm_rope_partial(Slice dst_s, CSlice src_s, size_t rows, size_t src_stride, size_t src_head_stride,
                           size_t heads, size_t head_dim, size_t rope_dim, CSlice w_s, float eps,
                           CSlice cos_s, CSlice sin_s, const uint32_t* pos, const RopeForm& form, RopeStreams streams = {}) override {
        if (!heads || !head_dim || !rope_dim || rope_dim % 2 || rope_dim > head_dim || form.offset > head_dim - rope_dim)
            throw std::runtime_error("backend: invalid partial rope dimensions");
        if (rows && !pos) throw std::runtime_error("backend: partial rope without positions");
        const size_t half = rope_dim / 2;
        if (!streams.count || (streams.count > 1 && !streams.of)) throw std::runtime_error("backend: invalid rope streams");
        // Only the gathering path holds a row's angles on the stack; one stream with a weight rotates any width, as it always has.
        if ((streams.count > 1 || !w_s.buffer || !form.plain()) && half > kRopeHalfMax)
            throw std::runtime_error("backend: a rope gathered from streams or without a norm rotates at most " + std::to_string(kRopeHalfMax) + " pairs");
        if (streams.count > 1)
            for (size_t j = 0; j < half; ++j)
                if (streams.of[j] >= streams.count) throw std::runtime_error("backend: a rope frequency names a stream past the row's streams");
        if (!rows) return;
        const size_t width = size_mul(heads, head_dim);
        span(*dst_s.buffer, dst_s.offset * sizeof(float), size_mul(size_mul(rows, width), sizeof(float)));
        const size_t last = size_add(size_add(size_mul(rows - 1, src_stride), size_mul(heads - 1, src_head_stride)), head_dim);
        span(*src_s.buffer, src_s.offset * sizeof(float), size_mul(last, sizeof(float)));
        if (w_s.buffer) span(*w_s.buffer, w_s.offset * sizeof(float), size_mul(head_dim, sizeof(float)));
        const size_t npos = size_mul(rows, streams.count);
        const size_t table = size_mul(size_add(*std::max_element(pos, pos + npos), 1), half * sizeof(float));
        span(*cos_s.buffer, cos_s.offset * sizeof(float), table);
        span(*sin_s.buffer, sin_s.offset * sizeof(float), table);
        float* dst = at(dst_s);
        const float* src = at(src_s);
        if ((const float*)dst == src && (src_stride != width || src_head_stride != head_dim))
            throw std::runtime_error("backend: partial rope in place over heads that are not contiguous");
        if (streams.count == 1 && w_s.buffer && form.plain()) {
            norm_rope_raw(dst, width, src, src_stride, src_head_stride, rows, heads, head_dim, half,
                          at(w_s), eps, at(cos_s), at(sin_s), pos);
            return;
        }
        // Each row's angles gathered from its streams' table rows, then the same rotation; the norm only where a weight is given.
        const float* w = w_s.buffer ? at(w_s) : nullptr;
        const float* cos = at(cos_s);
        const float* sin = at(sin_s);
        spread(rows, [&](size_t r) {
            float c[kRopeHalfMax], s[kRopeHalfMax];
            const uint32_t* p = pos + r * streams.count;
            for (size_t j = 0; j < half; ++j) {
                const size_t k = streams.count > 1 ? streams.of[j] : 0;
                c[j] = cos[(size_t)p[k] * half + j];
                s[j] = sin[(size_t)p[k] * half + j];
            }
            for (size_t h = 0; h < heads; h++) {
                float* head = dst + r * width + h * head_dim;
                const float* from = src + r * src_stride + h * src_head_stride;
                if (w) rms_norm_raw(head, from, w, head_dim, eps);
                else if (head != from) std::memmove(head, from, head_dim * sizeof(float));
                if (form.plain()) rope_raw(head, c, s, (int)half);
                else rope_form_raw(head + form.offset, c, s, half, form);
            }
        });
    }

    // The rotation of a rope form other than the plain one, pair by pair with rope_raw's multiply-adds, minus each angle's sine when inverse.
    static void rope_form_raw(float* x, const float* cos, const float* sin, size_t half, const RopeForm& form) {
        for (size_t j = 0; j < half; ++j) {
            const size_t a = form.adjacent ? 2 * j : j, b = form.adjacent ? 2 * j + 1 : j + half;
            const float xa = x[a], xb = x[b], sn = form.inverse ? -sin[j] : sin[j];
            x[a] = std::fma(-xb, sn, xa * cos[j]);
            x[b] = std::fma(xa, sn, xb * cos[j]);
        }
    }

    // The widest rope half whose angles a row gathers, a 256-wide head rotated whole.
    static constexpr size_t kRopeHalfMax = 128;

    // RMS norm over each head's head_dim floats, then RoPE on its first 2 * half, from src's heads at src_head_stride into dst's at head_dim; in place when dst is src with contiguous heads.
    void norm_rope_raw(float* dst, size_t dst_stride, const float* src, size_t src_stride, size_t src_head_stride,
                       size_t rows, size_t heads, size_t head_dim, size_t half, const float* w, float eps,
                       const float* cos, const float* sin, const uint32_t* pos) {
        spread(rows, [&](size_t r) {
            const float* c = cos + (size_t)pos[r] * half;
            const float* s = sin + (size_t)pos[r] * half;
            for (size_t h = 0; h < heads; h++) {
                float* head = dst + r * dst_stride + h * head_dim;
                rms_norm_raw(head, src + r * src_stride + h * src_head_stride, w, head_dim, eps);
                rope_raw(head, c, s, (int)half);
            }
        });
    }

    void gather_rows(Slice dst_s, CSlice src_s, size_t width,
                     const uint32_t* rows, size_t count) override {
        if (count && !rows) throw std::runtime_error("backend: gather without rows");
        if (width && count > (size_t)-1 / width / sizeof(float))
            throw std::runtime_error("backend: gather size overflows");
        float* dst = at(dst_s);
        const float* src = at(src_s);
        span(*dst_s.buffer, dst_s.offset * sizeof(float), count * width * sizeof(float));
        for (size_t i = 0; i < count; ++i) {
            const size_t r = rows[i];
            if (width && r > (size_t)-1 / width / sizeof(float) - src_s.offset)
                throw std::runtime_error("backend: gather row outside the allocation");
            span(*src_s.buffer, (src_s.offset + r * width) * sizeof(float), width * sizeof(float));
            std::memcpy(dst + i * width, src + r * width, width * sizeof(float));
        }
    }

    void layer_norm_rows(Slice dst_s, CSlice src_s, CSlice w_s, CSlice b_s, size_t rows, size_t n, size_t stride, float eps) override {
        if (!n || stride < n) throw std::runtime_error("backend: invalid layer norm dimensions");
        if (!rows) return;
        const size_t extent = size_mul(size_add(size_mul(rows - 1, stride), n), sizeof(float));
        span(*dst_s.buffer, dst_s.offset * sizeof(float), extent);
        span(*src_s.buffer, src_s.offset * sizeof(float), extent);
        span(*w_s.buffer, w_s.offset * sizeof(float), n * sizeof(float));
        span(*b_s.buffer, b_s.offset * sizeof(float), n * sizeof(float));
        float* dst = at(dst_s);
        const float* src = at(src_s);
        const float* w = at(w_s);
        const float* b = at(b_s);
        // The row's statistics in double, in element order, so a row's bits are its own whatever the threads.
        spread(rows, [&](size_t r) {
            const float* x = src + r * stride;
            double mean = 0.0, var = 0.0;
            for (size_t i = 0; i < n; ++i) mean += x[i];
            mean /= double(n);
            for (size_t i = 0; i < n; ++i) var += (x[i] - mean) * (x[i] - mean);
            const double inv = 1.0 / std::sqrt(var / double(n) + double(eps));
            float* y = dst + r * stride;
            for (size_t i = 0; i < n; ++i) y[i] = float((x[i] - mean) * inv * w[i] + b[i]);
        });
    }

    void gelu(Slice dst_s, CSlice src_s, size_t n, GeluForm form) override {
        span(*dst_s.buffer, dst_s.offset * sizeof(float), size_mul(n, sizeof(float)));
        span(*src_s.buffer, src_s.offset * sizeof(float), size_mul(n, sizeof(float)));
        float* dst = at(dst_s);
        const float* src = at(src_s);
        chunk(n, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; i++) dst[i] = gelu_of(src[i], form);
        });
    }

    void add_bias(Slice dst_s, CSlice bias_s, size_t rows, size_t width, CSlice scale_s = {}) override {
        span(*dst_s.buffer, dst_s.offset * sizeof(float), size_mul(size_mul(rows, width), sizeof(float)));
        span(*bias_s.buffer, bias_s.offset * sizeof(float), size_mul(width, sizeof(float)));
        if (scale_s.buffer) span(*scale_s.buffer, scale_s.offset * sizeof(float), size_mul(width, sizeof(float)));
        float* dst = at(dst_s);
        const float* bias = at(bias_s);
        const float* scale = scale_s.buffer ? at(scale_s) : nullptr;
        spread(rows, [&](size_t r) {
            float* y = dst + r * width;
            if (scale)
                for (size_t i = 0; i < width; ++i) y[i] = (y[i] + bias[i]) * scale[i];
            else
                for (size_t i = 0; i < width; ++i) y[i] += bias[i];
        });
    }

    void column_softplus(Slice dst_s, CSlice src_s, size_t rows, size_t width, bool join) override {
        if (!rows || !width) throw std::runtime_error("cpu: invalid column softplus dimensions");
        span(*dst_s.buffer, dst_s.offset * sizeof(float), size_mul(width, sizeof(float)));
        span(*src_s.buffer, src_s.offset * sizeof(float), size_mul(size_mul(rows, width), sizeof(float)));
        float* dst = at(dst_s);
        const float* src = at(src_s);
        if (!join) std::fill_n(dst, width, 0.0f);
        for (size_t i = 0; i < rows * width; ++i) dst[i % width] += std::max(src[i], 0.0f) + std::log1p(std::exp(-std::fabs(src[i])));
    }

    void mix_rows(Slice dst_s, CSlice table_s, size_t width, size_t table_rows, const uint32_t* idx, const float* weight, size_t rows,
                  size_t taps) override {
        const size_t n = size_mul(rows, taps);
        if (n && (!idx || !weight)) throw std::runtime_error("backend: row mix without its taps");
        for (size_t i = 0; i < n; ++i)
            if (idx[i] >= table_rows) throw std::runtime_error("backend: a row mix reads a row past its table");
        span(*dst_s.buffer, dst_s.offset * sizeof(float), size_mul(size_mul(rows, width), sizeof(float)));
        span(*table_s.buffer, table_s.offset * sizeof(float), size_mul(size_mul(table_rows, width), sizeof(float)));
        float* dst = at(dst_s);
        const float* table = at(table_s);
        spread(rows, [&](size_t r) {
            float* y = dst + r * width;
            for (size_t i = 0; i < width; ++i) {
                float acc = 0.0f;
                for (size_t k = 0; k < taps; ++k) acc = std::fma(weight[r * taps + k], table[(size_t)idx[r * taps + k] * width + i], acc);
                y[i] += acc;
            }
        });
    }

    void silu_mul(Slice dst_s, CSlice gate_s, CSlice up_s, size_t n, Glu glu, RowRuns = {}) override {
        check_glu(glu);
        float* dst = at(dst_s);
        const float* gate = at(gate_s);
        const float* up = at(up_s);
        if (glu.limit > 0.0f) {
            for (const CSlice& s : {CSlice(dst_s), gate_s, up_s}) span(*s.buffer, s.offset * sizeof(float), size_mul(n, sizeof(float)));
            chunk(n, [&](size_t begin, size_t end) {
                for (size_t i = begin; i < end; i++) dst[i] = swiglu(gate[i], up[i], glu);
            });
            return;
        }
        const Glu plain{0.0f, glu.form, 0.0f};
        chunk(n, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; i++) dst[i] = swiglu(gate[i], up[i], plain);
        });
    }

    void softcap(Slice x_s, size_t n, float cap) override {
        if (!(cap > 0.0f) || !std::isfinite(cap)) throw std::runtime_error("backend: a softcap that is not positive and finite");
        span(*x_s.buffer, x_s.offset * sizeof(float), size_mul(n, sizeof(float)));
        float* x = at(x_s);
        chunk(n, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; i++) x[i] = std::tanh(x[i] / cap) * cap;
        });
    }

    void clamped_relu_sq(Slice dst_s, CSlice src_s, size_t n, float cap) override {
        if (!(cap > 0.0f) || !std::isfinite(cap)) throw std::runtime_error("backend: a clamp that is not positive and finite");
        span(*dst_s.buffer, dst_s.offset * sizeof(float), size_mul(n, sizeof(float)));
        span(*src_s.buffer, src_s.offset * sizeof(float), size_mul(n, sizeof(float)));
        float* dst = at(dst_s);
        const float* src = at(src_s);
        chunk(n, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; i++) {
                const float t = cap * tanh_exact(src[i] / cap), c = t < 0.0f ? 0.0f : t;
                dst[i] = c * c;
            }
        });
    }

    // The transcendental steps of the elementwise ops, each computed here only, with std::exp per element, since a vectorized approximation would shift the logits (docs/src/backends-cpu.md).
    static float silu_of(float x) { return x / (1.0f + std::exp(-x)); }
    static float sigmoid_of(float x) { return 1.0f / (1.0f + std::exp(-x)); }
    // x under a sigmoid gate, a NaN x passing through as it is: the sigmoid of a NaN gate flips its sign, and which NaN a product of two keeps is the compiler's operand order.
    static float sigmoid_gate(float x, float g) { return std::isnan(x) ? x : x * sigmoid_of(g); }
    // GELU in double, rounded once: x times the normal CDF through erf, or its tanh approximation.
    static float gelu_of(float x, GeluForm form) {
        const double d = x;
        if (form == GeluForm::erf) return float(0.5 * d * (1.0 + std::erf(d * 0.70710678118654752440)));
        return float(0.5 * d * (1.0 + std::tanh(0.79788456080286535588 * (d + 0.044715 * d * d * d))));
    }
    // log(1 + exp(x)), taken as x above 20, the one softplus of the ops; the log is taken in double and rounded once, since not every C library rounds the float log1p correctly.
    static float softplus_of(float x) { return x > 20.0f ? x : (float)std::log1p((double)std::exp(x)); }
    // The linear attention's decay factor exp(g), 0 below 2^-126 as on every backend, so the factor does not depend on the host's denormal handling, though a state it scales below the normal range does (docs/QWEN35.md, Linear attention).
    static float decay_of(float g) {
        const float d = std::exp(g);
        return d < std::numeric_limits<float>::min() ? 0.0f : d;
    }

    void group_rms_norm_items(const NormRows* items, size_t n, CSlice w, size_t rows, size_t groups, size_t dim, float eps, RowRuns runs) override {
        for (size_t i = 0; i < n; ++i) norm_one(items[i].dst, items[i].src, w, rows, groups, dim, eps, runs, items[i].from, items[i].into);
    }
    void norm_one(Slice dst_s, CSlice src_s, CSlice w_s, size_t rows, size_t groups, size_t dim, float eps, RowRuns runs, const NormSource& from,
                  const NormProduct& into) {
        if (!groups || !dim || !std::isfinite(eps) || eps <= 0.0f)
            throw std::runtime_error("backend: invalid grouped RMS norm dimensions or epsilon");
        if (!rows) return;
        const size_t width = size_mul(groups, dim), count = size_mul(rows, width);
        const NormSource f = from.resolve(src_s, groups, width);
        if (f.split > groups || f.stride < size_mul(f.split, dim) || f.rest_stride < size_mul(groups - f.split, dim))
            throw std::runtime_error("backend: invalid grouped RMS norm sources");
        const bool flat = f.contiguous(src_s, groups, width);
        // Each source's extent, rows stride floats apart, and whether dst is exactly it.
        const size_t an = f.split ? size_mul(rows - 1, f.stride) + f.split * dim : 0;
        const size_t bn = f.split < groups ? size_mul(rows - 1, f.rest_stride) + (groups - f.split) * dim : 0;
        validate_float_slice(dst_s, count);
        if (an) validate_float_slice(src_s, an);
        if (bn) validate_float_slice(f.rest, bn);
        validate_float_slice(w_s, width);
        const CSlice dst = dst_s;
        if ((an && overlaps(dst, count, src_s, an) && !(flat && same_slice(dst, count, src_s, count))) || (bn && !flat && overlaps(dst, count, f.rest, bn)))
            throw std::runtime_error("backend: grouped RMS norm output must be disjoint or exactly in place");
        if (overlaps(dst, count, w_s, width))
            throw std::runtime_error("backend: grouped RMS norm output overlaps its weights");
        float* out = at(dst_s);
        const float* x = an ? at(src_s) : nullptr;
        const float* y = bn ? at(f.rest) : nullptr;
        const float* w = at(w_s);
        spread(rows, [&](size_t r) {
            for (size_t g = 0; g < groups; ++g) {
                const float* in = g < f.split ? x + r * f.stride + g * dim : y + r * f.rest_stride + (g - f.split) * dim;
                rms_norm_raw(out + r * width + g * dim, in, w + g * dim, dim, eps);
            }
        });
        norm_product(dst, into, rows, width, runs);
    }

    void silu_scaled(Slice dst_s, CSlice src_s, size_t rows, size_t width, float scale, RowRuns = {}) override {
        if (!width || !std::isfinite(scale))
            throw std::runtime_error("backend: invalid scaled SiLU dimensions or scale");
        if (!rows) return;
        const size_t count = size_mul(rows, width);
        validate_float_slice(dst_s, count);
        validate_float_slice(src_s, count);
        const CSlice dst = dst_s;
        if (overlaps(dst, count, src_s, count) && !same_slice(dst, count, src_s, count))
            throw std::runtime_error("backend: scaled SiLU output must be disjoint or exactly in place");
        float* out = at(dst_s);
        const float* x = at(src_s);
        chunk(count, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) out[i] = silu_of(x[i] * scale);
        });
    }

    void mix_streams(Slice dst_s, CSlice src_s, CSlice gate_s, size_t rows, size_t streams, size_t dim,
                     RowRuns = {}) override {
        if (!streams || !dim) throw std::runtime_error("backend: invalid stream mix dimensions");
        if (!rows) return;
        const size_t width = size_mul(streams, dim), source_count = size_mul(rows, width);
        const size_t output_count = size_mul(rows, dim);
        validate_float_slice(dst_s, output_count);
        validate_float_slice(src_s, source_count);
        validate_float_slice(gate_s, source_count);
        const CSlice dst = dst_s;
        if (overlaps(dst, output_count, src_s, source_count) ||
            overlaps(dst, output_count, gate_s, source_count))
            throw std::runtime_error("backend: stream mix output must be disjoint from its inputs");
        float* out = at(dst_s);
        const float* x = at(src_s);
        const float* gate = at(gate_s);
        spread(rows, [&](size_t r) {
            for (size_t d = 0; d < dim; ++d) {
                float sum = 0.0f;
                for (size_t s = 0; s < streams; ++s) {
                    const size_t i = r * width + s * dim + d;
                    sum += sigmoid_of(gate[i]) * x[i];
                }
                out[r * dim + d] = sum / float(streams);
            }
        });
    }

    void inject_streams(Slice dst_s, CSlice block_s, CSlice gate_s, size_t rows, size_t streams, size_t dim) override {
        if (!streams || !dim) throw std::runtime_error("backend: invalid stream injection dimensions");
        if (!rows) return;
        const size_t width = size_mul(streams, dim), dst_count = size_mul(rows, width);
        const size_t block_count = size_mul(rows, dim), gate_count = size_mul(rows, streams);
        validate_float_slice(dst_s, dst_count);
        validate_float_slice(block_s, block_count);
        validate_float_slice(gate_s, gate_count);
        const CSlice dst = dst_s;
        if (overlaps(dst, dst_count, block_s, block_count) ||
            overlaps(dst, dst_count, gate_s, gate_count) ||
            overlaps(block_s, block_count, gate_s, gate_count))
            throw std::runtime_error("backend: stream injection operands must be disjoint");
        float* residual = at(dst_s);
        const float* block = at(block_s);
        const float* gate = at(gate_s);
        spread(rows, [&](size_t r) {
            for (size_t s = 0; s < streams; ++s) {
                const float weight = 2.0f * sigmoid_of(gate[r * streams + s] / float(streams));
                for (size_t d = 0; d < dim; ++d)
                    residual[r * width + s * dim + d] += block[r * dim + d] * weight;
            }
        });
    }

    void hc_coeffs(Slice pre_s, Slice post_s, Slice comb_s, CSlice mixes_s, CSlice stream_s, CSlice scale_s, CSlice base_s,
                   size_t rows, size_t hc, size_t dim, float norm_eps, float eps, size_t iters) override {
        if (!hc || !dim || !iters || !std::isfinite(norm_eps) || norm_eps < 0.0f || !std::isfinite(eps) || eps < 0.0f)
            throw std::runtime_error("backend: invalid mHC coefficient dimensions or epsilon");
        if (!rows) return;
        const size_t mix = size_mul(hc + 2, hc), width = size_mul(hc, dim);
        const size_t pre_count = size_mul(rows, hc), comb_count = size_mul(rows, size_mul(hc, hc));
        const size_t mix_count = size_mul(rows, mix), stream_count = size_mul(rows, width);
        validate_float_slice(pre_s, pre_count);
        validate_float_slice(post_s, pre_count);
        validate_float_slice(comb_s, comb_count);
        validate_float_slice(mixes_s, mix_count);
        validate_float_slice(stream_s, stream_count);
        validate_float_slice(scale_s, 3);
        validate_float_slice(base_s, mix);
        const CSlice outs[3] = {pre_s, post_s, comb_s};
        const size_t counts[3] = {pre_count, pre_count, comb_count};
        for (int a = 0; a < 3; ++a) {
            for (int b = a + 1; b < 3; ++b)
                if (overlaps(outs[a], counts[a], outs[b], counts[b])) throw std::runtime_error("backend: mHC coefficient outputs must be disjoint");
            if (overlaps(outs[a], counts[a], mixes_s, mix_count) || overlaps(outs[a], counts[a], stream_s, stream_count) ||
                overlaps(outs[a], counts[a], scale_s, 3) || overlaps(outs[a], counts[a], base_s, mix))
                throw std::runtime_error("backend: mHC coefficient outputs overlap their inputs");
        }
        float* pre = at(pre_s);
        float* post = at(post_s);
        float* comb = at(comb_s);
        const float* mixes = at(mixes_s);
        const float* x = at(stream_s);
        const float* scale = at(scale_s);
        const float* base = at(base_s);
        spread(rows, [&](size_t r) {
            const float* xr = x + r * width;
            const float rs = 1.0f / std::sqrt(dot_raw<8>(xr, xr, width) / float(width) + norm_eps);
            const float* m = mixes + r * mix;
            for (size_t k = 0; k < hc; ++k) {
                pre[r * hc + k] = sigmoid_of(std::fma(m[k] * rs, scale[0], base[k])) + eps;
                post[r * hc + k] = 2.0f * sigmoid_of(std::fma(m[hc + k] * rs, scale[1], base[hc + k]));
            }
            float* c = comb + r * hc * hc;
            for (size_t i = 0; i < hc; ++i) {
                float peak = -std::numeric_limits<float>::infinity();
                for (size_t j = 0; j < hc; ++j) {
                    c[i * hc + j] = std::fma(m[2 * hc + i * hc + j] * rs, scale[2], base[2 * hc + i * hc + j]);
                    peak = std::fmax(peak, c[i * hc + j]);
                }
                float sum = 0.0f;
                for (size_t j = 0; j < hc; ++j) sum += c[i * hc + j] = std::exp(c[i * hc + j] - peak);
                for (size_t j = 0; j < hc; ++j) c[i * hc + j] = c[i * hc + j] / sum + eps;
            }
            for (size_t round = 0; round < iters; ++round) {
                if (round) {
                    for (size_t i = 0; i < hc; ++i) {
                        float sum = 0.0f;
                        for (size_t j = 0; j < hc; ++j) sum += c[i * hc + j];
                        for (size_t j = 0; j < hc; ++j) c[i * hc + j] /= sum + eps;
                    }
                }
                for (size_t j = 0; j < hc; ++j) {
                    float sum = 0.0f;
                    for (size_t i = 0; i < hc; ++i) sum += c[i * hc + j];
                    for (size_t i = 0; i < hc; ++i) c[i * hc + j] /= sum + eps;
                }
            }
        });
    }

    void hc_collapse_norm(Slice dst_s, CSlice stream_s, CSlice pre_s, CSlice w_s, size_t rows, size_t hc, size_t dim, float eps) override {
        if (!hc || !dim || !std::isfinite(eps) || eps <= 0.0f) throw std::runtime_error("backend: invalid mHC collapse dimensions or epsilon");
        if (!rows) return;
        const size_t width = size_mul(hc, dim), dst_count = size_mul(rows, dim), stream_count = size_mul(rows, width), pre_count = size_mul(rows, hc);
        validate_float_slice(dst_s, dst_count);
        validate_float_slice(stream_s, stream_count);
        validate_float_slice(pre_s, pre_count);
        validate_float_slice(w_s, dim);
        const CSlice dst = dst_s;
        if (overlaps(dst, dst_count, stream_s, stream_count) || overlaps(dst, dst_count, pre_s, pre_count) || overlaps(dst, dst_count, w_s, dim))
            throw std::runtime_error("backend: mHC collapse output must be disjoint from its inputs");
        float* out = at(dst_s);
        const float* x = at(stream_s);
        const float* pre = at(pre_s);
        const float* w = at(w_s);
        spread(rows, [&](size_t r) {
            float* u = out + r * dim;
            const float* xr = x + r * width;
            const float* p = pre + r * hc;
            for (size_t d = 0; d < dim; ++d) {
                float sum = p[0] * xr[d];
                for (size_t k = 1; k < hc; ++k) sum = std::fma(p[k], xr[k * dim + d], sum);
                u[d] = sum;
            }
            rms_norm_raw<8>(u, u, w, dim, eps);
        });
    }

    void hc_expand(Slice dst_s, CSlice f_s, CSlice stream_s, CSlice post_s, CSlice comb_s, size_t rows, size_t hc, size_t dim,
                   CombOrder order = CombOrder::source_dest) override {
        if (!hc || !dim) throw std::runtime_error("backend: invalid mHC expansion dimensions");
        if (!rows) return;
        const size_t width = size_mul(hc, dim), count = size_mul(rows, width), f_count = size_mul(rows, dim);
        const size_t post_count = size_mul(rows, hc), comb_count = size_mul(rows, size_mul(hc, hc));
        validate_float_slice(dst_s, count);
        validate_float_slice(f_s, f_count);
        validate_float_slice(stream_s, count);
        validate_float_slice(post_s, post_count);
        validate_float_slice(comb_s, comb_count);
        const CSlice dst = dst_s;
        if ((overlaps(dst, count, stream_s, count) && !same_slice(dst, count, stream_s, count)) || overlaps(dst, count, f_s, f_count) ||
            overlaps(dst, count, post_s, post_count) || overlaps(dst, count, comb_s, comb_count))
            throw std::runtime_error("backend: mHC expansion output must be disjoint or exactly the stream");
        float* out = at(dst_s);
        const float* f = at(f_s);
        const float* x = at(stream_s);
        const float* post = at(post_s);
        const float* comb = at(comb_s);
        const size_t js = order == CombOrder::source_dest ? hc : 1, ks = order == CombOrder::source_dest ? 1 : hc;
        spread(rows, [&](size_t r) {
            // Every new stream reads every old one, so a row in place is built aside first.
            thread_local std::vector<float> row;
            row.resize(width);
            const float* xr = x + r * width;
            const float* c = comb + r * hc * hc;
            for (size_t k = 0; k < hc; ++k)
                for (size_t d = 0; d < dim; ++d) {
                    float sum = c[k * ks] * xr[d];
                    for (size_t j = 1; j < hc; ++j) sum = std::fma(c[j * js + k * ks], xr[j * dim + d], sum);
                    row[k * dim + d] = std::fma(post[r * hc + k], f[r * dim + d], sum);
                }
            std::copy(row.begin(), row.end(), out + r * width);
        });
    }

    // U32 values held in a float slice, as the id ops read them.
    static uint32_t u32_at(const float* p, size_t i) {
        uint32_t v;
        std::memcpy(&v, p + i, sizeof v);
        return v;
    }
    static void put_u32(float* p, size_t i, uint32_t v) { std::memcpy(p + i, &v, sizeof v); }
    // The total order of the selections (docs/DEEPSEEK4.md, section 4.2): higher score first, then lower index.
    static bool ranks_above(float a, size_t ia, float b, size_t ib) { return a > b || (a == b && ia < ib); }
    static void refuse_nan(const float* p, size_t n, const char* what) {
        for (size_t i = 0; i < n; ++i)
            if (std::isnan(p[i])) throw std::runtime_error(std::string("backend: ") + what + " over a NaN score");
    }
    // The k best of n scores in the selections' order, kept in a heap of k so a row of any length needs O(k) workspace, returned by ascending index.
    static void best_k(std::vector<std::pair<float, uint32_t>>& heap, const float* s, size_t n, size_t k) {
        const auto worse_on_top = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) { return ranks_above(a.first, a.second, b.first, b.second); };
        heap.clear();
        for (size_t i = 0; i < n; ++i) {
            if (heap.size() < k) {
                heap.emplace_back(s[i], (uint32_t)i);
                std::push_heap(heap.begin(), heap.end(), worse_on_top);
            } else if (k && ranks_above(s[i], i, heap.front().first, heap.front().second)) {
                std::pop_heap(heap.begin(), heap.end(), worse_on_top);
                heap.back() = {s[i], (uint32_t)i};
                std::push_heap(heap.begin(), heap.end(), worse_on_top);
            }
        }
        std::sort(heap.begin(), heap.end(), [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) { return a.second < b.second; });
    }

    void model_format_qdq(Slice x_s, size_t count, ModelFormat format) override {
        if (format == ModelFormat::f32) throw std::runtime_error("backend: f32 is no model format to round to");
        const size_t block = format_block_values(format);
        if (count % block) throw std::runtime_error("backend: a model format's values are not whole blocks");
        if (!count) return;
        validate_float_slice(x_s, count);
        float* x = at(x_s);
        spread(count / block, [&](size_t i) {
            namespace mf = quant::model_formats;
            float* b = x + i * block;
            if (format == ModelFormat::fp8_power) mf::qdq_fp8_power(b);
            else if (format == ModelFormat::fp4_power) mf::qdq_fp4_power(b);
            else mf::qdq_fp4_e4m3(b);
        });
    }

    void model_format_pack(Slice out_s, size_t stride, CSlice x_s, size_t rows, size_t dim, ModelFormat format) override {
        if (format == ModelFormat::f32) throw std::runtime_error("backend: f32 is no packed model format");
        const size_t block = format_block_values(format), bytes = format_block_bytes(format), words = format_words(format, dim);
        if (stride < words) throw std::runtime_error("backend: packed rows closer than a row's words");
        if (!rows) return;
        const size_t on = size_add(size_mul(rows - 1, stride), words), xn = size_mul(rows, dim);
        validate_float_slice(x_s, xn);
        validate_float_slice(out_s, on);
        if (overlaps(CSlice(out_s), on, x_s, xn)) throw std::runtime_error("backend: packed model format output must be disjoint from its input");
        const float* x = at(x_s);
        auto* out = reinterpret_cast<uint8_t*>(at(out_s));
        spread(rows, [&](size_t r) {
            namespace mf = quant::model_formats;
            uint8_t* o = out + r * stride * sizeof(float);
            const float* xr = x + r * dim;
            for (size_t b = 0; b < dim / block; ++b) {
                if (format == ModelFormat::fp8_power) mf::pack_fp8_power(xr + b * block, o + b * bytes);
                else if (format == ModelFormat::fp4_power) mf::pack_fp4_power(xr + b * block, o + b * bytes);
                else mf::pack_fp4_e4m3(xr + b * block, o + b * bytes);
            }
            std::memset(o + dim / block * bytes, 0, words * sizeof(float) - dim / block * bytes);
        });
    }

    // A stored row's dim values as F32: the row itself where it holds F32, else its packed blocks decoded into `to`, each value the one multiply model_format_qdq gives.
    static const float* stored_row(const float* row, size_t dim, ModelFormat format, float* to) {
        if (format == ModelFormat::f32) return row;
        namespace mf = quant::model_formats;
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        const size_t block = format_block_values(format), bytes = format_block_bytes(format);
        for (size_t d = 0; d < dim; ++d) {
            const uint8_t* blk = b + d / block * bytes;
            to[d] = format == ModelFormat::fp8_power ? mf::unpack_fp8_power(blk, d % block)
                  : format == ModelFormat::fp4_power ? mf::unpack_fp4_power(blk, d % block) : mf::unpack_fp4_e4m3(blk, d % block);
        }
        return to;
    }

    // Each row's view and position in a call over views' rows (sparse_attention_sink, indexer_scores), the views checked as readers of `layer`'s pooled rows of at least `dim` floats.
    struct PooledRows {
        std::vector<const KVView*> view;
        std::vector<size_t> position;
    };
    PooledRows pooled_rows(size_t layer, const KVView* views, size_t n_views, size_t rows, size_t dim, const char* op) {
        if (!views) throw std::runtime_error(std::string("backend: ") + op + " without views");
        PooledRows out;
        out.view.reserve(rows);
        out.position.reserve(rows);
        for (size_t vi = 0; vi < n_views; ++vi) {
            CpuKVStorage& storage = storage_of(views[vi]);
            storage.check_view(views[vi], layer, false);
            if (!storage.auxiliary_pool(layer) || storage.auxiliary_pool_width(layer) < dim)
                throw std::runtime_error(std::string("backend: ") + op + " reads pooled rows its layer does not keep");
            for (size_t i = 0; i < views[vi].nq && out.view.size() <= rows; ++i) {
                out.view.push_back(&views[vi]);
                out.position.push_back(views[vi].length + i);
            }
        }
        if (out.view.size() != rows) throw std::runtime_error(std::string("backend: ") + op + " views do not cover its rows");
        return out;
    }

    void sparse_attention_sink(Slice out_s, CSlice q_s, CSlice kv_s, CSlice ids_s, CSlice sink_s, size_t rows, size_t heads, size_t dim,
                               size_t kv_rows, size_t k, float scale, size_t layer, const KVView* views, size_t n_views, CSlice entry_ids_s,
                               size_t entry_k, ModelFormat kv_format, ModelFormat entry_format, const SinkTerms& terms = {}) override {
        if (!heads || !dim || !std::isfinite(scale)) throw std::runtime_error("backend: invalid sparse attention dimensions or scale");
        if (!n_views && (entry_k || entry_ids_s.buffer)) throw std::runtime_error("backend: sparse attention entries without views");
        if (!rows) return;
        const size_t kv_words = format_words(kv_format, dim), entry_words = format_words(entry_format, dim);
        const size_t qn = size_mul(rows, size_mul(heads, dim)), kvn = size_mul(kv_rows, kv_words), idn = size_mul(rows, k);
        const size_t en = entry_ids_s.buffer ? size_mul(rows, entry_k) : 0, bn = terms.place_bias.buffer ? size_mul(heads, k) : 0;
        const size_t gn = terms.gate.buffer ? size_mul(rows, heads) : 0, tail_rows = terms.tail.buffer ? terms.tail_rows : 0, tn = size_mul(tail_rows, dim);
        if (terms.tail_rows && !terms.tail.buffer) throw std::runtime_error("backend: sparse attention tail rows without their buffer");
        if (terms.gate_form != GateForm::identity && !terms.gate.buffer) throw std::runtime_error("backend: sparse attention gate form without its gate");
        validate_float_slice(out_s, qn);
        validate_float_slice(q_s, qn);
        validate_float_slice(kv_s, kvn);
        if (!terms.host_ids) validate_float_slice(ids_s, idn);
        validate_float_slice(sink_s, heads);
        if (en) validate_float_slice(entry_ids_s, en);
        if (bn) validate_float_slice(terms.place_bias, bn);
        if (gn) validate_float_slice(terms.gate, gn);
        if (tn) validate_float_slice(terms.tail, tn);
        const CSlice out_c = out_s;
        if (overlaps(out_c, qn, q_s, qn) || overlaps(out_c, qn, kv_s, kvn) || (!terms.host_ids && overlaps(out_c, qn, ids_s, idn)) || overlaps(out_c, qn, sink_s, heads) ||
            (en && overlaps(out_c, qn, entry_ids_s, en)) || (bn && overlaps(out_c, qn, terms.place_bias, bn)) || (gn && overlaps(out_c, qn, terms.gate, gn)) ||
            (tn && overlaps(out_c, qn, terms.tail, tn)))
            throw std::runtime_error("backend: sparse attention output must be disjoint from its inputs");
        const float* place_bias = bn ? at(terms.place_bias) : nullptr;
        const float* gate = gn ? at(terms.gate) : nullptr;
        const float* tail = tn ? at(terms.tail) : nullptr;
        const float* ids = terms.host_ids ? reinterpret_cast<const float*>(terms.host_ids) : at(ids_s);
        for (size_t i = 0; i < idn; ++i) {
            const uint32_t id = u32_at(ids, i);
            if (id != UINT32_MAX && id >= kv_rows + tail_rows) throw std::runtime_error("backend: sparse attention id past its kv rows");
        }
        PooledRows pooled;
        const float* entries = en ? at(entry_ids_s) : nullptr;
        std::vector<size_t> visible_of(entries ? 0 : rows);
        if (n_views) {
            pooled = pooled_rows(layer, views, n_views, rows, entry_words, "sparse attention");
            for (size_t r = 0; r < rows; ++r) {
                const size_t visible = (pooled.position[r] + 1) / static_cast<const CpuKVStorage*>(pooled.view[r]->storage)->auxiliary_pool(layer);
                if (!entries) {
                    visible_of[r] = visible;
                    continue;
                }
                for (size_t t = 0; t < entry_k; ++t) {
                    const uint32_t id = u32_at(entries, r * entry_k + t);
                    if (id != UINT32_MAX && id >= visible) throw std::runtime_error("backend: sparse attention id past its kv rows");
                }
            }
        }
        float* out = at(out_s);
        const float* q = at(q_s);
        const float* kv = at(kv_s);
        const float* sink = at(sink_s);
        const size_t named = k + entry_k;
        // Every head of a row reads the same named rows, so packed rows are decoded once a row, a chunk of rows of about 16 MiB at a time, before the heads' spread.
        const bool packed = kv_format != ModelFormat::f32 || entry_format != ModelFormat::f32;
        const size_t chunk = packed ? std::max<size_t>(1, (size_t(16) << 20) / size_mul(std::max<size_t>(1, named), size_mul(dim, sizeof(float)))) : rows;
        thread_local std::vector<float> decoded_rows;
        thread_local std::vector<const float*> named_rows_of;
        std::vector<float>& decoded = decoded_rows;
        std::vector<const float*>& named_rows = named_rows_of;
        for (size_t r0 = 0; r0 < rows; r0 += chunk) {
            const size_t n = std::min(chunk, rows - r0);
            named_rows.assign(size_mul(n, named), nullptr);
            if (packed) decoded.resize(size_mul(size_mul(n, named), dim));
            // The kv rows first, then the entries, as model.py concatenates the window before the compressed rows.
            spread(size_mul(n, named), [&](size_t i) {
                const size_t r = r0 + i / named, t = i % named;
                const uint32_t j = t < k ? u32_at(ids + r * k, t) : entries ? u32_at(entries, r * entry_k + t - k) : t - k < visible_of[r] ? uint32_t(t - k) : UINT32_MAX;
                if (j == UINT32_MAX) return;
                float* to = packed ? decoded.data() + i * dim : nullptr;
                if (t < k && j >= kv_rows) named_rows[i] = tail + size_t(j - kv_rows) * dim;
                else if (t < k) named_rows[i] = stored_row(kv + size_t(j) * kv_words, dim, kv_format, to);
                else named_rows[i] = stored_row(static_cast<const CpuKVStorage*>(pooled.view[r]->storage)->pooled_row(layer, *pooled.view[r], j), dim, entry_format, to);
            });
            spread(size_mul(n, heads), [&](size_t lh) {
                const size_t rh = r0 * heads + lh, h = lh % heads;
                thread_local std::vector<float> p;
                p.assign(named, 0.0f);
                const float* qr = q + rh * dim;
                const float* const* mine = named_rows.data() + lh / heads * named;
                const auto row = [&](size_t t) { return mine[t]; };
                float peak = -1e30f;
                for (size_t t = 0; t < named; ++t) {
                    const float* kr = row(t);
                    if (!kr) continue;
                    float dot = 0.0f;
                    for (size_t d = 0; d < dim; ++d) dot = std::fma(qr[d], kr[d], dot);
                    p[t] = dot * scale + (place_bias && t < k ? place_bias[h * k + t] : 0.0f);
                    peak = std::fmax(peak, p[t]);
                }
                float sum = 0.0f;
                for (size_t t = 0; t < named; ++t)
                    if (row(t)) sum += p[t] = std::exp(p[t] - peak);
                const float denominator = sum + std::exp(sink[h] - peak);
                thread_local std::vector<float> read_of;
                read_of.resize(dim);
                float* o = gate ? read_of.data() : out + rh * dim;
                std::fill(o, o + dim, 0.0f);
                for (size_t t = 0; t < named; ++t) {
                    const float* kr = row(t);
                    if (!kr) continue;
                    for (size_t d = 0; d < dim; ++d) o[d] = std::fma(p[t], kr[d], o[d]);
                }
                for (size_t d = 0; d < dim; ++d) o[d] /= denominator;
                if (gate) {
                    const float g = terms.gate_form == GateForm::tanh ? std::tanh(gate[rh]) : gate[rh];
                    for (size_t d = 0; d < dim; ++d) out[rh * dim + d] = std::fma(g, o[d], out[rh * dim + d]);
                }
            });
        }
    }

    void unit_rows(Slice dst_s, Slice norms_s, CSlice src_s, size_t rows, size_t n, float gain, float eps, RowScale mode) override {
        if (!n) throw std::runtime_error("backend: unit rows of no width");
        if (!rows) return;
        validate_float_slice(dst_s, size_mul(rows, n));
        validate_float_slice(src_s, size_mul(rows, n));
        if (norms_s.buffer) validate_float_slice(norms_s, rows);
        float* dst = at(dst_s);
        const float* src = at(src_s);
        float* norms = norms_s.buffer ? at(norms_s) : nullptr;
        spread(rows, [&](size_t r) {
            const float* x = src + r * n;
            float* y = dst + r * n;
            float scale = gain;
            if (mode != RowScale::none) {
                double sum = 0.0;
                for (size_t i = 0; i < n; ++i) sum += double(x[i]) * double(x[i]);
                const float norm = std::sqrt(std::max(float(mode == RowScale::rms ? sum / double(n) : sum), std::numeric_limits<float>::min()));
                if (norms) norms[r] = norm;
                scale = gain / (norm + eps);
            }
            for (size_t i = 0; i < n; ++i) y[i] = x[i] * scale;
        });
    }

    void sigmoid_gate_rows(Slice msg_s, CSlice q_s, CSlice s_s, CSlice v_s, CSlice bias_s, CSlice scale_s, size_t rows, size_t width, const uint32_t* q_rows,
                       const uint32_t* from) override {
        if (!width) throw std::runtime_error("backend: code messages of no width");
        if (!rows) return;
        if (!q_rows || !from) throw std::runtime_error("backend: code messages without their rows");
        validate_float_slice(msg_s, size_mul(rows, width));
        validate_float_slice(bias_s, width);
        float* msg = at(msg_s);
        const float *q = at(q_s), *sv = at(s_s), *v = at(v_s), *bias = at(bias_s), *scale = at(scale_s);
        for (size_t r = 0; r < rows; ++r) {
            float* y = msg + r * width;
            if (from[r] == UINT32_MAX) {
                std::fill(y, y + width, 0.0f);
                continue;
            }
            span(*q_s.buffer, (q_s.offset + size_mul(q_rows[r], width)) * sizeof(float), width * sizeof(float));
            span(*scale_s.buffer, (scale_s.offset + q_rows[r]) * sizeof(float), sizeof(float));
            span(*s_s.buffer, (s_s.offset + size_mul(from[r], width)) * sizeof(float), width * sizeof(float));
            span(*v_s.buffer, (v_s.offset + size_mul(from[r], width)) * sizeof(float), width * sizeof(float));
            const float *qr = q + size_t(q_rows[r]) * width, *sr = sv + size_t(from[r]) * width, *vr = v + size_t(from[r]) * width, g = scale[q_rows[r]];
            for (size_t i = 0; i < width; ++i) y[i] = vr[i] / (1.0f + std::exp(-(qr[i] + sr[i] + bias[i]))) * g;
        }
    }

    void matmul_at_ids(Slice out_s, CSlice x_s, CSlice w_s, size_t w_stride, WeightView head, size_t width, size_t nrows, CSlice ids_s, size_t groups, size_t k,
                       size_t per, CSlice add_s, size_t add_stride) override {
        if (!width || !k || !per || per > k || (w_stride && w_stride < width)) throw std::runtime_error("backend: invalid grouped row dot dimensions");
        if (!groups) return;
        validate_float_slice(out_s, size_mul(size_mul(groups, k), k));
        validate_float_slice(x_s, size_mul(size_mul(groups, per), width));
        validate_float_slice(w_s, size_mul(groups - 1, w_stride) + width);
        validate_float_slice(ids_s, size_mul(groups, k));
        if (add_s.buffer) validate_float_slice(add_s, size_mul(groups - 1, add_stride) + nrows);
        float* out = at(out_s);
        const float *x = at(x_s), *w0 = at(w_s), *ids = at(ids_s), *add = add_s.buffer ? at(add_s) : nullptr;
        std::vector<float> rows(size_mul(size_mul(groups, k), width));
        std::vector<uint32_t> picked(groups * k);
        for (size_t i = 0; i < groups * k; ++i) picked[i] = u32_at(ids, i);
        embed_rows(rows.data(), head, width, nrows, picked.data(), groups * k);
        spread(groups, [&](size_t g) {
            const float* w = w0 + g * w_stride;
            for (size_t j = 0; j < per; ++j)
                for (size_t c = 0; c < k; ++c) {
                    const float* xr = x + (g * per + j) * width;
                    const float* hr = rows.data() + (g * k + c) * width;
                    const uint32_t id = picked[g * k + c];
                    double sum = 0.0;
                    for (size_t e = 0; e < width; ++e) sum += double(xr[e]) * double(w[e]) * double(hr[e]);
                    if (add && id < nrows) sum += double(add[g * add_stride + id]);
                    out[(g * k + j) * k + c] = id < nrows ? float(sum) : -std::numeric_limits<float>::infinity();
                }
        });
    }

    void tap_weighted_rows(Slice dst_s, CSlice src_s, size_t width, const uint32_t* idx, size_t rows, size_t taps, CSlice base_s, CSlice coeff_s, size_t coeff_stride,
                           size_t group, bool accumulate) override {
        if (!width || !taps || !group || width % group || coeff_stride < taps * (width / group)) throw std::runtime_error("backend: invalid tap weighted rows dimensions");
        if (!rows) return;
        if (!idx) throw std::runtime_error("backend: tap weighted rows without their taps' rows");
        validate_float_slice(dst_s, size_mul(rows, width));
        validate_float_slice(base_s, size_mul(taps, width));
        validate_float_slice(coeff_s, size_mul(rows - 1, coeff_stride) + taps * (width / group));
        size_t src_rows = 0;
        for (size_t i = 0; i < rows * taps; ++i)
            if (idx[i] != UINT32_MAX) src_rows = std::max(src_rows, size_t(idx[i]) + 1);
        if (src_rows) validate_float_slice(src_s, size_mul(src_rows, width));
        if (src_rows && dst_s.buffer == src_s.buffer && dst_s.offset < src_s.offset + src_rows * width && src_s.offset < dst_s.offset + rows * width)
            throw std::runtime_error("backend: tap weighted rows into their own source");
        float* dst = at(dst_s);
        const float *src = src_rows ? at(src_s) : nullptr, *base = at(base_s), *coeff = at(coeff_s);
        const size_t G = width / group;
        // The taps sum in order before the row adds into dst, as the convolution's own output then a residual add would.
        spread(rows, [&](size_t r) {
            float* y = dst + r * width;
            const uint32_t* from = idx + r * taps;
            const float* a = coeff + r * coeff_stride;
            for (size_t c = 0; c < width; ++c) {
                float sum = 0.0f;
                for (size_t t = 0; t < taps; ++t)
                    if (from[t] != UINT32_MAX) sum += (base[t * width + c] + a[t * G + c / group]) * src[size_t(from[t]) * width + c];
                y[c] = accumulate ? y[c] + sum : sum;
            }
        });
    }

    void chain_pick(Slice next_s, CSlice score_s, CSlice cand_s, size_t seqs, size_t steps, size_t k) override {
        if (!k) throw std::runtime_error("backend: a chain over no candidates");
        if (!seqs || !steps) return;
        validate_float_slice(next_s, size_mul(steps, seqs));
        validate_float_slice(score_s, size_mul(size_mul(steps, seqs), size_mul(k, k)));
        validate_float_slice(cand_s, size_mul(size_mul(steps, seqs), k));
        float* next = at(next_s);
        const float *score = at(score_s), *cand = at(cand_s);
        // Only the rows the walk reads are refused over a NaN; a step's other rows may never have been scored.
        const auto best = [&](const float* row) {
            refuse_nan(row, k, "a chain pick");
            size_t j = 0;
            for (size_t c = 1; c < k; ++c)
                if (row[c] > row[j]) j = c;
            return j;
        };
        for (size_t i = 0; i < seqs; ++i) {
            size_t j = best(score + i * k * k);
            for (size_t t = 0; t < steps; ++t) {
                put_u32(next, t * seqs + i, u32_at(cand, (t * seqs + i) * k + j));
                if (t + 1 < steps) j = best(score + ((t + 1) * seqs + i) * k * k + j * k);
            }
        }
    }

    void topk_rows(Slice ids_s, CSlice scores_s, CSlice lens_s, size_t rows, size_t n, size_t k, uint32_t offset) override {
        if (k > n || n >= UINT32_MAX || size_t(offset) + n >= UINT32_MAX) throw std::runtime_error("backend: invalid top-k rows dimensions");
        if (!rows) return;
        const size_t sn = size_mul(rows, n), idn = size_mul(rows, k);
        validate_float_slice(ids_s, idn);
        validate_float_slice(scores_s, sn);
        validate_float_slice(lens_s, rows);
        const CSlice ids_c = ids_s;
        if (overlaps(ids_c, idn, scores_s, sn) || overlaps(ids_c, idn, lens_s, rows)) throw std::runtime_error("backend: top-k rows output must be disjoint from its inputs");
        const float* scores = at(scores_s);
        const float* lens = at(lens_s);
        refuse_nan(scores, sn, "top-k rows");
        float* ids = at(ids_s);
        spread(rows, [&](size_t r) {
            thread_local std::vector<std::pair<float, uint32_t>> heap;
            best_k(heap, scores + r * n, n, k);
            const uint32_t len = u32_at(lens, r);
            for (size_t i = 0; i < k; ++i) put_u32(ids, r * k + i, heap[i].second < len ? heap[i].second + offset : UINT32_MAX);
        });
    }

    void candidate_blocks(Slice blocks_s, CSlice scores_s, CSlice lens_s, size_t rows, size_t n, size_t block_size, size_t k) override {
        if (!block_size || !n || n >= UINT32_MAX) throw std::runtime_error("backend: invalid candidate block dimensions");
        if (!rows) return;
        const size_t sn = size_mul(rows, n), bn = size_mul(rows, k), blocks_n = (n + block_size - 1) / block_size, picks = std::min(k, blocks_n);
        validate_float_slice(blocks_s, bn);
        validate_float_slice(scores_s, sn);
        validate_float_slice(lens_s, rows);
        const CSlice blocks_c = blocks_s;
        if (overlaps(blocks_c, bn, scores_s, sn) || overlaps(blocks_c, bn, lens_s, rows)) throw std::runtime_error("backend: candidate blocks output must be disjoint from its inputs");
        const float* scores = at(scores_s);
        const float* lens = at(lens_s);
        refuse_nan(scores, sn, "candidate blocks");
        float* blocks = at(blocks_s);
        spread(rows, [&](size_t r) {
            thread_local std::vector<float> best;
            thread_local std::vector<std::pair<float, uint32_t>> heap;
            best.assign(blocks_n, -std::numeric_limits<float>::infinity());
            const float* s = scores + r * n;
            for (size_t i = 0; i < n; ++i) best[i / block_size] = std::fmax(best[i / block_size], s[i]);
            const uint32_t len = u32_at(lens, r);
            if (len && (len - 1) / block_size < blocks_n) best[(len - 1) / block_size] = std::numeric_limits<float>::infinity();
            best_k(heap, best.data(), blocks_n, picks);
            size_t kept = 0;
            for (const std::pair<float, uint32_t>& pick : heap)
                if (pick.first > -std::numeric_limits<float>::infinity()) put_u32(blocks, r * k + kept++, pick.second);
            for (; kept < k; ++kept) put_u32(blocks, r * k + kept, UINT32_MAX);
        });
    }

    void compress_pool(Slice out_s, CSlice kv_s, CSlice score_s, CSlice w_s, size_t groups, size_t ratio, size_t dim, float eps) override {
        if (!ratio || !dim || !std::isfinite(eps) || eps <= 0.0f) throw std::runtime_error("backend: invalid compressor pooling dimensions or epsilon");
        if (!groups) return;
        const size_t on = size_mul(groups, dim), in = size_mul(size_mul(groups, ratio), dim);
        validate_float_slice(out_s, on);
        validate_float_slice(kv_s, in);
        validate_float_slice(score_s, in);
        validate_float_slice(w_s, dim);
        const CSlice out_c = out_s;
        if (overlaps(out_c, on, kv_s, in) || overlaps(out_c, on, score_s, in) || overlaps(out_c, on, w_s, dim))
            throw std::runtime_error("backend: compressor pooling output must be disjoint from its inputs");
        float* out = at(out_s);
        const float* kv = at(kv_s);
        const float* score = at(score_s);
        const float* w = at(w_s);
        spread(groups, [&](size_t g) {
            float* o = out + g * dim;
            const float* kg = kv + g * ratio * dim;
            const float* sg = score + g * ratio * dim;
            for (size_t d = 0; d < dim; ++d) {
                float peak = -std::numeric_limits<float>::infinity();
                for (size_t i = 0; i < ratio; ++i) peak = std::fmax(peak, sg[i * dim + d]);
                float sum = 0.0f;
                for (size_t i = 0; i < ratio; ++i) sum += std::exp(sg[i * dim + d] - peak);
                float acc = 0.0f;
                for (size_t i = 0; i < ratio; ++i) acc = std::fma(kg[i * dim + d], std::exp(sg[i * dim + d] - peak) / sum, acc);
                o[d] = acc;
            }
            rms_norm_raw(o, o, w, dim, eps);
        });
    }

    void indexer_scores(Slice out_s, CSlice q_s, size_t layer, const KVView* views, size_t n_views, CSlice w_s, float w_scale, size_t heads, size_t dim,
                        ModelFormat key_format, size_t n, CSlice blocks_s, size_t block_k, size_t block_size, IndexForm form = IndexForm::weighted_relu) override {
        if (form == IndexForm::raw_blocks) {
            if (w_s.buffer || blocks_s.buffer || block_k || key_format != ModelFormat::f32) throw std::runtime_error("backend: raw index scores take no weights, candidate blocks or key format but f32");
            raw_index_scores(out_s, q_s, layer, views, n_views, heads, dim, n, block_size);
            return;
        }
        if (!heads || !dim || n >= UINT32_MAX || (blocks_s.buffer && !block_size) || !std::isfinite(w_scale))
            throw std::runtime_error("backend: invalid index score dimensions");
        size_t rows = 0;
        for (size_t vi = 0; vi < n_views && views; ++vi) rows = size_add(rows, views[vi].nq);
        if (!rows) return;
        const size_t key_words = format_words(key_format, dim);
        const PooledRows pooled = pooled_rows(layer, views, n_views, rows, key_words, "index scores");
        const size_t on = size_mul(rows, n), qn = size_mul(rows, size_mul(heads, dim)), wn = size_mul(rows, heads);
        const size_t bn = blocks_s.buffer ? size_mul(rows, block_k) : 0;
        validate_float_slice(out_s, on);
        validate_float_slice(q_s, qn);
        validate_float_slice(w_s, wn);
        if (bn) validate_float_slice(blocks_s, bn);
        const CSlice out_c = out_s;
        if (overlaps(out_c, on, q_s, qn) || overlaps(out_c, on, w_s, wn) || (bn && overlaps(out_c, on, blocks_s, bn)))
            throw std::runtime_error("backend: index scores output must be disjoint from its inputs");
        for (size_t r = 0; r < rows; ++r)
            if ((pooled.position[r] + 1) / static_cast<const CpuKVStorage*>(pooled.view[r]->storage)->auxiliary_pool(layer) > n)
                throw std::runtime_error("backend: index scores narrower than a row's groups");
        float* out = at(out_s);
        const float* q = at(q_s);
        const float* w = at(w_s);
        const float* blocks = bn ? at(blocks_s) : nullptr;
        spread(rows, [&](size_t r) {
            const CpuKVStorage& storage = *static_cast<const CpuKVStorage*>(pooled.view[r]->storage);
            const size_t pool = storage.auxiliary_pool(layer), len = (pooled.position[r] + 1) / pool, key_at = storage.auxiliary_pool_width(layer) - key_words;
            const size_t first = pooled.view[r]->first;
            float* o = out + r * n;
            thread_local std::vector<float> scaled, decoded;
            scaled.resize(heads);
            decoded.resize(dim);
            for (size_t h = 0; h < heads; ++h) scaled[h] = w[r * heads + h] * w_scale;
            for (size_t t = 0; t < n; ++t) {
                bool reached = t < len && t * pool >= first;
                if (reached && blocks) {
                    reached = false;
                    for (size_t b = 0; b < block_k && !reached; ++b) reached = u32_at(blocks, r * block_k + b) == t / block_size;
                }
                if (!reached) {
                    o[t] = -std::numeric_limits<float>::infinity();
                    continue;
                }
                const float* kt = stored_row(storage.pooled_row(layer, *pooled.view[r], t) + key_at, dim, key_format, decoded.data());
                float sum = 0.0f;
                for (size_t h = 0; h < heads; ++h) {
                    const float* qh = q + (r * heads + h) * dim;
                    float dot = 0.0f;
                    for (size_t d = 0; d < dim; ++d) dot = std::fma(qh[d], kt[d], dot);
                    sum = std::fma(std::fmax(dot, 0.0f), scaled[h], sum);
                }
                o[t] = sum;
            }
        });
    }

    // IndexForm::raw_blocks, a task a row and block: each key row is read once for every head, and a NaN dot makes its block's score NaN, as candidate_blocks then refuses.
    void raw_index_scores(Slice out_s, CSlice q_s, size_t layer, const KVView* views, size_t n_views, size_t heads, size_t dim, size_t n, size_t block_size) {
        if (!heads || !dim || !block_size || n >= UINT32_MAX) throw std::runtime_error("backend: invalid index score dimensions");
        if (!views && n_views) throw std::runtime_error("backend: raw index scores without views");
        std::vector<const KVView*> view;
        std::vector<size_t> position;
        for (size_t vi = 0; vi < n_views; ++vi) {
            CpuKVStorage& storage = storage_of(views[vi]);
            storage.check_view(views[vi], layer, false);
            if (storage.auxiliary_width(layer) != dim) throw std::runtime_error("backend: raw index scores read auxiliary rows its layer does not keep at their width");
            if (views[vi].nq && (size_add(views[vi].length, views[vi].nq) + block_size - 1) / block_size > n)
                throw std::runtime_error("backend: raw index scores narrower than a row's blocks");
            for (size_t i = 0; i < views[vi].nq; ++i) {
                view.push_back(&views[vi]);
                position.push_back(views[vi].length + i);
            }
        }
        const size_t rows = view.size();
        if (!rows) return;
        const size_t on = size_mul(rows, size_mul(heads, n)), qn = size_mul(rows, size_mul(heads, dim));
        validate_float_slice(out_s, on);
        validate_float_slice(q_s, qn);
        if (overlaps(CSlice(out_s), on, q_s, qn)) throw std::runtime_error("backend: index scores output must be disjoint from its inputs");
        float* out = at(out_s);
        const float* q = at(q_s);
        spread(size_mul(rows, n), [&](size_t i) {
            const size_t r = i / n, b = i % n, first = b * block_size, len = position[r] + 1;
            float* o = out + r * heads * n + b;
            if (first >= len) {
                for (size_t h = 0; h < heads; ++h) o[h * n] = -std::numeric_limits<float>::infinity();
                return;
            }
            const CpuKVStorage& storage = *static_cast<const CpuKVStorage*>(view[r]->storage);
            thread_local std::vector<float> best;
            best.assign(heads, -std::numeric_limits<float>::infinity());
            for (size_t t = first; t < std::min(first + block_size, len); ++t) {
                const float* kt = storage.auxiliary_row(layer, *view[r], t);
                for (size_t h = 0; h < heads; ++h) {
                    const float* qh = q + (r * heads + h) * dim;
                    float dot = 0.0f;
                    for (size_t d = 0; d < dim; ++d) dot = std::fma(qh[d], kt[d], dot);
                    if (std::isnan(dot) || dot > best[h]) best[h] = std::isnan(best[h]) ? best[h] : dot;
                }
            }
            for (size_t h = 0; h < heads; ++h) o[h * n] = best[h];
        });
    }

    void pool_write(size_t layer, const KVView* views, size_t n_views, CSlice rows_s) override {
        if (!n_views) return;
        if (!views) throw std::runtime_error("backend: pooled rows written without views");
        size_t groups = 0, width = 0;
        for (size_t vi = 0; vi < n_views; ++vi) {
            CpuKVStorage& storage = storage_of(views[vi]);
            storage.check_view(views[vi], layer, true);
            const size_t tokens = storage.auxiliary_pool(layer);
            if (!tokens || (vi && storage.auxiliary_pool_width(layer) != width))
                throw std::runtime_error("backend: pooled rows written to a layer that keeps none of their width");
            width = storage.auxiliary_pool_width(layer);
            groups = size_add(groups, size_add(views[vi].length, views[vi].nq) / tokens - views[vi].length / tokens);
        }
        if (!groups) return;
        validate_float_slice(rows_s, size_mul(groups, width));
        const float* src = at(rows_s);
        for (size_t vi = 0; vi < n_views; ++vi) {
            const CpuKVStorage& storage = storage_of(views[vi]);
            const size_t tokens = storage.auxiliary_pool(layer), end = size_add(views[vi].length, views[vi].nq) / tokens;
            for (size_t g = views[vi].length / tokens; g < end; ++g, src += width) std::memcpy(storage.pooled_row(layer, views[vi], g), src, width * sizeof(float));
        }
    }

    void signed_sqrt_gate(Slice dst_s, CSlice key_s, CSlice query_s, CSlice value_s,
                          size_t rows, size_t groups, size_t dim, RowRuns = {}, ZeroSign zero = ZeroSign::none) override {
        if (!groups || !dim) throw std::runtime_error("backend: invalid signed square-root gate dimensions");
        if (!rows) return;
        const size_t width = size_mul(groups, dim), grouped_count = size_mul(rows, width);
        const size_t value_count = size_mul(rows, dim);
        validate_float_slice(dst_s, grouped_count);
        validate_float_slice(key_s, grouped_count);
        validate_float_slice(query_s, grouped_count);
        validate_float_slice(value_s, value_count);
        const CSlice dst = dst_s;
        if (overlaps(dst, grouped_count, key_s, grouped_count) ||
            overlaps(dst, grouped_count, query_s, grouped_count) ||
            overlaps(dst, grouped_count, value_s, value_count))
            throw std::runtime_error("backend: signed square-root gate output must be disjoint from its inputs");
        float* out = at(dst_s);
        const float* key = at(key_s);
        const float* query = at(query_s);
        const float* value = at(value_s);
        const float sqrt_dim = std::sqrt(float(dim));
        spread(rows, [&](size_t r) {
            for (size_t g = 0; g < groups; ++g) {
                const size_t offset = r * width + g * dim;
                const float score = dot_raw<8>(key + offset, query + offset, dim) / sqrt_dim;
                const float magnitude = std::max(std::fabs(score), 1e-6f);
                const float at_zero = zero == ZeroSign::kept ? std::copysign(1.0f, score) : 0.0f;
                const float sign = score > 0.0f ? 1.0f : score < 0.0f ? -1.0f : score == 0.0f ? at_zero : score;
                const float gate = sigmoid_of(sign * std::sqrt(magnitude));
                for (size_t d = 0; d < dim; ++d) out[offset + d] = value[r * dim + d] * gate;
            }
        });
    }

    void gated_rms_norm(Slice dst_s, CSlice x_s, CSlice z_s, CSlice w_s, size_t rows, size_t heads, size_t dim, float eps,
                        RowRuns = {}, NormGate gate = NormGate::silu) override {
        if (!heads || !dim) throw std::runtime_error("backend: invalid gated norm dimensions");
        const size_t bytes = size_mul(size_mul(size_mul(rows, heads), dim), sizeof(float));
        span(*dst_s.buffer, dst_s.offset * sizeof(float), bytes);
        span(*x_s.buffer, x_s.offset * sizeof(float), bytes);
        span(*z_s.buffer, z_s.offset * sizeof(float), bytes);
        span(*w_s.buffer, w_s.offset * sizeof(float), size_mul(gate == NormGate::silu_first ? heads : 1, dim) * sizeof(float));
        if (!rows) return;
        float* dst = at(dst_s);
        const float* x = at(x_s);
        const float* z = at(z_s);
        const float* w = at(w_s);
        spread(rows, [&](size_t r) {
            for (size_t h = 0; h < heads; ++h) {
                const size_t o = (r * heads + h) * dim;
                if (gate == NormGate::silu_first) {
                    for (size_t i = 0; i < dim; ++i) dst[o + i] = x[o + i] * silu_of(z[o + i]);
                    rms_norm_raw(dst + o, dst + o, w + h * dim, dim, eps);
                    continue;
                }
                rms_norm_raw(dst + o, x + o, w, dim, eps);
                if (gate == NormGate::silu) {
                    for (size_t i = 0; i < dim; ++i) dst[o + i] = dst[o + i] * silu_of(z[o + i]);
                } else {
                    for (size_t i = 0; i < dim; ++i) dst[o + i] = dst[o + i] * sigmoid_of(z[o + i]);
                }
            }
        });
    }

    void sigmoid_mul(Slice dst_s, CSlice x_s, CSlice gate_s, size_t rows, size_t heads, size_t dim,
                     size_t gate_stride, size_t gate_head_stride, RowRuns = {}) override {
        if (!heads || !dim) throw std::runtime_error("backend: invalid sigmoid gate dimensions");
        if (!rows) return;
        const size_t width = size_mul(heads, dim), bytes = size_mul(size_mul(rows, width), sizeof(float));
        span(*dst_s.buffer, dst_s.offset * sizeof(float), bytes);
        span(*x_s.buffer, x_s.offset * sizeof(float), bytes);
        const size_t last = size_add(size_add(size_mul(rows - 1, gate_stride), size_mul(heads - 1, gate_head_stride)), dim);
        span(*gate_s.buffer, gate_s.offset * sizeof(float), size_mul(last, sizeof(float)));
        float* dst = at(dst_s);
        const float* x = at(x_s);
        const float* gate = at(gate_s);
        spread(rows, [&](size_t r) {
            for (size_t h = 0; h < heads; ++h) {
                const float* g = gate + r * gate_stride + h * gate_head_stride;
                const size_t o = r * width + h * dim;
                for (size_t d = 0; d < dim; ++d) dst[o + d] = sigmoid_gate(x[o + d], g[d]);
            }
        });
    }

    void tanh_gate_add(Slice dst_s, CSlice x_s, CSlice y_s, CSlice gate_s, size_t rows, size_t heads, size_t dim, size_t gate_stride) override {
        if (!heads || !dim || gate_stride < heads) throw std::runtime_error("backend: invalid tanh gate dimensions");
        if (!rows) return;
        const size_t width = size_mul(heads, dim), bytes = size_mul(size_mul(rows, width), sizeof(float));
        span(*dst_s.buffer, dst_s.offset * sizeof(float), bytes);
        span(*x_s.buffer, x_s.offset * sizeof(float), bytes);
        span(*y_s.buffer, y_s.offset * sizeof(float), bytes);
        span(*gate_s.buffer, gate_s.offset * sizeof(float), size_mul(size_add(size_mul(rows - 1, gate_stride), heads), sizeof(float)));
        float* dst = at(dst_s);
        const float* x = at(x_s);
        const float* y = at(y_s);
        const float* gate = at(gate_s);
        spread(rows, [&](size_t r) {
            for (size_t h = 0; h < heads; ++h) {
                const float t = tanh_exact(gate[r * gate_stride + h]);
                const size_t o = r * width + h * dim;
                for (size_t d = 0; d < dim; ++d) dst[o + d] = x[o + d] + t * y[o + d];
            }
        });
    }

    // Norms and dots in double; each product rounds to float in the reference's order, scale, then the clip, then the row's scale.
    void l2_clip(std::initializer_list<ClipRows> items, size_t rows, RowRuns = {}) override {
        if (items.size() > kClipItems) throw std::runtime_error("backend: invalid l2 clip dimensions");
        for (const ClipRows& item : items) {
            const size_t width = size_mul(item.heads, item.dim);
            if (!item.heads || !item.dim || item.stride < width) throw std::runtime_error("backend: invalid l2 clip dimensions");
        }
        if (!rows) return;
        for (const ClipRows& item : items) clip_rows(item, rows);
    }
    void clip_rows(const ClipRows& item, size_t rows) {
        const size_t heads = item.heads, dim = item.dim, stride = item.stride, width = size_mul(heads, dim);
        const float threshold = item.threshold;
        span(*item.x.buffer, item.x.offset * sizeof(float), size_mul(size_add(size_mul(rows - 1, stride), width), sizeof(float)));
        if (item.scale.buffer) span(*item.scale.buffer, item.scale.offset * sizeof(float), size_mul(width, sizeof(float)));
        if (item.row_scale.buffer) span(*item.row_scale.buffer, item.row_scale.offset * sizeof(float), size_mul(rows, sizeof(float)));
        float* x = at(item.x);
        const float* scale = item.scale.buffer ? at(item.scale) : nullptr;
        const float* row_scale = item.row_scale.buffer ? at(item.row_scale) : nullptr;
        spread(rows, [&](size_t r) {
            for (size_t h = 0; h < heads; ++h) {
                float* v = x + r * stride + h * dim;
                if (scale)
                    for (size_t d = 0; d < dim; ++d) v[d] *= scale[h * dim + d];
                double ss = 0.0;
                for (size_t d = 0; d < dim; ++d) ss += double(v[d]) * double(v[d]);
                const float c = std::min(1.0f, threshold / (float(std::sqrt(ss)) + 1e-6f));
                for (size_t d = 0; d < dim; ++d) v[d] *= c;
                if (row_scale)
                    for (size_t d = 0; d < dim; ++d) v[d] *= row_scale[r];
            }
        });
    }

    // Each mix in turn, per row: each item's inverse RMS, then per query the softmax over the items' scaled dots and the weighted sum of the normed items, in double.
    void query_mix(std::initializer_list<QueryMixRows> items, size_t rows, size_t dim, size_t stride, float eps, RowRuns = {}) override {
        if (!items.size() || items.size() > kQueryMixItems) throw std::runtime_error("backend: invalid query mix dimensions");
        for (const QueryMixRows& it : items) {
            if (it.norm[0].buffer && (it.nq > kQueryMixNorms || !it.norm[it.nq - 1].buffer)) throw std::runtime_error("backend: a normed query mix without a norm for each query");
            mix_queries(it.out, it.src, it.queries, rows, it.n, it.nq, dim, stride, eps);
            for (size_t q = 0; it.norm[0].buffer && q < it.nq; ++q)
                rms_norm_rows(Slice{it.out.buffer, it.out.offset + q * dim}, Slice{it.out.buffer, it.out.offset + q * dim}, it.norm[q], rows, dim, it.nq * dim, it.norm_eps, {});
        }
    }
    void mix_queries(Slice out_s, CSlice src_s, CSlice q_s, size_t rows, size_t n, size_t nq, size_t dim, size_t stride, float eps) {
        constexpr size_t kItems = 16;
        if (!n || n > kItems || !nq || !dim || stride < size_mul(n, dim)) throw std::runtime_error("backend: invalid query mix dimensions");
        if (!rows) return;
        span(*out_s.buffer, out_s.offset * sizeof(float), size_mul(size_mul(rows, size_mul(nq, dim)), sizeof(float)));
        span(*src_s.buffer, src_s.offset * sizeof(float), size_mul(size_add(size_mul(rows - 1, stride), size_mul(n, dim)), sizeof(float)));
        span(*q_s.buffer, q_s.offset * sizeof(float), size_mul(size_mul(nq, dim), sizeof(float)));
        float* out = at(out_s);
        const float* src = at(src_s);
        const float* queries = at(q_s);
        const double root = std::sqrt(double(dim));
        spread(rows, [&](size_t r) {
            const float* row = src + r * stride;
            float inv[kItems];
            for (size_t i = 0; i < n; ++i) {
                double ss = 0.0;
                for (size_t d = 0; d < dim; ++d) ss += double(row[i * dim + d]) * double(row[i * dim + d]);
                inv[i] = float(1.0 / std::sqrt(ss / double(dim) + double(eps)));
            }
            for (size_t q = 0; q < nq; ++q) {
                const float* qv = queries + q * dim;
                double p[kItems], top = -std::numeric_limits<double>::infinity(), total = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    double dot = 0.0;
                    for (size_t d = 0; d < dim; ++d) dot += double(qv[d]) * double(row[i * dim + d] * inv[i]);
                    p[i] = dot / root;
                    top = std::max(top, p[i]);
                }
                for (size_t i = 0; i < n; ++i) total += (p[i] = std::exp(p[i] - top));
                float* o = out + (r * nq + q) * dim;
                for (size_t d = 0; d < dim; ++d) {
                    double acc = 0.0;
                    for (size_t i = 0; i < n; ++i) acc += p[i] * double(row[i * dim + d] * inv[i]);
                    o[d] = float(acc / total);
                }
            }
        });
    }

    void tanh_gate_mix(std::initializer_list<GateMixItem> items, size_t rows, size_t width, size_t out_stride, size_t h_stride, size_t m_stride, RowRuns runs = {},
                       float eps = 0.0f) override {
        if (!width || out_stride < width || h_stride < width || m_stride < width) throw std::runtime_error("backend: invalid gate mix dimensions");
        if (!rows) return;
        gate_downs(items, rows, width, eps, runs);
        gate_products(items, rows, runs);
        for (const GateMixItem& it : items) gate_mix(it.out, it.h, it.m, it.f, it.g, rows, width, out_stride, h_stride, m_stride, it.form, runs, it.norm, eps);
    }
    void gate_mix(Slice out_s, CSlice h_s, CSlice m_s, CSlice f_s, CSlice g_s, size_t rows, size_t width, size_t out_stride, size_t h_stride, size_t m_stride, MixForm form,
                  RowRuns runs, CSlice norm, float eps) {
        const bool lerp = form == MixForm::sigmoid_lerp;
        const auto strided = [&](size_t stride) { return size_mul(size_add(size_mul(rows - 1, stride), width), sizeof(float)); };
        const size_t packed = size_mul(size_mul(rows, width), sizeof(float));
        span(*out_s.buffer, out_s.offset * sizeof(float), strided(out_stride));
        span(*h_s.buffer, h_s.offset * sizeof(float), strided(h_stride));
        span(*m_s.buffer, m_s.offset * sizeof(float), strided(m_stride));
        span(*f_s.buffer, f_s.offset * sizeof(float), packed);
        if (!lerp) span(*g_s.buffer, g_s.offset * sizeof(float), packed);
        float* out = at(out_s);
        const float *h = at(h_s), *m = at(m_s), *f = at(f_s), *g = lerp ? nullptr : at(g_s);
        spread(rows, [&](size_t r) {
            for (size_t d = 0; d < width; ++d) {
                const size_t i = r * width + d;
                // The interpolation rounds as the pin graph does: the difference, its product with the gate, then the sum.
                if (lerp) out[r * out_stride + d] = m[r * m_stride + d] + sigmoid_of(f[i]) * (h[r * h_stride + d] - m[r * m_stride + d]);
                else out[r * out_stride + d] = (1.0f - std::tanh(f[i])) * h[r * h_stride + d] + std::tanh(g[i]) * m[r * m_stride + d];
            }
        });
        if (norm.buffer) rms_norm_rows(out_s, out_s, norm, rows, width, out_stride, eps, runs);
    }

    void copy_rows(Slice dst_s, size_t dst_stride, CSlice src_s, size_t src_stride, size_t rows, size_t width, bool add) override {
        if (!width || dst_stride < width || src_stride < width) throw std::runtime_error("backend: invalid row copy dimensions");
        if (!rows) return;
        span(*dst_s.buffer, dst_s.offset * sizeof(float), size_mul(size_add(size_mul(rows - 1, dst_stride), width), sizeof(float)));
        span(*src_s.buffer, src_s.offset * sizeof(float), size_mul(size_add(size_mul(rows - 1, src_stride), width), sizeof(float)));
        float* dst = at(dst_s);
        const float* src = at(src_s);
        spread(rows, [&](size_t r) {
            float* d = dst + r * dst_stride;
            const float* s = src + r * src_stride;
            if (add)
                for (size_t i = 0; i < width; ++i) d[i] += s[i];
            else
                std::memmove(d, s, width * sizeof(float));
        });
    }

    ConvDone depthwise_conv_items(const ConvRows* items, size_t n, size_t layer, const StateView* views, size_t n_views, const ConvKv*) override {
        conv_products(items, n, check_state_views(views, n_views, layer));
        for (size_t i = 0; i < n; ++i) conv_one(items[i].out, items[i].x, items[i].conv, layer, views, n_views);
        return ConvDone::none;
    }
    // One task per view and block of channels: a ring carried to dst, the (taps - 1) * dilation history rows loaded into a local window before any write, then the rows in order, so out may be x.
    // A tap's product order is the oldest tap first and an fma toward the current one, zero samples included.
    void conv_one(Slice out_s, CSlice x_s, const DepthwiseConv& a, size_t layer, const StateView* views, size_t n_views) {
        const size_t C = a.channels, T = a.taps;
        const bool dynamic = a.dyn.buffer != nullptr, ring = a.history == ConvHistory::ring, given = a.residual_from == ConvResidual::given;
        if (!C || !T || !a.dilation || !(a.divisor > 0.0f) || !std::isfinite(a.divisor) || given != (a.residual.buffer != nullptr) ||
            (dynamic && (!a.dyn_heads || C % a.dyn_heads || a.dyn_stride < size_mul(a.dyn_heads, T))))
            throw std::runtime_error("backend: invalid depthwise convolution dimensions");
        const size_t H = size_mul(T - 1, a.dilation);
        if (ring && (!a.ring_rows || a.ring_rows < H)) throw std::runtime_error("backend: depthwise convolution ring shorter than its history");
        const size_t rows = check_state_views(views, n_views, layer);
        if (!rows) return;
        const size_t count = size_mul(rows, C), wcount = size_mul(C, T);
        const size_t dcount = dynamic ? size_add(size_mul(rows - 1, a.dyn_stride), size_mul(a.dyn_heads, T)) : 0;
        const size_t os = a.out_stride ? a.out_stride : C, oext = size_add(size_mul(rows - 1, os), C);
        const bool strided = os != C || a.accumulate;
        if (os < C) throw std::runtime_error("backend: depthwise convolution output rows overlap");
        validate_float_slice(out_s, oext);
        validate_float_slice(x_s, count);
        validate_float_slice(a.w, wcount);
        if (given) validate_float_slice(a.residual, count);
        if (dynamic) validate_float_slice(a.dyn, dcount);
        const CSlice outc = out_s;
        if ((overlaps(outc, oext, x_s, count) && (strided || !same_slice(outc, count, x_s, count))) ||
            (given && overlaps(outc, oext, a.residual, count) && (strided || !same_slice(outc, count, a.residual, count))))
            throw std::runtime_error("backend: depthwise convolution output must be disjoint or exactly its input or residual");
        if (overlaps(outc, oext, a.w, wcount) || (dynamic && overlaps(outc, oext, a.dyn, dcount)))
            throw std::runtime_error("backend: depthwise convolution output overlaps its taps");
        std::vector<size_t> first(n_views);
        for (size_t i = 0; i < n_views; ++i) {
            if (i) first[i] = first[i - 1] + views[i - 1].nq;
            StateStorage& storage = *views[i].storage;
            const size_t base = ring ? a.ring_offset : storage.shape().slot_floats();
            if (storage.slot_floats(layer) < size_add(base, size_mul(ring ? a.ring_rows : H, C)))
                throw std::runtime_error("backend: depthwise convolution history outside the state slot");
            Buffer& state = storage.layer(layer);
            if (!dynamic_cast<CpuBuffer*>(&state)) throw std::runtime_error("backend: state storage does not belong to the CPU backend");
            span(state, 0, size_mul(storage.slots(), storage.slot_bytes(layer)));
            const CSlice state_slice{&state, 0};
            const size_t state_count = state.size() / sizeof(float);
            if (overlaps(state_slice, state_count, outc, oext) || overlaps(state_slice, state_count, x_s, count) || overlaps(state_slice, state_count, a.w, wcount) ||
                (given && overlaps(state_slice, state_count, a.residual, count)) || (dynamic && overlaps(state_slice, state_count, a.dyn, dcount)))
                throw std::runtime_error("backend: depthwise convolution operands overlap the state layer");
        }
        const float* x = at(x_s);
        const float* w = at(a.w);
        const float* dyn = dynamic ? at(a.dyn) : nullptr;
        const float* residual = given ? at(a.residual) : nullptr;
        float* out = at(out_s);
        const size_t block = 64, blocks = (C + block - 1) / block, group = dynamic ? C / a.dyn_heads : C, R = a.ring_rows, dil = a.dilation;
        spread(size_mul(n_views, blocks), [&](size_t t) {
            const StateView& v = views[t / blocks];
            const size_t c0 = (t % blocks) * block, B = std::min(block, C - c0);
            const size_t base = ring ? a.ring_offset : v.storage->shape().slot_floats();
            const float* src = state_slot(*v.storage, layer, v.src) + base;
            float* dst = state_slot(*v.storage, layer, v.dst) + base;
            if (ring && v.src != v.dst)
                for (size_t r = 0; r < R; ++r) std::copy(src + r * C + c0, src + r * C + c0 + B, dst + r * C + c0);
            // win holds position p's raw row at p % H; positions before 0 are never read.
            std::vector<float> win(size_mul(H, B)), zero(B);
            std::vector<const float*> tap_rows(T);
            for (size_t j = 1; j <= H && j <= v.length; ++j) {
                const size_t p = v.length - j;
                const float* row = ring ? dst + (p % R) * C : src + (H - j) * C;
                std::copy(row + c0, row + c0 + B, win.begin() + (p % H) * B);
            }
            for (size_t b = 0; b < v.nq; ++b) {
                const size_t g = first[t / blocks] + b, pos = v.length + b;
                const float* dr = dynamic ? dyn + g * a.dyn_stride : nullptr;
                const bool keep = ring && b + R >= v.nq;
                // Each tap's samples for the block: the current row, a window row, or zeros before position 0.
                for (size_t k = 0; k < T; ++k) {
                    const size_t lag = (T - 1 - k) * dil;
                    tap_rows[k] = !lag ? x + g * C + c0 : pos >= lag ? win.data() + ((pos - lag) % H) * B : zero.data();
                }
                for (size_t cc = 0; cc < B; ++cc) {
                    const size_t c = c0 + cc, index = g * C + c;
                    const float now = x[index];
                    const float* wc = w + c * T;
                    const float* dc = dynamic ? dr + (c / group) * T : nullptr;
                    float acc = 0.0f;
                    for (size_t k = 0; k < T; ++k) {
                        const float sample = tap_rows[k][cc];
                        const float wk = dynamic ? wc[k] + dc[T - 1 - k] : wc[k];
                        acc = k ? std::fma(wk, sample, acc) : wk * sample;
                    }
                    if (H) win[(pos % H) * B + cc] = now;
                    if (keep) dst[(pos % R) * C + c] = now;
                    const float y = a.act == ConvAct::silu ? silu_of(acc) : acc;
                    const float sum = a.residual_from == ConvResidual::input ? now + y : given ? residual[index] + y : y;
                    const float v = a.divisor == 1.0f ? sum : sum / a.divisor;
                    float& ov = out[g * os + c];
                    ov = a.accumulate ? ov + v : v;
                }
            }
            // A tail keeps the last H positions, oldest first, zero before position 0.
            if (!ring)
                for (size_t j = 0; j < H; ++j) {
                    const size_t total = v.length + v.nq;
                    float* row = dst + j * C + c0;
                    if (total >= H - j) std::copy(win.begin() + ((total - (H - j)) % H) * B, win.begin() + ((total - (H - j)) % H) * B + B, row);
                    else std::fill(row, row + B, 0.0f);
                }
        });
    }

    // One task per row and key-value head: its query heads' bias rows built from the table (R axpys), scores, a two-pass softmax with the sink, then the values; new rows are stored once every task is done.
    void attention_rel_sink(Slice out_s, Slice q_s, CSlice k_s, CSlice v_s, Slice rel_s, CSlice table_s, CSlice sink_s, size_t heads, size_t kv_heads, size_t D,
                            size_t R, size_t extent, size_t window, float scale, size_t layer, const StateView* rings, const KVView* pool, size_t n_views,
                            size_t ring_offset, size_t ring_rows, RowRuns = {}, const OutputGate& gate = {}, const RelClip& clip = {}) override {
        clip_rel(q_s, rel_s, heads, D, R, clip);
        if (!heads || !kv_heads || heads % kv_heads || !D || !R || !extent || !std::isfinite(scale) || bool(rings) == bool(pool) ||
            (rings && (!ring_rows || (window && ring_rows + 1 < window) || !window)))
            throw std::runtime_error("backend: invalid relative attention dimensions");
        const size_t KD = size_mul(kv_heads, D), HD = size_mul(heads, D), row_w = 2 * KD, rep = heads / kv_heads;
        size_t rows = 0;
        std::vector<size_t> first(n_views);
        if (rings) {
            rows = check_state_views(rings, n_views, layer);
            if (rows && rings[0].storage->slot_floats(layer) < size_add(ring_offset, size_mul(ring_rows, row_w)))
                throw std::runtime_error("backend: relative attention ring outside the state slot");
        } else {
            for (size_t i = 0; i < n_views; ++i) {
                CpuKVStorage& storage = storage_of(pool[i]);
                storage.check_view(pool[i], layer, true);
                if (storage.auxiliary_pool(layer) != 1 || storage.auxiliary_pool_width(layer) != row_w)
                    throw std::runtime_error("backend: relative attention over a pool that is not one [k|v] row a position");
                rows = size_add(rows, pool[i].nq);
            }
        }
        for (size_t i = 1; i < n_views; ++i) first[i] = first[i - 1] + (rings ? rings[i - 1].nq : pool[i - 1].nq);
        if (!rows) return;
        validate_float_slice(out_s, size_mul(rows, HD));
        validate_float_slice(q_s, size_mul(rows, HD));
        validate_float_slice(k_s, size_mul(rows, KD));
        validate_float_slice(v_s, size_mul(rows, KD));
        validate_float_slice(rel_s, size_mul(rows, size_mul(heads, R)));
        validate_float_slice(table_s, size_mul(R, extent));
        validate_float_slice(sink_s, size_mul(rows, heads));
        const CSlice outc = out_s;
        for (const auto& [in, n] : std::initializer_list<std::pair<CSlice, size_t>>{{q_s, HD}, {k_s, KD}, {v_s, KD}, {rel_s, heads * R}, {sink_s, heads}})
            if (overlaps(outc, size_mul(rows, HD), in, size_mul(rows, n))) throw std::runtime_error("backend: relative attention output overlaps an input");
        const float *q = at(q_s), *kn = at(k_s), *vn = at(v_s), *rel = at(rel_s), *table = at(table_s), *sink = at(sink_s);
        float* out = at(out_s);
        std::vector<size_t> view_of(rows);
        for (size_t i = 0, r = 0; i < n_views; ++i)
            for (size_t b = 0; b < (rings ? rings[i].nq : pool[i].nq); ++b) view_of[r++] = i;
        // A stored [k|v] row of a position before its view's length.
        const auto stored = [&](size_t vi, size_t p) -> const float* {
            if (rings) return state_slot(*rings[vi].storage, layer, rings[vi].src) + ring_offset + (p % ring_rows) * row_w;
            return storage_of(pool[vi]).pooled_row(layer, pool[vi], p);
        };
        spread(size_mul(rows, kv_heads), [&](size_t t) {
            const size_t g = t / kv_heads, kh = t % kv_heads, vi = view_of[g];
            const size_t length = rings ? rings[vi].length : pool[vi].length, pos = length + (g - first[vi]);
            const size_t lo = window && pos + 1 > window ? pos + 1 - window : 0, n = pos + 1 - lo, bias_count = std::min(extent, n);
            thread_local std::vector<float> scores, bias, acc, part;
            scores.resize(n);
            bias.resize(bias_count);
            acc.resize(D);
            part.resize(D);
            const auto key = [&](size_t p, bool value) -> const float* {
                if (p >= length) return (value ? vn : kn) + (first[vi] + p - length) * KD + kh * D;
                return stored(vi, p) + (value ? KD : 0) + kh * D;
            };
            for (size_t h = kh * rep; h < (kh + 1) * rep; ++h) {
                const float* qh = q + g * HD + h * D;
                const float* rh = rel + (g * heads + h) * R;
                std::fill(bias.begin(), bias.end(), 0.0f);
                for (size_t r = 0; r < R; ++r)
                    for (size_t d = 0; d < bias_count; ++d) bias[d] = std::fma(rh[r], table[r * extent + d], bias[d]);
                float top = sink[g * heads + h];
                for (size_t i = 0; i < n; ++i) {
                    const float* k = key(lo + i, false);
                    float dot = 0.0f;
                    for (size_t e = 0; e < D; ++e) dot = std::fma(qh[e], k[e], dot);
                    const size_t d = pos - (lo + i);
                    scores[i] = dot * scale + (d < extent ? bias[d] : 0.0f);
                    top = std::max(top, scores[i]);
                }
                // Both sums over positions run by KV_BLOCK_TOKENS blocks of absolute positions, as attention() does (docs/PRECISION.md, Attention value sums).
                const float total = block_exp_sum(scores.data(), lo, lo + n, top) + std::exp(sink[g * heads + h] - top);
                std::fill(acc.begin(), acc.end(), 0.0f);
                for (size_t t0 = lo - lo % KV_BLOCK_TOKENS; t0 < lo + n; t0 += KV_BLOCK_TOKENS) {
                    std::fill(part.begin(), part.end(), 0.0f);
                    for (size_t p = std::max(t0, lo); p < std::min(t0 + KV_BLOCK_TOKENS, lo + n); ++p) {
                        const float* v = key(p, true);
                        const float w = scores[p - lo] / total;
                        for (size_t e = 0; e < D; ++e) part[e] = std::fma(w, v[e], part[e]);
                    }
                    for (size_t e = 0; e < D; ++e) acc[e] += part[e];
                }
                std::copy(acc.begin(), acc.end(), out + g * HD + h * D);
            }
        });
        for (size_t vi = 0; vi < n_views; ++vi) {
            const size_t length = rings ? rings[vi].length : pool[vi].length, nq = rings ? rings[vi].nq : pool[vi].nq;
            float* ring = nullptr;
            if (rings) {
                const StateView& v = rings[vi];
                ring = state_slot(*v.storage, layer, v.dst) + ring_offset;
                if (v.src != v.dst) std::copy_n(state_slot(*v.storage, layer, v.src) + ring_offset, ring_rows * row_w, ring);
            }
            for (size_t b = rings && nq > ring_rows ? nq - ring_rows : 0; b < nq; ++b) {
                const size_t g = first[vi] + b, p = length + b;
                float* to = rings ? ring + (p % ring_rows) * row_w : storage_of(pool[vi]).pooled_row(layer, pool[vi], p);
                std::copy_n(kn + g * KD, KD, to);
                std::copy_n(vn + g * KD, KD, to + KD);
            }
        }
        output_gate(out_s, heads, D, gate);
    }

    // One invocation per (view, channel): the channel's carried rows, then its rows in order through a window of the last kConvTaps - 1 raw values, which it leaves in slot dst.
    void causal_conv_silu(Slice out_s, CSlice x_s, CSlice w_s, size_t layer, const StateView* views, size_t n_views) override {
        const size_t rows = check_state_views(views, n_views, layer);
        if (!rows) return;
        const StateShape& shape = views[0].storage->shape();
        const size_t C = shape.channels(), T = kConvTaps, carried = size_mul(shape.v_heads, shape.matrix_floats());
        const size_t bytes = size_mul(size_mul(rows, C), sizeof(float));
        span(*out_s.buffer, out_s.offset * sizeof(float), bytes);
        span(*x_s.buffer, x_s.offset * sizeof(float), bytes);
        span(*w_s.buffer, w_s.offset * sizeof(float), size_mul(size_mul(C, T), sizeof(float)));
        float* out = at(out_s);
        const float* x = at(x_s);
        const float* w = at(w_s);
        std::vector<size_t> first(n_views);
        std::vector<const float*> srcs(n_views);
        std::vector<float*> dsts(n_views);
        for (size_t i = 0; i < n_views; ++i) {
            if (i) first[i] = first[i - 1] + views[i - 1].nq;
            srcs[i] = state_slot(*views[i].storage, layer, views[i].src) + carried;
            dsts[i] = state_slot(*views[i].storage, layer, views[i].dst) + carried;
        }
        const auto task = [&](size_t t) {
            const size_t vi = t / C, c = t % C;
            const StateView& v = views[vi];
            const float* src = srcs[vi];
            float* dst = dsts[vi];
            float win[kConvTaps - 1];
            for (size_t j = 0; j + 1 < T; ++j) win[j] = v.length + j >= T - 1 ? src[j * C + c] : 0.0f;
            const float* wc = w + c * T;
            for (size_t b = 0; b < v.nq; ++b) {
                const size_t row = (first[vi] + b) * C + c;
                const float now = x[row];
                float acc = wc[0] * win[0];
                for (size_t j = 1; j + 1 < T; ++j) acc = std::fma(wc[j], win[j], acc);
                acc = std::fma(wc[T - 1], now, acc);
                out[row] = silu_of(acc);
                for (size_t j = 0; j + 2 < T; ++j) win[j] = win[j + 1];
                win[T - 2] = now;
            }
            for (size_t j = 0; j + 1 < T; ++j) dst[j * C + c] = win[j];
        };
        const size_t tasks = n_views * C;
        const size_t nt = (size_t)std::max(threads_, 1);
        held();
        if (nt <= 1 || rows * C < ((size_t)1 << 15)) {
            for (size_t t = 0; t < tasks; ++t) task(t);
            return;
        }
        const size_t per = (tasks + nt - 1) / nt;
        run_parallel([&](int wk) {
            for (size_t t = (size_t)wk * per, e = std::min(tasks, t + per); t < e; ++t) task(t);
        });
    }

    // One step and no floor run delta_rows<false>, compiled as the plain rule of qwen35 with no steps loop or clamp; the rest run delta_rows<true>.
    void gated_delta_rule(Slice out_s, CSlice qkv_s, CSlice alpha_s, CSlice b_s, CSlice a_s, CSlice dt_bias_s,
                          size_t layer, const StateView* views, size_t n_views,
                          float decay_floor = -std::numeric_limits<float>::infinity()) override {
        const size_t rows = check_state_views(views, n_views, layer);
        if (!rows) return;
        const size_t steps = views[0].storage->shape().steps;
        if (!steps) throw std::runtime_error("backend: a delta rule of no steps");
        if (steps == 1 && decay_floor == -std::numeric_limits<float>::infinity())
            delta_rows<false>(out_s, qkv_s, alpha_s, b_s, a_s, dt_bias_s, layer, views, n_views, rows, decay_floor);
        else
            delta_rows<true>(out_s, qkv_s, alpha_s, b_s, a_s, dt_bias_s, layer, views, n_views, rows, decay_floor);
    }

    // A prologue over the rows (the normed q and k of every K head, each V head's betas and decay), then one task per (view, V head), each on one thread, so no thread count or grouping of rows changes a bit.
    template <bool kProduct>
    void delta_rows(Slice out_s, CSlice qkv_s, CSlice alpha_s, CSlice b_s, CSlice a_s, CSlice dt_bias_s,
                    size_t layer, const StateView* views, size_t n_views, size_t rows, float decay_floor) {
        const StateShape& shape = views[0].storage->shape();
        const size_t Hk = shape.k_heads, Hv = shape.v_heads, Dk = shape.k_dim, Dv = shape.v_dim, C = shape.channels(), R = kProduct ? shape.steps : 1;
        // A row's normed q and its R keys, then its R x Hv betas and Hv decays.
        const size_t qk = size_mul(Hk, Dk), matrix = shape.matrix_floats(), nstride = size_mul(1 + R, qk), gstride = size_mul(1 + R, Hv);
        span(*out_s.buffer, out_s.offset * sizeof(float), size_mul(size_mul(rows, Hv * Dv), sizeof(float)));
        span(*qkv_s.buffer, qkv_s.offset * sizeof(float), size_mul(size_mul(rows, C), sizeof(float)));
        span(*alpha_s.buffer, alpha_s.offset * sizeof(float), size_mul(size_mul(rows, Hv), sizeof(float)));
        span(*b_s.buffer, b_s.offset * sizeof(float), size_mul(size_mul(rows, size_mul(R, Hv)), sizeof(float)));
        for (const CSlice* g : {&a_s, &dt_bias_s}) span(*g->buffer, g->offset * sizeof(float), Hv * sizeof(float));
        float* out = at(out_s);
        const float* qkv = at(qkv_s);
        const float* alpha = at(alpha_s);
        const float* b = at(b_s);
        const float* a = at(a_s);
        const float* dt_bias = at(dt_bias_s);
        normed_.resize(size_mul(rows, nstride));
        gates_.resize(size_mul(rows, gstride));
        const float scale = (float)(1.0 / std::sqrt((double)Dk));
        spread(rows, [&](size_t r) {
            for (size_t h = 0; h < (1 + R) * Hk; ++h) {
                const float* in = qkv + r * C + h * Dk;
                float* n = normed_.data() + r * nstride + h * Dk;
                float s = 0.0f;
                for (size_t i = 0; i < Dk; ++i) s = std::fma(in[i], in[i], s);
                const float inv = 1.0f / std::sqrt(s + kL2NormEps);
                for (size_t i = 0; i < Dk; ++i) n[i] = h < Hk ? in[i] * inv * scale : in[i] * inv;
            }
            for (size_t j = 0; j < Hv; ++j) {
                for (size_t st = 0; st < R; ++st) gates_[r * gstride + st * Hv + j] = sigmoid_of(b[r * R * Hv + st * Hv + j]);
                const float g = a[j] * softplus_of(alpha[r * Hv + j] + dt_bias[j]);
                gates_[r * gstride + R * Hv + j] = decay_of(kProduct ? std::max(g, decay_floor) : g);
            }
        });
        std::vector<size_t> first(n_views);
        std::vector<const float*> srcs(n_views);
        std::vector<float*> dsts(n_views);
        for (size_t i = 0; i < n_views; ++i) {
            if (i) first[i] = first[i - 1] + views[i - 1].nq;
            srcs[i] = state_slot(*views[i].storage, layer, views[i].src);
            dsts[i] = state_slot(*views[i].storage, layer, views[i].dst);
        }
        parallel_for((int)(n_views * Hv), [&](int t) {
            const size_t vi = (size_t)t / Hv, j = (size_t)t % Hv, kh = j % Hk, r0 = first[vi];
            const StateView& v = views[vi];
            float* S = dsts[vi] + j * matrix;
            if (!v.length) std::fill(S, S + matrix, 0.0f);
            else if (v.src != v.dst) std::memcpy(S, srcs[vi] + j * matrix, matrix * sizeof(float));
            const float* normed = normed_.data() + r0 * nstride;
            const float* beta = gates_.data() + r0 * gstride + j;
            delta_rule_head<kProduct>(S, Dk, Dv, v.nq, normed + kh * Dk, normed + qk + kh * Dk, nstride, qkv + r0 * C + (1 + R) * qk + j * Dv, C, beta, beta + R * Hv,
                            gstride, out + r0 * Hv * Dv + j * Dv, Hv * Dv, R, qk, Hv * Dv, Hv);
        });
    }

    // The per-token recurrence of one (sequence, V head) over n rows, on the state S laid out [K row][V column] and updated in place: decay first, m from the decayed state, the rank-1 write, then the read.
    // Each V column's arithmetic is its own and every multiply-add an explicit FMA, so columns run 32, 8 or 1 at a time with the same bits, and the sums over K run in row order.
    template <bool kProduct>
    static void delta_rule_head(float* S, size_t Dk, size_t Dv, size_t n, const float* qn, const float* kn, size_t normed_stride,
                                const float* v, size_t v_stride, const float* betas, const float* decays, size_t gate_stride,
                                float* out, size_t out_stride, size_t product_steps, size_t k_step, size_t v_step, size_t beta_step) {
        const size_t steps = kProduct ? product_steps : 1;
        size_t c = 0;
        for (; c + 32 <= Dv; c += 32) {
            for (size_t st = 0; st < n * steps; ++st) {
                const size_t t = st / steps, j = st % steps;
                const float* q = qn + t * normed_stride;
                const float* k = kn + t * normed_stride + j * k_step;
                const __m256 decay = _mm256_set1_ps(j ? 1.0f : decays[t * gate_stride]), beta = _mm256_set1_ps(betas[t * gate_stride + j * beta_step]);
                __m256 m[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
                for (size_t i = 0; i < Dk; ++i) {
                    float* row = S + i * Dv + c;
                    const __m256 ki = _mm256_set1_ps(k[i]);
                    for (int u = 0; u < 4; ++u) {
                        const __m256 s = _mm256_mul_ps(_mm256_loadu_ps(row + 8 * u), decay);
                        _mm256_storeu_ps(row + 8 * u, s);
                        m[u] = _mm256_fmadd_ps(s, ki, m[u]);
                    }
                }
                __m256 d[4], o[4];
                for (int u = 0; u < 4; ++u) {
                    d[u] = _mm256_mul_ps(beta, _mm256_sub_ps(_mm256_loadu_ps(v + t * v_stride + j * v_step + c + 8 * u), m[u]));
                    o[u] = _mm256_setzero_ps();
                }
                for (size_t i = 0; i < Dk; ++i) {
                    float* row = S + i * Dv + c;
                    const __m256 ki = _mm256_set1_ps(k[i]), qi = _mm256_set1_ps(q[i]);
                    for (int u = 0; u < 4; ++u) {
                        const __m256 s = _mm256_fmadd_ps(ki, d[u], _mm256_loadu_ps(row + 8 * u));
                        _mm256_storeu_ps(row + 8 * u, s);
                        o[u] = _mm256_fmadd_ps(s, qi, o[u]);
                    }
                }
                if (j + 1 == steps)
                    for (int u = 0; u < 4; ++u) _mm256_storeu_ps(out + t * out_stride + c + 8 * u, o[u]);
            }
        }
        for (; c + 8 <= Dv; c += 8) {
            for (size_t st = 0; st < n * steps; ++st) {
                const size_t t = st / steps, j = st % steps;
                const float* q = qn + t * normed_stride;
                const float* k = kn + t * normed_stride + j * k_step;
                const __m256 decay = _mm256_set1_ps(j ? 1.0f : decays[t * gate_stride]), beta = _mm256_set1_ps(betas[t * gate_stride + j * beta_step]);
                __m256 m = _mm256_setzero_ps();
                for (size_t i = 0; i < Dk; ++i) {
                    const __m256 s = _mm256_mul_ps(_mm256_loadu_ps(S + i * Dv + c), decay);
                    _mm256_storeu_ps(S + i * Dv + c, s);
                    m = _mm256_fmadd_ps(s, _mm256_set1_ps(k[i]), m);
                }
                const __m256 d = _mm256_mul_ps(beta, _mm256_sub_ps(_mm256_loadu_ps(v + t * v_stride + j * v_step + c), m));
                __m256 o = _mm256_setzero_ps();
                for (size_t i = 0; i < Dk; ++i) {
                    const __m256 s = _mm256_fmadd_ps(_mm256_set1_ps(k[i]), d, _mm256_loadu_ps(S + i * Dv + c));
                    _mm256_storeu_ps(S + i * Dv + c, s);
                    o = _mm256_fmadd_ps(s, _mm256_set1_ps(q[i]), o);
                }
                if (j + 1 == steps) _mm256_storeu_ps(out + t * out_stride + c, o);
            }
        }
        for (; c < Dv; ++c) {
            for (size_t st = 0; st < n * steps; ++st) {
                const size_t t = st / steps, j = st % steps;
                const float* q = qn + t * normed_stride;
                const float* k = kn + t * normed_stride + j * k_step;
                const float decay = j ? 1.0f : decays[t * gate_stride], beta = betas[t * gate_stride + j * beta_step];
                float m = 0.0f;
                for (size_t i = 0; i < Dk; ++i) {
                    const float s = S[i * Dv + c] * decay;
                    S[i * Dv + c] = s;
                    m = std::fma(s, k[i], m);
                }
                const float d = beta * (v[t * v_stride + j * v_step + c] - m);
                float o = 0.0f;
                for (size_t i = 0; i < Dk; ++i) {
                    const float s = std::fma(k[i], d, S[i * Dv + c]);
                    S[i * Dv + c] = s;
                    o = std::fma(s, q[i], o);
                }
                if (j + 1 == steps) out[t * out_stride + c] = o;
            }
        }
    }

    void add(Slice dst_s, CSlice src_s, size_t n) override {
        float* dst = at(dst_s);
        const float* src = at(src_s);
        chunk(n, [&](size_t begin, size_t end) {
            size_t i = begin;
            for (; i + 8 <= end; i += 8)
                _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i),
                                                        _mm256_loadu_ps(src + i)));
            for (; i < end; i++) dst[i] += src[i];
        });
    }

    void route_experts(CSlice scores_s, size_t rows, size_t n_expert, size_t k, const RouteRule& rule,
                       Slice ids_s, Slice weights_s) override {
        if (!k || k > n_expert) throw std::runtime_error("backend: routing selects no expert or more than exist");
        if (k > 256) throw std::runtime_error("backend: more than 256 experts per token");
        if (rule.score != RouteRule::Score::softmax) return route_biased(scores_s, rows, n_expert, k, rule, ids_s, weights_s);
        const bool normalize = rule.softmax_only("backend");
        if (!rows) return;
        span(*scores_s.buffer, scores_s.offset * sizeof(float), size_mul(rows, n_expert) * sizeof(float));
        span(*ids_s.buffer, ids_s.offset * sizeof(float), size_mul(rows, k) * sizeof(float));
        span(*weights_s.buffer, weights_s.offset * sizeof(float), size_mul(rows, k) * sizeof(float));
        const float* scores = at(scores_s);
        float* ids = at(ids_s);
        float* weights = at(weights_s);
        spread(rows, [&](size_t r) {
            const float* s = scores + r * n_expert;
            std::vector<float> p(s, s + n_expert);
            float top = p[0];
            for (size_t e = 1; e < n_expert; ++e) top = std::max(top, p[e]);
            float sum = 0.0f;
            for (float& v : p) { v = std::exp(v - top); sum += v; }
            // Probabilities that are not finite make every one NaN, which no pick takes.
            if (std::isnan(sum)) {
                for (size_t j = 0; j < k; ++j) {
                    std::memcpy(ids + r * k + j, &kNoExpert, sizeof(kNoExpert));
                    weights[r * k + j] = 0.0f;
                }
                return;
            }
            // A probability below FLT_MIN counts as 0 (backend.hpp kNoExpert), so every device orders the same picks.
            for (float& v : p) {
                v /= sum;
                if (v < std::numeric_limits<float>::min()) v = 0.0f;
            }
            // Probabilities are never negative, so a taken expert is marked below every candidate.
            float chosen[256], total = 0.0f;
            for (size_t j = 0; j < k; ++j) {
                size_t best = 0;
                for (size_t e = 1; e < n_expert; ++e)
                    if (p[e] > p[best]) best = e;
                chosen[j] = p[best];
                total += p[best];
                const uint32_t id = (uint32_t)best;
                std::memcpy(ids + r * k + j, &id, sizeof(id));
                p[best] = -1.0f;
            }
            for (size_t j = 0; j < k; ++j) weights[r * k + j] = normalize ? chosen[j] / (total + rule.eps) : chosen[j];
        });
    }

    // route_experts' biased rules: the score, the pick by score + bias, then times scale the weight s / (sum + 1e-20) for sqrt_softplus (model.py:811-829 at e5decd76) and s / sum for sigmoid (docs/MINIMAX.md).
    void route_biased(CSlice scores_s, size_t rows, size_t n_expert, size_t k, const RouteRule& rule, Slice ids_s, Slice weights_s) {
        if (!std::isfinite(rule.scale)) throw std::runtime_error("backend: a routing scale that is not finite");
        if (!rows) return;
        span(*scores_s.buffer, scores_s.offset * sizeof(float), size_mul(rows, n_expert) * sizeof(float));
        span(*ids_s.buffer, ids_s.offset * sizeof(float), size_mul(rows, k) * sizeof(float));
        span(*weights_s.buffer, weights_s.offset * sizeof(float), size_mul(rows, k) * sizeof(float));
        if (rule.bias.buffer) span(*rule.bias.buffer, rule.bias.offset * sizeof(float), (size_mul(rows - 1, rule.bias_stride) + n_expert) * sizeof(float));
        const float* scores = at(scores_s);
        const float* biases = rule.bias.buffer ? at(rule.bias) : nullptr;
        float* ids = at(ids_s);
        float* weights = at(weights_s);
        const bool sigmoid = rule.score == RouteRule::Score::sigmoid;
        spread(rows, [&](size_t r) {
            const float* x = scores + r * n_expert;
            const float* bias = biases ? biases + r * rule.bias_stride : nullptr;
            std::vector<float> s(n_expert), b(n_expert);
            std::vector<char> taken(n_expert, 0);
            bool finite = true;
            for (size_t e = 0; e < n_expert; ++e) {
                s[e] = sigmoid ? RouteRule::sigmoid_of(x[e]) : RouteRule::sqrt_softplus_of(x[e]);
                b[e] = bias ? (rule.logit_bias ? x[e] : s[e]) + bias[e] : s[e];
                finite = finite && std::isfinite(b[e]);
            }
            if (!finite) {
                for (size_t j = 0; j < k; ++j) {
                    std::memcpy(ids + r * k + j, &kNoExpert, sizeof(kNoExpert));
                    weights[r * k + j] = 0.0f;
                }
                return;
            }
            float chosen[256], total = 0.0f;
            for (size_t j = 0; j < k; ++j) {
                size_t best = n_expert;
                for (size_t e = 0; e < n_expert; ++e)
                    if (!taken[e] && (best == n_expert || b[e] > b[best])) best = e;
                taken[best] = 1;
                chosen[j] = s[best];
                total += s[best];
                const uint32_t id = (uint32_t)best;
                std::memcpy(ids + r * k + j, &id, sizeof(id));
            }
            const bool divide = rule.normalize && (sigmoid || k > 1);
            const float sum = total + rule.eps;
            for (size_t j = 0; j < k; ++j) weights[r * k + j] = (divide ? chosen[j] / sum : chosen[j]) * rule.scale;
        });
    }

    void matmul_experts(std::initializer_list<Projection> projections, CSlice X_s, size_t nin,
                        size_t nrows, const Routing& routing, RowRuns runs = {}, Dtype dtype = Dtype::f16) override {
        for (const Projection& p : projections) {
            weight_scales(p.weight, routing.n_expert);
            check_window(p.first, p.rows, p.pitch, p.weight.type == quant::GGML_TYPE_F8_E4M3);
        }
        const size_t entries = size_mul(nrows, routing.k);
        if (!entries) return;
        const Grouping g = group_by_expert(routing, entries);
        span(*X_s.buffer, X_s.offset * sizeof(float), size_mul(nrows, nin) * sizeof(float));
        const std::vector<char> decode = decode_rows(nrows, runs);
        // Every projection of the call reads the same rows, quantized once for all of them.
        const float* X = dtype_input(X_s, size_mul(nrows, nin), dtype);
        xq8_.reset(X, nrows, nin);
        for (const Projection& p : projections) {
            if (!p.weight.data.buffer) throw std::runtime_error("backend: projection without storage");
            span(*p.out.buffer, p.out.offset * sizeof(float), size_mul(entries, p.rows) * sizeof(float));
            expert_products(p.weight, routing.n_expert, X, nrows, routing.k, routing.k, at(p.out), nin, p.rows, g, decode, dtype, p.first, p.pitch);
        }
    }

    // The slots' products land in scratch; each row's weighted sum is then formed in slot order and added, the order the interface fixes.
    void matmul_experts_add(WeightView weight, CSlice X_s, Slice Y_s, size_t nin, size_t nout,
                            size_t nrows, const Routing& routing, RowRuns runs = {}, Dtype dtype = Dtype::f16, const Buffer* from = nullptr) override {
        if (from) repeat_row(Y_s, *from, nrows, nout);
        weight_scales(weight, routing.n_expert);
        const size_t k = routing.k, entries = size_mul(nrows, k);
        if (!entries) return;
        const Grouping g = group_by_expert(routing, entries);
        span(*X_s.buffer, X_s.offset * sizeof(float), size_mul(entries, nin) * sizeof(float));
        span(*Y_s.buffer, Y_s.offset * sizeof(float), size_mul(nrows, nout) * sizeof(float));
        span(*routing.weights.buffer, routing.weights.offset * sizeof(float), entries * sizeof(float));
        expert_out_.resize(size_mul(entries, nout));
        const float* X = dtype_input(X_s, size_mul(entries, nin), dtype);
        xq8_.reset(X, entries, nin);
        expert_products(weight, routing.n_expert, X, entries, 1, k, expert_out_.data(), nin, nout, g,
                        decode_rows(nrows, runs), dtype);
        const float* w = at(routing.weights);
        float* Y = at(Y_s);
        std::vector<uint32_t> ids(entries);
        std::memcpy(ids.data(), at(routing.ids), entries * sizeof(uint32_t));
        spread(nrows, [&](size_t r) {
            for (size_t o = 0; o < nout; ++o) {
                float s = 0.0f;
                // A slot without an expert adds nothing (route_experts).
                for (size_t j = 0; j < k; ++j)
                    if (ids[r * k + j] != kNoExpert) s += w[r * k + j] * expert_out_[(r * k + j) * nout + o];
                Y[r * nout + o] += s;
            }
        });
    }

    // A step of generated rows alone in three pool dispatches instead of six, keeping the base bits (docs/src/backends-cpu.md, moe_step).
    // A dense product whose op has no row dot runs that op itself, in its place in the order.
    void moe_step(const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs = {}, Dtype dtype = Dtype::f16) override {
        const gpu_plan::Call call{{(int)m.gate.weight.type, (int)m.down.type, m.shared ? (int)m.shared->gate.weight.type : kAnyT}, rows, nin, m.gate.rows, m.k};
        const gpu_plan::Choice fused = decode_step(m, nin, rows, runs, dtype) ? take(gpu_plan::Op::moe_step, kStepRows, call) : gpu_plan::Choice{};
        if (fused.rule == 0xff) return Backend::moe_step(m, h, y, nin, rows, runs, dtype);
        moe_input(m, h, nin, rows, runs);
        const MoeShared* s = m.shared;
        check_glu(m.glu);
        if (s) check_glu(s->glu);
        for (const Projection* p : {&m.gate, &m.up}) check_window(p->first, p->rows, p->pitch, p->weight.type == quant::GGML_TYPE_F8_E4M3);
        const size_t E = m.router.rows, k = m.k, ff = m.gate.rows, entries = size_mul(rows, k), sff = s ? s->gate.rows : 0;
        const bool gated = s && s->row_gate.weight.data.buffer;
        validate_float_slice(h, size_mul(rows, nin));
        validate_float_slice(y, size_mul(rows, nin));
        validate_float_slice(m.router.out, size_mul(rows, E));
        for (CSlice o : {CSlice(m.gate.out), CSlice(m.up.out), CSlice(m.act)}) validate_float_slice(o, size_mul(entries, ff));
        if (s) for (CSlice o : {CSlice(s->gate.out), CSlice(s->up.out), CSlice(s->act)}) validate_float_slice(o, size_mul(rows, sff));
        if (gated) validate_float_slice(s->row_gate.out, rows);
        // Each product's row dot: the router's at f32, as moe_router asks, and a dense product of scaled storage through its own op.
        const auto dense = [&](const WeightView& w, size_t width, Dtype d) {
            return weight_scales(w) ? RowDot::none : decode_dot(w.type, width, d, false);
        };
        const RowDot rk = dense(m.router.weight, nin, Dtype::f32), gk = decode_dot(m.gate.weight.type, nin, dtype, true),
                     uk = decode_dot(m.up.weight.type, nin, dtype, true), dk = decode_dot(m.down.type, ff, dtype, true);
        const RowDot sgk = s ? dense(s->gate.weight, nin, dtype) : RowDot::none, suk = s ? dense(s->up.weight, nin, dtype) : RowDot::none,
                     sdk = s ? dense(s->down, sff, dtype) : RowDot::none, rgk = gated ? dense(s->row_gate.weight, nin, dtype) : RowDot::none;
        // Routed scales, one per expert or one for the stack, as expert_products reads them.
        const float *gsc = weight_scales(m.gate.weight, E), *usc = weight_scales(m.up.weight, E), *dsc = weight_scales(m.down, E);
        const size_t gss = m.gate.weight.scale_count == 1 ? 0 : 1, uss = m.up.weight.scale_count == 1 ? 0 : 1, dss = m.down.scale_count == 1 ? 0 : 1;
        if (m.zero) repeat_row(y, *m.zero, rows, nin);
        const float* X = at(h);
        float* Y = at(y);
        if (rk == RowDot::none) matmul(m.router.weight, h, m.router.out, nin, E, rows, runs, Dtype::f32);
        if (gated && rgk == RowDot::none) matmul(s->row_gate.weight, h, s->row_gate.out, nin, 1, rows, runs, dtype);
        if (s && sgk == RowDot::none) matmul(s->gate.weight, h, s->gate.out, nin, sff, rows, runs, dtype);
        if (s && suk == RowDot::none) matmul(s->up.weight, h, s->up.out, nin, sff, rows, runs, dtype);
        bool any_q8 = false, any_row = false;
        for (RowDot d : {rk, gk, uk, dk, sgk, suk, sdk, rgk}) {
            any_q8 = any_q8 || d == RowDot::q8;
            any_row = any_row || d == RowDot::row;
        }
        if (any_row) record_matrix_path(MatrixPath::f32);
        if (any_q8) record_matrix_path(MatrixPath::block_int16);
        if (gk == RowDot::q8 || uk == RowDot::q8 || sgk == RowDot::q8 || suk == RowDot::q8 || rgk == RowDot::q8) {
            xq8_.reset(X, rows, nin);
            prepare_x();
        }
        // Row w of a product against activation row c, of x in float or xq quantized.
        const auto dot = [&](RowDot d, uint32_t type, const uint8_t* w, const q8::Activations& xq, const float* x, size_t width, size_t c, const float* sc) {
            return d == RowDot::q8 ? q8::dot(type, w, xq, c) : row_dot(type, w, x + c * width, width, sc);
        };
        const Mat router = mat(m.router.weight, nin, E, 1), sgate = s ? mat(s->gate.weight, nin, sff, 1) : Mat{}, sup = s ? mat(s->up.weight, nin, sff, 1) : Mat{};
        const Mat rgate = gated ? mat(s->row_gate.weight, nin, 1, 1) : Mat{};
        // (1) the router's rows and the shared expert's gate, up and row gate.
        const size_t RR = 8, SR = 32, router_tasks = rk == RowDot::none ? 0 : (E + RR - 1) / RR, shared_tasks = s ? (2 * sff + SR - 1) / SR : 0;
        float* scores = at(m.router.out);
        float *sg = s ? at(s->gate.out) : nullptr, *su = s ? at(s->up.out) : nullptr, *rg = gated ? at(s->row_gate.out) : nullptr;
        tasks(router_tasks + shared_tasks + (gated && rgk != RowDot::none ? 1 : 0), [&](size_t t) {
            if (t < router_tasks) {
                for (size_t o = t * RR; o < std::min(E, t * RR + RR); ++o)
                    for (size_t c = 0; c < rows; ++c) scores[c * E + o] = row_dot(router.type, router.data + o * router.row_bytes, X + c * nin, nin);
            } else if (t < router_tasks + shared_tasks) {
                const size_t a = (t - router_tasks) * SR;
                for (size_t r = a; r < std::min(2 * sff, a + SR); ++r) {
                    const Mat& w = r < sff ? sgate : sup;
                    const RowDot d = r < sff ? sgk : suk;
                    if (d == RowDot::none) continue;
                    const size_t o = r < sff ? r : r - sff;
                    float* out = r < sff ? sg : su;
                    for (size_t c = 0; c < rows; ++c) out[c * sff + o] = dot(d, w.type, w.data + o * w.row_bytes, xq8_, X, nin, c, nullptr);
                }
            } else {
                for (size_t c = 0; c < rows; ++c) rg[c] = dot(rgk, rgate.type, rgate.data, xq8_, X, nin, c, nullptr);
            }
        });
        route_experts(m.router.out, rows, E, k, m.rule, m.ids, m.weights);
        std::vector<uint32_t> ids(entries);
        std::memcpy(ids.data(), at(m.ids), entries * sizeof(uint32_t));
        const float* wts = at(m.weights);
        step_entries_.clear();
        for (size_t i = 0; i < entries; ++i) {
            if (ids[i] == kNoExpert) continue;
            if (ids[i] >= E) throw std::runtime_error("backend: routed expert out of range");
            step_entries_.push_back((uint32_t)i);
        }
        // (2) the routed gate and up rows of every entry with their SiLU, and the shared expert's SiLU under its row gate.
        Mat gate = mat(m.gate.weight, nin, ff, E, m.gate.first, m.gate.pitch), up = mat(m.up.weight, nin, ff, E, m.up.first, m.up.pitch), down = mat(m.down, ff, nin, E);
        {
            std::vector<char> used(E, 0);
            for (uint32_t i : step_entries_) used[ids[i]] = 1;
            read_experts({&gate, &up, &down}, used);
        }
        float *gout = at(m.gate.out), *uout = at(m.up.out), *act = at(m.act), *sact = s ? at(s->act) : nullptr;
        const size_t GR = 32, per_entry = (ff + GR - 1) / GR, gate_tasks = step_entries_.size() * per_entry;
        tasks(gate_tasks + (s ? rows : 0), [&](size_t t) {
            if (t < gate_tasks) {
                const size_t i = step_entries_[t / per_entry], e = ids[i], o0 = (t % per_entry) * GR, o1 = std::min(ff, o0 + GR);
                const float *ge = gsc ? gsc + e * gss : nullptr, *ue = usc ? usc + e * uss : nullptr;
                products(gk == RowDot::q8, gate, e, o0, o1, xq8_, X, nin, i / k, ge, gout + i * ff);
                products(uk == RowDot::q8, up, e, o0, o1, xq8_, X, nin, i / k, ue, uout + i * ff);
                for (size_t o = o0; o < o1; ++o) act[i * ff + o] = swiglu(gout[i * ff + o], uout[i * ff + o], m.glu);
                return;
            }
            const size_t c = t - gate_tasks;
            for (size_t o = 0; o < sff; ++o) {
                const size_t at_o = c * sff + o;
                sact[at_o] = swiglu(sg[at_o], su[at_o], s->glu);
                if (gated) sact[at_o] = sigmoid_gate(sact[at_o], rg[c]);
            }
        });
        if (dk == RowDot::q8) {
            act_q8_.reset(act, entries, ff);
            prepare_q8(act_q8_);
        }
        const bool shared_in = s && sdk != RowDot::none;
        const Mat sdown = shared_in ? mat(s->down, sff, nin, 1) : Mat{};
        if (sdk == RowDot::q8) {
            shared_q8_.reset(sact, rows, sff);
            prepare_q8(shared_q8_);
        }
        // (3) the down products, a task a picked expert's DR rows for all its entries, so each row is read once; then each output's routed products summed in slot order and added, then the shared one.
        const size_t DR = 128, per_down = (nin + DR - 1) / DR;
        size_t picked = 0;
        step_expert_of_.assign(E, kNoExpert);
        for (uint32_t i : step_entries_) {
            uint32_t& slot = step_expert_of_[ids[i]];
            if (slot == kNoExpert) {
                if (step_experts_.size() <= picked) step_experts_.emplace_back();
                step_experts_[picked].e = ids[i];
                step_experts_[picked].entries.clear();
                slot = (uint32_t)picked++;
            }
            step_experts_[slot].entries.push_back(i);
        }
        step_products_.resize(size_mul(entries + (shared_in ? rows : 0), nin));
        float* P = step_products_.data();
        float* PS = P + entries * nin;
        const size_t routed_tasks = picked * per_down;
        tasks(routed_tasks + (shared_in ? per_down : 0), [&](size_t t) {
            const size_t o0 = (t % per_down) * DR, o1 = std::min(nin, o0 + DR);
            if (t < routed_tasks) {
                const StepExpert& pick = step_experts_[t / per_down];
                for (uint32_t i : pick.entries) products(dk == RowDot::q8, down, pick.e, o0, o1, act_q8_, act, ff, i, dsc ? dsc + pick.e * dss : nullptr, P + i * nin);
                return;
            }
            for (size_t r = 0; r < rows; ++r) products(sdk == RowDot::q8, sdown, 0, o0, o1, shared_q8_, sact, sff, r, nullptr, PS + r * nin);
        });
        if (step_sum_.size() < nin) step_sum_.resize(nin);
        float* S = step_sum_.data();
        for (size_t r = 0; r < rows; ++r) {
            std::fill_n(S, nin, 0.0f);
            for (size_t j = 0; j < k; ++j) {
                const size_t i = r * k + j;
                if (ids[i] == kNoExpert) continue;
                const float w = wts[i], *p = P + i * nin;
                for (size_t o = 0; o < nin; ++o) S[o] += w * p[o];
            }
            float* yr = Y + r * nin;
            for (size_t o = 0; o < nin; ++o) yr[o] += S[o];
            if (shared_in)
                for (size_t o = 0; o < nin; ++o) yr[o] += PS[r * nin + o];
        }
        if (s && !shared_in) matmul_add(s->down, s->act, y, sff, nin, rows, runs, dtype);
        ran(gpu_plan::Op::moe_step, fused);
    }

private:
    // One expert stack's storage: `count` matrices of `rows` rows of `nin` values, matrix e in place or where read_experts read it.
    struct Mat {
        uint32_t type = 0;
        const uint8_t* data = nullptr;
        size_t row_bytes = 0, stride = 0;
        size_t bytes = 0;   // a matrix's bytes read from the file: its window where it has one
        const format::FileReader* file = nullptr;   // the stack's file, read from at file_at, for a buffer adopted with it
        uint64_t file_at = 0;
        std::vector<const uint8_t*> read;           // each read expert's matrix, empty when the call reads in place
        const uint8_t* matrix(size_t e) const { return read.empty() ? data + e * stride : read[e]; }
    };
    // Rows o0 to o1 of matrix e of `w` against activation row c, in xq's decode dots or row_dot over float x of `width` values, into out[o0..o1).
    void products(bool quantized, const Mat& w, size_t e, size_t o0, size_t o1, const q8::Activations& xq, const float* x, size_t width, size_t c, const float* sc, float* out) {
        const uint8_t* base = w.matrix(e);
        if (!quantized) return row_dots(w.type, base + o0 * w.row_bytes, w.row_bytes, o1 - o0, x + c * width, width, sc, out + o0);
        for (size_t o = o0; o < o1; ++o) out[o] = q8::dot(w.type, base + o * w.row_bytes, xq, c);
    }
    // `count` matrices of `rows` rows, or the window of `rows` rows from `first` in matrices of `pitch` rows.
    static Mat mat(const WeightView& w, size_t nin, size_t rows, size_t count, size_t first = 0, size_t pitch = 0) {
        Mat m{w.type, nullptr, quant::row_bytes(w.type, nin), 0};
        m.stride = size_mul(pitch ? pitch : rows, m.row_bytes);
        m.bytes = size_mul(rows, m.row_bytes);
        span(*w.data.buffer, w.data.offset * sizeof(float), size_mul(count, m.stride));
        m.data = (const uint8_t*)bytes_at(w.data) + first * m.row_bytes;
        if (const auto* b = dynamic_cast<const CpuBuffer*>(w.data.buffer); b && b->file()) {
            m.file = b->file();
            m.file_at = b->file_offset() + w.data.offset * sizeof(float) + first * m.row_bytes;
        }
        return m;
    }

    // A window of `rows` rows from `first` must lie inside a matrix of `pitch` rows, and an F8_E4M3 grid, laid out by whole matrices, takes none.
    static void check_window(size_t first, size_t rows, size_t pitch, bool fp8) {
        if (!first && !pitch) return;
        if (fp8 || first > pitch || rows > pitch - first) throw std::runtime_error("backend: an expert row window outside its matrix, or over an F8_E4M3 grid");
    }

    // The bytes a call reads into staging at most; a worker reads ExpertSlots::kPiece at a time.
    static constexpr size_t kExpertsRead = size_t(1) << 30;
    // Each stack read from its file gets the experts `used` marks read at their offsets into its own staging, in pieces over the pool: a few large reads where its mapping would fault a page at a time.
    // A call whose picked matrices pass kExpertsRead, such as a long prompt's every expert, reads them in place instead (docs/src/backends-cpu.md, Experts read from their files).
    void read_experts(std::initializer_list<Mat*> stacks, const std::vector<char>& used) {
        const size_t picked = (size_t)std::count(used.begin(), used.end(), char(1));
        size_t bytes = 0;
        for (const Mat* m : stacks) if (m->file) bytes += size_mul(picked, m->bytes);
        if (!bytes || bytes > kExpertsRead) return;
        struct Piece { const Mat* m; uint64_t from; uint8_t* to; size_t n; };
        std::vector<Piece> pieces;
        size_t k = 0;
        for (Mat* m : stacks) {
            std::vector<uint8_t>& staging = staged_[k++];
            if (!m->file) continue;
            if (staging.size() < picked * m->bytes) staging.resize(picked * m->bytes);
            m->read.assign(used.size(), nullptr);
            uint8_t* to = staging.data();
            for (size_t e = 0; e < used.size(); ++e) {
                if (!used[e]) continue;
                m->read[e] = to;
                for (size_t o = 0; o < m->bytes; o += ExpertSlots::kPiece)
                    pieces.push_back({m, m->file_at + e * m->stride + o, to + o, std::min(ExpertSlots::kPiece, m->bytes - o)});
                to += m->bytes;
            }
        }
        tasks(pieces.size(), [&](size_t t) {
            const Piece& p = pieces[t];
            if (p.m->file->read(p.from, p.to, p.n) != p.n) throw std::runtime_error("backend: short read of an expert from " + p.m->file->path());
        });
    }

    // Whether moe_step takes the three dispatches: f16 steps of generated tokens' rows alone whose routed products have a row dot (decode_dot), every type but F8_E4M3.
    bool decode_step(const MoeStep& m, size_t nin, size_t rows, RowRuns runs, Dtype dtype) const {
        if (dtype != Dtype::f16 || !rows || !m.k || m.slots) return false;
        bool decode = true;
        each_run(rows, runs, [&](size_t, size_t, bool d) { decode = decode && d; });
        const auto routed = [&](const WeightView& w, size_t width) { return w.data.buffer && decode_dot(w.type, width, dtype, true) != RowDot::none; };
        if (!decode || !m.router.weight.data.buffer || m.up.rows != m.gate.rows) return false;
        if (!routed(m.gate.weight, nin) || !routed(m.up.weight, nin) || !routed(m.down, m.gate.rows)) return false;
        const MoeShared* s = m.shared;
        if (!s) return true;
        if (s->row_gate.weight.data.buffer && s->row_gate.rows != 1) return false;
        return s->up.rows == s->gate.rows && s->gate.weight.data.buffer && s->up.weight.data.buffer && s->down.data.buffer;
    }

    // A GLU's limits: a clamp of 0 or more, or the softcap form's two positive caps.
    static void check_glu(const Glu& glu) {
        const float limit = glu.limit, up_limit = glu.up_limit;
        const GluForm form = glu.form;
        if (!(limit >= 0.0f) || !std::isfinite(limit)) throw std::runtime_error("backend: a SwiGLU limit that is negative or not finite");
        if (form == GluForm::softcap ? !(limit > 0.0f) || !(up_limit > 0.0f) || !std::isfinite(up_limit) : up_limit != 0.0f)
            throw std::runtime_error("backend: a GLU softcap needs two positive finite caps, and only that form takes an up limit");
    }

    // The GLU of one element, the clamps in the reference's order (model.py:847-850 at e5decd76), a NaN passing through both; quick_gelu in docs/MINIMAX.md's order; silu_mul and moe_step take it.
    // The softcap form in HF's order, each cap tanh(x / cap) * cap (Inkling2LoopSoftcappedSwiGLU).
    static float swiglu(float g, float u, const Glu& glu) {
        const float limit = glu.limit, up_limit = glu.up_limit;
        const GluForm form = glu.form;
        if (form == GluForm::softcap) return std::tanh(g / limit) * limit * sigmoid_of(g) * (std::tanh(u / up_limit) * up_limit);
        if (limit > 0.0f) {
            u = u < -limit ? -limit : u > limit ? limit : u;
            g = g > limit ? limit : g;
        }
        if (form == GluForm::quick_gelu) return (u + 1.0f) * (g * sigmoid_of(1.702f * g));
        return silu_of(g) * u;
    }

    // fn(0..n-1) over the pool, each task taken by the next free participant.
    template <typename Fn>
    void tasks(size_t n, const Fn& fn) {
        if (!n) return;
        std::atomic<size_t> next{0};
        auto loop = [&](int) {
            for (size_t t = next.fetch_add(1); t < n; t = next.fetch_add(1)) fn(t);
        };
        if (threads_ <= 1) { held(); loop(0); return; }
        run_entrants(loop);
    }

    // Validate the companion span and shape before any output is written; an F8_E4M3 grid's count against its matrices is checked where nin and nout are known (fp8_scales).
    static const float* weight_scales(WeightView weight, size_t experts = 1) {
        const bool fp8 = weight.type == quant::GGML_TYPE_F8_E4M3;
        if (!weight.scales.buffer) {
            if (weight.scale_count || weight.scales.offset)
                throw std::runtime_error("backend: weight scale count without storage");
            if (fp8) throw std::runtime_error("backend: F8_E4M3 weights need their scale grid");
            return nullptr;
        }
        if (weight.type != quant::GGML_TYPE_NVFP4 && !fp8)
            throw std::runtime_error("backend: weight scales require NVFP4 or F8_E4M3 storage");
        if (fp8 ? (weight.scale_shift != 0 && weight.scale_shift != 7) || weight.scale_count % experts : weight.scale_count != 1 && weight.scale_count != experts)
            throw std::runtime_error("backend: weight scale count differs from its matrices");
        if (!weight.scale_count)
            throw std::runtime_error("backend: weight scales have no values");
        span(*weight.scales.buffer, size_mul(weight.scales.offset, sizeof(float)), size_mul(weight.scale_count, sizeof(float)));
        return at(weight.scales);
    }

    // An F8_E4M3 weight's grid, checked to hold one scale per 128 inputs of every 2^shift rows of `experts` matrices of `nout` rows of `nin` inputs.
    static const float* fp8_scales(WeightView weight, size_t nin, size_t nout, size_t experts = 1) {
        const float* grid = weight_scales(weight, experts);
        const size_t count = gguf::fp8_grid_count(nin, nout, weight.scale_shift, experts);
        if (!count || weight.scale_count != count)
            throw std::runtime_error("backend: F8_E4M3 scale grid does not match its matrices");
        return grid;
    }

    // An F8_E4M3 row's codes widened exactly to F32 through the one decoder (quant::Registry's, e4m3_value), eight lanes a gather from its table.
    static void fp8_widen(const uint8_t* codes, float* out, size_t n) {
        static const std::array<float, 256> table = [] {
            std::array<float, 256> t{};
            for (unsigned c = 0; c < 256; ++c) quant::Registry::instance().get(quant::GGML_TYPE_F8_E4M3)->dequantize((const uint8_t*)&c, &t[c], 1);
            return t;
        }();
        size_t i = 0;
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(out + i, _mm256_i32gather_ps(table.data(), _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(codes + i))), 4));
        for (; i < n; ++i) out[i] = table[codes[i]];
    }

    // An F8_E4M3 product's activations: rounded once to binary16 under f16, the 16-bit inputs whose products with the exact codes are summed in F32; bf16 arrives rounded already (dtype_input).
    const float* fp8_input(const float* x, size_t n, Dtype dtype) {
        if (dtype != Dtype::f16) return x;
        fp8_x_.resize(n);
        for (size_t i = 0; i < n; ++i) fp8_x_[i] = f16_to_f32(f32_to_f16(x[i]));
        return fp8_x_.data();
    }
    std::vector<float> fp8_x_;

    // One widened F8_E4M3 row's 128-input partial against `x`, in the arithmetic of the four-row dots' columns (one accumulator a lane, the lanes summed in order), so a row rounds alike alone and among others.
    static float fp8_partial(const float* w, const float* x) {
        __m256 acc = _mm256_setzero_ps();
        for (size_t i = 0; i < quant::F8_E4M3_SCALE_INPUTS; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), acc);
        alignas(32) float t[8];
        _mm256_store_ps(t, acc);
        return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
    }

    // One widened F8_E4M3 row `w` against `x`: each 128-input partial times its grid scale `g[b]`, accumulated in input order by explicit FMAs, as fp8_rows does.
    static float fp8_dot(const float* w, const float* x, size_t nin, const float* g) {
        float sum = 0.0f;
        for (size_t b = 0; b * quant::F8_E4M3_SCALE_INPUTS < nin; ++b)
            sum = std::fma(fp8_partial(w + b * quant::F8_E4M3_SCALE_INPUTS, x + b * quant::F8_E4M3_SCALE_INPUTS), g[b], sum);
        return sum;
    }

    // Rows o0..o1 of an F8_E4M3 matrix against columns x(c), written at y(c) + o: four rows widened at a time into worker w's buffer, then each block's partials.
    // The four-row dots take three, two or one columns at once, and every column gets fp8_dot's bits.
    template <class XF, class YF>
    void fp8_rows(int w, const uint8_t* data, size_t nin, size_t o0, size_t o1, const float* grid, unsigned shift, size_t ncols, const XF& x, const YF& y) {
        constexpr size_t K = quant::F8_E4M3_SCALE_INPUTS, RB = (size_t)DOT_ROWS;
        std::vector<float>& buf = rowbuf_[(size_t)w];
        if (buf.size() < RB * nin) buf.assign(RB * nin, 0.0f);
        const size_t cols = nin / K;
        std::vector<float> sums(ncols * RB);
        float part[3][RB];
        for (size_t o = o0; o < o1; o += RB) {
            const size_t nr = std::min(RB, o1 - o);
            for (size_t k = 0; k < RB; ++k) {
                if (k < nr) fp8_widen(data + (o + k) * nin, buf.data() + k * nin, nin);
                else std::fill_n(buf.data() + k * nin, nin, 0.0f);
            }
            std::fill(sums.begin(), sums.end(), 0.0f);
            for (size_t b = 0; b < cols; ++b) {
                const float* r = buf.data() + b * K;
                const auto add = [&](size_t c, size_t j) {
                    for (size_t k = 0; k < nr; ++k) sums[c * RB + k] = std::fma(part[j][k], grid[((o + k) >> shift) * cols + b], sums[c * RB + k]);
                };
                size_t c = 0;
                for (; c + 3 <= ncols; c += 3) {
                    dot_f32_x4x3(r, nin, x(c) + b * K, x(c + 1) + b * K, x(c + 2) + b * K, K, part[0], part[1], part[2]);
                    add(c, 0), add(c + 1, 1), add(c + 2, 2);
                }
                for (; c + 2 <= ncols; c += 2) {
                    dot_f32_x4x2(r, nin, x(c) + b * K, x(c + 1) + b * K, K, part[0], part[1]);
                    add(c, 0), add(c + 1, 1);
                }
                for (; c < ncols; ++c) {
                    dot_f32_x4(r, nin, x(c) + b * K, K, part[0]);
                    add(c, 0);
                }
            }
            for (size_t c = 0; c < ncols; ++c)
                for (size_t k = 0; k < nr; ++k) y(c)[o + k] = sums[c * RB + k];
        }
    }

    static void validate_float_slice(CSlice slice, size_t count) {
        if (!slice.buffer) throw std::runtime_error("backend: operand without storage");
        span(*slice.buffer, size_mul(slice.offset, sizeof(float)), size_mul(count, sizeof(float)));
    }

    static bool same_slice(CSlice a, size_t a_count, CSlice b, size_t b_count) {
        return a.buffer == b.buffer && a.offset == b.offset && a_count == b_count;
    }

    const float* dtype_input(CSlice input, size_t n, Dtype dtype) {
        const float* x = at(input);
        if (dtype != Dtype::bf16) return x;
        span(*input.buffer, size_mul(input.offset, sizeof(float)), size_mul(n, sizeof(float)));
        dtype_x_.resize(n);
        for (size_t i = 0; i < n; ++i) dtype_x_[i] = bf16_to_f32(f32_to_bf16(x[i]));
        return dtype_x_.data();
    }
    std::vector<float> dtype_x_;

    // A routing's entries by expert: entry order within each expert, experts in id order.
    struct Grouping {
        std::vector<uint32_t> order;
        std::vector<size_t> start;   // n_expert + 1 offsets into order
    };
    Grouping group_by_expert(const Routing& routing, size_t entries) const {
        span(*routing.ids.buffer, routing.ids.offset * sizeof(float), entries * sizeof(float));
        const float* raw = at(routing.ids);
        Grouping g;
        g.start.assign(routing.n_expert + 1, 0);
        std::vector<uint32_t> ids(entries);
        std::memcpy(ids.data(), raw, entries * sizeof(uint32_t));
        for (uint32_t id : ids) {
            if (id == kNoExpert) continue;
            if (id >= routing.n_expert) throw std::runtime_error("backend: routed expert out of range");
            ++g.start[id + 1];
        }
        for (size_t e = 0; e < routing.n_expert; ++e) g.start[e + 1] += g.start[e];
        g.order.resize(g.start[routing.n_expert]);
        std::vector<size_t> next(g.start.begin(), g.start.end() - 1);
        for (size_t i = 0; i < entries; ++i)
            if (ids[i] != kNoExpert) g.order[next[ids[i]]++] = (uint32_t)i;
        return g;
    }

    static bool is_kquant(uint32_t type) {
        return type == quant::GGML_TYPE_Q4_K || type == quant::GGML_TYPE_Q5_K || type == quant::GGML_TYPE_Q6_K;
    }


    // Whether a type's rows meet quantized activations: the decode dots for a generated token's rows, the prompt dots for a prompt's.
    bool quantized_dots(uint32_t type, size_t nin, Dtype dtype) const { return dtype == Dtype::f16 && q8::has_dot(type) && nin % 32 == 0; }

    // How a generated token's row of a type meets its activations: the decode dots, row_dot, or neither, when only the product's own op computes it.
    // A routed entry (expert_products) has row_dot for every type but F8_E4M3; a dense row (matmul_raw) for float storage, Q8_0, IQ4 and the K-quants, the rest taking float_rows.
    enum class RowDot : uint8_t { q8, row, none };
    RowDot decode_dot(uint32_t type, size_t nin, Dtype dtype, bool routed) const {
        if (type == quant::GGML_TYPE_F8_E4M3) return RowDot::none;
        if (quantized_dots(type, nin, dtype)) return RowDot::q8;
        if (routed) return RowDot::row;
        return widened(type, nullptr) ? RowDot::none : RowDot::row;
    }

    // The quantized activations for a type, the rows split across the pool when there are enough of them.
    void prepare_x() { prepare_q8(xq8_); }
    void prepare_q8(q8::Activations& a) {
        a.prepare([this, &a](size_t rows, const auto& fn) {
            const size_t nt = (size_t)std::max(threads_, 1);
            held();
            if (nt <= 1 || rows * a.nin < nt * 16384) { fn(size_t(0), rows); return; }
            const size_t chunk = (rows + nt - 1) / nt;
            run_parallel([&](int w) {
                const size_t r0 = std::min(rows, (size_t)w * chunk), r1 = std::min(rows, r0 + chunk);
                if (r0 < r1) fn(r0, r1);
            });
        });
    }

    // Whether each token row of a call is a generated token's, from its runs as matmul reads them.
    static std::vector<char> decode_rows(size_t nrows, RowRuns runs) {
        std::vector<char> decode(nrows, 0);
        each_run(nrows, runs, [&](size_t first, size_t count, bool d) {
            for (size_t r = first; r < first + count; ++r) decode[r] = d;
        });
        return decode;
    }

    // out[e*nout ..] = expert id(e)'s matrix times X row e / per, X having xrows rows and entry e belonging to token row e / k.
    // Decode entries share one pool dispatch and prompt entries share unpacked expert rows (one float matmul per expert without prompt dots), and each entry keeps its arithmetic regardless of the entries routed beside it.
    void expert_products(WeightView weight, size_t n_expert, const float* X, size_t xrows, size_t per, size_t k,
                         float* out, size_t nin, size_t nout, const Grouping& g, const std::vector<char>& decode, Dtype dtype, size_t window = 0, size_t pitch = 0) {
        const uint32_t type = weight.type;
        const bool fp8 = type == quant::GGML_TYPE_F8_E4M3;
        const float* scales = fp8 ? fp8_scales(weight, nin, nout, n_expert) : weight_scales(weight, n_expert);
        // Each expert's scales: its NVFP4 one, or its F8_E4M3 grid.
        const size_t scale_stride = fp8 ? weight.scale_count / n_expert : weight.scale_count == 1 ? 0 : 1;
        Mat stack = mat(weight, nin, nout, n_expert, window, pitch);
        const size_t row_bytes = stack.row_bytes;
        if (stack.file) {
            std::vector<char> used(n_expert, 0);
            for (size_t e = 0; e < n_expert; ++e) used[e] = g.start[e + 1] > g.start[e];
            read_experts({&stack}, used);
        }
        if (fp8) X = fp8_input(X, size_mul(xrows, nin), dtype);
        const bool q8 = decode_dot(type, nin, dtype, true) == RowDot::q8;
        // MXFP4 and Q5_1 prompts retain original activations, as the plain prompt product does.
        const bool prompt_q8 = q8 && type != quant::GGML_TYPE_MXFP4 && type != quant::GGML_TYPE_Q5_1;
        if (q8 && (prompt_q8 || std::find(decode.begin(), decode.end(), char(1)) != decode.end())) {
            if (xq8_.src != X || xq8_.rows != xrows || xq8_.nin != nin) xq8_.reset(X, xrows, nin);
            prepare_x();
        }
        std::vector<uint32_t> single, expert_of;
        std::vector<size_t> first(n_expert + 1, 0);
        expert_rows_.clear();
        expert_outs_.clear();
        for (size_t e = 0; e < n_expert; ++e) {
            first[e] = expert_rows_.size();
            for (size_t c = g.start[e]; c < g.start[e + 1]; ++c) {
                const uint32_t i = g.order[c];
                if (decode[i / k]) {
                    single.push_back(i);
                    expert_of.push_back((uint32_t)e);
                } else if (prompt_q8) {
                    expert_rows_.push_back(i / per);
                    expert_outs_.push_back(out + (size_t)i * nout);
                }
            }
        }
        first[n_expert] = expert_rows_.size();
        if (!single.empty()) {
            if (nout) record_matrix_path(q8 ? MatrixPath::block_int16 : dtype == Dtype::bf16 ? MatrixPath::bf16 : MatrixPath::f32);
            split_rows(single.size() * nout, [&](size_t r0, size_t r1) {
                std::vector<float> wide(fp8 ? nin : 0);
                for (size_t r = r0; r < r1; ++r) {
                    const size_t s = r / nout, o = r - s * nout, i = single[s];
                    const uint8_t* w = stack.matrix(expert_of[s]) + o * row_bytes;
                    if (!q8 && !fp8) {
                        // The entry's rows of this range at once, so row_dots widens them together.
                        const size_t n = std::min(r1, (s + 1) * nout) - r;
                        row_dots(type, w, row_bytes, n, X + (i / per) * nin, nin, scales ? scales + expert_of[s] * scale_stride : nullptr, out + i * nout + o);
                        r += n - 1;
                        continue;
                    }
                    if (fp8) {
                        fp8_widen(w, wide.data(), nin);
                        const float* g = scales + expert_of[s] * scale_stride + (o >> weight.scale_shift) * (nin / quant::F8_E4M3_SCALE_INPUTS);
                        out[i * nout + o] = fp8_dot(wide.data(), X + (i / per) * nin, nin, g);
                        continue;
                    }
                    out[i * nout + o] = q8::dot(type, w, xq8_, i / per);
                }
            });
        }
        if (prompt_q8) {
            // Stretches of an expert's rows, handed out as workers free up, since experts carry different numbers of entries.
            const size_t R = 16, per_expert = (nout + R - 1) / R;
            std::vector<uint32_t> busy;
            for (size_t e = 0; e < n_expert; ++e)
                if (first[e + 1] > first[e]) busy.push_back((uint32_t)e);
            const size_t tasks = busy.size() * per_expert;
            if (!tasks) return;
            record_matrix_path(MatrixPath::block_int16);
            std::atomic<size_t> next{0};
            auto work = [&](int) {
                for (size_t t = next.fetch_add(1); t < tasks; t = next.fetch_add(1)) {
                    const size_t e = busy[t / per_expert], o0 = (t % per_expert) * R, o1 = std::min(nout, o0 + R);
                    q8::dot_block(type, stack.matrix(e) + o0 * row_bytes, row_bytes, o1 - o0, xq8_, expert_rows_.data() + first[e],
                                  first[e + 1] - first[e], expert_outs_.data() + first[e], o0);
                }
            };
            held();
            if (threads_ <= 1 || (first[n_expert] * nout) < (size_t)threads_ * 64) work(0);
            else run_parallel(work);
            return;
        }
        // Float products: each expert's prompt entries read in place through the plain prompt product's row blocks, stretches of every expert's rows in one dispatch.
        std::vector<uint32_t> batch, busy;
        first.assign(n_expert + 1, 0);
        for (size_t e = 0; e < n_expert; ++e) {
            first[e] = batch.size();
            for (size_t c = g.start[e]; c < g.start[e + 1]; ++c)
                if (!decode[g.order[c] / k]) batch.push_back(g.order[c]);
            if (batch.size() > first[e]) busy.push_back((uint32_t)e);
        }
        first[n_expert] = batch.size();
        if (busy.empty() || !nout) return;
        if (type != quant::GGML_TYPE_F32 && !quant::Registry::instance().get(type)->dequantize) throw std::runtime_error("backend: no dequantizer for tensor type");
        record_matrix_path(dtype == Dtype::bf16 ? MatrixPath::bf16 : MatrixPath::f32);
        const quant::QuantType* qt = type == quant::GGML_TYPE_F32 ? nullptr : quant::Registry::instance().get(type);
        const size_t R = 8 * DOT_ROWS, per_expert = (nout + R - 1) / R, tasks = busy.size() * per_expert;
        std::atomic<size_t> next{0};
        auto work = [&](int w) {
            for (size_t t = next.fetch_add(1); t < tasks; t = next.fetch_add(1)) {
                const size_t e = busy[t / per_expert], o0 = (t % per_expert) * R, o1 = std::min(nout, o0 + R);
                const uint32_t* b = batch.data() + first[e];
                if (fp8) fp8_rows(w, stack.matrix(e), nin, o0, o1, scales + e * scale_stride, weight.scale_shift, first[e + 1] - first[e],
                                  [&](size_t c) { return X + (b[c] / per) * nin; }, [&](size_t c) { return out + (size_t)b[c] * nout; });
                else float_rows(w, type, qt, stack.matrix(e), row_bytes, nin, o0, o1, scales ? scales + e * scale_stride : nullptr, first[e + 1] - first[e],
                                [&](size_t c) { return X + (b[c] / per) * nin; }, [&](size_t c) { return out + (size_t)b[c] * nout; });
            }
        };
        // No small-work cutoff as prompt_q8 has: one entry still widens its expert's whole matrix, which outweighs waking the pool (docs/src/backends-cpu.md).
        held();
        if (threads_ <= 1) work(0);
        else run_parallel(work);
    }

    // One weight row against one activation row in float: a dense decode row of float storage, Q8_0, IQ4 or a K-quant, and a routed decode entry of any type, each through its fused dot where it has one.
    // Types without one, routed Q4_0 and Q4_1 decode among them, take the dequantized dot in double, where their dense decode keeps the batched float path.
    float row_dot(uint32_t type, const uint8_t* row, const float* x, size_t nin, const float* scales = nullptr) {
        if (widened(type, scales)) return dot_row_dequant(type, row, x, nin, scales);
        switch (type) {
        case quant::GGML_TYPE_F32: return dot_f32((const float*)row, x, nin);
        case quant::GGML_TYPE_IQ4_NL: return dot_float<quant::GGML_TYPE_IQ4_NL>(row, x, nin);
        case quant::GGML_TYPE_IQ4_XS: return dot_float<quant::GGML_TYPE_IQ4_XS>(row, x, nin);
        case quant::GGML_TYPE_F16: return dot_float<quant::GGML_TYPE_F16>(row, x, nin);
        case quant::GGML_TYPE_BF16: return dot_float<quant::GGML_TYPE_BF16>(row, x, nin);
        case quant::GGML_TYPE_Q8_0: return dot_row_impl(row, x, nin / quant::Q8_0_BLOCK);
        case quant::GGML_TYPE_Q4_K: case quant::GGML_TYPE_Q5_K: case quant::GGML_TYPE_Q6_K: {
            // A fused dot applies the block scale after sum(q*x), so a large activation can overflow the inner sum where dequantizing first stays finite (then d*Inf is Inf, and 0*Inf NaN).
            // Once any partial overflows the row result is Inf or NaN, never a plausible finite number, so a finite fused result needs no fallback.
            const size_t nb = nin / quant::Q4_K_BLOCK;
            const float v = type == quant::GGML_TYPE_Q4_K ? dot_row_q4_K(row, x, nb)
                          : type == quant::GGML_TYPE_Q5_K ? dot_row_q5_K(row, x, nb) : dot_row_q6_K(row, x, nb);
            return std::isfinite(v) ? v : dot_row_dequant(type, row, x, nin);
        }
        default: return dot_row_dequant(type, row, x, nin);
        }
    }

    // Whether row_dot widens a row of this type to f32 and sums it in double (dot_row_dequant) rather than taking a dot of its own.
    static bool widened(uint32_t type, const float* scales) {
        if (scales) return true;
        switch (type) {
        case quant::GGML_TYPE_F32: case quant::GGML_TYPE_IQ4_NL: case quant::GGML_TYPE_IQ4_XS: case quant::GGML_TYPE_F16: case quant::GGML_TYPE_BF16:
        case quant::GGML_TYPE_Q8_0: case quant::GGML_TYPE_Q4_K: case quant::GGML_TYPE_Q5_K: case quant::GGML_TYPE_Q6_K: return false;
        default: return true;
        }
    }

    // row_dot of nr rows `rowbytes` apart against one activation row, with the bits of nr calls; widened rows go eight at a time through widen_rows and dot_widened.
    void row_dots(uint32_t type, const uint8_t* rows, size_t rowbytes, size_t nr, const float* x, size_t nin, const float* scales, float* out) {
        if (!widened(type, scales)) {
            for (size_t k = 0; k < nr; ++k) out[k] = row_dot(type, rows + k * rowbytes, x, nin, scales);
            return;
        }
        dequant_dots(type, rows, rowbytes, nr, x, nin, scales, out);
    }

    // Slot `slot` of a state storage's layer as host floats.
    static float* state_slot(const StateStorage& s, size_t layer, size_t slot) {
        auto* b = dynamic_cast<CpuBuffer*>(&s.layer(layer));
        if (!b) throw std::runtime_error("backend: state storage does not belong to the CPU backend");
        return (float*)b->host_address() + size_mul(slot, s.slot_floats(layer));
    }

    std::vector<float> normed_, gates_;   // the gated delta rule's prologue: q and k normed per row, then beta and the decay per row
    std::vector<float> expert_out_;
    std::vector<size_t> expert_rows_;   // each grouped entry's activation row
    std::vector<float*> expert_outs_;   // where each grouped entry's products go
    std::vector<size_t> prompt_rows_;   // a prompt matmul's columns
    std::vector<float*> prompt_outs_;   // where each prompt column's products go
    q8::PromptPairs prompt_pairs_;
    q8::Activations xq8_;      // the quantized activations of the last decode call
    std::array<std::vector<uint8_t>, 3> staged_;   // the experts read_experts read, one staging a stack of a call
    q8::Activations act_q8_, shared_q8_;   // moe_step's routed and shared SiLU outputs
    std::vector<uint32_t> step_entries_;   // moe_step's entries with an expert
    // moe_step's picked experts, each with the entries that picked it, the slot of each expert among them, and the down products and their sums.
    struct StepExpert {
        uint32_t e = 0;
        std::vector<uint32_t> entries;
    };
    std::vector<StepExpert> step_experts_;
    std::vector<uint32_t> step_expert_of_;
    std::vector<float> step_products_, step_sum_;
    // Resolve a slice once per op so the kernels receive plain float arrays.
    static float* at(Slice s) {
        if (!s.buffer) throw std::runtime_error("backend: operand without storage");
        // A zero-length batch can resolve an empty allocation but never dereferences it.
        if (!s.buffer->size()) return nullptr;
        return (float*)host(*s.buffer) + s.offset;
    }
    // Weights are not float arrays, so their slice resolves to bytes.
    // The offset is still in floats for one reason: every activation is float and a weight slice always starts at zero.
    static const void* bytes_at(CSlice s) {
        if (!s.buffer) throw std::runtime_error("backend: operand without storage");
        const void* p = s.buffer->host_ptr();
        if (!p) throw std::runtime_error("backend: operand is not host addressable");
        return (const uint8_t*)p + s.offset * sizeof(float);
    }

    static const float* at(CSlice s) {
        if (!s.buffer) throw std::runtime_error("backend: operand without storage");
        if (!s.buffer->size()) return nullptr;
        const void* p = s.buffer->host_ptr();
        if (!p) throw std::runtime_error("backend: operand is not host addressable");
        return (const float*)p + s.offset;
    }

    static void* host(const Buffer& b) {
        void* p = dynamic_cast<const CpuBuffer&>(b).host_address();
        if (!p) throw std::runtime_error("backend: buffer is not host addressable");
        return p;
    }

    static CpuKVStorage& storage_of(const KVView& view) {
        auto* s = dynamic_cast<CpuKVStorage*>(view.storage);
        if (!s) throw std::runtime_error("backend: KV view does not belong to the CPU backend");
        return *s;
    }

    // Row-wise dispatch.
    // Below two rows per worker the dispatch costs more than it saves.
    template <typename Fn>
    void spread(size_t rows, const Fn& fn) {
        held();
        if (threads_ <= 1 || rows < (size_t)threads_ * 2) {
            for (size_t r = 0; r < rows; r++) fn(r);
            return;
        }
        parallel_for((int)rows, [&](int r) { fn((size_t)r); });
    }

    // Element-wise dispatch over contiguous spans.
    // The threshold keeps decode (where n is a few thousand) on the calling thread.
    template <typename Fn>
    void chunk(size_t n, const Fn& fn) {
        const size_t kMinParallel = 1u << 15;
        if (threads_ <= 1 || n < kMinParallel) { fn(0, n); return; }
        const size_t nt = std::min((size_t)threads_, n);
        const size_t span = (n + nt - 1) / nt;
        parallel_for((int)nt, [&](int w) {
            const size_t begin = (size_t)w * span;
            fn(begin, std::min(n, begin + span));
        });
    }

    // Row-range dispatch for the row dots: `work(r0, r1)` over one contiguous range per participant, each a whole number of `grain` rows.
    // Below `min_rows` rows per worker the dispatch costs more than it saves.
    template <typename Fn>
    void split_rows(size_t n, const Fn& work, size_t min_rows = 8, size_t grain = 1) {
        const size_t nt = (size_t)std::max(threads_, 1);
        if (nt <= 1 || n < nt * min_rows) { work(size_t(0), n); return; }
        const size_t chunk = ((n + nt - 1) / nt + grain - 1) / grain * grain;
        run_parallel([&](int w) { work(std::min(n, (size_t)w * chunk), std::min(n, (size_t)(w + 1) * chunk)); });
    }

    // The collective join makes: a partial buffer a member, allocated on that member, of the rows and width it was made for.
    class CpuCollective final : public Collective {
    public:
        CpuCollective(CpuBackend& lead, const std::vector<Backend*>& members, size_t rows, size_t width) : lead_(lead), rows_(rows), width_(width) {
            for (Backend* m : members) partials_.push_back(m->alloc(size_mul(size_mul(rows, width), sizeof(float))));
        }
        Slice partial(size_t member) override { return {partials_.at(member).get(), 0}; }
        void sum_into(const std::vector<Slice>& residual, size_t rows, size_t width) override {
            if (residual.size() != partials_.size() || rows > rows_ || width != width_)
                throw std::logic_error("backend: a sum of other members, rows or width than its collective was made for");
            const size_t n = size_mul(rows, width);
            std::vector<float*> x;
            for (const Slice& r : residual) {
                if (!r.buffer) throw std::runtime_error("backend: operand without storage");
                span(*r.buffer, size_mul(r.offset, sizeof(float)), size_mul(n, sizeof(float)));
                x.push_back(at(r));
            }
            sum(x, n, false);
        }
        void sum_in_place(size_t rows, size_t width) override {
            const size_t n = size_mul(rows, width);
            if (n > size_mul(rows_, width_)) throw std::logic_error("backend: a sum past the rows its collective was made for");
            std::vector<float*> x;
            for (const BufferPtr& b : partials_) x.push_back((float*)b->host_ptr());
            sum(x, n, true);
        }
        // The members compute as they are called, so send only keeps the lane's residual and finish sums.
        void send(size_t lane, size_t base, size_t rows, size_t width, const std::vector<Slice>* residual) override {
            if (lane > 1 || size_add(base, rows) > rows_ || width > width_) throw std::logic_error("backend: a sum of a lane, rows or width its collective was not made for");
            held_[lane] = residual ? *residual : std::vector<Slice>{};
        }
        void finish(size_t lane, size_t base, size_t rows, size_t width) override {
            if (lane > 1 || size_add(base, rows) > rows_ || width > width_) throw std::logic_error("backend: a sum of a lane, rows or width its collective was not made for");
            const std::vector<Slice> kept = std::move(held_[lane]);
            held_[lane].clear();
            const std::vector<Slice>* residual = kept.empty() ? nullptr : &kept;
            const size_t n = size_mul(rows, width), first = size_mul(base, width);
            std::vector<float*> x;
            if (residual) {
                if (residual->size() != partials_.size()) throw std::logic_error("backend: a sum of other members than its collective was made for");
                for (const Slice& r : *residual) {
                    if (!r.buffer) throw std::runtime_error("backend: operand without storage");
                    span(*r.buffer, size_mul(r.offset, sizeof(float)), size_mul(n, sizeof(float)));
                    x.push_back(at(r));
                }
            } else {
                for (const BufferPtr& b : partials_) x.push_back((float*)b->host_ptr() + first);
            }
            sum(x, n, !residual, first);
        }

    private:
        // Each float of `x` gains, or with `replace` becomes, the partials' sum in member order from float `from` of the partials; the sum is read before any member's float is written.
        void sum(const std::vector<float*>& x, size_t n, bool replace, size_t from = 0) {
            std::vector<const float*> p;
            for (const BufferPtr& b : partials_) p.push_back((const float*)b->host_ptr() + from);
            lead_.chunk(n, [&](size_t begin, size_t end) {
                size_t i = begin;
                for (; i + 8 <= end; i += 8) {
                    __m256 s = _mm256_loadu_ps(p[0] + i);
                    for (size_t m = 1; m < p.size(); ++m) s = _mm256_add_ps(s, _mm256_loadu_ps(p[m] + i));
                    for (float* xm : x) _mm256_storeu_ps(xm + i, replace ? s : _mm256_add_ps(_mm256_loadu_ps(xm + i), s));
                }
                for (; i < end; ++i) {
                    float s = p[0][i];
                    for (size_t m = 1; m < p.size(); ++m) s += p[m][i];
                    for (float* xm : x) xm[i] = replace ? s : xm[i] + s;
                }
            });
        }

        CpuBackend& lead_;
        size_t rows_, width_;
        std::vector<BufferPtr> partials_;
        std::vector<Slice> held_[2];   // per lane, the residual its send was given, empty where it sums in place
    };

    int threads_ = 1;
    std::atomic<Ticket> ticket_{0};   // read by busy_ms on another thread
    // The CPU's held time summed through each of the latest kBusy tickets, and whether the open submission has dispatched since first_.
    static constexpr size_t kBusy = 256;
    std::array<std::atomic<double>, kBusy> busy_{};   // written by submit, read by busy_ms on another thread
    bool held_ = false;
    std::chrono::steady_clock::time_point first_;
    void held() {
        if (!held_) first_ = std::chrono::steady_clock::now(), held_ = true;
    }
    bool prefill_active_ = false;

    // Persistent worker pool, empty until a dispatch needs it and again after a count change or a failed start.
    std::vector<std::thread> pool_;
    size_t workers_started_ = 0;
    // Per-worker dequantized weight-row scratch for the batched matmul path, one per participant of the current count whether or not the pool runs.
    std::vector<std::vector<float>> rowbuf_;
    std::vector<float> attention_scores_;
    std::mutex m_;
    std::condition_variable cv_work_, cv_done_;
    // Bounded spinning avoids a condition-variable wait when the other participant is already running, while idle workers still park.
    static constexpr int SPIN_LIMIT = 2048;
    // Spin loops read epoch_ and stop_ without the mutex, so both are atomic even though writers hold the mutex.
    const std::function<void(int)>* job_ = nullptr;
    std::exception_ptr worker_error_;
    std::atomic<unsigned> epoch_{0};
    std::atomic<int> pending_{0};
    std::atomic<bool> stop_{false};
    // run_entrants' job: the gate is epoch << 32 | GATE_OPEN while workers may enter, plus one per worker inside.
    // job_entrants_ stays set after the job ends, so a worker that wakes late finds a closed gate rather than a run_parallel count to decrement.
    bool job_entrants_ = false;
    static constexpr uint64_t GATE_OPEN = uint64_t(1) << 31;
    std::atomic<uint64_t> gate_{0};

    // A partial start joins the threads it created and keeps the count, so the dispatch that asked fails and the next one starts the pool again.
    // Keeping the count means a server that outlives the failed request never runs every later one on one thread without a word.
    void start_pool() {
        try {
            stop_.store(false);
            epoch_.store(0);
            pending_.store(0);
            for (int i = 1; i < threads_; i++) {
                pool_.emplace_back([this, i] { worker(i); });
                ++workers_started_;
            }
        } catch (...) {
            stop_pool();
            throw;
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
            epoch_++;
        }
        cv_work_.notify_all();
        for (auto& t : pool_) if (t.joinable()) t.join();
        pool_.clear();
    }

    void worker(int idx) {
        unsigned seen = 0;
        for (;;) {
            const std::function<void(int)>* job = nullptr;
            bool entrant = false;
            for (int i = 0; i < SPIN_LIMIT && epoch_ == seen && !stop_; i++)
                _mm_pause();
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_work_.wait(lk, [&] { return stop_ || epoch_ != seen; });
                if (stop_) return;
                seen = epoch_;
                job = job_;
                entrant = job_entrants_;
            }
            if (entrant) {
                // Enter only while this epoch's gate is open; a late worker leaves the closed job alone.
                const uint64_t open = uint64_t(seen) << 32 | GATE_OPEN;
                uint64_t g = gate_.load(std::memory_order_acquire);
                bool in = false;
                while ((g & ~uint64_t(GATE_OPEN - 1)) == open)
                    if (gate_.compare_exchange_weak(g, g + 1, std::memory_order_acq_rel)) { in = true; break; }
                if (!in) continue;
                std::exception_ptr error;
                try { if (job) (*job)(idx); }
                catch (...) { error = std::current_exception(); }
                if (error) {
                    std::lock_guard<std::mutex> lk(m_);
                    if (!worker_error_) worker_error_ = error;
                }
                if (gate_.fetch_sub(1, std::memory_order_acq_rel) == (uint64_t(seen) << 32 | 1)) {
                    std::lock_guard<std::mutex> lk(m_);
                    cv_done_.notify_one();
                }
                continue;
            }
            std::exception_ptr error;
            try { if (job) (*job)(idx); }
            catch (...) { error = std::current_exception(); }
            if (error) {
                std::lock_guard<std::mutex> lk(m_);
                if (!worker_error_) worker_error_ = error;
            }
            // Notify under the lock so a caller that has just decided to block cannot miss the wakeup.
            if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(m_);
                cv_done_.notify_one();
            }
        }
    }

    // Fused Q4_K dots factor sum((d*q - m)*x) into d*sum(q*x) - m*sum(x); Q6_K sums (d*sc_g)*sum(q*x) per signed group.
    // Each Q6_K 32-value sub-block has two 16-value groups with scales sc[2k] and sc[2k+1].
    float dot_row_q6_K(const uint8_t* row, const float* x, size_t nblocks) {
        float acc = 0.0f;
        for (size_t b = 0; b < nblocks; b++) {
            const uint8_t* p = row + b * quant::Q6_K_TYPESIZE;
            const uint8_t* ql = p;
            const uint8_t* qh = p + 128;
            const int8_t*  sc = (const int8_t*)(p + 192);
            const float d = q8::half(p + 208);
            const float* xp = x + b * quant::Q6_K_BLOCK;

            for (int n = 0; n < (int)quant::Q6_K_BLOCK; n += 128) {
                for (int k = 0; k < 4; k++) {
                    const uint8_t* qlk = ql + ((k & 1) ? 32 : 0);
                    const bool high = k >= 2;
                    const int shift = 2 * k;
                    const float* xk = xp + k * 32;
                    for (int is = 0; is < 2; is++) {
                        // Shifting 16-bit lanes leaks neighbouring bits into the high half of each byte; the mask drops them, so the kept bits are this byte's own.
                        const __m128i cnt = _mm_cvtsi32_si128(shift);
                        const __m128i rawl = _mm_loadu_si128((const __m128i*)(qlk + is * 16));
                        const __m128i rawh = _mm_loadu_si128((const __m128i*)(qh + is * 16));
                        const __m128i lo = high
                            ? _mm_and_si128(_mm_srli_epi16(rawl, 4), _mm_set1_epi8(0x0F))
                            : _mm_and_si128(rawl, _mm_set1_epi8(0x0F));
                        const __m128i hb = _mm_slli_epi16(
                            _mm_and_si128(_mm_srl_epi16(rawh, cnt), _mm_set1_epi8(3)), 4);
                        const __m128i q = _mm_sub_epi8(
                            _mm_or_si128(lo, _mm_and_si128(hb, _mm_set1_epi8((char)0x30))),
                            _mm_set1_epi8(32));
                        __m256 a = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)),
                            _mm256_loadu_ps(xk + is * 16));
                        a = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8))),
                            _mm256_loadu_ps(xk + is * 16 + 8), a);
                        // The scaled sum is rounded before it is accumulated, through separate intrinsics, since compilers fused the plain expression into one FMA or not by the code around it and their contraction rules.
                        // The build's flags leave these unfused, though a Clang build with -ffp-contract=fast would fuse them.
                        const __m128 scaled = _mm_mul_ss(_mm_set_ss(d * (float)sc[k * 2 + is]), _mm_set_ss(hsum256(a)));
                        acc = _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(acc), scaled));
                    }
                }
                ql += 64; qh += 32; sc += 8; xp += 128;
            }
        }
        return acc;
    }

    // Same factorisation as Q4_K: the value is d*(q + 16*hbit) - m, so the dot is d*sum((q + 16*hbit)*x) - m*sum(x) and no dequantized value is materialised.
    // The fifth bit comes from qh, whose mask shifts left by two every 64 values while qh itself does not advance.
    float dot_row_q5_K(const uint8_t* row, const float* x, size_t nblocks) {
        float acc = 0.0f;
        for (size_t b = 0; b < nblocks; b++) {
            const uint8_t* p = row + b * quant::Q5_K_TYPESIZE;
            const float d    = q8::half(p);
            const float dmin = q8::half(p + 2);
            const uint8_t* sc = p + 4;
            const uint8_t* qh = p + 16;
            const uint8_t* ql = p + 48;
            const float* xp = x + b * quant::Q5_K_BLOCK;

            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < (int)quant::Q5_K_BLOCK; j += 64) {
                uint8_t s, mm;
                quant::get_scale_min_k4(is + 0, sc, &s, &mm);
                const float d1 = d * (float)s, m1 = dmin * (float)mm;
                quant::get_scale_min_k4(is + 1, sc, &s, &mm);
                const float d2 = d * (float)s, m2 = dmin * (float)mm;

                const __m128i lo_mask = _mm_set1_epi8(0x0F);
                const __m128i sixteen = _mm_set1_epi8(16);
                const __m128i b1 = _mm_set1_epi8((char)u1);
                const __m128i b2 = _mm_set1_epi8((char)u2);
                __m128i rawl[2] = { _mm_loadu_si128((const __m128i*)(ql +  0)),
                                    _mm_loadu_si128((const __m128i*)(ql + 16)) };
                __m128i rawh[2] = { _mm_loadu_si128((const __m128i*)(qh +  0)),
                                    _mm_loadu_si128((const __m128i*)(qh + 16)) };
                __m256 qx_lo = _mm256_setzero_ps(), sx_lo = _mm256_setzero_ps();
                __m256 qx_hi = _mm256_setzero_ps(), sx_hi = _mm256_setzero_ps();
                for (int h = 0; h < 2; h++) {
                    // A set bit contributes exactly 16 to the value, so compare-then-mask gives the addend without a branch.
                    const __m128i hb = rawh[h];
                    const __m128i add_lo = _mm_and_si128(
                        _mm_cmpeq_epi8(_mm_and_si128(hb, b1), b1), sixteen);
                    const __m128i add_hi = _mm_and_si128(
                        _mm_cmpeq_epi8(_mm_and_si128(hb, b2), b2), sixteen);
                    const __m128i L = _mm_add_epi8(
                        _mm_and_si128(rawl[h], lo_mask), add_lo);
                    const __m128i H = _mm_add_epi8(
                        _mm_and_si128(_mm_srli_epi16(rawl[h], 4), lo_mask), add_hi);
                    for (int q = 0; q < 2; q++) {
                        const __m128i Lp = q ? _mm_srli_si128(L, 8) : L;
                        const __m128i Hp = q ? _mm_srli_si128(H, 8) : H;
                        const __m256 fl = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(Lp));
                        const __m256 fh = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(Hp));
                        const __m256 xl = _mm256_loadu_ps(xp + h * 16 + q * 8);
                        const __m256 xh = _mm256_loadu_ps(xp + 32 + h * 16 + q * 8);
                        qx_lo = _mm256_fmadd_ps(fl, xl, qx_lo);
                        sx_lo = _mm256_add_ps(xl, sx_lo);
                        qx_hi = _mm256_fmadd_ps(fh, xh, qx_hi);
                        sx_hi = _mm256_add_ps(xh, sx_hi);
                    }
                }
                acc += d1 * hsum256(qx_lo) - m1 * hsum256(sx_lo);
                acc += d2 * hsum256(qx_hi) - m2 * hsum256(sx_hi);
                xp += 64; ql += 32; is += 2;
                u1 = (uint8_t)(u1 << 2);
                u2 = (uint8_t)(u2 << 2);
            }
        }
        return acc;
    }

    // Applies each scale before multiplying by the activation and accumulates in double: a K-quant row whose fused dot overflowed, and a routed decode row of a type without a fused dot.
    float dot_row_dequant(uint32_t type, const uint8_t* row, const float* x, size_t nin, const float* scales = nullptr) {
        float v;
        dequant_dots(type, row, 0, 1, x, nin, scales, &v);
        return v;
    }

    // nr rows widened eight at a time into this thread's scratch, each scaled by scales[0] where it has one, then summed by dot_widened.
    void dequant_dots(uint32_t type, const uint8_t* rows, size_t rowbytes, size_t nr, const float* x, size_t nin, const float* scales, float* out) {
        const quant::QuantType* qt = quant::Registry::instance().get(type);
        if (!qt || !qt->dequantize)
            throw std::runtime_error("backend: no dequantizer for fallback dot");
        const size_t nb = scales ? nin / quant::NVFP4_BLOCK : nin / qt->block_size;
        thread_local std::vector<float> buf;
        if (buf.size() < 8 * nin) buf.resize(8 * nin);
        for (size_t o = 0; o < nr; o += 8) {
            const size_t n = std::min<size_t>(8, nr - o);
            widen_rows(type, qt, rows + o * rowbytes, rowbytes, nin, nb, n, scales, buf.data());
            dot_widened(buf.data(), n, x, nin, out + o);
        }
    }

    // n rows of nin values widened to f32 into buf (dequantize_row), each value then times scales[0] where there is one, rounded to f32 before any activation product.
    static void widen_rows(uint32_t type, const quant::QuantType* qt, const uint8_t* rows, size_t rowbytes, size_t nin, size_t nblocks, size_t n, const float* scales, float* buf) {
        for (size_t k = 0; k < n; k++) dequantize_row(type, qt, rows + k * rowbytes, buf + k * nin, nblocks);
        if (scales)
            for (size_t i = 0; i < n * nin; ++i) buf[i] *= scales[0];
    }

    // Dots of up to eight f32 rows of nin values, a multiple of four as every widened type's block is, with x: each a double sum from zero of (double)w * (double)x in index order rounded to f32, four rows a vector and one lane a row.
    static void dot_widened(const float* rows, size_t n, const float* x, size_t nin, float* out) {
        const float* r[8];
        for (size_t k = 0; k < 8; ++k) r[k] = rows + std::min(k, n - 1) * nin;
        __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
        const bool two = n > 4;
        for (size_t i = 0; i < nin; i += 4) {
            __m128 a0 = _mm_loadu_ps(r[0] + i), a1 = _mm_loadu_ps(r[1] + i), a2 = _mm_loadu_ps(r[2] + i), a3 = _mm_loadu_ps(r[3] + i);
            _MM_TRANSPOSE4_PS(a0, a1, a2, a3);
            const __m128 a[4] = {a0, a1, a2, a3};
            if (two) {
                __m128 b0 = _mm_loadu_ps(r[4] + i), b1 = _mm_loadu_ps(r[5] + i), b2 = _mm_loadu_ps(r[6] + i), b3 = _mm_loadu_ps(r[7] + i);
                _MM_TRANSPOSE4_PS(b0, b1, b2, b3);
                const __m128 b[4] = {b0, b1, b2, b3};
                for (int j = 0; j < 4; ++j) {
                    const __m256d xv = _mm256_set1_pd((double)x[i + j]);
                    s0 = _mm256_add_pd(s0, _mm256_mul_pd(_mm256_cvtps_pd(a[j]), xv));
                    s1 = _mm256_add_pd(s1, _mm256_mul_pd(_mm256_cvtps_pd(b[j]), xv));
                }
            } else {
                for (int j = 0; j < 4; ++j) s0 = _mm256_add_pd(s0, _mm256_mul_pd(_mm256_cvtps_pd(a[j]), _mm256_set1_pd((double)x[i + j])));
            }
        }
        double lane[8];
        _mm256_storeu_pd(lane, s0);
        _mm256_storeu_pd(lane + 4, s1);
        for (size_t k = 0; k < n; ++k) out[k] = (float)lane[k];
    }

    float dot_row_q4_K(const uint8_t* row, const float* x, size_t nblocks) {
        float acc = 0.0f;
        for (size_t b = 0; b < nblocks; b++) {
            const uint8_t* p = row + b * quant::Q4_K_TYPESIZE;
            const float d    = q8::half(p);
            const float dmin = q8::half(p + 2);
            const uint8_t* sc = p + 4;
            const uint8_t* qs = p + 16;
            const float* xp = x + b * quant::Q4_K_BLOCK;

            int is = 0;
            for (int j = 0; j < (int)quant::Q4_K_BLOCK; j += 64) {
                uint8_t s, mm;
                quant::get_scale_min_k4(is + 0, sc, &s, &mm);
                const float d1 = d * (float)s, m1 = dmin * (float)mm;
                quant::get_scale_min_k4(is + 1, sc, &s, &mm);
                const float d2 = d * (float)s, m2 = dmin * (float)mm;

                const __m128i lo_mask = _mm_set1_epi8(0x0F);
                __m128i raw0 = _mm_loadu_si128((const __m128i*)(qs +  0));
                __m128i raw1 = _mm_loadu_si128((const __m128i*)(qs + 16));
                // Low nibbles are the first 32 values, high nibbles the next 32.
                __m128i lo0 = _mm_and_si128(raw0, lo_mask);
                __m128i lo1 = _mm_and_si128(raw1, lo_mask);
                __m128i hi0 = _mm_and_si128(_mm_srli_epi16(raw0, 4), lo_mask);
                __m128i hi1 = _mm_and_si128(_mm_srli_epi16(raw1, 4), lo_mask);

                __m256 qx_lo = _mm256_setzero_ps(), sx_lo = _mm256_setzero_ps();
                __m256 qx_hi = _mm256_setzero_ps(), sx_hi = _mm256_setzero_ps();
                const __m128i* lohalves[2] = { &lo0, &lo1 };
                const __m128i* hihalves[2] = { &hi0, &hi1 };
                for (int h = 0; h < 2; h++) {
                    const __m128i L = *lohalves[h];
                    const __m128i H = *hihalves[h];
                    for (int q = 0; q < 2; q++) {
                        const __m128i Lp = q ? _mm_srli_si128(L, 8) : L;
                        const __m128i Hp = q ? _mm_srli_si128(H, 8) : H;
                        const __m256 fl = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(Lp));
                        const __m256 fh = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(Hp));
                        const __m256 xl = _mm256_loadu_ps(xp + h * 16 + q * 8);
                        const __m256 xh = _mm256_loadu_ps(xp + 32 + h * 16 + q * 8);
                        qx_lo = _mm256_fmadd_ps(fl, xl, qx_lo);
                        sx_lo = _mm256_add_ps(xl, sx_lo);
                        qx_hi = _mm256_fmadd_ps(fh, xh, qx_hi);
                        sx_hi = _mm256_add_ps(xh, sx_hi);
                    }
                }
                acc += d1 * hsum256(qx_lo) - m1 * hsum256(sx_lo);
                acc += d2 * hsum256(qx_hi) - m2 * hsum256(sx_hi);
                xp += 64; qs += 32; is += 2;
            }
        }
        return acc;
    }

    static float hsum256(__m256 v) {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    }


    // Dot product of one Q8_0 row (nblocks blocks, nin = nblocks*32) with x, AVX2 fused dequant+FMA.
    float dot_row_impl(const uint8_t* row, const float* x, size_t nblocks) {
        // Four independent accumulators let multiple loads and FMAs proceed without one serial dependency chain.
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        for (size_t b = 0; b < nblocks; b++) {
            const uint8_t* y = row + b * quant::Q8_0_TYPESIZE;
            // The half scale is broadcast from memory and widened by F16C.
            const __m256 dv = _mm256_cvtph_ps(_mm_broadcastw_epi16(_mm_loadu_si128((const __m128i*)y)));
            __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(y + 2))));
            __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(y + 10))));
            __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(y + 18))));
            __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(y + 26))));
            const float* xp = x + b * quant::Q8_0_BLOCK;
            s0 = _mm256_fmadd_ps(_mm256_mul_ps(f0, dv), _mm256_loadu_ps(xp), s0);
            s1 = _mm256_fmadd_ps(_mm256_mul_ps(f1, dv), _mm256_loadu_ps(xp + 8), s1);
            s2 = _mm256_fmadd_ps(_mm256_mul_ps(f2, dv), _mm256_loadu_ps(xp + 16), s2);
            s3 = _mm256_fmadd_ps(_mm256_mul_ps(f3, dv), _mm256_loadu_ps(xp + 24), s3);
        }
        return hsum256(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    }
};

} // namespace backend
